# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Overlap spatial XVAE convolutions with preparation of later time slices on A3."""

from __future__ import annotations

from collections import deque
from itertools import accumulate

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu

from xllm.python.distributed import collectives
from xllm.python.models.dit.autoencoders import xvae_a3_kernels as kernels
from xllm.python.models.dit.autoencoders import xvae_streaming as streaming
from xllm.python.models.dit.autoencoders.autoencoder_kl_xvae import ResidualBlock
from xllm.python.npu_streams import vae_video_stream
from xllm.python.parallel.vae_parallel import vae_extent

TAIL = (24,) * 8 + (8,) * 6 + (1,)
# The order of the 33 slices is fixed for 61 -> 121 -> 241 frames.
# Each occurrence advances that slice by one operation. IDs 0..3 and
# 7..12 run six residual convolutions each. IDs 4..6 and 13..17 each
# run temporal, spatial and shortcut upsampling. IDs 18..32 run the
# 15 tail operations ending in RGB. FIFO order preserves causal history.
# fmt: off
_SLICE_ORDER=(
    0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 4, 5, 3, 4, 5, 4,
    7, 8, 9, 5, 10, 7, 8, 9, 10, 7, 8, 9, 10, 7, 8, 9, 10, 7, 8, 9, 7, 8, 10, 13,
    9, 13, 10, 13, 18, 19, 14, 18, 19, 18, 19, 18, 19, 18, 19, 18, 19, 18, 19, 14, 18, 19, 18, 19,
    18, 19, 18, 19, 18, 19, 18, 15, 14, 20, 18, 19, 15, 18, 19, 21, 15, 22, 19, 20, 21, 22, 20, 21,
    22, 20, 21, 22, 20, 21, 22, 20, 21, 20, 21, 22, 20, 21, 20, 11, 22, 20, 11, 20, 21, 20, 22, 20,
    11, 20, 22, 11, 20, 21, 22, 11, 21, 22, 11, 21, 22, 16, 21, 22, 16, 21, 22, 3, 21, 22, 23, 16,
    24, 23, 24, 23, 24, 23, 24, 23, 24, 23, 24, 23, 24, 3, 23, 24, 23, 3, 23, 3, 23, 25, 23, 25,
    23, 25, 23, 24, 25, 23, 3, 25, 24, 25, 24, 25, 6, 24, 6, 24, 25, 24, 6, 12, 24, 25, 12, 25,
    12, 12, 25, 12, 25, 12, 17, 25, 17, 25, 17, 26, 25, 27, 28, 26, 27, 28, 26, 27, 28, 26, 27, 28,
    26, 27, 28, 26, 27, 28, 26, 27, 28, 26, 27, 28, 26, 27, 26, 27, 26, 27, 26, 27, 26, 27, 28, 26,
    27, 28, 26, 29, 27, 28, 30, 28, 29, 28, 31, 32, 28, 30, 31, 32, 28, 29, 30, 31, 32, 29, 30, 31,
    32, 29, 30, 31, 29, 30, 32, 29, 30, 31, 32, 29, 30, 29, 30, 29, 29, 31, 32, 29, 31, 32, 29, 31,
    32, 29, 30, 29, 31, 32, 30, 31, 32, 30, 31, 32, 30, 31, 30, 32, 31, 32, 30, 31, 32,
)
# fmt: on


def _schedule():
    progress = [0] * 33
    for index in _SLICE_ORDER:
        yield index, progress[index]
        progress[index] += 1


class Slice:
    def __init__(self, x):
        self.value = x
        self.skip = None
        self.ready = None


def steps(dec):
    stages = []
    for index in range(12, 19):
        layer = dec.up_blocks[index]
        if index == 15:
            stages.append(("up", None, layer))
        else:
            stages.append(("a", layer.norm1, layer.conv1))
            stages.append(("b", layer.norm2, layer.conv2))
    stages.append(("last", dec.norm_out, dec.conv_out))
    return stages


def merge_up(op, x, skip, weight, cube, p):
    _, c, t, h, w = x.shape
    if not (c == 320 and x.shape == skip.shape and x.dtype == skip.dtype == torch.bfloat16):
        raise ValueError("Unsupported XVAE tensor layout in merge_up")
    if not (kernels.is_packed(x) and kernels.is_packed(skip)):
        raise ValueError("Unsupported XVAE tensor layout in merge_up")
    y = torch.empty((t, c // 16, h, w, 16), dtype=x.dtype, device=x.device)
    kernels.ops.residual_add(x, skip, y, 0)
    padded = kernels.one_border(op, kernels.one_border(op, y, "w"), "h")
    if not (padded.is_contiguous()):
        raise ValueError("Unsupported XVAE tensor layout in merge_up")
    enlarged = kernels.alloc((1, c, t, 2 * h + 4, 2 * w + 4), x)
    row, ph = kernels.get_maps(x.device, w, 1)
    kernels.ops.repeat_rows(padded, enlarged, row)
    main = torch.npu.current_stream(x.device)
    cube.wait_event(main.record_event())
    with torch.npu.stream(cube):
        enlarged.record_stream(cube)
        v = kernels.packed(F.conv3d(enlarged, weight, op.spatial[1].bias))
        p.ready = cube.record_event()
    if not (v.shape == (1, c // 2, t, 2 * h + 2, 2 * w + 2)):
        raise ValueError("Unsupported XVAE tensor layout in merge_up")
    p.skip = (y, ph, c, t, h, w)
    return v


def finish_spatial(v, state):
    y, ph, c, t, h, w = state
    out = kernels.alloc((1, c // 2, t, 2 * h, 2 * w), v)
    kernels.ops.phase_add(y, v, out, ph, c, t, h, w, 1)
    return out


def _kv_layout(device: torch.device, rows: int, cols: int) -> tuple[torch.Tensor, int, int]:
    """Index the unpadded 34x60 K/V grid in the rank-major gather buffer."""

    def locations(length: int, parts: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        sizes = [vae_extent(length, i, parts)[1] for i in range(parts)]
        owner = torch.arange(parts).repeat_interleave(torch.tensor(sizes))
        local = torch.arange(length) - torch.tensor([0, *accumulate(sizes)])[owner]
        return owner, local, sizes[0]

    row, y, height = locations(34, rows)
    col, x, width = locations(60, cols)
    rank = row[:, None] * cols + col
    plane = rank * 122 + torch.arange(122)[:, None, None]
    index = (plane * height + y[:, None]) * width + x
    return index.flatten().to(device=device, dtype=torch.int32), height, width


def _pack_kv(k: torch.Tensor, v: torch.Tensor, h: int, w: int) -> torch.Tensor:
    x = torch.stack((k, v), dim=0).squeeze(1).permute(0, 2, 3, 4, 1).contiguous()
    if x.shape[2:4] != (h, w):
        x = F.pad(x, (0, 0, 0, w - x.size(3), 0, h - x.size(2)))
    return x


def take(merged, indices):
    return merged.view(-1, 1280).index_select(0, indices).view(2, 61, 1, 2040, 1280)


def spatial_attention(m, x, layout):
    b, c, t, h, w = x.shape
    if not ((b, c, t) == (1, 1280, 61) and 0 < h <= layout[1] and 0 < w <= layout[2]):
        raise ValueError("Unsupported XVAE tensor layout in spatial_attention")
    n = m.norm(x)
    q = m._to_bt_hw_c(m.q(n), w)
    kp, vp = m.k(n), m.v(n)
    idx, max_h, max_w = layout
    send = _pack_kv(kp, vp, max_h, max_w)
    merged = collectives.all_gather(send.view(-1), 0, m._size(x.device), m.vae_group)
    value = take(merged, idx)
    k, v = value.unbind(0)
    a = F.scaled_dot_product_attention(q, k, v)
    out = a.view(b, t, h, w, c).permute(0, 4, 1, 2, 3).contiguous()
    return x + m.proj_out(out)


def scale_for(norm):
    # C0 lanes first. Eight identical copies of each scale feed vector broadcasts.
    values = norm.gamma.detach().bfloat16().float()
    return values.view(-1, 16).t().reshape(-1, 1).expand(-1, 8).contiguous()


def _balance_columns(x, block):
    # Shift the boundaries of 16/16/16/16/14/14/14/14 to 15 columns.
    rank = block._rank(x.device)
    col = rank % 8
    right = min(col + 1, 7 - col)
    left = min(col, 8 - col)
    if right:
        collectives.send(x[..., -right:].contiguous(), rank + 1, block.vae_group)
        x = x[..., :-right]
    if left:
        edge = collectives.recv(x.new_empty((*x.shape[:-1], left)), rank - 1, block.vae_group)
        x = torch.cat((edge, x), dim=-1)
    return x.contiguous()


class VideoDecoder:
    def __init__(self, vae, device, local_group=None):
        self.vae = vae
        self.cube = vae_video_stream(device)
        self.local_group = local_group
        rows, cols = vae._coords(device)[2:]
        self.kv_layout = _kv_layout(device, rows, cols)
        self.width = 120 // cols
        self.pixel_index = kernels.rgb_index(device, 8 * self.width)
        dec = vae.decoder

        def residual_ops(blocks):
            return [op for b in blocks for op in (("a", b.norm1, b.conv1), ("b", b.norm2, b.conv2))]

        self.front = residual_ops(dec.up_blocks[4:7])
        self.lead_ops = residual_ops(dec.up_blocks[8:11])
        self.stages = steps(dec)
        self.weights = {}
        self.scales = {}
        self.bias = {}
        self.zoom = {}
        self.masks = {}
        for i in (7, 11, 15):
            up = dec.up_blocks[i]
            self.zoom[i] = torch_npu.npu_format_cast(up.spatial[1].weight, 33)
            if i != 15:
                self.zoom["time", i] = torch_npu.npu_format_cast(up.temporal.conv.weight, 33)
        for _, norm, op in self.lead_ops + self.stages:
            if norm is None:
                continue
            w = torch_npu.npu_format_cast(op.conv.weight, 33)
            self.weights[op] = w
            self.scales[op] = scale_for(norm)
        for kind, _, op in self.stages:
            if kind in ("a", "b"):
                self.bias[id(self.weights[op])] = op.conv.bias.float().contiguous()

    def _conv(self, x, w, b):
        bias = self.bias.get(id(w))
        if bias is None or x.size(2) != 26:
            return F.conv3d(x, w, b)
        _, c, _, h, width = x.shape
        out = kernels.alloc((1, c, 24, h - 2, width - 2), x)
        kernels.ops.conv24(x, w, bias, out)
        return out

    def decode(self, latent, schedule_audio):
        # At the first upsample the four partitions become 49, 48, 24.
        heads = [[24, 1], [24], [12]]
        groups = [[24, 1], [24], [24], [24], [24]]
        ranges = ((0, 1), (2,), (3,))
        needs = ((0, 1), (2,), (3,), (4,), (5,))
        shift = len(heads) + sum(map(len, heads))
        widths = sum(groups, [])
        na = len(widths)
        nb = na + len(groups)
        starts = [0] + list(accumulate(map(sum, groups)))
        stops = [0] + list(accumulate(TAIL))
        vae = self.vae
        dec = vae.decoder
        cube = self.cube
        main = torch.npu.current_stream(latent.device)
        latent_part = vae.split(latent.to(vae.compute_dtype))
        x = streaming.conv(dec.conv_in, latent_part)
        for layer in dec.mid_blocks:
            x = (
                streaming.residual(layer, x)
                if isinstance(layer, ResidualBlock)
                else spatial_attention(layer, x, self.kv_layout)
            )
        for layer in dec.up_blocks[:3]:
            x = streaming.residual(layer, x)
        up3 = dec.up_blocks[3]
        x = streaming.balance_rows(streaming.upsample(up3, x), up3)
        if self.width == 15:
            x = _balance_columns(x, up3)
        h1 = x.size(3)
        h2, h3 = 2 * h1, 4 * h1
        w1 = self.width
        w2, w3 = 2 * w1, 4 * w1
        if x.shape != (1, 1280, 61, h1, w1):
            raise ValueError("Unsupported XVAE tensor layout in decode")
        seed = x
        hs = sum(heads, [])
        early = [Slice(q) for q in x.split(hs, dim=2)]
        cells = len(early)
        hw = [Slice(None) for _ in heads]
        begin = [0] + list(accumulate(map(sum, heads)))
        cut = [0] + list(accumulate(widths))
        grid = kernels.alloc((1, 1280, 61, h1, w1), seed)
        layer7 = kernels.alloc((1, 640, 121, h2, w2), seed)
        up7 = dec.up_blocks[7]
        schedule_audio()
        pre = [Slice(None) for _ in widths]
        mids = [Slice(None) for _ in groups]
        final = [Slice(None) for _ in TAIL]
        ops = self.stages
        up = dec.up_blocks[11]
        weights, scales = self.weights, self.scales
        hist = {}
        masks = self.masks
        fences = deque()
        # Only used as time-major storage. The next band can read the last two inputs.
        planes = kernels.alloc((1, 640, 121, h2, w2), seed)
        joined = kernels.alloc((1, 320, 241, h3, w3), planes)

        # copy_planes and residual_add take BF16 element offsets.
        plane1, plane2, plane3 = 1280 * h1 * w1, 640 * h2 * w2, 320 * h3 * w3

        def copy(src, si, dst, di, n, plane):
            kernels.ops.copy_planes(src, si * plane, dst, di * plane, n * plane)

        def submit(p, pad, w, b, padding=0):
            cube.wait_event(main.record_event())
            with torch.npu.stream(cube):
                pad.record_stream(cube)
                p.value = F.conv3d(pad, w, b, padding=padding) if padding else self._conv(pad, w, b)
                p.ready = cube.record_event()
            fences.append(p.ready)
            if len(fences) > 5:
                fences.popleft().synchronize()

        def wait(p):
            if p.ready is not None:
                main.wait_event(p.ready)
                p.value.record_stream(main)
                p.ready = None
            return p.value

        for i, j in _schedule():
            if i < cells:
                p = early[i]
                kind, norm, op = self.front[j]
                x = wait(p)
                if kind == "a":
                    if p.skip is not None:
                        x = x + p.skip
                    p.skip = x
                a = op.exchange(F.silu(norm(x)), pad=True)
                prev = hist.get(op)
                pad = F.pad(a, (0, 0, 0, 0, 2, 0)) if prev is None else torch.cat((prev, a), dim=2)
                hist[op] = pad[:, :, -2:].contiguous()
                submit(p, pad, op.conv.weight, op.conv.bias)
                continue
            if i < shift:
                k = i - cells
                offset = begin[k]
                n = begin[k + 1] - offset
                total = n + (2 if k else 0)
                length = 2 * n - int(k == 0)
                local = hw[k]
                if j == 0:
                    pos = offset
                    for index0 in ranges[k]:
                        q = early[index0]
                        got = kernels.packed(wait(q) + q.skip)
                        copy(got, 0, grid, pos, hs[index0], plane1)
                        pos += hs[index0]
                        q.value = q.skip = None
                    local.skip = kernels.alloc((1, 1280, total, h1, w1), grid)
                    copy(grid, pos - total, local.skip, 0, total, plane1)
                    submit(local, local.skip, self.zoom["time", 7], up7.temporal.conv.bias, 0 if k else (2, 0, 0))
                elif j == 1:
                    v = kernels.packed(wait(local))
                    raw = torch.empty((length, 80, h1, w1, 16), dtype=seed.dtype, device=seed.device)
                    if not k:
                        copy(local.skip, 0, raw, 0, 1, plane1)
                        copy(v, 2, raw, 1, length - 1, plane1)
                    else:
                        copy(v, 0, raw, 0, length, plane1)
                    padded = kernels.one_border(up7, kernels.one_border(up7, raw, "w"), "h")
                    if not (tuple(padded.shape) == (length, 80, (h1 + 2), w1 + 2, 16)):
                        raise ValueError("Unsupported XVAE tensor layout in decode")
                    doubled = kernels.alloc((1, 1280, length, h2 + 4, w2 + 4), seed)
                    row, _ = kernels.get_maps(seed.device, w1, 2)
                    kernels.ops.repeat_rows(padded, doubled, row)
                    submit(local, doubled, self.zoom[7], up7.spatial[1].bias)
                else:
                    v = kernels.packed(wait(local))
                    if k:
                        pair = kernels.alloc((1, 1280, n + 1, h1, w1), seed)
                        copy(local.skip, 1, pair, 0, n + 1, plane1)
                        temp = kernels.alloc((1, 640, length + 1, h2 + 2, w2 + 2), seed)
                        if not (v.shape == (1, 640, length, h2 + 2, w2 + 2)):
                            raise ValueError("Unsupported XVAE tensor layout in decode")
                        copy(v, 0, temp, 0, 1, 640 * (h2 + 2) * (w2 + 2))
                        copy(v, 0, temp, 1, length, 640 * (h2 + 2) * (w2 + 2))
                        y = kernels.add(pair, temp, 2)
                    else:
                        y = kernels.add(local.skip, v, 2)
                    copy(y, int(k > 0), layer7, 2 * offset - int(k > 0), length, plane2)
                    local.skip = local.value = None
                continue
            i -= shift
            if i < na:
                p = pre[i]
                if j == 0:
                    p.value = kernels.alloc((1, 640, widths[i], h2, w2), grid)
                    copy(layer7, cut[i], p.value, 0, widths[i], plane2)
                kind, _, op = self.lead_ops[j]
                w, gamma = weights[op], scales[op]
                pad = kernels.edge_input(wait(p), p, op, gamma, hist, kind)
                submit(p, pad, w, op.conv.bias)
                continue
            if i < nb:
                k = i - na
                p = mids[k]
                offset = starts[k]
                size = starts[k + 1] - offset
                old = 2 if k else 0
                t = size + old
                count = 2 * t - 1
                if j == 0:
                    place = offset
                    for ix in needs[k]:
                        q = pre[ix]
                        v = kernels.packed(wait(q))
                        if not (v.shape == q.skip.shape and v.size(2) == widths[ix]):
                            raise ValueError("Unsupported XVAE tensor layout in decode")
                        kernels.ops.residual_add(v, q.skip, planes, place * plane2)
                        place += widths[ix]
                        q.value = q.skip = None
                    if not (place == starts[k + 1]):
                        raise ValueError("Unsupported XVAE tensor layout in decode")
                    p.skip = kernels.alloc((1, 640, t, h2, w2), planes)
                    copy(planes, offset - old, p.skip, 0, t, plane2)
                    submit(p, p.skip, self.zoom["time", 11], up.temporal.conv.bias, 0 if k else (2, 0, 0))
                elif j == 1:
                    # Same temporal phase order as time_lead. First output comes from the input.
                    v = kernels.packed(wait(p))
                    if k:
                        # Temporal Conv3D has no padding here. First pair depends on the preceding two real planes.
                        if not (tuple(v.shape) == (1, 1280, size, h2, w2)):
                            raise ValueError("Unsupported XVAE tensor layout in decode")
                        count = 2 * size
                        raw = torch.empty((count, 40, h2, w2, 16), device=latent.device, dtype=planes.dtype)
                        copy(v, 0, raw, 0, count, plane2)
                    else:
                        if not (tuple(v.shape) == (1, 1280, t + 2, h2, w2)):
                            raise ValueError("Unsupported XVAE tensor layout in decode")
                        raw = torch.empty((count, 40, h2, w2, 16), device=latent.device, dtype=planes.dtype)
                        copy(p.skip, 0, raw, 0, 1, plane2)
                        copy(v, 2, raw, 1, count - 1, plane2)
                    padded = kernels.one_border(up, kernels.one_border(up, raw, "w"), "h")
                    if not (padded.is_contiguous() and tuple(padded.shape) == (count, 40, h2 + 2, w2 + 2, 16)):
                        raise ValueError("Unsupported XVAE tensor layout in decode")
                    doubled = kernels.alloc((1, 640, count, h3 + 4, w3 + 4), planes)
                    row, _ = kernels.get_maps(planes.device, w2, 2)
                    kernels.ops.repeat_rows(padded, doubled, row)
                    submit(p, doubled, self.zoom[11], up.spatial[1].bias)
                else:
                    v = kernels.packed(wait(p))
                    if k:
                        # Leave one leading slot so the existing shortcut kernel uses both phases of each real plane.
                        count = 2 * size + 1
                        pair = kernels.alloc((1, 640, size + 1, h2, w2), planes)
                        copy(p.skip, 1, pair, 0, size + 1, plane2)
                        y0 = kernels.alloc((1, 320, count, h3 + 2, w3 + 2), planes)
                        if not (tuple(v.shape) == (1, 320, count - 1, h3 + 2, w3 + 2)):
                            raise ValueError("Unsupported XVAE tensor layout in decode")
                        copy(v, 0, y0, 0, 1, 320 * (h3 + 2) * (w3 + 2))
                        copy(v, 0, y0, 1, count - 1, 320 * (h3 + 2) * (w3 + 2))
                        y = kernels.add(pair, y0, 2)
                    else:
                        y = kernels.add(p.skip, v, 2)
                    first = 2 * offset - 1 if k else 0
                    trim = 1 if k else 0
                    if not (first + count - trim == 2 * starts[k + 1] - 1):
                        raise ValueError("Unsupported XVAE tensor layout in decode")
                    copy(y, trim, joined, first, count - trim, plane3)
                    p.skip = p.value = None
                continue
            batch = i - nb
            n = TAIL[batch]
            p = final[batch]
            if j == 0:
                p.value = kernels.alloc((1, 320, n, h3, w3), joined)
                copy(joined, stops[batch], p.value, 0, n, plane3)
            x = wait(p)
            if j == 14:
                tile = kernels.rgb(x, self.pixel_index)
                p.value = None
                yield streaming.assemble_frames(vae, tile, latent, self.local_group, balanced=True)
                continue
            kind, _, op = ops[j]
            if kind == "up":
                p.value = merge_up(op, x, p.skip, self.zoom[15], cube, p)
                continue
            if j == 7:
                x = finish_spatial(x, p.skip)
                p.skip = None
            if kind == "b":
                pad = kernels.fused_input(x, op, scales[op], hist, masks)
            else:
                pad = kernels.edge_input(x, p, op, scales[op], hist, kind)
            submit(p, pad, weights[op], op.conv.bias)
