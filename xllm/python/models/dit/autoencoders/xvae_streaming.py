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

"""Chunked XVAE decoding and distributed RGB frame assembly."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import torch
import torch.nn.functional as F

from xllm.python.distributed import collectives
from xllm.python.models.dit.autoencoders.autoencoder_kl_xvae import CausalConv3d, ResidualBlock, UpsampleBlock
from xllm.python.npu_streams import vae_video_stream
from xllm.python.parallel.vae_parallel import vae_extent

DEVICE_SIZES = ((1088, 1920), (704, 1280), (448, 768))


def _with_history(op, x: torch.Tensor, history: dict[CausalConv3d, torch.Tensor]) -> torch.Tensor:
    """Keep exactly two causal inputs, including exchanged spatial borders."""
    previous = history.get(op)
    x = F.pad(x, (0, 0, 0, 0, 2, 0)) if previous is None else torch.cat((previous, x), dim=2)
    history[op] = x[:, :, -2:].clone(memory_format=torch.contiguous_format)
    return x


def conv(op: CausalConv3d, x: torch.Tensor, history=None) -> torch.Tensor:
    """Run a causal 3x3x3 convolution with unit stride and spatial halos."""
    parallel = op.vae_parallel_enabled(x.device)
    rows = op._coords(x.device)[2] if parallel else 1
    if history is None:
        if rows == 1 or not op._fold_temporal_pad:
            return op(x)
        frames = x.size(2)
        x = op.exchange(x, pad=True)
        return F.conv3d(x, op.conv.weight, op.conv.bias, padding=(2, 0, 0))[:, :, :frames]

    if parallel:
        x = op.exchange(x, pad=True)
    # A width-only split still needs vertical padding inside the convolution.
    padding = (0, int(rows == 1), int(not parallel))
    return F.conv3d(_with_history(op, x, history), op.conv.weight, op.conv.bias, padding=padding)


def residual(block: ResidualBlock, x: torch.Tensor, history=None) -> torch.Tensor:
    h = conv(block.conv1, F.silu(block.norm1(x)), history)
    h = conv(block.conv2, F.silu(block.norm2(h)), history)
    return h + (block.nin_shortcut(x) if block.nin_shortcut is not None else x)


def _video_pair(block, pair: list[torch.Tensor], history: dict[CausalConv3d, torch.Tensor]) -> list[torch.Tensor]:
    """Overlap the two time slices, preserving causal order within each convolution."""
    device = pair[0].device
    main = torch.npu.current_stream(device)
    compute = vae_video_stream(device)
    row, col, rows, cols = block.conv1._coords(device)
    values = pair
    ready = [None] * len(pair)
    for norm, op in ((block.norm1, block.conv1), (block.norm2, block.conv2)):
        outputs = []
        for index, x in enumerate(values):
            if ready[index] is not None:
                main.wait_event(ready[index])
            x = F.silu(norm(x))
            if op is block.conv1:
                # Two valid 3x3 convolutions consume a single two-pixel exchange.
                x = op.exchange(x, pad=True, halo=2)
            else:
                # The first convolution also produced a border outside the image.
                # These pixels must be zero before the second convolution.
                if row == 0:
                    x[:, :, :, 0, :].zero_()
                if row == rows - 1:
                    x[:, :, :, -1, :].zero_()
                if col == 0:
                    x[..., 0].zero_()
                if col == cols - 1:
                    x[..., -1].zero_()
            x = _with_history(op, x, history)
            compute.wait_event(main.record_event())
            with torch.npu.stream(compute):
                x.record_stream(compute)
                y = F.conv3d(x, op.conv.weight, op.conv.bias)
                y.record_stream(main)
                outputs.append(y)
                ready[index] = compute.record_event()
        values = outputs
    main.wait_event(ready[-1])
    return [y + x for x, y in zip(pair, values, strict=True)]


def upsample(block: UpsampleBlock, x: torch.Tensor) -> torch.Tensor:
    """Delay channel replication until the shortcut is in its final spatial layout."""
    b, channels, frames, height, width = x.shape
    if channels % 8 or frames > (128 if block.temporal_upsample else 48):
        if not block.temporal_upsample:
            return block._forward_spatial_sliced(x, 48)
        return block._forward_temporal_sliced(x) if frames > 128 else block._forward_temporal_full(x)
    time_factor = 2 if block.temporal_upsample else 1
    shortcut = x.view(b, time_factor, 2, 2, -1, frames, height, width)
    shortcut = shortcut.permute(0, 4, 5, 1, 6, 2, 7, 3).contiguous()
    shortcut = shortcut.view(b, -1, frames * time_factor, height * 2, width * 2)
    if block.temporal_upsample:
        shortcut = shortcut[:, :, 1:]
    shortcut = shortcut.unsqueeze(2).expand(-1, -1, block.repeats, -1, -1, -1)
    shortcut = shortcut.reshape(b, -1, shortcut.size(3), height * 2, width * 2)

    hidden = block._temporal_first(x) if block.temporal_upsample else x
    hidden = block.exchange(hidden, pad=False)
    _, _, t, h, w = hidden.shape
    # Exact 2x nearest-neighbour interpolation along the two spatial axes.
    hidden = hidden.view(b, channels, t, h, 1, w, 1).expand(-1, -1, -1, -1, 2, -1, 2)
    hidden = block.spatial[1](hidden.reshape(b, channels, t, 2 * h, 2 * w))
    return block.trim_halo(hidden, per_side=2) + shortcut


def balance_spatial(x: torch.Tensor, block: UpsampleBlock, height: int, width: int) -> torch.Tensor:
    """Move excess rows/columns to the next tile after the first 2x upsample."""
    rank = block._rank(x.device)
    row, col, rows, cols = block._coords(x.device)
    for axis, length, index, parts, stride in ((3, height, row, rows, cols), (4, width, col, cols, 1)):
        if length % parts == 0:
            continue
        # These grids need at most one adjacent transfer per boundary.
        start, count = vae_extent(length, index, parts)
        target, size = vae_extent(2 * length, index, parts)
        receive = 2 * start - target
        send = receive + 2 * count - size
        if send:
            keep = x.size(axis) - send
            collectives.send(x.narrow(axis, keep, send).contiguous(), rank + stride, block.vae_group)
            x = x.narrow(axis, 0, keep)
        if receive:
            shape = list(x.shape)
            shape[axis] = receive
            edge = collectives.recv(x.new_empty(shape), rank - stride, block.vae_group)
            x = torch.cat((edge, x), dim=axis)
        x = x.contiguous()
    return x


def _head(decoder, z, spatial):
    x = conv(decoder.conv_in, z)
    for block in decoder.mid_blocks:
        x = residual(block, x) if isinstance(block, ResidualBlock) else block(x)
    for block in decoder.up_blocks[: decoder.tail_start]:
        if isinstance(block, ResidualBlock):
            x = residual(block, x)
        else:
            x = upsample(block, x)
            if spatial:
                x = balance_spatial(x, block, *spatial)
                spatial = None
    return x


def _tail(decoder, x, history, tiled):
    # Two-convolution exchanges require a spatial grid. Width-only groups
    # use a separate exchange for each convolution.
    parts = list(x.split(24, dim=2)) if tiled else [x]
    for block in decoder.up_blocks[decoder.tail_start :]:
        if isinstance(block, UpsampleBlock):
            parts = [upsample(block, part) for part in parts]
        elif tiled:
            parts = _video_pair(block, parts, history)
        else:
            parts = [residual(block, parts[0], history)]
    outputs = [conv(decoder.conv_out, F.silu(decoder.norm_out(part)), history) for part in parts]
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)


def supports_device_frames(vae, device: torch.device, height: int, width: int, frames: int, fps: float) -> bool:
    """The decoder grid belongs to the VAE group, independently of the DiT mesh."""
    _, _, rows, cols = vae._coords(device)
    return (
        (height, width) in DEVICE_SIZES
        and (frames, fps) == (241, 24)
        and (vae.scale_factor_spatial, vae.scale_factor_temporal) == (32, 4)
        and vae.decoder.tail_start is not None
        and rows <= height // vae.scale_factor_spatial
        and cols <= width // vae.scale_factor_spatial
    )


def assemble_frames(vae, tile, latent, local_group=None, *, balanced=False, root_only=False):
    """Exchange space for time. Pad transport only, never the decoded image."""
    rank = vae._rank(tile.device)
    row, _, rows, cols = vae._coords(tile.device)
    count, height, width, channels = tile.shape
    scale = vae.scale_factor_spatial
    if balanced:
        heights = [vae_extent(2 * latent.size(-2), i, rows)[1] * (scale // 2) for i in range(rows)]
        widths = [vae_extent(2 * latent.size(-1), i, cols)[1] * (scale // 2) for i in range(cols)]
    else:
        heights = [vae_extent(latent.size(-2), i, rows)[1] * scale for i in range(rows)]
        widths = [vae_extent(latent.size(-1), i, cols)[1] * scale for i in range(cols)]

    if local_group is not None:
        rows = local_group.size() // cols
        start = row // rows * rows
        heights = heights[start : start + rows]
    elif count == 1 or root_only:
        if rank:
            collectives.send(tile, 0, vae.vae_group)
            return None
        parts = [tile]
        for peer in range(1, rows * cols):
            shape = (count, heights[peer // cols], widths[peer % cols], channels)
            parts.append(collectives.recv(tile.new_empty(shape), peer, vae.vae_group))
        return torch.cat([torch.cat(parts[i : i + cols], dim=2) for i in range(0, len(parts), cols)], dim=1)

    size = rows * cols
    per_rank = (count + size - 1) // size
    if height != heights[0] or width != widths[0] or count != per_rank * size:
        padded = tile.new_zeros((per_rank * size, heights[0], widths[0], channels))
        padded[:count, :height, :width].copy_(tile)
        tile = padded
    if local_group is None:
        blocks = collectives.all_to_all(tile, size, vae.vae_group)
    else:
        blocks = torch.empty_like(tile)
        torch.distributed.all_to_all_single(blocks, tile, group=local_group)
    blocks = blocks.view(rows, cols, per_rank, heights[0], widths[0], channels)
    blocks = blocks.permute(2, 0, 3, 1, 4, 5)
    if heights[0] == heights[-1] and widths[0] == widths[-1]:
        return blocks.reshape(per_rank, rows * heights[0], cols * widths[0], channels)
    stripes = []
    for i, h in enumerate(heights):
        stripes.append(torch.cat([blocks[:, i, :h, j, :w] for j, w in enumerate(widths)], dim=2))
    return torch.cat(stripes, dim=1)


def decode_rgb_frames(
    vae,
    latent: torch.Tensor,
    after_head_callback: Callable[[], None] | None = None,
    *,
    slice_frames: int = 48,
    local_group=None,
    root_only=False,
) -> Iterator[torch.Tensor | None]:
    """Yield complete RGB frames distributed in presentation order within each host."""
    decoder = vae.decoder
    z = vae.split(latent.to(vae.compute_dtype))
    rows, cols = vae._coords(z.device)[2:]
    balanced = rows > 1 and cols in (4, 8) and rows <= 8
    spatial = latent.shape[-2:] if balanced else None
    h = _head(decoder, z, spatial) if rows > 1 else decoder.forward_head(z)
    if after_head_callback is not None:
        after_head_callback()
    history: dict[CausalConv3d, torch.Tensor] = {}
    for start in range(0, h.size(2), slice_frames):
        chunk = h[:, :, start : start + slice_frames]
        chunk = _tail(decoder, chunk, history, rows > 1)
        # Quantization is pointwise. Unpatchify directly into interleaved RGB.
        pixels = (chunk.float() / 2 + 0.5).clamp_(0, 1).mul_(255).to(torch.uint8)
        _, _, frames, height, width = pixels.shape
        patch = vae.patch_size
        rgb = pixels.view(patch, patch, 3, frames, height, width)
        rgb = rgb.permute(3, 4, 0, 5, 1, 2).contiguous().view(frames, height * patch, width * patch, 3)
        yield assemble_frames(vae, rgb, latent, local_group, balanced=balanced, root_only=root_only)
