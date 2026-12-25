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

"""Optional BF16 XVAE kernels for spatial tiles supported by the packed decoder.

The logical shape stays NCTHW. Physical storage is NDC1HWC0, so a
whole time plane can be copied without unpacking the channel tiles.
"""

from __future__ import annotations

from functools import lru_cache

import torch
import torch.distributed as dist

from xllm.python.distributed import collectives
from xllm.python.parallel.vae_parallel import vae_extent

ops = torch.ops.xllm_ops

try:
    import torch_npu
except (ImportError, OSError):
    torch_npu = None


def supports_grid(rows: int, cols: int, height: int, width: int) -> bool:
    available = getattr(ops, "xvae_available", None)
    return (
        available is not None
        and available()
        and cols in (4, 8)
        and width % (16 * cols) == 0
        and 6 <= width // (16 * cols) <= 30
        and all(3 <= vae_extent(height // 16, i, rows)[1] <= 34 for i in range(rows))
    )


@lru_cache(maxsize=9)  # Three upsampling stages per resolution.
def get_maps(device, w, r):
    row = torch.arange((w + 2) * 16, dtype=torch.int32).view(-1, 16)
    ix = row.repeat_interleave(2, dim=0).repeat(2, 1) * 2
    col = torch.arange(2 * w, dtype=torch.int32)[None, :, None]
    parity = torch.arange(2, dtype=torch.int32)[:, None, None]
    offset = ((2 * parity + col % 2) * w + col // 2) * 16
    groups = torch.arange(2 * r * 16, dtype=torch.int32).view(2 * r, 1, 1, 16) // (2 * r)
    ip = (offset[None] + groups) * 2
    return ix.to(device), ip.to(device)


def alloc(shape, x):
    return torch_npu.empty_with_format(list(shape), device=x.device, dtype=x.dtype, acl_format=32)


def pack_weight(weight: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(weight, 33)


def is_packed(x):
    fmt = torch_npu.get_npu_format(x)
    return fmt == 32 or "NDC1HWC0" in str(fmt)


def packed(x):
    if not (x.dtype == torch.bfloat16 and x.size(0) == 1 and x.size(1) % 16 == 0):
        raise ValueError("Unsupported XVAE tensor layout in packed")
    if not is_packed(x):
        if not x.is_contiguous() or x.storage_offset():
            z = torch.empty(tuple(x.shape), device=x.device, dtype=x.dtype)
            z.copy_(x)
            x = z
        x = torch_npu.npu_format_cast(x, 32)
        if not is_packed(x):
            raise ValueError("Unsupported XVAE tensor layout in packed")
    return x


def add(x, y, r):
    _, c, t, h, w = x.shape
    frames = (t - 1) * r + 1
    _, idx = get_maps(x.device, w, r)
    z = alloc((1, c // 2, frames, 2 * h, 2 * w), x)
    ops.xvae_phase_add(x, y, z, idx, r)
    return z


@lru_cache(maxsize=3)
def rgb_index(device: torch.device, width: int) -> torch.Tensor:
    pixels = torch.arange(width * 12, dtype=torch.int32).view(2, width, 2, 3)
    # per row, 12 active channels out of each 16
    iy = torch.arange(2, dtype=torch.int32).view(2, 1, 1, 1)
    ix = torch.arange(width, dtype=torch.int32).view(1, width, 1, 1)
    return (2 * (ix * 16 + iy * 6 + pixels % 6)).contiguous().to(device)


def rgb(x, idx):
    t = x.size(2)
    if not is_packed(x):
        x = torch_npu.npu_format_cast(x, 32)
    y = torch.empty((t, x.size(3) * 2, x.size(4) * 2, 3), device=x.device, dtype=torch.uint8)
    ops.xvae_pack_rgb(x, y, idx)
    return y


def neighbors(m, lo: torch.Tensor, hi: torch.Tensor, axis: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Exchange both edges concurrently. Height still follows width for corners."""
    lo, hi = lo.contiguous(), hi.contiguous()
    left, right, prev_rank, next_rank = m._neighbors(lo.device, axis)
    group = collectives.named_group(m.vae_group, lo.device)
    low = torch.empty_like(lo) if left else torch.zeros_like(lo)
    high = torch.empty_like(hi) if right else torch.zeros_like(hi)
    works = []
    if left:
        works.append(dist.irecv(low, group=group, group_src=prev_rank))
        works.append(dist.isend(lo, group=group, group_dst=prev_rank))
    if right:
        works.append(dist.isend(hi, group=group, group_dst=next_rank))
        works.append(dist.irecv(high, group=group, group_src=next_rank))
    for work in works:
        work.wait()
    return low, high


def one_border(m, x, axis):
    """One-pixel exchange before nearest interpolation. Height carries the corners."""
    dim = -2 if axis == "w" else -3
    lo = x.narrow(dim, 0, 1)
    hi = x.narrow(dim, x.size(dim) - 1, 1)
    low, high = neighbors(m, lo, hi, axis)
    return torch.cat([low, x, high], dim=dim)


def fused_input(x, op, scale, cache, masks):
    _, c, t, h, w = x.shape
    x = packed(x)
    if (h, w) not in masks:
        r, col, rows, cols = op._coords(x.device)
        v = torch.ones((h, w), dtype=torch.float32)
        if r == 0:
            v[0] = 0
        if r == rows - 1:
            v[-1] = 0
        if col == 0:
            v[:, 0] = 0
        if col == cols - 1:
            v[:, -1] = 0
        masks[h, w] = v.to(x.device) if (r in (0, rows - 1) or col in (0, cols - 1)) else None
    m = masks[h, w]
    out = torch_npu.empty_with_format([1, c, t + 2, h, w], dtype=x.dtype, device=x.device, acl_format=32)
    old = cache.get(op)
    ops.xvae_masked_norm(x, out, scale, m, old)
    cache[op] = out
    return out


def edge_input(x, p, op, gamma, cache, kind):
    _, c, t, h, w = x.shape
    x = packed(x)
    r = 2 if kind == "a" and c != 640 else 1
    skip = p.skip if kind != "b" else None
    saved = x if skip is None else alloc(x.shape, x)
    padded = alloc((1, c, t + 2, h + 2 * r, w + 2 * r), x)
    old = cache.get(op)
    # Separate, contiguous mailboxes. Only the two outside rows or columns take part in HCCL.
    lr = torch.empty((2, t, c // 16, h, r, 16), device=x.device, dtype=x.dtype)
    tb = torch.empty((2, t, c // 16, r, w, 16), device=x.device, dtype=x.dtype)
    ops.xvae_residual_halo(x, padded, skip, saved, gamma, lr, tb, old, r)
    lft, rgt = neighbors(op, lr[0], lr[1], "w")
    # Send full upper and lower strips with corners from the width exchange.
    top = torch.cat((lft[:, :, :r], tb[0], rgt[:, :, :r]), 3)
    bottom = torch.cat((lft[:, :, -r:], tb[1], rgt[:, :, -r:]), 3)
    up, down = neighbors(op, top, bottom, "h")
    ops.xvae_fill_halo(padded, lft, rgt, up, down, r)
    cache[op] = padded
    if kind == "a":
        p.skip = saved
    elif kind == "last":
        p.skip = None
    return padded
