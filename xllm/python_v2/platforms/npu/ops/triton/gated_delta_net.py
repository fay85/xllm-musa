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

"""Qwen4 gates and projection layouts for the MegaGdn operator."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gdn_unpack_verify_kernel(
    src,
    qkv,
    beta,
    alpha,
    STRIDE: tl.constexpr,
    CONV: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles = tl.cdiv(CONV, TILE)
    row = pid // tiles
    tile = pid % tiles
    col = tile * TILE + tl.arange(0, TILE)
    values = tl.load(src + row * STRIDE + col, mask=col < CONV, other=0)
    tl.store(qkv + row * CONV + col, values, mask=col < CONV)
    if tile == 0:
        head = tl.arange(0, HEAD_TILE)
        tail = src + (row + 1) * STRIDE - 2 * HEADS
        b = tl.load(tail + head, mask=head < HEADS, other=0)
        a = tl.load(tail + HEADS + head, mask=head < HEADS, other=0)
        tl.store(beta + row * HEADS + head, b, mask=head < HEADS)
        tl.store(alpha + row * HEADS + head, a, mask=head < HEADS)


def unpack_verify(
    projection: torch.Tensor, conv_dim: int, heads: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack the three contiguous MegaGDN inputs while leaving Z as a strided view."""
    rows, stride = projection.shape
    if not projection.is_contiguous() or stride <= conv_dim + 2 * heads:
        raise ValueError("Qwen4 verify requires contiguous QKVZBA rows")
    qkv = projection.new_empty((rows, conv_dim))
    b = projection.new_empty((rows, heads))
    a = torch.empty_like(b)
    tile = 1024
    _gdn_unpack_verify_kernel[(rows * triton.cdiv(conv_dim, tile),)](
        projection, qkv, b, a, stride, conv_dim, heads, max(16, triton.next_power_of_2(heads)), tile
    )
    return qkv, projection[:, conv_dim : -2 * heads], b, a


@triton.jit
def _gdn_sigmoid_gate_kernel(
    output, gate, result, size, SCALE: tl.constexpr, WIDTH: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr
):
    start = tl.program_id(0) * BLOCK
    cols = tl.arange(0, BLOCK)
    offsets = start + cols
    valid = offsets < size
    value = tl.load(output + offsets, mask=valid, other=0.0).to(tl.float32)
    # Z is a strided slice of QKVZ. A tile inside one row can load it
    # contiguously instead of computing a gather index for every element.
    if STRIDE == WIDTH:
        gate_offsets = offsets
    elif WIDTH % BLOCK == 0:
        gate_offsets = (start // WIDTH * STRIDE + start % WIDTH) + cols
    else:
        gate_offsets = offsets // WIDTH * STRIDE + offsets % WIDTH
    z = tl.load(gate + gate_offsets, mask=valid, other=0.0).to(tl.float32)
    tl.store(result + offsets, value * (SCALE * tl.sigmoid(z)), mask=valid)


def apply_sigmoid_gate(output: torch.Tensor, gate: torch.Tensor, scale: float) -> torch.Tensor:
    """Undo SiLU(1) and apply sigmoid(z) in FP32 in one pass."""
    if output.shape != gate.shape or not output.is_contiguous():
        raise ValueError("Qwen4 GDN expects matching shapes and contiguous output")
    width = gate.size(-2) * gate.size(-1)
    rows = gate.view(-1, width)
    if rows.stride(1) != 1:
        raise ValueError("Qwen4 GDN requires contiguous gate features per token")
    result = torch.empty_like(output)
    size = output.numel()
    block = 1024 if gate.ndim == 4 else 4096
    _gdn_sigmoid_gate_kernel[(triton.cdiv(size, block),)](
        output, rows, result, size, scale, width, rows.stride(0), block
    )
    return result
