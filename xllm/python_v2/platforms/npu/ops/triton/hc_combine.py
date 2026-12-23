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

"""Hyper-connection gated residual combine.

Implements ``out = residual + gate ⊗ block_output`` as a single Triton kernel.
Computes in fp32 with a single rounding, which is bitwise identical to ``torch.addcmul``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _hc_combine_kernel(
    res_ptr,
    block_ptr,
    gate_ptr,
    out_ptr,
    stride_res,
    stride_block,
    stride_gate,
    stride_out,
    HC: tl.constexpr,
    HC_PAD: tl.constexpr,
    HC_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1)

    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_inner = offs_inner < HC_DIM
    offs_hc = tl.arange(0, HC_PAD)
    offs = offs_hc[:, None] * HC_DIM + offs_inner[None, :]
    mask = mask_inner[None, :] & (offs_hc[:, None] < HC)

    gate = tl.load(gate_ptr + row * stride_gate + offs_hc)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    res = tl.load(res_ptr + row * stride_res + offs, mask, other=0.0)

    out = res.to(tl.float32) + block.to(tl.float32)[None, :] * gate.to(tl.float32)[:, None]
    tl.store(out_ptr + row * stride_out + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


_BLOCK_SIZE = 512


def _row_stride(t: torch.Tensor) -> int | None:
    """Row stride when ``t`` has stride(-1)==1 and uniform rows (all dims
    between the first and last are contiguous); ``None`` otherwise."""
    if t.stride(-1) != 1:
        return None
    row = t.stride(-2) if t.dim() >= 2 else t.numel()
    acc = t.shape[-1]
    for i in range(t.dim() - 2, 0, -1):
        if t.stride(i) != acc:
            return None
        acc *= t.shape[i]
    return row


def hc_combine(residual: torch.Tensor, output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor | None:
    """Fused ``residual + output ⊗ gate`` injection (vLLM-aligned).

    ``residual``: (..., streams * hidden); ``output``: (..., hidden);
    ``gate``: (..., streams). Returns ``None`` when triton is unavailable or the
    layout is unsupported (caller should fall back to ``torch.addcmul``).
    """
    streams, hidden = gate.shape[-1], output.shape[-1]
    numel = residual.numel()
    rows = numel // (streams * hidden)
    if numel % (streams * hidden) != 0 or output.numel() != rows * hidden or gate.numel() != rows * streams:
        return None
    stride_res = _row_stride(residual)
    stride_block = _row_stride(output)
    stride_gate = _row_stride(gate)
    if stride_res is None or stride_block is None or stride_gate is None:
        return None

    out2 = torch.empty(rows, streams * hidden, dtype=residual.dtype, device=residual.device)
    grid = (rows, triton.cdiv(hidden, _BLOCK_SIZE))
    _hc_combine_kernel[grid](
        residual,
        output,
        gate,
        out2,
        stride_res,
        stride_block,
        stride_gate,
        streams * hidden,
        HC=streams,
        HC_PAD=triton.next_power_of_2(streams),
        HC_DIM=hidden,
        BLOCK_SIZE=_BLOCK_SIZE,
    )
    return out2.view(residual.shape)
