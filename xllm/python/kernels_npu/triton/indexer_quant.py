# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A3 INT8 indexer quantization inspired by DeepInfer's fused transform.

Retain xLLM's FP16 scale rounding and half-to-even INT8 rounding. This is an
independent INT8 implementation, rather than the upstream Ascend 950 FP8/FP4
TileLang kernel. Input finiteness follows the existing indexer contract.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_values(value: tl.tensor) -> tuple[tl.tensor, tl.tensor]:
    maximum = tl.max(tl.abs(value), 1)
    # Preserve the intermediate FP16 scale before normalizing the input.
    scale = tl.maximum((maximum / 127.0).to(tl.float16).to(tl.float32), 2.0**-24)
    rounded = tl.extra.cann.libdevice.nearbyint(value / scale[:, None])
    result = tl.minimum(tl.maximum(rounded, -127.0), 127.0).to(tl.int8)
    return result, scale


@triton.jit(do_not_specialize=["rows"])
def _quantize_rows(
    x,
    codes,
    scales,
    rows,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    column = tl.arange(0, WIDTH)
    valid_row = row < rows
    value = tl.load(x + row[:, None] * WIDTH + column[None, :], valid_row[:, None], 0).to(tl.float32)
    result, scale = _quantize_values(value)
    tl.store(codes + row[:, None] * WIDTH + column[None, :], result, valid_row[:, None])
    tl.store(scales + row, scale.to(tl.float16), valid_row)


def quantize_indexer_rows_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize contiguous BF16 [..., 128] rows with graph-stable shapes.

    The launch grid follows the actual row count. Row counts share a compiled
    kernel within each tile size; the small and large tiles compile separately.
    """
    if x.device.type != "npu" or x.dtype != torch.bfloat16 or x.ndim < 2:
        raise ValueError("Expected an NPU BF16 matrix or batch of matrices")
    if not x.is_contiguous() or x.size(-1) != 128:
        raise ValueError("Expected contiguous indexer rows with width 128")
    codes = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty(x.shape[:-1], dtype=torch.float16, device=x.device)
    rows = x.numel() // 128
    if rows:
        block_rows = 4 if rows <= 256 else 32
        _quantize_rows[(triton.cdiv(rows, block_rows),)](
            x, codes, scales, rows, WIDTH=128, BLOCK_ROWS=block_rows, enable_fp_fusion=False
        )
    return codes, scales


def can_store_indexer_key(key: torch.Tensor, slots: torch.Tensor, cache: torch.Tensor, scales: torch.Tensor) -> bool:
    """The paged cache has one 128-wide key and one scale per physical slot."""
    return (
        key.device.type == "npu"
        and key.device == slots.device == cache.device == scales.device
        and key.ndim == 2
        and key.size(1) == 128
        and key.dtype == torch.bfloat16
        and key.is_contiguous()
        and slots.shape == (key.size(0),)
        and slots.dtype in (torch.int32, torch.int64)
        and slots.is_contiguous()
        and cache.shape[2:] in ((128,), (1, 128))
        and cache.size(1) > 0
        and cache.dtype == torch.int8
        and scales.shape == (*cache.shape[:2], 1)
        and scales.dtype == torch.float16
        and cache.stride(-1) == 1
        and cache.stride(1) >= 128
        and cache.stride(0) >= cache.size(1) * cache.stride(1)
        and scales.stride(1) >= 1
        and scales.stride(0) >= scales.size(1) * scales.stride(1)
    )


@triton.jit(do_not_specialize=["capacity"])
def _store_indexer_rows(
    values: tl.tensor,
    scales: tl.tensor,
    slots: tl.tensor,
    cache: tl.tensor,
    scale_cache: tl.tensor,
    capacity: tl.tensor,
    BLOCK_SIZE: tl.constexpr,
    KEY_BLOCK_STRIDE: tl.constexpr,
    KEY_ROW_STRIDE: tl.constexpr,
    SCALE_BLOCK_STRIDE: tl.constexpr,
    SCALE_ROW_STRIDE: tl.constexpr,
    QUANTIZE: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    cols = tl.arange(0, 128)
    slot = tl.load(slots + row).to(tl.int64)
    valid = (slot >= 0) & (slot < capacity)
    safe_slot = tl.where(valid, slot, 0)
    page = safe_slot // BLOCK_SIZE
    within_page = safe_slot % BLOCK_SIZE
    value = tl.load(values + row.to(tl.int64) * 128 + cols)
    if QUANTIZE:
        codes, scale = _quantize_values(tl.reshape(value.to(tl.float32), (1, 128)))
        codes = tl.reshape(codes, (128,))
        scale = tl.sum(scale, axis=0)
    else:
        codes = value
        scale = tl.load(scales + row)
    tl.store(cache + page * KEY_BLOCK_STRIDE + within_page * KEY_ROW_STRIDE + cols, codes, valid)
    tl.store(scale_cache + page * SCALE_BLOCK_STRIDE + within_page * SCALE_ROW_STRIDE, scale, valid)


def store_indexer_key(
    key: torch.Tensor, slots: torch.Tensor, cache: torch.Tensor, scale_cache: torch.Tensor, num_tokens: int
) -> None:
    """Store committed rows, skipping padding. Each live slot belongs to one row.

    Small aligned batches quantize in the store kernel. Larger batches use the
    batched quantizer, then publish both planes with the same scatter kernel.
    """
    rows = key.size(0)
    if not rows or not cache.numel():
        return
    block_size = cache.size(1)
    quantize_in_store = (
        num_tokens <= 128
        and rows <= 128
        and block_size % 16 == 0
        and cache.stride(1) % 32 == 0
        and cache.stride(0) % 32 == 0
        and scale_cache.stride(0) % 16 == 0
        and all(t.data_ptr() % 32 == 0 for t in (key, slots, cache, scale_cache))
    )
    if quantize_in_store:
        # The QUANTIZE specialization does not read a scales input.
        values, scales = key, scale_cache
    else:
        values, scales = quantize_indexer_rows_int8(key)
    _store_indexer_rows[(rows,)](
        values,
        scales,
        slots,
        cache,
        scale_cache,
        cache.size(0) * block_size,
        BLOCK_SIZE=block_size,
        KEY_BLOCK_STRIDE=cache.stride(0),
        KEY_ROW_STRIDE=cache.stride(1),
        SCALE_BLOCK_STRIDE=scale_cache.stride(0),
        SCALE_ROW_STRIDE=scale_cache.stride(1),
        QUANTIZE=quantize_in_store,
        enable_fp_fusion=False,
    )
