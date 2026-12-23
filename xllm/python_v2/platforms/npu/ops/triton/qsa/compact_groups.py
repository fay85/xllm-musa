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
#
# SPDX-License-Identifier: Apache-2.0
# Based on the packing and preparation algorithms in vLLM-Ascend's
# ops/triton/qwen4_exp/qsa.py and gbsa_input_preparation.py.

"""Compact valid LightningIndexer groups and optionally write decode KV rows."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _qsa_compact_groups_kernel(
    groups_ptr,
    visible_ptr,
    out_ptr,
    count_ptr,
    K,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    vis = tl.load(visible_ptr + row)
    limit = vis // RATIO
    offs = tl.arange(0, BLOCK)
    mask = offs < K
    g = tl.load(groups_ptr + row * K + offs, mask=mask, other=-1)
    valid = (g >= 0) & (g < limit) & mask
    v = tl.where(valid, 1, 0)
    ranks = tl.cumsum(v, axis=0)  # 含自身的前缀有效数
    count = tl.sum(v, axis=0)
    dest = tl.where(valid, ranks - 1, count + offs - ranks)
    val = tl.where(valid, g, -1)
    tl.store(out_ptr + row * K + dest, val, mask=mask)
    tl.store(count_ptr + row, count)


try:
    from triton.language.extra.cann.extension import sort as _qsa_decode_sort
except ImportError:
    _qsa_decode_sort = None


@triton.jit
def _qsa_compact_decode_order_groups_kernel(groups, visible, packed, counts):
    row = tl.program_id(0)
    full_groups = tl.load(visible + row) // 4
    # Every eligible logical group ID is exactly representable as FP32.
    # Keep stable order outside the range that this path validates.
    if full_groups <= 262145:
        columns = tl.arange(0, 512)
        indices = tl.load(groups + row * 512 + columns)
        valid = (indices >= 0) & (indices < full_groups)
        keys = tl.where(valid, indices.to(tl.float32), float("inf"))
        order = _qsa_decode_sort(keys, descending=False)
        values = tl.where(order < float("inf"), order, -1.0).to(tl.int32)
        count = tl.sum(valid.to(tl.float32), axis=0).to(tl.int32)
        tl.store(packed + row * 512 + columns, values)
        tl.store(counts + row, count)
    else:
        _qsa_compact_groups_kernel(groups, visible, packed, counts, 512, 4, 512)


def qsa_compact_groups(
    groups: torch.Tensor,
    visible: torch.Tensor,
    ratio: int = 4,
    *,
    order_groups: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """压缩 [rows, K] 组 ID：有效组前移、无效位 -1 填尾部。

    返回 (compact [rows, K] int32 与输入同 dtype 布局, count [rows] int32)。
    """
    rows, k = groups.shape
    compact = torch.empty_like(groups)
    count = torch.empty(rows, dtype=torch.int32, device=groups.device)
    if rows == 0:
        return compact, count
    block = triton.next_power_of_2(k)
    if (
        order_groups
        and _qsa_decode_sort is not None
        and k == 512
        and ratio == 4
        and groups.dtype == visible.dtype == torch.int32
        and groups.is_contiguous()
        and visible.is_contiguous()
        and visible.shape == (rows,)
    ):
        _qsa_compact_decode_order_groups_kernel[(rows,)](groups, visible, compact, count, num_warps=1)
        return compact, count
    _qsa_compact_groups_kernel[(rows,)](
        groups,
        visible,
        compact,
        count,
        k,
        ratio,
        block,
    )
    return compact, count


@triton.jit
def _qsa_pack_decode_store_kv_kernel(
    groups,
    visible,
    packed,
    counts,
    slots,
    key,
    value,
    key_cache,
    value_cache,
    capacity,
    KEY_STRIDE: tl.constexpr,
    VALUE_STRIDE: tl.constexpr,
):
    # The first `count` entries are complete groups sorted by logical ID. GBSA
    # consumes the final 0..3 tokens implicitly, using its per-query boundary.
    _qsa_compact_decode_order_groups_kernel(groups, visible, packed, counts)
    row = tl.program_id(0)
    slot = tl.load(slots + row).to(tl.int64)
    valid = (slot >= 0) & (slot < capacity)
    dims = tl.arange(0, 256)
    offset = tl.where(valid, slot, 0).to(tl.int64) * 256 + dims
    # A -1 slot denotes a padded query. Do not overwrite the first cache row.
    tl.store(key_cache + offset, tl.load(key + row * KEY_STRIDE + dims), mask=valid & (dims < 256))
    tl.store(value_cache + offset, tl.load(value + row * VALUE_STRIDE + dims), mask=valid & (dims < 256))


def has_decode_group_sort() -> bool:
    return _qsa_decode_sort is not None


def qsa_pack_decode_store_kv(
    groups: torch.Tensor,
    visible: torch.Tensor,
    slots: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack LI groups and write one BF16 KV row per active query, in one launch."""
    rows = visible.numel()
    if groups.shape != (rows, 512) or groups.dtype != torch.int32 or groups.device != visible.device:
        raise ValueError("Expected one int32 row of 512 QSA groups per decode token")
    packed = torch.empty((rows, 512), device=visible.device, dtype=torch.int32)
    counts = torch.empty(rows, device=visible.device, dtype=torch.int32)
    _qsa_pack_decode_store_kv_kernel[(rows,)](
        groups.contiguous(),
        visible.contiguous(),
        packed,
        counts,
        slots,
        key,
        value,
        key_cache,
        value_cache,
        key_cache.size(0) * key_cache.size(1),
        key.stride(0),
        value.stride(0),
        num_warps=1,
    )
    return packed, counts
