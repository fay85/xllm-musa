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

"""Fused QSA index store + compress (pool+norm+rope) for Qwen4 on NPU.

移植自 vllm-ascend qsa_compress_groups_with_ratio/qsa_store_cache_rows 的思想
（ops/triton/qwen4_exp/qsa.py），适配 xllm 的 index cache 布局：
- cache.index 同时以 [-1, 128]（raw key bank）与 [-1, 64]（phase bank）两种视图
  别名同一块存储；每 page(128 slot) 占 192 行×128 元素：
  key 区 4 子页（key_slots = group + member*group_page），phase 区 128 行
  （phase_slots = page_id*384 + 256 + offset）。
- 池化键写入组内 member==ratio-1 的槽位（即压缩视图第 4 子页，供
  lightning_indexer 选块与 GBSA 使用）；rope 用组首成员的 phase。
两个 kernel（store 先行、compress 后读，同一 stream 保证顺序）替代 eager 的
~10 个小 kernel（index_copy_×3 + gather/mean + GroupRMSNorm + rotate + where）。
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _qsa_store_index_kernel(
    slots_ptr,
    raw_key_ptr,
    phases_ptr,
    index_ptr,
    capacity,
    SUBPAGES: tl.constexpr,
    GROUP_PAGE: tl.constexpr,
    PAGE: tl.constexpr,
    RATIO: tl.constexpr,
    INDEX_DIM: tl.constexpr,
    PHASE_DIM: tl.constexpr,
    RAW_ROW_STRIDE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    valid = (slot >= 0) & (slot < capacity)
    slot = tl.where(valid, slot, 0)
    page_id = slot // PAGE
    offset = slot % PAGE
    member = offset % RATIO
    group = page_id * SUBPAGES * GROUP_PAGE + offset // RATIO
    key_slot = group + member * GROUP_PAGE

    offs = tl.arange(0, INDEX_DIM)
    key = tl.load(raw_key_ptr + row * RAW_ROW_STRIDE + offs)
    tl.store(index_ptr + key_slot * INDEX_DIM + offs, key, mask=valid & (offs < INDEX_DIM))

    phase_row = page_id * (PAGE * (INDEX_DIM + PHASE_DIM) // PHASE_DIM) + PAGE * INDEX_DIM // PHASE_DIM + offset
    poffs = tl.arange(0, PHASE_DIM)
    phase = tl.load(phases_ptr + row * PHASE_DIM + poffs)
    tl.store(index_ptr + phase_row * PHASE_DIM + poffs, phase, mask=valid & (poffs < PHASE_DIM))


@triton.jit
def _qsa_store_prefill_index_kv_kernel(
    slots,
    raw_key,
    phases,
    index,
    capacity,
    key,
    value,
    key_cache,
    value_cache,
    RAW_STRIDE: tl.constexpr,
    KEY_STRIDE: tl.constexpr,
    VALUE_STRIDE: tl.constexpr,
):
    # Both pools use the same physical slot and capacity. Keep compression in
    # the next launch so that it sees every member written by this chunk.
    _qsa_store_index_kernel(slots, raw_key, phases, index, capacity, 6, 32, 128, 4, 128, 64, RAW_STRIDE)
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row).to(tl.int64)
    valid = (slot >= 0) & (slot < capacity)
    dims = tl.arange(0, 256)
    offset = tl.where(valid, slot, 0).to(tl.int64) * 256 + dims
    tl.store(key_cache + offset, tl.load(key + row * KEY_STRIDE + dims), mask=valid & (dims < 256))
    tl.store(value_cache + offset, tl.load(value + row * VALUE_STRIDE + dims), mask=valid & (dims < 256))


@triton.jit
def _qsa_compress_index_kernel(
    slots_ptr,
    index_ptr,
    weight_ptr,
    capacity,
    EPS: tl.constexpr,
    SUBPAGES: tl.constexpr,
    GROUP_PAGE: tl.constexpr,
    PAGE: tl.constexpr,
    RATIO: tl.constexpr,
    INDEX_DIM: tl.constexpr,
    PHASE_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    valid = (slot >= 0) & (slot < capacity)
    slot = tl.where(valid, slot, 0)
    offset = slot % PAGE
    member = offset % RATIO
    if valid & (member == RATIO - 1):
        page_id = slot // PAGE
        group = page_id * SUBPAGES * GROUP_PAGE + offset // RATIO
        key_slot = group + member * GROUP_PAGE

        # Match the three reduction segments of the Qwen4 indexer. The
        # first two are rotary partners, the remaining dimensions pass through.
        left = tl.arange(0, HALF_ROPE)
        right = left + HALF_ROPE
        tail = tl.arange(0, INDEX_DIM - ROPE_DIM) + ROPE_DIM
        sum_left = tl.zeros((HALF_ROPE,), dtype=tl.float32)
        sum_right = tl.zeros((HALF_ROPE,), dtype=tl.float32)
        sum_tail = tl.zeros((INDEX_DIM - ROPE_DIM,), dtype=tl.float32)
        for m in tl.static_range(RATIO):
            source = index_ptr + (group + m * GROUP_PAGE) * INDEX_DIM
            sum_left += tl.load(source + left).to(tl.float32)
            sum_right += tl.load(source + right).to(tl.float32)
            sum_tail += tl.load(source + tail).to(tl.float32)

        mean_left = (sum_left / RATIO).to(tl.bfloat16).to(tl.float32)
        mean_right = (sum_right / RATIO).to(tl.bfloat16).to(tl.float32)
        mean_tail = (sum_tail / RATIO).to(tl.bfloat16).to(tl.float32)
        sum_sq = tl.sum(mean_left * mean_left, 0) + tl.sum(mean_right * mean_right, 0)
        sum_sq += tl.sum(mean_tail * mean_tail, 0)
        scale = tl.rsqrt(sum_sq / INDEX_DIM + EPS)
        # The caller supplies FP32 weights with the unit offset already added.
        norm_left = (mean_left * scale * tl.load(weight_ptr + left)).to(tl.bfloat16).to(tl.float32)
        norm_right = (mean_right * scale * tl.load(weight_ptr + right)).to(tl.bfloat16).to(tl.float32)
        norm_tail = (mean_tail * scale * tl.load(weight_ptr + tail)).to(tl.bfloat16)

        # Even when the group spans chunks, use its first token's phases.
        phase_row = (
            page_id * (PAGE * (INDEX_DIM + PHASE_DIM) // PHASE_DIM) + PAGE * INDEX_DIM // PHASE_DIM + (offset - member)
        )
        phase = index_ptr + phase_row * PHASE_DIM
        cos = tl.load(phase + left).to(tl.float32)
        sin = tl.load(phase + right).to(tl.float32)
        left_cos = (norm_left * cos).to(tl.bfloat16).to(tl.float32)
        right_sin = (norm_right * sin).to(tl.bfloat16).to(tl.float32)
        right_cos = (norm_right * cos).to(tl.bfloat16).to(tl.float32)
        left_sin = (norm_left * sin).to(tl.bfloat16).to(tl.float32)

        target = index_ptr + key_slot * INDEX_DIM
        tl.store(target + left, (left_cos - right_sin).to(tl.bfloat16))
        tl.store(target + right, (right_cos + left_sin).to(tl.bfloat16))
        tl.store(target + tail, norm_tail)


def qsa_store_index_fused(
    slots: torch.Tensor,
    raw_key: torch.Tensor,
    phases: torch.Tensor,
    index_cache: torch.Tensor,
    *,
    main_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Store raw index keys and phases, optionally with sparse-prefill main KV."""
    rows = slots.numel()
    if rows == 0:
        return
    PAGE, RATIO, INDEX_DIM, PHASE_DIM = 128, 4, 128, 64
    SUBPAGES = RATIO + RATIO * PHASE_DIM // INDEX_DIM  # 6
    GROUP_PAGE = PAGE // RATIO  # 32
    capacity = index_cache.numel() // (INDEX_DIM + PHASE_DIM)
    if main_kv is not None:
        key, value, key_cache, value_cache = main_kv
        _qsa_store_prefill_index_kv_kernel[(rows,)](
            slots,
            raw_key,
            phases,
            index_cache,
            capacity,
            key,
            value,
            key_cache,
            value_cache,
            raw_key.stride(0),
            key.stride(0),
            value.stride(0),
        )
        return
    _qsa_store_index_kernel[(rows,)](
        slots,
        raw_key,
        phases,
        index_cache,
        capacity,
        SUBPAGES,
        GROUP_PAGE,
        PAGE,
        RATIO,
        INDEX_DIM,
        PHASE_DIM,
        raw_key.stride(0),
    )


def qsa_compress_index_fused(
    slots: torch.Tensor,
    index_cache: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    """kernel B：组池化 + k_layernorm + rope，写 member==ratio-1 槽位。"""
    rows = slots.numel()
    if rows == 0:
        return
    INDEX_DIM, PHASE_DIM = 128, 64
    capacity = index_cache.numel() // (INDEX_DIM + PHASE_DIM)
    _qsa_compress_index_kernel[(rows,)](
        slots,
        index_cache,
        weight,
        capacity,
        eps,
        6,
        32,
        128,
        4,
        INDEX_DIM,
        PHASE_DIM,
        64,
        32,
    )
