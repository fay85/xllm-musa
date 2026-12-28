# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen4 paged decode with the single-request MATE reduction order."""

import math
from functools import cache

import torch

from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.musa.execution_metadatas.qsa_metadata import PagedQsaRows

from . import fa3_kernels


@cache
def _musa_mp_count(device_index: int) -> int:
    return int(torch.musa.get_device_properties(device_index).multi_processor_count)


@cache
def _packed_decode_tile(width: int, ratio: int, dim: int, element_size: int) -> int | None:
    """Use the custom scheduler only for MATE's known packed metadata layout."""
    try:
        from mate.jit.attention.fmha.fmha_get_metadata import _get_metadata_kernel_config
    except ImportError:
        return None
    try:
        layout = _get_metadata_kernel_config(width, ratio, dim, dim, element_size, None, False, False, False)
    except TypeError:
        return None
    if not isinstance(layout, tuple) or len(layout) != 10:
        return None
    tile_m, tile_n, _, _, key_dim, value_dim, _, _, _, packed = layout
    if not packed or (key_dim, value_dim) != (dim, dim) or tile_n != 64 or width * ratio > tile_m:
        return None
    return tile_n


def _build_batch_invariant_decode_scheduler(
    query: torch.Tensor,
    keys: torch.Tensor,
    lengths: torch.Tensor,
    width: int,
    capacity: int,
) -> tuple[torch.Tensor, int] | None:
    """Plan each request as an independent MATE launch, with fixed graph storage."""
    heads, dim = query.shape[1:]
    page_size, kv_heads = keys.shape[1:3]
    if query.dtype != torch.bfloat16 or dim != 256 or page_size % 64 or kv_heads not in (1, 2) or heads % kv_heads:
        return None
    tile_n = _packed_decode_tile(width, heads // kv_heads, dim, query.element_size())
    mps = _musa_mp_count(query.device.index)
    if tile_n is None or mps < 2 * kv_heads:
        return None

    # With one packed M tile and <=2 KV heads, MATE's get_num_splits
    # considers only a single wave. Its first candidate with >=85% of
    # peak efficiency is ceil(0.85 * min(K tiles, MPs / KV heads)).
    wave = min(128, mps // kv_heads)
    max_blocks = (capacity + tile_n - 1) // tile_n
    if max_blocks <= 4:
        return None
    static_splits = (min(max_blocks, wave) * 85 + 99) // 100

    # Main plans C1 with the live KV length on every graph replay. Use
    # that same length for each row, including the dense part of mixed QSA.
    blocks = ((lengths + tile_n - 1) // tile_n).clamp_min(1)
    limit = (blocks.clamp_max(wave) * 85 + 99) // 100
    per_mp = torch.ceil(blocks.float() * (1.1 * kv_heads) / mps).to(torch.int32).clamp_min(1)
    splits = torch.minimum((blocks + per_mp - 1) // per_mp, limit)
    splits = torch.where(lengths <= fa3_kernels.SINGLE_SPLIT_DECODE_MAX_LEN, 1, splits)
    # Each 64-token K/V tile occupies 64 KiB. MATE groups up to 24
    # such tiles in L2 and rounds down to a power of two heads.
    batch = lengths.numel()
    stride = (batch + 3) // 4 * 4
    plan = lengths.new_zeros((4, stride), dtype=torch.int32)
    plan[0, :batch] = splits
    plan[1, :batch] = torch.arange(batch, device=lengths.device, dtype=torch.int32)
    plan[2, :batch] = 1
    if kv_heads == 1:
        plan[3, :batch] = 1
    else:
        plan[3, :batch] = torch.where(blocks <= 12 * splits, 2, 1)
    return plan.flatten(), static_splits


def _combine_batch_size(query: torch.Tensor, width: int, batch_size: int) -> int:
    # MATE changes its FP32 combine tree at 1/2 and 2 waves of 16x64 CTAs.
    # Keep each launch in the single-request tile regime without changing
    # MATE's process-wide device properties.
    mps = _musa_mp_count(query.device.index)
    ctas = math.ceil(width * query.size(1) / 16) * math.ceil(query.size(2) / 64)
    if 2 * ctas <= mps:
        return min(batch_size, mps // (2 * ctas))
    if ctas <= 2 * mps:
        return min(batch_size, 2 * mps // ctas)
    return batch_size


def paged_decode(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    batch: PagedQsaRows,
    metadata: PagedAttentionMetadata,
    scale: float,
) -> torch.Tensor | None:
    """Return None for geometries outside the MATE packed GQA path."""
    width = metadata.max_query_len
    count = batch.lengths.numel()
    if (
        query.device.type != "musa"
        or keys.dtype != query.dtype
        or keys.shape != values.shape
        or len(query) != count * width
        or not count
    ):
        return None
    capacity = metadata.max_seq_len if metadata.is_graph else batch.kv_length
    group = _combine_batch_size(query, width, count)
    outputs = []
    for first in range(0, count, group):
        end = min(first + group, count)
        lengths = batch.lengths[first:end]
        table = batch.table[first:end]
        rows = query[first * width : end * width]
        geometry = ("qwen4", batch.rows.start, first, end, width, capacity, query.shape[1:], keys.shape[1:])
        plan = metadata.decode_plans.get(geometry)
        if plan is None:
            plan = _build_batch_invariant_decode_scheduler(rows, keys, lengths, width, capacity)
            if plan is None:
                return None
            metadata.decode_plans[geometry] = plan
        scheduler, splits = plan
        if width == 1:
            output = fa3_kernels.paged_decode_attention(
                rows, keys, values, lengths, table, scale, scheduler, num_splits=splits
            )
        else:
            output = fa3_kernels.paged_prefill_attention(
                rows,
                keys,
                values,
                lengths,
                table,
                batch.boundaries[: end - first + 1],
                width,
                scale,
                True,
                scheduler,
                num_splits=splits,
            )
        outputs.append(output)
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
