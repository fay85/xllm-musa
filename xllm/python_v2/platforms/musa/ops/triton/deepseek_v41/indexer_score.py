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

"""DSV4.1 indexer scoring with BF16 outputs and optional FP32 accumulation."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from xllm.python_v2.platforms.musa.ops.triton.deepseek_v41.common import (
    compile_without_launch,
    ensure_triton_cache_dir,
    require,
)

HEAD_DIM = 128
QUERY_HEADS = 32


# Prefill shards can start at any visible-length offset. Keep their offsets
# and changing sequence lengths out of the JIT key, including one-row tails.
@triton.jit(do_not_specialize=["visible_lengths", "number_keys", "number_queries", "committed"])
def indexer_score_kernel(
    query: tl.tensor,
    keys: tl.tensor,
    weights: tl.tensor,
    output: tl.tensor,
    visible_lengths: tl.tensor,
    number_keys: tl.tensor,
    number_queries: tl.tensor,
    committed: tl.tensor,
    FP32_ACCUM: tl.constexpr = False,
) -> None:
    query_heads = tl.program_id(0) * 64 + tl.arange(0, 64)
    key_columns = tl.program_id(1) * 128 + tl.arange(0, 128)
    inner = tl.arange(0, 128)
    valid_query_heads = query_heads < number_queries * 32
    valid_keys = (key_columns < number_keys) & (key_columns < committed)
    query_tile = tl.load(
        query + query_heads[:, None] * 128 + inner[None, :],
        valid_query_heads[:, None],
        0.0,
    )
    key_tile = tl.load(
        keys + key_columns[None, :] * 128 + inner[:, None],
        valid_keys[None, :],
        0.0,
    )
    scores = tl.dot(query_tile, key_tile)
    if not FP32_ACCUM:
        scores = scores.to(tl.bfloat16).to(tl.float32)
    head_weights = tl.load(weights + query_heads, valid_query_heads, 0.0).to(tl.float32)
    weighted = tl.maximum(scores, 0.0) * head_weights[:, None]
    if not FP32_ACCUM:
        weighted = weighted.to(tl.bfloat16).to(tl.float32)
    reduced = tl.sum(tl.reshape(weighted, (2, 32, 128)), axis=1).to(tl.bfloat16).to(tl.float32)
    rows = tl.program_id(0) * 2 + tl.arange(0, 2)
    valid_rows = rows < number_queries
    visible = tl.load(visible_lengths + rows, valid_rows, 0)
    reduced = tl.where(key_columns[None, :] < visible[:, None], reduced, float("-inf"))
    tl.store(
        output + rows[:, None] * number_keys + key_columns[None, :],
        reduced,
        valid_rows[:, None] & (key_columns[None, :] < number_keys),
    )


def _visible_lengths(positions: torch.Tensor, committed: int, ratio: int) -> torch.Tensor:
    return torch.floor_divide(positions + 1, ratio).clamp(0, committed).to(torch.int32).contiguous()


def _check_score_inputs(
    query: torch.Tensor, keys: torch.Tensor, weights: torch.Tensor, positions: torch.Tensor
) -> None:
    require(
        query.dim() == 3 and tuple(query.shape[1:]) == (QUERY_HEADS, HEAD_DIM), "indexer query must be [rows, 32, 128]"
    )
    require(keys.dim() == 2 and keys.shape[1] == HEAD_DIM, "indexer keys must be [keys, 128]")
    require(tuple(weights.shape) == (query.shape[0], QUERY_HEADS), "indexer weights must be [rows, 32]")
    require(tuple(positions.shape) == (query.shape[0],), "indexer positions must be [rows]")
    require(
        query.dtype == torch.bfloat16 and keys.dtype == torch.bfloat16 and weights.dtype == torch.bfloat16,
        "indexer query/keys/weights must be bfloat16",
    )
    require(positions.dtype in (torch.int64, torch.int32), "indexer positions must be int32/int64")
    require(
        query.is_contiguous() and keys.is_contiguous() and weights.is_contiguous() and positions.is_contiguous(),
        "indexer inputs must be contiguous",
    )


def indexer_score(
    query: torch.Tensor,
    keys: torch.Tensor,
    weights: torch.Tensor,
    positions: torch.Tensor,
    committed: int,
    ratio: int = 1,
    visible_prepared: torch.Tensor | None = None,
    *,
    fp32_accum: bool = False,
) -> torch.Tensor:
    """Score every query row against the first ``committed`` keys."""
    _check_score_inputs(query, keys, weights, positions)
    require(ratio in (1, 2), "indexer ratio must be 1 or 2")
    require(0 <= committed <= keys.shape[0], "indexer committed out of range")
    ensure_triton_cache_dir()
    output = torch.empty((query.shape[0], keys.shape[0]), dtype=torch.float32, device=query.device)
    if output.numel() == 0:
        return output
    if committed == 0:
        output.fill_(float("-inf"))
        return output
    visible = visible_prepared if visible_prepared is not None else _visible_lengths(positions, committed, ratio)
    require(
        visible.dtype == torch.int32 and visible.is_contiguous(), "indexer visible lengths must be contiguous int32"
    )
    number_keys = int(keys.shape[0])
    number_queries = int(query.shape[0])
    indexer_score_kernel[((number_queries + 1) // 2, (number_keys + 127) // 128, 1)](
        query, keys, weights, output, visible, number_keys, number_queries, int(committed), FP32_ACCUM=fp32_accum
    )
    if committed < number_keys:
        # The kernel only reads committed keys, so the tail never scored.
        output[:, committed:].fill_(float("-inf"))
    return output


def indexer_score_warmup() -> None:
    """Compile both the prefill and verify score variants."""
    bf16 = torch.empty(0, dtype=torch.bfloat16)
    arguments = (
        bf16.reshape(0, QUERY_HEADS, HEAD_DIM),
        bf16.reshape(0, HEAD_DIM),
        bf16.reshape(0, QUERY_HEADS),
        torch.empty(0, dtype=torch.float32),
        torch.empty(0, dtype=torch.int32),
        0,
        0,
        0,
    )
    for fp32_accum in (False, True):
        compile_without_launch(indexer_score_kernel, (1, 1, 1), arguments, FP32_ACCUM=fp32_accum)


__all__ = [
    "indexer_score",
    "indexer_score_kernel",
    "indexer_score_warmup",
]
