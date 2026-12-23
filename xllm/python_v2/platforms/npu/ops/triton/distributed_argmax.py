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

"""Exchange the best score and local token per row across vocabulary shards."""

import torch
import triton
import triton.language as tl

from xllm.python_v2.platforms.npu.ops.distributed.communication import tp_all_gather


@triton.jit
def _pack_candidates(scores, indices, pairs, rows, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < rows
    values = tl.load(scores + offsets, valid, 0).to(tl.float32)
    ids = tl.load(indices + offsets, valid, 0).to(tl.int32)
    tl.store(pairs + offsets, values.to(tl.int32, bitcast=True), valid)
    tl.store(pairs + rows + offsets, ids, valid)


@triton.jit
def _select_tokens(pairs, tokens, rows, WIDTH: tl.constexpr, TP: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < rows
    best = tl.load(pairs + offsets, valid, 0).to(tl.float32, bitcast=True)
    winner = tl.load(pairs + rows + offsets, valid, 0)
    # Shards are contiguous in vocabulary order. Keep the earlier ID on ties.
    for rank in tl.static_range(1, TP):
        pos = rank * 2 * rows + offsets
        score = tl.load(pairs + pos, valid, 0).to(tl.float32, bitcast=True)
        token = tl.load(pairs + pos + rows, valid, 0) + rank * WIDTH
        take = score > best
        winner = tl.where(take, token, winner)
        best = tl.where(take, score, best)
    tl.store(tokens + offsets, winner, valid)


def tp_argmax(logits: torch.Tensor, world_size: int) -> torch.Tensor:
    """Select global greedy tokens with one eight-byte candidate per rank and row."""
    rows, width = logits.shape
    scores, indices = logits.max(dim=-1)
    pairs = logits.new_empty((2, rows), dtype=torch.int32)
    block = 128
    grid = (triton.cdiv(rows, block),)
    _pack_candidates[grid](scores, indices, pairs, rows, block)
    gathered = tp_all_gather(pairs, dim=0, world_size=world_size)
    tokens = logits.new_empty(rows, dtype=torch.int64)
    _select_tokens[grid](gathered, tokens, rows, width, world_size, block)
    return tokens
