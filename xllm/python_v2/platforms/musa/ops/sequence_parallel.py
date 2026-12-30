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

"""MUSA FlashComm1 sequence-parallel token sharding, all-gather, and reduce-scatter."""

from __future__ import annotations

import torch

from .distributed.communication import all_gather, tp_reduce_scatter


def sp_local_rows(total_rows: int, tp_size: int) -> int:
    if total_rows < 0 or tp_size < 1:
        raise ValueError("Invalid sequence-parallel group or token count")
    return (total_rows + tp_size - 1) // tp_size


def sp_shard(tensor: torch.Tensor, local_rows: int, tp_rank: int) -> torch.Tensor:
    """Slice rank-local token rows along dim 0 and zero-pad tail if needed."""
    if tensor.ndim == 0 or tp_rank < 0 or local_rows < 0 or (local_rows == 0 and tensor.size(0) > 0):
        raise ValueError("Invalid sequence-parallel shard")
    start = tp_rank * local_rows
    end = start + local_rows
    total = tensor.shape[0]
    if start >= total:
        return tensor.new_zeros((local_rows, *tensor.shape[1:]))
    piece = tensor[start : min(end, total)]
    if piece.shape[0] == local_rows:
        return piece.contiguous()
    padded = tensor.new_zeros((local_rows, *tensor.shape[1:]))
    padded[: piece.shape[0]].copy_(piece)
    return padded


def sp_all_gather(local: torch.Tensor, total_rows: int, tp_size: int) -> torch.Tensor:
    """All-gather rank-local rows along dim 0 and trim structural padding."""
    if local.ndim == 0 or local.size(0) != sp_local_rows(total_rows, tp_size):
        raise ValueError("Invalid local sequence-parallel token count")
    if tp_size == 1 or total_rows == 0:
        return local.contiguous()
    return all_gather(local, dim=0, world_size=tp_size)[:total_rows].contiguous()


def sp_reduce_scatter(full: torch.Tensor, tp_size: int) -> torch.Tensor:
    """Zero-pad to equal TP shards and reduce-scatter along dim 0."""
    if full.ndim == 0:
        raise ValueError("Sequence-parallel tensors must have a token dimension")
    local_rows = sp_local_rows(full.size(0), tp_size)
    if tp_size == 1 or local_rows == 0:
        return full.contiguous()
    padded_rows = local_rows * tp_size
    if full.shape[0] < padded_rows:
        padded = full.new_zeros((padded_rows, *full.shape[1:]))
        padded[: full.shape[0]].copy_(full)
        full = padded
    return tp_reduce_scatter(full, world_size=tp_size)
