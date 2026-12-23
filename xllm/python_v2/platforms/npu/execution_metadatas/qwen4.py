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

"""Request-level QSA paging for Qwen4 target verification and MTP decode."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.npu.ops.cache import LayerCache


@dataclass(frozen=True)
class Qwen4Paging:
    slot_mapping: torch.Tensor
    block_table: torch.Tensor | None
    is_prefill: bool = False
    is_chunked_prefill: bool = False


@dataclass(frozen=True)
class Qwen4Inputs:
    caches: tuple[LayerCache, ...]
    attention: object
    dp_token_counts: tuple[int, ...] = ()
    layer_shared_cache: dict[tuple, tuple] = field(default_factory=dict, compare=False)


class Qwen4PagingBuilder:
    """Keep a stable slot vector and a bounded table per captured capacity."""

    metadata_type = Qwen4Inputs

    def __init__(self, max_length: int, width: int, dp_size: int = 1) -> None:
        self._dp_size = dp_size
        self._max_length = max_length
        self._width = width
        self._caches: tuple[LayerCache, ...] = ()

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> Qwen4PagingBuilder:
        return cls(
            int(config["max_position_embeddings"]), int(config.get("query_width", 1)), int(config.get("dp_size", 1))
        )

    def bind_kv_caches(self, caches: Sequence[LayerCache]) -> None:
        self._caches = tuple(caches)

    def build(self, input_batch: InputBatch, metadata: object) -> Qwen4Inputs:
        counts = tuple(metadata.dp_execution_token_counts) if self._dp_size > 1 else ()
        return Qwen4Inputs(self._caches, metadata, counts)

    def allocate_persistent(self, input_batch: InputBatch, metadata: object) -> Qwen4Inputs:
        rows = input_batch.num_tokens_after_padding
        device = input_batch.input_ids.device
        slots = torch.full((rows,), -1, dtype=torch.int32, device=device)
        # The grouped verification layout owns its request table. Draft and
        # ordinary decode have one query per request and need a separate table.
        table = None
        if self._width == 1:
            page = next(cache.key.size(1) for cache in self._caches if cache.key is not None)
            columns = (self._max_length + page - 1) // page
            table = torch.zeros((rows, columns), dtype=torch.int32, device=device)
        # All DP replicas replay the agreed bucket, even with different live row counts.
        return Qwen4Inputs(self._caches, Qwen4Paging(slots, table), (rows,) * self._dp_size)

    def update_persistent(self, persistent: Qwen4Inputs, input_batch: InputBatch, metadata: object) -> None:
        paging = persistent.attention
        rows = 0 if input_batch.is_dummy else input_batch.num_tokens
        if rows:
            paging.slot_mapping[:rows].copy_(metadata.slot_mapping.flatten(), non_blocking=True)
        paging.slot_mapping[rows:].fill_(-1)
        table = paging.block_table
        if table is not None:
            if rows:
                source = metadata.block_table
                if source is None or source.size(0) != rows or source.size(1) > table.size(1):
                    raise ValueError("Qwen4 decode page table does not fit the captured capacity")
                table[:rows, : source.size(1)].copy_(source, non_blocking=True)
            table[rows:].zero_()
