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

"""Per-rank token ownership for FlashComm and expert routing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch


@dataclass(frozen=True, slots=True)
class EpSpTokenLayout:
    """EP-wide row layout supplementing the local shard in SpMetadata.

    ``active_rows`` excludes dummy rows in eager execution. Graph layouts
    retain bucket rows; per-step token validity is carried by feature masks.
    """

    dispatch_counts: tuple[int, ...]
    active_rows: int
    ep_rank: int
    dispatch_rows: int
    variable: bool
    compacted: bool
    dp_size: int

    @classmethod
    def from_token_counts(
        cls,
        execution_counts: Sequence[int],
        raw_counts: Sequence[int],
        *,
        tp_size: int,
        tp_rank: int,
        dp_size: int,
        dp_rank: int,
        compacted: bool,
    ) -> EpSpTokenLayout:
        if tp_size <= 0 or dp_size <= 0:
            raise ValueError("EP/SP parallel sizes must be positive")
        if not 0 <= tp_rank < tp_size or not 0 <= dp_rank < dp_size:
            raise ValueError("invalid EP/SP TP or DP coordinates")
        for counts, name in ((execution_counts, "DP execution"), (raw_counts, "raw DP execution")):
            if not isinstance(counts, Sequence) or any(not isinstance(count, Integral) for count in counts):
                raise TypeError(f"{name} token counts must be a host integer sequence")
            if len(counts) != dp_size:
                raise RuntimeError(f"expected {dp_size} {name} token counts, got {tuple(counts)}")
            if any(count < 0 for count in counts):
                raise RuntimeError(f"{name} token counts must be non-negative, got {tuple(counts)}")
        if any(raw > execution for raw, execution in zip(raw_counts, execution_counts)):
            raise RuntimeError("raw DP execution token counts must fit the execution rows")
        capacity_counts = tuple(
            max(1, (int(count) + tp_size - 1) // tp_size) for count in execution_counts for _ in range(tp_size)
        )
        valid_counts = tuple(
            min(capacity, max(0, int(raw_counts[rank // tp_size]) - (rank % tp_size) * capacity))
            for rank, capacity in enumerate(capacity_counts)
        )
        ep_rank = dp_rank * tp_size + tp_rank
        dispatch_counts = tuple(max(1, count) for count in valid_counts) if compacted else capacity_counts
        return cls(
            dispatch_counts=dispatch_counts,
            active_rows=valid_counts[ep_rank],
            ep_rank=ep_rank,
            dispatch_rows=max(dispatch_counts),
            variable=len(set(dispatch_counts)) != 1,
            compacted=compacted,
            dp_size=dp_size,
        )


@dataclass(frozen=True, slots=True)
class SpMetadata:
    """Execution-time row layout for one sequence-parallel TP shard.

    ``execution_rows`` is the full token capacity consumed by the model.  It
    includes ACL graph padding and scheduler dummy rows; request validity is
    represented separately by the global EP layout and feature-specific masks.
    """

    execution_rows: int
    tp_size: int
    tp_rank: int
    local_rows: int
    valid_rows: int
    local_offset: int
    padded_rows: int
    ep_layout: EpSpTokenLayout | None = None

    @classmethod
    def from_execution_rows(
        cls,
        execution_rows: int,
        tp_size: int,
        tp_rank: int,
        *,
        ep_layout: EpSpTokenLayout | None = None,
    ) -> SpMetadata:
        if execution_rows < 0:
            raise ValueError("sequence-parallel execution rows must be non-negative")
        if tp_size <= 0 or not 0 <= tp_rank < tp_size:
            raise ValueError("invalid sequence-parallel TP coordinates")
        local_rows = max(1, (execution_rows + tp_size - 1) // tp_size)
        local_offset = tp_rank * local_rows
        valid_rows = min(local_rows, max(0, execution_rows - local_offset))
        return cls(
            execution_rows=execution_rows,
            tp_size=tp_size,
            tp_rank=tp_rank,
            local_rows=local_rows,
            valid_rows=valid_rows,
            local_offset=local_offset,
            padded_rows=local_rows * tp_size,
            ep_layout=ep_layout,
        )


class SpMetadataBuilder:
    """Build model-visible sequence-parallel row layouts."""

    metadata_type = SpMetadata

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, object],
    ) -> SpMetadataBuilder | None:
        device = str(config.get("device", "cuda")).split(":", 1)[0]
        tp_size = int(config.get("tp_size", 1))
        if device not in ("npu", "privateuseone") or not config.get("sequence_parallel_enabled", False):
            return None
        return cls(
            tp_size=tp_size,
            tp_rank=int(config.get("tp_rank", 0)),
            dp_size=int(config.get("dp_size", 1)),
            dp_rank=int(config.get("dp_rank", 0)),
        )

    def __init__(self, tp_size: int, tp_rank: int, dp_size: int = 1, dp_rank: int = 0) -> None:
        if tp_size <= 0 or not 0 <= tp_rank < tp_size:
            raise ValueError(f"invalid SP TP geometry: size={tp_size}, rank={tp_rank}")
        if dp_size <= 0 or not 0 <= dp_rank < dp_size:
            raise ValueError(f"invalid SP DP geometry: size={dp_size}, rank={dp_rank}")
        self._tp_size = tp_size
        self._tp_rank = tp_rank
        self._dp_size = dp_size
        self._dp_rank = dp_rank

    def build(
        self,
        input_batch: InputBatch,
        metadata: object,
    ) -> SpMetadata:
        self._validate_batch(input_batch, graph=False)
        expected_valid_rows = 0 if input_batch.is_dummy else input_batch.num_tokens
        execution_counts = self._host_counts(metadata, "dp_execution_token_counts")
        raw_counts = self._host_counts(metadata, "raw_dp_execution_token_counts")
        if self._dp_size == 1:
            execution_counts = execution_counts or (input_batch.num_tokens,)
            raw_counts = raw_counts or (expected_valid_rows,)
        ep_layout = EpSpTokenLayout.from_token_counts(
            execution_counts,
            raw_counts,
            tp_size=self._tp_size,
            tp_rank=self._tp_rank,
            dp_size=self._dp_size,
            dp_rank=self._dp_rank,
            compacted=True,
        )
        if execution_counts[self._dp_rank] != input_batch.num_tokens:
            raise RuntimeError("DP execution token count does not match the local input")
        if raw_counts[self._dp_rank] != expected_valid_rows:
            raise RuntimeError("raw DP execution token count disagrees with InputBatch real token semantics")
        return SpMetadata.from_execution_rows(input_batch.num_tokens, self._tp_size, self._tp_rank, ep_layout=ep_layout)

    def allocate_persistent(
        self,
        input_batch: InputBatch,
        metadata: object,
    ) -> SpMetadata:
        del metadata
        self._validate_batch(input_batch, graph=True)
        return self._graph_layout(input_batch.num_tokens_after_padding)

    def _graph_layout(self, token_capacity: int) -> SpMetadata:
        bucket_counts = (token_capacity,) * self._dp_size
        ep_layout = EpSpTokenLayout.from_token_counts(
            bucket_counts,
            bucket_counts,
            tp_size=self._tp_size,
            tp_rank=self._tp_rank,
            dp_size=self._dp_size,
            dp_rank=self._dp_rank,
            compacted=False,
        )
        return SpMetadata.from_execution_rows(token_capacity, self._tp_size, self._tp_rank, ep_layout=ep_layout)

    def update_persistent(
        self,
        persistent_metadata: object,
        input_batch: InputBatch,
        metadata: object,
    ) -> None:
        del metadata
        if not isinstance(persistent_metadata, SpMetadata):
            raise TypeError("SP received invalid persistent metadata")
        self._validate_batch(input_batch, graph=True)
        token_capacity = input_batch.num_tokens_after_padding
        ep_layout = persistent_metadata.ep_layout
        expected = SpMetadata.from_execution_rows(token_capacity, self._tp_size, self._tp_rank, ep_layout=ep_layout)
        if (
            persistent_metadata != expected
            or ep_layout is None
            or ep_layout.compacted
            or ep_layout.variable
            or ep_layout.dp_size != self._dp_size
            or ep_layout.dispatch_counts != (expected.local_rows,) * (self._dp_size * self._tp_size)
            or ep_layout.active_rows != expected.valid_rows
            or ep_layout.dispatch_rows != expected.local_rows
            or ep_layout.ep_rank != self._dp_rank * self._tp_size + self._tp_rank
        ):
            raise ValueError("SP graph layout does not match its persistent capacity")

    @staticmethod
    def _host_counts(metadata: object, name: str) -> tuple[int, ...]:
        counts = getattr(metadata, name, ())
        if not isinstance(counts, Sequence) or any(not isinstance(count, Integral) for count in counts):
            raise TypeError(f"{name} must be a host integer sequence")
        return tuple(int(count) for count in counts)

    @staticmethod
    def _validate_batch(input_batch: InputBatch, *, graph: bool) -> None:
        token_capacity = input_batch.num_tokens_after_padding
        if input_batch.num_tokens < 0 or token_capacity < input_batch.num_tokens:
            raise ValueError("SP execution rows must fit the input capacity")
        if input_batch.input_ids.ndim != 1 or input_batch.input_ids.shape[0] != token_capacity:
            raise ValueError("SP input rows do not match the InputBatch capacity")
        if input_batch.positions.ndim not in (1, 2):
            raise ValueError("SP positions must be one- or two-dimensional")
        position_rows = (
            input_batch.positions.shape[0] if input_batch.positions.ndim == 1 else input_batch.positions.shape[-1]
        )
        if position_rows != token_capacity:
            raise ValueError("SP positions do not match the InputBatch capacity")
        if graph:
            if token_capacity <= 0:
                raise ValueError("SP graph token capacity must be positive")
            if input_batch.is_padding is None or input_batch.is_padding.shape != (token_capacity,):
                raise ValueError("SP graph execution requires a padding mask matching its capacity")
            if input_batch.is_padding.dtype != torch.bool:
                raise TypeError("SP graph padding mask must use bool")
            if input_batch.is_padding.device != input_batch.input_ids.device:
                raise ValueError("SP graph padding mask must be on the input device")
        elif input_batch.num_tokens_after_padding != input_batch.num_tokens or input_batch.is_padding is not None:
            raise ValueError("eager SP requires an unpadded InputBatch")
