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

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_verify import Dsv41VerifyCacheJournal

# Each entry occupies a pointer and a row count in the fused SWA kernel.
_MAX_BATCHED_PATHS = 64
_SIDE_INDICES_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


def _cached_side_indices(positions: torch.Tensor, depth: int) -> torch.Tensor:
    device = positions.device
    if isinstance(device, torch.device):
        key = (device, depth)
        cached = _SIDE_INDICES_CACHE.get(key)
        if cached is None:
            cached = positions.new_tensor((*range(depth + 1), 4, 5), dtype=torch.int64)
            _SIDE_INDICES_CACHE[key] = cached
        return cached
    return positions.new_tensor((*range(depth + 1), 4, 5), dtype=torch.int64)


@dataclass(frozen=True, slots=True)
class Dsv41TreeRequest:
    start: int
    depth: int | None
    side_indices: torch.Tensor | None

    @property
    def paths(self) -> tuple[tuple[int, ...], ...]:
        if self.depth is None:
            return ((0, 1, 2, 3, 4, 5),)
        return ((0, 1, 2, 3), (*range(self.depth + 1), 4, 5))

    def select(self, value: torch.Tensor, path: int) -> torch.Tensor:
        if self.side_indices is None:
            return value
        if path == 0:
            return value[:4]
        return value.index_select(0, self.side_indices)

    def combine(self, results: Sequence[torch.Tensor]) -> torch.Tensor:
        if self.depth is None:
            return results[0]
        return torch.cat((results[0], results[1][self.depth + 1 :]), dim=0)

    def accepted_path(self, emitted: int, winner: int) -> int:
        if winner == 0 and 1 <= emitted <= len(self.paths[0]):
            return 0
        if self.depth is not None and emitted in (self.depth + 2, self.depth + 3):
            if winner == emitted + 10 * self.depth:
                return 1
        raise ValueError("DSV4.1 tree winner and accepted prefix do not match its verify layout")


@dataclass(frozen=True, slots=True)
class Dsv41TreeBatch:
    width: int
    paths: tuple[tuple[int, int], ...]
    rows: torch.Tensor
    requests: torch.Tensor


@dataclass(frozen=True, slots=True, eq=False)
class Dsv41PackedTreeRows:
    """One tree's compressed rows and sparse picks, shared across dependent layers."""

    source_layer: int
    window: int
    selection: tuple[torch.Tensor, ...]
    rows: torch.Tensor
    picks: torch.Tensor

    def matches(self, source_layer: int, window: int, selection: tuple[torch.Tensor, ...]) -> bool:
        # Each source publishes fresh tensors. Keep references to both branches
        # so allocator reuse cannot masquerade as an unchanged selection.
        return (
            self.source_layer == source_layer
            and self.window == window
            and len(self.selection) == len(selection)
            and all(old is new for old, new in zip(self.selection, selection, strict=True))
        )


class Dsv41TreeVerify:
    """Journal of path-local writes to scheduler-owned caches for one Q6 batch."""

    def __init__(
        self, request_ids: Sequence[str], positions: torch.Tensor, starts: Sequence[int], widths: Sequence[int]
    ) -> None:
        if tuple(widths) != (6,) * len(starts):
            raise ValueError("DSV4.1 tree verify requires a Q6 row group per request")
        self.journal = Dsv41VerifyCacheJournal(request_ids, widths)
        if positions.ndim == 2:
            positions = positions[0]
        if positions.shape != (6 * len(starts),):
            raise ValueError("DSV4.1 tree positions must match the packed Q6 rows")
        self._positions = positions
        self._starts = tuple(starts)
        self._requests: tuple[Dsv41TreeRequest, ...] | None = None
        self._batches: tuple[Dsv41TreeBatch, ...] | None = None
        self.packed: Dsv41PackedTreeRows | None = None
        # Keep synchronous validation for CPU tensors; defer GPU D2H until first
        # access (typically post-sync finish()) so unified Q6 replay avoids a
        # pre-replay host stall.
        if positions.device.type == "cpu":
            self._materialize_requests()

    @property
    def starts(self) -> tuple[int, ...]:
        return self._starts

    @property
    def num_requests(self) -> int:
        return len(self._starts)

    def _materialize_requests(self) -> tuple[Dsv41TreeRequest, ...]:
        if self._requests is not None:
            return self._requests
        packed = self._positions.reshape(-1, 6).cpu().tolist()
        plans: list[Dsv41TreeRequest] = []
        depths = {(4, 5): None, (1, 2): 0, (2, 3): 1}
        for start, rows in zip(self._starts, packed, strict=True):
            if rows[:4] != list(range(start, start + 4)):
                raise ValueError("DSV4.1 tree main rows need consecutive positions")
            tail = (rows[4] - start, rows[5] - start)
            if tail not in depths:
                raise ValueError("DSV4.1 tree tail must be linear, depth-0 or depth-1")
            depth = depths[tail]
            side_idx = None if depth is None else _cached_side_indices(self._positions, depth)
            plans.append(Dsv41TreeRequest(start, depth, side_idx))
        self._requests = tuple(plans)
        return self._requests

    @property
    def requests(self) -> tuple[Dsv41TreeRequest, ...]:
        return self._materialize_requests()

    @property
    def batches(self) -> tuple[Dsv41TreeBatch, ...]:
        if self._batches is None:
            plans = self._materialize_requests()
            self._batches = self._group_paths(self._positions) if len(plans) > 1 else ()
        return self._batches

    def _group_paths(self, positions: torch.Tensor) -> tuple[Dsv41TreeBatch, ...]:
        # A fused read requires consecutive positions within each causal path.
        groups: dict[int, list[tuple[int, int]]] = {}
        for request, plan in enumerate(self.requests):
            for path, rows in enumerate(plan.paths):
                groups.setdefault(len(rows), []).append((request, path))
        batches = []
        for width, group in groups.items():
            for start in range(0, len(group), _MAX_BATCHED_PATHS):
                paths = group[start : start + _MAX_BATCHED_PATHS]
                indices = [6 * request + row for request, path in paths for row in self.requests[request].paths[path]]
                batches.append(
                    Dsv41TreeBatch(
                        width,
                        tuple(paths),
                        positions.new_tensor(indices, dtype=torch.int64),
                        positions.new_tensor([request for request, _ in paths], dtype=torch.int64),
                    )
                )
        return tuple(batches)

    def finish(self, request_ids: Sequence[str], accepted: torch.Tensor, winners: torch.Tensor) -> None:
        if winners.device.type != "cpu" or winners.dtype != torch.int64 or winners.shape != (len(self.requests),):
            raise ValueError("DSV4.1 tree commit requires CPU int64 branch winners")
        lengths = self.journal.accepted_lengths(request_ids, accepted)
        paths = [
            plan.accepted_path(emitted, winner)
            for plan, emitted, winner in zip(self.requests, lengths, winners.tolist(), strict=True)
        ]
        self.journal.commit(lengths, paths)
