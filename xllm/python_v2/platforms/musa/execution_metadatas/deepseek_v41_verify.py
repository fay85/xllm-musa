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

from bisect import bisect_right
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops


@dataclass(frozen=True, slots=True)
class Dsv41CacheRows:
    storage: torch.Tensor
    slots: torch.Tensor
    ready_after: tuple[int, ...]

    def read(self) -> torch.Tensor:
        return self.storage.index_select(0, self.slots)

    def write(self, values: torch.Tensor, count: int) -> None:
        if count:
            self.storage.index_copy_(0, self.slots[:count], values[:count])


@dataclass(frozen=True, slots=True)
class Dsv41SwaScatter:
    storage: torch.Tensor
    slots: torch.Tensor

    @property
    def ready_after(self) -> range:
        return range(1, self.slots.numel() + 1)

    def write(self, values: torch.Tensor, count: int) -> None:
        if count:
            ops.deepseek_v4_scatter_cache(self.storage, self.slots[:count], values[:count])


@dataclass(frozen=True, slots=True)
class Dsv41CompressedScatter:
    storage: torch.Tensor
    table: torch.Tensor
    starts: torch.Tensor
    ratio: int
    ready_after: range

    def write(self, values: torch.Tensor, count: int) -> None:
        if count:
            ops.deepseek_v41_paged_scatter_commit(
                self.storage, self.table, values[:count], self.starts[:count], self.ratio
            )


Dsv41PendingWrites = list[tuple[Dsv41CacheRows | Dsv41SwaScatter | Dsv41CompressedScatter, torch.Tensor]]


def _cache_slots(
    table: torch.Tensor, positions: tuple[int, ...], *, page_size: int, storage_rows: int, rolling: bool
) -> torch.Tensor:
    coords = torch.tensor(positions, dtype=torch.int64, device=table.device)
    pages = coords // page_size
    if rolling:
        pages = pages.remainder(table.numel())
    return table.flatten().index_select(0, pages).long() * storage_rows + coords.remainder(storage_rows)


def swa_cache_rows(cache: torch.Tensor, table: torch.Tensor, start: int, width: int, page_size: int) -> Dsv41CacheRows:
    positions = tuple(range(start, start + width))
    slots = _cache_slots(table, positions, page_size=page_size, storage_rows=page_size, rolling=True)
    storage = cache.flatten(0, 1) if cache.ndim == 3 else cache
    return Dsv41CacheRows(storage, slots, tuple(range(1, width + 1)))


def compressed_cache_rows(
    cache: torch.Tensor, table: torch.Tensor, start: int, width: int, ratio: int
) -> Dsv41CacheRows:
    groups = tuple(range(start // ratio, (start + width) // ratio))
    page_size = cache.shape[1]
    slots = _cache_slots(table, groups, page_size=page_size, storage_rows=page_size, rolling=False)
    ready_after = tuple((group + 1) * ratio - start for group in groups)
    return Dsv41CacheRows(cache.flatten(0, 1), slots, ready_after)


def pair_pool_rows(
    cache: torch.Tensor, swa_table: torch.Tensor, start: int, width: int, swa_page_size: int
) -> Dsv41CacheRows:
    positions = tuple(range(start + start % 2, start + width, 2))
    slots = _cache_slots(swa_table, positions, page_size=swa_page_size, storage_rows=cache.shape[1], rolling=True)
    return Dsv41CacheRows(cache.flatten(0, 1), slots, tuple(pos - start + 1 for pos in positions))


class Dsv41VerifyCacheJournal:
    """Isolate speculative writes until the worker selects the accepted inputs."""

    def __init__(self, request_ids: Sequence[str], widths: Sequence[int]) -> None:
        self.request_ids = tuple(request_ids)
        self.widths = tuple(widths)
        if (
            not self.request_ids
            or len(self.request_ids) != len(self.widths)
            or len(set(self.request_ids)) != len(self.widths)
            or any(not request for request in self.request_ids)
        ):
            raise ValueError("DSV4.1 verify needs one unique request ID per query group")
        self._pending: dict[tuple[int, int], Dsv41PendingWrites] = {}
        self._finished = False

    @contextmanager
    def stage(self, request: int, writes: Sequence[Dsv41CacheRows], *, path: int = 0) -> Iterator[Dsv41PendingWrites]:
        if self._finished:
            raise RuntimeError("DSV4.1 verify cache journal is closed")
        originals = [rows.read() for rows in writes]
        proposed: Dsv41PendingWrites = []
        try:
            yield proposed
            proposed.extend((rows, rows.read()) for rows in writes)
        finally:
            for rows, values in zip(writes, originals, strict=True):
                rows.write(values, len(rows.ready_after))
        self._pending.setdefault((request, path), []).extend(proposed)

    def accepted_lengths(self, request_ids: Sequence[str], accepted: torch.Tensor) -> tuple[int, ...]:
        if self._finished or tuple(request_ids) != self.request_ids:
            raise ValueError("DSV4.1 verify commit does not match the pending request batch")
        count, width = len(self.widths), max(self.widths)
        if accepted.device.type != "cpu" or accepted.dtype != torch.int64 or accepted.shape != (count, width):
            raise ValueError("DSV4.1 verify expects a CPU int64 accepted-prefix tensor [requests, width]")
        lengths = []
        for tokens, limit in zip(accepted.tolist(), self.widths, strict=True):
            emitted = sum(token >= 0 for token in tokens)
            if (
                not 1 <= emitted <= limit
                or any(token < 0 for token in tokens[:emitted])
                or any(token != -1 for token in tokens[emitted:])
            ):
                raise ValueError("DSV4.1 verify accepted tokens need a nonempty prefix and -1 padding")
            lengths.append(emitted)
        return tuple(lengths)

    @torch.inference_mode()
    def commit(self, lengths: Sequence[int], paths: Sequence[int] | None = None) -> None:
        """Publish staged cache rows from the worker callback."""
        if paths is None:
            paths = (0,) * len(self.widths)
        if self._finished or len(lengths) != len(self.widths) or len(paths) != len(self.widths):
            raise ValueError("DSV4.1 verify commit does not cover the pending query groups")
        try:
            commits = [
                (self._pending[index, path], length)
                for index, (length, path) in enumerate(zip(lengths, paths, strict=True))
            ]
        except KeyError as exc:
            raise RuntimeError("DSV4.1 verify found no staged cache rows for its accepted path") from exc
        for writes, accepted_inputs in commits:
            # The first input is the anchor. The last emitted token is used
            # as the next anchor, so the number of staged input rows to keep
            # is exactly the number of emitted tokens, including the bonus.
            for rows, proposed in writes:
                rows.write(proposed, bisect_right(rows.ready_after, accepted_inputs))
        self._pending.clear()
        self._finished = True
