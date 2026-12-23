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

"""Request-local SP transport from modality shards to sample-major mix shards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class _Piece:
    stream: int
    source: int
    target: int
    rows: int


class _Transport(NamedTuple):
    send_splits: list[int]
    recv_splits: list[int]
    send_copies: tuple[tuple[int, slice, slice], ...]
    recv_copies: tuple[tuple[slice, slice], ...]
    local_copies: tuple[tuple[int, slice, slice], ...]
    needs_all_to_all: bool


class JoyoSPLayout:
    """Static transport, including CFG-reused and replicated refiners.

    All ranks in one SP group use the same lengths. CFG-parallel cohorts may
    have different lengths; they never exchange data through this layout.
    Replicated refiner streams (``source_replicated[stream] == True``) are
    already full on every rank and copy strictly locally without entering the
    SP all-to-all. Returned hidden buffers are request-owned scratch, consumed
    on the caller stream before the next pack. Prediction gathers still return
    fresh tensors.
    """

    def __init__(
        self,
        source_lengths: tuple[tuple[int, ...], ...],
        target_lengths: tuple[tuple[int, ...], ...],
        world_size: int,
        rank: int,
        source_replicated: tuple[bool, ...] | None = None,
    ) -> None:
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("invalid JoyOV2 SP topology")
        if not target_lengths or len(source_lengths) != len(target_lengths):
            raise ValueError("source and target modalities must match")
        replicated = (
            tuple(bool(flag) for flag in source_replicated)
            if source_replicated is not None
            else (False,) * len(source_lengths)
        )
        if len(replicated) != len(source_lengths):
            raise ValueError("source_replicated must match modality count")
        samples = len(target_lengths[0])
        if not samples or any(len(lens) != samples for lens in target_lengths):
            raise ValueError("all target modalities must have the same sample count")
        segments: list[tuple[int, int, int, int]] = []
        for source, target in zip(source_lengths, target_lengths):
            if any(length < 0 for length in (*source, *target)):
                raise ValueError("modality lengths must be non-negative")
            if source != target and not (len(source) == 1 and all(length == source[0] for length in target)):
                raise ValueError("a reused refiner must match every target sample length")
        target_start = 0
        for sample in range(samples):
            for stream, target in enumerate(target_lengths):
                source = source_lengths[stream]
                source_start = 0 if len(source) == 1 else sum(source[:sample])
                segments.append((stream, source_start, target_start, target[sample]))
                target_start += target[sample]
        self.world_size = world_size
        self.rank = rank
        self.total = target_start
        self.shard_rows = (self.total + world_size - 1) // world_size
        self.source_replicated = replicated
        self._source_totals = tuple(sum(lens) for lens in source_lengths)
        self.source_rows = tuple(
            total if is_replicated else (total + world_size - 1) // world_size
            for total, is_replicated in zip(self._source_totals, replicated)
        )
        self._segments = tuple(segments)
        self.start = rank * self.shard_rows
        self.valid_rows = max(0, min(self.shard_rows, self.total - self.start))
        self.send_pieces = tuple(self._pieces(rank, peer) if peer != rank else () for peer in range(world_size))
        self.recv_pieces = tuple(self._pieces(peer, rank) if peer != rank else () for peer in range(world_size))
        self.local_pieces = self._pieces(rank, rank)
        # Positive dummy rows keep HCCL peers with no payload participating.
        self.send_splits = [max(1, sum(piece.rows for piece in pieces)) for pieces in self.send_pieces]
        self.recv_splits = [max(1, sum(piece.rows for piece in pieces)) for pieces in self.recv_pieces]
        if (
            sum(piece.rows for piece in self.local_pieces)
            + sum(piece.rows for pieces in self.recv_pieces for piece in pieces)
            != self.valid_rows
        ):
            raise ValueError("SP layout does not cover the local mix shard")
        self._buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._metadata: tuple[torch.Tensor, torch.Tensor] | None = None
        self._initial_transport = self._transport(True)
        self._step_transport = self._transport(False)
        self._initial_totals = (sum(self._initial_transport.send_splits), sum(self._initial_transport.recv_splits))
        self._step_totals = (sum(self._step_transport.send_splits), sum(self._step_transport.recv_splits))
        self._initial_views: tuple[torch.Tensor, torch.Tensor] | None = None
        self._step_views: tuple[torch.Tensor, torch.Tensor] | None = None
        self._text_ready = False

    def _pieces(self, source_rank: int, target_rank: int) -> tuple[_Piece, ...]:
        pieces: list[_Piece] = []
        target_lo = target_rank * self.shard_rows
        target_hi = min(target_lo + self.shard_rows, self.total)
        for stream, source_start, target_start, rows in self._segments:
            if self.source_replicated[stream]:
                if source_rank != target_rank:
                    continue
                source_lo = 0
                source_hi = self._source_totals[stream]
            else:
                source_lo = source_rank * self.source_rows[stream]
                source_hi = min(source_lo + self.source_rows[stream], self._source_totals[stream])
            offset = target_start - source_start
            lo = max(source_lo, source_start, target_lo - offset)
            hi = min(source_hi, source_start + rows, target_hi - offset)
            if lo < hi:
                pieces.append(_Piece(stream, lo - source_lo, lo + offset - target_lo, hi - lo))
        return tuple(pieces)

    def local_metadata(self, freqs: torch.Tensor, sample_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self._metadata is None:
            if freqs.size(0) != self.total or sample_ids.numel() != self.total:
                raise ValueError("mix metadata length does not match the SP layout")
            local_freqs = freqs.new_zeros((self.shard_rows, *freqs.shape[1:]))
            local_ids = sample_ids.new_zeros(self.shard_rows)
            local_freqs[: self.valid_rows].copy_(freqs[self.start : self.start + self.valid_rows])
            local_ids[: self.valid_rows].copy_(sample_ids[self.start : self.start + self.valid_rows])
            self._metadata = local_freqs, local_ids
        return self._metadata

    def _transport(self, include_text: bool) -> _Transport:
        """Compile source/destination slices once, not on the Step hot path."""
        send_splits: list[int] = []
        recv_splits: list[int] = []
        send_copies: list[tuple[int, slice, slice]] = []
        recv_copies: list[tuple[slice, slice]] = []
        local_copies: list[tuple[int, slice, slice]] = []
        for piece in self.local_pieces:
            if include_text or piece.stream != 0:
                local_copies.append(
                    (
                        piece.stream,
                        slice(piece.source, piece.source + piece.rows),
                        slice(piece.target, piece.target + piece.rows),
                    )
                )
        # Rank-independent: all ranks agree on whether an SP all-to-all runs.
        needs_all_to_all = self.world_size > 1 and any(
            not is_replicated and self._source_totals[stream] > 0
            for stream, is_replicated in enumerate(self.source_replicated)
            if include_text or stream != 0
        )
        cursor = 0
        for pieces in self.send_pieces:
            selected = tuple(piece for piece in pieces if include_text or piece.stream != 0)
            count = max(1, sum(piece.rows for piece in selected))
            offset = cursor
            for piece in selected:
                send_copies.append(
                    (
                        piece.stream,
                        slice(piece.source, piece.source + piece.rows),
                        slice(offset, offset + piece.rows),
                    )
                )
                offset += piece.rows
            cursor += count
            send_splits.append(count)
        cursor = 0
        for pieces in self.recv_pieces:
            selected = tuple(piece for piece in pieces if include_text or piece.stream != 0)
            count = max(1, sum(piece.rows for piece in selected))
            offset = cursor
            for piece in selected:
                recv_copies.append(
                    (
                        slice(offset, offset + piece.rows),
                        slice(piece.target, piece.target + piece.rows),
                    )
                )
                offset += piece.rows
            cursor += count
            recv_splits.append(count)
        return _Transport(
            send_splits,
            recv_splits,
            self._merge_stream_copies(send_copies),
            self._merge_recv_copies(recv_copies),
            self._merge_stream_copies(local_copies),
            needs_all_to_all,
        )

    @staticmethod
    def _merge_stream_copies(copies: list[tuple[int, slice, slice]]) -> tuple[tuple[int, slice, slice], ...]:
        result: list[tuple[int, slice, slice]] = []
        for stream, source, target in copies:
            if (
                result
                and result[-1][0] == stream
                and result[-1][1].stop == source.start
                and result[-1][2].stop == target.start
            ):
                previous = result[-1]
                result[-1] = (
                    stream,
                    slice(previous[1].start, source.stop),
                    slice(previous[2].start, target.stop),
                )
            else:
                result.append((stream, source, target))
        return tuple(result)

    @staticmethod
    def _merge_recv_copies(copies: list[tuple[slice, slice]]) -> tuple[tuple[slice, slice], ...]:
        result: list[tuple[slice, slice]] = []
        for source, target in copies:
            if result and result[-1][0].stop == source.start and result[-1][1].stop == target.start:
                previous = result[-1]
                result[-1] = (slice(previous[0].start, source.stop), slice(previous[1].start, target.stop))
            else:
                result.append((source, target))
        return tuple(result)

    def pack(self, streams: list[torch.Tensor], group: dist.ProcessGroup | None) -> torch.Tensor:
        """Initialize text once; Step exchanges contain only video/audio rows.

        Scratch is request-owned and consumed on the same caller stream before
        reuse. This implementation intentionally does not overlap collectives.
        """
        if len(streams) != len(self.source_rows):
            raise ValueError("SP layout modality count mismatch")
        flat = [stream.squeeze(0) if stream.dim() == 3 else stream for stream in streams]
        width, device, dtype = flat[0].size(-1), flat[0].device, flat[0].dtype
        for stream, rows in zip(flat, self.source_rows):
            if stream.dim() != 2 or stream.shape != (rows, width) or stream.device != device:
                raise ValueError("refiner output does not match its SP shard")
            dtype = torch.promote_types(dtype, stream.dtype)
        send_splits, recv_splits, send_copies, recv_copies, local_copies, needs_all_to_all = (
            self._step_transport if self._text_ready else self._initial_transport
        )
        if needs_all_to_all and (group is None or group.size() != self.world_size or group.rank() != self.rank):
            raise ValueError("SP transport group does not match the layout")
        if self._buffers is None:
            alloc_comm = self._initial_transport.needs_all_to_all or self._step_transport.needs_all_to_all
            send_rows = max(self._initial_totals[0], self._step_totals[0]) if alloc_comm else 0
            recv_rows = max(self._initial_totals[1], self._step_totals[1]) if alloc_comm else 0
            self._buffers = (
                torch.zeros((send_rows, width), dtype=dtype, device=device),
                torch.empty((recv_rows, width), dtype=dtype, device=device),
                # The first exchange covers all valid rows; padding is zeroed below.
                torch.empty((1, self.shard_rows, width), dtype=dtype, device=device),
            )
            send, recv, _ = self._buffers
            if alloc_comm:
                self._initial_views = (send[: self._initial_totals[0]], recv[: self._initial_totals[1]])
                self._step_views = (send[: self._step_totals[0]], recv[: self._step_totals[1]])
            self._text_ready = False
        elif self._buffers[2].device != device or self._buffers[2].dtype != dtype or self._buffers[2].size(2) != width:
            raise ValueError("SP request scratch dtype/device/width changed")
        send, recv, output = self._buffers
        for stream, source, target in local_copies:
            output[0, target].copy_(flat[stream][source])
        if needs_all_to_all:
            for stream, source, target in send_copies:
                send[target].copy_(flat[stream][source])
            send_view, recv_view = self._step_views if self._text_ready else self._initial_views
            dist.all_to_all_single(recv_view, send_view, recv_splits, send_splits, group=group)
            for source, target in recv_copies:
                output[0, target].copy_(recv[source])
        output[:, self.valid_rows :].zero_()
        self._text_ready = True
        return output
