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

"""Immutable output spans for sample-major JoyOV2 sequence-parallel shards.

Only token ownership is cached. This module has no tensors, transport plans,
communication primitives or reusable activation buffers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

@dataclass(frozen=True)
class JoyoSPOutputLayout:
    """Local video/audio spans; modality 1 is video and modality 2 is audio."""

    world_size: int
    total: int
    shard_rows: int
    projection_segments: tuple[tuple[int, int, int], ...]

    @classmethod
    def from_lengths(
        cls,
        lengths: Sequence[Sequence[int]],
        world_size: int,
        rank: int,
    ) -> JoyoSPOutputLayout:
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("invalid JoyOV2 SP topology")
        if len(lengths) not in (2, 3):
            raise ValueError("expected text/video lengths and optional audio lengths")
        samples = len(lengths[0])
        if not samples or any(len(column) != samples for column in lengths):
            raise ValueError("all modalities must have the same nonzero sample count")
        if any(rows < 0 for column in lengths for rows in column):
            raise ValueError("modality lengths must be non-negative")

        total = sum(sum(column) for column in lengths)
        shard_rows = (total + world_size - 1) // world_size
        local_start = rank * shard_rows
        local_end = min(local_start + shard_rows, total)
        segments: list[tuple[int, int, int]] = []
        cursor = 0
        for sample in zip(*lengths):
            cursor += sample[0]
            for modality, rows in enumerate(sample[1:], start=1):
                begin = max(cursor, local_start)
                end = min(cursor + rows, local_end)
                if begin < end:
                    segments.append((modality, begin - local_start, end - begin))
                cursor += rows
        return cls(world_size, total, shard_rows, tuple(segments))
