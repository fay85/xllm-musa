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

"""Capture session shared by the piecewise runner and attention ops."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextvars import ContextVar

import torch

EagerStepFn = Callable[[Mapping[type[object], object], int], None]

_ACTIVE_PIECEWISE: ContextVar[PiecewiseCaptureSession | None] = ContextVar(
    "musa_piecewise_capture_session", default=None
)


def active_piecewise_session() -> PiecewiseCaptureSession | None:
    return _ACTIVE_PIECEWISE.get()


def bind_piecewise_session(session: PiecewiseCaptureSession | None) -> object:
    return _ACTIVE_PIECEWISE.set(session)


def reset_piecewise_session(token: object) -> None:
    _ACTIVE_PIECEWISE.reset(token)


class PiecewiseCaptureSession:
    """Tracks graph segments and eager attention/GDN boundaries during capture."""

    def __init__(
        self,
        stream: torch.musa.Stream,
        pool: object,
        capture_num_tokens: int,
        *,
        recording: bool = True,
    ) -> None:
        self._stream = stream
        self._pool = pool
        self.capture_num_tokens = capture_num_tokens
        self._recording = recording
        self.segments: list[torch.musa.MUSAGraph] = []
        self.eager_ops: list[EagerStepFn] = []
        self._current_graph: torch.musa.MUSAGraph | None = None

    def begin(self) -> None:
        self._start_segment()

    def _start_segment(self) -> None:
        graph = torch.musa.MUSAGraph()
        graph.capture_begin(
            *(self._pool,) if self._pool is not None else (),
            capture_error_mode="relaxed",
        )
        self._current_graph = graph

    def _end_segment(self) -> None:
        assert self._current_graph is not None
        self._current_graph.capture_end()
        self.segments.append(self._current_graph)
        self._current_graph = None

    def finish(self) -> None:
        if self._current_graph is not None:
            self._end_segment()

    def abort(self) -> None:
        if self._current_graph is not None:
            try:
                self._current_graph.capture_end()
            except Exception:
                pass
            self._current_graph = None

    def run_eager(
        self,
        replay_fn: EagerStepFn,
        capture_contexts: Mapping[type[object], object],
        capture_num_tokens: int,
        output_buffer: torch.Tensor,
    ) -> torch.Tensor:
        """Run attention on the live slice. Recording splits the captured graph."""
        if not self._recording:
            replay_fn(capture_contexts, capture_num_tokens)
            return output_buffer
        self._end_segment()
        replay_fn(capture_contexts, capture_num_tokens)
        self.eager_ops.append(replay_fn)
        self._start_segment()
        return output_buffer
