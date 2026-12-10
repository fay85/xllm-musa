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

"""Prefill Piecewise MUSA Graph runner.

Captures all token-wise linear / norm / activation / quantization ops of a
padded prefill bucket into MUSA graph segments, splitting the graph around
variable-length attention (FA3) and linear-attention (GDN) ops which execute
eagerly on the live unpadded token slice with live KV/GDN metadata.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, cast

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.execution_context import ExecutionMetadataBuilder, validate_metadata
from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import StageOutput
from xllm.python_v2.model_executor.runner import RunnerConfig

EagerStepFn = Callable[[Mapping[type[object], object], int], None]

_ACTIVE_PIECEWISE: ContextVar[PiecewiseCaptureSession | None] = ContextVar(
    "musa_piecewise_capture_session", default=None
)


def active_piecewise_session() -> PiecewiseCaptureSession | None:
    return _ACTIVE_PIECEWISE.get()


class PiecewiseCaptureSession:
    """Tracks graph segments and eager attention/GDN boundaries during capture."""

    def __init__(self, stream: torch.musa.Stream, pool: object, capture_num_tokens: int) -> None:
        self._stream = stream
        self._pool = pool
        self.capture_num_tokens = capture_num_tokens
        self.segments: list[torch.musa.MUSAGraph] = []
        self.eager_ops: list[EagerStepFn] = []
        self._current_graph: torch.musa.MUSAGraph | None = None

    def begin(self) -> None:
        self._start_segment()

    def _start_segment(self) -> None:
        g = torch.musa.MUSAGraph()
        g.capture_begin(
            *(self._pool,) if self._pool is not None else (),
            capture_error_mode="relaxed",
        )
        self._current_graph = g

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
        """Split the graph, run an eager op on the live slice, and resume capture."""
        self._end_segment()
        replay_fn(capture_contexts, capture_num_tokens)
        self.eager_ops.append(replay_fn)
        self._start_segment()
        return output_buffer


@dataclass
class _PiecewiseEntry:
    bucket_rows: int
    static_tokens: torch.Tensor
    static_positions: torch.Tensor
    static_embedding: torch.Tensor | None
    static_output: StageOutput
    segments: list[torch.musa.MUSAGraph]
    eager_ops: list[EagerStepFn]


class MusaPiecewisePrefillRunner:
    """Lazy-capturing piecewise MUSA graph runner for prefill buckets."""

    def __init__(
        self,
        model: nn.Module,
        builders: Sequence[ExecutionMetadataBuilder],
        config: RunnerConfig,
    ) -> None:
        self.model = model
        self.builders = tuple(builders)
        self.config = config
        self._enabled = (
            bool(config.model_config.get("enable_prefill_piecewise_graph", False))
            and config.device.type == "musa"
            and int(config.model_config.get("cp_size", 1)) == 1
        )
        self._stride = int(os.environ.get("XLLM_MUSA_PREFILL_GRAPH_STRIDE", "256"))
        self._max_tokens = int(config.model_config.get("max_tokens_for_graph_mode", 2048))
        self._max_entries = int(os.environ.get("XLLM_MUSA_PREFILL_GRAPH_MAX_ENTRIES", "16"))
        self._enable_vmm = bool(config.model_config.get("enable_graph_vmm_pool", False))
        self._entries: dict[tuple[object, ...], _PiecewiseEntry] = {}
        self._stream: torch.musa.Stream | None = None
        self._pool: object | None = None
        self._vmm_pool: object | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def _bucket(self, num_tokens: int) -> int | None:
        if not self._enabled or num_tokens <= 0 or num_tokens > self._max_tokens:
            return None
        bucket = ((num_tokens + self._stride - 1) // self._stride) * self._stride
        return bucket if bucket <= self._max_tokens else None

    def can_execute(self, inputs: ModelInput) -> bool:
        if not self._enabled:
            return False
        batch = inputs.input_batch
        if batch.is_dummy or batch.num_tokens <= 0:
            return False
        if inputs.layer_synchronizer is not None or inputs.layer_load_context is not None:
            return False
        if bool(getattr(inputs.metadata, "is_spec_verify", False)):
            return False
        if not (
            any(batch.is_prefilling)
            or getattr(inputs.metadata, "is_prefill", False)
            or getattr(inputs.metadata, "is_chunked_prefill", False)
        ):
            return False
        return self._bucket(batch.num_tokens) is not None

    def _entry_key(self, inputs: ModelInput, bucket: int) -> tuple[object, ...]:
        return (
            bucket,
            inputs.input_ids.dtype,
            tuple(inputs.positions.shape[:-1]),
            inputs.positions.dtype,
            None if inputs.input_embedding is None else (tuple(inputs.input_embedding.shape[1:]), inputs.input_embedding.dtype),
        )

    def _ensure_stream(self) -> None:
        if self._stream is None:
            self._stream = torch.musa.Stream(device=self.config.device)
            self._pool = torch.musa.graph_pool_handle()

    def _build_contexts(self, inputs: ModelInput) -> dict[type[object], object]:
        contexts: dict[type[object], object] = {}
        for builder in self.builders:
            value = builder.build(inputs.input_batch, inputs.metadata)
            validate_metadata(builder, value)
            contexts[builder.metadata_type] = value
        return contexts

    def _capture(self, inputs: ModelInput, bucket: int, live_contexts: dict[type[object], object]) -> _PiecewiseEntry:
        import xllm_runtime

        self._ensure_stream()
        assert self._stream is not None
        num_tokens = inputs.input_batch.num_tokens
        static_tokens = inputs.input_ids.new_zeros(bucket)
        static_tokens[:num_tokens].copy_(inputs.input_ids)
        static_positions = inputs.positions.new_zeros(*inputs.positions.shape[:-1], bucket)
        static_positions.narrow(-1, 0, num_tokens).copy_(inputs.positions)
        static_embedding = None
        if inputs.input_embedding is not None:
            static_embedding = inputs.input_embedding.new_zeros(bucket, *inputs.input_embedding.shape[1:])
            static_embedding[:num_tokens].copy_(inputs.input_embedding)

        index = self.config.device.index
        if index is None:
            index = torch.musa.current_device()
        capture_pool = self._pool
        if self._enable_vmm and hasattr(xllm_runtime, "MusaVmmGraphPool"):
            if self._vmm_pool is None:
                self._vmm_pool = xllm_runtime.MusaVmmGraphPool(index)
            capture_pool = self._vmm_pool.prepare_shape_pool(bucket)

        # Warmup eager pass on capture stream so any TileLang/muDNN JIT runs before capture.
        # Snapshot & restore GDN state around warmup so capture sees the original pre-request state.
        from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadata

        gdn_meta = live_contexts.get(GdnMetadata)
        snapshots: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        if isinstance(gdn_meta, GdnMetadata):
            rows = gdn_meta.write_state_indices.to(torch.long).clamp_min(0).unique()
            for cache in gdn_meta.state_caches.values():
                checkpoints = (
                    rows[:, None] * cache.checkpoint_stride + torch.arange(cache.checkpoint_stride, device=rows.device)
                ).reshape(-1)
                for tensor, indices in ((cache.conv_state, rows), (cache.ssm_state, checkpoints)):
                    snapshots.append((tensor, indices, tensor.index_select(0, indices)))

        def _restore() -> None:
            for tensor, indices, saved in snapshots:
                tensor.index_copy_(0, indices, saved)

        fwd_ctx = ForwardContext(live_contexts)
        # Dry-run with capture-sized inputs using a no-op eager session first to warm all padded GEMMs
        with set_forward_context(fwd_ctx):
            _ = self.model(inputs.input_ids, inputs.positions, inputs.input_embedding)
        _restore()
        self._stream.synchronize()

        session = PiecewiseCaptureSession(self._stream, capture_pool, num_tokens)
        token = _ACTIVE_PIECEWISE.set(session)
        try:
            with xllm_runtime.DeviceCaptureGuard(index), set_forward_context(fwd_ctx):
                session.begin()
                static_output = cast(
                    StageOutput,
                    self.model(static_tokens, static_positions, static_embedding),
                )
                session.finish()
        except Exception:
            session.abort()
            _restore()
            raise
        finally:
            _ACTIVE_PIECEWISE.reset(token)

        _restore()
        return _PiecewiseEntry(
            bucket_rows=bucket,
            static_tokens=static_tokens,
            static_positions=static_positions,
            static_embedding=static_embedding,
            static_output=static_output,
            segments=session.segments,
            eager_ops=session.eager_ops,
        )

    def _trim(self, output: StageOutput, num_tokens: int) -> StageOutput:
        if isinstance(output, torch.Tensor):
            return output[:num_tokens]
        if isinstance(output, tuple):
            return tuple(x[:num_tokens] if isinstance(x, torch.Tensor) else x for x in output)  # type: ignore[return-value]
        return output

    def execute(self, inputs: ModelInput) -> StageOutput:
        num_tokens = inputs.input_batch.num_tokens
        bucket = self._bucket(num_tokens)
        assert bucket is not None
        key = self._entry_key(inputs, bucket)
        live_contexts = self._build_contexts(inputs)

        self._ensure_stream()
        assert self._stream is not None
        caller = torch.musa.current_stream(self.config.device)
        with torch.musa.stream(self._stream):
            self._stream.wait_stream(caller)
            try:
                entry = self._entries.get(key)
                if entry is None:
                    if len(self._entries) >= self._max_entries:
                        # Fallback to eager when cache is full
                        with set_forward_context(ForwardContext(live_contexts)):
                            return cast(StageOutput, self.model(inputs.input_ids, inputs.positions, inputs.input_embedding))
                    entry = self._capture(inputs, bucket, live_contexts)
                    self._entries[key] = entry

                # Replay path: copy live inputs into static buffers and interleave graph segments & eager ops
                entry.static_tokens[:num_tokens].copy_(inputs.input_ids)
                if num_tokens < bucket:
                    entry.static_tokens[num_tokens:].zero_()
                entry.static_positions.narrow(-1, 0, num_tokens).copy_(inputs.positions)
                if num_tokens < bucket:
                    entry.static_positions.narrow(-1, num_tokens, bucket - num_tokens).zero_()
                if inputs.input_embedding is not None and entry.static_embedding is not None:
                    entry.static_embedding[:num_tokens].copy_(inputs.input_embedding)
                    if num_tokens < bucket:
                        entry.static_embedding[num_tokens:].zero_()

                with set_forward_context(ForwardContext(live_contexts)):
                    entry.segments[0].replay()
                    for idx, eager_op in enumerate(entry.eager_ops):
                        eager_op(live_contexts, num_tokens)
                        entry.segments[idx + 1].replay()
                return self._trim(entry.static_output, num_tokens)
            finally:
                caller.wait_stream(self._stream)

    def reset_graphs(self) -> None:
        if self.config.device.type == "musa":
            torch.musa.synchronize(self.config.device)
        for entry in self._entries.values():
            for seg in entry.segments:
                seg.reset()
        self._entries.clear()
        if self._vmm_pool is not None:
            self._vmm_pool.reset()
            self._vmm_pool = None
        self._stream = self._pool = None
