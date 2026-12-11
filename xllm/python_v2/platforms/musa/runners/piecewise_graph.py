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
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn as nn

from scripts.logger import logger
from xllm.python_v2.model_executor.execution_context import ExecutionMetadataBuilder, validate_metadata
from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import StageOutput
from xllm.python_v2.model_executor.runner import RunnerConfig
from xllm.python_v2.platforms.musa.piecewise_session import (
    EagerStepFn,
    PiecewiseCaptureSession,
    bind_piecewise_session,
    reset_piecewise_session,
)
from xllm.python_v2.platforms.musa.runners.musa_graph import _trim_graph_output


def prefill_piecewise_enabled(config: RunnerConfig) -> bool:
    return (
        bool(config.model_config.get("enable_prefill_piecewise_graph", False))
        and config.device.type == "musa"
        and int(config.model_config.get("cp_size", 1)) == 1
    )


def _positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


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
        self._enabled = prefill_piecewise_enabled(config)
        self._stride = _positive_int_env("XLLM_MUSA_PREFILL_GRAPH_STRIDE", 256)
        self._max_tokens = int(config.model_config.get("max_tokens_for_graph_mode", 2048))
        self._max_entries = _positive_int_env("XLLM_MUSA_PREFILL_GRAPH_MAX_ENTRIES", 16)
        self._enable_vmm = bool(config.model_config.get("enable_graph_vmm_pool", False))
        if self._enabled and self._stride > self._max_tokens:
            logger.warning(
                f"Piecewise prefill stride {self._stride} exceeds "
                f"max_tokens_for_graph_mode {self._max_tokens}; "
                "buckets are clamped to the token cap."
            )
        self._entries: OrderedDict[tuple[object, ...], _PiecewiseEntry] = OrderedDict()
        self._stream: torch.musa.Stream | None = None
        self._pool: object | None = None
        self._vmm_pool: object | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def _bucket(self, num_tokens: int) -> int | None:
        if not self._enabled or num_tokens <= 0 or num_tokens > self._max_tokens:
            return None
        aligned = ((num_tokens + self._stride - 1) // self._stride) * self._stride
        return self._max_tokens if aligned > self._max_tokens else aligned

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
        # Warm the bucket-shaped GEMMs before capture. Attention still runs on
        # the live slice, so the padded kernels are compiled outside the graph.
        warmup = PiecewiseCaptureSession(self._stream, None, num_tokens, recording=False)
        warmup_token = bind_piecewise_session(warmup)
        try:
            for _ in range(2):
                with set_forward_context(fwd_ctx):
                    _ = self.model(static_tokens, static_positions, static_embedding)
                _restore()
        finally:
            reset_piecewise_session(warmup_token)
        self._stream.synchronize()

        session = PiecewiseCaptureSession(self._stream, capture_pool, num_tokens)
        token = bind_piecewise_session(session)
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
            reset_piecewise_session(token)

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
                        _, evicted = self._entries.popitem(last=False)
                        for segment in evicted.segments:
                            segment.reset()
                        logger.warning(
                            f"Evicting piecewise prefill graph bucket={evicted.bucket_rows} "
                            f"to capture bucket={bucket} (max_entries={self._max_entries})"
                        )
                    entry = self._capture(inputs, bucket, live_contexts)
                    self._entries[key] = entry
                else:
                    self._entries.move_to_end(key)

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
                return _trim_graph_output(entry.static_output, inputs, self.config.query_width)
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
