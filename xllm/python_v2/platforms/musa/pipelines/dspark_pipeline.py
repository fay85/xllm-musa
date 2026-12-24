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

"""DSV4.1 DSpark draft execution pipeline.

The C++ DSpark worker samples the draft rows with the Markov head and
passes those proposals to the target verifier.
"""

from __future__ import annotations

import array
import inspect
from collections.abc import Sequence
from typing import Protocol, cast

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.execution_pipeline import (
    ExecutionPipeline,
    PipelineBuildContext,
)
from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import DraftProposal, ModelOutput, StageOutput
from xllm.python_v2.model_executor.runner import RunnerConfig
from xllm.python_v2.platforms.musa.models.speculative.deepseek_v41_dspark import DsparkSwaMetadata
from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops

_MAX_SUFFIX_STRIDE = 16
_RING_SLOTS = 8


def _parse_suffix_proposal(
    suffix_tokens: Sequence[int],
    batch_size: int,
    width: int,
) -> tuple[Sequence[int], list[int], int, int, int] | None:
    """Validate and summarize per-request local suffix draft tokens."""
    if batch_size <= 0 or width <= 0 or not suffix_tokens or len(suffix_tokens) % batch_size != 0:
        return None
    k_stride = len(suffix_tokens) // batch_size
    if k_stride < width or k_stride > _MAX_SUFFIX_STRIDE:
        return None
    avail: list[int] = [0] * batch_size
    rows_with_hit = 0
    rows_full_hit = 0
    for seq_idx in range(batch_size):
        row_base = seq_idx * k_stride
        take = 0
        for tok_idx in range(k_stride):
            if suffix_tokens[row_base + tok_idx] >= 0:
                take += 1
            else:
                break
        avail[seq_idx] = take
        if take > 0:
            rows_with_hit += 1
            if take >= width:
                rows_full_hit += 1
    return suffix_tokens, avail, k_stride, rows_with_hit, rows_full_hit


class DsparkModelForCausalLM(Protocol):
    @property
    def draft_query_width(self) -> int: ...
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor: ...
    def can_execute_graph(self, inputs: ModelInput) -> bool: ...


class DsparkDraftStage(nn.Module):
    """Return one hidden row per query to the C++ DSpark worker."""

    def __init__(self, model: DsparkModelForCausalLM) -> None:
        super().__init__()
        self._model = model
        self._skip_pin_ring: list[torch.Tensor | None] = [None] * _RING_SLOTS
        self._skip_dev_ring: list[torch.Tensor | None] = [None] * _RING_SLOTS
        self._skip_events: list[object | None] = [None] * _RING_SLOTS
        self._skip_event_devices: list[torch.device | None] = [None] * _RING_SLOTS
        self._skip_seq = 0
        self._skip_scratch = array.array("q", [0] * 256)
        self._merge_pin_tokens_ring: list[torch.Tensor | None] = [None] * _RING_SLOTS
        self._merge_pin_mode_ring: list[torch.Tensor | None] = [None] * _RING_SLOTS
        self._merge_dev_tokens_ring: list[torch.Tensor | None] = [None] * _RING_SLOTS
        self._merge_dev_mode_ring: list[torch.Tensor | None] = [None] * _RING_SLOTS
        self._merge_events: list[object | None] = [None] * _RING_SLOTS
        self._merge_event_devices: list[torch.device | None] = [None] * _RING_SLOTS
        self._merge_seq = 0
        self._merge_tok_scratch = array.array("q", [0] * 256)
        self._merge_mode_scratch = array.array("i", [0] * 64)
        self._pos_offsets_cache: dict[tuple[int, torch.dtype, torch.device], torch.Tensor] = {}
        # Single-step borrowed device buffers; valid until the next draft call
        # because target consumes draft outputs synchronously (!enable_schedule_overlap).
        self._verify_pos_bufs: dict[tuple[int, int, torch.dtype, torch.device], torch.Tensor] = {}
        self._out_draft_bufs: dict[tuple[int, int, torch.dtype, torch.device], torch.Tensor] = {}

    def reset(self) -> None:
        """Synchronize and clear outstanding H2D ring events."""
        for ev in self._skip_events:
            self._sync_device_event(ev)
        self._skip_events = [None] * _RING_SLOTS
        self._skip_event_devices = [None] * _RING_SLOTS
        for ev in self._merge_events:
            self._sync_device_event(ev)
        self._merge_events = [None] * _RING_SLOTS
        self._merge_event_devices = [None] * _RING_SLOTS

    @staticmethod
    def _create_device_event(device: torch.device) -> object | None:
        backend = getattr(torch, device.type, None)
        if backend is None:
            return None
        event_cls = getattr(backend, "Event", None)
        if event_cls is None:
            return None
        dev_ctx = getattr(backend, "device", None)
        has_device_arg = "device" in inspect.signature(event_cls).parameters
        if callable(dev_ctx):
            with dev_ctx(device):
                return event_cls(device=device) if has_device_arg else event_cls()
        return event_cls(device=device) if has_device_arg else event_cls()

    @staticmethod
    def _record_device_event(device: torch.device, existing: object | None = None) -> object | None:
        backend = getattr(torch, device.type, None)
        if backend is None:
            return None
        event = existing if existing is not None else DsparkDraftStage._create_device_event(device)
        if event is None:
            return None
        current_stream = getattr(backend, "current_stream", None)
        if callable(current_stream):
            event.record(current_stream(device))
        else:
            event.record()
        return event

    @staticmethod
    def _sync_device_event(event: object | None) -> None:
        if event is None:
            return
        sync = getattr(event, "synchronize", None)
        if callable(sync):
            sync()

    def _fill_verify_positions(self, positions: torch.Tensor, batch_size: int, width: int) -> torch.Tensor:
        out_width = width + 1
        off_key = (out_width, positions.dtype, positions.device)
        offsets = self._pos_offsets_cache.get(off_key)
        if offsets is None:
            offsets = torch.arange(out_width, dtype=positions.dtype, device=positions.device).unsqueeze(0)
            self._pos_offsets_cache[off_key] = offsets
        base = positions.view(batch_size, width)[:, 0].unsqueeze(1)
        if positions.device.type == "cpu":
            return (base + offsets).reshape(-1).contiguous()
        buf_key = (batch_size, out_width, positions.dtype, positions.device)
        buf = self._verify_pos_bufs.get(buf_key)
        if buf is None:
            buf = torch.empty((batch_size * out_width,), dtype=positions.dtype, device=positions.device)
            self._verify_pos_bufs[buf_key] = buf
        torch.add(base, offsets, out=buf.view(batch_size, out_width))
        return buf

    def _get_out_draft_buf(
        self, batch_size: int, width: int, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        if device.type == "cpu":
            return torch.empty((batch_size, width), dtype=dtype, device=device)
        key = (batch_size, width, dtype, device)
        buf = self._out_draft_bufs.get(key)
        if buf is None:
            buf = torch.empty((batch_size, width), dtype=dtype, device=device)
            self._out_draft_bufs[key] = buf
        return buf

    def _stage_full_suffix_tokens(
        self,
        tokens: Sequence[int],
        k_stride: int,
        batch_size: int,
        width: int,
        device: torch.device,
    ) -> torch.Tensor:
        needed = batch_size * width
        if len(self._skip_scratch) < needed:
            self._skip_scratch = array.array("q", [0] * max(256, needed))
        scratch = self._skip_scratch
        dst = 0
        for seq_idx in range(batch_size):
            row_base = seq_idx * k_stride
            for tok_idx in range(width):
                scratch[dst] = tokens[row_base + tok_idx]
                dst += 1
        src_view = torch.frombuffer(scratch, dtype=torch.int64, count=needed).view(batch_size, width)
        if device.type == "cpu":
            return src_view.clone()
        slot = self._skip_seq & (_RING_SLOTS - 1)
        self._skip_seq += 1
        prev_ev = self._skip_events[slot]
        prev_dev = self._skip_event_devices[slot]
        self._sync_device_event(prev_ev)
        # Clear only after sync completes and allocate buffers/event before
        # emitting any non_blocking H2D copy so an exception cannot untrack DMA.
        self._skip_events[slot] = None
        self._skip_event_devices[slot] = None
        pin_buf = self._skip_pin_ring[slot]
        if pin_buf is None or pin_buf.numel() < needed:
            pin_buf = torch.empty(max(256, needed), dtype=torch.int64, device="cpu", pin_memory=True)
            self._skip_pin_ring[slot] = pin_buf
        dev_buf = self._skip_dev_ring[slot]
        rebuilt_dev = dev_buf is None or dev_buf.device != device or dev_buf.numel() < needed
        if rebuilt_dev:
            dev_buf = torch.empty(max(256, needed), dtype=torch.int64, device=device)
            self._skip_dev_ring[slot] = dev_buf
        ev = (
            prev_ev
            if (prev_ev is not None and prev_dev == device)
            else self._create_device_event(device)
        )
        pin_view = pin_buf[:needed].view(batch_size, width)
        pin_view.copy_(src_view)
        dev_view = dev_buf[:needed].view(batch_size, width)
        dma_enqueued = False
        try:
            dev_view.copy_(pin_view, non_blocking=True)
            dma_enqueued = True
        finally:
            if dma_enqueued and ev is not None:
                self._skip_events[slot] = self._record_device_event(device, ev)
                self._skip_event_devices[slot] = device
        return dev_view

    def _stage_partial_suffix(
        self,
        tokens: Sequence[int],
        avail: list[int],
        k_stride: int,
        batch_size: int,
        width: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        needed = batch_size * width
        if len(self._merge_tok_scratch) < needed:
            self._merge_tok_scratch = array.array("q", [0] * max(256, needed))
        if len(self._merge_mode_scratch) < batch_size:
            self._merge_mode_scratch = array.array("i", [0] * max(64, batch_size))
        tok_scratch = self._merge_tok_scratch
        mode_scratch = self._merge_mode_scratch
        dst = 0
        for seq_idx in range(batch_size):
            row_take = avail[seq_idx]
            row_base = seq_idx * k_stride
            for tok_idx in range(width):
                tok_scratch[dst] = tokens[row_base + tok_idx] if tok_idx < row_take else -1
                dst += 1
            if row_take <= 0:
                mode_scratch[seq_idx] = 0
            elif row_take >= width and k_stride >= width:
                mode_scratch[seq_idx] = 2
            else:
                mode_scratch[seq_idx] = 1
        tok_src = torch.frombuffer(tok_scratch, dtype=torch.int64, count=needed).view(batch_size, width)
        mode_src = torch.frombuffer(mode_scratch, dtype=torch.int32, count=batch_size)
        if device.type == "cpu":
            return tok_src.clone(), mode_src.clone()
        slot = self._merge_seq & (_RING_SLOTS - 1)
        self._merge_seq += 1
        prev_ev = self._merge_events[slot]
        prev_dev = self._merge_event_devices[slot]
        self._sync_device_event(prev_ev)
        # Clear only after sync completes and allocate buffers/event before
        # emitting any non_blocking H2D copy so an exception cannot untrack DMA.
        self._merge_events[slot] = None
        self._merge_event_devices[slot] = None
        pin_tok_buf = self._merge_pin_tokens_ring[slot]
        if pin_tok_buf is None or pin_tok_buf.numel() < needed:
            pin_tok_buf = torch.empty(max(256, needed), dtype=torch.int64, device="cpu", pin_memory=True)
            self._merge_pin_tokens_ring[slot] = pin_tok_buf
        pin_mode_buf = self._merge_pin_mode_ring[slot]
        if pin_mode_buf is None or pin_mode_buf.numel() < batch_size:
            pin_mode_buf = torch.empty(max(64, batch_size), dtype=torch.int32, device="cpu", pin_memory=True)
            self._merge_pin_mode_ring[slot] = pin_mode_buf
        dev_tok_buf = self._merge_dev_tokens_ring[slot]
        if dev_tok_buf is None or dev_tok_buf.device != device or dev_tok_buf.numel() < needed:
            dev_tok_buf = torch.empty(max(256, needed), dtype=torch.int64, device=device)
            self._merge_dev_tokens_ring[slot] = dev_tok_buf
        dev_mode_buf = self._merge_dev_mode_ring[slot]
        if dev_mode_buf is None or dev_mode_buf.device != device or dev_mode_buf.numel() < batch_size:
            dev_mode_buf = torch.empty(max(64, batch_size), dtype=torch.int32, device=device)
            self._merge_dev_mode_ring[slot] = dev_mode_buf
        ev = (
            prev_ev
            if (prev_ev is not None and prev_dev == device)
            else self._create_device_event(device)
        )
        pin_tok_view = pin_tok_buf[:needed].view(batch_size, width)
        pin_mode_view = pin_mode_buf[:batch_size]
        pin_tok_view.copy_(tok_src)
        pin_mode_view.copy_(mode_src)
        suf_dev = dev_tok_buf[:needed].view(batch_size, width)
        mode_dev = dev_mode_buf[:batch_size]
        dma_enqueued = False
        try:
            suf_dev.copy_(pin_tok_view, non_blocking=True)
            dma_enqueued = True
            mode_dev.copy_(pin_mode_view, non_blocking=True)
        finally:
            if dma_enqueued and ev is not None:
                self._merge_events[slot] = self._record_device_event(device, ev)
                self._merge_event_devices[slot] = device
        return suf_dev, mode_dev

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        return self._model.can_execute_graph(inputs)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> ModelOutput:
        if input_embedding is None:
            metadata = get_execution_context(DsparkSwaMetadata)
            if metadata is not None:
                width = metadata.query_width
                batch_size = input_ids.numel() // width
                parsed_suffix = (
                    None
                    if metadata.is_graph_warmup
                    else _parse_suffix_proposal(metadata.suffix_draft_tokens, batch_size, width)
                )
                if metadata.tree_verify and parsed_suffix is not None and parsed_suffix[4] == batch_size:
                    tokens, _, k_stride, _, _ = parsed_suffix
                    skip_tokens = self._stage_full_suffix_tokens(tokens, k_stride, batch_size, width, input_ids.device)
                    return ModelOutput(
                        draft_proposal=DraftProposal(
                            token_ids=skip_tokens,
                            verify_positions=None,
                            tree_verify=True,
                        )
                    )
                can_fused = getattr(self._model, "can_propose_tree_fused", None)
                if callable(can_fused) and can_fused(input_ids, metadata):
                    raw_proposal = self._model.forward_tree_2b(input_ids, positions, metadata).contiguous()
                    if metadata.tree_verify:
                        if raw_proposal.ndim != 2 or raw_proposal.size(0) != batch_size or raw_proposal.size(1) != 8:
                            raise ValueError(
                                f"DSpark tree verify requires fused [B, 8] draft output; got {tuple(raw_proposal.shape)}"
                            )
                        if metadata.is_graph_warmup:
                            raw_proposal = raw_proposal.clone()
                            raw_proposal[:, -1].zero_()
                        verify_positions = self._fill_verify_positions(positions, batch_size, width)
                        out_draft = self._get_out_draft_buf(
                            batch_size, width, raw_proposal.dtype, raw_proposal.device
                        )
                        suf_dev: torch.Tensor | None = None
                        mode_dev: torch.Tensor | None = None
                        if parsed_suffix is not None and parsed_suffix[3] > 0:
                            tokens, avail, k_stride, _, _ = parsed_suffix
                            suf_dev, mode_dev = self._stage_partial_suffix(
                                tokens, avail, k_stride, batch_size, width, raw_proposal.device
                            )
                        ops.deepseek_v41_dspark_assemble_tree_step(
                            raw_proposal,
                            suf_dev,
                            mode_dev,
                            out_draft,
                            verify_positions,
                            width,
                            False,
                        )
                        return ModelOutput(
                            draft_proposal=DraftProposal(
                                token_ids=out_draft,
                                verify_positions=verify_positions,
                                tree_verify=True,
                            )
                        )
                    return ModelOutput(
                        draft_proposal=DraftProposal(
                            token_ids=raw_proposal,
                            verify_positions=None,
                            tree_verify=False,
                        )
                    )
        hidden = self._model.forward(input_ids, positions, input_embedding)
        if hidden.ndim != 2 or hidden.size(0) != input_ids.numel():
            raise ValueError("DSV4.1 DSpark draft must emit one hidden row per query row")
        return ModelOutput(hidden_states=hidden)


def _draft_capture_sizes(capture_sizes: tuple[int, ...], query_width: int) -> tuple[int, ...]:
    sizes = []
    for size in capture_sizes:
        if size % query_width:
            raise ValueError(f"DSpark graph_capture_sizes must align to the proposal width {query_width}; got {size}")
        sizes.append(size)
    return tuple(sizes)


class DsparkExecutionPipeline(ExecutionPipeline):
    def __init__(
        self,
        model: DsparkModelForCausalLM,
        query_width: int,
        runner_config: RunnerConfig,
        backend_factory: object,
        builders: tuple[object, ...],
    ) -> None:
        super().__init__(runner_config, backend_factory)
        if query_width <= 0:
            raise ValueError("DSpark proposal width must be positive")
        self._query_width = query_width
        self._draft_stage = DsparkDraftStage(model)
        self.draft_runner = self.register_runner(
            self._draft_stage,
            builders,
            query_width=query_width,
            graph_capture_sizes=_draft_capture_sizes(runner_config.graph_capture_sizes, query_width),
        )

    def reset_graphs(self) -> None:
        self._draft_stage.reset()
        super().reset_graphs()

    def execute(self, inputs: ModelInput) -> StageOutput:
        self._validate_inputs(inputs)
        return self.draft_runner.execute(inputs)

    def _warmup_one(self, inputs: ModelInput) -> StageOutput:
        self._validate_inputs(inputs)
        return self.draft_runner.warmup(inputs)

    def _validate_inputs(self, inputs: ModelInput) -> None:
        if inputs.input_ids.numel() % self._query_width:
            raise ValueError(
                f"DSV4.1 DSpark draft rows must be a multiple of the proposal width {self._query_width}; "
                f"got {inputs.input_ids.numel()}"
            )
        if inputs.positions.ndim != 1:
            raise ValueError("DSV4.1 DSpark draft requires 1-D positions")


def create_dspark_pipeline(context: PipelineBuildContext) -> DsparkExecutionPipeline:
    if len(context.models) != 1:
        raise ValueError("DSpark pipeline registration must declare exactly one draft model")
    name = next(iter(context.models))
    model = cast(DsparkModelForCausalLM, context.models[name])
    query_width = model.draft_query_width
    return DsparkExecutionPipeline(
        model=model,
        query_width=query_width,
        runner_config=context.runner_config,
        backend_factory=context.backend_factory,
        builders=context.model_builders[name],
    )


__all__ = ["DsparkDraftStage", "DsparkExecutionPipeline", "create_dspark_pipeline"]
