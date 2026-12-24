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


def _parse_suffix_proposal(
    suffix_tokens: tuple[int, ...],
    batch_size: int,
    width: int,
) -> tuple[list[int], list[int], int, int, int] | None:
    """Validate and summarize per-request local suffix draft tokens."""
    if batch_size <= 0 or width <= 0 or not suffix_tokens or len(suffix_tokens) % batch_size != 0:
        return None
    k_stride = len(suffix_tokens) // batch_size
    if k_stride < width or k_stride > _MAX_SUFFIX_STRIDE:
        return None
    tokens: list[int] = list(suffix_tokens)
    avail: list[int] = []
    rows_with_hit = 0
    rows_full_hit = 0
    for seq_idx in range(batch_size):
        row_base = seq_idx * k_stride
        take = 0
        for tok_idx in range(k_stride):
            if tokens[row_base + tok_idx] >= 0 and take == tok_idx:
                take += 1
        avail.append(take)
        if take > 0:
            rows_with_hit += 1
        if take >= width:
            rows_full_hit += 1
    return tokens, avail, k_stride, rows_with_hit, rows_full_hit


def _build_default_verify_positions(
    positions: torch.Tensor,
    batch_size: int,
    width: int,
) -> torch.Tensor:
    base = positions.view(batch_size, width)[:, 0]
    offsets = torch.arange(width + 1, dtype=positions.dtype, device=positions.device).unsqueeze(0)
    return (base.unsqueeze(1) + offsets).reshape(-1).contiguous()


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
        self._skip_pin_tokens: torch.Tensor | None = None
        self._skip_copy_done: object | None = None
        self._merge_pin_tokens: torch.Tensor | None = None
        self._merge_pin_mode: torch.Tensor | None = None
        self._merge_dev_tokens: torch.Tensor | None = None
        self._merge_dev_mode: torch.Tensor | None = None
        self._merge_copy_done: object | None = None

    @staticmethod
    def _record_device_event(device: torch.device) -> object | None:
        backend = getattr(torch, device.type, None)
        event_cls = getattr(backend, "Event", None)
        if event_cls is None:
            return None
        event = event_cls()
        event.record()
        return event

    @staticmethod
    def _sync_device_event(event: object | None) -> None:
        if event is None:
            return
        sync = getattr(event, "synchronize", None)
        if callable(sync):
            sync()

    def _stage_full_suffix_tokens(
        self, skip_rows: list[list[int]], batch_size: int, width: int, device: torch.device
    ) -> torch.Tensor:
        if device.type == "cpu":
            return torch.tensor(skip_rows, dtype=torch.int64, device=device)
        self._sync_device_event(self._skip_copy_done)
        needed = batch_size * width
        if self._skip_pin_tokens is None or self._skip_pin_tokens.numel() < needed:
            self._skip_pin_tokens = torch.empty(
                max(256, needed), dtype=torch.int64, device="cpu", pin_memory=True
            )
        pin_view = self._skip_pin_tokens[:needed].view(batch_size, width)
        pin_view.copy_(torch.tensor(skip_rows, dtype=torch.int64))
        skip_tokens = pin_view.to(device, non_blocking=True)
        self._skip_copy_done = self._record_device_event(device)
        return skip_tokens

    def _stage_partial_suffix(
        self,
        suf_rows: list[list[int]],
        mode_vals: list[int],
        batch_size: int,
        width: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if device.type == "cpu":
            return (
                torch.tensor(suf_rows, dtype=torch.int64, device=device),
                torch.tensor(mode_vals, dtype=torch.int32, device=device),
            )
        self._sync_device_event(self._merge_copy_done)
        needed = batch_size * width
        if self._merge_pin_tokens is None or self._merge_pin_tokens.numel() < needed:
            self._merge_pin_tokens = torch.empty(
                max(256, needed), dtype=torch.int64, device="cpu", pin_memory=True
            )
        if self._merge_pin_mode is None or self._merge_pin_mode.numel() < batch_size:
            self._merge_pin_mode = torch.empty(
                max(64, batch_size), dtype=torch.int32, device="cpu", pin_memory=True
            )
        if (
            self._merge_dev_tokens is None
            or self._merge_dev_tokens.device != device
            or self._merge_dev_tokens.numel() < needed
        ):
            self._merge_dev_tokens = torch.empty(max(256, needed), dtype=torch.int64, device=device)
        if (
            self._merge_dev_mode is None
            or self._merge_dev_mode.device != device
            or self._merge_dev_mode.numel() < batch_size
        ):
            self._merge_dev_mode = torch.empty(max(64, batch_size), dtype=torch.int32, device=device)
        pin_tok_view = self._merge_pin_tokens[:needed].view(batch_size, width)
        pin_mode_view = self._merge_pin_mode[:batch_size]
        pin_tok_view.copy_(torch.tensor(suf_rows, dtype=torch.int64))
        pin_mode_view.copy_(torch.tensor(mode_vals, dtype=torch.int32))
        suf_dev = self._merge_dev_tokens[:needed].view(batch_size, width)
        mode_dev = self._merge_dev_mode[:batch_size]
        suf_dev.copy_(pin_tok_view, non_blocking=True)
        mode_dev.copy_(pin_mode_view, non_blocking=True)
        self._merge_copy_done = self._record_device_event(device)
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
                    skip_rows = [
                        tokens[seq_idx * k_stride : seq_idx * k_stride + width] for seq_idx in range(batch_size)
                    ]
                    skip_tokens = self._stage_full_suffix_tokens(skip_rows, batch_size, width, input_ids.device)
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
                        verify_positions = _build_default_verify_positions(positions, batch_size, width)
                        out_draft = torch.empty(
                            (batch_size, width), dtype=raw_proposal.dtype, device=raw_proposal.device
                        )
                        suf_dev: torch.Tensor | None = None
                        mode_dev: torch.Tensor | None = None
                        if parsed_suffix is not None and parsed_suffix[3] > 0:
                            tokens, avail, k_stride, _, _ = parsed_suffix
                            suf_rows: list[list[int]] = []
                            mode_vals: list[int] = []
                            for seq_idx in range(batch_size):
                                row_take = avail[seq_idx]
                                row_base = seq_idx * k_stride
                                suf_rows.append(
                                    [tokens[row_base + t] if t < row_take else -1 for t in range(width)]
                                )
                                if row_take <= 0:
                                    mode_vals.append(0)
                                elif row_take >= width and k_stride >= width:
                                    mode_vals.append(2)
                                else:
                                    mode_vals.append(1)
                            suf_dev, mode_dev = self._stage_partial_suffix(
                                suf_rows, mode_vals, batch_size, width, raw_proposal.device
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
        self.draft_runner = self.register_runner(
            DsparkDraftStage(model),
            builders,
            query_width=query_width,
            graph_capture_sizes=_draft_capture_sizes(runner_config.graph_capture_sizes, query_width),
        )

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
