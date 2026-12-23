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
            can_fused = getattr(self._model, "can_propose_tree_fused", None)
            if metadata is not None and callable(can_fused) and can_fused(input_ids, metadata):
                tree = self._model.forward_tree_2b(input_ids, positions, metadata)
                return ModelOutput(draft_proposal=DraftProposal(tree))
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
