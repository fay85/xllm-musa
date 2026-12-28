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

from dataclasses import replace
from typing import TypeVar, cast

import torch

from xllm.python_v2.model_executor.execution_pipeline import (
    PipelineBuildContext,
    SingleModelExecutionPipeline,
    create_single_model_pipeline,
)
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import StageOutput
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView

_Sliceable = TypeVar("_Sliceable", torch.Tensor, tuple)


def _slice(value: _Sliceable | None, span: slice) -> _Sliceable | None:
    return None if value is None else value[span]


def _phase_input(inputs: ModelInput, start: int, end: int) -> ModelInput:
    batch = inputs.input_batch
    metadata = cast(AttentionMetadataView, inputs.metadata)
    requests = slice(start, end)
    offset = batch.query_start_loc[start]
    tokens = slice(offset, batch.query_start_loc[end])
    count = tokens.stop - offset
    prefill = batch.is_prefilling[start]
    boundaries = tuple(value - offset for value in batch.query_start_loc[start : end + 1])
    part = replace(
        batch,
        input_ids=inputs.input_ids[tokens],
        positions=inputs.positions[..., tokens],
        num_reqs=end - start,
        num_tokens=count,
        num_tokens_after_padding=count,
        is_prefilling=batch.is_prefilling[requests],
        num_scheduled_tokens=batch.num_scheduled_tokens[requests],
        num_computed_tokens=batch.num_computed_tokens[requests],
        query_start_loc=boundaries,
        is_padding=_slice(batch.is_padding, tokens),
        sampling=None,
    )
    cumulative = metadata.q_cu_seq_lens
    view = replace(
        metadata,
        slot_mapping=metadata.slot_mapping[tokens],
        slot_mapping_host_values=_slice(metadata.slot_mapping_host_values, tokens),
        block_table=_slice(metadata.block_table, requests),
        block_table_host_values=_slice(metadata.block_table_host_values, requests),
        kv_seq_lens=_slice(metadata.kv_seq_lens, requests),
        kv_seq_lens_host_values=_slice(metadata.kv_seq_lens_host_values, requests),
        q_cu_seq_lens=cumulative[start : end + 1] - offset if prefill and cumulative is not None else None,
        q_cu_seq_lens_host_values=boundaries,
        linear_state_indices=_slice(metadata.linear_state_indices, requests),
        linear_state_read_ids_host_values=_slice(metadata.linear_state_read_ids_host_values, requests),
        linear_state_write_ids_host_values=_slice(metadata.linear_state_write_ids_host_values, requests),
        has_initial_state=_slice(metadata.has_initial_state, requests),
        linear_state_validity_host_values=_slice(metadata.linear_state_validity_host_values, requests),
        is_prefill=prefill and metadata.is_prefill,
        is_chunked_prefill=prefill and metadata.is_chunked_prefill,
    )
    return replace(inputs, input_ids=part.input_ids, positions=part.positions, input_batch=part, metadata=view)


class Qwen4ExecutionPipeline(SingleModelExecutionPipeline):
    """Keep active decode requests on their normal kernels in decode-first mixed batches."""

    def execute(self, inputs: ModelInput) -> StageOutput:
        batch = inputs.input_batch
        phases = batch.is_prefilling
        if not phases or phases[0] or not any(phases):
            return self.runner.execute(inputs)

        split = phases.index(True)
        metadata = inputs.metadata
        if (
            not all(phases[split:])
            or batch.is_dummy
            or batch.hidden_states is not None
            or batch.num_scheduled_tokens[:split] != (1,) * split
            or inputs.layer_synchronizer is not None
            or inputs.layer_load_context is not None
            or inputs.input_embedding is not None
            or inputs.sharded_input_embedding is not None
            or inputs.pcp_step_info is not None
            or not isinstance(metadata, AttentionMetadataView)
            or metadata.is_spec_verify
            or metadata.num_accepted_tokens is not None
            or metadata.linear_state_read_indices is not None
            or metadata.linear_state_write_indices is not None
        ):
            return self.runner.execute(inputs)

        slots = metadata.linear_state_write_ids_host_values
        validity = metadata.linear_state_validity_host_values
        if not slots or len(slots) != batch.num_reqs or len(set(slots)) != batch.num_reqs or min(slots[:split]) <= 0:
            return self.runner.execute(inputs)
        if metadata.has_initial_state is not None and validity is None:
            return self.runner.execute(inputs)
        if validity is not None and (len(validity) != batch.num_reqs or not all(validity[:split])):
            return self.runner.execute(inputs)

        decode = _phase_input(inputs, 0, split)
        prefill = _phase_input(inputs, split, batch.num_reqs)
        decoded = cast(torch.Tensor, self.runner.execute(decode))
        encoded = cast(torch.Tensor, self.runner.execute(prefill))
        return torch.cat((decoded, encoded))


def create_qwen4_pipeline(context: PipelineBuildContext) -> SingleModelExecutionPipeline:
    config = context.runner_config
    if config.query_width != 1 or any(int(context.config.get(key, 1)) > 1 for key in ("dp_size", "cp_size")):
        return create_single_model_pipeline(context)
    return Qwen4ExecutionPipeline(
        context.models["main"], context.model_builders["main"], config, context.backend_factory
    )
