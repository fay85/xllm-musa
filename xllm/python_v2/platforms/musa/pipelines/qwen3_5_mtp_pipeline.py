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

"""Capture repair/current attention and recursive greedy MTP in one graph."""

from __future__ import annotations

from dataclasses import replace
from typing import cast
from weakref import ref

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.execution_pipeline import ExecutionPipeline, PipelineBuildContext
from xllm.python_v2.model_executor.forward_context import (
    get_execution_context,
    get_forward_context,
    set_forward_context,
)
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import DraftProposal, ModelOutput, StageOutput
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.execution_metadatas.mtp_draft_metadata import (
    MtpDraftMetadata,
    MtpDraftMetadataBuilder,
    mtp_step_kv_lengths,
)
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.musa.models.speculative.qwen3_5_mtp import Qwen3_5MtpForCausalLM
from xllm.python_v2.platforms.musa.ops.distributed.communication import tp_argmax


class MtpDraftStage(nn.Module):
    def __init__(self, model: Qwen3_5MtpForCausalLM) -> None:
        super().__init__()
        self._model = ref(model)

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        return inputs.input_embedding is not None and self._model().can_execute_graph(inputs)

    def _greedy(self, hidden: torch.Tensor) -> torch.Tensor:
        model = self._model()
        compact_tokens = model.try_compact_greedy_tokens(hidden)
        if compact_tokens is not None:
            return compact_tokens
        head = model.lm_head
        logits = torch.nn.functional.linear(hidden, head.weight, head.bias)
        return tp_argmax(logits, head.tp_size)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> ModelOutput:
        draft = get_execution_context(MtpDraftMetadata)
        metadata = get_execution_context(PagedAttentionMetadata)
        if draft is None or draft.selected_rows is None or metadata is None or input_embedding is None:
            raise ValueError("Recursive MTP requires row selection, paged attention and carried hidden states")
        model = self._model()
        selected = draft.selected_rows.clamp_min(0)
        hidden = model.model(input_ids, positions, input_embedding).index_select(0, selected)
        tokens = self._greedy(hidden)
        proposals = [tokens]
        base_positions = positions.index_select(-1, selected)
        table = metadata.block_table.index_select(0, selected)
        page_size = next(iter(metadata.caches.values()))[0].shape[1]
        context = get_forward_context()
        valid = None if metadata.draft_step_slot_mappings else (draft.selected_rows >= 0)
        step_cu_seqlens = (
            metadata.cu_seqlens[: tokens.numel() + 1]
            if (metadata.is_graph and metadata.cu_seqlens.numel() >= tokens.numel() + 1)
            else torch.arange(tokens.numel() + 1, device=input_ids.device, dtype=torch.int32)
        )
        for step in range(1, draft.num_steps):
            # Persistent lengths are the tensor the step's scheduler was built from.
            # Eager draft steps still derive them here.
            if metadata.draft_step_lengths:
                lengths = metadata.draft_step_lengths[step - 1]
            else:
                lengths = mtp_step_kv_lengths(metadata.kv_seq_lens, draft.selected_rows, step)
            if metadata.draft_step_slot_mappings:
                step_slot_mapping = metadata.draft_step_slot_mappings[step - 1]
            else:
                assert valid is not None
                cache_positions = lengths - 1
                blocks = table.gather(1, (cache_positions // page_size).long()[:, None]).flatten()
                step_slot_mapping = torch.where(valid, blocks * page_size + cache_positions % page_size, -1).int()
            host_lengths = (
                tuple(int(value) for value in lengths.tolist())
                if input_ids.device.type == "cpu"
                else (draft.max_seq_len,) * tokens.numel()
            )
            step_scheduler = None
            if metadata.draft_step_schedulers:
                step_scheduler = metadata.draft_step_schedulers[step - 1]
            later = replace(
                metadata,
                slot_mapping=step_slot_mapping,
                kv_seq_lens=lengths,
                block_table=table,
                cu_seqlens=step_cu_seqlens,
                query_lengths=(1,) * tokens.numel(),
                kv_lengths=host_lengths,
                max_query_len=1,
                max_seq_len=draft.max_seq_len,
                is_prefill=False,
                schedulers={},
                graph_scheduler=step_scheduler,
            )
            with set_forward_context(
                replace(context, execution_contexts={**context.execution_contexts, PagedAttentionMetadata: later})
            ):
                hidden = model.model(tokens, base_positions + step, hidden)
            tokens = self._greedy(hidden)
            proposals.append(tokens)
        return ModelOutput(draft_proposal=DraftProposal(torch.stack(proposals, dim=1)))


class Qwen3_5MtpExecutionPipeline(ExecutionPipeline):
    def __init__(self, context: PipelineBuildContext) -> None:
        super().__init__(context.runner_config, context.backend_factory)
        model = cast(Qwen3_5MtpForCausalLM, context.models["draft"])
        builders = context.model_builders["draft"]
        self._draft_builder = next(builder for builder in builders if isinstance(builder, MtpDraftMetadataBuilder))
        self._warm_recursive = int(context.config.get("dp_size", 1)) == 1 or bool(
            context.config.get("independent_dp", False)
        )
        self.runner = self.register_runner(model, builders)
        # Every logical request has a repair/current pair in the recursive graph.
        self._runner_config = replace(
            context.runner_config, max_seqs_per_batch=context.runner_config.max_seqs_per_batch * 2
        )
        self.draft_runner = self.register_runner(
            MtpDraftStage(model),
            builders,
            graph_capture_sizes=tuple(size * 2 for size in context.runner_config.graph_capture_sizes),
        )

    def execute(self, inputs: ModelInput) -> StageOutput:
        if inputs.input_batch.sampling is None:
            return self.runner.execute(inputs)
        output = self.draft_runner.execute(inputs)
        if not isinstance(output, ModelOutput) or output.draft_proposal is None:
            raise TypeError("Recursive MTP must return a complete draft proposal")
        requests = inputs.input_batch.num_tokens // 2
        return replace(
            output, draft_proposal=replace(output.draft_proposal, token_ids=output.draft_proposal.token_ids[:requests])
        )

    def _warmup_one(self, inputs: ModelInput) -> StageOutput:
        output = self.runner.warmup(inputs)
        if not self._warm_recursive or inputs.input_batch.num_reqs == 0 or any(inputs.input_batch.is_prefilling):
            return output
        metadata = inputs.metadata
        if not isinstance(metadata, AttentionMetadataView) or metadata.block_table is None:
            return output
        rows = inputs.input_batch.num_tokens
        tokens = inputs.input_ids[:rows].repeat_interleave(2)
        positions = inputs.positions[..., :rows].repeat_interleave(2, dim=-1)
        embedding = inputs.input_embedding
        if embedding is None:
            embedding = next(self.runner.model.parameters()).new_zeros(rows, self.runner.model.cfg.hidden_size)
        selected = torch.arange(1, rows * 2, 2, device=tokens.device, dtype=torch.long)
        batch = replace(
            inputs.input_batch,
            input_ids=tokens,
            positions=positions,
            num_reqs=rows * 2,
            num_tokens=rows * 2,
            num_tokens_after_padding=rows * 2,
            num_scheduled_tokens=(1,) * (rows * 2),
            num_computed_tokens=tuple(value for value in inputs.input_batch.num_computed_tokens for _ in range(2)),
            query_start_loc=tuple(range(rows * 2 + 1)),
            is_prefilling=(False,) * (rows * 2),
            sampling=MtpDraftMetadata(selected, self._draft_builder.num_steps),
            is_padding=None,
        )
        metadata = replace(
            metadata,
            slot_mapping=metadata.slot_mapping.repeat_interleave(2),
            block_table=metadata.block_table.repeat_interleave(2, dim=0),
            kv_seq_lens=metadata.kv_seq_lens.repeat_interleave(2),
            kv_seq_lens_host_values=tuple(value for value in metadata.kv_seq_lens_host_values for _ in range(2)),
            q_cu_seq_lens=torch.arange(rows * 2 + 1, device=tokens.device, dtype=torch.int32),
            q_cu_seq_lens_host_values=tuple(range(rows * 2 + 1)),
            slot_mapping_host_values=None
            if metadata.slot_mapping_host_values is None
            else tuple(value for value in metadata.slot_mapping_host_values for _ in range(2)),
            block_table_host_values=None
            if metadata.block_table_host_values is None
            else tuple(value for value in metadata.block_table_host_values for _ in range(2)),
        )
        dp_context = (
            None
            if inputs.dp_context is None
            else replace(
                inputs.dp_context,
                token_counts=tuple(count * 2 for count in inputs.dp_context.token_counts),
            )
        )
        self.draft_runner.warmup(
            replace(
                inputs,
                input_ids=tokens,
                positions=positions,
                input_batch=batch,
                metadata=metadata,
                input_embedding=embedding[:rows].repeat_interleave(2, dim=0),
                dp_context=dp_context,
            )
        )
        return output


def create_qwen3_5_mtp_pipeline(context: PipelineBuildContext) -> Qwen3_5MtpExecutionPipeline:
    return Qwen3_5MtpExecutionPipeline(context)
