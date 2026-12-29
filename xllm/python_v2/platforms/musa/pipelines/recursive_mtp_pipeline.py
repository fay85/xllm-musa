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

"""Capture accepted-prefix attention and recursive greedy MTP in one graph."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import replace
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
    mtp_draft_selection,
    mtp_step_kv_lengths,
)
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.musa.ops.distributed.communication import tp_argmax


class RecursiveMtpDraftStage(nn.Module, ABC):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self._model = ref(model)

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        return inputs.input_embedding is not None and self._model().can_execute_graph(inputs)

    def _step_contexts(
        self, contexts: Mapping[type[object], object], metadata: PagedAttentionMetadata
    ) -> dict[type[object], object]:
        return {**contexts, PagedAttentionMetadata: metadata}

    @abstractmethod
    def _step(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        embedding: torch.Tensor,
        selected: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return hidden states for sampling and the state carried into the next step."""

    def _greedy(self, hidden: torch.Tensor) -> torch.Tensor:
        model = self._model()
        draft_greedy = getattr(model, "draft_greedy_tokens", None)
        if draft_greedy is not None:
            tokens = draft_greedy(hidden)
            if tokens is not None:
                return tokens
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
        selected = draft.selected_rows.clamp_min(0)
        hidden, carried = self._step(input_ids, positions, input_embedding, selected)
        tokens = self._greedy(hidden)
        if draft.num_steps == 1:
            return ModelOutput(draft_proposal=DraftProposal(tokens[:, None]))
        proposals = [tokens]
        page_size = next(iter(metadata.caches.values()))[0].shape[1]
        lengths = metadata.draft_step_lengths_buffer
        if lengths is None:
            steps = torch.arange(1, draft.num_steps, device=input_ids.device, dtype=metadata.kv_seq_lens.dtype)
            lengths = mtp_step_kv_lengths(metadata.kv_seq_lens, draft.selected_rows, steps[:, None])
        elif metadata.in_graph_draft_schedulers:
            torch.ops.xllm_ops.qwen4_update_mtp_draft_step_lengths(metadata.kv_seq_lens, draft.selected_rows, lengths)
            if metadata.needs_graph_scheduler and metadata.draft_step_scheduler_updaters:
                for held, destination, updater in zip(
                    lengths.unbind(),
                    metadata.draft_step_schedulers,
                    metadata.draft_step_scheduler_updaters,
                    strict=True,
                ):
                    updater(held, destination, None, None)
        if (
            input_ids.device.type == "musa"
            and metadata.block_table.stride(1) == 1
            and hasattr(torch.ops.xllm_ops, "mtp_prepare_draft_step_metadata")
        ):
            step_positions_all, table, slots, cu_seqlens = torch.ops.xllm_ops.mtp_prepare_draft_step_metadata(
                positions, metadata.block_table, draft.selected_rows, lengths, page_size
            )
            step_positions_list = step_positions_all.unbind()
        else:
            base_positions = positions.index_select(-1, selected)
            table = metadata.block_table.index_select(0, selected)
            cache_positions = lengths - 1
            blocks = table.T.gather(0, (cache_positions // page_size).long())
            slots = torch.where(draft.selected_rows >= 0, blocks * page_size + cache_positions % page_size, -1).int()
            cu_seqlens = torch.arange(tokens.numel() + 1, device=input_ids.device, dtype=torch.int32)
            step_positions_list = tuple(base_positions + (index + 1) for index in range(lengths.shape[0]))
        context = get_forward_context()
        for index, (step_lengths, step_slots, step_positions) in enumerate(
            zip(lengths.unbind(), slots.unbind(), step_positions_list, strict=True)
        ):
            step_scheduler = metadata.draft_step_schedulers[index] if metadata.draft_step_schedulers else None
            later = replace(
                metadata,
                slot_mapping=step_slots,
                kv_seq_lens=step_lengths,
                block_table=table,
                cu_seqlens=cu_seqlens,
                query_lengths=(1,) * tokens.numel(),
                kv_lengths=None,
                max_query_len=1,
                max_seq_len=draft.max_seq_len,
                is_prefill=False,
                schedulers={},
                graph_scheduler=step_scheduler,
            )
            with set_forward_context(
                replace(context, execution_contexts=self._step_contexts(context.execution_contexts, later))
            ):
                hidden, carried = self._step(tokens, step_positions, carried)
            tokens = self._greedy(hidden)
            proposals.append(tokens)
        return ModelOutput(draft_proposal=DraftProposal(torch.stack(proposals, dim=1)))


class RecursiveMtpExecutionPipeline(ExecutionPipeline, ABC):
    stage_class: type[RecursiveMtpDraftStage]

    def __init__(self, context: PipelineBuildContext) -> None:
        super().__init__(context.runner_config, context.backend_factory)
        model = context.models["draft"]
        builders = context.model_builders["draft"]
        self._num_draft_steps = next(
            builder.num_steps for builder in builders if isinstance(builder, MtpDraftMetadataBuilder)
        )
        self._warm_recursive = int(context.config.get("dp_size", 1)) == 1 or bool(
            context.config.get("independent_dp", False)
        )
        self.runner = self.register_runner(model, builders)
        prefix_width = self._num_draft_steps + 1
        self.draft_runner = self.register_runner(
            self.stage_class(model),
            builders,
            max_seqs_per_batch=context.runner_config.max_seqs_per_batch * prefix_width,
            graph_capture_sizes=tuple(size * prefix_width for size in context.runner_config.graph_capture_sizes),
        )

    def execute(self, inputs: ModelInput) -> StageOutput:
        if inputs.input_batch.sampling is None:
            return self.runner.execute(inputs)
        selection = mtp_draft_selection(inputs.input_batch)
        if selection is None:
            message = "Recursive MTP requires draft row selection"
            raise ValueError(message)
        output = self.draft_runner.execute(inputs)
        if not isinstance(output, ModelOutput) or output.draft_proposal is None:
            raise TypeError("Recursive MTP must return a complete draft proposal")
        requests = selection[0].numel()
        return replace(
            output, draft_proposal=replace(output.draft_proposal, token_ids=output.draft_proposal.token_ids[:requests])
        )

    @abstractmethod
    def _embedding_width(self) -> int:
        """Width of the state carried between draft steps."""

    def _warmup_one(self, inputs: ModelInput) -> StageOutput:
        output = self.runner.warmup(inputs)
        if not self._warm_recursive or inputs.input_batch.num_reqs == 0 or any(inputs.input_batch.is_prefilling):
            return output
        metadata = inputs.metadata
        if (
            not isinstance(metadata, AttentionMetadataView)
            or metadata.block_table is None
            or metadata.kv_seq_lens is None
            or metadata.kv_seq_lens_host_values is None
        ):
            return output
        rows = inputs.input_batch.num_tokens
        prefix_width = self._num_draft_steps + 1
        total = rows * prefix_width
        tokens = inputs.input_ids[:rows].repeat_interleave(prefix_width)
        positions = inputs.positions[..., :rows].repeat_interleave(prefix_width, dim=-1)
        embedding = inputs.input_embedding
        if embedding is None:
            embedding = next(self.runner.model.parameters()).new_zeros(rows, self._embedding_width())
        selected = torch.arange(prefix_width - 1, total, prefix_width, device=tokens.device, dtype=torch.long)
        batch = replace(
            inputs.input_batch,
            input_ids=tokens,
            positions=positions,
            num_reqs=total,
            num_tokens=total,
            num_tokens_after_padding=total,
            num_scheduled_tokens=(1,) * total,
            num_computed_tokens=tuple(
                value for value in inputs.input_batch.num_computed_tokens for _ in range(prefix_width)
            ),
            query_start_loc=tuple(range(total + 1)),
            is_prefilling=(False,) * total,
            sampling=MtpDraftMetadata(selected, self._num_draft_steps),
            is_padding=None,
        )
        metadata = replace(
            metadata,
            slot_mapping=metadata.slot_mapping.repeat_interleave(prefix_width),
            block_table=metadata.block_table.repeat_interleave(prefix_width, dim=0),
            kv_seq_lens=metadata.kv_seq_lens.repeat_interleave(prefix_width),
            kv_seq_lens_host_values=tuple(
                value for value in metadata.kv_seq_lens_host_values for _ in range(prefix_width)
            ),
            q_cu_seq_lens=torch.arange(total + 1, device=tokens.device, dtype=torch.int32),
            q_cu_seq_lens_host_values=tuple(range(total + 1)),
            slot_mapping_host_values=None
            if metadata.slot_mapping_host_values is None
            else tuple(value for value in metadata.slot_mapping_host_values for _ in range(prefix_width)),
            block_table_host_values=None
            if metadata.block_table_host_values is None
            else tuple(value for value in metadata.block_table_host_values for _ in range(prefix_width)),
        )
        dp_context = (
            None
            if inputs.dp_context is None
            else replace(
                inputs.dp_context,
                token_counts=tuple(count * prefix_width for count in inputs.dp_context.token_counts),
            )
        )
        self.draft_runner.warmup(
            replace(
                inputs,
                input_ids=tokens,
                positions=positions,
                input_batch=batch,
                metadata=metadata,
                input_embedding=embedding[:rows].repeat_interleave(prefix_width, dim=0),
                dp_context=dp_context,
            )
        )
        return output
