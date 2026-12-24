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

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import cast

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.execution_context import ExecutionMetadataBuilder, validate_metadata
from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import StageOutput
from xllm.python_v2.model_executor.runner import RunnerConfig
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadata
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.musa.execution_metadatas.pcp_metadata import (
    PcpMetadata,
    build_pcp_metadata,
    validate_sharded_embedding_for_metadata,
)
from xllm.python_v2.platforms.musa.ops.distributed.pcp_exchange import PcpExchange, drain_pending_deferred_sync


class EagerRunner:
    last_graph_rows: int | None = None

    def __init__(
        self,
        model: nn.Module,
        builders: Sequence[ExecutionMetadataBuilder],
        config: RunnerConfig | None = None,
    ) -> None:
        self.model = model
        self.builders = tuple(builders)
        self._short_prefill_warmed_up = False
        model_cfg = config.model_config if config is not None else {}
        self._cp_size = int(model_cfg.get("cp_size", 1))
        self._cp_rank = int(model_cfg.get("cp_rank", 0))
        self._instance_role = str(model_cfg.get("instance_role", "DEFAULT"))
        self._enable_prefix_cache = bool(model_cfg.get("enable_prefix_cache", False))

    def can_execute(self, inputs: ModelInput) -> bool:
        return True

    def warmup(self, inputs: ModelInput) -> StageOutput:
        batch = inputs.input_batch
        if (
            not self._short_prefill_warmed_up
            and not batch.is_dummy
            and batch.num_reqs == 1
            and batch.is_prefilling == (True,)
            and batch.num_computed_tokens == (0,)
            and batch.num_tokens > 1
            and isinstance(inputs.metadata, AttentionMetadataView)
        ):
            tokens, positions = inputs.input_ids[:1], inputs.positions[..., :1]
            boundaries = torch.tensor((0, 1), dtype=torch.int32, device=tokens.device)
            short_batch = replace(
                batch,
                input_ids=tokens,
                positions=positions,
                num_tokens=1,
                num_tokens_after_padding=1,
                num_scheduled_tokens=(1,),
                num_computed_tokens=(0,),
                query_start_loc=(0, 1),
                sampling=None,
                is_padding=None,
                hidden_states=None,
            )
            metadata = replace(
                inputs.metadata,
                slot_mapping=inputs.metadata.slot_mapping[:1],
                kv_seq_lens=boundaries[1:],
                q_cu_seq_lens=boundaries,
                has_initial_state=torch.zeros(1, dtype=torch.bool, device=tokens.device),
                is_prefill=True,
                is_chunked_prefill=False,
                q_cu_seq_lens_host_values=(0, 1),
                kv_seq_lens_host_values=(1,),
                slot_mapping_host_values=None,
            )
            self.execute(
                replace(
                    inputs,
                    input_ids=tokens,
                    positions=positions,
                    input_batch=short_batch,
                    metadata=metadata,
                    input_embedding=None if inputs.input_embedding is None else inputs.input_embedding[:1],
                )
            )
            self._short_prefill_warmed_up = True
        return self.execute(inputs)

    def reset_graphs(self) -> None:
        self._short_prefill_warmed_up = False
        return None

    def execute(self, inputs: ModelInput) -> StageOutput:
        contexts = {}
        for builder in self.builders:
            value = builder.build(inputs.input_batch, inputs.metadata)
            validate_metadata(builder, value)
            contexts[builder.metadata_type] = value
        pcp_exchange: PcpExchange | None = None
        if self._cp_size > 1:
            paged_meta = contexts.get(PagedAttentionMetadata)
            gdn_meta = contexts.get(GdnMetadata)
            pcp_meta = build_pcp_metadata(
                num_rows=int(inputs.positions.shape[-1]),
                cp_size=self._cp_size,
                cp_rank=self._cp_rank,
                instance_role=self._instance_role,
                enable_prefix_cache=self._enable_prefix_cache,
                paged_metadata=paged_meta if isinstance(paged_meta, PagedAttentionMetadata) else None,
                gdn_metadata=gdn_meta if isinstance(gdn_meta, GdnMetadata) else None,
                step_info=inputs.pcp_step_info,
            )
            if inputs.sharded_input_embedding is not None:
                validate_sharded_embedding_for_metadata(inputs.sharded_input_embedding, pcp_meta)
                if pcp_meta is not None:
                    pcp_meta.sharded_input_embedding = inputs.sharded_input_embedding
            if pcp_meta is not None:
                pcp_exchange = PcpExchange(pcp_meta)
                contexts[PagedAttentionMetadata] = pcp_meta.local_paged_metadata
                if pcp_meta.local_gdn_metadata is not None:
                    contexts[GdnMetadata] = pcp_meta.local_gdn_metadata
                contexts[PcpMetadata] = pcp_meta
                contexts[PcpExchange] = pcp_exchange
        elif inputs.sharded_input_embedding is not None:
            raise RuntimeError("Received sharded PCP input embedding when cp_size == 1")
        context = ForwardContext(contexts, inputs.layer_synchronizer, inputs.layer_load_context)
        try:
            with set_forward_context(context):
                output = self.model(inputs.input_ids, inputs.positions, inputs.input_embedding)
        except BaseException:
            if pcp_exchange is not None:
                pcp_exchange.abort()
            drain_pending_deferred_sync()
            raise
        return cast(StageOutput, output)
