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
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView


class EagerRunner:
    last_graph_rows: int | None = None

    def __init__(self, model: nn.Module, builders: Sequence[ExecutionMetadataBuilder]) -> None:
        self.model = model
        self.builders = tuple(builders)
        self._short_prefill_warmed_up = False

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
        context = ForwardContext(contexts, inputs.layer_synchronizer, inputs.layer_load_context)
        with set_forward_context(context):
            output = self.model(inputs.input_ids, inputs.positions, inputs.input_embedding)
        return cast(StageOutput, output)
