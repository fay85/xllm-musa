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

"""Qwen4 target and single-step MTP execution for the NPU runner."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.platforms.npu.execution_metadatas.qwen4 import Qwen4Inputs


@dataclass(frozen=True)
class _CaptureMetadata:
    block_table: torch.Tensor | None
    block_size: int
    is_spec_verify: bool
    dp_execution_token_counts: tuple[int, ...]
    raw_dp_execution_token_counts: tuple[int, ...]


class Qwen4Stage:
    """The worker schedules draft steps. A stage runs exactly one decoder pass."""

    # QSA consumes request-level page tables and live KV lengths.
    requires_native_attention_metadata = True
    model: torch.nn.Module

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        # The worker submits target verification as a fixed-width chunk.
        if not inputs.metadata.is_spec_verify and (
            inputs.metadata.is_prefill or inputs.metadata.is_chunked_prefill or any(inputs.input_batch.is_prefilling)
        ):
            return False
        batch, metadata = inputs.input_batch, inputs.metadata
        if self.model.is_mtp_draft:
            return getattr(metadata, "kv_seq_lens", None) is not None or bool(metadata.kv_seq_lens_host_values)
        if metadata.is_spec_verify and not batch.is_dummy:
            # A new slot needs the masked snapshot path until its first token.
            return bool(batch.num_computed_tokens) and all(n > 0 for n in batch.num_computed_tokens)
        return bool(batch.num_computed_tokens or metadata.kv_seq_lens_host_values)

    @staticmethod
    def graph_capture_input(inputs: ModelInput) -> ModelInput:
        # Capture executes multiple forwards. Use only padding slots so the
        # first real replay advances recurrent state exactly once.
        metadata = inputs.metadata
        # Preserve each replica's execution shape, but mask every expert row
        # until replay supplies the real batch.
        counts = inputs.dp_context.token_counts if inputs.dp_context is not None else ()
        scratch = _CaptureMetadata(
            block_table=metadata.block_table,
            block_size=metadata.block_size,
            is_spec_verify=metadata.is_spec_verify,
            dp_execution_token_counts=counts,
            raw_dp_execution_token_counts=(0,) * len(counts),
        )
        return replace(inputs, input_batch=replace(inputs.input_batch, is_dummy=True, sampling=None), metadata=scratch)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        inputs = get_execution_context(Qwen4Inputs)
        try:
            return self.model(input_ids, positions, input_embedding)
        finally:
            # Warmup and capture share the same buffers, but each forward must
            # record its own indexer and union page derivations.
            inputs.layer_shared_cache.clear()
