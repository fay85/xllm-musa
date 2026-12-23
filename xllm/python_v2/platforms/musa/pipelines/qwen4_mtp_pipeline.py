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

from collections.abc import Mapping
from dataclasses import replace
from typing import cast

import torch

from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.musa.execution_metadatas.qsa_metadata import QsaMetadata

from .recursive_mtp_pipeline import RecursiveMtpDraftStage, RecursiveMtpExecutionPipeline


class Qwen4MtpDraftStage(RecursiveMtpDraftStage):
    def graph_warmup_variants(self, inputs: ModelInput) -> tuple[int, ...]:
        return self._model().graph_warmup_variants(inputs)

    def graph_variant(self, inputs: ModelInput) -> int:
        return self._model().graph_variant(inputs)

    def prepare_graph_inputs(self, tokens: torch.Tensor, contexts: dict[type[object], object], variant: int) -> None:
        self._model().prepare_graph_inputs(tokens, contexts, variant)

    def _step(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        embedding: torch.Tensor,
        selected: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, carried = self._model().model(tokens, positions, embedding)
        if selected is None:
            return hidden, carried
        return hidden.index_select(0, selected), carried.index_select(0, selected)

    def _step_contexts(
        self, contexts: Mapping[type[object], object], metadata: PagedAttentionMetadata
    ) -> dict[type[object], object]:
        result = super()._step_contexts(contexts, metadata)
        qsa = replace(cast("QsaMetadata", contexts[QsaMetadata]), complete=None, may_share_request=False)
        if qsa.sparse:
            qsa.prepare_decode(metadata, sparse=True)
        result[QsaMetadata] = qsa
        return result


class Qwen4MtpExecutionPipeline(RecursiveMtpExecutionPipeline):
    stage_class = Qwen4MtpDraftStage

    def _embedding_width(self) -> int:
        cfg = self.runner.model.cfg
        return cfg.hidden_size * cfg.hc_count
