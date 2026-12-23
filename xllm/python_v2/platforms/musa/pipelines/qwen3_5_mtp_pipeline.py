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

import torch

from xllm.python_v2.model_executor.execution_pipeline import PipelineBuildContext

from .recursive_mtp_pipeline import RecursiveMtpDraftStage, RecursiveMtpExecutionPipeline


class Qwen3_5MtpDraftStage(RecursiveMtpDraftStage):
    def _step(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        embedding: torch.Tensor,
        selected: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self._model().model(tokens, positions, embedding)
        if selected is not None:
            hidden = hidden.index_select(0, selected)
        return hidden, hidden


class Qwen3_5MtpExecutionPipeline(RecursiveMtpExecutionPipeline):
    stage_class = Qwen3_5MtpDraftStage

    def _embedding_width(self) -> int:
        return self.runner.model.cfg.hidden_size


def create_qwen3_5_mtp_pipeline(context: PipelineBuildContext) -> Qwen3_5MtpExecutionPipeline:
    return Qwen3_5MtpExecutionPipeline(context)
