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

"""Qwen3.5 MTP draft resources; C++ owns proposal scheduling and verification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.model_executor.model_output import ModelOutput as V2ModelOutput
from xllm.python_v2.platforms.musa.execution_metadatas.pcp_metadata import PcpMetadata
from xllm.python_v2.platforms.musa.models.base import PyModelBase, lookup_state_tensor
from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM, Qwen3_5Model
from xllm.python_v2.platforms.musa.ops.fp8_lm_head import MusaFP8DraftLMHead
from xllm.python_v2.platforms.musa.ops.normalization import GemmaRMSNorm
from xllm.python_v2.utils.utils import merge_text_config

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict


class _MtpStateDict:
    def __init__(self, states: Sequence[Mapping[str, torch.Tensor] | StateDict]) -> None:
        self._states = states
        self._mtp_root = next(
            (root for root in ("mtp.", "model.mtp.") if lookup_state_tensor(states, root + "fc.weight") is not None),
            None,
        )
        self._embedding = next(
            (
                lookup_state_tensor(states, root + "embed_tokens.weight")
                for root in ("model.language_model.", "language_model.model.", "model.", "")
                if lookup_state_tensor(states, root + "embed_tokens.weight") is not None
            ),
            None,
        )
        if self._mtp_root is None or self._embedding is None:
            raise KeyError("MTP checkpoint requires mtp.fc.weight and shared token embeddings")

    def has(self, name: str) -> bool:
        return self.get_tensor(name) is not None

    def get_tensor(self, name: str) -> torch.Tensor | None:
        if name == "embed_tokens.weight":
            return self._embedding
        return lookup_state_tensor(self._states, self._mtp_root + name)


class Qwen3_5MtpModel(Qwen3_5Model):
    def __init__(self, cfg: Qwen3_5Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__(cfg, dtype, device)
        self.pre_fc_norm_embedding = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.pre_fc_norm_hidden = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.fc = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False, dtype=dtype, device=device)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | V2ModelOutput:
        pcp_meta = get_execution_context(PcpMetadata) if self.cfg.cp_size > 1 else None
        if pcp_meta is not None:
            local_ids = pcp_meta.shard_rows(input_ids, dim=0)
            embedding = self.embed_tokens(local_ids)
            if pcp_meta.sharded_input_embedding is not None:
                if input_embedding is not None:
                    raise ValueError("Qwen3.5 MTP received both full and sharded input embeddings")
                carried_hidden = pcp_meta.sharded_input_embedding.tensor
            elif input_embedding is None:
                carried_hidden = embedding
            else:
                carried_hidden = pcp_meta.shard_rows(input_embedding, dim=0)
            if carried_hidden.shape != embedding.shape:
                raise ValueError("Qwen3.5 MTP carried hidden must match token embeddings")
            hidden = self.fc(
                torch.cat(
                    (self.pre_fc_norm_embedding(embedding), self.pre_fc_norm_hidden(carried_hidden)),
                    dim=-1,
                )
            )
            return super().forward(input_ids, positions, hidden, pre_sharded_input=True)
        embedding = self.embed_tokens(input_ids)
        carried_hidden = embedding if input_embedding is None else input_embedding
        if carried_hidden.shape != embedding.shape:
            raise ValueError("Qwen3.5 MTP carried hidden must match token embeddings")
        hidden = self.fc(
            torch.cat((self.pre_fc_norm_embedding(embedding), self.pre_fc_norm_hidden(carried_hidden)), dim=-1)
        )
        return super().forward(input_ids, positions, hidden)

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
    ) -> None:
        state = _MtpStateDict(state_dicts)
        super().load_weights([state])
        for name, parameter in (
            ("fc.weight", self.fc.weight),
            ("pre_fc_norm_embedding.weight", self.pre_fc_norm_embedding.weight),
            ("pre_fc_norm_hidden.weight", self.pre_fc_norm_hidden.weight),
        ):
            value = state.get_tensor(name)
            if value is None:
                raise KeyError(f"MTP checkpoint tensor not found: {name}")
            if value.shape != parameter.shape:
                raise ValueError(f"MTP checkpoint tensor {name} has invalid shape")
            parameter.copy_(value)


class Qwen3_5MtpForCausalLM(Qwen3_5ForCausalLM):
    model_class = Qwen3_5MtpModel

    def share_lm_head(self, source: PyModelBase) -> None:
        source_head = source.get_lm_head()
        if source_head is not None and (self.lm_head is None or self.lm_head.weight.shape == source_head.weight.shape):
            self.lm_head = source_head
        source_fp8 = getattr(source, "_fp8_target_lm_head", None)
        if source_fp8 is not None and source_fp8.tp_size == self.cfg.tp_size:
            self._fp8_target_lm_head = source_fp8
            self._fp8_draft_lm_head = MusaFP8DraftLMHead.from_target_head(source_fp8)

    def draft_greedy_tokens(self, hidden: torch.Tensor) -> torch.Tensor | None:
        draft_head = getattr(self, "_fp8_draft_lm_head", None)
        if draft_head is not None:
            return draft_head.greedy_tokens(hidden)
        return None

    def tp_greedy_tokens(self, hidden: torch.Tensor) -> torch.Tensor:
        tokens = self.draft_greedy_tokens(hidden)
        if tokens is not None:
            return tokens
        return super().tp_greedy_tokens(hidden)

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
    ) -> None:
        super().load_weights(state_dicts)
        if self._fp8_target_lm_head is not None:
            self._fp8_draft_lm_head = MusaFP8DraftLMHead.from_target_head(self._fp8_target_lm_head)

    def precompile_draft_kernels(self) -> None:
        if self.cfg.weight_quant_method == "fp8":
            self._precompile_fp8_gemm()
        head = self.lm_head
        if head is None or head.tp_size == 1:
            return
        from xllm.python_v2.platforms.musa.ops.tilelang.distributed_argmax import (
            pack_candidates_kernel,
            select_candidate_kernel,
        )

        pack_candidates_kernel(str(head.weight.dtype).removeprefix("torch."), head.weight.shape[0])
        select_candidate_kernel(head.tp_size, head.weight.shape[0])

    def __init__(
        self,
        config: Mapping[str, object],
        *,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict] | None = None,
    ) -> None:
        config = merge_text_config(config)
        layers = max(int(config.get("num_nextn_predict_layers", config.get("mtp_num_hidden_layers", 1))), 1)
        config.update(
            n_layers=layers, num_hidden_layers=layers, layer_types=("full_attention",) * layers, layers_to_capture=()
        )
        self._fp8_draft_lm_head: MusaFP8DraftLMHead | None = None
        super().__init__(config, state_dicts=state_dicts)


__all__ = ["Qwen3_5MtpForCausalLM", "Qwen3_5MtpModel"]
