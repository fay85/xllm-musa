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

"""Qwen4's shared one-layer draft and its multi-stream HC state."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
from torch import nn

from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.execution_metadatas.mtp_draft_metadata import mtp_draft_selection
from xllm.python_v2.platforms.musa.models.base import lookup_state_tensor
from xllm.python_v2.platforms.musa.models.qwen4 import Qwen4Config, Qwen4ForCausalLM, Qwen4Model
from xllm.python_v2.platforms.musa.ops.normalization import GemmaRMSNorm
from xllm.python_v2.utils.utils import merge_text_config

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict


def qwen4_mtp_config(config: Mapping[str, object]) -> dict[str, object]:
    config = merge_text_config(config)
    draft = config.get("mtp", {})
    if not isinstance(draft, Mapping):
        raise ValueError("Qwen4 MTP requires a draft config object")
    count = int(draft.get("num_hidden_layers", config.get("mtp_num_hidden_layers", 1)))
    layer_types = tuple(draft.get("layer_types", ("full_attention",)))
    if count != 1 or layer_types != ("full_attention",) or config.get("mtp_use_dedicated_embeddings"):
        raise NotImplementedError("Qwen4 MTP supports one full-attention layer with shared token embeddings")
    config.update(n_layers=1, num_hidden_layers=1, layer_types=layer_types, ple_layer_ids=(), layers_to_capture=())
    if "rope_theta" in draft:
        config["rope_theta"] = draft["rope_theta"]
    return config


class _DraftWeights:
    """Expose draft tensors under the target layer loader's namespace."""

    def __init__(self, states: Sequence[Mapping[str, torch.Tensor] | StateDict]) -> None:
        self._states = states
        self._root = next(
            (
                root
                for root in ("mtp.", "model.mtp.")
                if lookup_state_tensor(states, root + "fc_hidden.weight") is not None
            ),
            None,
        )
        if self._root is None:
            raise KeyError("Qwen4 checkpoint is missing mtp.fc_hidden.weight")

    def _name(self, name: str) -> str:
        local = name.removeprefix("model.language_model.")
        return name if local == "embed_tokens.weight" else self._root + local

    def has(self, name: str) -> bool:
        key = self._name(name)
        return any(key in state if isinstance(state, Mapping) else state.has(key) for state in self._states)

    def get_tensor(self, name: str) -> torch.Tensor | None:
        return lookup_state_tensor(self._states, self._name(name))


class Qwen4MtpModel(Qwen4Model):
    def __init__(self, cfg: Qwen4Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__(cfg, dtype, device)
        self.pre_fc_norm_embedding = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype, device)
        self.pre_fc_norm_hidden = GemmaRMSNorm(cfg.hc_count * cfg.hidden_size, cfg.rms_norm_eps, dtype, device)
        self.fc_embedding = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False, dtype=dtype, device=device)
        self.fc_hidden = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False, dtype=dtype, device=device)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.embed_tokens(input_ids)
        rows, hidden_size = embedding.shape
        width = self.cfg.hc_count * hidden_size
        if input_embedding is None:
            carried = embedding.new_zeros((rows, width))
        elif input_embedding.shape != (rows, width):
            raise ValueError("Qwen4 MTP requires flattened HC streams for every draft token")
        else:
            carried = input_embedding
        residual = self.fc_embedding(self.pre_fc_norm_embedding(embedding))
        streams = self.fc_hidden(self.pre_fc_norm_hidden(carried).reshape(rows, self.cfg.hc_count, hidden_size))
        hidden, streams = self._forward_streams_and_mix(input_ids, positions, streams + residual[:, None, :])
        return hidden, streams.flatten(1)

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        super().load_weights([_DraftWeights(state_dicts)], tp_rank, tp_size)


class Qwen4MtpForCausalLM(Qwen4ForCausalLM):
    model_class = Qwen4MtpModel

    @staticmethod
    def _max_kv_length(inputs: ModelInput, metadata: AttentionMetadataView) -> int:
        selection = mtp_draft_selection(inputs.input_batch)
        steps = selection[1] if selection is not None else 1
        return Qwen4ForCausalLM._max_kv_length(inputs, metadata) + steps - 1

    def precompile_draft_kernels(self) -> None:
        self._precompile_tilelang(1)
        self.warmup_jit_kernels()

    def __init__(
        self,
        config: Mapping[str, object],
        *,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict] | None = None,
    ) -> None:
        super().__init__(qwen4_mtp_config(config), state_dicts=state_dicts)
