# Copyright 2026 The xLLM Authors. All Rights Reserved.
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

"""DeepSeek-V3.2 MTP model graph.

The speculative worker and MTP scheduling remain in C++.  This module only
describes the MTP model computation.  In particular, ``input_embedding`` is
the hidden state produced by the target model and supplied by the caller for
the next MTP step.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from xllm.python import kernels
from xllm.python.layers import ColumnParallelLinear, RMSNorm
from xllm.python.model_loader import StateDictLike
from xllm.python.models.deepseek_v32 import (
    DeepseekV3Config,
    DeepseekV3DecoderLayer,
    DeepseekV3ForCausalLM,
    DeepseekYarnRotaryEmbedding,
)
from xllm.python.models.weight_utils import load_mtp_weights


class DeepseekV32MtpModel(nn.Module):
    """MTP body matching ``MtpModelImplBase`` and ``DeepseekV32MtpModel``."""

    def __init__(self, cfg: DeepseekV3Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        tp = cfg.tp_size
        assert cfg.hidden_size % tp == 0

        self.cfg = cfg
        self.embed_tokens: nn.Module | None = None
        self.eh_proj = ColumnParallelLinear(
            2 * cfg.hidden_size,
            cfg.hidden_size // tp,
            tp,
            gather_output=True,
            dtype=dtype,
            device=device,
        )
        self.rot: ColumnParallelLinear | None = None
        self.enorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype, device)
        self.hnorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype, device)
        self.layers = nn.ModuleList([DeepseekV3DecoderLayer(cfg, i, dtype, device) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype, device)
        self.rotary = DeepseekYarnRotaryEmbedding(
            cfg.qk_rope_head_dim,
            cfg.original_max_position_embeddings,
            cfg.rope_scaling_factor,
            cfg.rope_theta,
            cfg.rope_beta_fast,
            cfg.rope_beta_slow,
            cfg.rope_mscale,
            cfg.rope_mscale_all_dim,
            dtype=dtype,
            device=device,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.embed_tokens is not None
        token_hidden = self.embed_tokens(input_ids)
        if input_embedding is None:
            input_embedding = token_hidden

        rotated_embedding = self.rot(input_embedding) if self.rot is not None else input_embedding
        eh_input = kernels.fused_eh_norm(
            token_hidden,
            rotated_embedding,
            self.enorm.weight,
            self.hnorm.weight,
            self.enorm.eps,
        )
        h = self.eh_proj(eh_input)

        positions = positions.to(torch.int64).contiguous()
        half_rope_cos, half_rope_sin, rope_cos, rope_sin = self.rotary(positions)
        residual: torch.Tensor | None = None
        for layer in self.layers:
            h, residual = layer(
                h,
                residual,
                half_rope_cos,
                half_rope_sin,
                rope_cos,
                rope_sin,
            )
        h, _ = self.norm(h, residual)
        return h


class DeepseekV32MtpForCausalLM(DeepseekV3ForCausalLM):
    """DeepSeek-V3.2 MTP calculator; scheduling stays in the C++ worker."""

    def _build_model(self) -> None:
        self.model = DeepseekV32MtpModel(self.cfg, self.dtype, self.device)

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        self._load_weights(load_mtp_weights(self, state_dicts))
