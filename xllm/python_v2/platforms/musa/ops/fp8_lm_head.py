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

"""MUSA 128x128 block-FP8 target and draft LM heads."""

from __future__ import annotations

import torch
import torch.nn as nn

from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import fp8_linear

_BLOCK_SIZE = 128
_FP8_E4M3_MAX = 448.0


@torch.no_grad()
def quantize_weight_block_fp8(
    weight_bf16: torch.Tensor, *, chunk_rows: int = 8192
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a [N, K] BF16 matrix into 128x128 block-FP8 + FP32 scales."""
    if weight_bf16.ndim != 2:
        raise ValueError("FP8 LM head quantization expects a 2D weight matrix")
    rows, cols = weight_bf16.shape
    if rows == 0 or cols == 0 or rows % _BLOCK_SIZE != 0 or cols % _BLOCK_SIZE != 0:
        raise ValueError(f"FP8 LM head shape {tuple(weight_bf16.shape)} must be positive multiples of {_BLOCK_SIZE}")
    chunk_rows = max(_BLOCK_SIZE, (chunk_rows // _BLOCK_SIZE) * _BLOCK_SIZE)
    q_weight = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=weight_bf16.device)
    q_scales = torch.empty((rows // _BLOCK_SIZE, cols // _BLOCK_SIZE), dtype=torch.float32, device=weight_bf16.device)
    k_blocks = cols // _BLOCK_SIZE
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        n_blocks = (r1 - r0) // _BLOCK_SIZE
        block = (
            weight_bf16.narrow(0, r0, r1 - r0).contiguous().view(n_blocks, _BLOCK_SIZE, k_blocks, _BLOCK_SIZE).float()
        )
        amax = block.abs().amax(dim=(1, 3)).clamp_min(1e-10)
        scale = amax / _FP8_E4M3_MAX
        quant = (block / scale[:, None, :, None]).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        q_weight.narrow(0, r0, r1 - r0).copy_(quant.view(r1 - r0, cols))
        q_scales.narrow(0, r0 // _BLOCK_SIZE, n_blocks).copy_(scale)
    return q_weight, q_scales


class MusaFP8TargetLMHead(nn.Module):
    """FP8 GEMM LM head with Top-K BF16 rescoring on the active target shard."""

    def __init__(
        self,
        bf16_weight: torch.Tensor,
        *,
        tp_size: int,
        rescore_top_k: int = 8,
    ) -> None:
        super().__init__()
        if bf16_weight.ndim != 2 or bf16_weight.dtype != torch.bfloat16 or not bf16_weight.is_contiguous():
            raise ValueError("MusaFP8TargetLMHead requires a contiguous BF16 [local_vocab, hidden] weight")
        self.tp_size = tp_size
        self.rescore_top_k = rescore_top_k
        # Borrow the model's loaded BF16 lm_head.weight without duplicating it.
        self.register_buffer("bf16_weight", bf16_weight, persistent=False)
        weight_fp8, weight_scale = quantize_weight_block_fp8(bf16_weight)
        self.register_buffer("weight_fp8", weight_fp8)
        self.register_buffer("weight_scale", weight_scale)

    def forward(self, hidden: torch.Tensor, *, skip_gather: bool = False) -> torch.Tensor:
        if hidden.shape[0] == 0:
            cols = self.weight_fp8.shape[0] * (self.tp_size if self.tp_size > 1 and not skip_gather else 1)
            return hidden.new_empty((0, cols))
        hidden = hidden.contiguous()
        logits = fp8_linear(hidden, self.weight_fp8, self.weight_scale)
        if (
            self.rescore_top_k > 0
            and logits.device.type == "musa"
            and hidden.dtype == torch.bfloat16
            and logits.shape[1] >= 32 * self.rescore_top_k
            and hidden.data_ptr() % 16 == 0
            and self.bf16_weight.data_ptr() % 16 == 0
            and hasattr(torch.ops.xllm_ops, "rescore_top_logits")
        ):
            torch.ops.xllm_ops.rescore_top_logits(hidden, self.bf16_weight, logits, self.rescore_top_k)
        if self.tp_size > 1 and not skip_gather:
            logits = distributed.tp_all_gather(logits, dim=-1, world_size=self.tp_size)
        return logits


class MusaFP8DraftLMHead(nn.Module):
    """Sharded FP8 draft LM head for greedy argmax, optionally mapped to global IDs."""

    def __init__(
        self,
        weight_fp8: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        tp_size: int,
        global_ids: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.register_buffer("weight_fp8", weight_fp8, persistent=False)
        self.register_buffer("weight_scale", weight_scale, persistent=False)
        if global_ids is not None:
            self.register_buffer("global_ids", global_ids.contiguous(), persistent=False)
        else:
            self.global_ids = None

    @classmethod
    def from_target_head(
        cls,
        target_head: MusaFP8TargetLMHead,
        *,
        global_ids: torch.Tensor | None = None,
    ) -> MusaFP8DraftLMHead:
        return cls(
            target_head.weight_fp8,
            target_head.weight_scale,
            tp_size=target_head.tp_size,
            global_ids=global_ids,
        )

    @classmethod
    def from_bf16_weight(
        cls,
        bf16_weight: torch.Tensor,
        *,
        tp_size: int,
        global_ids: torch.Tensor | None = None,
    ) -> MusaFP8DraftLMHead:
        weight_fp8, weight_scale = quantize_weight_block_fp8(bf16_weight)
        return cls(weight_fp8, weight_scale, tp_size=tp_size, global_ids=global_ids)

    def greedy_tokens(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.shape[0] == 0:
            return hidden.new_empty((0,), dtype=torch.int64)
        logits = fp8_linear(hidden.contiguous(), self.weight_fp8, self.weight_scale)
        token_ids = distributed.tp_argmax(logits, self.tp_size)
        if self.global_ids is not None:
            return self.global_ids.index_select(0, token_ids)
        return token_ids
