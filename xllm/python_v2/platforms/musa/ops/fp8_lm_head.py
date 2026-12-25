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

"""MUSA 128x128 block-FP8 draft LM head."""

from __future__ import annotations

import torch
import torch.nn as nn

from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import fp8_linear, is_mp31_device

_BLOCK_SIZE = 128
_FP8_E4M3_MAX = 448.0


def supports_fp8_draft_lm_head(weight: torch.Tensor) -> bool:
    """Return True iff `weight` can run on the MUSA 128x128 block-FP8 draft LM head."""
    return (
        weight.device.type == "musa"
        and is_mp31_device(weight.device)
        and weight.dtype == torch.bfloat16
        and weight.ndim == 2
        and weight.shape[0] > 0
        and weight.shape[1] > 0
        and weight.shape[0] % _BLOCK_SIZE == 0
        and weight.shape[1] % _BLOCK_SIZE == 0
    )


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
        # Wide draft vocab shards (N >= 65536) fall back to MATE muDNN when Skinny GEMM misses.
        logits = fp8_linear(
            hidden.contiguous(),
            self.weight_fp8,
            self.weight_scale,
            allow_block_gemm_nt=self.weight_fp8.shape[0] < 65536,
        )
        token_ids = distributed.tp_argmax(logits, self.tp_size)
        if self.global_ids is not None:
            return self.global_ids.index_select(0, token_ids)
        return token_ids
