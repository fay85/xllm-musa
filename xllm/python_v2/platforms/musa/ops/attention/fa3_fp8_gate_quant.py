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

"""AOT MUSA FP8 FMHA wrapper with fused sigmoid gate and group-128 FP8 quant."""

from __future__ import annotations

import torch


def can_use_fa3_fp8_gate_quant(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    causal: bool = True,
) -> bool:
    return causal and head_dim == 256 and num_kv_heads > 0 and num_heads == 6 * num_kv_heads


def fa3_fp8_contig_gqa6_gate_quant(
    q: torch.Tensor,
    k_contig: torch.Tensor,
    v_contig: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    max_seqlen_q: int,
    scale: float,
    gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run AOT FP8 contiguous-KV FMHA with fused `o * sigmoid(gate)` + group-128 FP8 quant."""
    return torch.ops.xllm_ops.fa3_fp8_contig_gqa6_gate_quant(
        q,
        k_contig,
        v_contig,
        cu_seqlens_q,
        seqused_k,
        int(max_seqlen_q),
        float(scale),
        gate,
    )
