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

"""MUSA vision rotary with FP32 intermediates, matching Qwen3-VL."""

from __future__ import annotations

import torch

from xllm.python_v2.platforms.musa.ops.attention.fa3_kernels import packed_prefill_attention as packed_prefill_attention


def vision_rotary_mul(value: torch.Tensor, cos_full: torch.Tensor, sin_full: torch.Tensor) -> torch.Tensor:
    cos = cos_full.reshape(value.shape[0], 1, value.shape[-1]).float()
    sin = sin_full.reshape_as(cos).float()
    value_fp32 = value.float()
    first, second = value_fp32.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return (value_fp32 * cos + rotated * sin).to(value.dtype)


def vision_qkv_rotary(
    qkv: torch.Tensor, cos_full: torch.Tensor, sin_full: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens, _, heads, dim = qkv.shape
    if (
        qkv.device.type != "musa"
        or not tokens
        or dim % 2
        or not qkv.is_contiguous()
        or cos_full.dtype != sin_full.dtype
    ):
        q, k, v = qkv.unbind(dim=1)
        return vision_rotary_mul(q, cos_full, sin_full), vision_rotary_mul(k, cos_full, sin_full), v.contiguous()

    from xllm.python_v2.platforms.musa.ops.tilelang.vision_qkv_rope import vision_qkv_rotary_kernel

    cos = cos_full.reshape(tokens, dim).contiguous()
    sin = sin_full.reshape(tokens, dim).contiguous()
    output = qkv.new_empty((3, tokens, heads, dim))
    vision_qkv_rotary_kernel(heads, dim, str(qkv.dtype).removeprefix("torch."), str(cos.dtype).removeprefix("torch."))(
        qkv, cos, sin, output
    )
    return output.unbind(dim=0)
