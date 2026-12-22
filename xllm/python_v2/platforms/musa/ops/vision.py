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
import torch.nn.functional as F

from xllm.python_v2.platforms.musa.ops.attention.fa3_kernels import (
    packed_prefill_attention as _musa_packed_prefill_attention,
)


def packed_prefill_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_query_len: int,
    scale: float,
    causal: bool,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(
            "packed_prefill_attention requires 3D q/k/v tensors [S, H, D], "
            f"got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if (
        k.shape[0] != q.shape[0]
        or v.shape[0] != q.shape[0]
        or k.shape[1] != v.shape[1]
        or k.shape[1] <= 0
        or q.shape[1] <= 0
        or q.shape[1] % k.shape[1] != 0
        or k.shape[2] != q.shape[2]
        or v.shape[2] != q.shape[2]
        or q.shape[2] <= 0
    ):
        raise ValueError(
            "packed_prefill_attention incompatible q/k/v shapes: "
            f"q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if k.device != q.device or v.device != q.device:
        raise ValueError(f"packed_prefill_attention device mismatch: q={q.device}, k={k.device}, v={v.device}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"packed_prefill_attention dtype mismatch: q={q.dtype}, k={k.dtype}, v={v.dtype}")
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            "packed_prefill_attention requires 1D int32/int64 cu_seqlens with at least 2 entries, "
            f"got shape={tuple(cu_seqlens.shape)}, dtype={cu_seqlens.dtype}"
        )
    if q.device.type == "musa":
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"MUSA packed_prefill_attention requires float16 or bfloat16, got {q.dtype}")
        if cu_seqlens.dtype != torch.int32:
            raise ValueError(f"MUSA packed_prefill_attention requires int32 cu_seqlens, got {cu_seqlens.dtype}")
        if cu_seqlens.device != q.device:
            raise ValueError(
                f"MUSA packed_prefill_attention requires cu_seqlens on {q.device}, got {cu_seqlens.device}"
            )
        if q.shape[0] == 0:
            return q.new_empty(q.shape)
        return _musa_packed_prefill_attention(
            q,
            k,
            v,
            cu_seqlens,
            max_query_len,
            scale,
            causal,
            window_size=window_size,
        )
    if q.device.type != "cpu":
        raise ValueError(f"Unsupported device for packed_prefill_attention: {q.device}")
    if window_size != (-1, -1):
        raise ValueError("CPU packed_prefill_attention does not support sliding windows")
    offsets = [int(value) for value in cu_seqlens.tolist()]
    if offsets[0] != 0 or offsets[-1] != q.shape[0]:
        raise ValueError(
            f"packed_prefill_attention cu_seqlens must start at 0 and end at {q.shape[0]}, "
            f"got [{offsets[0]}..{offsets[-1]}]"
        )
    outputs: list[torch.Tensor] = []
    for start, end in zip(offsets[:-1], offsets[1:]):
        if end < start:
            raise ValueError(f"packed_prefill_attention cu_seqlens must be monotonic non-decreasing, got {offsets}")
        if start == end:
            continue
        q_seg = q[start:end].transpose(0, 1).unsqueeze(0)
        k_seg = k[start:end].transpose(0, 1).unsqueeze(0)
        v_seg = v[start:end].transpose(0, 1).unsqueeze(0)
        attn = F.scaled_dot_product_attention(
            q_seg,
            k_seg,
            v_seg,
            scale=scale,
            is_causal=causal,
            enable_gqa=q_seg.shape[1] != k_seg.shape[1],
        )
        outputs.append(attn.squeeze(0).transpose(0, 1).contiguous())
    if not outputs:
        return q.new_empty(q.shape)
    return torch.cat(outputs, dim=0)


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
