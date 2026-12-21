# Copyright 2026 The xLLM Authors. All Rights Reserved.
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

"""Bidirectional varlen ViT attention with Ulysses SP, head-padding, and NPU head-dim alignment."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from typing import cast

import torch
import torch.nn.functional as F

from .ulysses import ulysses_attn_out_all_to_all, ulysses_qkv_all_to_all
from .vision_config import (
    _MAX_NPU_FUSED_HEAD_DIM,
    _MIN_NPU_FUSED_HEAD_DIM,
    SequenceParallelLayout,
    VisionAttnBackend,
)


def _resolve_kernel(attr_name: str) -> Callable[..., torch.Tensor] | None:
    pkg = sys.modules.get("xllm.python")
    kernels_mod = pkg.__dict__.get("kernels") if pkg is not None else None
    fn = getattr(kernels_mod, attr_name, None) if kernels_mod is not None else None
    return cast(Callable[..., torch.Tensor], fn) if callable(fn) else None


def _sdpa_varlen_fallback(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens_end: Sequence[int], scale: float
) -> torch.Tensor:
    if q.shape[0] == 0:
        return torch.empty_like(q)
    outputs: list[torch.Tensor] = []
    start = 0
    for end in cu_seqlens_end:
        qt, kt, vt = (t[start:end].transpose(0, 1).unsqueeze(0).contiguous() for t in (q, k, v))
        outputs.append(
            F.scaled_dot_product_attention(qt, kt, vt, dropout_p=0.0, is_causal=False, scale=scale)
            .squeeze(0)
            .transpose(0, 1)
        )
        start = end
    return torch.cat(outputs, dim=0)


def vision_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_end: list[int],
    scale: float | None = None,
    backend: VisionAttnBackend = "fusion",
    sp_layout: SequenceParallelLayout | None = None,
) -> torch.Tensor:
    """Run bidirectional varlen ViT attention with Ulysses SP, head-padding, and NPU 72->128 head-dim padding."""
    if q.ndim != 3 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("vision_varlen_attention expects matching 3D [tokens, heads, head_dim] tensors")

    seq_len, orig_heads, head_dim = q.shape
    attn_scale = (head_dim**-0.5) if scale is None else scale
    is_npu = q.device.type in ("npu", "privateuseone")
    padded_dim = head_dim
    if is_npu and backend == "fusion":
        if head_dim < _MIN_NPU_FUSED_HEAD_DIM:
            padded_dim = _MIN_NPU_FUSED_HEAD_DIM
        elif _MIN_NPU_FUSED_HEAD_DIM < head_dim < _MAX_NPU_FUSED_HEAD_DIM:
            padded_dim = _MAX_NPU_FUSED_HEAD_DIM
    needs_dim_pad = padded_dim != head_dim

    if sp_layout is not None:
        q_a, k_a, v_a = ulysses_qkv_all_to_all(
            q, k, v, sp_layout, pad_head_dim_to=padded_dim if needs_dim_pad else None
        )
    else:
        if seq_len == 0:
            return q.new_empty((0, orig_heads * head_dim))
        if needs_dim_pad:
            q_a, k_a, v_a = F.pad(torch.stack((q, k, v), dim=0), (0, padded_dim - head_dim)).unbind(0)
        else:
            q_a, k_a, v_a = q, k, v

    attn_tokens, attn_heads, _ = q_a.shape
    if attn_tokens == 0 or attn_heads == 0:
        attn_out = q_a.new_zeros((attn_tokens, attn_heads, padded_dim))
    else:
        kernel_name = "vision_fusion_attention" if backend == "fusion" else "packed_infer_attention"
        kernel_fn = _resolve_kernel(kernel_name)
        is_npu_mod = kernel_fn is not None and getattr(kernel_fn, "__module__", "").startswith(
            "xllm.python.kernels_npu"
        )
        if kernel_fn is None or (q_a.device.type not in ("npu", "privateuseone", "cuda") and is_npu_mod):
            if is_npu:
                raise RuntimeError(f"xllm.python.kernels.{kernel_name} is not initialized on NPU device")
            attn_out = _sdpa_varlen_fallback(q_a, k_a, v_a, cu_seqlens_end, attn_scale)
        elif backend == "fusion":
            attn_out = kernel_fn(
                q_a.contiguous(),
                k_a.contiguous(),
                v_a.contiguous(),
                actual_seq_qlen=cu_seqlens_end,
                actual_seq_kvlen=cu_seqlens_end,
                num_heads=attn_heads,
                scale=attn_scale,
                input_layout="TND",
            )
        else:
            attn_out = kernel_fn(
                q_a.contiguous(),
                k_a.contiguous(),
                v_a.contiguous(),
                actual_seq_lengths=cu_seqlens_end,
                num_heads=attn_heads,
                num_key_value_heads=attn_heads,
                scale=attn_scale,
            )

    if sp_layout is not None:
        return ulysses_attn_out_all_to_all(
            attn_out, sp_layout, total_heads=orig_heads, unpad_head_dim=head_dim if needs_dim_pad else None
        )
    return (
        (attn_out[..., :head_dim] if needs_dim_pad else attn_out).reshape(seq_len, orig_heads * head_dim).contiguous()
    )
