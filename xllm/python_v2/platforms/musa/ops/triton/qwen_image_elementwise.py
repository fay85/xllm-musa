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

"""Fused Triton elementwise kernels for 4096-wide Qwen-Image-2.1 DiT blocks on MUSA."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from xllm.python_v2.platforms.musa.ops.triton import ensure_triton_cache_dir

__all__ = [
    "fused_adaln",
    "fused_gated_residual_adaln",
]

_DIT_DIM = 4096


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a_start = a.data_ptr()
    b_start = b.data_ptr()
    return a_start < b_start + b.numel() * b.element_size() and b_start < a_start + a.numel() * a.element_size()


def _check_tensor(
    name: str,
    tensor: torch.Tensor,
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    if tensor.shape != shape or tensor.dtype != dtype or tensor.device != device or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous with shape {shape}, dtype {dtype} on {device}")


def _validate_adaln_inputs(
    hidden: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    target_mask: torch.Tensor | None,
) -> tuple[int, int]:
    if (
        hidden.device.type != "musa"
        or hidden.ndim != 3
        or hidden.shape[0] <= 0
        or hidden.shape[1] <= 0
        or hidden.shape[2] != _DIT_DIM
    ):
        raise ValueError(f"AdaLN requires a nonempty MUSA [B, S, {_DIT_DIM}] tensor, got {tuple(hidden.shape)}")
    if isinstance(eps, bool) or not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"AdaLN eps must be positive and finite, got {eps}")
    batch, seq_len, _ = hidden.shape
    _check_tensor("hidden", hidden, (batch, seq_len, _DIT_DIM), hidden.device)
    if target_mask is not None:
        _check_tensor("target_mask", target_mask, (seq_len,), hidden.device, torch.bool)
        _check_tensor("scale", scale, (2, _DIT_DIM), hidden.device)
    else:
        _check_tensor("scale", scale, (1, _DIT_DIM), hidden.device)
    return batch, seq_len


@triton.jit(do_not_specialize=["seq_len"])
def _adaln_4096_kernel(
    x_ptr: tl.tensor,
    scale_ptr: tl.tensor,
    mask_ptr: tl.tensor,
    out_ptr: tl.tensor,
    seq_len: tl.tensor,
    eps: tl.constexpr,
    HAS_MASK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, 4096)
    base = row * 4096 + offs
    x = tl.load(x_ptr + base).to(tl.float32)
    mean = tl.sum(x, axis=0) * (1.0 / 4096.0)
    xc = x - mean
    var = tl.sum(xc * xc, axis=0) * (1.0 / 4096.0)
    inv_std = 1.0 / tl.sqrt(var + eps)
    if HAS_MASK:
        is_target = tl.load(mask_ptr + (row % seq_len))
        mod_off = tl.where(is_target, 0, 4096)
        sc = tl.load(scale_ptr + mod_off + offs).to(tl.float32)
    else:
        sc = tl.load(scale_ptr + offs).to(tl.float32)
    normed = (xc * inv_std).to(tl.bfloat16).to(tl.float32)
    factor = (1.0 + sc).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + base, (normed * factor).to(tl.bfloat16))


@triton.jit(do_not_specialize=["seq_len"])
def _gated_residual_adaln_4096_kernel(
    hidden_ptr: tl.tensor,
    proj_ptr: tl.tensor,
    gate_ptr: tl.tensor,
    scale_ptr: tl.tensor,
    mask_ptr: tl.tensor,
    hidden_out_ptr: tl.tensor,
    norm_out_ptr: tl.tensor,
    seq_len: tl.tensor,
    eps: tl.constexpr,
    HAS_MASK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, 4096)
    base = row * 4096 + offs
    h = tl.load(hidden_ptr + base).to(tl.float32)
    p = tl.load(proj_ptr + base).to(tl.float32)
    if HAS_MASK:
        is_target = tl.load(mask_ptr + (row % seq_len))
        mod_off = tl.where(is_target, 0, 4096)
        g = tl.load(gate_ptr + mod_off + offs).to(tl.float32)
        sc = tl.load(scale_ptr + mod_off + offs).to(tl.float32)
    else:
        g = tl.load(gate_ptr + offs).to(tl.float32)
        sc = tl.load(scale_ptr + offs).to(tl.float32)
    # Match eager BF16 residual quantization before LayerNorm and write out-of-place
    # to avoid mp_31 L2/SLC read-modify-write stalls.
    scaled = (g * p).to(tl.bfloat16).to(tl.float32)
    h_new = (h + scaled).to(tl.bfloat16)
    tl.store(hidden_out_ptr + base, h_new)
    x = h_new.to(tl.float32)
    mean = tl.sum(x, axis=0) * (1.0 / 4096.0)
    xc = x - mean
    var = tl.sum(xc * xc, axis=0) * (1.0 / 4096.0)
    inv_std = 1.0 / tl.sqrt(var + eps)
    normed = (xc * inv_std).to(tl.bfloat16).to(tl.float32)
    factor = (1.0 + sc).to(tl.bfloat16).to(tl.float32)
    tl.store(norm_out_ptr + base, (normed * factor).to(tl.bfloat16))


def fused_adaln(
    hidden: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    *,
    target_mask: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute F.layer_norm(hidden, (4096,), eps=eps) * (1.0 + scale) in one MUSA Triton kernel."""
    batch, seq_len = _validate_adaln_inputs(hidden, scale, eps, target_mask)
    if out is None:
        out = torch.empty_like(hidden)
    else:
        _check_tensor("out", out, (batch, seq_len, _DIT_DIM), hidden.device)
        inputs = (hidden, scale) if target_mask is None else (hidden, scale, target_mask)
        if any(_tensors_overlap(out, inp) for inp in inputs):
            raise ValueError("fused_adaln output buffer must not overlap inputs")
    mask_arg = target_mask if target_mask is not None else scale
    ensure_triton_cache_dir()
    with torch.musa.device(hidden.device):
        _adaln_4096_kernel[(batch * seq_len,)](
            hidden,
            scale,
            mask_arg,
            out,
            seq_len,
            eps,
            target_mask is not None,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return out


def fused_gated_residual_adaln(
    hidden: torch.Tensor,
    proj: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    *,
    target_mask: torch.Tensor | None = None,
    hidden_out: torch.Tensor | None = None,
    norm_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse hidden_out = hidden + gate * proj with the next adaptive LayerNorm."""
    batch, seq_len = _validate_adaln_inputs(hidden, scale, eps, target_mask)
    shape = (batch, seq_len, _DIT_DIM)
    _check_tensor("proj", proj, shape, hidden.device)
    _check_tensor("gate", gate, (2 if target_mask is not None else 1, _DIT_DIM), hidden.device)
    inputs = (hidden, proj, gate, scale) if target_mask is None else (hidden, proj, gate, scale, target_mask)
    if hidden_out is None:
        hidden_out = torch.empty_like(hidden)
    else:
        _check_tensor("hidden_out", hidden_out, shape, hidden.device)
        if any(_tensors_overlap(hidden_out, inp) for inp in inputs):
            raise ValueError("fused_gated_residual_adaln hidden_out must not overlap inputs")
    if norm_out is None:
        norm_out = torch.empty_like(hidden)
    else:
        _check_tensor("norm_out", norm_out, shape, hidden.device)
        if any(_tensors_overlap(norm_out, inp) for inp in (*inputs, hidden_out)):
            raise ValueError("fused_gated_residual_adaln norm_out must not overlap inputs or hidden_out")
    mask_arg = target_mask if target_mask is not None else scale
    ensure_triton_cache_dir()
    with torch.musa.device(hidden.device):
        _gated_residual_adaln_4096_kernel[(batch * seq_len,)](
            hidden,
            proj,
            gate,
            scale,
            mask_arg,
            hidden_out,
            norm_out,
            seq_len,
            eps,
            target_mask is not None,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return hidden_out, norm_out
