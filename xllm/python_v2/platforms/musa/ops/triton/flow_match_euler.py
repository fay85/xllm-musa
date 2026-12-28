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

"""Fused Triton FlowMatch Euler and CFG+Euler update kernels on MUSA."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from xllm.python_v2.platforms.musa.ops.triton import ensure_triton_cache_dir

__all__ = [
    "fused_cfg_euler_step",
    "fused_euler_step",
]


def _check_tensor(
    name: str,
    tensor: torch.Tensor,
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    if tensor.shape != shape or tensor.dtype != dtype or tensor.device != device or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous with shape {shape}, dtype {dtype} on {device}")


@triton.jit(do_not_specialize=["numel"])
def _euler_step_kernel(
    sample_ptr: tl.tensor,
    noise_ptr: tl.tensor,
    dt_ptr: tl.tensor,
    out_ptr: tl.tensor,
    numel: tl.tensor,
    BLOCK: tl.constexpr,
) -> None:
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    # Match PyTorch 0-D FP32 dt * BF16 noise promotion (BF16 product) -> FP32 add.
    dt = tl.load(dt_ptr).to(tl.bfloat16).to(tl.float32)
    s = tl.load(sample_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    n = tl.load(noise_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    prod = (dt * n).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + offs, (s + prod).to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["numel"])
def _cfg_euler_step_kernel(
    sample_ptr: tl.tensor,
    pos_ptr: tl.tensor,
    neg_ptr: tl.tensor,
    dt_ptr: tl.tensor,
    out_ptr: tl.tensor,
    numel: tl.tensor,
    cfg_scale: tl.tensor,
    BLOCK: tl.constexpr,
) -> None:
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    dt = tl.load(dt_ptr).to(tl.bfloat16).to(tl.float32)
    cs = tl.full((), cfg_scale, tl.float32).to(tl.bfloat16).to(tl.float32)
    s = tl.load(sample_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    p = tl.load(pos_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    n = tl.load(neg_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # Match MUSA combine_cfg_noise BF16 op order and base 0-D FP32 dt * BF16 comb product.
    diff = (p - n).to(tl.bfloat16).to(tl.float32)
    scaled = (cs * diff).to(tl.bfloat16).to(tl.float32)
    comb = (n + scaled).to(tl.bfloat16).to(tl.float32)
    prod = (dt * comb).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + offs, (s + prod).to(tl.bfloat16), mask=mask)


def fused_euler_step(sample: torch.Tensor, noise: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    """Compute (sample.float() + dt * noise).to(bfloat16) in one MUSA Triton kernel."""
    if sample.device.type != "musa" or sample.ndim == 0 or sample.numel() <= 0:
        raise ValueError("fused_euler_step requires a nonempty >=1D MUSA BF16 sample tensor")
    shape = tuple(sample.shape)
    _check_tensor("sample", sample, shape, sample.device)
    _check_tensor("noise", noise, shape, sample.device)
    if (
        dt.device != sample.device
        or dt.dtype != torch.float32
        or dt.ndim != 0
        or dt.numel() != 1
        or not dt.is_contiguous()
    ):
        raise ValueError(f"dt must be a 0-D FP32 scalar tensor on {sample.device}")
    out = torch.empty_like(sample)
    numel = sample.numel()
    block = 1024
    ensure_triton_cache_dir()
    with torch.musa.device(sample.device):
        _euler_step_kernel[(triton.cdiv(numel, block),)](
            sample, noise, dt, out, numel, block, num_warps=4, enable_fp_fusion=False
        )
    return out


def fused_cfg_euler_step(
    sample: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    dt: torch.Tensor,
    cfg_scale: float,
) -> torch.Tensor:
    """Fuse combine_cfg_noise(positive, negative, cfg_scale) and the FlowMatch Euler step."""
    if sample.device.type != "musa" or sample.ndim == 0 or sample.numel() <= 0:
        raise ValueError("fused_cfg_euler_step requires a nonempty >=1D MUSA BF16 sample tensor")
    if isinstance(cfg_scale, bool) or not math.isfinite(cfg_scale) or cfg_scale <= 1.0:
        raise ValueError(f"CFG scale must be finite and > 1.0, got {cfg_scale}")
    shape = tuple(sample.shape)
    _check_tensor("sample", sample, shape, sample.device)
    _check_tensor("positive", positive, shape, sample.device)
    _check_tensor("negative", negative, shape, sample.device)
    if (
        dt.device != sample.device
        or dt.dtype != torch.float32
        or dt.ndim != 0
        or dt.numel() != 1
        or not dt.is_contiguous()
    ):
        raise ValueError(f"dt must be a 0-D FP32 scalar tensor on {sample.device}")
    out = torch.empty_like(sample)
    numel = sample.numel()
    block = 1024
    ensure_triton_cache_dir()
    with torch.musa.device(sample.device):
        _cfg_euler_step_kernel[(triton.cdiv(numel, block),)](
            sample, positive, negative, dt, out, numel, float(cfg_scale), block, num_warps=4, enable_fp_fusion=False
        )
    return out
