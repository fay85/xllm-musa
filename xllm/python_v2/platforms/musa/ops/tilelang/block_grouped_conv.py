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

"""Fuse block-local dynamic convolution without expanding coefficients."""

from functools import cache

import tilelang
import tilelang.language as T
import torch

from xllm.python_v2.platforms.musa.ops.tilelang.fused_gated_norm import _PASS_CONFIG


@tilelang.jit(pass_configs={**_PASS_CONFIG, tilelang.PassConfigKey.TL_ENABLE_FMA_CONTRACTION: False})
def _block_grouped_conv_kernel(
    hidden_size: int,
    taps: int,
    group_size: int,
    block_size: int,
    dtype: str,
    hidden_strides: tuple[int, int],
    delta_strides: tuple[int, int, int],
    base_strides: tuple[int, int],
) -> object:
    tokens = T.dynamic("tokens")
    groups = hidden_size // group_size

    @T.prim_func
    def _kernel(
        hidden: T.StridedTensor((tokens, hidden_size), hidden_strides, dtype),
        delta: T.StridedTensor((tokens, taps, groups), delta_strides, dtype),
        base: T.StridedTensor((taps, hidden_size), base_strides, dtype),
        output: T.Tensor((tokens, hidden_size), dtype),
    ) -> None:
        with T.Kernel(T.ceildiv(hidden_size, 1024), tokens, threads=256) as (block, token):
            coefficient = T.alloc_fragment((1024,), "float32")
            product = T.alloc_fragment((1024,), "float32")
            result = T.alloc_fragment((1024,), "float32")
            # Preserve the separate coefficient, product and sum rounding.
            for offset in T.Parallel(1024):
                column = T.meta_var(block * 1024 + offset)
                if column < hidden_size:
                    coefficient[offset] = T.cast(
                        T.cast(
                            T.call_extern(
                                "float32",
                                "__fadd_rn",
                                T.cast(base[0, column], "float32"),
                                T.cast(delta[token, 0, column // group_size], "float32"),
                            ),
                            dtype,
                        ),
                        "float32",
                    )
                    result[offset] = T.cast(
                        T.cast(
                            T.call_extern(
                                "float32",
                                "__fmul_rn",
                                coefficient[offset],
                                T.cast(hidden[token, column], "float32"),
                            ),
                            dtype,
                        ),
                        "float32",
                    )
                    for tap in T.unroll(1, taps):
                        if token % block_size >= tap:
                            coefficient[offset] = T.cast(
                                T.cast(
                                    T.call_extern(
                                        "float32",
                                        "__fadd_rn",
                                        T.cast(base[tap, column], "float32"),
                                        T.cast(delta[token, tap, column // group_size], "float32"),
                                    ),
                                    dtype,
                                ),
                                "float32",
                            )
                            product[offset] = T.cast(
                                T.cast(
                                    T.call_extern(
                                        "float32",
                                        "__fmul_rn",
                                        coefficient[offset],
                                        T.cast(hidden[token - tap, column], "float32"),
                                    ),
                                    dtype,
                                ),
                                "float32",
                            )
                            result[offset] = T.cast(
                                T.cast(
                                    T.call_extern(
                                        "float32",
                                        "__fadd_rn",
                                        result[offset],
                                        product[offset],
                                    ),
                                    dtype,
                                ),
                                "float32",
                            )
                    output[token, column] = result[offset]

    return _kernel


def precompile_block_conv(
    base: torch.Tensor, group_size: int, block_size: int, *, refine_rsqrt: bool | None = None
) -> None:
    _, taps, channels = base.shape
    groups = channels // group_size
    # BlockGroupedConv.prepare selects one side of [tokens, 2, taps, groups].
    strides = ((channels, 1), (2 * taps * groups, groups, 1), tuple(base.stride()[1:]))
    _block_grouped_conv_kernel(channels, taps, group_size, block_size, str(base.dtype).removeprefix("torch."), *strides)
    if base.dtype == torch.bfloat16 and group_size % 8 == 0 and channels <= 8192:
        if refine_rsqrt is None:
            refine_rsqrt = _is_rsqrt_refinement_required(base.device)
        _block_grouped_conv_norm_kernel(channels, taps, group_size, block_size, *strides, refine_rsqrt)


def block_grouped_conv(
    hidden: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    *,
    group_size: int,
    block_size: int,
) -> torch.Tensor:
    _validate_convolution(hidden, delta, base, group_size, block_size)
    channels, taps = hidden.shape[1], base.shape[0]
    output = hidden.new_empty(hidden.shape)
    _block_grouped_conv_kernel(
        channels,
        taps,
        group_size,
        block_size,
        str(hidden.dtype).removeprefix("torch."),
        tuple(hidden.stride()),
        tuple(delta.stride()),
        tuple(base.stride()),
    )(hidden, delta, base, output)
    return output


def _validate_convolution(
    hidden: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
    block_size: int,
) -> None:
    if hidden.ndim != 2 or base.ndim != 2:
        raise ValueError("Block convolution requires token/channel rows and tap/channel weights")
    tokens, channels = hidden.shape
    taps = base.shape[0]
    if channels <= 0 or group_size <= 0 or channels % group_size or not 0 < taps <= block_size:
        raise ValueError("Block convolution geometry is invalid")
    if tokens % block_size or base.shape[1] != channels or delta.shape != (tokens, taps, channels // group_size):
        raise ValueError("Block convolution inputs must contain aligned blocks and coefficients")
    if hidden.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("Block convolution requires floating-point inputs")
    if any(tensor.dtype != hidden.dtype or tensor.device != hidden.device for tensor in (delta, base)):
        raise ValueError("Block convolution inputs must share dtype and device")


@tilelang.jit(pass_configs={**_PASS_CONFIG, tilelang.PassConfigKey.TL_ENABLE_FMA_CONTRACTION: False})
def _block_grouped_conv_norm_kernel(
    hidden_size: int,
    taps: int,
    group_size: int,
    block_size: int,
    hidden_strides: tuple[int, int],
    delta_strides: tuple[int, int, int],
    base_strides: tuple[int, int],
    enable_rsqrt_refinement: bool,
) -> object:
    dtype = "bfloat16"
    tokens = T.dynamic("tokens")
    groups = hidden_size // group_size
    threads = ((hidden_size // 8 + 31) // 32) * 32
    warps = threads // 32

    @T.prim_func
    def _kernel(
        hidden: T.StridedTensor((tokens, hidden_size), hidden_strides, dtype),
        delta: T.StridedTensor((tokens, taps, groups), delta_strides, dtype),
        base: T.StridedTensor((taps, hidden_size), base_strides, dtype),
        residual: T.Tensor((tokens, hidden_size), dtype),
        weight: T.Tensor((hidden_size,), dtype),
        output: T.Tensor((tokens, hidden_size), dtype),
        eps: T.float32,
    ) -> None:
        with T.Kernel(tokens, threads=threads) as (token,):
            thread = T.get_thread_binding()
            coefficient = T.alloc_local((8,), "float32")
            product = T.alloc_local((8,), "float32")
            result = T.alloc_local((8,), "float32")
            sum_sq = T.alloc_local((1,), "float32")
            warp_sums = T.alloc_shared((warps,), "float32")
            values = T.alloc_local((taps, 8), dtype)
            bases = T.alloc_local((taps, 8), dtype)
            deltas = T.alloc_local((taps,), "float32")
            residual_values = T.alloc_local((8,), dtype)
            residual_output = T.alloc_local((8,), dtype)
            T.copy(residual[token, thread * 8 : thread * 8 + 8], residual_values)
            for tap in T.unroll(taps):
                T.copy(base[tap, thread * 8 : thread * 8 + 8], bases[tap, :])
                deltas[tap] = 0.0
                if thread * 8 < hidden_size:
                    deltas[tap] = T.cast(delta[token, tap, thread * 8 // group_size], "float32")
                if token % block_size >= tap:
                    T.copy(hidden[token - tap, thread * 8 : thread * 8 + 8], values[tap, :])
            for offset in T.vectorized(8):
                coefficient[offset] = T.cast(T.cast(T.cast(bases[0, offset], "float32") + deltas[0], dtype), "float32")
                result[offset] = T.cast(
                    T.cast(coefficient[offset] * T.cast(values[0, offset], "float32"), dtype), "float32"
                )
            for tap in T.unroll(1, taps):
                if token % block_size >= tap:
                    for offset in T.vectorized(8):
                        coefficient[offset] = T.cast(
                            T.cast(T.cast(bases[tap, offset], "float32") + deltas[tap], dtype), "float32"
                        )
                        product[offset] = T.cast(
                            T.cast(coefficient[offset] * T.cast(values[tap, offset], "float32"), dtype), "float32"
                        )
                        result[offset] = T.cast(T.cast(result[offset] + product[offset], dtype), "float32")
            for offset in T.vectorized(8):
                result[offset] = result[offset] + T.cast(residual_values[offset], "float32")
                residual_output[offset] = T.cast(result[offset], dtype)
            T.copy(residual_output, residual[token, thread * 8 : thread * 8 + 8])
            sum_sq[0] = 0.0
            for offset in T.unroll(8):
                sum_sq[0] = T.call_extern(
                    "float32",
                    "__fadd_rn",
                    sum_sq[0],
                    T.call_extern("float32", "__fmul_rn", result[offset], result[offset]),
                )
            # Match the native vec8 RMSNorm's summation order and FP32 residual.
            for shift in T.unroll(5):
                sum_sq[0] += T.shfl_down(sum_sq[0], 16 >> shift)
            if thread % 32 == 0:
                warp_sums[thread // 32] = sum_sq[0]
            if enable_rsqrt_refinement:
                T.evaluate(T.call_extern("int32", "__syncthreads_lm"))
            else:
                T.sync_threads()
            sum_sq[0] = 0.0
            if thread < warps:
                sum_sq[0] = warp_sums[thread]
            if thread < 32:
                for shift in T.unroll(5):
                    sum_sq[0] += T.shfl_down(sum_sq[0], 16 >> shift)
                if thread == 0:
                    warp_sums[0] = sum_sq[0]
            if enable_rsqrt_refinement:
                T.evaluate(T.call_extern("int32", "__syncthreads_lm"))
            else:
                T.sync_threads()
            variance = T.alloc_local((1,), "float32")
            scale = T.alloc_local((1,), "float32")
            variance[0] = warp_sums[0] * (1.0 / hidden_size) + eps
            if enable_rsqrt_refinement:
                scale[0] = T.call_extern("float32", "__frsqrt_rn", variance[0])
                scale[0] = scale[0] * (1.5 - 0.5 * variance[0] * scale[0] * scale[0])
            else:
                scale[0] = T.rsqrt(variance[0])
            for offset in T.vectorized(8):
                column = T.meta_var(thread * 8 + offset)
                if column < hidden_size:
                    output[token, column] = T.cast(
                        result[offset] * scale[0] * (T.cast(weight[column], "float32") + 0.0), dtype
                    )

    return _kernel


def block_grouped_conv_norm(
    hidden: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    *,
    group_size: int,
    block_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Select fusion before execution; return None for the separate conv/norm path."""
    if hidden.device.type != "musa" or hidden.dtype != torch.bfloat16 or hidden.ndim != 2 or hidden.shape[0] == 0:
        return None
    _validate_convolution(hidden, delta, base, group_size, block_size)
    if (
        any(t.data_ptr() % 16 for t in (hidden, base, residual, weight))
        or hidden.stride(-1) != 1
        or hidden.stride(0) % 8
        or (base.stride(-1) == 1 and base.stride(0) % 8)
    ):
        return None
    channels = hidden.shape[1]
    if (
        group_size % 8
        or channels % 8
        or not 0 < channels <= 8192
        or residual.shape != hidden.shape
        or weight.shape != (channels,)
    ):
        return None
    if any(t.dtype != hidden.dtype or t.device != hidden.device or not t.is_contiguous() for t in (residual, weight)):
        return None
    if (
        torch._C._overlaps(residual, hidden)
        or torch._C._overlaps(residual, delta)
        or torch._C._overlaps(residual, base)
        or torch._C._overlaps(residual, weight)
    ):
        return None
    output = hidden.new_empty(hidden.shape)
    _block_grouped_conv_norm_kernel(
        channels,
        base.shape[0],
        group_size,
        block_size,
        tuple(hidden.stride()),
        tuple(delta.stride()),
        tuple(base.stride()),
        _is_rsqrt_refinement_required(hidden.device),
    )(hidden, delta, base, residual, weight, output, eps)
    return output, residual


@cache
def _is_rsqrt_refinement_required(device: torch.device) -> bool:
    return torch.musa.get_device_capability(device) == (3, 1)
