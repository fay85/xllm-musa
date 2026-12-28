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

"""Dynamic E4M3 activation quantization and block-scaled MUSA GEMM."""

from functools import lru_cache

import torch

_SQMMA_MAX_AVG_ASSIGNMENTS_PER_EXPERT = 6
_SQMMA_TILE_ROWS = 16


@lru_cache(maxsize=64)
def _is_mp31_device_index(device_index: int) -> bool:
    musa_mod = getattr(torch, "musa", None)
    get_cap = getattr(musa_mod, "get_device_capability", None)
    if not callable(get_cap):
        return False
    return tuple(get_cap(device_index)) == (3, 1)


def is_mp31_device(device: torch.device) -> bool:
    """Return True iff `device` is an MP31 (compute capability 3.1) MUSA GPU."""
    if device.type != "musa":
        return False
    idx = device.index
    if idx is None:
        musa_mod = getattr(torch, "musa", None)
        current_device = getattr(musa_mod, "current_device", None)
        idx = int(current_device()) if callable(current_device) else 0
    return _is_mp31_device_index(idx)


@lru_cache(maxsize=32)
def _quantize_kernel(hidden_size: int, is_swiglu: bool = False, vector_width: int = 4) -> object:
    import tilelang
    import tilelang.language as T

    from xllm.python_v2.platforms.musa.ops.tilelang.fused_gated_norm import _PASS_CONFIG

    tokens = T.dynamic("tokens")
    groups = hidden_size // 128
    lanes_per_group = 128 // vector_width
    groups_per_block = 256 // lanes_per_group
    shuffle_steps = lanes_per_group.bit_length() - 1

    @T.prim_func
    def _kernel(
        x: T.Tensor((tokens, hidden_size * (2 if is_swiglu else 1)), "bfloat16"),
        quantized: T.Tensor((tokens, hidden_size), "float8_e4m3fn"),
        scales: T.Tensor((tokens, groups), "float32"),
    ) -> None:
        with T.Kernel(T.ceildiv(tokens * groups, groups_per_block), threads=256) as (block,):
            thread = T.get_thread_binding()
            group = block * groups_per_block + thread // lanes_per_group
            lane = thread % lanes_per_group
            if group < tokens * groups:
                token = group // groups
                column = (group % groups) * 128 + lane * vector_width
                values = T.alloc_local((vector_width,), "float32")
                maximum = T.alloc_local((1,), "float32")
                maximum[0] = 0.0
                for i in T.vectorized(vector_width):
                    values[i] = T.cast(x[token, column + i], "float32")
                    if is_swiglu:
                        up = T.cast(x[token, hidden_size + column + i], "float32")
                        # Match the native SwiGLU's single BF16 output rounding
                        # before finding each activation group's scale.
                        values[i] = T.cast(T.cast(values[i] / (1.0 + T.exp(-values[i])) * up, "bfloat16"), "float32")
                for i in range(vector_width):
                    maximum[0] = T.max(maximum[0], T.abs(values[i]))
                for shift in T.unroll(shuffle_steps):
                    maximum[0] = T.max(maximum[0], T.shfl_xor(maximum[0], (lanes_per_group // 2) >> shift))
                scale = T.max(maximum[0] / 448.0, 1e-10)
                if lane == 0:
                    scales[token, group % groups] = scale
                for i in T.vectorized(vector_width):
                    quantized[token, column + i] = T.cast(
                        T.min(448.0, T.max(-448.0, values[i] / scale)), "float8_e4m3fn"
                    )

    return tilelang.compile(_kernel, pass_configs=_PASS_CONFIG)


def precompile_quantize_kernel(hidden_size: int, is_swiglu: bool = False, vector_width: int = 4) -> None:
    _quantize_kernel(hidden_size, is_swiglu=is_swiglu, vector_width=vector_width)


def quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize each row's 128-element groups, retaining FP32 (not UE8M0) scales."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[1] % 128:
        raise ValueError("MUSA FP8 activations require a BF16 matrix with K divisible by 128")
    x = x.contiguous()
    if (
        x.shape[0] > 0
        and x.device.type == "musa"
        and x.data_ptr() % 16 == 0
        and getattr(torch.ops.xllm_ops, "per_token_group_quant_fp8", None) is not None
    ):
        return torch.ops.xllm_ops.per_token_group_quant_fp8(x, 128)
    quantized = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty((x.shape[0], x.shape[1] // 128), dtype=torch.float32, device=x.device)
    _quantize_kernel(x.shape[1], vector_width=8 if x.shape[0] >= 128 else 4)(x, quantized, scales)
    return quantized, scales


def quantize_swiglu_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse SwiGLU and per-128 quantization without a BF16 activation buffer."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[1] % 256:
        raise ValueError("MUSA FP8 SwiGLU requires packed BF16 gate/up groups divisible by 128")
    x = x.contiguous()
    if x.device.type == "musa" and x.data_ptr() % 16 == 0:
        return torch.ops.xllm_ops.fused_swiglu_quant_fp8(x, 128)
    hidden = x.shape[1] // 2
    quantized = torch.empty((x.shape[0], hidden), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((x.shape[0], hidden // 128), dtype=torch.float32, device=x.device)
    _quantize_kernel(hidden, True, 8 if x.shape[0] >= 128 else 4)(x, quantized, scales)
    return quantized, scales


def _can_use_fp8_skinny_gemm(
    quantized: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    output: torch.Tensor,
) -> bool:
    rows, k = quantized.shape
    cols = weight.shape[0]
    k_blocks = k // 128
    return (
        quantized.device.type == "musa"
        and weight.device == quantized.device
        and scales.device == quantized.device
        and weight_scales.device == quantized.device
        and output.device == quantized.device
        and quantized.dtype == torch.float8_e4m3fn
        and weight.dtype == torch.float8_e4m3fn
        and scales.dtype == torch.float32
        and weight_scales.dtype == torch.float32
        and output.dtype == torch.bfloat16
        and 1 <= rows <= 8
        and k % 512 == 0
        and k_blocks <= 160
        and cols >= 65536
        and cols % 16 == 0
        and scales.shape == (rows, k_blocks)
        and weight_scales.shape == ((cols + 127) // 128, k_blocks)
        and quantized.is_contiguous()
        and weight.is_contiguous()
        and scales.is_contiguous()
        and weight_scales.is_contiguous()
        and output.is_contiguous()
        and quantized.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and is_mp31_device(quantized.device)
        and getattr(torch.ops.xllm_ops, "fp8_skinny_gemm", None) is not None
    )


def _can_use_fp8_block_gemm_nt(
    quantized: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    output: torch.Tensor,
) -> bool:
    return (
        quantized.device.type == "musa"
        and weight.device == quantized.device
        and scales.device == quantized.device
        and weight_scales.device == quantized.device
        and output.device == quantized.device
        and quantized.ndim == 2
        and weight.ndim == 2
        and scales.ndim == 2
        and weight_scales.ndim == 2
        and output.ndim == 2
        and quantized.dtype == torch.float8_e4m3fn
        and weight.dtype == torch.float8_e4m3fn
        and scales.dtype == torch.float32
        and weight_scales.dtype == torch.float32
        and output.dtype in (torch.bfloat16, torch.float16)
        and quantized.shape[0] > 0
        and quantized.shape[1] > 0
        and quantized.is_contiguous()
        and scales.is_contiguous()
        and weight.is_contiguous()
        and weight_scales.is_contiguous()
        and output.is_contiguous()
        and getattr(torch.ops.xllm_ops, "fp8_block_gemm_nt", None) is not None
    )


def fp8_linear_quantized(
    quantized: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    allow_block_gemm_nt: bool = True,
) -> torch.Tensor:
    """Consume already quantized row groups using Skinny FP8 or MATE GEMM."""
    from mate.deep_gemm import fp8_gemm_nt

    if output is None:
        output = torch.empty((quantized.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=quantized.device)
    if _can_use_fp8_skinny_gemm(quantized, scales, weight, weight_scales, output):
        torch.ops.xllm_ops.fp8_skinny_gemm(quantized, weight, scales, weight_scales, output)
        return output
    if allow_block_gemm_nt and _can_use_fp8_block_gemm_nt(quantized, scales, weight, weight_scales, output):
        torch.ops.xllm_ops.fp8_block_gemm_nt(quantized, scales, weight, weight_scales, output)
        return output
    fp8_gemm_nt((quantized, scales), (weight, weight_scales), output, backend="mudnn")
    return output


def fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    allow_block_gemm_nt: bool = True,
) -> torch.Tensor:
    """Execute FP8 x FP8 GEMM, without materializing a BF16 weight matrix."""
    quantized, scales = quantize_fp8(x.reshape(-1, x.shape[-1]))
    output = fp8_linear_quantized(
        quantized,
        scales,
        weight,
        weight_scales,
        output=output,
        allow_block_gemm_nt=allow_block_gemm_nt,
    )
    return output.view(*x.shape[:-1], weight.shape[0])


@lru_cache(maxsize=32)
def _moe_fp8_sqmma_kernel(num_experts: int, out_features: int, in_features: int) -> object:
    """One CTA per expert and output block, with FP32 accumulation across scale groups."""
    import tilelang.language as T

    assignments = T.dynamic("assignments")
    tile_rows = _SQMMA_TILE_ROWS
    groups = in_features // 128
    # K=256 fits both scale groups in shared memory. Load each weight
    # tile once and reuse it for all chunks assigned to this expert.
    if groups == 2:
        return _moe_fp8_sqmma_k256(num_experts, out_features)

    tile_cols = 64
    blocks = out_features // tile_cols

    @T.prim_func
    def _moe_fp8_sqmma(
        inputs: T.Tensor((assignments, in_features), "float8_e4m3fn"),
        scales: T.Tensor((assignments, groups), "float32"),
        weight: T.Tensor((num_experts, out_features, in_features), "float8_e4m3fn"),
        weight_scales: T.Tensor((num_experts, out_features // 128, groups), "float32"),
        ends: T.Tensor((num_experts,), "int32"),
        output: T.Tensor((assignments, out_features), "bfloat16"),
    ) -> None:
        with T.Kernel(blocks, num_experts, threads=128) as (block, expert):
            start = T.if_then_else(expert > 0, ends[expert - 1], 0)
            end = ends[expert]
            column = block * tile_cols
            activations = T.alloc_shared((tile_rows, 128), "float8_e4m3fn")
            weights = T.alloc_shared((tile_cols, 128), "float8_e4m3fn")
            row_scales = T.alloc_shared((tile_rows,), "float32")
            partial = T.alloc_fragment((tile_rows, tile_cols), "float32")
            total = T.alloc_fragment((tile_rows, tile_cols), "float32")
            for chunk in T.serial(T.ceildiv(end - start, tile_rows)):
                base = start + chunk * tile_rows
                T.clear(total)
                for group in T.Pipelined(groups, num_stages=1):
                    T.copy(weight[expert, column : column + tile_cols, group * 128 : (group + 1) * 128], weights)
                    for row, lane in T.Parallel(tile_rows, 128):
                        activations[row, lane] = T.if_then_else(
                            base + row < end, inputs[base + row, group * 128 + lane], T.cast(0, "float8_e4m3fn")
                        )
                    for row in T.Parallel(tile_rows):
                        row_scales[row] = T.if_then_else(base + row < end, scales[base + row, group], 0.0)
                    T.clear(partial)
                    T.gemm(activations, weights, partial, transpose_B=True)
                    weight_scale = weight_scales[expert, column // 128, group]
                    for row, lane in T.Parallel(tile_rows, tile_cols):
                        total[row, lane] += partial[row, lane] * (row_scales[row] * weight_scale)
                for row, lane in T.Parallel(tile_rows, tile_cols):
                    if base + row < end:
                        output[base + row, column + lane] = T.cast(total[row, lane], "bfloat16")

    return _compile_moe_sqmma(_moe_fp8_sqmma)


def _moe_fp8_sqmma_k256(num_experts: int, out_features: int) -> object:
    import tilelang.language as T

    assignments = T.dynamic("assignments")
    tile_rows = _SQMMA_TILE_ROWS
    blocks = out_features // 128

    @T.prim_func
    def _kernel(
        inputs: T.Tensor((assignments, 256), "float8_e4m3fn"),
        scales: T.Tensor((assignments, 2), "float32"),
        weight: T.Tensor((num_experts, out_features, 256), "float8_e4m3fn"),
        weight_scales: T.Tensor((num_experts, blocks, 2), "float32"),
        ends: T.Tensor((num_experts,), "int32"),
        output: T.Tensor((assignments, out_features), "bfloat16"),
    ) -> None:
        with T.Kernel(blocks, num_experts, threads=256) as (block, expert):
            start = T.if_then_else(expert > 0, ends[expert - 1], 0)
            end = ends[expert]
            if start < end:
                column = block * 128
                left = T.alloc_shared((tile_rows, 128), "float8_e4m3fn")
                right = T.alloc_shared((tile_rows, 128), "float8_e4m3fn")
                w0 = T.alloc_shared((128, 128), "float8_e4m3fn")
                w1 = T.alloc_shared((128, 128), "float8_e4m3fn")
                row_scales = T.alloc_shared((tile_rows, 2), "float32")
                c0 = T.alloc_fragment((tile_rows, 128), "float32")
                c1 = T.alloc_fragment((tile_rows, 128), "float32")
                result = T.alloc_shared((tile_rows, 128), "bfloat16")
                T.copy(weight[expert, column : column + 128, 0:128], w0)
                T.copy(weight[expert, column : column + 128, 128:256], w1)
                for chunk in T.serial(T.ceildiv(end - start, tile_rows)):
                    base = start + chunk * tile_rows
                    for row, lane in T.Parallel(tile_rows, 128):
                        if base + row < end:
                            left[row, lane] = inputs[base + row, lane]
                            right[row, lane] = inputs[base + row, lane + 128]
                        else:
                            left[row, lane] = T.cast(0, "float8_e4m3fn")
                            right[row, lane] = T.cast(0, "float8_e4m3fn")
                    for row, group in T.Parallel(tile_rows, 2):
                        row_scales[row, group] = T.if_then_else(base + row < end, scales[base + row, group], 0.0)
                    T.clear(c0)
                    T.gemm(left, w0, c0, transpose_B=True)
                    T.clear(c1)
                    T.gemm(right, w1, c1, transpose_B=True)
                    for row, lane in T.Parallel(tile_rows, 128):
                        result[row, lane] = T.cast(
                            c0[row, lane] * (row_scales[row, 0] * weight_scales[expert, block, 0])
                            + c1[row, lane] * (row_scales[row, 1] * weight_scales[expert, block, 1]),
                            "bfloat16",
                        )
                    for row, lane in T.Parallel(tile_rows, 128):
                        if base + row < end:
                            output[base + row, column + lane] = result[row, lane]

    return _compile_moe_sqmma(_kernel)


def _compile_moe_sqmma(kernel: object) -> object:
    import tilelang

    return tilelang.compile(
        kernel,
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: False,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
        },
    )


def supports_moe_sqmma(experts: int, hidden: int, intermediate: int) -> bool:
    """Both projections use int32 offsets; the packed gate/up weight is the larger one."""
    return min(intermediate, hidden) >= 256 and experts * 2 * intermediate * hidden <= (1 << 31) - 1


def precompile_fp8_moe(experts: int, hidden: int, intermediate: int) -> None:
    for vector_width in (4, 8):
        _quantize_kernel(hidden, vector_width=vector_width)
        _quantize_kernel(intermediate, True, vector_width)
    if supports_moe_sqmma(experts, hidden, intermediate):
        _moe_fp8_sqmma_kernel(experts, 2 * intermediate, hidden)
        _moe_fp8_sqmma_kernel(experts, hidden, intermediate)


def use_moe_sqmma(assignments: int, experts: int, hidden: int, intermediate: int) -> bool:
    return assignments <= _SQMMA_MAX_AVG_ASSIGNMENTS_PER_EXPERT * experts and supports_moe_sqmma(
        experts, hidden, intermediate
    )


def fp8_moe_sqmma(
    inputs: tuple[torch.Tensor, torch.Tensor],
    gate_up: tuple[torch.Tensor, torch.Tensor],
    down: tuple[torch.Tensor, torch.Tensor],
    ends: torch.Tensor,
    packed: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Both projections consume the inclusive expert ends from compact routing."""
    if packed.size(0) == 0:
        return
    experts, hidden, intermediate = down[0].shape
    _moe_fp8_sqmma_kernel(experts, 2 * intermediate, hidden)(*inputs, *gate_up, ends, packed)
    _moe_fp8_sqmma_kernel(experts, hidden, intermediate)(*quantize_swiglu_fp8(packed), *down, ends, output)


def fp8_moe_ragged(
    inputs: tuple[torch.Tensor, torch.Tensor],
    gate_up: tuple[torch.Tensor, torch.Tensor],
    down: tuple[torch.Tensor, torch.Tensor],
    counts: torch.Tensor,
    packed: torch.Tensor,
    output: torch.Tensor,
) -> None:
    if packed.size(0) == 0:
        return
    from mate.gemm import ragged_m_moe_gemm_8bit

    ragged_m_moe_gemm_8bit(inputs, gate_up, counts, packed, gemm_mode="per_expert")
    ragged_m_moe_gemm_8bit(quantize_swiglu_fp8(packed), down, counts, output, gemm_mode="per_expert")
