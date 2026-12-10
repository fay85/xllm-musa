# Copyright 2026 The xLLM Authors (modifications).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""FP32 compact GDN verify with BF16-rounded gated norm and FP8 output.

Adapted from Moore Threads MATE 0.2.8.post2
mate/gdn_kernels/tilelang/gdn_mtp.py (Apache-2.0).
Uses a full V=128 head and four warps to normalize and quantize in the
recurrence epilogue. Checkpoint publication follows all accepted-state reads
in a separate kernel.
"""

from functools import lru_cache
from typing import Any

import torch

_GEOMETRY = (4, 8, 24, 128, 128)
_MIN_KERNEL_REQUESTS = 8
# Model admission is stricter because batch 8 did not improve measured latency.
_MIN_ACCEPTED_REQUESTS = 16
_WARP_SIZE = 32
_WARP_REDUCE_STEPS = 5
_QK_SHARED_PAD = 8
_DEFAULT_THREADS = 128
_QK_L2NORM_EPS = 1e-06
_SOFTPLUS_BETA = 1.0
_SOFTPLUS_THRESHOLD = 20.0
_NUM_STAGES = 2
_NUM_GRPS = 2


def can_fuse_gdn_verify_norm_fp8(
    *, tp_size: int, requests: int, width: int, head_geometry: tuple[int, int, int, int]
) -> bool:
    return tp_size == 2 and requests >= _MIN_ACCEPTED_REQUESTS and (width, *head_geometry) == _GEOMETRY


@lru_cache(maxsize=1)
def _verify_norm_fp8_kernel() -> Any:
    """Compile only the validated four-query FP32 compact-state geometry."""
    import tilelang
    import tilelang.language as T

    from xllm.python_v2.platforms.musa.ops.tilelang.fused_gated_norm import _LOG2_E, _gated_norm_quant_values

    def _exp2_f32(value: Any) -> Any:
        return T.exp2(value * _LOG2_E)

    @T.macro
    def _gated_norm_quant_shared_row(
        x: T.Buffer,
        z: T.Buffer,
        weight: T.Buffer,
        quantized: T.Buffer,
        scales: T.Buffer,
        token: T.int32,
        head: T.int32,
        lane: T.int32,
        local_token: T.int32,
        eps: T.float32,
    ) -> None:
        xf = T.alloc_local((4,), "float32")
        quantized_values = T.alloc_local((4,), "float32")
        scale = T.alloc_local((1,), "float32")
        for index in T.unroll(4):
            xf[index] = T.cast(x[local_token, 0, lane * 4 + index], "float32")
        _gated_norm_quant_values(xf, z, weight, token, head, lane, eps, quantized_values, scale)
        if lane == 0:
            scales[token, head] = scale[0]
        for index in T.unroll(4):
            quantized[token, head, lane * 4 + index] = T.cast(quantized_values[index], "float8_e4m3fn")

    seq_len, qk_head, head, dim_k, dim_v = _GEOMETRY
    tile_v, ilp_rows = dim_v, 2
    input_dtype, output_dtype, state_dtype = ("bfloat16", "bfloat16", "float32")
    qkv_dtype = input_dtype
    gate_batch_dtype = input_dtype
    gate_vec_dtype = "float32"
    dt_bias_vec_dtype = "float32"
    state_storage_dtype = state_dtype
    accum_dtype = "float32"
    index_dtype = "int32"
    head_group_size = head // qk_head
    vec_size = dim_k // _WARP_SIZE
    batch = T.dynamic("batch")
    pool_size = T.dynamic("pool_size")
    state_stride_b = T.dynamic("state_stride_b", "int64")
    q_stride_b = T.dynamic("q_stride_b")
    q_stride_t = T.dynamic("q_stride_t")
    q_stride_h, q_stride_k = 128, 1
    k_stride_b = T.dynamic("k_stride_b")
    k_stride_t = T.dynamic("k_stride_t")
    k_stride_h, k_stride_k = 128, 1
    v_stride_b = T.dynamic("v_stride_b")
    v_stride_t = T.dynamic("v_stride_t")
    v_stride_h, v_stride_v = 128, 1
    a_stride_b = T.dynamic("a_stride_b")
    a_stride_t = T.dynamic("a_stride_t")
    a_stride_h = 1
    b_stride_b = T.dynamic("b_stride_b")
    b_stride_t = T.dynamic("b_stride_t")
    b_stride_h = 1
    state_indices_stride_b = T.dynamic("state_indices_stride_b")
    q_shape = (batch, seq_len, qk_head, dim_k)
    k_shape = (batch, seq_len, qk_head, dim_k)
    v_shape = (batch, seq_len, head, dim_v)
    gate_shape = (batch, seq_len, head)
    state_indices_shape = (batch,)
    tokens = batch * seq_len
    z_stride = T.dynamic("z_stride")
    q_strides = (q_stride_b, q_stride_t, q_stride_h, q_stride_k)
    k_strides = (k_stride_b, k_stride_t, k_stride_h, k_stride_k)
    v_strides = (v_stride_b, v_stride_t, v_stride_h, v_stride_v)
    a_strides = (a_stride_b, a_stride_t, a_stride_h)
    b_strides = (b_stride_b, b_stride_t, b_stride_h)
    state_indices_strides = (state_indices_stride_b,)
    state_strides = (state_stride_b, dim_v * dim_k, dim_k, 1)
    intermediate_shape = (batch, seq_len, head, dim_v, dim_k)
    # Keep short loops unrolled for MUSA's vector-loop legalizer.
    jit_pass_configs = {
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
        tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    }

    @tilelang.jit(
        pass_configs=jit_pass_configs,
        compile_flags=[
            "-O3",
            "-mllvm",
            "-misched=mtgpu-max-ilp",
            "-mllvm",
            "-mtgpu-if-convert=1",
            "-mllvm",
            "-mtgpu-tiny-offset-hint=1",
            "-mllvm",
            "-misched-recompute-slotindex=1",
        ],
    )
    def _mtp_func() -> Any:
        num_warps = _DEFAULT_THREADS // _WARP_SIZE

        @T.prim_func
        def gdn_verify_norm_fp8(
            q: T.StridedTensor(q_shape, q_strides, qkv_dtype),
            k: T.StridedTensor(k_shape, k_strides, qkv_dtype),
            v: T.StridedTensor(v_shape, v_strides, qkv_dtype),
            a_log: T.Tensor([head], gate_vec_dtype),
            a: T.StridedTensor(gate_shape, a_strides, gate_batch_dtype),
            dt_bias: T.Tensor([head], dt_bias_vec_dtype),
            b: T.StridedTensor(gate_shape, b_strides, gate_batch_dtype),
            scale_value: T.float32,
            initial_state: T.StridedTensor((pool_size, head, dim_v, dim_k), state_strides, state_storage_dtype),
            state_indices: T.StridedTensor(state_indices_shape, state_indices_strides, index_dtype),
            intermediate_states: T.Tensor(intermediate_shape, state_storage_dtype),
            z: T.StridedTensor((tokens, head, 128), (z_stride, 128, 1), "bfloat16"),
            weight: T.Tensor((128,), "bfloat16"),
            quantized: T.Tensor((tokens, head, 128), "float8_e4m3fn"),
            scales: T.Tensor((tokens, head), "float32"),
            eps: T.float32,
        ) -> None:
            with T.Kernel(batch, head, threads=_DEFAULT_THREADS) as (bx, hid):
                bid = bx
                tid = T.get_thread_binding()
                lane = tid % _WARP_SIZE
                warp = tid // _WARP_SIZE
                k_start = lane * vec_size
                qk_hid = hid // head_group_size
                state_slot = state_indices[bid]
                rows_per_group = num_warps * ilp_rows
                rows_per_state_tile = rows_per_group * _NUM_GRPS
                state_smem = T.alloc_shared([_NUM_STAGES, rows_per_state_tile, dim_k], state_storage_dtype)
                state_load_barrier_counts = [_DEFAULT_THREADS] * _NUM_STAGES
                state_load_mbars = T.alloc_barrier(state_load_barrier_counts)
                next_stage = T.alloc_var(T.int32)
                q_shared = T.alloc_shared([seq_len, dim_k + _QK_SHARED_PAD], accum_dtype)
                k_shared = T.alloc_shared([seq_len, dim_k + _QK_SHARED_PAD], accum_dtype)
                v_shared = T.alloc_shared([seq_len, tile_v], accum_dtype)
                output_shared = T.alloc_shared([seq_len, 1, tile_v], output_dtype)
                alpha_shared = T.alloc_shared([seq_len], accum_dtype)
                beta_shared = T.alloc_shared([seq_len], accum_dtype)
                q_reg = T.alloc_local([vec_size], accum_dtype)
                k_reg = T.alloc_local([vec_size], accum_dtype)
                h_reg = T.alloc_local([ilp_rows * vec_size], accum_dtype)
                v_value = T.alloc_local([ilp_rows], accum_dtype)
                v_new = T.alloc_local([ilp_rows], accum_dtype)
                q_sum = T.alloc_local([1], accum_dtype)
                k_sum = T.alloc_local([1], accum_dtype)
                sum_hk = T.alloc_local([ilp_rows], accum_dtype)
                sum_hq = T.alloc_local([ilp_rows], accum_dtype)
                a_log_reg = T.alloc_local([1], accum_dtype)
                dt_bias_reg = T.alloc_local([1], accum_dtype)
                a_log_reg[0] = T.cast(a_log[hid], accum_dtype)
                dt_bias_reg[0] = T.cast(dt_bias[hid], accum_dtype)
                if state_slot >= 0:
                    T.tma_copy(
                        initial_state[state_slot, hid, 0, 0],
                        state_smem[0, :, :],
                        barrier=state_load_mbars[0],
                        inner_cache_policy="cache_none",
                        outer_cache_policy="cache_persist",
                    )
                    T.mbarrier_arrive(mbarrier=state_load_mbars[0])
                    if warp < seq_len:
                        for t in T.serial(warp, warp + 1):
                            for i in T.unroll(vec_size):
                                q_reg[i] = T.cast(q[bid, t, qk_hid, k_start + i], accum_dtype)
                                k_reg[i] = T.cast(k[bid, t, qk_hid, k_start + i], accum_dtype)
                            q_sum[0] = 0.0
                            k_sum[0] = 0.0
                            for i in T.unroll(vec_size):
                                q_sum[0] += q_reg[i] * q_reg[i]
                                k_sum[0] += k_reg[i] * k_reg[i]
                            for offset in T.unroll(_WARP_REDUCE_STEPS):
                                mask = _WARP_SIZE // 2 >> offset
                                q_sum[0] += T.shfl_xor(q_sum[0], mask)
                                k_sum[0] += T.shfl_xor(k_sum[0], mask)
                            q_sum[0] = T.rsqrt(q_sum[0] + _QK_L2NORM_EPS) * scale_value
                            k_sum[0] = T.rsqrt(k_sum[0] + _QK_L2NORM_EPS)
                            for i in T.unroll(vec_size):
                                q_reg[i] = q_reg[i] * q_sum[0]
                                k_reg[i] = k_reg[i] * k_sum[0]
                            for i in T.unroll(vec_size):
                                q_shared[t, k_start + i] = q_reg[i]
                                k_shared[t, k_start + i] = k_reg[i]
                            a_val = T.cast(a[bid, t, hid], accum_dtype)
                            b_val = T.cast(b[bid, t, hid], accum_dtype)
                            x = a_val + dt_bias_reg[0]
                            beta_x = _SOFTPLUS_BETA * x
                            softplus_x = T.if_then_else(
                                beta_x <= _SOFTPLUS_THRESHOLD, 1.0 / _SOFTPLUS_BETA * T.log(1.0 + _exp2_f32(beta_x)), x
                            )
                            g_val = -_exp2_f32(a_log_reg[0]) * softplus_x
                            alpha_shared[t] = _exp2_f32(g_val)
                            beta_shared[t] = 1.0 / (1.0 + _exp2_f32(-b_val))
                    for t in T.serial(seq_len):
                        if tid < tile_v:
                            v_shared[t, tid] = T.cast(v[bid, t, hid, tid], accum_dtype)
                    T.sync_threads()
                    for row in T.serial(0, tile_v // rows_per_state_tile):
                        row_base = row * rows_per_state_tile
                        stage = row % _NUM_STAGES
                        next_stage = (row + 1) % _NUM_STAGES
                        parity = row // _NUM_STAGES & 1
                        next_row_idx = row_base + rows_per_state_tile
                        if next_row_idx + rows_per_state_tile - 1 < tile_v:
                            if row > 0:
                                T.sync_threads()
                            global_next_load_row = next_row_idx
                            T.tma_copy(
                                initial_state[state_slot, hid, global_next_load_row, 0],
                                state_smem[next_stage, :, :],
                                barrier=state_load_mbars[next_stage],
                                inner_cache_policy="cache_none",
                                outer_cache_policy="cache_persist",
                            )
                            T.mbarrier_arrive(mbarrier=state_load_mbars[next_stage])
                        T.mbarrier_wait_parity(mbarrier=state_load_mbars[stage], parity=parity)
                        for grp in T.serial(_NUM_GRPS):
                            row_idx = row_base + grp * rows_per_group + warp * ilp_rows
                            if row_idx + ilp_rows - 1 < tile_v:
                                for r in T.unroll(ilp_rows):
                                    local_row = grp * rows_per_group + warp * ilp_rows + r
                                    for i in T.unroll(vec_size):
                                        h_reg[r * vec_size + i] = T.cast(
                                            state_smem[stage, local_row, k_start + i], accum_dtype
                                        )
                                for t in T.serial(seq_len):
                                    alpha_val = alpha_shared[t]
                                    beta_val = beta_shared[t]
                                    for i in T.unroll(vec_size):
                                        kk = k_start + i
                                        q_reg[i] = q_shared[t, kk]
                                        k_reg[i] = k_shared[t, kk]
                                    for r in T.unroll(ilp_rows):
                                        sum_hk[r] = 0.0
                                        sum_hq[r] = 0.0
                                    for r in T.unroll(ilp_rows):
                                        for i in T.unroll(vec_size):
                                            h_reg[r * vec_size + i] = h_reg[r * vec_size + i] * alpha_val
                                            sum_hk[r] += h_reg[r * vec_size + i] * k_reg[i]
                                    for offset in T.unroll(_WARP_REDUCE_STEPS):
                                        mask = _WARP_SIZE // 2 >> offset
                                        for r in T.unroll(ilp_rows):
                                            sum_hk[r] += T.shfl_xor(sum_hk[r], mask)
                                    for r in T.unroll(ilp_rows):
                                        v_value[r] = v_shared[t, row_idx + r]
                                    for r in T.unroll(ilp_rows):
                                        v_new[r] = (v_value[r] - sum_hk[r]) * beta_val
                                    for r in T.unroll(ilp_rows):
                                        for i in T.unroll(vec_size):
                                            h_reg[r * vec_size + i] = h_reg[r * vec_size + i] + k_reg[i] * v_new[r]
                                            sum_hq[r] += h_reg[r * vec_size + i] * q_reg[i]
                                    for offset in T.unroll(_WARP_REDUCE_STEPS):
                                        mask = _WARP_SIZE // 2 >> offset
                                        for r in T.unroll(ilp_rows):
                                            sum_hq[r] += T.shfl_xor(sum_hq[r], mask)
                                    if lane == 0:
                                        for r in T.unroll(ilp_rows):
                                            output_shared[t, 0, row_idx + r] = T.cast(sum_hq[r], output_dtype)
                                    for r in T.unroll(ilp_rows):
                                        global_row = row_idx + r
                                        for i in T.unroll(vec_size):
                                            intermediate_states[bid, t, hid, global_row, k_start + i] = T.cast(
                                                h_reg[r * vec_size + i], state_storage_dtype
                                            )
                    T.sync_threads()
                    if warp < seq_len:
                        _gated_norm_quant_shared_row(
                            output_shared, z, weight, quantized, scales, bid * seq_len + warp, hid, lane, warp, eps
                        )
                else:
                    for t in T.serial(seq_len):
                        if tid < tile_v:
                            output_shared[t, 0, tid] = T.cast(0.0, output_dtype)
                    T.sync_threads()
                    if warp < seq_len:
                        _gated_norm_quant_shared_row(
                            output_shared, z, weight, quantized, scales, bid * seq_len + warp, hid, lane, warp, eps
                        )

        return gdn_verify_norm_fp8

    return _mtp_func()


def fused_gdn_verify_norm_fp8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    read_indices: torch.Tensor,
    a_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    intermediate: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use bounded scratch without mutating the canonical FP32 state."""
    batch, width, heads, _ = v.shape
    sequence_width, key_heads, value_heads, key_dim, value_dim = _GEOMETRY
    if (
        batch < _MIN_KERNEL_REQUESTS
        or (width, heads, v.shape[-1]) != (sequence_width, value_heads, value_dim)
        or q.shape != (batch, sequence_width, key_heads, key_dim)
        or k.shape != q.shape
        or a.shape != (batch, sequence_width, value_heads)
        or b.shape != a.shape
        or state.shape[1:] != (value_heads, value_dim, key_dim)
        or intermediate.shape != (batch, sequence_width, value_heads, value_dim, key_dim)
        or read_indices.shape != (batch,)
        or z.shape != (batch * sequence_width, value_heads, value_dim)
        or norm_weight.shape != (value_dim,)
        or a_log.shape != (value_heads,)
        or dt_bias.shape != (value_heads,)
    ):
        raise ValueError(
            "Fused GDN verify requires the TP2-local 8/24-head, width-4 geometry and at least eight requests"
        )
    if (
        v.device.type != "musa"
        or any(t.dtype != torch.bfloat16 for t in (q, k, v, a, b, z, norm_weight))
        or any(t.dtype != torch.float32 for t in (state, intermediate, a_log, dt_bias))
        or any(not t.is_contiguous() for t in (state, intermediate, a_log, dt_bias, norm_weight))
        or read_indices.dtype != torch.int32
        or any(t.stride(-2) != 128 or t.stride(-1) != 1 for t in (q, k, v))
        or a.stride(-1) != 1
        or b.stride(-1) != 1
        or z.stride(-1) != 1
        or z.stride(-2) != 128
        or any(
            t.device != v.device
            for t in (q, k, a, b, z, norm_weight, state, intermediate, a_log, dt_bias, read_indices)
        )
        or intermediate.untyped_storage().data_ptr() == state.untyped_storage().data_ptr()
    ):
        raise ValueError(
            "Fused GDN verify requires BF16 activations, disjoint contiguous FP32 states and dense gate weights"
        )
    quantized = torch.empty((batch * width, heads, 128), dtype=torch.float8_e4m3fn, device=v.device)
    scales = torch.empty((batch * width, heads), dtype=torch.float32, device=v.device)
    kernel = _verify_norm_fp8_kernel()
    kernel(
        q,
        k,
        v,
        a_log,
        a,
        dt_bias,
        b,
        scale,
        state,
        read_indices,
        intermediate,
        z,
        norm_weight,
        quantized,
        scales,
        norm_eps,
    )
    return (quantized.view(batch * width, heads * 128), scales)
