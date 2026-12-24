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

"""Build TileLang GDN MTP checkpoint kernels for MUSA AOT bundle."""

from typing import Any

import tilelang
import tilelang.language as T
from mate.gdn_kernels.tilelang import gdn_mtp


def build_gdn_mtp_ckpt_kernel(
    *,
    seq_len: int,
    qk_head: int,
    head: int,
    tile_v: int,
    ilp_rows: int,
    disable_index_type_promotion: bool = False,
    target: Any = "musa",
):
    dim_k = 128
    dim_v = 128
    qkv_dtype = "bfloat16"
    output_dtype = "bfloat16"
    gate_vec_dtype = "float32"
    gate_batch_dtype = "bfloat16"
    dt_bias_vec_dtype = "float32"
    state_storage_dtype = "float32"
    accum_dtype = "float32"
    index_dtype = "int32"

    head_group_size = head // qk_head
    num_v_tiles = dim_v // tile_v
    vec_size = dim_k // gdn_mtp._WARP_SIZE

    batch = T.dynamic("batch")
    pool_size = T.dynamic("pool_size")
    state_stride_b = T.dynamic("state_stride_b", "int64")
    q_stride_b = T.dynamic("q_stride_b")
    q_stride_t = T.dynamic("q_stride_t")
    q_stride_h = T.dynamic("q_stride_h")
    q_stride_k = T.dynamic("q_stride_k")
    k_stride_b = T.dynamic("k_stride_b")
    k_stride_t = T.dynamic("k_stride_t")
    k_stride_h = T.dynamic("k_stride_h")
    k_stride_k = T.dynamic("k_stride_k")
    v_stride_b = T.dynamic("v_stride_b")
    v_stride_t = T.dynamic("v_stride_t")
    v_stride_h = T.dynamic("v_stride_h")
    v_stride_v = T.dynamic("v_stride_v")
    a_stride_b = T.dynamic("a_stride_b")
    a_stride_t = T.dynamic("a_stride_t")
    a_stride_h = T.dynamic("a_stride_h")
    b_stride_b = T.dynamic("b_stride_b")
    b_stride_t = T.dynamic("b_stride_t")
    b_stride_h = T.dynamic("b_stride_h")
    o_stride_b = T.dynamic("o_stride_b")
    o_stride_t = T.dynamic("o_stride_t")
    o_stride_h = T.dynamic("o_stride_h")
    o_stride_v = T.dynamic("o_stride_v")
    state_indices_stride_b = T.dynamic("state_indices_stride_b")

    q_shape = (batch, seq_len, qk_head, dim_k)
    k_shape = (batch, seq_len, qk_head, dim_k)
    v_shape = (batch, seq_len, head, dim_v)
    gate_shape = (batch, seq_len, head)
    state_indices_shape = (batch,)
    ckpt_indices_shape = (batch, seq_len)
    output_shape = (batch, seq_len, head, dim_v)
    q_strides = (q_stride_b, q_stride_t, q_stride_h, q_stride_k)
    k_strides = (k_stride_b, k_stride_t, k_stride_h, k_stride_k)
    v_strides = (v_stride_b, v_stride_t, v_stride_h, v_stride_v)
    a_strides = (a_stride_b, a_stride_t, a_stride_h)
    b_strides = (b_stride_b, b_stride_t, b_stride_h)
    state_indices_strides = (state_indices_stride_b,)
    state_strides = (state_stride_b, dim_v * dim_k, dim_k, 1)
    output_strides = (o_stride_b, o_stride_t, o_stride_h, o_stride_v)

    jit_pass_configs = {
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
        tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    }
    if disable_index_type_promotion:
        jit_pass_configs[tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION] = True

    num_warps = gdn_mtp._DEFAULT_THREADS // gdn_mtp._WARP_SIZE

    @T.prim_func
    def gated_deltanet_mtp_fp32_vk_checkpoint(
        q: T.StridedTensor(q_shape, q_strides, qkv_dtype),
        k: T.StridedTensor(k_shape, k_strides, qkv_dtype),
        v: T.StridedTensor(v_shape, v_strides, qkv_dtype),
        A_log: T.Tensor([head], gate_vec_dtype),
        a: T.StridedTensor(gate_shape, a_strides, gate_batch_dtype),
        dt_bias: T.Tensor([head], dt_bias_vec_dtype),
        b: T.StridedTensor(gate_shape, b_strides, gate_batch_dtype),
        scale_value: T.float32,
        initial_state: T.StridedTensor((pool_size, head, dim_v, dim_k), state_strides, state_storage_dtype),
        state_indices: T.StridedTensor(state_indices_shape, state_indices_strides, index_dtype),
        checkpoint_state_indices: T.Tensor(ckpt_indices_shape, index_dtype),
        output: T.StridedTensor(output_shape, output_strides, output_dtype),
    ):
        with T.Kernel(batch * num_v_tiles, head, threads=gdn_mtp._DEFAULT_THREADS) as (bx, hid):
            bid = bx // num_v_tiles
            v_tile_idx = bx % num_v_tiles
            global_v_base = v_tile_idx * tile_v
            tid = T.get_thread_binding()
            lane = tid % gdn_mtp._WARP_SIZE
            warp = tid // gdn_mtp._WARP_SIZE
            k_start = lane * vec_size
            qk_hid = hid // head_group_size
            state_slot = state_indices[bid]

            rows_per_group = num_warps * ilp_rows
            rows_per_state_tile = rows_per_group * gdn_mtp._NUM_GRPS
            state_smem = T.alloc_shared([gdn_mtp._NUM_STAGES, rows_per_state_tile, dim_k], state_storage_dtype)
            state_load_mbars = T.alloc_barrier([gdn_mtp._DEFAULT_THREADS] * gdn_mtp._NUM_STAGES)
            next_stage = T.alloc_var(T.int32)

            q_shared = T.alloc_shared([seq_len, dim_k + gdn_mtp._QK_SHARED_PAD], accum_dtype)
            k_shared = T.alloc_shared([seq_len, dim_k + gdn_mtp._QK_SHARED_PAD], accum_dtype)
            v_shared = T.alloc_shared([seq_len, tile_v], accum_dtype)
            output_shared = T.alloc_shared([seq_len, tile_v], output_dtype)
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

            a_log_reg[0] = T.cast(A_log[hid], accum_dtype)
            dt_bias_reg[0] = T.cast(dt_bias[hid], accum_dtype)

            if state_slot >= 0 and state_slot < pool_size:
                T.tma_copy(
                    initial_state[state_slot, hid, global_v_base, 0],
                    state_smem[0, :, :],
                    barrier=state_load_mbars[0],
                    inner_cache_policy="cache_none",
                    outer_cache_policy="cache_persist",
                )
                T.mbarrier_arrive(mbarrier=state_load_mbars[0])
                if warp == 0:
                    for t in T.serial(seq_len):
                        for i in T.vectorized(vec_size):
                            q_reg[i] = T.cast(q[bid, t, qk_hid, k_start + i], accum_dtype)
                            k_reg[i] = T.cast(k[bid, t, qk_hid, k_start + i], accum_dtype)
                        q_sum[0] = 0.0
                        k_sum[0] = 0.0
                        for i in T.unroll(vec_size):
                            q_sum[0] += q_reg[i] * q_reg[i]
                            k_sum[0] += k_reg[i] * k_reg[i]
                        for offset in T.unroll(gdn_mtp._WARP_REDUCE_STEPS):
                            mask = (gdn_mtp._WARP_SIZE // 2) >> offset
                            q_sum[0] += T.shfl_xor(q_sum[0], mask)
                            k_sum[0] += T.shfl_xor(k_sum[0], mask)
                        q_sum[0] = T.rsqrt(q_sum[0] + gdn_mtp._QK_L2NORM_EPS) * scale_value
                        k_sum[0] = T.rsqrt(k_sum[0] + gdn_mtp._QK_L2NORM_EPS)
                        for i in T.vectorized(vec_size):
                            q_shared[t, k_start + i] = q_reg[i] * q_sum[0]
                            k_shared[t, k_start + i] = k_reg[i] * k_sum[0]
                        a_val = T.cast(a[bid, t, hid], accum_dtype)
                        b_val = T.cast(b[bid, t, hid], accum_dtype)
                        x = a_val + dt_bias_reg[0]
                        beta_x = gdn_mtp._SOFTPLUS_BETA * x
                        softplus_x = T.if_then_else(
                            beta_x <= gdn_mtp._SOFTPLUS_THRESHOLD,
                            (1.0 / gdn_mtp._SOFTPLUS_BETA) * T.log(1.0 + gdn_mtp._exp2_f32(beta_x)),
                            x,
                        )
                        g_val = -gdn_mtp._exp2_f32(a_log_reg[0]) * softplus_x
                        alpha_shared[t] = gdn_mtp._exp2_f32(g_val)
                        beta_shared[t] = 1.0 / (1.0 + gdn_mtp._exp2_f32(-b_val))
                for t in T.serial(seq_len):
                    if tid < tile_v:
                        v_shared[t, tid] = T.cast(v[bid, t, hid, global_v_base + tid], accum_dtype)
                T.sync_threads()

                for row in T.serial(0, tile_v // rows_per_state_tile):
                    row_base = row * rows_per_state_tile
                    stage = row % gdn_mtp._NUM_STAGES
                    next_stage = (row + 1) % gdn_mtp._NUM_STAGES
                    parity = (row // gdn_mtp._NUM_STAGES) & 1
                    next_row_idx = row_base + rows_per_state_tile
                    if gdn_mtp._NUM_STAGES > 1 and next_row_idx + rows_per_state_tile - 1 < tile_v:
                        if row > 0:
                            T.sync_threads()
                        global_next_load_row = global_v_base + next_row_idx
                        T.tma_copy(
                            initial_state[state_slot, hid, global_next_load_row, 0],
                            state_smem[next_stage, :, :],
                            barrier=state_load_mbars[next_stage],
                            inner_cache_policy="cache_none",
                            outer_cache_policy="cache_persist",
                        )
                        T.mbarrier_arrive(mbarrier=state_load_mbars[next_stage])
                    T.mbarrier_wait_parity(mbarrier=state_load_mbars[stage], parity=parity)

                    for grp in T.serial(gdn_mtp._NUM_GRPS):
                        row_idx = row_base + grp * rows_per_group + warp * ilp_rows
                        if row_idx + ilp_rows - 1 < tile_v:
                            for r in T.unroll(ilp_rows):
                                local_row = grp * rows_per_group + warp * ilp_rows + r
                                for i in T.vectorized(vec_size):
                                    h_reg[r * vec_size + i] = T.cast(
                                        state_smem[stage, local_row, k_start + i], accum_dtype
                                    )
                            for t in T.serial(seq_len):
                                alpha_val = alpha_shared[t]
                                beta_val = beta_shared[t]
                                for i in T.vectorized(vec_size):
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
                                for offset in T.unroll(gdn_mtp._WARP_REDUCE_STEPS):
                                    mask = (gdn_mtp._WARP_SIZE // 2) >> offset
                                    for r in T.unroll(ilp_rows):
                                        sum_hk[r] += T.shfl_xor(sum_hk[r], mask)
                                for r in T.vectorized(ilp_rows):
                                    v_value[r] = v_shared[t, row_idx + r]
                                for r in T.vectorized(ilp_rows):
                                    v_new[r] = (v_value[r] - sum_hk[r]) * beta_val
                                for r in T.unroll(ilp_rows):
                                    for i in T.unroll(vec_size):
                                        h_reg[r * vec_size + i] = h_reg[r * vec_size + i] + k_reg[i] * v_new[r]
                                        sum_hq[r] += h_reg[r * vec_size + i] * q_reg[i]
                                for offset in T.unroll(gdn_mtp._WARP_REDUCE_STEPS):
                                    mask = (gdn_mtp._WARP_SIZE // 2) >> offset
                                    for r in T.unroll(ilp_rows):
                                        sum_hq[r] += T.shfl_xor(sum_hq[r], mask)
                                if lane == 0:
                                    for r in T.vectorized(ilp_rows):
                                        output_shared[t, row_idx + r] = T.cast(sum_hq[r], output_dtype)
                                ckpt_slot = checkpoint_state_indices[bid, t]
                                if ckpt_slot >= seq_len and ckpt_slot < pool_size:
                                    for r in T.unroll(ilp_rows):
                                        global_row = global_v_base + row_idx + r
                                        for i in T.vectorized(vec_size):
                                            initial_state[ckpt_slot, hid, global_row, k_start + i] = T.cast(
                                                h_reg[r * vec_size + i], state_storage_dtype
                                            )
                T.sync_threads()
                for t in T.serial(seq_len):
                    if tid < tile_v:
                        output[bid, t, hid, global_v_base + tid] = output_shared[t, tid]
            else:
                for row_base in range(0, tile_v, num_warps * ilp_rows):
                    row_idx = row_base + warp * ilp_rows
                    if row_idx + ilp_rows - 1 < tile_v:
                        for t in T.serial(seq_len):
                            if lane == 0:
                                for r in T.vectorized(ilp_rows):
                                    output[bid, t, hid, global_v_base + row_idx + r] = T.cast(0.0, output_dtype)

    return tilelang.compile(
        gated_deltanet_mtp_fp32_vk_checkpoint,
        execution_backend="tvm_ffi",
        target=target,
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
