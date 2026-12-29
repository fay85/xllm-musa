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

"""Batch-adaptive TileLang GDN MTP checkpoint kernels with optional fused gated RMSNorm.

Keeps xllm/core/kernels/musa/aot_config.py unchanged (avoids full AOT bundle rebuild).
- For (Hq=8, Hv=24, width=4): uses tuned tile_v=32 (B=3..5) and tile_v=64 (B=6..10),
  beating the AOT tile_v=16/32 defaults on MTT S5000.
- For large verify batches (B>=11): uses tile_v=128 to hold an entire 128-dim head per CTA
  and fuse gated RMSNorm (BF16 or FP8) in the epilogue with zero intermediate HBM round-trip.
"""

from functools import lru_cache
from typing import Any

import torch

_DEFAULT_THREADS = 128
_WARP_SIZE = 32
_WARP_REDUCE_STEPS = 5
_QK_SHARED_PAD = 8
_QK_L2NORM_EPS = 1e-06
_SOFTPLUS_BETA = 1.0
_SOFTPLUS_THRESHOLD = 20.0
_NUM_STAGES = 2
_NUM_GRPS = 2
_DIM_K = 128
_DIM_V = 128
_COMPILE_FLAGS = [
    "-O3",
    "-mllvm",
    "-misched=mtgpu-max-ilp",
    "-mllvm",
    "-mtgpu-if-convert=1",
    "-mllvm",
    "-mtgpu-tiny-offset-hint=1",
    "-mllvm",
    "-misched-recompute-slotindex=1",
]


def select_tile_v(requests: int, qk_head: int, head: int) -> int | None:
    """Return an improved tile_v override over the AOT bucket, or None to use AOT."""
    if (qk_head, head) == (8, 24):
        if 3 <= requests <= 5:
            return 32
        if 6 <= requests <= 10:
            return 64
        if requests >= 11:
            return 128
    return None


def _make_jit_pass_configs(tilelang: Any, *, disable_index_type_promotion: bool = True) -> dict[Any, Any]:
    configs = {
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
        tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    }
    if disable_index_type_promotion:
        configs[tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION] = True
    return configs


def _define_shared_recurrence_macro(
    *,
    T: Any,
    gdn_mtp: Any,
    seq_len: int,
    tile_v: int,
    ilp_rows: int,
    pool_size: Any,
    qkv_dtype: str,
    output_dtype: str,
    state_storage_dtype: str,
    accum_dtype: str,
    vec_size: int,
    rows_per_group: int,
    rows_per_state_tile: int,
) -> Any:
    """Return a shared TileLang macro running Q/K norm, gates, TMA state recurrence, and ckpt writeback."""
    num_warps = _DEFAULT_THREADS // _WARP_SIZE

    @T.macro
    def _run_recurrence(
        q,
        k,
        v,
        A_log,
        a,
        dt_bias,
        b,
        scale_value,
        initial_state,
        checkpoint_state_indices,
        bid,
        hid,
        global_v_base,
        tid,
        lane,
        warp,
        k_start,
        qk_hid,
        state_slot,
        output_shared,
    ):
        state_smem = T.alloc_shared([_NUM_STAGES, rows_per_state_tile, _DIM_K], state_storage_dtype)
        state_load_mbars = T.alloc_barrier([_DEFAULT_THREADS] * _NUM_STAGES)
        next_stage = T.alloc_var(T.int32)
        q_shared = T.alloc_shared([seq_len, _DIM_K + _QK_SHARED_PAD], accum_dtype)
        k_shared = T.alloc_shared([seq_len, _DIM_K + _QK_SHARED_PAD], accum_dtype)
        v_shared = T.alloc_shared([seq_len, tile_v], accum_dtype)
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
                    for offset in T.unroll(_WARP_REDUCE_STEPS):
                        mask = (_WARP_SIZE // 2) >> offset
                        q_sum[0] += T.shfl_xor(q_sum[0], mask)
                        k_sum[0] += T.shfl_xor(k_sum[0], mask)
                    q_sum[0] = T.rsqrt(q_sum[0] + _QK_L2NORM_EPS) * scale_value
                    k_sum[0] = T.rsqrt(k_sum[0] + _QK_L2NORM_EPS)
                    for i in T.vectorized(vec_size):
                        q_shared[t, k_start + i] = q_reg[i] * q_sum[0]
                        k_shared[t, k_start + i] = k_reg[i] * k_sum[0]
                    a_val = T.cast(a[bid, t, hid], accum_dtype)
                    b_val = T.cast(b[bid, t, hid], accum_dtype)
                    x = a_val + dt_bias_reg[0]
                    beta_x = _SOFTPLUS_BETA * x
                    softplus_x = T.if_then_else(
                        beta_x <= _SOFTPLUS_THRESHOLD,
                        (1.0 / _SOFTPLUS_BETA) * T.log(1.0 + gdn_mtp._exp2_f32(beta_x)),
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
                stage = row % _NUM_STAGES
                next_stage = (row + 1) % _NUM_STAGES
                parity = (row // _NUM_STAGES) & 1
                next_row_idx = row_base + rows_per_state_tile
                if next_row_idx < tile_v:
                    if row > 0:
                        T.sync_threads()
                    T.tma_copy(
                        initial_state[state_slot, hid, global_v_base + next_row_idx, 0],
                        state_smem[next_stage, :, :],
                        barrier=state_load_mbars[next_stage],
                        inner_cache_policy="cache_none",
                        outer_cache_policy="cache_persist",
                    )
                    T.mbarrier_arrive(mbarrier=state_load_mbars[next_stage])
                T.mbarrier_wait_parity(state_load_mbars[stage], parity)
                for group in T.unroll(_NUM_GRPS):
                    row_idx = row_base + group * rows_per_group + warp * ilp_rows
                    if row_idx + ilp_rows - 1 < tile_v:
                        smem_row_base = group * rows_per_group + warp * ilp_rows
                        for r in T.unroll(ilp_rows):
                            for i in T.vectorized(vec_size):
                                h_reg[r * vec_size + i] = state_smem[stage, smem_row_base + r, k_start + i]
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
                            for offset in T.unroll(_WARP_REDUCE_STEPS):
                                mask = (_WARP_SIZE // 2) >> offset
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
                            for offset in T.unroll(_WARP_REDUCE_STEPS):
                                mask = (_WARP_SIZE // 2) >> offset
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

    return _run_recurrence


def _build_gdn_mtp_ckpt_tilev_kernel(
    *,
    seq_len: int,
    qk_head: int,
    head: int,
    tile_v: int,
    ilp_rows: int,
    disable_index_type_promotion: bool = True,
) -> Any:
    import tilelang
    import tilelang.language as T
    from mate.gdn_kernels.tilelang import gdn_mtp

    qkv_dtype = "bfloat16"
    output_dtype = "bfloat16"
    gate_vec_dtype = "float32"
    gate_batch_dtype = "bfloat16"
    dt_bias_vec_dtype = "float32"
    state_storage_dtype = "float32"
    accum_dtype = "float32"
    index_dtype = "int32"

    head_group_size = head // qk_head
    num_v_tiles = _DIM_V // tile_v
    vec_size = _DIM_K // _WARP_SIZE
    num_warps = _DEFAULT_THREADS // _WARP_SIZE
    rows_per_group = num_warps * ilp_rows
    rows_per_state_tile = rows_per_group * _NUM_GRPS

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

    q_shape = (batch, seq_len, qk_head, _DIM_K)
    k_shape = (batch, seq_len, qk_head, _DIM_K)
    v_shape = (batch, seq_len, head, _DIM_V)
    gate_shape = (batch, seq_len, head)
    state_indices_shape = (batch,)
    ckpt_indices_shape = (batch, seq_len)
    output_shape = (batch, seq_len, head, _DIM_V)
    q_strides = (q_stride_b, q_stride_t, q_stride_h, q_stride_k)
    k_strides = (k_stride_b, k_stride_t, k_stride_h, k_stride_k)
    v_strides = (v_stride_b, v_stride_t, v_stride_h, v_stride_v)
    a_strides = (a_stride_b, a_stride_t, a_stride_h)
    b_strides = (b_stride_b, b_stride_t, b_stride_h)
    state_indices_strides = (state_indices_stride_b,)
    state_strides = (state_stride_b, _DIM_V * _DIM_K, _DIM_K, 1)
    output_strides = (o_stride_b, o_stride_t, o_stride_h, o_stride_v)

    jit_pass_configs = _make_jit_pass_configs(tilelang, disable_index_type_promotion=disable_index_type_promotion)
    _run_recurrence = _define_shared_recurrence_macro(
        T=T,
        gdn_mtp=gdn_mtp,
        seq_len=seq_len,
        tile_v=tile_v,
        ilp_rows=ilp_rows,
        pool_size=pool_size,
        qkv_dtype=qkv_dtype,
        output_dtype=output_dtype,
        state_storage_dtype=state_storage_dtype,
        accum_dtype=accum_dtype,
        vec_size=vec_size,
        rows_per_group=rows_per_group,
        rows_per_state_tile=rows_per_state_tile,
    )

    @tilelang.jit(pass_configs=jit_pass_configs, compile_flags=_COMPILE_FLAGS)
    def _factory():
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
            initial_state: T.StridedTensor((pool_size, head, _DIM_V, _DIM_K), state_strides, state_storage_dtype),
            state_indices: T.StridedTensor(state_indices_shape, state_indices_strides, index_dtype),
            checkpoint_state_indices: T.Tensor(ckpt_indices_shape, index_dtype),
            output: T.StridedTensor(output_shape, output_strides, output_dtype),
        ):
            with T.Kernel(batch * num_v_tiles, head, threads=_DEFAULT_THREADS) as (bx, hid):
                tid = T.get_thread_binding()
                lane = tid % _WARP_SIZE
                warp = tid // _WARP_SIZE
                k_start = lane * vec_size
                bid = bx // num_v_tiles
                v_tid = bx % num_v_tiles
                global_v_base = v_tid * tile_v
                qk_hid = hid // head_group_size
                state_slot = state_indices[bid]
                output_shared = T.alloc_shared([seq_len, tile_v], output_dtype)
                _run_recurrence(
                    q,
                    k,
                    v,
                    A_log,
                    a,
                    dt_bias,
                    b,
                    scale_value,
                    initial_state,
                    checkpoint_state_indices,
                    bid,
                    hid,
                    global_v_base,
                    tid,
                    lane,
                    warp,
                    k_start,
                    qk_hid,
                    state_slot,
                    output_shared,
                )
                if state_slot >= 0 and state_slot < pool_size:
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

        return gated_deltanet_mtp_fp32_vk_checkpoint

    return _factory()


@lru_cache(maxsize=16)
def gdn_mtp_ckpt_tilev_kernel(seq_len: int, qk_head: int, head: int, tile_v: int, ilp_rows: int = 2) -> Any:
    """Compile a TileLang GDN MTP checkpoint kernel with an explicit tile_v."""
    return _build_gdn_mtp_ckpt_tilev_kernel(
        seq_len=seq_len,
        qk_head=qk_head,
        head=head,
        tile_v=tile_v,
        ilp_rows=ilp_rows,
        disable_index_type_promotion=True,
    )


def _build_fused_ckpt_norm_kernel(seq_len: int, qk_head: int, head: int, *, fp8: bool) -> Any:
    import tilelang
    import tilelang.language as T
    from mate.gdn_kernels.tilelang import gdn_mtp

    from xllm.python_v2.platforms.musa.ops.tilelang.fused_gated_norm import (
        _gated_norm_quant_values,
        _gated_norm_values,
    )

    tile_v = 128
    ilp_rows = 2
    qkv_dtype = "bfloat16"
    output_dtype = "bfloat16"
    gate_vec_dtype = "float32"
    gate_batch_dtype = "bfloat16"
    dt_bias_vec_dtype = "float32"
    state_storage_dtype = "float32"
    accum_dtype = "float32"
    index_dtype = "int32"
    head_group_size = head // qk_head
    vec_size = _DIM_K // _WARP_SIZE
    num_warps = _DEFAULT_THREADS // _WARP_SIZE
    rows_per_group = num_warps * ilp_rows
    rows_per_state_tile = rows_per_group * _NUM_GRPS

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
    state_indices_stride_b = T.dynamic("state_indices_stride_b")
    z_stride = T.dynamic("z_stride")

    q_shape = (batch, seq_len, qk_head, _DIM_K)
    k_shape = (batch, seq_len, qk_head, _DIM_K)
    v_shape = (batch, seq_len, head, _DIM_V)
    gate_shape = (batch, seq_len, head)
    state_indices_shape = (batch,)
    ckpt_indices_shape = (batch, seq_len)
    tokens = batch * seq_len

    q_strides = (q_stride_b, q_stride_t, q_stride_h, q_stride_k)
    k_strides = (k_stride_b, k_stride_t, k_stride_h, k_stride_k)
    v_strides = (v_stride_b, v_stride_t, v_stride_h, v_stride_v)
    a_strides = (a_stride_b, a_stride_t, a_stride_h)
    b_strides = (b_stride_b, b_stride_t, b_stride_h)
    state_indices_strides = (state_indices_stride_b,)
    state_strides = (state_stride_b, _DIM_V * _DIM_K, _DIM_K, 1)

    jit_pass_configs = _make_jit_pass_configs(tilelang, disable_index_type_promotion=True)
    _run_recurrence = _define_shared_recurrence_macro(
        T=T,
        gdn_mtp=gdn_mtp,
        seq_len=seq_len,
        tile_v=tile_v,
        ilp_rows=ilp_rows,
        pool_size=pool_size,
        qkv_dtype=qkv_dtype,
        output_dtype=output_dtype,
        state_storage_dtype=state_storage_dtype,
        accum_dtype=accum_dtype,
        vec_size=vec_size,
        rows_per_group=rows_per_group,
        rows_per_state_tile=rows_per_state_tile,
    )

    if fp8:

        @tilelang.jit(pass_configs=jit_pass_configs, compile_flags=_COMPILE_FLAGS)
        def _factory_fp8():
            @T.prim_func
            def gdn_mtp_ckpt_norm_fp8(
                q: T.StridedTensor(q_shape, q_strides, qkv_dtype),
                k: T.StridedTensor(k_shape, k_strides, qkv_dtype),
                v: T.StridedTensor(v_shape, v_strides, qkv_dtype),
                A_log: T.Tensor([head], gate_vec_dtype),
                a: T.StridedTensor(gate_shape, a_strides, gate_batch_dtype),
                dt_bias: T.Tensor([head], dt_bias_vec_dtype),
                b: T.StridedTensor(gate_shape, b_strides, gate_batch_dtype),
                scale_value: T.float32,
                initial_state: T.StridedTensor((pool_size, head, _DIM_V, _DIM_K), state_strides, state_storage_dtype),
                state_indices: T.StridedTensor(state_indices_shape, state_indices_strides, index_dtype),
                checkpoint_state_indices: T.Tensor(ckpt_indices_shape, index_dtype),
                z: T.StridedTensor((tokens, head, _DIM_V), (z_stride, _DIM_V, 1), output_dtype),
                norm_weight: T.Tensor((_DIM_V,), output_dtype),
                eps: T.float32,
                quantized: T.Tensor((tokens, head, _DIM_V), "float8_e4m3fn"),
                scales: T.Tensor((tokens, head), "float32"),
            ):
                with T.Kernel(batch, head, threads=_DEFAULT_THREADS) as (bid, hid):
                    tid = T.get_thread_binding()
                    lane = tid % _WARP_SIZE
                    warp = tid // _WARP_SIZE
                    k_start = lane * vec_size
                    qk_hid = hid // head_group_size
                    state_slot = state_indices[bid]
                    output_shared = T.alloc_shared([seq_len, tile_v], output_dtype)
                    _run_recurrence(
                        q,
                        k,
                        v,
                        A_log,
                        a,
                        dt_bias,
                        b,
                        scale_value,
                        initial_state,
                        checkpoint_state_indices,
                        bid,
                        hid,
                        0,
                        tid,
                        lane,
                        warp,
                        k_start,
                        qk_hid,
                        state_slot,
                        output_shared,
                    )
                    if state_slot >= 0 and state_slot < pool_size:
                        if warp < seq_len:
                            t = warp
                            token = bid * seq_len + t
                            xf = T.alloc_local((4,), "float32")
                            q_vals = T.alloc_local((4,), "float32")
                            sc = T.alloc_local((1,), "float32")
                            for idx in T.unroll(4):
                                xf[idx] = T.cast(output_shared[t, lane * 4 + idx], "float32")
                            _gated_norm_quant_values(xf, z, norm_weight, token, hid, lane, eps, q_vals, sc)
                            if lane == 0:
                                scales[token, hid] = sc[0]
                            for idx in T.unroll(4):
                                quantized[token, hid, lane * 4 + idx] = T.cast(q_vals[idx], "float8_e4m3fn")
                    else:
                        if warp < seq_len:
                            token = bid * seq_len + warp
                            if lane == 0:
                                scales[token, hid] = 1e-10
                            for idx in T.unroll(4):
                                quantized[token, hid, lane * 4 + idx] = T.cast(0.0, "float8_e4m3fn")

            return gdn_mtp_ckpt_norm_fp8

        return _factory_fp8()

    @tilelang.jit(pass_configs=jit_pass_configs, compile_flags=_COMPILE_FLAGS)
    def _factory_bf16():
        @T.prim_func
        def gdn_mtp_ckpt_norm_bf16(
            q: T.StridedTensor(q_shape, q_strides, qkv_dtype),
            k: T.StridedTensor(k_shape, k_strides, qkv_dtype),
            v: T.StridedTensor(v_shape, v_strides, qkv_dtype),
            A_log: T.Tensor([head], gate_vec_dtype),
            a: T.StridedTensor(gate_shape, a_strides, gate_batch_dtype),
            dt_bias: T.Tensor([head], dt_bias_vec_dtype),
            b: T.StridedTensor(gate_shape, b_strides, gate_batch_dtype),
            scale_value: T.float32,
            initial_state: T.StridedTensor((pool_size, head, _DIM_V, _DIM_K), state_strides, state_storage_dtype),
            state_indices: T.StridedTensor(state_indices_shape, state_indices_strides, index_dtype),
            checkpoint_state_indices: T.Tensor(ckpt_indices_shape, index_dtype),
            z: T.StridedTensor((tokens, head, _DIM_V), (z_stride, _DIM_V, 1), output_dtype),
            norm_weight: T.Tensor((_DIM_V,), output_dtype),
            eps: T.float32,
            out: T.Tensor((tokens, head, _DIM_V), output_dtype),
        ):
            with T.Kernel(batch, head, threads=_DEFAULT_THREADS) as (bid, hid):
                tid = T.get_thread_binding()
                lane = tid % _WARP_SIZE
                warp = tid // _WARP_SIZE
                k_start = lane * vec_size
                qk_hid = hid // head_group_size
                state_slot = state_indices[bid]
                output_shared = T.alloc_shared([seq_len, tile_v], output_dtype)
                _run_recurrence(
                    q,
                    k,
                    v,
                    A_log,
                    a,
                    dt_bias,
                    b,
                    scale_value,
                    initial_state,
                    checkpoint_state_indices,
                    bid,
                    hid,
                    0,
                    tid,
                    lane,
                    warp,
                    k_start,
                    qk_hid,
                    state_slot,
                    output_shared,
                )
                if state_slot >= 0 and state_slot < pool_size:
                    if warp < seq_len:
                        t = warp
                        token = bid * seq_len + t
                        xf = T.alloc_local((4,), "float32")
                        vals = T.alloc_local((4,), "float32")
                        for idx in T.unroll(4):
                            xf[idx] = T.cast(output_shared[t, lane * 4 + idx], "float32")
                        _gated_norm_values(xf, z, norm_weight, token, hid, lane, eps, vals)
                        for idx in T.unroll(4):
                            out[token, hid, lane * 4 + idx] = T.cast(vals[idx], output_dtype)
                else:
                    if warp < seq_len:
                        token = bid * seq_len + warp
                        for idx in T.unroll(4):
                            out[token, hid, lane * 4 + idx] = T.cast(0.0, output_dtype)

        return gdn_mtp_ckpt_norm_bf16

    return _factory_bf16()


@lru_cache(maxsize=8)
def gdn_mtp_ckpt_norm_bf16_kernel(seq_len: int, qk_head: int, head: int) -> Any:
    """Compile the fused tile_v=128 GDN MTP checkpoint + BF16 gated RMSNorm kernel."""
    return _build_fused_ckpt_norm_kernel(seq_len, qk_head, head, fp8=False)


@lru_cache(maxsize=8)
def gdn_mtp_ckpt_norm_fp8_kernel(seq_len: int, qk_head: int, head: int) -> Any:
    """Compile the fused tile_v=128 GDN MTP checkpoint + FP8 gated RMSNorm kernel."""
    return _build_fused_ckpt_norm_kernel(seq_len, qk_head, head, fp8=True)
