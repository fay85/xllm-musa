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

"""Build and verify TileLang GDN prefill kernels with zero-spill 2-phase inline checkpointing.

Produces AOT TVM-FFI shared libraries:
  - mate_gdn_prefill_full_strided_ckpt_hq16_hv48_bf16.so
  - mate_gdn_prefill_full_strided_mask_ckpt_hq16_hv48_bf16.so

ABI (14 arguments):
  0..11: identical to mate_gdn_prefill_full_strided[_mask]_hq16_hv48_bf16
  12:    h_ckpt  [1, H, DV, DK] contiguous fp32 tensor
  13:    ckpt_chunk_idx  int32 scalar (0-based chunk index after which h_fragment is
                         stored to h_ckpt; < 0 or >= num_iters disables checkpoint write)
"""

import argparse
import os
import sys
import time

import tilelang
import tilelang.language as T
import torch
from mate.utils import cosize

PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: False,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False,
    tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
    tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
}

COMPILE_FLAGS = [
    "-Od3",
    "-fno-signed-zeros",
    "-fmusa-flush-denormals-to-zero",
    "-mllvm",
    "-mtgpu-if-convert=1",
    "-mllvm",
    "-misched=mtgpu-max-ilp",
    "-mllvm",
    "-mtgpu-tiny-offset-hint=1",
    "-mllvm",
    "-mtgpu-enable-postra-sched=0",
    "-mllvm",
    "-misched-recompute-slotindex=1",
    "-mllvm",
    "-mtgpu-combine-fop-instr=1",
]


def build_gdn_prefill_2phase_ckpt_prim_func(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    scale,
    accum_dtype="float32",
    qkva_dtype="bfloat16",
    g_dtype="float32",
    b_dtype="float32",
    h0_dtype="float32",
    ht_dtype="float32",
    o_dtype="bfloat16",
    seqlen_dtype="int32",
    use_initial_state=True,
    store_final_state=True,
    is_varlen=False,
    is_log_space=True,
    contiguous_states=False,
    dense_state_blocks=False,
    use_state_indices=False,
    use_initial_state_mask=False,
    state_indices_dtype=None,
):
    batch_size = T.dynamic("batch_size")
    use_state_metadata = use_state_indices or use_initial_state_mask
    num_tokens = T.dynamic("num_tokens")
    raw_batch_size = T.dynamic("raw_batch_size")
    block_S = chunk_size
    assert DV == 128, "gdn_prefill tilelang kernel currently supports DV=128 only"

    if is_varlen:
        q_shape = (1, num_tokens, Hg, DK)
        k_shape = (1, num_tokens, Hg, DK)
        v_shape = (1, num_tokens, H, DV)
        o_shape = (1, num_tokens, H, DV)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H)
        b_shape = (1, num_tokens, H)
    else:
        q_shape = (batch_size, num_tokens, Hg, DK)
        k_shape = (batch_size, num_tokens, Hg, DK)
        v_shape = (batch_size, num_tokens, H, DV)
        o_shape = (batch_size, num_tokens, H, DV)
        a_shape = (batch_size, num_tokens, H, chunk_size)
        g_shape = (batch_size, num_tokens, H)
        b_shape = (batch_size, num_tokens, H)
    h0_shape = (raw_batch_size if is_varlen else batch_size, H, DK, DV)
    ht_shape = (raw_batch_size, H, DK, DV)
    if use_state_indices:
        h0_shape = (T.dynamic("h0_pool_size"), H, DK, DV)
        ht_shape = (T.dynamic("ht_pool_size"), H, DK, DV)
    seqlens_shape = (raw_batch_size + 1,) if is_varlen else (batch_size + 1,)
    state_batch_size = raw_batch_size if is_varlen else batch_size
    indices_shape = (state_batch_size,) if use_state_indices else seqlens_shape
    mask_shape = (state_batch_size,) if use_initial_state_mask else seqlens_shape
    indices_strides = (T.dynamic("indices_stride", "int64"),) if use_state_indices else (1,)
    mask_strides = (T.dynamic("mask_stride", "int64"),) if use_initial_state_mask else (1,)
    indices_dtype = state_indices_dtype if use_state_indices else seqlen_dtype
    mask_dtype = "bool" if use_initial_state_mask else seqlen_dtype

    q_stride_b = T.dynamic("q_stride_b")
    q_stride_t = T.dynamic("q_stride_t")
    q_stride_h = T.dynamic("q_stride_h")
    k_stride_b = T.dynamic("k_stride_b")
    k_stride_t = T.dynamic("k_stride_t")
    k_stride_h = T.dynamic("k_stride_h")
    v_stride_b = T.dynamic("v_stride_b")
    v_stride_t = T.dynamic("v_stride_t")
    v_stride_h = T.dynamic("v_stride_h")
    q_strides = (q_stride_b, q_stride_t, q_stride_h, 1)
    k_strides = (k_stride_b, k_stride_t, k_stride_h, 1)
    v_strides = (v_stride_b, v_stride_t, v_stride_h, 1)
    dense_state_strides = (H * DK * DV, DK * DV, DV, 1)
    h0_strides = (
        dense_state_strides
        if contiguous_states
        else (
            (T.dynamic("h0_stride_0", "int64"), *dense_state_strides[1:])
            if dense_state_blocks
            else tuple(T.dynamic(f"h0_stride_{i}", "int64") for i in range(4))
        )
    )
    ht_strides = (
        dense_state_strides
        if contiguous_states
        else (
            (T.dynamic("ht_stride_0", "int64"), *dense_state_strides[1:])
            if dense_state_blocks
            else tuple(T.dynamic(f"ht_stride_{i}", "int64") for i in range(4))
        )
    )
    h_ckpt_shape = (1, H, DK, DV)

    @T.macro
    def producer_phase(i):
        return T.bitwise_xor((i // 2) % 2, 1)

    @T.macro
    def consumer_phase(i):
        return (i // 2) % 2

    @T.macro
    def perm_dv(i):
        stride = DV // 8
        return (i % 8) * stride + (i // 8)

    @T.macro
    def inv_perm_dv(i):
        stride = DV // 8
        return (i % stride) * 8 + (i // stride)

    @T.macro
    def ws25_step(
        iter_idx,
        batch_idx,
        seq_start_idx,
        seq_end_idx,
        bhg,
        tx,
        k,
        q_shared,
        k_shared,
        scaled_k_shared,
        pa_shared,
        g_shared,
        b_shared,
        h_shared,
        vd_shared,
        g_exp_shared,
        g_exp_rev_shared,
        h_fragment,
        p_fragment,
        g_fragment,
        q_is_ready,
        q_is_free,
        k_is_ready,
        k_is_free,
        gb_is_ready,
        gb_is_free,
        a_is_ready,
        inv_is_ready,
        inv_is_free,
        p_is_ready,
        scaled_k_is_ready,
        vd_is_ready,
        vd_is_free,
        h_is_ready,
        h_is_free,
    ):
        valid_seqs = T.min(seq_end_idx - seq_start_idx - iter_idx * block_S, block_S)
        T.barrier_wait(h_is_free, T.bitwise_xor(iter_idx % 2, 1))
        for j_k, j_v in T.Parallel(DK, DV):
            h_shared[j_k, j_v] = h_fragment[j_k, j_v]
        T.lma_wait()
        T.sync_threads(2, 512)
        T.barrier_arrive(h_is_ready)

        T.barrier_wait(q_is_ready[iter_idx % 2], consumer_phase(iter_idx))
        T.barrier_wait(k_is_ready[iter_idx % 2], consumer_phase(iter_idx))
        T.gemm(
            q_shared[iter_idx % 2, :, :],
            k_shared[iter_idx % 2, :, :],
            p_fragment,
            transpose_B=True,
            clear_accum=True,
            wg_wait=-1,
        )
        T.warpgroup_commit_batch()

        load_left = seq_start_idx + iter_idx * block_S
        load_right = load_left + block_S
        if tx == 256:
            T.tma_copy(
                k[batch_idx, load_left:load_right, bhg, 0:DK],
                scaled_k_shared,
                barrier=scaled_k_is_ready,
            )
        T.barrier_arrive(scaled_k_is_ready)

        T.barrier_wait(gb_is_ready[iter_idx % 2], consumer_phase(iter_idx))
        for j_s, j_t in T.Parallel(block_S, block_S):
            g_fragment[j_s, j_t] = g_shared[iter_idx % 2, j_s] - g_shared[iter_idx % 2, j_t]
        for j_s, j_t in T.Parallel(block_S, block_S):
            g_fragment[j_s, j_t] = T.if_then_else(
                j_t <= j_s,
                T.if_then_else(
                    g_fragment[j_s, j_t] <= 0.0,
                    g_fragment[j_s, j_t],
                    T.if_then_else(g_fragment[j_s, j_t] < 1.0, 0.0, -float("inf")),
                ),
                -float("inf"),
            )
        for j_s, j_t in T.Parallel(block_S, block_S):
            g_fragment[j_s, j_t] = T.exp2(g_fragment[j_s, j_t] * 1.4426950408889634)

        T.barrier_wait(a_is_ready[iter_idx % 2], consumer_phase(iter_idx))
        for j_s, j_t in T.Parallel(block_S, block_S):
            pa_shared[iter_idx % 2, j_s, j_t] = (
                g_fragment[j_s, j_t] * pa_shared[iter_idx % 2, j_s, j_t] * b_shared[iter_idx % 2, j_t]
            )
        T.lma_wait()
        T.barrier_arrive(inv_is_ready[iter_idx % 2])
        T.barrier_wait(scaled_k_is_ready, iter_idx % 2)
        for j_s, j_k in T.Parallel(block_S, DK):
            scaled_k_shared[j_s, j_k] *= g_exp_rev_shared[iter_idx % 2, j_s]

        T.warpgroup_wait(0)
        T.barrier_arrive(q_is_free[iter_idx % 2])
        T.barrier_arrive(k_is_free[iter_idx % 2])
        g_last_local = g_exp_shared[iter_idx % 2, valid_seqs - 1]
        for j_k, j_v in T.Parallel(DK, DV):
            h_fragment[j_k, j_v] *= g_last_local
        T.barrier_arrive(gb_is_free[iter_idx % 2])

        T.barrier_wait(inv_is_free[iter_idx % 2], consumer_phase(iter_idx))
        for j_s, j_t in T.Parallel(block_S, block_S):
            pa_shared[iter_idx % 2, j_s, j_t] = g_fragment[j_s, j_t] * p_fragment[j_s, j_t] * scale
        T.lma_wait()
        T.barrier_arrive(p_is_ready[iter_idx % 2])

        T.barrier_wait(vd_is_ready, iter_idx % 2)
        T.lma_wait()
        T.sync_threads(0, 512)
        T.gemm(
            scaled_k_shared,
            vd_shared,
            h_fragment,
            transpose_A=True,
            policy=T.GemmWarpPolicy.FullCol,
            clear_accum=False,
            wg_wait=-1,
        )
        T.warpgroup_commit_batch()
        T.warpgroup_wait(0)
        T.barrier_arrive(vd_is_free)

    @T.prim_func
    def tilelang_fused_chunk_gdn_prefill_ckpt_kernel(
        q: T.StridedTensor(q_shape, q_strides, qkva_dtype),
        k: T.StridedTensor(k_shape, k_strides, qkva_dtype),
        v: T.StridedTensor(v_shape, v_strides, qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        h0: T.StridedTensor(h0_shape, h0_strides, h0_dtype),
        cu_seqlens: T.Tensor(seqlens_shape, dtype=seqlen_dtype),
        o: T.Tensor(o_shape, dtype=o_dtype),
        ht: T.StridedTensor(ht_shape, ht_strides, ht_dtype),
        state_indices: T.StridedTensor(indices_shape, indices_strides, indices_dtype),
        has_initial_state: T.StridedTensor(mask_shape, mask_strides, mask_dtype),
        h_ckpt: T.Tensor(h_ckpt_shape, dtype=ht_dtype),
        ckpt_chunk_idx: T.int32,
    ):
        launch_batch_size = raw_batch_size if is_varlen else batch_size
        with T.Kernel(launch_batch_size * H, threads=1024) as (bbh,):
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")

            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens

            state_slot = T.alloc_var("int64")
            valid_state = T.alloc_var("bool")
            read_initial_state = T.alloc_var("bool")
            if use_state_indices:
                state_slot = T.cast(state_indices[bb], "int64")
                valid_state = state_slot >= 0
                state_slot = T.max(state_slot, 0)
            else:
                state_slot = T.cast(bb, "int64")
                valid_state = True
            read_initial_state = False
            if use_initial_state:
                read_initial_state = valid_state
                if use_initial_state_mask:
                    read_initial_state = valid_state and has_initial_state[bb]

            seq_len = T.alloc_var("int32")
            seq_len = seq_end_idx - seq_start_idx
            num_iters = T.alloc_var("int32")
            num_iters = T.ceildiv(seq_len, block_S)

            q_shared = T.alloc_shared((2, block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((2, block_S, DK), dtype=qkva_dtype)
            scaled_k_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((block_S, DV), dtype=qkva_dtype)
            pa_shared = T.alloc_shared((2, block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")
            b_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")

            h_shared = T.alloc_shared((DK, DV), dtype=qkva_dtype)
            vd_shared = T.alloc_shared((block_S, DV), dtype=qkva_dtype)
            g_exp_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")
            g_exp_rev_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")
            h_fragment = T.alloc_fragment((DK, DV), dtype=accum_dtype)
            o_fragment = T.alloc_fragment((block_S, DV), dtype=accum_dtype)
            uv_fragment = T.alloc_fragment((block_S, DV), dtype=accum_dtype)
            p_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            g_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)

            q_is_ready = T.alloc_barrier(arrive_count=[32] * 2)
            q_is_free = T.alloc_barrier(arrive_count=[640] * 2)
            k_is_ready = T.alloc_barrier(arrive_count=[32] * 2)
            k_is_free = T.alloc_barrier(arrive_count=[640] * 2)
            gb_is_ready = T.alloc_barrier(arrive_count=[64] * 2)
            gb_is_free = T.alloc_barrier(arrive_count=[768] * 2)
            v_is_ready = T.alloc_barrier(arrive_count=32)
            v_is_free = T.alloc_barrier(arrive_count=128)

            a_is_ready = T.alloc_barrier(arrive_count=[32] * 2)
            a_is_free = T.alloc_barrier(arrive_count=[128] * 2)
            inv_is_ready = T.alloc_barrier(arrive_count=[512] * 2)
            inv_is_free = T.alloc_barrier(arrive_count=[128] * 2)
            p_is_ready = T.alloc_barrier(arrive_count=[512] * 2)
            scaled_k_is_ready = T.alloc_barrier(arrive_count=512)
            vd_is_ready = T.alloc_barrier(arrive_count=128)
            vd_is_free = T.alloc_barrier(arrive_count=512)
            h_is_ready = T.alloc_barrier(arrive_count=512)
            h_is_free = T.alloc_barrier(arrive_count=256)

            b_bytes = 4 if b_dtype in (torch.float32, "float32") else 2
            b_robust_desc = T.make_robust_desc(
                T.address_of(b[batch_idx, seq_start_idx, 0]),
                cosize((seq_end_idx - seq_start_idx, H)) * b_bytes,
            )

            tx = T.get_thread_binding()

            with T.ws(0):
                w_local = T.alloc_local([4], accum_dtype)
                for i_s in T.serial(num_iters):
                    T.barrier_wait(h_is_ready, i_s % 2)
                    T.barrier_wait(k_is_ready[i_s % 2], consumer_phase(i_s))
                    T.gemm(
                        k_shared[i_s % 2, :, :],
                        h_shared,
                        uv_fragment,
                        clear_accum=True,
                        wg_wait=-1,
                    )
                    T.warpgroup_commit_batch()

                    T.barrier_wait(gb_is_ready[i_s % 2], consumer_phase(i_s))
                    T.barrier_wait(v_is_ready, i_s % 2)
                    T.warpgroup_wait(0)
                    T.barrier_arrive(k_is_free[i_s % 2])
                    T.barrier_arrive(h_is_free)

                    ldg_tx = tx % 8
                    ldg_ty = tx // 8
                    for j_r in T.unroll(block_S // 16):
                        for j_p in T.unroll(2):
                            for j_q in T.unroll(2):
                                for j_u in T.vectorized(4):
                                    j_s = j_r * 16 + ldg_ty
                                    w_local[j_u] = v_shared[
                                        j_s,
                                        ldg_tx * 8 + j_p * 64 + j_q * 4 + j_u,
                                    ]
                                for j_u in T.vectorized(4):
                                    j_s = j_r * 16 + ldg_ty
                                    j_v = ((j_q * 4 + j_u) * 2 + j_p) * 8 + ldg_tx
                                    w_local[j_u] -= g_exp_shared[i_s % 2, j_s] * uv_fragment[j_s, j_v]
                                for j_u in T.vectorized(4):
                                    j_s = j_r * 16 + ldg_ty
                                    v_shared[j_s, ldg_tx * 8 + j_p * 64 + j_q * 4 + j_u] = w_local[j_u]
                    T.barrier_arrive(gb_is_free[i_s % 2])

                    T.barrier_wait(inv_is_ready[i_s % 2], consumer_phase(i_s))
                    T.lma_wait()
                    T.gemm(
                        pa_shared[i_s % 2, :, :],
                        v_shared,
                        uv_fragment,
                        clear_accum=True,
                        wg_wait=-1,
                    )
                    T.warpgroup_commit_batch()

                    T.warpgroup_wait(0)
                    T.barrier_arrive(inv_is_free[i_s % 2])
                    T.barrier_wait(vd_is_free, T.bitwise_xor(i_s % 2, 1))
                    for j_s, j_v in T.Parallel(block_S, DV):
                        v_shared[j_s, perm_dv(j_v)] = uv_fragment[j_s, j_v]
                        vd_shared[j_s, perm_dv(j_v)] = uv_fragment[j_s, j_v]
                    T.lma_wait()
                    T.barrier_arrive(vd_is_ready)

            with T.ws(1):
                for i_s in T.serial(num_iters):
                    store_left = seq_start_idx + i_s * block_S
                    valid_seqs = T.min(seq_end_idx - store_left, block_S)

                    T.barrier_wait(q_is_ready[i_s % 2], consumer_phase(i_s))
                    T.barrier_wait(h_is_ready, i_s % 2)
                    T.gemm(
                        q_shared[i_s % 2, :, :],
                        h_shared,
                        o_fragment,
                        clear_accum=True,
                        wg_wait=-1,
                    )
                    T.warpgroup_commit_batch()

                    T.warpgroup_wait(0)
                    T.barrier_arrive(q_is_free[i_s % 2])
                    T.barrier_arrive(h_is_free)

                    T.barrier_wait(gb_is_ready[i_s % 2], consumer_phase(i_s))
                    for j_s, j_v in T.Parallel(block_S, DV):
                        o_fragment[j_s, j_v] *= g_exp_shared[i_s % 2, j_s] * scale
                    T.barrier_arrive(gb_is_free[i_s % 2])

                    T.barrier_wait(p_is_ready[i_s % 2], consumer_phase(i_s))
                    T.barrier_wait(vd_is_ready, i_s % 2)
                    T.gemm(
                        pa_shared[i_s % 2, :, :],
                        v_shared,
                        o_fragment,
                        clear_accum=False,
                        wg_wait=-1,
                    )
                    T.warpgroup_commit_batch()
                    T.warpgroup_wait(0)
                    T.barrier_arrive(a_is_free[i_s % 2])
                    T.barrier_arrive(v_is_free)
                    for j_s, j_v in T.Parallel(block_S, DV):
                        if j_s < valid_seqs:
                            o[batch_idx, store_left + j_s, bh, inv_perm_dv(j_v)] = (
                                T.if_then_else(valid_state, o_fragment[j_s, j_v], 0.0)
                                if use_state_indices
                                else o_fragment[j_s, j_v]
                            )

            with T.ws(2, 3, 4, 5):
                if read_initial_state if use_state_metadata else use_initial_state:
                    for j_k, j_v in T.Parallel(DV, DK):
                        h_fragment[j_k, j_v] = h0[
                            state_slot if use_state_indices else T.cast(bb, "int64"),
                            bh,
                            inv_perm_dv(j_v),
                            j_k,
                        ]
                else:
                    for j_k, j_v in T.Parallel(DK, DV):
                        h_fragment[j_k, j_v] = 0.0

                # Two-phase sequential loop keeps h_ckpt outside hot loops (zero register spill).
                split_iter = T.alloc_var("int32")
                split_iter = T.if_then_else(
                    (ckpt_chunk_idx >= 0) and (ckpt_chunk_idx < num_iters),
                    ckpt_chunk_idx + 1,
                    num_iters,
                )

                # Phase 1: chunks [0, split_iter)
                for i_s in T.serial(split_iter):
                    ws25_step(
                        i_s,
                        batch_idx,
                        seq_start_idx,
                        seq_end_idx,
                        bhg,
                        tx,
                        k,
                        q_shared,
                        k_shared,
                        scaled_k_shared,
                        pa_shared,
                        g_shared,
                        b_shared,
                        h_shared,
                        vd_shared,
                        g_exp_shared,
                        g_exp_rev_shared,
                        h_fragment,
                        p_fragment,
                        g_fragment,
                        q_is_ready,
                        q_is_free,
                        k_is_ready,
                        k_is_free,
                        gb_is_ready,
                        gb_is_free,
                        a_is_ready,
                        inv_is_ready,
                        inv_is_free,
                        p_is_ready,
                        scaled_k_is_ready,
                        vd_is_ready,
                        vd_is_free,
                        h_is_ready,
                        h_is_free,
                    )

                # Store interior checkpoint state after chunk ckpt_chunk_idx
                if (ckpt_chunk_idx >= 0) and (ckpt_chunk_idx < num_iters):
                    for j_k, j_v in T.Parallel(DV, DK):
                        h_ckpt[0, bh, inv_perm_dv(j_v), j_k] = h_fragment[j_k, j_v]
                    # Phase 2: remaining chunks [split_iter, num_iters)
                    for i_s_rem in T.serial(num_iters - split_iter):
                        i_s2 = split_iter + i_s_rem
                        ws25_step(
                            i_s2,
                            batch_idx,
                            seq_start_idx,
                            seq_end_idx,
                            bhg,
                            tx,
                            k,
                            q_shared,
                            k_shared,
                            scaled_k_shared,
                            pa_shared,
                            g_shared,
                            b_shared,
                            h_shared,
                            vd_shared,
                            g_exp_shared,
                            g_exp_rev_shared,
                            h_fragment,
                            p_fragment,
                            g_fragment,
                            q_is_ready,
                            q_is_free,
                            k_is_ready,
                            k_is_free,
                            gb_is_ready,
                            gb_is_free,
                            a_is_ready,
                            inv_is_ready,
                            inv_is_free,
                            p_is_ready,
                            scaled_k_is_ready,
                            vd_is_ready,
                            vd_is_free,
                            h_is_ready,
                            h_is_free,
                        )

                # Store final S
                if store_final_state:
                    if valid_state if use_state_indices else True:
                        for j_k, j_v in T.Parallel(DV, DK):
                            ht[
                                state_slot if use_state_indices else T.cast(bb, "int64"),
                                bh,
                                inv_perm_dv(j_v),
                                j_k,
                            ] = h_fragment[j_k, j_v]

            with T.ws(6):
                if tx < 800:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(q_is_free[i_s % 2], producer_phase(i_s))
                        load_left = seq_start_idx + i_s * block_S
                        load_right = load_left + block_S
                        if tx == 768:
                            T.tma_copy(
                                q[batch_idx, load_left:load_right, bhg, 0:DK],
                                q_shared[i_s % 2, :, :],
                                barrier=q_is_ready[i_s % 2],
                            )
                        T.barrier_arrive(q_is_ready[i_s % 2])
                elif tx < 832:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(k_is_free[i_s % 2], producer_phase(i_s))
                        load_left = seq_start_idx + i_s * block_S
                        load_right = load_left + block_S
                        if tx == 800:
                            T.tma_copy(
                                k[batch_idx, load_left:load_right, bhg, 0:DK],
                                k_shared[i_s % 2, :, :],
                                barrier=k_is_ready[i_s % 2],
                            )
                        T.barrier_arrive(k_is_ready[i_s % 2])
                elif tx < 864:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(a_is_free[i_s % 2], producer_phase(i_s))
                        load_left = seq_start_idx + i_s * block_S
                        load_right = load_left + block_S
                        if tx == 832:
                            T.tma_copy(
                                a[batch_idx, load_left:load_right, bh, 0:block_S],
                                pa_shared[i_s % 2, :, :],
                                barrier=a_is_ready[i_s % 2],
                            )
                        T.barrier_arrive(a_is_ready[i_s % 2])
                elif tx < 896:
                    for i_s in T.serial(num_iters):
                        load_left = seq_start_idx + i_s * block_S
                        load_right = load_left + block_S
                        T.barrier_wait(v_is_free, T.bitwise_xor(i_s % 2, 1))
                        if tx == 864:
                            T.tma_copy(
                                v[batch_idx, load_left:load_right, bh, :],
                                v_shared,
                                barrier=v_is_ready,
                            )
                        T.barrier_arrive(v_is_ready)

            with T.ws(7):
                if tx < 960:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(gb_is_free[i_s % 2], producer_phase(i_s))
                        load_left = seq_start_idx + i_s * block_S
                        load_right = load_left + block_S
                        valid_seqs = T.min(seq_end_idx - seq_start_idx - i_s * block_S, block_S)
                        T.copy(
                            b[batch_idx, load_left:load_right, bh],
                            b_shared[i_s % 2, :],
                            force_async_copy=True,
                            src_robust_desc=b_robust_desc,
                        )
                        T.ptx_commit_group()
                        T.ptx_wait_group(0)
                        T.sync_threads(1, 64)
                        gb_lane = tx - 896
                        gb_lane_in_warp = gb_lane % 32
                        g_prefix = T.alloc_var(accum_dtype)
                        g_peer = T.alloc_var(accum_dtype)
                        if is_log_space:
                            g_prefix = T.if_then_else(
                                gb_lane < valid_seqs,
                                g[batch_idx, load_left + gb_lane, bh],
                                -float("inf"),
                            )
                        else:
                            g_prefix = T.log(
                                T.if_then_else(
                                    gb_lane < valid_seqs,
                                    g[batch_idx, load_left + gb_lane, bh],
                                    1e-43,
                                )
                            )
                        for j_shift in T.unroll(5):
                            j_offset = 1 << j_shift
                            g_peer = T.shfl_up(g_prefix, j_offset)
                            if gb_lane_in_warp >= j_offset:
                                g_prefix += g_peer
                        g_shared[i_s % 2, gb_lane] = g_prefix
                        T.lma_wait()
                        T.sync_threads(1, 64)
                        if gb_lane >= 32:
                            g_prefix += g_shared[i_s % 2, 31]
                            g_shared[i_s % 2, gb_lane] = g_prefix
                        T.lma_wait()
                        T.sync_threads(1, 64)
                        for j_s in T.Parallel(block_S):
                            g_exp_rev_shared[i_s % 2, j_s] = g_shared[i_s % 2, valid_seqs - 1] - g_shared[i_s % 2, j_s]
                        for j_s in T.Parallel(block_S):
                            g_exp_rev_shared[i_s % 2, j_s] = T.if_then_else(
                                g_exp_rev_shared[i_s % 2, j_s] <= 0,
                                g_exp_rev_shared[i_s % 2, j_s],
                                T.if_then_else(
                                    g_exp_rev_shared[i_s % 2, j_s] < 1.0,
                                    0.0,
                                    float("-inf"),
                                ),
                            )
                        for j_s in T.Parallel(block_S):
                            g_exp_rev_shared[i_s % 2, j_s] = T.exp2(g_exp_rev_shared[i_s % 2, j_s] * 1.4426950408889634)
                            g_exp_shared[i_s % 2, j_s] = T.exp2(g_shared[i_s % 2, j_s] * 1.4426950408889634)
                        T.lma_wait()
                        T.barrier_arrive(gb_is_ready[i_s % 2])

    def _symbol_part(value):
        return str(value).replace("torch.", "").replace(".", "p").replace("-", "m").replace(" ", "_")

    symbol = (
        "tilelang_fused_chunk_gdn_prefill_kernel"
        f"_h{H}_hg{Hg}_dk{DK}_dv{DV}_cs{chunk_size}"
        f"_s{_symbol_part(scale)}"
        f"_q{_symbol_part(qkva_dtype)}"
        f"_g{_symbol_part(g_dtype)}"
        f"_b{_symbol_part(b_dtype)}"
        f"_h0{_symbol_part(h0_dtype)}"
        f"_ht{_symbol_part(ht_dtype)}"
        f"_o{_symbol_part(o_dtype)}"
        f"_seq{_symbol_part(seqlen_dtype)}"
        f"_init{int(use_initial_state)}_final{int(store_final_state)}_var{int(is_varlen)}"
        f"_log{int(is_log_space)}"
        f"_contig{int(contiguous_states)}"
        f"_blocks{int(dense_state_blocks)}"
        f"_idx{int(use_state_indices)}{_symbol_part(indices_dtype) if use_state_indices else ''}"
        f"_mask{int(use_initial_state_mask)}"
        f"_ckpt2p"
    )
    return tilelang_fused_chunk_gdn_prefill_ckpt_kernel.with_attr("global_symbol", symbol)


def compile_and_export(ops_dir: str, use_mask: bool, hq: int = 16, hv: int = 48):
    suffix = "mask_ckpt" if use_mask else "ckpt"
    uri = f"mate_gdn_prefill_full_strided_{suffix}_hq{hq}_hv{hv}_bf16"
    so_dir = os.path.join(ops_dir, uri)
    os.makedirs(so_dir, exist_ok=True)
    so_path = os.path.join(so_dir, f"{uri}.so")
    prim = build_gdn_prefill_2phase_ckpt_prim_func(
        H=hv,
        Hg=hq,
        DK=128,
        DV=128,
        chunk_size=64,
        scale=128**-0.5,
        use_initial_state=True,
        store_final_state=True,
        is_varlen=False,
        is_log_space=True,
        contiguous_states=False,
        dense_state_blocks=False,
        use_state_indices=False,
        use_initial_state_mask=use_mask,
    )
    t0 = time.time()
    kernel = tilelang.compile(
        prim,
        execution_backend="tvm_ffi",
        target="musa",
        pass_configs=PASS_CONFIGS,
        compile_flags=COMPILE_FLAGS,
    )
    kernel.export_library(so_path)
    print(f"Exported {so_path} in {time.time() - t0:.2f}s (size={os.path.getsize(so_path)} bytes)")
    return so_path


def run_verification(ops_dir: str, dev_idx: int, hq: int = 16, hv: int = 48):
    import tvm_ffi

    dev = torch.device(f"musa:{dev_idx}")
    torch.musa.set_device(dev)

    tag = f"hq{hq}_hv{hv}_bf16"
    kkt_fn = tvm_ffi.load_module(
        os.path.join(ops_dir, f"mate_kkt_solve_strided_{tag}", f"mate_kkt_solve_strided_{tag}.so")
    )["main"]
    ref_nomask_fn = tvm_ffi.load_module(
        os.path.join(
            ops_dir,
            f"mate_gdn_prefill_full_strided_{tag}",
            f"mate_gdn_prefill_full_strided_{tag}.so",
        )
    )["main"]
    ref_mask_so = os.path.join(
        ops_dir,
        f"mate_gdn_prefill_full_strided_mask_{tag}",
        f"mate_gdn_prefill_full_strided_mask_{tag}.so",
    )
    ref_mask_fn = tvm_ffi.load_module(ref_mask_so)["main"] if os.path.exists(ref_mask_so) else None
    ckpt_nomask_fn = tvm_ffi.load_module(
        os.path.join(
            ops_dir,
            f"mate_gdn_prefill_full_strided_ckpt_{tag}",
            f"mate_gdn_prefill_full_strided_ckpt_{tag}.so",
        )
    )["main"]
    ckpt_mask_fn = tvm_ffi.load_module(
        os.path.join(
            ops_dir,
            f"mate_gdn_prefill_full_strided_mask_ckpt_{tag}",
            f"mate_gdn_prefill_full_strided_mask_ckpt_{tag}.so",
        )
    )["main"]

    def run_kkt(k, beta):
        T_len = k.shape[1]
        a = torch.empty((1, T_len, hv, 64), dtype=k.dtype, device=dev)
        kkt_fn(k, beta, a, (T_len + 63) // 64)
        return a

    torch.manual_seed(42)

    # Test BOTH even and odd split_iter, mask=True/False, has_init=True/False,
    # partial tail, full-length ckpt, and disabled ckpt=-1.
    cases = [
        (1952, 1920, False, True),  # Rank 1 exact (split_iter=30, even)
        (1952, 1856, False, True),  # split_iter=29 (odd)
        (1952, 64, False, True),  # split_iter=1 (odd)
        (1952, 128, False, True),  # split_iter=2 (even)
        (1952, 0, False, True),  # disabled (ckpt_chunk_idx=-1)
        (2048, 1984, True, True),  # Rank 0 mask=True, has_init=True (split_iter=31, odd)
        (2048, 1024, True, False),  # Rank 0 mask=True, has_init=False (0% cache, split_iter=16, even)
        (96, 64, False, True),  # Small partial tail (split_iter=1, odd)
        (192, 128, True, True),  # split_iter=2 (even), full tail
        (128, 128, False, True),  # ckpt at exact end (split_iter=num_iters=2)
    ]

    for T_len, ckpt_tok, use_mask, has_init_bool in cases:
        q = torch.randn((1, T_len, hq, 128), dtype=torch.bfloat16, device=dev)
        k = torch.randn((1, T_len, hq, 128), dtype=torch.bfloat16, device=dev)
        q = q / (q.float().pow(2).sum(-1, keepdim=True) + 1e-6).sqrt().to(torch.bfloat16)
        k = k / (k.float().pow(2).sum(-1, keepdim=True) + 1e-6).sqrt().to(torch.bfloat16)
        v = torch.randn((1, T_len, hv, 128), dtype=torch.bfloat16, device=dev)
        g = -torch.rand((1, T_len, hv), dtype=torch.float32, device=dev) * 0.1
        beta = torch.rand((1, T_len, hv), dtype=torch.float32, device=dev) * 0.5
        h0 = torch.randn((1, hv, 128, 128), dtype=torch.float32, device=dev) * 0.1
        cu = torch.tensor([0, T_len], dtype=torch.int32, device=dev)
        has_init = torch.tensor([has_init_bool], dtype=torch.bool, device=dev)

        # Reference
        if ckpt_tok > 0 and ckpt_tok < T_len:
            cuts = [ckpt_tok, T_len]
        else:
            cuts = [T_len]
        cur_h = h0.clone()
        ref_outs = []
        h_ckpt_ref = None
        prev = 0
        for idx, nxt in enumerate(cuts):
            q_s = q[:, prev:nxt].contiguous()
            k_s = k[:, prev:nxt].contiguous()
            v_s = v[:, prev:nxt].contiguous()
            g_s = g[:, prev:nxt].contiguous()
            b_s = beta[:, prev:nxt].contiguous()
            a_s = run_kkt(k_s, b_s)
            o_s = torch.empty_like(v_s)
            ht_s = torch.empty((1, hv, 128, 128), dtype=torch.float32, device=dev)
            cu_s = torch.tensor([0, nxt - prev], dtype=torch.int32, device=dev)
            if use_mask and idx == 0:
                if ref_mask_fn is not None:
                    ref_mask_fn(q_s, k_s, v_s, a_s, g_s, b_s, cur_h, cu_s, o_s, ht_s, cu_s, has_init)
                else:
                    h_in = cur_h if has_init_bool else torch.zeros_like(cur_h)
                    ref_nomask_fn(q_s, k_s, v_s, a_s, g_s, b_s, h_in, cu_s, o_s, ht_s, cu_s, cu_s)
            else:
                ref_nomask_fn(q_s, k_s, v_s, a_s, g_s, b_s, cur_h, cu_s, o_s, ht_s, cu_s, cu_s)
            ref_outs.append(o_s)
            cur_h = ht_s
            if nxt == ckpt_tok:
                h_ckpt_ref = ht_s.clone()
            prev = nxt
        o_ref = torch.cat(ref_outs, dim=1)
        ht_ref = cur_h

        # Single-pass 2-phase inline ckpt
        a_full = run_kkt(k, beta)
        o_sp = torch.empty_like(v)
        ht_sp = torch.empty((1, hv, 128, 128), dtype=torch.float32, device=dev)
        h_ckpt_sp = torch.full((1, hv, 128, 128), -123.0, dtype=torch.float32, device=dev)
        ckpt_chunk_idx = (ckpt_tok // 64 - 1) if ckpt_tok > 0 else -1
        fn = ckpt_mask_fn if use_mask else ckpt_nomask_fn
        mask_arg = has_init if use_mask else cu
        fn(q, k, v, a_full, g, beta, h0, cu, o_sp, ht_sp, cu, mask_arg, h_ckpt_sp, ckpt_chunk_idx)
        torch.musa.synchronize()

        err_o = (o_sp.float() - o_ref.float()).abs().max().item()
        err_ht = (ht_sp - ht_ref).abs().max().item()
        if h_ckpt_ref is not None:
            err_ckpt = (h_ckpt_sp - h_ckpt_ref).abs().max().item()
        else:
            # Verify h_ckpt untouched when disabled
            err_ckpt = (h_ckpt_sp + 123.0).abs().max().item()
        print(
            f"[{tag} T={T_len:4d} ckpt_tok={ckpt_tok:4d} idx={ckpt_chunk_idx:2d} "
            f"mask={str(use_mask):5s} init={str(has_init_bool):5s}] "
            f"max_err: o={err_o:.3e}, ht={err_ht:.3e}, h_ckpt={err_ckpt:.3e}"
        )
        assert err_o == 0.0, f"o mismatch: {err_o}"
        assert err_ht == 0.0, f"ht mismatch: {err_ht}"
        assert err_ckpt == 0.0, f"h_ckpt mismatch: {err_ckpt}"

    print(f"ALL 10 VERIFICATION CASES ({tag}) BIT-EXACT (0.000e+00)!")


def parse_args():
    parser = argparse.ArgumentParser(description="Build and verify AOT GDN prefill inline-checkpoint kernels.")
    parser.add_argument("ops_dir", help="Target cached_ops directory for exported .so modules")
    parser.add_argument(
        "dev_idx",
        nargs="?",
        type=int,
        default=0,
        help="MUSA device index for verification (default: 0)",
    )
    parser.add_argument("--hq", type=int, default=16, help="Local Q/K head count (default: 16)")
    parser.add_argument("--hv", type=int, default=48, help="Local V head count (default: 48)")
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Only compile and export .so without running GPU verification",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.hq <= 0 or args.hv <= 0 or args.hv % args.hq != 0:
        raise ValueError(f"Invalid head counts: hq={args.hq}, hv={args.hv} (require hv > 0, hq > 0, hv % hq == 0)")
    compile_and_export(args.ops_dir, use_mask=False, hq=args.hq, hv=args.hv)
    compile_and_export(args.ops_dir, use_mask=True, hq=args.hq, hv=args.hv)
    if not args.skip_verify:
        run_verification(args.ops_dir, args.dev_idx, hq=args.hq, hv=args.hv)
    sys.stdout.flush()
    os._exit(0)
