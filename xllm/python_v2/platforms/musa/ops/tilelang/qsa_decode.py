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

"""MTP-grouped TileLang SQMMA QSA sparse decode attention for MTT S5000."""

from functools import lru_cache

import tilelang
import tilelang.language as T
import torch

_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: False,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: False,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
}

_LOG2E = 1.4426950408889634
_SPLITS = 16


@lru_cache(maxsize=16)
def _build_qsa_decode_grouped_stage1(group_q: int, kv_heads: int):
    bm, bk, dim, threads = 32, 64, 256, 256
    gqa_group_size = 8
    active_h = group_q * gqa_group_size
    io_heads = kv_heads * gqa_group_size
    blocks_per_tile = bk // 4
    scale_log2e = (dim**-0.5) * _LOG2E

    @tilelang.jit(pass_configs=_PASS_CONFIGS)
    def _factory():
        groups = T.dynamic("groups")
        num_slots = T.dynamic("num_slots")
        max_blocks = T.dynamic("max_blocks")
        splits = _SPLITS

        @T.prim_func
        def _kernel(
            q: T.Tensor((groups * group_q, io_heads, dim), "bfloat16"),
            k: T.Tensor((num_slots, kv_heads, dim), "bfloat16"),
            v: T.Tensor((num_slots, kv_heads, dim), "bfloat16"),
            union_blocks: T.Tensor((groups, max_blocks), T.int32),
            union_masks: T.Tensor((groups, max_blocks), T.int32),
            active_tiles: T.Tensor((groups,), T.int32),
            partial_out: T.Tensor((groups * group_q, io_heads, splits, dim), "float32"),
            partial_stats: T.Tensor((groups * group_q, io_heads, splits, 2), "float32"),
        ) -> None:
            with T.Kernel(groups * kv_heads, splits, threads=threads) as (gk, sp):
                tid = T.get_thread_binding()
                grp = gk // kv_heads
                kv_h = gk % kv_heads
                r_base = grp * group_q
                qh_base = kv_h * gqa_group_size

                n_tiles = active_tiles[grp]
                base_t = n_tiles // splits
                rem_t = n_tiles % splits
                # Later proposals append descriptors to the union. Assign tiles
                # round-robin so they cannot repartition an earlier query's
                # softmax reduction when the union grows.
                t_count = base_t + T.if_then_else(sp < rem_t, 1, 0)

                q_s = T.alloc_shared((bm, dim), "bfloat16")
                k_s = T.alloc_shared((bk, dim), "bfloat16")
                v_s = T.alloc_shared((bk, dim), "bfloat16")
                p_s = T.alloc_shared((bm, bk), "bfloat16")
                slot_s = T.alloc_shared((bk,), T.int32)
                mask_s = T.alloc_shared((bk,), T.int32)

                block_s = T.alloc_shared((threads,), T.int32)
                membership_s = T.alloc_shared((threads,), T.int32)
                for index in T.Parallel(threads):
                    block_index = (sp + index // blocks_per_tile * splits) * blocks_per_tile + index % blocks_per_tile
                    if index < t_count * blocks_per_tile:
                        block_s[index] = union_blocks[grp, block_index]
                        membership_s[index] = union_masks[grp, block_index]

                scores = T.alloc_fragment((bm, bk), "float32")
                acc_o = T.alloc_fragment((bm, dim), "float32")
                m_cur = T.alloc_fragment((bm,), "float32")
                m_prev = T.alloc_fragment((bm,), "float32")
                s_scale = T.alloc_fragment((bm,), "float32")
                s_sum = T.alloc_fragment((bm,), "float32")
                l_acc = T.alloc_fragment((bm,), "float32")

                for i, d in T.Parallel(bm, dim):
                    active_q = i < active_h
                    q_s[i, d] = T.if_then_else(
                        active_q,
                        q[r_base + i // gqa_group_size, qh_base + i % gqa_group_size, d],
                        T.cast(0, "bfloat16"),
                    )

                T.clear(acc_o)
                T.clear(l_acc)
                T.fill(m_cur, -1.0e20)

                for tile in T.serial(t_count):
                    tile_base = tile * blocks_per_tile
                    for n in T.Parallel(bk):
                        b_idx = tile_base + (n // 4)
                        sub_r = n & 3
                        desc = block_s[b_idx]
                        bmask = membership_s[b_idx]
                        tok = (desc & -4) + sub_r
                        valid = (tok >= 0) and (tok <= desc) and (bmask != 0) and (tok < num_slots)
                        slot_s[n] = T.if_then_else(valid, tok, -1)
                        mask_s[n] = T.if_then_else(valid, bmask, 0)

                    # Issue the whole K/V tile before waiting. Auto-lowered
                    # copies otherwise insert a wait after every 16-byte load.
                    for vec_id in T.unroll((bk * 32) // threads):
                        flat_v = vec_id * threads + tid
                        n = flat_v // 32
                        d0 = (flat_v % 32) * 8
                        sl = slot_s[n]
                        safe_slot = T.max(sl, 0)
                        T.assume(safe_slot < num_slots)
                        T.call_extern(
                            "void",
                            "tl::cp_async_gs<16>",
                            T.address_of(k_s[n, d0]),
                            T.address_of(k[safe_slot, kv_h, d0]),
                        )
                        T.call_extern(
                            "void",
                            "tl::cp_async_gs<16>",
                            T.address_of(v_s[n, d0]),
                            T.address_of(v[safe_slot, kv_h, d0]),
                        )
                    T.async_copy_commit_group(0)
                    T.async_copy_wait_group(0)
                    T.lma_wait()

                    # Invalid keys are masked before softmax. Clear their
                    # values explicitly so NaNs cannot enter the PV product.
                    for vec_id in T.unroll((bk * 32) // threads):
                        flat_v = vec_id * threads + tid
                        n = flat_v // 32
                        d0 = (flat_v % 32) * 8
                        if slot_s[n] < 0:
                            for e in T.vectorized(8):
                                v_s[n, d0 + e] = T.cast(0, "bfloat16")
                    T.sync_threads()

                    T.gemm(
                        q_s,
                        k_s,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    for i, n in T.Parallel(bm, bk):
                        r_off = i // gqa_group_size
                        ok = (i < active_h) and (((mask_s[n] >> r_off) & 1) != 0)
                        scores[i, n] = T.if_then_else(ok, scores[i, n], -1.0e30)

                    T.copy(m_cur, m_prev)
                    T.fill(m_cur, -1.0e20)
                    T.reduce_max(scores, m_cur, dim=1, clear=False)
                    for i in T.Parallel(bm):
                        m_cur[i] = T.max(m_cur[i], m_prev[i])
                        s_scale[i] = T.exp2((m_prev[i] - m_cur[i]) * scale_log2e)

                    for i, n in T.Parallel(bm, bk):
                        scores[i, n] = T.exp2((scores[i, n] - m_cur[i]) * scale_log2e)

                    T.clear(s_sum)
                    T.reduce_sum(scores, s_sum, dim=1, clear=True)
                    for i in T.Parallel(bm):
                        l_acc[i] = l_acc[i] * s_scale[i] + s_sum[i]
                    for i, d in T.Parallel(bm, dim):
                        acc_o[i, d] = acc_o[i, d] * s_scale[i]

                    T.copy(scores, p_s)
                    T.gemm(p_s, v_s, acc_o, policy=T.GemmWarpPolicy.FullRow)

                for i in T.Parallel(bm):
                    if i < active_h:
                        partial_stats[
                            r_base + i // gqa_group_size,
                            qh_base + i % gqa_group_size,
                            sp,
                            0,
                        ] = T.if_then_else(l_acc[i] > 0.0, m_cur[i] * scale_log2e, -1.0e20)
                        partial_stats[
                            r_base + i // gqa_group_size,
                            qh_base + i % gqa_group_size,
                            sp,
                            1,
                        ] = l_acc[i]
                for i, d in T.Parallel(bm, dim):
                    if i < active_h:
                        partial_out[
                            r_base + i // gqa_group_size,
                            qh_base + i % gqa_group_size,
                            sp,
                            d,
                        ] = acc_o[i, d]

        return _kernel

    return _factory()


@lru_cache(maxsize=32)
def _compile_qsa_decode_reduce(io_heads: int, dim: int, splits: int):
    @T.macro
    def _merge(
        partial_out: T.Buffer,
        partial_stats: T.Buffer,
        row: T.int32,
        head: T.int32,
        tid: T.int32,
        acc: T.Buffer,
    ) -> None:
        # One warp handles the split statistics. Keep the original split order
        # for both sums so the BF16 rounding before the gate stays identical.
        weights = T.alloc_shared((splits,), "float32")
        sums = T.alloc_shared((splits,), "float32")
        if tid < 32:
            mass = T.if_then_else(tid < splits, partial_stats[row, head, tid, 1], 0.0)
            score = T.if_then_else(mass > 0.0, partial_stats[row, head, tid, 0], -1.0e20)
            maximum = T.alloc_local((1,), "float32")
            maximum[0] = score
            for shift in T.unroll(5):
                maximum[0] = T.max(maximum[0], T.shfl_xor(maximum[0], 16 >> shift))
            if tid < splits:
                weights[tid] = T.if_then_else(mass > 0.0, T.exp2(score - maximum[0]), 0.0)
                sums[tid] = mass

        T.sync_threads(0, 256)
        total = T.alloc_local((1,), "float32")
        total[0] = 0.0
        acc[0] = 0.0
        for s in T.unroll(splits):
            total[0] += sums[s] * weights[s]
            acc[0] += weights[s] * partial_out[row, head, s, tid]
        acc[0] *= T.if_then_else(total[0] > 0.0, 1.0 / total[0], 0.0)

    @tilelang.jit(pass_configs=_PASS_CONFIGS)
    def _factory():
        m = T.dynamic("m")

        @T.prim_func
        def _kernel_gated(
            partial_out: T.Tensor((m, io_heads, splits, dim), "float32"),
            partial_stats: T.Tensor((m, io_heads, splits, 2), "float32"),
            gate: T.Tensor((m, io_heads, dim), "bfloat16"),
            out: T.Tensor((m, io_heads * dim), "bfloat16"),
        ) -> None:
            with T.Kernel(m * io_heads, threads=256) as (bh,):
                tid = T.get_thread_binding()
                row = bh // io_heads
                head = bh % io_heads
                acc = T.alloc_local((1,), "float32")
                _merge(partial_out, partial_stats, row, head, tid, acc)
                o_bf = T.cast(T.cast(acc[0], "bfloat16"), "float32")
                g_val = T.cast(gate[row, head, tid], "float32")
                sig_bf = T.cast(
                    T.cast(1.0 / (1.0 + T.exp2(-g_val * _LOG2E)), "bfloat16"),
                    "float32",
                )
                out[row, head * dim + tid] = T.cast(o_bf * sig_bf, "bfloat16")

        return _kernel_gated

    return _factory()


def qsa_sparse_decode_grouped(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    layout: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    gate: torch.Tensor,
    group_q: int,
) -> torch.Tensor:
    """Share KV loads within a verify request and reduce each row in a fixed split order."""
    rows, heads, dim = query.shape
    if not 1 <= group_q <= 4 or rows % group_q or heads != 8 * keys.size(1) or dim != 256:
        raise ValueError("Grouped QSA requires complete groups of 1 to 4 queries with GQA 8 and head dimension 256")
    if rows == 0 or keys.size(0) == 0:
        return query.new_zeros((rows, heads * dim))
    blocks, masks, tiles = layout
    partial = query.new_empty((rows, heads, _SPLITS, dim), dtype=torch.float32)
    stats = query.new_empty((rows, heads, _SPLITS, 2), dtype=torch.float32)
    stage1 = _build_qsa_decode_grouped_stage1(group_q, keys.size(1))
    stage1(query.contiguous(), keys.contiguous(), values.contiguous(), blocks, masks, tiles, partial, stats)
    out = query.new_empty((rows, heads * dim))
    _compile_qsa_decode_reduce(heads, dim, _SPLITS)(partial, stats, gate.contiguous(), out)
    return out
