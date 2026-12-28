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

from functools import cache, lru_cache

import tilelang
import tilelang.language as T
import torch

from .fused_gated_norm import _PASS_CONFIG


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _store_index_kernel(dim: int, slot_dtype: str, ratio: int, finalize_only: bool) -> object:
    tokens = T.dynamic("tokens")
    slots = T.dynamic("slots")
    stride = T.dynamic("index_key_stride")

    @T.prim_func
    def _kernel(
        indices: T.Tensor((tokens,), slot_dtype),
        keys: T.StridedTensor((tokens, dim), (stride, 1), "bfloat16"),
        cache: T.Tensor((slots, dim), "bfloat16"),
    ) -> None:
        with T.Kernel(tokens, threads=128) as token:
            slot = indices[token]
            if slot >= 0:
                if ratio > 1 and slot % ratio == ratio - 1:
                    for column in T.Parallel(dim):
                        total = T.alloc_local((1,), "float32")
                        total[0] = 0.0
                        for offset in T.unroll(ratio - 1):
                            total[0] += T.cast(cache[slot - ratio + 1 + offset, column], "float32")
                        if finalize_only:
                            total[0] += T.cast(cache[slot, column], "float32")
                        else:
                            total[0] += T.cast(keys[token, column], "float32")
                        cache[slot, column] = T.cast(total[0] / ratio, "bfloat16")
                elif not finalize_only:
                    for column in T.Parallel(dim):
                        cache[slot, column] = keys[token, column]

    return _kernel


def store_paged_index_cache(
    slot_mapping: torch.Tensor, keys: torch.Tensor, cache: torch.Tensor, ratio: int, *, single_token: bool
) -> None:
    """Keep raw keys in open groups and publish the mean in each completed group's final slot.

    A single-token query can only close a group whose other members are already
    stored. For wider queries publish raw keys before any group reads them.
    """
    dim = keys.size(-1)
    slots = slot_mapping.to(device=cache.device)
    slot_dtype = str(slots.dtype).removeprefix("torch.")
    flat_cache = cache.view(-1, dim)
    _store_index_kernel(dim, slot_dtype, ratio if single_token else 1, False)(slots, keys, flat_cache)
    if ratio > 1 and not single_token:
        _store_index_kernel(dim, slot_dtype, ratio, True)(slots, keys, flat_cache)


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _map_qsa_slots(topk: int, page: int, ratio: int, packed: bool) -> object:
    rows = T.dynamic("rows")
    requests = T.dynamic("requests")
    pages = T.dynamic("pages")
    width = topk * ratio + ratio - 1

    @T.prim_func
    def _kernel(
        chosen: T.Tensor((rows, topk), "int64"),
        block_table: T.Tensor((requests, pages), "int32"),
        lengths: T.Tensor((rows,), "int32"),
        complete: T.Tensor((rows,), "int32"),
        request_ids: T.Tensor((rows,), "int32"),
        slots: T.Tensor((rows, width), "int32"),
    ) -> None:
        with T.Kernel(T.ceildiv(width, 256), rows, threads=256) as (block, row):
            for offset in T.Parallel(256):
                column = block * 256 + offset
                if column < width:
                    logical = T.alloc_local((1,), "int32")
                    logical[0] = -1
                    if column < topk * ratio:
                        group = T.cast(chosen[row, column // ratio], "int32")
                        if group >= 0 and group < complete[row]:
                            logical[0] = group * ratio + column % ratio
                    else:
                        tail = complete[row] * ratio + column - topk * ratio
                        if tail < lengths[row]:
                            logical[0] = tail
                    if logical[0] >= 0:
                        request = request_ids[row] if packed else row
                        physical_page = block_table[request, logical[0] // page]
                        slots[row, column] = physical_page * page + logical[0] % page
                    else:
                        slots[row, column] = -1

    return _kernel


def map_qsa_slots(
    chosen: torch.Tensor,
    block_table: torch.Tensor,
    lengths: torch.Tensor,
    complete: torch.Tensor,
    page: int,
    ratio: int,
    *,
    request_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, topk = chosen.shape
    slots = torch.empty((rows, topk * ratio + ratio - 1), device=chosen.device, dtype=torch.int32)
    _map_qsa_slots(topk, page, ratio, request_ids is not None)(
        chosen, block_table, lengths, complete, complete if request_ids is None else request_ids, slots
    )
    return slots


_FUSION_PASS_CONFIG = {**_PASS_CONFIG, tilelang.PassConfigKey.TL_ENABLE_FMA_CONTRACTION: False}


@tilelang.jit(pass_configs=_FUSION_PASS_CONFIG)
def _ple_short_conv(channels: int, taps: int, dilation: int, width: int) -> object:
    requests = T.dynamic("requests")
    history_width = (taps - 1) * dilation

    @T.prim_func
    def _kernel(
        joined: T.Tensor((requests, history_width + width, channels), "bfloat16"),
        weight: T.Tensor((channels, taps), "bfloat16"),
        output: T.Tensor((requests, width, channels), "bfloat16"),
    ) -> None:
        with T.Kernel(T.ceildiv(channels, 256), width, requests, threads=128) as (block, token, request):
            for offset in T.Parallel(256):
                channel = block * 256 + offset
                if channel < channels:
                    acc = T.alloc_local((1,), "float32")
                    acc[0] = 0.0
                    for tap in T.unroll(taps):
                        product = T.call_extern(
                            "float32",
                            "__fmul_rn",
                            T.cast(joined[request, token + tap * dilation, channel], "float32"),
                            T.cast(weight[channel, tap], "float32"),
                        )
                        acc[0] = T.call_extern("float32", "__fadd_rn", acc[0], product)
                    output[request, token, channel] = T.cast(acc[0], "bfloat16")

    return _kernel


def ple_short_conv(joined: torch.Tensor, weight: torch.Tensor, dilation: int) -> torch.Tensor:
    """Accumulate the BF16 convolution taps in reference order before rounding."""
    requests, length, channels = joined.shape
    taps = weight.size(1)
    width = length - (taps - 1) * dilation
    output = joined.new_empty((requests, width, channels))
    _ple_short_conv(channels, taps, dilation, width)(joined, weight, output)
    return output


@tilelang.jit(pass_configs=_FUSION_PASS_CONFIG)
def _shared_gate_add(width: int) -> object:
    rows = T.dynamic("rows")

    @T.prim_func
    def _kernel(
        shared: T.Tensor((rows, width), "bfloat16"),
        gate: T.Tensor((rows, 1), "bfloat16"),
        routed: T.Tensor((rows, width), "bfloat16"),
        output: T.Tensor((rows, width), "bfloat16"),
    ) -> None:
        with T.Kernel(rows, T.ceildiv(width, 256), threads=128) as (row, block):
            sigmoid = T.cast(1.0 / (1.0 + T.exp(-T.cast(gate[row, 0], "float32"))), "bfloat16")
            for offset in T.Parallel(256):
                column = block * 256 + offset
                if column < width:
                    gated = T.cast(T.cast(shared[row, column], "float32") * T.cast(sigmoid, "float32"), "bfloat16")
                    output[row, column] = T.cast(
                        T.cast(routed[row, column], "float32") + T.cast(gated, "float32"), "bfloat16"
                    )

    return _kernel


def shared_gate_add(shared: torch.Tensor, gate: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:
    output = torch.empty_like(routed)
    _shared_gate_add(routed.size(1))(shared, gate, routed, output)
    return output


@tilelang.jit(pass_configs=_FUSION_PASS_CONFIG)
def _grouped_norm(groups: int, width: int) -> object:
    rows = T.dynamic("rows")
    row_stride = T.dynamic("row_stride")
    steps = width // (256 * 8)

    @T.prim_func
    def _kernel(
        streams: T.StridedTensor((rows, groups, width), (row_stride, width, 1), "bfloat16"),
        weight: T.Tensor((groups, width), "bfloat16"),
        output: T.Tensor((rows, groups, width), "bfloat16"),
        eps: T.float32,
    ) -> None:
        with T.Kernel(rows, groups, threads=256) as (row, group):
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            smem = T.alloc_shared((8,), "float32")
            x_bf = T.alloc_local((8,), "bfloat16")
            w_bf = T.alloc_local((8,), "bfloat16")
            out_bf = T.alloc_local((8,), "bfloat16")
            xv = T.alloc_local((8,), "float32")
            sq = T.alloc_local((1,), "float32")
            sq[0] = 0.0
            if steps == 1:
                base = tid * 8
                for i in T.vectorized(8):
                    x_bf[i] = streams[row, group, base + i]
                for i in T.vectorized(8):
                    w_bf[i] = weight[group, base + i]
                for i in T.unroll(8):
                    xv[i] = T.cast(x_bf[i], "float32")
                    sq[0] += xv[i] * xv[i]
                for shift in T.unroll(5):
                    sq[0] += T.shfl_xor(sq[0], 16 >> shift)
                if lane == 0:
                    smem[warp] = sq[0]
                T.sync_threads()
                total = T.alloc_local((1,), "float32")
                total[0] = 0.0
                for w in T.unroll(8):
                    total[0] += smem[w]
                rstd = T.rsqrt(total[0] / float(width) + eps)
                for i in T.unroll(8):
                    out_bf[i] = T.cast(xv[i] * rstd * (1.0 + T.cast(w_bf[i], "float32")), "bfloat16")
                for i in T.vectorized(8):
                    output[row, group, base + i] = out_bf[i]
            else:
                for step in T.serial(steps):
                    base = (step * 256 + tid) * 8
                    for i in T.vectorized(8):
                        x_bf[i] = streams[row, group, base + i]
                    for i in T.unroll(8):
                        val = T.cast(x_bf[i], "float32")
                        sq[0] += val * val
                for shift in T.unroll(5):
                    sq[0] += T.shfl_xor(sq[0], 16 >> shift)
                if lane == 0:
                    smem[warp] = sq[0]
                T.sync_threads()
                total = T.alloc_local((1,), "float32")
                total[0] = 0.0
                for w in T.unroll(8):
                    total[0] += smem[w]
                rstd = T.rsqrt(total[0] / float(width) + eps)
                for step in T.serial(steps):
                    base = (step * 256 + tid) * 8
                    for i in T.vectorized(8):
                        x_bf[i] = streams[row, group, base + i]
                    for i in T.vectorized(8):
                        w_bf[i] = weight[group, base + i]
                    for i in T.unroll(8):
                        out_bf[i] = T.cast(
                            T.cast(x_bf[i], "float32") * rstd * (1.0 + T.cast(w_bf[i], "float32")), "bfloat16"
                        )
                    for i in T.vectorized(8):
                        output[row, group, base + i] = out_bf[i]

    return _kernel


@tilelang.jit(pass_configs=_FUSION_PASS_CONFIG)
def _combine_and_norm(groups: int, width: int) -> object:
    rows = T.dynamic("rows")
    inject_stride = T.dynamic("inject_stride")

    @T.prim_func
    def _kernel(
        streams: T.Tensor((rows, groups, width), "bfloat16"),
        update: T.Tensor((rows, width), "bfloat16"),
        injection: T.StridedTensor((rows, groups), (inject_stride, 1), "bfloat16"),
        weight: T.Tensor((groups, width), "bfloat16"),
        mixed_out: T.Tensor((rows, groups, width), "bfloat16"),
        normed_out: T.Tensor((rows, groups, width), "bfloat16"),
        eps: T.float32,
    ) -> None:
        with T.Kernel(rows, groups, threads=256) as (row, group):
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            smem = T.alloc_shared((8,), "float32")
            scale = 2.0 / (1.0 + T.exp(-T.cast(injection[row, group], "float32") / float(groups)))
            s_bf = T.alloc_local((8,), "bfloat16")
            u_bf = T.alloc_local((8,), "bfloat16")
            w_bf = T.alloc_local((8,), "bfloat16")
            m_bf = T.alloc_local((8,), "bfloat16")
            n_bf = T.alloc_local((8,), "bfloat16")
            mv = T.alloc_local((8,), "float32")
            sq = T.alloc_local((1,), "float32")
            sq[0] = 0.0
            base = tid * 8
            for i in T.vectorized(8):
                s_bf[i] = streams[row, group, base + i]
            for i in T.vectorized(8):
                u_bf[i] = update[row, base + i]
            for i in T.vectorized(8):
                w_bf[i] = weight[group, base + i]
            for i in T.unroll(8):
                m_bf[i] = T.cast(T.cast(s_bf[i], "float32") + T.cast(u_bf[i], "float32") * scale, "bfloat16")
                mv[i] = T.cast(m_bf[i], "float32")
                sq[0] += mv[i] * mv[i]
            for i in T.vectorized(8):
                mixed_out[row, group, base + i] = m_bf[i]
            for shift in T.unroll(5):
                sq[0] += T.shfl_xor(sq[0], 16 >> shift)
            if lane == 0:
                smem[warp] = sq[0]
            T.sync_threads()
            total = T.alloc_local((1,), "float32")
            total[0] = 0.0
            for w in T.unroll(8):
                total[0] += smem[w]
            rstd = T.rsqrt(total[0] / float(width) + eps)
            for i in T.unroll(8):
                n_bf[i] = T.cast(mv[i] * rstd * (1.0 + T.cast(w_bf[i], "float32")), "bfloat16")
            for i in T.vectorized(8):
                normed_out[row, group, base + i] = n_bf[i]

    return _kernel


@cache
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: False,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False,
        tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
    }
)
def _hc_prefill_down(block_n: int) -> object:
    rows = T.dynamic("rows")
    columns = T.dynamic("columns")
    block_m, block_k = 64, 128

    @T.prim_func
    def _kernel(
        normed: T.Tensor((rows, 8192), "bfloat16"),
        weight: T.Tensor((columns, 8192), "bfloat16"),
        low: T.Tensor((rows, 256), "bfloat16"),
        inject: T.Tensor((rows, 4), "bfloat16"),
    ) -> None:
        with T.Kernel(T.ceildiv(columns, block_n), T.ceildiv(rows, block_m), threads=128) as (bx, by):
            x_shared = T.alloc_shared((block_m, block_k), "bfloat16")
            w_shared = T.alloc_shared((block_n, block_k), "bfloat16")
            acc = T.alloc_fragment((block_m, block_n), "float32")
            T.clear(acc)
            for tile in T.Pipelined(8192 // block_k, num_stages=5):
                T.copy(normed[by * block_m, tile * block_k], x_shared)
                T.copy(weight[bx * block_n, tile * block_k], w_shared)
                T.gemm(x_shared, w_shared, acc, transpose_B=True)
            if bx < 256 // block_n:
                for row, col in T.Parallel(block_m, block_n):
                    if by * block_m + row < rows:
                        scaled = T.cast(T.cast(acc[row, col], "bfloat16"), "float32") * 0.25
                        gate = 1.0 / (1.0 + T.exp(-scaled))
                        low[by * block_m + row, bx * block_n + col] = T.cast(scaled * gate, "bfloat16")
            else:
                for row, col in T.Parallel(block_m, block_n):
                    if by * block_m + row < rows and col < 4:
                        inject[by * block_m + row, col] = T.cast(acc[row, col], "bfloat16")

    return _kernel


def hc_prefill_down(normed: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Keep each 8192-wide K reduction in one CTA, rounding to BF16 before SiLU."""
    rows = normed.size(0)
    low = normed.new_empty((rows, 256))
    inject = normed.new_empty((rows, 4))
    _hc_prefill_down(32 if rows <= 384 else 64)(normed.contiguous(), weight.contiguous(), low, inject)
    return low, inject if weight.size(0) == 264 else None


_HC_SPLITS = 32


@cache
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: False,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
    }
)
def _hc_decode_partials() -> object:
    rows = T.dynamic("rows")
    block_m, block_n, block_k = 64, 64, 128
    split_width = 8192 // _HC_SPLITS

    @T.prim_func
    def _kernel(
        normed: T.Tensor((rows, 8192), "bfloat16"),
        weight: T.Tensor((264, 8192), "bfloat16"),
        partial: T.Tensor((_HC_SPLITS, rows, 264), "float32"),
    ) -> None:
        with T.Kernel(T.ceildiv(264, block_n), _HC_SPLITS, T.ceildiv(rows, block_m), threads=256) as (bx, split, by):
            inputs = T.alloc_shared((block_m, block_k), "bfloat16")
            weights = T.alloc_shared((block_n, block_k), "bfloat16")
            acc = T.alloc_fragment((block_m, block_n), "float32")
            T.clear(acc)
            for tile in T.Pipelined(split_width // block_k, num_stages=2):
                start = split * split_width + tile * block_k
                T.copy(normed[by * block_m, start], inputs)
                T.copy(weight[bx * block_n, start], weights)
                T.gemm(inputs, weights, acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
            for row, col in T.Parallel(block_m, block_n):
                if by * block_m + row < rows and bx * block_n + col < 264:
                    partial[split, by * block_m + row, bx * block_n + col] = acc[row, col]

    return _kernel


@cache
@tilelang.jit(pass_configs=_FUSION_PASS_CONFIG)
def _hc_decode_reduce() -> object:
    rows = T.dynamic("rows")

    @T.prim_func
    def _kernel(
        partial: T.Tensor((_HC_SPLITS, rows, 264), "float32"),
        low: T.Tensor((rows, 256), "bfloat16"),
        inject: T.Tensor((rows, 4), "bfloat16"),
    ) -> None:
        with T.Kernel(rows, threads=288) as (row,):
            col = T.get_thread_binding()
            if col < 260:
                total = T.alloc_local((1,), "float32")
                total[0] = 0.0
                for split in T.unroll(_HC_SPLITS):
                    total[0] += partial[split, row, col]
                if col < 256:
                    scaled = T.cast(T.cast(total[0], "bfloat16"), "float32") * 0.25
                    low[row, col] = T.cast(scaled * (1.0 / (1.0 + T.exp(-scaled))), "bfloat16")
                else:
                    inject[row, col - 256] = T.cast(total[0], "bfloat16")

    return _kernel


def hc_decode_down_silu_inject(normed: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce fixed K partitions before BF16 rounding, SiLU and four-stream injection."""
    rows = len(normed)
    partial = normed.new_empty((_HC_SPLITS, rows, 264), dtype=torch.float32)
    low = normed.new_empty((rows, 256))
    inject = normed.new_empty((rows, 4))
    _hc_decode_partials()(normed.contiguous(), weight, partial)
    _hc_decode_reduce()(partial, low, inject)
    return low, inject


@tilelang.jit(pass_configs=_FUSION_PASS_CONFIG)
def _hc_down_silu_inject(rows: int, lowrank: int, inject_cols: int, width: int, hc_count: int) -> object:
    total_cols = lowrank + inject_cols
    vecs = width // 8
    inject_width = inject_cols if inject_cols > 0 else 1

    @T.prim_func
    def _kernel(
        normed: T.Tensor((rows, width), "bfloat16"),
        weight: T.Tensor((total_cols, width), "bfloat16"),
        low_out: T.Tensor((rows, lowrank), "bfloat16"),
        inject_out: T.Tensor((rows, inject_width), "bfloat16"),
    ) -> None:
        with T.Kernel(total_cols, threads=256) as col:
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            smem = T.alloc_shared((8, rows), "float32")
            acc = T.alloc_local((rows,), "float32")
            for r in T.unroll(rows):
                acc[r] = 0.0
            w_bf = T.alloc_local((8,), "bfloat16")
            x_bf = T.alloc_local((8,), "bfloat16")
            wv = T.alloc_local((8,), "float32")
            for step in T.serial(vecs // 256):
                base = (step * 256 + tid) * 8
                for i in T.vectorized(8):
                    w_bf[i] = weight[col, base + i]
                for i in T.unroll(8):
                    wv[i] = T.cast(w_bf[i], "float32")
                for r in T.unroll(rows):
                    for i in T.vectorized(8):
                        x_bf[i] = normed[r, base + i]
                    for i in T.unroll(8):
                        acc[r] += T.cast(x_bf[i], "float32") * wv[i]
            for r in T.unroll(rows):
                val = T.alloc_local((1,), "float32")
                val[0] = acc[r]
                for shift in T.unroll(5):
                    val[0] += T.shfl_xor(val[0], 16 >> shift)
                if lane == 0:
                    smem[warp, r] = val[0]
            T.sync_threads()
            if tid < rows:
                total = T.alloc_local((1,), "float32")
                total[0] = 0.0
                for w in T.unroll(8):
                    total[0] += smem[w, tid]
                if col < lowrank:
                    scaled = T.cast(T.cast(total[0], "bfloat16"), "float32") / float(hc_count)
                    low_out[tid, col] = T.cast(scaled / (1.0 + T.exp(-scaled)), "bfloat16")
                elif inject_cols > 0:
                    inject_out[tid, col - lowrank] = T.cast(total[0], "bfloat16")

    return _kernel


@tilelang.jit(pass_configs=_FUSION_PASS_CONFIG)
def _hc_up_gate_mix(rows: int, hc_count: int, hidden: int, lowrank: int) -> object:
    blocks = (hidden + 7) // 8

    @T.prim_func
    def _kernel(
        low: T.Tensor((rows, lowrank), "bfloat16"),
        up_w: T.Tensor((hc_count, hidden, lowrank), "bfloat16"),
        normed: T.Tensor((rows, hc_count, hidden), "bfloat16"),
        mixed: T.Tensor((rows, hidden), "bfloat16"),
    ) -> None:
        with T.Kernel(blocks, threads=256) as block:
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = block * 8 + warp
            if col < hidden:
                l_bf = T.alloc_local((8,), "bfloat16")
                lv = T.alloc_local((rows, 8), "float32")
                for r in T.unroll(rows):
                    for i in T.vectorized(8):
                        l_bf[i] = low[r, lane * 8 + i]
                    for i in T.unroll(8):
                        lv[r, i] = T.cast(l_bf[i], "float32")
                mix_acc = T.alloc_local((rows,), "float32")
                for r in T.unroll(rows):
                    mix_acc[r] = 0.0
                w_bf = T.alloc_local((8,), "bfloat16")
                wv = T.alloc_local((8,), "float32")
                for hc in T.unroll(hc_count):
                    for i in T.vectorized(8):
                        w_bf[i] = up_w[hc, col, lane * 8 + i]
                    for i in T.unroll(8):
                        wv[i] = T.cast(w_bf[i], "float32")
                    for r in T.unroll(rows):
                        dot = T.alloc_local((1,), "float32")
                        dot[0] = 0.0
                        for i in T.unroll(8):
                            dot[0] += lv[r, i] * wv[i]
                        for shift in T.unroll(5):
                            dot[0] += T.shfl_xor(dot[0], 16 >> shift)
                        if lane == 0:
                            gate = T.cast(T.cast(dot[0], "bfloat16"), "float32")
                            sig = 1.0 / (1.0 + T.exp(-gate))
                            mix_acc[r] += T.cast(normed[r, hc, col], "float32") * sig
                if lane == 0:
                    for r in T.unroll(rows):
                        mixed[r, col] = T.cast(mix_acc[r] / float(hc_count), "bfloat16")

    return _kernel


@tilelang.jit(pass_configs=_FUSION_PASS_CONFIG)
def _qsa_index_q_norm_rope(
    heads: int,
    mrope_section: tuple[int, ...],
    mrope_interleaved: bool,
) -> object:
    rows = T.dynamic("rows")
    proj_stride = T.dynamic("proj_stride")
    max_pos = T.dynamic("max_pos")
    pos_axes = 3 if mrope_section else 1

    @T.prim_func
    def _kernel(
        projected: T.StridedTensor((rows, heads, 128), (proj_stride, 128, 1), "bfloat16"),
        weight: T.Tensor((128,), "bfloat16"),
        cos_sin: T.Tensor((max_pos, 64), "bfloat16"),
        positions: T.Tensor((pos_axes, rows), "int32"),
        output: T.Tensor((rows, heads, 128), "bfloat16"),
        eps: T.float32,
    ) -> None:
        with T.Kernel(T.ceildiv(rows * heads, 8), threads=256) as block:
            thread = T.get_thread_binding()
            row_id = block * 8 + thread // 32
            lane = thread % 32
            if row_id < rows * heads:
                row = row_id // heads
                head = row_id % heads
                vals = T.alloc_local((4,), "float32")
                sq = T.alloc_local((1,), "float32")
                sq[0] = 0.0
                for idx in T.unroll(4):
                    vals[idx] = T.cast(projected[row, head, lane + idx * 32], "float32")
                    sq[0] += vals[idx] * vals[idx]
                for shift in T.unroll(5):
                    sq[0] += T.shfl_xor(sq[0], 16 >> shift)
                rstd = T.rsqrt(sq[0] / 128.0 + eps)
                for idx in T.unroll(4):
                    col = lane + idx * 32
                    gamma = 1.0 + T.cast(weight[col], "float32")
                    vals[idx] = T.cast(T.cast(vals[idx] * rstd * gamma, "bfloat16"), "float32")
                axis = T.alloc_local((1,), "int32")
                axis[0] = 0
                if mrope_section:
                    if mrope_interleaved:
                        if lane % 3 == 1 and lane < 3 * mrope_section[1]:
                            axis[0] = 1
                        elif lane % 3 == 2 and lane < 3 * mrope_section[2]:
                            axis[0] = 2
                    else:
                        if lane >= mrope_section[0] + mrope_section[1]:
                            axis[0] = 2
                        elif lane >= mrope_section[0]:
                            axis[0] = 1
                pos = positions[axis[0], row]
                cosine = T.cast(cos_sin[pos, lane], "float32")
                sine = T.cast(cos_sin[pos, 32 + lane], "float32")
                r0 = T.cast(T.cast(vals[0] * cosine, "bfloat16"), "float32") + T.cast(
                    T.cast(-vals[1] * sine, "bfloat16"), "float32"
                )
                r1 = T.cast(T.cast(vals[1] * cosine, "bfloat16"), "float32") + T.cast(
                    T.cast(vals[0] * sine, "bfloat16"), "float32"
                )
                output[row, head, lane] = T.cast(r0, "bfloat16")
                output[row, head, 32 + lane] = T.cast(r1, "bfloat16")
                output[row, head, 64 + lane] = T.cast(vals[2], "bfloat16")
                output[row, head, 96 + lane] = T.cast(vals[3], "bfloat16")

    return _kernel


@tilelang.jit(pass_configs=_FUSION_PASS_CONFIG)
def _moe_router_and_shared_gate(rows: int, num_experts: int, hidden: int) -> object:
    vecs = hidden // 8
    blocks = (num_experts + 1 + 7) // 8

    @T.prim_func
    def _kernel(
        hidden_states: T.Tensor((rows, hidden), "bfloat16"),
        router_weight: T.Tensor((num_experts, hidden), "bfloat16"),
        shared_gate_weight: T.Tensor((1, hidden), "bfloat16"),
        router_out: T.Tensor((rows, num_experts), "bfloat16"),
        shared_gate_out: T.Tensor((rows, 1), "bfloat16"),
    ) -> None:
        with T.Kernel(blocks, threads=256) as block:
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = block * 8 + warp
            if col <= num_experts:
                acc = T.alloc_local((rows,), "float32")
                for r in T.unroll(rows):
                    acc[r] = 0.0
                w_bf = T.alloc_local((8,), "bfloat16")
                x_bf = T.alloc_local((8,), "bfloat16")
                wv = T.alloc_local((8,), "float32")
                for step in T.serial(vecs // 32):
                    base = (step * 32 + lane) * 8
                    if col < num_experts:
                        for i in T.vectorized(8):
                            w_bf[i] = router_weight[col, base + i]
                    else:
                        for i in T.vectorized(8):
                            w_bf[i] = shared_gate_weight[0, base + i]
                    for i in T.unroll(8):
                        wv[i] = T.cast(w_bf[i], "float32")
                    for r in T.unroll(rows):
                        for i in T.vectorized(8):
                            x_bf[i] = hidden_states[r, base + i]
                        for i in T.unroll(8):
                            acc[r] += T.cast(x_bf[i], "float32") * wv[i]
                for r in T.unroll(rows):
                    val = T.alloc_local((1,), "float32")
                    val[0] = acc[r]
                    for shift in T.unroll(5):
                        val[0] += T.shfl_xor(val[0], 16 >> shift)
                    if lane == 0:
                        if col < num_experts:
                            router_out[r, col] = T.cast(val[0], "bfloat16")
                        else:
                            shared_gate_out[r, 0] = T.cast(val[0], "bfloat16")

    return _kernel


@tilelang.jit(pass_configs=_FUSION_PASS_CONFIG)
def _moe_shared_w13_swiglu(rows: int, inter: int, hidden: int) -> object:
    vecs = hidden // 8
    blocks = (inter + 7) // 8

    @T.prim_func
    def _kernel(
        hidden_states: T.Tensor((rows, hidden), "bfloat16"),
        gate_weight: T.Tensor((inter, hidden), "bfloat16"),
        up_weight: T.Tensor((inter, hidden), "bfloat16"),
        activated: T.Tensor((rows, inter), "bfloat16"),
    ) -> None:
        with T.Kernel(blocks, threads=256) as block:
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = block * 8 + warp
            if col < inter:
                gate_acc = T.alloc_local((rows,), "float32")
                up_acc = T.alloc_local((rows,), "float32")
                for r in T.unroll(rows):
                    gate_acc[r] = 0.0
                    up_acc[r] = 0.0
                wg_bf = T.alloc_local((8,), "bfloat16")
                wu_bf = T.alloc_local((8,), "bfloat16")
                x_bf = T.alloc_local((8,), "bfloat16")
                wg = T.alloc_local((8,), "float32")
                wu = T.alloc_local((8,), "float32")
                for step in T.serial(vecs // 32):
                    base = (step * 32 + lane) * 8
                    for i in T.vectorized(8):
                        wg_bf[i] = gate_weight[col, base + i]
                    for i in T.vectorized(8):
                        wu_bf[i] = up_weight[col, base + i]
                    for i in T.unroll(8):
                        wg[i] = T.cast(wg_bf[i], "float32")
                        wu[i] = T.cast(wu_bf[i], "float32")
                    for r in T.unroll(rows):
                        for i in T.vectorized(8):
                            x_bf[i] = hidden_states[r, base + i]
                        for i in T.unroll(8):
                            xv = T.cast(x_bf[i], "float32")
                            gate_acc[r] += xv * wg[i]
                            up_acc[r] += xv * wu[i]
                for r in T.unroll(rows):
                    g = T.alloc_local((1,), "float32")
                    u = T.alloc_local((1,), "float32")
                    g[0] = gate_acc[r]
                    u[0] = up_acc[r]
                    for shift in T.unroll(5):
                        g[0] += T.shfl_xor(g[0], 16 >> shift)
                        u[0] += T.shfl_xor(u[0], 16 >> shift)
                    if lane == 0:
                        gb = T.cast(T.cast(g[0], "bfloat16"), "float32")
                        ub = T.cast(T.cast(u[0], "bfloat16"), "float32")
                        sg = T.cast(T.cast(gb / (1.0 + T.exp(-gb)), "bfloat16"), "float32")
                        activated[r, col] = T.cast(sg * ub, "bfloat16")

    return _kernel


@tilelang.jit(pass_configs=_FUSION_PASS_CONFIG)
def _moe_shared_w2_gate_add(rows: int, hidden: int, inter: int) -> object:
    vecs = inter // 8
    blocks = (hidden + 7) // 8

    @T.prim_func
    def _kernel(
        activated: T.Tensor((rows, inter), "bfloat16"),
        down_weight: T.Tensor((hidden, inter), "bfloat16"),
        shared_gate: T.Tensor((rows, 1), "bfloat16"),
        routed: T.Tensor((rows, hidden), "bfloat16"),
        output: T.Tensor((rows, hidden), "bfloat16"),
    ) -> None:
        with T.Kernel(blocks, threads=256) as block:
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = block * 8 + warp
            if col < hidden:
                acc = T.alloc_local((rows,), "float32")
                for r in T.unroll(rows):
                    acc[r] = 0.0
                w_bf = T.alloc_local((8,), "bfloat16")
                a_bf = T.alloc_local((8,), "bfloat16")
                wv = T.alloc_local((8,), "float32")
                for step in T.serial(vecs // 32):
                    base = (step * 32 + lane) * 8
                    for i in T.vectorized(8):
                        w_bf[i] = down_weight[col, base + i]
                    for i in T.unroll(8):
                        wv[i] = T.cast(w_bf[i], "float32")
                    for r in T.unroll(rows):
                        for i in T.vectorized(8):
                            a_bf[i] = activated[r, base + i]
                        for i in T.unroll(8):
                            acc[r] += T.cast(a_bf[i], "float32") * wv[i]
                for r in T.unroll(rows):
                    val = T.alloc_local((1,), "float32")
                    val[0] = acc[r]
                    for shift in T.unroll(5):
                        val[0] += T.shfl_xor(val[0], 16 >> shift)
                    if lane == 0:
                        sig = T.cast(
                            T.cast(1.0 / (1.0 + T.exp(-T.cast(shared_gate[r, 0], "float32"))), "bfloat16"),
                            "float32",
                        )
                        down_bf = T.cast(T.cast(val[0], "bfloat16"), "float32")
                        gated = T.cast(T.cast(down_bf * sig, "bfloat16"), "float32")
                        output[r, col] = T.cast(T.cast(routed[r, col], "float32") + gated, "bfloat16")

    return _kernel


@tilelang.jit(pass_configs=_FUSION_PASS_CONFIG)
def _combine_streams(groups: int, width: int) -> object:
    rows = T.dynamic("rows")
    inject_stride = T.dynamic("inject_stride")

    @T.prim_func
    def _kernel(
        streams: T.Tensor((rows, groups, width), "bfloat16"),
        update: T.Tensor((rows, width), "bfloat16"),
        injection: T.StridedTensor((rows, groups), (inject_stride, 1), "bfloat16"),
        output: T.Tensor((rows, groups, width), "bfloat16"),
    ) -> None:
        with T.Kernel(rows, groups, T.ceildiv(width, 256), threads=128) as (row, group, block):
            scale = 2.0 / (1.0 + T.exp(-T.cast(injection[row, group], "float32") / groups))
            for offset in T.Parallel(256):
                column = block * 256 + offset
                if column < width:
                    output[row, group, column] = T.cast(
                        T.cast(streams[row, group, column], "float32") + T.cast(update[row, column], "float32") * scale,
                        "bfloat16",
                    )

    return _kernel


def grouped_norm(streams: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    _, groups, width = streams.shape
    output = torch.empty_like(streams, memory_format=torch.contiguous_format)
    _grouped_norm(groups, width)(streams, weight.view(groups, width), output, eps)
    return output


def combine_streams(streams: torch.Tensor, update: torch.Tensor, injection: torch.Tensor) -> torch.Tensor:
    _, groups, width = streams.shape
    output = torch.empty_like(streams)
    _combine_streams(groups, width)(streams, update.contiguous(), injection, output)
    return output


def combine_and_norm(
    streams: torch.Tensor,
    update: torch.Tensor,
    injection: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, groups, width = streams.shape
    mixed = torch.empty_like(streams)
    normed = torch.empty_like(streams)
    _combine_and_norm(groups, width)(
        streams, update.contiguous(), injection, weight.view(groups, width), mixed, normed, eps
    )
    return mixed, normed


def hc_down_silu_inject(
    normed: torch.Tensor,
    weight: torch.Tensor,
    lowrank: int,
    inject_cols: int,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    rows, width = normed.shape
    low_out = normed.new_empty((rows, lowrank))
    inject_out = normed.new_empty((rows, inject_cols if inject_cols > 0 else 1))
    _hc_down_silu_inject(rows, lowrank, inject_cols, width, hc_count)(normed, weight, low_out, inject_out)
    return low_out, inject_out if inject_cols > 0 else None


def hc_up_gate_mix(
    low: torch.Tensor,
    up_weight: torch.Tensor,
    normed: torch.Tensor,
) -> torch.Tensor:
    rows, hc_count, hidden = normed.shape
    lowrank = low.size(1)
    mixed = low.new_empty((rows, hidden))
    _hc_up_gate_mix(rows, hc_count, hidden, lowrank)(low, up_weight.view(hc_count, hidden, lowrank), normed, mixed)
    return mixed


def qsa_index_q_norm_rope(
    projected: torch.Tensor,
    weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    mrope_section: tuple[int, ...] = (),
    mrope_interleaved: bool = False,
) -> torch.Tensor:
    if positions.ndim == 1:
        positions = positions.unsqueeze(0)
        mrope_section = ()
    elif positions.ndim != 2 or positions.shape[0] != 3 or len(mrope_section) != 3 or sum(mrope_section) != 32:
        raise ValueError("MUSA QSA index mRoPE requires three axes and sections summing to 32")
    output = torch.empty(projected.shape, dtype=projected.dtype, device=projected.device)
    _qsa_index_q_norm_rope(projected.size(1), mrope_section, mrope_interleaved)(
        projected, weight, cos_sin_cache, positions.to(torch.int32).contiguous(), output, eps
    )
    return output


def moe_router_and_shared_gate(
    hidden: torch.Tensor,
    router_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = hidden.shape
    num_experts = router_weight.size(0)
    router_out = hidden.new_empty((rows, num_experts))
    shared_gate_out = hidden.new_empty((rows, 1))
    _moe_router_and_shared_gate(rows, num_experts, width)(
        hidden, router_weight, shared_gate_weight, router_out, shared_gate_out
    )
    return router_out, shared_gate_out


def moe_shared_w13_swiglu(
    hidden: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
) -> torch.Tensor:
    rows, width = hidden.shape
    inter = gate_weight.size(0)
    activated = hidden.new_empty((rows, inter))
    _moe_shared_w13_swiglu(rows, inter, width)(hidden, gate_weight, up_weight, activated)
    return activated


def moe_shared_w2_gate_add(
    activated: torch.Tensor,
    down_weight: torch.Tensor,
    shared_gate: torch.Tensor,
    routed: torch.Tensor,
) -> torch.Tensor:
    rows, inter = activated.shape
    width = down_weight.size(0)
    output = torch.empty_like(routed)
    _moe_shared_w2_gate_add(rows, width, inter)(activated, down_weight, shared_gate, routed, output)
    return output


@T.macro
def _sigmoid_gated_norm_row(
    values: T.Buffer,
    gate: T.Buffer,
    weight: T.Buffer,
    output: T.Buffer,
    row: T.int32,
    head: T.int32,
    lane: T.int32,
    eps: T.float32,
) -> None:
    value = T.alloc_local((4,), "float32")
    square_sum = T.alloc_local((1,), "float32")
    square_sum[0] = 0.0
    for offset in T.vectorized(4):
        value[offset] = T.cast(values[row, head, lane * 4 + offset], "float32")
    for offset in T.unroll(4):
        square_sum[0] += value[offset] * value[offset]
    for shift in T.unroll(5):
        square_sum[0] += T.shfl_xor(square_sum[0], 16 >> shift)
    rstd = T.rsqrt(square_sum[0] / 128.0 + eps)
    for offset in T.vectorized(4):
        column = lane * 4 + offset
        sigmoid = 1.0 / (1.0 + T.exp(-T.cast(gate[row, head, column], "float32")))
        output[row, head, column] = T.cast(
            value[offset] * rstd * T.cast(weight[column], "float32") * sigmoid, "bfloat16"
        )


@tilelang.jit(pass_configs=_FUSION_PASS_CONFIG)
def _sigmoid_gated_norm(heads: int) -> object:
    rows = T.dynamic("rows")
    value_stride = T.dynamic("value_stride")
    gate_stride = T.dynamic("gate_stride")

    @T.prim_func
    def _kernel(
        values: T.StridedTensor((rows, heads, 128), (value_stride, 128, 1), "bfloat16"),
        gate: T.StridedTensor((rows, heads, 128), (gate_stride, 128, 1), "bfloat16"),
        weight: T.Tensor((128,), "bfloat16"),
        output: T.Tensor((rows, heads, 128), "bfloat16"),
        eps: T.float32,
    ) -> None:
        with T.Kernel(T.ceildiv(rows * heads, 8), threads=256) as block:
            thread = T.get_thread_binding()
            row_id = block * 8 + thread // 32
            lane = thread % 32
            if row_id < rows * heads:
                row = row_id // heads
                head = row_id % heads
                _sigmoid_gated_norm_row(values, gate, weight, output, row, head, lane, eps)

    return _kernel


def sigmoid_gated_norm(values: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    output = torch.empty_like(values, memory_format=torch.contiguous_format)
    _sigmoid_gated_norm(values.size(1))(values, gate, weight, output, eps)
    return output


@cache
def _qsa_multi_query_prefill_kernel(kv_heads: int, gqa_group_size: int = 8) -> object:
    """Multi-query block-union QSA prefill kernel (G=6 adjacent queries per CTA).

    Groups 6 consecutive queries (48 Q heads = 3 M16 SQMMA warpgroups, 384 consumer +
    128 producer = 512 threads, 94 KB SMEM -> 2 CTAs/MP on MTT S5000) to share K/V
    loads across overlapping selected 4-token blocks while preserving bit-exact
    per-query top-K attention via per-block 6-bit masks.
    """
    group_q = 6
    block_h = group_q * gqa_group_size  # 48
    block_n = 64
    q_dim = 256
    consumer_threads = 384
    producer_threads = 128
    total_threads = consumer_threads + producer_threads
    io_heads = kv_heads * gqa_group_size
    scale = (q_dim**-0.5) * 1.4426950408889634
    dtype = "bfloat16"
    accum_dtype = T.float32
    blocks_per_tile = block_n // 4

    pass_configs = {
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: False,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
    }

    @tilelang.jit(pass_configs=pass_configs)
    def _factory():
        rows = T.dynamic("rows")
        num_groups = T.dynamic("num_groups")
        physical_tokens = T.dynamic("physical_tokens")
        max_blocks = T.dynamic("max_blocks")

        @T.prim_func
        def _kernel(
            q: T.Tensor((rows, io_heads, q_dim), dtype),
            k: T.Tensor((physical_tokens, kv_heads, q_dim), dtype),
            v: T.Tensor((physical_tokens, kv_heads, q_dim), dtype),
            union_blocks: T.Tensor((num_groups, max_blocks), T.int32),
            union_masks: T.Tensor((num_groups, max_blocks), T.int32),
            group_active_tiles: T.Tensor((num_groups,), T.int32),
            output: T.Tensor((rows, io_heads, q_dim), dtype),
        ) -> None:
            with T.Kernel(num_groups, kv_heads, threads=total_threads) as (group_id, kv_head):
                q_shared = T.alloc_shared((block_h, q_dim), dtype)
                k_shared = T.alloc_shared((block_n, q_dim), dtype)
                v_shared = T.alloc_shared((block_n, q_dim), dtype)
                scores_shared = T.alloc_shared((block_h, block_n), dtype)
                mask_shared = T.alloc_shared((block_n,), T.int32)
                scores_scale_shared = T.alloc_shared((block_h,), accum_dtype)
                logsum_shared = T.alloc_shared((block_h,), accum_dtype)
                scores = T.alloc_fragment((block_h, block_n), accum_dtype)
                acc_o = T.alloc_fragment((block_h, q_dim), accum_dtype)
                scores_max = T.alloc_fragment((block_h,), accum_dtype)
                scores_max_prev = T.alloc_fragment((block_h,), accum_dtype)
                scores_sum = T.alloc_fragment((block_h,), accum_dtype)
                logsum = T.alloc_fragment((block_h,), accum_dtype)

                barriers = T.alloc_barrier(
                    [
                        producer_threads,
                        producer_threads,
                        producer_threads,
                        consumer_threads,
                        consumer_threads,
                        producer_threads,
                        producer_threads,
                        consumer_threads,
                        consumer_threads,
                        consumer_threads,
                        consumer_threads,
                        consumer_threads,
                        consumer_threads,
                    ]
                )
                T.annotate_layout(
                    {
                        q_shared: tilelang.layout.make_sqmma_swizzled_layout(q_shared, k_major=True),
                        k_shared: tilelang.layout.make_sqmma_swizzled_layout(k_shared, k_major=True),
                    },
                    allow_reannotation=True,
                    allow_buffer_region=True,
                )

                q_head_start = kv_head * gqa_group_size
                q_row_base = group_id * group_q
                active_tiles = group_active_tiles[group_id]
                tid = T.get_thread_binding()

                if tid >= consumer_threads:
                    producer_tid = tid - consumer_threads
                    producer_tx = producer_tid % 8
                    producer_ty = producer_tid // 8
                    physical_local = T.alloc_local((4,), T.int32)
                    block_base_local = T.alloc_local((1,), T.int32)

                    for gq in T.serial(group_q):
                        r_idx = q_row_base + gq
                        for h_off in T.serial(gqa_group_size):
                            dst_row = gq * gqa_group_size + h_off
                            d0 = producer_tid * 2
                            if r_idx < rows:
                                q_shared[dst_row, d0] = q[r_idx, q_head_start + h_off, d0]
                                q_shared[dst_row, d0 + 1] = q[r_idx, q_head_start + h_off, d0 + 1]
                            else:
                                q_shared[dst_row, d0] = 0
                                q_shared[dst_row, d0 + 1] = 0
                    T.sync_threads(15, producer_threads)
                    T.mbarrier_arrive(barriers[0])

                    for tile_id in T.serial(active_tiles):
                        barrier_slot = tile_id % 2
                        if tile_id > 0:
                            T.mbarrier_wait_parity(barriers[3 + (tile_id - 1) % 2], ((tile_id - 1) // 2) % 2)

                        slot = tile_id * blocks_per_tile + producer_ty
                        descriptor = T.if_then_else(
                            slot < max_blocks, union_blocks[group_id, T.min(slot, max_blocks - 1)], -1
                        )
                        bmask = T.if_then_else(slot < max_blocks, union_masks[group_id, T.min(slot, max_blocks - 1)], 0)
                        low = T.if_then_else(descriptor >= 0, descriptor & 3, 0)
                        block_valid = descriptor >= 0
                        block_base_local[0] = descriptor - low

                        for r in T.unroll(4, explicit=True):
                            token_offset = producer_ty * 4 + r
                            valid = block_valid & (r <= low)
                            token = block_base_local[0] + r
                            physical_local[r] = T.if_then_else(valid, token, 0)
                            mask_shared[token_offset] = T.if_then_else(valid, bmask, 0)
                            safe = physical_local[r]
                            T.assume((safe >= 0) & (safe < physical_tokens))
                            for u in T.unroll(4):
                                T.call_extern(
                                    "void",
                                    "tl::cp_async_gs<16>",
                                    T.address_of(k_shared[token_offset, u * 64 + producer_tx * 8]),
                                    T.address_of(k[safe, kv_head, u * 64 + producer_tx * 8]),
                                )
                        T.async_copy_commit_group(0)
                        T.async_copy_wait_group(0)
                        T.lma_wait()
                        T.mbarrier_arrive(barriers[1 + barrier_slot])

                        if tile_id > 0:
                            T.mbarrier_wait_parity(barriers[7 + (tile_id - 1) % 2], ((tile_id - 1) // 2) % 2)
                        for r in T.unroll(4, explicit=True):
                            token_offset = producer_ty * 4 + r
                            safe = physical_local[r]
                            T.assume((safe >= 0) & (safe < physical_tokens))
                            for u in T.unroll(4):
                                T.call_extern(
                                    "void",
                                    "tl::cp_async_gs<16>",
                                    T.address_of(v_shared[token_offset, u * 64 + producer_tx * 8]),
                                    T.address_of(v[safe, kv_head, u * 64 + producer_tx * 8]),
                                )
                        T.async_copy_commit_group(1)
                        T.async_copy_wait_group(1)
                        T.lma_wait()
                        for r in T.unroll(4, explicit=True):
                            offset = producer_ty * 4 + r
                            if mask_shared[offset] == 0:
                                for u in T.unroll(4):
                                    for vec in T.vectorized(8):
                                        v_shared[offset, u * 64 + producer_tx * 8 + vec] = 0
                        T.mbarrier_arrive(barriers[5 + barrier_slot])
                else:
                    T.clear(acc_o)
                    T.clear(logsum)
                    T.fill(scores_max, -1.0e20)
                    T.mbarrier_wait_parity(barriers[0], 0)

                    for tile_id in T.serial(active_tiles):
                        barrier_slot = tile_id % 2
                        phase = (tile_id // 2) % 2
                        T.mbarrier_wait_parity(barriers[1 + barrier_slot], phase)

                        T.gemm(
                            q_shared,
                            k_shared,
                            scores,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        for i, n in T.Parallel(block_h, block_n):
                            q_local = i // gqa_group_size
                            valid = ((mask_shared[n] >> q_local) & 1) != 0
                            scores[i, n] = T.if_then_else(valid, scores[i, n], -1.0e30)
                        T.warpgroup_wait(0)
                        T.mbarrier_arrive(barriers[3 + barrier_slot])

                        T.copy(scores_max, scores_max_prev)
                        T.fill(scores_max, -1.0e20)
                        T.reduce_max(scores, scores_max, dim=1, clear=False)
                        for i in T.Parallel(block_h):
                            scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                            scores_scale_shared[i] = T.exp2((scores_max_prev[i] - scores_max[i]) * scale)
                        T.mbarrier_arrive(barriers[9 + barrier_slot])
                        T.mbarrier_wait_parity(barriers[9 + barrier_slot], phase)

                        for i, n in T.Parallel(block_h, block_n):
                            scores[i, n] = T.exp2((scores[i, n] - scores_max[i]) * scale)
                        T.clear(scores_sum)
                        T.reduce_sum(scores, scores_sum, dim=1, clear=True)
                        for i in T.Parallel(block_h):
                            logsum[i] = logsum[i] * scores_scale_shared[i] + scores_sum[i]
                        for i, d in T.Parallel(block_h, q_dim):
                            acc_o[i, d] = acc_o[i, d] * scores_scale_shared[i]
                        T.copy(scores, scores_shared)
                        T.mbarrier_arrive(barriers[11 + barrier_slot])
                        T.mbarrier_wait_parity(barriers[11 + barrier_slot], phase)
                        T.mbarrier_wait_parity(barriers[5 + barrier_slot], phase)

                        T.gemm(
                            scores_shared,
                            v_shared,
                            acc_o,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        T.warpgroup_wait(0)
                        T.mbarrier_arrive(barriers[7 + barrier_slot])

                    for i in T.Parallel(block_h):
                        logsum_shared[i] = logsum[i]
                    T.sync_threads(14, consumer_threads)
                    for i, d in T.Parallel(block_h, q_dim):
                        acc_o[i, d] = acc_o[i, d] / T.max(logsum_shared[i], 1e-20)
                    T.copy(acc_o, q_shared)
                    T.sync_threads(14, consumer_threads)
                    total_out = block_h * q_dim
                    for idx in T.serial((total_out + consumer_threads - 1) // consumer_threads):
                        flat = idx * consumer_threads + tid
                        if flat < total_out:
                            row_h = flat // q_dim
                            d_idx = flat % q_dim
                            gq = row_h // gqa_group_size
                            h_off = row_h % gqa_group_size
                            r_idx = q_row_base + gq
                            if r_idx < rows:
                                output[r_idx, q_head_start + h_off, d_idx] = q_shared[row_h, d_idx]
                    T.sync_threads(14, consumer_threads)

        return _kernel

    return _factory()


def qsa_multi_query_prefill(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    selected_slots: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    q = query if query.is_contiguous() else query.contiguous()
    k = keys if keys.is_contiguous() else keys.contiguous()
    v = values if values.is_contiguous() else values.contiguous()
    output = torch.empty_like(q) if out is None else (out if out.is_contiguous() else torch.empty_like(q))
    union_blocks, union_masks, active_tiles = torch.ops.xllm_ops.qwen4_qsa_build_group_union(selected_slots, 6)
    kv_heads = k.size(1)
    gqa_group_size = q.size(1) // kv_heads
    _qsa_multi_query_prefill_kernel(kv_heads, gqa_group_size)(q, k, v, union_blocks, union_masks, active_tiles, output)
    if out is not None and output is not out:
        out.copy_(output)
        return out
    return output


@lru_cache(maxsize=4)
def _qsa_mqa_relu_sum_kernel():
    import tilelang
    import tilelang.language as T

    block_q = 128
    block_n = 128

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: False,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
        },
    )
    def _kernel(
        iq: T.Tensor[(T.dynamic("q"), 4, 128), "bfloat16"],
        ck: T.Tensor[(T.dynamic("g"), 128), "bfloat16"],
        out: T.Tensor[(T.dynamic("q"), T.dynamic("g")), "bfloat16"],
    ):
        num_q = iq.shape[0]
        num_g = ck.shape[0]
        with T.Kernel(T.ceildiv(num_g, block_n), T.ceildiv(num_q, block_q), threads=512) as (bx, by):
            T.use_swizzle(10)
            q0 = by * block_q
            n0 = bx * block_n

            k_s = T.alloc_shared([block_n, 128], "bfloat16")
            q_s = T.alloc_shared([block_q, 128], "bfloat16")
            dots_f = T.alloc_fragment([block_q, block_n], "float32")
            acc_f = T.alloc_fragment([block_q, block_n], "float32")
            out_s = T.alloc_shared([block_q, block_n], "bfloat16")

            T.copy(ck[n0, 0], k_s)
            T.clear(acc_f)

            for h in T.serial(4):
                T.copy(iq[q0 : q0 + block_q, h, 0:128], q_s)
                T.clear(dots_f)
                T.gemm(q_s, k_s, dots_f, transpose_B=True)
                for i, j in T.Parallel(block_q, block_n):
                    v = dots_f[i, j]
                    acc_f[i, j] += T.cast(T.cast(T.if_then_else(v > 0.0, v, 0.0), "bfloat16"), "float32")

            T.copy(acc_f, out_s)
            T.copy(out_s, out[q0, n0])

    return _kernel


def qsa_mqa_relu_sum(
    index_query: torch.Tensor,
    compressed_keys: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    iq = index_query if index_query.is_contiguous() else index_query.contiguous()
    ck = compressed_keys if compressed_keys.is_contiguous() else compressed_keys.contiguous()
    output = (
        torch.empty((iq.size(0), ck.size(0)), dtype=iq.dtype, device=iq.device)
        if out is None
        else (out if out.is_contiguous() else torch.empty((iq.size(0), ck.size(0)), dtype=iq.dtype, device=iq.device))
    )
    _qsa_mqa_relu_sum_kernel()(iq, ck, output)
    if out is not None and output is not out:
        out.copy_(output)
        return out
    return output
