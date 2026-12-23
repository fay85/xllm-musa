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
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
# Adapted for xLLM's request slots and MTP checkpoints from
# vllm/models/qwen4_exp/common/ops/ple.py and vllm_ascend/ops/triton_ple.py.

"""Qwen4 PLE adapted from vLLM common/ops/ple.py and vLLM-Ascend ops/triton_ple.py.

The xLLM state pool uses independent read/write slots and a complete convolution
window at each speculative checkpoint. Only overlapping forks need a private copy.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, NamedTuple

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from xllm.python_v2.platforms.npu.execution_metadatas.qwen4_batch import Qwen4Batch

_BLOCK_C = 512


@triton.jit
def _load_history(
    conv: tl.tensor,
    forks: tl.tensor,
    src: tl.tensor,
    r: tl.tensor,
    offsets: tl.tensor,
    mask: tl.tensor,
    SIZE: tl.constexpr,
) -> tl.tensor:
    # Select values, not pointers from different allocations (CANN 9.1).
    if forks is None:
        tap = tl.load(conv + src * SIZE + offsets, mask=mask & (src != 0), other=0)
    elif src < 0:
        tap = tl.load(forks + r * SIZE + offsets, mask=mask, other=0)
    else:
        tap = tl.load(conv + src * SIZE + offsets, mask=mask & (src != 0), other=0)
    return tap


@triton.jit(do_not_specialize=["requests", "search_iters"])
def _ple_ngram_ids_kernel(
    ids: tl.tensor,
    tokens: tl.tensor,
    conv: tl.tensor,
    lengths: tl.tensor,
    read: tl.tensor,
    write: tl.tensor,
    initial: tl.tensor,
    accepted: tl.tensor,
    meta: tl.tensor,
    forks: tl.tensor,
    multipliers: tl.tensor,
    sizes: tl.tensor,
    offsets: tl.tensor,
    cu: tl.tensor,
    indices: tl.tensor,
    positions: tl.tensor,
    first_row: tl.tensor,
    requests: tl.tensor,
    search_iters: tl.tensor,
    STRIDE: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    EOS: tl.constexpr,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    WIDTH: tl.constexpr,
) -> None:
    t = tl.program_id(0)
    if WIDTH:
        r = t // WIDTH
        pos = t % WIDTH
    else:
        lo = tl.full([], 1, tl.int32)
        hi = tl.full([], requests + 1, tl.int32)
        for _ in range(search_iters):
            mid = (lo + hi) // 2
            right = tl.load(cu + tl.minimum(mid, requests)) <= t
            lo = tl.where(right, mid + 1, lo)
            hi = tl.where(right, hi, mid)
        r = lo - 1
        pos = t - tl.load(cu + r)
        tl.store(positions + 2 * t, r)
        tl.store(positions + 2 * t + 1, pos)

    active = tl.load(initial + r) != 0
    slot = tl.load(read + r).to(tl.int64)
    src = slot * STRIDE
    if accepted is not None:
        src += tl.load(accepted + r)
    src = tl.where(active, src, 0)
    if pos == 0:
        # Read the small token/length context before any request writes back.
        row = meta + r * (N + 2)
        for j in tl.static_range(N):
            tl.store(row + j, tl.load(tokens + src * N + j, mask=active, other=EOS))
        tl.store(row + N, tl.load(lengths + src, mask=active, other=0))
        saved = src
        if forks is not None:
            # Write slots are private. Only a different request writing our
            # source can race us. Keep the check on device across graph replays.
            if active & (slot != tl.load(write + r)):
                lanes = tl.arange(0, BLOCK_R)
                writers = tl.load(write + lanes, mask=lanes < requests, other=0)
                if tl.max((writers == slot).to(tl.int32), 0) != 0:
                    for i in range(0, WINDOW_SIZE, 2048):
                        offsets_c = i + tl.arange(0, 2048)
                        values = tl.load(conv + src * WINDOW_SIZE + offsets_c, mask=offsets_c < WINDOW_SIZE, other=0)
                        tl.store(forks + r * WINDOW_SIZE + offsets_c, values, mask=offsets_c < WINDOW_SIZE)
                    saved = -src
        tl.store(row + N + 1, saved)

    g = tl.arange(0, BLOCK_H)
    mask = g < N * HEADS
    token = tl.load(ids + t).to(tl.int64)
    mixed = tl.full([BLOCK_H], 0, tl.int64) + token * tl.load(multipliers)
    crossed = tl.full([], 0, tl.int1)
    for shift in tl.static_range(1, N + 1):
        if pos >= shift:
            candidate = tl.load(ids + t - shift).to(tl.int64)
        else:
            candidate = tl.load(tokens + src * N + N + pos - shift, mask=active, other=EOS).to(tl.int64)
        candidate = tl.where(crossed, EOS, candidate)
        crossed = crossed | (candidate == EOS)
        term = candidate * tl.load(multipliers + shift)
        mixed = mixed ^ tl.where(g >= (shift - 1) * HEADS, term, 0)
    size = tl.load(sizes + g, mask=mask, other=1)
    offset = tl.load(offsets + g, mask=mask, other=0)
    # Overflow of the signed hash must follow torch.remainder, including negatives.
    rem = mixed % size
    bucket = tl.where(rem < 0, rem + size, rem) + offset
    tl.store(indices + t * (N * HEADS) + g, bucket - first_row, mask=mask)


@triton.jit
def _ple_gate_kernel(
    kv: tl.tensor,
    residual: tl.tensor,
    nk: tl.tensor,
    nq: tl.tensor,
    nc: tl.tensor,
    gated: tl.tensor,
    normed: tl.tensor,
    eps: tl.tensor,
    H: tl.constexpr,
    C: tl.constexpr,
    BLOCK_H: tl.constexpr,
) -> None:
    t = tl.program_id(0)
    lanes = tl.arange(0, BLOCK_H)
    cols = tl.program_id(1) * H + lanes
    mask = lanes < H
    dtype: tl.constexpr = kv.dtype.element_ty
    k = tl.load(kv + t * (C + H) + cols, mask=mask, other=0.0).to(tl.float32)
    q = tl.load(residual + t * C + cols, mask=mask, other=0.0).to(tl.float32)
    wk = tl.load(nk + cols, mask=mask, other=0.0).to(tl.float32)
    wq = tl.load(nq + cols, mask=mask, other=0.0).to(tl.float32)
    # Preserve the BF16 rounding points in Qwen4's grouped norms and gate.
    k_n = (k * tl.rsqrt(tl.sum(k * k, 0) / H + eps) * (1.0 + wk)).to(dtype)
    q_n = (q * tl.rsqrt(tl.sum(q * q, 0) / H + eps) * (1.0 + wq)).to(dtype)
    products = (k_n.to(tl.float32) * q_n.to(tl.float32)).to(dtype)
    dot = tl.sum(products.to(tl.float32), 0).to(dtype).to(tl.float32)
    score = (dot / tl.sqrt(float(H))).to(dtype).to(tl.float32)
    sign = tl.where(score < 0, -1.0, tl.where(score > 0, 1.0, 0.0))
    magnitude = tl.sqrt(tl.maximum(tl.abs(score), 1e-6)).to(dtype)
    gate = tl.sigmoid(sign * magnitude.to(tl.float32)).to(dtype).to(tl.float32)
    v = tl.load(kv + t * (C + H) + C + lanes, mask=mask, other=0.0).to(tl.float32)
    value = (v * gate).to(dtype)
    vf = value.to(tl.float32)
    wc = tl.load(nc + cols, mask=mask, other=0.0).to(tl.float32)
    norm = vf * tl.rsqrt(tl.sum(vf * vf, 0) / H + eps) * (1.0 + wc)
    tl.store(gated + t * C + cols, value, mask=mask)
    tl.store(normed + t * C + cols, norm, mask=mask)


@triton.jit
def _write_state(
    ids: tl.tensor,
    x: tl.tensor,
    meta: tl.tensor,
    forks: tl.tensor,
    write: tl.tensor,
    tokens: tl.tensor,
    conv: tl.tensor,
    lengths: tl.tensor,
    r: tl.tensor,
    start: tl.tensor,
    count: tl.tensor,
    src: tl.tensor,
    STRIDE: tl.constexpr,
    STEPS: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    dst = tl.load(write + r).to(tl.int64)
    if dst > 0:
        block = tl.program_id(1)
        cols = block * BLOCK + tl.arange(0, BLOCK)
        state = dst * STRIDE
        # One program owns all checkpoints for these channels. Read in
        # ascending order so even the accepted checkpoint can be updated in
        # place. Each history row is loaded once and reused across steps.
        for i in tl.static_range(W + STEPS - 1):
            h = count + i
            if h < W:
                tap = _load_history(conv, forks, src, r, h * C + cols, cols < C, W * C)
            else:
                tap = tl.load(x + (start + h - W) * C + cols, mask=cols < C, other=0)
            for step in tl.static_range(STEPS):
                if i >= step and i < W + step:
                    tl.store(conv + ((state + step) * W + i - step) * C + cols, tap, mask=cols < C)
        if block == 0:
            row = meta + r * (N + 2)
            past = tl.load(row + N)
            for step in tl.static_range(STEPS):
                for j in tl.static_range(N):
                    offset = count + step + j
                    if offset < N:
                        token = tl.load(row + offset)
                    else:
                        token = tl.load(ids + start + offset - N).to(tl.int64)
                    tl.store(tokens + (state + step) * N + j, token)
                tl.store(lengths + state + step, past + count + step)


@triton.jit
def _ple_causal_conv_kernel(
    x: tl.tensor,
    weights: tl.tensor,
    gated: tl.tensor,
    residual: tl.tensor,
    positions: tl.tensor,
    meta: tl.tensor,
    forks: tl.tensor,
    ids: tl.tensor,
    write: tl.tensor,
    tokens: tl.tensor,
    conv: tl.tensor,
    lengths: tl.tensor,
    STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    W: tl.constexpr,
    KERNEL: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    t = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < C
    if WIDTH:
        r = t // WIDTH
        pos = t % WIDTH
    else:
        r = tl.load(positions + t * 2)
        pos = tl.load(positions + t * 2 + 1)
    src = tl.load(meta + r * (N + 2) + N + 1)
    acc = tl.zeros([BLOCK], tl.float32)
    for k in tl.static_range(KERNEL):
        h = pos + (N + 1) * k
        if h < W:
            tap = _load_history(conv, forks, src, r, h * C + cols, mask, W * C)
        else:
            tap = tl.load(x + (t + (N + 1) * k - W) * C + cols, mask=mask, other=0.0)
        weight = tl.load(weights + k * C + cols, mask=mask, other=0.0)
        acc += tap.to(tl.float32) * weight.to(tl.float32)

    dtype: tl.constexpr = gated.dtype.element_ty
    conv_out = acc.to(dtype).to(tl.float32)
    update = (conv_out * tl.sigmoid(conv_out)).to(dtype)
    value = tl.load(gated + t * C + cols, mask=mask, other=0.0)
    outer = tl.load(residual + t * C + cols, mask=mask, other=0.0)
    inner = (value.to(tl.float32) + update.to(tl.float32)).to(dtype)
    tl.store(gated + t * C + cols, outer.to(tl.float32) + inner.to(tl.float32), mask=mask)

    if WIDTH == 1:
        _write_state(ids, x, meta, forks, write, tokens, conv, lengths, r, t, 1, src, STRIDE, 1, N, C, W, BLOCK)


@triton.jit
def _ple_writeback_kernel(
    ids: tl.tensor,
    x: tl.tensor,
    meta: tl.tensor,
    forks: tl.tensor,
    write: tl.tensor,
    cu: tl.tensor,
    tokens: tl.tensor,
    conv: tl.tensor,
    lengths: tl.tensor,
    STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    r = tl.program_id(0)
    if not WIDTH:
        start = tl.load(cu + r)
        count = tl.load(cu + r + 1) - start
        if count == 0:
            return
    src = tl.load(meta + r * (N + 2) + N + 1)
    if WIDTH:
        _write_state(
            ids, x, meta, forks, write, tokens, conv, lengths, r, r * WIDTH, 1, src, STRIDE, WIDTH, N, C, W, BLOCK
        )
    else:
        _write_state(ids, x, meta, forks, write, tokens, conv, lengths, r, start, count, src, STRIDE, 1, N, C, W, BLOCK)


class PleWorkspace(NamedTuple):
    meta: torch.Tensor
    forks: torch.Tensor | None
    positions: torch.Tensor | None
    width: int


def prepare_ple(
    ids: torch.Tensor,
    states: Mapping[str, torch.Tensor],
    batch: Qwen4Batch,
    multipliers: torch.Tensor,
    sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos: int,
    first_row: int,
) -> tuple[torch.Tensor, PleWorkspace]:
    tokens, conv, lengths = states["ple_tokens"], states["ple_conv"], states["ple_length"]
    requests = batch.read.numel()
    n = tokens.size(-1)
    stride, window, channels = conv.shape[1:]
    if batch.verify_width > stride:
        raise ValueError("PLE checkpoint capacity is smaller than the verification width")
    meta = tokens.new_empty(requests, n + 2, dtype=torch.int64)
    forks = conv.new_empty(requests, window, channels) if requests > 1 else None
    # Decode graphs have no persistent cu_seqlens. Each verification request
    # occupies a fixed run of consecutive tokens, including graph padding.
    width = batch.verify_width or (1 if all(count == 1 for count in batch.counts) else 0)
    positions = None if width else batch.cu_seqlens.new_empty(ids.numel(), 2)
    indices = multipliers.new_empty(ids.numel(), sizes.numel())
    _ple_ngram_ids_kernel[(ids.numel(),)](
        ids,
        tokens,
        conv,
        lengths,
        batch.read,
        batch.write,
        batch.initial,
        batch.accepted_offset,
        meta,
        forks,
        multipliers,
        sizes,
        offsets,
        batch.cu_seqlens,
        indices,
        positions,
        first_row,
        requests,
        requests.bit_length(),
        stride,
        window * channels,
        triton.next_power_of_2(requests),
        eos,
        n,
        sizes.numel() // n,
        triton.next_power_of_2(sizes.numel()),
        width,
    )
    return indices, PleWorkspace(meta, forks, positions, width)


def ple_gate_conv(
    kv: torch.Tensor,
    residual: torch.Tensor,
    norm_key: torch.Tensor,
    norm_query: torch.Tensor,
    norm_conv: torch.Tensor,
    eps: float,
    weights: torch.Tensor,
    ids: torch.Tensor,
    states: Mapping[str, torch.Tensor],
    batch: Qwen4Batch,
    workspace: PleWorkspace,
) -> torch.Tensor:
    meta, forks, positions, width = workspace
    rows, channels = residual.shape
    hidden = kv.size(-1) - channels
    gated = torch.empty_like(residual)
    normed = torch.empty_like(residual)
    _ple_gate_kernel[(rows, channels // hidden)](
        kv,
        residual,
        norm_key,
        norm_query,
        norm_conv,
        gated,
        normed,
        eps,
        hidden,
        channels,
        triton.next_power_of_2(hidden),
    )
    blocks = triton.cdiv(channels, _BLOCK_C)
    tokens, conv, lengths = states["ple_tokens"], states["ple_conv"], states["ple_length"]
    stride, window = conv.shape[1:3]
    n = tokens.size(-1)
    _ple_causal_conv_kernel[(rows, blocks)](
        normed,
        weights,
        gated,
        residual,
        positions,
        meta,
        forks,
        ids,
        batch.write,
        tokens,
        conv,
        lengths,
        stride,
        width,
        n,
        channels,
        window,
        weights.size(0),
        _BLOCK_C,
    )
    # Multi-token rows must all finish reading their previous window first.
    if width != 1:
        _ple_writeback_kernel[(batch.write.numel(), blocks)](
            ids,
            normed,
            meta,
            forks,
            batch.write,
            batch.cu_seqlens,
            tokens,
            conv,
            lengths,
            stride,
            width,
            n,
            channels,
            window,
            _BLOCK_C,
        )
    return gated
