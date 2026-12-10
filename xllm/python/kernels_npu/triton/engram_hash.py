# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 The xLLM Authors.

"""Vector kernels adapted from vLLM-Ascend for DeepSeek-V4.1 Engram hashing."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["num_tokens", "num_requests"])
def _engram_req_index_kernel(query_start_loc, request_ids, num_tokens, num_requests, BLOCK: tl.constexpr):
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lo = tl.full((BLOCK,), 0, tl.int32)
    hi = tl.full((BLOCK,), num_requests, tl.int32)
    # Upper bound: skip empty sequences with the same cumulative end.
    while tl.sum((lo < hi).to(tl.int32), 0) > 0:
        mid = (lo + hi) // 2
        end = tl.load(query_start_loc + tl.minimum(mid + 1, num_requests), lo < hi, other=0)
        right = token >= end
        active = lo < hi
        lo = tl.where(active & right, mid + 1, lo)
        hi = tl.where(active & ~right, mid, hi)
    tl.store(request_ids + token, tl.minimum(lo, num_requests - 1), token < num_tokens)


@triton.jit(do_not_specialize=["num_tokens"])
def _hash_ids_kernel(
    lookbacks,
    multipliers,
    primes,
    offsets,
    output,
    num_tokens,
    PAD_ID: tl.constexpr,
    DEPTH: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    layer = tl.program_id(1)
    head = tl.arange(0, BLOCK_H)
    valid = token < num_tokens
    current = tl.load(lookbacks + token, valid, other=PAD_ID)
    blocked = current == -1
    multiplier = tl.load(multipliers + layer * (DEPTH + 1))
    rolling = tl.where(blocked, PAD_ID, current) * multiplier
    for shift in tl.static_range(DEPTH):
        previous = tl.load(lookbacks + (shift + 1) * num_tokens + token, valid, other=PAD_ID)
        blocked |= previous == -1
        multiplier = tl.load(multipliers + layer * (DEPTH + 1) + shift + 1)
        rolling ^= tl.where(blocked, PAD_ID, previous) * multiplier
        col = shift * HEADS + head
        table_offset = layer * DEPTH * HEADS + col
        prime = tl.load(primes + table_offset, head < HEADS, other=1)
        offset = tl.load(offsets + table_offset, head < HEADS, other=0)
        remainder = rolling[:, None] % prime[None, :]
        hashed = tl.where(remainder < 0, remainder + prime[None, :], remainder) + offset[None, :]
        out_offset = (token * tl.num_programs(1) + layer)[:, None] * (DEPTH * HEADS) + col[None, :]
        tl.store(output + out_offset, hashed, valid[:, None] & (head[None, :] < HEADS))


def engram_request_indices(query_start_loc: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """Map packed token rows to requests once, before the slot-cache writes."""
    request_ids = torch.empty(num_tokens, dtype=torch.int32, device=query_start_loc.device)
    block = 64
    _engram_req_index_kernel[(triton.cdiv(num_tokens, block),)](
        query_start_loc, request_ids, num_tokens, query_start_loc.numel() - 1, BLOCK=block
    )
    return request_ids


def engram_hash_ids(
    lookbacks: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    """Apply the per-layer rolling XOR hash and write the final int32 bucket ids."""
    num_shifts, num_tokens = lookbacks.shape
    depth = num_shifts - 1
    num_layers, _, heads = primes.shape
    output = torch.empty((num_tokens, num_layers, depth * heads), dtype=torch.int32, device=lookbacks.device)
    block = 32
    _hash_ids_kernel[(triton.cdiv(num_tokens, block), num_layers)](
        lookbacks,
        multipliers,
        primes,
        offsets,
        output,
        num_tokens,
        PAD_ID=pad_id,
        DEPTH=depth,
        HEADS=heads,
        BLOCK_T=block,
        BLOCK_H=triton.next_power_of_2(heads),
    )
    return output
