# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 The xLLM Authors.

"""Adapt the vLLM-Ascend Engram lookback gather to xLLM's SWA ring cache."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["num_tokens", "history_rows", "table_rows", "table_cols", "num_slots"])
def _gather_lookback_kernel(
    compressed,
    positions,
    request_ids,
    query_start_loc,
    token_map,
    history,
    history_positions,
    block_table,
    cache,
    output,
    num_tokens,
    history_rows,
    table_rows,
    table_cols,
    num_slots,
    history_stride_row,
    history_stride_col,
    history_position_stride,
    table_stride_row,
    table_stride_col,
    VOCAB: tl.constexpr,
    IMAGE_SENTINEL: tl.constexpr,
    IMAGE_PAD: tl.constexpr,
    HISTORY_DEPTH: tl.constexpr,
    RING_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    shift = tl.program_id(1)
    valid = token < num_tokens
    req = tl.load(request_ids + token, valid, other=0)
    start_row = tl.load(query_start_loc + req, valid, other=0)
    start_row = tl.minimum(tl.maximum(start_row, 0), num_tokens - 1)
    chunk_start = tl.load(positions + start_row, valid, other=0)
    lookback = tl.load(positions + token, valid, other=0) - shift
    in_batch = lookback >= chunk_start
    batch_row = tl.maximum(token - shift, 0)
    source = tl.load(compressed + batch_row, valid & in_batch, other=0)

    known = tl.full((BLOCK,), False, tl.int1)
    if HISTORY_DEPTH > 0:
        col = chunk_start - 1 - lookback
        row = tl.minimum(req, history_rows - 1)
        in_window = valid & ~in_batch & (col >= 0) & (col < HISTORY_DEPTH)
        if history_positions is not None:
            start = tl.load(history_positions + row * history_position_stride, valid, other=-1)
            in_window &= (start < 0) | (start == chunk_start)
        safe_col = tl.minimum(tl.maximum(col, 0), HISTORY_DEPTH - 1)
        previous = tl.load(history + row * history_stride_row + safe_col * history_stride_col, in_window, other=-1)
        known = in_window & (previous >= 0)
        safe_token = tl.minimum(tl.maximum(previous, 0), VOCAB - 1)
        mapped = tl.load(token_map + safe_token, known, other=0)
        mapped = tl.where((previous == IMAGE_SENTINEL) | (previous == IMAGE_PAD), -1, mapped)
        source = tl.where(known, mapped, source)

    if cache is not None:
        need_cache = valid & ~in_batch & ~known
        # Positions are absolute. The C++ writer wraps the SWA table.
        pos = tl.maximum(lookback, 0)
        col = (pos // RING_BLOCK) % table_cols
        row = tl.minimum(req, table_rows - 1)
        block = tl.load(block_table + row * table_stride_row + col * table_stride_col, need_cache, other=-1)
        slot = tl.maximum(block.to(tl.int64), 0) * RING_BLOCK + pos % RING_BLOCK
        slot = tl.minimum(slot, num_slots - 1)
        cached = tl.load(cache + slot, need_cache & (block >= 0), other=-1)
        source = tl.where(need_cache, cached, source)

    tl.store(output + shift * num_tokens + token, tl.where(lookback < 0, -1, source), valid)


def gather_engram_lookbacks(
    compressed: torch.Tensor,
    positions: torch.Tensor,
    request_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    token_map: torch.Tensor,
    history: torch.Tensor | None,
    history_positions: torch.Tensor | None,
    block_table: torch.Tensor | None,
    cache: torch.Tensor | None,
    ring_block: int,
    num_shifts: int,
    image_sentinel: int,
    image_pad: int,
) -> torch.Tensor:
    """Resolve the current and earlier tokens once for all Engram layers."""
    num_tokens = compressed.numel()
    output = torch.empty((num_shifts, num_tokens), dtype=compressed.dtype, device=compressed.device)
    block = 64
    _gather_lookback_kernel[(triton.cdiv(num_tokens, block), num_shifts)](
        compressed,
        positions,
        request_ids,
        query_start_loc,
        token_map,
        history,
        history_positions,
        block_table,
        cache if block_table is not None else None,
        output,
        num_tokens,
        history.shape[0] if history is not None else 0,
        block_table.shape[0] if block_table is not None else 0,
        block_table.shape[1] if block_table is not None else 0,
        cache.numel() if cache is not None else 0,
        *(history.stride() if history is not None else (0, 0)),
        history_positions.stride(0) if history_positions is not None else 0,
        *(block_table.stride() if block_table is not None else (0, 0)),
        VOCAB=token_map.numel(),
        IMAGE_SENTINEL=image_sentinel,
        IMAGE_PAD=image_pad,
        HISTORY_DEPTH=history.shape[1] if history is not None else 0,
        RING_BLOCK=ring_block,
        BLOCK=block,
    )
    return output
