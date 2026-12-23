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

"""Build request-scoped GBSA pages and per-query LightningIndexer V1 inputs."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class PrefillPages(NamedTuple):
    table: torch.Tensor
    v1_table: torch.Tensor
    visible: torch.Tensor
    request_ids: torch.Tensor
    query_lengths: torch.Tensor
    key_lengths: torch.Tensor
    weights: torch.Tensor


@triton.jit
def _qsa_prepare_prefill_pages_kernel(
    descriptors,
    slots,
    history,
    pages,
    v1_pages,
    visible,
    request_ids,
    query_lengths,
    key_lengths,
    weights,
    batch,
    rows,
    first_end,
    width,
    history_stride,
    column_stride,
    SINGLE: tl.constexpr,
    PAGE: tl.constexpr,
    RATIO: tl.constexpr,
    SUBPAGES: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    PAGE_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    request = pid % batch
    offset = (pid // batch) * ROW_BLOCK
    if SINGLE:
        start = 0
        count = rows
        end = first_end
    else:
        start = tl.load(descriptors + request * 3)
        count = tl.load(descriptors + request * 3 + 1)
        end = tl.load(descriptors + request * 3 + 2)

    # Each tile belongs to just one request, even with partially filled pages.
    # The first tile also initializes the GBSA row for zero-query requests.
    if (offset < count) | (offset == 0):
        local = offset + tl.arange(0, ROW_BLOCK)
        row = start + local
        valid = local < count
        position = end - count + local
        tl.store(visible + row, position + 1, mask=valid)
        tl.store(request_ids + row, request, mask=valid)
        tl.store(query_lengths + row, row + 1, mask=valid)
        tl.store(key_lengths + row, (position + 1) // RATIO, mask=valid)
        head = tl.arange(0, HEAD_BLOCK)
        tl.store(weights + row[:, None] * HEADS + head[None, :], 1.0, valid[:, None] & (head[None, :] < HEADS))

        # A single column bound lets Ascend lower the mask to a bounded load.
        # Masking after the strided read can cross the end of the slot buffer.
        live_pages = tl.where(count > 0, (end + PAGE - 1) // PAGE, 0)
        for base in range(0, width, PAGE_BLOCK):
            col = base + tl.arange(0, PAGE_BLOCK)
            live = col < live_pages
            if end == count:
                slot = tl.load(slots + start + col * PAGE, mask=live, other=0)
                physical = (tl.maximum(slot, 0) // PAGE).to(tl.int32)
            else:
                src = history + request * history_stride + col * column_stride
                physical = tl.load(src, mask=live, other=0).to(tl.int32)
            if offset == 0:
                tl.store(pages + request * width + col, physical, mask=col < width)
            compressed = physical * SUBPAGES + (RATIO - 1)
            dst = v1_pages + row[:, None] * width + col[None, :]
            tl.store(
                dst,
                tl.broadcast_to(compressed[None, :], (ROW_BLOCK, PAGE_BLOCK)),
                mask=valid[:, None] & (col[None, :] < width),
            )


def prepare_prefill_pages(
    lengths: list[tuple[int, int]],
    table: torch.Tensor | None,
    slots: torch.Tensor,
    page: int,
    ratio: int,
    subpages: int,
    heads: int,
) -> PrefillPages | None:
    """Prepare one forward from (query count, total KV length) per request.

    First chunks can recover every page from raw slots. Continuations require
    a request-indexed device table containing the complete historical prefix.
    """
    if (
        not lengths
        or slots.device.type not in ("npu", "privateuseone")
        or slots.ndim != 1
        or not slots.is_contiguous()
        or slots.dtype not in (torch.int32, torch.int64)
        or (page, ratio, subpages) != (128, 4, 6)
        or not 1 <= heads <= 32
        or any(not 0 <= count <= end <= (1 << 23) for count, end in lengths)
    ):
        return None
    batch = len(lengths)
    rows = sum(count for count, _ in lengths)
    width = triton.cdiv(max(end for _, end in lengths), page)
    if not rows or rows != slots.numel() or max(rows, batch) * max(width, heads) >= 1 << 31:
        return None
    history_end = max((end for count, end in lengths if 0 < count < end), default=0)
    if history_end and (
        table is None
        or table.device != slots.device
        or table.dtype not in (torch.int32, torch.int64)
        or table.ndim != 2
        or table.size(0) < batch
        or table.size(1) < triton.cdiv(history_end, page)
    ):
        return None

    device = slots.device
    history = table if history_end else None
    # A single request needs no descriptor upload. Otherwise send three host
    # integers per request in one transfer, independent of the token count.
    descriptors = slots
    if batch > 1:
        spans = []
        start = 0
        for count, end in lengths:
            spans.append((start, count, end))
            start += count
        descriptors = torch.tensor(spans, dtype=torch.int32, pin_memory=True, device="cpu").to(
            device, non_blocking=True
        )

    pages = torch.empty((batch, width), dtype=torch.int32, device=device)
    v1_pages = torch.empty((rows, width), dtype=torch.int32, device=device)
    vectors = torch.empty((4, rows), dtype=torch.int32, device=device)
    weights = torch.empty((rows, heads), dtype=torch.bfloat16, device=device)
    result = PrefillPages(pages, v1_pages, *vectors.unbind(0), weights)
    row_block = 32
    grid = (batch * triton.cdiv(max(count for count, _ in lengths), row_block),)
    _qsa_prepare_prefill_pages_kernel[grid](
        descriptors,
        slots,
        history if history is not None else slots,
        *result,
        batch,
        rows,
        lengths[0][1],
        width,
        history.stride(0) if history is not None else 0,
        history.stride(1) if history is not None else 0,
        SINGLE=batch == 1,
        PAGE=page,
        RATIO=ratio,
        SUBPAGES=subpages,
        HEADS=heads,
        HEAD_BLOCK=triton.next_power_of_2(heads),
        ROW_BLOCK=row_block,
        PAGE_BLOCK=128,
    )
    return result
