# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""QLI post-processing and causal SWA indices for the xLLM CSA2 layout."""

import torch
import triton
import triton.language as tl

# Share the V4.1 warmup tile across shorter prompts and CP shards. Otherwise
# the first request for each smaller width compiles a new sort during serving.
_MIN_SORT_COLS = 512

# On A3, the batched torch sort wins for large prefill tiles. Count the
# padded columns processed by CANN sort, including masked-out lanes.
_MAX_FUSED_SORT_ELEMENTS = 1 << 18


@triton.jit(do_not_specialize=["offset", "topk"])
def _rebase_picks(
    picks: tl.tensor,
    visible: tl.tensor,
    output: tl.tensor,
    offset: tl.tensor,
    topk: tl.tensor,
    COLS: tl.constexpr,
    SENTINEL: tl.constexpr,
) -> None:
    # One row per program keeps the sort tile independent of the decode bucket.
    row = tl.program_id(0)
    cols = tl.arange(0, COLS)
    addresses = row.to(tl.int64) * topk + cols
    selected = tl.load(picks + addresses, cols < topk, other=-1)
    limit = tl.load(visible + row)
    keys = tl.where((selected >= 0) & (selected < limit), selected.to(tl.float32), SENTINEL)
    sorted_keys = tl.extra.cann.extension.sort(tl.reshape(keys, (1, COLS)), dim=1, descending=False)
    sorted_keys = tl.reshape(sorted_keys, (COLS,))
    indices = tl.where(sorted_keys < SENTINEL, sorted_keys.to(tl.int32) + offset, -1)
    tl.store(output + addresses, indices, cols < topk)


def try_rebase_qli_picks(
    picks: torch.Tensor, visible: torch.Tensor, offset: int, sentinel: float
) -> torch.Tensor | None:
    # Reuse one compiled sort per power-of-two tile as a prompt grows.
    rows, topk = picks.shape
    cols = max(_MIN_SORT_COLS, triton.next_power_of_2(topk))
    if rows * cols > _MAX_FUSED_SORT_ELEMENTS:
        return None
    result = torch.empty_like(picks)
    if rows:
        _rebase_picks[(rows,)](picks, visible, result, offset, topk, COLS=cols, SENTINEL=sentinel)
    return result


@triton.jit(do_not_specialize=["rows"])
def _build_window(
    positions: tl.tensor,
    previous: tl.tensor,
    output: tl.tensor,
    rows: tl.tensor,
    WINDOW: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    COLS: tl.constexpr,
) -> None:
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, COLS)
    position = tl.load(positions + row, row < rows, other=0)
    context = tl.load(previous)
    # On A3 the vector INT64 arithmetic dominates a long prefill. Check the
    # tile on device so graph replay can still take either branch on new data.
    if (tl.min(position, 0) >= 0) & (tl.max(position, 0) < (1 << 30)) & (context >= 0) & (context < (1 << 30)):
        pos32 = position.to(tl.int32)
        first_position = pos32 - WINDOW + 1
        first_index = pos32 - context.to(tl.int32) + 1
        relative = first_index[:, None] + cols[None, :]
        indices = tl.where(cols[None, :] >= -first_position[:, None], relative, -1).to(tl.int64)
    else:
        absolute = (position - WINDOW + 1)[:, None] + cols[None, :]
        indices = tl.where(absolute >= 0, absolute - context + WINDOW, -1)

    addresses = row.to(tl.int64)[:, None] * WINDOW + cols[None, :]
    tl.store(output + addresses, indices, (row < rows)[:, None] & (cols < WINDOW)[None, :])


def build_window_indices(positions: torch.Tensor, previous: torch.Tensor, window: int) -> torch.Tensor:
    rows = positions.numel()
    result = torch.empty((rows, window), dtype=torch.int64, device=positions.device)
    if rows:
        cols = triton.next_power_of_2(window)
        block_rows = min(16, triton.next_power_of_2(rows), 2048 // cols)
        _build_window[(triton.cdiv(rows, block_rows),)](
            positions, previous, result, rows, WINDOW=window, BLOCK_ROWS=block_rows, COLS=cols
        )
    return result
