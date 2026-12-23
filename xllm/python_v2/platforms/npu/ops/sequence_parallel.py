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

"""FlashComm token collectives and variable-size expert dispatch."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch

from xllm.python_v2.platforms.npu.execution_metadatas.sequence_parallel import EpSpTokenLayout, SpMetadata

from .distributed import communication as distributed


def sp_local_rows(num_tokens: int, tp_size: int) -> int:
    """Return the padded number of rows owned by one TP rank."""
    return SpMetadata.from_execution_rows(num_tokens, tp_size, 0).local_rows


def _pad_rows(tensor: torch.Tensor, rows: int) -> torch.Tensor:
    if tensor.shape[0] == rows:
        return tensor.contiguous()
    if tensor.shape[0] > rows:
        raise ValueError(f"cannot shrink {tensor.shape[0]} rows to sequence-parallel capacity {rows}")
    padded = tensor.new_zeros((rows, *tensor.shape[1:]))
    padded[: tensor.shape[0]].copy_(tensor)
    return padded


def _coerce_layout(
    layout_or_execution_rows: SpMetadata | int,
    tp_size: int | None,
    tp_rank: int | None,
) -> SpMetadata:
    if isinstance(layout_or_execution_rows, SpMetadata):
        if tp_size is not None or tp_rank is not None:
            raise TypeError("TP arguments cannot be combined with SpMetadata")
        return layout_or_execution_rows
    if tp_size is None or tp_rank is None:
        raise TypeError("sequence-parallel TP size and rank are required")
    return SpMetadata.from_execution_rows(layout_or_execution_rows, tp_size, tp_rank)


def sp_shard(
    tensor: torch.Tensor,
    layout_or_tp_size: SpMetadata | int | None = None,
    tp_rank: int | None = None,
    *,
    tp_size: int | None = None,
) -> torch.Tensor:
    """Split full token rows across TP ranks and zero-pad the tail.

    The integer form is retained for callers outside the model execution
    path. New code should pass a :class:`SpMetadata` instance.
    """
    if tensor.ndim == 0:
        raise ValueError("sequence-parallel tensors must have a token dimension")
    if layout_or_tp_size is None:
        if tp_size is None:
            raise TypeError("sequence-parallel TP size is required")
        layout_or_tp_size = tp_size
    elif tp_size is not None:
        raise TypeError("TP size cannot be provided twice")
    if isinstance(layout_or_tp_size, SpMetadata):
        layout = _coerce_layout(layout_or_tp_size, None, None)
    else:
        if tp_rank is None:
            raise TypeError("sequence-parallel TP rank is required")
        layout = SpMetadata.from_execution_rows(tensor.shape[0], layout_or_tp_size, tp_rank)
    if tensor.shape[0] > layout.execution_rows:
        raise ValueError(
            f"cannot shard {tensor.shape[0]} rows into sequence-parallel execution capacity {layout.execution_rows}"
        )
    local = tensor[layout.local_offset : layout.local_offset + layout.local_rows]
    return _pad_rows(local, layout.local_rows)


def sp_all_gather(
    local: torch.Tensor,
    layout_or_num_tokens: SpMetadata | int | None = None,
    tp_size: int | None = None,
    *,
    num_tokens: int | None = None,
) -> torch.Tensor:
    """Gather local token rows and trim the structural TP padding."""
    if local.ndim == 0:
        raise ValueError("sequence-parallel tensors must have a token dimension")
    if layout_or_num_tokens is None:
        if num_tokens is None:
            raise TypeError("sequence-parallel token count or metadata is required")
        layout_or_num_tokens = num_tokens
    elif num_tokens is not None:
        raise TypeError("token count cannot be provided twice")
    if isinstance(layout_or_num_tokens, SpMetadata):
        if tp_size is not None:
            raise TypeError("TP size cannot be combined with SpMetadata")
        layout = _coerce_layout(layout_or_num_tokens, None, None)
    else:
        if tp_size is None:
            raise TypeError("sequence-parallel TP size is required")
        layout = SpMetadata.from_execution_rows(layout_or_num_tokens, tp_size, 0)
    if local.shape[0] != layout.local_rows:
        raise ValueError(f"expected {layout.local_rows} local sequence-parallel rows, got {local.shape[0]}")
    if layout.tp_size == 1:
        return local[: layout.execution_rows].contiguous()
    gathered = distributed.tp_all_gather(local.contiguous(), dim=0, world_size=layout.tp_size)
    return gathered[: layout.execution_rows].contiguous()


def sp_reduce_scatter(
    full_partial: torch.Tensor,
    layout_or_tp_size: SpMetadata | int | None = None,
    *,
    tp_size: int | None = None,
) -> torch.Tensor:
    """Reduce full token rows across TP and return each rank's token shard."""
    if full_partial.ndim == 0:
        raise ValueError("sequence-parallel tensors must have a token dimension")
    if layout_or_tp_size is None:
        if tp_size is None:
            raise TypeError("sequence-parallel TP size or metadata is required")
        layout_or_tp_size = tp_size
    elif tp_size is not None:
        raise TypeError("TP size cannot be provided twice")
    if isinstance(layout_or_tp_size, SpMetadata):
        layout = _coerce_layout(layout_or_tp_size, None, None)
    else:
        layout = SpMetadata.from_execution_rows(full_partial.shape[0], layout_or_tp_size, 0)
    if full_partial.shape[0] > layout.execution_rows:
        raise ValueError(
            f"cannot reduce-scatter {full_partial.shape[0]} rows into sequence-parallel execution capacity "
            f"{layout.execution_rows}"
        )
    padded = _pad_rows(full_partial, layout.padded_rows)
    if layout.tp_size == 1:
        return padded[: layout.local_rows].contiguous()
    return distributed.reduce_scatter(padded, layout.tp_size, "tp")


def _ep_source_tokens(hidden: torch.Tensor, metadata: SpMetadata) -> torch.Tensor:
    layout = cast(EpSpTokenLayout, metadata.ep_layout)
    if not layout.compacted or layout.active_rows == metadata.local_rows:
        return hidden
    if layout.active_rows == 0:
        return hidden.new_zeros((1, *hidden.shape[1:]))
    return hidden.narrow(0, 0, layout.active_rows)


def _ep_restore_tokens(output: torch.Tensor, metadata: SpMetadata) -> torch.Tensor:
    layout = cast(EpSpTokenLayout, metadata.ep_layout)
    expected_rows = max(1, layout.active_rows) if layout.compacted else metadata.local_rows
    if output.ndim == 0 or output.shape[0] != expected_rows:
        raise ValueError(
            "SP compacted output rows do not match the valid layout: "
            f"expected {expected_rows}, got {output.shape[0] if output.ndim else 0}"
        )
    if not layout.compacted or layout.active_rows == metadata.local_rows:
        return output
    restored = output.new_zeros((metadata.local_rows, *output.shape[1:]))
    if layout.active_rows:
        restored[: layout.active_rows].copy_(output[: layout.active_rows])
    return restored


def ep_gather_tokens(hidden: torch.Tensor, metadata: SpMetadata) -> torch.Tensor:
    """Gather valid SP prefixes across EP, retaining graph capacities."""
    layout = cast(EpSpTokenLayout, metadata.ep_layout)
    source = _ep_source_tokens(hidden, metadata)
    if not layout.variable:
        return distributed.all_gather(source, dim=0, world_size=len(layout.dispatch_counts), group_name="moe_ep")
    return distributed.all_gather_variable(source, layout.dispatch_counts, layout.ep_rank, "moe_ep")


def ep_reduce_scatter(output: torch.Tensor, metadata: SpMetadata) -> torch.Tensor:
    """Sum EP expert contributions and restore this rank's SP capacity."""
    layout = cast(EpSpTokenLayout, metadata.ep_layout)
    expected_rows = sum(layout.dispatch_counts)
    if output.ndim == 0 or output.shape[0] != expected_rows:
        raise ValueError(
            "EP/SP MoE output rows do not match the gathered layout: "
            f"expected {expected_rows}, got {output.shape[0] if output.ndim else 0}"
        )
    if not layout.variable:
        reduced = distributed.reduce_scatter(output, len(layout.dispatch_counts), "moe_ep")
    else:
        padded = output.new_zeros((layout.dispatch_rows * len(layout.dispatch_counts), *output.shape[1:]))
        source_offset = 0
        for rank, row_count in enumerate(layout.dispatch_counts):
            source = output.narrow(0, source_offset, row_count)
            padded.narrow(0, rank * layout.dispatch_rows, row_count).copy_(source)
            source_offset += row_count
        reduced = distributed.reduce_scatter(padded, len(layout.dispatch_counts), "moe_ep")
        reduced = reduced[: layout.dispatch_counts[layout.ep_rank]].contiguous()
    return _ep_restore_tokens(reduced, metadata)


def ep_apply_local(
    hidden: torch.Tensor,
    metadata: SpMetadata,
    operation: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Run local expert work on valid rows and restore the SP capacity."""
    layout = cast(EpSpTokenLayout, metadata.ep_layout)
    source = _ep_source_tokens(hidden, metadata)
    if layout.compacted and layout.active_rows == 0:
        return torch.zeros_like(hidden)
    return _ep_restore_tokens(operation(source), metadata)
