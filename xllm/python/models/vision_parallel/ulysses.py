# Copyright 2026 The xLLM Authors. All Rights Reserved.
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

"""Ulysses sequence-parallel layouts, QKV/attention resharding, and runtime batch contexts."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from xllm.python import distributed as _default_distributed

from .vision_config import EncoderCommGroup, SequenceParallelLayout


def _dist_mod() -> Any:
    pkg = sys.modules.get("xllm.python.models.vision_parallel")
    return getattr(pkg, "distributed", _default_distributed)


def _group_all_gather(tensor: torch.Tensor, *, world_size: int, comm_group: EncoderCommGroup = "tp") -> torch.Tensor:
    if world_size <= 1:
        return tensor
    contig, dist = tensor.contiguous(), _dist_mod()
    if comm_group == "tp":
        return dist.tp_all_gather(contig, dim=0, world_size=world_size)
    return dist.all_gather(contig, dim=0, world_size=world_size, group_name=comm_group)


def build_sp_layout(
    total_patches: int,
    *,
    merge_unit: int,
    rank: int,
    world_size: int,
    comm_group: EncoderCommGroup = "tp",
    num_heads: int = 0,
    allow_head_padding: bool = False,
) -> SequenceParallelLayout:
    """Build a spatial-merge-aligned, optionally head-padded sequence-parallel layout."""
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError(f"vision encoder SP rank and size are invalid: {rank}/{world_size}")
    if merge_unit <= 0 or total_patches < 0 or total_patches % merge_unit != 0:
        raise ValueError(f"vision encoder SP total_patches ({total_patches}) must be a multiple of {merge_unit}")
    if num_heads > 0 and num_heads % world_size != 0 and not allow_head_padding:
        raise ValueError(f"vision encoder SP requires num_heads ({num_heads}) divisible by world_size ({world_size})")

    total_out_tokens = total_patches // merge_unit
    local_out_tokens = (total_out_tokens + world_size - 1) // world_size
    local_patches = local_out_tokens * merge_unit
    patch_start = min(rank * local_patches, total_patches)
    return SequenceParallelLayout(
        rank=rank,
        world_size=world_size,
        total_patches=total_patches,
        local_patches=local_patches,
        total_out_tokens=total_out_tokens,
        local_out_tokens=local_out_tokens,
        patch_start=patch_start,
        patch_end=min(patch_start + local_patches, total_patches),
        comm_group=comm_group,
        num_heads=num_heads,
        allow_head_padding=allow_head_padding,
    )


def shard_sequence_tensor(tensor: torch.Tensor, layout: SequenceParallelLayout, *, dim: int = 0) -> torch.Tensor:
    """Slice this rank's sequence shard along ``dim`` and zero-pad (complex64-safe on Ascend NPU)."""
    ndim = tensor.ndim
    norm_dim = dim + ndim if dim < 0 else dim
    if not 0 <= norm_dim < ndim or tensor.size(norm_dim) != layout.total_patches:
        raise ValueError(
            f"sequence tensor shape {tuple(tensor.shape)} invalid for dim={dim}, total={layout.total_patches}"
        )
    valid_len = layout.patch_end - layout.patch_start
    local = tensor.narrow(norm_dim, layout.patch_start, valid_len)
    pad_len = layout.local_patches - valid_len
    if pad_len == 0:
        return local
    if local.is_complex():
        real_view = torch.view_as_real(local)
        real_pad = [0] * (2 * real_view.ndim)
        real_pad[2 * (real_view.ndim - norm_dim - 1) + 1] = pad_len
        return torch.view_as_complex(F.pad(real_view, real_pad, mode="constant", value=0.0))
    pad_spec = [0] * (2 * ndim)
    pad_spec[2 * (ndim - norm_dim - 1) + 1] = pad_len
    return F.pad(local, pad_spec, mode="constant", value=0)


def ulysses_qkv_all_to_all(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layout: SequenceParallelLayout,
    *,
    allow_head_padding: bool = False,
    pad_head_dim_to: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reshard packed Q/K/V from ``(local_patches, H, D)`` to ``(total_patches, H_active, D_pad)``."""
    if q.ndim != 3 or k.shape != q.shape or v.shape != q.shape or q.shape[0] != layout.local_patches:
        raise ValueError("Ulysses QKV all-to-all expects matching 3D [local_patches, heads, dim] tensors")
    world_size, num_heads, head_dim = layout.world_size, q.shape[1], q.shape[2]
    target_dim = head_dim if pad_head_dim_to is None else pad_head_dim_to
    if target_dim < head_dim:
        raise ValueError(f"pad_head_dim_to ({target_dim}) must be >= head_dim ({head_dim})")
    if num_heads % world_size != 0 and not (allow_head_padding or layout.allow_head_padding):
        raise ValueError(f"Ulysses QKV heads {num_heads} must be divisible by world_size {world_size}")

    if world_size == 1:
        q_o, k_o, v_o = q[: layout.total_patches], k[: layout.total_patches], v[: layout.total_patches]
        if target_dim > head_dim:
            pad_d = target_dim - head_dim
            return F.pad(q_o, (0, pad_d)), F.pad(k_o, (0, pad_d)), F.pad(v_o, (0, pad_d))
        return q_o.contiguous(), k_o.contiguous(), v_o.contiguous()

    local_heads = (num_heads + world_size - 1) // world_size
    pad_heads = local_heads * world_size - num_heads
    active_heads = max(0, min(num_heads - layout.rank * local_heads, local_heads))
    stacked = F.pad(torch.stack((q, k, v), dim=0), (0, 0, 0, pad_heads)) if pad_heads else torch.stack((q, k, v))
    resharded = _dist_mod().all_to_all_4D(stacked, 2, 1, layout.comm_group, world_size)
    if active_heads == 0:
        empty = resharded.new_empty((layout.total_patches, 0, target_dim))
        return empty, empty, empty

    unpacked_view = resharded[:, : layout.total_patches, :active_heads, :]
    if target_dim > head_dim:
        out_buf = unpacked_view.new_zeros((3, layout.total_patches, active_heads, target_dim))
        out_buf[..., :head_dim].copy_(unpacked_view)
        return out_buf[0], out_buf[1], out_buf[2]
    unpacked = unpacked_view.contiguous()
    return unpacked[0], unpacked[1], unpacked[2]


def ulysses_attn_out_all_to_all(
    attn_output: torch.Tensor,
    layout: SequenceParallelLayout,
    *,
    total_heads: int | None = None,
    unpad_head_dim: int | None = None,
) -> torch.Tensor:
    """Reshard attention output from ``(total_patches, H_active, D_pad)`` back to ``(local_patches, H*D)``."""
    if attn_output.ndim != 3 or attn_output.shape[0] != layout.total_patches:
        raise ValueError("Ulysses attention output must have shape [total_patches, local_heads, head_dim]")
    if unpad_head_dim is not None and attn_output.shape[2] != unpad_head_dim:
        attn_output = attn_output[..., :unpad_head_dim]

    world_size, head_dim = layout.world_size, attn_output.shape[2]
    out_heads = total_heads if total_heads is not None else (layout.num_heads or attn_output.shape[1] * world_size)
    local_heads = (out_heads + world_size - 1) // world_size
    head_pad = local_heads - attn_output.shape[1]
    if head_pad < 0:
        raise ValueError(f"Ulysses attention output heads {attn_output.shape[1]} exceed local_heads {local_heads}")
    pad_patches = layout.local_patches * world_size - layout.total_patches
    padded = (
        F.pad(attn_output, (0, 0, 0, head_pad, 0, pad_patches))
        if (head_pad > 0 or pad_patches > 0)
        else attn_output.contiguous()
    )
    if world_size == 1:
        return padded[:, :out_heads, :].reshape(layout.local_patches, out_heads * head_dim)

    merged = _dist_mod().all_to_all_4D(padded.unsqueeze(0), 1, 2, layout.comm_group, world_size).squeeze(0)
    return merged[:, :out_heads, :].contiguous().reshape(layout.local_patches, out_heads * head_dim)


def gather_sp_outputs(local_outputs: torch.Tensor, layout: SequenceParallelLayout) -> torch.Tensor:
    """AllGather sequence shards and trim tail padding."""
    if local_outputs.shape[0] != layout.local_out_tokens:
        raise ValueError(f"vision encoder SP local output rows {local_outputs.shape[0]} != {layout.local_out_tokens}")
    if layout.world_size == 1:
        return local_outputs[: layout.total_out_tokens]
    return _group_all_gather(local_outputs, world_size=layout.world_size, comm_group=layout.comm_group)[
        : layout.total_out_tokens
    ]


@dataclass(frozen=True, slots=True)
class VisionBatchContext:
    """Immutable per-call or per-chunk batch context passed to a model's vision ``forward_fn``."""

    grids: tuple[tuple[int, int, int], ...]
    patch_counts: tuple[int, ...]
    output_counts: tuple[int, ...]
    cu_seqlens_end: list[int]
    total_patches: int
    total_out_tokens: int
    sp_layout: SequenceParallelLayout | None = None

    def shard(self, tensor: torch.Tensor, *, dim: int = 0) -> torch.Tensor:
        return tensor if self.sp_layout is None else shard_sequence_tensor(tensor, self.sp_layout, dim=dim)

    def gather(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor if self.sp_layout is None else gather_sp_outputs(tensor, self.sp_layout)
