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

from __future__ import annotations

import torch
import torch.distributed as dist

_GROUPS: dict[str, dist.ProcessGroup] = {}


def register_group(name: str, group: dist.ProcessGroup) -> None:
    if name not in {"tp", "dp", "moe_ep", "moe_tp"}:
        raise ValueError(f"Unsupported NPU group: {name}")
    if name in _GROUPS and _GROUPS[name] is not group:
        raise ValueError(f"NPU process group {name} is already registered")
    _GROUPS[name] = group


def tp_group(device: str) -> dist.ProcessGroup:
    return _group("tp")


def _group(name: str) -> dist.ProcessGroup:
    if name not in _GROUPS:
        raise RuntimeError(f"NPU {name} group must be explicitly initialized")
    return _GROUPS[name]


def all_gather(value: torch.Tensor, *, dim: int, world_size: int, group_name: str = "tp") -> torch.Tensor:
    group = _group(group_name)
    if group.size() != world_size:
        raise ValueError(f"{group_name} group size mismatch")
    # For one row the rank-major buffer already has the requested column
    # order. Avoid the tensor-list collective's per-rank padding and cat.
    gather_columns = value.ndim == 2 and dim in (-1, 1) and value.size(0) == 1
    if value.ndim == 2 and (dim == 0 or gather_columns):
        output = value.new_empty((world_size * value.size(0), value.size(1)))
        dist.all_gather_into_tensor(output, value.contiguous(), group=group)
        return output.view(1, -1) if gather_columns else output
    outputs = [torch.empty_like(value) for _ in range(world_size)]
    dist.all_gather(outputs, value.contiguous(), group=group)
    return torch.cat(outputs, dim=dim)


def tp_all_gather(value: torch.Tensor, *, dim: int, world_size: int) -> torch.Tensor:
    return all_gather(value, dim=dim, world_size=world_size)


def tp_all_reduce(value: torch.Tensor) -> None:
    dist.all_reduce(value, group=_group("tp"))


def dp_all_true(value: bool, *, device: torch.device | str, world_size: int) -> bool:
    group = _group("dp")
    if group.size() != world_size:
        raise ValueError("Data-parallel group size mismatch")
    decision = torch.tensor(int(value), dtype=torch.int32, device=device)
    dist.all_reduce(decision, op=dist.ReduceOp.MIN, group=group)
    return bool(decision.item())


def all_reduce(value: torch.Tensor, group_name: str) -> None:
    dist.all_reduce(value, group=_group(group_name))


def reduce_scatter(x: torch.Tensor, world_size: int, group_name: str) -> torch.Tensor:
    group = _group(group_name)
    if group.size() != world_size or x.size(0) % world_size:
        raise ValueError(f"Invalid {group_name} reduce-scatter partition")
    output = x.new_empty((x.size(0) // world_size, *x.shape[1:]))
    dist.reduce_scatter_tensor(output, x.contiguous(), group=group)
    return output


def all_gather_variable(
    x: torch.Tensor,
    token_counts: tuple[int, ...],
    rank: int,
    group_name: str,
) -> torch.Tensor:
    group = _group(group_name)
    if group.size() != len(token_counts):
        raise RuntimeError(
            f"{group_name} size mismatch: group has {group.size()} ranks, "
            f"but token_counts has {len(token_counts)} entries"
        )
    if not 0 <= rank < len(token_counts):
        raise RuntimeError(f"invalid {group_name} rank {rank}")

    local_tokens = token_counts[rank]
    if local_tokens < 0 or local_tokens > x.shape[0]:
        raise RuntimeError(f"invalid local token count {local_tokens} for input with {x.shape[0]} rows")
    padded_tokens = max(max(token_counts, default=0), 1)
    padded_shape = list(x.shape)
    padded_shape[0] = padded_tokens
    padded = x.new_zeros(padded_shape)
    if local_tokens:
        padded[:local_tokens].copy_(x[:local_tokens])

    chunks = [torch.empty_like(padded) for _ in token_counts]
    dist.all_gather(chunks, padded, group=group)
    valid_chunks = [chunk[:count] for chunk, count in zip(chunks, token_counts) if count]
    if not valid_chunks:
        empty_shape = list(x.shape)
        empty_shape[0] = 0
        return x.new_empty(empty_shape)
    return torch.cat(valid_chunks, dim=0)
