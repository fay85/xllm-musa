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

from dataclasses import dataclass
from typing import Sequence

import torch

from xllm.python import distributed
from typing import Any

from xllm.python.model_executor.forward_context import get_forward_context

_DSA_CP_INT64_PINNED_POOL: dict[tuple[torch.device, int], list[tuple[torch.Tensor, Any]]] = {}


def _upload_int64_vector_async(device: torch.device, values: list[int]) -> torch.Tensor:
    """Upload a small host int64 index vector to NPU without blocking the stream."""
    source = torch.tensor(values, dtype=torch.int64, device="cpu")
    if device.type != "npu":
        return source.to(device)
    key = (device, len(values))
    uploads = _DSA_CP_INT64_PINNED_POOL.setdefault(key, [])
    for staged, completed in uploads:
        if completed.query():
            break
    else:
        staged = torch.empty((len(values),), dtype=torch.int64, device="cpu", pin_memory=True)
        completed = torch.npu.Event()
        uploads.append((staged, completed))
    staged.copy_(source)
    dst = torch.empty((len(values),), dtype=torch.int64, device=device)
    dst.copy_(staged, non_blocking=True)
    completed.record(torch.npu.current_stream(device))
    return dst


@dataclass(frozen=True)
class DsaCpContext:
    world_size: int
    rank: int
    num_tokens: int
    tokens_per_rank: int
    start: int
    end: int
    global_q_lens: tuple[int, ...]
    local_q_lens: tuple[int, ...]
    query_suffix: tuple[int, ...]

    def shard(self, tensor: torch.Tensor) -> torch.Tensor:
        """Select valid query rows; collective padding is added only at exit."""
        return tensor[self.start : self.end]

    def local_context_lengths(self, global_lengths: torch.Tensor) -> torch.Tensor:
        if all(length == 1 for length in self.global_q_lens):
            # Decode graph rows are fixed, but KV lengths change at replay.
            # Build the owner mask on device without copying host constants.
            rows = torch.arange(len(self.global_q_lens), device=global_lengths.device)
            active = (rows >= self.start) & (rows < self.end)
            return torch.where(active, global_lengths.reshape(-1), 0)
        suffix = global_lengths.new_tensor(self.query_suffix)
        lengths = (global_lengths.reshape(-1) - suffix).clamp_min(0)
        active = global_lengths.new_tensor(self.local_q_lens) > 0
        return torch.where(active, lengths, 0)

    def local_context_lengths_host(self, global_lengths_host: Sequence[int]) -> tuple[int, ...]:
        if len(global_lengths_host) != len(self.global_q_lens):
            return ()
        if all(length == 1 for length in self.global_q_lens):
            return tuple(
                int(length) if self.start <= row < self.end else 0
                for row, length in enumerate(global_lengths_host)
            )
        return tuple(
            max(int(length) - int(suffix), 0) if int(local_q) > 0 else 0
            for length, suffix, local_q in zip(global_lengths_host, self.query_suffix, self.local_q_lens)
        )

    def restore_tp_heads(self, local_output: torch.Tensor) -> torch.Tensor:
        """Exchange local tokens/all heads for global tokens/local heads."""
        tokens, heads, width = local_output.shape
        if heads % self.world_size or tokens != self.end - self.start:
            raise ValueError("DSA CP output does not match its token/head plan")
        padded = local_output.new_zeros((self.tokens_per_rank, heads, width))
        padded[:tokens] = local_output
        local_heads = heads // self.world_size
        send = (
            padded.view(self.tokens_per_rank, self.world_size, local_heads, width)
            .permute(1, 0, 2, 3)
            .contiguous()
            .view(-1, local_heads, width)
        )
        received = distributed.all_to_all(send, self.world_size, "tp")
        return received[: self.num_tokens]


@dataclass(frozen=True)
class DsaCpRuntime:
    """One forward's shared plan and device-side causal lengths."""

    plan: DsaCpContext
    local_context_lengths: torch.Tensor
    local_context_lengths_host: tuple[int, ...] = ()


def get_current_dsa_cp_runtime() -> DsaCpRuntime | None:
    """Read the query plan owned by the current forward, if CP is enabled."""
    runtime = get_forward_context().layer_shared_cache.get(DsaCpRuntime)
    if runtime is not None and not isinstance(runtime, DsaCpRuntime):
        raise TypeError("Invalid DSA CP forward context")
    return runtime


def get_dsa_cp_runtime(num_tokens: int, world_size: int, rank: int) -> DsaCpRuntime:
    """Build once per ForwardContext; no layer repeats D2H or constant H2D."""
    context = get_forward_context()
    runtime = get_current_dsa_cp_runtime()
    if runtime is None:
        dsa = context.metadata.dsa_metadata
        # Decode ACL graphs have one query per persistent request row. Only
        # inspect the static extent; .tolist() would synchronize in capture.
        if getattr(dsa, "is_acl_graph", False):
            q_lens = [1] * dsa.seq_lens_q.numel()
        else:
            host_q_lens = getattr(dsa, "query_lengths_host", ())
            if host_q_lens and len(host_q_lens) == int(dsa.seq_lens_q.numel()) and sum(host_q_lens) <= num_tokens:
                q_lens = list(host_q_lens)
            else:
                q_lens = dsa.seq_lens_q.tolist()
        plan = build_dsa_cp_context(num_tokens, q_lens, world_size, rank)
        global_lengths = torch.as_tensor(dsa.seq_lens, device=context.device)
        host_global = getattr(dsa, "context_lengths_host", ())
        host_local = (
            plan.local_context_lengths_host(host_global)
            if host_global and not getattr(dsa, "is_acl_graph", False)
            else ()
        )
        runtime = DsaCpRuntime(plan, plan.local_context_lengths(global_lengths), host_local)
        # Graph entries reuse execution_contexts between warmup and capture.
        # Cache in this ForwardContext so length arithmetic is captured anew
        # and reads the persistent device lengths on every graph replay.
        context.layer_shared_cache[DsaCpRuntime] = runtime
    return runtime


def build_dsa_cp_context(
    num_tokens: int,
    q_lens: Sequence[int],
    world_size: int,
    rank: int,
) -> DsaCpContext:
    """Intersect each packed request with a contiguous, equally padded TP slice."""
    if world_size <= 0 or not 0 <= rank < world_size or num_tokens < 0:
        raise ValueError("Invalid DSA CP topology or token count")
    lengths = tuple(int(value) for value in q_lens)
    if any(value < 0 for value in lengths) or sum(lengths) > num_tokens:
        raise ValueError("DSA CP query lengths exceed the packed token buffer")
    per_rank = (num_tokens + world_size - 1) // world_size
    actual_tokens = sum(lengths)
    start = min(rank * per_rank, actual_tokens)
    end = min((rank + 1) * per_rank, actual_tokens)
    local_lengths, suffix = [], []
    offset = 0
    for length in lengths:
        query_end = offset + length
        local_start = min(max(offset, start), end)
        local_end = min(max(query_end, start), end)
        local_lengths.append(local_end - local_start)
        suffix.append(max(0, query_end - local_end))
        offset = query_end
    return DsaCpContext(
        world_size, rank, num_tokens, per_rank, start, end, lengths, tuple(local_lengths), tuple(suffix)
    )
