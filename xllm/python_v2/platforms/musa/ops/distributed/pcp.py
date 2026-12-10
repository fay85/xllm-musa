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

"""Prefill Context Parallelism (CP=2) for MUSA python_v2 hybrid Qwen3.5 models.

Mirrors the proven C++ `xllm::layer::musa_pcp` algorithm:
  - Splits single-sequence prefill prompts across 2 CP ranks on 256-row tile
    boundaries using the balanced attention+KV cost model.
  - Full-attention layers exchange rank 0's projected K/V to rank 1 via
    asynchronous broadcast, write into paged KV cache, and defer rank 1's K/V
    replication back to rank 0 until after the last layer when needed.
  - GDN linear-attention layers pass rank 0's final conv/SSM state to rank 1
    via broadcast and defer final state replication back to rank 0 when needed.
  - `finish()` completes deferred transfers, all-gathers local hidden rows
    back into global prompt order, and joins in-flight sends.
"""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist

from xllm.python_v2.platforms.musa.ops.cache import reshape_paged_cache
from xllm.python_v2.platforms.musa.ops.distributed.communication import cp_group

_ROW_ALIGNMENT = 256
_SUPPORTED_CP_SIZE = 2


def pcp_enabled() -> bool:
    val = os.environ.get("XLLM_MUSA_PCP", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def _pcp_costs() -> tuple[float, float]:
    c0 = float(os.environ.get("XLLM_MUSA_PCP_COST_PAIR", "9.4e-6"))
    c1 = float(os.environ.get("XLLM_MUSA_PCP_COST_OTHER_KV_ROW", "0.04"))
    return c0, c1


def _rank_cost(begin: int, end: int, history_rows: int, other_rank_kv_rows: int, c0: float, c1: float) -> float:
    rows = float(end - begin)
    first_keys = float(history_rows + begin)
    last_keys = float(history_rows + end)
    pairs = 0.5 * (last_keys * last_keys - first_keys * first_keys)
    return rows + c0 * pairs + c1 * float(other_rank_kv_rows)


def balanced_first_rows(num_rows: int, history_rows: int, replicate_final_state: bool) -> int:
    c0, c1 = _pcp_costs()
    best_rows = 0
    best_gap = float("inf")
    for rows in range(_ROW_ALIGNMENT, num_rows, _ROW_ALIGNMENT):
        second_rows = num_rows - rows
        first_cost = _rank_cost(0, rows, history_rows, second_rows if replicate_final_state else 0, c0, c1)
        second_cost = _rank_cost(rows, num_rows, history_rows, rows, c0, c1)
        gap = abs(first_cost - second_cost)
        if gap < best_gap:
            best_gap = gap
            best_rows = rows
    return best_rows


@dataclass
class _PendingReceive:
    rows: torch.Tensor
    work: Any


@dataclass
class _DeferredKv:
    rows: torch.Tensor
    key_cache: torch.Tensor
    value_cache: torch.Tensor
    num_kv_heads: int
    head_dim: int


@dataclass
class _DeferredState:
    cache: torch.Tensor
    indices: torch.Tensor


@dataclass
class MusaPcpContext:
    group: dist.ProcessGroup
    cp_rank: int
    cp_size: int
    row_offsets: tuple[int, int, int]
    max_rows: int
    replicate_final_state: bool
    global_slot_mapping: torch.Tensor
    global_kv_len: int
    history_rows: int
    local_kv_seq_lens: torch.Tensor
    local_cu_seqlens: torch.Tensor
    pending_receives: deque[_PendingReceive] = field(default_factory=deque)
    in_flight_sends: list[tuple[torch.Tensor, Any]] = field(default_factory=list)
    deferred_kv: list[_DeferredKv] = field(default_factory=list)
    deferred_states: list[_DeferredState] = field(default_factory=list)

    @property
    def begin(self) -> int:
        return self.row_offsets[self.cp_rank]

    @property
    def end(self) -> int:
        return self.row_offsets[self.cp_rank + 1]

    @property
    def local_rows(self) -> int:
        return self.end - self.begin

    @property
    def receives_prefix_state(self) -> bool:
        return self.cp_rank > 0

    @property
    def last_rank(self) -> int:
        return self.cp_size - 1

    def rows_of(self, rank: int) -> int:
        return self.row_offsets[rank + 1] - self.row_offsets[rank]

    def slots_of(self, rank: int) -> torch.Tensor:
        return self.global_slot_mapping.narrow(0, self.row_offsets[rank], self.rows_of(rank))

    def shard_rows(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        return tensor.narrow(dim, self.begin, self.local_rows).contiguous()

    def _global_src(self, local_rank: int) -> int:
        return dist.get_global_rank(self.group, local_rank)

    def broadcast_rows(self, rows: torch.Tensor, root_local_rank: int) -> None:
        src = self._global_src(root_local_rank)
        if self.cp_rank == root_local_rank:
            send = rows.contiguous()
            work = dist.broadcast(send, src=src, group=self.group, async_op=True)
            self.in_flight_sends.append((send, work))
        else:
            dist.broadcast(rows, src=src, group=self.group, async_op=False)

    def send_prefix_rows(self, rows: torch.Tensor) -> None:
        if self.cp_rank + 1 >= self.cp_size:
            return
        self.broadcast_rows(rows, self.cp_rank)

    def expect_prefix_rows(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> None:
        if self.cp_rank == 0:
            return
        buf = torch.empty(shape, dtype=dtype, device=device)
        work = dist.broadcast(buf, src=self._global_src(self.cp_rank - 1), group=self.group, async_op=True)
        self.pending_receives.append(_PendingReceive(buf, work))

    def take_prefix_rows(self) -> torch.Tensor:
        if not self.pending_receives:
            raise RuntimeError("MUSA PCP took prefix rows that were never posted")
        rec = self.pending_receives.popleft()
        if rec.work is not None:
            rec.work.wait()
        return rec.rows

    def send_prefix_cache_row(self, cache: torch.Tensor, indices: torch.Tensor) -> None:
        if self.cp_rank + 1 >= self.cp_size:
            return
        self.send_prefix_rows(cache.index_select(0, indices.to(torch.long)))

    def receive_prefix_cache_row(self, cache: torch.Tensor, indices: torch.Tensor) -> None:
        if self.cp_rank == 0:
            return
        rows = self.take_prefix_rows()
        cache.index_copy_(0, indices.to(torch.long), rows)

    def exchange_kv(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        num_kv_heads: int,
        head_dim: int,
    ) -> None:
        kv_size = num_kv_heads * head_dim
        local_kv = torch.cat((key.reshape(-1, kv_size), value.reshape(-1, kv_size)), dim=-1).contiguous()
        reshape_paged_cache(
            self.slots_of(self.cp_rank),
            key.reshape(-1, num_kv_heads, head_dim),
            value.reshape(-1, num_kv_heads, head_dim),
            key_cache,
            value_cache,
        )
        if self.cp_rank == 0:
            self.send_prefix_rows(local_kv)
        else:
            prefix_kv = self.take_prefix_rows()
            pk, pv = prefix_kv.split(kv_size, dim=-1)
            reshape_paged_cache(
                self.slots_of(0),
                pk.reshape(-1, num_kv_heads, head_dim),
                pv.reshape(-1, num_kv_heads, head_dim),
                key_cache,
                value_cache,
            )
        if not self.replicate_final_state:
            return
        root = self.last_rank
        deferred_rows = (
            local_kv
            if self.cp_rank == root
            else torch.empty((self.rows_of(root), 2 * kv_size), dtype=local_kv.dtype, device=local_kv.device)
        )
        self.deferred_kv.append(_DeferredKv(deferred_rows, key_cache, value_cache, num_kv_heads, head_dim))

    def defer_final_state(self, cache: torch.Tensor, indices: torch.Tensor) -> None:
        if not self.replicate_final_state:
            return
        self.deferred_states.append(_DeferredState(cache, indices))

    def _complete_deferred_transfers(self) -> None:
        root = self.last_rank
        for item in self.deferred_kv:
            self.broadcast_rows(item.rows, root)
            if self.cp_rank != root:
                kv_size = item.num_kv_heads * item.head_dim
                dk, dv = item.rows.split(kv_size, dim=-1)
                reshape_paged_cache(
                    self.slots_of(root),
                    dk.reshape(-1, item.num_kv_heads, item.head_dim),
                    dv.reshape(-1, item.num_kv_heads, item.head_dim),
                    item.key_cache,
                    item.value_cache,
                )
        for st in self.deferred_states:
            idx_long = st.indices.to(torch.long)
            if self.cp_rank == root:
                rows = st.cache.index_select(0, idx_long).contiguous()
                self.broadcast_rows(rows, root)
            else:
                rows = torch.empty((idx_long.numel(), *st.cache.shape[1:]), dtype=st.cache.dtype, device=st.cache.device)
                self.broadcast_rows(rows, root)
                st.cache.index_copy_(0, idx_long, rows)
        self.deferred_kv.clear()
        self.deferred_states.clear()

    def gather_rows(self, local: torch.Tensor) -> torch.Tensor:
        local = local.contiguous()
        if local.shape[0] < self.max_rows:
            pad = torch.empty((self.max_rows - local.shape[0], *local.shape[1:]), dtype=local.dtype, device=local.device)
            send = torch.cat((local, pad), dim=0)
        else:
            send = local
        gathered = torch.empty((self.cp_size, *send.shape), dtype=send.dtype, device=send.device)
        dist.all_gather_into_tensor(gathered, send, group=self.group)
        if self.row_offsets[-1] == self.cp_size * self.max_rows:
            return gathered.flatten(0, 1)
        return torch.cat([gathered[r, : self.rows_of(r)] for r in range(self.cp_size)], dim=0)

    def finish(self, local_hidden: torch.Tensor) -> torch.Tensor:
        self._complete_deferred_transfers()
        gathered = self.gather_rows(local_hidden)
        for _buf, work in self.in_flight_sends:
            if work is not None:
                work.wait()
        self.in_flight_sends.clear()
        return gathered


def maybe_build_pcp_context(
    *,
    cp_size: int,
    cp_rank: int,
    num_rows: int,
    device: torch.device,
    attn_metadata: object | None,
    instance_role: str = "DEFAULT",
    enable_prefix_cache: bool = False,
    max_tokens_per_chunk_for_prefill: int = 4096,
) -> MusaPcpContext | None:
    if cp_size != _SUPPORTED_CP_SIZE or not pcp_enabled() or attn_metadata is None:
        return None
    if getattr(attn_metadata, "is_graph", False):
        return None
    if not getattr(attn_metadata, "is_prefill", False):
        return None
    query_lengths = getattr(attn_metadata, "query_lengths", ())
    kv_lengths = getattr(attn_metadata, "kv_lengths", ())
    block_table = getattr(attn_metadata, "block_table", None)
    slot_mapping = getattr(attn_metadata, "slot_mapping", None)
    if len(query_lengths) != 1 or len(kv_lengths) != 1 or block_table is None or slot_mapping is None:
        return None
    q_len = int(query_lengths[0])
    kv_len = int(kv_lengths[0])
    if q_len != num_rows:
        return None
    history_rows = kv_len - q_len
    if history_rows < 0:
        return None
    single_chunk_prompt = history_rows == 0 and num_rows < max_tokens_per_chunk_for_prefill
    replicate_final_state = (
        instance_role.upper() != "PREFILL" or enable_prefix_cache or not single_chunk_prompt
    )
    first_rows = balanced_first_rows(num_rows, history_rows, replicate_final_state)
    if first_rows == 0:
        return None
    group = cp_group(device)
    offsets = (0, first_rows, num_rows)
    max_rows = max(first_rows, num_rows - first_rows)
    begin, end = offsets[cp_rank], offsets[cp_rank + 1]
    local_q = end - begin
    local_kv_len = history_rows + end
    return MusaPcpContext(
        group=group,
        cp_rank=cp_rank,
        cp_size=cp_size,
        row_offsets=offsets,
        max_rows=max_rows,
        replicate_final_state=replicate_final_state,
        global_slot_mapping=slot_mapping,
        global_kv_len=kv_len,
        history_rows=history_rows,
        local_kv_seq_lens=torch.tensor([local_kv_len], dtype=torch.int32, device=device),
        local_cu_seqlens=torch.tensor([0, local_q], dtype=torch.int32, device=device),
    )
