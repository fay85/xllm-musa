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

import contextlib
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

import torch
import torch.distributed as dist

from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadata, GdnSpecVerifyMetadata
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.musa.ops.cache import reshape_paged_cache
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed

_ROW_ALIGNMENT = 256
_BATCH_ROW_ALIGNMENT = 64
_MIN_BATCH_SEQ_ROWS = 128
_MIN_BATCH_TAIL_ROWS = 32
_DEFAULT_CONV_STATE_LEN = 3
_SUPPORTED_CP_SIZE = 2
_DEFAULT_ATTENTION_COST_PER_PAIR = 8.5e-6
_OTHER_RANK_KV_COST_PER_ROW = 0.04
_MAX_COALESCED_TENSORS = 128
_LOCAL_TOKEN_BUCKET_STRIDE = 512

_PENDING_DEFERRED_WORKS: list[tuple[dist.Work | None, list[torch.Tensor], Callable[[], None] | None]] = []
_PCP_SHARDED_INPUT_EMBEDDING: torch.Tensor | None = None
_SINGLE_CU_SEQLENS_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}
_SINGLE_KV_SEQLENS_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}
_MAX_SINGLE_CU_CACHE_SIZE = 256
_MAX_SINGLE_KV_CACHE_SIZE = 1024


def _cached_single_cu_seqlens(device: torch.device, q_len: int) -> torch.Tensor:
    key = (device, q_len)
    tensor = _SINGLE_CU_SEQLENS_CACHE.get(key)
    if tensor is None:
        if len(_SINGLE_CU_SEQLENS_CACHE) >= _MAX_SINGLE_CU_CACHE_SIZE:
            _SINGLE_CU_SEQLENS_CACHE.clear()
        tensor = torch.tensor((0, q_len), dtype=torch.int32, device=device)
        _SINGLE_CU_SEQLENS_CACHE[key] = tensor
    return tensor


def _cached_single_kv_seq_lens(device: torch.device, kv_len: int) -> torch.Tensor:
    key = (device, kv_len)
    tensor = _SINGLE_KV_SEQLENS_CACHE.get(key)
    if tensor is None:
        if len(_SINGLE_KV_SEQLENS_CACHE) >= _MAX_SINGLE_KV_CACHE_SIZE:
            _SINGLE_KV_SEQLENS_CACHE.clear()
        tensor = torch.tensor((kv_len,), dtype=torch.int32, device=device)
        _SINGLE_KV_SEQLENS_CACHE[key] = tensor
    return tensor


@contextlib.contextmanager
def scoped_pcp_sharded_input_embedding(tensor: torch.Tensor | None) -> Iterator[None]:
    global _PCP_SHARDED_INPUT_EMBEDDING
    previous = _PCP_SHARDED_INPUT_EMBEDDING
    _PCP_SHARDED_INPUT_EMBEDDING = tensor
    try:
        yield
    finally:
        _PCP_SHARDED_INPUT_EMBEDDING = previous


def get_pcp_sharded_input_embedding() -> torch.Tensor | None:
    return _PCP_SHARDED_INPUT_EMBEDDING


def drain_pending_deferred_sync() -> None:
    if not _PENDING_DEFERRED_WORKS:
        return
    works = list(_PENDING_DEFERRED_WORKS)
    _PENDING_DEFERRED_WORKS.clear()
    for work, keep_alive, post_wait in works:
        if work is not None:
            work.wait()
        if post_wait is not None:
            post_wait()
        keep_alive.clear()


def has_python_cp_group(device: torch.device | str) -> bool:
    return distributed.has_cp_group(device)


def cp_all_gather_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return distributed.cp_all_gather(tensor, device=tensor.device)


def cp_broadcast_and_defer(
    tensor: torch.Tensor,
    root_rank: int,
    *,
    defer_sync: bool = False,
    post_wait: Callable[[], None] | None = None,
) -> None:
    if defer_sync:
        work = distributed.cp_broadcast(tensor, root_rank, device=tensor.device, async_op=True)
        _PENDING_DEFERRED_WORKS.append((work, [tensor], post_wait))
        return
    distributed.cp_broadcast(tensor, root_rank, device=tensor.device, async_op=False)
    if post_wait is not None:
        post_wait()


def _rank_cost(
    begin: int,
    end: int,
    history_rows: int,
    other_rank_kv_rows: int,
    *,
    attention_cost_per_pair: float,
    other_rank_kv_cost_per_row: float,
) -> float:
    rows = float(end - begin)
    first_keys = float(history_rows + begin)
    last_keys = float(history_rows + end)
    pairs = 0.5 * (last_keys * last_keys - first_keys * first_keys)
    return rows + attention_cost_per_pair * pairs + other_rank_kv_cost_per_row * other_rank_kv_rows


def balanced_first_rows(
    num_rows: int,
    history_rows: int,
    replicate_final_state: bool,
    *,
    alignment: int = _ROW_ALIGNMENT,
    min_second_rows: int = 1,
    attention_cost_per_pair: float = _DEFAULT_ATTENTION_COST_PER_PAIR,
    other_rank_kv_cost_per_row: float = _OTHER_RANK_KV_COST_PER_ROW,
) -> int:
    """Return the aligned row count of rank 0 that minimizes cross-rank prefill imbalance."""
    if alignment <= 0 or min_second_rows <= 0:
        raise ValueError("PCP alignment and tail row minimum must be positive")
    best_rows = 0
    best_gap = float("inf")
    for rows in range(alignment, num_rows - min_second_rows + 1, alignment):
        second_rows = num_rows - rows
        first_cost = _rank_cost(
            0,
            rows,
            history_rows,
            second_rows if replicate_final_state else 0,
            attention_cost_per_pair=attention_cost_per_pair,
            other_rank_kv_cost_per_row=other_rank_kv_cost_per_row,
        )
        second_cost = _rank_cost(
            rows,
            num_rows,
            history_rows,
            rows,
            attention_cost_per_pair=attention_cost_per_pair,
            other_rank_kv_cost_per_row=other_rank_kv_cost_per_row,
        )
        gap = abs(first_cost - second_cost)
        if gap < best_gap:
            best_gap = gap
            best_rows = rows
    return best_rows


def _rebalance_batch_front_lens(
    q_seq_lens: tuple[int, ...],
    front_lens: list[int],
    *,
    alignment: int,
    min_tail_rows: int,
    conv_state_len: int,
) -> None:
    stride = _LOCAL_TOKEN_BUCKET_STRIDE
    if stride <= 0 or stride % alignment:
        return
    total = sum(q_seq_lens)
    first = sum(front_lens)
    min_local_cap = ((total + 2 * stride - 1) // (2 * stride)) * stride
    min_front = max(alignment, conv_state_len)
    min_back = max(min_tail_rows, conv_state_len)
    while first > min_local_cap:
        best_idx = -1
        best_slack = 0
        for idx, front in enumerate(front_lens):
            slack = front - min_front
            if slack >= alignment and slack > best_slack:
                best_slack = slack
                best_idx = idx
        if best_idx < 0:
            break
        front_lens[best_idx] -= alignment
        first -= alignment
    while total - first > min_local_cap:
        best_idx = -1
        best_slack = 0
        for idx, (q_len, front) in enumerate(zip(q_seq_lens, front_lens, strict=True)):
            slack = (q_len - front) - min_back
            if slack >= alignment and slack > best_slack:
                best_slack = slack
                best_idx = idx
        if best_idx < 0:
            break
        front_lens[best_idx] += alignment
        first += alignment


def multibatch_front_lens(
    q_seq_lens: Sequence[int],
    kv_seq_lens: Sequence[int],
    *,
    replicate_final_state: bool,
    alignment: int = _BATCH_ROW_ALIGNMENT,
    min_seq_rows: int = _MIN_BATCH_SEQ_ROWS,
    min_tail_rows: int = _MIN_BATCH_TAIL_ROWS,
    conv_state_len: int = _DEFAULT_CONV_STATE_LEN,
) -> tuple[int, ...]:
    """Compute per-sequence rank-0 row splits for a multi-sequence prefill batch."""
    queries = tuple(int(v) for v in q_seq_lens)
    keys = tuple(int(v) for v in kv_seq_lens)
    if len(queries) < 2 or len(queries) != len(keys):
        return ()
    for q_len, kv_len in zip(queries, keys, strict=True):
        if q_len < min_seq_rows or kv_len < q_len:
            return ()
    front_lens: list[int] = []
    for q_len, kv_len in zip(queries, keys, strict=True):
        front = balanced_first_rows(
            q_len,
            kv_len - q_len,
            replicate_final_state,
            alignment=alignment,
            min_second_rows=min_tail_rows,
        )
        if front < conv_state_len or q_len - front < conv_state_len:
            return ()
        front_lens.append(front)
    _rebalance_batch_front_lens(
        queries,
        front_lens,
        alignment=alignment,
        min_tail_rows=min_tail_rows,
        conv_state_len=conv_state_len,
    )
    return tuple(front_lens)


def _write_kv_rows(
    kv_rows: torch.Tensor,
    slot_mapping: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    kv_size = num_kv_heads * head_dim
    keys = kv_rows[:, :kv_size].view(-1, num_kv_heads, head_dim)
    values = kv_rows[:, kv_size:].view(-1, num_kv_heads, head_dim)
    reshape_paged_cache(slot_mapping, keys, values, key_cache, value_cache)


def _is_u128_packable(tensor: torch.Tensor, expected_bytes: int | None = None) -> bool:
    nbytes = int(tensor.numel() * tensor.element_size())
    if nbytes <= 0 or nbytes % 16:
        return False
    if expected_bytes is not None and nbytes != expected_bytes:
        return False
    return tensor.is_contiguous() and tensor.data_ptr() % 16 == 0


@dataclass(frozen=True, slots=True)
class _DeferredKv:
    rows: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    num_kv_heads: int
    head_dim: int
    is_fp8_wire: bool


@dataclass(frozen=True, slots=True)
class _DeferredState:
    cache: torch.Tensor
    indices: torch.Tensor
    single_slot_id: int = -1


@dataclass(slots=True)
class PcpContext:
    """Native PyTorch context for 2-rank prefill context parallelism (CP=2)."""

    cp_rank: int
    cp_size: int
    batch_size: int
    is_batch: bool
    row_offsets: tuple[int, int, int]
    rank0_seq_ends: tuple[int, ...]
    max_rows: int
    replicate_final_state: bool
    replicate_live_gdn_state: bool
    global_slot_mapping: torch.Tensor
    local_paged_metadata: PagedAttentionMetadata
    local_gdn_metadata: GdnMetadata | None
    rank0_row_indices: torch.Tensor | None = None
    rank1_row_indices: torch.Tensor | None = None
    unpermute_indices: torch.Tensor | None = None
    rank0_slot_mapping: torch.Tensor | None = None
    rank1_slot_mapping: torch.Tensor | None = None
    conv_prefix_row_indices: torch.Tensor | None = None
    rank0_query_lengths: tuple[int, ...] = ()
    rank1_query_lengths: tuple[int, ...] = ()
    _deferred_kv: list[_DeferredKv] = field(default_factory=list)
    _deferred_states: list[_DeferredState] = field(default_factory=list)
    _pending_receives: deque[tuple[dist.Work | None, torch.Tensor]] = field(default_factory=deque)
    _in_flight_sends: list[torch.Tensor] = field(default_factory=list)
    _in_flight_send_works: list[dist.Work] = field(default_factory=list)

    @property
    def receives_prefix_state(self) -> bool:
        return self.cp_rank > 0

    @property
    def local_slot_mapping(self) -> torch.Tensor:
        return self.slots_of(self.cp_rank)

    def rows_of(self, rank: int) -> int:
        return self.row_offsets[rank + 1] - self.row_offsets[rank]

    def slots_of(self, rank: int) -> torch.Tensor:
        if self.is_batch:
            slots = self.rank0_slot_mapping if rank == 0 else self.rank1_slot_mapping
            assert slots is not None
            return slots
        return self.global_slot_mapping[self.row_offsets[rank] : self.row_offsets[rank + 1]].contiguous()

    def shard_rows(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        norm_dim = dim if dim >= 0 else tensor.ndim + dim
        if self.is_batch:
            indices = self.rank0_row_indices if self.cp_rank == 0 else self.rank1_row_indices
            assert indices is not None
            return tensor.index_select(norm_dim, indices).contiguous()
        begin = self.row_offsets[self.cp_rank]
        length = self.rows_of(self.cp_rank)
        return tensor.narrow(norm_dim, begin, length).contiguous()

    def expect_prefix_rows(self, shape: Sequence[int], dtype: torch.dtype, device: torch.device) -> None:
        if self.cp_rank == 0:
            return
        rows = torch.empty(tuple(shape), dtype=dtype, device=device)
        work = distributed.cp_broadcast(rows, self.cp_rank - 1, device=device, async_op=True)
        self._pending_receives.append((work, rows))

    def expect_prefix_cache_row(self, cache: torch.Tensor) -> None:
        self.expect_prefix_rows((self.batch_size, *cache.shape[1:]), cache.dtype, cache.device)

    def expect_conv_prefix(self, conv_state_len: int, conv_dim: int, dtype: torch.dtype, device: torch.device) -> None:
        shape = (self.batch_size, conv_state_len, conv_dim) if self.is_batch else (conv_state_len, conv_dim)
        self.expect_prefix_rows(shape, dtype, device)

    def extract_conv_prefix(self, local_rows: torch.Tensor, conv_state_len: int, conv_dim: int) -> torch.Tensor:
        cols = local_rows if local_rows.shape[-1] == conv_dim else local_rows[:, :conv_dim]
        if not self.is_batch:
            if cols.shape[0] < conv_state_len:
                raise ValueError("Rank 0 has fewer rows than conv_state_len")
            return cols[cols.shape[0] - conv_state_len :].contiguous()
        if conv_state_len == _DEFAULT_CONV_STATE_LEN and self.conv_prefix_row_indices is not None:
            row_indices = self.conv_prefix_row_indices
        else:
            if len(self.rank0_seq_ends) != self.batch_size:
                raise ValueError("Missing rank0_seq_ends for multi-batch conv prefix extraction")
            cpu_idx: list[int] = []
            for seq_end in self.rank0_seq_ends:
                if seq_end < conv_state_len:
                    raise ValueError("Sequence front split is shorter than conv_state_len")
                cpu_idx.extend(range(seq_end - conv_state_len, seq_end))
            row_indices = torch.tensor(cpu_idx, dtype=torch.long, device=cols.device)
        return cols.index_select(0, row_indices).view(self.batch_size, conv_state_len, conv_dim).contiguous()

    def take_prefix_rows(self) -> torch.Tensor:
        if not self._pending_receives:
            raise RuntimeError("Context-parallel prefill took rows that were never posted")
        work, rows = self._pending_receives.popleft()
        if work is not None:
            work.wait()
        return rows

    def send_prefix_rows(self, rows: torch.Tensor) -> None:
        if self.cp_rank + 1 >= self.cp_size:
            return
        send = rows.contiguous()
        work = distributed.cp_broadcast(send, self.cp_rank, device=send.device, async_op=True)
        self._in_flight_sends.append(send)
        if work is not None:
            self._in_flight_send_works.append(work)

    @staticmethod
    def uses_fp8_kv_wire(cache_dtype: torch.dtype, compute_dtype: torch.dtype, device: torch.device) -> bool:
        return device.type == "musa" and cache_dtype == torch.float8_e4m3fn and compute_dtype == torch.bfloat16

    def expect_prefix_kv(
        self,
        num_kv_heads: int,
        head_dim: int,
        compute_dtype: torch.dtype,
        cache_dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        wire_dtype = torch.uint8 if self.uses_fp8_kv_wire(cache_dtype, compute_dtype, device) else compute_dtype
        self.expect_prefix_rows((self.rows_of(0), 2 * num_kv_heads * head_dim), wire_dtype, device)

    def exchange_kv_fp8(
        self,
        local_kv_fp8: torch.Tensor,
        num_kv_heads: int,
        head_dim: int,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        *,
        local_kv_written: bool = False,
    ) -> None:
        if local_kv_fp8.dtype != torch.float8_e4m3fn or not local_kv_fp8.is_contiguous():
            raise ValueError("exchange_kv_fp8 requires contiguous float8_e4m3fn packed K/V")
        kv_size = num_kv_heads * head_dim
        if local_kv_fp8.shape[-1] != 2 * kv_size:
            raise ValueError("Packed K/V width mismatch in exchange_kv_fp8")
        if not local_kv_written:
            _write_kv_rows(local_kv_fp8, self.local_slot_mapping, key_cache, value_cache, num_kv_heads, head_dim)
        wire_kv = local_kv_fp8.view(torch.uint8)
        self._exchange_kv_wire(wire_kv, num_kv_heads, head_dim, key_cache, value_cache, is_fp8_wire=True)

    def exchange_kv(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        num_kv_heads: int,
        head_dim: int,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        *,
        local_kv_written: bool = False,
    ) -> None:
        kv_size = num_kv_heads * head_dim
        local_kv = torch.cat((key.reshape(-1, kv_size), value.reshape(-1, kv_size)), dim=-1)
        fp8_wire = self.uses_fp8_kv_wire(key_cache.dtype, key.dtype, key.device)
        if fp8_wire:
            local_kv_fp8 = torch.ops.xllm_ops.query_cast_fp8_e4m3(
                local_kv.view(local_kv.shape[0], 2 * num_kv_heads, head_dim)
            ).view(local_kv.shape[0], 2 * kv_size)
            if not local_kv_written:
                _write_kv_rows(local_kv_fp8, self.local_slot_mapping, key_cache, value_cache, num_kv_heads, head_dim)
            wire_kv = local_kv_fp8.view(torch.uint8)
        else:
            if not local_kv_written:
                _write_kv_rows(local_kv, self.local_slot_mapping, key_cache, value_cache, num_kv_heads, head_dim)
            wire_kv = local_kv
        self._exchange_kv_wire(wire_kv, num_kv_heads, head_dim, key_cache, value_cache, is_fp8_wire=fp8_wire)

    def _exchange_kv_wire(
        self,
        wire_kv: torch.Tensor,
        num_kv_heads: int,
        head_dim: int,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        *,
        is_fp8_wire: bool,
    ) -> None:
        kv_size = num_kv_heads * head_dim
        if self.cp_rank == 0:
            self.send_prefix_rows(wire_kv)
        else:
            prefix_kv = self.take_prefix_rows()
            prefix_write = prefix_kv.view(torch.float8_e4m3fn) if is_fp8_wire else prefix_kv
            _write_kv_rows(prefix_write, self.slots_of(0), key_cache, value_cache, num_kv_heads, head_dim)
        if not self.replicate_final_state:
            return
        root_rank = self.cp_size - 1
        rows = (
            wire_kv
            if self.cp_rank == root_rank
            else torch.empty((self.rows_of(root_rank), 2 * kv_size), dtype=wire_kv.dtype, device=wire_kv.device)
        )
        self._deferred_kv.append(_DeferredKv(rows, key_cache, value_cache, num_kv_heads, head_dim, is_fp8_wire))

    def defer_final_state(self, cache: torch.Tensor, indices: torch.Tensor, *, single_slot_id: int = -1) -> None:
        if not self.replicate_live_gdn_state:
            return
        self._deferred_states.append(_DeferredState(cache=cache, indices=indices, single_slot_id=single_slot_id))

    def _launch_coalesced_kv(self, root_rank: int) -> tuple[bool, torch.Tensor | None, dist.Work | None]:
        n = len(self._deferred_kv)
        if n < 2 or n > _MAX_COALESCED_TENSORS:
            return False, None, None
        first_rows = self._deferred_kv[0].rows
        if first_rows.device.type != "musa":
            return False, None, None
        bytes_per = int(first_rows.numel() * first_rows.element_size())
        if not all(_is_u128_packable(item.rows, bytes_per) for item in self._deferred_kv):
            return False, None, None
        packed = torch.empty((n, bytes_per), dtype=torch.uint8, device=first_rows.device)
        if self.cp_rank == root_rank:
            if not torch.ops.xllm_ops.multi_tensor_pack_bytes([item.rows for item in self._deferred_kv], packed):
                return False, None, None
        work = distributed.cp_broadcast(packed, root_rank, device=packed.device, async_op=True)
        return True, packed, work

    def _partition_coalesced_states(
        self,
    ) -> tuple[list[tuple[int, list[torch.Tensor]]], list[_DeferredState]]:
        groups: list[tuple[int, list[torch.Tensor]]] = []
        uncoalesced: list[_DeferredState] = []
        for item in self._deferred_states:
            if (
                item.cache.device.type == "musa"
                and item.single_slot_id >= 0
                and item.single_slot_id < item.cache.shape[0]
                and item.indices.numel() == 1
                and item.cache.is_contiguous()
            ):
                slot_view = item.cache[item.single_slot_id : item.single_slot_id + 1]
                nbytes = int(slot_view.numel() * slot_view.element_size())
                if _is_u128_packable(slot_view, nbytes):
                    target = next(
                        (views for b, views in groups if b == nbytes and len(views) < _MAX_COALESCED_TENSORS), None
                    )
                    if target is None:
                        target = []
                        groups.append((nbytes, target))
                    target.append(slot_view)
                    continue
            uncoalesced.append(item)
        return groups, uncoalesced

    def _broadcast_uncoalesced_state(self, item: _DeferredState, root_rank: int) -> None:
        if (
            item.single_slot_id >= 0
            and item.single_slot_id < item.cache.shape[0]
            and item.indices.numel() == 1
            and item.cache.is_contiguous()
        ):
            slot_view = item.cache[item.single_slot_id : item.single_slot_id + 1]
            distributed.cp_broadcast(slot_view, root_rank, device=slot_view.device, async_op=False)
            return
        idx_long = item.indices.to(torch.long)
        if self.cp_rank == root_rank:
            rows = item.cache.index_select(0, idx_long).contiguous()
        else:
            rows = torch.empty(
                (idx_long.numel(), *item.cache.shape[1:]), dtype=item.cache.dtype, device=item.cache.device
            )
        distributed.cp_broadcast(rows, root_rank, device=rows.device, async_op=False)
        if self.cp_rank != root_rank:
            item.cache.index_copy_(0, idx_long, rows)

    def complete_deferred_transfers(self, *, defer_sync: bool = False) -> None:
        if not self._deferred_kv and not self._deferred_states:
            return
        root_rank = self.cp_size - 1
        is_root = self.cp_rank == root_rank

        kv_coalesced, packed_kv, kv_work = self._launch_coalesced_kv(root_rank)
        state_groups, uncoalesced_states = self._partition_coalesced_states()
        launched_states: list[tuple[list[torch.Tensor], torch.Tensor, dist.Work | None]] = []
        for bytes_per, views in state_groups:
            packed = torch.empty((len(views), bytes_per), dtype=torch.uint8, device=views[0].device)
            if is_root and not torch.ops.xllm_ops.multi_tensor_pack_bytes(views, packed):
                raise RuntimeError("multi_tensor_pack_bytes failed for coalesced GDN state")
            work = distributed.cp_broadcast(packed, root_rank, device=packed.device, async_op=True)
            launched_states.append((views, packed, work))

        can_defer_kv = defer_sync and not launched_states and not uncoalesced_states
        if kv_coalesced:
            assert packed_kv is not None
            deferred_kv = list(self._deferred_kv)
            root_slots = self.slots_of(root_rank) if not is_root else None

            def _unpack_kv() -> None:
                if is_root:
                    return
                assert root_slots is not None
                for idx, item in enumerate(deferred_kv):
                    slice_rows = packed_kv[idx].view(item.rows.dtype).view(item.rows.shape)
                    kv_write = slice_rows.view(torch.float8_e4m3fn) if item.is_fp8_wire else slice_rows
                    _write_kv_rows(kv_write, root_slots, item.k_cache, item.v_cache, item.num_kv_heads, item.head_dim)

            if can_defer_kv:
                _PENDING_DEFERRED_WORKS.append((kv_work, [packed_kv], _unpack_kv))
            else:
                if kv_work is not None:
                    kv_work.wait()
                _unpack_kv()
        elif self._deferred_kv:
            root_slots = self.slots_of(root_rank) if not is_root else None
            for item in self._deferred_kv:
                rows = item.rows.contiguous()
                work = distributed.cp_broadcast(rows, root_rank, device=rows.device, async_op=can_defer_kv)

                def _unpack_single(
                    r: torch.Tensor = rows,
                    it: _DeferredKv = item,
                ) -> None:
                    if is_root:
                        return
                    assert root_slots is not None
                    kv_write = r.view(torch.float8_e4m3fn) if it.is_fp8_wire else r
                    _write_kv_rows(kv_write, root_slots, it.k_cache, it.v_cache, it.num_kv_heads, it.head_dim)

                if can_defer_kv:
                    _PENDING_DEFERRED_WORKS.append((work, [rows], _unpack_single))
                else:
                    if work is not None:
                        work.wait()
                    _unpack_single()

        for views, packed, work in launched_states:
            views_copy = list(views)

            def _unpack_state(
                p: torch.Tensor = packed,
                v: list[torch.Tensor] = views_copy,
            ) -> None:
                if not is_root and not torch.ops.xllm_ops.multi_tensor_unpack_bytes(p, v):
                    raise RuntimeError("multi_tensor_unpack_bytes failed for coalesced GDN state")

            if work is not None:
                work.wait()
            _unpack_state()

        for item in uncoalesced_states:
            self._broadcast_uncoalesced_state(item, root_rank)

        self._deferred_kv.clear()
        self._deferred_states.clear()

    def join_pending_sends(self) -> None:
        for work in self._in_flight_send_works:
            work.wait()
        self._in_flight_send_works.clear()

    def gather_rows(self, local_hidden_states: torch.Tensor) -> torch.Tensor:
        local_rows = local_hidden_states.shape[0]
        send = local_hidden_states.contiguous()
        if local_rows < self.max_rows:
            pad = torch.empty((self.max_rows - local_rows, *send.shape[1:]), dtype=send.dtype, device=send.device)
            send = torch.cat((send, pad), dim=0)
        gathered = distributed.cp_all_gather(send, device=send.device)
        if self.row_offsets[-1] == self.cp_size * self.max_rows:
            packed = gathered.flatten(0, 1)
        else:
            parts = [gathered[rank, : self.rows_of(rank)] for rank in range(self.cp_size)]
            packed = torch.cat(parts, dim=0)
        if not self.is_batch:
            return packed
        assert self.unpermute_indices is not None
        return packed.index_select(0, self.unpermute_indices)

    def gather_selected_rows(self, local_hidden_states: torch.Tensor, selected_idxes: Sequence[int]) -> torch.Tensor:
        if self.is_batch:
            raise RuntimeError("gather_selected_rows only supports single-sequence PCP contexts")
        if not selected_idxes:
            return local_hidden_states.new_empty((0, *local_hidden_states.shape[1:]))
        split = self.row_offsets[1]
        total = self.row_offsets[2]
        owners: list[int] = []
        local_idxes: list[int] = []
        for raw_idx in selected_idxes:
            g_idx = int(raw_idx)
            if g_idx < 0 or g_idx >= total:
                raise IndexError(f"PCP selected index {g_idx} out of range [0, {total})")
            owner = 0 if g_idx < split else 1
            owners.append(owner)
            local_idxes.append(g_idx - self.row_offsets[owner])
        if len(set(owners)) == 1:
            owner = owners[0]
            if self.cp_rank == owner:
                if len(local_idxes) == 1:
                    selected = local_hidden_states.narrow(0, local_idxes[0], 1).contiguous()
                else:
                    idx_t = torch.tensor(local_idxes, dtype=torch.long, device=local_hidden_states.device)
                    selected = local_hidden_states.index_select(0, idx_t).contiguous()
            else:
                selected = torch.empty(
                    (len(local_idxes), *local_hidden_states.shape[1:]),
                    dtype=local_hidden_states.dtype,
                    device=local_hidden_states.device,
                )
            distributed.cp_broadcast(selected, owner, device=selected.device, async_op=False)
            return selected
        out = torch.empty(
            (len(local_idxes), *local_hidden_states.shape[1:]),
            dtype=local_hidden_states.dtype,
            device=local_hidden_states.device,
        )
        for rank in range(self.cp_size):
            pos = [i for i, r in enumerate(owners) if r == rank]
            if not pos:
                continue
            sub_local = [local_idxes[i] for i in pos]
            if self.cp_rank == rank:
                if len(sub_local) == 1:
                    buf = local_hidden_states.narrow(0, sub_local[0], 1).contiguous()
                else:
                    idx_t = torch.tensor(sub_local, dtype=torch.long, device=local_hidden_states.device)
                    buf = local_hidden_states.index_select(0, idx_t).contiguous()
            else:
                buf = torch.empty(
                    (len(sub_local), *local_hidden_states.shape[1:]),
                    dtype=local_hidden_states.dtype,
                    device=local_hidden_states.device,
                )
            distributed.cp_broadcast(buf, rank, device=buf.device, async_op=False)
            out.index_copy_(0, torch.tensor(pos, dtype=torch.long, device=out.device), buf)
        return out

    def finish_state_only(self, local_hidden_states: torch.Tensor, *, defer_sync: bool = False) -> torch.Tensor:
        if self._pending_receives:
            raise RuntimeError("Context-parallel prefill exited with unconsumed pending receives")
        self.complete_deferred_transfers(defer_sync=defer_sync)
        self.join_pending_sends()
        self._in_flight_sends.clear()
        return local_hidden_states

    def finish(self, local_hidden_states: torch.Tensor) -> torch.Tensor:
        if self._pending_receives:
            raise RuntimeError("Context-parallel prefill exited with unconsumed pending receives")
        self.complete_deferred_transfers()
        self.join_pending_sends()
        gathered = self.gather_rows(local_hidden_states)
        self._in_flight_sends.clear()
        return gathered


def _build_single_sequence_context(
    *,
    num_rows: int,
    cp_rank: int,
    cp_size: int,
    is_pd_prefill: bool,
    enable_prefix_cache: bool,
    max_tokens_per_chunk_for_prefill: int,
    paged_metadata: PagedAttentionMetadata,
    gdn_metadata: GdnMetadata | None,
) -> PcpContext | None:
    q_len_total = paged_metadata.query_lengths[0]
    kv_len_total = paged_metadata.kv_lengths[0]
    if num_rows != q_len_total:
        return None
    history_rows = kv_len_total - q_len_total
    if history_rows < 0:
        return None
    max_chunk = max_tokens_per_chunk_for_prefill
    single_chunk_prompt = history_rows == 0 and (max_chunk <= 0 or num_rows < max_chunk)
    replicate_final_state = (not is_pd_prefill) or enable_prefix_cache or (not single_chunk_prompt)
    replicate_live_gdn_state = (not is_pd_prefill) or (not single_chunk_prompt)
    first_rows = balanced_first_rows(num_rows, history_rows, replicate_final_state)
    if first_rows == 0:
        return None

    row_offsets = (0, first_rows, num_rows)
    begin = row_offsets[cp_rank]
    end = row_offsets[cp_rank + 1]
    q_len = end - begin
    # Explicitly include history_rows for both chunked and non-chunked prefix-cache cases.
    local_kv_len = history_rows + end
    device = paged_metadata.slot_mapping.device
    local_slot_mapping = paged_metadata.slot_mapping.narrow(0, begin, q_len).contiguous()
    local_cu_seqlens = _cached_single_cu_seqlens(device, q_len)
    local_kv_seq_lens = _cached_single_kv_seq_lens(device, local_kv_len)
    local_paged = PagedAttentionMetadata(
        caches=paged_metadata.caches,
        slot_mapping=local_slot_mapping,
        block_table=paged_metadata.block_table,
        kv_seq_lens=local_kv_seq_lens,
        cu_seqlens=local_cu_seqlens,
        query_lengths=(q_len,),
        kv_lengths=(local_kv_len,),
        max_query_len=q_len,
        max_seq_len=local_kv_len,
        is_prefill=True,
        is_graph=False,
    )
    local_gdn = _build_local_gdn_metadata(gdn_metadata, local_cu_seqlens, cp_rank=cp_rank, local_query_lengths=(q_len,))
    return PcpContext(
        cp_rank=cp_rank,
        cp_size=cp_size,
        batch_size=1,
        is_batch=False,
        row_offsets=row_offsets,
        rank0_seq_ends=(),
        max_rows=max(first_rows, num_rows - first_rows),
        replicate_final_state=replicate_final_state,
        replicate_live_gdn_state=replicate_live_gdn_state,
        global_slot_mapping=paged_metadata.slot_mapping,
        local_paged_metadata=local_paged,
        local_gdn_metadata=local_gdn,
        rank0_query_lengths=(first_rows,),
        rank1_query_lengths=(num_rows - first_rows,),
    )


def _build_multibatch_context(
    *,
    num_rows: int,
    cp_rank: int,
    cp_size: int,
    is_pd_prefill: bool,
    enable_prefix_cache: bool,
    max_tokens_per_chunk_for_prefill: int,
    paged_metadata: PagedAttentionMetadata,
    gdn_metadata: GdnMetadata | None,
) -> PcpContext | None:
    q_seq_lens = paged_metadata.query_lengths
    kv_seq_lens = paged_metadata.kv_lengths
    if sum(q_seq_lens) != num_rows:
        return None
    max_chunk = max_tokens_per_chunk_for_prefill
    all_single_chunk = all(
        kv == q and (max_chunk <= 0 or q < max_chunk) for q, kv in zip(q_seq_lens, kv_seq_lens, strict=True)
    )
    replicate_final_state = (not is_pd_prefill) or enable_prefix_cache or (not all_single_chunk)
    replicate_live_gdn_state = (not is_pd_prefill) or (not all_single_chunk)
    front_lens = multibatch_front_lens(q_seq_lens, kv_seq_lens, replicate_final_state=replicate_final_state)
    if not front_lens:
        return None
    back_lens = tuple(q - f for q, f in zip(q_seq_lens, front_lens, strict=True))
    first_total = sum(front_lens)
    second_total = sum(back_lens)
    batch_size = len(q_seq_lens)
    rank0_idx: list[int] = []
    rank1_idx: list[int] = []
    unpermute_idx: list[int] = []
    conv_prefix_idx: list[int] = []
    rank0_seq_ends: list[int] = []
    global_offset = 0
    first_offset = 0
    second_offset = 0
    for q_len, front, back in zip(q_seq_lens, front_lens, back_lens, strict=True):
        rank0_idx.extend(range(global_offset, global_offset + front))
        rank1_idx.extend(range(global_offset + front, global_offset + q_len))
        unpermute_idx.extend(range(first_offset, first_offset + front))
        unpermute_idx.extend(range(first_total + second_offset, first_total + second_offset + back))
        first_offset += front
        second_offset += back
        rank0_seq_ends.append(first_offset)
        conv_prefix_idx.extend(range(first_offset - _DEFAULT_CONV_STATE_LEN, first_offset))
        global_offset += q_len

    device = paged_metadata.slot_mapping.device
    rank0_row_indices = torch.tensor(rank0_idx, dtype=torch.long, device=device)
    rank1_row_indices = torch.tensor(rank1_idx, dtype=torch.long, device=device)
    unpermute_indices = torch.tensor(unpermute_idx, dtype=torch.long, device=device)
    conv_prefix_row_indices = torch.tensor(conv_prefix_idx, dtype=torch.long, device=device)
    rank0_slot_mapping = paged_metadata.slot_mapping.index_select(0, rank0_row_indices).contiguous()
    rank1_slot_mapping = paged_metadata.slot_mapping.index_select(0, rank1_row_indices).contiguous()

    local_query_lengths = front_lens if cp_rank == 0 else back_lens
    local_kv_lengths = tuple(
        (kv - q) + front if cp_rank == 0 else kv
        for q, kv, front in zip(q_seq_lens, kv_seq_lens, front_lens, strict=True)
    )
    cu = [0]
    for width in local_query_lengths:
        cu.append(cu[-1] + width)
    local_cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    local_kv_seq_lens = torch.tensor(local_kv_lengths, dtype=torch.int32, device=device)
    local_slot_mapping = rank0_slot_mapping if cp_rank == 0 else rank1_slot_mapping
    local_paged = PagedAttentionMetadata(
        caches=paged_metadata.caches,
        slot_mapping=local_slot_mapping,
        block_table=paged_metadata.block_table,
        kv_seq_lens=local_kv_seq_lens,
        cu_seqlens=local_cu_seqlens,
        query_lengths=local_query_lengths,
        kv_lengths=local_kv_lengths,
        max_query_len=max(local_query_lengths),
        max_seq_len=max(local_kv_lengths),
        is_prefill=True,
        is_graph=False,
    )
    local_gdn = _build_local_gdn_metadata(
        gdn_metadata, local_cu_seqlens, cp_rank=cp_rank, local_query_lengths=local_query_lengths
    )
    return PcpContext(
        cp_rank=cp_rank,
        cp_size=cp_size,
        batch_size=batch_size,
        is_batch=True,
        row_offsets=(0, first_total, num_rows),
        rank0_seq_ends=tuple(rank0_seq_ends),
        max_rows=max(first_total, second_total),
        replicate_final_state=replicate_final_state,
        replicate_live_gdn_state=replicate_live_gdn_state,
        global_slot_mapping=paged_metadata.slot_mapping,
        local_paged_metadata=local_paged,
        local_gdn_metadata=local_gdn,
        rank0_row_indices=rank0_row_indices,
        rank1_row_indices=rank1_row_indices,
        unpermute_indices=unpermute_indices,
        rank0_slot_mapping=rank0_slot_mapping,
        rank1_slot_mapping=rank1_slot_mapping,
        conv_prefix_row_indices=conv_prefix_row_indices,
        rank0_query_lengths=front_lens,
        rank1_query_lengths=back_lens,
    )


def _build_local_gdn_metadata(
    gdn_metadata: GdnMetadata | None,
    local_cu_seqlens: torch.Tensor,
    *,
    cp_rank: int,
    local_query_lengths: tuple[int, ...] | None = None,
) -> GdnMetadata | None:
    if gdn_metadata is None:
        return None
    has_initial = (
        gdn_metadata.has_initial_state
        if cp_rank == 0
        else torch.ones_like(gdn_metadata.has_initial_state, dtype=torch.bool)
    )
    cu_seqlens_host = None
    if local_query_lengths is not None:
        acc = [0]
        for q_len in local_query_lengths:
            acc.append(acc[-1] + q_len)
        cu_seqlens_host = tuple(acc)
    validity_host = None
    if gdn_metadata.validity_host_values is not None:
        validity_host = (
            gdn_metadata.validity_host_values if cp_rank == 0 else (True,) * len(gdn_metadata.validity_host_values)
        )
    return GdnMetadata(
        state_caches=gdn_metadata.state_caches,
        read_state_indices=gdn_metadata.read_state_indices,
        write_state_indices=gdn_metadata.write_state_indices,
        has_initial_state=has_initial,
        cu_seqlens=local_cu_seqlens,
        is_prefill=True,
        read_state_ids_host_values=gdn_metadata.read_state_ids_host_values,
        write_state_ids_host_values=gdn_metadata.write_state_ids_host_values,
        cu_seqlens_host=cu_seqlens_host,
        validity_host_values=validity_host,
    )


def build_pcp_context(
    *,
    num_rows: int,
    cp_size: int,
    cp_rank: int,
    instance_role: str,
    enable_prefix_cache: bool,
    max_tokens_per_chunk_for_prefill: int,
    paged_metadata: PagedAttentionMetadata | None,
    gdn_metadata: GdnMetadata | None,
    is_final_prefill_chunk: bool = False,
) -> PcpContext | None:
    """Build a 2-rank prefill CP context when the batch satisfies PCP admission rules."""
    if cp_size != _SUPPORTED_CP_SIZE or num_rows <= 0:
        return None
    if not (0 <= cp_rank < cp_size):
        raise ValueError(f"cp_rank={cp_rank} out of range for cp_size={cp_size}")
    if paged_metadata is None or type(paged_metadata) is not PagedAttentionMetadata:
        return None
    if not paged_metadata.is_prefill or paged_metadata.is_graph:
        return None
    if isinstance(gdn_metadata, GdnSpecVerifyMetadata):
        return None
    if not distributed.has_cp_group(paged_metadata.slot_mapping.device):
        return None
    if not paged_metadata.query_lengths or len(paged_metadata.query_lengths) != len(paged_metadata.kv_lengths):
        return None
    is_pd_prefill = instance_role.upper() == "PREFILL"
    if len(paged_metadata.query_lengths) == 1:
        ctx = _build_single_sequence_context(
            num_rows=num_rows,
            cp_rank=cp_rank,
            cp_size=cp_size,
            is_pd_prefill=is_pd_prefill,
            enable_prefix_cache=enable_prefix_cache,
            max_tokens_per_chunk_for_prefill=max_tokens_per_chunk_for_prefill,
            paged_metadata=paged_metadata,
            gdn_metadata=gdn_metadata,
        )
    else:
        ctx = _build_multibatch_context(
            num_rows=num_rows,
            cp_rank=cp_rank,
            cp_size=cp_size,
            is_pd_prefill=is_pd_prefill,
            enable_prefix_cache=enable_prefix_cache,
            max_tokens_per_chunk_for_prefill=max_tokens_per_chunk_for_prefill,
            paged_metadata=paged_metadata,
            gdn_metadata=gdn_metadata,
        )
    if ctx is not None and is_pd_prefill and is_final_prefill_chunk:
        ctx.replicate_live_gdn_state = False
    return ctx
