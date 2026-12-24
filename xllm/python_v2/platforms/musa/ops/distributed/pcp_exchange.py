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

import threading
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch
import torch.distributed as dist

from xllm.python_v2.platforms.musa.execution_metadatas.pcp_metadata import PcpMetadata
from xllm.python_v2.platforms.musa.ops.cache import reshape_paged_cache
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed

_DEFAULT_CONV_STATE_LEN = 3
_MAX_COALESCED_TENSORS = 128

_THREAD_LOCAL_STATE = threading.local()


def _get_pending_deferred_works() -> list[tuple[dist.Work | None, list[torch.Tensor], Callable[[], None] | None]]:
    works = getattr(_THREAD_LOCAL_STATE, "pending_deferred_works", None)
    if works is None:
        works = []
        _THREAD_LOCAL_STATE.pending_deferred_works = works
    return works


def drain_pending_deferred_sync() -> None:
    pending = _get_pending_deferred_works()
    if not pending:
        return
    works = list(pending)
    pending.clear()
    first_error: BaseException | None = None
    try:
        for work, _keep_alive, post_wait in works:
            try:
                if work is not None:
                    work.wait()
                if post_wait is not None and first_error is None:
                    post_wait()
            except BaseException as exc:  # noqa: BLE001
                if first_error is None:
                    first_error = exc
    finally:
        for _work, keep_alive, _post_wait in works:
            keep_alive.clear()
    if first_error is not None:
        raise first_error


def _write_kv_rows(
    kv_rows: torch.Tensor,
    slot_mapping: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    kv_size = num_kv_heads * head_dim
    num_rows = kv_rows.shape[0]
    keys = kv_rows[:, :kv_size].reshape(num_rows, num_kv_heads, head_dim)
    values = kv_rows[:, kv_size:].reshape(num_rows, num_kv_heads, head_dim)
    reshape_paged_cache(slot_mapping, keys, values, key_cache, value_cache)


def _is_u128_packable_shape(tensor: torch.Tensor, expected_bytes: int | None = None) -> bool:
    nbytes = int(tensor.numel() * tensor.element_size())
    if nbytes <= 0 or nbytes % 16:
        return False
    if expected_bytes is not None and nbytes != expected_bytes:
        return False
    return tensor.is_contiguous()


def _require_u128_aligned(tensors: Sequence[torch.Tensor], label: str) -> None:
    for tensor in tensors:
        if not tensor.is_contiguous() or tensor.data_ptr() % 16 != 0:
            raise RuntimeError(f"{label} requires contiguous 16-byte aligned tensors")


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
class PcpExchange:
    """Execute KV/GDN communication and deferred sync for a prepared PcpMetadata plan."""

    metadata: PcpMetadata
    _deferred_kv: list[_DeferredKv] = field(default_factory=list)
    _deferred_states: list[_DeferredState] = field(default_factory=list)
    _pending_receives: deque[tuple[dist.Work | None, torch.Tensor]] = field(default_factory=deque)
    _in_flight_sends: list[torch.Tensor] = field(default_factory=list)
    _in_flight_send_works: list[dist.Work] = field(default_factory=list)

    @property
    def cp_rank(self) -> int:
        return self.metadata.cp_rank

    @property
    def cp_size(self) -> int:
        return self.metadata.cp_size

    @property
    def batch_size(self) -> int:
        return self.metadata.batch_size

    @property
    def is_batch(self) -> bool:
        return self.metadata.is_batch

    @property
    def row_offsets(self) -> tuple[int, int, int]:
        return self.metadata.row_offsets

    @property
    def max_rows(self) -> int:
        return self.metadata.max_rows

    @property
    def receives_prefix_state(self) -> bool:
        return self.metadata.receives_prefix_state

    @property
    def local_slot_mapping(self) -> torch.Tensor:
        return self.metadata.local_slot_mapping

    @property
    def rank0_query_lengths(self) -> tuple[int, ...]:
        return self.metadata.rank0_query_lengths

    @property
    def rank1_query_lengths(self) -> tuple[int, ...]:
        return self.metadata.rank1_query_lengths

    def rows_of(self, rank: int) -> int:
        return self.metadata.rows_of(rank)

    def slots_of(self, rank: int) -> torch.Tensor:
        return self.metadata.slots_of(rank)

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
        if conv_state_len == _DEFAULT_CONV_STATE_LEN and self.metadata.conv_prefix_row_indices is not None:
            row_indices = self.metadata.conv_prefix_row_indices
        else:
            if len(self.metadata.rank0_seq_ends) != self.batch_size:
                raise ValueError("Missing rank0_seq_ends for multi-batch conv prefix extraction")
            cpu_idx: list[int] = []
            for seq_end in self.metadata.rank0_seq_ends:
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
        if not self.metadata.replicate_final_state:
            return
        root_rank = self.cp_size - 1
        rows = (
            wire_kv
            if self.cp_rank == root_rank
            else torch.empty((self.rows_of(root_rank), 2 * kv_size), dtype=wire_kv.dtype, device=wire_kv.device)
        )
        self._deferred_kv.append(_DeferredKv(rows, key_cache, value_cache, num_kv_heads, head_dim, is_fp8_wire))

    def defer_final_state(self, cache: torch.Tensor, indices: torch.Tensor, *, single_slot_id: int = -1) -> None:
        if not self.metadata.replicate_live_gdn_state:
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
        if not all(_is_u128_packable_shape(item.rows, bytes_per) for item in self._deferred_kv):
            return False, None, None
        packed = torch.empty((n, bytes_per), dtype=torch.uint8, device=first_rows.device)
        if self.cp_rank == root_rank:
            srcs = [item.rows for item in self._deferred_kv]
            _require_u128_aligned(srcs, "multi_tensor_pack_bytes (coalesced KV)")
            if not torch.ops.xllm_ops.multi_tensor_pack_bytes(srcs, packed):
                raise RuntimeError("multi_tensor_pack_bytes failed for coalesced KV")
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
                if _is_u128_packable_shape(slot_view, nbytes):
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

        kv_coalesced = False
        packed_kv: torch.Tensor | None = None
        kv_work: dist.Work | None = None
        launched_states: list[tuple[list[torch.Tensor], torch.Tensor, dist.Work | None]] = []
        kv_work_handled = False
        pending_works = _get_pending_deferred_works()
        try:
            kv_coalesced, packed_kv, kv_work = self._launch_coalesced_kv(root_rank)
            state_groups, uncoalesced_states = self._partition_coalesced_states()
            for bytes_per, views in state_groups:
                packed = torch.empty((len(views), bytes_per), dtype=torch.uint8, device=views[0].device)
                if is_root:
                    _require_u128_aligned(views, "multi_tensor_pack_bytes (coalesced GDN state)")
                    if not torch.ops.xllm_ops.multi_tensor_pack_bytes(views, packed):
                        raise RuntimeError("multi_tensor_pack_bytes failed for coalesced GDN state")
                work = distributed.cp_broadcast(packed, root_rank, device=packed.device, async_op=True)
                launched_states.append((views, packed, work))

            can_defer_kv = defer_sync and not launched_states and not uncoalesced_states
            if kv_coalesced:
                if packed_kv is None:
                    raise RuntimeError("Coalesced KV broadcast returned no packed buffer")
                deferred_kv = list(self._deferred_kv)
                root_slots = self.slots_of(root_rank) if not is_root else None

                def _unpack_kv() -> None:
                    if is_root:
                        return
                    if root_slots is None:
                        raise RuntimeError("Missing root slot mapping for coalesced KV unpack")
                    for idx, item in enumerate(deferred_kv):
                        slice_rows = packed_kv[idx].view(item.rows.dtype).view(item.rows.shape)
                        kv_write = slice_rows.view(torch.float8_e4m3fn) if item.is_fp8_wire else slice_rows
                        _write_kv_rows(
                            kv_write, root_slots, item.k_cache, item.v_cache, item.num_kv_heads, item.head_dim
                        )

                if can_defer_kv:
                    pending_works.append((kv_work, [packed_kv], _unpack_kv))
                    kv_work_handled = True
                else:
                    if kv_work is not None:
                        kv_work.wait()
                    kv_work_handled = True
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
                        if root_slots is None:
                            raise RuntimeError("Missing root slot mapping for deferred KV unpack")
                        kv_write = r.view(torch.float8_e4m3fn) if it.is_fp8_wire else r
                        _write_kv_rows(kv_write, root_slots, it.k_cache, it.v_cache, it.num_kv_heads, it.head_dim)

                    if can_defer_kv:
                        pending_works.append((work, [rows], _unpack_single))
                    else:
                        if work is not None:
                            work.wait()
                        _unpack_single()

            while launched_states:
                views, packed, work = launched_states.pop(0)
                if work is not None:
                    work.wait()
                if not is_root:
                    _require_u128_aligned(views, "multi_tensor_unpack_bytes (coalesced GDN state)")
                    if not torch.ops.xllm_ops.multi_tensor_unpack_bytes(packed, views):
                        raise RuntimeError("multi_tensor_unpack_bytes failed for coalesced GDN state")

            for item in uncoalesced_states:
                self._broadcast_uncoalesced_state(item, root_rank)
        except BaseException:
            if not kv_work_handled and kv_work is not None:
                try:
                    kv_work.wait()
                except BaseException:  # noqa: BLE001
                    pass
            for _views, _packed, work in launched_states:
                if work is not None:
                    try:
                        work.wait()
                    except BaseException:  # noqa: BLE001
                        pass
            raise
        finally:
            self._deferred_kv.clear()
            self._deferred_states.clear()

    def join_pending_sends(self) -> None:
        for work in self._in_flight_send_works:
            work.wait()
        self._in_flight_send_works.clear()

    def abort(self) -> None:
        while self._pending_receives:
            work, _rows = self._pending_receives.popleft()
            if work is not None:
                try:
                    work.wait()
                except BaseException:  # noqa: BLE001
                    pass
        for work in self._in_flight_send_works:
            try:
                work.wait()
            except BaseException:  # noqa: BLE001
                pass
        self._in_flight_send_works.clear()
        self._in_flight_sends.clear()
        self._deferred_kv.clear()
        self._deferred_states.clear()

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
        if self.metadata.unpermute_indices is None:
            raise RuntimeError("Missing unpermute indices for multi-batch PCP gather")
        return packed.index_select(0, self.metadata.unpermute_indices)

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
