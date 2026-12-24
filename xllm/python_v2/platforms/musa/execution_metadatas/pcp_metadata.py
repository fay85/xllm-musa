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

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from xllm.python_v2.model_executor.model_input import PcpHiddenLayout, PcpStepInfo, ShardedEmbedding
from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadata, GdnSpecVerifyMetadata
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed

_ROW_ALIGNMENT = 256
_BATCH_ROW_ALIGNMENT = 64
_MIN_BATCH_SEQ_ROWS = 128
_MIN_BATCH_TAIL_ROWS = 32
_DEFAULT_CONV_STATE_LEN = 3
_SUPPORTED_CP_SIZE = 2
_DEFAULT_ATTENTION_COST_PER_PAIR = 8.5e-6
_OTHER_RANK_KV_COST_PER_ROW = 0.04
_LOCAL_TOKEN_BUCKET_STRIDE = 512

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


@dataclass(slots=True)
class PcpMetadata:
    """Prepared per-forward metadata for 2-rank prefill context parallelism."""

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
    allow_skip_gather: bool = False
    defer_state_sync: bool = False
    selected_token_idxes: tuple[int, ...] = ()
    sharded_input_embedding: ShardedEmbedding | None = None

    @property
    def global_rows(self) -> int:
        return self.row_offsets[-1]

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
            if slots is None:
                raise RuntimeError("Missing batch slot mapping for PCP rank")
            return slots
        return self.global_slot_mapping[self.row_offsets[rank] : self.row_offsets[rank + 1]].contiguous()

    def shard_rows(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        norm_dim = dim if dim >= 0 else tensor.ndim + dim
        if self.is_batch:
            indices = self.rank0_row_indices if self.cp_rank == 0 else self.rank1_row_indices
            if indices is None:
                raise RuntimeError("Missing batch row indices for PCP rank")
            return tensor.index_select(norm_dim, indices).contiguous()
        begin = self.row_offsets[self.cp_rank]
        length = self.rows_of(self.cp_rank)
        return tensor.narrow(norm_dim, begin, length).contiguous()

    def to_sharded_layout(self) -> PcpHiddenLayout:
        return PcpHiddenLayout(kind="SHARDED", global_rows=self.global_rows, row_offsets=self.row_offsets)


def validate_sharded_embedding_for_metadata(
    sharded_embedding: ShardedEmbedding,
    pcp_meta: PcpMetadata | None,
) -> None:
    if pcp_meta is None:
        raise RuntimeError("Received sharded PCP input embedding without an active PcpMetadata plan")
    if sharded_embedding.global_rows != pcp_meta.global_rows or sharded_embedding.row_offsets != pcp_meta.row_offsets:
        raise ValueError(
            "Sharded PCP input embedding layout "
            f"(global_rows={sharded_embedding.global_rows}, row_offsets={sharded_embedding.row_offsets}) "
            f"does not match target plan (global_rows={pcp_meta.global_rows}, row_offsets={pcp_meta.row_offsets})"
        )
    expected_local_rows = pcp_meta.rows_of(pcp_meta.cp_rank)
    if sharded_embedding.tensor.shape[0] != expected_local_rows:
        raise ValueError(
            f"Sharded PCP input embedding local rows ({sharded_embedding.tensor.shape[0]}) "
            f"do not match rank {pcp_meta.cp_rank} rows ({expected_local_rows})"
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


def _build_single_sequence_metadata(
    *,
    num_rows: int,
    cp_rank: int,
    cp_size: int,
    is_pd_prefill: bool,
    enable_prefix_cache: bool,
    is_final_prefill_chunk: bool,
    paged_metadata: PagedAttentionMetadata,
    gdn_metadata: GdnMetadata | None,
    allow_skip_gather: bool,
    defer_state_sync: bool,
    selected_token_idxes: tuple[int, ...],
) -> PcpMetadata | None:
    q_len_total = paged_metadata.query_lengths[0]
    kv_len_total = paged_metadata.kv_lengths[0]
    if num_rows != q_len_total:
        return None
    history_rows = kv_len_total - q_len_total
    if history_rows < 0:
        return None
    replicate_final_state = (not is_pd_prefill) or enable_prefix_cache or (not is_final_prefill_chunk)
    replicate_live_gdn_state = (not is_pd_prefill) or (not is_final_prefill_chunk)
    first_rows = balanced_first_rows(num_rows, history_rows, replicate_final_state)
    if first_rows == 0:
        return None

    row_offsets = (0, first_rows, num_rows)
    begin = row_offsets[cp_rank]
    end = row_offsets[cp_rank + 1]
    q_len = end - begin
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
    return PcpMetadata(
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
        allow_skip_gather=allow_skip_gather,
        defer_state_sync=defer_state_sync,
        selected_token_idxes=selected_token_idxes,
    )


def _build_multibatch_metadata(
    *,
    num_rows: int,
    cp_rank: int,
    cp_size: int,
    is_pd_prefill: bool,
    enable_prefix_cache: bool,
    is_final_prefill_chunk: bool,
    paged_metadata: PagedAttentionMetadata,
    gdn_metadata: GdnMetadata | None,
    allow_skip_gather: bool,
    defer_state_sync: bool,
    selected_token_idxes: tuple[int, ...],
) -> PcpMetadata | None:
    q_seq_lens = paged_metadata.query_lengths
    kv_seq_lens = paged_metadata.kv_lengths
    if sum(q_seq_lens) != num_rows:
        return None
    replicate_final_state = (not is_pd_prefill) or enable_prefix_cache or (not is_final_prefill_chunk)
    replicate_live_gdn_state = (not is_pd_prefill) or (not is_final_prefill_chunk)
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
    return PcpMetadata(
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
        allow_skip_gather=allow_skip_gather,
        defer_state_sync=defer_state_sync,
        selected_token_idxes=selected_token_idxes,
    )


def build_pcp_metadata(
    *,
    num_rows: int,
    cp_size: int,
    cp_rank: int,
    instance_role: str,
    enable_prefix_cache: bool,
    paged_metadata: PagedAttentionMetadata | None,
    gdn_metadata: GdnMetadata | None,
    step_info: PcpStepInfo | None = None,
    is_final_prefill_chunk: bool | None = None,
) -> PcpMetadata | None:
    """Build a 2-rank prefill CP metadata plan when admission rules are satisfied."""
    if cp_size != _SUPPORTED_CP_SIZE or num_rows <= 0:
        return None
    if not (0 <= cp_rank < cp_size):
        raise ValueError(f"cp_rank={cp_rank} out of range for cp_size={cp_size}")
    if paged_metadata is None or type(paged_metadata) is not PagedAttentionMetadata:
        return None
    if paged_metadata.block_table is None:
        return None
    if not paged_metadata.is_prefill or paged_metadata.is_graph:
        return None
    if isinstance(gdn_metadata, GdnSpecVerifyMetadata):
        return None
    if not distributed.has_cp_group(paged_metadata.slot_mapping.device):
        return None
    if not paged_metadata.query_lengths or len(paged_metadata.query_lengths) != len(paged_metadata.kv_lengths):
        return None

    allow_skip_gather = bool(step_info.allow_skip_gather) if step_info is not None else False
    defer_state_sync = bool(step_info.defer_state_sync) if step_info is not None else False
    selected_idxes = tuple(int(x) for x in step_info.selected_token_idxes) if step_info is not None else ()
    if is_final_prefill_chunk is None:
        is_final = bool(step_info.is_final_prefill_chunk) if step_info is not None else False
    else:
        is_final = bool(is_final_prefill_chunk)
    is_pd_prefill = instance_role.upper() == "PREFILL"

    if len(paged_metadata.query_lengths) == 1:
        return _build_single_sequence_metadata(
            num_rows=num_rows,
            cp_rank=cp_rank,
            cp_size=cp_size,
            is_pd_prefill=is_pd_prefill,
            enable_prefix_cache=enable_prefix_cache,
            is_final_prefill_chunk=is_final,
            paged_metadata=paged_metadata,
            gdn_metadata=gdn_metadata,
            allow_skip_gather=allow_skip_gather,
            defer_state_sync=defer_state_sync,
            selected_token_idxes=selected_idxes,
        )
    return _build_multibatch_metadata(
        num_rows=num_rows,
        cp_rank=cp_rank,
        cp_size=cp_size,
        is_pd_prefill=is_pd_prefill,
        enable_prefix_cache=enable_prefix_cache,
        is_final_prefill_chunk=is_final,
        paged_metadata=paged_metadata,
        gdn_metadata=gdn_metadata,
        allow_skip_gather=allow_skip_gather,
        defer_state_sync=defer_state_sync,
        selected_token_idxes=selected_idxes,
    )
