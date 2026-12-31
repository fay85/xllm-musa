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

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.execution_metadatas.mtp_draft_metadata import (
    MtpDraftMetadata,
    mtp_draft_selection,
    mtp_step_kv_lengths,
)
from xllm.python_v2.platforms.musa.ops.attention.fa3_kernels import (
    SINGLE_SPLIT_DECODE_MAX_LEN,
    fp8_decode_fa3_params,
    get_fa3_scheduler_metadata,
    make_fa3_scheduler_updater,
)
from xllm.python_v2.platforms.musa.ops.cache import normalize_layer_caches
from xllm.python_v2.utils.utils import derive_layer_types, merge_text_config


@dataclass(frozen=True, slots=True)
class FusedPagedAttentionUpdate:
    src_block_table: torch.Tensor
    src_slot_mapping: torch.Tensor
    src_kv_seq_lens: torch.Tensor
    dst_block_table: torch.Tensor
    dst_slot_mapping: torch.Tensor
    dst_kv_seq_lens: torch.Tensor
    query_width: int
    clear_block_table_tail: bool
    requests: int
    request_capacity: int
    lengths: tuple[int, ...]


@dataclass(slots=True)
class _GraphSchedulerUsage:
    """Shared by all layers and recursive draft steps of one captured graph."""

    packed: bool = False
    legacy: bool = False


@dataclass(slots=True)
class PagedAttentionMetadata:
    """kv_lengths contains exact host lengths or None; max_seq_len is only an upper bound."""

    caches: Mapping[int, tuple[torch.Tensor, torch.Tensor]]
    slot_mapping: torch.Tensor
    block_table: torch.Tensor | None
    kv_seq_lens: torch.Tensor
    cu_seqlens: torch.Tensor
    query_lengths: tuple[int, ...]
    kv_lengths: tuple[int, ...] | None
    max_query_len: int
    max_seq_len: int
    is_prefill: bool
    is_graph: bool = False
    schedulers: dict[tuple[object, ...], torch.Tensor] = field(default_factory=dict)
    graph_scheduler: torch.Tensor | None = None
    graph_scheduler_usage: _GraphSchedulerUsage | None = None
    # Later MTP steps each keep the KV lengths and FA3 plan the captured kernel reads.
    draft_step_lengths_buffer: torch.Tensor | None = None
    draft_step_schedulers: tuple[torch.Tensor, ...] = ()
    graph_scheduler_updater: Callable[[torch.Tensor, torch.Tensor, int | None, int | None], None] | None = None
    draft_step_scheduler_updaters: tuple[Callable[[torch.Tensor, torch.Tensor, int | None, int | None], None], ...] = ()
    in_graph_draft_schedulers: bool = False
    should_precompute_verify_greedy_tokens: bool = False
    decode_plans: dict[tuple[object, ...], tuple[torch.Tensor, int]] = field(default_factory=dict, init=False)
    _last_update_requests: int = field(default=-1, repr=False, compare=False)

    def consume_graph_scheduler(self) -> torch.Tensor | None:
        if self.graph_scheduler_usage is not None and self.graph_scheduler is not None:
            self.graph_scheduler_usage.legacy = True
        return self.graph_scheduler

    @property
    def needs_graph_scheduler(self) -> bool:
        usage = self.graph_scheduler_usage
        return self.graph_scheduler is not None and (usage is None or usage.legacy or not usage.packed)

    @property
    def draft_step_lengths(self) -> tuple[torch.Tensor, ...]:
        return () if self.draft_step_lengths_buffer is None else self.draft_step_lengths_buffer.unbind()

    def reset_step(self) -> None:
        self.schedulers.clear()
        self.decode_plans.clear()

    @property
    def cached_query_widths(self) -> tuple[int, ...] | None:
        widths = self.query_lengths
        if not self.is_prefill or len(widths) < 2 or self.kv_lengths is None or self.kv_lengths == widths:
            return None
        return widths if min(widths) > 0 else None

    def small_cached_widths(self, rows: int) -> tuple[int, ...] | None:
        """Keep short cached tails on their small-M projection kernels."""
        widths = self.cached_query_widths
        return widths if widths is not None and min(widths) <= 128 and sum(widths) == rows else None

    def resolve_kv_lengths(self) -> tuple[int, ...]:
        """Materialize device-only draft lengths once per step for host-side attention."""
        if self.kv_lengths is None:
            self.kv_lengths = tuple(self.kv_seq_lens.tolist())
        return self.kv_lengths


class PagedAttentionMetadataBuilder:
    metadata_type = PagedAttentionMetadata

    def __init__(
        self,
        layer_ids: Sequence[int],
        kv_heads: int,
        head_dim: int,
        max_model_len: int,
        *,
        query_width: int = 1,
        num_heads: int = 0,
    ) -> None:
        self._query_width = query_width
        self._layer_ids = tuple(layer_ids)
        self._geometry = (kv_heads, head_dim)
        self._num_heads = num_heads
        self._max_model_len = max_model_len
        self._max_blocks = 0
        self._page_size = 0
        self._kv_dtype: torch.dtype | None = None
        self._caches: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> PagedAttentionMetadataBuilder | None:
        config = merge_text_config(config)
        kinds = derive_layer_types(config)
        ids = tuple(i for i, kind in enumerate(kinds) if kind == "full_attention")
        if not ids:
            return None
        tp = int(config.get("tp_size", 1))
        heads = int(config.get("n_kv_heads", config.get("num_key_value_heads", 0)))
        query_heads = int(config.get("n_heads", config.get("num_attention_heads", 0)))
        dim = int(config.get("head_dim", int(config.get("hidden_size", 0)) // max(query_heads, 1)))
        if (
            tp <= 0
            or heads <= 0
            or dim <= 0
            or query_heads < 0
            or (heads >= tp and heads % tp)
            or (heads < tp and tp % heads)
        ):
            raise ValueError("Invalid MUSA paged attention head geometry")
        sharded_kv = max(1, heads // tp)
        sharded_q = max(1, query_heads // tp) if query_heads > 0 else 0
        if query_heads > 0 and ((query_heads >= tp and query_heads % tp) or sharded_q % sharded_kv != 0):
            raise ValueError("Invalid MUSA paged attention head geometry")
        maximum = int(config.get("max_model_len", config.get("max_position_embeddings", 262144)))
        if maximum <= 0:
            raise ValueError("max_model_len must be positive")
        return cls(
            ids,
            sharded_kv,
            dim,
            maximum,
            query_width=int(config.get("query_width", 1)),
            num_heads=sharded_q,
        )

    def bind_kv_caches(self, caches: Sequence[object]) -> None:
        normalized = normalize_layer_caches(caches)
        bound: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        shape = None
        for layer in self._layer_ids:
            if layer >= len(normalized):
                raise ValueError(f"Paged attention cache is missing for layer {layer}")
            key, value = normalized[layer].key, normalized[layer].value
            if key is None or value is None or key.ndim != 4 or key.shape != value.shape:
                raise ValueError("Paged attention requires matching [pages, page_size, kv_heads, head_dim] caches")
            if key.shape[2:] != self._geometry or min(key.shape[:2]) <= 0:
                raise ValueError("Paged attention cache geometry disagrees with the model")
            if (
                key.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
                or key.dtype != value.dtype
                or key.device != value.device
            ):
                raise ValueError("MUSA paged K/V caches must share a supported dtype and device")
            if shape is not None and tuple(key.shape) != shape:
                raise ValueError("Paged attention layers have inconsistent cache shapes")
            shape = tuple(key.shape)
            bound[layer] = key, value
        self._caches = bound
        self._max_blocks = (self._max_model_len + shape[1] - 1) // shape[1]
        self._page_size = shape[1]
        self._kv_dtype = next(iter(bound.values()))[0].dtype

    def _resolve_and_validate_host_lengths(
        self,
        input_batch: InputBatch,
        metadata: AttentionMetadataView,
        widths: Sequence[int],
        dummy: bool,
        block_table: torch.Tensor | None,
    ) -> tuple[int, ...]:
        if not widths or any(width <= 0 for width in widths):
            raise ValueError("Paged attention requires nonempty queries")
        lengths = metadata.kv_seq_lens_host_values
        if lengths is None:
            lengths = (
                tuple(widths)
                if dummy
                else tuple(
                    computed + scheduled
                    for computed, scheduled in zip(input_batch.num_computed_tokens, widths, strict=True)
                )
            )
        if len(lengths) != len(widths) or any(
            kv < query or kv > self._max_model_len for kv, query in zip(lengths, widths)
        ):
            raise ValueError("KV lengths must contain each complete query and fit max_model_len")
        if block_table is not None and (block_table.ndim != 2 or block_table.shape[0] != len(widths)):
            raise ValueError("Paged attention block table must have one row per query")
        if block_table is not None:
            page_size = self._page_size if self._page_size > 0 else next(iter(self._caches.values()))[0].shape[1]
            if max(lengths) > block_table.shape[1] * page_size:
                raise ValueError("Paged attention block table does not cover the KV lengths")
        return tuple(lengths)

    def build(self, input_batch: InputBatch, metadata: object | None) -> PagedAttentionMetadata:
        if not isinstance(metadata, AttentionMetadataView):
            raise TypeError("Paged attention requires MUSA attention metadata")
        if not self._caches:
            raise RuntimeError("Paged attention caches must be bound before execution")
        device = input_batch.input_ids.device
        if any(key.device != device for key, _ in self._caches.values()):
            raise ValueError("Paged attention cache device disagrees with the input")
        dummy = input_batch.is_dummy and input_batch.num_reqs == 0
        widths = (input_batch.num_tokens,) if dummy else input_batch.num_scheduled_tokens
        block_table = metadata.block_table
        lengths = self._resolve_and_validate_host_lengths(input_batch, metadata, widths, dummy, block_table)
        if block_table is None and lengths != widths:
            raise ValueError("Cached-prefix attention requires a block table")
        if metadata.slot_mapping.device != device or metadata.slot_mapping.dtype not in (torch.int32, torch.int64):
            raise ValueError("Paged attention cache slots must use integer tensors on the input device")
        for tensor in (metadata.kv_seq_lens, metadata.q_cu_seq_lens, block_table):
            if tensor is not None and (tensor.device != device or tensor.dtype not in (torch.int32, torch.int64)):
                raise ValueError("Paged attention indices must use integer tensors on the input device")
        if metadata.slot_mapping.shape != (input_batch.num_tokens,):
            raise ValueError("Paged attention requires one cache slot per token")
        kv = metadata.kv_seq_lens
        if kv is None:
            kv = torch.tensor(lengths, dtype=torch.int32, device=device)
        if kv.shape != (len(widths),):
            raise ValueError("Paged attention requires one KV length per query")
        cu = metadata.q_cu_seq_lens
        boundaries = (0, input_batch.num_tokens) if dummy else input_batch.query_start_loc
        if cu is None:
            cu = torch.tensor(boundaries, dtype=torch.int32, device=device)
        if cu.shape != (len(widths) + 1,):
            raise ValueError("Paged attention cumulative query boundaries have invalid shape")
        return self.metadata_type(
            self._caches,
            metadata.slot_mapping.to(torch.int32).contiguous(),
            None if block_table is None else block_table.to(torch.int32).contiguous(),
            kv.to(torch.int32).contiguous(),
            cu.to(torch.int32).contiguous(),
            tuple(widths),
            tuple(lengths),
            max(widths),
            max(lengths),
            not metadata.is_spec_verify
            and (metadata.is_prefill or metadata.is_chunked_prefill or any(input_batch.is_prefilling)),
        )

    def _make_graph_scheduler_updater(
        self,
        kv_seq_lens: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> Callable[[torch.Tensor, torch.Tensor, int | None, int | None], None] | None:
        requests = kv_seq_lens.numel()
        kv_heads, head_dim = self._geometry
        width = self._query_width
        pack_gqa, num_splits = (
            fp8_decode_fa3_params(requests) if width == 1 and self._kv_dtype == torch.float8_e4m3fn else (None, 0)
        )
        return make_fa3_scheduler_updater(
            batch_size=requests,
            max_seqlen_q=width,
            max_seqlen_k=max(self._max_model_len, width),
            num_heads_q=self._num_heads,
            num_heads_kv=kv_heads,
            headdim=head_dim,
            headdim_v=head_dim,
            qkv_dtype=self._kv_dtype,
            cu_seqlens_q=cu_seqlens if width > 1 else None,
            page_size=self._page_size,
            causal=True,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
        )

    def _refresh_main_graph_scheduler(
        self,
        persistent_metadata: PagedAttentionMetadata,
        lengths: tuple[int, ...] | None,
    ) -> None:
        if not persistent_metadata.needs_graph_scheduler or persistent_metadata.graph_scheduler is None:
            return
        max_seq_len = max(lengths) if lengths else None
        if persistent_metadata.graph_scheduler_updater is not None:
            width = self._query_width
            eff_max_k = max(max_seq_len or self._max_model_len, width)
            num_splits: int | None = None
            if not (width == 1 and self._kv_dtype == torch.float8_e4m3fn):
                single_split = width == 1 and max_seq_len is not None and max_seq_len <= SINGLE_SPLIT_DECODE_MAX_LEN
                num_splits = 1 if single_split else 0
            persistent_metadata.graph_scheduler_updater(
                persistent_metadata.kv_seq_lens,
                persistent_metadata.graph_scheduler,
                eff_max_k,
                num_splits,
            )
            return
        fresh = self._build_graph_scheduler(
            persistent_metadata.kv_seq_lens,
            persistent_metadata.cu_seqlens,
            max_seq_len=max_seq_len,
        )
        if fresh is None or fresh.shape != persistent_metadata.graph_scheduler.shape:
            raise ValueError("FA3 graph scheduler shape changed during replay")
        persistent_metadata.graph_scheduler.copy_(fresh)

    def _build_graph_scheduler(
        self,
        kv_seq_lens: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seq_len: int | None = None,
    ) -> torch.Tensor | None:
        if kv_seq_lens.device.type != "musa" or self._num_heads <= 0 or self._page_size <= 0 or self._kv_dtype is None:
            return None

        requests = kv_seq_lens.numel()
        kv_heads, head_dim = self._geometry
        width = self._query_width
        # Allocate for the model limit, then plan each replay with the same
        # KV length and split policy as eager. Splits affect BF16 reductions.
        single_split = width == 1 and max_seq_len is not None and max_seq_len <= SINGLE_SPLIT_DECODE_MAX_LEN
        pack_gqa, num_splits = (
            fp8_decode_fa3_params(requests)
            if width == 1 and self._kv_dtype == torch.float8_e4m3fn
            else (None, 1 if single_split else 0)
        )
        return get_fa3_scheduler_metadata(
            batch_size=requests,
            max_seqlen_q=width,
            max_seqlen_k=max(max_seq_len or self._max_model_len, width),
            num_heads_q=self._num_heads,
            num_heads_kv=kv_heads,
            headdim=head_dim,
            headdim_v=head_dim,
            kv_seq_lens=kv_seq_lens,
            qkv_dtype=self._kv_dtype,
            cu_seqlens_q=cu_seqlens if width > 1 else None,
            page_size=self._page_size,
            causal=True,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
        )

    def allocate_persistent(self, input_batch: InputBatch, metadata: object | None) -> PagedAttentionMetadata:
        current = self.build(input_batch, metadata)
        dummy = input_batch.is_dummy and input_batch.num_reqs == 0
        width = self._query_width
        if current.is_prefill or (not dummy and any(query != width for query in current.query_lengths)):
            raise NotImplementedError("MUSA decode graphs require fixed-width queries")
        if current.block_table is None:
            raise ValueError("Paged decode graph requires a block table")
        rows, device = input_batch.num_tokens_after_padding, input_batch.input_ids.device
        if rows % width:
            raise ValueError("Paged attention graph capacities must contain complete queries")
        requests = rows // width
        kv_seq_lens = torch.full((requests,), width, dtype=torch.int32, device=device)
        cu_seqlens = torch.arange(requests + 1, dtype=torch.int32, device=device) * width
        graph_scheduler = self._build_graph_scheduler(kv_seq_lens, cu_seqlens)
        graph_scheduler_updater = (
            self._make_graph_scheduler_updater(kv_seq_lens, cu_seqlens)
            if graph_scheduler is not None and device.type == "musa"
            else None
        )
        if graph_scheduler_updater is not None and width == 1 and self._kv_dtype != torch.float8_e4m3fn:
            single_sched = self._build_graph_scheduler(
                kv_seq_lens, cu_seqlens, max_seq_len=min(SINGLE_SPLIT_DECODE_MAX_LEN, self._max_model_len)
            )
            if single_sched is None or graph_scheduler is None or single_sched.shape != graph_scheduler.shape:
                graph_scheduler_updater = None
        draft_step_lengths, draft_step_schedulers = self._allocate_draft_step_schedulers(
            input_batch, graph_scheduler, cu_seqlens
        )
        raw_draft_updaters = (
            tuple(self._make_graph_scheduler_updater(held, cu_seqlens) for held in draft_step_lengths.unbind())
            if draft_step_lengths is not None and draft_step_schedulers and device.type == "musa"
            else ()
        )
        all_draft_inplace = bool(raw_draft_updaters) and all(u is not None for u in raw_draft_updaters)
        draft_step_scheduler_updaters = (
            tuple(u for u in raw_draft_updaters if u is not None) if all_draft_inplace else ()
        )
        in_graph_draft_schedulers = (
            bool(draft_step_schedulers)
            and all_draft_inplace
            and device.type == "musa"
            and hasattr(torch.ops.xllm_ops, "qwen4_update_mtp_draft_step_lengths")
        )
        return self.metadata_type(
            self._caches,
            torch.full((rows,), -1, dtype=torch.int32, device=device),
            torch.zeros(requests, self._max_blocks, dtype=torch.int32, device=device),
            kv_seq_lens,
            cu_seqlens,
            (width,) * requests,
            None,
            width,
            self._max_model_len,
            False,
            True,
            graph_scheduler=graph_scheduler,
            graph_scheduler_usage=_GraphSchedulerUsage() if graph_scheduler is not None else None,
            draft_step_lengths_buffer=draft_step_lengths,
            draft_step_schedulers=draft_step_schedulers,
            graph_scheduler_updater=graph_scheduler_updater,
            draft_step_scheduler_updaters=draft_step_scheduler_updaters,
            in_graph_draft_schedulers=in_graph_draft_schedulers,
        )

    def prepare_fused_update(
        self,
        persistent_metadata: object,
        input_batch: InputBatch,
        metadata: object | None,
        device: torch.device,
    ) -> FusedPagedAttentionUpdate | None:
        if not isinstance(persistent_metadata, PagedAttentionMetadata) or not isinstance(
            metadata, AttentionMetadataView
        ):
            return None
        if input_batch.is_dummy:
            return None
        bt, slots, kv = metadata.block_table, metadata.slot_mapping, metadata.kv_seq_lens
        if (
            bt is None
            or kv is None
            or bt.device != device
            or slots.device != device
            or kv.device != device
            or bt.dtype != torch.int32
            or slots.dtype != torch.int32
            or kv.dtype != torch.int32
            or not bt.is_contiguous()
            or not slots.is_contiguous()
            or not kv.is_contiguous()
            or bt.ndim != 2
        ):
            return None
        width = self._query_width
        widths = input_batch.num_scheduled_tokens
        if not widths or any(w != width for w in widths):
            return None
        if not metadata.is_spec_verify and (
            metadata.is_prefill or metadata.is_chunked_prefill or any(input_batch.is_prefilling)
        ):
            return None
        lengths = self._resolve_and_validate_host_lengths(input_batch, metadata, widths, False, bt)
        requests = bt.shape[0]
        request_capacity = persistent_metadata.kv_seq_lens.numel()
        if requests > request_capacity or bt.shape[1] > self._max_blocks:
            return None
        if slots.shape != (input_batch.num_tokens,) or kv.shape != (requests,):
            return None
        if persistent_metadata.block_table is None:
            return None
        prev_requests = persistent_metadata._last_update_requests
        shrink = requests < request_capacity and (prev_requests == -1 or requests < prev_requests)
        bt_rows = request_capacity if shrink else requests
        if bt.shape[1] > persistent_metadata.block_table.shape[1] or persistent_metadata.block_table.shape[0] < bt_rows:
            return None
        return FusedPagedAttentionUpdate(
            src_block_table=bt,
            src_slot_mapping=slots,
            src_kv_seq_lens=kv,
            dst_block_table=persistent_metadata.block_table,
            dst_slot_mapping=persistent_metadata.slot_mapping,
            dst_kv_seq_lens=persistent_metadata.kv_seq_lens,
            query_width=width,
            clear_block_table_tail=shrink,
            requests=requests,
            request_capacity=request_capacity,
            lengths=lengths,
        )

    def finish_fused_update(
        self,
        persistent_metadata: PagedAttentionMetadata,
        input_batch: InputBatch,
        update: FusedPagedAttentionUpdate,
    ) -> None:
        persistent_metadata.kv_lengths = update.lengths if update.requests == update.request_capacity else None
        persistent_metadata._last_update_requests = update.requests
        self._refresh_main_graph_scheduler(persistent_metadata, update.lengths)
        if persistent_metadata.draft_step_schedulers and not persistent_metadata.in_graph_draft_schedulers:
            self._refresh_draft_step_schedulers(persistent_metadata, input_batch)

    def update_persistent(self, persistent_metadata: object, input_batch: InputBatch, metadata: object | None) -> None:
        if not isinstance(persistent_metadata, PagedAttentionMetadata) or not persistent_metadata.is_graph:
            raise TypeError("Paged attention received invalid graph metadata")
        if not isinstance(metadata, AttentionMetadataView):
            raise TypeError("Paged attention requires MUSA attention metadata")
        if not self._caches:
            raise RuntimeError("Paged attention caches must be bound before execution")
        rows = persistent_metadata.slot_mapping.numel()
        if input_batch.num_tokens_after_padding != rows:
            raise ValueError("Paged attention graph capacity or block-table availability changed")
        dummy = input_batch.is_dummy and input_batch.num_reqs == 0
        device = input_batch.input_ids.device
        is_prefill = not metadata.is_spec_verify and (
            metadata.is_prefill or metadata.is_chunked_prefill or any(input_batch.is_prefilling)
        )
        if is_prefill:
            raise ValueError("Prefill cannot update a decode graph")
        block_table = metadata.block_table
        if block_table is None:
            raise ValueError("Paged attention graph capacity or block-table availability changed")
        if block_table.device != device or block_table.dtype not in (torch.int32, torch.int64):
            raise ValueError("Paged attention indices must use integer tensors on the input device")
        if metadata.slot_mapping.device != device or metadata.slot_mapping.dtype not in (torch.int32, torch.int64):
            raise ValueError("Paged attention cache slots must use integer tensors on the input device")
        if metadata.slot_mapping.shape != (input_batch.num_tokens,):
            raise ValueError("Paged attention requires one cache slot per token")
        widths = (input_batch.num_tokens,) if dummy else input_batch.num_scheduled_tokens
        if not dummy and (not widths or any(width != self._query_width for width in widths)):
            raise ValueError("Prefill cannot update a decode graph")
        lengths = self._resolve_and_validate_host_lengths(input_batch, metadata, widths, dummy, block_table)
        if block_table.shape[1] > self._max_blocks:
            raise ValueError("Paged attention block table exceeds graph capacity")
        requests = block_table.shape[0]
        request_capacity = persistent_metadata.kv_seq_lens.numel()
        if requests > request_capacity:
            raise ValueError("Paged attention block table exceeds graph capacity")
        kv = None
        if not dummy:
            kv = metadata.kv_seq_lens
            if kv is None:
                kv = torch.tensor(lengths, dtype=torch.int32, device=device)
            elif kv.device != device or kv.dtype not in (torch.int32, torch.int64):
                raise ValueError("Paged attention indices must use integer tensors on the input device")
            if kv.shape != (requests,):
                raise ValueError("Paged attention requires one KV length per query")
        prev_requests = persistent_metadata._last_update_requests
        shrink = requests < request_capacity and (prev_requests == -1 or requests < prev_requests)
        if shrink:
            persistent_metadata.block_table[requests:].zero_()
        update_paged = getattr(torch.ops.xllm_ops, "qwen4_update_paged_decode_metadata", None)
        if device.type == "musa" and kv is not None and update_paged is not None:
            update_paged(
                block_table,
                metadata.slot_mapping,
                kv,
                persistent_metadata.block_table,
                persistent_metadata.slot_mapping,
                persistent_metadata.kv_seq_lens,
                self._query_width,
            )
        else:
            if shrink:
                persistent_metadata.kv_seq_lens[requests:].fill_(self._query_width)
            persistent_metadata.block_table[:requests, : block_table.shape[1]].copy_(block_table)
            if input_batch.num_tokens < rows:
                persistent_metadata.slot_mapping[input_batch.num_tokens :].fill_(-1)
            persistent_metadata.slot_mapping[: input_batch.num_tokens].copy_(metadata.slot_mapping)
            if kv is None:
                persistent_metadata.kv_seq_lens[:requests].fill_(self._query_width)
            else:
                persistent_metadata.kv_seq_lens[:requests].copy_(kv)
        persistent_metadata.kv_lengths = lengths if not dummy and requests == request_capacity else None
        persistent_metadata._last_update_requests = requests
        self._refresh_main_graph_scheduler(persistent_metadata, lengths)
        if persistent_metadata.draft_step_schedulers and not persistent_metadata.in_graph_draft_schedulers:
            self._refresh_draft_step_schedulers(persistent_metadata, input_batch)

    def _allocate_draft_step_schedulers(
        self,
        input_batch: InputBatch,
        graph_scheduler: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
    ) -> tuple[torch.Tensor | None, tuple[torch.Tensor, ...]]:
        sampling = input_batch.sampling
        if (
            graph_scheduler is None
            or self._query_width != 1
            or not isinstance(sampling, MtpDraftMetadata)
            or sampling.selected_rows is None
            or sampling.num_steps <= 1
        ):
            return None, ()
        later, remainder = divmod(cu_seqlens.numel() - 1, sampling.num_steps + 1)
        if remainder:
            message = "MTP draft graph requires complete verifier spans"
            raise ValueError(message)
        if sampling.selected_rows.numel() > later:
            raise ValueError("MTP selected-row count exceeds graph capacity")
        step_lengths = cu_seqlens.new_ones((sampling.num_steps - 1, later))
        schedulers: list[torch.Tensor] = []
        for lengths in step_lengths.unbind():
            scheduler = self._build_graph_scheduler(lengths, cu_seqlens)
            if scheduler is None or (schedulers and scheduler.shape != schedulers[0].shape):
                raise ValueError("MTP draft step scheduler must keep one captured shape")
            schedulers.append(scheduler)
        return step_lengths, tuple(schedulers)

    def _refresh_draft_step_schedulers(
        self,
        persistent_metadata: PagedAttentionMetadata,
        input_batch: InputBatch,
    ) -> None:
        selection = mtp_draft_selection(input_batch)
        if selection is None:
            raise ValueError("MTP graph replay requires draft row selection")
        selected, steps = selection
        schedulers = persistent_metadata.draft_step_schedulers
        lengths = persistent_metadata.draft_step_lengths_buffer
        if lengths is None or steps != len(schedulers) + 1 or lengths.size(0) != len(schedulers):
            raise ValueError("MTP draft step count must match graph capture")
        kv = persistent_metadata.kv_seq_lens
        if selected.numel() > lengths.size(1):
            raise ValueError("MTP selected-row count exceeds graph capacity")
        selected = selected.to(device=kv.device)
        update_lengths = getattr(torch.ops.xllm_ops, "qwen4_update_mtp_draft_step_lengths", None)
        if kv.device.type == "musa" and update_lengths is not None:
            update_lengths(kv, selected, lengths)
        else:
            lengths.fill_(1)
            offsets = torch.arange(1, steps, device=kv.device, dtype=kv.dtype)
            lengths[:, : selected.numel()].copy_(mtp_step_kv_lengths(kv, selected, offsets[:, None]))
        if not persistent_metadata.needs_graph_scheduler:
            return
        updaters = persistent_metadata.draft_step_scheduler_updaters
        if updaters:
            for held, destination, updater in zip(
                persistent_metadata.draft_step_lengths, schedulers, updaters, strict=True
            ):
                updater(held, destination, None, None)
            return
        for held, destination in zip(persistent_metadata.draft_step_lengths, schedulers, strict=True):
            fresh = self._build_graph_scheduler(held, persistent_metadata.cu_seqlens)
            if fresh is None or fresh.shape != destination.shape:
                raise ValueError("MTP draft step scheduler shape changed")
            destination.copy_(fresh)
