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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.execution_metadatas.mtp_draft_metadata import (
    MtpDraftMetadata,
    mtp_draft_selection,
)
from xllm.python_v2.platforms.musa.ops.attention.fa3_kernels import (
    SINGLE_SPLIT_DECODE_MAX_LEN,
    fp8_decode_fa3_params,
    get_fa3_scheduler_metadata,
)
from xllm.python_v2.platforms.musa.ops.cache import normalize_layer_caches
from xllm.python_v2.utils.utils import derive_layer_types, merge_text_config


def _is_graph_scheduler_device(device: torch.device) -> bool:
    return device.type == "musa"


@dataclass(slots=True)
class PagedAttentionMetadata:
    caches: Mapping[int, tuple[torch.Tensor, torch.Tensor]]
    slot_mapping: torch.Tensor
    block_table: torch.Tensor | None
    kv_seq_lens: torch.Tensor
    cu_seqlens: torch.Tensor
    query_lengths: tuple[int, ...]
    kv_lengths: tuple[int, ...]
    max_query_len: int
    max_seq_len: int
    is_prefill: bool
    is_graph: bool = False
    schedulers: dict[tuple[object, ...], torch.Tensor] = field(default_factory=dict)
    graph_scheduler: torch.Tensor | None = None
    # Later MTP steps each keep the KV lengths and FA3 plan the captured kernel reads.
    draft_step_lengths: tuple[torch.Tensor, ...] = ()
    draft_step_schedulers: tuple[torch.Tensor, ...] = ()
    draft_step_slot_mappings: tuple[torch.Tensor, ...] = ()

    def reset_step(self) -> None:
        self.schedulers.clear()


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
        self._draft_rows_buf: dict[tuple[torch.device, int], torch.Tensor] = {}
        self._int32_one_buf: dict[torch.device, torch.Tensor] = {}
        self._int32_step_bufs: dict[tuple[torch.device, int], torch.Tensor] = {}
        self._draft_scratch_bufs: dict[
            tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self._last_update_state: dict[int, tuple[PagedAttentionMetadata, int, int]] = {}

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
        if tp <= 0 or heads <= 0 or dim <= 0 or (heads >= tp and heads % tp) or (heads < tp and tp % heads):
            raise ValueError("Invalid MUSA paged attention head geometry")
        maximum = int(config.get("max_model_len", config.get("max_position_embeddings", 262144)))
        if maximum <= 0:
            raise ValueError("max_model_len must be positive")
        return cls(
            ids,
            max(1, heads // tp),
            dim,
            maximum,
            query_width=int(config.get("query_width", 1)),
            num_heads=max(1, query_heads // tp) if query_heads > 0 else 0,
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
        if not widths or any(width <= 0 for width in widths):
            raise ValueError("Paged attention requires nonempty queries")
        lengths = metadata.kv_seq_lens_host_values
        if lengths is None:
            lengths = (
                widths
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
        block_table = metadata.block_table
        if block_table is not None and (block_table.ndim != 2 or block_table.shape[0] != len(widths)):
            raise ValueError("Paged attention block table must have one row per query")
        if block_table is not None:
            page_size = self._page_size if self._page_size > 0 else next(iter(self._caches.values()))[0].shape[1]
            if max(lengths) > block_table.shape[1] * page_size:
                raise ValueError("Paged attention block table does not cover the KV lengths")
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

    def _build_graph_scheduler(
        self,
        requests: int,
        kv_seq_lens: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seq_len: int | None = None,
    ) -> torch.Tensor | None:
        if (
            not _is_graph_scheduler_device(kv_seq_lens.device)
            or self._num_heads <= 0
            or self._page_size <= 0
            or self._kv_dtype is None
        ):
            return None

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
        graph_scheduler = self._build_graph_scheduler(requests, kv_seq_lens, cu_seqlens)
        draft_step_lengths, draft_step_schedulers = self._allocate_draft_step_schedulers(
            input_batch, graph_scheduler, requests, device, cu_seqlens
        )
        draft_step_slot_mappings: tuple[torch.Tensor, ...] = ()
        if (
            device.type == "musa"
            and len(draft_step_lengths) == 2
            and self._page_size > 0
            and hasattr(torch.ops.xllm_ops, "build_mtp_draft_step_metadata")
        ):
            later = draft_step_lengths[0].numel()
            draft_step_slot_mappings = tuple(
                torch.full((later,), -1, dtype=torch.int32, device=device) for _ in range(len(draft_step_lengths))
            )
        return self.metadata_type(
            self._caches,
            torch.full((rows,), -1, dtype=torch.int32, device=device),
            torch.zeros(requests, self._max_blocks, dtype=torch.int32, device=device),
            kv_seq_lens,
            cu_seqlens,
            (width,) * requests,
            (width,) * requests,
            width,
            self._max_model_len,
            False,
            True,
            graph_scheduler=graph_scheduler,
            draft_step_lengths=draft_step_lengths,
            draft_step_schedulers=draft_step_schedulers,
            draft_step_slot_mappings=draft_step_slot_mappings,
        )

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
        if block_table.shape[1] > self._max_blocks:
            raise ValueError("Paged attention block table exceeds graph capacity")
        widths = (input_batch.num_tokens,) if dummy else input_batch.num_scheduled_tokens
        if not dummy and (not widths or any(width != self._query_width for width in widths)):
            raise ValueError("Prefill cannot update a decode graph")
        requests = block_table.shape[0]
        if requests != len(widths):
            raise ValueError("Paged attention block table must have one row per query")
        capacity_reqs = persistent_metadata.kv_seq_lens.numel()
        state_key = id(persistent_metadata)
        prev_state = self._last_update_state.get(state_key)
        if prev_state is not None and prev_state[0] is persistent_metadata:
            prev_requests, prev_tokens = prev_state[1], prev_state[2]
        else:
            prev_requests, prev_tokens = -1, -1
        if requests < capacity_reqs and (prev_requests == -1 or requests < prev_requests):
            persistent_metadata.block_table[requests:].zero_()
            persistent_metadata.kv_seq_lens[requests:].fill_(self._query_width)
        if requests == capacity_reqs and block_table.shape[1] == persistent_metadata.block_table.shape[1]:
            persistent_metadata.block_table.copy_(block_table)
        else:
            persistent_metadata.block_table[:requests, : block_table.shape[1]].copy_(block_table)
        if input_batch.num_tokens < rows and (prev_tokens == -1 or input_batch.num_tokens < prev_tokens):
            persistent_metadata.slot_mapping[input_batch.num_tokens :].fill_(-1)
        self._last_update_state[state_key] = (persistent_metadata, requests, input_batch.num_tokens)
        if input_batch.num_tokens == rows:
            persistent_metadata.slot_mapping.copy_(metadata.slot_mapping)
        else:
            persistent_metadata.slot_mapping[: input_batch.num_tokens].copy_(metadata.slot_mapping)
        if dummy:
            persistent_metadata.kv_seq_lens[:requests].fill_(self._query_width)
        else:
            kv = metadata.kv_seq_lens
            if kv is None:
                lengths = metadata.kv_seq_lens_host_values
                if lengths is None:
                    lengths = tuple(
                        computed + scheduled
                        for computed, scheduled in zip(input_batch.num_computed_tokens, widths, strict=True)
                    )
                kv = torch.tensor(lengths, dtype=torch.int32, device=device)
            elif kv.device != device or kv.dtype not in (torch.int32, torch.int64):
                raise ValueError("Paged attention indices must use integer tensors on the input device")
            if kv.shape != (requests,):
                raise ValueError("Paged attention requires one KV length per query")
            if requests == capacity_reqs:
                persistent_metadata.kv_seq_lens.copy_(kv)
            else:
                persistent_metadata.kv_seq_lens[:requests].copy_(kv)
        if persistent_metadata.graph_scheduler is not None:
            fresh = self._build_graph_scheduler(
                capacity_reqs,
                persistent_metadata.kv_seq_lens,
                persistent_metadata.cu_seqlens,
                max_seq_len=current.max_seq_len,
            )
            if fresh is None or fresh.shape != persistent_metadata.graph_scheduler.shape:
                raise ValueError("FA3 graph scheduler shape changed during replay")
            persistent_metadata.graph_scheduler.copy_(fresh)
        if persistent_metadata.draft_step_schedulers:
            self._refresh_draft_step_schedulers(
                persistent_metadata,
                input_batch,
                kv_host=metadata.kv_seq_lens_host_values,
            )

    def _allocate_draft_step_schedulers(
        self,
        input_batch: InputBatch,
        graph_scheduler: torch.Tensor | None,
        requests: int,
        device: torch.device,
        cu_seqlens: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        # Only the captured MTP draft graph carries repair/current pairs. Its later
        # steps run inside that same graph, so each step needs a fixed B-row plan.
        sampling = input_batch.sampling
        if (
            graph_scheduler is None
            or self._query_width != 1
            or not isinstance(sampling, MtpDraftMetadata)
            or sampling.selected_rows is None
            or sampling.num_steps <= 1
        ):
            return (), ()
        if requests % 2:
            raise ValueError("MTP draft graph requires complete repair/current pairs")
        later = requests // 2
        if sampling.selected_rows.numel() > later:
            raise ValueError("MTP selected-row count exceeds graph capacity")
        step_lengths: list[torch.Tensor] = []
        schedulers: list[torch.Tensor] = []
        for _ in range(sampling.num_steps - 1):
            lengths = torch.full((later,), self._query_width, dtype=torch.int32, device=device)
            scheduler = self._build_graph_scheduler(later, lengths, cu_seqlens)
            if scheduler is None or (schedulers and scheduler.shape != schedulers[0].shape):
                raise ValueError("MTP draft step scheduler must keep one captured shape")
            step_lengths.append(lengths)
            schedulers.append(scheduler)
        return tuple(step_lengths), tuple(schedulers)

    def _refresh_draft_step_schedulers(
        self,
        persistent_metadata: PagedAttentionMetadata,
        input_batch: InputBatch,
        *,
        kv_host: Sequence[int] | None = None,
    ) -> None:
        selection = mtp_draft_selection(input_batch)
        if selection is None:
            raise ValueError("MTP graph replay requires draft row selection")
        selected, steps = selection
        schedulers = persistent_metadata.draft_step_schedulers
        lengths = persistent_metadata.draft_step_lengths
        if steps != len(schedulers) + 1 or len(lengths) != len(schedulers):
            raise ValueError("MTP draft step count must match graph capture")
        capacity = persistent_metadata.kv_seq_lens.numel() // 2
        if persistent_metadata.kv_seq_lens.numel() != capacity * 2 or selected.numel() > capacity:
            raise ValueError("MTP selected-row count exceeds graph capacity")
        device = persistent_metadata.kv_seq_lens.device
        slot_mappings = persistent_metadata.draft_step_slot_mappings
        use_fused_metadata = (
            device.type == "musa"
            and len(lengths) == 2
            and len(slot_mappings) == 2
            and persistent_metadata.block_table is not None
            and persistent_metadata.block_table.is_contiguous()
            and persistent_metadata.block_table.dtype == torch.int32
            and self._page_size > 0
            and persistent_metadata.kv_seq_lens.dtype == torch.int32
            and lengths[0].dtype == torch.int32
            and lengths[1].dtype == torch.int32
            and slot_mappings[0].dtype == torch.int32
            and slot_mappings[1].dtype == torch.int32
            and selected.dtype in (torch.int32, torch.int64)
            and hasattr(torch.ops.xllm_ops, "build_mtp_draft_step_metadata")
        )
        if use_fused_metadata:
            assert persistent_metadata.block_table is not None
            selected_contig = selected if selected.is_contiguous() else selected.contiguous()
            torch.ops.xllm_ops.build_mtp_draft_step_metadata(
                persistent_metadata.kv_seq_lens,
                persistent_metadata.block_table,
                selected_contig,
                self._page_size,
                lengths[0],
                lengths[1],
                slot_mappings[0],
                slot_mappings[1],
            )
        if use_fused_metadata or (
            device.type == "musa"
            and len(lengths) == 2
            and persistent_metadata.kv_seq_lens.dtype == torch.int32
            and lengths[0].dtype == torch.int32
            and lengths[1].dtype == torch.int32
            and selected.dtype in (torch.int32, torch.int64)
            and hasattr(torch.ops.xllm_ops, "build_mtp_draft_step_lengths")
        ):
            if not use_fused_metadata:
                selected_contig = selected if selected.is_contiguous() else selected.contiguous()
                torch.ops.xllm_ops.build_mtp_draft_step_lengths(
                    persistent_metadata.kv_seq_lens,
                    selected_contig,
                    lengths[0],
                    lengths[1],
                )
            fresh0 = self._build_graph_scheduler(capacity, lengths[0], persistent_metadata.cu_seqlens)
            if fresh0 is None or fresh0.shape != schedulers[0].shape:
                raise ValueError("MTP draft step scheduler shape changed")
            schedulers[0].copy_(fresh0)
            if kv_host is not None and len(kv_host) > 0 and min(kv_host) >= 512:
                fresh1 = fresh0
            else:
                fresh1 = self._build_graph_scheduler(capacity, lengths[1], persistent_metadata.cu_seqlens)
            if fresh1 is None or fresh1.shape != schedulers[1].shape:
                raise ValueError("MTP draft step scheduler shape changed")
            schedulers[1].copy_(fresh1)
            return
        buf_key = (device, capacity)
        full = self._draft_rows_buf.get(buf_key)
        if full is None:
            full = torch.full((capacity,), -1, dtype=torch.long, device=device)
            self._draft_rows_buf[buf_key] = full
        if selected.numel() < capacity:
            full[selected.numel() :].fill_(-1)
        full[: selected.numel()].copy_(selected)
        kv_dtype = persistent_metadata.kv_seq_lens.dtype
        use_scratch = kv_dtype == torch.int32 and all(held.dtype == torch.int32 for held in lengths)
        if use_scratch:
            scratch = self._draft_scratch_bufs.get(buf_key)
            if scratch is None:
                scratch = (
                    torch.empty((capacity,), dtype=torch.bool, device=device),
                    torch.empty((capacity,), dtype=torch.long, device=device),
                    torch.empty((capacity,), dtype=torch.int32, device=device),
                    torch.empty((capacity,), dtype=torch.int32, device=device),
                )
                self._draft_scratch_bufs[buf_key] = scratch
            valid_buf, clamped_buf, base_buf, tmp_buf = scratch
            torch.ge(full, 0, out=valid_buf)
            torch.clamp_min(full, 0, out=clamped_buf)
            torch.index_select(persistent_metadata.kv_seq_lens, 0, clamped_buf, out=base_buf)
            base = base_buf
        else:
            valid_buf = full >= 0
            tmp_buf = None
            base = persistent_metadata.kv_seq_lens.index_select(0, full.clamp_min(0))
        one = self._int32_one_buf.get(device)
        if one is None:
            one = torch.tensor(1, dtype=torch.int32, device=device)
            self._int32_one_buf[device] = one
        for index, (held, destination) in enumerate(zip(lengths, schedulers, strict=True)):
            step = index + 1
            step_buf = self._int32_step_bufs.get((device, step))
            if step_buf is None:
                step_buf = torch.tensor(step, dtype=base.dtype, device=device)
                self._int32_step_bufs[(device, step)] = step_buf
            elif step_buf.dtype != base.dtype:
                step_buf = torch.tensor(step, dtype=base.dtype, device=device)
            if base.dtype == held.dtype and one.dtype == held.dtype:
                if tmp_buf is not None:
                    torch.add(base, step_buf, out=tmp_buf)
                    torch.where(valid_buf, tmp_buf, one, out=held)
                else:
                    torch.where(valid_buf, torch.add(base, step_buf), one, out=held)
            else:
                fresh_lengths = torch.where(valid_buf, torch.add(base, step_buf), one)
                held.copy_(fresh_lengths.to(dtype=held.dtype))
            fresh = self._build_graph_scheduler(capacity, held, persistent_metadata.cu_seqlens)
            if fresh is None or fresh.shape != destination.shape:
                raise ValueError("MTP draft step scheduler shape changed")
            destination.copy_(fresh)
