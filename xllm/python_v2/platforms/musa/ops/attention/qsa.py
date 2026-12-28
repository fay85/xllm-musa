from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.musa.execution_metadatas.qsa_metadata import (
    QSA_PREFILL_MAX_ROWS,
    PagedQsaRows,
    QsaMetadata,
    QsaPrefillPlan,
)
from xllm.python_v2.platforms.musa.ops.attention import fa3_kernels, qwen4_fa3
from xllm.python_v2.platforms.musa.ops.attention.fa3 import AttentionParameters, PagedFA3Kernel
from xllm.python_v2.platforms.musa.ops.cache import reshape_paged_cache
from xllm.python_v2.platforms.musa.ops.distributed.pcp_exchange import PcpExchange
from xllm.python_v2.platforms.musa.ops.linear import ColumnParallelLinear
from xllm.python_v2.platforms.musa.ops.normalization import GemmaRMSNorm


def _supports_final_qsa_keys(cfg) -> bool:
    return (
        (cfg.indexer_head_dim, cfg.indexer_compress_ratio) == (128, 4)
        and int(cfg.head_dim * cfg.partial_rotary_factor) == 64
        and hasattr(torch.ops.xllm_ops, "qwen4_store_qsa_keys")
    )


def supports_sparse_qsa_decode(cfg, device: torch.device, dtype: torch.dtype) -> bool:
    heads, kv_heads = cfg.head_split()
    return (
        device.type == "musa"
        and dtype == torch.bfloat16
        and heads <= 16 * kv_heads
        and cfg.indexer_n_heads == 4
        and cfg.head_dim == 256
        and cfg.indexer_budget == 2048
        and _supports_final_qsa_keys(cfg)
        and hasattr(torch.ops.xllm_ops, "qwen4_qsa_select_slots")
        and hasattr(torch.ops.xllm_ops, "qwen4_qsa_index_q_norm_rope")
        and hasattr(torch.ops.xllm_ops, "qwen4_qsa_sparse_attention")
    )


_QSA_PREFILL_MAX_SCORES = 4 * 1024 * 1024


def _paged_qsa_prefill(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    batch: PagedQsaRows,
    metadata: PagedAttentionMetadata,
    scale: float,
) -> torch.Tensor:
    # Prefill slices a single request. Mixed verify packs several requests
    # with the same query width, which is what FA3 expects for max_seqlen_q.
    width = query.size(0) if metadata.is_prefill else metadata.max_query_len
    if not metadata.is_prefill:
        output = qwen4_fa3.paged_decode(query, key_cache, value_cache, batch, metadata, scale)
        if output is not None:
            return output
    cold_prefill = metadata.is_prefill and batch.kv_length == width
    num_splits = 1 if cold_prefill else 0
    geometry = ("qsa", batch.rows.start, width, batch.kv_length, query.shape[1:], key_cache.shape[1:], key_cache.dtype)
    if geometry not in metadata.schedulers:
        metadata.schedulers[geometry] = fa3_kernels.prepare_paged_prefill_scheduler(
            query,
            batch.lengths,
            batch.boundaries,
            width,
            batch.kv_length,
            key_cache.size(2),
            key_cache.size(1),
            True,
            num_splits=num_splits,
            kv_dtype=key_cache.dtype,
        )
    return fa3_kernels.paged_prefill_attention(
        query,
        key_cache,
        value_cache,
        batch.lengths,
        batch.table,
        batch.boundaries,
        width,
        scale,
        True,
        metadata.schedulers[geometry],
        num_splits=num_splits,
    )


class Qwen4PagedFA3Kernel(PagedFA3Kernel):
    """Reuse per-request FA3 layouts for cached queries across attention layers."""

    def __init__(self, indexer_budget: int | None = None) -> None:
        self.indexer_budget = indexer_budget

    def _execute(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        layer: AttentionParameters,
        metadata: PagedAttentionMetadata,
        window: tuple[int, int] = (-1, -1),
        *,
        kv_cache_written: bool = False,
    ) -> torch.Tensor:
        if (
            self.indexer_budget is not None
            and kv_cache_written
            and layer.causal
            and window == (-1, -1)
            and metadata.block_table is not None
            and not metadata.is_prefill
            and q.device.type == "musa"
        ):
            batch = PagedQsaRows(
                slice(0, len(q)),
                metadata.block_table,
                metadata.cu_seqlens,
                metadata.kv_seq_lens,
                max(metadata.max_seq_len, self.indexer_budget),
            )
            output = qwen4_fa3.paged_decode(
                q.view(-1, layer.num_heads, layer.head_dim),
                *metadata.caches[layer.layer_id],
                batch,
                metadata,
                layer.scale,
            )
            if output is not None:
                if metadata.graph_scheduler_usage is not None:
                    metadata.graph_scheduler_usage.packed = True
                return output.flatten(1)
        if (
            metadata.is_prefill
            and not metadata.is_graph
            and kv_cache_written
            and layer.causal
            and window == (-1, -1)
            and q.device.type == "musa"
            and q.dtype == torch.bfloat16
            and metadata.block_table is not None
            and get_execution_context(PcpExchange) is None
        ):
            plan = get_execution_context(QsaPrefillPlan)
            key_cache, value_cache = metadata.caches[layer.layer_id]
            if (
                plan is not None
                and plan.budget is None
                and plan.paged
                and plan.paged[-1].rows.stop == q.size(0)
                and key_cache.dtype == value_cache.dtype == q.dtype
            ):
                query = q.view(-1, layer.num_heads, layer.head_dim)
                outputs = [
                    _paged_qsa_prefill(query[batch.rows], key_cache, value_cache, batch, metadata, layer.scale)
                    for batch in plan.paged
                ]
                return torch.cat(outputs).flatten(1)
        return super()._execute(q, k, v, layer, metadata, window, kv_cache_written=kv_cache_written)


def hybrid_qsa_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    index_query: torch.Tensor,
    index_cache: torch.Tensor,
    metadata: PagedAttentionMetadata,
    layer_id: int,
    plan: QsaPrefillPlan,
    scale: float,
) -> torch.Tensor:
    key_cache, value_cache = metadata.caches[layer_id]
    output = torch.empty_like(query, memory_format=torch.contiguous_format)
    for packed in plan.packed:
        rows = packed.rows
        fa3_kernels.packed_prefill_attention(
            query[rows], key[rows], value[rows], packed.boundaries, packed.max_query_len, scale, True, out=output[rows]
        )
    for paged in plan.paged:
        output[paged.rows] = _paged_qsa_prefill(query[paged.rows], key_cache, value_cache, paged, metadata, scale)

    keys, values = key_cache.flatten(0, 1), value_cache.flatten(0, 1)
    use_aot = query.size(1) == 16 and keys.size(1) == 2 and hasattr(torch.ops.xllm_ops, "qwen4_qsa_prefill")
    if not use_aot:
        from mate.qsa_interface import qsa_sparse_attention

    for sparse in plan.sparse:
        for begin in range(0, len(sparse.lengths), QSA_PREFILL_MAX_ROWS):
            end = min(len(sparse.lengths), begin + QSA_PREFILL_MAX_ROWS)
            local = slice(begin, end)
            rows = slice(sparse.rows.start + begin, sparse.rows.start + end)
            slots = torch.ops.xllm_ops.qwen4_qsa_select_slots.strided(
                index_query[rows].contiguous(),
                index_cache,
                sparse.table[local],
                sparse.lengths[local],
                sparse.complete[local],
            )
            if use_aot:
                torch.ops.xllm_ops.qwen4_qsa_prefill(query[rows].contiguous(), keys, values, slots, output[rows])
            else:
                qsa_sparse_attention(
                    query[rows].contiguous(), keys, values, selected_kv_indices=slots, scale=scale, out=output[rows]
                )
    return output


@dataclass(frozen=True, slots=True)
class QsaProjection:
    projected: torch.Tensor
    index_cache: torch.Tensor
    pooled: bool
    final: bool


class QsaIndexer(nn.Module):
    def __init__(self, cfg, layer_id, dtype, device, index_rotary):
        super().__init__()
        self.cfg, self.layer_id = cfg, layer_id
        self.num_heads, self.num_kv_heads = cfg.head_split()
        self.scale = cfg.head_dim**-0.5
        self.index_rotary = index_rotary
        dim = cfg.indexer_head_dim
        self.index_qk_proj = ColumnParallelLinear(
            cfg.hidden_size, (cfg.indexer_n_heads + 1) * dim, 1, dtype=dtype, device=device
        )
        self.q_layernorm = GemmaRMSNorm(dim, cfg.rms_norm_eps, dtype, device)
        self.k_layernorm = GemmaRMSNorm(dim, cfg.rms_norm_eps, dtype, device)

    def select(self, query, keys, positions):
        ratio = self.cfg.indexer_compress_ratio
        complete = (positions + 1) // ratio
        offsets = torch.arange(ratio, device=query.device, dtype=torch.int32)
        if len(keys):
            if query.device.type == "musa":
                from mate.qsa_interface import qsa_mqa_prefill

                scores = qsa_mqa_prefill(
                    query.contiguous(), keys.contiguous(), torch.zeros_like(complete), complete.int()
                )
            else:
                scores = (query.float() @ keys.float().T).relu().sum(1)
                scores.masked_fill_(torch.arange(len(keys))[None, :] >= complete[:, None], -torch.inf)
            chosen = scores.topk(min(len(keys), self.cfg.indexer_budget // ratio)).indices.int()
            groups = (
                (chosen[:, :, None] * ratio + offsets)
                .masked_fill((chosen >= complete[:, None])[:, :, None], -1)
                .flatten(1)
            )
        else:
            groups = positions.new_empty((len(query), 0))
        tail = complete[:, None] * ratio + offsets[:-1]
        return torch.cat((groups, tail.masked_fill(tail > positions[:, None], -1)), 1).int()

    def _sparse_decode(
        self,
        query: torch.Tensor,
        index_query: torch.Tensor,
        index_cache: torch.Tensor,
        meta: PagedAttentionMetadata,
        complete: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        index_query = index_query.contiguous()
        keys, values = meta.caches[self.layer_id]
        width = meta.max_query_len
        if (
            1 <= width <= 4
            and len(query) % width == 0
            and query.shape[1:] == (8 * keys.size(2), 256)
            and query.dtype == keys.dtype == values.dtype == gate.dtype == torch.bfloat16
            and self.cfg.indexer_budget == 2048
            and self.cfg.indexer_compress_ratio == 4
        ):
            from ..tilelang.qsa_decode import qsa_sparse_decode_grouped

            layout = torch.ops.xllm_ops.qwen4_qsa_select_decode(
                index_query, index_cache, meta.block_table, meta.kv_seq_lens, complete, width
            )
            return qsa_sparse_decode_grouped(query, keys.flatten(0, 1), values.flatten(0, 1), layout, gate, width)
        physical = torch.ops.xllm_ops.qwen4_qsa_select_slots(
            index_query, index_cache, meta.block_table, meta.kv_seq_lens, complete
        )
        return torch.ops.xllm_ops.qwen4_qsa_sparse_attention(
            query,
            keys.flatten(0, 1),
            values.flatten(0, 1),
            physical,
            self.scale,
            gate,
        )

    def _mixed_verify(
        self,
        query: torch.Tensor,
        index_query: torch.Tensor,
        index_cache: torch.Tensor,
        meta: PagedAttentionMetadata,
        qsa: QsaMetadata,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        request = qsa.dense_request
        dense, sparse = qsa.mixed_slices(meta.max_query_len, request)
        batch = PagedQsaRows(
            dense,
            meta.block_table[request : request + 1],
            meta.cu_seqlens[:2],
            meta.kv_seq_lens[request : request + 1],
            self.cfg.indexer_budget,
        )
        full = _paged_qsa_prefill(query[dense], *meta.caches[self.layer_id], batch, meta, self.scale)
        full = (full * gate[dense].sigmoid()).flatten(1)
        partial = self._sparse_decode(
            query[sparse],
            index_query[sparse],
            index_cache,
            replace(meta, kv_seq_lens=qsa.row_lengths[sparse], block_table=qsa.row_table[sparse]),
            qsa.complete[sparse],
            gate[sparse],
        )
        return torch.cat((full, partial) if request == 0 else (partial, full))

    def _sparse_prefill(
        self, query: torch.Tensor, index_query: torch.Tensor, index_cache: torch.Tensor, meta: PagedAttentionMetadata
    ) -> torch.Tensor:
        from mate.qsa_interface import qsa_mqa_prefill, qsa_sparse_attention

        from xllm.python_v2.platforms.musa.ops.tilelang.qwen4 import map_qsa_slots

        ratio, page = self.cfg.indexer_compress_ratio, index_cache.size(1)
        group_budget = self.cfg.indexer_budget // ratio
        host_lengths = meta.resolve_kv_lengths()
        group_counts = tuple(length // ratio for length in host_lengths)
        group_limit = _QSA_PREFILL_MAX_SCORES // 128
        keys, values = (tensor.flatten(0, 1) for tensor in meta.caches[self.layer_id])
        index = index_cache.flatten(0, 1).squeeze(1)
        query, index_query = query.contiguous(), index_query.contiguous()
        result = torch.empty_like(query)
        token_start = 0
        first = 0
        while first < len(group_counts):
            last = first + 1
            groups = group_counts[first]
            while last < len(group_counts) and groups + group_counts[last] <= group_limit:
                groups += group_counts[last]
                last += 1

            key_rows, row_starts, row_lengths, request_rows = [], [], [], []
            key_start = 0
            table = meta.block_table[first:last]
            for request in range(first, last):
                width, length = meta.query_lengths[request], host_lengths[request]
                count = group_counts[request]
                logical = torch.arange(count, dtype=torch.int32, device=query.device) * ratio + ratio - 1
                slots = table[request - first, (logical // page).long()] * page + logical % page
                key_rows.append(index.index_select(0, slots.long()))
                row_lengths.append(torch.arange(length - width + 1, length + 1, dtype=torch.int32, device=query.device))
                row_starts.append(logical.new_full((width,), key_start))
                request_rows.append(logical.new_full((width,), request - first))
                key_start += count

            compressed = key_rows[0] if len(key_rows) == 1 else torch.cat(key_rows)
            lengths, starts, requests = (torch.cat(parts) for parts in (row_lengths, row_starts, request_rows))
            complete = lengths // ratio
            ends = starts + complete
            tile = min(QSA_PREFILL_MAX_ROWS, max(1, _QSA_PREFILL_MAX_SCORES // max(groups, 1)))
            for begin in range(0, lengths.numel(), tile):
                end = min(begin + tile, lengths.numel())
                local = slice(begin, end)
                tokens = slice(token_start + begin, token_start + end)
                if groups:
                    scores = qsa_mqa_prefill(index_query[tokens], compressed, starts[local], ends[local])
                    chosen = scores.topk(min(groups, group_budget)).indices - starts[local, None]
                else:
                    chosen = torch.full((end - begin, 1), -1, dtype=torch.long, device=query.device)
                physical = map_qsa_slots(
                    chosen, table, lengths[local], complete[local], page, ratio, request_ids=requests[local]
                )
                qsa_sparse_attention(query[tokens], keys, values, selected_kv_indices=physical, out=result[tokens])
            token_start += lengths.numel()
            first = last
        return result

    def update_cache(
        self,
        hidden: torch.Tensor,
        meta: PagedAttentionMetadata,
        qsa: QsaMetadata,
        positions: torch.Tensor | None = None,
    ) -> QsaProjection | None:
        index_cache = qsa.index[self.layer_id]
        cfg = self.cfg
        dim = cfg.indexer_head_dim
        widths = meta.small_cached_widths(len(hidden)) if meta.is_prefill else None
        if widths is None:
            projected = self.index_qk_proj(hidden)
        else:
            projected = torch.cat([self.index_qk_proj(part) for part in hidden.split(widths)])
        raw = projected[:, -dim:]
        ratio = cfg.indexer_compress_ratio
        use_pooled_index = raw.device.type == "musa" and index_cache.size(1) % ratio == 0
        use_final_index = use_pooled_index and _supports_final_qsa_keys(cfg)
        if raw.device.type == "musa":
            from xllm.python_v2.platforms.musa.ops.tilelang.qwen4 import store_paged_index_cache

            independent = not qsa.may_share_request and meta.max_query_len == 1
            finalize_only = qsa.may_share_request or (positions is None and not independent)
            if not use_final_index or finalize_only:
                store_paged_index_cache(
                    meta.slot_mapping,
                    raw,
                    index_cache,
                    ratio if use_pooled_index and not use_final_index else 1,
                    single_token=independent,
                )
            if use_final_index:
                mrope = positions is not None and positions.ndim == 2
                torch.ops.xllm_ops.qwen4_store_qsa_keys(
                    index_cache,
                    raw,
                    meta.slot_mapping,
                    meta.kv_seq_lens,
                    meta.cu_seqlens,
                    self.k_layernorm.weight,
                    self.index_rotary.cos_sin_cache,
                    self.k_layernorm.eps,
                    finalize_only,
                    positions,
                    self.index_rotary._mrope_axes if mrope else None,
                    qsa.group_positions if mrope else None,
                )
        else:
            active = meta.slot_mapping >= 0
            index_cache.view(-1, dim).index_copy_(0, meta.slot_mapping[active].long(), raw[active])
        if not qsa.requires_sparse(meta.max_seq_len, cfg.indexer_budget):
            return None
        return QsaProjection(projected, index_cache, use_pooled_index, use_final_index)

    def forward(
        self,
        positions: torch.Tensor,
        meta: PagedAttentionMetadata,
        projection: QsaProjection,
        qsa: QsaMetadata,
        qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        kv_cache_written: bool = False,
    ) -> torch.Tensor:
        cfg = self.cfg
        dim, ratio = cfg.indexer_head_dim, cfg.indexer_compress_ratio
        projected, index_cache = projection.projected, projection.index_cache
        query, key, value, gate = qkv
        keys, values = meta.caches[self.layer_id]
        if not kv_cache_written:
            reshape_paged_cache(meta.slot_mapping, key, value, keys, values)
        if (
            qsa.complete is None
            and not meta.is_prefill
            and positions.ndim == 1
            and meta.block_table is not None
            and projection.final
            and all(width == meta.max_query_len for width in meta.query_lengths)
            and supports_sparse_qsa_decode(cfg, projected.device, projected.dtype)
        ):
            qsa.prepare_decode(meta)
        if qsa.complete is not None:
            index_query = torch.ops.xllm_ops.qwen4_qsa_index_q_norm_rope(
                projected[:, :-dim].view(-1, cfg.indexer_n_heads, dim),
                self.q_layernorm.weight,
                self.index_rotary.cos_sin_cache,
                positions.contiguous(),
                self.q_layernorm.eps,
                0,
                0,
                0,
                False,
            )
            if qsa.dense_request is not None:
                return self._mixed_verify(query, index_query, index_cache, meta, qsa, gate)
            sparse_meta = meta
            if qsa.row_lengths is not None:
                sparse_meta = replace(meta, kv_seq_lens=qsa.row_lengths, block_table=qsa.row_table)
            partial = self._sparse_decode(query, index_query, index_cache, sparse_meta, qsa.complete, gate)
            if qsa.dense_mask is None:
                return partial
            batch = PagedQsaRows(
                slice(0, len(query)),
                meta.block_table,
                meta.cu_seqlens,
                qsa.dense_lengths,
                cfg.indexer_budget + meta.max_query_len - 1,
            )
            full = _paged_qsa_prefill(query, keys, values, batch, meta, self.scale)
            return torch.where(qsa.dense_mask[:, None], (full * gate.sigmoid()).flatten(1), partial)
        index_query = self.index_rotary(
            positions, self.q_layernorm(projected[:, :-dim].contiguous().view(-1, cfg.indexer_n_heads, dim))
        )
        if meta.is_prefill and projection.final and meta.block_table is not None:
            if (
                supports_sparse_qsa_decode(cfg, query.device, query.dtype)
                and keys.dtype == values.dtype == query.dtype
                and keys.is_contiguous()
                and values.is_contiguous()
            ):
                plan = get_execution_context(QsaPrefillPlan)
                if plan is None or plan.budget != cfg.indexer_budget:
                    plan = qsa.prepare_prefill(meta, cfg.indexer_budget)
                output = hybrid_qsa_prefill(
                    query,
                    key,
                    value,
                    index_query,
                    index_cache,
                    meta,
                    self.layer_id,
                    plan,
                    self.scale,
                )
            else:
                output = self._sparse_prefill(query, index_query, index_cache, meta)
            return output * gate.sigmoid()
        outputs = []
        start = 0
        lengths = meta.resolve_kv_lengths()
        for request, (width, length) in enumerate(zip(meta.query_lengths, lengths, strict=True)):
            logical = torch.arange(length, device=query.device, dtype=torch.int32)
            count = length // ratio
            if meta.block_table is None:
                slots = meta.slot_mapping[start : start + width]
                compressed = projected[start : start + count * ratio, -dim:].reshape(count, ratio, dim).mean(1)
            else:
                page = keys.size(1)
                slots = meta.block_table[request, logical.long() // page] * page + logical % page
                group_slots = slots[ratio - 1 : count * ratio : ratio] if projection.pooled else slots[: count * ratio]
                group_keys = index_cache.view(-1, dim).index_select(0, group_slots.long())
                compressed = group_keys if projection.pooled else group_keys.reshape(count, ratio, dim).mean(1)
            if count and (meta.block_table is None or not projection.final):
                compressed = self.index_rotary(
                    logical[:count] * ratio, self.k_layernorm(compressed).unsqueeze(1)
                ).squeeze(1)
            for offset in range(0, width, 128):
                stop = min(width, offset + 128)
                rows = slice(start + offset, start + stop)
                local = logical[length - width + offset : length - width + stop]
                selected = self.select(index_query[rows], compressed, local)
                physical = slots[selected.long().clamp_min(0)].masked_fill(selected < 0, -1)
                if query.device.type == "musa" and meta.block_table is not None:
                    from mate.qsa_interface import qsa_sparse_attention

                    output = qsa_sparse_attention(
                        query[rows].contiguous(),
                        keys.flatten(0, 1),
                        values.flatten(0, 1),
                        selected_kv_indices=physical.int(),
                    )
                else:
                    if meta.block_table is None:
                        chosen = selected.long().clamp_min(0) + start
                        active_keys, active_values = key[chosen], value[chosen]
                    else:
                        chosen = physical.long().clamp_min(0)
                        active_keys, active_values = keys.flatten(0, 1)[chosen], values.flatten(0, 1)[chosen]
                    repeat = self.num_heads // self.num_kv_heads
                    output = F.scaled_dot_product_attention(
                        query[rows].unsqueeze(2),
                        active_keys.transpose(1, 2).repeat_interleave(repeat, 1),
                        active_values.transpose(1, 2).repeat_interleave(repeat, 1),
                        attn_mask=(selected >= 0)[:, None, None, :],
                    ).squeeze(2)
                outputs.append(output)
            start += width
        return torch.cat(outputs) * gate.sigmoid()
