from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.musa.execution_metadatas.qsa_metadata import QsaMetadata
from xllm.python_v2.platforms.musa.ops.attention import fa3_kernels
from xllm.python_v2.platforms.musa.ops.cache import reshape_paged_cache
from xllm.python_v2.platforms.musa.ops.linear import ColumnParallelLinear
from xllm.python_v2.platforms.musa.ops.normalization import GemmaRMSNorm


def _supports_final_qsa_keys(cfg) -> bool:
    return (
        (cfg.indexer_head_dim, cfg.indexer_compress_ratio) == (128, 4)
        and int(cfg.head_dim * cfg.partial_rotary_factor) == 64
        and hasattr(torch.ops.xllm_ops, "qwen4_store_qsa_keys")
    )


def supports_sparse_qsa_decode(cfg, device: torch.device, dtype: torch.dtype) -> bool:
    return (
        device.type == "musa"
        and dtype == torch.bfloat16
        and cfg.n_heads // cfg.n_kv_heads <= 16
        and cfg.tp_size == 1
        and cfg.indexer_n_heads == 4
        and cfg.head_dim == 256
        and cfg.indexer_budget == 2048
        and _supports_final_qsa_keys(cfg)
        and hasattr(torch.ops.xllm_ops, "qwen4_qsa_candidates")
        and hasattr(torch.ops.xllm_ops, "qwen4_qsa_map_slots")
        and hasattr(torch.ops.xllm_ops, "qwen4_qsa_index_q_norm_rope")
        and hasattr(torch.ops.xllm_ops, "qwen4_qsa_sparse_attention")
    )


_QSA_PREFILL_MAX_ROWS = 512
_QSA_PREFILL_MAX_SCORES = 4 * 1024 * 1024


def select_qsa_slots(
    index_query: torch.Tensor,
    index_cache: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    complete: torch.Tensor,
    budget: int,
    ratio: int,
) -> torch.Tensor:
    scores, candidates = torch.ops.xllm_ops.qwen4_qsa_candidates(index_query.contiguous(), index_cache, table, complete)
    chosen = candidates.gather(1, scores.topk(budget // ratio).indices)
    return torch.ops.xllm_ops.qwen4_qsa_map_slots(chosen, table, lengths, complete, None, index_cache.size(1), ratio)


def hybrid_qsa_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    index_query: torch.Tensor,
    index_cache: torch.Tensor,
    metadata: PagedAttentionMetadata,
    layer_id: int,
    budget: int,
    ratio: int,
    scale: float,
) -> torch.Tensor:
    table = metadata.block_table
    assert table is not None
    key_cache, value_cache = metadata.caches[layer_id]
    keys, values = key_cache.flatten(0, 1), value_cache.flatten(0, 1)
    output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    start = 0
    host_lengths = metadata.resolve_kv_lengths()
    for request, (width, length) in enumerate(zip(metadata.query_lengths, host_lengths, strict=True)):
        prefix = length - width
        dense = min(width, max(0, budget - prefix))
        if dense:
            rows = slice(start, start + dense)
            boundaries = torch.tensor([0, dense], device=query.device, dtype=torch.int32)
            if prefix == 0:
                output[rows] = fa3_kernels.packed_prefill_attention(
                    query[rows], key[rows], value[rows], boundaries, dense, scale, True
                )
            else:
                lengths = torch.tensor([prefix + dense], device=query.device, dtype=torch.int32)
                scheduler = fa3_kernels.prepare_paged_prefill_scheduler(
                    query[rows], lengths, boundaries, dense, prefix + dense, keys.size(1), key_cache.size(1), True
                )
                output[rows] = fa3_kernels.paged_prefill_attention(
                    query[rows],
                    key_cache,
                    value_cache,
                    lengths,
                    table[request : request + 1],
                    boundaries,
                    dense,
                    scale,
                    True,
                    scheduler,
                )
        for begin in range(dense, width, _QSA_PREFILL_MAX_ROWS):
            end = min(width, begin + _QSA_PREFILL_MAX_ROWS)
            rows = slice(start + begin, start + end)
            lengths = torch.arange(prefix + begin + 1, prefix + end + 1, device=query.device, dtype=torch.int32)
            slots = select_qsa_slots(
                index_query[rows],
                index_cache,
                table[request].expand(end - begin, -1).contiguous(),
                lengths,
                lengths // ratio,
                budget,
                ratio,
            )
            torch.ops.xllm_ops.qwen4_qsa_prefill(query[rows].contiguous(), keys, values, slots, output[rows])
        start += width
    return output


@dataclass(frozen=True, slots=True)
class QsaProjection:
    projected: torch.Tensor
    index_cache: torch.Tensor
    pooled: bool
    final: bool
    single_token: bool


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
        physical = select_qsa_slots(
            index_query,
            index_cache,
            meta.block_table,
            meta.kv_seq_lens,
            complete,
            self.cfg.indexer_budget,
            self.cfg.indexer_compress_ratio,
        )
        keys, values = meta.caches[self.layer_id]
        return torch.ops.xllm_ops.qwen4_qsa_sparse_attention(
            query,
            keys.flatten(0, 1),
            values.flatten(0, 1),
            physical,
            self.scale,
            gate,
        )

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
            tile = min(_QSA_PREFILL_MAX_ROWS, max(1, _QSA_PREFILL_MAX_SCORES // max(groups, 1)))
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
        self, hidden: torch.Tensor, meta: PagedAttentionMetadata, qsa: QsaMetadata
    ) -> QsaProjection | None:
        index_cache = qsa.index[self.layer_id]
        cfg = self.cfg
        dim = cfg.indexer_head_dim
        projected = self.index_qk_proj(hidden)
        raw = projected[:, -dim:]
        ratio = cfg.indexer_compress_ratio
        use_pooled_index = raw.device.type == "musa" and index_cache.size(1) % ratio == 0
        use_final_index = use_pooled_index and _supports_final_qsa_keys(cfg)
        single_token = all(width == 1 for width in meta.query_lengths)
        if raw.device.type == "musa":
            from xllm.python_v2.platforms.musa.ops.tilelang.qwen4 import store_paged_index_cache

            independent = single_token and not qsa.may_share_request
            if not use_final_index or not independent:
                store_paged_index_cache(
                    meta.slot_mapping,
                    raw,
                    index_cache,
                    ratio if use_pooled_index and not use_final_index else 1,
                    single_token=independent,
                )
            if use_final_index:
                torch.ops.xllm_ops.qwen4_store_qsa_keys(
                    index_cache,
                    raw,
                    meta.slot_mapping,
                    meta.kv_seq_lens,
                    meta.cu_seqlens,
                    self.k_layernorm.weight,
                    self.index_rotary.cos_sin_cache,
                    self.k_layernorm.eps,
                    not independent,
                )
        else:
            active = meta.slot_mapping >= 0
            index_cache.view(-1, dim).index_copy_(0, meta.slot_mapping[active].long(), raw[active])
        if not qsa.requires_sparse(meta.max_seq_len, cfg.indexer_budget):
            return None
        return QsaProjection(projected, index_cache, use_pooled_index, use_final_index, single_token)

    def forward(
        self,
        positions: torch.Tensor,
        meta: PagedAttentionMetadata,
        projection: QsaProjection,
        complete: torch.Tensor | None,
        qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        cfg = self.cfg
        dim, ratio = cfg.indexer_head_dim, cfg.indexer_compress_ratio
        projected, index_cache = projection.projected, projection.index_cache
        query, key, value, gate = qkv
        keys, values = meta.caches[self.layer_id]
        reshape_paged_cache(meta.slot_mapping, key, value, keys, values)
        if (
            complete is None
            and not meta.is_prefill
            and projection.single_token
            and positions.ndim == 1
            and meta.block_table is not None
            and projection.final
            and supports_sparse_qsa_decode(cfg, projected.device, projected.dtype)
        ):
            complete = torch.div(meta.kv_seq_lens, ratio, rounding_mode="floor")
        if complete is not None:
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
            return self._sparse_decode(query, index_query, index_cache, meta, complete, gate)
        index_query = self.index_rotary(
            positions, self.q_layernorm(projected[:, :-dim].contiguous().view(-1, cfg.indexer_n_heads, dim))
        )
        if meta.is_prefill and projection.final and meta.block_table is not None:
            if (
                supports_sparse_qsa_decode(cfg, query.device, query.dtype)
                and query.shape[1:] == (16, 256)
                and keys.shape[2:] == (2, 256)
                and keys.dtype == values.dtype == query.dtype
                and keys.is_contiguous()
                and values.is_contiguous()
                and hasattr(torch.ops.xllm_ops, "qwen4_qsa_prefill")
            ):
                output = hybrid_qsa_prefill(
                    query,
                    key,
                    value,
                    index_query,
                    index_cache,
                    meta,
                    self.layer_id,
                    cfg.indexer_budget,
                    ratio,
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
