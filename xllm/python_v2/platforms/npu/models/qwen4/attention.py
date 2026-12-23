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

"""Qwen sparse attention using xLLM's paged K/V and index pools."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import nn

from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.platforms.npu.execution_metadatas.qwen4 import Qwen4Inputs
from xllm.python_v2.platforms.npu.models.qwen4.config import Qwen4Config
from xllm.python_v2.platforms.npu.models.qwen4.residual import GroupRMSNorm
from xllm.python_v2.platforms.npu.models.qwen4.weights import (
    ParallelLoadContext,
    ScopedWeightLoader,
    load_gqa_fused_attention,
)
from xllm.python_v2.platforms.npu.ops.attention.qsa import QSA_GROUP_SIZE, GbsaRequestLayout, ShortGbsa
from xllm.python_v2.platforms.npu.ops.cache import LayerCache
from xllm.python_v2.platforms.npu.ops.linear import ColumnParallelLinear, RowParallelLinear

if TYPE_CHECKING:
    from xllm.python_v2.platforms.npu.ops.attention.qsa import UnionPrefillMetadata
    from xllm.python_v2.platforms.npu.ops.triton.qsa.prefill_pages import PrefillPages


def _expand_selected_groups(
    ids: torch.Tensor, valid_groups: torch.Tensor | None, visible: torch.Tensor, ratio: int
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = torch.arange(ratio, device=ids.device)
    chosen = (ids.long()[..., None] * ratio + offsets).flatten(1)
    tail = (visible // ratio)[:, None] * ratio + offsets[:-1]
    # On NPU the indexer pads with negative IDs. All offsets of a
    # negative group stay negative, so the expanded indices give the mask.
    full_valid = chosen >= 0 if valid_groups is None else valid_groups.repeat_interleave(ratio, dim=1)
    valid = torch.cat((full_valid, tail < visible[:, None]), dim=1)
    ranks = torch.cat((chosen, tail), dim=1).masked_fill(~valid, 0)
    return ranks, valid


def rotary_phases(positions: torch.Tensor, inv_freq: torch.Tensor, sections: list[int]) -> torch.Tensor:
    freq = positions.float().unsqueeze(-1) * inv_freq
    if positions.ndim == 2:
        merged = freq[0].clone()
        for axis in (1, 2):
            bands = slice(axis, sections[axis] * 3, 3)
            merged[:, bands] = freq[axis, :, bands]
        freq = merged
    return torch.cat((freq.cos(), freq.sin()), -1)


class QsaRotaryInputs(NamedTuple):
    """Address xLLM's existing per-token rotary rows without replicating axes."""

    phases: torch.Tensor
    rows: torch.Tensor


class DraftQueryRows(NamedTuple):
    """Read-only LI and GBSA inputs for one query token per draft row."""

    cu_q: torch.Tensor
    query_lengths: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def build(cls, rows: int, heads: int, device: torch.device) -> DraftQueryRows:
        cu_q = torch.arange(rows + 1, dtype=torch.int64, device=device)
        weights = torch.ones((rows, heads), dtype=torch.bfloat16, device=device)
        return cls(cu_q, cu_q[1:].int(), weights)


class _SelectMeta:
    """lightning_indexer 选块的步内派生元数据（跨层复用，op3/6）。"""

    __slots__ = ("weights", "query_lengths", "key_lengths", "block_table")


def _select_meta_cached(
    table: torch.Tensor,
    visible: torch.Tensor,
    rows: int,
    subpages: int,
    ratio: int,
    index_heads: int,
    device: torch.device,
    draft_rows: DraftQueryRows | None = None,
) -> _SelectMeta:
    """Reuse indexer inputs only within the current V2 stage invocation."""
    cache = get_execution_context(Qwen4Inputs).layer_shared_cache
    key = ("qwen4_select_meta", rows, subpages, ratio, index_heads, device)
    cached = cache.get(key)
    if cached is not None:
        cached_table, cached_visible, meta = cached
        if cached_table is table and cached_visible is visible:
            return meta

    meta = _SelectMeta()
    if draft_rows is None:
        meta.query_lengths = torch.arange(1, rows + 1, dtype=torch.int32, device=device)
        meta.weights = torch.ones(rows, index_heads, dtype=torch.bfloat16, device=device)
    else:
        meta.query_lengths = draft_rows.query_lengths[:rows]
        meta.weights = draft_rows.weights[:rows]
    meta.key_lengths = (visible // ratio).int()
    meta.block_table = (table.int() * subpages + (ratio - 1)).expand(rows, -1).contiguous()
    cache[key] = (table, visible, meta)
    return meta


def _rotate(x: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
    cos, sin = phases.unsqueeze(-2).chunk(2, dim=-1)
    if x.device.type == "npu":
        from xllm.python_v2.platforms.npu.ops.vision import vision_rotary_mul

        width = phases.size(-1)
        rotated = vision_rotary_mul(x[..., :width], cos.repeat(1, 1, 2)[None], sin.repeat(1, 1, 2)[None])
        return torch.cat((rotated, x[..., width:]), -1)
    left, right = x[..., : phases.size(-1)].chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin, x[..., phases.size(-1) :]), -1)


class IndexedAttention(nn.Module):
    def __init__(self, cfg: Qwen4Config, text: dict) -> None:
        super().__init__()
        heads, kv_heads = cfg.head_split()
        self.num_heads, self.num_kv_heads = heads, kv_heads
        self.head_dim = cfg.head_dim
        self.scale = cfg.head_dim**-0.5
        self.index_heads = text["indexer_n_heads"]
        self.index_dim = text["indexer_head_dim"]
        self.ratio = text["indexer_compress_ratio"]
        self.budget = text["indexer_budget"]
        self.draft_rows: dict[int, DraftQueryRows] | None = None
        self._qsa_decode_qkv_transposed_weight: torch.Tensor | None = None
        self.qkv_proj = ColumnParallelLinear(cfg.hidden_size, (2 * heads + 2 * kv_heads) * cfg.head_dim, cfg.tp_size)
        self.o_proj = RowParallelLinear(heads * cfg.head_dim, cfg.hidden_size, cfg.tp_size)
        self.q_norm = GroupRMSNorm(cfg.head_dim, cfg.head_dim, cfg.rms_norm_eps)
        self.k_norm = GroupRMSNorm(cfg.head_dim, cfg.head_dim, cfg.rms_norm_eps)
        self.index_qk_proj = nn.Linear(cfg.hidden_size, (1 + self.index_heads) * self.index_dim, bias=False)
        self.q_layernorm = GroupRMSNorm(self.index_dim, self.index_dim, cfg.rms_norm_eps)
        self.k_layernorm = GroupRMSNorm(self.index_dim, self.index_dim, cfg.rms_norm_eps)
        # rotary_phases has already selected the mRoPE axis for each frequency.
        rope = text.get("rope_parameters", {})
        self._rope_sections = list(rope.get("mrope_section", [11, 11, 10]))
        self._fused_qsa_store = self.ratio == QSA_GROUP_SIZE and self.index_dim == 128
        self._kln_weight_offset: tuple[int, torch.Tensor] | None = None

    def _norm_weight_offset(self, norm: GroupRMSNorm, cache_attr: str) -> torch.Tensor:
        cached = getattr(self, cache_attr)
        weight = norm.weight
        if cached is None or cached[0] != weight._version:
            cached = (weight._version, (1.0 + weight.float()).contiguous())
            setattr(self, cache_attr, cached)
        return cached[1]

    def load_weights(self, weights: ScopedWeightLoader, context: ParallelLoadContext, kv_heads: int) -> None:
        previous_qsa_qkv_weight = self._qsa_decode_qkv_transposed_weight
        self._qsa_decode_qkv_transposed_weight = None
        load_gqa_fused_attention(self, weights, context, kv_heads)
        qkv_weight = self.qkv_proj.weight
        if (
            self.qkv_proj.bias is None
            and not self.qkv_proj.gather_output
            and qkv_weight.device.type in ("npu", "privateuseone")
            and qkv_weight.dtype == torch.bfloat16
            and qkv_weight.shape == (2560, 2048)
            and qkv_weight.is_contiguous()
        ):
            transposed_weight = qkv_weight.detach().transpose(0, 1)
            if (
                previous_qsa_qkv_weight is not None
                and previous_qsa_qkv_weight.device == qkv_weight.device
                and previous_qsa_qkv_weight.dtype == qkv_weight.dtype
            ):
                # Retain the weight address captured by active decode graphs.
                previous_qsa_qkv_weight.copy_(transposed_weight)
                self._qsa_decode_qkv_transposed_weight = previous_qsa_qkv_weight
            else:
                self._qsa_decode_qkv_transposed_weight = transposed_weight.contiguous()
        self.o_proj.process_weights_after_loading()
        for name in ("index_qk_proj", "q_layernorm", "k_layernorm"):
            weights.load_tensor(getattr(self, name).weight, f"indexer.{name}.weight")

    def prepare_short_decode(self, table: torch.Tensor, visible: torch.Tensor, width: int, limit: int) -> ShortGbsa:
        cu_q = torch.arange(0, visible.numel() + 1, width, device=visible.device, dtype=torch.int64)
        return ShortGbsa.prepare(
            table.int().contiguous(),
            cu_q,
            visible[width - 1 :: width].contiguous(),
            visible,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            width,
            limit,
            decode=True,
        )

    def prepare_prefill(
        self,
        lengths: list[tuple[int, int]],
        table: torch.Tensor | None,
        slots: torch.Tensor,
        page: int,
        phase_dim: int,
    ) -> UnionPrefillMetadata | ShortGbsa | None:
        """Build sparse metadata once before the first layer, never during graph replay."""
        short = all(end <= self.budget for _, end in lengths)
        if not short and not (
            self._fused_qsa_store
            and self.num_kv_heads == 1
            and self.head_dim == 256
            and self.budget == 2048
            and phase_dim == 64
            and all(count > 0 for count, _ in lengths)
            and any(count >= 512 for count, _ in lengths)
        ):
            return None
        from xllm.python_v2.platforms.npu.ops.attention.qsa import prepare_union_gbsa_prefill
        from xllm.python_v2.platforms.npu.ops.triton.qsa.prefill_pages import prepare_prefill_pages

        subpages = self.ratio + self.ratio * phase_dim // self.index_dim
        pages = prepare_prefill_pages(lengths, table, slots, page, self.ratio, subpages, self.index_heads)
        if pages is None:
            return None
        if short:
            counts, ends = zip(*lengths, strict=True)
            cu_q = torch.tensor((0, *counts), dtype=torch.int64, device=slots.device).cumsum(0)
            kv = torch.tensor(ends, dtype=torch.int32, device=slots.device)
            return ShortGbsa.prepare(
                pages.table,
                cu_q,
                kv,
                pages.visible,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                max(counts),
                max(ends),
                decode=False,
            )
        return prepare_union_gbsa_prefill(pages.table, lengths, page, self.budget // self.ratio, pages=pages)

    def _project_qkv(
        self, hidden: torch.Tensor, phases: torch.Tensor, rotary: QsaRotaryInputs | None, *, decode: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        width = self.num_heads * self.head_dim
        kv_width = self.num_kv_heads * self.head_dim
        prepared_qkv_weight = self._qsa_decode_qkv_transposed_weight
        if (
            decode
            and prepared_qkv_weight is not None
            and hidden.device == prepared_qkv_weight.device
            and hidden.device.type in ("npu", "privateuseone")
            and hidden.dtype == prepared_qkv_weight.dtype == torch.bfloat16
            and hidden.ndim == 2
            and 1 <= hidden.shape[0] <= 8
            and hidden.shape[1] == 2048
            and hidden.is_contiguous()
        ):
            qkv = torch.matmul(hidden, prepared_qkv_weight)
        else:
            qkv = self.qkv_proj(hidden)
        if rotary is not None and qkv.dtype == phases.dtype == torch.bfloat16 and qkv.stride(-1) == 1:
            from xllm.python_v2.platforms.npu.ops.triton.qsa.indexed_rmsnorm_mrope import (
                split_qkv_rmsnorm_mrope,
            )

            q2, k2, v2, g2 = split_qkv_rmsnorm_mrope(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                phases,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.q_norm.eps,
                self._rope_sections,
                True,
                phases.size(-1),
                has_gate=True,
                positions=rotary.rows,
                weight_offset=1.0,
            )
            q = q2.view(-1, self.num_heads, self.head_dim)
            gate = g2.view_as(q)
            k = k2.view(-1, self.num_kv_heads, self.head_dim)
            v = v2.view_as(k)
        else:
            qg, k, v = qkv.split((2 * width, kv_width, kv_width), -1)
            q, gate = qg.reshape(-1, self.num_heads, 2 * self.head_dim).chunk(2, -1)
            q = _rotate(self.q_norm(q), phases)
            k = _rotate(self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)), phases)
            v = v.view_as(k)
        return q, k, v, gate

    def forward(
        self,
        hidden: torch.Tensor,
        phases: torch.Tensor | QsaRotaryInputs,
        cache: LayerCache,
        slots: torch.Tensor,
        block_table: torch.Tensor,
        lengths: list[tuple[int, int]] | None,
        visible: torch.Tensor | None = None,
        qsa_plan: ShortGbsa | UnionPrefillMetadata | None = None,
        gbsa_request_layout: GbsaRequestLayout | None = None,
    ) -> torch.Tensor:
        rotary = phases if isinstance(phases, QsaRotaryInputs) else None
        if rotary is not None:
            phases = rotary.phases
        width = self.num_heads * self.head_dim
        q, k, v, gate = self._project_qkv(hidden, phases, rotary, decode=visible is not None)
        index_qk = self.index_qk_proj(hidden)
        index_q, raw_key = index_qk.split((self.index_heads * self.index_dim, self.index_dim), -1)
        if isinstance(qsa_plan, ShortGbsa):
            # Keep compressed keys live when the next chunk crosses the budget.
            # Every key is visible here, so no query projection postprocessing
            # or LightningIndexer selection is needed.
            self._store_qsa_cache(cache, slots, raw_key, phases, k, v)
            out = qsa_plan.forward(q, cache.key, cache.value, self.scale)
            return self.o_proj(out.reshape(-1, width) * gate.reshape(-1, width).sigmoid())
        index_q = index_q.view(-1, self.index_heads, self.index_dim)
        if (
            rotary is not None
            and index_q.dtype == phases.dtype == torch.bfloat16
            and self.q_layernorm.weight.dtype == torch.bfloat16
            and self.q_layernorm.weight.is_contiguous()
            and index_q.shape[1:] == (4, 128)
        ):
            from xllm.python_v2.platforms.npu.ops.triton.qsa.indexed_rmsnorm_mrope import (
                triton_qsa_rmsnorm_mrope,
            )

            # As in vLLM-Ascend, one token uses pre-gathered rows and longer
            # inputs use the indexed kernel. xLLM has already merged the axes.
            index_q = triton_qsa_rmsnorm_mrope(
                index_q,
                self.q_layernorm.weight,
                phases,
                self.q_layernorm.eps,
                [],
                phases.size(-1),
                positions=rotary.rows if index_q.size(0) >= 2 else None,
            )
        else:
            index_q = _rotate(self.q_layernorm(index_q), phases)
        if cache.index is None or cache.key is None or cache.value is None:
            raise ValueError("Qwen4 indexed attention requires key, value and index cache tensors")
        index = cache.index.view(-1, self.index_dim + phases.size(-1))
        if index.dtype != hidden.dtype:
            raise ValueError("Qwen4 requires a BF16 index cache")
        if q.device.type == "npu":
            out = self._npu_attention(
                q,
                k,
                v,
                index_q,
                raw_key,
                phases,
                cache,
                slots,
                block_table,
                lengths,
                visible,
                qsa_plan,
                gbsa_request_layout,
            )
            return self.o_proj(out.reshape(-1, width) * gate.reshape(-1, width).sigmoid())
        if lengths is None:
            # Graph padding maps to the reserved padding block. Group members
            # are physically contiguous within a KV page.
            if cache.key.size(1) % self.ratio:
                raise ValueError("Qwen4 graph page size must be a multiple of the compression ratio")
            slots = slots.clamp_min(0)
            raw = torch.cat((raw_key, phases), -1)
            index.index_copy_(0, slots, raw)
            offset = slots % self.ratio
            group_slots = (slots - offset)[:, None] + torch.arange(self.ratio, device=slots.device)
            group = index[group_slots]
            avg = group[..., : self.index_dim].float().mean(1).to(raw.dtype)
            pooled = _rotate(self.k_layernorm(avg)[:, None], group[:, 0, self.index_dim :]).squeeze(1)
            index[:, : self.index_dim].index_copy_(
                0, slots, torch.where((offset == self.ratio - 1)[:, None], pooled, raw_key)
            )
            if visible is not None:
                keys = cache.key.view(-1, self.num_kv_heads, self.head_dim)
                values = cache.value.view_as(keys)
                keys.index_copy_(0, slots, k)
                values.index_copy_(0, slots, v)
                out = self._sparse_decode(q, index_q, keys, values, index, block_table, cache.key.size(1), visible)
            else:
                out = super().forward(q.flatten(1), k.flatten(1), v.flatten(1))
            return self.o_proj(out.reshape(-1, width) * gate.reshape(-1, width).sigmoid())
        index.index_copy_(0, slots, torch.cat((raw_key, phases), -1))
        dense = all(kv <= self.budget for _, kv in lengths)
        keys = cache.key.view(-1, self.num_kv_heads, self.head_dim)
        values = cache.value.view_as(keys)
        if not dense:
            keys.index_copy_(0, slots, k)
            values.index_copy_(0, slots, v)
        start = 0
        outputs = []
        page_size = cache.key.size(1)
        for seq, (count, kv) in enumerate(lengths):
            end = start + count
            prefix = kv - count
            if prefix == 0:
                physical = slots[start:end]
            else:
                logical = torch.arange(kv, device=q.device)
                physical = block_table[seq].long()[logical // page_size] * page_size + logical % page_size
            self._store_completed_groups(index, physical, prefix)
            if not dense:
                outputs.append(self._attend(q[start:end], index_q[start:end], keys, values, index, physical, prefix))
            start = end
        if dense:
            # Every causal key is selected below the budget.
            out = super().forward(q.flatten(1), k.flatten(1), v.flatten(1))
        else:
            out = torch.cat(outputs)
        return self.o_proj(out.reshape(-1, width) * gate.reshape(-1, width).sigmoid())

    def _store_qsa_cache(
        self,
        cache: LayerCache,
        slots: torch.Tensor,
        raw_key: torch.Tensor,
        phases: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        prefill_kv = None
        if (
            self._fused_qsa_store
            and key.shape == value.shape == (slots.numel(), 1, 256)
            and key.stride(-1) == value.stride(-1) == 1
            and cache.key.shape == cache.value.shape
            and cache.key.shape[1:] == (128, 1, 256)
            and cache.key.is_contiguous()
            and cache.value.is_contiguous()
            and cache.index.numel() == cache.key.size(0) * 128 * (128 + 64)
            and key.dtype == value.dtype == cache.key.dtype == cache.value.dtype == torch.bfloat16
            and key.device
            == value.device
            == cache.key.device
            == cache.value.device
            == slots.device
            == cache.index.device
        ):
            prefill_kv = (key, value)
        compressed = self._store_npu_index(cache, slots, raw_key, phases, prefill_kv=prefill_kv)
        if prefill_kv is None:
            from xllm.python_v2.platforms.npu.ops.cache import reshape_paged_cache

            reshape_paged_cache(slots.clamp_min(0).int(), key.contiguous(), value.contiguous(), cache.key, cache.value)
        return compressed

    def _npu_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_q: torch.Tensor,
        raw_key: torch.Tensor,
        phases: torch.Tensor,
        cache: LayerCache,
        slots: torch.Tensor,
        table: torch.Tensor,
        lengths: list[tuple[int, int]] | None,
        visible: torch.Tensor | None,
        prefill: UnionPrefillMetadata | None = None,
        gbsa_request_layout: GbsaRequestLayout | None = None,
    ) -> torch.Tensor:
        page = cache.key.size(1)
        # Preserve -1 padding for both masked index stores and fused decode KV.
        source_slots = slots
        if visible is None:
            compressed, subpages = self._store_qsa_cache(cache, source_slots, raw_key, phases, k, v)
        else:
            compressed, subpages = self._store_npu_index(cache, source_slots, raw_key, phases)

        decode_kv = None
        if visible is not None:
            from xllm.python_v2.platforms.npu.ops.attention.qsa import can_pack_decode_kv

            if can_pack_decode_kv(source_slots, k, v, cache.key, cache.value, visible):
                decode_kv = (source_slots, k, v)
        if decode_kv is None and visible is not None:
            from xllm.python_v2.platforms.npu.ops.cache import reshape_paged_cache

            # Only native cache writes need padding mapped to the reserved block.
            native_slots = source_slots.clamp_min(0).int()
            reshape_paged_cache(native_slots, k.contiguous(), v.contiguous(), cache.key, cache.value)
        if visible is not None:
            return self._npu_paged_attention(
                q,
                index_q,
                cache,
                table,
                compressed,
                subpages,
                visible,
                decode=True,
                decode_kv=decode_kv,
                request_layout=gbsa_request_layout,
            )
        tile_size = 256
        # Union setup costs dominate short prefill spans.
        use_union8 = self.num_kv_heads == 1 and self.budget == 2048 and any(count >= 512 for count, _ in lengths)
        # Plain prefill can omit block_table. With no cached prefix every
        # physical page is still represented by the original slot mapping.
        if table is not None or use_union8:
            pages = prefill.pages if use_union8 and prefill is not None else None
            if pages is None:
                union = self._union_prefill_inputs(lengths, table, slots, page, source_slots, use_union8)
            else:
                union = (pages.table, pages.visible, prefill)
            if union is not None:
                full_table, row_visible, prepared = union
                if prepared is not None and prepared.indexer is not None:
                    ids = prepared.indexer.select(index_q, compressed)
                else:
                    ids = self._select_npu_groups(index_q, full_table, compressed, subpages, row_visible, pages)
                from xllm.python_v2.platforms.npu.ops.attention.qsa import qsa_gbsa_prefill, qsa_union_gbsa_prefill

                if use_union8:
                    result = qsa_union_gbsa_prefill(
                        q, cache.key, cache.value, full_table, ids, lengths, self.scale, prepared=prepared
                    )
                    if result is not None:
                        return result.flatten(1)
                    if pages is not None:
                        full_table = pages.table.index_select(0, pages.request_ids.long())

                return qsa_gbsa_prefill(
                    q, cache.key, cache.value, full_table, ids, row_visible, self.scale, self.ratio
                ).flatten(1)
        outputs = []
        start = 0
        for seq, (count, end) in enumerate(lengths):
            if end == count:
                seq_table = (slots[start : start + count : page].clamp_min(0) // page).unsqueeze(0)
            else:
                seq_table = table[seq : seq + 1, : (end + page - 1) // page]
            seq_table = seq_table.int().contiguous()
            for begin in range(0, count, tile_size):
                n = min(tile_size, count - begin)
                rows = slice(start + begin, start + begin + n)
                first = end - count + begin + 1
                visible = torch.arange(first, first + n, dtype=torch.int32, device=q.device)
                outputs.append(
                    self._npu_paged_attention(q[rows], index_q[rows], cache, seq_table, compressed, subpages, visible)
                )
            start += count
        return torch.cat(outputs)

    def _store_npu_index(
        self,
        cache: LayerCache,
        slots: torch.Tensor,
        raw_key: torch.Tensor,
        phases: torch.Tensor,
        *,
        prefill_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, int]:
        page = cache.key.size(1)
        phase_dim = phases.size(-1)
        group_page = page // self.ratio
        if page % self.ratio or (self.ratio * phase_dim) % self.index_dim:
            raise ValueError("QSA index page cannot be partitioned into compressed subpages")
        subpages = self.ratio + self.ratio * phase_dim // self.index_dim
        if (
            self._fused_qsa_store
            and cache.index.is_contiguous()
            and cache.index.dtype == torch.bfloat16
            and raw_key.dtype == torch.bfloat16
            and raw_key.ndim == 2
            and raw_key.shape[1] == self.index_dim
            and phase_dim == 64
            and (raw_key.is_contiguous() or (raw_key.stride(1) == 1 and raw_key.stride(0) >= self.index_dim))
            and phases.dtype == torch.bfloat16
            and phases.is_contiguous()
            and phases.ndim == 2
            and phases.shape[1] == phase_dim
            and page == 128
            and slots.ndim == 1
            and slots.dtype in (torch.int32, torch.int64)
            and slots.is_contiguous()
            and slots.numel() == raw_key.size(0) == phases.size(0)
        ):
            try:
                from xllm.python_v2.platforms.npu.ops.triton.qsa.store_compress import (
                    qsa_compress_index_fused,
                    qsa_store_index_fused,
                )
            except ImportError:
                pass
            else:
                main_kv = (*prefill_kv, cache.key, cache.value) if prefill_kv is not None else None
                qsa_store_index_fused(slots, raw_key, phases, cache.index, main_kv=main_kv)
                qsa_compress_index_fused(
                    slots,
                    cache.index,
                    self._norm_weight_offset(self.k_layernorm, "_kln_weight_offset"),
                    self.k_layernorm.eps,
                )
                return cache.index.view(-1, group_page, 1, self.index_dim), subpages
        # The eager index_copy_ fallback cannot accept the graph's -1 sentinel.
        slots = slots.clamp_min(0).long()
        if prefill_kv is not None:
            # The caller delegated both stores, but the index layout needs eager mode.
            from xllm.python_v2.platforms.npu.ops.cache import reshape_paged_cache

            key, value = prefill_kv
            reshape_paged_cache(slots.int(), key.contiguous(), value.contiguous(), cache.key, cache.value)
        bank = cache.index.view(-1, self.index_dim)
        phase_bank = cache.index.view(-1, phase_dim)
        page_id, offset = slots // page, slots % page
        member = offset % self.ratio
        group = page_id * subpages * group_page + offset // self.ratio
        key_slots = group + member * group_page
        # Within each physical KV page, consecutive groups' final keys form a
        # PA_BSND subpage. Copying a physical page also copies its raw history.
        phase_slots = (
            page_id * (page * (self.index_dim + phase_dim) // phase_dim) + page * self.index_dim // phase_dim + offset
        )
        bank.index_copy_(0, key_slots, raw_key)
        phase_bank.index_copy_(0, phase_slots, phases)
        members = torch.arange(self.ratio, device=slots.device)
        mean = bank[group[:, None] + members * group_page].float().mean(1).to(raw_key.dtype)
        pooled = _rotate(self.k_layernorm(mean)[:, None], phase_bank[phase_slots - member]).squeeze(1)
        bank.index_copy_(0, key_slots, torch.where((member == self.ratio - 1)[:, None], pooled, raw_key))
        return bank.view(-1, group_page, 1, self.index_dim), subpages

    def _select_npu_groups(
        self,
        index_q: torch.Tensor,
        table: torch.Tensor,
        compressed: torch.Tensor,
        subpages: int,
        visible: torch.Tensor,
        pages: PrefillPages | None = None,
        draft_rows: DraftQueryRows | None = None,
    ) -> torch.Tensor:
        import torch_npu

        rows = index_q.size(0)
        if pages is not None:
            weights, query_lengths = pages.weights, pages.query_lengths
            key_lengths, block_table = pages.key_lengths, pages.v1_table
        else:
            meta = _select_meta_cached(
                table, visible, rows, subpages, self.ratio, self.index_heads, index_q.device, draft_rows
            )
            weights, query_lengths = meta.weights, meta.query_lengths
            key_lengths, block_table = meta.key_lengths, meta.block_table
        return torch_npu.npu_lightning_indexer(
            index_q.contiguous(),
            compressed,
            weights,
            actual_seq_lengths_query=query_lengths,
            actual_seq_lengths_key=key_lengths,
            block_table=block_table,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=self.budget // self.ratio,
            sparse_mode=3,
        )[0].view(rows, -1)

    def _union_prefill_inputs(
        self,
        lengths: list[tuple[int, int]],
        table: torch.Tensor | None,
        slots: torch.Tensor,
        page: int,
        source_slots: torch.Tensor,
        use_union8: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, UnionPrefillMetadata | None] | None:
        """Share the expanded page table and row mapping within one forward."""
        if not lengths or (table is None and any(c and c != end for c, end in lengths)):
            return None
        cache = get_execution_context(Qwen4Inputs).layer_shared_cache
        sparse_count = self.budget // self.ratio if use_union8 else None
        key = ("qwen4_union_prefill", page, sparse_count)
        cached = cache.get(key)
        # Use the original slot mapping to identify this forward, including padding.
        if cached is not None:
            prev_lengths, prev_table, prev_slots, inputs = cached
            if prev_lengths is lengths and prev_table is table and prev_slots is source_slots:
                return inputs

        total = sum(count for count, _ in lengths)
        if total <= 0:
            return None
        max_pages = (max(end for _, end in lengths) + page - 1) // page
        if table is not None:
            max_pages = max(max_pages, table.size(1))
        device = slots.device
        seqs = len(lengths)
        counts = torch.tensor([c for c, _ in lengths], dtype=torch.int64, device=device)
        bases = torch.tensor([e - c for c, e in lengths], dtype=torch.int64, device=device)
        mat = torch.zeros(seqs, max_pages, dtype=torch.int32, device=device)
        start = 0
        for seq, (count, end) in enumerate(lengths):
            if not count:
                continue
            n_pages = (end + page - 1) // page
            if end == count:
                row = (slots[start : start + count : page].clamp_min(0) // page).int()
                mat[seq, : row.numel()] = row
            else:
                assert table is not None
                mat[seq, :n_pages] = table[seq, :n_pages].int()
            start += count
        seq_ids = torch.repeat_interleave(torch.arange(seqs, device=device), counts, output_size=total)
        cum_starts = torch.cumsum(counts, 0) - counts
        local = torch.arange(total, device=device) - cum_starts[seq_ids]
        row_visible = (bases[seq_ids] + local + 1).int()
        full_table = mat[seq_ids]
        prepared = None
        if sparse_count is not None:
            from xllm.python_v2.platforms.npu.ops.attention.qsa import prepare_union_gbsa_prefill

            prepared = prepare_union_gbsa_prefill(full_table, lengths, page, sparse_count, request_table=mat)
        inputs = (full_table, row_visible, prepared)
        cache[key] = (lengths, table, source_slots, inputs)
        return inputs

    def _draft_query_rows(self, rows: int, device: torch.device) -> DraftQueryRows | None:
        if self.draft_rows is None:
            return None
        # ACL replay keeps the original LI and GBSA tensor addresses. Growing
        # the draft batch must not release a smaller graph's captured inputs.
        capacity = 1 << (rows - 1).bit_length()
        if capacity not in self.draft_rows:
            self.draft_rows[capacity] = DraftQueryRows.build(capacity, self.index_heads, device)
        return self.draft_rows[capacity]

    def _npu_paged_attention(
        self,
        q: torch.Tensor,
        index_q: torch.Tensor,
        cache: LayerCache,
        table: torch.Tensor,
        compressed: torch.Tensor,
        subpages: int,
        visible: torch.Tensor,
        *,
        decode: bool = False,
        decode_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        request_layout: GbsaRequestLayout | None = None,
    ) -> torch.Tensor:
        from xllm.python_v2.platforms.npu.ops.attention.qsa import qsa_gbsa_prefill

        rows = q.size(0)
        draft_rows = (
            self._draft_query_rows(rows, q.device) if request_layout is None and table.size(0) == rows else None
        )
        if draft_rows is not None:
            request_layout = GbsaRequestLayout(1, draft_rows.cu_q[: rows + 1], visible, table.int().contiguous())
        if request_layout is not None and request_layout.indexer is not None:
            ids = request_layout.indexer.select(index_q, compressed)
        else:
            ids = self._select_npu_groups(index_q, table, compressed, subpages, visible, draft_rows=draft_rows)
        return qsa_gbsa_prefill(
            q,
            cache.key,
            cache.value,
            table,
            ids,
            visible.int(),
            self.scale,
            self.ratio,
            order_groups=decode,
            decode_metadata_source=visible if decode else None,
            decode_kv=decode_kv,
            request_layout=request_layout,
        ).flatten(1)

    def _sparse_decode(
        self,
        q: torch.Tensor,
        index_q: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        index: torch.Tensor,
        table: torch.Tensor,
        page_size: int,
        visible: torch.Tensor,
    ) -> torch.Tensor:
        # The decode graph expands the page table to one row per query token,
        # including speculative verify rows with different causal boundaries.
        capacity = table.size(1) * page_size
        groups = torch.arange(capacity // self.ratio, device=q.device)
        complete = visible[:, None] // self.ratio
        full = groups[None, :] < complete
        ends = ((groups + 1) * self.ratio - 1).expand(len(q), -1).masked_fill(~full, 0)
        pages = table.gather(1, ends // page_size).long()
        pooled = index[pages * page_size + ends % page_size, : self.index_dim].float()
        scores = (index_q.float() @ pooled.transpose(1, 2)).relu().sum(1)
        best, ids = scores.masked_fill(~full, -torch.inf).topk(min(groups.numel(), self.budget // self.ratio), dim=-1)
        ranks, valid = _expand_selected_groups(ids, best.isfinite(), visible, self.ratio)
        slots = table.gather(1, ranks // page_size).long() * page_size + ranks % page_size
        queries = q.reshape(len(q), self.num_kv_heads, -1, self.head_dim)
        logits = queries.float() @ keys[slots].permute(0, 2, 3, 1).float()
        probs = (logits * self.scale).masked_fill(~valid[:, None, None, :], -torch.inf).softmax(-1)
        return (probs.to(values.dtype) @ values[slots].transpose(1, 2)).flatten(1)

    def _store_completed_groups(self, index: torch.Tensor, physical: torch.Tensor, prefix: int) -> None:
        first = prefix // self.ratio * self.ratio
        end = len(physical) // self.ratio * self.ratio
        if first == end:
            return
        slots = physical[first:end].view(-1, self.ratio)
        raw = index[slots]
        mean = raw[..., : self.index_dim].float().mean(1).to(raw.dtype)
        pooled = _rotate(self.k_layernorm(mean)[:, None], raw[:, 0, self.index_dim :]).squeeze(1)
        # A group's final token owns its compressed key. Earlier rows remain raw
        # so a prefix fork inside an incomplete group can finish it independently.
        index[:, : self.index_dim].index_copy_(0, slots[:, -1], pooled)

    def _attend(
        self,
        q: torch.Tensor,
        index_q: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        index: torch.Tensor,
        physical: torch.Tensor,
        prefix: int,
    ) -> torch.Tensor:
        pooled = index[physical[self.ratio - 1 :: self.ratio], : self.index_dim].float()
        groups = torch.arange(len(pooled), device=q.device)
        budget = min(self.budget // self.ratio, len(pooled))
        outputs = []
        # Bound the temporary gathered K/V tensor even for a long prompt.
        for begin in range(0, len(q), 8):
            queries = q[begin : begin + 8]
            stop = begin + len(queries)
            visible = torch.arange(prefix + begin + 1, prefix + stop + 1, device=q.device)
            complete = visible // self.ratio
            scores = (index_q[begin:stop].float() @ pooled.T).relu().sum(1)
            scores.masked_fill_(groups[None, :] >= complete[:, None], -torch.inf)
            best, ids = scores.topk(budget, dim=-1)
            ranks, valid = _expand_selected_groups(ids, best.isfinite(), visible, self.ratio)
            selected = physical[ranks]
            query = queries.reshape(len(queries), self.num_kv_heads, -1, self.head_dim)
            logits = query.float() @ keys[selected].permute(0, 2, 3, 1).float()
            probs = (logits * self.scale).masked_fill(~valid[:, None, None, :], -torch.inf).softmax(-1)
            outputs.append((probs.to(values.dtype) @ values[selected].transpose(1, 2)).flatten(1))
        return torch.cat(outputs)
