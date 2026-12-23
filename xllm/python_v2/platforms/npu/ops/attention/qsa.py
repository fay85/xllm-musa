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
#
# SPDX-License-Identifier: Apache-2.0

"""CANN operators for Qwen4's paged sparse attention."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib.util import find_spec
from typing import TYPE_CHECKING

import torch

from xllm.python_v2.platforms.npu.ops.qwen4 import qwen4_transformer_ops

if TYPE_CHECKING:
    from xllm.python_v2.platforms.npu.ops.triton.qsa.prefill_pages import PrefillPages

QSA_GROUP_SIZE = 4


@cache
def has_qsa_gbsa() -> bool:
    ops = qwen4_transformer_ops()
    return hasattr(ops, "generic_block_sparse_attention") and hasattr(ops, "generic_block_sparse_attention_metadata")


@cache
def has_qsa_lightning_indexer() -> bool:
    # Stock CANN 9.1 exposes an older indexer without the matching GBSA operators.
    if not has_qsa_gbsa():
        return False
    ops = qwen4_transformer_ops()
    return hasattr(ops, "lightning_indexer") and hasattr(ops, "lightning_indexer_metadata")


@dataclass(frozen=True)
class QsaLightningIndexer:
    weights: torch.Tensor
    cu_q: torch.Tensor
    complete: torch.Tensor
    residual: torch.Tensor
    schedule: torch.Tensor
    block_table: torch.Tensor

    @classmethod
    def prepare(cls, rows: int, cu_q: torch.Tensor, kv: torch.Tensor, table: torch.Tensor) -> QsaLightningIndexer:
        cu_q = cu_q.int()
        complete = kv // QSA_GROUP_SIZE
        residual = kv % QSA_GROUP_SIZE
        weights = torch.ones((rows, 4), dtype=torch.float32, device=kv.device)
        schedule = cls._build_schedule(cu_q, complete, residual)
        plan = cls(weights, cu_q, complete, residual, schedule, torch.empty_like(table))
        plan._update_block_table(table)
        return plan

    def _update_block_table(self, table: torch.Tensor) -> None:
        # Each physical page has four key and two phase subpages. Address
        # pooled keys in subpage 3 directly so LI2 reads the contiguous bank.
        torch.mul(table, 6, out=self.block_table)
        self.block_table.add_(QSA_GROUP_SIZE - 1)

    @staticmethod
    def _build_schedule(cu_q: torch.Tensor, complete: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return qwen4_transformer_ops().lightning_indexer_metadata(
            4,
            1,
            128,
            512,
            batch_size=complete.numel(),
            cu_seqlens_q=cu_q,
            seqused_k=complete,
            cmp_residual_k=residual,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=QSA_GROUP_SIZE,
        )

    def refresh(self, kv: torch.Tensor, table: torch.Tensor) -> None:
        self._update_block_table(table)
        torch.div(kv, QSA_GROUP_SIZE, rounding_mode="floor", out=self.complete)
        torch.remainder(kv, QSA_GROUP_SIZE, out=self.residual)
        self.schedule.copy_(self._build_schedule(self.cu_q, self.complete, self.residual))

    def select(self, query: torch.Tensor, compressed: torch.Tensor) -> torch.Tensor:
        groups, _ = qwen4_transformer_ops().lightning_indexer(
            query.contiguous(),
            compressed,
            self.weights,
            512,
            cu_seqlens_q=self.cu_q,
            seqused_k=self.complete,
            cmp_residual_k=self.residual,
            block_table=self.block_table,
            metadata=self.schedule,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=QSA_GROUP_SIZE,
            return_value=0,
        )
        return groups.view(query.size(0), 512)


def validate_qsa_group_size(group_size: int) -> None:
    if group_size != QSA_GROUP_SIZE:
        raise ValueError(f"QSA paged attention requires groups of {QSA_GROUP_SIZE} tokens, got {group_size}")


def _gbsa_args(cu_q: torch.Tensor, kv_lengths: torch.Tensor) -> dict:
    return dict(
        cu_seqlens_q=cu_q,
        seqused_kv=kv_lengths.int().contiguous(),
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        mask_mode=1,
        softmax_precision=0,
        residual_block_mode=1,
    )


@dataclass(frozen=True)
class ShortGbsa:
    """Layer-independent, all-visible QSA groups for a short eager batch."""

    table: torch.Tensor
    indices: torch.Tensor
    counts: torch.Tensor
    mask: torch.Tensor | None
    metadata: torch.Tensor
    block_shape: list[int]
    args: dict

    @classmethod
    def prepare(
        cls,
        table: torch.Tensor,
        cu_q: torch.Tensor,
        kv: torch.Tensor,
        visible: torch.Tensor,
        heads: int,
        kv_heads: int,
        head_dim: int,
        max_q: int,
        max_kv: int,
        *,
        decode: bool,
    ) -> ShortGbsa:
        args = _gbsa_args(cu_q, kv)
        groups = (max_kv + QSA_GROUP_SIZE - 1) // QSA_GROUP_SIZE
        ids = torch.arange(groups, device=kv.device, dtype=torch.int32)
        mask = None
        if decode:
            # Union8 has one bit per query. For a causal suffix, only the
            # earliest queries can be masked. Use live lengths even when the
            # worker is still staging a conservative Host template.
            columns = torch.arange(groups * QSA_GROUP_SIZE, device=kv.device, dtype=torch.int32)
            excluded = (columns + max_q - kv[:, None]).clamp_(0, max_q)
            # Union8 only needs 2**0 through 2**8. Tensor shifts fall back to CPU on CANN 9.1.
            bits = (1 << max_q) - torch.pow(2, excluded)
            mask = bits.expand(kv_heads, -1, -1).contiguous()
            counts = (kv + QSA_GROUP_SIZE - 1) // QSA_GROUP_SIZE
            args.update(mask_mode=3, residual_block_mode=0)
        else:
            # Plain GBSA handles the incomplete final group as a residual.
            counts = visible // QSA_GROUP_SIZE
        indices = ids.expand(kv_heads, counts.numel(), -1).contiguous()
        counts = counts.expand(kv_heads, -1).contiguous()
        block_shape = [8 if decode else 1, QSA_GROUP_SIZE]
        metadata = qwen4_transformer_ops().generic_block_sparse_attention_metadata(
            indices,
            counts,
            heads,
            kv_heads,
            head_dim,
            block_shape,
            max_seqlen_q=max_q,
            max_seqlen_kv=max_kv,
            **args,
        )
        return cls(table, indices, counts, mask, metadata, block_shape, args)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
        output, _ = qwen4_transformer_ops().generic_block_sparse_attention(
            query.contiguous(),
            key,
            value,
            self.indices,
            self.counts,
            self.block_shape,
            metadata=self.metadata,
            block_table=self.table,
            attn_mask=self.mask,
            softmax_scale=scale,
            **self.args,
        )
        return output


@dataclass(frozen=True)
class GbsaRequestLayout:
    width: int
    cu_q: torch.Tensor
    kv_lengths: torch.Tensor
    block_table: torch.Tensor | None = None
    indexer: QsaLightningIndexer | None = None

    @classmethod
    def from_visible(cls, visible: torch.Tensor, width: int) -> GbsaRequestLayout:
        cu_q = torch.arange(0, visible.numel() + 1, width, device=visible.device, dtype=torch.int64)
        kv_lengths = visible[width - 1 :: width].int().clamp_min(width).contiguous()
        return cls(width, cu_q, kv_lengths)


class DecodeGbsaMetadata:
    """One fixed-address GBSA schedule per Qwen4 graph and attention geometry."""

    def __init__(
        self, visible: torch.Tensor, heads: int, max_kv: int, request_layout: GbsaRequestLayout | None = None
    ) -> None:
        rows = visible.numel()
        self.request_layout = request_layout
        self.cu_q = (
            request_layout.cu_q
            if request_layout is not None
            else torch.arange(rows + 1, device=visible.device, dtype=torch.int64)
        )
        self.heads = heads
        self.max_kv = max_kv
        # As in vLLM-Ascend, the scheduler needs the sparse shape and counts,
        # not the selected block IDs. Only the attention op consumes real IDs.
        self.indices = torch.zeros((1, rows, 512), device=visible.device, dtype=torch.int32)
        self.metadata = self._generate(visible)

    def _generate(self, visible: torch.Tensor) -> torch.Tensor:
        layout = self.request_layout
        common = _gbsa_args(self.cu_q, layout.kv_lengths if layout is not None else visible)
        # The indexer selects at most 512 complete groups of four. GBSA handles
        # the residual tokens separately, including rows padded to length one.
        counts = torch.div(visible.int(), QSA_GROUP_SIZE, rounding_mode="floor").clamp_(0, 512)
        return qwen4_transformer_ops().generic_block_sparse_attention_metadata(
            self.indices,
            counts.unsqueeze(0),
            self.heads,
            1,
            256,
            [1, QSA_GROUP_SIZE],
            max_seqlen_q=layout.width if layout is not None else 1,
            max_seqlen_kv=self.max_kv,
            **common,
        )

    def refresh(self, visible: torch.Tensor) -> None:
        self.metadata.copy_(self._generate(visible))


def can_pack_decode_kv(
    slots: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    visible: torch.Tensor,
) -> bool:
    """Check the fixed decode layout before deferring the main-cache write."""
    rows = visible.numel()
    if (
        not rows
        or slots.shape != (rows,)
        or slots.dtype not in (torch.int32, torch.int64)
        or not slots.is_contiguous()
        or visible.shape != (rows,)
        or key.shape != value.shape
        or key.shape != (rows, 1, 256)
        or key.stride(-1) != 1
        or value.stride(-1) != 1
        or key_cache.shape != value_cache.shape
        or key_cache.shape[1:] != (128, 1, 256)
        or any(t.dtype != torch.bfloat16 for t in (key, value, key_cache, value_cache))
        or any(t.device != visible.device for t in (key, value, key_cache, value_cache, slots))
    ):
        return False
    try:
        from xllm.python_v2.platforms.npu.ops.triton.qsa.compact_groups import has_decode_group_sort
    except ImportError:
        return False
    return has_decode_group_sort()


def qsa_gbsa_prefill(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    page_table: torch.Tensor,
    groups: torch.Tensor,
    visible: torch.Tensor,
    scale: float,
    group_size: int,
    *,
    order_groups: bool = False,
    decode_metadata_source: torch.Tensor | None = None,
    decode_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    request_layout: GbsaRequestLayout | None = None,
) -> torch.Tensor:
    validate_qsa_group_size(group_size)
    rows, heads, head_dim = query.shape
    kv_heads = key_cache.size(2)
    # Selection and the implicit residual group still follow each query row's
    # causal boundary when attention shares a page table across a request.
    compact = None
    count = None
    if decode_kv is not None:
        from xllm.python_v2.platforms.npu.ops.triton.qsa.compact_groups import qsa_pack_decode_store_kv

        compact, count = qsa_pack_decode_store_kv(groups, visible, *decode_kv, key_cache, value_cache)
    elif groups.dtype == visible.dtype == torch.int32 and groups.is_contiguous() and visible.is_contiguous():
        try:
            from xllm.python_v2.platforms.npu.ops.triton.qsa.compact_groups import qsa_compact_groups
        except ImportError:
            pass
        else:
            compact, count = qsa_compact_groups(groups, visible, order_groups=order_groups)
    if compact is None:
        valid = (groups >= 0) & (groups < (visible // group_size)[:, None])
        ranks = valid.cumsum(dim=-1, dtype=torch.int32)
        count = ranks[:, -1].contiguous()
        columns = torch.arange(groups.size(1), dtype=torch.int32, device=query.device)
        # Valid and invalid entries occupy disjoint ranges, with one writer per slot.
        destinations = torch.where(valid, ranks - 1, count[:, None] + columns - ranks)
        compact = torch.empty_like(groups).scatter_(1, destinations.long(), torch.where(valid, groups, -1))
    indices = compact.int().unsqueeze(0).expand(kv_heads, -1, -1).contiguous()
    counts = count.unsqueeze(0).expand(kv_heads, -1).contiguous()
    shared_cache = None
    shared_key = None
    shared_meta = None
    if (
        decode_metadata_source is not None
        and query.dtype == key_cache.dtype == value_cache.dtype == torch.bfloat16
        and kv_heads == 1
        and head_dim == 256
        and key_cache.size(1) == 128
        and groups.shape == (rows, 512)
        and groups.dtype == torch.int32
        and visible.shape == decode_metadata_source.shape == (rows,)
        and query.device == visible.device == decode_metadata_source.device
        and (page_table.size(0) == rows or request_layout is not None)
    ):
        from xllm.python_v2.model_executor.forward_context import get_execution_context, get_graph_capture_context
        from xllm.python_v2.platforms.npu.execution_metadatas.qwen4 import Qwen4Inputs
        from xllm.python_v2.platforms.npu.execution_metadatas.qwen4_batch import Qwen4Batch

        context = get_execution_context(Qwen4Inputs)
        if context is not None:
            shared_cache = context.layer_shared_cache
            shared_key = (
                "qwen4_decode_gbsa_metadata",
                id(decode_metadata_source),
                query.device,
                rows,
                heads,
                kv_heads,
                head_dim,
                page_table.size(1),
                key_cache.size(1),
                decode_metadata_source.dtype,
                decode_metadata_source.stride(),
                request_layout.width if request_layout is not None else 1,
            )
            shared_meta = shared_cache.get(shared_key)
            if shared_meta is None:
                batch = get_execution_context(Qwen4Batch)
                if (
                    isinstance(batch, Qwen4Batch)
                    and batch.visible is decode_metadata_source
                    and batch.decode_gbsa is not None
                ):
                    schedule = batch.decode_gbsa.get(shared_key)
                    # Register during eager warmup, never while capturing. A
                    # missing schedule falls back to the original in-graph op.
                    if schedule is None and get_graph_capture_context() is None:
                        schedule = DecodeGbsaMetadata(
                            batch.visible, heads, page_table.size(1) * key_cache.size(1), batch.gbsa_request_layout
                        )
                        batch.decode_gbsa[shared_key] = schedule
                    if schedule is not None:
                        shared_meta = (decode_metadata_source, schedule.cu_q, schedule.metadata)
                        shared_cache[shared_key] = shared_meta
    if request_layout is not None:
        cu_q = request_layout.cu_q
        kv_lengths = request_layout.kv_lengths
        gbsa_table = request_layout.block_table
        if gbsa_table is None:
            raise ValueError("Packed GBSA requires a request-scoped block table")
        max_query_len = request_layout.width
    else:
        cu_q = (
            shared_meta[1]
            if shared_meta is not None
            else torch.arange(rows + 1, device=query.device, dtype=torch.int64)
        )
        kv_lengths = visible
        gbsa_table = page_table.int().expand(rows, -1).contiguous()
        max_query_len = 1
    common = _gbsa_args(cu_q, kv_lengths)
    block_shape = [1, group_size]
    if shared_meta is None:
        metadata = qwen4_transformer_ops().generic_block_sparse_attention_metadata(
            indices,
            counts,
            heads,
            kv_heads,
            head_dim,
            block_shape,
            max_seqlen_q=max_query_len,
            max_seqlen_kv=page_table.size(1) * key_cache.size(1),
            **common,
        )
        if shared_cache is not None:
            # Retain the exact source tensor to keep its id valid for this forward.
            shared_cache[shared_key] = (decode_metadata_source, cu_q, metadata)
    else:
        metadata = shared_meta[2]
    output, _ = qwen4_transformer_ops().generic_block_sparse_attention(
        query.contiguous(),
        key_cache,
        value_cache,
        indices,
        counts,
        block_shape,
        metadata=metadata,
        block_table=gbsa_table,
        softmax_scale=scale,
        **common,
    )
    return output


@dataclass(frozen=True)
class UnionPrefillMetadata:
    cu_q_cpu: torch.Tensor
    kv_cpu: torch.Tensor
    cu_q: torch.Tensor
    kv: torch.Tensor
    table: torch.Tensor
    scan: torch.Tensor
    max_q: int
    max_kv: int
    sparse_count: int
    pages: PrefillPages | None = None
    indexer: QsaLightningIndexer | None = None


@cache
def _native_union_op() -> Callable | None:
    """Resolve the optional CANN Union8 operator once per worker."""
    if find_spec("cann_ops_transformer_qwen4") is not None:
        from cann_ops_transformer_qwen4.ops.attention.union_sparse_gen import union_sparse_gen

        return union_sparse_gen
    if find_spec("cann_ops_nn") is None:
        return None
    import cann_ops_nn

    return getattr(cann_ops_nn, "union_sparse_gen", None)


def prepare_union_gbsa_prefill(
    page_table: torch.Tensor,
    lengths: list[tuple[int, int]],
    page_size: int,
    sparse_count: int,
    request_table: torch.Tensor | None = None,
    *,
    pages: PrefillPages | None = None,
) -> UnionPrefillMetadata | None:
    """Build the layer-independent inputs before launching LightningIndexer."""
    starts = [0]
    kv_lengths = []
    max_q = 0
    max_kv = page_table.size(1) * page_size
    for count, end in lengths:
        if count < 0 or (count and not count <= end <= max_kv):
            return None
        if count:
            starts.append(starts[-1] + count)
            kv_lengths.append(end)
            max_q = max(max_q, count)
    if pages is not None:
        # The V1 indexer alone needs one row per query. GBSA reads one per request.
        if page_table is not pages.table or page_table.size(0) != len(kv_lengths):
            return None
        rows = pages.visible.numel()
        request_table = pages.table
    else:
        rows = page_table.size(0)
    if not kv_lengths or starts[-1] != rows:
        return None

    cu_q_cpu = torch.tensor(starts, dtype=torch.int64, device="cpu")
    kv_cpu = torch.tensor(kv_lengths, dtype=torch.int32, device="cpu")
    cu_q = cu_q_cpu.to(page_table.device, non_blocking=True)
    kv = kv_cpu.to(page_table.device, non_blocking=True)
    # Zero-row requests are absent from the cumulative lengths and the GBSA table.
    if request_table is not None and request_table.size(0) == len(kv_lengths):
        table = request_table
    else:
        table = page_table[:1] if len(kv_lengths) == 1 else page_table.index_select(0, cu_q[:-1])
    table = table.contiguous()
    indexer = None
    if (
        pages is not None
        and page_size == 128
        and sparse_count == 512
        and pages.weights.size(1) == 4
        and table.device.type == "npu"
        and has_qsa_lightning_indexer()
    ):
        indexer = QsaLightningIndexer.prepare(rows, cu_q, kv, table)
    scan = torch.full((1, rows), sparse_count, dtype=torch.int32, device=page_table.device)
    return UnionPrefillMetadata(
        cu_q_cpu, kv_cpu, cu_q, kv, table, scan, max_q, max(kv_lengths), sparse_count, pages, indexer
    )


def qsa_union_gbsa_prefill(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    page_table: torch.Tensor,
    groups: torch.Tensor,
    lengths: list[tuple[int, int]],
    scale: float,
    *,
    prepared: UnionPrefillMetadata | None = None,
) -> torch.Tensor | None:
    """Merge up to eight causal query rows per request with exact row masks."""
    rows, heads, head_dim = query.shape
    if prepared is not None and prepared.pages is not None:
        if prepared.pages.visible.numel() != rows or prepared.sparse_count != groups.size(1):
            return None
    elif page_table.size(0) != rows:
        return None
    if prepared is None or prepared.sparse_count != groups.size(1):
        prepared = prepare_union_gbsa_prefill(page_table, lengths, key_cache.size(1), groups.size(1))
    if prepared is None:
        return None
    union_sparse_gen = _native_union_op()
    if union_sparse_gen is None:
        return None
    indices, counts, exact_mask = union_sparse_gen(
        groups.contiguous().unsqueeze(0),
        prepared.scan,
        cu_sqlen_q=prepared.cu_q_cpu,
        seq_used_kv=prepared.kv_cpu,
        block_shape=(1, QSA_GROUP_SIZE),
        union_size=8,
        mask_type=1,
        residual_block_mode=1,
        is_input_idx_sorted=False,
    )
    block_shape = [8, QSA_GROUP_SIZE]
    common = dict(
        cu_seqlens_q=prepared.cu_q,
        seqused_kv=prepared.kv,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        mask_mode=3,
        softmax_precision=0,
        residual_block_mode=0,
    )
    metadata = qwen4_transformer_ops().generic_block_sparse_attention_metadata(
        indices,
        counts,
        heads,
        key_cache.size(2),
        head_dim,
        block_shape,
        max_seqlen_q=prepared.max_q,
        max_seqlen_kv=prepared.max_kv,
        **common,
    )
    output, _ = qwen4_transformer_ops().generic_block_sparse_attention(
        query.contiguous(),
        key_cache,
        value_cache,
        indices,
        counts,
        block_shape,
        metadata=metadata,
        block_table=prepared.table,
        attn_mask=exact_mask,
        softmax_scale=scale,
        **common,
    )
    return output
