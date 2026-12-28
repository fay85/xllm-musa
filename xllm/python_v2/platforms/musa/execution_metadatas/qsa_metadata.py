from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.musa.ops.cache import Qwen4LayerCache
from xllm.python_v2.utils.utils import derive_layer_types, merge_text_config

QSA_PREFILL_MAX_ROWS = 512
_MATE_DIRECT_MIN_ROWS = 7


@dataclass(frozen=True, slots=True)
class PackedQsaRows:
    rows: slice
    boundaries: torch.Tensor
    max_query_len: int


@dataclass(frozen=True, slots=True)
class PagedQsaRows:
    rows: slice
    table: torch.Tensor
    boundaries: torch.Tensor
    lengths: torch.Tensor
    kv_length: int


@dataclass(frozen=True, slots=True)
class SparseQsaRows:
    rows: slice
    table: torch.Tensor
    lengths: torch.Tensor
    complete: torch.Tensor


@dataclass(frozen=True, slots=True)
class QsaPrefillPlan:
    """Layer-independent row layouts for one Qwen4 forward."""

    budget: int | None
    packed: tuple[PackedQsaRows, ...]
    paged: tuple[PagedQsaRows, ...]
    sparse: tuple[SparseQsaRows, ...]

    @classmethod
    def build(cls, attention: PagedAttentionMetadata, budget: int | None, ratio: int) -> QsaPrefillPlan:
        table = attention.block_table
        if table is None:
            raise ValueError("QSA prefill requires a block table")
        packed: list[PackedQsaRows] = []
        paged: list[PagedQsaRows] = []
        sparse: list[SparseQsaRows] = []
        widths = attention.query_lengths
        lengths = attention.resolve_kv_lengths()
        packed_start = 0
        offsets = [0]
        max_width = 0

        def flush_packed() -> None:
            if len(offsets) > 1:
                packed.append(
                    PackedQsaRows(
                        slice(packed_start, packed_start + offsets[-1]),
                        table.new_tensor(offsets, dtype=torch.int32),
                        max_width,
                    )
                )

        start = 0
        for request, (width, length) in enumerate(zip(widths, lengths, strict=True)):
            if not width:
                continue
            prefix = length - width
            dense = width if budget is None else min(width, max(0, budget - prefix))
            end = start + width
            split = start + dense
            if dense and not prefix and budget is not None:
                if len(offsets) == 1:
                    packed_start = start
                offsets.append(offsets[-1] + dense)
                max_width = max(max_width, dense)
            elif dense:
                kv_length = prefix + dense
                paged.append(
                    PagedQsaRows(
                        slice(start, split),
                        table[request : request + 1],
                        table.new_tensor([0, dense], dtype=torch.int32),
                        attention.kv_seq_lens[request : request + 1]
                        if dense == width
                        else table.new_tensor([kv_length], dtype=torch.int32),
                        kv_length,
                    )
                )
            if split < end or prefix:
                flush_packed()
                offsets = [0]
                max_width = 0
            if split < end:
                row_lengths = torch.arange(prefix + dense + 1, length + 1, dtype=torch.int32, device=table.device)
                sparse.append(
                    SparseQsaRows(
                        slice(split, end),
                        table[request].expand(end - split, -1),
                        row_lengths,
                        row_lengths // ratio,
                    )
                )
            start = end
        flush_packed()
        if (
            len(sparse) > 1
            and not packed
            and not paged
            and start <= QSA_PREFILL_MAX_ROWS
            and min(widths) >= _MATE_DIRECT_MIN_ROWS
            and attention.caches
            and next(iter(attention.caches.values()))[0].size(2) == 1
        ):
            row_lengths = torch.cat([part.lengths for part in sparse])
            tables = torch.cat([part.table for part in sparse])
            complete = torch.cat([part.complete for part in sparse])
            sparse = [SparseQsaRows(slice(0, start), tables, row_lengths, complete)]
        return cls(budget, tuple(packed), tuple(paged), tuple(sparse))


@dataclass(slots=True)
class QsaMetadata:
    index: Mapping[int, torch.Tensor]
    compress_ratio: int
    complete: torch.Tensor | None = None
    row_lengths: torch.Tensor | None = None
    row_table: torch.Tensor | None = None
    sparse: bool | None = None
    may_share_request: bool = False
    dense_request: int | None = None
    mixed_decode: bool = False
    dense_mask: torch.Tensor | None = None
    dense_lengths: torch.Tensor | None = None
    group_positions: torch.Tensor | None = None

    def prepare_mixed_decode(self, attention: PagedAttentionMetadata, budget: int) -> None:
        lengths = attention.kv_seq_lens
        width = attention.max_query_len
        offsets = torch.arange(1 - width, 1, device=lengths.device, dtype=lengths.dtype)
        self.dense_lengths = torch.where(lengths - width < budget, lengths, 0)
        self.dense_mask = (lengths[:, None] + offsets <= budget).reshape(-1)

    @staticmethod
    def mixed_slices(first_width: int, dense_request: int) -> tuple[slice, slice]:
        first, second = slice(0, first_width), slice(first_width, None)
        return (first, second) if dense_request == 0 else (second, first)

    def prepare_prefill(self, attention: PagedAttentionMetadata, budget: int | None) -> QsaPrefillPlan:
        """A missing sparse budget means all requests attend to the paged cache."""
        return QsaPrefillPlan.build(attention, budget, self.compress_ratio)

    def requires_sparse(self, length: int, budget: int) -> bool:
        return length > budget if self.sparse is None else self.sparse

    def prepare_decode(self, attention: PagedAttentionMetadata) -> None:
        """Build token-level inputs shared by all sparse decode layers in this forward."""
        if self.sparse is False:
            return
        attention.graph_scheduler = None
        lengths = attention.kv_seq_lens
        width = attention.max_query_len
        rows = lengths.numel() * width
        if self.complete is None:
            self.complete = lengths.new_empty(rows)
        if width == 1:
            torch.div(lengths, self.compress_ratio, rounding_mode="floor", out=self.complete)
            return

        table = attention.block_table
        if table is None:
            raise ValueError("Sparse QSA verification requires a block table")
        if self.row_lengths is None:
            self.row_lengths = lengths.new_empty(rows)
            self.row_table = table.new_zeros((rows, table.size(1)))
        prepare_rows = getattr(torch.ops.xllm_ops, "qwen4_qsa_prepare_graph_rows", None)
        if lengths.device.type == "musa" and prepare_rows is not None:
            page_size = next(iter(self.index.values())).size(1)
            prepare_rows(
                lengths, table, self.row_lengths, self.row_table, self.complete, width, self.compress_ratio, page_size
            )
            return
        offsets = torch.arange(1 - width, 1, device=lengths.device, dtype=lengths.dtype)
        torch.add(lengths[:, None], offsets, out=self.row_lengths.view(-1, width))
        self.row_table.view(lengths.numel(), width, -1).copy_(table[:, None, :])
        torch.div(self.row_lengths, self.compress_ratio, rounding_mode="floor", out=self.complete)


class QsaMetadataBuilder:
    metadata_type = QsaMetadata

    def __init__(self, config: Mapping[str, object]) -> None:
        config = merge_text_config(config)
        self._index_layers = tuple(i for i, layer in enumerate(derive_layer_types(config)) if layer == "full_attention")
        self._index_dim = int(config.get("indexer_head_dim", 128))
        self._ratio = int(config.get("indexer_compress_ratio", 4))
        self._is_draft = bool(config.get("is_draft_engine", False))
        self._index: dict[int, torch.Tensor] | None = None
        self._group_positions: torch.Tensor | None = None

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> QsaMetadataBuilder:
        return cls(config)

    def bind_kv_caches(self, caches: Sequence[object]) -> None:
        index_caches = {}
        for layer in self._index_layers:
            cache = caches[layer]
            if not isinstance(cache, Qwen4LayerCache) or cache.key is None:
                raise ValueError(f"Qwen4 QSA cache is missing for layer {layer}")
            index = cache.index
            if (
                not isinstance(index, torch.Tensor)
                or index.shape != (*cache.key.shape[:2], 1, self._index_dim)
                or index.dtype != torch.bfloat16
                or index.device != cache.key.device
                or not index.is_contiguous()
            ):
                raise ValueError("Qwen4 QSA index cache requires contiguous BF16 [pages, page_size, 1, index_dim]")
            index_caches[layer] = index
        self._index = index_caches
        self._group_positions = None
        if index_caches and self._ratio == 4:
            index = next(iter(index_caches.values()))
            if index.device.type == "musa" and index.size(1) % self._ratio == 0:
                groups = index.size(0) * index.size(1) // self._ratio
                self._group_positions = index.new_zeros((groups, 3), dtype=torch.int32)

    def build(self, input_batch: InputBatch, metadata: object | None) -> QsaMetadata:
        if self._index is None:
            raise RuntimeError("QSA index caches must be bound before execution")
        return QsaMetadata(
            self._index, self._ratio, may_share_request=self._is_draft, group_positions=self._group_positions
        )

    allocate_persistent = build

    def update_persistent(self, persistent_metadata: object, input_batch: InputBatch, metadata: object | None) -> None:
        pass
