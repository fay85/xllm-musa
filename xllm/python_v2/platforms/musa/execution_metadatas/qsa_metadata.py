from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.musa.ops.cache import Qwen4LayerCache
from xllm.python_v2.utils.utils import derive_layer_types, merge_text_config


@dataclass(slots=True)
class QsaMetadata:
    index: Mapping[int, torch.Tensor]
    compress_ratio: int
    complete: torch.Tensor | None = None
    sparse: bool | None = None

    def requires_sparse(self, length: int, budget: int) -> bool:
        return length > budget if self.sparse is None else self.sparse

    def prepare_decode(self, attention: PagedAttentionMetadata, *, sparse: bool) -> None:
        self.sparse = sparse
        if not sparse:
            return
        attention.graph_scheduler = None
        if self.complete is None:
            self.complete = torch.empty_like(attention.kv_seq_lens)
        torch.div(attention.kv_seq_lens, self.compress_ratio, rounding_mode="floor", out=self.complete)


class QsaMetadataBuilder:
    metadata_type = QsaMetadata

    def __init__(self, config: Mapping[str, object]) -> None:
        config = merge_text_config(config)
        self._index_layers = tuple(i for i, layer in enumerate(derive_layer_types(config)) if layer == "full_attention")
        self._index_dim = int(config.get("indexer_head_dim", 128))
        self._ratio = int(config.get("indexer_compress_ratio", 4))
        self._index: dict[int, torch.Tensor] | None = None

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

    def build(self, input_batch: InputBatch, metadata: object | None) -> QsaMetadata:
        if self._index is None:
            raise RuntimeError("QSA index caches must be bound before execution")
        return QsaMetadata(self._index, self._ratio)

    allocate_persistent = build

    def update_persistent(self, persistent_metadata: object, input_batch: InputBatch, metadata: object | None) -> None:
        pass
