from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.ops.cache import Qwen4LayerCache
from xllm.python_v2.utils.utils import merge_text_config


def ple_head_shard(config: Mapping[str, object]) -> slice | None:
    """Keep prefill on host; dedicated TP decode ranks own complete n-gram heads."""
    world = int(config.get("tp_size", 1))
    if world <= 1 or str(config.get("instance_role", "")).upper() != "DECODE":
        return None
    heads = (int(config.get("ngram_size", 3)) - 1) * int(config.get("heads_per_ngram", 8))
    local, remainder = divmod(heads, world)
    if remainder or not local:
        return None
    start = int(config.get("tp_rank", 0)) * local
    return slice(start, start + local)


@dataclass(frozen=True, slots=True)
class PleCache:
    tokens: torch.Tensor
    convolution: torch.Tensor
    embedding: torch.Tensor | None = None
    staging: torch.Tensor | None = None
    sequences: torch.Tensor | None = None
    host_sequences: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class PlePrefetch:
    reads: torch.Tensor
    boundaries: tuple[int, ...]
    gathered: Future[tuple[torch.Tensor, torch.Tensor, list[int]]]


@dataclass(frozen=True, slots=True)
class PleMetadata:
    caches: Mapping[int, PleCache]


class PleMetadataBuilder:
    metadata_type = PleMetadata

    def __init__(self, config: Mapping[str, object]) -> None:
        config = merge_text_config(config)
        self._sharded = ple_head_shard(config) is not None
        self._ple_layers = tuple(int(layer) - 1 for layer in config.get("ple_layer_ids", (2,)))
        self._embed_dim = int(config.get("ple_embed_dim", 2048))
        order = int(config.get("ngram_size", 3))
        self._token_history = order - 1
        self._checkpoints = int(config.get("num_speculative_tokens", 0) or 0) + 1
        self._conv_history = (int(config.get("ple_conv_kernel_size", 4)) - 1) * order
        self._conv_width = int(config.get("hc_count", config.get("hc_mult", 4))) * int(config["hidden_size"])
        self._bound: Mapping[int, PleCache] | None = None

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> PleMetadataBuilder:
        return cls(config)

    def bind_kv_caches(self, caches: Sequence[object]) -> None:
        ple_caches = {}
        for layer in self._ple_layers:
            cache = caches[layer]
            if not isinstance(cache, Qwen4LayerCache) or cache.conv is None:
                raise ValueError(f"Qwen4 PLE cache is missing for layer {layer}")
            tokens, conv = cache.ple_tokens, cache.ple_conv
            slots = cache.conv.size(0)
            if (
                not isinstance(tokens, torch.Tensor)
                or not isinstance(conv, torch.Tensor)
                or tokens.shape != (slots, self._checkpoints, self._token_history)
                or conv.shape != (slots, self._checkpoints, self._conv_history, self._conv_width)
                or tokens.dtype != torch.long
                or conv.dtype != torch.bfloat16
                or tokens.device != cache.conv.device
                or conv.device != cache.conv.device
                or not tokens.is_contiguous()
                or not conv.is_contiguous()
            ):
                raise ValueError("Qwen4 PLE token and convolution cache geometry must match the recurrent state")
            ple_caches[layer] = PleCache(tokens, conv)
        self._bound = ple_caches

    def build(self, input_batch: InputBatch, metadata: object | None) -> PleMetadata:
        if self._bound is None:
            raise RuntimeError("PLE caches must be bound before execution")
        return PleMetadata(self._bound)

    def allocate_persistent(self, input_batch: InputBatch, metadata: object | None) -> PleMetadata:
        shape = (input_batch.num_tokens_after_padding, self._embed_dim)
        caches = {}
        for layer, state in self.build(input_batch, metadata).caches.items():
            if self._sharded and state.tokens.device.type == "musa":
                caches[layer] = state
                continue
            embedding = state.convolution.new_empty(shape)
            staging = torch.empty(
                shape, dtype=embedding.dtype, device="cpu", pin_memory=embedding.device.type == "musa"
            )
            sequences = host_sequences = None
            if (
                isinstance(metadata, AttentionMetadataView)
                and metadata.is_spec_verify
                and embedding.device.type == "musa"
            ):
                requests, remainder = divmod(shape[0], self._checkpoints)
                if remainder:
                    raise ValueError("PLE verify graph capacity must contain complete queries")
                sequences = state.tokens.new_empty((requests, self._token_history + self._checkpoints))
                host_sequences = torch.empty_like(sequences, device="cpu", pin_memory=True)
            caches[layer] = PleCache(state.tokens, state.convolution, embedding, staging, sequences, host_sequences)
        return PleMetadata(caches)

    def update_persistent(self, persistent_metadata: object, input_batch: InputBatch, metadata: object | None) -> None:
        pass
