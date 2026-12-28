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

import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import torch
from torch import nn

from xllm.python_v2.model_executor.forward_context import (
    get_execution_context,
    get_forward_context,
    record_layer_event,
    set_forward_context,
    wait_for_layer_load,
)
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.runner import RunnerConfig
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.decode_capacity import decode_request_limits
from xllm.python_v2.utils.utils import merge_text_config

from ..execution_metadatas.gdn_metadata import GdnMetadata, Qwen4GdnMetadataBuilder
from ..execution_metadatas.mtp_draft_metadata import mtp_draft_selection
from ..execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from ..execution_metadatas.ple_metadata import PleMetadata, PlePrefetch
from ..execution_metadatas.qsa_metadata import QsaMetadata, QsaPrefillPlan
from ..ops.attention.gdn import Qwen4GatedDeltaNet
from ..ops.attention.qsa import QsaIndexer, Qwen4PagedFA3Kernel, supports_sparse_qsa_decode
from ..ops.cache import Qwen4LayerCache
from ..ops.distributed.all_reduce_norm import get_tp_all_reduce_norm, tp_graph_rows
from ..ops.embedding import HiddenParallelEmbedding
from ..ops.hyper_connection import HyperConnection
from ..ops.ple import PLE
from ..ops.qwen4_moe import Qwen4MoE
from ..ops.qwen4_projection import Qwen4InputProjection, Qwen4OutputProjection, stable_projection
from ..ops.rotary import PartialRotaryEmbedding
from .base import lookup_state_tensor
from .qwen3_5 import Qwen3_5Attention, Qwen3_5Config, Qwen3_5ForCausalLM, Qwen3_5Model
from .qwen_vision import QwenVisionMixin


@dataclass(frozen=True)
class Qwen4Config(Qwen3_5Config):
    num_speculative_tokens: int = 0
    max_seqs_per_batch: int = 0
    max_tokens_per_batch: int = 256
    hc_count: int = 4
    hc_lowrank: int = 256
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    fp8: bool = False
    linear_output_gate: str = "sigmoid"
    ple_layer_ids: tuple[int, ...] = (2,)
    ngram_size: int = 3
    heads_per_ngram: int = 8
    split_ngram_parts: int = 128
    ple_conv_kernel_size: int = 4
    ple_embed_dim: int = 2048
    eos_token_id: int = 248044
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    indexer_head_dim: int = 128
    indexer_n_heads: int = 4

    @property
    def decode_capacity(self) -> int:
        width = self.num_speculative_tokens + 1
        _, requests = decode_request_limits(self.max_seqs_per_batch, self.dp_size, self.max_tokens_per_batch, width)
        return requests * width

    @classmethod
    def from_dict(cls, config):
        data = merge_text_config(config)
        if int(data.get("ep_size", 1)) != 1:
            raise NotImplementedError("Qwen4 requires EP1")
        base = Qwen3_5Config.from_dict(
            dict(data, num_experts=0, intermediate_size=data.get("moe_intermediate_size", 512))
        )
        extra = {name: data[name] for name in cls.__dataclass_fields__ if name not in vars(base) and name in data}
        extra.update(
            hc_count=data.get("hc_count", data.get("hc_mult", 4)),
            linear_output_gate=data.get("output_gate_type", data.get("linear_output_gate", "sigmoid")),
            ple_layer_ids=tuple(data.get("ple_layer_ids", (2,))),
            fp8=base.weight_quant_method == "fp8",
        )
        cfg = cls(**dict(vars(base), weight_quant_method=""), **extra)
        if cfg.shared_expert_intermediate_size % cfg.tp_size:
            raise ValueError("Qwen4 shared expert width must be divisible by tp_size")
        if cfg.fp8 and (cfg.hidden_size % 128 or cfg.moe_intermediate_size % (128 * cfg.tp_size)):
            raise ValueError("Qwen4 FP8 requires aligned 128x128 expert blocks")
        if cfg.linear_output_gate not in ("sigmoid", "silu") or not 0 < cfg.num_experts_per_tok <= cfg.num_experts:
            raise ValueError("Invalid Qwen4 gate or routing configuration")
        if (
            cfg.indexer_compress_ratio <= 0
            or cfg.indexer_budget % cfg.indexer_compress_ratio
            or cfg.indexer_budget <= 0
            or data.get("indexer_kv_heads", 1) != 1
        ):
            raise ValueError("Invalid QSA geometry")
        return cfg


class Qwen4Attention(Qwen3_5Attention):
    input_projection = Qwen4InputProjection
    output_projection = Qwen4OutputProjection

    def __init__(self, cfg, layer_id, dtype, device, rotary, index_rotary):
        super().__init__(cfg, layer_id, dtype, device, rotary)
        self.attn = Qwen4PagedFA3Kernel(cfg.indexer_budget)
        self.indexer = QsaIndexer(cfg, layer_id, dtype, device, index_rotary)

    def _project_sparse_qkv(
        self, positions: torch.Tensor, hidden: torch.Tensor, meta: PagedAttentionMetadata
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], bool]:
        # A cached prefix may switch between dense and sparse attention.
        # Normalize, rotate and store its keys exactly as in the dense path.
        qkv = self.qkv_proj(hidden)
        fused = qkv.device.type == "musa" and qkv.dtype == torch.bfloat16 and qkv.is_contiguous() and len(qkv) > 0
        query, gate, key, value, written = self._prepare_bf16_qkv(
            qkv, positions, meta, *meta.caches[self.layer_id], 2 * self.num_heads, fused
        )
        return (query, key, value.view_as(key), gate.view_as(query)), written

    def forward(self, positions, hidden):
        meta = get_execution_context(PagedAttentionMetadata)
        qsa = get_execution_context(QsaMetadata)
        projection = self.indexer.update_cache(hidden, meta, qsa, positions)
        if projection is None:
            return super().forward(positions, hidden)
        qkv, kv_cache_written = self._project_sparse_qkv(positions, hidden, meta)
        output = self.indexer(positions, meta, projection, qsa, qkv, kv_cache_written=kv_cache_written)
        return self.o_proj(output.flatten(1))


class DecoderLayer(nn.Module):
    def __init__(self, cfg, layer_id, dtype, device, rotary, index_rotary):
        super().__init__()
        self.attn_hyper_connection = HyperConnection(cfg, dtype, device)
        self.mlp_hyper_connection = HyperConnection(cfg, dtype, device)
        self.ple = PLE(cfg, layer_id, dtype, device) if layer_id + 1 in cfg.ple_layer_ids else None
        if cfg.layer_types[layer_id] == "full_attention":
            self.self_attn = Qwen4Attention(cfg, layer_id, dtype, device, rotary, index_rotary)
        else:
            self.linear_attn = Qwen4GatedDeltaNet(cfg, layer_id, dtype, device)
        self.mlp = Qwen4MoE(cfg, dtype, device)

    def forward(
        self,
        streams: torch.Tensor,
        positions: torch.Tensor,
        tokens: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        is_decode: bool,
        ple_prefetch: PlePrefetch | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if self.ple is not None:
            if pending is not None:
                streams = HyperConnection.combine(streams, *pending, is_decode=is_decode)
                pending = None
            streams = self.ple(streams, tokens, ple_prefetch)
        if pending is None:
            hidden, inject = self.attn_hyper_connection(streams, is_decode=is_decode)
        else:
            streams, hidden, inject = self.attn_hyper_connection.combine_and_mix(streams, *pending, is_decode=is_decode)
        output = self.self_attn(positions, hidden) if hasattr(self, "self_attn") else self.linear_attn(hidden)
        streams, hidden, inject = self.mlp_hyper_connection.combine_and_mix(
            streams, output, inject, is_decode=is_decode
        )
        return streams, (self.mlp(hidden), inject)


class Qwen4Model(Qwen3_5Model):
    def __init__(self, cfg, dtype, device):
        nn.Module.__init__(self)
        self.cfg, self.dtype, self.device = cfg, dtype, device
        if supports_sparse_qsa_decode(cfg, torch.device(device), dtype) and not hasattr(
            torch.ops.xllm_ops.qwen4_qsa_select_slots, "strided"
        ):
            raise RuntimeError("Missing qwen4_qsa_select_slots.strided; rebuild xllm_export for Qwen4 QSA")
        self.embed_tokens = HiddenParallelEmbedding(
            cfg.vocab_size, cfg.hidden_size // cfg.tp_size, cfg.tp_size, dtype=dtype, device=device
        )
        rotary, index_rotary = (
            PartialRotaryEmbedding(
                dim,
                int(cfg.head_dim * cfg.partial_rotary_factor),
                cfg.max_position_embeddings,
                cfg.rope_theta,
                dtype,
                device,
                mrope_section=cfg.rope_scaling_mrope_section,
                mrope_interleaved=cfg.rope_scaling_mrope_interleaved,
            )
            for dim in (cfg.head_dim, cfg.indexer_head_dim)
        )
        self.layers = nn.ModuleList(
            DecoderLayer(cfg, index, dtype, device, rotary, index_rotary) for index in range(cfg.n_layers)
        )
        self.hyper_connection_mixer = HyperConnection(cfg, dtype, device, final=True)
        self._ple_worker: ThreadPoolExecutor | None = None
        if cfg.ple_layer_ids:
            self._ple_worker = ThreadPoolExecutor(max_workers=len(cfg.ple_layer_ids), thread_name_prefix="ple-lookup")
            self._shutdown_ple = weakref.finalize(self, self._ple_worker.shutdown, cancel_futures=True)
            self._shutdown_ple.atexit = False

    def close(self) -> None:
        if self._ple_worker is not None:
            self._shutdown_ple()
            self._ple_worker = None

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        metadata = get_execution_context(GdnMetadata)
        prefetches: dict[int, PlePrefetch] = {}
        try:
            if metadata is not None and metadata.is_prefill and self._ple_worker is not None:
                for layer_id in self.cfg.ple_layer_ids:
                    index = layer_id - 1
                    pending = self.layers[index].ple.prefetch_prefill(metadata, input_ids, self._ple_worker)
                    if pending is not None:
                        prefetches[index] = pending
            hidden = self.embed_tokens(input_ids) if input_embedding is None else input_embedding
            streams = hidden[:, None, :].expand(-1, self.cfg.hc_count, -1)
            hidden, streams = self._forward_streams_and_mix(input_ids, positions, streams, prefetches)
        finally:
            for pending in prefetches.values():
                if not pending.gathered.cancel():
                    pending.gathered.exception()
        return (hidden, streams.flatten(1)) if self.cfg.num_speculative_tokens else hidden

    def _forward_streams_and_mix(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        streams: torch.Tensor,
        prefetches: dict[int, PlePrefetch] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attention = get_execution_context(PagedAttentionMetadata)
        is_decode = attention is not None and not attention.is_prefill
        qsa = get_execution_context(QsaMetadata)
        if qsa is not None and streams.device.type == "musa":
            positions = positions.int()
        if is_decode and qsa is not None:
            lengths = attention.kv_lengths
            budget = self.cfg.indexer_budget
            if qsa.sparse is None and lengths and not qsa.may_share_request:
                qsa.mixed_decode = (
                    min(lengths) - attention.max_query_len < budget < max(lengths)
                    and positions.ndim == 1
                    and all(width == attention.max_query_len for width in attention.query_lengths)
                    and supports_sparse_qsa_decode(self.cfg, streams.device, streams.dtype)
                )
            if qsa.mixed_decode:
                qsa.prepare_mixed_decode(attention, budget)
            if qsa.sparse or qsa.mixed_decode:
                qsa.prepare_decode(attention)
        if qsa is not None and attention is not None and attention.is_prefill and attention.block_table is not None:
            sparse = qsa.requires_sparse(attention.max_seq_len, self.cfg.indexer_budget)
            use_plan = (
                supports_sparse_qsa_decode(self.cfg, streams.device, streams.dtype)
                if sparse
                else attention.cached_query_widths is not None
            )
            if use_plan:
                plan = qsa.prepare_prefill(attention, self.cfg.indexer_budget if sparse else None)
                context = get_forward_context()
                contexts = {**context.execution_contexts, QsaPrefillPlan: plan}
                with set_forward_context(replace(context, execution_contexts=contexts)):
                    return self._run_layers(input_ids, positions, streams, prefetches, is_decode=False)
        return self._run_layers(input_ids, positions, streams, prefetches, is_decode=is_decode)

    def _run_layers(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        streams: torch.Tensor,
        prefetches: dict[int, PlePrefetch] | None,
        *,
        is_decode: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if streams.device.type == "musa" and (is_decode or streams.size(0) <= 32):
            streams = streams.contiguous()
        pending = None
        for index, layer in enumerate(self.layers):
            wait_for_layer_load(index)
            if prefetches and index in prefetches:
                streams, pending = layer(
                    streams, positions, input_ids, pending, is_decode=is_decode, ple_prefetch=prefetches[index]
                )
                del prefetches[index]
            else:
                streams, pending = layer(streams, positions, input_ids, pending, is_decode=is_decode)
            record_layer_event(index)
        if pending is None:
            return self.hyper_connection_mixer(streams, is_decode=is_decode)[0], streams
        streams, hidden, _ = self.hyper_connection_mixer.combine_and_mix(streams, *pending, is_decode=is_decode)
        return hidden, streams

    @torch.no_grad()
    def load_weights(self, state_dicts, tp_rank=None, tp_size=None):
        cfg = self.cfg
        rank, world = cfg.tp_rank, cfg.tp_size
        if tp_rank not in (None, rank) or tp_size not in (None, world):
            raise ValueError("Checkpoint TP topology mismatch")

        def tensor(name, shape=None):
            source = lookup_state_tensor(state_dicts, "model.language_model." + name)
            if source is None:
                raise KeyError(name)
            if shape is not None and source.shape != shape:
                raise ValueError(f"{name}: expected {shape}, got {source.shape}")
            return source

        def copy(dest, source, name):
            if dest.shape != source.shape:
                raise ValueError(f"Incompatible shape for {name}")
            dest.copy_(source)

        def shard(source, axis, part=rank, total=world):
            if source.size(axis) % total:
                raise ValueError("Unequal TP shards")
            return source.chunk(total, axis)[part]

        for name, param in self.named_parameters():
            if ".linear_attn." in name or (".self_attn." in name and ".indexer." not in name):
                continue
            if name.endswith(".down_and_inject.weight"):
                prefix = name.removesuffix("down_and_inject.weight")
                down = prefix + "input_mix_weight_down.weight"
                copy(param[: cfg.hc_lowrank], tensor(down), down)
                if param.size(0) > cfg.hc_lowrank:
                    inject = prefix + "block_inject_weight.weight"
                    end = cfg.hc_lowrank + cfg.hc_count
                    copy(param[cfg.hc_lowrank : end], tensor(inject), inject)
                    param[end:].zero_()
                continue
            if name.endswith(".ple.key_value_proj.weight"):
                prefix = name.removesuffix("key_value_proj.weight")
                key, value = prefix + "key_proj.weight", prefix + "value_proj.weight"
                copy(param[: -cfg.hidden_size], tensor(key), key)
                copy(param[-cfg.hidden_size :], tensor(value), value)
                continue
            weight = tensor(name)
            if name == "embed_tokens.weight" or name.endswith(".mlp.shared_expert.down_proj.weight"):
                weight = shard(weight, 1)
            elif name.endswith((".mlp.shared_expert.gate_proj.weight", ".mlp.shared_expert.up_proj.weight")):
                weight = shard(weight, 0)
            copy(param, weight, name)
        for index, layer in enumerate(self.layers):
            prefix = f"layers.{index}."
            if hasattr(layer, "self_attn"):
                kv_world = min(world, cfg.n_kv_heads)
                self._load_full_attention(
                    layer,
                    prefix + "self_attn.",
                    tensor,
                    copy,
                    shard,
                    cfg.n_heads * cfg.head_dim,
                    cfg.n_kv_heads * cfg.head_dim,
                    rank // (world // kv_world),
                    kv_world,
                    None,
                )
            else:
                self._load_gdn(layer, prefix + "linear_attn.", tensor, copy, shard, None)
            layer.mlp.load_experts(lambda name, prefix=prefix: tensor(prefix + "mlp.experts." + name), shard)
            if layer.ple is not None:
                layer.ple.load_table(lambda name, prefix=prefix: tensor(prefix + "ple.ple_embedding." + name))


class Qwen4ForCausalLM(Qwen3_5ForCausalLM):
    config_class = Qwen4Config
    model_class = Qwen4Model
    layer_cache_type = Qwen4LayerCache
    _DENSE_FIRST = 2
    _DENSE_SECOND = 3
    _MIXED = 4

    def compute_logits(self, hidden: torch.Tensor, selected_idxes: torch.Tensor | None) -> torch.Tensor:
        if selected_idxes is not None and selected_idxes.numel() > 0:
            hidden = self.select_hidden_rows(hidden, selected_idxes)
        if (
            hidden.device.type == "musa"
            and self.cfg.tp_size in (1, 2)
            and hidden.size(-1) == 2048
            and self.lm_head is not None
        ):
            return stable_projection(self.lm_head, hidden)
        return super().compute_logits(hidden, None)

    def initialize_tp_norm(self, config: RunnerConfig) -> None:
        if not config.enable_graph or self.cfg.tp_size == 1:
            return
        communicator = get_tp_all_reduce_norm(
            self.device, self.cfg.hidden_size, self.cfg.tp_size, tp_graph_rows(config), eager_staging=False
        )
        if communicator is None:
            return
        layers = self.model.layers
        fuse_hc = self.dtype == torch.bfloat16 and self.cfg.hidden_size == 2048 and self.cfg.hc_count == 4
        for index, layer in enumerate(layers):
            following = layers[index + 1] if index + 1 < len(layers) else None
            if fuse_hc and (following is None or following.ple is None):
                mixer = self.model.hyper_connection_mixer if following is None else following.attn_hyper_connection
                mixer.tp_norm = communicator
                layer.mlp.reduce_results = False
            else:
                layer.mlp.tp_norm = communicator
            projection = layer.self_attn.o_proj if hasattr(layer, "self_attn") else layer.linear_attn.out_proj
            if fuse_hc and projection.bias is None:
                projection.reduce_results = False
                layer.mlp_hyper_connection.tp_norm = communicator

    def supports_unscaled_fp8_kv_cache(self) -> bool:
        return False

    def warmup_jit_kernels(self) -> None:
        if self.device.type != "musa":
            return
        cfg = self.cfg
        with torch.musa.device(self.device):
            if cfg.fp8:
                from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import precompile_fp8_moe

                precompile_fp8_moe(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size // cfg.tp_size)
            if cfg.head_dim == 256 and int(cfg.head_dim * cfg.partial_rotary_factor) == 64:
                from xllm.python_v2.platforms.musa.ops.tilelang.gemma_qk_norm_rope import _fused_qk_norm_rope_kernel

                heads, kv_heads = cfg.head_split()
                sections = cfg.rope_scaling_mrope_section
                variants = ((), sections) if len(sections) == 3 and sum(sections) == 32 else ((),)
                for section in variants:
                    for position_dtype in ("int32", "int64"):
                        _fused_qk_norm_rope_kernel(
                            heads, kv_heads, True, section, cfg.rope_scaling_mrope_interleaved, position_dtype
                        )

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        metadata = inputs.metadata
        if not isinstance(metadata, AttentionMetadataView) or metadata.block_table is None:
            return False
        if not Qwen4GdnMetadataBuilder.can_capture(metadata) or not super().can_execute_graph(inputs):
            return False
        length = self._max_kv_length(inputs, metadata)
        if length <= self.cfg.indexer_budget:
            return True
        return length <= self.cfg.max_position_embeddings and self._can_capture_sparse(inputs)

    def _can_capture_sparse(self, inputs: ModelInput) -> bool:
        return (
            inputs.positions.ndim == 1
            and int(self._warmup_config.get("kv_page_size", 128)) % self.cfg.indexer_compress_ratio == 0
            and self.cfg.max_position_embeddings > self.cfg.indexer_budget
            and supports_sparse_qsa_decode(self.cfg, self.device, self.dtype)
        )

    @staticmethod
    def graph_capture_input(inputs: ModelInput) -> ModelInput:
        metadata = inputs.metadata
        assert isinstance(metadata, AttentionMetadataView)
        padding = metadata.slot_mapping.new_zeros(inputs.input_batch.num_reqs, dtype=torch.int32)
        owners = (0,) * inputs.input_batch.num_reqs
        scratch = replace(
            metadata,
            slot_mapping=torch.full_like(metadata.slot_mapping, -1),
            slot_mapping_host_values=None,
            linear_state_indices=padding,
            linear_state_read_indices=None,
            linear_state_write_indices=None,
            has_initial_state=None,
            linear_state_read_ids_host_values=owners,
            linear_state_write_ids_host_values=owners,
            linear_state_validity_host_values=None,
        )
        return replace(inputs, metadata=scratch)

    def _is_verify_pair(self, inputs: ModelInput) -> bool:
        if not inputs.metadata.is_spec_verify or inputs.input_batch.num_reqs != 2:
            return False
        buckets = self._warmup_config.get("graph_capture_sizes")
        return not buckets or 2 in buckets

    def graph_warmup_variants(self, inputs: ModelInput) -> tuple[int, ...]:
        if not self._can_capture_sparse(inputs):
            return (0,)
        if self._is_verify_pair(inputs):
            return (0, 1, self._DENSE_FIRST, self._DENSE_SECOND, self._MIXED)
        if self._supports_mixed_decode(inputs):
            return (0, 1, self._MIXED)
        return (0, 1)

    def _supports_mixed_decode(self, inputs: ModelInput) -> bool:
        return not self._warmup_config.get("is_draft_engine", False) and (
            inputs.metadata.is_spec_verify
            or (inputs.input_batch.num_reqs > 1 and mtp_draft_selection(inputs.input_batch) is None)
        )

    @staticmethod
    def _kv_lengths(inputs: ModelInput, metadata: AttentionMetadataView) -> tuple[int, ...]:
        lengths = metadata.kv_seq_lens_host_values
        if lengths is not None:
            return lengths
        batch = inputs.input_batch
        return tuple(
            done + width for done, width in zip(batch.num_computed_tokens, batch.num_scheduled_tokens, strict=True)
        )

    @staticmethod
    def _max_kv_length(inputs: ModelInput, metadata: AttentionMetadataView) -> int:
        return max(Qwen4ForCausalLM._kv_lengths(inputs, metadata), default=0)

    def graph_variant(self, inputs: ModelInput) -> int:
        # Dense and sparse decode need distinct graphs even at the same batch size.
        metadata = inputs.metadata
        assert isinstance(metadata, AttentionMetadataView)
        budget = self.cfg.indexer_budget
        if not inputs.input_batch.num_reqs or not self._supports_mixed_decode(inputs):
            return int(self._max_kv_length(inputs, metadata) > budget)
        lengths = self._kv_lengths(inputs, metadata)
        if max(lengths) <= budget:
            return 0
        width = inputs.input_batch.num_scheduled_tokens[0]
        if self._is_verify_pair(inputs):
            first, second = lengths
            if any(budget < length < budget + width for length in lengths):
                return self._MIXED
            if first <= budget < second:
                return self._DENSE_FIRST
            if second <= budget < first:
                return self._DENSE_SECOND
        return self._MIXED if min(lengths) - width < budget else 1

    def prepare_graph_inputs(self, tokens: torch.Tensor, contexts: dict[type[object], object], variant: int) -> None:
        qsa = contexts[QsaMetadata]
        qsa.sparse = bool(variant)
        qsa.mixed_decode = variant == self._MIXED
        qsa.dense_request = variant - self._DENSE_FIRST if variant in (self._DENSE_FIRST, self._DENSE_SECOND) else None
        if PleMetadata not in contexts:
            return
        for index, state in contexts[PleMetadata].caches.items():
            self.model.layers[index].ple.prepare_graph_embedding(contexts[GdnMetadata], state, tokens)


class Qwen4ForConditionalGeneration(QwenVisionMixin, Qwen4ForCausalLM):
    pass
