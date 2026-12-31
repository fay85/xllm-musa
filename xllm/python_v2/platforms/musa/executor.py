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

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields
from typing import Protocol

import torch
import torch.nn as nn

from scripts.logger import logger
from xllm.python_v2.model_executor.executor import ModelExecutor
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.model_executor.model_input import (
    DpExecutionContext,
    ModelInput,
    PcpStepInfo,
    ShardedEmbedding,
)
from xllm.python_v2.model_executor.runtime_input import RequestStates, RuntimeInput
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.deepseek_v41_verify_replay import allow_startup_q6_capture
from xllm.python_v2.platforms.musa.models.multimodal import MultimodalInputs
from xllm.python_v2.platforms.musa.ops.cache import LayerCache, normalize_layer_caches
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.ops.distributed.pcp_exchange import drain_pending_deferred_sync
from xllm.python_v2.platforms.musa.registrations import (
    DEEPSEEK_V41_DSPARK_REGISTRATION,
    DEEPSEEK_V41_REGISTRATION,
    DFLASH2_REGISTRATION,
    QWEN3_5_MTP_REGISTRATION,
    QWEN4_MTP_REGISTRATION,
)
from xllm.python_v2.platforms.musa.runners.musa_graph import decode_graph_capture_sizes
from xllm.python_v2.utils.utils import merge_text_config


def _optional(value: object) -> torch.Tensor | None:
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError("MUSA runtime tensor slots must be tensors or None")
    return value


def _host_values(value: object) -> tuple[int, ...] | None:
    """C++ exposes absent host twins as empty vectors, not None."""
    if value is None:
        return None
    return tuple(int(item) for item in value) or None  # type: ignore[union-attr]


def _attention_metadata_view(metadata: object) -> AttentionMetadataView:
    has_kv_shard = getattr(metadata, "has_kv_shard", False)
    if callable(has_kv_shard):
        has_kv_shard = has_kv_shard()
    kv_split_size = getattr(metadata, "kv_split_size", 1)
    if callable(kv_split_size):
        kv_split_size = kv_split_size()
    if bool(has_kv_shard) or int(kv_split_size) > 1:
        raise NotImplementedError(
            "python_v2 does not support DCP KV-shard metadata; refusing to silently "
            "ignore local slot mapping or KV shard rank"
        )
    is_prefill = bool(getattr(metadata, "is_prefill", False))
    is_chunked_prefill = bool(getattr(metadata, "is_chunked_prefill", False))
    is_spec_verify = bool(getattr(metadata, "is_spec_verify", False))
    kv_seq_lens = _optional(getattr(metadata, "kv_seq_lens", None))
    q_cu_seq_lens = _optional(getattr(metadata, "q_cu_seq_lens", None))
    kv_seq_lens_host = _host_values(getattr(metadata, "kv_seq_lens_host_values", None))
    need_host_values = is_prefill or is_chunked_prefill or kv_seq_lens is None
    slot_mapping_host = None
    if need_host_values:
        q_cu_seq_lens_host = _host_values(getattr(metadata, "q_cu_seq_lens_host_values", None))
        linear_state_read_ids_host = _host_values(getattr(metadata, "linear_state_read_ids_host_values", None))
        linear_state_write_ids_host = _host_values(getattr(metadata, "linear_state_write_ids_host_values", None))
        raw_val = getattr(metadata, "linear_state_validity_host_values", None)
        linear_state_validity_host = None if not raw_val else tuple(bool(v) for v in raw_val)
    elif is_spec_verify:
        q_cu_seq_lens_host = None
        linear_state_read_ids_host = _host_values(getattr(metadata, "linear_state_read_ids_host_values", None))
        linear_state_write_ids_host = _host_values(getattr(metadata, "linear_state_write_ids_host_values", None))
        linear_state_validity_host = None
    else:
        q_cu_seq_lens_host = None
        linear_state_read_ids_host = None
        linear_state_write_ids_host = None
        linear_state_validity_host = None
    return AttentionMetadataView(
        slot_mapping=metadata.slot_mapping,
        block_table=_optional(getattr(metadata, "block_table", None)),
        kv_seq_lens=kv_seq_lens,
        linear_state_indices=_optional(getattr(metadata, "linear_state_indices", None)),
        linear_state_read_indices=_optional(getattr(metadata, "linear_state_read_indices", None)),
        linear_state_write_indices=_optional(getattr(metadata, "linear_state_write_indices", None)),
        has_initial_state=_optional(getattr(metadata, "has_initial_state", None)),
        num_accepted_tokens=_optional(getattr(metadata, "num_accepted_tokens", None)),
        q_cu_seq_lens=q_cu_seq_lens,
        is_prefill=is_prefill,
        is_chunked_prefill=is_chunked_prefill,
        is_spec_verify=is_spec_verify,
        should_precompute_verify_greedy_tokens=bool(getattr(metadata, "should_precompute_verify_greedy_tokens", False)),
        use_dflash_proposal_attention=bool(getattr(metadata, "use_dflash_proposal_attention", False)),
        q_cu_seq_lens_host_values=q_cu_seq_lens_host,
        kv_seq_lens_host_values=kv_seq_lens_host,
        slot_mapping_host_values=slot_mapping_host,
        linear_state_read_ids_host_values=linear_state_read_ids_host,
        linear_state_write_ids_host_values=linear_state_write_ids_host,
        linear_state_validity_host_values=linear_state_validity_host,
    )


def _dp_execution_context(metadata: object) -> DpExecutionContext | None:
    counts = tuple(int(value) for value in getattr(metadata, "dp_execution_token_counts", ()))
    decode = tuple(bool(value) for value in getattr(metadata, "dp_is_decode", ()))
    if not counts and not decode:
        return None
    return DpExecutionContext(counts, decode)


def _input_batch(request: RuntimeInput) -> InputBatch:
    batch_metadata = request.input_batch_metadata
    if batch_metadata is None:
        raise RuntimeError("python_v2 executor requires input batch metadata")
    num_reqs = int(batch_metadata.num_reqs)
    num_tokens = int(batch_metadata.num_tokens)
    return InputBatch(
        input_ids=request.input_ids,
        positions=request.positions,
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        num_scheduled_tokens=tuple(int(value) for value in batch_metadata.num_scheduled_tokens),
        num_computed_tokens=tuple(int(value) for value in batch_metadata.num_computed_tokens),
        query_start_loc=tuple(int(value) for value in batch_metadata.query_start_loc),
        is_prefilling=tuple(bool(value) for value in batch_metadata.is_prefilling),
        num_tokens_after_padding=int(request.input_ids.numel()),
        is_dummy=bool(getattr(request.metadata, "is_dummy", False)),
        sampling=request.sampling_input,
    )


class _LayerLoadSynchronizer(Protocol):
    def synchronize_layer(self, event_index: int) -> bool: ...

    def size(self) -> int: ...


@dataclass(slots=True)
class _LayerLoadContext:
    synchronizer: _LayerLoadSynchronizer
    layers_per_event: int
    event_count: int | None = None
    _completed_events: set[int] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        if self.layers_per_event <= 0:
            raise ValueError("Host-load layers_per_event must be positive")
        if self.event_count is None:
            self.event_count = self.synchronizer.size()
        if not 0 < self.event_count <= self.synchronizer.size():
            raise ValueError("Host-load event count is out of range")

    def synchronize_event(self, event_index: int) -> None:
        if event_index in self._completed_events:
            return
        if event_index < 0 or event_index >= self.event_count:
            raise ValueError(f"Host-load event index out of range: {event_index}")
        if self.synchronizer.synchronize_layer(event_index) is False:
            raise RuntimeError(f"MUSA layer load interrupted at event {event_index}")
        self._completed_events.add(event_index)

    def synchronize_layer(self, layer_id: int) -> None:
        if layer_id < 0:
            raise ValueError("Host-load layer_id must be non-negative")
        self.synchronize_event(layer_id // self.layers_per_event)

    def synchronize_all_layers(self) -> None:
        for event_index in range(self.event_count):
            self.synchronize_event(event_index)


class MusaExecutor:
    def __init__(
        self,
        model: nn.Module,
        config: dict[str, object],
        max_seqs_per_batch: int,
        acl_graph_decode_batch_size_limit: int | None = None,
        *,
        distributed_groups: Mapping[str, object] | None = None,
    ) -> None:
        # Keep the existing C++ constructor ABI; NPU graph limits do not apply.
        del acl_graph_decode_batch_size_limit
        config = dict(config)
        config.setdefault("device", "musa")
        config.setdefault("max_seqs_per_batch", int(max_seqs_per_batch))
        speculative_tokens = int(config.get("num_speculative_tokens", 0) or 0)
        if speculative_tokens < 0:
            raise ValueError("num_speculative_tokens must be non-negative")
        is_draft = bool(config.get("is_draft_engine", False))
        model_type = str(config.get("model_type"))
        is_dflash2 = model_type in DFLASH2_REGISTRATION.model_types
        is_dspark = model_type in DEEPSEEK_V41_DSPARK_REGISTRATION.model_types
        block_draft = is_dflash2 or is_dspark
        is_mtp = model_type in QWEN3_5_MTP_REGISTRATION.model_types or model_type in QWEN4_MTP_REGISTRATION.model_types
        if is_draft and not (block_draft or is_mtp):
            raise NotImplementedError("Unsupported python_v2 MUSA draft model")
        pp_size = int(config.get("pp_size", 1))
        if pp_size != 1 and getattr(getattr(model, "cfg", None), "pp_size", 1) != pp_size:
            raise NotImplementedError("MUSA PP requires a model partitioned into pipeline stages")
        cp_size = int(config.get("cp_size", 1))
        if cp_size not in (1, 2):
            raise NotImplementedError("python_v2 MUSA supports cp_size 1 or 2 only")
        if any(int(config.get(name, 1)) > 1 for name in ("kv_split_size", "layerwise_split_size")):
            raise NotImplementedError("python_v2 MUSA base supports replicated KV caches only")
        default_width = model.draft_query_width if block_draft else (1 if is_draft else speculative_tokens + 1)
        query_width = int(
            config.get(
                "decode_tokens_per_req", config.get("query_width", config.get("draft_query_width", default_width))
            )
        )
        if query_width <= 0 or (is_draft and not block_draft and query_width != 1):
            raise ValueError("MTP drafts require single-token decode; target query width must be positive")
        if block_draft and (not is_draft or query_width != model.draft_query_width):
            raise ValueError("Block-diffusion requires a draft engine with the model's complete query block")
        config["query_width"] = query_width
        device_type = str(config["device"]).split(":", 1)[0]
        if device_type not in ("cpu", "musa"):
            raise ValueError("MUSA executor requires a CPU validation device or a MUSA device")
        if device_type == "musa":
            import torch_musa  # noqa: F401

        for name, group in (distributed_groups or {}).items():
            distributed.register_group(name, group, device=str(config["device"]))
        tp_size = int(config.get("tp_size", 1))
        if tp_size < 1:
            raise ValueError("tp_size must be positive")
        if tp_size > 1:
            group = distributed.tp_group(str(config["device"]))
            if group.size() != tp_size or group.rank() != int(config.get("tp_rank", 0)):
                raise ValueError("MUSA TP process group does not match the model configuration")
        if cp_size > 1:
            cp_group = distributed.cp_group(str(config["device"]))
            if cp_group.size() != cp_size or cp_group.rank() != int(config.get("cp_rank", 0)):
                raise ValueError("MUSA CP process group does not match the model configuration")
        if pp_size > 1:
            pp_group = distributed.named_group("pp", str(config["device"]))
            if pp_group is None or pp_group.size() != pp_size or pp_group.rank() != int(config.get("pp_rank", 0)):
                raise ValueError("MUSA PP process group does not match the model configuration")
        self.model = model
        self._is_draft = is_draft
        self._cp_size = cp_size
        self._dsv41_target = str(config.get("model_type")) in DEEPSEEK_V41_REGISTRATION.model_types
        self._is_dspark = is_dspark
        if self._dsv41_target:
            # C1/C2 and request-local compressor state need an eager step builder.
            config.update(enable_graph=False, disable_graph_warmup=True)
        if is_dspark:
            config.update(n_layers=model.cfg.n_draft_layers, enable_graph=False)
        elif is_draft:
            config.update(n_layers=model.cfg.n_layers, layer_types=model.cfg.layer_types)
        self._graph_enabled = bool(config.get("enable_graph", False)) and not self._dsv41_target
        self._graph_warmup_pending = False
        self._cache_type: type[LayerCache] = getattr(model, "layer_cache_type", LayerCache)
        self._cache_binding: tuple[object, ...] | None = None
        self._kv_caches: tuple[LayerCache, ...] = ()
        self._attention_warmed_up = False
        text_config = merge_text_config(config)
        self._warmup_tokens = int(config.get("max_tokens_per_batch", 256))
        self._warmup_context = int(text_config.get("max_model_len", text_config.get("max_position_embeddings", 262144)))
        dp_size = int(config.get("dp_size", 1))
        if dp_size <= 0:
            raise ValueError("dp_size must be positive")
        self._warmup_requests = max(
            1, min(self._warmup_tokens, (int(config["max_seqs_per_batch"]) + dp_size - 1) // dp_size)
        )
        if self._graph_enabled:
            # Defaults describe possible buckets. The engine may dispatch fewer
            # warmups after measuring available KV and recurrent-state slots.
            config["graph_capture_sizes_inferred"] = not config.get("graph_capture_sizes")
            config["graph_capture_sizes"] = decode_graph_capture_sizes(config, query_width)
        graph_capture_sizes = tuple(int(size) for size in config.get("graph_capture_sizes", ()))
        self._warmup_batch_sizes = tuple(
            sorted({size // query_width for size in graph_capture_sizes if size > 0 and size % query_width == 0})
        )
        self.executor = ModelExecutor.from_model(model, config, platform="musa")

    def supports_request_state_binding(self) -> bool:
        return self._cache_type.supports_request_state_binding()

    def bind_kv_caches(self, kv_caches: Sequence[object], *, request_states: RequestStates | None = None) -> None:
        if request_states and not self.supports_request_state_binding():
            raise ValueError("Model does not accept additional request state")
        if self._dsv41_target or self._is_dspark:
            # DSV4.1 uses the framework's SWA and grouped cache slots directly.
            if self._dsv41_target:
                if hasattr(self.model, "reset_graphs"):
                    self.model.reset_graphs()
                else:
                    self.model.q6_graphs.reset()
            elif self._is_dspark and hasattr(self.model, "reset_graphs"):
                self.model.reset_graphs()
            self.executor.bind_kv_caches(kv_caches)
            return
        caches = normalize_layer_caches(kv_caches, cache_type=self._cache_type, request_states=request_states)
        binding = tuple(
            None
            if tensor is None
            else (tensor.data_ptr(), tuple(tensor.shape), tensor.stride(), tensor.dtype, tensor.device)
            for cache in caches
            for slot in fields(cache)
            for tensor in (getattr(cache, slot.name),)
        )
        self.executor.bind_kv_caches(caches)
        self._kv_caches = caches
        if binding != self._cache_binding:
            self._attention_warmed_up = False
        if self._graph_enabled and binding != self._cache_binding:
            self.reset_graphs()
        self._cache_binding = binding

    def supports_device_only_decode_inputs(self, kv_page_size: int) -> bool:
        del kv_page_size
        return False

    def supports_unscaled_fp8_kv_cache(self) -> bool:
        models = tuple(self.executor.models.values())
        if not models:
            return False
        return all(
            callable(getattr(model, "supports_unscaled_fp8_kv_cache", None))
            and bool(model.supports_unscaled_fp8_kv_cache())
            for model in models
        )

    def set_device_only_decode_inputs(self, enabled: bool) -> None:
        if enabled:
            raise NotImplementedError("python_v2 MUSA base requires ready host batch metadata")

    def reset_graphs(self) -> None:
        if self._dsv41_target:
            if hasattr(self.model, "reset_graphs"):
                self.model.reset_graphs()
            else:
                self.model.q6_graphs.reset()
        elif self._is_dspark and hasattr(self.model, "reset_graphs"):
            self.model.reset_graphs()
        self.executor.reset_graphs()
        self._graph_warmup_pending = False

    def warmup(self, inputs: ModelInput) -> None:
        self._warmup_attention()
        self.executor.warmup(inputs)

    def _warmup_attention(self) -> None:
        if self._attention_warmed_up:
            return
        if self._dsv41_target or self._is_dspark:
            self._attention_warmed_up = True
            return
        precompile = (
            self._precompile_draft_kernels if self._is_draft else getattr(self.model, "warmup_jit_kernels", None)
        )
        if precompile is not None:
            with ThreadPoolExecutor(max_workers=1) as pool:
                kernels = pool.submit(precompile)
                self._warmup_fa3()
                kernels.result()
        else:
            self._warmup_fa3()
        self._attention_warmed_up = True

    def _precompile_draft_kernels(self) -> None:
        if self.model.device.type != "musa":
            return
        from xllm.python_v2.platforms.musa.ops.tilelang.paged_cache import precompile_paged_cache

        key = self._kv_caches[0].key
        if key is None:
            raise ValueError("Draft warmup requires bound KV caches")
        with torch.musa.device(key.device):
            precompile_paged_cache(*self.model.cfg.head_split(), self.model.cfg.head_dim, self.model.dtype, key.dtype)
            self.model.precompile_draft_kernels()

    def _warmup_fa3(self) -> None:
        from xllm.python_v2.platforms.musa.models.qwen3 import Qwen3Attention
        from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5Attention
        from xllm.python_v2.platforms.musa.models.qwen3_vl import Qwen3VLVisionAttention
        from xllm.python_v2.platforms.musa.ops.attention.fa3_warmup import (
            PACKGQA_WARMUP_TOKENS,
            AttentionWarmupConfig,
            warmup_attention,
        )

        matched_layers = 0
        for model in self.executor.models.values():
            for layer in model.modules():
                if isinstance(layer, (Qwen3Attention, Qwen3_5Attention)):
                    matched_layers += 1
                    key = self._kv_caches[layer.layer_id].key
                    if key is None:
                        raise ValueError("Attention warmup requires bound KV caches")
                    context = min(self._warmup_context, layer.cfg.max_position_embeddings)
                    warmup_attention(
                        AttentionWarmupConfig(
                            num_heads=layer.num_heads,
                            num_kv_heads=layer.num_kv_heads,
                            head_dim=layer.head_dim,
                            dtype=layer.q_norm.weight.dtype,
                            device=key.device,
                            causal=layer.causal,
                            window=getattr(layer, "attention_window", None) or (-1, -1),
                            page_size=key.shape[1],
                            cache_dtype=key.dtype,
                        ),
                        max_query_len=self._warmup_tokens,
                        max_seq_len=context,
                        max_requests=self._warmup_requests,
                        batch_sizes=self._warmup_batch_sizes,
                    )
                elif isinstance(layer, Qwen3VLVisionAttention):
                    matched_layers += 1
                    weight = layer.qkv.weight
                    warmup_attention(
                        AttentionWarmupConfig(
                            num_heads=layer.num_heads,
                            num_kv_heads=layer.num_heads,
                            head_dim=layer.head_dim,
                            dtype=weight.dtype,
                            device=weight.device,
                            causal=False,
                        ),
                        max_query_len=PACKGQA_WARMUP_TOKENS,
                        max_seq_len=PACKGQA_WARMUP_TOKENS,
                        max_requests=1,
                    )
        if not matched_layers:
            logger.warning(
                "No supported FA3 attention layers found in %s; model warmup will still run",
                tuple(type(model).__name__ for model in self.executor.models.values()),
            )

    @torch.inference_mode()
    def execute(self, request: RuntimeInput) -> object:
        input_embedding = request.input_embedding
        if request.multimodal_inputs is not None:
            if not isinstance(request.multimodal_inputs, MultimodalInputs):
                raise TypeError("MUSA VLM requires prepared MultimodalInputs")
            if input_embedding is not None or request.multimodal_inputs.deepstack_input_embeds is not None:
                raise ValueError("Qwen3.5 VLM accepts one prepared embedding stream without DeepStack")
            input_embedding = request.multimodal_inputs.inputs_embeds
        if request.expert_load_data is not None or request.eplb_decode_token_mask is not None:
            raise NotImplementedError("python_v2 MUSA EPLB execution has not been migrated")
        if request.mtp_draft_step < 0 or (request.mtp_draft_step and not self._is_draft):
            raise ValueError("mtp_draft_step requires an MTP draft executor")
        if request.adapter_ids is None:
            if request.q_seq_lens is not None:
                raise ValueError("q_seq_lens requires adapter_ids")
        elif any(int(adapter_id) != 0 for adapter_id in request.adapter_ids):
            raise NotImplementedError("python_v2 MUSA LoRA execution has not been migrated")

        batch = _input_batch(request)
        if request.draft_load_event_index is not None and (
            request.layer_load_synchronizer is None
            or request.draft_load_event_index <= 0
            or request.draft_load_event_index + 1 != request.layer_load_synchronizer.size()
        ):
            raise ValueError("Host-load draft event must follow the target events")
        load_context = (
            _LayerLoadContext(
                request.layer_load_synchronizer,
                request.layers_per_event,
                None if self._is_draft else request.draft_load_event_index,
            )
            if request.layer_load_synchronizer is not None
            else None
        )
        if self._is_draft and load_context is not None:
            if request.draft_load_event_index is None:
                load_context.synchronize_all_layers()
            else:
                load_context.synchronize_event(request.draft_load_event_index)
            load_context = None
        pcp_step_info = None
        sharded_input_embedding = None
        raw_pcp_info = request.pcp_step_info
        if isinstance(raw_pcp_info, Mapping):
            raw_selected = raw_pcp_info.get("selected_token_idxes") or ()
            pcp_step_info = PcpStepInfo(
                allow_skip_gather=bool(raw_pcp_info.get("allow_skip_gather", False)),
                defer_state_sync=bool(raw_pcp_info.get("defer_state_sync", False)),
                is_final_prefill_chunk=bool(raw_pcp_info.get("is_final_prefill_chunk", False)),
                selected_token_idxes=tuple(int(x) for x in raw_selected),
            )
            raw_layout = raw_pcp_info.get("input_embedding_layout")
            if isinstance(raw_layout, Mapping) and str(raw_layout.get("kind", "FULL")) == "SHARDED":
                if input_embedding is None:
                    raise RuntimeError("SHARDED input_embedding_layout requires input_embedding tensor")
                row_offsets = tuple(int(x) for x in raw_layout.get("row_offsets", ()))
                global_rows = int(raw_layout.get("global_rows", 0))
                sharded_input_embedding = ShardedEmbedding(
                    tensor=input_embedding,
                    global_rows=global_rows,
                    row_offsets=row_offsets,
                )
                input_embedding = None
        model_input = ModelInput(
            input_ids=request.input_ids,
            positions=request.positions,
            input_batch=batch,
            input_embedding=input_embedding,
            metadata=(
                request.metadata
                if (self._dsv41_target or self._is_dspark)
                else _attention_metadata_view(request.metadata)
            ),
            dp_context=_dp_execution_context(request.metadata),
            layer_synchronizer=request.layer_synchronizer,
            layer_load_context=load_context,
            sharded_input_embedding=sharded_input_embedding,
            pcp_step_info=pcp_step_info,
        )
        if request.is_graph_warmup:
            self._warmup_attention()
            if (
                self._dsv41_target
                and self.model.q6_graphs.enabled
                and bool(getattr(request.metadata, "dsv41_tree_verify", False))
            ):
                self.executor.pipeline.runner.warmup_jit_kernels()
                with allow_startup_q6_capture():
                    warmup_output = self.executor.warmup_one(model_input)
            else:
                warmup_output = self.executor.warmup_one(model_input)
            self._graph_warmup_pending = self._graph_enabled
            return warmup_output
        if self._graph_warmup_pending:
            self.executor.validate_graph_capture()
            self._graph_warmup_pending = False
        if self._cp_size > 1 and not self._is_draft:
            drain_pending_deferred_sync()
            return self.executor.execute_model(model_input)
        if self._cp_size > 1 and self._is_draft:
            try:
                return self.executor.execute_model(model_input)
            finally:
                drain_pending_deferred_sync()
        return self.executor.execute_model(model_input)


__all__ = ["MusaExecutor"]
