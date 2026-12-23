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

"""Qwen4 MoE text and vision-language PyTorch execution on Ascend."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn

from scripts.logger import logger
from xllm.python_v2.model_executor.forward_context import get_execution_context, record_layer_event, wait_for_layer_load
from xllm.python_v2.platforms.npu.execution_metadatas.qwen4 import Qwen4Inputs
from xllm.python_v2.platforms.npu.execution_metadatas.qwen4_batch import (
    Qwen4Batch,
    load_text_config,
)
from xllm.python_v2.platforms.npu.execution_metadatas.sequence_parallel import SpMetadata
from xllm.python_v2.platforms.npu.models.base import PyModelBase
from xllm.python_v2.platforms.npu.models.qwen4.attention import IndexedAttention, QsaRotaryInputs, rotary_phases
from xllm.python_v2.platforms.npu.models.qwen4.config import Qwen4Config
from xllm.python_v2.platforms.npu.models.qwen4.gated_delta_net import Qwen4GatedDeltaNet
from xllm.python_v2.platforms.npu.models.qwen4.moe import Qwen4SparseMoEBlock
from xllm.python_v2.platforms.npu.models.qwen4.ple import PerLayerEmbedding
from xllm.python_v2.platforms.npu.models.qwen4.residual import GatedResidual, GroupRMSNorm
from xllm.python_v2.platforms.npu.models.qwen4.vision import (
    Qwen3VLVisionTransformer,
    Qwen4VisionMixin,
    _vision_config_from_dict,
)
from xllm.python_v2.platforms.npu.models.qwen4.weights import ParallelLoadContext, ScopedWeightLoader
from xllm.python_v2.platforms.npu.ops.attention.qsa import has_qsa_gbsa
from xllm.python_v2.platforms.npu.ops.cache import LayerCache
from xllm.python_v2.platforms.npu.ops.embedding import HiddenParallelEmbedding
from xllm.python_v2.platforms.npu.ops.linear import ColumnParallelLinear, prepare_weights_nz
from xllm.python_v2.platforms.npu.ops.sequence_parallel import (
    sp_all_gather,
    sp_reduce_scatter,
    sp_shard,
)

from .qwen4.stage import Qwen4Stage


class Qwen4DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen4Config, text: dict, layer: int, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.ple = None
        with torch.device(device):
            mix = (cfg.hidden_size, text["hc_count"], text["hc_lowrank"], cfg.rms_norm_eps)
            self.attn_hyper_connection = GatedResidual(*mix, inject=True).to(dtype)
            self.mlp_hyper_connection = GatedResidual(*mix, inject=True).to(dtype)
            if layer + 1 in text["ple_layer_ids"]:
                self.ple = PerLayerEmbedding(text, cfg.tp_rank, cfg.tp_size).to(dtype)
            self.self_attn = None
            self.linear_attn = None
            if cfg.layer_types[layer] == "full_attention":
                self.self_attn = IndexedAttention(cfg, text).to(dtype)
            else:
                self.linear_attn = Qwen4GatedDeltaNet(cfg, layer, dtype, device)
        if cfg.sequence_parallel_enabled:
            # Defer the TP reduction to the sequence-parallel boundary.
            projection = self.self_attn.o_proj if self.self_attn is not None else self.linear_attn.out_proj
            projection.reduce_results = False
        self.mlp = Qwen4SparseMoEBlock(cfg, dtype, device)

    def load_weights(self, weights: ScopedWeightLoader, ctx: ParallelLoadContext) -> None:
        for name in ("attn_hyper_connection", "mlp_hyper_connection"):
            module = getattr(self, name)
            for key, param in module.named_parameters():
                weights.load_tensor(param, f"{name}.{key}")
            # Materialize the fp32 gamma now that its source weight is final, so the
            # first fused forward does not pay a one-off bf16->fp32 cast per module.
            module.refresh_gamma_buffer()
        if self.ple is not None:
            self.ple.load_weights(weights.with_prefix("ple."), ctx)
        if self.self_attn is not None:
            self.self_attn.load_weights(weights.with_prefix("self_attn."), ctx, self.cfg.n_kv_heads)
        else:
            self.linear_attn.load_weights(weights.with_prefix("linear_attn."), ctx)
        self.mlp.load_weights(weights.with_prefix("mlp."), ctx)
        self.mlp.process_weights_after_loading()

    def forward(
        self,
        residual: torch.Tensor,
        ids: torch.Tensor,
        phases: torch.Tensor | QsaRotaryInputs,
        cache: LayerCache,
        batch: Qwen4Batch,
        slots: torch.Tensor,
        table: torch.Tensor | None,
        sp: SpMetadata | None = None,
    ) -> torch.Tensor:
        width = batch.verify_width
        if self.linear_attn is not None and width:
            stride = cache.ssm.size(0) // cache.conv.size(0)
            self.linear_attn.validate_mega_verify(width, stride)
        if self.ple is not None:
            if sp is not None:
                residual = sp_all_gather(residual, sp)
            residual = self.ple(residual, ids, cache.request_states, batch)
            if sp is not None:
                residual = sp_shard(residual, sp)
        hidden, gate = self.attn_hyper_connection(residual)
        if sp is not None:
            hidden = sp_all_gather(hidden, sp)
        if self.self_attn is not None:
            hidden = self.self_attn(
                hidden,
                phases,
                cache,
                slots,
                table,
                batch.lengths,
                batch.visible,
                qsa_plan=batch.qsa_plan,
                gbsa_request_layout=batch.gbsa_request_layout,
            )
        elif width:
            hidden = self.linear_attn.forward_mega_verify(hidden, cache, batch)
        else:
            hidden = self.linear_attn(hidden, cache, batch)
        if sp is not None:
            hidden = sp_reduce_scatter(hidden, sp)
        residual = GatedResidual.inject(residual, hidden, gate)
        return self._forward_mlp(residual)

    def _forward_mlp(self, residual: torch.Tensor) -> torch.Tensor:
        hidden, gate = self.mlp_hyper_connection(residual)
        return GatedResidual.inject(residual, self.mlp(hidden), gate)


class Qwen4MoeModel(nn.Module):
    is_mtp_draft = False

    def __init__(self, config: dict, text: dict, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        cfg = Qwen4Config.from_dict({**text, **config})
        # The single-layer drafter consumes and returns complete residual
        # streams. Keep it in TP even when the target uses SP.
        cfg.sequence_parallel_enabled = (
            not self.is_mtp_draft
            and cfg.tp_size > 1
            and bool(config.get("enable_flashcomm1") or cfg.sequence_parallel_enabled)
        )
        config["sequence_parallel_enabled"] = cfg.sequence_parallel_enabled
        config["num_experts"] = cfg.num_experts
        cfg.validate()
        if dtype != torch.bfloat16 or config.get("cp_size", 1) != 1 or config.get("weight_quant_method"):
            raise NotImplementedError("Qwen4 requires BF16 NPU execution with CP=1")
        if text["output_gate_type"] != "sigmoid" or text["indexer_kv_heads"] != 1:
            raise ValueError("unsupported Qwen4 output gate or indexer geometry")
        if any(cfg.layer_types[i - 1] != "linear_attention" for i in text["ple_layer_ids"]):
            raise ValueError("Qwen4 PLE requires a linear-state cache")
        self.cfg = cfg
        self.streams = text["hc_count"]
        self._return_residual = self.is_mtp_draft or bool(config.get("num_speculative_tokens", 0))
        rope = text["rope_parameters"]
        self.sections = rope["mrope_section"]
        dim = int(cfg.head_dim * rope["partial_rotary_factor"])
        self.register_buffer(
            "inv_freq",
            rope["rope_theta"] ** (-torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim),
            persistent=False,
        )
        # Reuse a fixed-address row map. Each forward still computes its own
        # phases from the live positions and this model's (possibly MTP) theta.
        phase_rows = None
        if (
            device.type in ("npu", "privateuseone")
            and dim == 64
            and cfg.head_dim == 256
            and cfg.max_position_embeddings > 0
            and rope.get("mrope_interleaved")
            and list(self.sections) == [11, 11, 10]
        ):
            phase_rows = torch.arange(cfg.max_position_embeddings, device=device, dtype=torch.int32)
        self.register_buffer("qsa_phase_rows", phase_rows, persistent=False)
        self.embed_tokens = HiddenParallelEmbedding(
            cfg.vocab_size, cfg.hidden_size // cfg.tp_size, cfg.tp_size, dtype, device
        )
        self.layers = nn.ModuleList(Qwen4DecoderLayer(cfg, text, i, dtype, device) for i in range(cfg.n_layers))
        if cfg.tp_rank == 0:
            logger.info(
                "Qwen4 draft=%s SP=%s shared_tp=%d",
                self.is_mtp_draft,
                cfg.sequence_parallel_enabled,
                self.layers[0].mlp.shared_expert.down_proj.tp_size,
            )
        self._first_qsa = next((i for i, layer in enumerate(self.layers) if layer.self_attn is not None), None)
        self.hyper_connection_mixer = GatedResidual(
            cfg.hidden_size, self.streams, text["hc_lowrank"], cfg.rms_norm_eps, inject=False
        ).to(device=device, dtype=dtype)

    def _rotary_inputs(self, positions: torch.Tensor, dtype: torch.dtype) -> torch.Tensor | QsaRotaryInputs:
        phases = rotary_phases(positions, self.inv_freq, self.sections).to(dtype)
        rows = self.qsa_phase_rows
        if rows is None or not phases.size(0):
            return phases
        if phases.size(0) > rows.numel():
            # Aggregate prefill can exceed the position limit of one sequence.
            rows = torch.arange(phases.size(0), device=phases.device, dtype=torch.int32)
        return QsaRotaryInputs(phases, rows[: phases.size(0)])

    def _qsa_inputs(
        self, batch: Qwen4Batch, phases: torch.Tensor | QsaRotaryInputs
    ) -> tuple[torch.Tensor, torch.Tensor | None, Qwen4Batch]:
        ctx = get_execution_context(Qwen4Inputs)
        slots = ctx.attention.slot_mapping.flatten()
        batch.refresh_qsa_schedules()
        layout = batch.gbsa_request_layout
        if layout is not None:
            table = layout.block_table
            if layout.indexer is None:
                # Only the ungrouped indexer needs a table per query. Keep
                # GBSA on the original request table in either case.
                table = table[:, None, :].expand(-1, layout.width, -1).reshape(slots.numel(), -1)
            return slots.long(), table, batch
        table = ctx.attention.block_table
        if batch.short_decode_limit and slots.device.type == "npu":
            attn = self.layers[self._first_qsa].self_attn
            plan = attn.prepare_short_decode(table, batch.visible, batch.verify_width or 1, batch.short_decode_limit)
            return slots.long(), table, replace(batch, qsa_plan=plan)
        lengths = batch.lengths
        if (
            not lengths
            or batch.visible is not None
            or batch.verify_width
            or slots.device.type != "npu"
            or self._first_qsa is None
            or not (ctx.attention.is_prefill or ctx.attention.is_chunked_prefill)
        ):
            return slots.long(), table, batch
        cache = ctx.caches[self._first_qsa]
        page = cache.key.size(1)
        if slots.dtype not in (torch.int32, torch.int64):
            slots = slots.long()
        history_end = max((end for count, end in lengths if 0 < count < end), default=0)
        if table is None and history_end:
            # Slot mappings only cover new tokens. The typed KV table also covers the prefix.
            lookup = getattr(ctx.attention, "block_table_for", None)
            history = lookup(0) if lookup is not None else None
            if (
                history is not None
                and history.ndim == 2
                and history.dtype in (torch.int32, torch.int64)
                and history.size(0) >= len(lengths)
                and history.size(1) * page >= history_end
            ):
                table = history.to(device=slots.device, dtype=torch.int32, non_blocking=True)
        attn = self.layers[self._first_qsa].self_attn
        rotary = phases.phases if isinstance(phases, QsaRotaryInputs) else phases
        prepared = attn.prepare_prefill(lengths, table, slots, page, rotary.size(-1))
        if prepared is not None:
            batch = replace(batch, qsa_plan=prepared)
        return slots, table, batch

    def _forward_dummy(self, input_ids: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Empty DP replicas still own experts. Join each MoE collective without
        # reading or advancing any local attention or recurrent cache.
        hidden = self.embed_tokens.weight.new_zeros((input_ids.numel(), self.cfg.hidden_size))
        if self.cfg.dp_size > 1:
            local = (
                sp_shard(hidden, get_execution_context(SpMetadata)) if self.cfg.sequence_parallel_enabled else hidden
            )
            for i, layer in enumerate(self.layers):
                wait_for_layer_load(i)
                layer.mlp(local)
                record_layer_event(i)
        return (hidden, hidden.repeat(1, self.streams)) if self._return_residual else hidden

    def _finalize_hidden_states(self, residual: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hidden, _ = self.hyper_connection_mixer(residual)
        # V2 captures both outputs directly. The draft consumes all HC streams.
        return (hidden, residual) if self._return_residual else hidden

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        ctx = get_execution_context(Qwen4Inputs)
        batch = get_execution_context(Qwen4Batch)
        if batch is None:
            raise RuntimeError("Qwen4 request metadata is unavailable")
        if not batch.counts:
            return self._forward_dummy(input_ids)
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        phases = self._rotary_inputs(positions, hidden.dtype)
        slots, table, batch = self._qsa_inputs(batch, phases)
        sp = None
        if self.cfg.sequence_parallel_enabled:
            sp = get_execution_context(SpMetadata)
            self.layers[0].mlp.validate_sp(sp, device=hidden.device)
            hidden = sp_shard(hidden, sp)
        residual = hidden.repeat(1, self.streams)
        for i, layer in enumerate(self.layers):
            wait_for_layer_load(i)
            residual = layer(residual, input_ids, phases, ctx.caches[i], batch, slots, table, sp)
            record_layer_event(i)
        if sp is not None:
            residual = sp_all_gather(residual, sp)
        return self._finalize_hidden_states(residual)


class Qwen4MtpModel(Qwen4MoeModel):
    """One checkpoint-trained decoder consuming all target residual streams."""

    is_mtp_draft = True

    def __init__(self, config: dict, text: dict, dtype: torch.dtype, device: torch.device) -> None:
        mtp = text["mtp"]
        if mtp["layer_types"] != ["full_attention"] or mtp["mtp_use_hidden_state_from_layer"] is not None:
            raise ValueError("unsupported Qwen4 MTP layer layout")
        draft_text = {
            **text,
            "ple_layer_ids": [],
            "rope_parameters": {**text["rope_parameters"], "rope_theta": mtp["rope_theta"]},
        }
        draft_config = {**config, "n_layers": 1, "num_hidden_layers": 1, "layer_types": mtp["layer_types"]}
        super().__init__(draft_config, draft_text, dtype, device)
        h = self.cfg.hidden_size
        self.layers[0].self_attn.draft_rows = {}
        # The drafter uses its own RoPE theta. Bound temporary FP32 storage
        # while tabulating long contexts, and keep only the BF16 rows.
        cache = None
        if self.qsa_phase_rows is not None:
            cache = torch.empty((self.qsa_phase_rows.numel(), self.inv_freq.numel() * 2), dtype=dtype, device=device)
            for positions, output in zip(self.qsa_phase_rows.split(32768), cache.split(32768), strict=True):
                output.copy_(rotary_phases(positions, self.inv_freq, self.sections))
        self.register_buffer("draft_rope_cache", cache, persistent=False)
        with torch.device(device):
            self.fc_hidden = nn.Linear(h, h, bias=False, dtype=dtype)
            self.fc_embedding = nn.Linear(h, h, bias=False, dtype=dtype)
            self.pre_fc_norm_hidden = GroupRMSNorm(h * self.streams, h * self.streams, self.cfg.rms_norm_eps).to(dtype)
            self.pre_fc_norm_embedding = GroupRMSNorm(h, h, self.cfg.rms_norm_eps).to(dtype)

    def _rotary_inputs(self, positions: torch.Tensor, dtype: torch.dtype) -> torch.Tensor | QsaRotaryInputs:
        if self.draft_rope_cache is None or positions.ndim != 1:
            return super()._rotary_inputs(positions, dtype)
        phases = self.draft_rope_cache.index_select(0, positions)
        return QsaRotaryInputs(phases, self.qsa_phase_rows[: positions.numel()])

    def _project_draft(self, input_ids: torch.Tensor, input_embedding: torch.Tensor | None) -> torch.Tensor:
        embedded = self.embed_tokens(input_ids)
        if input_embedding is None:
            input_embedding = torch.zeros_like(embedded).repeat(1, self.streams)
        carried = self.pre_fc_norm_hidden(input_embedding).unflatten(-1, (self.streams, self.cfg.hidden_size))
        return (self.fc_hidden(carried) + self.fc_embedding(self.pre_fc_norm_embedding(embedded))[:, None]).flatten(1)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        cache = get_execution_context(Qwen4Inputs).caches[0]
        batch = get_execution_context(Qwen4Batch)
        if not batch.counts:
            return self._forward_dummy(input_ids)
        residual = self._project_draft(input_ids, input_embedding)
        phases = self._rotary_inputs(positions, residual.dtype)
        layer = self.layers[0]
        slots, table, batch = self._qsa_inputs(batch, phases)
        residual = layer(residual, input_ids, phases, cache, batch, slots, table)
        return self._finalize_hidden_states(residual)


def _build_language_model(config: dict, *, draft: bool = False) -> tuple[Qwen4MoeModel, ColumnParallelLinear]:
    text = load_text_config(config)
    config["text_config"] = text
    device = torch.device(config["device"])
    if device.type not in ("npu", "privateuseone"):
        raise NotImplementedError("Qwen4 MoE serving requires the NPU backend")
    if not has_qsa_gbsa():
        raise RuntimeError(
            "Qwen4 requires GenericBlockSparseAttention and its metadata operator. "
            "On CANN 9.1, install the Qwen4 xllm-ops backport (cann_ops_transformer_qwen4)."
        )
    dtype = PyModelBase.resolve_dtype(config.get("dtype") or text.get("dtype"))
    model = (Qwen4MtpModel if draft else Qwen4MoeModel)(config, text, dtype, device)
    cfg = model.cfg
    config["sequence_parallel_enabled"] = cfg.sequence_parallel_enabled
    config.setdefault("max_position_embeddings", cfg.max_position_embeddings)
    head = ColumnParallelLinear(
        cfg.hidden_size, cfg.vocab_size // cfg.tp_size, cfg.tp_size, gather_output=True, dtype=dtype, device=device
    )
    return model, head


def _load_language_weights(
    model: Qwen4MoeModel,
    head: nn.Module,
    state_dicts: list,
) -> None:
    cfg = model.cfg
    tp_rank, tp_size = cfg.tp_rank, cfg.tp_size
    ctx = ParallelLoadContext.from_config(cfg, tp_rank, tp_size)
    root = ScopedWeightLoader(state_dicts)
    body = root.with_prefix("model.language_model.")
    body.load_tensor(model.embed_tokens.weight, "embed_tokens.weight", dim=1, rank=tp_rank, world_size=tp_size)
    if isinstance(model, Qwen4MtpModel):
        body = root.with_prefix("mtp.")
        for name in ("fc_embedding", "fc_hidden", "pre_fc_norm_embedding", "pre_fc_norm_hidden"):
            body.load_tensor(getattr(model, name).weight, f"{name}.weight")
        model.pre_fc_norm_hidden.prepare_scale()
        model.pre_fc_norm_embedding.prepare_scale()
    for i, layer in enumerate(model.layers):
        layer.load_weights(body.with_prefix(f"layers.{i}."), ctx)
        if head.weight.device.type == "npu" and head.weight.dtype == torch.bfloat16:
            layer.mlp.prepare_weights_nz(pack_shared_gate=model.is_mtp_draft)
    for name, param in model.hyper_connection_mixer.named_parameters():
        body.load_tensor(param, f"hyper_connection_mixer.{name}")
    model.hyper_connection_mixer.refresh_gamma_buffer()
    root.load_tensor(head.weight, "lm_head.weight", dim=0, rank=tp_rank, world_size=tp_size)
    if head.weight.device.type == "npu" and head.weight.dtype == torch.bfloat16:
        head.weight.data = prepare_weights_nz(head.weight.data)


class Qwen4MoeForCausalLM(Qwen4Stage, PyModelBase):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.model, self.lm_head = _build_language_model(config)

    def tp_greedy_tokens(self, hidden: torch.Tensor) -> torch.Tensor:
        from xllm.python_v2.platforms.npu.ops.triton.distributed_argmax import tp_argmax

        head = self.lm_head
        local_logits = torch.nn.functional.linear(hidden, head.weight, head.bias)
        return tp_argmax(local_logits, head.tp_size)

    def load_weights(self, state_dicts: list) -> None:
        _load_language_weights(self.model, self.lm_head, state_dicts)


class Qwen4MtpForCausalLM(Qwen4MoeForCausalLM):
    def __init__(self, config: dict) -> None:
        PyModelBase.__init__(self)
        self.model, self.lm_head = _build_language_model(config, draft=True)

    def share_lm_head(self, target_model: PyModelBase) -> None:
        if self.lm_head is None:
            self.lm_head = target_model.get_lm_head()

    def share_embed_tokens(self, target_model: PyModelBase) -> None:
        if self.get_token_embedding() is None and (embed_tokens := target_model.get_token_embedding()) is not None:
            self.model.embed_tokens = embed_tokens


class Qwen4MoeForConditionalGeneration(Qwen4VisionMixin, Qwen4MoeForCausalLM):
    supports_multimodal_embeddings = True
    cache_multimodal_embeddings = True

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.text_cfg = self.cfg = self.model.cfg
        self.vision_cfg = _vision_config_from_dict(config.get("vision_config", config))
        self.dtype = self.lm_head.weight.dtype
        self.device = self.lm_head.weight.device
        self.vision_model = Qwen3VLVisionTransformer(self.vision_cfg, dtype=self.dtype, device=self.device)

    def load_weights(self, state_dicts: list) -> None:
        super().load_weights(state_dicts)
        self._load_vision_weights(ScopedWeightLoader(state_dicts, src_prefixes=("model.visual.",)))
