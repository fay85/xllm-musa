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

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.forward_context import (
    get_execution_context,
    record_layer_event,
    wait_for_layer_load,
)
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import ModelOutput as V2ModelOutput
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.decode_capacity import decode_request_limits
from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import (
    GdnMetadata,
    InplaceVerifyGdnMetadataBuilder,
)
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.musa.execution_metadatas.pcp_metadata import PcpMetadata
from xllm.python_v2.platforms.musa.execution_metadatas.planned_paged_attention_metadata import (
    PlannedPagedAttentionMetadata,
)
from xllm.python_v2.platforms.musa.models.base import PyModelBase, lookup_state_tensor
from xllm.python_v2.platforms.musa.ops.activation import silu_and_mul
from xllm.python_v2.platforms.musa.ops.attention.fa3 import PagedFA3Kernel
from xllm.python_v2.platforms.musa.ops.attention.fa3_fp8_gate_quant import (
    can_use_fa3_fp8_gate_quant,
    fa3_fp8_contig_gqa6_gate_quant,
)
from xllm.python_v2.platforms.musa.ops.attention.gdn import Qwen3_5GatedDeltaNet
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.ops.distributed.all_reduce_norm import (
    MusaAllReduceNorm,
    get_tp_all_reduce_norm,
    tp_communicator_rows,
)
from xllm.python_v2.platforms.musa.ops.distributed.pcp_exchange import PcpExchange
from xllm.python_v2.platforms.musa.ops.embedding import HiddenParallelEmbedding
from xllm.python_v2.platforms.musa.ops.fp8_linear import (
    MusaFP8ColumnParallelLinear,
    MusaFP8RowParallelLinear,
    MusaMixedGDNProjection,
    reserve_fp8_weight_storage,
)
from xllm.python_v2.platforms.musa.ops.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
    prepare_column_parallel_weight,
)
from xllm.python_v2.platforms.musa.ops.normalization import GemmaRMSNorm
from xllm.python_v2.platforms.musa.ops.qwen4_moe import Qwen4MoE
from xllm.python_v2.platforms.musa.ops.rotary import PartialRotaryEmbedding
from xllm.python_v2.utils.utils import derive_layer_types, merge_text_config

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict

    from xllm.python_v2.model_executor.runner import RunnerConfig


def _resolve_language_model_root(state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict]) -> str | None:
    return next(
        (
            prefix
            for prefix in ("model.language_model.", "language_model.model.", "model.", "")
            if lookup_state_tensor(state_dicts, prefix + "norm.weight") is not None
        ),
        None,
    )


def _reorder_q_gate_rows(tensor: torch.Tensor, num_heads: int, block_rows: int) -> torch.Tensor:
    """Reorder HuggingFace interleaved [q0, g0, q1, g1, ...] to grouped [Q | G]."""
    expected = 2 * num_heads * block_rows
    if tensor.shape[0] != expected:
        raise ValueError(f"Expected {expected} rows for grouped Q/gate reorder, got {tensor.shape[0]}")
    return tensor.view(num_heads, 2, block_rows, *tensor.shape[1:]).transpose(0, 1).reshape(expected, *tensor.shape[1:])


def _load_fp8_shard(
    weight: torch.Tensor,
    scales: torch.Tensor,
    dim: int,
    rank: int,
    world_size: int,
    *,
    row_splits: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shard weight and its 128x128 scales together, optionally splitting packed QKV first."""
    if world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError("Invalid FP8 checkpoint shard topology")
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
        raise ValueError("expected an E4M3 FP8 matrix")
    if any(size % 128 for size in weight.shape) or tuple(scales.shape) != tuple(size // 128 for size in weight.shape):
        raise ValueError("expected aligned 128x128 weight blocks and matching scales")
    if scales.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("expected BF16 or FP32 block scales")
    splits = tuple(row_splits) if row_splits is not None else (weight.shape[0],)
    if sum(splits) != weight.shape[0] or any(size % 128 for size in splits):
        raise ValueError("packed projection boundaries must align to 128 rows")
    weights, block_scales = [], []
    for part, scale_part in zip(weight.split(splits, 0), scales.split([size // 128 for size in splits], 0)):
        if part.shape[dim] % (128 * world_size):
            raise ValueError("TP/CP shard boundaries must align to 128 elements")
        weights.append(part.narrow(dim, rank * (part.shape[dim] // world_size), part.shape[dim] // world_size))
        block_scales.append(
            scale_part.narrow(dim, rank * (scale_part.shape[dim] // world_size), scale_part.shape[dim] // world_size)
        )
    return torch.cat(weights, 0), torch.cat(block_scales, 0)


@dataclass(frozen=True)
class Qwen3_5Config:
    hidden_size: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    layer_types: tuple[str, ...]
    rms_norm_eps: float = 1e-06
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 0.25
    rope_scaling_mrope_section: tuple[int, ...] = ()
    rope_scaling_mrope_interleaved: bool = False
    max_position_embeddings: int = 262144
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    attention_bias: bool = False
    attn_output_gate: bool = True
    tie_word_embeddings: bool = False
    tp_size: int = 1
    tp_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    cp_size: int = 1
    cp_rank: int = 0
    instance_role: str = "DEFAULT"
    enable_prefix_cache: bool = False
    layers_to_capture: tuple[int, ...] = ()
    jev_prompt_attention: str = "causal"
    weight_quant_method: str = ""
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    fp8: bool = False
    num_speculative_tokens: int = 0
    max_seqs_per_batch: int = 0
    max_tokens_per_batch: int = 256

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0

    # Shared with ops/qwen4_projection.py::fused_decode_rows via Qwen4MoE(cfg);
    # replace with an explicit MoE operator config in a follow-up refactor.
    @property
    def decode_capacity(self) -> int:
        width = self.num_speculative_tokens + 1
        _, requests = decode_request_limits(self.max_seqs_per_batch, self.dp_size, self.max_tokens_per_batch, width)
        return requests * width

    @classmethod
    def from_dict(cls, config: Mapping[str, object]) -> Qwen3_5Config:
        d = merge_text_config(config)
        num_experts = int(d.get("num_experts", d.get("n_routed_experts", 0)))
        # Reused Qwen4MoE replicates experts and shards only intermediate width across TP (no EP dispatch/combine).
        if num_experts > 0:
            if int(d.get("ep_size", 1)) != 1:
                raise NotImplementedError("MUSA python_v2 Qwen3.5 MoE requires EP1")
            sparse_step = d.get("decoder_sparse_step")
            norm_topk = d.get("norm_topk_prob")
            if (
                (sparse_step is not None and int(sparse_step) != 1)
                or bool(d.get("mlp_only_layers"))
                or (norm_topk is not None and not bool(norm_topk))
            ):
                raise NotImplementedError("MUSA python_v2 Qwen3.5 MoE requires all-layer MoE and norm_topk_prob=True")
        cp_size = int(d.get("cp_size", 1))
        if cp_size not in (1, 2):
            raise NotImplementedError("MUSA python_v2 Qwen3.5 supports cp_size 1 or 2 only")
        if any(int(d.get(name, 1)) != 1 for name in ("kv_split_size", "layerwise_split_size", "pp_size")):
            raise NotImplementedError("MUSA python_v2 Qwen3.5 requires replicated KV and no PP")
        quantization = d.get("quantization_config") or {}
        if not isinstance(quantization, Mapping):
            raise TypeError("quantization_config must be an object")
        quant_method = str(
            d.get("weight_quant_method") or d.get("quant_method") or quantization.get("quant_method", "")
        )
        if quant_method not in ("", "fp8"):
            raise NotImplementedError("MUSA python_v2 Qwen3.5 supports BF16 or block-scaled FP8 weights")
        if quant_method == "fp8" and tuple(quantization.get("weight_block_size", (128, 128))) != (128, 128):
            raise NotImplementedError("MUSA Qwen3.5 FP8 requires 128x128 weight blocks")
        if bool(d.get("enable_eplb", False)) or bool(d.get("enable_mega_moe", False)):
            raise NotImplementedError("MUSA python_v2 Qwen3.5 does not support EPLB or MegaMoE")
        layers = int(d.get("n_layers", d.get("num_hidden_layers", 0)))
        kinds = derive_layer_types(d)
        parameters = d.get("rope_parameters") or {}
        scaling = d.get("rope_scaling")
        if not isinstance(parameters, Mapping):
            raise TypeError("rope_parameters must be an object")
        scaling = scaling if isinstance(scaling, Mapping) else {}
        tp, dp = (int(d.get("tp_size", 1)), int(d.get("dp_size", 1)))
        hidden = int(d.get("hidden_size", 0))
        heads = int(d.get("n_heads", d.get("num_attention_heads", 0)))
        cfg = cls(
            hidden_size=hidden,
            n_layers=layers,
            n_heads=heads,
            n_kv_heads=int(d.get("n_kv_heads", d.get("num_key_value_heads", 0))),
            head_dim=int(d.get("head_dim", hidden // max(heads, 1))),
            intermediate_size=int(d.get("intermediate_size", 0)),
            vocab_size=int(d.get("vocab_size", 248320)),
            layer_types=kinds,
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-06)),
            rope_theta=float(d.get("rope_theta", parameters.get("rope_theta", 10000000.0))),
            partial_rotary_factor=float(d.get("partial_rotary_factor", parameters.get("partial_rotary_factor", 0.25))),
            rope_scaling_mrope_section=tuple(
                d.get("rope_scaling_mrope_section", parameters.get("mrope_section", scaling.get("mrope_section", ())))
            ),
            rope_scaling_mrope_interleaved=bool(
                d.get(
                    "rope_scaling_mrope_interleaved",
                    parameters.get("mrope_interleaved", scaling.get("mrope_interleaved", False)),
                )
            ),
            max_position_embeddings=int(d.get("max_position_embeddings", 262144)),
            linear_conv_kernel_dim=int(d.get("linear_conv_kernel_dim", 4)),
            linear_key_head_dim=int(d.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(d.get("linear_value_head_dim", 128)),
            linear_num_key_heads=int(d.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(d.get("linear_num_value_heads", 32)),
            attention_bias=bool(d.get("attention_bias", False)),
            attn_output_gate=bool(d.get("attn_output_gate", True)),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", False)),
            tp_size=tp,
            tp_rank=int(d.get("tp_rank", 0)),
            dp_size=dp,
            dp_rank=int(d.get("dp_rank", 0)),
            cp_size=cp_size,
            cp_rank=int(d.get("cp_rank", 0)),
            instance_role=str(d.get("instance_role", "DEFAULT")),
            enable_prefix_cache=bool(d.get("enable_prefix_cache", False)),
            layers_to_capture=tuple(d.get("layers_to_capture", ())),
            jev_prompt_attention=str(d.get("jev_prompt_attention", "causal")),
            weight_quant_method=quant_method,
            num_experts=num_experts,
            num_experts_per_tok=int(d.get("num_experts_per_tok", 0)),
            moe_intermediate_size=int(d.get("moe_intermediate_size", 0)),
            shared_expert_intermediate_size=int(d.get("shared_expert_intermediate_size", 0)),
            fp8=quant_method == "fp8",
            num_speculative_tokens=0 if d.get("num_speculative_tokens") is None else int(d["num_speculative_tokens"]),
            max_seqs_per_batch=0 if d.get("max_seqs_per_batch") is None else int(d["max_seqs_per_batch"]),
            max_tokens_per_batch=256 if d.get("max_tokens_per_batch") is None else int(d["max_tokens_per_batch"]),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if min(self.hidden_size, self.n_layers, self.n_heads, self.n_kv_heads, self.head_dim, self.vocab_size) <= 0:
            raise ValueError("Invalid Qwen3.5 model dimensions")
        if min(self.num_speculative_tokens, self.max_seqs_per_batch, self.max_tokens_per_batch) < 0:
            raise ValueError("Invalid Qwen3.5 batch or speculative token limits")
        if (
            self.tp_size <= 0
            or self.dp_size <= 0
            or self.cp_size not in (1, 2)
            or (not 0 <= self.tp_rank < self.tp_size)
            or (not 0 <= self.dp_rank < self.dp_size)
            or (not 0 <= self.cp_rank < self.cp_size)
        ):
            raise ValueError("Invalid Qwen3.5 TP/DP/CP topology")
        if len(self.layer_types) != self.n_layers or any(
            kind not in ("full_attention", "linear_attention") for kind in self.layer_types
        ):
            raise ValueError("Invalid Qwen3.5 layer layout")
        if self.jev_prompt_attention not in ("causal", "bidirectional"):
            raise ValueError("Invalid Qwen3.5 sparse step or attention mode")
        for count in (
            self.hidden_size,
            self.n_heads,
            self.linear_num_key_heads,
            self.linear_num_value_heads,
            self.vocab_size,
        ):
            if count % self.tp_size:
                raise ValueError("Qwen3.5 hidden size, heads and vocabulary must divide TP size")
        if (
            min(
                self.linear_num_key_heads,
                self.linear_num_value_heads,
                self.linear_key_head_dim,
                self.linear_value_head_dim,
            )
            <= 0
            or self.linear_num_value_heads % self.linear_num_key_heads
        ):
            raise ValueError("GDN requires positive dimensions and an integral value-to-key head ratio")
        if (
            self.n_heads % self.n_kv_heads
            or (self.n_kv_heads >= self.tp_size and self.n_kv_heads % self.tp_size)
            or (self.n_kv_heads < self.tp_size and self.tp_size % self.n_kv_heads)
        ):
            raise ValueError("Invalid Qwen3.5 GQA topology")
        if len(self.rope_scaling_mrope_section) not in (0, 3):
            raise ValueError("mRoPE requires three axis sections")
        rotary = int(self.head_dim * self.partial_rotary_factor)
        if rotary <= 0 or rotary % 2 or rotary > self.head_dim:
            raise ValueError("Invalid Qwen3.5 partial rotary dimension")
        if self.rope_scaling_mrope_section and (
            min(self.rope_scaling_mrope_section) < 0 or sum(self.rope_scaling_mrope_section) != rotary // 2
        ):
            raise ValueError("mRoPE sections must cover the half rotary dimension")
        if len(set(self.layers_to_capture)) != len(self.layers_to_capture) or any(
            i < 0 or i >= self.n_layers for i in self.layers_to_capture
        ):
            raise ValueError("Invalid auxiliary hidden capture layer")
        if self.is_moe:
            if (
                min(
                    self.num_experts,
                    self.num_experts_per_tok,
                    self.moe_intermediate_size,
                    self.shared_expert_intermediate_size,
                )
                <= 0
                or self.num_experts_per_tok > self.num_experts
                or self.moe_intermediate_size % self.tp_size
                or self.shared_expert_intermediate_size % self.tp_size
            ):
                raise ValueError("Invalid MoE MLP intermediate geometry")
            # Block-scaled FP8 (128x128 enforced in from_dict) requires each TP-sharded expert matrix to align to 128.
            if self.fp8:
                if self.hidden_size % 128 or self.moe_intermediate_size % (128 * self.tp_size):
                    raise ValueError("MUSA FP8 MoE requires aligned 128x128 expert blocks")
                if self.num_experts_per_tok > 16:
                    raise ValueError("MUSA FP8 MoE requires num_experts_per_tok <= 16")
        elif self.intermediate_size <= 0 or self.intermediate_size % self.tp_size:
            raise ValueError("Invalid dense MLP intermediate geometry")

    def head_split(self) -> tuple[int, int]:
        return (self.n_heads // self.tp_size, max(1, self.n_kv_heads // self.tp_size))


class Qwen3_5MLP(nn.Module):
    def __init__(self, cfg: Qwen3_5Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        hidden, intermediate, tp = cfg.hidden_size, cfg.intermediate_size, cfg.tp_size
        self.tp_size = tp
        local = intermediate // tp
        self.gate_up_proj = ColumnParallelLinear(hidden, 2 * local, tp, dtype=dtype, device=device, avoid_m1_gemv=True)
        self.down_proj = RowParallelLinear(local, hidden, tp, dtype=dtype, device=device, avoid_m1_gemv=True)
        if cfg.weight_quant_method == "fp8":
            reserve_fp8_weight_storage(self.gate_up_proj)
            reserve_fp8_weight_storage(self.down_proj)

    def forward(self, hidden: torch.Tensor, *, output: torch.Tensor | None = None) -> torch.Tensor:
        gate_up = self.gate_up_proj(hidden)
        return self._forward_down(gate_up, output=output)

    def forward_quantized(
        self, quantized: torch.Tensor, scales: torch.Tensor, *, output: torch.Tensor | None = None
    ) -> torch.Tensor:
        gate_up = self.gate_up_proj.forward_quantized(quantized, scales)
        return self._forward_down(gate_up, output=output)

    def _forward_down(self, gate_up: torch.Tensor, *, output: torch.Tensor | None = None) -> torch.Tensor:
        if isinstance(self.down_proj, MusaFP8RowParallelLinear):
            from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import quantize_swiglu_fp8

            return self.down_proj.forward_quantized(*quantize_swiglu_fp8(gate_up), output=output)
        return self.down_proj(silu_and_mul(gate_up), output=output)


class Qwen3_5Attention(nn.Module):
    input_projection = ColumnParallelLinear
    output_projection = RowParallelLinear

    def __init__(
        self,
        cfg: Qwen3_5Config,
        layer_id: int,
        dtype: torch.dtype,
        device: torch.device,
        rotary: PartialRotaryEmbedding,
    ) -> None:
        super().__init__()
        self.cfg, self.layer_id, self.rotary = cfg, layer_id, rotary
        self.num_heads, self.num_kv_heads = cfg.head_split()
        self.head_dim = cfg.head_dim
        self.q_size, self.kv_size = self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim
        self.scale, self.causal = self.head_dim**-0.5, cfg.jev_prompt_attention == "causal"
        multiplier = 2 if cfg.attn_output_gate else 1
        self.qkv_proj = self.input_projection(
            cfg.hidden_size,
            multiplier * self.q_size + 2 * self.kv_size,
            cfg.tp_size,
            bias=cfg.attention_bias,
            dtype=dtype,
            device=device,
            avoid_m1_gemv=True,
        )
        self.o_proj = self.output_projection(
            self.q_size, cfg.hidden_size, cfg.tp_size, bias=cfg.attention_bias, dtype=dtype, device=device
        )
        if cfg.weight_quant_method == "fp8":
            reserve_fp8_weight_storage(self.qkv_proj)
            reserve_fp8_weight_storage(self.o_proj)
        self.q_norm, self.k_norm = (
            GemmaRMSNorm(self.head_dim, cfg.rms_norm_eps, dtype=dtype, device=device) for _ in range(2)
        )
        self.attn = PagedFA3Kernel()

    def _split_grouped_qkv(
        self, qkv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        if self.cfg.attn_output_gate:
            q, gate, k, v = qkv.split((self.q_size, self.q_size, self.kv_size, self.kv_size), dim=-1)
        else:
            q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
            gate = None
        return q.view(-1, self.num_heads, self.head_dim), gate, k.view(-1, self.num_kv_heads, self.head_dim), v

    def _resolve_layer_kv_cache(
        self, metadata: PagedAttentionMetadata | PlannedPagedAttentionMetadata | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if metadata is None:
            return None, None
        if isinstance(metadata.caches, Mapping):
            cache_pair = metadata.caches.get(self.layer_id)
            return cache_pair if cache_pair is not None else (None, None)
        if self.layer_id < len(metadata.caches):
            return metadata.caches[self.layer_id]
        return None, None

    def _can_use_fp8_kv_path(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        metadata: PagedAttentionMetadata | PlannedPagedAttentionMetadata | None,
        key_cache: torch.Tensor | None,
        value_cache: torch.Tensor | None,
        can_musa_fused: bool,
    ) -> bool:
        cos_sin = self.rotary.cos_sin_cache
        return (
            can_musa_fused
            and metadata is not None
            and key_cache is not None
            and value_cache is not None
            and key_cache.device == qkv.device
            and value_cache.device == qkv.device
            and metadata.slot_mapping.device == qkv.device
            and positions.device == qkv.device
            and key_cache.dtype == torch.float8_e4m3fn
            and value_cache.dtype == torch.float8_e4m3fn
            and key_cache.is_contiguous()
            and value_cache.is_contiguous()
            and qkv.data_ptr() % 16 == 0
            and key_cache.data_ptr() % 16 == 0
            and value_cache.data_ptr() % 16 == 0
            and self.q_norm.weight.dtype == torch.bfloat16
            and self.k_norm.weight.dtype == torch.bfloat16
            and self.q_norm.weight.shape == (self.head_dim,)
            and self.k_norm.weight.shape == (self.head_dim,)
            and (not self.q_norm.weight.is_contiguous() or self.q_norm.weight.data_ptr() % 16 == 0)
            and (not self.k_norm.weight.is_contiguous() or self.k_norm.weight.data_ptr() % 16 == 0)
            and cos_sin.ndim == 2
            and cos_sin.shape[1] == self.rotary.rotary_dim
            and (cos_sin.dtype != torch.bfloat16 or not cos_sin.is_contiguous() or cos_sin.data_ptr() % 16 == 0)
            and self.head_dim in (128, 256)
            and 0 < self.rotary.rotary_dim <= self.head_dim
            and self.rotary.rotary_dim % 2 == 0
            and (self.rotary.rotary_dim // 2) % (self.head_dim // 32) == 0
            and (
                positions.ndim == 1
                or (positions.ndim == 2 and positions.shape[0] == 3 and len(self.cfg.rope_scaling_mrope_section) == 3)
            )
            and positions.is_contiguous()
            and metadata.slot_mapping.is_contiguous()
            and metadata.slot_mapping.numel() >= qkv.shape[0]
        )

    def _can_use_contiguous_fp8_prefill(
        self,
        metadata: PagedAttentionMetadata | PlannedPagedAttentionMetadata,
        key_cache: torch.Tensor,
        gate: torch.Tensor | None,
    ) -> bool:
        return (
            metadata.is_prefill
            and not metadata.is_graph
            and type(metadata) is PagedAttentionMetadata
            and key_cache.ndim == 4
            and key_cache.shape[1] > 0
            and (128 % key_cache.shape[1] == 0 or key_cache.shape[1] % 128 == 0)
            and metadata.block_table is not None
            and metadata.block_table.ndim == 2
            and metadata.block_table.dtype == torch.int32
            and metadata.block_table.device == key_cache.device
            and metadata.block_table.shape[0] == 1
            and metadata.block_table.shape[1] <= key_cache.shape[0]
            and metadata.kv_seq_lens is not None
            and metadata.kv_seq_lens.dtype == torch.int32
            and metadata.kv_seq_lens.device == key_cache.device
            and metadata.kv_seq_lens.numel() >= 1
            and gate is not None
            and isinstance(self.o_proj, MusaFP8RowParallelLinear)
            and can_use_fa3_fp8_gate_quant(self.num_heads, self.num_kv_heads, self.head_dim, causal=self.causal)
        )

    def _run_fp8_kv_qk_rope(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        metadata: PagedAttentionMetadata | PlannedPagedAttentionMetadata,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        k_head_offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        mrope_section = list(cfg.rope_scaling_mrope_section) if positions.ndim == 2 else []
        q_fp8, kv_fp8_packed = torch.ops.xllm_ops.fused_qk_norm_partial_mrope_fp8(
            qkv,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.rotary.rotary_dim,
            cfg.rms_norm_eps,
            self.q_norm.weight,
            self.k_norm.weight,
            self.rotary.cos_sin_cache,
            positions,
            k_head_offset,
            mrope_section,
            cfg.rope_scaling_mrope_interleaved,
            key_cache,
            value_cache,
            metadata.slot_mapping,
        )
        return q_fp8.view(-1, self.num_heads, self.head_dim), kv_fp8_packed

    def _prepare_bf16_qkv(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        metadata: PagedAttentionMetadata | PlannedPagedAttentionMetadata | None,
        key_cache: torch.Tensor | None,
        value_cache: torch.Tensor | None,
        k_head_offset: int,
        can_musa_fused: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, bool]:
        cfg = self.cfg
        # Path B1: 1D positions BF16 native fused QK-norm + RoPE + paged cache write.
        if (
            can_musa_fused
            and positions.ndim == 1
            and positions.is_contiguous()
            and self.head_dim in (64, 128, 256)
            and self.rotary.cos_sin_cache.shape[1] == self.rotary.rotary_dim
            and metadata is not None
            and key_cache is not None
            and value_cache is not None
            and key_cache.dtype == qkv.dtype
            and value_cache.dtype == qkv.dtype
            and key_cache.is_contiguous()
            and value_cache.is_contiguous()
            and key_cache.data_ptr() % 16 == 0
            and value_cache.data_ptr() % 16 == 0
            and metadata.slot_mapping.dtype == torch.int32
            and metadata.slot_mapping.is_contiguous()
            and metadata.slot_mapping.numel() >= qkv.shape[0]
        ):
            torch.ops.xllm_ops.fused_qk_norm_rope_with_cache(
                qkv,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                cfg.rms_norm_eps,
                self.q_norm.weight,
                self.k_norm.weight,
                self.rotary.cos_sin_cache,
                False,
                positions,
                k_head_offset,
                key_cache,
                value_cache,
                metadata.slot_mapping,
            )
            q, gate, k, v = self._split_grouped_qkv(qkv)
            return q, gate, k, v, True

        # Path B2: 2D mRoPE positions BF16 native fused QK-norm + partial mRoPE.
        if (
            can_musa_fused
            and positions.ndim == 2
            and self.head_dim in (64, 128, 256)
            and 0 < self.rotary.rotary_dim <= self.head_dim
            and (self.rotary.rotary_dim // 2) % (self.head_dim // 32) == 0
            and len(cfg.rope_scaling_mrope_section) == 3
        ):
            q_out, k_out = torch.ops.xllm_ops.fused_qk_norm_partial_mrope(
                qkv,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.rotary.rotary_dim,
                cfg.rms_norm_eps,
                self.q_norm.weight,
                self.k_norm.weight,
                self.rotary.cos_sin_cache,
                positions,
                k_head_offset,
                list(cfg.rope_scaling_mrope_section),
                cfg.rope_scaling_mrope_interleaved,
            )
            q = q_out.view(-1, self.num_heads, self.head_dim)
            gate = qkv[:, self.q_size : 2 * self.q_size] if cfg.attn_output_gate else None
            k = k_out.view(-1, self.num_kv_heads, self.head_dim)
            v_start = (2 * self.q_size if cfg.attn_output_gate else self.q_size) + self.kv_size
            return q, gate, k, qkv[:, v_start:], False

        fused_tl = (
            qkv.device.type == "musa"
            and self.head_dim == 256
            and self.rotary.rotary_dim == 64
            and qkv.dtype == torch.bfloat16
        )
        if fused_tl:
            from xllm.python_v2.platforms.musa.ops.tilelang.gemma_qk_norm_rope import fused_qk_norm_rope

            fused_qk_norm_rope(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                self.rotary.cos_sin_cache,
                positions,
                self.num_heads,
                self.num_kv_heads,
                cfg.attn_output_gate,
                cfg.rms_norm_eps,
                cfg.rope_scaling_mrope_section,
                cfg.rope_scaling_mrope_interleaved,
            )
        q, gate, k, v = self._split_grouped_qkv(qkv)
        if not fused_tl:
            q, k = self.rotary(positions, self.q_norm(q)), self.rotary(positions, self.k_norm(k))
        return q, gate, k, v, False

    def _project_output(
        self, attn_output: torch.Tensor, gate: torch.Tensor | None, output: torch.Tensor | None
    ) -> torch.Tensor:
        if gate is not None:
            if (
                isinstance(self.o_proj, MusaFP8RowParallelLinear)
                and attn_output.device.type == "musa"
                and attn_output.dtype == torch.bfloat16
                and attn_output.is_contiguous()
                and gate.stride(-1) == 1
                and attn_output.stride(0) % 4 == 0
                and gate.stride(0) % 4 == 0
                and attn_output.shape[-1] % 128 == 0
                and attn_output.data_ptr() % 8 == 0
                and gate.data_ptr() % 8 == 0
            ):
                out_q, out_s = torch.ops.xllm_ops.fused_mul_sigmoid_gate_quant_fp8(attn_output, gate)
                return self.o_proj.forward_quantized(out_q, out_s, output=output)
            if (
                attn_output.device.type == "musa"
                and attn_output.dtype == torch.bfloat16
                and gate.dtype == torch.bfloat16
                and self.head_dim % 8 == 0
                and hasattr(torch.ops.xllm_ops, "qwen4_mul_sigmoid_gate")
            ):
                attn_output = torch.ops.xllm_ops.qwen4_mul_sigmoid_gate(
                    attn_output.view(-1, self.num_heads, self.head_dim),
                    gate.view(-1, self.num_heads, self.head_dim),
                )
            else:
                gated = attn_output.view(-1, self.num_heads, self.head_dim) * torch.sigmoid(
                    gate.view(-1, self.num_heads, self.head_dim)
                )
                attn_output = gated.reshape(-1, self.q_size)
        return self.o_proj(attn_output, output=output)

    def forward(
        self,
        positions: torch.Tensor,
        hidden: torch.Tensor,
        *,
        quantized_input: tuple[torch.Tensor, torch.Tensor] | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if quantized_input is None:
            qkv = self.qkv_proj(hidden)
        else:
            if not isinstance(self.qkv_proj, MusaFP8ColumnParallelLinear):
                raise ValueError("Quantized attention input requires an FP8 QKV projection")
            qkv = self.qkv_proj.forward_quantized(*quantized_input)

        k_head_offset = (2 * self.num_heads) if self.cfg.attn_output_gate else self.num_heads
        metadata = get_execution_context(PagedAttentionMetadata) or get_execution_context(PlannedPagedAttentionMetadata)
        pcp_exchange = get_execution_context(PcpExchange)
        key_cache, value_cache = self._resolve_layer_kv_cache(metadata)
        if pcp_exchange is not None and key_cache is not None:
            pcp_exchange.expect_prefix_kv(
                self.num_kv_heads,
                self.head_dim,
                qkv.dtype,
                key_cache.dtype,
                qkv.device,
            )
        can_musa_fused = (
            hidden.device.type == "musa" and qkv.dtype == torch.bfloat16 and qkv.is_contiguous() and qkv.shape[0] > 0
        )

        if self._can_use_fp8_kv_path(qkv, positions, metadata, key_cache, value_cache, can_musa_fused):
            if metadata is None or key_cache is None or value_cache is None:
                raise RuntimeError("FP8 KV path requires attention metadata and KV caches")
            gate = qkv[:, self.q_size : 2 * self.q_size] if self.cfg.attn_output_gate else None
            q, kv_fp8_packed = self._run_fp8_kv_qk_rope(qkv, positions, metadata, key_cache, value_cache, k_head_offset)
            if pcp_exchange is not None:
                pcp_exchange.exchange_kv_fp8(
                    kv_fp8_packed,
                    self.num_kv_heads,
                    self.head_dim,
                    key_cache,
                    value_cache,
                    local_kv_written=True,
                )
            if self._can_use_contiguous_fp8_prefill(metadata, key_cache, gate):
                if gate is None:
                    raise RuntimeError("Contiguous FP8 prefill requires attention output gate")
                k_contig, v_contig = torch.ops.xllm_ops.gather_fp8_paged_kv_contiguous(
                    key_cache, value_cache, metadata.block_table, metadata.kv_seq_lens
                )
                out_q, out_s = fa3_fp8_contig_gqa6_gate_quant(
                    q,
                    k_contig,
                    v_contig,
                    metadata.cu_seqlens,
                    metadata.kv_seq_lens,
                    metadata.max_query_len,
                    self.scale,
                    gate,
                )
                return self.o_proj.forward_quantized(out_q, out_s, output=output)
            k, v, kv_cache_written = None, None, True
        else:
            q, gate, k, v, kv_cache_written = self._prepare_bf16_qkv(
                qkv, positions, metadata, key_cache, value_cache, k_head_offset, can_musa_fused
            )
            if pcp_exchange is not None and key_cache is not None and value_cache is not None:
                pcp_exchange.exchange_kv(
                    k,
                    v,
                    self.num_kv_heads,
                    self.head_dim,
                    key_cache,
                    value_cache,
                    local_kv_written=kv_cache_written,
                )
                kv_cache_written = True

        attn_output = self.attn.execute(q, k, v, self, kv_cache_written=kv_cache_written)
        return self._project_output(attn_output, gate, output)


class Qwen3_5DecoderLayer(nn.Module):
    def __init__(
        self,
        cfg: Qwen3_5Config,
        layer_id: int,
        dtype: torch.dtype,
        device: torch.device,
        rotary: PartialRotaryEmbedding,
    ) -> None:
        super().__init__()
        self.layer_id, self.layer_type = layer_id, cfg.layer_types[layer_id]
        self.input_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.post_attention_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        if self.layer_type == "full_attention":
            self.self_attn = Qwen3_5Attention(cfg, layer_id, dtype, device, rotary)
        else:
            self.linear_attn = Qwen3_5GatedDeltaNet(cfg, layer_id, dtype, device)
        self.mlp: Qwen3_5MLP | Qwen4MoE = Qwen4MoE(cfg, dtype, device) if cfg.is_moe else Qwen3_5MLP(cfg, dtype, device)
        self._tp_norm: MusaAllReduceNorm | None = None

    def forward(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        input_is_unreduced: bool = False,
        defer_mlp_reduce: bool = False,
        capture_input_residual_out: torch.Tensor | None = None,
        input_is_prenormed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        wait_for_layer_load(self.layer_id)
        projection = self.self_attn.qkv_proj if self.layer_type == "full_attention" else self.linear_attn.in_proj
        fused_input = (
            isinstance(projection, (MusaFP8ColumnParallelLinear, MusaMixedGDNProjection))
            and hidden.device.type == "musa"
            and hidden.dtype == torch.bfloat16
            and hidden.shape[0] > 0
            and 0 < hidden.shape[-1] <= 8192
            and hidden.shape[-1] % 128 == 0
        )
        quantized_input = None
        if input_is_prenormed:
            pass
        elif input_is_unreduced:
            if self._tp_norm is None or residual is None:
                raise RuntimeError("Deferred TP all-reduce requires active tp_norm and residual")
            norm_in = self.input_layernorm
            if fused_input and self._tp_norm.can_fuse(hidden):
                quantized, scales, residual, normalized_hidden = self._tp_norm.forward_quantized(
                    hidden,
                    residual,
                    norm_in.weight,
                    norm_in.eps,
                    keep_hidden=self.layer_type == "linear_attention",
                    skip_end_barrier=True,
                    reuse_scratch=True,
                )
                if normalized_hidden is not None:
                    hidden = normalized_hidden
                quantized_input = quantized, scales
            elif self._tp_norm.can_fuse(hidden):
                hidden, residual = self._tp_norm.forward(
                    hidden, residual, norm_in.weight, norm_in.eps, skip_end_barrier=True
                )
            else:
                distributed.tp_all_reduce(hidden)
                hidden, residual = norm_in(hidden, residual)
            if capture_input_residual_out is not None:
                capture_input_residual_out.copy_(residual)
        elif fused_input:
            quantized, scales, normalized_hidden, residual = self.input_layernorm.forward_quantized(
                hidden, residual, keep_hidden=self.layer_type == "linear_attention"
            )
            if normalized_hidden is not None:
                hidden = normalized_hidden
            quantized_input = quantized, scales
        elif residual is None:
            residual, hidden = hidden, self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)

        output = None if self._tp_norm is None else self._tp_norm.projection_output(hidden.shape[0])
        hidden = (
            self.self_attn(positions, hidden, quantized_input=quantized_input, output=output)
            if self.layer_type == "full_attention"
            else self.linear_attn(hidden, quantized_input=quantized_input, projection_output=output)
        )

        is_moe = isinstance(self.mlp, Qwen4MoE)
        can_defer_mlp = (
            defer_mlp_reduce
            and not is_moe
            and self._tp_norm is not None
            and not self.mlp.down_proj.reduce_results
            and 0 < hidden.shape[0] <= self._tp_norm.max_rows
        )
        mlp_quantized = False
        if self._tp_norm is not None:
            norm = self.post_attention_layernorm
            if (
                self._tp_norm.can_fuse(hidden)
                and hidden.shape[-1] % 128 == 0
                and not is_moe
                and isinstance(self.mlp.gate_up_proj, MusaFP8ColumnParallelLinear)
            ):
                quantized, scales, residual, _ = self._tp_norm.forward_quantized(
                    hidden,
                    residual,
                    norm.weight,
                    norm.eps,
                    skip_end_barrier=can_defer_mlp,
                    reuse_scratch=True,
                )
                mlp_quantized = True
            elif self._tp_norm.can_fuse(hidden):
                hidden, residual = self._tp_norm.forward(
                    hidden, residual, norm.weight, norm.eps, skip_end_barrier=can_defer_mlp
                )
            else:
                distributed.tp_all_reduce(hidden)
                hidden, residual = norm(hidden, residual)
        elif (
            hidden.ndim == 2
            and hidden.shape[0] > 0
            and 0 < hidden.shape[1] <= 8192
            and hidden.shape[1] % 128 == 0
            and hidden.device.type == "musa"
            and hidden.dtype == torch.bfloat16
            and (
                residual is None
                or (residual.shape == hidden.shape and residual.dtype == hidden.dtype and residual.is_contiguous())
            )
            and not is_moe
            and isinstance(self.mlp.gate_up_proj, MusaFP8ColumnParallelLinear)
        ):
            quantized, scales, _, residual = self.post_attention_layernorm.forward_quantized(
                hidden, residual, keep_hidden=False
            )
            mlp_quantized = True
        else:
            hidden, residual = self.post_attention_layernorm(hidden, residual)

        mlp_output = self._tp_norm.projection_output(hidden.shape[0]) if can_defer_mlp else None
        if is_moe:
            out = self.mlp(hidden)
        elif mlp_quantized:
            out = self.mlp.forward_quantized(quantized, scales, output=mlp_output)
        else:
            out = self.mlp(hidden, output=mlp_output)
        if not is_moe and not can_defer_mlp and self._tp_norm is not None and not self.mlp.down_proj.reduce_results:
            distributed.tp_all_reduce(out)
        return out, residual, can_defer_mlp


class Qwen3_5Model(nn.Module):
    _last_pcp_selected_hidden: torch.Tensor | None = None
    _last_pcp_selected_idxes: tuple[int, ...] | None = None
    _last_pcp_output_sharded: bool = False

    def __init__(self, cfg: Qwen3_5Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.dtype, self.device = dtype, device
        self.embed_tokens = HiddenParallelEmbedding(
            cfg.vocab_size, cfg.hidden_size // cfg.tp_size, cfg.tp_size, dtype=dtype, device=device
        )
        self.rotary = PartialRotaryEmbedding(
            cfg.head_dim,
            int(cfg.head_dim * cfg.partial_rotary_factor),
            cfg.max_position_embeddings,
            cfg.rope_theta,
            dtype,
            device,
            mrope_section=cfg.rope_scaling_mrope_section,
            mrope_interleaved=cfg.rope_scaling_mrope_interleaved,
        )
        self.layers = nn.ModuleList(
            Qwen3_5DecoderLayer(cfg, i, dtype, device, self.rotary) for i in range(cfg.n_layers)
        )
        self.norm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self._last_pcp_selected_hidden: torch.Tensor | None = None
        self._last_pcp_selected_idxes: tuple[int, ...] | None = None
        self._last_pcp_output_sharded: bool = False

    def pop_last_pcp_selected_hidden(self) -> torch.Tensor | None:
        selected = getattr(self, "_last_pcp_selected_hidden", None)
        if selected is not None:
            self._last_pcp_selected_hidden = None
        self._last_pcp_selected_idxes = None
        self._last_pcp_output_sharded = False
        return selected

    def pop_last_pcp_selection(self) -> tuple[torch.Tensor | None, tuple[int, ...] | None, bool]:
        selected = getattr(self, "_last_pcp_selected_hidden", None)
        idxes = getattr(self, "_last_pcp_selected_idxes", None)
        sharded = bool(getattr(self, "_last_pcp_output_sharded", False))
        if selected is not None:
            self._last_pcp_selected_hidden = None
        if idxes is not None:
            self._last_pcp_selected_idxes = None
        if sharded:
            self._last_pcp_output_sharded = False
        return selected, idxes, sharded

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
        *,
        pre_sharded_input: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | V2ModelOutput:
        if positions.ndim != 1 and (
            positions.ndim != 2 or positions.shape[0] != 3 or not self.cfg.rope_scaling_mrope_section
        ):
            raise ValueError("Qwen3.5 mRoPE positions require [3, tokens] and three configured sections")
        self._last_pcp_selected_hidden = None
        self._last_pcp_selected_idxes = None
        self._last_pcp_output_sharded = False
        pcp_meta = get_execution_context(PcpMetadata) if self.cfg.cp_size > 1 else None
        pcp_exchange = get_execution_context(PcpExchange) if pcp_meta is not None else None
        if pcp_meta is not None and pcp_exchange is None:
            raise RuntimeError("PcpMetadata requires an active PcpExchange in ForwardContext")
        global_rows = positions.shape[-1]
        if not pre_sharded_input:
            expected_rows = input_ids.shape[0] if input_embedding is None else input_embedding.shape[0]
            if global_rows != expected_rows:
                raise ValueError("Qwen3.5 positions and embeddings must share token rows")
        if input_embedding is not None and input_embedding.ndim != 2:
            raise ValueError("Qwen3.5 embeddings must be rank-2")
        if pcp_meta is None and pre_sharded_input:
            raise RuntimeError("Qwen3.5 received pre-sharded PCP input without an active PcpMetadata")
        if pcp_meta is not None and pcp_exchange is not None:
            if pre_sharded_input:
                if input_embedding is None:
                    raise RuntimeError("Qwen3.5 pre-sharded PCP input requires input_embedding")
                expected_local_rows = pcp_meta.rows_of(pcp_meta.cp_rank)
                if input_embedding.shape[0] != expected_local_rows:
                    raise ValueError(
                        f"Qwen3.5 pre-sharded PCP embedding rows ({input_embedding.shape[0]}) "
                        f"do not match rank {pcp_meta.cp_rank} rows ({expected_local_rows})"
                    )
                hidden = input_embedding
            elif input_embedding is None:
                hidden = self.embed_tokens(pcp_meta.shard_rows(input_ids, dim=0))
            else:
                hidden = pcp_meta.shard_rows(input_embedding, dim=0)
            local_positions = pcp_meta.shard_rows(positions, dim=-1)
            hidden, auxiliary = self._run_layers(hidden, local_positions)
            if pcp_meta.allow_skip_gather and not pcp_meta.is_batch:
                self._last_pcp_output_sharded = True
                if pcp_meta.selected_token_idxes:
                    self._last_pcp_selected_idxes = pcp_meta.selected_token_idxes
                    self._last_pcp_selected_hidden = pcp_exchange.gather_selected_rows(
                        hidden, self._last_pcp_selected_idxes
                    )
                hidden = pcp_exchange.finish_state_only(hidden, defer_sync=pcp_meta.defer_state_sync)
                if auxiliary is not None:
                    auxiliary = pcp_exchange.gather_rows(auxiliary)
                return V2ModelOutput(
                    hidden_states=hidden,
                    aux_hidden_states=auxiliary,
                    hidden_layout=pcp_meta.to_sharded_layout(),
                )
            hidden = pcp_exchange.finish(hidden)
            if auxiliary is not None:
                auxiliary = pcp_exchange.gather_rows(auxiliary)
            return hidden if auxiliary is None else (hidden, auxiliary)

        first_residual = None
        first_layer_prenormed = False
        if (
            input_embedding is None
            and self.cfg.tp_size == 2
            and self.layers
            and input_ids.device.type == "musa"
            and input_ids.ndim == 1
        ):
            layer0 = self.layers[0]
            proj0 = layer0.self_attn.qkv_proj if layer0.layer_type == "full_attention" else layer0.linear_attn.in_proj
            tp_norm0 = layer0._tp_norm
            if (
                tp_norm0 is not None
                and hasattr(tp_norm0, "ipc_embed_all_gather_gemma_rmsnorm")
                and not isinstance(proj0, (MusaFP8ColumnParallelLinear, MusaMixedGDNProjection))
            ):
                fused = tp_norm0.ipc_embed_all_gather_gemma_rmsnorm(
                    input_ids,
                    self.embed_tokens.weight,
                    layer0.input_layernorm.weight,
                    layer0.input_layernorm.eps,
                )
                if fused is not None:
                    hidden, first_residual = fused
                    first_layer_prenormed = True
        if not first_layer_prenormed:
            hidden = self.embed_tokens(input_ids) if input_embedding is None else input_embedding
        hidden, auxiliary = self._run_layers(
            hidden, positions, initial_residual=first_residual, first_layer_prenormed=first_layer_prenormed
        )
        return hidden if auxiliary is None else (hidden, auxiliary)

    def _run_layers(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        *,
        initial_residual: torch.Tensor | None = None,
        first_layer_prenormed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        residual = initial_residual
        captures = {layer: slot for slot, layer in enumerate(self.cfg.layers_to_capture)}
        auxiliary = hidden.new_empty(hidden.shape[0], hidden.shape[1] * len(captures)) if captures else None
        is_unreduced = False
        pending_capture_slot: int | None = None
        for layer_id, layer in enumerate(self.layers):
            capture_dest = None
            if auxiliary is not None and pending_capture_slot is not None:
                h_dim = hidden.shape[1]
                capture_dest = auxiliary[:, pending_capture_slot * h_dim : (pending_capture_slot + 1) * h_dim]
                pending_capture_slot = None
            hidden, residual, is_unreduced = layer(
                hidden,
                residual,
                positions,
                input_is_unreduced=is_unreduced,
                defer_mlp_reduce=True,
                capture_input_residual_out=capture_dest,
                input_is_prenormed=first_layer_prenormed and layer_id == 0,
            )
            record_layer_event(layer_id)
            if auxiliary is not None and layer_id in captures:
                if is_unreduced:
                    pending_capture_slot = captures[layer_id]
                else:
                    h_dim = hidden.shape[1]
                    torch.add(
                        hidden,
                        residual,
                        out=auxiliary[:, captures[layer_id] * h_dim : (captures[layer_id] + 1) * h_dim],
                    )
        if is_unreduced:
            tp_norm = self.layers[-1]._tp_norm if self.layers else None
            if tp_norm is not None and tp_norm.can_fuse(hidden):
                hidden, final_residual = tp_norm.forward(
                    hidden, residual, self.norm.weight, self.norm.eps, skip_end_barrier=False
                )
            else:
                distributed.tp_all_reduce(hidden)
                hidden, final_residual = self.norm(hidden, residual)
            if auxiliary is not None and pending_capture_slot is not None:
                h_dim = hidden.shape[1]
                auxiliary[:, pending_capture_slot * h_dim : (pending_capture_slot + 1) * h_dim].copy_(final_residual)
        else:
            hidden, _ = self.norm(hidden, residual)
        return hidden, auxiliary

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
    ) -> None:
        """Load the Qwen3.5 backbone using its checkpoint and TP layout."""
        rank, world = self.cfg.tp_rank, self.cfg.tp_size

        root = _resolve_language_model_root(state_dicts)
        if root is None:
            raise KeyError("Qwen3.5 checkpoint must contain norm.weight under a supported language-model root")

        def tensor(name: str, shape: tuple[int, ...]) -> torch.Tensor:
            value = lookup_state_tensor(state_dicts, root + name)
            if value is None:
                raise KeyError(f"checkpoint tensor not found: {root}{name}")
            if tuple(value.shape) != shape:
                raise ValueError(f"checkpoint tensor {root}{name} has shape {tuple(value.shape)}, expected {shape}")
            return value

        def copy(parameter: torch.Tensor, value: torch.Tensor, name: str) -> None:
            if parameter.shape != value.shape:
                raise ValueError(
                    f"checkpoint tensor {name} has shape {tuple(value.shape)}, expected {tuple(parameter.shape)}"
                )
            parameter.copy_(value)

        def shard(value: torch.Tensor, dim: int, shard_rank: int = rank, shard_world: int = world) -> torch.Tensor:
            if value.size(dim) % shard_world:
                raise ValueError(f"checkpoint tensor dimension {dim} is not divisible by tp_size")
            width = value.size(dim) // shard_world
            return value.narrow(dim, shard_rank * width, width)

        def fp8(
            name: str,
            shape: tuple[int, int],
            dim: int,
            shard_rank: int = rank,
            shard_world: int = world,
            row_splits: Sequence[int] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            scales_shape = tuple(size // 128 for size in shape)
            return _load_fp8_shard(
                tensor(name, shape),
                tensor(name.removesuffix(".weight") + ".weight_scale_inv", scales_shape),
                dim,
                shard_rank,
                shard_world,
                row_splits=row_splits,
            )

        hidden = self.cfg.hidden_size
        head_dim = self.cfg.head_dim
        q_rows = self.cfg.n_heads * head_dim
        kv_rows = self.cfg.n_kv_heads * head_dim
        kv_rank = rank if self.cfg.n_kv_heads >= world else rank // (world // self.cfg.n_kv_heads)
        kv_world = world if self.cfg.n_kv_heads >= world else self.cfg.n_kv_heads
        embedding = tensor("embed_tokens.weight", (self.cfg.vocab_size, hidden))
        copy(self.embed_tokens.weight, shard(embedding, 1), "embed_tokens.weight")

        for layer_id, layer in enumerate(self.layers):
            prefix = f"layers.{layer_id}."
            copy(
                layer.input_layernorm.weight,
                tensor(prefix + "input_layernorm.weight", (hidden,)),
                prefix + "input_layernorm.weight",
            )
            copy(
                layer.post_attention_layernorm.weight,
                tensor(prefix + "post_attention_layernorm.weight", (hidden,)),
                prefix + "post_attention_layernorm.weight",
            )
            if layer.layer_type == "full_attention":
                self._load_full_attention(
                    layer,
                    prefix + "self_attn.",
                    tensor,
                    copy,
                    shard,
                    q_rows,
                    kv_rows,
                    kv_rank,
                    kv_world,
                    fp8,
                )
            else:
                self._load_gdn(layer, prefix + "linear_attn.", tensor, copy, shard, fp8)
            if isinstance(layer.mlp, Qwen4MoE):
                self._load_moe(layer.mlp, prefix + "mlp.", state_dicts, root, copy, shard)
            else:
                self._load_mlp(layer.mlp, prefix + "mlp.", tensor, copy, shard, fp8)
        copy(self.norm.weight, tensor("norm.weight", (hidden,)), "norm.weight")

    def _load_full_attention(
        self,
        layer: Qwen3_5DecoderLayer,
        prefix: str,
        tensor: Any,
        copy: Any,
        shard: Any,
        q_rows: int,
        kv_rows: int,
        kv_rank: int,
        kv_world: int,
        fp8: Any,
    ) -> None:
        module = layer.self_attn
        q_multiplier = 2 if self.cfg.attn_output_gate else 1
        hidden = self.cfg.hidden_size
        if self.cfg.weight_quant_method == "fp8":
            q_weight, q_scale = fp8(prefix + "q_proj.weight", (q_multiplier * q_rows, hidden), 0)
            if self.cfg.attn_output_gate:
                if self.cfg.head_dim % 128:
                    raise ValueError("Grouped FP8 Q/gate reorder requires head_dim divisible by 128")
                q_weight = _reorder_q_gate_rows(q_weight, module.num_heads, self.cfg.head_dim)
                q_scale = _reorder_q_gate_rows(q_scale, module.num_heads, self.cfg.head_dim // 128)
            module.qkv_proj = MusaFP8ColumnParallelLinear(
                module.qkv_proj,
                [
                    (q_weight, q_scale),
                    fp8(prefix + "k_proj.weight", (kv_rows, hidden), 0, kv_rank, kv_world),
                    fp8(prefix + "v_proj.weight", (kv_rows, hidden), 0, kv_rank, kv_world),
                ],
            )
            module.o_proj = MusaFP8RowParallelLinear(module.o_proj, fp8(prefix + "o_proj.weight", (hidden, q_rows), 1))
        else:
            query = shard(tensor(prefix + "q_proj.weight", (q_multiplier * q_rows, hidden)), 0)
            if self.cfg.attn_output_gate:
                query = _reorder_q_gate_rows(query, module.num_heads, self.cfg.head_dim)
            key = shard(tensor(prefix + "k_proj.weight", (kv_rows, hidden)), 0, kv_rank, kv_world)
            value = shard(tensor(prefix + "v_proj.weight", (kv_rows, hidden)), 0, kv_rank, kv_world)
            copy(module.qkv_proj.weight, torch.cat((query, key, value)), prefix + "qkv_proj.weight")
            copy(
                module.o_proj.weight,
                shard(tensor(prefix + "o_proj.weight", (hidden, q_rows)), 1),
                prefix + "o_proj.weight",
            )
            module.qkv_proj.weight.data = prepare_column_parallel_weight(module.qkv_proj.weight.data)
        if module.qkv_proj.bias is not None:
            q_bias = shard(tensor(prefix + "q_proj.bias", (q_multiplier * q_rows,)), 0)
            if self.cfg.attn_output_gate:
                q_bias = _reorder_q_gate_rows(q_bias, module.num_heads, self.cfg.head_dim)
            k_bias = shard(tensor(prefix + "k_proj.bias", (kv_rows,)), 0, kv_rank, kv_world)
            v_bias = shard(tensor(prefix + "v_proj.bias", (kv_rows,)), 0, kv_rank, kv_world)
            copy(module.qkv_proj.bias, torch.cat((q_bias, k_bias, v_bias)), prefix + "qkv_proj.bias")
        if module.o_proj.bias is not None:
            copy(module.o_proj.bias, tensor(prefix + "o_proj.bias", (hidden,)), prefix + "o_proj.bias")
        copy(module.q_norm.weight, tensor(prefix + "q_norm.weight", (self.cfg.head_dim,)), prefix + "q_norm.weight")
        copy(module.k_norm.weight, tensor(prefix + "k_norm.weight", (self.cfg.head_dim,)), prefix + "k_norm.weight")
        module.o_proj.process_weights_after_loading()

    def _load_gdn(self, layer: Qwen3_5DecoderLayer, prefix: str, tensor: Any, copy: Any, shard: Any, fp8: Any) -> None:
        module = layer.linear_attn
        key_dim = self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim
        value_dim = self.cfg.linear_num_value_heads * self.cfg.linear_value_head_dim
        conv_dim = 2 * key_dim + value_dim
        hidden = self.cfg.hidden_size
        heads = self.cfg.linear_num_value_heads

        def shard_qkv(value: torch.Tensor) -> torch.Tensor:
            return torch.cat([shard(part, 0) for part in value.split((key_dim, key_dim, value_dim), dim=0)])

        if self.cfg.weight_quant_method == "fp8":
            qkv_z = MusaFP8ColumnParallelLinear.from_parts(
                [
                    fp8(prefix + "in_proj_qkv.weight", (conv_dim, hidden), 0, row_splits=(key_dim, key_dim, value_dim)),
                    fp8(prefix + "in_proj_z.weight", (value_dim, hidden), 0),
                ],
                in_features=hidden,
                out_features_per_partition=module.conv_dim + module.value_dim,
                tp_size=self.cfg.tp_size,
                device=self.device,
            )
            ba = ColumnParallelLinear(
                hidden, 2 * module.num_v_heads, self.cfg.tp_size, dtype=self.dtype, device=self.device
            )
            b = shard(tensor(prefix + "in_proj_b.weight", (heads, hidden)), 0)
            a = shard(tensor(prefix + "in_proj_a.weight", (heads, hidden)), 0)
            if b.dtype != torch.bfloat16 or a.dtype != torch.bfloat16:
                raise ValueError("MUSA FP8 GDN requires BF16 B/A gate weights")
            copy(ba.weight, torch.cat((b, a)), prefix + "in_proj_ba.weight")
            module.in_proj = MusaMixedGDNProjection(qkv_z, ba)
            module.out_proj = MusaFP8RowParallelLinear(
                module.out_proj, fp8(prefix + "out_proj.weight", (hidden, value_dim), 1)
            )
        else:
            qkv, z, b, a = module.in_proj.weight.split(module._projection_sizes, dim=0)
            copy(
                qkv, shard_qkv(tensor(prefix + "in_proj_qkv.weight", (conv_dim, hidden))), prefix + "in_proj_qkv.weight"
            )
            for name, parameter, shape in (
                ("in_proj_z", z, (value_dim, hidden)),
                ("in_proj_b", b, (heads, hidden)),
                ("in_proj_a", a, (heads, hidden)),
            ):
                copy(parameter, shard(tensor(prefix + name + ".weight", shape), 0), prefix + name + ".weight")
            copy(
                module.out_proj.weight,
                shard(tensor(prefix + "out_proj.weight", (hidden, value_dim)), 1),
                prefix + "out_proj.weight",
            )
            module.in_proj.weight.data = prepare_column_parallel_weight(module.in_proj.weight.data)
        copy(
            module.conv1d_weight,
            shard_qkv(tensor(prefix + "conv1d.weight", (conv_dim, 1, self.cfg.linear_conv_kernel_dim)).squeeze(1)),
            prefix + "conv1d.weight",
        )
        copy(module.A_log, shard(tensor(prefix + "A_log", (heads,)), 0), prefix + "A_log")
        copy(module.dt_bias, shard(tensor(prefix + "dt_bias", (heads,)), 0), prefix + "dt_bias")
        copy(
            module.norm_weight,
            tensor(prefix + "norm.weight", (self.cfg.linear_value_head_dim,)),
            prefix + "norm.weight",
        )
        module.out_proj.process_weights_after_loading()

    def _load_mlp(self, module: Qwen3_5MLP, prefix: str, tensor: Any, copy: Any, shard: Any, fp8: Any) -> None:
        intermediate, hidden = self.cfg.intermediate_size, self.cfg.hidden_size
        if self.cfg.weight_quant_method == "fp8":
            module.gate_up_proj = MusaFP8ColumnParallelLinear(
                module.gate_up_proj,
                [fp8(prefix + name + ".weight", (intermediate, hidden), 0) for name in ("gate_proj", "up_proj")],
            )
            module.down_proj = MusaFP8RowParallelLinear(
                module.down_proj, fp8(prefix + "down_proj.weight", (hidden, intermediate), 1)
            )
        else:
            gate = shard(tensor(prefix + "gate_proj.weight", (intermediate, hidden)), 0)
            up = shard(tensor(prefix + "up_proj.weight", (intermediate, hidden)), 0)
            copy(module.gate_up_proj.weight, torch.cat((gate, up)), prefix + "gate_up_proj.weight")
            copy(
                module.down_proj.weight,
                shard(tensor(prefix + "down_proj.weight", (hidden, intermediate)), 1),
                prefix + "down_proj.weight",
            )
            module.gate_up_proj.weight.data = prepare_column_parallel_weight(module.gate_up_proj.weight.data)
        module.down_proj.process_weights_after_loading()

    def _load_moe(
        self,
        module: Qwen4MoE,
        prefix: str,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
        root: str,
        copy: Any,
        shard: Any,
    ) -> None:
        hidden = self.cfg.hidden_size
        shared = self.cfg.shared_expert_intermediate_size

        def require(rel_name: str, shape: tuple[int, ...] | None = None) -> torch.Tensor:
            full = root + prefix + rel_name
            value = lookup_state_tensor(state_dicts, full)
            if value is None:
                raise KeyError(f"checkpoint tensor not found: {full}")
            if shape is not None and tuple(value.shape) != shape:
                raise ValueError(f"checkpoint tensor {full} has shape {tuple(value.shape)}, expected {shape}")
            return value

        copy(module.gate.weight, require("gate.weight", (self.cfg.num_experts, hidden)), prefix + "gate.weight")
        copy(
            module.shared_expert_gate.weight,
            require("shared_expert_gate.weight", (1, hidden)),
            prefix + "shared_expert_gate.weight",
        )
        for proj, (rows, cols), axis in (
            ("gate_proj", (shared, hidden), 0),
            ("up_proj", (shared, hidden), 0),
            ("down_proj", (hidden, shared), 1),
        ):
            w = require(f"shared_expert.{proj}.weight", (rows, cols))
            if w.dtype == torch.float8_e4m3fn:
                s = require(f"shared_expert.{proj}.weight_scale_inv", ((rows + 127) // 128, (cols + 127) // 128))
                scales = s.to(torch.float32).repeat_interleave(128, 0).repeat_interleave(128, 1)[:rows, :cols]
                w = (w.to(torch.float32) * scales).to(self.dtype)
            copy(getattr(module.shared_expert, proj).weight, shard(w, axis), prefix + f"shared_expert.{proj}.weight")

        def load_expert(key: str) -> torch.Tensor:
            tensor = require("experts." + key)
            if key.endswith(".weight_scale_inv") and tensor.dtype == torch.bfloat16:
                return tensor.to(torch.float32)
            return tensor

        module.load_experts(load_expert, shard)


class Qwen3_5ForCausalLM(PyModelBase):
    config_class = Qwen3_5Config
    model_class: type[Qwen3_5Model] = Qwen3_5Model

    def __init__(
        self,
        config: Mapping[str, object],
        *,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict] | None = None,
    ) -> None:
        super().__init__()
        config = merge_text_config(config)
        device = str(config.get("device", "musa"))
        if device.split(":", 1)[0] == "musa":
            import torch_musa  # noqa: F401
        self.device = torch.device(device)
        self.dtype = self.resolve_dtype(config.get("dtype") or config.get("torch_dtype"))
        if self.dtype != torch.bfloat16:
            raise NotImplementedError("MUSA Qwen3.5 requires BF16 model activations")
        self.cfg = self.config_class.from_dict(config)
        self._warmup_config = config
        self.model = self.model_class(self.cfg, self.dtype, self.device)
        self.lm_head = ColumnParallelLinear(
            self.cfg.hidden_size,
            self.cfg.vocab_size // self.cfg.tp_size,
            self.cfg.tp_size,
            gather_output=True,
            dtype=self.dtype,
            device=self.device,
            avoid_m1_gemv=True,
        )
        if state_dicts is not None:
            self.load_weights(state_dicts)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.model(input_ids, positions, input_embedding)

    def select_hidden_rows(self, hidden: torch.Tensor, selected_idxes: torch.Tensor) -> torch.Tensor:
        pop_selection = getattr(self.model, "pop_last_pcp_selection", None)
        if pop_selection is not None:
            cached, cached_idxes, output_is_sharded = pop_selection()
        else:
            pop_cached = getattr(self.model, "pop_last_pcp_selected_hidden", None)
            cached = pop_cached() if pop_cached is not None else None
            cached_idxes = None
            output_is_sharded = False
        if cached is not None:
            req_count = selected_idxes.numel()
            idx_matches = cached.shape[0] == req_count and (cached_idxes is None or len(cached_idxes) == req_count)
            if idx_matches and selected_idxes.device.type == "cpu" and cached_idxes is not None:
                req_idxes = tuple(int(x) for x in selected_idxes.to(torch.long).reshape(-1).tolist())
                idx_matches = req_idxes == cached_idxes
            if idx_matches:
                return cached
            if output_is_sharded:
                raise ValueError("PCP cached selected hidden does not match requested selected_idxes")
        if output_is_sharded:
            raise RuntimeError("Cannot index_select global selected_idxes on sharded PCP hidden states")
        idxes = selected_idxes.to(dtype=torch.long, device=hidden.device)
        return hidden.index_select(0, idxes)

    def compute_logits(self, hidden: torch.Tensor, selected_idxes: torch.Tensor | None) -> torch.Tensor:
        if selected_idxes is not None and selected_idxes.numel() > 0:
            hidden = self.select_hidden_rows(hidden, selected_idxes)
        if self.lm_head is None:
            raise RuntimeError("LM head must be loaded or shared before computing logits")
        return self.lm_head(hidden)

    def tp_greedy_tokens(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            raise RuntimeError("LM head must be loaded or shared before computing greedy tokens")
        local_logits = torch.nn.functional.linear(hidden, self.lm_head.weight, self.lm_head.bias)
        return distributed.tp_argmax(local_logits, self.lm_head.tp_size)

    def initialize_tp_norm(self, config: RunnerConfig) -> None:
        if self.cfg.attention_bias:
            return
        max_rows = tp_communicator_rows(config)
        communicator = get_tp_all_reduce_norm(self.device, self.cfg.hidden_size, self.cfg.tp_size, max_rows)
        if communicator is None:
            return
        for layer in self.model.layers:
            layer._tp_norm = communicator
            projection = layer.self_attn.o_proj if layer.layer_type == "full_attention" else layer.linear_attn.out_proj
            projection.reduce_results = False
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, Qwen4MoE):
                mlp.tp_norm = communicator
            down_proj = getattr(mlp, "down_proj", None)
            if down_proj is not None and getattr(down_proj, "bias", None) is None:
                down_proj.reduce_results = False

    def supports_unscaled_fp8_kv_cache(self) -> bool:
        return self.dtype == torch.bfloat16 and "full_attention" in self.cfg.layer_types

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        """Model operator constraints; MusaGraphRunner owns batch and capture policy."""
        metadata = inputs.metadata
        return (
            (inputs.positions.ndim == 1 or bool(self.cfg.rope_scaling_mrope_section))
            and metadata is not None
            and (
                not isinstance(metadata, AttentionMetadataView) or InplaceVerifyGdnMetadataBuilder.can_capture(metadata)
            )
        )

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
    ) -> None:
        cast("Qwen3_5Model", self.model).load_weights(state_dicts)
        rank, world = self.cfg.tp_rank, self.cfg.tp_size

        root = _resolve_language_model_root(state_dicts) or ""
        head = lookup_state_tensor(state_dicts, "lm_head.weight")
        if head is None and self.cfg.tie_word_embeddings:
            head = lookup_state_tensor(state_dicts, root + "embed_tokens.weight")
        if head is None:
            raise KeyError("Qwen3.5 checkpoint output-head weight 'lm_head.weight' not found")
        if tuple(head.shape) != (self.cfg.vocab_size, self.cfg.hidden_size):
            raise ValueError("Qwen3.5 LM-head weight shape mismatch")
        rows = self.cfg.vocab_size // world
        self.lm_head.weight.copy_(head.narrow(0, rank * rows, rows))

        self.lm_head.weight.data = prepare_column_parallel_weight(self.lm_head.weight.data)
        self.lm_head._weight_version = int(getattr(self.lm_head, "_weight_version", 0)) + 1

    def _precompile_fp8_gemm(self) -> None:
        from mate.jit.gemm_ops import get_gemm_ops_module

        with torch.musa.device(self.device):
            get_gemm_ops_module()

    def _precompile_tilelang(self, width: int) -> None:
        with torch.musa.device(self.device):
            self.precompile_tilelang(
                self.cfg,
                dtype=self.dtype,
                cache_dtype=torch.float8_e4m3fn
                if self._warmup_config.get("kv_cache_dtype") == "fp8_e4m3"
                else self.dtype,
                width=width,
                max_tokens=int(self._warmup_config["max_tokens_per_batch"]),
            )

    @staticmethod
    def precompile_tilelang(
        cfg: Qwen3_5Config,
        *,
        dtype: torch.dtype,
        cache_dtype: torch.dtype,
        width: int,
        max_tokens: int,
    ) -> None:
        from xllm.python_v2.platforms.musa.ops.tilelang import paged_cache

        heads, kv_heads = cfg.head_split()
        paged_cache.precompile_paged_cache(heads, kv_heads, cfg.head_dim, dtype, cache_dtype)
        if cfg.head_dim == 256 and int(cfg.head_dim * cfg.partial_rotary_factor) == 64:
            from xllm.python_v2.platforms.musa.ops.tilelang.gemma_qk_norm_rope import _fused_qk_norm_rope_kernel

            _fused_qk_norm_rope_kernel(heads, kv_heads, cfg.attn_output_gate, (), cfg.rope_scaling_mrope_interleaved)
            sections = cfg.rope_scaling_mrope_section
            if len(sections) == 3 and sum(sections) == 32:
                _fused_qk_norm_rope_kernel(
                    heads, kv_heads, cfg.attn_output_gate, sections, cfg.rope_scaling_mrope_interleaved
                )
        if "linear_attention" in cfg.layer_types:
            from xllm.python_v2.platforms.musa.ops.tilelang.gated_delta_net import precompile_gdn

            precompile_gdn(cfg, width=width)
        if cfg.weight_quant_method == "fp8":
            from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import _quantize_kernel, precompile_fp8_moe

            for vector_width in (4, 8) if max_tokens >= 128 else (4,):
                _quantize_kernel(cfg.hidden_size, vector_width=vector_width)
                _quantize_kernel(heads * cfg.head_dim, vector_width=vector_width)
                if not cfg.is_moe:
                    _quantize_kernel(cfg.intermediate_size // cfg.tp_size, True, vector_width)
            if cfg.is_moe:
                precompile_fp8_moe(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size // cfg.tp_size)

    def _precompile_attention(self) -> None:
        from xllm.python_v2.platforms.musa.ops.attention.fa3_warmup import AttentionWarmupConfig, warmup_attention

        config = self._warmup_config
        heads, kv_heads = self.cfg.head_split()
        tokens = int(config["max_tokens_per_batch"])
        requests = int(config["max_seqs_per_batch"])
        dp = self.cfg.dp_size
        warmup_attention(
            AttentionWarmupConfig(
                num_heads=heads,
                num_kv_heads=kv_heads,
                head_dim=self.cfg.head_dim,
                dtype=self.dtype,
                device=self.device,
                causal=self.cfg.jev_prompt_attention == "causal",
                page_size=int(config["kv_page_size"]),
                cache_dtype=torch.float8_e4m3fn if config.get("kv_cache_dtype") == "fp8_e4m3" else self.dtype,
            ),
            max_query_len=tokens,
            max_seq_len=min(
                int(config.get("max_model_len", self.cfg.max_position_embeddings)), self.cfg.max_position_embeddings
            ),
            max_requests=max(1, min(tokens, (requests + dp - 1) // dp)),
        )
