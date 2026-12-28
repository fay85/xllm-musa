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

"""Configuration and quantization helpers for DeepSeek-V4.1 on MUSA python_v2."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch

from scripts.logger import logger

BLOCK_SCALE = 32
MAX_FUSED_MHC_ROWS = 256

# Fields a released DSV4.1 checkpoint always carries. They are listed so a
# config that omits one fails loudly instead of inheriting a plausible default.
_REQUIRED = (
    "hidden_size",
    "n_layers",
    "n_heads",
    "head_dim",
    "vocab_size",
)


def as_bool(value: object, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("0", "false", "no", "off"):
            return False
    raise ValueError(f"config field {name!r} is not a boolean: {value!r}")


def parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return as_bool(raw, name=name)
    except ValueError:
        logger.warning(f"Ignoring invalid boolean env {name}={raw!r}; using default={int(default)}")
        return default


def parse_positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return max(1, default)
    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning(f"Ignoring invalid integer env {name}={raw!r}; using default={default}")
        return max(1, default)
    if value < 1:
        logger.warning(f"Ignoring non-positive integer env {name}={raw!r}; using default={default}")
        return max(1, default)
    return value


def default_sqmma_max_m(device: torch.device | None) -> int:
    musa = getattr(torch, "musa", None)
    is_available = getattr(musa, "is_available", None)
    if device is None or device.type != "musa" or not callable(is_available) or not is_available():
        return 48
    if getattr(musa, "__name__", None) == "torch_musa" and (
        not isinstance(torch.device, type) or not isinstance(device, torch.device)
    ):
        return 48
    props = musa.get_device_properties(device)
    mp_count = int(getattr(props, "multi_processor_count", 0))
    return min(mp_count, 60) if mp_count > 0 else 48



def build_rope_table(max_positions: int, rotary_dim: int, rope_theta: float) -> torch.Tensor:
    """RoPE table in the layout the kernel reads.

    One row per position with ``rotary_dim`` floats: the first half is the
    cosine of each pair, the second half is the sine. The kernel pairs column
    ``2 * i`` with ``2 * i + 1`` of the rotary tail.
    """
    if rotary_dim % 2:
        raise ValueError("rotary dimension must be even")
    half = rotary_dim // 2
    frequencies = 1.0 / (rope_theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    positions = torch.arange(max_positions, dtype=torch.float32).unsqueeze(1)
    angles = positions * frequencies.unsqueeze(0)
    return torch.cat((angles.cos(), angles.sin()), dim=1).contiguous()


@dataclass(frozen=True)
class DeepseekV41Config:
    """DSV4.1 Flash config: DSV4 fields plus CSA2 / Engram / DSpark.

    Defaults mirror ``xllm/python/models/deepseek_v41.py`` so the python_v2 route
    reads the same numbers as the existing routes; an explicit config value
    always wins.
    """

    model_type: str = "deepseek_v41"
    hidden_size: int = 5120
    n_layers: int = 40
    n_heads: int = 64
    head_dim: int = 512
    vocab_size: int = 129280
    rms_norm_eps: float = 1e-20
    rope_theta: float = 10000.0
    max_position_embeddings: int = 1048576
    original_max_position_embeddings: int = 65536
    rope_scaling_factor: float = 16.0
    rope_beta_fast: int = 32
    rope_beta_slow: int = 1
    rope_mscale: float = 1.0
    rope_mscale_all_dim: float = 1.0
    q_lora_rank: int = 1280
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 64
    v_head_dim: int = 0
    rope_head_dim: int = 64
    o_lora_rank: int = 1024
    o_groups: int = 8
    compress_ratios: tuple[int, ...] = ()
    compress_rope_theta: float = 160000.0
    window_size: int = 128
    n_activated_experts: int = 6
    routed_scaling_factor: float = 1.0
    n_hash_layers: int = 3
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    scoring_func: str = "sqrtsoftplus"
    scale_fmt: str = "ue8m0"
    index_head_dim: int = 128
    index_n_heads: int = 32
    index_topk: int = 512
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    moe_intermediate_size: int = 2304
    swiglu_limit: float = 10.0
    first_k_dense_replace: int = 0
    moe_layer_freq: int = 1
    norm_topk_prob: bool = True
    rope_scaling_type: str = ""
    # -- CSA2 / CED --
    kv_source_layer_ids: tuple[int, ...] = ()
    index_source_layer_ids: tuple[int, ...] = ()
    candidate_source_layer_id: int = -1
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    # -- Engram --
    engram_layer_ids: tuple[int, ...] = ()
    engram_num_embeddings: tuple[int, ...] = ()
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_compressed_vocab_size: int = 99092
    engram_pad_token_id: int = -1
    # -- DSpark draft --
    num_nextn_predict_layers: int = 3
    dspark_target_layer_ids: tuple[int, ...] = (37, 38, 39)
    dspark_markov_rank: int = 256
    dspark_noise_token_id: int = 128799
    dspark_n_routed_experts: int = 128
    dspark_num_experts_per_tok: int = 3
    unquantized_attn_projections: frozenset[tuple[int, str]] = field(default_factory=frozenset)
    enable_dsa_cp: bool = False
    enable_swa_bounded_replay: bool = False
    enable_flashcomm1: bool = False
    expert_parallel_degree: int = 0
    # -- runtime --
    tp_size: int = 1
    tp_rank: int = 0
    ep_size: int = 1
    ep_rank: int = 0
    dsv41_replicated_attention: bool = False
    dp_size: int = 1
    dp_rank: int = 0
    layers_to_capture: tuple[int, ...] = ()
    weight_quant_method: str = ""

    @classmethod
    def from_dict(cls, config: Mapping[str, object]) -> DeepseekV41Config:
        merged = dict(config)
        text = merged.get("text_config")
        if isinstance(text, Mapping):
            merged.update(text)

        # HuggingFace spelling -> the names this config uses.
        for hf_name, ours in _HF_ALIASES.items():
            if hf_name in merged and ours not in merged:
                merged[ours] = merged[hf_name]

        missing = [name for name in _REQUIRED if name not in merged]
        if missing:
            raise ValueError(f"DSV4.1 config is missing required fields: {missing}")

        # Only the replicated-KV, TP-only topology is implemented on this route.
        for name in ("cp_size", "kv_split_size", "layerwise_split_size", "pp_size"):
            if int(merged.get(name, 1)) != 1:
                raise NotImplementedError(f"MUSA python_v2 DSV4.1 requires {name}=1")

        fields = dict(merged)
        for name in (
            "kv_source_layer_ids",
            "index_source_layer_ids",
            "engram_layer_ids",
            "engram_num_embeddings",
            "dspark_target_layer_ids",
            "layers_to_capture",
            "compress_ratios",
        ):
            if name in fields:
                fields[name] = tuple(int(item) for item in fields[name])
        for name in (
            "norm_topk_prob",
            "enable_dsa_cp",
            "enable_swa_bounded_replay",
            "enable_flashcomm1",
            "dsv41_replicated_attention",
        ):
            if name in fields:
                fields[name] = as_bool(fields[name], name=name)

        known = {field_name for field_name in cls.__dataclass_fields__}
        unknown = sorted(set(fields) - known)
        if unknown:
            # Unknown keys are noisy but harmless; they are dropped, not guessed.
            fields = {key: value for key, value in fields.items() if key in known}

        return cls(**fields)

    def validate(self) -> None:
        if self.hidden_size <= 0 or self.n_layers <= 0 or self.head_dim <= 0:
            raise ValueError("DSV4.1 geometry must be positive")
        if self.n_heads % self.tp_size:
            raise ValueError(f"n_heads={self.n_heads} is not divisible by tp_size={self.tp_size}")
        if self.n_routed_experts <= 0:
            raise NotImplementedError("DSV4.1 requires a sparse MoE on every layer")
        if self.ep_size <= 0 or not 0 <= self.ep_rank < self.ep_size:
            raise ValueError(f"invalid DSV4.1 EP rank {self.ep_rank}/{self.ep_size}")
        if self.n_routed_experts % self.ep_size:
            raise ValueError(f"n_routed_experts={self.n_routed_experts} is not divisible by ep_size={self.ep_size}")
        if self.engram_layer_ids and self.engram_pad_token_id < 0:
            raise ValueError("Engram is enabled but engram_pad_token_id is unset")
        if len(self.engram_layer_ids) != len(self.engram_num_embeddings):
            raise ValueError("engram_layer_ids and engram_num_embeddings must have equal length")
        out_of_range = [layer_idx for layer_idx in self.engram_layer_ids if not 0 <= layer_idx < self.n_layers]
        if out_of_range:
            raise ValueError(f"engram layer ids outside the model: {out_of_range}")
        if self.compress_ratios and len(self.compress_ratios) < self.n_layers:
            raise ValueError("compress_ratios must cover every layer when present")

    def compress_ratio(self, layer_id: int) -> int:
        """Compression ratio of one layer; 0 means no grouped cache."""
        if not self.compress_ratios:
            return 0
        return int(self.compress_ratios[layer_id])

    def is_moe_layer(self, layer_id: int) -> bool:
        if layer_id < self.first_k_dense_replace:
            return False
        return self.moe_layer_freq <= 1 or layer_id % self.moe_layer_freq == 0

    def has_engram(self, layer_id: int) -> bool:
        return layer_id in self.engram_layer_ids


# Fields the checkpoint spells differently from this config.
_HF_ALIASES = {
    "num_hidden_layers": "n_layers",
    "num_attention_heads": "n_heads",
    "beta_fast": "rope_beta_fast",
    "beta_slow": "rope_beta_slow",
    "rope_scaling_original_max_position_embeddings": "original_max_position_embeddings",
    "hidden_size": "hidden_size",
    "n_routed_experts": "n_routed_experts",
    "num_experts": "n_routed_experts",
    "num_experts_per_tok": "n_activated_experts",
    "moe_intermediate_size": "moe_intermediate_size",
    "intermediate_size": "intermediate_size",
    "rms_norm_eps": "rms_norm_eps",
    "rope_theta": "rope_theta",
    "vocab_size": "vocab_size",
}


def merge_text_config(config: Mapping[str, object]) -> dict[str, object]:
    """Flatten a nested ``text_config`` block, if any."""
    merged = dict(config)
    text = merged.pop("text_config", None)
    if isinstance(text, Mapping):
        merged.update(text)
    return merged


__all__ = [
    "BLOCK_SCALE",
    "DeepseekV41Config",
    "MAX_FUSED_MHC_ROWS",
    "as_bool",
    "build_rope_table",
    "merge_text_config",
]
