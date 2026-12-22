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

"""Factory assembly for QwenImage21Pipeline on MUSA python_v2."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from scripts.logger import logger
from xllm.python_v2.platforms.musa.models.dit.qwen_image_21.config import (
    QwenImage21ProcessorConfig,
    QwenImage21TextEncoderConfig,
    QwenImage21TransformerConfig,
    QwenImage21VaeConfig,
    strict_bool,
    strict_int,
)
from xllm.python_v2.platforms.musa.models.dit.qwen_image_21.text_encoder import QwenImage21TextEncoder
from xllm.python_v2.platforms.musa.models.dit.qwen_image_21.transformer import QwenImage21Transformer2DModel
from xllm.python_v2.platforms.musa.models.dit.qwen_image_21.vae import (
    AutoencoderKLQwenImage21,
    prepare_vae_latent_stats,
)
from xllm.python_v2.platforms.musa.models.dit.schedulers.flow_match_euler import (
    FlowMatchEulerDiscreteSchedulerConfig,
)
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed

from .qwen_image_21 import QwenImage21Pipeline, validate_qwen_image_21_pipeline_config


def _resolve_dtype(value: object, *, default: torch.dtype = torch.bfloat16) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    if value is None or str(value).strip() in ("", "auto"):
        return default
    name = str(value).strip().lower()
    aliases = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32", "fp64": "float64"}
    resolved = getattr(torch, aliases.get(name, name), None)
    if not isinstance(resolved, torch.dtype):
        raise ValueError(f"Unsupported torch dtype: {value!r}")
    return resolved


def _require_component_config(spec: Mapping[str, object], name: str) -> Mapping[str, object]:
    raw = spec.get("config")
    if not isinstance(raw, Mapping):
        raise ValueError(f"QwenImage21 component {name!r} requires a mapping config")
    return raw


def _require_component_state_dicts(spec: Mapping[str, object], name: str) -> Sequence[Any]:
    raw = spec.get("state_dicts")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) == 0:
        raise ValueError(f"QwenImage21 component {name!r} requires non-empty state_dicts")
    return raw


def _validate_group_size(group_name: str, configured_size: int, device: torch.device) -> int:
    if configured_size <= 0:
        raise ValueError(f"Configured parallel size for {group_name!r} must be positive, got {configured_size}")
    if configured_size == 1:
        return 0
    group = distributed.named_group(group_name, device)
    if group is None:
        raise ValueError(f"Process group {group_name!r} is not registered for size={configured_size}")
    actual_size = group.size()
    if actual_size != configured_size:
        raise ValueError(
            f"Process group {group_name!r} size mismatch: registered={actual_size}, configured={configured_size}"
        )
    return distributed.named_group_rank(group_name, device)


def create_qwen_image_21_pipeline(
    config: Mapping[str, object],
    device: torch.device,
) -> QwenImage21Pipeline:
    """Validate config, load weights, and assemble a MUSA python_v2 QwenImage21Pipeline."""
    components = config.get("components")
    if not isinstance(components, Mapping):
        raise ValueError("DiT executor config must provide components")

    transformer_spec = components.get("transformer")
    vae_spec = components.get("vae")
    scheduler_spec = components.get("scheduler")
    if not (
        isinstance(transformer_spec, Mapping) and isinstance(vae_spec, Mapping) and isinstance(scheduler_spec, Mapping)
    ):
        raise ValueError("QwenImage21Pipeline requires transformer, vae, and scheduler components")

    dit_sp_group = str(config.get("dit_sp_group", "dit_sp"))
    dit_cfg_group = str(config.get("dit_cfg_group", "dit_cfg"))
    dit_vae_group = str(config.get("dit_vae_group", "dit_vae"))
    dit_te_tp_group = str(config.get("dit_text_encoder_tp_group", "dit_text_encoder_tp"))

    global_rank = strict_int(config.get("global_rank", 0), "global_rank")
    world_size = strict_int(config.get("world_size", 1), "world_size")
    tp_size = strict_int(config.get("tp_size", 1), "tp_size")
    dp_size = strict_int(config.get("dp_size", 1), "dp_size")

    def _parallel_size(key: str, group_name: str) -> int:
        raw = config.get(key)
        return strict_int(raw, key) if raw is not None else distributed.named_group_size(group_name, device)

    sp_size = _parallel_size("sp_size", dit_sp_group)
    raw_sp_mode = config.get("sp_mode", "ulysses")
    if raw_sp_mode is not None and not isinstance(raw_sp_mode, str):
        raise ValueError(f"Expected string sp_mode, got {raw_sp_mode!r}")
    sp_mode = "ulysses" if raw_sp_mode is None or raw_sp_mode.strip() == "" else raw_sp_mode
    cfg_size = _parallel_size("cfg_size", dit_cfg_group)
    vae_size = _parallel_size("vae_size", dit_vae_group)
    te_tp_size = _parallel_size("text_encoder_tp_size", dit_te_tp_group)

    sp_rank = _validate_group_size(dit_sp_group, sp_size, device)
    cfg_rank = _validate_group_size(dit_cfg_group, cfg_size, device)
    vae_rank = _validate_group_size(dit_vae_group, vae_size, device)
    te_tp_rank = _validate_group_size(dit_te_tp_group, te_tp_size, device)

    enable_vae_tiling = strict_bool(config.get("dit_enable_vae_tiling", False), "dit_enable_vae_tiling")
    condition_image_area = strict_int(config.get("dit_vae_image_size", 1048576), "dit_vae_image_size")
    max_requests_per_batch = strict_int(config.get("max_requests_per_batch", 1), "max_requests_per_batch")
    max_tokens_per_batch = strict_int(config.get("max_tokens_per_batch", 0), "max_tokens_per_batch")

    # Parse and validate all component configs and topology before allocating/loading any weights.
    transformer_cfg = QwenImage21TransformerConfig.from_dict(_require_component_config(transformer_spec, "transformer"))
    vae_cfg = QwenImage21VaeConfig.from_dict(_require_component_config(vae_spec, "vae"))
    scheduler_cfg = FlowMatchEulerDiscreteSchedulerConfig.from_dict(
        _require_component_config(scheduler_spec, "scheduler")
    )
    processor_raw = config.get("processor_config")
    if processor_raw is not None and not isinstance(processor_raw, Mapping):
        raise ValueError("QwenImage21 processor_config must be a mapping when provided")
    processor_cfg = QwenImage21ProcessorConfig.from_dict(processor_raw)
    enable_te = strict_bool(config.get("dit_enable_text_encoder", True), "dit_enable_text_encoder")
    te_spec = components.get("text_encoder")
    te_cfg: QwenImage21TextEncoderConfig | None = None
    tokenizer: Any = None
    if enable_te:
        if not isinstance(te_spec, Mapping):
            raise ValueError("QwenImage21 requires a 'text_encoder' component when dit_enable_text_encoder=True")
        te_cfg = QwenImage21TextEncoderConfig.from_dict(_require_component_config(te_spec, "text_encoder"))
        tokenizer = te_spec.get("tokenizer")
        if tokenizer is None:
            raise ValueError("QwenImage21 text_encoder requires a tokenizer")
    validate_qwen_image_21_pipeline_config(
        transformer_config=transformer_cfg,
        vae_config=vae_cfg,
        scheduler_config=scheduler_cfg,
        text_encoder_config=te_cfg,
        tokenizer=tokenizer,
        processor_config=processor_cfg,
        global_rank=global_rank,
        world_size=world_size,
        tp_size=tp_size,
        sp_size=sp_size,
        sp_rank=sp_rank,
        sp_mode=sp_mode,
        cfg_size=cfg_size,
        cfg_rank=cfg_rank,
        dp_size=dp_size,
        vae_size=vae_size,
        text_encoder_tp_size=te_tp_size,
        enable_vae_tiling=enable_vae_tiling,
        condition_image_area=condition_image_area,
        max_requests_per_batch=max_requests_per_batch,
    )

    # Align with Native QwenImage21Pipeline: non-CPU runs BF16 models with default BF16 VAE
    # (FP32 VAE optionally allowed); reject FP16 to avoid BF16->FP16 and VAE scale overflow.
    default_dtype = torch.bfloat16 if device.type != "cpu" else torch.float32
    model_dtype = _resolve_dtype(config.get("dtype"), default=default_dtype)
    vae_dtype = _resolve_dtype(config.get("vae_dtype"), default=default_dtype)
    supported_model_dtypes = (torch.bfloat16,) if device.type != "cpu" else (torch.float32, torch.bfloat16)
    supported_vae_dtypes = (torch.bfloat16, torch.float32)
    if model_dtype not in supported_model_dtypes:
        raise ValueError(f"Unsupported QwenImage21 model dtype on {device.type}: {model_dtype}")
    if vae_dtype not in supported_vae_dtypes:
        raise ValueError(f"Unsupported QwenImage21 VAE dtype on {device.type}: {vae_dtype}")
    prepare_vae_latent_stats(vae_cfg, vae_dtype)

    # Verify required checkpoint state_dicts are present and non-empty before allocating any models.
    transformer_state_dicts = _require_component_state_dicts(transformer_spec, "transformer")
    vae_state_dicts = _require_component_state_dicts(vae_spec, "vae")
    te_state_dicts: Sequence[Any] | None = (
        _require_component_state_dicts(te_spec, "text_encoder")
        if te_cfg is not None and isinstance(te_spec, Mapping)
        else None
    )

    transformer = QwenImage21Transformer2DModel(transformer_cfg, dtype=model_dtype, device=device)
    transformer.load_weights(transformer_state_dicts)

    vae = AutoencoderKLQwenImage21(
        vae_cfg,
        dtype=vae_dtype,
        device=device,
        vae_group_name=dit_vae_group,
        vae_size=vae_size,
        vae_rank=vae_rank,
    )
    vae.load_weights(vae_state_dicts)
    if enable_vae_tiling:
        vae.enable_tiling()

    text_encoder: QwenImage21TextEncoder | None = None
    if te_cfg is not None and te_state_dicts is not None:
        text_encoder = QwenImage21TextEncoder(
            te_cfg,
            dtype=model_dtype,
            device=device,
            tp_size=te_tp_size,
            tp_rank=te_tp_rank,
            tp_group_name=dit_te_tp_group,
        )
        text_encoder.load_weights(te_state_dicts)

    pipeline = QwenImage21Pipeline(
        transformer=transformer,
        vae=vae,
        scheduler_config=scheduler_cfg,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        processor_config=processor_cfg,
        device=device,
        dtype=model_dtype,
        vae_dtype=vae_dtype,
        global_rank=global_rank,
        world_size=world_size,
        tp_size=tp_size,
        sp_size=sp_size,
        sp_rank=sp_rank,
        sp_mode=sp_mode,
        cfg_size=cfg_size,
        cfg_rank=cfg_rank,
        dp_size=dp_size,
        vae_size=vae_size,
        text_encoder_tp_size=te_tp_size,
        dit_sp_group=dit_sp_group,
        dit_cfg_group=dit_cfg_group,
        condition_image_area=condition_image_area,
        max_tokens_per_batch=max_tokens_per_batch,
        max_requests_per_batch=max_requests_per_batch,
    )
    logger.info(
        "QwenImage21 python_v2 loaded on %s: rank=%d/%d cfg=%d/%d sp=%d/%d vae=%d/%d te_tp=%d/%d dtype=%s vae_dtype=%s text_encoder=%s",
        device,
        global_rank,
        world_size,
        cfg_rank,
        cfg_size,
        sp_rank,
        sp_size,
        vae_rank,
        vae_size,
        te_tp_rank,
        te_tp_size,
        model_dtype,
        vae_dtype,
        text_encoder is not None,
    )
    return pipeline
