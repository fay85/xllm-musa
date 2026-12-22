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

"""Component configuration dataclasses for Qwen-Image-2.1 on MUSA python_v2."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from xllm.python_v2.platforms.musa.models.qwen3_vl import Qwen3VLVisionConfig


def strict_int(value: object, name: str, *, allow_integral_float: bool = False) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Expected integer {name}, got {value!r}")
    if isinstance(value, int):
        return value
    if allow_integral_float and isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    raise ValueError(f"Expected integer {name}, got {value!r}")


_strict_int = strict_int


def _strict_int_tuple(value: object, name: str) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"Expected integer sequence {name}, got {value!r}")
    return tuple(_strict_int(entry, name) for entry in value)


def _is_positive_finite_fp32(value: float) -> bool:
    if not (math.isfinite(value) and value > 0.0):
        return False
    tensor = torch.tensor(value, dtype=torch.float32)
    return bool((torch.isfinite(tensor) & (tensor > 0.0)).item())


def _strict_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected float {name}, got {value!r}")
    return float(value)


def _strict_float_tuple(value: object, name: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"Expected float sequence {name}, got {value!r}")
    return tuple(_strict_float(entry, name) for entry in value)


def strict_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Expected bool {name}, got {value!r}")
    return value


_strict_bool = strict_bool


def _strict_bool_tuple(value: object, name: str) -> tuple[bool, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"Expected bool sequence {name}, got {value!r}")
    result: list[bool] = []
    for entry in value:
        if not isinstance(entry, bool):
            raise ValueError(f"Expected bool entries in {name}, got {value!r}")
        result.append(entry)
    return tuple(result)


def _strict_optional_mapping(value: object, name: str) -> Mapping[str, object] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected mapping for {name}, got {type(value).__name__}")
    return value


_VISION_INT_KEYS: tuple[str, ...] = (
    "depth",
    "mm_num_hidden_layers",
    "hidden_size",
    "mm_hidden_size",
    "num_heads",
    "mm_num_attention_heads",
    "patch_size",
    "mm_patch_size",
    "temporal_patch_size",
    "mm_temporal_patch_size",
    "spatial_merge_size",
    "mm_spatial_merge_size",
    "intermediate_size",
    "mm_intermediate_size",
    "out_hidden_size",
    "mm_projection_dim",
    "in_channels",
    "mm_num_channels",
    "num_position_embeddings",
    "mm_num_position_embeddings",
)


@dataclass(frozen=True)
class QwenImage21TransformerConfig:
    """Configuration for QwenImage21Transformer2DModel."""

    in_channels: int = 64
    out_channels: int = 64
    context_in_dim: int = 4096
    num_layers: int = 32
    num_heads: int = 32
    head_dim: int = 128
    mlp_ratio: int = 3
    patch_size: int = 1
    eps: float = 1e-6
    causal_condition: bool = True
    causal_block: bool = True
    axes_dims_rope: tuple[int, int, int] = (16, 56, 56)

    @classmethod
    def from_dict(cls, config: Mapping[str, object]) -> QwenImage21TransformerConfig:
        mlp_ratio = _strict_int(config.get("mlp_ratio", 3), "mlp_ratio", allow_integral_float=True)
        axes = _strict_int_tuple(config.get("axes_dims_rope", (16, 56, 56)), "axes_dims_rope")
        if len(axes) != 3 or any(dim <= 0 or dim % 2 != 0 for dim in axes):
            raise ValueError(f"Expected 3 positive even axes_dims_rope entries, got {axes}")
        return cls(
            in_channels=_strict_int(config.get("in_channels", 64), "in_channels"),
            out_channels=_strict_int(config.get("out_channels", 64), "out_channels"),
            context_in_dim=_strict_int(config.get("context_in_dim", 4096), "context_in_dim"),
            num_layers=_strict_int(config.get("num_layers", 32), "num_layers"),
            num_heads=_strict_int(config.get("num_attention_heads", 32), "num_attention_heads"),
            head_dim=_strict_int(config.get("attention_head_dim", 128), "attention_head_dim"),
            mlp_ratio=mlp_ratio,
            patch_size=_strict_int(config.get("patch_size", 1), "patch_size"),
            eps=_strict_float(config.get("eps", 1e-6), "eps"),
            causal_condition=_strict_bool(config.get("causal_condition", True), "causal_condition"),
            causal_block=_strict_bool(config.get("causal_block", True), "causal_block"),
            axes_dims_rope=(axes[0], axes[1], axes[2]),
        )

    def validate(self) -> None:
        if self.in_channels <= 0 or self.out_channels <= 0 or self.context_in_dim <= 0:
            raise ValueError("Transformer channel dimensions must be positive")
        if self.patch_size != 1:
            raise ValueError(f"Expected Transformer patch_size=1, got {self.patch_size}")
        if self.num_layers <= 0 or self.num_heads <= 0 or self.mlp_ratio <= 0:
            raise ValueError("Transformer num_layers, num_heads, and mlp_ratio must be positive")
        if self.head_dim <= 0 or self.head_dim % 2 != 0:
            raise ValueError(f"Transformer head_dim must be positive and even, got {self.head_dim}")
        if not _is_positive_finite_fp32(self.eps):
            raise ValueError(f"Transformer eps must remain positive and finite in torch.float32, got {self.eps}")
        if (
            len(self.axes_dims_rope) != 3
            or any(dim <= 0 or dim % 2 != 0 for dim in self.axes_dims_rope)
            or sum(self.axes_dims_rope) != self.head_dim
        ):
            raise ValueError(
                f"Transformer axes_dims_rope must be 3 positive even ints summing to head_dim={self.head_dim}, "
                f"got {self.axes_dims_rope}"
            )


@dataclass(frozen=True)
class QwenImage21ProcessorConfig:
    """Image preprocessor configuration from processor/preprocessor_config.json."""

    patch_size: int = 16
    temporal_patch_size: int = 2
    merge_size: int = 2
    rescale_factor: float = 1.0 / 255.0
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)

    @classmethod
    def from_dict(cls, config: Mapping[str, object] | None) -> QwenImage21ProcessorConfig:
        if not config:
            return cls()
        mean = _strict_float_tuple(config.get("image_mean", (0.5, 0.5, 0.5)), "image_mean")
        std = _strict_float_tuple(config.get("image_std", (0.5, 0.5, 0.5)), "image_std")
        if len(mean) != 3 or len(std) != 3:
            raise ValueError("image_mean and image_std must each contain 3 channel values")
        return cls(
            patch_size=_strict_int(config.get("patch_size", 16), "patch_size"),
            temporal_patch_size=_strict_int(config.get("temporal_patch_size", 2), "temporal_patch_size"),
            merge_size=_strict_int(config.get("merge_size", 2), "merge_size"),
            rescale_factor=_strict_float(config.get("rescale_factor", 1.0 / 255.0), "rescale_factor"),
            image_mean=(mean[0], mean[1], mean[2]),
            image_std=(std[0], std[1], std[2]),
        )

    def prepare_norm_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert and validate FP32 normalization stats matching VLM image preprocessing."""
        rescale = torch.tensor(self.rescale_factor, dtype=torch.float32)
        if not bool((torch.isfinite(rescale) & (rescale > 0.0)).item()):
            raise ValueError(
                f"Processor rescale_factor must remain positive and finite in torch.float32, got {self.rescale_factor}"
            )
        mean = torch.tensor(self.image_mean, dtype=torch.float32)
        std = torch.tensor(self.image_std, dtype=torch.float32)
        scaled_mean = mean / rescale
        scaled_std = std / rescale
        if not bool(torch.isfinite(scaled_mean).all().item()):
            raise ValueError(
                f"Processor scaled image_mean must remain finite in torch.float32, "
                f"got image_mean={self.image_mean}, rescale_factor={self.rescale_factor}"
            )
        if not bool((torch.isfinite(scaled_std) & (scaled_std > 0.0)).all().item()):
            raise ValueError(
                f"Processor scaled image_std must remain positive and finite in torch.float32, "
                f"got image_std={self.image_std}, rescale_factor={self.rescale_factor}"
            )
        for endpoint in (0.0, 255.0):
            normalized = (endpoint - scaled_mean) / scaled_std
            if not bool(torch.isfinite(normalized).all().item()):
                raise ValueError(
                    f"Processor normalized pixels must remain finite in torch.float32, "
                    f"got image_mean={self.image_mean}, image_std={self.image_std}, "
                    f"rescale_factor={self.rescale_factor}"
                )
        return scaled_mean.reshape(3, 1, 1), scaled_std.reshape(3, 1, 1)

    def validate(self) -> None:
        if self.patch_size <= 0 or self.temporal_patch_size <= 0 or self.merge_size <= 0:
            raise ValueError("Processor patch_size, temporal_patch_size, and merge_size must be positive")
        if not (math.isfinite(self.rescale_factor) and self.rescale_factor > 0.0):
            raise ValueError(f"Processor rescale_factor must be positive and finite, got {self.rescale_factor}")
        if len(self.image_mean) != 3 or any(not math.isfinite(v) for v in self.image_mean):
            raise ValueError(f"Processor image_mean must contain 3 finite floats, got {self.image_mean}")
        if len(self.image_std) != 3 or any(not (math.isfinite(v) and v > 0.0) for v in self.image_std):
            raise ValueError(f"Processor image_std must contain 3 positive finite floats, got {self.image_std}")
        self.prepare_norm_stats()


@dataclass(frozen=True)
class QwenImage21TextEncoderConfig:
    """Text + vision configuration for Qwen3VLForConditionalGeneration."""

    hidden_size: int = 4096
    n_layers: int = 36
    n_heads: int = 32
    n_kv_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 12288
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5000000.0
    max_position_embeddings: int = 262144
    vocab_size: int = 151936
    attention_bias: bool = False
    mrope_section: tuple[int, int, int] = (24, 20, 20)
    mrope_interleaved: bool = True
    image_token_id: int = 151655
    vision_start_token_id: int = 151652
    vision_end_token_id: int = 151653
    video_token_id: int = 151656
    vision_config: Qwen3VLVisionConfig = field(default_factory=lambda: Qwen3VLVisionConfig(out_hidden_size=4096))

    @classmethod
    def from_dict(cls, config: Mapping[str, object]) -> QwenImage21TextEncoderConfig:
        text_sub = _strict_optional_mapping(config.get("text_config"), "text_config")
        text_cfg: Mapping[str, object] = text_sub if text_sub is not None else config
        vision_sub = _strict_optional_mapping(config.get("vision_config"), "vision_config")
        vision_dict: dict[str, Any] = dict(vision_sub) if vision_sub is not None else {}
        hidden = _strict_int(text_cfg.get("hidden_size", 4096), "hidden_size")
        vision_dict.setdefault("out_hidden_size", hidden)
        for vkey in _VISION_INT_KEYS:
            if vkey in vision_dict and vision_dict[vkey] is not None:
                vision_dict[vkey] = _strict_int(vision_dict[vkey], f"vision_config.{vkey}")
        for ds_key in ("mm_deepstack_visual_indexes", "deepstack_visual_indexes"):
            if ds_key in vision_dict and vision_dict[ds_key] is not None:
                vision_dict[ds_key] = list(_strict_int_tuple(vision_dict[ds_key], f"vision_config.{ds_key}"))
        for act_key in ("mm_hidden_act", "hidden_act"):
            if (
                act_key in vision_dict
                and vision_dict[act_key] is not None
                and not isinstance(vision_dict[act_key], str)
            ):
                raise ValueError(f"Expected string vision_config.{act_key}, got {vision_dict[act_key]!r}")
        vision_cfg = Qwen3VLVisionConfig.from_dict(vision_dict)

        rope_scaling_sub = _strict_optional_mapping(text_cfg.get("rope_scaling"), "rope_scaling")
        rope_params_sub = _strict_optional_mapping(text_cfg.get("rope_parameters"), "rope_parameters")
        rope_scaling: Mapping[str, object] = (
            rope_scaling_sub
            if rope_scaling_sub is not None
            else (rope_params_sub if rope_params_sub is not None else {})
        )
        section = _strict_int_tuple(rope_scaling.get("mrope_section", (24, 20, 20)), "mrope_section")
        if len(section) != 3:
            raise ValueError(f"Expected 3 mrope_section values, got {section}")

        def _pick_int(key: str, default: int) -> int:
            for source in (config, text_cfg):
                raw = source.get(key)
                if raw is not None:
                    return _strict_int(raw, key)
            return default

        n_heads = _strict_int(text_cfg.get("num_attention_heads", 32), "num_attention_heads")
        if n_heads <= 0:
            raise ValueError(f"Text encoder num_attention_heads must be positive, got {n_heads}")
        raw_head_dim = text_cfg.get("head_dim")
        if raw_head_dim is not None:
            head_dim = _strict_int(raw_head_dim, "head_dim")
        else:
            if hidden % n_heads != 0:
                raise ValueError(
                    f"Text encoder hidden_size ({hidden}) must be divisible by num_attention_heads ({n_heads})"
                )
            head_dim = hidden // n_heads
        rope_theta_raw = text_cfg.get("rope_theta")
        if rope_theta_raw is None and rope_params_sub is not None:
            rope_theta_raw = rope_params_sub.get("rope_theta")
        if rope_theta_raw is None:
            rope_theta_raw = rope_scaling.get("rope_theta")
        rope_theta = _strict_float(5000000.0 if rope_theta_raw is None else rope_theta_raw, "rope_theta")
        return cls(
            hidden_size=hidden,
            n_layers=_strict_int(text_cfg.get("num_hidden_layers", 36), "num_hidden_layers"),
            n_heads=n_heads,
            n_kv_heads=_strict_int(text_cfg.get("num_key_value_heads", 8), "num_key_value_heads"),
            head_dim=head_dim,
            intermediate_size=_strict_int(text_cfg.get("intermediate_size", 12288), "intermediate_size"),
            rms_norm_eps=_strict_float(text_cfg.get("rms_norm_eps", 1e-6), "rms_norm_eps"),
            rope_theta=rope_theta,
            max_position_embeddings=_strict_int(
                text_cfg.get("max_position_embeddings", 262144), "max_position_embeddings"
            ),
            vocab_size=_strict_int(text_cfg.get("vocab_size", 151936), "vocab_size"),
            attention_bias=_strict_bool(text_cfg.get("attention_bias", False), "attention_bias"),
            mrope_section=(section[0], section[1], section[2]),
            mrope_interleaved=_strict_bool(rope_scaling.get("mrope_interleaved", True), "mrope_interleaved"),
            image_token_id=_pick_int("image_token_id", 151655),
            vision_start_token_id=_pick_int("vision_start_token_id", 151652),
            vision_end_token_id=_pick_int("vision_end_token_id", 151653),
            video_token_id=_pick_int("video_token_id", 151656),
            vision_config=vision_cfg,
        )

    def validate(self) -> None:
        if (
            self.hidden_size <= 0
            or self.n_layers <= 0
            or self.n_heads <= 0
            or self.n_kv_heads <= 0
            or self.intermediate_size <= 0
            or self.max_position_embeddings <= 0
            or self.vocab_size <= 0
        ):
            raise ValueError("Text encoder structural dimensions must be positive")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"Text encoder query heads ({self.n_heads}) must be divisible by KV heads ({self.n_kv_heads})"
            )
        if self.head_dim <= 0 or self.head_dim % 2 != 0:
            raise ValueError(f"Text encoder head_dim must be positive and even, got {self.head_dim}")
        if not _is_positive_finite_fp32(self.rms_norm_eps):
            raise ValueError(
                f"Text encoder rms_norm_eps must remain positive and finite in torch.float32, got {self.rms_norm_eps}"
            )
        if not _is_positive_finite_fp32(self.rope_theta):
            raise ValueError(
                f"Text encoder rope_theta must remain positive and finite in torch.float32, got {self.rope_theta}"
            )
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        max_pos = float(min(self.max_position_embeddings, 16384) - 1)
        if not bool((torch.isfinite(inv_freq) & torch.isfinite(inv_freq * max_pos)).all().item()):
            raise ValueError(f"Text encoder rope_theta produces non-finite FP32 rotary frequencies: {self.rope_theta}")
        half = self.head_dim // 2
        if (
            len(self.mrope_section) != 3
            or any(count < 0 for count in self.mrope_section)
            or sum(self.mrope_section) != half
        ):
            raise ValueError(
                f"Text encoder mrope_section must be 3 non-negative ints summing to head_dim // 2 ({half}), "
                f"got {self.mrope_section}"
            )
        if self.mrope_interleaved:
            for index, count in enumerate(self.mrope_section[1:], 1):
                if count > 0 and index + (count - 1) * 3 >= half:
                    raise ValueError(
                        f"Text encoder interleaved mrope_section {self.mrope_section} overflows head_dim // 2 ({half})"
                    )
        vision = self.vision_config
        if (
            vision.depth <= 0
            or vision.hidden_size <= 0
            or vision.num_heads <= 0
            or vision.intermediate_size <= 0
            or vision.patch_size <= 0
            or vision.spatial_merge_size <= 0
            or vision.temporal_patch_size <= 0
            or vision.out_hidden_size <= 0
        ):
            raise ValueError("Text encoder vision dimensions must be positive")
        if vision.in_channels != 3:
            raise ValueError(f"Text encoder vision requires in_channels=3, got {vision.in_channels}")
        if vision.hidden_act not in ("gelu_pytorch_tanh", "gelu", "silu"):
            raise ValueError(f"Unsupported text encoder vision hidden_act: {vision.hidden_act!r}")
        if vision.hidden_size % vision.num_heads != 0:
            raise ValueError(
                f"Text encoder vision hidden_size ({vision.hidden_size}) must be divisible by "
                f"num_heads ({vision.num_heads})"
            )
        vision_head_dim = vision.hidden_size // vision.num_heads
        if vision_head_dim % 4 != 0:
            raise ValueError(f"Text encoder vision head_dim ({vision_head_dim}) must be divisible by 4 for 2D RoPE")
        pos_count = vision.num_position_embeddings
        if pos_count <= 0 or math.isqrt(pos_count) ** 2 != pos_count:
            raise ValueError(
                f"Text encoder vision num_position_embeddings must be a positive perfect square, got {pos_count}"
            )
        deepstack = vision.deepstack_visual_indexes
        if (
            any(not isinstance(idx, int) or isinstance(idx, bool) for idx in deepstack)
            or any(idx < 0 or idx >= vision.depth for idx in deepstack)
            or any(a >= b for a, b in zip(deepstack, deepstack[1:]))
            or len(deepstack) > self.n_layers
        ):
            raise ValueError(
                f"Text encoder vision deepstack_visual_indexes {deepstack} must be strictly increasing integer "
                f"indices in [0, {vision.depth}) with count <= num_hidden_layers ({self.n_layers})"
            )

    def head_split(self, tp_size: int) -> tuple[int, int]:
        if tp_size < 1 or self.n_heads < 1 or self.n_kv_heads < 1:
            raise ValueError("Text encoder head counts and TP size must be positive")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"Text encoder query heads ({self.n_heads}) must be divisible by KV heads ({self.n_kv_heads})"
            )
        if self.n_heads % tp_size != 0:
            raise ValueError("Text encoder query heads must be divisible by tp_size")
        if self.n_kv_heads >= tp_size:
            if self.n_kv_heads % tp_size != 0:
                raise ValueError("Text encoder KV heads must be divisible by tp_size")
            return self.n_heads // tp_size, self.n_kv_heads // tp_size
        if tp_size % self.n_kv_heads != 0:
            raise ValueError("Text encoder TP size must be divisible by replicated KV heads")
        return self.n_heads // tp_size, 1


@dataclass(frozen=True)
class VaeTilingConfig:
    """Pixel-space tile dimensions matching Qwen-Image-2.1 16x spatial VAE."""

    tile_height: int = 512
    tile_width: int = 512
    stride_height: int = 384
    stride_width: int = 384


@dataclass(frozen=True)
class QwenImage21VaeConfig:
    """Configuration for AutoencoderKLQwenImage21."""

    in_channels: int = 4
    out_channels: int = 4
    base_dim: int = 96
    decoder_base_dim: int = 144
    z_dim: int = 64
    num_res_blocks: int = 2
    is_residual: bool = True
    patch_size: int = 1
    scale_factor_spatial: int = 16
    dim_mult: tuple[int, ...] = (1, 2, 4, 8, 8)
    temperal_downsample: tuple[bool, ...] = (False, True, True, True)
    attn_scales: tuple[float, ...] = ()
    latents_mean: tuple[float, ...] = ()
    latents_std: tuple[float, ...] = ()

    @classmethod
    def from_dict(cls, config: Mapping[str, object]) -> QwenImage21VaeConfig:
        raw_patch = config.get("patch_size", 1)
        patch_size = 1 if raw_patch is None else _strict_int(raw_patch, "patch_size")
        return cls(
            in_channels=_strict_int(config.get("in_channels", 4), "in_channels"),
            out_channels=_strict_int(config.get("out_channels", 4), "out_channels"),
            base_dim=_strict_int(config.get("base_dim", 96), "base_dim"),
            decoder_base_dim=_strict_int(config.get("decoder_base_dim", 144), "decoder_base_dim"),
            z_dim=_strict_int(config.get("z_dim", 64), "z_dim"),
            num_res_blocks=_strict_int(config.get("num_res_blocks", 2), "num_res_blocks"),
            is_residual=_strict_bool(config.get("is_residual", True), "is_residual"),
            patch_size=patch_size,
            scale_factor_spatial=_strict_int(config.get("scale_factor_spatial", 16), "scale_factor_spatial"),
            dim_mult=_strict_int_tuple(config.get("dim_mult", (1, 2, 4, 8, 8)), "dim_mult"),
            temperal_downsample=_strict_bool_tuple(
                config.get("temperal_downsample", (False, True, True, True)), "temperal_downsample"
            ),
            attn_scales=_strict_float_tuple(config.get("attn_scales", ()), "attn_scales"),
            latents_mean=_strict_float_tuple(config.get("latents_mean", ()), "latents_mean"),
            latents_std=_strict_float_tuple(config.get("latents_std", ()), "latents_std"),
        )

    def validate(self) -> None:
        if not self.is_residual or self.patch_size != 1:
            raise ValueError("Only residual patch_size=1 QwenImage21 VAE is supported")
        if self.in_channels != 4 or self.out_channels != 4:
            raise ValueError("QwenImage21 VAE requires 4-channel RGBA input/output")
        if self.base_dim <= 0 or self.decoder_base_dim <= 0 or self.z_dim <= 0 or self.num_res_blocks <= 0:
            raise ValueError("QwenImage21 VAE base_dim, decoder_base_dim, z_dim, and num_res_blocks must be positive")
        if len(self.dim_mult) != len(self.temperal_downsample) + 1 or len(self.dim_mult) < 2:
            raise ValueError("Invalid QwenImage21 VAE dim_mult / temperal_downsample layout")
        if any(mult <= 0 for mult in self.dim_mult):
            raise ValueError(f"QwenImage21 VAE dim_mult entries must be positive, got {self.dim_mult}")
        if self.attn_scales:
            raise ValueError("Only empty attn_scales is supported for QwenImage21 VAE")
        spatial_scale = 1 << len(self.temperal_downsample)
        if self.scale_factor_spatial != spatial_scale:
            raise ValueError(f"Expected scale_factor_spatial={spatial_scale}, got {self.scale_factor_spatial}")
        if len(self.latents_mean) != self.z_dim or len(self.latents_std) != self.z_dim:
            raise ValueError("latents_mean and latents_std must match z_dim")
        if any(not math.isfinite(m) for m in self.latents_mean):
            raise ValueError("latents_mean entries must be finite")
        if any(not (math.isfinite(s) and s > 0.0) for s in self.latents_std):
            raise ValueError("latents_std entries must be positive and finite")

        num_stages = len(self.dim_mult)
        in_ch = self.base_dim
        for i, mult in enumerate(self.dim_mult):
            out_ch = self.base_dim * mult
            down = i + 1 < num_stages
            factor_t = 2 if (down and self.temperal_downsample[i]) else 1
            factor_s = 2 if down else 1
            if (in_ch * factor_t * factor_s * factor_s) % out_ch != 0:
                raise ValueError(
                    f"VAE encoder stage {i} channels incompatible with _average_downsample: "
                    f"in_ch={in_ch}, out_ch={out_ch}, factor_t={factor_t}, factor_s={factor_s}"
                )
            in_ch = out_ch

        rev_mult = list(reversed(self.dim_mult))
        rev_temporal = list(reversed(self.temperal_downsample))
        in_ch = self.decoder_base_dim * rev_mult[0]
        for i, mult in enumerate(rev_mult):
            out_ch = self.decoder_base_dim * mult
            if i + 1 < num_stages:
                factor_t = 2 if rev_temporal[i] else 1
                if (out_ch * factor_t * 4) % in_ch != 0:
                    raise ValueError(
                        f"VAE decoder stage {i} channels incompatible with _duplicate_upsample: "
                        f"in_ch={in_ch}, out_ch={out_ch}, factor_t={factor_t}"
                    )
            in_ch = out_ch


__all__ = [
    "QwenImage21ProcessorConfig",
    "QwenImage21TextEncoderConfig",
    "QwenImage21TransformerConfig",
    "QwenImage21VaeConfig",
    "VaeTilingConfig",
]
