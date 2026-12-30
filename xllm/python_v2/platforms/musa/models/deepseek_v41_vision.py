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

import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.logger import logger
from xllm.python_v2.platforms.musa.models.base import lookup_state_tensor
from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops
from xllm.python_v2.platforms.musa.ops.distributed.communication import tp_all_gather, tp_group
from xllm.python_v2.utils.utils import merge_text_config

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict


_VISION_NORM_EPS = 1e-6
_MAX_VIT_CHUNK_PATCHES = 8192
_MAX_ALIGNER_CHUNK_IMAGES = 4
_LOGGED_VISION_MARKERS: set[str] = set()


def _flatten_patch_tensor(tensor: torch.Tensor, channels: int, patch_size: int) -> torch.Tensor:
    if tensor.ndim == 4 and tensor.shape[1:] == (channels, patch_size, patch_size):
        tensor = tensor.flatten(1)
    if tensor.ndim != 2 or tensor.shape[1] != channels * patch_size**2:
        raise ValueError("DSV4.1 pixels must contain flattened or channel-first image patches")
    return tensor


def _has_mk_u8_to_bf16_op() -> bool:
    return hasattr(torch.ops, "xllm_ops") and hasattr(
        torch.ops.xllm_ops, "deepseek_v41_mk_u8_to_bf16_norm_lut"
    )


def _to_device_patches(patches: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if patches.dtype == torch.uint8:
        if device.type == "musa" and dtype == torch.bfloat16 and _has_mk_u8_to_bf16_op():
            u8_dev = patches.contiguous().to(device=device, non_blocking=True)
            if "MK_UINT8_PIXELS" not in _LOGGED_VISION_MARKERS:
                _LOGGED_VISION_MARKERS.add("MK_UINT8_PIXELS")
                logger.info(f"V41_PY_MK_UINT8_PIXELS_ACTIVE shape={tuple(u8_dev.shape)}")
            return ops.deepseek_v41_mk_u8_to_bf16_norm_lut(u8_dev)
        return (((patches.to(device=device, dtype=torch.float32) / 255.0) - 0.5) / 0.5).to(dtype=dtype)
    return patches.to(device=device, dtype=dtype, non_blocking=True)


def _select_image_patches(
    patches: torch.Tensor | Sequence[torch.Tensor],
    img_start: int,
    img_end: int,
    row_start: int,
    row_end: int,
) -> torch.Tensor:
    if isinstance(patches, torch.Tensor):
        return patches[row_start:row_end]
    if img_end - img_start == 1:
        return patches[img_start]
    return torch.cat(list(patches[img_start:img_end]), dim=0)


@dataclass(frozen=True)
class DeepseekV41VisionConfig:
    n_layers: int
    hidden_size: int
    num_heads: int
    intermediate_size: int
    patch_size: int
    num_channels: int
    out_hidden_size: int
    rope_theta: float
    downsample_ratio: int
    head_dim: int

    @property
    def enabled(self) -> bool:
        return self.n_layers > 0

    @classmethod
    def from_dict(cls, config: Mapping[str, object]) -> DeepseekV41VisionConfig:
        vision = config.get("vision_config")
        if vision is None:
            vision = {}
        if not isinstance(vision, Mapping):
            raise TypeError("DeepSeek V4.1 vision_config must be an object")

        def value(flat: str, nested: str, default: int | float) -> int | float | str:
            setting = config.get(flat)
            if setting is None:
                setting = vision.get(nested, default)
            return cast(int | float | str, setting)

        hidden = int(value("mm_hidden_size", "hidden_size", 0))
        heads = int(value("mm_num_attention_heads", "num_attention_heads", 0))
        merged = merge_text_config(config)
        text_hidden = int(cast(int, merged.get("hidden_size", 0)))
        head_dim = int(value("mm_head_dim", "head_dim", hidden // heads if heads else 0))
        result = cls(
            n_layers=int(value("mm_num_hidden_layers", "num_hidden_layers", 0)),
            hidden_size=hidden,
            num_heads=heads,
            intermediate_size=int(value("mm_intermediate_size", "intermediate_size", 0)),
            patch_size=int(value("mm_patch_size", "patch_size", 0)),
            num_channels=int(value("mm_num_channels", "num_channels", 3)),
            out_hidden_size=int(value("mm_projection_dim", "out_hidden_size", text_hidden)),
            rope_theta=float(value("mm_rope_theta", "rope_theta", 10000.0)),
            downsample_ratio=int(value("mm_downsample_ratio", "downsample_ratio", 3)),
            head_dim=head_dim,
        )
        return result

    def __post_init__(self) -> None:
        if self.n_layers == 0:
            return
        if (
            min(
                self.n_layers,
                self.hidden_size,
                self.num_heads,
                self.intermediate_size,
                self.patch_size,
                self.num_channels,
                self.out_hidden_size,
                self.downsample_ratio,
                self.head_dim,
            )
            <= 0
            or self.head_dim % 4
            or self.num_heads * self.head_dim != self.hidden_size
            or not math.isfinite(self.rope_theta)
            or self.rope_theta <= 0
        ):
            raise ValueError(f"Invalid DeepSeek V4.1 vision geometry: {self}")


def _apply_rotary(value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    first, second = value.float().chunk(2, dim=-1)
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1).to(value.dtype)


def _packed_attention(
    query_packed: torch.Tensor, key_packed: torch.Tensor, value_packed: torch.Tensor, lengths: Sequence[int]
) -> torch.Tensor:
    heads, head_dim = query_packed.shape[1:]
    scale = 1.0 / math.sqrt(head_dim)
    attended: list[torch.Tensor] = []
    start = 0
    # Batch adjacent images of the same patch length with their own attention axes.
    for length, run in groupby(lengths):
        count = sum(1 for _ in run)
        end = start + count * length
        query, key, value = (
            tensor[start:end].reshape(count, length, heads, head_dim).transpose(1, 2)
            for tensor in (query_packed, key_packed, value_packed)
        )
        result = F.scaled_dot_product_attention(query, key, value, scale=scale)
        attended.append(result.transpose(1, 2).reshape(end - start, heads * head_dim))
        start = end
    return attended[0] if len(attended) == 1 else torch.cat(attended, dim=0)


class _VisionNorm(nn.Module):
    def __init__(self, hidden_size: int, device: torch.device) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32, device=device), requires_grad=False)

    def forward(self, value: torch.Tensor, fused: bool) -> torch.Tensor:
        if fused:
            return torch.ops.xllm_ops.deepseek_v41_vit_rmsnorm(value.contiguous(), self.weight, _VISION_NORM_EPS)
        value_fp32 = value.float()
        return (
            value_fp32 * torch.rsqrt(value_fp32.square().mean(-1, keepdim=True) + _VISION_NORM_EPS) * self.weight
        ).to(value.dtype)


class _VisionAttention(nn.Module):
    def __init__(self, cfg: DeepseekV41VisionConfig, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.heads = cfg.num_heads
        self.head_dim = cfg.head_dim
        self.wqkv = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size, dtype=dtype, device=device)
        self.wo = nn.Linear(cfg.hidden_size, cfg.hidden_size, dtype=dtype, device=device)

    def forward(
        self,
        value: torch.Tensor,
        residual: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        lengths: Sequence[int],
        fused: bool,
    ) -> torch.Tensor:
        qkv = self.wqkv(value)
        if fused:
            query, key, val = torch.ops.xllm_ops.deepseek_v41_vit_qkv_rope_split(
                qkv.contiguous(), cos, sin, len(lengths), lengths[0], self.heads, self.head_dim
            )
            attention = F.scaled_dot_product_attention(query, key, val, scale=1.0 / math.sqrt(self.head_dim))
            attention = torch.ops.xllm_ops.deepseek_v41_vit_bhsd_to_shd(attention)
            # Keep the donor's BF16 rounding boundary between residual GEMM and bias add.
            return torch.addmm(residual, attention, self.wo.weight.t()).add_(self.wo.bias)
        query, key, val = qkv.reshape(-1, 3, self.heads, self.head_dim).unbind(dim=1)
        attention = _packed_attention(_apply_rotary(query, cos, sin), _apply_rotary(key, cos, sin), val, lengths)
        return residual + self.wo(attention)


class _VisionMlp(nn.Module):
    def __init__(self, cfg: DeepseekV41VisionConfig, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.w1 = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=False, dtype=dtype, device=device)
        self.w2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False, dtype=dtype, device=device)

    def forward(self, value: torch.Tensor, residual: torch.Tensor, fused: bool) -> torch.Tensor:
        projected = self.w1(value)
        if fused and projected.shape[1] % 16 == 0:
            activated = torch.ops.xllm_ops.deepseek_v41_vit_swiglu(projected.contiguous())
        else:
            gate, up = projected.float().chunk(2, dim=-1)
            activated = (F.silu(gate) * up).to(projected.dtype)
        if fused:
            return torch.addmm(residual, activated, self.w2.weight.t())
        return residual + self.w2(activated)


class _VisionBlock(nn.Module):
    def __init__(self, cfg: DeepseekV41VisionConfig, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.norm1 = _VisionNorm(cfg.hidden_size, device)
        self.attn = _VisionAttention(cfg, dtype, device)
        self.norm2 = _VisionNorm(cfg.hidden_size, device)
        self.mlp = _VisionMlp(cfg, dtype, device)

    def forward(
        self, value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, lengths: Sequence[int], fused: bool
    ) -> torch.Tensor:
        value = self.attn(self.norm1(value, fused), value, cos, sin, lengths, fused)
        return self.mlp(self.norm2(value, fused), value, fused)


class _VisionTower(nn.Module):
    def __init__(self, cfg: DeepseekV41VisionConfig, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.patch_embed = nn.Linear(cfg.num_channels * cfg.patch_size**2, cfg.hidden_size, dtype=dtype, device=device)
        self.blocks = nn.ModuleList(_VisionBlock(cfg, dtype, device) for _ in range(cfg.n_layers))
        self.norm = _VisionNorm(cfg.hidden_size, device)
        rope_dim = cfg.head_dim // 2
        inv_freq = torch.pow(
            cfg.rope_theta, -torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._rope_cache: dict[tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

    def _rope_cos_sin(self, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (height, width, self.inv_freq.device)
        cached = self._rope_cache.get(key)
        if cached is None:
            height_pos = torch.arange(height, dtype=torch.float32, device=self.inv_freq.device)
            width_pos = torch.arange(width, dtype=torch.float32, device=self.inv_freq.device)
            height_grid = height_pos.unsqueeze(1).expand(height, width)
            width_grid = width_pos.unsqueeze(0).expand(height, width)
            frequencies = (
                torch.stack((height_grid, width_grid), dim=-1).view(-1, 2, 1) * self.inv_freq
            ).flatten(1)
            cached = (frequencies.cos().unsqueeze(1).contiguous(), frequencies.sin().unsqueeze(1).contiguous())
            self._rope_cache[key] = cached
        return cached

    def forward(self, patches: torch.Tensor, grids: Sequence[tuple[int, int]]) -> torch.Tensor:
        lengths = [height * width for height, width in grids]
        fused = patches.device.type == "musa" and patches.dtype == torch.bfloat16 and len(set(grids)) == 1
        if fused or len(grids) == 1:
            cos, sin = self._rope_cos_sin(*grids[0])
        else:
            pairs = [self._rope_cos_sin(height, width) for height, width in grids]
            cos = torch.cat([part[0] for part in pairs], dim=0)
            sin = torch.cat([part[1] for part in pairs], dim=0)
        value = self.patch_embed(patches)
        use_fused_res_norm = (
            fused
            and len(self.blocks) > 0
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_vit_add_bias_rmsnorm_inplace")
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_mk_vit_add_rmsnorm_inplace")
        )
        if use_fused_res_norm:
            carried = self.blocks[0].norm1(value, True)
            for idx, block in enumerate(self.blocks):
                qkv = block.attn.wqkv(carried)
                query, key, val = torch.ops.xllm_ops.deepseek_v41_vit_qkv_rope_split(
                    qkv.contiguous(), cos, sin, len(lengths), lengths[0], block.attn.heads, block.attn.head_dim
                )
                attention = F.scaled_dot_product_attention(query, key, val, scale=1.0 / math.sqrt(block.attn.head_dim))
                attention = torch.ops.xllm_ops.deepseek_v41_vit_bhsd_to_shd(attention)
                value = torch.addmm(value, attention, block.attn.wo.weight.t())
                norm2_out = ops.deepseek_v41_vit_add_bias_rmsnorm_inplace(
                    value, block.attn.wo.bias, block.norm2.weight, _VISION_NORM_EPS
                )
                projected = block.mlp.w1(norm2_out)
                if projected.shape[1] % 16 == 0:
                    activated = torch.ops.xllm_ops.deepseek_v41_vit_swiglu(projected.contiguous())
                else:
                    gate, up = projected.float().chunk(2, dim=-1)
                    activated = (F.silu(gate) * up).to(projected.dtype)
                mlp_out = torch.mm(activated, block.mlp.w2.weight.t())
                next_weight = self.blocks[idx + 1].norm1.weight if idx + 1 < len(self.blocks) else self.norm.weight
                carried = ops.deepseek_v41_mk_vit_add_rmsnorm_inplace(
                    value, mlp_out, next_weight, _VISION_NORM_EPS
                )
            if "MK_VIT_FUSED_RES_NORM" not in _LOGGED_VISION_MARKERS:
                _LOGGED_VISION_MARKERS.add("MK_VIT_FUSED_RES_NORM")
                logger.info(f"V41_PY_MK_VIT_FUSED_RES_NORM_ACTIVE layers={len(self.blocks)}")
            return carried
        for block in self.blocks:
            value = block(value, cos, sin, lengths, fused)
        return self.norm(value, fused)


class _SpatialAligner(nn.Module):
    def __init__(self, cfg: DeepseekV41VisionConfig, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.ratio = cfg.downsample_ratio
        self.w1 = nn.Linear(cfg.hidden_size * self.ratio**2, cfg.out_hidden_size, dtype=dtype, device=device)
        self.w2 = nn.Linear(cfg.out_hidden_size, cfg.out_hidden_size, dtype=dtype, device=device)

    def forward(self, parts: Sequence[torch.Tensor], grids: Sequence[tuple[int, int]]) -> list[torch.Tensor]:
        windows = [
            self._spatial_windows(part, height, width) for part, (height, width) in zip(parts, grids, strict=True)
        ]
        aligned = self.w2(F.gelu(self.w1(torch.cat(windows, dim=0))))
        return list(aligned.split([window.shape[0] for window in windows], dim=0))

    def _spatial_windows(self, value: torch.Tensor, height: int, width: int) -> torch.Tensor:
        ratio = self.ratio
        rows = (height + ratio - 1) // ratio
        cols = (width + ratio - 1) // ratio
        channels = value.shape[-1]
        features = value.reshape(height, width, channels).permute(2, 0, 1)
        if height % ratio or width % ratio:
            features = F.pad(features, (0, cols * ratio - width, 0, rows * ratio - height))
        # The aligner checkpoint flattens each receptive field in C, H, W order.
        features = features.reshape(channels, rows, ratio, cols, ratio).permute(1, 3, 0, 2, 4)
        return features.reshape(rows * cols, channels * ratio * ratio)


class DeepseekV41Vision(nn.Module):
    """Python MUSA ViT and spatial aligner for the native DSV4.1 image layout."""

    unconcatenated_input_keys: tuple[str, ...] = ("pixel_values",)

    def __init__(
        self, cfg: DeepseekV41VisionConfig, dtype: torch.dtype, device: torch.device, *, tp_size: int = 1
    ) -> None:
        super().__init__()
        if not cfg.enabled or tp_size < 1:
            raise ValueError("An enabled vision config and positive TP size are required")
        self.cfg = cfg
        self.tp_size = tp_size
        self.vision = _VisionTower(cfg, dtype, device)
        self.aligner = _SpatialAligner(cfg, dtype, device)
        self.image_start = nn.Parameter(
            torch.empty(cfg.out_hidden_size, dtype=dtype, device=device), requires_grad=False
        )
        self.image_newline = nn.Parameter(
            torch.empty(cfg.out_hidden_size, dtype=dtype, device=device), requires_grad=False
        )
        self.image_end = nn.Parameter(torch.empty(cfg.out_hidden_size, dtype=dtype, device=device), requires_grad=False)
        self.requires_grad_(False)
        self._image_block_index_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}
        self._markers_cache: tuple[tuple[torch.device, torch.dtype, int, int, int], torch.Tensor] | None = None
        self._vit_graphs: OrderedDict[
            tuple[int, int, int, bool], tuple[object, torch.Tensor, torch.Tensor]
        ] = OrderedDict()
        self._vit_graph_pool: object | None = None
        self._vit_graph_stream: object | None = None
        self._vit_graph_max_entries = 128
        self._vit_graph_captured_logged = 0

    @torch.no_grad()
    def load_weights(self, state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict]) -> None:
        missing: list[str] = []
        for name, parameter in self.named_parameters():
            checkpoint_name = name.replace("vision.patch_embed.", "vision.patch_embed.proj.", 1)
            value = lookup_state_tensor(state_dicts, checkpoint_name)
            if value is None:
                value = lookup_state_tensor(state_dicts, f"model.{checkpoint_name}")
            if value is None:
                missing.append(checkpoint_name)
                continue
            if checkpoint_name == "vision.patch_embed.proj.weight" and value.ndim == 4:
                shape = (self.cfg.hidden_size, self.cfg.num_channels, self.cfg.patch_size, self.cfg.patch_size)
                if value.shape != shape:
                    raise ValueError(
                        f"Invalid DSV4.1 patch projection shape: expected {shape}, got {tuple(value.shape)}"
                    )
                value = value.flatten(1)
            if value.shape != parameter.shape:
                raise ValueError(
                    f"Invalid DSV4.1 vision weight {checkpoint_name}: expected {tuple(parameter.shape)}, "
                    f"got {tuple(value.shape)}"
                )
            parameter.copy_(value)
        if missing:
            raise ValueError(f"Missing DSV4.1 vision weights ({len(missing)}): {', '.join(missing[:4])}")
        self._markers_cache = None

    def _get_markers(self) -> torch.Tensor:
        key = (
            self.image_start.device,
            self.image_start.dtype,
            self.image_start.data_ptr(),
            self.image_newline.data_ptr(),
            self.image_end.data_ptr(),
        )
        cached = self._markers_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        markers = torch.stack((self.image_start, self.image_newline, self.image_end))
        self._markers_cache = (key, markers)
        return markers

    @torch.no_grad()
    def forward(
        self, pixel_values: torch.Tensor | Sequence[torch.Tensor], image_grid_thw: torch.Tensor
    ) -> list[torch.Tensor]:
        """Encode packed patches, returning one feature tensor per input image."""
        channels = self.cfg.num_channels
        patch_size = self.cfg.patch_size
        if image_grid_thw.ndim not in (1, 2) or image_grid_thw.shape[-1] < 2:
            raise ValueError("DSV4.1 image grid must contain at least height and width")
        grid = image_grid_thw.reshape(-1, image_grid_thw.shape[-1])[:, -2:].to(device="cpu", dtype=torch.int64)
        grids = [(height, width) for height, width in grid.tolist()]
        if any(height < 1 or width < 1 for height, width in grids):
            raise ValueError("DSV4.1 image grid dimensions must be positive")
        lengths = [height * width for height, width in grids]
        patches: torch.Tensor | list[torch.Tensor]
        if isinstance(pixel_values, torch.Tensor):
            patches = _flatten_patch_tensor(pixel_values, channels, patch_size)
            if sum(lengths) != patches.shape[0]:
                raise ValueError("DSV4.1 image grid and patch count do not match")
        else:
            patches = [_flatten_patch_tensor(item, channels, patch_size) for item in pixel_values]
            if len(patches) == len(lengths) and all(
                item.shape[0] == length for item, length in zip(patches, lengths, strict=True)
            ):
                if "MK_ZERO_COPY_MM_PIXELS" not in _LOGGED_VISION_MARKERS and len(patches) > 1:
                    _LOGGED_VISION_MARKERS.add("MK_ZERO_COPY_MM_PIXELS")
                    logger.info(f"V41_PY_MK_ZERO_COPY_MM_PIXELS_ACTIVE imgs={len(patches)}")
            else:
                patches = torch.cat(patches, dim=0) if patches else torch.empty((0, channels * patch_size**2))
                if sum(lengths) != patches.shape[0]:
                    raise ValueError("DSV4.1 image grid and patch count do not match")
        if not grids:
            return []
        markers = self._get_markers()
        ratio = self.cfg.downsample_ratio
        if len(grids) > 1 and len(set(grids)) > 1:
            return self._forward_mixed_grids(patches, grids, lengths, markers, ratio)
        aligned = self._encode_and_align_uniform(patches, grids, lengths)
        return [
            self._image_block(features, markers, (height + ratio - 1) // ratio, (width + ratio - 1) // ratio)
            for features, (height, width) in zip(aligned, grids, strict=True)
        ]

    def _copy_raw_to_static_in(
        self,
        static_in: torch.Tensor,
        patches: torch.Tensor | Sequence[torch.Tensor],
        img_start: int,
        img_end: int,
        patch_rows: int,
    ) -> None:
        if isinstance(patches, torch.Tensor):
            src = patches[img_start * patch_rows : img_end * patch_rows]
            if not src.is_contiguous():
                src = src.contiguous()
            static_in.copy_(src, non_blocking=True)
            return
        num_imgs = img_end - img_start
        if num_imgs == 1:
            src = patches[img_start]
            if not src.is_contiguous():
                src = src.contiguous()
            static_in.copy_(src, non_blocking=True)
            return
        for i in range(num_imgs):
            src = patches[img_start + i]
            if not src.is_contiguous():
                src = src.contiguous()
            static_in[i * patch_rows : (i + 1) * patch_rows].copy_(src, non_blocking=True)

    def _encode_and_align_uniform_graph(
        self,
        patches: torch.Tensor | Sequence[torch.Tensor],
        img_start: int,
        img_end: int,
        height: int,
        width: int,
        out_dst: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = self.image_start.device
        dtype = self.image_start.dtype
        num_imgs = img_end - img_start
        patch_rows = height * width
        sub_grids = [(height, width)] * num_imgs
        if isinstance(patches, torch.Tensor):
            all_u8 = patches.dtype == torch.uint8
        else:
            all_u8 = all(patches[i].dtype == torch.uint8 for i in range(img_start, img_end))
        use_u8_in_graph = (
            all_u8
            and device.type == "musa"
            and dtype == torch.bfloat16
            and _has_mk_u8_to_bf16_op()
        )
        can_graph = (
            device.type == "musa"
            and dtype == torch.bfloat16
            and 1 <= num_imgs <= _MAX_ALIGNER_CHUNK_IMAGES
            and num_imgs * patch_rows <= _MAX_VIT_CHUNK_PATCHES
            and not (hasattr(torch.musa, "is_current_stream_capturing") and torch.musa.is_current_stream_capturing())
        )
        if not can_graph:
            sub_raw = _select_image_patches(patches, img_start, img_end, img_start * patch_rows, img_end * patch_rows)
            sub_patches = _to_device_patches(sub_raw, device, dtype)
            vit_out = self.vision(sub_patches, sub_grids)
            parts = [vit_out] if num_imgs == 1 else list(vit_out.split([patch_rows] * num_imgs, dim=0))
            aligned_cat = torch.cat(self.aligner(parts, sub_grids), dim=0)
            if out_dst is not None:
                out_dst.copy_(aligned_cat)
                return out_dst
            return aligned_cat

        key = (height, width, num_imgs, use_u8_in_graph)
        cached = self._vit_graphs.get(key)
        if cached is not None:
            self._vit_graphs.move_to_end(key)
            graph, static_in, static_out = cached
            if use_u8_in_graph:
                self._copy_raw_to_static_in(static_in, patches, img_start, img_end, patch_rows)
            else:
                sub_raw = _select_image_patches(
                    patches, img_start, img_end, img_start * patch_rows, img_end * patch_rows
                )
                static_in.copy_(_to_device_patches(sub_raw, device, dtype))
            with torch.inference_mode():
                graph.replay()
            if out_dst is not None:
                out_dst.copy_(static_out)
                return out_dst
            return static_out.clone()

        import xllm_runtime

        self.vision._rope_cos_sin(height, width)
        in_cols = self.cfg.num_channels * self.cfg.patch_size**2
        if use_u8_in_graph:
            static_in = torch.empty((num_imgs * patch_rows, in_cols), dtype=torch.uint8, device=device)
            self._copy_raw_to_static_in(static_in, patches, img_start, img_end, patch_rows)
            if "MK_UINT8_PIXELS" not in _LOGGED_VISION_MARKERS:
                _LOGGED_VISION_MARKERS.add("MK_UINT8_PIXELS")
                logger.info(f"V41_PY_MK_UINT8_PIXELS_ACTIVE shape={tuple(static_in.shape)}")
        else:
            sub_raw = _select_image_patches(patches, img_start, img_end, img_start * patch_rows, img_end * patch_rows)
            static_in = _to_device_patches(sub_raw, device, dtype).contiguous().clone()

        def _graph_body() -> torch.Tensor:
            bf16_in = ops.deepseek_v41_mk_u8_to_bf16_norm_lut(static_in) if use_u8_in_graph else static_in
            vit_out = self.vision(bf16_in, sub_grids)
            parts = [vit_out] if num_imgs == 1 else list(vit_out.split([patch_rows] * num_imgs, dim=0))
            aligned_list = self.aligner(parts, sub_grids)
            return aligned_list[0] if num_imgs == 1 else torch.cat(aligned_list, dim=0)

        caller = torch.musa.current_stream(device)
        if self._vit_graph_stream is None:
            self._vit_graph_stream = torch.musa.Stream(device=device)
        if self._vit_graph_pool is None:
            self._vit_graph_pool = torch.musa.graph_pool_handle()
        cap_stream = self._vit_graph_stream
        cap_stream.wait_stream(caller)
        dev_idx = device.index if device.index is not None else torch.musa.current_device()
        graph = torch.musa.MUSAGraph()
        with torch.inference_mode():
            with torch.musa.stream(cap_stream):
                _ = _graph_body()
            cap_stream.synchronize()
            with (
                torch.musa.stream(cap_stream),
                xllm_runtime.DeviceCaptureGuard(dev_idx),
                torch.musa.graph(
                    graph,
                    pool=self._vit_graph_pool,
                    stream=cap_stream,
                    capture_error_mode="thread_local",
                ),
            ):
                static_out = _graph_body()
            cap_stream.synchronize()
            while len(self._vit_graphs) >= self._vit_graph_max_entries:
                self._vit_graphs.popitem(last=False)
            self._vit_graphs[key] = (graph, static_in, static_out)
            if self._vit_graph_captured_logged < 16:
                self._vit_graph_captured_logged += 1
                marker_name = "V41_PY_MK_VIT_1IMG_GRAPH_CAPTURED" if num_imgs == 1 else "V41_PY_MK_VIT_MULTI_IMG_GRAPH_CAPTURED"
                logger.info(
                    f"{marker_name} grid={height}x{width} imgs={num_imgs} "
                    f"u8={int(use_u8_in_graph)} patches={static_in.size(0)} out_rows={static_out.size(0)}"
                )
            caller.wait_stream(cap_stream)
            graph.replay()
        if out_dst is not None:
            out_dst.copy_(static_out)
            return out_dst
        return static_out.clone()

    def _forward_mixed_grids(
        self,
        patches: torch.Tensor | Sequence[torch.Tensor],
        grids: Sequence[tuple[int, int]],
        lengths: Sequence[int],
        markers: torch.Tensor,
        ratio: int,
    ) -> list[torch.Tensor]:
        device = self.image_start.device
        dtype = self.image_start.dtype
        offsets: list[int] = []
        off = 0
        for length in lengths:
            offsets.append(off)
            off += length

        def _encode_single(idx: int) -> torch.Tensor:
            height, width = grids[idx]
            length = lengths[idx]
            sub_raw = _select_image_patches(patches, idx, idx + 1, offsets[idx], offsets[idx] + length)
            if device.type == "musa" and dtype == torch.bfloat16:
                aligned = self._encode_and_align_uniform_graph(sub_raw, 0, 1, height, width)
            else:
                sub_patches = _to_device_patches(sub_raw, device, dtype)
                vit_out = self.vision(sub_patches, [(height, width)])
                aligned = self.aligner([vit_out], [(height, width)])[0]
            return self._image_block(aligned, markers, (height + ratio - 1) // ratio, (width + ratio - 1) // ratio)

        if device.type != "musa" or self.tp_size == 1 or len(grids) < 2:
            return [_encode_single(idx) for idx in range(len(grids))]

        # Balance mixed-aspect-ratio images across TP ranks via deterministic LPT bin-packing.
        rank = tp_group(device).rank()
        block_rows = [
            ((h + ratio - 1) // ratio) * (((w + ratio - 1) // ratio) + 1) + 2 for h, w in grids
        ]
        rank_loads = [0] * self.tp_size
        rank_indices: list[list[int]] = [[] for _ in range(self.tp_size)]
        for idx in sorted(range(len(grids)), key=lambda i: (-lengths[i], i)):
            target_rank = min(range(self.tp_size), key=lambda r: (rank_loads[r], r))
            rank_indices[target_rank].append(idx)
            rank_loads[target_rank] += lengths[idx]

        rank_total_rows = [sum(block_rows[i] for i in idxs) for idxs in rank_indices]
        max_rank_rows = max(rank_total_rows)
        local = self.image_start.new_zeros((max_rank_rows, self.cfg.out_hidden_size))
        my_indices = rank_indices[rank]
        if my_indices:
            # Group same-grid images on this rank to reuse batched uniform ViT graphs.
            by_grid: dict[tuple[int, int], list[int]] = {}
            for idx in my_indices:
                by_grid.setdefault(grids[idx], []).append(idx)
            encoded_by_idx: dict[int, torch.Tensor] = {}
            for (h, w), group_idxs in by_grid.items():
                patch_rows = h * w
                group_raw = [
                    _select_image_patches(patches, i, i + 1, offsets[i], offsets[i] + patch_rows)
                    for i in group_idxs
                ]
                aligned_parts = self._encode_uniform_chunked(group_raw, [(h, w)] * len(group_idxs), patch_rows)
                rows_r = (h + ratio - 1) // ratio
                cols_r = (w + ratio - 1) // ratio
                for idx_i, aligned_i in zip(group_idxs, aligned_parts, strict=True):
                    encoded_by_idx[idx_i] = self._image_block(aligned_i, markers, rows_r, cols_r)
            cursor = 0
            for idx in my_indices:
                blk = encoded_by_idx[idx]
                local[cursor : cursor + blk.size(0)].copy_(blk)
                cursor += blk.size(0)

        gathered = tp_all_gather(local, dim=0, world_size=self.tp_size)
        outputs: list[torch.Tensor | None] = [None] * len(grids)
        for r, idxs in enumerate(rank_indices):
            cursor = r * max_rank_rows
            for idx in idxs:
                r_cnt = block_rows[idx]
                outputs[idx] = gathered[cursor : cursor + r_cnt].contiguous()
                cursor += r_cnt
        return [cast(torch.Tensor, item) for item in outputs]

    def _encode_uniform_chunked(
        self,
        patches: torch.Tensor | Sequence[torch.Tensor],
        grids: Sequence[tuple[int, int]],
        patch_rows: int,
        out_dst: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        device = self.image_start.device
        dtype = self.image_start.dtype
        height, width = grids[0]
        use_graph = (
            isinstance(device, torch.device)
            and device.type == "musa"
            and dtype == torch.bfloat16
            and hasattr(self, "_vit_graphs")
            and hasattr(self, "cfg")
        )
        out_rows = 0
        if use_graph or out_dst is not None:
            ratio = self.cfg.downsample_ratio
            out_rows = ((height + ratio - 1) // ratio) * ((width + ratio - 1) // ratio)
        num_imgs = len(grids)
        if num_imgs >= 2 and device.type == "musa" and "MK_VIT_BATCH_MULTI_IMG" not in _LOGGED_VISION_MARKERS:
            _LOGGED_VISION_MARKERS.add("MK_VIT_BATCH_MULTI_IMG")
            logger.info(f"V41_PY_MK_VIT_BATCH_MULTI_IMG_ACTIVE local_imgs={num_imgs} patch_rows={patch_rows}")
        step_imgs = max(1, _MAX_VIT_CHUNK_PATCHES // max(1, patch_rows))
        align_step = min(step_imgs, _MAX_ALIGNER_CHUNK_IMAGES)
        aligned_all: list[torch.Tensor] = []
        for start in range(0, num_imgs, align_step):
            end = min(start + align_step, num_imgs)
            chunk_dst = (
                out_dst[start * out_rows : end * out_rows] if out_dst is not None else None
            )
            if use_graph:
                aligned_cat = self._encode_and_align_uniform_graph(
                    patches, start, end, height, width, out_dst=chunk_dst
                )
                if out_dst is None:
                    if end - start == 1:
                        aligned_all.append(aligned_cat)
                    else:
                        aligned_all.extend(aligned_cat.split([out_rows] * (end - start), dim=0))
            else:
                sub_raw = _select_image_patches(patches, start, end, start * patch_rows, end * patch_rows)
                sub_patches = _to_device_patches(sub_raw, device, dtype)
                sub_grids = grids[start:end]
                vit_out = self.vision(sub_patches, sub_grids)
                chunk_aligned = self.aligner(vit_out.split([patch_rows] * (end - start), dim=0), sub_grids)
                if chunk_dst is not None:
                    chunk_dst.copy_(torch.cat(chunk_aligned, dim=0))
                else:
                    aligned_all.extend(chunk_aligned)
        return aligned_all

    def _encode_and_align_uniform(
        self,
        patches: torch.Tensor | Sequence[torch.Tensor],
        grids: Sequence[tuple[int, int]],
        lengths: Sequence[int],
    ) -> list[torch.Tensor]:
        del lengths
        device = self.image_start.device
        first_height, first_width = grids[0]
        patch_rows = first_height * first_width
        if device.type != "musa" or self.tp_size == 1 or len(grids) < 2:
            return self._encode_uniform_chunked(patches, grids, patch_rows)
        # Same-grid images can be divided across TP ranks without splitting attention.
        rank = tp_group(device).rank()
        images_per_rank = (len(grids) + self.tp_size - 1) // self.tp_size
        begin = rank * images_per_rank
        end = min(begin + images_per_rank, len(grids))
        ratio = self.cfg.downsample_ratio
        out_rows = ((first_height + ratio - 1) // ratio) * ((first_width + ratio - 1) // ratio)
        local = self.image_start.new_zeros((images_per_rank * out_rows, self.cfg.out_hidden_size))
        if begin < end:
            part: torch.Tensor | Sequence[torch.Tensor] = (
                patches[begin * patch_rows : end * patch_rows]
                if isinstance(patches, torch.Tensor)
                else patches[begin:end]
            )
            self._encode_uniform_chunked(
                part,
                grids[begin:end],
                patch_rows,
                out_dst=local[: (end - begin) * out_rows],
            )
        gathered = tp_all_gather(local, dim=0, world_size=self.tp_size)
        return list(gathered[: len(grids) * out_rows].contiguous().split(out_rows, dim=0))

    def _image_block(self, features: torch.Tensor, markers: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        # Native MUSA assigns features in reading order. Compressor alignment pads
        # stay out of these rows and keep their text embedding via the runner mask.
        table = torch.cat((features, markers), dim=0)
        key = (rows, cols, table.device)
        index_tensor = self._image_block_index_cache.get(key)
        if index_tensor is None:
            count = rows * cols
            indices = [count]
            for row in range(rows):
                indices.extend(range(row * cols, (row + 1) * cols))
                indices.append(count + 1)
            indices.append(count + 2)
            index_tensor = torch.tensor(indices, dtype=torch.int64, device=table.device)
            self._image_block_index_cache[key] = index_tensor
        return table.index_select(0, index_tensor)
