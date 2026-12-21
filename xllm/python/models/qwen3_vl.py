# Copyright 2025-2026 The xLLM Authors.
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

"""Qwen3-VL multimodal model (Python model executor target).

Architecture: ViT with deepstack feature extraction + Qwen3 LLM with
deepstack residual injection at the first N decoder layers.

Deepstack flow:
  pixel_values → ViT blocks → [intermediate layers 8,16,24] → deepstack_merger_list
                → main merger → cat([main, ds_0, ds_1, ds_2])
  → split into main + multiscale
  → main: masked_scatter into text embeds at image_token positions
  → multiscale: scattered into zero tensors → injected as residual at LLM layers 0,1,2
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python import kernels
from xllm.python.layers import (
    ColumnParallelLinear,
    HiddenParallelEmbedding,
    RMSNorm,
    RotaryEmbedding,
    RowParallelLinear,
)
from xllm.python.model_executor.cp_utils import cp_merge_rows, cp_shard_positions, cp_shard_rows
from xllm.python.model_executor.forward_context import ForwardContext, get_forward_context
from xllm.python.model_loader import (
    ParallelLoadContext,
    ScopedWeightLoader,
    StateDictLike,
    load_causal_lm_weights,
)
from xllm.python.models.base import PyModelBase, pick_config_value
from xllm.python.models.multimodal import (
    EncoderOutputs,
    EncoderTokenCounts,
    MultimodalData,
    MultimodalInputs,
    encode_batched_vision,
    merge_multimodal_embeddings,
)
from xllm.python.models.qwen3 import (
    Qwen3Config,
    Qwen3DecoderLayer,
)
from xllm.python.models.vision_parallel import (
    EncoderParallelConfig,
    EncoderParallelMode,
    SequenceParallelLayout,
    VisionBatchContext,
    VisionParallelRunner,
    VisionParallelSpec,
    build_cu_seqlens_end,
    build_spatial_merge_pos_ids,
    shard_sequence_tensor,
    vision_varlen_attention,
)

# ---------------------------------------------------------------------------
# Vision config
# ---------------------------------------------------------------------------


@dataclass
class Qwen3VLVisionConfig:
    """Configuration for the Qwen3-VL vision tower."""

    deepstack_visual_indexes: list[int] = field(default_factory=lambda: [8, 16, 24])
    depth: int = 27
    hidden_size: int = 1152
    num_heads: int = 16
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    intermediate_size: int = 4304
    out_hidden_size: int = 5120
    in_channels: int = 3
    hidden_act: str = "gelu_pytorch_tanh"
    num_position_embeddings: int = 2304
    tp_size: int = 1
    tp_rank: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> Qwen3VLVisionConfig:
        # PyCausalLM passes a flat ModelArgs dict (per REGISTER_MODEL_ARGS in
        # models/vlm/qwen3_vl.h): vision fields carry the ``mm_`` prefix. Fall
        # back to the nested HF ``vision_config.*`` layout for standalone tests.
        return cls(
            deepstack_visual_indexes=list(
                pick_config_value(
                    d,
                    "mm_deepstack_visual_indexes",
                    "deepstack_visual_indexes",
                    default=[8, 16, 24],
                )
            ),
            depth=int(pick_config_value(d, "mm_num_hidden_layers", "depth", default=27)),
            hidden_size=int(pick_config_value(d, "mm_hidden_size", "hidden_size", default=1152)),
            num_heads=int(pick_config_value(d, "mm_num_attention_heads", "num_heads", default=16)),
            patch_size=int(pick_config_value(d, "mm_patch_size", "patch_size", default=16)),
            temporal_patch_size=int(pick_config_value(d, "mm_temporal_patch_size", "temporal_patch_size", default=2)),
            spatial_merge_size=int(pick_config_value(d, "mm_spatial_merge_size", "spatial_merge_size", default=2)),
            intermediate_size=int(pick_config_value(d, "mm_intermediate_size", "intermediate_size", default=4304)),
            out_hidden_size=int(pick_config_value(d, "mm_projection_dim", "out_hidden_size", default=5120)),
            in_channels=int(pick_config_value(d, "mm_num_channels", "in_channels", default=3)),
            hidden_act=str(pick_config_value(d, "mm_hidden_act", "hidden_act", default="gelu_pytorch_tanh")),
            num_position_embeddings=int(
                pick_config_value(
                    d,
                    "mm_num_position_embeddings",
                    "num_position_embeddings",
                    default=2304,
                )
            ),
        )


# ---------------------------------------------------------------------------
# Shared vision-tower weight loading
# ---------------------------------------------------------------------------


def load_qwen3_vl_vision_weights(
    vision_model: nn.Module,
    weights: ScopedWeightLoader,
    *,
    depth: int,
    deepstack_levels: int,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> None:
    """Load a Qwen3-VL vision tower (replicated or TP-sharded across ranks).

    The key layout belongs to ``Qwen3VLVisionTransformer``, so every host that
    reuses that module shares this table. ``deepstack_levels`` is 0 for hosts
    whose checkpoint carries no DeepStack mergers (Qwen3.5).
    """
    params: dict[str, torch.Tensor] = dict(vision_model.named_parameters())

    def require(param_name: str, ckpt_name: str | None = None) -> str:
        source = ckpt_name or param_name
        if not weights.has(source):
            raise KeyError(f"checkpoint is missing vision tensor {source!r} required by parameter {param_name!r}")
        return source

    def copy(param_name: str, ckpt_name: str | None = None, *, dim: int | None = None) -> None:
        source = require(param_name, ckpt_name)
        if tp_size <= 1 or dim is None:
            weights.load_tensor(params[param_name], source)
        else:
            weights.load_tensor(params[param_name], source, dim=dim, rank=tp_rank, world_size=tp_size)

    def copy_qkv(param_name: str) -> None:
        source = require(param_name)
        if tp_size <= 1:
            weights.load_tensor(params[param_name], source)
        else:
            weights.load_packed_tensor(params[param_name], source, 3, rank=tp_rank, world_size=tp_size)

    def copy_merger(prefix: str) -> None:
        copy(f"{prefix}norm.weight")
        copy(f"{prefix}norm.bias")
        copy(f"{prefix}linear_fc1.weight", dim=0)
        copy(f"{prefix}linear_fc1.bias", dim=0)
        copy(f"{prefix}linear_fc2.weight", dim=1)
        copy(f"{prefix}linear_fc2.bias")

    copy("patch_embed.weight", "patch_embed.proj.weight")
    copy("patch_embed.bias", "patch_embed.proj.bias")
    copy("pos_embed.weight")

    for i in range(depth):
        p = f"blocks.{i}."
        copy(f"{p}norm1.weight")
        copy(f"{p}norm1.bias")
        copy(f"{p}norm2.weight")
        copy(f"{p}norm2.bias")
        copy_qkv(f"{p}attn.qkv.weight")
        copy_qkv(f"{p}attn.qkv.bias")
        copy(f"{p}attn.proj.weight", dim=1)
        copy(f"{p}attn.proj.bias")
        copy(f"{p}mlp.linear_fc1.weight", dim=0)
        copy(f"{p}mlp.linear_fc1.bias", dim=0)
        copy(f"{p}mlp.linear_fc2.weight", dim=1)
        copy(f"{p}mlp.linear_fc2.bias")
    copy_merger("merger.")
    for i in range(deepstack_levels):
        copy_merger(f"deepstack_merger_list.{i}.")


# ---------------------------------------------------------------------------
# Vision rotary position embedding helpers
# ---------------------------------------------------------------------------


class Qwen3VLVisionRotaryEmbedding(nn.Module):
    """Pre-computed cos/sin cache for the 2-D vision rotary.

    Uses ``partial_rotary_factor = 0.5`` (only the first ``head_dim // 2``
    dimensions of each head are rotated).  The rotary dimension is further
    split into two halves: the first half encodes the *height* position and
    the second half encodes the *width* position (2-D rotary).
    """

    cos_cache: torch.Tensor
    sin_cache: torch.Tensor

    def __init__(
        self,
        head_dim: int,
        max_position: int = 8192,
        theta: float = 10000.0,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.rotary_dim = head_dim // 2  # partial_rotary_factor = 0.5
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32, device=device) / self.rotary_dim)
        )
        t = torch.arange(max_position, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)  # (max_position, rotary_dim // 2)
        cos = freqs.cos()
        sin = freqs.sin()
        if dtype is not None:
            cos = cos.to(dtype)
            sin = sin.to(dtype)
        self.register_buffer("cos_cache", cos.contiguous(), persistent=False)
        self.register_buffer("sin_cache", sin.contiguous(), persistent=False)

    def forward(self, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Index the cache by 2-D position ids.

        Args:
            pos_ids: ``(total_tokens, 2)`` — (h_pos, w_pos) per token.

        Returns:
            ``(cos, sin)`` each of shape ``(total_tokens, rotary_dim)``.
        """
        # cos_cache[pos_ids]: (total_tokens, 2, rotary_dim // 2)
        # flatten(1):        (total_tokens, rotary_dim)
        cos = self.cos_cache[pos_ids].flatten(1)
        sin = self.sin_cache[pos_ids].flatten(1)
        return cos, sin


def _apply_vision_rotary(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_full: torch.Tensor,
    sin_full: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the 2-D vision rotary to Q and K over the FULL head_dim (fused).

    ``cos_full``/``sin_full`` are the pre-expanded ``(1, T, 1, head_dim)`` neox
    tables — the half-width cos/sin (``[h || w]`` frequencies) duplicated via
    ``cat((cos, cos))`` exactly as HF ``Qwen3VLVisionTransformer`` builds
    ``emb = cat((rotary_pos_emb, rotary_pos_emb))`` (modeling_qwen3_vl.py:790),
    then a full ``head_dim`` rotation. Expansion is done ONCE for all 27 layers
    in :meth:`Qwen3VLVisionTransformer.forward` (the table is identical across
    layers), avoiding a per-layer ``cat``+``reshape`` on the same inputs.

    One fused ``torch_npu.npu_rotary_mul`` call per tensor (``rotary_mode``
    defaults to ``'half'`` = neox), mirroring vllm-ascend's
    ``AscendApplyRotaryEmb``. Bit-identical to HF
    ``apply_rotary_pos_emb_vision`` (CPU-verified, maxdiff 0.0).

    Args:
        q, k: ``(total_tokens, num_heads, head_dim)``.
        cos_full, sin_full: ``(1, total_tokens, 1, head_dim)``.
    """
    q_embed = kernels.vision_rotary_mul(q, cos_full, sin_full)
    k_embed = kernels.vision_rotary_mul(k, cos_full, sin_full)
    return q_embed, k_embed


# ---------------------------------------------------------------------------
# Vision building blocks
# ---------------------------------------------------------------------------


class Qwen3VLVisionPatchMerger(nn.Module):
    """Patch merger: norm → reshape → linear_fc1 → GELU → linear_fc2.

    When ``use_postshuffle_norm`` is ``False`` (main merger), the LayerNorm
    is applied *before* the spatial-merge reshape (per-patch norm).
    When ``True`` (deepstack mergers), the norm is applied *after* the
    reshape (per-merge-group norm).
    """

    def __init__(
        self,
        d_model: int,
        context_dim: int,
        spatial_merge_size: int = 2,
        use_postshuffle_norm: bool = False,
        tp_size: int = 1,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = context_dim * (spatial_merge_size**2)
        if self.hidden_size % tp_size != 0:
            raise ValueError(f"merger hidden_size ({self.hidden_size}) must be divisible by tp_size ({tp_size})")
        self.use_postshuffle_norm = use_postshuffle_norm

        norm_dim = self.hidden_size if use_postshuffle_norm else context_dim
        self.norm = nn.LayerNorm(norm_dim, eps=1e-6)
        local_hidden = self.hidden_size // tp_size
        self.linear_fc1 = ColumnParallelLinear(
            self.hidden_size, local_hidden, tp_size, gather_output=False, bias=True, dtype=dtype, device=device
        )
        # Exact GELU (erf), matching HF/vllm Qwen3VLVisionPatchMerger — NOT the
        # tanh approximation the ViT MLP uses (gelu_pytorch_tanh).
        self.act_fn = nn.GELU()
        self.linear_fc2 = RowParallelLinear(
            local_hidden, d_model, tp_size, bias=True, dtype=dtype, device=device, use_checkpoint_layout=True
        )
        if dtype is not None and device is not None:
            self.to(dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_postshuffle_norm:
            x = self.norm(x.view(-1, self.hidden_size))
        else:
            x = self.norm(x).view(-1, self.hidden_size)
        x = self.linear_fc1(x)
        x = self.act_fn(x)
        return self.linear_fc2(x)


class Qwen3VLVisionAttention(nn.Module):
    """ViT attention: 2-D rotary + unified varlen flash attention."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        tp_size: int = 1,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if num_heads % tp_size != 0:
            raise ValueError(f"vision num_heads ({num_heads}) must be divisible by tp_size ({tp_size})")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_heads_local = num_heads // tp_size
        self.tp_size = tp_size
        self.head_dim = hidden_size // num_heads
        self.scaling = self.head_dim**-0.5
        local_hidden = self.num_heads_local * self.head_dim
        self.qkv = ColumnParallelLinear(
            hidden_size, local_hidden * 3, tp_size, gather_output=False, bias=True, dtype=dtype, device=device
        )
        self.proj = RowParallelLinear(
            local_hidden, hidden_size, tp_size, bias=True, dtype=dtype, device=device, use_checkpoint_layout=True
        )
        if dtype is not None and device is not None:
            self.to(dtype=dtype, device=device)

    def forward(
        self,
        x: torch.Tensor,
        actual_seq: list[int],
        rotary_cos_full: torch.Tensor,
        rotary_sin_full: torch.Tensor,
        sp_layout: SequenceParallelLayout | None = None,
    ) -> torch.Tensor:
        qkv = self.qkv(x).reshape(x.shape[0], 3, self.num_heads_local, self.head_dim)
        q, k, v = qkv.unbind(dim=1)
        q, k = _apply_vision_rotary(q, k, rotary_cos_full, rotary_sin_full)
        attn_output = vision_varlen_attention(
            q,
            k,
            v,
            cu_seqlens_end=actual_seq,
            scale=self.scaling,
            backend="fusion",
            sp_layout=sp_layout,
        )
        return self.proj(attn_output)


class Qwen3VLVisionMLP(nn.Module):
    """ViT MLP: linear_fc1 → GELU → linear_fc2."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str = "gelu_pytorch_tanh",
        tp_size: int = 1,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if intermediate_size % tp_size != 0:
            raise ValueError(f"vision intermediate_size ({intermediate_size}) must be divisible by tp_size ({tp_size})")
        local_inter = intermediate_size // tp_size
        self.linear_fc1 = ColumnParallelLinear(
            hidden_size, local_inter, tp_size, gather_output=False, bias=True, dtype=dtype, device=device
        )
        if hidden_act == "gelu_pytorch_tanh":
            self.act_fn = nn.GELU(approximate="tanh")
        elif hidden_act == "gelu":
            self.act_fn = nn.GELU()
        elif hidden_act == "silu":
            self.act_fn = nn.SiLU()
        else:
            raise ValueError(f"Unsupported hidden_act: {hidden_act}")
        self.linear_fc2 = RowParallelLinear(
            local_inter, hidden_size, tp_size, bias=True, dtype=dtype, device=device, use_checkpoint_layout=True
        )
        if dtype is not None and device is not None:
            self.to(dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


class Qwen3VLVisionBlock(nn.Module):
    """Pre-norm ViT transformer block with LayerNorm."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        hidden_act: str = "gelu_pytorch_tanh",
        tp_size: int = 1,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.attn = Qwen3VLVisionAttention(hidden_size, num_heads, tp_size=tp_size, dtype=dtype, device=device)
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.mlp = Qwen3VLVisionMLP(
            hidden_size, intermediate_size, hidden_act, tp_size=tp_size, dtype=dtype, device=device
        )

    def forward(
        self,
        x: torch.Tensor,
        actual_seq: list[int],
        rotary_cos_full: torch.Tensor,
        rotary_sin_full: torch.Tensor,
        sp_layout: SequenceParallelLayout | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), actual_seq, rotary_cos_full, rotary_sin_full, sp_layout=sp_layout)
        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Full vision transformer
# ---------------------------------------------------------------------------


class Qwen3VLVisionTransformer(nn.Module):
    """Qwen3-VL vision tower with deepstack feature extraction.

    Forward returns a concatenation of the main merger output and the
    deepstack merger outputs:
        ``cat([main, ds_0, ds_1, ...], dim=1)``
    of shape ``(total_image_tokens, out_hidden_size * (1 + num_deepstacks))``.
    """

    def __init__(
        self,
        vision_config: Qwen3VLVisionConfig,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.cfg = vision_config
        self.dtype = dtype
        self.device = device

        self.hidden_size = vision_config.hidden_size
        self.num_heads = vision_config.num_heads
        self.num_position_embeddings = vision_config.num_position_embeddings
        self.patch_size = vision_config.patch_size
        self.spatial_merge_size = vision_config.spatial_merge_size
        self.temporal_patch_size = vision_config.temporal_patch_size
        self.deepstack_visual_indexes = vision_config.deepstack_visual_indexes
        self.num_grid_per_side = int(self.num_position_embeddings**0.5)

        self.out_hidden_size = vision_config.out_hidden_size * (1 + len(self.deepstack_visual_indexes))

        # Patch embedding (Conv3d)
        kernel_size = (
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        self.patch_embed = nn.Conv3d(
            vision_config.in_channels,
            self.hidden_size,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=True,
        )

        # Learned position embedding
        self.pos_embed = nn.Embedding(self.num_position_embeddings, self.hidden_size)

        # Rotary position embedding for ViT attention
        head_dim = self.hidden_size // self.num_heads
        self.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(head_dim, max_position=8192, dtype=dtype, device=device)

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [
                Qwen3VLVisionBlock(
                    self.hidden_size,
                    self.num_heads,
                    vision_config.intermediate_size,
                    hidden_act=vision_config.hidden_act,
                    tp_size=vision_config.tp_size,
                    dtype=dtype,
                    device=device,
                )
                for _ in range(vision_config.depth)
            ]
        )

        # Main patch merger
        self.merger = Qwen3VLVisionPatchMerger(
            d_model=vision_config.out_hidden_size,
            context_dim=self.hidden_size,
            spatial_merge_size=self.spatial_merge_size,
            use_postshuffle_norm=False,
            tp_size=vision_config.tp_size,
            dtype=dtype,
            device=device,
        )

        # Deepstack mergers
        self.deepstack_merger_list = nn.ModuleList(
            [
                Qwen3VLVisionPatchMerger(
                    d_model=vision_config.out_hidden_size,
                    context_dim=self.hidden_size,
                    spatial_merge_size=self.spatial_merge_size,
                    use_postshuffle_norm=True,
                    tp_size=vision_config.tp_size,
                    dtype=dtype,
                    device=device,
                )
                for _ in range(len(self.deepstack_visual_indexes))
            ]
        )

        self.to(dtype=dtype, device=device)

    # -- position helpers --------------------------------------------------

    def _fast_pos_embed_interpolate(
        self,
        grid_thw_list: Sequence[Sequence[int]],
        *,
        sp_layout: SequenceParallelLayout | None = None,
    ) -> torch.Tensor:
        """Bilinearly interpolate the learned pos_embed to each image's grid (sharding before lookup in SP)."""
        num_grid = self.num_grid_per_side
        m_size = self.spatial_merge_size
        hidden_dim = self.pos_embed.embedding_dim

        outputs: list[torch.Tensor] = []
        sp_indices: list[torch.Tensor] = []
        sp_weights: list[torch.Tensor] = []

        def _perm_sp(val: torch.Tensor, t_len: int, h_len: int, w_len: int) -> torch.Tensor:
            return (
                val.reshape(4, h_len // m_size, m_size, w_len // m_size, m_size)
                .permute(0, 1, 3, 2, 4)
                .reshape(4, 1, h_len * w_len)
                .expand(4, t_len, h_len * w_len)
                .reshape(4, t_len * h_len * w_len)
            )

        for t, h, w in grid_thw_list:
            h_idxs = torch.linspace(0, num_grid - 1, h, dtype=torch.float32, device=self.device)
            w_idxs = torch.linspace(0, num_grid - 1, w, dtype=torch.float32, device=self.device)

            h_floor = h_idxs.to(torch.long)
            w_floor = w_idxs.to(torch.long)
            h_ceil = torch.clamp(h_floor + 1, max=num_grid - 1)
            w_ceil = torch.clamp(w_floor + 1, max=num_grid - 1)

            dh = h_idxs - h_floor
            dw = w_idxs - w_floor

            dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
            h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
            h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")

            w11 = dh_grid * dw_grid
            w10 = dh_grid - w11
            w01 = dw_grid - w11
            w00 = 1 - dh_grid - w01

            h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
            w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
            if sp_layout is not None:
                sp_indices.append(_perm_sp(h_grid * num_grid + w_grid, t, h, w))
                sp_weights.append(_perm_sp(torch.stack([w00, w01, w10, w11], dim=0).to(dtype=self.dtype), t, h, w))
                continue

            indices = (h_grid * num_grid + w_grid).reshape(4, -1)
            weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1).to(dtype=self.dtype)
            combined = (self.pos_embed(indices) * weights).sum(dim=0)
            combined = combined.reshape(h // m_size, m_size, w // m_size, m_size, hidden_dim)
            combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
            outputs.append(combined.expand(t, -1, -1).reshape(-1, hidden_dim))

        if sp_layout is not None:
            local_indices = shard_sequence_tensor(torch.cat(sp_indices, dim=1), sp_layout, dim=1)
            local_weights = shard_sequence_tensor(torch.cat(sp_weights, dim=1), sp_layout, dim=1).unsqueeze(-1)
            return (self.pos_embed(local_indices) * local_weights).sum(dim=0)

        return torch.cat(outputs, dim=0)

    # -- forward -----------------------------------------------------------

    def forward_context(self, local_pixels: torch.Tensor, ctx: VisionBatchContext) -> torch.Tensor:
        """Straight-line ViT forward driven by VisionParallelRunner (0 SP/DP branches)."""
        local_len = local_pixels.shape[0]
        hidden_states = self.patch_embed(
            local_pixels.view(
                local_len,
                -1,
                self.temporal_patch_size,
                self.patch_size,
                self.patch_size,
            )
        ).view(local_len, self.hidden_size)

        hidden_states = hidden_states + self._fast_pos_embed_interpolate(ctx.grids, sp_layout=ctx.sp_layout)

        pos_ids = ctx.shard(build_spatial_merge_pos_ids(ctx.grids, self.spatial_merge_size, self.device))
        rotary_cos, rotary_sin = self.rotary_pos_emb(pos_ids)
        head_dim = self.hidden_size // self.num_heads
        rotary_cos_full = torch.cat((rotary_cos, rotary_cos), dim=-1).reshape(1, -1, 1, head_dim)
        rotary_sin_full = torch.cat((rotary_sin, rotary_sin), dim=-1).reshape(1, -1, 1, head_dim)

        deepstack_features: list[torch.Tensor] = []
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(
                hidden_states,
                ctx.cu_seqlens_end,
                rotary_cos_full,
                rotary_sin_full,
                sp_layout=ctx.sp_layout,
            )
            if layer_num in self.deepstack_visual_indexes:
                idx = self.deepstack_visual_indexes.index(layer_num)
                deepstack_features.append(self.deepstack_merger_list[idx](hidden_states))

        main_feature = self.merger(hidden_states)
        merged = torch.cat([main_feature, *deepstack_features], dim=1) if deepstack_features else main_feature
        return ctx.gather(merged)

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        *,
        sp_layout: SequenceParallelLayout | None = None,
        grid_thw_list: list[list[int]] | None = None,
    ) -> torch.Tensor:
        if pixel_values.shape[0] == 0:
            return torch.empty((0, self.out_hidden_size), dtype=self.dtype, device=self.device)
        raw_grids = grid_thw.tolist() if grid_thw_list is None else grid_thw_list
        grids = tuple((int(r[0]), int(r[1]), int(r[2])) for r in raw_grids)
        merge_unit = self.spatial_merge_size * self.spatial_merge_size
        patch_counts = tuple(t * h * w for t, h, w in grids)
        output_counts = tuple(c // merge_unit for c in patch_counts)
        ctx = VisionBatchContext(
            grids=grids,
            patch_counts=patch_counts,
            output_counts=output_counts,
            cu_seqlens_end=build_cu_seqlens_end(grids, "frame"),
            total_patches=sum(patch_counts),
            total_out_tokens=sum(output_counts),
            sp_layout=sp_layout,
        )
        local_pixels = ctx.shard(pixel_values, dim=0).to(device=self.device, dtype=self.dtype, non_blocking=True)
        return self.forward_context(local_pixels, ctx)


def build_qwen3_vl_vision_runner(
    config: Mapping[str, Any],
    vision_cfg: Qwen3VLVisionConfig,
    *,
    tp_rank: int,
    tp_size: int,
    cp_rank: int = 0,
    cp_size: int = 1,
    dtype: torch.dtype,
    device: torch.device,
) -> VisionParallelRunner:
    """Create and validate a unified VisionParallelRunner for Qwen3-VL / Qwen3.5-VL."""
    merge_unit = vision_cfg.spatial_merge_size * vision_cfg.spatial_merge_size
    out_width = vision_cfg.out_hidden_size * (1 + len(vision_cfg.deepstack_visual_indexes))
    patch_dim = vision_cfg.in_channels * vision_cfg.temporal_patch_size * vision_cfg.patch_size * vision_cfg.patch_size
    spec = VisionParallelSpec(
        model_name="Qwen3-VL",
        num_heads=vision_cfg.num_heads,
        out_hidden_size=out_width,
        patch_shape=(patch_dim,),
        default_mode="auto",
        spatial_align=vision_cfg.spatial_merge_size,
        sp_merge_unit=merge_unit,
        attention_scope="frame",
        tp_divisible_dims=(
            ("intermediate_size", vision_cfg.intermediate_size),
            ("merger_hidden_size", vision_cfg.hidden_size * merge_unit),
        ),
    )
    runner = VisionParallelRunner.from_config(
        config, spec, tp_rank=tp_rank, tp_size=tp_size, cp_rank=cp_rank, cp_size=cp_size, dtype=dtype, device=device
    )
    vision_cfg.tp_size, vision_cfg.tp_rank = runner.tower_tp_size, runner.tower_tp_rank
    return runner


# ---------------------------------------------------------------------------
# mRoPE cos/sin cache (LLM)
# ---------------------------------------------------------------------------


def build_mrope_table(
    head_dim: int,
    max_position_embeddings: int,
    rope_theta: float,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Build the ``[max_pos, head_dim]`` = ``[cos_half | sin_half]`` cache.

    Consumed by ``torch_npu.npu_mrope`` (``cache_mode='default'``): the
    time/height/width section combination and the rotation are done by
    ``npu_mrope`` from ``positions [3, N]`` + ``mrope_section``, so — unlike a
    hand-rolled apply — no Python-side section slicing is needed. Mirrors
    Mirrors vllm-ascend's ``AscendMRotaryEmbedding`` usage. The caller passes
    ``rotary_mode='half'`` (NeoX ``rotate_half``) and ``cache_mode='interleave'``
    (interleaved cos/sin layout): ``mrope_interleaved`` governs how the T/H/W
    frequencies are arranged, which ``npu_mrope`` applies via ``mrope_section``
    + the interleaved cache; the Q/K rotation itself stays NeoX. Verified
    bit-identical to HF ``apply_rotary_pos_emb`` by
    ``tests/python/verify_qwen3_vl_mrope_vs_hf.py`` (maxdiff 0).
    """
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(max_position_embeddings, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)  # [max_pos, head_dim/2]
    cos_half = freqs.cos().to(dtype)
    sin_half = freqs.sin().to(dtype)
    return torch.cat([cos_half, sin_half], dim=-1).contiguous()


# ---------------------------------------------------------------------------
# LLM with deepstack injection
# ---------------------------------------------------------------------------


class Qwen3VLModel(nn.Module):
    """Qwen3 LLM extended with deepstack residual injection.

    After each of the first ``num_deepstacks`` decoder layers, the
    corresponding deepstack embedding is added to the hidden states.
    """

    decoder_layer_cls = Qwen3DecoderLayer
    rotary_cls = RotaryEmbedding

    def __init__(self, cfg: Qwen3Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        tp = cfg.tp_size
        assert cfg.hidden_size % tp == 0
        self.embed_tokens = HiddenParallelEmbedding(
            cfg.vocab_size,
            cfg.hidden_size // tp,
            tp,
            dtype=dtype,
            device=device,
        )
        self.rotary = self.rotary_cls(
            cfg.head_dim,
            cfg.max_position_embeddings,
            cfg.rope_theta,
            dtype=dtype,
            device=device,
        )
        self.head_dim = cfg.head_dim
        # mRoPE: build the concat [cos|sin] table when configured. Layout is
        # [max_pos, 2*head_dim] = [cos(freqs),cos(freqs) | sin(freqs),sin(freqs)],
        # matching C++ get_concat_rotary_embedding(head_dim, ...)
        # (rotary_embedding_util.cpp) so apply_sliced_mrope indexing is in-bounds.
        self.mrope_section = list(getattr(cfg, "mrope_section", []) or [])
        if self.mrope_section:
            self.register_buffer(
                "_mrope_cos_sin",
                build_mrope_table(
                    cfg.head_dim,
                    cfg.max_position_embeddings,
                    cfg.rope_theta,
                    dtype,
                    device,
                ),
                persistent=False,
            )
        self.layers = cast(
            Sequence[Qwen3DecoderLayer],
            nn.ModuleList([self.decoder_layer_cls(cfg, i, dtype, device) for i in range(cfg.n_layers)]),
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)

    def _validate_cp_inputs(
        self,
        context: ForwardContext,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        deepstack_input_embeds: tuple[torch.Tensor, ...] | None,
    ) -> None:
        cp_context = context.cp_context
        metadata = context.metadata
        if context.layer_synchronizer is not None or self.cfg.layers_to_capture:
            raise NotImplementedError("Qwen3-VL CP does not support PD or auxiliary hidden capture")
        # The dense runner builds its plan from query lengths only, so checking
        # has_prefix alone would miss a cached prefix in the original metadata.
        q_lens = metadata.q_seq_lens_host
        kv_lens = metadata.kv_seq_lens_host
        if q_lens is None or kv_lens is None:
            raise ValueError("Qwen3-VL CP requires host query and KV sequence lengths")
        q_lengths = q_lens.tolist()
        if cp_context.has_prefix or q_lengths != kv_lens.tolist():
            raise NotImplementedError("Qwen3-VL CP does not support an existing KV prefix")
        total_global = cp_context.restore_index.numel()
        if hidden.shape[0] != total_global or sum(q_lengths) != total_global:
            raise ValueError("Qwen3-VL CP requires global, unsharded input embeddings")
        if (
            positions.dim() != 1 and not (positions.dim() == 2 and positions.shape[0] == 3 and self.mrope_section)
        ) or positions.shape[-1] != total_global:
            raise ValueError("Qwen3-VL CP positions must be global [T] or configured mRoPE [3, T]")
        if deepstack_input_embeds is not None:
            if len(deepstack_input_embeds) > len(self.layers):
                raise ValueError("Qwen3-VL CP has more DeepStack levels than decoder layers")
            if any(level.shape != hidden.shape for level in deepstack_input_embeds):
                raise ValueError("Qwen3-VL CP DeepStack embeddings must match global text rows")

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        inputs_embeds: torch.Tensor | None = None,
        deepstack_input_embeds: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        hidden, _ = self._forward_with_residual(
            input_ids,
            positions,
            inputs_embeds=inputs_embeds,
            deepstack_input_embeds=deepstack_input_embeds,
            gather_residual=False,
        )
        return hidden

    def forward_with_residual(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        inputs_embeds: torch.Tensor | None = None,
        deepstack_input_embeds: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_with_residual(
            input_ids,
            positions,
            inputs_embeds=inputs_embeds,
            deepstack_input_embeds=deepstack_input_embeds,
            gather_residual=True,
        )

    def _forward_with_residual(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        inputs_embeds: torch.Tensor | None,
        deepstack_input_embeds: tuple[torch.Tensor, ...] | None,
        gather_residual: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)

        positions = positions.to(torch.int64).contiguous()
        context = get_forward_context()
        cp_context = context.cp_context
        if cp_context is not None:
            self._validate_cp_inputs(context, hidden, positions, deepstack_input_embeds)
            # Fusion has already placed visual features in the global text
            # stream. Shard every stream with the same per-forward plan here;
            # the runner and vision tower continue to consume global inputs.
            hidden = cp_shard_rows(hidden, cp_context)
            positions = cp_shard_positions(positions, cp_context).contiguous()
            if deepstack_input_embeds is not None:
                deepstack_input_embeds = tuple(cp_shard_rows(level, cp_context) for level in deepstack_input_embeds)
        cos, sin = None, None
        mrope_sec: list[int] | None = None
        cos_sin_cache = self.rotary.cos_sin_cache
        # Prefill carries mRoPE positions [3, N] (time/height/width): the
        # attention applies torch_npu.npu_mrope with the [cos_half|sin_half]
        # table + mrope_section. Decode positions are collapsed to 1-D by
        # PyExecutorImpl (mRoPE == standard RoPE then) -> fused qk_norm+rope.
        if positions.dim() == 2 and self.mrope_section:
            cos_sin_cache = self._mrope_cos_sin
            mrope_sec = self.mrope_section
        else:
            cos, sin = self.rotary(positions)

        residual: torch.Tensor | None = None
        for i, layer in enumerate(self.layers):
            hidden, residual = layer(hidden, residual, positions, cos_sin_cache, cos, sin, mrope_sec)
            # Deepstack injection: add deepstack embeds after the first
            # N layers.
            if deepstack_input_embeds is not None and i < len(deepstack_input_embeds):
                hidden = hidden + deepstack_input_embeds[i]

        hidden, pre_norm_residual = self.norm(hidden, residual)
        if cp_context is not None:
            hidden = cp_merge_rows(hidden, cp_context)
            if gather_residual:
                pre_norm_residual = cp_merge_rows(pre_norm_residual, cp_context)
        return hidden, pre_norm_residual


# ---------------------------------------------------------------------------
# Top-level conditional generation model
# ---------------------------------------------------------------------------


class Qwen3VLForConditionalGeneration(PyModelBase):
    """Qwen3-VL top-level model: ViT + LLM + lm_head.

    The ``self.model`` attribute (required by ``PyModelBase``) is the
    :class:`Qwen3VLModel` LLM.  Vision encoding and embedding merge happen
    in :meth:`encode_multimodal` and :meth:`prepare_multimodal_inputs`, which are called
    before the runner drives ``self.model``.
    """

    cache_multimodal_embeddings = True

    model: Qwen3VLModel
    lm_head: ColumnParallelLinear

    accepts_parallel_config = True

    def __init__(self, config: dict[str, Any], *, parallel_config: Mapping[str, Any] | None = None) -> None:
        topology = config if parallel_config is None else parallel_config
        super().__init__()

        # Parse configs. PyCausalLM hands us a FLAT ModelArgs dict (built by
        # build_config_dict via visit_properties): text fields are top-level
        # (hidden_size, n_layers, n_heads, tie_word_embeddings, tp_size, ...),
        # vision fields are "mm_"-prefixed, and mrope_section is
        # "rope_scaling_mrope_section". Both Qwen3Config.from_dict and
        # Qwen3VLVisionConfig.from_dict read this flat layout directly.
        vision_cfg = Qwen3VLVisionConfig.from_dict(config)
        text_cfg = Qwen3Config.from_dict(config, topology)
        # Qwen3-VL uses multimodal RoPE (mRoPE): positions arrive as [3, N]
        # (time/height/width). Propagate mrope_section so the LLM can build the
        # mRoPE cos/sin table for prefill.
        rope_scaling = config.get("text_config", {}).get("rope_scaling", {}) or {}
        mrope_section = config.get("rope_scaling_mrope_section") or rope_scaling.get("mrope_section") or []
        text_cfg.mrope_section = list(mrope_section)

        dtype = self.resolve_dtype(config)
        device = torch.device(config.get("device", "cuda"))
        self.dtype = dtype
        self.device = device

        self.vision_cfg = vision_cfg
        self.text_cfg = text_cfg
        self.vision_runner = build_qwen3_vl_vision_runner(
            config,
            vision_cfg,
            tp_rank=text_cfg.tp_rank,
            tp_size=text_cfg.tp_size,
            cp_rank=int(topology.get("cp_rank", 0)),
            cp_size=int(topology.get("cp_size", 1)),
            dtype=dtype,
            device=device,
        )

        # Deepstack parameters
        self.deepstack_num_level = len(vision_cfg.deepstack_visual_indexes)

        # Vision tower
        self.vision_model = Qwen3VLVisionTransformer(vision_cfg, dtype=dtype, device=device)
        self.vision_runner.bind(self._forward_vision_context, module=self.vision_model)

        # LLM (self.model is required by PyModelBase / the executor runner)
        self.model = Qwen3VLModel(text_cfg, dtype=dtype, device=device)  # pyright: ignore[reportIncompatibleVariableOverride]

        # LM head
        tp = text_cfg.tp_size
        assert text_cfg.vocab_size % tp == 0
        self.lm_head = ColumnParallelLinear(  # pyright: ignore[reportIncompatibleVariableOverride]
            text_cfg.hidden_size,
            text_cfg.vocab_size // tp,
            tp,
            gather_output=True,
            dtype=dtype,
            device=device,
        )

    # ------------------------------------------------------------------
    # Connection logic: ViT → LLM
    # ------------------------------------------------------------------

    @property
    def encoder_parallel_cfg(self) -> EncoderParallelConfig:
        return self.vision_runner.parallel_cfg

    def _forward_vision_context(self, local_pixels: torch.Tensor, ctx: VisionBatchContext) -> torch.Tensor:
        return self.vision_model.forward_context(local_pixels, ctx)

    def encode(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Stage 1: vision encode → image_embeds."""
        return self.vision_runner.encode(pixel_values, grid_thw)

    def encode_multimodal(self, data: MultimodalData, token_counts: EncoderTokenCounts) -> EncoderOutputs:
        return encode_batched_vision(self.encode, data, token_counts)

    def prepare_multimodal_inputs(self, input_ids: torch.Tensor, data: MultimodalData) -> MultimodalInputs:
        inputs_embeds = self.model.embed_tokens(input_ids)
        if not self.deepstack_num_level:
            return MultimodalInputs(merge_multimodal_embeddings(inputs_embeds, data))
        deepstack = tuple(torch.zeros_like(inputs_embeds) for _ in range(self.deepstack_num_level))
        merge_multimodal_embeddings(inputs_embeds, data, deepstack)
        return MultimodalInputs(inputs_embeds, deepstack)

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        """Load ViT + LLM + lm_head weights from a HuggingFace Qwen3-VL checkpoint.

        Key layout: ``model.visual.*`` -> ``vision_model.*``,
        ``model.language_model.*`` -> ``model.*``, ``lm_head.*`` -> ``lm_head.*``.
        """
        self._load_vision_weights(ScopedWeightLoader(state_dicts, src_prefixes=("model.visual.",)))
        all_weights = ScopedWeightLoader(state_dicts, src_prefixes=("model.language_model.", "model.", ""))
        load_causal_lm_weights(
            self.model,
            self.lm_head.weight,
            all_weights,
            ParallelLoadContext(self.text_cfg.tp_rank, self.text_cfg.tp_size),
            tie_word_embeddings=self.text_cfg.tie_word_embeddings,
        )

    def _load_vision_weights(self, weights: ScopedWeightLoader) -> None:
        load_qwen3_vl_vision_weights(
            self.vision_model,
            weights,
            depth=self.vision_cfg.depth,
            deepstack_levels=len(self.vision_cfg.deepstack_visual_indexes),
            tp_rank=self.vision_cfg.tp_rank,
            tp_size=self.vision_cfg.tp_size,
        )
