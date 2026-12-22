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

"""Qwen3-VL prompt encoder for Qwen-Image-2.1 on MUSA python_v2."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python_v2.platforms.musa.models.base import lookup_state_tensor
from xllm.python_v2.platforms.musa.models.qwen3_vl import (
    Qwen3VLVisionTransformer,
    load_qwen3_vl_vision_weights,
)
from xllm.python_v2.platforms.musa.ops.activation import silu_and_mul
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.ops.normalization import RMSNorm
from xllm.python_v2.platforms.musa.ops.rotary import PartialRotaryEmbedding

from .config import QwenImage21TextEncoderConfig
from .processor import _MAX_TEXT_ENCODER_ROPE_POSITIONS, _validate_token_ids_in_vocab, build_qwen3_vl_positions

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict


class _TextEncoderAttention(nn.Module):
    def __init__(
        self,
        config: QwenImage21TextEncoderConfig,
        *,
        tp_size: int,
        tp_rank: int,
        tp_group_name: str,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        num_heads, num_kv_heads = config.head_split(tp_size)
        self._tp_size = tp_size
        self._tp_group_name = tp_group_name
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = config.head_dim
        self.q_size = num_heads * self.head_dim
        self.kv_size = num_kv_heads * self.head_dim
        self._kv_groups = num_heads // num_kv_heads

        self.qkv_proj = nn.Linear(
            config.hidden_size,
            self.q_size + 2 * self.kv_size,
            bias=config.attention_bias,
            dtype=dtype,
            device=device,
        )
        # Row-parallel projection: only rank 0 adds bias before all-reduce to avoid scaling bias by tp_size.
        self.o_proj = nn.Linear(
            self.q_size,
            config.hidden_size,
            bias=config.attention_bias and tp_rank == 0,
            dtype=dtype,
            device=device,
        )
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps, dtype=dtype, device=device)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps, dtype=dtype, device=device)

    @staticmethod
    def _apply_rotary(value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return value * cos + PartialRotaryEmbedding._rotate_half(value) * sin

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = hidden.shape[0]
        q, k, v = self.qkv_proj(hidden).split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        q = self.q_norm(q.reshape(seq_len, self.num_heads, self.head_dim).contiguous())
        k = self.k_norm(k.reshape(seq_len, self.num_kv_heads, self.head_dim).contiguous())
        q = self._apply_rotary(q, cos, sin)
        k = self._apply_rotary(k, cos, sin)
        v = v.reshape(seq_len, self.num_kv_heads, self.head_dim)

        q_bhsd = q.transpose(0, 1).unsqueeze(0).contiguous()
        k_bhsd = k.transpose(0, 1).unsqueeze(0).contiguous()
        v_bhsd = v.transpose(0, 1).unsqueeze(0).contiguous()
        if self._kv_groups > 1:
            k_bhsd = k_bhsd.repeat_interleave(self._kv_groups, dim=1)
            v_bhsd = v_bhsd.repeat_interleave(self._kv_groups, dim=1)
        attn_out = F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, is_causal=True)
        out = self.o_proj(attn_out.squeeze(0).transpose(0, 1).reshape(seq_len, self.q_size))
        if self._tp_size > 1:
            distributed.group_all_reduce(out, group_name=self._tp_group_name)
        return out


class _TextEncoderMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        tp_size: int,
        tp_group_name: str,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        if intermediate_size % tp_size != 0:
            raise ValueError("Text encoder intermediate_size must be divisible by tp_size")
        local_intermediate = intermediate_size // tp_size
        self._tp_size = tp_size
        self._tp_group_name = tp_group_name
        self.gate_up_proj = nn.Linear(hidden_size, 2 * local_intermediate, bias=False, dtype=dtype, device=device)
        self.down_proj = nn.Linear(local_intermediate, hidden_size, bias=False, dtype=dtype, device=device)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        out = self.down_proj(silu_and_mul(self.gate_up_proj(hidden)))
        if self._tp_size > 1:
            distributed.group_all_reduce(out, group_name=self._tp_group_name)
        return out


class _TextEncoderLayer(nn.Module):
    def __init__(
        self,
        config: QwenImage21TextEncoderConfig,
        *,
        tp_size: int,
        tp_rank: int,
        tp_group_name: str,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device)
        self.self_attn = _TextEncoderAttention(
            config,
            tp_size=tp_size,
            tp_rank=tp_rank,
            tp_group_name=tp_group_name,
            dtype=dtype,
            device=device,
        )
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device)
        self.mlp = _TextEncoderMLP(
            config.hidden_size,
            config.intermediate_size,
            tp_size=tp_size,
            tp_group_name=tp_group_name,
            dtype=dtype,
            device=device,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden
            hidden = self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)
        hidden = self.self_attn(hidden, cos, sin)
        hidden, residual = self.post_attention_layernorm(hidden, residual)
        hidden = self.mlp(hidden)
        return hidden, residual


class QwenImage21TextEncoder(nn.Module):
    """Qwen3-VL prompt encoder capturing pre-final-norm hidden states with DeepStack."""

    def __init__(
        self,
        config: QwenImage21TextEncoderConfig,
        *,
        dtype: torch.dtype,
        device: torch.device,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group_name: str = "dit_text_encoder_tp",
    ) -> None:
        super().__init__()
        config.validate()
        if config.hidden_size % tp_size != 0:
            raise ValueError("Text encoder hidden_size must be divisible by tp_size")
        config.head_split(tp_size)
        self.config = config
        self.dtype = dtype
        self.device = device
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self._tp_group_name = tp_group_name

        self.visual = Qwen3VLVisionTransformer(config.vision_config, dtype=dtype, device=device)
        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size // tp_size,
            dtype=dtype,
            device=device,
        )
        max_pos = min(config.max_position_embeddings, _MAX_TEXT_ENCODER_ROPE_POSITIONS)
        self.rotary = PartialRotaryEmbedding(
            config.head_dim,
            config.head_dim,
            max_pos,
            config.rope_theta,
            dtype=dtype,
            device=device,
            mrope_section=config.mrope_section,
            mrope_interleaved=config.mrope_interleaved,
        )
        self.layers = nn.ModuleList(
            [
                _TextEncoderLayer(
                    config,
                    tp_size=tp_size,
                    tp_rank=tp_rank,
                    tp_group_name=tp_group_name,
                    dtype=dtype,
                    device=device,
                )
                for _ in range(config.n_layers)
            ]
        )

    def _embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embed_tokens(token_ids)
        if self.tp_size > 1:
            return distributed.group_all_gather(embedded, dim=-1, group_name=self._tp_group_name)
        return embedded

    def encode_vision(
        self,
        pixel_values: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if pixel_values is None or image_grid_thw is None or pixel_values.numel() == 0:
            return None
        return self.visual(pixel_values, image_grid_thw)

    def encode(
        self,
        input_ids: Sequence[int],
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        visual_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run vision tower + 36-layer language backbone and return pre-final-norm hidden states [S, 4096]."""
        _validate_token_ids_in_vocab(input_ids, self.config.vocab_size)
        positions = build_qwen3_vl_positions(
            input_ids,
            image_grid_thw,
            image_token_id=self.config.image_token_id,
            spatial_merge_size=self.config.vision_config.spatial_merge_size,
        ).to(device=self.device, dtype=torch.int64)
        cos, sin = self.rotary.precompute_cos_sin(positions)
        tokens = torch.tensor(list(input_ids), dtype=torch.int64, device=self.device)
        hidden = self._embed_tokens(tokens).clone()

        deep_stacks: list[torch.Tensor] = []
        if visual_out is None:
            visual_out = self.encode_vision(pixel_values, image_grid_thw)
        if visual_out is not None:
            expected_image_tokens = sum(1 for token_id in input_ids if token_id == self.config.image_token_id)
            if visual_out.shape[0] != expected_image_tokens:
                raise ValueError(
                    f"Vision output rows ({visual_out.shape[0]}) != image token slots ({expected_image_tokens})"
                )
            image_mask = tokens.eq(self.config.image_token_id)
            num_deepstacks = len(self.config.vision_config.deepstack_visual_indexes)
            chunks = visual_out.split(self.config.hidden_size, dim=1)
            if len(chunks) != 1 + num_deepstacks:
                raise RuntimeError("Unexpected DeepStack chunk count from vision encoder")
            hidden[image_mask] = chunks[0].to(dtype=hidden.dtype)
            for ds_chunk in chunks[1:]:
                ds_full = torch.zeros_like(hidden)
                ds_full[image_mask] = ds_chunk.to(dtype=hidden.dtype)
                deep_stacks.append(ds_full)

        residual: torch.Tensor | None = None
        for index, layer in enumerate(self.layers):
            hidden, residual = layer(hidden, residual, cos, sin)
            if index < len(deep_stacks):
                if residual is not None:
                    hidden = hidden + residual
                    residual = None
                hidden = hidden + deep_stacks[index]

        # Capture the exact post-last-layer pre-final-norm hidden state.
        return hidden + residual if residual is not None else hidden

    @torch.no_grad()
    def load_weights(self, state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict]) -> None:
        load_qwen3_vl_vision_weights(
            self.visual,
            state_dicts,
            depth=self.config.vision_config.depth,
            deepstack_levels=len(self.config.vision_config.deepstack_visual_indexes),
        )

        root = next(
            (
                prefix
                for prefix in ("model.language_model.", "language_model.model.", "model.", "")
                if lookup_state_tensor(state_dicts, prefix + "embed_tokens.weight") is not None
            ),
            None,
        )
        if root is None:
            raise KeyError("Text encoder checkpoint is missing embed_tokens.weight")

        def _require(name: str, expected_shape: tuple[int, ...]) -> torch.Tensor:
            value = lookup_state_tensor(state_dicts, root + name)
            if value is None:
                raise KeyError(f"Text encoder checkpoint is missing tensor {root + name!r}")
            if tuple(value.shape) != expected_shape:
                raise ValueError(
                    f"Text encoder tensor {root + name!r} has shape {tuple(value.shape)}, expected {expected_shape}"
                )
            return value

        cfg = self.config
        hidden = cfg.hidden_size
        head_dim = cfg.head_dim
        q_rows = cfg.n_heads * head_dim
        kv_rows = cfg.n_kv_heads * head_dim
        intermediate = cfg.intermediate_size
        rank = self.tp_rank
        world = self.tp_size
        kv_rank = rank if cfg.n_kv_heads >= world else rank // (world // cfg.n_kv_heads)

        embed_weight = _require("embed_tokens.weight", (cfg.vocab_size, hidden))
        local_hidden = hidden // world
        self.embed_tokens.weight.copy_(embed_weight.narrow(1, rank * local_hidden, local_hidden).to(dtype=self.dtype))

        def _qkv_slice(
            attn_prefix: str, attn: _TextEncoderAttention, suffix: str, tail: tuple[int, ...]
        ) -> torch.Tensor:
            q_t = _require(attn_prefix + f"q_proj.{suffix}", (q_rows, *tail)).narrow(0, rank * attn.q_size, attn.q_size)
            k_t = _require(attn_prefix + f"k_proj.{suffix}", (kv_rows, *tail)).narrow(
                0, kv_rank * attn.kv_size, attn.kv_size
            )
            v_t = _require(attn_prefix + f"v_proj.{suffix}", (kv_rows, *tail)).narrow(
                0, kv_rank * attn.kv_size, attn.kv_size
            )
            return torch.cat((q_t, k_t, v_t), dim=0).to(dtype=self.dtype)

        local_intermediate = intermediate // world
        for index, layer in enumerate(self.layers):
            prefix = f"layers.{index}."
            layer.input_layernorm.weight.copy_(
                _require(prefix + "input_layernorm.weight", (hidden,)).to(dtype=self.dtype)
            )
            layer.post_attention_layernorm.weight.copy_(
                _require(prefix + "post_attention_layernorm.weight", (hidden,)).to(dtype=self.dtype)
            )
            attn = layer.self_attn
            attn_prefix = prefix + "self_attn."
            attn.qkv_proj.weight.copy_(_qkv_slice(attn_prefix, attn, "weight", (hidden,)))
            o_weight = _require(attn_prefix + "o_proj.weight", (hidden, q_rows)).narrow(
                1, rank * attn.q_size, attn.q_size
            )
            attn.o_proj.weight.copy_(o_weight.to(dtype=self.dtype))
            if attn.qkv_proj.bias is not None:
                attn.qkv_proj.bias.copy_(_qkv_slice(attn_prefix, attn, "bias", ()))
            if attn.o_proj.bias is not None:
                attn.o_proj.bias.copy_(_require(attn_prefix + "o_proj.bias", (hidden,)).to(dtype=self.dtype))
            attn.q_norm.weight.copy_(_require(attn_prefix + "q_norm.weight", (head_dim,)).to(dtype=self.dtype))
            attn.k_norm.weight.copy_(_require(attn_prefix + "k_norm.weight", (head_dim,)).to(dtype=self.dtype))

            mlp_prefix = prefix + "mlp."
            gate = _require(mlp_prefix + "gate_proj.weight", (intermediate, hidden)).narrow(
                0, rank * local_intermediate, local_intermediate
            )
            up = _require(mlp_prefix + "up_proj.weight", (intermediate, hidden)).narrow(
                0, rank * local_intermediate, local_intermediate
            )
            layer.mlp.gate_up_proj.weight.copy_(torch.cat((gate, up), dim=0).to(dtype=self.dtype))
            down = _require(mlp_prefix + "down_proj.weight", (hidden, intermediate)).narrow(
                1, rank * local_intermediate, local_intermediate
            )
            layer.mlp.down_proj.weight.copy_(down.to(dtype=self.dtype))
