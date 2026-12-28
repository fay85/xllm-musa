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

"""QwenImage21Transformer2DModel for MUSA python_v2."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from importlib.util import find_spec
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python_v2.model_executor.dit.exceptions import ResourceExhaustedError
from xllm.python_v2.platforms.musa.models.base import lookup_state_tensor
from xllm.python_v2.platforms.musa.ops.activation import silu_and_mul
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.ops.distributed.dit_ipc import DitIpcWorkspace, SpDirectSlot

from .config import QwenImage21TransformerConfig

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict

ImageShape = tuple[int, int, int]
_HAS_TRITON = find_spec("triton") is not None

# Cap explicit dense [1, 1, L, L] bool attention mask size (512 MiB -> L <= 23,170)
# so all ranks reject oversized non-piecewise requests consistently before O(L^2) allocation.
MAX_DENSE_ATTENTION_MASK_BYTES: int = 512 * 1024 * 1024


def validate_dense_attention_mask_budget(
    *,
    prefix_tokens: int,
    target_tokens: int,
    causal_block: bool,
    has_padding: bool,
    condition_tokens: int,
    allow_piecewise: bool,
    sp_size: int = 1,
    max_mask_bytes: int = MAX_DENSE_ATTENTION_MASK_BYTES,
) -> None:
    """Reject oversized explicit O(L^2) attention masks consistently before allocation."""
    sp_padding = ((-target_tokens) % sp_size) if sp_size > 1 else 0
    piecewise = allow_piecewise and causal_block and not has_padding and condition_tokens == 0 and sp_padding == 0
    if piecewise:
        return
    padded_total = prefix_tokens + target_tokens + sp_padding
    mask_bytes = padded_total * padded_total
    if mask_bytes > max_mask_bytes:
        raise ResourceExhaustedError(
            f"Explicit attention mask for {padded_total} tokens requires {mask_bytes} bytes "
            f"(limit {max_mask_bytes} bytes); reduce output resolution or condition images"
        )


@dataclass
class SequenceLayout:
    """Joint text/condition/target layout and rotary tables for one CFG branch."""

    source_indices: torch.Tensor
    image_positions: torch.Tensor
    image_ids: torch.Tensor
    target_mask: torch.Tensor
    allowed_attention: torch.Tensor | None
    rope_cos: torch.Tensor
    rope_sin: torch.Tensor
    target_tokens: int
    prefix_tokens: int
    prompt_tokens: int
    has_padding: bool
    attention_query_offset: int = 0
    piecewise_prefill: bool = False


def validate_ulysses_head_partition(num_heads: int, sp_size: int) -> None:
    if num_heads <= 0 or sp_size <= 0:
        raise ValueError(f"Ulysses num_heads ({num_heads}) and sp_size ({sp_size}) must be positive")
    if num_heads % sp_size != 0:
        raise ValueError(f"Ulysses requires num_heads ({num_heads}) divisible by sp_size ({sp_size})")


def _assemble_sequence_coordinates(
    slot_list: Sequence[object],
    valid_list: Sequence[object],
    image_shapes: Sequence[ImageShape],
    *,
    prompt_tokens: int,
    target_tokens: int,
    joint_tokens: int,
) -> tuple[list[int], list[int], list[int], list[bool], list[int], list[int], list[int], bool]:
    source: list[int] = []
    positions: list[int] = []
    ids: list[int] = []
    key_valid: list[bool] = []
    frame_coords: list[int] = []
    row_coords: list[int] = []
    col_coords: list[int] = []

    seen_padding = False
    block = 0
    within_block = 0
    position = 0
    slots_count = prompt_tokens + target_tokens // 4

    for slot in range(slots_count):
        is_target = slot >= prompt_tokens
        is_image = is_target or bool(slot_list[slot])
        is_valid = is_target or bool(valid_list[slot])
        if not is_target:
            if seen_padding and is_valid:
                raise ValueError("Expected right padding in VLM prompt mask")
            seen_padding = seen_padding or not is_valid
            if is_image and not is_valid:
                raise ValueError("Image slots must be valid VLM tokens")
        if not is_image:
            if within_block != 0:
                raise ValueError("Text token splits a condition-image block")
            source.append(slot)
            ids.append(-1)
            key_valid.append(is_valid)
            frame_coords.append(position)
            row_coords.append(position)
            col_coords.append(position)
            position += 1
            continue

        if block >= len(image_shapes):
            raise ValueError("Condition image slot count exceeds declared image_shapes")
        _, height, width = image_shapes[block]
        row_offset = height - height // 2
        col_offset = width - width // 2
        for _ in range(4):
            positions.append(len(ids))
            source.append(slot)
            ids.append(block)
            key_valid.append(True)
            frame_coords.append(position)
            row_coords.append(within_block // width - row_offset)
            col_coords.append(within_block % width - col_offset)
            within_block += 1
        if within_block == height * width:
            position += max(height, width)
            within_block = 0
            block += 1

    if block != len(image_shapes) or within_block != 0 or len(source) != joint_tokens:
        raise ValueError("Sequence layout assembly failed consistency check")

    if any(c < 0 or c >= 8192 for c in frame_coords):
        raise ValueError("Frame RoPE coordinates out of [0, 8192) range")
    for coords in (row_coords, col_coords):
        if any(c < -1024 or c >= 8192 for c in coords):
            raise ValueError("Spatial RoPE coordinates out of [-1024, 8192) range")
    return source, positions, ids, key_valid, frame_coords, row_coords, col_coords, seen_padding


def _build_dense_attention_mask(
    indices: torch.Tensor,
    image_ids: torch.Tensor,
    key_valid: Sequence[bool],
    *,
    joint_tokens: int,
    prefix_tokens: int,
    causal_block: bool,
    seen_padding: bool,
    sp_padding: int,
    device: torch.device,
) -> torch.Tensor:
    # Build directly at padded_total so SP padding never holds both unpadded and padded copies.
    padded_total = joint_tokens + sp_padding
    allowed = torch.zeros((1, 1, padded_total, padded_total), dtype=torch.bool, device=device)
    active = allowed[0, 0, :joint_tokens, :joint_tokens]
    if causal_block:
        active.copy_(indices.unsqueeze(1).ge(indices.unsqueeze(0)))
        same_image = image_ids.unsqueeze(1).eq(image_ids.unsqueeze(0))
        same_image.logical_and_(image_ids.unsqueeze(1).ge(0))
        active.logical_or_(same_image)
        del same_image
    else:
        active.fill_(True)
    if seen_padding:
        key_mask = torch.tensor(key_valid, dtype=torch.bool, device=device)
        active.logical_and_(key_mask.unsqueeze(0))
    if sp_padding != 0:
        allowed[:, :, joint_tokens:, :joint_tokens].copy_(
            allowed[:, :, prefix_tokens : prefix_tokens + 1, :joint_tokens]
        )
    return allowed


def _build_rope_tables(
    axes_dims: tuple[int, int, int],
    frame_coords: Sequence[int],
    row_coords: Sequence[int],
    col_coords: Sequence[int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos_parts: list[torch.Tensor] = []
    sin_parts: list[torch.Tensor] = []
    for axis_dim, coords in zip(axes_dims, (frame_coords, row_coords, col_coords)):
        if axis_dim <= 0 or axis_dim % 2 != 0:
            raise ValueError(f"Invalid RoPE axis dimension: {axis_dim}")
        exponent = torch.arange(0, axis_dim, 2, dtype=torch.float32) / float(axis_dim)
        frequency = 1.0 / torch.pow(10000.0, exponent)
        angle = torch.tensor(coords, dtype=torch.float32).unsqueeze(1) * frequency
        cos_parts.append(torch.cos(angle))
        sin_parts.append(torch.sin(angle))
    return torch.cat(cos_parts, dim=-1).to(device=device), torch.cat(sin_parts, dim=-1).to(device=device)


def prepare_sequence_layout(
    image_pad_mask: torch.Tensor,
    prompt_mask: torch.Tensor | None,
    image_shapes: Sequence[ImageShape],
    axes_dims: Sequence[int],
    device: torch.device,
    *,
    causal_block: bool = True,
    allow_piecewise: bool = False,
    sp_size: int = 1,
) -> SequenceLayout:
    if image_pad_mask.ndim != 2 or image_pad_mask.shape[0] != 1 or image_pad_mask.dtype != torch.bool:
        raise ValueError("image_pad_mask must be a [1, L] bool tensor")
    if not image_shapes or len(axes_dims) != 3:
        raise ValueError("prepare_sequence_layout requires nonempty image_shapes and 3 axes_dims")

    prompt_tokens = int(image_pad_mask.shape[1])
    if prompt_tokens <= 0:
        raise ValueError("prompt_tokens must be positive")
    slots = image_pad_mask.to(torch.device("cpu")).contiguous()
    if prompt_mask is not None:
        valid = prompt_mask.to(torch.device("cpu")).contiguous()
        if valid.shape != slots.shape:
            raise ValueError("prompt_mask shape must match image_pad_mask")
        if not bool(((valid == 0) | (valid == 1)).all().item()):
            raise ValueError("prompt_mask must contain 0/1 values")
        valid = valid.to(torch.bool)
    else:
        valid = torch.ones_like(slots)

    if not bool(valid[0, 0].item()):
        raise ValueError("Expected right-padded nonempty VLM sequence")

    slot_list = slots[0].tolist()
    valid_list = valid[0].tolist()

    image_tokens = 0
    for frames, height, width in image_shapes:
        if frames != 1 or height <= 0 or width <= 0 or height % 2 != 0 or width % 2 != 0:
            raise ValueError(f"Invalid latent image shape: {(frames, height, width)}")
        image_tokens += height * width

    target_tokens = image_shapes[-1][1] * image_shapes[-1][2]
    condition_tokens = image_tokens - target_tokens
    if int(slots.sum().item()) * 4 != condition_tokens:
        raise ValueError("VLM image slots and VAE condition-image shapes disagree")

    joint_tokens = prompt_tokens + 3 * (condition_tokens // 4) + target_tokens
    source, positions, ids, key_valid, frame_coords, row_coords, col_coords, seen_padding = (
        _assemble_sequence_coordinates(
            slot_list,
            valid_list,
            image_shapes,
            prompt_tokens=prompt_tokens,
            target_tokens=target_tokens,
            joint_tokens=joint_tokens,
        )
    )

    image_ids = torch.tensor(ids, dtype=torch.long, device=device)
    indices = torch.arange(joint_tokens, dtype=torch.long, device=device)
    sp_padding = ((-target_tokens) % sp_size) if sp_size > 1 else 0
    piecewise = allow_piecewise and causal_block and not seen_padding and condition_tokens == 0 and sp_padding == 0
    allowed: torch.Tensor | None = None
    if not piecewise:
        prefix_tokens = joint_tokens - target_tokens
        validate_dense_attention_mask_budget(
            prefix_tokens=prefix_tokens,
            target_tokens=target_tokens,
            causal_block=causal_block,
            has_padding=seen_padding,
            condition_tokens=condition_tokens,
            allow_piecewise=allow_piecewise,
            sp_size=sp_size,
        )
        allowed = _build_dense_attention_mask(
            indices,
            image_ids,
            key_valid,
            joint_tokens=joint_tokens,
            prefix_tokens=prefix_tokens,
            causal_block=causal_block,
            seen_padding=seen_padding,
            sp_padding=sp_padding,
            device=device,
        )

    rope_cos, rope_sin = _build_rope_tables(axes_dims, frame_coords, row_coords, col_coords, device)
    return SequenceLayout(
        source_indices=torch.tensor(source, dtype=torch.long, device=device),
        image_positions=torch.tensor(positions, dtype=torch.long, device=device),
        image_ids=image_ids,
        target_mask=indices.ge(joint_tokens - target_tokens),
        allowed_attention=allowed,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        target_tokens=target_tokens,
        prefix_tokens=joint_tokens - target_tokens,
        prompt_tokens=prompt_tokens,
        has_padding=seen_padding,
        attention_query_offset=0,
        piecewise_prefill=piecewise,
    )


def _can_use_musa_triton(input_tensor: torch.Tensor, layout: SequenceLayout) -> bool:
    """Return whether the MUSA Triton rotary kernels accept this tensor and layout.

    Shared eligibility gate for both the ``[1, S, 32, 128]`` rotary input and the
    ``[1, S, 3 * 4096]`` packed QKV projection: Triton runs on contiguous BF16
    MUSA tensors whose element count fits the kernels' signed int32 offsets, in
    inference/no-grad mode, with matching contiguous FP32 ``[S, 64]`` tables.
    """
    seq_len = input_tensor.shape[1]
    return (
        _HAS_TRITON
        and input_tensor.device.type == "musa"
        and input_tensor.dtype == torch.bfloat16
        and 0 < input_tensor.numel() < 2**31  # Triton uses signed 32-bit element offsets.
        and input_tensor.is_contiguous()
        and not torch.is_grad_enabled()
        and all(
            table.shape == (seq_len, 64)
            and table.device == input_tensor.device
            and table.dtype == torch.float32
            and table.is_contiguous()
            for table in (layout.rope_cos, layout.rope_sin)
        )
    )


def _can_use_triton_qk_norm(
    qkv: torch.Tensor,
    layout: SequenceLayout,
    num_heads: int,
    head_dim: int,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
) -> bool:
    """Return whether the fused Triton QK norm+RoPE kernels accept this projection.

    Mirrors the ``_validate_rope``/``_validate_projection`` contract in
    ``qwen_image_rotary`` so the fused launch is taken only when those checks
    would pass; otherwise the caller keeps the eager path.
    """
    return (
        (num_heads, head_dim) == (32, 128)
        and qkv.ndim == 3
        and qkv.shape[0] == 1
        and qkv.shape[2] == 3 * 4096
        and _can_use_musa_triton(qkv, layout)
        and all(
            weight.shape == (128,)
            and weight.dtype == qkv.dtype
            and weight.device == qkv.device
            and weight.is_contiguous()
            for weight in (q_weight, k_weight)
        )
    )


def apply_rotary(input_tensor: torch.Tensor, layout: SequenceLayout) -> torch.Tensor:
    """Apply FP32 adjacent-pair interleaved 3D RoPE matching diffusers/C++."""
    if input_tensor.ndim != 4:
        raise ValueError(f"apply_rotary expects [B, S, H, D], got {tuple(input_tensor.shape)}")
    seq_len = int(input_tensor.shape[1])
    head_dim = int(input_tensor.shape[3])
    expected_seq, half_dim = int(layout.rope_cos.shape[0]), int(layout.rope_cos.shape[1])
    if seq_len != expected_seq or head_dim != 2 * half_dim:
        raise ValueError(
            f"apply_rotary shape mismatch: input={tuple(input_tensor.shape)}, rope_cos={tuple(layout.rope_cos.shape)}"
        )
    if input_tensor.shape == (1, seq_len, 32, 128) and _can_use_musa_triton(input_tensor, layout):
        from xllm.python_v2.platforms.musa.ops.triton.qwen_image_rotary import apply_interleaved_rope

        return apply_interleaved_rope(input_tensor, layout.rope_cos, layout.rope_sin)

    pairs = input_tensor.to(torch.float32).reshape(input_tensor.shape[0], seq_len, input_tensor.shape[2], half_dim, 2)
    even = pairs[..., 0]
    odd = pairs[..., 1]
    cosine = layout.rope_cos.unsqueeze(0).unsqueeze(2)
    sine = layout.rope_sin.unsqueeze(0).unsqueeze(2)
    rotated = torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1)
    return rotated.flatten(-2).to(input_tensor.dtype)


@dataclass
class PrefixLayerKV:
    key: torch.Tensor | None = None
    value: torch.Tensor | None = None


class PrefixKVCache:
    """Exact request-local and CFG-branch-local prefix KV cache."""

    def __init__(self, num_layers: int) -> None:
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        self._layers = [PrefixLayerKV() for _ in range(num_layers)]
        self._decode_layout: SequenceLayout | None = None
        self._source_identity: torch.Tensor | None = None
        self._prompt_identity: torch.Tensor | None = None
        self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def num_layers(self) -> int:
        return len(self._layers)

    def layer(self, index: int) -> PrefixLayerKV:
        return self._layers[index]

    @property
    def decode_layout(self) -> SequenceLayout:
        if self._decode_layout is None:
            raise RuntimeError("PrefixKVCache has not been bound")
        return self._decode_layout

    def bind(
        self,
        layout: SequenceLayout,
        prompt: torch.Tensor,
        *,
        build_decode_layout: bool = True,
    ) -> None:
        if self._source_identity is not None:
            if self._source_identity is not layout.source_indices:
                raise RuntimeError("Prefix cache layout changed")
            if self._prompt_identity is not prompt:
                raise RuntimeError("Prefix cache prompt/CFG branch changed")
            if build_decode_layout and self._decode_layout is None:
                raise RuntimeError("PrefixKVCache was bound without a decode layout")
            return
        if layout.prefix_tokens <= 0 or layout.target_tokens <= 0:
            raise ValueError("PrefixKVCache requires positive prefix and target token counts")
        self._source_identity = layout.source_indices
        self._prompt_identity = prompt
        if not build_decode_layout:
            return
        decode_allowed: torch.Tensor | None = None
        if layout.has_padding:
            if layout.allowed_attention is None:
                raise RuntimeError("Padded sequence layout is missing allowed_attention")
            decode_view = layout.allowed_attention[:, :, layout.prefix_tokens :, :]
            decode_allowed = decode_view if decode_view.is_contiguous() else decode_view.contiguous()
        self._decode_layout = SequenceLayout(
            source_indices=layout.source_indices,
            image_positions=layout.image_positions,
            image_ids=layout.image_ids,
            target_mask=layout.target_mask[layout.prefix_tokens :].clone(),
            allowed_attention=decode_allowed,
            rope_cos=layout.rope_cos[layout.prefix_tokens :].clone(),
            rope_sin=layout.rope_sin[layout.prefix_tokens :].clone(),
            target_tokens=layout.target_tokens,
            prefix_tokens=0,
            prompt_tokens=layout.prompt_tokens,
            has_padding=layout.has_padding,
            attention_query_offset=layout.prefix_tokens,
            piecewise_prefill=False,
        )

    def mark_ready(self, prefix_tokens: int) -> None:
        if self._ready:
            raise RuntimeError("PrefixKVCache is already marked ready")
        for layer_kv in self._layers:
            if layer_kv.key is None or layer_kv.value is None:
                raise RuntimeError("PrefixKVCache is incomplete after prefill")
            if (
                layer_kv.key.ndim != 4
                or layer_kv.key.shape[2] != prefix_tokens
                or layer_kv.key.shape != layer_kv.value.shape
            ):
                raise RuntimeError("PrefixKVCache entry shape mismatch")
        self._ready = True


class SpSequenceLayout:
    """Per-request Ulysses SP geometry (replicated prefix + sharded target tail)."""

    def __init__(self, full: SequenceLayout, rank: int, size: int) -> None:
        if size <= 1 or not 0 <= rank < size:
            raise ValueError(f"Invalid SP rank {rank} / size {size}")
        if full.target_tokens <= 0:
            raise ValueError("Ulysses SP requires a positive target token count")
        self.rank = rank
        self.size = size
        self.target_tokens = full.target_tokens
        self.prefix_tokens = full.prefix_tokens
        self._source_identity = full.source_indices
        self.shard_tokens = (full.target_tokens + size - 1) // size
        self.padding = self.shard_tokens * size - full.target_tokens
        self.piecewise_prefill = full.piecewise_prefill and self.padding == 0
        if not self.piecewise_prefill and full.allowed_attention is None:
            raise ValueError("Ulysses SP requires allowed_attention unless piecewise_prefill has zero padding")

        local_decode_cos = self.shard(full.rope_cos[full.prefix_tokens :], axis=0, pad_value=1.0)
        local_decode_sin = self.shard(full.rope_sin[full.prefix_tokens :], axis=0, pad_value=0.0)
        local_decode_target_mask = torch.ones((self.shard_tokens,), dtype=torch.bool, device=full.target_mask.device)

        self._local_decode = SequenceLayout(
            source_indices=full.source_indices,
            image_positions=full.image_positions,
            image_ids=full.image_ids,
            target_mask=local_decode_target_mask,
            allowed_attention=None,
            rope_cos=local_decode_cos,
            rope_sin=local_decode_sin,
            target_tokens=self.shard_tokens,
            prefix_tokens=0,
            prompt_tokens=full.prompt_tokens,
            has_padding=full.has_padding or self.padding != 0,
            attention_query_offset=full.prefix_tokens,
            piecewise_prefill=False,
        )
        self._local_prefill = SequenceLayout(
            source_indices=full.source_indices,
            image_positions=full.image_positions,
            image_ids=full.image_ids,
            target_mask=torch.cat((full.target_mask[: full.prefix_tokens], local_decode_target_mask), dim=0),
            allowed_attention=None,
            rope_cos=torch.cat((full.rope_cos[: full.prefix_tokens], local_decode_cos), dim=0),
            rope_sin=torch.cat((full.rope_sin[: full.prefix_tokens], local_decode_sin), dim=0),
            target_tokens=self.shard_tokens,
            prefix_tokens=full.prefix_tokens,
            prompt_tokens=full.prompt_tokens,
            has_padding=full.has_padding or self.padding != 0,
            attention_query_offset=0,
            piecewise_prefill=self.piecewise_prefill,
        )

        self._prefill_mask: torch.Tensor | None = None
        self._decode_mask: torch.Tensor | None = None
        if not self.piecewise_prefill:
            assert full.allowed_attention is not None
            total = full.prefix_tokens + full.target_tokens
            padded_total = total + self.padding
            if self.padding == 0 or full.allowed_attention.shape[-1] == padded_total:
                self._prefill_mask = full.allowed_attention
            else:
                validate_dense_attention_mask_budget(
                    prefix_tokens=full.prefix_tokens,
                    target_tokens=full.target_tokens,
                    causal_block=True,
                    has_padding=full.has_padding,
                    condition_tokens=0,
                    allow_piecewise=False,
                    sp_size=size,
                )
                prefill_mask = torch.zeros(
                    (1, 1, padded_total, padded_total),
                    dtype=full.allowed_attention.dtype,
                    device=full.allowed_attention.device,
                )
                prefill_mask[:, :, :total, :total].copy_(full.allowed_attention)
                prefill_mask[:, :, total:, :total].copy_(
                    full.allowed_attention[:, :, full.prefix_tokens : full.prefix_tokens + 1, :]
                )
                self._prefill_mask = prefill_mask
            # Ownership of dense mask transfers to SpSequenceLayout so full.allowed_attention does not linger.
            full.allowed_attention = None
            if full.has_padding or self.padding != 0:
                decode_view = self._prefill_mask[:, :, full.prefix_tokens :, :]
                self._decode_mask = decode_view if decode_view.is_contiguous() else decode_view.contiguous()

    def shard(self, target: torch.Tensor, axis: int, pad_value: float = 0.0) -> torch.Tensor:
        if target.shape[axis] != self.target_tokens:
            raise ValueError(f"Expected target dim {self.target_tokens}, got {target.shape[axis]}")
        padded = target
        if self.padding != 0:
            pad_shape = list(target.shape)
            pad_shape[axis] = self.padding
            padded = torch.cat(
                (target, torch.full(pad_shape, pad_value, dtype=target.dtype, device=target.device)),
                dim=axis,
            )
        return padded.narrow(axis, self.rank * self.shard_tokens, self.shard_tokens).contiguous()

    def split_joint(self, joint: torch.Tensor) -> torch.Tensor:
        if joint.shape[1] != self.prefix_tokens + self.target_tokens:
            raise ValueError("Joint tensor length does not match SP layout")
        return torch.cat(
            (joint[:, : self.prefix_tokens, :], self.shard(joint[:, self.prefix_tokens :, :], axis=1)),
            dim=1,
        )

    def validate(self, full: SequenceLayout) -> None:
        if self._source_identity is not full.source_indices:
            raise RuntimeError("SP branch/layout changed")

    def local(self, decode: bool) -> SequenceLayout:
        return self._local_decode if decode else self._local_prefill

    def attention_mask(self, decode: bool) -> torch.Tensor | None:
        return self._decode_mask if decode else self._prefill_mask


@dataclass(frozen=True)
class _SpDirectDecodeExchange:
    """Opaque per-layer SP direct-push exchange token pairing QKV and attention-output pushes."""

    slot: SpDirectSlot
    num_heads: int
    head_dim: int
    workspace: DitIpcWorkspace


class UlyssesContext:
    """Ulysses all-to-all transport over the MUSA dit_sp process group."""

    def __init__(
        self,
        full: SequenceLayout,
        *,
        group_name: str,
        rank: int,
        size: int,
        ipc: DitIpcWorkspace | None = None,
    ) -> None:
        self.layout = SpSequenceLayout(full, rank, size)
        self.group_name = group_name
        if ipc is not None and (ipc.role != "sp" or ipc.world_size != size or ipc.rank != rank):
            raise ValueError(
                f"SP IPC workspace mismatch: got role={ipc.role!r} rank={ipc.rank}/{ipc.world_size}, "
                f"expected role='sp' rank={rank}/{size}"
            )
        self._ipc = ipc

    def try_direct_decode_qkv(
        self,
        qkv: torch.Tensor,
        *,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        cache: PrefixLayerKV | None,
        num_heads: int,
        head_dim: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, _SpDirectDecodeExchange] | None:
        """Run fused QK-Norm + RoPE + prefix KV SP direct push when eligible, else return None."""
        ipc = self._ipc
        if ipc is None or torch.is_grad_enabled() or cache is None or cache.key is None or cache.value is None:
            return None
        if (
            qkv.ndim != 3
            or self.layout.size != ipc.world_size
            or self.layout.rank != ipc.rank
            or num_heads <= 0
            or num_heads % self.layout.size != 0
            or head_dim <= 0
            or head_dim % 2 != 0
        ):
            return None
        s_loc = self.layout.shard_tokens
        h_loc = num_heads // self.layout.size
        expected_prefix_shape = (1, h_loc, self.layout.prefix_tokens, head_dim)
        if (
            qkv.shape != (1, s_loc, 3 * num_heads * head_dim)
            or cache.key.dtype != torch.bfloat16
            or cache.value.dtype != torch.bfloat16
            or cache.key.device != qkv.device
            or cache.value.device != qkv.device
            or cache.key.shape != expected_prefix_shape
            or cache.value.shape != expected_prefix_shape
            or rope_cos.shape != (s_loc, head_dim // 2)
            or rope_sin.shape != (s_loc, head_dim // 2)
            or rope_cos.dtype != torch.float32
            or rope_sin.dtype != torch.float32
            or rope_cos.device != qkv.device
            or rope_sin.device != qkv.device
            or norm_q_weight.shape != (head_dim,)
            or norm_k_weight.shape != (head_dim,)
            or norm_q_weight.dtype != torch.bfloat16
            or norm_k_weight.dtype != torch.bfloat16
            or norm_q_weight.device != qkv.device
            or norm_k_weight.device != qkv.device
            or isinstance(eps, bool)
            or not math.isfinite(eps)
            or eps <= 0.0
            or not ipc.can_direct_push_sp(
                num_heads=num_heads,
                head_dim=head_dim,
                s_loc=s_loc,
                prefix=self.layout.prefix_tokens,
                dtype=qkv.dtype,
                device=qkv.device,
            )
        ):
            return None
        slot = ipc.next_sp_direct_slot(
            h_loc=h_loc,
            s_loc=s_loc,
            prefix=self.layout.prefix_tokens,
            head_dim=head_dim,
        )
        q_ipc, k_ipc, v_ipc = ipc.direct_push_qkv(
            qkv,
            norm_q_weight,
            norm_k_weight,
            rope_cos,
            rope_sin,
            cache.key,
            cache.value,
            slot=slot,
            eps=eps,
        )
        exchange = _SpDirectDecodeExchange(slot=slot, num_heads=num_heads, head_dim=head_dim, workspace=ipc)
        return q_ipc, k_ipc, v_ipc, exchange

    def finish_direct_decode_attn_out(
        self,
        head_output: torch.Tensor,
        exchange: _SpDirectDecodeExchange,
    ) -> torch.Tensor:
        """Complete a paired SP direct-push decode exchange and return the local sequence shard."""
        if self._ipc is None or exchange.workspace is not self._ipc:
            raise ValueError("SP direct decode output exchange does not belong to this UlyssesContext")
        return self._ipc.direct_push_attn_out(
            head_output,
            slot=exchange.slot,
            num_heads=exchange.num_heads,
            head_dim=exchange.head_dim,
        )

    def qkv_to_head_shard(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
            raise ValueError(
                f"qkv_to_head_shard requires matching 4D q/k/v shapes, got "
                f"q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
            )
        if k.dtype != q.dtype or v.dtype != q.dtype or k.device != q.device or v.device != q.device:
            raise ValueError(
                f"qkv_to_head_shard requires matching q/k/v dtype and device, got "
                f"q=({q.dtype}, {q.device}), k=({k.dtype}, {k.device}), v=({v.dtype}, {v.device})"
            )
        group_size = self.layout.size
        validate_ulysses_head_partition(q.shape[1], group_size)
        batch, heads, local_tokens, head_dim = q.shape
        local_heads = heads // group_size
        split_shape = (batch, group_size, local_heads, local_tokens, head_dim)

        def _split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape(split_shape).permute(1, 0, 2, 3, 4)

        send = torch.stack((_split_heads(q), _split_heads(k), _split_heads(v)), dim=1).contiguous()
        return self.exchange_packed_qkv(send)

    def _exchange_qkv(self, send: torch.Tensor) -> torch.Tensor:
        received = torch.empty_like(send)
        distributed.group_all_to_all_single(received, send, group_name=self.group_name)
        return received

    def exchange_packed_qkv(self, send: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        received = self._exchange_qkv(send)
        unpacked = received.permute(1, 2, 3, 0, 4, 5).contiguous().flatten(3, 4)
        return unpacked[0], unpacked[1], unpacked[2]

    def exchange_qkv_with_prefix(
        self, send: torch.Tensor, prefix_q: torch.Tensor, prefix_k: torch.Tensor, prefix_v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from xllm.python_v2.platforms.musa.ops.triton.qwen_image_rotary import unpack_qkv_with_prefix

        if (
            send.ndim != 6
            or prefix_k.ndim != 4
            or send.shape[0] != self.layout.size
            or send.shape[4] != self.layout.shard_tokens
            or prefix_k.shape[2] != self.layout.prefix_tokens
        ):
            raise ValueError("Packed QKV or prefix does not match the Ulysses sequence layout")
        exchange = partial(distributed.group_all_to_all_single, group_name=self.group_name)
        return unpack_qkv_with_prefix(send, prefix_q, prefix_k, prefix_v, exchange=exchange)

    def to_sequence_shard(self, input_tensor: torch.Tensor) -> torch.Tensor:
        # input_tensor: [B, local_heads, sp_size * shard_tokens, D]
        group_size = self.layout.size
        batch, local_heads, global_tokens, head_dim = input_tensor.shape
        if global_tokens % group_size != 0:
            raise ValueError("Global sequence length must be divisible by sp_size")
        shard_tokens = global_tokens // group_size
        send = (
            input_tensor.reshape(batch, local_heads, group_size, shard_tokens, head_dim)
            .permute(2, 0, 1, 3, 4)
            .contiguous()
        )
        received = torch.empty_like(send)
        distributed.group_all_to_all_single(received, send, group_name=self.group_name)
        return (
            received.permute(1, 0, 2, 3, 4)
            .contiguous()
            .reshape(batch, local_heads * group_size, shard_tokens, head_dim)
        )

    def gather_prefix_heads(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return distributed.group_all_gather(input_tensor, dim=1, group_name=self.group_name)

    def gather_target(self, input_tensor: torch.Tensor) -> torch.Tensor:
        gathered = distributed.group_all_gather(input_tensor, dim=1, group_name=self.group_name)
        return gathered[:, : self.layout.target_tokens, :].contiguous()


class _RmsNorm(nn.Module):
    """FP32-accumulated RMSNorm supporting zero-centered modulation (weight + 1.0).

    Kept separate from ``ops.normalization.RMSNorm`` (``xllm_ops.rms_norm``) so
    both zero-centered text/block norms and Q/K norms match native QwenImage21
    FP32 variance/scale semantics.
    """

    def __init__(self, dim: int, eps: float, *, zero_centered: bool, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self._eps = eps
        self._zero_centered = zero_centered
        self.weight = nn.Parameter(torch.empty((dim,), dtype=dtype, device=device))

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        x = input_tensor.to(torch.float32)
        x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self._eps)
        if self._zero_centered:
            return (x * (self.weight.to(torch.float32) + 1.0)).to(input_tensor.dtype)
        return x.to(input_tensor.dtype) * self.weight


class _TextProjection(nn.Module):
    def __init__(self, context_dim: int, dim: int, eps: float, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.text_norm = _RmsNorm(context_dim, eps, zero_centered=True, dtype=dtype, device=device)
        self.in_layer = nn.Linear(context_dim, dim, bias=False, dtype=dtype, device=device)
        self.out_layer = nn.Linear(dim, dim, bias=False, dtype=dtype, device=device)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.out_layer(F.gelu(self.in_layer(self.text_norm(input_tensor)), approximate="tanh"))


class _TimestepEmbedder(nn.Module):
    def __init__(self, dim: int, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(256, dim, bias=False, dtype=dtype, device=device)
        self.linear_2 = nn.Linear(dim, dim, bias=False, dtype=dtype, device=device)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(input_tensor)))


class _TimeProjection(nn.Module):
    _frequencies: torch.Tensor

    def __init__(self, dim: int, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.timestep_embedder = _TimestepEmbedder(dim, dtype, device)
        frequencies = torch.exp(-math.log(10000.0) * torch.arange(128, dtype=torch.float32) / 128.0)
        self.register_buffer("_frequencies", frequencies.to(device=device), persistent=False)

    def forward(self, timestep: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        angles = timestep.to(torch.float32).unsqueeze(1) * 1000.0 * self._frequencies.to(timestep.device)
        embedding = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)
        return self.timestep_embedder(embedding.to(timestep.dtype).to(hidden.dtype))


def _transformer_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    allowed: torch.Tensor | None,
    causal_prefix_tokens: int = 0,
) -> torch.Tensor:
    if allowed is None:
        if causal_prefix_tokens > 0:
            prefix = F.scaled_dot_product_attention(
                q[:, :, :causal_prefix_tokens, :],
                k[:, :, :causal_prefix_tokens, :],
                v[:, :, :causal_prefix_tokens, :],
                is_causal=True,
            )
            image = F.scaled_dot_product_attention(
                q[:, :, causal_prefix_tokens:, :],
                k,
                v,
                is_causal=False,
            )
            return torch.cat((prefix, image), dim=2)
        return F.scaled_dot_product_attention(q, k, v, is_causal=False)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)


class _Attention(nn.Module):
    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        eps: float,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self._heads = num_heads
        self._head_dim = head_dim
        self._eps = eps
        dim = num_heads * head_dim
        self.to_qkv = nn.Linear(dim, 3 * dim, bias=False, dtype=dtype, device=device)
        self.norm_q = _RmsNorm(head_dim, self._eps, zero_centered=False, dtype=dtype, device=device)
        self.norm_k = _RmsNorm(head_dim, self._eps, zero_centered=False, dtype=dtype, device=device)
        self.to_out = nn.Sequential(nn.Linear(dim, dim, bias=False, dtype=dtype, device=device))

    def _attention_from_qkv(
        self,
        qkv: torch.Tensor,
        layout: SequenceLayout,
        *,
        cache: PrefixLayerKV | None = None,
        decode: bool = False,
        sp: UlyssesContext | None = None,
    ) -> torch.Tensor:
        batch, seq_len, _ = qkv.shape
        if decode and sp is not None:
            direct = sp.try_direct_decode_qkv(
                qkv,
                norm_q_weight=self.norm_q.weight,
                norm_k_weight=self.norm_k.weight,
                rope_cos=layout.rope_cos,
                rope_sin=layout.rope_sin,
                cache=cache,
                num_heads=self._heads,
                head_dim=self._head_dim,
                eps=self._eps,
            )
            if direct is not None:
                q_ipc, k_ipc, v_ipc, exchange = direct
                del qkv
                head_output = _transformer_attention(
                    q_ipc,
                    k_ipc,
                    v_ipc,
                    sp.layout.attention_mask(True),
                    causal_prefix_tokens=0,
                )
                return sp.finish_direct_decode_attn_out(head_output, exchange)
        qkv_shape = (batch, seq_len, self._heads, self._head_dim)
        use_triton = _can_use_triton_qk_norm(
            qkv, layout, self._heads, self._head_dim, self.norm_q.weight, self.norm_k.weight
        )
        send = None
        if use_triton and sp is not None:
            from xllm.python_v2.platforms.musa.ops.triton.qwen_image_rotary import fused_qk_norm_rope_pack

            prefix_qkv, send = fused_qk_norm_rope_pack(
                qkv,
                self.norm_q.weight,
                self.norm_k.weight,
                layout.rope_cos,
                layout.rope_sin,
                self._eps,
                sp.layout.size,
                0 if decode else sp.layout.prefix_tokens,
            )
            del qkv
            q, k, v = prefix_qkv.unbind(0)
            del prefix_qkv
        else:
            q_raw, k_raw, v_raw = qkv.chunk(3, dim=-1)
            if use_triton:
                from xllm.python_v2.platforms.musa.ops.triton.qwen_image_rotary import fused_qk_norm_rope

                q, k = fused_qk_norm_rope(
                    qkv, self.norm_q.weight, self.norm_k.weight, layout.rope_cos, layout.rope_sin, self._eps
                )
            else:
                q = apply_rotary(self.norm_q(q_raw.reshape(qkv_shape)).to(qkv.dtype), layout)
                k = apply_rotary(self.norm_k(k_raw.reshape(qkv_shape)).to(qkv.dtype), layout)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v_raw.reshape(qkv_shape).transpose(1, 2)

        if sp is not None:
            geometry = sp.layout
            validate_ulysses_head_partition(self._heads, geometry.size)
            head_count = self._heads // geometry.size
            head_begin = geometry.rank * head_count
            head_end = head_begin + head_count
            prefix = 0 if decode else geometry.prefix_tokens
            prefix_q = q[:, head_begin:head_end, :prefix, :]
            if decode:
                if cache is None or cache.key is None or cache.value is None:
                    raise RuntimeError("Missing prefix KV cache during SP decode")
                prefix_k = cache.key
                prefix_v = cache.value
            else:
                prefix_k = k[:, head_begin:head_end, :prefix, :]
                prefix_v = v[:, head_begin:head_end, :prefix, :]
                if cache is not None:
                    if cache.key is not None or cache.value is not None:
                        raise RuntimeError("PrefixLayerKV already populated during prefill")
                    cache.key = prefix_k.clone().contiguous()
                    cache.value = prefix_v.clone().contiguous()
            # On short shards the extra Triton launch overhead outweighs the saved copies.
            if send is not None and geometry.shard_tokens >= 1024:
                joint_q, joint_k, joint_v = sp.exchange_qkv_with_prefix(send, prefix_q, prefix_k, prefix_v)
            else:
                if send is not None:
                    target_q, target_k, target_v = sp.exchange_packed_qkv(send)
                else:
                    target_q, target_k, target_v = sp.qkv_to_head_shard(
                        q[:, :, prefix:, :], k[:, :, prefix:, :], v[:, :, prefix:, :]
                    )
                joint_q = target_q if decode else torch.cat((prefix_q, target_q), dim=2)
                joint_k = torch.cat((prefix_k, target_k), dim=2)
                joint_v = torch.cat((prefix_v, target_v), dim=2)
                del target_q, target_k, target_v
            # Even empty prefix views retain the entire packed send buffer during decode.
            del q, k, v, prefix_q, prefix_k, prefix_v, send
            head_output = _transformer_attention(
                joint_q,
                joint_k,
                joint_v,
                geometry.attention_mask(decode),
                causal_prefix_tokens=prefix if (not decode and geometry.piecewise_prefill) else 0,
            )
            target_output = sp.to_sequence_shard(head_output[:, :, prefix:, :])
            if decode:
                result = target_output
            else:
                prefix_output = sp.gather_prefix_heads(head_output[:, :, :prefix, :])
                result = torch.cat((prefix_output, target_output), dim=2)
        else:
            if not decode and cache is not None:
                if cache.key is not None or cache.value is not None:
                    raise RuntimeError("PrefixLayerKV already populated during prefill")
                cache.key = k[:, :, : layout.prefix_tokens, :].clone().contiguous()
                cache.value = v[:, :, : layout.prefix_tokens, :].clone().contiguous()
            if decode:
                if cache is None or cache.key is None or cache.value is None:
                    raise RuntimeError("Missing prefix KV cache during decode")
                k = torch.cat((cache.key, k), dim=2)
                v = torch.cat((cache.value, v), dim=2)
            result = _transformer_attention(
                q,
                k,
                v,
                layout.allowed_attention,
                causal_prefix_tokens=layout.prefix_tokens if layout.piecewise_prefill else 0,
            )

        return result.transpose(1, 2).reshape(batch, seq_len, self._heads * self._head_dim)

    def forward(
        self,
        input_tensor: torch.Tensor,
        layout: SequenceLayout,
        *,
        cache: PrefixLayerKV | None = None,
        decode: bool = False,
        sp: UlyssesContext | None = None,
    ) -> torch.Tensor:
        qkv = self.to_qkv(input_tensor)
        return self.to_out(self._attention_from_qkv(qkv, layout, cache=cache, decode=decode, sp=sp))

    def forward_cfg_pair(
        self,
        input_pair: torch.Tensor,
        pos_layout: SequenceLayout,
        neg_layout: SequenceLayout,
        *,
        pos_cache: PrefixLayerKV,
        neg_cache: PrefixLayerKV,
        pos_sp: UlyssesContext | None = None,
        neg_sp: UlyssesContext | None = None,
    ) -> torch.Tensor:
        if input_pair.ndim != 3 or input_pair.shape[0] != 2:
            raise ValueError(f"Expected batched CFG input [2, S, D], got {tuple(input_pair.shape)}")
        qkv_pair = self.to_qkv(input_pair)
        # Slicing dim 0 on contiguous [2, S, 3*D] yields contiguous [1, S, 3*D] views with zero copy.
        pos_out = self._attention_from_qkv(qkv_pair[0:1], pos_layout, cache=pos_cache, decode=True, sp=pos_sp)
        neg_out = self._attention_from_qkv(qkv_pair[1:2], neg_layout, cache=neg_cache, decode=True, sp=neg_sp)
        del qkv_pair
        return self.to_out(torch.cat((pos_out, neg_out), dim=0))


class _SwiGlu(nn.Module):
    def __init__(self, dim: int, hidden: int, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False, dtype=dtype, device=device)
        self.out = nn.Linear(hidden, dim, bias=False, dtype=dtype, device=device)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.out(silu_and_mul(self.gate_up(input_tensor)))


@dataclass(frozen=True)
class _BlockModulation:
    scale1: torch.Tensor
    gate1_tanh: torch.Tensor
    scale2: torch.Tensor
    gate2_tanh: torch.Tensor


def _select_modulation(
    parameters: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    causal_condition: bool,
    decode: bool,
) -> torch.Tensor:
    if not causal_condition:
        return parameters.unsqueeze(1)
    if parameters.shape[0] != 2:
        raise ValueError(f"Expected 2 modulation rows (t and t=0), got {parameters.shape[0]}")
    if decode:
        return parameters[0:1].unsqueeze(1)
    return torch.where(
        target_mask.reshape(1, -1, 1),
        parameters[0:1].unsqueeze(1),
        parameters[1:2].unsqueeze(1),
    )


def _prepare_block_modulation(
    modulation: torch.Tensor,
    layout: SequenceLayout,
    *,
    causal_condition: bool,
    decode: bool,
) -> _BlockModulation:
    scale1, gate1, scale2, gate2 = modulation.chunk(4, dim=-1)
    return _BlockModulation(
        scale1=_select_modulation(scale1, layout.target_mask, causal_condition=causal_condition, decode=decode),
        gate1_tanh=_select_modulation(
            gate1, layout.target_mask, causal_condition=causal_condition, decode=decode
        ).tanh(),
        scale2=_select_modulation(scale2, layout.target_mask, causal_condition=causal_condition, decode=decode),
        gate2_tanh=_select_modulation(
            gate2, layout.target_mask, causal_condition=causal_condition, decode=decode
        ).tanh(),
    )


def _can_use_triton_elementwise(hidden: torch.Tensor, eps: float) -> bool:
    """Return whether the fused MUSA Triton AdaLN / gated-residual kernels apply."""
    return (
        _HAS_TRITON
        and hidden.device.type == "musa"
        and hidden.dtype == torch.bfloat16
        and hidden.ndim == 3
        and hidden.shape[0] > 0
        and hidden.shape[1] > 0
        and hidden.shape[2] == 4096
        and hidden.is_contiguous()
        and not torch.is_grad_enabled()
        and not isinstance(eps, bool)
        and math.isfinite(eps)
        and eps > 0.0
    )


def _select_raw_modulation(
    parameters: torch.Tensor,
    *,
    causal_condition: bool,
    decode: bool,
) -> torch.Tensor:
    if not causal_condition:
        if parameters.shape[0] != 1:
            raise ValueError(f"Expected 1 modulation row, got {parameters.shape[0]}")
        return parameters.contiguous()
    if parameters.shape[0] != 2:
        raise ValueError(f"Expected 2 modulation rows (t and t=0), got {parameters.shape[0]}")
    return parameters[0:1].contiguous() if decode else parameters.contiguous()


def _prepare_raw_block_modulation(
    modulation: torch.Tensor,
    *,
    causal_condition: bool,
    decode: bool,
) -> _BlockModulation:
    selected = _select_raw_modulation(modulation, causal_condition=causal_condition, decode=decode)
    scale1, gate1, scale2, gate2 = selected.chunk(4, dim=-1)
    return _BlockModulation(
        scale1=scale1.contiguous(),
        gate1_tanh=gate1.contiguous().tanh(),
        scale2=scale2.contiguous(),
        gate2_tanh=gate2.contiguous().tanh(),
    )


def _apply_adaptive_layer_norm(hidden: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    return F.layer_norm(hidden, (hidden.shape[-1],), eps=eps) * (1.0 + scale)


class _TransformerBlock(nn.Module):
    def __init__(self, config: QwenImage21TransformerConfig, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        dim = config.num_heads * config.head_dim
        self._eps = config.eps
        self.attn = _Attention(config.num_heads, config.head_dim, config.eps, dtype, device)
        self.img_mlp = _SwiGlu(dim, dim * config.mlp_ratio, dtype, device)

    def forward(
        self,
        hidden: torch.Tensor,
        modulation: _BlockModulation,
        layout: SequenceLayout,
        *,
        cache: PrefixLayerKV | None = None,
        decode: bool = False,
        sp: UlyssesContext | None = None,
    ) -> torch.Tensor:
        normalized = _apply_adaptive_layer_norm(hidden, modulation.scale1, self._eps)
        hidden = hidden + modulation.gate1_tanh * self.attn(normalized, layout, cache=cache, decode=decode, sp=sp)
        normalized = _apply_adaptive_layer_norm(hidden, modulation.scale2, self._eps)
        hidden = hidden + modulation.gate2_tanh * self.img_mlp(normalized)
        if hidden.dtype == torch.float16:
            return hidden.clamp(-65504.0, 65504.0)
        return hidden


class _OutputNorm(nn.Module):
    def __init__(
        self,
        dim: int,
        eps: float,
        *,
        causal_condition: bool,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self._eps = eps
        self._causal_condition = causal_condition
        self.linear = nn.Linear(dim, dim, bias=False, dtype=dtype, device=device)

    @property
    def eps(self) -> float:
        return self._eps

    def compute_raw_scale(self, time: torch.Tensor, *, decode: bool = False) -> torch.Tensor:
        return _select_raw_modulation(
            self.linear(F.silu(time)),
            causal_condition=self._causal_condition,
            decode=decode,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        time: torch.Tensor,
        layout: SequenceLayout,
        *,
        decode: bool = False,
    ) -> torch.Tensor:
        scale = _select_modulation(
            self.linear(F.silu(time)),
            layout.target_mask,
            causal_condition=self._causal_condition,
            decode=decode,
        )
        return _apply_adaptive_layer_norm(hidden, scale, self._eps)


class QwenImage21Transformer2DModel(nn.Module):
    """Qwen-Image-2.1 single-stream DiT backbone with prefix KV cache and Ulysses SP."""

    def __init__(
        self,
        config: QwenImage21TransformerConfig,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        config.validate()

        self.config = config
        self.dtype = dtype
        self.device = device
        dim = config.num_heads * config.head_dim

        self.img_in = nn.Linear(config.in_channels, dim, bias=False, dtype=dtype, device=device)
        self.txt_in = _TextProjection(config.context_in_dim, dim, config.eps, dtype, device)
        self.time_text_embed = _TimeProjection(dim, dtype, device)
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 4 * dim, bias=False, dtype=dtype, device=device),
        )
        self.transformer_blocks = nn.ModuleList(
            [_TransformerBlock(config, dtype, device) for _ in range(config.num_layers)]
        )
        self.norm_out = _OutputNorm(
            dim,
            config.eps,
            causal_condition=config.causal_condition,
            dtype=dtype,
            device=device,
        )
        self.proj_out = nn.Linear(dim, config.out_channels, bias=False, dtype=dtype, device=device)

    def prepare_layout(
        self,
        image_pad_mask: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        shapes: Sequence[ImageShape],
        device: torch.device,
        *,
        allow_piecewise: bool = False,
        sp_size: int = 1,
    ) -> SequenceLayout:
        return prepare_sequence_layout(
            image_pad_mask,
            prompt_mask,
            shapes,
            self.config.axes_dims_rope,
            device,
            causal_block=self.config.causal_block,
            allow_piecewise=allow_piecewise,
            sp_size=sp_size,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        encoder_hidden: torch.Tensor,
        timestep: torch.Tensor,
        layout: SequenceLayout,
        *,
        cache: PrefixKVCache | None = None,
        sp: UlyssesContext | None = None,
        sharded_io: bool = False,
    ) -> torch.Tensor:
        if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[2] != self.config.in_channels:
            raise ValueError(f"Expected hidden [1, S, {self.config.in_channels}], got {tuple(hidden.shape)}")
        if (
            encoder_hidden.ndim != 3
            or encoder_hidden.shape[0] != 1
            or encoder_hidden.shape[1] != layout.prompt_tokens
            or encoder_hidden.shape[2] != self.config.context_in_dim
        ):
            raise ValueError(f"Unexpected encoder_hidden shape {tuple(encoder_hidden.shape)}")
        if timestep.numel() != 1:
            raise ValueError("timestep must contain a single scalar")
        if sp is not None:
            validate_ulysses_head_partition(self.config.num_heads, sp.layout.size)
            sp.layout.validate(layout)

        decode = cache is not None and cache.ready
        if cache is not None:
            if not (self.config.causal_condition and self.config.causal_block):
                raise RuntimeError("Prefix KV cache requires causal_condition and causal_block")
            if cache.num_layers != self.config.num_layers:
                raise ValueError("PrefixKVCache layer count mismatch")
        if sharded_io and (sp is None or not decode):
            raise ValueError("sharded_io requires Ulysses SP decode with a ready PrefixKVCache")
        if sharded_io:
            assert sp is not None
            expected_tokens = sp.layout.shard_tokens
        else:
            expected_tokens = layout.target_tokens if decode else int(layout.image_positions.numel())
        if hidden.shape[1] != expected_tokens:
            raise ValueError(f"Expected {expected_tokens} latent tokens, got {hidden.shape[1]}")
        if cache is not None:
            cache.bind(layout, encoder_hidden, build_decode_layout=sp is None)

        active_layout = sp.layout.local(decode) if sp is not None else (cache.decode_layout if decode else layout)

        if decode:
            local_hidden = sp.layout.shard(hidden, axis=1) if (sp is not None and not sharded_io) else hidden
            joint = self.img_in(local_hidden)
        else:
            text = self.txt_in(encoder_hidden)
            target_pad = torch.zeros(
                (1, layout.target_tokens // 4, text.shape[2]),
                dtype=text.dtype,
                device=text.device,
            )
            joint = torch.cat((text, target_pad), dim=1).index_select(1, layout.source_indices)
            joint.index_copy_(1, layout.image_positions, self.img_in(hidden))
            if sp is not None:
                joint = sp.layout.split_joint(joint)

        t = timestep.to(device=hidden.device, dtype=hidden.dtype).reshape(1)
        if self.config.causal_condition:
            t = torch.cat((t, torch.zeros_like(t)), dim=0)
        time = self.time_text_embed(t, joint)
        modulation = self.modulation(time)
        if (
            _can_use_triton_elementwise(joint, self.config.eps)
            and _can_use_triton_elementwise(joint, self.norm_out.eps)
            and len(self.transformer_blocks) > 0
        ):
            from xllm.python_v2.platforms.musa.ops.triton.qwen_image_elementwise import (
                fused_adaln,
                fused_gated_residual_adaln,
            )

            raw_mod = _prepare_raw_block_modulation(
                modulation,
                causal_condition=self.config.causal_condition,
                decode=decode,
            )
            out_scale = self.norm_out.compute_raw_scale(time, decode=decode)
            target_mask = (
                active_layout.target_mask.contiguous() if (self.config.causal_condition and not decode) else None
            )
            eps = self.config.eps
            num_layers = len(self.transformer_blocks)
            hidden_buf = torch.empty_like(joint)
            norm_buf = torch.empty_like(joint)
            fused_adaln(joint, raw_mod.scale1, eps, target_mask=target_mask, out=norm_buf)
            for index, block in enumerate(self.transformer_blocks):
                layer_cache = cache.layer(index) if cache is not None else None
                attn_out = block.attn(norm_buf, active_layout, cache=layer_cache, decode=decode, sp=sp)
                fused_gated_residual_adaln(
                    joint,
                    attn_out,
                    raw_mod.gate1_tanh,
                    raw_mod.scale2,
                    eps,
                    target_mask=target_mask,
                    hidden_out=hidden_buf,
                    norm_out=norm_buf,
                )
                del attn_out
                joint, hidden_buf = hidden_buf, joint
                mlp_out = block.img_mlp(norm_buf)
                is_last = index + 1 == num_layers
                fused_gated_residual_adaln(
                    joint,
                    mlp_out,
                    raw_mod.gate2_tanh,
                    out_scale if is_last else raw_mod.scale1,
                    self.norm_out.eps if is_last else eps,
                    target_mask=target_mask,
                    hidden_out=hidden_buf,
                    norm_out=norm_buf,
                )
                del mlp_out
                joint, hidden_buf = hidden_buf, joint
            normalized = norm_buf
        else:
            block_modulation = _prepare_block_modulation(
                modulation,
                active_layout,
                causal_condition=self.config.causal_condition,
                decode=decode,
            )

            for index, block in enumerate(self.transformer_blocks):
                layer_cache = cache.layer(index) if cache is not None else None
                joint = block(
                    joint,
                    block_modulation,
                    active_layout,
                    cache=layer_cache,
                    decode=decode,
                    sp=sp,
                )

            normalized = self.norm_out(joint, time, active_layout, decode=decode)
        result = self.proj_out(normalized[:, active_layout.prefix_tokens :, :])
        if cache is not None and not decode:
            cache.mark_ready(layout.prefix_tokens)
        return sp.gather_target(result) if (sp is not None and not sharded_io) else result

    def forward_decode_cfg_pair(
        self,
        hidden: torch.Tensor,
        pos_encoder_hidden: torch.Tensor,
        neg_encoder_hidden: torch.Tensor,
        timestep: torch.Tensor,
        pos_layout: SequenceLayout,
        neg_layout: SequenceLayout,
        *,
        pos_cache: PrefixKVCache,
        neg_cache: PrefixKVCache,
        pos_sp: UlyssesContext | None = None,
        neg_sp: UlyssesContext | None = None,
        sharded_io: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run positive and negative decode CFG branches as a single B=2 batch."""
        if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[2] != self.config.in_channels:
            raise ValueError(f"Expected hidden [1, S, {self.config.in_channels}], got {tuple(hidden.shape)}")
        if timestep.numel() != 1:
            raise ValueError("timestep must contain a single scalar")
        if (pos_sp is None) != (neg_sp is None):
            raise ValueError("CFG decode pair requires both branches to use the same SP mode")
        if sharded_io and pos_sp is None:
            raise ValueError("sharded_io requires Ulysses SP contexts for CFG decode pair")
        if pos_layout.target_tokens != neg_layout.target_tokens:
            raise ValueError(
                f"CFG decode pair target token mismatch: pos={pos_layout.target_tokens}, neg={neg_layout.target_tokens}"
            )
        expected_tokens = (
            pos_sp.layout.shard_tokens if (sharded_io and pos_sp is not None) else pos_layout.target_tokens
        )
        if hidden.shape[1] != expected_tokens:
            raise ValueError(f"Expected {expected_tokens} latent tokens, got {hidden.shape[1]}")
        for label, enc, layout in (
            ("pos", pos_encoder_hidden, pos_layout),
            ("neg", neg_encoder_hidden, neg_layout),
        ):
            if (
                enc.ndim != 3
                or enc.shape[0] != 1
                or enc.shape[1] != layout.prompt_tokens
                or enc.shape[2] != self.config.context_in_dim
            ):
                raise ValueError(f"Unexpected {label} encoder_hidden shape {tuple(enc.shape)}")
        if not (self.config.causal_condition and self.config.causal_block):
            raise RuntimeError("Prefix KV cache requires causal_condition and causal_block")
        if pos_cache.num_layers != self.config.num_layers or neg_cache.num_layers != self.config.num_layers:
            raise ValueError("PrefixKVCache layer count mismatch")
        if pos_sp is not None:
            assert neg_sp is not None
            validate_ulysses_head_partition(self.config.num_heads, pos_sp.layout.size)
            pos_sp.layout.validate(pos_layout)
            neg_sp.layout.validate(neg_layout)
            if (
                pos_sp.layout.size != neg_sp.layout.size
                or pos_sp.layout.rank != neg_sp.layout.rank
                or pos_sp.layout.shard_tokens != neg_sp.layout.shard_tokens
                or pos_sp.group_name != neg_sp.group_name
            ):
                raise ValueError("CFG decode pair requires matching Ulysses SP geometry across branches")

        if not (pos_cache.ready and neg_cache.ready):
            raise RuntimeError("CFG decode pair requires ready positive and negative PrefixKVCache")
        pos_cache.bind(pos_layout, pos_encoder_hidden, build_decode_layout=pos_sp is None)
        neg_cache.bind(neg_layout, neg_encoder_hidden, build_decode_layout=neg_sp is None)

        active_pos = pos_sp.layout.local(True) if pos_sp is not None else pos_cache.decode_layout
        active_neg = neg_sp.layout.local(True) if neg_sp is not None else neg_cache.decode_layout
        if active_pos.prefix_tokens != 0 or active_neg.prefix_tokens != 0:
            raise RuntimeError("CFG decode pair requires zero prefix tokens in active decode layouts")

        local_hidden = pos_sp.layout.shard(hidden, axis=1) if (pos_sp is not None and not sharded_io) else hidden
        img = self.img_in(local_hidden)
        joint = torch.cat((img, img), dim=0).contiguous()

        t = timestep.to(device=hidden.device, dtype=hidden.dtype).reshape(1)
        if self.config.causal_condition:
            t = torch.cat((t, torch.zeros_like(t)), dim=0)
        time = self.time_text_embed(t, joint)
        modulation = self.modulation(time)

        if (
            _can_use_triton_elementwise(joint, self.config.eps)
            and _can_use_triton_elementwise(joint, self.norm_out.eps)
            and len(self.transformer_blocks) > 0
        ):
            from xllm.python_v2.platforms.musa.ops.triton.qwen_image_elementwise import (
                fused_adaln,
                fused_gated_residual_adaln,
            )

            raw_mod = _prepare_raw_block_modulation(
                modulation,
                causal_condition=self.config.causal_condition,
                decode=True,
            )
            out_scale = self.norm_out.compute_raw_scale(time, decode=True)
            eps = self.config.eps
            num_layers = len(self.transformer_blocks)
            hidden_buf = torch.empty_like(joint)
            norm_buf = torch.empty_like(joint)
            fused_adaln(joint, raw_mod.scale1, eps, out=norm_buf)
            for index, block in enumerate(self.transformer_blocks):
                attn_out = block.attn.forward_cfg_pair(
                    norm_buf,
                    active_pos,
                    active_neg,
                    pos_cache=pos_cache.layer(index),
                    neg_cache=neg_cache.layer(index),
                    pos_sp=pos_sp,
                    neg_sp=neg_sp,
                )
                fused_gated_residual_adaln(
                    joint,
                    attn_out,
                    raw_mod.gate1_tanh,
                    raw_mod.scale2,
                    eps,
                    hidden_out=hidden_buf,
                    norm_out=norm_buf,
                )
                del attn_out
                joint, hidden_buf = hidden_buf, joint
                mlp_out = block.img_mlp(norm_buf)
                is_last = index + 1 == num_layers
                fused_gated_residual_adaln(
                    joint,
                    mlp_out,
                    raw_mod.gate2_tanh,
                    out_scale if is_last else raw_mod.scale1,
                    self.norm_out.eps if is_last else eps,
                    hidden_out=hidden_buf,
                    norm_out=norm_buf,
                )
                del mlp_out
                joint, hidden_buf = hidden_buf, joint
            normalized = norm_buf
        else:
            block_mod = _prepare_block_modulation(
                modulation,
                active_pos,
                causal_condition=self.config.causal_condition,
                decode=True,
            )
            for index, block in enumerate(self.transformer_blocks):
                norm_in = _apply_adaptive_layer_norm(joint, block_mod.scale1, self.config.eps)
                attn_out = block.attn.forward_cfg_pair(
                    norm_in,
                    active_pos,
                    active_neg,
                    pos_cache=pos_cache.layer(index),
                    neg_cache=neg_cache.layer(index),
                    pos_sp=pos_sp,
                    neg_sp=neg_sp,
                )
                joint = joint + block_mod.gate1_tanh * attn_out
                mlp_in = _apply_adaptive_layer_norm(joint, block_mod.scale2, self.config.eps)
                joint = joint + block_mod.gate2_tanh * block.img_mlp(mlp_in)
                if joint.dtype == torch.float16:
                    joint = joint.clamp(-65504.0, 65504.0)
            normalized = self.norm_out(joint, time, active_pos, decode=True)

        result_pair = self.proj_out(normalized)
        if pos_sp is not None and not sharded_io:
            result_pair = pos_sp.gather_target(result_pair)
        return result_pair[0:1], result_pair[1:2]

    @torch.no_grad()
    def load_weights(self, state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict]) -> None:
        def _require(name: str, expected_shape: tuple[int, ...]) -> torch.Tensor:
            value = lookup_state_tensor(state_dicts, name)
            if value is None:
                raise KeyError(f"Transformer checkpoint is missing tensor {name!r}")
            if tuple(value.shape) != expected_shape:
                raise ValueError(
                    f"Transformer tensor {name!r} has shape {tuple(value.shape)}, expected {expected_shape}"
                )
            return value

        def _copy(param: torch.Tensor, name: str) -> None:
            param.copy_(_require(name, tuple(param.shape)).to(dtype=param.dtype))

        _copy(self.img_in.weight, "img_in.weight")
        _copy(self.txt_in.text_norm.weight, "txt_in.text_norm.weight")
        _copy(self.txt_in.in_layer.weight, "txt_in.in_layer.weight")
        _copy(self.txt_in.out_layer.weight, "txt_in.out_layer.weight")
        _copy(
            self.time_text_embed.timestep_embedder.linear_1.weight,
            "time_text_embed.timestep_embedder.linear_1.weight",
        )
        _copy(
            self.time_text_embed.timestep_embedder.linear_2.weight,
            "time_text_embed.timestep_embedder.linear_2.weight",
        )
        _copy(self.modulation[1].weight, "modulation.1.weight")
        _copy(self.norm_out.linear.weight, "norm_out.linear.weight")
        _copy(self.proj_out.weight, "proj_out.weight")

        dim = self.config.num_heads * self.config.head_dim
        mlp_hidden = dim * self.config.mlp_ratio
        for i, block in enumerate(self.transformer_blocks):
            prefix = f"transformer_blocks.{i}."
            q = _require(prefix + "attn.to_q.weight", (dim, dim))
            k = _require(prefix + "attn.to_k.weight", (dim, dim))
            v = _require(prefix + "attn.to_v.weight", (dim, dim))
            block.attn.to_qkv.weight.copy_(torch.cat((q, k, v), dim=0).to(dtype=block.attn.to_qkv.weight.dtype))
            _copy(block.attn.norm_q.weight, prefix + "attn.norm_q.weight")
            _copy(block.attn.norm_k.weight, prefix + "attn.norm_k.weight")
            _copy(block.attn.to_out[0].weight, prefix + "attn.to_out.0.weight")

            gate = _require(prefix + "img_mlp.gate_layer.weight", (mlp_hidden, dim))
            proj = _require(prefix + "img_mlp.proj.weight", (mlp_hidden, dim))
            block.img_mlp.gate_up.weight.copy_(
                torch.cat((gate, proj), dim=0).to(dtype=block.img_mlp.gate_up.weight.dtype)
            )
            _copy(block.img_mlp.out.weight, prefix + "img_mlp.out.weight")
