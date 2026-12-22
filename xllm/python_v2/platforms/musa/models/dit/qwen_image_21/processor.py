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

"""Prompt tokenization, condition image preprocessing, and MRoPE position helpers for Qwen-Image-2.1."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch

from xllm.python_v2.model_executor.dit.exceptions import InvalidRequestError

from .config import QwenImage21ProcessorConfig, QwenImage21TextEncoderConfig

_RESERVED_PROMPT_TOKENS: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)
_REQUIRED_TEMPLATE_TOKENS: tuple[str, ...] = (
    "<|image_pad|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
)
_SYSTEM_PREFIX = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
_USER_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
_MAX_TEXT_ENCODER_ROPE_POSITIONS = 16384
# Conservative pre-tokenization UTF-8 byte cap (~32 bytes/token * 8192 RoPE tokens),
# kept in sync with kQwenImage21MaxPromptBytes in qwen_image_21_validator.h.
MAX_PROMPT_BYTES = 256 * 1024


class TokenizerLike(Protocol):
    def encode(self, text: str) -> list[int]: ...

    def token_to_id(self, token: str) -> int | None: ...


@dataclass(frozen=True)
class QwenImage21PromptTokens:
    """Expanded token sequence and image-slot mask for one CFG branch."""

    ids: list[int]
    image_mask: list[int]
    drop_idx: int


def _validate_token_ids_in_vocab(token_ids: Sequence[int], vocab_size: int) -> None:
    for token_id in token_ids:
        if not 0 <= token_id < vocab_size:
            raise ValueError(f"QwenImage21 tokenizer produced token id {token_id} outside vocab_size={vocab_size}")


def _validate_tokenizer_vocab_compatibility(tokenizer: TokenizerLike, vocab_size: int) -> None:
    if vocab_size <= 0:
        raise ValueError(f"QwenImage21 text_encoder vocab_size must be positive, got {vocab_size}")
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        vocab = get_vocab()
        if isinstance(vocab, Mapping) and vocab:
            vocab_ids = [int(token_id) for token_id in vocab.values()]
            min_id, max_id = min(vocab_ids), max(vocab_ids)
            if min_id < 0 or max_id >= vocab_size:
                raise ValueError(
                    f"QwenImage21 tokenizer token id range [{min_id}, {max_id}] exceeds "
                    f"text_encoder vocab_size={vocab_size}"
                )
    get_vocab_size = getattr(tokenizer, "get_vocab_size", None)
    if callable(get_vocab_size):
        tok_vocab_size = int(get_vocab_size())
        if tok_vocab_size > vocab_size:
            raise ValueError(
                f"QwenImage21 tokenizer vocab_size ({tok_vocab_size}) exceeds text_encoder vocab_size={vocab_size}"
            )
    raw_vocab_size = getattr(tokenizer, "vocab_size", None)
    if callable(raw_vocab_size):
        tok_vocab_size = int(raw_vocab_size())
    elif isinstance(raw_vocab_size, int) and not isinstance(raw_vocab_size, bool):
        tok_vocab_size = raw_vocab_size
    else:
        tok_vocab_size = 0
    if tok_vocab_size > vocab_size:
        raise ValueError(
            f"QwenImage21 tokenizer vocab_size ({tok_vocab_size}) exceeds text_encoder vocab_size={vocab_size}"
        )
    if hasattr(tokenizer, "__len__"):
        tok_len = len(tokenizer)  # type: ignore[arg-type]
        if tok_len > vocab_size:
            raise ValueError(f"QwenImage21 tokenizer length ({tok_len}) exceeds text_encoder vocab_size={vocab_size}")


def validate_qwen_image_21_tokenizer(
    tokenizer: TokenizerLike,
    text_encoder_config: QwenImage21TextEncoderConfig | None = None,
) -> None:
    """Validate required chat/vision special tokens and fixed template encoding at startup."""
    if not (callable(getattr(tokenizer, "token_to_id", None)) and callable(getattr(tokenizer, "encode", None))):
        raise ValueError("QwenImage21 tokenizer must provide callable token_to_id() and encode()")

    token_ids: dict[str, int] = {}
    for token in _REQUIRED_TEMPLATE_TOKENS:
        token_id = tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"QwenImage21 tokenizer has no {token} token")
        token_ids[token] = int(token_id)

    if text_encoder_config is not None:
        for tok, field in (
            ("<|image_pad|>", "image_token_id"),
            ("<|vision_start|>", "vision_start_token_id"),
            ("<|vision_end|>", "vision_end_token_id"),
        ):
            expected_id = getattr(text_encoder_config, field)
            if token_ids[tok] != expected_id:
                raise ValueError(
                    f"QwenImage21 tokenizer {tok} id ({token_ids[tok]}) does not match "
                    f"text_encoder {field} ({expected_id})"
                )

    prefix_ids = [int(v) for v in tokenizer.encode(_SYSTEM_PREFIX)]
    if not prefix_ids or prefix_ids[0] != token_ids["<|im_start|>"] or token_ids["<|im_end|>"] not in prefix_ids:
        raise ValueError("QwenImage21 tokenizer returned an invalid system prefix")

    t2i_text = _SYSTEM_PREFIX + "<|im_start|>user\n " + _USER_SUFFIX
    t2i_ids = [int(v) for v in tokenizer.encode(t2i_text)]
    if (
        len(t2i_ids) <= len(prefix_ids)
        or t2i_ids[: len(prefix_ids)] != prefix_ids
        or t2i_ids[len(prefix_ids)] != token_ids["<|im_start|>"]
        or token_ids["<|im_end|>"] not in t2i_ids[len(prefix_ids) :]
    ):
        raise ValueError("QwenImage21 tokenizer returned an invalid system prefix")
    if t2i_ids.count(token_ids["<|image_pad|>"]) != 0:
        raise ValueError("QwenImage21 tokenizer emitted unexpected <|image_pad|> tokens for text-only template")

    i2i_text = _SYSTEM_PREFIX + "<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|> " + _USER_SUFFIX
    i2i_ids = [int(v) for v in tokenizer.encode(i2i_text)]
    if len(i2i_ids) <= len(prefix_ids) or i2i_ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError("QwenImage21 tokenizer returned an invalid system prefix")
    vision_span = [
        token_ids["<|vision_start|>"],
        token_ids["<|image_pad|>"],
        token_ids["<|vision_end|>"],
    ]
    user_i2i_ids = i2i_ids[len(prefix_ids) :]
    has_vision_span = any(user_i2i_ids[idx : idx + 3] == vision_span for idx in range(len(user_i2i_ids) - 2))
    if i2i_ids.count(token_ids["<|image_pad|>"]) != 1 or not has_vision_span:
        raise ValueError("QwenImage21 tokenizer failed to encode fixed multimodal template tokens")
    if len(user_i2i_ids) + 1 >= 8192:
        raise ValueError("QwenImage21 tokenizer fixed template exceeds RoPE position range")

    if text_encoder_config is not None:
        max_te_positions = min(text_encoder_config.max_position_embeddings, _MAX_TEXT_ENCODER_ROPE_POSITIONS)
        template_len = max(len(t2i_ids), len(i2i_ids))
        if template_len > max_te_positions:
            raise ValueError(
                f"QwenImage21 tokenizer fixed template length ({template_len}) exceeds "
                f"text encoder RoPE capacity ({max_te_positions})"
            )
        vocab_size = text_encoder_config.vocab_size
        _validate_tokenizer_vocab_compatibility(tokenizer, vocab_size)
        _validate_token_ids_in_vocab((*token_ids.values(), *t2i_ids, *i2i_ids), vocab_size)


def prepare_qwen_image_21_prompt_tokens(
    tokenizer: TokenizerLike,
    prompt: str,
    sizes: Sequence[tuple[int, int]],
    *,
    vocab_size: int | None = None,
    max_text_encoder_positions: int | None = None,
) -> QwenImage21PromptTokens:
    """Format chat template and expand <|image_pad|> placeholders."""
    byte_limit = MAX_PROMPT_BYTES
    if max_text_encoder_positions is not None:
        byte_limit = min(byte_limit, max(1, int(max_text_encoder_positions)) * 32)
    if len(prompt) > byte_limit or len(prompt.encode("utf-8")) > byte_limit:
        raise InvalidRequestError(f"QwenImage21 prompt exceeds maximum byte length ({byte_limit})")
    for reserved in _RESERVED_PROMPT_TOKENS:
        if reserved in prompt:
            raise InvalidRequestError("QwenImage21 prompt contains a reserved multimodal/chat token")

    raw_image_id = tokenizer.token_to_id("<|image_pad|>")
    if raw_image_id is None:
        raise ValueError("QwenImage21 tokenizer has no <|image_pad|> token")
    image_id = int(raw_image_id)
    if vocab_size is not None:
        _validate_token_ids_in_vocab((image_id,), vocab_size)

    slots: list[int] = []
    image_positions = 0
    vlm_image_positions = 0
    image_slots = 0
    vision_parts: list[str] = []
    for index, (width, height) in enumerate(sizes):
        count = (width // 32) * (height // 32)
        slots.append(count)
        image_slots += count
        image_positions += max(width, height) // 16
        vlm_image_positions += max(1, width // 32, height // 32)
        vision_parts.append(f"<image{index + 1}><|vision_start|><|image_pad|><|vision_end|>")
    vision_prefix = " ".join(vision_parts)

    text = _SYSTEM_PREFIX + "<|im_start|>user\n" + vision_prefix + (prompt if prompt else " ") + _USER_SUFFIX
    prefix_ids = [int(v) for v in tokenizer.encode(_SYSTEM_PREFIX)]
    ids = [int(v) for v in tokenizer.encode(text)]
    if not prefix_ids or len(ids) <= len(prefix_ids) or ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError("QwenImage21 tokenizer returned an invalid system prefix")
    if ids.count(image_id) != len(sizes):
        raise ValueError("QwenImage21 image placeholders do not match condition images")
    if vocab_size is not None:
        _validate_token_ids_in_vocab(ids, vocab_size)

    expanded_len = (len(ids) - len(prefix_ids)) + image_slots - len(sizes)
    if expanded_len - image_slots + image_positions >= 8192:
        raise InvalidRequestError("QwenImage21 prompt exceeds the reference RoPE position range")
    vlm_total_positions = (len(ids) - len(sizes)) + vlm_image_positions
    if max_text_encoder_positions is not None and vlm_total_positions > max_text_encoder_positions:
        raise InvalidRequestError(
            f"QwenImage21 prompt MRoPE position count ({vlm_total_positions}) exceeds "
            f"text encoder RoPE capacity ({max_text_encoder_positions})"
        )

    expanded_ids: list[int] = []
    image_mask: list[int] = []
    image_index = 0
    for token_id in ids:
        if token_id == image_id:
            count = slots[image_index]
            image_index += 1
            expanded_ids.extend([token_id] * count)
            image_mask.extend([1] * count)
        else:
            expanded_ids.append(token_id)
            image_mask.append(0)
    return QwenImage21PromptTokens(ids=expanded_ids, image_mask=image_mask, drop_idx=len(prefix_ids))


def preprocess_condition_images_for_vlm(
    conditions_u8: Sequence[torch.Tensor],
    processor_config: QwenImage21ProcessorConfig,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Alpha-composite over white, normalize, and patchify resized [1, C, H, W] uint8 images."""
    if not conditions_u8:
        return None
    patch_size = processor_config.patch_size
    temporal_patch_size = processor_config.temporal_patch_size
    merge_size = processor_config.merge_size
    factor = patch_size * merge_size
    scaled_mean, scaled_std = processor_config.prepare_norm_stats()

    pixel_chunks: list[torch.Tensor] = []
    grid_rows: list[list[int]] = []
    for condition in conditions_u8:
        image = condition.to(torch.device("cpu")).squeeze(0)
        if image.ndim != 3 or image.shape[0] not in (3, 4):
            raise ValueError(f"Expected resized condition image [1, 3|4, H, W], got {tuple(condition.shape)}")
        height, width = int(image.shape[1]), int(image.shape[2])
        if height % factor != 0 or width % factor != 0:
            raise ValueError(f"Condition image {(height, width)} is not aligned to {factor}")
        rgb = image[:3].to(torch.float32)
        if image.shape[0] == 4:
            alpha = image[3:4].to(torch.float32)
            rgb = torch.floor((rgb * alpha + 255.0 * (255.0 - alpha) + 127.0) / 255.0)
        normalized = (rgb - scaled_mean) / scaled_std
        patches = normalized.unsqueeze(0).unsqueeze(1)
        if temporal_patch_size > 1:
            patches = patches.repeat(1, temporal_patch_size, 1, 1, 1)
        grid_t = patches.shape[1] // temporal_patch_size
        grid_h = height // patch_size
        grid_w = width // patch_size
        patches = patches.reshape(
            1,
            grid_t,
            temporal_patch_size,
            3,
            grid_h // merge_size,
            merge_size,
            patch_size,
            grid_w // merge_size,
            merge_size,
            patch_size,
        )
        patches = patches.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9).contiguous()
        pixel_chunks.append(
            patches.reshape(grid_t * grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size)
        )
        grid_rows.append([grid_t, grid_h, grid_w])

    return torch.cat(pixel_chunks, dim=0), torch.tensor(grid_rows, dtype=torch.int64)


def build_qwen3_vl_positions(
    input_ids: Sequence[int],
    image_grid_thw: torch.Tensor | None,
    *,
    image_token_id: int,
    spatial_merge_size: int,
) -> torch.Tensor:
    """Build [3, S] 3D MRoPE positions matching C++ Qwen3VLMPositionGenerator."""
    length = len(input_ids)
    if image_grid_thw is None or image_grid_thw.numel() == 0:
        return torch.arange(length, dtype=torch.int64).unsqueeze(0).expand(3, length).contiguous()

    grid_list = image_grid_thw.tolist()
    llm_pos_ids_list: list[torch.Tensor] = []
    st = 0
    for grid_t, grid_h, grid_w in grid_list:
        try:
            ed = input_ids.index(image_token_id, st)
        except ValueError as exc:
            raise ValueError("input_ids is missing expected image_token_id span") from exc
        llm_grid_t = int(grid_t)
        llm_grid_h = int(grid_h) // spatial_merge_size
        llm_grid_w = int(grid_w) // spatial_merge_size
        text_len = ed - st
        st_idx = int(llm_pos_ids_list[-1].max().item()) + 1 if llm_pos_ids_list else 0
        if text_len > 0:
            text_pos = torch.arange(text_len, dtype=torch.int64).view(1, -1).expand(3, -1) + st_idx
            llm_pos_ids_list.append(text_pos)
        t_index = torch.arange(llm_grid_t, dtype=torch.int64).view(-1, 1).expand(-1, llm_grid_h * llm_grid_w).flatten()
        h_index = (
            torch.arange(llm_grid_h, dtype=torch.int64).view(1, -1, 1).expand(llm_grid_t, -1, llm_grid_w).flatten()
        )
        w_index = (
            torch.arange(llm_grid_w, dtype=torch.int64).view(1, 1, -1).expand(llm_grid_t, llm_grid_h, -1).flatten()
        )
        visual_pos = torch.stack((t_index, h_index, w_index), dim=0) + text_len + st_idx
        llm_pos_ids_list.append(visual_pos)
        st = ed + llm_grid_t * llm_grid_h * llm_grid_w

    if st < length:
        st_idx = int(llm_pos_ids_list[-1].max().item()) + 1 if llm_pos_ids_list else 0
        text_len = length - st
        text_pos = torch.arange(text_len, dtype=torch.int64).view(1, -1).expand(3, -1) + st_idx
        llm_pos_ids_list.append(text_pos)
    return torch.cat(llm_pos_ids_list, dim=1).reshape(3, length).contiguous()


__all__ = [
    "QwenImage21PromptTokens",
    "TokenizerLike",
    "build_qwen3_vl_positions",
    "prepare_qwen_image_21_prompt_tokens",
    "preprocess_condition_images_for_vlm",
    "validate_qwen_image_21_tokenizer",
]
