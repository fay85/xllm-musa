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

"""Qwen-Image-2.1 model components for MUSA python_v2."""

from .config import (
    QwenImage21ProcessorConfig,
    QwenImage21TextEncoderConfig,
    QwenImage21TransformerConfig,
    QwenImage21VaeConfig,
    VaeTilingConfig,
)
from .processor import (
    QwenImage21PromptTokens,
    TokenizerLike,
    build_qwen3_vl_positions,
    prepare_qwen_image_21_prompt_tokens,
    preprocess_condition_images_for_vlm,
    validate_qwen_image_21_tokenizer,
)
from .text_encoder import QwenImage21TextEncoder
from .transformer import (
    MAX_DENSE_ATTENTION_MASK_BYTES,
    ImageShape,
    PrefixKVCache,
    QwenImage21Transformer2DModel,
    SequenceLayout,
    SpSequenceLayout,
    UlyssesContext,
    validate_dense_attention_mask_budget,
    validate_ulysses_head_partition,
)
from .vae import AutoencoderKLQwenImage21

__all__ = [
    "AutoencoderKLQwenImage21",
    "ImageShape",
    "MAX_DENSE_ATTENTION_MASK_BYTES",
    "PrefixKVCache",
    "QwenImage21ProcessorConfig",
    "QwenImage21PromptTokens",
    "QwenImage21TextEncoder",
    "QwenImage21TextEncoderConfig",
    "QwenImage21Transformer2DModel",
    "QwenImage21TransformerConfig",
    "QwenImage21VaeConfig",
    "SequenceLayout",
    "SpSequenceLayout",
    "TokenizerLike",
    "UlyssesContext",
    "VaeTilingConfig",
    "build_qwen3_vl_positions",
    "prepare_qwen_image_21_prompt_tokens",
    "preprocess_condition_images_for_vlm",
    "validate_dense_attention_mask_budget",
    "validate_qwen_image_21_tokenizer",
    "validate_ulysses_head_partition",
]
