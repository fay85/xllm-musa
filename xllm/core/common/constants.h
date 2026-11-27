/* Copyright 2025-2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <cstdint>

namespace xllm {

inline constexpr char kInferContentLength[] = "Infer-Content-Length";
inline constexpr char kContentLength[] = "Content-Length";

// Reserved row 0 of the linear / SSM state cache, used as the padding slot for
// padded decode batch rows. This mirrors the KV cache convention, where block
// id 0 is permanently held for padding (see BlockManagerImpl and
// EmbeddingBlockManager). Keeping both caches padded to row 0 makes the padding
// contract uniform across attention and linear-attention layers; real
// sequences are handed ids in [1, num_blocks - 1] only.
inline constexpr int32_t kPaddingLinearStateId = 0;

// The linear-state slot pool reserves the padding row plus one extra guard slot
// so cache sizing and live-slot accounting keep a non-cacheable baseline.
inline constexpr int64_t kPaddingLinearStateBlocks = 2;

inline constexpr char kDeepseekV41ImagePlaceholder[] =
    "<\xEF\xBD\x9C"
    "deepseek_image\xEF\xBD\x9C>";
inline constexpr char kDeepseekV41ImageAlias[] = "<image>";
inline constexpr char kDeepseekV41ImageAliasEscape[] = "\\<image>";
inline constexpr char kDeepseekV41ImageLiteralSentinel[] =
    "\x1F"
    "deepseek_v41_literal_image"
    "\x1F";
inline constexpr char kDeepseekV41ImagePadPlaceholder[] =
    "<|place_holder_mm_span_0436|>";
inline constexpr int32_t kDeepseekV41CompressPadTo = 4;

}  // namespace xllm
