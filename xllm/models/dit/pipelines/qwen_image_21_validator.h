/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "core/common/types.h"
#include "core/framework/request/dit_request_state.h"

namespace xllm {

// Master-side admission contract for QwenImage21Pipeline:
// - C++ Master enforces cross-platform admission limits and transport/memory
//   budgets before scheduling: DiTRequestKind::kImage, height/width 32-aligned
//   in [32, 32768],
//   num_inference_steps in [2, 1000], <= 4 condition images, resized condition
//   aspect/size & VAE parallel width, full transmitted input/output byte
//   budgets, 2D unbatched prompt_embed/latent shapes & standard float dtypes
//   (float32/bfloat16/float16), external prompt metadata (prompt_embeds_mask
//   right-padding, image_pad_mask, input_image_sizes, 8192 RoPE), and the
//   python_v2 512 MiB dense mask budget.
// - Python QwenImage21Pipeline (xllm/python_v2/platforms/musa/pipelines/dit/
//   qwen_image_21.py) owns tokenizer / MRoPE capacity, target-dtype cast
//   finiteness, and FP32 schedule monotonicity, while mirroring the shared
//   guards for direct Python callers. Keep shared constants in sync.
constexpr int64_t kQwenImage21MaxDenseAttentionMaskBytes =
    512LL * 1024LL * 1024LL;
constexpr int32_t kQwenImage21MaxInferenceSteps = 1000;
// Conservative pre-tokenization UTF-8 byte cap (~32 bytes/token * 8192 RoPE
// tokens) to reject unbounded text before acquiring Python GIL / tokenizing.
constexpr size_t kQwenImage21MaxPromptBytes = 256ULL * 1024ULL;

bool verify_qwen_image_21_params(const DiTInputParams& input,
                                 const DiTGenerationParams& gen,
                                 const DiTModelValidationOptions& options,
                                 Status& status);

}  // namespace xllm
