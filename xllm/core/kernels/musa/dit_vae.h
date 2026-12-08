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

#include <torch/torch.h>

#include <cstdint>

namespace xllm::kernel::musa {

// Fast coalesced 2x nearest spatial upsample: [B, C, H, W] -> [B, C, 2H, 2W]
// (BF16 or FP32), replacing slow repeat_interleave broadcast copies.
torch::Tensor dit_vae_upsample2x_nearest(const torch::Tensor& input);

// Fused duplicate_upsample(input, C_out, factor_t, 2) + add into dst in-place.
// dst: [B, C_out, 1, 2H, 2W], input: [B, C_in, 1, H, W] (BF16 or FP32).
void dit_vae_duplicate_upsample2x_add_inplace(torch::Tensor& dst,
                                              const torch::Tensor& input,
                                              int64_t factor_t);


torch::Tensor dit_vae_channel_norm_bf16(const torch::Tensor& input,
                                        const torch::Tensor& gamma,
                                        float scale,
                                        bool apply_silu);

}  // namespace xllm::kernel::musa
