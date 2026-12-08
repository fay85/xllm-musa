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
#include <tuple>
#include <utility>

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

// Wave 3A: Fused post-VAE (x*0.5+0.5).clamp(0,1)*255 + CHW->HWC RGBA uint8.
// input: [B, C, H, W] (C=3 or 4, BF16 or FP32) -> [B, H, W, C] uint8.
torch::Tensor dit_vae_to_rgba_u8(const torch::Tensor& input);

// Wave 3A: Fused VAE ChannelNorm (+ optional SiLU) writing directly into a
// width-halo-padded buffer [B, C, H, W+2] (at cols 1..W) while extracting
// boundary columns left_col [B, C, H, 1] and right_col [B, C, H, 1].
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
dit_vae_channel_norm_halo_bf16(const torch::Tensor& input,
                               const torch::Tensor& gamma,
                               float scale,
                               bool apply_silu);

// Wave 3A: Write received left/right halo columns (or zero) in-place into col 0
// and col W_pad-1 of padded [B, C, H, W_pad] BF16.
void dit_vae_write_halos_inplace_bf16(torch::Tensor& padded,
                                      const torch::Tensor& left_halo,
                                      const torch::Tensor& right_halo,
                                      bool has_left,
                                      bool has_right);

// Wave 3A: Extract boundary columns {left_col, right_col} [B, C, H, 1] in 1 kernel.
std::pair<torch::Tensor, torch::Tensor> dit_vae_extract_halos_bf16(
    const torch::Tensor& input);

// Wave 3A: Fused halo pad/concat replacing torch::cat({left, x, right}, -1).
torch::Tensor dit_vae_pad_halos_bf16(const torch::Tensor& input,
                                     const torch::Tensor& left_halo,
                                     const torch::Tensor& right_halo,
                                     bool has_left,
                                     bool has_right,
                                     bool pad_missing_zeros);


// Wave 3B: Merge gathered [P, 1, H, W_loc, 4] uint8 RGBA stripes into
// contiguous [1, H, P*W_loc, 4] uint8 RGBA in 1 coalesced kernel (replaces 6D permute).
torch::Tensor dit_vae_merge_rgba_u8(const torch::Tensor& gathered_stripes);

}  // namespace xllm::kernel::musa
