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

#include <utility>

namespace xllm::kernel::musa {

// LayerNorm(hidden, eps) * (1 + scale), D=4096, BF16.
torch::Tensor dit_adaln_bf16(const torch::Tensor& hidden,
                             const torch::Tensor& scale,
                             float eps);

// LayerNorm(hidden, eps) * (1 + scale) -> per-row FP8 e4m3fn + f32 scale.
std::pair<torch::Tensor, torch::Tensor> dit_adaln_fp8(
    const torch::Tensor& hidden,
    const torch::Tensor& scale,
    float eps);

// In-place hidden += gate * proj, then LayerNorm(hidden, eps) * (1 + scale) -> BF16.
torch::Tensor dit_gated_add_adaln_bf16(torch::Tensor& hidden_inout,
                                       const torch::Tensor& proj,
                                       const torch::Tensor& gate,
                                       const torch::Tensor& scale,
                                       float eps);

// In-place hidden += gate * proj, then LayerNorm(hidden, eps) * (1 + scale) -> per-row FP8.
std::pair<torch::Tensor, torch::Tensor> dit_gated_add_adaln_fp8(
    torch::Tensor& hidden_inout,
    const torch::Tensor& proj,
    const torch::Tensor& gate,
    const torch::Tensor& scale,
    float eps);

// Direct BHSD [B, 32, S, 128] (arbitrary valid strides) -> [B*S, 4096] FP8 e4m3fn + [B*S, 1] f32 scale.
std::pair<torch::Tensor, torch::Tensor> dit_bhsd_to_fp8_per_row(
    const torch::Tensor& input);

// Fast coalesced BHSD [B, 32, S, 128] -> BSHD [B, S, 4096] BF16.
torch::Tensor dit_bhsd_to_bshd_bf16(const torch::Tensor& input);

}  // namespace xllm::kernel::musa
