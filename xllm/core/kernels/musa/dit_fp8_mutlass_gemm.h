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

#include <optional>

namespace xllm::kernel::musa {

// Pre-allocate per-device FP32 Split-K workspace outside MUSA Graph capture.
void dit_fp8_mutlass_gemm_preinit(int device_index);

// MP31 MUTLASS SQMMA rowwise FP8 GEMM (NT, E4M3 x E4M3 -> BF16) with
// per-row activation_scale [M, 1] and per-row weight_scale [N, 1].
// Returns std::nullopt when shape/layout/env falls back to muDNN bmm.
std::optional<torch::Tensor> try_dit_fp8_mutlass_rowwise_gemm(
    const torch::Tensor& activation,
    const torch::Tensor& activation_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale);

}  // namespace xllm::kernel::musa
