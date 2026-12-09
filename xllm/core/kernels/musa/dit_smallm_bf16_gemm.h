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

// Pre-allocates static per-device workspace (<= 24 MiB) and uploads immutable
// Stream-K schedule tables before MUSA Graph capture. Safe to call repeatedly;
// no-op on non-MUSA or non-MUTLASS builds.
void dit_smallm_bf16_gemm_preinit(int device_index = -1);

// Returns true when (a, b) matches a specialized lossless MP31 BF16 GEMM shape
// (a @ b^T, bias == nullopt) enabled by env toggles and safe under the current
// stream capture state.
// Supports contiguous BF16 `a` of shape [M, K] or [B, S, K] and contiguous
// row-major BF16 `b` of shape [N, K] (zero weight repacking).
bool dit_smallm_bf16_gemm_supported(const torch::Tensor& a,
                                    const torch::Tensor& b);

// Computes out = a @ b^T using specialized MP31 MUTLASS SQMMA+TME BF16 GEMM
// kernels with FP32 tensor-core accumulation. Preserves 2D [M, N] or 3D
// [B, S, N] shape of `a`. If `output_buf` is provided and defined, writes
// directly into `output_buf` with zero allocation (MUSA Graph capture safe).
torch::Tensor dit_smallm_bf16_gemm(
    const torch::Tensor& a,
    const torch::Tensor& b,
    std::optional<torch::Tensor> output_buf = std::nullopt);

}  // namespace xllm::kernel::musa

