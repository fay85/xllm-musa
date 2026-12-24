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

#include <torch/types.h>

namespace xllm::kernel::mlu::bangc {

// Single-kernel fused W8A8 Linear (smooth-quant + INT8 GEMM + dequant) for
// small decode batches (1 <= T <= 16, 0 < D <= 4096, D % 128 == 0,
// N % 64 == 0).
bool supports_w8a8_fused_linear(const torch::Tensor& x,
                                const torch::Tensor& w,
                                const torch::Tensor& w_scale,
                                const torch::Tensor& smooth);

torch::Tensor w8a8_fused_linear_forward(const torch::Tensor& x,
                                        const torch::Tensor& w,
                                        const torch::Tensor& w_scale,
                                        const torch::Tensor& smooth);

}  // namespace xllm::kernel::mlu::bangc
