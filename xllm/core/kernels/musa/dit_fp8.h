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

// Values have shape [M,K] and scales [M,1]. The optional SwiGLU input
// consists of [gate, up] concatenated across the last dimension.
std::pair<torch::Tensor, torch::Tensor> dit_quantize_fp8_per_row(
    const torch::Tensor& input,
    bool swiglu);

torch::Tensor dit_fp8_rowwise_gemm(const torch::Tensor& activation,
                                   const torch::Tensor& activation_scale,
                                   const torch::Tensor& weight,
                                   const torch::Tensor& weight_scale);

}  // namespace xllm::kernel::musa
