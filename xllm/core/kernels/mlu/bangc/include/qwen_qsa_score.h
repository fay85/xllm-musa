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

namespace xllm::kernel::mlu::bangc {

// BF16 query[N,H,D], paged cache[P,1,T,W>=2D] with precomputed summaries.
// pool_ratio divides T. A summary occupies [D,2D) at its closing token slot.
// Visible[N] or [N,1] counts visible tokens; queries share table rows equally.
// The device computes fully visible pools as visible / pool_ratio.
// Positive input strides are preserved. Negative page IDs clamp to zero;
// positive pages must refer to allocated cache. Output is [N,groups], FP32 by
// default or BF16 when requested. Accumulation and head reduction remain FP32.
torch::Tensor score_qwen_qsa(const torch::Tensor& query,
                             const torch::Tensor& cache,
                             const torch::Tensor& table,
                             const torch::Tensor& visible,
                             int64_t groups,
                             int64_t pool_ratio,
                             torch::ScalarType output_dtype = torch::kFloat32);

}  // namespace xllm::kernel::mlu::bangc
