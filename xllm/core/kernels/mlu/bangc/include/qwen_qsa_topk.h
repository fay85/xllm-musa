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
// This measured selector supports 512 pools, ratio 4, up to 512 query rows,
// and 513..16383 scores per row. Other domains retain the existing selector.
bool supports_qwen_qsa_topk(const torch::Tensor& scores,
                            const torch::Tensor& visible,
                            int64_t count,
                            int64_t pool_size);
// Preserve BF16 score values exactly while expanding them for the FP32
// selector. Visibility is per query, including graph padding; it is read only.
// Output is sorted int32 pool IDs. Dense rows and invalid selections use -1.
torch::Tensor qwen_qsa_topk(const torch::Tensor& scores,
                            const torch::Tensor& visible);
}  // namespace xllm::kernel::mlu::bangc
