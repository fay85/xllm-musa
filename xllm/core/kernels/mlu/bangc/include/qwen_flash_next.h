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
namespace xllm::kernel::mlu::bangc {
// Numeric operators return an undefined tensor for an unsupported model layout.
torch::Tensor try_gr_up_mix(const torch::Tensor& low,
                            const torch::Tensor& up,
                            const torch::Tensor& normed,
                            int64_t streams);
torch::Tensor try_qsa_index_query(const torch::Tensor& query,
                                  const torch::Tensor& scale,
                                  const torch::Tensor& cos,
                                  const torch::Tensor& sin,
                                  double eps);
torch::Tensor try_gdn_output_gate(const torch::Tensor& o,
                                  const torch::Tensor& z,
                                  const torch::Tensor& weight,
                                  double eps);

struct QsaRequestMetadata {
  torch::Tensor visible;
  torch::Tensor score_offsets;
  torch::Tensor commit_bounds;
};
// valid is a device-resident count of the valid prefix within the graph bucket.
QsaRequestMetadata qsa_uniform_metadata(const torch::Tensor& kv,
                                        const torch::Tensor& valid,
                                        int64_t span,
                                        int64_t score_span,
                                        int64_t pool,
                                        bool with_bounds);
// q_offsets indexes token rows. group_offsets indexes attention slots.
QsaRequestMetadata qsa_ragged_metadata(const torch::Tensor& kv,
                                       const torch::Tensor& valid,
                                       const torch::Tensor& q_offsets,
                                       const torch::Tensor& group_offsets,
                                       int64_t capacity,
                                       int64_t pool,
                                       bool with_bounds);
}  // namespace xllm::kernel::mlu::bangc
