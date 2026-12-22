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

#include "core/framework/model/model_input_params.h"

namespace xllm::layer::qwen4_exp {
// Prepared affine parameters live with their owning model weights.
class GroupedNorm final {
 public:
  void load_weight(const torch::Tensor& weight, int64_t group_size, double eps);
  torch::Tensor forward(const torch::Tensor& x) const;
  const torch::Tensor& scale() const { return scale_; }

  // Only the grouped-residual read/mixer domain is eligible for the Triton
  // path. QSA, Indexer, PLE and other callers continue using forward().
  torch::Tensor forward_gr_2d(const torch::Tensor& x, int64_t streams) const;

 private:
  torch::Tensor normalize(const torch::Tensor& x) const;
  torch::Tensor scale_, gamma_;
  int64_t group_size_ = 0;
  double eps_ = 0;
};
std::vector<int32_t> request_lengths(const ModelInputParams& params,
                                     bool query);
torch::Tensor grouped_norm(const torch::Tensor& x,
                           const torch::Tensor& weight,
                           int64_t group_size,
                           double eps);
std::tuple<torch::Tensor, torch::Tensor> read_residual(
    const torch::Tensor& x,
    const GroupedNorm& norm,
    const torch::Tensor& down,
    const torch::Tensor& up,
    const torch::Tensor& inject,
    int64_t streams,
    const torch::Tensor& packed_down_inject = {});
torch::Tensor write_residual(const torch::Tensor& residual,
                             const torch::Tensor& sublayer,
                             const torch::Tensor& inject,
                             int64_t streams);
torch::Tensor apply_rope(const torch::Tensor& x,
                         const torch::Tensor& cos,
                         const torch::Tensor& sin);
}  // namespace xllm::layer::qwen4_exp
