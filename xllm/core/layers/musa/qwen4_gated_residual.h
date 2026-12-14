/* Copyright 2025-2026 The xLLM Authors.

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
#include <string>

#include "framework/state_dict/state_dict.h"

namespace xllm {
namespace layer {

// Gated residual (HyperConnection) used around every Qwen4 attention and MoE
// block. The math follows vLLM's GatedResidual:
// vllm/models/qwen4_exp/common/hyperconnection.py and the fused combine in
// vllm/models/qwen4_exp/nvidia/ops/hc.py. Streams are packed [HC, H].
struct Qwen4GatedResidualOut {
  torch::Tensor streams;
  torch::Tensor block_input;
  torch::Tensor injection;
};

class Qwen4GatedResidualImpl : public torch::nn::Module {
 public:
  Qwen4GatedResidualImpl(int64_t hc_count,
                         int64_t hidden_size,
                         int64_t hc_lowrank,
                         double eps,
                         bool use_combine,
                         const torch::TensorOptions& options);

  Qwen4GatedResidualOut mix(const torch::Tensor& streams) const;
  torch::Tensor combine(const torch::Tensor& streams,
                        const torch::Tensor& block_output,
                        const torch::Tensor& injection) const;
  Qwen4GatedResidualOut combine_and_mix(const torch::Tensor& streams,
                                        const torch::Tensor& block_output,
                                        const torch::Tensor& injection) const;
  torch::Tensor combine_and_prenorm_next(
      const torch::Tensor& streams,
      const torch::Tensor& block_output,
      const torch::Tensor& injection,
      Qwen4GatedResidualImpl* next_hc) const;
  void set_prenormed(torch::Tensor normed) const {
    prenormed_ = std::move(normed);
  }
  const torch::Tensor& norm_weight() const { return norm_weight_; }
  double eps() const { return eps_; }

  void load_state_dict(const StateDict& state_dict);
  void verify_loaded_weights(const std::string& prefix) const;

 private:
  torch::Tensor normalize(const torch::Tensor& streams) const;

  int64_t hc_count_ = 0;
  int64_t hidden_size_ = 0;
  int64_t lowrank_ = 0;
  double eps_ = 1e-6;
  bool use_combine_ = true;
  torch::Tensor norm_weight_;
  torch::Tensor down_weight_;
  torch::Tensor up_weight_;
  torch::Tensor inject_weight_;
  torch::Tensor down_inject_weight_;
  bool norm_loaded_ = false;
  bool down_loaded_ = false;
  bool up_loaded_ = false;
  bool inject_loaded_ = false;
  mutable torch::Tensor prenormed_;
};
TORCH_MODULE(Qwen4GatedResidual);

}  // namespace layer
}  // namespace xllm
