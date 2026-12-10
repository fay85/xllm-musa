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

#include "core/framework/model_context.h"
#include "framework/state_dict/state_dict.h"
#include "framework/state_dict/utils.h"

namespace xllm {
namespace layer {

// Thread-local RAII guard enabling FP32 residual stream + FP32 RMSNorm inside
// scoped decoder stacks (e.g., Qwen3-VL Text Encoder in Qwen-Image-2.1).
class ScopedFp32ResidualGuard {
 public:
  explicit ScopedFp32ResidualGuard(bool enabled = true);
  ~ScopedFp32ResidualGuard();
  ScopedFp32ResidualGuard(const ScopedFp32ResidualGuard&) = delete;
  ScopedFp32ResidualGuard& operator=(const ScopedFp32ResidualGuard&) = delete;
  static bool active();

 private:
  bool prev_;
};

class RMSNormImpl : public torch::nn::Module {
 public:
  RMSNormImpl(int64_t dim, double eps, const torch::TensorOptions& options);
  RMSNormImpl(const ModelContext& context);

  // Standard forward: returns (normalized_output, updated_residual)
  std::tuple<torch::Tensor, std::optional<torch::Tensor>> forward(
      torch::Tensor& input,
      std::optional<torch::Tensor> residual = std::nullopt,
      std::optional<torch::Tensor> inplace_output = std::nullopt);

  // Layer-0 initializer for FP32 residual stream: promotes input to FP32
  // residual and returns (normalized_bf16_output, residual_fp32).
  std::tuple<torch::Tensor, std::optional<torch::Tensor>> forward_fp32_init(
      torch::Tensor& input);

  // Fused forward with FP8 quantization output (for static quantization)
  // Returns: (fp8_quantized_output, updated_residual)
  // This combines RMSNorm + FP8 quantization to reduce memory bandwidth
  std::tuple<torch::Tensor, std::optional<torch::Tensor>> forward_fp8(
      torch::Tensor& input,
      const torch::Tensor& fp8_scale,
      std::optional<torch::Tensor> residual = std::nullopt);

  void set_layernorm_mode();

  void load_state_dict(const StateDict& state_dict);

  void verify_loaded_weights(const std::string& prefix) const;

  torch::Tensor weight() const { return weight_; }
  torch::Tensor bias() const { return bias_; }
  double eps() const { return eps_; }

 private:
  DEFINE_WEIGHT(weight);
  DEFINE_WEIGHT(bias);
  int64_t norm_dim_;
  double eps_;
  std::string mode_;
};
TORCH_MODULE(RMSNorm);

}  // namespace layer
}  // namespace xllm
