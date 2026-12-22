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

#include "core/framework/model_context.h"
#include "core/kernels/mlu/kpool.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ops.h"

namespace xllm::layer::qwen4_exp {
// The first token retains its cos/sin. A completed pool stores its transformed
// key in the last token's unused cos/sin payload. Raw keys stay intact, and
// ordinary page copies carry both raw keys and summaries together.
bool supports_qsa_pooled_cache(const torch::Tensor& cache,
                               const ModelArgs& args);
void update_qsa_pooled_cache(torch::Tensor cache,
                             const torch::Tensor& slots,
                             const GroupedNorm& norm,
                             const ModelArgs& args);
// Fixed-width int32 pool IDs. Dense rows are interpreted by the fused
// attention kernel; history bounds sparse scoring without device readback.
torch::Tensor select_qsa_ids(const torch::Tensor& index_query,
                             const torch::Tensor& index_cache,
                             const torch::Tensor& table,
                             const torch::Tensor& visible,
                             const torch::Tensor& norm_weight,
                             const ModelArgs& args,
                             int64_t history,
                             bool pooled_cache,
                             const torch::Tensor& query_offsets = {},
                             const torch::Tensor& commit_bounds = {});
}  // namespace xllm::layer::qwen4_exp

namespace xllm::layer {
class Qwen4ExpIndexerImpl final : public torch::nn::Module {
 public:
  explicit Qwen4ExpIndexerImpl(const ModelContext& context);
  std::tuple<torch::Tensor, torch::Tensor> forward(const torch::Tensor& x,
                                                   const torch::Tensor& cos,
                                                   const torch::Tensor& sin,
                                                   bool compute_query = true);
  torch::Tensor prepare_query(const torch::Tensor& query,
                              const torch::Tensor& cos,
                              const torch::Tensor& sin) const;
  void load_state_dict(const StateDict& dict);
  void verify_loaded_weights(const std::string& prefix) const;
  const torch::Tensor& query_norm_weight() const { return q_norm_weight_; }
  const torch::Tensor& key_norm_weight() const { return k_norm_weight_; }
  const torch::Tensor& key_norm_bf16_weight() const {
    return k_norm_weight_bf16_;
  }
  const qwen4_exp::GroupedNorm& key_norm() const { return k_norm_; }
  const torch::Tensor& projection_weight() const { return qk_weight_; }
  const qwen4_exp::GroupedNorm& query_norm() const { return q_norm_; }

 private:
  qwen4_exp::GroupedNorm q_norm_, k_norm_;
  ModelArgs args_;
  torch::TensorOptions options_;
  torch::Tensor qk_weight_, q_norm_weight_, k_norm_weight_, k_norm_weight_bf16_;
};
TORCH_MODULE(Qwen4ExpIndexer);
}  // namespace xllm::layer
