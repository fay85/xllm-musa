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
#include <functional>

#include "core/framework/kv_cache/kv_cache.h"
#include "core/framework/model/graph_eager_context.h"
#include "core/framework/model/model_input_params.h"
#include "core/framework/model_context.h"
#include "core/layers/common/linear.h"
#include "core/layers/mlu/prefill_cp_context.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_indexer.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ops.h"

namespace xllm::layer::qwen4_exp {

torch::Tensor qsa_attention(
    const torch::Tensor& query,
    const torch::Tensor& index_query,
    const KVCache& cache,
    const torch::Tensor& block_table,
    const torch::Tensor& visible,
    const torch::Tensor& norm_weight,
    const ModelArgs& args,
    int64_t eager_visible = -1,
    bool pooled_cache = false,
    GraphEagerContext* eager_context = nullptr,
    std::function<torch::Tensor()> prepare_index_query = {},
    const torch::Tensor& query_offsets = {},
    const torch::Tensor& commit_bounds = {},
    std::function<void()> maintain_dense_cache = {},
    const torch::Tensor& output_gate = {});
}  // namespace xllm::layer::qwen4_exp

namespace xllm::layer {
class Qwen4ExpQSAImpl final : public torch::nn::Module {
 public:
  explicit Qwen4ExpQSAImpl(const ModelContext& context);
  torch::Tensor forward(const torch::Tensor& x,
                        const torch::Tensor& cos,
                        const torch::Tensor& sin,
                        KVCache& cache,
                        const ModelInputParams& params,
                        const prefill_cp::Context* cp = nullptr);
  void load_state_dict(const StateDict& dict);
  void verify_loaded_weights(const std::string& prefix) const;

 private:
  qwen4_exp::GroupedNorm q_norm_, k_norm_;
  ModelArgs args_;
  torch::TensorOptions options_;
  ProcessGroup* tp_group_;
  QKVParallelLinear qkv_proj_{nullptr};
  RowParallelLinear o_proj_{nullptr};
  torch::Tensor q_norm_weight_, k_norm_weight_;
  Qwen4ExpIndexer indexer_{nullptr};
};
TORCH_MODULE(Qwen4ExpQSA);
}  // namespace xllm::layer
