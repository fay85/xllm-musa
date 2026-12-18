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
#include <tuple>

#include "core/layers/common/dsa_metadata.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "layers/common/linear.h"
#include "layers/npu_torch/compressor.h"

namespace xllm {
namespace layer {

class DeepseekV4IndexerImpl : public torch::nn::Module {
 public:
  DeepseekV4IndexerImpl() = default;

  DeepseekV4IndexerImpl(int64_t dim,
                        int64_t index_n_heads,
                        int64_t index_head_dim,
                        int64_t rope_head_dim,
                        int64_t index_topk,
                        int64_t q_lora_rank,
                        int64_t compress_ratio,
                        double norm_eps,
                        const QuantArgs& quant_args,
                        const torch::TensorOptions& options);

  torch::Tensor select_qli(
      const torch::Tensor& x,
      const torch::Tensor& qr,
      const std::optional<torch::Tensor>& qr_pertoken_scale,
      torch::Tensor& index_cache,
      torch::Tensor& index_cache_scale,
      const DSAMetadata& attn_metadata,
      const torch::Tensor& block_table,
      const torch::Tensor& slot_mapping,
      const std::optional<torch::Tensor>& cos,
      const std::optional<torch::Tensor>& sin,
      torch::Tensor qli_metadata,
      std::tuple<torch::Tensor, torch::Tensor>& compressor_states,
      std::tuple<torch::Tensor, torch::Tensor>& compressor_block_tables,
      const torch::Tensor& x_kv,
      const std::optional<torch::Tensor>& x_kv_cu_seq_lens);

  void load_state_dict(const StateDict& state_dict);

 private:
  torch::Tensor build_query(
      const torch::Tensor& qr,
      const std::optional<torch::Tensor>& qr_pertoken_scale);

  int64_t n_heads_ = 0;
  int64_t head_dim_ = 0;
  int64_t rope_head_dim_ = 0;
  int64_t index_topk_ = 0;
  int64_t compress_ratio_ = 1;

  double indexer_softmax_mul_head_dim_sqrt_ = 1.0;
  double hadamard_scale_ = 1.0;

  torch::Tensor hadamard_matrix_;

  ReplicatedLinear wq_b_{nullptr};
  ReplicatedLinear weights_proj_{nullptr};
  Compressor compressor_{nullptr};
};

TORCH_MODULE(DeepseekV4Indexer);

}  // namespace layer
}  // namespace xllm
