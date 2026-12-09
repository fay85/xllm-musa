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
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "core/layers/mlu/deepseek_v32/deepseek_v32_attention.h"

namespace xllm {
namespace layer {

class JoyaiAttentionImpl final : public DeepseekV32AttentionImpl {
 public:
  JoyaiAttentionImpl() = default;
  explicit JoyaiAttentionImpl(const ModelContext& context);
  JoyaiAttentionImpl(const ModelArgs& args,
                     const QuantArgs& quant_args,
                     const ParallelArgs& parallel_args,
                     const torch::TensorOptions& options,
                     const OptimizationConfig& optimization_config);

  bool can_run_fused_mla(const AttentionMetadata& attn_metadata,
                         const KVCache& kv_cache) const;
  bool supports_residual_threading(const AttentionMetadata& attn_metadata,
                                   int64_t tokens) const;

  std::pair<torch::Tensor, torch::Tensor> forward_fused_mla(
      const torch::Tensor& positions,
      const torch::Tensor& raw_hidden_states,
      const std::optional<torch::Tensor>& residual,
      const torch::Tensor& input_norm_weight,
      const torch::Tensor& post_norm_weight,
      const AttentionMetadata& attn_metadata,
      KVCache& kv_cache);

  torch::Tensor forward_fallback(const torch::Tensor& positions,
                                 const torch::Tensor& hidden_states,
                                 const AttentionMetadata& attn_metadata,
                                 KVCache& kv_cache);

  void load_state_dict(const StateDict& state_dict) override;

 private:
  void init_joyai_config(const ModelArgs& args,
                         const QuantArgs& quant_args,
                         const torch::TensorOptions& options);
  void prepare_bangc_mla_weights();

  bool use_bangc_mla_ = false;
  bool bangc_weights_ready_ = false;
  int32_t block_size_ = 16;
  int32_t sliding_window_ = -1;
  float scaling_ = 1.0f;

  // Pre-packed weights for pure-BF16 JoyAI BangC fused MLA.
  torch::Tensor joyai_qkv_a_w_;
  torch::Tensor joyai_q_b_w_;
  torch::Tensor joyai_o_proj_w_;
  torch::Tensor joyai_w_kc_2d_;
  torch::Tensor joyai_w_vc_2d_;
  torch::Tensor joyai_w_qkv_p_;
  torch::Tensor joyai_w_qb_p_;
  torch::Tensor joyai_w_kc_p_;
  torch::Tensor joyai_w_vc_p_;
  torch::Tensor joyai_w_o_p_;
  torch::Tensor joyai_cos_cache_;
  torch::Tensor joyai_sin_cache_;
  std::string rope_cache_key_;
  std::shared_ptr<std::pair<torch::Tensor, torch::Tensor>> rope_cache_owner_;
};

TORCH_MODULE(JoyaiAttention);

}  // namespace layer
}  // namespace xllm
