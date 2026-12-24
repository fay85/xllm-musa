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

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "framework/model/model_args.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "framework/state_dict/utils.h"
#include "kernels/mlu/bangc/include/fused_moe_ffn.h"
#include "layers/common/fused_moe_base.h"
namespace xllm::layer {

// The enclosing layer owns the parameter namespace. This module manages
// the registered tensors through loading, sharding, packing and execution.
class RoutedExperts final {
 public:
  struct RouteInfo {
    // FP32 routing weights and INT32/INT64 expert IDs, shaped [rows, topk]
    // and on the same device as the hidden states.
    torch::Tensor reduce_weight;
    torch::Tensor expert_id;
  };
  struct SelectedExpertInfo {
    torch::Tensor reduce_weight;
    torch::Tensor combine_idx;
    torch::Tensor token_count_slice;
    std::optional<torch::Tensor> cusum_token_count;
    std::optional<torch::Tensor> input_scale;
  };

  struct FusedProjections {
    torch::Tensor gate_up;
    torch::Tensor down;
    bool gate_up_quantized = false;
    bool down_quantized = false;
  };
  struct Weights {
    torch::Tensor w13;
    torch::Tensor w2;
    std::optional<torch::Tensor> w13_scale;
    std::optional<torch::Tensor> w2_scale;
    std::optional<torch::Tensor> input_smooth;
    std::optional<torch::Tensor> act_smooth;
  };
  RoutedExperts(torch::nn::Module& parent,
                const ModelArgs& model,
                const FusedMoEArgs& args,
                const QuantArgs& quant,
                const ParallelArgs& parallel,
                torch::TensorOptions options,
                std::optional<float> swiglu_limit);
  void load_state_dict(
      const StateDict& dict,
      const std::optional<FusedProjections>& fused = std::nullopt,
      bool pack = true);
  void verify_loaded_weights() const;
  void ensure_weights_verified();
  bool are_weights_loaded() const { return w13_is_loaded_ && w2_is_loaded_; }
  bool has_shared_input_smooth() const { return shared_input_smooth_; }
  bool input_smooth_checked() const { return input_smooth_checked_; }
  torch::Tensor input_smooth() const { return input_smooth_; }
  int64_t weight_bits() const { return use_a8_quant_ ? moe_weight_bits_ : 16; }
  int64_t group_size() const { return quant_args_.group_size(); }
  std::optional<Weights> mega_moe_weights() const;
  std::tuple<torch::Tensor, torch::Tensor> quantize_rows(
      const torch::Tensor& rows,
      const std::optional<torch::Tensor>& output = std::nullopt,
      const std::optional<torch::Tensor>& scale = std::nullopt) const;
  bool can_fuse_quant_expand(const torch::Tensor& rows,
                             const torch::Tensor& expert_id) const;
  torch::Tensor forward(
      const torch::Tensor& hidden_states_2d,
      const RouteInfo& route,
      torch::ScalarType output_dtype,
      const std::optional<torch::Tensor>& input_scale = std::nullopt);
  int64_t local_expert_count() const { return num_experts_per_rank_; }
  torch::Tensor combine(const torch::Tensor& output,
                        const SelectedExpertInfo& selected,
                        const torch::Tensor& shared = {}) const;
  torch::Tensor forward_expanded(torch::Tensor expand_hidden_states,
                                 torch::ScalarType hidden_states_dtype,
                                 int64_t group_gemm_max_dim,
                                 SelectedExpertInfo& selected_expert_info,
                                 int64_t global_rows_bound = 0);

 private:
  void load_fused(const StateDict& state_dict,
                  const FusedProjections& projections);
  void prepare_expert_weights();
  torch::Tensor select_experts_base(
      const torch::Tensor& hidden_states_2d,
      const torch::Tensor& reduce_weight,
      const torch::Tensor& expert_id,
      SelectedExpertInfo& selected_expert_info,
      const std::optional<torch::Tensor>& input_scale = std::nullopt);
  int64_t num_total_experts_;
  int64_t topk_;
  int64_t qwen_decode_ep_size_ = 0;
  int64_t hidden_size_;
  int64_t intermediate_size_;
  bool enable_mega_moe_ = false;
  bool is_gated_;
  std::string hidden_act_;
  bool use_a8_quant_;
  int64_t moe_weight_bits_ = 8;
  int64_t weight_pack_factor_ = 1;

  int64_t num_experts_per_rank_;
  int64_t start_expert_id_;
  std::optional<float> swiglu_limit_;
  QuantArgs quant_args_;
  torch::TensorOptions options_;
  ProcessGroup* tp_pg_;
  DEFINE_WEIGHT(w13);
  DEFINE_FUSED_WEIGHT(w1);
  DEFINE_FUSED_WEIGHT(w3);
  DEFINE_FUSED_WEIGHT(w2);
  DEFINE_WEIGHT(w13_scale);
  DEFINE_FUSED_WEIGHT(w1_scale);
  DEFINE_FUSED_WEIGHT(w3_scale);
  DEFINE_FUSED_WEIGHT(w2_scale);
  DEFINE_FUSED_WEIGHT(input_smooth);
  DEFINE_FUSED_WEIGHT(act_smooth);

  std::optional<kernel::mlu::bangc::PackedMoeFfn> fused_moe_ffn_;
  bool scale_layout_prepared_ = false;
  bool ct_verified_ = false;
  bool shared_input_smooth_ = false;
  bool input_smooth_checked_ = false;
  void load_ct_experts(const StateDict& state_dict);

  void load_experts(const StateDict& state_dict);

  void prepare_scale_layout();
  // create the group gemm output tensor with the workspace
  torch::Tensor create_group_gemm_output(const torch::Tensor& a,
                                         const torch::Tensor& b,
                                         const torch::Tensor& group_list,
                                         torch::ScalarType dtype,
                                         torch::Tensor& workspace);
};

torch::Tensor pad_expert_rows(const torch::Tensor& rows,
                              const std::vector<int32_t>& counts,
                              int64_t padded);
}  // namespace xllm::layer
