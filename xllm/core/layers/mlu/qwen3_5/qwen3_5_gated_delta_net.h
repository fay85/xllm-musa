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
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include "framework/kv_cache/kv_cache.h"
#include "framework/model/model_args.h"
#include "framework/model/model_input_params.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/parallel_state/process_group.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "kernels/mlu/bangc/include/bangc_gdn.h"
#include "layers/common/attention_metadata.h"
#include "layers/common/linear.h"
#include "layers/common/rms_norm_gated.h"

namespace xllm {
namespace layer {

namespace prefill_cp {
struct Context;
}

torch::Tensor build_linear_state_base_indices(
    const torch::Tensor& logical_state_indices,
    int64_t checkpoint_stride);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> split_mixed_qkv(
    const torch::Tensor& mixed_qkv,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim);

torch::Tensor build_rebased_ssm_state_indices(
    const torch::Tensor& logical_state_indices,
    int64_t checkpoint_stride,
    int64_t q_max_seq_len);

class Qwen3_5GatedDeltaNetImpl final : public torch::nn::Module {
 public:
  Qwen3_5GatedDeltaNetImpl() = default;
  Qwen3_5GatedDeltaNetImpl(const ModelArgs& args,
                           const QuantArgs& quant_args,
                           const ParallelArgs& parallel_args,
                           const torch::TensorOptions& options);

  static void prepare_verify_metadata(AttentionMetadata& metadata,
                                      const torch::Tensor& initial_ones);

  void load_state_dict(const StateDict& state_dict);
  void verify_loaded_weights(const std::string& prefix) const;

  // Stages 1 -> 6 fused MLU BangC GDN forward (input already normalized).
  torch::Tensor forward(const torch::Tensor& hidden_states,
                        const AttentionMetadata& attn_metadata,
                        KVCache& kv_cache,
                        const ModelInputParams& input_params,
                        kernel::mlu::bangc::GdnDecodePlan* plan = nullptr);

  // Stages 0 -> 6 fused MLU BangC GDN forward (fuses pre-attention
  // GemmaRMSNorm + residual addition with projections, conv1d, GDN, gated
  // RMSNorm, and o_proj).
  std::tuple<torch::Tensor, std::optional<torch::Tensor>>
  forward_with_input_norm(const torch::Tensor& hidden_states,
                          const std::optional<torch::Tensor>& residual,
                          const torch::Tensor& input_norm_weight,
                          double input_norm_eps,
                          const AttentionMetadata& attn_metadata,
                          KVCache& kv_cache,
                          const ModelInputParams& input_params);

  torch::Tensor forward_pcp(const torch::Tensor& hidden_states,
                            const AttentionMetadata& metadata,
                            KVCache& cache,
                            const ModelInputParams& params,
                            const prefill_cp::Context& context);

 private:
  bool is_quantized() const;
  void ensure_packed_weights() const;

  std::tuple<torch::Tensor, std::optional<torch::Tensor>> run_fused_gdn(
      const torch::Tensor& hidden_states,
      const std::optional<torch::Tensor>& residual,
      const std::optional<torch::Tensor>& input_norm_weight,
      double input_norm_eps,
      const AttentionMetadata& attn_metadata,
      KVCache& kv_cache,
      const ModelInputParams& input_params,
      kernel::mlu::bangc::GdnDecodePlan* plan = nullptr);

  GdnLogicalSlots normalized_slots(
      const ModelInputParams& input_params,
      const AttentionMetadata& attn_metadata,
      const torch::Device& device,
      int64_t max_logical_slots,
      kernel::mlu::bangc::GdnDecodePlan* plan = nullptr) const;
  torch::Tensor get_linear_state_indices(const ModelInputParams& input_params,
                                         const torch::Device& device) const;
  int64_t get_checkpoint_stride(const KVCache& kv_cache) const;

  int64_t num_k_heads_ = 0;
  int64_t num_v_heads_ = 0;
  int64_t head_k_dim_ = 0;
  int64_t head_v_dim_ = 0;
  int64_t hidden_size_ = 0;
  int64_t k_size_ = 0;
  int64_t v_size_ = 0;
  int64_t tp_size_ = 1;
  int64_t rank_ = 0;
  int32_t conv_kernel_size_ = 0;
  double rms_norm_eps_ = 1e-6;
  ProcessGroup* tp_group_ = nullptr;
  xllm::kernel::mlu::bangc::GdnGateType output_gate_type_ =
      xllm::kernel::mlu::bangc::GdnGateType::SILU;

  ColumnParallelLinear conv1d_{nullptr};
  ColumnParallelLinear in_proj_qkv_{nullptr};
  ColumnParallelLinear in_proj_z_{nullptr};
  ColumnParallelLinear in_proj_b_{nullptr};
  ColumnParallelLinear in_proj_a_{nullptr};
  RowParallelLinear o_proj_{nullptr};
  RmsNormGated norm_{nullptr};

  mutable xllm::kernel::mlu::bangc::GdnCommWeights packed_weights_;
  mutable torch::Tensor fused_qkvz_w_;
  mutable torch::Tensor fused_qkvz_scale_;
  mutable torch::Tensor fused_qkvz_smooth_;
  mutable torch::Tensor fused_ba_w_;
  mutable torch::Tensor decode_accepted_;
  mutable torch::Tensor decode_initial_;

  DEFINE_WEIGHT(dt_bias);
  DEFINE_WEIGHT(A_log);
};

TORCH_MODULE(Qwen3_5GatedDeltaNet);

}  // namespace layer
}  // namespace xllm
