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

#include <unordered_map>
#include <unordered_set>

#include "core/framework/model_context.h"
#include "core/kernels/mlu/bangc/include/qwen4_hc_bw.h"
#include "core/layers/mlu/qwen3_5/qwen3_5_fused_moe.h"
#include "core/layers/mlu/qwen3_5/qwen3_5_gated_delta_net.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ple.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_qsa.h"
namespace xllm::layer {
class Qwen4ExpDecoderLayerImpl final : public torch::nn::Module {
 public:
  Qwen4ExpDecoderLayerImpl(const ModelContext& context, int32_t layer_id);
  std::shared_ptr<Qwen4ExpPLEImpl::DecodeState> create_ple_decode_state(
      const ModelInputParams& params,
      int64_t num_tokens = -1);
  void prepare_ple_decode(Qwen4ExpPLEImpl::DecodeState& state,
                          const ModelInputParams& params);
  void prefetch_ple_decode(Qwen4ExpPLEImpl::DecodeState& state,
                           const torch::Tensor& tokens);
  void finish_ple_decode(Qwen4ExpPLEImpl::DecodeState& state);
  void initialize_request_state(KVCache& cache);
  void load_state_dict(const StateDict& dict);
  void verify_loaded_weights(const std::string& prefix) const;
  struct HcDeferredOutput {
    torch::Tensor residual;
    torch::Tensor sublayer;
    torch::Tensor inject;
  };
  bool has_ple() const { return static_cast<bool>(ple_); }
  bool has_hc_bw() const {
    return kernel::mlu::bangc::is_valid(attn_hc_bw_) &&
           kernel::mlu::bangc::is_valid(mlp_hc_bw_);
  }
  const kernel::mlu::bangc::HcBwPackedWeights& attn_hc_bw() const {
    return attn_hc_bw_;
  }
  torch::Tensor forward(torch::Tensor x,
                        const torch::Tensor& tokens,
                        const torch::Tensor& cos,
                        const torch::Tensor& sin,
                        const AttentionMetadata& metadata,
                        KVCache& cache,
                        const ModelInputParams& params,
                        Qwen4ExpPLEImpl::DecodeState* ple_state = nullptr,
                        const prefill_cp::Context* cp = nullptr,
                        qwen4_exp::QsaM34StepState* qsa_m34_state = nullptr,
                        kernel::mlu::bangc::GdnDecodePlan* gdn_plan = nullptr);
  HcDeferredOutput forward_hc_bw(
      torch::Tensor x,
      torch::Tensor precomputed_attn_input,
      torch::Tensor precomputed_attn_inject,
      const torch::Tensor& tokens,
      const torch::Tensor& cos,
      const torch::Tensor& sin,
      const AttentionMetadata& metadata,
      KVCache& cache,
      const ModelInputParams& params,
      Qwen4ExpPLEImpl::DecodeState* ple_state = nullptr,
      qwen4_exp::QsaM34StepState* qsa_m34_state = nullptr,
      kernel::mlu::bangc::GdnDecodePlan* gdn_plan = nullptr);

 private:
  std::tuple<torch::Tensor, torch::Tensor> read(
      const torch::Tensor& x,
      const std::string& prefix,
      const torch::Tensor& packed) const;
  void prepare_down_inject(const StateDict& dict,
                           const std::string& prefix,
                           torch::Tensor& packed);
  void prepare_hc_bw(const StateDict& dict,
                     const std::string& prefix,
                     kernel::mlu::bangc::HcBwPackedWeights& packed);
  torch::Tensor attn_down_inject_, mlp_down_inject_;
  kernel::mlu::bangc::HcBwPackedWeights attn_hc_bw_, mlp_hc_bw_;
  ModelArgs args_;
  ParallelArgs parallel_args_;
  torch::TensorOptions options_;
  std::unordered_map<std::string, torch::Tensor> weights_;
  std::unordered_set<std::string> loaded_weights_;
  std::unordered_map<std::string, qwen4_exp::GroupedNorm> norms_;
  Qwen4ExpPLE ple_{nullptr};
  Qwen4ExpQSA qsa_{nullptr};
  Qwen3_5GatedDeltaNet gdn_{nullptr};
  Qwen3_5FusedMoE moe_{nullptr};
};
TORCH_MODULE(Qwen4ExpDecoderLayer);
}  // namespace xllm::layer
