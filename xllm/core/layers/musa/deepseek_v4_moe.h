/* Copyright 2025-2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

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
#include <string>
#include <vector>

#include "framework/model/model_args.h"
#include "framework/model/model_input_params.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "framework/state_dict/utils.h"
#include "layers/common/dense_mlp.h"

namespace xllm {
namespace layer {

class DeepseekV4MegaMoeBuffer;
class DeepseekV4DeepEpBuffer;

class DeepseekV4MoEImpl : public torch::nn::Module {
 public:
  DeepseekV4MoEImpl() = default;
  DeepseekV4MoEImpl(const ModelArgs& model_args,
                    const QuantArgs& quant_args,
                    const ParallelArgs& parallel_args,
                    const torch::TensorOptions& options,
                    int32_t layer_id = -1);

  torch::Tensor forward_with_selected_experts(
      const torch::Tensor& hidden_states,
      const torch::Tensor& topk_weights,
      const torch::Tensor& topk_ids,
      const ModelInputParams& input_params,
      bool skip_tp_allreduce = false,
      const torch::Tensor& output_buffer = {});

  void load_state_dict(const StateDict& state_dict);

 private:
  void load_experts(const StateDict& state_dict);
  torch::Tensor apply_expert(const torch::Tensor& input,
                             int64_t local_expert_id) const;
  torch::Tensor apply_fp8_expert_reference(const torch::Tensor& input,
                                           const torch::Tensor& expert_weight,
                                           int64_t local_expert_id) const;
  torch::Tensor forward_grouped_fp8(
      const torch::Tensor& input,
      const torch::Tensor& local_ids,
      const torch::Tensor& topk_weights,
      bool allow_small_tokens = false,
      int64_t padded_assignment_rows = 0,
      const torch::Tensor& input_scale = {},
      const torch::Tensor& output_buffer = {}) const;
  torch::Tensor forward_masked_fp8_decode(
      const torch::Tensor& input,
      const torch::Tensor& local_ids,
      const torch::Tensor& topk_weights) const;
#if defined(XLLM_MUSA_DEEP_EP)
  torch::Tensor forward_deep_ep(const torch::Tensor& input,
                                const torch::Tensor& topk_ids,
                                const torch::Tensor& topk_weights,
                                torch::Tensor* prefetched_shared_output);
#endif
  torch::Tensor forward_mega_moe(
      const torch::Tensor& input,
      const torch::Tensor& topk_ids,
      const torch::Tensor& topk_weights,
      const std::optional<torch::Tensor>& output = std::nullopt,
      bool initialize_only = false,
      bool allow_async_overlap = true);
  void finish_mega_moe_async(const torch::Device& device);
  bool prepare_mega_moe_weights();
  void ensure_dense_expert_storage();
  void ensure_fp8_expert_storage();
  void ensure_packed_fp4_expert_storage();
  void maybe_preformat_flashinfer_fp4_experts();
  bool try_load_packed_fp4_experts(const StateDict& state_dict,
                                   const std::vector<std::string>& w13_prefixes,
                                   const std::string& w2_prefix,
                                   int64_t rank,
                                   int64_t world_size);
  bool try_load_fp8_experts(const StateDict& state_dict,
                            const std::vector<std::string>& w13_prefixes,
                            const std::string& w2_prefix,
                            int64_t rank,
                            int64_t world_size);
  bool fp4_experts_loaded() const {
    return w13_packed_is_loaded_ && w2_packed_is_loaded_;
  }
  bool fp8_experts_loaded() const {
    return w13_fp8_is_loaded_ && w2_fp8_is_loaded_;
  }

  int64_t num_total_experts_ = 0;
  int64_t topk_ = 1;
  int64_t hidden_size_ = 0;
  int64_t intermediate_size_ = 0;
  int64_t local_intermediate_size_ = 0;
  int64_t num_experts_per_rank_ = 0;
  int64_t start_expert_id_ = 0;
  int64_t n_shared_experts_ = 0;
  int64_t n_layers_ = 0;
  int32_t layer_id_ = -1;
  int64_t decode_workspace_tokens_ = 1;
  double swiglu_limit_ = 0.0;
  std::string hidden_act_ = "silu";
  std::optional<ParallelArgs> parallel_args_;
  torch::TensorOptions options_;
  ProcessGroup* tp_pg_ = nullptr;
  ProcessGroup* ep_pg_ = nullptr;

  DenseMLP shared_experts_{nullptr};
  torch::nn::Linear shared_expert_gate_{nullptr};
  bool shared_expert_gate_is_loaded_ = false;

  bool packed_fp4_experts_detected_ = false;
  // Group size of the persistent packed-FP4 expert scales.  Historical xLLM
  // checkpoints use Group-32; DeepSeek-V4 W4A8 uses Group-128.
  int64_t packed_fp4_scale_group_size_ = 0;
  bool fp8_experts_detected_ = false;
  torch::Tensor w13_packed_;
  torch::Tensor w13_scale_;
  torch::Tensor w13_scale_fp8_;
  torch::Tensor w2_packed_;
  torch::Tensor w2_scale_;
  torch::Tensor w2_scale_fp8_;
  torch::Tensor w13_flashinfer_packed_;
  torch::Tensor w13_flashinfer_scale_fp8_;
  torch::Tensor w2_flashinfer_packed_;
  torch::Tensor w2_flashinfer_scale_fp8_;
  torch::Tensor fp4_activation_workspace_;
  torch::Tensor fp4_output_workspace_;
  bool flashinfer_fp4_preformatted_ = false;
  bool w13_packed_is_loaded_ = false;
  bool w2_packed_is_loaded_ = false;
  torch::Tensor w13_fp8_;
  torch::Tensor w13_fp8_scale_;
  torch::Tensor w2_fp8_;
  torch::Tensor w2_fp8_scale_;
  // Stable low-M GEMV storage is allocated while weights are loaded, before
  // CUDA/MUSA graph capture begins.  Allocating it lazily in forward is
  // illegal on a capturing stream.
  torch::Tensor fp8_gemv_activation_workspace_;
  torch::Tensor fp8_gemv_routed_output_workspace_;
  torch::Tensor fp8_gemv_output_workspace_;
  // Optional single-token output for the MoE TP custom all-reduce. Returning
  // this tensor directly avoids copying every custom-AR result back into the
  // routed-output buffer inside ProcessGroup::allreduce().
  torch::Tensor tp_custom_allreduce_output_workspace_;
  torch::Tensor mega_w13_fp8_;
  torch::Tensor mega_w13_fp8_scale_;
  std::shared_ptr<DeepseekV4MegaMoeBuffer> mega_moe_buffer_;
  // Medium-token prefill uses a dedicated mt320 AOT/buffer.  Keeping it
  // separate from both mt32 decode and mt512 fallback guarantees that the
  // symmetric IPC layout always matches the compiled kernel ABI.
  std::shared_ptr<DeepseekV4MegaMoeBuffer> mega_moe_prefill_buffer_;
  // Decode uses the smaller mt32 AOT ABI and a matching symmetric IPC
  // buffer.  Keeping it separate from the mt512 prefill buffer avoids
  // exposing a larger-than-necessary pool to every rank during decode.
  std::shared_ptr<DeepseekV4MegaMoeBuffer> mega_moe_decode_buffer_;
  // Optional single-token decode path uses the cached mt1 AOT and its exact
  // symmetric-buffer ABI.  It is deliberately separate from mt32 because the
  // remote pointer table encodes offsets derived from max_tokens.
  std::shared_ptr<DeepseekV4MegaMoeBuffer> mega_moe_single_decode_buffer_;
  // Keep the class layout independent of the target-private DeepEP feature
  // macro. This header is consumed by both the MUSA layer target and generic
  // model targets; conditional data members would violate the C++ ODR and
  // corrupt heap allocations made by a translation unit with the other size.
  std::shared_ptr<DeepseekV4DeepEpBuffer> deep_ep_buffer_;
  bool deep_ep_failed_ = false;
  bool mega_moe_failed_ = false;
  bool mega_moe_async_pending_ = false;
  bool w13_fp8_is_loaded_ = false;
  bool w2_fp8_is_loaded_ = false;
  std::vector<torch::Tensor> w1_fp8_list_;
  std::vector<torch::Tensor> w3_fp8_list_;
  std::vector<torch::Tensor> w1_fp8_scale_list_;
  std::vector<torch::Tensor> w3_fp8_scale_list_;
  std::vector<torch::Tensor> w2_fp8_list_;
  std::vector<torch::Tensor> w2_fp8_scale_list_;
  std::vector<torch::Tensor> w1_packed_list_;
  std::vector<torch::Tensor> w3_packed_list_;
  std::vector<torch::Tensor> w1_scale_list_;
  std::vector<torch::Tensor> w3_scale_list_;
  std::vector<torch::Tensor> w1_scale_fp8_list_;
  std::vector<torch::Tensor> w3_scale_fp8_list_;
  std::vector<torch::Tensor> w2_packed_list_;
  std::vector<torch::Tensor> w2_scale_list_;
  std::vector<torch::Tensor> w2_scale_fp8_list_;

  DEFINE_FUSED_WEIGHT(w1);
  DEFINE_FUSED_WEIGHT(w3);
  DEFINE_FUSED_WEIGHT(w13);
  DEFINE_FUSED_WEIGHT(w2);
};

TORCH_MODULE(DeepseekV4MoE);

}  // namespace layer
}  // namespace xllm
