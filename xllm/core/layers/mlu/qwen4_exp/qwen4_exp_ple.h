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

#include "core/framework/kv_cache/kv_cache.h"
#include "core/framework/model/model_input_params.h"
#include "core/framework/model_context.h"
#include "core/layers/mlu/prefill_cp_context.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ops.h"
namespace xllm::layer {
class Qwen4ExpPLEImpl final : public torch::nn::Module {
 public:
  explicit Qwen4ExpPLEImpl(const ModelContext& context);
  ~Qwen4ExpPLEImpl() override;
  class DecodeState;
  void initialize_request_state(KVCache& cache);
  std::shared_ptr<DecodeState> create_ple_decode_state(
      const ModelInputParams& params,
      int64_t num_tokens = -1);
  void prepare_ple_decode(DecodeState& state, const ModelInputParams& params);
  void prefetch_ple_decode(DecodeState& state, const torch::Tensor& tokens);
  void finish_ple_decode(DecodeState& state);
  torch::Tensor forward(const torch::Tensor& x,
                        const torch::Tensor& tokens,
                        const KVCache& cache,
                        const ModelInputParams& params,
                        DecodeState* state = nullptr);
  // Return the decoder residual together with the PLE update.
  torch::Tensor forward_with_residual(const torch::Tensor& x,
                                      const torch::Tensor& tokens,
                                      const KVCache& cache,
                                      const ModelInputParams& params,
                                      DecodeState* state = nullptr);
  torch::Tensor forward_pcp(const torch::Tensor& x,
                            const torch::Tensor& tokens,
                            const ModelInputParams& params,
                            const prefill_cp::Context& context);
  void load_state_dict(const StateDict& dict);
  void verify_loaded_weights(const std::string& prefix) const;

 private:
  ModelArgs args_;
  torch::TensorOptions options_;
  std::unordered_map<std::string, torch::Tensor> weights_;
  std::vector<torch::Tensor> embedding_shards_;
  std::unordered_map<std::string, qwen4_exp::GroupedNorm> norms_;
  torch::Tensor conv_weight_;
  torch::Tensor bangc_projection_weight_;
  torch::Tensor bangc_head_scales_;
  int64_t weight_version_ = 0;
  // Immutable token/conv histories cover one verification span per slot.
  // length is the committed position at the start of each retained history.
  class PleState {
   public:
    torch::Tensor tokens;
    torch::Tensor conv;
    int64_t length = 0;
  };
  PleState prepare_ple_state(int64_t slot,
                             int64_t read_slot,
                             int64_t length,
                             int64_t total,
                             const torch::TensorOptions& options);
  torch::Tensor forward_impl(const torch::Tensor& x,
                             const torch::Tensor& tokens,
                             const KVCache& cache,
                             const ModelInputParams& params,
                             DecodeState* state,
                             bool add_outer_residual);
  torch::Tensor ple_decode_compute(const torch::Tensor& x,
                                   DecodeState& state,
                                   bool add_outer_residual);
  torch::Tensor project_values(const torch::Tensor& x,
                               const torch::Tensor& embeddings);
  void commit_ple_decode(DecodeState& state);
  // Canonical committed state shares the scheduler's LINEAR slot lifetime.
  // Its layout is replicated across TP and CP ranks. Graph histories are
  // temporary execution buffers, not a second persistent state store.
  // Non-owning; worker cache storage outlives model execution after binding.
  KVCache* request_cache_ = nullptr;
  torch::Tensor request_tokens_;
  torch::Tensor request_conv_;
  torch::Tensor request_length_;
  // Direct callers that do not bind framework request state store checkpoints
  // here.
  std::unordered_map<int64_t, PleState> ple_states_;
};
TORCH_MODULE(Qwen4ExpPLE);
}  // namespace xllm::layer
