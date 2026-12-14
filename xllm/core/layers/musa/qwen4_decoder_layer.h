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

#include <cstdint>
#include <optional>
#include <string>

#include "framework/model_context.h"
#include "layers/musa/qwen3_next_gated_delta_net.h"
#include "layers/musa/qwen3_next_hybrid_decoder_layer_base.h"
#include "layers/musa/qwen3_5_fused_moe.h"
#include "layers/musa/qwen4_gated_residual.h"
#include "layers/musa/qwen4_ple.h"
#include "layers/musa/qwen4_qsa.h"

namespace xllm {
namespace layer {

void bind_qwen4_step_tokens(const torch::Tensor& tokens);
const torch::Tensor& qwen4_step_tokens();

// One Qwen4 decoder layer: PLE (when this layer owns it), gated residual,
// then either Gated DeltaNet or QSA, then MoE. The order matches
// vllm/models/qwen4_exp/nvidia/model.py Qwen4ExpDecoderLayer, with the
// delayed combine materialized before the layer returns.
class Qwen4DecoderLayerImpl : public Qwen3HybridDecoderLayerModule {
 public:
  Qwen4DecoderLayerImpl(const ModelContext& context, int32_t layer_id);

  Qwen4PLEImpl* ple() { return ple_ ? ple_.get() : nullptr; }
  Qwen4GatedResidualImpl* attn_hc() { return attn_hc_ ? attn_hc_.get() : nullptr; }
  void set_next_attn_hc(Qwen4GatedResidualImpl* next_hc) {
    next_attn_hc_ = next_hc;
  }

  void load_state_dict(const StateDict& state_dict) override;
  void verify_loaded_weights(const std::string& prefix) const override;
  torch::Tensor forward(torch::Tensor& x,
                        std::optional<torch::Tensor>& residual,
                        torch::Tensor& positions,
                        const AttentionMetadata& attn_metadata,
                        KVCache& kv_cache,
                        const ModelInputParams& input_params,
                        const torch::Tensor& mrope_cos_sin = {}) override;

 private:
  int32_t layer_id_ = 0;
  bool full_attention_ = false;
  Qwen4PLE ple_{nullptr};
  Qwen4GatedResidual attn_hc_{nullptr};
  Qwen4GatedResidual mlp_hc_{nullptr};
  Qwen3_5GatedDeltaNet linear_attn_{nullptr};
  Qwen4QSA self_attn_{nullptr};
  Qwen3_5FusedMoE moe_{nullptr};
  Qwen4GatedResidualImpl* next_attn_hc_ = nullptr;
};
TORCH_MODULE(Qwen4DecoderLayer);

}  // namespace layer
}  // namespace xllm
