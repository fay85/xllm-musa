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

#include "layers/musa/qwen4_decoder_layer.h"

#include <glog/logging.h>

#include <algorithm>

#include "layers/musa/normalized_hidden_states.h"

namespace xllm {
namespace layer {
namespace {

torch::Tensor& step_tokens_storage() {
  static torch::Tensor tokens;
  return tokens;
}

}  // namespace

void bind_qwen4_step_tokens(const torch::Tensor& tokens) {
  step_tokens_storage() = tokens;
}

const torch::Tensor& qwen4_step_tokens() { return step_tokens_storage(); }

Qwen4DecoderLayerImpl::Qwen4DecoderLayerImpl(const ModelContext& context,
                                             int32_t layer_id)
    : layer_id_(layer_id) {
  const auto& args = context.get_model_args();
  const auto& quant_args = context.get_quant_args();
  const auto& parallel_args = context.get_parallel_args();
  const auto& options = context.get_tensor_options();
  full_attention_ = is_full_attention_layer(args, layer_id_);
  CHECK_GT(args.hc_count(), 1);
  CHECK_GT(args.hc_lowrank(), 0);

  std::vector<int32_t> ple_layers = args.ple_layer_ids();
  std::sort(ple_layers.begin(), ple_layers.end());
  ple_layers.erase(std::unique(ple_layers.begin(), ple_layers.end()),
                   ple_layers.end());
  for (size_t index = 0; index < ple_layers.size(); ++index) {
    if (ple_layers[index] == layer_id_ + 1) {
      ple_ = register_module(
          "ple", Qwen4PLE(args, static_cast<int32_t>(index), options));
      break;
    }
  }

  attn_hc_ = register_module(
      "attn_hyper_connection",
      Qwen4GatedResidual(args.hc_count(),
                         args.hidden_size(),
                         args.hc_lowrank(),
                         args.rms_norm_eps(),
                         /*use_combine=*/true,
                         options));
  mlp_hc_ = register_module(
      "mlp_hyper_connection",
      Qwen4GatedResidual(args.hc_count(),
                         args.hidden_size(),
                         args.hc_lowrank(),
                         args.rms_norm_eps(),
                         /*use_combine=*/true,
                         options));
  if (full_attention_) {
    CHECK_GT(args.indexer_n_heads(), 0)
        << "Qwen4 full_attention layers are Qwen Sparse Attention";
    self_attn_ = register_module(
        "self_attn",
        Qwen4QSA(args, quant_args, parallel_args, options, layer_id_));
  } else {
    linear_attn_ = register_module(
        "linear_attn",
        Qwen3_5GatedDeltaNet(args, quant_args, parallel_args, options));
  }
  moe_ = register_module("mlp",
                         Qwen3_5FusedMoE(args,
                                         FusedMoEArgs{.is_gated = true},
                                         quant_args,
                                         parallel_args,
                                         options));
}

void Qwen4DecoderLayerImpl::load_state_dict(const StateDict& state_dict) {
  if (ple_) {
    ple_->load_state_dict(state_dict.get_dict_with_prefix("ple."));
  }
  attn_hc_->load_state_dict(
      state_dict.get_dict_with_prefix("attn_hyper_connection."));
  mlp_hc_->load_state_dict(
      state_dict.get_dict_with_prefix("mlp_hyper_connection."));
  if (full_attention_) {
    self_attn_->load_state_dict(state_dict.get_dict_with_prefix("self_attn."));
  } else {
    linear_attn_->load_state_dict(
        state_dict.get_dict_with_prefix("linear_attn."));
  }
  moe_->load_state_dict(state_dict.get_dict_with_prefix("mlp."));
}

void Qwen4DecoderLayerImpl::verify_loaded_weights(
    const std::string& prefix) const {
  if (ple_) {
    ple_->verify_loaded_weights(prefix + "ple.");
  }
  attn_hc_->verify_loaded_weights(prefix + "attn_hyper_connection.");
  mlp_hc_->verify_loaded_weights(prefix + "mlp_hyper_connection.");
  if (full_attention_) {
    self_attn_->verify_loaded_weights(prefix + "self_attn.");
  } else {
    linear_attn_->verify_loaded_weights(prefix + "linear_attn.");
  }
  moe_->verify_loaded_weights();
}

torch::Tensor Qwen4DecoderLayerImpl::forward(
    torch::Tensor& x,
    std::optional<torch::Tensor>& residual,
    torch::Tensor& positions,
    const AttentionMetadata& attn_metadata,
    KVCache& kv_cache,
    const ModelInputParams& input_params,
    const torch::Tensor& mrope_cos_sin) {
  (void)residual;
  (void)mrope_cos_sin;
  const auto& cu = input_params.attention.host.q_cu_seq_lens;
  if (ple_) {
    x = ple_->forward(x, qwen4_step_tokens(), cu, positions);
  }
  auto attention = attn_hc_->mix(x);
  torch::Tensor attention_out;
  if (full_attention_) {
    attention_out = self_attn_->forward(attention.block_input, positions, cu);
  } else {
    NormalizedHiddenStates normed;
    normed.values = attention.block_input;
    attention_out = linear_attn_->forward(
        normed, attn_metadata, kv_cache, input_params);
  }
  auto mlp = mlp_hc_->combine_and_mix(
      attention.streams, attention_out, attention.injection);
  auto mlp_out = moe_->forward(mlp.block_input, input_params);
  x = mlp_hc_->combine(mlp.streams, mlp_out, mlp.injection);
  return x;
}

}  // namespace layer
}  // namespace xllm
