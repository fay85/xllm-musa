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

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/framework/model/model_output.h"
#include "core/layers/common/attention_metadata_builder.h"
#include "core/layers/common/rms_norm.h"
#include "core/layers/common/word_embedding.h"
#include "core/layers/mlu/joyai/joyai_decoder_layer.h"
#include "models/llm/llm_model_base.h"

namespace xllm {

class JoyAILLMFlashModelImpl final : public torch::nn::Module {
 public:
  explicit JoyAILLMFlashModelImpl(const ModelContext& context)
      : model_args_(context.get_model_args()),
        dp_size_(context.get_parallel_args().dp_size()),
        device_(context.get_tensor_options().device()) {
    const auto& options = context.get_tensor_options();
    blocks_ = register_module("layers", torch::nn::ModuleList());
    layers_.reserve(model_args_.n_layers());

    embed_tokens_ =
        register_module("embed_tokens",
                        layer::WordEmbedding(model_args_.vocab_size(),
                                             model_args_.hidden_size(),
                                             context.get_parallel_args(),
                                             options));
    norm_ = register_module(
        "norm",
        layer::RMSNorm(
            model_args_.hidden_size(), model_args_.rms_norm_eps(), options));

    for (int32_t i = 0; i < model_args_.n_layers(); ++i) {
      auto block = layer::JoyaiDecoderLayer(context, i);
      layers_.emplace_back(block);
      blocks_->push_back(block);
    }
  }

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelInputParams& input_params) {
    torch::Tensor input_tokens = tokens;
    torch::Tensor input_positions = positions;
    ModelInputParams modified_input_params = input_params;
    if (dp_size_ > 1) {
      if (input_tokens.sizes() == 0) {
        input_tokens = torch::tensor({1}).to(torch::kInt32).to(device_);
        input_positions = torch::tensor({1}).to(torch::kInt32).to(device_);
      }
      auto& dp_token_nums = modified_input_params.parallel.dp_global_token_nums;
      std::replace(dp_token_nums.begin(), dp_token_nums.end(), 0, 1);
    }
    if (!modified_input_params.attn_metadata) {
      modified_input_params.attn_metadata =
          std::make_shared<layer::AttentionMetadata>(
              layer::AttentionMetadataBuilder::build(modified_input_params,
                                                     model_args_.enable_mla(),
                                                     /*compute_dtype=*/"half",
                                                     /*attn_mask=*/std::nullopt,
                                                     /*device=*/device_));
    }
    auto& attn_metadata = *(modified_input_params.attn_metadata);
    torch::Tensor hidden_states = embed_tokens_(input_tokens);
    std::optional<torch::Tensor> residual;
    for (size_t i = 0; i < layers_.size(); ++i) {
      if (!modified_input_params.synchronize_layer(static_cast<uint32_t>(i))) {
        return ModelOutput();
      }
      hidden_states = layers_[i](hidden_states,
                                 residual,
                                 input_positions,
                                 attn_metadata,
                                 kv_caches[i],
                                 modified_input_params);
      if (!modified_input_params.record_layer(static_cast<uint32_t>(i),
                                              hidden_states.device())) {
        return ModelOutput();
      }
    }
    auto [h, res] = norm_(hidden_states, residual);
    return ModelOutput(h, res);
  }

  void load_state_dict(const StateDict& state_dict) {
    embed_tokens_->load_state_dict(
        state_dict.get_dict_with_prefix("embed_tokens."));
    for (size_t i = 0; i < layers_.size(); ++i) {
      layers_[i]->load_state_dict(
          state_dict.get_dict_with_prefix("layers." + std::to_string(i) + "."));
    }
    norm_->load_state_dict(state_dict.get_dict_with_prefix("norm."));
  }

  void verify_loaded_weights() const {
    for (const auto& layer : layers_) {
      layer->verify_loaded_weights();
    }
  }

  layer::WordEmbedding get_word_embedding() { return embed_tokens_; }

  void set_word_embedding(layer::WordEmbedding& word_embedding) {
    embed_tokens_ = word_embedding;
  }

 private:
  ModelArgs model_args_;
  int32_t dp_size_ = 1;
  torch::Device device_;
  torch::nn::ModuleList blocks_{nullptr};
  std::vector<layer::JoyaiDecoderLayer> layers_;
  layer::WordEmbedding embed_tokens_{nullptr};
  layer::RMSNorm norm_{nullptr};
};
TORCH_MODULE(JoyAILLMFlashModel);

class JoyAILLMFlashForCausalLMImpl final
    : public LlmForCausalLMImplBase<JoyAILLMFlashModel> {
 public:
  explicit JoyAILLMFlashForCausalLMImpl(const ModelContext& context)
      : LlmForCausalLMImplBase<JoyAILLMFlashModel>(context) {}
};
TORCH_MODULE(JoyAILLMFlashForCausalLM);

// register the causal model
REGISTER_CAUSAL_MODEL(joyai_llm_flash, JoyAILLMFlashForCausalLM);
// register the model args
// example config:
// https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json
REGISTER_MODEL_ARGS(joyai_llm_flash, [&] {
  LOAD_ARG_OR(model_type, "model_type", "joyai_llm_flash");
  LOAD_ARG_OR(dtype, "torch_dtype", "");
  LOAD_ARG_OR(vocab_size, "vocab_size", 129280);
  LOAD_ARG_OR(hidden_size, "hidden_size", 2048);
  LOAD_ARG_OR(n_layers, "num_hidden_layers", 40);
  LOAD_ARG_OR(n_heads, "num_attention_heads", 32);
  LOAD_ARG_OR(n_kv_heads, "num_key_value_heads", 32);
  LOAD_ARG_OR(intermediate_size, "intermediate_size", 7168);
  LOAD_ARG_OR(max_position_embeddings, "max_position_embeddings", 131072);
  LOAD_ARG_OR(rms_norm_eps, "rms_norm_eps", 1e-6);
  LOAD_ARG_OR(eos_token_id, "eos_token_id", 1);
  LOAD_ARG_OR(bos_token_id, "bos_token_id", 0);
  LOAD_ARG_OR(rope_theta, "rope_theta", 32000000);
  // LOAD_ARG_OR(use_sliding_window, "use_sliding_window", false);
  // LOAD_ARG_OR(sliding_window, "sliding_window", 4096);
  // LOAD_ARG_OR(max_window_layers, "max_window_layers", 61);

  LOAD_ARG_OR(first_k_dense_replace, "first_k_dense_replace", 1);
  LOAD_ARG_OR(hidden_act, "hidden_act", "silu");
  LOAD_ARG_OR(moe_layer_freq, "moe_layer_freq", 1);
  LOAD_ARG_OR(topk_method, "topk_method", "noaux_tc");
  LOAD_ARG_OR(n_routed_experts, "n_routed_experts", 256);
  LOAD_ARG_OR(n_shared_experts, "n_shared_experts", 1);
  LOAD_ARG_OR(num_experts_per_tok, "num_experts_per_tok", 8);
  LOAD_ARG_OR(moe_intermediate_size, "moe_intermediate_size", 768);
  LOAD_ARG_OR(routed_scaling_factor, "routed_scaling_factor", 2.5f);
  LOAD_ARG_OR(norm_topk_prob, "norm_topk_prob", true);
  LOAD_ARG_OR(n_group, "n_group", 1);
  LOAD_ARG_OR(topk_group, "topk_group", 1);
  LOAD_ARG_OR(scoring_func, "scoring_func", "sigmoid");
  LOAD_ARG_OR(qk_nope_head_dim, "qk_nope_head_dim", 128);
  LOAD_ARG_OR(qk_rope_head_dim, "qk_rope_head_dim", 64);
  LOAD_ARG_OR(v_head_dim, "v_head_dim", 128);
  LOAD_ARG_OR(q_lora_rank, "q_lora_rank", 1536);
  LOAD_ARG_OR(kv_lora_rank, "kv_lora_rank", 512);
  LOAD_ARG_OR(num_nextn_predict_layers, "num_nextn_predict_layers", 1);
  SET_ARG(mtp_mlp_type, "dense");

  LOAD_ARG_OR_FUNC(head_dim, "head_dim", [&] {
    return 256;  // args->qk_nope_head_dim() + args->qk_rope_head_dim();
  });
  LOAD_ARG_OR_FUNC(
      rotary_dim, "rotary_dim", [&] { return args->qk_rope_head_dim(); });

  // uses default rope_type, no deepseek_yarn scaling
  SET_ARG(rope_scaling_rope_type, "default");
  // SET_ARG(rope_scaling_rope_type, "deepseek_yarn");
  // LOAD_ARG(rope_scaling_beta_fast, "rope_scaling.beta_fast");
  // LOAD_ARG(rope_scaling_beta_slow, "rope_scaling.beta_slow");
  // LOAD_ARG(rope_scaling_factor, "rope_scaling.factor");
  // LOAD_ARG_OR(
  //     rope_extrapolation_factor, "rope_scaling.extrapolation_factor", 1.0f);
  // LOAD_ARG(rope_scaling_mscale, "rope_scaling.mscale");
  // LOAD_ARG(rope_scaling_mscale_all_dim, "rope_scaling.mscale_all_dim");
  // LOAD_ARG(rope_scaling_original_max_position_embeddings,
  //          "rope_scaling.original_max_position_embeddings");
  // LOAD_ARG_OR(rope_scaling_attn_factor, "rope_scaling.attn_factor", 1.0f);

  SET_ARG(stop_token_ids, std::unordered_set<int32_t>({1}));
});
}  // namespace xllm
