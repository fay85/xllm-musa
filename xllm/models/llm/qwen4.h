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

#include <glog/logging.h>

#include <memory>
#include <vector>

#include "core/layers/musa/qwen4_decoder_layer.h"
#include "core/layers/musa/qwen4_gated_residual.h"
#include "models/llm/qwen3_5.h"
#include "models/llm/qwen3_next.h"

namespace xllm {

class Qwen4ModelImpl : public Qwen3NextModelImpl {
 public:
  explicit Qwen4ModelImpl(const ModelContext& context)
      : Qwen3NextModelImpl(context, /*init_decoder_layers=*/false) {
    const auto& args = context.get_model_args();
    const auto& options = context.get_tensor_options();
    const int32_t n_layers = static_cast<int32_t>(args.n_layers());
    for (int32_t layer_id = 0; layer_id < n_layers; ++layer_id) {
      add_decoder_layer(std::make_shared<layer::Qwen4DecoderLayerImpl>(
          context, layer_id));
    }
    final_mixer_ = register_module(
        "hyper_connection_mixer",
        layer::Qwen4GatedResidual(args.hc_count(),
                                  args.hidden_size(),
                                  args.hc_lowrank(),
                                  args.rms_norm_eps(),
                                  /*use_combine=*/false,
                                  options));
  }

  void load_state_dict(const StateDict& state_dict) override {
    Qwen3HybridModelImplBase::load_state_dict(state_dict);
    final_mixer_->load_state_dict(
        state_dict.get_dict_with_prefix("hyper_connection_mixer."));
  }

  void verify_loaded_weights(const std::string& prefix) const override {
    Qwen3HybridModelImplBase::verify_loaded_weights(prefix);
    final_mixer_->verify_loaded_weights(prefix + "hyper_connection_mixer.");
  }

 protected:
  torch::Tensor adapt_hyper_input(const torch::Tensor& tokens,
                                  torch::Tensor hidden) override {
    layer::bind_qwen4_step_tokens(tokens);
    const int64_t hc_count = model_args_.hc_count();
    CHECK_GT(hc_count, 1);
    CHECK_EQ(hidden.size(0), tokens.size(0))
        << "Qwen4 hyper-connection expand does not yet follow sequence "
           "sharding or context parallel; run this model with TP1";
    if (hidden.size(-1) == model_args_.hidden_size() * hc_count) {
      return hidden;
    }
    CHECK_EQ(hidden.size(-1), model_args_.hidden_size());
    std::vector<torch::Tensor> streams(static_cast<size_t>(hc_count), hidden);
    return torch::cat(streams, /*dim=*/-1);
  }

  torch::Tensor adapt_hyper_output(torch::Tensor hidden) override {
    return final_mixer_->mix(hidden).block_input;
  }

  bool apply_final_norm() const override { return false; }

 private:
  layer::Qwen4GatedResidual final_mixer_{nullptr};
};
TORCH_MODULE(Qwen4Model);

class Qwen4ForCausalLMImpl : public Qwen3NextForCausalLMImpl {
 public:
  explicit Qwen4ForCausalLMImpl(const ModelContext& context)
      : Qwen3NextForCausalLMImpl(context, /*init_model=*/false) {
    set_model_module(std::make_shared<Qwen4ModelImpl>(context));
  }

  void load_model(std::unique_ptr<ModelLoader> loader) {
    Qwen3HybridForCausalLMImplBase::load_model(
        std::move(loader), "model.language_model.", "lm_head.");
  }
};
TORCH_MODULE(Qwen4ForCausalLM);

#define LOAD_QWEN4_ARG(name, default_value)               \
  LOAD_ARG_OR(name, "text_config." #name, default_value); \
  LOAD_ARG_OR(name, #name, args->name())

REGISTER_MODEL_BACKEND(qwen4_moe, "llm");
REGISTER_CAUSAL_MODEL(qwen4_moe, Qwen4ForCausalLM);
REGISTER_MODEL_ARGS(qwen4_moe, [&] {
  LOAD_QWEN3_5_TEXT_TYPE_AND_DTYPE("qwen4_moe");
  LOAD_QWEN3_5_NEXT_COMPAT_ARGS(/*moe_intermediate_size=*/512,
                                /*num_experts=*/256,
                                /*num_experts_per_tok=*/8,
                                /*shared_expert_intermediate_size=*/512);
  LOAD_QWEN4_ARG(hc_count, 4);
  LOAD_QWEN4_ARG(hc_lowrank, 256);
  LOAD_QWEN4_ARG(indexer_budget, 2048);
  LOAD_QWEN4_ARG(indexer_compress_ratio, 4);
  LOAD_QWEN4_ARG(indexer_head_dim, 128);
  LOAD_QWEN4_ARG(indexer_kv_heads, 1);
  LOAD_QWEN4_ARG(indexer_n_heads, 4);
  LOAD_QWEN4_ARG(heads_per_ngram, 8);
  LOAD_QWEN4_ARG(ngram_size, 3);
  LOAD_QWEN4_ARG(ngram_vocab_size_base, 10000000);
  LOAD_QWEN4_ARG(make_ngram_vocab_size_divisible_by, 512);
  LOAD_QWEN4_ARG(ple_conv_kernel_size, 4);
  LOAD_QWEN4_ARG(ple_embed_dim, 2048);
  LOAD_QWEN4_ARG(split_ngram_parts, 128);
  LOAD_QWEN4_ARG(ngram_seed, 1234);
  LOAD_QWEN4_ARG(output_gate_type, std::string("silu"));
  LOAD_ARG_OR(ple_layer_ids,
              "text_config.ple_layer_ids",
              std::vector<int32_t>({2}));
  LOAD_ARG_OR(ple_layer_ids, "ple_layer_ids", args->ple_layer_ids());
  SET_ARG(attn_output_gate, true);
});

REGISTER_MODEL_BACKEND(qwen4_moe_text, "llm");
REGISTER_CAUSAL_MODEL(qwen4_moe_text, Qwen4ForCausalLM);
REGISTER_MODEL_ARGS(qwen4_moe_text, [&] {
  LOAD_QWEN3_5_TEXT_TYPE_AND_DTYPE("qwen4_moe_text");
  LOAD_QWEN3_5_NEXT_COMPAT_ARGS(/*moe_intermediate_size=*/512,
                                /*num_experts=*/256,
                                /*num_experts_per_tok=*/8,
                                /*shared_expert_intermediate_size=*/512);
  LOAD_QWEN4_ARG(hc_count, 4);
  LOAD_QWEN4_ARG(hc_lowrank, 256);
  LOAD_QWEN4_ARG(indexer_budget, 2048);
  LOAD_QWEN4_ARG(indexer_compress_ratio, 4);
  LOAD_QWEN4_ARG(indexer_head_dim, 128);
  LOAD_QWEN4_ARG(indexer_kv_heads, 1);
  LOAD_QWEN4_ARG(indexer_n_heads, 4);
  LOAD_QWEN4_ARG(heads_per_ngram, 8);
  LOAD_QWEN4_ARG(ngram_size, 3);
  LOAD_QWEN4_ARG(ngram_vocab_size_base, 10000000);
  LOAD_QWEN4_ARG(make_ngram_vocab_size_divisible_by, 512);
  LOAD_QWEN4_ARG(ple_conv_kernel_size, 4);
  LOAD_QWEN4_ARG(ple_embed_dim, 2048);
  LOAD_QWEN4_ARG(split_ngram_parts, 128);
  LOAD_QWEN4_ARG(ngram_seed, 1234);
  LOAD_QWEN4_ARG(output_gate_type, std::string("silu"));
  LOAD_ARG_OR(ple_layer_ids,
              "text_config.ple_layer_ids",
              std::vector<int32_t>({2}));
  LOAD_ARG_OR(ple_layer_ids, "ple_layer_ids", args->ple_layer_ids());
  SET_ARG(attn_output_gate, true);
});


#undef LOAD_QWEN4_ARG
#undef LOAD_QWEN3_5_TEXT_TYPE_AND_DTYPE
#undef LOAD_QWEN3_5_NEXT_COMPAT_ARGS
#undef LOAD_QWEN3_5_ROPE_ARG
#undef LOAD_ARG_TEXT_OR_ROOT_CHAIN
#undef LOAD_ARG_TEXT_OR_ROOT

}  // namespace xllm
