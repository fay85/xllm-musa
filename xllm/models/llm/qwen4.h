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

#include <functional>
#include <memory>
#include <vector>

#include "core/layers/common/linear.h"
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
      auto layer =
          std::make_shared<layer::Qwen4DecoderLayerImpl>(context, layer_id);
      if (auto* ple = layer->ple()) {
        ple_layers_.push_back(ple);
      }
      add_decoder_layer(std::move(layer));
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

  std::function<void()> prepare_decode_graph_step(
      const torch::Tensor& tokens,
      const ModelInputParams& params) {
    if (ple_layers_.empty()) {
      return {};
    }
    CHECK_EQ(params.meta.num_sequences, 1);
    const auto& kv_lengths = params.attention.host.kv_seq_lens;
    CHECK(!kv_lengths.empty());
    const int64_t position = kv_lengths.back() - tokens.numel();
    CHECK_GE(position, 0);
    const bool is_spec_verify = params.is_spec_verify;
    auto cpu_tokens = tokens.to(torch::kCPU);
    for (auto* ple : ple_layers_) {
      ple->prepare_decode_graph_step(cpu_tokens, position);
    }
    return
        [this, cpu_tokens = std::move(cpu_tokens), position, is_spec_verify] {
          for (auto* ple : ple_layers_) {
            ple->commit_decode_graph_step(cpu_tokens, position, is_spec_verify);
          }
        };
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
    // vLLM expands only the rows this rank owns. PCP has already sharded
    // those rows, so the local hidden can be shorter than the full token list.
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
  std::vector<layer::Qwen4PLEImpl*> ple_layers_;
};
TORCH_MODULE(Qwen4Model);

class Qwen4ForCausalLMImpl : public Qwen3NextForCausalLMImpl {
 public:
  explicit Qwen4ForCausalLMImpl(const ModelContext& context)
      : Qwen3NextForCausalLMImpl(context, /*init_model=*/false) {
    set_model_module(std::make_shared<Qwen4ModelImpl>(context));
  }

  std::function<void()> prepare_decode_graph_step(
      const torch::Tensor& tokens,
      const ModelInputParams& params) {
    return static_cast<Qwen4ModelImpl&>(*model_).prepare_decode_graph_step(
        tokens, params);
  }

  void load_model(std::unique_ptr<ModelLoader> loader) {
    Qwen3HybridForCausalLMImplBase::load_model(
        std::move(loader), "model.language_model.", "lm_head.");
  }
};
TORCH_MODULE(Qwen4ForCausalLM);

class Qwen4MtpModelImpl final : public Qwen4ModelImpl {
 public:
  explicit Qwen4MtpModelImpl(const ModelContext& context)
      : Qwen4ModelImpl(context) {
    const int64_t hidden_size = model_args_.hidden_size();
    const double eps = model_args_.rms_norm_eps();
    const auto& options = context.get_tensor_options();
    CHECK_EQ(layers_.size(), 1)
        << "Qwen4 MTP expects the checkpoint's single shared draft layer";
    pre_fc_norm_embedding_ =
        register_module("pre_fc_norm_embedding",
                        layer::Qwen3NextRMSNorm(hidden_size, eps, options));
    pre_fc_norm_hidden_ = register_module(
        "pre_fc_norm_hidden",
        layer::Qwen3NextRMSNorm(
            hidden_size * model_args_.hc_count(), eps, options));
    fc_embedding_ = register_module(
        "fc_embedding",
        layer::ReplicatedLinear(
            hidden_size, hidden_size, false, QuantArgs(), options));
    fc_hidden_ = register_module(
        "fc_hidden",
        layer::ReplicatedLinear(
            hidden_size, hidden_size, false, QuantArgs(), options));
  }

  ModelOutput forward(torch::Tensor tokens,
                      torch::Tensor positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelInputParams& params) override {
    torch::NoGradGuard no_grad;
    auto embedding = params.embedding.mtp_token_embedding;
    if (!embedding.defined()) {
      embedding = embed_tokens_(tokens);
    }
    auto hidden = params.embedding.input_embedding;
    const int64_t width = model_args_.hc_count() * model_args_.hidden_size();
    if (!hidden.defined()) {
      // Cache sizing runs a synthetic forward with no target hidden states.
      hidden = torch::zeros({tokens.numel(), width}, embedding.options());
    }
    CHECK_EQ(hidden.size(-1), width);
    embedding = std::get<0>(pre_fc_norm_embedding_->forward(embedding));
    embedding = fc_embedding_(embedding);
    hidden = std::get<0>(pre_fc_norm_hidden_->forward(hidden));
    auto streams = fc_hidden_(
        hidden.view({-1, model_args_.hc_count(), model_args_.hidden_size()}));
    // The MTP embedding is an unweighted residual in every HC stream.
    streams = (streams + embedding.unsqueeze(1)).flatten(1);

    // Eager inputs may carry only pre-staged FA3 fields. Build the real
    // attention metadata from the per-step sequence lengths and slots.
    auto metadata =
        params.enable_graph && params.attn_metadata != nullptr
            ? *params.attn_metadata
            : layer::AttentionMetadataBuilder::build(params,
                                                     /*enable_mla=*/false,
                                                     /*attn_mask=*/std::nullopt,
                                                     device_);
    std::optional<torch::Tensor> residual;
    CHECK_EQ(kv_caches.size(), 1);
    streams = layers_[0]->forward(
        streams, residual, positions, metadata, kv_caches[0], params, {});
    ModelOutput output(adapt_hyper_output(streams));
    output.aux_hidden_states = streams;
    return output;
  }

  void load_state_dict(const StateDict& dict) override {
    const auto mtp = dict.get_dict_with_prefix("mtp.");
    Qwen4ModelImpl::load_state_dict(mtp);
    pre_fc_norm_embedding_->load_state_dict(
        mtp.get_dict_with_prefix("pre_fc_norm_embedding."));
    pre_fc_norm_hidden_->load_state_dict(
        mtp.get_dict_with_prefix("pre_fc_norm_hidden."));
    fc_embedding_->load_state_dict(mtp.get_dict_with_prefix("fc_embedding."));
    fc_hidden_->load_state_dict(mtp.get_dict_with_prefix("fc_hidden."));
  }

  void verify_loaded_weights(const std::string& prefix) const override {
    CHECK(fc_embedding_->is_weight_loaded() && fc_hidden_->is_weight_loaded() &&
          pre_fc_norm_embedding_->is_weight_loaded() &&
          pre_fc_norm_hidden_->is_weight_loaded())
        << "Incomplete Qwen4 MTP projection or normalization weights";
    Qwen4ModelImpl::verify_loaded_weights(prefix + "mtp.");
  }

 private:
  layer::Qwen3NextRMSNorm pre_fc_norm_embedding_{nullptr};
  layer::Qwen3NextRMSNorm pre_fc_norm_hidden_{nullptr};
  layer::ReplicatedLinear fc_embedding_{nullptr};
  layer::ReplicatedLinear fc_hidden_{nullptr};
};

class Qwen4MtpForCausalLMImpl final : public Qwen3NextForCausalLMImpl {
 public:
  explicit Qwen4MtpForCausalLMImpl(const ModelContext& context)
      : Qwen3NextForCausalLMImpl(context, /*init_model=*/false) {
    set_model_module(std::make_shared<Qwen4MtpModelImpl>(context));
  }

  void load_model(std::unique_ptr<ModelLoader> loader) {
    // MTPWorker shares both vocabulary matrices with the target.
    for (const auto& state_dict : loader->get_state_dicts()) {
      model_->load_state_dict(*state_dict);
    }
    model_->verify_loaded_weights("");
  }
};
TORCH_MODULE(Qwen4MtpForCausalLM);

REGISTER_MODEL_BACKEND(qwen4_moe_mtp, "llm");
REGISTER_CAUSAL_MODEL(qwen4_moe_mtp, Qwen4MtpForCausalLM);

inline void configure_qwen4_mtp_args(ModelArgs& args, bool is_python_model) {
  if (is_python_model) {
    return;
  }
  CHECK_EQ(args.num_nextn_predict_layers(), 1)
      << "Qwen4 MTP needs one draft layer in the target checkpoint";
  args.model_type("qwen4_moe_mtp");
  args.n_layers(args.num_nextn_predict_layers());
  args.layer_types({"full_attention"});
  args.full_attention_interval(1);
  args.ple_layer_ids({});
  args.rope_theta(args.mtp_rope_theta());
}

const bool qwen4_mtp_adapter_registered = [] {
  for (const char* name : {"qwen4_moe", "qwen4_moe_text", "qwen4_moe_mtp"}) {
    ModelRegistry::register_mtp_args_adapter(name, &configure_qwen4_mtp_args);
  }
  return true;
}();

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
  LOAD_ARG_OR(mtp_rope_theta, "text_config.mtp.rope_theta", args->rope_theta());
  LOAD_ARG_OR(mtp_rope_theta, "mtp.rope_theta", args->mtp_rope_theta());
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
  LOAD_ARG_OR(mtp_rope_theta, "text_config.mtp.rope_theta", args->rope_theta());
  LOAD_ARG_OR(mtp_rope_theta, "mtp.rope_theta", args->mtp_rope_theta());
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
