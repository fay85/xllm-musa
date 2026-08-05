/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "core/framework/state_dict/utils.h"
#include "core/kernels/ops_api.h"
#include "core/util/utils.h"
#include "llm_model_base.h"

namespace xllm {

enum class MtpProjectionType { CONCAT_EH_PROJ, ADD_EH_PROJ };

inline bool is_deepseek_v4_mtp_model(const ModelArgs& model_args) {
  return util::is_target_mtp_model_type(model_args.model_type(), "deepseek_v4");
}

inline MtpProjectionType get_mtp_projection_type(const ModelArgs& model_args) {
  if (is_deepseek_v4_mtp_model(model_args)) {
    return MtpProjectionType::ADD_EH_PROJ;
  }
  return MtpProjectionType::CONCAT_EH_PROJ;
}

template <typename DecoderLayerType>
class MtpDecoderLayerImplBase : public torch::nn::Module {
 public:
  MtpDecoderLayerImplBase(const ModelContext& context,
                          const int32_t layer_index)
      : model_args_(context.get_model_args()) {
    auto options = context.get_tensor_options();

    projection_type_ = get_mtp_projection_type(model_args_);

    // register submodules
    enorm_ = register_module("enorm", layer::RMSNorm(context));
    hnorm_ = register_module("hnorm", layer::RMSNorm(context));
    if (projection_type_ == MtpProjectionType::ADD_EH_PROJ) {
      // DeepSeek-V4 stores e_proj/h_proj as block-scaled FP8 tensors.  Using
      // the default (unquantized) QuantArgs here makes StateDict copy the raw
      // E4M3 payload into a BF16 parameter while silently dropping the
      // checkpoint scale tensor.  The resulting projections are numerically
      // unrelated to the trained NextN model and draft acceptance collapses.
      // Match the target/SGLang NextN implementation and construct these two
      // replicated linears with the checkpoint quantization configuration.
      const QuantArgs projection_quant_args =
          is_deepseek_v4_mtp_model(model_args_) ? context.get_quant_args()
                                                : QuantArgs();
      e_proj_ =
          register_module("e_proj",
                          layer::ReplicatedLinear(model_args_.hidden_size(),
                                                  model_args_.hidden_size(),
                                                  /*bias=*/false,
                                                  projection_quant_args,
                                                  options));
      h_proj_ =
          register_module("h_proj",
                          layer::ReplicatedLinear(model_args_.hidden_size(),
                                                  model_args_.hidden_size(),
                                                  /*bias=*/false,
                                                  projection_quant_args,
                                                  options));
    } else {
      // no quantization for eh_proj
      eh_proj_ =
          register_module("eh_proj",
                          layer::ReplicatedLinear(model_args_.hidden_size() * 2,
                                                  model_args_.hidden_size(),
                                                  /*bias=*/false,
                                                  /*QuantArgs=*/QuantArgs(),
                                                  options));
    }
    const int32_t decoder_layer_index =
        is_deepseek_v4_mtp_model(model_args_)
            ? std::min<int32_t>(layer_index, model_args_.n_layers() - 1)
            : layer_index;
    mtp_block_ = register_module(
        "mtp_block", DecoderLayerType(context, decoder_layer_index));

    if (is_deepseek_v4_mtp_model(model_args_)) {
      const int64_t hc_mult = model_args_.hc_mult();
      const int64_t hc_dim = hc_mult * model_args_.hidden_size();
      auto hc_options = options.dtype(torch::kFloat32);
      hc_head_fn_ = register_parameter(
          "hc_head_fn", torch::empty({hc_mult, hc_dim}, hc_options), false);
      hc_head_base_ = register_parameter(
          "hc_head_base", torch::empty({hc_mult}, hc_options), false);
      hc_head_scale_ = register_parameter(
          "hc_head_scale", torch::empty({1}, hc_options), false);
    }
  }

  torch::Tensor forward(
      torch::Tensor embed,
      std::optional<torch::Tensor>& residual,
      torch::Tensor positions,
      const layer::AttentionMetadata& attn_metadata,
      KVCache& kv_cache,
      const ModelInputParams& input_params,
      const std::optional<torch::Tensor>& input_ids = std::nullopt,
      torch::Tensor* pre_hc_head = nullptr) {
    GraphNormWorkspace* graph_norm_workspace = nullptr;
    if (is_deepseek_v4_mtp_model(model_args_) && input_params.enable_graph) {
      const int64_t num_tokens = embed.size(0);
      auto& workspace = graph_norm_workspaces_[num_tokens];
      const int64_t hidden_size = model_args_.hidden_size();
      const int64_t hc_mult = model_args_.hc_mult();
      if (!workspace.enorm_output.defined()) {
        // CudaGraph::capture() runs one uncaptured model warmup first.  Keep
        // the normalization outputs alive across that warmup so TorchMUSA
        // does not need to call empty_like() after stream capture begins.
        workspace.enorm_output =
            torch::empty({num_tokens, hidden_size}, embed.options());
        workspace.hnorm_output = torch::empty(
            {num_tokens * hc_mult, hidden_size}, embed.options());
        workspace.target_lanes_input = torch::empty(
            {num_tokens, hc_mult * hidden_size}, embed.options());
        workspace.e_proj_output =
            torch::empty({num_tokens, hidden_size}, embed.options());
        workspace.h_proj_output = torch::empty(
            {num_tokens * hc_mult, hidden_size}, embed.options());
        workspace.hc_head_output =
            torch::empty({num_tokens, hidden_size}, embed.options());
        workspace.hc_head_workspace = torch::empty(
            {num_tokens, 32, 5}, embed.options().dtype(torch::kFloat32));
      }
      graph_norm_workspace = &workspace;
    }

    // Layer norm on token inputs
    auto enorm_out = std::get<0>(enorm_->forward(
        embed,
        std::nullopt,
        graph_norm_workspace == nullptr
            ? std::nullopt
            : std::optional<torch::Tensor>(
                  graph_norm_workspace->enorm_output)));

    torch::Tensor embedding_data = input_params.embedding.input_embedding;
    // for dummy data parallel run, we set a empty embedding
    if (attn_metadata.is_dummy) {
      const int64_t embedding_width =
          is_deepseek_v4_mtp_model(model_args_)
              ? model_args_.hidden_size() * model_args_.hc_mult()
              : model_args_.hidden_size();
      embedding_data =
          torch::zeros({embed.size(0), embedding_width}, embed.options());
    }
    CHECK(embedding_data.defined())
        << "embedding is not defined in input_params.embedding.input_embedding";
    torch::Tensor hidden_states;
    if (projection_type_ == MtpProjectionType::ADD_EH_PROJ &&
        is_deepseek_v4_mtp_model(model_args_)) {
      // DeepSeek-V4's target exposes the pre-HC-head state.  It contains one
      // independent hidden vector per HC lane, flattened as
      // [num_tokens, hc_mult * hidden_size].  Project every lane separately;
      // repeating a single post-HC vector here destroys the lane information
      // and makes MTP proposals diverge from the target model.
      const int64_t num_tokens = embed.size(0);
      const int64_t hidden_size = model_args_.hidden_size();
      const int64_t hc_mult = model_args_.hc_mult();
      CHECK_EQ(embedding_data.dim(), 2)
          << "DeepSeek-V4 MTP target hidden should be rank 2";
      CHECK_EQ(embedding_data.size(0), num_tokens)
          << "DeepSeek-V4 MTP target/token row mismatch";
      CHECK_EQ(embedding_data.size(1), hidden_size * hc_mult)
          << "DeepSeek-V4 MTP requires flattened pre-HC target lanes";

      torch::Tensor target_lanes;
      if (graph_norm_workspace != nullptr) {
        // The live target aux tensor can be a non-contiguous view even though
        // the startup warmup tensor is contiguous. reshape() would therefore
        // take its hidden clone/empty_like path only during the first lazy
        // capture, which TorchMUSA rejects. Copy into bucket-owned contiguous
        // storage first, then view it without allocating.
        graph_norm_workspace->target_lanes_input.copy_(embedding_data);
        target_lanes = graph_norm_workspace->target_lanes_input.view(
            {num_tokens * hc_mult, hidden_size});
      } else {
        target_lanes =
            embedding_data.reshape({num_tokens * hc_mult, hidden_size});
      }
      target_lanes = std::get<0>(hnorm_->forward(
          target_lanes,
          std::nullopt,
          graph_norm_workspace == nullptr
              ? std::nullopt
              : std::optional<torch::Tensor>(
                    graph_norm_workspace->hnorm_output)));
      auto h_proj_out = h_proj_->forward(
          target_lanes,
          graph_norm_workspace == nullptr
              ? std::nullopt
              : std::optional<torch::Tensor>(
                    graph_norm_workspace->h_proj_output));
      h_proj_out = h_proj_out.view({num_tokens, hc_mult, hidden_size});
      auto e_proj_out = e_proj_->forward(
          enorm_out,
          graph_norm_workspace == nullptr
              ? std::nullopt
              : std::optional<torch::Tensor>(
                    graph_norm_workspace->e_proj_output));
      // h_proj_output is overwritten by mm_out on every replay, so it is safe
      // to accumulate the broadcast embedding projection in place.
      hidden_states = h_proj_out.add_(e_proj_out.unsqueeze(1));
    } else {
      torch::Tensor previous_hidden_states =
          std::get<0>(hnorm_(embedding_data));
      if (projection_type_ == MtpProjectionType::ADD_EH_PROJ) {
        hidden_states = e_proj_(enorm_out) + h_proj_(previous_hidden_states);
      } else {
        // Concatenate along last dimension and project
        hidden_states =
            eh_proj_(torch::cat({enorm_out, previous_hidden_states}, -1));
      }
    }

    if (is_deepseek_v4_mtp_model(model_args_) && hidden_states.dim() == 2) {
      hidden_states =
          hidden_states.unsqueeze(1).repeat({1, model_args_.hc_mult(), 1});
    }

    // Pass through mtp block
    if constexpr (std::is_invocable_v<DecoderLayerType,
                                      torch::Tensor&,
                                      std::optional<torch::Tensor>&,
                                      torch::Tensor&,
                                      const layer::AttentionMetadata&,
                                      KVCache&,
                                      const ModelInputParams&,
                                      const std::optional<torch::Tensor>&>) {
      hidden_states = mtp_block_(hidden_states,
                                 residual,
                                 positions,
                                 attn_metadata,
                                 kv_cache,
                                 input_params,
                                 input_ids);
    } else {
      hidden_states = mtp_block_(hidden_states,
                                 residual,
                                 positions,
                                 attn_metadata,
                                 kv_cache,
                                 input_params);
    }

    if (is_deepseek_v4_mtp_model(model_args_)) {
      if (pre_hc_head != nullptr) {
        *pre_hc_head = hidden_states.flatten(/*start_dim=*/1);
      }
#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
      if (hidden_states.dim() == 3 && hidden_states.size(0) > 0 &&
          hidden_states.size(0) <= 64 && hidden_states.size(1) == 4 &&
          hidden_states.size(2) == 4096 && hidden_states.is_contiguous() &&
          hc_head_fn_.scalar_type() == torch::kFloat32 &&
          hc_head_fn_.is_contiguous() && hc_head_scale_.is_contiguous() &&
          hc_head_base_.is_contiguous()) {
        kernel::DeepseekV4HcHeadParams params;
        params.residual = hidden_states;
        params.weight = hc_head_fn_;
        params.scale = hc_head_scale_;
        params.base = hc_head_base_;
        params.norm_eps = model_args_.rms_norm_eps();
        params.hc_eps = model_args_.hc_eps();
        if (graph_norm_workspace != nullptr) {
          params.output = graph_norm_workspace->hc_head_output;
          params.workspace = graph_norm_workspace->hc_head_workspace;
        }
        return kernel::deepseek_v4_hc_head(params);
      }
#endif
      auto x_float = hidden_states.to(torch::kFloat32);
      auto x_flatten = x_float.flatten(-2, -1);
      auto rsqrt = torch::rsqrt(x_flatten.pow(2).mean(-1, true) +
                                model_args_.rms_norm_eps());
      auto mixes = torch::matmul(x_flatten, hc_head_fn_.transpose(0, 1));
      mixes = mixes * rsqrt;
      auto pre = torch::sigmoid(mixes * hc_head_scale_ + hc_head_base_) +
                 static_cast<double>(model_args_.hc_eps());
      auto y = (pre.unsqueeze(-1) * x_float).sum(-2);
      return y.to(hidden_states.dtype());
    }

    return hidden_states;
  }

  void load_state_dict(const StateDict& state_dict) {
    enorm_->load_state_dict(state_dict.get_dict_with_prefix("enorm."));
    hnorm_->load_state_dict(state_dict.get_dict_with_prefix("hnorm."));
    if (projection_type_ == MtpProjectionType::ADD_EH_PROJ) {
      e_proj_->load_state_dict(state_dict.get_dict_with_prefix("e_proj."));
      h_proj_->load_state_dict(state_dict.get_dict_with_prefix("h_proj."));
    } else {
      eh_proj_->load_state_dict(state_dict.get_dict_with_prefix("eh_proj."));
    }
    mtp_block_->load_state_dict(state_dict);
    if (is_deepseek_v4_mtp_model(model_args_)) {
      LOAD_WEIGHT(hc_head_fn);
      LOAD_WEIGHT(hc_head_base);
      LOAD_WEIGHT(hc_head_scale);
    }
  }

  virtual void verify_loaded_weights() const {
    mtp_block_->verify_loaded_weights();
  }

  virtual void prepare_expert_weight(int32_t layer_id,
                                     const std::vector<int32_t>& expert_ids) {
    return;
  }

  virtual void update_expert_weight(int32_t layer_id) { return; }

 private:
  struct GraphNormWorkspace {
    torch::Tensor enorm_output;
    torch::Tensor hnorm_output;
    torch::Tensor target_lanes_input;
    torch::Tensor e_proj_output;
    torch::Tensor h_proj_output;
    torch::Tensor hc_head_output;
    torch::Tensor hc_head_workspace;
  };

  layer::RMSNorm enorm_{nullptr};
  layer::RMSNorm hnorm_{nullptr};
  layer::ReplicatedLinear eh_proj_{nullptr};
  layer::ReplicatedLinear e_proj_{nullptr};
  layer::ReplicatedLinear h_proj_{nullptr};
  DecoderLayerType mtp_block_{nullptr};

  DEFINE_WEIGHT(hc_head_fn);
  DEFINE_WEIGHT(hc_head_base);
  DEFINE_WEIGHT(hc_head_scale);

  MtpProjectionType projection_type_ = MtpProjectionType::CONCAT_EH_PROJ;
  ModelArgs model_args_;
  std::unordered_map<int64_t, GraphNormWorkspace> graph_norm_workspaces_;
};

template <typename DecoderLayerType>
class MtpModelImplBase : public torch::nn::Module {
 public:
  MtpModelImplBase(const ModelContext& context)
      : model_args_(context.get_model_args()),
        device_(context.get_tensor_options().device()) {
    auto options = context.get_tensor_options();
    auto parallel_args = context.get_parallel_args();

    int32_t mtp_num_layers = model_args_.num_nextn_predict_layers();
    if (mtp_num_layers <= 0) {
      mtp_num_layers = 1;
    }

    // get mtp start and end layer index
    mtp_start_layer_idx_ = model_args_.n_layers();
    mtp_end_layer_idx_ = mtp_start_layer_idx_ + mtp_num_layers;
    mtp_layers_.reserve(mtp_num_layers);

    // create mtp layers
    for (int32_t i = mtp_start_layer_idx_; i < mtp_end_layer_idx_; ++i) {
      auto mtp_layer = DecoderLayerType(context, i);
      mtp_layers_.push_back(mtp_layer);
    }
    embed_tokens_ =
        register_module("embed_tokens",
                        layer::WordEmbedding(model_args_.vocab_size(),
                                             model_args_.hidden_size(),
                                             context.get_parallel_args(),
                                             options));
    norm_ = register_module("norm", layer::RMSNorm(context));

    // get dp size and rank
    dp_size_ = parallel_args.dp_size();
    std::vector<int64_t> indices;
    dp_local_tp_size_ = parallel_args.world_size() / dp_size_;
    dp_rank_ = parallel_args.rank() / dp_local_tp_size_;
    rank_ = parallel_args.rank();
    for (size_t i = 0; i < parallel_args.world_size(); i += dp_local_tp_size_) {
      indices.push_back(i);
    }
  }

  torch::Tensor get_input_embeddings(torch::Tensor input_ids) {
    return embed_tokens_(input_ids);
  }

  // Provide batched signature to satisfy callers that pass vectors
  ModelOutput forward(torch::Tensor tokens,
                      torch::Tensor positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelInputParams& input_params) {
    // for dp, if tokens is empty, set tokens to 1 and positions to 0
    ModelInputParams modified_input_params = input_params;
    if (dp_size_ > 1) {
      if (tokens.sizes() == 0) {
        tokens = torch::tensor({1}).to(torch::kInt32).to(device_);
        positions = torch::tensor({1}).to(torch::kInt32).to(device_);
      }
      auto& dp_token_nums = modified_input_params.parallel.dp_global_token_nums;
      std::replace(dp_token_nums.begin(), dp_token_nums.end(), 0, 1);
    }
    if (!modified_input_params.attn_metadata) {
      modified_input_params.attn_metadata =
          std::make_shared<layer::AttentionMetadata>(
              layer::AttentionMetadataBuilder::build(modified_input_params,
                                                     model_args_.enable_mla(),
                                                     /*attn_mask=*/std::nullopt,
                                                     /*device=*/device_));
    }
    auto& attn_metadata = *(modified_input_params.attn_metadata);
    torch::Tensor hidden_states = embed_tokens_(tokens);
    // Mask out embeddings where positions == 0 (for MTP not needed at pos 0)
    auto mask = (positions == 0);  // bool tensor
    if (mask.any().item<bool>()) {
      // set masked rows to zero
      hidden_states.index_put_({mask},
                               torch::zeros_like(hidden_states.index({mask})));
    }

    std::optional<torch::Tensor> residual;
    for (size_t i = 0; i < mtp_layers_.size(); i++) {
#if defined(USE_CUDA) || defined(USE_MUSA)
      attn_metadata.plan_info->layer_id = i;
#endif
      auto& layer = mtp_layers_[i];
      hidden_states = layer(hidden_states,
                            residual,
                            positions,
                            attn_metadata,
                            kv_caches[i],
                            modified_input_params,
                            tokens);
      if (!modified_input_params.record_layer(static_cast<uint32_t>(i),
                                              hidden_states.device())) {
        return ModelOutput();
      }
    }
    auto [h_out, r_out] = norm_(hidden_states, residual);
    return ModelOutput(h_out, r_out);
  }

  // load the weight from the checkpoint
  void load_state_dict(const StateDict& state_dict) {
    // call each layer's load_state_dict function
    for (int32_t i = 0; i < mtp_layers_.size(); i++) {
      int32_t layer_index = mtp_start_layer_idx_ + i;
      mtp_layers_[i]->load_state_dict(state_dict.get_dict_with_prefix(
          "layers." + std::to_string(layer_index) + "."));
      // there is only one shared_head.norm for deepseek models, so we load it
      // here
      if (i == mtp_layers_.size() - 1) {
        norm_->load_state_dict(state_dict.get_dict_with_prefix(
            "layers." + std::to_string(layer_index) + ".shared_head.norm."));
      }
    }
  }

  void verify_loaded_weights() const {
    for (const auto& layer : mtp_layers_) {
      layer->verify_loaded_weights();
    }
  }

  layer::WordEmbedding get_word_embedding() { return embed_tokens_; }

  void set_word_embedding(layer::WordEmbedding& word_embedding) {
    embed_tokens_ = word_embedding;
  }

 private:
  ModelArgs model_args_;
  std::vector<DecoderLayerType> mtp_layers_;
  int32_t mtp_start_layer_idx_;
  int32_t mtp_end_layer_idx_;
  int32_t dp_rank_;
  int32_t rank_;
  int32_t dp_size_;
  int32_t dp_local_tp_size_;
  torch::Device device_;
  layer::WordEmbedding embed_tokens_{nullptr};
  layer::RMSNorm norm_{nullptr};
};
}  // namespace xllm
