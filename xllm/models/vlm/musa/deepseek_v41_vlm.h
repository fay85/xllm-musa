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

#include <glog/logging.h>
#include <torch/torch.h>

#include <memory>
#include <utility>
#include <vector>

#include "core/framework/model/causal_vlm.h"
#include "core/framework/model_context.h"
#include "core/layers/musa/deepseek_v41/deepseek_v41_vision.h"
#include "models/llm/musa/deepseek_v41_native.h"
#include "models/model_registry.h"
#include "models/vlm/deepseek_v41_vlm.h"

namespace xllm {

// Native MUSA CausalVLM for DeepSeek-V4.1-Flash: pairs our pure-C++
// DeepseekV41NativeCausalLM (preserving all Stage 4 MUSA optimizations,
// internal DecodeGraph/DraftGraph, DSpark spec-decode, Engram, and MoE
// gate.bias_vl routing) with the packed MUSA DeepseekV41Vision encoder.
class DeepseekV41NativeCausalVLM final : public CausalVLM {
 public:
  explicit DeepseekV41NativeCausalVLM(const ModelContext& context)
      : options_(context.get_tensor_options()),
        skip_vision_(is_pd_decode_only_mode()) {
    CHECK_EQ(context.get_model_args().mm_projection_dim(),
             context.get_model_args().hidden_size());
    language_model_ = std::make_unique<DeepseekV41NativeCausalLM>(context);
    if (!skip_vision_) {
      vision_ = register_module("vision", layer::DeepseekV41Vision(context));
    }
  }

  MMDict encode(const ModelInputParams& parameters) override {
    const auto& data = parameters.multimodal.mm_data;
    std::vector<torch::Tensor> pix_vec;
    data.get("pixel_values", pix_vec);
    const auto grid = data.get<torch::Tensor>("image_grid_thw");
    CHECK_EQ(!pix_vec.empty(), grid.has_value())
        << "Image pixels and grid must be supplied together";
    if (pix_vec.empty()) {
      return {};
    }
    CHECK(!skip_vision_ && vision_)
        << "Vision encode called on PD Decode-only instance";
    if (pix_vec.size() > 1) {
      return {{"image|embedding", vision_->encode_images(pix_vec, *grid)}};
    }
    return {{"image|embedding", vision_->encode(pix_vec[0], *grid)}};
  }

  torch::Tensor get_input_embeddings(
      const torch::Tensor& input_ids,
      const ModelInputParams& input_params) override {
    torch::Tensor embeddings =
        language_model_->get_input_embeddings(input_ids);
    const auto& data = input_params.multimodal.mm_data;
    const auto images = data.get<torch::Tensor>("image|embedding");
    const auto mask = data.get<torch::Tensor>("image|mask");
    CHECK_EQ(images.has_value(), mask.has_value())
        << "Image embeddings and mask must be supplied together";
    if (!images.has_value() || images->numel() == 0) {
      return embeddings;
    }
    CHECK_EQ(mask->dim(), 1);
    CHECK_EQ(mask->numel(), embeddings.size(0));
    CHECK_EQ(images->dim(), 2);
    CHECK_EQ(images->size(1), embeddings.size(1));
    embeddings.index_put_({mask->to(embeddings.device(), torch::kBool)},
                          images->to(embeddings.options()));
    return embeddings;
  }

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelInputParams& parameters) override {
    const torch::Tensor pos_i64 =
        (positions.defined() && positions.scalar_type() != torch::kInt64)
            ? positions.to(torch::kInt64)
            : positions;
    return language_model_->forward(tokens, pos_i64, kv_caches, parameters);
  }

  torch::Tensor logits(const torch::Tensor& hidden_states,
                       const torch::Tensor& selected_idxes) override {
    return language_model_->logits(hidden_states, selected_idxes);
  }

  torch::Tensor logits(const torch::Tensor& hidden_states,
                       const torch::Tensor& selected_idxes,
                       torch::Tensor& out_hidden) override {
    return language_model_->logits(hidden_states, selected_idxes, out_hidden);
  }

  torch::Tensor greedy_tokens(const torch::Tensor& hidden_states,
                              const torch::Tensor& selected_idxes,
                              torch::Tensor& out_hidden) override {
    return language_model_->greedy_tokens(hidden_states, selected_idxes, out_hidden);
  }

  bool fast_topk_sample(
      const torch::Tensor& hidden_states,
      const torch::Tensor& selected_idxes,
      const SamplingParameters& sampling_params,
      int64_t max_top_k,
      torch::Tensor& out_hidden,
      torch::Tensor& out_next_tokens,
      torch::Tensor& out_sparse_ids,
      torch::Tensor& out_sparse_probs,
      const torch::Tensor& precomp_local_logits = torch::Tensor()) override {
    return language_model_->fast_topk_sample(hidden_states,
                                             selected_idxes,
                                             sampling_params,
                                             max_top_k,
                                             out_hidden,
                                             out_next_tokens,
                                             out_sparse_ids,
                                             out_sparse_probs,
                                             precomp_local_logits);
  }

  void load_model(std::unique_ptr<ModelLoader> loader) override {
    CHECK(loader != nullptr);
    if (!skip_vision_) {
      for (const auto& state : loader->get_state_dicts()) {
        vision_->load_state_dict(*state);
      }
      vision_->verify_loaded_weights();
    } else {
      LOG(INFO) << "Skipping DeepSeek-V4.1 vision encoder weights on PD "
                   "Decode-only role";
    }
    language_model_->load_model(std::move(loader));
  }

  void precapture_graphs(std::vector<KVCache>& kv_caches,
                         int32_t num_speculative_tokens) override {
    language_model_->precapture_graphs(kv_caches, num_speculative_tokens);
  }

  void commit_tree_branch_b(
      const std::vector<std::string>& request_ids,
      const std::vector<int64_t>& branch_b_lens) override {
    language_model_->commit_tree_branch_b(request_ids, branch_b_lens);
  }

  void commit_tree_branch_b_async(
      const std::vector<std::string>& request_ids,
      const torch::Tensor& branch_b_lens_dev,
      std::vector<torch::Tensor>* retain_out) override {
    language_model_->commit_tree_branch_b_async(
        request_ids, branch_b_lens_dev, retain_out);
  }

  void prepare_expert_weight(int32_t layer_id,
                             const std::vector<int32_t>& expert_ids) override {
    language_model_->prepare_expert_weight(layer_id, expert_ids);
  }

  void update_expert_weight(int32_t layer_id) override {
    language_model_->update_expert_weight(layer_id);
  }

  torch::Device device() const override { return options_.device(); }

  const torch::TensorOptions& options() const override { return options_; }

 private:
  static bool is_pd_decode_only_mode() {
    const auto& config = DisaggPDConfig::get_instance();
    return config.enable_disagg_pd() && !config.enable_pd_ooc() &&
           config.instance_role() == "DECODE";
  }

  torch::TensorOptions options_;
  bool skip_vision_ = false;
  std::unique_ptr<DeepseekV41NativeCausalLM> language_model_;
  layer::DeepseekV41Vision vision_{nullptr};
};

inline const bool kDeepseekV41NativeVlmRegistered = []() {
  ModelRegistry::register_causalvlm_factory(
      "deepseek_v41", [](const ModelContext& context) {
        auto model = std::make_unique<DeepseekV41NativeCausalVLM>(context);
        model->eval();
        return model;
      });
  return true;
}();

}  // namespace xllm
