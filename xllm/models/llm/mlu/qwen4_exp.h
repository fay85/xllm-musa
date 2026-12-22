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
#include <cmath>

#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/kv_cache_store_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/kernels/mlu/bangc/include/qwen4_hc_bw.h"
#include "core/layers/common/rotary_embedding_util.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_decoder_layer.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ops.h"
#include "models/llm/qwen3_next_hybrid_base.h"
#include "models/model_registry.h"
namespace xllm {
class Qwen4ExpGraphMetadataState final : public ModelGraphMetadataState {
 public:
  explicit Qwen4ExpGraphMetadataState(
      std::vector<layer::Qwen4ExpDecoderLayer>* blocks)
      : blocks_(blocks) {}

  void finish_input_consumption() override {
    CHECK(blocks_ != nullptr);
    for (size_t i = 0; i < ple_.size(); ++i) {
      if (ple_[i]) {
        (*blocks_)[i]->finish_ple_decode(*ple_[i]);
      }
    }
  }

  std::vector<std::shared_ptr<layer::Qwen4ExpPLEImpl::DecodeState>>& ple() {
    return ple_;
  }
  std::shared_ptr<layer::qwen4_exp::QsaM34StepState>& qsa_m34_state() {
    if (!qsa_m34_state_) {
      qsa_m34_state_ = std::make_shared<layer::qwen4_exp::QsaM34StepState>();
    }
    return qsa_m34_state_;
  }

 private:
  std::vector<layer::Qwen4ExpDecoderLayer>* blocks_ = nullptr;
  std::vector<std::shared_ptr<layer::Qwen4ExpPLEImpl::DecodeState>> ple_;
  std::shared_ptr<layer::qwen4_exp::QsaM34StepState> qsa_m34_state_;
};
class Qwen4ExpModelImpl final : public Qwen3HybridModelModule {
 public:
  explicit Qwen4ExpModelImpl(const ModelContext& context)
      : args_(context.get_model_args()),
        is_mtp_(args_.model_type() == "qwen4_exp_mtp") {
    CHECK(context.get_quant_args().quant_method().empty())
        << "Qwen4Exp currently supports unquantized weights";
    CHECK(context.get_parallel_args().dp_size() == 1 ||
          context.get_parallel_args().cp_size() == 1)
        << "Qwen4Exp DP currently requires CP=1";
    cp_group_ = context.get_parallel_args().cp_group_;
    cp_size_ = context.get_parallel_args().cp_size();
    cp_rank_ = context.get_parallel_args().cp_rank();
    tp_size_ = context.get_parallel_args().tp_group_->world_size();
    CHECK(cp_size_ == 1 || cp_group_ != nullptr);
    if (!is_mtp_) {
      const int64_t tp = context.get_parallel_args().tp_group_->world_size();
      CHECK_EQ(args_.linear_num_key_heads() % (tp * cp_size_), 0)
          << "Qwen4 PCP requires complete key-head groups per CP rank";
    }
    CHECK_EQ(context.get_parallel_args().kv_split_size_effective(), 1);
    CHECK_EQ(context.get_parallel_args().sp_size(), 1);
    CHECK_EQ(context.get_parallel_args().layerwise_split_size(), 1);
    CHECK(!KVCacheConfig::get_instance().enable_prefix_cache())
        << "PLE request state requires --enable_prefix_cache=false";
    CHECK(!KVCacheConfig::get_instance().enable_in_batch_prefix_cache());
    CHECK_EQ(KVCacheStoreConfig::get_instance().max_host_memory_utilization(),
             0.0);
    CHECK_EQ(KVCacheConfig::get_instance().kv_cache_dtype(), "auto");
    CHECK_EQ(KVCacheConfig::get_instance().indexer_cache_dtype(), "auto");
    const auto& pd = DisaggPDConfig::get_instance();
    if (pd.enable_disagg_pd()) {
      CHECK_EQ(pd.kv_cache_transfer_mode(), "PUSH")
          << "Qwen4Exp PD currently supports PUSH only";
      CHECK(!SchedulerConfig::get_instance().enable_schedule_overlap());
    }
    embed_ = register_module("embed_tokens", layer::WordEmbedding(context));
    const auto& types = args_.layer_types();
    first_qsa_layer_ =
        std::find(types.begin(), types.end(), "full_attention") - types.begin();
    blocks_.reserve(args_.n_layers());
    for (int32_t i = 0; i < args_.n_layers(); ++i) {
      auto block = layer::Qwen4ExpDecoderLayer(context, i);
      register_module("layer_" + std::to_string(i), block);
      blocks_.push_back(block);
    }
    options_ = context.get_tensor_options();
    const int64_t rotary_dim =
        static_cast<int64_t>(args_.head_dim() * args_.partial_rotary_factor());
    const float yarn_factor = args_.rope_scaling_factor();
    if (yarn_factor > 0.0f) {
      inv_freq_ = layer::rotary::compute_yarn_inv_freq(
                      yarn_factor,
                      /*extrapolation_factor=*/1,
                      args_.rope_scaling_beta_fast(),
                      args_.rope_scaling_beta_slow(),
                      rotary_dim,
                      args_.rope_theta(),
                      args_.rope_scaling_original_max_position_embeddings())
                      .to(options_.dtype(torch::kFloat32));
      const float configured_attn_factor = args_.rope_scaling_attn_factor();
      rope_magnitude_ =
          configured_attn_factor > 0.0f
              ? configured_attn_factor
              : layer::rotary::yarn_get_mscale(yarn_factor, /*mscale=*/1.0f);
    } else {
      auto exponent =
          torch::arange(0, rotary_dim, 2, options_.dtype(torch::kFloat32)) /
          rotary_dim;
      inv_freq_ = torch::pow(args_.rope_theta(), -exponent);
      rope_magnitude_ = 1.0f;
    }
  }
  void initialize_request_state(std::vector<KVCache>& caches) {
    CHECK_EQ(caches.size(), blocks_.size());
    for (size_t i = 0; i < blocks_.size(); ++i) {
      blocks_[i]->initialize_request_state(caches[i]);
    }
  }
  std::unique_ptr<ModelGraphMetadataState>
  create_graph_forward_metadata_state() {
    return std::make_unique<Qwen4ExpGraphMetadataState>(&blocks_);
  }
  void prepare_graph_forward_metadata(ModelGraphMetadataState* state,
                                      const torch::Tensor& positions,
                                      ModelInputParams& params) {
    graph_state_ = dynamic_cast<Qwen4ExpGraphMetadataState*>(state);
    CHECK(graph_state_ != nullptr);
    params.attn_metadata = std::make_shared<layer::AttentionMetadata>(
        layer::AttentionMetadataBuilder::build(
            params, false, {}, positions.device()));
    const int64_t total_rows =
        positions.dim() == 2 ? positions.size(1) : positions.size(0);
    if (tp_size_ == 1 && cp_size_ == 1 &&
        !DisaggPDConfig::get_instance().enable_disagg_pd() &&
        first_qsa_layer_ < blocks_.size()) {
      auto& m34_state = graph_state_->qsa_m34_state();
      layer::qwen4_exp::reset_qsa_m34_step_state(
          *m34_state, positions, inv_freq_, params, total_rows);
      const int64_t local_q_heads = args_.n_heads() / tp_size_;
      const int64_t kv_heads = args_.n_kv_heads().value_or(args_.n_heads());
      const int64_t local_kv_heads = std::max<int64_t>(1, kv_heads / tp_size_);
      const int64_t z_cols = local_q_heads * 512 + local_kv_heads * 512;
      const int64_t o_cols = local_q_heads * 256;
      const int64_t hidden_size = args_.hidden_size();
      const bool need_shared_graph_buf =
          args_.head_dim() == 256 && args_.qsa_head_dim() == 128 &&
          args_.index_n_heads() == 4 && args_.index_head_dim() == 256 &&
          args_.index_kpool() == 4 && args_.index_topk() == 2048 &&
          local_q_heads > 0 && local_q_heads <= 32 &&
          local_q_heads % local_kv_heads == 0 &&
          (local_q_heads / local_kv_heads) <= 12 &&
          (o_cols > 2048 || (z_cols + 640) * hidden_size > 12582912);
      if (need_shared_graph_buf && !m34_graph_z_buf_.defined()) {
        constexpr int64_t kMaxSharedGraphRows = 512;
        const int64_t cap_rows =
            std::max<int64_t>(kMaxSharedGraphRows, total_rows);
        auto opts = options_.dtype(torch::kBFloat16);
        m34_graph_z_buf_ = torch::empty({cap_rows, z_cols}, opts);
        m34_graph_proj_buf_ = torch::empty({cap_rows, 640}, opts);
        m34_graph_attn_buf_ = torch::empty({cap_rows, o_cols}, opts);
      }
      m34_state->graph_z_buf = m34_graph_z_buf_;
      m34_state->graph_proj_buf = m34_graph_proj_buf_;
      m34_state->graph_attn_buf = m34_graph_attn_buf_;
    }
    auto& ple = graph_state_->ple();
    if (ple.empty()) {
      ple.reserve(blocks_.size());
      for (auto& block : blocks_) {
        ple.emplace_back(block->create_ple_decode_state(params));
      }
    }
    for (size_t i = 0; i < blocks_.size(); ++i) {
      if (ple[i]) {
        blocks_[i]->prepare_ple_decode(*ple[i], params);
      }
    }
  }
  ModelOutput forward(torch::Tensor tokens,
                      torch::Tensor positions,
                      std::vector<KVCache>& caches,
                      const ModelInputParams& params) override {
    torch::NoGradGuard guard;
    CHECK(!params.enable_graph || params.meta.batch_forward_type.is_decode() ||
          params.has_verification_queries())
        << "Qwen4Exp graph execution is decode-only";
    CHECK(!params.enable_graph ||
          (params.attn_metadata && graph_state_ != nullptr))
        << "Qwen4Exp decode graph requires executor-prepared metadata";
    CHECK_EQ(caches.size(), blocks_.size());
    // A QSA eager segment ends capture. Later PLE lookups must fork and
    // rejoin their consumer stream within the same capture segment.
    const size_t prefetch_limit = params.graph.eager_context != nullptr
                                      ? first_qsa_layer_
                                      : blocks_.size();
    if (params.enable_graph) {
      auto& ple = graph_state_->ple();
      for (size_t i = 0; i < prefetch_limit; ++i) {
        if (ple[i]) {
          blocks_[i]->prefetch_ple_decode(*ple[i], tokens);
        }
      }
    }
    CHECK(positions.numel() == tokens.numel() ||
          positions.numel() == 3 * tokens.numel());
    auto x = params.embedding.input_embedding;
    if (!x.defined()) {
      CHECK(!is_mtp_ || params.meta.num_sequences == 0)
          << "Qwen4Exp draft requests require target hidden states";
      // An idle DP shard has no target hidden states, but must still join
      // the draft MoE collectives with the model's HC residual width.
      x = is_mtp_ ? torch::zeros(
                        {tokens.numel(), args_.hc_mult() * args_.hidden_size()},
                        options_)
                  : embed_(tokens);
    }
    const bool use_qsa_m34 =
        tp_size_ == 1 && cp_size_ == 1 &&
        !DisaggPDConfig::get_instance().enable_disagg_pd() &&
        first_qsa_layer_ < blocks_.size() &&
        layer::qwen4_exp::is_qsa_m34_cache(caches[first_qsa_layer_], args_);
    layer::qwen4_exp::QsaM34StepState* qsa_m34_state_ptr = nullptr;
    if (use_qsa_m34) {
      if (params.enable_graph && graph_state_ != nullptr) {
        qsa_m34_state_ptr = graph_state_->qsa_m34_state().get();
      } else {
        layer::qwen4_exp::reset_qsa_m34_step_state(
            eager_qsa_m34_state_, positions, inv_freq_, params, tokens.numel());
        qsa_m34_state_ptr = &eager_qsa_m34_state_;
      }
    }
    auto metadata = params.attn_metadata
                        ? *params.attn_metadata
                        : layer::AttentionMetadataBuilder::build(
                              params, false, {}, x.device());
    layer::AttentionMetadataBuilder::build_linear_prefill(metadata, 64);
    const bool cp_active = cp_size_gt_one_active(params, metadata);
    torch::Tensor cos;
    torch::Tensor sin;
    if (!use_qsa_m34 || cp_active) {
      auto position_streams =
          positions.reshape({-1, tokens.numel()}).to(torch::kFloat32);
      auto grid_freqs = position_streams.unsqueeze(-1) * inv_freq_;
      auto frequencies = grid_freqs[0];
      if (position_streams.size(0) == 3) {
        for (int64_t axis = 1; axis < 3; ++axis) {
          const int64_t end = args_.rope_scaling_mrope_section().at(axis) * 3;
          frequencies.slice(-1, axis, end, 3)
              .copy_(grid_freqs[axis].slice(-1, axis, end, 3));
        }
      }
      frequencies = torch::cat({frequencies, frequencies}, -1);
      torch::Tensor cos_fp32 = frequencies.cos();
      torch::Tensor sin_fp32 = frequencies.sin();
      if (rope_magnitude_ != 1.0f) {
        cos_fp32 = cos_fp32 * rope_magnitude_;
        sin_fp32 = sin_fp32 * rope_magnitude_;
      }
      cos = cos_fp32.to(x.scalar_type());
      sin = sin_fp32.to(x.scalar_type());
    }
    kernel::mlu::bangc::GdnDecodePlan gdn_plan;
    const bool use_hc_bw =
        !cp_active && params.meta.num_sequences > 0 &&
        x.scalar_type() == torch::kBFloat16 &&
        kernel::mlu::bangc::is_valid(mixer_hc_bw_) && !blocks_.empty() &&
        (!is_mtp_ || kernel::mlu::bangc::is_valid(draft_hc_bw_)) &&
        std::all_of(blocks_.begin(), blocks_.end(), [](const auto& block) {
          return block->has_hc_bw();
        });
    if (use_hc_bw) {
      metadata.gdn_logical_slots.emplace();
      torch::Tensor attn_input;
      torch::Tensor attn_inject;
      if (is_mtp_) {
        CHECK_EQ(x.size(-1), args_.hc_mult() * args_.hidden_size());
        torch::Tensor emb = embed_(tokens);
        if (!blocks_[0]->has_ple()) {
          std::tie(x, attn_input, attn_inject) =
              kernel::mlu::bangc::qwen4_hc_bw_draft_full(x, emb, draft_hc_bw_);
        } else {
          auto embedding = mtp_embedding_norm_.forward(emb);
          auto hidden = mtp_hidden_norm_.forward(x);
          embedding =
              torch::linear(embedding, mtp_weights_.at("fc_embedding.weight"));
          hidden = torch::linear(
              hidden.reshape({-1, args_.hc_mult(), args_.hidden_size()}),
              mtp_weights_.at("fc_hidden.weight"));
          x = (hidden + embedding.unsqueeze(1)).flatten(1);
        }
        if (!params.synchronize_draft_layer()) {
          return ModelOutput();
        }
      } else {
        if (!blocks_[0]->has_ple()) {
          std::tie(x, attn_input, attn_inject) =
              kernel::mlu::bangc::qwen4_hc_bw_first(x,
                                                    blocks_[0]->attn_hc_bw());
        } else {
          x = x.repeat({1, args_.hc_mult()});
        }
      }
      for (size_t i = 0; i < blocks_.size(); ++i) {
        auto* ple = params.enable_graph && params.attn_metadata
                        ? graph_state_->ple()[i].get()
                        : nullptr;
        if (ple && i >= prefetch_limit) {
          blocks_[i]->prefetch_ple_decode(*ple, tokens);
        }
        auto deferred = blocks_[i]->forward_hc_bw(x,
                                                  attn_input,
                                                  attn_inject,
                                                  tokens,
                                                  cos,
                                                  sin,
                                                  metadata,
                                                  caches[i],
                                                  params,
                                                  ple,
                                                  qsa_m34_state_ptr,
                                                  &gdn_plan);
        attn_input = torch::Tensor();
        attn_inject = torch::Tensor();
        if (!params.record_layer(static_cast<uint32_t>(i),
                                 deferred.residual.device())) {
          return ModelOutput();
        }
        if (i + 1 < blocks_.size()) {
          if (!blocks_[i + 1]->has_ple()) {
            std::tie(x, attn_input, attn_inject) =
                kernel::mlu::bangc::qwen4_hc_bw_regular(
                    deferred.residual,
                    deferred.sublayer,
                    deferred.inject,
                    blocks_[i + 1]->attn_hc_bw());
          } else {
            x = kernel::mlu::bangc::qwen4_hc_bw_combine_only(
                deferred.residual, deferred.sublayer, deferred.inject);
          }
        } else {
          auto [x_final, mixed] =
              kernel::mlu::bangc::qwen4_hc_bw_final(deferred.residual,
                                                    deferred.sublayer,
                                                    deferred.inject,
                                                    mixer_hc_bw_);
          const bool emit_mtp_state =
              is_mtp_ ||
              SpeculativeConfig::get_instance().num_speculative_tokens() > 0;
          return ModelOutput(mixed,
                             torch::Tensor(),
                             emit_mtp_state ? x_final : torch::Tensor());
        }
      }
    }
    if (is_mtp_) {
      CHECK_EQ(x.size(-1), args_.hc_mult() * args_.hidden_size());
      auto embedding = mtp_embedding_norm_.forward(embed_(tokens));
      auto hidden = mtp_hidden_norm_.forward(x);
      embedding =
          torch::linear(embedding, mtp_weights_.at("fc_embedding.weight"));
      hidden = torch::linear(
          hidden.reshape({-1, args_.hc_mult(), args_.hidden_size()}),
          mtp_weights_.at("fc_hidden.weight"));
      x = (hidden + embedding.unsqueeze(1)).flatten(1);
      if (!params.synchronize_draft_layer()) {
        return ModelOutput();
      }
    }
    std::optional<layer::prefill_cp::Context> cp;
    if (cp_size_ > 1 && !is_mtp_ && !params.enable_graph &&
        !metadata.is_dummy && !metadata.is_mixed &&
        !params.has_verification_queries() &&
        (metadata.is_prefill || metadata.is_chunked_prefill)) {
      auto plan = layer::prefill_cp::build_context(
          layer::qwen4_exp::request_lengths(params, true),
          cp_rank_,
          cp_group_,
          /*chunk_size=*/64,
          x.device());
      if (std::all_of(plan.geometry.tokens_per_rank.begin(),
                      plan.geometry.tokens_per_rank.end(),
                      [](int32_t count) { return count > 0; })) {
        cp = std::move(plan);
        x = layer::prefill_cp::shard_rows(x, *cp);
        cos = layer::prefill_cp::shard_rows(cos, *cp);
        sin = layer::prefill_cp::shard_rows(sin, *cp);
      }
    }
    if (!is_mtp_) {
      // Expand only this rank's rows into HC streams.
      x = x.repeat({1, args_.hc_mult()});
    }
    metadata.gdn_logical_slots.emplace();
    for (size_t i = 0; i < blocks_.size(); ++i) {
      auto* ple = params.enable_graph && params.attn_metadata
                      ? graph_state_->ple()[i].get()
                      : nullptr;
      if (ple && i >= prefetch_limit) {
        blocks_[i]->prefetch_ple_decode(*ple, tokens);
      }
      x = blocks_[i]->forward(x,
                              tokens,
                              cos,
                              sin,
                              metadata,
                              caches[i],
                              params,
                              ple,
                              cp.has_value() ? &*cp : nullptr,
                              qsa_m34_state_ptr,
                              &gdn_plan);
      if (!params.record_layer(static_cast<uint32_t>(i), x.device())) {
        return ModelOutput();
      }
    }
    auto [mixed, ignored] = layer::qwen4_exp::read_residual(
        x,
        mixer_norm_,
        mixer_.at("input_mix_weight_down.weight"),
        mixer_.at("input_mix_weight_up.weight"),
        {},
        args_.hc_mult());
    const bool emit_mtp_state =
        is_mtp_ ||
        SpeculativeConfig::get_instance().num_speculative_tokens() > 0;
    if (cp.has_value()) {
      mixed = layer::prefill_cp::gather_restore(mixed, *cp);
      if (emit_mtp_state) {
        x = layer::prefill_cp::gather_restore(x, *cp);
      }
    }
    return ModelOutput(
        mixed, torch::Tensor(), emit_mtp_state ? x : torch::Tensor());
  }
  void load_state_dict(const StateDict& dict) override {
    embed_->load_state_dict(dict.get_dict_with_prefix("embed_tokens."));
    for (size_t i = 0; i < blocks_.size(); ++i) {
      blocks_[i]->load_state_dict(
          dict.get_dict_with_prefix("layers." + std::to_string(i) + "."));
    }
    if (is_mtp_) {
      for (const std::string& name : {"pre_fc_norm_embedding.weight",
                                      "pre_fc_norm_hidden.weight",
                                      "fc_embedding.weight",
                                      "fc_hidden.weight"}) {
        auto value = dict.get_tensor(name);
        if (value.defined()) {
          mtp_weights_[name] = value.to(options_).clone();
          if (name == "pre_fc_norm_embedding.weight") {
            mtp_embedding_norm_.load_weight(mtp_weights_.at(name),
                                            args_.hidden_size(),
                                            args_.rms_norm_eps());
          } else if (name == "pre_fc_norm_hidden.weight") {
            mtp_hidden_norm_.load_weight(mtp_weights_.at(name),
                                         args_.hc_mult() * args_.hidden_size(),
                                         args_.rms_norm_eps());
          }
        }
      }
    }
    auto mixer = dict.get_dict_with_prefix("hyper_connection_mixer.");
    for (const auto& [key, unused] : mixer) {
      mixer_[key] = mixer.get_tensor(key).to(options_).clone();
      if (key == "hc_norm.weight") {
        mixer_norm_.load_weight(
            mixer_.at(key), args_.hidden_size(), args_.rms_norm_eps());
      }
    }
    if (!kernel::mlu::bangc::is_valid(mixer_hc_bw_) &&
        mixer_.contains("hc_norm.weight") &&
        mixer_.contains("input_mix_weight_down.weight") &&
        mixer_.contains("input_mix_weight_up.weight")) {
      const auto& down = mixer_.at("input_mix_weight_down.weight");
      const int32_t device_ordinal =
          down.device().is_privateuseone() ? down.get_device() : -1;
      if (kernel::mlu::bangc::supports_qwen4_hc_bw(args_.hc_mult(),
                                                   args_.hidden_size(),
                                                   down.size(0),
                                                   args_.rms_norm_eps(),
                                                   down.scalar_type(),
                                                   device_ordinal)) {
        mixer_hc_bw_ = kernel::mlu::bangc::pack_qwen4_hc_bw_weights(
            mixer_.at("hc_norm.weight"),
            down,
            mixer_.at("input_mix_weight_up.weight"),
            torch::Tensor(),
            /*is_final=*/true);
      }
    }
    if (is_mtp_ && !kernel::mlu::bangc::is_valid(draft_hc_bw_) &&
        !blocks_.empty() &&
        kernel::mlu::bangc::is_valid(blocks_[0]->attn_hc_bw()) &&
        mtp_weights_.contains("pre_fc_norm_hidden.weight") &&
        mtp_weights_.contains("pre_fc_norm_embedding.weight") &&
        mtp_weights_.contains("fc_hidden.weight") &&
        mtp_weights_.contains("fc_embedding.weight")) {
      draft_hc_bw_ = kernel::mlu::bangc::pack_qwen4_hc_bw_draft_weights(
          blocks_[0]->attn_hc_bw(),
          mtp_weights_.at("pre_fc_norm_hidden.weight"),
          mtp_weights_.at("pre_fc_norm_embedding.weight"),
          mtp_weights_.at("fc_hidden.weight"),
          mtp_weights_.at("fc_embedding.weight"));
    }
  }
  void verify_loaded_weights(const std::string& prefix) const override {
    if (is_mtp_) {
      for (const std::string& name : {"pre_fc_norm_embedding.weight",
                                      "pre_fc_norm_hidden.weight",
                                      "fc_embedding.weight",
                                      "fc_hidden.weight"}) {
        CHECK(mtp_weights_.contains(name)) << prefix << name;
      }
    }
    for (size_t i = 0; i < blocks_.size(); ++i) {
      blocks_[i]->verify_loaded_weights(prefix + "layers." + std::to_string(i) +
                                        ".");
    }
    for (const std::string& name : {"hc_norm.weight",
                                    "input_mix_weight_down.weight",
                                    "input_mix_weight_up.weight"}) {
      CHECK(mixer_.contains(name))
          << prefix << "hyper_connection_mixer." << name;
    }
  }
  bool has_ple() const {
    return std::any_of(blocks_.begin(), blocks_.end(), [](const auto& block) {
      return block->has_ple();
    });
  }
  layer::WordEmbedding get_word_embedding() override { return embed_; }
  void set_word_embedding(layer::WordEmbedding& embedding) override {
    embed_ = embedding;
  }

 private:
  bool cp_size_gt_one_active(const ModelInputParams& params,
                             const layer::AttentionMetadata& metadata) const {
    return cp_size_ > 1 && !is_mtp_ && !params.enable_graph &&
           !metadata.is_dummy && !metadata.is_mixed &&
           !params.has_verification_queries() &&
           (metadata.is_prefill || metadata.is_chunked_prefill);
  }
  ProcessGroup* cp_group_ = nullptr;
  size_t first_qsa_layer_ = 0;
  int32_t cp_size_ = 1;
  int32_t cp_rank_ = 0;
  int64_t tp_size_ = 1;
  ModelArgs args_;
  bool is_mtp_;
  std::unordered_map<std::string, torch::Tensor> mtp_weights_;
  torch::TensorOptions options_;
  torch::Tensor inv_freq_;
  float rope_magnitude_ = 1.0f;
  layer::qwen4_exp::GroupedNorm mixer_norm_, mtp_embedding_norm_,
      mtp_hidden_norm_;
  layer::WordEmbedding embed_{nullptr};
  std::vector<layer::Qwen4ExpDecoderLayer> blocks_;
  std::unordered_map<std::string, torch::Tensor> mixer_;
  kernel::mlu::bangc::HcBwPackedWeights mixer_hc_bw_;
  kernel::mlu::bangc::HcBwDraftPackedWeights draft_hc_bw_;
  // Non-owning: the executor owns each state until its executable is destroyed.
  Qwen4ExpGraphMetadataState* graph_state_ = nullptr;
  layer::qwen4_exp::QsaM34StepState eager_qsa_m34_state_;
  torch::Tensor m34_graph_z_buf_;
  torch::Tensor m34_graph_proj_buf_;
  torch::Tensor m34_graph_attn_buf_;
};
class Qwen4ExpForCausalLMImpl final : public Qwen3HybridForCausalLMImplBase {
 public:
  explicit Qwen4ExpForCausalLMImpl(const ModelContext& context)
      : Qwen3HybridForCausalLMImplBase(context),
        is_mtp_(context.get_model_args().model_type() == "qwen4_exp_mtp") {
    set_model_module(std::make_shared<Qwen4ExpModelImpl>(context));
  }
  void initialize_request_state(std::vector<KVCache>& caches) {
    std::static_pointer_cast<Qwen4ExpModelImpl>(model_)
        ->initialize_request_state(caches);
  }
  bool requires_graph_forward_metadata() { return true; }
  std::unique_ptr<ModelGraphMetadataState>
  create_graph_forward_metadata_state() {
    return std::static_pointer_cast<Qwen4ExpModelImpl>(model_)
        ->create_graph_forward_metadata_state();
  }
  void prepare_graph_forward_metadata(ModelGraphMetadataState* state,
                                      const torch::Tensor& positions,
                                      ModelInputParams& params) {
    std::static_pointer_cast<Qwen4ExpModelImpl>(model_)
        ->prepare_graph_forward_metadata(state, positions, params);
  }
  torch::Tensor get_input_embeddings(torch::Tensor ids) {
    return get_word_embedding()(ids);
  }
  void load_model(std::unique_ptr<ModelLoader> loader,
                  const std::string& prefix) {
    CHECK_EQ(prefix, "model.language_model.");
    load_model(std::move(loader));
  }
  void load_model(std::unique_ptr<ModelLoader> loader) {
    auto& state_dicts = loader->get_state_dicts();
    for (const auto& dict : state_dicts) {
      model_->load_state_dict(dict->get_dict_with_prefix(
          is_mtp_ ? "mtp." : "model.language_model."));
      if (is_mtp_) {
        model_->get_word_embedding()->load_state_dict(
            dict->get_dict_with_prefix("model.language_model.embed_tokens."));
      }
      lm_head_->load_state_dict(dict->get_dict_with_prefix("lm_head."));
    }
    if (!is_mtp_) {
      CHECK(model_->get_word_embedding()->is_weight_loaded())
          << "Missing model.language_model.embed_tokens.weight";
      if (tie_word_embeddings_ && !lm_head_->is_weight_loaded()) {
        for (const auto& dict : state_dicts) {
          lm_head_->load_state_dict(
              dict->get_dict_with_prefix("model.language_model.embed_tokens."));
        }
      }
      CHECK(lm_head_->is_weight_loaded()) << "Missing lm_head.weight";
    }
    model_->verify_loaded_weights(is_mtp_ ? "mtp." : "model.language_model.");
    // Retain only the safetensors mappings backing borrowed CPU PLE shards;
    // let the loader thread pool and unrelated checkpoint mappings tear down.
    ple_state_dicts_.clear();
    if (!is_mtp_ &&
        std::static_pointer_cast<Qwen4ExpModelImpl>(model_)->has_ple()) {
      for (auto& dict : state_dicts) {
        if (dict && borrows_ple_shards(*dict, "model.language_model.")) {
          ple_state_dicts_.emplace_back(std::move(dict));
        }
      }
    }
  }

 private:
  static bool borrows_ple_shards(const StateDict& dict,
                                 const std::string& prefix) {
    const StateDict model_dict = dict.get_dict_with_prefix(prefix);
    for (const auto& [name, unused] : model_dict) {
      if (name.find(".ple.ple_embedding.ngram_embedding.shard_") !=
          std::string::npos) {
        return true;
      }
    }
    return false;
  }

  bool is_mtp_;
  std::vector<std::unique_ptr<StateDict>> ple_state_dicts_;
};
TORCH_MODULE(Qwen4ExpForCausalLM);
REGISTER_MODEL_BACKEND(qwen4_exp, "llm");
REGISTER_CAUSAL_MODEL(qwen4_exp, Qwen4ExpForCausalLM);
REGISTER_CAUSAL_MODEL(qwen4_exp_mtp, Qwen4ExpForCausalLM);
REGISTER_MODEL_BACKEND(qwen4_exp_mtp, "llm");
REGISTER_MODEL_BACKEND(qwen4_moe_text, "llm");
inline bool load_qwen4_exp_args_impl(JsonReader json,
                                     ModelArgs* args,
                                     bool text_only) {
  if (text_only) {
    if (!json.contains("text_config")) {
      json.mutable_data()["text_config"] = json.data();
    }
    auto& text = json.mutable_data()["text_config"];
    if (!text.contains("dtype") && json.contains("torch_dtype")) {
      text["dtype"] = json.data().at("torch_dtype");
    }
    if (!json.contains("text_config.rope_parameters.rope_theta")) {
      for (const char* key :
           {"text_config.rope_scaling.rope_theta", "text_config.rope_theta"}) {
        if (auto theta = json.value<float>(key)) {
          text["rope_parameters"]["rope_theta"] = *theta;
          break;
        }
      }
    }
  }
  const std::string base_loader = (text_only && !json.contains("vision_config"))
                                      ? "qwen3_5_moe_text"
                                      : "qwen3_5_moe";
  if (!ModelRegistry::get_model_args_loader(base_loader)(json, args)) {
    return false;
  }
  SET_ARG(model_type, "qwen4_exp");
  CHECK_EQ(json.value_or<int64_t>("text_config.indexer_kv_heads", 1), 1);
  CHECK(!json.value_or<bool>("text_config.attention_bias", false));
  for (auto& type : args->layer_types()) {
    if (type == "indexed_attention") {
      type = "full_attention";
    }
    CHECK(type == "linear_attention" || type == "full_attention") << type;
  }
  LOAD_ARG_OR(hc_mult, "text_config.hc_count", 4);
  LOAD_ARG_OR(
      ple_layer_ids, "text_config.ple_layer_ids", std::vector<int64_t>({2}));
  LOAD_ARG_OR(ngram_size, "text_config.ngram_size", 3);
  LOAD_ARG_OR(heads_per_ngram, "text_config.heads_per_ngram", 8);
  LOAD_ARG_OR(split_ngram_parts, "text_config.split_ngram_parts", 128);
  LOAD_ARG_OR(ple_conv_kernel_size, "text_config.ple_conv_kernel_size", 4);
  LOAD_ARG_OR(qsa_head_dim, "text_config.indexer_head_dim", 128);
  LOAD_ARG_OR(index_n_heads, "text_config.indexer_n_heads", 4);
  LOAD_ARG_OR(index_topk, "text_config.indexer_budget", 2048);
  LOAD_ARG_OR(index_kpool, "text_config.indexer_compress_ratio", 4);
  LOAD_ARG_OR(linear_output_gate, "text_config.output_gate_type", "sigmoid");
  // Cache stores raw index K plus both full rotary vectors per token.
  SET_ARG(index_head_dim,
          args->qsa_head_dim() +
              2 * static_cast<int64_t>(args->head_dim() *
                                       args->partial_rotary_factor()));
  SET_ARG(index_kpool_compress, false);
  LOAD_ARG_OR(num_nextn_predict_layers, "text_config.mtp_num_hidden_layers", 1);
  const int64_t linear_layers = std::count(args->layer_types().begin(),
                                           args->layer_types().end(),
                                           "linear_attention");
  CHECK_GT(linear_layers, 0);
  CHECK_EQ(args->layer_types().size(), args->n_layers());
  CHECK_GT(args->index_kpool(), 0);
  CHECK_GT(args->index_topk(), 0);
  CHECK_EQ(args->index_topk() % args->index_kpool(), 0);
  CHECK_EQ(args->index_kpool() & (args->index_kpool() - 1), 0)
      << "Qwen4 QSA pool size must be a power of two";
  CHECK_LE(args->index_kpool(), 4097)
      << "Qwen4 QSA pool size exceeds kernel limit";
  CHECK_LE(args->index_topk(), 4097 - args->index_kpool())
      << "Qwen4 QSA expanded width exceeds kernel limit";
  return true;
}
inline bool load_qwen4_exp_args(const JsonReader& json, ModelArgs* args) {
  return load_qwen4_exp_args_impl(json, args, /*text_only=*/false);
}
inline bool load_qwen4_exp_text_args(const JsonReader& json, ModelArgs* args) {
  return load_qwen4_exp_args_impl(json, args, /*text_only=*/true);
}
REGISTER_MODEL_ARGS_LOADER(qwen4_exp, load_qwen4_exp_args);
// The loader canonicalizes both checkpoint names before model creation.
REGISTER_MODEL_ARGS_LOADER(qwen4_moe, load_qwen4_exp_args);
REGISTER_MODEL_ARGS_LOADER(qwen4_moe_text, load_qwen4_exp_text_args);
inline void configure_qwen4_mtp_args(ModelArgs& args, bool is_python_model) {
  CHECK(!is_python_model) << "Qwen4Exp MTP currently uses the native MLU model";
  CHECK_EQ(args.num_nextn_predict_layers(), 1);
  args.model_type("qwen4_exp_mtp");
  args.n_layers(1);
  args.layer_types({"full_attention"});
  args.full_attention_interval(1);
  args.ple_layer_ids({});
  args.linear_num_key_heads(0);
  args.linear_num_value_heads(0);
  args.index_share_for_mtp_iteration(false);
}
const bool qwen4_mtp_registered = []() {
  ModelRegistry::register_mtp_args_adapter("qwen4_exp",
                                           configure_qwen4_mtp_args);
  MtpModelCapabilities target;
  target.replay_family = MtpReplayFamily::QWEN4;
  target.supports_grouped_mtp_graph = true;
  target.graph_block_table_extra_columns = 0;
  target.enable_piecewise_graph = true;
  target.supports_replay_target = true;
  target.supports_native_index_share_for_iteration = false;
  ModelRegistry::register_mtp_capabilities("qwen4_exp", target);
  MtpModelCapabilities draft;
  draft.replay_family = MtpReplayFamily::QWEN4;
  draft.supports_grouped_mtp_graph = true;
  draft.graph_block_table_extra_columns = 0;
  draft.enable_piecewise_graph = true;
  draft.supports_accepted_span_replay = true;
  draft.supports_native_index_share_for_iteration = false;
  ModelRegistry::register_mtp_capabilities("qwen4_exp_mtp", draft);
  return true;
}();
}  // namespace xllm
