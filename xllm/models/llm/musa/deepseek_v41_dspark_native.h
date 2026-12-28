/* Copyright 2026 The xLLM Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
==============================================================================*/
#pragma once
#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/framework/model/causal_lm.h"
#include "core/framework/model_context.h"
#include "core/layers/musa/deepseek_v41/batch_metadata.h"
#include "core/layers/musa/deepseek_v41/dp_context.h"
#include "core/layers/musa/deepseek_v41/draft_graph.h"
#include "core/layers/musa/deepseek_v41/graph_pool_shared.h"
#include "core/layers/musa/deepseek_v41/draft_model.h"
#include "core/layers/musa/deepseek_v41/markov_head.h"
#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/layers/musa/deepseek_v41/request_metadata.h"
#include <c10/core/StreamGuard.h>
#include <shared_mutex>
#include <unordered_map>
#include "core/platform/cuda/device_capture_lock.h"
#include "core/platform/musa/musa_graph_handle.h"
#include "core/platform/musa/musa_model_compute_stream.h"
#include "core/util/env_var.h"
#include "models/llm/musa/deepseek_v41_checkpoint.h"
#include "models/model_registry.h"
namespace xllm {

class DeepseekV41NativeDraftCausalLM final : public CausalLM {
 public:
  explicit DeepseekV41NativeDraftCausalLM(const ModelContext& context)
      : args_(context.get_model_args()),
        options_(context.get_tensor_options()),
        parallel_args_(context.get_parallel_args()),
        tp_group_(context.get_parallel_args().tp_group_),
        ep_group_(context.get_parallel_args().moe_ep_group_),
        dp_group_(context.get_parallel_args().dp_local_process_group_) {
    CHECK(util::get_bool_env("XLLM_DSV41_DSPARK_NATIVE", false));
    CHECK_EQ(args_.model_type(), "deepseek_v41_dspark");
    CHECK(context.get_speculative_runtime_config().is_draft_engine);
    CHECK_EQ(args_.n_layers(), 3);
    CHECK_EQ(args_.n_routed_experts(), args_.dspark_n_routed_experts());
    CHECK_EQ(args_.num_experts_per_tok(), args_.dspark_num_experts_per_tok());
    CHECK_EQ(args_.n_routed_experts() % ep_size(), 0);
    CHECK_EQ(args_.n_heads() % tp_size(), 0);
    CHECK(args_.n_heads() / tp_size() == 8 ||
          args_.n_heads() / tp_size() == 64);
    CHECK_EQ(parallel_args_.cp_size(), 1);
    CHECK(dp_size() == 1 ||
          (tp_size() == 1 && ep_size() == dp_size() && dp_group_ != nullptr &&
           ep_group_ != nullptr && dp_group_->world_size() == dp_size() &&
           dp_group_->rank() == ep_group_->rank()))
        << "Native V4.1 DSpark supports DP1/TP8/EP8 or DP8-Attn + EP8-MoE";
    CHECK_EQ(args_.hc_mult(), 4);
    CHECK_EQ(args_.markov_rank(), 256);
    CHECK(options_.device().type() == torch::kPrivateUse1);
    CHECK_EQ(options_.dtype().toScalarType(), torch::kBFloat16);
    w4a8_path_ = optional_path("XLLM_DSV41_MATE_W4A8_SO", false);
    if (const char* fp4_dir = std::getenv("XLLM_DSV41_FP4_MATE_DIR");
        fp4_dir != nullptr && fp4_dir[0] != '\0') {
      CHECK(std::filesystem::is_regular_file(
          std::filesystem::path(fp4_dir) / "provider-progress.json"))
          << "XLLM_DSV41_FP4_MATE_DIR missing provider-progress.json: "
          << fp4_dir;
      fp4_mate_dir_ = fp4_dir;
    }
    fp4_m32_so_path_ = optional_path("XLLM_DSV41_FP4_M32_SO", false);
    const char* ef = std::getenv("XLLM_DSV41_EXPERT_FORMAT");
    const bool ef_auto = (ef == nullptr || ef[0] == '\0' ||
                          std::string_view(ef) == "auto");
    expert_format_explicit_ = !ef_auto;
    if (!ef_auto) {
      const std::string_view sv(ef);
      if (sv == "native_fp4") {
        expert_format_ = layer::DeepseekV41ExpertFormat::NATIVE_FP4_MATE;
      } else if (sv == "w4afp8_mt") {
        expert_format_ = layer::DeepseekV41ExpertFormat::W4AFP8_MT;
      } else {
        expert_format_ = layer::DeepseekV41ExpertFormat::ORIGINAL_FP4;
      }
    } else if (context.get_quant_args().quant_method() == "w4afp8") {
      expert_format_ = layer::DeepseekV41ExpertFormat::W4AFP8_MT;
    } else if (!fp4_mate_dir_.empty() || !fp4_m32_so_path_.empty()) {
      expert_format_ = layer::DeepseekV41ExpertFormat::NATIVE_FP4_MATE;
    }
    const char* dense_prequant = std::getenv("XLLM_DSV41_DENSE_PREQUANT_DIR");
    if (dense_prequant != nullptr) {
      dense_prequant_path_ = dense_prequant;
      CHECK(!dense_prequant_path_.empty());
      CHECK(std::filesystem::is_regular_file(
          std::filesystem::path(dense_prequant_path_) / "export_summary.json"));
      LOG(INFO) << "Native V4.1 preserves FP8 dense weights/scales; AOT="
                << dense_prequant_path_;
    }

    mhc_path_ = optional_path("XLLM_DSV41_MATE_MHC_DIR", true);
    sparse_path_ = optional_path("XLLM_DSV41_MATE_SPARSE_SO", false);
    draft_custom_allreduce_ =
        util::get_bool_env("XLLM_DSV41_DRAFT_CUSTOM_AR", false);
    CHECK(!draft_custom_allreduce_ ||
          util::get_bool_env("XLLM_MUSA_ENABLE_TP_CUSTOM_AR", true));
    gather_bf16_bits_ =
        util::get_bool_env("XLLM_DSV41_GATHER_BF16_BITS", false);
    direct_rope_table_ =
        util::get_bool_env("XLLM_DSV41_DIRECT_ROPE_TABLE", false);
    CHECK(!gather_bf16_bits_ ||
          (tp_size() == 8 && musa_custom_allreduce_enabled(tp_group_)))
        << "BF16 bit gather requires the initialized TP8 custom communicator";
    static_draft_ = util::get_bool_env("XLLM_DSV41_STATIC_DRAFT", false);
    full_draft_graph_ =
        util::get_bool_env("XLLM_DSV41_FULL_DRAFT_GRAPH", false);
    CHECK(!full_draft_graph_ ||
          (static_draft_ && (draft_custom_allreduce_ || dp_size() > 1)));
    markov_fp32_logits_ =
        util::get_bool_env("XLLM_DSV41_MARKOV_FP32_LOGITS", false);
    // W6H-3 (Codex R60): default fused small-row scatter ON (zero argsort/nonzero D2H syncs!)
    draft_small_commit_ =
        util::get_bool_env("XLLM_DSV41_DRAFT_SMALL_COMMIT", true);
  }

  void load_model(std::unique_ptr<ModelLoader> loader) override {
    CHECK(loader != nullptr && !model_);
    torch::DeviceGuard guard(device());
    torch::NoGradGuard no_grad;
    initialize_draft_collective_policy();
    DeepseekV41Checkpoint checkpoint(
        loader->get_state_dicts(),
        options_,
        tp_group_ == nullptr ? 0 : tp_group_->rank(),
        tp_size());
    const bool has_int4_mtp =
        checkpoint.has("mtp.0.ffn.experts.0.w1.weight_scale_inv");
    const bool has_fp4_mtp =
        checkpoint.has("mtp.0.ffn.experts.0.w1.scale");
    if (!expert_format_explicit_) {
      if (has_int4_mtp) {
        expert_format_ = layer::DeepseekV41ExpertFormat::W4AFP8_MT;
      } else if (has_fp4_mtp &&
                 (!fp4_mate_dir_.empty() || !fp4_m32_so_path_.empty())) {
        expert_format_ = layer::DeepseekV41ExpertFormat::NATIVE_FP4_MATE;
      }
    }
    CHECK_EQ(has_int4_mtp,
             expert_format_ == layer::DeepseekV41ExpertFormat::W4AFP8_MT)
        << "DSpark MTP checkpoint encoding mismatch with expert_format";
    std::vector<layer::DeepseekV41DecoderConfig> configs;
    std::vector<layer::DeepseekV41DecoderWeights> weights;
    configs.reserve(3);
    weights.reserve(3);
    for (int64_t index = 0; index < 3; ++index) {
      auto config = layer_config(index);
      weights.emplace_back(layer_weights(checkpoint, config));
      configs.emplace_back(std::move(config));
    }
    const std::string embedding = checkpoint.has("mtp.0.embed.weight")
                                      ? "mtp.0.embed.weight"
                                      : "embed.weight";
    const std::string head = checkpoint.has("mtp.2.head.weight")
                                 ? "mtp.2.head.weight"
                                 : "head.weight";
    const int64_t rotary = args_.qk_rope_head_dim();
    const int64_t rope_cap =
        util::get_int_env("XLLM_DSV41_ROPE_MAX_POS", 163840);
    const int64_t length =
        (rope_cap > 0)
            ? std::min<int64_t>(args_.max_position_embeddings(), rope_cap)
            : args_.max_position_embeddings();
    CHECK_GT(length, 0);
    const auto rope_options = options_.dtype(torch::kFloat32);
    const torch::Tensor exponents =
        torch::arange(0, rotary, 2, rope_options) / rotary;
    const torch::Tensor frequencies =
        torch::pow(args_.rope_theta(), -exponents);
    const torch::Tensor angles =
        torch::arange(length, rope_options).unsqueeze(1) *
        frequencies.unsqueeze(0);
    const torch::Tensor rope =
        torch::cat({torch::cos(angles), torch::sin(angles)}, 1).contiguous();
    model_ = std::make_unique<layer::DeepseekV41DraftModel>(
        std::move(configs),
        std::move(weights),
        checkpoint.copy(embedding, torch::kBFloat16, /*shard_dim=*/1),
        checkpoint.dense("mtp.0.main_proj"),
        checkpoint.copy("mtp.0.main_norm.weight", torch::kBFloat16),
        checkpoint.copy("mtp.2.norm.weight", torch::kBFloat16),
        checkpoint.copy(head, torch::kBFloat16, /*shard_dim=*/0),
        rope,
        tp_group_,
        draft_expert_reduction_group(),
        gather_bf16_bits_);
    markov_embed_ =
        checkpoint.copy("mtp.2.markov_head.embed.weight", torch::kBFloat16);
    markov_head_ =
        checkpoint.copy("mtp.2.markov_head.head.weight", torch::kBFloat16);
    CHECK_EQ(markov_embed_.sizes(),
             torch::IntArrayRef({args_.vocab_size(), args_.markov_rank()}));
    CHECK_EQ(markov_head_.sizes(), markov_embed_.sizes());
    if (tp_group_ != nullptr && tp_group_->world_size() > 1 &&
        markov_head_.size(0) % tp_group_->world_size() == 0) {
      const int64_t local_v = markov_head_.size(0) / tp_group_->world_size();
      markov_head_shard_ =
          markov_head_.narrow(0, tp_group_->rank() * local_v, local_v).contiguous();
      markov_vocab_offset_ = tp_group_->rank() * local_v;
      // Release full replicated [vocab, markov_rank] BF16 head (+64 MiB/rank);
      // hot paths use markov_head_shard_ and dspark_markov_bias() allgathers on demand.
      markov_head_ = torch::Tensor{};
      LOG_FIRST_N(INFO, 1) << "V41_MARKOV_HEAD_RELEASED_SHARD_ONLY local_v="
                           << local_v;
    }
    if (args_.enable_confidence_head()) {
      confidence_weight_ = checkpoint.copy("mtp.2.confidence_head.proj.weight",
                                           torch::kBFloat16);
      CHECK_EQ(
          confidence_weight_.sizes(),
          torch::IntArrayRef({1, args_.hidden_size() + args_.markov_rank()}));
    }
    if (static_draft_) {
      // W6T0_DSPARK_CAPTURE_BOUNDARY
      std::function<void()> cap_barrier;
      if (tp_group_ != nullptr && tp_group_->world_size() > 1) {
        ProcessGroup* pg = tp_group_;
        cap_barrier = [pg]() { xllm::musa_long_prefill_host_barrier(pg); };
      }
      draft_graph_ = std::make_unique<layer::DeepseekV41DraftGraph>(
          std::move(cap_barrier));
    }
    LOG(INFO)
        << "Native V4.1 DSpark checkpoint loaded:3 pure-SWA stages, experts="
        << args_.n_routed_experts() << ", topk=" << args_.num_experts_per_tok()
        << ", tp=" << tp_size() << ", ep=" << ep_size();
    LOG(INFO) << "Native V4.1 DSpark Markov BF16 GEMM, FP32 logits="
              << markov_fp32_logits_;
  }

  void precapture_graphs(std::vector<KVCache>& kv_caches,
                         int32_t num_speculative_tokens) override {
    if (!model_ || !draft_graph_ || !static_draft_ || !full_draft_graph_ ||
        dp_size() != 1 || kv_caches.empty()) {
      return;
    }
    const char* buckets_env = std::getenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS");
    if (buckets_env == nullptr || buckets_env[0] == '\0') {
      return;
    }
    auto parse_csv = [](const char* raw) {
      std::vector<int64_t> out;
      const char* p = raw;
      while (p != nullptr && *p != '\0') {
        while (*p == ',' || *p == ' ' || *p == '\t') ++p;
        if (*p == '\0') break;
        char* end = nullptr;
        const int64_t val = std::strtoll(p, &end, 10);
        if (end == p) break;
        if (val > 0) out.push_back(val);
        p = end;
      }
      return out;
    };
    const std::vector<int64_t> buckets = parse_csv(buckets_env);
    if (buckets.empty()) {
      return;
    }
    std::vector<int64_t> raw_caps;
    if (const char* caps_env = std::getenv("XLLM_DSV41_PRECAPTURE_DP1_CAPS");
        caps_env != nullptr && caps_env[0] != '\0') {
      raw_caps = parse_csv(caps_env);
    } else {
      raw_caps = {21504, 33792};
    }
    const int64_t swa_block_size =
        layer::deepseek_v41_cache_view(kv_caches.front().get_swa_cache())
            .size(1);
    struct DraftColBucket {
      int64_t cols = 0;
      bool has_cap_le_32768 = false;
    };
    std::vector<DraftColBucket> col_buckets;
    for (int64_t cap : raw_caps) {
      const int64_t raw_cols =
          std::max<int64_t>(1, (cap + swa_block_size - 1) / swa_block_size);
      const int64_t bcols =
          layer::DeepseekV41DraftGraph::bucket_table_cols(raw_cols);
      const bool short_cap = (cap <= 32768);
      auto it = std::find_if(
          col_buckets.begin(), col_buckets.end(),
          [bcols](const DraftColBucket& item) { return item.cols == bcols; });
      if (it == col_buckets.end()) {
        col_buckets.push_back(DraftColBucket{bcols, short_cap});
      } else if (short_cap) {
        it->has_cap_le_32768 = true;
      }
    }
    const int64_t per_req_q = num_speculative_tokens > 0
                                  ? static_cast<int64_t>(num_speculative_tokens)
                                  : args_.dspark_block_size();
    // W9E_DSPARK_PRECAP_SPEC: supports per_req_q<=12 & explicit "B:K,B:K" list
    if (per_req_q < 1 || per_req_q > 12) {
      return;
    }
    const bool b32_row128_guard_precap =
        layer::deepseek_v41_b32_row128_guard_enabled();
    static const bool w9z_41216_only_q6_precap =
        util::get_bool_env("XLLM_DSV41_W9Z_41216_ONLY_Q6", false);
    std::vector<std::pair<int64_t, int64_t>> pairs;
    if (const char* spec_env = std::getenv("XLLM_DSV41_W9_PRECAPTURE_SPEC");
        spec_env != nullptr && spec_env[0] != '\0') {
      const int64_t max_spec_b = b32_row128_guard_precap ? 32 : 16;
      const char* p = spec_env;
      while (*p) {
        while (*p == ',' || *p == ' ' || *p == '	') ++p;
        if (!*p) break;
        char* end1 = nullptr;
        int64_t b = std::strtoll(p, &end1, 10);
        if (end1 == p || *end1 != ':') break;
        char* end2 = nullptr;
        int64_t k = std::strtoll(end1 + 1, &end2, 10);
        if (end2 == end1 + 1) break;
        if (b >= 1 && b <= max_spec_b && k >= 1 && k <= 12 && b * k <= 128) {
          pairs.emplace_back(b, k);
        }
        p = end2;
      }
    }
    if (pairs.empty()) {
      for (int64_t b : buckets) {
        if (b >= 1 && b <= 16 && b * per_req_q <= 128) {
          pairs.emplace_back(b, per_req_q);
        }
      }
    }
    torch::NoGradGuard no_grad;
    torch::DeviceGuard guard(device());
    for (const auto& cb : col_buckets) {
      const int64_t cols = cb.cols;
      for (const auto& [b, qk] : pairs) {
        if (!layer::should_precapture_deepseek_v41_w9_draft_spec(
                b, qk, cb.has_cap_le_32768, b32_row128_guard_precap,
                w9z_41216_only_q6_precap)) {
          continue;
        }
        ModelInputParams params;
        params.execution_batch.num_reqs = static_cast<int32_t>(b);
        params.meta.num_sequences = static_cast<int32_t>(b);
        params.meta.is_graph_warmup = true;
        params.use_dflash_proposal_attention = true;
        params.attention.host.q_seq_lens.reserve(static_cast<size_t>(b) + 1);
        params.attention.host.kv_seq_lens.reserve(static_cast<size_t>(b) + 1);
        params.attention.host.q_seq_lens.push_back(0);
        params.attention.host.kv_seq_lens.push_back(0);
        for (int64_t r = 1; r <= b; ++r) {
          params.attention.host.q_seq_lens.push_back(
              static_cast<int32_t>(r * qk));
          params.attention.host.kv_seq_lens.push_back(
              static_cast<int32_t>(r * qk));
        }
        params.multi_block_tables.emplace_back(
            torch::zeros({b, cols}, torch::kInt32));
        static const bool fused_draft_markov_precap =
            util::get_bool_env("XLLM_DSV41_DRAFT_FUSED_MARKOV_GRAPH", true);
        static const bool local_greedy_draft_precap =
            util::get_bool_env("XLLM_DSV41_DRAFT_GREEDY_LOCAL_HEAD", true);
        if (fused_draft_markov_precap && local_greedy_draft_precap &&
            draft_custom_allreduce_ && markov_head_shard_.defined() &&
            tp_group_ != nullptr) {
          ModelSamplingInput dummy_sampling;
          dummy_sampling.parameters.all_greedy_sample = true;
          dummy_sampling.parameters.return_probs = false;
          dummy_sampling.return_confidence = false;
          params.sampling = std::move(dummy_sampling);
        }
        const torch::Tensor tokens =
            torch::zeros({b * qk}, options_.dtype(torch::kInt32));
        const torch::Tensor positions =
            torch::arange(0, qk, options_.dtype(torch::kInt32))
                .repeat({b});
        LOG(INFO) << "Pre-capturing DP1 DraftGraph bucket B=" << b
                  << " q=" << qk << " table_cols=" << cols
                  << " fused_markov=" << (params.sampling.has_value() ? 1 : 0);
        (void)forward(tokens, positions, kv_caches, params);
      }
      // Wave 3.5: Precapture non-greedy wide Markov tree DraftGraph variants (B=1,2->var3 Q=16; B=3,4->var4 Q=12)
      static const bool mk_ng_wide_precap =
          util::get_bool_env("XLLM_DSV41_MK_NG_WIDE_TREE", false);
      if (mk_ng_wide_precap && draft_custom_allreduce_ && markov_head_shard_.defined() && tp_group_ != nullptr) {
        for (int64_t b = 1; b <= 4; ++b) {
          const int32_t wvar = (b <= 2) ? 3 : 4;
          const int64_t qk = 5;
          ModelInputParams params;
          params.execution_batch.num_reqs = static_cast<int32_t>(b);
          params.meta.num_sequences = static_cast<int32_t>(b);
          params.meta.is_graph_warmup = true;
          params.use_dflash_proposal_attention = true;
          params.attention.host.q_seq_lens.push_back(0);
          params.attention.host.kv_seq_lens.push_back(0);
          for (int64_t r = 1; r <= b; ++r) {
            params.attention.host.q_seq_lens.push_back(static_cast<int32_t>(r * qk));
            params.attention.host.kv_seq_lens.push_back(static_cast<int32_t>(r * qk));
          }
          params.multi_block_tables.emplace_back(torch::zeros({b, cols}, torch::kInt32));
          ModelSamplingInput dummy_sampling;
          dummy_sampling.parameters.all_greedy_sample = true;
          dummy_sampling.parameters.return_probs = false;
          dummy_sampling.return_confidence = false;
          params.sampling = std::move(dummy_sampling);
          const torch::Tensor tokens = torch::zeros({b * qk}, options_.dtype(torch::kInt32));
          const torch::Tensor positions = torch::arange(0, qk, options_.dtype(torch::kInt32)).repeat({b});
          kernel::musa::v13_mk_dspark_wide_variant_tls() = wvar;
          (void)forward(tokens, positions, kv_caches, params);
          kernel::musa::v13_mk_dspark_wide_variant_tls() = 0;
        }
      }
    }
    // Wave 6D-2: Matching opt-in DraftGraph pre-capture for B=1,2 at clamped long table_cols {512, 896}.
    static const bool w6_precap_long_b12 =
        util::get_bool_env("XLLM_DSV41_W6_PRECAP_LONG_B12", false);
    if (w6_precap_long_b12 && per_req_q == 5) {
      static const bool fused_draft_markov_precap =
          util::get_bool_env("XLLM_DSV41_DRAFT_FUSED_MARKOV_GRAPH", true);
      static const bool local_greedy_draft_precap =
          util::get_bool_env("XLLM_DSV41_DRAFT_GREEDY_LOCAL_HEAD", true);
      for (int64_t cols : {int64_t{512}, int64_t{896}}) {
        if (std::any_of(col_buckets.begin(), col_buckets.end(),
                        [cols](const DraftColBucket& item) {
                          return item.cols == cols;
                        })) {
          continue;
        }
        for (int64_t b : {int64_t{1}, int64_t{2}}) {
          ModelInputParams params;
          params.execution_batch.num_reqs = static_cast<int32_t>(b);
          params.meta.num_sequences = static_cast<int32_t>(b);
          params.meta.is_graph_warmup = true;
          params.use_dflash_proposal_attention = true;
          params.attention.host.q_seq_lens.reserve(static_cast<size_t>(b) + 1);
          params.attention.host.kv_seq_lens.reserve(static_cast<size_t>(b) + 1);
          params.attention.host.q_seq_lens.push_back(0);
          params.attention.host.kv_seq_lens.push_back(0);
          for (int64_t r = 1; r <= b; ++r) {
            params.attention.host.q_seq_lens.push_back(
                static_cast<int32_t>(r * per_req_q));
            params.attention.host.kv_seq_lens.push_back(
                static_cast<int32_t>(r * per_req_q));
          }
          params.multi_block_tables.emplace_back(
              torch::zeros({b, cols}, torch::kInt32));
          if (fused_draft_markov_precap && local_greedy_draft_precap &&
              draft_custom_allreduce_ && markov_head_shard_.defined() &&
              tp_group_ != nullptr) {
            ModelSamplingInput dummy_sampling;
            dummy_sampling.parameters.all_greedy_sample = true;
            dummy_sampling.parameters.return_probs = false;
            dummy_sampling.return_confidence = false;
            params.sampling = std::move(dummy_sampling);
          }
          const torch::Tensor tokens =
              torch::zeros({b * per_req_q}, options_.dtype(torch::kInt32));
          const torch::Tensor positions =
              torch::arange(0, per_req_q, options_.dtype(torch::kInt32))
                  .repeat({b});
          LOG(INFO) << "V41_W6D_PRECAP_LONG_B12 DraftGraph B=" << b
                    << " q=" << per_req_q << " table_cols=" << cols
                    << " fused_markov=" << (params.sampling.has_value() ? 1 : 0);
          (void)forward(tokens, positions, kv_caches, params);
        }
      }
    }
  }

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions_in,
                      std::vector<KVCache>& caches,
                      const ModelInputParams& params) override {
    CHECK(model_);
    const torch::Tensor positions =
        (positions_in.defined() && positions_in.scalar_type() != torch::kInt64)
            ? positions_in.to(torch::kInt64)
            : positions_in;
    const int64_t requests = params.execution_batch.num_reqs;
    const bool idle_dp_shard = dp_size() > 1 && requests == 0;
    const int64_t max_requests = dp_size() > 1 ? 8 : 64;
    CHECK(idle_dp_shard || (requests >= 1 && requests <= max_requests))
        << "Native V4.1 draft supports B=1.." << max_requests
        << " per DP rank, got " << requests;
    CHECK(!params.enable_graph);
    CHECK(params.use_dflash_proposal_attention);
    int64_t per_req_q = tokens.numel();
    std::vector<int64_t> prev_contexts;
    if (idle_dp_shard) {
      per_req_q = tokens.numel();
      prev_contexts = {0};
    } else if (requests == 1) {
      const std::optional<int64_t> q = layer::parse_deepseek_v41_c1_length(
          params.attention.host.q_seq_lens);
      const std::optional<int64_t> kv = layer::parse_deepseek_v41_c1_length(
          params.attention.host.kv_seq_lens);
      CHECK(q.has_value() && kv.has_value());
      CHECK_EQ(q.value(), tokens.numel());
      CHECK_GE(kv.value(), q.value());
      per_req_q = q.value();
      prev_contexts = {kv.value() - q.value()};
    } else {
      auto parsed = layer::parse_deepseek_v41_uniform_batch(
          params.attention.host.q_seq_lens,
          params.attention.host.kv_seq_lens,
          requests,
          tokens.numel());
      CHECK(parsed.has_value())
          << "Native V4.1 batched draft requires uniform q<=6 per request";
      per_req_q = parsed->first;
      prev_contexts.reserve(requests);
      for (int64_t kv : parsed->second) {
        prev_contexts.emplace_back(kv - per_req_q);
      }
    }
    // The runtime builds proposal inputs from target inputs. V4.1 target
    // tables can be [SWA,KV] or [SWA,C1,C2], while a projected draft input
    // can carry just [SWA]. This pure-SWA drafter consumes only that same
    // leading table; compressed target tables remain target-owned and are
    // never modified.
    const int64_t table_count =
        static_cast<int64_t>(params.multi_block_tables.size());
    CHECK(idle_dp_shard || (table_count >= 1 && table_count <= 3))
        << "Native V4.1 draft expects [SWA], [SWA,KV], or [SWA,C1,C2] tables, "
           "got "
        << table_count;
    if (!idle_dp_shard) {
      CHECK_EQ(params.multi_block_tables[0].dim(), 2);
      CHECK_EQ(params.multi_block_tables[0].size(0), requests);
    }
    torch::DeviceGuard guard(device());
    std::optional<MusaModelComputeStream> stream;
    if (util::get_bool_env("XLLM_DSV41_MODEL_NONDEFAULT_STREAM", false)) {
      stream.emplace(device());
    }
    torch::Tensor active_table =
        idle_dp_shard
            ? torch::zeros({1, 1}, options_.dtype(torch::kInt32))
            : params.multi_block_tables[0].to(device(), /*non_blocking=*/true);
    const int64_t orig_tokens_numel = tokens.numel();
    static const bool vlm_prof_dr = (std::getenv("XLLM_VLM_STAGE_PROFILE") != nullptr && std::getenv("XLLM_VLM_STAGE_PROFILE")[0] == '1');
    const bool do_prof_dr = vlm_prof_dr && tp_group_ != nullptr && tp_group_->rank() == 0;
    auto dr_now_ms = []() -> double {
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double d_t0 = do_prof_dr ? dr_now_ms() : 0.0;
    torch::Tensor active_tokens = tokens;
    torch::Tensor active_positions = positions;
    std::vector<int64_t> active_prev_contexts = prev_contexts;
    bool dp_padded = false;
    std::vector<int32_t> dp_token_nums;
    bool dp_uniform_rows = false;
    std::optional<layer::DeepseekV41DpStepGuard> dp_guard;
    bool dp_all_can_graph = false;
    bool dp_any_needs_capture = false;
    if (dp_size() > 1) {
      // AllGather {requests, per_req_q, actual_tokens, is_idle} (128 B).
      // When all active ranks share uniform active_q <= 6 and max_B <= 4,
      // pad any rank with fewer requests up to max_B (onto reserved block 0)
      // so C1-C32 stay dp_uniform_rows=true for lockstep Draft Graph + IPC AR.
      const torch::Tensor local_meta = torch::tensor(
          {static_cast<int32_t>(requests),
           static_cast<int32_t>(per_req_q),
           static_cast<int32_t>(tokens.numel()),
           static_cast<int32_t>(idle_dp_shard ? 1 : 0)},
          options_.dtype(torch::kInt32));
      const torch::Tensor all_meta =
          dp_group_->allgather_base_sync(local_meta)
              .to(torch::kCPU)
              .contiguous();
      const int32_t* ptr = all_meta.data_ptr<int32_t>();
      dp_token_nums.resize(dp_size());
      int32_t active_q = -1;
      int32_t max_b = 0;
      bool active_uniform_q = true;
      for (int64_t r = 0; r < dp_size(); ++r) {
        const int32_t r_reqs = ptr[r * 4];
        const int32_t r_q = ptr[r * 4 + 1];
        const int32_t r_toks = ptr[r * 4 + 2];
        const bool r_idle = ptr[r * 4 + 3] != 0;
        dp_token_nums[r] = r_toks;
        if (!r_idle) {
          max_b = std::max(max_b, r_reqs);
          if (active_q < 0) {
            active_q = r_q;
          } else if (active_q != r_q) {
            active_uniform_q = false;
          }
        }
      }
      const bool pad_to_max_b =
          active_uniform_q && active_q >= 1 && active_q <= 8 && max_b >= 1 &&
          max_b <= 64 && (active_q > 1 || max_b > 1);
      if (pad_to_max_b) {
        const int32_t target_toks = max_b * active_q;
        for (int64_t r = 0; r < dp_size(); ++r) {
          dp_token_nums[r] = target_toks;
        }
        if (idle_dp_shard) {
          active_tokens = torch::zeros({target_toks}, tokens.options());
          active_positions =
              torch::arange(0, active_q, positions.options()).repeat({max_b});
          active_table = torch::zeros({max_b, 1}, options_.dtype(torch::kInt32));
          active_prev_contexts.assign(max_b, 0);
          dp_padded = (orig_tokens_numel != target_toks);
        } else if (requests < max_b) {
          const int64_t pad_b = max_b - requests;
          const int64_t pad_toks = pad_b * active_q;
          active_tokens = torch::cat(
              {tokens, torch::zeros({pad_toks}, tokens.options())}, 0);
          active_positions = torch::cat(
              {positions,
               torch::arange(0, active_q, positions.options()).repeat({pad_b})},
              0);
          active_table = torch::cat(
              {active_table,
               torch::zeros({pad_b, active_table.size(1)},
                            active_table.options())},
              0);
          active_prev_contexts.insert(active_prev_contexts.end(), pad_b, 0);
          dp_padded = true;
        }
      }
      dp_uniform_rows =
          active_tokens.numel() > 0 &&
          std::all_of(dp_token_nums.begin(),
                      dp_token_nums.end(),
                      [&](int32_t n) { return n == active_tokens.numel(); });
      dp_guard.emplace(layer::DeepseekV41DpStepContext{
          &parallel_args_, &dp_token_nums, dp_uniform_rows});
      if (static_draft_) {
        const bool eligible = dp_uniform_rows && active_tokens.numel() <= 384;
        const bool captured =
            eligible && full_draft_graph_ &&
            draft_graph_->has_captured(active_tokens, active_table);
        const torch::Tensor vote = torch::tensor(
            {static_cast<int32_t>(eligible), static_cast<int32_t>(captured)},
            options_.dtype(torch::kInt32));
        const torch::Tensor peers =
            dp_group_->allgather_base_sync(vote).to(torch::kCPU).contiguous();
        const int32_t* p = peers.data_ptr<int32_t>();
        dp_all_can_graph = true;
        dp_any_needs_capture = false;
        for (int64_t r = 0; r < dp_size(); ++r) {
          dp_all_can_graph &= (p[r * 2] != 0);
          dp_any_needs_capture |= (p[r * 2 + 1] == 0);
        }
      }
    } else if (static_draft_ &&
               util::get_bool_env("XLLM_DSV41_DP1_GRAPH_BUCKET_PAD", true) &&
               // W8A_DSPARK_PAD_Q8
               requests >= 2 &&
               requests <= (layer::deepseek_v41_b32_row128_guard_enabled() ? 32 : 16) &&
               per_req_q >= 1 &&
               per_req_q <= 16) {  // W8X2_Q16_DSP
      // Snap DP1 draft batch size up to {2, 4, 8, 12, 16} (plus {20, 24, 28, 32}
      // under XLLM_DSV41_B32_ROW128_GUARD=1 with target_b * per_req_q <= 128)
      // onto reserved block 0 to match DecodeGraph buckets and avoid capture storms.
      const bool pad_decode_pow2 =
          util::get_bool_env("XLLM_DSV41_PAD_DECODE_POW2", true);
      static const bool w7a_hybrid =
          util::get_bool_env("XLLM_DSV41_W7A_HYBRID_BUCKET_PAD", false);
      static const std::vector<int64_t> w7h_dr_buckets = []() {
        std::vector<int64_t> out;
        const char* p = std::getenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS");
        while (p != nullptr && *p != '\0') {
          while (*p == ',' || *p == ' ' || *p == '\t') ++p;
          if (*p == '\0') break;
          char* end = nullptr;
          const int64_t val = std::strtoll(p, &end, 10);
          if (end == p) break;
          if (val > 0) out.push_back(val);
          p = end;
        }
        if (out.empty()) {
          out = {1, 2, 3, 4, 8, 12, 16};
        } else {
          std::sort(out.begin(), out.end());
          out.erase(std::unique(out.begin(), out.end()), out.end());
        }
        return out;
      }();
      const bool b32_row128_guard_pad =
          layer::deepseek_v41_b32_row128_guard_enabled();
      const int64_t target_b = layer::resolve_deepseek_v41_dp1_bucket_target_b(
          requests, per_req_q, pad_decode_pow2, w7a_hybrid, w7h_dr_buckets,
          b32_row128_guard_pad, /*unguarded_max_pad_rows=*/128,
          /*allow_pow2_b32_when_unguarded=*/false);
      if (target_b > requests) {
        const int64_t pad_b = target_b - requests;
        const int64_t pad_toks = pad_b * per_req_q;
        active_tokens = torch::cat(
            {tokens, torch::zeros({pad_toks}, tokens.options())}, 0);
        active_positions = torch::cat(
            {positions,
             torch::arange(0, per_req_q, positions.options()).repeat({pad_b})},
            0);
        active_table = torch::cat(
            {active_table,
             torch::zeros({pad_b, active_table.size(1)},
                          active_table.options())},
            0);
        active_prev_contexts.insert(active_prev_contexts.end(), pad_b, 0);
        dp_padded = true;
        if (b32_row128_guard_pad && requests > 16) {
          const uint32_t b_idx = static_cast<uint32_t>(
              target_b <= 20 ? 0 : (target_b <= 24 ? 1 : (target_b <= 28 ? 2 : 3)));
          static std::atomic<uint32_t> b32_draft_pad_logged_mask{0};
          if ((b32_draft_pad_logged_mask.fetch_or(1u << b_idx, std::memory_order_relaxed) &
               (1u << b_idx)) == 0) {
            LOG(INFO) << "V41_PR18_DRAFT_BUCKET_B32_PAD reqs=" << requests
                      << " target_b=" << target_b << " q=" << per_req_q
                      << " rows=" << (target_b * per_req_q);
          }
        }
      }
    }
    torch::Tensor hidden;
    const int64_t dp1_row_limit = layer::deepseek_v41_dp1_row_limit(
        layer::deepseek_v41_b32_row128_guard_enabled());
    const int64_t max_chunk_reqs = std::max<int64_t>(
        1, std::min<int64_t>(64, dp1_row_limit / std::max<int64_t>(1, per_req_q)));
    const bool chunk_dp1 =
        dp_size() == 1 &&
        (requests > max_chunk_reqs || active_tokens.numel() > dp1_row_limit);
    auto run_fn = [this](const layer::DeepseekV41DraftInputs& input) {
      return model_->forward_batched(
          input.tokens,
          input.positions,
          input.caches,
          input.table,
          std::vector<int64_t>(input.table.size(0), 0),
          input.previous_context);
    };
    static const bool graph_only_pow2 =
        util::get_bool_env("XLLM_DSV41_GRAPH_ONLY_POW2", false);
    // W7H_3B_DRAFT_CAP_GUARD: Avoid OOM from dynamic draft graph capture on rare >32K outlier contexts.
    static const int64_t w7h_dr_dyn_cap_max =
        util::get_int_env("XLLM_DSV41_W7H_DYNAMIC_CAPTURE_MAX_CAP", 32768);
    const int64_t w7h_dr_max_cols =
        w7h_dr_dyn_cap_max > 0
            ? layer::DeepseekV41DraftGraph::bucket_table_cols((w7h_dr_dyn_cap_max + 127) / 128)
            : 0;
    auto can_use_dp1_draft_graph = [&](const torch::Tensor& tok,
                                       const torch::Tensor& tbl,
                                       int64_t n_reqs) -> bool {
      const bool bs_ok = !graph_only_pow2 || ((n_reqs & (n_reqs - 1)) == 0);
      const bool cap_ok =
          (w7h_dr_max_cols <= 0) ||
          (layer::DeepseekV41DraftGraph::bucket_table_cols(tbl.size(1)) <= w7h_dr_max_cols) ||
          draft_graph_->has_captured(tok, tbl);
      return static_draft_ && tok.numel() <= dp1_row_limit && bs_ok && cap_ok;
    };
    const int64_t draft_reqs = active_table.size(0);
    if (chunk_dp1) {
      CHECK_LE(per_req_q, 128)
          << "Native V4.1 draft single-request query exceeds 96: " << per_req_q;
      std::vector<torch::Tensor> swa_cache_views = swa_caches(caches);
      torch::Tensor hidden_out;
      for (int64_t req_start = 0; req_start < requests;
           req_start += max_chunk_reqs) {
        const int64_t chunk_reqs =
            std::min(max_chunk_reqs, requests - req_start);
        const int64_t tok_start = req_start * per_req_q;
        const int64_t chunk_toks = chunk_reqs * per_req_q;
        const torch::Tensor chunk_tokens =
            active_tokens.narrow(0, tok_start, chunk_toks).contiguous();
        const torch::Tensor chunk_positions =
            active_positions.narrow(0, tok_start, chunk_toks).contiguous();
        const torch::Tensor chunk_table =
            active_table.narrow(0, req_start, chunk_reqs).contiguous();
        std::vector<int64_t> chunk_prev(
            active_prev_contexts.begin() + req_start,
            active_prev_contexts.begin() + req_start + chunk_reqs);
        torch::Tensor chunk_hidden;
        if (can_use_dp1_draft_graph(chunk_tokens, chunk_table, chunk_reqs)) {
          chunk_hidden = draft_graph_->run(chunk_tokens,
                                           chunk_positions,
                                           swa_cache_views,
                                           chunk_table,
                                           chunk_prev,
                                           full_draft_graph_,
                                           run_fn);
        } else {
          chunk_hidden = model_->forward_batched(chunk_tokens,
                                                 chunk_positions,
                                                 swa_cache_views,
                                                 chunk_table,
                                                 chunk_prev);
        }
        if (!hidden_out.defined()) {
          hidden_out = torch::empty(
              {orig_tokens_numel, chunk_hidden.size(1)}, chunk_hidden.options());
        }
        hidden_out.narrow(0, tok_start, chunk_toks).copy_(chunk_hidden);
      }
      hidden = std::move(hidden_out);
    } else {
      const bool use_draft_graph =
          dp_size() > 1
              ? dp_all_can_graph
              : can_use_dp1_draft_graph(active_tokens, active_table, draft_reqs);
      static const bool fused_draft_markov_graph =
          util::get_bool_env("XLLM_DSV41_DRAFT_FUSED_MARKOV_GRAPH", true);
      static const bool local_greedy_draft_top =
          util::get_bool_env("XLLM_DSV41_DRAFT_GREEDY_LOCAL_HEAD", true);
      // W7H_1_PADDED_FUSED_DRAFT_MARKOV: Keep single fused Draft+Markov graph active even when dp_padded!
      const int64_t active_reqs =
          (per_req_q > 0 && (active_tokens.numel() % per_req_q) == 0)
              ? (active_tokens.numel() / per_req_q)
              : 0;
      const bool do_fused_draft_markov =
          fused_draft_markov_graph && local_greedy_draft_top &&
          dp_size() == 1 && use_draft_graph && full_draft_graph_ &&
          draft_custom_allreduce_ && !idle_dp_shard &&
          markov_head_shard_.defined() && tp_group_ != nullptr &&
          params.sampling.has_value() &&
          params.sampling->parameters.all_greedy_sample &&
          !params.sampling->parameters.return_probs &&
          !params.sampling->return_confidence &&
          requests > 0 && per_req_q > 0 && active_reqs >= requests &&
          active_tokens.numel() == active_reqs * per_req_q;
      if (do_fused_draft_markov) {
        const int64_t world = tp_group_->world_size();
        // W8X_ADAPTIVE_K3_AND_GATED_K9
        static const bool w8o_tree_2b_ext =
            util::get_bool_env("XLLM_DSV41_W8O_TREE_2B", false);
        static const int64_t w8w_chained_k_ext = []() {
          const char* e = std::getenv("XLLM_DSV41_W8W_CHAINED_K");
          return (e && e[0]) ? std::stoll(e) : int64_t{0};
        }();
        static const int64_t w8x_k3_min_b = []() {
          const char* e = std::getenv("XLLM_DSV41_W8X_K3_MIN_B");
          return (e && e[0]) ? std::stoll(e) : int64_t{0};
        }();
        static const int64_t w8x_gated_k9_max_b = []() {
          const char* e = std::getenv("XLLM_DSV41_W8X_GATED_K9_MAX_B");
          return (e && e[0]) ? std::stoll(e) : int64_t{0};
        }();
        static const int64_t w9_gated_k7_max_b = []() {
          const char* e = std::getenv("XLLM_DSV41_W9_GATED_K7_MAX_B");
          return (e && e[0]) ? std::stoll(e) : int64_t{0};
        }();
        static const int64_t w8x_gate_margin_milli = []() {
          const char* e = std::getenv("XLLM_DSV41_W8X_GATE_MARGIN_MILLI");
          return (e && e[0]) ? std::stoll(e) : int64_t{2500};
        }();
        static const int64_t w8x_gate_mode = []() {
          const char* e = std::getenv("XLLM_DSV41_W8X_GATE_MODE");
          return (e && e[0]) ? std::stoll(e) : int64_t{0};
        }();
        const int64_t w9_gated_max_b = std::max(w8x_gated_k9_max_b, w9_gated_k7_max_b);
        const bool b32_row128_guard_w8x =
            layer::deepseek_v41_b32_row128_guard_enabled();
        const bool do_w8x_k3 =
            !b32_row128_guard_w8x &&
            !w8o_tree_2b_ext && w8w_chained_k_ext == 0 && w8x_k3_min_b > 0 &&
            per_req_q == 5 && active_reqs >= w8x_k3_min_b;
        static const bool w9m_hybrid_tree_gated =
            util::get_bool_env("XLLM_DSV41_W9M_HYBRID_TREE_GATED", false);
        const bool do_w8x_gated_k9 =
            !w8o_tree_2b_ext && w8w_chained_k_ext == 0 && !do_w8x_k3 &&
            w9_gated_max_b > 0 && per_req_q == 5 &&
            active_reqs <= w9_gated_max_b && (active_reqs * 10 <= 128);
        const bool do_w9m_hybrid =
            w9m_hybrid_tree_gated && w8o_tree_2b_ext && w8w_chained_k_ext == 0 &&
            w9_gated_max_b > 0 && per_req_q == 5 &&
            active_reqs <= w9_gated_max_b && (active_reqs * 10 <= 128);
        const int64_t w9_p2_extra =
            (active_reqs <= w8x_gated_k9_max_b) ? int64_t{4} : int64_t{2};
        const int32_t mk_wide_var = kernel::musa::v13_mk_dspark_wide_variant_tls();
        const bool do_mk_wide =
            (mk_wide_var == 3 || mk_wide_var == 4) && per_req_q == 5 &&
            active_reqs >= 1 && active_reqs <= 4;
        auto fused_fn = [&](const layer::DeepseekV41DraftInputs& graph_in) {
          if (do_mk_wide) {
            torch::Tensor h = model_->forward_batched(
                graph_in.tokens, graph_in.positions, graph_in.caches,
                graph_in.table, active_prev_contexts, graph_in.previous_context);
            const bool is_q16 = (mk_wide_var == 3);
            const int64_t out_cols = is_q16 ? int64_t{15} : int64_t{11};
            torch::Tensor prev_root = graph_in.tokens.view({active_reqs, per_req_q})
                                          .select(1, 0).clone();
            torch::Tensor out_ids = torch::empty(
                {active_reqs, out_cols},
                torch::TensorOptions().dtype(torch::kInt64).device(h.device()));
            torch::Tensor packed4 = torch::empty(
                {active_reqs, 8},
                torch::TensorOptions().dtype(torch::kInt32).device(h.device()));
            torch::Tensor packed1 = torch::empty(
                {active_reqs, 4},
                torch::TensorOptions().dtype(torch::kInt32).device(h.device()));
            torch::Tensor top4_d0 = torch::empty(
                {active_reqs, 4},
                torch::TensorOptions().dtype(torch::kInt64).device(h.device()));
            torch::Tensor top4_d1 = torch::empty(
                {active_reqs, 4},
                torch::TensorOptions().dtype(torch::kInt64).device(h.device()));
            const torch::Tensor local_logits =
                model_->logits_local(h).view({active_reqs, per_req_q, -1});
            auto run_top4 = [&](int64_t k_idx, const torch::Tensor& pv, torch::Tensor& dst4) {
              kernel::musa::v13_mk_dspark_markov_local_pack_top4(
                  local_logits.select(1, k_idx), pv, markov_embed_,
                  markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                  packed4);
              torch::Tensor g;
              if (auto cag = xllm::musa_allgather_custom(tp_group_, packed4)) {
                g = cag->view({world, active_reqs, 8});
              } else {
                g = tp_group_->allgather_base_sync(packed4).view({world, active_reqs, 8});
              }
              kernel::musa::v13_mk_dspark_reduce_tp_top4_packed(g, dst4);
            };
            auto run_arg1 = [&](int64_t k_idx, torch::Tensor& pv, int64_t dst_col) {
              kernel::musa::v13_dspark_markov_local_pack_argmax(
                  local_logits.select(1, k_idx), pv, markov_embed_,
                  markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                  packed1);
              if (!xllm::musa_allgather_argmax_custom(
                      tp_group_, packed1, pv, out_ids, dst_col)) {
                torch::Tensor g;
                if (auto cag = xllm::musa_allgather_custom(tp_group_, packed1)) {
                  g = cag->view({world, active_reqs, 4});
                } else {
                  g = tp_group_->allgather_base_sync(packed1).view({world, active_reqs, 4});
                }
                kernel::musa::v13_dspark_reduce_tp_argmax_packed(g, pv, out_ids, dst_col);
              }
            };
            // k=0: top4 from root -> a0(0), b0(5), c0(7), [d0(9)]
            run_top4(0, prev_root, top4_d0);
            torch::Tensor p_a0 = top4_d0.select(1, 0).contiguous();
            torch::Tensor p_b0 = top4_d0.select(1, 1).contiguous();
            torch::Tensor p_c0 = top4_d0.select(1, 2).contiguous();
            out_ids.select(1, 0).copy_(p_a0);
            out_ids.select(1, 5).copy_(p_b0);
            out_ids.select(1, 7).copy_(p_c0);
            torch::Tensor p_d0;
            if (is_q16) {
              p_d0 = top4_d0.select(1, 3).contiguous();
              out_ids.select(1, 9).copy_(p_d0);
            }
            // k=1 from a0: top4 -> a1(1), a1b(9 or 11), [a1c(13)]
            run_top4(1, p_a0, top4_d1);
            torch::Tensor p_main = top4_d1.select(1, 0).contiguous();
            torch::Tensor p_a1b = top4_d1.select(1, 1).contiguous();
            out_ids.select(1, 1).copy_(p_main);
            const int64_t a1b_col = is_q16 ? 11 : 9;
            out_ids.select(1, a1b_col).copy_(p_a1b);
            torch::Tensor p_a1c;
            if (is_q16) {
              p_a1c = top4_d1.select(1, 2).contiguous();
              out_ids.select(1, 13).copy_(p_a1c);
            }
            // Main chain k=2,3,4 -> a2(2), a3(3), a4(4)
            run_arg1(2, p_main, 2);
            run_arg1(3, p_main, 3);
            run_arg1(4, p_main, 4);
            // Depth-0 continuations (k=1): b1(6), c1(8), [d1(10)]
            run_arg1(1, p_b0, 6);
            run_arg1(1, p_c0, 8);
            if (is_q16) {
              run_arg1(1, p_d0, 10);
            }
            // Depth-1 continuations (k=2): a1b1(10 or 12), [a1c1(14)]
            run_arg1(2, p_a1b, a1b_col + 1);
            if (is_q16) {
              run_arg1(2, p_a1c, 14);
            }
            LOG_FIRST_N(INFO, 4) << "V41_MK_NG_WIDE_DRAFT_ACTIVE B=" << active_reqs
                                 << " out_cols=" << out_cols << " var=" << mk_wide_var;
            return out_ids;
          }
          static const bool mk_deep_prof_dr =
              util::get_bool_env("XLLM_V41_MK_DEEP_PROF", false);
          static int mk_dr_prof_cnt = 0;
          const auto dr_cur_s = c10::musa::getCurrentMUSAStream(graph_in.tokens.get_device());
          musaStreamCaptureStatus dr_cap_st = musaStreamCaptureStatusNone;
          const bool do_dr_prof = mk_deep_prof_dr &&
              (tp_group_ == nullptr || tp_group_->rank() == 0) &&
              mk_dr_prof_cnt < 20 &&
              (musaStreamIsCapturing(dr_cur_s.stream(), &dr_cap_st) == musaSuccess &&
               dr_cap_st == musaStreamCaptureStatusNone);
          auto dr_now_us = []() -> double {
            return std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
          };
          double dr_t0 = 0.0, dr_t1 = 0.0, dr_t2 = 0.0;
          if (do_dr_prof) { dr_cur_s.synchronize(); dr_t0 = dr_now_us(); }
          torch::Tensor h = model_->forward_batched(
              graph_in.tokens, graph_in.positions, graph_in.caches,
              graph_in.table, active_prev_contexts, graph_in.previous_context);
          if (do_dr_prof) { dr_cur_s.synchronize(); dr_t1 = dr_now_us(); }
          // W8R_DSPARK_TREE_2B_8COL_GRAPH: emit [active_reqs, 8] = [a0..a4, b0, b1, low_conf]
          static const bool w8o_tree_2b =
              util::get_bool_env("XLLM_DSV41_W8O_TREE_2B", false);
          static const float w8r_conf_margin_base = []() {
            const char* e = std::getenv("XLLM_DSV41_W8R_CONF_MARGIN");
            return (e && e[0]) ? std::strtof(e, nullptr) : 3.5f;
          }();
          static const float w8r_conf_margin_q6 = []() {
            const char* e = std::getenv("XLLM_DSV41_W8R_CONF_MARGIN_Q6");
            return (e && e[0]) ? std::strtof(e, nullptr) : -1.0f;
          }();
          static const int64_t w9s_q8_max_b_g = []() {
            const char* e = std::getenv("XLLM_DSV41_W8R_Q8_MAX_B");
            return (e && e[0]) ? std::stoll(e) : int64_t{4};
          }();
          const float w8r_conf_margin =
              (w8r_conf_margin_q6 >= 0.0f && active_reqs > w9s_q8_max_b_g)
                  ? w8r_conf_margin_q6
                  : w8r_conf_margin_base;
          // W8W_CHAINED_DSPARK_GRAPH + W9Q_HYBRID_CHAINED_TREE:
          static const int64_t w8w_chained_k = []() {
            const char* e = std::getenv("XLLM_DSV41_W8W_CHAINED_K");
            return (e && e[0]) ? std::stoll(e) : int64_t{0};
          }();
          static const int64_t w9q_chained_min_b = []() {
            const char* e = std::getenv("XLLM_DSV41_W9Q_CHAINED_MIN_B");
            return (e && e[0]) ? std::stoll(e) : int64_t{1};
          }();
          static const int64_t w8w_chained_max_b = []() {
            const char* e = std::getenv("XLLM_DSV41_W8W_CHAINED_MAX_B");
            return (e && e[0]) ? std::stoll(e) : int64_t{4};
          }();
          const bool b32_row128_guard_chained =
              layer::deepseek_v41_b32_row128_guard_enabled();
          const bool do_chained =
              !b32_row128_guard_chained &&
              w8w_chained_k > 5 && w8w_chained_k <= 10 && per_req_q == 5 &&
              active_reqs >= w9q_chained_min_b && active_reqs <= w8w_chained_max_b;
          // W9R_TREE3B_Q10_DRAFT_GRAPH
          static const bool w9r_tree3b_en =
              util::get_bool_env("XLLM_DSV41_W9R_TREE3B_Q10", false);
          static const int64_t w9r_q10_min_b = []() {
            const char* e = std::getenv("XLLM_DSV41_W9R_Q10_MIN_B");
            return (e && e[0]) ? std::stoll(e) : int64_t{1};
          }();
          static const int64_t w9r_q10_max_b = []() {
            const char* e = std::getenv("XLLM_DSV41_W9R_Q10_MAX_B");
            return (e && e[0]) ? std::stoll(e) : int64_t{4};
          }();
          static const int64_t w9y_hyb_q8_max_b = []() {
            const char* e = std::getenv("XLLM_DSV41_W9Y_HYBRID_Q8_MAX_B");
            return (e && e[0]) ? std::stoll(e) : int64_t{0};
          }();
          static const float w9y_chain_ratio = []() {
            const char* e = std::getenv("XLLM_DSV41_W9Y_CHAIN_RATIO");
            return (e && e[0]) ? std::strtof(e, nullptr) : 1.2f;
          }();
          static const int64_t w10a_hyb_q10_max_b = []() {
            const char* e = std::getenv("XLLM_DSV41_W10A_HYBRID_Q10_MAX_B");
            return (e && e[0]) ? std::stoll(e) : int64_t{0};
          }();
          static const float w10a_q10_chain_ratio = []() {
            const char* e = std::getenv("XLLM_DSV41_W10A_Q10_CHAIN_RATIO");
            return (e && e[0]) ? std::strtof(e, nullptr) : 1.5f;
          }();
          const bool do_tree_2b = w8o_tree_2b && !do_chained && per_req_q == 5;
          const bool do_w10a_hybrid_q10 = do_tree_2b && !do_w9m_hybrid &&
              w10a_hyb_q10_max_b > 0 && active_reqs <= w10a_hyb_q10_max_b &&
              (active_reqs * 10 <= 128);
          const bool force_ng_t3b_q10 = (mk_wide_var == 6 && per_req_q == 5 && active_reqs <= 4);
          const bool force_ng_w10e_q10 = (mk_wide_var == 7 && per_req_q == 7 && active_reqs <= 4);
          const bool do_tree_3b = (force_ng_t3b_q10 && w8o_tree_2b && !do_chained) ||
              (do_tree_2b && !do_w10a_hybrid_q10 && !do_w9m_hybrid && w9r_tree3b_en &&
               active_reqs >= w9r_q10_min_b && active_reqs <= w9r_q10_max_b);
          static const int64_t w10d_lin_q7_max_b = []() {
            const char* e = std::getenv("XLLM_DSV41_W10D_1PASS_LINEAR_Q7_MAX_B");
            return (e && e[0]) ? std::stoll(e) : int64_t{0};
          }();
          static const int64_t w10d_lin_q9_max_b = []() {
            const char* e = std::getenv("XLLM_DSV41_W10D_1PASS_LINEAR_Q9_MAX_B");
            return (e && e[0]) ? std::stoll(e) : int64_t{0};
          }();
          static const int64_t w10d_lin_q5_min_b = []() {
            const char* e = std::getenv("XLLM_DSV41_W10D_1PASS_LINEAR_Q5_MIN_B");
            return (e && e[0]) ? std::stoll(e) : int64_t{0};
          }();
          // W10E_DRAFT_TREE2L
          static const bool w10e_tree_2l_en =
              util::get_bool_env("XLLM_DSV41_W10E_TREE_2L", false);
          static const int64_t w10e_tree_2l_min_b = []() {
            const char* e = std::getenv("XLLM_DSV41_W10E_TREE_2L_MIN_B");
            return (e && e[0]) ? std::stoll(e) : int64_t{1};
          }();
          static const int64_t w10e_tree_2l_max_b = []() {
            const char* e = std::getenv("XLLM_DSV41_W10E_TREE_2L_MAX_B");
            return (e && e[0]) ? std::stoll(e) : int64_t{16};
          }();
          static const float w10e_t0_margin = []() {
            const char* e = std::getenv("XLLM_DSV41_W10E_T0_MARGIN");
            return (e && e[0]) ? std::strtof(e, nullptr) : 1.8f;
          }();
          static const float w10e_t1_margin = []() {
            const char* e = std::getenv("XLLM_DSV41_W10E_T1_MARGIN");
            return (e && e[0]) ? std::strtof(e, nullptr) : 1.5f;
          }();
          static const float w10e_t0_q6_margin = []() {
            const char* e = std::getenv("XLLM_DSV41_W10E_T0_Q6_MARGIN");
            return (e && e[0]) ? std::strtof(e, nullptr) : 1.8f;
          }();
          static const float w10e_t1_q6_margin = []() {
            const char* e = std::getenv("XLLM_DSV41_W10E_T1_Q6_MARGIN");
            return (e && e[0]) ? std::strtof(e, nullptr) : 1.5f;
          }();
          static const bool mk_ng_t2l_draft =
              util::get_bool_env("XLLM_DSV41_MK_NG_TREE2L", true);
          const bool do_w10e_tree_2l =
              !force_ng_t3b_q10 && (force_ng_w10e_q10 || (w10e_tree_2l_en && w8o_tree_2b && !do_chained &&
              ((per_req_q == 5 &&
                active_reqs >= (mk_ng_t2l_draft ? int64_t{1} : w10e_tree_2l_min_b) &&
                active_reqs <= w10e_tree_2l_max_b) ||
               (per_req_q == 7 &&
                active_reqs >= w10e_tree_2l_min_b &&
                active_reqs <= w10e_tree_2l_max_b))));
          const bool force_ng_w10c = (mk_wide_var == 5 && per_req_q == 7 && active_reqs <= 4);
          const bool do_w10d_1pass_lin =
              !force_ng_t3b_q10 && !force_ng_w10e_q10 && !force_ng_w10c && !do_w10e_tree_2l && !do_chained &&
              ((per_req_q == 7 && w10d_lin_q7_max_b > 0 && active_reqs <= w10d_lin_q7_max_b && (active_reqs * 8 <= 128)) ||
               (per_req_q == 9 && w10d_lin_q9_max_b > 0 && active_reqs <= w10d_lin_q9_max_b && (active_reqs * 10 <= 128)) ||
               (per_req_q == 5 && w10d_lin_q5_min_b > 0 && active_reqs >= w10d_lin_q5_min_b));
          static const int64_t w10c_1pass_hyb_max_b = []() {
            const char* e = std::getenv("XLLM_DSV41_W10C_1PASS_HYB_Q8_MAX_B");
            return (e && e[0]) ? std::stoll(e) : int64_t{0};
          }();
          static const float w10c_chain_ratio = []() {
            const char* e = std::getenv("XLLM_DSV41_W10C_CHAIN_RATIO");
            return (e && e[0]) ? std::strtof(e, nullptr) : 1.0f;
          }();
          const bool do_w10c_1pass_hyb_q8 =
              (force_ng_w10c && w8o_tree_2b && !do_chained && (active_reqs * 8 <= 128)) ||
              (!do_w10d_1pass_lin && w8o_tree_2b && !do_chained && per_req_q == 7 &&
               w10c_1pass_hyb_max_b > 0 && active_reqs <= w10c_1pass_hyb_max_b &&
               (active_reqs * 8 <= 128));
          const bool do_w9y_hybrid_q8 = !do_w10d_1pass_lin && do_tree_2b && !do_w10a_hybrid_q10 && !do_tree_3b && !do_w9m_hybrid &&
              w9y_hyb_q8_max_b > 0 && active_reqs <= w9y_hyb_q8_max_b &&
              active_reqs <= w9s_q8_max_b_g && (active_reqs * 8 <= 128);
          torch::Tensor prev_buf = graph_in.tokens.view({active_reqs, per_req_q})
                                       .select(1, 0).clone();
          const int64_t out_cols = do_w10e_tree_2l
              ? ((per_req_q == 7) ? int64_t{10} : int64_t{8})
              : (do_w10d_1pass_lin
              ? per_req_q
              : (do_w10a_hybrid_q10
              ? int64_t{12}
              : ((do_tree_3b || do_w9y_hybrid_q8 || do_w10c_1pass_hyb_q8)
              ? int64_t{10}
              : (do_tree_2b
                     ? (do_w9m_hybrid ? int64_t{9} : int64_t{8})
                     : (do_chained
                            ? w8w_chained_k
                            : (do_w8x_k3 ? int64_t{3}
                                         : (do_w8x_gated_k9 ? int64_t{6} : per_req_q)))))));
          torch::Tensor out_ids = torch::empty(
              {active_reqs, out_cols},
              torch::TensorOptions().dtype(torch::kInt64).device(h.device()));
          torch::Tensor packed_buf = torch::empty(
              {active_reqs, 4},
              torch::TensorOptions().dtype(torch::kInt32).device(h.device()));
          const torch::Tensor local_logits =
              model_->logits_local(h).view({active_reqs, per_req_q, -1});
          if (do_dr_prof) { dr_cur_s.synchronize(); dr_t2 = dr_now_us(); }
          // Wave 10E: 1-Pass Exact-Conditioned 2-Leaf Dynamic Tree (k=0,1 top2 -> b0@col5, b1_d1@col6; k=2..q-1 fused argmax!)
          if (do_w10e_tree_2l) {
            const float eff_t0 = (per_req_q == 5) ? w10e_t0_q6_margin : w10e_t0_margin;
            const float eff_t1 = (per_req_q == 5) ? w10e_t1_q6_margin : w10e_t1_margin;
            torch::Tensor prev_alt_unused = torch::empty({active_reqs}, prev_buf.options());
            // k=0: top2 -> a0 (col 0), b0 (col 5), flags (col 7 = margin0 < eff_t0)
            kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                local_logits.select(1, 0), prev_buf, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            torch::Tensor gathered0;
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
              gathered0 = cag->view({world, active_reqs, 4});
            } else {
              gathered0 = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
            }
            kernel::musa::v13_w8o_dspark_reduce_tp_top2_packed(
                gathered0, prev_buf, prev_alt_unused, out_ids, eff_t0);
            // k=1: top2 -> a1 (col 1), b1_d1 (col 6), flags |= (margin1 < eff_t1)
            kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                local_logits.select(1, 1), prev_buf, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            torch::Tensor gathered1;
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
              gathered1 = cag->view({world, active_reqs, 4});
            } else {
              gathered1 = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
            }
            kernel::musa::v13_w10e_dspark_reduce_tp_top2_leaf1(
                gathered1, prev_buf, out_ids, eff_t1);
            // k=2..per_req_q-1: ultra-fast 1-kernel fused argmax + allgather_argmax!
            // cols: k=2,3,4 -> 2,3,4; k=5,6 -> 8,9
            for (int64_t k = 2; k < per_req_q; ++k) {
              const int64_t dst_col = (k < 5) ? k : (8 + (k - 5));
              kernel::musa::v13_dspark_markov_local_pack_argmax(
                  local_logits.select(1, k), prev_buf, markov_embed_,
                  markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                  packed_buf);
              if (!xllm::musa_allgather_argmax_custom(
                      tp_group_, packed_buf, prev_buf, out_ids, dst_col)) {
                torch::Tensor gathered;
                if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                  gathered = cag->view({world, active_reqs, 4});
                } else {
                  gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
                }
                kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_buf, out_ids, dst_col);
              }
            }
            if (do_dr_prof) {
              dr_cur_s.synchronize();
              const double dr_t3 = dr_now_us();
              ++mk_dr_prof_cnt;
              LOG(INFO) << "V41_MK_PROF_DRAFT mode=tree2l B=" << active_reqs
                        << " q=" << per_req_q
                        << " layers3_us=" << (dr_t1 - dr_t0)
                        << " head_us=" << (dr_t2 - dr_t1)
                        << " markov_us=" << (dr_t3 - dr_t2)
                        << " sum_us=" << (dr_t3 - dr_t0);
            }
            LOG_FIRST_N(INFO, 6) << "V41_W10E_TREE_2L_ACTIVE B=" << active_reqs
                                 << " q=" << per_req_q << " t0=" << eff_t0 << " t1=" << eff_t1;
            return out_ids;
          }
          // Wave 10D: Pure-Linear 1-Pass (q=5/7/9) Fast Path: ZERO top2, ZERO prob_chain, ZERO b1, ONLY fused argmax!
          if (do_w10d_1pass_lin) {
            for (int64_t k = 0; k < per_req_q; ++k) {
              kernel::musa::v13_dspark_markov_local_pack_argmax(
                  local_logits.select(1, k), prev_buf, markov_embed_,
                  markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                  packed_buf);
              if (!xllm::musa_allgather_argmax_custom(
                      tp_group_, packed_buf, prev_buf, out_ids, k)) {
                torch::Tensor gathered;
                if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                  gathered = cag->view({world, active_reqs, 4});
                } else {
                  gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
                }
                kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_buf, out_ids, k);
              }
            }
            if (do_dr_prof) {
              dr_cur_s.synchronize();
              const double dr_t3 = dr_now_us();
              ++mk_dr_prof_cnt;
              LOG(INFO) << "V41_MK_PROF_DRAFT mode=lin1p B=" << active_reqs
                        << " q=" << per_req_q
                        << " layers3_us=" << (dr_t1 - dr_t0)
                        << " head_us=" << (dr_t2 - dr_t1)
                        << " markov_us=" << (dr_t3 - dr_t2)
                        << " sum_us=" << (dr_t3 - dr_t0);
            }
            LOG_FIRST_N(INFO, 6) << "V41_W10D_1PASS_LINEAR_ACTIVE B=" << active_reqs
                                 << " q=" << per_req_q;
            return out_ids;
          }
          // Wave 10C: 1-Pass q=7 Per-Row Adaptive Hybrid Tree-2B [a0..a4,b0,b1] / Linear-K7 [a0..a6] (ZERO Pass-2 draft!)
          if (do_w10c_1pass_hyb_q8) {
            static const float w8t_d1_bias_10c = []() {
              const char* e = std::getenv("XLLM_DSV41_W8T_D1_MARGIN_BIAS");
              return (e && e[0]) ? std::strtof(e, nullptr) : 2.0f;
            }();
            torch::Tensor prev_alt = torch::empty({active_reqs}, prev_buf.options());
            torch::Tensor margin0 = torch::empty({active_reqs}, torch::TensorOptions().dtype(torch::kFloat32).device(h.device()));
            torch::Tensor prod_p = torch::empty({active_reqs}, torch::TensorOptions().dtype(torch::kFloat32).device(h.device()));
            torch::Tensor eff_p01 = torch::empty({active_reqs}, torch::TensorOptions().dtype(torch::kFloat32).device(h.device()));
            torch::Tensor best_depth = torch::empty({active_reqs}, torch::TensorOptions().dtype(torch::kInt32).device(h.device()));
            // k=0: top2 -> a0 (col 0), alt0 (col 5), margin0, low_conf flag (col 7)
            kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                local_logits.select(1, 0), prev_buf, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            torch::Tensor gathered0;
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
              gathered0 = cag->view({world, active_reqs, 4});
            } else {
              gathered0 = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
            }
            kernel::musa::v13_w8o_dspark_reduce_tp_top2_packed(
                gathered0, prev_buf, prev_alt, out_ids, w8r_conf_margin,
                std::optional<torch::Tensor>(margin0));
            // k=1: top2 -> a1 (col 1), pick best_depth in {0,1} -> b0 (col 5), prod_p & eff_p01
            kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                local_logits.select(1, 1), prev_buf, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            torch::Tensor gathered1;
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
              gathered1 = cag->view({world, active_reqs, 4});
            } else {
              gathered1 = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
            }
            kernel::musa::v13_w9y_dspark_reduce_tp_top2_depth1_prob(
                gathered1, margin0, prev_buf, prev_alt, best_depth, out_ids,
                prod_p, eff_p01, w8r_conf_margin, w8t_d1_bias_10c);
            // k=2,3,4: top2 + Bayesian chain probability -> sets flags|=4 when prod_p > chain_ratio*(1-eff_p01)
            for (int64_t k = 2; k < 5; ++k) {
              kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                  local_logits.select(1, k), prev_buf, markov_embed_,
                  markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                  packed_buf);
              torch::Tensor gathered;
              if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                gathered = cag->view({world, active_reqs, 4});
              } else {
                gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
              }
              kernel::musa::v13_w9y_dspark_reduce_tp_prob_chain(
                  gathered, prev_buf, out_ids, prod_p, eff_p01, k,
                  /*finalize_flag=*/(k == 4), w10c_chain_ratio);
            }
            // Branch-B continuation: b1 -> col 6 (reads local_logits[b, 1+best_depth, :] via q_stride=7!)
            kernel::musa::v13_w8t_dspark_markov_local_pack_argmax_sel(
                local_logits, best_depth, prev_alt, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            if (!xllm::musa_allgather_argmax_custom(
                    tp_group_, packed_buf, prev_alt, out_ids, 6)) {
              torch::Tensor gathered;
              if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                gathered = cag->view({world, active_reqs, 4});
              } else {
                gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
              }
              kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_alt, out_ids, 6);
            }
            // 1-Pass Linear Extension: a5 -> col 8, a6 -> col 9 directly from Pass-1 local_logits[:, 5..6, :]!
            for (int64_t k2 = 0; k2 < 2; ++k2) {
              kernel::musa::v13_dspark_markov_local_pack_argmax(
                  local_logits.select(1, 5 + k2), prev_buf, markov_embed_,
                  markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                  packed_buf);
              if (!xllm::musa_allgather_argmax_custom(
                      tp_group_, packed_buf, prev_buf, out_ids, 8 + k2)) {
                torch::Tensor gathered;
                if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                  gathered = cag->view({world, active_reqs, 4});
                } else {
                  gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
                }
                kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_buf, out_ids, 8 + k2);
              }
            }
            LOG_FIRST_N(INFO, 6) << "V41_W10C_1PASS_HYB_Q7_ACTIVE B=" << active_reqs
                                 << " chain_ratio=" << w10c_chain_ratio;
            return out_ids;
          }
          // W9R_DSPARK_TREE3B_GRAPH_BODY
          if (do_tree_3b) {
            torch::Tensor prev_alt_d0 = torch::empty({active_reqs}, prev_buf.options());
            torch::Tensor prev_alt_d1 = torch::empty({active_reqs}, prev_buf.options());
            // Step k=0: Top-2 -> a0 (col 0) & b0 (col 5, prev_alt_d0)
            kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                local_logits.select(1, 0), prev_buf, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            torch::Tensor gathered0;
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
              gathered0 = cag->view({world, active_reqs, 4});
            } else {
              gathered0 = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
            }
            kernel::musa::v13_w8o_dspark_reduce_tp_top2_packed(
                gathered0, prev_buf, prev_alt_d0, out_ids, w8r_conf_margin, std::nullopt);
            // Step k=1: Top-2 -> a1 (col 1) & c0 (col 7, prev_alt_d1), keeping b0 in col 5!
            kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                local_logits.select(1, 1), prev_buf, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            torch::Tensor gathered1;
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
              gathered1 = cag->view({world, active_reqs, 4});
            } else {
              gathered1 = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
            }
            kernel::musa::v13_w9r_dspark_reduce_tp_top2_depth1_3b(
                gathered1, prev_buf, prev_alt_d1, out_ids);
            // Steps k=2,3,4 -> a2, a3, a4 (cols 2, 3, 4)
            for (int64_t k = 2; k < 5; ++k) {
              kernel::musa::v13_dspark_markov_local_pack_argmax(
                  local_logits.select(1, k), prev_buf, markov_embed_,
                  markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                  packed_buf);
              if (!xllm::musa_allgather_argmax_custom(
                      tp_group_, packed_buf, prev_buf, out_ids, k)) {
                torch::Tensor gathered;
                if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                  gathered = cag->view({world, active_reqs, 4});
                } else {
                  gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
                }
                kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_buf, out_ids, k);
              }
            }
            // Branch B continuation: k=1 from b0 -> b1 (col 6)
            kernel::musa::v13_dspark_markov_local_pack_argmax(
                local_logits.select(1, 1), prev_alt_d0, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            if (!xllm::musa_allgather_argmax_custom(
                    tp_group_, packed_buf, prev_alt_d0, out_ids, 6)) {
              torch::Tensor gathered;
              if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                gathered = cag->view({world, active_reqs, 4});
              } else {
                gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
              }
              kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_alt_d0, out_ids, 6);
            }
            // Branch C continuation: k=2 from c0 -> c1 (col 8)
            kernel::musa::v13_dspark_markov_local_pack_argmax(
                local_logits.select(1, 2), prev_alt_d1, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            if (!xllm::musa_allgather_argmax_custom(
                    tp_group_, packed_buf, prev_alt_d1, out_ids, 8)) {
              torch::Tensor gathered;
              if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                gathered = cag->view({world, active_reqs, 4});
              } else {
                gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
              }
              kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_alt_d1, out_ids, 8);
            }
            LOG_FIRST_N(INFO, 4) << "V41_W9R_TREE3B_Q10_DRAFT_ACTIVE B=" << active_reqs;
            return out_ids;
          }
          // Wave 10A: Zero-Sync Single-Graph Q=10 Tree+Ext [a0..a6,b0,b1] + Ultra-Conf Linear [a0..a8]!
          if (do_w10a_hybrid_q10) {
            static const float w8t_d1_bias_q10 = []() {
              const char* e = std::getenv("XLLM_DSV41_W8T_D1_MARGIN_BIAS");
              return (e && e[0]) ? std::strtof(e, nullptr) : 2.0f;
            }();
            const bool only_a6 = (w10a_q10_chain_ratio >= 50.0f);
            torch::Tensor prev_alt = torch::empty({active_reqs}, prev_buf.options());
            torch::Tensor margin0 = torch::empty({active_reqs}, torch::TensorOptions().dtype(torch::kFloat32).device(h.device()));
            torch::Tensor prod_p = torch::empty({active_reqs}, torch::TensorOptions().dtype(torch::kFloat32).device(h.device()));
            torch::Tensor eff_p01 = torch::empty({active_reqs}, torch::TensorOptions().dtype(torch::kFloat32).device(h.device()));
            torch::Tensor best_depth = torch::empty({active_reqs}, torch::TensorOptions().dtype(torch::kInt32).device(h.device()));
            kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                local_logits.select(1, 0), prev_buf, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            torch::Tensor gathered0;
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
              gathered0 = cag->view({world, active_reqs, 4});
            } else {
              gathered0 = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
            }
            kernel::musa::v13_w8o_dspark_reduce_tp_top2_packed(
                gathered0, prev_buf, prev_alt, out_ids, w8r_conf_margin,
                std::optional<torch::Tensor>(margin0));
            kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                local_logits.select(1, 1), prev_buf, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            torch::Tensor gathered1;
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
              gathered1 = cag->view({world, active_reqs, 4});
            } else {
              gathered1 = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
            }
            kernel::musa::v13_w9y_dspark_reduce_tp_top2_depth1_prob(
                gathered1, margin0, prev_buf, prev_alt, best_depth, out_ids,
                prod_p, eff_p01, w8r_conf_margin, w8t_d1_bias_q10);
            for (int64_t k = 2; k < 5; ++k) {
              if (only_a6) {
                kernel::musa::v13_dspark_markov_local_pack_argmax(
                    local_logits.select(1, k), prev_buf, markov_embed_,
                    markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                    packed_buf);
                if (!xllm::musa_allgather_argmax_custom(
                        tp_group_, packed_buf, prev_buf, out_ids, k)) {
                  torch::Tensor gathered;
                  if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                    gathered = cag->view({world, active_reqs, 4});
                  } else {
                    gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
                  }
                  kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_buf, out_ids, k);
                }
              } else {
                kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                    local_logits.select(1, k), prev_buf, markov_embed_,
                    markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                    packed_buf);
                torch::Tensor gathered;
                if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                  gathered = cag->view({world, active_reqs, 4});
                } else {
                  gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
                }
                kernel::musa::v13_w9y_dspark_reduce_tp_prob_chain(
                    gathered, prev_buf, out_ids, prod_p, eff_p01, k,
                    /*finalize_flag=*/(k == 4), w10a_q10_chain_ratio);
              }
            }
            kernel::musa::v13_w8t_dspark_markov_local_pack_argmax_sel(
                local_logits, best_depth, prev_alt, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            if (!xllm::musa_allgather_argmax_custom(
                    tp_group_, packed_buf, prev_alt, out_ids, 6)) {
              torch::Tensor gathered;
              if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                gathered = cag->view({world, active_reqs, 4});
              } else {
                gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
              }
              kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_alt, out_ids, 6);
            }
            const int64_t p2_q = only_a6 ? int64_t{8} : int64_t{10};
            const int64_t p2_k = only_a6 ? int64_t{2} : int64_t{4};
            torch::Tensor tokens2 = torch::empty(
                {active_reqs * p2_q},
                torch::TensorOptions().dtype(torch::kInt64).device(h.device()));
            torch::Tensor positions2 = torch::empty(
                {active_reqs * p2_q},
                torch::TensorOptions().dtype(torch::kInt64).device(h.device()));
            if (only_a6) {
              kernel::musa::v13_w9y_build_chained_pass2_q8(
                  graph_in.tokens, graph_in.positions, out_ids, tokens2, positions2);
            } else {
              kernel::musa::v13_w8w_build_chained_pass2_inputs(
                  graph_in.tokens, graph_in.positions, out_ids, tokens2, positions2);
            }
            torch::Tensor h2 = model_->forward_batched(
                tokens2, positions2, graph_in.caches, graph_in.table,
                active_prev_contexts, graph_in.previous_context);
            torch::Tensor h2_tail = h2.view({active_reqs, p2_q, -1})
                                      .narrow(1, 5, p2_k)
                                      .reshape({active_reqs * p2_k, -1})
                                      .contiguous();
            const torch::Tensor local_logits2 =
                model_->logits_local(h2_tail).view({active_reqs, p2_k, -1});
            for (int64_t k2 = 0; k2 < p2_k; ++k2) {
              kernel::musa::v13_dspark_markov_local_pack_argmax(
                  local_logits2.select(1, k2), prev_buf, markov_embed_,
                  markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                  packed_buf);
              if (!xllm::musa_allgather_argmax_custom(
                      tp_group_, packed_buf, prev_buf, out_ids, 8 + k2)) {
                torch::Tensor gathered;
                if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                  gathered = cag->view({world, active_reqs, 4});
                } else {
                  gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
                }
                kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_buf, out_ids, 8 + k2);
              }
            }
            if (only_a6) {
              out_ids.narrow(1, 10, 2).zero_();
            }
            LOG_FIRST_N(INFO, 6) << "V41_W10A_HYBRID_Q10_ACTIVE B=" << active_reqs
                                 << " chain_ratio=" << w10a_q10_chain_ratio
                                 << " p2_q=" << p2_q << " p2_k=" << p2_k;
            return out_ids;
          }
          // Wave 9Y-1: Zero-Sync Single-Graph Per-Request Adaptive Q=8 (Tree [a0..a4,b0,b1] vs Linear [a0..a6])!
          if (do_w9y_hybrid_q8) {
            static const float w8t_d1_bias = []() {
              const char* e = std::getenv("XLLM_DSV41_W8T_D1_MARGIN_BIAS");
              return (e && e[0]) ? std::strtof(e, nullptr) : 2.0f;
            }();
            torch::Tensor prev_alt = torch::empty({active_reqs}, prev_buf.options());
            torch::Tensor margin0 = torch::empty({active_reqs}, torch::TensorOptions().dtype(torch::kFloat32).device(h.device()));
            torch::Tensor prod_p = torch::empty({active_reqs}, torch::TensorOptions().dtype(torch::kFloat32).device(h.device()));
            torch::Tensor eff_p01 = torch::empty({active_reqs}, torch::TensorOptions().dtype(torch::kFloat32).device(h.device()));
            torch::Tensor best_depth = torch::empty({active_reqs}, torch::TensorOptions().dtype(torch::kInt32).device(h.device()));
            kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                local_logits.select(1, 0), prev_buf, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            torch::Tensor gathered0;
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
              gathered0 = cag->view({world, active_reqs, 4});
            } else {
              gathered0 = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
            }
            kernel::musa::v13_w8o_dspark_reduce_tp_top2_packed(
                gathered0, prev_buf, prev_alt, out_ids, w8r_conf_margin,
                std::optional<torch::Tensor>(margin0));
            kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                local_logits.select(1, 1), prev_buf, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            torch::Tensor gathered1;
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
              gathered1 = cag->view({world, active_reqs, 4});
            } else {
              gathered1 = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
            }
            kernel::musa::v13_w9y_dspark_reduce_tp_top2_depth1_prob(
                gathered1, margin0, prev_buf, prev_alt, best_depth, out_ids,
                prod_p, eff_p01, w8r_conf_margin, w8t_d1_bias);
            for (int64_t k = 2; k < 5; ++k) {
              kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                  local_logits.select(1, k), prev_buf, markov_embed_,
                  markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                  packed_buf);
              torch::Tensor gathered;
              if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                gathered = cag->view({world, active_reqs, 4});
              } else {
                gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
              }
              kernel::musa::v13_w9y_dspark_reduce_tp_prob_chain(
                  gathered, prev_buf, out_ids, prod_p, eff_p01, k,
                  /*finalize_flag=*/(k == 4), w9y_chain_ratio);
            }
            kernel::musa::v13_w8t_dspark_markov_local_pack_argmax_sel(
                local_logits, best_depth, prev_alt, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            if (!xllm::musa_allgather_argmax_custom(
                    tp_group_, packed_buf, prev_alt, out_ids, 6)) {
              torch::Tensor gathered;
              if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                gathered = cag->view({world, active_reqs, 4});
              } else {
                gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
              }
              kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_alt, out_ids, 6);
            }
            torch::Tensor tokens2 = torch::empty(
                {active_reqs * 8},
                torch::TensorOptions().dtype(torch::kInt64).device(h.device()));
            torch::Tensor positions2 = torch::empty(
                {active_reqs * 8},
                torch::TensorOptions().dtype(torch::kInt64).device(h.device()));
            kernel::musa::v13_w9y_build_chained_pass2_q8(
                graph_in.tokens, graph_in.positions, out_ids, tokens2, positions2);
            torch::Tensor h2 = model_->forward_batched(
                tokens2, positions2, graph_in.caches, graph_in.table,
                active_prev_contexts, graph_in.previous_context);
            torch::Tensor h2_tail = h2.view({active_reqs, 8, -1})
                                      .narrow(1, 5, 2)
                                      .reshape({active_reqs * 2, -1})
                                      .contiguous();
            const torch::Tensor local_logits2 =
                model_->logits_local(h2_tail).view({active_reqs, 2, -1});
            for (int64_t k2 = 0; k2 < 2; ++k2) {
              kernel::musa::v13_dspark_markov_local_pack_argmax(
                  local_logits2.select(1, k2), prev_buf, markov_embed_,
                  markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                  packed_buf);
              if (!xllm::musa_allgather_argmax_custom(
                      tp_group_, packed_buf, prev_buf, out_ids, 8 + k2)) {
                torch::Tensor gathered;
                if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                  gathered = cag->view({world, active_reqs, 4});
                } else {
                  gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
                }
                kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_buf, out_ids, 8 + k2);
              }
            }
            LOG_FIRST_N(INFO, 6) << "V41_W9Y_HYBRID_Q8_SINGLE_GRAPH_ACTIVE B=" << active_reqs
                                 << " chain_ratio=" << w9y_chain_ratio;
            return out_ids;
          }
          // W8T_DSPARK_DEPTH01_GRAPH
          if (do_tree_2b) {
            static const bool w8t_d1_en =
                util::get_bool_env("XLLM_DSV41_W8T_DEPTH1_TREE", true);
            static const float w8t_d1_bias = []() {
              const char* e = std::getenv("XLLM_DSV41_W8T_D1_MARGIN_BIAS");
              return (e && e[0]) ? std::strtof(e, nullptr) : 0.25f;
            }();
            torch::Tensor prev_alt = torch::empty({active_reqs}, prev_buf.options());
            torch::Tensor margin0 = (w8t_d1_en || do_w9m_hybrid)
                ? torch::empty({active_reqs}, torch::TensorOptions().dtype(torch::kFloat32).device(h.device()))
                : torch::Tensor{};
            torch::Tensor best_depth = w8t_d1_en
                ? torch::empty({active_reqs}, torch::TensorOptions().dtype(torch::kInt32).device(h.device()))
                : torch::Tensor{};
            torch::Tensor min_margin_buf = do_w9m_hybrid
                ? torch::empty({active_reqs}, torch::TensorOptions().dtype(torch::kFloat32).device(h.device()))
                : torch::Tensor{};
            // Step k=0: Top-2 -> a0 (col 0) & b0 (col 5) + margin0
            kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                local_logits.select(1, 0), prev_buf, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            torch::Tensor gathered0;
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
              gathered0 = cag->view({world, active_reqs, 4});
            } else {
              gathered0 = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
            }
            kernel::musa::v13_w8o_dspark_reduce_tp_top2_packed(
                gathered0, prev_buf, prev_alt, out_ids, w8r_conf_margin,
                (w8t_d1_en || do_w9m_hybrid) ? std::optional<torch::Tensor>(margin0) : std::nullopt);
            if (do_w9m_hybrid) {
              min_margin_buf.copy_(margin0);
            }
            int64_t k_start = 1;
            if (w8t_d1_en) {
              // Step k=1: Top-2 on a0 -> a1 (col 1) & alt1, pick best_depth in {0, 1}!
              kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                  local_logits.select(1, 1), prev_buf, markov_embed_,
                  markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                  packed_buf);
              torch::Tensor gathered1;
              if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                gathered1 = cag->view({world, active_reqs, 4});
              } else {
                gathered1 = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
              }
              kernel::musa::v13_w8t_dspark_reduce_tp_top2_depth1(
                  gathered1, margin0, prev_buf, prev_alt, best_depth, out_ids,
                  w8r_conf_margin, w8t_d1_bias);
              if (do_w9m_hybrid) {
                kernel::musa::v13_w8x_dspark_reduce_tp_min_margin(
                    gathered1, prev_buf, out_ids, min_margin_buf, 1, -1);
              }
              k_start = 2;
            }
            for (int64_t k = k_start; k < 5; ++k) {
              if (do_w9m_hybrid) {
                kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                    local_logits.select(1, k), prev_buf, markov_embed_,
                    markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                    packed_buf);
                torch::Tensor gathered;
                if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                  gathered = cag->view({world, active_reqs, 4});
                } else {
                  gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
                }
                kernel::musa::v13_w8x_dspark_reduce_tp_min_margin(
                    gathered, prev_buf, out_ids, min_margin_buf, k,
                    (k == 4) ? int64_t{8} : int64_t{-1});
              } else {
                kernel::musa::v13_dspark_markov_local_pack_argmax(
                    local_logits.select(1, k), prev_buf, markov_embed_,
                    markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                    packed_buf);
                if (!xllm::musa_allgather_argmax_custom(
                        tp_group_, packed_buf, prev_buf, out_ids, k)) {
                  torch::Tensor gathered;
                  if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                    gathered = cag->view({world, active_reqs, 4});
                  } else {
                    gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
                  }
                  kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_buf, out_ids, k);
                }
              }
            }
            // Single Branch-B continuation step: k=1 from b0 (if d=0) OR k=2 from alt1 (if d=1) -> col 6!
            if (w8t_d1_en) {
              kernel::musa::v13_w8t_dspark_markov_local_pack_argmax_sel(
                  local_logits, best_depth, prev_alt, markov_embed_,
                  markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                  packed_buf);
            } else {
              kernel::musa::v13_dspark_markov_local_pack_argmax(
                  local_logits.select(1, 1), prev_alt, markov_embed_,
                  markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                  packed_buf);
            }
            if (!xllm::musa_allgather_argmax_custom(
                    tp_group_, packed_buf, prev_alt, out_ids, 6)) {
              torch::Tensor gathered;
              if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                gathered = cag->view({world, active_reqs, 4});
              } else {
                gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
              }
              kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_alt, out_ids, 6);
            }
            return out_ids;
          }
          if (do_w8x_gated_k9) {
            // W8X_GATED_K9_PASS1: compute a0..a4 + min_margin_milli in col 5
            torch::Tensor min_margin_buf = torch::empty(
                {active_reqs},
                torch::TensorOptions().dtype(torch::kFloat32).device(h.device()));
            for (int64_t k = 0; k < 5; ++k) {
              kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                  local_logits.select(1, k), prev_buf, markov_embed_,
                  markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                  packed_buf);
              torch::Tensor gathered;
              if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                gathered = cag->view({world, active_reqs, 4});
              } else {
                gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
              }
              kernel::musa::v13_w8x_dspark_reduce_tp_min_margin(
                  gathered, prev_buf, out_ids, min_margin_buf, k,
                  (k == 4) ? int64_t{5} : int64_t{-1});
            }
            LOG_FIRST_N(INFO, 4) << "V41_W8X_GATED_K9_PASS1_GRAPH_ACTIVE B=" << active_reqs;
            return out_ids;
          }
          const int64_t k_loop = do_w8x_k3 ? int64_t{3} : per_req_q;
          for (int64_t k = 0; k < k_loop; ++k) {
            kernel::musa::v13_dspark_markov_local_pack_argmax(
                local_logits.select(1, k), prev_buf, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            if (!xllm::musa_allgather_argmax_custom(
                    tp_group_, packed_buf, prev_buf, out_ids, k)) {
              torch::Tensor gathered;
              if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                gathered = cag->view({world, active_reqs, 4});
              } else {
                gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
              }
              kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_buf, out_ids, k);
            }
          }
          if (do_w8x_k3) {
            LOG_FIRST_N(INFO, 4) << "V41_W8X_K3_DRAFT_GRAPH_ACTIVE B=" << active_reqs;
          }
          if (do_chained) {
            torch::Tensor tokens2 = torch::empty(
                {active_reqs * 10},
                torch::TensorOptions().dtype(torch::kInt64).device(h.device()));
            torch::Tensor positions2 = torch::empty(
                {active_reqs * 10},
                torch::TensorOptions().dtype(torch::kInt64).device(h.device()));
            kernel::musa::v13_w8w_build_chained_pass2_inputs(
                graph_in.tokens, graph_in.positions, out_ids, tokens2, positions2);
            torch::Tensor h2 = model_->forward_batched(
                tokens2, positions2, graph_in.caches, graph_in.table,
                active_prev_contexts, graph_in.previous_context);
            torch::Tensor h2_tail = h2.view({active_reqs, 10, -1})
                                      .narrow(1, 5, 5)
                                      .reshape({active_reqs * 5, -1})
                                      .contiguous();
            const torch::Tensor local_logits2 =
                model_->logits_local(h2_tail).view({active_reqs, 5, -1});
            const int64_t k_pass2 = w8w_chained_k - 5;
            for (int64_t k2 = 0; k2 < k_pass2; ++k2) {
              kernel::musa::v13_dspark_markov_local_pack_argmax(
                  local_logits2.select(1, k2), prev_buf, markov_embed_,
                  markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                  packed_buf);
              if (!xllm::musa_allgather_argmax_custom(
                      tp_group_, packed_buf, prev_buf, out_ids, 5 + k2)) {
                torch::Tensor gathered;
                if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                  gathered = cag->view({world, active_reqs, 4});
                } else {
                  gathered = tp_group_->allgather_base_sync(packed_buf).view({world, active_reqs, 4});
                }
                kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_buf, out_ids, 5 + k2);
              }
            }
            LOG_FIRST_N(INFO, 4) << "V41_W8W_CHAINED_DSPARK_GRAPH_ACTIVE B=" << active_reqs
                                 << " K=" << w8w_chained_k;
          }
          return out_ids;
        };
        double d_t1 = 0.0;
        if (do_prof_dr) { c10::musa::getCurrentMUSAStream(device().index()).synchronize(); d_t1 = dr_now_ms(); }
        static const bool draft_no_clone =
            util::get_bool_env("XLLM_DSV41_W5S_DRAFT_NO_CLONE", true);
        // W8_XRAY_DRAFT_SUBOPS
        static const bool w8_dr_xray = util::get_bool_env("XLLM_V41_W8_XRAY", false);
        static bool w8_dr_done[17] = {};
        if (w8_dr_xray && active_reqs <= 16 &&
            (active_reqs == 2 || active_reqs == 4 || active_reqs == 8 || active_reqs == 16) &&
            !w8_dr_done[active_reqs]) {
          w8_dr_done[active_reqs] = true;
          auto stream_d = c10::musa::getCurrentMUSAStream(device().index());
          auto bench_d = [&](auto&& fn) -> double {
            for (int i = 0; i < 2; ++i) fn();
            stream_d.synchronize();
            musaEvent_t e0, e1;
            musaEventCreate(&e0); musaEventCreate(&e1);
            auto g = std::make_unique<xllm::MusaGraphHandle>();
            g->capture_begin(at::musa::graph_pool_handle(), musaStreamCaptureModeRelaxed);
            constexpr int kN = 12;
            for (int i = 0; i < kN; ++i) fn();
            g->capture_end();
            xllm::finalize_musa_custom_allreduce_graphs();
            stream_d.synchronize();
            g->replay();
            stream_d.synchronize();
            musaEventRecord(e0, stream_d.stream());
            g->replay();
            musaEventRecord(e1, stream_d.stream());
            musaEventSynchronize(e1);
            float ms = 0.0f;
            musaEventElapsedTime(&ms, e0, e1);
            musaEventDestroy(e0); musaEventDestroy(e1);
            g->reset();
            return static_cast<double>(ms) / kN * 1000.0;
          };
          auto swa_c = swa_caches(caches);
          torch::Tensor tok64 = active_tokens.to(torch::kInt64).contiguous();
          torch::Tensor pos64 = active_positions.to(torch::kInt64).contiguous();
          torch::Tensor dev_ctx = torch::tensor(
              active_prev_contexts,
              torch::TensorOptions().dtype(torch::kInt64).device(device()));
          torch::Tensor h0 = model_->forward_batched(
              tok64, pos64, swa_c, active_table,
              active_prev_contexts, dev_ctx);
          torch::Tensor ll0 = model_->logits_local(h0).view({active_reqs, per_req_q, -1});
          torch::Tensor pb0 = tok64.view({active_reqs, per_req_q}).select(1, 0).clone();
          torch::Tensor oi0 = torch::empty({active_reqs, per_req_q},
              torch::TensorOptions().dtype(torch::kInt64).device(device()));
          torch::Tensor pk0 = torch::empty({active_reqs, 4},
              torch::TensorOptions().dtype(torch::kInt32).device(device()));
          const double us_body = bench_d([&]() {
            (void)model_->forward_batched(
                tok64, pos64, swa_c, active_table,
                active_prev_contexts, dev_ctx);
          });
          const double us_head = bench_d([&]() {
            (void)model_->logits_local(h0);
          });
          const double us_mkv = bench_d([&]() {
            for (int64_t k = 0; k < per_req_q; ++k) {
              kernel::musa::v13_dspark_markov_local_pack_argmax(
                  ll0.select(1, k), pb0, markov_embed_,
                  markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                  pk0);
              (void)xllm::musa_allgather_argmax_custom(tp_group_, pk0, pb0, oi0, k);
            }
          });
          if (tp_group_->rank() == 0) {
            LOG(INFO) << "V41_W8_XRAY_DRAFT B=" << active_reqs
                      << " q=" << per_req_q
                      << " body3L=" << us_body
                      << " lm_head=" << us_head
                      << " markov5=" << us_mkv
                      << " sum=" << (us_body + us_head + us_mkv);
          }
        }
        const int64_t dg_var = do_mk_wide
            ? static_cast<int64_t>(mk_wide_var)
            : (((mk_wide_var == 5 || mk_wide_var == 7) && per_req_q == 7 && active_reqs <= 4)
                   ? static_cast<int64_t>(mk_wide_var)
                   : ((mk_wide_var == 6 && per_req_q == 5 && active_reqs <= 4)
                          ? int64_t{6}
                          : int64_t{1}));
        torch::Tensor raw_ids = draft_graph_->run(
            active_tokens, active_positions, swa_caches(caches), active_table,
            active_prev_contexts, /*replay_graph=*/true, fused_fn, /*variant=*/dg_var);
        torch::Tensor token_ids;
        if (do_w8x_gated_k9 || do_w9m_hybrid) {
          // W8X_GATED_K9_HOST_GATE: replay pre-captured Pass-2 DraftGraph (variant=2) only on high-conf streaks!
          auto run_pass2_graph = [&](const torch::Tensor& p1_full) -> torch::Tensor {
            torch::Tensor tokens2 = torch::empty(
                {active_reqs * 10},
                torch::TensorOptions().dtype(torch::kInt64).device(active_tokens.device()));
            torch::Tensor positions2 = torch::empty(
                {active_reqs * 10},
                torch::TensorOptions().dtype(torch::kInt64).device(active_tokens.device()));
            kernel::musa::v13_w8w_build_chained_pass2_inputs(
                active_tokens, active_positions, p1_full, tokens2, positions2);
            auto pass2_fn = [&](const layer::DeepseekV41DraftInputs& g2_in) {
              torch::Tensor h2 = model_->forward_batched(
                  g2_in.tokens, g2_in.positions, g2_in.caches,
                  g2_in.table, active_prev_contexts, g2_in.previous_context);
              torch::Tensor h2_tail = h2.view({active_reqs, 10, -1})
                                        .narrow(1, 5, w9_p2_extra)
                                        .reshape({active_reqs * w9_p2_extra, -1})
                                        .contiguous();
              const torch::Tensor local_logits2 =
                  model_->logits_local(h2_tail).view({active_reqs, w9_p2_extra, -1});
              torch::Tensor prev2 = g2_in.tokens.view({active_reqs, 10})
                                        .select(1, 5).clone();
              torch::Tensor out2 = torch::empty(
                  {active_reqs, w9_p2_extra},
                  torch::TensorOptions().dtype(torch::kInt64).device(h2.device()));
              torch::Tensor pk2 = torch::empty(
                  {active_reqs, 4},
                  torch::TensorOptions().dtype(torch::kInt32).device(h2.device()));
              for (int64_t k2 = 0; k2 < w9_p2_extra; ++k2) {
                kernel::musa::v13_dspark_markov_local_pack_argmax(
                    local_logits2.select(1, k2), prev2, markov_embed_,
                    markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                    pk2);
                if (!xllm::musa_allgather_argmax_custom(
                        tp_group_, pk2, prev2, out2, k2)) {
                  torch::Tensor g2;
                  if (auto cag = xllm::musa_allgather_custom(tp_group_, pk2)) {
                    g2 = cag->view({world, active_reqs, 4});
                  } else {
                    g2 = tp_group_->allgather_base_sync(pk2).view({world, active_reqs, 4});
                  }
                  kernel::musa::v13_dspark_reduce_tp_argmax_packed(g2, prev2, out2, k2);
                }
              }
              LOG_FIRST_N(INFO, 4) << "V41_W8X_GATED_K9_PASS2_GRAPH_ACTIVE B=" << active_reqs;
              return out2;
            };
            return draft_graph_->run(
                tokens2, positions2, swa_caches(caches), active_table,
                active_prev_contexts, /*replay_graph=*/true, pass2_fn, /*variant=*/2);
          };
          const int64_t base_cols_ret = do_w9m_hybrid ? int64_t{8} : int64_t{5};
          const int64_t margin_col_idx = do_w9m_hybrid ? int64_t{8} : int64_t{5};
          if (params.meta.is_graph_warmup) {
            (void)run_pass2_graph(raw_ids);
            token_ids = raw_ids.narrow(0, 0, requests).narrow(1, 0, base_cols_ret).clone();
          } else {
            static thread_local torch::Tensor w8x_margin_pin;
            if (!w8x_margin_pin.defined() || w8x_margin_pin.numel() < 16) {
              w8x_margin_pin = torch::empty(
                  {16},
                  torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true));
            }
            torch::Tensor margin_dev = raw_ids.narrow(0, 0, requests).select(1, margin_col_idx).contiguous();
            w8x_margin_pin.narrow(0, 0, requests).copy_(margin_dev, /*non_blocking=*/true);
            c10::musa::getCurrentMUSAStream(device().index()).synchronize();
            static const bool w9_eg_enable =
                util::get_bool_env("XLLM_DSV41_W9_GATE_EXPECTED_GAIN", false);
            static const int64_t w9_m_high =
                util::get_int_env("XLLM_DSV41_W9_GATE_M_HIGH", 1800);
            static const int64_t w9_m_med =
                util::get_int_env("XLLM_DSV41_W9_GATE_M_MED", 1000);
            static const int64_t w9_m_low =
                util::get_int_env("XLLM_DSV41_W9_GATE_M_LOW", 500);
            static const int64_t w9_k9_min_avg =
                util::get_int_env("XLLM_DSV41_W9_K9_MIN_AVG_MILLI", 900);
            static const int64_t w9_k7_min_avg =
                util::get_int_env("XLLM_DSV41_W9_K7_MIN_AVG_MILLI", 650);
            static const int64_t w9_k9_suf_val =
                util::get_int_env("XLLM_DSV41_W9_K9_SUF_VAL_MILLI", 2400);
            static const int64_t w9_k7_suf_val =
                util::get_int_env("XLLM_DSV41_W9_K7_SUF_VAL_MILLI", 1400);
            const int64_t* mp = w8x_margin_pin.data_ptr<int64_t>();
            int64_t mn = mp[0], mx = mp[0], sm = 0;
            for (int64_t r = 0; r < requests; ++r) {
              if (mp[r] < mn) mn = mp[r];
              if (mp[r] > mx) mx = mp[r];
              sm += mp[r];
            }
            const int64_t avg = sm / std::max<int64_t>(1, requests);
            bool trig = false;
            int64_t eg_avg = 0;
            int64_t suf_cnt = 0;
            if (w9_eg_enable) {
              const auto& suf_av = params.embedding.local_suffix_draft_tokens;
              const bool has_suf_av = (static_cast<int64_t>(suf_av.size()) == requests);
              const int64_t target_k2 = 5 + w9_p2_extra;
              int64_t eg_sum = 0;
              for (int64_t r = 0; r < requests; ++r) {
                const int32_t sa = has_suf_av ? suf_av[static_cast<size_t>(r)] : 0;
                if (sa >= target_k2) {
                  ++suf_cnt;
                  eg_sum += (w9_p2_extra == 4) ? w9_k9_suf_val : w9_k7_suf_val;
                } else if (mp[r] >= w9_m_high) {
                  eg_sum += (w9_p2_extra == 4) ? 2200 : 1200;
                } else if (mp[r] >= w9_m_med) {
                  eg_sum += (w9_p2_extra == 4) ? 1100 : 650;
                } else if (mp[r] >= w9_m_low) {
                  eg_sum += (w9_p2_extra == 4) ? 450 : 250;
                } else {
                  eg_sum += 150;
                }
              }
              eg_avg = eg_sum / std::max<int64_t>(1, requests);
              const int64_t thr_eg = (w9_p2_extra == 4) ? w9_k9_min_avg : w9_k7_min_avg;
              trig = (eg_avg >= thr_eg);
            } else if (w8x_gate_mode == 1) {
              trig = (mn >= w8x_gate_margin_milli);
            } else if (w8x_gate_mode == 2) {
              trig = (sm >= w8x_gate_margin_milli * requests);
            } else {
              trig = (mx >= w8x_gate_margin_milli);
            }
            if (tp_group_->rank() == 0) {
              static int64_t g_tot = 0, g_trig = 0, g_sum_m = 0;
              ++g_tot;
              if (trig) ++g_trig;
              g_sum_m += avg;
              if (g_tot == 50 || (g_tot % 200) == 0) {
                LOG(INFO) << "V41_W8X_GATE_STATS steps=" << g_tot
                          << " trig=" << (100.0 * g_trig / g_tot) << "%"
                          << " B=" << requests << " K2=" << (5 + w9_p2_extra)
                          << " avg_m=" << (static_cast<double>(g_sum_m) / g_tot / 1000.0)
                          << " eg=" << eg_avg << " suf=" << suf_cnt
                          << " eg_on=" << (w9_eg_enable ? 1 : 0);
              }
            }
            torch::Tensor p1_slice = raw_ids.narrow(0, 0, requests).narrow(1, 0, 5);
            if (trig) {
              torch::Tensor out2_full = run_pass2_graph(raw_ids);
              torch::Tensor out2_slice = out2_full.narrow(0, 0, requests);
              token_ids = torch::cat({p1_slice, out2_slice}, 1);
            } else {
              torch::Tensor ret_base = raw_ids.narrow(0, 0, requests).narrow(1, 0, base_cols_ret);
              token_ids = draft_no_clone ? ret_base.contiguous() : ret_base.clone();
            }
          }
        } else {
          torch::Tensor sliced_ids =
              (dp_padded && active_reqs > requests) ? raw_ids.narrow(0, 0, requests) : std::move(raw_ids);
          token_ids = draft_no_clone ? std::move(sliced_ids) : sliced_ids.clone();
        }
        if (stream.has_value()) {
          stream->record_output(token_ids);
          stream->finish();
        }
        LOG_FIRST_N(INFO, 2) << "V41_W5G_SINGLE_DRAFT_MARKOV_GRAPH_ACTIVE B=" << requests
                             << " n_spec=" << per_req_q;
        if (do_prof_dr) {
          c10::musa::getCurrentMUSAStream(device().index()).synchronize();
          double d_t2 = dr_now_ms();
          LOG_FIRST_N(INFO, 60) << "VLM_PROF_DRAFT_DETAIL B=" << requests
                                << " q=" << per_req_q
                                << " prep_ms=" << (d_t1 - d_t0)
                                << " graph_ms=" << (d_t2 - d_t1)
                                << " sum_ms=" << (d_t2 - d_t0);
        }
        ModelOutput out;
        out.draft_proposal = DraftProposal(std::move(token_ids));
        return out;
      }
      if (use_draft_graph) {
        if (dp_size() > 1 && full_draft_graph_) {
          hidden = draft_graph_->run_dp_lockstep(active_tokens,
                                                 active_positions,
                                                 swa_caches(caches),
                                                 active_table,
                                                 active_prev_contexts,
                                                 dp_any_needs_capture,
                                                 run_fn);
        } else {
          hidden = draft_graph_->run(active_tokens,
                                     active_positions,
                                     swa_caches(caches),
                                     active_table,
                                     active_prev_contexts,
                                     full_draft_graph_,
                                     run_fn);
        }
      } else {
        hidden = model_->forward_batched(active_tokens,
                                         active_positions,
                                         swa_caches(caches),
                                         active_table,
                                         active_prev_contexts);
      }
    }
    if (dp_padded) {
      hidden = hidden.narrow(0, 0, orig_tokens_numel);
    }
    // Wave 5C-OPT6: Zero-AllGather Greedy Draft Proposal!
    // Skips [B*5, 129280] lm_head AllGather + Sampler completely when greedy & no probs/confidence!
    static const bool local_greedy_draft =
        util::get_bool_env("XLLM_DSV41_DRAFT_GREEDY_LOCAL_HEAD", true);
    if (local_greedy_draft && !idle_dp_shard &&
        markov_head_shard_.defined() && tp_group_ != nullptr &&
        params.sampling.has_value() &&
        params.sampling->parameters.all_greedy_sample &&
        !params.sampling->parameters.return_probs &&
        !params.sampling->return_confidence &&
        requests > 0 && per_req_q > 0 && hidden.size(0) == requests * per_req_q) {
      // Wave 5E-3: Capture the entire 5-step Zero-AG Markov proposal into a MUSA Graph!
      static const bool use_markov_graph =
          util::get_bool_env("XLLM_DSV41_DRAFT_MARKOV_GRAPH", true);
      torch::Tensor prev_in = tokens.view({requests, per_req_q})
                                  .select(1, 0)
                                  .to(hidden.device(), torch::kInt64)
                                  .contiguous();
      torch::Tensor token_ids;
      const int64_t world = tp_group_->world_size();
      // W8R_DSPARK_TREE_2B_8COL_EAGER
      static const bool w8o_tree_2b_e =
          util::get_bool_env("XLLM_DSV41_W8O_TREE_2B", false);
      static const float w8r_conf_margin_e_base = []() {
        const char* e = std::getenv("XLLM_DSV41_W8R_CONF_MARGIN");
        return (e && e[0]) ? std::strtof(e, nullptr) : 3.5f;
      }();
      static const float w8r_conf_margin_e_q6 = []() {
        const char* e = std::getenv("XLLM_DSV41_W8R_CONF_MARGIN_Q6");
        return (e && e[0]) ? std::strtof(e, nullptr) : -1.0f;
      }();
      static const int64_t w9s_q8_max_b_e = []() {
        const char* e = std::getenv("XLLM_DSV41_W8R_Q8_MAX_B");
        return (e && e[0]) ? std::stoll(e) : int64_t{4};
      }();
      const float w8r_conf_margin_e =
          (w8r_conf_margin_e_q6 >= 0.0f && requests > w9s_q8_max_b_e)
              ? w8r_conf_margin_e_q6
              : w8r_conf_margin_e_base;
      static const bool w9r_tree3b_en_e =
          util::get_bool_env("XLLM_DSV41_W9R_TREE3B_Q10", false);
      static const int64_t w9r_q10_min_b_e = []() {
        const char* e = std::getenv("XLLM_DSV41_W9R_Q10_MIN_B");
        return (e && e[0]) ? std::stoll(e) : int64_t{1};
      }();
      static const int64_t w9r_q10_max_b_e = []() {
        const char* e = std::getenv("XLLM_DSV41_W9R_Q10_MAX_B");
        return (e && e[0]) ? std::stoll(e) : int64_t{4};
      }();
      const bool do_tree_2b_e = w8o_tree_2b_e && per_req_q == 5;
      const bool do_tree_3b_e = do_tree_2b_e && w9r_tree3b_en_e &&
          requests >= w9r_q10_min_b_e && requests <= w9r_q10_max_b_e;
      const int64_t out_cols_e = do_tree_3b_e ? int64_t{10} : (do_tree_2b_e ? int64_t{8} : per_req_q);
      auto run_markov_body = [&](const torch::Tensor& h_in,
                                 torch::Tensor& prev_buf,
                                 torch::Tensor& out_ids,
                                 torch::Tensor& packed_buf) {
        const torch::Tensor local_logits =
            model_->logits_local(h_in).view({requests, per_req_q, -1});
        // W9R_DSPARK_TREE3B_EAGER_BODY
        if (do_tree_3b_e) {
          torch::Tensor prev_alt_d0 = torch::empty({requests}, prev_buf.options());
          torch::Tensor prev_alt_d1 = torch::empty({requests}, prev_buf.options());
          kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
              local_logits.select(1, 0), prev_buf, markov_embed_,
              markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
              packed_buf);
          torch::Tensor gathered0;
          if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
            gathered0 = cag->view({world, requests, 4});
          } else {
            gathered0 = tp_group_->allgather_base_sync(packed_buf).view({world, requests, 4});
          }
          kernel::musa::v13_w8o_dspark_reduce_tp_top2_packed(
              gathered0, prev_buf, prev_alt_d0, out_ids, w8r_conf_margin_e, std::nullopt);
          kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
              local_logits.select(1, 1), prev_buf, markov_embed_,
              markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
              packed_buf);
          torch::Tensor gathered1;
          if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
            gathered1 = cag->view({world, requests, 4});
          } else {
            gathered1 = tp_group_->allgather_base_sync(packed_buf).view({world, requests, 4});
          }
          kernel::musa::v13_w9r_dspark_reduce_tp_top2_depth1_3b(
              gathered1, prev_buf, prev_alt_d1, out_ids);
          for (int64_t k = 2; k < 5; ++k) {
            kernel::musa::v13_dspark_markov_local_pack_argmax(
                local_logits.select(1, k), prev_buf, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            if (!xllm::musa_allgather_argmax_custom(
                    tp_group_, packed_buf, prev_buf, out_ids, k)) {
              torch::Tensor gathered;
              if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                gathered = cag->view({world, requests, 4});
              } else {
                gathered = tp_group_->allgather_base_sync(packed_buf).view({world, requests, 4});
              }
              kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_buf, out_ids, k);
            }
          }
          kernel::musa::v13_dspark_markov_local_pack_argmax(
              local_logits.select(1, 1), prev_alt_d0, markov_embed_,
              markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
              packed_buf);
          if (!xllm::musa_allgather_argmax_custom(
                  tp_group_, packed_buf, prev_alt_d0, out_ids, 6)) {
            torch::Tensor gathered;
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
              gathered = cag->view({world, requests, 4});
            } else {
              gathered = tp_group_->allgather_base_sync(packed_buf).view({world, requests, 4});
            }
            kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_alt_d0, out_ids, 6);
          }
          kernel::musa::v13_dspark_markov_local_pack_argmax(
              local_logits.select(1, 2), prev_alt_d1, markov_embed_,
              markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
              packed_buf);
          if (!xllm::musa_allgather_argmax_custom(
                  tp_group_, packed_buf, prev_alt_d1, out_ids, 8)) {
            torch::Tensor gathered;
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
              gathered = cag->view({world, requests, 4});
            } else {
              gathered = tp_group_->allgather_base_sync(packed_buf).view({world, requests, 4});
            }
            kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_alt_d1, out_ids, 8);
          }
          return;
        }
        // W8T_DSPARK_DEPTH01_EAGER
        if (do_tree_2b_e) {
          static const bool w8t_d1_en_e =
              util::get_bool_env("XLLM_DSV41_W8T_DEPTH1_TREE", true);
          static const float w8t_d1_bias_e = []() {
            const char* e = std::getenv("XLLM_DSV41_W8T_D1_MARGIN_BIAS");
            return (e && e[0]) ? std::strtof(e, nullptr) : 0.25f;
          }();
          torch::Tensor prev_alt = torch::empty({requests}, prev_buf.options());
          torch::Tensor margin0 = w8t_d1_en_e
              ? torch::empty({requests}, torch::TensorOptions().dtype(torch::kFloat32).device(h_in.device()))
              : torch::Tensor{};
          torch::Tensor best_depth = w8t_d1_en_e
              ? torch::empty({requests}, torch::TensorOptions().dtype(torch::kInt32).device(h_in.device()))
              : torch::Tensor{};
          kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
              local_logits.select(1, 0), prev_buf, markov_embed_,
              markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
              packed_buf);
          torch::Tensor gathered0;
          if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
            gathered0 = cag->view({world, requests, 4});
          } else {
            gathered0 = tp_group_->allgather_base_sync(packed_buf).view({world, requests, 4});
          }
          kernel::musa::v13_w8o_dspark_reduce_tp_top2_packed(
              gathered0, prev_buf, prev_alt, out_ids, w8r_conf_margin_e,
              w8t_d1_en_e ? std::optional<torch::Tensor>(margin0) : std::nullopt);
          int64_t k_start = 1;
          if (w8t_d1_en_e) {
            kernel::musa::v13_w8o_dspark_markov_local_pack_top2(
                local_logits.select(1, 1), prev_buf, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            torch::Tensor gathered1;
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
              gathered1 = cag->view({world, requests, 4});
            } else {
              gathered1 = tp_group_->allgather_base_sync(packed_buf).view({world, requests, 4});
            }
            kernel::musa::v13_w8t_dspark_reduce_tp_top2_depth1(
                gathered1, margin0, prev_buf, prev_alt, best_depth, out_ids,
                w8r_conf_margin_e, w8t_d1_bias_e);
            k_start = 2;
          }
          for (int64_t k = k_start; k < 5; ++k) {
            kernel::musa::v13_dspark_markov_local_pack_argmax(
                local_logits.select(1, k), prev_buf, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
            if (!xllm::musa_allgather_argmax_custom(
                    tp_group_, packed_buf, prev_buf, out_ids, k)) {
              torch::Tensor gathered;
              if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
                gathered = cag->view({world, requests, 4});
              } else {
                gathered = tp_group_->allgather_base_sync(packed_buf).view({world, requests, 4});
              }
              kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_buf, out_ids, k);
            }
          }
          if (w8t_d1_en_e) {
            kernel::musa::v13_w8t_dspark_markov_local_pack_argmax_sel(
                local_logits, best_depth, prev_alt, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
          } else {
            kernel::musa::v13_dspark_markov_local_pack_argmax(
                local_logits.select(1, 1), prev_alt, markov_embed_,
                markov_head_shard_, markov_vocab_offset_, markov_fp32_logits_,
                packed_buf);
          }
          if (!xllm::musa_allgather_argmax_custom(
                  tp_group_, packed_buf, prev_alt, out_ids, 6)) {
            torch::Tensor gathered;
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
              gathered = cag->view({world, requests, 4});
            } else {
              gathered = tp_group_->allgather_base_sync(packed_buf).view({world, requests, 4});
            }
            kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_alt, out_ids, 6);
          }
          return;
        }
        for (int64_t k = 0; k < per_req_q; ++k) {
          kernel::musa::v13_dspark_markov_local_pack_argmax(
              local_logits.select(1, k), prev_buf, markov_embed_, markov_head_shard_,
              markov_vocab_offset_, markov_fp32_logits_, packed_buf);
          if (!xllm::musa_allgather_argmax_custom(
                  tp_group_, packed_buf, prev_buf, out_ids, k)) {
            torch::Tensor gathered;
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_buf)) {
              gathered = cag->view({world, requests, 4});
            } else {
              gathered = tp_group_->allgather_base_sync(packed_buf).view({world, requests, 4});
            }
            kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, prev_buf, out_ids, k);
          }
        }
      };
      const uint64_t mg_key =
          (static_cast<uint64_t>(requests) << 16) | static_cast<uint64_t>(per_req_q);
      if (use_markov_graph && full_draft_graph_ && draft_custom_allreduce_) {
        auto it = markov_graphs_.find(mg_key);
        if (it == markov_graphs_.end()) {
          const int32_t dev_idx = hidden.get_device();
          std::unique_lock<std::shared_mutex> cap_lock(
              cuda::DeviceCaptureLock::get_instance().get_write_lock(dev_idx));
          auto entry = std::make_unique<MarkovGraphEntry>();
          entry->static_hidden = hidden.contiguous().clone();
          entry->static_prev = prev_in.clone();
          entry->static_token_ids = torch::empty(
              {requests, out_cols_e},  // W8O_MARKOV_GRAPH_OUT7
              torch::TensorOptions().dtype(torch::kInt64).device(hidden.device()));
          entry->static_packed = torch::empty(
              {requests, 4},
              torch::TensorOptions().dtype(torch::kInt32).device(hidden.device()));
          const auto orig_stream = c10::musa::getCurrentMUSAStream(dev_idx);
          if (!markov_cap_stream_.has_value()) {
            markov_cap_stream_ =
                layer::shared_dsv41_graph_capture_stream(dev_idx);
          }
          const auto& cap_stream = markov_cap_stream_.value();
          orig_stream.synchronize();
          cap_stream.synchronize();
          {
            c10::StreamGuard sguard(cap_stream.unwrap());
            // 2 warmups
            run_markov_body(entry->static_hidden, entry->static_prev,
                            entry->static_token_ids, entry->static_packed);
            entry->static_prev.copy_(prev_in);
            run_markov_body(entry->static_hidden, entry->static_prev,
                            entry->static_token_ids, entry->static_packed);
            entry->static_prev.copy_(prev_in);
            cap_stream.synchronize();
            if (!markov_graph_pool_.has_value()) {
              markov_graph_pool_ =
                  layer::shared_dsv41_graph_pool_handle(dev_idx);
            }
            entry->graph = std::make_unique<MusaGraphHandle>();
            entry->graph->capture_begin(markov_graph_pool_.value(),
                                        musaStreamCaptureModeRelaxed);
            run_markov_body(entry->static_hidden, entry->static_prev,
                            entry->static_token_ids, entry->static_packed);
            entry->graph->capture_end();
            cap_stream.synchronize();
          }
          xllm::finalize_musa_custom_allreduce_graphs();
          LOG_FIRST_N(INFO, 4) << "V41_W5E_MARKOV_GRAPH_CAPTURED B=" << requests
                               << " n_spec=" << per_req_q;
          it = markov_graphs_.emplace(mg_key, std::move(entry)).first;
        }
        it->second->static_hidden.copy_(hidden.contiguous());
        it->second->static_prev.copy_(prev_in);
        it->second->graph->replay();
        token_ids = it->second->static_token_ids.clone();
      } else {
        token_ids = torch::empty(
            {requests, out_cols_e},  // W8O_EAGER_OUT7
            torch::TensorOptions().dtype(torch::kInt64).device(hidden.device()));
        torch::Tensor packed = torch::empty(
            {requests, 4},
            torch::TensorOptions().dtype(torch::kInt32).device(hidden.device()));
        run_markov_body(hidden, prev_in, token_ids, packed);
      }
      if (stream.has_value()) {
        stream->record_output(token_ids);
        stream->finish();
      }
      LOG_FIRST_N(INFO, 2) << "V41_W5C_ZERO_AG_DRAFT_PROPOSAL_ACTIVE B=" << requests
                           << " n_spec=" << per_req_q
                           << " markov_graph=" << use_markov_graph;
      ModelOutput out;
      out.draft_proposal = DraftProposal(std::move(token_ids));
      return out;
    }
    // Path B Lever 1: Lossless TP8-sharded Stochastic DSpark Markov Draft!
    // Strictly non-greedy (!all_greedy_sample) with small top_k <= 256:
    // reuses DraftGraph hidden states + local BF16 logits + Markov head +
    // v13_local_penalty_topk_bf16 + tiny TP8 AllGather + v13_merge_topk_topp_sample
    // to emit exact (draft_ids, sparse_draft_ids, sparse_draft_probs) with 0% touch
    // on greedy paths and zero full-vocab AllGather.
    static const bool stochastic_draft_on =
        util::get_bool_env("XLLM_DSV41_STOCHASTIC_DRAFT", false);
    if (stochastic_draft_on && !idle_dp_shard &&
        markov_head_shard_.defined() && tp_group_ != nullptr &&
        params.sampling.has_value() &&
        !params.sampling->parameters.all_greedy_sample &&
        !params.sampling->parameters.return_probs &&
        !params.sampling->return_confidence &&
        params.sampling->parameters.top_k.defined() &&
        params.sampling->parameters.all_valid_small_topk &&
        params.sampling->parameters.max_top_k >= 1 &&
        params.sampling->parameters.max_top_k <= 256 &&
        params.sampling->parameters.do_sample.defined() &&
        requests > 0 && per_req_q > 0 &&
        hidden.size(0) == requests * per_req_q &&
        hidden.scalar_type() == torch::kBFloat16) {
      const auto& sp = params.sampling->parameters;
      const int64_t world = tp_group_->world_size();
      const int64_t k_pad =
          std::min<int64_t>(256, (sp.max_top_k + 1) & ~int64_t{1});
      const bool shapes_ok =
          world * k_pad <= 2048 &&
          sp.top_k.size(0) == requests &&
          sp.do_sample.size(0) == requests &&
          (!sp.top_p.defined() || sp.top_p.size(0) == requests) &&
          (!sp.temperatures.defined() || sp.temperatures.size(0) == requests) &&
          (!sp.unique_token_ids.defined() || sp.unique_token_ids.size(0) == requests);
      if (shapes_ok) {
        const auto dev = hidden.device();
        const torch::Tensor local_logits =
            model_->logits_local(hidden).view({requests, per_req_q, -1});
        torch::Tensor prev_buf = tokens.view({requests, per_req_q})
                                     .select(1, 0)
                                     .to(dev, torch::kInt64)
                                     .contiguous();
        // TP8-synced uniform randoms (16B-aligned row width for custom IPC AG)
        // so every rank updates prev_buf = tok_k identically across steps k=0..q-1.
        const int64_t u_cols = (per_req_q + 3) & ~int64_t{3};
        const auto fp32_opts =
            torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        torch::Tensor u_local = torch::rand({requests, u_cols}, fp32_opts);
        torch::Tensor u_sync;
        if (world > 1) {
          if (auto cag = xllm::musa_allgather_custom(tp_group_, u_local)) {
            u_sync = cag->view({world, requests, u_cols}).select(0, 0).contiguous();
          } else {
            u_sync = tp_group_->allgather_base_sync(u_local)
                         .view({world, requests, u_cols})
                         .select(0, 0)
                         .contiguous();
          }
        } else {
          u_sync = u_local;
        }

        torch::Tensor out_ids = torch::empty(
            {requests, per_req_q},
            torch::TensorOptions().dtype(torch::kInt64).device(dev));
        torch::Tensor out_sids = torch::empty(
            {requests, per_req_q, k_pad},
            torch::TensorOptions().dtype(torch::kInt32).device(dev));
        torch::Tensor out_sprobs =
            torch::empty({requests, per_req_q, k_pad}, fp32_opts);

        for (int64_t k = 0; k < per_req_q; ++k) {
          const torch::Tensor emb = torch::embedding(markov_embed_, prev_buf);
          const torch::Tensor bias =
              torch::nn::functional::linear(emb, markov_head_shard_);
          const torch::Tensor base_k = local_logits.select(1, k);
          torch::Tensor step_logits =
              markov_fp32_logits_
                  ? (base_k.to(torch::kFloat32) + bias.to(torch::kFloat32))
                        .to(torch::kBFloat16)
                        .contiguous()
                  : (base_k + bias).contiguous();

          torch::Tensor packed = kernel::musa::v13_local_penalty_topk_bf16(
              step_logits,
              markov_vocab_offset_,
              k_pad,
              sp.unique_token_ids,
              sp.unique_token_counts,
              sp.unique_token_ids_lens,
              sp.frequency_penalties,
              sp.presence_penalties,
              sp.repetition_penalties,
              sp.temperatures);

          torch::Tensor gathered;
          if (world == 1) {
            gathered = packed.view({1, requests, k_pad, 2});
          } else {
            torch::Tensor packed_2d = packed.view({requests, k_pad * 2});
            if (auto cag = xllm::musa_allgather_custom(tp_group_, packed_2d)) {
              gathered = cag->view({world, requests, k_pad, 2});
            } else {
              gathered = tp_group_->allgather_base_sync(packed_2d)
                             .view({world, requests, k_pad, 2});
            }
          }

          auto [tok_k, sids_k, sprobs_k] =
              kernel::musa::v13_merge_topk_topp_sample(
                  gathered,
                  sp.top_k,
                  sp.top_p,
                  sp.do_sample,
                  u_sync.select(1, k).contiguous());
          out_ids.select(1, k).copy_(tok_k);
          out_sids.select(1, k).copy_(sids_k);
          out_sprobs.select(1, k).copy_(sprobs_k);
          prev_buf = tok_k;
        }

        if (stream.has_value()) {
          stream->record_output(out_ids);
          stream->record_output(out_sids);
          stream->record_output(out_sprobs);
          stream->finish();
        }
        LOG_FIRST_N(INFO, 4)
            << "V41_STOCHASTIC_DRAFT_ACTIVE B=" << requests
            << " n_spec=" << per_req_q << " max_k=" << sp.max_top_k
            << " k_pad=" << k_pad << " world=" << world;
        ModelOutput out;
        out.draft_proposal = DraftProposal(std::move(out_ids));
        out.sparse_target_ids = std::move(out_sids);
        out.sparse_target_probs = std::move(out_sprobs);
        return out;
      }
    }
    if (stream.has_value()) {
      stream->record_output(hidden);
      stream->finish();
    }
    return ModelOutput(hidden);
  }

  ModelOutput write_context_kv(const torch::Tensor& hidden,
                               const torch::Tensor& positions,
                               const torch::Tensor& slots,
                               std::vector<KVCache>& caches,
                               const ModelInputParams& params) override {
    CHECK(model_);
    torch::DeviceGuard guard(device());
    std::optional<MusaModelComputeStream> stream;
    if (util::get_bool_env("XLLM_DSV41_MODEL_NONDEFAULT_STREAM", false)) {
      stream.emplace(device());
    }
    std::function<bool(int64_t)> on_layer_done;
    if (params.parallel.layer_synchronizer != nullptr) {
      auto sync = params.parallel.layer_synchronizer;
      const int32_t dev_idx = device().index();
      on_layer_done = [sync = std::move(sync), dev_idx](int64_t layer_idx) {
        return sync->record_current(layer_idx, dev_idx);
      };
    }
    torch::Tensor projected = model_->write_context_kv(
        hidden, positions, slots, swa_caches(caches), on_layer_done);
    if (!projected.defined()) {
      if (stream.has_value()) {
        stream->finish();
      }
      return ModelOutput();
    }
    if (stream.has_value()) {
      stream->record_output(projected);
      stream->finish();
    }
    return ModelOutput(projected);
  }

  torch::Tensor logits(const torch::Tensor& hidden,
                       const torch::Tensor& selected) override {
    CHECK(model_);
    const torch::Tensor rows =
        selected.defined() && selected.numel() > 0
            ? hidden.index_select(0, selected.to(torch::kInt64))
            : hidden;
    return model_->logits(rows);
  }
  torch::Tensor logits(const torch::Tensor& hidden,
                       const torch::Tensor& selected,
                       torch::Tensor& output) override {
    output = selected.defined() && selected.numel() > 0
                 ? hidden.index_select(0, selected.to(torch::kInt64))
                 : hidden;
    return model_->logits(output);
  }
  torch::Tensor dspark_markov_bias(const torch::Tensor& previous) override {
    if (markov_head_.defined()) {
      return layer::deepseek_v41_markov_bias(
          previous, markov_embed_, markov_head_, markov_fp32_logits_);
    }
    CHECK(markov_head_shard_.defined() && tp_group_ != nullptr);
    CHECK_EQ(previous.dim(), 1);
    const torch::Tensor local_bias = torch::nn::functional::linear(
        torch::embedding(markov_embed_, previous.to(torch::kInt64)),
        markov_head_shard_);
    const torch::Tensor local_out =
        markov_fp32_logits_ ? local_bias.to(torch::kFloat32) : local_bias;
    const int64_t world = tp_group_->world_size();
    const int64_t b = local_out.size(0);
    const int64_t local_v = local_out.size(1);
    return tp_group_->allgather_base_sync(local_out.contiguous())
        .view({world, b, local_v})
        .transpose(0, 1)
        .reshape({b, world * local_v});
  }

  // Wave 5B-6: TP8-sharded fused 5-step Markov greedy sampler (8x less HBM, 0 temp vocab alloc!).
  torch::Tensor dspark_sample_greedy_block(
      const torch::Tensor& base_logits,
      const torch::Tensor& anchor_token_ids) override {
    static const bool fused_markov =
        util::get_bool_env("XLLM_DSV41_FUSED_MARKOV_GREEDY", true);
    if (!fused_markov || !markov_head_shard_.defined() || tp_group_ == nullptr) {
      return {};
    }
    const int64_t B = base_logits.size(0);
    const int64_t n_spec = base_logits.size(1);
    const int64_t world = tp_group_->world_size();
    torch::DeviceGuard guard(base_logits.device());
    torch::Tensor out = torch::empty(
        {B, n_spec}, torch::TensorOptions().dtype(torch::kInt64).device(base_logits.device()));
    torch::Tensor prev = anchor_token_ids.to(torch::kInt64).contiguous();
    for (int64_t k = 0; k < n_spec; ++k) {
      auto [lval, lidx] = kernel::musa::v13_dspark_markov_local_argmax(
          base_logits.select(1, k), prev, markov_embed_, markov_head_shard_,
          markov_vocab_offset_, markov_fp32_logits_);
      // Pack [B, 4] int32 = 16*B bytes (16B aligned for Custom IPC AllGather!):
      // col 0 = float bits of lval, col 1..2 = int64 bits of lidx, col 3 = 0
      torch::Tensor packed = torch::zeros(
          {B, 4}, torch::TensorOptions().dtype(torch::kInt32).device(base_logits.device()));
      packed.select(1, 0).copy_(lval.view(torch::kInt32));
      packed.narrow(1, 1, 2).copy_(lidx.view(torch::kInt32).view({B, 2}));
      torch::Tensor gathered;
      if (auto custom_ag = xllm::musa_allgather_custom(tp_group_, packed)) {
        gathered = custom_ag->view({world, B, 4});
      } else {
        gathered = tp_group_->allgather_base_sync(packed).view({world, B, 4});
      }
      torch::Tensor g_vals = gathered.select(2, 0).transpose(0, 1).contiguous().view(torch::kFloat32);
      torch::Tensor g_idxs = gathered.narrow(2, 1, 2).transpose(0, 1).contiguous().view(torch::kInt64).view({B, world});
      prev = kernel::musa::v13_dspark_reduce_tp_argmax(g_vals, g_idxs);
      out.select(1, k).copy_(prev);
    }
    LOG_FIRST_N(INFO, 2) << "V41_W5B_FUSED_MARKOV_GREEDY_ACTIVE B=" << B
                         << " n_spec=" << n_spec;
    return out;
  }
  bool has_dspark_confidence_head() const override {
    return confidence_weight_.defined();
  }
  torch::Tensor dspark_confidence_probs(
      const torch::Tensor& hidden,
      const torch::Tensor& previous) override {
    CHECK(confidence_weight_.defined());
    CHECK_EQ(hidden.dim(), 3);
    CHECK_EQ(previous.dim(), 2);
    const torch::Tensor features =
        torch::embedding(markov_embed_, previous.to(torch::kInt64));
    return torch::sigmoid(
        torch::nn::functional::linear(torch::cat({hidden, features}, -1),
                                      confidence_weight_)
            .squeeze(-1)
            .to(torch::kFloat32));
  }
  torch::Device device() const override { return options_.device(); }
  const torch::TensorOptions& options() const override { return options_; }
  void prepare_expert_weight(int32_t, const std::vector<int32_t>&) override {
    LOG(FATAL) << "Native DSpark fixed expert ownership";
  }
  void update_expert_weight(int32_t) override {
    LOG(FATAL) << "Native DSpark fixed expert ownership";
  }

 private:
  ProcessGroup* draft_expert_reduction_group() const {
    if (!draft_custom_allreduce_) {
      return ep_group_;
    }
    // This adapter requires CP1/DP1, with TP8 and EP8 in custom mode.
    // Both groups span the same eight ranks in the same order. The existing
    // custom-reduce entry point belongs to tp_group; expert ownership still
    // uses ep_group_, and the replicated shared expert joins after this sum.
    CHECK_EQ(tp_size(), 8);
    CHECK_EQ(ep_size(), tp_size());
    CHECK_EQ(tp_group_->rank(), ep_group_->rank());
    return tp_group_;
  }

  void initialize_draft_collective_policy() const {
    const int32_t policy = static_cast<int32_t>(draft_custom_allreduce_) |
                           (static_cast<int32_t>(static_draft_) << 1) |
                           (static_cast<int32_t>(full_draft_graph_) << 2) |
                           (static_cast<int32_t>(gather_bf16_bits_) << 3) |
                           (static_cast<int32_t>(direct_rope_table_) << 4) |
                           (static_cast<int32_t>(draft_small_commit_) << 5);
    if (tp_group_ != nullptr && tp_size() > 1) {
      torch::Tensor local4 =
          torch::full({4}, policy, options_.dtype(torch::kInt32));
      torch::Tensor peers;
      if (auto custom = musa_allgather_custom(tp_group_, local4)) {
        peers = custom->select(/*dim=*/1, /*index=*/0)
                    .to(torch::kCPU)
                    .contiguous();
      } else {
        peers = tp_group_->allgather_base_sync(local4.narrow(0, 0, 1))
                    .to(torch::kCPU)
                    .contiguous();
      }
      CHECK_EQ(peers.numel(), tp_size());
      const int32_t* policies = peers.data_ptr<int32_t>();
      for (int64_t rank = 0; rank < tp_size(); ++rank) {
        CHECK_EQ(policies[rank], policy)
            << "Native DSpark draft collective policy differs across TP ranks";
      }
    }
    if (draft_custom_allreduce_) {
      CHECK_EQ(tp_size(), 8);
      CHECK_EQ(ep_size(), tp_size());
      CHECK_EQ(tp_group_->rank(), ep_group_->rank());
    }
    LOG(INFO) << "Native V4.1 draft TP/EP custom allreduce="
              << draft_custom_allreduce_ << ", static_inputs=" << static_draft_
              << ", full_draft_graph=" << full_draft_graph_
              << ", small_context_commit=" << draft_small_commit_
              << "; shared expert remains replicated";
  }

  std::string optional_path(const char* name, bool directory) const {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
      return {};
    }
    CHECK(directory ? std::filesystem::is_directory(value)
                    : std::filesystem::is_regular_file(value));
    return value;
  }
  int64_t dp_size() const { return parallel_args_.dp_size(); }

  int64_t tp_size() const {
    return tp_group_ == nullptr ? 1 : tp_group_->world_size();
  }
  int64_t ep_size() const {
    return ep_group_ == nullptr ? 1 : ep_group_->world_size();
  }
  std::vector<torch::Tensor> swa_caches(
      const std::vector<KVCache>& caches) const {
    CHECK_EQ(caches.size(), 3);
    std::vector<torch::Tensor> result;
    result.reserve(3);
    for (const auto& cache : caches) {
      result.emplace_back(
          layer::deepseek_v41_cache_view(cache.get_swa_cache()));
    }
    return result;
  }
  layer::DeepseekV41DecoderConfig layer_config(int64_t index) const {
    layer::DeepseekV41DecoderConfig result;
    auto& attention = result.attention;
    attention.layer = index;
    attention.mode = layer::DeepseekV41AttentionMode::SWA;
    attention.ratio = 0;
    attention.source_layer = -1;
    attention.heads = args_.n_heads() / tp_size();
    attention.groups = args_.o_groups() / tp_size();
    attention.output_rank = args_.o_lora_rank();
    attention.window = args_.window_size();
    attention.epsilon = args_.rms_norm_eps();
    attention.scale = std::pow(static_cast<double>(args_.head_dim()), -.5);
    attention.dense_prequant_directory = dense_prequant_path_;
    attention.direct_rope_table = direct_rope_table_;
    attention.draft_small_commit = draft_small_commit_;
    attention.sparse_library_path = sparse_path_;
    result.sinkhorn_iterations = args_.hc_sinkhorn_iters();
    result.hc_epsilon = args_.hc_eps();
    result.mhc_prenorm_directory = mhc_path_;
    auto& moe = result.moe;
    moe.expert_format = expert_format_;
    moe.w4a8_so_path = w4a8_path_;
    moe.fp4_mate_dir = fp4_mate_dir_;
    moe.fp4_m32_so_path = fp4_m32_so_path_;
    moe.dense_prequant_directory = dense_prequant_path_;
    moe.w4a8_static_activation =
        (expert_format_ == layer::DeepseekV41ExpertFormat::W4AFP8_MT) &&
        util::get_bool_env("XLLM_DSV41_W4A8_STATIC_ACTIVATION", false);
    moe.w4a8_valid_prefix_swiglu =
        util::get_bool_env("XLLM_DSV41_W4A8_VALID_PREFIX_SWIGLU", false);
    moe.dense = false;
    moe.dp_moe = dp_size() > 1;
    moe.first_expert = (ep_group_ == nullptr ? 0 : ep_group_->rank()) *
                       (args_.n_routed_experts() / ep_size());
    moe.topk = args_.num_experts_per_tok();
    moe.normalize = args_.norm_topk_prob();
    moe.scale = args_.routed_scaling_factor();
    moe.limit = args_.swiglu_limit();
    moe.image_token_id = args_.image_token_id();
    // Reuse the already checked 1..6-row BF16 attention / FP32 expert
    // reductions. Keep the replicated shared expert outside the EP sum.
    result.decode_tp_custom_allreduce = draft_custom_allreduce_;
    result.verify_custom_allreduce = draft_custom_allreduce_;
    moe.decode_ep_custom_allreduce = draft_custom_allreduce_;
    moe.verify_custom_allreduce = draft_custom_allreduce_;
    return result;
  }
  layer::DeepseekV41DecoderWeights layer_weights(
      const DeepseekV41Checkpoint& checkpoint,
      const layer::DeepseekV41DecoderConfig& config) const {
    const int64_t index = config.attention.layer;
    const std::string prefix = "mtp." + std::to_string(index) + ".";
    const std::string attention = prefix + "attn.";
    layer::DeepseekV41DecoderWeights weights;
    auto& attn = weights.attention;
    if (!dense_prequant_path_.empty()) {
      attn.projection_fp8_scales.resize(7);
    }
    const auto projection = [&](const std::string& name,
                                size_t index,
                                std::optional<int64_t> dim = std::nullopt) {
      if (dense_prequant_path_.empty()) {
        return checkpoint.dense(name, dim);
      }
      auto [weight, scale] = checkpoint.dense_fp8(name, dim);
      attn.projection_fp8_scales[index] = std::move(scale);
      return weight;
    };
    attn.projection = {
        projection(attention + "wq_a", 0),
        checkpoint.copy(attention + "q_norm.weight", torch::kBFloat16),
        projection(attention + "wq_b", 2, /*shard_dim=*/0),
        projection(attention + "wkv", 3),
        checkpoint.copy(attention + "kv_norm.weight", torch::kBFloat16),
        (!dense_prequant_path_.empty() &&
         util::get_int_env("XLLM_DSV41_W6M_HW_FP8_ATTN", 0) != 0)
            ? projection(attention + "wo_a", 5, /*shard_dim=*/0)
            : checkpoint.dense(attention + "wo_a", /*shard_dim=*/0),
        projection(attention + "wo_b", 6, /*shard_dim=*/1)};
    const std::string sink_name = checkpoint.has(attention + "attn_sink")
                                      ? attention + "attn_sink"
                                      : attention + "attn_sink.weight";
    attn.sink = checkpoint.copy(sink_name, torch::kFloat32, /*shard_dim=*/0);
    const bool full =
        config.attention.mode == layer::DeepseekV41AttentionMode::FULL;
    if (full ||
        config.attention.mode == layer::DeepseekV41AttentionMode::REINDEX) {
      const std::string idx = attention + "indexer.";
      attn.indexer = {
          checkpoint.dense(idx + "wq_b"),
          checkpoint.copy(idx + "weights_proj.weight", torch::kBFloat16)};
      if (full) {
        attn.indexer.reserve(4);
        attn.indexer.emplace_back(
            checkpoint.copy(idx + "wk.weight", torch::kBFloat16));
        attn.indexer.emplace_back(
            checkpoint.copy(idx + "k_norm.weight", torch::kBFloat16));
        const bool pooled = config.attention.ratio == 2;
        attn.compressor_kv =
            checkpoint.copy(attention + "compressor.wkv.weight",
                            pooled ? torch::kFloat32 : torch::kBFloat16);
        attn.compressor_norm = checkpoint.copy(
            attention + "compressor.norm.weight", torch::kBFloat16);
        if (pooled) {
          attn.compressor_gate = checkpoint.copy(
              attention + "compressor.wgate.weight", torch::kFloat32);
        }
      }
    }
    weights.input_norm =
        checkpoint.copy(prefix + "attn_norm.weight", torch::kBFloat16);
    weights.post_attention_norm =
        checkpoint.copy(prefix + "ffn_norm.weight", torch::kBFloat16);
    int32_t hc_index = 0;
    for (const char* part : {"attn", "ffn"}) {
      for (const char* term : {"fn", "scale", "base"}) {
        weights.hyper_connection[hc_index++] = checkpoint.copy(
            prefix + "hc_" + part + "_" + term, torch::kFloat32);
      }
    }
    const std::string ffn = prefix + "ffn.";
    const std::string shared = config.moe.dense ? ffn : ffn + "shared_experts.";
    auto& moe = weights.moe;
    if (dense_prequant_path_.empty()) {
      moe.shared = {checkpoint.dense(shared + "w1"),
                    checkpoint.dense(shared + "w3"),
                    checkpoint.dense(shared + "w2")};
    } else {
      moe.shared.reserve(3);
      moe.shared_fp8_scales.reserve(3);
      const std::array<const char*, 3> names = {"w1", "w3", "w2"};
      for (size_t projection = 0; projection < names.size(); ++projection) {
        const std::optional<int64_t> dim =
            config.moe.shared_expert_tp_reduce
                ? std::optional<int64_t>{projection == 2 ? 1 : 0}
                : std::nullopt;
        auto [weight, scale] =
            checkpoint.dense_fp8(shared + names[projection], dim);
        moe.shared.emplace_back(std::move(weight));
        moe.shared_fp8_scales.emplace_back(std::move(scale));
      }
    }
    if (config.moe.shared_expert_tp_reduce && dense_prequant_path_.empty()) {
      const int64_t intermediate = moe.shared[0].size(0);
      CHECK_EQ(intermediate % tp_size(), 0);
      const int64_t local_intermediate = intermediate / tp_size();
      CHECK_EQ(local_intermediate % 32, 0)
          << "Shared-expert TP slices must align activation quant groups";
      const int64_t start = tp_group_->rank() * local_intermediate;
      moe.shared[0] =
          moe.shared[0].narrow(0, start, local_intermediate).contiguous();
      moe.shared[1] =
          moe.shared[1].narrow(0, start, local_intermediate).contiguous();
      moe.shared[2] =
          moe.shared[2].narrow(1, start, local_intermediate).contiguous();
    }
    if (!config.moe.dense) {
      moe.gate = checkpoint.copy(ffn + "gate.weight", torch::kBFloat16);
      moe.bias = checkpoint.copy(ffn + "gate.bias", torch::kFloat32);
      if (checkpoint.has(ffn + "gate.bias_vl")) {
        moe.vision_bias =
            checkpoint.copy(ffn + "gate.bias_vl", torch::kFloat32);
      }
      if (config.moe.expert_format ==
          layer::DeepseekV41ExpertFormat::W4AFP8_MT) {
        if (config.moe.w4a8_static_activation) {
          moe.expert_input_scale = {
              checkpoint.int4_input_scale(ffn + "experts",
                                          {"w1", "w3"},
                                          config.moe.first_expert,
                                          args_.n_routed_experts() / ep_size()),
              checkpoint.int4_input_scale(
                  ffn + "experts",
                  {"w2"},
                  config.moe.first_expert,
                  args_.n_routed_experts() / ep_size())};
        }
        std::tie(moe.expert[0], moe.scale[0]) =
            checkpoint.int4_experts(ffn + "experts",
                                    {"w1", "w3"},
                                    config.moe.first_expert,
                                    args_.n_routed_experts() / ep_size());
        std::tie(moe.expert[1], moe.scale[1]) =
            checkpoint.int4_experts(ffn + "experts",
                                    {"w2"},
                                    config.moe.first_expert,
                                    args_.n_routed_experts() / ep_size());
      } else if (config.moe.expert_format ==
                 layer::DeepseekV41ExpertFormat::NATIVE_FP4_MATE) {
        std::tie(moe.expert[0], moe.scale[0], moe.epilogue[0]) =
            checkpoint.fp4_experts(ffn + "experts",
                                   {"w1", "w3"},
                                   config.moe.first_expert,
                                   args_.n_routed_experts() / ep_size());
        std::tie(moe.expert[1], moe.scale[1], moe.epilogue[1]) =
            checkpoint.fp4_experts(ffn + "experts",
                                   {"w2"},
                                   config.moe.first_expert,
                                   args_.n_routed_experts() / ep_size());
        LOG_FIRST_N(INFO, 2) << "V41_DSPARK_NATIVE_FP4_LOADED first="
                             << config.moe.first_expert
                             << " count=" << (args_.n_routed_experts() / ep_size());
      } else {
        constexpr std::array<const char*, 3> kExpertProjection = {
            "w1", "w3", "w2"};
        for (int32_t i = 0; i < 3; ++i) {
          std::tie(moe.expert[i], moe.scale[i]) =
              checkpoint.experts(ffn + "experts",
                                 kExpertProjection[i],
                                 config.moe.first_expert,
                                 args_.n_routed_experts() / ep_size());
        }
      }
    }
    return weights;
  }

  ModelArgs args_;
  torch::TensorOptions options_;
  ParallelArgs parallel_args_;
  ProcessGroup* tp_group_;
  ProcessGroup* ep_group_;
  ProcessGroup* dp_group_;
  std::string w4a8_path_;
  std::string fp4_mate_dir_;
  std::string fp4_m32_so_path_;
  bool expert_format_explicit_ = false;
  layer::DeepseekV41ExpertFormat expert_format_ =
      layer::DeepseekV41ExpertFormat::W4AFP8_MT;
  std::string dense_prequant_path_;
  std::string mhc_path_;
  std::string sparse_path_;
  bool draft_custom_allreduce_ = false;
  bool static_draft_ = false;
  bool full_draft_graph_ = false;
  bool markov_fp32_logits_ = false;
  bool gather_bf16_bits_ = false;
  bool direct_rope_table_ = false;
  bool draft_small_commit_ = false;
  torch::Tensor markov_embed_;
  torch::Tensor markov_head_;
  torch::Tensor markov_head_shard_;
  int64_t markov_vocab_offset_ = 0;
  torch::Tensor confidence_weight_;
  struct MarkovGraphEntry {
    torch::Tensor static_hidden;
    torch::Tensor static_prev;
    torch::Tensor static_token_ids;
    torch::Tensor static_packed;
    std::unique_ptr<MusaGraphHandle> graph;
  };
  std::unordered_map<uint64_t, std::unique_ptr<MarkovGraphEntry>> markov_graphs_;
  std::optional<c10::musa::MUSAStream> markov_cap_stream_;
  std::optional<c10::musa::MempoolId_t> markov_graph_pool_;
  std::unique_ptr<layer::DeepseekV41DraftModel> model_;
  std::unique_ptr<layer::DeepseekV41DraftGraph> draft_graph_;
};
inline const bool kDeepseekV41NativeDraftRegistered = []() {
  ModelRegistry::register_causallm_factory(
      "deepseek_v41_dspark", [](const ModelContext& context) {
        auto model = std::make_unique<DeepseekV41NativeDraftCausalLM>(context);
        model->eval();
        return model;
      });
  return true;
}();
}  // namespace xllm
