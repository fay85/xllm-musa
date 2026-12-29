/* Copyright 2026 The xLLM Authors.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
==============================================================================*/
#pragma once

#include <glog/logging.h>
#include <torch/torch.h>
#include <torch/utils.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/profile_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/causal_lm.h"
#include "core/framework/model_context.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "core/layers/common/rotary_embedding_util.h"
#include "core/layers/musa/deepseek_v41/batch_metadata.h"
#include "core/layers/musa/deepseek_v41/decode_graph.h"
#include "core/layers/musa/deepseek_v41/dp_context.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/layers/musa/deepseek_v41/engram_embedding.h"
#include "core/layers/musa/deepseek_v41/engram_hash.h"
#include "core/layers/musa/deepseek_v41/prefix_checkpoint.h"
#include "core/layers/musa/deepseek_v41/request_metadata.h"
#include "core/layers/musa/deepseek_v41/state_checkpoint.h"
#include "core/layers/musa/deepseek_v41/text_model.h"
#include "core/platform/musa/musa_model_compute_stream.h"
#include "core/util/env_var.h"
#include "models/llm/musa/deepseek_v41_checkpoint.h"
#include "models/model_registry.h"

namespace xllm {

// Original/W4AFP8-mt 1017 text target, eager C1, with the same C++
// scheduler/physical KV cache/Mooncake contract as the Python route. This model
// owns its loader, embedding, decoder iteration, Engram state and LM head. No
// Python model callback is used. Offline tokenizer-derived metadata is a small
// sidecar.
class DeepseekV41NativeCausalLM final : public CausalLM {
 public:
  explicit DeepseekV41NativeCausalLM(const ModelContext& context)
      : args_(context.get_model_args()),
        options_(context.get_tensor_options()),
        parallel_args_(context.get_parallel_args()),
        tp_group_(context.get_parallel_args().tp_group_),
        ep_group_(context.get_parallel_args().moe_ep_group_),
        dp_group_(context.get_parallel_args().dp_local_process_group_) {
    CHECK_EQ(args_.model_type(), "deepseek_v41");
    CHECK(options_.device().type() == torch::kPrivateUse1);
    CHECK_EQ(options_.dtype().toScalarType(), torch::kBFloat16);
    CHECK_EQ(parallel_args_.cp_size(), 1);
    CHECK(dp_size() == 1 ||
          (tp_size() == 1 && ep_size() == dp_size() && dp_group_ != nullptr &&
           ep_group_ != nullptr && dp_group_->world_size() == dp_size() &&
           dp_group_->rank() == ep_group_->rank()))
        << "Native V4.1 supports DP1/TP8/EP8 or Pack #9-style DP8-Attn + EP8-MoE";
    CHECK(!ExecutionConfig::get_instance().enable_graph());
    replicated_attention_ =
        util::get_bool_env("XLLM_DSV41_REPLICATED_ATTENTION", false);
    owner_attention_ = util::get_bool_env("XLLM_DSV41_OWNER_DEEPEP_LL", false);
    owner_gather_outside_graph_ =
        util::get_bool_env("XLLM_DSV41_OWNER_GATHER_OUTSIDE_GRAPH", false);
    CHECK(!owner_gather_outside_graph_ || owner_attention_);
    CHECK(!owner_attention_ || replicated_attention_);
    native_dspark_ = util::get_bool_env("XLLM_DSV41_DSPARK_NATIVE", false);
    gather_bf16_bits_ =
        util::get_bool_env("XLLM_DSV41_GATHER_BF16_BITS", false);
    direct_rope_table_ =
        util::get_bool_env("XLLM_DSV41_DIRECT_ROPE_TABLE", false);
    CHECK(!gather_bf16_bits_ ||
          (tp_size() == 8 && musa_custom_allreduce_enabled(tp_group_)))
        << "BF16 bit gather requires the initialized TP8 custom communicator";

    const char* dense_prequant = std::getenv("XLLM_DSV41_DENSE_PREQUANT_DIR");
    if (dense_prequant != nullptr) {
      dense_prequant_path_ = dense_prequant;
      CHECK(!dense_prequant_path_.empty());
      CHECK(std::filesystem::is_regular_file(
          std::filesystem::path(dense_prequant_path_) / "export_summary.json"));
      LOG(INFO) << "Native V4.1 preserves FP8 dense weights/scales; AOT="
                << dense_prequant_path_;
    }

    selective_spec_commit_ =
        util::get_bool_env("XLLM_DSV41_SPEC_SELECTIVE_COMMIT", false);
    CHECK(!selective_spec_commit_ || native_dspark_);
    fused_spec_snapshot_ =
        util::get_bool_env("XLLM_DSV41_FUSED_SPEC_SNAPSHOT", false);
    CHECK(!fused_spec_snapshot_ || selective_spec_commit_);
    verify_custom_allreduce_ =
        util::get_bool_env("XLLM_DSV41_VERIFY_CUSTOM_AR", false);
    CHECK(!verify_custom_allreduce_ ||
          (native_dspark_ &&
           util::get_bool_env("XLLM_MUSA_ENABLE_TP_CUSTOM_AR", true) &&
           util::get_bool_env("XLLM_DSV41_DECODE_EP_CUSTOM_AR", false)))
        << "Verification custom reduction requires native DSpark and both "
           "validated TP/EP custom policies";

    full_decode_graph_ =
        util::get_bool_env("XLLM_DSV41_FULL_DECODE_GRAPH", false);
    static_decode_ = full_decode_graph_ ||
                     util::get_bool_env("XLLM_DSV41_STATIC_DECODE", false);
    decode_3072_bucket_ =
        util::get_bool_env("XLLM_DSV41_DECODE_3072_BUCKET", false);
    CHECK(!decode_3072_bucket_ || full_decode_graph_);
    decode_21504_bucket_ =
        util::get_bool_env("XLLM_DSV41_DECODE_21504_BUCKET", false);
    CHECK(!decode_21504_bucket_ || full_decode_graph_);
    decode_41216_bucket_ =
        util::get_bool_env("XLLM_DSV41_DECODE_41216_BUCKET", false);
    CHECK(!decode_41216_bucket_ || full_decode_graph_);
    decode_long_buckets_ =
        decode_41216_bucket_ &&
        util::get_bool_env("XLLM_DSV41_DECODE_LONG_BUCKETS", true);
    if (static_decode_) {
      CHECK(!native_dspark_ ||
            (selective_spec_commit_ &&
             (verify_custom_allreduce_ || dp_size() > 1)))
          << "Static verification requires selective cache commit and "
             "the validated multirow TP/EP custom communicator";
      CHECK(util::get_bool_env("XLLM_DSV41_DECODE_FUSED_SWA_READ", false));
      CHECK(util::get_bool_env("XLLM_DSV41_DECODE_CACHE_READ_REUSE", false));
      CHECK(!util::get_bool_env("XLLM_DSV41_DECODE_FFN_TAIL_GRAPH", false));
      CHECK(util::get_bool_env("XLLM_DSV41_MODEL_NONDEFAULT_STREAM", false));
    }
    const int64_t speculative_tokens =
        SpeculativeConfig::get_instance().num_speculative_tokens();
    CHECK(speculative_tokens == 0 ||
          (native_dspark_ && speculative_tokens <= 7));
    if (speculative_tokens > 0) {
      CHECK(args_.layers_to_capture() == std::vector<int32_t>({37, 38, 39}));
      CHECK_EQ(args_.n_layers(), 40);
    }
    CHECK(!context.get_speculative_runtime_config().is_draft_engine);
    CHECK_EQ(args_.hc_mult(), 4);
    CHECK_EQ(args_.n_shared_experts(), 1);
    CHECK_EQ(args_.scoring_func(), "sqrtsoftplus");
    CHECK_GT(args_.n_layers(), 0);
    CHECK_GE(args_.compress_ratios().size(),
             static_cast<size_t>(args_.n_layers()));
    CHECK_GT(args_.head_dim(), 0);
    CHECK_EQ(args_.n_heads() % tp_size(), 0);
    CHECK_EQ(args_.o_groups() % tp_size(), 0);
    CHECK_EQ(args_.n_routed_experts() % ep_size(), 0);
    CHECK_EQ(ep_size(), parallel_args_.ep_size());
    CHECK_EQ(tp_size() * dp_size(), parallel_args_.world_size());
    const char* cache_mode = std::getenv("XLLM_DSV41_MUSA_ATTENTION_QUANT");
    CHECK(cache_mode != nullptr &&
          std::string_view(cache_mode) == "original_qdq")
        << "Native V4.1 requires the original-QDQ BF16 index cache carrier";
    const char* score_directory = std::getenv("XLLM_DSV41_INDEXER_AOT_DIR");
    if (score_directory != nullptr) {
      indexer_aot_path_ = score_directory;
      CHECK(std::filesystem::is_regular_file(
          std::filesystem::path(indexer_aot_path_) / "manifest.json"));
      CHECK_EQ(args_.index_n_heads(), 32);
      CHECK_EQ(args_.index_head_dim(), 128);
    }
    const char* engram_directory = std::getenv("XLLM_DSV41_ENGRAM_AOT_DIR");
    const char* hash_directory = std::getenv("XLLM_DSV41_ENGRAM_HASH_AOT_DIR");
    if (hash_directory != nullptr) {
      engram_hash_aot_path_ = hash_directory;
      CHECK(std::filesystem::is_regular_file(
          std::filesystem::path(engram_hash_aot_path_) / "manifest.json"));
      CHECK_EQ(args_.engram_layer_ids().size(), 2);
      CHECK_EQ(args_.engram_max_ngram_size(), 4);
      CHECK_EQ(args_.engram_n_heads(), 8);
    }
    if (engram_directory != nullptr) {
      engram_aot_path_ = engram_directory;
      CHECK(std::filesystem::is_regular_file(
          std::filesystem::path(engram_aot_path_) / "manifest.json"));
      CHECK_EQ(args_.engram_head_dim(), 256);
    }
    const char* sparse_library = std::getenv("XLLM_DSV41_MATE_SPARSE_SO");
    // Target and draft can have different head counts. Keep the draft's H8
    // library unchanged when the target uses replicated H64 attention.
    const char* target_sparse_library =
        std::getenv("XLLM_DSV41_TARGET_MATE_SPARSE_SO");
    const bool query_partition =
        util::get_bool_env("XLLM_DSV41_PREFILL_QUERY_PARTITION", false);
    CHECK(!query_partition || (is_prefill_role_mode() &&
                               ((replicated_attention_ && target_sparse_library != nullptr) ||
                                (!replicated_attention_ && sparse_library != nullptr))))
        << "Query partition requires an exclusively PD Prefill role and H64 "
           "target library; draft H8 and auxiliary-state capture are unchanged";
    CHECK(!replicated_attention_ || !native_dspark_ || query_partition ||
          dp_size() > 1 ||
          (selective_spec_commit_ && verify_custom_allreduce_ &&
           target_sparse_library != nullptr))
        << "Replicated speculative target requires selective cache commit, "
           "verification reduction, and a target-only H64 sparse library; "
           "the draft keeps its independent H8 attention";
    if (target_sparse_library != nullptr) {
      CHECK_NE(target_sparse_library[0], '\0');
      sparse_library = target_sparse_library;
    }
    if (sparse_library != nullptr) {
      sparse_path_ = sparse_library;
      CHECK(std::filesystem::is_regular_file(sparse_path_));
      CHECK_EQ(args_.n_heads() / attention_tp_size(),
               (replicated_attention_ || attention_tp_size() == 1) ? 64 : 8);
      CHECK_EQ(args_.head_dim(), 512);
    }
    const char* mhc_directory = std::getenv("XLLM_DSV41_MATE_MHC_DIR");
    if (mhc_directory != nullptr) {
      mhc_path_ = mhc_directory;
      for (const char* filename :
           {"libdeepseek_v41_mhc_m32.so", "libdeepseek_v41_mhc_m64.so"}) {
        CHECK(std::filesystem::is_regular_file(
            std::filesystem::path(mhc_path_) / filename));
      }
    }
    mhc_dot_sinkhorn_path_ =
        util::get_optional_string_env("XLLM_DSV41_MHC_DOT_SINKHORN_DIR")
            .value_or("");
    if (!mhc_dot_sinkhorn_path_.empty()) {
      for (const char* filename :
           {"libsg_mhc_dot160.so", "reduce.mubin", "manifest.json"}) {
        CHECK(std::filesystem::is_regular_file(
            std::filesystem::path(mhc_dot_sinkhorn_path_) / filename));
      }
      std::ifstream manifest_file(mhc_dot_sinkhorn_path_ + "/manifest.json");
      CHECK(manifest_file.good());
      const auto manifest = nlohmann::json::parse(manifest_file);
      const auto& constants = manifest.at("reduce_constants");
      CHECK_EQ(constants.at("EPS").get<float>(), args_.rms_norm_eps());
      CHECK_EQ(constants.at("HC_EPS").get<float>(), args_.hc_eps());
      CHECK_EQ(constants.at("SINKHORN_ITERS").get<int64_t>(),
               args_.hc_sinkhorn_iters());
      CHECK_EQ(constants.at("NUM_SLICES").get<int64_t>(), 160);
    }
    if (const char* fp4_dir = std::getenv("XLLM_DSV41_FP4_MATE_DIR");
        fp4_dir != nullptr && fp4_dir[0] != '\0') {
      CHECK(std::filesystem::is_regular_file(
          std::filesystem::path(fp4_dir) / "provider-progress.json"))
          << "XLLM_DSV41_FP4_MATE_DIR missing provider-progress.json: "
          << fp4_dir;
      fp4_mate_dir_ = fp4_dir;
    }
    if (const char* fp4_m32 = std::getenv("XLLM_DSV41_FP4_M32_SO");
        fp4_m32 != nullptr && fp4_m32[0] != '\0') {
      CHECK(std::filesystem::is_regular_file(fp4_m32))
          << "XLLM_DSV41_FP4_M32_SO does not exist: " << fp4_m32;
      fp4_m32_so_path_ = fp4_m32;
    }
    const char* expert_format = std::getenv("XLLM_DSV41_EXPERT_FORMAT");
    const bool is_auto =
        (expert_format == nullptr || expert_format[0] == '\0' ||
         std::string_view(expert_format) == "auto");
    expert_format_explicit_ = !is_auto;
    const std::string& qm = context.get_quant_args().quant_method();
    const std::string default_format =
        (qm == "w4afp8")
            ? "w4afp8_mt"
            : ((!fp4_mate_dir_.empty() || !fp4_m32_so_path_.empty())
                   ? "native_fp4"
                   : (std::getenv("XLLM_DSV41_MATE_W4A8_SO") != nullptr
                          ? "w4afp8_mt"
                          : "original_fp4"));
    const std::string_view format =
        is_auto ? std::string_view(default_format)
                : std::string_view(expert_format);
    CHECK(format == "original_fp4" || format == "w4afp8_mt" ||
          format == "native_fp4")
        << "Unsupported XLLM_DSV41_EXPERT_FORMAT: " << format;
    if (format == "w4afp8_mt") {
      expert_format_ = layer::DeepseekV41ExpertFormat::W4AFP8_MT;
      const char* gemm = std::getenv("XLLM_DSV41_MATE_W4A8_SO");
      if (gemm != nullptr && gemm[0] != '\0') {
        CHECK(std::filesystem::is_regular_file(gemm))
            << "XLLM_DSV41_MATE_W4A8_SO does not exist: " << gemm;
        w4a8_path_ = gemm;
      } else {
        LOG(WARNING)
            << "XLLM_DSV41_MATE_W4A8_SO not set; using built-in pure-MUSA "
               "W4A8 fallback GEMM (set XLLM_DSV41_MATE_W4A8_SO for MATE "
               "S4FP8 TensorCore speed).";
      }
    } else if (format == "native_fp4") {
      expert_format_ = layer::DeepseekV41ExpertFormat::NATIVE_FP4_MATE;
      CHECK(!fp4_mate_dir_.empty() || !fp4_m32_so_path_.empty())
          << "native_fp4 requires XLLM_DSV41_FP4_MATE_DIR and/or "
             "XLLM_DSV41_FP4_M32_SO";
      LOG(INFO) << "Native V4.1 selected NATIVE_FP4_MATE (mate_dir="
                << fp4_mate_dir_ << ", m32_so=" << fp4_m32_so_path_ << ")";
    } else {
      const char* bmm = std::getenv("XLLM_DSV41_MATE_BMM_SO");
      CHECK(bmm != nullptr && std::filesystem::is_regular_file(bmm))
          << "Original FP4 requires the frozen MATE BF16 BMM adapter";
      bmm_path_ = bmm;
    }
  }

  void load_model(std::unique_ptr<ModelLoader> loader) override {
    CHECK(loader != nullptr);
    CHECK(!model_);
    torch::DeviceGuard guard(device());
    torch::NoGradGuard no_grad;
    initialize_speculative_commit_policy();
    initialize_attention_replication_policy();
    initialize_decode_ep_policy();
    initialize_ffn_tail_graph_policy();
    initialize_shared_expert_tp_policy();
    initialize_gate_cache_policy();
    initialize_decode_batch_policy();
    initialize_bounded_replay_policy();
    initialize_owner_deepep_policy();
    const bool allow_2048 =
        util::get_bool_env("XLLM_DSV41_PREFILL_ALLOW_2048", false);
    const bool allow_4096 =
        util::get_bool_env("XLLM_DSV41_PREFILL_ALLOW_4096", false);
    const bool allow_8192 =
        util::get_bool_env("XLLM_DSV41_PREFILL_ALLOW_8192", false);
    const bool allow_10240 =
        util::get_bool_env("XLLM_DSV41_PREFILL_ALLOW_10240", false);
    const bool allow_16384 =
        util::get_bool_env("XLLM_DSV41_PREFILL_ALLOW_16384", false);
    CHECK_LE(allow_2048 + allow_4096 + allow_8192 + allow_10240 + allow_16384, 1)
        << "Select one opt-in prefill capacity";
    const int64_t max_16k =
        util::get_bool_env("XLLM_DSV41_PREFILL_ALLOW_65536", false) ? 65536 :
        util::get_bool_env("XLLM_DSV41_PREFILL_ALLOW_32768", false) ? 32768 :
        util::get_bool_env("XLLM_DSV41_PREFILL_ALLOW_24576", false) ? 24576 : 16384;
    const int64_t selected_rows = 2048 * allow_2048 + 4096 * allow_4096 +
                                  8192 * allow_8192 + 10240 * allow_10240 +
                                  max_16k * allow_16384;
    if (is_prefill_role_mode()) {
      prefill_row_limit_ =
          std::max(selected_rows, layer::kDeepseekV41PrefillTileRows);
      CHECK(prefill_row_limit_ == layer::kDeepseekV41PrefillTileRows ||
            ((bounded_replay_ || dp_size() > 1) &&
             (util::get_bool_env("XLLM_DSV41_PREFILL_QUERY_PARTITION", false) ||
              is_single_node_hybrid()) &&
             !owner_attention_ && !deep_ep_ll_))
          << "Wide prefill requires the C1 PD P query-partition or single-node hybrid replay path";
    } else {
      const int64_t default_single_limit =
          (!owner_attention_ && !deep_ep_ll_)
              ? (indexer_aot_path_.empty() ? 1024 : 4096)
              : layer::kDeepseekV41PrefillTileRows;
      int64_t single_limit =
          selected_rows > 0 ? selected_rows : default_single_limit;
      if (const char* env_limit = std::getenv("XLLM_DSV41_PREFILL_ROW_LIMIT");
          env_limit != nullptr && env_limit[0] != '\0') {
        single_limit = std::max<int64_t>(
            layer::kDeepseekV41PrefillTileRows, std::atoll(env_limit));
      }
      prefill_row_limit_ =
          std::max(single_limit, layer::kDeepseekV41PrefillTileRows);
    }
    DeepseekV41Checkpoint checkpoint(
        loader->get_state_dicts(),
        options_,
        tp_group_ == nullptr ? 0 : tp_group_->rank(),
        tp_size());
    const bool has_int4_experts =
        checkpoint.has("layers.0.ffn.experts.0.w1.weight_scale_inv");
    const bool has_fp4_scales =
        checkpoint.has("layers.0.ffn.experts.0.w1.scale");
    if (!expert_format_explicit_ && !has_int4_experts && has_fp4_scales &&
        (!fp4_mate_dir_.empty() || !fp4_m32_so_path_.empty())) {
      expert_format_ = layer::DeepseekV41ExpertFormat::NATIVE_FP4_MATE;
    } else if (!expert_format_explicit_ && has_int4_experts) {
      expert_format_ = layer::DeepseekV41ExpertFormat::W4AFP8_MT;
    }
    CHECK_EQ(has_int4_experts,
             expert_format_ == layer::DeepseekV41ExpertFormat::W4AFP8_MT)
        << "Checkpoint expert encoding does not match XLLM_DSV41_EXPERT_FORMAT";
    if (expert_format_ == layer::DeepseekV41ExpertFormat::NATIVE_FP4_MATE) {
      CHECK(has_fp4_scales)
          << "NATIVE_FP4_MATE requires official UE8M0 .scale tensors";
    }
    std::vector<layer::DeepseekV41DecoderConfig> configs;
    std::vector<layer::DeepseekV41DecoderWeights> weights;
    configs.reserve(args_.n_layers());
    weights.reserve(args_.n_layers());
    engram_tables_.resize(args_.n_layers());
    engram_indices_.resize(args_.n_layers(), -1);
    prepare_engram_assets(loader->model_weights_path(), checkpoint);
    int64_t source = -1;
    for (int64_t index = 0; index < args_.n_layers(); ++index) {
      if (contains(args_.kv_source_layer_ids(), index)) {
        source = index;
      }
      auto config = layer_config(index, source);
      weights.emplace_back(layer_weights(checkpoint, config));
      configs.emplace_back(std::move(config));
      LOG(INFO) << "Native V4.1 loaded decoder layer " << index;
    }
    std::string head_name;
    for (const char* name : {"lm_head.weight",
                             "model.lm_head.weight",
                             "model.head.weight",
                             "head.weight"}) {
      if (checkpoint.has(name)) {
        head_name = name;
        break;
      }
    }
    CHECK(!head_name.empty());
    auto [plain_rope, compressed_rope] = rope_tables();
    model_ = std::make_unique<layer::DeepseekV41TextModel>(
        std::move(configs),
        std::move(weights),
        checkpoint.copy("embed.weight", torch::kBFloat16, /*shard_dim=*/1),
        checkpoint.copy("norm.weight", torch::kBFloat16),
        checkpoint.copy(head_name, torch::kBFloat16, /*shard_dim=*/0),
        std::move(plain_rope),
        std::move(compressed_rope),
        tp_group_,
        expert_reduction_group(),
        bounded_replay_,
        replicated_attention_,
        owner_attention_,
        gather_bf16_bits_,
        util::get_bool_env("XLLM_DSV41_PREFILL_RESIDUAL_PARTITION", false));
    if (static_decode_) {
      std::vector<int64_t> ratios;
      ratios.reserve(args_.n_layers());
      for (int64_t layer = 0; layer < args_.n_layers(); ++layer) {
        ratios.emplace_back(args_.compress_ratios()[layer]);
      }
      decode_graph_ = std::make_unique<layer::DeepseekV41DecodeGraph>(
          std::move(ratios),
          owner_attention_ ? std::function<void()>(
                                 [this]() { deep_ep_ll_->reset_for_capture(); })
                           : std::function<void()>{},
          decode_3072_bucket_,
          decode_21504_bucket_,
          decode_41216_bucket_,
          decode_long_buckets_);
      CHECK(native_dspark_ || args_.layers_to_capture().empty());
      LOG(INFO) << "Native V4.1 fixed-capacity Decode/verify enabled, graph="
                << full_decode_graph_ << ", B=1.." << (dp_size() > 1 ? 8 : 64)
                << ", rows=1.." << (dp_size() > 1 ? 48 : 384) << ", capacities="
                << (decode_3072_bucket_ ? "512/3072/4096" : "512/4096")
                << (decode_21504_bucket_ ? "/21504" : "")
                << (decode_41216_bucket_ ? "/33792/34816/41216" : "")
                << (decode_long_buckets_ ? "/65536/114688/163840(lazy)" : "")
                << "; Prefill stays eager";
    }
    if (!args_.layers_to_capture().empty()) {
      // W7B_P2_AUX_CAP2048: support up to 16 packed prefill tails (16*128=2048)
      const int64_t aux_max_tokens =
          bounded_replay_
              ? (util::get_bool_env("XLLM_DSV41_W7B_PACKED_PREFILL", false)
                     ? int64_t{2048}
                     : int64_t{512})
              : std::max<int64_t>(512, prefill_row_limit_);
      auxiliary_ = std::make_unique<AuxHiddenCapture>(
          args_, options_, /*max_tokens_per_batch=*/aux_max_tokens);
    }
    LOG(INFO) << "Native V4.1 weights ready, expert_format="
              << (expert_format_ == layer::DeepseekV41ExpertFormat::W4AFP8_MT ? "w4afp8_mt" : (expert_format_ == layer::DeepseekV41ExpertFormat::NATIVE_FP4_MATE ? "native_fp4_mate" : "original_fp4"))
              << ", layers=" << args_.n_layers() << ", dp=" << dp_size()
              << ", tp=" << tp_size() << ", ep=" << ep_size()
              << ", engram_layers=" << args_.engram_layer_ids().size();
  }

  // W8O_NATIVE_COMMIT_TREE_B
  void commit_tree_branch_b(const std::vector<std::string>& request_ids,
                            const std::vector<int64_t>& branch_b_lens) override {
    if (request_ids.size() != branch_b_lens.size()) return;
    std::unordered_map<const kernel::musa::DeepseekV41BatchSnapshotResult*,
                       std::tuple<std::shared_ptr<kernel::musa::DeepseekV41BatchSnapshotResult>,
                                  std::vector<int64_t>, std::vector<int64_t>, std::vector<int64_t>>>
        batch_commits;
    for (size_t i = 0; i < request_ids.size(); ++i) {
      if (branch_b_lens[i] < 2) continue;
      auto it = pending_verifications_.find(request_ids[i]);
      if (it == pending_verifications_.end() || !it->second->batch_snap) continue;
      auto& pend = it->second;
      auto& entry = batch_commits[pend->batch_snap.get()];
      if (!std::get<0>(entry)) std::get<0>(entry) = pend->batch_snap;
      std::get<1>(entry).push_back(pend->batch_req_idx);
      std::get<2>(entry).push_back(branch_b_lens[i]);
      std::get<3>(entry).push_back(pend->begin);
    }
    int64_t committed_reqs = 0;
    for (auto& kv : batch_commits) {
      committed_reqs += static_cast<int64_t>(std::get<1>(kv.second).size());
      kernel::musa::deepseek_v41_commit_tree_branch_b_fused(
          *std::get<0>(kv.second),
          std::get<1>(kv.second),
          std::get<2>(kv.second),
          std::get<3>(kv.second));
    }
    if (committed_reqs > 0) {
      LOG_FIRST_N(INFO, 4) << "V41_W8O_COMMIT_TREE_BRANCH_B_ACTIVE reqs="
                           << committed_reqs
                           << " batches=" << batch_commits.size();
    }
  }

  void commit_tree_branch_b_async(
      const std::vector<std::string>& request_ids,
      const torch::Tensor& branch_b_lens_dev,
      std::vector<torch::Tensor>* retain_out) override {
    if (!branch_b_lens_dev.defined() || branch_b_lens_dev.is_cpu() ||
        static_cast<int64_t>(request_ids.size()) != branch_b_lens_dev.numel()) {
      return;
    }
    std::unordered_map<
        const kernel::musa::DeepseekV41BatchSnapshotResult*,
        std::tuple<std::shared_ptr<kernel::musa::DeepseekV41BatchSnapshotResult>,
                   std::vector<int64_t>,
                   std::vector<int64_t>,
                   std::vector<int64_t>>>
        batch_commits;
    for (size_t i = 0; i < request_ids.size(); ++i) {
      auto it = pending_verifications_.find(request_ids[i]);
      if (it == pending_verifications_.end() || !it->second->batch_snap) {
        continue;
      }
      auto& pend = it->second;
      auto& entry = batch_commits[pend->batch_snap.get()];
      if (!std::get<0>(entry)) std::get<0>(entry) = pend->batch_snap;
      std::get<1>(entry).push_back(pend->batch_req_idx);
      std::get<2>(entry).push_back(static_cast<int64_t>(i));
      std::get<3>(entry).push_back(pend->begin);
    }
    int64_t total_reqs = 0;
    for (auto& kv : batch_commits) {
      auto& snap = std::get<0>(kv.second);
      total_reqs += static_cast<int64_t>(std::get<1>(kv.second).size());
      kernel::musa::deepseek_v41_commit_tree_branch_b_fused_devlens(
          *snap,
          std::get<1>(kv.second),
          std::get<2>(kv.second),
          branch_b_lens_dev,
          std::get<3>(kv.second));
      if (retain_out != nullptr) {
        retain_out->emplace_back(snap->descs_gpu);
        retain_out->emplace_back(snap->slots_gpu);
      }
    }
    if (total_reqs > 0) {
      LOG_FIRST_N(INFO, 4) << "V41_D5_ASYNC_TREE_COMMIT_ACTIVE reqs="
                           << total_reqs
                           << " batches=" << batch_commits.size();
    }
  }

  void precapture_graphs(std::vector<KVCache>& kv_caches,
                         int32_t num_speculative_tokens) override {
    // Wave 5J-4: Single-node hybrid mode sets prefill_role_mode() true for prefill opts,
    // but still serves decode graphs locally 鈥?allow DP1 target graph precapture!
    const bool skip_for_prefill_role =
        is_prefill_role_mode() &&
        !util::get_bool_env("XLLM_DSV41_SINGLE_NODE_HYBRID", false);
    if (!model_ || !decode_graph_ || !full_decode_graph_ || dp_size() != 1 ||
        skip_for_prefill_role) {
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
    } else if (decode_41216_bucket_) {
      raw_caps = {21504, 33792};
    } else if (decode_21504_bucket_) {
      raw_caps = {21504};
    } else {
      raw_caps = {4096};
    }
    std::vector<int64_t> caps;
    for (int64_t c : raw_caps) {
      const int64_t resolved = decode_graph_->capacity_for(c);
      if (resolved > 0 &&
          std::find(caps.begin(), caps.end(), resolved) == caps.end()) {
        caps.push_back(resolved);
      }
    }
    if (caps.empty()) {
      return;
    }
    const int64_t per_req_q =
        (native_dspark_ && num_speculative_tokens > 0)
            ? static_cast<int64_t>(num_speculative_tokens) + 1
            : 1;
    const int64_t max_group = std::max(ratio1_group_, ratio2_group_);
    const int64_t min_tables = max_group >= 0 ? (max_group + 1) : 1;
    const int64_t swa_block_size =
        kv_caches.empty()
            ? 128
            : layer::deepseek_v41_cache_view(kv_caches.front().get_swa_cache())
                  .size(1);
    torch::NoGradGuard no_grad;
    torch::DeviceGuard guard(device());
    for (int64_t cap : caps) {
      const int64_t table_cols =
          std::max<int64_t>(1, (cap + swa_block_size - 1) / swa_block_size);
      for (int64_t b : buckets) {
        if (b < 1 || b > 16 || b * per_req_q > 128) {
          continue;
        }
        if (b > 1 && !batched_decode_) {
          continue;
        }
        ModelInputParams params;
        params.execution_batch.num_reqs = static_cast<int32_t>(b);
        params.execution_batch.is_prefilling.assign(static_cast<size_t>(b), 0);
        params.meta.num_sequences = static_cast<int32_t>(b);
        params.meta.is_graph_warmup = true;
        params.is_spec_verify = (per_req_q > 1);
        params.attention.host.q_seq_lens.reserve(static_cast<size_t>(b) + 1);
        params.attention.host.kv_seq_lens.reserve(static_cast<size_t>(b) + 1);
        params.attention.host.q_seq_lens.push_back(0);
        params.attention.host.kv_seq_lens.push_back(0);
        for (int64_t r = 1; r <= b; ++r) {
          params.attention.host.q_seq_lens.push_back(
              static_cast<int32_t>(r * per_req_q));
          params.attention.host.kv_seq_lens.push_back(
              static_cast<int32_t>(r * cap));
        }
        params.multi_block_tables.reserve(static_cast<size_t>(min_tables));
        for (int64_t t = 0; t < min_tables; ++t) {
          params.multi_block_tables.emplace_back(
              torch::zeros({b, table_cols}, torch::kInt32));
        }
        const torch::Tensor tokens =
            torch::zeros({b * per_req_q}, options_.dtype(torch::kInt32));
        const torch::Tensor positions =
            torch::arange(
                cap - per_req_q, cap, options_.dtype(torch::kInt32))
                .repeat({b});
        // W8R_PRECAPTURE_Q6_MAX_B
        static const bool w8o_only_q8 =
            util::get_bool_env("XLLM_DSV41_W8O_PRECAPTURE_ONLY_Q8", false);
        static const int64_t w8r_q6_max_b =
            util::get_int_env("XLLM_DSV41_W8R_PRECAPTURE_Q6_MAX_B", 0);
        static const int64_t w8r_q6_min_b =
            util::get_int_env("XLLM_DSV41_W8R_PRECAPTURE_Q6_MIN_B", 0);
        const bool skip_q6 =
            (per_req_q == 6) &&
            (w8o_only_q8 || (w8r_q6_max_b > 0 && b > w8r_q6_max_b) ||
             (w8r_q6_min_b > 0 && b < w8r_q6_min_b));
        if (!skip_q6) {
          LOG(INFO) << "Pre-capturing DP1 DecodeGraph bucket B=" << b
                    << " q=" << per_req_q << " cap=" << cap;
          (void)forward(tokens, positions, kv_caches, params);
        }
      }
      // W9E_TARGET_PRECAP_SPEC: exact (B, K+1) target buckets from XLLM_DSV41_W9_PRECAPTURE_SPEC
      if (const char* spec_env = std::getenv("XLLM_DSV41_W9_PRECAPTURE_SPEC");
          spec_env != nullptr && spec_env[0] != '\0') {
        const bool b32_row128_guard_precap =
            layer::deepseek_v41_b32_row128_guard_enabled();
        static const bool w9z_41216_only_q6_spec =
            util::get_bool_env("XLLM_DSV41_W9Z_41216_ONLY_Q6", false);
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
          p = end2;
          if (!layer::should_precapture_deepseek_v41_w9_target_spec(
                  b, k, per_req_q, cap, batched_decode_,
                  b32_row128_guard_precap, w9z_41216_only_q6_spec)) {
            continue;
          }
          const int64_t qv = k + 1;
          ModelInputParams params;
          params.execution_batch.num_reqs = static_cast<int32_t>(b);
          params.execution_batch.is_prefilling.assign(static_cast<size_t>(b), 0);
          params.meta.num_sequences = static_cast<int32_t>(b);
          params.meta.is_graph_warmup = true;
          params.is_spec_verify = true;
          params.attention.host.q_seq_lens.reserve(static_cast<size_t>(b) + 1);
          params.attention.host.kv_seq_lens.reserve(static_cast<size_t>(b) + 1);
          params.attention.host.q_seq_lens.push_back(0);
          params.attention.host.kv_seq_lens.push_back(0);
          for (int64_t r = 1; r <= b; ++r) {
            params.attention.host.q_seq_lens.push_back(static_cast<int32_t>(r * qv));
            params.attention.host.kv_seq_lens.push_back(static_cast<int32_t>(r * cap));
          }
          params.multi_block_tables.reserve(static_cast<size_t>(min_tables));
          for (int64_t t = 0; t < min_tables; ++t) {
            params.multi_block_tables.emplace_back(
                torch::zeros({b, table_cols}, torch::kInt32));
          }
          const torch::Tensor tokens =
              torch::zeros({b * qv}, options_.dtype(torch::kInt32));
          const torch::Tensor positions =
              torch::arange(cap - qv, cap, options_.dtype(torch::kInt32)).repeat({b});
          LOG(INFO) << "Pre-capturing DP1 DecodeGraph W9E bucket B=" << b
                    << " q=" << qv << " cap=" << cap;
          (void)forward(tokens, positions, kv_caches, params);
        }
      }
      // W8N-2: optional pre-capture of q=8 buckets for Dynamic K_SUFFIX (zero runtime capture stall!)
      static const std::vector<int64_t> q8_buckets = []() {
        std::vector<int64_t> out;
        const char* e = std::getenv("XLLM_DSV41_W8N_PRECAPTURE_Q8_BUCKETS");
        if (e && e[0]) {
          std::stringstream ss(e);
          std::string item;
          while (std::getline(ss, item, ',')) {
            if (!item.empty()) out.push_back(std::stoll(item));
          }
        }
        return out;
      }();
      static const bool w9z_41216_only_q6 =
          util::get_bool_env("XLLM_DSV41_W9Z_41216_ONLY_Q6", false);
      if (w9z_41216_only_q6 && cap > 32768) {
        continue;
      }
      // W8O_PRECAPTURE_Q8_ONLY_CHECK
      if ((per_req_q == 6 || per_req_q == 8) && !q8_buckets.empty()) {
        const int64_t q8 = 8;
        for (int64_t b : q8_buckets) {
          if (b < 1 || b > 16 || b * q8 > 128) continue;
          if (b > 1 && !batched_decode_) continue;
          ModelInputParams params;
          params.execution_batch.num_reqs = static_cast<int32_t>(b);
          params.execution_batch.is_prefilling.assign(static_cast<size_t>(b), 0);
          params.meta.num_sequences = static_cast<int32_t>(b);
          params.meta.is_graph_warmup = true;
          params.is_spec_verify = true;
          params.attention.host.q_seq_lens.reserve(static_cast<size_t>(b) + 1);
          params.attention.host.kv_seq_lens.reserve(static_cast<size_t>(b) + 1);
          params.attention.host.q_seq_lens.push_back(0);
          params.attention.host.kv_seq_lens.push_back(0);
          for (int64_t r = 1; r <= b; ++r) {
            params.attention.host.q_seq_lens.push_back(static_cast<int32_t>(r * q8));
            params.attention.host.kv_seq_lens.push_back(static_cast<int32_t>(r * cap));
          }
          params.multi_block_tables.reserve(static_cast<size_t>(min_tables));
          for (int64_t t = 0; t < min_tables; ++t) {
            params.multi_block_tables.emplace_back(
                torch::zeros({b, table_cols}, torch::kInt32));
          }
          const torch::Tensor tokens =
              torch::zeros({b * q8}, options_.dtype(torch::kInt32));
          const torch::Tensor positions =
              torch::arange(cap - q8, cap, options_.dtype(torch::kInt32)).repeat({b});
          LOG(INFO) << "Pre-capturing DP1 DecodeGraph W8N q=8 bucket B=" << b
                    << " q=" << q8 << " cap=" << cap;
          (void)forward(tokens, positions, kv_caches, params);
        }
      }
      // W8W_PRECAPTURE_Q10_BUCKETS: pre-capture q=10 (K=9) buckets for 2-Pass Chained DSpark!
      static const std::vector<int64_t> q10_buckets = []() {
        std::vector<int64_t> out;
        const char* e = std::getenv("XLLM_DSV41_W8W_PRECAPTURE_Q10_BUCKETS");
        if (e && e[0]) {
          std::stringstream ss(e);
          std::string item;
          while (std::getline(ss, item, ',')) {
            if (!item.empty()) out.push_back(std::stoll(item));
          }
        }
        return out;
      }();
      if (per_req_q == 6 && !q10_buckets.empty()) {
        const int64_t q10 = 10;
        for (int64_t b : q10_buckets) {
          if (b < 1 || b > 16 || b * q10 > 128) continue;
          if (b > 1 && !batched_decode_) continue;
          ModelInputParams params;
          params.execution_batch.num_reqs = static_cast<int32_t>(b);
          params.execution_batch.is_prefilling.assign(static_cast<size_t>(b), 0);
          params.meta.num_sequences = static_cast<int32_t>(b);
          params.meta.is_graph_warmup = true;
          params.is_spec_verify = true;
          params.attention.host.q_seq_lens.reserve(static_cast<size_t>(b) + 1);
          params.attention.host.kv_seq_lens.reserve(static_cast<size_t>(b) + 1);
          params.attention.host.q_seq_lens.push_back(0);
          params.attention.host.kv_seq_lens.push_back(0);
          for (int64_t r = 1; r <= b; ++r) {
            params.attention.host.q_seq_lens.push_back(static_cast<int32_t>(r * q10));
            params.attention.host.kv_seq_lens.push_back(static_cast<int32_t>(r * cap));
          }
          params.multi_block_tables.reserve(static_cast<size_t>(min_tables));
          for (int64_t t = 0; t < min_tables; ++t) {
            params.multi_block_tables.emplace_back(
                torch::zeros({b, table_cols}, torch::kInt32));
          }
          const torch::Tensor tokens =
              torch::zeros({b * q10}, options_.dtype(torch::kInt32));
          const torch::Tensor positions =
              torch::arange(cap - q10, cap, options_.dtype(torch::kInt32)).repeat({b});
          LOG(INFO) << "Pre-capturing DP1 DecodeGraph W8W q=10 bucket B=" << b
                    << " q=" << q10 << " cap=" << cap;
          (void)forward(tokens, positions, kv_caches, params);
        }
      }
      // Wave 3.5: Precapture Wide Tree DecodeGraph buckets: B=1,2 -> q=16; B=3,4 -> q=12!
      static const bool mk_ng_wide_tgt_precap =
          util::get_bool_env("XLLM_DSV41_MK_NG_WIDE_TREE", false);
      if (per_req_q == 6 && mk_ng_wide_tgt_precap) {
        const std::pair<int64_t, int64_t> wide_pairs[] = {{1, 16}, {2, 16}, {3, 12}, {4, 12}};
        for (const auto& [b, qw] : wide_pairs) {
          if (b > 1 && !batched_decode_) continue;
          ModelInputParams params;
          params.execution_batch.num_reqs = static_cast<int32_t>(b);
          params.execution_batch.is_prefilling.assign(static_cast<size_t>(b), 0);
          params.meta.num_sequences = static_cast<int32_t>(b);
          params.meta.is_graph_warmup = true;
          params.is_spec_verify = true;
          params.attention.host.q_seq_lens.push_back(0);
          params.attention.host.kv_seq_lens.push_back(0);
          for (int64_t r = 1; r <= b; ++r) {
            params.attention.host.q_seq_lens.push_back(static_cast<int32_t>(r * qw));
            params.attention.host.kv_seq_lens.push_back(static_cast<int32_t>(r * cap));
          }
          params.multi_block_tables.reserve(static_cast<size_t>(min_tables));
          for (int64_t t = 0; t < min_tables; ++t) {
            params.multi_block_tables.emplace_back(torch::zeros({b, table_cols}, torch::kInt32));
          }
          const torch::Tensor tokens = torch::zeros({b * qw}, options_.dtype(torch::kInt32));
          const torch::Tensor positions = torch::arange(cap - qw, cap, options_.dtype(torch::kInt32)).repeat({b});
          LOG(INFO) << "Pre-capturing DP1 DecodeGraph MK_WIDE bucket B=" << b
                    << " q=" << qw << " cap=" << cap;
          (void)forward(tokens, positions, kv_caches, params);
        }
      }
      // W8X_PRECAPTURE_Q4_BUCKETS: pre-capture q=4 (K=3) buckets for adaptive high-B!
      static const std::vector<int64_t> q4_buckets = []() {
        std::vector<int64_t> out;
        const char* e = std::getenv("XLLM_DSV41_W8X_PRECAPTURE_Q4_BUCKETS");
        if (e && e[0]) {
          std::stringstream ss(e);
          std::string item;
          while (std::getline(ss, item, ',')) {
            if (!item.empty()) out.push_back(std::stoll(item));
          }
        }
        return out;
      }();
      if (per_req_q == 6 && !q4_buckets.empty()) {
        const int64_t q4 = 4;
        for (int64_t b : q4_buckets) {
          if (b < 1 || b > 16 || b * q4 > 128) continue;
          if (b > 1 && !batched_decode_) continue;
          ModelInputParams params;
          params.execution_batch.num_reqs = static_cast<int32_t>(b);
          params.execution_batch.is_prefilling.assign(static_cast<size_t>(b), 0);
          params.meta.num_sequences = static_cast<int32_t>(b);
          params.meta.is_graph_warmup = true;
          params.is_spec_verify = true;
          params.attention.host.q_seq_lens.reserve(static_cast<size_t>(b) + 1);
          params.attention.host.kv_seq_lens.reserve(static_cast<size_t>(b) + 1);
          params.attention.host.q_seq_lens.push_back(0);
          params.attention.host.kv_seq_lens.push_back(0);
          for (int64_t r = 1; r <= b; ++r) {
            params.attention.host.q_seq_lens.push_back(static_cast<int32_t>(r * q4));
            params.attention.host.kv_seq_lens.push_back(static_cast<int32_t>(r * cap));
          }
          params.multi_block_tables.reserve(static_cast<size_t>(min_tables));
          for (int64_t t = 0; t < min_tables; ++t) {
            params.multi_block_tables.emplace_back(
                torch::zeros({b, table_cols}, torch::kInt32));
          }
          const torch::Tensor tokens =
              torch::zeros({b * q4}, options_.dtype(torch::kInt32));
          const torch::Tensor positions =
              torch::arange(cap - q4, cap, options_.dtype(torch::kInt32)).repeat({b});
          LOG(INFO) << "Pre-capturing DP1 DecodeGraph W8X q=4 bucket B=" << b
                    << " q=" << q4 << " cap=" << cap;
          (void)forward(tokens, positions, kv_caches, params);
        }
      }
    }
    // Wave 6D-2: Opt-in pre-capture of B=1,2 (Q=6) at long caps (65536, 114688)
    // to eliminate ~450-536ms first-hit mid-run capture stalls on isolated >41K reqs.
    static const bool w6_precap_long_b12 =
        util::get_bool_env("XLLM_DSV41_W6_PRECAP_LONG_B12", false);
    if (w6_precap_long_b12 && decode_long_buckets_ && per_req_q == 6) {
      for (int64_t req_cap : {int64_t{65536}, int64_t{114688}}) {
        const int64_t cap = decode_graph_->capacity_for(req_cap);
        if (cap <= 41216 ||
            std::find(caps.begin(), caps.end(), cap) != caps.end()) {
          continue;
        }
        const int64_t table_cols =
            std::max<int64_t>(1, (cap + swa_block_size - 1) / swa_block_size);
        for (int64_t b : {int64_t{1}, int64_t{2}}) {
          if (b > 1 && !batched_decode_) continue;
          ModelInputParams params;
          params.execution_batch.num_reqs = static_cast<int32_t>(b);
          params.execution_batch.is_prefilling.assign(static_cast<size_t>(b), 0);
          params.meta.num_sequences = static_cast<int32_t>(b);
          params.meta.is_graph_warmup = true;
          params.is_spec_verify = true;
          params.attention.host.q_seq_lens.reserve(static_cast<size_t>(b) + 1);
          params.attention.host.kv_seq_lens.reserve(static_cast<size_t>(b) + 1);
          params.attention.host.q_seq_lens.push_back(0);
          params.attention.host.kv_seq_lens.push_back(0);
          for (int64_t r = 1; r <= b; ++r) {
            params.attention.host.q_seq_lens.push_back(
                static_cast<int32_t>(r * per_req_q));
            params.attention.host.kv_seq_lens.push_back(
                static_cast<int32_t>(r * cap));
          }
          params.multi_block_tables.reserve(static_cast<size_t>(min_tables));
          for (int64_t t = 0; t < min_tables; ++t) {
            params.multi_block_tables.emplace_back(
                torch::zeros({b, table_cols}, torch::kInt32));
          }
          const torch::Tensor tokens =
              torch::zeros({b * per_req_q}, options_.dtype(torch::kInt32));
          const torch::Tensor positions =
              torch::arange(cap - per_req_q, cap, options_.dtype(torch::kInt32))
                  .repeat({b});
          LOG(INFO) << "V41_W6D_PRECAP_LONG_B12 DecodeGraph B=" << b
                    << " q=" << per_req_q << " cap=" << cap;
          (void)forward(tokens, positions, kv_caches, params);
        }
      }
    }
    // Wave 7.7: Precapture LatePrefillGraph(M=128) for all caps -> ZERO runtime cold capture stalls!
    static const bool mk_precap_late128 =
        util::get_bool_env("XLLM_DSV41_MK_PRECAPTURE_LATE128", true) &&
        !util::get_bool_env("XLLM_DSV41_W4_LATE19_GRAPH", false);
    const auto& pd_cfg = DisaggPDConfig::get_instance();
    const bool is_disagg_decode_role =
        pd_cfg.enable_disagg_pd() && !pd_cfg.enable_pd_ooc() &&
        pd_cfg.instance_role() == "DECODE";
    if (mk_precap_late128 && !is_disagg_decode_role && model_ && !kv_caches.empty()) {
      std::vector<layer::DeepseekV41AttentionCache> pf_caches;
      pf_caches.reserve(kv_caches.size());
      for (const KVCache& cache : kv_caches) {
        pf_caches.emplace_back(layer::DeepseekV41AttentionCache{
            layer::deepseek_v41_cache_view(cache.get_swa_cache()),
            layer::deepseek_v41_cache_view(cache.get_k_cache()),
            layer::deepseek_v41_cache_view(cache.get_index_cache()),
            defined(cache.get_compress_kv_state()),
            defined(cache.get_compress_score_state())});
      }
      std::vector<int64_t> late_caps = caps;
      if (std::find(late_caps.begin(), late_caps.end(), int64_t{16384}) == late_caps.end()) {
        late_caps.push_back(16384);
      }
      for (int64_t lcap : late_caps) {
        if (lcap < 512 || lcap > 32768) continue;
        LOG(INFO) << "Pre-capturing LatePrefillGraph(M=128) cap=" << lcap;
        model_->precapture_late_prefill_128(pf_caches, lcap, auxiliary_.get());
      }
    }
  }

  torch::Tensor get_input_embeddings(const torch::Tensor& tokens) {
    CHECK(model_);
    torch::DeviceGuard guard(device());
    if (!tokens.defined() || tokens.numel() == 0) {
      return torch::empty({0, args_.hidden_size()}, options_);
    }
    const torch::Tensor dev_tokens =
        tokens.device() == device()
            ? tokens
            : tokens.to(device(), /*non_blocking=*/true);
    return model_->prepare_embeddings(dev_tokens);
  }

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelInputParams& params) override {
    CHECK(model_);
    last_decode_local_logits_ = torch::Tensor();
    last_decode_hidden_ptr_ = nullptr;
    const int64_t requests = params.execution_batch.num_reqs;
    const bool idle_dp_shard = dp_size() > 1 && requests == 0;
    const bool batched = requests > 1;
    CHECK(!params.enable_graph);
    CHECK(!params.is_spec_verify || native_dspark_);
    std::vector<int64_t> context_lengths;
    int64_t per_req_q = tokens.numel();
    std::optional<int64_t> q_length;
    std::optional<int64_t> kv_length;
    if (idle_dp_shard) {
      q_length = tokens.numel();
      kv_length = tokens.numel();
      per_req_q = tokens.numel();
      context_lengths = {tokens.numel()};
    } else if (batched) {
      auto parsed = batched_decode_
                        ? layer::parse_deepseek_v41_uniform_batch(
                              params.attention.host.q_seq_lens,
                              params.attention.host.kv_seq_lens,
                              requests,
                              tokens.numel())
                        : std::nullopt;
      if (!parsed.has_value()) {
        CHECK_EQ(dp_size(), 1)
            << "Non-uniform multi-request batch fallback is supported only on "
               "DP1/SINGLE";
        return forward_heterogeneous_batch(tokens, positions, kv_caches, params);
      }
      per_req_q = parsed->first;
      context_lengths = std::move(parsed->second);
      q_length = tokens.numel();
      kv_length =
          *std::max_element(context_lengths.begin(), context_lengths.end());
    } else {
      CHECK_EQ(requests, 1);
      q_length =
          layer::parse_deepseek_v41_c1_length(params.attention.host.q_seq_lens);
      kv_length = layer::parse_deepseek_v41_c1_length(
          params.attention.host.kv_seq_lens);
      if (q_length.has_value() && kv_length.has_value()) {
        per_req_q = q_length.value();
        context_lengths = {kv_length.value()};
      }
    }
    CHECK(q_length.has_value() && kv_length.has_value())
        << "Invalid C1 query/context host length metadata";
    CHECK_EQ(q_length.value(), tokens.numel());
    const int64_t context_length = kv_length.value();
    if (!idle_dp_shard && !batched && !params.is_spec_verify &&
        tokens.numel() > prefill_row_limit_) {
      return forward_tiled_prefill(
          tokens, positions, kv_caches, params, context_length);
    }
    const layer::DeepseekV41ProfileRange range(
        "V41/step", /*layer=*/-1, tokens.numel(), context_length);
    CHECK(batched || context_length >= tokens.numel());
    CHECK_GT(tokens.numel(), 0);
    CHECK_EQ(kv_caches.size(), static_cast<size_t>(args_.n_layers()));
    const int64_t max_group = std::max(ratio1_group_, ratio2_group_);
    const int64_t min_tables = max_group >= 0 ? (max_group + 1) : 1;
    CHECK(idle_dp_shard ||
          static_cast<int64_t>(params.multi_block_tables.size()) >= min_tables);
    if (!replaying_ && !params.synchronize_all_layers()) {
      return ModelOutput();
    }
    torch::DeviceGuard guard(device());
    std::optional<MusaModelComputeStream> model_stream;
    if (!replaying_ &&
        util::get_bool_env("XLLM_DSV41_MODEL_NONDEFAULT_STREAM", false)) {
      model_stream.emplace(device());
      LOG_FIRST_N(INFO, 1)
          << "Native V4.1 model forward on a valid nondefault stream, "
             "with explicit input/output fences and output storage "
             "registration";
    }
    std::optional<kernel::musa::TvmffiPreparationSyncGuard> ffi_sync;
    if (tokens.numel() > 1 &&
        util::get_bool_env("XLLM_DSV41_PREFILL_FFI_SYNC", false)) {
      ffi_sync.emplace();
      LOG_FIRST_N(INFO, 1)
          << "Native V4.1 prefill uses explicit FFI preparation sync";
    }

    model_->reset_output_row_offset();
    CHECK_EQ(tokens.device(), device());
    CHECK_EQ(positions.device(), device());
    // ModelInputParams::to intentionally keeps these page-ID tables on CPU
    // for the DSA metadata builder. This model consumes them in GPU indexing
    // in both Engram and Attention, so upload each table once per request step.
    // W5W_PINNED_PAGE_TABLES: Pack all 3 CPU page tables into 1 rotating pinned buffer -> 1 truly-async DMA!
    torch::Tensor swa_table;
    torch::Tensor ratio1_table;
    torch::Tensor ratio2_table;
    if (idle_dp_shard) {
      swa_table = torch::zeros({1, 1}, options_.dtype(torch::kInt32));
      ratio1_table = ratio1_group_ < 0 ? torch::Tensor{} : torch::zeros({1, 1}, options_.dtype(torch::kInt32));
      ratio2_table = ratio2_group_ < 0 ? torch::Tensor{} : torch::zeros({1, 1}, options_.dtype(torch::kInt32));
    } else {
      const auto& h0 = params.multi_block_tables[0];
      CHECK(h0.defined() && h0.dim() == 2 && h0.size(0) == requests);
      const bool has_r1 = (ratio1_group_ >= 0);
      const bool has_r2 = (ratio2_group_ >= 0);
      const bool can_pack = h0.is_cpu() && h0.is_contiguous() &&
          (!has_r1 || (params.multi_block_tables[ratio1_group_].is_cpu() &&
                       params.multi_block_tables[ratio1_group_].is_contiguous() &&
                       params.multi_block_tables[ratio1_group_].scalar_type() == h0.scalar_type())) &&
          (!has_r2 || (params.multi_block_tables[ratio2_group_].is_cpu() &&
                       params.multi_block_tables[ratio2_group_].is_contiguous() &&
                       params.multi_block_tables[ratio2_group_].scalar_type() == h0.scalar_type()));
      if (can_pack) {
        const int64_t n0 = h0.numel();
        const int64_t n1 = has_r1 ? params.multi_block_tables[ratio1_group_].numel() : 0;
        const int64_t n2 = has_r2 ? params.multi_block_tables[ratio2_group_].numel() : 0;
        const int64_t tot = n0 + n1 + n2;
        const size_t esz = static_cast<size_t>(h0.element_size());
        const size_t nbytes = static_cast<size_t>(tot) * esz;
        static thread_local torch::Tensor w5w_pin[4];
        static thread_local uint32_t w5w_pin_seq = 0;
        torch::Tensor& pin = w5w_pin[(w5w_pin_seq++) & 3u];
        if (!pin.defined() || pin.numel() < static_cast<int64_t>(nbytes)) {
          const int64_t cap = std::max<int64_t>(static_cast<int64_t>(nbytes), 65536);
          pin = torch::empty({cap}, torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true));
        }
        uint8_t* dst = pin.data_ptr<uint8_t>();
        std::memcpy(dst, h0.data_ptr(), static_cast<size_t>(n0) * esz);
        if (has_r1) {
          std::memcpy(dst + static_cast<size_t>(n0) * esz,
                      params.multi_block_tables[ratio1_group_].data_ptr(),
                      static_cast<size_t>(n1) * esz);
        }
        if (has_r2) {
          std::memcpy(dst + static_cast<size_t>(n0 + n1) * esz,
                      params.multi_block_tables[ratio2_group_].data_ptr(),
                      static_cast<size_t>(n2) * esz);
        }
        torch::Tensor packed_gpu = torch::empty({tot}, options_.dtype(h0.scalar_type()));
        const auto st = c10::musa::getCurrentMUSAStream(device().index()).stream();
        musaMemcpyAsync(packed_gpu.data_ptr(), dst, nbytes, musaMemcpyHostToDevice, st);
        swa_table = packed_gpu.narrow(0, 0, n0).view(h0.sizes());
        if (has_r1) {
          ratio1_table = packed_gpu.narrow(0, n0, n1).view(params.multi_block_tables[ratio1_group_].sizes());
        }
        if (has_r2) {
          ratio2_table = packed_gpu.narrow(0, n0 + n1, n2).view(params.multi_block_tables[ratio2_group_].sizes());
        }
      } else {
        swa_table = h0.to(device(), /*non_blocking=*/true);
        if (has_r1) ratio1_table = params.multi_block_tables[ratio1_group_].to(device(), /*non_blocking=*/true);
        if (has_r2) ratio2_table = params.multi_block_tables[ratio2_group_].to(device(), /*non_blocking=*/true);
      }
    }
    std::vector<layer::DeepseekV41AttentionCache> caches;
    caches.reserve(kv_caches.size());
    for (const KVCache& cache : kv_caches) {
      caches.emplace_back(layer::DeepseekV41AttentionCache{
          layer::deepseek_v41_cache_view(cache.get_swa_cache()),
          layer::deepseek_v41_cache_view(cache.get_k_cache()),
          layer::deepseek_v41_cache_view(cache.get_index_cache()),
          defined(cache.get_compress_kv_state()),
          defined(cache.get_compress_score_state())});
    }
    if (native_dspark_ && !replaying_ && !idle_dp_shard) {
      prepare_speculative_state(tokens,
                                positions,
                                kv_caches,
                                params,
                                caches,
                                swa_table,
                                ratio1_table,
                                ratio2_table,
                                requests,
                                per_req_q,
                                context_lengths);
    }
    const int64_t orig_tokens_numel = tokens.numel();
    torch::Tensor active_tokens = tokens;
    torch::Tensor active_positions = positions;
    torch::Tensor active_swa_table = swa_table;
    torch::Tensor active_ratio1_table = ratio1_table;
    torch::Tensor active_ratio2_table = ratio2_table;
    std::vector<int64_t> active_context_lengths = context_lengths;
    int64_t active_reqs = idle_dp_shard ? 1 : requests;
    int64_t active_per_req_q = per_req_q;
    int64_t active_context_length = context_length;
    int64_t dp_max_context_length = context_length;
    bool dp_padded = false;
    std::vector<int32_t> dp_token_nums;
    bool dp_uniform_rows = false;
    if (dp_size() > 1) {
      // AllGather {requests, per_req_q, actual_tokens, is_idle, ctx_len} (160 B).
      // Unifies DP8 batch size up to max_B <= 8 AND capacity bucket via
      // dp_max_context_length so idle-padded ranks never capture redundant 512 graphs.
      const torch::Tensor local_meta = torch::tensor(
          {static_cast<int32_t>(requests),
           static_cast<int32_t>(per_req_q),
           static_cast<int32_t>(tokens.numel()),
           static_cast<int32_t>(idle_dp_shard ? 1 : 0),
           static_cast<int32_t>(idle_dp_shard ? 0 : active_context_length)},
          options_.dtype(torch::kInt32));
      const torch::Tensor all_meta =
          dp_group_->allgather_base_sync(local_meta)
              .to(torch::kCPU)
              .contiguous();
      const int32_t* ptr = all_meta.data_ptr<int32_t>();
      dp_token_nums.resize(dp_size());
      int32_t active_q = -1;
      int32_t max_b = 0;
      int32_t max_ctx = 0;
      bool active_uniform_q = true;
      for (int64_t r = 0; r < dp_size(); ++r) {
        const int32_t r_reqs = ptr[r * 5];
        const int32_t r_q = ptr[r * 5 + 1];
        const int32_t r_toks = ptr[r * 5 + 2];
        const bool r_idle = ptr[r * 5 + 3] != 0;
        const int32_t r_ctx = ptr[r * 5 + 4];
        dp_token_nums[r] = r_toks;
        if (!r_idle) {
          max_b = std::max(max_b, r_reqs);
          max_ctx = std::max(max_ctx, r_ctx);
          if (active_q < 0) {
            active_q = r_q;
          } else if (active_q != r_q) {
            active_uniform_q = false;
          }
        }
      }
      if (max_ctx > 0) {
        dp_max_context_length = max_ctx;
      }
      const bool pad_to_max_b =
          active_uniform_q && active_q >= 1 && active_q <= 8 && max_b >= 1 &&
          max_b <= 64 && (active_q > 1 || max_b > 1);
      if (pad_to_max_b) {
        const int32_t target_toks = max_b * active_q;
        for (int64_t r = 0; r < dp_size(); ++r) {
          dp_token_nums[r] = target_toks;
        }
        auto pad_table_zeros = [](const torch::Tensor& t, int64_t extra_rows) {
          if (!t.defined() || extra_rows <= 0) return t;
          return torch::cat(
              {t, torch::zeros({extra_rows, t.size(1)}, t.options())}, 0);
        };
        if (idle_dp_shard) {
          active_tokens = torch::zeros({target_toks}, tokens.options());
          active_positions =
              torch::arange(0, active_q, positions.options()).repeat({max_b});
          active_swa_table =
              torch::zeros({max_b, 1}, options_.dtype(torch::kInt32));
          if (ratio1_table.defined()) {
            active_ratio1_table =
                torch::zeros({max_b, 1}, options_.dtype(torch::kInt32));
          }
          if (ratio2_table.defined()) {
            active_ratio2_table =
                torch::zeros({max_b, 1}, options_.dtype(torch::kInt32));
          }
          active_context_lengths.assign(max_b, active_q);
          active_reqs = max_b;
          active_per_req_q = active_q;
          active_context_length = active_q;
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
          active_swa_table = pad_table_zeros(swa_table, pad_b);
          active_ratio1_table = pad_table_zeros(ratio1_table, pad_b);
          active_ratio2_table = pad_table_zeros(ratio2_table, pad_b);
          active_context_lengths.insert(
              active_context_lengths.end(), pad_b, active_q);
          active_reqs = max_b;
          active_per_req_q = active_q;
          active_context_length = std::max(active_context_length,
                                           static_cast<int64_t>(active_q));
          dp_padded = true;
        }
      }
      dp_uniform_rows =
          active_tokens.numel() > 0 &&
          std::all_of(dp_token_nums.begin(),
                      dp_token_nums.end(),
                      [&](int32_t n) { return n == active_tokens.numel(); });
    } else if (decode_graph_ &&
               !(params.embedding.input_embedding.defined() &&
                 params.embedding.input_embedding.numel() > 0) &&
               requests >= 2 && requests <= 32 &&
               (per_req_q == 1 || (params.is_spec_verify && per_req_q <= 16)) &&  // W8N_NATIVE_Q16_1
               decode_graph_->supports_length(active_context_length) &&
               // W7I_3_NO_PAD_OVER_DYN_CAP: Never pad dummy reqs when eager fallback will trigger (>32K).
               ([&]() {
                 static const int64_t dyn_cap_max =
                     util::get_int_env("XLLM_DSV41_W7H_DYNAMIC_CAPTURE_MAX_CAP", 32768);
                 return dyn_cap_max <= 0 ||
                        decode_graph_->capacity_for(active_context_length) <= dyn_cap_max;
               }()) &&
               (util::get_bool_env("XLLM_DSV41_PAD_DECODE_POW2", true) ||
                util::get_bool_env("XLLM_DSV41_DP1_GRAPH_BUCKET_PAD", true))) {
      // Snap DP1 decode/verify batch size up to pow2 {2, 4, 8, 16, 32} or
      // bounded buckets {2,4,8,12,16} (plus {20,24,28,32} under
      // XLLM_DSV41_B32_ROW128_GUARD=1 with target_b * per_req_q <= 128)
      // when XLLM_DSV41_PAD_DECODE_POW2=0.
      const bool pad_decode_pow2 =
          util::get_bool_env("XLLM_DSV41_PAD_DECODE_POW2", true);
      static const bool w7a_hybrid =
          util::get_bool_env("XLLM_DSV41_W7A_HYBRID_BUCKET_PAD", false);
      static const std::vector<int64_t> w7g_buckets = []() {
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
          requests, per_req_q, pad_decode_pow2, w7a_hybrid, w7g_buckets,
          b32_row128_guard_pad, /*unguarded_max_pad_rows=*/384,
          /*allow_pow2_b32_when_unguarded=*/true);
      if (target_b > requests) {
        auto pad_table_zeros = [](const torch::Tensor& t, int64_t extra_rows) {
          if (!t.defined() || extra_rows <= 0) return t;
          return torch::cat(
              {t, torch::zeros({extra_rows, t.size(1)}, t.options())}, 0);
        };
        const int64_t pad_b = target_b - requests;
        const int64_t pad_toks = pad_b * per_req_q;
        active_tokens = torch::cat(
            {tokens, torch::zeros({pad_toks}, tokens.options())}, 0);
        active_positions = torch::cat(
            {positions,
             torch::arange(0, per_req_q, positions.options()).repeat({pad_b})},
            0);
        active_swa_table = pad_table_zeros(swa_table, pad_b);
        active_ratio1_table = pad_table_zeros(ratio1_table, pad_b);
        active_ratio2_table = pad_table_zeros(ratio2_table, pad_b);
        active_context_lengths.insert(
            active_context_lengths.end(), pad_b, per_req_q);
        active_reqs = target_b;
        active_context_length = std::max(active_context_length, per_req_q);
        dp_padded = true;
        if (b32_row128_guard_pad && requests > 16) {
          const uint32_t b_idx = static_cast<uint32_t>(
              target_b <= 20 ? 0 : (target_b <= 24 ? 1 : (target_b <= 28 ? 2 : 3)));
          static std::atomic<uint32_t> b32_pad_logged_mask{0};
          if ((b32_pad_logged_mask.fetch_or(1u << b_idx, std::memory_order_relaxed) &
               (1u << b_idx)) == 0) {
            LOG(INFO) << "V41_PR18_DP1_BUCKET_B32_PAD reqs=" << requests
                      << " target_b=" << target_b << " q=" << per_req_q
                      << " rows=" << (target_b * per_req_q);
          }
        }
      } else if (b32_row128_guard_pad && requests > 16) {
        const uint32_t b_idx = static_cast<uint32_t>(
            requests <= 20 ? 0 : (requests <= 24 ? 1 : (requests <= 28 ? 2 : 3)));
        static std::atomic<uint32_t> b32_unpad_logged_mask{0};
        if ((b32_unpad_logged_mask.fetch_or(1u << b_idx, std::memory_order_relaxed) &
             (1u << b_idx)) == 0) {
          LOG(INFO) << "V41_PR18_DP1_BUCKET_B32_UNPADDED reqs=" << requests
                    << " target_b=" << target_b << " q=" << per_req_q
                    << " rows=" << (requests * per_req_q);
        }
      }
    }
    const bool active_batched = active_reqs > 1;
    static const bool vlm_prof_tgt = (std::getenv("XLLM_VLM_STAGE_PROFILE") != nullptr && std::getenv("XLLM_VLM_STAGE_PROFILE")[0] == '1');
    const bool do_prof_tgt = vlm_prof_tgt && params.is_spec_verify && tp_group_ != nullptr && tp_group_->rank() == 0;
    auto prof_now_ms = []() -> double {
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double p_t0 = 0.0, p_t_eng = 0.0, p_t_ced = 0.0, p_t_grp = 0.0, p_t_fin = 0.0;
    if (do_prof_tgt) { c10::musa::getCurrentMUSAStream(device().index()).synchronize(); p_t0 = prof_now_ms(); }
    std::vector<std::optional<torch::Tensor>> engram_rows(kv_caches.size());
    std::optional<torch::Tensor> mask;
    struct AsyncEngramState {
      std::unordered_map<size_t,
                         std::shared_ptr<layer::DeepseekV41EngramEmbedding::AsyncCpuGatherJob>>
          jobs;
      std::thread bg_thread;
      ~AsyncEngramState() {
        if (bg_thread.joinable()) bg_thread.join();
      }
    };
    AsyncEngramState async_engram;
    static const bool async_engram_env =
        util::get_bool_env("XLLM_DSV41_ASYNC_ENGRAM_PREFILL", true);
    if (engram_hash_) {
      const layer::DeepseekV41ProfileRange engram_range(
          "V41/Engram/hash_lookup");
      const int64_t tile_rows = layer::kDeepseekV41PrefillTileRows;
      static const bool fast_engram_hash =
          util::get_bool_env("XLLM_DSV41_FAST_ENGRAM_HASH", true);
      const bool tiled_hash = !fast_engram_hash && tokens.numel() > tile_rows;
      CHECK(!tiled_hash ||
            (requests == 1 && !batched && !params.is_spec_verify &&
             tokens.numel() <= prefill_row_limit_))
          << "Oversized input outside the opt-in C1 P prefill path";
      const torch::Tensor& swa = caches[0].swa;
      CHECK_EQ(swa.dim(), 3);
      if (!history_swa_.defined() ||
          history_swa_.data_ptr() != swa.data_ptr() ||
          history_swa_.sizes() != swa.sizes()) {
        engram_hash_->bind_history(torch::zeros({swa.size(0) * swa.size(1)},
                                                options_.dtype(torch::kInt32)));
        history_swa_ = swa;
      }
      const auto& history = params.embedding.engram_history;
      if (!history.empty()) {
        CHECK_EQ(history.size() % 2, 0);
        const int64_t n_h = static_cast<int64_t>(history.size());
        const int64_t n_pairs = n_h / 2;
        static const bool fast_restore_hist =
            util::get_bool_env("XLLM_DSV41_W5Y_FAST_RESTORE_HISTORY", true);
        if (fast_restore_hist && n_pairs <= 512) {
          static thread_local torch::Tensor w5y_eh_pin[4];
          static thread_local uint32_t w5y_eh_seq = 0;
          torch::Tensor& pin = w5y_eh_pin[(w5y_eh_seq++) & 3u];
          if (!pin.defined() || pin.numel() < n_h) {
            pin = torch::empty(
                {std::max<int64_t>(n_h, 256)},
                torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
          }
          std::memcpy(pin.data_ptr<int32_t>(), history.data(),
                      static_cast<size_t>(n_h) * sizeof(int32_t));
          torch::Tensor pairs_dev = pin.narrow(0, 0, n_h)
                                        .to(device(), /*non_blocking=*/true)
                                        .reshape({n_pairs, 2});
          engram_hash_->restore_history_fast_i32(pairs_dev);
        } else {
          engram_hash_->restore_history(torch::tensor(history, torch::kInt32)
                                            .reshape({-1, 2})
                                            .to(device()));
        }
      }
      const auto& lookback = params.embedding.engram_lookback_token_ids;
      std::optional<torch::Tensor> lookback_tensor;
      if (!lookback.empty()) {
        const int64_t n_lb = static_cast<int64_t>(lookback.size());
        static thread_local torch::Tensor w5x_lb_pin[4];
        static thread_local uint32_t w5x_lb_seq = 0;
        torch::Tensor& pin = w5x_lb_pin[(w5x_lb_seq++) & 3u];
        if (!pin.defined() || pin.numel() < n_lb) {
          pin = torch::empty(
              {std::max<int64_t>(n_lb, 256)},
              torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
        }
        std::memcpy(pin.data_ptr<int32_t>(), lookback.data(),
                    static_cast<size_t>(n_lb) * sizeof(int32_t));
        lookback_tensor = pin.narrow(0, 0, n_lb)
                              .to(device(), /*non_blocking=*/true)
                              .reshape({requests, -1});
      }
      torch::Tensor hashes;
      if (idle_dp_shard) {
        auto [single_hashes, gate_mask] = engram_hash_->forward(
            active_tokens.narrow(0, 0, active_per_req_q),
            active_positions.narrow(0, 0, active_per_req_q),
            active_swa_table.narrow(0, 0, 1),
            swa.size(1),
            0,
            std::nullopt);
        if (active_reqs > 1) {
          const int64_t pad_rows = (active_reqs - 1) * active_per_req_q;
          hashes = torch::cat(
              {single_hashes,
               torch::zeros({pad_rows, single_hashes.size(1),
                             single_hashes.size(2)},
                            single_hashes.options())},
              0);
          mask = torch::cat(
              {gate_mask, torch::zeros({pad_rows}, gate_mask.options())}, 0);
        } else {
          hashes = std::move(single_hashes);
          mask = std::move(gate_mask);
        }
      } else if (batched) {
        static const bool w6r_batched_engram_hash =
            util::get_bool_env("XLLM_DSV41_W6R_BATCHED_ENGRAM_HASH", false);
        static const bool engram_split_b32 =
            util::get_bool_env("XLLM_DSV41_ENGRAM_SPLIT_B32", false);
        bool did_w6r_batched_hash = false;
        static const int64_t w7a_eg_max_reqs =
            util::get_bool_env("XLLM_DSV41_W7A_UNLOCK_M96", false) ? 16 : 8;
        static const int64_t w7a_eg_max_toks =
            util::get_bool_env("XLLM_DSV41_W7A_UNLOCK_M96", false) ? 128 : 24;
        if (w6r_batched_engram_hash && dp_size() == 1 &&
            active_reqs == requests && requests >= 2 && requests <= w7a_eg_max_reqs &&
            per_req_q > 0 && per_req_q <= 16 &&
            args_.engram_layer_ids().size() == 2 &&
            requests * per_req_q <= w7a_eg_max_toks) {
          const int64_t l0_chk = args_.engram_layer_ids()[0];
          const int64_t l1_chk = args_.engram_layer_ids()[1];
          if (engram_tables_[l0_chk] && engram_tables_[l1_chk] &&
              engram_tables_[l0_chk]->is_cpu_offload_aot() &&
              engram_tables_[l1_chk]->is_cpu_offload_aot() &&
              engram_tables_[l0_chk]->head_start() == engram_tables_[l1_chk]->head_start() &&
              engram_tables_[l0_chk]->local_heads() == engram_tables_[l1_chk]->local_heads()) {
            int64_t starts_arr[16] = {0};
            for (int64_t row = 0; row < requests; ++row) {
              starts_arr[row] = context_lengths[row] - per_req_q;
            }
            std::tie(hashes, mask) = engram_hash_->forward_batched_local_i32(
                tokens, positions, swa_table, swa.size(1),
                requests, per_req_q, starts_arr,
                engram_tables_[l0_chk]->head_start(),
                engram_tables_[l0_chk]->local_heads(),
                lookback_tensor);
            did_w6r_batched_hash = true;
          }
        } else if (engram_split_b32 && w6r_batched_engram_hash && dp_size() == 1 &&
                   active_reqs == requests &&
                   w7a_eg_max_reqs == 16 &&
                   requests > 16 && requests <= 32 &&
                   per_req_q > 0 && per_req_q <= 16 &&
                   args_.engram_layer_ids().size() == 2 &&
                   requests * per_req_q <= w7a_eg_max_toks &&
                   util::get_bool_env("XLLM_DSV41_BATCH_DECODE_ENGRAM", true) &&
                   util::get_bool_env("XLLM_DSV41_ENGRAM_CPU_LUT_DEQUANT", true)) {
          const int64_t l0_chk = args_.engram_layer_ids()[0];
          const int64_t l1_chk = args_.engram_layer_ids()[1];
          const int64_t c0 = 16;
          const int64_t c1 = requests - c0;
          if (engram_tables_[l0_chk] && engram_tables_[l1_chk] &&
              engram_tables_[l0_chk]->is_cpu_offload_aot() &&
              engram_tables_[l1_chk]->is_cpu_offload_aot() &&
              engram_tables_[l0_chk]->head_start() == engram_tables_[l1_chk]->head_start() &&
              engram_tables_[l0_chk]->local_heads() == engram_tables_[l1_chk]->local_heads() &&
              engram_tables_[l0_chk]->group() != nullptr &&
              engram_tables_[l0_chk]->group() == engram_tables_[l1_chk]->group() &&
              engram_tables_[l0_chk]->group()->world_size() > 1 &&
              kernel::musa::w10e_tree_2l_active_for_batch(requests, per_req_q) == 0 &&
              kernel::musa::w10e_tree_2l_active_for_batch(c0, per_req_q) == 0 &&
              kernel::musa::w10e_tree_2l_active_for_batch(c1, per_req_q) == 0) {
            int64_t starts0[16] = {0};
            int64_t starts1[16] = {0};
            for (int64_t r = 0; r < c0; ++r) {
              starts0[r] = context_lengths[r] - per_req_q;
            }
            for (int64_t r = 0; r < c1; ++r) {
              starts1[r] = context_lengths[c0 + r] - per_req_q;
            }
            const int64_t h_start = engram_tables_[l0_chk]->head_start();
            const int64_t l_heads = engram_tables_[l0_chk]->local_heads();
            const int64_t tok0 = c0 * per_req_q;
            const int64_t tok1 = c1 * per_req_q;
            const std::optional<torch::Tensor> lb0 =
                lookback_tensor.has_value()
                    ? std::make_optional(lookback_tensor->narrow(0, 0, c0))
                    : std::nullopt;
            const std::optional<torch::Tensor> lb1 =
                lookback_tensor.has_value()
                    ? std::make_optional(lookback_tensor->narrow(0, c0, c1))
                    : std::nullopt;
            auto [h0, m0] = engram_hash_->forward_batched_local_i32(
                tokens.narrow(0, 0, tok0), positions.narrow(0, 0, tok0),
                swa_table.narrow(0, 0, c0), swa.size(1),
                c0, per_req_q, starts0, h_start, l_heads, lb0);
            auto [h1, m1] = engram_hash_->forward_batched_local_i32(
                tokens.narrow(0, tok0, tok1), positions.narrow(0, tok0, tok1),
                swa_table.narrow(0, c0, c1), swa.size(1),
                c1, per_req_q, starts1, h_start, l_heads, lb1);
            hashes = torch::cat({h0, h1}, 0).contiguous();
            mask = torch::cat({m0, m1}, 0).contiguous();
            did_w6r_batched_hash = true;
            LOG_FIRST_N(INFO, 4)
                << "V41_PR18_W6R_ENGRAM_SPLIT_B32_ACTIVE reqs=" << requests
                << " c0=" << c0 << " c1=" << c1 << " q=" << per_req_q
                << " l_heads=" << l_heads;
          }
        }
        if (!did_w6r_batched_hash) {
        std::vector<torch::Tensor> per_request_hashes;
        std::vector<torch::Tensor> per_request_mask;
        per_request_hashes.reserve(requests + 1);
        per_request_mask.reserve(requests + 1);
        for (int64_t row = 0; row < requests; ++row) {
          const std::optional<torch::Tensor> row_lookback =
              lookback_tensor.has_value()
                  ? std::make_optional(lookback_tensor->narrow(0, row, 1))
                  : std::nullopt;
          const int64_t off = row * per_req_q;
          auto [row_hashes, row_mask] =
              engram_hash_->forward(tokens.narrow(0, off, per_req_q),
                                    positions.narrow(0, off, per_req_q),
                                    swa_table.narrow(0, row, 1),
                                    swa.size(1),
                                    context_lengths[row] - per_req_q,
                                    row_lookback,
                                    std::nullopt,
                                    std::nullopt,
                                    {},
                                    {},
                                    requests);
          per_request_hashes.emplace_back(std::move(row_hashes));
          per_request_mask.emplace_back(std::move(row_mask));
        }
        if (active_reqs > requests) {
          if (requests > 16) {
            const uint32_t b_idx = static_cast<uint32_t>(
                active_reqs <= 20 ? 0 : (active_reqs <= 24 ? 1 : (active_reqs <= 28 ? 2 : 3)));
            static std::atomic<uint32_t> b32_eng_fb_logged_mask{0};
            if ((b32_eng_fb_logged_mask.fetch_or(1u << b_idx, std::memory_order_relaxed) &
                 (1u << b_idx)) == 0) {
              LOG(INFO) << "V41_PR18_ENGRAM_PADDED_FALLBACK_B32 reqs=" << requests
                        << " active_reqs=" << active_reqs << " q=" << per_req_q;
            }
          }
          const int64_t pad_rows = (active_reqs - requests) * active_per_req_q;
          const auto& ref_h = per_request_hashes.front();
          const auto& ref_m = per_request_mask.front();
          per_request_hashes.emplace_back(torch::zeros(
              {pad_rows, ref_h.size(1), ref_h.size(2)}, ref_h.options()));
          per_request_mask.emplace_back(
              torch::zeros({pad_rows}, ref_m.options()));
        }
        hashes = torch::cat(per_request_hashes, 0);
        mask = torch::cat(per_request_mask, 0);
        }
      } else if (tiled_hash) {
        const int64_t prior = context_length - tokens.numel();
        const int64_t depth = args_.engram_max_ngram_size() - 1;
        CHECK_GT(depth, 0);
        CHECK_LT(depth, tile_rows);
        // Select predecessors before the tile touches a wrapping SWA table.
        static const bool engram_tiled_hoist =
            util::get_bool_env("XLLM_DSV41_ENGRAM_TILED_HOIST", false);
        if (engram_tiled_hoist && engram_hash_->aot_active()) {
          // Round 34: the per-tile wrapper re-converted the SAME
          // tokens/positions/table slices to int64 and re-flipped the
          // lookback window on every tile (75 launches per request, ~1300
          // aten ops per chunk, GPU 24% busy inside this scope). Hoist the
          // conversions and the flip to one per chunk and pre-allocate the
          // tile outputs and scratch: the wrapper's .to(int64).contiguous()
          // calls become no-ops on the pre-converted views and the AOT
          // launcher writes through the slice pointers. Bit-identical by
          // construction: same conversions on the same values,
          // narrow-of-flip == flip-of-narrow for the lookback window, the
          // 512-aligned u32 mask packing keeps its tail-word padding, and
          // every tile boundary is a multiple of tile_rows (so the packed
          // slices stay 4-aligned inside the chunk buffers).
          const int64_t total = tokens.numel();
          const torch::Tensor tokens64 = tokens.to(torch::kInt64);
          const torch::Tensor positions64 = positions.to(torch::kInt64);
          const torch::Tensor pages64 = swa_table.to(torch::kInt64);
          const torch::Tensor flipped64 = tokens64.flip({0});
          hashes = torch::empty({total, 2, 24},
                                tokens.options().dtype(torch::kInt32));
          torch::Tensor active_storage =
              torch::empty({(total + 3) / 4 * 4},
                           tokens.options().dtype(torch::kBool));
          torch::Tensor slots_scratch = torch::empty(
              {tile_rows}, tokens.options().dtype(torch::kInt32));
          torch::Tensor mapped_scratch = torch::empty(
              {tile_rows}, tokens.options().dtype(torch::kInt32));
          layer::deepseek_v41_for_each_prefill_tile(
              tokens.numel(), [&](int64_t start, int64_t count) {
                const std::optional<torch::Tensor> input_lookback =
                    start == 0
                        ? lookback_tensor
                        : std::make_optional(
                              flipped64.narrow(0, total - start, depth)
                                  .unsqueeze(0));
                engram_hash_->forward(tokens64.narrow(0, start, count),
                                      positions64.narrow(0, start, count),
                                      pages64,
                                      swa.size(1),
                                      prior + start,
                                      input_lookback,
                                      hashes.narrow(0, start, count),
                                      active_storage.narrow(
                                          0, start, (count + 3) / 4 * 4),
                                      slots_scratch,
                                      mapped_scratch);
              });
          mask = active_storage.narrow(0, 0, total);
        } else {
          std::vector<torch::Tensor> hash_tiles;
          std::vector<torch::Tensor> mask_tiles;
          layer::deepseek_v41_for_each_prefill_tile(
              tokens.numel(), [&](int64_t start, int64_t count) {
                const std::optional<torch::Tensor> input_lookback =
                    start == 0 ? lookback_tensor
                               : std::make_optional(
                                     tokens.narrow(0, start - depth, depth)
                                         .flip({0})
                                         .unsqueeze(0));
                auto [tile_hashes, tile_mask] =
                    engram_hash_->forward(tokens.narrow(0, start, count),
                                          positions.narrow(0, start, count),
                                          swa_table,
                                          swa.size(1),
                                          prior + start,
                                          input_lookback);
                hash_tiles.emplace_back(std::move(tile_hashes));
                mask_tiles.emplace_back(std::move(tile_mask));
              });
          hashes = torch::cat(hash_tiles, 0);
          mask = torch::cat(mask_tiles, 0);
        }
      } else {
        auto [single_hashes, gate_mask] =
            engram_hash_->forward(tokens,
                                  positions,
                                  swa_table,
                                  swa.size(1),
                                  context_length - tokens.numel(),
                                  lookback_tensor);
        if (active_reqs > 1) {
          const int64_t pad_rows = (active_reqs - 1) * active_per_req_q;
          hashes = torch::cat(
              {single_hashes,
               torch::zeros({pad_rows, single_hashes.size(1),
                             single_hashes.size(2)},
                            single_hashes.options())},
              0);
          mask = torch::cat(
              {gate_mask, torch::zeros({pad_rows}, gate_mask.options())}, 0);
        } else {
          hashes = std::move(single_hashes);
          mask = std::move(gate_mask);
        }
      }
      if (dp_size() > 1) {
        const torch::Tensor global_hashes =
            dp_uniform_rows
                ? dp_group_->allgather_base_sync(hashes.contiguous())
                      .flatten(0, 1)
                : parallel_state::gather(
                      hashes.contiguous(), dp_group_, dp_token_nums);
        int64_t dp_row_start = 0;
        for (int64_t r = 0; r < dp_group_->rank(); ++r) {
          dp_row_start += dp_token_nums[r];
        }
        for (int64_t layer : args_.engram_layer_ids()) {
          engram_rows[layer] =
              engram_tables_[layer]
                  ->lookup(global_hashes.select(1, engram_indices_[layer]))
                  .narrow(0, dp_row_start, active_tokens.numel())
                  .flatten(1)
                  .contiguous();
        }
      } else {
        bool can_async_engram = async_engram_env && !batched && !active_batched &&
                                !idle_dp_shard && tokens.numel() > 128 &&
                                !args_.engram_layer_ids().empty();
        if (can_async_engram) {
          for (int64_t layer : args_.engram_layer_ids()) {
            if (layer <= 0 || !engram_tables_[layer] ||
                !engram_tables_[layer]->is_cpu_offload_aot()) {
              can_async_engram = false;
              break;
            }
          }
        }
        if (can_async_engram) {
          std::vector<std::pair<int64_t,
                                std::shared_ptr<layer::DeepseekV41EngramEmbedding::AsyncCpuGatherJob>>>
              ordered_jobs;
          ordered_jobs.reserve(args_.engram_layer_ids().size());
          for (int64_t layer : args_.engram_layer_ids()) {
            auto job = engram_tables_[layer]->prepare_cpu_gather_job(
                hashes.select(1, engram_indices_[layer]));
            async_engram.jobs[static_cast<size_t>(layer)] = job;
            ordered_jobs.emplace_back(layer, std::move(job));
          }
          async_engram.bg_thread =
              std::thread([this, jobs = std::move(ordered_jobs)]() {
                for (const auto& kv : jobs) {
                  engram_tables_[kv.first]->execute_cpu_gather_job(*kv.second);
                }
              });
        } else {
          // Wave 5A-5: Batch all Engram layers (L1+L14) into ONE D2H sync + ONE
          // Custom IPC AllGather during decode (q <= 128)!
          static const bool batch_decode_engram =
              util::get_bool_env("XLLM_DSV41_BATCH_DECODE_ENGRAM", true);
          bool can_batch = batch_decode_engram &&
                           args_.engram_layer_ids().size() == 2 &&
                           hashes.size(0) <= 128;
          int64_t h_start = -1, l_heads = -1;
          ProcessGroup* eg = nullptr;
          if (can_batch) {
            for (int64_t layer : args_.engram_layer_ids()) {
              if (!engram_tables_[layer] || !engram_tables_[layer]->is_cpu_offload_aot()) {
                can_batch = false;
                break;
              }
              if (h_start < 0) {
                h_start = engram_tables_[layer]->head_start();
                l_heads = engram_tables_[layer]->local_heads();
                eg = engram_tables_[layer]->group();
              } else if (engram_tables_[layer]->head_start() != h_start ||
                         engram_tables_[layer]->local_heads() != l_heads ||
                         engram_tables_[layer]->group() != eg) {
                can_batch = false;
                break;
              }
            }
          }
          if (can_batch && eg != nullptr && eg->world_size() > 1) {
            const int64_t q_rows = hashes.size(0);
            const int64_t l0 = args_.engram_layer_ids()[0];
            const int64_t l1 = args_.engram_layer_ids()[1];
            const int64_t world = eg->world_size();
            static const bool cpu_lut_engram =
                util::get_bool_env("XLLM_DSV41_ENGRAM_CPU_LUT_DEQUANT", true);
            static const int64_t w7a_lut_max_q =
                util::get_bool_env("XLLM_DSV41_W7A_UNLOCK_M96", false) ? 128 : 24;
            if (cpu_lut_engram && q_rows > 0 && q_rows <= w7a_lut_max_q) {
              const int64_t dim = engram_tables_[l0]->dim();
              const int64_t local_cols = l_heads * dim;
              const bool direct_i32 =
                  hashes.scalar_type() == torch::kInt32 && hashes.is_contiguous() &&
                  hashes.dim() == 3;
              const double pe_t0 = do_prof_tgt ? prof_now_ms() : 0.0;
              const auto st = c10::musa::getCurrentMUSAStream(device().index()).stream();
              struct W5zEngramCache {
                torch::Tensor h_pin;
                torch::Tensor lut_pin[4];
                torch::Tensor stacked_dev;
                torch::Tensor ag_dev;
                musaEvent_t d2h_ev = nullptr;
                uint32_t seq = 0;
              };
              static thread_local std::unordered_map<int32_t, W5zEngramCache> w5z_ec;
              auto& ec = w5z_ec[device().index()];
              torch::Tensor hashes_cpu;
              const int32_t* hptr = nullptr;
              int64_t n_layers_h = 0, n_heads_h = 0;
              static const bool w6p_engram_spin =
                  util::get_bool_env("XLLM_DSV41_W6P_ENGRAM_SPIN_SYNC", true);
              if (direct_i32) {
                const int64_t h_elems = hashes.numel();
                if (!ec.h_pin.defined() || ec.h_pin.numel() < h_elems) {
                  ec.h_pin = torch::empty(
                      {std::max<int64_t>(h_elems, 24 * 2 * 24)},
                      torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt32).pinned_memory(true));
                }
                musaMemcpyAsync(ec.h_pin.data_ptr<int32_t>(), hashes.data_ptr<int32_t>(),
                                static_cast<size_t>(h_elems) * sizeof(int32_t),
                                musaMemcpyDeviceToHost, st);
                if (w6p_engram_spin) {
                  if (ec.d2h_ev == nullptr) {
                    musaEventCreateWithFlags(&ec.d2h_ev, musaEventDisableTiming);
                  }
                  musaEventRecord(ec.d2h_ev, st);
                  while (musaEventQuery(ec.d2h_ev) == musaErrorNotReady) {
#if defined(__x86_64__) || defined(__i386__)
                    __builtin_ia32_pause();
#endif
                  }
                } else {
                  musaStreamSynchronize(st);
                }
                hptr = ec.h_pin.data_ptr<int32_t>();
                n_layers_h = hashes.size(1);
                n_heads_h = hashes.size(2);
              } else {
                hashes_cpu = hashes.narrow(2, h_start, l_heads)
                                 .to(torch::kCPU, torch::kInt64)
                                 .contiguous();
              }
              const double pe_t1 = do_prof_tgt ? prof_now_ms() : 0.0;
              const int64_t need_lut_rows = std::max<int64_t>(2 * q_rows, 48);
              auto& pin = ec.lut_pin[(ec.seq++) & 3u];
              if (!pin.defined() || pin.size(0) < need_lut_rows || pin.size(1) != l_heads || pin.size(2) != dim) {
                pin = torch::empty(
                    {need_lut_rows, l_heads, dim},
                    torch::TensorOptions().device(torch::kCPU).dtype(torch::kBFloat16).pinned_memory(true));
              }
              c10::BFloat16* dst = pin.data_ptr<c10::BFloat16>();
              if (direct_i32) {
                const int64_t h_off = (n_heads_h == l_heads) ? 0 : h_start;
                engram_tables_[l0]->dequant_cpu_i32_slice_into(
                    hptr, q_rows, n_layers_h, n_heads_h, engram_indices_[l0], h_off, l_heads, dst);
                engram_tables_[l1]->dequant_cpu_i32_slice_into(
                    hptr, q_rows, n_layers_h, n_heads_h, engram_indices_[l1], h_off, l_heads,
                    dst + q_rows * local_cols);
              } else {
                engram_tables_[l0]->dequant_cpu_columns_into(
                    hashes_cpu.select(1, engram_indices_[l0]).contiguous(), dst);
                engram_tables_[l1]->dequant_cpu_columns_into(
                    hashes_cpu.select(1, engram_indices_[l1]).contiguous(),
                    dst + q_rows * local_cols);
              }
              const double pe_t2 = do_prof_tgt ? prof_now_ms() : 0.0;
              if (!ec.stacked_dev.defined() || ec.stacked_dev.size(0) < need_lut_rows ||
                  ec.stacked_dev.size(1) != l_heads || ec.stacked_dev.size(2) != dim) {
                ec.stacked_dev = torch::empty(
                    {need_lut_rows, l_heads, dim},
                    torch::TensorOptions().device(device()).dtype(torch::kBFloat16));
              }
              if (!ec.ag_dev.defined() || ec.ag_dev.numel() < world * need_lut_rows * local_cols) {
                ec.ag_dev = torch::empty(
                    {world * need_lut_rows * local_cols},
                    torch::TensorOptions().device(device()).dtype(torch::kBFloat16));
              }
              torch::Tensor stacked = ec.stacked_dev.narrow(0, 0, 2 * q_rows);
              musaMemcpyAsync(stacked.data_ptr<c10::BFloat16>(), dst,
                              static_cast<size_t>(2 * q_rows * local_cols) * sizeof(c10::BFloat16),
                              musaMemcpyHostToDevice, st);
              static const bool w6r_engram_kshard =
                  util::get_bool_env("XLLM_DSV41_W6R_ENGRAM_TP8_KSHARD", false);
              if (w6r_engram_kshard && dp_size() == 1 && world == 8 && local_cols == 768) {
                engram_rows[l0] = stacked.narrow(0, 0, q_rows).reshape({q_rows, local_cols});
                engram_rows[l1] = stacked.narrow(0, q_rows, q_rows).reshape({q_rows, local_cols});
                if (do_prof_tgt) {
                  musaStreamSynchronize(st);
                  const double pe_t3 = prof_now_ms();
                  LOG_FIRST_N(INFO, 20) << "VLM_PROF_ENGRAM_DETAIL q=" << q_rows
                                        << " pre_ms=" << (pe_t0 - p_t0)
                                        << " d2h_ms=" << (pe_t1 - pe_t0)
                                        << " lut_ms=" << (pe_t2 - pe_t1)
                                        << " h2d_ag_ms=" << (pe_t3 - pe_t2)
                                        << " kshard=1";
                }
              } else if (auto gathered = xllm::musa_allgather_custom(
                  eg, stacked,
                  ec.ag_dev.narrow(0, 0, world * 2 * q_rows * local_cols)
                      .view({world, 2 * q_rows, l_heads, dim}))) {
                auto [r0, r1] = kernel::musa::v13_engram_unpack_2layers(
                    *gathered, world, q_rows, local_cols);
                engram_rows[l0] = std::move(r0);
                engram_rows[l1] = std::move(r1);
                if (do_prof_tgt) {
                  musaStreamSynchronize(st);
                  const double pe_t3 = prof_now_ms();
                  LOG_FIRST_N(INFO, 20) << "VLM_PROF_ENGRAM_DETAIL q=" << q_rows
                                        << " pre_ms=" << (pe_t0 - p_t0)
                                        << " d2h_ms=" << (pe_t1 - pe_t0)
                                        << " lut_ms=" << (pe_t2 - pe_t1)
                                        << " h2d_ag_ms=" << (pe_t3 - pe_t2);
                }
              } else {
                torch::Tensor full =
                    parallel_state::gather(stacked, eg, /*dim=*/1).flatten(1);
                engram_rows[l0] = full.narrow(0, 0, q_rows).contiguous();
                engram_rows[l1] = full.narrow(0, q_rows, q_rows).contiguous();
              }
              LOG_FIRST_N(INFO, 2)
                  << "V41_W5N_CPU_LUT_ENGRAM_ACTIVE q=" << q_rows;
            } else {
              const torch::Tensor all_cols_cpu =
                  hashes.narrow(2, h_start, l_heads)
                      .to(torch::kCPU, torch::kInt64)
                      .contiguous();
              torch::Tensor loc0 = engram_tables_[l0]->local_from_cpu_columns(
                  all_cols_cpu.select(1, engram_indices_[l0]).contiguous(), device());
              torch::Tensor loc1 = engram_tables_[l1]->local_from_cpu_columns(
                  all_cols_cpu.select(1, engram_indices_[l1]).contiguous(), device());
              torch::Tensor stacked = torch::cat({loc0, loc1}, 0).contiguous();
              const int64_t dim = stacked.size(2);
              torch::Tensor full;
              if (auto gathered = xllm::musa_allgather_custom(eg, stacked)) {
                full = gathered->view({world, 2 * q_rows, l_heads, dim})
                           .permute({1, 0, 2, 3})
                           .reshape({2 * q_rows, world * l_heads * dim})
                           .contiguous();
              } else {
                full = parallel_state::gather(stacked, eg, /*dim=*/1).flatten(1);
              }
              engram_rows[l0] = full.narrow(0, 0, q_rows).contiguous();
              engram_rows[l1] = full.narrow(0, q_rows, q_rows).contiguous();
              LOG_FIRST_N(INFO, 2)
                  << "V41_W5A_BATCH_DECODE_ENGRAM_ACTIVE q=" << q_rows;
            }
          } else {
            for (int64_t layer : args_.engram_layer_ids()) {
              engram_rows[layer] =
                  engram_tables_[layer]
                      ->lookup(hashes.select(1, engram_indices_[layer]))
                      .flatten(1);
            }
          }
        }
      }
    }
    if (do_prof_tgt) { c10::musa::getCurrentMUSAStream(device().index()).synchronize(); p_t_eng = prof_now_ms(); }
    std::optional<torch::Tensor> prepared_embedding;
    const bool has_vlm_input_embedding =
        params.embedding.input_embedding.defined() &&
        params.embedding.input_embedding.numel() > 0;
    if (has_vlm_input_embedding) {
      torch::Tensor emb = params.embedding.input_embedding;
      if (emb.device() != device()) {
        emb = emb.to(device(), /*non_blocking=*/true);
      }
      if (emb.scalar_type() != options_.dtype().toScalarType()) {
        emb = emb.to(options_.dtype().toScalarType());
      }
      CHECK_EQ(emb.dim(), 2);
      CHECK_EQ(emb.size(0), orig_tokens_numel);
      if (active_tokens.numel() > orig_tokens_numel) {
        const int64_t pad_rows = active_tokens.numel() - orig_tokens_numel;
        emb = torch::cat(
            {emb, torch::zeros({pad_rows, emb.size(1)}, emb.options())}, 0);
      }
      prepared_embedding = std::move(emb);
    } else if (owner_gather_outside_graph_) {
      prepared_embedding = model_->prepare_embeddings(active_tokens);
    }
    torch::Tensor hidden;
    torch::Tensor precomp_greedy_toks;
    torch::Tensor precomp_local_logits;
    using CacheOnly = layer::DeepseekV41CacheOnlyPrefillGuard;
    if (skip_intermediate_ced_ && !batched && !params.is_spec_verify) {
      const auto local =
          torch::tensor({static_cast<int32_t>(CacheOnly::active())},
                        options_.dtype(torch::kInt32));
      const auto peers = tp_group_->allgather_base_sync(local).to(torch::kCPU);
      CHECK_EQ(peers.numel(), tp_size());
      const int32_t* decisions = peers.data_ptr<int32_t>();
      CacheOnly::retain_if(
          std::all_of(decisions, decisions + tp_size(), [](int32_t value) {
            return value == 1;
          }));
    }
    if (do_prof_tgt) { c10::musa::getCurrentMUSAStream(device().index()).synchronize(); p_t_ced = prof_now_ms(); }
    const bool cache_only = CacheOnly::active();
    CHECK(!cache_only ||
          (skip_intermediate_ced_ && !batched && !params.is_spec_verify));
    std::optional<layer::DeepseekV41DpStepGuard> dp_guard;
    bool dp_all_can_graph = false;
    bool dp_any_needs_capture = false;
    const int64_t unified_cap_length =
        dp_size() > 1 ? std::max(active_context_length, dp_max_context_length)
                      : active_context_length;
    const int64_t dp_capacity_override =
        (dp_size() > 1 && decode_graph_)
            ? decode_graph_->capacity_for(unified_cap_length)
            : 0;
    const int64_t max_graph_reqs = dp_size() > 1 ? 8 : 64;
    const int64_t max_graph_tokens =
        dp_size() > 1
            ? 48
            : layer::deepseek_v41_dp1_row_limit(
                  layer::deepseek_v41_b32_row128_guard_enabled());
    static const bool graph_only_pow2 =
        util::get_bool_env("XLLM_DSV41_GRAPH_ONLY_POW2", false);
    const bool bs_graph_allowed =
        (dp_size() > 1) || !graph_only_pow2 ||
        ((active_reqs & (active_reqs - 1)) == 0);
    // W7H_3A_TARGET_CAP_GUARD: Avoid runtime MUSA graph OOM on rare >32768 outlier contexts.
    static const int64_t w7h_tgt_dyn_cap_max =
        util::get_int_env("XLLM_DSV41_W7H_DYNAMIC_CAPTURE_MAX_CAP", 32768);
    bool w7h_tgt_cap_ok = true;
    if (dp_size() == 1 && w7h_tgt_dyn_cap_max > 0 && decode_graph_ &&
        decode_graph_->capacity_for(unified_cap_length) > w7h_tgt_dyn_cap_max) {
      layer::DeepseekV41DecodeInputs cap_probe{active_tokens,
                                               active_positions,
                                               caches,
                                               active_swa_table,
                                               active_ratio1_table,
                                               active_ratio2_table,
                                               active_context_length,
                                               engram_rows,
                                               mask,
                                               prepared_embedding,
                                               active_batched
                                                   ? active_context_lengths
                                                   : std::vector<int64_t>{},
                                               dp_capacity_override};
      w7h_tgt_cap_ok = decode_graph_->has_captured(cap_probe);
    }
    const bool has_layer_sync = (params.parallel.layer_synchronizer != nullptr);
    std::function<bool(int64_t)> on_layer_done;
    if (has_layer_sync) {
      auto sync = params.parallel.layer_synchronizer;
      const int32_t dev_idx = device().index();
      LOG_FIRST_N(INFO, 4) << "V41_PD_LAYERWISE_PUSH_MAIN_ACTIVE n_layers="
                           << args_.n_layers() << " reqs=" << requests
                           << " toks=" << tokens.numel();
      on_layer_done = [sync = std::move(sync), dev_idx](int64_t layer_idx) {
        return sync->record_current(layer_idx, dev_idx);
      };
    }
    const bool local_can_graph =
        !has_layer_sync && !has_vlm_input_embedding && decode_graph_ && w7h_tgt_cap_ok &&
        decode_graph_->supports_length(unified_cap_length) &&
        active_reqs >= 1 && active_reqs <= max_graph_reqs && bs_graph_allowed &&
        active_tokens.numel() <= max_graph_tokens &&
        (active_per_req_q == 1 ||
         ((params.is_spec_verify || idle_dp_shard) &&
          active_per_req_q <= 16));
    if (dp_size() > 1) {
      dp_guard.emplace(layer::DeepseekV41DpStepContext{
          &parallel_args_, &dp_token_nums, dp_uniform_rows});
      if (decode_graph_) {
        const bool eligible = dp_uniform_rows && local_can_graph;
        bool captured = false;
        if (eligible && full_decode_graph_) {
          layer::DeepseekV41DecodeInputs probe{active_tokens,
                                               active_positions,
                                               caches,
                                               active_swa_table,
                                               active_ratio1_table,
                                               active_ratio2_table,
                                               active_context_length,
                                               engram_rows,
                                               mask,
                                               prepared_embedding,
                                               active_batched
                                                   ? active_context_lengths
                                                   : std::vector<int64_t>{},
                                               dp_capacity_override};
          captured = decode_graph_->has_captured(probe);
        }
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
    }
    const bool use_decode_graph =
        dp_size() > 1 ? dp_all_can_graph : local_can_graph;
    if (use_decode_graph) {
      layer::DeepseekV41DecodeInputs input{active_tokens,
                                           active_positions,
                                           caches,
                                           active_swa_table,
                                           active_ratio1_table,
                                           active_ratio2_table,
                                           active_context_length,
                                           engram_rows,
                                           mask,
                                           prepared_embedding,
                                           active_batched
                                               ? active_context_lengths
                                               : std::vector<int64_t>{},
                                           dp_capacity_override};
      auto run_fn = [this, active_per_req_q](
                        const layer::DeepseekV41DecodeInputs& value,
                        int64_t capacity) {
        if (value.context_lengths.size() > 1) {
          return model_->forward_batched_decode(value.tokens,
                                                value.positions,
                                                value.caches,
                                                value.swa_table,
                                                value.ratio1_table,
                                                value.ratio2_table,
                                                value.context_lengths,
                                                value.engram_rows,
                                                value.engram_mask,
                                                active_per_req_q,
                                                auxiliary_.get(),
                                                capacity);
        }
        return model_->forward_with_capture(value.tokens,
                                            value.positions,
                                            value.caches,
                                            value.swa_table,
                                            value.ratio1_table,
                                            value.ratio2_table,
                                            value.context_length,
                                            value.engram_rows,
                                            value.engram_mask,
                                            auxiliary_.get(),
                                            capacity,
                                            value.prepared_embedding);
      };
      static const bool w5q_graph_greedy =
          util::get_bool_env("XLLM_DSV41_W5Q_GRAPH_GREEDY_HEAD", true);
      static const bool target_greedy_head =
          util::get_bool_env("XLLM_DSV41_TARGET_GREEDY_LOCAL_HEAD", true);
      if (dp_size() > 1 && full_decode_graph_) {
        hidden = decode_graph_->run_dp_lockstep(
            input, dp_any_needs_capture, run_fn);
      } else if (w5q_graph_greedy && target_greedy_head && full_decode_graph_ &&
                 dp_size() == 1 && !owner_attention_ &&
                 active_tokens.numel() > 0 && active_tokens.numel() <= 128) {
        decode_graph_->ensure_skip_greedy_flag(active_tokens.device());
        auto run_greedy_fn = [this, &run_fn](
                                 const layer::DeepseekV41DecodeInputs& value,
                                 int64_t capacity) {
          torch::Tensor h = run_fn(value, capacity);
          torch::Tensor local = model_->project_local_logits(h);
          torch::Tensor g = model_->greedy_tokens_from_local_logits(
              local, decode_graph_->skip_greedy_flag());
          return std::make_tuple(std::move(h), std::move(g), std::move(local));
        };
        std::tie(hidden, precomp_greedy_toks, precomp_local_logits) =
            decode_graph_->run_with_greedy(
                input, full_decode_graph_, run_greedy_fn, params.meta.skip_greedy_head);
        LOG_FIRST_N(INFO, 2) << "V41_W5Q_GRAPH_GREEDY_HEAD_ACTIVE rows=" << active_tokens.numel();
      } else {
        hidden = decode_graph_->run(input, full_decode_graph_, run_fn);
      }
    } else if (active_batched) {
      hidden = model_->forward_batched_decode(active_tokens,
                                              active_positions,
                                              caches,
                                              active_swa_table,
                                              active_ratio1_table,
                                              active_ratio2_table,
                                              active_context_lengths,
                                              engram_rows,
                                              mask,
                                              active_per_req_q,
                                              auxiliary_.get(),
                                              /*decode_capacity=*/0,
                                              prepared_embedding,
                                              on_layer_done);
    } else {
      std::function<std::optional<torch::Tensor>(size_t, int64_t, bool)>
          resolve_engram;
      if (!async_engram.jobs.empty()) {
        resolve_engram = [this, &async_engram](
                             size_t layer_idx,
                             int64_t pad_tail,
                             bool is_early_part) -> std::optional<torch::Tensor> {
          auto it = async_engram.jobs.find(layer_idx);
          if (it == async_engram.jobs.end()) return std::nullopt;
          const layer::DeepseekV41ProfileRange r("V41/Engram/async_resolve");
          return engram_tables_[layer_idx]
              ->finish_lookup_async(*it->second, pad_tail, is_early_part)
              .flatten(1);
        };
      }
      hidden = model_->forward_with_capture(active_tokens,
                                            active_positions,
                                            caches,
                                            active_swa_table,
                                            active_ratio1_table,
                                            active_ratio2_table,
                                            active_context_length,
                                            engram_rows,
                                            mask,
                                            auxiliary_.get(),
                                            /*decode_capacity=*/0,
                                            prepared_embedding,
                                            cache_only,
                                            resolve_engram,
                                            on_layer_done);
    }
    if (!hidden.defined()) {
      if (model_stream.has_value()) {
        model_stream->finish();
      }
      return ModelOutput();
    }
    if (do_prof_tgt) { c10::musa::getCurrentMUSAStream(device().index()).synchronize(); p_t_grp = prof_now_ms(); }
    if (cache_only) {
      CHECK(hidden.defined() && hidden.size(0) == 0);
      if (model_stream.has_value()) {
        model_stream->finish();
      }
      return ModelOutput(hidden);
    }
    ModelOutput output =
        auxiliary_ ? auxiliary_->finalize(hidden) : ModelOutput(hidden);
    if (dp_padded) {
      output.hidden_states =
          output.hidden_states.narrow(0, 0, orig_tokens_numel);
      if (output.aux_hidden_states.defined()) {
        output.aux_hidden_states =
            output.aux_hidden_states.narrow(0, 0, orig_tokens_numel);
      }
      hidden = output.hidden_states;
    }
    static const bool zerocopy_prefill_tail =
        util::get_bool_env("XLLM_DSV41_ZEROCOPY_PREFILL_TAIL", true);
    if (bounded_replay_ && native_dspark_ && model_->output_row_offset() > 0) {
      CHECK(is_prefill_role_mode() && !batched && !params.is_spec_verify);
      CHECK_EQ(hidden.size(0) + model_->output_row_offset(), tokens.numel());
      CHECK(output.aux_hidden_states.defined());
      CHECK_EQ(output.aux_hidden_states.size(0), hidden.size(0));
      if (!zerocopy_prefill_tail) {
        // Legacy fallback: pad tail back to full prompt rows.
        hidden = layer::deepseek_v41_pad_prefill_tail(hidden, tokens.numel());
        output.hidden_states = hidden;
        output.aux_hidden_states = layer::deepseek_v41_pad_prefill_tail(
            output.aux_hidden_states, tokens.numel());
      } else {
        LOG_FIRST_N(INFO, 2)
            << "V41_W46_ZEROCOPY_PREFILL_TAIL_ACTIVE tail_rows="
            << hidden.size(0) << " full_rows=" << tokens.numel();
      }
    }
    if (owner_attention_) {
      // Target head and draft are still TP8. Only owner computed these values;
      // broadcast once at the model boundary, never sum an LL-combined output.
      tp_group_->broadcast(hidden, /*root_rank=*/0);
      if (output.aux_hidden_states.defined()) {
        tp_group_->broadcast(output.aux_hidden_states, /*root_rank=*/0);
      }
    }
    // W7F_1_DP_PADDED_GREEDY: Preserve graph-computed greedy tokens even when
    // dp_padded (reqs=5,6,7,9,10,11,13,14,15), avoiding duplicate lm_head + AG!
    if (precomp_greedy_toks.defined()) {
      output.precomputed_greedy_tokens = dp_padded
          ? precomp_greedy_toks.narrow(0, 0, orig_tokens_numel)
          : std::move(precomp_greedy_toks);
    }
    if (precomp_local_logits.defined()) {
      output.precomputed_local_logits = dp_padded
          ? precomp_local_logits.narrow(0, 0, orig_tokens_numel)
          : std::move(precomp_local_logits);
      if (!owner_attention_) {
        last_decode_local_logits_ = output.precomputed_local_logits;
        last_decode_hidden_ptr_ = output.hidden_states.data_ptr();
      }
    }
    if (model_stream.has_value()) {
      model_stream->record_output(hidden);
      if (output.aux_hidden_states.defined()) {
        model_stream->record_output(output.aux_hidden_states);
      }
      if (output.precomputed_greedy_tokens.defined()) {
        model_stream->record_output(output.precomputed_greedy_tokens);
      }
      if (output.precomputed_local_logits.defined()) {
        model_stream->record_output(output.precomputed_local_logits);
      }
      model_stream->finish();
    }
    if (do_prof_tgt) {
      c10::musa::getCurrentMUSAStream(device().index()).synchronize();
      p_t_fin = prof_now_ms();
      LOG_FIRST_N(INFO, 60) << "VLM_PROF_TGT_DETAIL q=" << active_tokens.numel()
                            << " ctx=" << active_context_length
                            << " engram_ms=" << (p_t_eng - p_t0)
                            << " ced_ms=" << (p_t_ced - p_t_eng)
                            << " graph_ms=" << (p_t_grp - p_t_ced)
                            << " fin_ms=" << (p_t_fin - p_t_grp)
                            << " sum_ms=" << (p_t_fin - p_t0);
    }
    return output;
  }

  torch::Tensor logits(const torch::Tensor& hidden,
                       const torch::Tensor& selected) override {
    CHECK(model_);
    const int64_t offset = model_->output_row_offset();
    const bool padded_tail = bounded_replay_ && native_dspark_ && offset > 0 &&
                             hidden.size(0) == offset + model_->replay_window();
    if (padded_tail) {
      return model_->logits(hidden.narrow(0, offset, hidden.size(0) - offset),
                            defined(selected));
    }
    return model_->logits(hidden, defined(selected));
  }

  torch::Tensor logits(const torch::Tensor& hidden,
                       const torch::Tensor& selected,
                       torch::Tensor& out_hidden) override {
    CHECK(model_);
    const int64_t offset = model_->output_row_offset();
    const bool padded_tail = bounded_replay_ && native_dspark_ && offset > 0 &&
                             hidden.size(0) == offset + model_->replay_window();
    const torch::Tensor computed =
        padded_tail ? hidden.narrow(0, offset, hidden.size(0) - offset)
                    : hidden;
    out_hidden = model_->select_hidden(computed, defined(selected));
    return model_->project_logits(out_hidden);
  }

  torch::Tensor greedy_tokens(const torch::Tensor& hidden,
                              const torch::Tensor& selected,
                              torch::Tensor& out_hidden) {
    CHECK(model_);
    const int64_t offset = model_->output_row_offset();
    const bool padded_tail = bounded_replay_ && native_dspark_ && offset > 0 &&
                             hidden.size(0) == offset + model_->replay_window();
    const torch::Tensor computed =
        padded_tail ? hidden.narrow(0, offset, hidden.size(0) - offset)
                    : hidden;
    out_hidden = model_->select_hidden(computed, defined(selected));
    return model_->project_greedy_tokens(out_hidden);
  }

  bool fast_topk_sample(
      const torch::Tensor& hidden,
      const torch::Tensor& selected,
      const SamplingParameters& sampling_params,
      int64_t max_top_k,
      torch::Tensor& out_hidden,
      torch::Tensor& out_next_tokens,
      torch::Tensor& out_sparse_ids,
      torch::Tensor& out_sparse_probs,
      const torch::Tensor& precomp_local_logits = torch::Tensor()) {
    CHECK(model_);
    const int64_t offset = model_->output_row_offset();
    const bool padded_tail = bounded_replay_ && native_dspark_ && offset > 0 &&
                             hidden.size(0) == offset + model_->replay_window();
    const torch::Tensor computed =
        padded_tail ? hidden.narrow(0, offset, hidden.size(0) - offset)
                    : hidden;
    const auto sel_opt = defined(selected);
    out_hidden = model_->select_hidden(computed, sel_opt);
    torch::Tensor precomp_local;
    static const bool mk_reuse_graph_logits =
        util::get_bool_env("XLLM_DSV41_MK_REUSE_GRAPH_LOGITS", true);
    if (mk_reuse_graph_logits && last_decode_local_logits_.defined() &&
        computed.data_ptr() == last_decode_hidden_ptr_) {
      if (!sel_opt.has_value() || sel_opt->numel() == 0) {
        precomp_local = last_decode_local_logits_;
      } else if (sel_opt->numel() == last_decode_local_logits_.size(0) &&
                 out_hidden.data_ptr() == computed.data_ptr()) {
        precomp_local = last_decode_local_logits_;
      } else {
        precomp_local =
            last_decode_local_logits_.index_select(0, sel_opt->to(torch::kInt64));
      }
    }
    return model_->project_fast_topk_sample(out_hidden,
                                            sampling_params,
                                            max_top_k,
                                            out_next_tokens,
                                            out_sparse_ids,
                                            out_sparse_probs,
                                            precomp_local_logits.defined() ? precomp_local_logits : precomp_local);
  }

  torch::Device device() const override { return options_.device(); }
  const torch::TensorOptions& options() const override { return options_; }

  void prepare_expert_weight(
      int32_t /*layer_id*/,
      const std::vector<int32_t>& /*expert_ids*/) override {
    LOG(FATAL)
        << "Native V4.1 uses fixed expert ownership; EPLB is unsupported";
  }

  void update_expert_weight(int32_t /*layer_id*/) override {
    LOG(FATAL)
        << "Native V4.1 uses fixed expert ownership; EPLB is unsupported";
  }

 private:
  static bool is_pd_prefill_mode() {
    const auto& config = DisaggPDConfig::get_instance();
    return config.enable_disagg_pd() && !config.enable_pd_ooc() &&
           config.instance_role() == "PREFILL";
  }

  static bool is_single_node_prefill_only() {
    return util::get_bool_env("XLLM_DSV41_SINGLE_NODE_PREFILL_ONLY", false);
  }

  static bool is_single_node_hybrid() {
    return util::get_bool_env("XLLM_DSV41_SINGLE_NODE_HYBRID", false);
  }

  static bool is_prefill_role_mode() {
    return is_pd_prefill_mode() || is_single_node_prefill_only() ||
           is_single_node_hybrid();
  }

  ModelOutput forward_tiled_prefill(const torch::Tensor& tokens,
                                    const torch::Tensor& positions,
                                    std::vector<KVCache>& kv_caches,
                                    const ModelInputParams& params,
                                    int64_t context_length) {
    const int64_t total_q = tokens.numel();
    const int64_t tile = prefill_row_limit_;
    CHECK_GT(tile, 0);
    CHECK_GE(context_length, total_q);
    const int64_t prior = context_length - total_q;
    torch::Tensor full_hidden;
    torch::Tensor full_aux;
    for (int64_t start = 0; start < total_q; start += tile) {
      const int64_t count = std::min(tile, total_q - start);
      const bool is_first = (start == 0);
      const bool is_last = (start + count == total_q);
      ModelInputParams tile_params = params;
      tile_params.attention.host.q_seq_lens = {
          0, static_cast<int32_t>(count)};
      tile_params.attention.host.kv_seq_lens = {
          0, static_cast<int32_t>(prior + start + count)};
      if (params.embedding.input_embedding.defined()) {
        tile_params.embedding.input_embedding =
            params.embedding.input_embedding.narrow(0, start, count);
      }
      if (!is_first) {
        tile_params.embedding.engram_history.clear();
        tile_params.embedding.engram_lookback_token_ids.clear();
        if (engram_hash_) {
          const int64_t depth = args_.engram_max_ngram_size() - 1;
          if (depth > 0 && start >= depth) {
            const torch::Tensor prev_toks =
                tokens.narrow(0, start - depth, depth)
                    .flip({0})
                    .to(torch::kCPU, torch::kInt32)
                    .contiguous();
            const int32_t* ptr = prev_toks.data_ptr<int32_t>();
            tile_params.embedding.engram_lookback_token_ids.assign(
                ptr, ptr + depth);
          }
        }
        tile_params.parallel.layer_wise_load_synchronizer = nullptr;
      }
      if (!is_last) {
        tile_params.parallel.layer_synchronizer = nullptr;
      }
      ModelOutput tile_out = forward(tokens.narrow(0, start, count),
                                     positions.narrow(0, start, count),
                                     kv_caches,
                                     tile_params);
      if (!tile_out.hidden_states.defined()) {
        return ModelOutput();
      }
      // Copy out immediately: AuxHiddenCapture::finalize() returns a slice of
      // its static buffer_ that the next tile overwrites, and preallocating
      // avoids a 2x peak memory spike from torch::cat on long prompts.
      if (!full_hidden.defined()) {
        full_hidden = torch::empty({total_q, tile_out.hidden_states.size(1)},
                                   tile_out.hidden_states.options());
      }
      full_hidden.narrow(0, start, count).copy_(tile_out.hidden_states);
      if (tile_out.aux_hidden_states.defined()) {
        if (!full_aux.defined()) {
          full_aux =
              torch::empty({total_q, tile_out.aux_hidden_states.size(1)},
                           tile_out.aux_hidden_states.options());
        }
        full_aux.narrow(0, start, count).copy_(tile_out.aux_hidden_states);
      }
    }
    ModelOutput combined(std::move(full_hidden));
    if (full_aux.defined()) {
      combined.aux_hidden_states = std::move(full_aux);
    }
    return combined;
  }

  // W7B_P2_PACKED_PREFILL_GROUP_IMPL
  ModelOutput forward_packed_prefill_group(
      const torch::Tensor& group_tokens,
      const torch::Tensor& group_positions,
      std::vector<KVCache>& kv_caches,
      const ModelInputParams& params,
      const std::vector<int64_t>& all_q_starts,
      const std::vector<int64_t>& all_q_lens,
      const std::vector<int64_t>& all_kv_lens,
      int64_t r0,
      int64_t r1,
      bool is_first,
      bool is_last,
      bool compact_aux = false) {
    const int64_t g_reqs = r1 - r0;
    const int64_t g_toks = group_tokens.numel();
    const int64_t base_q = all_q_starts[static_cast<size_t>(r0)];
    std::vector<int64_t> g_q_starts(static_cast<size_t>(g_reqs));
    std::vector<int64_t> g_q_lens(static_cast<size_t>(g_reqs));
    std::vector<int64_t> g_kv_lens(static_cast<size_t>(g_reqs));
    for (int64_t i = 0; i < g_reqs; ++i) {
      const size_t src_idx = static_cast<size_t>(r0 + i);
      g_q_starts[static_cast<size_t>(i)] = all_q_starts[src_idx] - base_q;
      g_q_lens[static_cast<size_t>(i)] = all_q_lens[src_idx];
      g_kv_lens[static_cast<size_t>(i)] = all_kv_lens[src_idx];
    }
    if (!replaying_ && is_first && !params.synchronize_all_layers()) {
      return ModelOutput();
    }
    torch::DeviceGuard guard(device());
    model_->reset_output_row_offset();

    // Erase any stale pending verifications for these request IDs.
    if (native_dspark_ && !replaying_ && !params.embedding.request_ids.empty()) {
      for (int64_t r = r0; r < r1; ++r) {
        if (static_cast<size_t>(r) < params.embedding.request_ids.size()) {
          pending_verifications_.erase(
              params.embedding.request_ids[static_cast<size_t>(r)]);
        }
      }
    }

    // Upload group page tables once.
    auto slice_table = [&](int64_t grp) -> torch::Tensor {
      if (grp < 0 ||
          grp >= static_cast<int64_t>(params.multi_block_tables.size())) {
        return torch::Tensor{};
      }
      const torch::Tensor& t = params.multi_block_tables[grp];
      if (!t.defined()) return torch::Tensor{};
      return t.narrow(0, r0, g_reqs).to(device(), /*non_blocking=*/true);
    };
    const torch::Tensor swa_table = slice_table(0);
    const torch::Tensor ratio1_table = slice_table(ratio1_group_);
    const torch::Tensor ratio2_table = slice_table(ratio2_group_);

    std::vector<layer::DeepseekV41AttentionCache> caches;
    caches.reserve(kv_caches.size());
    for (const KVCache& cache : kv_caches) {
      caches.emplace_back(layer::DeepseekV41AttentionCache{
          layer::deepseek_v41_cache_view(cache.get_swa_cache()),
          layer::deepseek_v41_cache_view(cache.get_k_cache()),
          layer::deepseek_v41_cache_view(cache.get_index_cache()),
          defined(cache.get_compress_kv_state()),
          defined(cache.get_compress_score_state())});
    }

    // Per-request Engram hashing (zero cross-request n-gram leakage) + 1 AsyncEngram gather!
    std::vector<std::optional<torch::Tensor>> engram_rows(args_.n_layers());
    std::optional<torch::Tensor> mask;
    struct PackedAsyncEngram {
      std::unordered_map<
          size_t,
          std::shared_ptr<layer::DeepseekV41EngramEmbedding::AsyncCpuGatherJob>>
          jobs;
      std::thread bg_thread;
      ~PackedAsyncEngram() {
        if (bg_thread.joinable()) bg_thread.join();
      }
    } async_engram;

    if (engram_hash_ != nullptr) {
      const torch::Tensor swa = caches[0].swa;
      if (is_first && !params.embedding.engram_history.empty()) {
        const auto& history = params.embedding.engram_history;
        const int64_t n_h = static_cast<int64_t>(history.size());
        engram_hash_->restore_history_fast_i32(
            torch::tensor(history, torch::kInt32)
                .to(device(), /*non_blocking=*/true)
                .reshape({n_h / 2, 2}));
      }
      const auto& all_lookback = params.embedding.engram_lookback_token_ids;
      const int64_t total_reqs = params.execution_batch.num_reqs;
      const size_t lb_depth =
          all_lookback.empty()
              ? 0
              : all_lookback.size() / static_cast<size_t>(total_reqs);
      const int64_t tile_rows = layer::kDeepseekV41PrefillTileRows;
      const int64_t depth = args_.engram_max_ngram_size() - 1;
      std::vector<torch::Tensor> per_req_hashes;
      std::vector<torch::Tensor> per_req_masks;
      per_req_hashes.reserve(static_cast<size_t>(g_reqs));
      per_req_masks.reserve(static_cast<size_t>(g_reqs));
      for (int64_t i = 0; i < g_reqs; ++i) {
        const int64_t qs = g_q_starts[static_cast<size_t>(i)];
        const int64_t ql = g_q_lens[static_cast<size_t>(i)];
        const int64_t kvl = g_kv_lens[static_cast<size_t>(i)];
        const torch::Tensor tok_r = group_tokens.narrow(0, qs, ql);
        const torch::Tensor pos_r = group_positions.narrow(0, qs, ql);
        const torch::Tensor swa_r = swa_table.narrow(0, i, 1);
        std::optional<torch::Tensor> lb_r;
        if (lb_depth > 0) {
          const size_t off = static_cast<size_t>(r0 + i) * lb_depth;
          std::vector<int32_t> tmp(all_lookback.begin() + off,
                                   all_lookback.begin() + off + lb_depth);
          lb_r = torch::tensor(tmp, torch::kInt32)
                     .to(device(), /*non_blocking=*/true)
                     .reshape({1, static_cast<int64_t>(lb_depth)});
        }
        if (ql > tile_rows && engram_hash_->aot_active()) {
          const int64_t prior = kvl - ql;
          const torch::Tensor tokens64 = tok_r.to(torch::kInt64);
          const torch::Tensor positions64 = pos_r.to(torch::kInt64);
          const torch::Tensor pages64 = swa_r.to(torch::kInt64);
          const torch::Tensor flipped64 = tokens64.flip({0});
          torch::Tensor h_r =
              torch::empty({ql, 2, 24}, tok_r.options().dtype(torch::kInt32));
          torch::Tensor active_storage = torch::empty(
              {(ql + 3) / 4 * 4}, tok_r.options().dtype(torch::kBool));
          torch::Tensor slots_sc = torch::empty(
              {tile_rows}, tok_r.options().dtype(torch::kInt32));
          torch::Tensor mapped_sc = torch::empty(
              {tile_rows}, tok_r.options().dtype(torch::kInt32));
          layer::deepseek_v41_for_each_prefill_tile(
              ql, [&](int64_t start, int64_t cnt) {
                const std::optional<torch::Tensor> in_lb =
                    start == 0
                        ? lb_r
                        : std::make_optional(
                              flipped64.narrow(0, ql - start, depth)
                                  .unsqueeze(0));
                engram_hash_->forward(tokens64.narrow(0, start, cnt),
                                      positions64.narrow(0, start, cnt),
                                      pages64,
                                      swa.size(1),
                                      prior + start,
                                      in_lb,
                                      h_r.narrow(0, start, cnt),
                                      active_storage.narrow(
                                          0, start, (cnt + 3) / 4 * 4),
                                      slots_sc,
                                      mapped_sc);
              });
          per_req_hashes.emplace_back(std::move(h_r));
          per_req_masks.emplace_back(active_storage.narrow(0, 0, ql));
        } else {
          auto [h_r, m_r] = engram_hash_->forward(
              tok_r, pos_r, swa_r, swa.size(1), kvl - ql, lb_r);
          per_req_hashes.emplace_back(std::move(h_r));
          per_req_masks.emplace_back(std::move(m_r));
        }
      }
      const torch::Tensor hashes = torch::cat(per_req_hashes, 0);
      mask = torch::cat(per_req_masks, 0);

      bool can_async = !args_.engram_layer_ids().empty();
      for (int64_t layer : args_.engram_layer_ids()) {
        if (layer <= 0 || !engram_tables_[layer] ||
            !engram_tables_[layer]->is_cpu_offload_aot()) {
          can_async = false;
          break;
        }
      }
      if (can_async) {
        std::vector<
            std::pair<int64_t,
                      std::shared_ptr<
                          layer::DeepseekV41EngramEmbedding::AsyncCpuGatherJob>>>
            ordered_jobs;
        for (int64_t layer : args_.engram_layer_ids()) {
          auto job = engram_tables_[layer]->prepare_cpu_gather_job(
              hashes.select(1, engram_indices_[layer]));
          async_engram.jobs[static_cast<size_t>(layer)] = job;
          ordered_jobs.emplace_back(layer, std::move(job));
        }
        async_engram.bg_thread =
            std::thread([this, jobs = std::move(ordered_jobs)]() {
              for (const auto& kv : jobs) {
                engram_tables_[kv.first]->execute_cpu_gather_job(*kv.second);
              }
            });
      } else {
        for (int64_t layer : args_.engram_layer_ids()) {
          engram_rows[layer] =
              engram_tables_[layer]
                  ->lookup(hashes.select(1, engram_indices_[layer]))
                  .flatten(1)
                  .contiguous();
        }
      }
    }

    std::optional<torch::Tensor> prepared_emb;
    if (params.embedding.input_embedding.defined()) {
      prepared_emb =
          params.embedding.input_embedding.narrow(0, base_q, g_toks);
    }

    std::function<std::optional<torch::Tensor>(size_t, int64_t, bool)>
        resolve_engram;
    if (!async_engram.jobs.empty()) {
      resolve_engram = [this, &async_engram](
                           size_t layer_idx,
                           int64_t pad_tail,
                           bool is_early_part) -> std::optional<torch::Tensor> {
        auto it = async_engram.jobs.find(layer_idx);
        if (it == async_engram.jobs.end()) return std::nullopt;
        return engram_tables_[layer_idx]
            ->finish_lookup_async(*it->second, pad_tail, is_early_part)
            .flatten(1);
      };
    }

    std::function<bool(int64_t)> packed_on_layer_done;
    if (is_last && params.parallel.layer_synchronizer != nullptr) {
      auto sync = params.parallel.layer_synchronizer;
      const int32_t dev_idx = device().index();
      LOG_FIRST_N(INFO, 4) << "V41_PD_LAYERWISE_PUSH_MAIN_ACTIVE n_layers="
                           << args_.n_layers() << " reqs=" << g_reqs
                           << " toks=" << g_toks << " packed=1";
      packed_on_layer_done = [sync = std::move(sync), dev_idx](int64_t layer_idx) {
        return sync->record_current(layer_idx, dev_idx);
      };
    }
    std::vector<int64_t> t_src_starts, t_dst_starts, t_lens;
    const torch::Tensor tail_hidden = model_->forward_packed_prefill(
        group_tokens,
        group_positions,
        caches,
        swa_table,
        ratio1_table,
        ratio2_table,
        g_q_starts,
        g_q_lens,
        g_kv_lens,
        engram_rows,
        mask,
        auxiliary_.get(),
        prepared_emb,
        resolve_engram,
        t_src_starts,
        t_dst_starts,
        t_lens,
        packed_on_layer_done);
    if (!tail_hidden.defined()) {
      return ModelOutput();
    }

    LOG_FIRST_N(INFO, 12) << "V41_W7B_PACKED_PREFILL_ACTIVE reqs=" << g_reqs
                          << " toks=" << g_toks
                          << " tail=" << tail_hidden.size(0);

    ModelOutput tail_out =
        auxiliary_ ? auxiliary_->finalize(tail_hidden) : ModelOutput(tail_hidden);
    torch::Tensor full_hidden =
        torch::zeros({g_toks, tail_out.hidden_states.size(1)},
                     tail_out.hidden_states.options());
    torch::Tensor out_aux;
    if (tail_out.aux_hidden_states.defined()) {
      if (compact_aux) {
        // Tail rows are already packed in [tail(r0), ..., tail(r1-1)] order
        // (length sum(min(q_len, replay_window))). Avoid zero-padding to g_toks.
        out_aux = std::move(tail_out.aux_hidden_states);
      } else {
        out_aux = torch::zeros({g_toks, tail_out.aux_hidden_states.size(1)},
                               tail_out.aux_hidden_states.options());
      }
    }
    for (int64_t i = 0; i < g_reqs; ++i) {
      const size_t ui = static_cast<size_t>(i);
      full_hidden.narrow(0, t_src_starts[ui], t_lens[ui])
          .copy_(tail_out.hidden_states.narrow(0, t_dst_starts[ui], t_lens[ui]));
      if (out_aux.defined() && !compact_aux) {
        out_aux.narrow(0, t_src_starts[ui], t_lens[ui])
            .copy_(tail_out.aux_hidden_states.narrow(
                0, t_dst_starts[ui], t_lens[ui]));
      }
    }
    ModelOutput out(std::move(full_hidden));
    if (out_aux.defined()) {
      out.aux_hidden_states = std::move(out_aux);
    }
    (void)is_last;
    return out;
  }

  ModelOutput forward_heterogeneous_batch(const torch::Tensor& tokens,
                                          const torch::Tensor& positions,
                                          std::vector<KVCache>& kv_caches,
                                          const ModelInputParams& params) {
    const int64_t requests = params.execution_batch.num_reqs;
    const auto& q_cu = params.attention.host.q_seq_lens;
    const auto& kv_cu = params.attention.host.kv_seq_lens;
    CHECK_GT(requests, 1);
    CHECK_EQ(q_cu.size(), static_cast<size_t>(requests + 1));
    CHECK_EQ(kv_cu.size(), static_cast<size_t>(requests + 1));
    CHECK_EQ(q_cu.front(), 0);
    CHECK_EQ(kv_cu.front(), 0);
    CHECK_EQ(q_cu.back(), tokens.numel());
    const auto& all_lookback = params.embedding.engram_lookback_token_ids;
    CHECK(all_lookback.empty() ||
          all_lookback.size() % static_cast<size_t>(requests) == 0);
    const size_t lookback_depth =
        all_lookback.empty()
            ? 0
            : all_lookback.size() / static_cast<size_t>(requests);
    const bool has_req_ids =
        params.embedding.request_ids.size() == static_cast<size_t>(requests);
    const bool has_is_prefilling =
        params.execution_batch.is_prefilling.size() ==
        static_cast<size_t>(requests);

    std::vector<int64_t> q_starts(static_cast<size_t>(requests));
    std::vector<int64_t> q_lens(static_cast<size_t>(requests));
    std::vector<int64_t> kv_lens(static_cast<size_t>(requests));
    std::vector<int64_t> decode_rows;
    std::vector<int64_t> other_rows;
    for (int64_t row = 0; row < requests; ++row) {
      const size_t idx = static_cast<size_t>(row);
      q_starts[idx] = q_cu[idx];
      q_lens[idx] = static_cast<int64_t>(q_cu[idx + 1]) - q_cu[idx];
      kv_lens[idx] = static_cast<int64_t>(kv_cu[idx + 1]) - kv_cu[idx];
      CHECK_GT(q_lens[idx], 0);
      CHECK_GE(kv_lens[idx], q_lens[idx]);
      const bool can_group_decode =
          batched_decode_ && !params.is_spec_verify && has_is_prefilling &&
          params.execution_batch.is_prefilling[idx] == 0 && q_lens[idx] == 1;
      if (can_group_decode) {
        decode_rows.push_back(row);
      } else {
        other_rows.push_back(row);
      }
    }

    auto slice_single_params = [&](int64_t row,
                                   bool is_first,
                                   bool is_last) -> ModelInputParams {
      const size_t idx = static_cast<size_t>(row);
      ModelInputParams sub = params;
      sub.execution_batch.num_reqs = 1;
      sub.meta.num_sequences = 1;
      sub.attention.host.q_seq_lens = {0, static_cast<int32_t>(q_lens[idx])};
      sub.attention.host.kv_seq_lens = {0, static_cast<int32_t>(kv_lens[idx])};
      if (has_is_prefilling) {
        sub.execution_batch.is_prefilling = {
            params.execution_batch.is_prefilling[idx]};
      }
      for (torch::Tensor& table : sub.multi_block_tables) {
        if (table.defined() && table.dim() == 2 && table.size(0) == requests) {
          table = table.narrow(0, row, 1);
        }
      }
      if (params.embedding.input_embedding.defined()) {
        if (has_is_prefilling &&
            params.execution_batch.is_prefilling[idx] == 0 &&
            q_lens[idx] == 1) {
          sub.embedding.input_embedding = torch::Tensor();
        } else {
          sub.embedding.input_embedding =
              params.embedding.input_embedding.narrow(
                  0, q_starts[idx], q_lens[idx]);
        }
      }
      if (has_req_ids) {
        sub.embedding.request_ids = {params.embedding.request_ids[idx]};
      }
      if (params.num_accepted_tokens_host.size() ==
          static_cast<size_t>(requests)) {
        sub.num_accepted_tokens_host = {params.num_accepted_tokens_host[idx]};
      }
      if (lookback_depth > 0) {
        sub.embedding.engram_lookback_token_ids.assign(
            all_lookback.begin() + idx * lookback_depth,
            all_lookback.begin() + (idx + 1) * lookback_depth);
      }
      if (!is_first) {
        sub.embedding.engram_history.clear();
        sub.parallel.layer_wise_load_synchronizer = nullptr;
      }
      if (!is_last) {
        sub.parallel.layer_synchronizer = nullptr;
      }
      return sub;
    };

    // W7B_P2_HETEROGENEOUS_HOOK: True packed multi-request prefill!
    static const bool w7b_packed_pf =
        util::get_bool_env("XLLM_DSV41_W7B_PACKED_PREFILL", false);
    if (w7b_packed_pf && dp_size() == 1 && !params.is_spec_verify &&
        decode_rows.empty() && requests >= 2 && model_->can_packed_prefill()) {
      // W7I_1_PACKED_TAIL4096_NOCAT: Allow up to 8 packed reqs (4096 tail rows) in 1 pass,
      // and stream multi-group outputs directly into a single preallocated buffer (zero torch::cat OOM!).
      static const int64_t max_packed_toks =
          util::get_int_env("XLLM_DSV41_W7B_PACKED_MAX_TOKENS", 16384);
      static const int64_t max_packed_tail =
          util::get_int_env("XLLM_DSV41_W7B_PACKED_MAX_TAIL", 4096);
      const int64_t rw = model_->replay_window();
      std::vector<std::pair<int64_t, int64_t>> groups;  // [r_begin, r_end)
      int64_t g_start = 0;
      while (g_start < requests) {
        int64_t g_toks = 0;
        int64_t g_tail = 0;
        int64_t g_end = g_start;
        while (g_end < requests) {
          const int64_t ql = q_lens[static_cast<size_t>(g_end)];
          const int64_t tl = std::min(ql, rw);
          if (g_end > g_start &&
              (g_toks + ql > max_packed_toks || g_tail + tl > max_packed_tail)) {
            break;
          }
          g_toks += ql;
          g_tail += tl;
          ++g_end;
        }
        groups.emplace_back(g_start, g_end);
        g_start = g_end;
      }
      const int64_t total_toks = tokens.numel();
      std::vector<int64_t> tail_starts(static_cast<size_t>(requests), 0);
      int64_t total_tail_rows = 0;
      for (int64_t r = 0; r < requests; ++r) {
        tail_starts[static_cast<size_t>(r)] = total_tail_rows;
        total_tail_rows += (rw > 0) ? std::min(q_lens[static_cast<size_t>(r)], rw)
                                    : q_lens[static_cast<size_t>(r)];
      }
      static const bool compact_prefill_aux =
          util::get_bool_env("XLLM_DSV41_COMPACT_PREFILL_AUX", true);
      const bool use_compact_aux =
          compact_prefill_aux && rw > 0 && total_tail_rows < total_toks;
      torch::Tensor combined_h;
      torch::Tensor combined_a;
      const bool single_packed =
          (groups.size() == 1 && (groups[0].second - groups[0].first) >= 2 &&
           total_toks > rw && total_toks <= max_packed_toks);
      auto store_slice = [&](torch::Tensor& dst, const torch::Tensor& src,
                             int64_t dst_off, int64_t expected_rows) {
        if (!dst.defined()) {
          dst = torch::zeros({total_toks, src.size(1)}, src.options());
        }
        const int64_t n = src.size(0);
        if (n < expected_rows) {
          dst.narrow(0, dst_off + (expected_rows - n), n).copy_(src);
        } else {
          dst.narrow(0, dst_off, expected_rows).copy_(src);
        }
      };
      auto store_compact_aux = [&](torch::Tensor& dst, const torch::Tensor& src,
                                   int64_t tail_off, int64_t tail_rows) {
        if (!dst.defined()) {
          dst = torch::empty({total_tail_rows, src.size(1)}, src.options());
        }
        const int64_t n = src.size(0);
        CHECK_GE(n, tail_rows);
        dst.narrow(0, tail_off, tail_rows)
            .copy_(n == tail_rows ? src : src.narrow(0, n - tail_rows, tail_rows));
      };
      for (size_t gi = 0; gi < groups.size(); ++gi) {
        const int64_t r0 = groups[gi].first;
        const int64_t r1 = groups[gi].second;
        const int64_t g_reqs = r1 - r0;
        const int64_t tok_off = q_starts[static_cast<size_t>(r0)];
        int64_t g_toks = 0;
        for (int64_t r = r0; r < r1; ++r) {
          g_toks += q_lens[static_cast<size_t>(r)];
        }
        const bool is_first = (gi == 0);
        const bool is_last = (gi + 1 == groups.size());
        if (g_reqs >= 2 && g_toks > rw && g_toks <= max_packed_toks) {
          ModelOutput out = forward_packed_prefill_group(
              tokens.narrow(0, tok_off, g_toks),
              positions.narrow(0, tok_off, g_toks),
              kv_caches,
              params,
              q_starts,
              q_lens,
              kv_lens,
              r0,
              r1,
              is_first,
              is_last,
              use_compact_aux);
          if (!out.hidden_states.defined()) {
            return ModelOutput();
          }
          if (single_packed) {
            combined_h = std::move(out.hidden_states);
            if (out.aux_hidden_states.defined()) {
              combined_a = std::move(out.aux_hidden_states);
            }
          } else {
            store_slice(combined_h, out.hidden_states, tok_off, g_toks);
            out.hidden_states = torch::Tensor{};
            if (out.aux_hidden_states.defined()) {
              if (use_compact_aux) {
                const int64_t g_tail_off = tail_starts[static_cast<size_t>(r0)];
                const int64_t g_tail_end =
                    (r1 < requests) ? tail_starts[static_cast<size_t>(r1)]
                                    : total_tail_rows;
                store_compact_aux(combined_a,
                                  out.aux_hidden_states,
                                  g_tail_off,
                                  g_tail_end - g_tail_off);
              } else {
                store_slice(combined_a, out.aux_hidden_states, tok_off, g_toks);
              }
              out.aux_hidden_states = torch::Tensor{};
            }
          }
        } else {
          for (int64_t row = r0; row < r1; ++row) {
            const size_t idx = static_cast<size_t>(row);
            ModelInputParams sub = slice_single_params(
                row, is_first && row == r0, is_last && row + 1 == r1);
            ModelOutput out =
                forward(tokens.narrow(0, q_starts[idx], q_lens[idx]),
                        positions.narrow(0, q_starts[idx], q_lens[idx]),
                        kv_caches,
                        sub);
            if (!out.hidden_states.defined()) {
              return ModelOutput();
            }
            store_slice(combined_h, out.hidden_states, q_starts[idx], q_lens[idx]);
            out.hidden_states = torch::Tensor{};
            if (out.aux_hidden_states.defined()) {
              if (use_compact_aux) {
                const int64_t tl = std::min(q_lens[idx], rw);
                store_compact_aux(
                    combined_a, out.aux_hidden_states, tail_starts[idx], tl);
              } else {
                store_slice(combined_a, out.aux_hidden_states, q_starts[idx], q_lens[idx]);
              }
              out.aux_hidden_states = torch::Tensor{};
            }
          }
        }
      }
      model_->reset_output_row_offset();
      ModelOutput combined(std::move(combined_h));
      if (combined_a.defined()) {
        if (use_compact_aux) {
          LOG_FIRST_N(INFO, 4) << "V41_COMPACT_PREFILL_AUX_ACTIVE reqs="
                               << requests << " total_toks=" << total_toks
                               << " tail_rows=" << combined_a.size(0)
                               << " cols=" << combined_a.size(1);
        }
        combined.aux_hidden_states = std::move(combined_a);
      }
      return combined;
    }

    // Simple per-sequence path when fewer than 2 pure decode rows can be
    // grouped into a batched decode call.
    if (decode_rows.size() < 2) {
      std::vector<torch::Tensor> hidden_parts;
      std::vector<torch::Tensor> aux_parts;
      hidden_parts.reserve(static_cast<size_t>(requests));
      aux_parts.reserve(static_cast<size_t>(requests));
      for (int64_t row = 0; row < requests; ++row) {
        const size_t idx = static_cast<size_t>(row);
        ModelInputParams sub =
            slice_single_params(row, row == 0, row + 1 == requests);
        ModelOutput out =
            forward(tokens.narrow(0, q_starts[idx], q_lens[idx]),
                    positions.narrow(0, q_starts[idx], q_lens[idx]),
                    kv_caches,
                    sub);
        if (!out.hidden_states.defined()) {
          return ModelOutput();
        }
        // Wave 5E-1: If ZEROCOPY_PREFILL_TAIL returned only the last replay_window_
        // rows for this sub-request, pad back to q_lens[idx] before concatenating so
        // downstream selected_token_idxes and write_context_kv never index OOB!
        torch::Tensor h_part =
            out.hidden_states.size(0) < q_lens[idx]
                ? layer::deepseek_v41_pad_prefill_tail(out.hidden_states, q_lens[idx])
                : out.hidden_states.clone();
        hidden_parts.emplace_back(std::move(h_part));
        if (out.aux_hidden_states.defined()) {
          torch::Tensor a_part =
              out.aux_hidden_states.size(0) < q_lens[idx]
                  ? layer::deepseek_v41_pad_prefill_tail(out.aux_hidden_states, q_lens[idx])
                  : out.aux_hidden_states.clone();
          aux_parts.emplace_back(std::move(a_part));
        }
      }
      model_->reset_output_row_offset();
      ModelOutput combined(torch::cat(hidden_parts, /*dim=*/0));
      if (!aux_parts.empty()) {
        CHECK_EQ(aux_parts.size(), hidden_parts.size());
        combined.aux_hidden_states = torch::cat(aux_parts, /*dim=*/0);
      }
      return combined;
    }

    // Mixed prefill + decode path: group pure decode rows into <=64-row
    // uniform batched decode calls (preserving DecodeGraph speed), run prefill
    // rows individually, and scatter into original batch token order.
    const int64_t total_tokens = tokens.numel();
    torch::Tensor full_hidden;
    torch::Tensor full_aux;
    auto scatter_slice = [&](int64_t q_start,
                             int64_t q_len,
                             const torch::Tensor& h,
                             const torch::Tensor& a) {
      if (!full_hidden.defined()) {
        full_hidden = torch::empty({total_tokens, h.size(1)}, h.options());
      }
      full_hidden.narrow(0, q_start, q_len).copy_(h);
      if (a.defined()) {
        if (!full_aux.defined()) {
          full_aux = torch::empty({total_tokens, a.size(1)}, a.options());
        }
        full_aux.narrow(0, q_start, q_len).copy_(a);
      }
    };

    const size_t num_decode_chunks = (decode_rows.size() + 63) / 64;
    const size_t total_calls = num_decode_chunks + other_rows.size();
    size_t call_idx = 0;

    for (size_t offset = 0; offset < decode_rows.size(); offset += 64) {
      const size_t count = std::min<size_t>(64, decode_rows.size() - offset);
      const bool is_first = (call_idx == 0);
      const bool is_last = (call_idx + 1 == total_calls);
      ++call_idx;

      if (count == 1) {
        const int64_t row = decode_rows[offset];
        const size_t idx = static_cast<size_t>(row);
        ModelInputParams sub = slice_single_params(row, is_first, is_last);
        sub.embedding.input_embedding = torch::Tensor();
        ModelOutput out = forward(tokens.narrow(0, q_starts[idx], 1),
                                  positions.narrow(0, q_starts[idx], 1),
                                  kv_caches,
                                  sub);
        if (!out.hidden_states.defined()) {
          return ModelOutput();
        }
        scatter_slice(q_starts[idx], 1, out.hidden_states,
                      out.aux_hidden_states);
        continue;
      }

      std::vector<int64_t> group(decode_rows.begin() + offset,
                                 decode_rows.begin() + offset + count);
      std::vector<torch::Tensor> tok_parts;
      std::vector<torch::Tensor> pos_parts;
      tok_parts.reserve(count);
      pos_parts.reserve(count);
      ModelInputParams sub = params;
      sub.execution_batch.num_reqs = static_cast<int32_t>(count);
      sub.meta.num_sequences = static_cast<int32_t>(count);
      sub.execution_batch.is_prefilling.assign(count, 0);
      sub.attention.host.q_seq_lens.clear();
      sub.attention.host.kv_seq_lens.clear();
      sub.attention.host.q_seq_lens.reserve(count + 1);
      sub.attention.host.kv_seq_lens.reserve(count + 1);
      sub.attention.host.q_seq_lens.push_back(0);
      sub.attention.host.kv_seq_lens.push_back(0);
      sub.embedding.input_embedding = torch::Tensor();
      sub.embedding.request_ids.clear();
      sub.embedding.engram_lookback_token_ids.clear();
      int32_t q_acc = 0;
      int32_t kv_acc = 0;
      for (int64_t row : group) {
        const size_t idx = static_cast<size_t>(row);
        tok_parts.emplace_back(tokens.narrow(0, q_starts[idx], 1));
        pos_parts.emplace_back(positions.narrow(0, q_starts[idx], 1));
        q_acc += 1;
        kv_acc += static_cast<int32_t>(kv_lens[idx]);
        sub.attention.host.q_seq_lens.push_back(q_acc);
        sub.attention.host.kv_seq_lens.push_back(kv_acc);
        if (has_req_ids) {
          sub.embedding.request_ids.push_back(
              params.embedding.request_ids[idx]);
        }
        if (lookback_depth > 0) {
          sub.embedding.engram_lookback_token_ids.insert(
              sub.embedding.engram_lookback_token_ids.end(),
              all_lookback.begin() + idx * lookback_depth,
              all_lookback.begin() + (idx + 1) * lookback_depth);
        }
      }
      const torch::Tensor row_idx_cpu =
          torch::tensor(group, torch::TensorOptions().dtype(torch::kInt64));
      for (torch::Tensor& table : sub.multi_block_tables) {
        if (table.defined() && table.dim() == 2 && table.size(0) == requests) {
          table = table.index_select(0, row_idx_cpu.to(table.device()));
        }
      }
      if (!is_first) {
        sub.embedding.engram_history.clear();
        sub.parallel.layer_wise_load_synchronizer = nullptr;
      }
      if (!is_last) {
        sub.parallel.layer_synchronizer = nullptr;
      }
      ModelOutput out = forward(torch::cat(tok_parts, /*dim=*/0),
                                torch::cat(pos_parts, /*dim=*/0),
                                kv_caches,
                                sub);
      if (!out.hidden_states.defined()) {
        return ModelOutput();
      }
      for (size_t i = 0; i < count; ++i) {
        const size_t idx = static_cast<size_t>(group[i]);
        scatter_slice(
            q_starts[idx],
            1,
            out.hidden_states.narrow(0, static_cast<int64_t>(i), 1),
            out.aux_hidden_states.defined()
                ? out.aux_hidden_states.narrow(0, static_cast<int64_t>(i), 1)
                : torch::Tensor());
      }
    }

    for (int64_t row : other_rows) {
      const size_t idx = static_cast<size_t>(row);
      const bool is_first = (call_idx == 0);
      const bool is_last = (call_idx + 1 == total_calls);
      ++call_idx;
      ModelInputParams sub = slice_single_params(row, is_first, is_last);
      ModelOutput out =
          forward(tokens.narrow(0, q_starts[idx], q_lens[idx]),
                  positions.narrow(0, q_starts[idx], q_lens[idx]),
                  kv_caches,
                  sub);
      if (!out.hidden_states.defined()) {
        return ModelOutput();
      }
      // Wave 5E-1: Pad ZEROCOPY_PREFILL_TAIL sub-requests before scattering into full batch.
      torch::Tensor h_part =
          out.hidden_states.size(0) < q_lens[idx]
              ? layer::deepseek_v41_pad_prefill_tail(out.hidden_states, q_lens[idx])
              : out.hidden_states;
      torch::Tensor a_part =
          (out.aux_hidden_states.defined() && out.aux_hidden_states.size(0) < q_lens[idx])
              ? layer::deepseek_v41_pad_prefill_tail(out.aux_hidden_states, q_lens[idx])
              : out.aux_hidden_states;
      scatter_slice(q_starts[idx], q_lens[idx], h_part, a_part);
    }

    model_->reset_output_row_offset();
    ModelOutput combined(std::move(full_hidden));
    if (full_aux.defined()) {
      combined.aux_hidden_states = std::move(full_aux);
    }
    return combined;
  }

  struct PendingVerification {
    std::unique_ptr<layer::DeepseekV41StateCheckpoint> checkpoint;
    std::unique_ptr<layer::DeepseekV41PrefixCheckpoint> prefix_checkpoint;
    std::shared_ptr<kernel::musa::DeepseekV41BatchSnapshotResult> batch_snap;
    int64_t batch_req_idx = -1;
    torch::Tensor tokens;
    torch::Tensor positions;
    ModelInputParams parameters;
    std::string request_id;
    int64_t begin = 0;
    int64_t per_req_q = 0;
    uint64_t step_id = 0;
  };

  void prepare_speculative_state(
      const torch::Tensor& tokens,
      const torch::Tensor& positions,
      std::vector<KVCache>& kv_caches,
      const ModelInputParams& params,
      const std::vector<layer::DeepseekV41AttentionCache>& caches,
      const torch::Tensor& swa_table,
      const torch::Tensor& c1_table,
      const torch::Tensor& c2_table,
      int64_t requests,
      int64_t per_req_q,
      const std::vector<int64_t>& context_lengths) {
    CHECK_GE(requests, 1);
    ++verify_step_counter_;
    for (auto it = pending_verifications_.begin();
         it != pending_verifications_.end();) {
      if (verify_step_counter_ - it->second->step_id > 32) {
        it = pending_verifications_.erase(it);
      } else {
        ++it;
      }
    }
    if (!params.is_spec_verify && pending_verifications_.empty()) {
      return;
    }
    if (params.meta.is_graph_warmup) {
      CHECK(pending_verifications_.empty());
      return;
    }
    if (!params.is_spec_verify && params.embedding.request_ids.empty()) {
      pending_verifications_.clear();
      return;
    }
    if (!params.is_spec_verify) {
      for (const std::string& req_id : params.embedding.request_ids) {
        pending_verifications_.erase(req_id);
      }
      return;
    }
    CHECK_EQ(params.embedding.request_ids.size(), static_cast<size_t>(requests))
        << "Native DSpark requires explicit request identity for cache "
           "rollback";
    CHECK_EQ(context_lengths.size(), static_cast<size_t>(requests));
    CHECK_GT(per_req_q, 0);
    CHECK_LE(per_req_q, 16);  // W8N_NATIVE_Q16_2
    CHECK(requests == 1 || selective_spec_commit_)
        << "Batched Native DSpark requires selective_spec_commit";
    CHECK_EQ(caches.size(), static_cast<size_t>(args_.n_layers()));

    // 1. Restore rejected suffix for every request (Wave 5B-5: 1-launch batched restore!).
    std::unordered_map<const kernel::musa::DeepseekV41BatchSnapshotResult*,
                       std::tuple<std::shared_ptr<kernel::musa::DeepseekV41BatchSnapshotResult>,
                                  std::vector<int64_t>, std::vector<int64_t>>> batch_restores;
    for (int64_t r = 0; r < requests; ++r) {
      const std::string& request = params.embedding.request_ids[r];
      auto it = pending_verifications_.find(request);
      if (it == pending_verifications_.end()) {
        continue;
      }
      auto previous = std::move(it->second);
      pending_verifications_.erase(it);
      const int64_t begin = context_lengths[r] - per_req_q;
      const int64_t accepted = begin - previous->begin;
      CHECK_GT(accepted, 0);
      CHECK_LE(accepted, previous->per_req_q);
      CHECK_EQ(params.num_accepted_tokens_host.size(),
               static_cast<size_t>(requests));
      CHECK_EQ(accepted, params.num_accepted_tokens_host[r])
          << "Accepted scheduler length disagrees with next verification "
             "position for request=" << request;
      if (previous->batch_snap) {
        if (accepted < previous->per_req_q) {
          auto& entry = batch_restores[previous->batch_snap.get()];
          if (!std::get<0>(entry)) std::get<0>(entry) = previous->batch_snap;
          std::get<1>(entry).push_back(previous->batch_req_idx);
          std::get<2>(entry).push_back(accepted);
        }
      } else if (previous->prefix_checkpoint) {
        const layer::DeepseekV41ProfileRange range(
            "V41/DSpark/restore_rejected_suffix");
        previous->prefix_checkpoint->restore_suffix(accepted);
      } else {
        CHECK_EQ(requests, 1);
        previous->checkpoint->restore();
        ModelInputParams replay = previous->parameters;
        replay.is_spec_verify = false;
        replay.attention.host.q_seq_lens = {0, static_cast<int32_t>(accepted)};
        replay.attention.host.kv_seq_lens = {0, static_cast<int32_t>(begin)};
        replay.attention.host.q_cu_seq_lens = replay.attention.host.q_seq_lens;
        replay.num_accepted_tokens_host.clear();
        replay.num_accepted_tokens = torch::Tensor{};
        replaying_ = true;
        forward(previous->tokens.narrow(0, 0, accepted),
                previous->positions.narrow(0, 0, accepted),
                kv_caches,
                replay);
        replaying_ = false;
      }
    }
    if (!batch_restores.empty()) {
      const layer::DeepseekV41ProfileRange range(
          "V41/DSpark/restore_rejected_suffix");
      for (auto& kv : batch_restores) {
        kernel::musa::deepseek_v41_restore_batch_fused(
            *std::get<0>(kv.second), std::get<1>(kv.second), std::get<2>(kv.second));
      }
    }

    // 2. Bind Engram history once before snapshotting any request.
    if (engram_hash_ && (!history_swa_.defined() ||
                         history_swa_.data_ptr() != caches[0].swa.data_ptr() ||
                         history_swa_.sizes() != caches[0].swa.sizes())) {
      const torch::Tensor& swa = caches[0].swa;
      engram_hash_->bind_history(torch::zeros({swa.size(0) * swa.size(1)},
                                              options_.dtype(torch::kInt32)));
      history_swa_ = swa;
    }

    // 3. Snapshot each request's speculative write region (Wave 5B-5: 1-launch batched!).
    const layer::DeepseekV41ProfileRange snapshot_range(
        "V41/DSpark/snapshot_target_state");
    static const bool use_batch_snap =
        util::get_bool_env("XLLM_DSV41_BATCH_PREFIX_CHECKPOINT", true);
    if (use_batch_snap && selective_spec_commit_ && fused_spec_snapshot_) {
      std::vector<kernel::musa::DeepseekV41BatchCacheDesc> descs;
      descs.reserve(64);
      std::unordered_set<uintptr_t> saved_ptrs;
      int64_t cur_off = 0;
      auto add_desc = [&](const torch::Tensor& t, int32_t ratio, int32_t tkind,
                          uint8_t ring, uint8_t recurrent) {
        if (!t.defined() || t.numel() == 0) return;
        const uintptr_t ptr = reinterpret_cast<uintptr_t>(t.data_ptr());
        if (!saved_ptrs.insert(ptr).second) return;
        const int64_t rb = t.size(2) * t.element_size();
        const int64_t padded_chunk = ((per_req_q * rb) + 15) & ~int64_t{15};
        descs.push_back(kernel::musa::DeepseekV41BatchCacheDesc{
            static_cast<uint8_t*>(t.data_ptr()),
            t.size(0) * t.size(1),
            t.size(1),
            rb,
            cur_off,
            ratio,
            tkind,
            ring,
            recurrent,
            {0, 0, 0, 0, 0, 0}});
        cur_off += padded_chunk;
      };
      for (size_t index = 0; index < caches.size(); ++index) {
        const auto& cache = caches[index];
        add_desc(cache.swa, 1, 0, 1, 0);
        const int64_t ratio = args_.compress_ratios()[index];
        if (ratio > 0) {
          const int32_t tk = (ratio == 1) ? 1 : 2;
          add_desc(cache.key, static_cast<int32_t>(ratio), tk, 0, 0);
          add_desc(cache.index, static_cast<int32_t>(ratio), tk, 0, 0);
        }
        if (cache.compressor_kv_state.has_value()) {
          add_desc(cache.compressor_kv_state.value(), 1, 0, 1, 1);
        }
        if (cache.compressor_score_state.has_value()) {
          add_desc(cache.compressor_score_state.value(), 1, 0, 1, 1);
        }
      }
      if (engram_hash_) {
        const torch::Tensor& swa = caches[0].swa;
        add_desc(engram_hash_->history().view({swa.size(0), swa.size(1), 1}), 1, 0, 1, 0);
      }
      std::vector<int64_t> begins(static_cast<size_t>(requests));
      for (int64_t r = 0; r < requests; ++r) {
        begins[static_cast<size_t>(r)] = context_lengths[static_cast<size_t>(r)] - per_req_q;
      }
      auto snap = std::make_shared<kernel::musa::DeepseekV41BatchSnapshotResult>(
          kernel::musa::deepseek_v41_snapshot_batch_fused(
              descs, cur_off, swa_table, c1_table, c2_table, begins, per_req_q,
              caches[0].swa.size(1)));
      for (int64_t r = 0; r < requests; ++r) {
        auto pending = std::make_unique<PendingVerification>();
        pending->batch_snap = snap;
        pending->batch_req_idx = r;
        pending->request_id = params.embedding.request_ids[r];
        pending->begin = begins[static_cast<size_t>(r)];
        pending->per_req_q = per_req_q;
        pending->step_id = verify_step_counter_;
        pending_verifications_[pending->request_id] = std::move(pending);
      }
      LOG_FIRST_N(INFO, 2) << "V41_W5B_BATCH_PREFIX_CHECKPOINT_ACTIVE reqs=" << requests
                           << " tensors=" << descs.size() << " bytes_per_req=" << cur_off;
      return;
    }
    for (int64_t r = 0; r < requests; ++r) {
      const std::string& request = params.embedding.request_ids[r];
      const int64_t context = context_lengths[r];
      const int64_t begin = context - per_req_q;
      const torch::Tensor swa_r = swa_table.narrow(0, r, 1);
      const torch::Tensor c1_r =
          c1_table.defined() ? c1_table.narrow(0, r, 1) : torch::Tensor{};
      const torch::Tensor c2_r =
          c2_table.defined() ? c2_table.narrow(0, r, 1) : torch::Tensor{};
      auto pending = std::make_unique<PendingVerification>();
      if (selective_spec_commit_) {
        pending->prefix_checkpoint =
            std::make_unique<layer::DeepseekV41PrefixCheckpoint>(
                begin,
                per_req_q,
                /*max_bytes=*/64 * 1024 * 1024,
                fused_spec_snapshot_);
      } else {
        pending->checkpoint =
            std::make_unique<layer::DeepseekV41StateCheckpoint>(
                /*max_bytes=*/64 * 1024 * 1024);
      }
      std::unordered_set<uintptr_t> saved;
      const auto unique_tensor = [&](const torch::Tensor& value) {
        return value.defined() && value.numel() > 0 &&
               saved.insert(reinterpret_cast<uintptr_t>(value.data_ptr()))
                   .second;
      };
      const auto save_paged = [&](const torch::Tensor& cache,
                                  const torch::Tensor& table,
                                  int64_t ratio,
                                  bool ring) {
        if (pending->prefix_checkpoint) {
          pending->prefix_checkpoint->add_paged(cache, table, ratio, ring);
        } else {
          const int64_t first = begin / ratio;
          const int64_t count = context / ratio - first;
          pending->checkpoint->add_paged(cache, table, first, count, ring);
        }
      };
      torch::Tensor state_pages;
      if (!selective_spec_commit_) {
        const torch::Tensor rows =
            torch::arange(per_req_q, swa_r.options().dtype(torch::kInt64)) +
            begin;
        const torch::Tensor columns =
            torch::floor_divide(rows, caches[0].swa.size(1))
                .remainder(swa_r.size(1));
        state_pages = swa_r.select(0, 0).index_select(0, columns).contiguous();
      }
      const auto save_recurrent = [&](const torch::Tensor& state) {
        if (pending->prefix_checkpoint) {
          pending->prefix_checkpoint->add_recurrent(
              state, swa_r, caches[0].swa.size(1));
        } else {
          pending->checkpoint->add_blocks(state, state_pages);
        }
      };
      for (size_t index = 0; index < caches.size(); ++index) {
        const auto& cache = caches[index];
        if (unique_tensor(cache.swa)) {
          save_paged(cache.swa, swa_r, /*ratio=*/1, /*ring=*/true);
        }
        const int64_t ratio = args_.compress_ratios()[index];
        if (ratio > 0) {
          CHECK(ratio == 1 || ratio == 2);
          const torch::Tensor& table = ratio == 1 ? c1_r : c2_r;
          if (unique_tensor(cache.key)) {
            save_paged(cache.key, table, ratio, /*ring=*/false);
          }
          if (unique_tensor(cache.index)) {
            save_paged(cache.index, table, ratio, /*ring=*/false);
          }
        }
        if (cache.compressor_kv_state.has_value() &&
            unique_tensor(cache.compressor_kv_state.value())) {
          save_recurrent(cache.compressor_kv_state.value());
        }
        if (cache.compressor_score_state.has_value() &&
            unique_tensor(cache.compressor_score_state.value())) {
          save_recurrent(cache.compressor_score_state.value());
        }
      }
      if (engram_hash_) {
        const torch::Tensor& swa = caches[0].swa;
        save_paged(engram_hash_->history().view({swa.size(0), swa.size(1), 1}),
                   swa_r,
                   /*ratio=*/1,
                   /*ring=*/true);
      }
      if (!selective_spec_commit_) {
        pending->tokens = tokens.clone();
        pending->positions = positions.clone();
        pending->parameters = params;
        for (auto& table : pending->parameters.multi_block_tables) {
          table = table.clone();
        }
      }
      pending->request_id = request;
      pending->begin = begin;
      pending->per_req_q = per_req_q;
      pending->step_id = verify_step_counter_;
      LOG_FIRST_N(INFO, 1) << "Native DSpark target checkpoint bytes="
                           << (pending->prefix_checkpoint
                                   ? pending->prefix_checkpoint->saved_bytes()
                                   : pending->checkpoint->saved_bytes())
                           << "; selective_commit=" << selective_spec_commit_
                           << "; rejected writes restored, accepted prefix "
                           << (selective_spec_commit_ ? "retained"
                                                      : "replayed eagerly");
      pending_verifications_[request] = std::move(pending);
    }
  }
  void initialize_speculative_commit_policy() {
    const int32_t policy =
        static_cast<int32_t>(native_dspark_) |
        (static_cast<int32_t>(selective_spec_commit_) << 1) |
        (static_cast<int32_t>(verify_custom_allreduce_) << 2) |
        (static_cast<int32_t>(fused_spec_snapshot_) << 3) |
        (static_cast<int32_t>(gather_bf16_bits_) << 4) |
        (static_cast<int32_t>(direct_rope_table_) << 5) |
        (static_cast<int32_t>(decode_3072_bucket_) << 6) |
        (static_cast<int32_t>(decode_21504_bucket_) << 7) |
        (static_cast<int32_t>(
             util::get_bool_env("XLLM_DSV41_PREFILL_CUSTOM_ALLREDUCE", false))
         << 8) |
        (static_cast<int32_t>(
             util::get_bool_env("XLLM_DSV41_PREFILL_CACHE_READ_REUSE", false))
         << 9) |
        (static_cast<int32_t>(
             util::get_bool_env("XLLM_DSV41_INDEXER_LONG_RADIX", false))
         << 10) |
        (static_cast<int32_t>(
             util::get_bool_env("XLLM_DSV41_PREFILL_FUSED_SWA_COMMIT", false))
         << 11) |
        (static_cast<int32_t>(
             util::get_bool_env("XLLM_DSV41_PREFILL_MHC_FUSED_REDUCE", false))
         << 12) |
        (static_cast<int32_t>(
             util::get_bool_env("XLLM_DSV41_PREFILL_QUERY_PARTITION", false))
         << 13) |
        (static_cast<int32_t>(
             util::get_bool_env("XLLM_DSV41_PREFILL_DIRECT_ROPE_TABLE", false))
         << 14) |
        (static_cast<int32_t>(
             util::get_bool_env("XLLM_MUSA_NATIVE_COLLECTIVES_TP_ONLY", false))
         << 15) |
        (static_cast<int32_t>(util::get_bool_env(
             "XLLM_DSV41_PREFILL_VALID_PREFIX_SWIGLU", false))
         << 16) |
        (static_cast<int32_t>(util::get_bool_env(
             "XLLM_DSV41_PREFILL_SHARED_ROW_PARTITION", false))
         << 17) |
        (static_cast<int32_t>(
             util::get_bool_env("XLLM_DSV41_PREFILL_GATE_BF16_FP32", false))
         << 18) |
        (static_cast<int32_t>(
             util::get_bool_env("XLLM_DSV41_PREFILL_RESIDUAL_PARTITION", false))
         << 19) |
        (static_cast<int32_t>(
             util::get_bool_env("XLLM_DSV41_PREFILL_GATE_ROW_PARTITION", false))
         << 20) |
        (static_cast<int32_t>(util::get_bool_env(
             "XLLM_DSV41_PREFILL_CONTEXT_KV_PARTITION", false))
         << 21) |
        (static_cast<int32_t>(
             util::get_bool_env("XLLM_DSV41_PREFILL_COMPACT_EXPERTS", false))
         << 24) |
        (static_cast<int32_t>(util::get_bool_env(
             "XLLM_DSV41_PREFILL_COMPRESSOR_PROJECTION_PARTITION", false))
         << 25) |
        (static_cast<int32_t>(
             util::get_bool_env("XLLM_DSV41_SKIP_INTERMEDIATE_CED", false))
         << 27) |
        (static_cast<int32_t>(
             util::get_bool_env("XLLM_DSV41_PREFILL_SLICED_ROPE", false))
         << 28) |
        (static_cast<int32_t>(
             util::get_bool_env("XLLM_DSV41_PREFILL_PARALLEL_SWIGLU", false))
         << 29) |
        (static_cast<int32_t>(
             util::get_bool_env("XLLM_DSV41_PREFILL_WIDE_SWA_COMMIT", false))
         << 26);
    CHECK(!util::get_bool_env("XLLM_DSV41_PREFILL_SLICED_ROPE", false) ||
          (is_prefill_role_mode() &&
           !util::get_bool_env("XLLM_DSV41_PREFILL_DIRECT_ROPE_TABLE", false)));
    CHECK(!util::get_bool_env("XLLM_DSV41_PREFILL_WIDE_SWA_COMMIT", false) ||
          (is_prefill_role_mode() &&
           util::get_bool_env("XLLM_DSV41_PREFILL_QUERY_PARTITION", false)));
    CHECK(
        !util::get_bool_env("XLLM_DSV41_PREFILL_SHARED_ROW_PARTITION", false) ||
        (is_prefill_role_mode() && tp_size() == 8 && ep_size() == 8 &&
         !owner_attention_ &&
         !util::get_bool_env("XLLM_DSV41_SHARED_EXPERT_TP", false)))
        << "Shared token partition requires P TP8/EP8 with full shared weights";
    CHECK(!util::get_bool_env("XLLM_DSV41_PREFILL_RESIDUAL_PARTITION", false) ||
          (is_prefill_role_mode() && tp_size() == 8 && ep_size() == 8 &&
           layer::is_fast_w4_expert_format(expert_format_) &&
           util::get_bool_env("XLLM_DSV41_PREFILL_QUERY_PARTITION", false) &&
           util::get_bool_env("XLLM_MUSA_NATIVE_COLLECTIVES_TP_ONLY", false) &&
           !util::get_bool_env("XLLM_DSV41_SHARED_EXPERT_TP", false) &&
           !util::get_bool_env("XLLM_DSV41_PREFILL_CUSTOM_ALLREDUCE", false)))
        << "Prefill residual partition requires native TP8 query partition "
           "with FP32 EP sum";
    CHECK(!util::get_bool_env("XLLM_DSV41_PREFILL_GATE_ROW_PARTITION", false) ||
          util::get_bool_env("XLLM_DSV41_PREFILL_RESIDUAL_PARTITION", false))
        << "P gate row partition requires partitioned prefill residuals";
    CHECK(
        !util::get_bool_env("XLLM_DSV41_PREFILL_CONTEXT_KV_PARTITION", false) ||
        util::get_bool_env("XLLM_DSV41_PREFILL_RESIDUAL_PARTITION", false))
        << "P context KV partition requires partitioned prefill residuals";
    CHECK(!util::get_bool_env("XLLM_DSV41_PREFILL_COMPACT_EXPERTS", false) ||
          (is_prefill_role_mode() &&
           util::get_bool_env("XLLM_DSV41_PREFILL_RESIDUAL_PARTITION", false)))
        << "P compact expert dispatch requires partitioned prefill residuals";
    CHECK(!util::get_bool_env(
              "XLLM_DSV41_PREFILL_COMPRESSOR_PROJECTION_PARTITION", false) ||
          (is_prefill_role_mode() &&
           util::get_bool_env("XLLM_DSV41_PREFILL_RESIDUAL_PARTITION", false)))
        << "P compressor projection partition requires partitioned residuals";
    CHECK(!util::get_bool_env("XLLM_MUSA_NATIVE_COLLECTIVES_TP_ONLY", false) ||
          (is_prefill_role_mode() && tp_size() == 8 && ep_size() == 8))
        << "TP-only native communicator candidate requires P TP8/EP8";
    CHECK(!util::get_bool_env("XLLM_DSV41_PREFILL_QUERY_PARTITION", false) ||
          (tp_size() == 8 && ep_size() == 8 &&
           !owner_attention_ &&
           (!full_decode_graph_ || is_single_node_hybrid()) &&
           is_prefill_role_mode()))
        << "Query partition is Prefill-only, replicated H64, TP8/EP8; "
           "D target/draft and KV ownership remain unchanged";
    CHECK(!util::get_bool_env("XLLM_DSV41_PREFILL_CUSTOM_ALLREDUCE", false) ||
          (tp_size() == ep_size() && tp_size() > 1 &&
           util::get_bool_env("XLLM_MUSA_ENABLE_TP_CUSTOM_AR", true)))
        << "Prefill custom reduction requires the common full-world TP/EP "
           "communicator and enabled TP custom all-reduce";
    if (tp_group_ != nullptr && tp_size() > 1) {
      const torch::Tensor peers =
          allgather_scalar_i32_ipc_or_mccl(tp_group_, policy);
      CHECK_EQ(peers.numel(), tp_size());
      const int32_t* policies = peers.data_ptr<int32_t>();
      for (int64_t rank = 0; rank < tp_size(); ++rank) {
        CHECK_EQ(policies[rank], policy)
            << "Native DSpark cache commit policy differs across TP ranks";
      }
    }
  }

  torch::Tensor allgather_scalar_i32_ipc_or_mccl(ProcessGroup* group,
                                                 int32_t value) const {
    torch::Tensor local4 =
        torch::full({4}, value, options_.dtype(torch::kInt32));
    if (auto custom = musa_allgather_custom(group, local4)) {
      return custom->select(/*dim=*/1, /*index=*/0).to(torch::kCPU).contiguous();
    }
    return group->allgather_base_sync(local4.narrow(0, 0, 1))
        .to(torch::kCPU)
        .contiguous();
  }

  torch::Tensor allgather_scalar_i64_ipc_or_mccl(ProcessGroup* group,
                                                 int64_t value) const {
    torch::Tensor local2 =
        torch::full({2}, value, options_.dtype(torch::kInt64));
    if (auto custom = musa_allgather_custom(group, local2)) {
      return custom->select(/*dim=*/1, /*index=*/0).to(torch::kCPU).contiguous();
    }
    return group->allgather_base_sync(local2.narrow(0, 0, 1))
        .to(torch::kCPU)
        .contiguous();
  }

  void initialize_ffn_tail_graph_policy() {
    const bool enabled =
        util::get_bool_env("XLLM_DSV41_DECODE_FFN_TAIL_GRAPH", false);
    const bool fused_inputs =
        util::get_bool_env("XLLM_DSV41_DECODE_FFN_GRAPH_FUSED_INPUTS", false);
    CHECK(!fused_inputs || enabled)
        << "Fused Graph inputs require the FFN-tail Graph";
    const int32_t policy = static_cast<int32_t>(enabled) |
                           (static_cast<int32_t>(fused_inputs) << 1);
    if (tp_group_ != nullptr && tp_size() > 1) {
      const torch::Tensor peers =
          allgather_scalar_i32_ipc_or_mccl(tp_group_, policy);
      CHECK_EQ(peers.numel(), tp_size());
      const int32_t* policies = peers.data_ptr<int32_t>();
      for (int64_t rank = 0; rank < tp_size(); ++rank) {
        CHECK_EQ(policies[rank], policy)
            << "FFN-tail Graph policy differs across TP ranks";
      }
    }
    CHECK(!enabled ||
          (decode_ep_custom_allreduce_ &&
           util::get_bool_env("XLLM_MUSA_ENABLE_TP_CUSTOM_AR", true)))
        << "Native FFN-tail Graph currently requires the validated TP/EP "
           "custom path";
    decode_ffn_tail_graph_ = enabled;
    decode_ffn_graph_fused_inputs_ = fused_inputs;
  }

  void initialize_decode_ep_policy() {
    const bool enabled =
        util::get_bool_env("XLLM_DSV41_DECODE_EP_CUSTOM_AR", false);
    // Every TP rank votes, including disabled ranks. A mismatched selector
    // must fail before mixing MCCL with custom collectives during forward.
    if (tp_group_ != nullptr && tp_size() > 1) {
      const torch::Tensor peers = allgather_scalar_i32_ipc_or_mccl(
          tp_group_, static_cast<int32_t>(enabled));
      CHECK_EQ(peers.numel(), tp_size());
      const int32_t* policies = peers.data_ptr<int32_t>();
      for (int64_t rank = 0; rank < tp_size(); ++rank) {
        CHECK_EQ(policies[rank], static_cast<int32_t>(enabled))
            << "Native V4.1 decode EP policy differs across TP ranks";
      }
    }
    CHECK(!enabled ||
          (((tp_size() > 1 && ep_size() == tp_size()) ||
            (dp_size() > 1 && ep_size() == dp_size())) &&
           util::get_bool_env("XLLM_MUSA_ENABLE_TP_CUSTOM_AR", true)))
        << "Decode EP custom requires the enabled full-world TP/DP communicator";
    decode_ep_custom_allreduce_ = enabled;
  }

  void initialize_owner_deepep_policy() {
    const int64_t policy =
        static_cast<int64_t>(owner_attention_) |
        (static_cast<int64_t>(owner_gather_outside_graph_) << 1);
    if (tp_group_ != nullptr && tp_size() > 1) {
      const torch::Tensor peers =
          allgather_scalar_i64_ipc_or_mccl(tp_group_, policy);
      CHECK(peers.eq(policy).all().item<bool>())
          << "Owner/empty-rank DeepEP policy must agree on every rank";
    }
    if (!owner_attention_) {
      return;
    }
    CHECK_EQ(tp_size(), 8);
    CHECK_EQ(ep_size(), 8);
    CHECK(!shared_expert_tp_reduce_ && !batched_decode_);
    CHECK(!dense_prequant_path_.empty());
    CHECK(layer::is_fast_w4_expert_format(expert_format_));
    CHECK_EQ(args_.n_layers(), 40);
    const char* endpoint = std::getenv("XLLM_DSV41_DEEPEP_INIT_METHOD");
    CHECK(endpoint != nullptr && endpoint[0] != '\0');
    deep_ep_ll_ = std::make_shared<layer::DeepseekV41DeepEpLlRuntime>(
        tp_group_->rank(),
        tp_size(),
        device().index(),
        /*capacity=*/16,
        args_.hidden_size(),
        args_.n_routed_experts(),
        endpoint);
    LOG(INFO)
        << "V4.1 C1 owner=0 Attention/shared; empty ranks execute EP8 "
           "experts via DeepEP LL; head/embedding/Engram/draft remain TP8";
  }

  void initialize_shared_expert_tp_policy() {
    const bool enabled =
        util::get_bool_env("XLLM_DSV41_SHARED_EXPERT_TP", false);
    if (tp_group_ != nullptr && tp_size() > 1) {
      const torch::Tensor peers = allgather_scalar_i32_ipc_or_mccl(
          tp_group_, static_cast<int32_t>(enabled));
      CHECK_EQ(peers.numel(), tp_size());
      const int32_t* policies = peers.data_ptr<int32_t>();
      for (int64_t rank = 0; rank < tp_size(); ++rank) {
        CHECK_EQ(policies[rank], static_cast<int32_t>(enabled))
            << "Native V4.1 shared expert TP policy differs across ranks";
      }
    }
    CHECK(!enabled || (tp_size() > 1 && ep_size() == tp_size()))
        << "Shared expert TP requires matching full-world TP and EP groups";
    shared_expert_tp_reduce_ = enabled;
  }

  void initialize_decode_batch_policy() {
    const bool enabled = util::get_bool_env("XLLM_DSV41_BATCHED_DECODE", false);
    if (tp_group_ != nullptr && tp_size() > 1) {
      const torch::Tensor peers = allgather_scalar_i32_ipc_or_mccl(
          tp_group_, static_cast<int32_t>(enabled));
      CHECK_EQ(peers.numel(), tp_size());
      const int32_t* policies = peers.data_ptr<int32_t>();
      for (int64_t rank = 0; rank < tp_size(); ++rank) {
        CHECK_EQ(policies[rank], static_cast<int32_t>(enabled))
            << "Native V4.1 batch policy differs across ranks";
      }
    }
    batched_decode_ = enabled;
  }

  void initialize_bounded_replay_policy() {
    const bool enabled =
        util::get_bool_env("XLLM_DSV41_BOUNDED_PREFILL_REPLAY", false);
    skip_intermediate_ced_ =
        util::get_bool_env("XLLM_DSV41_SKIP_INTERMEDIATE_CED", false);
    if (skip_intermediate_ced_) {
      const auto& pd = DisaggPDConfig::get_instance();
      const auto& sched = SchedulerConfig::get_instance();
      const auto& cache = KVCacheConfig::get_instance();
      CHECK(enabled && is_prefill_role_mode() && native_dspark_ &&
            !owner_attention_ &&
            (!full_decode_graph_ || is_single_node_hybrid()) &&
            tp_group_ != nullptr && tp_size() == 8 &&
            (!is_pd_prefill_mode() || pd.kv_cache_transfer_mode() == "PULL"));
      CHECK(sched.enable_chunked_prefill() &&
            !sched.enable_schedule_overlap() &&
            // W7C_2_SKIP_CED_CONCURRENT_PF: dflash_worker_impl already guards cache_only on num_sequences==1
            (sched.max_seqs_per_batch() == 1 ||
             (is_pd_prefill_mode() && pd.kv_cache_transfer_mode() == "PULL" &&
              sched.max_seqs_per_batch() >= 1) ||
             (is_single_node_hybrid() &&
              args_.max_concurrent_prefills_per_dp() >= 1)) &&
            !ProfileConfig::get_instance().enable_profile_token_budget());
      CHECK(!cache.enable_in_batch_prefix_cache());
      CHECK_LE(ParallelConfig::get_instance().kv_split_size_effective(), 1);
      CHECK_EQ(args_.window_size(), 128);
      CHECK_GT(sched.max_tokens_per_chunk_for_prefill(),
               2 * args_.window_size());
      CHECK_EQ(sched.max_tokens_per_chunk_for_prefill() % args_.window_size(),
               0);
      CHECK_GE(sched.max_tokens_per_batch(),
               sched.max_tokens_per_chunk_for_prefill());
    }
    if (tp_group_ != nullptr && tp_size() > 1) {
      const torch::Tensor peers = allgather_scalar_i32_ipc_or_mccl(
          tp_group_, static_cast<int32_t>(enabled));
      const int32_t* policies = peers.data_ptr<int32_t>();
      CHECK_EQ(peers.numel(), tp_size());
      for (int64_t rank = 0; rank < tp_size(); ++rank) {
        CHECK_EQ(policies[rank], static_cast<int32_t>(enabled))
            << "Bounded prefill replay policy differs across TP ranks";
      }
    }
    if (enabled && !args_.layers_to_capture().empty()) {
      CHECK(is_prefill_role_mode() && native_dspark_ && !owner_attention_ &&
            (!full_decode_graph_ || is_single_node_hybrid()));
      CHECK_EQ(args_.window_size(), 128);
      CHECK(args_.layers_to_capture() == std::vector<int32_t>({37, 38, 39}))
          << "CED DSpark requires all auxiliary captures inside the late tail";
    }
    bounded_replay_ = enabled;
  }

  void initialize_gate_cache_policy() {
    const bool enabled =
        util::get_bool_env("XLLM_DSV41_GATE_CACHE_FP32_WEIGHT", false);
    if (tp_group_ != nullptr && tp_size() > 1) {
      const torch::Tensor peers = allgather_scalar_i32_ipc_or_mccl(
          tp_group_, static_cast<int32_t>(enabled));
      CHECK_EQ(peers.numel(), tp_size());
      const int32_t* policies = peers.data_ptr<int32_t>();
      for (int64_t rank = 0; rank < tp_size(); ++rank) {
        CHECK_EQ(policies[rank], static_cast<int32_t>(enabled))
            << "Native V4.1 gate FP32 cache policy differs across ranks";
      }
    }
    gate_cache_fp32_weight_ = enabled;
  }

  ProcessGroup* expert_reduction_group() const {
    // This C1/DP1/CP1 model already requires TP to span the complete world.
    // When EP also spans that world, both reductions have identical members
    // and rank order. Reuse one ordered communicator instead of interleaving
    // TP and EP kernels on two MCCL streams across successive prefill chunks.
    // Expert ownership and FP32 routed/shared accumulation remain unchanged.
    if (tp_size() > 1 && ep_size() == tp_size()) {
      CHECK_EQ(tp_group_->rank(), ep_group_->rank());
      LOG(INFO) << "Native V4.1 full-world EP reduction shares TP communicator";
      return tp_group_;
    }
    return ep_group_;
  }

  int64_t attention_tp_size() const {
    return replicated_attention_ ? 1 : tp_size();
  }

  void initialize_attention_replication_policy() {
    if (tp_size() > 1) {
      const torch::Tensor choices = allgather_scalar_i64_ipc_or_mccl(
          tp_group_, replicated_attention_ ? int64_t{1} : int64_t{0});
      const int64_t* values = choices.data_ptr<int64_t>();
      for (int64_t index = 0; index < choices.numel(); ++index) {
        CHECK_EQ(values[index], replicated_attention_ ? 1 : 0)
            << "Attention replication policy must match all world ranks";
      }
    }
    if (replicated_attention_) {
      CHECK(tp_size() == 8 || (dp_size() == 8 && tp_size() == 1));
      CHECK_EQ(ep_size(), 8);
      CHECK_EQ(args_.n_heads(), 64);
      CHECK(layer::is_fast_w4_expert_format(expert_format_));
      CHECK(!sparse_path_.empty());
      LOG(INFO) << "V4.1 replicated Attention TP1 on all 8 ranks; "
                   "Engram/embedding/head remain TP8, experts EP8. "
                   "This is replicated C1 execution, not DP8 scheduling.";
    }
  }

  int64_t dp_size() const { return parallel_args_.dp_size(); }

  int64_t tp_size() const {
    return tp_group_ == nullptr ? 1 : tp_group_->world_size();
  }
  int64_t ep_size() const {
    return ep_group_ == nullptr ? 1 : ep_group_->world_size();
  }

  template <typename T>
  static bool contains(const std::vector<T>& values, int64_t index) {
    return std::find(values.begin(), values.end(), index) != values.end();
  }

  static std::optional<torch::Tensor> defined(torch::Tensor value) {
    return value.defined() ? std::optional<torch::Tensor>(std::move(value))
                           : std::nullopt;
  }

  layer::DeepseekV41DecoderConfig layer_config(int64_t index, int64_t source) {
    layer::DeepseekV41DecoderConfig config;
    auto& attention = config.attention;
    attention.layer = index;
    const int64_t ratio = args_.compress_ratios()[index];
    if (source >= 0 && ratio > 0) {
      CHECK(ratio == 1 || ratio == 2);
      CHECK_EQ(args_.compress_ratios()[source], ratio);
      attention.ratio = ratio;
      attention.source_layer = source;
      if (source == index) {
        attention.mode = layer::DeepseekV41AttentionMode::FULL;
      } else if (contains(args_.index_source_layer_ids(), index)) {
        attention.mode = layer::DeepseekV41AttentionMode::REINDEX;
      } else {
        attention.mode = layer::DeepseekV41AttentionMode::REUSE;
      }
    }
    attention.heads = args_.n_heads() / attention_tp_size();
    attention.groups = args_.o_groups() / attention_tp_size();
    attention.output_rank = args_.o_lora_rank();
    attention.window = args_.window_size();
    attention.index_heads = args_.index_n_heads();
    attention.index_dim = args_.index_head_dim();
    attention.index_topk = args_.index_topk();
    attention.candidate_source = args_.candidate_source_layer_id();
    attention.candidate_blocks = args_.candidate_topk_blocks();
    attention.candidate_block_size = args_.candidate_block_size();
    attention.epsilon = args_.rms_norm_eps();
    attention.scale = std::pow(static_cast<double>(args_.head_dim()), -0.5);
    attention.dense_prequant_directory = dense_prequant_path_;
    attention.direct_rope_table = direct_rope_table_;
    attention.prefill_direct_rope_table =
        util::get_bool_env("XLLM_DSV41_PREFILL_DIRECT_ROPE_TABLE", false);
    attention.prefill_sliced_rope =
        util::get_bool_env("XLLM_DSV41_PREFILL_SLICED_ROPE", false);
    attention.prefill_query_only =
        is_prefill_role_mode() &&
        util::get_bool_env("XLLM_DSV41_PREFILL_QUERY_ONLY", false);
    attention.prefill_context_kv_partition =
        util::get_bool_env("XLLM_DSV41_PREFILL_CONTEXT_KV_PARTITION", false);
    attention.prefill_compressor_projection_partition = util::get_bool_env(
        "XLLM_DSV41_PREFILL_COMPRESSOR_PROJECTION_PARTITION", false);
    attention.verify_skinny_projection =
        util::get_bool_env("XLLM_DSV41_VERIFY_SKINNY_PROJECTION", false);
    attention.decode_packed_qkv =
        util::get_bool_env("XLLM_DSV41_DECODE_PACKED_QKV", false);
    attention.decode_fused_swa_read =
        util::get_bool_env("XLLM_DSV41_DECODE_FUSED_SWA_READ", false);
    attention.verify_fused_swa_read =
        util::get_bool_env("XLLM_DSV41_VERIFY_FUSED_SWA_READ", false);
    attention.decode_cache_read_reuse =
        util::get_bool_env("XLLM_DSV41_DECODE_CACHE_READ_REUSE", false);
    attention.prefill_cache_read_reuse =
        util::get_bool_env("XLLM_DSV41_PREFILL_CACHE_READ_REUSE", false);
    attention.prefill_fused_swa_commit =
        util::get_bool_env("XLLM_DSV41_PREFILL_FUSED_SWA_COMMIT", false);
    attention.prefill_wide_swa_commit =
        util::get_bool_env("XLLM_DSV41_PREFILL_WIDE_SWA_COMMIT", false);
    attention.short_context_indexer =
        util::get_bool_env("XLLM_DSV41_SHORT_CONTEXT_INDEXER", false);
    config.sinkhorn_iterations = args_.hc_sinkhorn_iters();
    config.hc_epsilon = args_.hc_eps();
    config.mhc_prenorm_directory = mhc_path_;
    config.mhc_dot_sinkhorn_directory = mhc_dot_sinkhorn_path_;
    config.decode_mhc_fused_reduce =
        util::get_bool_env("XLLM_DSV41_DECODE_MHC_FUSED_REDUCE", false);
    config.prefill_query_partition =
        util::get_bool_env("XLLM_DSV41_PREFILL_QUERY_PARTITION", false);
    config.prefill_mhc_fused_reduce =
        util::get_bool_env("XLLM_DSV41_PREFILL_MHC_FUSED_REDUCE", false);
    config.decode_ffn_tail_graph = decode_ffn_tail_graph_;
    config.decode_ffn_graph_fused_inputs = decode_ffn_graph_fused_inputs_;
    // MusaCustomAllReduce checks this policy across all TP ranks during
    // communicator construction. Keep one consistent selector rather than
    // adding an independent model flag that could disagree between ranks.
    config.decode_tp_custom_allreduce =
        util::get_bool_env("XLLM_MUSA_ENABLE_TP_CUSTOM_AR", true);
    config.verify_custom_allreduce = verify_custom_allreduce_;
    config.prefill_custom_allreduce =
        util::get_bool_env("XLLM_DSV41_PREFILL_CUSTOM_ALLREDUCE", false);
    config.attention.sparse_library_path = sparse_path_;
    if (const char* h8_so = std::getenv("XLLM_DSV41_MATE_SPARSE_SO");
        replicated_attention_ && h8_so != nullptr && h8_so[0] != '\0' &&
        std::filesystem::is_regular_file(h8_so)) {
      config.attention.decode_h8_sparse_library_path = h8_so;
    }
    config.attention.indexer_score_directory = indexer_aot_path_;
    const bool has_select_32768 =
        util::get_bool_env("XLLM_DSV41_NATIVE_RADIX_TOPK", true) ||
        (!indexer_aot_path_.empty() &&
         std::filesystem::is_regular_file(std::filesystem::path(indexer_aot_path_) /
                                          "select_32768_0.mubin"));
    const int64_t explicit_select_width =
        util::get_int_env("XLLM_DSV41_INDEXER_MAX_SELECT_WIDTH", 0);
    if (explicit_select_width > 0) {
      config.attention.indexer_max_select_width =
          (explicit_select_width == 32768 && !has_select_32768)
              ? 16384
              : explicit_select_width;
    } else if (util::get_bool_env("XLLM_DSV41_INDEXER_LONG_RADIX", false)) {
      config.attention.indexer_max_select_width =
          has_select_32768 ? 32768 : 16384;
    } else {
      config.attention.indexer_max_select_width = 8192;
    }
    auto& moe = config.moe;
    moe.decode_ep_custom_allreduce = decode_ep_custom_allreduce_;
    moe.verify_custom_allreduce = verify_custom_allreduce_;
    moe.prefill_custom_allreduce = config.prefill_custom_allreduce;
    moe.expert_format = expert_format_;
    moe.w4a8_so_path = w4a8_path_;
    moe.fp4_mate_dir = fp4_mate_dir_;
    moe.fp4_m32_so_path = fp4_m32_so_path_;
    moe.dense_prequant_directory = dense_prequant_path_;
    moe.deep_ep_ll = deep_ep_ll_;
    moe.w4a8_static_activation =
        (expert_format_ == layer::DeepseekV41ExpertFormat::W4AFP8_MT) &&
        util::get_bool_env("XLLM_DSV41_W4A8_STATIC_ACTIVATION", false);
    moe.w4a8_valid_prefix_swiglu =
        util::get_bool_env("XLLM_DSV41_W4A8_VALID_PREFIX_SWIGLU", false);
    moe.prefill_valid_prefix_swiglu =
        util::get_bool_env("XLLM_DSV41_PREFILL_VALID_PREFIX_SWIGLU", false);
    moe.prefill_parallel_swiglu =
        util::get_bool_env("XLLM_DSV41_PREFILL_PARALLEL_SWIGLU", false);
    moe.prefill_shared_row_partition =
        util::get_bool_env("XLLM_DSV41_PREFILL_SHARED_ROW_PARTITION", false);
    moe.verify_skinny_projection = attention.verify_skinny_projection;
    moe.decode_packed_shared_gate_up =
        util::get_bool_env("XLLM_DSV41_DECODE_PACKED_SHARED_GATE_UP", false);
    moe.dense =
        index < args_.first_k_dense_replace() ||
        (args_.moe_layer_freq() > 1 && index % args_.moe_layer_freq() != 0);
    moe.dp_moe = !moe.dense && dp_size() > 1;
    moe.shared_expert_tp_reduce = !moe.dense && shared_expert_tp_reduce_;
    moe.gate_cache_fp32_weight = !moe.dense && gate_cache_fp32_weight_;
    moe.gate_bf16_fp32_projection =
        !moe.dense && util::get_bool_env("XLLM_DSV41_GATE_BF16_FP32", false);
    moe.gate_simt_projection =
        !moe.dense && util::get_bool_env("XLLM_DSV41_GATE_SIMT", false);
    moe.prefill_gate_bf16_fp32_projection =
        !moe.dense &&
        util::get_bool_env("XLLM_DSV41_PREFILL_GATE_BF16_FP32", false);
    moe.prefill_gate_row_partition =
        !moe.dense &&
        util::get_bool_env("XLLM_DSV41_PREFILL_GATE_ROW_PARTITION", false);
    moe.prefill_compact_experts =
        !moe.dense &&
        util::get_bool_env("XLLM_DSV41_PREFILL_COMPACT_EXPERTS", false);
    if (expert_format_ == layer::DeepseekV41ExpertFormat::W4AFP8_MT) {
    if (const char* p = std::getenv("XLLM_DSV41_PREFILL_RAGGED_S4FP8_DIR");
        p != nullptr && p[0] != '\0') {
      CHECK(moe.w4a8_static_activation)
          << "XLLM_DSV41_PREFILL_RAGGED_S4FP8_DIR requires "
             "XLLM_DSV41_W4A8_STATIC_ACTIVATION=1";
      CHECK(std::filesystem::is_regular_file(std::filesystem::path(p) /
                                             "provider-progress.json"))
          << "Missing provider-progress.json under " << p;
      moe.prefill_ragged_provider = p;
    }
    }
    static const int64_t moe_tp_size =
        util::get_int_env("XLLM_DSV41_MOE_TP_SIZE", 1);
    const bool use_moe_tp =
        (moe_tp_size == 2 || moe_tp_size == 4) && !moe.dense &&
        dp_size() == 1 && ep_size() == 8 && ep_group_ != nullptr &&
        moe.expert_format == layer::DeepseekV41ExpertFormat::W4AFP8_MT;
    const int64_t own_experts = args_.n_routed_experts() / ep_size();
    const int64_t ep_rank = ep_group_ == nullptr ? 0 : ep_group_->rank();
    if (use_moe_tp) {
      const int64_t ep_groups = ep_size() / moe_tp_size;
      const int64_t ep_group_id = ep_rank / moe_tp_size;
      const int64_t grp_experts = args_.n_routed_experts() / ep_groups;
      moe.first_expert = ep_group_id * grp_experts;
    } else {
      moe.first_expert = ep_rank * own_experts;
    }
    moe.layer_index = index;
    static const bool enable_buddy =
        util::get_bool_env("XLLM_DSV41_PREFILL_BUDDY_EXPERTS", false);
    static const int64_t buddy_max_layer =
        util::get_int_env("XLLM_DSV41_PREFILL_BUDDY_MAX_LAYER", 21);
    static const std::unordered_set<int64_t> buddy_layer_set = []() {
      std::unordered_set<int64_t> res;
      const char* env = std::getenv("XLLM_DSV41_PREFILL_BUDDY_LAYERS");
      if (env != nullptr && env[0] != '\0') {
        std::string s(env);
        size_t pos = 0;
        while (pos < s.size()) {
          size_t comma = s.find(',', pos);
          if (comma == std::string::npos) comma = s.size();
          if (comma > pos) {
            res.insert(std::stoll(s.substr(pos, comma - pos)));
          }
          pos = comma + 1;
        }
      }
      return res;
    }();
    const bool buddy_layer_ok =
        !buddy_layer_set.empty() ? (buddy_layer_set.count(index) > 0)
                                 : (index < buddy_max_layer);
    if (enable_buddy && !moe.dense && ep_size() == 8 &&
        moe.expert_format == layer::DeepseekV41ExpertFormat::W4AFP8_MT &&
        buddy_layer_ok) {
      moe.buddy_prefill = true;
      moe.buddy_first_expert = (ep_rank / 2) * (own_experts * 2);
      moe.buddy_parity = ep_rank & 1;
      moe.own_expert_offset = (ep_rank & 1) * own_experts;
    }
    moe.topk = args_.num_experts_per_tok();
    moe.normalize = args_.norm_topk_prob();
    moe.scale = args_.routed_scaling_factor();
    moe.limit = args_.swiglu_limit();
    moe.image_token_id = args_.image_token_id();
    moe.bmm_so_path = bmm_path_;
    return config;
  }

  layer::DeepseekV41DecoderWeights layer_weights(
      const DeepseekV41Checkpoint& checkpoint,
      const layer::DeepseekV41DecoderConfig& config) const {
    const int64_t index = config.attention.layer;
    const std::string prefix = "layers." + std::to_string(index) + ".";
    const std::string attention = prefix + "attn.";
    layer::DeepseekV41DecoderWeights weights;
    auto& attn = weights.attention;
    const std::optional<int64_t> head_shard =
        replicated_attention_ ? std::nullopt : std::optional<int64_t>{0};
    const std::optional<int64_t> output_shard =
        replicated_attention_ ? std::nullopt : std::optional<int64_t>{1};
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
        projection(attention + "wq_b", 2, head_shard),
        projection(attention + "wkv", 3),
        checkpoint.copy(attention + "kv_norm.weight", torch::kBFloat16),
        (!dense_prequant_path_.empty() && replicated_attention_ &&
         (util::get_bool_env("XLLM_DSV41_WOA_MATE_FP8", false) ||
          util::get_int_env("XLLM_DSV41_W6M_HW_FP8_ATTN", 0) != 0))
            ? projection(attention + "wo_a", 5, head_shard)  // W6N-1: FP8 wo_a for HW FP8 decode
            : checkpoint.dense(attention + "wo_a", head_shard),
        projection(attention + "wo_b", 6, output_shard)};
    const std::string sink_name = checkpoint.has(attention + "attn_sink")
                                      ? attention + "attn_sink"
                                      : attention + "attn_sink.weight";
    attn.sink = checkpoint.copy(sink_name, torch::kFloat32, head_shard);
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
        const int64_t own_count = args_.n_routed_experts() / ep_size();
        static const int64_t moe_tp_size =
            util::get_int_env("XLLM_DSV41_MOE_TP_SIZE", 1);
        const bool use_moe_tp =
            (moe_tp_size == 2 || moe_tp_size == 4) && !config.moe.buddy_prefill &&
            dp_size() == 1 && ep_size() == 8 && ep_group_ != nullptr;
        static const bool enable_strided_experts =
            util::get_bool_env("XLLM_DSV41_STRIDED_EXPERTS", true);
        const bool use_strided = !use_moe_tp && enable_strided_experts &&
                                 !config.moe.buddy_prefill &&
                                 ep_size() == 8 && ep_group_ != nullptr;
        if (use_moe_tp) {
          const int64_t ep_rank = ep_group_->rank();
          const int64_t ep_groups = ep_size() / moe_tp_size;
          const int64_t ep_group_id = ep_rank / moe_tp_size;
          const int64_t tp_sub = ep_rank % moe_tp_size;
          const int64_t total_experts = args_.n_routed_experts();
          const int64_t grp_count = total_experts / ep_groups;
          int64_t inter_off = 0, inter_len = 0;
          if (moe_tp_size == 2) {
            inter_off = tp_sub == 0 ? 0 : 1024;
            inter_len = tp_sub == 0 ? 1024 : 1280;
          } else {
            inter_off = tp_sub * 512;
            inter_len = tp_sub < 3 ? 512 : 768;
          }
          std::vector<int64_t> perm_vec(total_experts);
          for (int64_t new_i = 0; new_i < total_experts; ++new_i) {
            const int64_t g = new_i / grp_count;
            const int64_t k = new_i % grp_count;
            perm_vec[new_i] = k * ep_groups + g;
          }
          const torch::Tensor perm_gpu =
              torch::tensor(perm_vec, torch::kInt64).to(moe.gate.device());
          moe.gate = moe.gate.index_select(0, perm_gpu).contiguous();
          moe.bias = moe.bias.index_select(0, perm_gpu).contiguous();
          if (moe.vision_bias.has_value()) {
            moe.vision_bias =
                moe.vision_bias->index_select(0, perm_gpu).contiguous();
          }
          if (config.moe.w4a8_static_activation) {
            moe.expert_input_scale = {
                checkpoint.int4_input_scale_strided(
                    ffn + "experts", {"w1", "w3"}, ep_group_id, ep_groups, grp_count),
                checkpoint.int4_input_scale_strided(
                    ffn + "experts", {"w2"}, ep_group_id, ep_groups, grp_count)};
          }
          std::tie(moe.expert[0], moe.scale[0]) =
              checkpoint.int4_experts_strided_tp(
                  ffn + "experts", {"w1", "w3"}, ep_group_id, ep_groups,
                  grp_count, inter_off, inter_len, /*is_down=*/false);
          std::tie(moe.expert[1], moe.scale[1]) =
              checkpoint.int4_experts_strided_tp(
                  ffn + "experts", {"w2"}, ep_group_id, ep_groups,
                  grp_count, inter_off, inter_len, /*is_down=*/true);
          LOG_FIRST_N(INFO, 2)
              << "V41_W6A_MOE_EPxTP_ACTIVE rank=" << ep_rank
              << " ep_groups=" << ep_groups << " moe_tp=" << moe_tp_size
              << " first_exp=" << config.moe.first_expert
              << " grp_count=" << grp_count
              << " inter=[" << inter_off << "," << (inter_off + inter_len) << ")";
        } else if (use_strided) {
          const int64_t ep_rank = ep_group_->rank();
          const int64_t ep_world = ep_size();
          const int64_t total_experts = args_.n_routed_experts();
          std::vector<int64_t> perm_vec(total_experts);
          for (int64_t new_i = 0; new_i < total_experts; ++new_i) {
            const int64_t r = new_i / own_count;
            const int64_t k = new_i % own_count;
            perm_vec[new_i] = k * ep_world + r;
          }
          const torch::Tensor perm_gpu =
              torch::tensor(perm_vec, torch::kInt64).to(moe.gate.device());
          moe.gate = moe.gate.index_select(0, perm_gpu).contiguous();
          moe.bias = moe.bias.index_select(0, perm_gpu).contiguous();
          if (moe.vision_bias.has_value()) {
            moe.vision_bias =
                moe.vision_bias->index_select(0, perm_gpu).contiguous();
          }
          if (config.moe.w4a8_static_activation) {
            moe.expert_input_scale = {
                checkpoint.int4_input_scale_strided(
                    ffn + "experts", {"w1", "w3"}, ep_rank, ep_world, own_count),
                checkpoint.int4_input_scale_strided(
                    ffn + "experts", {"w2"}, ep_rank, ep_world, own_count)};
          }
          std::tie(moe.expert[0], moe.scale[0]) =
              checkpoint.int4_experts_strided(
                  ffn + "experts", {"w1", "w3"}, ep_rank, ep_world, own_count);
          std::tie(moe.expert[1], moe.scale[1]) =
              checkpoint.int4_experts_strided(
                  ffn + "experts", {"w2"}, ep_rank, ep_world, own_count);
          LOG_FIRST_N(INFO, 2)
              << "V41_P8C_STRIDED_EXPERTS_ACTIVE rank=" << ep_rank
              << " ep=" << ep_world << " own_count=" << own_count;
        } else {
          const int64_t load_first = config.moe.buddy_prefill
                                         ? config.moe.buddy_first_expert
                                         : config.moe.first_expert;
          const int64_t load_count =
              config.moe.buddy_prefill ? own_count * 2 : own_count;
          if (config.moe.w4a8_static_activation) {
            moe.expert_input_scale = {
                checkpoint.int4_input_scale(
                    ffn + "experts", {"w1", "w3"}, load_first, load_count),
                checkpoint.int4_input_scale(
                    ffn + "experts", {"w2"}, load_first, load_count)};
          }
          std::tie(moe.expert[0], moe.scale[0]) = checkpoint.int4_experts(
              ffn + "experts", {"w1", "w3"}, load_first, load_count);
          std::tie(moe.expert[1], moe.scale[1]) = checkpoint.int4_experts(
              ffn + "experts", {"w2"}, load_first, load_count);
        }
      } else if (config.moe.expert_format ==
                 layer::DeepseekV41ExpertFormat::NATIVE_FP4_MATE) {
        const int64_t own_count = args_.n_routed_experts() / ep_size();
        static const bool enable_strided_experts =
            util::get_bool_env("XLLM_DSV41_STRIDED_EXPERTS", true);
        const bool use_strided = enable_strided_experts &&
                                 !config.moe.buddy_prefill &&
                                 ep_size() == 8 && ep_group_ != nullptr;
        if (use_strided) {
          const int64_t ep_rank = ep_group_->rank();
          const int64_t ep_world = ep_size();
          const int64_t total_experts = args_.n_routed_experts();
          std::vector<int64_t> perm_vec(total_experts);
          for (int64_t new_i = 0; new_i < total_experts; ++new_i) {
            const int64_t r = new_i / own_count;
            const int64_t k = new_i % own_count;
            perm_vec[new_i] = k * ep_world + r;
          }
          const torch::Tensor perm_gpu =
              torch::tensor(perm_vec, torch::kInt64).to(moe.gate.device());
          moe.gate = moe.gate.index_select(0, perm_gpu).contiguous();
          moe.bias = moe.bias.index_select(0, perm_gpu).contiguous();
          if (moe.vision_bias.has_value()) {
            moe.vision_bias =
                moe.vision_bias->index_select(0, perm_gpu).contiguous();
          }
          std::tie(moe.expert[0], moe.scale[0], moe.epilogue[0]) =
              checkpoint.fp4_experts_strided(ffn + "experts", {"w1", "w3"},
                                             ep_rank, ep_world, own_count);
          std::tie(moe.expert[1], moe.scale[1], moe.epilogue[1]) =
              checkpoint.fp4_experts_strided(ffn + "experts", {"w2"},
                                             ep_rank, ep_world, own_count);
          LOG_FIRST_N(INFO, 2) << "V41_NATIVE_FP4_STRIDED_LOADED rank="
                               << ep_rank << " own_count=" << own_count;
        } else {
          std::tie(moe.expert[0], moe.scale[0], moe.epilogue[0]) =
              checkpoint.fp4_experts(ffn + "experts", {"w1", "w3"},
                                     config.moe.first_expert, own_count);
          std::tie(moe.expert[1], moe.scale[1], moe.epilogue[1]) =
              checkpoint.fp4_experts(ffn + "experts", {"w2"},
                                     config.moe.first_expert, own_count);
          LOG_FIRST_N(INFO, 2) << "V41_NATIVE_FP4_CONTIG_LOADED first="
                               << config.moe.first_expert
                               << " own_count=" << own_count;
        }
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
    if (engram_indices_[index] >= 0) {
      const std::string engram = prefix + "engram.";
      weights.engram = {checkpoint.dense(engram + "wkv"),
                        checkpoint.copy(engram + "q_weight", torch::kBFloat16),
                        checkpoint.copy(engram + "k_weight", torch::kBFloat16)};
      if (dp_size() == 1 && tp_size() == 8 &&
          checkpoint.has(engram + "wkv.weight") &&
          checkpoint.has(engram + "wkv.scale")) {
        std::tie(weights.engram_wkv_k_fp8, weights.engram_wkv_k_scale) =
            checkpoint.dense_fp8(engram + "wkv", /*shard_dim=*/1);
      }
    }
    return weights;
  }

  void prepare_engram_assets(const std::string& model_path,
                             const DeepseekV41Checkpoint& checkpoint) {
    const auto& sources = args_.kv_source_layer_ids();
    bool ratio1 = false;
    bool ratio2 = false;
    for (int64_t index : sources) {
      CHECK_GE(index, 0);
      CHECK_LT(index, args_.n_layers());
      const int64_t ratio = args_.compress_ratios()[index];
      CHECK(ratio == 1 || ratio == 2);
      ratio1 |= ratio == 1;
      ratio2 |= ratio == 2;
    }
    // Unified logical-resource layout (origin/xllm_main): group 0 = SWA,
    // group 1 = KV (shared by both ratio=1 [128 rows/blk] and ratio=2 [64 rows/blk]).
    ratio2_group_ = ratio2 ? 1 : -1;
    ratio1_group_ = ratio1 ? 1 : -1;
    const auto& layers = args_.engram_layer_ids();
    if (layers.empty()) {
      return;
    }
    const char* engram_override = std::getenv("XLLM_DSV41_ENGRAM_HASH_STATE");
    const std::filesystem::path file =
        (engram_override != nullptr && engram_override[0] != '\0')
            ? std::filesystem::path(engram_override)
            : (std::filesystem::path(model_path) / "engram_hash_state.native");
    CHECK(std::filesystem::is_regular_file(file))
        << "Missing native Engram metadata (set XLLM_DSV41_ENGRAM_HASH_STATE "
           "or place engram_hash_state.native in model dir): "
        << file;
    const auto state = StateDictFromSafeTensor::load(file.string());
    CHECK(state != nullptr);
    const torch::Tensor token_map = state->get_tensor("token_map");
    const torch::Tensor primes = state->get_tensor("primes");
    const torch::Tensor layer_ids = state->get_tensor("layer_ids");
    CHECK_EQ(token_map.numel(), args_.vocab_size());
    CHECK_EQ(layer_ids.numel(), layers.size());
    CHECK_EQ(primes.dim(), 3);
    CHECK_EQ(primes.size(0), layers.size());
    CHECK_EQ(primes.size(1), args_.engram_max_ngram_size() - 1);
    CHECK_EQ(primes.size(2), args_.engram_n_heads());
    CHECK_EQ(token_map.max().item<int64_t>() + 1,
             args_.engram_compressed_vocab_size());
    CHECK_GE(args_.engram_pad_token_id(), 0);
    CHECK_LT(args_.engram_pad_token_id(), token_map.numel());
    engram_hash_ = std::make_unique<layer::DeepseekV41EngramHash>(
        token_map.to(device()),
        state->get_tensor("multipliers").to(device()),
        primes.to(device()),
        state->get_tensor("offsets").to(device()),
        token_map[args_.engram_pad_token_id()].item<int64_t>(),
        engram_hash_aot_path_);
    ProcessGroup* const engram_group = dp_size() > 1 ? dp_group_ : tp_group_;
    const int64_t engram_world =
        engram_group == nullptr ? 1 : engram_group->world_size();
    const int64_t engram_rank =
        engram_group == nullptr ? 0 : engram_group->rank();
    const bool engram_cpu_offload =
        util::get_bool_env("XLLM_DSV41_ENGRAM_CPU_OFFLOAD", dp_size() > 1);
    const int64_t columns = primes.size(1) * primes.size(2);
    CHECK_EQ(columns % engram_world, 0);
    const int64_t local_heads = columns / engram_world;
    const int64_t head_start = engram_rank * local_heads;
    for (size_t i = 0; i < layers.size(); ++i) {
      const int64_t index = layers[i];
      CHECK_GE(index, 0);
      CHECK_LT(index, args_.n_layers());
      CHECK_EQ(layer_ids[i].item<int64_t>(), index);
      engram_indices_[index] = static_cast<int64_t>(i);
      const torch::Tensor buckets = primes[static_cast<int64_t>(i)].flatten();
      const int64_t first =
          buckets.narrow(0, 0, head_start).sum().item<int64_t>();
      const int64_t count =
          buckets.narrow(0, head_start, local_heads).sum().item<int64_t>();
      const std::string prefix =
          "layers." + std::to_string(index) + ".engram.embed.";
      const torch::Tensor weight = checkpoint.tensor(prefix + "weight");
      const torch::Tensor scale = checkpoint.tensor(prefix + "scale");
      CHECK_EQ(weight.element_size(), 1);
      CHECK_EQ(scale.element_size(), 1);
      CHECK_EQ(weight.size(1), args_.engram_head_dim());
      CHECK_LE(first + count, weight.size(0));
      CHECK_LE(first + count, scale.size(0));
      torch::Tensor local_w =
          weight.narrow(0, first, count).view(torch::kUInt8);
      torch::Tensor local_s =
          scale.narrow(0, first, count).view(torch::kUInt8);
      if (engram_cpu_offload) {
        local_w = local_w.clone();
        local_s = local_s.clone();
      } else {
        local_w = local_w.to(device());
        local_s = local_s.to(device());
      }
      LOG(INFO) << "Native V4.1 Engram layer=" << index << " rows=" << count
                << " local_heads=" << local_heads << " world=" << engram_world
                << " storage=" << (engram_cpu_offload ? "CPU" : "MUSA")
                << " aot=" << (engram_aot_path_.empty() ? "off" : "on");
      engram_tables_[index] =
          std::make_unique<layer::DeepseekV41EngramEmbedding>(
              std::move(local_w),
              std::move(local_s),
              first,
              head_start,
              local_heads,
              engram_group,
              engram_aot_path_);
    }
  }

  std::pair<torch::Tensor, torch::Tensor> rope_tables() const {
    const int64_t dim = args_.qk_rope_head_dim();
    CHECK_GT(dim, 0);
    CHECK_EQ(dim % 2, 0);
    CHECK_GT(args_.max_position_embeddings(), 0);
    const int64_t rope_cap =
        util::get_int_env("XLLM_DSV41_ROPE_MAX_POS", 163840);
    const int64_t max_pos =
        (rope_cap > 0)
            ? std::min<int64_t>(args_.max_position_embeddings(), rope_cap)
            : args_.max_position_embeddings();
    CHECK_GT(max_pos, 0);
    LOG_FIRST_N(INFO, 1) << "V41_ROPE_TABLES_ALLOC max_pos=" << max_pos
                         << " model_max_pos=" << args_.max_position_embeddings();
    const auto cpu =
        torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32);
    const torch::Tensor positions = torch::arange(max_pos, cpu);
    const torch::Tensor powers = torch::arange(0, dim, 2, cpu) / dim;
    const torch::Tensor plain = torch::outer(
        positions, torch::pow(args_.rope_theta(), powers).reciprocal());
    const torch::Tensor frequency =
        layer::rotary::compute_yarn_inv_freq(
            args_.rope_scaling_factor(),
            /*extrapolation_factor=*/1,
            args_.beta_fast(),
            args_.beta_slow(),
            dim,
            args_.compress_rope_theta(),
            args_.rope_scaling_original_max_position_embeddings());
    const torch::Tensor compressed = torch::outer(positions, frequency);
    return {torch::cat({plain.cos(), plain.sin()}, -1).to(device()),
            torch::cat({compressed.cos(), compressed.sin()}, -1).to(device())};
  }

  ModelArgs args_;
  torch::TensorOptions options_;
  ParallelArgs parallel_args_;
  // Framework-owned groups live through the model worker.
  ProcessGroup* tp_group_;
  ProcessGroup* ep_group_;
  ProcessGroup* dp_group_;
  bool decode_ep_custom_allreduce_ = false;
  bool verify_custom_allreduce_ = false;
  bool decode_ffn_tail_graph_ = false;
  bool decode_ffn_graph_fused_inputs_ = false;
  bool shared_expert_tp_reduce_ = false;
  bool bounded_replay_ = false;
  bool skip_intermediate_ced_ = false;
  int64_t prefill_row_limit_ = layer::kDeepseekV41PrefillTileRows;
  bool gate_cache_fp32_weight_ = false;
  bool batched_decode_ = false;
  std::string bmm_path_;
  std::string w4a8_path_;
  std::string fp4_mate_dir_;
  std::string fp4_m32_so_path_;
  bool expert_format_explicit_ = false;
  std::string dense_prequant_path_;
  std::string mhc_path_;
  std::string mhc_dot_sinkhorn_path_;
  std::string sparse_path_;
  std::string indexer_aot_path_;
  std::string engram_aot_path_;
  std::string engram_hash_aot_path_;
  layer::DeepseekV41ExpertFormat expert_format_ =
      layer::DeepseekV41ExpertFormat::ORIGINAL_FP4;
  int64_t ratio1_group_ = -1;
  int64_t ratio2_group_ = -1;
  std::vector<int64_t> engram_indices_;
  std::vector<std::unique_ptr<layer::DeepseekV41EngramEmbedding>>
      engram_tables_;
  std::unique_ptr<layer::DeepseekV41EngramHash> engram_hash_;
  torch::Tensor history_swa_;
  bool native_dspark_ = false;
  bool selective_spec_commit_ = false;
  bool fused_spec_snapshot_ = false;
  bool replaying_ = false;
  std::unordered_map<std::string, std::unique_ptr<PendingVerification>>
      pending_verifications_;
  uint64_t verify_step_counter_ = 0;
  std::unique_ptr<AuxHiddenCapture> auxiliary_;
  std::unique_ptr<layer::DeepseekV41TextModel> model_;
  bool static_decode_ = false;
  bool decode_3072_bucket_ = false;
  bool decode_21504_bucket_ = false;
  bool decode_41216_bucket_ = false;
  bool decode_long_buckets_ = false;
  bool full_decode_graph_ = false;
  bool replicated_attention_ = false;
  bool owner_attention_ = false;
  bool owner_gather_outside_graph_ = false;
  bool gather_bf16_bits_ = false;
  bool direct_rope_table_ = false;
  std::shared_ptr<layer::DeepseekV41DeepEpLlRuntime> deep_ep_ll_;
  // Graphs retain weight/cache pointers; destroy before model and Engram
  // assets.
  torch::Tensor last_decode_local_logits_;
  const void* last_decode_hidden_ptr_ = nullptr;
  std::unique_ptr<layer::DeepseekV41DecodeGraph> decode_graph_;
};

inline const bool kDeepseekV41NativeRegistered = []() {
  ModelRegistry::register_causallm_factory(
      "deepseek_v41", [](const ModelContext& context) {
        auto model = std::make_unique<DeepseekV41NativeCausalLM>(context);
        model->eval();
        return model;
      });
  return true;
}();

}  // namespace xllm
