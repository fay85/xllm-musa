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
#include <initializer_list>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/kernels/musa/deepseek_v41/deepseek_v41_attention_quant.h"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "core/layers/musa/deepseek_v41/attention_projection.h"
#include "core/layers/musa/deepseek_v41/compressor.h"
#include "core/layers/musa/deepseek_v41/indexer.h"
#include "core/layers/musa/deepseek_v41/paged_attention.h"
#include "core/layers/musa/deepseek_v41/prefill_tail.h"
#include "core/layers/musa/deepseek_v41/profile_range.h"
#include "core/layers/musa/deepseek_v41/token_cache.h"
#include "core/util/env_var.h"

namespace xllm::layer {

enum class DeepseekV41AttentionMode : int8_t { SWA, FULL, REINDEX, REUSE };

struct DeepseekV41AttentionConfig {
  DeepseekV41AttentionMode mode = DeepseekV41AttentionMode::SWA;
  int64_t layer = 0;
  int64_t source_layer = -1;
  int64_t ratio = 0;
  int64_t heads = 8;
  int64_t groups = 2;
  int64_t output_rank = 512;
  int64_t window = 128;
  int64_t index_heads = 32;
  int64_t index_dim = 128;
  int64_t index_topk = 256;
  int64_t candidate_source = 20;
  int64_t candidate_blocks = 8;
  int64_t candidate_block_size = 64;
  double epsilon = 1e-20;
  double scale = 1.0;
  bool original_fp8_activation = true;
  bool decode_cache_read_reuse = false;
  bool prefill_cache_read_reuse = false;
  bool prefill_fused_swa_commit = false;
  bool prefill_wide_swa_commit = false;
  bool short_context_indexer = false;
  bool decode_fused_swa_read = false;
  bool verify_fused_swa_read = false;
  bool decode_packed_qkv = false;
  bool direct_rope_table = false;
  bool prefill_direct_rope_table = false;
  bool prefill_sliced_rope = false;
  bool prefill_query_only = false;
  bool prefill_context_kv_partition = false;
  bool prefill_compressor_projection_partition = false;
  bool verify_skinny_projection = false;
  bool draft_small_commit = false;
  std::string sparse_library_path;
  std::string decode_h8_sparse_library_path;
  std::string indexer_score_directory;
  int64_t indexer_max_select_width = 8192;
  std::string dense_prequant_directory;
};

struct DeepseekV41AttentionWeights {
  std::vector<torch::Tensor> projection;
  std::vector<torch::Tensor> projection_fp8_scales;
  torch::Tensor sink;
  torch::Tensor compressor_kv;
  torch::Tensor compressor_norm;
  std::optional<torch::Tensor> compressor_gate;
  std::vector<torch::Tensor> indexer;
};

struct DeepseekV41AttentionCache {
  torch::Tensor swa;
  torch::Tensor key;
  torch::Tensor index;
  std::optional<torch::Tensor> compressor_kv_state;
  std::optional<torch::Tensor> compressor_score_state;
};

// Per-forward visibility-plan cache entry (XLLM_DSV41_INDEXER_PLAN_DECODE):
// caches floor_divide(positions + 1, ratio) and its clamp(0, committed) int32
// view keyed on positions tensor identity + ratio across full-attention layers.
struct DeepseekV41PlanEntry {
  const void* ptr = nullptr;
  int64_t numel = 0;
  int64_t dtype = -1;
  int64_t ratio = 0;
  torch::Tensor visible;
  int64_t i32_committed = -1;
  torch::Tensor visible_i32;
};

// Only the CausalLM forward owns this rolling cross-layer handoff. Construct
// a new object for each forward, never retain candidate masks across requests.
// Persistent caches are scheduler owned and are published as tensor handles.
struct DeepseekV41AttentionRuntime {
  // Nonzero only for fixed-capacity C1 decode. Real visibility is positions+1.
  int64_t decode_capacity = 0;
  // Nonzero only inside LatePrefillGraph(M=128) L21..L39 capture/replay.
  int64_t late_graph_capacity = 0;
  torch::Tensor late128_kv_buf;
  torch::Tensor late128_picks_buf;
  int64_t late128_picks_layer = -1;
  int64_t swa_replay_start = 0;
  int64_t source_layer = -1;
  int64_t ratio = 0;
  torch::Tensor key;
  torch::Tensor key_table;
  torch::Tensor index;
  torch::Tensor index_table;
  std::optional<DeepseekV41TokenCacheReadView> key_read;
  std::optional<DeepseekV41TokenCacheReadView> index_read;
  int64_t materialized_committed = -1;
  int64_t source_kv_layer = -1;
  int64_t topk_layer = -1;
  torch::Tensor topk;
  int64_t candidates_layer = -1;
  std::optional<torch::Tensor> candidates;
  // Wave 5C-OPT2/3: Packed compressed KV cache reused across REUSE layers + sharded candidates flag.
  bool candidates_tp_sharded = false;
  int64_t packed_kv_source_layer = -1;
  int64_t packed_kv_topk_layer = -1;
  int64_t packed_kv_num_reqs = 0;
  int64_t packed_kv_per_req_q = 0;
  int64_t packed_kv_rows_per_req = 0;
  torch::Tensor packed_kv_rows;
  torch::Tensor packed_kv_picks;
  torch::Tensor packed_kv_slots;
  bool packed_kv_all_fit = false;
  // Wave 5D-6 (Claude R28): per-forward cached indexer visibility plan for eager prefill!
  int64_t plan_ratio = 0;
  int64_t plan_positions_numel = 0;
  int64_t plan_positions_dtype = -1;
  const void* plan_positions_ptr = nullptr;
  torch::Tensor plan_visible;
  torch::Tensor plan_visible_i32;
  int64_t plan_i32_committed = -1;
  std::vector<DeepseekV41PlanEntry> plan_cache;
};

// Complete native C1/eager attention, including Full/Reindex/Reuse/SWA,
// compressor state, original quantization, physical caches and shared top-k.
// Returns the local output projection. The Decoder performs its TP reduction
// once; no Python model callback or CPU attention math occurs in this class.
class DeepseekV41Attention final {
 public:
  DeepseekV41Attention(DeepseekV41AttentionConfig config,
                       DeepseekV41AttentionWeights weights)
      : config_(config),
        weights_(std::move(weights)),
        projection_(std::move(weights_.projection),
                    config_.heads,
                    config_.groups,
                    config_.output_rank,
                    config_.epsilon,
                    config_.original_fp8_activation,
                    config_.decode_packed_qkv,
                    config_.verify_skinny_projection,
                    weights_.projection_fp8_scales,
                    config_.dense_prequant_directory,
                    config_.direct_rope_table,
                    config_.prefill_direct_rope_table,
                    config_.prefill_sliced_rope) {
    weights_.projection.clear();
    weights_.projection_fp8_scales.clear();
    CHECK_GE(config_.layer, 0);
    CHECK_GT(config_.window, 0);
    CHECK(weights_.sink.defined());
    CHECK_EQ(weights_.sink.scalar_type(), torch::kFloat32);
    CHECK_EQ(weights_.sink.dim(), 1);
    CHECK_EQ(weights_.sink.size(0), config_.heads);
    if (config_.mode == DeepseekV41AttentionMode::SWA) {
      CHECK_EQ(config_.ratio, 0);
      CHECK_EQ(config_.source_layer, -1);
      CHECK(weights_.indexer.empty());
      return;
    }
    CHECK(config_.ratio == 1 || config_.ratio == 2);
    CHECK_GE(config_.source_layer, 0);
    CHECK_LE(config_.source_layer, config_.layer);
    CHECK_GT(config_.index_topk, 0);
    CHECK_GT(config_.candidate_block_size, 0);
    CHECK_GT(config_.candidate_blocks, 0);
    if (config_.mode == DeepseekV41AttentionMode::FULL) {
      CHECK_EQ(config_.source_layer, config_.layer);
      CHECK_EQ(weights_.indexer.size(), 4);
      if (config_.ratio == 2 && weights_.compressor_kv.defined() &&
          weights_.compressor_gate.has_value() &&
          weights_.compressor_gate->defined()) {
        compressor_kv_gate_weight_ =
            torch::cat({weights_.compressor_kv, weights_.compressor_gate.value()},
                       0)
                .contiguous();
        // W6J-1: Checkpoint weights are natively BF16; lossless BF16 copy for MP31 Tensor Core BF16->FP32!
        compressor_kv_gate_bf16_ =
            compressor_kv_gate_weight_.to(torch::kBFloat16).contiguous();
      }
    } else {
      CHECK_LT(config_.source_layer, config_.layer);
    }
    if (config_.mode != DeepseekV41AttentionMode::REUSE) {
      indexer_ = std::make_unique<DeepseekV41Indexer>(
          weights_.indexer,
          config_.index_heads,
          config_.index_dim,
          config_.epsilon,
          config_.original_fp8_activation,
          config_.indexer_score_directory,
          config_.indexer_max_select_width);
    } else {
      CHECK(weights_.indexer.empty());
    }
  }

  void enable_tp8_decode_slice(ProcessGroup* tp_group) {
    if (tp_group == nullptr || tp_group->world_size() != 8 ||
        config_.heads != 64 || config_.groups != 8 ||
        config_.decode_h8_sparse_library_path.empty()) {
      return;
    }
    if (!util::get_bool_env("XLLM_DSV41_DECODE_TP8_SLICE", true)) {
      return;
    }
    decode_tp_group_ = tp_group;
    projection_.init_tp8_decode_slice(tp_group->rank(), tp_group->world_size());
    sink_tp8_ = weights_.sink.narrow(0, tp_group->rank() * 8, 8).contiguous();
    if (compressor_kv_gate_weight_.defined() &&
        (compressor_kv_gate_weight_.size(0) % 8) == 0) {
      const int64_t chunk = compressor_kv_gate_weight_.size(0) / 8;
      compressor_kv_gate_tp8_ =
          compressor_kv_gate_weight_.narrow(0, tp_group->rank() * chunk, chunk)
              .contiguous();
    }
    decode_h8_enabled_ = true;
    LOG_FIRST_N(INFO, 2) << "V41_DECODE_TP8_SLICE_ACTIVE layer=" << config_.layer
                         << " rank=" << tp_group->rank()
                         << " h8_so=" << config_.decode_h8_sparse_library_path;
  }

  torch::Tensor forward(const torch::Tensor& hidden,
                        const torch::Tensor& positions,
                        const torch::Tensor& rope_table,
                        const DeepseekV41AttentionCache& cache,
                        const torch::Tensor& swa_table,
                        const torch::Tensor& key_table,
                        const torch::Tensor& index_table,
                        int64_t context_length,
                        DeepseekV41AttentionRuntime& shared,
                        bool skip_tp8_allreduce = false) {
    const DeepseekV41ProfileRange range("V41/Attention");
    CHECK_GE(context_length, hidden.size(0));
    static const int64_t w6c_pf_tp8_max =
        util::get_int_env("XLLM_DSV41_W6C_PREFILL_TP8_ATTN_MAX_ROWS", 512);
    const bool use_tp8_prefill =
        decode_h8_enabled_ && shared.decode_capacity == 0 &&
        hidden.size(0) > 0 && hidden.size(0) <= w6c_pf_tp8_max;
    if ((decode_h8_enabled_ && shared.decode_capacity > 0 &&
         hidden.size(0) <= 24) ||
        use_tp8_prefill) {
      if (use_tp8_prefill) {
        LOG_FIRST_N(INFO, 2) << "V41_W6C_PREFILL_TP8_ATTN_ACTIVE layer="
                             << config_.layer << " rows=" << hidden.size(0);
      }
      auto [query, current_kv, qr] =
          projection_.prepare_tp8_decode(hidden, positions, rope_table);
      const torch::Tensor attended = attend_prepared(hidden,
                                                     positions,
                                                     rope_table,
                                                     cache,
                                                     swa_table,
                                                     key_table,
                                                     index_table,
                                                     context_length,
                                                     shared,
                                                     query,
                                                     current_kv,
                                                     qr,
                                                     /*prefill_query_offset=*/-1,
                                                     {},
                                                     {},
                                                     {},
                                                     {},
                                                     /*use_tp8_h8=*/true);
      torch::Tensor partial =
          projection_.project_output_tp8_decode(attended, positions, rope_table);
      if (skip_tp8_allreduce) {
        return partial;
      }
      if (auto reduced = musa_allreduce_tp_custom(decode_tp_group_, partial)) {
        return std::move(reduced.value());
      }
      CHECK(use_tp8_prefill)
          << "V41 TP8 decode slice requires custom TP allreduce";
      decode_tp_group_->allreduce(partial);
      return partial;
    }
    auto [query, current_kv, qr] =
        projection_.prepare(hidden,
                            positions,
                            rope_table,
                            /*static_verify=*/shared.decode_capacity > 0);
    return projection_.project_output(attend_prepared(hidden,
                                                      positions,
                                                      rope_table,
                                                      cache,
                                                      swa_table,
                                                      key_table,
                                                      index_table,
                                                      context_length,
                                                      shared,
                                                      query,
                                                      current_kv,
                                                      qr),
                                      positions,
                                      rope_table);
  }

  // Wave 5A (Claude R27 + pad_tail support): write full-row compressed KV for
  // the last source layer before switching to the 128-row tail.
  void write_tail_source_kv(const torch::Tensor& normalized,
                            const torch::Tensor& positions,
                            const torch::Tensor& rope_table,
                            const DeepseekV41AttentionCache& cache,
                            const torch::Tensor& swa_table,
                            const torch::Tensor& key_table,
                            const torch::Tensor& index_table,
                            int64_t context_length,
                            int64_t total_rows,
                            DeepseekV41AttentionRuntime& shared,
                            ProcessGroup* query_group,
                            int64_t valid_total = -1) {
    const DeepseekV41ProfileRange range("V41/CED/tail_source_kv_write");
    CHECK(config_.mode == DeepseekV41AttentionMode::FULL);
    CHECK(indexer_ != nullptr);
    CHECK_EQ(shared.decode_capacity, 0);
    const int64_t real_total = valid_total > 0 ? valid_total : total_rows;
    CHECK_GE(context_length, real_total);
    CHECK_EQ(positions.numel(), total_rows);
    const int64_t previous = context_length - real_total;
    if (normalized.size(0) != total_rows) {
      CHECK(query_group != nullptr);
      CHECK_EQ(normalized.size(0) * query_group->world_size(), total_rows);
      publish_partitioned_compressor_local(normalized,
                                           rope_table,
                                           cache,
                                           swa_table,
                                           key_table,
                                           index_table,
                                           previous,
                                           shared,
                                           *query_group,
                                           valid_total);
    } else if (config_.prefill_compressor_projection_partition &&
               query_group != nullptr &&
               total_rows >= query_group->world_size() &&
               real_total == total_rows) {
      publish_partitioned_compressor(normalized,
                                     rope_table,
                                     cache,
                                     swa_table,
                                     key_table,
                                     index_table,
                                     previous,
                                     shared,
                                     *query_group);
    } else {
      const torch::Tensor active_norm =
          real_total < total_rows ? normalized.narrow(0, 0, real_total) : normalized;
      const torch::Tensor active_pos =
          real_total < total_rows ? positions.narrow(0, 0, real_total) : positions;
      if (real_total <= kDeepseekV41PrefillTileRows) {
        publish(active_norm,
                active_pos,
                rope_table,
                cache,
                swa_table,
                key_table,
                index_table,
                previous,
                shared);
      } else {
        deepseek_v41_for_each_prefill_tile(
            real_total, [&](int64_t start, int64_t count) {
              publish(active_norm.narrow(0, start, count),
                      active_pos.narrow(0, start, count),
                      rope_table,
                      cache,
                      swa_table,
                      key_table,
                      index_table,
                      previous + start,
                      shared);
            });
      }
    }
    shared.source_kv_layer = config_.layer;
  }

  // Wave 5A-8: helper for MUSA-Graph sub-block profiling of decode TP8_SLICE.
  bool decode_h8_enabled() const { return decode_h8_enabled_; }
  ProcessGroup* decode_tp_group() const { return decode_tp_group_; }
  bool can_skip_tp8_allreduce_batched(int64_t rows, int64_t decode_capacity) const {
    static const bool batched_tp8_slice =
        util::get_bool_env("XLLM_DSV41_BATCHED_DECODE_TP8_SLICE", true);
    static const int64_t tp8_max_rows =
        util::get_int_env("XLLM_DSV41_DECODE_TP8_MAX_ROWS", 96);
    return batched_tp8_slice && decode_h8_enabled_ && decode_capacity > 0 &&
           rows > 0 && rows <= tp8_max_rows;
  }
  torch::Tensor forward_tp8_pre_ar(const torch::Tensor& hidden,
                                   const torch::Tensor& positions,
                                   const torch::Tensor& rope_table,
                                   const DeepseekV41AttentionCache& cache,
                                   const torch::Tensor& swa_table,
                                   const torch::Tensor& key_table,
                                   const torch::Tensor& index_table,
                                   int64_t context_length,
                                   DeepseekV41AttentionRuntime& shared) {
    auto [query, current_kv, qr] =
        projection_.prepare_tp8_decode(hidden, positions, rope_table);
    const torch::Tensor attended = attend_prepared(
        hidden, positions, rope_table, cache, swa_table, key_table, index_table,
        context_length, shared, query, current_kv, qr, -1, {}, {}, {}, {},
        /*use_tp8_h8=*/true);
    return projection_.project_output_tp8_decode(attended, positions, rope_table);
  }
  auto profile_prepare_tp8(const torch::Tensor& hidden,
                           const torch::Tensor& positions,
                           const torch::Tensor& rope_table) const {
    return projection_.prepare_tp8_decode(hidden, positions, rope_table);
  }
  torch::Tensor profile_attend_tp8(const torch::Tensor& hidden,
                                   const torch::Tensor& positions,
                                   const torch::Tensor& rope_table,
                                   const DeepseekV41AttentionCache& cache,
                                   const torch::Tensor& swa_table,
                                   const torch::Tensor& key_table,
                                   const torch::Tensor& index_table,
                                   int64_t context_length,
                                   DeepseekV41AttentionRuntime& shared,
                                   const torch::Tensor& query,
                                   const torch::Tensor& current_kv,
                                   const torch::Tensor& qr) {
    return attend_prepared(
        hidden, positions, rope_table, cache, swa_table, key_table, index_table,
        context_length, shared, query, current_kv, qr, -1, {}, {}, {}, {},
        /*use_tp8_h8=*/true);
  }
  void profile_l2_detail(const torch::Tensor& hidden,
                         const torch::Tensor& positions,
                         const torch::Tensor& rope_table,
                         const DeepseekV41AttentionCache& cache,
                         const torch::Tensor& swa_table,
                         const torch::Tensor& key_table,
                         const torch::Tensor& index_table,
                         int64_t context_length,
                         DeepseekV41AttentionRuntime& shared,
                         const torch::Tensor& qr) {
    if (!indexer_ || config_.mode != DeepseekV41AttentionMode::FULL) return;
    const auto stream = c10::musa::getCurrentMUSAStream(hidden.device().index());
    auto time_fn = [&](auto&& fn) -> double {
      fn();
      stream.synchronize();
      musaEvent_t e0, e1;
      musaEventCreate(&e0);
      musaEventCreate(&e1);
      constexpr int kIters = 10;
      musaEventRecord(e0, stream.stream());
      for (int i = 0; i < kIters; ++i) fn();
      musaEventRecord(e1, stream.stream());
      musaEventSynchronize(e1);
      float ms = 0.0f;
      musaEventElapsedTime(&ms, e0, e1);
      musaEventDestroy(e0);
      musaEventDestroy(e1);
      return static_cast<double>(ms) / kIters * 1000.0;
    };
    const int64_t committed =
        (shared.decode_capacity > 0 ? shared.decode_capacity : context_length) / config_.ratio;
    const torch::Tensor dyn_vis =
        torch::floor_divide(positions.narrow(0, positions.numel() - 1, 1) + 1, config_.ratio);
    const double us_pub = time_fn([&]() {
      DeepseekV41AttentionRuntime tmp = shared;
      tmp.source_kv_layer = -1;
      publish(hidden, positions, rope_table, cache, swa_table, key_table, index_table,
              context_length - hidden.size(0), tmp);
    });
    const double us_mat = time_fn([&]() {
      (void)DeepseekV41TokenCache(cache.index).gather_visible(index_table, dyn_vis, committed);
    });
    torch::Tensor keys = DeepseekV41TokenCache(cache.index).gather_visible(index_table, dyn_vis, committed);
    const torch::Tensor pos1 = positions.narrow(0, 0, 1);
    const torch::Tensor vis1 = torch::floor_divide(pos1 + 1, config_.ratio);
    const double us_pq1 = time_fn([&]() {
      (void)indexer_->prepare_query(hidden.narrow(0, 0, 1), qr.narrow(0, 0, 1), pos1, rope_table);
    });
    auto [iq1, hw1] = indexer_->prepare_query(hidden.narrow(0, 0, 1), qr.narrow(0, 0, 1), pos1, rope_table);
    const double us_sc1 = time_fn([&]() {
      static const bool paged_q1_p =
          util::get_bool_env("XLLM_DSV41_PAGED_INDEXER_SCORE_Q1", true);
      if (paged_q1_p) {
        (void)kernel::musa::v13_indexer_score_paged_q1_bf16(
            iq1, cache.index, index_table, hw1, pos1, committed, config_.ratio);
      } else {
        (void)indexer_->score(iq1, keys, hw1, pos1, committed, config_.ratio);
      }
    });
    torch::Tensor sc1 = indexer_->score(iq1, keys, hw1, pos1, committed, config_.ratio);
    const double us_cand1 = time_fn([&]() {
      (void)indexer_->candidates(sc1, vis1, config_.candidate_blocks, config_.candidate_block_size);
    });
    const double us_sel1 = time_fn([&]() {
      (void)indexer_->select(sc1, vis1, config_.index_topk, std::nullopt);
    });
    torch::Tensor tk1 = indexer_->select(sc1, vis1, config_.index_topk, std::nullopt).contiguous();
    double us_ag = 0.0;
    if (decode_tp_group_ != nullptr) {
      us_ag = time_fn([&]() { (void)musa_allgather_custom(decode_tp_group_, tk1); });
    }
    if (decode_tp_group_ == nullptr || decode_tp_group_->rank() == 0) {
      LOG(INFO) << "V41_L2_DETAIL kv=" << context_length << " committed=" << committed
                << " | publish_us=" << us_pub
                << " mat_idx_us=" << us_mat
                << " prep_q1_us=" << us_pq1
                << " score1_us=" << us_sc1
                << " cand1_us=" << us_cand1
                << " select1_us=" << us_sel1
                << " ag_topk_us=" << us_ag;
    }
  }

  torch::Tensor profile_out_proj_tp8(const torch::Tensor& attended,
                                     const torch::Tensor& positions,
                                     const torch::Tensor& rope_table) const {
    return projection_.project_output_tp8_decode(attended, positions, rope_table);
  }

  bool can_skip_normalized_allgather(int64_t total_rows,
                                     const ProcessGroup* context_group) const {
    if (context_group == nullptr || !config_.prefill_context_kv_partition) {
      return false;
    }
    const int64_t world = context_group->world_size();
    if (world <= 1 || total_rows <= 6 || total_rows % world != 0 ||
        total_rows > kDeepseekV41PrefillMaxRows) {
      return false;
    }
    if (config_.mode == DeepseekV41AttentionMode::FULL &&
        !config_.prefill_compressor_projection_partition) {
      return false;
    }
    return true;
  }


  // TP8-H8 + SP8 Partitioned Prefill:
  // Accepts rank-local normalized rows [T/world, 5120]. Runs q_a, kv,
  // compressor, and indexer/topk in 8x SP8 on T/world rows, gathers compact
  // latents/topk, executes H8 attention (8 heads/GPU) across T rows, and
  // ReduceScatters partial [T, 5120] back to [T/world, 5120].
  torch::Tensor forward_query_partition_local_tp8(
      const torch::Tensor& local_hidden,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      int64_t context_length,
      DeepseekV41AttentionRuntime& shared,
      int64_t rank,
      int64_t world,
      ProcessGroup* tp_group) {
    const DeepseekV41ProfileRange range("V41/Attention/query_partition_tp8");
    CHECK(tp_group != nullptr);
    CHECK_GT(world, 1);
    CHECK_EQ(tp_group->rank(), rank);
    CHECK_EQ(tp_group->world_size(), world);
    const int64_t count = local_hidden.size(0);
    const int64_t total = count * world;
    CHECK_EQ(positions.numel(), total);
    CHECK_GT(total, 6);
    CHECK_LE(total, kDeepseekV41PrefillMaxRows);
    CHECK_EQ(shared.decode_capacity, 0);
    const int64_t offset = rank * count;
    const torch::Tensor local_positions = positions.narrow(0, offset, count);

    // 1) SP8 q_a and context_kv on count = T/8 rows, then AllGather compact latents.
    torch::Tensor qr_local;
    torch::Tensor kv_local;
    {
      const DeepseekV41ProfileRange proj_range("V41/Attention/tp8_sp_qa_kv");
      qr_local = projection_.prepare_qa_local(local_hidden);
      kv_local = projection_.prepare_context_kv(local_hidden, local_positions, rope_table);
    }
    torch::Tensor qr_full;
    torch::Tensor full_kv;
    {
      const DeepseekV41ProfileRange ag_range("V41/Attention/tp8_sp_qa_kv_ag");
      static const bool w9_pf_ipc =
          util::get_bool_env("XLLM_DSV41_W9_PREFILL_IPC_ATTN", false);
      static const bool w9x_fuse_qakv_ag =
          util::get_bool_env("XLLM_DSV41_W9X_FUSE_PF_QAKV_AG", false);
      torch::Tensor qr_c = qr_local.contiguous();
      torch::Tensor kv_c = kv_local.contiguous();
      static const bool mk_pf_mccl_fuse_qakv_ag =
          util::get_bool_env("XLLM_DSV41_MK_PF_MCCL_FUSE_QAKV_AG", true);
      if (w9x_fuse_qakv_ag &&
          qr_c.size(0) == kv_c.size(0) &&
          qr_c.scalar_type() == torch::kBFloat16 &&
          kv_c.scalar_type() == torch::kBFloat16 &&
          (qr_c.size(1) % 8) == 0 && (kv_c.size(1) % 8) == 0) {
        torch::Tensor qk_cat = torch::cat({qr_c, kv_c}, 1).contiguous();
        if (w9_pf_ipc &&
            static_cast<int64_t>(qr_c.nbytes() + kv_c.nbytes()) <= 1572864) {
          if (auto cag = musa_allgather_custom(tp_group, qk_cat)) {
            torch::Tensor all_qk = cag->reshape({total, qk_cat.size(1)});
            std::tie(qr_full, full_kv) =
                kernel::musa::v13_w9x_split_2cols_bf16(all_qk, qr_c.size(1));
          }
        }
        if (!qr_full.defined()) {
          torch::Tensor all_qk =
              tp_group->allgather_base_sync(qk_cat)
                  .reshape({total, qk_cat.size(1)});
          std::tie(qr_full, full_kv) =
              kernel::musa::v13_w9x_split_2cols_bf16(all_qk, qr_c.size(1));
          LOG_FIRST_N(INFO, 2)
              << "V41_W5P_FUSED_MCCL_QAKV_AG_ACTIVE layer=" << config_.layer
              << " total=" << total << " cols=" << qk_cat.size(1);
        }
      }
      if (!qr_full.defined() && !full_kv.defined() && !w9_pf_ipc &&
          mk_pf_mccl_fuse_qakv_ag &&
          qr_c.scalar_type() == torch::kBFloat16 &&
          kv_c.scalar_type() == torch::kBFloat16 &&
          (qr_c.size(1) % 8) == 0 && (kv_c.size(1) % 8) == 0) {
        torch::Tensor qk_cat = torch::cat({qr_c, kv_c}, 1).contiguous();
        torch::Tensor all_qk =
            tp_group->allgather_base_sync(qk_cat).reshape({total, qk_cat.size(1)});
        std::tie(qr_full, full_kv) =
            kernel::musa::v13_w9x_split_2cols_bf16(all_qk, qr_c.size(1));
        LOG_FIRST_N(INFO, 2) << "V41_MK_PF_MCCL_FUSE_QAKV_AG_ACTIVE total=" << total
                             << " cols=" << qk_cat.size(1);
      }
      if (!qr_full.defined()) {
        if (w9_pf_ipc && static_cast<int64_t>(qr_c.nbytes()) <= 1572864) {
          if (auto cag = musa_allgather_custom(tp_group, qr_c)) {
            qr_full = cag->reshape({total, qr_c.size(1)});
          }
        }
        if (!qr_full.defined()) {
          qr_full = tp_group->allgather_base_sync(qr_c)
                        .reshape({total, qr_c.size(1)});
        }
      }
      if (!full_kv.defined()) {
        if (w9_pf_ipc && static_cast<int64_t>(kv_c.nbytes()) <= 1572864) {
          if (auto cag = musa_allgather_custom(tp_group, kv_c)) {
            full_kv = cag->reshape({total, kv_c.size(1)});
          }
        }
        if (!full_kv.defined()) {
          full_kv = tp_group->allgather_base_sync(kv_c)
                        .reshape({total, kv_c.size(1)});
        }
      }
    }

    // 2) SP8 compressor publish on FULL source layers (reuses existing exact code).
    if (config_.mode == DeepseekV41AttentionMode::FULL) {
      const int64_t previous = context_length - total;
      publish_partitioned_compressor_local(local_hidden,
                                           rope_table,
                                           cache,
                                           swa_table,
                                           key_table,
                                           index_table,
                                           previous,
                                           shared,
                                           *tp_group);
    }

    // 3) SP8 Indexer + Top-K on count = T/8 query rows -> AllGather topk [T, index_topk].
    std::optional<torch::Tensor> compressed;
    std::optional<torch::Tensor> picks;
    if (config_.mode != DeepseekV41AttentionMode::SWA) {
      CHECK_EQ(shared.source_layer, config_.source_layer);
      CHECK_EQ(shared.ratio, config_.ratio);
      const int64_t committed = context_length / config_.ratio;
      const bool reuse_read =
          config_.prefill_cache_read_reuse && shared.key.defined() &&
          shared.key_table.defined();
      if (reuse_read) {
        if (!shared.key_read.has_value() ||
            shared.materialized_committed != committed) {
          shared.key_read.emplace(
              shared.key, shared.key_table, committed, committed);
          shared.index_read.emplace(
              shared.index, shared.index_table, committed, committed);
          shared.materialized_committed = committed;
        }
      }
      if (indexer_) {
        const DeepseekV41ProfileRange idx_range("V41/Attention/tp8_sp_indexer");
        auto [index_query, head_weights] = indexer_->prepare_query(
            local_hidden, qr_local, local_positions, rope_table);
        std::optional<torch::Tensor> pool;
        if (config_.layer > config_.candidate_source &&
            config_.candidate_source >= 0) {
          CHECK_EQ(shared.candidates_layer, config_.candidate_source);
          CHECK(shared.candidates.has_value());
          pool = shared.candidates;
        }
        static const bool w8k_sqmma_pf =
            util::get_bool_env("XLLM_DSV41_W8K_SQMMA_IDX_PREFILL", false);
        torch::Tensor scores;
        bool pf_bf16_scores = false;
        if (w8k_sqmma_pf && shared.index.defined() && shared.index_table.defined()) {
          const torch::Tensor cand_t = pool.has_value() ? *pool : torch::Tensor{};
          scores = kernel::musa::deepseek_v41_sqmma_indexer_score_paged(
              index_query, shared.index, shared.index_table, head_weights,
              local_positions, committed, config_.ratio, cand_t, /*num_reqs=*/1);
          pf_bf16_scores = scores.defined();
        }
        const torch::Tensor visible =
            torch::floor_divide(local_positions + 1, config_.ratio);
        torch::Tensor local_topk;
        if (!scores.defined()) {
          const torch::Tensor keys =
              reuse_read ? shared.index_read->materialize()
                         : DeepseekV41TokenCache(shared.index)
                               .gather(shared.index_table, committed, committed);
          const bool emit_cand = (config_.layer == config_.candidate_source);
          local_topk = score_candidates_select_tiled(
              index_query,
              keys,
              head_weights,
              local_positions,
              visible,
              torch::Tensor{},
              committed,
              emit_cand,
              pool,
              emit_cand ? &shared.candidates : nullptr,
              pf_bf16_scores);
          if (emit_cand) {
            shared.candidates_layer = config_.layer;
          }
        } else {
          if (config_.layer == config_.candidate_source) {
            shared.candidates = indexer_->candidates(scores,
                                                     visible,
                                                     config_.candidate_blocks,
                                                     config_.candidate_block_size);
            shared.candidates_layer = config_.layer;
          }
          local_topk =
              indexer_->select(scores, visible, config_.index_topk, pool, 0, pf_bf16_scores);
        }
        const int64_t pad = config_.index_topk - local_topk.size(1);
        CHECK_GE(pad, 0);
        if (pad > 0) {
          local_topk = torch::cat(
              {local_topk,
               torch::full({count, pad}, -1, local_topk.options())},
              -1);
        }
        torch::Tensor lt_c = local_topk.contiguous();
        static const bool w8k_pf_topk_ipc =
            util::get_bool_env("XLLM_DSV41_W8K_PF_TOPK_IPC_AG", false);
        static const int64_t w8k_pf_topk_ipc_max =
            util::get_int_env("XLLM_DSV41_W8K_PF_TOPK_IPC_MAX_BYTES", 2097152);
        static const bool w9x_pf_topk_u16 =
            util::get_bool_env("XLLM_DSV41_W9X_TOPK_U16_AG", true);
        static const bool w10b_fused_topk_u16_pf =
            util::get_bool_env("XLLM_DSV41_W10B_FUSED_TOPK_U16_AG", true);
        if (w8k_pf_topk_ipc && w9x_pf_topk_u16 && committed <= 65534 &&
            lt_c.scalar_type() == torch::kInt32 && (lt_c.numel() % 4) == 0 &&
            static_cast<int64_t>(lt_c.numel() * 2) <= w8k_pf_topk_ipc_max) {
          if (w10b_fused_topk_u16_pf && (lt_c.numel() % 8) == 0) {
            if (auto cag = musa_allgather_topk_u16_custom(tp_group, lt_c)) {
              shared.topk = cag->reshape({total, config_.index_topk});
              LOG_FIRST_N(INFO, 2) << "V41_W10B_FUSED_PF_TOPK_U16_AG_ACTIVE layer=" << config_.layer
                                   << " numel=" << lt_c.numel();
            }
          }
          if (!shared.topk.defined() || shared.topk.size(0) != total) {
            torch::Tensor u16 = kernel::musa::v13_w9x_pack_i32_to_u16(lt_c);
            if (auto cag = musa_allgather_custom(tp_group, u16)) {
              shared.topk = kernel::musa::v13_w9x_unpack_u16_to_i32(
                  cag->reshape({total, config_.index_topk}));
            }
          }
        }
        if ((!shared.topk.defined() || shared.topk.size(0) != total) &&
            w8k_pf_topk_ipc && static_cast<int64_t>(lt_c.nbytes()) <= w8k_pf_topk_ipc_max) {
          if (auto cag = musa_allgather_custom(tp_group, lt_c)) {
            shared.topk = cag->reshape({total, config_.index_topk});
          }
        }
        if (!shared.topk.defined() || shared.topk.size(0) != total) {
          static const bool w5p_mccl_topk_u16 =
              util::get_bool_env("XLLM_DSV41_W5P_MCCL_TOPK_U16_AG", true);
          if (w5p_mccl_topk_u16 && w9x_pf_topk_u16 && committed <= 65534 &&
              lt_c.scalar_type() == torch::kInt32 && (lt_c.numel() % 4) == 0) {
            torch::Tensor u16 =
                kernel::musa::v13_w9x_pack_i32_to_u16(lt_c).contiguous();
            // MCCL does not map at::kShort (kInt16); transport raw bytes as
            // kUInt8 (mcclUint8) and reinterpret back to kInt16 bit-identically.
            torch::Tensor all_u16 =
                tp_group->allgather_base_sync(u16.view(torch::kUInt8))
                    .contiguous()
                    .view(torch::kInt16)
                    .reshape({total, config_.index_topk});
            shared.topk = kernel::musa::v13_w9x_unpack_u16_to_i32(all_u16);
            LOG_FIRST_N(INFO, 2)
                << "V41_W5P_MCCL_TOPK_U16_AG_ACTIVE layer=" << config_.layer
                << " total=" << total << " committed=" << committed;
          } else {
            shared.topk = tp_group->allgather_base_sync(lt_c)
                              .reshape({total, config_.index_topk});
          }
        }
        shared.topk_layer = config_.layer;
      } else {
        CHECK_GE(shared.topk_layer, config_.source_layer);
        CHECK_LT(shared.topk_layer, config_.layer);
        CHECK(shared.topk.defined());
      }
      CHECK_EQ(shared.topk.size(0), total);
      compressed = reuse_read
                       ? shared.key_read->materialize()
                       : DeepseekV41TokenCache(shared.key)
                             .gather(shared.key_table, committed, committed);
      const int64_t padding = config_.index_topk - shared.topk.size(1);
      CHECK_GE(padding, 0);
      picks = padding == 0
                  ? shared.topk
                  : torch::cat(
                        {shared.topk,
                         torch::full({total, padding}, -1, shared.topk.options())},
                        -1);
    }

    // 4) TP8-H8 Attention (8 heads/GPU across all T queries).
    torch::Tensor query_h8;
    {
      const DeepseekV41ProfileRange qb_range("V41/Attention/tp8_h8_qb");
      query_h8 = projection_.project_query_from_qa(qr_full, positions, rope_table);
    }
    const torch::Tensor attended =
        DeepseekV41PagedAttention(cache.swa,
                                  config_.window,
                                  config_.scale,
                                  config_.sparse_library_path,
                                  /*single_token_scatter=*/true,
                                  config_.decode_fused_swa_read,
                                  config_.verify_fused_swa_read,
                                  config_.prefill_fused_swa_commit,
                                  config_.prefill_wide_swa_commit)
            .forward_with_window_floor(query_h8,
                                       full_kv,
                                       swa_table,
                                       context_length,
                                       weights_.sink,
                                       compressed,
                                       picks,
                                       positions,
                                       shared.swa_replay_start,
                                       /*static_verify=*/false,
                                       /*prefill_query_offset=*/0);
    torch::Tensor partial_out;
    {
      const DeepseekV41ProfileRange out_range("V41/Attention/tp8_h8_out");
      partial_out = projection_.project_output(attended, positions, rope_table);
    }
    // 5) ReduceScatter partial [T, 5120] -> local [T/8, 5120].
    const DeepseekV41ProfileRange rs_range("V41/Attention/tp8_out_rs");
    static const bool w9_pf_ipc_rs =
        util::get_bool_env("XLLM_DSV41_W9_PREFILL_IPC_ATTN", false);
    static const int64_t w9_pf_rs_max =
        util::get_int_env("XLLM_DSV41_W6S_PREFILL_IPC_RS_MAX_BYTES", 0);
    torch::Tensor po_c = partial_out.contiguous();
    if (w9_pf_ipc_rs && static_cast<int64_t>(po_c.nbytes()) <= w9_pf_rs_max) {
      if (auto crs = musa_reduce_scatter_custom(tp_group, po_c)) {
        return std::move(*crs);
      }
    }
    torch::Tensor local_out =
        torch::empty({count, po_c.size(1)}, po_c.options());
    tp_group->reduce_scatter(po_c, local_out);
    return local_out;
  }

  // Zero-normalized-AllGather Query-only Prefill partition: accepts rank-local
  // normalized rows [total/world, H], reuses local wkv for context_kv AG, and
  // computes rank-local compressor projections without 1536 zero-padding.
  torch::Tensor forward_query_partition_local(
      const torch::Tensor& local_hidden,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      int64_t context_length,
      DeepseekV41AttentionRuntime& shared,
      int64_t rank,
      int64_t world,
      ProcessGroup* context_group,
      int64_t valid_total = -1) {
    const DeepseekV41ProfileRange range("V41/Attention/query_partition_local");
    CHECK(context_group != nullptr);
    CHECK_GT(world, 1);
    CHECK_EQ(context_group->rank(), rank);
    CHECK_EQ(context_group->world_size(), world);
    const int64_t count = local_hidden.size(0);
    const int64_t total = count * world;
    const int64_t real_total = valid_total > 0 ? valid_total : total;
    CHECK_LE(real_total, total);
    CHECK_EQ(positions.numel(), total);
    CHECK_GT(total, 6);
    CHECK_LE(total, kDeepseekV41PrefillMaxRows);
    CHECK_EQ(shared.decode_capacity, 0);
    CHECK(can_skip_normalized_allgather(total, context_group));
    const int64_t offset = rank * count;
    const torch::Tensor local_positions = positions.narrow(0, offset, count);
    torch::Tensor query;
    torch::Tensor qr;
    torch::Tensor unused_kv;
    torch::Tensor full_kv;
    torch::Tensor prepacked_swa_rows;
    torch::Tensor ov_pre_iq;
    torch::Tensor ov_pre_hw;
    static const bool mk_pf_overlap_kv_ag =
        util::get_bool_env("XLLM_DSV41_MK_PF_OVERLAP_KV_AG", true);
    if (mk_pf_overlap_kv_ag && projection_.has_local_qkv_fp8() &&
        local_hidden.size(0) >= 32 &&
        rope_table.scalar_type() == torch::kFloat32 && rope_table.size(1) <= 64) {
      const DeepseekV41ProfileRange query_range(
          "V41/Attention/local_projection_overlap_kv_ag");
      std::tie(qr, unused_kv) = projection_.prepare_local_qr_key_fp8(
          local_hidden, local_positions, rope_table);
      torch::Tensor kv_c = unused_kv.contiguous();
      static const bool mk_pf_swa_zero_cat =
          util::get_bool_env("XLLM_DSV41_MK_PF_SWA_ZERO_CAT", true);
      const int64_t pf_prev = context_length - real_total;
      const bool do_swa_zero_cat =
          mk_pf_swa_zero_cat && config_.mode == DeepseekV41AttentionMode::SWA &&
          pf_prev > 0 && config_.window > 0 &&
          cache.swa.scalar_type() == torch::kBFloat16 &&
          kv_c.scalar_type() == torch::kBFloat16;
      torch::Tensor swa_prepack_buf;
      torch::Tensor ag_kv_out;
      if (do_swa_zero_cat) {
        swa_prepack_buf = torch::empty(
            {config_.window + world * count, kv_c.size(1)}, kv_c.options());
        ag_kv_out = swa_prepack_buf.narrow(0, config_.window, world * count)
                        .view({world, count, kv_c.size(1)});
      } else {
        ag_kv_out = torch::empty(
            {world, kv_c.size(0), kv_c.size(1)}, kv_c.options());
      }
      auto ag_kv_work = context_group->allgather_base_async(kv_c, ag_kv_out);
      query = projection_.project_query_from_qa(qr, local_positions, rope_table);
      if (do_swa_zero_cat) {
        kernel::musa::v13_paged_ring_read_into(
            cache.swa, swa_table, pf_prev, config_.window,
            swa_prepack_buf.narrow(0, 0, config_.window));
      }
      // Wave 7.3: Overlap local compressor projection + rope_fp4_quant behind ag_kv_work on Early FULL layers!
      static const bool mk_pf_overlap_comp_prep =
          util::get_bool_env("XLLM_DSV41_MK_PF_OVERLAP_COMP_PREP", true);
      torch::Tensor ov_local_idx;
      torch::Tensor ov_local_fp4;
      torch::Tensor ov_tail_f32;
      bool ov_comp_ready = false;
      static const bool mk_local_pub_padded =
          util::get_bool_env("XLLM_DSV41_MK_LOCAL_PUB_PADDED", true);
      if (mk_pf_overlap_comp_prep &&
          config_.mode == DeepseekV41AttentionMode::FULL &&
          shared.source_kv_layer != config_.layer &&
          indexer_ != nullptr &&
          util::get_bool_env("XLLM_DSV41_LOCAL_COMPRESSOR_PUBLISH", true)) {
        const int64_t previous = context_length - real_total;
        const bool paired = (config_.ratio == 2);
        const bool pad_ok =
            (real_total == total) ||
            (mk_local_pub_padded && real_total > 0 && real_total < total &&
             (total - real_total) < count &&
             (previous + total) <= rope_table.size(0));
        if (pad_ok && (!paired || ((previous % 2 == 0) && (count % 2 == 0)))) {
          auto compressor = make_compressor(cache);
          const int64_t channels = weights_.compressor_kv.size(0);
          torch::Tensor comp_loc;
          static const bool w6j_pf_bf16_comp_ov =
              util::get_bool_env("XLLM_DSV41_W6J_BF16_F32_COMPRESSOR", true);
          if (!paired) {
            comp_loc = torch::linear(local_hidden, weights_.compressor_kv);
          } else if (w6j_pf_bf16_comp_ov && compressor_kv_gate_bf16_.defined() &&
                     local_hidden.scalar_type() == torch::kBFloat16) {
            {
              kernel::musa::TvmffiStreamGuard stream_guard(local_hidden.device());
              comp_loc = kernel::musa::deepseek_v4_gate_bf16_fp32(
                  local_hidden, compressor_kv_gate_bf16_, std::nullopt);
            }
            if (!comp_loc.defined()) {
              comp_loc = torch::linear(local_hidden.to(torch::kFloat32),
                                       compressor_kv_gate_weight_);
            }
          } else if (compressor_kv_gate_weight_.defined()) {
            comp_loc = torch::linear(local_hidden.to(torch::kFloat32),
                                     compressor_kv_gate_weight_);
          } else {
            auto [values, scores] = compressor.project_prefill(local_hidden);
            comp_loc = torch::cat({values, scores}, 1);
          }
          const int64_t local_start = previous + rank * count;
          const auto local_values = comp_loc.narrow(1, 0, channels).contiguous();
          const auto local_scores =
              paired ? comp_loc.narrow(1, channels, channels).contiguous()
                     : torch::Tensor{};
          if (paired && ((real_total & 1) == 1)) {
            if (rank == world - 1) {
              const int64_t loc_tail = (real_total - 1) - (world - 1) * count;
              ov_tail_f32 = torch::cat(
                  {local_values.narrow(0, loc_tail, 1),
                   local_scores.narrow(0, loc_tail, 1)},
                  0).contiguous();
            } else {
              ov_tail_f32 = torch::zeros({2, channels}, local_values.options());
            }
          }
          auto [local_latent, local_starts] = compressor.forward_projected_only(
              local_values, local_scores, local_start, swa_table);
          ov_local_idx = indexer_->prepare_key(local_latent, local_starts, rope_table);
          ov_local_fp4 = kernel::musa::deepseek_v41_rope_fp4_quant(
              local_latent.contiguous(), local_starts, rope_table,
              /*group_size=*/16, /*e4m3_scale=*/true);
          ov_comp_ready = true;
          LOG_FIRST_N(INFO, 4) << "V41_MK_PF_OVERLAP_COMP_PREP_ACTIVE layer="
                               << config_.layer << " local=" << count
                               << " real_total=" << real_total
                               << " total=" << total
                               << " odd_tail=" << ov_tail_f32.defined();
        }
      }
      ag_kv_work->wait();
      if (do_swa_zero_cat) {
        full_kv = swa_prepack_buf.narrow(0, config_.window, real_total);
        prepacked_swa_rows = swa_prepack_buf.narrow(0, 0, config_.window + real_total);
        LOG_FIRST_N(INFO, 2) << "V41_MK_PF_SWA_ZERO_CAT_ACTIVE layer=" << config_.layer
                             << " prev=" << pf_prev << " total=" << real_total;
      } else {
        full_kv = ag_kv_out.reshape({world * count, kv_c.size(1)});
        if (real_total < total) {
          full_kv = full_kv.narrow(0, 0, real_total);
        }
      }
      if (ov_comp_ready) {
        const int64_t previous = context_length - real_total;
        torch::Tensor li_c = ov_local_idx.contiguous();
        torch::Tensor lf_c = ov_local_fp4.contiguous();
        const int64_t ln = li_c.size(0);
        const int64_t li_bytes = static_cast<int64_t>(li_c.nbytes());
        const int64_t lf_bytes = static_cast<int64_t>(lf_c.nbytes());
        const int64_t tail_bytes =
            ov_tail_f32.defined() ? static_cast<int64_t>(ov_tail_f32.nbytes()) : 0;
        torch::Tensor li_u8 = li_c.view(torch::kUInt8).reshape({li_bytes});
        torch::Tensor lf_u8 = lf_c.view(torch::kUInt8).reshape({lf_bytes});
        torch::Tensor cat_u8;
        if (tail_bytes > 0) {
          torch::Tensor tl_u8 =
              ov_tail_f32.contiguous().view(torch::kUInt8).reshape({tail_bytes});
          cat_u8 = torch::cat({li_u8, lf_u8, tl_u8}, 0).contiguous();
        } else {
          cat_u8 = torch::cat({li_u8, lf_u8}, 0).contiguous();
        }
        const int64_t chunk_bytes = li_bytes + lf_bytes + tail_bytes;
        torch::Tensor all_u8_raw =
            torch::empty({world, chunk_bytes}, cat_u8.options());
        auto ag_comp_work = context_group->allgather_base_async(cat_u8, all_u8_raw);
        if (indexer_ != nullptr) {
          std::tie(ov_pre_iq, ov_pre_hw) = indexer_->prepare_query(
              local_hidden, qr, local_positions, rope_table);
        }
        ag_comp_work->wait();
        auto i_shape = li_c.sizes().vec();
        i_shape[0] = world * ln;
        auto f_shape = lf_c.sizes().vec();
        f_shape[0] = world * ln;
        torch::Tensor all_idx = all_u8_raw.narrow(1, 0, li_bytes).contiguous()
                                    .view(li_c.scalar_type()).reshape(i_shape);
        torch::Tensor all_fp4 = all_u8_raw.narrow(1, li_bytes, lf_bytes).contiguous()
                                    .view(lf_c.scalar_type()).reshape(f_shape);
        const int64_t real_compressed = real_total / config_.ratio;
        if (all_idx.size(0) > real_compressed) {
          all_idx = all_idx.narrow(0, 0, real_compressed);
          all_fp4 = all_fp4.narrow(0, 0, real_compressed);
        }
        if (tail_bytes > 0) {
          const int64_t channels = weights_.compressor_kv.size(0);
          torch::Tensor tail_f32 = all_u8_raw[world - 1]
                                       .narrow(0, li_bytes + lf_bytes, tail_bytes)
                                       .clone()
                                       .view(torch::kFloat32)
                                       .reshape({2, channels});
          auto comp_tail = make_compressor(cache);
          (void)comp_tail.forward_projected_only(
              tail_f32.narrow(0, 0, 1).contiguous(),
              tail_f32.narrow(0, 1, 1).contiguous(),
              previous + real_total - 1,
              swa_table);
        }
        const auto idx_opts =
            torch::TensorOptions().device(local_hidden.device()).dtype(torch::kInt64);
        const int64_t all_n = all_idx.size(0);
        const torch::Tensor all_slots =
            torch::arange(all_n, idx_opts) + (previous / config_.ratio);
        DeepseekV41TokenCache(cache.index).commit(all_idx, all_slots, index_table);
        DeepseekV41TokenCache(cache.key).commit(all_fp4, all_slots, key_table);
        shared.key_read.reset();
        shared.index_read.reset();
        shared.materialized_committed = -1;
        shared.key = cache.key;
        shared.key_table = key_table;
        shared.index = cache.index;
        shared.index_table = index_table;
        shared.ratio = config_.ratio;
        shared.source_layer = config_.layer;
        shared.source_kv_layer = config_.layer;
        shared.topk = torch::Tensor{};
        shared.topk_layer = -1;
      }
      LOG_FIRST_N(INFO, 2) << "V41_MK_PF_OVERLAP_KV_AG_ACTIVE layer="
                           << config_.layer << " local=" << count;
    } else {
      {
        const DeepseekV41ProfileRange query_range(
            "V41/Attention/local_projection");
        if (projection_.has_local_qkv_fp8() && local_hidden.size(0) >= 32 &&
            rope_table.scalar_type() == torch::kFloat32 && rope_table.size(1) <= 64) {
          std::tie(query, unused_kv, qr) = projection_.prepare_local_qkv_fp8(
              local_hidden, local_positions, rope_table);
        } else if (config_.prefill_query_only) {
          std::tie(query, qr) = projection_.prepare_query(
              local_hidden, local_positions, rope_table);
        } else {
          std::tie(query, unused_kv, qr) =
              projection_.prepare(local_hidden, local_positions, rope_table);
        }
      }
      LOG_FIRST_N(INFO, 2) << "V41_PREFILL_LOCAL_QUERY_PARTITION layer="
                           << config_.layer << " total=" << total
                           << " valid_total=" << real_total
                           << " local=" << count
                           << " reused_kv=" << unused_kv.defined();
      {
        const DeepseekV41ProfileRange context_range("V41/Attention/context_kv");
        full_kv = prepare_partitioned_context_kv_local(
            local_hidden, local_positions, rope_table, unused_kv, *context_group);
        if (real_total < total) {
          full_kv = full_kv.narrow(0, 0, real_total);
        }
      }
    }
    if (config_.mode == DeepseekV41AttentionMode::FULL &&
        shared.source_kv_layer != config_.layer) {
      const int64_t previous = context_length - real_total;
      publish_partitioned_compressor_local(local_hidden,
                                           rope_table,
                                           cache,
                                           swa_table,
                                           key_table,
                                           index_table,
                                           previous,
                                           shared,
                                           *context_group,
                                           real_total);
    }
    const torch::Tensor attended = attend_prepared(
        local_hidden,
        local_positions,
        rope_table,
        cache,
        swa_table,
        key_table,
        index_table,
        context_length,
        shared,
        query,
        full_kv,
        qr,
        offset,
        ov_pre_iq,
        ov_pre_hw,
        {},
        {},
        false,
        prepacked_swa_rows.defined() ? &prepacked_swa_rows : nullptr);
    const DeepseekV41ProfileRange output_range(
        "V41/Attention/output_projection");
    return projection_.project_output(attended, local_positions, rope_table);
  }

  // W7B_P2_ATTN_PACKED_PREFILL: Packed multi-request early SP8 & late TP8 prefill!
  void publish_packed_partitioned_compressor_local(
      const torch::Tensor& local_hidden,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      const std::vector<int64_t>& q_starts,
      const std::vector<int64_t>& q_lens,
      const std::vector<int64_t>& kv_lens,
      std::vector<DeepseekV41AttentionRuntime>& shared,
      ProcessGroup& group,
      int64_t valid_total,
      const torch::Tensor& precomputed_local = {}) {
    const DeepseekV41ProfileRange range(
        "V41/Attention/packed_compressor_partitioned_publish");
    CHECK(indexer_ != nullptr);
    auto compressor = make_compressor(cache);
    const int64_t world = group.world_size();
    const int64_t count = local_hidden.size(0);
    const int64_t total = count * world;
    const int64_t channels = weights_.compressor_kv.size(0);
    const bool paired = config_.ratio == 2;
    const int64_t width = channels * (paired ? 2 : 1);
    torch::Tensor local = precomputed_local;
    if (!local.defined()) {
      static const bool w6j_pf_bf16_comp =
          util::get_bool_env("XLLM_DSV41_W6J_BF16_F32_COMPRESSOR", true);
      if (!paired) {
        local = torch::linear(local_hidden, weights_.compressor_kv);
      } else if (w6j_pf_bf16_comp && compressor_kv_gate_bf16_.defined() &&
                 local_hidden.scalar_type() == torch::kBFloat16) {
        {
          kernel::musa::TvmffiStreamGuard stream_guard(local_hidden.device());
          local = kernel::musa::deepseek_v4_gate_bf16_fp32(
              local_hidden, compressor_kv_gate_bf16_, std::nullopt);
        }
        if (!local.defined()) {
          local = torch::linear(local_hidden.to(torch::kFloat32),
                                compressor_kv_gate_weight_);
        }
      } else if (compressor_kv_gate_weight_.defined()) {
        local = torch::linear(local_hidden.to(torch::kFloat32),
                              compressor_kv_gate_weight_);
      } else {
        auto [values, scores] = compressor.project_prefill(local_hidden);
        local = torch::cat({values, scores}, 1);
      }
    }
    CHECK_EQ(local.sizes(), torch::IntArrayRef({count, width}));
    torch::Tensor projected;
    {
      torch::Tensor loc_c = local.contiguous();
      projected = group.allgather_base_sync(loc_c).reshape({total, width});
      if (valid_total < total) {
        projected = projected.narrow(0, 0, valid_total);
      }
    }
    const size_t num_reqs = q_lens.size();
    for (size_t r = 0; r < num_reqs; ++r) {
      const torch::Tensor p_r = projected.narrow(0, q_starts[r], q_lens[r]);
      const torch::Tensor values_r = p_r.narrow(1, 0, channels).contiguous();
      const torch::Tensor scores_r =
          paired ? p_r.narrow(1, channels, channels).contiguous()
                 : torch::Tensor{};
      const int64_t start_pos_r = kv_lens[r] - q_lens[r];
      const torch::Tensor swa_r = swa_table.narrow(0, static_cast<int64_t>(r), 1);
      const torch::Tensor key_r = key_table.narrow(0, static_cast<int64_t>(r), 1);
      const torch::Tensor idx_r = index_table.narrow(0, static_cast<int64_t>(r), 1);
      auto [latent, starts] = compressor.forward_projected_only(
          values_r, scores_r, start_pos_r, swa_r);
      publish_compressed(latent, starts, rope_table, cache, key_r, idx_r, shared[r]);
    }
  }

  torch::Tensor forward_packed_prefill_partitioned_local(
      const torch::Tensor& local_hidden,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      const std::vector<int64_t>& q_starts,
      const std::vector<int64_t>& q_lens,
      const std::vector<int64_t>& kv_lens,
      std::vector<DeepseekV41AttentionRuntime>& shared,
      int64_t rank,
      int64_t world,
      ProcessGroup* context_group,
      int64_t valid_total) {
    const DeepseekV41ProfileRange range("V41/Attention/packed_prefill_early");
    CHECK(context_group != nullptr);
    const int64_t count = local_hidden.size(0);
    const int64_t total = count * world;
    CHECK_LE(valid_total, total);
    CHECK_EQ(positions.numel(), total);
    const int64_t offset = rank * count;
    const torch::Tensor local_positions = positions.narrow(0, offset, count);
    torch::Tensor query;
    torch::Tensor qr;
    torch::Tensor unused_kv;
    torch::Tensor full_kv;
    static const bool mk_pf_overlap_kv_ag_packed =
        util::get_bool_env("XLLM_DSV41_MK_PF_OVERLAP_KV_AG", true);
    torch::Tensor ov_packed_comp_loc;
    if (mk_pf_overlap_kv_ag_packed && projection_.has_local_qkv_fp8() &&
        local_hidden.size(0) >= 32 &&
        rope_table.scalar_type() == torch::kFloat32 && rope_table.size(1) <= 64) {
      std::tie(qr, unused_kv) = projection_.prepare_local_qr_key_fp8(
          local_hidden, local_positions, rope_table);
      torch::Tensor kv_c = unused_kv.contiguous();
      torch::Tensor ag_kv_out = torch::empty(
          {world, kv_c.size(0), kv_c.size(1)}, kv_c.options());
      auto ag_kv_work = context_group->allgather_base_async(kv_c, ag_kv_out);
      query = projection_.project_query_from_qa(qr, local_positions, rope_table);
      if (config_.mode == DeepseekV41AttentionMode::FULL) {
        const bool paired = (config_.ratio == 2);
        static const bool w6j_pf_bf16_comp_pk =
            util::get_bool_env("XLLM_DSV41_W6J_BF16_F32_COMPRESSOR", true);
        if (!paired) {
          ov_packed_comp_loc = torch::linear(local_hidden, weights_.compressor_kv);
        } else if (w6j_pf_bf16_comp_pk && compressor_kv_gate_bf16_.defined() &&
                   local_hidden.scalar_type() == torch::kBFloat16) {
          {
            kernel::musa::TvmffiStreamGuard stream_guard(local_hidden.device());
            ov_packed_comp_loc = kernel::musa::deepseek_v4_gate_bf16_fp32(
                local_hidden, compressor_kv_gate_bf16_, std::nullopt);
          }
          if (!ov_packed_comp_loc.defined()) {
            ov_packed_comp_loc = torch::linear(local_hidden.to(torch::kFloat32),
                                               compressor_kv_gate_weight_);
          }
        } else if (compressor_kv_gate_weight_.defined()) {
          ov_packed_comp_loc = torch::linear(local_hidden.to(torch::kFloat32),
                                             compressor_kv_gate_weight_);
        }
      }
      ag_kv_work->wait();
      full_kv = ag_kv_out.reshape({world * count, kv_c.size(1)});
      if (valid_total < total) {
        full_kv = full_kv.narrow(0, 0, valid_total);
      }
      LOG_FIRST_N(INFO, 2) << "V41_MK_PACKED_PF_OVERLAP_KV_AG_ACTIVE layer="
                           << config_.layer << " local=" << count
                           << " ov_comp=" << ov_packed_comp_loc.defined();
    } else {
      if (config_.prefill_query_only) {
        std::tie(query, qr) =
            projection_.prepare_query(local_hidden, local_positions, rope_table);
      } else {
        std::tie(query, unused_kv, qr) =
            projection_.prepare(local_hidden, local_positions, rope_table);
      }
      full_kv = prepare_partitioned_context_kv_local(
          local_hidden, local_positions, rope_table, unused_kv, *context_group);
      if (valid_total < total) {
        full_kv = full_kv.narrow(0, 0, valid_total);
      }
    }
    if (config_.mode == DeepseekV41AttentionMode::FULL) {
      publish_packed_partitioned_compressor_local(local_hidden,
                                                  rope_table,
                                                  cache,
                                                  swa_table,
                                                  key_table,
                                                  index_table,
                                                  q_starts,
                                                  q_lens,
                                                  kv_lens,
                                                  shared,
                                                  *context_group,
                                                  valid_total,
                                                  ov_packed_comp_loc);
    }
    torch::Tensor attended = torch::zeros_like(query);
    const size_t num_reqs = q_lens.size();
    for (size_t r = 0; r < num_reqs; ++r) {
      const int64_t qs = q_starts[r];
      const int64_t ql = q_lens[r];
      const int64_t qe = qs + ql;
      const int64_t lo = std::max(offset, qs);
      const int64_t hi = std::min(offset + count, qe);
      const torch::Tensor kv_r = full_kv.narrow(0, qs, ql);
      const torch::Tensor swa_r = swa_table.narrow(0, static_cast<int64_t>(r), 1);
      if (lo < hi) {
        const int64_t loc_off = lo - offset;
        const int64_t n_r = hi - lo;
        const int64_t req_q_off = lo - qs;
        const torch::Tensor key_r =
            key_table.defined() ? key_table.narrow(0, static_cast<int64_t>(r), 1)
                                : torch::Tensor{};
        const torch::Tensor idx_r =
            index_table.defined()
                ? index_table.narrow(0, static_cast<int64_t>(r), 1)
                : torch::Tensor{};
        const torch::Tensor att_r = attend_prepared(
            local_hidden.narrow(0, loc_off, n_r),
            local_positions.narrow(0, loc_off, n_r),
            rope_table,
            cache,
            swa_r,
            key_r,
            idx_r,
            kv_lens[r],
            shared[r],
            query.narrow(0, loc_off, n_r),
            kv_r,
            qr.narrow(0, loc_off, n_r),
            req_q_off);
        attended.narrow(0, loc_off, n_r).copy_(att_r);
      } else {
        DeepseekV41PagedAttention(cache.swa,
                                  config_.window,
                                  config_.scale,
                                  config_.sparse_library_path,
                                  /*single_token_scatter=*/true,
                                  config_.decode_fused_swa_read,
                                  config_.verify_fused_swa_read,
                                  config_.prefill_fused_swa_commit,
                                  config_.prefill_wide_swa_commit)
            .commit_only(kv_r, swa_r, kv_lens[r] - ql);
      }
    }
    return projection_.project_output(attended, local_positions, rope_table);
  }

  // W8P_PACKED_LATE_RS_OUT
  torch::Tensor forward_packed_prefill_late(
      const torch::Tensor& hidden,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      const std::vector<int64_t>& t_starts,
      const std::vector<int64_t>& t_lens,
      const std::vector<int64_t>& kv_lens,
      std::vector<DeepseekV41AttentionRuntime>& shared,
      bool reduce_scatter_out = false) {
    const DeepseekV41ProfileRange range("V41/Attention/packed_prefill_late");
    const size_t num_reqs = t_lens.size();
    if (decode_h8_enabled_) {
      auto [query, current_kv, qr] =
          projection_.prepare_tp8_decode(hidden, positions, rope_table);
      static const bool w9p_batched_late_swa =
          util::get_bool_env("XLLM_DSV41_W9P_BATCHED_LATE_SWA", false);
      bool can_batch_late_swa =
          w9p_batched_late_swa &&
          config_.mode == DeepseekV41AttentionMode::SWA &&
          num_reqs >= 2 && num_reqs <= 32 &&
          !config_.decode_h8_sparse_library_path.empty() &&
          hidden.size(0) > 0 && hidden.size(0) <= kDeepseekV41PrefillMaxRows &&
          swa_table.size(1) * cache.swa.size(1) >= config_.window;
      std::vector<int64_t> w_floors;
      if (can_batch_late_swa) {
        w_floors.resize(num_reqs);
        int64_t expected_start = 0;
        for (size_t r = 0; r < num_reqs; ++r) {
          const int64_t tl = t_lens[r];
          const int64_t prev = kv_lens[r] - tl;
          const int64_t wf = shared[r].swa_replay_start;
          if (tl <= 0 || tl > config_.window || prev < 0 || wf < 0 ||
              wf > prev || t_starts[r] != expected_start) {
            can_batch_late_swa = false;
            break;
          }
          w_floors[r] = wf;
          expected_start += tl;
        }
        if (expected_start != hidden.size(0)) {
          can_batch_late_swa = false;
        }
      }
      torch::Tensor attended;
      if (can_batch_late_swa) {
        auto [all_rows, all_picks] =
            kernel::musa::deepseek_v41_swa_packed_late_read(
                cache.swa, current_kv, swa_table,
                t_starts, t_lens, kv_lens, w_floors, config_.window);
        attended = kernel::musa::deepseek_v41_mate_sparse_attention_prepared(
            query, all_rows, all_picks, sink_tp8_, config_.scale,
            config_.decode_h8_sparse_library_path);
        kernel::musa::deepseek_v41_swa_packed_late_commit(
            cache.swa, current_kv, swa_table, t_starts, t_lens, kv_lens);
        LOG_FIRST_N(INFO, 2) << "V41_W9P_BATCHED_LATE_SWA_ACTIVE layer=" << config_.layer
                             << " reqs=" << num_reqs << " tail=" << hidden.size(0);
      } else {
        attended = torch::empty_like(query);
        for (size_t r = 0; r < num_reqs; ++r) {
        const int64_t ts = t_starts[r];
        const int64_t tl = t_lens[r];
        const torch::Tensor swa_r =
            swa_table.narrow(0, static_cast<int64_t>(r), 1);
        const torch::Tensor key_r =
            key_table.defined() ? key_table.narrow(0, static_cast<int64_t>(r), 1)
                                : torch::Tensor{};
        const torch::Tensor idx_r =
            index_table.defined()
                ? index_table.narrow(0, static_cast<int64_t>(r), 1)
                : torch::Tensor{};
        attended.narrow(0, ts, tl).copy_(attend_prepared(
            hidden.narrow(0, ts, tl),
            positions.narrow(0, ts, tl),
            rope_table,
            cache,
            swa_r,
            key_r,
            idx_r,
            kv_lens[r],
            shared[r],
            query.narrow(0, ts, tl),
            current_kv.narrow(0, ts, tl),
            qr.narrow(0, ts, tl),
            /*prefill_query_offset=*/-1,
            {},
            {},
            {},
            {},
            /*use_tp8_h8=*/true));
        }
      }
      torch::Tensor partial =
          projection_.project_output_tp8_decode(attended, positions, rope_table);
      // W8P_PACKED_LATE_RS_REDUCE
      if (reduce_scatter_out && decode_tp_group_ != nullptr &&
          decode_tp_group_->world_size() > 1 &&
          (partial.size(0) % decode_tp_group_->world_size()) == 0) {
        torch::Tensor pc = partial.contiguous();
        if (auto rs = musa_reduce_scatter_custom(decode_tp_group_, pc)) {
          return std::move(rs.value());
        }
        torch::Tensor out = torch::empty(
            {pc.size(0) / decode_tp_group_->world_size(), pc.size(1)}, pc.options());
        decode_tp_group_->reduce_scatter(pc, out);
        return out;
      }
      if (auto reduced = musa_allreduce_tp_custom(decode_tp_group_, partial)) {
        return std::move(reduced.value());
      }
      decode_tp_group_->allreduce(partial);
      return partial;
    }
    auto [query, current_kv, qr] =
        projection_.prepare(hidden, positions, rope_table, /*static_verify=*/false);
    torch::Tensor attended = torch::empty_like(query);
    for (size_t r = 0; r < num_reqs; ++r) {
      const int64_t ts = t_starts[r];
      const int64_t tl = t_lens[r];
      attended.narrow(0, ts, tl).copy_(attend_prepared(
          hidden.narrow(0, ts, tl),
          positions.narrow(0, ts, tl),
          rope_table,
          cache,
          swa_table.narrow(0, static_cast<int64_t>(r), 1),
          key_table.defined() ? key_table.narrow(0, static_cast<int64_t>(r), 1)
                              : torch::Tensor{},
          index_table.defined()
              ? index_table.narrow(0, static_cast<int64_t>(r), 1)
              : torch::Tensor{},
          kv_lens[r],
          shared[r],
          query.narrow(0, ts, tl),
          current_kv.narrow(0, ts, tl),
          qr.narrow(0, ts, tl)));
    }
    return projection_.project_output(attended, positions, rope_table);
  }

  // Query-only Prefill partition: each rank retains complete scheduler-owned
  // KV/compressor state but evaluates a disjoint query slice with H64 weights.
  // The decoder gathers completed output rows before mHC and MoE. This is not
  // a replacement for distributed KV ownership or a change to PD cache layout.
  torch::Tensor forward_query_partition(const torch::Tensor& hidden,
                                        const torch::Tensor& positions,
                                        const torch::Tensor& rope_table,
                                        const DeepseekV41AttentionCache& cache,
                                        const torch::Tensor& swa_table,
                                        const torch::Tensor& key_table,
                                        const torch::Tensor& index_table,
                                        int64_t context_length,
                                        DeepseekV41AttentionRuntime& shared,
                                        int64_t rank,
                                        int64_t world,
                                        ProcessGroup* context_group = nullptr) {
    const DeepseekV41ProfileRange range("V41/Attention/query_partition");
    CHECK_GT(world, 1);
    CHECK_GE(rank, 0);
    CHECK_LT(rank, world);
    CHECK_GT(hidden.size(0), 6);
    CHECK_LE(hidden.size(0), kDeepseekV41PrefillMaxRows);
    CHECK_EQ(hidden.size(0) % world, 0);
    CHECK_EQ(shared.decode_capacity, 0);
    const int64_t count = hidden.size(0) / world;
    const int64_t offset = rank * count;
    const torch::Tensor local_hidden = hidden.narrow(0, offset, count);
    const torch::Tensor local_positions = positions.narrow(0, offset, count);
    torch::Tensor query;
    torch::Tensor qr;
    torch::Tensor unused_kv;
    {
      const DeepseekV41ProfileRange query_range(
          "V41/Attention/local_projection");
      if (projection_.has_local_qkv_fp8() && local_hidden.size(0) >= 32 &&
          rope_table.scalar_type() == torch::kFloat32 && rope_table.size(1) <= 64) {
        std::tie(query, unused_kv, qr) = projection_.prepare_local_qkv_fp8(
            local_hidden, local_positions, rope_table);
      } else if (config_.prefill_query_only) {
        std::tie(query, qr) = projection_.prepare_query(
            local_hidden, local_positions, rope_table);
      } else {
        std::tie(query, unused_kv, qr) =
            projection_.prepare(local_hidden, local_positions, rope_table);
      }
    }
    torch::Tensor full_kv;
    {
      const DeepseekV41ProfileRange context_range("V41/Attention/context_kv");
      if (config_.prefill_context_kv_partition && context_group != nullptr &&
          hidden.size(0) >= world) {
        CHECK_EQ(context_group->rank(), rank);
        CHECK_EQ(context_group->world_size(), world);
        full_kv = prepare_partitioned_context_kv(
            hidden, positions, rope_table, unused_kv, *context_group);
      } else if (hidden.size(0) <= kDeepseekV41PrefillTileRows) {
        full_kv = projection_.prepare_context_kv(hidden, positions, rope_table);
      } else {
        // Preserve the projection shapes of the original SWA writes.
        std::vector<torch::Tensor> values;
        deepseek_v41_for_each_prefill_tile(
            hidden.size(0), [&](int64_t start, int64_t count) {
              values.emplace_back(projection_.prepare_context_kv(
                  hidden.narrow(0, start, count),
                  positions.narrow(0, start, count),
                  rope_table));
            });
        full_kv = torch::cat(values, 0);
      }
    }
    if (config_.mode == DeepseekV41AttentionMode::FULL &&
        shared.source_kv_layer != config_.layer) {
      const int64_t previous = context_length - hidden.size(0);
      if (config_.prefill_compressor_projection_partition &&
          context_group != nullptr &&
          hidden.size(0) >= world) {
        CHECK_EQ(context_group->rank(), rank);
        CHECK_EQ(context_group->world_size(), world);
        publish_partitioned_compressor(hidden,
                                       rope_table,
                                       cache,
                                       swa_table,
                                       key_table,
                                       index_table,
                                       previous,
                                       shared,
                                       *context_group);
      } else if (hidden.size(0) <= kDeepseekV41PrefillTileRows) {
        publish(hidden,
                positions,
                rope_table,
                cache,
                swa_table,
                key_table,
                index_table,
                previous,
                shared);
      } else {
        // Pair pooling stores only its current tail. Keep all original
        // write boundaries before evaluating attention over the wide chunk.
        deepseek_v41_for_each_prefill_tile(
            hidden.size(0), [&](int64_t start, int64_t count) {
              publish(hidden.narrow(0, start, count),
                      positions.narrow(0, start, count),
                      rope_table,
                      cache,
                      swa_table,
                      key_table,
                      index_table,
                      previous + start,
                      shared);
            });
      }
    }
    const torch::Tensor attended = attend_prepared(local_hidden,
                                                   local_positions,
                                                   rope_table,
                                                   cache,
                                                   swa_table,
                                                   key_table,
                                                   index_table,
                                                   context_length,
                                                   shared,
                                                   query,
                                                   full_kv,
                                                   qr,
                                                   offset);
    const DeepseekV41ProfileRange output_range(
        "V41/Attention/output_projection");
    return projection_.project_output(attended, local_positions, rope_table);
  }

  // Only true multi-request q1 decode. Projection GEMMs run once over B;
  // physical cache, compressor, indexer and CSA2 runtime stay request-local.
  // D3: DP8-sharded batched decode for B=8,16,32 under replicated_attention=1.
  // Each rank owns local_reqs = num_reqs / 8 requests (24 rows at B=32),
  // gathers only tiny SWA KV (196KB) + compressor (4 layers, <=786KB) so ALL
  // 8 ranks stay 100% KV-coherent across any batch size transition!
  torch::Tensor forward_batched_decode_dp8(
      const torch::Tensor& local_hidden,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      const std::vector<int64_t>& context_lengths,
      std::vector<DeepseekV41AttentionRuntime>& runtime,
      int64_t r0,
      int64_t local_reqs,
      int64_t per_req_q,
      ProcessGroup* ep_group) {
    const DeepseekV41ProfileRange range("V41/Attention/batched_decode_dp8");
    const int64_t num_reqs = static_cast<int64_t>(context_lengths.size());
    const int64_t tok0 = r0 * per_req_q;
    const int64_t local_toks = local_reqs * per_req_q;
    CHECK_EQ(local_hidden.size(0), local_toks);
    CHECK(ep_group != nullptr && ep_group->world_size() > 1);
    const torch::Tensor local_positions =
        positions.narrow(0, tok0, local_toks).contiguous();
    auto [local_query, local_kv, local_qr] = projection_.prepare(
        local_hidden, local_positions, rope_table, /*static_verify=*/true);
    // 1) Gather SWA KV across all 8 ranks (24*512*2 = 24KB -> 196KB total).
    torch::Tensor local_kv_c = local_kv.contiguous();
    torch::Tensor all_kv;
    if (auto custom_ag = musa_allgather_custom(ep_group, local_kv_c)) {
      all_kv = custom_ag->flatten(0, 1);
    } else {
      all_kv = ep_group->allgather_base_sync(local_kv_c).flatten(0, 1);
    }
    const auto table_row = [](const torch::Tensor& table, int64_t row) {
      return table.defined() ? table.narrow(0, row, 1) : torch::Tensor{};
    };
    const auto opt_slice = [](const torch::Tensor& tensor,
                              int64_t off,
                              int64_t len) {
      return tensor.defined() ? tensor.narrow(0, off, len) : torch::Tensor{};
    };
    // 2) On the 4 FULL (compressor) layers, project locally, gather <=786KB,
    //    and publish all num_reqs so all 8 ranks stay 100% cache-coherent.
    if (config_.mode == DeepseekV41AttentionMode::FULL) {
      const int64_t channels = weights_.compressor_kv.size(0);
      torch::Tensor all_comp_values;
      torch::Tensor all_comp_scores;
      if (config_.ratio == 1) {
        torch::Tensor lv =
            torch::linear(local_hidden, weights_.compressor_kv).contiguous();
        if (auto cag = musa_allgather_custom(ep_group, lv)) {
          all_comp_values = cag->flatten(0, 1);
        } else {
          all_comp_values = ep_group->allgather_base_sync(lv).flatten(0, 1);
        }
      } else {
        const torch::Tensor lh32 = local_hidden.to(torch::kFloat32);
        torch::Tensor lcat =
            compressor_kv_gate_weight_.defined()
                ? torch::linear(lh32, compressor_kv_gate_weight_).contiguous()
                : torch::cat({torch::linear(lh32, weights_.compressor_kv),
                              torch::linear(lh32, weights_.compressor_gate.value())},
                             1)
                      .contiguous();
        torch::Tensor acat;
        if (auto cag = musa_allgather_custom(ep_group, lcat)) {
          acat = cag->flatten(0, 1);
        } else {
          acat = ep_group->allgather_base_sync(lcat).flatten(0, 1);
        }
        all_comp_values = acat.narrow(1, 0, channels).contiguous();
        all_comp_scores = acat.narrow(1, channels, channels).contiguous();
      }
      const torch::Tensor dummy_h = local_hidden.narrow(0, 0, per_req_q);
      for (int64_t row = 0; row < num_reqs; ++row) {
        const int64_t off = row * per_req_q;
        publish(dummy_h,
                positions.narrow(0, off, per_req_q),
                rope_table,
                cache,
                table_row(swa_table, row),
                table_row(key_table, row),
                table_row(index_table, row),
                context_lengths[row] - per_req_q,
                runtime[row],
                opt_slice(all_comp_values, off, per_req_q),
                opt_slice(all_comp_scores, off, per_req_q));
      }
    }
    // 3) Purely local compressed view + indexer + topk ONLY for local_reqs!
    std::vector<torch::Tensor> local_comp_views;
    std::optional<torch::Tensor> local_extra;
    if (config_.mode != DeepseekV41AttentionMode::SWA) {
      const int64_t uniform_cap = runtime[r0].decode_capacity;
      const int64_t committed = uniform_cap / config_.ratio;
      std::vector<torch::Tensor> local_index_views;
      local_comp_views.reserve(local_reqs);
      if (indexer_ != nullptr) {
        local_index_views.reserve(local_reqs);
      }
      for (int64_t lr = 0; lr < local_reqs; ++lr) {
        const int64_t row = r0 + lr;
        auto& rt = runtime[row];
        if (!rt.key_read.has_value()) {
          const int64_t off = row * per_req_q;
          const std::optional<torch::Tensor> dyn_vis =
              std::make_optional(torch::floor_divide(
                  positions.narrow(0, off + per_req_q - 1, 1) + 1,
                  config_.ratio));
          rt.key_read.emplace(
              rt.key, rt.key_table, committed, committed, dyn_vis);
          rt.index_read.emplace(
              rt.index, rt.index_table, committed, committed, dyn_vis);
          rt.materialized_committed = committed;
        }
        static const bool direct_paged_dp8 =
            util::get_bool_env("XLLM_DSV41_DECODE_DIRECT_PAGED_KEY_READ", true);
        if (!direct_paged_dp8) {
          local_comp_views.push_back(rt.key_read->materialize());
        }
        if (indexer_ != nullptr) {
          local_index_views.push_back(rt.index_read->materialize());
        }
      }
      if (indexer_ != nullptr) {
        const torch::Tensor local_vis =
            indexer_plan_decode_enabled()
                ? indexer_plan_visible_dec(local_positions, runtime[0])
                : torch::floor_divide(local_positions + 1, config_.ratio);
        const bool all_fit =
            config_.short_context_indexer &&
            committed <= config_.index_topk &&
            (committed + config_.candidate_block_size - 1) /
                    config_.candidate_block_size <=
                config_.candidate_blocks;
        const bool dp8_allfit_skip =
            all_fit && config_.mode == DeepseekV41AttentionMode::REINDEX &&
            runtime[r0].packed_kv_all_fit && runtime[r0].packed_kv_rows.defined() &&
            runtime[r0].packed_kv_source_layer == config_.source_layer &&
            runtime[r0].topk.defined();
        torch::Tensor local_topk;
        if (dp8_allfit_skip) {
          std::vector<torch::Tensor> prev_tks;
          prev_tks.reserve(local_reqs);
          for (int64_t lr = 0; lr < local_reqs; ++lr) prev_tks.push_back(runtime[r0 + lr].topk);
          local_topk = torch::cat(prev_tks, 0);
        } else if (all_fit) {
          std::optional<torch::Tensor> pool;
          if (config_.layer > config_.candidate_source &&
              config_.candidate_source >= 0) {
            std::vector<torch::Tensor> cands;
            cands.reserve(local_reqs);
            for (int64_t lr = 0; lr < local_reqs; ++lr) {
              cands.push_back(*runtime[r0 + lr].candidates);
            }
            pool = torch::cat(cands, 0);
          }
          auto [indices, cands_out] = DeepseekV41Indexer::select_all_visible(
              local_vis, committed, config_.candidate_block_size, pool);
          local_topk = std::move(indices);
          if (config_.layer == config_.candidate_source) {
            for (int64_t lr = 0; lr < local_reqs; ++lr) {
              runtime[r0 + lr].candidates =
                  cands_out.narrow(0, lr * per_req_q, per_req_q);
              runtime[r0 + lr].candidates_layer = config_.layer;
            }
          }
        } else {
          auto [local_iq, local_hw] = indexer_->prepare_query(
              local_hidden, local_qr, local_positions, rope_table);
          const torch::Tensor local_scores = indexer_->score_batched(
              local_iq,
              local_index_views,
              local_hw,
              local_positions,
              committed,
              config_.ratio,
              indexer_plan_decode_enabled()
                  ? indexer_plan_visible_i32_dec(
                        local_positions, committed, runtime[0])
                  : torch::Tensor{});
          if (config_.layer == config_.candidate_source) {
            const torch::Tensor cands_out = indexer_->candidates(
                local_scores, local_vis, config_.candidate_blocks,
                config_.candidate_block_size);
            for (int64_t lr = 0; lr < local_reqs; ++lr) {
              runtime[r0 + lr].candidates =
                  cands_out.narrow(0, lr * per_req_q, per_req_q);
              runtime[r0 + lr].candidates_layer = config_.layer;
            }
          }
          std::optional<torch::Tensor> pool;
          if (config_.layer > config_.candidate_source &&
              config_.candidate_source >= 0) {
            std::vector<torch::Tensor> cands;
            cands.reserve(local_reqs);
            for (int64_t lr = 0; lr < local_reqs; ++lr) {
              cands.push_back(*runtime[r0 + lr].candidates);
            }
            pool = torch::cat(cands, 0);
          }
          local_topk = indexer_->select(
              local_scores, local_vis, config_.index_topk, pool);
        }
        for (int64_t lr = 0; lr < local_reqs; ++lr) {
          runtime[r0 + lr].topk =
              local_topk.narrow(0, lr * per_req_q, per_req_q);
          runtime[r0 + lr].topk_layer = config_.layer;
        }
        const int64_t pad = config_.index_topk - local_topk.size(1);
        local_extra =
            pad == 0
                ? local_topk
                : torch::cat({local_topk,
                              torch::full({local_toks, pad}, -1,
                                          local_topk.options())},
                             -1);
      } else {
        std::vector<torch::Tensor> per_req_picks;
        per_req_picks.reserve(local_reqs);
        static const bool short_unpad_dp8 =
            util::get_bool_env("XLLM_DSV41_SHORT_UNPAD_TOPK", true);
        for (int64_t lr = 0; lr < local_reqs; ++lr) {
          const auto& rt = runtime[r0 + lr];
          const int64_t pad = config_.index_topk - rt.topk.size(1);
          if (pad == 0 || (short_unpad_dp8 && rt.topk.size(1) > 0 && (rt.topk.size(1) % 4 == 0))) {
            per_req_picks.push_back(rt.topk);
          } else {
            per_req_picks.push_back(torch::cat(
                {rt.topk,
                 torch::full({per_req_q, pad}, -1, rt.topk.options())},
                -1));
          }
        }
        local_extra = torch::cat(per_req_picks, 0);
      }
    }
    // 4) Local SWA read + sparse attention ONLY for local_reqs (with Wave 5H-2 REUSE_PACKED_KV + Direct Paged Key Read!)
    const torch::Tensor local_swa_table = swa_table.narrow(0, r0, local_reqs);
    static const bool reuse_packed_dp8 =
        util::get_bool_env("XLLM_DSV41_DECODE_REUSE_PACKED_KV", true);
    static const bool direct_paged_dp8_read =
        util::get_bool_env("XLLM_DSV41_DECODE_DIRECT_PAGED_KEY_READ", true);
    const bool can_reuse_dp8 =
        reuse_packed_dp8 && config_.mode != DeepseekV41AttentionMode::SWA &&
        runtime[r0].packed_kv_rows.defined() &&
        runtime[r0].packed_kv_source_layer == config_.source_layer &&
        ((config_.mode == DeepseekV41AttentionMode::REUSE &&
          runtime[r0].packed_kv_topk_layer == runtime[r0].topk_layer) ||
         (config_.mode == DeepseekV41AttentionMode::REINDEX &&
          runtime[r0].packed_kv_all_fit)) &&
        runtime[r0].packed_kv_num_reqs == local_reqs &&
        runtime[r0].packed_kv_per_req_q == per_req_q;
    torch::Tensor local_rows, local_picks, local_slots;
    if (can_reuse_dp8) {
      kernel::musa::deepseek_v41_swa_verify_update_swa_only_batched(
          cache.swa, local_kv_c, local_swa_table, local_positions, config_.window,
          runtime[r0].packed_kv_rows_per_req, runtime[r0].packed_kv_rows);
      local_rows = runtime[r0].packed_kv_rows;
      local_picks = runtime[r0].packed_kv_picks;
      local_slots = runtime[r0].packed_kv_slots;
      LOG_FIRST_N(INFO, 2) << "V41_W5H_DP8_REUSE_PACKED_KV_ACTIVE layer=" << config_.layer
                           << " local_reqs=" << local_reqs;
    } else if (direct_paged_dp8_read && config_.mode != DeepseekV41AttentionMode::SWA &&
               local_extra.has_value()) {
      std::vector<torch::Tensor> local_key_tables;
      local_key_tables.reserve(local_reqs);
      for (int64_t lr = 0; lr < local_reqs; ++lr) {
        local_key_tables.push_back(runtime[r0 + lr].key_table);
      }
      const int64_t dp8_committed = runtime[r0].decode_capacity / config_.ratio;
      std::tie(local_rows, local_picks, local_slots) =
          kernel::musa::deepseek_v41_swa_verify_read_batched_paged(
              cache.swa, local_kv_c, local_swa_table, local_positions, config_.window,
              runtime[r0].key, local_key_tables, dp8_committed, local_extra.value(),
              config_.ratio);  // W8O_SWA_RATIO_1
      LOG_FIRST_N(INFO, 2) << "V41_W5H_DP8_DIRECT_PAGED_KEY_ACTIVE layer=" << config_.layer
                           << " committed=" << dp8_committed;
      if (reuse_packed_dp8) {
        runtime[r0].packed_kv_source_layer = config_.source_layer;
        runtime[r0].packed_kv_topk_layer = runtime[r0].topk_layer;
        runtime[r0].packed_kv_num_reqs = local_reqs;
        runtime[r0].packed_kv_per_req_q = per_req_q;
        runtime[r0].packed_kv_rows_per_req = local_rows.size(0) / local_reqs;
        runtime[r0].packed_kv_rows = local_rows;
        runtime[r0].packed_kv_picks = local_picks;
        runtime[r0].packed_kv_slots = local_slots;
        runtime[r0].packed_kv_all_fit =
            config_.short_context_indexer && runtime[r0].decode_capacity > 0 &&
            dp8_committed <= config_.index_topk;
      }
    } else {
      std::tie(local_rows, local_picks, local_slots) =
          kernel::musa::deepseek_v41_swa_verify_read_batched(cache.swa,
                                                             local_kv_c,
                                                             local_swa_table,
                                                             local_positions,
                                                             config_.window,
                                                             local_comp_views,
                                                             local_extra);
      if (reuse_packed_dp8 && config_.mode != DeepseekV41AttentionMode::SWA) {
        runtime[r0].packed_kv_source_layer = config_.source_layer;
        runtime[r0].packed_kv_topk_layer = runtime[r0].topk_layer;
        runtime[r0].packed_kv_num_reqs = local_reqs;
        runtime[r0].packed_kv_per_req_q = per_req_q;
        runtime[r0].packed_kv_rows_per_req = local_rows.size(0) / local_reqs;
        runtime[r0].packed_kv_rows = local_rows;
        runtime[r0].packed_kv_picks = local_picks;
        runtime[r0].packed_kv_slots = local_slots;
        runtime[r0].packed_kv_all_fit =
            config_.short_context_indexer && runtime[r0].decode_capacity > 0 &&
            (runtime[r0].decode_capacity / config_.ratio) <= config_.index_topk;
      }
    }
    const torch::Tensor local_attended =
        kernel::musa::deepseek_v41_mate_sparse_attention_prepared(
            local_query,
            local_rows,
            local_picks,
            weights_.sink,
            config_.scale,
            config_.sparse_library_path);
    // 5) Gather slots (<=192 bytes!) and commit ALL num_reqs SWA KV identically.
    torch::Tensor ls_c = local_slots.contiguous();
    torch::Tensor all_slots;
    if (auto cag = musa_allgather_custom(ep_group, ls_c)) {
      all_slots = cag->flatten(0, 1);
    } else {
      all_slots = ep_group->allgather_base_sync(ls_c).flatten(0, 1);
    }
    kernel::musa::deepseek_v4_scatter_cache(cache.swa, all_slots, all_kv);
    LOG_FIRST_N(INFO, 2)
        << "V41_D3_DP8_ATTN_ACTIVE layer=" << config_.layer
        << " num_reqs=" << num_reqs << " local_reqs=" << local_reqs
        << " local_toks=" << local_toks;
    return projection_.project_output(local_attended, local_positions, rope_table);
  }

  torch::Tensor forward_batched_decode(
      const torch::Tensor& hidden,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      const std::vector<int64_t>& context_lengths,
      std::vector<DeepseekV41AttentionRuntime>& runtime,
      ProcessGroup* tp_group = nullptr,
      bool skip_tp8_allreduce = false) {
    const DeepseekV41ProfileRange range("V41/Attention/batched_decode");
    const int64_t num_reqs = static_cast<int64_t>(context_lengths.size());
    CHECK_GT(num_reqs, 1);
    CHECK_LE(num_reqs, 64);
    CHECK_EQ(hidden.size(0) % num_reqs, 0);
    const int64_t per_req_q = hidden.size(0) / num_reqs;
    CHECK_GE(per_req_q, 1);
    CHECK_LE(per_req_q, 16);
    CHECK_EQ(positions.numel(), hidden.size(0));
    CHECK_EQ(swa_table.dim(), 2);
    CHECK_EQ(swa_table.size(0), num_reqs);
    for (const auto& table : {key_table, index_table}) {
      if (table.defined()) {
        CHECK_EQ(table.dim(), 2);
        CHECK_EQ(table.size(0), num_reqs);
      }
    }
    CHECK_EQ(runtime.size(), static_cast<size_t>(num_reqs));
    static const bool batched_tp8_slice =
        util::get_bool_env("XLLM_DSV41_BATCHED_DECODE_TP8_SLICE", true);
    static const int64_t tp8_max_rows =
        util::get_int_env("XLLM_DSV41_DECODE_TP8_MAX_ROWS", 96);
    const bool use_tp8_h8 =
        batched_tp8_slice && decode_h8_enabled_ &&
        runtime[0].decode_capacity > 0 && hidden.size(0) <= tp8_max_rows;
    torch::Tensor query;
    torch::Tensor current_kv;
    torch::Tensor qr;
    static const bool l2_prof_en =
        util::get_bool_env("XLLM_V41_L2_ATTN_PROF", false);
    static bool l2_prof_done = false;
    bool do_l2_prof = false;
    // W8A_L2_MULTI_B_PROF
    static const int64_t l2_prof_b =
        util::get_int_env("XLLM_V41_SUBOP_PROF_B", 4);
    static uint32_t l2_prof_mask = 0u;
    const bool l2_layer_ok = (config_.layer == 2 || (l2_prof_b == 0 && config_.layer == 24));
    const int l2_b_slot = (num_reqs == 1) ? 0 : (num_reqs == 2) ? 1 : (num_reqs == 4) ? 2 : (num_reqs == 8) ? 3 : (num_reqs == 16) ? 4 : -1;
    const uint32_t l2_bit = (l2_b_slot >= 0) ? (1u << (l2_b_slot + (config_.layer == 24 ? 5 : 0))) : 0u;
    const bool l2_b_ok = (l2_prof_b > 0) ? (!l2_prof_done && num_reqs == l2_prof_b)
                                         : (l2_bit != 0u && ((l2_prof_mask & l2_bit) == 0u));
    if (l2_prof_en && l2_layer_ok && l2_b_ok &&
        runtime[0].decode_capacity > 4096) {
      musaStreamCaptureStatus st_cap = musaStreamCaptureStatusNone;
      musaStreamIsCapturing(
          c10::musa::getCurrentMUSAStream(hidden.get_device()).stream(), &st_cap);
      if (st_cap == musaStreamCaptureStatusNone) {
        if (l2_prof_b > 0) l2_prof_done = true;
        else l2_prof_mask |= l2_bit;
        do_l2_prof = true;
      }
    }
    auto l2_mark = [&](musaEvent_t& ev) {
      if (do_l2_prof) {
        musaEventCreate(&ev);
        musaEventRecord(ev, c10::musa::getCurrentMUSAStream(hidden.get_device()).stream());
      }
    };
    musaEvent_t l2_e0 = nullptr, l2_e1 = nullptr, l2_e2 = nullptr, l2_e3 = nullptr,
                l2_e4 = nullptr, l2_e5 = nullptr, l2_e6 = nullptr, l2_e7 = nullptr;
    l2_mark(l2_e0);
    if (use_tp8_h8) {
      std::tie(query, current_kv, qr) =
          projection_.prepare_tp8_decode(hidden, positions, rope_table);
      LOG_FIRST_N(INFO, 2)
          << "V41_W5A_BATCHED_TP8_SLICE_ACTIVE layer=" << config_.layer
          << " reqs=" << num_reqs << " rows=" << hidden.size(0);
    } else {
      std::tie(query, current_kv, qr) = projection_.prepare(
          hidden, positions, rope_table, /*static_verify=*/runtime[0].decode_capacity > 0);
    }
    static const bool enable_batched_hoist =
        util::get_bool_env("XLLM_DSV41_BATCHED_DECODE_HOIST", true);
    static const bool w6b_tp8_comp =
        util::get_bool_env("XLLM_DSV41_W6B_TP8_COMPRESSOR", true);
    static const bool w6b_local_idx_prep =
        util::get_bool_env("XLLM_DSV41_W6B_LOCAL_IDX_PREP", true);
    static const bool tp_shard_idx_pre =
        util::get_bool_env("XLLM_DSV41_TP_SHARD_DECODE_INDEXER", true);
    static const bool tp_shard_all_pre =
        util::get_bool_env("XLLM_DSV41_TP_SHARD_DECODE_INDEXER_ALL", true);
    torch::Tensor pre_comp_fused;
    torch::Tensor pre_comp_values;
    torch::Tensor pre_comp_scores;
    torch::Tensor pre_index_query;
    torch::Tensor pre_head_weights;
    bool pre_idx_is_local = false;
    int64_t pre_idx_tok0 = 0;
    int64_t pre_idx_local_toks = 0;
    if (enable_batched_hoist) {
      if (config_.mode == DeepseekV41AttentionMode::FULL) {
        static const bool w6j_bf16_f32_comp =
            util::get_bool_env("XLLM_DSV41_W6J_BF16_F32_COMPRESSOR", true);
        static const bool w6f_fused_comp =
            util::get_bool_env("XLLM_DSV41_W6F_FUSED_COMPRESSOR_BATCHED", true);
        if (config_.ratio == 1) {
          pre_comp_values =
              torch::linear(hidden, weights_.compressor_kv).contiguous();
        } else {
          if (w6j_bf16_f32_comp && compressor_kv_gate_bf16_.defined() &&
              hidden.scalar_type() == torch::kBFloat16 &&
              // W8A_ATTN_HIDDEN_128
              hidden.size(0) > 0 && hidden.size(0) <= 128) {
            {
              kernel::musa::TvmffiStreamGuard stream_guard(hidden.device());
              pre_comp_fused = kernel::musa::deepseek_v4_gate_bf16_fp32(
                  hidden, compressor_kv_gate_bf16_, std::nullopt);
            }
            if (pre_comp_fused.defined()) {
              LOG_FIRST_N(INFO, 2) << "V41_W6J_BF16_F32_COMPRESSOR_ACTIVE layer=" << config_.layer
                                   << " rows=" << hidden.size(0);
            }
          }
          if (pre_comp_fused.defined()) {
            // handled by W6J BF16->FP32 Tensor Core compressor
          } else if (w6f_fused_comp && hidden.scalar_type() == torch::kBFloat16 &&
                   hidden.size(0) > 0 && hidden.size(0) <= 32 &&
                   (hidden.size(1) % 4) == 0 &&
                   weights_.compressor_kv.scalar_type() == torch::kFloat32 &&
                   weights_.compressor_gate.has_value() &&
                   weights_.compressor_gate->scalar_type() == torch::kFloat32) {
          std::tie(pre_comp_values, pre_comp_scores) =
              kernel::musa::v13_compressor_kv_gate_fp32(
                  hidden, weights_.compressor_kv, weights_.compressor_gate.value());
          LOG_FIRST_N(INFO, 2) << "V41_W6F_FUSED_COMPRESSOR_ACTIVE layer=" << config_.layer
                               << " rows=" << hidden.size(0);
        } else if (w6b_tp8_comp && tp_group != nullptr &&
                   tp_group->world_size() == 8 &&
                   compressor_kv_gate_tp8_.defined()) {
          const torch::Tensor hidden_fp32 = hidden.to(torch::kFloat32);
          torch::Tensor local_fused =
              torch::linear(hidden_fp32, compressor_kv_gate_tp8_).contiguous();
          torch::Tensor ag;
          if (auto cag = musa_allgather_custom(tp_group, local_fused)) {
            ag = cag->reshape({8, hidden.size(0), local_fused.size(1)});
          } else {
            ag = tp_group->allgather_base_sync(local_fused)
                     .reshape({8, hidden.size(0), local_fused.size(1)});
          }
          const int64_t half_ch = compressor_kv_gate_weight_.size(0) / 2;
          pre_comp_values =
              ag.narrow(0, 0, 4).permute({1, 0, 2}).reshape({hidden.size(0), half_ch}).contiguous();
          pre_comp_scores =
              ag.narrow(0, 4, 4).permute({1, 0, 2}).reshape({hidden.size(0), half_ch}).contiguous();
          LOG_FIRST_N(INFO, 2) << "V41_W6B_TP8_COMPRESSOR_ACTIVE layer=" << config_.layer
                               << " rows=" << hidden.size(0);
        } else if (compressor_kv_gate_weight_.defined()) {
          const torch::Tensor hidden_fp32 = hidden.to(torch::kFloat32);
          const torch::Tensor fused =
              torch::linear(hidden_fp32, compressor_kv_gate_weight_);
          const auto chunks = fused.chunk(2, 1);
          pre_comp_values = chunks[0].contiguous();
          pre_comp_scores = chunks[1].contiguous();
        } else {
          const torch::Tensor hidden_fp32 = hidden.to(torch::kFloat32);
          pre_comp_values =
              torch::linear(hidden_fp32, weights_.compressor_kv).contiguous();
          pre_comp_scores =
              torch::linear(hidden_fp32, weights_.compressor_gate.value())
                  .contiguous();
        }
        }
      }
      if (config_.mode != DeepseekV41AttentionMode::SWA &&
          indexer_ != nullptr) {
        const int64_t u_cap0 = runtime[0].decode_capacity;
        bool same_cap0 = (u_cap0 > 0);
        bool any_needs_indexer = false;
        for (int64_t row = 0; row < num_reqs; ++row) {
          if (runtime[row].decode_capacity != u_cap0) same_cap0 = false;
          const bool static_decode = runtime[row].decode_capacity > 0;
          const int64_t committed =
              (static_decode ? runtime[row].decode_capacity
                             : context_lengths[row]) /
              config_.ratio;
          const bool all_fit =
              config_.short_context_indexer && static_decode &&
              committed <= config_.index_topk &&
              (committed + config_.candidate_block_size - 1) /
                      config_.candidate_block_size <=
                  config_.candidate_blocks;
          if (!all_fit) {
            any_needs_indexer = true;
          }
        }
        if (any_needs_indexer) {
          // W8N_PRE_IDX_SHARD_Q16
          if (w6b_local_idx_prep && same_cap0 && num_reqs <= 64 &&
              per_req_q <= 16 && indexer_->has_decode_fast_indexer() &&
              tp_group != nullptr && tp_group->world_size() > 1) {
            const int64_t world = tp_group->world_size();
            const int64_t rank = tp_group->rank();
            static const bool w7b_paged_idx_b8_pre =
                util::get_bool_env("XLLM_DSV41_W7B_PAGED_IDX_B8", false);
            if (tp_shard_idx_pre && num_reqs >= world &&
                ((num_reqs % world == 0) || w7b_paged_idx_b8_pre)) {
              const int64_t lreqs = (num_reqs + world - 1) / world;
              const int64_t r0 = rank * lreqs;
              if (r0 + lreqs <= num_reqs) {
                pre_idx_tok0 = r0 * per_req_q;
                pre_idx_local_toks = lreqs * per_req_q;
                pre_idx_is_local = true;
              } else if (r0 >= num_reqs) {
                pre_idx_tok0 = 0;
                pre_idx_local_toks = lreqs * per_req_q;
                pre_idx_is_local = true;
              }
            } else if (tp_shard_all_pre && world == 8 &&
                       (per_req_q == 6 || per_req_q == 8 || per_req_q == 10 || per_req_q == 12 || per_req_q == 16) && num_reqs == 4) {
              // W8W_Q10_SHARD_SUPPORT
              const int64_t q_step = per_req_q / 2;
              pre_idx_tok0 = (rank / 2) * per_req_q + (rank % 2) * q_step;
              pre_idx_local_toks = q_step;
              pre_idx_is_local = true;
            } else if (tp_shard_all_pre && world == 8 &&
                       (per_req_q == 6 || per_req_q == 8 || per_req_q == 10 || per_req_q == 12 || per_req_q == 16) && num_reqs == 3) {
              const int64_t q_step = per_req_q / 2;
              const int64_t r_id = (rank < 6) ? (rank / 2) : 0;
              const int64_t q_off = (rank < 6) ? ((rank % 2) * q_step) : 0;
              pre_idx_tok0 = r_id * per_req_q + q_off;
              pre_idx_local_toks = q_step;
              pre_idx_is_local = true;
            } else if (tp_shard_all_pre && world == 8 &&
                       (per_req_q == 6 || per_req_q == 8 || per_req_q == 10 || per_req_q == 12 || per_req_q == 16) && num_reqs == 2) {
              const int64_t r_id = rank / 4;
              const int64_t slot = rank % 4;
              const int64_t q_step = (per_req_q == 16) ? 4 : ((per_req_q == 12 || per_req_q == 10) ? 3 : 2);
              const int64_t q_off = (per_req_q == 16)
                  ? (slot * 4)
                  : ((per_req_q == 12)
                         ? (slot * 3)
                         : ((per_req_q == 10)
                                ? ((slot < 3) ? (slot * 3) : 7)
                                : ((slot < (per_req_q / 2)) ? (slot * 2) : 0)));
              pre_idx_tok0 = r_id * per_req_q + q_off;
              pre_idx_local_toks = q_step;
              pre_idx_is_local = true;
            }
          }
          if (pre_idx_is_local) {
            std::tie(pre_index_query, pre_head_weights) = indexer_->prepare_query(
                hidden.narrow(0, pre_idx_tok0, pre_idx_local_toks),
                qr.narrow(0, pre_idx_tok0, pre_idx_local_toks),
                positions.narrow(0, pre_idx_tok0, pre_idx_local_toks),
                rope_table);
            LOG_FIRST_N(INFO, 2) << "V41_W6B_LOCAL_IDX_PREP_ACTIVE layer=" << config_.layer
                                 << " local_toks=" << pre_idx_local_toks;
          } else {
            std::tie(pre_index_query, pre_head_weights) =
                indexer_->prepare_query(hidden, qr, positions, rope_table);
          }
        }
      }
      l2_mark(l2_e1);
      if (pre_comp_fused.defined() || pre_comp_values.defined() || pre_index_query.defined()) {
        LOG_FIRST_N(INFO, 2)
            << "Native V4.1 batched decode hoist active: layer="
            << config_.layer << " reqs=" << num_reqs
            << " per_req_q=" << per_req_q
            << " comp=" << pre_comp_values.defined()
            << " idx_q=" << pre_index_query.defined();
      }
    }
    const auto table_row = [](const torch::Tensor& table, int64_t row) {
      return table.defined() ? table.narrow(0, row, 1) : torch::Tensor{};
    };
    const auto opt_slice = [](const torch::Tensor& tensor,
                              int64_t off,
                              int64_t len) {
      return tensor.defined() ? tensor.narrow(0, off, len) : torch::Tensor{};
    };
    static const bool enable_batched_sparse_attn =
        util::get_bool_env("XLLM_DSV41_BATCHED_SPARSE_ATTN", true);
    bool all_static_zero_floor =
        enable_batched_sparse_attn && config_.verify_fused_swa_read &&
        !config_.sparse_library_path.empty() && hidden.size(0) <= 512;
    if (all_static_zero_floor) {
      for (int64_t row = 0; row < num_reqs; ++row) {
        if (runtime[row].decode_capacity <= 0 ||
            runtime[row].swa_replay_start != 0) {
          all_static_zero_floor = false;
          break;
        }
      }
    }
    if (all_static_zero_floor) {
      LOG_FIRST_N(INFO, 2)
          << "V41_BATCHED_SPARSE_ATTN layer=" << config_.layer
          << " mode=" << static_cast<int>(config_.mode)
          << " reqs=" << num_reqs << " per_req_q=" << per_req_q;
      std::vector<torch::Tensor> comp_views;
      std::optional<torch::Tensor> all_extra;
      if (config_.mode != DeepseekV41AttentionMode::SWA) {
        static const bool enable_batched_indexer =
            util::get_bool_env("XLLM_DSV41_BATCHED_INDEXER_SCORE", true);
        const int64_t uniform_cap = runtime[0].decode_capacity;
        bool all_same_cap = true;
        for (int64_t row = 1; row < num_reqs; ++row) {
          if (runtime[row].decode_capacity != uniform_cap) {
            all_same_cap = false;
            break;
          }
        }
        // W8N_BATCH_IDX_Q16
        const bool can_batch_indexer =
            enable_batched_indexer && all_same_cap && num_reqs <= 64 &&
            per_req_q <= 16 &&
            (indexer_ == nullptr ||
             (indexer_->has_decode_fast_indexer() && pre_index_query.defined() &&
              pre_head_weights.defined()));
        if (can_batch_indexer) {
          // 1) Source layers publish new compressed KV/Index rows on main_stream.
          if (config_.mode == DeepseekV41AttentionMode::FULL) {
            static const bool w6b_batch_pub =
                util::get_bool_env("XLLM_DSV41_W6B_BATCHED_PUBLISH", true);
            static const bool w6j_batch_pub_fused =
                util::get_bool_env("XLLM_DSV41_W6J_BATCHED_PUBLISH_FUSED", true);
            bool all_static_pub = (num_reqs > 1 && (per_req_q == 4 || per_req_q == 6 || per_req_q == 8 || per_req_q == 10 || per_req_q == 12 || per_req_q == 16) && indexer_ != nullptr);  // W8X_Q4_PUB
            if (all_static_pub) {
              for (int64_t r = 0; r < num_reqs; ++r) {
                if (runtime[r].decode_capacity <= 0) {
                  all_static_pub = false;
                  break;
                }
              }
            }
            const bool can_w6j_pub_r2 =
                w6b_batch_pub && w6j_batch_pub_fused && all_static_pub &&
                config_.ratio == 2 && pre_comp_fused.defined() &&
                weights_.compressor_kv.size(0) == 512 &&
                cache.compressor_kv_state.has_value() &&
                cache.compressor_score_state.has_value() &&
                swa_table.size(0) == num_reqs &&
                key_table.size(0) == num_reqs &&
                index_table.size(0) == num_reqs;
            const bool can_w6j_pub_r1 =
                w6b_batch_pub && w6j_batch_pub_fused && all_static_pub &&
                config_.ratio == 1 && pre_comp_values.defined() &&
                key_table.size(0) == num_reqs &&
                index_table.size(0) == num_reqs;
            // W8O_BATCHED_PUB_TREE2B
            if (can_w6j_pub_r2 || can_w6j_pub_r1) {
              static const bool w9z_fused_pp_pub =
                  util::get_bool_env("XLLM_DSV41_W9Z_FUSED_PAIR_POOL_PUB", false);
              if (w9z_fused_pp_pub && can_w6j_pub_r2 && indexer_ != nullptr &&
                  indexer_->has_key_weights() &&
                  pre_comp_fused.scalar_type() == torch::kFloat32 &&
                  weights_.compressor_norm.scalar_type() == torch::kBFloat16 &&
                  rope_table.scalar_type() == torch::kFloat32 &&
                  positions.scalar_type() == torch::kInt64 &&
                  cache.key.size(2) == 512 && cache.index.size(2) == 128) {
                auto kv_st = cache.compressor_kv_state.value();
                auto sc_st = cache.compressor_score_state.value();
                torch::Tensor idx_c = cache.index;
                torch::Tensor key_c = cache.key;
                kernel::musa::v13_w9z_fused_pair_pool_pub_scatter(
                    pre_comp_fused, swa_table, kv_st, sc_st, positions,
                    weights_.compressor_norm, indexer_->wk_weight(), indexer_->k_norm_weight(),
                    rope_table, key_c, key_table, idx_c, index_table,
                    cache.swa.size(1), num_reqs, per_req_q,
                    config_.epsilon, indexer_->epsilon());
                LOG_FIRST_N(INFO, 4) << "V41_W9Z_FUSED_PAIR_POOL_PUB_ACTIVE layer=" << config_.layer
                                     << " reqs=" << num_reqs << " q=" << per_req_q;
              } else {
              torch::Tensor all_lat, all_rope_starts, all_scatter_starts;
              int64_t rows_per_req = per_req_q / config_.ratio;
              if (can_w6j_pub_r2) {
                auto kv_st = cache.compressor_kv_state.value();
                auto sc_st = cache.compressor_score_state.value();
                std::tie(all_lat, all_rope_starts, all_scatter_starts) =
                    kernel::musa::deepseek_v41_pair_pool_verify_batched_norm_tree(
                        pre_comp_fused,
                        swa_table,
                        kv_st,
                        sc_st,
                        positions,
                        weights_.compressor_norm,
                        config_.epsilon,
                        cache.swa.size(1),
                        num_reqs,
                        per_req_q);
              } else {
                all_lat = deepseek_v41_rms_norm(
                    pre_comp_values.contiguous(), weights_.compressor_norm, config_.epsilon);
                all_rope_starts = positions.contiguous();
                all_scatter_starts = (per_req_q == 4 || per_req_q == 6 || per_req_q == 8 || per_req_q == 10 || per_req_q == 12 || per_req_q == 16)  // W8X_Q4_SCAT
                    ? kernel::musa::v13_w8o_linear_scatter_starts(positions, num_reqs, per_req_q)
                    : all_rope_starts;
              }
              static const bool w9y_fused_pub =
                  util::get_bool_env("XLLM_DSV41_W9Y_FUSED_PUB_SCATTER", false);
              if (w9y_fused_pub && indexer_ != nullptr && indexer_->has_key_weights() &&
                  all_lat.size(1) == 512 && all_lat.scalar_type() == torch::kBFloat16 &&
                  rope_table.scalar_type() == torch::kFloat32 &&
                  cache.key.size(2) == 512 && cache.index.size(2) == 128 &&
                  all_rope_starts.scalar_type() == torch::kInt64 &&
                  all_scatter_starts.scalar_type() == torch::kInt64) {
                torch::Tensor idx_c = cache.index;
                torch::Tensor key_c = cache.key;
                kernel::musa::v13_w9y_fused_pub_key_idx_scatter(
                    all_lat,
                    indexer_->wk_weight(),
                    indexer_->k_norm_weight(),
                    all_rope_starts,
                    all_scatter_starts,
                    rope_table,
                    key_c,
                    key_table,
                    idx_c,
                    index_table,
                    config_.ratio,
                    num_reqs,
                    rows_per_req,
                    indexer_->epsilon());
                LOG_FIRST_N(INFO, 4) << "V41_W9Y_FUSED_PUB_SCATTER_ACTIVE layer=" << config_.layer
                                     << " ratio=" << config_.ratio << " G=" << all_lat.size(0);
              } else {
                const torch::Tensor all_idx_vals =
                    indexer_->prepare_key(all_lat, all_rope_starts, rope_table);
                const torch::Tensor all_key_vals =
                    kernel::musa::deepseek_v41_rope_fp4_quant(
                        all_lat, all_rope_starts, rope_table, /*group_size=*/16, /*e4m3_scale=*/true);
                torch::Tensor idx_c = cache.index;
                torch::Tensor key_c = cache.key;
                kernel::musa::v13_w6j_batched_paged_scatter_2caches(
                    idx_c, index_table, all_idx_vals,
                    key_c, key_table, all_key_vals,
                    all_scatter_starts, config_.ratio, num_reqs, rows_per_req);
              }
              }  // end !w9z_fused_pp_pub
              for (int64_t row = 0; row < num_reqs; ++row) {
                auto& rt = runtime[row];
                rt.key_read.reset();
                rt.index_read.reset();
                rt.materialized_committed = -1;
                rt.key = cache.key;
                rt.key_table = table_row(key_table, row);
                rt.index = cache.index;
                rt.index_table = table_row(index_table, row);
                rt.ratio = config_.ratio;
                rt.source_layer = config_.layer;
                rt.topk = torch::Tensor{};
                rt.topk_layer = -1;
              }
              LOG_FIRST_N(INFO, 2) << "V41_W6J_FUSED_BATCHED_PUBLISH_ACTIVE layer=" << config_.layer
                                   << " ratio=" << config_.ratio
                                   << " reqs=" << num_reqs;
            } else {
            if (pre_comp_fused.defined() && !pre_comp_values.defined()) {
              const auto ch = pre_comp_fused.chunk(2, 1);
              pre_comp_values = ch[0].contiguous();
              pre_comp_scores = ch[1].contiguous();
            }
            if (w6b_batch_pub && num_reqs > 1 && pre_comp_values.defined() &&
                indexer_ != nullptr) {
              auto compressor = make_compressor(cache);
              std::vector<torch::Tensor> latents;
              std::vector<torch::Tensor> starts_list;
              std::vector<int64_t> counts_n;
              latents.reserve(num_reqs);
              starts_list.reserve(num_reqs);
              counts_n.reserve(num_reqs);
              int64_t total_n = 0;
              for (int64_t row = 0; row < num_reqs; ++row) {
                CHECK_GE(context_lengths[row], per_req_q);
                const int64_t off = row * per_req_q;
                const int64_t start_pos = context_lengths[row] - per_req_q;
                auto [lat, st] =
                    runtime[row].decode_capacity > 0
                        ? compressor.forward_static_projected(
                              hidden.narrow(0, off, per_req_q),
                              pre_comp_values.narrow(0, off, per_req_q),
                              opt_slice(pre_comp_scores, off, per_req_q),
                              positions.narrow(0, off, per_req_q),
                              start_pos % 2 == 1,
                              table_row(swa_table, row))
                        : compressor.forward_projected(
                              hidden.narrow(0, off, per_req_q),
                              pre_comp_values.narrow(0, off, per_req_q),
                              opt_slice(pre_comp_scores, off, per_req_q),
                              start_pos,
                              table_row(swa_table, row));
                const int64_t n = lat.size(0);
                counts_n.push_back(n);
                total_n += n;
                if (n > 0) {
                  latents.push_back(std::move(lat));
                  starts_list.push_back(std::move(st));
                }
              }
              torch::Tensor all_idx_vals, all_key_vals, all_starts;
              if (total_n > 0) {
                const torch::Tensor all_lat = torch::cat(latents, 0).contiguous();
                all_starts = torch::cat(starts_list, 0).contiguous();
                all_idx_vals = indexer_->prepare_key(all_lat, all_starts, rope_table);
                all_key_vals = kernel::musa::deepseek_v41_rope_fp4_quant(
                    all_lat, all_starts, rope_table, /*group_size=*/16, /*e4m3_scale=*/true);
              }
              DeepseekV41TokenCache idx_cache(cache.index);
              DeepseekV41TokenCache key_cache(cache.key);
              int64_t cursor = 0;
              for (int64_t row = 0; row < num_reqs; ++row) {
                const int64_t n = counts_n[row];
                const torch::Tensor kt = table_row(key_table, row);
                const torch::Tensor it = table_row(index_table, row);
                if (n > 0) {
                  const torch::Tensor st_r = all_starts.narrow(0, cursor, n);
                  idx_cache.commit(all_idx_vals.narrow(0, cursor, n), st_r, it, config_.ratio);
                  key_cache.commit(all_key_vals.narrow(0, cursor, n), st_r, kt, config_.ratio);
                  cursor += n;
                }
                auto& rt = runtime[row];
                rt.key_read.reset();
                rt.index_read.reset();
                rt.materialized_committed = -1;
                rt.key = cache.key;
                rt.key_table = kt;
                rt.index = cache.index;
                rt.index_table = it;
                rt.ratio = config_.ratio;
                rt.source_layer = config_.layer;
                rt.topk = torch::Tensor{};
                rt.topk_layer = -1;
              }
              LOG_FIRST_N(INFO, 2) << "V41_W6B_BATCHED_PUBLISH_ACTIVE layer=" << config_.layer
                                   << " reqs=" << num_reqs << " total_n=" << total_n;
            } else {
              for (int64_t row = 0; row < num_reqs; ++row) {
                CHECK_GE(context_lengths[row], per_req_q);
                const int64_t off = row * per_req_q;
                publish(hidden.narrow(0, off, per_req_q),
                        positions.narrow(0, off, per_req_q),
                        rope_table,
                        cache,
                        table_row(swa_table, row),
                        table_row(key_table, row),
                        table_row(index_table, row),
                        context_lengths[row] - per_req_q,
                        runtime[row],
                        opt_slice(pre_comp_values, off, per_req_q),
                        opt_slice(pre_comp_scores, off, per_req_q));
              }
            }
            }
          }
          // 2) Ensure materialized read views exist (W6A: only materialize local rank's index_views!).
          const int64_t committed = uniform_cap / config_.ratio;
          const bool all_fit_pre =
              indexer_ != nullptr && config_.short_context_indexer &&
              committed <= config_.index_topk &&
              (committed + config_.candidate_block_size - 1) /
                      config_.candidate_block_size <=
                  config_.candidate_blocks;
          static const bool tp_shard_idx =
              util::get_bool_env("XLLM_DSV41_TP_SHARD_DECODE_INDEXER", true);
          static const bool tp_shard_all =
              util::get_bool_env("XLLM_DSV41_TP_SHARD_DECODE_INDEXER_ALL", true);
          static const bool w6_local_idx_mat =
              util::get_bool_env("XLLM_DSV41_W6_LOCAL_INDEX_MATERIALIZE", true);
          static const bool lazy_dyn_vis_bd =
              util::get_bool_env("XLLM_DSV41_W5V_LAZY_DYN_VIS", true);
          // W7B_D1_USE_PAGED_WMMA_B8: paged cand-skip WMMA indexer + general B>=8 sharding
          static const bool w7b_paged_idx_b8 =
              util::get_bool_env("XLLM_DSV41_W7B_PAGED_IDX_B8", false);
          const bool do_tp_shard_req =
              !all_fit_pre && tp_shard_idx && tp_group != nullptr &&
              tp_group->world_size() > 1 &&
              num_reqs >= tp_group->world_size() &&
              ((num_reqs % tp_group->world_size() == 0) || w7b_paged_idx_b8);
          // W8A_DO_TP_SHARD_Q8
          const bool do_tp_shard_q4 =
              !all_fit_pre && !do_tp_shard_req && tp_shard_all && tp_group != nullptr &&
              tp_group->world_size() == 8 && num_reqs == 4 &&
              (per_req_q == 6 || per_req_q == 8 || per_req_q == 10 || per_req_q == 12 || per_req_q == 16);
          const bool do_tp_shard_q3 =
              !all_fit_pre && !do_tp_shard_req && tp_shard_all && tp_group != nullptr &&
              tp_group->world_size() == 8 && num_reqs == 3 &&
              (per_req_q == 6 || per_req_q == 8 || per_req_q == 10 || per_req_q == 12 || per_req_q == 16);
          const bool do_tp_shard_q2 =
              !all_fit_pre && !do_tp_shard_req && tp_shard_all && tp_group != nullptr &&
              tp_group->world_size() == 8 && num_reqs == 2 &&
              (per_req_q == 6 || per_req_q == 8 || per_req_q == 10 || per_req_q == 12 || per_req_q == 16);
          static const bool w6f_paged_wmma_bd =
              util::get_bool_env("XLLM_DSV41_W6F_PAGED_WMMA_INDEXER_BATCHED", true);
          const bool use_paged_wmma_idx =
              w6f_paged_wmma_bd &&
              (do_tp_shard_q4 || do_tp_shard_q3 || do_tp_shard_q2 ||
               (w7b_paged_idx_b8 && do_tp_shard_req)) &&
              indexer_ != nullptr && runtime[0].index.defined() &&
              runtime[0].index.scalar_type() == torch::kBFloat16 &&
              runtime[0].index.size(2) == 128;
          std::vector<torch::Tensor> index_views;
          if (indexer_ != nullptr) {
            index_views.resize(num_reqs);
          }
          comp_views.reserve(num_reqs);
          for (int64_t row = 0; row < num_reqs; ++row) {
            auto& rt = runtime[row];
            CHECK_EQ(rt.source_layer, config_.source_layer);
            CHECK_EQ(rt.ratio, config_.ratio);
            static const bool direct_paged_bd1 =
                util::get_bool_env("XLLM_DSV41_DECODE_DIRECT_PAGED_KEY_READ", true);
            bool need_idx_row = (indexer_ != nullptr) && !all_fit_pre;
            if (need_idx_row && w6_local_idx_mat) {
              if (do_tp_shard_q4) {
                need_idx_row = (row == tp_group->rank() / 2);
              } else if (do_tp_shard_q3) {
                need_idx_row = (row == (tp_group->rank() < 6 ? tp_group->rank() / 2 : 0));
              } else if (do_tp_shard_q2) {
                need_idx_row = (row == tp_group->rank() / 4);
              } else if (do_tp_shard_req) {
                // W7B_D1_NEED_IDX_ROW
                const int64_t lreqs =
                    (num_reqs + tp_group->world_size() - 1) / tp_group->world_size();
                const int64_t r0 = tp_group->rank() * lreqs;
                need_idx_row = (r0 >= num_reqs) ? (row < lreqs)
                                                : (row >= r0 && row < std::min(r0 + lreqs, num_reqs));
              }
            }
            if (!rt.key_read.has_value()) {
              const int64_t off = row * per_req_q;
              const std::optional<torch::Tensor> dynamic_visible =
                  (lazy_dyn_vis_bd && direct_paged_bd1 && (!need_idx_row || use_paged_wmma_idx))
                      ? std::optional<torch::Tensor>{}
                      : std::make_optional(torch::floor_divide(
                            positions.narrow(0, off, 1) + per_req_q,
                            config_.ratio));  // W8O_DYN_VIS_BATCHED
              rt.key_read.emplace(
                  rt.key, rt.key_table, committed, committed, dynamic_visible);
              rt.index_read.emplace(rt.index,
                                    rt.index_table,
                                    committed,
                                    committed,
                                    dynamic_visible);
              rt.materialized_committed = committed;
            }
            CHECK_EQ(rt.materialized_committed, committed);
            if (!direct_paged_bd1) {
              comp_views.push_back(rt.key_read->materialize());
            }
            if (need_idx_row && !use_paged_wmma_idx) {
              index_views[row] = rt.index_read->materialize();
            }
          }
          l2_mark(l2_e2);
          // 3) Single-launch batched indexer score + candidates + radix topk!
          if (indexer_ != nullptr) {
            static const bool w9y_skip_vis_div =
                util::get_bool_env("XLLM_DSV41_W9Y_SKIP_VIS_DIV", false);
            const bool can_skip_vis_div = w9y_skip_vis_div && !all_fit_pre && do_tp_shard_req;
            const torch::Tensor visible_all = can_skip_vis_div
                ? positions
                : (indexer_plan_decode_enabled()
                       ? indexer_plan_visible_dec(positions, runtime[0])
                       : torch::floor_divide(positions + 1, config_.ratio));
            const int64_t vis_ratio_arg = can_skip_vis_div ? config_.ratio : int64_t{0};
            const bool all_fit = all_fit_pre;
            torch::Tensor batched_topk;
            if (all_fit) {
              std::optional<torch::Tensor> pool;
              if (config_.layer > config_.candidate_source &&
                  config_.candidate_source >= 0) {
                std::vector<torch::Tensor> cands;
                cands.reserve(num_reqs);
                for (int64_t row = 0; row < num_reqs; ++row) {
                  CHECK_EQ(runtime[row].candidates_layer,
                           config_.candidate_source);
                  CHECK(runtime[row].candidates.has_value());
                  cands.push_back(*runtime[row].candidates);
                }
                pool = torch::cat(cands, 0);
              }
              auto [indices, cands_out] =
                  DeepseekV41Indexer::select_all_visible(
                      visible_all,
                      committed,
                      config_.candidate_block_size,
                      pool);
              batched_topk = std::move(indices);
              if (config_.layer == config_.candidate_source) {
                for (int64_t row = 0; row < num_reqs; ++row) {
                  runtime[row].candidates =
                      cands_out.narrow(0, row * per_req_q, per_req_q);
                  runtime[row].candidates_layer = config_.layer;
                }
              }
            } else {
              if (do_tp_shard_req) {
                // W7B_D1_SHARD_REQ_BODY: paged cand-skip WMMA + general B>=8 sharding
                const int64_t world = tp_group->world_size();
                const int64_t rank = tp_group->rank();
                const int64_t local_reqs = (num_reqs + world - 1) / world;
                const int64_t r0 = rank * local_reqs;
                const int64_t local_toks = local_reqs * per_req_q;
                const bool exact_slice = (r0 + local_reqs <= num_reqs);
                const bool idle_rank = (r0 >= num_reqs);
                auto req_at = [&](int64_t lr) -> int64_t {
                  return (r0 + lr < num_reqs) ? (r0 + lr) : (lr % num_reqs);
                };
                torch::Tensor local_q, local_w, local_pos, local_vis;
                if (exact_slice) {
                  const int64_t tok0 = r0 * per_req_q;
                  local_q = pre_idx_is_local ? pre_index_query
                                             : pre_index_query.narrow(0, tok0, local_toks);
                  local_w = pre_idx_is_local ? pre_head_weights
                                             : pre_head_weights.narrow(0, tok0, local_toks);
                  local_pos = positions.narrow(0, tok0, local_toks);
                  local_vis = visible_all.narrow(0, tok0, local_toks);
                } else if (idle_rank) {
                  local_q = pre_idx_is_local ? pre_index_query
                                             : pre_index_query.narrow(0, 0, local_toks);
                  local_w = pre_idx_is_local ? pre_head_weights
                                             : pre_head_weights.narrow(0, 0, local_toks);
                  local_pos = positions.narrow(0, 0, local_toks);
                  local_vis = visible_all.narrow(0, 0, local_toks);
                } else {
                  std::vector<torch::Tensor> qs, ws, ps, vs;
                  for (int64_t lr = 0; lr < local_reqs; ++lr) {
                    const int64_t rid = req_at(lr);
                    qs.push_back(pre_index_query.narrow(0, rid * per_req_q, per_req_q));
                    ws.push_back(pre_head_weights.narrow(0, rid * per_req_q, per_req_q));
                    ps.push_back(positions.narrow(0, rid * per_req_q, per_req_q));
                    vs.push_back(visible_all.narrow(0, rid * per_req_q, per_req_q));
                  }
                  local_q = torch::cat(qs, 0);
                  local_w = torch::cat(ws, 0);
                  local_pos = torch::cat(ps, 0);
                  local_vis = torch::cat(vs, 0);
                }
                static const bool w7b_skip_cand =
                    util::get_bool_env("XLLM_DSV41_W5V_SKIP_ALLFIT_CANDIDATES", true);
                const bool cand_all_fit_req =
                    w7b_skip_cand &&
                    ((committed + config_.candidate_block_size - 1) /
                         config_.candidate_block_size <=
                     config_.candidate_blocks);
                std::optional<torch::Tensor> pool;
                if (!cand_all_fit_req && config_.layer > config_.candidate_source &&
                    config_.candidate_source >= 0) {
                  if (local_reqs == 1) {
                    const int64_t rid = req_at(0);
                    CHECK_EQ(runtime[rid].candidates_layer, config_.candidate_source);
                    CHECK(runtime[rid].candidates.has_value());
                    pool = runtime[rid].candidates;
                  } else {
                    std::vector<torch::Tensor> cands;
                    cands.reserve(local_reqs);
                    for (int64_t lr = 0; lr < local_reqs; ++lr) {
                      const int64_t rid = req_at(lr);
                      CHECK_EQ(runtime[rid].candidates_layer, config_.candidate_source);
                      CHECK(runtime[rid].candidates.has_value());
                      cands.push_back(*runtime[rid].candidates);
                    }
                    pool = torch::cat(cands, 0);
                  }
                }
                static const bool w8k_sqmma_dec =
                    util::get_bool_env("XLLM_DSV41_W8K_SQMMA_IDX_DECODE", false);
                torch::Tensor local_scores;
                bool dec_bf16_scores = false;
                if (w8k_sqmma_dec && use_paged_wmma_idx) {
                  torch::Tensor bt_req;
                  if (exact_slice) {
                    bt_req = index_table.narrow(0, r0, local_reqs);
                  } else if (idle_rank && local_reqs <= num_reqs) {
                    bt_req = index_table.narrow(0, 0, local_reqs);
                  } else {
                    std::vector<torch::Tensor> bts;
                    bts.reserve(local_reqs);
                    for (int64_t lr = 0; lr < local_reqs; ++lr) {
                      bts.push_back(runtime[req_at(lr)].index_table);
                    }
                    bt_req = torch::stack(bts, 0);
                  }
                  const torch::Tensor cand_t = pool.has_value() ? *pool : torch::Tensor{};
                  local_scores = kernel::musa::deepseek_v41_sqmma_indexer_score_paged(
                      local_q, runtime[0].index, bt_req,
                      local_w, local_pos, committed, config_.ratio, cand_t, local_reqs);
                  dec_bf16_scores = local_scores.defined();
                }
                if (!local_scores.defined() && use_paged_wmma_idx) {
                  dec_bf16_scores = true;
                  if (local_reqs == 1) {
                    const int64_t rid = req_at(0);
                    const torch::Tensor cand_t = pool.has_value() ? *pool : torch::Tensor{};
                    local_scores = kernel::musa::v13_w6m_indexer_score_paged_cand_bf16(
                        local_q, runtime[rid].index, runtime[rid].index_table,
                        local_w, local_pos, committed, config_.ratio, cand_t);
                  } else {
                    local_scores = torch::empty(
                        {local_toks, committed},
                        local_q.options().dtype(torch::kFloat32));
                    for (int64_t lr = 0; lr < local_reqs; ++lr) {
                      const int64_t rid = req_at(lr);
                      const torch::Tensor cand_t =
                          (!cand_all_fit_req && config_.layer > config_.candidate_source &&
                           config_.candidate_source >= 0 && runtime[rid].candidates.has_value())
                              ? *runtime[rid].candidates
                              : torch::Tensor{};
                      // W7H_4D_ZERO_COPY_IDX_SCORE: Direct write into local_scores slice (no temp alloc/copy).
                      (void)kernel::musa::v13_w6m_indexer_score_paged_cand_bf16(
                          local_q.narrow(0, lr * per_req_q, per_req_q),
                          runtime[rid].index, runtime[rid].index_table,
                          local_w.narrow(0, lr * per_req_q, per_req_q),
                          local_pos.narrow(0, lr * per_req_q, per_req_q),
                          committed, config_.ratio, cand_t,
                          local_scores.narrow(0, lr * per_req_q, per_req_q));
                    }
                  }
                  LOG_FIRST_N(INFO, 4) << "V41_W7B_PAGED_WMMA_IDX_B8 layer=" << config_.layer
                                       << " num_reqs=" << num_reqs
                                       << " local_reqs=" << local_reqs
                                       << " committed=" << committed
                                       << " cand_skip=" << (pool.has_value() ? 1 : 0);
                } else if (!local_scores.defined()) {
                  std::vector<torch::Tensor> local_views;
                  local_views.reserve(local_reqs);
                  for (int64_t lr = 0; lr < local_reqs; ++lr) {
                    local_views.push_back(index_views[req_at(lr)]);
                  }
                  local_scores = indexer_->score_batched(
                      local_q, local_views, local_w, local_pos, committed, config_.ratio);
                }
                // W9R_IDX_FIX_TREE3B_REQ
                static const bool w9_tree_2b_idx_en =
                    util::get_bool_env("XLLM_DSV41_W8O_TREE_2B", false);
                if (w9_tree_2b_idx_en && (per_req_q == 6 || per_req_q == 8 || per_req_q == 10 || per_req_q == 12 || per_req_q == 16) && !idle_rank) {
                  torch::Tensor fix_bt = exact_slice ? index_table.narrow(0, r0, local_reqs) : index_table;
                  const int64_t fix_base = exact_slice ? r0 : 0;
                  kernel::musa::v13_w8o_tree_2b_fix_idx_scores(
                      local_q, runtime[0].index, fix_bt, local_w, positions,
                      local_scores, r0 * per_req_q, local_toks, per_req_q,
                      config_.ratio, committed, fix_base);
                }
                l2_mark(l2_e3);
                if (!cand_all_fit_req && config_.layer == config_.candidate_source) {
                  const torch::Tensor cands_out = indexer_->candidates(
                      local_scores,
                      local_vis,
                      config_.candidate_blocks,
                      config_.candidate_block_size,
                      vis_ratio_arg);
                  for (int64_t lr = 0; lr < local_reqs; ++lr) {
                    const int64_t rid = req_at(lr);
                    runtime[rid].candidates =
                        cands_out.narrow(0, lr * per_req_q, per_req_q);
                    runtime[rid].candidates_layer = config_.layer;
                  }
                }
                l2_mark(l2_e4);
                static const bool short_unpad_b =
                    util::get_bool_env("XLLM_DSV41_SHORT_UNPAD_TOPK", true);
                torch::Tensor local_topk = indexer_->select(
                    local_scores, local_vis, config_.index_topk, pool, vis_ratio_arg, dec_bf16_scores);
                l2_mark(l2_e5);
                const int64_t pad = config_.index_topk - local_topk.size(1);
                CHECK_GE(pad, 0);
                if (pad > 0 && (!short_unpad_b || (local_topk.size(1) % 4 != 0))) {
                  local_topk = torch::cat(
                      {local_topk,
                       torch::full({local_toks, pad}, -1, local_topk.options())},
                      -1);
                }
                const int64_t k_cols = local_topk.size(1);
                torch::Tensor lt_c = local_topk.contiguous();
                torch::Tensor ag_topk;
                static const bool w9x_dec_topk_u16 =
                    util::get_bool_env("XLLM_DSV41_W9X_TOPK_U16_AG", true);
                static const bool w10b_fused_topk_u16_dec =
                    util::get_bool_env("XLLM_DSV41_W10B_FUSED_TOPK_U16_AG", true);
                if (w9x_dec_topk_u16 && committed <= 65534 &&
                    lt_c.scalar_type() == torch::kInt32 && (lt_c.numel() % 4) == 0) {
                  if (w10b_fused_topk_u16_dec && (lt_c.numel() % 8) == 0) {
                    if (auto cag = musa_allgather_topk_u16_custom(tp_group, lt_c)) {
                      ag_topk = cag->reshape({world * local_toks, k_cols});
                      LOG_FIRST_N(INFO, 2) << "V41_W10B_FUSED_DEC_TOPK_U16_AG_ACTIVE layer=" << config_.layer
                                           << " local_toks=" << local_toks << " k_cols=" << k_cols;
                    }
                  }
                  if (!ag_topk.defined()) {
                    torch::Tensor u16 = kernel::musa::v13_w9x_pack_i32_to_u16(lt_c);
                    if (auto cag = musa_allgather_custom(tp_group, u16)) {
                      ag_topk = kernel::musa::v13_w9x_unpack_u16_to_i32(
                          cag->reshape({world * local_toks, k_cols}));
                    }
                  }
                }
                if (!ag_topk.defined()) {
                  if (auto cag = musa_allgather_custom(tp_group, lt_c)) {
                    ag_topk = cag->reshape({world * local_toks, k_cols});
                  } else {
                    ag_topk =
                        tp_group->allgather_base_sync(lt_c)
                            .reshape({world * local_toks, k_cols});
                  }
                }
                batched_topk = (world * local_reqs == num_reqs)
                                   ? std::move(ag_topk)
                                   : ag_topk.narrow(0, 0, num_reqs * per_req_q).contiguous();
              } else if (do_tp_shard_q4) {
                // W8A_Q4_Q3_Q2_BODY: C=4 (per_req_q=6 -> 3/rank, per_req_q=8 -> 4/rank)
                const int64_t rank = tp_group->rank();
                const int64_t q_step = per_req_q / 2;
                const int64_t req_id = rank / 2;
                const int64_t q_off = (rank % 2) * q_step;
                const int64_t tok0 = req_id * per_req_q + q_off;
                const torch::Tensor local_vis = visible_all.narrow(0, tok0, q_step);
                const torch::Tensor lq_t =
                    pre_idx_is_local ? pre_index_query : pre_index_query.narrow(0, tok0, q_step);
                const torch::Tensor lw_t =
                    pre_idx_is_local ? pre_head_weights : pre_head_weights.narrow(0, tok0, q_step);
                const torch::Tensor lp_t = positions.narrow(0, tok0, q_step);
                static const bool w6e_skip_cand =
                    util::get_bool_env("XLLM_DSV41_W5V_SKIP_ALLFIT_CANDIDATES", true);
                const bool cand_all_fit_q4 =
                    w6e_skip_cand &&
                    ((committed + config_.candidate_block_size - 1) /
                         config_.candidate_block_size <=
                     config_.candidate_blocks);
                std::optional<torch::Tensor> pool;
                if (!cand_all_fit_q4 && config_.layer > config_.candidate_source &&
                    config_.candidate_source >= 0) {
                  CHECK(runtime[0].candidates_tp_sharded && runtime[0].candidates.has_value());
                  pool = runtime[0].candidates;
                }
                torch::Tensor local_scores;
                if (use_paged_wmma_idx) {
                  const torch::Tensor cand_t = pool.has_value() ? *pool : torch::Tensor{};
                  static const bool w8k_sqmma_dec_q =
                      util::get_bool_env("XLLM_DSV41_W8K_SQMMA_IDX_DECODE", false);
                  if (w8k_sqmma_dec_q) {
                    local_scores = kernel::musa::deepseek_v41_sqmma_indexer_score_paged(
                        lq_t, runtime[req_id].index, runtime[req_id].index_table,
                        lw_t, lp_t, committed, config_.ratio, cand_t, /*num_reqs=*/1);
                  }
                  if (!local_scores.defined()) {
                    local_scores = kernel::musa::v13_w6m_indexer_score_paged_cand_bf16(
                        lq_t, runtime[req_id].index, runtime[req_id].index_table,
                        lw_t, lp_t, committed, config_.ratio, cand_t);
                  }
                  LOG_FIRST_N(INFO, 2) << "V41_W6F_PAGED_WMMA_IDX_Q4 layer=" << config_.layer
                                       << " committed=" << committed
                                       << " q_step=" << q_step
                                       << " cand_skip=" << cand_t.defined();
                } else {
                  std::vector<torch::Tensor> local_views{index_views[req_id]};
                  local_scores = indexer_->score_batched(
                      lq_t, local_views, lw_t, lp_t, committed, config_.ratio);
                }
                // W9R_IDX_FIX_Q4
                static const bool w9r_idx_q4_en =
                    util::get_bool_env("XLLM_DSV41_W8O_TREE_2B", false);
                if (w9r_idx_q4_en && (per_req_q == 6 || per_req_q == 8 || per_req_q == 10 || per_req_q == 12 || per_req_q == 16)) {
                  kernel::musa::v13_w8o_tree_2b_fix_idx_scores(
                      lq_t, runtime[req_id].index, runtime[req_id].index_table,
                      lw_t, positions, local_scores, tok0, q_step, per_req_q,
                      config_.ratio, committed, req_id);
                }
                l2_mark(l2_e3);
                if (!cand_all_fit_q4 && config_.layer == config_.candidate_source) {
                  runtime[0].candidates = indexer_->candidates(
                      local_scores, local_vis, config_.candidate_blocks,
                      config_.candidate_block_size);
                  runtime[0].candidates_layer = config_.layer;
                  runtime[0].candidates_tp_sharded = true;
                }
                l2_mark(l2_e4);
                static const bool short_unpad_q4 =
                    util::get_bool_env("XLLM_DSV41_SHORT_UNPAD_TOPK", true);
                torch::Tensor local_topk = indexer_->select(
                    local_scores, local_vis, config_.index_topk, pool, 0, use_paged_wmma_idx);
                l2_mark(l2_e5);
                const int64_t pad = config_.index_topk - local_topk.size(1);
                if (pad > 0 && (!short_unpad_q4 || (local_topk.size(1) % 4 != 0))) {
                  local_topk = torch::cat(
                      {local_topk, torch::full({q_step, pad}, -1, local_topk.options())}, -1);
                }
                const int64_t k_cols = local_topk.size(1);
                torch::Tensor lt_c = local_topk.contiguous();
                static const bool w9z_dec_u16_q4 =
                    util::get_bool_env("XLLM_DSV41_W9X_TOPK_U16_AG", true);
                static const bool w10c_fused_u16_q4 =
                    util::get_bool_env("XLLM_DSV41_W10B_FUSED_TOPK_U16_AG", true);
                if (w9z_dec_u16_q4 && committed <= 65534 &&
                    lt_c.scalar_type() == torch::kInt32 && (lt_c.numel() % 4) == 0) {
                  if (w10c_fused_u16_q4 && (lt_c.numel() % 8) == 0) {
                    if (auto cag = musa_allgather_topk_u16_custom(tp_group, lt_c)) {
                      batched_topk = cag->reshape({8 * q_step, k_cols});
                      LOG_FIRST_N(INFO, 2) << "V41_W10C_FUSED_Q4_TOPK_U16_AG_ACTIVE layer=" << config_.layer;
                    }
                  }
                  if (!batched_topk.defined()) {
                    torch::Tensor u16 = kernel::musa::v13_w9x_pack_i32_to_u16(lt_c);
                    if (auto cag = musa_allgather_custom(tp_group, u16)) {
                      batched_topk = kernel::musa::v13_w9x_unpack_u16_to_i32(
                          cag->reshape({8 * q_step, k_cols}));
                    }
                  }
                }
                if (!batched_topk.defined()) {
                  if (auto cag = musa_allgather_custom(tp_group, lt_c)) {
                    batched_topk = cag->reshape({8 * q_step, k_cols});
                  } else {
                    batched_topk = tp_group->allgather_base_sync(lt_c)
                                       .reshape({8 * q_step, k_cols});
                  }
                }
                LOG_FIRST_N(INFO, 2) << "V41_W5C_SHARD_INDEXER_Q4 layer=" << config_.layer;
              } else if (do_tp_shard_q3) {
                const int64_t rank = tp_group->rank();
                const int64_t q_step = per_req_q / 2;
                const int64_t req_id = (rank < 6) ? (rank / 2) : 0;
                const int64_t q_off = (rank < 6) ? ((rank % 2) * q_step) : 0;
                const int64_t tok0 = req_id * per_req_q + q_off;
                const torch::Tensor local_vis = visible_all.narrow(0, tok0, q_step);
                const torch::Tensor lq_t =
                    pre_idx_is_local ? pre_index_query : pre_index_query.narrow(0, tok0, q_step);
                const torch::Tensor lw_t =
                    pre_idx_is_local ? pre_head_weights : pre_head_weights.narrow(0, tok0, q_step);
                const torch::Tensor lp_t = positions.narrow(0, tok0, q_step);
                std::optional<torch::Tensor> pool;
                if (config_.layer > config_.candidate_source &&
                    config_.candidate_source >= 0) {
                  CHECK(runtime[0].candidates_tp_sharded && runtime[0].candidates.has_value());
                  pool = runtime[0].candidates;
                }
                torch::Tensor local_scores;
                if (use_paged_wmma_idx) {
                  const torch::Tensor cand_t = pool.has_value() ? *pool : torch::Tensor{};
                  static const bool w8k_sqmma_dec_q =
                      util::get_bool_env("XLLM_DSV41_W8K_SQMMA_IDX_DECODE", false);
                  if (w8k_sqmma_dec_q) {
                    local_scores = kernel::musa::deepseek_v41_sqmma_indexer_score_paged(
                        lq_t, runtime[req_id].index, runtime[req_id].index_table,
                        lw_t, lp_t, committed, config_.ratio, cand_t, /*num_reqs=*/1);
                  }
                  if (!local_scores.defined()) {
                    local_scores = kernel::musa::v13_w6m_indexer_score_paged_cand_bf16(
                        lq_t, runtime[req_id].index, runtime[req_id].index_table,
                        lw_t, lp_t, committed, config_.ratio, cand_t);
                  }
                } else {
                  std::vector<torch::Tensor> local_views{index_views[req_id]};
                  local_scores = indexer_->score_batched(
                      lq_t, local_views, lw_t, lp_t, committed, config_.ratio);
                }
                // W9R_IDX_FIX_Q3
                static const bool w9r_idx_q3_en =
                    util::get_bool_env("XLLM_DSV41_W8O_TREE_2B", false);
                if (w9r_idx_q3_en && (per_req_q == 6 || per_req_q == 8 || per_req_q == 10 || per_req_q == 12 || per_req_q == 16) && rank < 6) {
                  kernel::musa::v13_w8o_tree_2b_fix_idx_scores(
                      lq_t, runtime[req_id].index, runtime[req_id].index_table,
                      lw_t, positions, local_scores, tok0, q_step, per_req_q,
                      config_.ratio, committed, req_id);
                }
                if (config_.layer == config_.candidate_source) {
                  runtime[0].candidates = indexer_->candidates(
                      local_scores, local_vis, config_.candidate_blocks,
                      config_.candidate_block_size);
                  runtime[0].candidates_layer = config_.layer;
                  runtime[0].candidates_tp_sharded = true;
                }
                static const bool short_unpad_q3 =
                    util::get_bool_env("XLLM_DSV41_SHORT_UNPAD_TOPK", true);
                torch::Tensor local_topk = indexer_->select(
                    local_scores, local_vis, config_.index_topk, pool, 0, use_paged_wmma_idx);
                const int64_t pad = config_.index_topk - local_topk.size(1);
                if (pad > 0 && (!short_unpad_q3 || (local_topk.size(1) % 4 != 0))) {
                  local_topk = torch::cat(
                      {local_topk, torch::full({q_step, pad}, -1, local_topk.options())}, -1);
                }
                const int64_t k_cols = local_topk.size(1);
                torch::Tensor lt_c = local_topk.contiguous();
                torch::Tensor gathered;
                static const bool w9z_dec_u16_q3 =
                    util::get_bool_env("XLLM_DSV41_W9X_TOPK_U16_AG", true);
                static const bool w10c_fused_u16_q3 =
                    util::get_bool_env("XLLM_DSV41_W10B_FUSED_TOPK_U16_AG", true);
                if (w9z_dec_u16_q3 && committed <= 65534 &&
                    lt_c.scalar_type() == torch::kInt32 && (lt_c.numel() % 4) == 0) {
                  if (w10c_fused_u16_q3 && (lt_c.numel() % 8) == 0) {
                    if (auto cag = musa_allgather_topk_u16_custom(tp_group, lt_c)) {
                      gathered = cag->reshape({8 * q_step, k_cols});
                      LOG_FIRST_N(INFO, 2) << "V41_W10C_FUSED_Q3_TOPK_U16_AG_ACTIVE layer=" << config_.layer;
                    }
                  }
                  if (!gathered.defined()) {
                    torch::Tensor u16 = kernel::musa::v13_w9x_pack_i32_to_u16(lt_c);
                    if (auto cag = musa_allgather_custom(tp_group, u16)) {
                      gathered = kernel::musa::v13_w9x_unpack_u16_to_i32(
                          cag->reshape({8 * q_step, k_cols}));
                    }
                  }
                }
                if (!gathered.defined()) {
                  if (auto cag = musa_allgather_custom(tp_group, lt_c)) {
                    gathered = cag->reshape({8 * q_step, k_cols});
                  } else {
                    gathered = tp_group->allgather_base_sync(lt_c).reshape({8 * q_step, k_cols});
                  }
                }
                batched_topk = gathered.narrow(0, 0, 3 * per_req_q).contiguous();
                LOG_FIRST_N(INFO, 2) << "V41_W6B_SHARD_INDEXER_Q3 layer=" << config_.layer;
              } else if (do_tp_shard_q2) {
                // C=2 across TP8 -> 2 queries/GPU! For per_req_q=8: ALL 8 ranks active (0 dummy)!
                const int64_t rank = tp_group->rank();
                const int64_t req_id = rank / 4;
                const int64_t slot_in_req = rank % 4;
                const int64_t q_step = (per_req_q == 16) ? 4 : ((per_req_q == 12 || per_req_q == 10) ? 3 : 2);
                const int64_t max_slots = per_req_q / 2;
                const int64_t q_off = (per_req_q == 16)
                    ? (slot_in_req * 4)
                    : ((per_req_q == 12)
                           ? (slot_in_req * 3)
                           : ((per_req_q == 10)
                                  ? ((slot_in_req < 3) ? (slot_in_req * 3) : 7)
                                  : ((slot_in_req < max_slots) ? (slot_in_req * 2) : 0)));
                const int64_t tok0 = req_id * per_req_q + q_off;
                const torch::Tensor local_vis = visible_all.narrow(0, tok0, q_step);
                const torch::Tensor lq_t =
                    pre_idx_is_local ? pre_index_query : pre_index_query.narrow(0, tok0, q_step);
                const torch::Tensor lw_t =
                    pre_idx_is_local ? pre_head_weights : pre_head_weights.narrow(0, tok0, q_step);
                const torch::Tensor lp_t = positions.narrow(0, tok0, q_step);
                static const bool w6e_skip_cand_q2 =
                    util::get_bool_env("XLLM_DSV41_W5V_SKIP_ALLFIT_CANDIDATES", true);
                const bool cand_all_fit_q2 =
                    w6e_skip_cand_q2 &&
                    ((committed + config_.candidate_block_size - 1) /
                         config_.candidate_block_size <=
                     config_.candidate_blocks);
                std::optional<torch::Tensor> pool;
                if (!cand_all_fit_q2 && config_.layer > config_.candidate_source &&
                    config_.candidate_source >= 0) {
                  CHECK(runtime[0].candidates_tp_sharded && runtime[0].candidates.has_value());
                  pool = runtime[0].candidates;
                }
                torch::Tensor local_scores;
                if (use_paged_wmma_idx) {
                  const torch::Tensor cand_t = pool.has_value() ? *pool : torch::Tensor{};
                  static const bool w8k_sqmma_dec_q =
                      util::get_bool_env("XLLM_DSV41_W8K_SQMMA_IDX_DECODE", false);
                  if (w8k_sqmma_dec_q) {
                    local_scores = kernel::musa::deepseek_v41_sqmma_indexer_score_paged(
                        lq_t, runtime[req_id].index, runtime[req_id].index_table,
                        lw_t, lp_t, committed, config_.ratio, cand_t, /*num_reqs=*/1);
                  }
                  if (!local_scores.defined()) {
                    local_scores = kernel::musa::v13_w6m_indexer_score_paged_cand_bf16(
                        lq_t, runtime[req_id].index, runtime[req_id].index_table,
                        lw_t, lp_t, committed, config_.ratio, cand_t);
                  }
                  LOG_FIRST_N(INFO, 2) << "V41_W6F_PAGED_WMMA_IDX_Q2 layer=" << config_.layer
                                       << " committed=" << committed
                                       << " cand_skip=" << cand_t.defined();
                } else {
                  std::vector<torch::Tensor> local_views{index_views[req_id]};
                  local_scores = indexer_->score_batched(
                      lq_t, local_views, lw_t, lp_t, committed, config_.ratio);
                }
                // W9R_IDX_FIX_Q2 (uses q_step=3 for Q=10!)
                static const bool w9r_idx_q2_en =
                    util::get_bool_env("XLLM_DSV41_W8O_TREE_2B", false);
                if (w9r_idx_q2_en && (per_req_q == 6 || per_req_q == 8 || per_req_q == 10 || per_req_q == 12 || per_req_q == 16)) {
                  kernel::musa::v13_w8o_tree_2b_fix_idx_scores(
                      lq_t, runtime[req_id].index, runtime[req_id].index_table,
                      lw_t, positions, local_scores, tok0, q_step, per_req_q,
                      config_.ratio, committed, req_id);
                }
                l2_mark(l2_e3);
                if (!cand_all_fit_q2 && config_.layer == config_.candidate_source) {
                  runtime[0].candidates = indexer_->candidates(
                      local_scores, local_vis, config_.candidate_blocks,
                      config_.candidate_block_size);
                  runtime[0].candidates_layer = config_.layer;
                  runtime[0].candidates_tp_sharded = true;
                }
                l2_mark(l2_e4);
                static const bool short_unpad_q2 =
                    util::get_bool_env("XLLM_DSV41_SHORT_UNPAD_TOPK", true);
                torch::Tensor local_topk = indexer_->select(
                    local_scores, local_vis, config_.index_topk, pool, 0, use_paged_wmma_idx);
                l2_mark(l2_e5);
                const int64_t pad = config_.index_topk - local_topk.size(1);
                if (pad > 0 && (!short_unpad_q2 || (local_topk.size(1) % 4 != 0))) {
                  local_topk = torch::cat(
                      {local_topk, torch::full({q_step, pad}, -1, local_topk.options())}, -1);
                }
                const int64_t k_cols = local_topk.size(1);
                torch::Tensor lt_c = local_topk.contiguous();
                torch::Tensor gathered;
                static const bool w9z_dec_u16_q2 =
                    util::get_bool_env("XLLM_DSV41_W9X_TOPK_U16_AG", true);
                static const bool w10c_fused_u16_q2 =
                    util::get_bool_env("XLLM_DSV41_W10B_FUSED_TOPK_U16_AG", true);
                if (w9z_dec_u16_q2 && committed <= 65534 &&
                    lt_c.scalar_type() == torch::kInt32 && (lt_c.numel() % 4) == 0) {
                  if (w10c_fused_u16_q2 && (lt_c.numel() % 8) == 0) {
                    if (auto cag = musa_allgather_topk_u16_custom(tp_group, lt_c)) {
                      gathered = cag->reshape({8 * q_step, k_cols});
                      LOG_FIRST_N(INFO, 2) << "V41_W10C_FUSED_Q2_TOPK_U16_AG_ACTIVE layer=" << config_.layer;
                    }
                  }
                  if (!gathered.defined()) {
                    torch::Tensor u16 = kernel::musa::v13_w9x_pack_i32_to_u16(lt_c);
                    if (auto cag = musa_allgather_custom(tp_group, u16)) {
                      gathered = kernel::musa::v13_w9x_unpack_u16_to_i32(
                          cag->reshape({8 * q_step, k_cols}));
                    }
                  }
                }
                if (!gathered.defined()) {
                  if (auto cag = musa_allgather_custom(tp_group, lt_c)) {
                    gathered = cag->reshape({8 * q_step, k_cols});
                  } else {
                    gathered = tp_group->allgather_base_sync(lt_c)
                                   .reshape({8 * q_step, k_cols});
                  }
                }
                if (per_req_q == 8 || per_req_q == 12 || per_req_q == 16) {
                  batched_topk = std::move(gathered);
                } else if (per_req_q == 10) {
                  batched_topk = torch::cat(
                      {gathered.narrow(0, 0, 9), gathered.narrow(0, 11, 1),
                       gathered.narrow(0, 12, 9), gathered.narrow(0, 23, 1)}, 0);
                } else {
                  batched_topk = torch::cat(
                      {gathered.narrow(0, 0, 6), gathered.narrow(0, 8, 6)}, 0);
                }
                LOG_FIRST_N(INFO, 2) << "V41_W5C_SHARD_INDEXER_Q2 layer=" << config_.layer;
              } else {
                torch::Tensor batched_scores = indexer_->score_batched(
                    pre_index_query,
                    index_views,
                    pre_head_weights,
                    positions,
                    committed,
                    config_.ratio,
                    indexer_plan_decode_enabled()
                        ? indexer_plan_visible_i32_dec(
                              positions, committed, runtime[0])
                        : torch::Tensor{});
                // W9R_IDX_FIX_UNSHARDED
                static const bool w9r_idx_unsh_en =
                    util::get_bool_env("XLLM_DSV41_W8O_TREE_2B", false);
                if (w9r_idx_unsh_en && (per_req_q == 6 || per_req_q == 8 || per_req_q == 10 || per_req_q == 12 || per_req_q == 16)) {
                  kernel::musa::v13_w8o_tree_2b_fix_idx_scores(
                      pre_index_query, runtime[0].index, index_table,
                      pre_head_weights, positions, batched_scores, 0,
                      num_reqs * per_req_q, per_req_q, config_.ratio, committed, 0);
                }
                if (config_.layer == config_.candidate_source) {
                  const torch::Tensor cands_out = indexer_->candidates(
                      batched_scores,
                      visible_all,
                      config_.candidate_blocks,
                      config_.candidate_block_size);
                  for (int64_t row = 0; row < num_reqs; ++row) {
                    runtime[row].candidates =
                        cands_out.narrow(0, row * per_req_q, per_req_q);
                    runtime[row].candidates_layer = config_.layer;
                  }
                }
                std::optional<torch::Tensor> pool;
                if (config_.layer > config_.candidate_source &&
                    config_.candidate_source >= 0) {
                  std::vector<torch::Tensor> cands;
                  cands.reserve(num_reqs);
                  for (int64_t row = 0; row < num_reqs; ++row) {
                    CHECK_EQ(runtime[row].candidates_layer,
                             config_.candidate_source);
                    CHECK(runtime[row].candidates.has_value());
                    cands.push_back(*runtime[row].candidates);
                  }
                  pool = torch::cat(cands, 0);
                }
                batched_topk = indexer_->select(
                    batched_scores, visible_all, config_.index_topk, pool);
              }
            }
            for (int64_t row = 0; row < num_reqs; ++row) {
              runtime[row].topk =
                  batched_topk.narrow(0, row * per_req_q, per_req_q);
              runtime[row].topk_layer = config_.layer;
            }
            static const bool short_unpad_post =
                util::get_bool_env("XLLM_DSV41_SHORT_UNPAD_TOPK", true);
            const int64_t padding = config_.index_topk - batched_topk.size(1);
            CHECK_GE(padding, 0);
            all_extra =
                (padding == 0 || short_unpad_post)
                    ? batched_topk
                    : torch::cat(
                          {batched_topk,
                           torch::full({hidden.size(0), padding},
                                       -1,
                                       batched_topk.options())},
                          -1);
          } else {
            // W6B-4: Skip wasted torch::cat(per_req_picks, 0) when packed KV will be reused!
            static const bool reuse_packed_kv_chk =
                util::get_bool_env("XLLM_DSV41_DECODE_REUSE_PACKED_KV", true);
            const bool will_reuse_packed =
                reuse_packed_kv_chk &&
                runtime[0].packed_kv_rows.defined() &&
                runtime[0].packed_kv_source_layer == config_.source_layer &&
                config_.mode == DeepseekV41AttentionMode::REUSE &&
                runtime[0].packed_kv_topk_layer == runtime[0].topk_layer &&
                runtime[0].packed_kv_num_reqs == num_reqs &&
                runtime[0].packed_kv_per_req_q == per_req_q;
            if (!will_reuse_packed) {
              static const bool short_unpad_reuse =
                  util::get_bool_env("XLLM_DSV41_SHORT_UNPAD_TOPK", true);
              std::vector<torch::Tensor> per_req_picks;
              per_req_picks.reserve(num_reqs);
              for (int64_t row = 0; row < num_reqs; ++row) {
                const auto& rt = runtime[row];
                CHECK_GE(rt.topk_layer, config_.source_layer);
                CHECK_LT(rt.topk_layer, config_.layer);
                CHECK(rt.topk.defined());
                const int64_t padding = config_.index_topk - rt.topk.size(1);
                CHECK_GE(padding, 0);
                if (padding == 0 || short_unpad_reuse) {
                  per_req_picks.push_back(rt.topk);
                } else {
                  per_req_picks.push_back(torch::cat(
                      {rt.topk,
                       torch::full({per_req_q, padding}, -1, rt.topk.options())},
                      -1));
                }
              }
              all_extra = torch::cat(per_req_picks, 0);
            }
          }
        } else {
          if (pre_comp_fused.defined() && !pre_comp_values.defined()) {
            const auto ch = pre_comp_fused.chunk(2, 1);
            pre_comp_values = ch[0].contiguous();
            pre_comp_scores = ch[1].contiguous();
          }
          if (config_.mode == DeepseekV41AttentionMode::FULL ||
              indexer_ != nullptr) {
            std::vector<torch::Tensor> dummy(num_reqs);
            run_batched_streams(
                hidden.device(),
                num_reqs,
                {&hidden, &positions, &rope_table, &qr, &pre_comp_values,
                 &pre_comp_scores, &pre_index_query, &pre_head_weights,
                 &swa_table, &key_table, &index_table, &cache.swa, &cache.key,
                 &cache.index},
                [&](int64_t row) -> torch::Tensor {
                  CHECK_GE(context_lengths[row], per_req_q);
                  const int64_t off = row * per_req_q;
                  prepare_compressed_for_request(
                      hidden.narrow(0, off, per_req_q),
                      positions.narrow(0, off, per_req_q),
                      rope_table,
                      cache,
                      table_row(swa_table, row),
                      table_row(key_table, row),
                      table_row(index_table, row),
                      context_lengths[row],
                      runtime[row],
                      qr.narrow(0, off, per_req_q),
                      opt_slice(pre_index_query, off, per_req_q),
                      opt_slice(pre_head_weights, off, per_req_q),
                      opt_slice(pre_comp_values, off, per_req_q),
                      opt_slice(pre_comp_scores, off, per_req_q));
                  return runtime[row].topk;
                },
                dummy);
            const c10::Stream main_stream =
                c10::musa::getCurrentMUSAStream(hidden.device().index())
                    .unwrap();
            const c10::impl::VirtualGuardImpl stream_impl(
                hidden.device().type());
            for (int64_t row = 0; row < num_reqs; ++row) {
              auto& rt = runtime[row];
              if (rt.topk.defined()) {
                stream_impl.recordDataPtrOnStream(rt.topk.storage().data_ptr(),
                                                  main_stream);
              }
              if (rt.key_read.has_value()) {
                const torch::Tensor km = rt.key_read->materialize();
                if (km.defined()) {
                  stream_impl.recordDataPtrOnStream(km.storage().data_ptr(),
                                                    main_stream);
                }
              }
              if (rt.index_read.has_value()) {
                const torch::Tensor im = rt.index_read->materialize();
                if (im.defined()) {
                  stream_impl.recordDataPtrOnStream(im.storage().data_ptr(),
                                                    main_stream);
                }
              }
              if (rt.candidates.has_value() && rt.candidates->defined()) {
                stream_impl.recordDataPtrOnStream(
                    rt.candidates->storage().data_ptr(), main_stream);
              }
            }
          } else {
            for (int64_t row = 0; row < num_reqs; ++row) {
              CHECK_GE(context_lengths[row], per_req_q);
              const int64_t off = row * per_req_q;
              prepare_compressed_for_request(
                  hidden.narrow(0, off, per_req_q),
                  positions.narrow(0, off, per_req_q),
                  rope_table,
                  cache,
                  table_row(swa_table, row),
                  table_row(key_table, row),
                  table_row(index_table, row),
                  context_lengths[row],
                  runtime[row],
                  qr.narrow(0, off, per_req_q));
            }
          }
          comp_views.reserve(num_reqs);
          std::vector<torch::Tensor> per_req_picks;
          per_req_picks.reserve(num_reqs);
          for (int64_t row = 0; row < num_reqs; ++row) {
            auto& rt = runtime[row];
            CHECK(rt.key_read.has_value());
            comp_views.push_back(rt.key_read->materialize());
            const int64_t padding = config_.index_topk - rt.topk.size(1);
            CHECK_GE(padding, 0);
            if (padding == 0) {
              per_req_picks.push_back(rt.topk);
            } else {
              per_req_picks.push_back(torch::cat(
                  {rt.topk,
                   torch::full({per_req_q, padding}, -1, rt.topk.options())},
                  -1));
            }
          }
          all_extra = torch::cat(per_req_picks, 0);
        }
      }
      l2_mark(l2_e6);
      // Wave 5D-5: Reuse packed compressed KV across all REUSE layers AND all_fit REINDEX layers (L24..L36)!
      static const bool reuse_packed_kv =
          util::get_bool_env("XLLM_DSV41_DECODE_REUSE_PACKED_KV", true);
      const bool can_reuse_packed =
          reuse_packed_kv &&
          runtime[0].packed_kv_rows.defined() &&
          runtime[0].packed_kv_source_layer == config_.source_layer &&
          ((config_.mode == DeepseekV41AttentionMode::REUSE &&
            runtime[0].packed_kv_topk_layer == runtime[0].topk_layer) ||
           (config_.mode == DeepseekV41AttentionMode::REINDEX &&
            runtime[0].packed_kv_all_fit)) &&
          runtime[0].packed_kv_num_reqs == num_reqs &&
          runtime[0].packed_kv_per_req_q == per_req_q;
      torch::Tensor all_rows, all_picks, all_slots;
      bool swa_scatter_fused = false;
      static const bool w9k_fuse_swa_scatter =
          util::get_bool_env("XLLM_DSV41_W9K_FUSE_SWA_SCATTER", true);
      if (can_reuse_packed) {
        all_rows = runtime[0].packed_kv_rows;
        all_picks = runtime[0].packed_kv_picks;
        all_slots = runtime[0].packed_kv_slots;
        swa_scatter_fused = kernel::musa::deepseek_v41_swa_verify_update_swa_only_batched(
            cache.swa, current_kv, swa_table, positions, config_.window,
            runtime[0].packed_kv_rows_per_req, runtime[0].packed_kv_rows,
            w9k_fuse_swa_scatter ? all_slots : torch::Tensor{});
        LOG_FIRST_N(INFO, 2) << "V41_W5C_REUSE_PACKED_KV_ACTIVE layer=" << config_.layer
                             << " reqs=" << num_reqs << " q=" << per_req_q
                             << " fuse_scatter=" << (swa_scatter_fused ? 1 : 0);
      } else {
        static const bool direct_paged_bd2 =
            util::get_bool_env("XLLM_DSV41_DECODE_DIRECT_PAGED_KEY_READ", true);
        if (direct_paged_bd2 && comp_views.empty() &&
            config_.mode != DeepseekV41AttentionMode::SWA && all_extra.has_value()) {
          std::vector<torch::Tensor> kts;
          kts.reserve(num_reqs);
          for (int64_t r = 0; r < num_reqs; ++r) kts.push_back(runtime[r].key_table);
          const int64_t bd_committed = runtime[0].decode_capacity / config_.ratio;
          std::tie(all_rows, all_picks, all_slots) =
              kernel::musa::deepseek_v41_swa_verify_read_batched_paged(
                  cache.swa, current_kv, swa_table, positions, config_.window,
                  runtime[0].key, kts, bd_committed, all_extra.value(),
                  config_.ratio, w9k_fuse_swa_scatter, &swa_scatter_fused);  // W8O_SWA_RATIO_2
          LOG_FIRST_N(INFO, 2) << "V41_W5H_BATCHED_DIRECT_PAGED_KEY_ACTIVE layer=" << config_.layer
                               << " committed=" << bd_committed;
        } else {
          std::tie(all_rows, all_picks, all_slots) =
              kernel::musa::deepseek_v41_swa_verify_read_batched(cache.swa,
                                                                 current_kv,
                                                                 swa_table,
                                                                 positions,
                                                                 config_.window,
                                                                 comp_views,
                                                                 all_extra,
                                                                 config_.ratio, w9k_fuse_swa_scatter, &swa_scatter_fused);  // W8O_SWA_RATIO_3
        }
        if (reuse_packed_kv && config_.mode != DeepseekV41AttentionMode::SWA) {
          runtime[0].packed_kv_source_layer = config_.source_layer;
          runtime[0].packed_kv_topk_layer = runtime[0].topk_layer;
          runtime[0].packed_kv_num_reqs = num_reqs;
          runtime[0].packed_kv_per_req_q = per_req_q;
          runtime[0].packed_kv_rows_per_req = all_rows.size(0) / num_reqs;
          runtime[0].packed_kv_rows = all_rows;
          runtime[0].packed_kv_picks = all_picks;
          runtime[0].packed_kv_slots = all_slots;
          runtime[0].packed_kv_all_fit =
              config_.short_context_indexer &&
              runtime[0].decode_capacity > 0 &&
              (runtime[0].decode_capacity / config_.ratio) <= config_.index_topk;
        }
      }
      const torch::Tensor attended =
          kernel::musa::deepseek_v41_mate_sparse_attention_prepared(
              query,
              all_rows,
              all_picks,
              use_tp8_h8 ? sink_tp8_ : weights_.sink,
              config_.scale,
              use_tp8_h8 ? config_.decode_h8_sparse_library_path
                         : config_.sparse_library_path);
      if (!swa_scatter_fused) {
        kernel::musa::deepseek_v4_scatter_cache(cache.swa, all_slots, current_kv);
      }
      l2_mark(l2_e7);
      if (do_l2_prof && l2_e0 && l2_e1 && l2_e2 && l2_e3 && l2_e4 && l2_e5 && l2_e6 && l2_e7) {
        musaEventSynchronize(l2_e7);
        auto dt = [](musaEvent_t a, musaEvent_t b) {
          float ms = 0.0f;
          musaEventElapsedTime(&ms, a, b);
          return ms * 1000.0f;
        };
        LOG(INFO) << "V41_W6D_L2_ATTN_PROF cap=" << runtime[0].decode_capacity
                  << " prep+hoist=" << dt(l2_e0, l2_e1)
                  << " pub+mat=" << dt(l2_e1, l2_e2)
                  << " score=" << dt(l2_e2, l2_e3)
                  << " cand=" << dt(l2_e3, l2_e4)
                  << " select=" << dt(l2_e4, l2_e5)
                  << " topk_ag=" << dt(l2_e5, l2_e6)
                  << " kvread+spattn=" << dt(l2_e6, l2_e7)
                  << " sum_us=" << dt(l2_e0, l2_e7);
        for (auto ev : {l2_e0, l2_e1, l2_e2, l2_e3, l2_e4, l2_e5, l2_e6, l2_e7}) {
          musaEventDestroy(ev);
        }
      }
      if (use_tp8_h8) {
        torch::Tensor partial =
            projection_.project_output_tp8_decode(attended, positions, rope_table);
        if (skip_tp8_allreduce) {
          return partial;
        }
        auto reduced = musa_allreduce_tp_custom(decode_tp_group_, partial);
        CHECK(reduced.has_value())
            << "V41 TP8 batched decode slice requires custom TP allreduce";
        return std::move(reduced.value());
      }
      return projection_.project_output(attended, positions, rope_table);
    }
    if (pre_comp_fused.defined() && !pre_comp_values.defined()) {
      const auto ch = pre_comp_fused.chunk(2, 1);
      pre_comp_values = ch[0].contiguous();
      pre_comp_scores = ch[1].contiguous();
    }
    std::vector<torch::Tensor> attention(num_reqs);
    run_batched_streams(
        hidden.device(),
        num_reqs,
        {&hidden, &positions, &rope_table, &query, &current_kv, &qr,
         &pre_comp_values, &pre_comp_scores, &pre_index_query,
         &pre_head_weights, &swa_table, &key_table, &index_table, &cache.swa,
         &cache.key, &cache.index},
        [&](int64_t row) -> torch::Tensor {
          CHECK_GE(context_lengths[row], per_req_q);
          const int64_t off = row * per_req_q;
          return attend_prepared(hidden.narrow(0, off, per_req_q),
                                 positions.narrow(0, off, per_req_q),
                                 rope_table,
                                 cache,
                                 table_row(swa_table, row),
                                 table_row(key_table, row),
                                 table_row(index_table, row),
                                 context_lengths[row],
                                 runtime[row],
                                 query.narrow(0, off, per_req_q),
                                 current_kv.narrow(0, off, per_req_q),
                                 qr.narrow(0, off, per_req_q),
                                 /*prefill_query_offset=*/-1,
                                 opt_slice(pre_index_query, off, per_req_q),
                                 opt_slice(pre_head_weights, off, per_req_q),
                                 opt_slice(pre_comp_values, off, per_req_q),
                                 opt_slice(pre_comp_scores, off, per_req_q),
                                 /*use_tp8_h8=*/use_tp8_h8);
        },
        attention);
    const torch::Tensor cat_attn = torch::cat(attention, 0);
    if (use_tp8_h8) {
      torch::Tensor partial =
          projection_.project_output_tp8_decode(cat_attn, positions, rope_table);
      if (skip_tp8_allreduce) {
        return partial;
      }
      auto reduced = musa_allreduce_tp_custom(decode_tp_group_, partial);
      CHECK(reduced.has_value())
          << "V41 TP8 batched decode slice requires custom TP allreduce";
      return std::move(reduced.value());
    }
    return projection_.project_output(cat_attn, positions, rope_table);
  }

  torch::Tensor forward_draft_block(
      const torch::Tensor& hidden,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const torch::Tensor& swa_cache,
      const torch::Tensor& swa_table,
      const std::vector<int64_t>& previous_contexts) {
    CHECK(config_.mode == DeepseekV41AttentionMode::SWA);
    CHECK_EQ(config_.ratio, 0);
    const int64_t num_reqs = static_cast<int64_t>(previous_contexts.size());
    CHECK_GT(num_reqs, 0);
    CHECK_EQ(swa_table.size(0), num_reqs);
    CHECK_EQ(hidden.size(0) % num_reqs, 0);
    const int64_t per_req_q = hidden.size(0) / num_reqs;
    torch::Tensor query;
    torch::Tensor current_kv;
    torch::Tensor ignored_qr;
    std::tie(query, current_kv, ignored_qr) =
        projection_.prepare(hidden, positions, rope_table);
    DeepseekV41PagedAttention paged(swa_cache,
                                    config_.window,
                                    config_.scale,
                                    config_.sparse_library_path);
    if (num_reqs == 1) {
      const torch::Tensor attention = paged.forward_draft_block(
          query, current_kv, swa_table, previous_contexts[0], weights_.sink);
      return projection_.project_output(attention, positions, rope_table);
    }
    std::vector<torch::Tensor> parts(num_reqs);
    run_batched_streams(
        hidden.device(),
        num_reqs,
        {&query, &current_kv, &swa_table, &swa_cache, &weights_.sink},
        [&](int64_t r) -> torch::Tensor {
          const int64_t off = r * per_req_q;
          return paged.forward_draft_block(
              query.narrow(0, off, per_req_q),
              current_kv.narrow(0, off, per_req_q),
              swa_table.narrow(0, r, 1),
              previous_contexts[r],
              weights_.sink);
        },
        parts);
    return projection_.project_output(
        torch::cat(parts, 0), positions, rope_table);
  }

  torch::Tensor forward_draft_block(const torch::Tensor& hidden,
                                    const torch::Tensor& positions,
                                    const torch::Tensor& rope_table,
                                    const torch::Tensor& swa_cache,
                                    const torch::Tensor& swa_table,
                                    int64_t previous_context) {
    return forward_draft_block(hidden,
                               positions,
                               rope_table,
                               swa_cache,
                               swa_table,
                               std::vector<int64_t>{previous_context});
  }

  torch::Tensor forward_draft_block_static(
      const torch::Tensor& hidden,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const torch::Tensor& swa_cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& previous_context) {
    CHECK(config_.mode == DeepseekV41AttentionMode::SWA);
    CHECK_EQ(config_.ratio, 0);
    const int64_t num_reqs = swa_table.size(0);
    CHECK_GT(num_reqs, 0);
    CHECK_EQ(previous_context.numel(), num_reqs);
    CHECK_EQ(hidden.size(0) % num_reqs, 0);
    const int64_t per_req_q = hidden.size(0) / num_reqs;
    static const bool w5t_draft_fast_attn =
        util::get_bool_env("XLLM_DSV41_W5T_DRAFT_FAST_ATTN", false);
    const bool use_fast_draft_proj =
        w5t_draft_fast_attn && projection_.tp8_decode_ready() &&
        config_.heads == 8 && hidden.size(0) <= 128;
    torch::Tensor query;
    torch::Tensor current_kv;
    torch::Tensor ignored_qr;
    std::tie(query, current_kv, ignored_qr) =
        use_fast_draft_proj
            ? projection_.prepare_tp8_decode(hidden, positions, rope_table)
            : projection_.prepare(hidden, positions, rope_table);
    DeepseekV41PagedAttention paged(swa_cache,
                                    config_.window,
                                    config_.scale,
                                    config_.sparse_library_path);
    static const bool enable_batched_sparse_attn =
        util::get_bool_env("XLLM_DSV41_BATCHED_SPARSE_ATTN", true);
    static const bool mk_draft_fast_b1 =
        util::get_bool_env("XLLM_DSV41_MK_DRAFT_FAST_B1", true);
    if (num_reqs == 1 && !(mk_draft_fast_b1 && enable_batched_sparse_attn &&
                           !config_.sparse_library_path.empty() &&
                           hidden.size(0) <= 512)) {
      const torch::Tensor attention = paged.forward_draft_block_static(
          query, current_kv, swa_table, previous_context, weights_.sink);
      if (use_fast_draft_proj) {
        LOG_FIRST_N(INFO, 2) << "V41_W5T_DRAFT_FAST_PROJ_ACTIVE rows=" << hidden.size(0);
        return projection_.project_output_tp8_decode(attention, positions, rope_table);
      }
      return projection_.project_output(attention, positions, rope_table);
    }
    if (enable_batched_sparse_attn && !config_.sparse_library_path.empty() &&
        hidden.size(0) <= 512) {
      if (num_reqs == 1) {
        LOG_FIRST_N(INFO, 2) << "V41_MK_DRAFT_FAST_B1_ACTIVE rows=" << hidden.size(0);
      }
      auto [all_rows, all_picks] =
          kernel::musa::deepseek_v41_swa_draft_read_batched(swa_cache,
                                                            current_kv,
                                                            swa_table,
                                                            previous_context,
                                                            config_.window);
      const torch::Tensor attended =
          kernel::musa::deepseek_v41_mate_sparse_attention_prepared(
              query,
              all_rows,
              all_picks,
              weights_.sink,
              config_.scale,
              config_.sparse_library_path);
      return use_fast_draft_proj
                 ? projection_.project_output_tp8_decode(attended, positions, rope_table)
                 : projection_.project_output(attended, positions, rope_table);
    }
    std::vector<torch::Tensor> parts(num_reqs);
    run_batched_streams(
        hidden.device(),
        num_reqs,
        {&query, &current_kv, &swa_table, &previous_context, &swa_cache,
         &weights_.sink},
        [&](int64_t r) -> torch::Tensor {
          const int64_t off = r * per_req_q;
          return paged.forward_draft_block_static(
              query.narrow(0, off, per_req_q),
              current_kv.narrow(0, off, per_req_q),
              swa_table.narrow(0, r, 1),
              previous_context.narrow(0, r, 1),
              weights_.sink);
        },
        parts);
    const torch::Tensor cat_parts = torch::cat(parts, 0);
    return use_fast_draft_proj
               ? projection_.project_output_tp8_decode(cat_parts, positions, rope_table)
               : projection_.project_output(cat_parts, positions, rope_table);
  }

  void write_draft_context(const torch::Tensor& hidden,
                           const torch::Tensor& positions,
                           const torch::Tensor& rope_table,
                           const torch::Tensor& swa_cache,
                           const torch::Tensor& cache_slots) {
    CHECK(config_.mode == DeepseekV41AttentionMode::SWA);
    CHECK_EQ(config_.ratio, 0);
    const torch::Tensor values =
        projection_.prepare_context_kv(hidden, positions, rope_table);
    DeepseekV41PagedAttention(
        swa_cache, config_.window, config_.scale, config_.sparse_library_path)
        .commit_draft_context(cache_slots, values, config_.draft_small_commit);
  }

 private:
  // Wave 5D-6 (Claude R28): layer-invariant eager prefill indexer visibility plan
  const torch::Tensor& indexer_plan_visible(
      const torch::Tensor& positions,
      DeepseekV41AttentionRuntime& shared) const {
    if (shared.plan_visible.defined() &&
        shared.plan_ratio == config_.ratio &&
        shared.plan_positions_numel == positions.numel() &&
        shared.plan_positions_dtype ==
            static_cast<int64_t>(positions.scalar_type()) &&
        shared.plan_positions_ptr == positions.const_data_ptr()) {
      return shared.plan_visible;
    }
    shared.plan_ratio = config_.ratio;
    shared.plan_positions_numel = positions.numel();
    shared.plan_positions_dtype =
        static_cast<int64_t>(positions.scalar_type());
    shared.plan_positions_ptr = positions.const_data_ptr();
    shared.plan_visible = torch::floor_divide(positions + 1, config_.ratio);
    shared.plan_visible_i32 = torch::Tensor{};
    shared.plan_i32_committed = -1;
    return shared.plan_visible;
  }

  const torch::Tensor& indexer_plan_visible_i32(
      const torch::Tensor& positions,
      int64_t committed,
      DeepseekV41AttentionRuntime& shared) const {
    indexer_plan_visible(positions, shared);
    if (shared.plan_visible_i32.defined() &&
        shared.plan_i32_committed == committed) {
      return shared.plan_visible_i32;
    }
    shared.plan_visible_i32 =
        shared.plan_visible.clamp(0, committed).to(torch::kInt32);
    shared.plan_i32_committed = committed;
    return shared.plan_visible_i32;
  }

  // Decode-side per-forward visibility plan cache (bit-exact reuse of
  // floor_divide(positions + 1, ratio) + clamp(0, committed).to(kInt32)).
  // Preserves Wave 8O tree-spec dynamic_visible expressions verbatim.
  static bool indexer_plan_decode_enabled() {
    static const bool enabled =
        util::get_bool_env("XLLM_DSV41_INDEXER_PLAN_DECODE", false);
    return enabled;
  }
  torch::Tensor indexer_plan_visible_dec(
      const torch::Tensor& positions,
      DeepseekV41AttentionRuntime& shared) const {
    for (auto& entry : shared.plan_cache) {
      if (entry.ratio == config_.ratio &&
          entry.numel == positions.numel() &&
          entry.dtype == static_cast<int64_t>(positions.scalar_type()) &&
          entry.ptr == positions.const_data_ptr()) {
        LOG_FIRST_N(INFO, 2) << "V41_INDEXER_PLAN_DECODE hit layer="
                             << config_.layer;
        return entry.visible;
      }
    }
    DeepseekV41PlanEntry entry;
    entry.ratio = config_.ratio;
    entry.numel = positions.numel();
    entry.dtype = static_cast<int64_t>(positions.scalar_type());
    entry.ptr = positions.const_data_ptr();
    entry.visible = torch::floor_divide(positions + 1, config_.ratio);
    shared.plan_cache.push_back(std::move(entry));
    return shared.plan_cache.back().visible;
  }
  torch::Tensor indexer_plan_visible_i32_dec(
      const torch::Tensor& positions,
      int64_t committed,
      DeepseekV41AttentionRuntime& shared) const {
    for (auto& entry : shared.plan_cache) {
      if (entry.ratio == config_.ratio &&
          entry.numel == positions.numel() &&
          entry.dtype == static_cast<int64_t>(positions.scalar_type()) &&
          entry.ptr == positions.const_data_ptr()) {
        if (!entry.visible_i32.defined() ||
            entry.i32_committed != committed) {
          entry.visible_i32 =
              entry.visible.clamp(0, committed).to(torch::kInt32).contiguous();
          entry.i32_committed = committed;
        }
        return entry.visible_i32;
      }
    }
    indexer_plan_visible_dec(positions, shared);
    return indexer_plan_visible_i32_dec(positions, committed, shared);
  }

  void prepare_compressed_for_request(
      const torch::Tensor& hidden,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      int64_t context_length,
      DeepseekV41AttentionRuntime& shared,
      const torch::Tensor& qr,
      const torch::Tensor& pre_index_query = {},
      const torch::Tensor& pre_head_weights = {},
      const torch::Tensor& pre_comp_values = {},
      const torch::Tensor& pre_comp_scores = {}) {
    if (config_.mode == DeepseekV41AttentionMode::FULL) {
      publish(hidden,
              positions,
              rope_table,
              cache,
              swa_table,
              key_table,
              index_table,
              context_length - hidden.size(0),
              shared,
              pre_comp_values,
              pre_comp_scores);
    }
    CHECK_EQ(shared.source_layer, config_.source_layer);
    CHECK_EQ(shared.ratio, config_.ratio);
    const bool static_decode = shared.decode_capacity > 0;
    CHECK(static_decode && hidden.size(0) > 0 && hidden.size(0) <= 16);  // W8N_C1_Q16_1
    const int64_t committed = shared.decode_capacity / config_.ratio;
    const std::optional<torch::Tensor> dynamic_visible =
        std::make_optional(torch::floor_divide(
            positions.narrow(0, 0, 1) + positions.numel(), config_.ratio));  // W8O_DYN_VIS_C1A
    if (!shared.key_read.has_value()) {
      shared.key_read.emplace(shared.key,
                              shared.key_table,
                              committed,
                              committed,
                              dynamic_visible);
      shared.index_read.emplace(shared.index,
                                shared.index_table,
                                committed,
                                committed,
                                dynamic_visible);
      shared.materialized_committed = committed;
    }
    CHECK_EQ(shared.materialized_committed, committed);
    if (indexer_) {
      const bool all_fit =
          config_.short_context_indexer && committed <= config_.index_topk &&
          (committed + config_.candidate_block_size - 1) /
                  config_.candidate_block_size <=
              config_.candidate_blocks;
      if (all_fit) {
        const torch::Tensor visible =
            indexer_plan_decode_enabled()
                ? indexer_plan_visible_dec(positions, shared)
                : torch::floor_divide(positions + 1, config_.ratio);
        std::optional<torch::Tensor> pool;
        if (config_.layer > config_.candidate_source &&
            config_.candidate_source >= 0) {
          CHECK_EQ(shared.candidates_layer, config_.candidate_source);
          CHECK(shared.candidates.has_value());
          pool = shared.candidates;
        }
        auto [indices, candidates] = DeepseekV41Indexer::select_all_visible(
            visible, committed, config_.candidate_block_size, pool);
        shared.topk = std::move(indices);
        if (config_.layer == config_.candidate_source) {
          shared.candidates = std::move(candidates);
          shared.candidates_layer = config_.layer;
        }
      } else {
        torch::Tensor index_query;
        torch::Tensor head_weights;
        if (pre_index_query.defined() && pre_head_weights.defined()) {
          index_query = pre_index_query;
          head_weights = pre_head_weights;
        } else {
          std::tie(index_query, head_weights) =
              indexer_->prepare_query(hidden, qr, positions, rope_table);
        }
        const torch::Tensor keys = shared.index_read->materialize();
        const torch::Tensor scores = indexer_->score(
            index_query,
            keys,
            head_weights,
            positions,
            committed,
            config_.ratio,
            indexer_plan_decode_enabled()
                ? indexer_plan_visible_i32_dec(positions, committed, shared)
                : torch::Tensor{});
        const torch::Tensor visible =
            indexer_plan_decode_enabled()
                ? indexer_plan_visible_dec(positions, shared)
                : torch::floor_divide(positions + 1, config_.ratio);
        if (config_.layer == config_.candidate_source) {
          shared.candidates = indexer_->candidates(scores,
                                                   visible,
                                                   config_.candidate_blocks,
                                                   config_.candidate_block_size);
          shared.candidates_layer = config_.layer;
        }
        std::optional<torch::Tensor> pool;
        if (config_.layer > config_.candidate_source &&
            config_.candidate_source >= 0) {
          CHECK_EQ(shared.candidates_layer, config_.candidate_source);
          CHECK(shared.candidates.has_value());
          pool = shared.candidates;
        }
        shared.topk =
            indexer_->select(scores, visible, config_.index_topk, pool);
      }
      shared.topk_layer = config_.layer;
    } else {
      CHECK_GE(shared.topk_layer, config_.source_layer);
      CHECK_LT(shared.topk_layer, config_.layer);
      CHECK(shared.topk.defined());
    }
    CHECK_EQ(shared.topk.size(0), hidden.size(0));
  }

  // Tile score -> candidates -> select along the query axis when
  // num_q * committed exceeds 32M FP32 elements (128 MiB) so ultra-long
  // prefills (64K..160K) never spike >2 GiB transient score+logits buffers or
  // fragment MUSACachingAllocator. Untouched (0 overhead) for <=16K and decode.
  torch::Tensor score_candidates_select_tiled(
      const torch::Tensor& index_query,
      const torch::Tensor& keys,
      const torch::Tensor& head_weights,
      const torch::Tensor& positions,
      const torch::Tensor& visible,
      const torch::Tensor& visible_i32,
      int64_t committed,
      bool emit_candidates,
      const std::optional<torch::Tensor>& pool,
      std::optional<torch::Tensor>* out_candidates,
      bool bf16_scores_guaranteed = false) const {
    const int64_t num_q = index_query.size(0);
    constexpr int64_t kMaxScoreElems = 32LL * 1024 * 1024;  // 128 MiB FP32
    if (num_q <= 64 || committed <= 0 || num_q * committed <= kMaxScoreElems) {
      const torch::Tensor scores = indexer_->score(
          index_query, keys, head_weights, positions, committed, config_.ratio,
          visible_i32);
      if (emit_candidates) {
        CHECK(out_candidates != nullptr);
        *out_candidates = indexer_->candidates(
            scores, visible, config_.candidate_blocks,
            config_.candidate_block_size);
      }
      return indexer_->select(
          scores, visible, config_.index_topk, pool, 0, bf16_scores_guaranteed);
    }
    int64_t tile_q = std::max<int64_t>(64, kMaxScoreElems / committed);
    tile_q = std::max<int64_t>(64, (tile_q / 4) * 4);
    torch::Tensor topk_out;
    torch::Tensor cand_out;
    LOG_FIRST_N(INFO, 4) << "V41_INDEXER_SCORE_TILED_ACTIVE layer="
                         << config_.layer << " num_q=" << num_q
                         << " committed=" << committed
                         << " tile_q=" << tile_q
                         << " cand=" << (emit_candidates ? 1 : 0);
    for (int64_t q0 = 0; q0 < num_q; q0 += tile_q) {
      const int64_t qn = std::min<int64_t>(tile_q, num_q - q0);
      const torch::Tensor iq_t = index_query.narrow(0, q0, qn).contiguous();
      const torch::Tensor hw_t = head_weights.narrow(0, q0, qn).contiguous();
      const torch::Tensor pos_t = positions.narrow(0, q0, qn).contiguous();
      const torch::Tensor vis_t = visible.narrow(0, q0, qn).contiguous();
      const torch::Tensor vis_i32_t =
          visible_i32.defined() ? visible_i32.narrow(0, q0, qn).contiguous()
                                : torch::Tensor{};
      std::optional<torch::Tensor> pool_t;
      if (pool.has_value()) {
        pool_t = pool->narrow(0, q0, qn).contiguous();
      }
      const torch::Tensor scores_t = indexer_->score(
          iq_t, keys, hw_t, pos_t, committed, config_.ratio, vis_i32_t);
      if (emit_candidates) {
        const torch::Tensor cands_t = indexer_->candidates(
            scores_t, vis_t, config_.candidate_blocks,
            config_.candidate_block_size);
        if (!cand_out.defined()) {
          cand_out = torch::empty({num_q, cands_t.size(1)}, cands_t.options());
        }
        cand_out.narrow(0, q0, qn).copy_(cands_t);
      }
      const torch::Tensor topk_t = indexer_->select(
          scores_t, vis_t, config_.index_topk, pool_t, 0,
          bf16_scores_guaranteed);
      if (!topk_out.defined()) {
        topk_out = torch::empty({num_q, topk_t.size(1)}, topk_t.options());
      }
      topk_out.narrow(0, q0, qn).copy_(topk_t);
    }
    if (emit_candidates) {
      CHECK(out_candidates != nullptr);
      *out_candidates = std::move(cand_out);
    }
    return topk_out;
  }

  torch::Tensor attend_prepared(const torch::Tensor& hidden,
                                const torch::Tensor& positions,
                                const torch::Tensor& rope_table,
                                const DeepseekV41AttentionCache& cache,
                                const torch::Tensor& swa_table,
                                const torch::Tensor& key_table,
                                const torch::Tensor& index_table,
                                int64_t context_length,
                                DeepseekV41AttentionRuntime& shared,
                                const torch::Tensor& query,
                                const torch::Tensor& current_kv,
                                const torch::Tensor& qr,
                                int64_t prefill_query_offset = -1,
                                const torch::Tensor& pre_index_query = {},
                                const torch::Tensor& pre_head_weights = {},
                                const torch::Tensor& pre_comp_values = {},
                                const torch::Tensor& pre_comp_scores = {},
                                bool use_tp8_h8 = false,
                                const torch::Tensor* prepacked_swa_rows = nullptr) {
    if (config_.mode == DeepseekV41AttentionMode::FULL &&
        prefill_query_offset < 0 &&
        shared.source_kv_layer != config_.layer) {
      publish(hidden,
              positions,
              rope_table,
              cache,
              swa_table,
              key_table,
              index_table,
              context_length - hidden.size(0),
              shared,
              pre_comp_values,
              pre_comp_scores);
    }
    std::optional<torch::Tensor> compressed;
    std::optional<torch::Tensor> picks;
    if (config_.mode != DeepseekV41AttentionMode::SWA) {
      CHECK_EQ(shared.source_layer, config_.source_layer);
      CHECK_EQ(shared.ratio, config_.ratio);
      const bool static_decode = shared.decode_capacity > 0;
      const bool late_graph = shared.late_graph_capacity > 0;
      CHECK(!static_decode || (hidden.size(0) > 0 && hidden.size(0) <= 16));  // W8N_C1_OTHER_Q16
      const int64_t committed =
          (static_decode ? shared.decode_capacity
                         : (late_graph ? shared.late_graph_capacity : context_length)) /
          config_.ratio;
      const bool reuse_read = (config_.decode_cache_read_reuse &&
                               (hidden.size(0) == 1 || static_decode)) ||
                              late_graph ||
                              (config_.prefill_cache_read_reuse &&
                               !static_decode && hidden.size(0) > 1);
      CHECK(!static_decode || reuse_read);
      if (reuse_read) {
        if (!shared.key_read.has_value()) {
          static const bool w5v_lazy_dv =
              util::get_bool_env("XLLM_DSV41_W5V_LAZY_DYN_VIS", true);
          const std::optional<torch::Tensor> dynamic_visible =
              (static_decode || late_graph)
                  ? std::make_optional(torch::floor_divide(
                        positions.narrow(0, 0, 1) + positions.numel(),
                        config_.ratio))  // W8O_DYN_VIS_C1B
                  : std::nullopt;
          (void)w5v_lazy_dv;
          static const bool w6p_zc_comp_cat = util::get_bool_env(
              "XLLM_DSV41_W6P_ZERO_COPY_COMPRESSED_CAT", false);
          int64_t zc_head_pad = 0;
          if (w6p_zc_comp_cat && !static_decode &&
              !dynamic_visible.has_value() && committed > 0) {
            zc_head_pad = config_.window +
                          std::max<int64_t>(current_kv.size(0), config_.window);
          }
          shared.key_read.emplace(shared.key,
                                  shared.key_table,
                                  committed,
                                  committed,
                                  dynamic_visible,
                                  zc_head_pad);
          shared.index_read.emplace(shared.index,
                                    shared.index_table,
                                    committed,
                                    committed,
                                    dynamic_visible);
          shared.materialized_committed = committed;
        }
        CHECK_EQ(shared.materialized_committed, committed);
      }
      if (indexer_) {
        const bool all_fit = config_.short_context_indexer && static_decode &&
                             committed <= config_.index_topk &&
                             (committed + config_.candidate_block_size - 1) /
                                     config_.candidate_block_size <=
                                 config_.candidate_blocks;
        if (all_fit && config_.mode == DeepseekV41AttentionMode::REINDEX &&
            shared.packed_kv_all_fit && shared.packed_kv_rows.defined() &&
            shared.packed_kv_source_layer == config_.source_layer &&
            shared.topk.defined()) {
          // Wave 5D-5: On all_fit REINDEX (L24,28,32,36), visible compressed keys are identical to L20!
          LOG_FIRST_N(INFO, 2) << "V41_W5D_ALLFIT_REINDEX_SKIP layer=" << config_.layer;
        } else if (all_fit) {
          // Every reachable compressed row fits in both selection budgets.
          // Compression/index-K publication above remains active so a later
          // graph bucket can use the ordinary scored path without lost state.
          const torch::Tensor visible =
              indexer_plan_decode_enabled()
                  ? indexer_plan_visible_dec(positions, shared)
                  : torch::floor_divide(positions + 1, config_.ratio);
          std::optional<torch::Tensor> pool;
          if (config_.layer > config_.candidate_source &&
              config_.candidate_source >= 0) {
            CHECK_EQ(shared.candidates_layer, config_.candidate_source);
            CHECK(shared.candidates.has_value());
            pool = shared.candidates;
          }
          auto [indices, candidates] = DeepseekV41Indexer::select_all_visible(
              visible, committed, config_.candidate_block_size, pool);
          shared.topk = std::move(indices);
          if (config_.layer == config_.candidate_source) {
            shared.candidates = std::move(candidates);
            shared.candidates_layer = config_.layer;
          }
        } else {
          // Wave 5C-OPT3: C=1 Q=6 Query-Row TP8-sharded decode indexer (6x less candidates+select!).
          static const bool tp_shard_c1 =
              util::get_bool_env("XLLM_DSV41_TP_SHARD_DECODE_INDEXER_ALL", true);
          const bool do_c1_shard =
              tp_shard_c1 && static_decode && hidden.size(0) > 1 &&
              hidden.size(0) <= 16 && prefill_query_offset < 0 &&  // W8W_C1_SHARD_Q16
              decode_tp_group_ != nullptr && decode_tp_group_->world_size() == 8;
          if (do_c1_shard) {
            const int64_t qn = hidden.size(0);
            const int64_t q_step = (qn + 7) / 8;
            const int64_t rank = decode_tp_group_->rank();
            const int64_t qidx = (rank * q_step + q_step <= qn) ? (rank * q_step) : 0;
            const torch::Tensor pos1 = positions.narrow(0, qidx, q_step);
            torch::Tensor iq1, hw1;
            if (pre_index_query.defined() && pre_head_weights.defined()) {
              iq1 = pre_index_query.narrow(0, qidx, q_step);
              hw1 = pre_head_weights.narrow(0, qidx, q_step);
            } else {
              std::tie(iq1, hw1) = indexer_->prepare_query(
                  hidden.narrow(0, qidx, q_step), qr.narrow(0, qidx, q_step), pos1, rope_table);
            }
            static const bool w5v_skip_cand =
                util::get_bool_env("XLLM_DSV41_W5V_SKIP_ALLFIT_CANDIDATES", true);
            const bool cand_all_fit =
                w5v_skip_cand &&
                ((committed + config_.candidate_block_size - 1) /
                     config_.candidate_block_size <=
                 config_.candidate_blocks);
            std::optional<torch::Tensor> pool;
            if (!cand_all_fit && config_.layer > config_.candidate_source &&
                config_.candidate_source >= 0) {
              CHECK_EQ(shared.candidates_layer, config_.candidate_source);
              CHECK(shared.candidates_tp_sharded && shared.candidates.has_value());
              pool = shared.candidates;
            }
            static const bool w8k_sqmma_c1 =
                util::get_bool_env("XLLM_DSV41_W8K_SQMMA_IDX_DECODE", false);
            static const bool paged_q1_scorer =
                util::get_bool_env("XLLM_DSV41_PAGED_INDEXER_SCORE_Q1", true);
            // W8Q_C1_BF16_SCORES_FLAG
            torch::Tensor scores1;
            bool c1_bf16_scores = false;
            if (w8k_sqmma_c1 && iq1.size(0) >= 1 && iq1.size(0) <= 2 && iq1.size(1) == 32 &&
                iq1.size(2) == 128 && shared.index.scalar_type() == torch::kBFloat16) {
              const torch::Tensor cand_t = pool.has_value() ? *pool : torch::Tensor{};
              scores1 = kernel::musa::deepseek_v41_sqmma_indexer_score_paged(
                  iq1, shared.index, shared.index_table, hw1, pos1,
                  committed, config_.ratio, cand_t, /*num_reqs=*/1);
              c1_bf16_scores = scores1.defined();
            }
            if (!scores1.defined() && paged_q1_scorer && iq1.size(0) >= 1 && iq1.size(0) <= 2 &&
                iq1.size(1) == 32 && iq1.size(2) == 128 &&
                shared.index.scalar_type() == torch::kBFloat16) {
              if (iq1.size(0) == 1) {
                scores1 = kernel::musa::v13_indexer_score_paged_q1_bf16(
                    iq1, shared.index, shared.index_table, hw1, pos1,
                    committed, config_.ratio);
              } else {
                const torch::Tensor cand_t = pool.has_value() ? *pool : torch::Tensor{};
                scores1 = kernel::musa::v13_w6m_indexer_score_paged_cand_bf16(
                    iq1, shared.index, shared.index_table, hw1, pos1,
                    committed, config_.ratio, cand_t);
              }
              c1_bf16_scores = true;
              LOG_FIRST_N(INFO, 2) << "V41_W5O_PAGED_Q1_SCORER_ACTIVE layer="
                                   << config_.layer << " committed=" << committed;
            } else if (!scores1.defined()) {
              const torch::Tensor keys =
                  reuse_read
                      ? shared.index_read->materialize()
                      : DeepseekV41TokenCache(shared.index)
                            .gather(shared.index_table, committed, committed);
              scores1 = indexer_->score(
                  iq1, keys, hw1, pos1, committed, config_.ratio);
            }
            // W9R_IDX_FIX_C1 (uses q_step=2 for Q=10!)
            static const bool w9r_idx_c1_en =
                util::get_bool_env("XLLM_DSV41_W8O_TREE_2B", false);
            if (w9r_idx_c1_en && (qn == 6 || qn == 8 || qn == 10 || qn == 12 || qn == 16)) {
              kernel::musa::v13_w8o_tree_2b_fix_idx_scores(
                  iq1, shared.index, shared.index_table, hw1, positions,
                  scores1, qidx, q_step, qn, config_.ratio, committed, 0);
            }
            if (!cand_all_fit && config_.layer == config_.candidate_source) {
              shared.candidates = indexer_->candidates(
                  scores1, pos1, config_.candidate_blocks,
                  config_.candidate_block_size, config_.ratio);
              shared.candidates_layer = config_.layer;
              shared.candidates_tp_sharded = true;
            } else if (cand_all_fit && config_.layer == config_.candidate_source) {
              LOG_FIRST_N(INFO, 2) << "V41_W5V_SKIP_ALLFIT_CANDIDATES_ACTIVE committed="
                                   << committed;
            }
            static const bool short_unpad_c1 =
                util::get_bool_env("XLLM_DSV41_SHORT_UNPAD_TOPK", true);
            torch::Tensor topk1 = indexer_->select(
                scores1, pos1, config_.index_topk, pool, config_.ratio, c1_bf16_scores);  // W8Q_C1_PASS_BF16
            const int64_t pad = config_.index_topk - topk1.size(1);
            if (pad > 0 && (!short_unpad_c1 || (topk1.size(1) % 4 != 0))) {
              topk1 = torch::cat(
                  {topk1, torch::full({q_step, pad}, -1, topk1.options())}, -1);
            }
            const int64_t k_cols = topk1.size(1);
            torch::Tensor t1c = topk1.contiguous();
            torch::Tensor all8;
            static const bool w10c_fused_u16_c1 =
                util::get_bool_env("XLLM_DSV41_W10B_FUSED_TOPK_U16_AG", true);
            if (w10c_fused_u16_c1 && committed <= 65534 &&
                t1c.scalar_type() == torch::kInt32 && (t1c.numel() % 8) == 0) {
              if (auto cag = musa_allgather_topk_u16_custom(decode_tp_group_, t1c)) {
                all8 = cag->reshape({8 * q_step, k_cols});
                LOG_FIRST_N(INFO, 2) << "V41_W10C_FUSED_C1_TOPK_U16_AG_ACTIVE layer=" << config_.layer;
              }
            }
            if (!all8.defined()) {
              if (auto cag = musa_allgather_custom(decode_tp_group_, t1c)) {
                all8 = cag->reshape({8 * q_step, k_cols});
              } else {
                all8 = decode_tp_group_->allgather_base_sync(t1c)
                           .reshape({8 * q_step, k_cols});
              }
            }
            shared.topk = all8.narrow(0, 0, qn).contiguous();
            LOG_FIRST_N(INFO, 2) << "V41_W5C_SHARD_INDEXER_C1 layer=" << config_.layer
                                 << " q=" << qn << " committed=" << committed;
          } else if (!static_decode && use_tp8_h8 &&
                     decode_tp_group_ != nullptr &&
                     decode_tp_group_->world_size() == 8 &&
                     hidden.size(0) >= 64 &&
                     ((hidden.size(0) % 8) == 0 ||
                      (config_.layer < config_.candidate_source &&
                       util::get_bool_env("XLLM_DSV41_W6K_TP8_IDX_PAD", true))) &&
                     !pre_index_query.defined() &&
                     util::get_bool_env("XLLM_DSV41_W6C_PREFILL_TP8_INDEXER", true)) {
            // W6C-1b / W6K-3b: 8x TP-sharded prefill indexer (also handles non-mult8 rows on early layers!)
            const int64_t world = 8;
            const int64_t rank = decode_tp_group_->rank();
            const int64_t orig_n = hidden.size(0);
            const int64_t padded_n = ((orig_n + world - 1) / world) * world;
            const int64_t pad_n = padded_n - orig_n;
            const int64_t lrows = padded_n / world;
            const int64_t r0 = rank * lrows;
            torch::Tensor p_hidden = hidden;
            torch::Tensor p_qr = qr;
            torch::Tensor p_pos = positions;
            if (pad_n > 0) {
              p_hidden = torch::cat({hidden, hidden.narrow(0, orig_n - 1, 1).expand({pad_n, hidden.size(1)})}, 0);
              p_qr = torch::cat({qr, qr.narrow(0, orig_n - 1, 1).expand({pad_n, qr.size(1)})}, 0);
              p_pos = torch::cat({positions, positions.narrow(0, orig_n - 1, 1).expand({pad_n})}, 0);
            }
            const torch::Tensor l_hidden = p_hidden.narrow(0, r0, lrows).contiguous();
            const torch::Tensor l_qr = p_qr.narrow(0, r0, lrows).contiguous();
            const torch::Tensor l_pos = p_pos.narrow(0, r0, lrows).contiguous();
            auto [index_query, head_weights] =
                indexer_->prepare_query(l_hidden, l_qr, l_pos, rope_table);
            static const bool indexer_plan_fused =
                util::get_bool_env("XLLM_DSV41_INDEXER_PLAN_FUSED", true);
            const bool use_indexer_plan = indexer_plan_fused && (pad_n == 0);
            const torch::Tensor full_vis =
                use_indexer_plan
                    ? indexer_plan_visible(positions, shared)
                    : torch::floor_divide(p_pos + 1, config_.ratio);
            const torch::Tensor l_vis = full_vis.narrow(0, r0, lrows).contiguous();
            static const bool w8l_pf_skip_cand =
                util::get_bool_env("XLLM_DSV41_W5V_SKIP_ALLFIT_CANDIDATES", true);
            const bool cand_all_fit_pf =
                w8l_pf_skip_cand &&
                ((committed + config_.candidate_block_size - 1) /
                     config_.candidate_block_size <=
                 config_.candidate_blocks);
            std::optional<torch::Tensor> pool;
            if (!cand_all_fit_pf && config_.layer > config_.candidate_source &&
                config_.candidate_source >= 0) {
              CHECK_EQ(shared.candidates_layer, config_.candidate_source);
              CHECK(shared.candidates.has_value());
              if (shared.candidates->size(0) == lrows) {
                pool = shared.candidates;
              } else {
                pool = shared.candidates->narrow(0, r0, lrows);
              }
            }
            static const bool w8k_sqmma_pf_tp8 =
                util::get_bool_env("XLLM_DSV41_W8K_SQMMA_IDX_PREFILL", false);
            torch::Tensor scores;
            if (w8k_sqmma_pf_tp8 && shared.index.defined() && shared.index_table.defined()) {
              const torch::Tensor cand_t = pool.has_value() ? *pool : torch::Tensor{};
              scores = kernel::musa::deepseek_v41_sqmma_indexer_score_paged(
                  index_query, shared.index, shared.index_table, head_weights,
                  l_pos, committed, config_.ratio, cand_t, /*num_reqs=*/1);
              if (scores.defined()) {
                LOG_FIRST_N(INFO, 4) << "V41_W8L_SQMMA_PF_TP8_ACTIVE layer=" << config_.layer
                                     << " lrows=" << lrows << " committed=" << committed
                                     << " cand=" << (pool.has_value() ? 1 : 0);
              }
            }
            torch::Tensor l_topk;
            if (!scores.defined()) {
              const torch::Tensor keys =
                  reuse_read
                      ? shared.index_read->materialize()
                      : DeepseekV41TokenCache(shared.index)
                            .gather(shared.index_table, committed, committed);
              const torch::Tensor l_vis_i32 =
                  use_indexer_plan
                      ? indexer_plan_visible_i32(positions, committed, shared)
                            .narrow(0, r0, lrows)
                            .contiguous()
                      : torch::Tensor{};
              const bool emit_cand =
                  (!cand_all_fit_pf && config_.layer == config_.candidate_source);
              l_topk = score_candidates_select_tiled(
                  index_query,
                  keys,
                  head_weights,
                  l_pos,
                  l_vis,
                  l_vis_i32,
                  committed,
                  emit_cand,
                  pool,
                  emit_cand ? &shared.candidates : nullptr);
              if (emit_cand) {
                shared.candidates_layer = config_.layer;
                shared.candidates_tp_sharded = true;
              }
            } else {
              if (!cand_all_fit_pf && config_.layer == config_.candidate_source) {
                shared.candidates =
                    indexer_->candidates(scores,
                                         l_vis,
                                         config_.candidate_blocks,
                                         config_.candidate_block_size);
                shared.candidates_layer = config_.layer;
                shared.candidates_tp_sharded = true;
              }
              l_topk =
                  indexer_->select(scores, l_vis, config_.index_topk, pool, 0, true);
            }
            const int64_t pad = config_.index_topk - l_topk.size(1);
            if (pad > 0) {
              l_topk = torch::cat(
                  {l_topk, torch::full({lrows, pad}, -1, l_topk.options())}, -1);
            }
            torch::Tensor l_topk_c = l_topk.contiguous();
            torch::Tensor full_topk;
            if (late_graph && committed <= 65534 &&
                l_topk_c.scalar_type() == torch::kInt32 && (l_topk_c.numel() % 8) == 0) {
              if (auto cag = musa_allgather_topk_u16_custom(decode_tp_group_, l_topk_c)) {
                full_topk = cag->reshape({padded_n, l_topk_c.size(1)});
              }
            }
            if (!full_topk.defined()) {
              if (auto cag = musa_allgather_custom(decode_tp_group_, l_topk_c)) {
                full_topk = cag->reshape({padded_n, l_topk_c.size(1)});
              } else {
                full_topk =
                    decode_tp_group_->allgather_base_sync(l_topk_c)
                        .reshape({padded_n, l_topk_c.size(1)});
              }
            }
            shared.topk = (pad_n > 0) ? full_topk.narrow(0, 0, orig_n).contiguous() : std::move(full_topk);
            LOG_FIRST_N(INFO, 2) << "V41_W6C_PREFILL_TP8_INDEXER_ACTIVE layer="
                                 << config_.layer << " rows=" << hidden.size(0)
                                 << " lrows=" << lrows;
          } else {
            torch::Tensor index_query;
            torch::Tensor head_weights;
            if (pre_index_query.defined() && pre_head_weights.defined()) {
              index_query = pre_index_query;
              head_weights = pre_head_weights;
            } else {
              std::tie(index_query, head_weights) =
                  indexer_->prepare_query(hidden, qr, positions, rope_table);
            }
            static const bool indexer_plan_fused =
                util::get_bool_env("XLLM_DSV41_INDEXER_PLAN_FUSED", true);
            const bool use_indexer_plan =
                indexer_plan_fused &&
                (!static_decode || indexer_plan_decode_enabled());
            const torch::Tensor visible =
                use_indexer_plan
                    ? (static_decode
                           ? indexer_plan_visible_dec(positions, shared)
                           : indexer_plan_visible(positions, shared))
                    : torch::floor_divide(positions + 1, config_.ratio);
            static const bool w8l_fb_skip_cand =
                util::get_bool_env("XLLM_DSV41_W5V_SKIP_ALLFIT_CANDIDATES", true);
            const bool cand_all_fit_fb =
                w8l_fb_skip_cand &&
                ((committed + config_.candidate_block_size - 1) /
                     config_.candidate_block_size <=
                 config_.candidate_blocks);
            std::optional<torch::Tensor> pool;
            if (!cand_all_fit_fb && config_.layer > config_.candidate_source &&
                config_.candidate_source >= 0) {
              CHECK_EQ(shared.candidates_layer, config_.candidate_source);
              CHECK(shared.candidates.has_value());
              pool = shared.candidates;
            }
            static const bool w8k_sqmma_pf_fb =
                util::get_bool_env("XLLM_DSV41_W8K_SQMMA_IDX_PREFILL", false);
            static const bool w8k_sqmma_dec_fb =
                util::get_bool_env("XLLM_DSV41_W8K_SQMMA_IDX_DECODE", false);
            torch::Tensor scores;
            if ((static_decode ? w8k_sqmma_dec_fb : w8k_sqmma_pf_fb) &&
                shared.index.defined() && shared.index_table.defined()) {
              const torch::Tensor cand_t = pool.has_value() ? *pool : torch::Tensor{};
              scores = kernel::musa::deepseek_v41_sqmma_indexer_score_paged(
                  index_query, shared.index, shared.index_table, head_weights,
                  positions, committed, config_.ratio, cand_t, /*num_reqs=*/1);
            }
            if (!scores.defined()) {
              const torch::Tensor keys =
                  reuse_read
                      ? shared.index_read->materialize()
                      : DeepseekV41TokenCache(shared.index)
                            .gather(shared.index_table, committed, committed);
              const torch::Tensor vis_i32 =
                  use_indexer_plan
                      ? (static_decode
                             ? indexer_plan_visible_i32_dec(
                                   positions, committed, shared)
                             : indexer_plan_visible_i32(
                                   positions, committed, shared))
                      : torch::Tensor{};
              const bool emit_cand =
                  (!cand_all_fit_fb && config_.layer == config_.candidate_source);
              shared.topk = score_candidates_select_tiled(
                  index_query,
                  keys,
                  head_weights,
                  positions,
                  visible,
                  vis_i32,
                  committed,
                  emit_cand,
                  pool,
                  emit_cand ? &shared.candidates : nullptr);
              if (emit_cand) {
                shared.candidates_layer = config_.layer;
                shared.candidates_tp_sharded = false;
              }
            } else {
              if (!cand_all_fit_fb && config_.layer == config_.candidate_source) {
                shared.candidates =
                    indexer_->candidates(scores,
                                         visible,
                                         config_.candidate_blocks,
                                         config_.candidate_block_size);
                shared.candidates_layer = config_.layer;
                shared.candidates_tp_sharded = false;
              }
              shared.topk =
                  indexer_->select(scores, visible, config_.index_topk, pool, 0, true);
            }
          }
        }
        shared.topk_layer = config_.layer;
      } else {
        CHECK_GE(shared.topk_layer, config_.source_layer);
        CHECK_LT(shared.topk_layer, config_.layer);
        CHECK(shared.topk.defined());
        if (use_tp8_h8 && shared.decode_capacity == 0 &&
            decode_tp_group_ != nullptr &&
            shared.topk.size(0) * decode_tp_group_->world_size() ==
                hidden.size(0)) {
          torch::Tensor tk_c = shared.topk.contiguous();
          if (auto cag = musa_allgather_custom(decode_tp_group_, tk_c)) {
            shared.topk = cag->reshape({hidden.size(0), tk_c.size(1)});
          } else {
            shared.topk =
                decode_tp_group_->allgather_base_sync(tk_c)
                    .reshape({hidden.size(0), tk_c.size(1)});
          }
          LOG_FIRST_N(INFO, 2) << "V41_W6E_LATE_TP8_TOPK_AG layer="
                               << config_.layer << " rows=" << hidden.size(0);
        }
      }
      CHECK_EQ(shared.topk.size(0), hidden.size(0));
      static const bool direct_paged_c1 =
          util::get_bool_env("XLLM_DSV41_DECODE_DIRECT_PAGED_KEY_READ", true);
      static const bool reuse_packed_kv_chk =
          util::get_bool_env("XLLM_DSV41_DECODE_REUSE_PACKED_KV", true);
      const std::string& sparse_lib_chk =
          use_tp8_h8 ? config_.decode_h8_sparse_library_path
                     : config_.sparse_library_path;
      const bool will_use_c1_paged =
          direct_paged_c1 && reuse_packed_kv_chk && static_decode &&
          shared.swa_replay_start == 0 && prefill_query_offset < 0 &&
          config_.verify_fused_swa_read && !sparse_lib_chk.empty() &&
          hidden.size(0) >= 1 && hidden.size(0) <= 16;  // W8N_C1_PAGED_Q16
      if (!will_use_c1_paged) {
        compressed = reuse_read
                         ? shared.key_read->materialize()
                         : DeepseekV41TokenCache(shared.key)
                               .gather(shared.key_table, committed, committed);
      }
      static const bool short_unpad_topk =
          util::get_bool_env("XLLM_DSV41_SHORT_UNPAD_TOPK", true);
      const int64_t padding = config_.index_topk - shared.topk.size(1);
      CHECK_GE(padding, 0);
      if (padding == 0 || (short_unpad_topk && static_decode && shared.swa_replay_start == 0)) {
        picks = shared.topk;
      } else {
        picks = torch::cat(
            {shared.topk,
             torch::full({hidden.size(0), padding}, -1, shared.topk.options())},
            -1);
      }
    }
    // Wave 5C-OPT2 + Wave 5H-2: C=1 static_decode fast path: zero-materialize direct paged key read + REUSE packed KV!
    static const bool reuse_packed_kv =
        util::get_bool_env("XLLM_DSV41_DECODE_REUSE_PACKED_KV", true);
    const std::string& sparse_lib =
        use_tp8_h8 ? config_.decode_h8_sparse_library_path
                   : config_.sparse_library_path;
    if (reuse_packed_kv && shared.decode_capacity > 0 &&
        shared.swa_replay_start == 0 && prefill_query_offset < 0 &&
        config_.verify_fused_swa_read && !sparse_lib.empty() &&
        hidden.size(0) >= 1 && hidden.size(0) <= 16) {  // W8X2_Q16_C1KV
      const bool can_reuse =
          shared.packed_kv_rows.defined() &&
          shared.packed_kv_source_layer == config_.source_layer &&
          ((config_.mode == DeepseekV41AttentionMode::REUSE &&
            shared.packed_kv_topk_layer == shared.topk_layer) ||
           (config_.mode == DeepseekV41AttentionMode::REINDEX &&
            shared.packed_kv_all_fit)) &&
          shared.packed_kv_num_reqs == 1 &&
          shared.packed_kv_per_req_q == hidden.size(0);
      torch::Tensor all_rows, all_picks, all_slots;
      bool c1_swa_scatter_fused = false;
      static const bool w9k_c1_fuse_swa_scatter =
          util::get_bool_env("XLLM_DSV41_W9K_FUSE_SWA_SCATTER", true);
      if (can_reuse) {
        all_rows = shared.packed_kv_rows;
        all_picks = shared.packed_kv_picks;
        all_slots = shared.packed_kv_slots;
        c1_swa_scatter_fused = kernel::musa::deepseek_v41_swa_verify_update_swa_only_batched(
            cache.swa, current_kv, swa_table, positions, config_.window,
            shared.packed_kv_rows_per_req, shared.packed_kv_rows,
            w9k_c1_fuse_swa_scatter ? all_slots : torch::Tensor{});
        LOG_FIRST_N(INFO, 2) << "V41_W5C_C1_REUSE_PACKED_KV_ACTIVE layer=" << config_.layer
                             << " q=" << hidden.size(0)
                             << " fuse_scatter=" << (c1_swa_scatter_fused ? 1 : 0);
      } else if (!compressed.has_value() && config_.mode != DeepseekV41AttentionMode::SWA &&
                 picks.has_value()) {
        const int64_t c1_committed = shared.decode_capacity / config_.ratio;
        std::tie(all_rows, all_picks, all_slots) =
            kernel::musa::deepseek_v41_swa_verify_read_batched_paged(
                cache.swa, current_kv, swa_table, positions, config_.window,
                shared.key, {shared.key_table}, c1_committed, picks.value(),
                config_.ratio);  // W8O_SWA_RATIO_4
        LOG_FIRST_N(INFO, 2) << "V41_W5H_C1_DIRECT_PAGED_KEY_ACTIVE layer=" << config_.layer
                             << " committed=" << c1_committed;
      } else {
        std::vector<torch::Tensor> comp_views;
        if (compressed.has_value()) {
          comp_views.push_back(compressed.value());
        }
        std::tie(all_rows, all_picks, all_slots) =
            kernel::musa::deepseek_v41_swa_verify_read_batched(
                cache.swa, current_kv, swa_table, positions, config_.window,
                comp_views, picks, config_.ratio);  // W8O_SWA_RATIO_5
      }
      // Wave 5J-2: Save packed KV for BOTH C1_DIRECT_PAGED_KEY and fallback branches so
      // all 28 REUSE layers (and short-ctx REINDEX layers) hit can_reuse on C=1!
      if (!can_reuse && config_.mode != DeepseekV41AttentionMode::SWA) {
        shared.packed_kv_source_layer = config_.source_layer;
        shared.packed_kv_topk_layer = shared.topk_layer;
        shared.packed_kv_num_reqs = 1;
        shared.packed_kv_per_req_q = hidden.size(0);
        shared.packed_kv_rows_per_req = all_rows.size(0);
        shared.packed_kv_rows = all_rows;
        shared.packed_kv_picks = all_picks;
        shared.packed_kv_slots = all_slots;
        shared.packed_kv_all_fit =
            config_.short_context_indexer &&
            shared.decode_capacity > 0 &&
            (shared.decode_capacity / config_.ratio) <= config_.index_topk;
      }
      const torch::Tensor attended =
          kernel::musa::deepseek_v41_mate_sparse_attention_prepared(
              query, all_rows, all_picks,
              use_tp8_h8 ? sink_tp8_ : weights_.sink,
              config_.scale, sparse_lib);
      if (!c1_swa_scatter_fused) {
        kernel::musa::deepseek_v4_scatter_cache(cache.swa, all_slots, current_kv);
      }
      return attended;
    }
    torch::Tensor comp_padded_buf;
    int64_t comp_head_pad = 0;
    if (shared.decode_capacity == 0 && compressed.has_value() &&
        shared.key_read.has_value() && shared.key_read->head_pad() > 0) {
      musaStreamCaptureStatus cap_st = musaStreamCaptureStatusNone;
      const bool capturing =
          (musaStreamIsCapturing(
               c10::musa::getCurrentMUSAStream(cache.swa.get_device()).stream(),
               &cap_st) == musaSuccess) &&
          (cap_st != musaStreamCaptureStatusNone);
      if (!capturing) {
        torch::Tensor cand_buf = shared.key_read->padded_buffer();
        const int64_t cand_pad = shared.key_read->head_pad();
        if (cand_buf.defined() &&
            cand_buf.size(0) == cand_pad + compressed->size(0) &&
            cand_buf.narrow(0, cand_pad, compressed->size(0)).data_ptr() ==
                compressed->data_ptr()) {
          comp_padded_buf = std::move(cand_buf);
          comp_head_pad = cand_pad;
        }
      }
    }
    const torch::Tensor attention =
        DeepseekV41PagedAttention(cache.swa,
                                  config_.window,
                                  config_.scale,
                                  sparse_lib,
                                  /*single_token_scatter=*/true,
                                  config_.decode_fused_swa_read,
                                  config_.verify_fused_swa_read,
                                  config_.prefill_fused_swa_commit,
                                  config_.prefill_wide_swa_commit)
            .forward_with_window_floor(
                query,
                current_kv,
                swa_table,
                context_length,
                use_tp8_h8 ? sink_tp8_ : weights_.sink,
                compressed,
                picks,
                positions,
                shared.swa_replay_start,
                /*static_verify=*/shared.decode_capacity > 0,
                prefill_query_offset,
                comp_padded_buf,
                comp_head_pad,
                /*late_graph_128=*/shared.late_graph_capacity > 0,
                &shared.late128_kv_buf,
                &shared.late128_picks_buf,
                &shared.late128_picks_layer,
                shared.topk_layer,
                prepacked_swa_rows);
    return attention;
  }

  static int64_t prefill_projection_rank_rows(int64_t rows, int64_t world) {
    constexpr int64_t tile = kDeepseekV41PrefillTileRows;
    return ((rows + world * tile - 1) / (world * tile)) * tile;
  }

  torch::Tensor prepare_partitioned_context_kv_local(
      const torch::Tensor& local_hidden,
      const torch::Tensor& local_positions,
      const torch::Tensor& rope_table,
      const torch::Tensor& query_kv,
      ProcessGroup& group) const {
    const DeepseekV41ProfileRange range("V41/Attention/context_kv_partitioned");
    const int64_t world = group.world_size();
    const int64_t count = local_hidden.size(0);
    const int64_t channels = projection_.head_dim();
    torch::Tensor local;
    if (query_kv.defined()) {
      CHECK_EQ(query_kv.sizes(), torch::IntArrayRef({count, channels}));
      local = query_kv;
    } else if (count <= kDeepseekV41PrefillMaxRows &&
               util::get_bool_env("XLLM_DSV41_COMPRESSOR_NO_TILE", true)) {
      local = projection_.prepare_context_kv(
          local_hidden, local_positions, rope_table);
    } else if (count <= kDeepseekV41PrefillTileRows) {
      local = projection_.prepare_context_kv(
          local_hidden, local_positions, rope_table);
    } else {
      std::vector<torch::Tensor> values;
      deepseek_v41_for_each_prefill_tile(
          count, [&](int64_t offset, int64_t tile_rows) {
            values.emplace_back(projection_.prepare_context_kv(
                local_hidden.narrow(0, offset, tile_rows),
                local_positions.narrow(0, offset, tile_rows),
                rope_table));
          });
      local = values.size() == 1 ? std::move(values.front())
                                 : torch::cat(values, 0);
    }
    CHECK_EQ(local.sizes(), torch::IntArrayRef({count, channels}));
    const DeepseekV41ProfileRange gather("V41/Attention/context_kv_allgather");
    torch::Tensor lk_c = local.contiguous();
    static const bool ipc_tiny_prefill =
        util::get_bool_env("XLLM_DSV41_PREFILL_IPC_SMALL_COLL", false);
    if (ipc_tiny_prefill && static_cast<int64_t>(lk_c.nbytes()) <= 1048576) {
      if (auto cag = musa_allgather_custom(&group, lk_c)) {
        return cag->reshape({world * count, channels});
      }
    }
    return group.allgather_base_sync(lk_c)
        .reshape({world * count, channels});
  }

  torch::Tensor prepare_partitioned_context_kv(const torch::Tensor& hidden,
                                               const torch::Tensor& positions,
                                               const torch::Tensor& rope_table,
                                               const torch::Tensor& query_kv,
                                               ProcessGroup& group) const {
    const int64_t world = group.world_size();
    const int64_t sequence_rows = hidden.size(0);
    if (sequence_rows % world == 0) {
      const int64_t count = sequence_rows / world;
      const int64_t offset = group.rank() * count;
      return prepare_partitioned_context_kv_local(
          hidden.narrow(0, offset, count),
          positions.narrow(0, offset, count),
          rope_table,
          query_kv,
          group);
    }
    const DeepseekV41ProfileRange range("V41/Attention/context_kv_partitioned");
    constexpr int64_t tile = kDeepseekV41PrefillTileRows;
    const int64_t rank_rows =
        prefill_projection_rank_rows(sequence_rows, world);
    const int64_t start = group.rank() * rank_rows;
    const int64_t rows =
        std::clamp<int64_t>(sequence_rows - start, 0, rank_rows);
    torch::Tensor local;
    // With one full tile per rank, the query path already computed this
    // rank's context KV with the identical 512-row projection.
    if (sequence_rows == world * tile && query_kv.defined()) {
      local = query_kv;
    } else {
      std::vector<torch::Tensor> values;
      deepseek_v41_for_each_prefill_tile(
          rows, [&](int64_t offset, int64_t count) {
            values.emplace_back(projection_.prepare_context_kv(
                hidden.narrow(0, start + offset, count),
                positions.narrow(0, start + offset, count),
                rope_table));
          });
      if (!values.empty()) {
        local = values.size() == 1 ? values.front() : torch::cat(values, 0);
      }
    }
    const int64_t channels = projection_.head_dim();
    if (rows < rank_rows) {
      torch::Tensor padded =
          torch::zeros({rank_rows, channels}, hidden.options());
      if (rows != 0) {
        padded.narrow(0, 0, rows).copy_(local);
      }
      local = std::move(padded);
    }
    CHECK_EQ(local.sizes(), torch::IntArrayRef({rank_rows, channels}));
    const DeepseekV41ProfileRange gather("V41/Attention/context_kv_allgather");
    static const bool w9_pf_ipc_ckv =
        util::get_bool_env("XLLM_DSV41_W9_PREFILL_IPC_ATTN", false);
    torch::Tensor lc_ckv = local.contiguous();
    if (w9_pf_ipc_ckv && static_cast<int64_t>(lc_ckv.nbytes()) <= 1572864) {
      if (auto cag = musa_allgather_custom(&group, lc_ckv)) {
        return cag->reshape({world * rank_rows, channels})
            .narrow(0, 0, sequence_rows);
      }
    }
    return group.allgather_base_sync(lc_ckv)
        .reshape({world * rank_rows, channels})
        .narrow(0, 0, sequence_rows);
  }

  DeepseekV41Compressor make_compressor(
      const DeepseekV41AttentionCache& cache) {
    return DeepseekV41Compressor(weights_.compressor_kv,
                                 weights_.compressor_norm,
                                 weights_.compressor_gate,
                                 cache.compressor_kv_state,
                                 cache.compressor_score_state,
                                 config_.ratio,
                                 cache.swa.size(1),
                                 config_.epsilon,
                                 /*fused_pair_pool=*/true,
                                 compressor_kv_gate_weight_);
  }

  void publish_partitioned_compressor_local(
      const torch::Tensor& local_hidden,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      int64_t start_position,
      DeepseekV41AttentionRuntime& shared,
      ProcessGroup& group,
      int64_t valid_total = -1) {
    const DeepseekV41ProfileRange range(
        "V41/Attention/compressor_partitioned_publish");
    CHECK(indexer_ != nullptr);
    CHECK_EQ(shared.decode_capacity, 0);
    auto compressor = make_compressor(cache);
    const int64_t world = group.world_size();
    const int64_t count = local_hidden.size(0);
    const int64_t total = count * world;
    const int64_t real_total = valid_total > 0 ? valid_total : total;
    const int64_t channels = weights_.compressor_kv.size(0);
    const bool paired = config_.ratio == 2;
    const int64_t width = channels * (paired ? 2 : 1);
    torch::Tensor local;
    {
      const DeepseekV41ProfileRange projection_range(
          "V41/Attention/compressor_local_projection");
      static const bool w6j_pf_bf16_comp =
          util::get_bool_env("XLLM_DSV41_W6J_BF16_F32_COMPRESSOR", true);
      if (!paired) {
        local = torch::linear(local_hidden, weights_.compressor_kv);
      } else if (w6j_pf_bf16_comp && compressor_kv_gate_bf16_.defined() &&
                 local_hidden.scalar_type() == torch::kBFloat16) {
        {
          kernel::musa::TvmffiStreamGuard stream_guard(local_hidden.device());
          local = kernel::musa::deepseek_v4_gate_bf16_fp32(
              local_hidden, compressor_kv_gate_bf16_, std::nullopt);
        }
        if (!local.defined()) {
          const torch::Tensor local_fp32 = local_hidden.to(torch::kFloat32);
          local = torch::linear(local_fp32, compressor_kv_gate_weight_);
        } else {
          LOG_FIRST_N(INFO, 2) << "V41_W6J_PREFILL_BF16_F32_COMPRESSOR_ACTIVE layer="
                               << config_.layer << " rows=" << count;
        }
      } else if (compressor_kv_gate_weight_.defined()) {
        const torch::Tensor local_fp32 = local_hidden.to(torch::kFloat32);
        local = torch::linear(local_fp32, compressor_kv_gate_weight_);
      } else {
        auto [values, scores] = compressor.project_prefill(local_hidden);
        local = torch::cat({values, scores}, 1);
      }
    }
    CHECK_EQ(local.sizes(), torch::IntArrayRef({count, width}));
    static const bool local_comp_publish =
        util::get_bool_env("XLLM_DSV41_LOCAL_COMPRESSOR_PUBLISH", true);
    static const bool mk_local_pub_padded_fb =
        util::get_bool_env("XLLM_DSV41_MK_LOCAL_PUB_PADDED", true);
    const bool fb_pad_ok =
        (real_total == total) ||
        (mk_local_pub_padded_fb && real_total > 0 && real_total < total &&
         (total - real_total) < count &&
         (start_position + total) <= rope_table.size(0));
    const bool can_local_publish =
        local_comp_publish && fb_pad_ok &&
        (!paired || ((start_position % 2 == 0) && (count % 2 == 0)));
    if (can_local_publish) {
      const int64_t local_start = start_position + group.rank() * count;
      const auto local_values = local.narrow(1, 0, channels).contiguous();
      const auto local_scores =
          paired ? local.narrow(1, channels, channels).contiguous()
                 : torch::Tensor{};
      torch::Tensor fb_tail_f32;
      if (paired && ((real_total & 1) == 1)) {
        if (group.rank() == world - 1) {
          const int64_t loc_tail = (real_total - 1) - (world - 1) * count;
          fb_tail_f32 = torch::cat(
              {local_values.narrow(0, loc_tail, 1),
               local_scores.narrow(0, loc_tail, 1)},
              0).contiguous();
        } else {
          fb_tail_f32 = torch::zeros({2, channels}, local_values.options());
        }
      }
      auto [local_latent, local_starts] = compressor.forward_projected_only(
          local_values, local_scores, local_start, swa_table);
      const torch::Tensor local_idx =
          indexer_->prepare_key(local_latent, local_starts, rope_table);
      const torch::Tensor local_fp4 =
          kernel::musa::deepseek_v41_rope_fp4_quant(local_latent.contiguous(),
                                                    local_starts,
                                                    rope_table,
                                                    /*group_size=*/16,
                                                    /*e4m3_scale=*/true);
      torch::Tensor all_idx;
      torch::Tensor all_fp4;
      torch::Tensor all_tail_f32;
      {
        const DeepseekV41ProfileRange gather(
            "V41/Attention/compressor_compressed_allgather");
        static const bool w6p_comp_ipc =
            util::get_bool_env("XLLM_DSV41_W9X_COMP_IPC_AG", false) ||
            util::get_bool_env("XLLM_DSV41_W6P_IPC_PREFILL_AG", false);
        torch::Tensor li_c = local_idx.contiguous();
        torch::Tensor lf_c = local_fp4.contiguous();
        static const bool mk_pf_fuse_comp_ag =
            util::get_bool_env("XLLM_DSV41_MK_PF_FUSE_COMP_AG", true);
        if (!w6p_comp_ipc && mk_pf_fuse_comp_ag &&
            li_c.dim() >= 1 && lf_c.dim() >= 1 &&
            li_c.size(0) == lf_c.size(0) && li_c.size(0) > 0) {
          const int64_t ln = li_c.size(0);
          const int64_t li_bytes = static_cast<int64_t>(li_c.nbytes());
          const int64_t lf_bytes = static_cast<int64_t>(lf_c.nbytes());
          const int64_t tail_bytes =
              fb_tail_f32.defined() ? static_cast<int64_t>(fb_tail_f32.nbytes()) : 0;
          torch::Tensor li_u8 = li_c.view(torch::kUInt8).reshape({li_bytes});
          torch::Tensor lf_u8 = lf_c.view(torch::kUInt8).reshape({lf_bytes});
          torch::Tensor cat_u8 =
              (tail_bytes > 0)
                  ? torch::cat({li_u8, lf_u8,
                                fb_tail_f32.contiguous().view(torch::kUInt8).reshape({tail_bytes})},
                               0).contiguous()
                  : torch::cat({li_u8, lf_u8}, 0).contiguous();
          const int64_t chunk_bytes = li_bytes + lf_bytes + tail_bytes;
          torch::Tensor all_u8_raw =
              group.allgather_base_sync(cat_u8).reshape({world, chunk_bytes});
          auto i_shape = li_c.sizes().vec();
          i_shape[0] = world * ln;
          auto f_shape = lf_c.sizes().vec();
          f_shape[0] = world * ln;
          all_idx = all_u8_raw.narrow(1, 0, li_bytes).contiguous()
                        .view(li_c.scalar_type()).reshape(i_shape);
          all_fp4 = all_u8_raw.narrow(1, li_bytes, lf_bytes).contiguous()
                        .view(lf_c.scalar_type()).reshape(f_shape);
          if (tail_bytes > 0) {
            all_tail_f32 = all_u8_raw[world - 1]
                               .narrow(0, li_bytes + lf_bytes, tail_bytes)
                               .clone()
                               .view(torch::kFloat32)
                               .reshape({2, channels});
          }
          LOG_FIRST_N(INFO, 2) << "V41_MK_PF_FUSE_COMP_AG_ACTIVE layer="
                               << config_.layer << " rows=" << (world * ln)
                               << " chunk_bytes=" << chunk_bytes;
        }
        if (!all_idx.defined() && w6p_comp_ipc && static_cast<int64_t>(li_c.nbytes()) <= 2097152) {
          if (auto cag = musa_allgather_custom(&group, li_c)) {
            all_idx = cag->flatten(0, 1);
          }
        }
        if (!all_idx.defined()) {
          all_idx = group.allgather_base_sync(li_c).flatten(0, 1);
        }
        if (!all_fp4.defined() && w6p_comp_ipc && static_cast<int64_t>(lf_c.nbytes()) <= 2097152) {
          if (auto cag = musa_allgather_custom(&group, lf_c)) {
            all_fp4 = cag->flatten(0, 1);
          }
        }
        if (!all_fp4.defined()) {
          all_fp4 = group.allgather_base_sync(lf_c).flatten(0, 1);
        }
        if (fb_tail_f32.defined() && !all_tail_f32.defined()) {
          all_tail_f32 = fb_tail_f32.clone();
          group.broadcast(all_tail_f32, world - 1);
        }
      }
      const int64_t real_compressed = real_total / config_.ratio;
      if (all_idx.size(0) > real_compressed) {
        all_idx = all_idx.narrow(0, 0, real_compressed);
        all_fp4 = all_fp4.narrow(0, 0, real_compressed);
      }
      if (all_tail_f32.defined()) {
        (void)compressor.forward_projected_only(
            all_tail_f32.narrow(0, 0, 1).contiguous(),
            all_tail_f32.narrow(0, 1, 1).contiguous(),
            start_position + real_total - 1,
            swa_table);
      }
      const auto idx_opts =
          torch::TensorOptions().device(local_hidden.device()).dtype(torch::kInt64);
      const int64_t all_n = all_idx.size(0);
      const torch::Tensor all_slots =
          torch::arange(all_n, idx_opts) + (start_position / config_.ratio);
      DeepseekV41TokenCache(cache.index).commit(all_idx, all_slots, index_table);
      DeepseekV41TokenCache(cache.key).commit(all_fp4, all_slots, key_table);
      shared.key_read.reset();
      shared.index_read.reset();
      shared.materialized_committed = -1;
      shared.key = cache.key;
      shared.key_table = key_table;
      shared.index = cache.index;
      shared.index_table = index_table;
      shared.ratio = config_.ratio;
      shared.source_layer = config_.layer;
      shared.topk = torch::Tensor{};
      shared.topk_layer = -1;
      LOG_FIRST_N(INFO, 2)
          << "V41_LOCAL_COMPRESSOR_PUBLISH layer=" << config_.layer
          << " local_rows=" << count << " compressed_rows=" << all_n;
      return;
    }
    torch::Tensor projected;
    {
      const DeepseekV41ProfileRange gather(
          "V41/Attention/compressor_projection_allgather");
      static const bool w6p_comp_ipc =
          util::get_bool_env("XLLM_DSV41_W9X_COMP_IPC_AG", false) ||
          util::get_bool_env("XLLM_DSV41_W6P_IPC_PREFILL_AG", false);
      torch::Tensor loc_c = local.contiguous();
      if (w6p_comp_ipc && static_cast<int64_t>(loc_c.nbytes()) <= 2097152) {
        if (auto cag = musa_allgather_custom(&group, loc_c)) {
          projected = cag->reshape({total, width});
        }
      }
      if (!projected.defined()) {
        projected = group.allgather_base_sync(loc_c).reshape({total, width});
      }
      if (real_total < total) {
        projected = projected.narrow(0, 0, real_total);
      }
    }
    static const bool compressor_no_tile =
        util::get_bool_env("XLLM_DSV41_COMPRESSOR_NO_TILE", true);
    if (compressor_no_tile) {
      const auto values = projected.narrow(1, 0, channels).contiguous();
      const auto scores =
          paired ? projected.narrow(1, channels, channels).contiguous()
                 : torch::Tensor{};
      auto [latent, starts] = compressor.forward_projected_only(
          values, scores, start_position, swa_table);
      publish_compressed(latent,
                         starts,
                         rope_table,
                         cache,
                         key_table,
                         index_table,
                         shared);
    } else {
      deepseek_v41_for_each_prefill_tile(
          total, [&](int64_t offset, int64_t tile_rows) {
            const auto tile = projected.narrow(0, offset, tile_rows);
            const auto values = tile.narrow(1, 0, channels).contiguous();
            const auto scores =
                paired ? tile.narrow(1, channels, channels).contiguous()
                       : torch::Tensor{};
            auto [latent, starts] = compressor.forward_projected_only(
                values, scores, start_position + offset, swa_table);
            publish_compressed(latent,
                               starts,
                               rope_table,
                               cache,
                               key_table,
                               index_table,
                               shared);
          });
    }
  }

  void publish_partitioned_compressor(const torch::Tensor& hidden,
                                      const torch::Tensor& rope_table,
                                      const DeepseekV41AttentionCache& cache,
                                      const torch::Tensor& swa_table,
                                      const torch::Tensor& key_table,
                                      const torch::Tensor& index_table,
                                      int64_t start_position,
                                      DeepseekV41AttentionRuntime& shared,
                                      ProcessGroup& group) {
    const int64_t world = group.world_size();
    const int64_t total = hidden.size(0);
    if (total % world == 0) {
      const int64_t count = total / world;
      publish_partitioned_compressor_local(
          hidden.narrow(0, group.rank() * count, count),
          rope_table,
          cache,
          swa_table,
          key_table,
          index_table,
          start_position,
          shared,
          group);
      return;
    }
    const DeepseekV41ProfileRange range(
        "V41/Attention/compressor_partitioned_publish");
    CHECK(indexer_ != nullptr);
    CHECK_EQ(shared.decode_capacity, 0);
    auto compressor = make_compressor(cache);
    const int64_t rank_rows = prefill_projection_rank_rows(total, world);
    const int64_t start = group.rank() * rank_rows;
    const int64_t rows = std::clamp<int64_t>(total - start, 0, rank_rows);
    const int64_t channels = weights_.compressor_kv.size(0);
    const bool paired = config_.ratio == 2;
    const int64_t width = channels * (paired ? 2 : 1);
    torch::Tensor local;
    {
      const DeepseekV41ProfileRange projection_range(
          "V41/Attention/compressor_local_projection");
      std::vector<torch::Tensor> tiles;
      deepseek_v41_for_each_prefill_tile(
          rows, [&](int64_t offset, int64_t count) {
            auto [values, scores] = compressor.project_prefill(
                hidden.narrow(0, start + offset, count));
            tiles.emplace_back(paired ? torch::cat({values, scores}, 1)
                                      : std::move(values));
          });
      if (!tiles.empty()) {
        local =
            tiles.size() == 1 ? std::move(tiles.front()) : torch::cat(tiles, 0);
      }
      if (rows < rank_rows) {
        const auto options =
            hidden.options().dtype(paired ? torch::kFloat32 : torch::kBFloat16);
        auto padded = torch::zeros({rank_rows, width}, options);
        if (rows != 0) {
          padded.narrow(0, 0, rows).copy_(local);
        }
        local = std::move(padded);
      }
    }
    CHECK_EQ(local.sizes(), torch::IntArrayRef({rank_rows, width}));
    torch::Tensor projected;
    {
      const DeepseekV41ProfileRange gather(
          "V41/Attention/compressor_projection_allgather");
      projected = group.allgather_base_sync(local.contiguous())
                      .reshape({world * rank_rows, width})
                      .narrow(0, 0, total);
    }
    // Projection is row independent. Run the original stateful pool and
    // cache commits in the original tile order using exactly the same rows.
    deepseek_v41_for_each_prefill_tile(
        total, [&](int64_t offset, int64_t count) {
          const auto tile = projected.narrow(0, offset, count);
          const auto values = tile.narrow(1, 0, channels).contiguous();
          const auto scores =
              paired ? tile.narrow(1, channels, channels).contiguous()
                     : torch::Tensor{};
          auto [latent, starts] =
              compressor.forward_projected(hidden.narrow(0, offset, count),
                                           values,
                                           scores,
                                           start_position + offset,
                                           swa_table);
          publish_compressed(latent,
                             starts,
                             rope_table,
                             cache,
                             key_table,
                             index_table,
                             shared);
        });
  }

  // W8O_C1_PUBLISH_TREE2B
  void publish(const torch::Tensor& hidden,
               const torch::Tensor& positions,
               const torch::Tensor& rope_table,
               const DeepseekV41AttentionCache& cache,
               const torch::Tensor& swa_table,
               const torch::Tensor& key_table,
               const torch::Tensor& index_table,
               int64_t start_position,
               DeepseekV41AttentionRuntime& shared,
               const torch::Tensor& pre_comp_values = {},
               const torch::Tensor& pre_comp_scores = {}) {
    CHECK(indexer_ != nullptr);
    // W9R2_C1_PUBLISH_Q10
    if (shared.decode_capacity > 0 && (hidden.size(0) == 6 || hidden.size(0) == 8 || hidden.size(0) == 10 || hidden.size(0) == 12 || hidden.size(0) == 16)) {
      if (config_.ratio == 2 && weights_.compressor_kv.size(0) == 512 &&
          cache.compressor_kv_state.has_value() &&
          cache.compressor_score_state.has_value()) {
        const torch::Tensor h_c =
            hidden.scalar_type() == weights_.compressor_kv.scalar_type()
                ? hidden : hidden.to(weights_.compressor_kv.scalar_type());
        torch::Tensor kv_v = pre_comp_values.defined()
            ? pre_comp_values
            : torch::linear(h_c, weights_.compressor_kv);
        torch::Tensor sc_v = pre_comp_scores.defined()
            ? pre_comp_scores
            : torch::linear(h_c, weights_.compressor_gate.value());
        torch::Tensor fused = torch::cat(
            {kv_v.to(torch::kFloat32).contiguous(), sc_v.to(torch::kFloat32).contiguous()}, 1);
        auto kv_st = cache.compressor_kv_state.value();
        auto sc_st = cache.compressor_score_state.value();
        auto [latent, rope_starts, scatter_starts] =
            kernel::musa::deepseek_v41_pair_pool_verify_batched_norm_tree(
                fused, swa_table, kv_st, sc_st, positions,
                weights_.compressor_norm, config_.epsilon,
                cache.swa.size(1), /*num_reqs=*/1, /*per_req_q=*/hidden.size(0));
        publish_compressed(latent, rope_starts, rope_table, cache,
                           key_table, index_table, shared, scatter_starts);
        return;
      } else if (config_.ratio == 1) {
        const torch::Tensor h_c1 =
            hidden.scalar_type() == weights_.compressor_kv.scalar_type()
                ? hidden : hidden.to(weights_.compressor_kv.scalar_type());
        torch::Tensor kv_v = pre_comp_values.defined()
            ? pre_comp_values
            : torch::linear(h_c1, weights_.compressor_kv);
        torch::Tensor latent = deepseek_v41_rms_norm(
            kv_v.to(hidden.scalar_type()).contiguous(), weights_.compressor_norm, config_.epsilon);
        torch::Tensor scatter_starts =
            kernel::musa::v13_w8o_linear_scatter_starts(positions, 1, hidden.size(0));
        publish_compressed(latent, positions.contiguous(), rope_table, cache,
                           key_table, index_table, shared, scatter_starts);
        return;
      }
    }
    auto compressor = make_compressor(cache);
    auto [latent, starts] =
        pre_comp_values.defined()
            ? (shared.decode_capacity > 0
                   ? compressor.forward_static_projected(
                         hidden,
                         pre_comp_values,
                         pre_comp_scores,
                         positions,
                         start_position % 2 == 1,
                         swa_table)
                   : compressor.forward_projected(hidden,
                                                  pre_comp_values,
                                                  pre_comp_scores,
                                                  start_position,
                                                  swa_table))
            : (shared.decode_capacity > 0
                   ? compressor.forward_static(
                         hidden, positions, start_position % 2 == 1, swa_table)
                   : compressor.forward(hidden, start_position, swa_table));
    publish_compressed(
        latent, starts, rope_table, cache, key_table, index_table, shared);
  }

  void publish_compressed(const torch::Tensor& latent,
                          const torch::Tensor& starts,
                          const torch::Tensor& rope_table,
                          const DeepseekV41AttentionCache& cache,
                          const torch::Tensor& key_table,
                          const torch::Tensor& index_table,
                          DeepseekV41AttentionRuntime& shared,
                          const torch::Tensor& scatter_starts_opt = {}) {
    const torch::Tensor& scatter_starts =
        scatter_starts_opt.defined() ? scatter_starts_opt : starts;
    const torch::Tensor index_values =
        indexer_->prepare_key(latent, starts, rope_table);
    DeepseekV41TokenCache(cache.index)
        .commit(index_values, scatter_starts, index_table, config_.ratio);
    const torch::Tensor values =
        kernel::musa::deepseek_v41_rope_fp4_quant(latent.contiguous(),
                                                  starts,
                                                  rope_table,
                                                  /*group_size=*/16,
                                                  /*e4m3_scale=*/true);
    DeepseekV41TokenCache(cache.key).commit(
        values, scatter_starts, key_table, config_.ratio);
    // Source publication invalidates all materialized read views. Runtime
    // itself is a forward-local object, so no token/request can inherit them.
    shared.key_read.reset();
    shared.index_read.reset();
    shared.materialized_committed = -1;
    shared.key = cache.key;
    shared.key_table = key_table;
    shared.index = cache.index;
    shared.index_table = index_table;
    shared.ratio = config_.ratio;
    shared.source_layer = config_.layer;
    shared.topk = torch::Tensor{};
    shared.topk_layer = -1;
  }

  struct SharedSideStreamPool {
    std::vector<c10::Stream> streams;
    c10::Event fork_event;
    std::vector<c10::Event> join_events;

    explicit SharedSideStreamPool(const torch::Device& device)
        : fork_event(device.type()) {
      streams.reserve(7);
      join_events.reserve(7);
      for (int i = 0; i < 7; ++i) {
        streams.push_back(
            c10::musa::getStreamFromPool(/*isHighPriority=*/false,
                                         device.index())
                .unwrap());
        join_events.emplace_back(device.type());
      }
    }
  };

  static SharedSideStreamPool& shared_side_pool(const torch::Device& device) {
    static std::mutex mu;
    static std::unordered_map<int32_t, std::unique_ptr<SharedSideStreamPool>>
        pools;
    std::lock_guard<std::mutex> lock(mu);
    auto& slot = pools[device.index()];
    if (!slot) {
      slot = std::make_unique<SharedSideStreamPool>(device);
    }
    return *slot;
  }

  template <typename Fn>
  void run_batched_streams(const torch::Device& device,
                           int64_t num_reqs,
                           std::initializer_list<const torch::Tensor*> inputs,
                           Fn&& fn,
                           std::vector<torch::Tensor>& outputs) {
    static const bool enable_multi_stream =
        util::get_bool_env("XLLM_DSV41_ATTENTION_MULTI_STREAM", false);
    // Clamp <= 2: MUSA 5.1.0 Graph capture races when >1 side stream fans out
    // from a single shared fork_event.
    static const int64_t configured_streams = std::clamp<int64_t>(
        util::get_int_env("XLLM_DSV41_ATTENTION_NUM_STREAMS", 2), 2, 2);
    if (!enable_multi_stream || num_reqs <= 1) {
      for (int64_t row = 0; row < num_reqs; ++row) {
        outputs[row] = fn(row);
      }
      return;
    }
    const c10::Stream main =
        c10::musa::getCurrentMUSAStream(device.index()).unwrap();
    SharedSideStreamPool& pool = shared_side_pool(device);
    const int64_t want_side =
        std::min<int64_t>(num_reqs, configured_streams) - 1;
    std::vector<size_t> active_side;
    active_side.reserve(want_side);
    for (size_t i = 0;
         i < pool.streams.size() &&
         static_cast<int64_t>(active_side.size()) < want_side;
         ++i) {
      if (pool.streams[i] != main) {
        active_side.push_back(i);
      }
    }
    const int64_t max_side = static_cast<int64_t>(active_side.size());
    if (max_side <= 0) {
      for (int64_t row = 0; row < num_reqs; ++row) {
        outputs[row] = fn(row);
      }
      return;
    }
    const int64_t n_workers = 1 + max_side;
    LOG_FIRST_N(INFO, 2) << "Native V4.1 multi-stream batched attention: reqs="
                         << num_reqs << " workers=" << n_workers;
    const c10::impl::VirtualGuardImpl impl(device.type());
    pool.fork_event.record(main);
    for (int64_t w = 0; w < max_side; ++w) {
      const c10::Stream& side = pool.streams[active_side[w]];
      pool.fork_event.block(side);
      for (const torch::Tensor* t : inputs) {
        if (t != nullptr && t->defined() && t->device() == device) {
          impl.recordDataPtrOnStream(t->storage().data_ptr(), side);
        }
      }
    }
    for (int64_t w = 1; w < n_workers; ++w) {
      const size_t idx = active_side[w - 1];
      const c10::Stream& side = pool.streams[idx];
      c10::StreamGuard guard(side);
      for (int64_t row = w; row < num_reqs; row += n_workers) {
        outputs[row] = fn(row);
      }
      pool.join_events[idx].record(side);
    }
    for (int64_t row = 0; row < num_reqs; row += n_workers) {
      outputs[row] = fn(row);
    }
    for (int64_t w = 1; w < n_workers; ++w) {
      const size_t idx = active_side[w - 1];
      pool.join_events[idx].block(main);
      for (int64_t row = w; row < num_reqs; row += n_workers) {
        if (outputs[row].defined()) {
          impl.recordDataPtrOnStream(outputs[row].storage().data_ptr(), main);
        }
      }
    }
  }

  DeepseekV41AttentionConfig config_;
  DeepseekV41AttentionWeights weights_;
  DeepseekV41AttentionProjection projection_;
  std::unique_ptr<DeepseekV41Indexer> indexer_;
  torch::Tensor compressor_kv_gate_weight_;
  torch::Tensor compressor_kv_gate_bf16_;
  torch::Tensor compressor_kv_gate_tp8_;
  ProcessGroup* decode_tp_group_ = nullptr;
  bool decode_h8_enabled_ = false;
  torch::Tensor sink_tp8_;
};

}  // namespace xllm::layer
