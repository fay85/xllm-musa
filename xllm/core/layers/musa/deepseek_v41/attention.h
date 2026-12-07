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

#include "core/framework/parallel_state/process_group.h"
#include "core/kernels/musa/deepseek_v41/deepseek_v41_attention_quant.h"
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

// Only the CausalLM forward owns this rolling cross-layer handoff. Construct
// a new object for each forward, never retain candidate masks across requests.
// Persistent caches are scheduler owned and are published as tensor handles.
struct DeepseekV41AttentionRuntime {
  // Nonzero only for fixed-capacity C1 decode. Real visibility is positions+1.
  int64_t decode_capacity = 0;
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
  // Round 27 (port of sglang #42901): set when this source layer's compressed
  // KV was already written for every row before the late-tail switch; the
  // layer's own pass inside the tail then skips its compressor.
  int64_t source_kv_layer = -1;
  int64_t topk_layer = -1;
  torch::Tensor topk;
  int64_t candidates_layer = -1;
  std::optional<torch::Tensor> candidates;
  // Round 28 (sglang #45752/#45791 indexer plan port): the layer loop of
  // one forward hands every layer the same positions tensor, so
  // floor_divide(positions + 1, ratio) is layer-invariant. Eager prefill
  // computes it once per (positions, ratio) and every source layer reuses
  // the tensor, including the clamped int32 copy the score kernels read.
  // Decode and graph-captured paths keep per-call computation.
  int64_t plan_ratio = 0;
  int64_t plan_positions_numel = 0;
  int64_t plan_positions_dtype = -1;
  const void* plan_positions_ptr = nullptr;
  torch::Tensor plan_visible;
  torch::Tensor plan_visible_i32;
  int64_t plan_i32_committed = -1;
};

// Round 74 (XLLM_DSV41_VERIFY_DSA_BATCHED): batched eager verify chain.
// The per-request chain (once per request per layer, 320 calls/step at C8)
// launches the MATE dsa_prefill kernel with grid = query rows = 6 CTAs, and
// the per-layer calls serialize on the main stream — the Phase 1 census
// measured the family at 13.43 ms GPU/step (~44 us/launch, ~107 GB/s
// achieved; launch-shape bound, far under the ~420 GB/s copy class). The
// MATE kernel is row-independent (one CTA per query row, no cross-row state
// in the compiled schedule), so pooling every request's ring rows and picks
// into shared tensors and issuing ONE MATE launch per layer is bit-exact by
// construction: each query row consumes the same q bytes, the same gathered
// kv bytes (the ring reads write identical bytes into the pooled slices),
// and the same candidates (picks values shifted by the request's segment
// base resolve the same kv bytes; -1 stays -1). The per-request wide
// commits run after the single launch, exactly as each ran after its
// per-request attention in the legacy chain. =0 restores the per-request
// chain verbatim.
struct DeepseekV41VerifyBatchEntry {
  torch::Tensor query;        // [rows, heads, dim] view of the batched query
  torch::Tensor current_kv;   // [rows, dim] view of the batched current KV
  torch::Tensor block_table;  // [1, cols] row of the layer SWA table
  int64_t context_length = 0;
  std::optional<torch::Tensor> compressed;
  torch::Tensor picks;  // top-k picks (possibly unpadded, R73)
  int64_t pick_padding = 0;
  int64_t window_floor = 0;
};

class DeepseekV41VerifyBatchCollector final {
 public:
  DeepseekV41VerifyBatchCollector(const torch::Tensor& swa_cache,
                                  int64_t window,
                                  const torch::Tensor& sink,
                                  double scale,
                                  std::string library_path)
      : swa_(swa_cache),
        window_(window),
        sink_(sink),
        scale_(scale),
        library_(std::move(library_path)) {
    CHECK(swa_.defined() && sink_.defined());
  }

  void add(DeepseekV41VerifyBatchEntry entry) {
    std::lock_guard<std::mutex> lock(mu_);
    entries_.push_back(std::move(entry));
  }

  // Runs the deferred batched verify chain: per-request ring reads into the
  // pooled rows tensor, per-request picks into the pooled picks tensor
  // (valid slots shifted by the request's segment base), ONE MATE launch
  // over all query rows, then the per-request wide commits.
  torch::Tensor run(const torch::Tensor& batched_query) {
    std::lock_guard<std::mutex> lock(mu_);
    CHECK(!entries_.empty());
    CHECK(batched_query.is_contiguous());
    CHECK_EQ(batched_query.scalar_type(), swa_.scalar_type());
    CHECK_EQ(batched_query.dim(), 3);
    CHECK_EQ(batched_query.size(2), swa_.size(2));
    const int64_t channels = swa_.size(2);
    int64_t rows_total = 0;
    int64_t q_total = 0;
    int64_t pooled_width = 0;
    for (const DeepseekV41VerifyBatchEntry& entry : entries_) {
      rows_total += window_ + entry.query.size(0) +
                    (entry.compressed.has_value() ? entry.compressed->size(0)
                                                  : 0);
      q_total += entry.query.size(0);
      const int64_t columns =
          entry.picks.defined() ? entry.picks.size(1) : 0;
      pooled_width = std::max(
          pooled_width,
          (window_ + columns + entry.pick_padding + 63) / 64 * 64);
    }
    CHECK_EQ(batched_query.size(0), q_total);
    torch::Tensor pooled_rows =
        torch::empty({rows_total, channels}, swa_.options());
    torch::Tensor pooled_picks = torch::empty(
        {q_total, pooled_width}, swa_.options().dtype(torch::kInt32));
    // Round 75 (XLLM_DSV41_RING_TAIL_BATCHED): one multi-segment
    // paged_ring_rows_with_tail_batched launch fills every entry's
    // [window | queries | compressed] pooled slice — flat unit grid over
    // all segments, per-segment page arithmetic and copies identical to
    // the per-entry kernel below, same bytes at the same addresses (each
    // segment's output base is its pooled_rows.narrow(0, row_base, total)
    // slice). The ring reads have no data dependency on the picks kernels
    // (picks derive positions from current_kv and write pooled_picks), so
    // issuing the batched read first is schedule-only. =0 — or a segment
    // shape the wrapper does not cover (it returns false without
    // launching) — runs the per-entry read loop verbatim (R74 state).
    static const bool ring_tail_batched = util::get_bool_env(
        "XLLM_DSV41_RING_TAIL_BATCHED", true);
    bool ring_batch_launched = false;
    if (ring_tail_batched) {
      std::vector<torch::Tensor> ring_tables;
      std::vector<int64_t> ring_previous;
      std::vector<torch::Tensor> ring_current;
      std::vector<torch::Tensor> ring_compressed;
      std::vector<int64_t> ring_row_bases;
      ring_tables.reserve(entries_.size());
      ring_previous.reserve(entries_.size());
      ring_current.reserve(entries_.size());
      ring_compressed.reserve(entries_.size());
      ring_row_bases.reserve(entries_.size());
      int64_t ring_base = 0;
      for (const DeepseekV41VerifyBatchEntry& entry : entries_) {
        const int64_t queries = entry.query.size(0);
        const int64_t compressed_rows =
            entry.compressed.has_value() ? entry.compressed->size(0) : 0;
        ring_tables.push_back(entry.block_table);
        ring_previous.push_back(entry.context_length - queries);
        ring_current.push_back(entry.current_kv);
        ring_compressed.push_back(entry.compressed.has_value()
                                      ? *entry.compressed
                                      : torch::Tensor());
        ring_row_bases.push_back(ring_base);
        ring_base += window_ + queries + compressed_rows;
      }
      ring_batch_launched =
          kernel::musa::deepseek_v41_paged_ring_read_full_into_batched(
              swa_, ring_tables, ring_previous, window_, ring_current,
              ring_compressed, pooled_rows, ring_row_bases);
    }
    int64_t rows_base = 0;
    int64_t q_base = 0;
    for (const DeepseekV41VerifyBatchEntry& entry : entries_) {
      const int64_t queries = entry.query.size(0);
      CHECK_EQ(entry.query.size(1), batched_query.size(1));
      CHECK_EQ(entry.current_kv.sizes(),
               torch::IntArrayRef({queries, channels}));
      CHECK_EQ(entry.current_kv.scalar_type(), swa_.scalar_type());
      CHECK(entry.block_table.defined());
      CHECK_EQ(entry.block_table.dim(), 2);
      CHECK_EQ(entry.block_table.size(0), 1);
      CHECK(entry.compressed.has_value() == entry.picks.defined());
      const int64_t previous = entry.context_length - queries;
      const int64_t compressed_rows =
          entry.compressed.has_value() ? entry.compressed->size(0) : 0;
      const int64_t total = window_ + queries + compressed_rows;
      if (!ring_batch_launched) {
        kernel::musa::deepseek_v41_paged_ring_read_full_into(
            swa_,
            entry.block_table,
            previous,
            window_,
            entry.current_kv,
            entry.compressed,
            pooled_rows.narrow(0, rows_base, total));
      }
      std::optional<torch::Tensor> extra;
      if (entry.picks.defined()) {
        extra = entry.picks;
      }
      kernel::musa::deepseek_v41_swa_prefill_sparse_picks_from_base_offset(
          previous,
          queries,
          entry.current_kv,
          extra,
          entry.window_floor,
          window_,
          window_ + queries,
          compressed_rows,
          entry.pick_padding,
          pooled_width,
          pooled_picks.narrow(0, q_base, queries),
          rows_base);
      rows_base += total;
      q_base += queries;
    }
    const torch::Tensor attended =
        kernel::musa::deepseek_v41_mate_sparse_attention_prepared(
            batched_query, pooled_rows, pooled_picks, sink_, scale_,
            library_);
    // Round 76 (XLLM_DSV41_SCATTER_WIDE_BATCHED): one multi-segment
    // scatter_wide commit (claim + commit + one owners zero-fill) covers
    // every entry's verify rows — flat rows are (request, row)
    // lexicographic, so the greatest-row atomicMax winner is exactly the
    // row the sequential per-request loop writes last, and every slot
    // pattern (within-request block reuse or cross-request) lands the
    // same final cache bytes; the two-pass ownership argument is
    // unchanged. =0 — or a segment shape the wrapper does not cover (it
    // returns false without launching) — runs the per-entry loop
    // verbatim (R75 state).
    static const bool scatter_wide_batched = util::get_bool_env(
        "XLLM_DSV41_SCATTER_WIDE_BATCHED", true);
    bool scatter_batch_launched = false;
    if (scatter_wide_batched) {
      std::vector<torch::Tensor> scatter_tables;
      std::vector<int64_t> scatter_previous;
      std::vector<torch::Tensor> scatter_values;
      scatter_tables.reserve(entries_.size());
      scatter_previous.reserve(entries_.size());
      scatter_values.reserve(entries_.size());
      for (const DeepseekV41VerifyBatchEntry& entry : entries_) {
        scatter_tables.push_back(entry.block_table);
        scatter_previous.push_back(entry.context_length -
                                   entry.query.size(0));
        scatter_values.push_back(entry.current_kv);
      }
      scatter_batch_launched =
          kernel::musa::deepseek_v41_scatter_wide_prefill_cache_batched(
              swa_, scatter_tables, scatter_previous, scatter_values);
    }
    if (!scatter_batch_launched) {
      for (const DeepseekV41VerifyBatchEntry& entry : entries_) {
        const int64_t previous =
            entry.context_length - entry.query.size(0);
        kernel::musa::deepseek_v41_scatter_wide_prefill_cache_native(
            swa_,
            entry.block_table.contiguous(),
            previous,
            entry.current_kv.contiguous());
      }
    }
    return attended;
  }

 private:
  torch::Tensor swa_;
  int64_t window_;
  torch::Tensor sink_;
  double scale_;
  std::string library_;
  std::mutex mu_;
  std::vector<DeepseekV41VerifyBatchEntry> entries_;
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
        projection_(weights_.projection,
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

  torch::Tensor forward(const torch::Tensor& hidden,
                        const torch::Tensor& positions,
                        const torch::Tensor& rope_table,
                        const DeepseekV41AttentionCache& cache,
                        const torch::Tensor& swa_table,
                        const torch::Tensor& key_table,
                        const torch::Tensor& index_table,
                        int64_t context_length,
                        DeepseekV41AttentionRuntime& shared) {
    const DeepseekV41ProfileRange range("V41/Attention");
    CHECK_GE(context_length, hidden.size(0));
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

  // Round 27 (port of sglang #42901 write_tail_source_kv): write every row's
  // compressed KV for the source layer the late tail starts at, before the
  // tail switch. The layer's own pass inside the tail then skips its
  // compressor, also on a rank with no rows to write. `normalized` holds
  // every row, or this rank's slice under the early residual partition.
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
                            ProcessGroup* query_group) {
    const DeepseekV41ProfileRange range("V41/CED/tail_source_kv_write");
    CHECK(config_.mode == DeepseekV41AttentionMode::FULL);
    CHECK(indexer_ != nullptr);
    CHECK_EQ(shared.decode_capacity, 0);
    CHECK_GE(context_length, total_rows);
    CHECK_EQ(positions.numel(), total_rows);
    const int64_t previous = context_length - total_rows;
    if (normalized.size(0) != total_rows) {
      // Rank-local rows under the early residual partition.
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
                                           *query_group);
    } else if (config_.prefill_compressor_projection_partition &&
               query_group != nullptr &&
               total_rows >= query_group->world_size()) {
      publish_partitioned_compressor(normalized,
                                     rope_table,
                                     cache,
                                     swa_table,
                                     key_table,
                                     index_table,
                                     previous,
                                     shared,
                                     *query_group);
    } else if (total_rows <= kDeepseekV41PrefillTileRows) {
      publish(normalized,
              positions,
              rope_table,
              cache,
              swa_table,
              key_table,
              index_table,
              previous,
              shared);
    } else {
      // Pair pooling stores only its current tail. Keep all original write
      // boundaries before the late layers evaluate attention.
      deepseek_v41_for_each_prefill_tile(
          total_rows, [&](int64_t start, int64_t count) {
            publish(normalized.narrow(0, start, count),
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
    // The layer's own pass inside the tail skips its compressor; the late
    // layers and decode keep reading the full-row compressed KV above.
    shared.source_kv_layer = config_.layer;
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
      ProcessGroup* context_group) {
    const DeepseekV41ProfileRange range("V41/Attention/query_partition_local");
    CHECK(context_group != nullptr);
    CHECK_GT(world, 1);
    CHECK_EQ(context_group->rank(), rank);
    CHECK_EQ(context_group->world_size(), world);
    const int64_t count = local_hidden.size(0);
    const int64_t total = count * world;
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
    {
      const DeepseekV41ProfileRange query_range(
          "V41/Attention/local_projection");
      if (config_.prefill_query_only) {
        std::tie(query, qr) = projection_.prepare_query(
            local_hidden, local_positions, rope_table);
      } else {
        std::tie(query, unused_kv, qr) =
            projection_.prepare(local_hidden, local_positions, rope_table);
      }
    }
    LOG_FIRST_N(INFO, 2) << "V41_PREFILL_LOCAL_QUERY_PARTITION layer="
                         << config_.layer << " total=" << total
                         << " local=" << count
                         << " reused_kv=" << unused_kv.defined();
    torch::Tensor full_kv;
    {
      const DeepseekV41ProfileRange context_range("V41/Attention/context_kv");
      full_kv = prepare_partitioned_context_kv_local(
          local_hidden, local_positions, rope_table, unused_kv, *context_group);
    }
    if (config_.mode == DeepseekV41AttentionMode::FULL &&
        shared.source_kv_layer != config_.layer) {
      const int64_t previous = context_length - total;
      publish_partitioned_compressor_local(local_hidden,
                                           rope_table,
                                           cache,
                                           swa_table,
                                           key_table,
                                           index_table,
                                           previous,
                                           shared,
                                           *context_group);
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
      if (config_.prefill_query_only) {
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
  torch::Tensor forward_batched_decode(
      const torch::Tensor& hidden,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      const std::vector<int64_t>& context_lengths,
      std::vector<DeepseekV41AttentionRuntime>& runtime) {
    const DeepseekV41ProfileRange range("V41/Attention/batched_decode");
    const int64_t num_reqs = static_cast<int64_t>(context_lengths.size());
    CHECK_GT(num_reqs, 1);
    CHECK_LE(num_reqs, 64);
    CHECK_EQ(hidden.size(0) % num_reqs, 0);
    const int64_t per_req_q = hidden.size(0) / num_reqs;
    CHECK_GE(per_req_q, 1);
    CHECK_LE(per_req_q, 6);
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
    torch::Tensor query;
    torch::Tensor current_kv;
    torch::Tensor qr;
    std::tie(query, current_kv, qr) = projection_.prepare(
        hidden, positions, rope_table, /*static_verify=*/runtime[0].decode_capacity > 0);
    static const bool enable_batched_hoist =
        util::get_bool_env("XLLM_DSV41_BATCHED_DECODE_HOIST", true);
    torch::Tensor pre_comp_values;
    torch::Tensor pre_comp_scores;
    torch::Tensor pre_index_query;
    torch::Tensor pre_head_weights;
    if (enable_batched_hoist) {
      if (config_.mode == DeepseekV41AttentionMode::FULL) {
        if (config_.ratio == 1) {
          pre_comp_values =
              torch::linear(hidden, weights_.compressor_kv).contiguous();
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
      if (config_.mode != DeepseekV41AttentionMode::SWA &&
          indexer_ != nullptr) {
        bool any_needs_indexer = false;
        for (int64_t row = 0; row < num_reqs; ++row) {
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
            break;
          }
        }
        if (any_needs_indexer) {
          std::tie(pre_index_query, pre_head_weights) =
              indexer_->prepare_query(hidden, qr, positions, rope_table);
        }
      }
      if (pre_comp_values.defined() || pre_index_query.defined()) {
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
        const bool can_batch_indexer =
            enable_batched_indexer && all_same_cap && num_reqs <= 8 &&
            per_req_q <= 6 &&
            (indexer_ == nullptr ||
             (indexer_->has_score_aot() && pre_index_query.defined() &&
              pre_head_weights.defined()));
        if (can_batch_indexer) {
          // 1) Source layers publish new compressed KV/Index rows on main_stream.
          if (config_.mode == DeepseekV41AttentionMode::FULL) {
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
          // 2) Ensure materialized read views exist for all requests.
          const int64_t committed = uniform_cap / config_.ratio;
          std::vector<torch::Tensor> index_views;
          if (indexer_ != nullptr) {
            index_views.reserve(num_reqs);
          }
          comp_views.reserve(num_reqs);
          for (int64_t row = 0; row < num_reqs; ++row) {
            auto& rt = runtime[row];
            CHECK_EQ(rt.source_layer, config_.source_layer);
            CHECK_EQ(rt.ratio, config_.ratio);
            if (!rt.key_read.has_value()) {
              const int64_t off = row * per_req_q;
              const std::optional<torch::Tensor> dynamic_visible =
                  std::make_optional(torch::floor_divide(
                      positions.narrow(0, off + per_req_q - 1, 1) + 1,
                      config_.ratio));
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
            comp_views.push_back(rt.key_read->materialize());
            if (indexer_ != nullptr) {
              index_views.push_back(rt.index_read->materialize());
            }
          }
          // 3) Single-launch batched indexer score + candidates + radix topk!
          if (indexer_ != nullptr) {
            const torch::Tensor visible_all =
                torch::floor_divide(positions + 1, config_.ratio);
            const bool all_fit =
                config_.short_context_indexer &&
                committed <= config_.index_topk &&
                (committed + config_.candidate_block_size - 1) /
                        config_.candidate_block_size <=
                    config_.candidate_blocks;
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
              const torch::Tensor batched_scores = indexer_->score_batched(
                  pre_index_query,
                  index_views,
                  pre_head_weights,
                  positions,
                  committed,
                  config_.ratio);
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
            for (int64_t row = 0; row < num_reqs; ++row) {
              runtime[row].topk =
                  batched_topk.narrow(0, row * per_req_q, per_req_q);
              runtime[row].topk_layer = config_.layer;
            }
            const int64_t padding = config_.index_topk - batched_topk.size(1);
            CHECK_GE(padding, 0);
            all_extra =
                padding == 0
                    ? batched_topk
                    : torch::cat(
                          {batched_topk,
                           torch::full({hidden.size(0), padding},
                                       -1,
                                       batched_topk.options())},
                          -1);
          } else {
            std::vector<torch::Tensor> per_req_picks;
            per_req_picks.reserve(num_reqs);
            for (int64_t row = 0; row < num_reqs; ++row) {
              const auto& rt = runtime[row];
              CHECK_GE(rt.topk_layer, config_.source_layer);
              CHECK_LT(rt.topk_layer, config_.layer);
              CHECK(rt.topk.defined());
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
        } else {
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
      auto [all_rows, all_picks, all_slots] =
          kernel::musa::deepseek_v41_swa_verify_read_batched(cache.swa,
                                                             current_kv,
                                                             swa_table,
                                                             positions,
                                                             config_.window,
                                                             comp_views,
                                                             all_extra);
      const torch::Tensor attended =
          kernel::musa::deepseek_v41_mate_sparse_attention_prepared(
              query,
              all_rows,
              all_picks,
              weights_.sink,
              config_.scale,
              config_.sparse_library_path);
      kernel::musa::deepseek_v4_scatter_cache(cache.swa, all_slots, current_kv);
      return projection_.project_output(attended, positions, rope_table);
    }
    // Round 74 (XLLM_DSV41_VERIFY_DSA_BATCHED): batch the eager DSpark
    // verify chain's MATE launch across requests. The gate mirrors the
    // exact conditions under which every request takes the fused verify
    // chain (verify_chain_v2) and its decode_slot_shape wide commit;
    // =0 restores the per-request chain verbatim.
    static const bool verify_dsa_batched =
        util::get_bool_env("XLLM_DSV41_VERIFY_DSA_BATCHED", true);
    static const bool r74_chain_fused =
        util::get_bool_env("XLLM_DSV41_VERIFY_CHAIN_FUSED", true);
    static const bool r74_fused_slots =
        util::get_bool_env("XLLM_DSV41_PREFILL_FUSED_SLOTS", true);
    static const bool r74_decode_slots =
        util::get_bool_env("XLLM_DSV41_DECODE_FUSED_SLOTS", true);
    bool dsa_batch_verify =
        verify_dsa_batched && r74_chain_fused && r74_fused_slots &&
        r74_decode_slots && config_.prefill_wide_swa_commit &&
        !config_.sparse_library_path.empty() && per_req_q == 6 &&
        query.is_contiguous() && hidden.size(0) <= 512;
    if (dsa_batch_verify) {
      for (int64_t row = 0; row < num_reqs; ++row) {
        if (runtime[row].decode_capacity > 0) {
          dsa_batch_verify = false;
          break;
        }
      }
    }
    DeepseekV41VerifyBatchCollector verify_collector(
        cache.swa, config_.window, weights_.sink, config_.scale,
        config_.sparse_library_path);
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
                                 dsa_batch_verify ? &verify_collector
                                                  : nullptr);
        },
        attention);
    if (dsa_batch_verify) {
      for (int64_t row = 0; row < num_reqs; ++row) {
        CHECK(!attention[row].defined());
      }
      LOG_FIRST_N(INFO, 2) << "V41_VERIFY_DSA_BATCHED layer=" << config_.layer
                           << " reqs=" << num_reqs
                           << " rows=" << hidden.size(0);
      const torch::Tensor attended = verify_collector.run(query);
      return projection_.project_output(attended, positions, rope_table);
    }
    return projection_.project_output(
        torch::cat(attention, 0), positions, rope_table);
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
    // Round 59: route the eager draft read through the fused singular SWA
    // read kernel (the production static-path kernel) instead of the
    // per-request aten window chains. Constructive bit-identity: the kernel
    // writes the same ring rows (0.0f where position < 0, matching the aten
    // where-zeroing), the same picks (same mask per query row, int64, exact
    // window+queries width, no padding), and the attention entry is
    // unchanged. OFF (=0) restores the exact aten path.
    static const bool draft_fused_read = util::get_bool_env(
        "XLLM_DSV41_DRAFT_FUSED_READ", /*default_value=*/true);
    torch::Tensor previous_contexts_device;
    if (draft_fused_read) {
      previous_contexts_device =
          torch::tensor(previous_contexts,
                        torch::TensorOptions().dtype(torch::kInt64))
              .to(hidden.device(), /*non_blocking=*/true);
    }
    if (num_reqs == 1) {
      const torch::Tensor attention =
          draft_fused_read
              ? paged.forward_draft_block_static(
                    query, current_kv, swa_table, previous_contexts_device,
                    weights_.sink)
              : paged.forward_draft_block(
                    query, current_kv, swa_table, previous_contexts[0],
                    weights_.sink);
      return projection_.project_output(attention, positions, rope_table);
    }
    // Round 65: route the eager multi-request draft through the stock
    // batched read + prepared MATE call (the batched arm of
    // forward_draft_block_static below). The per-request fused reads and
    // the per-request MATE singular wrapper chains (ge/lt/logical_and/
    // where -1/to(int32)/full/cat 64-column padding) collapse into one
    // read launch and one attention launch per draft layer. Bit-identity:
    // swa_draft_read_batched writes the same per-request ring/current rows
    // concatenated in request order and the same picks per query row
    // (values offset by request * rows_per_req so each row addresses the
    // identical kv rows; -1 invalid entries and 64-column padding are
    // preserved - the singular path reaches the same int32 picks through
    // its own wrapper's where/to/pad chain); the singular and prepared
    // wrappers launch the same MATE kernel with the same arguments, and
    // the kernel is one CTA per query row (per-row independent). OFF (=0)
    // restores the per-request loop bit-for-bit.
    static const bool draft_batched_attn = util::get_bool_env(
        "XLLM_DSV41_DRAFT_BATCHED_ATTN", /*default_value=*/true);
    if (draft_fused_read && draft_batched_attn && num_reqs > 1 &&
        !config_.sparse_library_path.empty() && hidden.size(0) <= 512) {
      auto [all_rows, all_picks] =
          kernel::musa::deepseek_v41_swa_draft_read_batched(
              swa_cache, current_kv, swa_table, previous_contexts_device,
              config_.window);
      const torch::Tensor attended =
          kernel::musa::deepseek_v41_mate_sparse_attention_prepared(
              query, all_rows, all_picks, weights_.sink, config_.scale,
              config_.sparse_library_path);
      return projection_.project_output(attended, positions, rope_table);
    }
    std::vector<torch::Tensor> parts(num_reqs);
    run_batched_streams(
        hidden.device(),
        num_reqs,
        {&query, &current_kv, &swa_table, &swa_cache, &weights_.sink,
         &previous_contexts_device},
        [&](int64_t r) -> torch::Tensor {
          const int64_t off = r * per_req_q;
          return draft_fused_read
                     ? paged.forward_draft_block_static(
                           query.narrow(0, off, per_req_q),
                           current_kv.narrow(0, off, per_req_q),
                           swa_table.narrow(0, r, 1),
                           previous_contexts_device.narrow(0, r, 1),
                           weights_.sink)
                     : paged.forward_draft_block(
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
      const torch::Tensor attention = paged.forward_draft_block_static(
          query, current_kv, swa_table, previous_context, weights_.sink);
      return projection_.project_output(attention, positions, rope_table);
    }
    static const bool enable_batched_sparse_attn =
        util::get_bool_env("XLLM_DSV41_BATCHED_SPARSE_ATTN", true);
    if (enable_batched_sparse_attn && !config_.sparse_library_path.empty() &&
        hidden.size(0) <= 512) {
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
      return projection_.project_output(attended, positions, rope_table);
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
    return projection_.project_output(
        torch::cat(parts, 0), positions, rope_table);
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
  // Round 28 (sglang #45752/#45791 indexer plan port): one floor_divide per
  // forward replaces the per-source-layer recomputation of the indexer
  // visibility plan. The cached tensor is the identical op on the identical
  // positions input, so every consumer sees bit-exact values. The key
  // covers the layer-invariant positions view (data pointer, numel, dtype,
  // ratio); a fresh runtime per forward bounds the cache lifetime.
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

  // The score kernels read the clamp(0, committed) int32 view; committed is
  // layer-invariant within one forward, so the two-op conversion also runs
  // once per forward. Bit-exact against the per-call four-op chain.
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
    CHECK(static_decode && hidden.size(0) > 0 && hidden.size(0) <= 6);
    const int64_t committed = shared.decode_capacity / config_.ratio;
    const std::optional<torch::Tensor> dynamic_visible =
        std::make_optional(torch::floor_divide(
            positions.narrow(0, positions.numel() - 1, 1) + 1, config_.ratio));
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
            torch::floor_divide(positions + 1, config_.ratio);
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
            index_query, keys, head_weights, positions, committed, config_.ratio);
        const torch::Tensor visible =
            torch::floor_divide(positions + 1, config_.ratio);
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
                                DeepseekV41VerifyBatchCollector* verify_batch = nullptr) {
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
    // Round 73: pad width carried next to the (possibly unpadded) picks.
    int64_t pick_padding = 0;
    if (config_.mode != DeepseekV41AttentionMode::SWA) {
      CHECK_EQ(shared.source_layer, config_.source_layer);
      CHECK_EQ(shared.ratio, config_.ratio);
      const bool static_decode = shared.decode_capacity > 0;
      CHECK(!static_decode || (hidden.size(0) > 0 && hidden.size(0) <= 6));
      const int64_t committed =
          (static_decode ? shared.decode_capacity : context_length) /
          config_.ratio;
      const std::optional<torch::Tensor> dynamic_visible =
          static_decode ? std::make_optional(torch::floor_divide(
                              positions.narrow(0, positions.numel() - 1, 1) + 1,
                              config_.ratio))
                        : std::nullopt;
      const bool reuse_read = (config_.decode_cache_read_reuse &&
                               (hidden.size(0) == 1 || static_decode)) ||
                              (config_.prefill_cache_read_reuse &&
                               !static_decode && hidden.size(0) > 1);
      CHECK(!static_decode || reuse_read);
      if (reuse_read) {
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
      }
      if (indexer_) {
        const bool all_fit = config_.short_context_indexer && static_decode &&
                             committed <= config_.index_topk &&
                             (committed + config_.candidate_block_size - 1) /
                                     config_.candidate_block_size <=
                                 config_.candidate_blocks;
        if (all_fit) {
          // Every reachable compressed row fits in both selection budgets.
          // Compression/index-K publication above remains active so a later
          // graph bucket can use the ordinary scored path without lost state.
          const torch::Tensor visible =
              torch::floor_divide(positions + 1, config_.ratio);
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
          const torch::Tensor keys =
              reuse_read
                  ? shared.index_read->materialize()
                  : DeepseekV41TokenCache(shared.index)
                        .gather(shared.index_table, committed, committed);
          // Round 28: eager prefill reuses the per-forward visibility plan
          // (identical values, one computation). Decode paths and the OFF
          // arm keep the original per-call floor_divide chain.
          static const bool indexer_plan_fused =
              util::get_bool_env("XLLM_DSV41_INDEXER_PLAN_FUSED", true);
          const bool use_indexer_plan = indexer_plan_fused && !static_decode;
          torch::Tensor visible;
          if (use_indexer_plan) {
            visible = indexer_plan_visible(positions, shared);
          } else {
            visible = torch::floor_divide(positions + 1, config_.ratio);
          }
          const torch::Tensor scores =
              indexer_->score(index_query,
                              keys,
                              head_weights,
                              positions,
                              committed,
                              config_.ratio,
                              use_indexer_plan
                                  ? indexer_plan_visible_i32(
                                        positions, committed, shared)
                                  : torch::Tensor{});
          if (config_.layer == config_.candidate_source) {
            shared.candidates =
                indexer_->candidates(scores,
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
      compressed = reuse_read
                       ? shared.key_read->materialize()
                       : DeepseekV41TokenCache(shared.key)
                             .gather(shared.key_table, committed, committed);
      const int64_t padding = config_.index_topk - shared.topk.size(1);
      CHECK_GE(padding, 0);
      // Fixed pick width matches the Python reduction even for zero capacity.
      // Round 73 (XLLM_DSV41_PICKS_PADDING_FUSED): for the eager
      // multi-request decode shapes (>1 row per request, once per request
      // per layer — 320 calls/step at C8 verify) hand the UNPADDED topk
      // plus the pad width to the paged reader instead of building the -1
      // pad tensor with full/fill_/cat per call: the fused picks kernel
      // writes the pad columns itself (its tail fill covers
      // [window + columns, output_width) with -1), so the picks output is
      // byte-identical for any pad width. The paged side re-materializes
      // the padded tensor with the exact expression below for every
      // non-verify consumer. q == 1 keeps the aten chain (its
      // bounded-replay consumer is not pad-width aware); static decode and
      // partitioned calls keep it as well. =0 restores the aten chain
      // everywhere.
      static const bool picks_padding_fused = util::get_bool_env(
          "XLLM_DSV41_PICKS_PADDING_FUSED", true);
      if (picks_padding_fused && !static_decode && prefill_query_offset < 0 &&
          hidden.size(0) > 1) {
        picks = shared.topk;
        pick_padding = padding;
      } else {
        picks = torch::cat(
            {shared.topk,
             torch::full({hidden.size(0), padding}, -1,
                         shared.topk.options())},
            -1);
      }
    }
    if (verify_batch != nullptr) {
      DeepseekV41VerifyBatchEntry verify_entry;
      verify_entry.query = query;
      verify_entry.current_kv = current_kv;
      verify_entry.block_table = swa_table;
      verify_entry.context_length = context_length;
      verify_entry.compressed = compressed;
      verify_entry.picks = picks.has_value() ? *picks : torch::Tensor{};
      verify_entry.pick_padding = pick_padding;
      verify_entry.window_floor = shared.swa_replay_start;
      verify_batch->add(std::move(verify_entry));
      return torch::Tensor();
    }
    const torch::Tensor attention =
        DeepseekV41PagedAttention(cache.swa,
                                  config_.window,
                                  config_.scale,
                                  config_.sparse_library_path,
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
                weights_.sink,
                compressed,
                picks,
                positions,
                shared.swa_replay_start,
                /*static_verify=*/shared.decode_capacity > 0,
                prefill_query_offset,
                pick_padding);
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
    const int64_t channels = weights_.projection[3].size(0);
    torch::Tensor local;
    if (query_kv.defined()) {
      CHECK_EQ(query_kv.sizes(), torch::IntArrayRef({count, channels}));
      local = query_kv;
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
    return group.allgather_base_sync(local.contiguous())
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
    const int64_t channels = weights_.projection[3].size(0);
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
    return group.allgather_base_sync(local.contiguous())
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
                                 /*fused_pair_pool=*/true);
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
      ProcessGroup& group) {
    const DeepseekV41ProfileRange range(
        "V41/Attention/compressor_partitioned_publish");
    CHECK(indexer_ != nullptr);
    CHECK_EQ(shared.decode_capacity, 0);
    auto compressor = make_compressor(cache);
    const int64_t world = group.world_size();
    const int64_t count = local_hidden.size(0);
    const int64_t total = count * world;
    const int64_t channels = weights_.compressor_kv.size(0);
    const bool paired = config_.ratio == 2;
    const int64_t width = channels * (paired ? 2 : 1);
    torch::Tensor local;
    {
      const DeepseekV41ProfileRange projection_range(
          "V41/Attention/compressor_local_projection");
      if (!paired) {
        local = torch::linear(local_hidden, weights_.compressor_kv);
      } else if (compressor_kv_gate_weight_.defined()) {
        const torch::Tensor local_fp32 = local_hidden.to(torch::kFloat32);
        local = torch::linear(local_fp32, compressor_kv_gate_weight_);
      } else {
        auto [values, scores] = compressor.project_prefill(local_hidden);
        local = torch::cat({values, scores}, 1);
      }
    }
    CHECK_EQ(local.sizes(), torch::IntArrayRef({count, width}));
    torch::Tensor projected;
    {
      const DeepseekV41ProfileRange gather(
          "V41/Attention/compressor_projection_allgather");
      projected = group.allgather_base_sync(local.contiguous())
                      .reshape({total, width});
    }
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
                          DeepseekV41AttentionRuntime& shared) {
    const torch::Tensor index_values =
        indexer_->prepare_key(latent, starts, rope_table);
    // Round 25: the fused commit kernel divides starts by the ratio in
    // registers (torch floor semantics); the OFF fallback divides inside
    // DeepseekV41TokenCache::commit with the identical floor_divide launch.
    DeepseekV41TokenCache(cache.index)
        .commit(index_values, starts, index_table, config_.ratio);
    const torch::Tensor values =
        kernel::musa::deepseek_v41_rope_fp4_quant(latent.contiguous(),
                                                  starts,
                                                  rope_table,
                                                  /*group_size=*/16,
                                                  /*e4m3_scale=*/true);
    DeepseekV41TokenCache(cache.key).commit(
        values, starts, key_table, config_.ratio);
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
};

}  // namespace xllm::layer
