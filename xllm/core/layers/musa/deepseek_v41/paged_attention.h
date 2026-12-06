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

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_paged_index.h"
#include "core/kernels/musa/deepseek_v41/deepseek_v41_swa_decode_read.h"
#include "core/kernels/musa/musa_dsv4_ops_api.h"
#include "core/layers/musa/deepseek_v41/csa2_attention.h"
#include "core/layers/musa/deepseek_v41/prefill_tail.h"
#include "core/layers/musa/deepseek_v41/profile_range.h"
#include "core/util/env_var.h"

namespace xllm::layer {

// Native chronological SWA gather, sparse sink attention, and deferred ring
// commit. Uses the actual scheduler's paged tensor views and preserves their
// physical layout for host swap/P-D transfer. C1/eager; no model Python call.
// The caller supplies committed compressed rows and source-layer top-k picks.
class DeepseekV41PagedAttention final {
 public:
  DeepseekV41PagedAttention(torch::Tensor cache,
                            int64_t window,
                            double scale,
                            std::string sparse_library_path = {},
                            bool single_token_scatter = true,
                            bool fused_decode_read = false,
                            bool fused_verify_read = false,
                            bool fused_prefill_commit = false,
                            bool wide_prefill_commit = false)
      : cache_(std::move(cache)),
        window_(window),
        single_token_scatter_(single_token_scatter),
        fused_decode_read_(fused_decode_read),
        fused_verify_read_(fused_verify_read),
        fused_prefill_commit_(fused_prefill_commit),
        wide_prefill_commit_(wide_prefill_commit),
        attention_(scale, 32 * 1024 * 1024, std::move(sparse_library_path)) {
    CHECK(cache_.defined());
    CHECK(cache_.device().type() == torch::kPrivateUse1);
    CHECK_EQ(cache_.scalar_type(), torch::kBFloat16);
    CHECK_EQ(cache_.dim(), 3);
    CHECK(cache_.is_contiguous());
    CHECK_GT(cache_.size(0), 0);
    CHECK_GT(cache_.size(1), 0);
    CHECK_GT(cache_.size(2), 0);
    CHECK_GT(window_, 0);
  }

  torch::Tensor forward(const torch::Tensor& query,
                        const torch::Tensor& current_kv,
                        const torch::Tensor& block_table,
                        int64_t context_length,
                        const torch::Tensor& sink,
                        const std::optional<torch::Tensor>& compressed_kv,
                        const std::optional<torch::Tensor>& compressed_picks) {
    CHECK(!fused_decode_read_)
        << "Fused read requires explicit query positions";
    return forward_with_positions(query,
                                  current_kv,
                                  block_table,
                                  context_length,
                                  sink,
                                  compressed_kv,
                                  compressed_picks,
                                  torch::Tensor{});
  }

  torch::Tensor forward_with_positions(
      const torch::Tensor& query,
      const torch::Tensor& current_kv,
      const torch::Tensor& block_table,
      int64_t context_length,
      const torch::Tensor& sink,
      const std::optional<torch::Tensor>& compressed_kv,
      const std::optional<torch::Tensor>& compressed_picks,
      const torch::Tensor& query_positions) {
    return forward_with_window_floor(query,
                                     current_kv,
                                     block_table,
                                     context_length,
                                     sink,
                                     compressed_kv,
                                     compressed_picks,
                                     query_positions,
                                     /*window_floor=*/0);
  }

  torch::Tensor forward_with_window_floor(
      const torch::Tensor& query,
      const torch::Tensor& current_kv,
      const torch::Tensor& block_table,
      int64_t context_length,
      const torch::Tensor& sink,
      const std::optional<torch::Tensor>& compressed_kv,
      std::optional<torch::Tensor> compressed_picks,
      const torch::Tensor& query_positions,
      int64_t window_floor,
      bool static_verify = false,
      int64_t prefill_query_offset = -1,
      int64_t compressed_pick_padding = 0) {
    const DeepseekV41ProfileRange range("V41/Attention/SWA_sparse_and_commit");
    CHECK(query.defined() && current_kv.defined() && block_table.defined());
    CHECK_EQ(query.device(), cache_.device());
    CHECK_EQ(current_kv.device(), cache_.device());
    CHECK_EQ(block_table.device(), cache_.device());
    CHECK_EQ(query.scalar_type(), torch::kBFloat16);
    CHECK_EQ(current_kv.scalar_type(), torch::kBFloat16);
    CHECK_EQ(query.dim(), 3);
    CHECK_EQ(query.size(2), cache_.size(2));
    const bool partitioned = prefill_query_offset >= 0;
    if (partitioned) {
      CHECK(!static_verify);
      CHECK_EQ(current_kv.dim(), 2);
      CHECK_EQ(current_kv.size(1), cache_.size(2));
      CHECK_LE(prefill_query_offset + query.size(0), current_kv.size(0));
      CHECK_LE(current_kv.size(0), kDeepseekV41PrefillMaxRows);
      CHECK_EQ(query_positions.numel(), query.size(0));
      CHECK_EQ(query_positions.device(), query.device());
      CHECK_EQ(query_positions.scalar_type(), torch::kInt64);
    } else {
      CHECK_EQ(current_kv.sizes(),
               torch::IntArrayRef({query.size(0), cache_.size(2)}));
    }
    CHECK_EQ(block_table.dim(), 2);
    CHECK_EQ(block_table.size(0), 1) << "Native paged attention currently C1";
    CHECK_GT(block_table.size(1), 0);
    CHECK(block_table.scalar_type() == torch::kInt32 ||
          block_table.scalar_type() == torch::kInt64);
    CHECK_GE(block_table.size(1) * cache_.size(1), window_);
    CHECK_GE(context_length, current_kv.size(0));
    CHECK_GE(window_floor, 0);
    CHECK_LE(window_floor, context_length - current_kv.size(0));
    CHECK_EQ(compressed_kv.has_value(), compressed_picks.has_value());
    torch::DeviceGuard guard(cache_.device());
    if (query.size(0) == 0) {
      return torch::empty_like(query);
    }
    if (fused_verify_read_ && static_verify) {
      CHECK_EQ(window_floor, 0);
      auto [rows, picks, slots] =
          kernel::musa::deepseek_v41_swa_verify_read(cache_,
                                                     current_kv,
                                                     block_table,
                                                     query_positions,
                                                     window_,
                                                     compressed_kv,
                                                     compressed_picks);
      const torch::Tensor result =
          picks.scalar_type() == torch::kInt32
              ? attention_.forward_prepared(query, rows, picks, sink)
              : attention_.forward(query, rows, picks, sink);
      kernel::musa::deepseek_v4_scatter_cache(cache_, slots, current_kv);
      return result;
    }
    if (fused_decode_read_ && query.size(0) == 1 && !partitioned) {
      CHECK_EQ(window_floor, 0) << "Bounded replay is a prefill-only path";
      auto [rows, picks, slot] = prepare_decode_read(current_kv,
                                                     block_table,
                                                     query_positions,
                                                     compressed_kv,
                                                     compressed_picks);
      const torch::Tensor result = attention_.forward(query, rows, picks, sink);
      commit(slot, current_kv);
      return result;
    }
    const int64_t previous = context_length - current_kv.size(0);
    const auto indices_options =
        torch::TensorOptions().device(cache_.device()).dtype(torch::kInt64);
    if (static_verify) {
      CHECK_EQ(window_floor, 0);
      CHECK_LE(query.size(0), 6);
      CHECK_LE(query.size(0), cache_.size(1));
      CHECK(query_positions.defined() && query_positions.is_contiguous());
      CHECK_EQ(query_positions.device(), cache_.device());
      CHECK_EQ(query_positions.scalar_type(), torch::kInt64);
      CHECK_EQ(query_positions.numel(), query.size(0));
    }
    const torch::Tensor dynamic_previous =
        static_verify ? query_positions.narrow(0, 0, 1) : torch::Tensor{};
    torch::Tensor ring;
    static const bool fused_slots = util::get_bool_env(
        "XLLM_DSV41_PREFILL_FUSED_SLOTS", true);
    // Round 71/72: the eager DSpark verify chain (once per request per
    // layer, 320 calls/step at C8) spent its host budget on two aten concats
    // building rows = cat({cat({ring, current_kv}), compressed}) plus the
    // positions arange/add pair feeding the picks kernel. The fused variant
    // fills the combined rows buffer inside one kernel launch (identical
    // page arithmetic; Round 72 vectorized 16-byte copies) and the picks
    // kernel derives the consecutive positions from `previous` in
    // registers. Bit-identical by construction; =0 restores both aten
    // chains exactly. The wide commit below still consumes this q == 6
    // shape unchanged.
    static const bool verify_chain_fused = util::get_bool_env(
        "XLLM_DSV41_VERIFY_CHAIN_FUSED", true);
    static const bool v2_decode_slots = util::get_bool_env(
        "XLLM_DSV41_DECODE_FUSED_SLOTS", true);
    const bool verify_chain_v2 =
        verify_chain_fused && fused_slots && v2_decode_slots &&
        wide_prefill_commit_ && !static_verify && !partitioned &&
        query.size(0) == 6;
    // Round 73 (XLLM_DSV41_PICKS_PADDING_FUSED): the caller may hand the
    // UNPADDED compressed picks plus a pad width (see attend_prepared;
    // only eager multi-request decode shapes do, and only under the gate).
    // Every consumer except the fused verify chain below re-materializes
    // the -1 pad with the exact OFF-arm expression — a byte-identical
    // tensor; with pad == 0 the unpadded topk already has the values and
    // shape the padded cat produced. The verify chain passes the pad width
    // to its picks kernel instead (the kernel's tail fill writes -1 into
    // [window + columns, output_width)). The two early-exit consumers
    // above (static verify, q == 1 bounded replay) never receive unpadded
    // picks: the caller gate excludes both shapes.
    if (compressed_pick_padding > 0 && !verify_chain_v2) {
      compressed_picks = torch::cat(
          {*compressed_picks,
           torch::full({compressed_picks->size(0), compressed_pick_padding},
                       -1, compressed_picks->options())},
          -1);
      compressed_pick_padding = 0;
    }
    torch::Tensor rows;
    if (verify_chain_v2) {
      rows = kernel::musa::deepseek_v41_paged_ring_read_full(
          cache_, block_table, previous, window_, current_kv, compressed_kv);
    } else {
    if (!static_verify && fused_slots) {
      // Round 25: one launch replaces the ring_positions arange/add chain,
      // the physical_slots floor_divide/remainder/index_select/mul/add
      // chain, the index_select and the negative-position where (bit-exact
      // int64 address arithmetic and bitwise row copies; positions before
      // the sequence start zero out exactly like the original).
      ring = kernel::musa::deepseek_v41_paged_ring_read(
          cache_, block_table, previous, window_);
    } else {
      const torch::Tensor ring_positions =
          static_verify
              ? torch::arange(window_, indices_options) + dynamic_previous -
                    window_
              : torch::arange(window_, indices_options) + previous - window_;
      const torch::Tensor flat_cache = cache_.view({-1, cache_.size(2)});
      const torch::Tensor gathered =
          flat_cache.index_select(0,
                                  physical_slots(block_table,
                                                 ring_positions.clamp_min(0),
                                                 /*padding_read=*/true));
      ring =
          torch::where(ring_positions.ge(0).unsqueeze(-1), gathered, 0);
    }
    rows = torch::cat({ring, current_kv}, 0);
    }
    torch::Tensor positions;
    if (!verify_chain_v2) {
      positions = (static_verify || partitioned)
                      ? query_positions
                      : torch::arange(query.size(0), indices_options) +
                            previous;
    }
    // Round 28: extend the fused picks to the non-partitioned prefill tail.
    // positions there is arange(rows) + previous, the same per-row positions
    // the kernel reads; the desired/relative/where chain and the compressed
    // mapping/cat collapse into the same one launch. OFF restores the aten
    // chain exactly; the partitioned fused path above is unaffected.
    static const bool tail_fused =
        util::get_bool_env("XLLM_DSV41_PREFILL_TAIL_FUSED", true);
    // Round 38: the final chunk's CED tail windows reach this path as
    // partitioned calls with 16 query rows per rank (128-row tail / world).
    // They clear every fused gate except the >48-row picks floor and the
    // non-partitioned wide-commit guard; both are artifacts, not contracts
    // (the picks kernel is row-generic >=1; the wide commit kernel covers
    // 6<rows<=16384). OFF restores the two guards bit-for-bit.
    static const bool ced_tail_fused =
        util::get_bool_env("XLLM_DSV41_CED_TAIL_FUSED", true);
    // Round 49: batched eager decode reaches this path once per (seq, layer)
    // with per-request q<=6 rows (DSpark verify). Both legacy gates below
    // require strictly more than 6 rows, so decode kept the aten picks chain
    // and the argsort latest-wins commit (an int64 argsort on MUSA costs
    // eight radix passes x three kernels for six duplicate-free slots). The
    // picks kernel is row-generic (>=1) and consecutive decode rows never
    // wrap a physical block twice (the static_verify branch argues the
    // same), so the decode shape takes the same fused kernels. OFF (=0)
    // restores both aten chains bit-for-bit.
    static const bool decode_fused =
        util::get_bool_env("XLLM_DSV41_DECODE_FUSED_SLOTS", true);
    const bool decode_slot_shape =
        decode_fused && !static_verify && !partitioned &&
        query.size(0) >= 1 && query.size(0) <= 6 &&
        (verify_chain_v2 || positions.is_contiguous());
    const bool fused_prefill_picks =
        !static_verify &&
        (verify_chain_v2 || positions.is_contiguous()) &&
        ((partitioned || tail_fused) &&
             (query.size(0) > 48 ||
              (ced_tail_fused && query.size(0) > 6)) ||
         decode_slot_shape) &&
        query.size(0) <= kDeepseekV41PrefillMaxRows &&
        (!compressed_picks.has_value() || compressed_picks->is_contiguous()) &&
        util::get_bool_env("XLLM_DSV41_PREFILL_MATE_FUSED_SPARSE_PICKS", true);
    torch::Tensor picks;
    if (verify_chain_v2) {
      // Round 71: positions are exactly arange(q) + previous; the base
      // kernel reproduces them in registers without the tensor build.
      // Round 72: compressed_start is the pre-cat boundary (window +
      // queries) — exactly what the aten path passed before its second
      // concat — NOT rows.size(0), which after ring_read_full already
      // includes the compressed tail (R71 M0-caught bug, r71_fix1).
      picks = kernel::musa::deepseek_v41_swa_prefill_sparse_picks_from_base(
          previous,
          query.size(0),
          current_kv,
          compressed_picks,
          window_floor,
          window_,
          window_ + query.size(0),
          compressed_kv.has_value() ? compressed_kv->size(0) : 0,
          compressed_pick_padding);
    } else if (fused_prefill_picks) {
      picks = kernel::musa::deepseek_v41_swa_prefill_sparse_picks(
          positions,
          compressed_picks,
          previous,
          window_floor,
          window_,
          rows.size(0),
          compressed_kv.has_value() ? compressed_kv->size(0) : 0);
      LOG_FIRST_N(INFO, 3) << "V41_PREFILL_MATE_FUSED_SPARSE_PICKS rows="
                           << query.size(0) << " columns=" << picks.size(1);
    } else {
      const torch::Tensor desired = positions.unsqueeze(-1) - window_ + 1 +
                                    torch::arange(window_, indices_options);
      const torch::Tensor relative = static_verify
                                         ? desired - dynamic_previous + window_
                                         : desired - previous + window_;
      picks = torch::where(desired.ge(window_floor), relative, -1);
    }
    if (compressed_kv.has_value()) {
      const torch::Tensor& compressed = compressed_kv.value();
      const torch::Tensor& extra = compressed_picks.value();
      CHECK(compressed.defined() && extra.defined());
      CHECK_EQ(compressed.device(), cache_.device());
      CHECK_EQ(extra.device(), cache_.device());
      CHECK_EQ(compressed.scalar_type(), torch::kBFloat16);
      CHECK(extra.scalar_type() == torch::kInt32 ||
            extra.scalar_type() == torch::kInt64);
      CHECK_EQ(compressed.dim(), 2);
      CHECK_EQ(compressed.size(1), cache_.size(2));
      CHECK_EQ(extra.dim(), 2);
      CHECK_EQ(extra.size(0), query.size(0));
      if (!fused_prefill_picks && !verify_chain_v2) {
        const torch::Tensor valid =
            extra.ge(0).logical_and(extra.lt(compressed.size(0)));
        const torch::Tensor mapped =
            torch::where(valid, extra.to(torch::kInt64) + rows.size(0), -1);
        picks = torch::cat({picks, mapped}, -1);
      }
      if (!verify_chain_v2) {
        rows = torch::cat({rows, compressed}, 0);
      }
    }
    // Always read before committing this chunk, including M=1. The oldest
    // ring candidate overwritten by a decode token is outside its window.
    const auto run_sparse = [&](const torch::Tensor& q,
                                const torch::Tensor& indices) {
      return fused_prefill_picks
                 ? attention_.forward_prepared(q, rows, indices, sink)
                 : attention_.forward(q, rows, indices, sink);
    };
    torch::Tensor result;
    if (query.size(0) <= kDeepseekV41PrefillTileRows) {
      result = run_sparse(query, picks);
    } else {
      CHECK(!static_verify);
      // All slices read the same pre-commit SWA and compressed rows. The
      // original single cache commit remains below every attention launch.
      result = torch::empty_like(query);
      deepseek_v41_for_each_prefill_tile(
          query.size(0), [&](int64_t start, int64_t count) {
            result.narrow(0, start, count)
                .copy_(run_sparse(query.narrow(0, start, count),
                                  picks.narrow(0, start, count)));
          });
    }
    if (static_verify) {
      // Consecutive <=6 rows cannot wrap a physical block twice. Reuse V4's
      // production scatter, which masks invalid slots, without dynamic
      // boolean indexing or the prefill duplicate/latest-wins sort.
      kernel::musa::deepseek_v4_scatter_cache(
          cache_,
          physical_slots(block_table, positions, /*padding_read=*/false),
          current_kv);
      return result;
    }
    if (partitioned && wide_prefill_commit_ &&
        current_kv.size(0) > kDeepseekV41PrefillTileRows) {
      const DeepseekV41ProfileRange commit_range("V41/Attention/SWA_commit");
      kernel::musa::deepseek_v41_scatter_wide_prefill_cache_native(
          cache_, block_table.contiguous(), previous, current_kv.contiguous());
      return result;
    }
    // Round 28: the non-partitioned prefill commit covers the same
    // sequential positions (arange + previous) the wide kernel derives in
    // registers; physical_slots plus the latest-wins commit collapse into
    // its two-pass ownership kernel. Tail rows stay under the tile bound so
    // the wide partitioned path above is untouched.
    if (((!partitioned || ced_tail_fused) && !static_verify &&
         wide_prefill_commit_ && tail_fused &&
         current_kv.size(0) > 6 &&
         current_kv.size(0) <= kDeepseekV41PrefillTileRows) ||
        (decode_slot_shape && wide_prefill_commit_ &&
         current_kv.size(0) >= 6 &&
         current_kv.size(0) <= kDeepseekV41PrefillTileRows)) {
      const DeepseekV41ProfileRange commit_range("V41/Attention/SWA_commit");
      kernel::musa::deepseek_v41_scatter_wide_prefill_cache_native(
          cache_, block_table.contiguous(), previous, current_kv.contiguous());
      return result;
    }
    const torch::Tensor commit_positions =
        partitioned
            ? torch::arange(current_kv.size(0), indices_options) + previous
            : positions;
    commit(
        physical_slots(block_table, commit_positions, /*padding_read=*/false),
        current_kv);
    return result;
  }

  // DSpark queries share one left-context window and see the entire anchor /
  // noise block non-causally. Proposals must never write into accepted history.
  torch::Tensor forward_draft_block(const torch::Tensor& query,
                                    const torch::Tensor& current_kv,
                                    const torch::Tensor& block_table,
                                    int64_t previous_context,
                                    const torch::Tensor& sink) {
    const DeepseekV41ProfileRange range("V41/DSpark/noncausal_SWA");
    CHECK(query.defined() && current_kv.defined() && block_table.defined());
    CHECK_EQ(query.device(), cache_.device());
    CHECK_EQ(current_kv.device(), cache_.device());
    CHECK_EQ(block_table.device(), cache_.device());
    CHECK_EQ(query.scalar_type(), torch::kBFloat16);
    CHECK_EQ(current_kv.scalar_type(), torch::kBFloat16);
    CHECK_EQ(query.dim(), 3);
    CHECK_EQ(query.size(2), cache_.size(2));
    CHECK_EQ(current_kv.sizes(),
             torch::IntArrayRef({query.size(0), cache_.size(2)}));
    CHECK_GT(query.size(0), 0);
    CHECK_LE(query.size(0), 8);
    CHECK_EQ(block_table.dim(), 2);
    CHECK_EQ(block_table.size(0), 1);
    CHECK_GT(block_table.size(1), 0);
    CHECK(block_table.scalar_type() == torch::kInt32 ||
          block_table.scalar_type() == torch::kInt64);
    CHECK_GE(block_table.size(1) * cache_.size(1), window_);
    CHECK_GE(previous_context, 0);
    torch::DeviceGuard guard(cache_.device());
    const torch::Tensor ring_positions =
        torch::arange(window_, cache_.options().dtype(torch::kInt64)) +
        previous_context - window_;
    const torch::Tensor gathered =
        cache_.view({-1, cache_.size(2)})
            .index_select(0,
                          physical_slots(block_table,
                                         ring_positions.clamp_min(0),
                                         /*padding_read=*/true));
    const torch::Tensor ring =
        torch::where(ring_positions.ge(0).unsqueeze(-1), gathered, 0);
    const torch::Tensor rows = torch::cat({ring, current_kv}, 0);
    const torch::Tensor positions =
        torch::cat({ring_positions,
                    torch::arange(query.size(0), ring_positions.options()) +
                        previous_context},
                   0);
    const torch::Tensor columns =
        torch::arange(rows.size(0), ring_positions.options());
    const torch::Tensor picks = torch::where(positions.ge(0), columns, -1)
                                    .unsqueeze(0)
                                    .expand({query.size(0), rows.size(0)})
                                    .contiguous();
    return attention_.forward(query, rows, picks, sink);
  }

  torch::Tensor forward_draft_block_static(
      const torch::Tensor& query,
      const torch::Tensor& current_kv,
      const torch::Tensor& block_table,
      const torch::Tensor& previous_context,
      const torch::Tensor& sink) {
    const DeepseekV41ProfileRange range("V41/DSpark/noncausal_SWA_fused_read");
    auto [rows, picks] = kernel::musa::deepseek_v41_swa_draft_read(
        cache_, current_kv, block_table, previous_context, window_);
    return attention_.forward(query, rows, picks, sink);
  }

  void commit_draft_context(const torch::Tensor& slots,
                            const torch::Tensor& values,
                            bool fused_small_commit = false) {
    CHECK(slots.defined() && values.defined());
    CHECK_EQ(slots.device(), cache_.device());
    CHECK_EQ(values.device(), cache_.device());
    CHECK_EQ(slots.dim(), 1);
    CHECK(slots.scalar_type() == torch::kInt32 ||
          slots.scalar_type() == torch::kInt64);
    CHECK_EQ(values.scalar_type(), cache_.scalar_type());
    CHECK_EQ(values.sizes(),
             torch::IntArrayRef({slots.size(0), cache_.size(2)}));
    torch::DeviceGuard guard(cache_.device());
    if (fused_small_commit && slots.numel() > 1 && slots.numel() <= 48) {
      const DeepseekV41ProfileRange range("V41/DSpark/small_context_commit");
      kernel::musa::deepseek_v41_scatter_small_cache_native(
          cache_, slots, values);
      return;
    }
    commit(slots.to(torch::kInt64), values);
  }

 private:
  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> prepare_decode_read(
      const torch::Tensor& current_kv,
      const torch::Tensor& block_table,
      const torch::Tensor& positions,
      const std::optional<torch::Tensor>& compressed,
      const std::optional<torch::Tensor>& picks) const {
    const DeepseekV41ProfileRange range(
        "V41/Attention/SWA_decode_read_metadata");
    return kernel::musa::deepseek_v41_swa_decode_read(
        cache_, current_kv, block_table, positions, window_, compressed, picks);
  }

  torch::Tensor physical_slots(const torch::Tensor& table,
                               const torch::Tensor& positions,
                               bool padding_read) const {
    const int64_t block_size = cache_.size(1);
    const torch::Tensor columns =
        torch::floor_divide(positions, block_size).remainder(table.size(1));
    const torch::Tensor blocks =
        table.select(0, 0).index_select(0, columns).to(torch::kInt64);
    // Read-side ring candidates may refer to unused scheduler padding. Write
    // slots retain the sign and are filtered rather than corrupting block 0.
    return (padding_read ? blocks.clamp_min(0) : blocks) * block_size +
           positions.remainder(block_size);
  }

  void commit(const torch::Tensor& slots, const torch::Tensor& values) {
    const DeepseekV41ProfileRange range("V41/Attention/SWA_commit");
    // A single update has no duplicate slots to order. Keep the original
    // stable latest-wins path for prefill chunks, which may wrap the ring.
    if (single_token_scatter_ && slots.numel() == 1) {
      kernel::musa::deepseek_v4_scatter_single_cache_native(
          cache_, slots, values);
      return;
    }
    if (fused_prefill_commit_ && slots.numel() > 6 && slots.numel() <= 512) {
      kernel::musa::deepseek_v41_scatter_prefill_cache_native(
          cache_, slots, values);
      return;
    }
    const torch::Tensor order =
        torch::argsort(slots, /*stable=*/true, /*dim=*/0, /*descending=*/false);
    const torch::Tensor sorted = slots.index_select(0, order);
    torch::Tensor keep =
        sorted.ge(0).logical_and(sorted.lt(cache_.size(0) * cache_.size(1)));
    if (sorted.numel() > 1) {
      keep.narrow(0, 0, sorted.numel() - 1)
          .logical_and_(sorted.narrow(0, 0, sorted.numel() - 1)
                            .ne(sorted.narrow(0, 1, sorted.numel() - 1)));
    }
    const torch::Tensor latest = order.index({keep});
    cache_.view({-1, cache_.size(2)})
        .index_copy_(
            0, slots.index_select(0, latest), values.index_select(0, latest));
  }

  torch::Tensor cache_;
  int64_t window_;
  bool single_token_scatter_;
  bool fused_decode_read_ = false;
  bool fused_verify_read_ = false;
  bool fused_prefill_commit_ = false;
  bool wide_prefill_commit_ = false;
  DeepseekV41SparseAttention attention_;
};

}  // namespace xllm::layer
