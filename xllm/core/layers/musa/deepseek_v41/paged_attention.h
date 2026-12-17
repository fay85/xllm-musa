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

#include "core/kernels/musa/deepseek_v41/deepseek_v41_swa_decode_read.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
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
      const std::optional<torch::Tensor>& compressed_picks,
      const torch::Tensor& query_positions,
      int64_t window_floor,
      bool static_verify = false,
      int64_t prefill_query_offset = -1,
      const torch::Tensor& compressed_padded_buf = torch::Tensor{},
      int64_t compressed_head_pad = 0,
      bool late_graph_128 = false,
      torch::Tensor* late128_kv_buf = nullptr,
      torch::Tensor* late128_picks_buf = nullptr,
      int64_t* late128_picks_layer = nullptr,
      int64_t cur_topk_layer = -1,
      const torch::Tensor* prepacked_swa_rows = nullptr) {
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
      CHECK_LE(prefill_query_offset, current_kv.size(0));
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
    const int64_t previous_chk = context_length - current_kv.size(0);
    if (!static_verify && !partitioned && window_ == 128 &&
        query.size(0) == 128 && current_kv.size(0) == 128 &&
        (late_graph_128 || previous_chk == window_floor)) {
      // Late 19L (L21..L39, M=128): window_floor == previous -> ZERO historical SWA rows needed!
      static std::mutex picks128_mu;
      static std::unordered_map<int32_t, torch::Tensor> picks128_cache;
      torch::Tensor static_picks_128;
      {
        const int32_t dev_i = cache_.device().index();
        std::lock_guard<std::mutex> lk(picks128_mu);
        auto it = picks128_cache.find(dev_i);
        if (it == picks128_cache.end()) {
          std::vector<int32_t> host_p(128 * 128, -1);
          for (int r = 0; r < 128; ++r) {
            for (int c = 0; c <= r; ++c) {
              host_p[r * 128 + c] = c;
            }
          }
          torch::Tensor t = torch::from_blob(
              host_p.data(), {128, 128}, torch::TensorOptions().dtype(torch::kInt32))
              .clone().to(cache_.device()).contiguous();
          it = picks128_cache.emplace(dev_i, std::move(t)).first;
        }
        static_picks_128 = it->second;
      }
      torch::Tensor result;
      if (!compressed_kv.has_value()) {
        result = attention_.forward_prepared(
            query, current_kv.contiguous(), static_picks_128, sink);
      } else {
        const torch::Tensor& compressed = compressed_kv.value();
        const torch::Tensor& extra = compressed_picks.value();
        torch::Tensor rows;
        if (late128_kv_buf != nullptr) {
          const int64_t want_rows = 128 + compressed.size(0);
          if (!late128_kv_buf->defined() || late128_kv_buf->size(0) != want_rows ||
              late128_kv_buf->size(1) != compressed.size(1)) {
            *late128_kv_buf = torch::empty(
                {want_rows, compressed.size(1)}, compressed.options());
            late128_kv_buf->narrow(0, 128, compressed.size(0)).copy_(compressed);
          }
          late128_kv_buf->narrow(0, 0, 128).copy_(current_kv.contiguous());
          rows = *late128_kv_buf;
        } else {
          rows = torch::cat({current_kv.contiguous(), compressed}, 0);
        }
        torch::Tensor picks;
        if (late128_picks_buf != nullptr && late128_picks_layer != nullptr &&
            cur_topk_layer >= 0 && *late128_picks_layer == cur_topk_layer &&
            late128_picks_buf->defined() &&
            late128_picks_buf->size(1) == 128 + extra.size(1)) {
          picks = *late128_picks_buf;
        } else {
          picks = kernel::musa::v13_mk_late128_concat_picks(
              extra, /*base_rows=*/128, compressed.size(0));
          if (late128_picks_buf != nullptr && late128_picks_layer != nullptr &&
              cur_topk_layer >= 0) {
            *late128_picks_buf = picks;
            *late128_picks_layer = cur_topk_layer;
          }
        }
        result = attention_.forward_prepared(query, rows, picks, sink);
      }
      if (late_graph_128) {
        kernel::musa::v13_mk_swa_commit_by_positions(
            cache_, block_table, query_positions, current_kv);
      } else if (wide_prefill_commit_) {
        kernel::musa::deepseek_v41_scatter_wide_prefill_cache_native(
            cache_, block_table.contiguous(), previous_chk, current_kv.contiguous());
      } else {
        commit(
            physical_slots(block_table, query_positions, /*padding_read=*/false),
            current_kv);
      }
      LOG_FIRST_N(INFO, 2) << "V41_MK_LATE128_NO_RING_ACTIVE graph="
                           << late_graph_128
                           << " has_comp=" << compressed_kv.has_value();
      return result;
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
      CHECK_LE(query.size(0), 16);  // W8X2_Q16_PA1
      CHECK_LE(query.size(0), cache_.size(1));
      CHECK(query_positions.defined() && query_positions.is_contiguous());
      CHECK_EQ(query_positions.device(), cache_.device());
      CHECK_EQ(query_positions.scalar_type(), torch::kInt64);
      CHECK_EQ(query_positions.numel(), query.size(0));
    }
    const torch::Tensor dynamic_previous =
        static_verify ? query_positions.narrow(0, 0, 1) : torch::Tensor{};
    // W4.6-SkipDummyRingCat: When previous==0 and window_floor==0, NO valid pick ever
    // indexes the dummy zero ring! Skip allocating ring AND skip copying 32MB*21=693MB current_kv!
    static const bool skip_dummy_ring_env =
        util::get_bool_env("XLLM_DSV41_SKIP_DUMMY_RING_CAT", true);
    const bool skip_dummy_ring =
        skip_dummy_ring_env && !static_verify && previous == 0 &&
        window_floor == 0 && current_kv.size(0) >= window_;
    const bool use_prepacked_swa =
        !skip_dummy_ring && !static_verify && !compressed_kv.has_value() &&
        prepacked_swa_rows != nullptr && prepacked_swa_rows->defined() &&
        prepacked_swa_rows->size(0) == window_ + current_kv.size(0) &&
        prepacked_swa_rows->size(1) == cache_.size(2);
    torch::Tensor ring;
    if (!skip_dummy_ring && !use_prepacked_swa) {
      if (!static_verify && previous == 0) {
        ring = torch::zeros({window_, cache_.size(2)}, current_kv.options());
      } else {
        static const bool fused_slots =
            util::get_bool_env("XLLM_DSV41_PREFILL_FUSED_SLOTS", true);
        if (!static_verify && fused_slots && cache_.scalar_type() == torch::kBFloat16) {
          ring = kernel::musa::v13_paged_ring_read(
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
          ring = torch::where(ring_positions.ge(0).unsqueeze(-1), gathered, 0);
        }
      }
    }
    const int64_t base_rows =
        skip_dummy_ring ? current_kv.size(0)
                        : (use_prepacked_swa ? prepacked_swa_rows->size(0)
                                             : (ring.size(0) + current_kv.size(0)));
    const torch::Tensor positions =
        (static_verify || partitioned)
            ? query_positions
            : torch::arange(query.size(0), indices_options) + previous;
    // Wave 5D-6 (Claude R28): allow fused picks on non-partitioned prefill tail (query > 48, e.g. q=128)!
    static const bool tail_fused =
        util::get_bool_env("XLLM_DSV41_PREFILL_TAIL_FUSED", true);
    static const bool decode_fused_slots =
        util::get_bool_env("XLLM_DSV41_DECODE_FUSED_SLOTS", true);
    const bool decode_slot_shape =
        decode_fused_slots && !static_verify && !partitioned &&
        query.size(0) >= 1 && query.size(0) <= 8 && positions.is_contiguous();
    const bool fused_prefill_picks =
        !static_verify && positions.is_contiguous() &&
        (((partitioned || tail_fused) && query.size(0) > 48) || decode_slot_shape) &&
        query.size(0) <= kDeepseekV41PrefillMaxRows &&
        (!compressed_picks.has_value() || compressed_picks->is_contiguous()) &&
        util::get_bool_env("XLLM_DSV41_PREFILL_MATE_FUSED_SPARSE_PICKS", true);
    torch::Tensor picks;
    if (fused_prefill_picks) {
      picks = kernel::musa::deepseek_v41_swa_prefill_sparse_picks(
          positions,
          compressed_picks,
          skip_dummy_ring ? window_ : previous,
          window_floor,
          window_,
          base_rows,
          compressed_kv.has_value() ? compressed_kv->size(0) : 0);
      LOG_FIRST_N(INFO, 3) << "V41_W46_SKIP_DUMMY_RING_CAT active=" << skip_dummy_ring
                           << " rows=" << query.size(0) << " columns=" << picks.size(1);
    } else {
      const torch::Tensor desired = positions.unsqueeze(-1) - window_ + 1 +
                                    torch::arange(window_, indices_options);
      const torch::Tensor relative =
          static_verify ? (desired - dynamic_previous + window_)
                        : (skip_dummy_ring ? desired : (desired - previous + window_));
      picks = torch::where(desired.ge(window_floor), relative, -1);
    }
    torch::Tensor rows;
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
      if (!fused_prefill_picks) {
        const torch::Tensor valid =
            extra.ge(0).logical_and(extra.lt(compressed.size(0)));
        const torch::Tensor mapped =
            torch::where(valid, extra.to(torch::kInt64) + base_rows, -1);
        picks = torch::cat({picks, mapped}, -1);
      }
      if (!static_verify && compressed_padded_buf.defined() &&
          compressed_head_pad >= base_rows &&
          compressed_padded_buf.dim() == 2 &&
          compressed_padded_buf.size(1) == cache_.size(2) &&
          compressed_padded_buf.size(0) ==
              compressed_head_pad + compressed.size(0)) {
        rows = compressed_padded_buf.narrow(
            0, compressed_head_pad - base_rows, base_rows + compressed.size(0));
        if (skip_dummy_ring) {
          rows.narrow(0, 0, current_kv.size(0)).copy_(current_kv);
        } else {
          rows.narrow(0, 0, ring.size(0)).copy_(ring);
          rows.narrow(0, ring.size(0), current_kv.size(0)).copy_(current_kv);
        }
        LOG_FIRST_N(INFO, 4)
            << "V41_W6P_ZERO_COPY_COMPRESSED_CAT_ACTIVE base_rows=" << base_rows
            << " compressed=" << compressed.size(0)
            << " head_pad=" << compressed_head_pad;
      } else {
        rows = skip_dummy_ring ? torch::cat({current_kv, compressed}, 0)
                               : torch::cat({ring, current_kv, compressed}, 0);
      }
    } else {
      rows = use_prepacked_swa
                 ? prepacked_swa_rows->contiguous()
                 : (skip_dummy_ring ? current_kv.contiguous()
                                    : torch::cat({ring, current_kv}, 0));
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
    static const bool wide_prefill_commit_env =
        util::get_bool_env("XLLM_DSV41_WIDE_PREFILL_COMMIT", true);
    if (partitioned && (wide_prefill_commit_ || wide_prefill_commit_env) &&
        current_kv.size(0) > kDeepseekV41PrefillTileRows) {
      const DeepseekV41ProfileRange commit_range("V41/Attention/SWA_commit");
      kernel::musa::deepseek_v41_scatter_wide_prefill_cache_native(
          cache_, block_table.contiguous(), previous, current_kv.contiguous());
      return result;
    }
    if (!partitioned && !static_verify && wide_prefill_commit_ &&
        ((tail_fused && current_kv.size(0) > 6) ||
         (decode_slot_shape && current_kv.size(0) >= 6)) &&
        current_kv.size(0) <= kDeepseekV41PrefillTileRows) {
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

  // W7B_P2_COMMIT_ONLY: Commit full SWA KV rows for a request on ranks that own 0 query rows for it.
  void commit_only(const torch::Tensor& current_kv,
                   const torch::Tensor& block_table,
                   int64_t previous) {
    CHECK(current_kv.defined() && block_table.defined());
    if (current_kv.size(0) == 0) {
      return;
    }
    torch::DeviceGuard guard(cache_.device());
    static const bool wide_prefill_commit_env =
        util::get_bool_env("XLLM_DSV41_WIDE_PREFILL_COMMIT", true);
    if ((wide_prefill_commit_ || wide_prefill_commit_env) &&
        current_kv.size(0) > 6) {
      const DeepseekV41ProfileRange commit_range("V41/Attention/SWA_commit");
      kernel::musa::deepseek_v41_scatter_wide_prefill_cache_native(
          cache_, block_table.contiguous(), previous, current_kv.contiguous());
      return;
    }
    const auto indices_options =
        torch::TensorOptions().device(cache_.device()).dtype(torch::kInt64);
    const torch::Tensor commit_positions =
        torch::arange(current_kv.size(0), indices_options) + previous;
    commit(
        physical_slots(block_table, commit_positions, /*padding_read=*/false),
        current_kv);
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
    CHECK_LE(query.size(0), 16);  // W8X2_Q16_PA2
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
    // W6H-3: allow slots.numel() >= 1 so single-row & bucket-padded wctx never hit argsort!
    if (fused_small_commit && slots.numel() >= 1 && slots.numel() <= 384) {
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
