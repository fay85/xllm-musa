/* Copyright 2026 The xLLM Authors.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
==============================================================================*/
#pragma once

#include <chrono>
#include <c10/core/StreamGuard.h>
#include <glog/logging.h>
#include <torch/torch.h>
#include <torch/utils.h>
#include <torch_musa/csrc/core/MUSACachingAllocator.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <tuple>
#include <utility>
#include <vector>

#include "core/framework/model/aux_hidden_capture.h"
#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/framework/parallel_state/parallel_state.h"
#include "core/layers/musa/deepseek_v41/decode_capacity.h"
#include "core/layers/musa/deepseek_v41/decoder.h"
#include "core/layers/musa/deepseek_v41/gather_bits.h"
#include "core/layers/musa/deepseek_v41/graph_pool_shared.h"
#include "core/layers/musa/deepseek_v41/graph_ring_table.h"
#include "core/layers/musa/deepseek_v41/prefill_tail.h"
#include "core/layers/musa/deepseek_v41/profile_range.h"
#include "core/layers/musa/deepseek_v41/state_checkpoint.h"
#include "core/platform/cuda/device_capture_lock.h"
#include "core/platform/musa/musa_graph_handle.h"

namespace xllm::layer {

// Native text backbone and vocabulary head. All decoder iteration and model
// math execute here; no Python forward callback. The framework adapter must
// own checkpoint loading, Engram hash/row preparation, scheduling and the
// process-group lifetime. This domain object alone is not a CausalLM factory.
class DeepseekV41TextModel final {
 public:
  DeepseekV41TextModel(std::vector<DeepseekV41DecoderConfig> configs,
                       std::vector<DeepseekV41DecoderWeights> weights,
                       torch::Tensor embedding,
                       torch::Tensor norm,
                       torch::Tensor head,
                       torch::Tensor plain_rope,
                       torch::Tensor compressed_rope,
                       ProcessGroup* attention_group = nullptr,
                       ProcessGroup* expert_group = nullptr,
                       bool bounded_replay = false,
                       bool replicated_attention = false,
                       bool owner_attention = false,
                       bool gather_bf16_bits = false,
                       bool prefill_residual_partition = false)
      : embedding_(std::move(embedding)),
        norm_(std::move(norm)),
        head_(std::move(head)),
        plain_rope_(std::move(plain_rope)),
        compressed_rope_(std::move(compressed_rope)),
        attention_group_(attention_group) {
    owner_attention_ = owner_attention;
    gather_bf16_bits_ = gather_bf16_bits;
    CHECK(!owner_attention_ || (replicated_attention && attention_group_));
    CHECK(!configs.empty());
    CHECK_EQ(configs.size(), weights.size());
    CHECK(embedding_.defined() && norm_.defined() && head_.defined());
    CHECK(embedding_.device().type() == torch::kPrivateUse1);
    CHECK_EQ(embedding_.scalar_type(), torch::kBFloat16);
    CHECK_EQ(norm_.device(), embedding_.device());
    CHECK_EQ(head_.device(), embedding_.device());
    CHECK_EQ(norm_.scalar_type(), torch::kBFloat16);
    CHECK_EQ(head_.scalar_type(), torch::kBFloat16);
    CHECK_EQ(embedding_.dim(), 2);
    CHECK_EQ(head_.dim(), 2);
    CHECK_EQ(norm_.dim(), 1);
    const int64_t tp =
        attention_group_ == nullptr ? 1 : attention_group_->world_size();
    CHECK_EQ(embedding_.size(1) * tp, norm_.numel());
    CHECK_EQ(head_.size(1), norm_.numel());
    CHECK_EQ(head_.size(0) * tp, embedding_.size(0));
    norm_epsilon_ = configs[0].attention.epsilon;
    prefill_query_partition_ = configs[0].prefill_query_partition;
    bounded_replay_ = bounded_replay;
    replicated_attention_ = replicated_attention;
    prefill_residual_partition_ = prefill_residual_partition;
    CHECK(!prefill_residual_partition_ ||
          (bounded_replay_ && prefill_query_partition_ &&
           !owner_attention_ && attention_group_ &&
           attention_group_ == expert_group &&
           attention_group_->world_size() == 8));
    replay_window_ = configs[0].attention.window;
    int64_t last_source_layer = -1;
    for (const auto& config : configs) {
      last_source_layer =
          std::max(last_source_layer, config.attention.source_layer);
    }
    // Wave 5B-0: default false (bit-exact with universal partition_early).
    ced_tail_source_kv_ =
        util::get_bool_env("XLLM_DSV41_CED_TAIL_SOURCE_KV", false);
    late_layer_start_ =
        ced_tail_source_kv_ ? last_source_layer : last_source_layer + 1;
    if (bounded_replay_) {
      CHECK_GT(replay_window_, 1);
      CHECK_GT(late_layer_start_, 0);
      CHECK_LT(late_layer_start_, configs.size());
      if (ced_tail_source_kv_) {
        CHECK_GE(last_source_layer, 0);
        CHECK(configs[static_cast<size_t>(last_source_layer)].attention.mode ==
              DeepseekV41AttentionMode::FULL);
      }
      for (size_t index = static_cast<size_t>(last_source_layer) + 1;
           index < configs.size();
           ++index) {
        CHECK(configs[index].attention.mode != DeepseekV41AttentionMode::FULL);
        CHECK_LE(configs[index].attention.ratio, 1);
      }
    }
    layers_.reserve(configs.size());
    compressed_layers_.reserve(configs.size());
    source_ratios_.reserve(configs.size());
    for (size_t index = 0; index < configs.size(); ++index) {
      CHECK_EQ(configs[index].attention.layer, index);
      CHECK_EQ(configs[index].attention.epsilon, norm_epsilon_);
      compressed_layers_.emplace_back(configs[index].attention.ratio > 0);
      source_ratios_.emplace_back(configs[index].attention.ratio);
      layers_.emplace_back(std::make_unique<DeepseekV41Decoder>(
          std::move(configs[index]),
          std::move(weights[index]),
          replicated_attention ? nullptr : attention_group_,
          expert_group,
          attention_group_));
    }
  }

  torch::Tensor forward(
      const torch::Tensor& input_ids,
      const torch::Tensor& positions,
      const std::vector<DeepseekV41AttentionCache>& caches,
      const torch::Tensor& swa_table,
      const torch::Tensor& ratio1_table,
      const torch::Tensor& ratio2_table,
      int64_t context_length,
      const std::vector<std::optional<torch::Tensor>>& engram_rows,
      const std::optional<torch::Tensor>& engram_mask,
      const std::function<bool(int64_t)>& on_layer_done = {}) {
    return forward_with_capture(input_ids,
                                positions,
                                caches,
                                swa_table,
                                ratio1_table,
                                ratio2_table,
                                context_length,
                                engram_rows,
                                engram_mask,
                                nullptr,
                                /*decode_capacity=*/0,
                                /*prepared_embedding=*/std::nullopt,
                                /*cache_only=*/false,
                                /*resolve_engram=*/{},
                                on_layer_done);
  }

  // Keep TP embedding communication outside an owner/DeepEP decoder graph.
  // The caller supplies the gathered tensor as a stable graph input; no
  // embedding weights are replicated and every TP rank still participates.
  torch::Tensor prepare_embeddings(const torch::Tensor& input_ids) const {
    torch::DeviceGuard guard(embedding_.device());
    CHECK_EQ(input_ids.device(), embedding_.device());
    torch::Tensor hidden =
        torch::embedding(embedding_, input_ids.to(torch::kInt64));
    return deepseek_v41_gather_bf16_bits(
        hidden, attention_group_, gather_bf16_bits_);
  }

  torch::Tensor forward_with_capture(
      const torch::Tensor& input_ids,
      const torch::Tensor& positions,
      const std::vector<DeepseekV41AttentionCache>& caches,
      const torch::Tensor& swa_table,
      const torch::Tensor& ratio1_table,
      const torch::Tensor& ratio2_table,
      int64_t context_length,
      const std::vector<std::optional<torch::Tensor>>& engram_rows,
      const std::optional<torch::Tensor>& engram_mask,
      AuxHiddenCapture* auxiliary,
      int64_t decode_capacity = 0,
      const std::optional<torch::Tensor>& prepared_embedding = std::nullopt,
      bool cache_only = false,
      const std::function<std::optional<torch::Tensor>(size_t, int64_t, bool)>&
          resolve_engram = {},
      const std::function<bool(int64_t)>& on_layer_done = {}) {
    CHECK(input_ids.defined() && positions.defined());
    CHECK_EQ(input_ids.device(), embedding_.device());
    CHECK_EQ(positions.device(), embedding_.device());
    CHECK(input_ids.scalar_type() == torch::kInt32 ||
          input_ids.scalar_type() == torch::kInt64);
    CHECK_EQ(input_ids.dim(), 1);
    CHECK_GT(input_ids.numel(), 0)
        << "Native text model currently C1/eager nonempty requests";
    CHECK_EQ(positions.dim(), 1);
    CHECK_EQ(input_ids.size(0), positions.size(0));
    CHECK_EQ(caches.size(), layers_.size());
    CHECK_EQ(engram_rows.size(), layers_.size());
    CHECK_GE(context_length, input_ids.size(0));
    CHECK(!cache_only ||
          (bounded_replay_ && decode_capacity == 0 && !owner_attention_ &&
           input_ids.size(0) > replay_window_));
    const int64_t world =
        attention_group_ == nullptr ? 1 : attention_group_->world_size();
    auto materialize_engram = [&]() {
      std::vector<std::optional<torch::Tensor>> full = engram_rows;
      if (resolve_engram) {
        for (size_t i = 0; i < full.size(); ++i) {
          if (!full[i].has_value()) {
            full[i] =
                resolve_engram(i, /*pad_tail=*/0, /*is_early_part=*/false);
          }
        }
      }
      return full;
    };
    if (decode_capacity == 0 && !owner_attention_ && !cache_only &&
        auxiliary != nullptr && bounded_replay_ && world > 1 &&
        replay_window_ > 0 && replay_window_ % world == 0 &&
        input_ids.numel() % world != 0) {
      const int64_t total_n = input_ids.numel();
      const int64_t rem = total_n % world;
      static const bool pad_non_mult8 =
          util::get_bool_env("XLLM_DSV41_PAD_NON_MULT8_PREFILL", true);
      static const bool fast_non_mult8 =
          util::get_bool_env("XLLM_DSV41_FAST_NON_MULT8_SPLIT", false);
      // P2-pad: bypass 2-pass split completely when pad_non_mult8 is active and
      // total_n fits inside kDeepseekV41PrefillMaxRows with mult-8 padding.
      static const bool mk_pad_mult16_chk =
          util::get_bool_env("XLLM_DSV41_MK_PAD_MULT16_PREFILL", true);
      const int64_t pad_align_chk = mk_pad_mult16_chk ? (2 * world) : world;
      const bool use_p2_pad =
          pad_non_mult8 && prefill_residual_partition_ &&
          replicated_attention_ && total_n > replay_window_ &&
          ((total_n + pad_align_chk - 1) / pad_align_chk) * pad_align_chk <= kDeepseekV41PrefillMaxRows;
      if (use_p2_pad) {
        // Fall through to single-pass partitioned prefill with tail padding below!
      } else if (fast_non_mult8 && total_n - rem >= kDeepseekV41PrefillTileRows &&
          total_n - rem > replay_window_) {
        const int64_t aligned = total_n - rem;
        const int64_t prior = context_length - total_n;
        const auto full_engram = materialize_engram();
        auto slice_engram = [&](int64_t start, int64_t count) {
          std::vector<std::optional<torch::Tensor>> sliced(full_engram.size());
          for (size_t i = 0; i < full_engram.size(); ++i) {
            if (full_engram[i].has_value()) {
              sliced[i] = full_engram[i]->narrow(0, start, count);
            }
          }
          return sliced;
        };
        const auto head_mask =
            engram_mask.has_value()
                ? std::make_optional(engram_mask->narrow(0, 0, aligned))
                : std::nullopt;
        const auto tail_mask =
            engram_mask.has_value()
                ? std::make_optional(engram_mask->narrow(0, aligned, rem))
                : std::nullopt;
        const auto head_emb =
            prepared_embedding.has_value()
                ? std::make_optional(prepared_embedding->narrow(0, 0, aligned))
                : std::nullopt;
        const auto tail_emb =
            prepared_embedding.has_value()
                ? std::make_optional(prepared_embedding->narrow(0, aligned, rem))
                : std::nullopt;
        LOG_FIRST_N(INFO, 4)
            << "V41_FAST_NON_MULT8_SPLIT total=" << total_n
            << " aligned=" << aligned << " (full partitioned) + rem=" << rem;
        AuxHiddenCapture aux_head = auxiliary->make_scratch(replay_window_);
        AuxHiddenCapture aux_tail = auxiliary->make_scratch(rem);
        torch::Tensor head_out =
            forward_with_capture(input_ids.narrow(0, 0, aligned),
                                 positions.narrow(0, 0, aligned),
                                 caches,
                                 swa_table,
                                 ratio1_table,
                                 ratio2_table,
                                 prior + aligned,
                                 slice_engram(0, aligned),
                                 head_mask,
                                 &aux_head,
                                 /*decode_capacity=*/0,
                                 head_emb,
                                 /*cache_only=*/false);
        CHECK_EQ(head_out.size(0), replay_window_);
        torch::Tensor tail_out =
            forward_with_capture(input_ids.narrow(0, aligned, rem),
                                 positions.narrow(0, aligned, rem),
                                 caches,
                                 swa_table,
                                 ratio1_table,
                                 ratio2_table,
                                 context_length,
                                 slice_engram(aligned, rem),
                                 tail_mask,
                                 &aux_tail,
                                 /*decode_capacity=*/0,
                                 tail_emb,
                                 /*cache_only=*/false,
                                 /*resolve_engram=*/{},
                                 on_layer_done);
        if (!tail_out.defined()) {
          return torch::Tensor();
        }
        CHECK_EQ(tail_out.size(0), rem);
        const int64_t keep_head = replay_window_ - rem;
        auxiliary->merge_tail_window(aux_head, rem, keep_head, aux_tail, rem);
        last_output_row_offset_ = total_n - replay_window_;
        return torch::cat({head_out.narrow(0, rem, keep_head), tail_out}, 0);
      }
      const int64_t tail_n = replay_window_ + rem;
      const int64_t head_n = total_n - tail_n;
      if (!use_p2_pad && head_n >= kDeepseekV41PrefillTileRows &&
          head_n > replay_window_ && head_n % world == 0) {
        const int64_t prior = context_length - total_n;
        const auto full_engram = materialize_engram();
        auto slice_engram = [&](int64_t start, int64_t count) {
          std::vector<std::optional<torch::Tensor>> sliced(full_engram.size());
          for (size_t i = 0; i < full_engram.size(); ++i) {
            if (full_engram[i].has_value()) {
              sliced[i] = full_engram[i]->narrow(0, start, count);
            }
          }
          return sliced;
        };
        const auto head_mask =
            engram_mask.has_value()
                ? std::make_optional(engram_mask->narrow(0, 0, head_n))
                : std::nullopt;
        const auto tail_mask =
            engram_mask.has_value()
                ? std::make_optional(engram_mask->narrow(0, head_n, tail_n))
                : std::nullopt;
        const auto head_emb =
            prepared_embedding.has_value()
                ? std::make_optional(prepared_embedding->narrow(0, 0, head_n))
                : std::nullopt;
        const auto tail_emb =
            prepared_embedding.has_value()
                ? std::make_optional(
                      prepared_embedding->narrow(0, head_n, tail_n))
                : std::nullopt;
        LOG_FIRST_N(INFO, 4)
            << "V41_NON_MULT8_SPLIT total=" << total_n << " head=" << head_n
            << " (cache_only, partitioned) + tail=" << tail_n;
        (void)forward_with_capture(input_ids.narrow(0, 0, head_n),
                                   positions.narrow(0, 0, head_n),
                                   caches,
                                   swa_table,
                                   ratio1_table,
                                   ratio2_table,
                                   prior + head_n,
                                   slice_engram(0, head_n),
                                   head_mask,
                                   nullptr,
                                   /*decode_capacity=*/0,
                                   head_emb,
                                   /*cache_only=*/true);
        torch::Tensor tail_out =
            forward_with_capture(input_ids.narrow(0, head_n, tail_n),
                                 positions.narrow(0, head_n, tail_n),
                                 caches,
                                 swa_table,
                                 ratio1_table,
                                 ratio2_table,
                                 context_length,
                                 slice_engram(head_n, tail_n),
                                 tail_mask,
                                 auxiliary,
                                 /*decode_capacity=*/0,
                                 tail_emb,
                                 /*cache_only=*/false,
                                 /*resolve_engram=*/{},
                                 on_layer_done);
        if (!tail_out.defined()) {
          return torch::Tensor();
        }
        CHECK_EQ(tail_out.size(0), replay_window_);
        last_output_row_offset_ = total_n - replay_window_;
        return tail_out;
      }
    }
    if (decode_capacity == 0 && !owner_attention_ && !cache_only &&
        auxiliary == nullptr && world > 1 &&
        input_ids.numel() > kDeepseekV41PrefillTileRows &&
        input_ids.numel() % world != 0) {
      const int64_t aligned = (input_ids.numel() / world) * world;
      const int64_t rem = input_ids.numel() - aligned;
      const int64_t prior = context_length - input_ids.numel();
      const auto full_engram = materialize_engram();
      auto slice_engram = [&](int64_t start, int64_t count) {
        std::vector<std::optional<torch::Tensor>> sliced(full_engram.size());
        for (size_t i = 0; i < full_engram.size(); ++i) {
          if (full_engram[i].has_value()) {
            sliced[i] = full_engram[i]->narrow(0, start, count);
          }
        }
        return sliced;
      };
      const auto head_mask =
          engram_mask.has_value()
              ? std::make_optional(engram_mask->narrow(0, 0, aligned))
              : std::nullopt;
      const auto tail_mask =
          engram_mask.has_value()
              ? std::make_optional(engram_mask->narrow(0, aligned, rem))
              : std::nullopt;
      const auto head_emb =
          prepared_embedding.has_value()
              ? std::make_optional(prepared_embedding->narrow(0, 0, aligned))
              : std::nullopt;
      const auto tail_emb =
          prepared_embedding.has_value()
              ? std::make_optional(prepared_embedding->narrow(0, aligned, rem))
              : std::nullopt;
      torch::Tensor head_out = forward_with_capture(
          input_ids.narrow(0, 0, aligned),
          positions.narrow(0, 0, aligned),
          caches,
          swa_table,
          ratio1_table,
          ratio2_table,
          prior + aligned,
          slice_engram(0, aligned),
          head_mask,
          nullptr,
          /*decode_capacity=*/0,
          head_emb);
      const int64_t head_offset = last_output_row_offset_;
      torch::Tensor tail_out = forward_with_capture(
          input_ids.narrow(0, aligned, rem),
          positions.narrow(0, aligned, rem),
          caches,
          swa_table,
          ratio1_table,
          ratio2_table,
          context_length,
          slice_engram(aligned, rem),
          tail_mask,
          nullptr,
          /*decode_capacity=*/0,
          tail_emb,
          /*cache_only=*/false,
          /*resolve_engram=*/{},
          on_layer_done);
      if (!tail_out.defined()) {
        return torch::Tensor();
      }
      CHECK_EQ(last_output_row_offset_, 0);
      last_output_row_offset_ = head_offset;
      return torch::cat({head_out, tail_out}, 0);
    }
    if (prepared_embedding.has_value()) {
      CHECK_EQ(prepared_embedding->device(), embedding_.device());
      CHECK_EQ(prepared_embedding->scalar_type(), embedding_.scalar_type());
      CHECK_EQ(prepared_embedding->dim(), 2);
      CHECK_EQ(prepared_embedding->size(0), input_ids.numel());
      CHECK_EQ(prepared_embedding->size(1), norm_.numel());
    }
    if (owner_attention_ && attention_group_->rank() != 0) {
      // Participate in the shared embedding collective, then execute only the
      // local experts for owner tokens. This is fixed-owner C1, not a DP
      // scheduler: every rank receives the same request metadata.
      if (!prepared_embedding.has_value()) {
        prepare_embeddings(input_ids);
      }
      int64_t rows = input_ids.numel();
      last_output_row_offset_ = 0;
      for (size_t index = 0; index < layers_.size(); ++index) {
        if (bounded_replay_ &&
            index == static_cast<size_t>(late_layer_start_) &&
            input_ids.size(0) > replay_window_) {
          last_output_row_offset_ = input_ids.size(0) - replay_window_;
          rows = replay_window_;
        }
        layers_[index]->forward_empty_experts(rows, embedding_.options());
        if (on_layer_done && !on_layer_done(static_cast<int64_t>(index))) {
          return torch::Tensor();
        }
      }
      return torch::zeros({rows, norm_.numel()}, embedding_.options());
    }
    torch::DeviceGuard guard(embedding_.device());
    const int64_t valid_total_n = input_ids.numel();
    int64_t pad_tail = 0;
    torch::Tensor work_ids = input_ids;
    torch::Tensor work_positions = positions;
    std::vector<std::optional<torch::Tensor>> work_engram = engram_rows;
    std::optional<torch::Tensor> work_engram_mask = engram_mask;
    static const bool pad_non_mult8_early =
        util::get_bool_env("XLLM_DSV41_PAD_NON_MULT8_PREFILL", true);
    static const int64_t w6g_part_min_rows =
        util::get_int_env("XLLM_DSV41_W6F_PART_EARLY_MIN_ROWS", 0);
    std::optional<torch::Tensor> work_prepared_emb = prepared_embedding;
    static const bool mk_pad_mult16_early =
        util::get_bool_env("XLLM_DSV41_MK_PAD_MULT16_PREFILL", true);
    const int64_t pad_align_early =
        (attention_group_ != nullptr)
            ? (mk_pad_mult16_early ? (2 * attention_group_->world_size())
                                   : attention_group_->world_size())
            : 1;
    if (pad_non_mult8_early && prefill_residual_partition_ &&
        replicated_attention_ && decode_capacity == 0 &&
        attention_group_ != nullptr &&
        valid_total_n > std::max(replay_window_, w6g_part_min_rows) &&
        valid_total_n % pad_align_early != 0) {
      const int64_t padded_n =
          ((valid_total_n + pad_align_early - 1) / pad_align_early) * pad_align_early;
      const int64_t pad = padded_n - valid_total_n;
      if (padded_n <= kDeepseekV41PrefillMaxRows) {
        pad_tail = pad;
        work_ids = torch::cat(
            {input_ids, torch::zeros({pad_tail}, input_ids.options())}, 0);
        work_positions = torch::cat(
            {positions,
             positions.narrow(0, valid_total_n - 1, 1).expand({pad_tail}).contiguous()},
            0);
        for (size_t i = 0; i < work_engram.size(); ++i) {
          if (work_engram[i].has_value()) {
            const auto& e = work_engram[i].value();
            work_engram[i] = torch::cat(
                {e, torch::zeros({pad_tail, e.size(1)}, e.options())}, 0);
          }
        }
        if (work_engram_mask.has_value()) {
          const auto& m = work_engram_mask.value();
          work_engram_mask =
              torch::cat({m, torch::zeros({pad_tail}, m.options())}, 0);
        }
        if (work_prepared_emb.has_value()) {
          const auto& pe = work_prepared_emb.value();
          work_prepared_emb = torch::cat(
              {pe, torch::zeros({pad_tail, pe.size(1)}, pe.options())}, 0);
        }
        LOG_FIRST_N(INFO, 4)
            << "V41_P2_PAD_PREFILL valid_total=" << valid_total_n
            << " padded=" << padded_n << " pad=" << pad_tail;
      }
    }
    torch::Tensor hidden = work_prepared_emb.has_value()
                               ? work_prepared_emb.value()
                               : prepare_embeddings(work_ids);
    // Wave 5A-1: allow early residual partition for ALL prefills > replay_window_
    // (129..16384); at late_layer_start_, if Rank 7 alone holds < replay_window_
    // real rows, gather via allgather_base_sync + narrow!
    static const int64_t w6f_part_min_rows =
        util::get_int_env("XLLM_DSV41_W6F_PART_EARLY_MIN_ROWS", 0);
    const bool partition_early =
        prefill_residual_partition_ && decode_capacity == 0 &&
        bounded_replay_ && valid_total_n > std::max(replay_window_, w6f_part_min_rows) &&
        work_ids.numel() % attention_group_->world_size() == 0 &&
        (work_ids.numel() / attention_group_->world_size()) >= 16;
    static const bool w6p_partition_late_env =
        util::get_bool_env("XLLM_DSV41_W6P_PARTITION_LATE", true);
    bool partition_late = false;
    if (partition_early) {
      const int64_t rows = work_ids.numel() / attention_group_->world_size();
      hidden = hidden.narrow(0, attention_group_->rank() * rows, rows);
    }
    hidden = hidden.unsqueeze(1).expand({-1, 4, -1}).contiguous();
    torch::Tensor pre_mix = torch::zeros(
        {hidden.size(0), 4}, hidden.options().dtype(torch::kFloat32));
    pre_mix.select(1, 0).fill_(1.0);
    DeepseekV41AttentionRuntime shared;
    shared.decode_capacity = decode_capacity;
    CHECK(decode_capacity == 0 ||
          (input_ids.numel() <= 16 && decode_capacity >= context_length));  // W8N_TEXT_Q16
    last_output_row_offset_ = 0;
    torch::Tensor active_ids = input_ids;
    torch::Tensor active_positions = positions;
    std::optional<torch::Tensor> active_engram_mask = engram_mask;
    const bool diagnostic_progress =
        std::getenv("XLLM_DSV41_DIAGNOSTIC_PROGRESS") != nullptr &&
        input_ids.numel() > 1;
    std::vector<int32_t> tail_dp_token_nums;
    std::optional<DeepseekV41DpStepGuard> tail_dp_guard;
    // Wave 5F-5: Carry BOTH normalized input AND next-layer mHC meta across layer boundaries!
    std::optional<torch::Tensor> carried_attn_norm;
    DeepseekV41Decoder::CarriedMhcMeta carried_attn_meta;
    for (size_t index = 0; index < layers_.size(); ++index) {
      const DeepseekV41DpStepContext* active_dp =
          DeepseekV41DpStepGuard::current();
      const int64_t bounded_threshold =
          active_dp != nullptr ? int64_t{512} : replay_window_;
      if (bounded_replay_ && index == static_cast<size_t>(late_layer_start_) &&
          active_dp != nullptr && active_dp->dp_token_nums != nullptr) {
        bool any_dp_narrow = false;
        for (int32_t n : *active_dp->dp_token_nums) {
          if (n > bounded_threshold) {
            any_dp_narrow = true;
            break;
          }
        }
        if (any_dp_narrow) {
          tail_dp_token_nums.resize(active_dp->dp_token_nums->size());
          for (size_t r = 0; r < active_dp->dp_token_nums->size(); ++r) {
            const int32_t n = (*active_dp->dp_token_nums)[r];
            tail_dp_token_nums[r] =
                n > bounded_threshold ? static_cast<int32_t>(replay_window_) : n;
          }
          const bool tail_uniform = std::all_of(
              tail_dp_token_nums.begin(),
              tail_dp_token_nums.end(),
              [&](int32_t v) { return v == tail_dp_token_nums.front(); });
          tail_dp_guard.emplace(DeepseekV41DpStepContext{
              active_dp->parallel_args, &tail_dp_token_nums, tail_uniform});
          LOG_FIRST_N(INFO, 2)
              << "V41_DP_BOUNDED_PREFILL_REPLAY narrowed late layers (>= "
              << late_layer_start_ << "), local_rows=" << input_ids.size(0)
              << " -> "
              << (input_ids.size(0) > bounded_threshold ? replay_window_
                                                        : input_ids.size(0));
        }
      }
      if (bounded_replay_ && index == static_cast<size_t>(late_layer_start_) &&
          input_ids.size(0) > bounded_threshold) {
        if (ced_tail_source_kv_ && active_dp == nullptr) {
          const torch::Tensor& source_table =
              source_ratios_[index] == 1 ? ratio1_table : ratio2_table;
          std::optional<torch::Tensor> src_engram =
              partition_early ? work_engram[index] : engram_rows[index];
          if (!src_engram.has_value() && resolve_engram) {
            src_engram = resolve_engram(index, pad_tail, partition_early);
          }
          layers_[index]->write_tail_source_kv(
              hidden,
              pre_mix,
              partition_early ? work_positions : positions,
              compressed_layers_[index] ? compressed_rope_ : plain_rope_,
              caches[index],
              swa_table,
              source_table,
              source_table,
              context_length,
              shared,
              src_engram,
              partition_early ? work_engram_mask : engram_mask,
              partition_early,
              valid_total_n);
        }
        if (cache_only && active_dp == nullptr) {
          CHECK(!on_layer_done)
              << "cache_only intermediate prefill cannot execute with active layerwise KV PUSH";
          const DeepseekV41ProfileRange cache_only_range(
              "V41/CED/cache_only_intermediate");
          if (diagnostic_progress) {
            LOG(INFO) << "V41_DIAGNOSTIC cache-only q=" << input_ids.size(0)
                      << " kv=" << context_length
                      << " completed_layers=" << index;
          }
          LOG_FIRST_N(INFO, 1)
              << "V4.1 intermediate Prefill cache-only execution, rows="
              << input_ids.size(0) << ", completed_layers=" << index;
          return torch::empty({0, norm_.numel()}, hidden.options());
        }
        last_output_row_offset_ = valid_total_n - replay_window_;
        if (partition_early) {
          const DeepseekV41ProfileRange range(
              "V41/CED/residual_tail_broadcast");
          if (hidden.size(0) - pad_tail >= replay_window_) {
            const int64_t owner = attention_group_->world_size() - 1;
            if (attention_group_->rank() == owner) {
              const int64_t start = hidden.size(0) - pad_tail - replay_window_;
              hidden = hidden.narrow(0, start, replay_window_).contiguous();
              pre_mix = pre_mix.narrow(0, start, replay_window_).contiguous();
            } else {
              hidden = torch::empty({replay_window_, 4, hidden.size(2)},
                                    hidden.options());
              pre_mix = torch::empty({replay_window_, 4}, pre_mix.options());
            }
            attention_group_->broadcast(hidden, owner);
            attention_group_->broadcast(pre_mix, owner);
          } else {
            // Wave 5A-1: tail spans multiple ranks (e.g. 129..1080 tokens) ->
            // tiny allgather + narrow!
            torch::Tensor full_h =
                attention_group_->allgather_base_sync(hidden.contiguous())
                    .view({work_ids.numel(), 4, hidden.size(2)});
            torch::Tensor full_pm =
                attention_group_->allgather_base_sync(pre_mix.contiguous())
                    .view({work_ids.numel(), 4});
            hidden = full_h.narrow(0, last_output_row_offset_, replay_window_)
                         .contiguous();
            pre_mix = full_pm.narrow(0, last_output_row_offset_, replay_window_)
                          .contiguous();
            LOG_FIRST_N(INFO, 4)
                << "V41_W5A_UNIVERSAL_PARTITION_EARLY valid_total=" << valid_total_n
                << " padded=" << work_ids.numel() << " local=" << full_h.size(0) / attention_group_->world_size();
          }
        } else {
          hidden = hidden.narrow(0, last_output_row_offset_, replay_window_);
          pre_mix = pre_mix.narrow(0, last_output_row_offset_, replay_window_);
        }
        active_ids =
            input_ids.narrow(0, last_output_row_offset_, replay_window_);
        active_positions =
            positions.narrow(0, last_output_row_offset_, replay_window_);
        shared.swa_replay_start = context_length - replay_window_;
        if (!ced_tail_source_kv_ || active_dp != nullptr) {
          if (shared.topk.defined()) {
            shared.topk = repartition_tail_metadata(
                shared.topk, work_ids.size(0), pad_tail);
          }
          if (shared.candidates.has_value()) {
            shared.candidates = repartition_tail_metadata(
                shared.candidates.value(), work_ids.size(0), pad_tail);
          }
        }
        if (active_engram_mask.has_value()) {
          active_engram_mask = active_engram_mask->narrow(
              0, last_output_row_offset_, replay_window_);
        }
        // W6P-2: Partition ALL 19 late prefill layers L21..L39 (16 rows/GPU + custom IPC AG/RS)!
        if (w6p_partition_late_env && partition_early && !cache_only &&
            active_dp == nullptr && !ced_tail_source_kv_ &&
            attention_group_ != nullptr && attention_group_->world_size() == 8 &&
            (replay_window_ % 8) == 0 && (replay_window_ / 8) >= 16) {
          const int64_t late_local = replay_window_ / attention_group_->world_size();
          const int64_t late_off = attention_group_->rank() * late_local;
          hidden = hidden.narrow(0, late_off, late_local).contiguous();
          pre_mix = pre_mix.narrow(0, late_off, late_local).contiguous();
          if (shared.candidates.has_value() &&
              shared.candidates->size(0) == replay_window_) {
            shared.candidates =
                shared.candidates->narrow(0, late_off, late_local).contiguous();
          }
          if (shared.topk.defined() && shared.topk.size(0) == replay_window_) {
            shared.topk =
                shared.topk.narrow(0, late_off, late_local).contiguous();
          }
          partition_late = true;
          LOG_FIRST_N(INFO, 4) << "V41_W6P_PARTITION_LATE_ACTIVE replay_window="
                               << replay_window_ << " late_local=" << late_local;
        }
        // Wave 2.4: LatePrefillGraph(M=128) 鈥?capture L21..L39 + W5G/W6G/W9Z + aux + final norm!
        static const bool mk_late_pf_graph_en =
            util::get_bool_env("XLLM_DSV41_MK_LATE_PREFILL_GRAPH", true) &&
            !util::get_bool_env("XLLM_DSV41_W4_LATE19_GRAPH", false);
        if (mk_late_pf_graph_en && !partition_late && !cache_only &&
            decode_capacity == 0 && active_dp == nullptr && !owner_attention_ &&
            replay_window_ == 128 && hidden.size(0) == 128 &&
            attention_group_ != nullptr && attention_group_->world_size() == 8 &&
            !diagnostic_progress) {
          const int64_t lg_cap = deepseek_v41_decode_capacity(
              context_length,
              /*enable_3072_bucket=*/false,
              /*enable_21504_bucket=*/true,
              /*enable_41216_bucket=*/true,
              /*enable_long_buckets=*/false);
          if (lg_cap > 0) {
            return run_late_prefill_graph_128(
                hidden, pre_mix, active_positions, active_ids,
                caches, swa_table, ratio1_table, context_length, lg_cap,
                shared, auxiliary);
          }
        }
      }
      std::optional<torch::Tensor> active_engram =
          (partition_early && index < static_cast<size_t>(late_layer_start_))
              ? work_engram[index]
              : engram_rows[index];
      if (!active_engram.has_value() && resolve_engram) {
        const bool is_early_part =
            partition_early && index < static_cast<size_t>(late_layer_start_);
        active_engram = resolve_engram(index, pad_tail, is_early_part);
      }
      if (last_output_row_offset_ > 0 && active_engram.has_value()) {
        active_engram =
            active_engram->narrow(0, last_output_row_offset_, replay_window_);
      }

      if (diagnostic_progress) {
        LOG(INFO) << "V41_DIAGNOSTIC layer begin index=" << index
                  << " q=" << hidden.size(0) << " kv=" << context_length;
      }
      static const bool pf_layer_prof =
          util::get_bool_env("XLLM_V41_PREFILL_LAYER_PROF", false);
      static int pf_prof_done = 0;
      const bool do_pf_prof_now =
          pf_layer_prof && decode_capacity == 0 && !cache_only &&
          input_ids.numel() >= 450 && input_ids.numel() <= 1500 &&
          pf_prof_done < 2;
      musaEvent_t pf_ev0 = nullptr, pf_ev1 = nullptr;
      if (do_pf_prof_now) {
        musaEventCreate(&pf_ev0);
        musaEventCreate(&pf_ev1);
        musaEventRecord(pf_ev0, c10::musa::getCurrentMUSAStream(hidden.get_device()).stream());
      }
      const DeepseekV41ProfileRange layer_range("V41/layer",
                                                static_cast<int64_t>(index));
      const torch::Tensor& table =
          source_ratios_[index] == 1 ? ratio1_table : ratio2_table;
      static const bool subprof =
          util::get_bool_env("XLLM_V41_DECODE_SUBGRAPH_PROF", false);
      if (subprof && decode_capacity > 0 && input_ids.numel() == 6 &&
          (index == 0 || index == 2 || index == 3)) {
        musaStreamCaptureStatus cap_st = musaStreamCaptureStatusNone;
        musaStreamIsCapturing(
            c10::musa::getCurrentMUSAStream(hidden.get_device()).stream(),
            &cap_st);
        static bool done_short[4] = {};
        static bool done_long[4] = {};
        const bool is_long = context_length > 2000;
        bool& done_flag = is_long ? done_long[index] : done_short[index];
        if (cap_st == musaStreamCaptureStatusNone && !done_flag) {
          done_flag = true;
          layers_[index]->profile_decode_subblocks(
              static_cast<int64_t>(index),
              hidden,
              pre_mix,
              active_positions,
              compressed_layers_[index] ? compressed_rope_ : plain_rope_,
              caches[index],
              swa_table,
              table,
              table,
              context_length,
              shared,
              active_ids);
        }
      }
      static const bool push_after_attn =
          util::get_bool_env("XLLM_DSV41_PUSH_AFTER_ATTN", true);
      std::function<bool()> layer_kv_ready;
      if (on_layer_done && push_after_attn) {
        layer_kv_ready = [&on_layer_done, index]() {
          return on_layer_done(static_cast<int64_t>(index));
        };
      }
      if (partition_early && index < static_cast<size_t>(late_layer_start_)) {
        CHECK(auxiliary == nullptr ||
              !auxiliary->should_capture(static_cast<int32_t>(index)));
        std::tie(hidden, pre_mix) = layers_[index]->forward_partitioned_prefill(
            hidden,
            pre_mix,
            work_positions,
            compressed_layers_[index] ? compressed_rope_ : plain_rope_,
            caches[index],
            swa_table,
            table,
            table,
            context_length,
            shared,
            work_ids,
            active_engram,
            work_engram_mask,
            valid_total_n,
            layer_kv_ready);
      } else if (partition_late) {
        if (auxiliary != nullptr &&
            auxiliary->should_capture(static_cast<int32_t>(index))) {
          torch::Tensor laux = hidden.mean(1).contiguous();
          static const bool w6p_ipc_ag =
              util::get_bool_env("XLLM_DSV41_W6P_IPC_PREFILL_AG", false);
          torch::Tensor gaux;
          if (w6p_ipc_ag) {
            if (auto cag = musa_allgather_custom(attention_group_, laux)) {
              gaux = cag->flatten(0, 1);
            }
          }
          if (!gaux.defined()) {
            gaux = attention_group_->allgather_base_sync(laux).flatten(0, 1);
          }
          auxiliary->capture_layer(
              static_cast<int32_t>(index), gaux, std::nullopt);
        }
        std::tie(hidden, pre_mix) = layers_[index]->forward_partitioned_prefill(
            hidden,
            pre_mix,
            active_positions,
            compressed_layers_[index] ? compressed_rope_ : plain_rope_,
            caches[index],
            swa_table,
            table,
            table,
            context_length,
            shared,
            active_ids,
            active_engram,
            active_engram_mask,
            replay_window_,
            layer_kv_ready);
      } else {
        if (auxiliary != nullptr &&
            auxiliary->should_capture(static_cast<int32_t>(index))) {
          // V4.1 names the residual ENTERING the layer, unlike V4 post-layer
          // ids.
          auxiliary->capture_layer(
              static_cast<int32_t>(index), hidden.mean(1), std::nullopt);
        }
        const torch::Tensor* next_norm_ptr = nullptr;
        const DeepseekV41HyperConnection* next_hc_ptr = nullptr;
        torch::Tensor next_norm_buf;
        DeepseekV41Decoder::CarriedMhcMeta next_meta_buf;
        static const bool w9x_pf_late_fused =
            util::get_bool_env("XLLM_DSV41_W9X_PF_LATE_FUSED_128", false) ||
            util::get_bool_env("XLLM_DSV41_W4_LATE19_GRAPH", false);
        const bool do_carry_norm =
            (decode_capacity > 0) ||
            (w9x_pf_late_fused && !partition_late && hidden.size(0) > 0 && hidden.size(0) <= 128);
        if (do_carry_norm) {
          if (index + 1 < layers_.size()) {
            if (!layers_[index + 1]->has_engram()) {
              next_norm_ptr = &layers_[index + 1]->input_norm_weight();
              next_hc_ptr = &layers_[index + 1]->attention_hc();
            }
          } else {
            next_norm_ptr = &norm_;
          }
        }
        std::tie(hidden, pre_mix) = layers_[index]->forward(
            hidden,
            pre_mix,
            active_positions,
            compressed_layers_[index] ? compressed_rope_ : plain_rope_,
            caches[index],
            swa_table,
            table,
            table,
            context_length,
            shared,
            active_ids,
            active_engram,
            active_engram_mask,
            carried_attn_norm,
            next_norm_ptr,
            next_norm_ptr != nullptr ? &next_norm_buf : nullptr,
            carried_attn_meta.defined() ? &carried_attn_meta : nullptr,
            next_hc_ptr,
            next_hc_ptr != nullptr ? &next_meta_buf : nullptr,
            layer_kv_ready);
        if (next_norm_buf.defined()) {
          carried_attn_norm = std::move(next_norm_buf);
        } else {
          carried_attn_norm.reset();
        }
        carried_attn_meta = std::move(next_meta_buf);
      }
      if (!hidden.defined()) {
        return torch::Tensor();
      }
      if (on_layer_done && !push_after_attn &&
          !on_layer_done(static_cast<int64_t>(index))) {
        return torch::Tensor();
      }
      if (do_pf_prof_now) {
        auto st = c10::musa::getCurrentMUSAStream(hidden.get_device());
        musaEventRecord(pf_ev1, st.stream());
        musaEventSynchronize(pf_ev1);
        float ms = 0.0f;
        musaEventElapsedTime(&ms, pf_ev0, pf_ev1);
        musaEventDestroy(pf_ev0);
        musaEventDestroy(pf_ev1);
        static double pf_sum = 0.0, pf_early = 0.0, pf_late = 0.0;
        if (index == 0) { pf_sum = 0.0; pf_early = 0.0; pf_late = 0.0; }
        pf_sum += ms;
        if (partition_early && index < static_cast<size_t>(late_layer_start_)) pf_early += ms;
        else pf_late += ms;
        if (index < 6 || index == 8 || index == 20 || index == 21 || index == 39) {
          LOG(INFO) << "V41_PF_LAYER_PROF idx=" << index
                    << " toks=" << input_ids.numel() << " ctx=" << context_length
                    << " part=" << (partition_early && index < static_cast<size_t>(late_layer_start_))
                    << " ms=" << ms;
        }
        if (index + 1 == layers_.size()) {
          LOG(INFO) << "V41_PF_LAYER_SUM toks=" << input_ids.numel()
                    << " ctx=" << context_length << " total_ms=" << pf_sum
                    << " early_ms=" << pf_early << " late_ms=" << pf_late;
          pf_prof_done++;
        }
      }
      if (diagnostic_progress) {
        LOG(INFO) << "V41_DIAGNOSTIC layer enqueued index=" << index
                  << " q=" << hidden.size(0) << " kv=" << context_length;
      }
    }
    static const bool w9x_pf_late_fused_ret =
        util::get_bool_env("XLLM_DSV41_W9X_PF_LATE_FUSED_128", false) ||
        util::get_bool_env("XLLM_DSV41_W4_LATE19_GRAPH", false);
    if ((decode_capacity > 0 || (w9x_pf_late_fused_ret && !partition_late)) &&
        carried_attn_norm.has_value() && carried_attn_norm->defined()) {
      return carried_attn_norm.value();
    }
    const torch::Tensor merged = kernel::musa::deepseek_v4_hc_pre_combine(
        hidden.contiguous(), pre_mix.contiguous());
    torch::Tensor normed = deepseek_v41_rms_norm(merged, norm_, norm_epsilon_);
    if (partition_late) {
      torch::Tensor nc = normed.contiguous();
      static const bool w6p_ipc_ag =
          util::get_bool_env("XLLM_DSV41_W6P_IPC_PREFILL_AG", false);
      if (w6p_ipc_ag) {
        if (auto cag = musa_allgather_custom(attention_group_, nc)) {
          return cag->reshape({replay_window_, norm_.numel()});
        }
      }
      return attention_group_->allgather_base_sync(nc)
          .reshape({replay_window_, norm_.numel()});
    }
    return normed;
  }

  // W7B_P2_TEXT_MODEL_PACKED_PREFILL
  bool can_packed_prefill() const {
    return prefill_residual_partition_ && replicated_attention_ &&
           bounded_replay_ && !ced_tail_source_kv_ && !owner_attention_ &&
           attention_group_ != nullptr && attention_group_->world_size() == 8;
  }

  // Runs R prefill requests packed into one single pass:
  //   Layers 0..late_layer_start_-1: SP8 partitioned over T_padded = ceil(T/8)*8
  //   Layer late_layer_start_ transition: owner-segment broadcast of per-req <=128 tail
  //   Layers late_layer_start_..39: TP8 replicated over total_tail = sum_r min(q_lens[r], replay_window_)
  // Returns normed tail [total_tail, H]; writes auxiliary capture on total_tail.
  torch::Tensor forward_packed_prefill(
      const torch::Tensor& input_ids,
      const torch::Tensor& positions,
      const std::vector<DeepseekV41AttentionCache>& caches,
      const torch::Tensor& swa_table,
      const torch::Tensor& ratio1_table,
      const torch::Tensor& ratio2_table,
      const std::vector<int64_t>& q_starts,
      const std::vector<int64_t>& q_lens,
      const std::vector<int64_t>& kv_lens,
      const std::vector<std::optional<torch::Tensor>>& engram_rows,
      const std::optional<torch::Tensor>& engram_mask,
      AuxHiddenCapture* auxiliary,
      const std::optional<torch::Tensor>& prepared_embedding,
      const std::function<std::optional<torch::Tensor>(size_t, int64_t, bool)>&
          resolve_engram,
      std::vector<int64_t>& out_t_src_starts,
      std::vector<int64_t>& out_t_dst_starts,
      std::vector<int64_t>& out_t_lens,
      const std::function<bool(int64_t)>& on_layer_done = {}) {
    CHECK(can_packed_prefill());
    CHECK_EQ(caches.size(), layers_.size());
    CHECK_EQ(engram_rows.size(), layers_.size());
    const size_t num_reqs = q_lens.size();
    CHECK_GE(num_reqs, 2u);
    const int64_t valid_total_n = input_ids.numel();
    CHECK_GT(valid_total_n, replay_window_);
    const int64_t world = attention_group_->world_size();
    const int64_t rank = attention_group_->rank();
    const int64_t padded_n = ((valid_total_n + world - 1) / world) * world;
    const int64_t pad_tail = padded_n - valid_total_n;
    const int64_t count = padded_n / world;
    CHECK_GE(count, 16);
    CHECK_LE(padded_n, kDeepseekV41PrefillMaxRows);

    torch::Tensor work_ids = input_ids;
    torch::Tensor work_positions = positions;
    std::vector<std::optional<torch::Tensor>> work_engram = engram_rows;
    std::optional<torch::Tensor> work_engram_mask = engram_mask;
    std::optional<torch::Tensor> work_prepared_emb = prepared_embedding;
    if (pad_tail > 0) {
      work_ids = torch::cat(
          {input_ids, torch::zeros({pad_tail}, input_ids.options())}, 0);
      work_positions = torch::cat(
          {positions,
           positions.narrow(0, valid_total_n - 1, 1)
               .expand({pad_tail})
               .contiguous()},
          0);
      for (size_t i = 0; i < work_engram.size(); ++i) {
        if (work_engram[i].has_value()) {
          const auto& e = work_engram[i].value();
          work_engram[i] = torch::cat(
              {e, torch::zeros({pad_tail, e.size(1)}, e.options())}, 0);
        }
      }
      if (work_engram_mask.has_value()) {
        const auto& m = work_engram_mask.value();
        work_engram_mask =
            torch::cat({m, torch::zeros({pad_tail}, m.options())}, 0);
      }
      if (work_prepared_emb.has_value()) {
        const auto& pe = work_prepared_emb.value();
        work_prepared_emb = torch::cat(
            {pe, torch::zeros({pad_tail, pe.size(1)}, pe.options())}, 0);
      }
    }

    torch::Tensor hidden = work_prepared_emb.has_value()
                               ? work_prepared_emb.value()
                               : prepare_embeddings(work_ids);
    hidden = hidden.narrow(0, rank * count, count);
    hidden = hidden.unsqueeze(1).expand({-1, 4, -1}).contiguous();
    torch::Tensor pre_mix = torch::zeros(
        {hidden.size(0), 4}, hidden.options().dtype(torch::kFloat32));
    pre_mix.select(1, 0).fill_(1.0);
    std::vector<DeepseekV41AttentionRuntime> shared(num_reqs);
    for (auto& s : shared) {
      s.decode_capacity = 0;
    }

    // W7C_3_PACKED_PF_TIMING
    static const bool pf_phase_prof =
        util::get_bool_env("XLLM_VLM_STAGE_PROFILE", false);
    musaEvent_t pp_e0 = nullptr, pp_e1 = nullptr, pp_e2 = nullptr, pp_e3 = nullptr;
    auto pp_mark = [&](musaEvent_t& e) {
      if (pf_phase_prof && rank == 0) {
        musaEventCreate(&e);
        musaEventRecord(e, c10::musa::getCurrentMUSAStream(hidden.get_device()).stream());
      }
    };
    pp_mark(pp_e0);
    // Phase 1: Early layers 0 .. late_layer_start_ - 1 (SP8 packed!)
    for (size_t index = 0; index < static_cast<size_t>(late_layer_start_);
         ++index) {
      const torch::Tensor& table =
          source_ratios_[index] == 1 ? ratio1_table : ratio2_table;
      std::optional<torch::Tensor> active_engram = work_engram[index];
      if (!active_engram.has_value() && resolve_engram) {
        active_engram = resolve_engram(index, pad_tail, /*is_early_part=*/true);
      }
      static const bool push_after_attn =
          util::get_bool_env("XLLM_DSV41_PUSH_AFTER_ATTN", true);
      std::function<bool()> layer_kv_ready;
      if (on_layer_done && push_after_attn) {
        layer_kv_ready = [&on_layer_done, index]() {
          return on_layer_done(static_cast<int64_t>(index));
        };
      }
      std::tie(hidden, pre_mix) = layers_[index]->forward_packed_prefill_early(
          hidden,
          pre_mix,
          work_positions,
          compressed_layers_[index] ? compressed_rope_ : plain_rope_,
          caches[index],
          swa_table,
          table,
          table,
          q_starts,
          q_lens,
          kv_lens,
          shared,
          work_ids,
          active_engram,
          work_engram_mask,
          valid_total_n,
          layer_kv_ready);
      if (!hidden.defined()) {
        return torch::Tensor();
      }
      if (on_layer_done && !push_after_attn &&
          !on_layer_done(static_cast<int64_t>(index))) {
        return torch::Tensor();
      }
    }

    pp_mark(pp_e1);
    // W7C_3_PACKED_PF_TIMING_MID
    // Phase 2: Transition at late_layer_start_ (gather per-request <=replay_window_ tails)
    out_t_src_starts.resize(num_reqs);
    out_t_dst_starts.resize(num_reqs);
    out_t_lens.resize(num_reqs);
    int64_t total_tail = 0;
    for (size_t r = 0; r < num_reqs; ++r) {
      const int64_t tl = std::min(q_lens[r], replay_window_);
      out_t_lens[r] = tl;
      out_t_src_starts[r] = q_starts[r] + q_lens[r] - tl;
      out_t_dst_starts[r] = total_tail;
      total_tail += tl;
    }

    const int64_t H = hidden.size(2);
    torch::Tensor tail_hidden =
        torch::empty({total_tail, 4, H}, hidden.options());
    torch::Tensor tail_pre_mix =
        torch::empty({total_tail, 4}, pre_mix.options());
    std::vector<torch::Tensor> tail_id_parts;
    std::vector<torch::Tensor> tail_pos_parts;
    std::vector<torch::Tensor> tail_mask_parts;
    tail_id_parts.reserve(num_reqs);
    tail_pos_parts.reserve(num_reqs);
    if (engram_mask.has_value()) {
      tail_mask_parts.reserve(num_reqs);
    }
    const auto i64_dev =
        torch::TensorOptions().device(hidden.device()).dtype(torch::kInt64);
    const auto u8_dev =
        torch::TensorOptions().device(hidden.device()).dtype(torch::kUInt8);

    for (size_t r = 0; r < num_reqs; ++r) {
      const int64_t s0 = out_t_src_starts[r];
      const int64_t tl = out_t_lens[r];
      const int64_t s1 = s0 + tl;
      const int64_t d0 = out_t_dst_starts[r];
      tail_id_parts.push_back(input_ids.narrow(0, s0, tl));
      tail_pos_parts.push_back(positions.narrow(0, s0, tl));
      if (engram_mask.has_value()) {
        tail_mask_parts.push_back(engram_mask->narrow(0, s0, tl));
      }

      const int64_t owner_lo = s0 / count;
      const int64_t owner_hi = (s1 - 1) / count;
      // Broadcast tiny 7-int64 metadata header from owner_lo so all ranks know topk/cand shapes & dtypes
      torch::Tensor meta_dev = torch::zeros({7}, i64_dev);
      if (rank == owner_lo) {
        torch::Tensor meta_cpu = torch::zeros(
            {7}, torch::TensorOptions().dtype(torch::kInt64));
        int64_t* mp = meta_cpu.data_ptr<int64_t>();
        mp[0] = shared[r].topk.defined() ? 1 : 0;
        mp[1] = shared[r].topk.defined() ? shared[r].topk.size(1) : 0;
        mp[2] = (shared[r].topk.defined() &&
                 shared[r].topk.scalar_type() == torch::kInt32)
                    ? 1
                    : 0;
        mp[3] = (shared[r].candidates.has_value() &&
                 shared[r].candidates->defined())
                    ? 1
                    : 0;
        mp[4] = mp[3] ? shared[r].candidates->size(1) : 0;
        mp[5] = shared[r].topk_layer;
        mp[6] = shared[r].candidates_layer;
        meta_dev.copy_(meta_cpu);
      }
      attention_group_->broadcast(meta_dev, owner_lo);
      torch::Tensor meta_host = meta_dev.to(torch::kCPU).contiguous();
      const int64_t* mh = meta_host.data_ptr<int64_t>();
      const bool has_topk = mh[0] != 0;
      const int64_t topk_cols = mh[1];
      const auto topk_dtype = (mh[2] != 0) ? torch::kInt32 : torch::kInt64;
      const bool has_cand = mh[3] != 0;
      const int64_t cand_cols = mh[4];
      const int64_t topk_layer = mh[5];
      const int64_t cand_layer = mh[6];

      torch::Tensor tail_topk =
          has_topk ? torch::empty({tl, topk_cols},
                                  hidden.options().dtype(topk_dtype))
                   : torch::Tensor{};
      torch::Tensor tail_cand =
          has_cand ? torch::empty({tl, cand_cols},
                                  hidden.options().dtype(torch::kBool))
                   : torch::Tensor{};

      const int64_t orig_lo_r = std::max(rank * count, q_starts[r]);
      for (int64_t owner = owner_lo; owner <= owner_hi; ++owner) {
        const int64_t seg_lo = std::max(s0, owner * count);
        const int64_t seg_hi = std::min(s1, (owner + 1) * count);
        const int64_t seg_n = seg_hi - seg_lo;
        const int64_t dst_off = seg_lo - s0;

        torch::Tensor seg_h =
            (rank == owner)
                ? hidden.narrow(0, seg_lo - owner * count, seg_n).contiguous()
                : torch::empty({seg_n, 4, H}, hidden.options());
        attention_group_->broadcast(seg_h, owner);
        tail_hidden.narrow(0, d0 + dst_off, seg_n).copy_(seg_h);

        torch::Tensor seg_pm =
            (rank == owner)
                ? pre_mix.narrow(0, seg_lo - owner * count, seg_n).contiguous()
                : torch::empty({seg_n, 4}, pre_mix.options());
        attention_group_->broadcast(seg_pm, owner);
        tail_pre_mix.narrow(0, d0 + dst_off, seg_n).copy_(seg_pm);

        if (has_topk) {
          const int64_t esz = (mh[2] != 0) ? 4 : 8;
          torch::Tensor seg_tk_b =
              (rank == owner)
                  ? deepseek_v41_tail_collective_input(
                        shared[r].topk.narrow(0, seg_lo - orig_lo_r, seg_n)
                            .contiguous())
                  : torch::empty({seg_n, topk_cols * esz}, u8_dev);
          attention_group_->broadcast(seg_tk_b, owner);
          tail_topk.narrow(0, dst_off, seg_n)
              .copy_(seg_tk_b.view(topk_dtype).reshape({seg_n, topk_cols}));
        }
        if (has_cand) {
          torch::Tensor seg_cd_b =
              (rank == owner)
                  ? deepseek_v41_tail_collective_input(
                        shared[r]
                            .candidates->narrow(0, seg_lo - orig_lo_r, seg_n)
                            .contiguous())
                  : torch::empty({seg_n, cand_cols}, u8_dev);
          attention_group_->broadcast(seg_cd_b, owner);
          tail_cand.narrow(0, dst_off, seg_n)
              .copy_(seg_cd_b.view(torch::kBool).reshape({seg_n, cand_cols}));
        }
      }
      if (has_topk) {
        shared[r].topk = std::move(tail_topk);
        shared[r].topk_layer = topk_layer;
      }
      if (has_cand) {
        shared[r].candidates = std::move(tail_cand);
        shared[r].candidates_layer = cand_layer;
      }
      shared[r].swa_replay_start =
          (q_lens[r] > replay_window_) ? (kv_lens[r] - replay_window_) : 0;
    }

    torch::Tensor tail_ids = torch::cat(tail_id_parts, 0);
    torch::Tensor tail_positions = torch::cat(tail_pos_parts, 0);
    std::optional<torch::Tensor> tail_engram_mask =
        engram_mask.has_value()
            ? std::make_optional(torch::cat(tail_mask_parts, 0))
            : std::nullopt;

    pp_mark(pp_e2);
    // W7C_3_PACKED_PF_TIMING_LATE + W8P_TEXT_PACKED_LATE_PART
    // Phase 3: Late layers late_layer_start_ .. 39 (optionally TP8-partitioned FFN+mHC over total_tail!)
    static const bool w8p_part_late_env =
        util::get_bool_env("XLLM_DSV41_W8P_PACKED_LATE_PART", false);
    const int64_t total_tail_n = tail_hidden.size(0);
    const bool part_late =
        w8p_part_late_env && attention_group_ != nullptr &&
        attention_group_->world_size() == 8 && total_tail_n >= 256 &&
        (total_tail_n % 8) == 0;
    const int64_t ltail = part_late ? (total_tail_n / 8) : total_tail_n;
    if (part_late) {
      hidden = tail_hidden.narrow(0, rank * ltail, ltail).contiguous();
      pre_mix = tail_pre_mix.narrow(0, rank * ltail, ltail).contiguous();
      LOG_FIRST_N(INFO, 2) << "V41_W8P_PACKED_LATE_PART_ACTIVE total_tail=" << total_tail_n
                           << " ltail=" << ltail;
    } else {
      hidden = std::move(tail_hidden);
      pre_mix = std::move(tail_pre_mix);
    }
    for (size_t index = static_cast<size_t>(late_layer_start_);
         index < layers_.size();
         ++index) {
      const torch::Tensor& table =
          source_ratios_[index] == 1 ? ratio1_table : ratio2_table;
      if (auxiliary != nullptr &&
          auxiliary->should_capture(static_cast<int32_t>(index))) {
        if (part_late) {
          torch::Tensor mean_loc = hidden.mean(1).contiguous();
          static const bool w6p_ipc_ag =
              util::get_bool_env("XLLM_DSV41_W6P_IPC_PREFILL_AG", false);
          torch::Tensor mean_full;
          if (w6p_ipc_ag) {
            if (auto cag = musa_allgather_custom(attention_group_, mean_loc)) {
              mean_full = cag->reshape({total_tail_n, mean_loc.size(1)});
            }
          }
          if (!mean_full.defined()) {
            mean_full = attention_group_->allgather_base_sync(mean_loc)
                            .reshape({total_tail_n, mean_loc.size(1)});
          }
          auxiliary->capture_layer(
              static_cast<int32_t>(index), mean_full, std::nullopt);
        } else {
          auxiliary->capture_layer(
              static_cast<int32_t>(index), hidden.mean(1), std::nullopt);
        }
      }
      static const bool push_after_attn =
          util::get_bool_env("XLLM_DSV41_PUSH_AFTER_ATTN", true);
      std::function<bool()> layer_kv_ready;
      if (on_layer_done && push_after_attn) {
        layer_kv_ready = [&on_layer_done, index]() {
          return on_layer_done(static_cast<int64_t>(index));
        };
      }
      std::tie(hidden, pre_mix) = layers_[index]->forward_packed_prefill_late(
          hidden,
          pre_mix,
          tail_positions,
          compressed_layers_[index] ? compressed_rope_ : plain_rope_,
          caches[index],
          swa_table,
          table,
          table,
          out_t_dst_starts,
          out_t_lens,
          kv_lens,
          shared,
          tail_ids,
          std::nullopt,
          tail_engram_mask,
          part_late,
          layer_kv_ready);
      if (!hidden.defined()) {
        return torch::Tensor();
      }
      if (on_layer_done && !push_after_attn &&
          !on_layer_done(static_cast<int64_t>(index))) {
        return torch::Tensor();
      }
    }

    const torch::Tensor merged = kernel::musa::deepseek_v4_hc_pre_combine(
        hidden.contiguous(), pre_mix.contiguous());
    torch::Tensor out_norm_loc = deepseek_v41_rms_norm(merged, norm_, norm_epsilon_).contiguous();
    torch::Tensor out_norm;
    if (part_late) {
      static const bool w6p_ipc_ag =
          util::get_bool_env("XLLM_DSV41_W6P_IPC_PREFILL_AG", false);
      if (w6p_ipc_ag) {
        if (auto cag = musa_allgather_custom(attention_group_, out_norm_loc)) {
          out_norm = cag->reshape({total_tail_n, out_norm_loc.size(1)});
        }
      }
      if (!out_norm.defined()) {
        out_norm = attention_group_->allgather_base_sync(out_norm_loc)
                       .reshape({total_tail_n, out_norm_loc.size(1)});
      }
    } else {
      out_norm = std::move(out_norm_loc);
    }
    pp_mark(pp_e3);
    // W7C_3_PACKED_PF_TIMING_END
    if (pf_phase_prof && rank == 0 && pp_e0 && pp_e1 && pp_e2 && pp_e3) {
      musaEventSynchronize(pp_e3);
      auto dt = [](musaEvent_t a, musaEvent_t b) {
        float ms = 0.0f;
        musaEventElapsedTime(&ms, a, b);
        return ms;
      };
      LOG_FIRST_N(INFO, 20) << "V41_W7C_PACKED_PF_PHASES reqs=" << num_reqs
                            << " toks=" << valid_total_n
                            << " tail=" << total_tail
                            << " early_ms=" << dt(pp_e0, pp_e1)
                            << " trans_ms=" << dt(pp_e1, pp_e2)
                            << " late_ms=" << dt(pp_e2, pp_e3)
                            << " sum_ms=" << dt(pp_e0, pp_e3);
      for (auto e : {pp_e0, pp_e1, pp_e2, pp_e3}) musaEventDestroy(e);
    }
    return out_norm;
  }

  torch::Tensor forward_batched_decode(
      const torch::Tensor& input_ids,
      const torch::Tensor& positions,
      const std::vector<DeepseekV41AttentionCache>& caches,
      const torch::Tensor& swa_table,
      const torch::Tensor& ratio1_table,
      const torch::Tensor& ratio2_table,
      const std::vector<int64_t>& context_lengths,
      const std::vector<std::optional<torch::Tensor>>& engram_rows,
      const std::optional<torch::Tensor>& engram_mask,
      int64_t per_req_q = 1,
      AuxHiddenCapture* auxiliary = nullptr,
      int64_t decode_capacity = 0,
      const std::optional<torch::Tensor>& prepared_embedding = std::nullopt,
      const std::function<bool(int64_t)>& on_layer_done = {}) {
    CHECK(input_ids.defined() && positions.defined());
    CHECK_EQ(input_ids.device(), embedding_.device());
    CHECK_EQ(positions.device(), embedding_.device());
    CHECK(input_ids.scalar_type() == torch::kInt32 ||
          input_ids.scalar_type() == torch::kInt64);
    CHECK_EQ(input_ids.dim(), 1);
    CHECK_GT(input_ids.numel(), 0)
        << "Native text model currently C1/eager nonempty requests";
    CHECK_EQ(positions.dim(), 1);
    CHECK_EQ(input_ids.size(0), positions.size(0));
    CHECK_EQ(caches.size(), layers_.size());
    CHECK_EQ(engram_rows.size(), layers_.size());
    CHECK(!owner_attention_) << "Owner DeepEP supports one request only";
    const int64_t num_reqs = static_cast<int64_t>(context_lengths.size());
    CHECK_GT(num_reqs, 1);
    CHECK_LE(num_reqs, 64);
    CHECK_GE(per_req_q, 1);
    CHECK_LE(per_req_q, 16);
    CHECK_EQ(num_reqs * per_req_q, input_ids.size(0));
    torch::DeviceGuard guard(embedding_.device());
    torch::Tensor hidden;
    if (prepared_embedding.has_value()) {
      CHECK_EQ(prepared_embedding->device(), embedding_.device());
      CHECK_EQ(prepared_embedding->scalar_type(), embedding_.scalar_type());
      CHECK_EQ(prepared_embedding->dim(), 2);
      CHECK_EQ(prepared_embedding->size(0), input_ids.numel());
      CHECK_EQ(prepared_embedding->size(1), norm_.numel());
      hidden = prepared_embedding.value();
    } else {
      hidden = torch::embedding(embedding_, input_ids.to(torch::kInt64));
      hidden = deepseek_v41_gather_bf16_bits(
          hidden, attention_group_, gather_bf16_bits_);
    }
    static const bool enable_dp8_batched =
        util::get_bool_env("XLLM_DSV41_DP8_BATCHED_DECODE", true);
    const bool use_dp8_sharded =
        enable_dp8_batched && replicated_attention_ &&
        attention_group_ != nullptr && attention_group_->world_size() == 8 &&
        decode_capacity > 0 && num_reqs >= 8 && (num_reqs % 8 == 0) &&
        DeepseekV41DpStepGuard::current() == nullptr;
    if (use_dp8_sharded) {
      const int64_t world = attention_group_->world_size();
      const int64_t rank = attention_group_->rank();
      const int64_t local_reqs = num_reqs / world;
      const int64_t r0 = rank * local_reqs;
      const int64_t tok0 = r0 * per_req_q;
      const int64_t local_toks = local_reqs * per_req_q;
      hidden = hidden.narrow(0, tok0, local_toks)
                     .unsqueeze(1)
                     .expand({-1, 4, -1})
                     .contiguous();
      torch::Tensor pre_mix = torch::zeros(
          {local_toks, 4}, hidden.options().dtype(torch::kFloat32));
      pre_mix.select(1, 0).fill_(1.0);
      std::vector<DeepseekV41AttentionRuntime> shared(num_reqs);
      for (int64_t r = 0; r < num_reqs; ++r) {
        shared[r].decode_capacity = decode_capacity;
      }
      last_output_row_offset_ = 0;
      const torch::Tensor local_ids = input_ids.narrow(0, tok0, local_toks);
      const std::optional<torch::Tensor> local_mask =
          engram_mask.has_value()
              ? std::make_optional(engram_mask->narrow(0, tok0, local_toks))
              : std::nullopt;
      LOG_FIRST_N(INFO, 2)
          << "V41_D3_DP8_BATCHED_DECODE_ACTIVE num_reqs=" << num_reqs
          << " local_reqs=" << local_reqs << " local_toks=" << local_toks
          << " cap=" << decode_capacity;
      std::optional<torch::Tensor> dp8_carried_norm;
      DeepseekV41Decoder::CarriedMhcMeta dp8_carried_meta;
      for (size_t index = 0; index < layers_.size(); ++index) {
        const DeepseekV41ProfileRange layer_range("V41/layer",
                                                  static_cast<int64_t>(index));
        const torch::Tensor& table =
            source_ratios_[index] == 1 ? ratio1_table : ratio2_table;
        if (auxiliary != nullptr &&
            auxiliary->should_capture(static_cast<int32_t>(index))) {
          torch::Tensor laux = hidden.mean(1).contiguous();
          torch::Tensor gaux;
          if (auto cag = musa_allgather_custom(attention_group_, laux)) {
            gaux = cag->flatten(0, 1);
          } else {
            gaux = attention_group_->allgather_base_sync(laux).flatten(0, 1);
          }
          auxiliary->capture_layer(
              static_cast<int32_t>(index), gaux, std::nullopt);
        }
        std::optional<torch::Tensor> local_engram;
        if (engram_rows[index].has_value()) {
          local_engram = engram_rows[index]->narrow(0, tok0, local_toks);
        }
        const torch::Tensor* next_norm_ptr = nullptr;
        const DeepseekV41HyperConnection* next_hc_ptr = nullptr;
        torch::Tensor next_norm_buf;
        DeepseekV41Decoder::CarriedMhcMeta next_meta_buf;
        if (index + 1 < layers_.size()) {
          if (!layers_[index + 1]->has_engram()) {
            next_norm_ptr = &layers_[index + 1]->input_norm_weight();
            next_hc_ptr = &layers_[index + 1]->attention_hc();
          }
        } else {
          next_norm_ptr = &norm_;
        }
        std::tie(hidden, pre_mix) = layers_[index]->forward_batched_decode_dp8(
            hidden,
            pre_mix,
            positions,
            compressed_layers_[index] ? compressed_rope_ : plain_rope_,
            caches[index],
            swa_table,
            table,
            table,
            context_lengths,
            shared,
            local_ids,
            local_engram,
            local_mask,
            r0,
            local_reqs,
            per_req_q,
            dp8_carried_norm,
            next_norm_ptr,
            next_norm_ptr != nullptr ? &next_norm_buf : nullptr,
            dp8_carried_meta.defined() ? &dp8_carried_meta : nullptr,
            next_hc_ptr,
            next_hc_ptr != nullptr ? &next_meta_buf : nullptr);
        if (next_norm_buf.defined()) {
          dp8_carried_norm = std::move(next_norm_buf);
        } else {
          dp8_carried_norm.reset();
        }
        dp8_carried_meta = std::move(next_meta_buf);
        if (on_layer_done && !on_layer_done(static_cast<int64_t>(index))) {
          return torch::Tensor();
        }
      }
      torch::Tensor local_out;
      if (dp8_carried_norm.has_value() && dp8_carried_norm->defined()) {
        local_out = dp8_carried_norm->contiguous();
      } else {
        const torch::Tensor merged = kernel::musa::deepseek_v4_hc_pre_combine(
            hidden.contiguous(), pre_mix.contiguous());
        local_out =
            deepseek_v41_rms_norm(merged, norm_, norm_epsilon_).contiguous();
      }
      if (auto cag = musa_allgather_custom(attention_group_, local_out)) {
        return cag->flatten(0, 1);
      }
      return attention_group_->allgather_base_sync(local_out).flatten(0, 1);

    }
    hidden = hidden.unsqueeze(1).expand({-1, 4, -1}).contiguous();
    torch::Tensor pre_mix = torch::zeros(
        {input_ids.size(0), 4}, hidden.options().dtype(torch::kFloat32));
    pre_mix.select(1, 0).fill_(1.0);
    std::vector<DeepseekV41AttentionRuntime> shared(num_reqs);
    for (int64_t r = 0; r < num_reqs; ++r) {
      shared[r].decode_capacity = decode_capacity;
    }
    last_output_row_offset_ = 0;
    const bool diagnostic_progress = false;
    std::vector<int32_t> tail_dp_token_nums;
    std::optional<DeepseekV41DpStepGuard> tail_dp_guard;
    std::optional<torch::Tensor> batch_carried_norm;
    DeepseekV41Decoder::CarriedMhcMeta batch_carried_meta;
    for (size_t index = 0; index < layers_.size(); ++index) {
      if (bounded_replay_ && index == static_cast<size_t>(late_layer_start_)) {
        const DeepseekV41DpStepContext* active_dp =
            DeepseekV41DpStepGuard::current();
        if (active_dp != nullptr && active_dp->dp_token_nums != nullptr) {
          bool any_dp_narrow = false;
          for (int32_t n : *active_dp->dp_token_nums) {
            if (n > 512) {
              any_dp_narrow = true;
              break;
            }
          }
          if (any_dp_narrow) {
            CHECK_LE(input_ids.size(0), 512);
            tail_dp_token_nums.resize(active_dp->dp_token_nums->size());
            for (size_t r = 0; r < active_dp->dp_token_nums->size(); ++r) {
              const int32_t n = (*active_dp->dp_token_nums)[r];
              tail_dp_token_nums[r] =
                  n > 512 ? static_cast<int32_t>(replay_window_) : n;
            }
            const bool tail_uniform = std::all_of(
                tail_dp_token_nums.begin(),
                tail_dp_token_nums.end(),
                [&](int32_t v) { return v == tail_dp_token_nums.front(); });
            tail_dp_guard.emplace(DeepseekV41DpStepContext{
                active_dp->parallel_args, &tail_dp_token_nums, tail_uniform});
          }
        }
      }
      if (diagnostic_progress) {
        LOG(INFO) << "V41_DIAGNOSTIC layer begin index=" << index
                  << " q=" << input_ids.numel() << " kv=" << context_lengths[0];
      }
      const DeepseekV41ProfileRange layer_range("V41/layer",
                                                static_cast<int64_t>(index));
      const torch::Tensor& table =
          source_ratios_[index] == 1 ? ratio1_table : ratio2_table;
      if (auxiliary != nullptr &&
          auxiliary->should_capture(static_cast<int32_t>(index))) {
        auxiliary->capture_layer(
            static_cast<int32_t>(index), hidden.mean(1), std::nullopt);
      }
      const torch::Tensor* next_norm_ptr = nullptr;
      const DeepseekV41HyperConnection* next_hc_ptr = nullptr;
      torch::Tensor next_norm_buf;
      DeepseekV41Decoder::CarriedMhcMeta next_meta_buf;
      if (index + 1 < layers_.size()) {
        if (!layers_[index + 1]->has_engram()) {
          next_norm_ptr = &layers_[index + 1]->input_norm_weight();
          next_hc_ptr = &layers_[index + 1]->attention_hc();
        }
      } else {
        next_norm_ptr = &norm_;
      }
      static const bool b4_layer_prof =
          util::get_bool_env("XLLM_V41_B4_LAYER_PROF", false);
      static int b4_prof_done = 0;
      musaStreamCaptureStatus b4_cap = musaStreamCaptureStatusNone;
      if (b4_layer_prof && context_lengths.size() == 4 && b4_prof_done < 2) {
        musaStreamIsCapturing(
            c10::musa::getCurrentMUSAStream(hidden.get_device()).stream(),
            &b4_cap);
      }
      // W8_XRAY_MULTI_B: allow SUBOP_PROF_B=0 to profile B in {2,4,8,16} on L0,L2,L3,L24
      static const bool b4_subop_prof =
          util::get_bool_env("XLLM_V41_B4_SUBOP_PROF", false);
      static const int64_t subop_prof_b =
          util::get_int_env("XLLM_V41_SUBOP_PROF_B", 4);
      const int64_t cur_b_prof = static_cast<int64_t>(context_lengths.size());
      const bool b_match_prof = (subop_prof_b > 0)
          ? (cur_b_prof == subop_prof_b)
          : (cur_b_prof == 2 || cur_b_prof == 4 || cur_b_prof == 8 || cur_b_prof == 16);
      if (b4_subop_prof && b_match_prof &&
          decode_capacity > 4096 &&
          (index == 0 || index == 2 || index == 3 || index == 24)) {
        musaStreamCaptureStatus sub_cap = musaStreamCaptureStatusNone;
        musaStreamIsCapturing(
            c10::musa::getCurrentMUSAStream(hidden.get_device()).stream(),
            &sub_cap);
        static bool b4_sub_done_by_b[17][40] = {};
        if (sub_cap == musaStreamCaptureStatusNone && cur_b_prof >= 0 && cur_b_prof <= 16 &&
            !b4_sub_done_by_b[cur_b_prof][index]) {
          b4_sub_done_by_b[cur_b_prof][index] = true;
          layers_[index]->profile_batched_subblocks(
              static_cast<int64_t>(index),
              hidden, pre_mix, positions,
              compressed_layers_[index] ? compressed_rope_ : plain_rope_,
              caches[index], swa_table, table, table,
              context_lengths, shared, input_ids);
        }
      }
      const bool do_b4_prof =
          b4_layer_prof && context_lengths.size() == 4 && b4_prof_done < 2 &&
          b4_cap == musaStreamCaptureStatusNone;
      musaEvent_t b4_ev0 = nullptr, b4_ev1 = nullptr;
      if (do_b4_prof) {
        musaEventCreate(&b4_ev0);
        musaEventCreate(&b4_ev1);
        musaEventRecord(b4_ev0, c10::musa::getCurrentMUSAStream(hidden.get_device()).stream());
      }
      std::tie(hidden, pre_mix) = layers_[index]->forward_batched_decode(
          hidden,
          pre_mix,
          positions,
          compressed_layers_[index] ? compressed_rope_ : plain_rope_,
          caches[index],
          swa_table,
          table,
          table,
          context_lengths,
          shared,
          input_ids,
          engram_rows[index],
          engram_mask,
          batch_carried_norm,
          next_norm_ptr,
          next_norm_ptr != nullptr ? &next_norm_buf : nullptr,
          batch_carried_meta.defined() ? &batch_carried_meta : nullptr,
          next_hc_ptr,
          next_hc_ptr != nullptr ? &next_meta_buf : nullptr);
      if (do_b4_prof) {
        auto st = c10::musa::getCurrentMUSAStream(hidden.get_device());
        musaEventRecord(b4_ev1, st.stream());
        musaEventSynchronize(b4_ev1);
        float ms = 0.0f;
        musaEventElapsedTime(&ms, b4_ev0, b4_ev1);
        musaEventDestroy(b4_ev0);
        musaEventDestroy(b4_ev1);
        static double b4_sum = 0.0;
        if (index == 0) b4_sum = 0.0;
        b4_sum += ms;
        LOG(INFO) << "V41_B4_LAYER_PROF idx=" << index
                  << " rows=" << hidden.size(0) << " cap=" << shared[0].decode_capacity
                  << " ms=" << ms;
        if (index + 1 == layers_.size()) {
          LOG(INFO) << "V41_B4_LAYER_SUM rows=" << hidden.size(0)
                    << " cap=" << shared[0].decode_capacity << " total_ms=" << b4_sum;
          b4_prof_done++;
        }
      }
      if (next_norm_buf.defined()) {
        batch_carried_norm = std::move(next_norm_buf);
      } else {
        batch_carried_norm.reset();
      }
      batch_carried_meta = std::move(next_meta_buf);
      if (on_layer_done && !on_layer_done(static_cast<int64_t>(index))) {
        return torch::Tensor();
      }
      if (diagnostic_progress) {
        LOG(INFO) << "V41_DIAGNOSTIC layer enqueued index=" << index
                  << " q=" << input_ids.numel() << " kv=" << context_lengths[0];
      }
    }
    if (batch_carried_norm.has_value() && batch_carried_norm->defined()) {
      return batch_carried_norm.value();
    }
    const torch::Tensor merged = kernel::musa::deepseek_v4_hc_pre_combine(
        hidden.contiguous(), pre_mix.contiguous());
    return deepseek_v41_rms_norm(merged, norm_, norm_epsilon_);
  }

  torch::Tensor logits(const torch::Tensor& hidden,
                       const std::optional<torch::Tensor>& selected) const {
    const DeepseekV41ProfileRange range("V41/logits");
    CHECK(hidden.defined());
    CHECK_EQ(hidden.device(), head_.device());
    CHECK_EQ(hidden.scalar_type(), torch::kBFloat16);
    CHECK_EQ(hidden.dim(), 2);
    CHECK_EQ(hidden.size(1), head_.size(1));
    torch::DeviceGuard guard(head_.device());
    return project_logits(select_hidden(hidden, selected));
  }

  int64_t output_row_offset() const { return last_output_row_offset_; }
  int64_t replay_window() const { return replay_window_; }
  void reset_output_row_offset() { last_output_row_offset_ = 0; }

  torch::Tensor select_hidden(
      const torch::Tensor& hidden,
      const std::optional<torch::Tensor>& selected) const {
    if (last_output_row_offset_ > 0) {
      CHECK(selected.has_value() && selected->defined() &&
            selected->numel() > 0)
          << "Bounded replay does not expose uncomputed prompt hidden rows";
    }
    if (!selected.has_value() || selected->numel() == 0) {
      return hidden;
    }
    CHECK(selected->defined());
    CHECK_EQ(selected->device(), hidden.device());
    CHECK_EQ(selected->dim(), 1);
    CHECK(selected->scalar_type() == torch::kInt32 ||
          selected->scalar_type() == torch::kInt64);
    torch::Tensor rows = selected->to(torch::kInt64);
    if (last_output_row_offset_ > 0) {
      rows = rows - last_output_row_offset_;
      CHECK_GE(rows.min().item<int64_t>(), 0)
          << "Bounded replay cannot return earlier prompt logits";
    }
    return hidden.index_select(0, rows);
  }

  torch::Tensor project_logits(const torch::Tensor& input) const {
    const torch::Tensor local = torch::linear(input, head_);
    return deepseek_v41_gather_bf16_bits(
        local, attention_group_, gather_bf16_bits_);
  }

  // TP-sharded fused non-greedy sampling: local LM head GEMM -> fused local
  // penalty + temp + exact top-K -> tiny [M, world*K] AllGather -> fused merge
  // top-K + softmax + top-P + sample. Strictly unused by greedy paths.
  bool project_fast_topk_sample(
      const torch::Tensor& input,
      const SamplingParameters& sampling_params,
      int64_t max_top_k,
      torch::Tensor& out_next_tokens,
      torch::Tensor& out_sparse_ids,
      torch::Tensor& out_sparse_probs,
      const torch::Tensor& precomp_local_logits = torch::Tensor()) const {
    if (max_top_k < 1 || max_top_k > 256 ||
        input.scalar_type() != torch::kBFloat16 ||
        head_.scalar_type() != torch::kBFloat16) {
      return false;
    }
    const int64_t world =
        (attention_group_ != nullptr && attention_group_->world_size() > 1)
            ? attention_group_->world_size()
            : int64_t{1};
    const int64_t k_pad =
        std::min<int64_t>(256, (max_top_k + 1) & ~int64_t{1});
    if (world * k_pad > 2048) {
      return false;
    }
    const int64_t M = input.size(0);
    if (M == 0) {
      const auto dev = input.device();
      out_next_tokens = torch::empty({0}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
      out_sparse_ids = torch::empty({0, k_pad}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
      out_sparse_probs = torch::empty({0, k_pad}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
      return true;
    }

    const DeepseekV41ProfileRange range("V41/fast_topk_sample_local");
    static const bool mk_deep_prof =
        util::get_bool_env("XLLM_V41_MK_DEEP_PROF", false);
    static int mk_topk_prof_cnt = 0;
    const bool do_prof = mk_deep_prof &&
        (attention_group_ == nullptr || attention_group_->rank() == 0) &&
        mk_topk_prof_cnt < 40;
    auto prof_us = []() -> double {
      return std::chrono::duration<double, std::micro>(
          std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    const auto prof_sync = [&]() {
      c10::musa::getCurrentMUSAStream(input.device().index()).synchronize();
    };
    double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0, t4 = 0.0;
    if (do_prof) { prof_sync(); t0 = prof_us(); }

    torch::Tensor local;
    bool reused_logits = false;
    if (precomp_local_logits.defined() &&
        precomp_local_logits.dim() == 2 &&
        precomp_local_logits.size(0) == M &&
        precomp_local_logits.size(1) == head_.size(0) &&
        precomp_local_logits.scalar_type() == torch::kBFloat16) {
      local = precomp_local_logits.is_contiguous()
                  ? precomp_local_logits
                  : precomp_local_logits.contiguous();
      LOG_FIRST_N(INFO, 4) << "V41_D3_PRECOMP_LOCAL_LOGITS_HIT rows=" << M;
      if (local.size(1) > 16384) {
        // Fallback non-SMEM kernel mutates in-place; clone only if V_local > 16384.
        local = local.clone();
      }
      reused_logits = true;
    } else {
      local = project_local_logits(input);
      if (!local.is_contiguous()) {
        local = local.contiguous();
      }
    }
    if (do_prof) { prof_sync(); t1 = prof_us(); }

    const int64_t vocab_offset =
        (world > 1)
            ? static_cast<int64_t>(attention_group_->rank()) * local.size(1)
            : int64_t{0};
    torch::Tensor packed = kernel::musa::v13_local_penalty_topk_bf16(
        local,
        vocab_offset,
        k_pad,
        sampling_params.unique_token_ids,
        sampling_params.unique_token_counts,
        sampling_params.unique_token_ids_lens,
        sampling_params.frequency_penalties,
        sampling_params.presence_penalties,
        sampling_params.repetition_penalties,
        sampling_params.temperatures);
    if (do_prof) { prof_sync(); t2 = prof_us(); }

    torch::Tensor gathered;
    if (world == 1) {
      gathered = packed.view({1, M, k_pad, 2});
    } else {
      torch::Tensor packed_2d = packed.view({M, k_pad * 2});
      if (auto cag = xllm::musa_allgather_custom(attention_group_, packed_2d)) {
        gathered = cag->view({world, M, k_pad, 2});
      } else {
        gathered = attention_group_->allgather_base_sync(packed_2d)
                       .view({world, M, k_pad, 2});
      }
    }
    if (do_prof) { prof_sync(); t3 = prof_us(); }

    static const bool mk_fast_rng =
        util::get_bool_env("XLLM_DSV41_MK_FAST_RNG", true);
    static uint64_t mk_rng_seq = 0x517cc1b727220a95ULL;
    if (mk_fast_rng) {
      const uint64_t step_seed = ++mk_rng_seq;
      std::tie(out_next_tokens, out_sparse_ids, out_sparse_probs) =
          kernel::musa::v13_merge_topk_topp_sample(
              gathered,
              sampling_params.top_k,
              sampling_params.top_p,
              sampling_params.do_sample,
              torch::Tensor(),
              step_seed);
    } else {
      const torch::Tensor uniform_rand = torch::rand(
          {M},
          torch::TensorOptions().dtype(torch::kFloat32).device(input.device()));
      std::tie(out_next_tokens, out_sparse_ids, out_sparse_probs) =
          kernel::musa::v13_merge_topk_topp_sample(
              gathered,
              sampling_params.top_k,
              sampling_params.top_p,
              sampling_params.do_sample,
              uniform_rand);
    }
    if (do_prof) {
      prof_sync();
      t4 = prof_us();
      ++mk_topk_prof_cnt;
      LOG(INFO) << "V41_MK_PROF_TOPK_SAMPLE rows=" << M << " k_pad=" << k_pad
                << " reused=" << reused_logits
                << " lm_us=" << (t1 - t0)
                << " ltopk_us=" << (t2 - t1)
                << " ag_us=" << (t3 - t2)
                << " merge_us=" << (t4 - t3)
                << " sum_us=" << (t4 - t0);
    }
    LOG_FIRST_N(INFO, 4) << "V41_FAST_TOPK_SAMPLING_ACTIVE rows=" << M
                         << " max_k=" << max_top_k << " k_pad=" << k_pad
                         << " world=" << world << " reused=" << reused_logits;
    return true;
  }

  torch::Tensor project_local_logits(const torch::Tensor& input) const {
    const DeepseekV41ProfileRange range("V41/local_logits_head");
    static const bool w6l_wmma_tgt_head =
        util::get_bool_env("XLLM_DSV41_W6L_WMMA_LM_HEAD", false);
    static const int64_t w9o_tgt_pad16_max_m =
        util::get_int_env("XLLM_DSV41_W9O_TGT_LMHEAD_PAD16_MAX_M", 16);
    const bool use_w6l_wmma_tgt =
        w6l_wmma_tgt_head && input.size(0) > 0 && input.size(0) <= 24 &&
        input.scalar_type() == torch::kBFloat16 &&
        head_.scalar_type() == torch::kBFloat16 &&
        (head_.size(0) % 16) == 0 && (head_.size(1) % 32) == 0;
    if (use_w6l_wmma_tgt) {
      return kernel::musa::v13_w5u_wmma_bf16_gemm(input, head_, 0);
    }
    if (w9o_tgt_pad16_max_m > 0 && input.size(0) > 0 &&
        input.size(0) <= w9o_tgt_pad16_max_m &&
        (input.size(0) % 16) != 0) {
      const int64_t m_orig = input.size(0);
      const int64_t m_pad = (m_orig + 15) & ~int64_t{15};
      torch::Tensor in_pad = torch::zeros({m_pad, input.size(1)}, input.options());
      in_pad.narrow(0, 0, m_orig).copy_(input);
      return torch::linear(in_pad, head_).narrow(0, 0, m_orig);
    }
    return torch::linear(input, head_);
  }

  torch::Tensor greedy_tokens_from_local_logits(
      const torch::Tensor& local,
      const torch::Tensor& skip_flag = torch::Tensor()) const {
    const DeepseekV41ProfileRange range("V41/greedy_tokens_local");
    const int64_t M = local.size(0);
    if (M == 0) {
      return torch::empty({0}, local.options().dtype(torch::kInt64));
    }
    if (attention_group_ == nullptr || attention_group_->world_size() <= 1) {
      return local.argmax(-1).to(torch::kInt64);
    }
    const int64_t vocab_offset =
        static_cast<int64_t>(attention_group_->rank()) * local.size(1);
    torch::Tensor packed =
        kernel::musa::v13_local_argmax_pack_bf16(local, vocab_offset, skip_flag);
    torch::Tensor tokens_2d = torch::empty(
        {M, 1}, local.options().dtype(torch::kInt64));
    torch::Tensor empty_prev = tokens_2d.view({-1}).narrow(0, 0, 0);
    if (M <= 1024 && xllm::musa_allgather_argmax_custom(
                         attention_group_, packed, empty_prev, tokens_2d, 0, skip_flag)) {
      LOG_FIRST_N(INFO, 2) << "V41_W5I_TARGET_GREEDY_LOCAL_HEAD_ACTIVE rows=" << M
                           << " backend=1barrier_ag_argmax";
      return tokens_2d.view({M});
    }
    const int64_t world = attention_group_->world_size();
    torch::Tensor gathered;
    if (auto cag = xllm::musa_allgather_custom(attention_group_, packed)) {
      gathered = cag->view({world, M, 4});
    } else {
      gathered = attention_group_->allgather_base_sync(packed).view({world, M, 4});
    }
    torch::Tensor dummy_prev = torch::empty({M}, local.options().dtype(torch::kInt64));
    kernel::musa::v13_dspark_reduce_tp_argmax_packed(gathered, dummy_prev, tokens_2d, 0);
    LOG_FIRST_N(INFO, 2) << "V41_W5I_TARGET_GREEDY_LOCAL_HEAD_ACTIVE rows=" << M
                         << " backend=ag_fallback";
    return tokens_2d.view({M});
  }

  std::pair<torch::Tensor, torch::Tensor> project_greedy_tokens_with_logits(
      const torch::Tensor& input,
      const torch::Tensor& skip_flag = torch::Tensor()) const {
    torch::Tensor local = project_local_logits(input);
    torch::Tensor tokens = greedy_tokens_from_local_logits(local, skip_flag);
    return {std::move(tokens), std::move(local)};
  }

  torch::Tensor project_greedy_tokens(const torch::Tensor& input) const {
    return greedy_tokens_from_local_logits(project_local_logits(input));
  }

 private:
  torch::Tensor repartition_tail_metadata(const torch::Tensor& rows,
                                          int64_t original_rows,
                                          int64_t pad_tail = 0) const {
    CHECK_EQ(rows.dim(), 2);
    if (!prefill_query_partition_) {
      CHECK_EQ(rows.size(0), original_rows);
      return deepseek_v41_partition_prefill_tail(
          rows.narrow(0, 0, original_rows - pad_tail),
          replay_window_, /*rank=*/0, /*world=*/1);
    }
    CHECK(attention_group_ != nullptr);
    const int64_t world = attention_group_->world_size();
    const int64_t owner = world - 1;
    // Fast path: when rows is already partitioned across world and rank owner
    // holds all replay_window_ real tail rows, broadcast ONLY [replay_window_, cols]
    // instead of allgathering all 32K rows! (-4.85ms on 32K)
    if (rows.size(0) * world == original_rows &&
        rows.size(0) - pad_tail >= replay_window_) {
      const DeepseekV41ProfileRange range("V41/CED/metadata_redistribution");
      torch::Tensor tail_bytes;
      if (attention_group_->rank() == owner) {
        const int64_t start = rows.size(0) - pad_tail - replay_window_;
        tail_bytes = deepseek_v41_tail_collective_input(
            rows.narrow(0, start, replay_window_).contiguous());
      } else {
        tail_bytes = torch::empty(
            {replay_window_, rows.size(1) * rows.element_size()},
            rows.options().dtype(torch::kUInt8));
      }
      attention_group_->broadcast(tail_bytes, owner);
      const torch::Tensor tail =
          tail_bytes.view(rows.scalar_type())
              .reshape({replay_window_, rows.size(1)});
      if (!replicated_attention_) {
        return tail;
      }
      return deepseek_v41_partition_prefill_tail(
          tail, replay_window_, attention_group_->rank(), world);
    }
    if (!replicated_attention_) {
      if (rows.size(0) == original_rows) {
        return deepseek_v41_partition_prefill_tail(
            rows.narrow(0, 0, original_rows - pad_tail),
            replay_window_, /*rank=*/0, /*world=*/1);
      }
      CHECK_EQ(rows.size(0) * world, original_rows);
      const DeepseekV41ProfileRange range("V41/CED/metadata_redistribution");
      const torch::Tensor full =
          attention_group_
              ->allgather_base_sync(deepseek_v41_tail_collective_input(rows))
              .view(rows.scalar_type())
              .reshape({original_rows, rows.size(1)})
              .narrow(0, 0, original_rows - pad_tail);
      return deepseek_v41_partition_prefill_tail(
          full, replay_window_, /*rank=*/0, /*world=*/1);
    }
    if (rows.size(0) == original_rows) {
      return deepseek_v41_partition_prefill_tail(
          rows.narrow(0, 0, original_rows - pad_tail),
          replay_window_, attention_group_->rank(), world);
    }
    CHECK_EQ(rows.size(0) * world, original_rows);
    const DeepseekV41ProfileRange range("V41/CED/metadata_redistribution");
    const torch::Tensor full =
        attention_group_
            ->allgather_base_sync(deepseek_v41_tail_collective_input(rows))
            .view(rows.scalar_type())
            .reshape({original_rows, rows.size(1)})
            .narrow(0, 0, original_rows - pad_tail);
    return deepseek_v41_partition_prefill_tail(
        full, replay_window_, attention_group_->rank(), world);
  }

  torch::Tensor embedding_;
  torch::Tensor norm_;
  torch::Tensor head_;
  torch::Tensor plain_rope_;
  torch::Tensor compressed_rope_;
  double norm_epsilon_;
  bool owner_attention_ = false;
  bool gather_bf16_bits_ = false;
  bool bounded_replay_ = false;
  bool prefill_query_partition_ = false;
  bool replicated_attention_ = false;
  bool prefill_residual_partition_ = false;
  bool ced_tail_source_kv_ = true;
  int64_t replay_window_ = 0;
  int64_t late_layer_start_ = 0;
  int64_t last_output_row_offset_ = 0;
  std::vector<std::unique_ptr<DeepseekV41Decoder>> layers_;
  std::vector<bool> compressed_layers_;
  std::vector<int64_t> source_ratios_;
  struct LatePrefillGraphEntry {
    torch::Tensor hidden;
    torch::Tensor pre_mix;
    torch::Tensor positions;
    torch::Tensor ids;
    torch::Tensor swa_table;
    torch::Tensor ratio1_table;
    std::optional<torch::Tensor> candidates;
    torch::Tensor topk;
    torch::Tensor out_norm;
    std::vector<int32_t> aux_layer_ids;
    std::vector<torch::Tensor> out_aux;
    std::unique_ptr<MusaGraphHandle> graph;
  };
  using LateGraphKey = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>;

  torch::Tensor run_late_prefill_graph_128(
      const torch::Tensor& hidden_in,
      const torch::Tensor& pre_mix_in,
      const torch::Tensor& positions_in,
      const torch::Tensor& ids_in,
      const std::vector<DeepseekV41AttentionCache>& caches,
      const torch::Tensor& swa_table_in,
      const torch::Tensor& ratio1_table_in,
      int64_t context_length,
      int64_t capacity,
      const DeepseekV41AttentionRuntime& src_shared,
      AuxHiddenCapture* auxiliary) {
    const int64_t has_aux = (auxiliary != nullptr) ? 1 : 0;
    const int64_t cand_rows =
        (src_shared.candidates.has_value() && src_shared.candidates->defined())
            ? src_shared.candidates->size(0)
            : 0;
    const int64_t cand_cols =
        (src_shared.candidates.has_value() && src_shared.candidates->defined())
            ? src_shared.candidates->size(1)
            : 0;
    const int64_t topk_rows = src_shared.topk.defined() ? src_shared.topk.size(0) : 0;
    const int64_t topk_cols = src_shared.topk.defined() ? src_shared.topk.size(1) : 0;
    const int64_t committed_cap =
        (src_shared.ratio > 0) ? (capacity / src_shared.ratio) : capacity;
    const LateGraphKey key{capacity, has_aux, cand_rows, topk_rows, topk_cols};
    std::lock_guard<std::mutex> glock(late_graph_mutex_);
    auto it = late_graphs_.find(key);
    if (it == late_graphs_.end()) {
      auto e = std::make_unique<LatePrefillGraphEntry>();
      e->hidden = torch::empty_like(hidden_in).contiguous();
      e->pre_mix = torch::empty_like(pre_mix_in).contiguous();
      e->positions = torch::empty_like(positions_in).contiguous();
      e->ids = torch::empty_like(ids_in).contiguous();
      const int64_t swa_blk = caches[late_layer_start_].swa.size(1);
      const int64_t swa_cols = (std::max<int64_t>(capacity, 512) + swa_blk - 1) / swa_blk;
      e->swa_table = torch::full({1, swa_cols}, -1, swa_table_in.options());
      if (ratio1_table_in.defined()) {
        int64_t r1_blk = 128;
        if (src_shared.key.defined() && src_shared.key.dim() == 3) {
          r1_blk = src_shared.key.size(1);
        }
        const int64_t r1_cols = (capacity + r1_blk - 1) / r1_blk;
        e->ratio1_table = torch::full({1, r1_cols}, -1, ratio1_table_in.options());
      }
      if (cand_rows > 0 && cand_cols > 0) {
        e->candidates = torch::zeros(
            {cand_rows, committed_cap}, src_shared.candidates->options());
      }
      if (topk_cols > 0) {
        e->topk = torch::empty_like(src_shared.topk).contiguous();
      }
      if (auxiliary != nullptr) {
        for (size_t idx = static_cast<size_t>(late_layer_start_); idx < layers_.size(); ++idx) {
          if (auxiliary->should_capture(static_cast<int32_t>(idx))) {
            e->aux_layer_ids.push_back(static_cast<int32_t>(idx));
            e->out_aux.push_back(
                torch::empty({128, hidden_in.size(2)}, hidden_in.options()));
          }
        }
      }
      e->out_norm = torch::empty({128, norm_.numel()}, hidden_in.options());
      it = late_graphs_.emplace(key, std::move(e)).first;
    }
    LatePrefillGraphEntry& entry = *it->second;
    // Update static inputs (zero-sync GPU copies)
    entry.hidden.copy_(hidden_in);
    entry.pre_mix.copy_(pre_mix_in);
    entry.positions.copy_(positions_in);
    entry.ids.copy_(ids_in);
    deepseek_v41_copy_graph_ring_table(entry.swa_table, swa_table_in);
    if (entry.ratio1_table.defined()) {
      const int64_t cnt = std::min(entry.ratio1_table.size(1), ratio1_table_in.size(1));
      entry.ratio1_table.fill_(-1);
      entry.ratio1_table.narrow(1, 0, cnt).copy_(ratio1_table_in.narrow(1, 0, cnt));
    }
    if (entry.candidates.has_value() && cand_cols > 0) {
      entry.candidates->zero_();
      const int64_t copy_c = std::min(entry.candidates->size(1), cand_cols);
      entry.candidates->narrow(1, 0, copy_c)
          .copy_(src_shared.candidates->narrow(1, 0, copy_c));
    }
    if (entry.topk.defined()) {
      entry.topk.copy_(src_shared.topk);
    }

    auto run_body = [&]() -> torch::Tensor {
      torch::Tensor h = entry.hidden;
      torch::Tensor pm = entry.pre_mix;
      DeepseekV41AttentionRuntime sh;
      sh.late_graph_capacity = capacity;
      sh.swa_replay_start = context_length - 128;
      sh.source_layer = src_shared.source_layer;
      sh.ratio = src_shared.ratio;
      sh.key = src_shared.key;
      sh.key_table = entry.ratio1_table;
      sh.index = src_shared.index;
      sh.index_table = entry.ratio1_table;
      sh.source_kv_layer = src_shared.source_kv_layer;
      sh.topk_layer = src_shared.topk_layer;
      if (entry.topk.defined()) {
        sh.topk = entry.topk;
      }
      sh.candidates_layer = src_shared.candidates_layer;
      sh.candidates_tp_sharded = src_shared.candidates_tp_sharded;
      if (entry.candidates.has_value()) {
        sh.candidates = entry.candidates;
      }
      std::optional<torch::Tensor> carried_norm;
      DeepseekV41Decoder::CarriedMhcMeta carried_meta;
      size_t aux_cursor = 0;
      static const bool mk_deep_prof_late =
          util::get_bool_env("XLLM_V41_MK_DEEP_PROF", false);
      musaStreamCaptureStatus late_cap_st = musaStreamCaptureStatusNone;
      const auto late_cur_s = c10::musa::getCurrentMUSAStream(entry.hidden.get_device());
      const bool late_do_prof = mk_deep_prof_late &&
          (attention_group_ == nullptr || attention_group_->rank() == 0) &&
          (musaStreamIsCapturing(late_cur_s.stream(), &late_cap_st) == musaSuccess &&
           late_cap_st == musaStreamCaptureStatusNone);
      static int late_prof_runs = 0;
      const bool late_prof_this = late_do_prof && (late_prof_runs < 2);
      if (late_prof_this) ++late_prof_runs;
      for (size_t idx = static_cast<size_t>(late_layer_start_); idx < layers_.size(); ++idx) {
        double late_t0 = 0.0;
        if (late_prof_this && (idx == 21 || idx == 22 || idx == 24 || idx == 39)) {
          late_cur_s.synchronize();
          late_t0 = std::chrono::duration<double, std::micro>(
              std::chrono::steady_clock::now().time_since_epoch()).count();
        }
        if (aux_cursor < entry.aux_layer_ids.size() &&
            entry.aux_layer_ids[aux_cursor] == static_cast<int32_t>(idx)) {
          entry.out_aux[aux_cursor].copy_(h.mean(1));
          aux_cursor++;
        }
        const torch::Tensor* next_norm_ptr = nullptr;
        const DeepseekV41HyperConnection* next_hc_ptr = nullptr;
        torch::Tensor next_norm_buf;
        DeepseekV41Decoder::CarriedMhcMeta next_meta_buf;
        if (idx + 1 < layers_.size()) {
          if (!layers_[idx + 1]->has_engram()) {
            next_norm_ptr = &layers_[idx + 1]->input_norm_weight();
            next_hc_ptr = &layers_[idx + 1]->attention_hc();
          }
        } else {
          next_norm_ptr = &norm_;
        }
        static const bool mk_late_l39_last1 =
            util::get_bool_env("XLLM_DSV41_MK_LATE_L39_LAST1", true);
        const bool is_last_layer = (idx + 1 == layers_.size());
        std::tie(h, pm) = layers_[idx]->forward(
            h, pm, entry.positions,
            compressed_layers_[idx] ? compressed_rope_ : plain_rope_,
            caches[idx], entry.swa_table, entry.ratio1_table, entry.ratio1_table,
            context_length, sh, entry.ids, std::nullopt, std::nullopt,
            carried_norm,
            next_norm_ptr, next_norm_ptr ? &next_norm_buf : nullptr,
            carried_meta.defined() ? &carried_meta : nullptr,
            next_hc_ptr, next_hc_ptr ? &next_meta_buf : nullptr,
            /*on_kv_ready=*/{},
            /*last_row_only=*/is_last_layer && mk_late_l39_last1);
        if (next_norm_buf.defined()) {
          carried_norm = std::move(next_norm_buf);
        } else {
          carried_norm.reset();
        }
        carried_meta = std::move(next_meta_buf);
        if (late_prof_this && (idx == 21 || idx == 22 || idx == 24 || idx == 39)) {
          late_cur_s.synchronize();
          const double late_t1 = std::chrono::duration<double, std::micro>(
              std::chrono::steady_clock::now().time_since_epoch()).count();
          LOG(INFO) << "V41_MK_PROF_LATE128 layer=" << idx
                    << " cap=" << capacity << " layer_us=" << (late_t1 - late_t0);
        }
      }
      if (carried_norm.has_value() && carried_norm->defined()) {
        return carried_norm.value();
      }
      const torch::Tensor merged = kernel::musa::deepseek_v4_hc_pre_combine(
          h.contiguous(), pm.contiguous());
      return deepseek_v41_rms_norm(merged, norm_, norm_epsilon_);
    };

    if (!entry.graph) {
      const int32_t dev_idx = entry.hidden.get_device();
      std::unique_lock<std::shared_mutex> cap_lock(
          cuda::DeviceCaptureLock::get_instance().get_write_lock(dev_idx));
      const auto orig_stream = c10::musa::getCurrentMUSAStream(dev_idx);
      if (!late_capture_stream_.has_value()) {
        late_capture_stream_ = shared_dsv41_graph_capture_stream(dev_idx);
      }
      const auto& cap_stream = late_capture_stream_.value();
      orig_stream.synchronize();
      cap_stream.synchronize();
      c10::musa::MUSACachingAllocator::emptyCache();
      auto make_swa_ckpt = [&]() {
        auto ckpt = std::make_unique<DeepseekV41StateCheckpoint>(32 * 1024 * 1024);
        const int64_t pos0 = context_length - 128;
        for (size_t idx = static_cast<size_t>(late_layer_start_); idx < layers_.size(); ++idx) {
          ckpt->add_paged(caches[idx].swa, entry.swa_table, pos0, 128, /*ring=*/true);
        }
        return ckpt;
      };
      {
        c10::StreamGuard guard(cap_stream.unwrap());
        for (int w = 0; w < 2; ++w) {
          auto ckpt = make_swa_ckpt();
          (void)run_body();
          ckpt->restore();
          cap_stream.synchronize();
        }
        auto ckpt = make_swa_ckpt();
        cap_stream.synchronize();
        if (!late_graph_pool_.has_value()) {
          late_graph_pool_ = shared_dsv41_graph_pool_handle(dev_idx);
        }
        auto g = std::make_unique<MusaGraphHandle>();
        g->capture_begin(late_graph_pool_.value(), musaStreamCaptureModeThreadLocal);
        {
          torch::Tensor cap_out = run_body();
          if (cap_out.size(0) == 1 && entry.out_norm.size(0) > 1) {
            entry.out_norm.narrow(0, entry.out_norm.size(0) - 1, 1).copy_(cap_out);
          } else {
            entry.out_norm.copy_(cap_out);
          }
        }
        g->capture_end();
        cap_stream.synchronize();
        finalize_musa_custom_allreduce_graphs();
        entry.graph = std::move(g);
        ckpt->restore();
        cap_stream.synchronize();
      }
      LOG(INFO) << "V41_MK_LATE_PREFILL_GRAPH_CAPTURED cap=" << capacity
                << " has_aux=" << has_aux << " cand_cols=" << cand_cols
                << " topk_rows=" << topk_rows << " topk_cols=" << topk_cols;
    }
    entry.graph->replay();
    if (auxiliary != nullptr) {
      for (size_t i = 0; i < entry.aux_layer_ids.size(); ++i) {
        auxiliary->capture_layer(
            entry.aux_layer_ids[i], entry.out_aux[i].clone(), std::nullopt);
      }
    }
    return entry.out_norm.clone();
  }

 public:
  void precapture_late_prefill_128(
      const std::vector<DeepseekV41AttentionCache>& caches,
      int64_t capacity,
      AuxHiddenCapture* auxiliary) {
    static const bool mk_late_pf_graph_en =
        util::get_bool_env("XLLM_DSV41_MK_LATE_PREFILL_GRAPH", true) &&
        !util::get_bool_env("XLLM_DSV41_W4_LATE19_GRAPH", false);
    if (!mk_late_pf_graph_en || attention_group_ == nullptr ||
        attention_group_->world_size() != 8 || owner_attention_ ||
        replay_window_ != 128 || late_layer_start_ <= 0 ||
        static_cast<size_t>(late_layer_start_) >= layers_.size() ||
        caches.size() < layers_.size()) {
      return;
    }
    const int64_t src_layer = late_layer_start_ - 1;
    if (!caches[src_layer].key.defined() || !caches[src_layer].index.defined()) {
      return;
    }
    const auto dev = norm_.device();
    const auto bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(dev);
    const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    const auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    const auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(dev);
    const int64_t hidden_dim = norm_.numel();
    const int64_t ctx_len = std::max<int64_t>(capacity, 128);
    torch::Tensor hidden_in = torch::zeros({128, 4, hidden_dim}, bf16_opts);
    torch::Tensor pre_mix_in = torch::full({128, 4}, 0.25f, f32_opts);
    torch::Tensor positions_in = torch::arange(ctx_len - 128, ctx_len, i64_opts);
    torch::Tensor ids_in = torch::zeros({128}, i64_opts);
    const int64_t swa_blk = caches[late_layer_start_].swa.size(1);
    const int64_t swa_cols = std::max<int64_t>(1, (std::max<int64_t>(capacity, 512) + swa_blk - 1) / swa_blk);
    torch::Tensor swa_table = torch::zeros({1, swa_cols}, i32_opts);
    const int64_t r1_blk = caches[src_layer].key.dim() == 3 ? caches[src_layer].key.size(1) : 128;
    const int64_t r1_cols = std::max<int64_t>(1, (capacity + r1_blk - 1) / r1_blk);
    torch::Tensor ratio1_table = torch::zeros({1, r1_cols}, i32_opts);
    DeepseekV41AttentionRuntime src_shared;
    src_shared.source_layer = src_layer;
    src_shared.source_kv_layer = src_layer;
    src_shared.ratio = 1;
    src_shared.key = caches[src_layer].key;
    src_shared.key_table = ratio1_table;
    src_shared.index = caches[src_layer].index;
    src_shared.index_table = ratio1_table;
    const bool tp8_idx_prec =
        util::get_bool_env("XLLM_DSV41_W6C_PREFILL_TP8_INDEXER", true);
    const int64_t prec_topk_rows = tp8_idx_prec ? int64_t{16} : int64_t{128};
    src_shared.topk_layer = src_layer;
    src_shared.topk = torch::zeros({prec_topk_rows, 512}, i32_opts);
    if (capacity > 16384) {
      src_shared.candidates_layer = src_layer;
      src_shared.candidates_tp_sharded = tp8_idx_prec;
      src_shared.candidates = torch::ones(
          {prec_topk_rows, capacity},
          torch::TensorOptions().dtype(torch::kBool).device(dev));
    }
    auto ckpt = std::make_unique<DeepseekV41StateCheckpoint>(32 * 1024 * 1024);
    const int64_t pos0 = ctx_len - 128;
    for (size_t idx = static_cast<size_t>(late_layer_start_); idx < layers_.size(); ++idx) {
      ckpt->add_paged(caches[idx].swa, swa_table, pos0, 128, /*ring=*/true);
    }
    (void)run_late_prefill_graph_128(
        hidden_in, pre_mix_in, positions_in, ids_in,
        caches, swa_table, ratio1_table, ctx_len, capacity, src_shared, auxiliary);
    ckpt->restore();
    c10::musa::getCurrentMUSAStream(dev.index()).synchronize();
  }

 private:
  mutable std::mutex late_graph_mutex_;
  std::map<LateGraphKey, std::unique_ptr<LatePrefillGraphEntry>> late_graphs_;
  std::optional<c10::musa::MUSAStream> late_capture_stream_;
  std::optional<at::musa::MempoolId_t> late_graph_pool_;
  ProcessGroup* attention_group_;
};

}  // namespace xllm::layer
