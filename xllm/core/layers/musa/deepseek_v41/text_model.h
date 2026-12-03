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
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "core/framework/model/aux_hidden_capture.h"
#include "core/framework/parallel_state/parallel_state.h"
#include "core/layers/musa/deepseek_v41/decoder.h"
#include "core/layers/musa/deepseek_v41/gather_bits.h"
#include "core/layers/musa/deepseek_v41/prefill_tail.h"
#include "core/layers/musa/deepseek_v41/profile_range.h"
#include "core/util/env_var.h"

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
    prefill_residual_partition_ = prefill_residual_partition;
    CHECK(!prefill_residual_partition_ ||
          (bounded_replay_ && prefill_query_partition_ &&
           replicated_attention && !owner_attention_ && attention_group_ &&
           attention_group_ == expert_group &&
           attention_group_->world_size() == 8));
    replay_window_ = configs[0].attention.window;
    int64_t last_source_layer = -1;
    for (const auto& config : configs) {
      last_source_layer =
          std::max(last_source_layer, config.attention.source_layer);
    }
    // Round 27 (port of sglang #42901): the late tail starts AT the last
    // kv_source layer. Its compressed KV is written for every row first
    // (write_tail_source_kv); the layer's own indexer/attention/MoE then
    // run over the tail rows only, with the same truncated window floor as
    // the layers after it. XLLM_DSV41_CED_TAIL_SOURCE_KV=0 restores the
    // legacy tail start at last_source_layer + 1 with full-row compute on
    // the source layer.
    ced_tail_source_kv_ =
        util::get_bool_env("XLLM_DSV41_CED_TAIL_SOURCE_KV", true);
    late_layer_start_ =
        ced_tail_source_kv_ ? last_source_layer : last_source_layer + 1;
    if (bounded_replay_) {
      CHECK_GT(replay_window_, 1);
      CHECK_GT(late_layer_start_, 0);
      CHECK_LT(late_layer_start_, configs.size());
      if (ced_tail_source_kv_) {
        CHECK_GE(last_source_layer, 0);
        const auto& source = configs[static_cast<size_t>(last_source_layer)];
        CHECK(source.attention.mode == DeepseekV41AttentionMode::FULL)
            << "the late tail must start at a full kv_source layer";
        CHECK_EQ(source.attention.source_layer, last_source_layer);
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
      const std::optional<torch::Tensor>& engram_mask) {
    return forward_with_capture(input_ids,
                                positions,
                                caches,
                                swa_table,
                                ratio1_table,
                                ratio2_table,
                                context_length,
                                engram_rows,
                                engram_mask,
                                nullptr);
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
      bool cache_only = false) {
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
    if (decode_capacity == 0 && !owner_attention_ && !cache_only &&
        auxiliary != nullptr && bounded_replay_ &&
        !prepared_embedding.has_value() && world > 1 &&
        replay_window_ > 0 && replay_window_ % world == 0 &&
        input_ids.numel() % world != 0) {
      const int64_t total_n = input_ids.numel();
      const int64_t rem = total_n % world;
      const int64_t tail_n = replay_window_ + rem;
      const int64_t head_n = total_n - tail_n;
      if (head_n >= kDeepseekV41PrefillTileRows && head_n > replay_window_ &&
          head_n % world == 0) {
        const int64_t prior = context_length - total_n;
        auto slice_engram = [&](int64_t start, int64_t count) {
          std::vector<std::optional<torch::Tensor>> sliced(engram_rows.size());
          for (size_t i = 0; i < engram_rows.size(); ++i) {
            if (engram_rows[i].has_value()) {
              sliced[i] = engram_rows[i]->narrow(0, start, count);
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
                                   /*prepared_embedding=*/std::nullopt,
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
                                 /*prepared_embedding=*/std::nullopt,
                                 /*cache_only=*/false);
        CHECK_EQ(tail_out.size(0), replay_window_);
        last_output_row_offset_ = total_n - replay_window_;
        return tail_out;
      }
    }
    if (decode_capacity == 0 && !owner_attention_ && !cache_only &&
        auxiliary == nullptr && !prepared_embedding.has_value() && world > 1 &&
        input_ids.numel() > kDeepseekV41PrefillTileRows &&
        input_ids.numel() % world != 0) {
      const int64_t aligned = (input_ids.numel() / world) * world;
      const int64_t rem = input_ids.numel() - aligned;
      const int64_t prior = context_length - input_ids.numel();
      auto slice_engram = [&](int64_t start, int64_t count) {
        std::vector<std::optional<torch::Tensor>> sliced(engram_rows.size());
        for (size_t i = 0; i < engram_rows.size(); ++i) {
          if (engram_rows[i].has_value()) {
            sliced[i] = engram_rows[i]->narrow(0, start, count);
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
          /*decode_capacity=*/0);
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
          /*decode_capacity=*/0);
      CHECK_EQ(last_output_row_offset_, 0);
      last_output_row_offset_ = head_offset;
      return torch::cat({head_out, tail_out}, 0);
    }
    if (prepared_embedding.has_value()) {
      CHECK(owner_attention_);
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
      }
      return torch::zeros({rows, norm_.numel()}, embedding_.options());
    }
    torch::DeviceGuard guard(embedding_.device());
    torch::Tensor hidden = prepared_embedding.has_value()
                               ? prepared_embedding.value()
                               : prepare_embeddings(input_ids);
    // The final rank must own all rows needed when entering bounded replay.
    const bool partition_early =
        prefill_residual_partition_ && decode_capacity == 0 &&
        input_ids.numel() % attention_group_->world_size() == 0 &&
        input_ids.numel() / attention_group_->world_size() >= replay_window_;
    if (partition_early) {
      const int64_t rows = input_ids.numel() / attention_group_->world_size();
      hidden = hidden.narrow(0, attention_group_->rank() * rows, rows);
    }
    hidden = hidden.unsqueeze(1).expand({-1, 4, -1}).contiguous();
    torch::Tensor pre_mix = torch::zeros(
        {hidden.size(0), 4}, hidden.options().dtype(torch::kFloat32));
    pre_mix.select(1, 0).fill_(1.0);
    DeepseekV41AttentionRuntime shared;
    shared.decode_capacity = decode_capacity;
    CHECK(decode_capacity == 0 ||
          (input_ids.numel() <= 6 && decode_capacity >= context_length));
    last_output_row_offset_ = 0;
    torch::Tensor active_ids = input_ids;
    torch::Tensor active_positions = positions;
    std::optional<torch::Tensor> active_engram_mask = engram_mask;
    const bool diagnostic_progress =
        std::getenv("XLLM_DSV41_DIAGNOSTIC_PROGRESS") != nullptr &&
        input_ids.numel() > 1;
    for (size_t index = 0; index < layers_.size(); ++index) {
      if (bounded_replay_ && index == static_cast<size_t>(late_layer_start_) &&
          input_ids.size(0) > replay_window_) {
        if (ced_tail_source_kv_) {
          // Round 27 (port of sglang #42901): write the source layer's
          // compressed KV for every row before the tail switch; the layer's
          // own pass below then runs over the tail rows only and skips its
          // compressor. Cache-only chunks keep only this write.
          const torch::Tensor& source_table =
              source_ratios_[index] == 1 ? ratio1_table : ratio2_table;
          layers_[index]->write_tail_source_kv(
              hidden,
              pre_mix,
              positions,
              compressed_layers_[index] ? compressed_rope_ : plain_rope_,
              caches[index],
              swa_table,
              source_table,
              source_table,
              context_length,
              shared,
              engram_rows[index],
              engram_mask,
              partition_early);
        }
        if (cache_only) {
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
        last_output_row_offset_ = input_ids.size(0) - replay_window_;
        if (partition_early) {
          const DeepseekV41ProfileRange range(
              "V41/CED/residual_tail_broadcast");
          const int64_t owner = attention_group_->world_size() - 1;
          if (attention_group_->rank() == owner) {
            const int64_t start = hidden.size(0) - replay_window_;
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
          hidden = hidden.narrow(0, last_output_row_offset_, replay_window_);
          pre_mix = pre_mix.narrow(0, last_output_row_offset_, replay_window_);
        }
        active_ids =
            input_ids.narrow(0, last_output_row_offset_, replay_window_);
        active_positions =
            positions.narrow(0, last_output_row_offset_, replay_window_);
        shared.swa_replay_start = context_length - replay_window_;
        if (!ced_tail_source_kv_) {
          // Legacy path: the source layer already ran full-row above and its
          // indexer metadata needs the tail gather. With the tail write, the
          // source layer's indexer runs inside the tail and its output is
          // already tail-aligned.
          if (shared.topk.defined()) {
            shared.topk =
                repartition_tail_metadata(shared.topk, input_ids.size(0));
          }
          if (shared.candidates.has_value()) {
            shared.candidates = repartition_tail_metadata(
                shared.candidates.value(), input_ids.size(0));
          }
        }
        if (active_engram_mask.has_value()) {
          active_engram_mask = active_engram_mask->narrow(
              0, last_output_row_offset_, replay_window_);
        }
      }
      std::optional<torch::Tensor> active_engram = engram_rows[index];
      if (last_output_row_offset_ > 0 && active_engram.has_value()) {
        active_engram =
            active_engram->narrow(0, last_output_row_offset_, replay_window_);
      }

      if (diagnostic_progress) {
        LOG(INFO) << "V41_DIAGNOSTIC layer begin index=" << index
                  << " q=" << hidden.size(0) << " kv=" << context_length;
      }
      const DeepseekV41ProfileRange layer_range("V41/layer",
                                                static_cast<int64_t>(index));
      const torch::Tensor& table =
          source_ratios_[index] == 1 ? ratio1_table : ratio2_table;
      if (partition_early && index < static_cast<size_t>(late_layer_start_)) {
        CHECK(auxiliary == nullptr ||
              !auxiliary->should_capture(static_cast<int32_t>(index)));
        std::tie(hidden, pre_mix) = layers_[index]->forward_partitioned_prefill(
            hidden,
            pre_mix,
            positions,
            compressed_layers_[index] ? compressed_rope_ : plain_rope_,
            caches[index],
            swa_table,
            table,
            table,
            context_length,
            shared,
            input_ids,
            active_engram,
            active_engram_mask);
      } else {
        if (auxiliary != nullptr &&
            auxiliary->should_capture(static_cast<int32_t>(index))) {
          // V4.1 names the residual ENTERING the layer, unlike V4 post-layer
          // ids.
          auxiliary->capture_layer(
              static_cast<int32_t>(index), hidden.mean(1), std::nullopt);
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
            active_engram_mask);
      }
      if (diagnostic_progress) {
        LOG(INFO) << "V41_DIAGNOSTIC layer enqueued index=" << index
                  << " q=" << hidden.size(0) << " kv=" << context_length;
      }
    }
    const torch::Tensor merged = kernel::musa::deepseek_v4_hc_pre_combine(
        hidden.contiguous(), pre_mix.contiguous());
    return deepseek_v41_rms_norm(merged, norm_, norm_epsilon_);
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
      int64_t decode_capacity = 0) {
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
    CHECK_LE(per_req_q, 6);
    CHECK_EQ(num_reqs * per_req_q, input_ids.size(0));
    torch::DeviceGuard guard(embedding_.device());
    torch::Tensor hidden =
        torch::embedding(embedding_, input_ids.to(torch::kInt64));
    hidden = deepseek_v41_gather_bf16_bits(
        hidden, attention_group_, gather_bf16_bits_);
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
    for (size_t index = 0; index < layers_.size(); ++index) {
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
          engram_mask);
      if (diagnostic_progress) {
        LOG(INFO) << "V41_DIAGNOSTIC layer enqueued index=" << index
                  << " q=" << input_ids.numel() << " kv=" << context_lengths[0];
      }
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

 private:
  torch::Tensor repartition_tail_metadata(const torch::Tensor& rows,
                                          int64_t original_rows) const {
    CHECK_EQ(rows.dim(), 2);
    if (!prefill_query_partition_) {
      CHECK_EQ(rows.size(0), original_rows);
      return deepseek_v41_partition_prefill_tail(
          rows, replay_window_, /*rank=*/0, /*world=*/1);
    }
    CHECK(attention_group_ != nullptr);
    const int64_t world = attention_group_->world_size();
    if (rows.size(0) == original_rows) {
      // Non-multiple-of-world prefill kept full rows in early layers;
      // late layers operate on replay_window_ (multiple of world).
      return deepseek_v41_partition_prefill_tail(
          rows, replay_window_, attention_group_->rank(), world);
    }
    CHECK_EQ(rows.size(0) * world, original_rows);
    const DeepseekV41ProfileRange range("V41/CED/metadata_redistribution");
    const torch::Tensor full =
        attention_group_
            ->allgather_base_sync(deepseek_v41_tail_collective_input(rows))
            .view(rows.scalar_type())
            .reshape({original_rows, rows.size(1)});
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
  bool prefill_residual_partition_ = false;
  bool ced_tail_source_kv_ = true;
  int64_t replay_window_ = 0;
  int64_t late_layer_start_ = 0;
  int64_t last_output_row_offset_ = 0;
  std::vector<std::unique_ptr<DeepseekV41Decoder>> layers_;
  std::vector<bool> compressed_layers_;
  std::vector<int64_t> source_ratios_;
  ProcessGroup* attention_group_;
};

}  // namespace xllm::layer
