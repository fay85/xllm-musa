/* Copyright 2026 The xLLM Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
==============================================================================*/
#pragma once
#include <glog/logging.h>
#include <torch/torch.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/framework/parallel_state/parallel_state.h"
#include "core/layers/musa/deepseek_v41/decoder.h"
#include "core/layers/musa/deepseek_v41/feed_forward.h"
#include "core/layers/musa/deepseek_v41/gather_bits.h"
#include <c10/core/StreamGuard.h>
#include <torch_musa/csrc/core/MUSACachingAllocator.h>
#include <map>
#include <shared_mutex>
#include "core/layers/musa/deepseek_v41/rms_norm.h"
#include "core/platform/cuda/device_capture_lock.h"
#include "core/layers/musa/deepseek_v41/graph_pool_shared.h"
#include "core/platform/musa/musa_graph_handle.h"
#include "core/util/env_var.h"
namespace xllm::layer {

// Native DSpark domain object. The CausalLM adapter owns checkpoint loading,
// proposal selection, target verification and accepted-length/cache rollback.
// This object never treats speculative query KV as accepted context.
class DeepseekV41DraftModel final {
 public:
  DeepseekV41DraftModel(std::vector<DeepseekV41DecoderConfig> configs,
                        std::vector<DeepseekV41DecoderWeights> weights,
                        torch::Tensor embedding,
                        torch::Tensor main_projection,
                        torch::Tensor main_norm,
                        torch::Tensor output_norm,
                        torch::Tensor head,
                        torch::Tensor rope,
                        ProcessGroup* attention_group = nullptr,
                        ProcessGroup* expert_group = nullptr,
                        bool gather_bf16_bits = false)
      : embedding_(std::move(embedding)),
        main_proj_shard_bf16_(
            (attention_group != nullptr && attention_group->world_size() == 8 &&
             main_projection.defined() && main_projection.dim() == 2 &&
             main_projection.scalar_type() == torch::kBFloat16 &&
             (main_projection.size(1) % 8) == 0)
                ? main_projection
                      .narrow(1, attention_group->rank() * (main_projection.size(1) / 8),
                              main_projection.size(1) / 8)
                      .contiguous()
                : torch::Tensor{}),
        main_projection_(std::move(main_projection),
                         /*original_fp8_activation=*/true),
        main_norm_(std::move(main_norm)),
        output_norm_(std::move(output_norm)),
        head_(std::move(head)),
        rope_(std::move(rope)),
        attention_group_(attention_group),
        gather_bf16_bits_(gather_bf16_bits) {
    CHECK_EQ(configs.size(), 3);
    CHECK_EQ(weights.size(), configs.size());
    CHECK(embedding_.defined() && main_norm_.defined() &&
          output_norm_.defined());
    CHECK(embedding_.device().type() == torch::kPrivateUse1);
    CHECK_EQ(embedding_.scalar_type(), torch::kBFloat16);
    CHECK_EQ(main_norm_.device(), embedding_.device());
    CHECK_EQ(output_norm_.device(), embedding_.device());
    CHECK_EQ(head_.device(), embedding_.device());
    CHECK_EQ(rope_.device(), embedding_.device());
    CHECK_EQ(embedding_.dim(), 2);
    CHECK_EQ(main_norm_.dim(), 1);
    CHECK_EQ(output_norm_.dim(), 1);
    CHECK_EQ(head_.dim(), 2);
    const int64_t world =
        attention_group_ == nullptr ? 1 : attention_group_->world_size();
    CHECK_EQ(embedding_.size(1) * world, main_norm_.numel());
    CHECK_EQ(output_norm_.numel(), main_norm_.numel());
    CHECK_EQ(head_.size(1), main_norm_.numel());
    CHECK_EQ(head_.size(0) * world, embedding_.size(0));
    epsilon_ = configs.front().attention.epsilon;
    static const bool mk_draft_fp8_head =
        util::get_bool_env("XLLM_DSV41_MK_DRAFT_FP8_HEAD", true);
    if (mk_draft_fp8_head && head_.scalar_type() == torch::kBFloat16 &&
        (head_.size(0) % 16) == 0 && (head_.size(1) % 16) == 0) {
      c10::DeviceGuard dg(head_.device());
      torch::Tensor wf = head_.to(torch::kFloat32);
      torch::Tensor sc =
          (std::get<0>(wf.abs().max(/*dim=*/1, /*keepdim=*/true)) / 448.0f)
              .clamp_min(1.0e-12f);
      torch::Tensor q =
          (wf / sc).clamp(-448.0f, 448.0f).to(torch::kFloat8_e4m3fn).contiguous();
      head_fp8_t_ = q.t();
      head_col_scale_ = sc.t().contiguous();
      head_fp8_ready_ = true;
      LOG_FIRST_N(INFO, 2) << "V41_MK_DRAFT_FP8_HEAD_READY N=" << head_.size(0)
                           << " K=" << head_.size(1);
    }
    // W6S-3: Pre-stack 3 draft layers' wkv [512, 5120] -> [1536, 5120] + kv_norm [3, 512]
    // for 1 batched GEMM + 1 fused 3-layer norm+rope+qdq+scatter kernel!
    if (weights.size() == 3 &&
        weights[0].attention.projection.size() >= 5 &&
        weights[1].attention.projection.size() >= 5 &&
        weights[2].attention.projection.size() >= 5 &&
        weights[0].attention.projection[3].size(0) == 512 &&
        weights[1].attention.projection[3].size(0) == 512 &&
        weights[2].attention.projection[3].size(0) == 512) {
      torch::Tensor w3 = torch::cat({
          weights[0].attention.projection[3],
          weights[1].attention.projection[3],
          weights[2].attention.projection[3]}, 0).contiguous();
      torch::Tensor s3;
      std::string prequant_dir;
      if (weights[0].attention.projection_fp8_scales.size() > 3 &&
          weights[0].attention.projection_fp8_scales[3].defined() &&
          weights[1].attention.projection_fp8_scales.size() > 3 &&
          weights[1].attention.projection_fp8_scales[3].defined() &&
          weights[2].attention.projection_fp8_scales.size() > 3 &&
          weights[2].attention.projection_fp8_scales[3].defined()) {
        s3 = torch::cat({
            weights[0].attention.projection_fp8_scales[3],
            weights[1].attention.projection_fp8_scales[3],
            weights[2].attention.projection_fp8_scales[3]}, 0).contiguous();
        prequant_dir = configs[0].attention.dense_prequant_directory;
      }
      kv3_projection_ = std::make_unique<DeepseekV41Dense>(
          std::move(w3),
          configs[0].attention.original_fp8_activation,
          /*verify_skinny_projection=*/false,
          std::move(s3),
          std::move(prequant_dir));
      kv3_norm_weights_ = torch::stack({
          weights[0].attention.projection[4],
          weights[1].attention.projection[4],
          weights[2].attention.projection[4]}, 0).contiguous();
      kv3_original_fp8_activation_ = configs[0].attention.original_fp8_activation;
    }
    layers_.reserve(configs.size());
    for (size_t index = 0; index < configs.size(); ++index) {
      CHECK_EQ(configs[index].attention.layer, static_cast<int64_t>(index));
      CHECK(configs[index].attention.mode == DeepseekV41AttentionMode::SWA);
      CHECK_EQ(configs[index].attention.ratio, 0);
      CHECK(!configs[index].decode_ffn_tail_graph);
      CHECK(weights[index].engram.empty());
      layers_.emplace_back(
          std::make_unique<DeepseekV41Decoder>(std::move(configs[index]),
                                               std::move(weights[index]),
                                               attention_group_,
                                               expert_group));
    }
  }

  torch::Tensor write_context_kv(
      const torch::Tensor& captured,
      const torch::Tensor& positions,
      const torch::Tensor& slots,
      const std::vector<torch::Tensor>& swa_caches,
      const std::function<bool(int64_t)>& on_layer_done = {}) {
    CHECK_EQ(captured.dim(), 2);
    // W6T3_ALLOW_LOCAL_CAPTURED: accept either full 3*H (15360) or pre-sliced TP8 local k_loc (1920)
    const bool pre_sliced_local =
        main_proj_shard_bf16_.defined() &&
        captured.size(1) == main_proj_shard_bf16_.size(1);
    CHECK(pre_sliced_local || captured.size(1) == 3 * main_norm_.numel());
    CHECK_EQ(captured.size(0), positions.numel());
    CHECK_EQ(captured.size(0), slots.numel());
    CHECK_EQ(swa_caches.size(), layers_.size());
    torch::DeviceGuard guard(embedding_.device());
    static const bool w6s_fast_wctx =
        util::get_bool_env("XLLM_DSV41_W6S_FAST_WCTX", false);
    static const bool w5t_tp8_wctx =
        util::get_bool_env("XLLM_DSV41_W5T_TP8_WCTX_PROJ", false);
    auto run_eager = [&](const torch::Tensor& cap_in,
                         const torch::Tensor& pos_in,
                         const torch::Tensor& sl_in,
                         const std::vector<torch::Tensor>& caches_in,
                         bool invoke_layer_done) {
      torch::Tensor proj_raw;
      const int64_t w7a_wctx_max =
          util::get_bool_env("XLLM_DSV41_W7A_UNLOCK_M96", false) ? 128 : 64;
      if (w5t_tp8_wctx && main_proj_shard_bf16_.defined() &&
          attention_group_ != nullptr && attention_group_->world_size() == 8 &&
          cap_in.scalar_type() == torch::kBFloat16 && cap_in.size(0) <= w7a_wctx_max) {
        const int64_t k_loc = main_proj_shard_bf16_.size(1);
        const torch::Tensor cap_loc =
            (cap_in.size(1) == k_loc && cap_in.is_contiguous())
                ? cap_in
                : cap_in.narrow(1, attention_group_->rank() * k_loc, k_loc).contiguous();
        static const bool w5u_wctx_wmma =
            util::get_bool_env("XLLM_DSV41_W5U_WMMA_WCTX_PROJ", false);
        torch::Tensor part = (w5u_wctx_wmma && cap_loc.size(0) <= (util::get_bool_env("XLLM_DSV41_W7A_UNLOCK_M96", false) ? 128 : 24) &&
                              (main_proj_shard_bf16_.size(0) % 16) == 0 &&
                              (main_proj_shard_bf16_.size(1) % 32) == 0)
            ? kernel::musa::v13_w5u_wmma_bf16_gemm(cap_loc, main_proj_shard_bf16_, 0).contiguous()
            : torch::linear(cap_loc, main_proj_shard_bf16_).contiguous();
        if (auto red = xllm::musa_allreduce_tp_custom(attention_group_, part)) {
          proj_raw = std::move(*red);
        } else {
          proj_raw = part;
          attention_group_->allreduce(proj_raw);
        }
        LOG_FIRST_N(INFO, 2) << "V41_W5T_TP8_WCTX_PROJ_ACTIVE rows=" << cap_in.size(0);
      } else {
        proj_raw = main_projection_.forward(cap_in);
      }
      const torch::Tensor projected = deepseek_v41_rms_norm(
          proj_raw, main_norm_, epsilon_);
      if (w6s_fast_wctx && kv3_projection_ != nullptr &&
          projected.size(0) >= 1 && projected.size(0) <= 384 &&
          projected.scalar_type() == torch::kBFloat16 &&
          rope_.size(1) == 64 && caches_in.size() == 3) {
        const torch::Tensor kv_all = kv3_projection_->forward(projected);
        kernel::musa::v13_w6s_draft_kv_norm_rope_qdq_scatter_3L(
            kv_all,
            kv3_norm_weights_,
            pos_in,
            rope_,
            sl_in,
            caches_in[0],
            caches_in[1],
            caches_in[2],
            epsilon_,
            kv3_original_fp8_activation_);
        LOG_FIRST_N(INFO, 2) << "V41_W6S_FAST_WCTX_3L_ACTIVE rows=" << projected.size(0);
        if (invoke_layer_done && on_layer_done) {
          for (size_t index = 0; index < layers_.size(); ++index) {
            if (!on_layer_done(static_cast<int64_t>(index))) {
              return torch::Tensor();
            }
          }
        }
      } else {
        for (size_t index = 0; index < layers_.size(); ++index) {
          layers_[index]->write_draft_context(
              projected, pos_in, rope_, caches_in[index], sl_in);
          if (invoke_layer_done && on_layer_done &&
              !on_layer_done(static_cast<int64_t>(index))) {
            return torch::Tensor();
          }
        }
      }
      return projected;
    };
    static const bool enable_wctx_graph =
        util::get_bool_env("XLLM_DSV41_WCTX_GRAPH", true);
    static const int64_t wctx_graph_max_rows =
        util::get_int_env("XLLM_DSV41_WCTX_GRAPH_MAX_ROWS", 24);
    // W6H-3: Bucket-pad wctx MUSA graphs to {6, 12, 24} using slot=-1 (skipped by scatter_small_cache)
    // Eliminates ~20 mid-run wctx capture spikes (2.4-4.1ms each) during C=2/C=4!
    static const bool wctx_bucket_pad =
        util::get_bool_env("XLLM_DSV41_W6H_WCTX_BUCKET_PAD", true) &&
        util::get_bool_env("XLLM_DSV41_DRAFT_SMALL_COMMIT", true);
    const int64_t rows = captured.size(0);
    if (enable_wctx_graph && rows >= 1 && rows <= wctx_graph_max_rows &&
        !kernel::musa::is_stream_capturing()) {
      const int64_t bucket_rows =
          wctx_bucket_pad
              ? (rows <= 6 ? 6
                           : (rows <= 12 ? 12
                                         : (rows <= 24 ? std::min<int64_t>(24, wctx_graph_max_rows)
                                                       : (rows <= 48 ? std::min<int64_t>(48, wctx_graph_max_rows)
                                                                     : (rows <= 96 ? std::min<int64_t>(96, wctx_graph_max_rows)
                                                                                   : wctx_graph_max_rows)))))
              : rows;
      const WctxKey key{bucket_rows,
                        static_cast<int>(captured.scalar_type()),
                        static_cast<int>(positions.scalar_type()),
                        static_cast<int>(slots.scalar_type())};
      auto it = wctx_graphs_.find(key);
      bool cache_match = (it != wctx_graphs_.end());
      if (cache_match) {
        const auto& e = *it->second;
        for (size_t i = 0; i < swa_caches.size(); ++i) {
          if (e.caches[i].data_ptr() != swa_caches[i].data_ptr() ||
              e.caches[i].sizes() != swa_caches[i].sizes()) {
            cache_match = false;
            break;
          }
        }
      }
      // W6S_LOCAL_CAP_SLICE: Store only rank-local [bucket_rows, 1920] (8x less copy!)
      const bool use_local_cap =
          w6s_fast_wctx && w5t_tp8_wctx && main_proj_shard_bf16_.defined() &&
          attention_group_ != nullptr && attention_group_->world_size() == 8 &&
          captured.scalar_type() == torch::kBFloat16 && bucket_rows <= (util::get_bool_env("XLLM_DSV41_W7A_UNLOCK_M96", false) ? 128 : 64);
      // W6T3_LOCAL_CAP_COPY_INIT
      const int64_t loc_off = (use_local_cap && !pre_sliced_local)
          ? (attention_group_->rank() * main_proj_shard_bf16_.size(1)) : 0;
      const int64_t loc_k = use_local_cap ? main_proj_shard_bf16_.size(1) : captured.size(1);
      if (it == wctx_graphs_.end()) {
        auto entry = std::make_unique<WctxGraphEntry>();
        entry->captured = torch::zeros({bucket_rows, loc_k}, captured.options());
        entry->positions = torch::zeros({bucket_rows}, positions.options());
        entry->slots = torch::full({bucket_rows}, -1, slots.options());
        entry->caches = swa_caches;
        entry->captured.narrow(0, 0, rows).copy_(
            (use_local_cap && !pre_sliced_local)
                ? captured.narrow(1, loc_off, loc_k)
                : captured);
        entry->positions.narrow(0, 0, rows).copy_(positions);
        entry->slots.narrow(0, 0, rows).copy_(slots);
        const int32_t dev_idx = embedding_.get_device();
        std::unique_lock<std::shared_mutex> lock(
            cuda::DeviceCaptureLock::get_instance().get_write_lock(dev_idx));
        const auto orig_s = c10::musa::getCurrentMUSAStream(dev_idx);
        if (!wctx_cap_stream_.has_value()) {
          wctx_cap_stream_ = shared_dsv41_graph_capture_stream(dev_idx);
        }
        const auto& cap_s = wctx_cap_stream_.value();
        orig_s.synchronize();
        cap_s.synchronize();
        {
          c10::StreamGuard sg(cap_s.unwrap());
          // Warmup writes real current-step KV into exact current slots (pad slots=-1 are skipped!)
          torch::Tensor warmup_out = run_eager(
              entry->captured, entry->positions, entry->slots, entry->caches,
              /*invoke_layer_done=*/false);
          torch::Tensor static_out = torch::empty_like(warmup_out);
          warmup_out = torch::Tensor();
          cap_s.synchronize();
          if (!wctx_pool_.has_value()) {
            wctx_pool_ = shared_dsv41_graph_pool_handle(dev_idx);
          }
          auto g = std::make_unique<MusaGraphHandle>();
          g->capture_begin(wctx_pool_.value(), musaStreamCaptureModeThreadLocal);
          {
            torch::Tensor out = run_eager(
                entry->captured, entry->positions, entry->slots, entry->caches,
                /*invoke_layer_done=*/false);
            static_out.copy_(out);
          }
          g->capture_end();
          cap_s.synchronize();
          entry->graph = std::move(g);
          entry->output = std::move(static_out);
        }
        LOG_FIRST_N(INFO, 6) << "V41_W6H_WCTX_GRAPH_CAPTURED bucket=" << bucket_rows
                             << " rows=" << rows;
        entry->graph->replay();
        torch::Tensor ret = entry->output.narrow(0, 0, rows);
        wctx_graphs_.emplace(key, std::move(entry));
        if (on_layer_done) {
          for (size_t index = 0; index < layers_.size(); ++index) {
            if (!on_layer_done(static_cast<int64_t>(index))) {
              return torch::Tensor();
            }
          }
        }
        return ret;
      } else if (cache_match) {
        auto& entry = *it->second;
        static const bool w6t_fast_wctx_stage =
            util::get_bool_env("XLLM_DSV41_W6T_FAST_WCTX_STAGE", false);
        if (w6t_fast_wctx_stage && captured.is_contiguous() &&
            positions.is_contiguous() && slots.is_contiguous() &&
            captured.scalar_type() == torch::kBFloat16 &&
            (loc_k % 8) == 0 && (loc_off % 8) == 0) {
          kernel::musa::v13_w6t_wctx_stage_inputs(
              captured, positions, slots,
              entry.captured, entry.positions, entry.slots, loc_off);
          LOG_FIRST_N(INFO, 2) << "V41_W6T_WCTX_STAGE_1KERNEL_ACTIVE rows=" << rows
                               << " bucket=" << bucket_rows << " loc_k=" << loc_k;
        } else {
          if (rows < bucket_rows) {
            entry.slots.fill_(-1);
            entry.positions.zero_();
          }
          // W6S_LOCAL_CAP_REPLAY
          entry.captured.narrow(0, 0, rows).copy_(
              (use_local_cap && !pre_sliced_local)
                  ? captured.narrow(1, loc_off, loc_k)
                  : captured);
          entry.positions.narrow(0, 0, rows).copy_(positions);
          entry.slots.narrow(0, 0, rows).copy_(slots);
        }
        entry.graph->replay();
        if (on_layer_done) {
          for (size_t index = 0; index < layers_.size(); ++index) {
            if (!on_layer_done(static_cast<int64_t>(index))) {
              return torch::Tensor();
            }
          }
        }
        return entry.output.narrow(0, 0, rows);
      }
    }
    return run_eager(
        captured, positions, slots, swa_caches, /*invoke_layer_done=*/true);
  }

  torch::Tensor forward_batched(
      const torch::Tensor& tokens,
      const torch::Tensor& positions,
      const std::vector<torch::Tensor>& swa_caches,
      const torch::Tensor& table,
      const std::vector<int64_t>& previous_contexts,
      const std::optional<torch::Tensor>& device_context = std::nullopt) {
    CHECK_EQ(tokens.dim(), 1);
    CHECK_GT(tokens.numel(), 0);
    CHECK_LE(tokens.numel(), 128);
    CHECK_EQ(positions.numel(), tokens.numel());
    CHECK_EQ(swa_caches.size(), layers_.size());
    CHECK_EQ(tokens.device(), embedding_.device());
    torch::DeviceGuard guard(embedding_.device());
    torch::Tensor hidden =
        torch::embedding(embedding_, tokens.to(torch::kInt64));
    hidden = deepseek_v41_gather_bf16_bits(
        hidden, attention_group_, gather_bf16_bits_);
    torch::Tensor pre_mix;
    // W9E_FAST_DRAFT_INIT: always use 1-kernel fused draft init unless explicitly disabled
    static const bool w5r_fast_draft_init =
        util::get_bool_env("XLLM_DSV41_W9_FAST_DRAFT_INIT", true);
    if (w5r_fast_draft_init && (hidden.size(1) % 8) == 0 &&
        hidden.scalar_type() == torch::kBFloat16) {
      std::tie(hidden, pre_mix) = kernel::musa::v13_draft_init_mhc_hidden_pre(hidden);
    } else {
      hidden = hidden.unsqueeze(1).expand({-1, 4, -1}).contiguous();
      pre_mix = torch::zeros(
          {tokens.numel(), 4}, hidden.options().dtype(torch::kFloat32));
      pre_mix.select(1, 0).fill_(1.0);
    }
    // Wave 5F-5: Cross-layer fused mHC norm+meta across all 3 draft layers + output_norm_!
    std::optional<torch::Tensor> draft_carried_norm;
    DeepseekV41Decoder::CarriedMhcMeta draft_carried_meta;
    for (size_t index = 0; index < layers_.size(); ++index) {
      const DeepseekV41ProfileRange range("V41/DSpark/layer",
                                          static_cast<int64_t>(index));
      const torch::Tensor* next_norm_ptr =
          (index + 1 < layers_.size()) ? &layers_[index + 1]->input_norm_weight()
                                       : &output_norm_;
      const DeepseekV41HyperConnection* next_hc_ptr =
          (index + 1 < layers_.size()) ? &layers_[index + 1]->attention_hc()
                                       : nullptr;
      torch::Tensor next_norm_buf;
      DeepseekV41Decoder::CarriedMhcMeta next_meta_buf;
      std::tie(hidden, pre_mix) =
          layers_[index]->forward_draft_block(
              hidden,
              pre_mix,
              positions,
              rope_,
              swa_caches[index],
              table,
              previous_contexts,
              tokens,
              device_context,
              draft_carried_norm,
              next_norm_ptr,
              &next_norm_buf,
              draft_carried_meta.defined() ? &draft_carried_meta : nullptr,
              next_hc_ptr,
              next_hc_ptr != nullptr ? &next_meta_buf : nullptr);
      if (next_norm_buf.defined()) {
        draft_carried_norm = std::move(next_norm_buf);
      } else {
        draft_carried_norm.reset();
      }
      draft_carried_meta = std::move(next_meta_buf);
    }
    if (draft_carried_norm.has_value() && draft_carried_norm->defined()) {
      return draft_carried_norm.value();
    }
    const torch::Tensor merged = kernel::musa::deepseek_v4_hc_pre_combine(
        hidden.contiguous(), pre_mix.contiguous());
    return deepseek_v41_rms_norm(merged, output_norm_, epsilon_);
  }

  torch::Tensor forward(
      const torch::Tensor& tokens,
      const torch::Tensor& positions,
      const std::vector<torch::Tensor>& swa_caches,
      const torch::Tensor& table,
      int64_t previous_context,
      const std::optional<torch::Tensor>& device_context = std::nullopt) {
    return forward_batched(tokens,
                           positions,
                           swa_caches,
                           table,
                           std::vector<int64_t>{previous_context},
                           device_context);
  }

  // Wave 5C-OPT6 / W6L-4: Rank-local 1/8 vocab logits (optional MP31 WMMA for M<=24!)
  torch::Tensor logits_local(const torch::Tensor& hidden) const {
    CHECK_EQ(hidden.dim(), 2);
    CHECK_EQ(hidden.size(1), head_.size(1));
    if (head_fp8_ready_ && hidden.size(0) > 0 &&
        hidden.scalar_type() == torch::kBFloat16) {
      auto [xf, xs] = kernel::musa::v13_mk_bf16_to_rowwise_fp8_pad16(hidden);
      return at::_scaled_mm(
                 xf, head_fp8_t_, xs, head_col_scale_,
                 std::nullopt, std::nullopt, torch::kBFloat16)
          .narrow(0, 0, hidden.size(0));
    }
    static const bool w6l_wmma_head =
        util::get_bool_env("XLLM_DSV41_W6L_WMMA_LM_HEAD", false);
    if (w6l_wmma_head && hidden.size(0) > 0 && hidden.size(0) <= 24 &&
        hidden.scalar_type() == torch::kBFloat16 &&
        head_.scalar_type() == torch::kBFloat16 &&
        (head_.size(0) % 16) == 0 && (head_.size(1) % 32) == 0) {
      return kernel::musa::v13_w5u_wmma_bf16_gemm(hidden, head_, 0);
    }
    static const bool w9l_pad16 =
        util::get_bool_env("XLLM_DSV41_W9L_DRAFT_LMHEAD_PAD16", true);
    static const bool w9y_pad16_all =
        util::get_bool_env("XLLM_DSV41_W9Y_DRAFT_LMHEAD_PAD16_ALL", false);
    if ((w9l_pad16 && hidden.size(0) > 0 && hidden.size(0) < 16) ||
        (w9y_pad16_all && hidden.size(0) > 0 && (hidden.size(0) % 16) != 0 && hidden.size(0) <= 128)) {
      const int64_t orig_m = hidden.size(0);
      const int64_t pad_m = ((orig_m + 15) / 16) * 16;
      torch::Tensor pad = torch::zeros({pad_m, hidden.size(1)}, hidden.options());
      pad.narrow(0, 0, orig_m).copy_(hidden);
      return torch::nn::functional::linear(pad, head_).narrow(0, 0, orig_m);
    }
    return torch::nn::functional::linear(hidden, head_);
  }

  torch::Tensor logits(const torch::Tensor& hidden) const {
    CHECK_EQ(hidden.dim(), 2);
    CHECK_EQ(hidden.size(1), head_.size(1));
    const torch::Tensor local = torch::nn::functional::linear(hidden, head_);
    return deepseek_v41_gather_bf16_bits(
        local, attention_group_, gather_bf16_bits_);
  }

 private:
  torch::Tensor embedding_;
  torch::Tensor main_proj_shard_bf16_;
  DeepseekV41Dense main_projection_;
  torch::Tensor main_norm_;
  torch::Tensor output_norm_;
  torch::Tensor head_;
  torch::Tensor head_fp8_t_;
  torch::Tensor head_col_scale_;
  bool head_fp8_ready_ = false;
  torch::Tensor rope_;
  ProcessGroup* attention_group_;
  bool gather_bf16_bits_ = false;
  double epsilon_ = 1e-6;
  std::unique_ptr<DeepseekV41Dense> kv3_projection_;
  torch::Tensor kv3_norm_weights_;
  bool kv3_original_fp8_activation_ = true;
  std::vector<std::unique_ptr<DeepseekV41Decoder>> layers_;
  using WctxKey = std::tuple<int64_t, int, int, int>;
  struct WctxGraphEntry {
    torch::Tensor captured;
    torch::Tensor positions;
    torch::Tensor slots;
    std::vector<torch::Tensor> caches;
    torch::Tensor output;
    std::unique_ptr<MusaGraphHandle> graph;
  };
  std::optional<c10::musa::MUSAStream> wctx_cap_stream_;
  std::optional<c10::musa::MempoolId_t> wctx_pool_;
  std::map<WctxKey, std::unique_ptr<WctxGraphEntry>> wctx_graphs_;
};
}  // namespace xllm::layer
