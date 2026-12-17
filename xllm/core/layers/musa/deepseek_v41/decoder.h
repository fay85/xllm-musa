/* Copyright 2026 The xLLM Authors.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
==============================================================================*/
#pragma once

#include <c10/core/StreamGuard.h>
#include <glog/logging.h>
#include <torch/torch.h>
#include <torch/utils.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/framework/parallel_state/process_group.h"
#include <cmath>
#include "core/kernels/musa/deepseek_v41/deepseek_v41_decoder_graph_inputs.h"
#include "core/kernels/musa/deepseek_v41/deepseek_v41_megamhc.h"
#include "core/layers/musa/deepseek_v41/attention.h"
#include "core/layers/musa/deepseek_v41/engram_injection.h"
#include "core/layers/musa/deepseek_v41/graph_pool_shared.h"
#include "core/layers/musa/deepseek_v41/hyper_connection.h"
#include "core/layers/musa/deepseek_v41/moe.h"
#include "core/layers/musa/deepseek_v41/prefill_tail.h"
#include "core/layers/musa/deepseek_v41/profile_range.h"
#include "core/layers/musa/deepseek_v41/rms_norm.h"
#include <musa_runtime.h>
#include "core/platform/musa/musa_graph_handle.h"

namespace xllm::layer {

struct DeepseekV41DecoderConfig {
  DeepseekV41AttentionConfig attention;
  DeepseekV41MoeConfig moe;
  int64_t sinkhorn_iterations = 20;
  double hc_epsilon = 1e-6;
  std::string mhc_prenorm_directory;
  std::string mhc_dot_sinkhorn_directory;
  bool decode_tp_custom_allreduce = false;
  bool verify_custom_allreduce = false;
  bool prefill_custom_allreduce = false;
  bool decode_mhc_fused_reduce = false;
  bool prefill_mhc_fused_reduce = false;
  bool prefill_query_partition = false;
  bool decode_ffn_tail_graph = false;
  bool decode_ffn_graph_fused_inputs = false;
};

struct DeepseekV41DecoderWeights {
  DeepseekV41AttentionWeights attention;
  DeepseekV41MoeWeights moe;
  // attn fn,scale,base; ffn fn,scale,base. All HC weights stay FP32.
  std::array<torch::Tensor, 6> hyper_connection;
  torch::Tensor input_norm;
  torch::Tensor post_attention_norm;
  // wkv, query norm, key norm; an empty vector means this layer has no Engram.
  std::vector<torch::Tensor> engram;
  // W6R-1: optional TP8 K-sharded FP8 wkv + FP32 block32 scale ([25600, 768]).
  torch::Tensor engram_wkv_k_fp8;
  torch::Tensor engram_wkv_k_scale;
};

// Wave 5J-3: Graph-safe per-device side stream fork-join for pure-MATE mHC metadata
// (zero muBLAS -> 100% MUSA Graph safe!). Uses a single high-priority side stream per
// device so all 40 layers share 1 stream without colliding with VerifyOverlap low-priority streams.
class DeepseekV41MhcMetaOverlap final {
 public:
  explicit DeepseekV41MhcMetaOverlap(const torch::Device& device)
      : side_(c10::musa::getStreamFromPool(
                  /*isHighPriority=*/!util::get_bool_env("XLLM_DSV41_W5V_MHC_SIDE_LOW_PRIO", false),
                  device.index())
                  .unwrap()),
        input_ready_(device.type()),
        side_ready_(device.type()) {
    CHECK(device.is_privateuseone());
  }

  static DeepseekV41MhcMetaOverlap& for_device(const torch::Device& device) {
    static std::mutex mu;
    static std::unordered_map<int32_t, std::unique_ptr<DeepseekV41MhcMetaOverlap>> map;
    std::lock_guard<std::mutex> lock(mu);
    auto& ptr = map[device.index()];
    if (!ptr) {
      ptr = std::make_unique<DeepseekV41MhcMetaOverlap>(device);
    }
    return *ptr;
  }

  bool can_fork() const { return main_stream() != side_; }

  template <typename Forward>
  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> launch(
      const torch::Tensor& input, Forward&& forward) {
    const c10::Stream main = main_stream();
    CHECK(main != side_);
    input_ready_.record(main);
    input_ready_.block(side_);
    const c10::impl::VirtualGuardImpl impl(side_.device_type());
    impl.recordDataPtrOnStream(input.storage().data_ptr(), side_);
    c10::StreamGuard guard(side_);
    auto result = std::forward<Forward>(forward)();
    side_ready_.record(side_);
    return result;
  }

  void join(const std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>& v) {
    const c10::Stream main = main_stream();
    side_ready_.block(main);
    const c10::impl::VirtualGuardImpl impl(main.device_type());
    impl.recordDataPtrOnStream(std::get<0>(v).storage().data_ptr(), main);
    impl.recordDataPtrOnStream(std::get<1>(v).storage().data_ptr(), main);
    impl.recordDataPtrOnStream(std::get<2>(v).storage().data_ptr(), main);
  }

 private:
  c10::Stream main_stream() const {
    return c10::musa::getCurrentMUSAStream(side_.device_index()).unwrap();
  }

  c10::Stream side_;
  c10::Event input_ready_;
  c10::Event side_ready_;
};

// A full native decoder layer: shifted mHC -> norm -> local CSA2 -> TP sum
// -> mHC -> norm -> EP MoE/shared expert -> mHC. The caller supplies gathered
// Engram rows; hash/table ownership remains at the model/executor boundary.
class DeepseekV41Decoder final {
 public:
  DeepseekV41Decoder(DeepseekV41DecoderConfig config,
                     DeepseekV41DecoderWeights weights,
                     ProcessGroup* attention_group = nullptr,
                     ProcessGroup* expert_group = nullptr,
                     ProcessGroup* prefill_query_group = nullptr)
      : config_(std::move(config)),
        weights_(std::move(weights)),
        attention_(config_.attention, std::move(weights_.attention)),
        moe_(config_.moe, std::move(weights_.moe), expert_group),
        attention_hc_(weights_.hyper_connection[0],
                      weights_.hyper_connection[1],
                      weights_.hyper_connection[2],
                      config_.sinkhorn_iterations,
                      config_.attention.epsilon,
                      config_.hc_epsilon,
                      config_.mhc_prenorm_directory,
                      config_.decode_mhc_fused_reduce,
                      config_.mhc_dot_sinkhorn_directory,
                      config_.prefill_mhc_fused_reduce),
        ffn_hc_(weights_.hyper_connection[3],
                weights_.hyper_connection[4],
                weights_.hyper_connection[5],
                config_.sinkhorn_iterations,
                config_.attention.epsilon,
                config_.hc_epsilon,
                config_.mhc_prenorm_directory,
                config_.decode_mhc_fused_reduce,
                config_.mhc_dot_sinkhorn_directory,
                config_.prefill_mhc_fused_reduce),
        attention_group_(attention_group),
        prefill_query_group_(prefill_query_group) {
    CHECK(!config_.prefill_query_partition ||
          (prefill_query_group_ != nullptr &&
           prefill_query_group_->world_size() == 8 &&
           ((attention_group_ == nullptr && config_.attention.heads == 64) ||
            (attention_group_ != nullptr && config_.attention.heads == 8))));
    if (attention_group_ == nullptr && prefill_query_group_ != nullptr &&
        prefill_query_group_->world_size() == 8 && config_.attention.heads == 64) {
      attention_.enable_tp8_decode_slice(prefill_query_group_);
    }
    check_norm(weights_.input_norm);
    check_norm(weights_.post_attention_norm);
    CHECK_EQ(weights_.input_norm.sizes(), weights_.post_attention_norm.sizes());
    if (!weights_.engram.empty()) {
      CHECK_EQ(weights_.engram.size(), 3);
      engram_ = std::make_unique<DeepseekV41EngramInjection>(
          weights_.engram[0],
          weights_.engram[1],
          weights_.engram[2],
          config_.attention.original_fp8_activation,
          weights_.engram_wkv_k_fp8,
          weights_.engram_wkv_k_scale,
          attention_group_ != nullptr ? attention_group_ : prefill_query_group_);
    }
  }

  // Wave 5E-2 / Wave 5F-5: Helpers for cross-layer mHC post+pre+norm+meta fusion!
  struct CarriedMhcMeta {
    torch::Tensor pre;
    torch::Tensor post;
    torch::Tensor comb;
    bool defined() const { return pre.defined() && post.defined() && comb.defined(); }
  };
  const torch::Tensor& input_norm_weight() const { return weights_.input_norm; }
  const DeepseekV41HyperConnection& attention_hc() const { return attention_hc_; }
  bool has_engram() const { return engram_ != nullptr; }

  std::tuple<torch::Tensor, torch::Tensor> forward(
      const torch::Tensor& hidden,
      const torch::Tensor& carried_pre,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      int64_t context_length,
      DeepseekV41AttentionRuntime& shared,
      const std::optional<torch::Tensor>& input_ids,
      const std::optional<torch::Tensor>& engram_embedding,
      const std::optional<torch::Tensor>& engram_mask,
      const std::optional<torch::Tensor>& precomputed_attn_norm = std::nullopt,
      const torch::Tensor* next_input_norm = nullptr,
      torch::Tensor* next_attn_norm_out = nullptr,
      const CarriedMhcMeta* precomputed_attn_meta = nullptr,
      const DeepseekV41HyperConnection* next_attn_hc = nullptr,
      CarriedMhcMeta* next_attn_meta_out = nullptr,
      const std::function<bool()>& on_kv_ready = {},
      bool last_row_only = false) {
    torch::Tensor residual = inject_engram(
        hidden, engram_embedding, engram_mask, shared.decode_capacity == 0);
    torch::Tensor normalized, attn_pre, attn_post, attn_comb;
    static const bool prefill_fast_mhc =
        util::get_bool_env("XLLM_DSV41_PREFILL_MHC_FAST_FUSE", false);
    static const bool w9x_pf_late_fused_entry =
        util::get_bool_env("XLLM_DSV41_W9X_PF_LATE_FUSED_128", false) ||
        util::get_bool_env("XLLM_DSV41_W4_LATE19_GRAPH", false);
    static const bool mk_late_fast_mhc =
        util::get_bool_env("XLLM_DSV41_MK_LATE_FAST_MHC", true);
    const bool is_late_graph = shared.late_graph_capacity > 0 && mk_late_fast_mhc;
    const bool use_fast_mhc =
        (shared.decode_capacity > 0 || is_late_graph || prefill_fast_mhc ||
         (w9x_pf_late_fused_entry && residual.size(0) <= 128)) &&
        attention_hc_.can_fused_decode_mhc(residual.size(0));
    static const bool mhc_meta_overlap =
        util::get_bool_env("XLLM_DSV41_DECODE_MHC_META_OVERLAP", true);
    static const bool fuse_pre_norm_env =
        util::get_bool_env("XLLM_DSV41_MHC_FUSE_PRE_NORM", true);
    bool attn_meta_in_flight = false;
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> attn_meta_future;
    DeepseekV41MhcMetaOverlap* attn_meta_ov = nullptr;
    if (use_fast_mhc && precomputed_attn_norm.has_value() &&
        precomputed_attn_norm->defined() && engram_ == nullptr) {
      normalized = precomputed_attn_norm.value();
      if (precomputed_attn_meta != nullptr && precomputed_attn_meta->defined()) {
        attn_pre = precomputed_attn_meta->pre;
        attn_post = precomputed_attn_meta->post;
        attn_comb = precomputed_attn_meta->comb;
        LOG_FIRST_N(INFO, 2) << "V41_W5F_ZERO_ENTRY_MHC_ACTIVE rows=" << residual.size(0);
      } else if (mhc_meta_overlap &&
                 (shared.decode_capacity > 0 || is_late_graph ||
                  (w9x_pf_late_fused_entry && residual.size(0) <= 128))) {
        residual = residual.contiguous();
        auto& ov = DeepseekV41MhcMetaOverlap::for_device(residual.device());
        if (ov.can_fork()) {
          attn_meta_ov = &ov;
          attn_meta_future = ov.launch(residual, [&]() {
            return attention_hc_.prepare_meta_decode(residual, /*overlapped=*/true);
          });
          attn_meta_in_flight = true;
          LOG_FIRST_N(INFO, 2) << "V41_W5J_ATTN_MHC_META_OVERLAP_ACTIVE rows=" << residual.size(0);
        } else {
          std::tie(attn_pre, attn_post, attn_comb) =
              attention_hc_.prepare_meta_decode(residual);
        }
      } else {
        std::tie(attn_pre, attn_post, attn_comb) =
            attention_hc_.prepare_meta_decode(residual);
        LOG_FIRST_N(INFO, 2) << "V41_W5E_CROSS_LAYER_MHC_ACTIVE rows=" << residual.size(0);
      }
    } else if (use_fast_mhc) {
      if (mhc_meta_overlap && (shared.decode_capacity > 0 || is_late_graph) && fuse_pre_norm_env) {
        residual = residual.contiguous();
        auto& ov = DeepseekV41MhcMetaOverlap::for_device(residual.device());
        if (ov.can_fork()) {
          attn_meta_ov = &ov;
          attn_meta_future = ov.launch(residual, [&]() {
            return attention_hc_.prepare_meta_decode(residual);
          });
          attn_meta_in_flight = true;
          normalized = kernel::musa::v13_mhc_pre_combine_rmsnorm(
              residual, carried_pre, weights_.input_norm, config_.attention.epsilon);
        } else {
          std::tie(normalized, attn_pre, attn_post, attn_comb) =
              attention_hc_.prepare_and_norm_decode(
                  residual, carried_pre, weights_.input_norm, config_.attention.epsilon);
        }
      } else {
        std::tie(normalized, attn_pre, attn_post, attn_comb) =
            attention_hc_.prepare_and_norm_decode(
                residual, carried_pre, weights_.input_norm, config_.attention.epsilon);
      }
      LOG_FIRST_N(INFO, 2) << "V41_W5E_FAST_MHC_FUSE_ACTIVE rows=" << residual.size(0);
    } else {
      torch::Tensor attn_input;
      std::tie(attn_input, attn_pre, attn_post, attn_comb) =
          attention_hc_.prepare(residual, carried_pre);
      normalized = norm(attn_input, weights_.input_norm);
    }
    torch::Tensor attn_output;
    static const int64_t w6d_late_tp8_max =
        util::get_int_env("XLLM_DSV41_W6D_LATE_TP8_PREFILL_MAX_ROWS", 512);
    const bool prefer_tp8_pf =
        attention_.decode_h8_enabled() && shared.decode_capacity == 0 &&
        normalized.size(0) > 0 && normalized.size(0) <= w6d_late_tp8_max;
    if (!prefer_tp8_pf && config_.prefill_query_partition &&
        attention_group_ == nullptr &&
        normalized.size(0) > 6 && shared.decode_capacity == 0 &&
        normalized.size(0) % prefill_query_group_->world_size() == 0) {
      torch::Tensor local = attention_.forward_query_partition(
          normalized,
          positions,
          rope_table,
          cache,
          swa_table,
          key_table,
          index_table,
          context_length,
          shared,
          prefill_query_group_->rank(),
          prefill_query_group_->world_size(),
          prefill_query_group_);
      // Wave 5C-OPT8b: Tiny prefill query_allgather (e.g. L21..L39 q=128 -> 160KB/rank) via IPC!
      const DeepseekV41ProfileRange gather_range(
          "V41/Attention/query_allgather");
      torch::Tensor lc = local.contiguous();
      static const bool ipc_tiny_prefill =
          util::get_bool_env("XLLM_DSV41_PREFILL_IPC_SMALL_COLL", false);
      // Wave 8H: Configurable query_allgather IPC cap (default 512KB; up to 2MB on 16MB IPC buffer!)
      static const int64_t w8_qag_ipc_max_bytes =
          util::get_int_env("XLLM_DSV41_W8_QAG_IPC_MAX_BYTES", 0);
      if (ipc_tiny_prefill && static_cast<int64_t>(lc.nbytes()) <= w8_qag_ipc_max_bytes) {
        if (auto cag = musa_allgather_custom(prefill_query_group_, lc)) {
          attn_output = cag->reshape({normalized.size(0), normalized.size(1)});
        }
      }
      if (!attn_output.defined()) {
        attn_output =
            prefill_query_group_->allgather_base_sync(lc)
                .reshape({normalized.size(0), normalized.size(1)});
      }
    } else {
      static const bool fused_ar_mhc_attn =
          util::get_bool_env("XLLM_DSV41_DECODE_AR_MHC_FUSED", true);
      static const bool fuse_mid_attn =
          util::get_bool_env("XLLM_DSV41_MHC_FUSE_MID_NORM", true);
      static const bool fuse_meta_norm_attn =
          util::get_bool_env("XLLM_DSV41_DECODE_MHC_FUSED_META_NORM", false);
      static const int64_t w7f_ar_mhc_max_m_s =
          util::get_int_env("XLLM_DSV41_DECODE_AR_MHC_FUSED_MAX_M", 0);
      const int64_t eff_ar_mhc_max_s = w7f_ar_mhc_max_m_s > 0
          ? w7f_ar_mhc_max_m_s
          : (util::get_bool_env("XLLM_DSV41_W7A_UNLOCK_M96", false) ? 128 : 24);
      // Wave 4P Tier 1: keep W9K IPC fused AR strictly gated on W9K env only,
      // decoupled from W9X cross-layer norm carry + mHC meta overlap.
      static const bool w9k_pf_fused_ar_mhc =
          util::get_bool_env("XLLM_DSV41_W9K_PF_LATE_FUSED_AR_MHC", false);
      const bool try_fuse_attn =
          fused_ar_mhc_attn && fuse_mid_attn && !fuse_meta_norm_attn &&
          use_fast_mhc && (shared.decode_capacity > 0 || is_late_graph || (w9k_pf_fused_ar_mhc && prefer_tp8_pf)) &&
          attention_.decode_h8_enabled() && normalized.size(0) <= eff_ar_mhc_max_s &&
          !config_.decode_ffn_tail_graph;
      attn_output = attention_.forward(normalized,
                                       positions,
                                       rope_table,
                                       cache,
                                       swa_table,
                                       key_table,
                                       index_table,
                                       context_length,
                                       shared,
                                       /*skip_tp8_allreduce=*/try_fuse_attn);
      if (attn_meta_in_flight) {
        attn_meta_ov->join(attn_meta_future);
        attn_pre = std::move(std::get<0>(attn_meta_future));
        attn_post = std::move(std::get<1>(attn_meta_future));
        attn_comb = std::move(std::get<2>(attn_meta_future));
        attn_meta_in_flight = false;
      }
      if (on_kv_ready && !on_kv_ready()) {
        return {torch::Tensor(), torch::Tensor()};
      }
      std::optional<torch::Tensor> tail_ids = input_ids;
      if (last_row_only && residual.size(0) > 1) {
        const int64_t lr = residual.size(0) - 1;
        attn_output = attn_output.narrow(0, lr, 1).contiguous();
        residual = residual.narrow(0, lr, 1).contiguous();
        attn_pre = attn_pre.narrow(0, lr, 1).contiguous();
        attn_post = attn_post.narrow(0, lr, 1).contiguous();
        attn_comb = attn_comb.narrow(0, lr, 1).contiguous();
        if (tail_ids.has_value() && tail_ids->defined() && tail_ids->size(0) > lr) {
          tail_ids = tail_ids->narrow(0, lr, 1).contiguous();
        }
      }
      if (try_fuse_attn) {
        auto fused_mid = musa_allreduce_mhc_post_norm_custom(
            attention_.decode_tp_group(), attn_output, std::nullopt,
            residual, attn_post, attn_comb, attn_pre,
            weights_.post_attention_norm, config_.attention.epsilon);
        if (fused_mid.has_value()) {
          LOG_FIRST_N(INFO, 2) << "V41_W5G_FUSED_ATTN_AR_MHC_ACTIVE rows=" << residual.size(0);
          return finish_eager_after_mid(
              std::move(fused_mid->first), std::move(fused_mid->second),
              tail_ids, /*is_decode_step=*/true,
              next_input_norm, next_attn_norm_out, next_attn_hc, next_attn_meta_out);
        }
        auto red = musa_allreduce_tp_custom(attention_.decode_tp_group(), attn_output);
        CHECK(red.has_value()) << "Fallback TP8 custom AR failed";
        attn_output = std::move(*red);
      }
      if (last_row_only) {
        return forward_tail(
            attn_output, residual, attn_pre, attn_post, attn_comb, tail_ids,
            shared.decode_capacity > 0 || is_late_graph, next_input_norm, next_attn_norm_out,
            next_attn_hc, next_attn_meta_out);
      }
    }
    if (attn_meta_in_flight) {
      attn_meta_ov->join(attn_meta_future);
      attn_pre = std::move(std::get<0>(attn_meta_future));
      attn_post = std::move(std::get<1>(attn_meta_future));
      attn_comb = std::move(std::get<2>(attn_meta_future));
    }
    if (!prefer_tp8_pf && config_.prefill_query_partition &&
        attention_group_ == nullptr &&
        normalized.size(0) > 6 && shared.decode_capacity == 0 &&
        normalized.size(0) % prefill_query_group_->world_size() == 0) {
      if (on_kv_ready && !on_kv_ready()) {
        return {torch::Tensor(), torch::Tensor()};
      }
    }
    std::optional<torch::Tensor> tail_ids2 = input_ids;
    if (last_row_only && residual.size(0) > 1) {
      const int64_t lr = residual.size(0) - 1;
      attn_output = attn_output.narrow(0, lr, 1).contiguous();
      residual = residual.narrow(0, lr, 1).contiguous();
      attn_pre = attn_pre.narrow(0, lr, 1).contiguous();
      attn_post = attn_post.narrow(0, lr, 1).contiguous();
      attn_comb = attn_comb.narrow(0, lr, 1).contiguous();
      if (tail_ids2.has_value() && tail_ids2->defined() && tail_ids2->size(0) > lr) {
        tail_ids2 = tail_ids2->narrow(0, lr, 1).contiguous();
      }
    }
    return forward_tail(
        attn_output, residual, attn_pre, attn_post, attn_comb, tail_ids2,
        shared.decode_capacity > 0 || is_late_graph, next_input_norm, next_attn_norm_out,
        next_attn_hc, next_attn_meta_out);
  }

  std::tuple<torch::Tensor, torch::Tensor> forward_partitioned_prefill(
      const torch::Tensor& hidden,
      const torch::Tensor& carried_pre,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      int64_t context_length,
      DeepseekV41AttentionRuntime& shared,
      const torch::Tensor& input_ids,
      const std::optional<torch::Tensor>& engram_embedding,
      const std::optional<torch::Tensor>& engram_mask,
      int64_t valid_total = -1,
      const std::function<bool()>& on_kv_ready = {}) {
    CHECK(config_.prefill_query_partition && prefill_query_group_ != nullptr);
    CHECK_EQ(shared.decode_capacity, 0);
    ProcessGroup& group = *prefill_query_group_;
    const int64_t rows = hidden.size(0);
    const int64_t start = group.rank() * rows;
    CHECK_EQ(rows * group.world_size(), positions.numel());
    CHECK_EQ(input_ids.numel(), positions.numel());
    torch::Tensor residual = hidden;
    if (engram_embedding.has_value()) {
      std::optional<torch::Tensor> mask;
      if (engram_mask.has_value()) {
        mask = engram_mask->narrow(0, start, rows);
      }
      const torch::Tensor local_engram =
          engram_embedding->size(0) == rows
              ? engram_embedding.value()
              : engram_embedding->narrow(0, start, rows);
      residual = inject_engram(hidden, local_engram, mask, true);
    }
    CHECK_EQ(engram_embedding.has_value(), engram_ != nullptr);
    static const bool pf_sub_en =
        util::get_bool_env("XLLM_V41_PF_SUBOP_PROF", false);
    static int pf_sub_cnt[40] = {};
    const int pf_lid = static_cast<int>(config_.attention.layer);
    const bool do_pf_sub =
        pf_sub_en && (pf_lid == 0 || pf_lid == 2 || pf_lid == 4 || pf_lid == 8 || pf_lid == 20) &&
        valid_total >= 450 && valid_total <= 1500 && pf_sub_cnt[pf_lid] < 1;
    if (do_pf_sub) pf_sub_cnt[pf_lid]++;
    musaEvent_t pfe0 = nullptr, pfe1 = nullptr, pfe2 = nullptr, pfe3 = nullptr, pfe4 = nullptr, pfe5 = nullptr;
    auto pfm = [&](musaEvent_t& e) {
      if (do_pf_sub) {
        musaEventCreate(&e);
        musaEventRecord(e, c10::musa::getCurrentMUSAStream(residual.get_device()).stream());
      }
    };
    pfm(pfe0);
    static const bool mk_pf_fast_mhc_v2 =
        util::get_bool_env("XLLM_DSV41_MK_PF_FAST_MHC_V2", true);
    static const bool mk_pf_fast_mhc =
        util::get_bool_env("XLLM_DSV41_MK_PF_FAST_MHC", false);
    const bool use_pf_mhc_v2 =
        mk_pf_fast_mhc_v2 && rows > 0 && rows <= 512 &&
        residual.scalar_type() == torch::kBFloat16 &&
        residual.size(2) == 5120 &&
        attention_hc_.can_fused_decode_mhc(rows) &&
        ffn_hc_.can_fused_decode_mhc(rows);
    torch::Tensor local, attn_pre, attn_post, attn_comb;
    bool pf_attn_meta_in_flight = false;
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> pf_attn_meta_fut;
    DeepseekV41MhcMetaOverlap* pf_attn_meta_ov = nullptr;
    if (use_pf_mhc_v2) {
      residual = residual.contiguous();
      auto& ov = DeepseekV41MhcMetaOverlap::for_device(residual.device());
      if (ov.can_fork()) {
        pf_attn_meta_ov = &ov;
        pf_attn_meta_fut = ov.launch(residual, [&]() {
          return attention_hc_.prepare_meta_decode(residual, /*overlapped=*/true);
        });
        pf_attn_meta_in_flight = true;
      } else {
        std::tie(attn_pre, attn_post, attn_comb) =
            attention_hc_.prepare_meta_decode(residual);
      }
      local = kernel::musa::v13_mhc_pre_combine_rmsnorm(
          residual, carried_pre.contiguous(),
          weights_.input_norm, config_.attention.epsilon);
      LOG_FIRST_N(INFO, 2) << "V41_MK_PF_FAST_MHC_V2_ACTIVE local_rows=" << rows
                           << " ov=" << (pf_attn_meta_in_flight ? 1 : 0);
    } else if (mk_pf_fast_mhc && rows <= 512 &&
        residual.scalar_type() == torch::kBFloat16 &&
        attention_hc_.can_fused_decode_mhc(rows)) {
      local = kernel::musa::v13_mhc_pre_combine_rmsnorm(
          residual.contiguous(), carried_pre.contiguous(),
          weights_.input_norm, config_.attention.epsilon);
      std::tie(attn_pre, attn_post, attn_comb) =
          attention_hc_.prepare_meta_decode(residual);
      LOG_FIRST_N(INFO, 2) << "V41_MK_PF_FAST_MHC_ACTIVE local_rows=" << rows;
    } else {
      auto [attn_input, ap, apo, ac] =
          attention_hc_.prepare(residual, carried_pre);
      attn_pre = std::move(ap);
      attn_post = std::move(apo);
      attn_comb = std::move(ac);
      local = norm(attn_input, weights_.input_norm);
    }
    pfm(pfe1);
    torch::Tensor attn_output;
    if (attention_group_ != nullptr) {
      attn_output = attention_.forward_query_partition_local_tp8(local,
                                                                 positions,
                                                                 rope_table,
                                                                 cache,
                                                                 swa_table,
                                                                 key_table,
                                                                 index_table,
                                                                 context_length,
                                                                 shared,
                                                                 group.rank(),
                                                                 group.world_size(),
                                                                 attention_group_);
    } else if (attention_.can_skip_normalized_allgather(rows * group.world_size(),
                                                        &group)) {
      attn_output = attention_.forward_query_partition_local(local,
                                                             positions,
                                                             rope_table,
                                                             cache,
                                                             swa_table,
                                                             key_table,
                                                             index_table,
                                                             context_length,
                                                             shared,
                                                             group.rank(),
                                                             group.world_size(),
                                                             &group,
                                                             valid_total);
    } else {
      torch::Tensor normalized;
      {
        const DeepseekV41ProfileRange range("V41/Attention/normalized_allgather");
        normalized =
            group.allgather_base_sync(local).reshape({-1, local.size(1)});
      }
      attn_output = attention_.forward_query_partition(normalized,
                                                       positions,
                                                       rope_table,
                                                       cache,
                                                       swa_table,
                                                       key_table,
                                                       index_table,
                                                       context_length,
                                                       shared,
                                                       group.rank(),
                                                       group.world_size(),
                                                       &group);
    }
    pfm(pfe2);
    if (on_kv_ready && !on_kv_ready()) {
      return {torch::Tensor(), torch::Tensor()};
    }
    if (pf_attn_meta_in_flight) {
      pf_attn_meta_ov->join(pf_attn_meta_fut);
      attn_pre = std::move(std::get<0>(pf_attn_meta_fut));
      attn_post = std::move(std::get<1>(pf_attn_meta_fut));
      attn_comb = std::move(std::get<2>(pf_attn_meta_fut));
      pf_attn_meta_in_flight = false;
    }
    // W9E_PF_FUSED_MHC: fuse attn_combine + ffn_meta + post_attn_norm in partitioned prefill!
    static const bool w9_pf_fused_mhc =
        util::get_bool_env("XLLM_DSV41_W9_PF_FUSED_MHC", false);
    torch::Tensor ffn_pre, ffn_post, ffn_comb, ffn_local;
    std::optional<torch::Tensor> ffn_local_fp8;
    const std::optional<double> fp8_scale = moe_.prefill_fused_fp8_local_scale(
        static_cast<int64_t>(rows) * group.world_size());
    bool pf_ffn_meta_in_flight = false;
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> pf_ffn_meta_fut;
    DeepseekV41MhcMetaOverlap* pf_ffn_meta_ov = nullptr;
    const bool can_megamhc_pf =
        kernel::musa::deepseek_v41_megamhc_enabled() &&
        residual.size(0) >= 1 && residual.size(0) <= 65535 &&
        residual.size(1) == 4 && residual.size(2) == 5120 &&
        ffn_hc_.sinkhorn_iters() == 20 &&
        std::abs(ffn_hc_.sinkhorn_eps() - 1e-6) < 1e-9;
    if (can_megamhc_pf && !fp8_scale.has_value()) {
      std::tie(residual, ffn_local, ffn_pre, ffn_post, ffn_comb) =
          kernel::musa::deepseek_v41_megamhc_forward(
              attn_output, residual, attn_post, attn_comb, attn_pre,
              weights_.post_attention_norm, config_.attention.epsilon,
              ffn_hc_.fn_fp32(), ffn_hc_.scale(), ffn_hc_.base(),
              ffn_hc_.norm_eps(), ffn_hc_.sinkhorn_iters(),
              ffn_hc_.sinkhorn_eps());
    } else if (can_megamhc_pf && fp8_scale.has_value()) {
      torch::Tensor ffn_norm_bf16;
      std::tie(residual, ffn_norm_bf16, ffn_pre, ffn_post, ffn_comb) =
          kernel::musa::deepseek_v41_megamhc_forward(
              attn_output, residual, attn_post, attn_comb, attn_pre,
              weights_.post_attention_norm, config_.attention.epsilon,
              ffn_hc_.fn_fp32(), ffn_hc_.scale(), ffn_hc_.base(),
              ffn_hc_.norm_eps(), ffn_hc_.sinkhorn_iters(),
              ffn_hc_.sinkhorn_eps());
      ffn_local = std::move(ffn_norm_bf16);
      ffn_local_fp8 = kernel::musa::deepseek_v41_pack_gather_fp8(
          ffn_local.contiguous(), *fp8_scale);
    } else if (use_pf_mhc_v2) {
      torch::Tensor fp8_t;
      std::tie(residual, ffn_local, fp8_t) = kernel::musa::v13_mk_mhc_post_pre_norm_fp8(
          attn_output, residual, attn_post, attn_comb, attn_pre,
          weights_.post_attention_norm, config_.attention.epsilon,
          fp8_scale.has_value() ? *fp8_scale : 0.0);
      if (fp8_scale.has_value() && fp8_t.defined()) {
        ffn_local_fp8 = std::move(fp8_t);
      }
      auto& ov = DeepseekV41MhcMetaOverlap::for_device(residual.device());
      if (ov.can_fork()) {
        pf_ffn_meta_ov = &ov;
        pf_ffn_meta_fut = ov.launch(residual, [&]() {
          return ffn_hc_.prepare_meta_decode(residual, /*overlapped=*/true);
        });
        pf_ffn_meta_in_flight = true;
      } else {
        std::tie(ffn_pre, ffn_post, ffn_comb) =
            ffn_hc_.prepare_meta_decode(residual);
      }
    } else if (w9_pf_fused_mhc && !fp8_scale.has_value() &&
        ffn_hc_.can_fused_decode_mhc(residual.size(0))) {
      std::tie(residual, ffn_local, ffn_pre, ffn_post, ffn_comb) =
          kernel::musa::v13_mhc_post_norm_and_meta(
              attn_output, residual, attn_post, attn_comb, attn_pre,
              weights_.post_attention_norm, config_.attention.epsilon,
              ffn_hc_.fn_bf16(), ffn_hc_.fn_fp32(), ffn_hc_.scale(), ffn_hc_.base(),
              ffn_hc_.norm_eps(), ffn_hc_.sinkhorn_iters(), ffn_hc_.sinkhorn_eps(),
              false);
    } else if (w9_pf_fused_mhc && fp8_scale.has_value() &&
               ffn_hc_.can_fused_decode_mhc(residual.size(0))) {
      torch::Tensor ffn_norm_bf16;
      std::tie(residual, ffn_norm_bf16, ffn_pre, ffn_post, ffn_comb) =
          kernel::musa::v13_mhc_post_norm_and_meta(
              attn_output, residual, attn_post, attn_comb, attn_pre,
              weights_.post_attention_norm, config_.attention.epsilon,
              ffn_hc_.fn_bf16(), ffn_hc_.fn_fp32(), ffn_hc_.scale(), ffn_hc_.base(),
              ffn_hc_.norm_eps(), ffn_hc_.sinkhorn_iters(), ffn_hc_.sinkhorn_eps(),
              false);
      ffn_local = std::move(ffn_norm_bf16);
      ffn_local_fp8 = kernel::musa::deepseek_v41_pack_gather_fp8(
          ffn_local.contiguous(), *fp8_scale);
    } else if (mk_pf_fast_mhc && rows <= 512 &&
               residual.scalar_type() == torch::kBFloat16 &&
               ffn_hc_.can_fused_decode_mhc(rows)) {
      std::tie(residual, ffn_local) = kernel::musa::v13_mhc_post_and_pre_norm(
          attn_output, residual, attn_post, attn_comb, attn_pre,
          weights_.post_attention_norm, config_.attention.epsilon);
      std::tie(ffn_pre, ffn_post, ffn_comb) =
          ffn_hc_.prepare_meta_decode(residual);
      if (fp8_scale.has_value()) {
        ffn_local_fp8 = kernel::musa::deepseek_v41_pack_gather_fp8(
            ffn_local.contiguous(), *fp8_scale);
      }
    } else {
      residual =
          attention_hc_.combine(attn_output, residual, attn_post, attn_comb);
      torch::Tensor ffn_input;
      std::tie(ffn_input, ffn_pre, ffn_post, ffn_comb) =
          ffn_hc_.prepare(residual, attn_pre);
      if (fp8_scale.has_value()) {
        std::tie(ffn_local, ffn_local_fp8) =
            deepseek_v41_rms_norm_fp8_static(ffn_input,
                                             weights_.post_attention_norm,
                                             config_.attention.epsilon,
                                             *fp8_scale);
        LOG_FIRST_N(INFO, 2) << "V41_W5E_R31_NORM_FP8_ACTIVE local_rows=" << rows;
      } else {
        ffn_local = norm(ffn_input, weights_.post_attention_norm);
      }
    }
    pfm(pfe3);
    const auto ffn_output = moe_.forward_partitioned_prefill(
        ffn_local, input_ids, ffn_local_fp8);
    pfm(pfe4);
    if (pf_ffn_meta_in_flight) {
      pf_ffn_meta_ov->join(pf_ffn_meta_fut);
      ffn_pre = std::move(std::get<0>(pf_ffn_meta_fut));
      ffn_post = std::move(std::get<1>(pf_ffn_meta_fut));
      ffn_comb = std::move(std::get<2>(pf_ffn_meta_fut));
      pf_ffn_meta_in_flight = false;
    }
    auto out_res = ffn_hc_.combine(ffn_output, residual, ffn_post, ffn_comb);
    pfm(pfe5);
    if (do_pf_sub && pfe0 && pfe5) {
      musaEventSynchronize(pfe5);
      auto dt = [](musaEvent_t a, musaEvent_t b) {
        float ms = 0.0f;
        musaEventElapsedTime(&ms, a, b);
        return ms;
      };
      LOG(INFO) << "V41_W6E_PF_SUBOP layer=" << pf_lid << " valid_total=" << valid_total
                << " mhc_a=" << dt(pfe0, pfe1)
                << " attn=" << dt(pfe1, pfe2)
                << " mhc_m=" << dt(pfe2, pfe3)
                << " moe=" << dt(pfe3, pfe4)
                << " mhc_e=" << dt(pfe4, pfe5)
                << " sum_ms=" << dt(pfe0, pfe5);
      for (auto e : {pfe0, pfe1, pfe2, pfe3, pfe4, pfe5}) musaEventDestroy(e);
    }
    return {std::move(out_res), ffn_pre};
  }

  // W7B_P2_DECODER_PACKED_PREFILL: Packed multi-request early SP8 & late TP8 prefill
  std::tuple<torch::Tensor, torch::Tensor> forward_packed_prefill_early(
      const torch::Tensor& hidden,
      const torch::Tensor& carried_pre,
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
      const torch::Tensor& input_ids,
      const std::optional<torch::Tensor>& engram_embedding,
      const std::optional<torch::Tensor>& engram_mask,
      int64_t valid_total,
      const std::function<bool()>& on_kv_ready = {}) {
    CHECK(config_.prefill_query_partition && prefill_query_group_ != nullptr);
    ProcessGroup& group = *prefill_query_group_;
    const int64_t rows = hidden.size(0);
    const int64_t start = group.rank() * rows;
    CHECK_EQ(rows * group.world_size(), positions.numel());
    CHECK_EQ(input_ids.numel(), positions.numel());
    torch::Tensor residual = hidden;
    if (engram_embedding.has_value()) {
      std::optional<torch::Tensor> mask;
      if (engram_mask.has_value()) {
        mask = engram_mask->narrow(0, start, rows);
      }
      const torch::Tensor local_engram =
          engram_embedding->size(0) == rows
              ? engram_embedding.value()
              : engram_embedding->narrow(0, start, rows);
      residual = inject_engram(hidden, local_engram, mask, true);
    }
    CHECK_EQ(engram_embedding.has_value(), engram_ != nullptr);
    auto [attn_input, attn_pre, attn_post, attn_comb] =
        attention_hc_.prepare(residual, carried_pre);
    const torch::Tensor local = norm(attn_input, weights_.input_norm);
    const torch::Tensor attn_output =
        attention_.forward_packed_prefill_partitioned_local(local,
                                                            positions,
                                                            rope_table,
                                                            cache,
                                                            swa_table,
                                                            key_table,
                                                            index_table,
                                                            q_starts,
                                                            q_lens,
                                                            kv_lens,
                                                            shared,
                                                            group.rank(),
                                                            group.world_size(),
                                                            &group,
                                                            valid_total);
    if (on_kv_ready && !on_kv_ready()) {
      return {torch::Tensor(), torch::Tensor()};
    }
    residual =
        attention_hc_.combine(attn_output, residual, attn_post, attn_comb);
    auto [ffn_input, ffn_pre, ffn_post, ffn_comb] =
        ffn_hc_.prepare(residual, attn_pre);
    std::optional<torch::Tensor> ffn_local_fp8;
    torch::Tensor ffn_local;
    const std::optional<double> fp8_scale = moe_.prefill_fused_fp8_local_scale(
        static_cast<int64_t>(rows) * group.world_size());
    if (fp8_scale.has_value()) {
      std::tie(ffn_local, ffn_local_fp8) =
          deepseek_v41_rms_norm_fp8_static(ffn_input,
                                           weights_.post_attention_norm,
                                           config_.attention.epsilon,
                                           *fp8_scale);
    } else {
      ffn_local = norm(ffn_input, weights_.post_attention_norm);
    }
    const auto ffn_output = moe_.forward_partitioned_prefill(
        ffn_local, input_ids, ffn_local_fp8);
    auto out_res = ffn_hc_.combine(ffn_output, residual, ffn_post, ffn_comb);
    return {std::move(out_res), ffn_pre};
  }

  // W8P_DECODER_PACKED_LATE_PART
  std::tuple<torch::Tensor, torch::Tensor> forward_packed_prefill_late(
      const torch::Tensor& hidden,
      const torch::Tensor& carried_pre,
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
      const torch::Tensor& input_ids,
      const std::optional<torch::Tensor>& engram_embedding,
      const std::optional<torch::Tensor>& engram_mask,
      bool partitioned = false,
      const std::function<bool()>& on_kv_ready = {}) {
    torch::Tensor residual = hidden;
    if (engram_embedding.has_value()) {
      residual = inject_engram(hidden, engram_embedding, engram_mask, true);
    }
    CHECK_EQ(engram_embedding.has_value(), engram_ != nullptr);
    if (partitioned && prefill_query_group_ != nullptr && !moe_.is_dense()) {
      ProcessGroup& group = *prefill_query_group_;
      const int64_t rows = residual.size(0);
      auto [attn_input, attn_pre, attn_post, attn_comb] =
          attention_hc_.prepare(residual, carried_pre);
      torch::Tensor norm_local = norm(attn_input, weights_.input_norm).contiguous();
      static const bool w6p_ipc_ag =
          util::get_bool_env("XLLM_DSV41_W6P_IPC_PREFILL_AG", false);
      torch::Tensor norm_full;
      if (w6p_ipc_ag) {
        if (auto cag = musa_allgather_custom(&group, norm_local)) {
          norm_full = cag->reshape({group.world_size() * rows, norm_local.size(1)});
        }
      }
      if (!norm_full.defined()) {
        norm_full = group.allgather_base_sync(norm_local)
                        .reshape({group.world_size() * rows, norm_local.size(1)});
      }
      const torch::Tensor attn_local = attention_.forward_packed_prefill_late(
          norm_full,
          positions,
          rope_table,
          cache,
          swa_table,
          key_table,
          index_table,
          t_starts,
          t_lens,
          kv_lens,
          shared,
          /*reduce_scatter_out=*/true);
      if (on_kv_ready && !on_kv_ready()) {
        return {torch::Tensor(), torch::Tensor()};
      }
      residual = attention_hc_.combine(attn_local, residual, attn_post, attn_comb);
      auto [ffn_input, ffn_pre, ffn_post, ffn_comb] =
          ffn_hc_.prepare(residual, attn_pre);
      std::optional<torch::Tensor> ffn_local_fp8;
      torch::Tensor ffn_local;
      const std::optional<double> fp8_scale = moe_.prefill_fused_fp8_local_scale(
          rows * group.world_size());
      if (fp8_scale.has_value()) {
        std::tie(ffn_local, ffn_local_fp8) =
            deepseek_v41_rms_norm_fp8_static(ffn_input,
                                             weights_.post_attention_norm,
                                             config_.attention.epsilon,
                                             *fp8_scale);
      } else {
        ffn_local = norm(ffn_input, weights_.post_attention_norm);
      }
      const auto ffn_output = moe_.forward_partitioned_prefill(
          ffn_local, input_ids, ffn_local_fp8);
      auto out_res = ffn_hc_.combine(ffn_output, residual, ffn_post, ffn_comb);
      return {std::move(out_res), ffn_pre};
    }
    auto [attn_input, attn_pre, attn_post, attn_comb] =
        attention_hc_.prepare(residual, carried_pre);
    const torch::Tensor normalized = norm(attn_input, weights_.input_norm);
    const torch::Tensor attn_output = attention_.forward_packed_prefill_late(
        normalized,
        positions,
        rope_table,
        cache,
        swa_table,
        key_table,
        index_table,
        t_starts,
        t_lens,
        kv_lens,
        shared);
    if (on_kv_ready && !on_kv_ready()) {
      return {torch::Tensor(), torch::Tensor()};
    }
    return forward_tail(attn_output,
                        residual,
                        attn_pre,
                        attn_post,
                        attn_comb,
                        input_ids,
                        /*is_decode_step=*/false);
  }

  std::tuple<torch::Tensor, torch::Tensor> forward_batched_decode_dp8(
      const torch::Tensor& local_hidden,
      const torch::Tensor& local_carried_pre,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      const std::vector<int64_t>& context_lengths,
      std::vector<DeepseekV41AttentionRuntime>& shared,
      const std::optional<torch::Tensor>& local_input_ids,
      const std::optional<torch::Tensor>& local_engram_embedding,
      const std::optional<torch::Tensor>& local_engram_mask,
      int64_t r0,
      int64_t local_reqs,
      int64_t per_req_q,
      const std::optional<torch::Tensor>& precomputed_attn_norm = std::nullopt,
      const torch::Tensor* next_input_norm = nullptr,
      torch::Tensor* next_attn_norm_out = nullptr,
      const CarriedMhcMeta* precomputed_attn_meta = nullptr,
      const DeepseekV41HyperConnection* next_attn_hc = nullptr,
      CarriedMhcMeta* next_attn_meta_out = nullptr) {
    CHECK(prefill_query_group_ != nullptr && attention_group_ == nullptr);
    CHECK_EQ(local_engram_embedding.has_value(), engram_ != nullptr);
    torch::Tensor residual = local_hidden;
    if (engram_) {
      residual = engram_->forward(
          local_hidden, local_engram_embedding.value(), local_engram_mask);
    }
    torch::Tensor attn_norm, attn_pre, attn_post, attn_comb;
    const bool use_fast_mhc = attention_hc_.can_fused_decode_mhc(residual.size(0));
    if (use_fast_mhc && precomputed_attn_norm.has_value() &&
        precomputed_attn_norm->defined() && engram_ == nullptr) {
      attn_norm = precomputed_attn_norm.value();
      if (precomputed_attn_meta != nullptr && precomputed_attn_meta->defined()) {
        attn_pre = precomputed_attn_meta->pre;
        attn_post = precomputed_attn_meta->post;
        attn_comb = precomputed_attn_meta->comb;
      } else {
        std::tie(attn_pre, attn_post, attn_comb) =
            attention_hc_.prepare_meta_decode(residual);
      }
    } else if (use_fast_mhc) {
      std::tie(attn_norm, attn_pre, attn_post, attn_comb) =
          attention_hc_.prepare_and_norm_decode(
              residual, local_carried_pre, weights_.input_norm, config_.attention.epsilon);
    } else {
      torch::Tensor attn_input;
      std::tie(attn_input, attn_pre, attn_post, attn_comb) =
          attention_hc_.prepare(residual, local_carried_pre);
      attn_norm = norm(attn_input, weights_.input_norm);
    }
    const torch::Tensor attn_output = attention_.forward_batched_decode_dp8(
        attn_norm,
        positions,
        rope_table,
        cache,
        swa_table,
        key_table,
        index_table,
        context_lengths,
        shared,
        r0,
        local_reqs,
        per_req_q,
        prefill_query_group_);
    torch::Tensor ffn_norm, ffn_pre, ffn_post, ffn_comb;
    static const bool fuse_mid =
        util::get_bool_env("XLLM_DSV41_MHC_FUSE_MID_NORM", true);
    static const bool fuse_meta_norm_dp8 =
        util::get_bool_env("XLLM_DSV41_DECODE_MHC_FUSED_META_NORM", true);
    static const bool meta_fp32_dp8 =
        util::get_bool_env("XLLM_DSV41_MHC_META_FUSED_FP32", false);
    if (use_fast_mhc && fuse_mid && fuse_meta_norm_dp8) {
      std::tie(residual, ffn_norm, ffn_pre, ffn_post, ffn_comb) =
          kernel::musa::v13_mhc_post_norm_and_meta(
              attn_output, residual, attn_post, attn_comb, attn_pre,
              weights_.post_attention_norm, config_.attention.epsilon,
              ffn_hc_.fn_bf16(), ffn_hc_.fn_fp32(), ffn_hc_.scale(), ffn_hc_.base(),
              ffn_hc_.norm_eps(), ffn_hc_.sinkhorn_iters(), ffn_hc_.sinkhorn_eps(),
              meta_fp32_dp8);
    } else if (use_fast_mhc && fuse_mid) {
      std::tie(residual, ffn_norm) = kernel::musa::v13_mhc_post_and_pre_norm(
          attn_output, residual, attn_post, attn_comb, attn_pre,
          weights_.post_attention_norm, config_.attention.epsilon);
      std::tie(ffn_pre, ffn_post, ffn_comb) = ffn_hc_.prepare_meta_decode(residual);
    } else {
      residual =
          attention_hc_.combine(attn_output, residual, attn_post, attn_comb);
      auto [ffn_input, fp, fpo, fc] = ffn_hc_.prepare(residual, attn_pre);
      ffn_pre = std::move(fp);
      ffn_post = std::move(fpo);
      ffn_comb = std::move(fc);
      ffn_norm = norm(ffn_input, weights_.post_attention_norm);
    }
    static const bool cross_layer =
        util::get_bool_env("XLLM_DSV41_DECODE_MHC_CROSS_LAYER", true);
    DeepseekV41FusedMhcTail dp8_mhc_tail;
    if (use_fast_mhc && !fuse_meta_norm_dp8) {
      dp8_mhc_tail.residual = &residual;
      dp8_mhc_tail.h_post = &ffn_post;
      dp8_mhc_tail.h_comb = &ffn_comb;
      dp8_mhc_tail.eps = config_.attention.epsilon;
      if (cross_layer && next_input_norm != nullptr && next_attn_norm_out != nullptr) {
        dp8_mhc_tail.h_pre = &ffn_pre;
        dp8_mhc_tail.norm_w = next_input_norm;
      }
    }
    const torch::Tensor ffn_output = moe_.forward_dp_sharded_decode(
        ffn_norm, local_input_ids, dp8_mhc_tail.residual ? &dp8_mhc_tail : nullptr);
    if (dp8_mhc_tail.applied) {
      if (next_attn_norm_out != nullptr && dp8_mhc_tail.norm_out.defined()) {
        *next_attn_norm_out = std::move(dp8_mhc_tail.norm_out);
      }
      return {std::move(dp8_mhc_tail.res1_out), ffn_pre};
    }
    if (use_fast_mhc && cross_layer && next_input_norm != nullptr &&
        next_attn_norm_out != nullptr) {
      if (fuse_meta_norm_dp8 && next_attn_hc != nullptr && next_attn_meta_out != nullptr) {
        auto [next_res, next_norm, np, npo, nc] =
            kernel::musa::v13_mhc_post_norm_and_meta(
                ffn_output, residual, ffn_post, ffn_comb, ffn_pre,
                *next_input_norm, config_.attention.epsilon,
                next_attn_hc->fn_bf16(), next_attn_hc->fn_fp32(),
                next_attn_hc->scale(), next_attn_hc->base(),
                next_attn_hc->norm_eps(), next_attn_hc->sinkhorn_iters(),
                next_attn_hc->sinkhorn_eps(), meta_fp32_dp8);
        *next_attn_norm_out = std::move(next_norm);
        next_attn_meta_out->pre = std::move(np);
        next_attn_meta_out->post = std::move(npo);
        next_attn_meta_out->comb = std::move(nc);
        return {std::move(next_res), ffn_pre};
      }
      auto [next_res, next_norm] = kernel::musa::v13_mhc_post_and_pre_norm(
          ffn_output, residual, ffn_post, ffn_comb, ffn_pre,
          *next_input_norm, config_.attention.epsilon);
      *next_attn_norm_out = std::move(next_norm);
      return {std::move(next_res), ffn_pre};
    }
    return {ffn_hc_.combine(ffn_output, residual, ffn_post, ffn_comb), ffn_pre};
  }

  // Wave 5A (Claude R27 + pad_tail support): publish compressed KV for the
  // last source layer over all rows before the 128-row tail switch.
  void write_tail_source_kv(
      const torch::Tensor& hidden,
      const torch::Tensor& carried_pre,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      int64_t context_length,
      DeepseekV41AttentionRuntime& shared,
      const std::optional<torch::Tensor>& engram_embedding,
      const std::optional<torch::Tensor>& engram_mask,
      bool rows_partitioned,
      int64_t valid_total = -1) {
    CHECK(config_.attention.mode == DeepseekV41AttentionMode::FULL);
    CHECK_EQ(shared.decode_capacity, 0);
    const int64_t total = positions.numel();
    torch::Tensor residual = hidden;
    if (rows_partitioned) {
      CHECK(prefill_query_group_ != nullptr);
      const int64_t rows = hidden.size(0);
      const int64_t start = prefill_query_group_->rank() * rows;
      CHECK_EQ(rows * prefill_query_group_->world_size(), total);
      if (engram_embedding.has_value()) {
        std::optional<torch::Tensor> mask;
        if (engram_mask.has_value()) {
          mask = engram_mask->narrow(0, start, rows);
        }
        const torch::Tensor local_engram =
            engram_embedding->size(0) == rows
                ? engram_embedding.value()
                : engram_embedding->narrow(0, start, rows);
        residual = inject_engram(hidden, local_engram, mask, /*prefill=*/true);
      }
    } else {
      CHECK_EQ(hidden.size(0), total);
      residual = inject_engram(hidden, engram_embedding, engram_mask, true);
    }
    const auto prepared = attention_hc_.prepare(residual, carried_pre);
    const torch::Tensor normalized =
        norm(std::get<0>(prepared), weights_.input_norm);
    attention_.write_tail_source_kv(normalized,
                                    positions,
                                    rope_table,
                                    cache,
                                    swa_table,
                                    key_table,
                                    index_table,
                                    context_length,
                                    total,
                                    shared,
                                    rows_partitioned ? prefill_query_group_
                                                     : nullptr,
                                    valid_total);
  }

  // Wave 5A-8: MUSA-Graph exact sub-block micro-profiler for 1 decode layer.
  void profile_decode_subblocks(
      int64_t layer_idx,
      const torch::Tensor& hidden,
      const torch::Tensor& carried_pre,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      int64_t context_length,
      DeepseekV41AttentionRuntime& shared,
      const std::optional<torch::Tensor>& input_ids) {
    if (!attention_.decode_h8_enabled() || moe_.is_dense() ||
        !moe_.decode_shared_tp8_ready()) {
      return;
    }
    const int dev = hidden.get_device();
    auto stream = c10::musa::getCurrentMUSAStream(dev);
    auto bench = [&](const char* name, auto&& fn) -> double {
      // Warmup 3x, then time 20 replays with MUSA events on current stream.
      for (int i = 0; i < 3; ++i) fn();
      stream.synchronize();
      musaEvent_t ev0, ev1;
      musaEventCreate(&ev0);
      musaEventCreate(&ev1);
      // Capture single-op/subblock graph to remove ALL host launch gaps!
      auto g = std::make_unique<MusaGraphHandle>();
      g->capture_begin(at::musa::graph_pool_handle(),
                       musaStreamCaptureModeThreadLocal);
      fn();
      g->capture_end();
      finalize_musa_custom_allreduce_graphs();
      stream.synchronize();
      musaEventRecord(ev0, stream.stream());
      constexpr int kIters = 20;
      for (int i = 0; i < kIters; ++i) g->replay();
      musaEventRecord(ev1, stream.stream());
      musaEventSynchronize(ev1);
      float ms = 0.0f;
      musaEventElapsedTime(&ms, ev0, ev1);
      musaEventDestroy(ev0);
      musaEventDestroy(ev1);
      g->reset();
      return static_cast<double>(ms) / kIters * 1000.0;  // microseconds
    };
    // Prepare intermediate tensors once cleanly (non-destructive on copy).
    auto [attn_in, attn_pre, attn_post, attn_comb] =
        attention_hc_.prepare(hidden, carried_pre);
    torch::Tensor attn_norm = norm(attn_in, weights_.input_norm);
    auto [q, cur_kv, qr] =
        attention_.profile_prepare_tp8(attn_norm, positions, rope_table);
    torch::Tensor att = attention_.profile_attend_tp8(
        attn_norm, positions, rope_table, cache, swa_table, key_table,
        index_table, context_length, shared, q, cur_kv, qr);
    torch::Tensor out_part =
        attention_.profile_out_proj_tp8(att, positions, rope_table);
    torch::Tensor attn_out =
        musa_allreduce_tp_custom(attention_.decode_tp_group(), out_part).value();
    torch::Tensor res1 =
        attention_hc_.combine(attn_out, hidden, attn_post, attn_comb);
    auto [ffn_in, ffn_pre, ffn_post, ffn_comb] =
        ffn_hc_.prepare(res1, attn_pre);
    torch::Tensor ffn_norm = norm(ffn_in, weights_.post_attention_norm);
    auto [rw, idx] = moe_.profile_gate(ffn_norm, input_ids);
    torch::Tensor routed = moe_.profile_w4a8(ffn_norm, idx, rw);
    torch::Tensor sh = moe_.compute_shared_tp8(ffn_norm);
    torch::Tensor ar_in = routed.clone();
    auto ep_red = musa_allreduce_tp_custom(moe_.ep_group(), ar_in).value();
    stream.synchronize();

    const double us_mhc_a = bench("mhc_a", [&]() {
      if (attention_hc_.can_fused_decode_mhc(hidden.size(0))) {
        (void)attention_hc_.prepare_and_norm_decode(
            hidden, carried_pre, weights_.input_norm, config_.attention.epsilon);
      } else {
        auto t = attention_hc_.prepare(hidden, carried_pre);
        (void)norm(std::get<0>(t), weights_.input_norm);
      }
    });
    const double us_prep = bench("prep", [&]() {
      (void)attention_.profile_prepare_tp8(attn_norm, positions, rope_table);
    });
    const double us_attend = bench("attend", [&]() {
      (void)attention_.profile_attend_tp8(
          attn_norm, positions, rope_table, cache, swa_table, key_table,
          index_table, context_length, shared, q, cur_kv, qr);
    });
    const double us_oproj = bench("oproj", [&]() {
      (void)attention_.profile_out_proj_tp8(att, positions, rope_table);
    });
    const double us_tp_ar = bench("tp_ar", [&]() {
      (void)musa_allreduce_tp_custom(attention_.decode_tp_group(), out_part);
    });
    const double us_mhc_m = bench("mhc_m", [&]() {
      if (ffn_hc_.can_fused_decode_mhc(hidden.size(0))) {
        auto [r, n] = kernel::musa::v13_mhc_post_and_pre_norm(
            attn_out, hidden, attn_post, attn_comb, attn_pre,
            weights_.post_attention_norm, config_.attention.epsilon);
        (void)ffn_hc_.prepare_meta_decode(r);
      } else {
        auto r = attention_hc_.combine(attn_out, hidden, attn_post, attn_comb);
        auto t = ffn_hc_.prepare(r, attn_pre);
        (void)norm(std::get<0>(t), weights_.post_attention_norm);
      }
    });
    const double us_gate = bench("gate", [&]() {
      (void)moe_.profile_gate(ffn_norm, input_ids);
    });
    const double us_w4a8 = bench("w4a8", [&]() {
      (void)moe_.profile_w4a8(ffn_norm, idx, rw);
    });
    const double us_shared = bench("shared", [&]() {
      (void)moe_.compute_shared_tp8(ffn_norm);
    });
    const double us_ep_ar = bench("ep_ar", [&]() {
      (void)musa_allreduce_tp_custom(moe_.ep_group(), ar_in);
    });
    const double us_mhc_e = bench("mhc_e", [&]() {
      (void)ffn_hc_.combine(ep_red, res1, ffn_post, ffn_comb);
    });
    const double tot = us_mhc_a + us_prep + us_attend + us_oproj + us_tp_ar +
                       us_mhc_m + us_gate + us_w4a8 + us_shared + us_ep_ar + us_mhc_e;
    if (layer_idx == 2) {
      attention_.profile_l2_detail(
          attn_norm, positions, rope_table, cache, swa_table, key_table,
          index_table, context_length, shared, qr);
    }
    if (attention_.decode_tp_group()->rank() == 0) {
      LOG(INFO) << "V41_SUBGRAPH_PROF layer=" << layer_idx
                << " q=" << hidden.size(0) << " kv=" << context_length
                << " total_us=" << tot
                << " | mhc_a=" << us_mhc_a
                << " prep_tp8=" << us_prep
                << " attend=" << us_attend
                << " oproj_tp8=" << us_oproj
                << " tp_ar=" << us_tp_ar
                << " mhc_m=" << us_mhc_m
                << " gate=" << us_gate
                << " w4a8=" << us_w4a8
                << " shared=" << us_shared
                << " ep_ar=" << us_ep_ar
                << " mhc_e=" << us_mhc_e;
    }
  }

  void profile_batched_subblocks(
      int64_t layer_idx,
      const torch::Tensor& hidden,
      const torch::Tensor& carried_pre,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      const std::vector<int64_t>& context_lengths,
      std::vector<DeepseekV41AttentionRuntime>& shared,
      const std::optional<torch::Tensor>& input_ids) {
    // W8_XRAY_INGRAPH_BENCH
    if (!attention_.decode_h8_enabled()) {
      return;
    }
    const bool w8_xray = util::get_bool_env("XLLM_V41_W8_XRAY", false);
    if (!w8_xray && (moe_.is_dense() || !moe_.decode_shared_tp8_ready())) {
      return;
    }
    const int dev = hidden.get_device();
    auto stream = c10::musa::getCurrentMUSAStream(dev);
    auto bench = [&](auto&& fn) -> double {
      for (int i = 0; i < 2; ++i) fn();
      stream.synchronize();
      musaEvent_t ev0, ev1;
      musaEventCreate(&ev0);
      musaEventCreate(&ev1);
      auto g = std::make_unique<MusaGraphHandle>();
      g->capture_begin(at::musa::graph_pool_handle(),
                       musaStreamCaptureModeThreadLocal);
      constexpr int kInGraphIters = 12;
      if (w8_xray) {
        for (int i = 0; i < kInGraphIters; ++i) fn();
      } else {
        fn();
      }
      g->capture_end();
      finalize_musa_custom_allreduce_graphs();
      stream.synchronize();
      if (w8_xray) {
        g->replay();
        stream.synchronize();
        musaEventRecord(ev0, stream.stream());
        g->replay();
        musaEventRecord(ev1, stream.stream());
      } else {
        musaEventRecord(ev0, stream.stream());
        for (int i = 0; i < kInGraphIters; ++i) g->replay();
        musaEventRecord(ev1, stream.stream());
      }
      musaEventSynchronize(ev1);
      float ms = 0.0f;
      musaEventElapsedTime(&ms, ev0, ev1);
      musaEventDestroy(ev0);
      musaEventDestroy(ev1);
      g->reset();
      return static_cast<double>(ms) / kInGraphIters * 1000.0;
    };
    if (moe_.is_dense()) {
      auto [attn_in, attn_pre, attn_post, attn_comb] =
          attention_hc_.prepare(hidden, carried_pre);
      torch::Tensor attn_norm = norm(attn_in, weights_.input_norm);
      std::vector<DeepseekV41AttentionRuntime> sh_copy = shared;
      torch::Tensor attn_part = attention_.forward_batched_decode(
          attn_norm, positions, rope_table, cache, swa_table, key_table, index_table,
          context_lengths, sh_copy, attention_.decode_tp_group(), /*skip_tp8_allreduce=*/true);
      torch::Tensor attn_out =
          musa_allreduce_tp_custom(attention_.decode_tp_group(), attn_part).value();
      torch::Tensor res1 = attention_hc_.combine(attn_out, hidden, attn_post, attn_comb);
      auto [ffn_in, ffn_pre, ffn_post, ffn_comb] = ffn_hc_.prepare(res1, attn_pre);
      torch::Tensor ffn_norm = norm(ffn_in, weights_.post_attention_norm);
      stream.synchronize();
      const double us_whole = bench([&]() {
        std::vector<DeepseekV41AttentionRuntime> tmp = shared;
        (void)forward_batched_decode(
            hidden, carried_pre, positions, rope_table, cache, swa_table,
            key_table, index_table, context_lengths, tmp, input_ids,
            std::nullopt, std::nullopt);
      });
      const double us_attn = bench([&]() {
        std::vector<DeepseekV41AttentionRuntime> tmp = shared;
        (void)attention_.forward_batched_decode(
            attn_norm, positions, rope_table, cache, swa_table, key_table, index_table,
            context_lengths, tmp, attention_.decode_tp_group(), /*skip_tp8_allreduce=*/true);
      });
      const double us_dense = bench([&]() {
        (void)moe_.profile_dense_ffn(ffn_norm);
      });
      if (attention_.decode_tp_group()->rank() == 0) {
        LOG(INFO) << "V41_W8_XRAY_DENSE layer=" << layer_idx
                  << " rows=" << hidden.size(0)
                  << " whole=" << us_whole
                  << " attn=" << us_attn
                  << " dense_ffn=" << us_dense;
      }
      return;
    }
    auto [attn_in, attn_pre, attn_post, attn_comb] =
        attention_hc_.prepare(hidden, carried_pre);
    torch::Tensor attn_norm = norm(attn_in, weights_.input_norm);
    std::vector<DeepseekV41AttentionRuntime> sh_copy = shared;
    torch::Tensor attn_part = attention_.forward_batched_decode(
        attn_norm, positions, rope_table, cache, swa_table, key_table, index_table,
        context_lengths, sh_copy, attention_.decode_tp_group(), /*skip_tp8_allreduce=*/true);
    torch::Tensor attn_out =
        musa_allreduce_tp_custom(attention_.decode_tp_group(), attn_part).value();
    torch::Tensor res1 = attention_hc_.combine(attn_out, hidden, attn_post, attn_comb);
    auto [ffn_in, ffn_pre, ffn_post, ffn_comb] = ffn_hc_.prepare(res1, attn_pre);
    torch::Tensor ffn_norm = norm(ffn_in, weights_.post_attention_norm);
    auto [rw, idx] = moe_.profile_gate(ffn_norm, input_ids);
    torch::Tensor routed = moe_.profile_w4a8(ffn_norm, idx, rw);
    torch::Tensor ar_in = routed.clone();
    auto ep_red = musa_allreduce_tp_custom(moe_.ep_group(), ar_in).value();
    stream.synchronize();

    const double us_mhc_a = bench([&]() {
      (void)attention_hc_.prepare_and_norm_decode(
          hidden, carried_pre, weights_.input_norm, config_.attention.epsilon);
    });
    const double us_prep = bench([&]() {
      (void)attention_.profile_prepare_tp8(attn_norm, positions, rope_table);
    });
    const double us_attn_all = bench([&]() {
      std::vector<DeepseekV41AttentionRuntime> tmp = shared;
      (void)attention_.forward_batched_decode(
          attn_norm, positions, rope_table, cache, swa_table, key_table, index_table,
          context_lengths, tmp, attention_.decode_tp_group(), /*skip_tp8_allreduce=*/true);
    });
    const double us_tp_ar = bench([&]() {
      (void)musa_allreduce_tp_custom(attention_.decode_tp_group(), attn_part);
    });
    const double us_mhc_m = bench([&]() {
      auto [r, n] = kernel::musa::v13_mhc_post_and_pre_norm(
          attn_out, hidden, attn_post, attn_comb, attn_pre,
          weights_.post_attention_norm, config_.attention.epsilon);
      (void)ffn_hc_.prepare_meta_decode(r);
    });
    const double us_gate = bench([&]() {
      (void)moe_.profile_gate(ffn_norm, input_ids);
    });
    const double us_w4a8 = bench([&]() {
      (void)moe_.profile_w4a8(ffn_norm, idx, rw);
    });
    const double us_shared = bench([&]() {
      (void)moe_.compute_shared_tp8(ffn_norm);
    });
    const double us_ep_ar = bench([&]() {
      (void)musa_allreduce_tp_custom(moe_.ep_group(), ar_in);
    });
    const double us_mhc_e = bench([&]() {
      (void)ffn_hc_.combine(ep_red, res1, ffn_post, ffn_comb);
    });
    const double us_fused_ar_mhc = bench([&]() {
      torch::Tensor ap = attn_part;
      (void)musa_allreduce_mhc_post_norm_custom(
          attention_.decode_tp_group(), ap, std::nullopt,
          hidden, attn_post, attn_comb, attn_pre,
          weights_.post_attention_norm, config_.attention.epsilon);
    });
    // W8_XRAY_EXTRA_SUBOPS
    double us_whole = 0.0, us_mhc_a_norm = 0.0, us_mhc_a_meta = 0.0;
    // W8_XRAY_WMMA_SIDEBYSIDE
    double us_mhc_m_post = 0.0, us_mhc_m_meta = 0.0, us_moe_full = 0.0, us_w8_wmma = 0.0;
    DeepseekV41W4A8Experts::W4A8ProfileParts w4p;
    if (w8_xray) {
      us_whole = bench([&]() {
        std::vector<DeepseekV41AttentionRuntime> tmp = shared;
        (void)forward_batched_decode(
            hidden, carried_pre, positions, rope_table, cache, swa_table,
            key_table, index_table, context_lengths, tmp, input_ids,
            std::nullopt, std::nullopt);
      });
      us_mhc_a_norm = bench([&]() {
        (void)kernel::musa::v13_mhc_pre_combine_rmsnorm(
            hidden, carried_pre, weights_.input_norm, config_.attention.epsilon);
      });
      us_mhc_a_meta = bench([&]() {
        (void)attention_hc_.prepare_meta_decode(hidden);
      });
      us_mhc_m_post = bench([&]() {
        (void)kernel::musa::v13_mhc_post_and_pre_norm(
            attn_out, hidden, attn_post, attn_comb, attn_pre,
            weights_.post_attention_norm, config_.attention.epsilon);
      });
      us_mhc_m_meta = bench([&]() {
        (void)ffn_hc_.prepare_meta_decode(res1);
      });
      us_moe_full = bench([&]() {
        (void)moe_.forward(ffn_norm, input_ids, nullptr);
      });
      // W8_XRAY_WMMA_BENCH
      if (moe_.w4a8_ptr() != nullptr) {
        w4p = moe_.w4a8_ptr()->profile_parts(ffn_norm, idx, rw, bench);
        if (ffn_norm.size(0) <= 128 && ffn_norm.scalar_type() == torch::kBFloat16) {
          us_w8_wmma = bench([&]() {
            (void)moe_.w4a8_ptr()->forward_w8_wmma(ffn_norm, idx, rw, true);
          });
        }
      }
    }
    if (attention_.decode_tp_group()->rank() == 0) {
      const double tot = us_mhc_a + us_attn_all + us_tp_ar + us_mhc_m +
                         us_gate + us_w4a8 + us_shared + us_ep_ar + us_mhc_e;
      LOG(INFO) << "V41_B4_SUBOP_PROF layer=" << layer_idx
                << " rows=" << hidden.size(0)
                << " whole=" << us_whole
                << " total_us=" << tot
                << " | mhc_a=" << us_mhc_a
                << " (norm=" << us_mhc_a_norm << ",meta=" << us_mhc_a_meta << ")"
                << " attn_all=" << us_attn_all
                << " (prep=" << us_prep << ")"
                << " tp_ar=" << us_tp_ar
                << " mhc_m=" << us_mhc_m
                << " (post=" << us_mhc_m_post << ",meta=" << us_mhc_m_meta << ")"
                << " fused_ar_mhc=" << us_fused_ar_mhc
                << " | moe_full=" << us_moe_full
                << " gate=" << us_gate
                << " w4a8=" << us_w4a8
                << " w8_wmma=" << us_w8_wmma
                << " (disp=" << w4p.disp_us << ",g1=" << w4p.g1_us
                << ",sw=" << w4p.swiglu_us << ",g2=" << w4p.g2_us
                << ",cb=" << w4p.comb_us << ",actE=" << w4p.active_experts
                << ",maxC=" << w4p.max_count << ",cap=" << w4p.cap << ")"
                << " shared=" << us_shared
                << " ep_ar=" << us_ep_ar
                << " mhc_e=" << us_mhc_e;
    }
  }

  std::tuple<torch::Tensor, torch::Tensor> forward_batched_decode(
      const torch::Tensor& hidden,
      const torch::Tensor& carried_pre,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const DeepseekV41AttentionCache& cache,
      const torch::Tensor& swa_table,
      const torch::Tensor& key_table,
      const torch::Tensor& index_table,
      const std::vector<int64_t>& context_lengths,
      std::vector<DeepseekV41AttentionRuntime>& shared,
      const std::optional<torch::Tensor>& input_ids,
      const std::optional<torch::Tensor>& engram_embedding,
      const std::optional<torch::Tensor>& engram_mask,
      const std::optional<torch::Tensor>& precomputed_attn_norm = std::nullopt,
      const torch::Tensor* next_input_norm = nullptr,
      torch::Tensor* next_attn_norm_out = nullptr,
      const CarriedMhcMeta* precomputed_attn_meta = nullptr,
      const DeepseekV41HyperConnection* next_attn_hc = nullptr,
      CarriedMhcMeta* next_attn_meta_out = nullptr) {
    CHECK_EQ(engram_embedding.has_value(), engram_ != nullptr);
    torch::Tensor residual = hidden;
    if (engram_) {
      residual =
          engram_->forward(hidden, engram_embedding.value(), engram_mask);
    }
    torch::Tensor attn_norm, attn_pre, attn_post, attn_comb;
    const bool use_fast_mhc = attention_hc_.can_fused_decode_mhc(residual.size(0));
    static const bool mhc_meta_overlap_bd =
        util::get_bool_env("XLLM_DSV41_DECODE_MHC_META_OVERLAP", true);
    static const bool fuse_pre_norm_bd =
        util::get_bool_env("XLLM_DSV41_MHC_FUSE_PRE_NORM", true);
    bool attn_meta_in_flight = false;
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> attn_meta_future;
    DeepseekV41MhcMetaOverlap* attn_meta_ov = nullptr;
    if (use_fast_mhc && precomputed_attn_norm.has_value() &&
        precomputed_attn_norm->defined() && engram_ == nullptr) {
      attn_norm = precomputed_attn_norm.value();
      if (precomputed_attn_meta != nullptr && precomputed_attn_meta->defined()) {
        attn_pre = precomputed_attn_meta->pre;
        attn_post = precomputed_attn_meta->post;
        attn_comb = precomputed_attn_meta->comb;
      } else if (mhc_meta_overlap_bd) {
        residual = residual.contiguous();
        auto& ov = DeepseekV41MhcMetaOverlap::for_device(residual.device());
        if (ov.can_fork()) {
          attn_meta_ov = &ov;
          attn_meta_future = ov.launch(residual, [&]() {
            return attention_hc_.prepare_meta_decode(residual);
          });
          attn_meta_in_flight = true;
          LOG_FIRST_N(INFO, 2) << "V41_W5J_BATCHED_ATTN_MHC_META_OVERLAP_ACTIVE rows=" << residual.size(0);
        } else {
          std::tie(attn_pre, attn_post, attn_comb) =
              attention_hc_.prepare_meta_decode(residual);
        }
      } else {
        std::tie(attn_pre, attn_post, attn_comb) =
            attention_hc_.prepare_meta_decode(residual);
      }
    } else if (use_fast_mhc) {
      if (mhc_meta_overlap_bd && fuse_pre_norm_bd) {
        residual = residual.contiguous();
        auto& ov = DeepseekV41MhcMetaOverlap::for_device(residual.device());
        if (ov.can_fork()) {
          attn_meta_ov = &ov;
          attn_meta_future = ov.launch(residual, [&]() {
            return attention_hc_.prepare_meta_decode(residual);
          });
          attn_meta_in_flight = true;
          attn_norm = kernel::musa::v13_mhc_pre_combine_rmsnorm(
              residual, carried_pre, weights_.input_norm, config_.attention.epsilon);
        } else {
          std::tie(attn_norm, attn_pre, attn_post, attn_comb) =
              attention_hc_.prepare_and_norm_decode(
                  residual, carried_pre, weights_.input_norm, config_.attention.epsilon);
        }
      } else {
        std::tie(attn_norm, attn_pre, attn_post, attn_comb) =
            attention_hc_.prepare_and_norm_decode(
                residual, carried_pre, weights_.input_norm, config_.attention.epsilon);
      }
    } else {
      torch::Tensor attn_input;
      std::tie(attn_input, attn_pre, attn_post, attn_comb) =
          attention_hc_.prepare(residual, carried_pre);
      attn_norm = norm(attn_input, weights_.input_norm);
    }
    static const bool fused_ar_mhc_bd =
        util::get_bool_env("XLLM_DSV41_DECODE_AR_MHC_FUSED", true);
    static const bool fuse_mid_bd =
        util::get_bool_env("XLLM_DSV41_MHC_FUSE_MID_NORM", true);
    static const bool fuse_meta_norm_bd =
        util::get_bool_env("XLLM_DSV41_DECODE_MHC_FUSED_META_NORM", false);
    static const int64_t w7f_ar_mhc_max_m_bd =
        util::get_int_env("XLLM_DSV41_DECODE_AR_MHC_FUSED_MAX_M", 0);
    const bool try_fuse_bd =
        fused_ar_mhc_bd && fuse_mid_bd && !fuse_meta_norm_bd && use_fast_mhc &&
        (w7f_ar_mhc_max_m_bd <= 0 || attn_norm.size(0) <= w7f_ar_mhc_max_m_bd) &&
        !shared.empty() &&
        attention_.can_skip_tp8_allreduce_batched(attn_norm.size(0), shared[0].decode_capacity);
    ProcessGroup* batched_idx_tp =
        attention_group_ != nullptr ? attention_group_ : attention_.decode_tp_group();
    torch::Tensor attn_output =
        attention_.forward_batched_decode(attn_norm,
                                          positions,
                                          rope_table,
                                          cache,
                                          swa_table,
                                          key_table,
                                          index_table,
                                          context_lengths,
                                          shared,
                                          batched_idx_tp,
                                          /*skip_tp8_allreduce=*/try_fuse_bd);
    if (attn_meta_in_flight) {
      attn_meta_ov->join(attn_meta_future);
      attn_pre = std::move(std::get<0>(attn_meta_future));
      attn_post = std::move(std::get<1>(attn_meta_future));
      attn_comb = std::move(std::get<2>(attn_meta_future));
    }
    if (try_fuse_bd) {
      auto fused_mid = musa_allreduce_mhc_post_norm_custom(
          attention_.decode_tp_group(), attn_output, std::nullopt,
          residual, attn_post, attn_comb, attn_pre,
          weights_.post_attention_norm, config_.attention.epsilon);
      if (fused_mid.has_value()) {
        LOG_FIRST_N(INFO, 2) << "V41_W5G_FUSED_BATCHED_ATTN_AR_MHC_ACTIVE rows=" << residual.size(0);
        return finish_eager_after_mid(
            std::move(fused_mid->first), std::move(fused_mid->second),
            input_ids, /*is_decode_step=*/true,
            next_input_norm, next_attn_norm_out, next_attn_hc, next_attn_meta_out);
      }
      auto red = musa_allreduce_tp_custom(attention_.decode_tp_group(), attn_output);
      CHECK(red.has_value()) << "Fallback TP8 batched custom AR failed";
      attn_output = std::move(*red);
    }
    return forward_tail(
        attn_output, residual, attn_pre, attn_post, attn_comb, input_ids,
        true, next_input_norm, next_attn_norm_out, next_attn_hc, next_attn_meta_out);
  }

  std::tuple<torch::Tensor, torch::Tensor> forward_draft_block(
      const torch::Tensor& hidden,
      const torch::Tensor& carried_pre,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const torch::Tensor& swa_cache,
      const torch::Tensor& swa_table,
      const std::vector<int64_t>& previous_contexts,
      const torch::Tensor& input_ids,
      const std::optional<torch::Tensor>& device_context = std::nullopt,
      const std::optional<torch::Tensor>& precomputed_attn_norm = std::nullopt,
      const torch::Tensor* next_input_norm = nullptr,
      torch::Tensor* next_attn_norm_out = nullptr,
      const CarriedMhcMeta* precomputed_attn_meta = nullptr,
      const DeepseekV41HyperConnection* next_attn_hc = nullptr,
      CarriedMhcMeta* next_attn_meta_out = nullptr) {
    CHECK(engram_ == nullptr);
    CHECK_EQ(config_.attention.ratio, 0);
    CHECK(!config_.decode_ffn_tail_graph)
        << "The first DSpark body only supports explicit eager block execution";
    torch::Tensor normalized, attn_pre, attn_post, attn_comb;
    torch::Tensor hidden_c = hidden;
    const bool use_fast_mhc = attention_hc_.can_fused_decode_mhc(hidden.size(0));
    static const bool mhc_meta_overlap_dr =
        util::get_bool_env("XLLM_DSV41_DECODE_MHC_META_OVERLAP", true);
    static const bool fuse_pre_norm_dr =
        util::get_bool_env("XLLM_DSV41_MHC_FUSE_PRE_NORM", true);
    bool attn_meta_in_flight = false;
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> attn_meta_future;
    DeepseekV41MhcMetaOverlap* attn_meta_ov = nullptr;
    if (use_fast_mhc && precomputed_attn_norm.has_value() &&
        precomputed_attn_norm->defined()) {
      normalized = precomputed_attn_norm.value();
      if (precomputed_attn_meta != nullptr && precomputed_attn_meta->defined()) {
        attn_pre = precomputed_attn_meta->pre;
        attn_post = precomputed_attn_meta->post;
        attn_comb = precomputed_attn_meta->comb;
      } else if (mhc_meta_overlap_dr) {
        hidden_c = hidden.contiguous();
        auto& ov = DeepseekV41MhcMetaOverlap::for_device(hidden_c.device());
        if (ov.can_fork()) {
          attn_meta_ov = &ov;
          attn_meta_future = ov.launch(hidden_c, [&]() {
            return attention_hc_.prepare_meta_decode(hidden_c, /*overlapped=*/true);
          });
          attn_meta_in_flight = true;
        } else {
          std::tie(attn_pre, attn_post, attn_comb) =
              attention_hc_.prepare_meta_decode(hidden_c);
        }
      } else {
        std::tie(attn_pre, attn_post, attn_comb) =
            attention_hc_.prepare_meta_decode(hidden);
      }
    } else if (use_fast_mhc) {
      if (mhc_meta_overlap_dr && fuse_pre_norm_dr) {
        hidden_c = hidden.contiguous();
        auto& ov = DeepseekV41MhcMetaOverlap::for_device(hidden_c.device());
        if (ov.can_fork()) {
          attn_meta_ov = &ov;
          attn_meta_future = ov.launch(hidden_c, [&]() {
            return attention_hc_.prepare_meta_decode(hidden_c);
          });
          attn_meta_in_flight = true;
          normalized = kernel::musa::v13_mhc_pre_combine_rmsnorm(
              hidden_c, carried_pre, weights_.input_norm, config_.attention.epsilon);
        } else {
          std::tie(normalized, attn_pre, attn_post, attn_comb) =
              attention_hc_.prepare_and_norm_decode(
                  hidden_c, carried_pre, weights_.input_norm, config_.attention.epsilon);
        }
      } else {
        std::tie(normalized, attn_pre, attn_post, attn_comb) =
            attention_hc_.prepare_and_norm_decode(
                hidden, carried_pre, weights_.input_norm, config_.attention.epsilon);
      }
    } else {
      torch::Tensor attn_input;
      std::tie(attn_input, attn_pre, attn_post, attn_comb) =
          attention_hc_.prepare(hidden, carried_pre);
      normalized = norm(attn_input, weights_.input_norm);
    }
    const torch::Tensor attn_output =
        device_context.has_value()
            ? attention_.forward_draft_block_static(normalized,
                                                    positions,
                                                    rope_table,
                                                    swa_cache,
                                                    swa_table,
                                                    device_context.value())
            : attention_.forward_draft_block(normalized,
                                             positions,
                                             rope_table,
                                             swa_cache,
                                             swa_table,
                                             previous_contexts);
    if (attn_meta_in_flight) {
      attn_meta_ov->join(attn_meta_future);
      attn_pre = std::move(std::get<0>(attn_meta_future));
      attn_post = std::move(std::get<1>(attn_meta_future));
      attn_comb = std::move(std::get<2>(attn_meta_future));
    }
    // Wave 5T-5: Fuse Draft TP8 AR + mHC post+pre_norm + overlapped ffn_meta_ov!
    static const bool w5t_draft_fast_attn =
        util::get_bool_env("XLLM_DSV41_W5T_DRAFT_FAST_ATTN", false);
    static const bool fused_ar_mhc_dr =
        util::get_bool_env("XLLM_DSV41_DECODE_AR_MHC_FUSED", true);
    static const bool fuse_mid_dr =
        util::get_bool_env("XLLM_DSV41_MHC_FUSE_MID_NORM", true);
    static const int64_t w7f_ar_mhc_max_m_dr =
        util::get_int_env("XLLM_DSV41_DECODE_AR_MHC_FUSED_MAX_M", 0);
    const int64_t eff_ar_mhc_max_dr = w7f_ar_mhc_max_m_dr > 0
        ? w7f_ar_mhc_max_m_dr
        : (util::get_bool_env("XLLM_DSV41_W7A_UNLOCK_M96", false) ? 128 : 24);
    if (w5t_draft_fast_attn && fused_ar_mhc_dr && fuse_mid_dr && use_fast_mhc &&
        attention_group_ != nullptr && attention_group_->world_size() > 1 &&
        config_.decode_tp_custom_allreduce && hidden_c.size(0) <= eff_ar_mhc_max_dr) {
      torch::Tensor attn_out_mut = attn_output;
      auto fused_mid = musa_allreduce_mhc_post_norm_custom(
          attention_group_, attn_out_mut, std::nullopt,
          hidden_c, attn_post, attn_comb, attn_pre,
          weights_.post_attention_norm, config_.attention.epsilon);
      if (fused_mid.has_value()) {
        LOG_FIRST_N(INFO, 2) << "V41_W5T_DRAFT_FUSED_AR_MHC_ACTIVE rows=" << hidden_c.size(0);
        return finish_eager_after_mid(
            std::move(fused_mid->first), std::move(fused_mid->second),
            input_ids, /*is_decode_step=*/true,
            next_input_norm, next_attn_norm_out, next_attn_hc, next_attn_meta_out);
      }
    }
    return forward_tail(
        attn_output, hidden_c, attn_pre, attn_post, attn_comb, input_ids,
        true, next_input_norm, next_attn_norm_out, next_attn_hc, next_attn_meta_out);
  }

  std::tuple<torch::Tensor, torch::Tensor> forward_draft_block(
      const torch::Tensor& hidden,
      const torch::Tensor& carried_pre,
      const torch::Tensor& positions,
      const torch::Tensor& rope_table,
      const torch::Tensor& swa_cache,
      const torch::Tensor& swa_table,
      int64_t previous_context,
      const torch::Tensor& input_ids,
      const std::optional<torch::Tensor>& device_context = std::nullopt) {
    return forward_draft_block(hidden,
                               carried_pre,
                               positions,
                               rope_table,
                               swa_cache,
                               swa_table,
                               std::vector<int64_t>{previous_context},
                               input_ids,
                               device_context);
  }

  void forward_empty_experts(int64_t owner_rows,
                             const torch::TensorOptions& options) {
    moe_.forward_empty(owner_rows, options);
  }

  void write_draft_context(const torch::Tensor& projected,
                           const torch::Tensor& positions,
                           const torch::Tensor& rope_table,
                           const torch::Tensor& swa_cache,
                           const torch::Tensor& slots) {
    CHECK(engram_ == nullptr);
    attention_.write_draft_context(
        projected, positions, rope_table, swa_cache, slots);
  }

  std::tuple<torch::Tensor, torch::Tensor> forward_tail(
      const torch::Tensor& attn_output,
      const torch::Tensor& residual,
      const torch::Tensor& attn_pre,
      const torch::Tensor& attn_post,
      const torch::Tensor& attn_comb,
      const std::optional<torch::Tensor>& input_ids,
      bool is_decode_step = true,
      const torch::Tensor* next_input_norm = nullptr,
      torch::Tensor* next_attn_norm_out = nullptr,
      const DeepseekV41HyperConnection* next_attn_hc = nullptr,
      CarriedMhcMeta* next_attn_meta_out = nullptr) {
    // Wave 4P Tier 2: Static rows==128 Prefill Late-19L FFN-tail + cross-layer
    // mHC/norm MUSA Graph (context_length-independent, reuses zero-sync W9W
    // ragged W4A8 + musa_allreduce_tp_custom; clean eager fallback otherwise).
    static const bool w4_late19_graph_enabled = []() {
      if (!util::get_bool_env("XLLM_DSV41_W4_LATE19_GRAPH", false)) {
        return false;
      }
      const char* dyn_gu = std::getenv("XLLM_WAVE9W_RAGGED_GU_16_DYNM_SO");
      const char* dyn_dn = std::getenv("XLLM_WAVE9W_RAGGED_DN_16_DYNM_SO");
      const bool has_dyn16 =
          dyn_gu != nullptr && dyn_gu[0] != '\0' &&
          dyn_dn != nullptr && dyn_dn[0] != '\0';
      return has_dyn16 &&
             util::get_bool_env("XLLM_MUSA_ENABLE_TP_CUSTOM_AR", true) &&
             util::get_bool_env("XLLM_MUSA_CUSTOM_AR_IN_GRAPH", false) &&
             util::get_bool_env("XLLM_DSV41_W9W_ZERO_SYNC_RAGGED", false) &&
             util::get_bool_env("XLLM_DSV41_W9W_LATE_RAGGED_128", false) &&
             util::get_bool_env("XLLM_DSV41_W6K_NONPART_BF16_PREFILL", false) &&
             util::get_int_env("XLLM_DSV41_RAGGED_MIN_ROWS", 1024) <= 128 &&
             util::get_bool_env("XLLM_DSV41_W9P_FUSED_GU_SWIGLU", false);
    }();
    if (w4_late19_graph_enabled && !is_decode_step &&
        config_.attention.layer >= 21 &&
        attn_output.size(0) == 128 && residual.size(0) == 128 &&
        attn_output.scalar_type() == torch::kBFloat16 &&
        residual.scalar_type() == torch::kBFloat16 &&
        !config_.moe.dense &&
        config_.moe.expert_format == DeepseekV41ExpertFormat::W4AFP8_MT &&
        input_ids.has_value() && input_ids->numel() == 128 &&
        !kernel::musa::is_stream_capturing()) {
      const bool want_next_norm = next_attn_norm_out != nullptr;
      const bool want_next_meta = next_attn_meta_out != nullptr;
      const bool can_replay =
          prefill_late128_graph_ == nullptr ||
          (prefill_late128_graph_->captured_next_norm == next_input_norm &&
           prefill_late128_graph_->captured_next_hc == next_attn_hc &&
           prefill_late128_graph_->captured_want_next_norm == want_next_norm &&
           prefill_late128_graph_->captured_want_next_meta == want_next_meta &&
           prefill_late128_graph_->inputs[5].scalar_type() ==
               input_ids->scalar_type());
      if (can_replay) {
        const DeepseekV41ProfileRange range(
            "V41/Decoder/W4_Late19_tail_graph_replay");
        // Keep Attention TP all-reduce (pure MCCL on Prefill) strictly OUTSIDE
        // MUSA Graph capture so only zero-sync post-AR mHC + MoE + custom AR
        // execute inside PrefillLate128TailGraph.
        const torch::Tensor reduced_attn = reduce_attention_output(attn_output);
        const std::array<torch::Tensor, 6> inputs = {reduced_attn,
                                                     residual,
                                                     attn_pre,
                                                     attn_post,
                                                     attn_comb,
                                                     input_ids.value()};
        torch::DeviceGuard guard(reduced_attn.device());
        if (prefill_late128_graph_ == nullptr) {
          capture_prefill_late128_tail(
              inputs, next_input_norm, want_next_norm,
              next_attn_hc, want_next_meta);
        }
        auto& g = *prefill_late128_graph_;
        for (size_t i = 0; i < inputs.size(); ++i) {
          g.inputs[i].copy_(inputs[i]);
        }
        g.graph->replay();
        if (next_attn_norm_out != nullptr && g.out_next_norm.defined()) {
          // Clone only on the final layer (next_attn_hc == nullptr) for caller
          // lifetime safety; intermediate layers consume immediately.
          *next_attn_norm_out =
              (next_attn_hc == nullptr) ? g.out_next_norm.clone() : g.out_next_norm;
        }
        if (next_attn_meta_out != nullptr && g.out_next_meta.defined()) {
          *next_attn_meta_out = g.out_next_meta;
        }
        return {g.out_residual, g.out_pre_mix};
      }
    }
    if (!config_.decode_ffn_tail_graph || attn_output.size(0) != 1) {
      return finish_eager(
          attn_output, residual, attn_pre, attn_post, attn_comb, input_ids,
          is_decode_step, next_input_norm, next_attn_norm_out,
          next_attn_hc, next_attn_meta_out);
    }
    const DeepseekV41ProfileRange range("V41/Decoder/FFN_tail_graph_replay");
    CHECK(input_ids.has_value() && input_ids->numel() == 1);
    CHECK(config_.moe.dense ||
          is_fast_w4_expert_format(config_.moe.expert_format));
    CHECK(!kernel::musa::is_stream_capturing())
        << "Nested FFN-tail graph unsupported";
    const std::array<torch::Tensor, 6> inputs = {attn_output,
                                                 residual,
                                                 attn_pre,
                                                 attn_post,
                                                 attn_comb,
                                                 input_ids.value()};
    torch::DeviceGuard guard(attn_output.device());
    if (tail_graph_ == nullptr) {
      capture_tail(inputs);
    }
    if (config_.decode_ffn_graph_fused_inputs) {
      kernel::musa::deepseek_v41_copy_decoder_graph_inputs(inputs,
                                                           tail_inputs_);
    } else {
      for (size_t index = 0; index < inputs.size(); ++index) {
        CHECK_EQ(inputs[index].device(), tail_inputs_[index].device());
        CHECK_EQ(inputs[index].sizes(), tail_inputs_[index].sizes());
        CHECK_EQ(inputs[index].scalar_type(),
                 tail_inputs_[index].scalar_type());
        tail_inputs_[index].copy_(inputs[index]);
      }
    }
    tail_graph_->replay();
    return tail_outputs_;
  }

 private:
  torch::Tensor inject_engram(
      const torch::Tensor& hidden,
      const std::optional<torch::Tensor>& engram_embedding,
      const std::optional<torch::Tensor>& engram_mask,
      bool prefill) const {
    CHECK_EQ(engram_embedding.has_value(), engram_ != nullptr);
    torch::Tensor residual = hidden;
    if (engram_) {
      if (hidden.size(0) <= kDeepseekV41PrefillTileRows) {
        residual =
            engram_->forward(hidden, engram_embedding.value(), engram_mask);
      } else {
        CHECK(prefill);
        CHECK_LE(hidden.size(0), kDeepseekV41PrefillMaxRows);
        const auto inject = [&](int64_t start, int64_t count) {
          const auto mask =
              engram_mask.has_value()
                  ? std::make_optional(engram_mask->narrow(0, start, count))
                  : std::nullopt;
          return engram_->forward(hidden.narrow(0, start, count),
                                  engram_embedding->narrow(0, start, count),
                                  mask);
        };
        std::vector<torch::Tensor> injected;
        deepseek_v41_for_each_prefill_tile(
            hidden.size(0), [&](int64_t start, int64_t count) {
              injected.emplace_back(inject(start, count));
            });
        residual = torch::cat(injected, 0);
      }
    }
    return residual;
  }

  void capture_tail(const std::array<torch::Tensor, 6>& inputs) {
    const DeepseekV41ProfileRange range("V41/Decoder/FFN_tail_graph_capture");
    const int32_t device_index = inputs[0].get_device();
    std::unique_lock<std::shared_mutex> capture_lock(
        cuda::DeviceCaptureLock::get_instance().get_write_lock(device_index));
    for (size_t index = 0; index < inputs.size(); ++index) {
      CHECK_EQ(inputs[index].device(), inputs[0].device());
      tail_inputs_[index] = inputs[index].contiguous().clone();
    }
    const c10::musa::MUSAStream original =
        c10::musa::getCurrentMUSAStream(device_index);
    const c10::musa::MUSAStream capture_stream =
        c10::musa::getStreamFromPool(/*isHighPriority=*/false, device_index);
    original.synchronize();
    capture_stream.synchronize();
    c10::StreamGuard stream_guard(capture_stream.unwrap());
    for (int64_t repeat = 0; repeat < 2; ++repeat) {
      finish_eager(tail_inputs_[0],
                   tail_inputs_[1],
                   tail_inputs_[2],
                   tail_inputs_[3],
                   tail_inputs_[4],
                   tail_inputs_[5]);
    }
    capture_stream.synchronize();
    tail_graph_ = std::make_unique<MusaGraphHandle>();
    static thread_local std::unordered_map<int32_t, c10::musa::MempoolId_t>
        pools;
    auto it = pools.find(device_index);
    if (it == pools.end()) {
      it = pools.emplace(device_index, at::musa::graph_pool_handle()).first;
    }
    tail_graph_->capture_begin(it->second, musaStreamCaptureModeThreadLocal);
    tail_outputs_ = finish_eager(tail_inputs_[0],
                                 tail_inputs_[1],
                                 tail_inputs_[2],
                                 tail_inputs_[3],
                                 tail_inputs_[4],
                                 tail_inputs_[5]);
    tail_graph_->capture_end();
    capture_stream.synchronize();
    // Resolve every captured TP/EP input IPC address before the first replay.
    // Every TP rank takes the same q1 branch and startup policy vote.
    finalize_musa_custom_allreduce_graphs();
    LOG_FIRST_N(INFO, 1) << "Native V4.1 FFN-tail Graph captured, including "
                            "TP, mHC, MoE/shared, EP; "
                            "Attention cache/index/compressor remain eager";
  }

  void capture_prefill_late128_tail(
      const std::array<torch::Tensor, 6>& inputs,
      const torch::Tensor* next_input_norm,
      bool want_next_norm,
      const DeepseekV41HyperConnection* next_attn_hc,
      bool want_next_meta) {
    const DeepseekV41ProfileRange range(
        "V41/Decoder/W4_Late19_tail_graph_capture");
    const int32_t device_index = inputs[0].get_device();
    std::unique_lock<std::shared_mutex> capture_lock(
        cuda::DeviceCaptureLock::get_instance().get_write_lock(device_index));
    auto entry = std::make_unique<PrefillLate128TailGraph>();
    entry->captured_next_norm = next_input_norm;
    entry->captured_next_hc = next_attn_hc;
    entry->captured_want_next_norm = want_next_norm;
    entry->captured_want_next_meta = want_next_meta;
    for (size_t i = 0; i < inputs.size(); ++i) {
      CHECK_EQ(inputs[i].device(), inputs[0].device());
      entry->inputs[i] = inputs[i].contiguous().clone();
    }
    const c10::musa::MUSAStream original =
        c10::musa::getCurrentMUSAStream(device_index);
    const c10::musa::MUSAStream capture_stream =
        shared_dsv41_graph_capture_stream(device_index);
    original.synchronize();
    capture_stream.synchronize();
    {
      c10::StreamGuard stream_guard(capture_stream.unwrap());
      for (int64_t repeat = 0; repeat < 2; ++repeat) {
        torch::Tensor warm_norm;
        CarriedMhcMeta warm_meta;
        (void)finish_eager(
            entry->inputs[0], entry->inputs[1], entry->inputs[2],
            entry->inputs[3], entry->inputs[4], entry->inputs[5],
            /*is_decode_step=*/false,
            next_input_norm, want_next_norm ? &warm_norm : nullptr,
            next_attn_hc, want_next_meta ? &warm_meta : nullptr,
            /*attn_already_reduced=*/true);
      }
      capture_stream.synchronize();
      const auto pool = shared_dsv41_graph_pool_handle(device_index);
      entry->graph = std::make_unique<MusaGraphHandle>();
      entry->graph->capture_begin(pool, musaStreamCaptureModeThreadLocal);
      std::tie(entry->out_residual, entry->out_pre_mix) = finish_eager(
          entry->inputs[0], entry->inputs[1], entry->inputs[2],
          entry->inputs[3], entry->inputs[4], entry->inputs[5],
          /*is_decode_step=*/false,
          next_input_norm, want_next_norm ? &entry->out_next_norm : nullptr,
          next_attn_hc, want_next_meta ? &entry->out_next_meta : nullptr,
          /*attn_already_reduced=*/true);
      entry->graph->capture_end();
      capture_stream.synchronize();
    }
    finalize_musa_custom_allreduce_graphs();
    LOG_FIRST_N(INFO, 2) << "V41_W4_LATE19_TAIL_GRAPH_CAPTURED layer="
                         << config_.attention.layer << " rows=128"
                         << " next_norm=" << entry->out_next_norm.defined()
                         << " next_meta=" << entry->out_next_meta.defined();
    prefill_late128_graph_ = std::move(entry);
  }

  torch::Tensor reduce_attention_output(torch::Tensor attn_output) const {
    if (attention_group_ == nullptr || attention_group_->world_size() <= 1) {
      return attn_output;
    }
    const DeepseekV41ProfileRange reduction_range(
        "V41/Attention/TP_allreduce",
        /*layer=*/-1,
        /*tokens=*/attn_output.size(0),
        /*context=*/-1,
        /*payload_bytes=*/static_cast<int64_t>(attn_output.nbytes()),
        /*group_size=*/attention_group_->world_size());
    static const int64_t w8_attn_custom_ar_max_rows =
        util::get_int_env("XLLM_DSV41_W8_ATTN_CUSTOM_AR_MAX_ROWS", 384);
    const int64_t custom_rows =
        config_.verify_custom_allreduce ? w8_attn_custom_ar_max_rows : 16;
    if ((config_.decode_tp_custom_allreduce && attn_output.size(0) > 0 &&
         attn_output.size(0) <= custom_rows) ||
        (config_.prefill_custom_allreduce && attn_output.size(0) > 6 &&
         attn_output.size(0) <= 512)) {
      // Selection follows the existing all-rank TP policy. The native
      // custom collective returns separate storage; consume that result.
      // Prefill has a separate all-rank opt-in. The generic TP implementation
      // slices payloads above its IPC capacity without changing rank order.
      std::optional<torch::Tensor> reduced =
          musa_allreduce_tp_custom(attention_group_, attn_output);
      CHECK(reduced.has_value())
          << "Selected native V4.1 decode TP custom reduction is unsupported";
      attn_output = std::move(reduced.value());
      LOG_FIRST_N(INFO, 1)
          << "Native V4.1 decode Attention TP backend=custom, group_size="
          << attention_group_->world_size()
          << ", bytes=" << attn_output.nbytes();
    } else {
      attention_group_->allreduce(attn_output);
    }
    return attn_output;
  }

  std::tuple<torch::Tensor, torch::Tensor> finish_eager(
      torch::Tensor attn_output,
      torch::Tensor residual,
      const torch::Tensor& attn_pre,
      const torch::Tensor& attn_post,
      const torch::Tensor& attn_comb,
      const std::optional<torch::Tensor>& input_ids,
      bool is_decode_step = true,
      const torch::Tensor* next_input_norm = nullptr,
      torch::Tensor* next_attn_norm_out = nullptr,
      const DeepseekV41HyperConnection* next_attn_hc = nullptr,
      CarriedMhcMeta* next_attn_meta_out = nullptr,
      bool attn_already_reduced = false) {
    if (!attn_already_reduced) {
      attn_output = reduce_attention_output(std::move(attn_output));
    }
    torch::Tensor ffn_norm, ffn_pre, ffn_post, ffn_comb;
    static const bool prefill_fast_mhc =
        util::get_bool_env("XLLM_DSV41_PREFILL_MHC_FAST_FUSE", false);
    static const bool fuse_mid =
        util::get_bool_env("XLLM_DSV41_MHC_FUSE_MID_NORM", true);
    static const bool cross_layer =
        util::get_bool_env("XLLM_DSV41_DECODE_MHC_CROSS_LAYER", true);
    static const bool w9x_pf_late_fused_tail =
        util::get_bool_env("XLLM_DSV41_W9X_PF_LATE_FUSED_128", false) ||
        util::get_bool_env("XLLM_DSV41_W4_LATE19_GRAPH", false);
    const bool use_fast_mhc =
        (is_decode_step || prefill_fast_mhc ||
         (w9x_pf_late_fused_tail && residual.size(0) <= 128)) &&
        ffn_hc_.can_fused_decode_mhc(residual.size(0));
    static const bool fuse_meta_norm =
        util::get_bool_env("XLLM_DSV41_DECODE_MHC_FUSED_META_NORM", true);
    static const bool w4_late19_fused_meta =
        util::get_bool_env("XLLM_DSV41_W4_LATE19_FUSED_META", false);
    const bool eff_fuse_meta_norm =
        fuse_meta_norm ||
        (!is_decode_step && w4_late19_fused_meta && residual.size(0) == 128);
    static const bool meta_fp32 =
        util::get_bool_env("XLLM_DSV41_MHC_META_FUSED_FP32", false);
    static const bool mhc_meta_overlap_ffn =
        util::get_bool_env("XLLM_DSV41_DECODE_MHC_META_OVERLAP", true);
    static const bool ar_mhc_fused_any =
        util::get_bool_env("XLLM_DSV41_DECODE_AR_MHC_FUSED", true) ||
        util::get_bool_env("XLLM_DSV41_DECODE_W4A8_AR_MHC_FUSED", true);
    static const int64_t w7f_ar_mhc_max_m_tail = []() {
      const int64_t w4 = util::get_int_env("XLLM_DSV41_DECODE_W4A8_AR_MHC_FUSED_MAX_M", 0);
      return w4 > 0 ? w4 : util::get_int_env("XLLM_DSV41_DECODE_AR_MHC_FUSED_MAX_M", 0);
    }();
    const bool ar_mhc_fused_row =
        ar_mhc_fused_any &&
        (w7f_ar_mhc_max_m_tail <= 0 || residual.size(0) <= w7f_ar_mhc_max_m_tail);
    bool ffn_meta_in_flight = false;
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ffn_meta_future;
    DeepseekV41MhcMetaOverlap* ffn_meta_ov = nullptr;
    static const bool w8_b16_mhc_overlap =
        util::get_bool_env("XLLM_DSV41_W8_B16_MHC_OVERLAP", false);
    const bool defer_meta_for_overlap =
        w8_b16_mhc_overlap && mhc_meta_overlap_ffn && is_decode_step && !ar_mhc_fused_row;
    if (!is_decode_step && kernel::musa::deepseek_v41_megamhc_enabled() &&
        residual.size(0) >= 1 && residual.size(0) <= 65535 &&
        residual.size(1) == 4 && residual.size(2) == 5120 &&
        ffn_hc_.sinkhorn_iters() == 20 &&
        std::abs(ffn_hc_.sinkhorn_eps() - 1e-6) < 1e-9) {
      std::tie(residual, ffn_norm, ffn_pre, ffn_post, ffn_comb) =
          kernel::musa::deepseek_v41_megamhc_forward(
              attn_output, residual, attn_post, attn_comb, attn_pre,
              weights_.post_attention_norm, config_.attention.epsilon,
              ffn_hc_.fn_fp32(), ffn_hc_.scale(), ffn_hc_.base(),
              ffn_hc_.norm_eps(), ffn_hc_.sinkhorn_iters(),
              ffn_hc_.sinkhorn_eps());
    } else if (use_fast_mhc && fuse_mid && eff_fuse_meta_norm && !defer_meta_for_overlap) {
      std::tie(residual, ffn_norm, ffn_pre, ffn_post, ffn_comb) =
          kernel::musa::v13_mhc_post_norm_and_meta(
              attn_output, residual, attn_post, attn_comb, attn_pre,
              weights_.post_attention_norm, config_.attention.epsilon,
              ffn_hc_.fn_bf16(), ffn_hc_.fn_fp32(), ffn_hc_.scale(), ffn_hc_.base(),
              ffn_hc_.norm_eps(), ffn_hc_.sinkhorn_iters(), ffn_hc_.sinkhorn_eps(),
              meta_fp32);
      LOG_FIRST_N(INFO, 2) << "V41_W5F_FUSED_MHC_META_NORM_ACTIVE rows=" << residual.size(0);
    } else if (use_fast_mhc && fuse_mid) {
      std::tie(residual, ffn_norm) = kernel::musa::v13_mhc_post_and_pre_norm(
          attn_output, residual, attn_post, attn_comb, attn_pre,
          weights_.post_attention_norm, config_.attention.epsilon);
      if (mhc_meta_overlap_ffn && is_decode_step && !ar_mhc_fused_row) {
        auto& ov = DeepseekV41MhcMetaOverlap::for_device(residual.device());
        if (ov.can_fork()) {
          ffn_meta_ov = &ov;
          ffn_meta_future = ov.launch(residual, [&]() {
            return ffn_hc_.prepare_meta_decode(residual);
          });
          ffn_meta_in_flight = true;
          LOG_FIRST_N(INFO, 2) << "V41_W5J_FFN_MHC_META_OVERLAP_ACTIVE rows=" << residual.size(0);
        } else {
          std::tie(ffn_pre, ffn_post, ffn_comb) = ffn_hc_.prepare_meta_decode(residual);
        }
      } else {
        std::tie(ffn_pre, ffn_post, ffn_comb) = ffn_hc_.prepare_meta_decode(residual);
      }
    } else if (use_fast_mhc) {
      residual =
          attention_hc_.combine(attn_output, residual, attn_post, attn_comb);
      std::tie(ffn_norm, ffn_pre, ffn_post, ffn_comb) =
          ffn_hc_.prepare_and_norm_decode(
              residual, attn_pre, weights_.post_attention_norm, config_.attention.epsilon);
    } else {
      residual =
          attention_hc_.combine(attn_output, residual, attn_post, attn_comb);
      auto [ffn_input, fp, fpo, fc] = ffn_hc_.prepare(residual, attn_pre);
      ffn_pre = std::move(fp);
      ffn_post = std::move(fpo);
      ffn_comb = std::move(fc);
      ffn_norm = norm(ffn_input, weights_.post_attention_norm);
    }
    DeepseekV41FusedMhcTail ffn_mhc_tail;
    if (use_fast_mhc && !eff_fuse_meta_norm && !ffn_meta_in_flight && ar_mhc_fused_row) {
      ffn_mhc_tail.residual = &residual;
      ffn_mhc_tail.h_post = &ffn_post;
      ffn_mhc_tail.h_comb = &ffn_comb;
      ffn_mhc_tail.eps = config_.attention.epsilon;
      if (cross_layer && next_input_norm != nullptr && next_attn_norm_out != nullptr) {
        ffn_mhc_tail.h_pre = &ffn_pre;
        ffn_mhc_tail.norm_w = next_input_norm;
      }
    }
    const torch::Tensor ffn_output = moe_.forward(
        ffn_norm, input_ids, ffn_mhc_tail.residual ? &ffn_mhc_tail : nullptr);
    if (ffn_meta_in_flight) {
      ffn_meta_ov->join(ffn_meta_future);
      ffn_pre = std::move(std::get<0>(ffn_meta_future));
      ffn_post = std::move(std::get<1>(ffn_meta_future));
      ffn_comb = std::move(std::get<2>(ffn_meta_future));
    }
    if (ffn_mhc_tail.applied) {
      if (next_attn_norm_out != nullptr && ffn_mhc_tail.norm_out.defined()) {
        *next_attn_norm_out = std::move(ffn_mhc_tail.norm_out);
      }
      return {std::move(ffn_mhc_tail.res1_out), ffn_pre};
    }
    if (use_fast_mhc && cross_layer && next_input_norm != nullptr &&
        next_attn_norm_out != nullptr) {
      if (eff_fuse_meta_norm && next_attn_hc != nullptr && next_attn_meta_out != nullptr) {
        auto [next_res, next_norm, np, npo, nc] =
            kernel::musa::v13_mhc_post_norm_and_meta(
                ffn_output, residual, ffn_post, ffn_comb, ffn_pre,
                *next_input_norm, config_.attention.epsilon,
                next_attn_hc->fn_bf16(), next_attn_hc->fn_fp32(),
                next_attn_hc->scale(), next_attn_hc->base(),
                next_attn_hc->norm_eps(), next_attn_hc->sinkhorn_iters(),
                next_attn_hc->sinkhorn_eps(), meta_fp32);
        *next_attn_norm_out = std::move(next_norm);
        next_attn_meta_out->pre = std::move(np);
        next_attn_meta_out->post = std::move(npo);
        next_attn_meta_out->comb = std::move(nc);
        return {std::move(next_res), ffn_pre};
      }
      auto [next_res, next_norm] = kernel::musa::v13_mhc_post_and_pre_norm(
          ffn_output, residual, ffn_post, ffn_comb, ffn_pre,
          *next_input_norm, config_.attention.epsilon);
      *next_attn_norm_out = std::move(next_norm);
      return {std::move(next_res), ffn_pre};
    }
    return {ffn_hc_.combine(ffn_output, residual, ffn_post, ffn_comb), ffn_pre};
  }

  std::tuple<torch::Tensor, torch::Tensor> finish_eager_after_mid(
      torch::Tensor residual,
      torch::Tensor ffn_norm,
      const std::optional<torch::Tensor>& input_ids,
      bool is_decode_step,
      const torch::Tensor* next_input_norm,
      torch::Tensor* next_attn_norm_out,
      const DeepseekV41HyperConnection* next_attn_hc,
      CarriedMhcMeta* next_attn_meta_out) {
    static const bool cross_layer =
        util::get_bool_env("XLLM_DSV41_DECODE_MHC_CROSS_LAYER", true);
    static const bool mhc_meta_ov_mid =
        util::get_bool_env("XLLM_DSV41_DECODE_MHC_META_OVERLAP", true);
    torch::Tensor ffn_pre, ffn_post, ffn_comb;
    bool ffn_meta_in_flight = false;
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ffn_meta_future;
    DeepseekV41MhcMetaOverlap* ffn_meta_ov = nullptr;
    static const bool w9k_pf_meta_ov =
        util::get_bool_env("XLLM_DSV41_W9K_PF_LATE_FUSED_AR_MHC", false);
    if (mhc_meta_ov_mid && (is_decode_step || w9k_pf_meta_ov)) {
      auto& ov = DeepseekV41MhcMetaOverlap::for_device(residual.device());
      if (ov.can_fork()) {
        ffn_meta_ov = &ov;
        ffn_meta_future = ov.launch(residual, [&]() {
          return ffn_hc_.prepare_meta_decode(residual, /*overlapped=*/true);
        });
        ffn_meta_in_flight = true;
        LOG_FIRST_N(INFO, 2) << "V41_W5P_FFN_META_OVERLAP_FUSED_AR_ACTIVE rows=" << residual.size(0);
      }
    }
    if (!ffn_meta_in_flight) {
      std::tie(ffn_pre, ffn_post, ffn_comb) = ffn_hc_.prepare_meta_decode(residual);
    }
    auto join_ffn_meta = [&]() {
      if (ffn_meta_in_flight) {
        ffn_meta_ov->join(ffn_meta_future);
        ffn_pre = std::move(std::get<0>(ffn_meta_future));
        ffn_post = std::move(std::get<1>(ffn_meta_future));
        ffn_comb = std::move(std::get<2>(ffn_meta_future));
        ffn_meta_in_flight = false;
      }
    };
    DeepseekV41FusedMhcTail ffn_mhc_tail;
    ffn_mhc_tail.residual = &residual;
    ffn_mhc_tail.h_post = &ffn_post;
    ffn_mhc_tail.h_comb = &ffn_comb;
    ffn_mhc_tail.eps = config_.attention.epsilon;
    ffn_mhc_tail.before_ar_join = join_ffn_meta;
    if (cross_layer && next_input_norm != nullptr && next_attn_norm_out != nullptr) {
      ffn_mhc_tail.h_pre = &ffn_pre;
      ffn_mhc_tail.norm_w = next_input_norm;
    }
    const torch::Tensor ffn_output = moe_.forward(ffn_norm, input_ids, &ffn_mhc_tail);
    join_ffn_meta();
    if (ffn_mhc_tail.applied) {
      if (next_attn_norm_out != nullptr && ffn_mhc_tail.norm_out.defined()) {
        *next_attn_norm_out = std::move(ffn_mhc_tail.norm_out);
      }
      return {std::move(ffn_mhc_tail.res1_out), ffn_pre};
    }
    if (cross_layer && next_input_norm != nullptr && next_attn_norm_out != nullptr) {
      auto [next_res, next_norm] = kernel::musa::v13_mhc_post_and_pre_norm(
          ffn_output, residual, ffn_post, ffn_comb, ffn_pre,
          *next_input_norm, config_.attention.epsilon);
      *next_attn_norm_out = std::move(next_norm);
      return {std::move(next_res), ffn_pre};
    }
    return {ffn_hc_.combine(ffn_output, residual, ffn_post, ffn_comb), ffn_pre};
  }

  void check_norm(const torch::Tensor& value) const {
    CHECK(value.defined());
    CHECK_EQ(value.device(), weights_.hyper_connection[0].device());
    CHECK_EQ(value.scalar_type(), torch::kBFloat16);
    CHECK_EQ(value.dim(), 1);
    CHECK_EQ(value.numel() * 4, weights_.hyper_connection[0].size(1));
  }

  torch::Tensor norm(const torch::Tensor& value,
                     const torch::Tensor& weight) const {
    return deepseek_v41_rms_norm(value, weight, config_.attention.epsilon);
  }

  DeepseekV41DecoderConfig config_;
  DeepseekV41DecoderWeights weights_;
  DeepseekV41Attention attention_;
  DeepseekV41Moe moe_;
  DeepseekV41HyperConnection attention_hc_;
  DeepseekV41HyperConnection ffn_hc_;
  std::unique_ptr<DeepseekV41EngramInjection> engram_;
  ProcessGroup* attention_group_;
  ProcessGroup* prefill_query_group_ = nullptr;
  struct PrefillLate128TailGraph {
    std::array<torch::Tensor, 6> inputs;
    torch::Tensor out_residual;
    torch::Tensor out_pre_mix;
    torch::Tensor out_next_norm;
    CarriedMhcMeta out_next_meta;
    const torch::Tensor* captured_next_norm = nullptr;
    const DeepseekV41HyperConnection* captured_next_hc = nullptr;
    bool captured_want_next_norm = false;
    bool captured_want_next_meta = false;
    std::unique_ptr<MusaGraphHandle> graph;
  };
  std::array<torch::Tensor, 6> tail_inputs_;
  std::tuple<torch::Tensor, torch::Tensor> tail_outputs_;
  // Graph lifetime ends before its persistent inputs/output and model weights.
  std::unique_ptr<MusaGraphHandle> tail_graph_;
  std::unique_ptr<PrefillLate128TailGraph> prefill_late128_graph_;
};

}  // namespace xllm::layer
