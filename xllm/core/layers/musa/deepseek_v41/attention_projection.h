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

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/kernels/musa/deepseek_v4_dsa_rope.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/kernels/musa/musa_dsv4_ops_api.h"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/layers/musa/deepseek_v41/feed_forward.h"
#include "core/layers/musa/deepseek_v41/prefill_tail.h"
#include "core/layers/musa/deepseek_v41/rms_norm.h"
#include "core/util/env_var.h"

namespace xllm::layer {

// Native V4.1 query/SWA-KV preparation and grouped output projection. The
// decoder/backend owns cache writes, compressor/indexer, and TP all-reduce.
// Default QDQ/BF16 and explicit original-FP8 projections share cache semantics.
class DeepseekV41AttentionProjection final {
 public:
  // Weights: wq_a, q_norm, wq_b, wkv, kv_norm, grouped_wo_a, wo_b.
  DeepseekV41AttentionProjection(
      std::vector<torch::Tensor> weights,
      int64_t heads,
      int64_t groups,
      int64_t output_rank,
      double epsilon,
      bool original_fp8_activation,
      bool decode_packed_qkv = false,
      bool verify_skinny_projection = false,
      const std::vector<torch::Tensor>& fp8_scales = {},
      const std::string& prequant_directory = {},
      bool direct_rope_table = false,
      bool prefill_direct_rope_table = false,
      bool prefill_sliced_rope = false)
      : weights_(check_weights(std::move(weights), fp8_scales)),
        q_a_(weights_[0],
             original_fp8_activation,
             false,
             projection_scale(fp8_scales, 0),
             prequant_directory),
        q_b_(weights_[2],
             original_fp8_activation,
             false,
             projection_scale(fp8_scales, 2),
             prequant_directory),
        kv_(weights_[3],
            original_fp8_activation,
            verify_skinny_projection,
            projection_scale(fp8_scales, 3),
            prequant_directory),
        o_b_(weights_[6],
             original_fp8_activation,
             false,
             projection_scale(fp8_scales, 6),
             prequant_directory),
        heads_(heads),
        groups_(groups),
        output_rank_(output_rank),
        epsilon_(epsilon),
        original_fp8_activation_(original_fp8_activation),
        direct_rope_table_(direct_rope_table),
        prefill_direct_rope_table_(prefill_direct_rope_table),
        prefill_sliced_rope_(prefill_sliced_rope) {
    CHECK_GT(heads_, 0);
    CHECK_GT(groups_, 0);
    CHECK_EQ(heads_ % groups_, 0);
    CHECK_GT(output_rank_, 0);
    CHECK(std::isfinite(epsilon_) && epsilon_ > 0.0);
    CHECK_EQ(weights_[0].dim(), 2);
    CHECK_EQ(weights_[1].dim(), 1);
    CHECK_EQ(weights_[1].size(0), weights_[0].size(0));
    CHECK_EQ(weights_[2].dim(), 2);
    CHECK_EQ(weights_[2].size(1), weights_[0].size(0));
    CHECK_EQ(weights_[3].dim(), 2);
    CHECK_EQ(weights_[3].size(1), weights_[0].size(1));
    head_dim_ = weights_[3].size(0);
    CHECK_GT(head_dim_, 0);
    CHECK_EQ(weights_[2].size(0), heads_ * head_dim_);
    CHECK_EQ(weights_[4].dim(), 1);
    CHECK_EQ(weights_[4].size(0), head_dim_);
    CHECK_EQ(weights_[5].sizes(),
             torch::IntArrayRef(
                 {groups_ * output_rank_, heads_ * head_dim_ / groups_}));
    CHECK_EQ(weights_[6].sizes(),
             torch::IntArrayRef({weights_[0].size(1), groups_ * output_rank_}));
    CHECK(!original_fp8_activation_ || head_dim_ % 32 == 0);
    CHECK(fp8_scales.empty() || !decode_packed_qkv)
        << "FP8 projection candidate uses separate Q-A and KV allocations";
    if (decode_packed_qkv) {
      packed_qkv_ = std::make_unique<DeepseekV41Dense>(
          torch::cat({weights_[0], weights_[3]}, 0).contiguous(),
          original_fp8_activation_);
    }
    prequant_directory_ = prequant_directory;
    fp8_scales_orig_ = fp8_scales;
    if (fp8_scales.size() > 5 && fp8_scales[5].defined()) {
      // P5: Build 8-group 128-block FP8 wo_a for Prefill MATE grouped GEMM,
      // and materialize BF16 weights_[5] for small-M decode compatibility.
      const int64_t g_n = output_rank_;
      const int64_t g_k = heads_ * head_dim_ / groups_;
      if (util::get_bool_env("XLLM_DSV41_WOA_MATE_FP8", false) &&
          kernel::musa::deepseek_v41_dense_mate_available(prequant_directory) &&
          g_n % 128 == 0 && g_k % 128 == 0) {
        std::vector<torch::Tensor> ws, ss;
        ws.reserve(groups_);
        ss.reserve(groups_);
        bool ok = true;
        for (int64_t g = 0; g < groups_; ++g) {
          auto req = kernel::musa::deepseek_v41_dense_mate_requantize(
              weights_[5].narrow(0, g * g_n, g_n).contiguous(),
              fp8_scales[5].narrow(0, g * (g_n / 32), g_n / 32).contiguous());
          if (!req.has_value()) {
            ok = false;
            break;
          }
          ws.emplace_back(std::move(req->first));
          ss.emplace_back(std::move(req->second));
        }
        if (ok) {
          wo_a_mate_w_ = torch::stack(ws, 0).contiguous();
          wo_a_mate_s_ = torch::stack(ss, 0).contiguous();
        }
      }
      wo_a_fp8_orig_ = weights_[5];
      weights_[5] = dequant_block32(weights_[5], fp8_scales[5]);
    }
    if (DeepseekV41Dense::eager_bf16_dense_enabled()) {
      weights_[0] = q_a_.weight();
      weights_[2] = q_b_.weight();
      weights_[3] = kv_.weight();
      weights_[6] = o_b_.weight();
      fp8_scales_orig_.clear();
      wo_a_fp8_orig_ = torch::Tensor{};
    }
    if (verify_skinny_projection && fp8_scales.empty() && !decode_packed_qkv &&
        util::get_bool_env("XLLM_DSV41_VERIFY_QKV_PROJECTION_OVERLAP", false)) {
      verify_kv_overlap_ =
          std::make_unique<DeepseekV41VerifyOverlap>(weights_[0].device());
    }
    // Wave 5T-5: Auto-init fast TP8 decode path for already-sharded 8-head Draft layers!
    if (heads_ == 8 && groups_ == 1 && !tp8_decode_ready_) {
      const auto get_s = [&](size_t idx) -> torch::Tensor {
        return idx < fp8_scales_orig_.size() ? fp8_scales_orig_[idx] : torch::Tensor{};
      };
      const torch::Tensor qa_bf16 = dequant_block32(weights_[0], get_s(0));
      const torch::Tensor kv_bf16 = dequant_block32(weights_[3], get_s(3));
      qkv_a_bf16_ = torch::cat({qa_bf16, kv_bf16}, 0).contiguous();
      if (share_tp8_bf16_row_views_enabled() &&
          !q_a_.has_fp8_scale() && !kv_.has_fp8_scale()) {
        const int64_t qa_rows = qa_bf16.size(0);
        const int64_t kv_rows = kv_bf16.size(0);
        q_a_.reset_bf16_weight(qkv_a_bf16_.narrow(0, 0, qa_rows));
        kv_.reset_bf16_weight(qkv_a_bf16_.narrow(0, qa_rows, kv_rows));
        weights_[0] = q_a_.weight();
        weights_[3] = kv_.weight();
      }
      q_b_tp8_bf16_ = (share_tp8_bf16_row_views_enabled() &&
                       weights_[2].scalar_type() == torch::kBFloat16 &&
                       weights_[2].is_contiguous())
          ? weights_[2]
          : dequant_block32(weights_[2], get_s(2));
      wo_a_tp8_bf16_ = (share_tp8_bf16_row_views_enabled() &&
                        weights_[5].scalar_type() == torch::kBFloat16 &&
                        weights_[5].is_contiguous())
          ? weights_[5]
          : weights_[5].contiguous();
      o_b_tp8_bf16_ = (share_tp8_bf16_row_views_enabled() &&
                       weights_[6].scalar_type() == torch::kBFloat16 &&
                       weights_[6].is_contiguous())
          ? weights_[6]
          : dequant_block32(weights_[6], get_s(6));
      if (need_tp8_fp8_slices() &&
          weights_[0].scalar_type() == torch::kFloat8_e4m3fn && get_s(0).defined() &&
          weights_[3].scalar_type() == torch::kFloat8_e4m3fn && get_s(3).defined() &&
          weights_[2].scalar_type() == torch::kFloat8_e4m3fn && get_s(2).defined() &&
          weights_[6].scalar_type() == torch::kFloat8_e4m3fn && get_s(6).defined()) {
        qkv_a_fp8_ = torch::cat({weights_[0], weights_[3]}, 0).contiguous();
        qkv_a_scale_ = torch::cat({get_s(0).to(torch::kFloat32), get_s(3).to(torch::kFloat32)}, 0).contiguous();
        q_b_tp8_fp8_ = weights_[2].contiguous();
        q_b_tp8_scale_ = get_s(2).to(torch::kFloat32).contiguous();
        o_b_tp8_fp8_ = weights_[6].contiguous();
        o_b_tp8_scale_ = get_s(6).to(torch::kFloat32).contiguous();
        if (wo_a_fp8_orig_.defined() && wo_a_fp8_orig_.scalar_type() == torch::kFloat8_e4m3fn &&
            get_s(5).defined()) {
          wo_a_tp8_fp8_ = wo_a_fp8_orig_.contiguous();
          wo_a_tp8_scale_ = get_s(5).to(torch::kFloat32).contiguous();
        }
        tp8_fp8_ready_ = true;
      }
      wo_a_fp8_orig_ = torch::Tensor{};
      init_w9g_mudnn_fp8_weights();
      init_w9v_i8_weights();
      fp8_scales_orig_.clear();
      if (DeepseekV41Dense::hybrid_mate_dense_prefill_enabled()) {
        weights_[0] = q_a_.weight();
        weights_[2] = q_b_.weight();
        weights_[3] = kv_.weight();
        weights_[6] = o_b_.weight();
      }
      tp8_decode_ready_ = true;
    }
  }

  int64_t head_dim() const { return head_dim_; }

  static bool need_tp8_fp8_slices() {
    static const bool needed =
        util::get_bool_env("XLLM_DSV41_DECODE_TP8_FP8_GEMM", false) ||
        util::get_bool_env("XLLM_DSV41_W6M_HW_FP8_ATTN", false) ||
        util::get_bool_env("XLLM_DSV41_W6I_WMMA_FP8_ATTN", false) ||
        util::get_bool_env("XLLM_DSV41_W9G_MUDNN_FP8_ATTN", false) ||
        util::get_int_env("XLLM_DSV41_W5T_TP8_DENSE_BLOCK32", 0) != 0 ||
        util::get_bool_env("XLLM_DSV41_W6R_HW_FP8_QKVA_SK2", false);
    return needed;
  }

  static bool share_tp8_bf16_row_views_enabled() {
    static const bool enabled =
        util::get_bool_env("XLLM_DSV41_SHARE_TP8_BF16_ROW_VIEWS", false);
    return enabled;
  }

  static torch::Tensor dequant_block32(const torch::Tensor& w,
                                       const torch::Tensor& s) {
    if (w.scalar_type() == torch::kBFloat16) {
      return w.contiguous();
    }
    CHECK(s.defined());
    const int64_t n = w.size(0);
    const int64_t k = w.size(1);
    return (w.to(torch::kFloat32).view({n / 32, 32, k / 32, 32}) *
            s.view({n / 32, 1, k / 32, 1}))
        .view({n, k})
        .to(torch::kBFloat16)
        .contiguous();
  }

  // D1: Materialize compact rank-local BF16 TP8-H8 slices (~48 MB/layer,
  // 1.9 GB total across 40L) for ultra-fast B<=4 decode under replicated_attention.
  void init_tp8_decode_slice(int64_t rank, int64_t world) {
    CHECK_EQ(world, 8);
    CHECK_EQ(heads_, 64);
    CHECK_EQ(groups_, 8);
    CHECK_GE(rank, 0);
    CHECK_LT(rank, world);
    const auto get_s = [&](size_t idx) -> torch::Tensor {
      return idx < fp8_scales_orig_.size() ? fp8_scales_orig_[idx] : torch::Tensor{};
    };
    const int64_t qb_rows = weights_[2].size(0) / world;   // 4096
    const int64_t ob_cols = weights_[6].size(1) / world;   // 1024
    const int64_t woa_rows = weights_[5].size(0) / world;  // 1024
    const torch::Tensor qa_bf16 = dequant_block32(weights_[0], get_s(0));
    const torch::Tensor kv_bf16 = dequant_block32(weights_[3], get_s(3));
    qkv_a_bf16_ = torch::cat({qa_bf16, kv_bf16}, 0).contiguous();
    const bool share_row_views = share_tp8_bf16_row_views_enabled();
    if (share_row_views && !q_a_.has_fp8_scale() && !kv_.has_fp8_scale()) {
      const int64_t qa_rows = qa_bf16.size(0);
      const int64_t kv_rows = kv_bf16.size(0);
      q_a_.reset_bf16_weight(qkv_a_bf16_.narrow(0, 0, qa_rows));
      kv_.reset_bf16_weight(qkv_a_bf16_.narrow(0, qa_rows, kv_rows));
      weights_[0] = q_a_.weight();
      weights_[3] = kv_.weight();
      LOG_FIRST_N(INFO, 2) << "V41_SHARE_TP8_BF16_ROW_VIEWS_ACTIVE";
    }
    const torch::Tensor qb_w = weights_[2].narrow(0, rank * qb_rows, qb_rows);
    const torch::Tensor qb_s = get_s(2).defined()
        ? get_s(2).narrow(0, rank * (qb_rows / 32), qb_rows / 32).contiguous()
        : torch::Tensor{};
    q_b_tp8_bf16_ = (share_row_views &&
                     qb_w.scalar_type() == torch::kBFloat16 &&
                     qb_w.is_contiguous())
        ? qb_w
        : dequant_block32(qb_w.contiguous(), qb_s);
    const torch::Tensor woa_w = weights_[5].narrow(0, rank * woa_rows, woa_rows);
    wo_a_tp8_bf16_ = (share_row_views &&
                      woa_w.scalar_type() == torch::kBFloat16 &&
                      woa_w.is_contiguous())
        ? woa_w
        : woa_w.contiguous();
    const torch::Tensor ob_w = weights_[6].narrow(1, rank * ob_cols, ob_cols).contiguous();
    const torch::Tensor ob_s = get_s(6).defined()
        ? get_s(6).narrow(1, rank * (ob_cols / 32), ob_cols / 32).contiguous()
        : torch::Tensor{};
    o_b_tp8_bf16_ = dequant_block32(ob_w, ob_s);
    // Wave 5B-4: only retain compact TP8 FP8 slices when a TP8 FP8 decode path
    // is actually enabled (saves ~0.95 GB/rank VRAM when Wave 9P4 runs BF16).
    if (need_tp8_fp8_slices() &&
        weights_[0].scalar_type() == torch::kFloat8_e4m3fn && get_s(0).defined() &&
        weights_[3].scalar_type() == torch::kFloat8_e4m3fn && get_s(3).defined() &&
        qb_w.scalar_type() == torch::kFloat8_e4m3fn && qb_s.defined() &&
        ob_w.scalar_type() == torch::kFloat8_e4m3fn && ob_s.defined()) {
      qkv_a_fp8_ = torch::cat({weights_[0], weights_[3]}, 0).contiguous();
      qkv_a_scale_ = torch::cat({get_s(0).to(torch::kFloat32), get_s(3).to(torch::kFloat32)}, 0).contiguous();
      q_b_tp8_fp8_ = qb_w.contiguous();
      q_b_tp8_scale_ = qb_s.to(torch::kFloat32).contiguous();
      o_b_tp8_fp8_ = ob_w.contiguous();
      o_b_tp8_scale_ = ob_s.to(torch::kFloat32).contiguous();
      if (wo_a_fp8_orig_.defined() && wo_a_fp8_orig_.scalar_type() == torch::kFloat8_e4m3fn &&
          get_s(5).defined()) {
        wo_a_tp8_fp8_ = wo_a_fp8_orig_.narrow(0, rank * woa_rows, woa_rows).contiguous();
        wo_a_tp8_scale_ = get_s(5).narrow(0, rank * (woa_rows / 32), woa_rows / 32).to(torch::kFloat32).contiguous();
      }
      tp8_fp8_ready_ = true;
    }
    static const bool mk_pf_fp8_dense =
        util::get_bool_env("XLLM_DSV41_MK_PF_FP8_DENSE", false);
    if (mk_pf_fp8_dense && DeepseekV41Dense::eager_bf16_dense_enabled()) {
      // Ensure q_b_tp8_bf16_ owns its compact 1/8th BF16 slice before converting full q_b_ to FP8!
      if (q_b_tp8_bf16_.defined()) {
        q_b_tp8_bf16_ = q_b_tp8_bf16_.clone().contiguous();
      }
      q_b_.enable_rowwise_fp8_scaled_mm();
      o_b_.enable_rowwise_fp8_scaled_mm();
      if (q_b_.rowwise_fp8_active()) {
        weights_[2] = torch::Tensor{};
      }
      if (o_b_.rowwise_fp8_active()) {
        weights_[6] = torch::Tensor{};
      }
      if (qkv_a_bf16_.defined() && (qkv_a_bf16_.size(0) % 16) == 0 &&
          (qkv_a_bf16_.size(1) % 16) == 0) {
        torch::Tensor wf = qkv_a_bf16_.to(torch::kFloat32);
        torch::Tensor sc =
            (std::get<0>(wf.abs().max(/*dim=*/1, /*keepdim=*/true)) / 448.0f)
                .clamp_min(1.0e-12f);
        torch::Tensor q =
            (wf / sc).clamp(-448.0f, 448.0f).to(torch::kFloat8_e4m3fn).contiguous();
        qkv_a_fp8_t_ = q.t();
        qkv_a_col_scale_ = sc.t().contiguous();
        LOG_FIRST_N(INFO, 2) << "V41_MK_QKVA_ROWWISE_FP8_READY N="
                             << qkv_a_bf16_.size(0) << " K=" << qkv_a_bf16_.size(1);
      }
    }
    auto quant_row_fp8_t = [](const torch::Tensor& w_bf16) {
      torch::Tensor wf = w_bf16.to(torch::kFloat32);
      torch::Tensor sc =
          (std::get<0>(wf.abs().max(/*dim=*/1, /*keepdim=*/true)) / 448.0f)
              .clamp_min(1.0e-12f);
      torch::Tensor q =
          (wf / sc).clamp(-448.0f, 448.0f).to(torch::kFloat8_e4m3fn).contiguous();
      return std::make_pair(q.t(), sc.t().contiguous());
    };
    static const bool mk_late128_fp8_dense =
        util::get_bool_env("XLLM_DSV41_MK_LATE128_FP8_DENSE", false) &&
        util::get_int_env("XLLM_DSV41_MK_LATE128_FP8_MIN_M", 161) <= 128;
    if (mk_late128_fp8_dense && q_b_tp8_bf16_.defined() &&
        wo_a_tp8_bf16_.defined() && o_b_tp8_bf16_.defined() &&
        (q_b_tp8_bf16_.size(0) % 16) == 0 && (q_b_tp8_bf16_.size(1) % 16) == 0 &&
        (wo_a_tp8_bf16_.size(0) % 16) == 0 && (wo_a_tp8_bf16_.size(1) % 16) == 0 &&
        (o_b_tp8_bf16_.size(0) % 16) == 0 && (o_b_tp8_bf16_.size(1) % 16) == 0) {
      if (!qkv_a_fp8_t_.defined() && qkv_a_bf16_.defined() &&
          (qkv_a_bf16_.size(0) % 16) == 0 && (qkv_a_bf16_.size(1) % 16) == 0) {
        std::tie(qkv_a_fp8_t_, qkv_a_col_scale_) = quant_row_fp8_t(qkv_a_bf16_);
      }
      std::tie(q_b_tp8_rowfp8_t_, q_b_tp8_rowfp8_sc_) = quant_row_fp8_t(q_b_tp8_bf16_);
      std::tie(wo_a_tp8_rowfp8_t_, wo_a_tp8_rowfp8_sc_) = quant_row_fp8_t(wo_a_tp8_bf16_);
      std::tie(o_b_tp8_rowfp8_t_, o_b_tp8_rowfp8_sc_) = quant_row_fp8_t(o_b_tp8_bf16_);
      late128_tp8_fp8_ready_ = qkv_a_fp8_t_.defined();
      LOG_FIRST_N(INFO, 2) << "V41_MK_LATE128_ATTN_ROWFP8_READY";
    }
    static const bool mk_pf_hybrid_bmm_woa_init =
        util::get_bool_env("XLLM_DSV41_MK_PF_HYBRID_BMM_WOA", true);
    static const bool mk_pf_fp8_woa =
        !mk_pf_hybrid_bmm_woa_init &&
        util::get_bool_env("XLLM_DSV41_MK_PF_FP8_WOA", false);
    if (mk_pf_fp8_woa && mk_pf_fp8_dense && DeepseekV41Dense::eager_bf16_dense_enabled() &&
        groups_ == 8 && heads_ == 64 && head_dim_ == 512 && output_rank_ == 1024 &&
        o_b_.rowwise_fp8_active() && weights_[5].defined() &&
        weights_[5].scalar_type() == torch::kBFloat16 &&
        weights_[5].size(0) == 8192 && weights_[5].size(1) == 4096) {
      // Clone wo_a_tp8_bf16_ before releasing full [8192, 4096] BF16 weights_[5] (-32MB/layer net VRAM!)
      if (wo_a_tp8_bf16_.defined()) {
        wo_a_tp8_bf16_ = wo_a_tp8_bf16_.clone().contiguous();
      }
      wo_a_grp_fp8_t_.resize(8);
      wo_a_grp_col_sc_.resize(8);
      for (int g = 0; g < 8; ++g) {
        torch::Tensor wg = weights_[5].narrow(0, g * 1024, 1024);
        std::tie(wo_a_grp_fp8_t_[g], wo_a_grp_col_sc_[g]) = quant_row_fp8_t(wg);
      }
      weights_[5] = torch::Tensor{};
      wo_a_grp_fp8_ready_ = true;
      LOG_FIRST_N(INFO, 2) << "V41_MK_PF_WOA_ROWFP8_READY groups=8";
    }
    wo_a_fp8_orig_ = torch::Tensor{};
    init_w9g_mudnn_fp8_weights();
    init_w9v_i8_weights();
    fp8_scales_orig_.clear();
    if (DeepseekV41Dense::hybrid_mate_dense_prefill_enabled()) {
      weights_[0] = q_a_.weight();
      weights_[2] = q_b_.weight();
      weights_[3] = kv_.weight();
      weights_[6] = o_b_.weight();
    }
    tp8_decode_ready_ = true;
  }

  static std::pair<torch::Tensor, torch::Tensor> quantize_row_i8(
      const torch::Tensor& w_bf16) {
    torch::Tensor wf = w_bf16.to(torch::kFloat32);
    torch::Tensor sn =
        (std::get<0>(wf.abs().max(/*dim=*/1)) / 127.0f).clamp_min(1.0e-12f).contiguous();
    torch::Tensor wi8 =
        torch::round(wf / sn.unsqueeze(1)).clamp(-127.0f, 127.0f).to(torch::kInt8).contiguous();
    return {std::move(wi8), std::move(sn)};
  }

  void init_w9v_i8_weights() {
    static const bool en = util::get_bool_env("XLLM_DSV41_W9V_W8A16_SQMMA", false);
    if (!en) return;
    if (!qkv_a_bf16_.defined() || !q_b_tp8_bf16_.defined() ||
        !wo_a_tp8_bf16_.defined() || !o_b_tp8_bf16_.defined()) return;
    std::tie(qkv_a_i8_, qkv_a_i8_scale_) = quantize_row_i8(qkv_a_bf16_);
    std::tie(q_b_tp8_i8_, q_b_tp8_i8_scale_) = quantize_row_i8(q_b_tp8_bf16_);
    std::tie(wo_a_tp8_i8_, wo_a_tp8_i8_scale_) = quantize_row_i8(wo_a_tp8_bf16_);
    std::tie(o_b_tp8_i8_, o_b_tp8_i8_scale_) = quantize_row_i8(o_b_tp8_bf16_);
    // Free unused FP8 decode weight copies when FP8 attention is OFF -> ZERO net VRAM overhead!
    static const int64_t fp8_m = util::get_int_env("XLLM_DSV41_W6M_HW_FP8_ATTN", 0);
    static const int64_t mudnn_m = util::get_int_env("XLLM_DSV41_W9G_MUDNN_FP8_ATTN", 0);
    if (fp8_m == 0 && mudnn_m == 0) {
      qkv_a_fp8_ = torch::Tensor{};
      qkv_a_scale_ = torch::Tensor{};
      q_b_tp8_fp8_ = torch::Tensor{};
      q_b_tp8_scale_ = torch::Tensor{};
      wo_a_tp8_fp8_ = torch::Tensor{};
      wo_a_tp8_scale_ = torch::Tensor{};
      o_b_tp8_fp8_ = torch::Tensor{};
      o_b_tp8_scale_ = torch::Tensor{};
      tp8_fp8_ready_ = false;
    }
    w9v_i8_ready_ = true;
  }

  void init_w9g_mudnn_fp8_weights() {
    static const int64_t mask = util::get_int_env("XLLM_DSV41_W9G_MUDNN_FP8_ATTN", 0);
    if (mask == 0) return;
    auto q128 = [](const torch::Tensor& w_bf16) -> std::pair<torch::Tensor, torch::Tensor> {
      const int64_t n = w_bf16.size(0);
      const int64_t k = w_bf16.size(1);
      torch::Tensor wf = w_bf16.to(torch::kFloat32).view({n / 128, 128, k / 128, 128});
      torch::Tensor amax = std::get<0>(std::get<0>(wf.abs().max(3, true)).max(1, true));
      torch::Tensor sc = (amax / 448.0f).clamp_min(1.0e-12f);
      torch::Tensor wq = (wf / sc).clamp(-448.0f, 448.0f).to(torch::kFloat8_e4m3fn).view({n, k}).contiguous();
      return {wq, sc.view({n / 128, k / 128}).contiguous()};
    };
    if ((mask & 1) != 0 && qkv_a_bf16_.defined() && (qkv_a_bf16_.size(1) % 128) == 0) {
      const int64_t n = qkv_a_bf16_.size(0);
      const int64_t npad = ((n + 127) / 128) * 128;
      torch::Tensor wp = (npad == n)
          ? qkv_a_bf16_
          : torch::cat({qkv_a_bf16_, torch::zeros({npad - n, qkv_a_bf16_.size(1)}, qkv_a_bf16_.options())}, 0).contiguous();
      std::tie(qkv_a_m128_w_, qkv_a_m128_s_) = q128(wp);
    }
    if ((mask & 2) != 0 && q_b_tp8_bf16_.defined() &&
        (q_b_tp8_bf16_.size(0) % 128) == 0 && (q_b_tp8_bf16_.size(1) % 128) == 0) {
      std::tie(q_b_m128_w_, q_b_m128_s_) = q128(q_b_tp8_bf16_);
    }
    if ((mask & 4) != 0 && wo_a_tp8_bf16_.defined() &&
        (wo_a_tp8_bf16_.size(0) % 128) == 0 && (wo_a_tp8_bf16_.size(1) % 128) == 0) {
      std::tie(wo_a_m128_w_, wo_a_m128_s_) = q128(wo_a_tp8_bf16_);
    }
    if ((mask & 8) != 0 && o_b_tp8_bf16_.defined() &&
        (o_b_tp8_bf16_.size(0) % 128) == 0 && (o_b_tp8_bf16_.size(1) % 128) == 0) {
      std::tie(o_b_m128_w_, o_b_m128_s_) = q128(o_b_tp8_bf16_);
    }
  }

  bool tp8_decode_ready() const { return tp8_decode_ready_; }

  // Wave 5U-3: MP31 Hardware BF16 WMMA skinny GEMM helper (ZERO muBLAS, bit-exact BF16!)
  torch::Tensor tp8_w5u_wmma_or_bf16(const torch::Tensor& x,
                                     const torch::Tensor& w_fp8,
                                     const torch::Tensor& w_scale,
                                     const torch::Tensor& w_bf16,
                                     bool enable_fp8,
                                     bool enable_wmma,
                                     int64_t split_k,
                                     bool enable_w6i_fp8 = false) const {
    static const int64_t w6i_fp8_max_rows =
        util::get_int_env("XLLM_DSV41_W6I_WMMA_FP8_ATTN_MAX_ROWS", 24);
    if (enable_w6i_fp8 && tp8_fp8_ready_ && w_fp8.defined() && w_scale.defined() &&
        x.scalar_type() == torch::kBFloat16 &&
        w_fp8.scalar_type() == torch::kFloat8_e4m3fn &&
        w_scale.scalar_type() == torch::kFloat32 &&
        x.size(0) > 0 && x.size(0) <= w6i_fp8_max_rows &&
        (w_fp8.size(0) % 32) == 0 && (w_fp8.size(1) % 32) == 0 &&
        (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0 &&
        (reinterpret_cast<uintptr_t>(w_fp8.data_ptr()) % 8) == 0) {
      LOG_FIRST_N(INFO, 4) << "V41_W6I_WMMA_FP8_ATTN_ACTIVE m=" << x.size(0)
                           << " n=" << w_fp8.size(0) << " k=" << w_fp8.size(1);
      return kernel::musa::v13_w6i_wmma_fp8_b32_gemm(x, w_fp8, w_scale);
    }
    static const int64_t w5u_max_rows =
        util::get_int_env("XLLM_DSV41_W5U_WMMA_ATTN_MAX_ROWS", 8);
    if (enable_wmma && x.scalar_type() == torch::kBFloat16 &&
        w_bf16.scalar_type() == torch::kBFloat16 &&
        x.size(0) > 0 && x.size(0) <= w5u_max_rows &&
        (w_bf16.size(0) % 16) == 0 && (w_bf16.size(1) % 32) == 0) {
      LOG_FIRST_N(INFO, 4) << "V41_W5U_WMMA_ATTN_ACTIVE m=" << x.size(0)
                           << " n=" << w_bf16.size(0) << " k=" << w_bf16.size(1)
                           << " sk=" << split_k;
      return kernel::musa::v13_w5u_wmma_bf16_gemm(x, w_bf16, split_k);
    }
    return tp8_fp8_tcu_or_bf16(x, w_fp8, w_scale, w_bf16, enable_fp8);
  }

  // Wave 5T-2: MP31 FP8 TCU split-K dense_block32 (0.5x HBM, ZERO muBLAS!)
  torch::Tensor tp8_fp8_tcu_or_bf16(const torch::Tensor& x,
                                    const torch::Tensor& w_fp8,
                                    const torch::Tensor& w_scale,
                                    const torch::Tensor& w_bf16,
                                    bool enable_fp8) const {
    if (enable_fp8 && tp8_fp8_ready_ && w_fp8.defined() && w_scale.defined() &&
        !prequant_directory_.empty() && x.scalar_type() == torch::kBFloat16 &&
        x.size(0) > 0 && x.size(0) <= 512 &&
        (w_fp8.size(0) % 32) == 0 && (w_fp8.size(1) % 128) == 0 &&
        (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0 &&
        (reinterpret_cast<uintptr_t>(w_fp8.data_ptr()) % 16) == 0 &&
        (reinterpret_cast<uintptr_t>(w_scale.data_ptr()) % 16) == 0 &&
        kernel::musa::deepseek_v41_dense_block32_fused_available(prequant_directory_)) {
      LOG_FIRST_N(INFO, 4) << "V41_W5T_TP8_DENSE_BLOCK32_ACTIVE m=" << x.size(0)
                           << " n=" << w_fp8.size(0) << " k=" << w_fp8.size(1);
      return kernel::musa::deepseek_v41_dense_block32(
          x, w_fp8, w_scale, prequant_directory_);
    }
    return torch::linear(x, w_bf16);
  }

  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> prepare_tp8_decode(
      const torch::Tensor& hidden,
      const torch::Tensor& positions,
      const torch::Tensor& table) const {
    CHECK(tp8_decode_ready_);
    torch::DeviceGuard guard(hidden.device());
    static const bool skip_qdq =
        util::get_bool_env("XLLM_DSV41_DECODE_TP8_SKIP_QDQ", false);
    const bool do_qdq = original_fp8_activation_ && !skip_qdq;
    torch::Tensor x = hidden.contiguous();
    if (do_qdq) {
      x = std::get<0>(kernel::musa::deepseek_v41_block32_qdq(x));
    }
    static const bool w5p_gemv =
        util::get_bool_env("XLLM_DSV41_W5P_FAST_GEMV", false);
    const bool use_w5p = w5p_gemv && !do_qdq && x.size(0) > 0 && x.size(0) <= 6 &&
                         x.scalar_type() == torch::kBFloat16 && (x.size(1) % 8) == 0;
    static const bool use_fp8_gemv =
        util::get_bool_env("XLLM_DSV41_DECODE_TP8_FP8_GEMM", false);
    static const int64_t w5t_fp8_mask =
        util::get_int_env("XLLM_DSV41_W5T_TP8_DENSE_BLOCK32", 0);
    static const int64_t w5u_wmma_mask_p =
        util::get_int_env("XLLM_DSV41_W5U_WMMA_TP8_ATTN", 0);
    static const int64_t w6i_fp8_mask_p =
        util::get_int_env("XLLM_DSV41_W6I_WMMA_FP8_ATTN", 0);
    static const int64_t w7d_hw_fp8_max_m_qkv =
        util::get_int_env("XLLM_DSV41_W6M_HW_FP8_MAX_M", 0);
    static const int64_t w9g_draft_max_m_qkv =
        util::get_int_env("XLLM_DSV41_W9G_DRAFT_MAX_M", 0);
    const int64_t w7a_max_m_qkv = (heads_ == 8 && groups_ == 1 && w9g_draft_max_m_qkv > 0)
        ? w9g_draft_max_m_qkv
        : (w7d_hw_fp8_max_m_qkv > 0
            ? w7d_hw_fp8_max_m_qkv
            : (util::get_bool_env("XLLM_DSV41_W7A_UNLOCK_M96", false) ? 128 : 24));
    static const int64_t w6m_hw_fp8_mask_qkv =
        util::get_int_env("XLLM_DSV41_W6M_HW_FP8_ATTN", 0);
    static const int64_t w9g_mudnn_mask =
        util::get_int_env("XLLM_DSV41_W9G_MUDNN_FP8_ATTN", 0);
    static const int64_t w9g_mudnn_min_m =
        util::get_int_env("XLLM_DSV41_W9G_MUDNN_FP8_MIN_M", 1);
    static const int64_t w9g_mudnn_max_m =
        util::get_int_env("XLLM_DSV41_W9G_MUDNN_FP8_MAX_M", 128);
    const bool use_mudnn_m = !do_qdq && x.scalar_type() == torch::kBFloat16 &&
        x.size(0) >= w9g_mudnn_min_m && x.size(0) <= w9g_mudnn_max_m;
    const bool skinny_fp8 = !use_w5p && use_fp8_gemv && tp8_fp8_ready_ && x.size(0) <= 24;
    torch::Tensor qkv;
    static const bool mk_late128_fp8_qkv =
        util::get_bool_env("XLLM_DSV41_MK_LATE128_FP8_DENSE", false);
    static const int64_t mk_late128_fp8_min_m =
        util::get_int_env("XLLM_DSV41_MK_LATE128_FP8_MIN_M", 161);
    if (mk_late128_fp8_qkv && late128_tp8_fp8_ready_ && !do_qdq &&
        x.size(0) >= mk_late128_fp8_min_m && x.scalar_type() == torch::kBFloat16 &&
        table.scalar_type() == torch::kFloat32 && table.size(1) == 64 &&
        head_dim_ == 512) {
      const int64_t M = x.size(0);
      auto [xf, xs] = kernel::musa::v13_mk_bf16_to_rowwise_fp8_pad16(x);
      torch::Tensor qkv_m = at::_scaled_mm(
          xf, qkv_a_fp8_t_, xs, qkv_a_col_scale_,
          std::nullopt, std::nullopt, torch::kBFloat16).narrow(0, 0, M);
      auto [qr, kv_out] = kernel::musa::v13_rmsnorm_split2_rope_key(
          qkv_m, weights_[1], weights_[4], positions, table, weights_[0].size(0), epsilon_);
      auto [qrf, qrs] = kernel::musa::v13_mk_bf16_to_rowwise_fp8_pad16(qr);
      torch::Tensor query = at::_scaled_mm(
          qrf, q_b_tp8_rowfp8_t_, qrs, q_b_tp8_rowfp8_sc_,
          std::nullopt, std::nullopt, torch::kBFloat16)
          .narrow(0, 0, M).view({M, 8, head_dim_});
      kernel::musa::v13_rope_tail64_inplace(query, positions, table, /*inverse=*/false);
      LOG_FIRST_N(INFO, 2) << "V41_MK_LATE128_QKV_ROWFP8_ACTIVE M=" << M;
      return {query, kv_out, qr};
    }
    static const int64_t w9v_qkva_max_m =
        util::get_int_env("XLLM_DSV41_W9V_QKVA_MAX_M", 0);
    static const int64_t w9v_qb_max_m =
        util::get_int_env("XLLM_DSV41_W9V_QB_MAX_M", 0);
    if (w9v_i8_ready_ && w9v_qkva_max_m > 0 && !do_qdq &&
        x.size(0) > 0 && x.size(0) <= w9v_qkva_max_m &&
        x.scalar_type() == torch::kBFloat16 &&
        weights_[0].size(0) <= 1280 && (qkv_a_i8_.size(0) - weights_[0].size(0)) <= 1280 &&
        (qkv_a_i8_.size(0) % 128) == 0 && (qkv_a_i8_.size(1) % 64) == 0 &&
        table.scalar_type() == torch::kFloat32 && table.size(1) == 64) {
      auto [qr, kv_out] = kernel::musa::v13_w9v_w8a16_qkva_norm_rope(
          x, qkv_a_i8_, qkv_a_i8_scale_, weights_[1], weights_[4], positions, table,
          weights_[0].size(0), epsilon_);
      torch::Tensor query;
      if (w9v_qb_max_m > 0 && x.size(0) <= w9v_qb_max_m &&
          q_b_tp8_i8_.size(0) == 4096 && q_b_tp8_i8_.size(1) == 1280 && head_dim_ == 512) {
        query = kernel::musa::v13_w9v_w8a16_qb_rope(
            qr, q_b_tp8_i8_, q_b_tp8_i8_scale_, positions, table);
      } else {
        query = torch::linear(qr, q_b_tp8_bf16_).view({qr.size(0), 8, head_dim_});
        kernel::musa::v13_rope_tail64_inplace(query, positions, table, /*inverse=*/false);
      }
      return {query, kv_out, qr};
    }
    // Also allow W9V q_b+rope standalone when x.size(0) > w9v_qkva_max_m (e.g. M=96!)
    if (w9v_i8_ready_ && w9v_qb_max_m > 0 && !do_qdq &&
        x.size(0) > w9v_qkva_max_m && x.size(0) <= w9v_qb_max_m &&
        x.scalar_type() == torch::kBFloat16 && qkv_a_bf16_.defined() &&
        q_b_tp8_i8_.size(0) == 4096 && q_b_tp8_i8_.size(1) == 1280 &&
        head_dim_ == 512 && table.scalar_type() == torch::kFloat32 && table.size(1) == 64) {
      torch::Tensor qkv_m = torch::linear(x, qkv_a_bf16_);
      auto [qr, kv_out] = kernel::musa::v13_rmsnorm_split2_rope_key(
          qkv_m, weights_[1], weights_[4], positions, table, weights_[0].size(0), epsilon_);
      torch::Tensor query = kernel::musa::v13_w9v_w8a16_qb_rope(
          qr, q_b_tp8_i8_, q_b_tp8_i8_scale_, positions, table);
      return {query, kv_out, qr};
    }
    static const int64_t w9t_qkva_max_m =
        util::get_int_env("XLLM_DSV41_W9T_SQMMA_QKVA_MAX_M", 0);
    static const int64_t w9q_qb_rope_max_m_top =
        util::get_int_env("XLLM_DSV41_W9Q_SQMMA_QB_ROPE_MAX_M", 0);
    if (w9t_qkva_max_m > 0 && !do_qdq && x.size(0) > 0 && x.size(0) <= w9t_qkva_max_m &&
        x.scalar_type() == torch::kBFloat16 && qkv_a_bf16_.defined() &&
        weights_[0].size(0) <= 1280 && (qkv_a_bf16_.size(0) - weights_[0].size(0)) <= 1280 &&
        (qkv_a_bf16_.size(0) % 64) == 0 && (qkv_a_bf16_.size(1) % 64) == 0 &&
        table.scalar_type() == torch::kFloat32 && table.size(1) <= 64 &&
        (table.size(1) % 2) == 0) {
      auto [qr, kv_out] = kernel::musa::v13_w9t_sqmma_qkva_norm_rope_bf16(
          x, qkv_a_bf16_, weights_[1], weights_[4], positions, table,
          weights_[0].size(0), epsilon_);
      torch::Tensor query;
      if (w9q_qb_rope_max_m_top > 0 && x.size(0) <= w9q_qb_rope_max_m_top &&
          q_b_tp8_bf16_.defined() && q_b_tp8_bf16_.size(0) == 4096 &&
          q_b_tp8_bf16_.size(1) == 1280 && head_dim_ == 512) {
        query = kernel::musa::v13_w9q_sqmma_qb_rope_m16(
            qr, q_b_tp8_bf16_, positions, table);
      } else {
        query = torch::linear(qr, q_b_tp8_bf16_).view({qr.size(0), 8, head_dim_});
        kernel::musa::v13_rope_tail64_inplace(query, positions, table, /*inverse=*/false);
      }
      return {query, kv_out, qr};
    }
    static const bool w6r_qkva_sk2 =
        util::get_bool_env("XLLM_DSV41_W6R_HW_FP8_QKVA_SK2", false);
    if (use_mudnn_m && (w9g_mudnn_mask & 1) != 0 && qkv_a_m128_w_.defined()) {
      auto [x_fp8, x_sc] = kernel::musa::v13_w9g_bf16_to_fp8_b128(x);
      torch::Tensor qkv_pad = kernel::musa::gemm_fp8_nt_groupwise(
          x_fp8, qkv_a_m128_w_, x_sc, qkv_a_m128_s_, torch::kBFloat16);
      qkv = (qkv_pad.size(1) == qkv_a_bf16_.size(0))
          ? std::move(qkv_pad)
          : qkv_pad.narrow(1, 0, qkv_a_bf16_.size(0)).contiguous();
      LOG_FIRST_N(INFO, 2) << "V41_W9G_MUDNN_FP8_QKVA_ACTIVE rows=" << x.size(0);
    } else if ((((w6m_hw_fp8_mask_qkv & 1) != 0) || w6r_qkva_sk2) && !do_qdq && tp8_fp8_ready_ &&
        qkv_a_fp8_.defined() && qkv_a_scale_.defined() &&
        x.size(0) > 0 && x.size(0) <= w7a_max_m_qkv && x.scalar_type() == torch::kBFloat16 &&
        (qkv_a_fp8_.size(0) % 32) == 0 && (qkv_a_fp8_.size(1) % 32) == 0) {
      auto [x_fp8, x_sc] = kernel::musa::v13_w6n_bf16_to_fp8_b32(x);
      qkv = w6r_qkva_sk2
          ? kernel::musa::v13_w6r_hw_fp8_gemm_sk2_bf16(
                x_fp8, x_sc, qkv_a_fp8_, qkv_a_scale_, x.size(0))
          : kernel::musa::v13_w6m_hw_fp8_gemm_bf16(
                x_fp8, x_sc, qkv_a_fp8_, qkv_a_scale_, x.size(0));
      LOG_FIRST_N(INFO, 2) << "V41_W6N_HW_FP8_QKVA_ACTIVE rows=" << x.size(0)
                           << " n=" << qkv_a_fp8_.size(0) << " k=" << qkv_a_fp8_.size(1)
                           << " sk2=" << (w6r_qkva_sk2 ? 1 : 0);
    } else {
      qkv = use_w5p
          ? kernel::musa::v13_w5p_bf16_gemv_f32(x, qkv_a_bf16_)
          : (skinny_fp8
                 ? kernel::musa::v13_fp8_block32_gemm_bf16(x, qkv_a_fp8_, qkv_a_scale_)
                 : tp8_w5u_wmma_or_bf16(x, qkv_a_fp8_, qkv_a_scale_, qkv_a_bf16_, (w5t_fp8_mask & 1) != 0, !do_qdq && (w5u_wmma_mask_p & 1) != 0, 4, !do_qdq && (w6i_fp8_mask_p & 1) != 0).contiguous());
    }
    // Wave 5F-3: Fused RMSNorm(qr, key)+RoPE(key) and 1-warp in-place RoPE(query)!
    static const bool fused_decode_rope =
        util::get_bool_env("XLLM_DSV41_DECODE_FUSED_ROPE", true);
    if (fused_decode_rope && !do_qdq && table.size(1) <= 64 &&
        x.scalar_type() == torch::kBFloat16) {
      static const int64_t w6m_hw_fp8_mask_p =
          util::get_int_env("XLLM_DSV41_W6M_HW_FP8_ATTN", 0);
      if (use_mudnn_m && (w9g_mudnn_mask & 2) != 0 && q_b_m128_w_.defined()) {
        auto [qr, kv_out] = kernel::musa::v13_rmsnorm_split2_rope_key(
            qkv, weights_[1], weights_[4], positions, table, weights_[0].size(0), epsilon_);
        auto [qr_fp8, qr_sc] = kernel::musa::v13_w9g_bf16_to_fp8_b128(qr);
        torch::Tensor query = kernel::musa::gemm_fp8_nt_groupwise(
            qr_fp8, q_b_m128_w_, qr_sc, q_b_m128_s_, torch::kBFloat16).view({x.size(0), 8, head_dim_});
        kernel::musa::v13_rope_tail64_inplace(query, positions, table, /*inverse=*/false);
        LOG_FIRST_N(INFO, 2) << "V41_W9G_MUDNN_FP8_QB_ACTIVE rows=" << x.size(0);
        return {query, kv_out, qr};
      }
      static const int64_t w9q_qb_rope_max_m =
          util::get_int_env("XLLM_DSV41_W9Q_SQMMA_QB_ROPE_MAX_M", 0);
      if (w9q_qb_rope_max_m > 0 && x.size(0) > 0 && x.size(0) <= w9q_qb_rope_max_m &&
          q_b_tp8_bf16_.defined() && q_b_tp8_bf16_.size(0) == 4096 &&
          q_b_tp8_bf16_.size(1) == 1280 && head_dim_ == 512 &&
          table.scalar_type() == torch::kFloat32 && table.size(1) <= 64 &&
          (table.size(1) % 2) == 0) {
        auto [qr, kv_out] = kernel::musa::v13_rmsnorm_split2_rope_key(
            qkv, weights_[1], weights_[4], positions, table, weights_[0].size(0), epsilon_);
        torch::Tensor query = kernel::musa::v13_w9q_sqmma_qb_rope_m16(
            qr, q_b_tp8_bf16_, positions, table);
        return {query, kv_out, qr};
      }
      if ((w6m_hw_fp8_mask_p & 2) != 0 && tp8_fp8_ready_ &&
          q_b_tp8_fp8_.defined() && q_b_tp8_scale_.defined() &&
          x.size(0) > 0 && x.size(0) <= w7a_max_m_qkv && (head_dim_ % 32) == 0 &&
          (q_b_tp8_fp8_.size(0) % 32) == 0 && (q_b_tp8_fp8_.size(1) % 32) == 0 &&
          (table.size(1) % 32) == 0) {
        auto [qr, kv_out, qr_fp8, qr_sc] = kernel::musa::v13_w6m_rmsnorm_split2_rope_key_qfp8(
            qkv, weights_[1], weights_[4], positions, table, weights_[0].size(0), epsilon_);
        torch::Tensor query = kernel::musa::v13_w6m_hw_fp8_qb_rope_bf16(
            qr_fp8, qr_sc, q_b_tp8_fp8_, q_b_tp8_scale_, positions, table,
            x.size(0), head_dim_).view({x.size(0), 8, head_dim_});
        LOG_FIRST_N(INFO, 2) << "V41_W6M_HW_FP8_QB_ROPE_ACTIVE rows=" << x.size(0)
                             << " n=" << q_b_tp8_fp8_.size(0) << " k=" << q_b_tp8_fp8_.size(1);
        return {query, kv_out, qr};
      }
      auto [qr, kv_out] = kernel::musa::v13_rmsnorm_split2_rope_key(
          qkv, weights_[1], weights_[4], positions, table, weights_[0].size(0), epsilon_);
      torch::Tensor query = (use_w5p && (qr.size(1) % 8) == 0
          ? kernel::musa::v13_w5p_bf16_gemv_f32(qr, q_b_tp8_bf16_)
          : (skinny_fp8
                 ? kernel::musa::v13_fp8_block32_gemm_bf16(qr, q_b_tp8_fp8_, q_b_tp8_scale_)
                 : tp8_w5u_wmma_or_bf16(qr.contiguous(), q_b_tp8_fp8_, q_b_tp8_scale_, q_b_tp8_bf16_, (w5t_fp8_mask & 2) != 0, (w5u_wmma_mask_p & 2) != 0, 0, (w6i_fp8_mask_p & 2) != 0))).contiguous().view({qr.size(0), 8, head_dim_});
      if (use_w5p) {
        LOG_FIRST_N(INFO, 2) << "V41_W5P_FAST_GEMV_PREP_ACTIVE rows=" << x.size(0);
      }
      kernel::musa::v13_rope_tail64_inplace(query, positions, table, /*inverse=*/false);
      LOG_FIRST_N(INFO, 2) << "V41_W5F_FUSED_ROPE_PREP_ACTIVE rows=" << x.size(0);
      return {query, kv_out, qr};
    }
    auto [qr, key] = kernel::musa::v13_rmsnorm_split2(
        qkv, weights_[1], weights_[4], weights_[0].size(0), epsilon_);
    torch::Tensor qr_act = qr;
    if (do_qdq) {
      qr_act = std::get<0>(kernel::musa::deepseek_v41_block32_qdq(qr.contiguous()));
    }
    const torch::Tensor query_raw = (skinny_fp8
        ? kernel::musa::v13_fp8_block32_gemm_bf16(qr_act, q_b_tp8_fp8_, q_b_tp8_scale_)
        : torch::linear(qr_act, q_b_tp8_bf16_)).view({qr.size(0), 8, head_dim_});
    if (skinny_fp8) {
      LOG_FIRST_N(INFO, 2) << "V41_W5B_TP8_FP8_SKINNY_GEMM_ACTIVE rows=" << x.size(0);
    }
    const torch::Tensor query = rope(query_raw, positions, table, /*inverse=*/false);
    const torch::Tensor kv_out =
        do_qdq ? rope_qdq(key, positions, table, /*inverse=*/false)
               : rope(key, positions, table, /*inverse=*/false);
    return {query, kv_out, qr};
  }

  torch::Tensor project_output_tp8_decode(
      const torch::Tensor& attention,
      const torch::Tensor& positions,
      const torch::Tensor& table) const {
    CHECK(tp8_decode_ready_);
    CHECK_EQ(attention.dim(), 3);
    CHECK_EQ(attention.size(1), 8);
    CHECK_EQ(attention.size(2), head_dim_);
    torch::DeviceGuard guard(attention.device());
    static const bool skip_qdq =
        util::get_bool_env("XLLM_DSV41_DECODE_TP8_SKIP_QDQ", false);
    const bool do_qdq = original_fp8_activation_ && !skip_qdq;
    static const bool fused_decode_rope_out =
        util::get_bool_env("XLLM_DSV41_DECODE_FUSED_ROPE", true);
    static const int64_t w7d_hw_fp8_max_m_o =
        util::get_int_env("XLLM_DSV41_W6M_HW_FP8_MAX_M", 0);
    static const int64_t w9g_draft_max_m_o =
        util::get_int_env("XLLM_DSV41_W9G_DRAFT_MAX_M", 0);
    const int64_t w7a_max_m_o = (heads_ == 8 && groups_ == 1 && w9g_draft_max_m_o > 0)
        ? w9g_draft_max_m_o
        : (w7d_hw_fp8_max_m_o > 0
            ? w7d_hw_fp8_max_m_o
            : (util::get_bool_env("XLLM_DSV41_W7A_UNLOCK_M96", false) ? 128 : 24));
    static const int64_t w6m_hw_fp8_mask_o =
        util::get_int_env("XLLM_DSV41_W6M_HW_FP8_ATTN", 0);
    static const int64_t w9g_mudnn_mask_o =
        util::get_int_env("XLLM_DSV41_W9G_MUDNN_FP8_ATTN", 0);
    static const int64_t w9g_mudnn_min_m_o =
        util::get_int_env("XLLM_DSV41_W9G_MUDNN_FP8_MIN_M", 1);
    static const int64_t w9g_mudnn_max_m_o =
        util::get_int_env("XLLM_DSV41_W9G_MUDNN_FP8_MAX_M", 128);
    if (((w9g_mudnn_mask_o & 12) != 0) && fused_decode_rope_out && !do_qdq &&
        attention.size(0) >= w9g_mudnn_min_m_o && attention.size(0) <= w9g_mudnn_max_m_o &&
        table.size(1) <= 64 && attention.is_contiguous() &&
        attention.scalar_type() == torch::kBFloat16) {
      torch::Tensor attn_mut = attention;
      kernel::musa::v13_rope_tail64_inplace(attn_mut, positions, table, /*inverse=*/true);
      torch::Tensor val_m = attn_mut.view({attention.size(0), 8 * head_dim_});
      torch::Tensor low_m;
      if ((w9g_mudnn_mask_o & 4) != 0 && wo_a_m128_w_.defined()) {
        auto [vf, vs] = kernel::musa::v13_w9g_bf16_to_fp8_b128(val_m);
        low_m = kernel::musa::gemm_fp8_nt_groupwise(vf, wo_a_m128_w_, vs, wo_a_m128_s_, torch::kBFloat16);
      } else {
        low_m = torch::linear(val_m, wo_a_tp8_bf16_);
      }
      LOG_FIRST_N(INFO, 2) << "V41_W9G_MUDNN_FP8_OPROJ_ACTIVE rows=" << attention.size(0)
                           << " mask=" << w9g_mudnn_mask_o;
      if ((w9g_mudnn_mask_o & 8) != 0 && o_b_m128_w_.defined()) {
        auto [lf, ls] = kernel::musa::v13_w9g_bf16_to_fp8_b128(low_m);
        return kernel::musa::gemm_fp8_nt_groupwise(lf, o_b_m128_w_, ls, o_b_m128_s_, torch::kBFloat16);
      }
      return torch::linear(low_m, o_b_tp8_bf16_);
    }
    if ((w6m_hw_fp8_mask_o & 12) == 12 && fused_decode_rope_out && !do_qdq &&
        tp8_fp8_ready_ && wo_a_tp8_fp8_.defined() && wo_a_tp8_scale_.defined() &&
        o_b_tp8_fp8_.defined() && o_b_tp8_scale_.defined() &&
        attention.size(0) > 0 && attention.size(0) <= w7a_max_m_o &&
        table.size(1) <= 64 && (table.size(1) % 32) == 0 && (head_dim_ % 32) == 0 &&
        attention.is_contiguous() && attention.scalar_type() == torch::kBFloat16 &&
        (wo_a_tp8_fp8_.size(0) % 32) == 0 && (wo_a_tp8_fp8_.size(1) % 32) == 0 &&
        (o_b_tp8_fp8_.size(0) % 32) == 0 && (o_b_tp8_fp8_.size(1) % 32) == 0) {
      auto [val_fp8, val_sc] = kernel::musa::v13_w6m_inv_rope_tail64_to_fp8_b32(
          attention, positions, table);
      auto [low_fp8, low_sc] = kernel::musa::v13_w6m_hw_fp8_woa_to_fp8_b32(
          val_fp8, val_sc, wo_a_tp8_fp8_, wo_a_tp8_scale_, attention.size(0));
      LOG_FIRST_N(INFO, 2) << "V41_W6M_HW_FP8_OPROJ_ACTIVE rows=" << attention.size(0)
                           << " woa_n=" << wo_a_tp8_fp8_.size(0)
                           << " ob_n=" << o_b_tp8_fp8_.size(0);
      return kernel::musa::v13_w6m_hw_fp8_gemm_bf16(
          low_fp8, low_sc, o_b_tp8_fp8_, o_b_tp8_scale_, attention.size(0));
    }
    torch::Tensor val;
    if (fused_decode_rope_out && !do_qdq && table.size(1) <= 64 &&
        attention.is_contiguous() && attention.scalar_type() == torch::kBFloat16) {
      torch::Tensor attn_mut = attention;
      kernel::musa::v13_rope_tail64_inplace(attn_mut, positions, table, /*inverse=*/true);
      val = attn_mut.view({attention.size(0), 8 * head_dim_});
    } else {
      val = (do_qdq ? rope_qdq(attention, positions, table, /*inverse=*/true)
                    : rope(attention, positions, table, /*inverse=*/true))
                .view({attention.size(0), 8 * head_dim_});
    }
    static const bool mk_late128_fp8_o =
        util::get_bool_env("XLLM_DSV41_MK_LATE128_FP8_DENSE", false);
    static const int64_t mk_late128_fp8_o_min_m =
        util::get_int_env("XLLM_DSV41_MK_LATE128_FP8_MIN_M", 161);
    if (mk_late128_fp8_o && late128_tp8_fp8_ready_ && !do_qdq &&
        val.size(0) >= mk_late128_fp8_o_min_m && val.scalar_type() == torch::kBFloat16) {
      const int64_t M = val.size(0);
      auto [vf, vs] = kernel::musa::v13_mk_bf16_to_rowwise_fp8_pad16(val);
      torch::Tensor low = at::_scaled_mm(
          vf, wo_a_tp8_rowfp8_t_, vs, wo_a_tp8_rowfp8_sc_,
          std::nullopt, std::nullopt, torch::kBFloat16).narrow(0, 0, M);
      auto [lf, ls] = kernel::musa::v13_mk_bf16_to_rowwise_fp8_pad16(low);
      torch::Tensor out = at::_scaled_mm(
          lf, o_b_tp8_rowfp8_t_, ls, o_b_tp8_rowfp8_sc_,
          std::nullopt, std::nullopt, torch::kBFloat16).narrow(0, 0, M);
      LOG_FIRST_N(INFO, 2) << "V41_MK_LATE128_OPROJ_ROWFP8_ACTIVE M=" << M;
      return out;
    }
    static const int64_t w9v_oproj_max_m =
        util::get_int_env("XLLM_DSV41_W9V_OPROJ_MAX_M", 0);
    if (w9v_i8_ready_ && w9v_oproj_max_m > 0 && !do_qdq &&
        val.size(0) > 0 && val.size(0) <= w9v_oproj_max_m &&
        val.scalar_type() == torch::kBFloat16 &&
        (wo_a_tp8_i8_.size(0) % 128) == 0 && (wo_a_tp8_i8_.size(1) % 128) == 0 &&
        (o_b_tp8_i8_.size(0) % 128) == 0 && (o_b_tp8_i8_.size(1) % 64) == 0) {
      torch::Tensor low = kernel::musa::v13_w9v_w8a16_woa(val, wo_a_tp8_i8_, wo_a_tp8_i8_scale_);
      return kernel::musa::v13_w9v_w8a16_ob(low, o_b_tp8_i8_, o_b_tp8_i8_scale_);
    }
    static const int64_t w9t_oproj_max_m =
        util::get_int_env("XLLM_DSV41_W9T_SQMMA_OPROJ_MAX_M", 0);
    if (w9t_oproj_max_m > 0 && !do_qdq && val.size(0) > 0 &&
        (val.size(0) <= w9t_oproj_max_m || (w9t_oproj_max_m >= 64 && val.size(0) == 128)) &&
        val.scalar_type() == torch::kBFloat16 &&
        wo_a_tp8_bf16_.defined() && o_b_tp8_bf16_.defined() &&
        (wo_a_tp8_bf16_.size(0) % 64) == 0 && (wo_a_tp8_bf16_.size(1) % 64) == 0 &&
        (o_b_tp8_bf16_.size(0) % 128) == 0 && (o_b_tp8_bf16_.size(1) % 64) == 0) {
      torch::Tensor low = kernel::musa::v13_w9t_sqmma_woa_bf16(val, wo_a_tp8_bf16_);
      return kernel::musa::v13_w9t_sqmma_ob_bf16(low, o_b_tp8_bf16_);
    }
    static const bool w5p_gemv =
        util::get_bool_env("XLLM_DSV41_W5P_FAST_GEMV", false);
    if (w5p_gemv && !do_qdq && val.size(0) > 0 && val.size(0) <= 6 &&
        val.scalar_type() == torch::kBFloat16 && (val.size(1) % 8) == 0 &&
        (wo_a_tp8_bf16_.size(0) % 8) == 0) {
      torch::Tensor low = kernel::musa::v13_w5p_bf16_gemv_f32(val, wo_a_tp8_bf16_);
      LOG_FIRST_N(INFO, 2) << "V41_W5P_FAST_GEMV_OPROJ_ACTIVE rows=" << val.size(0);
      return kernel::musa::v13_w5p_bf16_gemv_f32(low, o_b_tp8_bf16_);
    }
    static const bool use_fp8_gemv =
        util::get_bool_env("XLLM_DSV41_DECODE_TP8_FP8_GEMM", false);
    static const int64_t w5t_fp8_mask_o =
        util::get_int_env("XLLM_DSV41_W5T_TP8_DENSE_BLOCK32", 0);
    static const int64_t w5u_wmma_mask_o =
        util::get_int_env("XLLM_DSV41_W5U_WMMA_TP8_ATTN", 0);
    static const int64_t w6i_fp8_mask_o =
        util::get_int_env("XLLM_DSV41_W6I_WMMA_FP8_ATTN", 0);
    const bool skinny_fp8 = use_fp8_gemv && tp8_fp8_ready_ && val.size(0) <= 24;
    torch::Tensor low = (skinny_fp8 && wo_a_tp8_fp8_.defined())
        ? kernel::musa::v13_fp8_block32_gemm_bf16(val, wo_a_tp8_fp8_, wo_a_tp8_scale_)
        : tp8_w5u_wmma_or_bf16(val.contiguous(), wo_a_tp8_fp8_, wo_a_tp8_scale_, wo_a_tp8_bf16_, (w5t_fp8_mask_o & 4) != 0, !do_qdq && (w5u_wmma_mask_o & 4) != 0, 4, !do_qdq && (w6i_fp8_mask_o & 4) != 0);
    if (do_qdq) {
      low = std::get<0>(kernel::musa::deepseek_v41_block32_qdq(low.contiguous()));
    }
    return skinny_fp8
        ? kernel::musa::v13_fp8_block32_gemm_bf16(low, o_b_tp8_fp8_, o_b_tp8_scale_)
        : tp8_w5u_wmma_or_bf16(low.contiguous(), o_b_tp8_fp8_, o_b_tp8_scale_, o_b_tp8_bf16_, (w5t_fp8_mask_o & 8) != 0, !do_qdq && (w5u_wmma_mask_o & 8) != 0, 0, !do_qdq && (w6i_fp8_mask_o & 8) != 0);
  }

  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> prepare(
      const torch::Tensor& hidden,
      const torch::Tensor& positions,
      const torch::Tensor& table,
      bool static_verify = false) const {
    check_hidden(hidden);
    check_rotary(positions, table, hidden.size(0));
    torch::DeviceGuard guard(hidden.device());
    if (static_verify && verify_kv_overlap_ != nullptr && hidden.size(0) > 1 &&
        hidden.size(0) <= 384 && verify_kv_overlap_->can_fork()) {
      torch::Tensor key = verify_kv_overlap_->launch(hidden, [&]() {
        return prepare_context_kv(hidden, positions, table);
      });
      auto [query, qr] = prepare_query(hidden, positions, table);
      verify_kv_overlap_->join(key);
      LOG_FIRST_N(INFO, 1)
          << "Native V4.1 overlaps query and KV verify projection: rows="
          << hidden.size(0);
      return {query, key, qr};
    }
    static const bool skip_qdq_draft =
        util::get_bool_env("XLLM_DSV41_DECODE_TP8_SKIP_QDQ", false);
    static const bool fused_rope_draft =
        util::get_bool_env("XLLM_DSV41_DECODE_FUSED_ROPE", true);
    if (fused_rope_draft && skip_qdq_draft && packed_qkv_ != nullptr &&
        hidden.size(0) <= 24 && table.size(1) <= 64 &&
        hidden.scalar_type() == torch::kBFloat16) {
      const torch::Tensor packed = packed_qkv_->forward(hidden).contiguous();
      auto [qr, kv_out] = kernel::musa::v13_rmsnorm_split2_rope_key(
          packed, weights_[1], weights_[4], positions, table, weights_[0].size(0), epsilon_);
      torch::Tensor q_raw =
          q_b_.forward(qr).contiguous().view({qr.size(0), heads_, head_dim_});
      kernel::musa::v13_rope_tail64_inplace(q_raw, positions, table, /*inverse=*/false);
      return {q_raw, kv_out, qr};
    }
    torch::Tensor qr;
    torch::Tensor key;
    static const int64_t w7a_max_m_pq =
        util::get_bool_env("XLLM_DSV41_W7A_UNLOCK_M96", false) ? 128 : 24;
    if (packed_qkv_ != nullptr && hidden.size(0) <= w7a_max_m_pq) {
      const torch::Tensor packed = packed_qkv_->forward(hidden).contiguous();
      std::tie(qr, key) = kernel::musa::v13_rmsnorm_split2(
          packed, weights_[1], weights_[4], weights_[0].size(0), epsilon_);
    } else {
      qr = norm(q_a_.forward(hidden), weights_[1]);
      key = norm(kv_.forward(hidden), weights_[4]);
    }
    return {project_query(qr, positions, table),
            rope_qdq(key, positions, table, /*inverse=*/false),
            qr};
  }

  bool has_local_qkv_fp8() const {
    return qkv_a_fp8_t_.defined() && qkv_a_col_scale_.defined();
  }

  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> prepare_local_qkv_fp8(
      const torch::Tensor& hidden,
      const torch::Tensor& positions,
      const torch::Tensor& table) const {
    check_hidden(hidden);
    check_rotary(positions, table, hidden.size(0));
    torch::DeviceGuard guard(hidden.device());
    const int64_t M = hidden.size(0);
    auto [xf, xs] = kernel::musa::v13_mk_bf16_to_rowwise_fp8_pad16(hidden);
    torch::Tensor qkv = at::_scaled_mm(
        xf, qkv_a_fp8_t_, xs, qkv_a_col_scale_,
        std::nullopt, std::nullopt, torch::kBFloat16).narrow(0, 0, M).contiguous();
    auto [qr, key] = kernel::musa::v13_rmsnorm_split2_rope_key(
        qkv, weights_[1], weights_[4], positions, table, weights_[0].size(0), epsilon_);
    LOG_FIRST_N(INFO, 2) << "V41_MK_PF_LOCAL_QKV_FP8_ACTIVE rows=" << M;
    return {project_query(qr, positions, table), std::move(key), std::move(qr)};
  }

  std::pair<torch::Tensor, torch::Tensor> prepare_local_qr_key_fp8(
      const torch::Tensor& hidden,
      const torch::Tensor& positions,
      const torch::Tensor& table) const {
    check_hidden(hidden);
    check_rotary(positions, table, hidden.size(0));
    torch::DeviceGuard guard(hidden.device());
    const int64_t M = hidden.size(0);
    auto [xf, xs] = kernel::musa::v13_mk_bf16_to_rowwise_fp8_pad16(hidden);
    torch::Tensor qkv = at::_scaled_mm(
        xf, qkv_a_fp8_t_, xs, qkv_a_col_scale_,
        std::nullopt, std::nullopt, torch::kBFloat16).narrow(0, 0, M);
    auto [qr, key] = kernel::musa::v13_rmsnorm_split2_rope_key(
        qkv, weights_[1], weights_[4], positions, table, weights_[0].size(0), epsilon_);
    return {std::move(qr), std::move(key)};
  }

  std::pair<torch::Tensor, torch::Tensor> prepare_query(
      const torch::Tensor& hidden,
      const torch::Tensor& positions,
      const torch::Tensor& table) const {
    check_hidden(hidden);
    check_rotary(positions, table, hidden.size(0));
    torch::DeviceGuard guard(hidden.device());
    torch::Tensor qr;
    if (packed_qkv_ != nullptr && hidden.size(0) == 1) {
      const torch::Tensor packed = packed_qkv_->forward(hidden);
      qr = norm(packed.narrow(1, 0, weights_[0].size(0)), weights_[1]);
    } else {
      qr = norm(q_a_.forward(hidden), weights_[1]);
    }
    return {project_query(qr, positions, table), qr};
  }

  torch::Tensor prepare_qa_local(const torch::Tensor& hidden) const {
    check_hidden(hidden);
    torch::DeviceGuard guard(hidden.device());
    return norm(q_a_.forward(hidden), weights_[1]);
  }

  torch::Tensor project_query_from_qa(const torch::Tensor& qr,
                                      const torch::Tensor& positions,
                                      const torch::Tensor& table) const {
    check_rotary(positions, table, qr.size(0));
    torch::DeviceGuard guard(qr.device());
    return project_query(qr, positions, table);
  }

  torch::Tensor prepare_context_kv(const torch::Tensor& hidden,
                                   const torch::Tensor& positions,
                                   const torch::Tensor& table) const {
    check_hidden(hidden);
    check_rotary(positions, table, hidden.size(0));
    torch::DeviceGuard guard(hidden.device());
    const torch::Tensor key = norm(kv_.forward(hidden), weights_[4]);
    return rope_qdq(key, positions, table, /*inverse=*/false);
  }

  torch::Tensor project_output(const torch::Tensor& attention,
                               const torch::Tensor& positions,
                               const torch::Tensor& table) const {
    CHECK(attention.defined());
    CHECK_EQ(attention.device(), weights_[0].device());
    CHECK_EQ(attention.scalar_type(), torch::kBFloat16);
    CHECK_EQ(attention.dim(), 3);
    CHECK_EQ(attention.size(1), heads_);
    CHECK_EQ(attention.size(2), head_dim_);
    check_rotary(positions, table, attention.size(0));
    torch::DeviceGuard guard(attention.device());
    if (attention.size(0) == 0) {
      return torch::empty({0, weights_[0].size(1)}, attention.options());
    }
    static const bool mk_pf_hybrid_bmm_woa =
        util::get_bool_env("XLLM_DSV41_MK_PF_HYBRID_BMM_WOA", true);
    if (mk_pf_hybrid_bmm_woa && o_b_.rowwise_fp8_active() &&
        groups_ == 8 && heads_ == 64 && head_dim_ == 512 &&
        output_rank_ == 1024 && table.size(1) == 64 &&
        weights_[5].scalar_type() == torch::kBFloat16) {
      const int64_t T = attention.size(0);
      torch::Tensor grouped_in = kernel::musa::v13_mk_out_rope_transpose_bf16_pad16(
          attention, positions, table);
      const torch::Tensor grouped_w =
          weights_[5].view({groups_, output_rank_, heads_ * head_dim_ / groups_});
      torch::Tensor low_grouped =
          torch::bmm(grouped_in, grouped_w.transpose(1, 2));
      std::vector<torch::Tensor> low_gs;
      low_gs.reserve(8);
      for (int g = 0; g < 8; ++g) {
        low_gs.emplace_back(low_grouped.select(0, g));
      }
      auto [ob_fp8, ob_sc] =
          kernel::musa::v13_mk_grouped_ptrs_transpose_rowwise_fp8_pad16(low_gs, T);
      LOG_FIRST_N(INFO, 2) << "V41_MK_PF_HYBRID_BMM_WOA_ACTIVE rows=" << T;
      return o_b_.forward_rowwise_fp8_prequant(ob_fp8, ob_sc, T);
    }
    if (wo_a_grp_fp8_ready_ && o_b_.rowwise_fp8_active() &&
        groups_ == 8 && heads_ == 64 && head_dim_ == 512 &&
        output_rank_ == 1024 && table.size(1) == 64) {
      const int64_t T = attention.size(0);
      auto [x_fp8, x_sc] = kernel::musa::v13_mk_out_rope_transpose_rowwise_fp8_pad16(
          attention, positions, table);
      std::vector<torch::Tensor> low_gs;
      low_gs.reserve(8);
      for (int g = 0; g < 8; ++g) {
        low_gs.emplace_back(at::_scaled_mm(
            x_fp8.select(0, g), wo_a_grp_fp8_t_[g],
            x_sc.select(0, g), wo_a_grp_col_sc_[g],
            std::nullopt, std::nullopt, torch::kBFloat16));
      }
      auto [ob_fp8, ob_sc] =
          kernel::musa::v13_mk_grouped_ptrs_transpose_rowwise_fp8_pad16(low_gs, T);
      LOG_FIRST_N(INFO, 2) << "V41_MK_PF_FP8_WOA_ACTIVE rows=" << T;
      return o_b_.forward_rowwise_fp8_prequant(ob_fp8, ob_sc, T);
    }
    static const bool fused_out_proj_fp8 =
        util::get_bool_env("XLLM_DSV41_FUSED_OUT_PROJ_FP8", false);
    if (fused_out_proj_fp8 && attention.size(0) > 48 &&
        attention.size(0) <= kDeepseekV41PrefillMaxRows && groups_ == 8 &&
        heads_ == 64 && head_dim_ == 512 && output_rank_ == 1024 &&
        table.size(1) == 64 && wo_a_mate_w_.defined() && o_b_.mate_fp8_ready() &&
        attention.is_contiguous() && positions.is_contiguous() &&
        table.is_contiguous()) {
      auto [q_fp8, q_scale] =
          kernel::musa::v13_out_rope_transpose_quant128_fp8(
              attention, positions, table, original_fp8_activation_);
      const torch::Tensor low_grouped =
          kernel::musa::deepseek_v41_dense_mate_grouped_prequant_fp8(
              q_fp8, q_scale, wo_a_mate_w_, wo_a_mate_s_, groups_,
              attention.size(0));
      auto [ob_fp8, ob_scale] =
          kernel::musa::v13_transpose_quant128_fp8(low_grouped);
      LOG_FIRST_N(INFO, 2)
          << "V41_W4B_FUSED_OUT_PROJ_FP8_ACTIVE rows=" << attention.size(0)
          << " qdq=" << original_fp8_activation_;
      return o_b_.forward_prequant_fp8(ob_fp8, ob_scale);
    }
    static const bool out_rope_transpose =
        util::get_bool_env("XLLM_DSV41_PREFILL_OUT_ROPE_TRANSPOSE", true);
    if (out_rope_transpose && original_fp8_activation_ &&
        attention.size(0) > 512 && attention.size(0) <= kDeepseekV41PrefillMaxRows &&
        groups_ == 8 && heads_ == 64 && head_dim_ == 512 &&
        output_rank_ == 1024 && table.size(1) == 64 &&
        !util::get_bool_env("XLLM_DSV41_WOA_MATE_FP8", false) &&
        util::get_bool_env("XLLM_DSV41_VERIFY_WOA_Q6_NO_REPACK", true) &&
        attention.is_contiguous() && positions.is_contiguous() &&
        table.is_contiguous()) {
      const torch::Tensor grouped_input =
          kernel::musa::deepseek_v41_output_rope_qdq_transpose_bf16(
              attention, positions, table);
      const torch::Tensor grouped_weight =
          weights_[5].view({groups_, output_rank_, heads_ * head_dim_ / groups_});
      torch::Tensor low_grouped =
          torch::bmm(grouped_input, grouped_weight.transpose(1, 2));
      static const bool fused_ob_quant =
          util::get_bool_env("XLLM_DSV41_FUSED_OB_TRANSPOSE_QUANT", true);
      if (fused_ob_quant && o_b_.mate_fp8_ready() && low_grouped.is_contiguous()) {
        auto [ob_fp8, ob_scale] =
            kernel::musa::v13_transpose_quant128_fp8(low_grouped);
        LOG_FIRST_N(INFO, 2)
            << "V41_W43_OUT_ROPE_TRANSPOSE_BMM_ACTIVE rows=" << attention.size(0);
        return o_b_.forward_prequant_fp8(ob_fp8, ob_scale);
      }
      return o_b_.forward(
          low_grouped.transpose(0, 1)
              .reshape({attention.size(0), groups_ * output_rank_}));
    }
    static const bool inplace_out_rope =
        util::get_bool_env("XLLM_DSV41_PREFILL_OUTPUT_ROPE_INPLACE", true);
    torch::Tensor rotated_attn;
    if (inplace_out_rope && original_fp8_activation_ &&
        attention.size(0) > 48 && attention.size(0) <= kDeepseekV41PrefillMaxRows &&
        heads_ == 64 && head_dim_ == 512 && table.size(1) == 64 &&
        attention.is_contiguous() && positions.is_contiguous() &&
        table.is_contiguous()) {
      rotated_attn = attention;
      kernel::musa::deepseek_v41_rope_table_qdq_inplace(
          rotated_attn, positions, table, /*inverse=*/true);
    } else {
      rotated_attn = rope_qdq(attention, positions, table, /*inverse=*/true);
    }
    const torch::Tensor value =
        rotated_attn.view({attention.size(0), groups_, heads_ * head_dim_ / groups_});
    const torch::Tensor grouped_weight =
        weights_[5].view({groups_, output_rank_, heads_ * head_dim_ / groups_});
    torch::Tensor low;
    if (value.size(0) == 1 && groups_ == 1 && value.size(2) == 4096 &&
        output_rank_ == 1024) {
      // Same BF16 carrier and shape as the delivered SGLang split-K GEMV.
      // Activation QDQ above remains in place; select before any execution.
      low = kernel::musa::deepseek_v4_wo_a_m1(
          value.contiguous(), grouped_weight, torch::Tensor{});
      CHECK(low.defined()) << "Validated V4.1 wo_a M1 contract was rejected";
    } else if (value.size(0) > 1 && groups_ == 1 &&
               util::get_bool_env("XLLM_DSV41_VERIFY_WOA_Q6_NO_REPACK", true)) {
      low = torch::linear(value.squeeze(1), weights_[5])
                .view({value.size(0), 1, output_rank_});
      LOG_FIRST_N(INFO, 4) << "V41_VERIFY_WOA_Q6_NO_REPACK backend=linear rows="
                           << value.size(0);
    } else if (value.size(0) > 48 && groups_ == 8 && wo_a_mate_w_.defined() &&
               util::get_bool_env("XLLM_DSV41_WOA_MATE_FP8", false)) {
      low = kernel::musa::deepseek_v41_dense_mate_grouped_fp8(
                value.transpose(0, 1).contiguous(),
                wo_a_mate_w_,
                wo_a_mate_s_,
                prequant_directory_)
                .transpose(0, 1)
                .contiguous();
      LOG_FIRST_N(INFO, 4) << "V41_PREFILL_WOA_MATE_FP8 rows=" << value.size(0)
                           << " groups=" << groups_;
    } else if (value.size(0) > 1 && groups_ > 1 &&
               util::get_bool_env("XLLM_DSV41_VERIFY_WOA_Q6_NO_REPACK", true)) {
      static const bool fused_ob_quant =
          util::get_bool_env("XLLM_DSV41_FUSED_OB_TRANSPOSE_QUANT", true);
      torch::Tensor low_grouped =
          torch::bmm(value.transpose(0, 1), grouped_weight.transpose(1, 2));
      if (fused_ob_quant && value.size(0) > 48 && groups_ == 8 &&
          output_rank_ == 1024 && o_b_.mate_fp8_ready() &&
          low_grouped.is_contiguous()) {
        auto [ob_fp8, ob_scale] =
            kernel::musa::v13_transpose_quant128_fp8(low_grouped);
        LOG_FIRST_N(INFO, 2)
            << "V41_W42_FUSED_OB_QUANT_ACTIVE rows=" << value.size(0);
        return o_b_.forward_prequant_fp8(ob_fp8, ob_scale);
      }
      low = low_grouped.transpose(0, 1);
      LOG_FIRST_N(INFO, 4) << "V41_VERIFY_WOA_Q6_NO_REPACK backend=bmm rows="
                           << value.size(0) << " groups=" << groups_;
    } else {
      low = torch::einsum("tgd,grd->tgr", {value, grouped_weight});
    }
    return o_b_.forward(
        low.reshape({attention.size(0), groups_ * output_rank_}));
  }

 private:
  torch::Tensor project_query(const torch::Tensor& qr,
                              const torch::Tensor& positions,
                              const torch::Tensor& table) const {
    const torch::Tensor query =
        q_b_.forward(qr).view({qr.size(0), heads_, head_dim_});
    static const bool query_rope_warp_inplace =
        util::get_bool_env("XLLM_DSV41_PREFILL_QUERY_ROPE_WARP_INPLACE", true);
    if (query_rope_warp_inplace && query.size(0) > 48 &&
        query.size(0) <= kDeepseekV41PrefillMaxRows && heads_ == 64 &&
        head_dim_ == 512 && table.size(1) == 64 && query.is_contiguous() &&
        positions.is_contiguous() && table.is_contiguous() &&
        query.scalar_type() == torch::kBFloat16) {
      kernel::musa::deepseek_v41_query_tail_inplace(query, positions, table);
      LOG_FIRST_N(INFO, 4) << "V41_PREFILL_QUERY_ROPE_WARP_INPLACE rows="
                           << query.size(0) << " heads=" << heads_;
      return query;
    }
    return rope(query, positions, table, /*inverse=*/false);
  }

  static std::vector<torch::Tensor> check_weights(
      std::vector<torch::Tensor> weights,
      const std::vector<torch::Tensor>& fp8_scales) {
    CHECK_EQ(weights.size(), 7);
    CHECK(fp8_scales.empty() || fp8_scales.size() == 7);
    CHECK(weights[0].defined());
    CHECK(weights[0].device().type() == torch::kPrivateUse1);
    for (size_t index = 0; index < weights.size(); ++index) {
      const torch::Tensor& weight = weights[index];
      CHECK(weight.defined());
      CHECK_EQ(weight.device(), weights[0].device());
      const bool fp8 = !fp8_scales.empty() &&
                       (index == 0 || index == 2 || index == 3 || index == 6 ||
                        (index == 5 && fp8_scales[5].defined()));
      CHECK_EQ(weight.scalar_type(),
               fp8 ? torch::kFloat8_e4m3fn : torch::kBFloat16);
      CHECK(fp8_scales.empty() || fp8_scales[index].defined() == fp8);
      CHECK(weight.is_contiguous());
      CHECK_GT(weight.numel(), 0);
    }
    return weights;
  }

  static torch::Tensor projection_scale(
      const std::vector<torch::Tensor>& scales,
      size_t index) {
    return scales.empty() ? torch::Tensor{} : scales[index];
  }

  void check_hidden(const torch::Tensor& hidden) const {
    CHECK(hidden.defined());
    CHECK_EQ(hidden.device(), weights_[0].device());
    CHECK_EQ(hidden.scalar_type(), torch::kBFloat16);
    CHECK_EQ(hidden.dim(), 2);
    CHECK_EQ(hidden.size(1), weights_[0].size(1));
  }

  void check_rotary(const torch::Tensor& positions,
                    const torch::Tensor& table,
                    int64_t rows) const {
    CHECK(positions.defined() && table.defined());
    CHECK_EQ(positions.device(), weights_[0].device());
    CHECK_EQ(table.device(), weights_[0].device());
    CHECK(positions.scalar_type() == torch::kInt64 ||
          positions.scalar_type() == torch::kInt32);
    CHECK_EQ(positions.dim(), 1);
    CHECK_EQ(positions.numel(), rows);
    CHECK_EQ(table.dim(), 2);
    CHECK_EQ(table.scalar_type(), torch::kFloat32);
    CHECK_GT(table.size(1), 0);
    CHECK_EQ(table.size(1) % 2, 0);
    CHECK_LE(table.size(1), head_dim_);
  }

  torch::Tensor norm(const torch::Tensor& input,
                     const torch::Tensor& weight) const {
    return deepseek_v41_rms_norm(input, weight, epsilon_);
  }

  torch::Tensor quantize(const torch::Tensor& input) const {
    if (!original_fp8_activation_) {
      return input;
    }
    return std::get<0>(kernel::musa::deepseek_v41_block32_qdq(
                           input.reshape({-1, input.size(-1)}).contiguous()))
        .reshape(input.sizes());
  }

  torch::Tensor rope_qdq(const torch::Tensor& input,
                         const torch::Tensor& positions,
                         const torch::Tensor& table,
                         bool inverse) const {
    static const bool prefill_rope_qdq =
        util::get_bool_env("XLLM_DSV41_PREFILL_ROPE_QDQ", false);
    static const bool decode_rope_qdq =
        util::get_bool_env("XLLM_DSV41_DECODE_ROPE_QDQ", true);
    const bool use_fused =
        (decode_rope_qdq && input.size(0) >= 6 && input.size(0) <= 384) ||
        (prefill_rope_qdq && input.size(0) > 96 &&
         input.size(0) <= kDeepseekV41PrefillMaxRows);
    if (!use_fused || !original_fp8_activation_ ||
        input.scalar_type() != torch::kBFloat16 || input.size(-1) != 512 ||
        table.size(1) != 64 || !input.is_contiguous() ||
        !positions.is_contiguous() || !table.is_contiguous()) {
      return quantize(rope(input, positions, table, inverse));
    }
    LOG_FIRST_N(INFO, 4) << "V41_ROPE_QDQ rows=" << input.size(0)
                         << " heads=" << input.numel() / (512 * input.size(0))
                         << " inverse=" << inverse;
    return kernel::musa::deepseek_v41_rope_table_qdq(
        input, positions, table, inverse);
  }

  torch::Tensor rope(const torch::Tensor& input,
                     const torch::Tensor& positions,
                     const torch::Tensor& table,
                     bool inverse) const {
    if (input.size(0) == 0) {
      return input.clone();
    }
    const bool direct = (direct_rope_table_ && input.size(0) <= 384) ||
                        (prefill_direct_rope_table_ && input.size(0) <= kDeepseekV41PrefillMaxRows);
    if (direct && input.is_contiguous() && positions.is_contiguous() &&
        table.is_contiguous()) {
      return kernel::musa::deepseek_v41_rope_table(
          input, positions, table, inverse);
    }
    const int64_t width = table.size(1);
    const torch::Tensor rows =
        table.index_select(0, positions.to(torch::kInt64));
    const torch::Tensor cosine =
        rows.narrow(1, 0, width / 2).repeat_interleave(2, -1).contiguous();
    const torch::Tensor sine = rows.narrow(1, width / 2, width / 2)
                                   .repeat_interleave(2, -1)
                                   .contiguous();
    const int64_t start = head_dim_ - width;
    const bool sliced = prefill_sliced_rope_ && input.size(0) > 6 && start > 0;
    // The reference kernel takes FP32 input. Convert only the rotated tail
    // so the unmodified prefix stays in its original BF16 carrier.
    const torch::Tensor rotary_input =
        sliced ? input.narrow(-1, start, width) : input;
    const torch::Tensor value =
        rotary_input.to(torch::kFloat32)
            .reshape({input.size(0), -1, rotary_input.size(-1)})
            .contiguous();
    torch::Tensor output;
    CHECK(kernel::musa::deepseek_v4_partial_rope(
        value, cosine, sine, sliced ? 0 : start, width, inverse, output));
    auto rotated = output.reshape(rotary_input.sizes()).to(input.scalar_type());
    if (sliced) {
      return torch::cat({input.narrow(-1, 0, start), rotated}, /*dim=*/-1);
    }
    return rotated;
  }

  std::vector<torch::Tensor> weights_;
  std::unique_ptr<DeepseekV41Dense> packed_qkv_;
  std::unique_ptr<DeepseekV41VerifyOverlap> verify_kv_overlap_;
  DeepseekV41Dense q_a_;
  DeepseekV41Dense q_b_;
  DeepseekV41Dense kv_;
  DeepseekV41Dense o_b_;
  int64_t heads_;
  int64_t groups_;
  int64_t output_rank_;
  int64_t head_dim_ = 0;
  double epsilon_;
  bool original_fp8_activation_;
  bool direct_rope_table_ = false;
  bool prefill_direct_rope_table_ = false;
  bool prefill_sliced_rope_ = false;
  std::string prequant_directory_;
  std::vector<torch::Tensor> fp8_scales_orig_;
  torch::Tensor wo_a_mate_w_;
  torch::Tensor wo_a_mate_s_;
  bool tp8_decode_ready_ = false;
  torch::Tensor qkv_a_fp8_t_;
  torch::Tensor qkv_a_col_scale_;
  torch::Tensor qkv_a_bf16_;
  torch::Tensor q_b_tp8_bf16_;
  torch::Tensor wo_a_tp8_bf16_;
  torch::Tensor o_b_tp8_bf16_;
  bool w9v_i8_ready_ = false;
  torch::Tensor qkv_a_i8_;
  torch::Tensor qkv_a_i8_scale_;
  torch::Tensor q_b_tp8_i8_;
  torch::Tensor q_b_tp8_i8_scale_;
  torch::Tensor wo_a_tp8_i8_;
  torch::Tensor wo_a_tp8_i8_scale_;
  torch::Tensor o_b_tp8_i8_;
  torch::Tensor o_b_tp8_i8_scale_;
  bool tp8_fp8_ready_ = false;
  torch::Tensor wo_a_fp8_orig_;
  torch::Tensor qkv_a_fp8_, qkv_a_scale_;
  torch::Tensor q_b_tp8_fp8_, q_b_tp8_scale_;
  torch::Tensor wo_a_tp8_fp8_, wo_a_tp8_scale_;
  torch::Tensor o_b_tp8_fp8_, o_b_tp8_scale_;
  torch::Tensor qkv_a_m128_w_, qkv_a_m128_s_;
  torch::Tensor q_b_m128_w_, q_b_m128_s_;
  torch::Tensor wo_a_m128_w_, wo_a_m128_s_;
  torch::Tensor o_b_m128_w_, o_b_m128_s_;
  bool late128_tp8_fp8_ready_ = false;
  torch::Tensor q_b_tp8_rowfp8_t_, q_b_tp8_rowfp8_sc_;
  torch::Tensor wo_a_tp8_rowfp8_t_, wo_a_tp8_rowfp8_sc_;
  torch::Tensor o_b_tp8_rowfp8_t_, o_b_tp8_rowfp8_sc_;
  bool wo_a_grp_fp8_ready_ = false;
  std::vector<torch::Tensor> wo_a_grp_fp8_t_;
  std::vector<torch::Tensor> wo_a_grp_col_sc_;
};

}  // namespace xllm::layer
