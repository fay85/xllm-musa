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
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_attention_quant.h"
#include "core/kernels/musa/deepseek_v41/deepseek_v41_indexer_score.h"
#include "core/kernels/musa/deepseek_v41/deepseek_v41_indexer_topk.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/kernels/musa/musa_dsv4_ops_api.h"
#include "core/layers/musa/deepseek_v41/feed_forward.h"
#include "core/layers/musa/deepseek_v41/rms_norm.h"
#include "core/util/env_var.h"

namespace xllm::layer {

// Original E2M1/group32 index Q/K, replicated index heads as in the Python
// V4.1 path. A TP all-reduce here would count every head repeatedly. Unlike
// V4 QLI's INT8 path, this uses BF16 carriers after the original FP4 QDQ.
class DeepseekV41Indexer final {
 public:
  // wq_b, weights_proj; source layers additionally supply wk and k_norm.
  DeepseekV41Indexer(std::vector<torch::Tensor> weights,
                     int64_t heads,
                     int64_t head_dim,
                     double epsilon,
                     bool original_fp8_activation,
                     std::string score_aot_directory = {},
                     int64_t max_select_width = 8192)
      : weights_(check_weights(std::move(weights))),
        query_(weights_[0], original_fp8_activation),
        heads_(heads),
        head_dim_(head_dim),
        epsilon_(epsilon),
        score_aot_directory_(std::move(score_aot_directory)),
        max_select_width_(max_select_width) {
    CHECK(max_select_width_ == 8192 || max_select_width_ == 16384 ||
          max_select_width_ == 32768);
    CHECK_GT(heads_, 0);
    CHECK_GT(head_dim_, 0);
    CHECK_EQ(head_dim_ % 32, 0);
    CHECK(std::isfinite(epsilon_) && epsilon_ > 0.0);
    CHECK_EQ(weights_[0].dim(), 2);
    CHECK_EQ(weights_[0].size(0), heads_ * head_dim_);
    CHECK_EQ(weights_[1].dim(), 2);
    CHECK_EQ(weights_[1].size(0), heads_);
    if (weights_.size() == 4) {
      CHECK_EQ(weights_[2].dim(), 2);
      CHECK_EQ(weights_[2].size(0), head_dim_);
      CHECK_EQ(weights_[3].dim(), 1);
      CHECK_EQ(weights_[3].size(0), head_dim_);
    }
    // Wave 5C-OPT3: Pre-scale weights_[1] by (head_dim * heads)^(-0.5) to eliminate mul_scalar kernel!
    const double hw_scale = std::pow(static_cast<double>(head_dim_), -0.5) *
                            std::pow(static_cast<double>(heads_), -0.5);
    scaled_head_weights_ = (weights_[1].to(torch::kFloat32) * hw_scale)
                               .to(weights_[1].scalar_type())
                               .contiguous();
    if (util::get_bool_env("XLLM_DSV41_W9V_W8A16_SQMMA", false) &&
        weights_[0].scalar_type() == torch::kBFloat16 &&
        (weights_[0].size(0) % 128) == 0 && (weights_[0].size(1) % 64) == 0) {
      torch::Tensor wf = weights_[0].to(torch::kFloat32);
      idx_qb_i8_scale_ =
          (std::get<0>(wf.abs().max(/*dim=*/1)) / 127.0f).clamp_min(1.0e-12f).contiguous();
      idx_qb_i8_ =
          torch::round(wf / idx_qb_i8_scale_.unsqueeze(1))
              .clamp(-127.0f, 127.0f)
              .to(torch::kInt8)
              .contiguous();
    }
  }

  std::tuple<torch::Tensor, torch::Tensor> prepare_query(
      const torch::Tensor& hidden,
      const torch::Tensor& qr,
      const torch::Tensor& positions,
      const torch::Tensor& table) const {
    check_input(hidden, weights_[1].size(1));
    check_input(qr, weights_[0].size(1));
    CHECK_EQ(hidden.size(0), qr.size(0));
    torch::DeviceGuard guard(hidden.device());
    static const bool skip_qdq_decode =
        util::get_bool_env("XLLM_DSV41_DECODE_TP8_SKIP_QDQ", false);
    static const bool w9s_sqmma_idx_qb =
        util::get_bool_env("XLLM_DSV41_W9S_SQMMA_IDX_QB", true);
    static const int64_t w9v_idx_qb_max_m =
        util::get_int_env("XLLM_DSV41_W9V_IDX_QB_MAX_M", 0);
    const torch::Tensor query =
        (skip_qdq_decode && qr.size(0) <= 128
             ? ((w9v_idx_qb_max_m > 0 && idx_qb_i8_.defined() &&
                 qr.size(0) <= w9v_idx_qb_max_m && qr.scalar_type() == torch::kBFloat16)
                    ? kernel::musa::v13_w9v_w8a16_idx_qb(qr, idx_qb_i8_, idx_qb_i8_scale_)
                    : ((w9s_sqmma_idx_qb && qr.size(0) <= 16 && weights_[0].size(0) == 4096 &&
                        (qr.size(1) % 64) == 0)
                           ? kernel::musa::v13_w9s_sqmma_idx_qb_bf16(qr, weights_[0])
                           : torch::linear(qr, weights_[0])))
             : query_.forward(qr))
            .view({qr.size(0), heads_, head_dim_});
    static const bool w5q_idx_hw =
        util::get_bool_env("XLLM_DSV41_W5Q_FAST_IDX_HW", true);
    static const bool w6_wmma_idx_prep =
        util::get_bool_env("XLLM_DSV41_W6_WMMA_IDX_PREP", true);
    static const bool w9y_fast_idx_hw =
        util::get_bool_env("XLLM_DSV41_W9Y_FAST_IDX_HW", false);
    torch::Tensor head_weights;
    if (w9y_fast_idx_hw && hidden.size(0) > 0 && hidden.size(0) <= 32 &&
        hidden.scalar_type() == torch::kBFloat16 && (hidden.size(1) % 8) == 0) {
      head_weights = kernel::musa::v13_w9y_idx_hw_gemm_bf16(hidden, scaled_head_weights_);
    } else if (w5q_idx_hw && hidden.size(0) > 0 && hidden.size(0) <= 8 &&
        hidden.scalar_type() == torch::kBFloat16 && (hidden.size(1) % 8) == 0) {
      head_weights = kernel::musa::v13_w5p_bf16_gemv_f32(hidden, scaled_head_weights_);
    } else if (w6_wmma_idx_prep && hidden.size(0) > 6 &&
               hidden.size(0) <= (util::get_bool_env("XLLM_DSV41_W7A_UNLOCK_M96", false) ? 128 : 32) &&
               hidden.scalar_type() == torch::kBFloat16 &&
               (hidden.size(1) % 32) == 0 && (scaled_head_weights_.size(0) % 16) == 0) {
      head_weights = kernel::musa::v13_w5u_wmma_bf16_gemm(hidden, scaled_head_weights_, 4);
    } else {
      head_weights = torch::linear(hidden, scaled_head_weights_);
    }
    return {rope_quantize(query, positions, table), head_weights};
  }

  torch::Tensor prepare_key(const torch::Tensor& latent,
                            const torch::Tensor& positions,
                            const torch::Tensor& table) const {
    CHECK_EQ(weights_.size(), 4) << "Reindex layer does not own index K";
    check_input(latent, weights_[2].size(1));
    torch::DeviceGuard guard(latent.device());
    static const bool w5s_idx_key =
        util::get_bool_env("XLLM_DSV41_W5S_FAST_IDX_KEY", true);
    static const bool w5p_gemv =
        util::get_bool_env("XLLM_DSV41_W5P_FAST_GEMV", false);
    static const bool w6_wmma_idx_key =
        util::get_bool_env("XLLM_DSV41_W6_WMMA_IDX_PREP", true);
    torch::Tensor projected;
    if ((w5s_idx_key || w5p_gemv) && latent.size(0) > 0 && latent.size(0) <= 8 &&
        latent.scalar_type() == torch::kBFloat16 && (latent.size(1) % 8) == 0) {
      projected = kernel::musa::v13_w5p_bf16_gemv_f32(latent, weights_[2]);
    } else if (w6_wmma_idx_key && latent.size(0) > 6 &&
               latent.size(0) <= (util::get_bool_env("XLLM_DSV41_W7A_UNLOCK_M96", false) ? 128 : 32) &&
               latent.scalar_type() == torch::kBFloat16 &&
               (latent.size(1) % 32) == 0 && (weights_[2].size(0) % 16) == 0) {
      projected = kernel::musa::v13_w5u_wmma_bf16_gemm(latent, weights_[2], 4);
    } else {
      projected = torch::linear(latent, weights_[2]);
    }
    const torch::Tensor normalized =
        deepseek_v41_rms_norm(projected, weights_[3], epsilon_);
    return rope_quantize(normalized, positions, table);
  }

  bool has_key_weights() const { return weights_.size() == 4; }
  const torch::Tensor& wk_weight() const { return weights_[2]; }
  const torch::Tensor& k_norm_weight() const { return weights_[3]; }
  double epsilon() const { return epsilon_; }

  bool has_score_aot() const { return !score_aot_directory_.empty(); }

  static bool has_prefill_mate_indexer_so() {
    static const bool has_so = []() {
      const char* p = std::getenv("XLLM_DSV41_PREFILL_MATE_FP8_INDEXER_SO");
      return p != nullptr && p[0] != '\0';
    }();
    return has_so;
  }

  bool has_decode_fast_indexer() const {
    static const bool sqmma_dec =
        util::get_bool_env("XLLM_DSV41_W8K_SQMMA_IDX_DECODE", false);
    static const bool wmma_dec =
        util::get_bool_env("XLLM_DSV41_W6F_PAGED_WMMA_INDEXER_BATCHED", false);
    return !score_aot_directory_.empty() || sqmma_dec || wmma_dec;
  }

  torch::Tensor score_batched(const torch::Tensor& query,
                              const std::vector<torch::Tensor>& keys_views,
                              const torch::Tensor& head_weights,
                              const torch::Tensor& positions,
                              int64_t committed,
                              int64_t ratio,
                              const torch::Tensor& visible_prepared = {}) const {
    if (!score_aot_directory_.empty()) {
      return kernel::musa::deepseek_v41_indexer_score_batched(
          query,
          keys_views,
          head_weights,
          positions,
          committed,
          ratio,
          score_aot_directory_,
          visible_prepared);
    }
    const int64_t num_reqs = static_cast<int64_t>(keys_views.size());
    CHECK_GE(num_reqs, 1);
    CHECK_EQ(query.size(0) % num_reqs, 0);
    const int64_t per_req_q = query.size(0) / num_reqs;
    std::vector<torch::Tensor> parts;
    parts.reserve(num_reqs);
    for (int64_t r = 0; r < num_reqs; ++r) {
      const torch::Tensor vis_r =
          visible_prepared.defined()
              ? visible_prepared.narrow(0, r * per_req_q, per_req_q)
              : torch::Tensor{};
      parts.emplace_back(score(query.narrow(0, r * per_req_q, per_req_q),
                               keys_views[r],
                               head_weights.narrow(0, r * per_req_q, per_req_q),
                               positions.narrow(0, r * per_req_q, per_req_q),
                               committed,
                               ratio,
                               vis_r));
    }
    return torch::cat(parts, 0);
  }

  torch::Tensor score(const torch::Tensor& query,
                      const torch::Tensor& keys,
                      const torch::Tensor& head_weights,
                      const torch::Tensor& positions,
                      int64_t committed,
                      int64_t ratio,
                      const torch::Tensor& visible_prepared = {}) const {
    CHECK(query.defined() && keys.defined() && head_weights.defined());
    CHECK_EQ(query.device(), weights_[0].device());
    CHECK_EQ(keys.device(), query.device());
    CHECK_EQ(head_weights.device(), query.device());
    CHECK_EQ(query.scalar_type(), torch::kBFloat16);
    CHECK_EQ(keys.scalar_type(), torch::kBFloat16);
    CHECK_EQ(head_weights.scalar_type(), torch::kBFloat16);
    CHECK_EQ(query.dim(), 3);
    CHECK_EQ(query.size(1), heads_);
    CHECK_EQ(query.size(2), head_dim_);
    CHECK_EQ(keys.dim(), 2);
    CHECK_EQ(keys.size(1), head_dim_);
    CHECK_EQ(head_weights.sizes(), torch::IntArrayRef({query.size(0), heads_}));
    check_positions(positions, query.size(0));
    CHECK_GE(committed, 0);
    CHECK_LE(committed, keys.size(0));
    CHECK(ratio == 1 || ratio == 2);
    torch::DeviceGuard guard(query.device());
    static const int64_t w6f_mate_min_q =
        util::get_int_env("XLLM_DSV41_W6F_MATE_INDEXER_MIN_Q", 16);
    if (!score_aot_directory_.empty() ||
        (has_prefill_mate_indexer_so() && query.size(0) >= w6f_mate_min_q)) {
      return kernel::musa::deepseek_v41_indexer_score(query,
                                                      keys,
                                                      head_weights,
                                                      positions,
                                                      committed,
                                                      ratio,
                                                      score_aot_directory_,
                                                      visible_prepared);
    }
    const int64_t num_queries = query.size(0);
    const int64_t width = keys.size(0);
    torch::Tensor result =
        torch::full({num_queries, width},
                    -std::numeric_limits<float>::infinity(),
                    positions.options().dtype(torch::kFloat32));
    if (num_queries == 0 || committed == 0) {
      return result;
    }
    // Slice only committed rows so unallocated tail pages (which can hold NaN)
    // never enter arithmetic and remain -inf in result.
    const torch::Tensor active_keys = keys.narrow(0, 0, committed);
    const torch::Tensor rows =
        torch::arange(committed, positions.options().dtype(torch::kInt64));
    const torch::Tensor visible = torch::floor_divide(positions + 1, ratio);
    // Bound temporary [chunk, heads_, committed] BF16 scratch to <= 64 MiB so
    // long-context prefills without the AOT scorer never OOM (e.g. S=4096,
    // H=32, T=16384 would otherwise allocate 3 x 4.00 GiB = 12 GiB).
    constexpr int64_t kMaxScratchBytes = 64LL * 1024 * 1024;
    const int64_t bytes_per_row =
        std::max<int64_t>(1, heads_ * committed * 2);
    const int64_t chunk_rows =
        std::clamp<int64_t>(kMaxScratchBytes / bytes_per_row, 1, 256);
    for (int64_t start = 0; start < num_queries; start += chunk_rows) {
      const int64_t count = std::min(chunk_rows, num_queries - start);
      const torch::Tensor q_chunk = query.narrow(0, start, count);
      const torch::Tensor hw_chunk = head_weights.narrow(0, start, count);
      // The official inference and delivery scorer round the dot, weighted
      // product, and head reduction to BF16 separately. Continuous FP32 math
      // here changes ties near the top-k boundary even with FP4 Q/K carriers.
      torch::Tensor dots = torch::einsum("shd,td->sht", {q_chunk, active_keys});
      dots.relu_();
      dots.mul_(hw_chunk.unsqueeze(-1));
      torch::Tensor chunk_result = dots.sum(1).to(torch::kFloat32);
      const torch::Tensor chunk_visible = visible.narrow(0, start, count);
      chunk_result.masked_fill_(rows.ge(chunk_visible.unsqueeze(-1)),
                                -std::numeric_limits<float>::infinity());
      result.narrow(0, start, count)
          .narrow(1, 0, committed)
          .copy_(chunk_result);
    }
    return result;
  }

  // Finite-score short-context specialization. Call only when ALL compressed
  // rows fit in top-k and ALL blocks fit in the candidate budget. This omits
  // scoring, never cache publication. Non-finite valid model activations are
  // outside this optimization's numerical contract; padding is still masked.
  static std::tuple<torch::Tensor, torch::Tensor> select_all_visible(
      const torch::Tensor& visible,
      int64_t width,
      int64_t block_size,
      const std::optional<torch::Tensor>& candidates) {
    CHECK(visible.defined());
    CHECK_EQ(visible.dim(), 1);
    CHECK_EQ(visible.scalar_type(), torch::kInt64);
    CHECK(visible.device().type() == torch::kPrivateUse1);
    CHECK_GE(width, 0);
    CHECK_GT(block_size, 0);
    torch::DeviceGuard guard(visible.device());
    const torch::Tensor columns =
        torch::arange(width, visible.options()).unsqueeze(0);
    torch::Tensor valid = columns.lt(visible.unsqueeze(-1));
    if (candidates.has_value()) {
      CHECK_EQ(candidates->device(), visible.device());
      CHECK_EQ(candidates->scalar_type(), torch::kBool);
      CHECK_EQ(candidates->sizes(),
               torch::IntArrayRef({visible.size(0), width}));
      valid = valid.logical_and(*candidates);
    }
    const torch::Tensor indices =
        torch::where(valid, columns, -1).to(torch::kInt32);
    const torch::Tensor candidate_limit =
        torch::floor_divide(visible + block_size - 1, block_size) * block_size;
    const torch::Tensor pool = columns.lt(candidate_limit.unsqueeze(-1));
    return {indices, pool};
  }

  // Returns zero-based compressed row IDs. The paged attention component
  // applies its own window offset. Stable ties preserve chunk invariance.
  torch::Tensor select(const torch::Tensor& scores,
                       const torch::Tensor& visible_in,
                       int64_t topk,
                       const std::optional<torch::Tensor>& candidates,
                       int64_t pos_ratio = 0,
                       bool bf16_scores_guaranteed = false) const {
    check_scores(scores, visible_in);
    CHECK_GT(topk, 0);
    torch::DeviceGuard guard(scores.device());
    static const bool enable_native_radix_topk =
        util::get_bool_env("XLLM_DSV41_NATIVE_RADIX_TOPK", true);
    if (enable_native_radix_topk && scores.size(1) > 0 && topk <= 1024) {
      LOG_FIRST_N(INFO, 2) << "V41_NATIVE_RADIX_TOPK queries=" << scores.size(0)
                           << " width=" << scores.size(1) << " topk=" << topk
                           << " has_cand=" << candidates.has_value();
      return kernel::musa::deepseek_v41_indexer_select_native(
          scores, visible_in, topk, candidates, pos_ratio, bf16_scores_guaranteed);
    }
    const torch::Tensor visible =
        pos_ratio > 0 ? torch::floor_divide(visible_in + 1, pos_ratio) : visible_in;
    if (!score_aot_directory_.empty() && scores.size(1) > 0 &&
        scores.size(1) <= max_select_width_) {
      return kernel::musa::deepseek_v41_indexer_select(
          scores, visible, topk, candidates, score_aot_directory_);
    }
    torch::Tensor masked = scores;
    if (candidates.has_value()) {
      CHECK(candidates->defined());
      CHECK_EQ(candidates->device(), scores.device());
      CHECK_EQ(candidates->scalar_type(), torch::kBool);
      CHECK_EQ(candidates->sizes(), scores.sizes());
      masked = scores.masked_fill(candidates->logical_not(),
                                  -std::numeric_limits<float>::infinity());
    }
    // TorchMUSA stable argsort can order +0 ahead of an earlier -0. Numeric
    // ties must preserve the original index, matching CPU and the fused radix
    // implementation; canonicalize only signed zeros before sorting.
    masked = torch::where(masked.eq(0), 0, masked);
    const int64_t count = std::min(topk, scores.size(1));
    const torch::Tensor ordered =
        torch::argsort(masked, /*stable=*/true, /*dim=*/-1, /*descending=*/true)
            .narrow(-1, 0, count);
    if (scores.size(0) > 1 && scores.size(0) <= 8 &&
        scores.size(1) > max_select_width_ && scores.size(1) <= 65536 &&
        count == 512 &&
        util::get_bool_env("XLLM_DSV41_VERIFY_FUSED_INDEX_FILTER", false)) {
      LOG_FIRST_N(INFO, 1) << "Native V4.1 fuses verify indexer selection "
                              "filter: queries="
                           << scores.size(0) << ", columns=" << scores.size(1);
      return kernel::musa::deepseek_v41_indexer_filter_selected(
          masked, ordered, visible);
    }
    const torch::Tensor indices = std::get<0>(ordered.sort(-1));
    const torch::Tensor selected = masked.gather(-1, indices);
    // TorchMUSA's composite isfinite materializes a host scalar in MulTensor,
    // which is forbidden during Graph capture. Comparisons retain the same
    // finite/NaN/Inf contract without that host-to-device copy.
    const torch::Tensor finite =
        selected.gt(-std::numeric_limits<float>::infinity())
            .logical_and(selected.lt(std::numeric_limits<float>::infinity()));
    const torch::Tensor valid =
        indices.lt(visible.unsqueeze(-1)).logical_and(finite);
    return torch::where(valid, indices, -1).to(torch::kInt32);
  }

  torch::Tensor candidates(const torch::Tensor& scores,
                           const torch::Tensor& visible_in,
                           int64_t topk_blocks,
                           int64_t block_size,
                           int64_t pos_ratio = 0) const {
    check_scores(scores, visible_in);
    CHECK_GT(topk_blocks, 0);
    CHECK_GT(block_size, 0);
    torch::DeviceGuard guard(scores.device());
    const int64_t width = scores.size(1);
    if (width == 0) {
      return torch::empty_like(scores, scores.options().dtype(torch::kBool));
    }
    static const bool enable_native_candidates =
        util::get_bool_env("XLLM_DSV41_NATIVE_CANDIDATES", true);
    if (enable_native_candidates &&
        (width + block_size - 1) / block_size <= 6144) {
      LOG_FIRST_N(INFO, 2) << "V41_NATIVE_CANDIDATES queries=" << scores.size(0)
                           << " width=" << width
                           << " topk_blocks=" << topk_blocks
                           << " block_size=" << block_size;
      return kernel::musa::deepseek_v41_indexer_candidates_native(
          scores, visible_in, topk_blocks, block_size, pos_ratio);
    }
    const torch::Tensor visible =
        pos_ratio > 0 ? torch::floor_divide(visible_in + 1, pos_ratio) : visible_in;
    const int64_t padding = (block_size - width % block_size) % block_size;
    const torch::Tensor padded =
        torch::cat({scores,
                    torch::full({scores.size(0), padding},
                                -std::numeric_limits<float>::infinity(),
                                scores.options())},
                   -1);
    const torch::Tensor grouped = padded.view({scores.size(0), -1, block_size});
    torch::Tensor blocks = grouped.amax(-1);
    // This TorchMUSA reduction returns lowest-finite for all -inf input.
    // Restore unreachable-block semantics before selecting candidates.
    blocks = torch::where(
        grouped.ne(-std::numeric_limits<float>::infinity()).any(-1),
        blocks,
        -std::numeric_limits<float>::infinity());
    const torch::Tensor latest = torch::floor_divide(visible - 1, block_size);
    const torch::Tensor block_ids =
        torch::arange(blocks.size(1), visible.options().dtype(torch::kInt64));
    blocks.masked_fill_(block_ids.eq(latest.unsqueeze(-1)),
                        std::numeric_limits<float>::infinity());
    const int64_t count = std::min(topk_blocks, blocks.size(1));
    if (scores.size(0) > 6 && count == blocks.size(1) &&
        util::get_bool_env("XLLM_DSV41_PREFILL_INDEXER_ALL_BLOCKS", true)) {
      LOG_FIRST_N(INFO, 2) << "V41_PREFILL_INDEXER_ALL_BLOCKS rows="
                           << scores.size(0) << " blocks=" << count;
      return blocks.gt(-std::numeric_limits<float>::infinity())
          .unsqueeze(-1)
          .expand({scores.size(0), blocks.size(1), block_size})
          .reshape({scores.size(0), -1})
          .narrow(-1, 0, width);
    }
    const torch::Tensor indices =
        torch::argsort(blocks, /*stable=*/true, /*dim=*/-1, /*descending=*/true)
            .narrow(-1, 0, count);
    const torch::Tensor values = blocks.gather(-1, indices);
    const torch::Tensor keep =
        torch::zeros_like(blocks, blocks.options().dtype(torch::kBool))
            .scatter_(-1,
                      indices,
                      values.gt(-std::numeric_limits<float>::infinity()));
    return keep.unsqueeze(-1)
        .expand({scores.size(0), blocks.size(1), block_size})
        .reshape({scores.size(0), -1})
        .narrow(-1, 0, width);
  }

 private:
  static std::vector<torch::Tensor> check_weights(
      std::vector<torch::Tensor> weights) {
    CHECK(weights.size() == 2 || weights.size() == 4);
    for (const torch::Tensor& weight : weights) {
      CHECK(weight.defined());
      CHECK(weight.device().type() == torch::kPrivateUse1);
      CHECK_EQ(weight.device(), weights[0].device());
      CHECK_EQ(weight.scalar_type(), torch::kBFloat16);
    }
    return weights;
  }

  void check_input(const torch::Tensor& input, int64_t width) const {
    CHECK(input.defined());
    CHECK_EQ(input.device(), weights_[0].device());
    CHECK_EQ(input.scalar_type(), torch::kBFloat16);
    CHECK_EQ(input.dim(), 2);
    CHECK_EQ(input.size(1), width);
  }

  void check_positions(const torch::Tensor& positions, int64_t rows) const {
    CHECK(positions.defined());
    CHECK_EQ(positions.device(), weights_[0].device());
    CHECK_EQ(positions.dim(), 1);
    CHECK_EQ(positions.size(0), rows);
    CHECK(positions.scalar_type() == torch::kInt32 ||
          positions.scalar_type() == torch::kInt64);
  }

  void check_scores(const torch::Tensor& scores,
                    const torch::Tensor& visible) const {
    CHECK(scores.defined());
    CHECK_EQ(scores.device(), weights_[0].device());
    CHECK_EQ(scores.scalar_type(), torch::kFloat32);
    CHECK_EQ(scores.dim(), 2);
    check_positions(visible, scores.size(0));
  }

  torch::Tensor rope_quantize(const torch::Tensor& input,
                              const torch::Tensor& positions,
                              const torch::Tensor& table) const {
    check_positions(positions, input.size(0));
    return kernel::musa::deepseek_v41_rope_fp4_quant(input.contiguous(),
                                                     positions,
                                                     table,
                                                     /*group_size=*/32,
                                                     /*e4m3_scale=*/false);
  }

  std::vector<torch::Tensor> weights_;
  DeepseekV41Dense query_;
  int64_t heads_;
  int64_t head_dim_;
  double epsilon_;
  std::string score_aot_directory_;
  int64_t max_select_width_ = 8192;
  torch::Tensor scaled_head_weights_;
  torch::Tensor idx_qb_i8_;
  torch::Tensor idx_qb_i8_scale_;
};

}  // namespace xllm::layer
