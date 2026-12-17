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
#include <musa_runtime.h>
#include <torch/torch.h>
#include <torch/utils.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_mhc_prenorm.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/kernels/musa/musa_dsv4_ops_api.h"
#include "core/layers/musa/deepseek_v41/prefill_tail.h"
#include "core/layers/musa/deepseek_v41/profile_range.h"
#include "core/util/env_var.h"

namespace xllm::layer {

// Native V4.1 sublayer preparation. The decoder owns checkpoint parameters;
// this object retains their Tensor handles. A current sublayer's pre is
// returned for the NEXT sublayer; collapse always consumes carried_pre.
class DeepseekV41HyperConnection final {
 public:
  DeepseekV41HyperConnection(torch::Tensor fn,
                             torch::Tensor scale,
                             torch::Tensor base,
                             int64_t iterations,
                             double norm_eps,
                             double eps,
                             std::string mate_prenorm_directory = {},
                             bool decode_fused_prenorm_reduce = false,
                             std::string dot_sinkhorn_directory = {},
                             bool prefill_fused_prenorm_reduce = false)
      : fn_(std::move(fn)),
        scale_(std::move(scale)),
        base_(std::move(base)),
        iterations_(iterations),
        norm_eps_(norm_eps),
        eps_(eps),
        mate_prenorm_directory_(std::move(mate_prenorm_directory)),
        decode_fused_prenorm_reduce_(decode_fused_prenorm_reduce),
        dot_sinkhorn_directory_(std::move(dot_sinkhorn_directory)),
        prefill_fused_prenorm_reduce_(prefill_fused_prenorm_reduce) {
    CHECK(fn_.defined() && scale_.defined() && base_.defined());
    CHECK(fn_.device().type() == torch::kPrivateUse1);
    CHECK_EQ(fn_.scalar_type(), torch::kFloat32);
    CHECK_EQ(scale_.scalar_type(), torch::kFloat32);
    CHECK_EQ(base_.scalar_type(), torch::kFloat32);
    CHECK_EQ(fn_.device(), scale_.device());
    CHECK_EQ(fn_.device(), base_.device());
    CHECK_EQ(fn_.dim(), 2);
    CHECK_EQ(fn_.size(0), 24);
    CHECK_GT(fn_.size(1), 0);
    CHECK_EQ(fn_.size(1) % 4, 0);
    CHECK_EQ(scale_.dim(), 1);
    CHECK_EQ(scale_.numel(), 3);
    CHECK_EQ(base_.dim(), 1);
    CHECK_EQ(base_.numel(), 24);
    CHECK(fn_.is_contiguous() && scale_.is_contiguous() &&
          base_.is_contiguous());
    CHECK_GE(iterations_, 1);
    CHECK_LE(iterations_, 1000);
    CHECK(std::isfinite(norm_eps_) && norm_eps_ > 0.0);
    CHECK(std::isfinite(eps_) && eps_ > 0.0 && eps_ < 1.0);
    if (!dot_sinkhorn_directory_.empty()) {
      CHECK_EQ(fn_.size(1), 20480);
      CHECK_EQ(iterations_, 20);
      // ModelArgs and the device constants use FP32 epsilon values.
      CHECK_EQ(static_cast<float>(norm_eps_), 1e-20f);
      CHECK_EQ(static_cast<float>(eps_), 1e-6f);
    }
    fn_bf16_ = fn_.to(torch::kBFloat16).contiguous();
    fn_bf16_pad32_ = torch::cat(
        {fn_bf16_, torch::zeros({8, fn_bf16_.size(1)}, fn_bf16_.options())}, 0).contiguous();
  }

  // Wave 5E-2: Independently controllable fast mHC metadata + fused pre/mid/post+norm!
  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
  prepare_meta_decode(const torch::Tensor& residual, bool overlapped = false) const {
    const torch::Tensor packed = residual.contiguous();
    static const bool w5v_wmma_mhc =
        util::get_bool_env("XLLM_DSV41_W5V_WMMA_MHC_META", false);
    static const int64_t w5v_wmma_mhc_splits =
        util::get_int_env("XLLM_DSV41_W5V_WMMA_MHC_SPLITS", 64);
    static const int64_t w5v_wmma_mhc_max =
        std::max<int64_t>(
            util::get_int_env("XLLM_DSV41_W5V_WMMA_MHC_MAX_ROWS", 96),
            util::get_bool_env("XLLM_DSV41_MK_PF_FAST_MHC_V2", true) ? 512 : 96);
    if (w5v_wmma_mhc && fn_bf16_pad32_.defined() &&
        packed.scalar_type() == torch::kBFloat16 &&
        packed.size(0) >= 1 && packed.size(0) <= w5v_wmma_mhc_max &&
        (fn_bf16_pad32_.size(1) % 32) == 0) {
      LOG_FIRST_N(INFO, 2) << "V41_W5V_WMMA_MHC_META_ACTIVE rows=" << packed.size(0)
                           << " splits=" << w5v_wmma_mhc_splits;
      return kernel::musa::v13_w5v_wmma_mhc_prenorm_meta(
          packed.flatten(1), fn_bf16_pad32_, scale_, base_,
          norm_eps_, iterations_, eps_, w5v_wmma_mhc_splits);
    }
    static const bool w5r_adaptive_mhc =
        util::get_bool_env("XLLM_DSV41_W5R_ADAPTIVE_MHC_META", false);
    static const int64_t w5r_ov_splits = []() {
      const char* e = std::getenv("XLLM_DSV41_W5R_OV_MHC_SPLITS");
      return (e && e[0]) ? std::stoll(e) : int64_t{12};
    }();
    static const bool w5q_fast_mhc =
        util::get_bool_env("XLLM_DSV41_W5Q_FAST_MHC_META", false);
    if ((w5r_adaptive_mhc || w5q_fast_mhc) && fn_bf16_.defined() &&
        packed.scalar_type() == torch::kBFloat16 &&
        packed.size(0) >= 1 && packed.size(0) <= 8 &&
        (fn_bf16_.size(1) % 8) == 0) {
      const int64_t mps = [&]() {
        int32_t dev = static_cast<int32_t>(packed.device().index());
        if (dev < 0) {
          int cur = 0;
          if (musaGetDevice(&cur) == musaSuccess && cur >= 0) dev = cur;
          else return int64_t{60};
        }
        static thread_local int32_t cached_dev = -1;
        static thread_local int64_t cached_mps = 60;
        if (cached_dev != dev) {
          int v = 60;
          if (musaDeviceGetAttribute(&v, musaDevAttrMultiProcessorCount, dev) ==
                  musaSuccess &&
              v > 0) {
            cached_mps = v;
          }
          cached_dev = dev;
        }
        return cached_mps;
      }();
      const int64_t sp = (w5r_adaptive_mhc && overlapped) ? w5r_ov_splits : mps;
      if (sp > 0) {
        LOG_FIRST_N(INFO, 2) << "V41_W5R_ADAPTIVE_MHC_META_ACTIVE rows=" << packed.size(0)
                             << " overlapped=" << overlapped << " splits=" << sp;
        return kernel::musa::v13_w5q_mhc_prenorm_meta_bf16(
            packed.flatten(1), fn_bf16_, scale_, base_,
            norm_eps_, iterations_, eps_, sp);
      }
    }
    static const bool use_v13_meta_small =
        util::get_bool_env("XLLM_DSV41_MHC_DECODE_USE_V13_META", true);
    if (!use_v13_meta_small && !dot_sinkhorn_directory_.empty() &&
        packed.size(0) >= 1 && packed.size(0) <= 8) {
      auto [mixes, next_pre, post, comb] =
          kernel::musa::deepseek_v41_mhc_dot_sinkhorn(
              packed.flatten(1), fn_, scale_, base_, dot_sinkhorn_directory_);
      return {std::move(next_pre), std::move(post), std::move(comb)};
    }
    static const bool mk_bf16_mhc_m64 =
        util::get_bool_env("XLLM_DSV41_MHC_PREFILL_BF16_GEMM", true);
    if ((mate_prenorm_directory_.empty() || (mk_bf16_mhc_m64 && packed.size(0) >= 64)) &&
        fn_bf16_.defined() && packed.scalar_type() == torch::kBFloat16) {
      const torch::Tensor flat = packed.flatten(1);
      const torch::Tensor raw_bf16 = torch::linear(flat, fn_bf16_);
      return kernel::musa::v13_mhc_bf16_rms_meta(
          flat, raw_bf16, scale_, base_, norm_eps_, iterations_, eps_);
    }
    return kernel::musa::v13_mhc_prenorm_meta(
        packed.flatten(1), fn_, scale_, base_, mate_prenorm_directory_,
        norm_eps_, iterations_, eps_);
  }

  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
  prepare_and_norm_decode(const torch::Tensor& residual,
                          const torch::Tensor& carried_pre,
                          const torch::Tensor& norm_weight,
                          double rms_eps) const {
    const torch::Tensor packed = residual.contiguous();
    auto [next_pre, post, comb] = prepare_meta_decode(packed);
    static const bool fuse_pre =
        util::get_bool_env("XLLM_DSV41_MHC_FUSE_PRE_NORM", true);
    torch::Tensor normalized;
    if (fuse_pre) {
      normalized = kernel::musa::v13_mhc_pre_combine_rmsnorm(
          packed, carried_pre, norm_weight, rms_eps);
    } else {
      torch::Tensor inp = kernel::musa::deepseek_v4_hc_pre_combine(
          packed, carried_pre.contiguous());
      normalized = torch::empty_like(inp);
      kernel::musa::rms_norm(normalized, inp, norm_weight, rms_eps);
    }
    return {std::move(normalized), std::move(next_pre), std::move(post), std::move(comb)};
  }

  bool can_fused_decode_mhc(int64_t rows) const {
    static const bool enabled = util::get_bool_env("XLLM_DSV41_DECODE_MHC_FAST_FUSE", true);
    static const int64_t w7f_pf_mhc_max_r =
        util::get_bool_env("XLLM_DSV41_PREFILL_MHC_FAST_FUSE", false) ? 1024 : 128;
    static const bool w5v_wmma_mhc =
        util::get_bool_env("XLLM_DSV41_W5V_WMMA_MHC_META", false);
    static const int64_t w5v_wmma_mhc_max =
        util::get_int_env("XLLM_DSV41_W5V_WMMA_MHC_MAX_ROWS", 96);
    const bool has_inrepo_meta =
        (w5v_wmma_mhc && fn_bf16_pad32_.defined() && rows <= w5v_wmma_mhc_max) ||
        fn_bf16_.defined();
    return enabled && (!mate_prenorm_directory_.empty() || has_inrepo_meta) &&
           rows > 0 && rows <= w7f_pf_mhc_max_r;
  }

  // Wave 5F-5: Accessors for 1-kernel fused post+pre+norm+meta+Sinkhorn!
  const torch::Tensor& fn_fp32() const { return fn_; }
  const torch::Tensor& fn_bf16() const { return fn_bf16_; }
  const torch::Tensor& scale() const { return scale_; }
  const torch::Tensor& base() const { return base_; }
  int64_t sinkhorn_iters() const { return iterations_; }
  double norm_eps() const { return norm_eps_; }
  double sinkhorn_eps() const { return eps_; }

  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
  prepare(const torch::Tensor& residual,
          const torch::Tensor& carried_pre) const {
    const DeepseekV41ProfileRange range("V41/mHC/prepare");
    check_residual(residual);
    CHECK(carried_pre.defined());
    CHECK_EQ(carried_pre.device(), residual.device());
    CHECK_EQ(carried_pre.scalar_type(), torch::kFloat32);
    CHECK_EQ(carried_pre.dim(), 2);
    CHECK_EQ(carried_pre.size(0), residual.size(0));
    CHECK_EQ(carried_pre.size(1), 4);
    torch::DeviceGuard guard(residual.device());
    const torch::Tensor packed = residual.contiguous();
    if (!dot_sinkhorn_directory_.empty() && packed.size(0) >= 1 &&
        packed.size(0) <= 8) {
      const DeepseekV41ProfileRange dot_range("V41/mHC/dot_sinkhorn");
      auto [mixes, next_pre, post, comb] =
          kernel::musa::deepseek_v41_mhc_dot_sinkhorn(
              packed.flatten(1), fn_, scale_, base_, dot_sinkhorn_directory_);
      // V4.1 collapses with the PREVIOUS sublayer's pre, even though the
      // fused SG operator also produces this sublayer's next_pre.
      torch::Tensor input = kernel::musa::deepseek_v4_hc_pre_combine(
          packed, carried_pre.contiguous());
      return {input, next_pre, post, comb};
    }
    {
      const int64_t rows = packed.size(0);
      static const bool w5v_wmma_mhc =
          util::get_bool_env("XLLM_DSV41_W5V_WMMA_MHC_META", false);
      static const int64_t w5v_wmma_mhc_splits =
          util::get_int_env("XLLM_DSV41_W5V_WMMA_MHC_SPLITS", 64);
      static const int64_t w5v_wmma_mhc_max =
          std::max<int64_t>(util::get_int_env("XLLM_DSV41_W5V_WMMA_MHC_MAX_ROWS", 32),
                            util::get_bool_env("XLLM_DSV41_MK_LATE_PREFILL_GRAPH", true) ? 128 : 32);
      if (mate_prenorm_directory_.empty() && w5v_wmma_mhc &&
          fn_bf16_pad32_.defined() && packed.scalar_type() == torch::kBFloat16 &&
          rows >= 1 && rows <= w5v_wmma_mhc_max &&
          (fn_bf16_pad32_.size(1) % 32) == 0) {
        auto [next_pre, post, comb] = kernel::musa::v13_w5v_wmma_mhc_prenorm_meta(
            packed.flatten(1), fn_bf16_pad32_, scale_, base_,
            norm_eps_, iterations_, eps_, w5v_wmma_mhc_splits);
        torch::Tensor input = kernel::musa::deepseek_v4_hc_pre_combine(
            packed, carried_pre.contiguous());
        return {input, next_pre, post, comb};
      }
      static const bool use_bf16_mhc_prefill =
          util::get_bool_env("XLLM_DSV41_MHC_PREFILL_BF16_GEMM", false);
      const int64_t bf16_min_rows = mate_prenorm_directory_.empty() ? 1 : 512;
      if (use_bf16_mhc_prefill && rows >= bf16_min_rows && rows <= 4096 &&
          fn_bf16_.defined() && packed.scalar_type() == torch::kBFloat16) {
        const torch::Tensor flat = packed.flatten(1);
        const torch::Tensor raw_bf16 = torch::linear(flat, fn_bf16_);
        auto [next_pre, post, comb] = kernel::musa::v13_mhc_bf16_rms_meta(
            flat, raw_bf16, scale_, base_, norm_eps_, iterations_, eps_);
        torch::Tensor input = kernel::musa::deepseek_v4_hc_pre_combine(
            packed, carried_pre.contiguous());
        LOG_FIRST_N(INFO, 2)
            << "V41_P7_MHC_PREFILL_BF16_ACTIVE rows=" << rows;
        return {input, next_pre, post, comb};
      }
    }
    torch::Tensor mixes;
    if (!mate_prenorm_directory_.empty()) {
      // The operator is validated for multiple rows, but keep that policy
      // separately selectable from the accepted single-token fast path.
      static const bool small_batch_fusion =
          util::get_bool_env("XLLM_DSV41_MHC_SMALL_BATCH_FUSION", false);
      const int64_t rows = packed.size(0);
      static const bool use_v13_mhc_meta =
          util::get_bool_env("XLLM_DSV41_V13_MHC_META", true);
      if (use_v13_mhc_meta && rows >= 1 && rows <= 4096) {
        auto [next_pre, post, comb] = kernel::musa::v13_mhc_prenorm_meta(
            packed.flatten(1), fn_, scale_, base_, mate_prenorm_directory_,
            norm_eps_, iterations_, eps_);
        torch::Tensor input = kernel::musa::deepseek_v4_hc_pre_combine(
            packed, carried_pre.contiguous());
        return {input, next_pre, post, comb};
      }
      const bool fuse_rows =
          rows == 1 || (small_batch_fusion && rows > 1 && rows <= 384);
      if (rows > kDeepseekV41PrefillTileRows) {
        CHECK_LE(rows, kDeepseekV41PrefillMaxRows);
        const torch::Tensor flat = packed.flatten(1);
        const auto prenorm_call = [&](const torch::Tensor& x) {
          return prefill_fused_prenorm_reduce_ && x.size(0) > 8
                     ? kernel::musa::deepseek_v41_mhc_prenorm_fused(
                           x, fn_, mate_prenorm_directory_, norm_eps_)
                     : kernel::musa::deepseek_v41_mhc_prenorm(
                           x, fn_, mate_prenorm_directory_, norm_eps_);
        };
        // Round 21: one MATE prenorm GEMM per prepare instead of
        // ceil(rows / 512) tiles. The library accepts rows far past the old
        // 512-row tile cap (probe scripts/41_round21_mhc_rowprobe.py:
        // bit-exact vs 512-row slices at 1024/2048 rows, TF32 rel 3.7e-4
        // unchanged) and scales sub-linearly (idle S5000: four 512-row
        // calls cost 4 x 26.5us vs one 2048-row call at 59.1us; a 512-row
        // split-K launch is only ~128 CTAs, so the ramp dominates).
        static const bool big_tile_prenorm =
            util::get_bool_env("XLLM_DSV41_MHC_PRENORM_BIG_TILE", true);
        if (big_tile_prenorm && rows <= 4096) {
          mixes = prenorm_call(flat);
        } else {
          std::vector<torch::Tensor> normalized;
          deepseek_v41_for_each_prefill_tile(
              rows, [&](int64_t start, int64_t count) {
                normalized.emplace_back(
                    prenorm_call(flat.narrow(0, start, count)));
              });
          mixes = torch::cat(normalized, 0);
        }
      } else if ((decode_fused_prenorm_reduce_ && fuse_rows) ||
                 (prefill_fused_prenorm_reduce_ && rows > 8 && rows <= 512)) {
        const DeepseekV41ProfileRange reduce_range("V41/mHC/fused_prenorm");
        mixes = kernel::musa::deepseek_v41_mhc_prenorm_fused(
            packed.flatten(1), fn_, mate_prenorm_directory_, norm_eps_);
      } else {
        mixes = kernel::musa::deepseek_v41_mhc_prenorm(
            packed.flatten(1), fn_, mate_prenorm_directory_, norm_eps_);
      }
    } else {
      // Explicit reference mode, selected at construction; never an exception
      // fallback from a failed MATE invocation.
      const torch::Tensor flat = packed.flatten(1).to(torch::kFloat32);
      mixes = torch::empty({flat.size(0), 24}, flat.options());
      torch::Tensor tile = torch::empty({128, flat.size(1)}, flat.options());
      for (int64_t start = 0; start < flat.size(0); start += 128) {
        const int64_t count = std::min<int64_t>(128, flat.size(0) - start);
        tile.narrow(0, 0, count).copy_(flat.narrow(0, start, count));
        mixes.narrow(0, start, count)
            .copy_(torch::linear(tile, fn_).narrow(0, 0, count));
      }
      mixes = mixes * torch::rsqrt(flat.square().mean(-1, true) + norm_eps_);
    }
    auto [next_pre, post, comb] = kernel::musa::deepseek_v4_hc_pre_metadata(
        mixes.contiguous(), scale_, base_, 4, iterations_, eps_);
    torch::Tensor input =
        packed.size(0) == 0
            ? torch::empty({0, packed.size(2)}, packed.options())
            : kernel::musa::deepseek_v4_hc_pre_combine(
                  packed, carried_pre.contiguous());
    return {input, next_pre, post, comb};
  }

  torch::Tensor combine(const torch::Tensor& value,
                        const torch::Tensor& residual,
                        const torch::Tensor& post,
                        const torch::Tensor& comb) const {
    const DeepseekV41ProfileRange range("V41/mHC/post");
    check_residual(residual);
    CHECK_EQ(value.device(), residual.device());
    CHECK_EQ(value.scalar_type(), torch::kBFloat16);
    CHECK_EQ(value.dim(), 2);
    CHECK_EQ(value.size(0), residual.size(0));
    CHECK_EQ(value.size(1), residual.size(2));
    CHECK_EQ(post.device(), residual.device());
    CHECK_EQ(comb.device(), residual.device());
    CHECK_EQ(post.scalar_type(), torch::kFloat32);
    CHECK_EQ(comb.scalar_type(), torch::kFloat32);
    CHECK_EQ(post.dim(), 2);
    CHECK_EQ(post.size(0), residual.size(0));
    CHECK_EQ(post.size(1), 4);
    CHECK_EQ(comb.dim(), 3);
    CHECK_EQ(comb.size(0), residual.size(0));
    CHECK_EQ(comb.size(1), 4);
    CHECK_EQ(comb.size(2), 4);
    torch::DeviceGuard guard(residual.device());
    // Wave 5E-2: Controlled by DECODE_MHC_FAST_FUSE && MHC_FUSE_POST (zero-UB Bf16Vec8!).
    static const bool fast_post =
        util::get_bool_env("XLLM_DSV41_DECODE_MHC_FAST_FUSE", true) &&
        util::get_bool_env("XLLM_DSV41_MHC_FUSE_POST", true);
    if (fast_post && residual.size(0) > 0 && residual.size(0) <= 128 &&
        (residual.size(2) % 8) == 0) {
      return kernel::musa::v13_mhc_post_fast(value, residual, post, comb);
    }
    return kernel::musa::deepseek_v4_hc_post(value.contiguous(),
                                             residual.contiguous(),
                                             post.contiguous(),
                                             comb.contiguous());
  }

 private:
  void check_residual(const torch::Tensor& residual) const {
    CHECK(residual.defined());
    CHECK_EQ(residual.device(), fn_.device());
    CHECK_EQ(residual.scalar_type(), torch::kBFloat16);
    CHECK_EQ(residual.dim(), 3);
    CHECK_EQ(residual.size(1), 4);
    CHECK_EQ(residual.size(2) * 4, fn_.size(1));
  }

  torch::Tensor fn_;
  torch::Tensor fn_bf16_;
  torch::Tensor fn_bf16_pad32_;
  torch::Tensor scale_;
  torch::Tensor base_;
  int64_t iterations_;
  double norm_eps_;
  double eps_;
  std::string mate_prenorm_directory_;
  bool decode_fused_prenorm_reduce_ = false;
  std::string dot_sinkhorn_directory_;
  bool prefill_fused_prenorm_reduce_ = false;
};

}  // namespace xllm::layer
