/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <glog/logging.h>
#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <utility>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_w4a8.h"
#include "core/layers/musa/deepseek_v41/profile_range.h"
#include "core/util/env_var.h"

namespace xllm::layer {

// All projection work stays in the corrected delivery MATE S4FP8 kernel.
// C++ owns dispatch/quantization/SwiGLU/combine and the EP-local weight slice.
// forward() returns FP32 local routed output for the owner's EP reduction.
// forward_dispatched() instead returns unweighted expert-major BF16 for
// DeepEP combine; the owner must not apply a second routed EP all-reduce.
class DeepseekV41W4A8Experts final {
 public:
  DeepseekV41W4A8Experts(torch::Tensor gate_up,
                         torch::Tensor gate_up_scale,
                         torch::Tensor down,
                         torch::Tensor down_scale,
                         int64_t first_expert,
                         double limit,
                         std::string library_path,
                         double gate_up_input_scale = 0.0,
                         double down_input_scale = 0.0,
                         bool valid_prefix_swiglu = false,
                         bool prefill_valid_prefix_swiglu = false,
                         bool prefill_parallel_swiglu = false)
      : gate_up_(std::move(gate_up)),
        gate_up_scale_(std::move(gate_up_scale)),
        down_(std::move(down)),
        down_scale_(std::move(down_scale)),
        first_expert_(first_expert),
        limit_(limit),
        library_path_(std::move(library_path)),
        gate_up_input_scale_(gate_up_input_scale),
        down_input_scale_(down_input_scale),
        valid_prefix_swiglu_(valid_prefix_swiglu),
        prefill_valid_prefix_swiglu_(prefill_valid_prefix_swiglu),
        prefill_parallel_swiglu_(prefill_parallel_swiglu) {
    CHECK_EQ(gate_up_input_scale_ > 0.0, down_input_scale_ > 0.0);
    CHECK_EQ(gate_up_.dim(), 3);
    CHECK_EQ(down_.dim(), 3);
    CHECK_EQ(gate_up_.size(0), down_.size(0));
    CHECK_EQ(gate_up_.size(1), down_.size(2) * 4);
    CHECK_EQ(gate_up_.size(2) * 2, down_.size(1));
    CHECK_GE(first_expert_, 0);
    // Detailed dtype/shape/stride validation also happens at the FFI boundary.
    // Wave 9P: In-place block-of-8 gate_up interleaving for fused W4A8 gate_up+SwiGLU+FP8!
    static const bool w9p_fused_gu =
        util::get_bool_env("XLLM_DSV41_W9P_FUSED_GU_SWIGLU", false);
    if (w9p_fused_gu && down_input_scale_ > 0.0 && (gate_up_.size(1) % 16) == 0) {
      interleave_gate_up_blk8_inplace(gate_up_, gate_up_scale_);
      kernel::musa::deepseek_v41_w4a8_prewarm_const_scale(
          gate_up_.device(), down_input_scale_);
      kernel::musa::deepseek_v41_w4a8_prewarm_zero_ids(gate_up_.device());
      blk8_interleaved_ = true;
      LOG_FIRST_N(INFO, 2) << "V41_W9P_BLK8_INTERLEAVE_READY G=" << gate_up_.size(0)
                           << " N=" << gate_up_.size(1)
                           << " down_scale=" << down_input_scale_;
    }
  }

  bool can_w8_wmma(const torch::Tensor& input, const torch::Tensor& ids) const {
    static const bool w8_wmma_on =
        util::get_bool_env("XLLM_DSV41_W8_WMMA_W4A8", false);
    static const int64_t w8_wmma_max_rows =
        util::get_int_env("XLLM_DSV41_W8_WMMA_W4A8_MAX_ROWS", 128);
    return w8_wmma_on && input.size(0) > 0 && input.size(0) <= w8_wmma_max_rows &&
           input.scalar_type() == torch::kBFloat16 &&
           gate_up_.size(0) <= 64 && ids.size(1) <= 8 &&
           (input.size(1) % 256) == 0 && ((gate_up_.size(1) / 2) % 256) == 0 &&
           (down_.size(1) % 32) == 0;
  }

  torch::Tensor forward_w8_wmma(const torch::Tensor& input,
                                const torch::Tensor& ids,
                                const torch::Tensor& route_weights,
                                bool output_bf16 = true) const {
    return kernel::musa::deepseek_v41_w4a8_decode_wmma_int4(
        input, ids, route_weights, gate_up_, gate_up_scale_,
        down_, down_scale_, first_expert_,
        gate_up_input_scale_, down_input_scale_, limit_, output_bf16);
  }

  torch::Tensor forward(const torch::Tensor& input,
                        const torch::Tensor& ids,
                        const torch::Tensor& route_weights,
                        bool output_bf16 = false) const {
    const DeepseekV41ProfileRange range("V41/MoE/W4A8_routed");
    if (can_w8_wmma(input, ids)) {
      LOG_FIRST_N(INFO, 2) << "V41_W8B_WMMA_W4A8_ACTIVE rows=" << input.size(0)
                           << " experts=" << gate_up_.size(0)
                           << " topk=" << ids.size(1)
                           << " bf16=" << output_bf16;
      return forward_w8_wmma(input, ids, route_weights, output_bf16);
    }
    static const bool fast_int4_decode =
        util::get_bool_env("XLLM_DSV41_DECODE_W4A8_FAST_INT4", false);
    static const int64_t fast_int4_max_rows =
        util::get_int_env("XLLM_DSV41_DECODE_W4A8_FAST_INT4_MAX_ROWS", 8);
    if (fast_int4_decode && input.size(0) > 0 &&
        input.size(0) <= fast_int4_max_rows &&
        input.scalar_type() == torch::kBFloat16 &&
        gate_up_.size(0) <= 64 && ids.size(1) <= 8 &&
        (input.size(1) % 128) == 0 && ((gate_up_.size(1) / 2) % 128) == 0) {
      LOG_FIRST_N(INFO, 2) << "V41_W5K_FAST_INT4_DECODE_ACTIVE rows=" << input.size(0)
                           << " bf16=" << output_bf16;
      return kernel::musa::deepseek_v41_w4a8_decode_fast_int4(
          input, ids, route_weights, gate_up_, gate_up_scale_,
          down_, down_scale_, first_expert_,
          gate_up_input_scale_, down_input_scale_, limit_, output_bf16);
    }
    if (can_p2c_decode(input, ids)) {
      static const int64_t p2c_split_min =
          util::get_int_env("XLLM_DSV41_W8_P2C_SPLIT_MIN_CNT", 12);
      auto [d_in, d_scale, d_counts, d_rr, mapped_ids] =
          kernel::musa::deepseek_v41_w4a8_dispatch_p2c(
              input.contiguous(), ids.contiguous(),
              p2c_rank_, p2c_slots_, gate_up_input_scale_, p2c_split_min);
      const torch::Tensor down = project_dispatched_weights(
          d_in, d_scale, d_counts,
          unified_gate_up_, unified_gate_up_scale_,
          unified_down_, unified_down_scale_,
          (valid_prefix_swiglu_ && input.size(0) <= 512) ||
              (prefill_valid_prefix_swiglu_ && input.size(0) > 64),
          prefill_parallel_swiglu_ && input.size(0) > 64,
          /*allow_small_tile=*/true);
      return kernel::musa::deepseek_v41_w4a8_combine(
          down, mapped_ids, d_rr, route_weights.contiguous(),
          /*first_expert=*/0, output_bf16);
    }
    static const bool mk_late128_w9z_rag =
        util::get_bool_env("XLLM_DSV41_MK_LATE128_W9Z_RAGGED", true);
    static const bool mk_draft_w9z_rag_fwd =
        util::get_bool_env("XLLM_DSV41_MK_DRAFT_W9Z_RAGGED", true);
    static const bool w9z_dec_rag_fwd =
        util::get_bool_env("XLLM_DSV41_W9Z_DECODE_RAGGED_W4A8", false);
    const bool is_late128_w9z =
        mk_late128_w9z_rag && gate_up_.size(0) == 48 && input.size(0) == 128;
    const bool is_draft_w9z =
        mk_draft_w9z_rag_fwd && gate_up_.size(0) == 16 &&
        input.size(0) >= 1 && input.size(0) <= 128;
    if (w9z_dec_rag_fwd && blk8_interleaved_ &&
        (is_late128_w9z || is_draft_w9z) &&
        gate_up_input_scale_ > 0.0 && down_input_scale_ > 0.0 &&
        input.scalar_type() == torch::kBFloat16) {
      auto ids_c = ids.contiguous();
      auto [down_raw, d_rr, mapped_ids, first_e] =
          kernel::musa::deepseek_v41_w4a8_forward_raw_ragged_decode(
              input.contiguous(), ids_c,
              gate_up_, gate_up_scale_, down_, down_scale_,
              first_expert_, gate_up_input_scale_, down_input_scale_, limit_);
      if (is_draft_w9z) {
        LOG_FIRST_N(INFO, 4) << "V41_MK_DRAFT_G16_W9Z_RAGGED_ACTIVE rows=" << input.size(0)
                             << " bf16=" << output_bf16;
      } else {
        LOG_FIRST_N(INFO, 2) << "V41_MK_LATE128_W9Z_RAGGED_ACTIVE rows=" << input.size(0)
                             << " bf16=" << output_bf16;
      }
      return kernel::musa::deepseek_v41_w4a8_combine(
          down_raw, mapped_ids, d_rr, route_weights.contiguous(), first_e, output_bf16);
    }
    auto dispatched =
        kernel::musa::deepseek_v41_w4a8_dispatch(input.contiguous(),
                                                 ids.contiguous(),
                                                 first_expert_,
                                                 gate_up_.size(0),
                                                 gate_up_input_scale_);
    return combine(dispatched,
                   ids,
                   route_weights,
                   (valid_prefix_swiglu_ && input.size(0) <= 512) ||
                       (prefill_valid_prefix_swiglu_ && input.size(0) > 64),
                   prefill_parallel_swiglu_ && input.size(0) > 64,
                   output_bf16);
  }

  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t> forward_raw(
      const torch::Tensor& input,
      const torch::Tensor& ids) const {
    const DeepseekV41ProfileRange range("V41/MoE/W4A8_routed_raw");
    if (can_p2c_decode(input, ids)) {
      static const int64_t p2c_split_min =
          util::get_int_env("XLLM_DSV41_W8_P2C_SPLIT_MIN_CNT", 12);
      auto [d_in, d_scale, d_counts, d_rr, mapped_ids] =
          kernel::musa::deepseek_v41_w4a8_dispatch_p2c(
              input.contiguous(), ids.contiguous(),
              p2c_rank_, p2c_slots_, gate_up_input_scale_, p2c_split_min);
      const torch::Tensor down = project_dispatched_weights(
          d_in, d_scale, d_counts,
          unified_gate_up_, unified_gate_up_scale_,
          unified_down_, unified_down_scale_,
          (valid_prefix_swiglu_ && input.size(0) <= 512) ||
              (prefill_valid_prefix_swiglu_ && input.size(0) > 64),
          prefill_parallel_swiglu_ && input.size(0) > 64,
          /*allow_small_tile=*/true);
      return {down, d_rr, mapped_ids, int64_t{0}};
    }
    auto ids_c = ids.contiguous();
    static const bool w9z_dec_rag =
        util::get_bool_env("XLLM_DSV41_W9Z_DECODE_RAGGED_W4A8", false);
    static const int64_t w9z_dec_rag_min_m =
        util::get_int_env("XLLM_DSV41_W9Z_DECODE_RAGGED_MIN_M", 1);
    static const int64_t w9z_dec_rag_max_m =
        util::get_int_env("XLLM_DSV41_W9Z_DECODE_RAGGED_MAX_M", 96);
    static const bool mk_draft_w9z_rag =
        util::get_bool_env("XLLM_DSV41_MK_DRAFT_W9Z_RAGGED", true);
    const bool w9z_g_ok =
        (gate_up_.size(0) == 48) || (mk_draft_w9z_rag && gate_up_.size(0) == 16);
    if (w9z_dec_rag && blk8_interleaved_ &&
        w9z_g_ok &&
        gate_up_input_scale_ > 0.0 && down_input_scale_ > 0.0 &&
        input.scalar_type() == torch::kBFloat16 &&
        ((input.size(0) >= w9z_dec_rag_min_m && input.size(0) <= w9z_dec_rag_max_m) ||
         (input.size(0) == 128 && util::get_bool_env("XLLM_DSV41_MK_LATE_PREFILL_GRAPH", true)))) {
      return kernel::musa::deepseek_v41_w4a8_forward_raw_ragged_decode(
          input.contiguous(), ids_c,
          gate_up_, gate_up_scale_, down_, down_scale_,
          first_expert_, gate_up_input_scale_, down_input_scale_, limit_);
    }
    auto [d_in, d_scale, d_counts, d_rr] =
        kernel::musa::deepseek_v41_w4a8_dispatch(input.contiguous(),
                                                 ids_c,
                                                 first_expert_,
                                                 gate_up_.size(0),
                                                 gate_up_input_scale_);
    const torch::Tensor down = project_dispatched(
        d_in, d_scale, d_counts,
        (valid_prefix_swiglu_ && input.size(0) <= 512) ||
            (prefill_valid_prefix_swiglu_ && input.size(0) > 64),
        prefill_parallel_swiglu_ && input.size(0) > 64);
    return {down, d_rr, ids_c, first_expert_};
  }

  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t>
  forward_packed_fp8_raw(const torch::Tensor& packed_global,
                         int64_t hidden,
                         int64_t topk) const {
    const DeepseekV41ProfileRange range("V41/MoE/W4A8_packed_fp8_raw");
    auto [dispatched, route_weights, ids] =
        kernel::musa::deepseek_v41_w4a8_dispatch_packed_fp8(
            packed_global.contiguous(), hidden, topk,
            first_expert_, gate_up_.size(0), gate_up_input_scale_);
    const auto& [d_in, d_scale, d_counts, d_rr] = dispatched;
    const torch::Tensor down = project_dispatched(
        d_in, d_scale, d_counts,
        (valid_prefix_swiglu_ && packed_global.size(0) <= 512) ||
            (prefill_valid_prefix_swiglu_ && packed_global.size(0) > 8),
        prefill_parallel_swiglu_ && packed_global.size(0) > 8);
    return {down, d_rr, route_weights, ids, first_expert_};
  }

  torch::Tensor forward_packed_fp8(const torch::Tensor& packed_global,
                                   int64_t hidden,
                                   int64_t topk,
                                   bool output_bf16 = false) const {
    const DeepseekV41ProfileRange range("V41/MoE/W4A8_packed_fp8");
    auto [dispatched, route_weights, ids] =
        kernel::musa::deepseek_v41_w4a8_dispatch_packed_fp8(
            packed_global.contiguous(),
            hidden,
            topk,
            first_expert_,
            gate_up_.size(0),
            gate_up_input_scale_);
    return combine(dispatched,
                   ids,
                   route_weights,
                   (valid_prefix_swiglu_ && packed_global.size(0) <= 512) ||
                       (prefill_valid_prefix_swiglu_ &&
                        packed_global.size(0) > 8),
                   prefill_parallel_swiglu_ && packed_global.size(0) > 8,
                   output_bf16);
  }

  void set_buddy_prefill(torch::Tensor gate_up,
                         torch::Tensor gate_up_scale,
                         torch::Tensor down,
                         torch::Tensor down_scale,
                         int64_t buddy_first_expert,
                         int64_t buddy_parity) {
    buddy_gate_up_ = std::move(gate_up);
    buddy_gate_up_scale_ = std::move(gate_up_scale);
    buddy_down_ = std::move(down);
    buddy_down_scale_ = std::move(down_scale);
    if (blk8_interleaved_) {
      interleave_gate_up_blk8_inplace(buddy_gate_up_, buddy_gate_up_scale_);
    }
    buddy_first_expert_ = buddy_first_expert;
    buddy_parity_ = buddy_parity;
    has_buddy_ = true;
  }

  // W4.3: Allocate unified [local_experts + hot_slots, ...] contiguous storage
  // AT CONSTRUCTION TIME (before MUSA decode graph capture!) and re-bind
  // gate_up_/down_ to contiguous .narrow(0, 0, local) views so decode is untouched
  // while prefill runs ONE single-pass m256 ragged GEMM over local + cached hot experts.
  void init_hot_slots(int64_t hot_slots) {
    CHECK_GT(hot_slots, 0);
    const int64_t local = gate_up_.size(0);
    torch::DeviceGuard guard(gate_up_.device());
    unified_gate_up_ = torch::empty(
        {local + hot_slots, gate_up_.size(1), gate_up_.size(2)},
        gate_up_.options());
    unified_gate_up_.narrow(0, 0, local).copy_(gate_up_);
    gate_up_ = unified_gate_up_.narrow(0, 0, local);

    unified_gate_up_scale_ = torch::empty(
        {local + hot_slots, gate_up_scale_.size(1), gate_up_scale_.size(2)},
        gate_up_scale_.options());
    unified_gate_up_scale_.narrow(0, 0, local).copy_(gate_up_scale_);
    gate_up_scale_ = unified_gate_up_scale_.narrow(0, 0, local);

    unified_down_ = torch::empty(
        {local + hot_slots, down_.size(1), down_.size(2)}, down_.options());
    unified_down_.narrow(0, 0, local).copy_(down_);
    down_ = unified_down_.narrow(0, 0, local);

    unified_down_scale_ = torch::empty(
        {local + hot_slots, down_scale_.size(1), down_scale_.size(2)},
        down_scale_.options());
    unified_down_scale_.narrow(0, 0, local).copy_(down_scale_);
    down_scale_ = unified_down_scale_.narrow(0, 0, local);
    hot_slots_ = hot_slots;
  }

  bool has_hot_slots() const { return hot_slots_ > 0; }
  int64_t hot_slots() const { return hot_slots_; }
  void enable_p2c_decode(int64_t my_rank, int64_t p2c_slots) {
    CHECK(has_hot_slots() && hot_slots_ == p2c_slots);
    p2c_rank_ = my_rank;
    p2c_slots_ = p2c_slots;
  }
  bool p2c_decode_enabled() const { return p2c_slots_ > 0 && p2c_rank_ >= 0; }
  int64_t p2c_slots() const { return p2c_slots_; }
  bool can_p2c_decode(const torch::Tensor& input, const torch::Tensor& ids) const {
    static const int64_t p2c_min_rows =
        util::get_int_env("XLLM_DSV41_W8_P2C_MIN_ROWS", 0);
    return p2c_decode_enabled() && input.size(0) > 0 && input.size(0) >= p2c_min_rows &&
           input.size(0) <= 128 && ids.numel() <= 768 && gate_up_input_scale_ > 0.0 &&
           (input.size(1) % 4) == 0;
  }
  torch::Tensor& unified_gate_up() { return unified_gate_up_; }
  torch::Tensor& unified_gate_up_scale() { return unified_gate_up_scale_; }
  torch::Tensor& unified_down() { return unified_down_; }
  torch::Tensor& unified_down_scale() { return unified_down_scale_; }

  // W8_XRAY_W4A8_PARTS
  struct W4A8ProfileParts {
    double disp_us = 0, g1_us = 0, swiglu_us = 0, g2_us = 0, comb_us = 0;
    int64_t active_experts = 0, max_count = 0, cap = 0;
  };
  template <typename BenchFn>
  W4A8ProfileParts profile_parts(const torch::Tensor& input,
                                 const torch::Tensor& ids,
                                 const torch::Tensor& route_weights,
                                 BenchFn&& bench) const {
    W4A8ProfileParts out;
    auto ic = input.contiguous();
    auto idsc = ids.contiguous();
    auto rwc = route_weights.contiguous();
    auto routes = kernel::musa::deepseek_v41_w4a8_dispatch(
        ic, idsc, first_expert_, gate_up_.size(0), gate_up_input_scale_);
    const auto& [disp, sc, counts, rr] = routes;
    out.cap = disp.size(1);
    auto cnt_cpu = counts.to(torch::kCPU);
    out.active_experts = cnt_cpu.gt(0).sum().item<int64_t>();
    out.max_count = cnt_cpu.max().item<int64_t>();
    const bool vp = valid_prefix_swiglu_ && ic.size(0) <= 512;
    torch::Tensor act, act_sc;
    bool fused_ok = false;
    if (blk8_interleaved_) {
      if (auto res = kernel::musa::deepseek_v41_w4a8_masked_gemm_swiglu_fp8(
              disp, sc, gate_up_, gate_up_scale_, counts, limit_,
              down_input_scale_, 0)) {
        std::tie(act, act_sc) = std::move(*res);
        fused_ok = true;
      }
    }
    torch::Tensor g1;
    if (!fused_ok) {
      g1 = kernel::musa::deepseek_v41_w4a8_masked_gemm(
          disp, sc, gate_up_, gate_up_scale_, counts, library_path_,
          gate_up_input_scale_ > 0.0, true);
      std::tie(act, act_sc) = kernel::musa::deepseek_v41_w4a8_swiglu_quant(
          g1, counts, limit_, down_input_scale_, vp);
    }
    auto g2 = kernel::musa::deepseek_v41_w4a8_masked_gemm(
        act, act_sc, down_, down_scale_, counts, library_path_,
        down_input_scale_ > 0.0, true);
    out.disp_us = bench([&]() {
      (void)kernel::musa::deepseek_v41_w4a8_dispatch(
          ic, idsc, first_expert_, gate_up_.size(0), gate_up_input_scale_);
    });
    if (fused_ok) {
      out.g1_us = bench([&]() {
        (void)kernel::musa::deepseek_v41_w4a8_masked_gemm_swiglu_fp8(
            disp, sc, gate_up_, gate_up_scale_, counts, limit_,
            down_input_scale_, 0);
      });
      out.swiglu_us = 0.0;
    } else {
      out.g1_us = bench([&]() {
        (void)kernel::musa::deepseek_v41_w4a8_masked_gemm(
            disp, sc, gate_up_, gate_up_scale_, counts, library_path_,
            gate_up_input_scale_ > 0.0, true);
      });
      out.swiglu_us = bench([&]() {
        (void)kernel::musa::deepseek_v41_w4a8_swiglu_quant(
            g1, counts, limit_, down_input_scale_, vp);
      });
    }
    out.g2_us = bench([&]() {
      (void)kernel::musa::deepseek_v41_w4a8_masked_gemm(
          act, act_sc, down_, down_scale_, counts, library_path_,
          down_input_scale_ > 0.0, true);
    });
    out.comb_us = bench([&]() {
      (void)kernel::musa::deepseek_v41_w4a8_combine(
          g2, idsc, rr, rwc, first_expert_, true);
    });
    return out;
  }
  const torch::Tensor& gate_up() const { return gate_up_; }
  const torch::Tensor& gate_up_scale() const { return gate_up_scale_; }
  const torch::Tensor& down() const { return down_; }
  const torch::Tensor& down_scale() const { return down_scale_; }
  int64_t first_expert() const { return first_expert_; }
  int64_t local_expert_count() const { return gate_up_.size(0); }
  bool has_buddy() const { return has_buddy_; }
  double gate_up_input_scale() const { return gate_up_input_scale_; }
  double down_input_scale() const { return down_input_scale_; }
  double limit() const { return limit_; }

  torch::Tensor forward_ragged_unified(const torch::Tensor& input,
                                       const torch::Tensor& ids,
                                       const torch::Tensor& route_weights,
                                       const torch::Tensor& expert_map,
                                       int64_t active_experts,
                                       int64_t token_rem,
                                       const std::string& directory,
                                       bool output_bf16,
                                       int64_t known_total) const {
    return kernel::musa::deepseek_v41_prefill_ragged_experts_unified(
        input.contiguous(),
        ids.contiguous(),
        route_weights.contiguous(),
        unified_gate_up_.narrow(0, 0, active_experts),
        unified_gate_up_scale_.narrow(0, 0, active_experts),
        unified_down_.narrow(0, 0, active_experts),
        unified_down_scale_.narrow(0, 0, active_experts),
        expert_map,
        token_rem,
        /*alignment=*/256,
        gate_up_input_scale_,
        down_input_scale_,
        limit_,
        directory,
        output_bf16,
        known_total);
  }

  torch::Tensor forward_ragged_masked(const torch::Tensor& input,
                                      const torch::Tensor& ids,
                                      const torch::Tensor& route_weights,
                                      const std::string& directory,
                                      bool output_bf16,
                                      uint64_t skip_mask,
                                      int64_t known_total = -1) const {
    return kernel::musa::deepseek_v41_prefill_ragged_experts_masked(
        input.contiguous(),
        ids.contiguous(),
        route_weights.contiguous(),
        gate_up_,
        gate_up_scale_,
        down_,
        down_scale_,
        first_expert_,
        gate_up_input_scale_,
        down_input_scale_,
        limit_,
        directory,
        output_bf16,
        skip_mask,
        known_total);
  }

  torch::Tensor forward_ragged(const torch::Tensor& input,
                               const torch::Tensor& ids,
                               const torch::Tensor& route_weights,
                               const std::string& directory,
                               bool output_bf16 = false,
                               bool allow_buddy = false) const {
    if (allow_buddy && has_buddy_) {
      LOG_FIRST_N(INFO, 2)
          << "V41_PREFILL_BUDDY_EXPERTS_ACTIVE buddy_first=" << buddy_first_expert_
          << " count=" << buddy_gate_up_.size(0)
          << " parity=" << buddy_parity_
          << " rows=" << input.size(0);
      return kernel::musa::deepseek_v41_prefill_ragged_experts(
          input.contiguous(),
          ids.contiguous(),
          route_weights.contiguous(),
          buddy_gate_up_,
          buddy_gate_up_scale_,
          buddy_down_,
          buddy_down_scale_,
          buddy_first_expert_,
          gate_up_input_scale_,
          down_input_scale_,
          limit_,
          directory,
          output_bf16,
          buddy_parity_);
    }
    return kernel::musa::deepseek_v41_prefill_ragged_experts(
        input.contiguous(),
        ids.contiguous(),
        route_weights.contiguous(),
        gate_up_,
        gate_up_scale_,
        down_,
        down_scale_,
        first_expert_,
        gate_up_input_scale_,
        down_input_scale_,
        limit_,
        directory,
        output_bf16,
        -1);
  }

  // Wave 8J: Fast Compact Masked Lookup Prefill (accepts BOTH packed FP8 AND BF16!).
  // Replaces 2.1ms/layer m128 ragged padding with 0.85-1.03ms/layer 16lookup/32lookup!
  torch::Tensor forward_compact_prefill(const torch::Tensor& input,
                                        const torch::Tensor& ids,
                                        const torch::Tensor& route_weights,
                                        bool output_bf16 = true) const {
    const DeepseekV41ProfileRange range("V41/MoE/W4A8_w8j_compact_prefill");
    if (gate_up_input_scale_ <= 0.0 || down_input_scale_ <= 0.0) {
      return {};
    }
    static const int64_t w8j_max_cap =
        util::get_int_env("XLLM_DSV41_W8J_COMPACT_PREFILL_MAX_CAP", 256);
    static const int64_t w8j_m32_min_rows =
        util::get_int_env("XLLM_DSV41_W8J_COMPACT_M32_MIN_ROWS", 768);
    auto dispatched = kernel::musa::deepseek_v41_w4a8_dispatch_compact_prefill(
        input.contiguous(),
        ids.contiguous(),
        first_expert_,
        gate_up_.size(0),
        gate_up_input_scale_,
        w8j_max_cap);
    if (!dispatched.has_value()) {
      return {};
    }
    const auto& [d_in, d_scale, d_counts, d_rr] = *dispatched;
    const int tile_mode = (input.size(0) >= w8j_m32_min_rows) ? 2 : 1;
    LOG_FIRST_N(INFO, 4) << "V41_W8J_COMPACT_PREFILL_ACTIVE rows=" << input.size(0)
                         << " cap=" << d_in.size(1)
                         << " mode=" << tile_mode
                         << " fp8_in=" << ((input.scalar_type() == torch::kFloat8_e4m3fn || input.scalar_type() == torch::kUInt8) ? 1 : 0);
    torch::Tensor act, act_sc;
    if (blk8_interleaved_) {
      if (auto res = kernel::musa::deepseek_v41_w4a8_masked_gemm_swiglu_fp8(
              d_in, d_scale, gate_up_, gate_up_scale_, d_counts, limit_,
              down_input_scale_, tile_mode)) {
        std::tie(act, act_sc) = std::move(*res);
      }
    }
    if (!act.defined()) {
      const torch::Tensor gu = kernel::musa::deepseek_v41_w4a8_masked_gemm(
          d_in, d_scale, gate_up_, gate_up_scale_, d_counts, library_path_,
          /*per_token_scale=*/true, /*allow_small_tile=*/true, tile_mode);
      std::tie(act, act_sc) =
          prefill_parallel_swiglu_
              ? kernel::musa::deepseek_v41_w4a8_swiglu_quant_prefill_parallel(
                    gu, d_counts, limit_, down_input_scale_)
              : kernel::musa::deepseek_v41_w4a8_swiglu_quant(
                    gu, d_counts, limit_, down_input_scale_, /*valid_prefix=*/true);
    }
    const torch::Tensor dn = kernel::musa::deepseek_v41_w4a8_masked_gemm(
        act, act_sc, down_, down_scale_, d_counts, library_path_,
        /*per_token_scale=*/true, /*allow_small_tile=*/true, tile_mode);
    return kernel::musa::deepseek_v41_w4a8_combine(
        dn, ids.contiguous(), d_rr, route_weights.contiguous(),
        first_expert_, output_bf16);
  }

  torch::Tensor forward_compact(const torch::Tensor& input,
                                const torch::Tensor& ids,
                                const torch::Tensor& route_weights,
                                bool output_bf16 = false) const {
    const DeepseekV41ProfileRange range("V41/MoE/W4A8_compact");
    CHECK_GT(input.size(0), 512);
    auto dispatched =
        kernel::musa::deepseek_v41_w4a8_dispatch_compact(input.contiguous(),
                                                         ids.contiguous(),
                                                         first_expert_,
                                                         gate_up_.size(0),
                                                         gate_up_input_scale_);
    if (!dispatched.has_value()) {
      LOG_FIRST_N(INFO, 1)
          << "V4.1 wide P expert occupancy exceeds 512 rows for "
          << input.size(0) << " input rows; using the original dispatch tiles";
      return {};
    }
    LOG_FIRST_N(INFO, 1) << "V4.1 compact wide P dispatch: input rows="
                         << input.size(0) << ", expert capacity="
                         << std::get<0>(*dispatched).size(1);
    const DeepseekV41ProfileRange compact("V41/MoE/W4A8_compact_active");
    static const bool w6n_compact_m32 = []() {
      const char* e = std::getenv("XLLM_DSV41_W6N_COMPACT_USE_M32");
      return e == nullptr || !(e[0] == '0' && e[1] == '\0');
    }();
    return combine(dispatched.value(),
                   ids,
                   route_weights,
                   prefill_valid_prefix_swiglu_,
                   prefill_parallel_swiglu_,
                   output_bf16,
                   /*allow_small_tile=*/!w6n_compact_m32);
  }

  // BF16 [local_experts, padded_capacity, hidden] from DeepEP dispatch.
  // Returns unweighted expert-major output for DeepEP combine; there is no
  // local re-routing, FP32 EP all-reduce, or shared-expert addition here.
  torch::Tensor forward_dispatched(const torch::Tensor& input,
                                   const torch::Tensor& counts) const {
    const DeepseekV41ProfileRange range("V41/MoE/W4A8_deepep_experts");
    CHECK_EQ(input.dim(), 3);
    CHECK_EQ(input.size(0), gate_up_.size(0));
    CHECK_EQ(input.size(2), gate_up_.size(2) * 2);
    auto [quantized, scales] = kernel::musa::deepseek_v41_w4a8_quant_dispatched(
        input, counts, gate_up_input_scale_);
    return project_dispatched(quantized, scales, counts, valid_prefix_swiglu_);
  }

 private:
  torch::Tensor combine(const kernel::musa::DeepseekV41W4A8Dispatch& routes,
                        const torch::Tensor& ids,
                        const torch::Tensor& route_weights,
                        bool valid_prefix,
                        bool parallel_prefill,
                        bool output_bf16 = false,
                        bool allow_small_tile = true) const {
    const auto& [dispatched, input_scale, counts, route_rows] = routes;
    const torch::Tensor down = project_dispatched(
        dispatched, input_scale, counts, valid_prefix, parallel_prefill, allow_small_tile);
    return kernel::musa::deepseek_v41_w4a8_combine(down,
                                                   ids.contiguous(),
                                                   route_rows,
                                                   route_weights.contiguous(),
                                                   first_expert_,
                                                   output_bf16);
  }

  static void interleave_gate_up_blk8_inplace(torch::Tensor& w,
                                              torch::Tensor& ws) {
    torch::DeviceGuard guard(w.device());
    const int64_t g = w.size(0);
    const int64_t two_i = w.size(1);
    const int64_t half_i = two_i / 2;
    CHECK_EQ(half_i % 8, 0);
    const int64_t nb = half_i / 8;
    const int64_t wk = w.size(2);
    const int64_t wsk = ws.size(2);
    for (int64_t e = 0; e < g; ++e) {
      auto we = w.select(0, e);
      auto w_new = we.view({2, nb, 8, wk})
                       .permute({1, 0, 2, 3})
                       .contiguous()
                       .view({two_i, wk});
      we.copy_(w_new);
      auto wse = ws.select(0, e);
      auto ws_new = wse.view({2, nb, 8, wsk})
                        .permute({1, 0, 2, 3})
                        .contiguous()
                        .view({two_i, wsk});
      wse.copy_(ws_new);
    }
  }

  torch::Tensor project_dispatched_weights(const torch::Tensor& dispatched,
                                           const torch::Tensor& input_scale,
                                           const torch::Tensor& counts,
                                           const torch::Tensor& gu_w,
                                           const torch::Tensor& gu_s,
                                           const torch::Tensor& dn_w,
                                           const torch::Tensor& dn_s,
                                           bool valid_prefix,
                                           bool parallel_prefill = false,
                                           bool allow_small_tile = true) const {
    if (blk8_interleaved_ && gate_up_input_scale_ > 0.0 &&
        down_input_scale_ > 0.0) {
      const int mode = allow_small_tile ? 0 : 2;
      if (auto fused = kernel::musa::deepseek_v41_w4a8_masked_gemm_swiglu_fp8(
              dispatched, input_scale, gu_w, gu_s, counts, limit_,
              down_input_scale_, mode)) {
        return kernel::musa::deepseek_v41_w4a8_masked_gemm(
            fused->first,
            fused->second,
            dn_w,
            dn_s,
            counts,
            library_path_,
            /*per_token_scale=*/true,
            allow_small_tile);
      }
    }
    const torch::Tensor gate_up =
        kernel::musa::deepseek_v41_w4a8_masked_gemm(dispatched,
                                                    input_scale,
                                                    gu_w,
                                                    gu_s,
                                                    counts,
                                                    library_path_,
                                                    gate_up_input_scale_ > 0.0,
                                                    allow_small_tile);
    auto [activation, activation_scale] =
        parallel_prefill
            ? kernel::musa::deepseek_v41_w4a8_swiglu_quant_prefill_parallel(
                  gate_up, counts, limit_, down_input_scale_)
            : kernel::musa::deepseek_v41_w4a8_swiglu_quant(
                  gate_up, counts, limit_, down_input_scale_, valid_prefix);
    return kernel::musa::deepseek_v41_w4a8_masked_gemm(activation,
                                                       activation_scale,
                                                       dn_w,
                                                       dn_s,
                                                       counts,
                                                       library_path_,
                                                       down_input_scale_ > 0.0,
                                                       allow_small_tile);
  }

  torch::Tensor project_dispatched(const torch::Tensor& dispatched,
                                   const torch::Tensor& input_scale,
                                   const torch::Tensor& counts,
                                   bool valid_prefix,
                                   bool parallel_prefill = false,
                                   bool allow_small_tile = true) const {
    return project_dispatched_weights(dispatched, input_scale, counts,
                                      gate_up_, gate_up_scale_,
                                      down_, down_scale_,
                                      valid_prefix, parallel_prefill, allow_small_tile);
  }

  torch::Tensor gate_up_;
  torch::Tensor gate_up_scale_;
  torch::Tensor down_;
  torch::Tensor down_scale_;
  int64_t first_expert_;
  double limit_;
  std::string library_path_;
  double gate_up_input_scale_ = 0.0;
  double down_input_scale_ = 0.0;
  bool valid_prefix_swiglu_ = false;
  // Only launch valid expert rows; keep the physical GEMM padding and counts.
  // The dispatcher enforces input <= 512 before selecting this kernel.
  bool prefill_valid_prefix_swiglu_ = false;
  bool prefill_parallel_swiglu_ = false;
  bool has_buddy_ = false;
  torch::Tensor buddy_gate_up_;
  torch::Tensor buddy_gate_up_scale_;
  torch::Tensor buddy_down_;
  torch::Tensor buddy_down_scale_;
  int64_t buddy_first_expert_ = 0;
  int64_t buddy_parity_ = -1;
  int64_t hot_slots_ = 0;
  int64_t p2c_rank_ = -1;
  int64_t p2c_slots_ = 0;
  torch::Tensor unified_gate_up_;
  torch::Tensor unified_gate_up_scale_;
  torch::Tensor unified_down_;
  torch::Tensor unified_down_scale_;
  bool blk8_interleaved_ = false;
};

}  // namespace xllm::layer
