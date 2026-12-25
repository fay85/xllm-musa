/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <glog/logging.h>
#include <torch/torch.h>

#include <cstdint>
#include <cstdlib>
#include <string>
#include <tuple>
#include <utility>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_fp4_mate.h"
#include "core/kernels/musa/deepseek_v41/deepseek_v41_w4a8.h"
#include "core/layers/musa/deepseek_v41/profile_range.h"
#include "core/util/env_var.h"

namespace xllm::layer {

// Native MXFP4 (E2M1 + load-time factored group32 UE8M0 residual & FP32 epilogue)
// routed experts using FP4-v2 2P+1C warp-specialized masked kernels for decode &
// small-M prefill (0 extra weight VRAM, sharing factored res_e8m0 + epi_f32!)
// and MATE FP4FP8 gm3/gm4 mubins for medium/large prefill.
// Mirrors DeepseekV41W4A8Experts so Wave 10 decode graphs, fused AR+mHC, and
// partitioned prefill work seamlessly with zero W4AFP8_MT regression.
class DeepseekV41Fp4Experts final {
 public:
  DeepseekV41Fp4Experts(torch::Tensor gate_up,
                        torch::Tensor gate_up_res,
                        torch::Tensor gate_up_epi,
                        torch::Tensor down,
                        torch::Tensor down_res,
                        torch::Tensor down_epi,
                        int64_t first_expert,
                        double limit,
                        std::string mate_dir,
                        std::string m32_so_path)
      : gate_up_(std::move(gate_up)),
        gate_up_res_(std::move(gate_up_res)),
        gate_up_epi_(std::move(gate_up_epi)),
        down_(std::move(down)),
        down_res_(std::move(down_res)),
        down_epi_(std::move(down_epi)),
        first_expert_(first_expert),
        limit_(limit),
        mate_dir_(std::move(mate_dir)),
        m32_so_path_(std::move(m32_so_path)) {
    CHECK_EQ(gate_up_.dim(), 3);
    CHECK_EQ(down_.dim(), 3);
    CHECK_EQ(gate_up_.size(0), down_.size(0));
    CHECK_EQ(gate_up_.size(1), down_.size(2) * 4);
    CHECK_EQ(gate_up_.size(2) * 2, down_.size(1));
    CHECK_EQ(gate_up_.scalar_type(), torch::kInt8);
    CHECK_EQ(down_.scalar_type(), torch::kInt8);
    CHECK_EQ(gate_up_res_.scalar_type(), torch::kUInt8);
    CHECK_EQ(down_res_.scalar_type(), torch::kUInt8);
    CHECK_EQ(gate_up_epi_.scalar_type(), torch::kFloat32);
    CHECK_EQ(down_epi_.scalar_type(), torch::kFloat32);
    CHECK_GE(first_expert_, 0);
    CHECK(!mate_dir_.empty() || !m32_so_path_.empty())
        << "NATIVE_FP4_MATE requires XLLM_DSV41_FP4_MATE_DIR and/or "
           "XLLM_DSV41_FP4_M32_SO";

    v2_gu_so_ = get_env_str("XLLM_DSV41_FP4_V2_GU_SO");
    v2_dn_so_ = get_env_str("XLLM_DSV41_FP4_V2_DN_SO");
    v2_fused_decode_ =
        util::get_bool_env("XLLM_DSV41_FP4_V2_FUSED_DECODE", false) &&
        !v2_gu_so_.empty() && !v2_dn_so_.empty() && gate_up_.size(0) <= 96 &&
        gate_up_.size(1) == 4608 && gate_up_.size(2) == 2560 &&
        down_.size(1) == 5120 && down_.size(2) == 1152;

    blk8_interleaved_ =
        util::get_bool_env("XLLM_DSV41_FP4_BLK8_INTERLEAVE", false) ||
        v2_fused_decode_;
    if (blk8_interleaved_) {
      interleave_gate_up_blk8_inplace(gate_up_, gate_up_res_, gate_up_epi_);
      LOG_FIRST_N(INFO, 2) << "V41_FP4_BLK8_INTERLEAVED_ACTIVE E="
                           << gate_up_.size(0)
                           << " two_i=" << gate_up_.size(1);
    }
    if (v2_fused_decode_) {
      kernel::musa::deepseek_v41_fp4_v2_warmup(
          gate_up_.device(), v2_down_input_scale(), v2_gu_so_, v2_dn_so_);
      LOG_FIRST_N(INFO, 2) << "V41_FP4_V2_FUSED_DECODE_READY E="
                           << gate_up_.size(0) << " limit=" << limit_
                           << " down_scale=" << v2_down_input_scale()
                           << " compact_max_cap=" << v2_compact_max_cap()
                           << " gu_so=" << v2_gu_so_
                           << " dn_so=" << v2_dn_so_;
    }
    if (!m32_so_path_.empty() && m32_max_cap() > 0) {
      gate_up_res_p16_ = pad_residual_16(gate_up_res_);
      down_res_p16_ = pad_residual_16(down_res_);
    }
  }

  // Graph-safe forward returning BF16 or FP32 [M, H] local routed output.
  // Accepts BF16 [M, H] or pre-quantized packed UInt8 [M, H + 16].
  torch::Tensor forward(const torch::Tensor& input,
                        const torch::Tensor& ids,
                        const torch::Tensor& route_weights,
                        bool output_bf16 = false) const {
    const DeepseekV41ProfileRange range("V41/MoE/FP4_routed");
    const int64_t rows = input.size(0);
    if (!mate_dir_.empty() && rows > 256) {
      return forward_ragged(input, ids, route_weights, output_bf16);
    }
    const bool use_v2 = can_use_v2_routes(ids.numel()) && rows <= 128;
    const int64_t align = use_v2 ? 16 : 32;
    auto [d_in, d_sa, d_counts, d_rr] = kernel::musa::deepseek_v41_fp4_dispatch(
        prep_fp4_input(input), ids.contiguous(), first_expert_, gate_up_.size(0),
        align);
    const torch::Tensor dn =
        project_dispatched(d_in, d_sa, d_counts, rows, use_v2);
    return kernel::musa::deepseek_v41_w4a8_combine(
        dn, ids.contiguous(), d_rr, route_weights.contiguous(), first_expert_,
        output_bf16);
  }

  // Graph-safe raw forward returning expert-major BF16 [E, cap, H] + route_rows
  // + ids + first_expert for direct Wave 6G musa_w4a8_combine_ar_mhc_custom.
  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t> forward_raw(
      const torch::Tensor& input,
      const torch::Tensor& ids) const {
    const DeepseekV41ProfileRange range("V41/MoE/FP4_routed_raw");
    const torch::Tensor ids_c = ids.contiguous();
    const int64_t rows = input.size(0);
    const bool use_v2 = can_use_v2_routes(ids_c.numel()) && rows <= 128;
    const int64_t align = use_v2 ? 16 : 32;
    auto [d_in, d_sa, d_counts, d_rr] = kernel::musa::deepseek_v41_fp4_dispatch(
        input.contiguous(), ids_c, first_expert_, gate_up_.size(0), align);
    const torch::Tensor dn =
        project_dispatched(d_in, d_sa, d_counts, rows, use_v2);
    return {dn, d_rr, ids_c, first_expert_};
  }

  // Medium-prefill compact masked path: uses FP4-v2 2P+1C when cap <= v2_compact_max_cap
  // and E + num_routes/16 <= 512 (1.30x faster than MATE gm4 at PF<=512), and MATE gm4
  // for larger compact caps <= 256.
  // Accepts BF16 [M, H] or pre-quantized packed UInt8 [M, H + 16].
  // Returns undefined tensor if max expert occupancy > max_cap (caller uses forward_ragged).
  torch::Tensor forward_compact_prefill(const torch::Tensor& input,
                                        const torch::Tensor& ids,
                                        const torch::Tensor& route_weights,
                                        bool output_bf16 = true) const {
    const DeepseekV41ProfileRange range("V41/MoE/FP4_compact_prefill");
    const int64_t cap_lim = compact_cap_limit();
    if (cap_lim < 32) {
      return {};
    }
    auto dispatched = kernel::musa::deepseek_v41_fp4_dispatch_compact(
        prep_fp4_input(input), ids.contiguous(), first_expert_, gate_up_.size(0),
        cap_lim, /*cap_align=*/32);
    if (!dispatched.has_value()) {
      return {};
    }
    return finish_compact_prefill(
        input, ids, route_weights, output_bf16, *dispatched);
  }

  torch::Tensor forward_prefill_auto(const torch::Tensor& input,
                                     const torch::Tensor& ids,
                                     const torch::Tensor& route_weights,
                                     bool output_bf16,
                                     int64_t compact_max_rows) const {
    if (input.size(0) == 0 || input.size(0) > compact_max_rows) {
      return forward_ragged(input, ids, route_weights, output_bf16);
    }
    if (!kernel::musa::deepseek_v41_fp4_prefill_fast_enabled()) {
      torch::Tensor out =
          forward_compact_prefill(input, ids, route_weights, output_bf16);
      if (out.defined()) {
        return out;
      }
      return forward_ragged(input, ids, route_weights, output_bf16);
    }

    const int64_t cap_lim = compact_cap_limit();
    if (cap_lim < 32) {
      return forward_ragged(input, ids, route_weights, output_bf16);
    }
    const torch::Tensor ids_c = ids.contiguous();
    kernel::musa::DeepseekV41Fp4PrefillPlan plan;
    {
      const DeepseekV41ProfileRange range("V41/MoE/FP4_compact_prefill");
      plan = kernel::musa::deepseek_v41_fp4_prefill_plan(
          ids_c, first_expert_, gate_up_.size(0));
      if (plan.max_count <= cap_lim) {
        const auto dispatched =
            kernel::musa::deepseek_v41_fp4_dispatch_compact_from_plan(
                prep_fp4_input(input),
                ids_c,
                plan,
                first_expert_,
                gate_up_.size(0),
                /*cap_align=*/32);
        return finish_compact_prefill(
            input, ids_c, route_weights, output_bf16, dispatched);
      }
    }
    const DeepseekV41ProfileRange range("V41/MoE/FP4_prefill_ragged");
    return kernel::musa::deepseek_v41_fp4_prefill_ragged_experts_from_plan(
        prep_fp4_input(input),
        ids_c,
        route_weights.contiguous(),
        plan,
        gate_up_,
        gate_up_res_,
        gate_up_epi_,
        down_,
        down_res_,
        down_epi_,
        first_expert_,
        limit_,
        mate_dir_,
        output_bf16,
        blk8_interleaved_);
  }

  // Large-prefill ragged path via MATE FP4FP8 gm3 (alignment=256).
  // Accepts BF16 [M, H] or pre-quantized packed UInt8 [M, H + 16].
  torch::Tensor forward_ragged(const torch::Tensor& input,
                               const torch::Tensor& ids,
                               const torch::Tensor& route_weights,
                               bool output_bf16 = false) const {
    const DeepseekV41ProfileRange range("V41/MoE/FP4_prefill_ragged");
    return kernel::musa::deepseek_v41_fp4_prefill_ragged_experts(
        prep_fp4_input(input), ids.contiguous(), route_weights.contiguous(),
        gate_up_, gate_up_res_, gate_up_epi_, down_, down_res_, down_epi_,
        first_expert_, limit_, mate_dir_, output_bf16, blk8_interleaved_);
  }

  // DeepEP-dispatched expert-major BF16 [E, cap, H] -> unweighted BF16 [E, cap, H].
  torch::Tensor forward_dispatched(const torch::Tensor& input,
                                   const torch::Tensor& counts) const {
    const DeepseekV41ProfileRange range("V41/MoE/FP4_deepep_experts");
    auto [q, sa] =
        kernel::musa::deepseek_v41_fp4_quant_dispatched(input, counts);
    const bool use_v2 = v2_fused_decode_ && gate_up_.size(0) <= 96 &&
                        (input.size(1) % 16) == 0 &&
                        (gate_up_.size(0) * (input.size(1) / 16)) <= 512;
    return project_dispatched(q, sa, counts, input.size(1), use_v2);
  }

  int64_t first_expert() const { return first_expert_; }
  int64_t local_expert_count() const { return gate_up_.size(0); }
  bool has_mate_dir() const { return !mate_dir_.empty(); }
  bool has_m32_tail() const { return !m32_so_path_.empty(); }
  bool blk8_interleaved() const { return blk8_interleaved_; }
  bool v2_fused_decode() const { return v2_fused_decode_; }

  static torch::Tensor prep_fp4_input(const torch::Tensor& input) {
    if (input.scalar_type() == torch::kUInt8 && input.dim() == 2) {
      const bool valid_packed_view =
          input.size(0) == 0 ||
          (input.stride(1) == 1 && input.stride(0) >= input.size(1) &&
           (input.stride(0) % 16) == 0 &&
           (reinterpret_cast<uintptr_t>(input.data_ptr()) % 16) == 0);
      if (valid_packed_view) {
        return input;
      }
      return input.clone(torch::MemoryFormat::Contiguous);
    }
    return input.contiguous();
  }

 private:
  int64_t compact_cap_limit() const {
    if (mate_dir_.empty() && (m32_so_path_.empty() || m32_max_cap() <= 0)) {
      return 0;
    }
    static const int64_t compact_max_cap =
        util::get_int_env("XLLM_DSV41_FP4_COMPACT_PREFILL_MAX_CAP", 256);
    return !mate_dir_.empty() ? compact_max_cap
                              : std::min(compact_max_cap, m32_max_cap());
  }

  torch::Tensor finish_compact_prefill(
      const torch::Tensor& input,
      const torch::Tensor& ids,
      const torch::Tensor& route_weights,
      bool output_bf16,
      const kernel::musa::DeepseekV41Fp4Dispatch& dispatched) const {
    const auto& [d_in, d_sa, d_counts, d_rr] = dispatched;
    const int64_t cap = d_in.size(1);
    const bool use_v2 =
        can_use_v2_routes(ids.numel()) && cap <= v2_compact_max_cap();
    LOG_FIRST_N(INFO, 4) << "V41_FP4_COMPACT_PREFILL_ACTIVE rows="
                         << input.size(0) << " cap=" << cap << " packed_fp8="
                         << (input.scalar_type() == torch::kUInt8)
                         << " v2_fused=" << use_v2;
    const torch::Tensor dn =
        project_dispatched(d_in, d_sa, d_counts, cap, use_v2);
    return kernel::musa::deepseek_v41_w4a8_combine(dn,
                                                   ids.contiguous(),
                                                   d_rr,
                                                   route_weights.contiguous(),
                                                   first_expert_,
                                                   output_bf16);
  }

  static std::string get_env_str(const char* name) {
    const char* p = std::getenv(name);
    return (p != nullptr && p[0] != '\0') ? std::string(p) : std::string();
  }

  static int64_t m32_max_cap() {
    static const int64_t v =
        util::get_int_env("XLLM_DSV41_FP4_M32_MAX_CAP", 0);
    return v;
  }

  static double v2_down_input_scale() {
    static const double v = []() {
      const char* p = std::getenv("XLLM_DSV41_FP4_V2_DOWN_INPUT_SCALE");
      return (p != nullptr && p[0] != '\0') ? std::stod(p) : 0.25;
    }();
    return v;
  }

  static int64_t v2_compact_max_cap() {
    static const int64_t v =
        util::get_int_env("XLLM_DSV41_FP4_V2_COMPACT_MAX_CAP", 32);
    return v;
  }

  // Provable upper bound on total 16-row tiles across E experts:
  // sum_e ceil(counts[e]/16) <= E + sum_e floor(counts[e]/16) <= E + num_routes/16.
  // Guarantees we never exceed fp4_v2's MaxMTiles=512 under any routing skew.
  bool can_use_v2_routes(int64_t num_routes) const {
    const int64_t e = gate_up_.size(0);
    return v2_fused_decode_ && e <= 96 && (e + (num_routes / 16)) <= 512;
  }

  static void interleave_gate_up_blk8_inplace(torch::Tensor& w,
                                              torch::Tensor& res,
                                              torch::Tensor& epi) {
    torch::DeviceGuard guard(w.device());
    const int64_t g = w.size(0);
    const int64_t two_i = w.size(1);
    const int64_t half_i = two_i / 2;
    CHECK_EQ(half_i % 8, 0);
    const int64_t nb = half_i / 8;
    const int64_t wk = w.size(2);
    const int64_t rk = res.size(2);
    for (int64_t e = 0; e < g; ++e) {
      auto we = w.select(0, e);
      auto w_new = we.view({2, nb, 8, wk})
                       .permute({1, 0, 2, 3})
                       .contiguous()
                       .view({two_i, wk});
      we.copy_(w_new);
      auto re = res.select(0, e);
      auto r_new = re.view({2, nb, 8, rk})
                       .permute({1, 0, 2, 3})
                       .contiguous()
                       .view({two_i, rk});
      re.copy_(r_new);
      auto ee = epi.select(0, e);
      auto e_new = ee.view({2, nb, 8})
                       .permute({1, 0, 2})
                       .contiguous()
                       .view({two_i});
      ee.copy_(e_new);
    }
  }

  static torch::Tensor pad_residual_16(const torch::Tensor& res) {
    const int64_t cols = res.size(2);
    if ((cols % 16) == 0) {
      return res;
    }
    const int64_t pad_cols = ((cols + 15) / 16) * 16;
    torch::DeviceGuard guard(res.device());
    // Fill padding columns with valid E8M0 byte 127 (2^0 -> LUT bucket 8 in [0..14])
    // so TME 16B loads never index outside fp4_pair_lut[15 * 256].
    torch::Tensor padded = torch::full(
        {res.size(0), res.size(1), pad_cols}, static_cast<uint8_t>(127),
        res.options());
    padded.narrow(2, 0, cols).copy_(res);
    return padded;
  }

  torch::Tensor project_dispatched(const torch::Tensor& d_in,
                                   const torch::Tensor& d_sa,
                                   const torch::Tensor& counts,
                                   int64_t expected_rows,
                                   bool allow_v2 = false) const {
    if (v2_fused_decode_ && allow_v2) {
      const double dn_scale = v2_down_input_scale();
      const torch::Tensor act =
          kernel::musa::deepseek_v41_fp4_v2_masked_gu_swiglu(
              d_in, d_sa, gate_up_, gate_up_res_, gate_up_epi_, counts, limit_,
              dn_scale, v2_gu_so_);
      return kernel::musa::deepseek_v41_fp4_v2_masked_dn(
          act, dn_scale, down_, down_res_, down_epi_, counts, v2_dn_so_);
    }
    const torch::Tensor gu = kernel::musa::deepseek_v41_fp4_masked_gemm(
        d_in, d_sa, gate_up_, gate_up_res_, gate_up_res_p16_, gate_up_epi_,
        counts, mate_dir_, m32_so_path_, expected_rows);
    auto [act, act_sa] = kernel::musa::deepseek_v41_fp4_swiglu_quant_masked(
        gu, counts, limit_, blk8_interleaved_);
    return kernel::musa::deepseek_v41_fp4_masked_gemm(
        act, act_sa, down_, down_res_, down_res_p16_, down_epi_, counts,
        mate_dir_, m32_so_path_, expected_rows);
  }

  torch::Tensor gate_up_;
  torch::Tensor gate_up_res_;
  torch::Tensor gate_up_res_p16_;
  torch::Tensor gate_up_epi_;
  torch::Tensor down_;
  torch::Tensor down_res_;
  torch::Tensor down_res_p16_;
  torch::Tensor down_epi_;
  int64_t first_expert_;
  double limit_;
  std::string mate_dir_;
  std::string m32_so_path_;
  std::string v2_gu_so_;
  std::string v2_dn_so_;
  bool blk8_interleaved_ = false;
  bool v2_fused_decode_ = false;
};

}  // namespace xllm::layer

