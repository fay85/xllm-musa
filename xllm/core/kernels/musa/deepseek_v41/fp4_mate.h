/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

namespace xllm::kernel::musa {

// Expert-major FP8 activations [E, cap, H], per-token FP32 scales [E, cap, 1],
// valid-row counts [E], and original-route -> expert-row map [M, topk].
using DeepseekV41Fp4Dispatch =
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>;

// Per-token dynamic FP8 E4M3 quantization:
//   input  : BF16 [M, K] (K % 8 == 0)
//   returns: {q_fp8 [M, K] (Float8_e4m3fn), scale_a [M, 1] (Float32)}
std::pair<torch::Tensor, torch::Tensor> deepseek_v41_fp4_per_token_quant_fp8(
    const torch::Tensor& input);

// Per-token dynamic FP8 quant packed into 16B-aligned UInt8 [M, K + 16]
// (bytes [0..K) = Float8_e4m3fn, bytes [K..K+4) = float32 scale) for 2x smaller
// prefill EP AllGather + zero redundant post-AG quantization.
torch::Tensor deepseek_v41_fp4_pack_gather_fp8(const torch::Tensor& input);

// Append FP32 weights and Int32 expert IDs, each padded to 16 bytes.
// Dispatch accepts the [M, H + 16] prefix with the full row stride.
torch::Tensor deepseek_v41_fp4_pack_gather_fp8_gate_u8(
    const torch::Tensor& input,
    const torch::Tensor& route_weights,
    const torch::Tensor& expert_ids);

// Read only the gate metadata, returning FP32 weights and Int64 expert IDs.
std::pair<torch::Tensor, torch::Tensor>
deepseek_v41_fp4_unpack_gate_from_packed_u8(const torch::Tensor& packed_all,
                                            int64_t hidden,
                                            int64_t topk);

// Graph-safe masked dispatch + per-token dynamic FP8 quantization.
// Accepts BF16 [M, H] or pre-quantized packed UInt8 [M, H + 16].
// Allocates fixed capacity = align_up(M, cap_align) with zero D2H sync.
DeepseekV41Fp4Dispatch deepseek_v41_fp4_dispatch(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    int64_t first_expert,
    int64_t local_experts,
    int64_t cap_align = 32);

bool deepseek_v41_fp4_prefill_fast_enabled();

// One route count and one host read serve either prefill layout.
// Strictly one-shot: bound to a route source, device, and expert range, and
// invalidated upon consumption by either compact or ragged dispatch.
struct DeepseekV41Fp4PrefillPlan {
  DeepseekV41Fp4PrefillPlan() = default;
  DeepseekV41Fp4PrefillPlan(const DeepseekV41Fp4PrefillPlan&) = delete;
  DeepseekV41Fp4PrefillPlan& operator=(const DeepseekV41Fp4PrefillPlan&) =
      delete;
  DeepseekV41Fp4PrefillPlan(DeepseekV41Fp4PrefillPlan&&) noexcept = default;
  DeepseekV41Fp4PrefillPlan& operator=(DeepseekV41Fp4PrefillPlan&&) noexcept =
      default;

  torch::Tensor counts;     // [E] int32
  torch::Tensor links;      // [M * topk] int32, local slots or -1
  torch::Tensor offsets;    // [E + 2] int32, ending in total_padded and max_count
  torch::Tensor route_ids;  // Bound contiguous [M, topk] int64 route source
  int32_t total_padded = 0;
  int32_t max_count = 0;
  int64_t first_expert = -1;
  int64_t local_experts = 0;
  int64_t rows = 0;
  int64_t topk = 0;
  torch::Device device = torch::kCPU;
  bool consumed = false;
};

DeepseekV41Fp4PrefillPlan deepseek_v41_fp4_prefill_plan(
    const torch::Tensor& ids,
    int64_t first_expert,
    int64_t local_experts);

// Strictly one-shot: consumes plan and invalidates it after compact dispatch.
DeepseekV41Fp4Dispatch deepseek_v41_fp4_dispatch_compact_from_plan(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    DeepseekV41Fp4PrefillPlan& plan,
    int64_t first_expert,
    int64_t local_experts,
    int64_t cap_align = 32);

// Medium-prefill compact masked dispatch + per-token dynamic FP8 quantization.
// Accepts BF16 [M, H] or pre-quantized packed UInt8 [M, H + 16].
// Measures exact max expert occupancy on GPU; returns nullopt if max_cnt > max_cap,
// otherwise aligns capacity to cap_align (default 32).
std::optional<DeepseekV41Fp4Dispatch> deepseek_v41_fp4_dispatch_compact(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    int64_t first_expert,
    int64_t local_experts,
    int64_t max_cap = 128,
    int64_t cap_align = 32);

// Graph-safe masked SwiGLU (clamped by limit) + per-token dynamic FP8 quant.
//   gate_up: BF16 [E, cap, 2*I] (standard [g, u] or blk8-interleaved)
//   counts : Int32 [E]
//   returns: {act_fp8 [E, cap, I], act_scale [E, cap, 1]}
std::pair<torch::Tensor, torch::Tensor> deepseek_v41_fp4_swiglu_quant_masked(
    const torch::Tensor& gate_up,
    const torch::Tensor& counts,
    double limit,
    bool blk8_interleaved = false);

// Masked FP4xFP8 grouped GEMM (M32 native_fp4 tail when eligible, else MATE gm4):
//   input          : Float8_e4m3fn [E, cap, K]
//   input_scale    : Float32       [E, cap, 1]
//   weight         : Int8          [E, N, K/2]
//   weight_res     : UInt8         [E, N, K/32]         (unpadded, for MATE gm4)
//   weight_res_p16 : UInt8         [E, N, ceil16(K/32)] (16B-padded, for M32 tail)
//   weight_epi     : Float32       [E, N]               (2D FP32 epilogue)
//   counts         : Int32         [E]
//   returns        : BFloat16      [E, cap, N]
torch::Tensor deepseek_v41_fp4_masked_gemm(
    const torch::Tensor& input,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_res,
    const torch::Tensor& weight_res_p16,
    const torch::Tensor& weight_epi,
    const torch::Tensor& counts,
    const std::string& mate_dir,
    const std::string& m32_so_path,
    int64_t expected_tokens_per_expert = 0);

// Ragged FP4xFP8 grouped GEMM via MATE gm3 (alignment_m = 256):
//   input      : Float8_e4m3fn [M_pad, K] (M_pad % 256 == 0)
//   input_scale: Float32       [M_pad, 1]
//   weight     : Int8          [E, N, K/2]
//   weight_res : UInt8         [E, N, K/32]
//   weight_epi : Float32       [E, N]
//   labels     : Int32         [M_pad] (expert id in [0, E), -1 for padding)
//   returns    : BFloat16      [M_pad, N]
torch::Tensor deepseek_v41_fp4_ragged_gemm(
    const torch::Tensor& input,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_res,
    const torch::Tensor& weight_epi,
    const torch::Tensor& labels,
    const std::string& mate_dir);

// Full ragged prefill MoE pass for native FP4 experts (MATE gm3, alignment=256):
// accepts BF16 [M, H] or pre-quantized packed UInt8 [M, H + 16].
torch::Tensor deepseek_v41_fp4_prefill_ragged_experts(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_res,
    const torch::Tensor& gate_epi,
    const torch::Tensor& down,
    const torch::Tensor& down_res,
    const torch::Tensor& down_epi,
    int64_t first_expert,
    double limit,
    const std::string& mate_dir,
    bool output_bf16 = false,
    bool blk8_interleaved = false);

// Ragged scatter replaces the local slots in plan.links with absolute rows.
torch::Tensor deepseek_v41_fp4_prefill_ragged_experts_from_plan(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    DeepseekV41Fp4PrefillPlan& plan,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_res,
    const torch::Tensor& gate_epi,
    const torch::Tensor& down,
    const torch::Tensor& down_res,
    const torch::Tensor& down_epi,
    int64_t first_expert,
    double limit,
    const std::string& mate_dir,
    bool output_bf16 = false,
    bool blk8_interleaved = false);

// Quantize DeepEP-dispatched expert-major BF16 [E, cap, H] with per-token FP8.
std::pair<torch::Tensor, torch::Tensor> deepseek_v41_fp4_quant_dispatched(
    const torch::Tensor& input,
    const torch::Tensor& counts);

// Optional SGLang v0.5.22 staged musa_routed_swiglu.so TVM-FFI entry point
// (enabled via XLLM_DSV41_FP4_ROUTED_SWIGLU_SO for N=2304, limit=10.0).
bool deepseek_v41_fp4_try_routed_swiglu_so(const torch::Tensor& src_bf16,
                                           torch::Tensor& out_q_fp8,
                                           torch::Tensor& out_s_f32,
                                           double limit);

// FP4-v2 2P+1C Warp-Specialized Masked Fused Gate+Up GEMM + Clamped SwiGLU + FP8 Quant:
//   input       : Float8_e4m3fn [E, cap, 5120]
//   input_scale : Float32       [E, cap, 1]
//   weight      : Int8/UInt8    [E, 4608, 2560] (blk8-interleaved E2M1)
//   weight_res  : UInt8         [E, 4608, 160]  (blk8-interleaved factored res_e8m0)
//   weight_epi  : Float32       [E, 4608]       (blk8-interleaved FP32 epilogue)
//   counts      : Int32         [E]
//   returns     : Float8_e4m3fn [E, cap, 2304]  (pre-scaled by 1/down_input_scale)
torch::Tensor deepseek_v41_fp4_v2_masked_gu_swiglu(
    const torch::Tensor& input,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_res,
    const torch::Tensor& weight_epi,
    const torch::Tensor& counts,
    double limit,
    double down_input_scale,
    const std::string& gu_so_path);

// FP4-v2 2P+1C Warp-Specialized Masked Down GEMM:
//   input            : Float8_e4m3fn [E, cap, 2304]
//   down_input_scale : scalar FP32 scale (e.g. 0.25)
//   weight           : Int8/UInt8    [E, 5120, 1152] (RAW E2M1)
//   weight_res       : UInt8         [E, 5120, 72]   (factored res_e8m0)
//   weight_epi       : Float32       [E, 5120]       (FP32 epilogue)
//   counts           : Int32         [E]
//   returns          : BFloat16      [E, cap, 5120]
torch::Tensor deepseek_v41_fp4_v2_masked_dn(
    const torch::Tensor& input,
    double down_input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_res,
    const torch::Tensor& weight_epi,
    const torch::Tensor& counts,
    const std::string& dn_so_path);

// Pre-loads FP4-v2 .so symbols, MP count, and scalar down_input_scale tensor on
// eager allocator prior to MUSA Graph capture. Empty paths resolve from the
// AOT-bundled musa_ops operator (kDsv41Fp4V4FastUri).
void deepseek_v41_fp4_v2_warmup(const torch::Device& dev,
                                double down_input_scale,
                                const std::string& gu_so_path = "",
                                const std::string& dn_so_path = "");

// Returns true if FP4-v4 fused decode kernels are available via either explicit
// .so overrides or the AOT-bundled musa_ops package.
bool deepseek_v41_fp4_v2_available(const std::string& gu_so_path = "",
                                   const std::string& dn_so_path = "");

// Graph-safe single-call native MXFP4 decode raw forward:
// dispatches BF16 [M, H] tokens, runs FP4-v4 fused GU+SwiGLU + DN (or MATE gm4
// fallback), and returns {down [E, cap, H] BF16, route_rows [M, topk] Int32,
// expert_ids_c [M, topk] Int64, first_expert} for direct w4a8_combine or
// fused_w4a8_combine_ar_mhc.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t>
deepseek_v41_fp4_forward_raw_decode(const torch::Tensor& input,
                                    const torch::Tensor& expert_ids,
                                    const torch::Tensor& gate_up,
                                    const torch::Tensor& gate_res,
                                    const torch::Tensor& gate_epi,
                                    const torch::Tensor& down,
                                    const torch::Tensor& down_res,
                                    const torch::Tensor& down_epi,
                                    int64_t first_expert,
                                    double limit,
                                    double down_input_scale,
                                    const std::string& gu_so_path = "",
                                    const std::string& dn_so_path = "",
                                    const std::string& mate_dir = "",
                                    const std::string& m32_so_path = "",
                                    bool blk8_interleaved = true);

// Native MXFP4 prefill auto-dispatch combining PR #15 zero-copy packed_u8 views
// and PR #16 single-sync DeepseekV41Fp4PrefillPlan (compact v2/gm4 vs ragged
// gm3 + fast BF16 combine). Optional output_row_align zero-pads output rows to
// a multiple of output_row_align for direct reduce_scatter.
torch::Tensor deepseek_v41_fp4_forward_prefill_auto(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    const torch::Tensor& route_weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_res,
    const torch::Tensor& gate_epi,
    const torch::Tensor& down,
    const torch::Tensor& down_res,
    const torch::Tensor& down_epi,
    int64_t first_expert,
    double limit,
    double down_input_scale,
    const std::string& mate_dir,
    const std::string& gu_so_path = "",
    const std::string& dn_so_path = "",
    const std::string& m32_so_path = "",
    bool output_bf16 = true,
    bool blk8_interleaved = true,
    int64_t compact_max_rows = 8192,
    int64_t output_row_align = 1);

}  // namespace xllm::kernel::musa

