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

// FP8 expert-major activations, FP32 group128 scales, valid-row counts and
// the original-route -> expert-row map. Only valid prefixes are initialized.
using DeepseekV41W4A8Dispatch =
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>;

using DeepseekV41W4A8P2cDispatch = std::tuple<torch::Tensor,
                                              torch::Tensor,
                                              torch::Tensor,
                                              torch::Tensor,
                                              torch::Tensor>;

// Wave 8H: Global Power-of-Two-Choices (P2C) EP8 Decode Work-Stealing Dispatch.
// Returns {output[48+S, cap, H], scales[48+S, cap, 1], counts[48+S], route_rows[M, K], mapped_ids[M, K]}.
DeepseekV41W4A8P2cDispatch deepseek_v41_w4a8_dispatch_p2c(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    int64_t my_rank,
    int64_t p2c_slots,
    double static_scale,
    int64_t split_min_cnt = 12);

DeepseekV41W4A8Dispatch deepseek_v41_w4a8_dispatch(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    int64_t first_expert,
    int64_t local_experts,
    double static_scale = 0.0);

// Wide prefill only. Measure the exact expert occupancy before allocating
// the padded buffers. An expert above 512 rows requires the existing tiles.
std::optional<DeepseekV41W4A8Dispatch> deepseek_v41_w4a8_dispatch_compact(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    int64_t first_expert,
    int64_t local_experts,
    double static_scale);

// Wave 8J: Fast Compact Masked Lookup Prefill Dispatch (supports BOTH FP8 packed_fp8 AND BF16!).
// Aligns capacity to 32 up to max_cap (default 256); returns nullopt if max_cnt > max_cap.
std::optional<DeepseekV41W4A8Dispatch> deepseek_v41_w4a8_dispatch_compact_prefill(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    int64_t first_expert,
    int64_t local_experts,
    double static_scale,
    int64_t max_cap = 256);

// Quantize the valid expert-major BF16 prefixes already dispatched by DeepEP.
// Preserve expert/slot order and ignore uninitialized padding. No route weight
// is applied here; DeepEP combine applies it once after the down projection.
// Counts must come from the dispatcher and lie in [0, padded_capacity].
std::pair<torch::Tensor, torch::Tensor> deepseek_v41_w4a8_quant_dispatched(
    const torch::Tensor& input,
    const torch::Tensor& counts,
    double static_scale = 0.0);

std::pair<torch::Tensor, torch::Tensor> deepseek_v41_w4a8_swiglu_quant(
    const torch::Tensor& gate_up,
    const torch::Tensor& counts,
    double limit,
    double static_scale = 0.0,
    bool valid_prefix = false);

std::pair<torch::Tensor, torch::Tensor>
deepseek_v41_w4a8_swiglu_quant_prefill_parallel(const torch::Tensor& gate_up,
                                                const torch::Tensor& counts,
                                                double limit,
                                                double static_scale);

// Wave 9Z-1: Zero-Sync Ragged Decode W4A8 returning [1, total, H] + flat route_rows + zero_ids + first_exp=0
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t>
deepseek_v41_w4a8_forward_raw_ragged_decode(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_scale,
    const torch::Tensor& down,
    const torch::Tensor& down_scale,
    int64_t first_expert,
    double input_scale,
    double activation_scale,
    double limit);

torch::Tensor deepseek_v41_w4a8_combine(const torch::Tensor& expert_output,
                                        const torch::Tensor& expert_ids,
                                        const torch::Tensor& route_rows,
                                        const torch::Tensor& route_weights,
                                        int64_t first_expert,
                                        bool output_bf16 = false);

torch::Tensor deepseek_v41_w4a8_masked_gemm(const torch::Tensor& input,
                                            const torch::Tensor& input_scale,
                                            const torch::Tensor& weight,
                                            const torch::Tensor& weight_scale,
                                            const torch::Tensor& counts,
                                            const std::string& library_path,
                                            bool per_token_scale = false,
                                            bool allow_small_tile = true,
                                            int small_tile_mode = 0);

// Wave 9P: Pre-allocate static constant FP32 scale buffer outside MUSA graph capture.
void deepseek_v41_w4a8_prewarm_const_scale(const torch::Device& device,
                                           double scale_val);
void deepseek_v41_w4a8_prewarm_zero_ids(const torch::Device& device);

// Wave 9P: Fused W4A8 masked gate_up GEMM + BF16-exact SwiGLU + HW FP8 quant.
// Requires blk8-interleaved gate_up weights and static down_input_scale > 0.
// Returns std::nullopt if shape or env library does not match (caller falls back).
std::optional<std::pair<torch::Tensor, torch::Tensor>>
deepseek_v41_w4a8_masked_gemm_swiglu_fp8(const torch::Tensor& input,
                                         const torch::Tensor& input_scale,
                                         const torch::Tensor& weight,
                                         const torch::Tensor& weight_scale,
                                         const torch::Tensor& counts,
                                         double limit,
                                         double down_input_scale,
                                         int small_tile_mode = 0);

torch::Tensor deepseek_v41_ragged_s4fp8_gemm(const torch::Tensor& input,
                                             const torch::Tensor& input_scale,
                                             const torch::Tensor& weight,
                                             const torch::Tensor& weight_scale,
                                             const torch::Tensor& labels,
                                             const std::string& directory);

torch::Tensor deepseek_v41_ragged_s4fp8_gemm(const torch::Tensor& input,
                                             const torch::Tensor& input_scale,
                                             const torch::Tensor& weight,
                                             const torch::Tensor& weight_scale,
                                             const torch::Tensor& labels,
                                             const std::string& directory,
                                             int64_t alignment,
                                             const torch::Tensor& live_m = torch::Tensor(),
                                             const torch::Tensor& out_buf = torch::Tensor());

// Wave 9S-1 + 9W: Fused ragged W4A8 gate_up + BF16-exact SwiGLU + HW FP8 quant (optional zero-sync live_m!).
torch::Tensor deepseek_v41_ragged_s4fp8_gemm_swiglu_fp8(
    const torch::Tensor& input,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    const torch::Tensor& labels,
    double limit,
    double down_input_scale,
    int64_t alignment,
    const torch::Tensor& live_m = torch::Tensor(),
    const torch::Tensor& out_buf = torch::Tensor());

torch::Tensor deepseek_v41_pack_gather_fp8(const torch::Tensor& input,
                                           double input_scale);

// Sender-side FP8-packed DP MoE AllGather (100% bit-exact with static_scale):
// packs FP8 activations [hidden] + FP32 route_weights [topk] + INT64 ids [topk]
// into 16-byte aligned rows (5200 B/row for H=5120, topk=6; 1.98x smaller than BF16).
torch::Tensor deepseek_v41_dp_pack_moe_inputs_fp8(
    const torch::Tensor& input,
    const torch::Tensor& route_weights,
    const torch::Tensor& expert_ids,
    double static_scale);

// Wave 6P-1: Pack pre-quantized FP8 input [rows, hidden] (uint8) + gate
// weights [rows, topk] (f32) + expert ids [rows, topk] (i64, stored as i32)
// into a single 16-byte-aligned uint8 buffer for 1 pure-MCCL AllGather.
torch::Tensor deepseek_v41_prefill_pack_fp8_gate_u8(
    const torch::Tensor& fp8_u8,
    const torch::Tensor& route_weights,
    const torch::Tensor& expert_ids);

// Wave 6P-1: Unpack AllGathered [total_rows, row_stride] uint8 buffer back into
// {input_u8 [total_rows, hidden], weights_f32 [total_rows, topk], ids_i64 [total_rows, topk]}.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_prefill_unpack_fp8_gate_u8(
    const torch::Tensor& packed_all,
    int64_t hidden,
    int64_t topk);

// Fused unpack + expert dispatch directly from FP8-packed AllGather buffer
// using vectorized uint4 copies (eliminates unpack kernel + 7x redundant quant).
std::tuple<DeepseekV41W4A8Dispatch, torch::Tensor, torch::Tensor>
deepseek_v41_w4a8_dispatch_packed_fp8(const torch::Tensor& packed_global,
                                      int64_t hidden,
                                      int64_t topk,
                                      int64_t first_expert,
                                      int64_t local_experts,
                                      double static_scale);

torch::Tensor deepseek_v41_prefill_ragged_experts(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_scale,
    const torch::Tensor& down,
    const torch::Tensor& down_scale,
    int64_t first,
    double input_scale,
    double activation_scale,
    double limit,
    const std::string& directory,
    bool output_bf16 = false,
    int64_t token_parity = -1);

// W4-A: Count global expert histogram [num_experts] int32 on GPU.
torch::Tensor deepseek_v41_count_global_experts(const torch::Tensor& ids,
                                                int64_t num_experts);

// W4-A: Local ragged prefill experts with 48-bit skip_mask (skips experts
// offloaded to the 8-way broadcast-split pass; retains m256 alignment).
torch::Tensor deepseek_v41_prefill_ragged_experts_masked(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_scale,
    const torch::Tensor& down,
    const torch::Tensor& down_scale,
    int64_t first,
    double input_scale,
    double activation_scale,
    double limit,
    const std::string& directory,
    bool output_bf16,
    uint64_t skip_mask,
    int64_t known_total = -1);

// W4-A: Broadcast-split ragged prefill experts for K hot experts using
// expert_map [384] -> [0..K-1] or -1, strided token filter (tok % 8 == token_rem),
// accumulating directly in-place into BF16 output [N, H].
void deepseek_v41_prefill_ragged_experts_mapped_add(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_scale,
    const torch::Tensor& down,
    const torch::Tensor& down_scale,
    const torch::Tensor& expert_map,
    int64_t token_rem,
    int64_t alignment,
    double input_scale,
    double activation_scale,
    double limit,
    const std::string& directory,
    torch::Tensor& output_bf16,
    int64_t known_total = -1);

// W4.3: Combined [2, num_experts] int32 counts:
// row 0 = global route count per expert, row 1 = count where (tok & 7) == token_rem.
torch::Tensor deepseek_v41_count_global_and_rem_experts(const torch::Tensor& ids,
                                                        int64_t token_rem,
                                                        int64_t num_experts);

// W4.3: Single-pass unified m256 ragged prefill across [48 local + hot cache] experts.
// expert_map[g]: -1 => skip; bit 30 (0x40000000) set => only process (tok & 7) == token_rem;
// lower 30 bits => slot index in [0, gate_up.size(0)).
// known_total >= 0 skips the .item() D2H sync completely!
torch::Tensor deepseek_v41_prefill_ragged_experts_unified(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_scale,
    const torch::Tensor& down,
    const torch::Tensor& down_scale,
    const torch::Tensor& expert_map,
    int64_t token_rem,
    int64_t alignment,
    double input_scale,
    double activation_scale,
    double limit,
    const std::string& directory,
    bool output_bf16,
    int64_t known_total);

// Bitwise-exact in-place BF16 + BF16 -> BF16 with FP32 register accumulation:
// dst[i] = bf16(float(dst[i]) + float(addend[i])).
void deepseek_v41_bf16_add_fp32_inplace(torch::Tensor& dst,
                                        const torch::Tensor& addend);

// Wave 5K-2: Custom persistent pure-MUSA INT4 W4A8 decode kernel (M <= 24, 0 padding, 100% MUSA-Graph safe!)
torch::Tensor deepseek_v41_w4a8_decode_fast_int4(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& route_weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_up_scale,
    const torch::Tensor& down,
    const torch::Tensor& down_scale,
    int64_t first_expert,
    double gate_up_input_scale,
    double down_input_scale,
    double limit,
    bool output_bf16);

// Wave 8B: Compact MP31 Hardware BF16-WMMA (m8n16k16) Zero-Subtraction INT4 MoE!
// TileM=16 (skips second 8-row tile when bc<=8), L2-pinned grid (tile on bx, col on by),
// fused gate+up+SwiGLU, deterministic group-128 sum bias cancel (-136*sum_x), zero atomics.
torch::Tensor deepseek_v41_w4a8_decode_wmma_int4(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& route_weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_up_scale,
    const torch::Tensor& down,
    const torch::Tensor& down_scale,
    int64_t first_expert,
    double gate_up_input_scale,
    double down_input_scale,
    double limit,
    bool output_bf16);

}  // namespace xllm::kernel::musa
