/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

namespace xllm::kernel::musa {

// FP8 expert-major activations, FP32 group128 scales, valid-row counts and
// the original-route -> expert-row map. Only valid prefixes are initialized.
using DeepseekV41W4A8Dispatch =
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>;

DeepseekV41W4A8Dispatch deepseek_v41_w4a8_dispatch(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    int64_t first_expert,
    int64_t local_experts,
    double static_scale = 0.0);

std::pair<torch::Tensor, torch::Tensor> deepseek_v41_w4a8_swiglu_quant(
    const torch::Tensor& gate_up,
    const torch::Tensor& counts,
    double limit,
    double static_scale = 0.0,
    bool valid_prefix = false);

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
                                            bool allow_small_tile = false,
                                            int64_t small_tile_mode = 0);

void deepseek_v41_w4a8_prewarm_const_scale(const torch::Device& device,
                                           double scale_val);

void deepseek_v41_w4a8_prewarm_ragged_const_scale(const torch::Device& device,
                                                  double scale_val);

std::optional<std::pair<torch::Tensor, torch::Tensor>>
deepseek_v41_w4a8_masked_gemm_swiglu_fp8(const torch::Tensor& input,
                                         const torch::Tensor& input_scale,
                                         const torch::Tensor& weight,
                                         const torch::Tensor& weight_scale,
                                         const torch::Tensor& counts,
                                         double limit,
                                         double down_input_scale,
                                         int64_t small_tile_mode = 0);

torch::Tensor deepseek_v41_ragged_s4fp8_gemm_swiglu_fp8(
    const torch::Tensor& input,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    const torch::Tensor& labels,
    double limit,
    double down_input_scale,
    int64_t alignment = 16,
    const torch::Tensor& live_m = torch::Tensor(),
    const torch::Tensor& out_buf = torch::Tensor());

torch::Tensor deepseek_v41_ragged_s4fp8_gemm(
    const torch::Tensor& input,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    const torch::Tensor& labels,
    const std::string& directory,
    int64_t alignment = 128,
    const torch::Tensor& live_m = torch::Tensor(),
    const torch::Tensor& out_buf = torch::Tensor());

void deepseek_v41_w4a8_prewarm_zero_ids(const torch::Device& device);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t>
deepseek_v41_w4a8_forward_raw_ragged_decode(const torch::Tensor& input,
                                            const torch::Tensor& expert_ids,
                                            const torch::Tensor& gate_up,
                                            const torch::Tensor& gate_scale,
                                            const torch::Tensor& down,
                                            const torch::Tensor& down_scale,
                                            int64_t first_expert,
                                            double input_scale,
                                            double activation_scale,
                                            double limit);

torch::Tensor deepseek_v41_prefill_pack_fp8_gate_u8(
    const torch::Tensor& fp8_u8,
    const torch::Tensor& route_weights,
    const torch::Tensor& expert_ids);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_prefill_unpack_fp8_gate_u8(const torch::Tensor& packed_all,
                                        int64_t hidden,
                                        int64_t topk);

torch::Tensor deepseek_v41_pack_gather_fp8(const torch::Tensor& input,
                                           double input_scale);

struct DeepseekV41RaggedMetadata {
  torch::Tensor counts;   // [local_experts] i32 route counts (zeroed)
  torch::Tensor offsets;  // [local_experts + 1] i32 aligned segment offsets
  torch::Tensor links;    // [rows, topk] i32 route -> segment row links
  // Opaque guard owning a pooled pinned host slot + MUSA event; released
  // back to the pool when the last owner drops the metadata.
  std::shared_ptr<void> readback;
};

DeepseekV41RaggedMetadata deepseek_v41_prefill_ragged_metadata_begin(
    const torch::Tensor& ids,
    int64_t first,
    int64_t local_experts,
    int64_t width,
    int64_t inner);

// Host blocks on the readback event (counts/offsets/D2H chain only), then
// reads the pinned slot. Requires a metadata produced by begin().
int32_t deepseek_v41_ragged_metadata_total(DeepseekV41RaggedMetadata& metadata);

// Handle-based wrappers exposing asynchronous ragged metadata overlap to
// Python callers. The caller must always pair begin_handle with finish_handle.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t>
deepseek_v41_prefill_ragged_metadata_begin_handle(const torch::Tensor& ids,
                                                  int64_t first,
                                                  int64_t local_experts,
                                                  int64_t width,
                                                  int64_t inner);

int64_t deepseek_v41_prefill_ragged_metadata_finish_handle(int64_t handle);

torch::Tensor deepseek_v41_prefill_ragged_experts_prepared(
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
    const torch::Tensor& counts,
    const torch::Tensor& offsets,
    const torch::Tensor& links,
    int64_t precomputed_total,
    int64_t output_row_align = 1);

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
    DeepseekV41RaggedMetadata* metadata = nullptr,
    int64_t output_row_align = 1);

// Bitwise-exact in-place BF16 + BF16 -> BF16 with FP32 register accumulation:
// dst[i] = bf16(float(dst[i]) + float(addend[i])).
void deepseek_v41_bf16_add_fp32_inplace(torch::Tensor& dst,
                                        const torch::Tensor& addend);

}  // namespace xllm::kernel::musa
