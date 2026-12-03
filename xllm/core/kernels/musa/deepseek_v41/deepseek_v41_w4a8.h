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

// Wide prefill only. Measure the exact expert occupancy before allocating
// the padded buffers. An expert above 512 rows requires the existing tiles.
std::optional<DeepseekV41W4A8Dispatch> deepseek_v41_w4a8_dispatch_compact(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    int64_t first_expert,
    int64_t local_experts,
    double static_scale);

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
                                            bool per_token_scale = false);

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
                                             int64_t alignment);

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

// Fused unpack + expert dispatch directly from FP8-packed AllGather buffer
// using vectorized uint4 copies (eliminates unpack kernel + 7x redundant quant).
std::tuple<DeepseekV41W4A8Dispatch, torch::Tensor, torch::Tensor>
deepseek_v41_w4a8_dispatch_packed_fp8(const torch::Tensor& packed_global,
                                      int64_t hidden,
                                      int64_t topk,
                                      int64_t first_expert,
                                      int64_t local_experts,
                                      double static_scale);

// Round 32 (sglang #45472 host-sync family): pre-launched ragged metadata
// with an asynchronous readback of the segmented-expert row total. The
// begin() entry launches the route-count and offset-prefix kernels plus a
// pinned async D2H of the final offset — all strictly downstream of the
// router ids only — so a caller can hoist it ahead of stream joins the
// chain does not depend on (the EP all-gather join in the partitioned
// prefill). ragged_metadata_total() then blocks the host on just the
// copy's event (the producing chain) instead of the .item() full-stream
// drain. Device buffers are the exact-size ragged metadata the baseline
// already allocated; the readback is a small pinned host slot (no
// worst-case sizing, so the Round 24 tensor-inflation failure mode cannot
// recur). A null readback keeps the legacy .item() sync path.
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
int32_t deepseek_v41_ragged_metadata_total(
    DeepseekV41RaggedMetadata& metadata);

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
    DeepseekV41RaggedMetadata* metadata = nullptr);

// Bitwise-exact in-place BF16 + BF16 -> BF16 with FP32 register accumulation:
// dst[i] = bf16(float(dst[i]) + float(addend[i])).
void deepseek_v41_bf16_add_fp32_inplace(torch::Tensor& dst,
                                        const torch::Tensor& addend);

}  // namespace xllm::kernel::musa
