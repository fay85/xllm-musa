/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>

namespace xllm::kernel::musa {

void deepseek_v41_engram_cpu_lut_gather_2layers(const torch::Tensor& hashes,
                                                const torch::Tensor& weight0,
                                                const torch::Tensor& scales0,
                                                int64_t row_start0,
                                                const torch::Tensor& weight1,
                                                const torch::Tensor& scales1,
                                                int64_t row_start1,
                                                torch::Tensor out0,
                                                torch::Tensor out1);

int64_t deepseek_v41_engram_cpu_lut_gather_2layers_start(
    const torch::Tensor& hashes,
    const torch::Tensor& weight0,
    const torch::Tensor& scales0,
    int64_t row_start0,
    const torch::Tensor& weight1,
    const torch::Tensor& scales1,
    int64_t row_start1);

void deepseek_v41_engram_cpu_lut_gather_layer_finish(int64_t handle,
                                                     int64_t layer_idx,
                                                     torch::Tensor out);

void deepseek_v41_engram_cpu_lut_gather_cancel(int64_t handle);

void deepseek_v41_w6r_engram_tree_q6_refresh(
    const torch::Tensor& ids,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    const torch::Tensor& history,
    const torch::Tensor& token_map,
    const torch::Tensor& multipliers,
    const torch::Tensor& primes,
    const torch::Tensor& offsets,
    const std::optional<torch::Tensor>& lookback,
    const std::optional<torch::Tensor>& lookback_positions,
    int64_t pad_id,
    int64_t head_start,
    int64_t page_size,
    const torch::Tensor& weight0,
    const torch::Tensor& scales0,
    int64_t row_start0,
    const torch::Tensor& weight1,
    const torch::Tensor& scales1,
    int64_t row_start1,
    torch::Tensor hashes,
    torch::Tensor active,
    torch::Tensor mapped,
    torch::Tensor slots,
    torch::Tensor out0,
    torch::Tensor out1);

void deepseek_v41_w6r_q6_replay_prepare(
    const torch::Tensor& ids,
    torch::Tensor dst_tokens,
    const torch::Tensor& positions,
    torch::Tensor dst_positions,
    const torch::Tensor& src_swa_table,
    torch::Tensor dst_swa_table,
    int64_t prev_swa_cols,
    const std::optional<torch::Tensor>& src_c1_table,
    const std::optional<torch::Tensor>& dst_c1_table,
    int64_t prev_c1_cols,
    const std::optional<torch::Tensor>& src_c2_table,
    const std::optional<torch::Tensor>& dst_c2_table,
    int64_t prev_c2_cols,
    const torch::Tensor& history,
    const torch::Tensor& token_map,
    const torch::Tensor& multipliers,
    const torch::Tensor& primes,
    const torch::Tensor& offsets,
    const std::optional<torch::Tensor>& lookback,
    const std::optional<torch::Tensor>& lookback_positions,
    int64_t pad_id,
    int64_t head_start,
    int64_t page_size,
    const torch::Tensor& weight0,
    const torch::Tensor& scales0,
    int64_t row_start0,
    const torch::Tensor& weight1,
    const torch::Tensor& scales1,
    int64_t row_start1,
    torch::Tensor hashes,
    torch::Tensor active,
    torch::Tensor mapped,
    torch::Tensor slots,
    torch::Tensor out0,
    torch::Tensor out1,
    bool fuse_branch_a_history);

void deepseek_v41_engram_decode_prepare_async_start(
    const torch::Tensor& ids,
    torch::Tensor dst_tokens,
    const torch::Tensor& positions,
    torch::Tensor dst_positions,
    const torch::Tensor& src_swa_table,
    torch::Tensor dst_swa_table,
    int64_t prev_swa_cols,
    const std::optional<torch::Tensor>& src_comp0_table,
    const std::optional<torch::Tensor>& dst_comp0_table,
    int64_t prev_comp0_cols,
    const std::optional<torch::Tensor>& src_comp1_table,
    const std::optional<torch::Tensor>& dst_comp1_table,
    int64_t prev_comp1_cols,
    const torch::Tensor& history,
    const torch::Tensor& token_map,
    const torch::Tensor& multipliers,
    const torch::Tensor& primes,
    const torch::Tensor& offsets,
    const std::optional<torch::Tensor>& lookback,
    const std::optional<torch::Tensor>& lookback_positions,
    int64_t pad_id,
    int64_t head_start,
    int64_t page_size,
    torch::Tensor hashes,
    torch::Tensor active,
    torch::Tensor mapped,
    torch::Tensor slots,
    torch::Tensor expected_seq,
    bool fuse_branch_a_history);

// Ordering contract: must be called on the same compute_stream immediately
// after submitting the consumer replay/kernels that read out0/out1/ready_flags
// so prev_replay_done protects the next step's H2D overwrite.
void deepseek_v41_engram_decode_prepare_async_finish(
    const torch::Tensor& weight0,
    const torch::Tensor& scales0,
    int64_t row_start0,
    const torch::Tensor& weight1,
    const torch::Tensor& scales1,
    int64_t row_start1,
    torch::Tensor out0,
    torch::Tensor out1,
    torch::Tensor ready_flags,
    bool enable_decode_parallel = false);

// Non-blocking host cleanup when consumer submission fails after async_start.
void deepseek_v41_engram_decode_prepare_async_abort(
    const torch::Tensor& expected_seq);

}  // namespace xllm::kernel::musa
