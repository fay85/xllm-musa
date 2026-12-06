/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <tuple>

namespace xllm::kernel::musa {

// Pool completed ratio-2 pairs before parking this chunk's unfinished tail.
// Values/scores/state stay FP32; the pooled latent rounds once to BF16.
std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_pair_pool(
    const torch::Tensor& values,
    const torch::Tensor& scores,
    const torch::Tensor& table,
    torch::Tensor& value_state,
    torch::Tensor& score_state,
    int64_t start,
    int64_t block_size);

// C1 decode with GPU position. The caller must select a graph whose
// closes_pair matches position % 2 == 1; no device-to-host read occurs here.
std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_pair_pool_decode(
    const torch::Tensor& values,
    const torch::Tensor& scores,
    const torch::Tensor& table,
    torch::Tensor& value_state,
    torch::Tensor& score_state,
    const torch::Tensor& position,
    bool closes_pair,
    int64_t block_size);

// Fixed 1..6-row verification. Only start parity is a host graph-bucket key;
// consecutive absolute positions stay on the device across replays.
std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_pair_pool_verify(
    const torch::Tensor& values,
    const torch::Tensor& scores,
    const torch::Tensor& table,
    torch::Tensor& value_state,
    torch::Tensor& score_state,
    const torch::Tensor& positions,
    bool starts_odd,
    int64_t block_size);

// W6J-2: Single-launch float4 batched pair_pool + exact BF16-rounded RMSNorm + batched park_tail
// for per_req_q == 6, D == 512, fused [num_reqs*6, 1024] FP32 [values|scores].
std::tuple<torch::Tensor, torch::Tensor>
deepseek_v41_pair_pool_verify_batched_norm(
    const torch::Tensor& fused_kv_gate,
    const torch::Tensor& swa_table,
    torch::Tensor& value_state,
    torch::Tensor& score_state,
    const torch::Tensor& positions,
    const torch::Tensor& norm_weight,
    double norm_eps,
    int64_t block_size,
    int64_t num_reqs,
    int64_t per_req_q);

// W8O_PAIR_POOL_TREE_DECL: returns (out_lat, out_rope_starts, out_scatter_starts)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_pair_pool_verify_batched_norm_tree(
    const torch::Tensor& fused_kv_gate,
    const torch::Tensor& swa_table,
    torch::Tensor& value_state,
    torch::Tensor& score_state,
    const torch::Tensor& positions,
    const torch::Tensor& norm_weight,
    double norm_eps,
    int64_t block_size,
    int64_t num_reqs,
    int64_t per_req_q);

}  // namespace xllm::kernel::musa
