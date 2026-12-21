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
// `block_size` is the SWA page span (multiple of 32, 128 in production); each
// physical page's state buffer stores a 32-row trailing ring.
std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_pair_pool(
    const torch::Tensor& values,
    const torch::Tensor& scores,
    const torch::Tensor& table,
    torch::Tensor& value_state,
    torch::Tensor& score_state,
    int64_t start,
    int64_t block_size);

// Unified Q6 tree/linear C2 pair pool + exact BF16-rounded RMSNorm + parked
// history staging in a single float4-vectorized MUSA kernel.
std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
deepseek_v41_pair_pool_unified_q6_norm(const torch::Tensor& projected,
                                       const torch::Tensor& positions,
                                       const torch::Tensor& tables,
                                       const torch::Tensor& value_state,
                                       const torch::Tensor& score_state,
                                       const torch::Tensor& norm_weight,
                                       double norm_eps,
                                       int64_t page_size);

}  // namespace xllm::kernel::musa
