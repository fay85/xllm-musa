/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace xllm::kernel::musa {

// Round 28: `visible_prepared` (int32, clamp(0, committed), same shape as
// positions) skips the per-call floor_divide+clamp+cast chain when the eager
// prefill plan already computed it; the default reproduces the chain.
torch::Tensor deepseek_v41_indexer_score(const torch::Tensor& query,
                                         const torch::Tensor& keys,
                                         const torch::Tensor& weights,
                                         const torch::Tensor& positions,
                                         int64_t committed,
                                         int64_t ratio,
                                         const std::string& aot_directory,
                                         const torch::Tensor& visible_prepared =
                                             {});

// Single-launch batched decode indexer scorer across B (1..8) requests with
// per_req_q (1..6) queries each. Reuses each 128-key HBM load across all
// per_req_q queries of a request and early-exits beyond device-side max_vis.
torch::Tensor deepseek_v41_indexer_score_batched(
    const torch::Tensor& query,
    const std::vector<torch::Tensor>& keys_views,
    const torch::Tensor& weights,
    const torch::Tensor& positions,
    int64_t committed,
    int64_t ratio,
    const std::string& aot_directory);

torch::Tensor deepseek_v41_indexer_select(
    const torch::Tensor& scores,
    const torch::Tensor& visible,
    int64_t topk,
    const std::optional<torch::Tensor>& candidates,
    const std::string& aot_directory);

}  // namespace xllm::kernel::musa
