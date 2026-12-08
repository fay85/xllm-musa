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

// Wave 5D-6 (Claude R28): optional precomputed visible_prepared skips per-call floor_divide+clamp+cast!
torch::Tensor deepseek_v41_indexer_score(const torch::Tensor& query,
                                         const torch::Tensor& keys,
                                         const torch::Tensor& weights,
                                         const torch::Tensor& positions,
                                         int64_t committed,
                                         int64_t ratio,
                                         const std::string& aot_directory,
                                         const torch::Tensor& visible_prepared = {});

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
    const std::string& aot_directory,
    const torch::Tensor& visible_prepared = {});

torch::Tensor deepseek_v41_sqmma_indexer_score_paged(
    const torch::Tensor& query,
    const torch::Tensor& index_cache,
    const torch::Tensor& block_table,
    const torch::Tensor& head_weights,
    const torch::Tensor& positions,
    int64_t committed,
    int64_t ratio,
    const torch::Tensor& cand_mask,
    int64_t num_reqs,
    const torch::Tensor& out_opt = {});

torch::Tensor deepseek_v41_indexer_select(
    const torch::Tensor& scores,
    const torch::Tensor& visible,
    int64_t topk,
    const std::optional<torch::Tensor>& candidates,
    const std::string& aot_directory);

}  // namespace xllm::kernel::musa
