/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>

namespace xllm::kernel::musa {

// Pure MUSA C++ device-length-aware 256-bin shared-memory radix TopK.
// Scans only [0, min(visible[row], width)), applies optional candidate mask,
// canonicalizes -0.0f -> +0.0f, filters non-finite values, breaks ties by
// smaller index, and outputs selected indices sorted ascending with -1 padding.
// When pos_ratio > 0, visible holds raw token positions and each row's active
// width is derived on device as clamp(floor((pos + 1) / pos_ratio), 0, width).
torch::Tensor deepseek_v41_indexer_select_native(
    const torch::Tensor& scores,
    const torch::Tensor& visible,
    int64_t topk,
    const std::optional<torch::Tensor>& candidates,
    int64_t pos_ratio = 0);

// Fast variant for callers whose FP32 scores are guaranteed BF16-rounded
// (low16 == 0), skipping the lower two refinement launches.
torch::Tensor deepseek_v41_indexer_select_bf16_native(
    const torch::Tensor& scores,
    const torch::Tensor& visible,
    int64_t topk,
    const std::optional<torch::Tensor>& candidates,
    int64_t pos_ratio = 0);

// Pure MUSA C++ fused block-max + latest-block force-keep + topk_blocks radix
// selection + bool mask expansion. Replaces 14 ATen ops in Indexer::candidates.
torch::Tensor deepseek_v41_indexer_candidates_native(
    const torch::Tensor& scores,
    const torch::Tensor& visible,
    int64_t topk_blocks,
    int64_t block_size,
    int64_t pos_ratio = 0);

}  // namespace xllm::kernel::musa
