/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <string>

namespace xllm::kernel::musa {

// True when the static-shape m-dir for (rows, columns, hidden, splits) exists
// under the prequant asset tree (memoized, negatives cached too; the asset
// layout is static for a process lifetime).
bool deepseek_v41_dense_prequant_shape_exported(int64_t rows,
                                                int64_t columns,
                                                int64_t hidden,
                                                int64_t splits,
                                                const std::string& directory);

// True when the shape-generic fused split/reduce pair is exported at the
// asset directory root (root manifest.json; memoized).
bool deepseek_v41_dense_block32_fused_available(const std::string& directory);

// Native launch of the offline-compiled SGLang block32 FP8 quant/GEMM port.
// Raw E4M3 weights and decoded F32 UE8M0 block scales remain unchanged.
torch::Tensor deepseek_v41_dense_block32(const torch::Tensor& input,
                                         const torch::Tensor& weight,
                                         const torch::Tensor& weight_scale,
                                         const std::string& directory);

// Separate quantization avoids redoing activation quantization in every N tile.
// Directory contains shape-specific AOT exports; only rows 1..32 are supported.
torch::Tensor deepseek_v41_dense_prequant_block32(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    int64_t splits,
    const std::string& directory);

}  // namespace xllm::kernel::musa
