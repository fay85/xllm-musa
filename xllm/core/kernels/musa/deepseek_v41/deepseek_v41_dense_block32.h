/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

namespace xllm::kernel::musa {

// Round 10: the MATE mubin route for the dense prequant GEMM — the shipped
// Mate 0.2.7 gm1-nt FP8 ssgemm kernels (128-block scales) launched through
// the engine's existing tvm_ffi path (contiguous_moe_gemm_fp8). Preferred
// over the fused split/reduce route when the asset directory exports the
// "quant128" kernel and the pack's MATE GEMM objects are reachable.
bool deepseek_v41_dense_mate_available(const std::string& directory);

// Requantizes the checkpoint's 32-block FP8 weight/scale pair to the MATE
// 128-block contract. Power-of-two exact: per 128x128 window the scale is
// the max of the 16 sub-scales, so fp8 mantissas only shift exponents.
// Returns nullopt when N or K is not divisible by 128.
std::optional<std::pair<torch::Tensor, torch::Tensor>>
deepseek_v41_dense_mate_requantize(const torch::Tensor& weight,
                                   const torch::Tensor& weight_scale);

// Dense FP8 GEMM on the MATE route: per-(row, 128-block) activation
// quantization (the AOT "quant128" kernel) followed by the 1-group
// contiguous gm1-nt ssgemm. Any row count; no split-K, no partials.
torch::Tensor deepseek_v41_dense_mate_block32(const torch::Tensor& input,
                                              const torch::Tensor& weight,
                                              const torch::Tensor& weight_scale,
                                              const std::string& directory);

// Round 33: the "quant128" half of the MATE route, split out so callers
// with several projections over the same activation quantize once. The
// launch (kernel, grid, arguments) is the one deepseek_v41_dense_mate_block32
// embedded, so the produced (fp8, scale) bytes are identical.
std::pair<torch::Tensor, torch::Tensor> deepseek_v41_dense_mate_quantize(
    const torch::Tensor& input,
    const std::string& directory);

// Round 33: the GEMM half of the MATE route from a pre-quantized (fp8,
// scale) activation — the identical contiguous_moe_gemm_fp8 launch the
// monolithic entry makes after its own quant.
torch::Tensor deepseek_v41_dense_mate_block32_quantized(
    const torch::Tensor& quantized,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    const std::string& directory);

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
