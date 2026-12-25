/* Copyright 2026 The xLLM Authors. */

#pragma once

#include <torch/types.h>

namespace xllm::kernel::musa {

torch::Tensor deepseek_v41_rope_table(const torch::Tensor& input,
                                      const torch::Tensor& positions,
                                      const torch::Tensor& table,
                                      bool inverse);

// Original RoPE -> BF16 rounding -> block32 E4M3 QDQ, fused for 512-dim
// heads. The intermediate BF16 rounding and scale rule are not elided.
torch::Tensor deepseek_v41_rope_table_qdq(const torch::Tensor& input,
                                          const torch::Tensor& positions,
                                          const torch::Tensor& table,
                                          bool inverse);

// In-place variant of deepseek_v41_rope_table_qdq, preserving exact rounding.
torch::Tensor deepseek_v41_rope_table_qdq_inplace(
    torch::Tensor input,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    bool inverse);

// Fused inverse RoPE -> BF16 -> block32 QDQ -> {8, num_tokens, 4096} transpose
// matching deepseek_v41_rope_table + deepseek_v41_block32_qdq rounding.
torch::Tensor deepseek_v41_output_rope_qdq_transpose_bf16(
    const torch::Tensor& input,
    const torch::Tensor& positions,
    const torch::Tensor& table);

// Rotate only the tail of a fresh BF16 P query allocation in place.
void deepseek_v41_query_tail_inplace(const torch::Tensor& query,
                                     const torch::Tensor& positions,
                                     const torch::Tensor& table);

}  // namespace xllm::kernel::musa
