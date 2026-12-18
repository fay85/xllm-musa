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

// Rotate only the tail of a fresh BF16 P query allocation in place.
void deepseek_v41_query_tail_inplace(const torch::Tensor& query,
                                     const torch::Tensor& positions,
                                     const torch::Tensor& table);

}  // namespace xllm::kernel::musa
