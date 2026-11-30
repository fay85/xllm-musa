/* Copyright 2026 The xLLM Authors. */

#pragma once

#include <torch/types.h>

namespace xllm::kernel::musa {

// Fused partial interleaved RoPE for [tokens, dim] and
// [tokens, heads, dim]. cos/sin use the repeated interleaved layout
// [cos0, cos0, cos1, cos1, ...] consumed by the existing Torch path.
bool deepseek_v4_partial_rope(const torch::Tensor& input,
                              const torch::Tensor& cos,
                              const torch::Tensor& sin,
                              int64_t rope_start_dim,
                              int64_t rope_head_dim,
                              bool inverse,
                              torch::Tensor& output);

// In-place partial interleaved RoPE touching only the rotary slice
// [rope_start_dim, rope_start_dim + rope_head_dim). Leaves non-rotary dims
// completely untouched in memory.
bool deepseek_v4_partial_rope_inplace(torch::Tensor& input,
                                      const torch::Tensor& cos,
                                      const torch::Tensor& sin,
                                      int64_t rope_start_dim,
                                      int64_t rope_head_dim,
                                      bool inverse);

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
