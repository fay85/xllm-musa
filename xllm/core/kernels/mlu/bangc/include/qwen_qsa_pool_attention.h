/* Copyright 2026 The xLLM Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    https://github.com/xLLM-AI/xllm/blob/main/LICENSE
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace xllm::kernel::mlu::bangc {
// Request-major BF16 queries share one int32 page table per span. Pool IDs
// are int32; dense rows ignore IDs and select complete pools in token order.
// The causal tail is appended even when IDs are absent. Visibility <= 0 and
// empty selections produce exact zeros. Input strides and storage offsets
// are preserved; the returned [N,Hq,D] tensor is contiguous. Span fixes each
// request's partition count across batching and graph padding.
// When gate is defined, it holds BF16 logits with the same shape as query;
// return BF16(attention) * BF16(sigmoid(gate)). An undefined gate preserves
// the ungated attention contract for callers that consume attention alone.
torch::Tensor qwen_qsa_pool_attention(const torch::Tensor& query,
                                      const torch::Tensor& key,
                                      const torch::Tensor& value,
                                      const std::optional<torch::Tensor>& ids,
                                      const torch::Tensor& visible,
                                      const torch::Tensor& table,
                                      int64_t span,
                                      int64_t block_size,
                                      int64_t token_budget,
                                      int64_t pool_size,
                                      const torch::Tensor& gate = {});

// Returns true if qwen_qsa_pool_attention_quant can fuse per-token symmetric
// INT8 quantization (optional FP32 smooth) into the 1-tile cluster kernel.
bool supports_qwen_qsa_pool_attention_quant(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const std::optional<torch::Tensor>& ids,
    const torch::Tensor& visible,
    const torch::Tensor& table,
    int64_t span,
    int64_t block_size,
    int64_t token_budget,
    int64_t pool_size,
    const torch::Tensor& gate = {},
    const torch::Tensor& smooth = {});

// Fused QSA pool attention + per-token symmetric INT8 quantization.
// Returns {y_q [N, Hq * D] int8, y_scale [N] fp32}.
std::tuple<torch::Tensor, torch::Tensor> qwen_qsa_pool_attention_quant(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const std::optional<torch::Tensor>& ids,
    const torch::Tensor& visible,
    const torch::Tensor& table,
    int64_t span,
    int64_t block_size,
    int64_t token_budget,
    int64_t pool_size,
    const torch::Tensor& gate = {},
    const torch::Tensor& smooth = {});
}  // namespace xllm::kernel::mlu::bangc
