/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <tuple>

namespace xllm::kernel::musa {

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_attention_fp4_quant(const torch::Tensor& input,
                                 int64_t group_size,
                                 bool e4m3_scale);

// V4.1 delivery low_ratio_norm_rope semantics, with the native table's
// [cos_half, sin_half] layout. Rotary values round to BF16 before FP4 QDQ.
torch::Tensor deepseek_v41_rope_fp4_quant(const torch::Tensor& input,
                                          const torch::Tensor& positions,
                                          const torch::Tensor& table,
                                          int64_t group_size,
                                          bool e4m3_scale);

// Quantize V4.1 indexer Q [Q, 32, 128] (folding per-head q_scale into
// head_weights -> FP32 w_eff) and committed K [committed, 128] -> FP8 E4M3 +
// FP32 kv_scale for MATE mp31_fp8_mqa_logits.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_indexer_quant_fp8(const torch::Tensor& query,
                               const torch::Tensor& head_weights,
                               const torch::Tensor& keys_committed);

}  // namespace xllm::kernel::musa
