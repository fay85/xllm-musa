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
#include <utility>

namespace xllm::kernel::musa {

// Q/K are single-batch BSHD BF16. Cosine and sine are FP32 per-token
// tables, so text and arbitrary image-block positions share this path.
std::pair<torch::Tensor, torch::Tensor> dit_interleaved_rope_bf16(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& cosine,
    const torch::Tensor& sine);

// Fused QKV split + QK RMSNorm (FP32 stats) + FP32 interleaved RoPE +
// BHSD scatter directly into preallocated k_dst / v_dst at [:, :, kv_offset:].
// Returns q_out [B, 32, S, 128] contiguous BF16.
torch::Tensor dit_fused_qkv_qknorm_rope_kv_bf16(
    const torch::Tensor& projected,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cosine,
    const torch::Tensor& sine,
    torch::Tensor& k_dst,
    torch::Tensor& v_dst,
    int64_t kv_offset,
    float eps);


torch::Tensor dit_fused_qkv_qknorm_rope_kv_pair_bf16(
    const torch::Tensor& projected_pair,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cos_pos,
    const torch::Tensor& sin_pos,
    const torch::Tensor& cos_neg,
    const torch::Tensor& sin_neg,
    torch::Tensor& k_pos,
    torch::Tensor& v_pos,
    int64_t kv_offset_pos,
    torch::Tensor& k_neg,
    torch::Tensor& v_neg,
    int64_t kv_offset_neg,
    float eps);

}  // namespace xllm::kernel::musa
