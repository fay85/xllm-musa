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

#include <cnrt.h>

#include <cstdint>

namespace xllm::kernel::mlu::bangc {

bool supports_qwen_moe_decode(int32_t ordinal);
bool supports_qwen_moe_expand(int64_t rows,
                              int64_t num_experts,
                              int64_t local_experts,
                              int64_t topk,
                              int64_t hidden_size,
                              int64_t ep_size,
                              int32_t ordinal);
bool supports_qwen_moe_quant_expand(int64_t rows,
                                    int64_t num_experts,
                                    int64_t local_experts,
                                    int64_t topk,
                                    int64_t hidden_size,
                                    int64_t ep_size,
                                    int32_t ordinal);
bool supports_qwen_moe_silu(int64_t rows,
                            int64_t local_experts,
                            int64_t intermediate_size,
                            int32_t ordinal);

// The expand kernel declines unsupported shapes before writing outputs.
bool try_qwen_moe_expand(cnrtQueue_t queue,
                         const int32_t* ids,
                         const void* x,
                         int32_t* combine,
                         int32_t* counts,
                         int32_t* prefix,
                         void* expanded,
                         int32_t rows,
                         int32_t experts,
                         int32_t local_experts,
                         int32_t start);

// Fused per-token INT8 dynamic quantization + MoE gen_idx + expand for BF16
// inputs with optional shared FP32 smooth vector.
// `expanded_scale` must hold at least `((rows * topk + 63) / 64) * 64 + 128`
// floats (trailing 128 floats are used as cluster-aligned scratch).
bool try_qwen_moe_quant_expand(cnrtQueue_t queue,
                               const int32_t* ids,
                               const void* x,
                               const float* smooth,
                               int32_t* combine,
                               int32_t* counts,
                               int32_t* prefix,
                               void* expanded_q,
                               float* expanded_scale,
                               int32_t rows,
                               int32_t experts,
                               int32_t local_experts,
                               int32_t start);

// Prefix points to the current rank's slice of the global expert offsets.
// Supports BF16 [total_routed, 2 * intermediate_size] in-place gated SiLU.
bool launch_qwen_moe_silu(cnrtQueue_t queue,
                          void* in_place,
                          const int32_t* prefix,
                          int32_t local_experts,
                          int32_t intermediate_size);

}  // namespace xllm::kernel::mlu::bangc
