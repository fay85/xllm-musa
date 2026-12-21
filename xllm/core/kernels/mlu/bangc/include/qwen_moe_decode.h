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
bool supports_qwen_moe_topk(int64_t rows,
                            int64_t num_experts,
                            int64_t hidden_size,
                            int64_t topk,
                            int64_t ep_size,
                            int32_t ordinal);
bool supports_qwen_moe_expand(int64_t rows,
                              int64_t num_experts,
                              int64_t local_experts,
                              int64_t topk,
                              int64_t hidden_size,
                              int64_t ep_size,
                              int32_t ordinal);
bool supports_qwen_moe_shared_add(int64_t rows,
                                  int64_t hidden_size,
                                  int64_t topk,
                                  int64_t num_experts,
                                  int64_t ep_size,
                                  int64_t world_size,
                                  int32_t ordinal);
bool supports_qwen_moe_swiglu_down(int64_t rows,
                                   int64_t num_experts,
                                   int64_t local_experts,
                                   int64_t topk,
                                   int64_t hidden_size,
                                   int64_t intermediate_size,
                                   int64_t ep_size,
                                   int32_t ordinal);
bool supports_qwen_moe_single_token(int64_t rows,
                                    int64_t num_experts,
                                    int64_t local_experts,
                                    int64_t topk,
                                    int64_t hidden_size,
                                    int64_t intermediate_size,
                                    int64_t ep_size,
                                    int32_t ordinal);
bool supports_qwen_moe_silu96(int64_t rows,
                              int64_t num_experts,
                              int64_t local_experts,
                              int64_t topk,
                              int64_t hidden_size,
                              int64_t intermediate_size,
                              int64_t ep_size,
                              int32_t ordinal);

// The two routing kernels decline unsupported shapes before writing outputs.
bool try_qwen_moe_topk(cnrtQueue_t queue,
                       const void* logits,
                       float* weights,
                       int32_t* ids,
                       int32_t rows,
                       int32_t experts);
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

// Prefix points to the current rank's slice of the global expert offsets.
// Single-token kernel requires BF16 [8, 2048] input, [128, 1024, 2048] up,
// [128, 2048, 512] down, [8, 1024] scratch, and [8, 2048] output.
void launch_qwen_moe_single_token(cnrtQueue_t queue,
                                  const void* input,
                                  const void* up,
                                  const void* down,
                                  const int32_t* prefix,
                                  void* scratch,
                                  void* output);
// Supports BF16 (intermediate=512, hidden=2048, local=128, rows in {1,2,4})
// and (intermediate=640, hidden=2560, local=64, rows in {1,2,4,8}).
void launch_qwen_moe_swiglu_down(cnrtQueue_t queue,
                                 const void* raw,
                                 const void* weight,
                                 const int32_t* prefix,
                                 void* result,
                                 int32_t intermediate,
                                 int32_t rows);
// Supports BF16 [960, 1280] in-place activation with 64 local experts.
void launch_qwen_moe_silu96(cnrtQueue_t queue,
                            void* in_place,
                            const int32_t* prefix);

// Supports BF16 (rows, hidden) in {(1,2048), (8,2560), (96,2048), (96,2560)}.
void qwen_moe_shared_add(cnrtQueue_t queue,
                         const void* gate,
                         const void* shared,
                         void* result,
                         int32_t rows,
                         int32_t hidden);

}  // namespace xllm::kernel::mlu::bangc
