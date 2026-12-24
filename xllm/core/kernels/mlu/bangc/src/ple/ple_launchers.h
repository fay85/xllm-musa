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

#include <cstdint>

// Non-owning pointers use the current MLU queue. Tensor validation belongs to
// the public tensor API; buffers must outlive queued kernel completion.
extern "C" {
bool launch_pack_projection_bf16(void* queue,
                                 const void* weight,
                                 void* packed,
                                 int32_t hidden_size);
bool launch_projection_packed_bf16(void* queue,
                                   const void* embedding,
                                   const void* packed,
                                   void* kv,
                                   int32_t rows,
                                   int32_t hidden_size);
void launch_prepare_head_scale_packed_hc(void* queue,
                                         const void* key_scale,
                                         const void* query_scale,
                                         const void* conv_scale,
                                         void* affine_pair_bf16,
                                         int32_t count);
bool launch_head_prepared_packed_hc(void* queue,
                                    const void* kv,
                                    const void* hidden,
                                    const void* affine_pair_bf16,
                                    void* values,
                                    void* normalized,
                                    int32_t rows,
                                    int32_t hidden_size);
bool launch_tail(void* queue,
                 const void* values,
                 const void* normalized,
                 void* history,
                 const void* taps,
                 const void* hidden,
                 void* output,
                 int32_t batch,
                 int32_t width);

bool launch_head_separate(void* queue,
                          const void* key,
                          const void* value,
                          const void* hidden,
                          const void* key_scale,
                          const void* query_scale,
                          const void* conv_scale,
                          void* values,
                          void* normalized,
                          int64_t rows,
                          int32_t hidden_size);

// Model-internal ABI: contiguous values/normalized FP32[B,Q,width]. Values come
// from ple_head_general_out (strict HEAD v054): BF16-rounded u stored as FP32.
// This rounding contract is required for exact output agreement across Q.
// Normalized already includes conv_scale. History BF16[B,9+Q,width] holds an
// immutable committed prefix followed by all Q candidate checkpoints.
// Taps FP32[4,width] are widened from the model's BF16 checkpoint weights;
// hidden/output are BF16[B,Q,width]. All pointers are non-owning. Parent owns
// accepted-prefix commit: history[:,accepted:accepted+9].
bool launch_tail_general(void* queue,
                         const void* values,
                         const void* normalized,
                         void* history,
                         const void* weights,
                         const void* hidden,
                         void* output,
                         int32_t batch,
                         int32_t q,
                         int32_t width);

bool launch_tail_q4(void* queue,
                    const void* values,
                    const void* normalized,
                    void* history,
                    const void* weights,
                    const void* hidden,
                    void* output,
                    int32_t batch,
                    int32_t q,
                    int32_t width);

bool launch_tail_q1(void* queue,
                    const void* values,
                    const void* normalized,
                    void* history,
                    const void* weights,
                    const void* hidden,
                    void* output,
                    int32_t batch,
                    int32_t q,
                    int32_t width);

// Single-token decode uses host slot descriptors copied into the launch.
bool launch_ple_commit_q1(void* stream,
                          const void* history,
                          const int64_t* current,
                          void* conv,
                          int64_t* tokens,
                          int64_t* lengths,
                          const int32_t* slots,
                          const int32_t* reads,
                          const int32_t* totals,
                          int32_t batch,
                          int32_t width,
                          int32_t capacity);
bool launch_ple_prepare_q1(void* stream,
                           const void* conv,
                           const int64_t* tokens,
                           const int64_t* lengths,
                           void* history,
                           int64_t* meta,
                           const int32_t* slots,
                           int32_t batch,
                           int32_t width,
                           int32_t capacity);
bool launch_ple_update_q1(void* stream,
                          const void* values,
                          const void* normalized,
                          void* history,
                          const float* weights,
                          const void* hidden,
                          void* output,
                          uint32_t batch,
                          int32_t width);
}
