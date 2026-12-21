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

#include <cstddef>
#include <cstdint>

namespace qsa {

int proj_init();
size_t proj_matmul_workspace_bytes(int M, int N, int K);
int proj_bf16_matmul(cnrtQueue_t queue,
                     int M,
                     int N,
                     int K,
                     const void* A,
                     const void* B,
                     void* D,
                     void* workspace,
                     size_t workspace_bytes);

int proj_bf16_smallm_dual_k2048(cnrtQueue_t queue,
                                int M,
                                int N1,
                                int N2,
                                int K,
                                const void* A,
                                const void* B1,
                                const void* B2,
                                void* D1,
                                void* D2);

int proj_iq_mean_sq_f32(cnrtQueue_t queue,
                        int32_t valid,
                        const void* proj_bf16,
                        void* sq_f32_buf,
                        void* ms_f32_out,
                        void* workspace,
                        size_t workspace_bytes);

int proj_comp_mean_sq_f32(cnrtQueue_t queue,
                          int32_t n_ends,
                          int32_t is_reuse,
                          const void* proj_bf16,
                          const void* raw_bf16,
                          const int64_t* cur_idx,
                          const int64_t* hist_idx,
                          void* sq_f32_buf,
                          void* ms_f32_out,
                          void* workspace,
                          size_t workspace_bytes);
}  // namespace qsa
