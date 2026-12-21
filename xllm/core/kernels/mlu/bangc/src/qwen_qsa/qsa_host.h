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

#include <cstddef>
#include <cstdint>

extern "C" {

int32_t qsa_init();

inline bool qsa_use_dense_direct(int32_t valid,
                                 int32_t num_q_heads,
                                 int32_t num_kv_heads,
                                 int32_t page_size,
                                 int32_t max_pages,
                                 int32_t max_visible) {
  return (max_visible > 0) && (max_visible <= 512) && (valid >= 64) &&
         (num_q_heads <= 12 * num_kv_heads) && (page_size >= 16) &&
         ((page_size & 3) == 0) && (max_pages <= 4096);
}

size_t qsa_workspace_bytes(int32_t valid,
                           int32_t hidden_size,
                           int32_t num_q_heads,
                           int32_t num_kv_heads,
                           int32_t is_reuse);

int32_t qsa_forward(void* stream_ptr,
                    // Read-only inputs & weights
                    const void* x,
                    const void* wqkv,
                    const void* wo,
                    const void* wi,
                    const void* wq,
                    const void* wk,
                    const void* wiq,
                    const void* wik,
                    const int32_t* position,
                    const int32_t* rope_pos,
                    const float* freqs,
                    const int64_t* request,
                    const int64_t* table,
                    const int64_t* ctable,
                    const int64_t* main_slot,
                    // In-place mutable caches & outputs
                    void* cache,
                    void* value_cache,
                    void* comp,
                    int32_t* ids,
                    int32_t* tail,
                    void* output_parallel,
                    // Scratch buffers (transiently allocated by caller)
                    void* z_buf,
                    void* q_buf,
                    void* proj_buf,
                    void* iq_buf,
                    void* attn_buf,
                    void* workspace,
                    size_t workspace_bytes,
                    // Dimensions & flags
                    int32_t rows,
                    int32_t valid,
                    int32_t hidden_size,
                    int32_t num_q_heads,
                    int32_t num_kv_heads,
                    int32_t page_size,
                    int64_t cache_slots,
                    int32_t comp_pg,
                    int32_t max_pages,
                    int32_t max_visible,
                    int32_t is_reuse,
                    int32_t single_h0,
                    int32_t num_runs,
                    float eps);

}  // extern "C"
