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

size_t attn_workspace_bytes(int32_t n,
                            int32_t num_q_heads,
                            int32_t num_kv_heads);

int launch_sparse_attn_gate(
    cnrtQueue_t queue,
    const void* q,  // [n, A, 256] BF16
    const void* z,  // [n, 512*A + 512*V] BF16 (gate at head*512 + 256)
    const void* cache,
    const void* v_cache,     // [blocks, V, pg, 256] BF16 each
    const int64_t* table,    // [B, max_pages] int64
    const int64_t* request,  // [n] int64
    const int32_t* ids,      // [M, 512] int32
    const int32_t* tail,     // [M, 3] int32
    void* attn_out,          // [n, A, 256] BF16
    void* workspace,
    int32_t n,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t max_pages,
    int32_t page_size,
    int32_t max_visible,
    int32_t single_h0 = 0,
    const int32_t* position = nullptr,
    int32_t num_runs = 0);

}  // namespace qsa
