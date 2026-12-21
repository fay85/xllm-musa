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

size_t select_workspace_bytes(int32_t n);

int launch_indexer_select(cnrtQueue_t queue,
                          const void* iq,    // [n, 4, 128] BF16
                          const void* comp,  // [blocks, 1, comp_pg*4, 256] BF16
                          const int64_t* ctable,    // [B, max_pages] int64
                          const int64_t* request,   // [n] int64
                          const int32_t* position,  // [n] int32
                          int32_t* ids_out,         // [M, 512] int32
                          int32_t* tail_out,        // [M, 3] int32
                          void* workspace,
                          int32_t n,
                          int32_t max_pages,
                          int32_t comp_pg,
                          int32_t max_visible,
                          int32_t num_runs = 0);

}  // namespace qsa
