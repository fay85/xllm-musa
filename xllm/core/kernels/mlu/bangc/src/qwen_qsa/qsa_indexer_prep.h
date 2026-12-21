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

namespace qsa {

int launch_indexer_prep(cnrtQueue_t queue,
                        const void* proj,          // [n, 640] BF16
                        const void* wiq,           // [128] BF16
                        const void* wik,           // [128] BF16
                        const int32_t* rope_pos,   // [n, 3] int32
                        const float* freqs,        // [32] FP32
                        const int64_t* cur_idx,    // [4*n_ends] int64
                        const int64_t* hist_idx,   // [4*n_ends] int64
                        const int64_t* comp_slot,  // [n_ends] int64
                        const int64_t* final_idx,  // [n_final] int64
                        const int64_t* raw_slot,   // [n_final] int64
                        void* iq_out,              // [n, 4, 128] BF16
                        void* comp,                // [*, 128] BF16 (flat view)
                        void* raw,                 // [*, 128] BF16 (flat view)
                        int64_t* raw_pos,          // [*, 3] int64 (flat view)
                        int32_t n,
                        int32_t n_ends,
                        int32_t n_final,
                        float eps,
                        int32_t proj_stride = 640,
                        int32_t ik_off = 512);

}  // namespace qsa
