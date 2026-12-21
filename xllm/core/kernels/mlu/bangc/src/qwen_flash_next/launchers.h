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
void launch_gr_up_mix(cnrtQueue_t queue,
                      int64_t rows,
                      const void* low,
                      const void* up,
                      const void* normed,
                      void* mixed);
void launch_qsa_uniform_metadata(cnrtQueue_t queue,
                                 const int32_t* kv,
                                 const int32_t* valid,
                                 int64_t slots,
                                 int64_t capacity,
                                 int64_t groups,
                                 int64_t span,
                                 int64_t score_span,
                                 int32_t pool,
                                 int32_t* visible,
                                 int32_t* offsets,
                                 int32_t* bounds);
void launch_qsa_ragged_metadata(cnrtQueue_t queue,
                                const int32_t* kv,
                                const int32_t* valid,
                                int64_t slots,
                                int64_t capacity,
                                int64_t groups,
                                const int32_t* qo,
                                const int32_t* go,
                                int32_t pool,
                                int32_t* visible,
                                int32_t* offsets,
                                int32_t* bounds);
void launch_qsa_index_query(cnrtQueue_t queue,
                            int64_t rows,
                            int64_t query_row_stride,
                            const void* query,
                            const float* scale,
                            const void* cos,
                            const void* sin,
                            float eps,
                            void* out);
void launch_gdn_output_gate(cnrtQueue_t queue,
                            int64_t rows,
                            int64_t heads,
                            const void* o,
                            const void* z,
                            const void* weight,
                            float eps,
                            void* out);
}  // namespace xllm::kernel::mlu::bangc
