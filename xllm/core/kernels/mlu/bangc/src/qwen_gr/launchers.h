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
struct GrView {
  void* data;
  int64_t stride0;
  int64_t stride1;
};
void launch_gr_norm(cnrtQueue_t queue,
                    int64_t rows,
                    int64_t streams,
                    int64_t width,
                    float eps,
                    GrView x,
                    GrView scale,
                    bool shared_scale,
                    void* output,
                    int32_t core_count);
void launch_gr_down_inject(cnrtQueue_t queue,
                           const void* n,
                           const void* packed,
                           void* low,
                           void* a,
                           int64_t num_tokens);
void launch_gr_mix(cnrtQueue_t queue,
                   int64_t rows,
                   int64_t streams,
                   int64_t width,
                   GrView x,
                   GrView y,
                   void* output,
                   int32_t core_count);
void launch_gr_write(cnrtQueue_t queue,
                     int64_t rows,
                     int64_t streams,
                     int64_t width,
                     GrView x,
                     GrView y,
                     GrView z,
                     void* output,
                     int32_t core_count);
}  // namespace xllm::kernel::mlu::bangc
