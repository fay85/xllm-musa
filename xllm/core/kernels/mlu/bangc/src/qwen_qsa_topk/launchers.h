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
void launch_qwen_qsa_topk(cnrtQueue_t queue,
                          const float* scores,
                          const int64_t* lengths,
                          int32_t* output,
                          int32_t rows,
                          int32_t pools,
                          int32_t span,
                          int32_t cores_per_cluster,
                          int32_t clusters);
}  // namespace xllm::kernel::mlu::bangc
