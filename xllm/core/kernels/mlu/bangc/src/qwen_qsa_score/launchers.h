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
#include "kernels/mlu/bangc/src/common/qsa_types.h"
namespace xllm::kernel::mlu::bangc {
void score(cnrtQueue_t queue,
           View query,
           View cache,
           View table,
           View complete,
           void* output,
           int64_t batch,
           int64_t rows,
           int64_t heads,
           int64_t dim,
           int64_t page,
           int64_t ratio,
           int64_t groups,
           float scale,
           int64_t visibility_divisor = 1,
           bool output_bf16 = false);
}
