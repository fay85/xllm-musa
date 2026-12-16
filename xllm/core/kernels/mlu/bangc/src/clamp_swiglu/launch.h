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
enum class ClampDType : int32_t { FLOAT16, BFLOAT16, FLOAT32 };

cnrtRet_t launch_clamp_swiglu(ClampDType input_dtype,
                              const void* x,
                              void* output,
                              int32_t num_tokens,
                              int32_t width,
                              int64_t output_stride,
                              float limit,
                              cnrtQueue_t queue);
}  // namespace xllm::kernel::mlu::bangc
