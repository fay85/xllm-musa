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
constexpr int32_t kFeatureTile = 8192;
__mlu_func__ void load_bf16(bfloat16_t* dst,
                            GrView src,
                            int64_t row,
                            int64_t column,
                            int32_t count) {
  const auto* input = static_cast<const bfloat16_t*>(src.data) +
                      row * src.stride0 + column * src.stride1;
  if (src.stride1 == 1) {
    __memcpy(dst, input, count * sizeof(bfloat16_t), GDRAM2NRAM);
  } else if (src.stride1 <= INT32_MAX / sizeof(bfloat16_t)) {
    __memcpy(dst,
             input,
             sizeof(bfloat16_t),
             GDRAM2NRAM,
             sizeof(bfloat16_t),
             src.stride1 * sizeof(bfloat16_t),
             count - 1);
  } else {
    // DMA stride fields cannot encode arbitrary int64 byte offsets. Keep them
    // in pointer arithmetic and issue bounded contiguous transfers instead.
    for (int32_t i = 0; i < count; ++i) {
      __memcpy(dst + i,
               input + static_cast<int64_t>(i) * src.stride1,
               sizeof(bfloat16_t),
               GDRAM2NRAM);
    }
  }
}
__mlu_func__ void load_scale(float* dst,
                             GrView src,
                             int64_t column,
                             int32_t count) {
  const auto* input =
      static_cast<const float*>(src.data) + column * src.stride0;
  if (src.stride0 == 1) {
    __memcpy(dst, input, count * sizeof(float), GDRAM2NRAM);
  } else if (src.stride0 <= INT32_MAX / sizeof(float)) {
    __memcpy(dst,
             input,
             sizeof(float),
             GDRAM2NRAM,
             sizeof(float),
             src.stride0 * sizeof(float),
             count - 1);
  } else {
    for (int32_t i = 0; i < count; ++i) {
      __memcpy(dst + i,
               input + static_cast<int64_t>(i) * src.stride0,
               sizeof(float),
               GDRAM2NRAM);
    }
  }
}
