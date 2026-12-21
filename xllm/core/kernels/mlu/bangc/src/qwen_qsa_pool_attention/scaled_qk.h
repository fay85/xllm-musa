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

// Copied from the frozen baseline scaled_qk.h.
// Identical BF16 dot, with FP32 scale as its rounded post-operation. The
// caller supplies scale*log2(e), so online maxima stay in exp2's domain.
__mlu_func__ void qsa_scaled_qk(float* output,
                                const bfloat16_t* input,
                                const bfloat16_t* filter,
                                int32_t features,
                                int32_t rows,
                                int32_t columns,
                                float scale_log2) {
  asm volatile(
      "conv.nram.rn.f32.bf16.bf16 [%[dst]], [%[src]], [%[filter]], "
      "%[ci], 1, %[rows], 1, 1, 1, 1, %[co], .mul.scalar.rn(%[scale]);\n\t"
      :
      : [dst] "r"(output),
        [src] "r"(input),
        [filter] "r"(filter),
        [ci] "r"(features),
        [rows] "r"(rows),
        [co] "r"(columns),
        [scale] "r"(scale_log2)
      : "memory");
}
