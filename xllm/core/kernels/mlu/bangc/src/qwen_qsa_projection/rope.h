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

// Four maximum-width vectors keep the three FP32 operand planes bounded
// independently of Query count. The output remains model BF16.
constexpr int32_t kRopeChunkElements = kQsaProjectionRopeChunkElements;
constexpr int32_t kRopeScratchPlanes = kQsaProjectionRopeScratchPlanes;
constexpr int32_t kRopeScratchBytes = kQsaProjectionRopeScratchBytes;

__mlu_func__ void apply_rope_final_bf16(bfloat16_t* output,
                                        const bfloat16_t* input,
                                        const bfloat16_t* rotated,
                                        const bfloat16_t* cosine,
                                        const bfloat16_t* sine,
                                        float* scratch,
                                        int32_t elements) {
  float* cosine_product = scratch;
  float* rotation = scratch + kRopeChunkElements;
  float* sine_values = scratch + 2 * kRopeChunkElements;
  for (int32_t offset = 0; offset < elements; offset += kRopeChunkElements) {
    const int32_t count = std::min(kRopeChunkElements, elements - offset);
    __bang_bfloat162float(cosine_product, input + offset, count);
    __bang_bfloat162float(rotation, cosine + offset, count);
    __bang_mul(cosine_product, cosine_product, rotation, count);
    __bang_bfloat162float(rotation, rotated + offset, count);
    __bang_bfloat162float(sine_values, sine + offset, count);
    // Match TMO RoPE: retain FP32 products until the final BF16 store.
    asm volatile(
        "muladd.nram.crn.bf16.f32 [%[dst]], [%[a]], [%[b]], [%[c]], "
        "%[count];\n\t"
        :
        : [dst] "r"(output + offset),
          [a] "r"(rotation),
          [b] "r"(sine_values),
          [c] "r"(cosine_product),
          [count] "r"(count)
        : "memory");
  }
}
