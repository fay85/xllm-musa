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
#include <cstdint>

__mlu_func__ void select_score_with_invalid_mask(float* scores,
                                                 const int32_t* flags,
                                                 int32_t count) {
  constexpr uint32_t kFloatNegativeInfinityBits = 0xff800000u;
  // x XOR ((x XOR negative_infinity) AND invalid_mask).
  asm volatile(
      "fuse.nram.u32 [%[scores]], %[count], [%[scores]], "
      ".xor(%[negative_infinity]), .and([%[flags]]), .xor([%[scores]]);\n\t"
      :
      : [scores] "r"(scores),
        [count] "r"(count),
        [flags] "r"(flags),
        [negative_infinity] "r"(kFloatNegativeInfinityBits)
      : "memory");
}

// boolean_mask contains FP32 comparison results0/1. It is scratch after use.
// Bit selection preserves every valid score bit, including NaN and signed0.
__mlu_func__ void select_score_or_negative_infinity(float* scores,
                                                    float* boolean_mask,
                                                    int32_t count) {
  constexpr uint32_t kFloatMagnitudeBits = 0x7fffffffu;
  auto* flags = reinterpret_cast<int32_t*>(boolean_mask);
  // Strip the sign so either representation of zero means false. Integer
  // logical-not and negation produce0 for valid and allones for invalid.
  asm volatile(
      "fuse.nram.s32 [%[flags]], %[count], [%[flags]], "
      ".and(%[magnitude]), .lnot(), .neg();\n\t"
      :
      : [flags] "r"(flags),
        [count] "r"(count),
        [magnitude] "r"(kFloatMagnitudeBits)
      : "memory");
  select_score_with_invalid_mask(scores, flags, count);
}
