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

// Copyright 2026 The xLLM Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0.
// Scratch lifetimes intentionally match the native S3 allocation layout.
template <int32_t Pools>
__mlu_func__ void apply_pool_rope_bf16(bfloat16_t* normalized,
                                       bfloat16_t* cos_bf,
                                       const bfloat16_t* rope_bf,
                                       float* work0,
                                       float* work1,
                                       float* work2,
                                       float* work3,
                                       float* sign,
                                       int32_t dim,
                                       int32_t rotary_dim) {
  if (rotary_dim == 0) {
    return;
  }
  constexpr int32_t kRowAlignment = 16 / sizeof(bfloat16_t);
  const int32_t rows = Pools;
  const int32_t pitch =
      (rotary_dim + kRowAlignment - 1) / kRowAlignment * kRowAlignment;
  constexpr bool kDirectProduct = true;
  constexpr uint16_t kBf16SignBit = 0x8000;
  const int32_t count = rows * pitch;
  const int32_t rotary_half = rotary_dim / 2;
  const int32_t row_bytes = pitch * sizeof(bfloat16_t);
  auto* compact_bf = reinterpret_cast<bfloat16_t*>(work1);
  auto* rotated_bf = reinterpret_cast<bfloat16_t*>(work2);
  auto* sin_bf = reinterpret_cast<bfloat16_t*>(work3);
  auto* sign_bits = reinterpret_cast<uint16_t*>(sign);
  __bang_write_value(compact_bf, count, static_cast<bfloat16_t>(0));
  __bang_write_value(rotated_bf, count, static_cast<bfloat16_t>(0));
  __bang_write_value(cos_bf, count, static_cast<bfloat16_t>(0));
  __bang_write_value(sin_bf, count, static_cast<bfloat16_t>(0));
  __memcpy(compact_bf,
           normalized,
           rotary_dim * sizeof(bfloat16_t),
           NRAM2NRAM,
           row_bytes,
           dim * sizeof(bfloat16_t),
           rows - 1);
  __memcpy(rotated_bf,
           normalized + rotary_half,
           rotary_half * sizeof(bfloat16_t),
           NRAM2NRAM,
           row_bytes,
           dim * sizeof(bfloat16_t),
           rows - 1);
  __memcpy(rotated_bf + rotary_half,
           normalized,
           rotary_half * sizeof(bfloat16_t),
           NRAM2NRAM,
           row_bytes,
           dim * sizeof(bfloat16_t),
           rows - 1);
  __bang_write_value(sign_bits, pitch, static_cast<uint16_t>(0));
  __bang_write_value(sign_bits, rotary_half, kBf16SignBit);
  __bang_cycle_bxor(reinterpret_cast<uint16_t*>(rotated_bf),
                    reinterpret_cast<uint16_t*>(rotated_bf),
                    sign_bits,
                    count,
                    pitch);
  __memcpy(cos_bf,
           rope_bf,
           rotary_dim * sizeof(bfloat16_t),
           NRAM2NRAM,
           row_bytes,
           2 * rotary_dim * sizeof(bfloat16_t),
           rows - 1);
  __memcpy(sin_bf,
           rope_bf + rotary_dim,
           rotary_dim * sizeof(bfloat16_t),
           NRAM2NRAM,
           row_bytes,
           2 * rotary_dim * sizeof(bfloat16_t),
           rows - 1);
  if constexpr (kDirectProduct) {
    asm volatile(
        "mult.nram.f32.bf16 [%[dst]], [%[x]], [%[c]], %[n];\n\t" ::[dst] "r"(
            work0),
        [x] "r"(compact_bf),
        [c] "r"(cos_bf),
        [n] "r"(count)
        : "memory");
    // work1's BF16 input is dead after the preceding Compute instruction.
    asm volatile(
        "mult.nram.f32.bf16 [%[dst]], [%[x]], [%[s]], %[n];\n\t" ::[dst] "r"(
            work1),
        [x] "r"(rotated_bf),
        [s] "r"(sin_bf),
        [n] "r"(count)
        : "memory");
    __bang_add(work0, work0, work1, count);
  } else {
    __bang_bfloat162float(work0, compact_bf, count);
    // Read work2's BF16 view before overwriting work2 with FP32 sin/cos.
    __bang_bfloat162float(work1, rotated_bf, count);
    __bang_bfloat162float(work2, sin_bf, count);
    __bang_mul(work1, work1, work2, count);
    __bang_bfloat162float(work2, cos_bf, count);
    __bang_mul(work0, work0, work2, count);
    __bang_add(work0, work0, work1, count);
  }
  __bang_float2bfloat16_rn(cos_bf, work0, count);
  // Only rotary columns are modified; normalized nonrotary BF16 bits survive.
  __memcpy(normalized,
           cos_bf,
           rotary_dim * sizeof(bfloat16_t),
           NRAM2NRAM,
           dim * sizeof(bfloat16_t),
           row_bytes,
           rows - 1);
}
