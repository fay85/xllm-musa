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

// Reuse the two weight buffers after the last convolution. One IPU owns
// every feature of this IQ head. Each element already crossed the BF16
// projection boundary. Scale precedes the RMS multiplier, as in the standalone
// op.
template <int32_t Hidden>
__mlu_func__ void prepare_iq(const QsaProjectionParams& p,
                             bfloat16_t* projected,
                             bfloat16_t* matrix_input,
                             float* gamma,
                             float* scratch,
                             int32_t valid,
                             int32_t rows,
                             int64_t row_start = 0) {
  constexpr bool kDirectScale = Hidden == 2560;
  constexpr int32_t kDim = 128;
  constexpr int32_t kRotary = 64;
  constexpr int32_t kCapacity = 64;
  constexpr int32_t kTile = kDim * kCapacity;
  constexpr int32_t kPlane = kRotary * kCapacity;
  float* q = reinterpret_cast<float*>(matrix_input);
  float* square = q + kTile;
  float* transpose = square + kTile;
  float* inverse = transpose + kTile;
  auto* cosine = reinterpret_cast<bfloat16_t*>(inverse + kCapacity);
  auto* sine = cosine + kPlane;
  auto* input = sine + kPlane;
  auto* rotated = input + kPlane;
  __sync();
  __memcpy_async(gamma, p.iq_gamma, kDim * sizeof(float), GDRAM2NRAM);
  copy_rows_gdram(cosine, p.cosine, row_start, kRotary, valid, GDRAM2NRAM);
  copy_rows_gdram(sine, p.sine, row_start, kRotary, valid, GDRAM2NRAM);
  __bang_bfloat162float(transpose, projected, rows * kDim);
  __bang_transpose(q, transpose, kDim, rows);
  __bang_mul(square, q, q, valid * kDim);
  __sync();
  __bang_cycle_mul(q, q, gamma, valid * kDim, kDim);
  // The reference assigns 32 IPUs. At B48 the first 32 rows are
  // processed two at a time and the remaining 16 one at a time.
  // The last 32 rows of B96 still use the multi-row reduction.
  const int32_t paired =
      p.rows == 96 ? valid : (valid > 32 ? (valid - 32) * 2 : 0);
  if (paired > 0) {
    __bang_transpose(transpose, square, paired, kDim);
    __bang_sumpool(inverse, transpose, paired, 1, kDim, 1, kDim, 1, 1);
    __bang_fusion(FUSION_FMA, inverse, inverse, 1.0f / kDim, p.eps, paired);
    __bang_rsqrt(inverse, inverse, paired);
    __bang_transpose(transpose, q, paired, kDim);
    __bang_cycle_mul(transpose, transpose, inverse, paired * kDim, paired);
    __bang_transpose(q, transpose, kDim, paired);
    __bang_float2bfloat16(projected, q, paired * kDim);
  }
  for (int32_t row = paired; row < valid; ++row) {
    const float sum = __bang_sum(square + row * kDim, kDim);
    const float inv = 1.0f / sqrtf(sum * (1.0f / kDim) + p.eps);
    if constexpr (kDirectScale) {
      asm volatile(
          "mult.scalar.nram.crn.bf16.f32 [%[dst]], [%[src]], %[scalar], "
          "%[size];\n\t"
          :
          : [dst] "r"(projected + row * kDim),
            [src] "r"(q + row * kDim),
            [scalar] "r"(inv),
            [size] "r"(kDim)
          : "memory");
    } else {
      __bang_mul_scalar(q + row * kDim, q + row * kDim, inv, kDim);
      __bang_float2bfloat16(projected + row * kDim, q + row * kDim, kDim);
    }
  }
  constexpr int32_t kBytes = kRotary * sizeof(bfloat16_t);
  __sync();
  __memcpy_async(
      input, projected, kBytes, NRAM2NRAM, kBytes, 2 * kBytes, valid - 1);
  __memcpy_async(rotated,
                 projected + kRotary / 2,
                 kBytes / 2,
                 NRAM2NRAM,
                 kBytes,
                 2 * kBytes,
                 valid - 1);
  __memcpy_async(rotated + kRotary / 2,
                 projected,
                 kBytes / 2,
                 NRAM2NRAM,
                 kBytes,
                 2 * kBytes,
                 valid - 1);
  auto* signs = reinterpret_cast<bfloat16_t*>(gamma);
  __bang_write_value(signs, kRotary / 2, static_cast<bfloat16_t>(-1.0f));
  __bang_write_value(
      signs + kRotary / 2, kRotary / 2, static_cast<bfloat16_t>(1.0f));
  __sync();
  __bang_cycle_mul(rotated, rotated, signs, valid * kRotary, kRotary);
  apply_rope_final_bf16(
      input, input, rotated, cosine, sine, scratch, valid * kRotary);
  __sync();
  __memcpy_async(
      projected, input, kBytes, NRAM2NRAM, 2 * kBytes, kBytes, valid - 1);
  sync_mv_to_io();
}
