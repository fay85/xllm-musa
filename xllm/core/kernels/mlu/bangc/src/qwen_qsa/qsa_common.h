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

#include <bang.h>
#include <cnrt.h>

#include <cmath>
#include <cstdint>

namespace qsa {

constexpr float kInvSqrt128 = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr float kInvSqrt256 = 0.0625f;               // 1 / sqrt(256)
constexpr float kLog2E = 1.4426950408889634f;        // log2(e)
constexpr int32_t kMaxGroups = 512;

__mlu_func__ __attribute__((always_inline)) inline float reduce_sum_256(
    float* buf256,
    float* tmp16) {
  __bang_sumpool(tmp16, buf256, 16, 1, 16, 1, 16, 1, 1);
  float s = 0.0f;
  for (int i = 0; i < 16; ++i) {
    s += tmp16[i];
  }
  return s;
}

__mlu_func__ __attribute__((always_inline)) inline float reduce_sum_128(
    float* buf128,
    float* tmp16) {
  __bang_sumpool(tmp16, buf128, 16, 1, 8, 1, 8, 1, 1);
  float s = 0.0f;
  for (int i = 0; i < 16; ++i) {
    s += tmp16[i];
  }
  return s;
}

__mlu_func__ __attribute__((always_inline)) inline void
store_raw_position_async(int64_t* dst,
                         const int32_t* position,
                         int32_t* words) {
  for (int axis = 0; axis < 3; ++axis) {
    // Store both words of the little-endian INT64 coordinate, including its
    // sign.
    const int32_t value = position[axis];
    words[2 * axis] = value;
    words[2 * axis + 1] = value < 0 ? -1 : 0;
  }
  __sync_compute();  // The IO pipeline consumes the widened NRAM row.
  __memcpy_async(dst, words, 3 * sizeof(int64_t), NRAM2GDRAM);
}

// Compute 3-axis interleaved partial NeoX MRoPE cos/sin using vectorized
// __bang_cos/__bang_sin Matches PyTorch MLU torch.cos(phase).repeat(1,
// 2).to(bf16) bit-for-bit even at pos = 1,000,000!
template <typename Coord>
__mlu_func__ __attribute__((always_inline)) inline void compute_mrope_cos_sin(
    const Coord* position,
    const float* freqs64,  // [64] NRAM buffer: [freqs[0..31], freqs[0..31]] (or
                           // freqs32 if 3-axis!)
    float* cos_f32_out,    // [64] NRAM buffer: [cos[0..31], cos[0..31]]
    float* sin_f32_out,    // [64] NRAM buffer: [sin[0..31], sin[0..31]]
    bfloat16_t* tmp_bf64   // [64] NRAM scratch
) {
  const Coord p0 = position[0], p1 = position[1], p2 = position[2];
  float fp0 = static_cast<float>(p0);
  if (p0 == p1 && p0 == p2) {
    __bang_mul_scalar(cos_f32_out, const_cast<float*>(freqs64), fp0, 64);
  } else {
    float fp1 = static_cast<float>(p1);
    float fp2 = static_cast<float>(p2);
    for (int c = 0; c < 32; ++c) {
      int rem = c % 3;
      float p = (rem == 1) ? fp1 : ((rem == 2 && c < 30) ? fp2 : fp0);
      float ang = p * freqs64[c];
      cos_f32_out[c] = ang;
      cos_f32_out[c + 32] = ang;
    }
  }
  __bang_sin(sin_f32_out, cos_f32_out, 64);
  __bang_cos(cos_f32_out, cos_f32_out, 64);

  __bang_float2bfloat16_rn(tmp_bf64, cos_f32_out, 64);
  __bang_bfloat162float(cos_f32_out, tmp_bf64, 64);
  __bang_float2bfloat16_rn(tmp_bf64, sin_f32_out, 64);
  __bang_bfloat162float(sin_f32_out, tmp_bf64, 64);
}

// Vectorized BF16-exact NeoX rotation in-place on first 64 BF16 elements of a
// head vector. Matches torch_flow.py line 41 bit-for-bit:
//   rot * cos + [-b, a] * sin  (all in BF16: bf16(rot*cos) + bf16([-b, a]*sin))
__mlu_func__ __attribute__((always_inline)) inline void apply_neox_rot64_bf16(
    bfloat16_t* head_bf,  // [>=64] BF16 in NRAM (modified in-place for [0..63])
    const float* cos_f32,  // [64] FP32 (BF16-quantized [cos0..31, cos0..31])
    const float* sin_f32,  // [64] FP32 (BF16-quantized [sin0..31, sin0..31])
    float* tmp_a64,        // [64] FP32 scratch
    float* tmp_b64,        // [64] FP32 scratch
    bfloat16_t* tmp_bf64   // [64] BF16 scratch
) {
  __bang_bfloat162float(tmp_a64, head_bf, 64);
  __memcpy(tmp_b64, tmp_a64 + 32, 32 * sizeof(float), NRAM2NRAM);
  __bang_mul_scalar(tmp_b64, tmp_b64, -1.0f, 32);
  __memcpy(tmp_b64 + 32, tmp_a64, 32 * sizeof(float), NRAM2NRAM);

  __bang_mul(tmp_a64, tmp_a64, const_cast<float*>(cos_f32), 64);
  __bang_float2bfloat16_rn(tmp_bf64, tmp_a64, 64);
  __bang_bfloat162float(tmp_a64, tmp_bf64, 64);

  __bang_mul(tmp_b64, tmp_b64, const_cast<float*>(sin_f32), 64);
  __bang_float2bfloat16_rn(tmp_bf64, tmp_b64, 64);
  __bang_bfloat162float(tmp_b64, tmp_bf64, 64);

  __bang_add(tmp_a64, tmp_a64, tmp_b64, 64);
  __bang_float2bfloat16_rn(tmp_bf64, tmp_a64, 64);
  __memcpy(head_bf, tmp_bf64, 64 * sizeof(bfloat16_t), NRAM2NRAM);
}

// Copy [co, ci] BF16 matrix from NRAM to WRAM in map16 LTU layout.
// When co == 16, only copies 4 LTUs (4x less MV/WRAM traffic!).
__mlu_func__ __attribute__((always_inline)) inline void copy_nram_to_wram_map16(
    void* w_dst,
    const bfloat16_t* n_src,
    int32_t co,
    int32_t ci) {
  const int32_t lt_stride = __wram_size__ / 16;
  const int32_t row_bytes = ci * static_cast<int32_t>(sizeof(bfloat16_t));
  const bfloat16_t* src_p = n_src;
  bfloat16_t* dst_p = reinterpret_cast<bfloat16_t*>(w_dst);
  if (co == 16) {
    __memcpy(dst_p,
             src_p,
             row_bytes,
             NRAM2WRAM,
             row_bytes,
             3,
             lt_stride,
             3,
             row_bytes,
             3,
             row_bytes * 4,
             3);
    return;
  }
  if (co == 32) {
    __memcpy(dst_p,
             src_p,
             row_bytes,
             NRAM2WRAM,
             row_bytes,
             3,
             lt_stride,
             7,
             row_bytes,
             3,
             row_bytes * 4,
             7);
    return;
  }
  for (int32_t c = 0; c < co; c += 64) {
    __memcpy(dst_p,
             src_p,
             row_bytes,
             NRAM2WRAM,
             row_bytes,
             3,
             lt_stride,
             15,
             row_bytes,
             3,
             row_bytes * 4,
             15);
    src_p += 64 * ci;
    dst_p += 4 * ci;
  }
}

// Transpose [M, N] BF16 in NRAM -> [N, M] BF16 in WRAM map16 layout.
__mlu_func__ __attribute__((always_inline)) inline void
transpose_nram_to_wram_map16_b16_strided(void* w_dst,
                                         const bfloat16_t* n_src,
                                         int32_t M,
                                         int32_t N,
                                         int32_t src_ld) {
  const int32_t lt_stride = __wram_size__ / 16;
  constexpr int32_t kTileBytes = 64;
  constexpr int32_t kTileShape = kTileBytes / 2;  // 32 BF16

  int32_t s_n0 = kTileBytes;
  int32_t s_n1 = kTileShape;
  int32_t s_s1 = src_ld * 2;
  int32_t s_n2 = 1;
  int32_t s_s2 = 0;
  int32_t s_n3 = 64 / kTileShape;  // 2
  int32_t s_s3 = kTileBytes;
  int32_t s_n4 = N / 64;
  int32_t s_s4 = s_n3 * kTileBytes;
  int32_t s_n5 = M / kTileShape;
  int32_t s_s5 = kTileShape * src_ld * 2;

  int32_t d_n0 = kTileBytes;
  int32_t d_n1 = 4;
  int32_t d_s1 = M * 2;
  int32_t d_n2 = kTileShape / 4;  // 8
  int32_t d_s2 = lt_stride;
  int32_t d_n3 = s_n3;
  int32_t d_s3 = d_n2 * lt_stride;
  int32_t d_n4 = s_n4;
  int32_t d_s4 = d_s1 * 4;
  int32_t d_n5 = s_n5;
  int32_t d_s5 = kTileShape * 2;

  asm volatile(
      "trans.tiling.async.wram.nram.b16 [%[dst]], [%[src]], "
      "%[sn0], %[sn1], %[ss1], %[sn2], %[ss2], %[sn3], %[ss3], %[sn4], %[ss4], "
      "%[sn5], %[ss5], "
      "%[dn0], %[dn1], %[ds1], %[dn2], %[ds2], %[dn3], %[ds3], %[dn4], %[ds4], "
      "%[dn5], %[ds5];\n\t"
      :
      : [dst] "r"(w_dst),
        [src] "r"(n_src),
        [sn0] "r"(s_n0),
        [sn1] "r"(s_n1),
        [ss1] "r"(s_s1),
        [sn2] "r"(s_n2),
        [ss2] "r"(s_s2),
        [sn3] "r"(s_n3),
        [ss3] "r"(s_s3),
        [sn4] "r"(s_n4),
        [ss4] "r"(s_s4),
        [sn5] "r"(s_n5),
        [ss5] "r"(s_s5),
        [dn0] "r"(d_n0),
        [dn1] "r"(d_n1),
        [ds1] "r"(d_s1),
        [dn2] "r"(d_n2),
        [ds2] "r"(d_s2),
        [dn3] "r"(d_n3),
        [ds3] "r"(d_s3),
        [dn4] "r"(d_n4),
        [ds4] "r"(d_s4),
        [dn5] "r"(d_n5),
        [ds5] "r"(d_s5)
      : "memory");
}

__mlu_func__ __attribute__((always_inline)) inline void
transpose_nram_to_wram_map16_b16(void* w_dst,
                                 const bfloat16_t* n_src,
                                 int32_t M,
                                 int32_t N) {
  transpose_nram_to_wram_map16_b16_strided(w_dst, n_src, M, N, N);
}

// dst[h, co] (FP32) = src[h, ci] (BF16) @ filter[co, ci]^T (BF16 in WRAM map16)
__mlu_func__ __attribute__((always_inline)) inline void conv_nram_bf16_f32(
    float* dst,
    const bfloat16_t* src,
    const void* filter,
    int32_t h,
    int32_t ci,
    int32_t co) {
  asm volatile(
      "conv.nram.rn.f32.bf16.bf16 [%[dst]], [%[src]], [%[filter]], "
      "%[ci], 1, %[h], 1, 1, 1, 1, %[co];\n\t"
      :
      : [dst] "r"(dst),
        [src] "r"(src),
        [filter] "r"(filter),
        [ci] "r"(ci),
        [h] "r"(h),
        [co] "r"(co)
      : "memory");
}

// dst[h, co] (FP32) = (src[h, ci] @ filter[co, ci]^T) * scale
__mlu_func__ __attribute__((always_inline)) inline void
conv_nram_bf16_f32_scale(float* dst,
                         const bfloat16_t* src,
                         const void* filter,
                         float scale,
                         int32_t h,
                         int32_t ci,
                         int32_t co) {
  asm volatile(
      "conv.nram.rn.f32.bf16.bf16 [%[dst]], [%[src]], [%[filter]], "
      "%[ci], 1, %[h], 1, 1, 1, 1, %[co], .mul.scalar(%[sc]);\n\t"
      :
      : [dst] "r"(dst),
        [src] "r"(src),
        [filter] "r"(filter),
        [ci] "r"(ci),
        [h] "r"(h),
        [co] "r"(co),
        [sc] "r"(scale)
      : "memory");
}

}  // namespace qsa
