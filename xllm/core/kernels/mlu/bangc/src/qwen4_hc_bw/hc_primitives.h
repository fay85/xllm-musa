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

#include <bang_fusor.h>
#include <cnrt.h>
#include <mlu.h>

#include <cstdint>

namespace hc {

constexpr int kWramLtStride = 32768;  // 512 KiB / 16 LTs
constexpr int kWramUpOffset = 16384;  // Second half of each 32 KiB LT
constexpr float kLog2E = 1.4426950408889634f;

// ---------- Pure BF16 / FP32 MLISA compute primitives (ZERO FP16!) ----------

__mlu_func__ inline void conv_nram_bf16_f32(float* dst,
                                            const bfloat16_t* src,
                                            const bfloat16_t* filter,
                                            int ci,
                                            int hi,
                                            int co) {
  __asm__ volatile(
      "conv.nram.rn.f32.bf16.bf16 [%[dst]], [%[src]], [%[filter]], "
      "%[ci], %[hi], 1, 1, 1, 1, 1, %[co];\n\t" ::[dst] "r"(dst),
      [src] "r"(src),
      [filter] "r"(filter),
      [ci] "r"(ci),
      [hi] "r"(hi),
      [co] "r"(co));
}

__mlu_func__ inline void conv_nram_bf16_f32_2d(float* dst,
                                               const bfloat16_t* src,
                                               const bfloat16_t* filter,
                                               int ci,
                                               int hi,
                                               int wi,
                                               int co) {
  __asm__ volatile(
      "conv.nram.rn.f32.bf16.bf16 [%[dst]], [%[src]], [%[filter]], "
      "%[ci], %[hi], %[wi], 1, 1, 1, 1, %[co];\n\t" ::[dst] "r"(dst),
      [src] "r"(src),
      [filter] "r"(filter),
      [ci] "r"(ci),
      [hi] "r"(hi),
      [wi] "r"(wi),
      [co] "r"(co));
}

__mlu_func__ inline void conv_nram_bf16_f32_auto2d(float* dst,
                                                   const bfloat16_t* src,
                                                   const bfloat16_t* filter,
                                                   int ci,
                                                   int n,
                                                   int co) {
  if ((n & 7) == 0 && n >= 16) {
    conv_nram_bf16_f32_2d(dst, src, filter, ci, 8, n >> 3, co);
  } else if ((n & 3) == 0 && n >= 16) {
    conv_nram_bf16_f32_2d(dst, src, filter, ci, 4, n >> 2, co);
  } else {
    conv_nram_bf16_f32(dst, src, filter, ci, n, co);
  }
}

__mlu_func__ inline void mult_nram_bf16_f32(bfloat16_t* dst,
                                            const float* s0,
                                            const float* s1,
                                            int n) {
  __asm__ volatile(
      "mult.nram.rn.bf16.f32 [%[d]], [%[s0]], [%[s1]], %[n];\n\t" ::[d] "r"(
          dst),
      [s0] "r"(s0),
      [s1] "r"(s1),
      [n] "r"(n));
}

__mlu_func__ inline void mult_cycle_nram_bf16_f32(bfloat16_t* dst,
                                                  const float* s0,
                                                  const float* s1,
                                                  int n,
                                                  int k) {
  __asm__ volatile(
      "mult.cycle.nram.rn.bf16.f32 [%[d]], [%[s0]], [%[s1]], %[n], %[k];\n\t" ::
          [d] "r"(dst),
      [s0] "r"(s0),
      [s1] "r"(s1),
      [n] "r"(n),
      [k] "r"(k));
}

__mlu_func__ inline void addadd_nram_f32(float* dst,
                                         const float* s0,
                                         const float* s1,
                                         const float* s2,
                                         int n) {
  __asm__ volatile(
      "addadd.nram.f32 [%[d]], [%[s0]], [%[s1]], [%[s2]], %[n];\n\t" ::[d] "r"(
          dst),
      [s0] "r"(s0),
      [s1] "r"(s1),
      [s2] "r"(s2),
      [n] "r"(n));
}

__mlu_func__ inline void fuse_mul_min_f32(float* dst,
                                          const float* src,
                                          float c_mul,
                                          float c_min,
                                          int n) {
  __asm__ volatile(
      "fuse.nram.f32 [%[d]], %[n], [%[s]], .mul(%[cm]), .min(%[cn]);\n\t" ::
          [d] "r"(dst),
      [n] "r"(n),
      [s] "r"(src),
      [cm] "r"(c_mul),
      [cn] "r"(c_min));
}

__mlu_func__ inline void fuse_fma_scalar_f32(float* dst,
                                             const float* src,
                                             float c_mul,
                                             float c_add,
                                             int n) {
  __asm__ volatile(
      "fuse.nram.f32 [%[d]], %[n], [%[s]], .mul(%[cm]), .add(%[ca]);\n\t" ::
          [d] "r"(dst),
      [n] "r"(n),
      [s] "r"(src),
      [cm] "r"(c_mul),
      [ca] "r"(c_add));
}

__mlu_func__ inline void reduce4_inplace_f32(float* buf, int stride) {
  addadd_nram_f32(buf, buf, buf + stride, buf + 2 * stride, stride);
  __bang_add(buf, buf, buf + 3 * stride, stride);
}

__mlu_func__ inline void reduce8_inplace_f32(float* buf, int stride) {
  addadd_nram_f32(buf + 0 * stride,
                  buf + 0 * stride,
                  buf + 1 * stride,
                  buf + 2 * stride,
                  stride);
  addadd_nram_f32(buf + 3 * stride,
                  buf + 3 * stride,
                  buf + 4 * stride,
                  buf + 5 * stride,
                  stride);
  addadd_nram_f32(buf + 0 * stride,
                  buf + 0 * stride,
                  buf + 3 * stride,
                  buf + 6 * stride,
                  stride);
  __bang_add(buf + 0 * stride, buf + 0 * stride, buf + 7 * stride, stride);
}

// gain = 2 * sigmoid(J / 4) = 1 / (0.5 + 0.5 * exp(-J / 4)) = 1 / (0.5 +
// 2^(-0.25*log2e*J - 1)) in FP32
__mlu_func__ inline void compute_gain_f32(float* buf, int n) {
  bang::experimental::fusor<float>(buf, buf, n)
      .mul(-0.25f * kLog2E)
      .add(-1.0f)
      .pow2()
      .add(0.5f);
  __bang_recip(buf, buf, n);
}

// High-accuracy FP32 sigmoid: 1 / (1 + exp(-x)) via fusor pow2 + recip
// (preserves NaN/+-Inf)
__mlu_func__ inline void sigmoid_f32_hp(float* dst, const float* src, int n) {
  bang::experimental::fusor<float>(dst, const_cast<float*>(src), n)
      .mul(-kLog2E)
      .pow2()
      .add(1.0f);
  __bang_recip(dst, dst, n);
}

// High-accuracy FP32 0.25 * sigmoid(x) = 1 / (4 + 4 * exp(-x)) via fusor pow2 +
// recip. Folds the exact power-of-2 readout scale (* 0.25f) into sigmoid with
// zero extra mantissa error.
__mlu_func__ inline void sigmoid_f32_hp_qtr(float* dst,
                                            const float* src,
                                            int n) {
  bang::experimental::fusor<float>(dst, const_cast<float*>(src), n)
      .mul(-kLog2E)
      .add(2.0f)
      .pow2()
      .add(4.0f);
  __bang_recip(dst, dst, n);
}

// High-accuracy FP32 0.25 * sigmoid(x / 4) = 1 / (4 + 4 * exp(-x / 4)) via
// fusor pow2 + recip. Folds the exact power-of-2 * 0.25f scale for SiLU(d / 4)
// = d * sigmoid_f32_hp_qtr_div4(d).
__mlu_func__ inline void sigmoid_f32_hp_qtr_div4(float* dst,
                                                 const float* src,
                                                 int n) {
  bang::experimental::fusor<float>(dst, const_cast<float*>(src), n)
      .mul(-0.25f * kLog2E)
      .add(2.0f)
      .pow2()
      .add(4.0f);
  __bang_recip(dst, dst, n);
}

// ---------- Pure BF16 / FP32 transpose primitives ----------

template <int Steps>
__mlu_func__ inline void trans_sramJ_to_gainT_f32_async(float* dst_gt,
                                                        const bfloat16_t* src_j,
                                                        int m_deal,
                                                        int m_stride = 0) {
  const int ms_nram = (m_stride > 0) ? m_stride : m_deal;
  const int dhs = ms_nram * 4;
  auto emit = [&](int m_off, int m_len) {
    const int dsz = m_len * 2;
    __asm__ volatile(
        "trans.tiling.async.nram.sram.b16 [%[d]], [%[s]], "
        "8, %[ml], 8, 1, 0, 1, 0, 1, 0, 1, 0, "
        "%[dsz], 4, %[dhs], 1, 0, 1, 0, 1, 0, 1, 0, .cvt.f32.bf16();\n\t" ::
            [d] "r"(dst_gt + m_off),
        [s] "r"(src_j + m_off * 4),
        [ml] "r"(m_len),
        [dsz] "r"(dsz),
        [dhs] "r"(dhs));
  };
  if constexpr (Steps == 1) {
    emit(0, m_deal);
  } else {
    const int nf = m_deal >> 5;
    const int mr = m_deal & 31;
    if (nf > 0) {
      __asm__ volatile(
          "trans.tiling.async.nram.sram.b16 [%[d]], [%[s]], "
          "8, 32, 8, 1, 0, 1, 0, 1, 0, %[st], 256, "
          "64, 4, %[dhs], 1, 0, 1, 0, 1, 0, %[st], 128, .cvt.f32.bf16();\n\t" ::
              [d] "r"(dst_gt),
          [s] "r"(src_j),
          [st] "r"(nf),
          [dhs] "r"(dhs));
    }
    if (mr > 0) emit(nf << 5, mr);
  }
}

template <int H_c, int Steps>
__mlu_func__ inline void trans_sramB_to_BT_f32_async(float* dst_bt,
                                                     const bfloat16_t* src_b,
                                                     int m_deal,
                                                     int m_stride = 0,
                                                     int odd = 0) {
  const int ms_nram = (m_stride > 0) ? m_stride : m_deal;
  constexpr int H_cl = 4 * H_c;
  constexpr int m_src_stride = H_cl * 2;
  constexpr int n32 = H_c / 32;
  constexpr int rem = H_c - n32 * 32;
  const int dst_h_stride = ms_nram * 4;
  const int dhbs = 32 * dst_h_stride;
  const int off32 = (rem > 0 && odd) ? rem : 0;
  const int off_rem = (rem > 0 && odd) ? 0 : (n32 * 32);
  auto emit = [&](int m_off, int m_len) {
    const int dsz = m_len * 2;
    if constexpr (n32 > 0) {
      __asm__ volatile(
          "trans.tiling.async.nram.sram.b16 [%[d]], [%[s]], "
          "64, %[ml], %[ms], 1, 0, %[n32], 64, 1, 0, 1, 0, "
          "%[dsz], 32, %[dhs], 1, 0, %[n32], %[dhbs], 1, 0, 1, 0, "
          ".cvt.f32.bf16();\n\t" ::[d] "r"(dst_bt + off32 * ms_nram + m_off),
          [s] "r"(src_b + m_off * H_cl + off32),
          [ml] "r"(m_len),
          [ms] "r"(m_src_stride),
          [n32] "r"(n32),
          [dsz] "r"(dsz),
          [dhs] "r"(dst_h_stride),
          [dhbs] "r"(dhbs));
    }
    if constexpr (rem > 0) {
      constexpr int ssz = rem * 2;
      __asm__ volatile(
          "trans.tiling.async.nram.sram.b16 [%[d]], [%[s]], "
          "%[ssz], %[ml], %[ms], 1, 0, 1, 0, 1, 0, 1, 0, "
          "%[dsz], %[rem], %[dhs], 1, 0, 1, 0, 1, 0, 1, 0, "
          ".cvt.f32.bf16();\n\t" ::[d] "r"(dst_bt + off_rem * ms_nram + m_off),
          [s] "r"(src_b + m_off * H_cl + off_rem),
          [ssz] "r"(ssz),
          [ml] "r"(m_len),
          [ms] "r"(m_src_stride),
          [dsz] "r"(dsz),
          [rem] "r"(rem),
          [dhs] "r"(dst_h_stride));
    }
  };
  constexpr int m32_src_stride = 32 * m_src_stride;
  auto emit_multi32 = [&](int nf) {
    if constexpr (n32 > 0) {
      __asm__ volatile(
          "trans.tiling.async.nram.sram.b16 [%[d]], [%[s]], "
          "64, 32, %[ms], 1, 0, %[n32], 64, 1, 0, %[st], %[m32s], "
          "64, 32, %[dhs], 1, 0, %[n32], %[dhbs], 1, 0, %[st], 128, "
          ".cvt.f32.bf16();\n\t" ::[d] "r"(dst_bt + off32 * ms_nram),
          [s] "r"(src_b + off32),
          [ms] "r"(m_src_stride),
          [n32] "r"(n32),
          [st] "r"(nf),
          [m32s] "r"(m32_src_stride),
          [dhs] "r"(dst_h_stride),
          [dhbs] "r"(dhbs));
    }
    if constexpr (rem > 0) {
      constexpr int ssz = rem * 2;
      __asm__ volatile(
          "trans.tiling.async.nram.sram.b16 [%[d]], [%[s]], "
          "%[ssz], 32, %[ms], 1, 0, 1, 0, 1, 0, %[st], %[m32s], "
          "64, %[rem], %[dhs], 1, 0, 1, 0, 1, 0, %[st], 128, "
          ".cvt.f32.bf16();\n\t" ::[d] "r"(dst_bt + off_rem * ms_nram),
          [s] "r"(src_b + off_rem),
          [ssz] "r"(ssz),
          [ms] "r"(m_src_stride),
          [st] "r"(nf),
          [m32s] "r"(m32_src_stride),
          [rem] "r"(rem),
          [dhs] "r"(dst_h_stride));
    }
  };
  if constexpr (Steps == 1) {
    emit(0, m_deal);
  } else {
    const int nf = m_deal >> 5;
    const int mr = m_deal & 31;
    if (nf > 0) emit_multi32(nf);
    if (mr > 0) emit(nf << 5, mr);
  }
}

template <int H_c, int Steps>
__mlu_func__ inline void trans_sramX_2streams_f32_async(
    float* dst_yt_2s,
    const bfloat16_t* src_x_2s,
    int m_deal,
    int m_stride = 0,
    int odd = 0) {
  const int ms_nram = (m_stride > 0) ? m_stride : m_deal;
  constexpr int H_row = 4 * H_c;
  constexpr int s_src_stride = H_row * 2;
  constexpr int m_src_stride = 4 * H_row * 2;
  constexpr int n32 = H_c / 32;
  constexpr int rem = H_c - n32 * 32;
  const int dst_h_stride = ms_nram * 4;
  const int dst_s_stride = H_c * ms_nram * 4;
  const int dst_hblk_stride = 32 * dst_h_stride;
  const int off32 = (rem > 0 && odd) ? rem : 0;
  const int off_rem = (rem > 0 && odd) ? 0 : (n32 * 32);
  auto emit = [&](int m_off, int m_len) {
    const int dstsize_pre = m_len * 2;
    if constexpr (n32 > 0) {
      __asm__ volatile(
          "trans.tiling.async.nram.sram.b16 [%[d]], [%[s]], "
          "64, %[ml], %[ms], 1, 0, %[n32], 64, 2, %[ss], 1, 0, "
          "%[dsz], 32, %[dhs], 1, 0, %[n32], %[dhbs], 2, %[dss], 1, 0, "
          ".cvt.f32.bf16();\n\t" ::[d] "r"(dst_yt_2s + off32 * ms_nram + m_off),
          [s] "r"(src_x_2s + m_off * (4 * H_row) + off32),
          [ml] "r"(m_len),
          [ms] "r"(m_src_stride),
          [n32] "r"(n32),
          [ss] "r"(s_src_stride),
          [dsz] "r"(dstsize_pre),
          [dhs] "r"(dst_h_stride),
          [dhbs] "r"(dst_hblk_stride),
          [dss] "r"(dst_s_stride));
    }
    if constexpr (rem > 0) {
      constexpr int src_b = rem * 2;
      __asm__ volatile(
          "trans.tiling.async.nram.sram.b16 [%[d]], [%[s]], "
          "%[ssz], %[ml], %[ms], 1, 0, 1, 0, 2, %[ss], 1, 0, "
          "%[dsz], %[rem], %[dhs], 1, 0, 1, 0, 2, %[dss], 1, 0, "
          ".cvt.f32.bf16();\n\t" ::[d] "r"(dst_yt_2s + off_rem * ms_nram +
                                           m_off),
          [s] "r"(src_x_2s + m_off * (4 * H_row) + off_rem),
          [ssz] "r"(src_b),
          [ml] "r"(m_len),
          [ms] "r"(m_src_stride),
          [ss] "r"(s_src_stride),
          [dsz] "r"(dstsize_pre),
          [rem] "r"(rem),
          [dhs] "r"(dst_h_stride),
          [dss] "r"(dst_s_stride));
    }
  };
  constexpr int m32_src_stride = 32 * m_src_stride;
  auto emit_multi32 = [&](int nf) {
    if constexpr (n32 > 0) {
      __asm__ volatile(
          "trans.tiling.async.nram.sram.b16 [%[d]], [%[s]], "
          "64, 32, %[ms], 1, 0, %[n32], 64, 2, %[ss], %[st], %[m32s], "
          "64, 32, %[dhs], 1, 0, %[n32], %[dhbs], 2, %[dss], %[st], 128, "
          ".cvt.f32.bf16();\n\t" ::[d] "r"(dst_yt_2s + off32 * ms_nram),
          [s] "r"(src_x_2s + off32),
          [ms] "r"(m_src_stride),
          [n32] "r"(n32),
          [ss] "r"(s_src_stride),
          [st] "r"(nf),
          [m32s] "r"(m32_src_stride),
          [dhs] "r"(dst_h_stride),
          [dhbs] "r"(dst_hblk_stride),
          [dss] "r"(dst_s_stride));
    }
    if constexpr (rem > 0) {
      constexpr int src_b = rem * 2;
      __asm__ volatile(
          "trans.tiling.async.nram.sram.b16 [%[d]], [%[s]], "
          "%[ssz], 32, %[ms], 1, 0, 1, 0, 2, %[ss], %[st], %[m32s], "
          "64, %[rem], %[dhs], 1, 0, 1, 0, 2, %[dss], %[st], 128, "
          ".cvt.f32.bf16();\n\t" ::[d] "r"(dst_yt_2s + off_rem * ms_nram),
          [s] "r"(src_x_2s + off_rem),
          [ssz] "r"(src_b),
          [ms] "r"(m_src_stride),
          [ss] "r"(s_src_stride),
          [st] "r"(nf),
          [m32s] "r"(m32_src_stride),
          [rem] "r"(rem),
          [dhs] "r"(dst_h_stride),
          [dss] "r"(dst_s_stride));
    }
  };
  if constexpr (Steps == 1) {
    emit(0, m_deal);
  } else {
    const int nf = m_deal >> 5;
    const int mr = m_deal & 31;
    if (nf > 0) emit_multi32(nf);
    if (mr > 0) emit(nf << 5, mr);
  }
}

// Single-stream SRAM [m_deal, 4, H_cl] -> NRAM FP32 [H_c, ms_nram] (for ready
// zero-b2f Stage 2b)
template <int H_c, int Steps>
__mlu_func__ inline void trans_sramX_1stream_f32_async(
    float* dst_yt_1s,
    const bfloat16_t* src_x_1s,
    int m_deal,
    int m_stride = 0,
    int odd = 0) {
  const int ms_nram = (m_stride > 0) ? m_stride : m_deal;
  constexpr int H_row = 4 * H_c;
  constexpr int m_src_stride = 4 * H_row * 2;
  constexpr int n32 = H_c / 32;
  constexpr int rem = H_c - n32 * 32;
  const int dst_h_stride = ms_nram * 4;
  const int dst_hblk_stride = 32 * dst_h_stride;
  const int off32 = (rem > 0 && odd) ? rem : 0;
  const int off_rem = (rem > 0 && odd) ? 0 : (n32 * 32);
  auto emit = [&](int m_off, int m_len) {
    const int dstsize_pre = m_len * 2;
    if constexpr (n32 > 0) {
      __asm__ volatile(
          "trans.tiling.async.nram.sram.b16 [%[d]], [%[s]], "
          "64, %[ml], %[ms], 1, 0, %[n32], 64, 1, 0, 1, 0, "
          "%[dsz], 32, %[dhs], 1, 0, %[n32], %[dhbs], 1, 0, 1, 0, "
          ".cvt.f32.bf16();\n\t" ::[d] "r"(dst_yt_1s + off32 * ms_nram + m_off),
          [s] "r"(src_x_1s + m_off * (4 * H_row) + off32),
          [ml] "r"(m_len),
          [ms] "r"(m_src_stride),
          [n32] "r"(n32),
          [dsz] "r"(dstsize_pre),
          [dhs] "r"(dst_h_stride),
          [dhbs] "r"(dst_hblk_stride));
    }
    if constexpr (rem > 0) {
      constexpr int src_b = rem * 2;
      __asm__ volatile(
          "trans.tiling.async.nram.sram.b16 [%[d]], [%[s]], "
          "%[ssz], %[ml], %[ms], 1, 0, 1, 0, 1, 0, 1, 0, "
          "%[dsz], %[rem], %[dhs], 1, 0, 1, 0, 1, 0, 1, 0, "
          ".cvt.f32.bf16();\n\t" ::[d] "r"(dst_yt_1s + off_rem * ms_nram +
                                           m_off),
          [s] "r"(src_x_1s + m_off * (4 * H_row) + off_rem),
          [ssz] "r"(src_b),
          [ml] "r"(m_len),
          [ms] "r"(m_src_stride),
          [dsz] "r"(dstsize_pre),
          [rem] "r"(rem),
          [dhs] "r"(dst_h_stride));
    }
  };
  constexpr int m32_src_stride = 32 * m_src_stride;
  auto emit_multi32 = [&](int nf) {
    if constexpr (n32 > 0) {
      __asm__ volatile(
          "trans.tiling.async.nram.sram.b16 [%[d]], [%[s]], "
          "64, 32, %[ms], 1, 0, %[n32], 64, 1, 0, %[st], %[m32s], "
          "64, 32, %[dhs], 1, 0, %[n32], %[dhbs], 1, 0, %[st], 128, "
          ".cvt.f32.bf16();\n\t" ::[d] "r"(dst_yt_1s + off32 * ms_nram),
          [s] "r"(src_x_1s + off32),
          [ms] "r"(m_src_stride),
          [n32] "r"(n32),
          [st] "r"(nf),
          [m32s] "r"(m32_src_stride),
          [dhs] "r"(dst_h_stride),
          [dhbs] "r"(dst_hblk_stride));
    }
    if constexpr (rem > 0) {
      constexpr int src_b = rem * 2;
      __asm__ volatile(
          "trans.tiling.async.nram.sram.b16 [%[d]], [%[s]], "
          "%[ssz], 32, %[ms], 1, 0, 1, 0, 1, 0, %[st], %[m32s], "
          "64, %[rem], %[dhs], 1, 0, 1, 0, 1, 0, %[st], 128, "
          ".cvt.f32.bf16();\n\t" ::[d] "r"(dst_yt_1s + off_rem * ms_nram),
          [s] "r"(src_x_1s + off_rem),
          [ssz] "r"(src_b),
          [ms] "r"(m_src_stride),
          [st] "r"(nf),
          [m32s] "r"(m32_src_stride),
          [rem] "r"(rem),
          [dhs] "r"(dst_h_stride));
    }
  };
  if constexpr (Steps == 1) {
    emit(0, m_deal);
  } else {
    const int nf = m_deal >> 5;
    const int mr = m_deal & 31;
    if (nf > 0) emit_multi32(nf);
    if (mr > 0) emit(nf << 5, mr);
  }
}

// Pure BF16 transpose NRAM [NS, H_c, ms_nram] -> SRAM [m_deal, 4, H_cl] (ZERO
// dtype conversion!)
template <int H_c, int NS = 4>
__mlu_func__ inline void trans_YT_bf16_to_sramY_bf16_async(
    bfloat16_t* dst_sram_y,
    const bfloat16_t* src_yt,
    int m_deal,
    int m_stride = 0) {
  const int ms_nram = (m_stride > 0) ? m_stride : m_deal;
  constexpr int H_cl = 4 * H_c;
  constexpr int dst_s_stride = H_cl * 2;
  constexpr int dst_m_stride = 4 * H_cl * 2;
  constexpr int n32 = H_c / 32;
  constexpr int rem = H_c - n32 * 32;
  const int src_h_stride = ms_nram * 2;
  const int src_s_stride = H_c * ms_nram * 2;
  const int shbs = 32 * src_h_stride;
  const int off_n32 = (rem > 0 && (coreId & 1)) ? rem : 0;
  const int off_rem = (rem > 0 && (coreId & 1)) ? 0 : (n32 * 32);
  const int nf = m_deal >> 5;
  const int mr = m_deal & 31;
  if (nf > 0) {
    constexpr int m32_dst_stride = 32 * dst_m_stride;
    if constexpr (n32 > 0) {
      __asm__ volatile(
          "trans.tiling.async.sram.nram.b16 [%[d]], [%[s]], "
          "64, 32, %[src_hs], 1, 0, %[n32], %[shbs], %[ns], %[sss], %[st], 64, "
          "64, 32, %[dms], 1, 0, %[n32], 64, %[ns], %[dss], %[st], "
          "%[m32d];\n\t" ::[d] "r"(dst_sram_y + off_n32),
          [s] "r"(src_yt + off_n32 * ms_nram),
          [src_hs] "r"(src_h_stride),
          [n32] "r"(n32),
          [shbs] "r"(shbs),
          [ns] "i"(NS),
          [sss] "r"(src_s_stride),
          [st] "r"(nf),
          [dms] "r"(dst_m_stride),
          [dss] "r"(dst_s_stride),
          [m32d] "r"(m32_dst_stride));
    }
    if constexpr (rem > 0) {
      constexpr int dsz = rem * 2;
      __asm__ volatile(
          "trans.tiling.async.sram.nram.b16 [%[d]], [%[s]], "
          "64, %[rem], %[src_hs], 1, 0, 1, 0, %[ns], %[sss], %[st], 64, "
          "%[dsz], 32, %[dms], 1, 0, 1, 0, %[ns], %[dss], %[st], "
          "%[m32d];\n\t" ::[d] "r"(dst_sram_y + off_rem),
          [s] "r"(src_yt + off_rem * ms_nram),
          [rem] "r"(rem),
          [src_hs] "r"(src_h_stride),
          [ns] "i"(NS),
          [sss] "r"(src_s_stride),
          [st] "r"(nf),
          [dsz] "r"(dsz),
          [dms] "r"(dst_m_stride),
          [dss] "r"(dst_s_stride),
          [m32d] "r"(m32_dst_stride));
    }
  }
  if (mr > 0) {
    const int m_off = nf << 5;
    const int src_b = mr * 2;
    if constexpr (n32 > 0) {
      __asm__ volatile(
          "trans.tiling.async.sram.nram.b16 [%[d]], [%[s]], "
          "%[ssz], 32, %[src_hs], 1, 0, %[n32], %[shbs], %[ns], %[sss], 1, 0, "
          "64, %[ml], %[dms], 1, 0, %[n32], 64, %[ns], %[dss], 1, 0;\n\t" ::
              [d] "r"(dst_sram_y + m_off * (4 * H_cl) + off_n32),
          [s] "r"(src_yt + off_n32 * ms_nram + m_off),
          [ssz] "r"(src_b),
          [src_hs] "r"(src_h_stride),
          [n32] "r"(n32),
          [shbs] "r"(shbs),
          [ns] "i"(NS),
          [sss] "r"(src_s_stride),
          [ml] "r"(mr),
          [dms] "r"(dst_m_stride),
          [dss] "r"(dst_s_stride));
    }
    if constexpr (rem > 0) {
      constexpr int dsz = rem * 2;
      __asm__ volatile(
          "trans.tiling.async.sram.nram.b16 [%[d]], [%[s]], "
          "%[ssz], %[rem], %[src_hs], 1, 0, 1, 0, %[ns], %[sss], 1, 0, "
          "%[dsz], %[ml], %[dms], 1, 0, 1, 0, %[ns], %[dss], 1, 0;\n\t" ::
              [d] "r"(dst_sram_y + m_off * (4 * H_cl) + off_rem),
          [s] "r"(src_yt + off_rem * ms_nram + m_off),
          [ssz] "r"(src_b),
          [rem] "r"(rem),
          [src_hs] "r"(src_h_stride),
          [ns] "i"(NS),
          [sss] "r"(src_s_stride),
          [dsz] "r"(dsz),
          [ml] "r"(mr),
          [dms] "r"(dst_m_stride),
          [dss] "r"(dst_s_stride));
    }
  }
}

// Pure FP32 NRAM transpose [4, H_c, m_src_stride] -> [m_len, K_c] (exact FP32,
// handles Qwen4 & Flash [4,64]++[4,16])
template <int H_c>
__mlu_func__ inline void trans_unit_f32_to_row_f32_async(float* dst_row,
                                                         const float* src_unit,
                                                         int m_len,
                                                         int m_src_stride,
                                                         int cid) {
  constexpr int K_c = 4 * H_c;
  const int ss1 = m_src_stride * 4;
  const int ss3 = 16 * ss1;
  const int sss = H_c * ss1;
  constexpr int ds1 = K_c * 4;
  constexpr int d16 = 16 * ds1;
  const int nf = m_len >> 4;
  const int mr = m_len & 15;

  if constexpr (H_c == 64) {
    // Qwen4: K_c = 256 = 16 * 16 floats contiguous
    if (nf > 0) {
      __asm__ volatile(
          "trans.tiling.async.nram.nram.b32 [%[d]], [%[s]], "
          "64, 16, %[ss1], 1, 0, 16, %[ss3], 1, 0, %[kb], 64, "
          "64, 16, %[ds1], 1, 0, 16, 64, 1, 0, %[kb], %[d16];\n\t" ::[d] "r"(
              dst_row),
          [s] "r"(src_unit),
          [ss1] "r"(ss1),
          [ss3] "r"(ss3),
          [kb] "r"(nf),
          [ds1] "r"(ds1),
          [d16] "r"(d16));
    }
    if (mr > 0) {
      const int mo = nf << 4;
      const int ssz = mr * 4;
      __asm__ volatile(
          "trans.tiling.async.nram.nram.b32 [%[d]], [%[s]], "
          "%[ssz], 16, %[ss1], 1, 0, 16, %[ss3], 1, 0, 1, 0, "
          "64, %[ml], %[ds1], 1, 0, 16, 64, 1, 0, 1, 0;\n\t" ::[d] "r"(
              dst_row + mo * K_c),
          [s] "r"(src_unit + mo),
          [ssz] "r"(ssz),
          [ss1] "r"(ss1),
          [ss3] "r"(ss3),
          [ml] "r"(mr),
          [ds1] "r"(ds1));
    }
  } else {
    // Flash: H_c = 80 -> split into [4, 64] at offset 0 and [4, 16] at offset
    // 256 (matching pm permutation)
    const int off64 = (cid & 1) ? 16 : 0;
    const int off16 = (cid & 1) ? 0 : 64;
    if (nf > 0) {
      __asm__ volatile(
          "trans.tiling.async.nram.nram.b32 [%[d]], [%[s]], "
          "64, 16, %[ss1], 1, 0, 4, %[ss3], 4, %[sss], %[kb], 64, "
          "64, 16, %[ds1], 1, 0, 4, 64, 4, 256, %[kb], %[d16];\n\t" ::[d] "r"(
              dst_row),
          [s] "r"(src_unit + off64 * m_src_stride),
          [ss1] "r"(ss1),
          [ss3] "r"(ss3),
          [sss] "r"(sss),
          [kb] "r"(nf),
          [ds1] "r"(ds1),
          [d16] "r"(d16));
      __asm__ volatile(
          "trans.tiling.async.nram.nram.b32 [%[d]], [%[s]], "
          "64, 16, %[ss1], 1, 0, 1, 0, 4, %[sss], %[kb], 64, "
          "64, 16, %[ds1], 1, 0, 1, 0, 4, 64, %[kb], %[d16];\n\t" ::[d] "r"(
              dst_row + 256),
          [s] "r"(src_unit + off16 * m_src_stride),
          [ss1] "r"(ss1),
          [sss] "r"(sss),
          [kb] "r"(nf),
          [ds1] "r"(ds1),
          [d16] "r"(d16));
    }
    if (mr > 0) {
      const int mo = nf << 4;
      const int ssz = mr * 4;
      __asm__ volatile(
          "trans.tiling.async.nram.nram.b32 [%[d]], [%[s]], "
          "%[ssz], 16, %[ss1], 1, 0, 4, %[ss3], 4, %[sss], 1, 0, "
          "64, %[ml], %[ds1], 1, 0, 4, 64, 4, 256, 1, 0;\n\t" ::[d] "r"(
              dst_row + mo * K_c),
          [s] "r"(src_unit + off64 * m_src_stride + mo),
          [ssz] "r"(ssz),
          [ss1] "r"(ss1),
          [ss3] "r"(ss3),
          [sss] "r"(sss),
          [ml] "r"(mr),
          [ds1] "r"(ds1));
      __asm__ volatile(
          "trans.tiling.async.nram.nram.b32 [%[d]], [%[s]], "
          "%[ssz], 16, %[ss1], 1, 0, 1, 0, 4, %[sss], 1, 0, "
          "64, %[ml], %[ds1], 1, 0, 1, 0, 4, 64, 1, 0;\n\t" ::[d] "r"(
              dst_row + mo * K_c + 256),
          [s] "r"(src_unit + off16 * m_src_stride + mo),
          [ssz] "r"(ssz),
          [ss1] "r"(ss1),
          [sss] "r"(sss),
          [ml] "r"(mr),
          [ds1] "r"(ds1));
    }
  }
}

// Single-stream FP32 NRAM transpose [64, m_src_stride] -> [m_len, 4, 64] at
// dst_row_s (= unit_row + stream_idx * 64) for Qwen4 (H_c == 64, K_c == 256).
__mlu_func__ inline void trans_unit_1stream_qwen4_async(float* dst_row_s,
                                                        const float* src_unit_s,
                                                        int32_t m_len,
                                                        int32_t m_src_stride) {
  constexpr int32_t kKc = 256;
  const int32_t ss1 = m_src_stride * 4;
  const int32_t ss3 = 16 * ss1;
  constexpr int32_t kDs1 = kKc * 4;
  constexpr int32_t kD16 = 16 * kDs1;
  const int32_t nf = m_len >> 4;
  const int32_t mr = m_len & 15;
  if (nf > 0) {
    __asm__ volatile(
        "trans.tiling.async.nram.nram.b32 [%[d]], [%[s]], "
        "64, 16, %[ss1], 1, 0, 4, %[ss3], 1, 0, %[kb], 64, "
        "64, 16, %[ds1], 1, 0, 4, 64, 1, 0, %[kb], %[d16];\n\t" ::[d] "r"(
            dst_row_s),
        [s] "r"(src_unit_s),
        [ss1] "r"(ss1),
        [ss3] "r"(ss3),
        [kb] "r"(nf),
        [ds1] "r"(kDs1),
        [d16] "r"(kD16)
        : "memory");
  }
  if (mr > 0) {
    const int32_t mo = nf << 4;
    const int32_t ssz = mr * 4;
    __asm__ volatile(
        "trans.tiling.async.nram.nram.b32 [%[d]], [%[s]], "
        "%[ssz], 16, %[ss1], 1, 0, 4, %[ss3], 1, 0, 1, 0, "
        "64, %[ml], %[ds1], 1, 0, 4, 64, 1, 0, 1, 0;\n\t" ::[d] "r"(dst_row_s +
                                                                    mo * kKc),
        [s] "r"(src_unit_s + mo),
        [ssz] "r"(ssz),
        [ss1] "r"(ss1),
        [ss3] "r"(ss3),
        [ml] "r"(mr),
        [ds1] "r"(kDs1)
        : "memory");
  }
}

// ---------- MLISA MPU & IPU IO & Sync primitives ----------

__mlu_func__ inline void mpu_ld_sram_1d_io1(void* dst,
                                            const void* src,
                                            int bytes) {
  __asm__ volatile(
      "ld.async.sram.gdram.io1.scmnormal [%[d]], [%[s]], %[sz];\n\t" ::[d] "r"(
          dst),
      [s] "r"(src),
      [sz] "r"(bytes));
}

template <bool Transient = false>
__mlu_func__ inline void mpu_ld_sram_2d_io0(void* dst,
                                            const void* src,
                                            int size_b,
                                            int dst_stride,
                                            int src_stride,
                                            int segnum) {
  if constexpr (Transient) {
    __asm__ volatile(
        "ld.stride.async.sram.gdram.io0.scmtransient [%[d]], [%[s]], %[sz], "
        "%[ds], %[ss], %[sn];\n\t" ::[d] "r"(dst),
        [s] "r"(src),
        [sz] "r"(size_b),
        [ds] "r"(dst_stride),
        [ss] "r"(src_stride),
        [sn] "r"(segnum));
  } else {
    __asm__ volatile(
        "ld.stride.async.sram.gdram.io0.scmnormal [%[d]], [%[s]], %[sz], "
        "%[ds], %[ss], %[sn];\n\t" ::[d] "r"(dst),
        [s] "r"(src),
        [sz] "r"(size_b),
        [ds] "r"(dst_stride),
        [ss] "r"(src_stride),
        [sn] "r"(segnum));
  }
}

template <bool Transient = false>
__mlu_func__ inline void mpu_ld_sram_2d_io1(void* dst,
                                            const void* src,
                                            int size_b,
                                            int dst_stride,
                                            int src_stride,
                                            int segnum) {
  if constexpr (Transient) {
    __asm__ volatile(
        "ld.stride.async.sram.gdram.io1.scmtransient [%[d]], [%[s]], %[sz], "
        "%[ds], %[ss], %[sn];\n\t" ::[d] "r"(dst),
        [s] "r"(src),
        [sz] "r"(size_b),
        [ds] "r"(dst_stride),
        [ss] "r"(src_stride),
        [sn] "r"(segnum));
  } else {
    __asm__ volatile(
        "ld.stride.async.sram.gdram.io1.scmnormal [%[d]], [%[s]], %[sz], "
        "%[ds], %[ss], %[sn];\n\t" ::[d] "r"(dst),
        [s] "r"(src),
        [sz] "r"(size_b),
        [ds] "r"(dst_stride),
        [ss] "r"(src_stride),
        [sn] "r"(segnum));
  }
}

template <bool Transient = false>
__mlu_func__ inline void mpu_st_sram_2d_io0(void* dst,
                                            const void* src,
                                            int size_b,
                                            int dst_stride,
                                            int src_stride,
                                            int segnum) {
  if constexpr (Transient) {
    __asm__ volatile(
        "st.stride.async.gdram.sram.io0.dcmtransient [%[d]], [%[s]], %[sz], "
        "%[ds], %[ss], %[sn];\n\t" ::[d] "r"(dst),
        [s] "r"(src),
        [sz] "r"(size_b),
        [ds] "r"(dst_stride),
        [ss] "r"(src_stride),
        [sn] "r"(segnum));
  } else {
    __asm__ volatile(
        "st.stride.async.gdram.sram.io0.dcmnormal [%[d]], [%[s]], %[sz], "
        "%[ds], %[ss], %[sn];\n\t" ::[d] "r"(dst),
        [s] "r"(src),
        [sz] "r"(size_b),
        [ds] "r"(dst_stride),
        [ss] "r"(src_stride),
        [sn] "r"(segnum));
  }
}

template <bool Transient = false>
__mlu_func__ inline void mpu_st_sram_2d_io1(void* dst,
                                            const void* src,
                                            int size_b,
                                            int dst_stride,
                                            int src_stride,
                                            int segnum) {
  if constexpr (Transient) {
    __asm__ volatile(
        "st.stride.async.gdram.sram.io1.dcmtransient [%[d]], [%[s]], %[sz], "
        "%[ds], %[ss], %[sn];\n\t" ::[d] "r"(dst),
        [s] "r"(src),
        [sz] "r"(size_b),
        [ds] "r"(dst_stride),
        [ss] "r"(src_stride),
        [sn] "r"(segnum));
  } else {
    __asm__ volatile(
        "st.stride.async.gdram.sram.io1.dcmnormal [%[d]], [%[s]], %[sz], "
        "%[ds], %[ss], %[sn];\n\t" ::[d] "r"(dst),
        [s] "r"(src),
        [sz] "r"(size_b),
        [ds] "r"(dst_stride),
        [ss] "r"(src_stride),
        [sn] "r"(segnum));
  }
}

__mlu_func__ inline void ld_wram_lt16_io0(void* wram_dst,
                                          const void* gdram_src,
                                          int chunk_bytes) {
  __asm__ volatile(
      "ld.stride.async.wram.gdram.io0.scmtransient [%[d]], [%[s]], %[sz], "
      "%[ds], %[ss], 15;\n\t" ::[d] "r"(wram_dst),
      [s] "r"(gdram_src),
      [sz] "r"(chunk_bytes),
      [ds] "r"(kWramLtStride),
      [ss] "r"(chunk_bytes));
}

__mlu_func__ inline void ld_wram_lt0_io0(void* wram_dst,
                                         const void* gdram_src,
                                         int bytes) {
  __asm__ volatile(
      "ld.stride.async.wram.gdram.io0.scmtransient [%[d]], [%[s]], %[sz], "
      "%[ds], %[ss], 0;\n\t" ::[d] "r"(wram_dst),
      [s] "r"(gdram_src),
      [sz] "r"(bytes),
      [ds] "r"(kWramLtStride),
      [ss] "r"(bytes));
}

template <int Segs>
__mlu_func__ inline void ld_wram_ltN_io0(void* wram_dst,
                                         const void* gdram_src,
                                         int chunk_bytes) {
  __asm__ volatile(
      "ld.stride.async.wram.gdram.io0.scmtransient [%[d]], [%[s]], %[sz], "
      "%[ds], %[ss], %[sn];\n\t" ::[d] "r"(wram_dst),
      [s] "r"(gdram_src),
      [sz] "r"(chunk_bytes),
      [ds] "r"(kWramLtStride),
      [ss] "r"(chunk_bytes),
      [sn] "i"(Segs));
}

template <int Segs>
__mlu_func__ inline void ld_wram_ltN_io1(void* wram_dst,
                                         const void* gdram_src,
                                         int chunk_bytes) {
  __asm__ volatile(
      "ld.stride.async.wram.gdram.io1.scmtransient [%[d]], [%[s]], %[sz], "
      "%[ds], %[ss], %[sn];\n\t" ::[d] "r"(wram_dst),
      [s] "r"(gdram_src),
      [sz] "r"(chunk_bytes),
      [ds] "r"(kWramLtStride),
      [ss] "r"(chunk_bytes),
      [sn] "i"(Segs));
}

__mlu_func__ inline void ld_wram_lt16_io1(void* wram_dst,
                                          const void* gdram_src,
                                          int chunk_bytes) {
  __asm__ volatile(
      "ld.stride.async.wram.gdram.io1.scmtransient [%[d]], [%[s]], %[sz], "
      "%[ds], %[ss], 15;\n\t" ::[d] "r"(wram_dst),
      [s] "r"(gdram_src),
      [sz] "r"(chunk_bytes),
      [ds] "r"(kWramLtStride),
      [ss] "r"(chunk_bytes));
}

__mlu_func__ inline void ld_nram_1d_io0(void* dst, const void* src, int bytes) {
  __asm__ volatile(
      "ld.async.nram.gdram.io0.scmnormal [%[d]], [%[s]], %[sz];\n\t" ::[d] "r"(
          dst),
      [s] "r"(src),
      [sz] "r"(bytes));
}

__mlu_func__ inline void ld_nram_1d_io1(void* dst, const void* src, int bytes) {
  __asm__ volatile(
      "ld.async.nram.gdram.io1.scmnormal [%[d]], [%[s]], %[sz];\n\t" ::[d] "r"(
          dst),
      [s] "r"(src),
      [sz] "r"(bytes));
}

__mlu_func__ inline void ld_nram_2d_io0(void* dst,
                                        const void* src,
                                        int size_b,
                                        int dst_stride,
                                        int src_stride,
                                        int segnum) {
  __asm__ volatile(
      "ld.stride.async.nram.gdram.io0.scmnormal [%[d]], [%[s]], %[sz], %[ds], "
      "%[ss], %[sn];\n\t" ::[d] "r"(dst),
      [s] "r"(src),
      [sz] "r"(size_b),
      [ds] "r"(dst_stride),
      [ss] "r"(src_stride),
      [sn] "r"(segnum));
}

__mlu_func__ inline void st_nram_1d_io0(void* dst, const void* src, int bytes) {
  __asm__ volatile(
      "st.async.gdram.nram.io0.dcmnormal [%[d]], [%[s]], %[sz];\n\t" ::[d] "r"(
          dst),
      [s] "r"(src),
      [sz] "r"(bytes));
}

__mlu_func__ inline void st_nram_1d_io1(void* dst, const void* src, int bytes) {
  __asm__ volatile(
      "st.async.gdram.nram.io1.dcmnormal [%[d]], [%[s]], %[sz];\n\t" ::[d] "r"(
          dst),
      [s] "r"(src),
      [sz] "r"(bytes));
}

template <bool Transient = false>
__mlu_func__ inline void st_nram_2d_io0(void* dst,
                                        const void* src,
                                        int size_b,
                                        int dst_stride,
                                        int src_stride,
                                        int segnum) {
  if constexpr (Transient) {
    __asm__ volatile(
        "st.stride.async.gdram.nram.io0.dcmtransient [%[d]], [%[s]], %[sz], "
        "%[ds], %[ss], %[sn];\n\t" ::[d] "r"(dst),
        [s] "r"(src),
        [sz] "r"(size_b),
        [ds] "r"(dst_stride),
        [ss] "r"(src_stride),
        [sn] "r"(segnum));
  } else {
    __asm__ volatile(
        "st.stride.async.gdram.nram.io0.dcmnormal [%[d]], [%[s]], %[sz], "
        "%[ds], %[ss], %[sn];\n\t" ::[d] "r"(dst),
        [s] "r"(src),
        [sz] "r"(size_b),
        [ds] "r"(dst_stride),
        [ss] "r"(src_stride),
        [sn] "r"(segnum));
  }
}

template <bool Transient = false>
__mlu_func__ inline void st_nram_2d_io1(void* dst,
                                        const void* src,
                                        int size_b,
                                        int dst_stride,
                                        int src_stride,
                                        int segnum) {
  if constexpr (Transient) {
    __asm__ volatile(
        "st.stride.async.gdram.nram.io1.dcmtransient [%[d]], [%[s]], %[sz], "
        "%[ds], %[ss], %[sn];\n\t" ::[d] "r"(dst),
        [s] "r"(src),
        [sz] "r"(size_b),
        [ds] "r"(dst_stride),
        [ss] "r"(src_stride),
        [sn] "r"(segnum));
  } else {
    __asm__ volatile(
        "st.stride.async.gdram.nram.io1.dcmnormal [%[d]], [%[s]], %[sz], "
        "%[ds], %[ss], %[sn];\n\t" ::[d] "r"(dst),
        [s] "r"(src),
        [sz] "r"(size_b),
        [ds] "r"(dst_stride),
        [ss] "r"(src_stride),
        [sn] "r"(segnum));
  }
}

__mlu_func__ inline void sync_pio0_csimd() {
  __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
}
__mlu_func__ inline void sync_pio1_csimd() {
  __asm__ volatile("sync.pio1.csimd;\n\t" ::: "memory");
}
__mlu_func__ inline void sync_psimd_cio0() {
  __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
}
__mlu_func__ inline void sync_psimd_cio1() {
  __asm__ volatile("sync.psimd.cio1;\n\t" ::: "memory");
}
__mlu_func__ inline void sync_psimd_cmv() {
  __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
}
__mlu_func__ inline void sync_pmv_csimd() {
  __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
}

__mlu_func__ inline void barrier_global_io1_only(int32_t lock_id) {
  __asm__ volatile(
      "barrier.sync.global.pio1.cio1 %[id], 32;\n\t" ::[id] "r"(lock_id)
      : "memory");
}
__mlu_func__ inline void barrier_global_io0_only(int32_t lock_id) {
  __asm__ volatile(
      "barrier.sync.global.pio0.cio0 %[id], 32;\n\t" ::[id] "r"(lock_id)
      : "memory");
}
__mlu_func__ inline void barrier_global_pio0_cio0_cio1(int32_t lock_id) {
  __asm__ volatile(
      "barrier.sync.global.pio0.cio0.cio1 %[id], 32;\n\t" ::[id] "r"(lock_id)
      : "memory");
}
__mlu_func__ inline void barrier_local_pmv_cmv_4(int32_t lock_id) {
  __asm__ volatile(
      "barrier.sync.local.pmv.cmv %[id], 4;\n\t" ::[id] "r"(lock_id)
      : "memory");
}
__mlu_func__ inline void barrier_arrive_local_pio0_5(int32_t lock_id) {
  __asm__ volatile("barrier.arrive.local.pio0 %[id], 5;\n\t" ::[id] "r"(lock_id)
                   : "memory");
}
__mlu_func__ inline void barrier_arrive_local_pio1_5(int32_t lock_id) {
  __asm__ volatile("barrier.arrive.local.pio1 %[id], 5;\n\t" ::[id] "r"(lock_id)
                   : "memory");
}
__mlu_func__ inline void barrier_arrive_local_pio0_pio1_5(int32_t lock_id) {
  __asm__ volatile(
      "barrier.arrive.local.pio0.pio1 %[id], 5;\n\t" ::[id] "r"(lock_id)
      : "memory");
}
__mlu_func__ inline void barrier_arrive_local_pmv_5(int32_t lock_id) {
  __asm__ volatile("barrier.arrive.local.pmv %[id], 5;\n\t" ::[id] "r"(lock_id)
                   : "memory");
}
__mlu_func__ inline void barrier_sync_local_cmv_5(int32_t lock_id) {
  __asm__ volatile("barrier.sync.local.cmv %[id], 5;\n\t" ::[id] "r"(lock_id)
                   : "memory");
}
__mlu_func__ inline void barrier_sync_local_cio0_cio1_5(int32_t lock_id) {
  __asm__ volatile(
      "barrier.sync.local.cio0.cio1 %[id], 5;\n\t" ::[id] "r"(lock_id)
      : "memory");
}

template <int H_c>
__mlu_func__ inline void fuse_stream_combine_to_bf16_u4(bfloat16_t* dst_yt,
                                                        const float* Vs,
                                                        const float* BT,
                                                        const float* gain,
                                                        int ms) {
  float* g = const_cast<float*>(gain);
  for (int h = 0; h < H_c; h += 4) {
    bang::experimental::fusor<float>(
        dst_yt + (h + 0) * ms, const_cast<float*>(BT + (h + 0) * ms), ms)
        .mul(g)
        .add(const_cast<float*>(Vs + (h + 0) * ms))
        .cvt_rn<bfloat16_t>();
    bang::experimental::fusor<float>(
        dst_yt + (h + 1) * ms, const_cast<float*>(BT + (h + 1) * ms), ms)
        .mul(g)
        .add(const_cast<float*>(Vs + (h + 1) * ms))
        .cvt_rn<bfloat16_t>();
    bang::experimental::fusor<float>(
        dst_yt + (h + 2) * ms, const_cast<float*>(BT + (h + 2) * ms), ms)
        .mul(g)
        .add(const_cast<float*>(Vs + (h + 2) * ms))
        .cvt_rn<bfloat16_t>();
    bang::experimental::fusor<float>(
        dst_yt + (h + 3) * ms, const_cast<float*>(BT + (h + 3) * ms), ms)
        .mul(g)
        .add(const_cast<float*>(Vs + (h + 3) * ms))
        .cvt_rn<bfloat16_t>();
  }
}

// Low-scratch FP32 sumsq over H_c (uses only 2*ms floats = <=2 KiB scratch!)
template <int H_c>
__mlu_func__ inline void fuse_stream_sumsq_f32(const float* Ys,
                                               float* sumsq,
                                               float* acc0,
                                               float* acc1,
                                               int ms) {
  __bang_mul(acc0, Ys + 0 * ms, Ys + 0 * ms, ms);
  __bang_mul(acc1, Ys + 1 * ms, Ys + 1 * ms, ms);
  for (int h = 2; h < H_c; h += 2) {
    const float* y0 = Ys + h * ms;
    const float* y1 = Ys + (h + 1) * ms;
    __bang_fusion(FUSION_FMA, acc0, y0, y0, acc0, ms, ms);
    __bang_fusion(FUSION_FMA, acc1, y1, y1, acc1, ms, ms);
  }
  __bang_add(sumsq, acc0, acc1, ms);
}

// Exact HC RMSNorm affine in [H_c, ms] FP32 -> BF16: N = BF16(unit +
// unit * FP32(w)) in 1 fused pass!
template <int H_c>
__mlu_func__ inline void fuse_stream_affine_bf16(bfloat16_t* dst_nt,
                                                 float* /*tmp_f32*/,
                                                 const float* unit_s,
                                                 const float* w_s,
                                                 int ms) {
  for (int h = 0; h < H_c; h += 4) {
    float w0 = __load_nram(w_s + h + 0);
    float w1 = __load_nram(w_s + h + 1);
    float w2 = __load_nram(w_s + h + 2);
    float w3 = __load_nram(w_s + h + 3);
    float* u0 = const_cast<float*>(unit_s + (h + 0) * ms);
    float* u1 = const_cast<float*>(unit_s + (h + 1) * ms);
    float* u2 = const_cast<float*>(unit_s + (h + 2) * ms);
    float* u3 = const_cast<float*>(unit_s + (h + 3) * ms);
    bang::experimental::fusor<float>(dst_nt + (h + 0) * ms, u0, ms)
        .mul(w0)
        .add(u0)
        .cvt_rn<bfloat16_t>();
    bang::experimental::fusor<float>(dst_nt + (h + 1) * ms, u1, ms)
        .mul(w1)
        .add(u1)
        .cvt_rn<bfloat16_t>();
    bang::experimental::fusor<float>(dst_nt + (h + 2) * ms, u2, ms)
        .mul(w2)
        .add(u2)
        .cvt_rn<bfloat16_t>();
    bang::experimental::fusor<float>(dst_nt + (h + 3) * ms, u3, ms)
        .mul(w3)
        .add(u3)
        .cvt_rn<bfloat16_t>();
  }
}

// Pure BF16 NRAM transpose [NS, H_c, m_src_stride] -> [m_len, K_c] (exact BF16
// bits, ZERO conversion!) For NS==2: pass dst_base = nram_N_bf16 (streams 0,1)
// or nram_N_bf16 + 2*64 (Flash) / + 2*64 (Qwen4); for Flash NS==2, dst16_off =
// 256 (streams 0,1) or 288 (streams 2,3).
template <int H_c, int NS>
__mlu_func__ inline void trans_NT_bf16_to_N_bf16_async(bfloat16_t* dst64,
                                                       bfloat16_t* dst16,
                                                       const bfloat16_t* src_nt,
                                                       int m_len,
                                                       int m_src_stride,
                                                       int cid) {
  constexpr int K_c = 4 * H_c;
  const int ss1 = m_src_stride * 2;
  const int ss3 = 32 * ss1;
  const int sss = H_c * ss1;
  constexpr int ds1 = K_c * 2;
  constexpr int d32 = 32 * ds1;
  const int nf = m_len >> 5;
  const int mr = m_len & 31;

  if constexpr (H_c == 64) {
    // Qwen4: each stream is 64 = 2*32 BF16 contiguous
    constexpr int n32 = (NS * 64) / 32;
    if (nf > 0) {
      __asm__ volatile(
          "trans.tiling.async.nram.nram.b16 [%[d]], [%[s]], "
          "64, 32, %[ss1], 1, 0, %[n32], %[ss3], 1, 0, %[kb], 64, "
          "64, 32, %[ds1], 1, 0, %[n32], 64, 1, 0, %[kb], %[d32];\n\t" ::
              [d] "r"(dst64),
          [s] "r"(src_nt),
          [ss1] "r"(ss1),
          [n32] "i"(n32),
          [ss3] "r"(ss3),
          [kb] "r"(nf),
          [ds1] "r"(ds1),
          [d32] "r"(d32));
    }
    if (mr > 0) {
      const int mo = nf << 5;
      const int ssz = mr * 2;
      __asm__ volatile(
          "trans.tiling.async.nram.nram.b16 [%[d]], [%[s]], "
          "%[ssz], 32, %[ss1], 1, 0, %[n32], %[ss3], 1, 0, 1, 0, "
          "64, %[ml], %[ds1], 1, 0, %[n32], 64, 1, 0, 1, 0;\n\t" ::[d] "r"(
              dst64 + mo * K_c),
          [s] "r"(src_nt + mo),
          [ssz] "r"(ssz),
          [ss1] "r"(ss1),
          [n32] "i"(n32),
          [ss3] "r"(ss3),
          [ml] "r"(mr),
          [ds1] "r"(ds1));
    }
    (void)dst16;
    (void)cid;
  } else {
    // Flash: H_c = 80 -> split into [NS, 64] at dst64 and [NS, 16] at dst16
    // (matching pm permutation)
    const int off64 = (cid & 1) ? 16 : 0;
    const int off16 = (cid & 1) ? 0 : 64;
    if (nf > 0) {
      __asm__ volatile(
          "trans.tiling.async.nram.nram.b16 [%[d]], [%[s]], "
          "64, 32, %[ss1], 1, 0, 2, %[ss3], %[ns], %[sss], %[kb], 64, "
          "64, 32, %[ds1], 1, 0, 2, 64, %[ns], 128, %[kb], %[d32];\n\t" ::
              [d] "r"(dst64),
          [s] "r"(src_nt + off64 * m_src_stride),
          [ss1] "r"(ss1),
          [ss3] "r"(ss3),
          [ns] "i"(NS),
          [sss] "r"(sss),
          [kb] "r"(nf),
          [ds1] "r"(ds1),
          [d32] "r"(d32));
      __asm__ volatile(
          "trans.tiling.async.nram.nram.b16 [%[d]], [%[s]], "
          "64, 16, %[ss1], 1, 0, 1, 0, %[ns], %[sss], %[kb], 64, "
          "32, 32, %[ds1], 1, 0, 1, 0, %[ns], 32, %[kb], %[d32];\n\t" ::[d] "r"(
              dst16),
          [s] "r"(src_nt + off16 * m_src_stride),
          [ss1] "r"(ss1),
          [ns] "i"(NS),
          [sss] "r"(sss),
          [kb] "r"(nf),
          [ds1] "r"(ds1),
          [d32] "r"(d32));
    }
    if (mr > 0) {
      const int mo = nf << 5;
      const int ssz = mr * 2;
      __asm__ volatile(
          "trans.tiling.async.nram.nram.b16 [%[d]], [%[s]], "
          "%[ssz], 32, %[ss1], 1, 0, 2, %[ss3], %[ns], %[sss], 1, 0, "
          "64, %[ml], %[ds1], 1, 0, 2, 64, %[ns], 128, 1, 0;\n\t" ::[d] "r"(
              dst64 + mo * K_c),
          [s] "r"(src_nt + off64 * m_src_stride + mo),
          [ssz] "r"(ssz),
          [ss1] "r"(ss1),
          [ss3] "r"(ss3),
          [ns] "i"(NS),
          [sss] "r"(sss),
          [ml] "r"(mr),
          [ds1] "r"(ds1));
      __asm__ volatile(
          "trans.tiling.async.nram.nram.b16 [%[d]], [%[s]], "
          "%[ssz], 16, %[ss1], 1, 0, 1, 0, %[ns], %[sss], 1, 0, "
          "32, %[ml], %[ds1], 1, 0, 1, 0, %[ns], 32, 1, 0;\n\t" ::[d] "r"(
              dst16 + mo * K_c),
          [s] "r"(src_nt + off16 * m_src_stride + mo),
          [ssz] "r"(ssz),
          [ss1] "r"(ss1),
          [ns] "i"(NS),
          [sss] "r"(sss),
          [ml] "r"(mr),
          [ds1] "r"(ds1));
    }
  }
}

}  // namespace hc
