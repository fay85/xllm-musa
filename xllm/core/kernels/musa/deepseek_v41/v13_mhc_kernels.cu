/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <tuple>
#include <utility>

#include "core/kernels/musa/deepseek_v41/v13_musa_common.cuh"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"

namespace xllm::kernel::musa {

using namespace v13_detail;

namespace {

__global__ void v13_mhc_reduce_meta_kernel(const float* __restrict__ partial,
                                           const float* __restrict__ square_sum,
                                           const float* __restrict__ scale,
                                           const float* __restrict__ base,
                                           float* __restrict__ pre,
                                           float* __restrict__ post,
                                           float* __restrict__ comb,
                                           int64_t rows,
                                           int64_t splits,
                                           float hidden_width,
                                           float norm_eps,
                                           int64_t sinkhorn_iters,
                                           float sinkhorn_eps) {
  __shared__ float smem[8][25];
  __shared__ float smix[24];
  const int64_t token = static_cast<int64_t>(blockIdx.x);
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);

  float acc = 0.0f;
  if (lane < 24) {
    for (int64_t sp = warp; sp < splits; sp += 8) {
      acc += partial[(sp * rows + token) * 24 + lane];
    }
    smem[warp][lane] = acc;
  } else if (lane == 24) {
    for (int64_t sp = warp; sp < splits; sp += 8) {
      acc += square_sum[sp * rows + token];
    }
    smem[warp][24] = acc;
  }
  __syncthreads();

  if (warp != 0) {
    return;
  }

  float total = 0.0f;
  if (lane <= 24) {
#pragma unroll
    for (int32_t w = 0; w < 8; ++w) {
      total += smem[w][lane];
    }
  }
  const float sq = __shfl_sync(0xffffffffu, total, 24, 32);
  const float inv = rsqrtf(sq / hidden_width + norm_eps);
  if (lane < 24) {
    smix[lane] = total * inv;
  }
  __syncwarp();

  float row[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (lane < 4) {
    const float pre_value = smix[lane] * scale[0] + base[lane];
    const float post_value = smix[4 + lane] * scale[1] + base[4 + lane];
    pre[token * 4 + lane] = 1.0f / (1.0f + expf(-pre_value)) + sinkhorn_eps;
    post[token * 4 + lane] = 2.0f / (1.0f + expf(-post_value));
    const int32_t offset = 8 + lane * 4;
    float maximum = -INFINITY;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      maximum =
          fmaxf(maximum, smix[offset + col] * scale[2] + base[offset + col]);
    }
    float sum = 0.0f;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] =
          expf(smix[offset + col] * scale[2] + base[offset + col] - maximum);
      sum += row[col];
    }
    const float reciprocal = 1.0f / sum;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] = row[col] * reciprocal + sinkhorn_eps;
    }
  }
#pragma unroll
  for (int32_t col = 0; col < 4; ++col) {
    float sum = 0.0f;
#pragma unroll
    for (int32_t source = 0; source < 4; ++source) {
      sum += __shfl_sync(0xffffffffu, row[col], source, 32);
    }
    row[col] *= 1.0f / (sum + sinkhorn_eps);
  }
  for (int64_t iteration = 1; iteration < sinkhorn_iters; ++iteration) {
    float sum = 0.0f;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      sum += row[col];
    }
    const float reciprocal = 1.0f / (sum + sinkhorn_eps);
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] *= reciprocal;
    }
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      float column_sum = 0.0f;
#pragma unroll
      for (int32_t source = 0; source < 4; ++source) {
        column_sum += __shfl_sync(0xffffffffu, row[col], source, 32);
      }
      row[col] *= 1.0f / (column_sum + sinkhorn_eps);
    }
  }
  if (lane < 4) {
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      comb[token * 16 + lane * 4 + col] = row[col];
    }
  }
}

__global__ void v13_mhc_bf16_rms_meta_kernel(
    const uint4* __restrict__ residual_vec,
    const c10::BFloat16* __restrict__ raw_mixes,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float* __restrict__ pre,
    float* __restrict__ post,
    float* __restrict__ comb,
    int64_t vec_cols,
    float hidden_width,
    float norm_eps,
    int64_t sinkhorn_iters,
    float sinkhorn_eps) {
  __shared__ float warp_sq[8];
  __shared__ float smix[24];
  const int64_t token = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const uint4* row_vec = residual_vec + token * vec_cols;
  float sq = 0.0f;
  for (int64_t c = tid; c < vec_cols; c += blockDim.x) {
    const uint4 v = row_vec[c];
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t bits = static_cast<uint32_t>(h[k]) << 16;
      const float fv = __uint_as_float(bits);
      sq += fv * fv;
    }
  }
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta /= 2) {
    sq += __shfl_xor_sync(0xffffffffu, sq, delta);
  }
  if (lane == 0) {
    warp_sq[warp] = sq;
  }
  __syncthreads();

  if (warp != 0) {
    return;
  }

  float total_sq = (lane < 8) ? warp_sq[lane] : 0.0f;
#pragma unroll
  for (int32_t delta = 4; delta > 0; delta /= 2) {
    total_sq += __shfl_xor_sync(0xffffffffu, total_sq, delta);
  }
  // Only lanes 0..7 hold the sum. The combination logits use lanes 8..23.
  total_sq = __shfl_sync(0xffffffffu, total_sq, 0, 32);
  const float inv = rsqrtf(total_sq / hidden_width + norm_eps);
  if (lane < 24) {
    smix[lane] = w5l_to_f32(raw_mixes[token * 24 + lane]) * inv;
  }
  __syncwarp();

  float row[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (lane < 4) {
    const float pre_value = smix[lane] * scale[0] + base[lane];
    const float post_value = smix[4 + lane] * scale[1] + base[4 + lane];
    pre[token * 4 + lane] = 1.0f / (1.0f + expf(-pre_value)) + sinkhorn_eps;
    post[token * 4 + lane] = 2.0f / (1.0f + expf(-post_value));
    const int32_t offset = 8 + lane * 4;
    float maximum = -INFINITY;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      maximum =
          fmaxf(maximum, smix[offset + col] * scale[2] + base[offset + col]);
    }
    float sum = 0.0f;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] =
          expf(smix[offset + col] * scale[2] + base[offset + col] - maximum);
      sum += row[col];
    }
    const float reciprocal = 1.0f / sum;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] = row[col] * reciprocal + sinkhorn_eps;
    }
  }
#pragma unroll
  for (int32_t col = 0; col < 4; ++col) {
    float sum = 0.0f;
#pragma unroll
    for (int32_t source = 0; source < 4; ++source) {
      sum += __shfl_sync(0xffffffffu, row[col], source, 32);
    }
    row[col] *= 1.0f / (sum + sinkhorn_eps);
  }
  for (int64_t iteration = 1; iteration < sinkhorn_iters; ++iteration) {
    float sum = 0.0f;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      sum += row[col];
    }
    const float reciprocal = 1.0f / (sum + sinkhorn_eps);
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] *= reciprocal;
    }
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      float column_sum = 0.0f;
#pragma unroll
      for (int32_t source = 0; source < 4; ++source) {
        column_sum += __shfl_sync(0xffffffffu, row[col], source, 32);
      }
      row[col] *= 1.0f / (column_sum + sinkhorn_eps);
    }
  }
  if (lane < 4) {
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      comb[token * 16 + lane * 4 + col] = row[col];
    }
  }
}

__global__ void w5b_mhc_pre_combine_rmsnorm_kernel(
    const c10::BFloat16* __restrict__ residual,  // [M, 4, H]
    const float* __restrict__ pre,               // [M, 4]
    const c10::BFloat16* __restrict__ norm_w,    // [H]
    c10::BFloat16* __restrict__ out,             // [M, H]
    int64_t hidden,
    float eps) {
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int64_t vec_cols = hidden >> 3;
  const W5eBf16Vec8* r0 =
      reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 0) * hidden);
  const W5eBf16Vec8* r1 =
      reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 1) * hidden);
  const W5eBf16Vec8* r2 =
      reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 2) * hidden);
  const W5eBf16Vec8* r3 =
      reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 3) * hidden);
  const float p0 = pre[t * 4 + 0];
  const float p1 = pre[t * 4 + 1];
  const float p2 = pre[t * 4 + 2];
  const float p3 = pre[t * 4 + 3];

  extern __shared__ float s_buf[];
  float* s_warp = s_buf;
  float* s_comb = s_buf + 8;

  float sq = 0.0f;
  for (int64_t c = threadIdx.x; c < vec_cols; c += blockDim.x) {
    const W5eBf16Vec8 u0 = r0[c], u1 = r1[c], u2 = r2[c], u3 = r3[c];
    const int64_t base = c << 3;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = w5l_to_f32(u0.elem[i]) * p0 + w5l_to_f32(u1.elem[i]) * p1 +
                w5l_to_f32(u2.elem[i]) * p2 + w5l_to_f32(u3.elem[i]) * p3;
      v = w5l_to_f32(w5l_to_bf16(v));
      s_comb[base + i] = v;
      sq += v * v;
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  if (lane == 0) s_warp[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, off, 32);
    }
    if (lane == 0) {
      const float inv_h = 1.0f / w5l_to_f32(hidden);
      s_warp[0] = rsqrtf(s * inv_h + eps);
    }
  }
  __syncthreads();
  const float inv = s_warp[0];
  const W5eBf16Vec8* wv = reinterpret_cast<const W5eBf16Vec8*>(norm_w);
  W5eBf16Vec8* ov = reinterpret_cast<W5eBf16Vec8*>(out + t * hidden);
  for (int64_t c = threadIdx.x; c < vec_cols; c += blockDim.x) {
    const W5eBf16Vec8 wraw = wv[c];
    W5eBf16Vec8 oraw;
    const int64_t base = c << 3;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      oraw.elem[i] =
          w5l_to_bf16(s_comb[base + i] * inv * w5l_to_f32(wraw.elem[i]));
    }
    ov[c] = oraw;
  }
}

__global__ void w5b_mhc_post_fast_kernel(
    const c10::BFloat16* __restrict__ value,     // [M, H]
    const c10::BFloat16* __restrict__ residual,  // [M, 4, H]
    const float* __restrict__ post,              // [M, 4]
    const float* __restrict__ comb,              // [M, 4, 4]
    c10::BFloat16* __restrict__ out,             // [M, 4, H]
    int64_t hidden) {
  const int64_t t = static_cast<int64_t>(blockIdx.y);
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t vec_cols = hidden >> 3;
  if (c >= vec_cols) return;

  const W5eBf16Vec8 vraw =
      reinterpret_cast<const W5eBf16Vec8*>(value + t * hidden)[c];
  const W5eBf16Vec8 r0 =
      reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 0) * hidden)[c];
  const W5eBf16Vec8 r1 =
      reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 1) * hidden)[c];
  const W5eBf16Vec8 r2 =
      reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 2) * hidden)[c];
  const W5eBf16Vec8 r3 =
      reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 3) * hidden)[c];

  float vf[8], f0[8], f1[8], f2[8], f3[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    vf[i] = w5l_to_f32(vraw.elem[i]);
    f0[i] = w5l_to_f32(r0.elem[i]);
    f1[i] = w5l_to_f32(r1.elem[i]);
    f2[i] = w5l_to_f32(r2.elem[i]);
    f3[i] = w5l_to_f32(r3.elem[i]);
  }
  const float* p = post + t * 4;
  const float* cm = comb + t * 16;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float ps = p[s];
    const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s],
                c3 = cm[3 * 4 + s];
    W5eBf16Vec8 oraw;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      oraw.elem[i] = w5l_to_bf16(c0 * f0[i] + c1 * f1[i] + c2 * f2[i] +
                                 c3 * f3[i] + ps * vf[i]);
    }
    reinterpret_cast<W5eBf16Vec8*>(out + (t * 4 + s) * hidden)[c] = oraw;
  }
}

__global__ void __launch_bounds__(128, 4) w7f_mhc_post_and_pre_norm_reg_kernel(
    const c10::BFloat16* __restrict__ value,     // [M, 5120]
    const c10::BFloat16* __restrict__ residual,  // [M, 4, 5120]
    const float* __restrict__ attn_post,         // [M, 4]
    const float* __restrict__ attn_comb,         // [M, 4, 4]
    const float* __restrict__ attn_pre,          // [M, 4]
    const c10::BFloat16* __restrict__ norm_w,    // [5120]
    c10::BFloat16* __restrict__ res1_out,        // [M, 4, 5120]
    c10::BFloat16* __restrict__ norm_out,        // [M, 5120]
    int64_t hidden,
    float eps) {
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const float* hp = attn_post + t * 4;
  const float* hc = attn_comb + t * 16;
  const float hp0 = hp[0], hp1 = hp[1], hp2 = hp[2], hp3 = hp[3];
  const float ap0 = attn_pre[t * 4 + 0];
  const float ap1 = attn_pre[t * 4 + 1];
  const float ap2 = attn_pre[t * 4 + 2];
  const float ap3 = attn_pre[t * 4 + 3];

  const W5eBf16Vec8* val_p =
      reinterpret_cast<const W5eBf16Vec8*>(value + t * hidden);
  const W5eBf16Vec8* r0_p =
      reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 0) * hidden);
  const W5eBf16Vec8* r1_p =
      reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 1) * hidden);
  const W5eBf16Vec8* r2_p =
      reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 2) * hidden);
  const W5eBf16Vec8* r3_p =
      reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 3) * hidden);
  W5eBf16Vec8* o0_p =
      reinterpret_cast<W5eBf16Vec8*>(res1_out + (t * 4 + 0) * hidden);
  W5eBf16Vec8* o1_p =
      reinterpret_cast<W5eBf16Vec8*>(res1_out + (t * 4 + 1) * hidden);
  W5eBf16Vec8* o2_p =
      reinterpret_cast<W5eBf16Vec8*>(res1_out + (t * 4 + 2) * hidden);
  W5eBf16Vec8* o3_p =
      reinterpret_cast<W5eBf16Vec8*>(res1_out + (t * 4 + 3) * hidden);

  W5eBf16Vec8 pr[5];
  float sq = 0.0f;
#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + tid;
    const W5eBf16Vec8 vraw = val_p[c];
    const W5eBf16Vec8 r0 = r0_p[c];
    const W5eBf16Vec8 r1 = r1_p[c];
    const W5eBf16Vec8 r2 = r2_p[c];
    const W5eBf16Vec8 r3 = r3_p[c];
    W5eBf16Vec8 o0, o1, o2, o3, pv;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float vf = w5l_to_f32(vraw.elem[k]);
      const float f0 = w5l_to_f32(r0.elem[k]);
      const float f1 = w5l_to_f32(r1.elem[k]);
      const float f2 = w5l_to_f32(r2.elem[k]);
      const float f3 = w5l_to_f32(r3.elem[k]);
      const c10::BFloat16 b0 = w5l_to_bf16(hc[0] * f0 + hc[4] * f1 +
                                           hc[8] * f2 + hc[12] * f3 + hp0 * vf);
      const c10::BFloat16 b1 = w5l_to_bf16(hc[1] * f0 + hc[5] * f1 +
                                           hc[9] * f2 + hc[13] * f3 + hp1 * vf);
      const c10::BFloat16 b2 = w5l_to_bf16(
          hc[2] * f0 + hc[6] * f1 + hc[10] * f2 + hc[14] * f3 + hp2 * vf);
      const c10::BFloat16 b3 = w5l_to_bf16(
          hc[3] * f0 + hc[7] * f1 + hc[11] * f2 + hc[15] * f3 + hp3 * vf);
      o0.elem[k] = b0;
      o1.elem[k] = b1;
      o2.elem[k] = b2;
      o3.elem[k] = b3;
      const c10::BFloat16 bn =
          w5l_to_bf16(w5l_to_f32(b0) * ap0 + w5l_to_f32(b1) * ap1 +
                      w5l_to_f32(b2) * ap2 + w5l_to_f32(b3) * ap3);
      pv.elem[k] = bn;
      const float fv = w5l_to_f32(bn);
      sq += fv * fv;
    }
    o0_p[c] = o0;
    o1_p[c] = o1;
    o2_p[c] = o2;
    o3_p[c] = o3;
    pr[chunk] = pv;
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  __shared__ float s_w[4];
  __shared__ float s_inv;
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    s_inv = rsqrtf(tot * (1.0f / static_cast<float>(hidden)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  const W5eBf16Vec8* wv = reinterpret_cast<const W5eBf16Vec8*>(norm_w);
  W5eBf16Vec8* nov = reinterpret_cast<W5eBf16Vec8*>(norm_out + t * hidden);
#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + tid;
    const W5eBf16Vec8 wr = wv[c];
    const W5eBf16Vec8 pv = pr[chunk];
    W5eBf16Vec8 ov;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ov.elem[k] =
          w5l_to_bf16(w5l_to_f32(pv.elem[k]) * inv * w5l_to_f32(wr.elem[k]));
    }
    nov[c] = ov;
  }
}

__global__ void __launch_bounds__(128, 4)
    w7f_mhc_pre_combine_rmsnorm_reg_kernel(
        const c10::BFloat16* __restrict__ residual,  // [M, 4, 5120]
        const float* __restrict__ pre_w,             // [M, 4]
        const c10::BFloat16* __restrict__ norm_w,    // [5120]
        c10::BFloat16* __restrict__ out,             // [M, 5120]
        int64_t hidden,
        float eps) {
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const float ap0 = pre_w[t * 4 + 0];
  const float ap1 = pre_w[t * 4 + 1];
  const float ap2 = pre_w[t * 4 + 2];
  const float ap3 = pre_w[t * 4 + 3];
  const W5eBf16Vec8* r0_p =
      reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 0) * hidden);
  const W5eBf16Vec8* r1_p =
      reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 1) * hidden);
  const W5eBf16Vec8* r2_p =
      reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 2) * hidden);
  const W5eBf16Vec8* r3_p =
      reinterpret_cast<const W5eBf16Vec8*>(residual + (t * 4 + 3) * hidden);

  W5eBf16Vec8 pr[5];
  float sq = 0.0f;
#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + tid;
    const W5eBf16Vec8 r0 = r0_p[c];
    const W5eBf16Vec8 r1 = r1_p[c];
    const W5eBf16Vec8 r2 = r2_p[c];
    const W5eBf16Vec8 r3 = r3_p[c];
    W5eBf16Vec8 pv;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const c10::BFloat16 bn = w5l_to_bf16(
          w5l_to_f32(r0.elem[k]) * ap0 + w5l_to_f32(r1.elem[k]) * ap1 +
          w5l_to_f32(r2.elem[k]) * ap2 + w5l_to_f32(r3.elem[k]) * ap3);
      pv.elem[k] = bn;
      const float fv = w5l_to_f32(bn);
      sq += fv * fv;
    }
    pr[chunk] = pv;
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  __shared__ float s_w[4];
  __shared__ float s_inv;
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    s_inv = rsqrtf(tot * (1.0f / static_cast<float>(hidden)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  const W5eBf16Vec8* wv = reinterpret_cast<const W5eBf16Vec8*>(norm_w);
  W5eBf16Vec8* ov = reinterpret_cast<W5eBf16Vec8*>(out + t * hidden);
#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + tid;
    const W5eBf16Vec8 wr = wv[c];
    const W5eBf16Vec8 pv = pr[chunk];
    W5eBf16Vec8 o;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      o.elem[k] =
          w5l_to_bf16(w5l_to_f32(pv.elem[k]) * inv * w5l_to_f32(wr.elem[k]));
    }
    ov[c] = o;
  }
}

__global__ void w5b_mhc_post_and_pre_norm_kernel(
    const c10::BFloat16* __restrict__ value,     // [M, H]
    const c10::BFloat16* __restrict__ residual,  // [M, 4, H]
    const float* __restrict__ attn_post,         // [M, 4]
    const float* __restrict__ attn_comb,         // [M, 4, 4]
    const float* __restrict__ attn_pre,          // [M, 4]
    const c10::BFloat16* __restrict__ norm_w,    // [H]
    c10::BFloat16* __restrict__ res1_out,        // [M, 4, H]
    c10::BFloat16* __restrict__ norm_out,        // [M, H]
    int64_t hidden,
    float eps) {
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int64_t vec_cols = hidden >> 3;
  const float* p = attn_post + t * 4;
  const float* cm = attn_comb + t * 16;
  const float ap[4] = {attn_pre[t * 4 + 0],
                       attn_pre[t * 4 + 1],
                       attn_pre[t * 4 + 2],
                       attn_pre[t * 4 + 3]};

  extern __shared__ float s_buf[];
  float* s_warp = s_buf;
  float* s_comb = s_buf + 8;

  float sq = 0.0f;
  for (int64_t c = threadIdx.x; c < vec_cols; c += blockDim.x) {
    const W5eBf16Vec8 vraw =
        reinterpret_cast<const W5eBf16Vec8*>(value + t * hidden)[c];
    const W5eBf16Vec8 r0 = reinterpret_cast<const W5eBf16Vec8*>(
        residual + (t * 4 + 0) * hidden)[c];
    const W5eBf16Vec8 r1 = reinterpret_cast<const W5eBf16Vec8*>(
        residual + (t * 4 + 1) * hidden)[c];
    const W5eBf16Vec8 r2 = reinterpret_cast<const W5eBf16Vec8*>(
        residual + (t * 4 + 2) * hidden)[c];
    const W5eBf16Vec8 r3 = reinterpret_cast<const W5eBf16Vec8*>(
        residual + (t * 4 + 3) * hidden)[c];

    float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vf[i] = w5l_to_f32(vraw.elem[i]);
      f0[i] = w5l_to_f32(r0.elem[i]);
      f1[i] = w5l_to_f32(r1.elem[i]);
      f2[i] = w5l_to_f32(r2.elem[i]);
      f3[i] = w5l_to_f32(r3.elem[i]);
      acc[i] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float ps = p[s];
      const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s],
                  c3 = cm[3 * 4 + s];
      const float aps = ap[s];
      W5eBf16Vec8 oraw;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const c10::BFloat16 rv = w5l_to_bf16(
            c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
        oraw.elem[i] = rv;
        acc[i] += w5l_to_f32(rv) * aps;
      }
      reinterpret_cast<W5eBf16Vec8*>(res1_out + (t * 4 + s) * hidden)[c] = oraw;
    }
    const int64_t base = c << 3;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v = w5l_to_f32(w5l_to_bf16(acc[i]));
      s_comb[base + i] = v;
      sq += v * v;
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  if (lane == 0) s_warp[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, off, 32);
    }
    if (lane == 0) {
      const float inv_h = 1.0f / w5l_to_f32(hidden);
      s_warp[0] = rsqrtf(s * inv_h + eps);
    }
  }
  __syncthreads();
  const float inv = s_warp[0];
  const W5eBf16Vec8* wv = reinterpret_cast<const W5eBf16Vec8*>(norm_w);
  W5eBf16Vec8* nv = reinterpret_cast<W5eBf16Vec8*>(norm_out + t * hidden);
  for (int64_t c = threadIdx.x; c < vec_cols; c += blockDim.x) {
    const W5eBf16Vec8 wraw = wv[c];
    W5eBf16Vec8 oraw;
    const int64_t base = c << 3;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      oraw.elem[i] =
          w5l_to_bf16(s_comb[base + i] * inv * w5l_to_f32(wraw.elem[i]));
    }
    nv[c] = oraw;
  }
}

template <int kMaxTileM>
__global__ void w5b_mhc_dot_bf16_splitk_kernel(
    const c10::BFloat16* __restrict__ residual_flat,
    const c10::BFloat16* __restrict__ fn_bf16,
    float* __restrict__ partial,     // [splits, M, 24]
    float* __restrict__ square_sum,  // [splits, M]
    int64_t rows,
    int64_t width,
    int64_t splits) {
  const int64_t sp = static_cast<int64_t>(blockIdx.x);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t out_col = static_cast<int64_t>(blockIdx.y) * 4 + warp;
  const int64_t t0 = static_cast<int64_t>(blockIdx.z) * kMaxTileM;
  const int32_t m_cnt =
      static_cast<int32_t>((t0 + kMaxTileM <= rows) ? kMaxTileM : (rows - t0));
  if (out_col >= 24 || m_cnt <= 0) return;

  const int64_t vec_width = width >> 3;  // 20480/8 = 2560
  const int64_t chunk = (vec_width + splits - 1) / splits;
  const int64_t c_start = sp * chunk;
  const int64_t c_end =
      (c_start + chunk < vec_width) ? (c_start + chunk) : vec_width;
  const uint4* w_vec =
      reinterpret_cast<const uint4*>(fn_bf16 + out_col * width);
  const bool do_sq = (out_col == 0);

  float acc[kMaxTileM];
  float sq[kMaxTileM];
#pragma unroll
  for (int m = 0; m < kMaxTileM; ++m) {
    acc[m] = 0.0f;
    sq[m] = 0.0f;
  }

  for (int64_t c = c_start + lane; c < c_end; c += 32) {
    const uint4 wraw = w_vec[c];
    const c10::BFloat16* wb = reinterpret_cast<const c10::BFloat16*>(&wraw);
    float wf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wf[i] = w5l_to_f32(wb[i]);
#pragma unroll
    for (int m = 0; m < kMaxTileM; ++m) {
      if (m < m_cnt) {
        const uint4 xraw =
            reinterpret_cast<const uint4*>(residual_flat + (t0 + m) * width)[c];
        const c10::BFloat16* xb = reinterpret_cast<const c10::BFloat16*>(&xraw);
        float d = 0.0f, s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float xf = w5l_to_f32(xb[i]);
          d += xf * wf[i];
          if (do_sq) s += xf * xf;
        }
        acc[m] += d;
        if (do_sq) sq[m] += s;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < kMaxTileM; ++m) {
    if (m < m_cnt) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
      if (lane == 0) {
        partial[(sp * rows + (t0 + m)) * 24 + out_col] = v;
      }
      if (do_sq) {
        float sv = sq[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          sv += __shfl_xor_sync(0xffffffffu, sv, off);
        if (lane == 0) {
          square_sum[sp * rows + (t0 + m)] = sv;
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256)
    w5r_draft_init_mhc_kernel(const uint4* __restrict__ src,   // [M, H/8]
                              uint4* __restrict__ dst_hidden,  // [M, 4, H/8]
                              float* __restrict__ dst_pre,     // [M, 4]
                              int64_t M,
                              int64_t vec_h) {
  const int64_t m = static_cast<int64_t>(blockIdx.x);
  if (m >= M) return;
  const uint4* srow = src + m * vec_h;
  uint4* d0 = dst_hidden + (m * 4 + 0) * vec_h;
  uint4* d1 = dst_hidden + (m * 4 + 1) * vec_h;
  uint4* d2 = dst_hidden + (m * 4 + 2) * vec_h;
  uint4* d3 = dst_hidden + (m * 4 + 3) * vec_h;
  for (int64_t c = threadIdx.x; c < vec_h; c += 256) {
    const uint4 v = srow[c];
    d0[c] = v;
    d1[c] = v;
    d2[c] = v;
    d3[c] = v;
  }
  if (threadIdx.x < 4) {
    dst_pre[m * 4 + threadIdx.x] = (threadIdx.x == 0) ? 1.0f : 0.0f;
  }
}

template <int Warps>
__global__ void __launch_bounds__(Warps * 32)
    w5v_wmma_mhc_prenorm_kernel(const __mt_bfloat16* __restrict__ X,
                                const __mt_bfloat16* __restrict__ W32,
                                float* __restrict__ partial,
                                float* __restrict__ sq_out,
                                int32_t M,
                                int32_t K,
                                int32_t split_k) {
  __shared__ float s_part0[Warps][4][32];
  __shared__ float s_part1[Warps][4][32];
  __shared__ float s_sq[Warps][8];

  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t sk = static_cast<int32_t>(blockIdx.x);
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;

  const int32_t k_steps = K >> 5;
  const int32_t chunk = (k_steps + split_k - 1) / split_k;
  const int32_t ks0 = sk * chunk;
  const int32_t ks1 = (ks0 + chunk < k_steps) ? (ks0 + chunk) : k_steps;

  const int32_t a_row_idx = m_base + frag_row;
  const bool a_valid = (a_row_idx < M);
  const int32_t a_safe_row = a_valid ? a_row_idx : 0;
  const uint4* a_ptr =
      reinterpret_cast<const uint4*>(X + static_cast<int64_t>(a_safe_row) * K);
  const uint4* w0_ptr = reinterpret_cast<const uint4*>(
      W32 + static_cast<int64_t>(frag_row + 0) * K);
  const uint4* w1_ptr = reinterpret_cast<const uint4*>(
      W32 + static_cast<int64_t>(frag_row + 8) * K);
  const uint4* w2_ptr = reinterpret_cast<const uint4*>(
      W32 + static_cast<int64_t>(frag_row + 16) * K);
  const uint4* w3_ptr = reinterpret_cast<const uint4*>(
      W32 + static_cast<int64_t>(frag_row + 24) * K);

  int32_t acc0[4] = {0, 0, 0, 0};
  int32_t acc1[4] = {0, 0, 0, 0};
  float sq_lane = 0.0f;
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int32_t ks = ks0 + warp; ks < ks1; ks += Warps) {
    const int32_t off = ks * 4 + quad;
    const uint4 va = a_valid ? __ldg(a_ptr + off) : zero4;
    if (a_valid) {
      const uint32_t aw[4] = {va.x, va.y, va.z, va.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float f0 = __uint_as_float((aw[j] & 0xffffu) << 16);
        const float f1 = __uint_as_float(aw[j] & 0xffff0000u);
        sq_lane = fmaf(f0, f0, sq_lane);
        sq_lane = fmaf(f1, f1, sq_lane);
      }
    }
    const int32_t a0[2] = {static_cast<int32_t>(va.x),
                           static_cast<int32_t>(va.y)};
    const int32_t a1[2] = {static_cast<int32_t>(va.z),
                           static_cast<int32_t>(va.w)};

    const uint4 vb0 = __ldg(w0_ptr + off);
    const uint4 vb1 = __ldg(w1_ptr + off);
    const int32_t b0_0[4] = {static_cast<int32_t>(vb0.x),
                             static_cast<int32_t>(vb0.y),
                             static_cast<int32_t>(vb1.x),
                             static_cast<int32_t>(vb1.y)};
    const int32_t b0_1[4] = {static_cast<int32_t>(vb0.z),
                             static_cast<int32_t>(vb0.w),
                             static_cast<int32_t>(vb1.z),
                             static_cast<int32_t>(vb1.w)};
    w5u_mma_bf16_m8n16k16(acc0, a0, b0_0);
    w5u_mma_bf16_m8n16k16(acc0, a1, b0_1);

    const uint4 vb2 = __ldg(w2_ptr + off);
    const uint4 vb3 = __ldg(w3_ptr + off);
    const int32_t b1_0[4] = {static_cast<int32_t>(vb2.x),
                             static_cast<int32_t>(vb2.y),
                             static_cast<int32_t>(vb3.x),
                             static_cast<int32_t>(vb3.y)};
    const int32_t b1_1[4] = {static_cast<int32_t>(vb2.z),
                             static_cast<int32_t>(vb2.w),
                             static_cast<int32_t>(vb3.z),
                             static_cast<int32_t>(vb3.w)};
    w5u_mma_bf16_m8n16k16(acc1, a0, b1_0);
    w5u_mma_bf16_m8n16k16(acc1, a1, b1_1);
  }

  sq_lane += __shfl_xor_sync(0xffffffffu, sq_lane, 1);
  sq_lane += __shfl_xor_sync(0xffffffffu, sq_lane, 2);
  if (quad == 0) s_sq[warp][frag_row] = sq_lane;

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s_part0[warp][i][lane] = __int_as_float(acc0[i]);
    s_part1[warp][i][lane] = __int_as_float(acc1[i]);
  }
  __syncthreads();
  if (warp != 0) return;

  float* p_dst = partial + static_cast<int64_t>(sk) * M * 24;
  const int32_t col8 = lane & 7;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int32_t row = m_base + acc_row + (i >= 2 ? 4 : 0);
    if (row < M) {
      float sum0 = s_part0[0][i][lane];
#pragma unroll
      for (int w = 1; w < Warps; ++w) sum0 += s_part0[w][i][lane];
      const int32_t col0 = col8 + ((i & 1) ? 8 : 0);
      p_dst[static_cast<int64_t>(row) * 24 + col0] = sum0;
      if ((i & 1) == 0) {
        float sum1 = s_part1[0][i][lane];
#pragma unroll
        for (int w = 1; w < Warps; ++w) sum1 += s_part1[w][i][lane];
        p_dst[static_cast<int64_t>(row) * 24 + 16 + col8] = sum1;
      }
    }
  }
  if (lane < 8 && (m_base + lane) < M) {
    float sq_tot = s_sq[0][lane];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sq_tot += s_sq[w][lane];
    sq_out[static_cast<int64_t>(sk) * M + m_base + lane] = sq_tot;
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v13_mhc_prenorm_meta(
    const torch::Tensor& residual_flat,
    const torch::Tensor& fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const std::string& library_directory,
    double norm_eps,
    int64_t sinkhorn_iters,
    double sinkhorn_eps) {
  CHECK(residual_flat.defined() && fn.defined() && hc_scale.defined() &&
        hc_base.defined());
  CHECK(residual_flat.device().type() == torch::kPrivateUse1);
  CHECK_EQ(residual_flat.scalar_type(), torch::kBFloat16);
  CHECK_EQ(fn.scalar_type(), torch::kFloat32);
  CHECK_EQ(hc_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(hc_base.scalar_type(), torch::kFloat32);
  CHECK_EQ(residual_flat.dim(), 2);
  CHECK_EQ(fn.dim(), 2);
  CHECK_EQ(fn.size(0), 24);
  CHECK_EQ(fn.size(1), residual_flat.size(1));
  CHECK(residual_flat.is_contiguous() && fn.is_contiguous());
  CHECK(hc_scale.is_contiguous() && hc_base.is_contiguous());
  const int64_t rows = residual_flat.size(0);
  CHECK_GT(rows, 0);
  CHECK_LE(rows, 4096);
  torch::DeviceGuard guard(residual_flat.device());
  static const int64_t prefill_splits = []() -> int64_t {
    const char* env = std::getenv("XLLM_DSV41_MHC_PREFILL_SPLITS");
    if (env != nullptr && env[0] != '\0') {
      const int64_t v = std::atoll(env);
      if (v >= 1 && v <= 32) return v;
    }
    return 4;
  }();
  const int64_t splits = rows <= 64 ? 32 : (rows >= 1024 ? prefill_splits : 16);
  const std::filesystem::path library =
      std::filesystem::path(library_directory) /
      (rows <= 32 ? "libdeepseek_v41_mhc_m32.so"
                  : "libdeepseek_v41_mhc_m64.so");
  const ffi::Function run =
      get_function_from_file(library.string(), "tf32_hc_prenorm_gemm");
  const auto f32_opts = residual_flat.options().dtype(torch::kFloat32);
  const torch::Tensor partial = torch::empty({splits, rows, 24}, f32_opts);
  const torch::Tensor square_sum = torch::empty({splits, rows}, f32_opts);
  {
    TvmffiStreamGuard stream_guard(residual_flat.device());
    run(to_ffi_tensor(residual_flat),
        to_ffi_tensor(fn),
        to_ffi_tensor(partial),
        to_ffi_tensor(square_sum),
        splits);
  }
  torch::Tensor pre = torch::empty({rows, 4}, f32_opts);
  torch::Tensor post = torch::empty({rows, 4}, f32_opts);
  torch::Tensor comb = torch::empty({rows, 4, 4}, f32_opts);
  v13_mhc_reduce_meta_kernel<<<static_cast<uint32_t>(rows),
                               256,
                               0,
                               v13_current_musa_stream(
                                   residual_flat.device())>>>(
      partial.data_ptr<float>(),
      square_sum.data_ptr<float>(),
      hc_scale.data_ptr<float>(),
      hc_base.data_ptr<float>(),
      pre.data_ptr<float>(),
      post.data_ptr<float>(),
      comb.data_ptr<float>(),
      rows,
      splits,
      w5l_to_f32(residual_flat.size(1)),
      w5l_to_f32(norm_eps),
      sinkhorn_iters,
      w5l_to_f32(sinkhorn_eps));
  v13_check_musa_kernel_launch("v13_mhc_reduce_meta");
  return {std::move(pre), std::move(post), std::move(comb)};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v13_mhc_bf16_rms_meta(
    const torch::Tensor& residual_flat,
    const torch::Tensor& raw_mixes_bf16,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    double norm_eps,
    int64_t sinkhorn_iters,
    double sinkhorn_eps) {
  CHECK(residual_flat.defined() && raw_mixes_bf16.defined());
  CHECK_EQ(residual_flat.dim(), 2);
  CHECK_EQ(residual_flat.scalar_type(), torch::kBFloat16);
  CHECK_EQ(residual_flat.size(1) % 8, 0);
  CHECK_EQ(raw_mixes_bf16.dim(), 2);
  CHECK_EQ(raw_mixes_bf16.size(0), residual_flat.size(0));
  CHECK_EQ(raw_mixes_bf16.size(1), 24);
  CHECK_EQ(raw_mixes_bf16.scalar_type(), torch::kBFloat16);
  torch::DeviceGuard guard(residual_flat.device());
  const torch::Tensor flat_c = residual_flat.contiguous();
  const torch::Tensor raw_c = raw_mixes_bf16.contiguous();
  const int64_t rows = flat_c.size(0);
  const auto f32_opts = flat_c.options().dtype(torch::kFloat32);
  torch::Tensor pre = torch::empty({rows, 4}, f32_opts);
  torch::Tensor post = torch::empty({rows, 4}, f32_opts);
  torch::Tensor comb = torch::empty({rows, 4, 4}, f32_opts);
  if (rows > 0) {
    v13_mhc_bf16_rms_meta_kernel<<<static_cast<uint32_t>(rows),
                                   256,
                                   0,
                                   v13_current_musa_stream(flat_c.device())>>>(
        reinterpret_cast<const uint4*>(flat_c.data_ptr<c10::BFloat16>()),
        raw_c.data_ptr<c10::BFloat16>(),
        hc_scale.contiguous().data_ptr<float>(),
        hc_base.contiguous().data_ptr<float>(),
        pre.data_ptr<float>(),
        post.data_ptr<float>(),
        comb.data_ptr<float>(),
        flat_c.size(1) / 8,
        w5l_to_f32(flat_c.size(1)),
        w5l_to_f32(norm_eps),
        sinkhorn_iters,
        w5l_to_f32(sinkhorn_eps));
    v13_check_musa_kernel_launch("v13_mhc_bf16_rms_meta");
  }
  return {std::move(pre), std::move(post), std::move(comb)};
}

torch::Tensor v13_mhc_pre_combine_rmsnorm(const torch::Tensor& residual,
                                          const torch::Tensor& carried_pre,
                                          const torch::Tensor& norm_weight,
                                          double eps) {
  const torch::Tensor rc = residual.contiguous();
  const torch::Tensor pc = carried_pre.contiguous();
  const torch::Tensor wc = norm_weight.contiguous();
  const int64_t rows = rc.size(0);
  const int64_t hidden = rc.size(2);
  CHECK_EQ(rc.size(1), 4);
  CHECK_EQ(hidden % 8, 0);
  torch::DeviceGuard guard(rc.device());
  torch::Tensor out = torch::empty({rows, hidden}, rc.options());
  if (rows == 0) return out;
  static const bool w7f_pre_reg = []() {
    const char* e = std::getenv("XLLM_DSV41_W7F_MHC_POSTNORM_REG");
    return !(e && e[0] == '0');
  }();
  if (w7f_pre_reg && hidden == 5120) {
    w7f_mhc_pre_combine_rmsnorm_reg_kernel<<<static_cast<uint32_t>(rows),
                                             128,
                                             0,
                                             v13_current_musa_stream(
                                                 rc.device())>>>(
        rc.data_ptr<c10::BFloat16>(),
        pc.data_ptr<float>(),
        wc.data_ptr<c10::BFloat16>(),
        out.data_ptr<c10::BFloat16>(),
        hidden,
        w5l_to_f32(eps));
  } else {
    const size_t smem = static_cast<size_t>((hidden + 8) * sizeof(float));
    w5b_mhc_pre_combine_rmsnorm_kernel<<<static_cast<uint32_t>(rows),
                                         256,
                                         smem,
                                         v13_current_musa_stream(
                                             rc.device())>>>(
        rc.data_ptr<c10::BFloat16>(),
        pc.data_ptr<float>(),
        wc.data_ptr<c10::BFloat16>(),
        out.data_ptr<c10::BFloat16>(),
        hidden,
        w5l_to_f32(eps));
  }
  v13_check_musa_kernel_launch("v13_mhc_pre_combine_rmsnorm");
  return out;
}

torch::Tensor v13_mhc_post_fast(const torch::Tensor& value,
                                const torch::Tensor& residual,
                                const torch::Tensor& post,
                                const torch::Tensor& comb) {
  const torch::Tensor vc = value.contiguous();
  const torch::Tensor rc = residual.contiguous();
  const torch::Tensor pc = post.contiguous();
  const torch::Tensor cc = comb.contiguous();
  const int64_t rows = rc.size(0);
  const int64_t hidden = rc.size(2);
  CHECK_EQ(hidden % 8, 0);
  torch::DeviceGuard guard(rc.device());
  torch::Tensor out = torch::empty_like(rc);
  if (rows == 0) return out;
  const int64_t vec_cols = hidden >> 3;
  const dim3 grid(static_cast<uint32_t>((vec_cols + 63) / 64),
                  static_cast<uint32_t>(rows));
  w5b_mhc_post_fast_kernel<<<grid,
                             64,
                             0,
                             v13_current_musa_stream(rc.device())>>>(
      vc.data_ptr<c10::BFloat16>(),
      rc.data_ptr<c10::BFloat16>(),
      pc.data_ptr<float>(),
      cc.data_ptr<float>(),
      out.data_ptr<c10::BFloat16>(),
      hidden);
  v13_check_musa_kernel_launch("v13_mhc_post_fast");
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> v13_mhc_post_and_pre_norm(
    const torch::Tensor& value,
    const torch::Tensor& residual,
    const torch::Tensor& attn_post,
    const torch::Tensor& attn_comb,
    const torch::Tensor& attn_pre,
    const torch::Tensor& norm_weight,
    double eps) {
  const torch::Tensor vc = value.contiguous();
  const torch::Tensor rc = residual.contiguous();
  const torch::Tensor pc = attn_post.contiguous();
  const torch::Tensor cc = attn_comb.contiguous();
  const torch::Tensor apc = attn_pre.contiguous();
  const torch::Tensor wc = norm_weight.contiguous();
  const int64_t rows = rc.size(0);
  const int64_t hidden = rc.size(2);
  CHECK_EQ(hidden % 8, 0);
  torch::DeviceGuard guard(rc.device());
  torch::Tensor res1 = torch::empty_like(rc);
  torch::Tensor ffn_norm = torch::empty({rows, hidden}, rc.options());
  if (rows == 0) return {std::move(res1), std::move(ffn_norm)};
  static const bool w7f_post_reg = []() {
    const char* e = std::getenv("XLLM_DSV41_W7F_MHC_POSTNORM_REG");
    return !(e && e[0] == '0');
  }();
  if (w7f_post_reg && hidden == 5120) {
    w7f_mhc_post_and_pre_norm_reg_kernel<<<static_cast<uint32_t>(rows),
                                           128,
                                           0,
                                           v13_current_musa_stream(
                                               rc.device())>>>(
        vc.data_ptr<c10::BFloat16>(),
        rc.data_ptr<c10::BFloat16>(),
        pc.data_ptr<float>(),
        cc.data_ptr<float>(),
        apc.data_ptr<float>(),
        wc.data_ptr<c10::BFloat16>(),
        res1.data_ptr<c10::BFloat16>(),
        ffn_norm.data_ptr<c10::BFloat16>(),
        hidden,
        w5l_to_f32(eps));
  } else {
    const size_t smem = static_cast<size_t>((hidden + 8) * sizeof(float));
    w5b_mhc_post_and_pre_norm_kernel<<<static_cast<uint32_t>(rows),
                                       256,
                                       smem,
                                       v13_current_musa_stream(rc.device())>>>(
        vc.data_ptr<c10::BFloat16>(),
        rc.data_ptr<c10::BFloat16>(),
        pc.data_ptr<float>(),
        cc.data_ptr<float>(),
        apc.data_ptr<float>(),
        wc.data_ptr<c10::BFloat16>(),
        res1.data_ptr<c10::BFloat16>(),
        ffn_norm.data_ptr<c10::BFloat16>(),
        hidden,
        w5l_to_f32(eps));
  }
  v13_check_musa_kernel_launch("v13_mhc_post_and_pre_norm");
  return {std::move(res1), std::move(ffn_norm)};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
v13_mhc_dot_sinkhorn_decode(const torch::Tensor& residual_flat,
                            const torch::Tensor& fn_bf16,
                            const torch::Tensor& scale,
                            const torch::Tensor& base,
                            double norm_eps,
                            int64_t sinkhorn_iters,
                            double sinkhorn_eps) {
  const torch::Tensor rc = residual_flat.contiguous();
  const torch::Tensor fc = fn_bf16.contiguous();
  const torch::Tensor sc = scale.contiguous();
  const torch::Tensor bc = base.contiguous();
  const int64_t rows = rc.size(0);
  const int64_t width = rc.size(1);
  CHECK_EQ(fc.size(0), 24);
  CHECK_EQ(fc.size(1), width);
  CHECK_EQ(width % 8, 0);
  torch::DeviceGuard guard(rc.device());
  const auto f32 = rc.options().dtype(torch::kFloat32);
  constexpr int64_t kSplits = 16;
  constexpr int kTileM = 6;
  torch::Tensor partial = torch::empty({kSplits, rows, 24}, f32);
  torch::Tensor sq_sum = torch::empty({kSplits, rows}, f32);
  torch::Tensor pre = torch::empty({rows, 4}, f32);
  torch::Tensor post = torch::empty({rows, 4}, f32);
  torch::Tensor comb = torch::empty({rows, 4, 4}, f32);
  if (rows == 0) return {std::move(pre), std::move(post), std::move(comb)};
  const auto stream = v13_current_musa_stream(rc.device());
  const dim3 grid1(static_cast<uint32_t>(kSplits),
                   6u,
                   static_cast<uint32_t>((rows + kTileM - 1) / kTileM));
  w5b_mhc_dot_bf16_splitk_kernel<kTileM>
      <<<grid1, 128, 0, stream>>>(rc.data_ptr<c10::BFloat16>(),
                                  fc.data_ptr<c10::BFloat16>(),
                                  partial.data_ptr<float>(),
                                  sq_sum.data_ptr<float>(),
                                  rows,
                                  width,
                                  kSplits);
  v13_check_musa_kernel_launch("w5b_mhc_dot_bf16_splitk");
  v13_mhc_reduce_meta_kernel<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
      partial.data_ptr<float>(),
      sq_sum.data_ptr<float>(),
      sc.data_ptr<float>(),
      bc.data_ptr<float>(),
      pre.data_ptr<float>(),
      post.data_ptr<float>(),
      comb.data_ptr<float>(),
      rows,
      kSplits,
      w5l_to_f32(width),
      w5l_to_f32(norm_eps),
      sinkhorn_iters,
      w5l_to_f32(sinkhorn_eps));
  v13_check_musa_kernel_launch("w5b_mhc_dot_sinkhorn_reduce");
  return {std::move(pre), std::move(post), std::move(comb)};
}

std::pair<torch::Tensor, torch::Tensor> v13_draft_init_mhc_hidden_pre(
    const torch::Tensor& hidden_2d) {
  const torch::Tensor xc = hidden_2d.contiguous();
  const int64_t M = xc.size(0);
  const int64_t H = xc.size(1);
  CHECK_EQ(H % 8, 0);
  torch::DeviceGuard guard(xc.device());
  torch::Tensor h4 = torch::empty({M, 4, H}, xc.options());
  torch::Tensor pre = torch::empty({M, 4}, xc.options().dtype(torch::kFloat32));
  if (M > 0) {
    w5r_draft_init_mhc_kernel<<<static_cast<uint32_t>(M),
                                256,
                                0,
                                v13_current_musa_stream(xc.device())>>>(
        reinterpret_cast<const uint4*>(xc.data_ptr<c10::BFloat16>()),
        reinterpret_cast<uint4*>(h4.data_ptr<c10::BFloat16>()),
        pre.data_ptr<float>(),
        M,
        H >> 3);
    v13_check_musa_kernel_launch("w5r_draft_init_mhc");
  }
  return {std::move(h4), std::move(pre)};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
v13_w5v_wmma_mhc_prenorm_meta(const torch::Tensor& residual_flat,
                              const torch::Tensor& fn_bf16_pad32,
                              const torch::Tensor& hc_scale,
                              const torch::Tensor& hc_base,
                              double norm_eps,
                              int64_t sinkhorn_iters,
                              double sinkhorn_eps,
                              int64_t splits) {
  const torch::Tensor xc = residual_flat.contiguous();
  const torch::Tensor wc = fn_bf16_pad32.contiguous();
  const int64_t rows = xc.size(0);
  const int64_t K = xc.size(1);
  CHECK_EQ(wc.size(0), 32);
  CHECK_EQ(wc.size(1), K);
  CHECK_EQ(K % 32, 0);
  const int64_t eff_splits =
      std::max<int64_t>(1, std::min<int64_t>(splits, 64));
  torch::DeviceGuard guard(xc.device());
  const auto f32_opts = xc.options().dtype(torch::kFloat32);
  const auto stream = v13_current_musa_stream(xc.device());
  torch::Tensor pre = torch::empty({rows, 4}, f32_opts);
  torch::Tensor post = torch::empty({rows, 4}, f32_opts);
  torch::Tensor comb = torch::empty({rows, 4, 4}, f32_opts);
  torch::Tensor partial = torch::empty({eff_splits, rows, 24}, f32_opts);
  torch::Tensor square_sum = torch::empty({eff_splits, rows}, f32_opts);
  const dim3 grid(static_cast<uint32_t>(eff_splits),
                  static_cast<uint32_t>((rows + 7) / 8));
  w5v_wmma_mhc_prenorm_kernel<8><<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(xc.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(wc.data_ptr<c10::BFloat16>()),
      partial.data_ptr<float>(),
      square_sum.data_ptr<float>(),
      static_cast<int32_t>(rows),
      static_cast<int32_t>(K),
      static_cast<int32_t>(eff_splits));
  v13_mhc_reduce_meta_kernel<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
      partial.data_ptr<float>(),
      square_sum.data_ptr<float>(),
      hc_scale.data_ptr<float>(),
      hc_base.data_ptr<float>(),
      pre.data_ptr<float>(),
      post.data_ptr<float>(),
      comb.data_ptr<float>(),
      rows,
      eff_splits,
      w5l_to_f32(K),
      w5l_to_f32(norm_eps),
      sinkhorn_iters,
      w5l_to_f32(sinkhorn_eps));
  v13_check_musa_kernel_launch("v13_w5v_wmma_mhc_prenorm_meta");
  return {std::move(pre), std::move(post), std::move(comb)};
}

}  // namespace xllm::kernel::musa
