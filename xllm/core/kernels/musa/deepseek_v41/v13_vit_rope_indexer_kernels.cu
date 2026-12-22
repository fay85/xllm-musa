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
#include <mutex>
#include <tuple>
#include <unordered_map>

#include "core/kernels/musa/deepseek_v41/v13_musa_common.cuh"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/kernels/musa/musa_kernel_utils.h"

namespace xllm::kernel::musa {

using namespace v13_detail;

namespace {

__global__ void w5_vit_rmsnorm_bf16_kernel(const c10::BFloat16* __restrict__ x,
                                           const float* __restrict__ w,
                                           c10::BFloat16* __restrict__ out,
                                           int64_t hidden,
                                           float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const c10::BFloat16* x_row = x + row * hidden;
  c10::BFloat16* o_row = out + row * hidden;
  __shared__ float smem[32];
  float sum_sq = 0.0f;
  for (int64_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = w5l_to_f32(x_row[i]);
    sum_sq += v * v;
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  if (lane == 0) smem[warp] = sum_sq;
  __syncthreads();
  if (warp == 0) {
    const int nwarps = blockDim.x >> 5;
    float s = (lane < nwarps) ? smem[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, off);
    }
    if (lane == 0) smem[0] = rsqrtf(s / w5l_to_f32(hidden) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  for (int64_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = w5l_to_f32(x_row[i]) * inv * w[i];
    o_row[i] = w5l_to_bf16(v);
  }
}

__global__ void w5_vit_qkv_rope_split_kernel(
    const c10::BFloat16* __restrict__ qkv,
    const float* __restrict__ cos_ptr,
    const float* __restrict__ sin_ptr,
    c10::BFloat16* __restrict__ q_out,
    c10::BFloat16* __restrict__ k_out,
    c10::BFloat16* __restrict__ v_out,
    int64_t batch,
    int64_t seq_len,
    int64_t heads,
    int64_t head_dim) {
  const int64_t half = head_dim >> 1;
  const int64_t token_idx = static_cast<int64_t>(blockIdx.x);  // 0 .. B*S - 1
  const int64_t b = token_idx / seq_len;
  const int64_t s = token_idx - b * seq_len;
  const int64_t tid = static_cast<int64_t>(threadIdx.x);
  const int64_t total_pairs = heads * half;
  const int64_t qkv_base = token_idx * (3 * heads * head_dim);
  const int64_t k_off = heads * head_dim;
  const int64_t v_off = 2 * heads * head_dim;
  const float* cos_s = cos_ptr + s * half;
  const float* sin_s = sin_ptr + s * half;
  for (int64_t idx = tid; idx < total_pairs; idx += blockDim.x) {
    const int64_t h = idx / half;
    const int64_t d = idx - h * half;
    const float c = cos_s[d];
    const float sn = sin_s[d];
    const int64_t in_hd = h * head_dim;
    const int64_t out_base = ((b * heads + h) * seq_len + s) * head_dim;

    const float q0 = w5l_to_f32(qkv[qkv_base + in_hd + d]);
    const float q1 = w5l_to_f32(qkv[qkv_base + in_hd + d + half]);
    q_out[out_base + d] = w5l_to_bf16(q0 * c - q1 * sn);
    q_out[out_base + d + half] = w5l_to_bf16(q1 * c + q0 * sn);

    const float k0 = w5l_to_f32(qkv[qkv_base + k_off + in_hd + d]);
    const float k1 = w5l_to_f32(qkv[qkv_base + k_off + in_hd + d + half]);
    k_out[out_base + d] = w5l_to_bf16(k0 * c - k1 * sn);
    k_out[out_base + d + half] = w5l_to_bf16(k1 * c + k0 * sn);

    v_out[out_base + d] = qkv[qkv_base + v_off + in_hd + d];
    v_out[out_base + d + half] = qkv[qkv_base + v_off + in_hd + d + half];
  }
}

__global__ void w5_vit_swiglu_bf16_kernel(
    const c10::BFloat16* __restrict__ projected,
    c10::BFloat16* __restrict__ out,
    int64_t inter) {
  const int64_t row = static_cast<int64_t>(blockIdx.y);
  const int64_t col = (static_cast<int64_t>(blockIdx.x) * blockDim.x +
                       static_cast<int64_t>(threadIdx.x)) *
                      8;
  if (col >= inter) return;
  const c10::BFloat16* row_in = projected + row * (2 * inter);
  const uint4 g_raw = *reinterpret_cast<const uint4*>(row_in + col);
  const uint4 u_raw = *reinterpret_cast<const uint4*>(row_in + inter + col);
  const c10::BFloat16* gv = reinterpret_cast<const c10::BFloat16*>(&g_raw);
  const c10::BFloat16* uv = reinterpret_cast<const c10::BFloat16*>(&u_raw);
  uint4 o_raw;
  c10::BFloat16* ov = reinterpret_cast<c10::BFloat16*>(&o_raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float g = w5l_to_f32(gv[i]);
    const float u = w5l_to_f32(uv[i]);
    ov[i] = w5l_to_bf16((g / (1.0f + expf(-g))) * u);
  }
  *reinterpret_cast<uint4*>(out + row * inter + col) = o_raw;
}

template <typename PosT>
__global__ void w5f_rmsnorm_split2_rope_key_kernel(
    const c10::BFloat16* __restrict__ q_src,
    const c10::BFloat16* __restrict__ kv_src,
    const c10::BFloat16* __restrict__ w_q,
    const c10::BFloat16* __restrict__ w_kv,
    const PosT* __restrict__ positions,
    const float* __restrict__ table,
    c10::BFloat16* __restrict__ out_q,
    c10::BFloat16* __restrict__ out_kv,
    int64_t q_stride,
    int64_t kv_stride,
    int64_t q_dim,
    int64_t kv_dim,
    int64_t rotary,
    int64_t table_rows,
    float eps) {
  __shared__ float warp_sums[8];
  __shared__ float kv_rot[128];  // holds rotated tail dims (rotary <= 128)
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t branch = static_cast<int32_t>(blockIdx.y);
  const int64_t dim = (branch == 0) ? q_dim : kv_dim;
  const c10::BFloat16* src =
      (branch == 0) ? (q_src + row * q_stride) : (kv_src + row * kv_stride);
  const c10::BFloat16* w = (branch == 0) ? w_q : w_kv;
  c10::BFloat16* dst =
      (branch == 0) ? (out_q + row * q_dim) : (out_kv + row * kv_dim);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  float sq = 0.0f;
  for (int64_t c = tid; c < dim; c += blockDim.x) {
    const float v = w5l_to_f32(src[c]);
    sq += v * v;
  }
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, delta, 32);
  }
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int32_t delta = 4; delta > 0; delta >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, delta, 32);
    }
    if (lane == 0) warp_sums[0] = rsqrtf(s / w5l_to_f32(dim) + eps);
  }
  __syncthreads();
  const float inv = warp_sums[0];

  if (branch == 0) {
    for (int64_t c = tid; c < dim; c += blockDim.x) {
      const float v = w5l_to_f32(src[c]);
      dst[c] = w5l_to_bf16(v * inv * w5l_to_f32(w[c]));
    }
    return;
  }

  // branch == 1 (key): write non-rotary dims directly, stage rotary tail in
  // smem (preserves BF16 rounding!)
  const int64_t start = dim - rotary;
  for (int64_t c = tid; c < dim; c += blockDim.x) {
    const c10::BFloat16 norm_bf =
        w5l_to_bf16(w5l_to_f32(src[c]) * inv * w5l_to_f32(w[c]));
    if (c < start) {
      dst[c] = norm_bf;
    } else {
      kv_rot[c - start] = w5l_to_f32(norm_bf);
    }
  }
  __syncthreads();
  const int64_t half_r = rotary >> 1;
  if (tid < half_r) {
    const int64_t pos = static_cast<int64_t>(positions[row]);
    const int64_t clamped_pos =
        pos < 0 ? 0 : (pos >= table_rows ? table_rows - 1 : pos);
    const float* vals = table + clamped_pos * rotary;
    const float x = kv_rot[tid * 2];
    const float y = kv_rot[tid * 2 + 1];
    const float cs = vals[tid];
    const float sn = vals[half_r + tid];
    dst[start + tid * 2] = w5l_to_bf16(x * cs - y * sn);
    dst[start + tid * 2 + 1] = w5l_to_bf16(y * cs + x * sn);
  }
}

template <typename PosT>
__global__ void w5f_rope_tail64_inplace_kernel(
    c10::BFloat16* __restrict__ data,
    const PosT* __restrict__ positions,
    const float* __restrict__ table,
    int64_t rows,
    int64_t heads,
    int64_t hidden,
    int64_t rotary,
    int64_t table_rows,
    bool inverse) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  if (row >= rows) return;
  const int64_t half_r = rotary >> 1;
  if (lane >= half_r) return;
  const int64_t token = row / heads;
  const int64_t pos = static_cast<int64_t>(positions[token]);
  const int64_t clamped_pos =
      pos < 0 ? 0 : (pos >= table_rows ? table_rows - 1 : pos);
  const float* vals = table + clamped_pos * rotary;
  c10::BFloat16* ptr = data + row * hidden + (hidden - rotary) + lane * 2;
  const float x = w5l_to_f32(ptr[0]);
  const float y = w5l_to_f32(ptr[1]);
  const float cs = vals[lane];
  const float sn = inverse ? -vals[half_r + lane] : vals[half_r + lane];
  ptr[0] = w5l_to_bf16(x * cs - y * sn);
  ptr[1] = w5l_to_bf16(y * cs + x * sn);
}

template <typename TableT, typename PosT>
__global__ void __launch_bounds__(256) w5o_indexer_score_paged_q1_kernel(
    const uint16_t* __restrict__ q_bf16,      // [32, 128]
    const uint16_t* __restrict__ cache_bf16,  // [num_pages, page_size, 128]
    const TableT* __restrict__ table,         // [max_pages]
    const uint16_t* __restrict__ hw_bf16,     // [32]
    const PosT* __restrict__ pos_ptr,         // [1]
    float* __restrict__ out_scores,           // [committed]
    int64_t committed,
    int64_t page_size,
    int64_t max_pages,
    int64_t ratio) {
  __shared__ uint16_t sq[32 * 128];
  __shared__ float shw[32];

  const int64_t q_idx = static_cast<int64_t>(blockIdx.y);
  q_bf16 += q_idx * 32 * 128;
  hw_bf16 += q_idx * 32;
  pos_ptr += q_idx;
  out_scores += q_idx * committed;
  // Cooperative load q[32,128] via uint4 (512 uint4s / 256 threads = 2 iters!)
  const uint4* q_src = reinterpret_cast<const uint4*>(q_bf16);
  uint4* q_dst = reinterpret_cast<uint4*>(sq);
  for (int32_t i = threadIdx.x; i < 512; i += 256) {
    q_dst[i] = q_src[i];
  }
  if (threadIdx.x < 32) {
    shw[threadIdx.x] =
        __uint_as_float(static_cast<uint32_t>(hw_bf16[threadIdx.x]) << 16);
  }
  __syncthreads();

  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t pos_val = static_cast<int64_t>(pos_ptr[0]);
  int64_t vis = (pos_val + 1) / ratio;
  if (vis < 0) vis = 0;
  if (vis > committed) vis = committed;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;

  for (int64_t t = static_cast<int64_t>(blockIdx.x) * 8 + warp; t < committed;
       t += stride) {
    if (t >= vis) {
      if (lane == 0) out_scores[t] = -INFINITY;
      continue;
    }
    const int64_t pg_idx = t / page_size;
    const int64_t pg_off = t - pg_idx * page_size;
    const int64_t blk =
        (pg_idx < max_pages) ? static_cast<int64_t>(table[pg_idx]) : -1;
    if (blk < 0) {
      if (lane == 0) out_scores[t] = -INFINITY;
      continue;
    }
    const uint2* k_row = reinterpret_cast<const uint2*>(
        cache_bf16 + (blk * page_size + pg_off) * 128);
    const uint2 kv = __ldg(k_row + lane);
    const float k0 = __uint_as_float((kv.x & 0xffffu) << 16);
    const float k1 = __uint_as_float(kv.x & 0xffff0000u);
    const float k2 = __uint_as_float((kv.y & 0xffffu) << 16);
    const float k3 = __uint_as_float(kv.y & 0xffff0000u);

    float total_score = 0.0f;
#pragma unroll 4
    for (int32_t h = 0; h < 32; ++h) {
      const uint2 qv = reinterpret_cast<const uint2*>(sq + h * 128)[lane];
      float dot = fmaf(__uint_as_float((qv.x & 0xffffu) << 16), k0, 0.0f);
      dot = fmaf(__uint_as_float(qv.x & 0xffff0000u), k1, dot);
      dot = fmaf(__uint_as_float((qv.y & 0xffffu) << 16), k2, dot);
      dot = fmaf(__uint_as_float(qv.y & 0xffff0000u), k3, dot);
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off, 32);
      }
      if (lane == 0 && dot > 0.0f) {
        const float dot_bf16 = w5l_to_f32(w5l_to_bf16(dot));
        const float prod_bf16 = w5l_to_f32(w5l_to_bf16(dot_bf16 * shw[h]));
        total_score += prod_bf16;
      }
    }
    if (lane == 0) {
      out_scores[t] = w5l_to_f32(w5l_to_bf16(total_score));
    }
  }
}

template <typename TableT, typename PosT>
__global__ void __launch_bounds__(256) w5v_indexer_score_paged_q1_wmma_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ cache_bf16,
    const TableT* __restrict__ table,
    const uint16_t* __restrict__ hw_bf16,
    const PosT* __restrict__ pos_ptr,
    float* __restrict__ out_scores,
    int64_t committed,
    int64_t page_size,
    int64_t max_pages,
    int64_t ratio) {
  const int64_t q_idx = static_cast<int64_t>(blockIdx.y);
  q_bf16 += q_idx * 32 * 128;
  hw_bf16 += q_idx * 32;
  pos_ptr += q_idx;
  out_scores += q_idx * committed;
  __shared__ uint4 sq_v[32 * 16];
  __shared__ float shw[32];

  const uint4* q_src = reinterpret_cast<const uint4*>(q_bf16);
  for (int32_t i = threadIdx.x; i < 512; i += 256) {
    sq_v[i] = q_src[i];
  }
  if (threadIdx.x < 32) {
    shw[threadIdx.x] =
        __uint_as_float(static_cast<uint32_t>(hw_bf16[threadIdx.x]) << 16);
  }
  __syncthreads();

  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;
  const int32_t col8 = lane & 7;

  const int64_t pos_val = static_cast<int64_t>(pos_ptr[0]);
  int64_t vis = (pos_val + 1) / ratio;
  if (vis < 0) vis = 0;
  if (vis > committed) vis = committed;

  const float hw0 = shw[col8];
  const float hw1 = shw[col8 + 8];
  const float hw2 = shw[col8 + 16];
  const float hw3 = shw[col8 + 24];

  const uint4* q0_ptr = sq_v + (frag_row + 0) * 16;
  const uint4* q1_ptr = sq_v + (frag_row + 8) * 16;
  const uint4* q2_ptr = sq_v + (frag_row + 16) * 16;
  const uint4* q3_ptr = sq_v + (frag_row + 24) * 16;

  const int64_t num_groups = (committed + 7) >> 3;
  const int64_t g_stride = static_cast<int64_t>(gridDim.x) * 8;
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int64_t g = static_cast<int64_t>(blockIdx.x) * 8 + warp; g < num_groups;
       g += g_stride) {
    const int64_t t_base = g << 3;
    if (t_base >= vis) {
      if (lane < 8 && (t_base + lane) < committed) {
        out_scores[t_base + lane] = -INFINITY;
      }
      continue;
    }
    const int64_t pg_idx = t_base / page_size;
    const int64_t pg_off = t_base - pg_idx * page_size;
    const int64_t blk =
        (pg_idx < max_pages) ? static_cast<int64_t>(table[pg_idx]) : -1;
    if (blk < 0) {
      if (lane < 8 && (t_base + lane) < committed) {
        out_scores[t_base + lane] = -INFINITY;
      }
      continue;
    }
    const int64_t tok = t_base + frag_row;
    const bool tok_valid = (tok < vis);
    const int64_t safe_frag = tok_valid ? frag_row : 0;
    const uint4* k_ptr = reinterpret_cast<const uint4*>(
        cache_bf16 + (blk * page_size + pg_off + safe_frag) * 128);

    int32_t acc0[4] = {0, 0, 0, 0};
    int32_t acc1[4] = {0, 0, 0, 0};

#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const int32_t off = ks * 4 + quad;
      const uint4 va = tok_valid ? __ldg(k_ptr + off) : zero4;
      const int32_t a0[2] = {static_cast<int32_t>(va.x),
                             static_cast<int32_t>(va.y)};
      const int32_t a1[2] = {static_cast<int32_t>(va.z),
                             static_cast<int32_t>(va.w)};

      const uint4 vb0 = q0_ptr[off];
      const uint4 vb1 = q1_ptr[off];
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

      const uint4 vb2 = q2_ptr[off];
      const uint4 vb3 = q3_ptr[off];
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

    auto contrib = [](int32_t raw_i, float hw) -> float {
      const float d = __int_as_float(raw_i);
      if (d > 0.0f) {
        return w5v_bf16_round_f32(w5v_bf16_round_f32(d) * hw);
      }
      return 0.0f;
    };

    float s_lo = contrib(acc0[0], hw0) + contrib(acc0[1], hw1) +
                 contrib(acc1[0], hw2) + contrib(acc1[1], hw3);
    float s_hi = contrib(acc0[2], hw0) + contrib(acc0[3], hw1) +
                 contrib(acc1[2], hw2) + contrib(acc1[3], hw3);

#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      s_lo += __shfl_xor_sync(0xffffffffu, s_lo, off);
      s_hi += __shfl_xor_sync(0xffffffffu, s_hi, off);
    }
    if (col8 == 0) {
      const int64_t t0 = t_base + acc_row;
      const int64_t t4 = t_base + acc_row + 4;
      if (t0 < committed)
        out_scores[t0] = (t0 < vis) ? w5v_bf16_round_f32(s_lo) : -INFINITY;
      if (t4 < committed)
        out_scores[t4] = (t4 < vis) ? w5v_bf16_round_f32(s_hi) : -INFINITY;
    }
  }
}

template <int NumQ, typename TableT, typename PosT>
__global__ void __launch_bounds__(256) w6j_indexer_score_paged_qN_wmma_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ cache_bf16,
    const TableT* __restrict__ table,
    const uint16_t* __restrict__ hw_bf16,
    const PosT* __restrict__ pos_ptr,
    float* __restrict__ out_scores,
    int64_t committed,
    int64_t page_size,
    int64_t max_pages,
    int64_t ratio) {
  __shared__ uint4 sq_v[NumQ][512];
  __shared__ float shw[NumQ][32];
  const uint4* q_src = reinterpret_cast<const uint4*>(q_bf16);
#pragma unroll
  for (int q = 0; q < NumQ; ++q) {
    for (int32_t i = threadIdx.x; i < 512; i += 256) {
      sq_v[q][i] = q_src[q * 512 + i];
    }
    if (threadIdx.x < 32) {
      shw[q][threadIdx.x] = __uint_as_float(
          static_cast<uint32_t>(hw_bf16[q * 32 + threadIdx.x]) << 16);
    }
  }
  __syncthreads();

  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;
  const int32_t col8 = lane & 7;

  int64_t vis[NumQ];
  int64_t max_vis = 0;
#pragma unroll
  for (int q = 0; q < NumQ; ++q) {
    int64_t v = (static_cast<int64_t>(pos_ptr[q]) + 1) / ratio;
    if (v < 0) v = 0;
    if (v > committed) v = committed;
    vis[q] = v;
    if (v > max_vis) max_vis = v;
  }

  const int64_t num_groups = (committed + 7) >> 3;
  const int64_t g_stride = static_cast<int64_t>(gridDim.x) * 8;
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int64_t g = static_cast<int64_t>(blockIdx.x) * 8 + warp; g < num_groups;
       g += g_stride) {
    const int64_t t_base = g << 3;
    if (t_base >= max_vis) {
      if (lane < 8 && (t_base + lane) < committed) {
#pragma unroll
        for (int q = 0; q < NumQ; ++q) {
          out_scores[q * committed + t_base + lane] = -INFINITY;
        }
      }
      continue;
    }
    const int64_t pg_idx = t_base / page_size;
    const int64_t pg_off = t_base - pg_idx * page_size;
    const int64_t blk =
        (pg_idx < max_pages) ? static_cast<int64_t>(table[pg_idx]) : -1;
    if (blk < 0) {
      if (lane < 8 && (t_base + lane) < committed) {
#pragma unroll
        for (int q = 0; q < NumQ; ++q) {
          out_scores[q * committed + t_base + lane] = -INFINITY;
        }
      }
      continue;
    }
    const int64_t tok = t_base + frag_row;
    const bool tok_valid = (tok < max_vis);
    const int64_t safe_frag = tok_valid ? frag_row : 0;
    const uint4* k_ptr = reinterpret_cast<const uint4*>(
        cache_bf16 + (blk * page_size + pg_off + safe_frag) * 128);

    int32_t acc0[NumQ][4];
    int32_t acc1[NumQ][4];
#pragma unroll
    for (int q = 0; q < NumQ; ++q) {
      acc0[q][0] = acc0[q][1] = acc0[q][2] = acc0[q][3] = 0;
      acc1[q][0] = acc1[q][1] = acc1[q][2] = acc1[q][3] = 0;
    }

#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const int32_t off = ks * 4 + quad;
      const uint4 va = tok_valid ? __ldg(k_ptr + off) : zero4;
      const int32_t a0[2] = {static_cast<int32_t>(va.x),
                             static_cast<int32_t>(va.y)};
      const int32_t a1[2] = {static_cast<int32_t>(va.z),
                             static_cast<int32_t>(va.w)};
#pragma unroll
      for (int q = 0; q < NumQ; ++q) {
        const uint4 vb0 = sq_v[q][(frag_row + 0) * 16 + off];
        const uint4 vb1 = sq_v[q][(frag_row + 8) * 16 + off];
        const int32_t b0_0[4] = {static_cast<int32_t>(vb0.x),
                                 static_cast<int32_t>(vb0.y),
                                 static_cast<int32_t>(vb1.x),
                                 static_cast<int32_t>(vb1.y)};
        const int32_t b0_1[4] = {static_cast<int32_t>(vb0.z),
                                 static_cast<int32_t>(vb0.w),
                                 static_cast<int32_t>(vb1.z),
                                 static_cast<int32_t>(vb1.w)};
        w5u_mma_bf16_m8n16k16(acc0[q], a0, b0_0);
        w5u_mma_bf16_m8n16k16(acc0[q], a1, b0_1);

        const uint4 vb2 = sq_v[q][(frag_row + 16) * 16 + off];
        const uint4 vb3 = sq_v[q][(frag_row + 24) * 16 + off];
        const int32_t b1_0[4] = {static_cast<int32_t>(vb2.x),
                                 static_cast<int32_t>(vb2.y),
                                 static_cast<int32_t>(vb3.x),
                                 static_cast<int32_t>(vb3.y)};
        const int32_t b1_1[4] = {static_cast<int32_t>(vb2.z),
                                 static_cast<int32_t>(vb2.w),
                                 static_cast<int32_t>(vb3.z),
                                 static_cast<int32_t>(vb3.w)};
        w5u_mma_bf16_m8n16k16(acc1[q], a0, b1_0);
        w5u_mma_bf16_m8n16k16(acc1[q], a1, b1_1);
      }
    }

    auto contrib = [](int32_t raw_i, float hw) -> float {
      const float d = __int_as_float(raw_i);
      if (d > 0.0f) {
        return w5v_bf16_round_f32(w5v_bf16_round_f32(d) * hw);
      }
      return 0.0f;
    };

#pragma unroll
    for (int q = 0; q < NumQ; ++q) {
      const float hw0 = shw[q][col8];
      const float hw1 = shw[q][col8 + 8];
      const float hw2 = shw[q][col8 + 16];
      const float hw3 = shw[q][col8 + 24];
      float s_lo = contrib(acc0[q][0], hw0) + contrib(acc0[q][1], hw1) +
                   contrib(acc1[q][0], hw2) + contrib(acc1[q][1], hw3);
      float s_hi = contrib(acc0[q][2], hw0) + contrib(acc0[q][3], hw1) +
                   contrib(acc1[q][2], hw2) + contrib(acc1[q][3], hw3);
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        s_lo += __shfl_xor_sync(0xffffffffu, s_lo, off);
        s_hi += __shfl_xor_sync(0xffffffffu, s_hi, off);
      }
      if (col8 == 0) {
        const int64_t t0 = t_base + acc_row;
        const int64_t t4 = t_base + acc_row + 4;
        if (t0 < committed) {
          out_scores[q * committed + t0] =
              (t0 < vis[q]) ? w5v_bf16_round_f32(s_lo) : -INFINITY;
        }
        if (t4 < committed) {
          out_scores[q * committed + t4] =
              (t4 < vis[q]) ? w5v_bf16_round_f32(s_hi) : -INFINITY;
        }
      }
    }
  }
}

template <typename TableT, typename PosT>
__global__ void __launch_bounds__(256) w6m_indexer_score_paged_q1_3grid_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ cache_bf16,
    const TableT* __restrict__ table,
    const uint16_t* __restrict__ hw_bf16,
    const PosT* __restrict__ pos_ptr,
    const bool* __restrict__ cand_mask,  // nullptr OR [num_q, committed]
                                         // (block8 aligned!)
    float* __restrict__ out_scores,
    int64_t committed,
    int64_t page_size,
    int64_t max_pages,
    int64_t ratio) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  __shared__ uint4 sq_v[512];  // ONLY 8 KB smem -> 3x occupancy!
  __shared__ float shw[32];
  const uint4* q_src =
      reinterpret_cast<const uint4*>(q_bf16) + static_cast<int64_t>(q) * 512;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < 512; i += 256) {
    sq_v[i] = q_src[i];
  }
  if (threadIdx.x < 32) {
    shw[threadIdx.x] = __uint_as_float(
        static_cast<uint32_t>(hw_bf16[q * 32 + threadIdx.x]) << 16);
  }
  __syncthreads();

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;
  const int32_t col8 = lane & 7;

  int64_t vis = (static_cast<int64_t>(pos_ptr[q]) + 1) / ratio;
  if (vis < 0) vis = 0;
  if (vis > committed) vis = committed;

  float* out_q = out_scores + static_cast<int64_t>(q) * committed;
  const bool* cand_q = (cand_mask != nullptr)
                           ? (cand_mask + static_cast<int64_t>(q) * committed)
                           : nullptr;
  const int64_t num_groups = (committed + 7) >> 3;
  const int64_t g_stride = static_cast<int64_t>(gridDim.x) * 8;
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int64_t g = static_cast<int64_t>(blockIdx.x) * 8 + warp; g < num_groups;
       g += g_stride) {
    const int64_t t_base = g << 3;
    if (t_base >= vis) {
      if (lane < 8 && (t_base + lane) < committed)
        out_q[t_base + lane] = -INFINITY;
      continue;
    }
    if (cand_q != nullptr) {
      // Check if ANY of the 8 tokens in this group is a candidate!
      const bool my_c =
          (lane < 8 && (t_base + lane) < vis) ? cand_q[t_base + lane] : false;
      if (__all_sync(0xffffffffu, !my_c)) {
        if (lane < 8 && (t_base + lane) < committed)
          out_q[t_base + lane] = -INFINITY;
        continue;
      }
    }
    const int64_t pg_idx = t_base / page_size;
    const int64_t pg_off = t_base - pg_idx * page_size;
    const int64_t blk =
        (pg_idx < max_pages) ? static_cast<int64_t>(table[pg_idx]) : -1;
    if (blk < 0) {
      if (lane < 8 && (t_base + lane) < committed)
        out_q[t_base + lane] = -INFINITY;
      continue;
    }
    const int64_t tok = t_base + frag_row;
    const bool tok_valid = (tok < vis);
    const int64_t safe_frag = tok_valid ? frag_row : 0;
    const uint4* k_ptr = reinterpret_cast<const uint4*>(
        cache_bf16 + (blk * page_size + pg_off + safe_frag) * 128);

    int32_t acc0[4] = {0, 0, 0, 0};
    int32_t acc1[4] = {0, 0, 0, 0};
#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const int32_t off = ks * 4 + quad;
      const uint4 va = tok_valid ? __ldg(k_ptr + off) : zero4;
      const int32_t a0[2] = {static_cast<int32_t>(va.x),
                             static_cast<int32_t>(va.y)};
      const int32_t a1[2] = {static_cast<int32_t>(va.z),
                             static_cast<int32_t>(va.w)};
      const uint4 vb0 = sq_v[(frag_row + 0) * 16 + off];
      const uint4 vb1 = sq_v[(frag_row + 8) * 16 + off];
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

      const uint4 vb2 = sq_v[(frag_row + 16) * 16 + off];
      const uint4 vb3 = sq_v[(frag_row + 24) * 16 + off];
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
    auto contrib = [](int32_t raw_i, float hw) -> float {
      const float d = __int_as_float(raw_i);
      return (d > 0.0f) ? w5v_bf16_round_f32(w5v_bf16_round_f32(d) * hw) : 0.0f;
    };
    float s_lo = contrib(acc0[0], shw[col8]) + contrib(acc0[1], shw[col8 + 8]) +
                 contrib(acc1[0], shw[col8 + 16]) +
                 contrib(acc1[1], shw[col8 + 24]);
    float s_hi = contrib(acc0[2], shw[col8]) + contrib(acc0[3], shw[col8 + 8]) +
                 contrib(acc1[2], shw[col8 + 16]) +
                 contrib(acc1[3], shw[col8 + 24]);
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      s_lo += __shfl_xor_sync(0xffffffffu, s_lo, off);
      s_hi += __shfl_xor_sync(0xffffffffu, s_hi, off);
    }
    if (col8 == 0) {
      const int64_t t0 = t_base + acc_row;
      const int64_t t4 = t_base + acc_row + 4;
      if (t0 < committed)
        out_q[t0] = (t0 < vis) ? w5v_bf16_round_f32(s_lo) : -INFINITY;
      if (t4 < committed)
        out_q[t4] = (t4 < vis) ? w5v_bf16_round_f32(s_hi) : -INFINITY;
    }
  }
}

__global__ void __launch_bounds__(256)
    w6m_vit_bhsd_to_shd_kernel(const uint4* __restrict__ src,
                               uint4* __restrict__ dst,
                               int32_t B,
                               int32_t H,
                               int32_t S,
                               int32_t vec_D) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);  // 0 .. B*S - 1
  if (row >= B * S) return;
  const int32_t b = row / S;
  const int32_t s = row - b * S;
  const int32_t total_vec = H * vec_D;
  uint4* dst_row = dst + static_cast<int64_t>(row) * total_vec;
  for (int32_t c = static_cast<int32_t>(threadIdx.x); c < total_vec; c += 256) {
    const int32_t h = c / vec_D;
    const int32_t d = c - h * vec_D;
    const int64_t src_idx =
        ((static_cast<int64_t>(b) * H + h) * S + s) * vec_D + d;
    dst_row[c] = __ldg(src + src_idx);
  }
}

template <int NumQ, typename TableT, typename PosT>
__global__ void __launch_bounds__(256)
    w8_indexer_score_paged_qN_cand_wmma_kernel(
        const uint16_t* __restrict__ q_bf16,
        const uint16_t* __restrict__ cache_bf16,
        const TableT* __restrict__ table,
        const uint16_t* __restrict__ hw_bf16,
        const PosT* __restrict__ pos_ptr,
        const bool* __restrict__ cand_mask,
        float* __restrict__ out_scores,
        int64_t committed,
        int64_t page_size,
        int64_t max_pages,
        int64_t ratio) {
  const int32_t q_base = static_cast<int32_t>(blockIdx.y) * NumQ;
  __shared__ uint4 sq_v[NumQ][512];
  __shared__ float shw[NumQ][32];
  const uint4* q_src = reinterpret_cast<const uint4*>(q_bf16) +
                       static_cast<int64_t>(q_base) * 512;
#pragma unroll
  for (int q = 0; q < NumQ; ++q) {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < 512; i += 256) {
      sq_v[q][i] = q_src[q * 512 + i];
    }
    if (threadIdx.x < 32) {
      shw[q][threadIdx.x] = __uint_as_float(
          static_cast<uint32_t>(hw_bf16[(q_base + q) * 32 + threadIdx.x])
          << 16);
    }
  }
  __syncthreads();

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;
  const int32_t col8 = lane & 7;

  int64_t vis[NumQ];
  int64_t max_vis = 0;
#pragma unroll
  for (int q = 0; q < NumQ; ++q) {
    int64_t v = (static_cast<int64_t>(pos_ptr[q_base + q]) + 1) / ratio;
    if (v < 0) v = 0;
    if (v > committed) v = committed;
    vis[q] = v;
    if (v > max_vis) max_vis = v;
  }

  float* out_base = out_scores + static_cast<int64_t>(q_base) * committed;
  const bool* cand_base =
      (cand_mask != nullptr)
          ? (cand_mask + static_cast<int64_t>(q_base) * committed)
          : nullptr;
  const int64_t num_groups = (committed + 7) >> 3;
  const int64_t g_stride = static_cast<int64_t>(gridDim.x) * 8;
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int64_t g = static_cast<int64_t>(blockIdx.x) * 8 + warp; g < num_groups;
       g += g_stride) {
    const int64_t t_base = g << 3;
    if (t_base >= max_vis) {
      if (lane < 8 && (t_base + lane) < committed) {
#pragma unroll
        for (int q = 0; q < NumQ; ++q) {
          out_base[q * committed + t_base + lane] = -INFINITY;
        }
      }
      continue;
    }
    if (cand_base != nullptr) {
      bool any_c = false;
      if (lane < 8 && (t_base + lane) < max_vis) {
#pragma unroll
        for (int q = 0; q < NumQ; ++q) {
          if ((t_base + lane) < vis[q] &&
              cand_base[q * committed + t_base + lane]) {
            any_c = true;
          }
        }
      }
      if (__all_sync(0xffffffffu, !any_c)) {
        if (lane < 8 && (t_base + lane) < committed) {
#pragma unroll
          for (int q = 0; q < NumQ; ++q) {
            out_base[q * committed + t_base + lane] = -INFINITY;
          }
        }
        continue;
      }
    }
    const int64_t pg_idx = t_base / page_size;
    const int64_t pg_off = t_base - pg_idx * page_size;
    const int64_t blk =
        (pg_idx < max_pages) ? static_cast<int64_t>(table[pg_idx]) : -1;
    if (blk < 0) {
      if (lane < 8 && (t_base + lane) < committed) {
#pragma unroll
        for (int q = 0; q < NumQ; ++q) {
          out_base[q * committed + t_base + lane] = -INFINITY;
        }
      }
      continue;
    }
    const int64_t tok = t_base + frag_row;
    const bool tok_valid = (tok < max_vis);
    const int64_t safe_frag = tok_valid ? frag_row : 0;
    const uint4* k_ptr = reinterpret_cast<const uint4*>(
        cache_bf16 + (blk * page_size + pg_off + safe_frag) * 128);

    int32_t acc0[NumQ][4];
    int32_t acc1[NumQ][4];
#pragma unroll
    for (int q = 0; q < NumQ; ++q) {
      acc0[q][0] = acc0[q][1] = acc0[q][2] = acc0[q][3] = 0;
      acc1[q][0] = acc1[q][1] = acc1[q][2] = acc1[q][3] = 0;
    }

#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const int32_t off = ks * 4 + quad;
      const uint4 va = tok_valid ? __ldg(k_ptr + off) : zero4;
      const int32_t a0[2] = {static_cast<int32_t>(va.x),
                             static_cast<int32_t>(va.y)};
      const int32_t a1[2] = {static_cast<int32_t>(va.z),
                             static_cast<int32_t>(va.w)};
#pragma unroll
      for (int q = 0; q < NumQ; ++q) {
        const uint4 vb0 = sq_v[q][(frag_row + 0) * 16 + off];
        const uint4 vb1 = sq_v[q][(frag_row + 8) * 16 + off];
        const int32_t b0_0[4] = {static_cast<int32_t>(vb0.x),
                                 static_cast<int32_t>(vb0.y),
                                 static_cast<int32_t>(vb1.x),
                                 static_cast<int32_t>(vb1.y)};
        const int32_t b0_1[4] = {static_cast<int32_t>(vb0.z),
                                 static_cast<int32_t>(vb0.w),
                                 static_cast<int32_t>(vb1.z),
                                 static_cast<int32_t>(vb1.w)};
        w5u_mma_bf16_m8n16k16(acc0[q], a0, b0_0);
        w5u_mma_bf16_m8n16k16(acc0[q], a1, b0_1);

        const uint4 vb2 = sq_v[q][(frag_row + 16) * 16 + off];
        const uint4 vb3 = sq_v[q][(frag_row + 24) * 16 + off];
        const int32_t b1_0[4] = {static_cast<int32_t>(vb2.x),
                                 static_cast<int32_t>(vb2.y),
                                 static_cast<int32_t>(vb3.x),
                                 static_cast<int32_t>(vb3.y)};
        const int32_t b1_1[4] = {static_cast<int32_t>(vb2.z),
                                 static_cast<int32_t>(vb2.w),
                                 static_cast<int32_t>(vb3.z),
                                 static_cast<int32_t>(vb3.w)};
        w5u_mma_bf16_m8n16k16(acc1[q], a0, b1_0);
        w5u_mma_bf16_m8n16k16(acc1[q], a1, b1_1);
      }
    }

    auto contrib = [](int32_t raw_i, float hw) -> float {
      const float d = __int_as_float(raw_i);
      if (d > 0.0f) {
        return w5v_bf16_round_f32(w5v_bf16_round_f32(d) * hw);
      }
      return 0.0f;
    };

#pragma unroll
    for (int q = 0; q < NumQ; ++q) {
      const float hw0 = shw[q][col8];
      const float hw1 = shw[q][col8 + 8];
      const float hw2 = shw[q][col8 + 16];
      const float hw3 = shw[q][col8 + 24];
      float s_lo = contrib(acc0[q][0], hw0) + contrib(acc0[q][1], hw1) +
                   contrib(acc1[q][0], hw2) + contrib(acc1[q][1], hw3);
      float s_hi = contrib(acc0[q][2], hw0) + contrib(acc0[q][3], hw1) +
                   contrib(acc1[q][2], hw2) + contrib(acc1[q][3], hw3);
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        s_lo += __shfl_xor_sync(0xffffffffu, s_lo, off);
        s_hi += __shfl_xor_sync(0xffffffffu, s_hi, off);
      }
      if (col8 == 0) {
        const int64_t t0 = t_base + acc_row;
        const int64_t t4 = t_base + acc_row + 4;
        if (t0 < committed) {
          out_base[q * committed + t0] =
              (t0 < vis[q]) ? w5v_bf16_round_f32(s_lo) : -INFINITY;
        }
        if (t4 < committed) {
          out_base[q * committed + t4] =
              (t4 < vis[q]) ? w5v_bf16_round_f32(s_hi) : -INFINITY;
        }
      }
    }
  }
}

template <int NumQ, int TileG, typename TableT, typename PosT>
__global__ void __launch_bounds__(256)
    w8i_indexer_score_paged_qN_tG_wmma_kernel(
        const uint16_t* __restrict__ q_bf16,
        const uint16_t* __restrict__ cache_bf16,
        const TableT* __restrict__ table,
        const uint16_t* __restrict__ hw_bf16,
        const PosT* __restrict__ pos_ptr,
        const bool* __restrict__ cand_mask,
        float* __restrict__ out_scores,
        int64_t committed,
        int64_t page_size,
        int64_t max_pages,
        int64_t ratio) {
  const int32_t q_base = static_cast<int32_t>(blockIdx.y) * NumQ;
  // Stride 17 uint4s per head (272 B) eliminates 8-way SMEM bank conflicts on
  // MP31!
  __shared__ uint4 sq_v[NumQ][32][17];
  __shared__ float shw[NumQ][32];
  const uint4* q_src = reinterpret_cast<const uint4*>(q_bf16) +
                       static_cast<int64_t>(q_base) * 512;
#pragma unroll
  for (int q = 0; q < NumQ; ++q) {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < 512; i += 256) {
      sq_v[q][i >> 4][i & 15] = q_src[q * 512 + i];
    }
    if (threadIdx.x < 32) {
      shw[q][threadIdx.x] = __uint_as_float(
          static_cast<uint32_t>(hw_bf16[(q_base + q) * 32 + threadIdx.x])
          << 16);
    }
  }
  __syncthreads();

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;  // 0..7
  const int32_t acc_row = lane >> 3;   // 0..3
  const int32_t col8 = lane & 7;       // 0..7

  int64_t vis[NumQ];
  int64_t max_vis = 0;
#pragma unroll
  for (int q = 0; q < NumQ; ++q) {
    int64_t v = (static_cast<int64_t>(pos_ptr[q_base + q]) + 1) / ratio;
    if (v < 0) v = 0;
    if (v > committed) v = committed;
    vis[q] = v;
    if (v > max_vis) max_vis = v;
  }

  float* out_base = out_scores + static_cast<int64_t>(q_base) * committed;
  const bool* cand_base =
      (cand_mask != nullptr)
          ? (cand_mask + static_cast<int64_t>(q_base) * committed)
          : nullptr;
  constexpr int64_t kTileToks = TileG * 8;
  const int64_t num_tiles = (committed + kTileToks - 1) / kTileToks;
  const int64_t t_stride = static_cast<int64_t>(gridDim.x) * 8;
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int64_t tile = static_cast<int64_t>(blockIdx.x) * 8 + warp;
       tile < num_tiles;
       tile += t_stride) {
    const int64_t t_base0 = tile * kTileToks;
    if (t_base0 >= max_vis) {
#pragma unroll
      for (int tg = 0; tg < TileG; ++tg) {
        const int64_t tb = t_base0 + tg * 8;
        if (lane < 8 && (tb + lane) < committed) {
#pragma unroll
          for (int q = 0; q < NumQ; ++q) {
            out_base[q * committed + tb + lane] = -INFINITY;
          }
        }
      }
      continue;
    }

    // Check candidate mask across all TileG groups (skip whole tile if all
    // false!)
    if (cand_base != nullptr) {
      bool any_c = false;
#pragma unroll
      for (int tg = 0; tg < TileG; ++tg) {
        const int64_t tb = t_base0 + tg * 8;
        if (lane < 8 && (tb + lane) < max_vis) {
#pragma unroll
          for (int q = 0; q < NumQ; ++q) {
            if ((tb + lane) < vis[q] && cand_base[q * committed + tb + lane]) {
              any_c = true;
            }
          }
        }
      }
      if (__all_sync(0xffffffffu, !any_c)) {
#pragma unroll
        for (int tg = 0; tg < TileG; ++tg) {
          const int64_t tb = t_base0 + tg * 8;
          if (lane < 8 && (tb + lane) < committed) {
#pragma unroll
            for (int q = 0; q < NumQ; ++q) {
              out_base[q * committed + tb + lane] = -INFINITY;
            }
          }
        }
        continue;
      }
    }

    // Single page-table lookup since page_size (128) is a multiple of kTileToks
    // (16 or 32)
    const int64_t pg_idx = t_base0 / page_size;
    const int64_t pg_off = t_base0 - pg_idx * page_size;
    const int64_t blk =
        (pg_idx < max_pages) ? static_cast<int64_t>(table[pg_idx]) : -1;
    if (blk < 0) {
#pragma unroll
      for (int tg = 0; tg < TileG; ++tg) {
        const int64_t tb = t_base0 + tg * 8;
        if (lane < 8 && (tb + lane) < committed) {
#pragma unroll
          for (int q = 0; q < NumQ; ++q) {
            out_base[q * committed + tb + lane] = -INFINITY;
          }
        }
      }
      continue;
    }

    const uint4* k_ptrs[TileG];
    bool tok_valid[TileG];
#pragma unroll
    for (int tg = 0; tg < TileG; ++tg) {
      const int64_t tok = t_base0 + tg * 8 + frag_row;
      tok_valid[tg] = (tok < max_vis);
      const int64_t safe_off =
          tok_valid[tg] ? (pg_off + tg * 8 + frag_row) : pg_off;
      k_ptrs[tg] = reinterpret_cast<const uint4*>(
          cache_bf16 + (blk * page_size + safe_off) * 128);
    }

    int32_t acc0[TileG][NumQ][4];
    int32_t acc1[TileG][NumQ][4];
#pragma unroll
    for (int tg = 0; tg < TileG; ++tg) {
#pragma unroll
      for (int q = 0; q < NumQ; ++q) {
        acc0[tg][q][0] = acc0[tg][q][1] = acc0[tg][q][2] = acc0[tg][q][3] = 0;
        acc1[tg][q][0] = acc1[tg][q][1] = acc1[tg][q][2] = acc1[tg][q][3] = 0;
      }
    }

#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const int32_t off = ks * 4 + quad;
      int32_t a0[TileG][2];
      int32_t a1[TileG][2];
#pragma unroll
      for (int tg = 0; tg < TileG; ++tg) {
        const uint4 va = tok_valid[tg] ? __ldg(k_ptrs[tg] + off) : zero4;
        a0[tg][0] = static_cast<int32_t>(va.x);
        a0[tg][1] = static_cast<int32_t>(va.y);
        a1[tg][0] = static_cast<int32_t>(va.z);
        a1[tg][1] = static_cast<int32_t>(va.w);
      }
#pragma unroll
      for (int q = 0; q < NumQ; ++q) {
        const uint4 vb0 = sq_v[q][frag_row + 0][off];
        const uint4 vb1 = sq_v[q][frag_row + 8][off];
        const int32_t b0_0[4] = {static_cast<int32_t>(vb0.x),
                                 static_cast<int32_t>(vb0.y),
                                 static_cast<int32_t>(vb1.x),
                                 static_cast<int32_t>(vb1.y)};
        const int32_t b0_1[4] = {static_cast<int32_t>(vb0.z),
                                 static_cast<int32_t>(vb0.w),
                                 static_cast<int32_t>(vb1.z),
                                 static_cast<int32_t>(vb1.w)};
#pragma unroll
        for (int tg = 0; tg < TileG; ++tg) {
          w5u_mma_bf16_m8n16k16(acc0[tg][q], a0[tg], b0_0);
          w5u_mma_bf16_m8n16k16(acc0[tg][q], a1[tg], b0_1);
        }
        const uint4 vb2 = sq_v[q][frag_row + 16][off];
        const uint4 vb3 = sq_v[q][frag_row + 24][off];
        const int32_t b1_0[4] = {static_cast<int32_t>(vb2.x),
                                 static_cast<int32_t>(vb2.y),
                                 static_cast<int32_t>(vb3.x),
                                 static_cast<int32_t>(vb3.y)};
        const int32_t b1_1[4] = {static_cast<int32_t>(vb2.z),
                                 static_cast<int32_t>(vb2.w),
                                 static_cast<int32_t>(vb3.z),
                                 static_cast<int32_t>(vb3.w)};
#pragma unroll
        for (int tg = 0; tg < TileG; ++tg) {
          w5u_mma_bf16_m8n16k16(acc1[tg][q], a0[tg], b1_0);
          w5u_mma_bf16_m8n16k16(acc1[tg][q], a1[tg], b1_1);
        }
      }
    }

    auto contrib = [](int32_t raw_i, float hw) -> float {
      const float d = __int_as_float(raw_i);
      if (d > 0.0f) {
        return w5v_bf16_round_f32(w5v_bf16_round_f32(d) * hw);
      }
      return 0.0f;
    };

#pragma unroll
    for (int q = 0; q < NumQ; ++q) {
      const float hw0 = shw[q][col8];
      const float hw1 = shw[q][col8 + 8];
      const float hw2 = shw[q][col8 + 16];
      const float hw3 = shw[q][col8 + 24];
#pragma unroll
      for (int tg = 0; tg < TileG; ++tg) {
        float s_lo =
            contrib(acc0[tg][q][0], hw0) + contrib(acc0[tg][q][1], hw1) +
            contrib(acc1[tg][q][0], hw2) + contrib(acc1[tg][q][1], hw3);
        float s_hi =
            contrib(acc0[tg][q][2], hw0) + contrib(acc0[tg][q][3], hw1) +
            contrib(acc1[tg][q][2], hw2) + contrib(acc1[tg][q][3], hw3);
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          s_lo += __shfl_xor_sync(0xffffffffu, s_lo, off);
          s_hi += __shfl_xor_sync(0xffffffffu, s_hi, off);
        }
        if (col8 == 0) {
          const int64_t tb = t_base0 + tg * 8;
          const int64_t t0 = tb + acc_row;
          const int64_t t4 = tb + acc_row + 4;
          if (t0 < committed) {
            out_base[q * committed + t0] =
                (t0 < vis[q]) ? w5v_bf16_round_f32(s_lo) : -INFINITY;
          }
          if (t4 < committed) {
            out_base[q * committed + t4] =
                (t4 < vis[q]) ? w5v_bf16_round_f32(s_hi) : -INFINITY;
          }
        }
      }
    }
  }
}

}  // namespace

torch::Tensor v13_vit_rmsnorm(const torch::Tensor& x,
                              const torch::Tensor& weight_fp32,
                              double eps) {
  CHECK(x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
  CHECK(weight_fp32.is_contiguous() &&
        weight_fp32.scalar_type() == torch::kFloat32);
  const int64_t rows = x.size(0);
  const int64_t hidden = x.size(1);
  torch::DeviceGuard guard(x.device());
  torch::Tensor out = torch::empty_like(x);
  if (rows == 0) return out;
  constexpr int kThreads = 256;
  w5_vit_rmsnorm_bf16_kernel<<<static_cast<uint32_t>(rows),
                               kThreads,
                               0,
                               v13_current_musa_stream(x.device())>>>(
      x.data_ptr<c10::BFloat16>(),
      weight_fp32.data_ptr<float>(),
      out.data_ptr<c10::BFloat16>(),
      hidden,
      w5l_to_f32(eps));
  v13_check_musa_kernel_launch("v13_vit_rmsnorm");
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v13_vit_qkv_rope_split(
    const torch::Tensor& qkv,
    const torch::Tensor& cos_fp32,
    const torch::Tensor& sin_fp32,
    int64_t batch,
    int64_t seq_len,
    int64_t heads,
    int64_t head_dim) {
  CHECK(qkv.is_contiguous() && qkv.scalar_type() == torch::kBFloat16);
  CHECK(cos_fp32.is_contiguous() && sin_fp32.is_contiguous());
  CHECK_EQ(qkv.numel(), batch * seq_len * 3 * heads * head_dim);
  torch::DeviceGuard guard(qkv.device());
  auto opts = qkv.options();
  torch::Tensor q_out = torch::empty({batch, heads, seq_len, head_dim}, opts);
  torch::Tensor k_out = torch::empty({batch, heads, seq_len, head_dim}, opts);
  torch::Tensor v_out = torch::empty({batch, heads, seq_len, head_dim}, opts);
  const int64_t total_tokens = batch * seq_len;
  const int64_t total_pairs = heads * (head_dim / 2);
  const int threads = static_cast<int>(std::min<int64_t>(
      512, std::max<int64_t>(64, ((total_pairs + 31) / 32) * 32)));
  w5_vit_qkv_rope_split_kernel<<<static_cast<uint32_t>(total_tokens),
                                 threads,
                                 0,
                                 v13_current_musa_stream(qkv.device())>>>(
      qkv.data_ptr<c10::BFloat16>(),
      cos_fp32.data_ptr<float>(),
      sin_fp32.data_ptr<float>(),
      q_out.data_ptr<c10::BFloat16>(),
      k_out.data_ptr<c10::BFloat16>(),
      v_out.data_ptr<c10::BFloat16>(),
      batch,
      seq_len,
      heads,
      head_dim);
  v13_check_musa_kernel_launch("v13_vit_qkv_rope_split");
  return {std::move(q_out), std::move(k_out), std::move(v_out)};
}

torch::Tensor v13_vit_swiglu(const torch::Tensor& projected) {
  CHECK(projected.is_contiguous() &&
        projected.scalar_type() == torch::kBFloat16);
  CHECK_EQ(projected.dim(), 2);
  const int64_t rows = projected.size(0);
  const int64_t inter = projected.size(1) / 2;
  CHECK_EQ(inter % 8, 0);
  torch::DeviceGuard guard(projected.device());
  torch::Tensor out = torch::empty({rows, inter}, projected.options());
  if (rows == 0) return out;
  constexpr int kThreads = 256;
  const dim3 grid(
      static_cast<uint32_t>((inter + kThreads * 8 - 1) / (kThreads * 8)),
      static_cast<uint32_t>(rows));
  w5_vit_swiglu_bf16_kernel<<<grid,
                              kThreads,
                              0,
                              v13_current_musa_stream(projected.device())>>>(
      projected.data_ptr<c10::BFloat16>(),
      out.data_ptr<c10::BFloat16>(),
      inter);
  v13_check_musa_kernel_launch("v13_vit_swiglu");
  return out;
}

namespace {

std::tuple<torch::Tensor, torch::Tensor> launch_rmsnorm_split2_rope_key(
    const torch::Tensor& q_src_contig,
    const torch::Tensor& kv_src_contig,
    int64_t q_stride,
    int64_t kv_stride,
    int64_t rows,
    int64_t q_dim,
    int64_t kv_dim,
    const torch::Tensor& w_q,
    const torch::Tensor& w_kv,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    double eps,
    const char* label) {
  const torch::Tensor wqc = w_q.contiguous();
  const torch::Tensor wkvc = w_kv.contiguous();
  const torch::Tensor posc = positions.contiguous();
  const torch::Tensor tblc = rope_table.contiguous();
  const int64_t rotary = tblc.size(1);
  CHECK_LE(rotary, 128);
  CHECK_EQ(rotary % 2, 0);
  torch::DeviceGuard guard(q_src_contig.device());
  torch::Tensor out_q = torch::empty({rows, q_dim}, q_src_contig.options());
  torch::Tensor out_kv = torch::empty({rows, kv_dim}, kv_src_contig.options());
  if (rows == 0) {
    return {std::move(out_q), std::move(out_kv)};
  }
  const dim3 grid(static_cast<uint32_t>(rows), 2u);
  const musaStream_t stream = v13_current_musa_stream(q_src_contig.device());
  const c10::BFloat16* const q_ptr = q_src_contig.data_ptr<c10::BFloat16>();
  const c10::BFloat16* const kv_ptr =
      (q_src_contig.data_ptr() == kv_src_contig.data_ptr())
          ? (q_ptr + q_dim)
          : kv_src_contig.data_ptr<c10::BFloat16>();
  if (posc.scalar_type() == torch::kInt64) {
    w5f_rmsnorm_split2_rope_key_kernel<int64_t>
        <<<grid, 256, 0, stream>>>(q_ptr,
                                   kv_ptr,
                                   wqc.data_ptr<c10::BFloat16>(),
                                   wkvc.data_ptr<c10::BFloat16>(),
                                   posc.data_ptr<int64_t>(),
                                   tblc.data_ptr<float>(),
                                   out_q.data_ptr<c10::BFloat16>(),
                                   out_kv.data_ptr<c10::BFloat16>(),
                                   q_stride,
                                   kv_stride,
                                   q_dim,
                                   kv_dim,
                                   rotary,
                                   tblc.size(0),
                                   w5l_to_f32(eps));
  } else {
    w5f_rmsnorm_split2_rope_key_kernel<int32_t>
        <<<grid, 256, 0, stream>>>(q_ptr,
                                   kv_ptr,
                                   wqc.data_ptr<c10::BFloat16>(),
                                   wkvc.data_ptr<c10::BFloat16>(),
                                   posc.data_ptr<int32_t>(),
                                   tblc.data_ptr<float>(),
                                   out_q.data_ptr<c10::BFloat16>(),
                                   out_kv.data_ptr<c10::BFloat16>(),
                                   q_stride,
                                   kv_stride,
                                   q_dim,
                                   kv_dim,
                                   rotary,
                                   tblc.size(0),
                                   w5l_to_f32(eps));
  }
  v13_check_musa_kernel_launch(label);
  return {std::move(out_q), std::move(out_kv)};
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> v13_rmsnorm_split2_rope_key(
    const torch::Tensor& qkv_a,
    const torch::Tensor& w_q,
    const torch::Tensor& w_kv,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    int64_t q_dim,
    double eps) {
  const torch::Tensor xc = qkv_a.contiguous();
  const int64_t rows = xc.size(0);
  const int64_t kv_dim = xc.size(1) - q_dim;
  const int64_t total_dim = q_dim + kv_dim;
  return launch_rmsnorm_split2_rope_key(xc,
                                        xc,
                                        total_dim,
                                        total_dim,
                                        rows,
                                        q_dim,
                                        kv_dim,
                                        w_q,
                                        w_kv,
                                        positions,
                                        rope_table,
                                        eps,
                                        "v13_rmsnorm_split2_rope_key");
}

std::tuple<torch::Tensor, torch::Tensor> v13_rmsnorm_dual_rope_key(
    const torch::Tensor& raw_q,
    const torch::Tensor& raw_kv,
    const torch::Tensor& w_q,
    const torch::Tensor& w_kv,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    double eps) {
  const torch::Tensor qc = raw_q.contiguous();
  const torch::Tensor kvc = raw_kv.contiguous();
  const int64_t rows = qc.size(0);
  const int64_t q_dim = qc.size(1);
  const int64_t kv_dim = kvc.size(1);
  CHECK_EQ(kvc.size(0), rows);
  return launch_rmsnorm_split2_rope_key(qc,
                                        kvc,
                                        q_dim,
                                        kv_dim,
                                        rows,
                                        q_dim,
                                        kv_dim,
                                        w_q,
                                        w_kv,
                                        positions,
                                        rope_table,
                                        eps,
                                        "v13_rmsnorm_dual_rope_key");
}

void v13_rope_tail64_inplace(torch::Tensor& data,
                             const torch::Tensor& positions,
                             const torch::Tensor& rope_table,
                             bool inverse) {
  CHECK(data.is_contiguous() && data.scalar_type() == torch::kBFloat16);
  const int64_t tokens = data.size(0);
  if (tokens == 0) return;
  const int64_t heads = data.dim() == 3 ? data.size(1) : 1;
  const int64_t hidden = data.size(-1);
  const int64_t rows = tokens * heads;
  const torch::Tensor posc = positions.contiguous();
  const torch::Tensor tblc = rope_table.contiguous();
  const int64_t rotary = tblc.size(1);
  CHECK_LE(rotary, 64);
  CHECK_EQ(rotary % 2, 0);
  torch::DeviceGuard guard(data.device());
  const uint32_t blocks = static_cast<uint32_t>((rows + 3) / 4);
  const auto stream = v13_current_musa_stream(data.device());
  if (posc.scalar_type() == torch::kInt64) {
    w5f_rope_tail64_inplace_kernel<int64_t>
        <<<blocks, 128, 0, stream>>>(data.data_ptr<c10::BFloat16>(),
                                     posc.data_ptr<int64_t>(),
                                     tblc.data_ptr<float>(),
                                     rows,
                                     heads,
                                     hidden,
                                     rotary,
                                     tblc.size(0),
                                     inverse);
  } else {
    w5f_rope_tail64_inplace_kernel<int32_t>
        <<<blocks, 128, 0, stream>>>(data.data_ptr<c10::BFloat16>(),
                                     posc.data_ptr<int32_t>(),
                                     tblc.data_ptr<float>(),
                                     rows,
                                     heads,
                                     hidden,
                                     rotary,
                                     tblc.size(0),
                                     inverse);
  }
  v13_check_musa_kernel_launch("v13_rope_tail64_inplace");
}

torch::Tensor v13_indexer_score_paged_q1_bf16(const torch::Tensor& query,
                                              const torch::Tensor& index_cache,
                                              const torch::Tensor& index_table,
                                              const torch::Tensor& head_weights,
                                              const torch::Tensor& position,
                                              int64_t committed,
                                              int64_t ratio) {
  CHECK(query.defined() && query.dim() == 3 &&
        query.scalar_type() == torch::kBFloat16);
  CHECK(index_cache.defined() && index_cache.dim() == 3 &&
        index_cache.is_contiguous() &&
        index_cache.scalar_type() == torch::kBFloat16 &&
        index_cache.device() == query.device());
  CHECK_GE(committed, 0);
  const int64_t num_q = query.size(0);
  CHECK_GE(num_q, 1);
  CHECK_LE(num_q, 16);  // W8X2_Q16_V13IDX
  CHECK_EQ(query.size(1), 32);
  CHECK_EQ(query.size(2), 128);
  CHECK_EQ(index_cache.size(2), 128);
  torch::DeviceGuard guard(query.device());
  const torch::Tensor qc = query.contiguous();
  const torch::Tensor hc = head_weights.contiguous();
  const torch::Tensor tc = index_table.contiguous();
  const torch::Tensor pc = position.contiguous();
  torch::Tensor out =
      torch::empty({num_q, committed}, qc.options().dtype(torch::kFloat32));
  if (committed == 0) return out;
  static const bool w5r_pers_q1 = []() {
    const char* e = std::getenv("XLLM_DSV41_W5R_PERSISTENT_PAGED_Q1");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  static const bool w5v_wmma_idx = []() {
    const char* e = std::getenv("XLLM_DSV41_W5V_WMMA_INDEXER_Q1");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  static const bool w5v_is_mp31 = [&]() {
    musaDeviceProp prop;
    if (musaGetDeviceProperties(&prop, qc.device().index()) != musaSuccess)
      return false;
    return prop.major == 3 && prop.minor == 1;
  }();
  const bool use_wmma_idx =
      w5v_wmma_idx && w5v_is_mp31 && (index_cache.size(1) % 8) == 0 &&
      (reinterpret_cast<uintptr_t>(qc.data_ptr()) % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(index_cache.data_ptr()) % 16) == 0;
  const uint32_t raw_grid = static_cast<uint32_t>((committed + 7) / 8);
  const uint32_t grid = (w5r_pers_q1 && raw_grid > 60u) ? 60u : raw_grid;
  static const uint32_t w5z_wmma_max_grid = []() -> uint32_t {
    const char* e = std::getenv("XLLM_DSV41_W5Z_WMMA_IDX_MAX_GRID");
    return (e != nullptr && e[0] != '\0')
               ? static_cast<uint32_t>(std::strtoul(e, nullptr, 10))
               : 0u;
  }();
  const uint32_t raw_wmma_grid = static_cast<uint32_t>((committed + 63) / 64);
  const uint32_t wmma_grid =
      (w5z_wmma_max_grid > 0u && raw_wmma_grid > w5z_wmma_max_grid)
          ? w5z_wmma_max_grid
          : raw_wmma_grid;
  const auto stream = v13_current_musa_stream(qc.device());
  static const bool w6j_multi_q_wmma = []() {
    const char* e = std::getenv("XLLM_DSV41_W6J_MULTI_Q_WMMA_IDX");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  auto launch = [&](auto* tbl_ptr, auto* pos_ptr) {
    if (use_wmma_idx) {
      const uint32_t mq_grid = (raw_wmma_grid > 120u) ? 120u : raw_wmma_grid;
      if (w6j_multi_q_wmma && num_q == 3) {
        w6j_indexer_score_paged_qN_wmma_kernel<3>
            <<<dim3(mq_grid, 1, 1), 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
                reinterpret_cast<const uint16_t*>(
                    index_cache.data_ptr<c10::BFloat16>()),
                tbl_ptr,
                reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
                pos_ptr,
                out.data_ptr<float>(),
                committed,
                index_cache.size(1),
                tc.size(1),
                ratio);
      } else if (w6j_multi_q_wmma && num_q == 2) {
        w6j_indexer_score_paged_qN_wmma_kernel<2>
            <<<dim3(mq_grid, 1, 1), 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
                reinterpret_cast<const uint16_t*>(
                    index_cache.data_ptr<c10::BFloat16>()),
                tbl_ptr,
                reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
                pos_ptr,
                out.data_ptr<float>(),
                committed,
                index_cache.size(1),
                tc.size(1),
                ratio);
      } else {
        const dim3 w_grid(wmma_grid, static_cast<uint32_t>(num_q), 1);
        w5v_indexer_score_paged_q1_wmma_kernel<<<w_grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
            reinterpret_cast<const uint16_t*>(
                index_cache.data_ptr<c10::BFloat16>()),
            tbl_ptr,
            reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
            pos_ptr,
            out.data_ptr<float>(),
            committed,
            index_cache.size(1),
            tc.size(1),
            ratio);
      }
    } else {
      const dim3 f_grid(grid, static_cast<uint32_t>(num_q), 1);
      w5o_indexer_score_paged_q1_kernel<<<f_grid, 256, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
          reinterpret_cast<const uint16_t*>(
              index_cache.data_ptr<c10::BFloat16>()),
          tbl_ptr,
          reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
          pos_ptr,
          out.data_ptr<float>(),
          committed,
          index_cache.size(1),
          tc.size(1),
          ratio);
    }
  };
  if (tc.scalar_type() == torch::kInt32) {
    if (pc.scalar_type() == torch::kInt32)
      launch(tc.data_ptr<int32_t>(), pc.data_ptr<int32_t>());
    else
      launch(tc.data_ptr<int32_t>(), pc.data_ptr<int64_t>());
  } else {
    if (pc.scalar_type() == torch::kInt32)
      launch(tc.data_ptr<int64_t>(), pc.data_ptr<int32_t>());
    else
      launch(tc.data_ptr<int64_t>(), pc.data_ptr<int64_t>());
  }
  v13_check_musa_kernel_launch("w5o_indexer_score_paged_q1");
  return out;
}

torch::Tensor v13_w6m_indexer_score_paged_cand_bf16(
    const torch::Tensor& query,
    const torch::Tensor& index_cache,
    const torch::Tensor& index_table,
    const torch::Tensor& head_weights,
    const torch::Tensor& position,
    int64_t committed,
    int64_t ratio,
    const torch::Tensor& cand_mask,
    const torch::Tensor& out_opt) {
  static const bool w6m_idx_3g = []() {
    const char* e = std::getenv("XLLM_DSV41_W6M_IDX_3GRID_CAND");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  if (!w6m_idx_3g || !w5u_is_mp31_device(query.device()) ||
      (index_cache.size(1) % 8) != 0 || query.size(1) != 32 ||
      query.size(2) != 128) {
    torch::Tensor fb = v13_indexer_score_paged_q1_bf16(query,
                                                       index_cache,
                                                       index_table,
                                                       head_weights,
                                                       position,
                                                       committed,
                                                       ratio);
    if (out_opt.defined() && out_opt.sizes() == fb.sizes()) {
      out_opt.copy_(fb);
      return out_opt;
    }
    return fb;
  }
  const int64_t num_q = query.size(0);
  torch::DeviceGuard guard(query.device());
  const torch::Tensor qc = query.contiguous();
  const torch::Tensor hc = head_weights.contiguous();
  const torch::Tensor tc = index_table.contiguous();
  const torch::Tensor pc = position.contiguous();
  const torch::Tensor cc =
      cand_mask.defined() ? cand_mask.contiguous() : torch::Tensor{};
  // W7H_4C_ZERO_COPY_OUT: Write directly into preallocated slice when provided.
  torch::Tensor out = (out_opt.defined() && out_opt.is_contiguous() &&
                       out_opt.scalar_type() == torch::kFloat32 &&
                       out_opt.size(0) == num_q && out_opt.size(1) == committed)
                          ? out_opt
                          : torch::empty({num_q, committed},
                                         qc.options().dtype(torch::kFloat32));
  if (committed == 0) return out;
  const bool* c_ptr = (cc.defined() && cc.scalar_type() == torch::kBool &&
                       cc.size(0) == num_q && cc.size(1) == committed)
                          ? cc.data_ptr<bool>()
                          : nullptr;
  static const bool w8_idx_mq = []() {
    const char* e = std::getenv("XLLM_DSV41_W8_IDX_MULTIQ");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  static const bool w8i_idx_m16 = []() {
    const char* e = std::getenv("XLLM_DSV41_W8I_IDX_M16");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  const uint32_t raw_g = static_cast<uint32_t>((committed + 63) / 64);
  const uint32_t gx = (raw_g > 60u) ? 60u : raw_g;
  const auto stream = v13_current_musa_stream(qc.device());
  auto launch = [&](auto* tbl_ptr, auto* pos_ptr) {
    if (w8i_idx_m16 && (index_cache.size(1) % 32) == 0 &&
        (num_q == 1 || num_q == 2 || num_q == 3 || num_q == 4 || num_q == 6 ||
         num_q == 8 || num_q == 12 || num_q == 16)) {
      if (num_q == 1) {
        const uint32_t tg_g = static_cast<uint32_t>((committed + 255) / 256);
        const uint32_t gxx = (tg_g > 120u) ? 120u : (tg_g > 0u ? tg_g : 1u);
        w8i_indexer_score_paged_qN_tG_wmma_kernel<1, 4>
            <<<dim3(gxx, 1u, 1u), 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
                reinterpret_cast<const uint16_t*>(
                    index_cache.data_ptr<c10::BFloat16>()),
                tbl_ptr,
                reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
                pos_ptr,
                c_ptr,
                out.data_ptr<float>(),
                committed,
                index_cache.size(1),
                tc.size(1),
                ratio);
        return;
      }
      const uint32_t tg2_g = static_cast<uint32_t>((committed + 127) / 128);
      if ((num_q % 3) == 0) {
        const uint32_t gy = static_cast<uint32_t>(num_q / 3);
        const uint32_t gxx =
            (tg2_g > 120u) ? (gy > 1 ? 60u : 120u) : (tg2_g > 0u ? tg2_g : 1u);
        w8i_indexer_score_paged_qN_tG_wmma_kernel<3, 2>
            <<<dim3(gxx, gy, 1u), 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
                reinterpret_cast<const uint16_t*>(
                    index_cache.data_ptr<c10::BFloat16>()),
                tbl_ptr,
                reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
                pos_ptr,
                c_ptr,
                out.data_ptr<float>(),
                committed,
                index_cache.size(1),
                tc.size(1),
                ratio);
        return;
      }
      const uint32_t gy = static_cast<uint32_t>(num_q / 2);
      const uint32_t gxx =
          (tg2_g > 120u) ? (gy > 1 ? 60u : 120u) : (tg2_g > 0u ? tg2_g : 1u);
      w8i_indexer_score_paged_qN_tG_wmma_kernel<2, 2>
          <<<dim3(gxx, gy, 1u), 256, 0, stream>>>(
              reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
              reinterpret_cast<const uint16_t*>(
                  index_cache.data_ptr<c10::BFloat16>()),
              tbl_ptr,
              reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
              pos_ptr,
              c_ptr,
              out.data_ptr<float>(),
              committed,
              index_cache.size(1),
              tc.size(1),
              ratio);
      return;
    }
    if (w8_idx_mq &&
        (num_q == 2 || num_q == 3 || num_q == 4 || num_q == 6 || num_q == 8)) {
      const uint32_t mq_gx = (raw_g > 120u) ? 120u : raw_g;
      if (num_q == 4 || num_q == 8) {
        const uint32_t gy = static_cast<uint32_t>(num_q / 4);
        const uint32_t gxx = (gy > 1 && mq_gx > 60u) ? 60u : mq_gx;
        w8_indexer_score_paged_qN_cand_wmma_kernel<4>
            <<<dim3(gxx, gy, 1u), 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
                reinterpret_cast<const uint16_t*>(
                    index_cache.data_ptr<c10::BFloat16>()),
                tbl_ptr,
                reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
                pos_ptr,
                c_ptr,
                out.data_ptr<float>(),
                committed,
                index_cache.size(1),
                tc.size(1),
                ratio);
        return;
      }
      if (num_q == 3 || num_q == 6) {
        const uint32_t gy = static_cast<uint32_t>(num_q / 3);
        const uint32_t gxx = (gy > 1 && mq_gx > 60u) ? 60u : mq_gx;
        w8_indexer_score_paged_qN_cand_wmma_kernel<3>
            <<<dim3(gxx, gy, 1u), 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
                reinterpret_cast<const uint16_t*>(
                    index_cache.data_ptr<c10::BFloat16>()),
                tbl_ptr,
                reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
                pos_ptr,
                c_ptr,
                out.data_ptr<float>(),
                committed,
                index_cache.size(1),
                tc.size(1),
                ratio);
        return;
      }
      w8_indexer_score_paged_qN_cand_wmma_kernel<2>
          <<<dim3(mq_gx, 1u, 1u), 256, 0, stream>>>(
              reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
              reinterpret_cast<const uint16_t*>(
                  index_cache.data_ptr<c10::BFloat16>()),
              tbl_ptr,
              reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
              pos_ptr,
              c_ptr,
              out.data_ptr<float>(),
              committed,
              index_cache.size(1),
              tc.size(1),
              ratio);
      return;
    }
    const dim3 grid(gx, static_cast<uint32_t>(num_q), 1u);
    w6m_indexer_score_paged_q1_3grid_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(qc.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const uint16_t*>(
            index_cache.data_ptr<c10::BFloat16>()),
        tbl_ptr,
        reinterpret_cast<const uint16_t*>(hc.data_ptr<c10::BFloat16>()),
        pos_ptr,
        c_ptr,
        out.data_ptr<float>(),
        committed,
        index_cache.size(1),
        tc.size(1),
        ratio);
  };
  if (tc.scalar_type() == torch::kInt32) {
    if (pc.scalar_type() == torch::kInt64)
      launch(tc.data_ptr<int32_t>(), pc.data_ptr<int64_t>());
    else
      launch(tc.data_ptr<int32_t>(), pc.data_ptr<int32_t>());
  } else {
    if (pc.scalar_type() == torch::kInt64)
      launch(tc.data_ptr<int64_t>(), pc.data_ptr<int64_t>());
    else
      launch(tc.data_ptr<int64_t>(), pc.data_ptr<int32_t>());
  }
  v13_check_musa_kernel_launch("v13_w6m_indexer_score_paged_cand_bf16");
  return out;
}

torch::Tensor v13_vit_bhsd_to_shd(const torch::Tensor& x_bhsd) {
  CHECK_EQ(x_bhsd.dim(), 4);
  const torch::Tensor xc = x_bhsd.contiguous();
  const int64_t B = xc.size(0);
  const int64_t H = xc.size(1);
  const int64_t S = xc.size(2);
  const int64_t D = xc.size(3);
  if ((D % 8) != 0 || xc.scalar_type() != torch::kBFloat16 ||
      (reinterpret_cast<uintptr_t>(xc.data_ptr()) % 16) != 0) {
    return xc.transpose(1, 2).reshape({B * S, H * D}).contiguous();
  }
  torch::DeviceGuard guard(xc.device());
  torch::Tensor out = torch::empty({B * S, H * D}, xc.options());
  if (B * S == 0) return out;
  const auto stream = v13_current_musa_stream(xc.device());
  w6m_vit_bhsd_to_shd_kernel<<<static_cast<uint32_t>(B * S), 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(xc.data_ptr()),
      reinterpret_cast<uint4*>(out.data_ptr()),
      static_cast<int32_t>(B),
      static_cast<int32_t>(H),
      static_cast<int32_t>(S),
      static_cast<int32_t>(D / 8));
  v13_check_musa_kernel_launch("v13_vit_bhsd_to_shd");
  return out;
}

namespace {

__global__ void __launch_bounds__(256)
    mk_u8_to_bf16_norm_lut_kernel(const uint8_t* __restrict__ src,
                                  uint16_t* __restrict__ dst,
                                  const uint16_t* __restrict__ lut,
                                  int64_t n_elems) {
  __shared__ uint16_t s_lut[256];
  s_lut[threadIdx.x] = lut[threadIdx.x];
  __syncthreads();
  const int64_t gid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  const int64_t n_vec = n_elems >> 4;
  const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src);
  uint4* __restrict__ dst_v = reinterpret_cast<uint4*>(dst);
  for (int64_t i = gid; i < n_vec; i += stride) {
    const uint4 in = __ldg(src_v + i);
    const uint32_t w0 = in.x;
    const uint32_t w1 = in.y;
    const uint32_t w2 = in.z;
    const uint32_t w3 = in.w;
    uint4 o0;
    uint4 o1;
    o0.x = static_cast<uint32_t>(s_lut[w0 & 0xFFu]) |
           (static_cast<uint32_t>(s_lut[(w0 >> 8) & 0xFFu]) << 16);
    o0.y = static_cast<uint32_t>(s_lut[(w0 >> 16) & 0xFFu]) |
           (static_cast<uint32_t>(s_lut[(w0 >> 24) & 0xFFu]) << 16);
    o0.z = static_cast<uint32_t>(s_lut[w1 & 0xFFu]) |
           (static_cast<uint32_t>(s_lut[(w1 >> 8) & 0xFFu]) << 16);
    o0.w = static_cast<uint32_t>(s_lut[(w1 >> 16) & 0xFFu]) |
           (static_cast<uint32_t>(s_lut[(w1 >> 24) & 0xFFu]) << 16);
    o1.x = static_cast<uint32_t>(s_lut[w2 & 0xFFu]) |
           (static_cast<uint32_t>(s_lut[(w2 >> 8) & 0xFFu]) << 16);
    o1.y = static_cast<uint32_t>(s_lut[(w2 >> 16) & 0xFFu]) |
           (static_cast<uint32_t>(s_lut[(w2 >> 24) & 0xFFu]) << 16);
    o1.z = static_cast<uint32_t>(s_lut[w3 & 0xFFu]) |
           (static_cast<uint32_t>(s_lut[(w3 >> 8) & 0xFFu]) << 16);
    o1.w = static_cast<uint32_t>(s_lut[(w3 >> 16) & 0xFFu]) |
           (static_cast<uint32_t>(s_lut[(w3 >> 24) & 0xFFu]) << 16);
    dst_v[i * 2] = o0;
    dst_v[i * 2 + 1] = o1;
  }
  const int64_t tail_base = n_vec << 4;
  for (int64_t idx = tail_base + gid; idx < n_elems; idx += stride) {
    dst[idx] = s_lut[src[idx]];
  }
}

}  // namespace

torch::Tensor v13_mk_u8_to_bf16_norm_lut(const torch::Tensor& u8_gpu) {
  CHECK(u8_gpu.defined() && u8_gpu.scalar_type() == torch::kUInt8);
  const torch::Tensor uc =
      u8_gpu.is_contiguous() ? u8_gpu : u8_gpu.contiguous();
  torch::DeviceGuard guard(uc.device());
  const int32_t dev_idx = static_cast<int32_t>(uc.device().index());
  // Intentionally immortal: MUSA driver teardown may precede atexit().
  static std::mutex* const s_lut_mu = new std::mutex();
  static std::unordered_map<int32_t, torch::Tensor>* const s_lut_map =
      new std::unordered_map<int32_t, torch::Tensor>();
  torch::Tensor lut;
  {
    std::lock_guard<std::mutex> lk(*s_lut_mu);
    torch::Tensor& entry = (*s_lut_map)[dev_idx];
    if (!entry.defined()) {
      torch::Tensor t = torch::arange(256, torch::kFloat32);
      t = ((t / 255.0) - 0.5) / 0.5;
      entry = t.to(torch::kBFloat16).contiguous().to(uc.device());
    }
    lut = entry;
  }
  torch::Tensor out =
      torch::empty(uc.sizes(), uc.options().dtype(torch::kBFloat16));
  const int64_t n_elems = uc.numel();
  if (n_elems == 0) {
    return out;
  }
  const auto stream = current_musa_stream(uc.device());
  const int64_t n_vec = n_elems >> 4;
  const uint32_t grid = static_cast<uint32_t>(std::max<int64_t>(
      1, std::min<int64_t>(240, (std::max<int64_t>(1, n_vec) + 255) / 256)));
  mk_u8_to_bf16_norm_lut_kernel<<<grid, 256, 0, stream>>>(
      uc.data_ptr<uint8_t>(),
      reinterpret_cast<uint16_t*>(out.data_ptr()),
      reinterpret_cast<const uint16_t*>(lut.data_ptr()),
      n_elems);
  check_musa_kernel_launch("v13_mk_u8_to_bf16_norm_lut");
  return out;
}

namespace {
__global__ void mk_vit_add_bias_rmsnorm_vec8_kernel(
    c10::BFloat16* __restrict__ x,
    const c10::BFloat16* __restrict__ bias,
    const float* __restrict__ w,
    c10::BFloat16* __restrict__ out,
    int64_t hidden,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t col8 = tid * 8;
  uint4 x_raw = *reinterpret_cast<const uint4*>(x + row * hidden + col8);
  const uint4 b_raw = *reinterpret_cast<const uint4*>(bias + col8);
  c10::BFloat16* xv = reinterpret_cast<c10::BFloat16*>(&x_raw);
  const c10::BFloat16* bv = reinterpret_cast<const c10::BFloat16*>(&b_raw);
  float vals[8];
  float sum_sq = 0.0f;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const c10::BFloat16 sum_bf16 =
        w5l_to_bf16(w5l_to_f32(xv[i]) + w5l_to_f32(bv[i]));
    xv[i] = sum_bf16;
    const float v = w5l_to_f32(sum_bf16);
    vals[i] = v;
    sum_sq += v * v;
  }
  *reinterpret_cast<uint4*>(x + row * hidden + col8) = x_raw;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  __shared__ float smem[8];
  if (lane == 0) {
    smem[warp] = sum_sq;
  }
  __syncthreads();
  if (warp == 0) {
    const int32_t nwarps = static_cast<int32_t>(blockDim.x >> 5);
    float s = (lane < nwarps) ? smem[lane] : 0.0f;
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, off);
    }
    if (lane == 0) {
      smem[0] = rsqrtf(s / w5l_to_f32(hidden) + eps);
    }
  }
  __syncthreads();
  const float inv = smem[0];
  const float4 w0 = *reinterpret_cast<const float4*>(w + col8);
  const float4 w1 = *reinterpret_cast<const float4*>(w + col8 + 4);
  uint4 o_raw;
  c10::BFloat16* ov = reinterpret_cast<c10::BFloat16*>(&o_raw);
  ov[0] = w5l_to_bf16(vals[0] * inv * w0.x);
  ov[1] = w5l_to_bf16(vals[1] * inv * w0.y);
  ov[2] = w5l_to_bf16(vals[2] * inv * w0.z);
  ov[3] = w5l_to_bf16(vals[3] * inv * w0.w);
  ov[4] = w5l_to_bf16(vals[4] * inv * w1.x);
  ov[5] = w5l_to_bf16(vals[5] * inv * w1.y);
  ov[6] = w5l_to_bf16(vals[6] * inv * w1.z);
  ov[7] = w5l_to_bf16(vals[7] * inv * w1.w);
  *reinterpret_cast<uint4*>(out + row * hidden + col8) = o_raw;
}

__global__ void mk_vit_add_res_rmsnorm_vec8_kernel(
    c10::BFloat16* __restrict__ x,
    const c10::BFloat16* __restrict__ add_in,
    const float* __restrict__ w,
    c10::BFloat16* __restrict__ out,
    int64_t hidden,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t col8 = tid * 8;
  uint4 x_raw = *reinterpret_cast<const uint4*>(x + row * hidden + col8);
  const uint4 a_raw =
      *reinterpret_cast<const uint4*>(add_in + row * hidden + col8);
  c10::BFloat16* xv = reinterpret_cast<c10::BFloat16*>(&x_raw);
  const c10::BFloat16* av = reinterpret_cast<const c10::BFloat16*>(&a_raw);
  float vals[8];
  float sum_sq = 0.0f;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const c10::BFloat16 sum_bf16 =
        w5l_to_bf16(w5l_to_f32(xv[i]) + w5l_to_f32(av[i]));
    xv[i] = sum_bf16;
    const float v = w5l_to_f32(sum_bf16);
    vals[i] = v;
    sum_sq += v * v;
  }
  *reinterpret_cast<uint4*>(x + row * hidden + col8) = x_raw;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  __shared__ float smem[8];
  if (lane == 0) {
    smem[warp] = sum_sq;
  }
  __syncthreads();
  if (warp == 0) {
    const int32_t nwarps = static_cast<int32_t>(blockDim.x >> 5);
    float s = (lane < nwarps) ? smem[lane] : 0.0f;
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, off);
    }
    if (lane == 0) {
      smem[0] = rsqrtf(s / w5l_to_f32(hidden) + eps);
    }
  }
  __syncthreads();
  const float inv = smem[0];
  const float4 w0 = *reinterpret_cast<const float4*>(w + col8);
  const float4 w1 = *reinterpret_cast<const float4*>(w + col8 + 4);
  uint4 o_raw;
  c10::BFloat16* ov = reinterpret_cast<c10::BFloat16*>(&o_raw);
  ov[0] = w5l_to_bf16(vals[0] * inv * w0.x);
  ov[1] = w5l_to_bf16(vals[1] * inv * w0.y);
  ov[2] = w5l_to_bf16(vals[2] * inv * w0.z);
  ov[3] = w5l_to_bf16(vals[3] * inv * w0.w);
  ov[4] = w5l_to_bf16(vals[4] * inv * w1.x);
  ov[5] = w5l_to_bf16(vals[5] * inv * w1.y);
  ov[6] = w5l_to_bf16(vals[6] * inv * w1.z);
  ov[7] = w5l_to_bf16(vals[7] * inv * w1.w);
  *reinterpret_cast<uint4*>(out + row * hidden + col8) = o_raw;
}
}  // namespace

torch::Tensor v13_vit_add_bias_rmsnorm_inplace(torch::Tensor& x,
                                               const torch::Tensor& bias_bf16,
                                               const torch::Tensor& weight_fp32,
                                               double eps) {
  CHECK(x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
  CHECK(bias_bf16.is_contiguous() &&
        bias_bf16.scalar_type() == torch::kBFloat16);
  CHECK(weight_fp32.is_contiguous() &&
        weight_fp32.scalar_type() == torch::kFloat32);
  const int64_t rows = x.size(0);
  const int64_t hidden = x.size(1);
  CHECK_EQ(bias_bf16.numel(), hidden);
  torch::DeviceGuard guard(x.device());
  torch::Tensor out = torch::empty_like(x);
  if (rows == 0) {
    return out;
  }
  if ((hidden % 256) == 0 && hidden <= 2048 &&
      (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(bias_bf16.data_ptr()) % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(weight_fp32.data_ptr()) % 16) == 0) {
    const int32_t threads = static_cast<int32_t>(hidden / 8);
    mk_vit_add_bias_rmsnorm_vec8_kernel<<<static_cast<uint32_t>(rows),
                                          static_cast<uint32_t>(threads),
                                          0,
                                          current_musa_stream(x.device())>>>(
        x.data_ptr<c10::BFloat16>(),
        bias_bf16.data_ptr<c10::BFloat16>(),
        weight_fp32.data_ptr<float>(),
        out.data_ptr<c10::BFloat16>(),
        hidden,
        w5l_to_f32(eps));
    check_musa_kernel_launch("v13_vit_add_bias_rmsnorm_inplace");
    return out;
  }
  x.add_(bias_bf16);
  return v13_vit_rmsnorm(x, weight_fp32, eps);
}

torch::Tensor v13_mk_vit_add_rmsnorm_inplace(torch::Tensor& x,
                                             const torch::Tensor& add_bf16,
                                             const torch::Tensor& weight_fp32,
                                             double eps) {
  CHECK(x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
  CHECK(add_bf16.is_contiguous() && add_bf16.scalar_type() == torch::kBFloat16);
  CHECK(weight_fp32.is_contiguous() &&
        weight_fp32.scalar_type() == torch::kFloat32);
  const int64_t rows = x.size(0);
  const int64_t hidden = x.size(1);
  CHECK_EQ(add_bf16.size(0), rows);
  CHECK_EQ(add_bf16.size(1), hidden);
  torch::DeviceGuard guard(x.device());
  torch::Tensor out = torch::empty_like(x);
  if (rows == 0) {
    return out;
  }
  if ((hidden % 256) == 0 && hidden <= 2048 &&
      (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(add_bf16.data_ptr()) % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(weight_fp32.data_ptr()) % 16) == 0) {
    const int32_t threads = static_cast<int32_t>(hidden / 8);
    mk_vit_add_res_rmsnorm_vec8_kernel<<<static_cast<uint32_t>(rows),
                                         static_cast<uint32_t>(threads),
                                         0,
                                         current_musa_stream(x.device())>>>(
        x.data_ptr<c10::BFloat16>(),
        add_bf16.data_ptr<c10::BFloat16>(),
        weight_fp32.data_ptr<float>(),
        out.data_ptr<c10::BFloat16>(),
        hidden,
        w5l_to_f32(eps));
    check_musa_kernel_launch("v13_mk_vit_add_rmsnorm_inplace");
    return out;
  }
  x.add_(add_bf16);
  return v13_vit_rmsnorm(x, weight_fp32, eps);
}

}  // namespace xllm::kernel::musa
