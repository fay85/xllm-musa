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
#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_fp8.h>
#include <torch_musa/csrc/core/MUSAException.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <cstdlib>
#include <cstring>

#include "core/kernels/musa/dit_adaln_fused.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kDim = 4096;
constexpr int32_t kThreads = 256;
constexpr int32_t kWarp = 32;
constexpr int32_t kNumWarps = kThreads / kWarp;  // 8
constexpr float kMaxFp8 = 448.0f;

typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
typedef float f32x8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int32_t off = kWarp / 2; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off, kWarp);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int32_t off = kWarp / 2; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, kWarp));
  }
  return v;
}

__device__ __forceinline__ void store_b64_slc_new(uint64_t* ptr,
                                                  uint64_t value) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
  asm volatile(
      "LSU.ST.B64 %1, %0, _, 8, 1, 1, inner_persist=4, outer_persist=2, "
      "chrnt=l2_l3, slc=new, persist=0, stride_add_first=0"
      :
      : "R"(ptr), "R"(value));
#else
  *ptr = value;
#endif
}

__device__ __forceinline__ void store_b128_slc_new(bf16x8_t* ptr,
                                                   bf16x8_t value) {
  union {
    bf16x8_t v;
    uint64_t u[2];
  } box;
  box.v = value;
  uint64_t* p = reinterpret_cast<uint64_t*>(ptr);
  store_b64_slc_new(p, box.u[0]);
  store_b64_slc_new(p + 1, box.u[1]);
}

__device__ __forceinline__ float f32x8_sum(f32x8_t v) {
  return (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
}

__device__ __forceinline__ float f32x8_sqsum(f32x8_t v) {
  f32x8_t s = v * v;
  return (s[0] + s[1]) + (s[2] + s[3]) + (s[4] + s[5]) + (s[6] + s[7]);
}

__device__ __forceinline__ float f32x8_absmax(f32x8_t v) {
  float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                  fmaxf(fabsf(v[2]), fabsf(v[3])));
  float b = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])),
                  fmaxf(fabsf(v[6]), fabsf(v[7])));
  return fmaxf(a, b);
}

__device__ __forceinline__ uint64_t pack_f32x8_fp8(f32x8_t v, float inv_s) {
  f32x8_t q = v * inv_s;
  const float4 left = make_float4(q[0], q[1], q[2], q[3]);
  const float4 right = make_float4(q[4], q[5], q[6], q[7]);
  const uint32_t lo = static_cast<uint32_t>(
      __musa_cvt_float4_to_fp8x4(left, __MT_SATFINITE, __MT_E4M3));
  const uint32_t hi = static_cast<uint32_t>(
      __musa_cvt_float4_to_fp8x4(right, __MT_SATFINITE, __MT_E4M3));
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

// 256 threads/row, each thread processes 2 x 8 = 16 BF16 elements (2x 128-bit).
template <bool HasResidual, bool OutFp8, bool ExactRsqrt = false>
__global__ void dit_adaln_fused_kernel(
    __mt_bfloat16* __restrict__ hidden_inout,
    const __mt_bfloat16* __restrict__ proj,
    const __mt_bfloat16* __restrict__ gate,
    const __mt_bfloat16* __restrict__ scale,
    __mt_bfloat16* __restrict__ out_bf16,
    uint64_t* __restrict__ out_fp8,
    float* __restrict__ out_scales,
    int64_t seq_len,
    int64_t gate_batch_stride,
    int64_t gate_seq_stride,
    int64_t scale_batch_stride,
    int64_t scale_seq_stride,
    float eps) {
  const int64_t s = static_cast<int64_t>(blockIdx.x);
  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int64_t row = b * seq_len + s;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t idx0 = tid;
  const int32_t idx1 = tid + kThreads;

  bf16x8_t* hidden_row = reinterpret_cast<bf16x8_t*>(hidden_inout + row * kDim);
  f32x8_t f0 = __builtin_convertvector(hidden_row[idx0], f32x8_t);
  f32x8_t f1 = __builtin_convertvector(hidden_row[idx1], f32x8_t);

  if constexpr (HasResidual) {
    const bf16x8_t* proj_row =
        reinterpret_cast<const bf16x8_t*>(proj + row * kDim);
    const bf16x8_t* gate_row = reinterpret_cast<const bf16x8_t*>(
        gate + b * gate_batch_stride + s * gate_seq_stride);
    const f32x8_t p0 = __builtin_convertvector(proj_row[idx0], f32x8_t);
    const f32x8_t p1 = __builtin_convertvector(proj_row[idx1], f32x8_t);
    const f32x8_t g0 = __builtin_convertvector(gate_row[idx0], f32x8_t);
    const f32x8_t g1 = __builtin_convertvector(gate_row[idx1], f32x8_t);
    f0 = f0 + g0 * p0;
    f1 = f1 + g1 * p1;
    store_b128_slc_new(&hidden_row[idx0], __builtin_convertvector(f0, bf16x8_t));
    store_b128_slc_new(&hidden_row[idx1], __builtin_convertvector(f1, bf16x8_t));
  }

  // Hybrid adaptive variance: 1-pass in normal regime (var >= 1e-3 * e2 -> >=14b exact
  // mantissa), with block-uniform exact 2-pass register fallback on large-DC cancellation.
  __shared__ float smem_red[kNumWarps];
  __shared__ float smem_sq[kNumWarps];
  __shared__ float s_scalar;
  __shared__ float s_inv_std;
  __shared__ int32_t s_needs_two_pass;

  float sum = warp_sum(f32x8_sum(f0) + f32x8_sum(f1));
  float sq = warp_sum(f32x8_sqsum(f0) + f32x8_sqsum(f1));
  if (lane == 0) {
    smem_red[warp] = sum;
    smem_sq[warp] = sq;
  }
  __syncthreads();
  if (warp == 0) {
    float ts = warp_sum((lane < kNumWarps) ? smem_red[lane] : 0.0f);
    float tq = warp_sum((lane < kNumWarps) ? smem_sq[lane] : 0.0f);
    if (lane == 0) {
      constexpr float kInvDim = 1.0f / static_cast<float>(kDim);
      const float m = ts * kInvDim;
      const float e2 = tq * kInvDim;
      const float var = e2 - m * m;
      s_scalar = m;
      if (var < 1.0e-3f * e2) {
        s_needs_two_pass = 1;
      } else {
        s_needs_two_pass = 0;
        if constexpr (ExactRsqrt) {
          s_inv_std = 1.0f / sqrtf(fmaxf(var, 0.0f) + eps);
        } else {
          s_inv_std = rsqrtf(fmaxf(var, 0.0f) + eps);
        }
      }
    }
  }
  __syncthreads();
  const float mean = s_scalar;
  f0 = f0 - mean;
  f1 = f1 - mean;

  if (__builtin_expect(s_needs_two_pass != 0, 0)) {
    float csq = warp_sum(f32x8_sqsum(f0) + f32x8_sqsum(f1));
    if (lane == 0) {
      smem_sq[warp] = csq;
    }
    __syncthreads();
    if (warp == 0) {
      float tq = warp_sum((lane < kNumWarps) ? smem_sq[lane] : 0.0f);
      if (lane == 0) {
        constexpr float kInvDim = 1.0f / static_cast<float>(kDim);
        if constexpr (ExactRsqrt) {
          s_inv_std = 1.0f / sqrtf(tq * kInvDim + eps);
        } else {
          s_inv_std = rsqrtf(tq * kInvDim + eps);
        }
      }
    }
    __syncthreads();
  }
  const float inv_std = s_inv_std;

  const bf16x8_t* scale_row = reinterpret_cast<const bf16x8_t*>(
      scale + b * scale_batch_stride + s * scale_seq_stride);
  const f32x8_t sc0 = __builtin_convertvector(scale_row[idx0], f32x8_t);
  const f32x8_t sc1 = __builtin_convertvector(scale_row[idx1], f32x8_t);

  f0 = f0 * inv_std * (1.0f + sc0);
  f1 = f1 * inv_std * (1.0f + sc1);

  if constexpr (!OutFp8) {
    bf16x8_t* out_row = reinterpret_cast<bf16x8_t*>(out_bf16 + row * kDim);
    store_b128_slc_new(&out_row[idx0], __builtin_convertvector(f0, bf16x8_t));
    store_b128_slc_new(&out_row[idx1], __builtin_convertvector(f1, bf16x8_t));
  } else {
    float peak = fmaxf(f32x8_absmax(f0), f32x8_absmax(f1));
    peak = warp_max(peak);
    if (lane == 0) {
      smem_red[warp] = peak;
    }
    __syncthreads();
    if (warp == 0) {
      float t = (lane < kNumWarps) ? smem_red[lane] : 0.0f;
      t = warp_max(t);
      if (lane == 0) {
        const float row_scale = fmaxf(t / kMaxFp8, 1.0e-12f);
        out_scales[row] = row_scale;
        s_scalar = __frcp_rn(row_scale);
      }
    }
    __syncthreads();
    const float inv_scale = s_scalar;
    uint64_t* out_row = out_fp8 + row * 512;
    store_b64_slc_new(&out_row[idx0], pack_f32x8_fp8(f0, inv_scale));
    store_b64_slc_new(&out_row[idx1], pack_f32x8_fp8(f1, inv_scale));
  }
}


// 128 threads/row (4 warps, 4x bf16x8/thread) specialized AdaLN kernel for
// BF16 (OutFp8=false) and FP8 (OutFp8=true): hoists scale loads and cuts
// barrier & warp overhead (1.29-1.46x on MP31, >1500 GB/s effective BW,
// exact adaptive 2-pass variance preserved).
template <bool HasResidual, bool OutFp8, bool ExactRsqrt = false>
__global__ void dit_adaln_fused_t128_kernel(
    __mt_bfloat16* __restrict__ hidden_inout,
    const __mt_bfloat16* __restrict__ proj,
    const __mt_bfloat16* __restrict__ gate,
    const __mt_bfloat16* __restrict__ scale,
    __mt_bfloat16* __restrict__ out_bf16,
    uint64_t* __restrict__ out_fp8,
    float* __restrict__ out_scales,
    int64_t seq_len,
    int64_t gate_batch_stride,
    int64_t gate_seq_stride,
    int64_t scale_batch_stride,
    int64_t scale_seq_stride,
    float eps) {
  constexpr int32_t kT = 128;
  constexpr int32_t kW = kT / kWarp;  // 4
  constexpr int32_t kG = 512 / kT;    // 4
  const int64_t s = static_cast<int64_t>(blockIdx.x);
  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int64_t row = b * seq_len + s;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  bf16x8_t* hidden_row = reinterpret_cast<bf16x8_t*>(hidden_inout + row * kDim);
  const bf16x8_t* scale_row = reinterpret_cast<const bf16x8_t*>(
      scale + b * scale_batch_stride + s * scale_seq_stride);

  f32x8_t sc[kG];
#pragma unroll
  for (int32_t k = 0; k < kG; ++k) {
    sc[k] = 1.0f + __builtin_convertvector(scale_row[k * kT + tid], f32x8_t);
  }

  f32x8_t f[kG];
  float sum = 0.0f;
  float sq = 0.0f;
  if constexpr (HasResidual) {
    const bf16x8_t* proj_row =
        reinterpret_cast<const bf16x8_t*>(proj + row * kDim);
    const bf16x8_t* gate_row = reinterpret_cast<const bf16x8_t*>(
        gate + b * gate_batch_stride + s * gate_seq_stride);
#pragma unroll
    for (int32_t k = 0; k < kG; ++k) {
      const int32_t idx = k * kT + tid;
      const f32x8_t h = __builtin_convertvector(hidden_row[idx], f32x8_t);
      const f32x8_t p = __builtin_convertvector(proj_row[idx], f32x8_t);
      const f32x8_t g = __builtin_convertvector(gate_row[idx], f32x8_t);
      f[k] = h + g * p;
      store_b128_slc_new(&hidden_row[idx],
                         __builtin_convertvector(f[k], bf16x8_t));
      sum += f32x8_sum(f[k]);
      sq += f32x8_sqsum(f[k]);
    }
  } else {
#pragma unroll
    for (int32_t k = 0; k < kG; ++k) {
      const int32_t idx = k * kT + tid;
      f[k] = __builtin_convertvector(hidden_row[idx], f32x8_t);
      sum += f32x8_sum(f[k]);
      sq += f32x8_sqsum(f[k]);
    }
  }

  __shared__ float smem_red[kW];
  __shared__ float smem_sq[kW];
  __shared__ float s_scalar;
  __shared__ float s_inv_std;
  __shared__ int32_t s_needs_two_pass;

  sum = warp_sum(sum);
  sq = warp_sum(sq);
  if (lane == 0) {
    smem_red[warp] = sum;
    smem_sq[warp] = sq;
  }
  __syncthreads();
  if (warp == 0) {
    float ts = warp_sum((lane < kW) ? smem_red[lane] : 0.0f);
    float tq = warp_sum((lane < kW) ? smem_sq[lane] : 0.0f);
    if (lane == 0) {
      constexpr float kInvDim = 1.0f / static_cast<float>(kDim);
      const float m = ts * kInvDim;
      const float e2 = tq * kInvDim;
      const float var = e2 - m * m;
      s_scalar = m;
      if (var < 1.0e-3f * e2) {
        s_needs_two_pass = 1;
      } else {
        s_needs_two_pass = 0;
        if constexpr (ExactRsqrt) {
          s_inv_std = 1.0f / sqrtf(fmaxf(var, 0.0f) + eps);
        } else {
          s_inv_std = rsqrtf(fmaxf(var, 0.0f) + eps);
        }
      }
    }
  }
  __syncthreads();
  const float mean = s_scalar;
#pragma unroll
  for (int32_t k = 0; k < kG; ++k) {
    f[k] = f[k] - mean;
  }

  if (__builtin_expect(s_needs_two_pass != 0, 0)) {
    float csq = 0.0f;
#pragma unroll
    for (int32_t k = 0; k < kG; ++k) {
      csq += f32x8_sqsum(f[k]);
    }
    csq = warp_sum(csq);
    if (lane == 0) {
      smem_sq[warp] = csq;
    }
    __syncthreads();
    if (warp == 0) {
      float tq = warp_sum((lane < kW) ? smem_sq[lane] : 0.0f);
      if (lane == 0) {
        constexpr float kInvDim = 1.0f / static_cast<float>(kDim);
        if constexpr (ExactRsqrt) {
          s_inv_std = 1.0f / sqrtf(tq * kInvDim + eps);
        } else {
          s_inv_std = rsqrtf(tq * kInvDim + eps);
        }
      }
    }
    __syncthreads();
  }
  const float inv_std = s_inv_std;

  if constexpr (!OutFp8) {
    bf16x8_t* out_row = reinterpret_cast<bf16x8_t*>(out_bf16 + row * kDim);
#pragma unroll
    for (int32_t k = 0; k < kG; ++k) {
      const f32x8_t y = f[k] * inv_std * sc[k];
      store_b128_slc_new(&out_row[k * kT + tid],
                         __builtin_convertvector(y, bf16x8_t));
    }
  } else {
    float peak = 0.0f;
#pragma unroll
    for (int32_t k = 0; k < kG; ++k) {
      f[k] = f[k] * inv_std * sc[k];
      peak = fmaxf(peak, f32x8_absmax(f[k]));
    }
    peak = warp_max(peak);
    if (lane == 0) {
      smem_red[warp] = peak;
    }
    __syncthreads();
    if (warp == 0) {
      float t = warp_max((lane < kW) ? smem_red[lane] : 0.0f);
      if (lane == 0) {
        const float row_scale = fmaxf(t / kMaxFp8, 1.0e-12f);
        out_scales[row] = row_scale;
        s_scalar = __frcp_rn(row_scale);
      }
    }
    __syncthreads();
    const float inv_scale = s_scalar;
    uint64_t* out_row = out_fp8 + row * 512;
#pragma unroll
    for (int32_t k = 0; k < kG; ++k) {
      store_b64_slc_new(&out_row[k * kT + tid], pack_f32x8_fp8(f[k], inv_scale));
    }
  }
}

__global__ void dit_bhsd_to_fp8_per_row_kernel(
    const __mt_bfloat16* __restrict__ src,
    uint64_t* __restrict__ out_fp8,
    float* __restrict__ out_scales,
    int64_t seq_len,
    int64_t batch_stride,
    int64_t head_stride,
    int64_t seq_stride) {
  constexpr int32_t kT = 64;
  constexpr int32_t kW = kT / kWarp;  // 2
  constexpr int32_t kG = 512 / kT;    // 8
  const int64_t s = static_cast<int64_t>(blockIdx.x);
  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int64_t row = b * seq_len + s;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const __mt_bfloat16* bs_ptr = src + b * batch_stride + s * seq_stride;
  f32x8_t f[kG];
  float peak = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < kG; ++k) {
    const int32_t idx = k * kT + tid;
    const int32_t h = idx >> 4;
    const int32_t d = (idx & 15) << 3;
    f[k] = __builtin_convertvector(
        *reinterpret_cast<const bf16x8_t*>(
            bs_ptr + static_cast<int64_t>(h) * head_stride + d),
        f32x8_t);
    peak = fmaxf(peak, f32x8_absmax(f[k]));
  }

  __shared__ float smem[kW];
  __shared__ float s_inv_scale;
  peak = warp_max(peak);
  if (lane == 0) {
    smem[warp] = peak;
  }
  __syncthreads();
  if (warp == 0) {
    float t = (lane < kW) ? smem[lane] : 0.0f;
    t = warp_max(t);
    if (lane == 0) {
      const float row_scale = fmaxf(t / kMaxFp8, 1.0e-12f);
      out_scales[row] = row_scale;
      s_inv_scale = __frcp_rn(row_scale);
    }
  }
  __syncthreads();
  const float inv_scale = s_inv_scale;
  uint64_t* out_row = out_fp8 + row * 512;
#pragma unroll
  for (int32_t k = 0; k < kG; ++k) {
    store_b64_slc_new(&out_row[k * kT + tid], pack_f32x8_fp8(f[k], inv_scale));
  }
}

__global__ void dit_bhsd_to_bshd_bf16_kernel(
    const __mt_bfloat16* __restrict__ src,
    __mt_bfloat16* __restrict__ dst,
    int64_t seq_len,
    int64_t out_dim,
    int64_t batch_stride,
    int64_t head_stride,
    int64_t seq_stride) {
  const int64_t s = static_cast<int64_t>(blockIdx.x);
  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int64_t row = b * seq_len + s;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t h = tid >> 4;
  const int32_t d = (tid & 15) << 3;
  const int4 raw = *reinterpret_cast<const int4*>(
      src + b * batch_stride + static_cast<int64_t>(h) * head_stride +
      s * seq_stride + d);
  reinterpret_cast<int4*>(dst + row * out_dim)[tid] = raw;
}

inline void resolve_mod_strides(const torch::Tensor& mod,
                                int64_t batch,
                                int64_t seq_len,
                                int64_t& batch_stride,
                                int64_t& seq_stride) {
  CHECK_EQ(mod.dim(), 3);
  CHECK_EQ(mod.size(2), kDim);
  CHECK(mod.scalar_type() == torch::kBFloat16 && mod.is_contiguous());
  CHECK(mod.size(0) == 1 || mod.size(0) == batch);
  CHECK(mod.size(1) == 1 || mod.size(1) == seq_len);
  seq_stride = (mod.size(1) == 1) ? 0 : kDim;
  batch_stride = (mod.size(0) == 1) ? 0 : mod.size(1) * kDim;
}


__global__ void dit_bhsd_pair_to_fp8_per_row_kernel(
    const __mt_bfloat16* __restrict__ src0,
    const __mt_bfloat16* __restrict__ src1,
    uint64_t* __restrict__ out_fp8,
    float* __restrict__ out_scales,
    int64_t seq_len,
    int64_t head_stride0,
    int64_t seq_stride0,
    int64_t head_stride1,
    int64_t seq_stride1) {
  constexpr int32_t kT = 64;
  constexpr int32_t kW = kT / kWarp;  // 2
  constexpr int32_t kG = 512 / kT;    // 8
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const bool is_second = row >= seq_len;
  const int64_t s = is_second ? (row - seq_len) : row;
  const __mt_bfloat16* base = is_second ? src1 : src0;
  const int64_t h_stride = is_second ? head_stride1 : head_stride0;
  const int64_t s_stride = is_second ? seq_stride1 : seq_stride0;

  const __mt_bfloat16* bs_ptr = base + s * s_stride;
  f32x8_t f[kG];
  float peak = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < kG; ++k) {
    const int32_t idx = k * kT + tid;
    const int32_t h = idx >> 4;
    const int32_t d = (idx & 15) << 3;
    f[k] = __builtin_convertvector(
        *reinterpret_cast<const bf16x8_t*>(
            bs_ptr + static_cast<int64_t>(h) * h_stride + d),
        f32x8_t);
    peak = fmaxf(peak, f32x8_absmax(f[k]));
  }

  __shared__ float smem[kW];
  __shared__ float s_inv_scale;
  peak = warp_max(peak);
  if (lane == 0) {
    smem[warp] = peak;
  }
  __syncthreads();
  if (warp == 0) {
    float t = (lane < kW) ? smem[lane] : 0.0f;
    t = warp_max(t);
    if (lane == 0) {
      const float row_scale = fmaxf(t / kMaxFp8, 1.0e-12f);
      out_scales[row] = row_scale;
      s_inv_scale = __frcp_rn(row_scale);
    }
  }
  __syncthreads();
  const float inv_scale = s_inv_scale;
  uint64_t* out_row = out_fp8 + row * 512;
#pragma unroll
  for (int32_t k = 0; k < kG; ++k) {
    store_b64_slc_new(&out_row[k * kT + tid], pack_f32x8_fp8(f[k], inv_scale));
  }
}

__global__ void dit_bhsd_pair_to_bshd_bf16_kernel(
    const __mt_bfloat16* __restrict__ src0,
    const __mt_bfloat16* __restrict__ src1,
    __mt_bfloat16* __restrict__ dst,
    int64_t seq_len,
    int64_t out_dim,
    int64_t head_stride0,
    int64_t seq_stride0,
    int64_t head_stride1,
    int64_t seq_stride1) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const bool is_second = row >= seq_len;
  const int64_t s = is_second ? (row - seq_len) : row;
  const __mt_bfloat16* base = is_second ? src1 : src0;
  const int64_t h_stride = is_second ? head_stride1 : head_stride0;
  const int64_t s_stride = is_second ? seq_stride1 : seq_stride0;
  const int32_t h = tid >> 4;
  const int32_t d = (tid & 15) << 3;
  const int4 raw = *reinterpret_cast<const int4*>(
      base + static_cast<int64_t>(h) * h_stride + s * s_stride + d);
  reinterpret_cast<int4*>(dst + row * out_dim)[tid] = raw;
}

template <int ExpMode>
__device__ __forceinline__ float silu_mul_bf16(float g, float u) {
  const float cg = fmaxf(g, -88.0f);
  if constexpr (ExpMode == 0) {
    return (cg * __frcp_rn(1.0f + __expf(-cg))) * u;
  } else if constexpr (ExpMode == 1) {
    return (cg / (1.0f + expf(-cg))) * u;
  } else if constexpr (ExpMode == 2) {
    return (cg / (1.0f + exp2f(-cg * 1.4426950408889634f))) * u;
  } else {
    return (cg * __frcp_rn(1.0f + expf(-cg))) * u;
  }
}

template <int ExpMode>
__device__ __forceinline__ bf16x8_t swiglu_vec8_bf16(bf16x8_t gv, bf16x8_t uv) {
  const f32x8_t g = __builtin_convertvector(gv, f32x8_t);
  const f32x8_t u = __builtin_convertvector(uv, f32x8_t);
  f32x8_t r;
  r[0] = silu_mul_bf16<ExpMode>(g[0], u[0]);
  r[1] = silu_mul_bf16<ExpMode>(g[1], u[1]);
  r[2] = silu_mul_bf16<ExpMode>(g[2], u[2]);
  r[3] = silu_mul_bf16<ExpMode>(g[3], u[3]);
  r[4] = silu_mul_bf16<ExpMode>(g[4], u[4]);
  r[5] = silu_mul_bf16<ExpMode>(g[5], u[5]);
  r[6] = silu_mul_bf16<ExpMode>(g[6], u[6]);
  r[7] = silu_mul_bf16<ExpMode>(g[7], u[7]);
  return __builtin_convertvector(r, bf16x8_t);
}

template <int ExpMode>
__global__ void dit_swiglu_bf16_vec8_kernel(
    const __mt_bfloat16* __restrict__ input,
    __mt_bfloat16* __restrict__ output,
    int64_t width_vec) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const bf16x8_t* src_g =
      reinterpret_cast<const bf16x8_t*>(input) + row * (width_vec * 2);
  const bf16x8_t* src_u = src_g + width_vec;
  bf16x8_t* dst = reinterpret_cast<bf16x8_t*>(output) + row * width_vec;
  for (int64_t i = static_cast<int64_t>(threadIdx.x); i < width_vec;
       i += static_cast<int64_t>(blockDim.x)) {
    store_b128_slc_new(&dst[i], swiglu_vec8_bf16<ExpMode>(src_g[i], src_u[i]));
  }
}

__global__ void dit_cfg_euler_update_bf16_vec8_kernel(
    const __mt_bfloat16* __restrict__ sample,
    const __mt_bfloat16* __restrict__ pos_noise,
    const __mt_bfloat16* __restrict__ neg_noise,
    const float* __restrict__ delta_sigma_ptr,
    __mt_bfloat16* __restrict__ out,
    int64_t numel_vec,
    float cfg_scale) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
      static_cast<int64_t>(threadIdx.x);
  if (idx >= numel_vec) {
    return;
  }
  const float dt = *delta_sigma_ptr;
  const f32x8_t s = __builtin_convertvector(
      reinterpret_cast<const bf16x8_t*>(sample)[idx], f32x8_t);
  const f32x8_t p = __builtin_convertvector(
      reinterpret_cast<const bf16x8_t*>(pos_noise)[idx], f32x8_t);
  const f32x8_t n = __builtin_convertvector(
      reinterpret_cast<const bf16x8_t*>(neg_noise)[idx], f32x8_t);
  // Match combine_cfg_noise BF16 rounding, then FP32 Euler update -> BF16.
  const bf16x8_t comb_bf16 =
      __builtin_convertvector(n + cfg_scale * (p - n), bf16x8_t);
  const f32x8_t comb = __builtin_convertvector(comb_bf16, f32x8_t);
  const bf16x8_t next_bf16 = __builtin_convertvector(s + dt * comb, bf16x8_t);
  store_b128_slc_new(&reinterpret_cast<bf16x8_t*>(out)[idx], next_bf16);
}

__global__ void dit_cfg_euler_update_bf16_scalar_kernel(
    const __mt_bfloat16* __restrict__ sample,
    const __mt_bfloat16* __restrict__ pos_noise,
    const __mt_bfloat16* __restrict__ neg_noise,
    const float* __restrict__ delta_sigma_ptr,
    __mt_bfloat16* __restrict__ out,
    int64_t numel,
    float cfg_scale) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
      static_cast<int64_t>(threadIdx.x);
  if (idx >= numel) {
    return;
  }
  const float dt = *delta_sigma_ptr;
  const float s = __bfloat162float(sample[idx]);
  const float p = __bfloat162float(pos_noise[idx]);
  const float n = __bfloat162float(neg_noise[idx]);
  const float comb =
      __bfloat162float(__float2bfloat16_rn(n + cfg_scale * (p - n)));
  out[idx] = __float2bfloat16_rn(s + dt * comb);
}


__global__ void dit_euler_update_bf16_vec8_kernel(
    const __mt_bfloat16* __restrict__ sample_ptr,
    const __mt_bfloat16* __restrict__ noise_ptr,
    const float* __restrict__ delta_sigma,
    __mt_bfloat16* __restrict__ out_ptr,
    int64_t numel_vec) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel_vec) {
    return;
  }
  const bf16x8_t* sample = reinterpret_cast<const bf16x8_t*>(sample_ptr);
  const bf16x8_t* noise = reinterpret_cast<const bf16x8_t*>(noise_ptr);
  bf16x8_t* out = reinterpret_cast<bf16x8_t*>(out_ptr);
  const float dt = delta_sigma[0];
  const f32x8_t s = __builtin_convertvector(sample[idx], f32x8_t);
  const f32x8_t n = __builtin_convertvector(noise[idx], f32x8_t);
  const f32x8_t res = s + n * dt;
  store_b128_slc_new(&out[idx], __builtin_convertvector(res, bf16x8_t));
}

__global__ void dit_euler_update_bf16_scalar_kernel(
    const __mt_bfloat16* __restrict__ sample,
    const __mt_bfloat16* __restrict__ noise,
    const float* __restrict__ delta_sigma,
    __mt_bfloat16* __restrict__ out,
    int64_t numel) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) {
    return;
  }
  const float dt = delta_sigma[0];
  out[idx] = __float2bfloat16_rn(__bfloat162float(sample[idx]) +
                                 dt * __bfloat162float(noise[idx]));
}


__global__ void dit_taylor_record_update_f32_vec8_kernel(
    const __mt_bfloat16* __restrict__ joint_ptr,
    float* __restrict__ d0_ptr,
    float* __restrict__ d1_ptr,
    float* __restrict__ d2_ptr,
    int64_t numel_vec,
    int32_t state_stage,
    float inv_du1,
    float inv_du2) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel_vec) {
    return;
  }
  const bf16x8_t* joint = reinterpret_cast<const bf16x8_t*>(joint_ptr);
  f32x8_t* d0 = reinterpret_cast<f32x8_t*>(d0_ptr);
  f32x8_t* d1 = reinterpret_cast<f32x8_t*>(d1_ptr);
  f32x8_t* d2 = reinterpret_cast<f32x8_t*>(d2_ptr);
  const f32x8_t val = __builtin_convertvector(joint[idx], f32x8_t);
  const f32x8_t zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (state_stage == 0) {
    d0[idx] = val;
    if (d1 != nullptr) d1[idx] = zero;
    if (d2 != nullptr) d2[idx] = zero;
  } else if (state_stage == 1) {
    const f32x8_t old0 = d0[idx];
    const f32x8_t new1 = (val - old0) * inv_du1;
    d0[idx] = val;
    if (d1 != nullptr) d1[idx] = new1;
    if (d2 != nullptr) d2[idx] = zero;
  } else {
    const f32x8_t old0 = d0[idx];
    const f32x8_t old1 = d1[idx];
    const f32x8_t new1 = (val - old0) * inv_du1;
    const f32x8_t new2 = (new1 - old1) * inv_du2;
    d0[idx] = val;
    d1[idx] = new1;
    if (d2 != nullptr) d2[idx] = new2;
  }
}

__global__ void dit_taylor_predict_adaln_bf16_kernel(
    const float* __restrict__ d0_ptr,
    const float* __restrict__ d1_ptr,
    const float* __restrict__ d2_ptr,
    const float* __restrict__ coeffs_f32,
    const __mt_bfloat16* __restrict__ scale,
    __mt_bfloat16* __restrict__ out_bf16,
    int64_t seq_len,
    int64_t scale_batch_stride,
    int64_t scale_seq_stride,
    float eps) {
  const int64_t s = static_cast<int64_t>(blockIdx.x);
  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int64_t row = b * seq_len + s;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t idx0 = tid;
  const int32_t idx1 = tid + kThreads;

  const float c1 = coeffs_f32[0];
  const float c2 = coeffs_f32[1];
  const f32x8_t* d0_row = reinterpret_cast<const f32x8_t*>(d0_ptr + row * kDim);
  f32x8_t f0 = d0_row[idx0];
  f32x8_t f1 = d0_row[idx1];
  if (c1 != 0.0f && d1_ptr != nullptr) {
    const f32x8_t* d1_row =
        reinterpret_cast<const f32x8_t*>(d1_ptr + row * kDim);
    f0 = f0 + c1 * d1_row[idx0];
    f1 = f1 + c1 * d1_row[idx1];
  }
  if (c2 != 0.0f && d2_ptr != nullptr) {
    const f32x8_t* d2_row =
        reinterpret_cast<const f32x8_t*>(d2_ptr + row * kDim);
    f0 = f0 + c2 * d2_row[idx0];
    f1 = f1 + c2 * d2_row[idx1];
  }

  constexpr bool ExactRsqrt = false;
  __shared__ float smem_red[kNumWarps];
  __shared__ float smem_sq[kNumWarps];
  __shared__ float s_scalar;
  __shared__ float s_inv_std;
  __shared__ int32_t s_needs_two_pass;

  float sum = warp_sum(f32x8_sum(f0) + f32x8_sum(f1));
  float sq = warp_sum(f32x8_sqsum(f0) + f32x8_sqsum(f1));
  if (lane == 0) {
    smem_red[warp] = sum;
    smem_sq[warp] = sq;
  }
  __syncthreads();
  if (warp == 0) {
    float ts = warp_sum((lane < kNumWarps) ? smem_red[lane] : 0.0f);
    float tq = warp_sum((lane < kNumWarps) ? smem_sq[lane] : 0.0f);
    if (lane == 0) {
      constexpr float kInvDim = 1.0f / static_cast<float>(kDim);
      const float m = ts * kInvDim;
      const float e2 = tq * kInvDim;
      const float var = e2 - m * m;
      s_scalar = m;
      if (var < 1.0e-3f * e2) {
        s_needs_two_pass = 1;
      } else {
        s_needs_two_pass = 0;
        if constexpr (ExactRsqrt) {
          s_inv_std = 1.0f / sqrtf(fmaxf(var, 0.0f) + eps);
        } else {
          s_inv_std = rsqrtf(fmaxf(var, 0.0f) + eps);
        }
      }
    }
  }
  __syncthreads();
  const float mean = s_scalar;
  f0 = f0 - mean;
  f1 = f1 - mean;

  if (__builtin_expect(s_needs_two_pass != 0, 0)) {
    float csq = warp_sum(f32x8_sqsum(f0) + f32x8_sqsum(f1));
    if (lane == 0) {
      smem_sq[warp] = csq;
    }
    __syncthreads();
    if (warp == 0) {
      float tq = warp_sum((lane < kNumWarps) ? smem_sq[lane] : 0.0f);
      if (lane == 0) {
        constexpr float kInvDim = 1.0f / static_cast<float>(kDim);
        if constexpr (ExactRsqrt) {
          s_inv_std = 1.0f / sqrtf(tq * kInvDim + eps);
        } else {
          s_inv_std = rsqrtf(tq * kInvDim + eps);
        }
      }
    }
    __syncthreads();
  }
  const float inv_std = s_inv_std;

  const bf16x8_t* scale_row = reinterpret_cast<const bf16x8_t*>(
      scale + b * scale_batch_stride + s * scale_seq_stride);
  const f32x8_t sc0 = __builtin_convertvector(scale_row[idx0], f32x8_t);
  const f32x8_t sc1 = __builtin_convertvector(scale_row[idx1], f32x8_t);

  f0 = f0 * inv_std * (1.0f + sc0);
  f1 = f1 * inv_std * (1.0f + sc1);

  bf16x8_t* out_row = reinterpret_cast<bf16x8_t*>(out_bf16 + row * kDim);
  store_b128_slc_new(&out_row[idx0], __builtin_convertvector(f0, bf16x8_t));
  store_b128_slc_new(&out_row[idx1], __builtin_convertvector(f1, bf16x8_t));
}


__global__ void dit_taylor_record_diff_update_f32_vec8_kernel(
    const __mt_bfloat16* __restrict__ hi_bf16,
    const __mt_bfloat16* __restrict__ lo_bf16,
    float* __restrict__ d0,
    float* __restrict__ d1,
    float* __restrict__ d2,
    int64_t numel_vec,
    int32_t stage,
    float inv_du1,
    float inv_du2) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel_vec) {
    return;
  }
  const bf16x8_t hv = reinterpret_cast<const bf16x8_t*>(hi_bf16)[idx];
  const bf16x8_t lv = reinterpret_cast<const bf16x8_t*>(lo_bf16)[idx];
  const f32x8_t new_d0 =
      __builtin_convertvector(hv, f32x8_t) - __builtin_convertvector(lv, f32x8_t);
  f32x8_t* d0_v = reinterpret_cast<f32x8_t*>(d0);
  if (stage == 0) {
    d0_v[idx] = new_d0;
    return;
  }
  const f32x8_t old_d0 = d0_v[idx];
  const f32x8_t new_d1 = (new_d0 - old_d0) * inv_du1;
  d0_v[idx] = new_d0;
  f32x8_t* d1_v = reinterpret_cast<f32x8_t*>(d1);
  if (stage == 1) {
    if (d1_v != nullptr) {
      d1_v[idx] = new_d1;
    }
    return;
  }
  if (d1_v != nullptr) {
    const f32x8_t old_d1 = d1_v[idx];
    d1_v[idx] = new_d1;
    f32x8_t* d2_v = reinterpret_cast<f32x8_t*>(d2);
    if (d2_v != nullptr) {
      d2_v[idx] = (new_d1 - old_d1) * inv_du2;
    }
  }
}

__global__ void dit_taylor_add_adaln_bf16_kernel(
    __mt_bfloat16* __restrict__ hidden_inout,
    const float* __restrict__ d0_ptr,
    const float* __restrict__ d1_ptr,
    const float* __restrict__ d2_ptr,
    const float* __restrict__ coeffs_f32,
    const __mt_bfloat16* __restrict__ scale,
    __mt_bfloat16* __restrict__ out_bf16,
    int64_t seq_len,
    int64_t scale_batch_stride,
    int64_t scale_seq_stride,
    float eps) {
  const int64_t s = static_cast<int64_t>(blockIdx.x);
  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int64_t row = b * seq_len + s;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t idx0 = tid;
  const int32_t idx1 = tid + kThreads;

  bf16x8_t* h_row = reinterpret_cast<bf16x8_t*>(hidden_inout + row * kDim);
  f32x8_t f0 = __builtin_convertvector(h_row[idx0], f32x8_t);
  f32x8_t f1 = __builtin_convertvector(h_row[idx1], f32x8_t);

  const float c1 = coeffs_f32[0];
  const float c2 = coeffs_f32[1];
  const f32x8_t* d0_row = reinterpret_cast<const f32x8_t*>(d0_ptr + row * kDim);
  f0 = f0 + d0_row[idx0];
  f1 = f1 + d0_row[idx1];
  if (c1 != 0.0f && d1_ptr != nullptr) {
    const f32x8_t* d1_row =
        reinterpret_cast<const f32x8_t*>(d1_ptr + row * kDim);
    f0 = f0 + c1 * d1_row[idx0];
    f1 = f1 + c1 * d1_row[idx1];
  }
  if (c2 != 0.0f && d2_ptr != nullptr) {
    const f32x8_t* d2_row =
        reinterpret_cast<const f32x8_t*>(d2_ptr + row * kDim);
    f0 = f0 + c2 * d2_row[idx0];
    f1 = f1 + c2 * d2_row[idx1];
  }

  // Write updated BF16 hidden back in-place (residual stream for Late blocks)
  const bf16x8_t h0_new = __builtin_convertvector(f0, bf16x8_t);
  const bf16x8_t h1_new = __builtin_convertvector(f1, bf16x8_t);
  store_b128_slc_new(&h_row[idx0], h0_new);
  store_b128_slc_new(&h_row[idx1], h1_new);
  // Match exact BF16-rounded hidden entering LayerNorm of block k_late+1
  f0 = __builtin_convertvector(h0_new, f32x8_t);
  f1 = __builtin_convertvector(h1_new, f32x8_t);

  constexpr bool ExactRsqrt = false;
  __shared__ float smem_red[kNumWarps];
  __shared__ float smem_sq[kNumWarps];
  __shared__ float s_scalar;
  __shared__ float s_inv_std;
  __shared__ int32_t s_needs_two_pass;

  float sum = warp_sum(f32x8_sum(f0) + f32x8_sum(f1));
  float sq = warp_sum(f32x8_sqsum(f0) + f32x8_sqsum(f1));
  if (lane == 0) {
    smem_red[warp] = sum;
    smem_sq[warp] = sq;
  }
  __syncthreads();
  if (warp == 0) {
    float ts = warp_sum((lane < kNumWarps) ? smem_red[lane] : 0.0f);
    float tq = warp_sum((lane < kNumWarps) ? smem_sq[lane] : 0.0f);
    if (lane == 0) {
      constexpr float kInvDim = 1.0f / static_cast<float>(kDim);
      const float m = ts * kInvDim;
      const float e2 = tq * kInvDim;
      const float var = e2 - m * m;
      s_scalar = m;
      if (var < 1.0e-3f * e2) {
        s_needs_two_pass = 1;
      } else {
        s_needs_two_pass = 0;
        if constexpr (ExactRsqrt) {
          s_inv_std = 1.0f / sqrtf(fmaxf(var, 0.0f) + eps);
        } else {
          s_inv_std = rsqrtf(fmaxf(var, 0.0f) + eps);
        }
      }
    }
  }
  __syncthreads();
  const float mean = s_scalar;
  f0 = f0 - mean;
  f1 = f1 - mean;

  if (__builtin_expect(s_needs_two_pass != 0, 0)) {
    float csq = warp_sum(f32x8_sqsum(f0) + f32x8_sqsum(f1));
    if (lane == 0) {
      smem_sq[warp] = csq;
    }
    __syncthreads();
    if (warp == 0) {
      float tq = warp_sum((lane < kNumWarps) ? smem_sq[lane] : 0.0f);
      if (lane == 0) {
        constexpr float kInvDim = 1.0f / static_cast<float>(kDim);
        if constexpr (ExactRsqrt) {
          s_inv_std = 1.0f / sqrtf(tq * kInvDim + eps);
        } else {
          s_inv_std = rsqrtf(tq * kInvDim + eps);
        }
      }
    }
    __syncthreads();
  }
  const float inv_std = s_inv_std;

  const bf16x8_t* scale_row = reinterpret_cast<const bf16x8_t*>(
      scale + b * scale_batch_stride + s * scale_seq_stride);
  const f32x8_t sc0 = __builtin_convertvector(scale_row[idx0], f32x8_t);
  const f32x8_t sc1 = __builtin_convertvector(scale_row[idx1], f32x8_t);

  f0 = f0 * inv_std * (1.0f + sc0);
  f1 = f1 * inv_std * (1.0f + sc1);

  bf16x8_t* out_row = reinterpret_cast<bf16x8_t*>(out_bf16 + row * kDim);
  store_b128_slc_new(&out_row[idx0], __builtin_convertvector(f0, bf16x8_t));
  store_b128_slc_new(&out_row[idx1], __builtin_convertvector(f1, bf16x8_t));
}

// Wave 8 Track A1: Fused FP32 residual stream + exact IEEE FP32 RMSNorm for
// Qwen3-VL Text Encoder (dim == 4096 fast 1-pass register kernel).
template <bool HasResidual>
__global__ void dit_rms_norm_fp32_residual_4096_kernel(
    const __mt_bfloat16* __restrict__ input_bf16,
    float* __restrict__ res_f32,
    const __mt_bfloat16* __restrict__ weight_bf16,
    __mt_bfloat16* __restrict__ out_bf16,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t idx0 = tid;
  const int32_t idx1 = tid + kThreads;

  const bf16x8_t* in_row =
      reinterpret_cast<const bf16x8_t*>(input_bf16 + row * kDim);
  f32x8_t* res_row = reinterpret_cast<f32x8_t*>(res_f32 + row * kDim);

  f32x8_t r0 = __builtin_convertvector(in_row[idx0], f32x8_t);
  f32x8_t r1 = __builtin_convertvector(in_row[idx1], f32x8_t);
  if constexpr (HasResidual) {
    r0 = res_row[idx0] + r0;
    r1 = res_row[idx1] + r1;
  }
  res_row[idx0] = r0;
  res_row[idx1] = r1;

  __shared__ float smem_sq[kNumWarps];
  __shared__ float s_inv_rms;
  float sq = warp_sum(f32x8_sqsum(r0) + f32x8_sqsum(r1));
  if (lane == 0) {
    smem_sq[warp] = sq;
  }
  __syncthreads();
  if (warp == 0) {
    float tq = warp_sum((lane < kNumWarps) ? smem_sq[lane] : 0.0f);
    if (lane == 0) {
      constexpr float kInvDim = 1.0f / static_cast<float>(kDim);
      s_inv_rms = 1.0f / sqrtf(tq * kInvDim + eps);
    }
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  const bf16x8_t* w_row = reinterpret_cast<const bf16x8_t*>(weight_bf16);
  const f32x8_t w0 = __builtin_convertvector(w_row[idx0], f32x8_t);
  const f32x8_t w1 = __builtin_convertvector(w_row[idx1], f32x8_t);
  bf16x8_t* out_row = reinterpret_cast<bf16x8_t*>(out_bf16 + row * kDim);
  store_b128_slc_new(&out_row[idx0],
                     __builtin_convertvector((r0 * inv_rms) * w0, bf16x8_t));
  store_b128_slc_new(&out_row[idx1],
                     __builtin_convertvector((r1 * inv_rms) * w1, bf16x8_t));
}

template <bool HasResidual>
__global__ void dit_rms_norm_fp32_residual_generic_kernel(
    const __mt_bfloat16* __restrict__ input_bf16,
    float* __restrict__ res_f32,
    const __mt_bfloat16* __restrict__ weight_bf16,
    __mt_bfloat16* __restrict__ out_bf16,
    int64_t dim_vec,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const bf16x8_t* in_row =
      reinterpret_cast<const bf16x8_t*>(input_bf16) + row * dim_vec;
  f32x8_t* res_row = reinterpret_cast<f32x8_t*>(res_f32) + row * dim_vec;
  const bf16x8_t* w_row = reinterpret_cast<const bf16x8_t*>(weight_bf16);
  bf16x8_t* out_row = reinterpret_cast<bf16x8_t*>(out_bf16) + row * dim_vec;

  float sq = 0.0f;
  for (int64_t i = tid; i < dim_vec; i += kThreads) {
    f32x8_t r = __builtin_convertvector(in_row[i], f32x8_t);
    if constexpr (HasResidual) {
      r = res_row[i] + r;
    }
    res_row[i] = r;
    sq += f32x8_sqsum(r);
  }

  __shared__ float smem_sq[kNumWarps];
  __shared__ float s_inv_rms;
  sq = warp_sum(sq);
  if (lane == 0) {
    smem_sq[warp] = sq;
  }
  __syncthreads();
  if (warp == 0) {
    float tq = warp_sum((lane < kNumWarps) ? smem_sq[lane] : 0.0f);
    if (lane == 0) {
      const float inv_dim = 1.0f / static_cast<float>(dim_vec * 8);
      s_inv_rms = 1.0f / sqrtf(tq * inv_dim + eps);
    }
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  for (int64_t i = tid; i < dim_vec; i += kThreads) {
    const f32x8_t r = res_row[i];
    const f32x8_t w = __builtin_convertvector(w_row[i], f32x8_t);
    store_b128_slc_new(&out_row[i],
                       __builtin_convertvector((r * inv_rms) * w, bf16x8_t));
  }
}

// Wave 8 Track A3: In-place FP32 latent accumulation + BF16 cast output.
__global__ void dit_euler_update_fp32_acc_bf16_vec8_kernel(
    float* __restrict__ latents_f32_ptr,
    const __mt_bfloat16* __restrict__ noise_ptr,
    const float* __restrict__ delta_sigma,
    __mt_bfloat16* __restrict__ out_bf16_ptr,
    int64_t numel_vec) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel_vec) {
    return;
  }
  f32x8_t* lat = reinterpret_cast<f32x8_t*>(latents_f32_ptr);
  const bf16x8_t* noise = reinterpret_cast<const bf16x8_t*>(noise_ptr);
  bf16x8_t* out = reinterpret_cast<bf16x8_t*>(out_bf16_ptr);
  const float dt = delta_sigma[0];
  const f32x8_t n = __builtin_convertvector(noise[idx], f32x8_t);
  const f32x8_t next = lat[idx] + n * dt;
  lat[idx] = next;
  store_b128_slc_new(&out[idx], __builtin_convertvector(next, bf16x8_t));
}

__global__ void dit_cfg_euler_update_fp32_acc_bf16_vec8_kernel(
    float* __restrict__ latents_f32_ptr,
    const __mt_bfloat16* __restrict__ pos_noise,
    const __mt_bfloat16* __restrict__ neg_noise,
    const float* __restrict__ delta_sigma,
    __mt_bfloat16* __restrict__ out_bf16_ptr,
    int64_t numel_vec,
    float cfg_scale) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel_vec) {
    return;
  }
  f32x8_t* lat = reinterpret_cast<f32x8_t*>(latents_f32_ptr);
  const float dt = delta_sigma[0];
  const f32x8_t p = __builtin_convertvector(
      reinterpret_cast<const bf16x8_t*>(pos_noise)[idx], f32x8_t);
  const f32x8_t n = __builtin_convertvector(
      reinterpret_cast<const bf16x8_t*>(neg_noise)[idx], f32x8_t);
  const f32x8_t comb = n + cfg_scale * (p - n);
  const f32x8_t next = lat[idx] + dt * comb;
  lat[idx] = next;
  store_b128_slc_new(&reinterpret_cast<bf16x8_t*>(out_bf16_ptr)[idx],
                     __builtin_convertvector(next, bf16x8_t));
}

inline int64_t adaln_bf16_t128_min_rows() {
  static const int64_t val = []() -> int64_t {
    const char* env = std::getenv("XLLM_DIT_ADALN_BF16_T128_MIN_ROWS");
    if (env == nullptr || env[0] == '\0') {
      return 256;
    }
    return static_cast<int64_t>(std::stoll(env));
  }();
  return val;
}

inline bool adaln_exact_rsqrt() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DIT_EXACT_RSQRT");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  return enabled;
}

inline int32_t swiglu_exact_exp_mode() {
  static const int32_t mode = []() {
    const char* env = std::getenv("XLLM_DIT_SWIGLU_EXACT_EXP");
    if (env == nullptr || env[0] == '\0') {
      return int32_t{1};  // Default: exact IEEE expf
    }
    return std::stoi(env);
  }();
  return mode;
}

}  // namespace

torch::Tensor dit_adaln_bf16(const torch::Tensor& hidden,
                             const torch::Tensor& scale,
                             float eps) {
  CHECK_EQ(hidden.dim(), 3);
  CHECK_EQ(hidden.size(2), kDim);
  CHECK(hidden.scalar_type() == torch::kBFloat16 && hidden.is_contiguous());
  const auto sc = scale.contiguous();
  const int64_t batch = hidden.size(0);
  const int64_t seq_len = hidden.size(1);
  const int64_t rows = batch * seq_len;
  int64_t sc_b_stride = 0, sc_s_stride = 0;
  resolve_mod_strides(sc, batch, seq_len, sc_b_stride, sc_s_stride);

  auto out = torch::empty_like(hidden);
  if (rows == 0) {
    return out;
  }
  const c10::DeviceGuard guard(hidden.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(hidden.device().index()).stream();
  const int64_t min_t128 = adaln_bf16_t128_min_rows();
  const bool use_t128 = (min_t128 > 0 && rows >= min_t128);
  const bool exact_r = adaln_exact_rsqrt();
  const dim3 grid(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(batch));
  auto* h_ptr = const_cast<__mt_bfloat16*>(
      reinterpret_cast<const __mt_bfloat16*>(hidden.data_ptr<c10::BFloat16>()));
  const auto* sc_ptr =
      reinterpret_cast<const __mt_bfloat16*>(sc.data_ptr<c10::BFloat16>());
  auto* o_ptr = reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>());
  if (use_t128) {
    if (exact_r) {
      dit_adaln_fused_t128_kernel<false, false, true><<<grid, 128, 0, stream>>>(
          h_ptr, nullptr, nullptr, sc_ptr, o_ptr, nullptr, nullptr, seq_len, 0,
          0, sc_b_stride, sc_s_stride, eps);
    } else {
      dit_adaln_fused_t128_kernel<false, false, false><<<grid, 128, 0, stream>>>(
          h_ptr, nullptr, nullptr, sc_ptr, o_ptr, nullptr, nullptr, seq_len, 0,
          0, sc_b_stride, sc_s_stride, eps);
    }
  } else {
    if (exact_r) {
      dit_adaln_fused_kernel<false, false, true><<<grid, kThreads, 0, stream>>>(
          h_ptr, nullptr, nullptr, sc_ptr, o_ptr, nullptr, nullptr, seq_len, 0,
          0, sc_b_stride, sc_s_stride, eps);
    } else {
      dit_adaln_fused_kernel<false, false, false><<<grid, kThreads, 0, stream>>>(
          h_ptr, nullptr, nullptr, sc_ptr, o_ptr, nullptr, nullptr, seq_len, 0,
          0, sc_b_stride, sc_s_stride, eps);
    }
  }
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}

std::pair<torch::Tensor, torch::Tensor> dit_adaln_fp8(
    const torch::Tensor& hidden,
    const torch::Tensor& scale,
    float eps) {
  CHECK_EQ(hidden.dim(), 3);
  CHECK_EQ(hidden.size(2), kDim);
  CHECK(hidden.scalar_type() == torch::kBFloat16 && hidden.is_contiguous());
  const auto sc = scale.contiguous();
  const int64_t batch = hidden.size(0);
  const int64_t seq_len = hidden.size(1);
  const int64_t rows = batch * seq_len;
  int64_t sc_b_stride = 0, sc_s_stride = 0;
  resolve_mod_strides(sc, batch, seq_len, sc_b_stride, sc_s_stride);

  auto out_q =
      torch::empty({rows, kDim}, hidden.options().dtype(torch::kFloat8_e4m3fn));
  auto out_s =
      torch::empty({rows, 1}, hidden.options().dtype(torch::kFloat32));
  if (rows == 0) {
    return {std::move(out_q), std::move(out_s)};
  }
  const c10::DeviceGuard guard(hidden.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(hidden.device().index()).stream();
  if (rows > 256) {
    dit_adaln_fused_t128_kernel<false, true, false><<<dim3(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(batch)), 128, 0, stream>>>(
        const_cast<__mt_bfloat16*>(reinterpret_cast<const __mt_bfloat16*>(
            hidden.data_ptr<c10::BFloat16>())),
        nullptr,
        nullptr,
        reinterpret_cast<const __mt_bfloat16*>(sc.data_ptr<c10::BFloat16>()),
        nullptr,
        reinterpret_cast<uint64_t*>(out_q.data_ptr()),
        out_s.data_ptr<float>(),
        seq_len,
        0,
        0,
        sc_b_stride,
        sc_s_stride,
        eps);
  } else {
    dit_adaln_fused_kernel<false, true, false><<<dim3(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(batch)), kThreads, 0, stream>>>(
        const_cast<__mt_bfloat16*>(reinterpret_cast<const __mt_bfloat16*>(
            hidden.data_ptr<c10::BFloat16>())),
        nullptr,
        nullptr,
        reinterpret_cast<const __mt_bfloat16*>(sc.data_ptr<c10::BFloat16>()),
        nullptr,
        reinterpret_cast<uint64_t*>(out_q.data_ptr()),
        out_s.data_ptr<float>(),
        seq_len,
        0,
        0,
        sc_b_stride,
        sc_s_stride,
        eps);
  }
  C10_MUSA_CHECK(musaGetLastError());
  return {std::move(out_q), std::move(out_s)};
}

torch::Tensor dit_gated_add_adaln_bf16(torch::Tensor& hidden_inout,
                                       const torch::Tensor& proj,
                                       const torch::Tensor& gate,
                                       const torch::Tensor& scale,
                                       float eps) {
  CHECK_EQ(hidden_inout.dim(), 3);
  CHECK_EQ(hidden_inout.size(2), kDim);
  CHECK(hidden_inout.sizes() == proj.sizes());
  CHECK(hidden_inout.scalar_type() == torch::kBFloat16 &&
        hidden_inout.is_contiguous());
  const auto p = proj.contiguous();
  const auto g = gate.contiguous();
  const auto sc = scale.contiguous();
  const int64_t batch = hidden_inout.size(0);
  const int64_t seq_len = hidden_inout.size(1);
  const int64_t rows = batch * seq_len;
  int64_t g_b_stride = 0, g_s_stride = 0;
  int64_t sc_b_stride = 0, sc_s_stride = 0;
  resolve_mod_strides(g, batch, seq_len, g_b_stride, g_s_stride);
  resolve_mod_strides(sc, batch, seq_len, sc_b_stride, sc_s_stride);

  auto out = torch::empty_like(hidden_inout);
  if (rows == 0) {
    return out;
  }
  const c10::DeviceGuard guard(hidden_inout.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(hidden_inout.device().index()).stream();
  const int64_t min_t128 = adaln_bf16_t128_min_rows();
  const bool use_t128 = (min_t128 > 0 && rows >= min_t128);
  const bool exact_r = adaln_exact_rsqrt();
  const dim3 grid(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(batch));
  auto* h_ptr =
      reinterpret_cast<__mt_bfloat16*>(hidden_inout.data_ptr<c10::BFloat16>());
  const auto* p_ptr =
      reinterpret_cast<const __mt_bfloat16*>(p.data_ptr<c10::BFloat16>());
  const auto* g_ptr =
      reinterpret_cast<const __mt_bfloat16*>(g.data_ptr<c10::BFloat16>());
  const auto* sc_ptr =
      reinterpret_cast<const __mt_bfloat16*>(sc.data_ptr<c10::BFloat16>());
  auto* o_ptr = reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>());
  if (use_t128) {
    if (exact_r) {
      dit_adaln_fused_t128_kernel<true, false, true><<<grid, 128, 0, stream>>>(
          h_ptr, p_ptr, g_ptr, sc_ptr, o_ptr, nullptr, nullptr, seq_len,
          g_b_stride, g_s_stride, sc_b_stride, sc_s_stride, eps);
    } else {
      dit_adaln_fused_t128_kernel<true, false, false><<<grid, 128, 0, stream>>>(
          h_ptr, p_ptr, g_ptr, sc_ptr, o_ptr, nullptr, nullptr, seq_len,
          g_b_stride, g_s_stride, sc_b_stride, sc_s_stride, eps);
    }
  } else {
    if (exact_r) {
      dit_adaln_fused_kernel<true, false, true><<<grid, kThreads, 0, stream>>>(
          h_ptr, p_ptr, g_ptr, sc_ptr, o_ptr, nullptr, nullptr, seq_len,
          g_b_stride, g_s_stride, sc_b_stride, sc_s_stride, eps);
    } else {
      dit_adaln_fused_kernel<true, false, false><<<grid, kThreads, 0, stream>>>(
          h_ptr, p_ptr, g_ptr, sc_ptr, o_ptr, nullptr, nullptr, seq_len,
          g_b_stride, g_s_stride, sc_b_stride, sc_s_stride, eps);
    }
  }
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}

std::pair<torch::Tensor, torch::Tensor> dit_gated_add_adaln_fp8(
    torch::Tensor& hidden_inout,
    const torch::Tensor& proj,
    const torch::Tensor& gate,
    const torch::Tensor& scale,
    float eps) {
  CHECK_EQ(hidden_inout.dim(), 3);
  CHECK_EQ(hidden_inout.size(2), kDim);
  CHECK(hidden_inout.sizes() == proj.sizes());
  CHECK(hidden_inout.scalar_type() == torch::kBFloat16 &&
        hidden_inout.is_contiguous());
  const auto p = proj.contiguous();
  const auto g = gate.contiguous();
  const auto sc = scale.contiguous();
  const int64_t batch = hidden_inout.size(0);
  const int64_t seq_len = hidden_inout.size(1);
  const int64_t rows = batch * seq_len;
  int64_t g_b_stride = 0, g_s_stride = 0;
  int64_t sc_b_stride = 0, sc_s_stride = 0;
  resolve_mod_strides(g, batch, seq_len, g_b_stride, g_s_stride);
  resolve_mod_strides(sc, batch, seq_len, sc_b_stride, sc_s_stride);

  auto out_q = torch::empty(
      {rows, kDim}, hidden_inout.options().dtype(torch::kFloat8_e4m3fn));
  auto out_s =
      torch::empty({rows, 1}, hidden_inout.options().dtype(torch::kFloat32));
  if (rows == 0) {
    return {std::move(out_q), std::move(out_s)};
  }
  const c10::DeviceGuard guard(hidden_inout.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(hidden_inout.device().index()).stream();
  if (rows > 256) {
    dit_adaln_fused_t128_kernel<true, true, false><<<dim3(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(batch)), 128, 0, stream>>>(
        reinterpret_cast<__mt_bfloat16*>(hidden_inout.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const __mt_bfloat16*>(p.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const __mt_bfloat16*>(g.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const __mt_bfloat16*>(sc.data_ptr<c10::BFloat16>()),
        nullptr,
        reinterpret_cast<uint64_t*>(out_q.data_ptr()),
        out_s.data_ptr<float>(),
        seq_len,
        g_b_stride,
        g_s_stride,
        sc_b_stride,
        sc_s_stride,
        eps);
  } else {
    dit_adaln_fused_kernel<true, true, false><<<dim3(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(batch)), kThreads, 0, stream>>>(
        reinterpret_cast<__mt_bfloat16*>(hidden_inout.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const __mt_bfloat16*>(p.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const __mt_bfloat16*>(g.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const __mt_bfloat16*>(sc.data_ptr<c10::BFloat16>()),
        nullptr,
        reinterpret_cast<uint64_t*>(out_q.data_ptr()),
        out_s.data_ptr<float>(),
        seq_len,
        g_b_stride,
        g_s_stride,
        sc_b_stride,
        sc_s_stride,
        eps);
  }
  C10_MUSA_CHECK(musaGetLastError());
  return {std::move(out_q), std::move(out_s)};
}

std::pair<torch::Tensor, torch::Tensor> dit_bhsd_to_fp8_per_row(
    const torch::Tensor& input) {
  CHECK_EQ(input.dim(), 4);
  CHECK_EQ(input.size(1), 32);
  CHECK_EQ(input.size(3), 128);
  CHECK(input.scalar_type() == torch::kBFloat16);
  CHECK_EQ(input.stride(3), 1);
  CHECK_EQ(input.stride(0) % 8, 0);
  CHECK_EQ(input.stride(1) % 8, 0);
  CHECK_EQ(input.stride(2) % 8, 0);
  const int64_t batch = input.size(0);
  const int64_t seq_len = input.size(2);
  const int64_t rows = batch * seq_len;
  auto out_q =
      torch::empty({rows, kDim}, input.options().dtype(torch::kFloat8_e4m3fn));
  auto out_s = torch::empty({rows, 1}, input.options().dtype(torch::kFloat32));
  if (rows == 0) {
    return {std::move(out_q), std::move(out_s)};
  }
  const c10::DeviceGuard guard(input.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(input.device().index()).stream();
  dit_bhsd_to_fp8_per_row_kernel<<<dim3(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(batch)), 64, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(input.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint64_t*>(out_q.data_ptr()),
      out_s.data_ptr<float>(),
      seq_len,
      input.stride(0),
      input.stride(1),
      input.stride(2));
  C10_MUSA_CHECK(musaGetLastError());
  return {std::move(out_q), std::move(out_s)};
}

torch::Tensor dit_bhsd_to_bshd_bf16(const torch::Tensor& input) {
  CHECK_EQ(input.dim(), 4);
  const int64_t num_heads = input.size(1);
  CHECK(num_heads > 0 && num_heads <= 32);
  CHECK_EQ(input.size(3), 128);
  CHECK(input.scalar_type() == torch::kBFloat16);
  const int64_t batch = input.size(0);
  const int64_t seq_len = input.size(2);
  const int64_t out_dim = num_heads * 128;
  if (input.stride(3) == 1 && input.stride(1) == 128 &&
      input.stride(2) == out_dim &&
      (batch == 1 || input.stride(0) == seq_len * out_dim)) {
    return input.transpose(1, 2).reshape({batch, seq_len, out_dim});
  }
  CHECK_EQ(input.stride(3), 1);
  CHECK_EQ(input.stride(0) % 8, 0);
  CHECK_EQ(input.stride(1) % 8, 0);
  CHECK_EQ(input.stride(2) % 8, 0);
  const int64_t rows = batch * seq_len;
  auto out = torch::empty({batch, seq_len, out_dim}, input.options());
  if (rows == 0) {
    return out;
  }
  const c10::DeviceGuard guard(input.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(input.device().index()).stream();
  const uint32_t threads = static_cast<uint32_t>(num_heads * 16);
  dit_bhsd_to_bshd_bf16_kernel<<<dim3(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(batch)), threads, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(input.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
      seq_len,
      out_dim,
      input.stride(0),
      input.stride(1),
      input.stride(2));
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}


std::pair<torch::Tensor, torch::Tensor> dit_bhsd_pair_to_fp8_per_row(
    const torch::Tensor& a0,
    const torch::Tensor& a1) {
  CHECK_EQ(a0.dim(), 4);
  CHECK(a0.sizes() == a1.sizes());
  CHECK_EQ(a0.size(0), 1);
  CHECK_EQ(a0.size(1), 32);
  CHECK_EQ(a0.size(3), 128);
  CHECK(a0.scalar_type() == torch::kBFloat16 &&
        a1.scalar_type() == torch::kBFloat16);
  CHECK_EQ(a0.stride(3), 1);
  CHECK_EQ(a1.stride(3), 1);
  CHECK_EQ(a0.stride(1) % 8, 0);
  CHECK_EQ(a0.stride(2) % 8, 0);
  CHECK_EQ(a1.stride(1) % 8, 0);
  CHECK_EQ(a1.stride(2) % 8, 0);
  const int64_t seq_len = a0.size(2);
  const int64_t rows = 2 * seq_len;
  auto out_q =
      torch::empty({rows, kDim}, a0.options().dtype(torch::kFloat8_e4m3fn));
  auto out_s = torch::empty({rows, 1}, a0.options().dtype(torch::kFloat32));
  if (rows == 0) {
    return {std::move(out_q), std::move(out_s)};
  }
  const c10::DeviceGuard guard(a0.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(a0.device().index()).stream();
  dit_bhsd_pair_to_fp8_per_row_kernel<<<rows, 64, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(a0.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(a1.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint64_t*>(out_q.data_ptr()),
      out_s.data_ptr<float>(),
      seq_len,
      a0.stride(1),
      a0.stride(2),
      a1.stride(1),
      a1.stride(2));
  C10_MUSA_CHECK(musaGetLastError());
  return {std::move(out_q), std::move(out_s)};
}

torch::Tensor dit_bhsd_pair_to_bshd_bf16(const torch::Tensor& a0,
                                        const torch::Tensor& a1) {
  CHECK_EQ(a0.dim(), 4);
  CHECK(a0.sizes() == a1.sizes());
  CHECK_EQ(a0.size(0), 1);
  const int64_t num_heads = a0.size(1);
  CHECK(num_heads > 0 && num_heads <= 32);
  CHECK_EQ(a0.size(3), 128);
  CHECK(a0.scalar_type() == torch::kBFloat16 &&
        a1.scalar_type() == torch::kBFloat16);
  CHECK_EQ(a0.stride(3), 1);
  CHECK_EQ(a1.stride(3), 1);
  CHECK_EQ(a0.stride(1) % 8, 0);
  CHECK_EQ(a0.stride(2) % 8, 0);
  CHECK_EQ(a1.stride(1) % 8, 0);
  CHECK_EQ(a1.stride(2) % 8, 0);
  const int64_t seq_len = a0.size(2);
  const int64_t out_dim = num_heads * 128;
  const int64_t rows = 2 * seq_len;
  auto out = torch::empty({2, seq_len, out_dim}, a0.options());
  if (rows == 0) {
    return out;
  }
  const c10::DeviceGuard guard(a0.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(a0.device().index()).stream();
  const uint32_t threads = static_cast<uint32_t>(num_heads * 16);
  dit_bhsd_pair_to_bshd_bf16_kernel<<<rows, threads, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(a0.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(a1.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
      seq_len,
      out_dim,
      a0.stride(1),
      a0.stride(2),
      a1.stride(1),
      a1.stride(2));
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}

torch::Tensor dit_swiglu_bf16(const torch::Tensor& input) {
  CHECK_GE(input.dim(), 2);
  CHECK(input.scalar_type() == torch::kBFloat16);
  const auto x = input.contiguous();
  const int64_t double_width = x.size(-1);
  CHECK_EQ(double_width % 16, 0);
  const int64_t width = double_width / 2;
  const int64_t rows = x.numel() / double_width;
  auto out_sizes = x.sizes().vec();
  out_sizes.back() = width;
  auto out = torch::empty(out_sizes, x.options());
  if (rows == 0) {
    return out;
  }
  const int64_t width_vec = width / 8;
  const int32_t threads = static_cast<int32_t>(std::min<int64_t>(width_vec, 512));
  const c10::DeviceGuard guard(x.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(x.device().index()).stream();
  const int32_t exp_mode = swiglu_exact_exp_mode();
  const auto* x_ptr =
      reinterpret_cast<const __mt_bfloat16*>(x.data_ptr<c10::BFloat16>());
  auto* o_ptr = reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>());
  if (exp_mode == 0) {
    dit_swiglu_bf16_vec8_kernel<0><<<rows, threads, 0, stream>>>(
        x_ptr, o_ptr, width_vec);
  } else if (exp_mode == 2) {
    dit_swiglu_bf16_vec8_kernel<2><<<rows, threads, 0, stream>>>(
        x_ptr, o_ptr, width_vec);
  } else if (exp_mode == 3) {
    dit_swiglu_bf16_vec8_kernel<3><<<rows, threads, 0, stream>>>(
        x_ptr, o_ptr, width_vec);
  } else {
    dit_swiglu_bf16_vec8_kernel<1><<<rows, threads, 0, stream>>>(
        x_ptr, o_ptr, width_vec);
  }
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}

torch::Tensor dit_cfg_euler_update_bf16(const torch::Tensor& sample,
                                        const torch::Tensor& noise_pair,
                                        const torch::Tensor& delta_sigma,
                                        float cfg_scale) {
  CHECK_EQ(sample.dim(), 3);
  CHECK_EQ(noise_pair.dim(), 3);
  CHECK_EQ(sample.size(0), 1);
  CHECK_EQ(noise_pair.size(0), 2);
  CHECK_EQ(sample.size(1), noise_pair.size(1));
  CHECK_EQ(sample.size(2), noise_pair.size(2));
  CHECK(sample.scalar_type() == torch::kBFloat16);
  CHECK(noise_pair.scalar_type() == torch::kBFloat16);
  const auto s_c = sample.contiguous();
  const auto n_c = noise_pair.contiguous();
  const auto dt_f = delta_sigma.scalar_type() == torch::kFloat32
                        ? delta_sigma
                        : delta_sigma.to(torch::kFloat32);
  const int64_t numel = s_c.numel();
  auto out = torch::empty_like(s_c);
  if (numel == 0) {
    return out;
  }
  const c10::DeviceGuard guard(s_c.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(s_c.device().index()).stream();
  const auto* pos_ptr =
      reinterpret_cast<const __mt_bfloat16*>(n_c.data_ptr<c10::BFloat16>());
  const auto* neg_ptr = pos_ptr + numel;
  if ((numel & 7) == 0) {
    const int64_t numel_vec = numel >> 3;
    const int64_t blocks = (numel_vec + 255) / 256;
    dit_cfg_euler_update_bf16_vec8_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __mt_bfloat16*>(s_c.data_ptr<c10::BFloat16>()),
        pos_ptr,
        neg_ptr,
        dt_f.data_ptr<float>(),
        reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
        numel_vec,
        cfg_scale);
  } else {
    const int64_t blocks = (numel + 255) / 256;
    dit_cfg_euler_update_bf16_scalar_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __mt_bfloat16*>(s_c.data_ptr<c10::BFloat16>()),
        pos_ptr,
        neg_ptr,
        dt_f.data_ptr<float>(),
        reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
        numel,
        cfg_scale);
  }
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}


torch::Tensor dit_euler_update_bf16(const torch::Tensor& sample,
                                    const torch::Tensor& noise,
                                    const torch::Tensor& delta_sigma) {
  CHECK(sample.sizes() == noise.sizes());
  CHECK(sample.scalar_type() == torch::kBFloat16);
  CHECK(noise.scalar_type() == torch::kBFloat16);
  const auto s_c = sample.contiguous();
  const auto n_c = noise.contiguous();
  const auto dt_f = delta_sigma.scalar_type() == torch::kFloat32
                        ? delta_sigma
                        : delta_sigma.to(torch::kFloat32);
  const int64_t numel = s_c.numel();
  auto out = torch::empty_like(s_c);
  if (numel == 0) {
    return out;
  }
  const c10::DeviceGuard guard(s_c.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(s_c.device().index()).stream();
  if ((numel & 7) == 0) {
    const int64_t numel_vec = numel >> 3;
    const int64_t blocks = (numel_vec + 255) / 256;
    dit_euler_update_bf16_vec8_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __mt_bfloat16*>(s_c.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const __mt_bfloat16*>(n_c.data_ptr<c10::BFloat16>()),
        dt_f.data_ptr<float>(),
        reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
        numel_vec);
  } else {
    const int64_t blocks = (numel + 255) / 256;
    dit_euler_update_bf16_scalar_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __mt_bfloat16*>(s_c.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const __mt_bfloat16*>(n_c.data_ptr<c10::BFloat16>()),
        dt_f.data_ptr<float>(),
        reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
        numel);
  }
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}


void dit_taylor_record_update_f32(const torch::Tensor& joint_bf16,
                                  torch::Tensor& d0,
                                  torch::Tensor& d1,
                                  torch::Tensor& d2,
                                  bool has_d0,
                                  bool has_d1,
                                  float inv_du1,
                                  float inv_du2) {
  CHECK(joint_bf16.scalar_type() == torch::kBFloat16);
  CHECK(d0.defined() && d0.scalar_type() == torch::kFloat32 &&
        d0.is_contiguous());
  CHECK_EQ(joint_bf16.numel(), d0.numel());
  const auto j_c = joint_bf16.contiguous();
  const int64_t numel = j_c.numel();
  CHECK_EQ(numel % 8, 0);
  if (numel == 0) {
    return;
  }
  float* d1_ptr = (d1.defined() && d1.numel() == numel) ? d1.data_ptr<float>()
                                                        : nullptr;
  float* d2_ptr = (d2.defined() && d2.numel() == numel) ? d2.data_ptr<float>()
                                                        : nullptr;
  const int32_t stage = (!has_d0) ? 0 : ((!has_d1) ? 1 : 2);
  const int64_t numel_vec = numel >> 3;
  const int64_t blocks = (numel_vec + 255) / 256;
  const c10::DeviceGuard guard(d0.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(d0.device().index()).stream();
  dit_taylor_record_update_f32_vec8_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(j_c.data_ptr<c10::BFloat16>()),
      d0.data_ptr<float>(),
      d1_ptr,
      d2_ptr,
      numel_vec,
      stage,
      inv_du1,
      inv_du2);
  C10_MUSA_CHECK(musaGetLastError());
}

torch::Tensor dit_taylor_predict_adaln_bf16(const torch::Tensor& d0,
                                            const torch::Tensor& d1,
                                            const torch::Tensor& d2,
                                            const torch::Tensor& coeffs_f32,
                                            const torch::Tensor& scale,
                                            float eps) {
  CHECK_EQ(d0.dim(), 3);
  CHECK_EQ(d0.size(2), kDim);
  CHECK(d0.scalar_type() == torch::kFloat32 && d0.is_contiguous());
  CHECK(coeffs_f32.scalar_type() == torch::kFloat32 &&
        coeffs_f32.numel() >= 2 && coeffs_f32.is_contiguous());
  CHECK(scale.scalar_type() == torch::kBFloat16 && scale.dim() == 3 &&
        scale.size(2) == kDim);
  const int64_t batch = d0.size(0);
  const int64_t seq_len = d0.size(1);
  const auto sc = scale.contiguous();
  const int64_t sc_b_stride = sc.size(0) == 1 ? 0 : sc.stride(0);
  const int64_t sc_s_stride = sc.size(1) == 1 ? 0 : sc.stride(1);
  auto out = torch::empty(d0.sizes(), sc.options());
  if (batch == 0 || seq_len == 0) {
    return out;
  }
  const float* d1_ptr =
      (d1.defined() && d1.numel() == d0.numel()) ? d1.data_ptr<float>() : nullptr;
  const float* d2_ptr =
      (d2.defined() && d2.numel() == d0.numel()) ? d2.data_ptr<float>() : nullptr;
  const dim3 grid(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(batch));
  const c10::DeviceGuard guard(d0.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(d0.device().index()).stream();
  dit_taylor_predict_adaln_bf16_kernel<<<grid, kThreads, 0, stream>>>(
      d0.data_ptr<float>(),
      d1_ptr,
      d2_ptr,
      coeffs_f32.data_ptr<float>(),
      reinterpret_cast<const __mt_bfloat16*>(sc.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
      seq_len,
      sc_b_stride,
      sc_s_stride,
      eps);
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}


void dit_taylor_record_diff_update_f32(const torch::Tensor& hi_bf16,
                                       const torch::Tensor& lo_bf16,
                                       torch::Tensor& d0,
                                       torch::Tensor& d1,
                                       torch::Tensor& d2,
                                       bool has_d0,
                                       bool has_d1,
                                       float inv_du1,
                                       float inv_du2) {
  CHECK(hi_bf16.scalar_type() == torch::kBFloat16 &&
        lo_bf16.scalar_type() == torch::kBFloat16);
  CHECK(d0.defined() && d0.scalar_type() == torch::kFloat32 &&
        d0.is_contiguous());
  CHECK_EQ(hi_bf16.numel(), d0.numel());
  CHECK_EQ(lo_bf16.numel(), d0.numel());
  const auto hi_c = hi_bf16.contiguous();
  const auto lo_c = lo_bf16.contiguous();
  const int64_t numel = hi_c.numel();
  CHECK_EQ(numel % 8, 0);
  if (numel == 0) {
    return;
  }
  float* d1_ptr =
      (d1.defined() && d1.numel() == numel) ? d1.data_ptr<float>() : nullptr;
  float* d2_ptr =
      (d2.defined() && d2.numel() == numel) ? d2.data_ptr<float>() : nullptr;
  const int32_t stage = (!has_d0) ? 0 : ((!has_d1) ? 1 : 2);
  const int64_t numel_vec = numel >> 3;
  const int64_t blocks = (numel_vec + 255) / 256;
  const c10::DeviceGuard guard(d0.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(d0.device().index()).stream();
  dit_taylor_record_diff_update_f32_vec8_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(hi_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(lo_c.data_ptr<c10::BFloat16>()),
      d0.data_ptr<float>(),
      d1_ptr,
      d2_ptr,
      numel_vec,
      stage,
      inv_du1,
      inv_du2);
  C10_MUSA_CHECK(musaGetLastError());
}

torch::Tensor dit_taylor_add_adaln_bf16(torch::Tensor& hidden_inout,
                                        const torch::Tensor& d0,
                                        const torch::Tensor& d1,
                                        const torch::Tensor& d2,
                                        const torch::Tensor& coeffs_f32,
                                        const torch::Tensor& scale,
                                        float eps) {
  CHECK_EQ(hidden_inout.dim(), 3);
  CHECK_EQ(hidden_inout.size(2), kDim);
  CHECK(hidden_inout.scalar_type() == torch::kBFloat16 &&
        hidden_inout.is_contiguous());
  CHECK(d0.defined() && d0.sizes() == hidden_inout.sizes() &&
        d0.scalar_type() == torch::kFloat32 && d0.is_contiguous());
  CHECK(coeffs_f32.scalar_type() == torch::kFloat32 &&
        coeffs_f32.numel() >= 2 && coeffs_f32.is_contiguous());
  CHECK(scale.scalar_type() == torch::kBFloat16 && scale.dim() == 3 &&
        scale.size(2) == kDim);
  const int64_t batch = d0.size(0);
  const int64_t seq_len = d0.size(1);
  const auto sc = scale.contiguous();
  const int64_t sc_b_stride = sc.size(0) == 1 ? 0 : sc.stride(0);
  const int64_t sc_s_stride = sc.size(1) == 1 ? 0 : sc.stride(1);
  auto out = torch::empty(d0.sizes(), sc.options());
  if (batch == 0 || seq_len == 0) {
    return out;
  }
  const float* d1_ptr =
      (d1.defined() && d1.numel() == d0.numel()) ? d1.data_ptr<float>() : nullptr;
  const float* d2_ptr =
      (d2.defined() && d2.numel() == d0.numel()) ? d2.data_ptr<float>() : nullptr;
  const dim3 grid(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(batch));
  const c10::DeviceGuard guard(d0.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(d0.device().index()).stream();
  dit_taylor_add_adaln_bf16_kernel<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<__mt_bfloat16*>(hidden_inout.data_ptr<c10::BFloat16>()),
      d0.data_ptr<float>(),
      d1_ptr,
      d2_ptr,
      coeffs_f32.data_ptr<float>(),
      reinterpret_cast<const __mt_bfloat16*>(sc.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
      seq_len,
      sc_b_stride,
      sc_s_stride,
      eps);
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}

std::pair<torch::Tensor, torch::Tensor> dit_rms_norm_fp32_residual_bf16(
    const torch::Tensor& input_bf16,
    std::optional<torch::Tensor> residual_f32_opt,
    const torch::Tensor& weight_bf16,
    float eps) {
  CHECK_EQ(input_bf16.dim(), 2);
  CHECK(input_bf16.scalar_type() == torch::kBFloat16 &&
        input_bf16.is_contiguous());
  CHECK(weight_bf16.scalar_type() == torch::kBFloat16 &&
        weight_bf16.is_contiguous());
  const int64_t rows = input_bf16.size(0);
  const int64_t dim = input_bf16.size(1);
  CHECK_EQ(weight_bf16.numel(), dim);
  CHECK_EQ(dim % 8, 0);

  const bool has_res =
      residual_f32_opt.has_value() && residual_f32_opt->defined();
  torch::Tensor res_f32;
  if (has_res) {
    res_f32 = residual_f32_opt.value();
    CHECK(res_f32.sizes() == input_bf16.sizes());
    CHECK(res_f32.scalar_type() == torch::kFloat32 && res_f32.is_contiguous());
  } else {
    res_f32 = torch::empty(
        input_bf16.sizes(), input_bf16.options().dtype(torch::kFloat32));
  }
  auto out_bf16 = torch::empty_like(input_bf16);
  if (rows == 0) {
    return {std::move(out_bf16), std::move(res_f32)};
  }
  const c10::DeviceGuard guard(input_bf16.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(input_bf16.device().index()).stream();
  const auto* in_ptr = reinterpret_cast<const __mt_bfloat16*>(
      input_bf16.data_ptr<c10::BFloat16>());
  auto* res_ptr = res_f32.data_ptr<float>();
  const auto* w_ptr = reinterpret_cast<const __mt_bfloat16*>(
      weight_bf16.data_ptr<c10::BFloat16>());
  auto* out_ptr =
      reinterpret_cast<__mt_bfloat16*>(out_bf16.data_ptr<c10::BFloat16>());
  if (dim == kDim) {
    if (has_res) {
      dit_rms_norm_fp32_residual_4096_kernel<true>
          <<<static_cast<uint32_t>(rows), kThreads, 0, stream>>>(
              in_ptr, res_ptr, w_ptr, out_ptr, eps);
    } else {
      dit_rms_norm_fp32_residual_4096_kernel<false>
          <<<static_cast<uint32_t>(rows), kThreads, 0, stream>>>(
              in_ptr, res_ptr, w_ptr, out_ptr, eps);
    }
  } else {
    const int64_t dim_vec = dim / 8;
    if (has_res) {
      dit_rms_norm_fp32_residual_generic_kernel<true>
          <<<static_cast<uint32_t>(rows), kThreads, 0, stream>>>(
              in_ptr, res_ptr, w_ptr, out_ptr, dim_vec, eps);
    } else {
      dit_rms_norm_fp32_residual_generic_kernel<false>
          <<<static_cast<uint32_t>(rows), kThreads, 0, stream>>>(
              in_ptr, res_ptr, w_ptr, out_ptr, dim_vec, eps);
    }
  }
  C10_MUSA_CHECK(musaGetLastError());
  return {std::move(out_bf16), std::move(res_f32)};
}

torch::Tensor dit_euler_update_fp32_acc_bf16(torch::Tensor& latents_f32,
                                             const torch::Tensor& noise_bf16,
                                             const torch::Tensor& delta_sigma) {
  CHECK(latents_f32.sizes() == noise_bf16.sizes());
  CHECK(latents_f32.scalar_type() == torch::kFloat32 &&
        latents_f32.is_contiguous());
  CHECK(noise_bf16.scalar_type() == torch::kBFloat16);
  const auto n_c = noise_bf16.contiguous();
  const auto dt_f = delta_sigma.scalar_type() == torch::kFloat32
                        ? delta_sigma
                        : delta_sigma.to(torch::kFloat32);
  const int64_t numel = latents_f32.numel();
  CHECK_EQ(numel % 8, 0);
  auto out_bf16 = torch::empty_like(n_c);
  if (numel == 0) {
    return out_bf16;
  }
  const int64_t numel_vec = numel >> 3;
  const int64_t blocks = (numel_vec + 255) / 256;
  const c10::DeviceGuard guard(latents_f32.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(latents_f32.device().index()).stream();
  dit_euler_update_fp32_acc_bf16_vec8_kernel<<<blocks, 256, 0, stream>>>(
      latents_f32.data_ptr<float>(),
      reinterpret_cast<const __mt_bfloat16*>(n_c.data_ptr<c10::BFloat16>()),
      dt_f.data_ptr<float>(),
      reinterpret_cast<__mt_bfloat16*>(out_bf16.data_ptr<c10::BFloat16>()),
      numel_vec);
  C10_MUSA_CHECK(musaGetLastError());
  return out_bf16;
}

torch::Tensor dit_cfg_euler_update_fp32_acc_bf16(
    torch::Tensor& latents_f32,
    const torch::Tensor& noise_pair_bf16,
    const torch::Tensor& delta_sigma,
    float cfg_scale) {
  CHECK_EQ(latents_f32.dim(), 3);
  CHECK_EQ(noise_pair_bf16.dim(), 3);
  CHECK_EQ(latents_f32.size(0), 1);
  CHECK_EQ(noise_pair_bf16.size(0), 2);
  CHECK_EQ(latents_f32.size(1), noise_pair_bf16.size(1));
  CHECK_EQ(latents_f32.size(2), noise_pair_bf16.size(2));
  CHECK(latents_f32.scalar_type() == torch::kFloat32 &&
        latents_f32.is_contiguous());
  CHECK(noise_pair_bf16.scalar_type() == torch::kBFloat16);
  const auto n_c = noise_pair_bf16.contiguous();
  const auto dt_f = delta_sigma.scalar_type() == torch::kFloat32
                        ? delta_sigma
                        : delta_sigma.to(torch::kFloat32);
  const int64_t numel = latents_f32.numel();
  CHECK_EQ(numel % 8, 0);
  auto out_bf16 = torch::empty(latents_f32.sizes(), n_c.options());
  if (numel == 0) {
    return out_bf16;
  }
  const int64_t numel_vec = numel >> 3;
  const int64_t blocks = (numel_vec + 255) / 256;
  const c10::DeviceGuard guard(latents_f32.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(latents_f32.device().index()).stream();
  const auto* pos_ptr =
      reinterpret_cast<const __mt_bfloat16*>(n_c.data_ptr<c10::BFloat16>());
  const auto* neg_ptr = pos_ptr + numel;
  dit_cfg_euler_update_fp32_acc_bf16_vec8_kernel<<<blocks, 256, 0, stream>>>(
      latents_f32.data_ptr<float>(),
      pos_ptr,
      neg_ptr,
      dt_f.data_ptr<float>(),
      reinterpret_cast<__mt_bfloat16*>(out_bf16.data_ptr<c10::BFloat16>()),
      numel_vec,
      cfg_scale);
  C10_MUSA_CHECK(musaGetLastError());
  return out_bf16;
}

}  // namespace xllm::kernel::musa
