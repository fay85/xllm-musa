#include <type_traits>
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
#include <torch_musa/csrc/core/MUSAException.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <algorithm>

#include "core/kernels/musa/dit_vae.h"

namespace xllm::kernel::musa {
namespace {

typedef __bf16 bf16x4_t __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
typedef float f32x4_t __attribute__((ext_vector_type(4)));
typedef float f32x8_t __attribute__((ext_vector_type(8)));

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
  union { bf16x8_t v; uint64_t u[2]; } box;
  box.v = value;
  uint64_t* p = reinterpret_cast<uint64_t*>(ptr);
  store_b64_slc_new(p, box.u[0]);
  store_b64_slc_new(p + 1, box.u[1]);
}

__global__ void dit_vae_upsample2x_bf16_vec4_kernel(
    const __mt_bfloat16* __restrict__ src,
    __mt_bfloat16* __restrict__ dst,
    int64_t H,
    int64_t W) {
  const int64_t h = static_cast<int64_t>(blockIdx.x);
  const int64_t bc = static_cast<int64_t>(blockIdx.y);
  const int64_t W_vec = W >> 2;
  const uint2* src_row = reinterpret_cast<const uint2*>(src + (bc * H + h) * W);
  int4* dst_row0 =
      reinterpret_cast<int4*>(dst + (bc * (2 * H) + 2 * h) * (2 * W));
  int4* dst_row1 =
      reinterpret_cast<int4*>(dst + (bc * (2 * H) + 2 * h + 1) * (2 * W));
  for (int64_t col = static_cast<int64_t>(threadIdx.x); col < W_vec;
       col += static_cast<int64_t>(blockDim.x)) {
    const uint2 v = src_row[col];
    const uint32_t a = v.x & 0xffffu;
    const uint32_t b = v.x >> 16;
    const uint32_t c = v.y & 0xffffu;
    const uint32_t d = v.y >> 16;
    int4 out;
    out.x = static_cast<int32_t>(a | (a << 16));
    out.y = static_cast<int32_t>(b | (b << 16));
    out.z = static_cast<int32_t>(c | (c << 16));
    out.w = static_cast<int32_t>(d | (d << 16));
    dst_row0[col] = out;
    dst_row1[col] = out;
  }
}

template <typename T>
__global__ void dit_vae_upsample2x_scalar_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int64_t H,
    int64_t W) {
  const int64_t h = static_cast<int64_t>(blockIdx.x);
  const int64_t bc = static_cast<int64_t>(blockIdx.y);
  const T* src_row = src + (bc * H + h) * W;
  T* dst_row0 = dst + (bc * (2 * H) + 2 * h) * (2 * W);
  T* dst_row1 = dst + (bc * (2 * H) + 2 * h + 1) * (2 * W);
  for (int64_t w = static_cast<int64_t>(threadIdx.x); w < W;
       w += static_cast<int64_t>(blockDim.x)) {
    const T val = src_row[w];
    dst_row0[2 * w] = val;
    dst_row0[2 * w + 1] = val;
    dst_row1[2 * w] = val;
    dst_row1[2 * w + 1] = val;
  }
}

template <bool SameRow>
__global__ void dit_vae_dup_up2x_add_bf16_vec_kernel(
    __mt_bfloat16* __restrict__ dst,
    const __mt_bfloat16* __restrict__ src,
    int32_t C_in,
    int32_t C_out,
    int32_t H,
    int32_t W,
    int32_t factor_t,
    int32_t repeats) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t bc_out = static_cast<int32_t>(blockIdx.y);
  const int32_t b = bc_out / C_out;
  const int32_t c_out = bc_out - b * C_out;

  const int32_t base_idx = (c_out * factor_t + factor_t - 1) * 4;
  const int32_t c00 = base_idx / repeats;
  const int32_t c10 = SameRow ? c00 : ((base_idx + 2) / repeats);

  const int32_t W_vec = W >> 2;
  const bf16x4_t* s00_v = reinterpret_cast<const bf16x4_t*>(
      src + (static_cast<int64_t>(b * C_in + c00) * H + h) * W);
  const bf16x4_t* s10_v = reinterpret_cast<const bf16x4_t*>(
      src + (static_cast<int64_t>(b * C_in + c10) * H + h) * W);
  bf16x8_t* d0_v = reinterpret_cast<bf16x8_t*>(
      dst + (static_cast<int64_t>(bc_out) * (2 * H) + 2 * h) * (2 * W));
  bf16x8_t* d1_v = reinterpret_cast<bf16x8_t*>(
      dst + (static_cast<int64_t>(bc_out) * (2 * H) + 2 * h + 1) * (2 * W));

  for (int32_t col = static_cast<int32_t>(threadIdx.x); col < W_vec;
       col += static_cast<int32_t>(blockDim.x)) {
    const f32x4_t sv0 = __builtin_convertvector(s00_v[col], f32x4_t);
    const f32x8_t add0 = {
        sv0[0], sv0[0], sv0[1], sv0[1], sv0[2], sv0[2], sv0[3], sv0[3]};
    const f32x8_t dv0 = __builtin_convertvector(d0_v[col], f32x8_t) + add0;
    store_b128_slc_new(&d0_v[col], __builtin_convertvector(dv0, bf16x8_t));

    if constexpr (SameRow) {
      const f32x8_t dv1 = __builtin_convertvector(d1_v[col], f32x8_t) + add0;
      store_b128_slc_new(&d1_v[col], __builtin_convertvector(dv1, bf16x8_t));
    } else {
      const f32x4_t sv1 = __builtin_convertvector(s10_v[col], f32x4_t);
      const f32x8_t add1 = {
          sv1[0], sv1[0], sv1[1], sv1[1], sv1[2], sv1[2], sv1[3], sv1[3]};
      const f32x8_t dv1 = __builtin_convertvector(d1_v[col], f32x8_t) + add1;
      store_b128_slc_new(&d1_v[col], __builtin_convertvector(dv1, bf16x8_t));
    }
  }
}

__global__ void dit_vae_dup_up2x_add_bf16_scalar_kernel(
    __mt_bfloat16* __restrict__ dst,
    const __mt_bfloat16* __restrict__ src,
    int32_t C_in,
    int32_t C_out,
    int32_t H,
    int32_t W,
    int32_t factor_t,
    int32_t repeats) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t bc_out = static_cast<int32_t>(blockIdx.y);
  const int32_t b = bc_out / C_out;
  const int32_t c_out = bc_out - b * C_out;

  const int32_t base_idx = (c_out * factor_t + factor_t - 1) * 4;
  const int32_t c00 = base_idx / repeats;
  const int32_t c01 = (base_idx + 1) / repeats;
  const int32_t c10 = (base_idx + 2) / repeats;
  const int32_t c11 = (base_idx + 3) / repeats;

  const __mt_bfloat16* s00 =
      src + (static_cast<int64_t>(b * C_in + c00) * H + h) * W;
  const __mt_bfloat16* s01 =
      src + (static_cast<int64_t>(b * C_in + c01) * H + h) * W;
  const __mt_bfloat16* s10 =
      src + (static_cast<int64_t>(b * C_in + c10) * H + h) * W;
  const __mt_bfloat16* s11 =
      src + (static_cast<int64_t>(b * C_in + c11) * H + h) * W;

  __mt_bfloat16* d0 =
      dst + (static_cast<int64_t>(bc_out) * (2 * H) + 2 * h) * (2 * W);
  __mt_bfloat16* d1 =
      dst + (static_cast<int64_t>(bc_out) * (2 * H) + 2 * h + 1) * (2 * W);

  for (int32_t w = static_cast<int32_t>(threadIdx.x); w < W;
       w += static_cast<int32_t>(blockDim.x)) {
    d0[2 * w] = __float2bfloat16_rn(__bfloat162float(d0[2 * w]) +
                                    __bfloat162float(s00[w]));
    d0[2 * w + 1] = __float2bfloat16_rn(__bfloat162float(d0[2 * w + 1]) +
                                        __bfloat162float(s01[w]));
    d1[2 * w] = __float2bfloat16_rn(__bfloat162float(d1[2 * w]) +
                                    __bfloat162float(s10[w]));
    d1[2 * w + 1] = __float2bfloat16_rn(__bfloat162float(d1[2 * w + 1]) +
                                        __bfloat162float(s11[w]));
  }
}

__global__ void dit_vae_dup_upsample2x_add_fp32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int32_t C_in,
    int32_t C_out,
    int32_t H,
    int32_t W,
    int32_t factor_t,
    int32_t repeats) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t bc_out = static_cast<int32_t>(blockIdx.y);
  const int32_t b = bc_out / C_out;
  const int32_t c_out = bc_out - b * C_out;

  const int32_t base_idx = (c_out * factor_t + factor_t - 1) * 4;
  const int32_t c00 = base_idx / repeats;
  const int32_t c01 = (base_idx + 1) / repeats;
  const int32_t c10 = (base_idx + 2) / repeats;
  const int32_t c11 = (base_idx + 3) / repeats;

  const float* s00 = src + (static_cast<int64_t>(b * C_in + c00) * H + h) * W;
  const float* s01 = src + (static_cast<int64_t>(b * C_in + c01) * H + h) * W;
  const float* s10 = src + (static_cast<int64_t>(b * C_in + c10) * H + h) * W;
  const float* s11 = src + (static_cast<int64_t>(b * C_in + c11) * H + h) * W;

  float* d0 = dst + (static_cast<int64_t>(bc_out) * (2 * H) + 2 * h) * (2 * W);
  float* d1 =
      dst + (static_cast<int64_t>(bc_out) * (2 * H) + 2 * h + 1) * (2 * W);

  for (int32_t w = static_cast<int32_t>(threadIdx.x); w < W;
       w += static_cast<int32_t>(blockDim.x)) {
    d0[2 * w] += s00[w];
    d0[2 * w + 1] += s01[w];
    d1[2 * w] += s10[w];
    d1[2 * w + 1] += s11[w];
  }
}


__device__ __forceinline__ float vae_fast_silu(float x) {
  const float cx = fmaxf(x, -88.0f);
  return cx * __frcp_rn(1.0f + __expf(-cx));
}

// 2D coalesced ChannelNorm (+ optional SiLU):
// blockDim.x = 32 (1 coalesced warp along HW_vec), blockDim.y = kCSplit (4 or 8)
// Each thread handles kVec BF16 pixels (2 or 8) and C / kCSplit channels.
// Guarantees >=64 active blocks even at 64x64 (C=1152) and full 128B-512B coalescing!
template <int32_t kCSplit, bool ApplySiLU>
__global__ void dit_vae_channel_norm_bf16_vec8_2d_kernel(
    const __mt_bfloat16* __restrict__ src,
    const __mt_bfloat16* __restrict__ gamma,
    __mt_bfloat16* __restrict__ dst,
    int32_t C,
    int64_t HW_vec,
    float scale) {
  extern __shared__ float smem[];
  float* s_sg = smem;                              // C floats
  float* s_sq = smem + ((C + 7) & ~7);             // kCSplit * 32 * 8 floats

  const int32_t tx = static_cast<int32_t>(threadIdx.x);  // 0..31
  const int32_t ty = static_cast<int32_t>(threadIdx.y);  // 0..kCSplit-1
  const int32_t lin_tid = ty * 32 + tx;
  const int32_t total_threads = kCSplit * 32;
  for (int32_t c = lin_tid; c < C; c += total_threads) {
    s_sg[c] = scale * __bfloat162float(gamma[c]);
  }
  __syncthreads();

  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int64_t hw_idx = static_cast<int64_t>(blockIdx.x) * 32 + tx;
  const bool valid = hw_idx < HW_vec;

  const bf16x8_t* x_b =
      reinterpret_cast<const bf16x8_t*>(src) + b * static_cast<int64_t>(C) * HW_vec;
  bf16x8_t* y_b =
      reinterpret_cast<bf16x8_t*>(dst) + b * static_cast<int64_t>(C) * HW_vec;

  f32x8_t sq = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (valid) {
    for (int32_t c = ty; c < C; c += kCSplit) {
      const f32x8_t v = __builtin_convertvector(
          x_b[static_cast<int64_t>(c) * HW_vec + hw_idx], f32x8_t);
      sq = sq + v * v;
    }
  }

  float* slot = s_sq + (ty * 32 + tx) * 8;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    slot[k] = sq[k];
  }
  __syncthreads();

  f32x8_t tot_sq = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int32_t r = 0; r < kCSplit; ++r) {
    const float* rslot = s_sq + (r * 32 + tx) * 8;
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      tot_sq[k] += rslot[k];
    }
  }

  f32x8_t inv_norm;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    inv_norm[k] = __frcp_rn(fmaxf(sqrtf(tot_sq[k]), 1.0e-12f));
  }

  if (valid) {
    for (int32_t c = ty; c < C; c += kCSplit) {
      const int64_t off = static_cast<int64_t>(c) * HW_vec + hw_idx;
      const f32x8_t v = __builtin_convertvector(x_b[off], f32x8_t);
      f32x8_t out_f = (v * inv_norm) * s_sg[c];
      if constexpr (ApplySiLU) {
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          out_f[k] = vae_fast_silu(out_f[k]);
        }
      }
      store_b128_slc_new(&y_b[off], __builtin_convertvector(out_f, bf16x8_t));
    }
  }
}

typedef __bf16 bf16x2_t __attribute__((ext_vector_type(2)));
typedef float f32x2_t __attribute__((ext_vector_type(2)));

template <int32_t kCSplit, bool ApplySiLU>
__global__ void dit_vae_channel_norm_bf16_vec2_2d_kernel(
    const __mt_bfloat16* __restrict__ src,
    const __mt_bfloat16* __restrict__ gamma,
    __mt_bfloat16* __restrict__ dst,
    int32_t C,
    int64_t HW_vec,
    float scale) {
  extern __shared__ float smem[];
  float* s_sg = smem;
  float* s_sq = smem + ((C + 7) & ~7);  // kCSplit * 32 * 2 floats

  const int32_t tx = static_cast<int32_t>(threadIdx.x);
  const int32_t ty = static_cast<int32_t>(threadIdx.y);
  const int32_t lin_tid = ty * 32 + tx;
  const int32_t total_threads = kCSplit * 32;
  for (int32_t c = lin_tid; c < C; c += total_threads) {
    s_sg[c] = scale * __bfloat162float(gamma[c]);
  }
  __syncthreads();

  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int64_t hw_idx = static_cast<int64_t>(blockIdx.x) * 32 + tx;
  const bool valid = hw_idx < HW_vec;

  const bf16x2_t* x_b =
      reinterpret_cast<const bf16x2_t*>(src) + b * static_cast<int64_t>(C) * HW_vec;
  bf16x2_t* y_b =
      reinterpret_cast<bf16x2_t*>(dst) + b * static_cast<int64_t>(C) * HW_vec;

  f32x2_t sq = {0.0f, 0.0f};
  if (valid) {
    for (int32_t c = ty; c < C; c += kCSplit) {
      const f32x2_t v = __builtin_convertvector(
          x_b[static_cast<int64_t>(c) * HW_vec + hw_idx], f32x2_t);
      sq = sq + v * v;
    }
  }
  float* slot = s_sq + (ty * 32 + tx) * 2;
  slot[0] = sq[0];
  slot[1] = sq[1];
  __syncthreads();

  float sq0 = 0.0f, sq1 = 0.0f;
#pragma unroll
  for (int32_t r = 0; r < kCSplit; ++r) {
    const float* rslot = s_sq + (r * 32 + tx) * 2;
    sq0 += rslot[0];
    sq1 += rslot[1];
  }
  const f32x2_t inv_norm = {__frcp_rn(fmaxf(sqrtf(sq0), 1.0e-12f)),
                            __frcp_rn(fmaxf(sqrtf(sq1), 1.0e-12f))};

  if (valid) {
    for (int32_t c = ty; c < C; c += kCSplit) {
      const int64_t off = static_cast<int64_t>(c) * HW_vec + hw_idx;
      const f32x2_t v = __builtin_convertvector(x_b[off], f32x2_t);
      f32x2_t out_f = (v * inv_norm) * s_sg[c];
      if constexpr (ApplySiLU) {
        out_f[0] = vae_fast_silu(out_f[0]);
        out_f[1] = vae_fast_silu(out_f[1]);
      }
      y_b[off] = __builtin_convertvector(out_f, bf16x2_t);
    }
  }
}

template <bool ApplySiLU>
__global__ void dit_vae_channel_norm_bf16_scalar_kernel(
    const __mt_bfloat16* __restrict__ src,
    const __mt_bfloat16* __restrict__ gamma,
    __mt_bfloat16* __restrict__ dst,
    int32_t C,
    int64_t HW,
    float scale) {
  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int64_t hw_idx =
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
      static_cast<int64_t>(threadIdx.x);
  if (hw_idx >= HW) {
    return;
  }
  const __mt_bfloat16* x_b = src + b * static_cast<int64_t>(C) * HW;
  __mt_bfloat16* y_b = dst + b * static_cast<int64_t>(C) * HW;
  float sq = 0.0f;
  for (int32_t c = 0; c < C; ++c) {
    const float v = __bfloat162float(x_b[static_cast<int64_t>(c) * HW + hw_idx]);
    sq += v * v;
  }
  const float inv_norm = __frcp_rn(fmaxf(sqrtf(sq), 1.0e-12f));
  for (int32_t c = 0; c < C; ++c) {
    const int64_t off = static_cast<int64_t>(c) * HW + hw_idx;
    const float v = __bfloat162float(x_b[off]);
    float out_f = (v * inv_norm) * (scale * __bfloat162float(gamma[c]));
    if constexpr (ApplySiLU) {
      out_f = vae_fast_silu(out_f);
    }
    y_b[off] = __float2bfloat16_rn(out_f);
  }
}

__device__ __forceinline__ uint8_t vae_float_to_u8(float v) {
  const float scaled = fminf(fmaxf(v * 0.5f + 0.5f, 0.0f), 1.0f) * 255.0f;
  const int32_t iv = static_cast<int32_t>(rintf(scaled));
  return static_cast<uint8_t>(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
}

template <typename ScalarT, int32_t Channels>
__global__ void dit_vae_to_rgba_u8_kernel(const ScalarT* __restrict__ src,
                                          uint8_t* __restrict__ dst,
                                          int64_t H,
                                          int64_t W) {
  const int64_t w = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t h = static_cast<int64_t>(blockIdx.y);
  const int64_t b = static_cast<int64_t>(blockIdx.z);
  if (w >= W) {
    return;
  }
  const int64_t HW = H * W;
  const int64_t hw = h * W + w;
  const ScalarT* base = src + b * Channels * HW + hw;
  auto load_f = [](ScalarT val) -> float {
    if constexpr (std::is_same_v<ScalarT, __mt_bfloat16>) {
      return __bfloat162float(val);
    } else {
      return val;
    }
  };
  const uint8_t r = vae_float_to_u8(load_f(base[0]));
  const uint8_t g = vae_float_to_u8(load_f(base[HW]));
  const uint8_t bl = vae_float_to_u8(load_f(base[2 * HW]));
  if constexpr (Channels == 4) {
    const uint8_t a = vae_float_to_u8(load_f(base[3 * HW]));
    const uint32_t packed = static_cast<uint32_t>(r) |
                            (static_cast<uint32_t>(g) << 8) |
                            (static_cast<uint32_t>(bl) << 16) |
                            (static_cast<uint32_t>(a) << 24);
    reinterpret_cast<uint32_t*>(dst)[b * HW + hw] = packed;
  } else {
    uint8_t* out = dst + (b * HW + hw) * 3;
    out[0] = r;
    out[1] = g;
    out[2] = bl;
  }
}

template <int32_t kCSplit, bool ApplySiLU>
__global__ void dit_vae_channel_norm_halo_bf16_vec2_2d_kernel(
    const __mt_bfloat16* __restrict__ src,
    const __mt_bfloat16* __restrict__ gamma,
    __mt_bfloat16* __restrict__ dst_pad,
    __mt_bfloat16* __restrict__ left_col,
    __mt_bfloat16* __restrict__ right_col,
    int32_t C,
    int64_t H,
    int64_t W,
    float scale) {
  extern __shared__ float smem[];
  float* s_sg = smem;
  float* s_sq = smem + ((C + 7) & ~7);  // kCSplit * 32 * 2 floats

  const int32_t tx = static_cast<int32_t>(threadIdx.x);
  const int32_t ty = static_cast<int32_t>(threadIdx.y);
  const int32_t lin_tid = ty * 32 + tx;
  const int32_t total_threads = kCSplit * 32;
  for (int32_t c = lin_tid; c < C; c += total_threads) {
    s_sg[c] = scale * __bfloat162float(gamma[c]);
  }
  __syncthreads();

  const int64_t W_vec = W >> 1;
  const int64_t w_idx = static_cast<int64_t>(blockIdx.x) * 32 + tx;
  const int64_t h = static_cast<int64_t>(blockIdx.y);
  const int64_t b = static_cast<int64_t>(blockIdx.z);
  const bool valid = w_idx < W_vec;
  const int64_t HW_vec = H * W_vec;
  const int64_t W_pad = W + 2;
  const int64_t HW_pad = H * W_pad;

  const bf16x2_t* x_b =
      reinterpret_cast<const bf16x2_t*>(src) + b * static_cast<int64_t>(C) * HW_vec;
  __mt_bfloat16* y_b = dst_pad + b * static_cast<int64_t>(C) * HW_pad;
  __mt_bfloat16* l_b = left_col + b * static_cast<int64_t>(C) * H;
  __mt_bfloat16* r_b = right_col + b * static_cast<int64_t>(C) * H;

  f32x2_t sq = {0.0f, 0.0f};
  if (valid) {
    const int64_t row_off = h * W_vec + w_idx;
    for (int32_t c = ty; c < C; c += kCSplit) {
      const f32x2_t v = __builtin_convertvector(
          x_b[static_cast<int64_t>(c) * HW_vec + row_off], f32x2_t);
      sq = sq + v * v;
    }
  }
  float* slot = s_sq + (ty * 32 + tx) * 2;
  slot[0] = sq[0];
  slot[1] = sq[1];
  __syncthreads();

  float sq0 = 0.0f, sq1 = 0.0f;
#pragma unroll
  for (int32_t r = 0; r < kCSplit; ++r) {
    const float* rslot = s_sq + (r * 32 + tx) * 2;
    sq0 += rslot[0];
    sq1 += rslot[1];
  }
  const f32x2_t inv_norm = {__frcp_rn(fmaxf(sqrtf(sq0), 1.0e-12f)),
                            __frcp_rn(fmaxf(sqrtf(sq1), 1.0e-12f))};

  if (valid) {
    const int64_t row_off = h * W_vec + w_idx;
    const int64_t w0 = w_idx << 1;
    const int64_t dst_row_off = h * W_pad + 1 + w0;
    const bool is_left = (w0 == 0);
    const bool is_right = (w0 + 1 == W - 1);
    for (int32_t c = ty; c < C; c += kCSplit) {
      const f32x2_t v = __builtin_convertvector(
          x_b[static_cast<int64_t>(c) * HW_vec + row_off], f32x2_t);
      f32x2_t out_f = (v * inv_norm) * s_sg[c];
      if constexpr (ApplySiLU) {
        out_f[0] = vae_fast_silu(out_f[0]);
        out_f[1] = vae_fast_silu(out_f[1]);
      }
      const __mt_bfloat16 b0 = __float2bfloat16_rn(out_f[0]);
      const __mt_bfloat16 b1 = __float2bfloat16_rn(out_f[1]);
      __mt_bfloat16* y_c = y_b + static_cast<int64_t>(c) * HW_pad + dst_row_off;
      y_c[0] = b0;
      y_c[1] = b1;
      if (is_left) {
        l_b[static_cast<int64_t>(c) * H + h] = b0;
      }
      if (is_right) {
        r_b[static_cast<int64_t>(c) * H + h] = b1;
      }
    }
  }
}

template <bool ApplySiLU>
__global__ void dit_vae_channel_norm_halo_bf16_scalar_kernel(
    const __mt_bfloat16* __restrict__ src,
    const __mt_bfloat16* __restrict__ gamma,
    __mt_bfloat16* __restrict__ dst_pad,
    __mt_bfloat16* __restrict__ left_col,
    __mt_bfloat16* __restrict__ right_col,
    int32_t C,
    int64_t H,
    int64_t W,
    float scale) {
  const int64_t w = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t h = static_cast<int64_t>(blockIdx.y);
  const int64_t b = static_cast<int64_t>(blockIdx.z);
  if (w >= W) {
    return;
  }
  const int64_t HW = H * W;
  const int64_t W_pad = W + 2;
  const int64_t HW_pad = H * W_pad;
  const __mt_bfloat16* x_b = src + b * static_cast<int64_t>(C) * HW;
  __mt_bfloat16* y_b = dst_pad + b * static_cast<int64_t>(C) * HW_pad;
  __mt_bfloat16* l_b = left_col + b * static_cast<int64_t>(C) * H;
  __mt_bfloat16* r_b = right_col + b * static_cast<int64_t>(C) * H;
  float sq = 0.0f;
  for (int32_t c = 0; c < C; ++c) {
    const float v = __bfloat162float(x_b[static_cast<int64_t>(c) * HW + h * W + w]);
    sq += v * v;
  }
  const float inv_norm = __frcp_rn(fmaxf(sqrtf(sq), 1.0e-12f));
  const bool is_left = (w == 0);
  const bool is_right = (w == W - 1);
  for (int32_t c = 0; c < C; ++c) {
    const float v = __bfloat162float(x_b[static_cast<int64_t>(c) * HW + h * W + w]);
    float out_f = (v * inv_norm) * (scale * __bfloat162float(gamma[c]));
    if constexpr (ApplySiLU) {
      out_f = vae_fast_silu(out_f);
    }
    const __mt_bfloat16 bv = __float2bfloat16_rn(out_f);
    y_b[static_cast<int64_t>(c) * HW_pad + h * W_pad + 1 + w] = bv;
    if (is_left) {
      l_b[static_cast<int64_t>(c) * H + h] = bv;
    }
    if (is_right) {
      r_b[static_cast<int64_t>(c) * H + h] = bv;
    }
  }
}

__global__ void dit_vae_write_halos_inplace_bf16_kernel(
    __mt_bfloat16* __restrict__ padded,
    const __mt_bfloat16* __restrict__ left_halo,
    const __mt_bfloat16* __restrict__ right_halo,
    int64_t H,
    int64_t W_pad,
    bool has_left,
    bool has_right) {
  const int64_t h = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t bc = static_cast<int64_t>(blockIdx.y);
  if (h >= H) {
    return;
  }
  __mt_bfloat16* row = padded + (bc * H + h) * W_pad;
  const __mt_bfloat16 zero = __float2bfloat16_rn(0.0f);
  row[0] = has_left ? left_halo[bc * H + h] : zero;
  row[W_pad - 1] = has_right ? right_halo[bc * H + h] : zero;
}

__global__ void dit_vae_extract_halos_bf16_kernel(
    const __mt_bfloat16* __restrict__ src,
    __mt_bfloat16* __restrict__ left_col,
    __mt_bfloat16* __restrict__ right_col,
    int64_t H,
    int64_t W) {
  const int64_t h = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t bc = static_cast<int64_t>(blockIdx.y);
  if (h >= H) {
    return;
  }
  const __mt_bfloat16* row = src + (bc * H + h) * W;
  left_col[bc * H + h] = row[0];
  right_col[bc * H + h] = row[W - 1];
}

__global__ void dit_vae_pad_halos_bf16_kernel(
    const __mt_bfloat16* __restrict__ src,
    const __mt_bfloat16* __restrict__ left_halo,
    const __mt_bfloat16* __restrict__ right_halo,
    __mt_bfloat16* __restrict__ dst,
    int64_t H,
    int64_t W,
    int64_t W_out,
    int64_t left_off,
    bool write_left,
    bool write_right,
    bool has_left,
    bool has_right) {
  const int64_t h = static_cast<int64_t>(blockIdx.x);
  const int64_t bc = static_cast<int64_t>(blockIdx.y);
  const __mt_bfloat16* s_row = src + (bc * H + h) * W;
  __mt_bfloat16* d_row = dst + (bc * H + h) * W_out;
  for (int64_t w = static_cast<int64_t>(threadIdx.x); w < W_out;
       w += static_cast<int64_t>(blockDim.x)) {
    if (write_left && w == 0) {
      d_row[0] = has_left ? left_halo[bc * H + h] : __float2bfloat16_rn(0.0f);
    } else if (write_right && w == W_out - 1) {
      d_row[W_out - 1] =
          has_right ? right_halo[bc * H + h] : __float2bfloat16_rn(0.0f);
    } else {
      d_row[w] = s_row[w - left_off];
    }
  }
}


__global__ void dit_vae_merge_rgba_u8_kernel(const uint32_t* __restrict__ src,
                                             uint32_t* __restrict__ dst,
                                             int64_t P,
                                             int64_t H,
                                             int64_t W_loc) {
  const int64_t w = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t h = static_cast<int64_t>(blockIdx.y);
  const int64_t p = static_cast<int64_t>(blockIdx.z);
  if (w >= W_loc) {
    return;
  }
  const int64_t W_tot = P * W_loc;
  const uint32_t px = src[(p * H + h) * W_loc + w];
  dst[h * W_tot + p * W_loc + w] = px;
}

}  // namespace

torch::Tensor dit_vae_upsample2x_nearest(const torch::Tensor& input) {
  CHECK_EQ(input.dim(), 4);
  const auto x = input.contiguous();
  const int64_t B = x.size(0);
  const int64_t C = x.size(1);
  const int64_t H = x.size(2);
  const int64_t W = x.size(3);
  auto out = torch::empty({B, C, H * 2, W * 2}, x.options());
  if (B == 0 || C == 0 || H == 0 || W == 0) {
    return out;
  }
  const c10::DeviceGuard guard(x.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(x.device().index()).stream();
  const dim3 grid(static_cast<uint32_t>(H), static_cast<uint32_t>(B * C));
  if (x.scalar_type() == torch::kBFloat16) {
    if ((W & 3) == 0) {
      const int32_t threads = std::max<int32_t>(
          1, static_cast<int32_t>(std::min<int64_t>(W / 4, 256)));
      dit_vae_upsample2x_bf16_vec4_kernel<<<grid, threads, 0, stream>>>(
          reinterpret_cast<const __mt_bfloat16*>(x.data_ptr<c10::BFloat16>()),
          reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
          H,
          W);
    } else {
      const int32_t threads = std::max<int32_t>(
          1, static_cast<int32_t>(std::min<int64_t>(W, 256)));
      dit_vae_upsample2x_scalar_kernel<__mt_bfloat16>
          <<<grid, threads, 0, stream>>>(
              reinterpret_cast<const __mt_bfloat16*>(
                  x.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
              H,
              W);
    }
  } else {
    CHECK(x.scalar_type() == torch::kFloat32);
    const int32_t threads = std::max<int32_t>(
        1, static_cast<int32_t>(std::min<int64_t>(W, 256)));
    dit_vae_upsample2x_scalar_kernel<float><<<grid, threads, 0, stream>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), H, W);
  }
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}

void dit_vae_duplicate_upsample2x_add_inplace(torch::Tensor& dst,
                                              const torch::Tensor& input,
                                              int64_t factor_t) {
  CHECK_EQ(dst.dim(), 5);
  CHECK_EQ(input.dim(), 5);
  CHECK_EQ(dst.size(2), 1);
  CHECK_EQ(input.size(2), 1);
  CHECK_EQ(dst.size(0), input.size(0));
  CHECK_EQ(dst.size(3), input.size(3) * 2);
  CHECK_EQ(dst.size(4), input.size(4) * 2);
  CHECK(dst.is_contiguous());
  CHECK(dst.scalar_type() == input.scalar_type());
  CHECK(dst.device() == input.device());
  const auto x = input.contiguous();
  const int64_t B = x.size(0);
  const int64_t C_in = x.size(1);
  const int64_t C_out = dst.size(1);
  const int64_t H = x.size(3);
  const int64_t W = x.size(4);
  const int64_t factor = factor_t * 4;
  CHECK_EQ((C_out * factor) % C_in, 0);
  const int64_t repeats = (C_out * factor) / C_in;
  if (B == 0 || C_out == 0 || H == 0 || W == 0) {
    return;
  }
  const c10::DeviceGuard guard(dst.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(dst.device().index()).stream();
  const dim3 grid(static_cast<uint32_t>(H), static_cast<uint32_t>(B * C_out));
  if (dst.scalar_type() == torch::kBFloat16) {
    if ((W & 3) == 0 && (repeats % 4) == 0) {
      const int32_t threads = std::max<int32_t>(
          1, static_cast<int32_t>(std::min<int64_t>(W / 4, 256)));
      dit_vae_dup_up2x_add_bf16_vec_kernel<true><<<grid, threads, 0, stream>>>(
          reinterpret_cast<__mt_bfloat16*>(dst.data_ptr<c10::BFloat16>()),
          reinterpret_cast<const __mt_bfloat16*>(x.data_ptr<c10::BFloat16>()),
          static_cast<int32_t>(C_in),
          static_cast<int32_t>(C_out),
          static_cast<int32_t>(H),
          static_cast<int32_t>(W),
          static_cast<int32_t>(factor_t),
          static_cast<int32_t>(repeats));
    } else if ((W & 3) == 0 && (repeats % 2) == 0) {
      const int32_t threads = std::max<int32_t>(
          1, static_cast<int32_t>(std::min<int64_t>(W / 4, 256)));
      dit_vae_dup_up2x_add_bf16_vec_kernel<false><<<grid, threads, 0, stream>>>(
          reinterpret_cast<__mt_bfloat16*>(dst.data_ptr<c10::BFloat16>()),
          reinterpret_cast<const __mt_bfloat16*>(x.data_ptr<c10::BFloat16>()),
          static_cast<int32_t>(C_in),
          static_cast<int32_t>(C_out),
          static_cast<int32_t>(H),
          static_cast<int32_t>(W),
          static_cast<int32_t>(factor_t),
          static_cast<int32_t>(repeats));
    } else {
      const int32_t threads = std::max<int32_t>(
          1, static_cast<int32_t>(std::min<int64_t>(W, 256)));
      dit_vae_dup_up2x_add_bf16_scalar_kernel<<<grid, threads, 0, stream>>>(
          reinterpret_cast<__mt_bfloat16*>(dst.data_ptr<c10::BFloat16>()),
          reinterpret_cast<const __mt_bfloat16*>(x.data_ptr<c10::BFloat16>()),
          static_cast<int32_t>(C_in),
          static_cast<int32_t>(C_out),
          static_cast<int32_t>(H),
          static_cast<int32_t>(W),
          static_cast<int32_t>(factor_t),
          static_cast<int32_t>(repeats));
    }
  } else {
    CHECK(dst.scalar_type() == torch::kFloat32);
    const int32_t threads = std::max<int32_t>(
        1, static_cast<int32_t>(std::min<int64_t>(W, 256)));
    dit_vae_dup_upsample2x_add_fp32_kernel<<<grid, threads, 0, stream>>>(
        dst.data_ptr<float>(),
        x.data_ptr<float>(),
        static_cast<int32_t>(C_in),
        static_cast<int32_t>(C_out),
        static_cast<int32_t>(H),
        static_cast<int32_t>(W),
        static_cast<int32_t>(factor_t),
        static_cast<int32_t>(repeats));
  }
  C10_MUSA_CHECK(musaGetLastError());
}


torch::Tensor dit_vae_channel_norm_bf16(const torch::Tensor& input,
                                        const torch::Tensor& gamma,
                                        float scale,
                                        bool apply_silu) {
  CHECK(input.dim() == 4 || (input.dim() == 5 && input.size(2) == 1));
  CHECK(input.scalar_type() == torch::kBFloat16);
  CHECK(gamma.scalar_type() == torch::kBFloat16);
  CHECK(input.device() == gamma.device());
  const auto x = input.contiguous();
  const auto g = gamma.contiguous();
  const int64_t B = x.size(0);
  const int64_t C = x.size(1);
  CHECK_EQ(g.numel(), C);
  const int64_t HW = x.numel() / (B * C);
  auto out = torch::empty_like(x);
  if (B == 0 || C == 0 || HW == 0) {
    return out;
  }
  const c10::DeviceGuard guard(x.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(x.device().index()).stream();
  const int64_t c_padded = (C + 7) & ~7;
  if ((HW & 7) == 0 && HW >= 16384 && C <= 4096) {
    constexpr int32_t kCSplit = 4;
    const int64_t HW_vec = HW >> 3;
    const dim3 block(32u, kCSplit);
    const dim3 grid(static_cast<uint32_t>((HW_vec + 31) / 32),
                    static_cast<uint32_t>(B));
    const size_t smem =
        static_cast<size_t>(c_padded + kCSplit * 32 * 8) * sizeof(float);
    if (apply_silu) {
      dit_vae_channel_norm_bf16_vec8_2d_kernel<kCSplit, true>
          <<<grid, block, smem, stream>>>(
              reinterpret_cast<const __mt_bfloat16*>(
                  x.data_ptr<c10::BFloat16>()),
              reinterpret_cast<const __mt_bfloat16*>(
                  g.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
              static_cast<int32_t>(C),
              HW_vec,
              scale);
    } else {
      dit_vae_channel_norm_bf16_vec8_2d_kernel<kCSplit, false>
          <<<grid, block, smem, stream>>>(
              reinterpret_cast<const __mt_bfloat16*>(
                  x.data_ptr<c10::BFloat16>()),
              reinterpret_cast<const __mt_bfloat16*>(
                  g.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
              static_cast<int32_t>(C),
              HW_vec,
              scale);
    }
  } else if ((HW & 1) == 0 && C <= 4096) {
    constexpr int32_t kCSplit = 8;
    const int64_t HW_vec = HW >> 1;
    const dim3 block(32u, kCSplit);
    const dim3 grid(static_cast<uint32_t>((HW_vec + 31) / 32),
                    static_cast<uint32_t>(B));
    const size_t smem =
        static_cast<size_t>(c_padded + kCSplit * 32 * 2) * sizeof(float);
    if (apply_silu) {
      dit_vae_channel_norm_bf16_vec2_2d_kernel<kCSplit, true>
          <<<grid, block, smem, stream>>>(
              reinterpret_cast<const __mt_bfloat16*>(
                  x.data_ptr<c10::BFloat16>()),
              reinterpret_cast<const __mt_bfloat16*>(
                  g.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
              static_cast<int32_t>(C),
              HW_vec,
              scale);
    } else {
      dit_vae_channel_norm_bf16_vec2_2d_kernel<kCSplit, false>
          <<<grid, block, smem, stream>>>(
              reinterpret_cast<const __mt_bfloat16*>(
                  x.data_ptr<c10::BFloat16>()),
              reinterpret_cast<const __mt_bfloat16*>(
                  g.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
              static_cast<int32_t>(C),
              HW_vec,
              scale);
    }
  } else {
    const dim3 grid(static_cast<uint32_t>((HW + 255) / 256),
                    static_cast<uint32_t>(B));
    if (apply_silu) {
      dit_vae_channel_norm_bf16_scalar_kernel<true><<<grid, 256, 0, stream>>>(
          reinterpret_cast<const __mt_bfloat16*>(x.data_ptr<c10::BFloat16>()),
          reinterpret_cast<const __mt_bfloat16*>(g.data_ptr<c10::BFloat16>()),
          reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
          static_cast<int32_t>(C),
          HW,
          scale);
    } else {
      dit_vae_channel_norm_bf16_scalar_kernel<false><<<grid, 256, 0, stream>>>(
          reinterpret_cast<const __mt_bfloat16*>(x.data_ptr<c10::BFloat16>()),
          reinterpret_cast<const __mt_bfloat16*>(g.data_ptr<c10::BFloat16>()),
          reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
          static_cast<int32_t>(C),
          HW,
          scale);
    }
  }
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}


torch::Tensor dit_vae_to_rgba_u8(const torch::Tensor& input) {
  CHECK_EQ(input.dim(), 4);
  const int64_t B = input.size(0);
  const int64_t C = input.size(1);
  const int64_t H = input.size(2);
  const int64_t W = input.size(3);
  CHECK(C == 3 || C == 4) << "dit_vae_to_rgba_u8 expects C=3 or 4, got " << C;
  CHECK(input.scalar_type() == torch::kBFloat16 ||
        input.scalar_type() == torch::kFloat32);
  const auto x = input.contiguous();
  auto out = torch::empty(
      {B, H, W, C},
      torch::TensorOptions().dtype(torch::kUInt8).device(x.device()));
  if (B == 0 || H == 0 || W == 0) {
    return out;
  }
  const c10::DeviceGuard guard(x.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(x.device().index()).stream();
  const dim3 grid(static_cast<uint32_t>((W + 255) / 256),
                  static_cast<uint32_t>(H),
                  static_cast<uint32_t>(B));
  if (x.scalar_type() == torch::kBFloat16) {
    if (C == 4) {
      dit_vae_to_rgba_u8_kernel<__mt_bfloat16, 4><<<grid, 256, 0, stream>>>(
          reinterpret_cast<const __mt_bfloat16*>(x.data_ptr<c10::BFloat16>()),
          out.data_ptr<uint8_t>(),
          H,
          W);
    } else {
      dit_vae_to_rgba_u8_kernel<__mt_bfloat16, 3><<<grid, 256, 0, stream>>>(
          reinterpret_cast<const __mt_bfloat16*>(x.data_ptr<c10::BFloat16>()),
          out.data_ptr<uint8_t>(),
          H,
          W);
    }
  } else {
    if (C == 4) {
      dit_vae_to_rgba_u8_kernel<float, 4><<<grid, 256, 0, stream>>>(
          x.data_ptr<float>(), out.data_ptr<uint8_t>(), H, W);
    } else {
      dit_vae_to_rgba_u8_kernel<float, 3><<<grid, 256, 0, stream>>>(
          x.data_ptr<float>(), out.data_ptr<uint8_t>(), H, W);
    }
  }
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
dit_vae_channel_norm_halo_bf16(const torch::Tensor& input,
                               const torch::Tensor& gamma,
                               float scale,
                               bool apply_silu) {
  CHECK(input.dim() == 4 || (input.dim() == 5 && input.size(2) == 1));
  CHECK(input.scalar_type() == torch::kBFloat16);
  CHECK(gamma.scalar_type() == torch::kBFloat16);
  CHECK(input.device() == gamma.device());
  const auto x = (input.dim() == 5 ? input.squeeze(2) : input).contiguous();
  const auto g = gamma.contiguous();
  const int64_t B = x.size(0);
  const int64_t C = x.size(1);
  const int64_t H = x.size(2);
  const int64_t W = x.size(3);
  CHECK_EQ(g.numel(), C);
  auto padded = torch::empty({B, C, H, W + 2}, x.options());
  auto left_col = torch::empty({B, C, H, 1}, x.options());
  auto right_col = torch::empty({B, C, H, 1}, x.options());
  if (B == 0 || C == 0 || H == 0 || W == 0) {
    return {std::move(padded), std::move(left_col), std::move(right_col)};
  }
  const c10::DeviceGuard guard(x.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(x.device().index()).stream();
  const int64_t c_padded = (C + 7) & ~7;
  if ((W & 1) == 0 && C <= 4096) {
    constexpr int32_t kCSplit = 8;
    const int64_t W_vec = W >> 1;
    const dim3 block(32u, kCSplit);
    const dim3 grid(static_cast<uint32_t>((W_vec + 31) / 32),
                    static_cast<uint32_t>(H),
                    static_cast<uint32_t>(B));
    const size_t smem =
        static_cast<size_t>(c_padded + kCSplit * 32 * 2) * sizeof(float);
    if (apply_silu) {
      dit_vae_channel_norm_halo_bf16_vec2_2d_kernel<kCSplit, true>
          <<<grid, block, smem, stream>>>(
              reinterpret_cast<const __mt_bfloat16*>(
                  x.data_ptr<c10::BFloat16>()),
              reinterpret_cast<const __mt_bfloat16*>(
                  g.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(
                  padded.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(
                  left_col.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(
                  right_col.data_ptr<c10::BFloat16>()),
              static_cast<int32_t>(C),
              H,
              W,
              scale);
    } else {
      dit_vae_channel_norm_halo_bf16_vec2_2d_kernel<kCSplit, false>
          <<<grid, block, smem, stream>>>(
              reinterpret_cast<const __mt_bfloat16*>(
                  x.data_ptr<c10::BFloat16>()),
              reinterpret_cast<const __mt_bfloat16*>(
                  g.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(
                  padded.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(
                  left_col.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(
                  right_col.data_ptr<c10::BFloat16>()),
              static_cast<int32_t>(C),
              H,
              W,
              scale);
    }
  } else {
    const dim3 grid(static_cast<uint32_t>((W + 255) / 256),
                    static_cast<uint32_t>(H),
                    static_cast<uint32_t>(B));
    if (apply_silu) {
      dit_vae_channel_norm_halo_bf16_scalar_kernel<true>
          <<<grid, 256, 0, stream>>>(
              reinterpret_cast<const __mt_bfloat16*>(
                  x.data_ptr<c10::BFloat16>()),
              reinterpret_cast<const __mt_bfloat16*>(
                  g.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(
                  padded.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(
                  left_col.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(
                  right_col.data_ptr<c10::BFloat16>()),
              static_cast<int32_t>(C),
              H,
              W,
              scale);
    } else {
      dit_vae_channel_norm_halo_bf16_scalar_kernel<false>
          <<<grid, 256, 0, stream>>>(
              reinterpret_cast<const __mt_bfloat16*>(
                  x.data_ptr<c10::BFloat16>()),
              reinterpret_cast<const __mt_bfloat16*>(
                  g.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(
                  padded.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(
                  left_col.data_ptr<c10::BFloat16>()),
              reinterpret_cast<__mt_bfloat16*>(
                  right_col.data_ptr<c10::BFloat16>()),
              static_cast<int32_t>(C),
              H,
              W,
              scale);
    }
  }
  C10_MUSA_CHECK(musaGetLastError());
  return {std::move(padded), std::move(left_col), std::move(right_col)};
}

void dit_vae_write_halos_inplace_bf16(torch::Tensor& padded,
                                      const torch::Tensor& left_halo,
                                      const torch::Tensor& right_halo,
                                      bool has_left,
                                      bool has_right) {
  CHECK_EQ(padded.dim(), 4);
  CHECK(padded.scalar_type() == torch::kBFloat16 && padded.is_contiguous());
  const int64_t B = padded.size(0);
  const int64_t C = padded.size(1);
  const int64_t H = padded.size(2);
  const int64_t W_pad = padded.size(3);
  CHECK_GE(W_pad, 2);
  if (B == 0 || C == 0 || H == 0) {
    return;
  }
  const __mt_bfloat16* l_ptr = nullptr;
  const __mt_bfloat16* r_ptr = nullptr;
  torch::Tensor l_c, r_c;
  if (has_left) {
    l_c = left_halo.contiguous();
    l_ptr = reinterpret_cast<const __mt_bfloat16*>(l_c.data_ptr<c10::BFloat16>());
  }
  if (has_right) {
    r_c = right_halo.contiguous();
    r_ptr = reinterpret_cast<const __mt_bfloat16*>(r_c.data_ptr<c10::BFloat16>());
  }
  const c10::DeviceGuard guard(padded.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(padded.device().index()).stream();
  const dim3 grid(static_cast<uint32_t>((H + 255) / 256),
                  static_cast<uint32_t>(B * C));
  dit_vae_write_halos_inplace_bf16_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<__mt_bfloat16*>(padded.data_ptr<c10::BFloat16>()),
      l_ptr,
      r_ptr,
      H,
      W_pad,
      has_left,
      has_right);
  C10_MUSA_CHECK(musaGetLastError());
}

std::pair<torch::Tensor, torch::Tensor> dit_vae_extract_halos_bf16(
    const torch::Tensor& input) {
  CHECK_EQ(input.dim(), 4);
  CHECK(input.scalar_type() == torch::kBFloat16);
  const auto x = input.contiguous();
  const int64_t B = x.size(0);
  const int64_t C = x.size(1);
  const int64_t H = x.size(2);
  const int64_t W = x.size(3);
  auto left_col = torch::empty({B, C, H, 1}, x.options());
  auto right_col = torch::empty({B, C, H, 1}, x.options());
  if (B == 0 || C == 0 || H == 0 || W == 0) {
    return {std::move(left_col), std::move(right_col)};
  }
  const c10::DeviceGuard guard(x.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(x.device().index()).stream();
  const dim3 grid(static_cast<uint32_t>((H + 255) / 256),
                  static_cast<uint32_t>(B * C));
  dit_vae_extract_halos_bf16_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(x.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(left_col.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(right_col.data_ptr<c10::BFloat16>()),
      H,
      W);
  C10_MUSA_CHECK(musaGetLastError());
  return {std::move(left_col), std::move(right_col)};
}

torch::Tensor dit_vae_pad_halos_bf16(const torch::Tensor& input,
                                     const torch::Tensor& left_halo,
                                     const torch::Tensor& right_halo,
                                     bool has_left,
                                     bool has_right,
                                     bool pad_missing_zeros) {
  CHECK_EQ(input.dim(), 4);
  CHECK(input.scalar_type() == torch::kBFloat16);
  const auto x = input.contiguous();
  const int64_t B = x.size(0);
  const int64_t C = x.size(1);
  const int64_t H = x.size(2);
  const int64_t W = x.size(3);
  const bool write_left = pad_missing_zeros || has_left;
  const bool write_right = pad_missing_zeros || has_right;
  const int64_t left_off = write_left ? 1 : 0;
  const int64_t W_out = W + left_off + (write_right ? 1 : 0);
  auto out = torch::empty({B, C, H, W_out}, x.options());
  if (B == 0 || C == 0 || H == 0 || W == 0) {
    return out;
  }
  const __mt_bfloat16* l_ptr = nullptr;
  const __mt_bfloat16* r_ptr = nullptr;
  torch::Tensor l_c, r_c;
  if (has_left) {
    l_c = left_halo.contiguous();
    l_ptr = reinterpret_cast<const __mt_bfloat16*>(l_c.data_ptr<c10::BFloat16>());
  }
  if (has_right) {
    r_c = right_halo.contiguous();
    r_ptr = reinterpret_cast<const __mt_bfloat16*>(r_c.data_ptr<c10::BFloat16>());
  }
  const c10::DeviceGuard guard(x.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(x.device().index()).stream();
  const int32_t threads = static_cast<int32_t>(std::min<int64_t>(W_out, 256));
  const dim3 grid(static_cast<uint32_t>(H), static_cast<uint32_t>(B * C));
  dit_vae_pad_halos_bf16_kernel<<<grid, threads, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(x.data_ptr<c10::BFloat16>()),
      l_ptr,
      r_ptr,
      reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
      H,
      W,
      W_out,
      left_off,
      write_left,
      write_right,
      has_left,
      has_right);
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}


torch::Tensor dit_vae_merge_rgba_u8(const torch::Tensor& gathered_stripes) {
  CHECK_EQ(gathered_stripes.dim(), 5);
  CHECK_EQ(gathered_stripes.size(1), 1);
  CHECK_EQ(gathered_stripes.size(4), 4);
  CHECK(gathered_stripes.scalar_type() == torch::kUInt8 &&
        gathered_stripes.is_contiguous());
  const int64_t P = gathered_stripes.size(0);
  const int64_t H = gathered_stripes.size(2);
  const int64_t W_loc = gathered_stripes.size(3);
  auto out = torch::empty({1, H, P * W_loc, 4}, gathered_stripes.options());
  if (P == 0 || H == 0 || W_loc == 0) {
    return out;
  }
  const dim3 grid(static_cast<uint32_t>((W_loc + 255) / 256),
                  static_cast<uint32_t>(H),
                  static_cast<uint32_t>(P));
  const c10::DeviceGuard guard(gathered_stripes.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(gathered_stripes.device().index())
          .stream();
  dit_vae_merge_rgba_u8_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(gathered_stripes.data_ptr<uint8_t>()),
      reinterpret_cast<uint32_t*>(out.data_ptr<uint8_t>()),
      P,
      H,
      W_loc);
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}

}  // namespace xllm::kernel::musa
