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

}  // namespace xllm::kernel::musa
