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

#include "core/kernels/musa/dit_fp8.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kWarp = 32;
constexpr int32_t kValues = 8;
constexpr float kMaxFp8 = 448.0f;

typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
typedef float f32x8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float warp_absmax(float value) {
#pragma unroll
  for (int32_t offset = kWarp / 2; offset != 0; offset /= 2) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset, kWarp));
  }
  return value;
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

__device__ __forceinline__ float fast_silu_mul(float g, float u) {
  const float cg = fmaxf(g, -88.0f);
  return (cg * __frcp_rn(1.0f + exp2f(cg * -1.4426950408889634f))) * u;
}

__device__ __forceinline__ f32x8_t swiglu_vec8(bf16x8_t gv, bf16x8_t uv) {
  const f32x8_t g = __builtin_convertvector(gv, f32x8_t);
  const f32x8_t u = __builtin_convertvector(uv, f32x8_t);
  f32x8_t r;
  r[0] = fast_silu_mul(g[0], u[0]);
  r[1] = fast_silu_mul(g[1], u[1]);
  r[2] = fast_silu_mul(g[2], u[2]);
  r[3] = fast_silu_mul(g[3], u[3]);
  r[4] = fast_silu_mul(g[4], u[4]);
  r[5] = fast_silu_mul(g[5], u[5]);
  r[6] = fast_silu_mul(g[6], u[6]);
  r[7] = fast_silu_mul(g[7], u[7]);
  return r;
}

__device__ __forceinline__ float f32x8_absmax(f32x8_t v) {
  float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                  fmaxf(fabsf(v[2]), fabsf(v[3])));
  float b = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])),
                  fmaxf(fabsf(v[6]), fabsf(v[7])));
  return fmaxf(a, b);
}

template <bool SlcNew>
__device__ __forceinline__ void store_f32x8_as_fp8(f32x8_t v,
                                                   float inv_s,
                                                   uint64_t* dst) {
  const f32x8_t q = v * inv_s;
  const float4 left = make_float4(q[0], q[1], q[2], q[3]);
  const float4 right = make_float4(q[4], q[5], q[6], q[7]);
  const uint32_t lo = static_cast<uint32_t>(
      __musa_cvt_float4_to_fp8x4(left, __MT_SATFINITE, __MT_E4M3));
  const uint32_t hi = static_cast<uint32_t>(
      __musa_cvt_float4_to_fp8x4(right, __MT_SATFINITE, __MT_E4M3));
  const uint64_t packed =
      static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
  if constexpr (SlcNew) {
    store_b64_slc_new(dst, packed);
  } else {
    *dst = packed;
  }
}

template <int32_t Width, bool SwiGlu, int32_t Threads, bool SlcNew>
__global__ void dit_quantize_fp8_per_row_kernel(
    const __mt_bfloat16* __restrict__ input,
    uint64_t* __restrict__ output,
    float* __restrict__ scales) {
  static_assert(Width % (Threads * kValues) == 0,
                "Width must be a multiple of Threads * kValues");
  constexpr int32_t kVectorGroups = Width / (Threads * kValues);
  constexpr int32_t kNumWarps = Threads / kWarp;
  const int64_t row = blockIdx.x;
  const int32_t lane = threadIdx.x;
  const bf16x8_t* src_g =
      reinterpret_cast<const bf16x8_t*>(input + row * Width * (SwiGlu ? 2 : 1));
  const bf16x8_t* src_u = reinterpret_cast<const bf16x8_t*>(
      input + row * Width * (SwiGlu ? 2 : 1) + Width);
  f32x8_t c[kVectorGroups];
  float peak = 0.0f;

  if constexpr (SwiGlu) {
    // Hoist all 128-bit vector loads before transcendental SiLU to maximize MLP.
    bf16x8_t gv[kVectorGroups];
    bf16x8_t uv[kVectorGroups];
#pragma unroll
    for (int32_t g = 0; g < kVectorGroups; ++g) {
      const int32_t idx = g * Threads + lane;
      gv[g] = src_g[idx];
      uv[g] = src_u[idx];
    }
#pragma unroll
    for (int32_t g = 0; g < kVectorGroups; ++g) {
      c[g] = swiglu_vec8(gv[g], uv[g]);
      peak = fmaxf(peak, f32x8_absmax(c[g]));
    }
  } else {
#pragma unroll
    for (int32_t g = 0; g < kVectorGroups; ++g) {
      const int32_t idx = g * Threads + lane;
      c[g] = __builtin_convertvector(src_g[idx], f32x8_t);
      peak = fmaxf(peak, f32x8_absmax(c[g]));
    }
  }

  __shared__ float warp_peaks[kNumWarps];
  __shared__ float inv_scale;
  peak = warp_absmax(peak);
  if ((lane & (kWarp - 1)) == 0) {
    warp_peaks[lane >> 5] = peak;
  }
  __syncthreads();
  if (lane < kWarp) {
    const float row_peak =
        warp_absmax(lane < kNumWarps ? warp_peaks[lane] : 0.0f);
    if (lane == 0) {
      const float scale = fmaxf(row_peak / kMaxFp8, 1.0e-12f);
      scales[row] = scale;
      inv_scale = __frcp_rn(scale);
    }
  }
  __syncthreads();
  const float inv_s = inv_scale;
  uint64_t* out_row = output + row * (Width / kValues);
#pragma unroll
  for (int32_t g = 0; g < kVectorGroups; ++g) {
    store_f32x8_as_fp8<SlcNew>(c[g], inv_s, &out_row[g * Threads + lane]);
  }
}

}  // namespace

std::pair<torch::Tensor, torch::Tensor> dit_quantize_fp8_per_row(
    const torch::Tensor& input,
    bool swiglu) {
  CHECK_EQ(input.dim(), 2);
  CHECK(input.scalar_type() == torch::kBFloat16 && input.is_contiguous());
  const int64_t width = input.size(1) / (swiglu ? 2 : 1);
  CHECK(input.size(1) == 2 * width || !swiglu);
  CHECK(width == 4096 || width == 12288);
  CHECK(!swiglu || width == 12288);
  const int64_t rows = input.size(0);
  auto output =
      torch::empty({rows, width}, input.options().dtype(torch::kFloat8_e4m3fn));
  auto scale = torch::empty({rows, 1}, input.options().dtype(torch::kFloat32));
  if (rows == 0) {
    return {std::move(output), std::move(scale)};
  }
  const c10::DeviceGuard guard(input.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(input.device().index()).stream();
  const auto* source =
      reinterpret_cast<const __mt_bfloat16*>(input.data_ptr<c10::BFloat16>());
  auto* destination = reinterpret_cast<uint64_t*>(output.data_ptr());
  auto* scales = scale.data_ptr<float>();
  if (swiglu) {
    dit_quantize_fp8_per_row_kernel<12288, true, 512, false>
        <<<rows, 512, 0, stream>>>(source, destination, scales);
  } else if (width == 12288) {
    dit_quantize_fp8_per_row_kernel<12288, false, 512, false>
        <<<rows, 512, 0, stream>>>(source, destination, scales);
  } else if (rows > 512) {
    // 64 threads (2 warps) saturates MP31 HBM at >1340 GB/s (2.03x vs T512).
    dit_quantize_fp8_per_row_kernel<4096, false, 64, true>
        <<<rows, 64, 0, stream>>>(source, destination, scales);
  } else {
    // 128 threads (4 warps) maximizes small/medium-row throughput (1.93x at 512).
    dit_quantize_fp8_per_row_kernel<4096, false, 128, false>
        <<<rows, 128, 0, stream>>>(source, destination, scales);
  }
  C10_MUSA_CHECK(musaGetLastError());
  return {std::move(output), std::move(scale)};
}

}  // namespace xllm::kernel::musa
