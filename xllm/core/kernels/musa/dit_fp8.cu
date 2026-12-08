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
#include <ATen/cuda/CUDAContext.h>
#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_fp8.h>
#include <torch_musa/csrc/core/MUSAException.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include "core/kernels/musa/dit_fp8.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kThreads = 256;
constexpr int32_t kWarp = 32;
constexpr int32_t kValues = 8;
constexpr float kMaxFp8 = 448.0f;

__device__ __forceinline__ float warp_absmax(float value) {
#pragma unroll
  for (int32_t offset = kWarp / 2; offset != 0; offset /= 2) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset, kWarp));
  }
  return value;
}

template <int32_t Width, bool SwiGlu>
__global__ void dit_quantize_fp8_per_row_kernel(
    const __mt_bfloat16* __restrict__ input,
    uint64_t* __restrict__ output,
    float* __restrict__ scales) {
  constexpr int32_t kVectorGroups = Width / (kThreads * kValues);
  const int64_t row = blockIdx.x;
  const int32_t lane = threadIdx.x;
  const __mt_bfloat16* source = input + row * Width * (SwiGlu ? 2 : 1);
  int4 cached[kVectorGroups];
  float peak = 0.0f;
#pragma unroll
  for (int32_t group = 0; group < kVectorGroups; ++group) {
    const int32_t offset = (group * kThreads + lane) * kValues;
    cached[group] = *reinterpret_cast<const int4*>(source + offset);
    auto* values = reinterpret_cast<__mt_bfloat16*>(&cached[group]);
    if constexpr (SwiGlu) {
      const int4 up = *reinterpret_cast<const int4*>(source + Width + offset);
      const auto* up_values = reinterpret_cast<const __mt_bfloat16*>(&up);
#pragma unroll
      for (int32_t i = 0; i < kValues; ++i) {
        const float gate = __bfloat162float(values[i]);
        const auto activated = __float2bfloat16_rn(gate / (1.0f + expf(-gate)));
        values[i] = __float2bfloat16_rn(__bfloat162float(activated) *
                                        __bfloat162float(up_values[i]));
      }
    }
#pragma unroll
    for (int32_t i = 0; i < kValues; ++i) {
      peak = fmaxf(peak, fabsf(__bfloat162float(values[i])));
    }
  }
  __shared__ float warp_peaks[kThreads / kWarp];
  __shared__ float inv_scale;
  peak = warp_absmax(peak);
  if (lane % kWarp == 0) {
    warp_peaks[lane / kWarp] = peak;
  }
  __syncthreads();
  if (lane < kWarp) {
    const float row_peak =
        warp_absmax(lane < kThreads / kWarp ? warp_peaks[lane] : 0.0f);
    if (lane == 0) {
      const float scale = fmaxf(row_peak / kMaxFp8, 1.0e-12f);
      scales[row] = scale;
      inv_scale = 1.0f / scale;
    }
  }
  __syncthreads();
#pragma unroll
  for (int32_t group = 0; group < kVectorGroups; ++group) {
    const auto* values = reinterpret_cast<const __mt_bfloat16*>(&cached[group]);
    const float4 left = make_float4(__bfloat162float(values[0]) * inv_scale,
                                    __bfloat162float(values[1]) * inv_scale,
                                    __bfloat162float(values[2]) * inv_scale,
                                    __bfloat162float(values[3]) * inv_scale);
    const float4 right = make_float4(__bfloat162float(values[4]) * inv_scale,
                                     __bfloat162float(values[5]) * inv_scale,
                                     __bfloat162float(values[6]) * inv_scale,
                                     __bfloat162float(values[7]) * inv_scale);
    const uint32_t lo = static_cast<uint32_t>(
        __musa_cvt_float4_to_fp8x4(left, __MT_SATFINITE, __MT_E4M3));
    const uint32_t hi = static_cast<uint32_t>(
        __musa_cvt_float4_to_fp8x4(right, __MT_SATFINITE, __MT_E4M3));
    output[row * (Width / kValues) + group * kThreads + lane] =
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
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
    dit_quantize_fp8_per_row_kernel<12288, true>
        <<<rows, kThreads, 0, stream>>>(source, destination, scales);
  } else if (width == 12288) {
    dit_quantize_fp8_per_row_kernel<12288, false>
        <<<rows, kThreads, 0, stream>>>(source, destination, scales);
  } else {
    dit_quantize_fp8_per_row_kernel<4096, false>
        <<<rows, kThreads, 0, stream>>>(source, destination, scales);
  }
  C10_MUSA_CHECK(musaGetLastError());
  return {std::move(output), std::move(scale)};
}

}  // namespace xllm::kernel::musa
