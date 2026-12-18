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

#pragma once

#include <c10/util/BFloat16.h>
#include <c10/util/Float8_e4m3fn.h>
#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <torch/torch.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace xllm::kernel::musa::v13_detail {

__host__ __device__ __forceinline__ float w5l_to_f32(c10::BFloat16 b) {
#if defined(__MUSA_ARCH__)
  uint16_t raw;
  memcpy(&raw, &b, sizeof(raw));
  return __uint_as_float(static_cast<uint32_t>(raw) << 16);
#else
  return static_cast<float>(b);
#endif
}

__host__ __device__ __forceinline__ float w5l_to_f32(c10::Float8_e4m3fn q) {
  return static_cast<float>(q);
}

__host__ __device__ __forceinline__ float w5l_to_f32(int32_t v) {
  return static_cast<float>(v);
}

__host__ __device__ __forceinline__ float w5l_to_f32(int64_t v) {
  return static_cast<float>(v);
}

__host__ __device__ __forceinline__ float w5l_to_f32(uint32_t v) {
  return static_cast<float>(v);
}

__host__ __device__ __forceinline__ float w5l_to_f32(size_t v) {
  return static_cast<float>(v);
}

__host__ __device__ __forceinline__ float w5l_to_f32(float v) { return v; }

__host__ __device__ __forceinline__ float w5l_to_f32(double v) {
  return static_cast<float>(v);
}

__host__ __device__ __forceinline__ c10::BFloat16 w5l_to_bf16(float f) {
#if defined(__MUSA_ARCH__)
  __mt_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t raw;
  memcpy(&raw, &b, sizeof(raw));
  return c10::BFloat16(raw, c10::BFloat16::from_bits());
#else
  return static_cast<c10::BFloat16>(f);
#endif
}

__host__ __device__ __forceinline__ c10::BFloat16 w5l_to_bf16(double d) {
  return w5l_to_bf16(static_cast<float>(d));
}

inline musaStream_t v13_current_musa_stream(const torch::Device& device) {
  return c10::musa::getCurrentMUSAStream(device.index()).stream();
}

inline void v13_check_musa_kernel_launch(const char* operation) {
  const musaError_t status = musaGetLastError();
  CHECK(status == musaSuccess)
      << operation << " failed: " << musaGetErrorString(status);
}

struct __align__(16) W5eBf16Vec8 {
  c10::BFloat16 elem[8];
};

constexpr int32_t kW5uMmaLayoutKMajor = 1;
constexpr int32_t kW5uMmaTypeBf16 = 3;

__device__ __forceinline__ void w5u_mma_bf16_m8n16k16(int32_t* acc,
                                                      const int32_t* a,
                                                      const int32_t* b) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
  __musa_wmma_m8n16k16_mma(
      acc, a, b, acc, 0, 0, 0, 0, 0, kW5uMmaLayoutKMajor, kW5uMmaTypeBf16);
#endif
}

inline bool w5u_is_mp31_device(const torch::Device& dev) {
  static const bool mp31 = [&]() {
    musaDeviceProp prop;
    if (musaGetDeviceProperties(&prop, dev.index()) != musaSuccess) {
      return false;
    }
    return prop.major == 3 && prop.minor == 1;
  }();
  return mp31;
}

__device__ __forceinline__ float w5v_bf16_round_f32(float x) {
  __mt_bfloat16 b = __float2bfloat16_rn(x);
  return __bfloat162float(b);
}

}  // namespace xllm::kernel::musa::v13_detail
