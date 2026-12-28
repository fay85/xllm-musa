/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <torch/torch.h>

#include <cstdint>

namespace xllm::kernel::musa::qwen4_detail {

using Bf16 = __mt_bfloat16;

constexpr int32_t kWarpThreads = 32;
constexpr int32_t kThreads = 256;
constexpr int32_t kWarps = kThreads / kWarpThreads;
constexpr int32_t kBf16PerVec = 8;

__device__ __forceinline__ float bf16_round(float value) {
  return __bfloat162float(__float2bfloat16_rn(value));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& raw, float* out) {
  out[0] = __uint_as_float(raw.x << 16);
  out[1] = __uint_as_float(raw.x & 0xffff0000u);
  out[2] = __uint_as_float(raw.y << 16);
  out[3] = __uint_as_float(raw.y & 0xffff0000u);
  out[4] = __uint_as_float(raw.z << 16);
  out[5] = __uint_as_float(raw.z & 0xffff0000u);
  out[6] = __uint_as_float(raw.w << 16);
  out[7] = __uint_as_float(raw.w & 0xffff0000u);
}

__device__ __forceinline__ void unpack_bf16x4(const uint2& raw, float* out) {
  out[0] = __uint_as_float(raw.x << 16);
  out[1] = __uint_as_float(raw.x & 0xffff0000u);
  out[2] = __uint_as_float(raw.y << 16);
  out[3] = __uint_as_float(raw.y & 0xffff0000u);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  const Bf16 ba = __float2bfloat16_rn(a);
  const Bf16 bb = __float2bfloat16_rn(b);
  const uint16_t ua = *reinterpret_cast<const uint16_t*>(&ba);
  const uint16_t ub = *reinterpret_cast<const uint16_t*>(&bb);
  return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}

__device__ __forceinline__ uint4 pack_bf16x8(const float* in) {
  return make_uint4(pack_bf16x2(in[0], in[1]),
                    pack_bf16x2(in[2], in[3]),
                    pack_bf16x2(in[4], in[5]),
                    pack_bf16x2(in[6], in[7]));
}

__device__ __forceinline__ uint2 pack_bf16x4(const float* in) {
  return make_uint2(pack_bf16x2(in[0], in[1]), pack_bf16x2(in[2], in[3]));
}

template <int32_t Rows>
__device__ __forceinline__ float warp_reduce_rows(float (&dots)[Rows],
                                                  int32_t lane) {
  static_assert(Rows > 0 && kWarpThreads % Rows == 0);
#pragma unroll
  for (int32_t active = Rows / 2; active > 0; active >>= 1) {
    const int32_t offset = active * (kWarpThreads / Rows);
    const bool upper = (lane & offset) != 0;
#pragma unroll
    for (int32_t row = 0; row < active; ++row) {
      const float first = dots[row];
      const float second = dots[row + active];
      const float neighbor =
          __shfl_xor_sync(0xffffffffu, upper ? first : second, offset);
      dots[row] = (upper ? second : first) + neighbor;
    }
  }
  float dot = dots[0];
#pragma unroll
  for (int32_t offset = kWarpThreads / Rows / 2; offset > 0; offset >>= 1) {
    dot += __shfl_xor_sync(0xffffffffu, dot, offset);
  }
  return dot;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int32_t offset = kWarpThreads / 2; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset, kWarpThreads);
  }
  return val;
}

// Single-barrier block reduction for kernels that reduce only once per CTA.
__device__ __forceinline__ float block_reduce_sum_once(float val,
                                                       float* warp_sums) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid / kWarpThreads;
  const int32_t lane = tid % kWarpThreads;
  val = warp_reduce_sum(val);
  if (lane == 0) {
    warp_sums[warp] = val;
  }
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int32_t w = 0; w < kWarps; ++w) {
    total += warp_sums[w];
  }
  return total;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* warp_sums) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid / kWarpThreads;
  const int32_t lane = tid % kWarpThreads;
  val = warp_reduce_sum(val);
  if (lane == 0) {
    warp_sums[warp] = val;
  }
  __syncthreads();
  float total = (tid < kWarps) ? warp_sums[tid] : 0.0f;
  if (warp == 0) {
#pragma unroll
    for (int32_t offset = kWarps / 2; offset > 0; offset >>= 1) {
      total += __shfl_xor_sync(0xffffffffu, total, offset, kWarpThreads);
    }
    if (lane == 0) {
      warp_sums[0] = total;
    }
  }
  __syncthreads();
  const float result = warp_sums[0];
  __syncthreads();
  return result;
}

inline bool is_16b_aligned(const torch::Tensor& tensor) {
  return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % alignof(uint4) == 0;
}

inline bool is_8b_aligned(const torch::Tensor& tensor) {
  return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % alignof(uint2) == 0;
}

inline void check_aligned_bf16(const torch::Tensor& tensor,
                               int64_t rank,
                               const char* name) {
  CHECK_EQ(tensor.dim(), rank) << name;
  CHECK_EQ(tensor.scalar_type(), torch::kBFloat16) << name;
  CHECK(is_16b_aligned(tensor)) << name << " must be 16-byte aligned";
}

}  // namespace xllm::kernel::musa::qwen4_detail
