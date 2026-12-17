#include <chrono>
#include <mutex>
/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/

#include <glog/logging.h>
#include <torch/utils.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <cstring>

#include <unordered_map>
#include <musa_fp16.h>
#include <musa_bf16.h>
#include <musa_fp8.h>
#include "core/kernels/musa/deepseek_v41/deepseek_v41_w4a8.h"
#include "core/kernels/musa/musa_kernel_utils.h"
#include "core/util/env_var.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kGroupSize = 128;
constexpr float kFp8Max = 448.0f;

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta /= 2) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, delta));
  }
  return value;
}

__global__ void count_local_routes(const int64_t* expert_ids,
                                   int32_t* counts,
                                   int32_t routes,
                                   int32_t first_expert,
                                   int32_t experts) {
  const int32_t route = blockIdx.x * blockDim.x + threadIdx.x;
  if (route < routes) {
    const int64_t expert = expert_ids[route] - first_expert;
    if (expert >= 0 && expert < experts) {
      atomicAdd(counts + expert, 1);
    }
  }
}

// The caller has replicated token activations across EP ranks, so this
// permutation is local. It does not pretend to implement DeepEP all-to-all.
// Row order may differ between launches; route_rows preserves the inverse.
__global__ void dispatch_quant_kernel(const c10::BFloat16* input,
                                      const int64_t* expert_ids,
                                      c10::Float8_e4m3fn* output,
                                      float* scales,
                                      int32_t* counts,
                                      int32_t* route_rows,
                                      int32_t hidden,
                                      int32_t topk,
                                      int32_t first_expert,
                                      int32_t experts,
                                      int32_t capacity,
                                      float static_scale) {
  const int32_t route = blockIdx.x;
  const int64_t expert = expert_ids[route] - first_expert;
  if (expert < 0 || expert >= experts) {
    if (threadIdx.x == 0) {
      route_rows[route] = -1;
    }
    return;
  }
  __shared__ int32_t row;
  if (threadIdx.x == 0) {
    row = atomicAdd(counts + expert, 1);
    route_rows[route] = row;
  }
  __syncthreads();
  const int32_t token = route / topk;
  const int32_t lane = threadIdx.x % 32;
  const int32_t warp = threadIdx.x / 32;
  const int32_t groups = hidden / kGroupSize;
  const int64_t target_row = expert * capacity + row;
  for (int32_t group = warp; group < groups; group += blockDim.x / 32) {
    float values[4];
    float maximum = 0.0f;
#pragma unroll
    for (int32_t item = 0; item < 4; ++item) {
      const int32_t column = group * kGroupSize + lane + item * 32;
      values[item] = static_cast<float>(input[token * hidden + column]);
      maximum = fmaxf(maximum, fabsf(values[item]));
    }
    const float scale = static_scale > 0.0f
                            ? static_scale
                            : fmaxf(warp_max(maximum), 1.0e-4f) / kFp8Max;
    if (scales != nullptr && lane == 0 && (static_scale == 0.0f || group == 0)) {
      scales[static_scale > 0.0f ? target_row : target_row * groups + group] =
          scale;
    }
#pragma unroll
    for (int32_t item = 0; item < 4; ++item) {
      const int32_t column = group * kGroupSize + lane + item * 32;
      const float value = fminf(kFp8Max, fmaxf(-kFp8Max, values[item] / scale));
      output[target_row * hidden + column] = c10::Float8_e4m3fn(value);
    }
  }
}

// DeepEP has already assigned unique expert slots. Do not dispatch a second
// time or read the padding; inactive experts may contain stale/NaN values.
__global__ void quant_dispatched_kernel(const c10::BFloat16* input,
                                        const int32_t* counts,
                                        c10::Float8_e4m3fn* output,
                                        float* scales,
                                        int32_t hidden,
                                        int32_t capacity,
                                        float static_scale) {
  const int32_t expert = blockIdx.z;
  const int32_t group = blockIdx.x;
  const int32_t lane = threadIdx.x;
  const int32_t groups = hidden / kGroupSize;
  for (int32_t row = threadIdx.y; row < counts[expert]; row += blockDim.y) {
    const int64_t offset = static_cast<int64_t>(expert) * capacity + row;
    float values[4];
    float maximum = 0.0f;
#pragma unroll
    for (int32_t item = 0; item < 4; ++item) {
      const int32_t column = group * kGroupSize + lane + item * 32;
      values[item] = static_cast<float>(input[offset * hidden + column]);
      maximum = fmaxf(maximum, fabsf(values[item]));
    }
    const float scale = static_scale > 0.0f
                            ? static_scale
                            : fmaxf(warp_max(maximum), 1.0e-4f) / kFp8Max;
    if (lane == 0 && (static_scale == 0.0f || group == 0)) {
      scales[static_scale > 0.0f ? offset : offset * groups + group] = scale;
    }
#pragma unroll
    for (int32_t item = 0; item < 4; ++item) {
      const int32_t column = group * kGroupSize + lane + item * 32;
      const float value = fminf(kFp8Max, fmaxf(-kFp8Max, values[item] / scale));
      output[offset * hidden + column] = c10::Float8_e4m3fn(value);
    }
  }
}

// The delivery kernel keeps SwiGLU in FP32 until FP8 quantization. Its
// group128 scale floor is 1e-10, unlike the input quantizer's 1e-4 floor.
template <bool ValidPrefix>
__global__ void swiglu_quant_kernel(const c10::BFloat16* gate_up,
                                    const int32_t* counts,
                                    c10::Float8_e4m3fn* output,
                                    float* scales,
                                    int32_t intermediate,
                                    int32_t capacity,
                                    float limit,
                                    float static_scale) {
  const int32_t expert = blockIdx.z;
  const int32_t first_row = blockIdx.y * 4 + threadIdx.y;
  const int32_t count = counts[expert];
  if (first_row >= count) {
    return;
  }
  const int32_t group = blockIdx.x;
  const int32_t lane = threadIdx.x;
  // Keep the GEMM's padded layout. The prefix path walks only rows owned
  // by this CTA. Extra row CTAs keep busy experts from serializing wide P.
  const int32_t row_end = ValidPrefix ? count : first_row + 1;
  const int32_t row_step =
      ValidPrefix ? 4 * static_cast<int32_t>(gridDim.y) : 4;
  for (int32_t row = first_row; row < row_end; row += row_step) {
    const int64_t offset = static_cast<int64_t>(expert) * capacity + row;
    float values[4];
    float maximum = 0.0f;
#pragma unroll
    for (int32_t item = 0; item < 4; ++item) {
      const int32_t column = group * kGroupSize + lane + item * 32;
      const float gate =
          fminf(static_cast<float>(gate_up[offset * 2 * intermediate + column]),
                limit);
      const float up = fminf(
          limit,
          fmaxf(
              -limit,
              static_cast<float>(
                  gate_up[offset * 2 * intermediate + intermediate + column])));
      values[item] = (gate / (1.0f + __expf(-gate))) * up;
      maximum = fmaxf(maximum, fabsf(values[item]));
    }
    const float scale = static_scale > 0.0f
                            ? static_scale
                            : fmaxf(warp_max(maximum), 1.0e-10f) / kFp8Max;
    if (lane == 0 && (static_scale == 0.0f || group == 0)) {
      scales[static_scale > 0.0f
                 ? offset
                 : offset * (intermediate / kGroupSize) + group] = scale;
    }
    const float inverse_scale = 1.0f / scale;
#pragma unroll
    for (int32_t item = 0; item < 4; ++item) {
      const int32_t column = group * kGroupSize + lane + item * 32;
      const float value =
          fminf(kFp8Max, fmaxf(-kFp8Max, values[item] * inverse_scale));
      output[offset * intermediate + column] = c10::Float8_e4m3fn(value);
    }
  }
}

// Wave 9P: blk8-interleaved fallback SwiGLU+FP8 quant kernel (when weights are blk8-interleaved
// for fused W4A8 gate_up+SwiGLU and a rare non-fused masked_gemm path runs).
template <bool ValidPrefix>
__global__ void w9p_swiglu_quant_blk8_kernel(const c10::BFloat16* __restrict__ gate_up,
                                             const int32_t* __restrict__ counts,
                                             c10::Float8_e4m3fn* __restrict__ output,
                                             float* __restrict__ scales,
                                             int32_t intermediate,
                                             int32_t capacity,
                                             float limit,
                                             float static_scale) {
  const int32_t expert = blockIdx.z;
  const int32_t first_row = blockIdx.y * 4 + threadIdx.y;
  const int32_t count = counts[expert];
  if (first_row >= count) return;
  const int32_t group = blockIdx.x;
  const int32_t lane = threadIdx.x;
  const int32_t row_end = ValidPrefix ? count : first_row + 1;
  const int32_t row_step = ValidPrefix ? 4 * static_cast<int32_t>(gridDim.y) : 4;
  for (int32_t row = first_row; row < row_end; row += row_step) {
    const int64_t offset = static_cast<int64_t>(expert) * capacity + row;
    const c10::BFloat16* row_in = gate_up + offset * 2 * intermediate;
    float values[4];
    float maximum = 0.0f;
#pragma unroll
    for (int32_t item = 0; item < 4; ++item) {
      const int32_t column = group * kGroupSize + lane + item * 32;
      const int32_t g_col = ((column >> 3) << 4) | (column & 7);
      const float gate = fminf(static_cast<float>(row_in[g_col]), limit);
      const float up = fminf(limit, fmaxf(-limit, static_cast<float>(row_in[g_col + 8])));
      values[item] = (gate / (1.0f + __expf(-gate))) * up;
      maximum = fmaxf(maximum, fabsf(values[item]));
    }
    const float scale = static_scale > 0.0f
                            ? static_scale
                            : fmaxf(warp_max(maximum), 1.0e-10f) / kFp8Max;
    if (lane == 0 && (static_scale == 0.0f || group == 0)) {
      scales[static_scale > 0.0f
                 ? offset
                 : offset * (intermediate / kGroupSize) + group] = scale;
    }
    const float inverse_scale = 1.0f / scale;
#pragma unroll
    for (int32_t item = 0; item < 4; ++item) {
      const int32_t column = group * kGroupSize + lane + item * 32;
      const float value =
          fminf(kFp8Max, fmaxf(-kFp8Max, values[item] * inverse_scale));
      output[offset * intermediate + column] = c10::Float8_e4m3fn(value);
    }
  }
}

// Wave 5S-2: Hardware __musa_cvt_float4_to_fp8x4 vectorized static-scale W4A8 quant kernels!
// Keeps FULL SM occupancy (same grid as original kernels), 1 HW inst / 4 FP8s, coalesced uint2/uint32 I/O!
__device__ __forceinline__ uint32_t w5s_cvt_f32x4_e4m3x4(
    float v0, float v1, float v2, float v3) {
  float4 f4;
  f4.x = fminf(kFp8Max, fmaxf(-kFp8Max, v0));
  f4.y = fminf(kFp8Max, fmaxf(-kFp8Max, v1));
  f4.z = fminf(kFp8Max, fmaxf(-kFp8Max, v2));
  f4.w = fminf(kFp8Max, fmaxf(-kFp8Max, v3));
  return static_cast<uint32_t>(
      __musa_cvt_float4_to_fp8x4(f4, __MT_SATFINITE, __MT_E4M3));
}

__global__ void __launch_bounds__(256) w5s_dispatch_quant_static_hw_kernel(
    const c10::BFloat16* __restrict__ input,
    const int64_t* __restrict__ expert_ids,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ route_rows,
    int32_t hidden,
    int32_t topk,
    int32_t first_expert,
    int32_t local_experts,
    int32_t capacity,
    float static_scale) {
  __shared__ int32_t shared_row;
  const int32_t route = static_cast<int32_t>(blockIdx.x);
  const int64_t local_expert = expert_ids[route] - first_expert;
  if (local_expert < 0 || local_expert >= local_experts) {
    if (threadIdx.x == 0) route_rows[route] = -1;
    return;
  }
  // W7H_2A_CAP_CLAMP: Memory-safe bounds guard when using tighter cap64 on 384-expert layers.
  if (threadIdx.x == 0) {
    const int32_t row = atomicAdd(counts + local_expert, 1);
    if (row >= capacity) {
      atomicSub(counts + local_expert, 1);
      shared_row = -1;
      route_rows[route] = -1;
    } else {
      shared_row = row;
      route_rows[route] = row;
      if (scales != nullptr) scales[local_expert * capacity + row] = static_scale;
    }
  }
  __syncthreads();
  const int32_t row = shared_row;
  if (row < 0) return;
  const int32_t token = route / topk;
  const int64_t dst_row = local_expert * capacity + row;
  const float inv_s = 1.0f / static_scale;
  if ((hidden & 7) == 0) {
    const int32_t vec8_cols = hidden >> 3;
    const uint4* src_v = reinterpret_cast<const uint4*>(
        input + static_cast<int64_t>(token) * hidden);
    uint2* dst_v = reinterpret_cast<uint2*>(output + dst_row * hidden);
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec8_cols; c += 256) {
      const uint4 iv = __ldg(src_v + c);
      const float f0 = __uint_as_float((iv.x & 0xffffu) << 16) * inv_s;
      const float f1 = __uint_as_float(iv.x & 0xffff0000u) * inv_s;
      const float f2 = __uint_as_float((iv.y & 0xffffu) << 16) * inv_s;
      const float f3 = __uint_as_float(iv.y & 0xffff0000u) * inv_s;
      const float f4 = __uint_as_float((iv.z & 0xffffu) << 16) * inv_s;
      const float f5 = __uint_as_float(iv.z & 0xffff0000u) * inv_s;
      const float f6 = __uint_as_float((iv.w & 0xffffu) << 16) * inv_s;
      const float f7 = __uint_as_float(iv.w & 0xffff0000u) * inv_s;
      uint2 ov;
      ov.x = w5s_cvt_f32x4_e4m3x4(f0, f1, f2, f3);
      ov.y = w5s_cvt_f32x4_e4m3x4(f4, f5, f6, f7);
      dst_v[c] = ov;
    }
  } else {
    const int32_t vec4_cols = hidden >> 2;
    const uint2* src_v = reinterpret_cast<const uint2*>(
        input + static_cast<int64_t>(token) * hidden);
    uint32_t* dst_v = reinterpret_cast<uint32_t*>(
        output + dst_row * hidden);
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec4_cols; c += 256) {
      const uint2 iv = __ldg(src_v + c);
      const float f0 = __uint_as_float((iv.x & 0xffffu) << 16) * inv_s;
      const float f1 = __uint_as_float(iv.x & 0xffff0000u) * inv_s;
      const float f2 = __uint_as_float((iv.y & 0xffffu) << 16) * inv_s;
      const float f3 = __uint_as_float(iv.y & 0xffff0000u) * inv_s;
      dst_v[c] = w5s_cvt_f32x4_e4m3x4(f0, f1, f2, f3);
    }
  }
}

// Wave 5V-6: Zero-free, atomic-free deterministic dispatch+quant for total_routes<=64 & local_experts<=64!
// Eliminates 43x KernelFill<int> (torch::zeros) per step!
// Wave 9I-2a: 1-Wave 60-block (48 experts + 12 non-local) Decode Dispatch + uint4 FP8 Quant!
// Replaces 72..768-block multi-wave w5v_dispatch_quant_static_hw_nozero_kernel with 1 single wave!
__global__ void __launch_bounds__(256) w9i_dispatch_quant_static_60blk_kernel(
    const c10::BFloat16* __restrict__ input,
    const int64_t* __restrict__ expert_ids,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ route_rows,
    int32_t total_routes,
    int32_t hidden,
    int32_t topk,
    int32_t first_expert,
    int32_t local_experts,
    int32_t capacity,
    float static_scale) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (b >= local_experts) {
    // Remaining blocks in the 1-wave grid mark all non-local routes with -1 in parallel!
    const int32_t helper_id = b - local_experts;
    const int32_t num_helpers = static_cast<int32_t>(gridDim.x) - local_experts;
    const int32_t step = num_helpers * 256;
    for (int32_t j = helper_id * 256 + tid; j < total_routes; j += step) {
      const int64_t le = expert_ids[j] - static_cast<int64_t>(first_expert);
      if (le < 0 || le >= static_cast<int64_t>(local_experts)) {
        route_rows[j] = -1;
      }
    }
    return;
  }

  // Block b in [0, local_experts) owns local expert b exclusively!
  __shared__ int32_t s_wcnt[8];
  __shared__ int32_t s_tok[128];
  const int64_t target_exp = static_cast<int64_t>(first_expert + b);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const uint32_t lane_lt_mask = (1u << lane) - 1u;
  int32_t base_row = 0;
  const int32_t n_iters = (total_routes + 255) >> 8;

  for (int32_t it = 0; it < n_iters; ++it) {
    const int32_t j = (it << 8) + tid;
    const bool hit = (j < total_routes && expert_ids[j] == target_exp);
    const uint32_t m = __ballot_sync(0xffffffffu, hit);
    if (lane == 0) s_wcnt[warp] = __popc(m);
    __syncthreads();
    int32_t w_off = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) w_off += s_wcnt[w];
    }
    if (hit) {
      const int32_t row = base_row + w_off + __popc(m & lane_lt_mask);
      route_rows[j] = row;
      if (scales != nullptr) scales[static_cast<int64_t>(b) * capacity + row] = static_scale;
      if (row < 128) s_tok[row] = j / topk;
    }
    int32_t iter_tot = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3] +
                       s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
    base_row += iter_tot;
    __syncthreads();
  }
  if (tid == 0) counts[b] = base_row;
  if (base_row == 0) return;

  const float inv_s = 1.0f / static_scale;
  const int32_t vec8_cols = hidden >> 3;
  for (int32_t row = 0; row < base_row; ++row) {
    const int32_t token = s_tok[row];
    const int64_t dst_row = static_cast<int64_t>(b) * capacity + row;
    const uint4* src_v = reinterpret_cast<const uint4*>(
        input + static_cast<int64_t>(token) * hidden);
    uint2* dst_v = reinterpret_cast<uint2*>(
        output + dst_row * hidden);
    for (int32_t c = tid; c < vec8_cols; c += 256) {
      const uint4 iv = __ldg(src_v + c);
      const float f0 = __uint_as_float((iv.x & 0xffffu) << 16) * inv_s;
      const float f1 = __uint_as_float(iv.x & 0xffff0000u) * inv_s;
      const float f2 = __uint_as_float((iv.y & 0xffffu) << 16) * inv_s;
      const float f3 = __uint_as_float(iv.y & 0xffff0000u) * inv_s;
      const float f4 = __uint_as_float((iv.z & 0xffffu) << 16) * inv_s;
      const float f5 = __uint_as_float(iv.z & 0xffff0000u) * inv_s;
      const float f6 = __uint_as_float((iv.w & 0xffffu) << 16) * inv_s;
      const float f7 = __uint_as_float(iv.w & 0xffff0000u) * inv_s;
      uint2 ov;
      ov.x = w5s_cvt_f32x4_e4m3x4(f0, f1, f2, f3);
      ov.y = w5s_cvt_f32x4_e4m3x4(f4, f5, f6, f7);
      dst_v[c] = ov;
    }
  }
}

// Wave 9I-2b: 1-Wave 48-block (1 blk/expert) SwiGLU + FP8 Quant!
// ZERO smem, ZERO syncthreads, ZERO prefix-sum/binary-search, uint4 loads + uint2 stores + __frcp_rn!
__global__ void __launch_bounds__(256) w9i_swiglu_quant_48blk_kernel(
    const c10::BFloat16* __restrict__ gate_up,
    const int32_t* __restrict__ counts,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t intermediate,
    int32_t capacity,
    float limit,
    float static_scale) {
  const int32_t expert = static_cast<int32_t>(blockIdx.x);
  int32_t count = counts[expert];
  if (count <= 0) return;
  if (count > capacity) count = capacity;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float inv_s = 1.0f / static_scale;
  const int32_t vec8_inter = intermediate >> 3;

  for (int32_t row = 0; row < count; ++row) {
    const int64_t offset = static_cast<int64_t>(expert) * capacity + row;
    if (tid == 0) scales[offset] = static_scale;
    const uint4* g_ptr = reinterpret_cast<const uint4*>(
        gate_up + offset * 2 * intermediate);
    const uint4* u_ptr = g_ptr + vec8_inter;
    uint2* out_v = reinterpret_cast<uint2*>(output + offset * intermediate);
    for (int32_t c = tid; c < vec8_inter; c += 256) {
      const uint4 gv = __ldg(g_ptr + c);
      const uint4 uv = __ldg(u_ptr + c);
      const float g0 = fminf(__uint_as_float((gv.x & 0xffffu) << 16), limit);
      const float g1 = fminf(__uint_as_float(gv.x & 0xffff0000u), limit);
      const float g2 = fminf(__uint_as_float((gv.y & 0xffffu) << 16), limit);
      const float g3 = fminf(__uint_as_float(gv.y & 0xffff0000u), limit);
      const float g4 = fminf(__uint_as_float((gv.z & 0xffffu) << 16), limit);
      const float g5 = fminf(__uint_as_float(gv.z & 0xffff0000u), limit);
      const float g6 = fminf(__uint_as_float((gv.w & 0xffffu) << 16), limit);
      const float g7 = fminf(__uint_as_float(gv.w & 0xffff0000u), limit);
      const float u0 = fminf(limit, fmaxf(-limit, __uint_as_float((uv.x & 0xffffu) << 16)));
      const float u1 = fminf(limit, fmaxf(-limit, __uint_as_float(uv.x & 0xffff0000u)));
      const float u2 = fminf(limit, fmaxf(-limit, __uint_as_float((uv.y & 0xffffu) << 16)));
      const float u3 = fminf(limit, fmaxf(-limit, __uint_as_float(uv.y & 0xffff0000u)));
      const float u4 = fminf(limit, fmaxf(-limit, __uint_as_float((uv.z & 0xffffu) << 16)));
      const float u5 = fminf(limit, fmaxf(-limit, __uint_as_float(uv.z & 0xffff0000u)));
      const float u6 = fminf(limit, fmaxf(-limit, __uint_as_float((uv.w & 0xffffu) << 16)));
      const float u7 = fminf(limit, fmaxf(-limit, __uint_as_float(uv.w & 0xffff0000u)));
      const float v0 = (g0 * __frcp_rn(1.0f + __expf(-g0))) * u0 * inv_s;
      const float v1 = (g1 * __frcp_rn(1.0f + __expf(-g1))) * u1 * inv_s;
      const float v2 = (g2 * __frcp_rn(1.0f + __expf(-g2))) * u2 * inv_s;
      const float v3 = (g3 * __frcp_rn(1.0f + __expf(-g3))) * u3 * inv_s;
      const float v4 = (g4 * __frcp_rn(1.0f + __expf(-g4))) * u4 * inv_s;
      const float v5 = (g5 * __frcp_rn(1.0f + __expf(-g5))) * u5 * inv_s;
      const float v6 = (g6 * __frcp_rn(1.0f + __expf(-g6))) * u6 * inv_s;
      const float v7 = (g7 * __frcp_rn(1.0f + __expf(-g7))) * u7 * inv_s;
      uint2 ov;
      ov.x = w5s_cvt_f32x4_e4m3x4(v0, v1, v2, v3);
      ov.y = w5s_cvt_f32x4_e4m3x4(v4, v5, v6, v7);
      out_v[c] = ov;
    }
  }
}

// Wave 9I-2c: 1-Wave 60-block Prefill FP8 Compact Dispatch (zero atomics, zero 2712-block waves!)
__global__ void __launch_bounds__(256) w9i_dispatch_fp8_60blk_kernel(
    const c10::Float8_e4m3fn* __restrict__ input,
    const int64_t* __restrict__ expert_ids,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ route_rows,
    int32_t total_routes,
    int32_t hidden,
    int32_t topk,
    int32_t first_expert,
    int32_t local_experts,
    int32_t capacity,
    float static_scale) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (b >= local_experts) {
    const int32_t helper_id = b - local_experts;
    const int32_t num_helpers = static_cast<int32_t>(gridDim.x) - local_experts;
    const int32_t step = num_helpers * 256;
    for (int32_t j = helper_id * 256 + tid; j < total_routes; j += step) {
      const int64_t le = expert_ids[j] - static_cast<int64_t>(first_expert);
      if (le < 0 || le >= static_cast<int64_t>(local_experts)) {
        route_rows[j] = -1;
      }
    }
    return;
  }

  __shared__ int32_t s_wcnt[8];
  __shared__ int32_t s_tok[768];
  const int64_t target_exp = static_cast<int64_t>(first_expert + b);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const uint32_t lane_lt_mask = (1u << lane) - 1u;
  int32_t base_row = 0;
  const int32_t n_iters = (total_routes + 255) >> 8;

  for (int32_t it = 0; it < n_iters; ++it) {
    const int32_t j = (it << 8) + tid;
    const bool hit = (j < total_routes && expert_ids[j] == target_exp);
    const uint32_t m = __ballot_sync(0xffffffffu, hit);
    if (lane == 0) s_wcnt[warp] = __popc(m);
    __syncthreads();
    int32_t w_off = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) w_off += s_wcnt[w];
    }
    if (hit) {
      const int32_t row = base_row + w_off + __popc(m & lane_lt_mask);
      route_rows[j] = row;
      if (row < capacity) {
        if (scales != nullptr) scales[static_cast<int64_t>(b) * capacity + row] = static_scale;
        if (row < 768) s_tok[row] = j / topk;
      }
    }
    int32_t iter_tot = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3] +
                       s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
    base_row += iter_tot;
    __syncthreads();
  }
  if (tid == 0) counts[b] = base_row;
  if (base_row == 0) return;

  const int32_t vec16 = hidden >> 4;
  for (int32_t row = 0; row < base_row; ++row) {
    const int32_t token = s_tok[row];
    const int64_t dst_row = static_cast<int64_t>(b) * capacity + row;
    const uint4* src_v = reinterpret_cast<const uint4*>(
        input + static_cast<int64_t>(token) * hidden);
    uint4* dst_v = reinterpret_cast<uint4*>(output + dst_row * hidden);
    for (int32_t c = tid; c < vec16; c += 256) {
      dst_v[c] = __ldg(src_v + c);
    }
  }
}

__global__ void __launch_bounds__(256) w5v_dispatch_quant_static_hw_nozero_kernel(
    const c10::BFloat16* __restrict__ input,
    const int64_t* __restrict__ expert_ids,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ route_rows,
    int32_t total_routes,
    int32_t hidden,
    int32_t topk,
    int32_t first_expert,
    int32_t local_experts,
    int32_t capacity,
    float static_scale) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  // W5X_NON_DIVERGENT_SYNC
  // Part A: blocks [0, local_experts) write exact counts[b] directly without torch::zeros!
  // W6A: use all 8 warps (256 threads) to cover total_routes <= 256 (C=1,2,4) & local_experts <= 192.
  // W7H_2B_RESTORE_BRANCHLESS_NOZERO: Fast single-pass ballot for total_routes <= 256 (C=1..4)!
  // W9E_NOZERO_1024_ROUTES: non-divergent strided ballot supporting up to 1024 routes (B=1..28)!
  if (b < local_experts) {
    __shared__ int32_t s_cnt[8];
    const int64_t target_exp = static_cast<int64_t>(first_expert + b);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const int32_t n_iters = (total_routes + 255) >> 8;
    int32_t wcnt = 0;
    for (int32_t it = 0; it < n_iters; ++it) {
      const int32_t j = (it << 8) + lane;
      const int32_t hit = (j < total_routes && expert_ids[j] == target_exp) ? 1 : 0;
      const uint32_t m = __ballot_sync(0xffffffffu, hit != 0);
      if ((lane & 31) == 0) wcnt += __popc(m);
    }
    if ((lane & 31) == 0) s_cnt[lane >> 5] = wcnt;
    __syncthreads();
    if (threadIdx.x == 0) {
      counts[b] = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3] +
                  s_cnt[4] + s_cnt[5] + s_cnt[6] + s_cnt[7];
    }
  }
  if (b >= total_routes) return;

  const int64_t exp_id = expert_ids[b];
  const int64_t local_expert = exp_id - first_expert;
  if (local_expert < 0 || local_expert >= local_experts) {
    if (threadIdx.x == 0) route_rows[b] = -1;
    return;
  }
  __shared__ int32_t shared_row;
  __shared__ int32_t s_row[8];
  {
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const int32_t b_iters = (b + 255) >> 8;
    int32_t wrow = 0;
    for (int32_t it = 0; it < b_iters; ++it) {
      const int32_t j = (it << 8) + lane;
      const int32_t hit = (j < b && expert_ids[j] == exp_id) ? 1 : 0;
      const uint32_t m = __ballot_sync(0xffffffffu, hit != 0);
      if ((lane & 31) == 0) wrow += __popc(m);
    }
    if ((lane & 31) == 0) s_row[lane >> 5] = wrow;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int32_t row = s_row[0] + s_row[1] + s_row[2] + s_row[3] +
                        s_row[4] + s_row[5] + s_row[6] + s_row[7];
    shared_row = row;
    route_rows[b] = row;
    if (scales != nullptr) scales[local_expert * capacity + row] = static_scale;
  }
  __syncthreads();
  const int32_t row = shared_row;
  const int32_t token = b / topk;
  const int64_t dst_row = local_expert * capacity + row;
  const float inv_s = 1.0f / static_scale;
  if ((hidden & 7) == 0) {
    const int32_t vec8_cols = hidden >> 3;
    const uint4* src_v = reinterpret_cast<const uint4*>(
        input + static_cast<int64_t>(token) * hidden);
    uint2* dst_v = reinterpret_cast<uint2*>(output + dst_row * hidden);
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec8_cols; c += 256) {
      const uint4 iv = __ldg(src_v + c);
      const float f0 = __uint_as_float((iv.x & 0xffffu) << 16) * inv_s;
      const float f1 = __uint_as_float(iv.x & 0xffff0000u) * inv_s;
      const float f2 = __uint_as_float((iv.y & 0xffffu) << 16) * inv_s;
      const float f3 = __uint_as_float(iv.y & 0xffff0000u) * inv_s;
      const float f4 = __uint_as_float((iv.z & 0xffffu) << 16) * inv_s;
      const float f5 = __uint_as_float(iv.z & 0xffff0000u) * inv_s;
      const float f6 = __uint_as_float((iv.w & 0xffffu) << 16) * inv_s;
      const float f7 = __uint_as_float(iv.w & 0xffff0000u) * inv_s;
      uint2 ov;
      ov.x = w5s_cvt_f32x4_e4m3x4(f0, f1, f2, f3);
      ov.y = w5s_cvt_f32x4_e4m3x4(f4, f5, f6, f7);
      dst_v[c] = ov;
    }
  } else {
    const int32_t vec4_cols = hidden >> 2;
    const uint2* src_v = reinterpret_cast<const uint2*>(
        input + static_cast<int64_t>(token) * hidden);
    uint32_t* dst_v = reinterpret_cast<uint32_t*>(
        output + dst_row * hidden);
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec4_cols; c += 256) {
      const uint2 iv = __ldg(src_v + c);
      const float f0 = __uint_as_float((iv.x & 0xffffu) << 16) * inv_s;
      const float f1 = __uint_as_float(iv.x & 0xffff0000u) * inv_s;
      const float f2 = __uint_as_float((iv.y & 0xffffu) << 16) * inv_s;
      const float f3 = __uint_as_float(iv.y & 0xffff0000u) * inv_s;
      dst_v[c] = w5s_cvt_f32x4_e4m3x4(f0, f1, f2, f3);
    }
  }
}

template <bool ValidPrefix>
__global__ void __launch_bounds__(128) w5s_swiglu_quant_static_hw_kernel(
    const c10::BFloat16* __restrict__ gate_up,
    const int32_t* __restrict__ counts,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t intermediate,
    int32_t capacity,
    float limit,
    float static_scale) {
  const int32_t expert = static_cast<int32_t>(blockIdx.z);
  const int32_t first_row = static_cast<int32_t>(blockIdx.y) * 4 + static_cast<int32_t>(threadIdx.y);
  const int32_t count = counts[expert];
  if (first_row >= count) return;
  const int32_t group = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t row_end = ValidPrefix ? count : first_row + 1;
  const int32_t row_step = ValidPrefix ? 4 * static_cast<int32_t>(gridDim.y) : 4;
  const float inv_s = 1.0f / static_scale;
  const int32_t vec4_inter = intermediate >> 2;
  const int32_t col4 = group * 32 + lane;  // 32 lanes x 4 elems = 128 elems/group, coalesced!

  for (int32_t row = first_row; row < row_end; row += row_step) {
    const int64_t offset = static_cast<int64_t>(expert) * capacity + row;
    if (lane == 0 && group == 0) {
      scales[offset] = static_scale;
    }
    const uint2* g_ptr = reinterpret_cast<const uint2*>(
        gate_up + offset * 2 * intermediate);
    const uint2* u_ptr = g_ptr + vec4_inter;
    const uint2 gv = __ldg(g_ptr + col4);
    const uint2 uv = __ldg(u_ptr + col4);
    const float g0 = fminf(__uint_as_float((gv.x & 0xffffu) << 16), limit);
    const float g1 = fminf(__uint_as_float(gv.x & 0xffff0000u), limit);
    const float g2 = fminf(__uint_as_float((gv.y & 0xffffu) << 16), limit);
    const float g3 = fminf(__uint_as_float(gv.y & 0xffff0000u), limit);
    const float u0 = fminf(limit, fmaxf(-limit, __uint_as_float((uv.x & 0xffffu) << 16)));
    const float u1 = fminf(limit, fmaxf(-limit, __uint_as_float(uv.x & 0xffff0000u)));
    const float u2 = fminf(limit, fmaxf(-limit, __uint_as_float((uv.y & 0xffffu) << 16)));
    const float u3 = fminf(limit, fmaxf(-limit, __uint_as_float(uv.y & 0xffff0000u)));
    const float v0 = (g0 * __frcp_rn(1.0f + __expf(-g0))) * u0 * inv_s;
    const float v1 = (g1 * __frcp_rn(1.0f + __expf(-g1))) * u1 * inv_s;
    const float v2 = (g2 * __frcp_rn(1.0f + __expf(-g2))) * u2 * inv_s;
    const float v3 = (g3 * __frcp_rn(1.0f + __expf(-g3))) * u3 * inv_s;
    uint32_t* out_v = reinterpret_cast<uint32_t*>(output + offset * intermediate);
    out_v[col4] = w5s_cvt_f32x4_e4m3x4(v0, v1, v2, v3);
  }
}

// Wave 6O-3: 60-CTA Compact Active-Expert SwiGLU+FP8 Quant (eliminates 85% empty CTAs across 40 layers!)
__global__ void __launch_bounds__(256) w6o_swiglu_quant_static_compact_kernel(
    const c10::BFloat16* __restrict__ gate_up,
    const int32_t* __restrict__ counts,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t num_experts,
    int32_t intermediate,
    int32_t capacity,
    float limit,
    float static_scale) {
  __shared__ int32_t s_prefix[65];
  if (threadIdx.x < 64) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t ln = tid & 31;
    int32_t c = (tid < num_experts) ? counts[tid] : 0;
    if (c < 0) c = 0;
    if (c > capacity) c = capacity;
    int32_t v = c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int32_t up = __shfl_up_sync(0xffffffffu, v, off);
      if (ln >= off) v += up;
    }
    s_prefix[tid + 1] = v;
  }
  __syncthreads();
  if (threadIdx.x < 64) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid == 0) {
      s_prefix[0] = 0;
    } else if (tid >= 32 && tid < num_experts) {
      s_prefix[tid + 1] += s_prefix[32];
    }
  }
  __syncthreads();
  const int32_t total_rows = s_prefix[num_experts];
  if (total_rows == 0) return;

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t w_stride = static_cast<int32_t>(gridDim.x) * 8;
  const float inv_s = 1.0f / static_scale;

  if ((intermediate & 255) == 0) {
    const int32_t num_groups = intermediate >> 8;
    const int32_t total_tiles = total_rows * num_groups;
    const int32_t vec8_inter = intermediate >> 3;
    for (int32_t tile = static_cast<int32_t>(blockIdx.x) * 8 + warp;
         tile < total_tiles;
         tile += w_stride) {
      const int32_t flat_r = tile / num_groups;
      const int32_t group = tile - flat_r * num_groups;
      int32_t lo = 0, hi = num_experts;
      while (lo + 1 < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (s_prefix[mid] <= flat_r) lo = mid;
        else hi = mid;
      }
      const int32_t expert = lo;
      const int32_t row = flat_r - s_prefix[expert];
      const int64_t offset = static_cast<int64_t>(expert) * capacity + row;
      if (lane == 0 && group == 0) scales[offset] = static_scale;
      const int32_t col8 = group * 32 + lane;
      const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_up + offset * 2 * intermediate);
      const uint4* u_ptr = g_ptr + vec8_inter;
      const uint4 gv = __ldg(g_ptr + col8);
      const uint4 uv = __ldg(u_ptr + col8);
      const float g0 = fminf(__uint_as_float((gv.x & 0xffffu) << 16), limit);
      const float g1 = fminf(__uint_as_float(gv.x & 0xffff0000u), limit);
      const float g2 = fminf(__uint_as_float((gv.y & 0xffffu) << 16), limit);
      const float g3 = fminf(__uint_as_float(gv.y & 0xffff0000u), limit);
      const float g4 = fminf(__uint_as_float((gv.z & 0xffffu) << 16), limit);
      const float g5 = fminf(__uint_as_float(gv.z & 0xffff0000u), limit);
      const float g6 = fminf(__uint_as_float((gv.w & 0xffffu) << 16), limit);
      const float g7 = fminf(__uint_as_float(gv.w & 0xffff0000u), limit);
      const float u0 = fminf(limit, fmaxf(-limit, __uint_as_float((uv.x & 0xffffu) << 16)));
      const float u1 = fminf(limit, fmaxf(-limit, __uint_as_float(uv.x & 0xffff0000u)));
      const float u2 = fminf(limit, fmaxf(-limit, __uint_as_float((uv.y & 0xffffu) << 16)));
      const float u3 = fminf(limit, fmaxf(-limit, __uint_as_float(uv.y & 0xffff0000u)));
      const float u4 = fminf(limit, fmaxf(-limit, __uint_as_float((uv.z & 0xffffu) << 16)));
      const float u5 = fminf(limit, fmaxf(-limit, __uint_as_float(uv.z & 0xffff0000u)));
      const float u6 = fminf(limit, fmaxf(-limit, __uint_as_float((uv.w & 0xffffu) << 16)));
      const float u7 = fminf(limit, fmaxf(-limit, __uint_as_float(uv.w & 0xffff0000u)));
      const float v0 = (g0 * __frcp_rn(1.0f + __expf(-g0))) * u0 * inv_s;
      const float v1 = (g1 * __frcp_rn(1.0f + __expf(-g1))) * u1 * inv_s;
      const float v2 = (g2 * __frcp_rn(1.0f + __expf(-g2))) * u2 * inv_s;
      const float v3 = (g3 * __frcp_rn(1.0f + __expf(-g3))) * u3 * inv_s;
      const float v4 = (g4 * __frcp_rn(1.0f + __expf(-g4))) * u4 * inv_s;
      const float v5 = (g5 * __frcp_rn(1.0f + __expf(-g5))) * u5 * inv_s;
      const float v6 = (g6 * __frcp_rn(1.0f + __expf(-g6))) * u6 * inv_s;
      const float v7 = (g7 * __frcp_rn(1.0f + __expf(-g7))) * u7 * inv_s;
      uint2* out_v = reinterpret_cast<uint2*>(output + offset * intermediate);
      uint2 ov;
      ov.x = w5s_cvt_f32x4_e4m3x4(v0, v1, v2, v3);
      ov.y = w5s_cvt_f32x4_e4m3x4(v4, v5, v6, v7);
      out_v[col8] = ov;
    }
    return;
  }

  const int32_t num_groups = intermediate >> 7;
  const int32_t total_tiles = total_rows * num_groups;
  const int32_t vec4_inter = intermediate >> 2;
  for (int32_t tile = static_cast<int32_t>(blockIdx.x) * 8 + warp;
       tile < total_tiles;
       tile += w_stride) {
    const int32_t flat_r = tile / num_groups;
    const int32_t group = tile - flat_r * num_groups;
    int32_t lo = 0, hi = num_experts;
    while (lo + 1 < hi) {
      const int32_t mid = (lo + hi) >> 1;
      if (s_prefix[mid] <= flat_r) lo = mid;
      else hi = mid;
    }
    const int32_t expert = lo;
    const int32_t row = flat_r - s_prefix[expert];
    const int64_t offset = static_cast<int64_t>(expert) * capacity + row;
    if (lane == 0 && group == 0) scales[offset] = static_scale;
    const int32_t col4 = group * 32 + lane;
    const uint2* g_ptr = reinterpret_cast<const uint2*>(
        gate_up + offset * 2 * intermediate);
    const uint2* u_ptr = g_ptr + vec4_inter;
    const uint2 gv = __ldg(g_ptr + col4);
    const uint2 uv = __ldg(u_ptr + col4);
    const float g0 = fminf(__uint_as_float((gv.x & 0xffffu) << 16), limit);
    const float g1 = fminf(__uint_as_float(gv.x & 0xffff0000u), limit);
    const float g2 = fminf(__uint_as_float((gv.y & 0xffffu) << 16), limit);
    const float g3 = fminf(__uint_as_float(gv.y & 0xffff0000u), limit);
    const float u0 = fminf(limit, fmaxf(-limit, __uint_as_float((uv.x & 0xffffu) << 16)));
    const float u1 = fminf(limit, fmaxf(-limit, __uint_as_float(uv.x & 0xffff0000u)));
    const float u2 = fminf(limit, fmaxf(-limit, __uint_as_float((uv.y & 0xffffu) << 16)));
    const float u3 = fminf(limit, fmaxf(-limit, __uint_as_float(uv.y & 0xffff0000u)));
    const float v0 = (g0 * __frcp_rn(1.0f + __expf(-g0))) * u0 * inv_s;
    const float v1 = (g1 * __frcp_rn(1.0f + __expf(-g1))) * u1 * inv_s;
    const float v2 = (g2 * __frcp_rn(1.0f + __expf(-g2))) * u2 * inv_s;
    const float v3 = (g3 * __frcp_rn(1.0f + __expf(-g3))) * u3 * inv_s;
    uint32_t* out_v = reinterpret_cast<uint32_t*>(output + offset * intermediate);
    out_v[col4] = w5s_cvt_f32x4_e4m3x4(v0, v1, v2, v3);
  }
}

// Wave 5Q-3b: Vectorized uint4 (8x BF16 -> 8x FP8) static-scale dispatch_quant & swiglu_quant!
__global__ void __launch_bounds__(256) dispatch_quant_static_vec8_kernel(
    const c10::BFloat16* __restrict__ input,
    const int64_t* __restrict__ expert_ids,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ route_rows,
    int32_t hidden,
    int32_t topk,
    int32_t first_expert,
    int32_t experts,
    int32_t capacity,
    float static_scale) {
  const int32_t route = blockIdx.x;
  const int64_t expert = expert_ids[route] - first_expert;
  if (expert < 0 || expert >= experts) {
    if (threadIdx.x == 0) route_rows[route] = -1;
    return;
  }
  __shared__ int32_t row;
  if (threadIdx.x == 0) {
    row = atomicAdd(counts + expert, 1);
    route_rows[route] = row;
  }
  __syncthreads();
  const int32_t token = route / topk;
  const int64_t target_row = expert * static_cast<int64_t>(capacity) + row;
  if (threadIdx.x == 0 && scales != nullptr) scales[target_row] = static_scale;
  const float inv_scale = 1.0f / static_scale;
  const int32_t vec_h = hidden >> 3;
  const uint4* src = reinterpret_cast<const uint4*>(input + static_cast<int64_t>(token) * hidden);
  uint2* dst = reinterpret_cast<uint2*>(output + target_row * hidden);
  for (int32_t c = threadIdx.x; c < vec_h; c += 256) {
    const uint4 xv = __ldg(src + c);
    const float f[8] = {
        __uint_as_float((xv.x & 0xffffu) << 16), __uint_as_float(xv.x & 0xffff0000u),
        __uint_as_float((xv.y & 0xffffu) << 16), __uint_as_float(xv.y & 0xffff0000u),
        __uint_as_float((xv.z & 0xffffu) << 16), __uint_as_float(xv.z & 0xffff0000u),
        __uint_as_float((xv.w & 0xffffu) << 16), __uint_as_float(xv.w & 0xffff0000u)};
    uint8_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      c10::Float8_e4m3fn v(fminf(kFp8Max, fmaxf(-kFp8Max, f[i] * inv_scale)));
      q[i] = v.x;
    }
    uint2 out_v;
    out_v.x = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
              (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
    out_v.y = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 8) |
              (static_cast<uint32_t>(q[6]) << 16) | (static_cast<uint32_t>(q[7]) << 24);
    dst[c] = out_v;
  }
}

__global__ void __launch_bounds__(256) swiglu_quant_static_vec8_kernel(
    const c10::BFloat16* __restrict__ gate_up,
    const int32_t* __restrict__ counts,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t intermediate,
    int32_t capacity,
    float limit,
    float static_scale) {
  const int32_t expert = blockIdx.x;
  const int32_t count = counts[expert];
  if (count <= 0) return;
  const float inv_scale = 1.0f / static_scale;
  const int32_t vec_i = intermediate >> 3;
  for (int32_t row = 0; row < count; ++row) {
    const int64_t offset = static_cast<int64_t>(expert) * capacity + row;
    if (threadIdx.x == 0) scales[offset] = static_scale;
    const uint4* g_src = reinterpret_cast<const uint4*>(gate_up + offset * 2 * intermediate);
    const uint4* u_src = reinterpret_cast<const uint4*>(gate_up + offset * 2 * intermediate + intermediate);
    uint2* dst = reinterpret_cast<uint2*>(output + offset * intermediate);
    for (int32_t c = threadIdx.x; c < vec_i; c += 256) {
      const uint4 gv = g_src[c];
      const uint4 uv = u_src[c];
      const float g[8] = {
          __uint_as_float((gv.x & 0xffffu) << 16), __uint_as_float(gv.x & 0xffff0000u),
          __uint_as_float((gv.y & 0xffffu) << 16), __uint_as_float(gv.y & 0xffff0000u),
          __uint_as_float((gv.z & 0xffffu) << 16), __uint_as_float(gv.z & 0xffff0000u),
          __uint_as_float((gv.w & 0xffffu) << 16), __uint_as_float(gv.w & 0xffff0000u)};
      const float u[8] = {
          __uint_as_float((uv.x & 0xffffu) << 16), __uint_as_float(uv.x & 0xffff0000u),
          __uint_as_float((uv.y & 0xffffu) << 16), __uint_as_float(uv.y & 0xffff0000u),
          __uint_as_float((uv.z & 0xffffu) << 16), __uint_as_float(uv.z & 0xffff0000u),
          __uint_as_float((uv.w & 0xffffu) << 16), __uint_as_float(uv.w & 0xffff0000u)};
      uint8_t q[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float gi = fminf(g[i], limit);
        const float ui = fminf(limit, fmaxf(-limit, u[i]));
        const float sw = (gi / (1.0f + __expf(-gi))) * ui;
        c10::Float8_e4m3fn v(fminf(kFp8Max, fmaxf(-kFp8Max, sw * inv_scale)));
        q[i] = v.x;
      }
      uint2 out_v;
      out_v.x = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
                (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
      out_v.y = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 8) |
                (static_cast<uint32_t>(q[6]) << 16) | (static_cast<uint32_t>(q[7]) << 24);
      dst[c] = out_v;
    }
  }
}

__global__ void combine_kernel(const c10::BFloat16* expert_output,
                               const int64_t* expert_ids,
                               const int32_t* route_rows,
                               const float* route_weights,
                               float* output,
                               int32_t hidden,
                               int32_t topk,
                               int32_t first_expert,
                               int32_t capacity) {
  const int32_t token = blockIdx.y;
  const int32_t column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= hidden) {
    return;
  }
  float value = 0.0f;
  for (int32_t selected = 0; selected < topk; ++selected) {
    const int32_t route = token * topk + selected;
    const int32_t row = route_rows[route];
    if (row < 0) {
      continue;
    }
    const int64_t expert = expert_ids[route] - first_expert;
    const int64_t offset = (expert * capacity + row) * hidden + column;
    // Weights multiply the completed down projection, as in the delivery
    // W4A8/DeepEP combine path, not before activation quantization.
    value += static_cast<float>(expert_output[offset]) * route_weights[route];
  }
  output[token * hidden + column] = value;
}

// Wave 5R-4: Vectorized uint4 (8x BF16/thread) weighted combine with __shared__ route table!
__global__ void __launch_bounds__(64) combine_vec8_bf16_kernel(
    const c10::BFloat16* __restrict__ expert_output,
    const int64_t* __restrict__ expert_ids,
    const int32_t* __restrict__ route_rows,
    const float* __restrict__ route_weights,
    c10::BFloat16* __restrict__ output,
    int32_t hidden,
    int32_t topk,
    int32_t first_expert,
    int32_t capacity) {
  __shared__ int64_t s_off[16];
  __shared__ float s_wt[16];
  __shared__ int32_t s_nloc;
  const int32_t token = static_cast<int32_t>(blockIdx.y);
  if (threadIdx.x == 0) {
    int32_t nloc = 0;
    const int32_t klim = topk < 16 ? topk : 16;
    for (int32_t s = 0; s < klim; ++s) {
      const int32_t route = token * topk + s;
      const int32_t row = route_rows[route];
      if (row >= 0) {
        const int64_t exp_idx = expert_ids[route] - first_expert;
        s_off[nloc] = (exp_idx * static_cast<int64_t>(capacity) + row) * (hidden >> 3);
        s_wt[nloc] = route_weights[route];
        ++nloc;
      }
    }
    s_nloc = nloc;
  }
  __syncthreads();
  const int32_t vec_h = hidden >> 3;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 64 + static_cast<int32_t>(threadIdx.x);
  if (col >= vec_h) return;
  const int32_t nloc = s_nloc;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const uint4* eo_vec = reinterpret_cast<const uint4*>(expert_output);
  for (int32_t s = 0; s < nloc; ++s) {
    const uint4 ev = __ldg(eo_vec + s_off[s] + col);
    const float w = s_wt[s];
    acc[0] = fmaf(__uint_as_float((ev.x & 0xffffu) << 16), w, acc[0]);
    acc[1] = fmaf(__uint_as_float(ev.x & 0xffff0000u), w, acc[1]);
    acc[2] = fmaf(__uint_as_float((ev.y & 0xffffu) << 16), w, acc[2]);
    acc[3] = fmaf(__uint_as_float(ev.y & 0xffff0000u), w, acc[3]);
    acc[4] = fmaf(__uint_as_float((ev.z & 0xffffu) << 16), w, acc[4]);
    acc[5] = fmaf(__uint_as_float(ev.z & 0xffff0000u), w, acc[5]);
    acc[6] = fmaf(__uint_as_float((ev.w & 0xffffu) << 16), w, acc[6]);
    acc[7] = fmaf(__uint_as_float(ev.w & 0xffff0000u), w, acc[7]);
  }
  uint16_t b[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    c10::BFloat16 bv(acc[i]);
    b[i] = bv.x;
  }
  uint4 ov;
  ov.x = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 16);
  ov.y = static_cast<uint32_t>(b[2]) | (static_cast<uint32_t>(b[3]) << 16);
  ov.z = static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 16);
  ov.w = static_cast<uint32_t>(b[6]) | (static_cast<uint32_t>(b[7]) << 16);
  reinterpret_cast<uint4*>(output + static_cast<int64_t>(token) * hidden)[col] = ov;
}

__global__ void combine_kernel_bf16(const c10::BFloat16* expert_output,
                                    const int64_t* expert_ids,
                                    const int32_t* route_rows,
                                    const float* route_weights,
                                    c10::BFloat16* output,
                                    int32_t hidden,
                                    int32_t topk,
                                    int32_t first_expert,
                                    int32_t capacity) {
  const int32_t token = blockIdx.y;
  const int32_t column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= hidden) {
    return;
  }
  float value = 0.0f;
  for (int32_t selected = 0; selected < topk; ++selected) {
    const int32_t route = token * topk + selected;
    const int32_t row = route_rows[route];
    if (row < 0) {
      continue;
    }
    const int64_t expert = expert_ids[route] - first_expert;
    const int64_t offset = (expert * capacity + row) * hidden + column;
    value += static_cast<float>(expert_output[offset]) * route_weights[route];
  }
  output[token * hidden + column] = static_cast<c10::BFloat16>(value);
}

void check_gpu_contiguous(const torch::Tensor& tensor,
                          const torch::Device& device,
                          torch::ScalarType dtype) {
  CHECK(tensor.defined());
  CHECK_EQ(tensor.device(), device);
  CHECK_EQ(tensor.scalar_type(), dtype);
  CHECK(tensor.is_contiguous());
}

static torch::Tensor w4a8_cached_const_scale_f32(const c10::Device& dev,
                                                 double val,
                                                 int64_t rows) {
  static std::mutex mu;
  static std::map<std::pair<int32_t, uint64_t>, torch::Tensor> cache;
  uint64_t bits = 0;
  std::memcpy(&bits, &val, sizeof(bits));
  const auto key = std::make_pair(static_cast<int32_t>(dev.index()), bits);
  std::lock_guard<std::mutex> lk(mu);
  auto& t = cache[key];
  if (!t.defined() || t.size(0) < rows) {
    torch::DeviceGuard guard(dev);
    const int64_t cap = std::max<int64_t>(65536, rows);
    t = torch::full({cap, 1},
                    val,
                    torch::TensorOptions().dtype(torch::kFloat32).device(dev));
  }
  return t.narrow(0, 0, rows);
}

std::optional<DeepseekV41W4A8Dispatch> dispatch(const torch::Tensor& input,
                                                const torch::Tensor& expert_ids,
                                                int64_t first_expert,
                                                int64_t local_experts,
                                                double static_scale,
                                                bool compact) {
  CHECK(std::isfinite(static_scale) && static_scale >= 0.0);
  CHECK(input.defined() && input.device().type() == torch::kPrivateUse1);
  check_gpu_contiguous(input, input.device(), torch::kBFloat16);
  check_gpu_contiguous(expert_ids, input.device(), torch::kInt64);
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(expert_ids.dim(), 2);
  CHECK_EQ(input.size(0), expert_ids.size(0));
  CHECK_GT(input.size(0), 0);
  CHECK_LE(input.size(0), compact ? 16384 : 512);
  CHECK_GT(input.size(1), 0);
  CHECK_EQ(input.size(1) % kGroupSize, 0);
  CHECK_GT(expert_ids.size(1), 0);
  CHECK_LE(expert_ids.size(1), 32);
  CHECK_GE(first_expert, 0);
  CHECK_GT(local_experts, 0);
  CHECK_LE(first_expert + local_experts, 1024);
  torch::DeviceGuard guard(input.device());
  torch::Tensor counts;
  int64_t rows_per_expert = input.size(0);
  if (compact) {
    counts =
        torch::zeros({local_experts}, input.options().dtype(torch::kInt32));
    constexpr int32_t threads = 256;
    const int32_t routes = expert_ids.numel();
    count_local_routes<<<(routes + threads - 1) / threads,
                         threads,
                         0,
                         current_musa_stream(input.device())>>>(
        expert_ids.data_ptr<int64_t>(),
        counts.data_ptr<int32_t>(),
        routes,
        first_expert,
        local_experts);
    check_musa_kernel_launch("V4.1 W4A8 compact route counts");
    rows_per_expert = counts.max().item<int32_t>();
    if (rows_per_expert > 512) {
      return std::nullopt;
    }
    rows_per_expert = std::max<int64_t>(rows_per_expert, 1);
    counts.zero_();
  }
  // W6T-1: L2-friendly cap=64 for small decode batches (rows<=64, 2x smaller MoE buffers, bit-exact diff=0!)
  static const bool w6t_cap64 =
      util::get_bool_env("XLLM_DSV41_W6T_W4A8_CAP64", false);
  static const bool w7a_cap96 =
      util::get_bool_env("XLLM_DSV41_W7A_W4A8_CAP96", false);
  const bool w4_small_eligible =
      !compact && static_scale > 0.0 &&
      (local_experts == 48 || local_experts == 96 || local_experts == 192 || local_experts == 16) &&
      (input.size(1) == 5120 || input.size(1) == 2304 || (input.size(1) % 256) == 0);
  static const int64_t w7g_cap64_max_m =
      util::get_int_env("XLLM_DSV41_W7G_W4A8_CAP64_MAX_M", 64);
  const int64_t eff_cap64_lim = (local_experts >= 48) ? w7g_cap64_max_m : int64_t{64};
  static const bool w9t_cap16 =
      util::get_bool_env("XLLM_DSV41_W9T_W4A8_CAP16", false);
  static const bool w8_cap32 =
      util::get_bool_env("XLLM_DSV41_W8_W4A8_CAP32", false);
  const bool use_cap16 = w9t_cap16 && w4_small_eligible && rows_per_expert <= 16;
  const bool use_cap32 = !use_cap16 && w8_cap32 && w4_small_eligible && rows_per_expert <= 32;
  const bool use_cap64 = !use_cap16 && !use_cap32 && w6t_cap64 && w4_small_eligible && rows_per_expert <= eff_cap64_lim;
  const bool use_cap96 =
      w7a_cap96 && w4_small_eligible && !use_cap16 && !use_cap32 && !use_cap64 && rows_per_expert > 64 && rows_per_expert <= 96;
  const int64_t capacity =
      use_cap16 ? int64_t{16}
                : (use_cap32 ? int64_t{32}
                             : (use_cap64 ? int64_t{64}
                                          : (use_cap96 ? int64_t{96} : ((rows_per_expert + 127) / 128 * 128))));
  torch::Tensor output =
      torch::empty({local_experts, capacity, input.size(1)},
                   input.options().dtype(torch::kFloat8_e4m3fn));
  const bool use_const_scales = (static_scale > 0.0);
  torch::Tensor scales = use_const_scales
      ? w4a8_cached_const_scale_f32(input.device(), static_scale, local_experts * capacity)
            .view({local_experts, capacity, 1})
      : torch::empty({local_experts,
                      capacity,
                      input.size(1) / kGroupSize},
                     input.options().dtype(torch::kFloat32));
  float* scales_write_ptr = use_const_scales ? nullptr : scales.data_ptr<float>();
  static const bool w5s_hw_fp8 =
      util::get_bool_env("XLLM_DSV41_W5S_HW_FP8_W4A8", true);
  static const bool w5v_zero_free =
      util::get_bool_env("XLLM_DSV41_W5V_ZERO_FREE_DISPATCH", true);
  // W9E_NOZERO_1024_GATE
  const bool use_nozero =
      !compact && w5v_zero_free && w5s_hw_fp8 && static_scale > 0.0 &&
      (input.size(1) % 4) == 0 && expert_ids.numel() <= 1024 && local_experts <= 192;
  if (!compact) {
    counts = use_nozero
        ? torch::empty({local_experts}, input.options().dtype(torch::kInt32))
        : torch::zeros({local_experts}, input.options().dtype(torch::kInt32));
  }
  torch::Tensor rows =
      torch::empty(expert_ids.sizes(), input.options().dtype(torch::kInt32));
  static const bool fast_w4a8_q =
      util::get_bool_env("XLLM_DSV41_W5Q_FAST_W4A8_QUANT", false);
  static const bool w9i_1wave =
      util::get_bool_env("XLLM_DSV41_W9I_1WAVE_W4A8", false);
  if (use_nozero && w9i_1wave && local_experts <= 48 && capacity <= 128 &&
      (input.size(1) % 8) == 0) {
    const int64_t mps = static_cast<int64_t>(get_musa_mp_count(input.device().index()));
    const uint32_t g = static_cast<uint32_t>(
        std::max<int64_t>(local_experts + 1, std::min<int64_t>(mps, local_experts + 12)));
    w9i_dispatch_quant_static_60blk_kernel<<<g, 256, 0, current_musa_stream(input.device())>>>(
        input.data_ptr<c10::BFloat16>(),
        expert_ids.data_ptr<int64_t>(),
        output.data_ptr<c10::Float8_e4m3fn>(),
        scales_write_ptr,
        counts.data_ptr<int32_t>(),
        rows.data_ptr<int32_t>(),
        static_cast<int32_t>(expert_ids.numel()),
        static_cast<int32_t>(input.size(1)),
        static_cast<int32_t>(expert_ids.size(1)),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(local_experts),
        static_cast<int32_t>(capacity),
        static_cast<float>(static_scale));
  } else if (use_nozero) {
    const uint32_t g = static_cast<uint32_t>(std::max<int64_t>(expert_ids.numel(), local_experts));
    w5v_dispatch_quant_static_hw_nozero_kernel<<<g, 256, 0, current_musa_stream(input.device())>>>(
        input.data_ptr<c10::BFloat16>(),
        expert_ids.data_ptr<int64_t>(),
        output.data_ptr<c10::Float8_e4m3fn>(),
        scales_write_ptr,
        counts.data_ptr<int32_t>(),
        rows.data_ptr<int32_t>(),
        static_cast<int32_t>(expert_ids.numel()),
        static_cast<int32_t>(input.size(1)),
        static_cast<int32_t>(expert_ids.size(1)),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(local_experts),
        static_cast<int32_t>(capacity),
        static_cast<float>(static_scale));
  } else if (w5s_hw_fp8 && static_scale > 0.0 && (input.size(1) % 4) == 0) {
    w5s_dispatch_quant_static_hw_kernel<<<expert_ids.numel(),
                                          256,
                                          0,
                                          current_musa_stream(input.device())>>>(
        input.data_ptr<c10::BFloat16>(),
        expert_ids.data_ptr<int64_t>(),
        output.data_ptr<c10::Float8_e4m3fn>(),
        scales_write_ptr,
        counts.data_ptr<int32_t>(),
        rows.data_ptr<int32_t>(),
        static_cast<int32_t>(input.size(1)),
        static_cast<int32_t>(expert_ids.size(1)),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(local_experts),
        static_cast<int32_t>(capacity),
        static_cast<float>(static_scale));
  } else if (fast_w4a8_q && static_scale > 0.0 && (input.size(1) % 8) == 0) {
    dispatch_quant_static_vec8_kernel<<<expert_ids.numel(),
                                        256,
                                        0,
                                        current_musa_stream(input.device())>>>(
        input.data_ptr<c10::BFloat16>(),
        expert_ids.data_ptr<int64_t>(),
        output.data_ptr<c10::Float8_e4m3fn>(),
        scales_write_ptr,
        counts.data_ptr<int32_t>(),
        rows.data_ptr<int32_t>(),
        static_cast<int32_t>(input.size(1)),
        static_cast<int32_t>(expert_ids.size(1)),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(local_experts),
        static_cast<int32_t>(capacity),
        static_cast<float>(static_scale));
  } else dispatch_quant_kernel<<<expert_ids.numel(),
                          256,
                          0,
                          current_musa_stream(input.device())>>>(
      input.data_ptr<c10::BFloat16>(),
      expert_ids.data_ptr<int64_t>(),
      output.data_ptr<c10::Float8_e4m3fn>(),
      scales_write_ptr,
      counts.data_ptr<int32_t>(),
      rows.data_ptr<int32_t>(),
      static_cast<int32_t>(input.size(1)),
      static_cast<int32_t>(expert_ids.size(1)),
      static_cast<int32_t>(first_expert),
      static_cast<int32_t>(local_experts),
      static_cast<int32_t>(capacity),
      static_cast<float>(static_scale));
  check_musa_kernel_launch("V4.1 W4A8 group128 dispatch");
  return DeepseekV41W4A8Dispatch{output, scales, counts, rows};
}

}  // namespace


// Wave 8H: Global Power-of-Two-Choices (P2C) EP8 Decode Work-Stealing!
// 100% deterministic across all 8 ranks, zero inter-GPU comm, 100% bit-exact, MUSA-Graph safe.
// Expert e = 48*p + loc (p in 0..7, loc in 0..47):
//   If loc < p2c_slots (multiple of 7, k = p2c_slots/7):
//     primary = p (slot loc), secondary = (p + 1 + (loc % 7)) & 7
//     on secondary rank r: delta = (r - p) & 7 in 1..7, slot = 48 + (delta - 1)*k + (loc / 7).
__global__ void __launch_bounds__(256) w8_p2c_plan_kernel(
    const int64_t* __restrict__ expert_ids,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ route_rows,
    int64_t* __restrict__ mapped_ids,
    int32_t total_routes,
    int32_t my_rank,
    int32_t p2c_slots,
    int32_t split_min_cnt) {
  __shared__ int32_t s_cnt[384];
  __shared__ int16_t s_ids[768];
  __shared__ int8_t s_owner[384];
  __shared__ int16_t s_myslot[384];
  __shared__ int8_t s_mypar[384];
  __shared__ uint16_t s_split_occ[768];
  __shared__ int32_t s_slot_cnt[96];
  __shared__ int32_t s_load[8];
  __shared__ uint32_t s_def_lo[8];
  __shared__ uint32_t s_def_hi[8];
  __shared__ uint32_t s_big_lo[8];
  __shared__ uint32_t s_big_hi[8];
  __shared__ int32_t s_has_split;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;   // 0..7 = primary rank p
  const int32_t lane = tid & 31;   // 0..31
  const int32_t total_slots = 48 + p2c_slots;
  const int32_t k_per_rank = (p2c_slots * 37) >> 8;  // exact p2c_slots / 7 for <= 42

  for (int32_t i = tid; i < 384; i += 256) {
    s_cnt[i] = 0;
    s_owner[i] = -3;
  }
  if (tid < 96) s_slot_cnt[tid] = 0;
  if (tid < 8) {
    s_load[tid] = 0;
    s_def_lo[tid] = 0u;
    s_def_hi[tid] = 0u;
    s_big_lo[tid] = 0u;
    s_big_hi[tid] = 0u;
  }
  if (tid == 0) s_has_split = 0;
  __syncthreads();

  // Phase 1: Parallel route load + count
  for (int32_t r = tid; r < total_routes; r += 256) {
    const int32_t e = static_cast<int32_t>(expert_ids[r]);
    s_ids[r] = static_cast<int16_t>(e);
    if (e >= 0 && e < 384) {
      atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  // Phase 2: 8 warps = 8 ranks (p = warp) classify fixed/split/deferred in parallel!
  const int32_t p = warp;
  const int32_t e_base = p * 48;
  int32_t my_load = 0;
  uint32_t def_lo_bit = 0u, def_hi_bit = 0u, big_lo_bit = 0u, big_hi_bit = 0u;

  // First 32 local experts [0..31]
  {
    const int32_t loc = lane;
    const int32_t e = e_base + loc;
    const int32_t c = s_cnt[e];
    if (c > 0) {
      if (loc >= p2c_slots) {
        s_owner[e] = static_cast<int8_t>(p);
        my_load += ((c + 15) >> 4) * 64 + c;
      } else if (split_min_cnt > 0 && c >= split_min_cnt) {
        const int32_t q7 = (loc * 37) >> 8;
        const int32_t rem7 = loc - q7 * 7;
        const int32_t s = (p + 1 + rem7) & 7;
        s_owner[e] = -1;
        atomicOr(&s_has_split, 1);
        const int32_t c0 = (c + 1) >> 1;
        const int32_t c1 = c >> 1;
        my_load += ((c0 + 15) >> 4) * 64 + c0;
        atomicAdd(&s_load[s], ((c1 + 15) >> 4) * 64 + c1);
      } else {
        s_owner[e] = -2;
        if (c > 16) big_lo_bit = 1u;
        else def_lo_bit = 1u;
      }
    }
  }
  // Remaining 16 local experts [32..47]
  if (lane < 16) {
    const int32_t loc = 32 + lane;
    const int32_t e = e_base + loc;
    const int32_t c = s_cnt[e];
    if (c > 0) {
      if (loc >= p2c_slots) {
        s_owner[e] = static_cast<int8_t>(p);
        my_load += ((c + 15) >> 4) * 64 + c;
      } else if (split_min_cnt > 0 && c >= split_min_cnt) {
        const int32_t q7 = (loc * 37) >> 8;
        const int32_t rem7 = loc - q7 * 7;
        const int32_t s = (p + 1 + rem7) & 7;
        s_owner[e] = -1;
        atomicOr(&s_has_split, 1);
        const int32_t c0 = (c + 1) >> 1;
        const int32_t c1 = c >> 1;
        my_load += ((c0 + 15) >> 4) * 64 + c0;
        atomicAdd(&s_load[s], ((c1 + 15) >> 4) * 64 + c1);
      } else {
        s_owner[e] = -2;
        if (c > 16) big_hi_bit = 1u;
        else def_hi_bit = 1u;
      }
    }
  }
  // Warp-reduce primary load and pack deferred bitmasks
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    my_load += __shfl_xor_sync(0xffffffffu, my_load, off);
  }
  const uint32_t m_def_lo = __ballot_sync(0xffffffffu, def_lo_bit != 0u);
  const uint32_t m_def_hi = __ballot_sync(0xffffffffu, def_hi_bit != 0u);
  const uint32_t m_big_lo = __ballot_sync(0xffffffffu, big_lo_bit != 0u);
  const uint32_t m_big_hi = __ballot_sync(0xffffffffu, big_hi_bit != 0u);
  if (lane == 0) {
    if (my_load > 0) atomicAdd(&s_load[p], my_load);
    s_def_lo[p] = m_def_lo;
    s_def_hi[p] = m_def_hi;
    s_big_lo[p] = m_big_lo;
    s_big_hi[p] = m_big_hi;
  }
  __syncthreads();

  // Phase 2b: Thread 0 assigns ONLY active deferred bits via __ffs (zero div, ~15-40 ops total!)
  if (tid == 0) {
    int32_t load[8];
#pragma unroll
    for (int32_t r = 0; r < 8; ++r) load[r] = s_load[r];

    auto assign_mask = [&](int32_t rp, uint32_t mask, int32_t loc_off) {
      const int32_t base_e = rp * 48 + loc_off;
      while (mask != 0u) {
        const int32_t bit = __ffs(static_cast<int32_t>(mask)) - 1;
        mask &= mask - 1u;
        const int32_t loc = loc_off + bit;
        const int32_t e = base_e + bit;
        const int32_t c = s_cnt[e];
        const int32_t q7 = (loc * 37) >> 8;
        const int32_t rem7 = loc - q7 * 7;
        const int32_t s = (rp + 1 + rem7) & 7;
        const int32_t w = (load[s] < load[rp]) ? s : rp;
        s_owner[e] = static_cast<int8_t>(w);
        load[w] += ((c + 15) >> 4) * 64 + c;
      }
    };
#pragma unroll
    for (int32_t rp = 0; rp < 8; ++rp) {
      if (s_big_lo[rp]) assign_mask(rp, s_big_lo[rp], 0);
      if (s_big_hi[rp]) assign_mask(rp, s_big_hi[rp], 32);
    }
#pragma unroll
    for (int32_t rp = 0; rp < 8; ++rp) {
      if (s_def_lo[rp]) assign_mask(rp, s_def_lo[rp], 0);
      if (s_def_hi[rp]) assign_mask(rp, s_def_hi[rp], 32);
    }

    if (s_has_split) {
      for (int32_t r = 0; r < total_routes; ++r) {
        const int32_t e = static_cast<int32_t>(s_ids[r]);
        if (e >= 0 && e < 384 && s_owner[e] == -1) {
          // Reuse s_cnt[e] descending from initial c down to 1 -> parity (c_rem & 1) is 100% deterministic!
          s_split_occ[r] = static_cast<uint16_t>(--s_cnt[e]);
        }
      }
    }
  }
  __syncthreads();

  // Phase 3: Parallel 8-warp local slot lookup (zero e/48 division!)
  auto fill_myslot = [&](int32_t loc) {
    const int32_t e = e_base + loc;
    const int8_t ow = s_owner[e];
    int16_t ms = -1;
    int8_t mp = -1;
    if (ow == my_rank) {
      if (p == my_rank) {
        ms = static_cast<int16_t>(loc);
      } else {
        const int32_t delta = (my_rank - p) & 7;
        const int32_t q7 = (loc * 37) >> 8;
        ms = static_cast<int16_t>(48 + (delta - 1) * k_per_rank + q7);
      }
    } else if (ow == -1) {
      const int32_t q7 = (loc * 37) >> 8;
      const int32_t rem7 = loc - q7 * 7;
      const int32_t s = (p + 1 + rem7) & 7;
      if (p == my_rank) {
        ms = static_cast<int16_t>(loc);
        mp = 0;
      } else if (s == my_rank) {
        const int32_t delta = (my_rank - p) & 7;
        ms = static_cast<int16_t>(48 + (delta - 1) * k_per_rank + q7);
        mp = 1;
      }
    }
    s_myslot[e] = ms;
    s_mypar[e] = mp;
  };
  fill_myslot(lane);
  if (lane < 16) fill_myslot(32 + lane);
  __syncthreads();

  for (int32_t r = tid; r < total_routes; r += 256) {
    const int32_t e = static_cast<int32_t>(s_ids[r]);
    int32_t slot = (e >= 0 && e < 384) ? static_cast<int32_t>(s_myslot[e]) : -1;
    if (slot >= 0) {
      const int8_t par = s_mypar[e];
      if (par >= 0 && ((s_split_occ[r] & 1u) != static_cast<uint32_t>(par))) {
        slot = -1;
      }
    }
    if (slot >= 0) {
      const int32_t row = atomicAdd(&s_slot_cnt[slot], 1);
      mapped_ids[r] = static_cast<int64_t>(slot);
      route_rows[r] = row;
    } else {
      mapped_ids[r] = -1;
      route_rows[r] = -1;
    }
  }
  __syncthreads();

  if (tid < total_slots) {
    counts[tid] = s_slot_cnt[tid];
  }
}

__global__ void __launch_bounds__(256) w8_p2c_quant_kernel(
    const c10::BFloat16* __restrict__ input,
    const int64_t* __restrict__ mapped_ids,
    const int32_t* __restrict__ route_rows,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t hidden,
    int32_t topk,
    int32_t capacity,
    float static_scale) {
  const int32_t route = static_cast<int32_t>(blockIdx.x);
  const int32_t row = route_rows[route];
  if (row < 0) return;
  const int64_t slot = mapped_ids[route];
  if (slot < 0) return;
  const int64_t dst_row = slot * static_cast<int64_t>(capacity) + static_cast<int64_t>(row);
  if (threadIdx.x == 0) {
    scales[dst_row] = static_scale;
  }
  const int32_t token = route / topk;
  const float inv_s = 1.0f / static_scale;
  if ((hidden & 7) == 0) {
    const int32_t vec8_cols = hidden >> 3;
    const uint4* src_v = reinterpret_cast<const uint4*>(
        input + static_cast<int64_t>(token) * hidden);
    uint2* dst_v = reinterpret_cast<uint2*>(output + dst_row * hidden);
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec8_cols; c += 256) {
      const uint4 iv = __ldg(src_v + c);
      const float f0 = __uint_as_float((iv.x & 0xffffu) << 16) * inv_s;
      const float f1 = __uint_as_float(iv.x & 0xffff0000u) * inv_s;
      const float f2 = __uint_as_float((iv.y & 0xffffu) << 16) * inv_s;
      const float f3 = __uint_as_float(iv.y & 0xffff0000u) * inv_s;
      const float f4 = __uint_as_float((iv.z & 0xffffu) << 16) * inv_s;
      const float f5 = __uint_as_float(iv.z & 0xffff0000u) * inv_s;
      const float f6 = __uint_as_float((iv.w & 0xffffu) << 16) * inv_s;
      const float f7 = __uint_as_float(iv.w & 0xffff0000u) * inv_s;
      uint2 ov;
      ov.x = w5s_cvt_f32x4_e4m3x4(f0, f1, f2, f3);
      ov.y = w5s_cvt_f32x4_e4m3x4(f4, f5, f6, f7);
      dst_v[c] = ov;
    }
  } else {
    const int32_t vec4_cols = hidden >> 2;
    const uint2* src_v = reinterpret_cast<const uint2*>(
        input + static_cast<int64_t>(token) * hidden);
    uint32_t* dst_v = reinterpret_cast<uint32_t*>(
        output + dst_row * hidden);
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec4_cols; c += 256) {
      const uint2 iv = __ldg(src_v + c);
      const float f0 = __uint_as_float((iv.x & 0xffffu) << 16) * inv_s;
      const float f1 = __uint_as_float(iv.x & 0xffff0000u) * inv_s;
      const float f2 = __uint_as_float((iv.y & 0xffffu) << 16) * inv_s;
      const float f3 = __uint_as_float(iv.y & 0xffff0000u) * inv_s;
      dst_v[c] = w5s_cvt_f32x4_e4m3x4(f0, f1, f2, f3);
    }
  }
}

DeepseekV41W4A8P2cDispatch deepseek_v41_w4a8_dispatch_p2c(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    int64_t my_rank,
    int64_t p2c_slots,
    double static_scale,
    int64_t split_min_cnt) {
  CHECK(input.defined() && input.device().type() == torch::kPrivateUse1);
  check_gpu_contiguous(input, input.device(), torch::kBFloat16);
  check_gpu_contiguous(expert_ids, input.device(), torch::kInt64);
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(expert_ids.dim(), 2);
  CHECK_EQ(input.size(0), expert_ids.size(0));
  CHECK_LE(expert_ids.numel(), 768);
  CHECK_GT(static_scale, 0.0);
  CHECK_EQ(input.size(1) % 4, 0);
  CHECK(my_rank >= 0 && my_rank < 8);
  CHECK(p2c_slots > 0 && p2c_slots <= 42 && (p2c_slots % 7) == 0);
  torch::DeviceGuard guard(input.device());
  const int64_t total_slots = 48 + p2c_slots;
  const int64_t rows_per_expert = input.size(0);
  static const bool w8_cap32 = util::get_bool_env("XLLM_DSV41_W8_W4A8_CAP32", false);
  static const bool w6t_cap64 = util::get_bool_env("XLLM_DSV41_W6T_W4A8_CAP64", false);
  static const bool w7a_cap96 = util::get_bool_env("XLLM_DSV41_W7A_W4A8_CAP96", false);
  static const int64_t w7g_cap64_max_m = util::get_int_env("XLLM_DSV41_W7G_W4A8_CAP64_MAX_M", 64);
  const bool use_cap32 = w8_cap32 && rows_per_expert <= 32;
  const bool use_cap64 = !use_cap32 && w6t_cap64 && rows_per_expert <= w7g_cap64_max_m;
  const bool use_cap96 = !use_cap32 && !use_cap64 && w7a_cap96 && rows_per_expert > 64 && rows_per_expert <= 96;
  const int64_t capacity = use_cap32 ? int64_t{32}
      : (use_cap64 ? int64_t{64} : (use_cap96 ? int64_t{96} : ((rows_per_expert + 127) / 128 * 128)));
  torch::Tensor output = torch::empty({total_slots, capacity, input.size(1)},
                                      input.options().dtype(torch::kFloat8_e4m3fn));
  torch::Tensor scales = torch::empty({total_slots, capacity, 1},
                                      input.options().dtype(torch::kFloat32));
  torch::Tensor counts = torch::empty({total_slots},
                                      input.options().dtype(torch::kInt32));
  torch::Tensor route_rows = torch::empty(expert_ids.sizes(),
                                          input.options().dtype(torch::kInt32));
  torch::Tensor mapped_ids = torch::empty(expert_ids.sizes(),
                                          input.options().dtype(torch::kInt64));
  auto stream = current_musa_stream(input.device());
  w8_p2c_plan_kernel<<<1, 256, 0, stream>>>(
      expert_ids.data_ptr<int64_t>(),
      counts.data_ptr<int32_t>(),
      route_rows.data_ptr<int32_t>(),
      mapped_ids.data_ptr<int64_t>(),
      static_cast<int32_t>(expert_ids.numel()),
      static_cast<int32_t>(my_rank),
      static_cast<int32_t>(p2c_slots),
      static_cast<int32_t>(split_min_cnt));
  w8_p2c_quant_kernel<<<static_cast<uint32_t>(expert_ids.numel()), 256, 0, stream>>>(
      input.data_ptr<c10::BFloat16>(),
      mapped_ids.data_ptr<int64_t>(),
      route_rows.data_ptr<int32_t>(),
      output.data_ptr<c10::Float8_e4m3fn>(),
      scales.data_ptr<float>(),
      static_cast<int32_t>(input.size(1)),
      static_cast<int32_t>(expert_ids.size(1)),
      static_cast<int32_t>(capacity),
      static_cast<float>(static_scale));
  check_musa_kernel_launch("V4.1 W8H P2C dispatch+quant");
  return {output, scales, counts, route_rows, mapped_ids};
}

DeepseekV41W4A8Dispatch deepseek_v41_w4a8_dispatch(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    int64_t first_expert,
    int64_t local_experts,
    double static_scale) {
  return dispatch(input,
                  expert_ids,
                  first_expert,
                  local_experts,
                  static_scale,
                  false)
      .value();
}


// Wave 2 P5-1: Deterministic zero-atomic route planner for compact prefill dispatch.
// Assigns ascending route_rows[j] per local expert using warp ballot prefix sums
// and marks non-local routes -1, guaranteeing 100% bitwise repeatability for all shapes.
__global__ void __launch_bounds__(256) w8j_dispatch_det_plan_kernel(
    const int64_t* __restrict__ expert_ids,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ route_rows,
    int32_t total_routes,
    int32_t first_expert,
    int32_t local_experts) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (b >= local_experts) {
    const int32_t helper_id = b - local_experts;
    const int32_t num_helpers = static_cast<int32_t>(gridDim.x) - local_experts;
    const int32_t step = num_helpers * 256;
    for (int32_t j = helper_id * 256 + tid; j < total_routes; j += step) {
      const int64_t le = expert_ids[j] - static_cast<int64_t>(first_expert);
      if (le < 0 || le >= static_cast<int64_t>(local_experts)) {
        route_rows[j] = -1;
      }
    }
    return;
  }
  __shared__ int32_t s_wcnt[8];
  const int64_t target_exp = static_cast<int64_t>(first_expert + b);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const uint32_t lane_lt_mask = (1u << lane) - 1u;
  int32_t base_row = 0;
  const int32_t n_iters = (total_routes + 255) >> 8;
  for (int32_t it = 0; it < n_iters; ++it) {
    const int32_t j = (it << 8) + tid;
    const bool hit = (j < total_routes && expert_ids[j] == target_exp);
    const uint32_t m = __ballot_sync(0xffffffffu, hit);
    if (lane == 0) s_wcnt[warp] = __popc(m);
    __syncthreads();
    int32_t w_off = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) w_off += s_wcnt[w];
    }
    if (hit) {
      route_rows[j] = base_row + w_off + __popc(m & lane_lt_mask);
    }
    base_row += s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3] +
                s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
    __syncthreads();
  }
  if (tid == 0) counts[b] = base_row;
}

// Wave 2 P5-1: Deterministic zero-atomic FP8 coalesced copy using planned route_rows.
__global__ void __launch_bounds__(256) w8j_dispatch_fp8_copy_from_rows_kernel(
    const c10::Float8_e4m3fn* __restrict__ input,
    const int64_t* __restrict__ expert_ids,
    const int32_t* __restrict__ route_rows,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t hidden,
    int32_t topk,
    int32_t first_expert,
    int32_t capacity,
    float static_scale) {
  const int32_t route = static_cast<int32_t>(blockIdx.x);
  const int32_t row = route_rows[route];
  if (row < 0 || row >= capacity) {
    return;
  }
  const int64_t local_expert = expert_ids[route] - static_cast<int64_t>(first_expert);
  const int64_t dst_row = local_expert * static_cast<int64_t>(capacity) + static_cast<int64_t>(row);
  if (threadIdx.x == 0 && scales != nullptr) {
    scales[dst_row] = static_scale;
  }
  const int32_t token = route / topk;
  const int32_t vec16 = hidden >> 4;
  const uint4* src_v = reinterpret_cast<const uint4*>(input + static_cast<int64_t>(token) * hidden);
  uint4* dst_v = reinterpret_cast<uint4*>(output + dst_row * hidden);
  for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec16; c += 256) {
    dst_v[c] = __ldg(src_v + c);
  }
}

// Wave 2 P5-1: Deterministic zero-atomic BF16->FP8 quant+copy using planned route_rows.
__global__ void __launch_bounds__(256) w8j_dispatch_bf16_quant_from_rows_kernel(
    const c10::BFloat16* __restrict__ input,
    const int64_t* __restrict__ expert_ids,
    const int32_t* __restrict__ route_rows,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t hidden,
    int32_t topk,
    int32_t first_expert,
    int32_t capacity,
    float static_scale) {
  const int32_t route = static_cast<int32_t>(blockIdx.x);
  const int32_t row = route_rows[route];
  if (row < 0 || row >= capacity) {
    return;
  }
  const int64_t local_expert = expert_ids[route] - static_cast<int64_t>(first_expert);
  const int64_t dst_row = local_expert * static_cast<int64_t>(capacity) + static_cast<int64_t>(row);
  if (threadIdx.x == 0 && scales != nullptr) {
    scales[dst_row] = static_scale;
  }
  const int32_t token = route / topk;
  const float inv_s = 1.0f / static_scale;
  if ((hidden & 7) == 0) {
    const int32_t vec8_cols = hidden >> 3;
    const uint4* src_v = reinterpret_cast<const uint4*>(
        input + static_cast<int64_t>(token) * hidden);
    uint2* dst_v = reinterpret_cast<uint2*>(output + dst_row * hidden);
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec8_cols; c += 256) {
      const uint4 iv = __ldg(src_v + c);
      const float f0 = __uint_as_float((iv.x & 0xffffu) << 16) * inv_s;
      const float f1 = __uint_as_float(iv.x & 0xffff0000u) * inv_s;
      const float f2 = __uint_as_float((iv.y & 0xffffu) << 16) * inv_s;
      const float f3 = __uint_as_float(iv.y & 0xffff0000u) * inv_s;
      const float f4 = __uint_as_float((iv.z & 0xffffu) << 16) * inv_s;
      const float f5 = __uint_as_float(iv.z & 0xffff0000u) * inv_s;
      const float f6 = __uint_as_float((iv.w & 0xffffu) << 16) * inv_s;
      const float f7 = __uint_as_float(iv.w & 0xffff0000u) * inv_s;
      uint2 ov;
      ov.x = w5s_cvt_f32x4_e4m3x4(f0, f1, f2, f3);
      ov.y = w5s_cvt_f32x4_e4m3x4(f4, f5, f6, f7);
      dst_v[c] = ov;
    }
  } else {
    const int32_t vec4_cols = hidden >> 2;
    const uint2* src_v = reinterpret_cast<const uint2*>(
        input + static_cast<int64_t>(token) * hidden);
    uint32_t* dst_v = reinterpret_cast<uint32_t*>(
        output + dst_row * hidden);
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec4_cols; c += 256) {
      const uint2 iv = __ldg(src_v + c);
      const float f0 = __uint_as_float((iv.x & 0xffffu) << 16) * inv_s;
      const float f1 = __uint_as_float(iv.x & 0xffff0000u) * inv_s;
      const float f2 = __uint_as_float((iv.y & 0xffffu) << 16) * inv_s;
      const float f3 = __uint_as_float(iv.y & 0xffff0000u) * inv_s;
      dst_v[c] = w5s_cvt_f32x4_e4m3x4(f0, f1, f2, f3);
    }
  }
}

std::optional<DeepseekV41W4A8Dispatch> deepseek_v41_w4a8_dispatch_compact_prefill(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    int64_t first_expert,
    int64_t local_experts,
    double static_scale,
    int64_t max_cap) {
  CHECK(input.defined() && input.device().type() == torch::kPrivateUse1);
  CHECK(input.scalar_type() == torch::kFloat8_e4m3fn ||
        input.scalar_type() == torch::kUInt8 ||
        input.scalar_type() == torch::kBFloat16);
  CHECK(input.is_contiguous());
  check_gpu_contiguous(expert_ids, input.device(), torch::kInt64);
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(expert_ids.dim(), 2);
  CHECK_EQ(input.size(0), expert_ids.size(0));
  CHECK_GT(static_scale, 0.0);
  CHECK_EQ(input.size(1) % 16, 0);
  torch::DeviceGuard guard(input.device());
  auto stream = current_musa_stream(input.device());
  torch::Tensor counts =
      torch::zeros({local_experts}, input.options().dtype(torch::kInt32));
  const int32_t routes = static_cast<int32_t>(expert_ids.numel());
  static const bool w9_zero_sync_pf =
      util::get_bool_env("XLLM_DSV41_W9_ZERO_SYNC_PF_COMPACT", true);
  static const bool w9n_coarse_cap =
      util::get_bool_env("XLLM_DSV41_W9N_PF_COARSE_CAP", true);
  auto round_pf_cap = [&](int64_t raw_c) -> int64_t {
    const int64_t c = std::max<int64_t>(raw_c, 1);
    if (!w9n_coarse_cap) {
      return ((c + 31) / 32) * 32;
    }
    int64_t b = 32;
    if (c <= 32) b = 32;
    else if (c <= 64) b = 64;
    else if (c <= 128) b = 128;
    else if (c <= 256) b = 256;
    else if (c <= 512) b = 512;
    else b = ((c + 127) / 128) * 128;
    return std::min<int64_t>(b, ((max_cap + 31) / 32) * 32);
  };
  int64_t capacity = 0;
  int64_t max_cnt = 1;
  if (w9_zero_sync_pf && input.size(0) <= max_cap) {
    // 100% mathematically overflow-proof: each token routes to at most 1 slot per expert!
    capacity = round_pf_cap(input.size(0));
  } else {
    count_local_routes<<<(routes + 255) / 256, 256, 0, stream>>>(
        expert_ids.data_ptr<int64_t>(),
        counts.data_ptr<int32_t>(),
        routes,
        first_expert,
        local_experts);
    max_cnt = counts.max().item<int32_t>();
    if (max_cnt > max_cap) {
      return std::nullopt;
    }
    capacity = round_pf_cap(max_cnt);
    counts.zero_();
  }
  torch::Tensor output =
      torch::empty({local_experts, capacity, input.size(1)},
                   input.options().dtype(torch::kFloat8_e4m3fn));
  torch::Tensor scales =
      torch::empty({local_experts, capacity, 1},
                   input.options().dtype(torch::kFloat32));
  torch::Tensor route_rows =
      torch::empty(expert_ids.sizes(), input.options().dtype(torch::kInt32));
  if (max_cnt == 0) {
    route_rows.fill_(-1);
    return DeepseekV41W4A8Dispatch{output, scales, counts, route_rows};
  }
  static const bool w9i_pf_1wave =
      util::get_bool_env("XLLM_DSV41_W9I_1WAVE_W4A8", true);
  if ((input.scalar_type() == torch::kFloat8_e4m3fn ||
       input.scalar_type() == torch::kUInt8) &&
      w9i_pf_1wave && local_experts <= 48 && capacity <= 768 && (input.size(1) % 16) == 0) {
    const int64_t mps = static_cast<int64_t>(get_musa_mp_count(input.device().index()));
    const uint32_t g = static_cast<uint32_t>(
        std::max<int64_t>(local_experts + 1, std::min<int64_t>(mps, local_experts + 12)));
    w9i_dispatch_fp8_60blk_kernel<<<g, 256, 0, stream>>>(
        reinterpret_cast<const c10::Float8_e4m3fn*>(input.data_ptr()),
        expert_ids.data_ptr<int64_t>(),
        output.data_ptr<c10::Float8_e4m3fn>(),
        scales.data_ptr<float>(),
        counts.data_ptr<int32_t>(),
        route_rows.data_ptr<int32_t>(),
        routes,
        static_cast<int32_t>(input.size(1)),
        static_cast<int32_t>(expert_ids.size(1)),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(local_experts),
        static_cast<int32_t>(capacity),
        static_cast<float>(static_scale));
  } else {
    const uint32_t plan_grid = static_cast<uint32_t>(local_experts + 4);
    w8j_dispatch_det_plan_kernel<<<plan_grid, 256, 0, stream>>>(
        expert_ids.data_ptr<int64_t>(),
        counts.data_ptr<int32_t>(),
        route_rows.data_ptr<int32_t>(),
        routes,
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(local_experts));
    if (input.scalar_type() == torch::kFloat8_e4m3fn ||
        input.scalar_type() == torch::kUInt8) {
      w8j_dispatch_fp8_copy_from_rows_kernel<<<static_cast<uint32_t>(routes), 256, 0, stream>>>(
          reinterpret_cast<const c10::Float8_e4m3fn*>(input.data_ptr()),
          expert_ids.data_ptr<int64_t>(),
          route_rows.data_ptr<int32_t>(),
          output.data_ptr<c10::Float8_e4m3fn>(),
          scales.data_ptr<float>(),
          static_cast<int32_t>(input.size(1)),
          static_cast<int32_t>(expert_ids.size(1)),
          static_cast<int32_t>(first_expert),
          static_cast<int32_t>(capacity),
          static_cast<float>(static_scale));
    } else {
      w8j_dispatch_bf16_quant_from_rows_kernel<<<static_cast<uint32_t>(routes), 256, 0, stream>>>(
          input.data_ptr<c10::BFloat16>(),
          expert_ids.data_ptr<int64_t>(),
          route_rows.data_ptr<int32_t>(),
          output.data_ptr<c10::Float8_e4m3fn>(),
          scales.data_ptr<float>(),
          static_cast<int32_t>(input.size(1)),
          static_cast<int32_t>(expert_ids.size(1)),
          static_cast<int32_t>(first_expert),
          static_cast<int32_t>(capacity),
          static_cast<float>(static_scale));
    }
  }
  check_musa_kernel_launch("V4.1 W8J compact lookup prefill dispatch");
  return DeepseekV41W4A8Dispatch{output, scales, counts, route_rows};
}

std::optional<DeepseekV41W4A8Dispatch> deepseek_v41_w4a8_dispatch_compact(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    int64_t first_expert,
    int64_t local_experts,
    double static_scale) {
  return dispatch(
      input, expert_ids, first_expert, local_experts, static_scale, true);
}

std::pair<torch::Tensor, torch::Tensor> deepseek_v41_w4a8_quant_dispatched(
    const torch::Tensor& input,
    const torch::Tensor& counts,
    double static_scale) {
  CHECK(std::isfinite(static_scale) && static_scale >= 0.0);
  CHECK(input.defined() && input.device().type() == torch::kPrivateUse1);
  check_gpu_contiguous(input, input.device(), torch::kBFloat16);
  check_gpu_contiguous(counts, input.device(), torch::kInt32);
  CHECK_EQ(input.dim(), 3);
  CHECK_EQ(counts.dim(), 1);
  CHECK_EQ(counts.size(0), input.size(0));
  CHECK_GT(input.size(0), 0);
  CHECK_LE(input.size(0), 1024);
  CHECK_GT(input.size(1), 0);
  CHECK_LE(input.size(1), 512);
  CHECK_EQ(input.size(1) % 128, 0);
  CHECK_GT(input.size(2), 0);
  CHECK_LE(input.size(2), 65536);
  CHECK_EQ(input.size(2) % kGroupSize, 0);
  torch::DeviceGuard guard(input.device());
  torch::Tensor output =
      torch::empty_like(input, input.options().dtype(torch::kFloat8_e4m3fn));
  torch::Tensor scales =
      torch::empty({input.size(0),
                    input.size(1),
                    static_scale > 0.0 ? 1 : input.size(2) / kGroupSize},
                   input.options().dtype(torch::kFloat32));
  const dim3 grid(static_cast<uint32_t>(input.size(2) / kGroupSize),
                  1,
                  static_cast<uint32_t>(input.size(0)));
  quant_dispatched_kernel<<<grid,
                            dim3(32, 4),
                            0,
                            current_musa_stream(input.device())>>>(
      input.data_ptr<c10::BFloat16>(),
      counts.data_ptr<int32_t>(),
      output.data_ptr<c10::Float8_e4m3fn>(),
      scales.data_ptr<float>(),
      static_cast<int32_t>(input.size(2)),
      static_cast<int32_t>(input.size(1)),
      static_cast<float>(static_scale));
  check_musa_kernel_launch("V4.1 W4A8 DeepEP expert-prefix quantization");
  return {output, scales};
}

namespace {

std::pair<torch::Tensor, torch::Tensor> swiglu_quant(
    const torch::Tensor& gate_up,
    const torch::Tensor& counts,
    double limit,
    double static_scale,
    int32_t prefix_row_groups) {
  CHECK(std::isfinite(static_scale) && static_scale >= 0.0);
  CHECK(gate_up.defined() && gate_up.device().type() == torch::kPrivateUse1);
  check_gpu_contiguous(gate_up, gate_up.device(), torch::kBFloat16);
  check_gpu_contiguous(counts, gate_up.device(), torch::kInt32);
  CHECK_EQ(gate_up.dim(), 3);
  CHECK_EQ(counts.dim(), 1);
  CHECK_EQ(counts.size(0), gate_up.size(0));
  CHECK_GT(gate_up.size(1), 0);
  CHECK_GT(gate_up.size(2), 0);
  CHECK_EQ(gate_up.size(2) % (2 * kGroupSize), 0);
  CHECK(std::isfinite(limit) && limit > 0.0);
  torch::DeviceGuard guard(gate_up.device());
  const int64_t intermediate = gate_up.size(2) / 2;
  torch::Tensor output =
      torch::empty({gate_up.size(0), gate_up.size(1), intermediate},
                   gate_up.options().dtype(torch::kFloat8_e4m3fn));
  torch::Tensor scales =
      torch::empty({gate_up.size(0),
                    gate_up.size(1),
                    static_scale > 0.0 ? 1 : intermediate / kGroupSize},
                   gate_up.options().dtype(torch::kFloat32));
  const int64_t row_groups = (gate_up.size(1) + 3) / 4;
  const bool valid_prefix = prefix_row_groups > 0;
  const dim3 grid(
      static_cast<uint32_t>(intermediate / kGroupSize),
      static_cast<uint32_t>(
          valid_prefix ? std::min<int64_t>(row_groups, prefix_row_groups)
                       : row_groups),
      static_cast<uint32_t>(gate_up.size(0)));
  static const bool w5s_hw_fp8 =
      util::get_bool_env("XLLM_DSV41_W5S_HW_FP8_W4A8", true);
  static const bool fast_w4a8_q =
      util::get_bool_env("XLLM_DSV41_W5Q_FAST_W4A8_QUANT", false);
  static const bool w6o_compact_swiglu =
      util::get_bool_env("XLLM_DSV41_W6O_COMPACT_SWIGLU", true);
  static const int64_t w8_compact_swiglu_min_cap =
      util::get_int_env("XLLM_DSV41_W8_COMPACT_SWIGLU_MIN_CAP", 0);
  static const bool w9i_1wave_sw =
      util::get_bool_env("XLLM_DSV41_W9I_1WAVE_W4A8", false);
  static const bool w9p_blk8 =
      util::get_bool_env("XLLM_DSV41_W9P_FUSED_GU_SWIGLU", false);
  if (w9p_blk8 && static_scale > 0.0 && (intermediate % 8) == 0) {
    if (valid_prefix) {
      w9p_swiglu_quant_blk8_kernel<true>
          <<<grid, dim3(32, 4), 0, current_musa_stream(gate_up.device())>>>(
              gate_up.data_ptr<c10::BFloat16>(),
              counts.data_ptr<int32_t>(),
              output.data_ptr<c10::Float8_e4m3fn>(),
              scales.data_ptr<float>(),
              static_cast<int32_t>(intermediate),
              static_cast<int32_t>(gate_up.size(1)),
              static_cast<float>(limit),
              static_cast<float>(static_scale));
    } else {
      w9p_swiglu_quant_blk8_kernel<false>
          <<<grid, dim3(32, 4), 0, current_musa_stream(gate_up.device())>>>(
              gate_up.data_ptr<c10::BFloat16>(),
              counts.data_ptr<int32_t>(),
              output.data_ptr<c10::Float8_e4m3fn>(),
              scales.data_ptr<float>(),
              static_cast<int32_t>(intermediate),
              static_cast<int32_t>(gate_up.size(1)),
              static_cast<float>(limit),
              static_cast<float>(static_scale));
    }
  } else if (w5s_hw_fp8 && static_scale > 0.0 && (intermediate % kGroupSize) == 0) {
    const int64_t mps = static_cast<int64_t>(get_musa_mp_count(gate_up.device().index()));
    if (valid_prefix && w9i_1wave_sw && gate_up.size(0) <= mps &&
        (intermediate % 8) == 0 && gate_up.size(1) <= 128) {
      w9i_swiglu_quant_48blk_kernel<<<static_cast<uint32_t>(gate_up.size(0)), 256, 0, current_musa_stream(gate_up.device())>>>(
          gate_up.data_ptr<c10::BFloat16>(),
          counts.data_ptr<int32_t>(),
          output.data_ptr<c10::Float8_e4m3fn>(),
          scales.data_ptr<float>(),
          static_cast<int32_t>(intermediate),
          static_cast<int32_t>(gate_up.size(1)),
          static_cast<float>(limit),
          static_cast<float>(static_scale));
    } else if (valid_prefix && w6o_compact_swiglu && gate_up.size(0) <= 64 &&
        gate_up.size(1) >= w8_compact_swiglu_min_cap) {
      w6o_swiglu_quant_static_compact_kernel<<<static_cast<uint32_t>(mps), 256, 0, current_musa_stream(gate_up.device())>>>(
          gate_up.data_ptr<c10::BFloat16>(),
          counts.data_ptr<int32_t>(),
          output.data_ptr<c10::Float8_e4m3fn>(),
          scales.data_ptr<float>(),
          static_cast<int32_t>(gate_up.size(0)),
          static_cast<int32_t>(intermediate),
          static_cast<int32_t>(gate_up.size(1)),
          static_cast<float>(limit),
          static_cast<float>(static_scale));
    } else if (valid_prefix) {
      w5s_swiglu_quant_static_hw_kernel<true>
          <<<grid, dim3(32, 4), 0, current_musa_stream(gate_up.device())>>>(
              gate_up.data_ptr<c10::BFloat16>(),
              counts.data_ptr<int32_t>(),
              output.data_ptr<c10::Float8_e4m3fn>(),
              scales.data_ptr<float>(),
              static_cast<int32_t>(intermediate),
              static_cast<int32_t>(gate_up.size(1)),
              static_cast<float>(limit),
              static_cast<float>(static_scale));
    } else {
      w5s_swiglu_quant_static_hw_kernel<false>
          <<<grid, dim3(32, 4), 0, current_musa_stream(gate_up.device())>>>(
              gate_up.data_ptr<c10::BFloat16>(),
              counts.data_ptr<int32_t>(),
              output.data_ptr<c10::Float8_e4m3fn>(),
              scales.data_ptr<float>(),
              static_cast<int32_t>(intermediate),
              static_cast<int32_t>(gate_up.size(1)),
              static_cast<float>(limit),
              static_cast<float>(static_scale));
    }
  } else if (fast_w4a8_q && valid_prefix && prefix_row_groups == 1 &&
      static_scale > 0.0 && (intermediate % 8) == 0 && gate_up.size(1) <= 128) {
    swiglu_quant_static_vec8_kernel<<<static_cast<uint32_t>(gate_up.size(0)),
                                      256,
                                      0,
                                      current_musa_stream(gate_up.device())>>>(
        gate_up.data_ptr<c10::BFloat16>(),
        counts.data_ptr<int32_t>(),
        output.data_ptr<c10::Float8_e4m3fn>(),
        scales.data_ptr<float>(),
        static_cast<int32_t>(intermediate),
        static_cast<int32_t>(gate_up.size(1)),
        static_cast<float>(limit),
        static_cast<float>(static_scale));
  } else if (valid_prefix) {
    swiglu_quant_kernel<true>
        <<<grid, dim3(32, 4), 0, current_musa_stream(gate_up.device())>>>(
            gate_up.data_ptr<c10::BFloat16>(),
            counts.data_ptr<int32_t>(),
            output.data_ptr<c10::Float8_e4m3fn>(),
            scales.data_ptr<float>(),
            static_cast<int32_t>(intermediate),
            static_cast<int32_t>(gate_up.size(1)),
            static_cast<float>(limit),
            static_cast<float>(static_scale));
  } else {
    swiglu_quant_kernel<false>
        <<<grid, dim3(32, 4), 0, current_musa_stream(gate_up.device())>>>(
            gate_up.data_ptr<c10::BFloat16>(),
            counts.data_ptr<int32_t>(),
            output.data_ptr<c10::Float8_e4m3fn>(),
            scales.data_ptr<float>(),
            static_cast<int32_t>(intermediate),
            static_cast<int32_t>(gate_up.size(1)),
            static_cast<float>(limit),
            static_cast<float>(static_scale));
  }
  check_musa_kernel_launch("V4.1 W4A8 SwiGLU group128 quantization");
  return {output, scales};
}

}  // namespace

std::pair<torch::Tensor, torch::Tensor> deepseek_v41_w4a8_swiglu_quant(
    const torch::Tensor& gate_up,
    const torch::Tensor& counts,
    double limit,
    double static_scale,
    bool valid_prefix) {
  return swiglu_quant(gate_up,
                      counts,
                      limit,
                      static_scale,
                      /*prefix_row_groups=*/valid_prefix ? 1 : 0);
}

std::pair<torch::Tensor, torch::Tensor>
deepseek_v41_w4a8_swiglu_quant_prefill_parallel(const torch::Tensor& gate_up,
                                                const torch::Tensor& counts,
                                                double limit,
                                                double static_scale) {
  return swiglu_quant(gate_up,
                      counts,
                      limit,
                      static_scale,
                      /*prefix_row_groups=*/8);
}

torch::Tensor deepseek_v41_w4a8_combine(const torch::Tensor& expert_output,
                                        const torch::Tensor& expert_ids,
                                        const torch::Tensor& route_rows,
                                        const torch::Tensor& route_weights,
                                        int64_t first_expert,
                                        bool output_bf16) {
  CHECK(expert_output.defined() &&
        expert_output.device().type() == torch::kPrivateUse1);
  check_gpu_contiguous(expert_output, expert_output.device(), torch::kBFloat16);
  check_gpu_contiguous(expert_ids, expert_output.device(), torch::kInt64);
  check_gpu_contiguous(route_rows, expert_output.device(), torch::kInt32);
  check_gpu_contiguous(route_weights, expert_output.device(), torch::kFloat32);
  CHECK_EQ(expert_output.dim(), 3);
  CHECK_EQ(expert_ids.dim(), 2);
  CHECK_EQ(expert_ids.sizes(), route_rows.sizes());
  CHECK_EQ(expert_ids.sizes(), route_weights.sizes());
  CHECK_GT(expert_ids.size(0), 0);
  CHECK_GT(expert_output.size(2), 0);
  torch::DeviceGuard guard(expert_output.device());
  const dim3 grid(static_cast<uint32_t>((expert_output.size(2) + 255) / 256),
                  static_cast<uint32_t>(expert_ids.size(0)));
  if (output_bf16) {
    torch::Tensor output =
        torch::empty({expert_ids.size(0), expert_output.size(2)},
                     expert_output.options().dtype(torch::kBFloat16));
    static const bool fast_combine =
        util::get_bool_env("XLLM_DSV41_W5R_FAST_COMBINE", false);
    if (fast_combine && (expert_output.size(2) % 8) == 0 && expert_ids.size(1) <= 16) {
      const dim3 vgrid(static_cast<uint32_t>(((expert_output.size(2) >> 3) + 63) / 64),
                       static_cast<uint32_t>(expert_ids.size(0)));
      combine_vec8_bf16_kernel<<<vgrid, 64, 0, current_musa_stream(expert_output.device())>>>(
          expert_output.data_ptr<c10::BFloat16>(),
          expert_ids.data_ptr<int64_t>(),
          route_rows.data_ptr<int32_t>(),
          route_weights.data_ptr<float>(),
          output.data_ptr<c10::BFloat16>(),
          static_cast<int32_t>(expert_output.size(2)),
          static_cast<int32_t>(expert_ids.size(1)),
          static_cast<int32_t>(first_expert),
          static_cast<int32_t>(expert_output.size(1)));
      check_musa_kernel_launch("V4.1 W5R vec8 weighted combine BF16");
      return output;
    }
    combine_kernel_bf16<<<grid,
                          256,
                          0,
                          current_musa_stream(expert_output.device())>>>(
        expert_output.data_ptr<c10::BFloat16>(),
        expert_ids.data_ptr<int64_t>(),
        route_rows.data_ptr<int32_t>(),
        route_weights.data_ptr<float>(),
        output.data_ptr<c10::BFloat16>(),
        static_cast<int32_t>(expert_output.size(2)),
        static_cast<int32_t>(expert_ids.size(1)),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(expert_output.size(1)));
    check_musa_kernel_launch("V4.1 W4A8 weighted combine BF16");
    return output;
  }
  torch::Tensor output =
      torch::empty({expert_ids.size(0), expert_output.size(2)},
                   expert_output.options().dtype(torch::kFloat32));
  combine_kernel<<<grid, 256, 0, current_musa_stream(expert_output.device())>>>(
      expert_output.data_ptr<c10::BFloat16>(),
      expert_ids.data_ptr<int64_t>(),
      route_rows.data_ptr<int32_t>(),
      route_weights.data_ptr<float>(),
      output.data_ptr<float>(),
      static_cast<int32_t>(expert_output.size(2)),
      static_cast<int32_t>(expert_ids.size(1)),
      static_cast<int32_t>(first_expert),
      static_cast<int32_t>(expert_output.size(1)));
  check_musa_kernel_launch("V4.1 W4A8 weighted combine");
  return output;
}

namespace {
__global__ void count_global_experts_kernel(const int64_t* __restrict__ ids,
                                            int32_t* __restrict__ counts,
                                            int routes,
                                            int num_experts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= routes) return;
  const int64_t e = ids[i];
  if (e >= 0 && e < num_experts) {
    atomicAdd(counts + e, 1);
  }
}

__global__ void count_global_and_rem_experts_kernel(
    const int64_t* __restrict__ ids,
    int32_t* __restrict__ counts2d,
    int routes,
    int topk,
    int token_rem,
    int num_experts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= routes) return;
  const int64_t e = ids[i];
  if (e >= 0 && e < num_experts) {
    atomicAdd(counts2d + e, 1);
    const int tok = i / topk;
    if ((tok & 7) == token_rem) {
      atomicAdd(counts2d + num_experts + e, 1);
    }
  }
}

__global__ void ragged_route_counts_unified(const int64_t* __restrict__ ids,
                                            const int32_t* __restrict__ expert_map,
                                            int32_t* __restrict__ counts,
                                            int32_t* __restrict__ links,
                                            int routes,
                                            int topk,
                                            int token_rem,
                                            int map_size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= routes) return;
  const int64_t g = ids[i];
  if (g < 0 || g >= map_size) {
    links[i] = -1;
    return;
  }
  const int32_t entry = expert_map[g];
  if (entry < 0) {
    links[i] = -1;
    return;
  }
  const bool is_shared = (entry & 0x40000000) != 0;
  if (is_shared) {
    const int tok = i / topk;
    if ((tok & 7) != token_rem) {
      links[i] = -1;
      return;
    }
  }
  const int32_t slot = entry & 0x3fffffff;
  links[i] = atomicAdd(counts + slot, 1);
}

__device__ __forceinline__ c10::Float8_e4m3fn route_value(c10::BFloat16 x, float scale);
__device__ __forceinline__ c10::Float8_e4m3fn route_value(uint8_t x, float);

template <typename Input>
__global__ void ragged_pack_tokens_unified(const Input* __restrict__ input,
                                           const int64_t* __restrict__ ids,
                                           const int32_t* __restrict__ expert_map,
                                           const int32_t* __restrict__ offsets,
                                           int32_t* __restrict__ links,
                                           int32_t* __restrict__ labels,
                                           c10::Float8_e4m3fn* __restrict__ q,
                                           int hidden,
                                           int topk,
                                           float scale) {
  const int token = blockIdx.x;
  __shared__ int s_slots[32];
  if (threadIdx.x < topk) {
    const int route = token * topk + threadIdx.x;
    const int local = links[route];
    int slot = -1;
    if (local >= 0) {
      const int me = expert_map[ids[route]] & 0x3fffffff;
      slot = offsets[me] + local;
      labels[slot] = me;
    }
    links[route] = slot;
    s_slots[threadIdx.x] = slot;
  }
  __syncthreads();
  const int64_t in = static_cast<int64_t>(token) * hidden;
  if constexpr (sizeof(Input) == 1) {
    const int vec_w = hidden >> 4;
    const uint4* src_v = reinterpret_cast<const uint4*>(input + in);
    for (int k = 0; k < topk; ++k) {
      const int slot = s_slots[k];
      if (slot >= 0) {
        uint4* dst_v =
            reinterpret_cast<uint4*>(q + static_cast<int64_t>(slot) * hidden);
        for (int i = threadIdx.x; i < vec_w; i += blockDim.x) {
          dst_v[i] = src_v[i];
        }
      }
    }
  } else {
    for (int k = 0; k < topk; ++k) {
      const int slot = s_slots[k];
      if (slot >= 0) {
        const int64_t out = static_cast<int64_t>(slot) * hidden;
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
          q[out + i] = route_value(input[in + i], scale);
        }
      }
    }
  }
}


// Deterministic 3-pass block-histogram + block-prefix + ascending-route assignment (zero atomicAdd, e <= 64).
__global__ void __launch_bounds__(256) ragged_route_block_hist_kernel(
    const int64_t* __restrict__ ids,
    int32_t* __restrict__ block_counts,
    int routes,
    int64_t first,
    int experts,
    int topk,
    int token_parity,
    uint64_t skip_mask) {
  __shared__ int32_t s_cnt[64];
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 64) s_cnt[tid] = 0;
  __syncthreads();
  const int i = static_cast<int>(blockIdx.x) * 256 + tid;
  if (i < routes) {
    bool valid = true;
    if (token_parity >= 0 && (((i / topk) & 1) != token_parity)) valid = false;
    const int64_t e = ids[i] - first;
    if (valid && e >= 0 && e < experts && !(e < 64 && ((skip_mask >> e) & 1ULL))) {
      atomicAdd(&s_cnt[static_cast<int>(e)], 1);
    }
  }
  __syncthreads();
  if (tid < experts) {
    block_counts[static_cast<int>(blockIdx.x) * experts + tid] = s_cnt[tid];
  }
}

__global__ void __launch_bounds__(64) ragged_route_block_prefix_kernel(
    const int32_t* __restrict__ block_counts,
    int32_t* __restrict__ block_offsets,
    int32_t* __restrict__ counts,
    int num_blocks,
    int experts) {
  const int e = static_cast<int>(threadIdx.x);
  if (e >= experts) return;
  int32_t acc = 0;
  for (int b = 0; b < num_blocks; ++b) {
    const int idx = b * experts + e;
    block_offsets[idx] = acc;
    acc += block_counts[idx];
  }
  counts[e] = acc;
}

__global__ void __launch_bounds__(256) ragged_route_assign_det_kernel(
    const int64_t* __restrict__ ids,
    const int32_t* __restrict__ block_offsets,
    int32_t* __restrict__ links,
    int routes,
    int64_t first,
    int experts,
    int topk,
    int token_parity,
    uint64_t skip_mask) {
  __shared__ int8_t s_re[256];
  __shared__ int32_t s_loc[256];
  const int tid = static_cast<int>(threadIdx.x);
  const int base = static_cast<int>(blockIdx.x) * 256;
  const int i = base + tid;
  const int chunk_n = min(256, routes - base);
  int8_t my_e = -1;
  if (i < routes) {
    bool valid = true;
    if (token_parity >= 0 && (((i / topk) & 1) != token_parity)) valid = false;
    const int64_t e = ids[i] - first;
    if (valid && e >= 0 && e < experts && !(e < 64 && ((skip_mask >> e) & 1ULL))) {
      my_e = static_cast<int8_t>(e);
    }
  }
  s_re[tid] = my_e;
  s_loc[tid] = -1;
  __syncthreads();
  if (tid < experts) {
    int32_t c = block_offsets[static_cast<int>(blockIdx.x) * experts + tid];
    const int8_t target = static_cast<int8_t>(tid);
    for (int j = 0; j < chunk_n; ++j) {
      if (s_re[j] == target) {
        s_loc[j] = c++;
      }
    }
  }
  __syncthreads();
  if (i < routes) {
    links[i] = s_loc[tid];
  }
}

__global__ void ragged_route_counts(const int64_t* ids,
                                    int32_t* counts,
                                    int32_t* links,
                                    int routes,
                                    int first,
                                    int experts,
                                    int topk,
                                    int token_parity,
                                    uint64_t skip_mask) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= routes) return;
  if (token_parity >= 0 && (((i / topk) & 1) != token_parity)) {
    links[i] = -1;
    return;
  }
  const int64_t e = ids[i] - first;
  if (e < 0 || e >= experts || (e < 64 && ((skip_mask >> e) & 1ULL))) {
    links[i] = -1;
    return;
  }
  links[i] = atomicAdd(counts + e, 1);
}

__global__ void ragged_route_counts_mapped(const int64_t* __restrict__ ids,
                                           const int32_t* __restrict__ expert_map,
                                           int32_t* __restrict__ counts,
                                           int32_t* __restrict__ links,
                                           int routes,
                                           int topk,
                                           int token_rem,
                                           int map_size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= routes) return;
  const int tok = i / topk;
  if ((tok & 7) != token_rem) {
    links[i] = -1;
    return;
  }
  const int64_t g = ids[i];
  if (g < 0 || g >= map_size) {
    links[i] = -1;
    return;
  }
  const int32_t me = expert_map[g];
  links[i] = me < 0 ? -1 : atomicAdd(counts + me, 1);
}

__device__ __forceinline__ c10::Float8_e4m3fn route_value(c10::BFloat16 x, float scale);
__device__ __forceinline__ c10::Float8_e4m3fn route_value(uint8_t x, float);

template <typename Input>
__global__ void ragged_pack_tokens_mapped(const Input* __restrict__ input,
                                          const int64_t* __restrict__ ids,
                                          const int32_t* __restrict__ expert_map,
                                          const int32_t* __restrict__ offsets,
                                          int32_t* __restrict__ links,
                                          int32_t* __restrict__ labels,
                                          c10::Float8_e4m3fn* __restrict__ q,
                                          int hidden,
                                          int topk,
                                          int token_rem,
                                          float scale) {
  const int token = blockIdx.x * 8 + token_rem;
  __shared__ int s_slots[32];
  if (threadIdx.x < topk) {
    const int route = token * topk + threadIdx.x;
    const int local = links[route];
    int slot = -1;
    if (local >= 0) {
      const int me = expert_map[ids[route]];
      slot = offsets[me] + local;
      labels[slot] = me;
    }
    links[route] = slot;
    s_slots[threadIdx.x] = slot;
  }
  __syncthreads();
  const int64_t in = static_cast<int64_t>(token) * hidden;
  if constexpr (sizeof(Input) == 1) {
    const int vec_w = hidden >> 4;
    const uint4* src_v = reinterpret_cast<const uint4*>(input + in);
    for (int k = 0; k < topk; ++k) {
      const int slot = s_slots[k];
      if (slot >= 0) {
        uint4* dst_v =
            reinterpret_cast<uint4*>(q + static_cast<int64_t>(slot) * hidden);
        for (int i = threadIdx.x; i < vec_w; i += blockDim.x) {
          dst_v[i] = src_v[i];
        }
      }
    }
  } else {
    for (int k = 0; k < topk; ++k) {
      const int slot = s_slots[k];
      if (slot >= 0) {
        const int64_t out = static_cast<int64_t>(slot) * hidden;
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
          q[out + i] = route_value(input[in + i], scale);
        }
      }
    }
  }
}

__global__ void ragged_combine_tokens_bf16_add_strided(
    const c10::BFloat16* __restrict__ expert,
    const int32_t* __restrict__ links,
    const float* __restrict__ weights,
    c10::BFloat16* __restrict__ output,
    int width,
    int topk,
    int token_rem) {
  const int token = blockIdx.x * 8 + token_rem;
  __shared__ int s_rows[32];
  __shared__ float s_w[32];
  __shared__ int s_n;
  if (threadIdx.x == 0) {
    int n = 0;
    for (int k = 0; k < topk; ++k) {
      const int route = token * topk + k;
      const int row = links[route];
      if (row >= 0) {
        s_w[n] = weights[route];
        s_rows[n] = row;
        ++n;
      }
    }
    s_n = n;
  }
  __syncthreads();
  const int n = s_n;
  if (n == 0) return;
  if ((width & 7) == 0) {
    const int vec_w = width >> 3;
    uint4* out_v =
        reinterpret_cast<uint4*>(output + static_cast<int64_t>(token) * width);
    for (int v = threadIdx.x; v < vec_w; v += blockDim.x) {
      const uint4 cur = out_v[v];
      const c10::BFloat16* cur_b = reinterpret_cast<const c10::BFloat16*>(&cur);
      float acc[8];
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        acc[t] = static_cast<float>(cur_b[t]);
      }
      for (int j = 0; j < n; ++j) {
        const float wj = s_w[j];
        const uint4 ld = reinterpret_cast<const uint4*>(
            expert + static_cast<int64_t>(s_rows[j]) * width)[v];
        const c10::BFloat16* b = reinterpret_cast<const c10::BFloat16*>(&ld);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          acc[t] += wj * static_cast<float>(b[t]);
        }
      }
      uint4 st;
      c10::BFloat16* o = reinterpret_cast<c10::BFloat16*>(&st);
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        o[t] = static_cast<c10::BFloat16>(acc[t]);
      }
      out_v[v] = st;
    }
    return;
  }
  for (int col = threadIdx.x; col < width; col += blockDim.x) {
    float sum = static_cast<float>(
        output[static_cast<int64_t>(token) * width + col]);
    for (int j = 0; j < n; ++j) {
      sum += s_w[j] *
             static_cast<float>(
                 expert[static_cast<int64_t>(s_rows[j]) * width + col]);
    }
    output[static_cast<int64_t>(token) * width + col] =
        static_cast<c10::BFloat16>(sum);
  }
}

__global__ void ragged_offsets(const int32_t* counts,
                               int32_t* offsets,
                               int experts,
                               int alignment) {
  int total = 0;
  for (int e = 0; e < experts; ++e) {
    offsets[e] = total;
    total += (counts[e] + alignment - 1) / alignment * alignment;
  }
  offsets[experts] = total;
}

__device__ __forceinline__ c10::Float8_e4m3fn route_value(c10::BFloat16 x,
                                                          float scale) {
  return c10::Float8_e4m3fn(
      fminf(448.f, fmaxf(-448.f, static_cast<float>(x) / scale)));
}

__device__ __forceinline__ c10::Float8_e4m3fn route_value(uint8_t x, float) {
  return c10::Float8_e4m3fn(x, c10::Float8_e4m3fn::from_bits());
}

__global__ void pack_gather_fp8_kernel(const c10::BFloat16* input,
                                       uint8_t* packed,
                                       int64_t n,
                                       float scale) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < n) packed[index] = route_value(input[index], scale).x;
}

template <typename Input>
__global__ void ragged_pack_static(const Input* input,
                                   const int64_t* ids,
                                   const int32_t* offsets,
                                   int32_t* links,
                                   int32_t* labels,
                                   c10::Float8_e4m3fn* q,
                                   int hidden,
                                   int topk,
                                   int first,
                                   float scale) {
  const int route = blockIdx.x;
  __shared__ int slot;
  if (threadIdx.x == 0) {
    const int local = links[route];
    slot = local < 0 ? -1 : offsets[ids[route] - first] + local;
    links[route] = slot;
    if (slot >= 0) labels[slot] = static_cast<int32_t>(ids[route] - first);
  }
  __syncthreads();
  if (slot < 0) return;
  const int64_t in = static_cast<int64_t>(route / topk) * hidden;
  const int64_t out = static_cast<int64_t>(slot) * hidden;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    q[out + i] = route_value(input[in + i], scale);
  }
}

static torch::Tensor cached_const_scale_f32(const c10::Device& dev,
                                            double val,
                                            int64_t rows) {
  static std::mutex mu;
  static std::map<std::pair<int32_t, uint64_t>, torch::Tensor> cache;
  uint64_t bits = 0;
  std::memcpy(&bits, &val, sizeof(bits));
  const auto key = std::make_pair(static_cast<int32_t>(dev.index()), bits);
  std::lock_guard<std::mutex> lk(mu);
  auto& t = cache[key];
  if (!t.defined() || t.size(0) < rows) {
    const int64_t cap = std::max<int64_t>(65536, rows);
    t = torch::full({cap, 1},
                    val,
                    torch::TensorOptions().dtype(torch::kFloat32).device(dev));
  }
  return t.narrow(0, 0, rows);
}

__global__ void ragged_swiglu_static(const c10::BFloat16* source,
                                     const int32_t* labels,
                                     c10::Float8_e4m3fn* q,
                                     int width,
                                     float limit,
                                     float inverse,
                                     bool blk8_interleaved = false) {
  const int row = blockIdx.x;
  const int64_t start = static_cast<int64_t>(row) * width;
  if (labels[row] < 0) {
    const c10::Float8_e4m3fn z(0.f);
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
      q[start + col] = z;
    }
    return;
  }
  if (blk8_interleaved) {
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
      const int g_col = ((col >> 3) << 4) | (col & 7);
      const float gate =
          fminf(static_cast<float>(source[2 * start + g_col]), limit);
      const float up = fminf(
          limit,
          fmaxf(-limit, static_cast<float>(source[2 * start + g_col + 8])));
      q[start + col] = c10::Float8_e4m3fn(fminf(
          448.f, fmaxf(-448.f, (gate / (1.f + __expf(-gate))) * up * inverse)));
    }
    return;
  }
  for (int col = threadIdx.x; col < width; col += blockDim.x) {
    const float gate =
        fminf(static_cast<float>(source[2 * start + col]), limit);
    const float up = fminf(
        limit,
        fmaxf(-limit, static_cast<float>(source[2 * start + width + col])));
    q[start + col] = c10::Float8_e4m3fn(fminf(
        448.f, fmaxf(-448.f, (gate / (1.f + __expf(-gate))) * up * inverse)));
  }
}

__global__ void ragged_combine_fp32(const c10::BFloat16* expert,
                                    const int32_t* links,
                                    const float* weights,
                                    float* output,
                                    int width,
                                    int topk) {
  const int token = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  float sum = 0.f;
  for (int k = 0; k < topk; ++k) {
    const int route = token * topk + k;
    const int row = links[route];
    if (row >= 0)
      sum +=
          weights[route] *
          static_cast<float>(expert[static_cast<int64_t>(row) * width + col]);
  }
  output[static_cast<int64_t>(token) * width + col] = sum;
}

__global__ void ragged_combine_bf16(const c10::BFloat16* expert,
                                    const int32_t* links,
                                    const float* weights,
                                    c10::BFloat16* output,
                                    int width,
                                    int topk) {
  const int token = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  float sum = 0.f;
  for (int k = 0; k < topk; ++k) {
    const int route = token * topk + k;
    const int row = links[route];
    if (row >= 0)
      sum +=
          weights[route] *
          static_cast<float>(expert[static_cast<int64_t>(row) * width + col]);
  }
  output[static_cast<int64_t>(token) * width + col] =
      static_cast<c10::BFloat16>(sum);
}

// Round 14: token-block geometry for the pack/combine. The per-route
// (128K blocks, 7/8 early-returning on EP8) and per-(token, col-chunk)
// (320K ~1KB blocks) grids measured 4-5x below the memory limit — the
// block dispatch dominates. One block per token (with the topk loop and
// the route resolution in shared memory) keeps the access pattern and
// semantics identical and restores the memory-bound rate.
template <typename Input>
__global__ void ragged_pack_tokens(const Input* input,
                                    const int64_t* ids,
                                    const int32_t* offsets,
                                    int32_t* links,
                                    int32_t* labels,
                                    c10::Float8_e4m3fn* q,
                                    int hidden,
                                    int topk,
                                    int first,
                                    float scale) {
  const int token = blockIdx.x;
  // Round 18: resolve every route's slot ONCE (thread k handles route k)
  // then copy without further barriers — the R14 two-sync-per-iteration
  // variant measured 14% slower than the route-block original and was
  // reverted; the single barrier removes that overhead.
  __shared__ int s_slots[32];
  if (threadIdx.x < topk) {
    const int route = token * topk + threadIdx.x;
    const int local = links[route];
    const int slot =
        local < 0 ? -1 : offsets[ids[route] - first] + local;
    links[route] = slot;
    if (slot >= 0) {
      labels[slot] = static_cast<int32_t>(ids[route] - first);
    }
    s_slots[threadIdx.x] = slot;
  }
  __syncthreads();
  const int64_t in = static_cast<int64_t>(token) * hidden;
  if constexpr (sizeof(Input) == 1) {
    const int vec_w = hidden >> 4;
    const uint4* src_v = reinterpret_cast<const uint4*>(input + in);
    for (int k = 0; k < topk; ++k) {
      const int slot = s_slots[k];
      if (slot >= 0) {
        uint4* dst_v = reinterpret_cast<uint4*>(q + static_cast<int64_t>(slot) * hidden);
        for (int i = threadIdx.x; i < vec_w; i += blockDim.x) {
          dst_v[i] = src_v[i];
        }
      }
    }
  } else {
    for (int k = 0; k < topk; ++k) {
      const int slot = s_slots[k];
      if (slot >= 0) {
        const int64_t out = static_cast<int64_t>(slot) * hidden;
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
          q[out + i] = route_value(input[in + i], scale);
        }
      }
    }
  }
}

// R37: vectorized pack — same token-block geometry and slot resolution,
// but each thread moves a 16-byte vector of inputs per iteration instead
// of one scalar element (pack<u8> measured ~515 GB/s effective, 1B per
// thread; 13.27 -> ~5.2 ms). route_value is applied elementwise on the
// unpacked values, so the packed fp8 bytes are identical to the scalar
// kernel. The swiglu/combine movers measured at the bandwidth floor in
// the round-1 mechanism gate and stay on their original kernels.
template <typename Input>
__global__ void ragged_pack_tokens_vec8(const Input* input,
                                        const int64_t* ids,
                                        const int32_t* offsets,
                                        int32_t* links,
                                        int32_t* labels,
                                        c10::Float8_e4m3fn* q,
                                        int hidden,
                                        int topk,
                                        int first,
                                        float scale) {
  constexpr int kVec = static_cast<int>(sizeof(uint4)) /
                       static_cast<int>(sizeof(Input));
  const int token = blockIdx.x;
  __shared__ int s_slots[32];
  __shared__ int s_valid[32];
  __shared__ int s_nvalid;
  if (threadIdx.x < topk) {
    const int route = token * topk + threadIdx.x;
    const int local = links[route];
    const int slot =
        local < 0 ? -1 : offsets[ids[route] - first] + local;
    links[route] = slot;
    if (slot >= 0) {
      labels[slot] = static_cast<int32_t>(ids[route] - first);
    }
    s_slots[threadIdx.x] = slot;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int nv = 0;
    for (int k = 0; k < topk; ++k) {
      if (s_slots[k] >= 0) s_valid[nv++] = s_slots[k];
    }
    s_nvalid = nv;
  }
  __syncthreads();
  const int n_valid = s_nvalid;
  if (n_valid == 0) return;
  const int64_t in = static_cast<int64_t>(token) * hidden;
  const int chunks = hidden / kVec;
  const uint4* __restrict__ src = reinterpret_cast<const uint4*>(input + in);
  if constexpr (kVec == 16) {
    // Wave 9.6a: Input == uint8_t (pre-packed FP8) is a raw byte identity!
    // Load each uint4 ONCE via __ldg and scatter directly to all n_valid local slots!
    for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
      const uint4 raw = __ldg(src + c);
      for (int j = 0; j < n_valid; ++j) {
        const int64_t out = static_cast<int64_t>(s_valid[j]) * hidden;
        reinterpret_cast<uint4*>(q + out)[c] = raw;
      }
    }
  } else {
    for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
      const uint4 raw = __ldg(src + c);
      Input in_elems[kVec];
      memcpy(in_elems, &raw, sizeof(uint4));
      c10::Float8_e4m3fn out_elems[kVec];
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        out_elems[j] = route_value(in_elems[j], scale);
      }
      uint2 oraw;
      memcpy(&oraw, out_elems, sizeof(uint2));
      for (int j = 0; j < n_valid; ++j) {
        const int64_t out = static_cast<int64_t>(s_valid[j]) * hidden;
        reinterpret_cast<uint2*>(q + out)[c] = oraw;
      }
    }
  }
}

__global__ void ragged_combine_tokens_bf16(const c10::BFloat16* expert,
                                           const int32_t* links,
                                           const float* weights,
                                           c10::BFloat16* output,
                                           int width,
                                           int topk) {
  const int token = blockIdx.x;
  __shared__ int s_rows[32];
  __shared__ float s_w[32];
  __shared__ int s_n;
  if (threadIdx.x == 0) {
    int n = 0;
    for (int k = 0; k < topk; ++k) {
      const int route = token * topk + k;
      const int row = links[route];
      if (row >= 0) {
        s_w[n] = weights[route];
        s_rows[n] = row;
        ++n;
      }
    }
    s_n = n;
  }
  __syncthreads();
  const int n = s_n;
  if ((width & 7) == 0) {
    const int vec_w = width >> 3;
    uint4* out_v = reinterpret_cast<uint4*>(output + static_cast<int64_t>(token) * width);
    if (n == 0) {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      for (int v = threadIdx.x; v < vec_w; v += blockDim.x) {
        out_v[v] = z;
      }
      return;
    }
    for (int v = threadIdx.x; v < vec_w; v += blockDim.x) {
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int j = 0; j < n; ++j) {
        const float wj = s_w[j];
        const uint4 ld = reinterpret_cast<const uint4*>(
            expert + static_cast<int64_t>(s_rows[j]) * width)[v];
        const c10::BFloat16* b = reinterpret_cast<const c10::BFloat16*>(&ld);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          acc[t] += wj * static_cast<float>(b[t]);
        }
      }
      uint4 st;
      c10::BFloat16* o = reinterpret_cast<c10::BFloat16*>(&st);
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        o[t] = static_cast<c10::BFloat16>(acc[t]);
      }
      out_v[v] = st;
    }
    return;
  }
  for (int col = threadIdx.x; col < width; col += blockDim.x) {
    float sum = 0.f;
    for (int j = 0; j < n; ++j) {
      sum += s_w[j] *
             static_cast<float>(
                 expert[static_cast<int64_t>(s_rows[j]) * width + col]);
    }
    output[static_cast<int64_t>(token) * width + col] =
        static_cast<c10::BFloat16>(sum);
  }
}

__global__ void ragged_combine_tokens_fp32(const c10::BFloat16* expert,
                                           const int32_t* links,
                                           const float* weights,
                                           float* output,
                                           int width,
                                           int topk) {
  const int token = blockIdx.x;
  __shared__ int s_rows[32];
  __shared__ float s_w[32];
  __shared__ int s_n;
  if (threadIdx.x == 0) {
    int n = 0;
    for (int k = 0; k < topk; ++k) {
      const int route = token * topk + k;
      const int row = links[route];
      if (row >= 0) {
        s_w[n] = weights[route];
        s_rows[n] = row;
        ++n;
      }
    }
    s_n = n;
  }
  __syncthreads();
  const int n = s_n;
  for (int col = threadIdx.x; col < width; col += blockDim.x) {
    float sum = 0.f;
    for (int j = 0; j < n; ++j) {
      sum += s_w[j] *
             static_cast<float>(
                 expert[static_cast<int64_t>(s_rows[j]) * width + col]);
    }
    output[static_cast<int64_t>(token) * width + col] = sum;
  }
}
}  // namespace

torch::Tensor deepseek_v41_pack_gather_fp8(const torch::Tensor& input,
                                           double input_scale) {
  check_gpu_contiguous(input, input.device(), torch::kBFloat16);
  CHECK(input.device().is_privateuseone());
  CHECK(input_scale > 0 && std::isfinite(input_scale));
  const torch::DeviceGuard guard(input.device());
  auto bytes =
      torch::empty(input.sizes(), input.options().dtype(torch::kUInt8));
  if (input.numel() != 0) {
    const int64_t blocks = (input.numel() + 255) / 256;
    CHECK_LE(blocks, std::numeric_limits<int32_t>::max());
    pack_gather_fp8_kernel<<<blocks, 256, 0, current_musa_stream(input.device())>>>(
        input.data_ptr<c10::BFloat16>(),
        bytes.data_ptr<uint8_t>(),
        input.numel(),
        static_cast<float>(input_scale));
    check_musa_kernel_launch("V4.1 FP8 expert input before EP all-gather");
  }
  return bytes;
}

namespace {
torch::Tensor prefill_ragged_experts_impl(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_scale,
    const torch::Tensor& down,
    const torch::Tensor& down_scale,
    int64_t first,
    double input_scale,
    double activation_scale,
    double limit,
    const std::string& directory,
    bool output_bf16,
    int64_t token_parity,
    uint64_t skip_mask,
    int64_t known_total) {
  const auto dev = input.device();
  CHECK(dev.is_privateuseone());
  CHECK(input.scalar_type() == torch::kBFloat16 ||
        input.scalar_type() == torch::kUInt8);
  check_gpu_contiguous(input, dev, input.scalar_type());
  check_gpu_contiguous(ids, dev, torch::kInt64);
  check_gpu_contiguous(weights, dev, torch::kFloat32);
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(ids.dim(), 2);
  CHECK_EQ(weights.sizes(), ids.sizes());
  CHECK_EQ(ids.size(0), input.size(0));
  CHECK_GT(ids.size(1), 0);
  CHECK_LE(ids.size(1), 32);
  CHECK_GT(input.size(0), 0);
  CHECK_LE(input.size(0), 65536);
  CHECK(input_scale > 0 && std::isfinite(input_scale) && activation_scale > 0 &&
        std::isfinite(activation_scale));
  const int64_t e = gate_up.size(0), width = input.size(1),
                inner = gate_up.size(1) / 2;
  CHECK_GT(e, 0);
  CHECK_LE(e, 1024);
  CHECK_EQ(gate_up.size(1), 2 * inner);
  CHECK_EQ(width, 2 * gate_up.size(2));
  CHECK_EQ(down.size(0), e);
  CHECK_EQ(down.size(1), width);
  CHECK_EQ(2 * down.size(2), inner);
  torch::DeviceGuard guard(dev);
  const auto stream = current_musa_stream(dev);
  const auto i32 = input.options().dtype(torch::kInt32);
  const auto f32 = input.options().dtype(torch::kFloat32);
  const auto fp8 = input.options().dtype(torch::kFloat8_e4m3fn);
  torch::Tensor counts = (e <= 64) ? torch::empty({e}, i32) : torch::zeros({e}, i32);
  torch::Tensor offsets = torch::empty({e + 1}, i32);
  torch::Tensor links = torch::empty(ids.sizes(), i32);
  const int rag_blocks = static_cast<int>((ids.numel() + 255) / 256);
  static const bool mk_deep_prof_rag =
      util::get_bool_env("XLLM_V41_MK_DEEP_PROF", false);
  static int mk_rag_prof_cnt = 0;
  musaStreamCaptureStatus rag_cap_st = musaStreamCaptureStatusNone;
  const bool do_rag_prof = mk_deep_prof_rag && dev.index() == 0 &&
      input.size(0) >= 256 && mk_rag_prof_cnt < 30 &&
      (musaStreamIsCapturing(stream, &rag_cap_st) != musaSuccess ||
       rag_cap_st == musaStreamCaptureStatusNone);
  auto rag_now_us = []() -> double {
    return std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
  };
  double rp_t0 = 0.0, rp_t1 = 0.0, rp_t2 = 0.0, rp_t3 = 0.0, rp_t4 = 0.0, rp_t5 = 0.0, rp_t6 = 0.0;
  if (do_rag_prof) { CHECK_EQ(musaStreamSynchronize(stream), musaSuccess); rp_t0 = rag_now_us(); }
  if (e <= 64 && rag_blocks > 0) {
    torch::Tensor block_counts = torch::empty({rag_blocks, e}, i32);
    torch::Tensor block_offsets = torch::empty({rag_blocks, e}, i32);
    ragged_route_block_hist_kernel<<<rag_blocks, 256, 0, stream>>>(
        ids.data_ptr<int64_t>(),
        block_counts.data_ptr<int32_t>(),
        static_cast<int>(ids.numel()),
        first,
        static_cast<int>(e),
        static_cast<int>(ids.size(1)),
        static_cast<int>(token_parity),
        skip_mask);
    ragged_route_block_prefix_kernel<<<1, 64, 0, stream>>>(
        block_counts.data_ptr<int32_t>(),
        block_offsets.data_ptr<int32_t>(),
        counts.data_ptr<int32_t>(),
        rag_blocks,
        static_cast<int>(e));
    ragged_route_assign_det_kernel<<<rag_blocks, 256, 0, stream>>>(
        ids.data_ptr<int64_t>(),
        block_offsets.data_ptr<int32_t>(),
        links.data_ptr<int32_t>(),
        static_cast<int>(ids.numel()),
        first,
        static_cast<int>(e),
        static_cast<int>(ids.size(1)),
        static_cast<int>(token_parity),
        skip_mask);
  } else {
    ragged_route_counts<<<rag_blocks, 256, 0, stream>>>(
        ids.data_ptr<int64_t>(),
        counts.data_ptr<int32_t>(),
        links.data_ptr<int32_t>(),
        ids.numel(),
        first,
        e,
        static_cast<int>(ids.size(1)),
        static_cast<int>(token_parity),
        skip_mask);
  }
  check_musa_kernel_launch("V4.1 segmented expert route counts");
  static const bool use_m256 =
      util::get_bool_env("XLLM_DSV41_PREFILL_RAGGED_M256", false);
  static const int64_t m256_min_rows =
      util::get_int_env("XLLM_DSV41_PREFILL_RAGGED_M256_MIN_ROWS", 1024);
  // Wave 9S-1: Adaptive fused ragged W4A8 prefill MoE (16x256_sB4A2 <= 1024 rows, 32x256_s3 <= 3072 rows).
  static const bool w9s_blk8 =
      util::get_bool_env("XLLM_DSV41_W9P_FUSED_GU_SWIGLU", false);
  static const int64_t w9s_rag16_max =
      util::get_int_env("XLLM_DSV41_W9S_RAGGED_FUSED_16_MAX_ROWS", 0);
  static const int64_t w9s_rag32_max =
      util::get_int_env("XLLM_DSV41_W9S_RAGGED_FUSED_32_MAX_ROWS", 0);
  static const bool w9s_has_16 = []() {
    const char* a = std::getenv("XLLM_WAVE9S_RAGGED_GU_16_SO");
    const char* b = std::getenv("XLLM_WAVE9S_RAGGED_DN_16_SO");
    return a && a[0] && b && b[0];
  }();
  static const bool w9s_has_32 = []() {
    const char* a = std::getenv("XLLM_WAVE9S_RAGGED_GU_32_SO");
    const char* b = std::getenv("XLLM_WAVE9S_RAGGED_DN_32_SO");
    return a && a[0] && b && b[0];
  }();
  const bool w9s_shape_ok =
      w9s_blk8 && known_total < 0 && (inner % 128) == 0 && (width % 256) == 0 &&
      activation_scale > 0.0;
  bool use_w9s_fused_rag = false;
  int alignment = 128;
  if (w9s_shape_ok && w9s_has_16 && w9s_rag16_max > 0 && input.size(0) <= w9s_rag16_max) {
    alignment = 16;
    use_w9s_fused_rag = true;
  } else if (w9s_shape_ok && w9s_has_32 && w9s_rag32_max > 0 && input.size(0) <= w9s_rag32_max) {
    alignment = 32;
    use_w9s_fused_rag = true;
  } else if (use_m256 && input.size(0) >= m256_min_rows && e == 48 &&
             token_parity < 0 && inner == 2304 && width == 5120 && ids.size(1) == 6) {
    alignment = 256;
  }
  ragged_offsets<<<1, 1, 0, stream>>>(
      counts.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), e, alignment);
  check_musa_kernel_launch("V4.1 segmented expert offsets");
  // Wave 9W: Zero-Sync dynm ragged (eliminates ALL 21-40 musaEventSynchronize pipeline drains per prefill!)
  static const bool w9w_zsync_rag =
      util::get_bool_env("XLLM_DSV41_W9W_ZERO_SYNC_RAGGED", false);
  static const int64_t w9w_zsync_max_rows =
      util::get_int_env("XLLM_DSV41_W9W_ZERO_SYNC_RAGGED_MAX_ROWS", 1536);
  static const bool w9w_has_dyn16 = []() {
    const char* a = std::getenv("XLLM_WAVE9W_RAGGED_GU_16_DYNM_SO");
    const char* b = std::getenv("XLLM_WAVE9W_RAGGED_DN_16_DYNM_SO");
    return a && a[0] && b && b[0];
  }();
  static const bool w9w_has_dyn32 = []() {
    const char* a = std::getenv("XLLM_WAVE9W_RAGGED_GU_32_DYNM_SO");
    const char* b = std::getenv("XLLM_WAVE9W_RAGGED_DN_32_DYNM_SO");
    return a && a[0] && b && b[0];
  }();
  const bool use_w9w_zsync =
      w9w_zsync_rag && use_w9s_fused_rag && known_total < 0 &&
      input.size(0) <= w9w_zsync_max_rows &&
      ((alignment == 16 && w9w_has_dyn16) || (alignment == 32 && w9w_has_dyn32));
  torch::Tensor live_m_t;
  // Wave 5J-5 (Claude 9cb3d78e69): Pinned async event readback instead of .item() stream drain!
  static const bool ragged_async_item =
      util::get_bool_env("XLLM_DSV41_RAGGED_ASYNC_ITEM", true);
  int total = -1;
  if (use_w9w_zsync) {
    const int64_t bound = ids.numel() + e * (alignment - 1);
    total = static_cast<int>((bound / alignment) * alignment);
    live_m_t = offsets.narrow(0, e, 1);
  } else if (known_total >= 0) {
    total = static_cast<int>(known_total);
  } else if (ragged_async_item) {
    struct RaggedPinnedReadback {
      int32_t* host = nullptr;
      musaEvent_t event = nullptr;
      std::mutex mu;
    };
    static RaggedPinnedReadback* slots[16] = {nullptr};
    static std::mutex init_mu;
    const int dev_idx = dev.index();
    CHECK_GE(dev_idx, 0);
    CHECK_LT(dev_idx, 16);
    RaggedPinnedReadback* rb = slots[dev_idx];
    if (rb == nullptr) {
      std::lock_guard<std::mutex> g(init_mu);
      rb = slots[dev_idx];
      if (rb == nullptr) {
        auto* s = new RaggedPinnedReadback();
        CHECK_EQ(musaHostAlloc(&s->host, 4096, musaHostAllocPortable), musaSuccess);
        CHECK_EQ(musaEventCreateWithFlags(&s->event, musaEventDisableTiming), musaSuccess);
        slots[dev_idx] = s;
        rb = s;
      }
    }
    std::lock_guard<std::mutex> lock(rb->mu);
    CHECK_EQ(musaMemcpyAsync(rb->host,
                             offsets.data_ptr<int32_t>() + e,
                             sizeof(int32_t),
                             musaMemcpyDeviceToHost,
                             stream),
             musaSuccess);
    CHECK_EQ(musaEventRecord(rb->event, stream), musaSuccess);
    CHECK_EQ(musaEventSynchronize(rb->event), musaSuccess);
    total = *rb->host;
  } else {
    total = offsets.select(0, e).item<int32_t>();
  }
  if (do_rag_prof) { CHECK_EQ(musaStreamSynchronize(stream), musaSuccess); rp_t1 = rag_now_us(); }
  CHECK_GE(total, 0);
  CHECK_LE(total, ids.numel() + e * (alignment - 1));
  if (!total) {
    return torch::zeros(
        input.sizes(),
        output_bf16 ? input.options().dtype(torch::kBFloat16) : f32);
  }
  static const bool w5p_persistent_ws =
      util::get_bool_env("XLLM_DSV41_W5P_RAGGED_PERSISTENT_WS", true) &&
      util::get_bool_env("XLLM_DSV41_MK_PF_RAGGED_ARENA", true);
  static const int64_t w5p_ws_max_rows =
      util::get_int_env("XLLM_DSV41_W5P_RAGGED_WS_MAX_ROWS", 24576);
  static const bool ragged_q_empty =
      util::get_bool_env("XLLM_DSV41_Q_EMPTY", true);
  musaStreamCaptureStatus cap_status = musaStreamCaptureStatusNone;
  const bool is_capturing =
      (musaStreamIsCapturing(stream, &cap_status) == musaSuccess) &&
      (cap_status != musaStreamCaptureStatusNone);
  const bool use_persistent_ws =
      w5p_persistent_ws && ragged_q_empty && use_w9w_zsync && use_w9s_fused_rag &&
      !is_capturing && total > 0 && total <= w5p_ws_max_rows &&
      dev.index() >= 0 && dev.index() < 16;
  torch::Tensor labels;
  torch::Tensor q;
  torch::Tensor ws_activated;
  torch::Tensor ws_projected;
  if (use_persistent_ws) {
    struct W5pRaggedWorkspace {
      torch::Tensor labels;
      torch::Tensor q_proj_bf16;  // [cap_rows, width] BF16; first half aliases q FP8
      torch::Tensor activated;    // [cap_rows, inner] FP8
      int64_t cap_rows = 0;
      int64_t width = 0;
      int64_t inner = 0;
    };
    static W5pRaggedWorkspace* ws_slots[16] = {nullptr};
    static std::mutex ws_init_mu;
    const int dev_idx = dev.index();
    W5pRaggedWorkspace* ws = ws_slots[dev_idx];
    if (ws == nullptr) {
      std::lock_guard<std::mutex> g(ws_init_mu);
      ws = ws_slots[dev_idx];
      if (ws == nullptr) {
        ws = new W5pRaggedWorkspace();
        ws_slots[dev_idx] = ws;
      }
    }
    if (ws->cap_rows < total || ws->width != width || ws->inner != inner) {
      const int64_t new_cap =
          std::min<int64_t>(w5p_ws_max_rows, ((total + 1023) / 1024) * 1024);
      ws->labels = torch::empty({new_cap}, i32);
      ws->q_proj_bf16 = torch::empty(
          {new_cap, width}, input.options().dtype(torch::kBFloat16));
      ws->activated = torch::empty({new_cap, inner}, fp8);
      ws->cap_rows = new_cap;
      ws->width = width;
      ws->inner = inner;
      LOG_FIRST_N(INFO, 4) << "V41_W5P_RAGGED_PERSISTENT_WS_ALLOC dev="
                           << dev_idx << " cap_rows=" << new_cap
                           << " width=" << width << " inner=" << inner;
    }
    labels = ws->labels.narrow(0, 0, total);
    CHECK_EQ(musaMemsetAsync(labels.data_ptr<int32_t>(),
                             0xFF,
                             static_cast<size_t>(total) * sizeof(int32_t),
                             stream),
             musaSuccess);
    ws_projected = ws->q_proj_bf16.narrow(0, 0, total);
    // q [total, width] FP8 aliases the first half of ws_projected [total, width] BF16;
    // q is dead before down-proj writes ws_projected on the same stream.
    q = ws_projected.view(torch::kFloat8_e4m3fn)
            .reshape({total * 2, width})
            .narrow(0, 0, total);
    ws_activated = ws->activated.narrow(0, 0, total);
  } else {
    labels = torch::full({total}, -1, i32);
    q = ragged_q_empty ? torch::empty({total, width}, fp8)
                       : torch::zeros({total, width}, fp8);
  }
  // Round 14: token-block geometry for the COMBINE (measured: the combine
  // 70.7ms -> 25.1ms per request, 2.8x). Round 18: the PACK's token-block
  // variant now resolves all routes in ONE shared barrier — the R14
  // two-sync-per-iteration version measured 14% slower and was reverted.
  static const bool ragged_token_blocks = util::get_bool_env(
      "XLLM_DSV41_PREFILL_RAGGED_TOKEN_BLOCKS", true);
  static const bool ragged_pack_token_blocks = util::get_bool_env(
      "XLLM_DSV41_PREFILL_RAGGED_PACK_TOKEN_BLOCKS", true);
  static const bool ragged_vec8 = util::get_bool_env(
      "XLLM_DSV41_RAGGED_VEC8", true);
  auto copy_routes = [&](auto* values) {
    if (ragged_vec8 && ragged_pack_token_blocks && ids.size(1) <= 32 &&
        width % 16 == 0 &&
        (reinterpret_cast<uintptr_t>(values) & 0xF) == 0 &&
        (reinterpret_cast<uintptr_t>(q.data_ptr<c10::Float8_e4m3fn>())
         & 0xF) == 0) {
      ragged_pack_tokens_vec8<<<input.size(0), 256, 0, stream>>>(
          values,
          ids.data_ptr<int64_t>(),
          offsets.data_ptr<int32_t>(),
          links.data_ptr<int32_t>(),
          labels.data_ptr<int32_t>(),
          q.data_ptr<c10::Float8_e4m3fn>(),
          width,
          ids.size(1),
          first,
          static_cast<float>(input_scale));
      return;
    }
    if (ragged_pack_token_blocks && ids.size(1) <= 32) {
      ragged_pack_tokens<<<input.size(0), 256, 0, stream>>>(
          values,
          ids.data_ptr<int64_t>(),
          offsets.data_ptr<int32_t>(),
          links.data_ptr<int32_t>(),
          labels.data_ptr<int32_t>(),
          q.data_ptr<c10::Float8_e4m3fn>(),
          width,
          ids.size(1),
          first,
          static_cast<float>(input_scale));
      return;
    }
    ragged_pack_static<<<ids.numel(), 256, 0, stream>>>(
        values,
        ids.data_ptr<int64_t>(),
        offsets.data_ptr<int32_t>(),
        links.data_ptr<int32_t>(),
        labels.data_ptr<int32_t>(),
        q.data_ptr<c10::Float8_e4m3fn>(),
        width,
        ids.size(1),
        first,
        static_cast<float>(input_scale));
  };
  if (do_rag_prof) { CHECK_EQ(musaStreamSynchronize(stream), musaSuccess); rp_t2 = rag_now_us(); }
  if (input.scalar_type() == torch::kUInt8) {
    copy_routes(input.data_ptr<uint8_t>());
  } else {
    copy_routes(input.data_ptr<c10::BFloat16>());
  }
  check_musa_kernel_launch("V4.1 segmented expert pack with checkpoint scale");
  if (do_rag_prof) { CHECK_EQ(musaStreamSynchronize(stream), musaSuccess); rp_t3 = rag_now_us(); }
  torch::Tensor activated;
  if (use_w9s_fused_rag) {
    activated = deepseek_v41_ragged_s4fp8_gemm_swiglu_fp8(
        q,
        cached_const_scale_f32(dev, input_scale, total),
        gate_up,
        gate_scale,
        labels,
        limit,
        activation_scale,
        alignment,
        live_m_t,
        ws_activated);
    q = torch::Tensor();
    LOG_FIRST_N(INFO, 6) << "V41_W9S_RAGGED_FUSED_ACTIVE rows=" << input.size(0)
                         << " alignment=" << alignment << " padded_rows=" << total
                         << " zsync=" << use_w9w_zsync;
  } else {
    auto up =
        deepseek_v41_ragged_s4fp8_gemm(q,
                                       cached_const_scale_f32(dev, input_scale, total),
                                       gate_up,
                                       gate_scale,
                                       labels,
                                       directory,
                                       alignment);
    q = torch::Tensor();
    activated = torch::empty({total, inner}, fp8);
    static const bool w9p_ragged_blk8_1 =
        util::get_bool_env("XLLM_DSV41_W9P_FUSED_GU_SWIGLU", false);
    ragged_swiglu_static<<<total, 256, 0, stream>>>(
        up.data_ptr<c10::BFloat16>(),
        labels.data_ptr<int32_t>(),
        activated.data_ptr<c10::Float8_e4m3fn>(),
        inner,
        static_cast<float>(limit),
        1.f / static_cast<float>(activation_scale),
        w9p_ragged_blk8_1 && activation_scale > 0.0 && (inner % 8) == 0);
    check_musa_kernel_launch("V4.1 segmented expert static SwiGLU");
    up = torch::Tensor();
  }
  if (do_rag_prof) { CHECK_EQ(musaStreamSynchronize(stream), musaSuccess); rp_t4 = rag_now_us(); }
  auto projected = deepseek_v41_ragged_s4fp8_gemm(
      activated,
      cached_const_scale_f32(dev, activation_scale, total),
      down,
      down_scale,
      labels,
      directory,
      alignment,
      live_m_t,
      ws_projected);
  if (do_rag_prof) { CHECK_EQ(musaStreamSynchronize(stream), musaSuccess); rp_t5 = rag_now_us(); }
  const dim3 grid((width + 255) / 256, input.size(0));
  torch::Tensor output;
  if (output_bf16) {
    output =
        torch::empty(input.sizes(), input.options().dtype(torch::kBFloat16));
    if (ragged_token_blocks) {
      ragged_combine_tokens_bf16<<<input.size(0), 256, 0, stream>>>(
          projected.data_ptr<c10::BFloat16>(),
          links.data_ptr<int32_t>(),
          weights.data_ptr<float>(),
          output.data_ptr<c10::BFloat16>(),
          width,
          ids.size(1));
    } else {
      ragged_combine_bf16<<<grid, 256, 0, stream>>>(
          projected.data_ptr<c10::BFloat16>(),
          links.data_ptr<int32_t>(),
          weights.data_ptr<float>(),
          output.data_ptr<c10::BFloat16>(),
          width,
          ids.size(1));
    }
    check_musa_kernel_launch("V4.1 segmented expert BF16 weighted output");
    if (do_rag_prof) {
      CHECK_EQ(musaStreamSynchronize(stream), musaSuccess);
      rp_t6 = rag_now_us();
      ++mk_rag_prof_cnt;
      LOG(INFO) << "V41_MK_PROF_W4A8_RAG rows=" << input.size(0)
                << " align=" << alignment << " total=" << total
                << " zsync=" << use_w9w_zsync
                << " cnt_us=" << (rp_t1 - rp_t0)
                << " alloc_us=" << (rp_t2 - rp_t1)
                << " pack_us=" << (rp_t3 - rp_t2)
                << " gu_us=" << (rp_t4 - rp_t3)
                << " dn_us=" << (rp_t5 - rp_t4)
                << " comb_us=" << (rp_t6 - rp_t5)
                << " sum_us=" << (rp_t6 - rp_t0);
    }
  } else {
    output = torch::empty(input.sizes(), f32);
    if (ragged_token_blocks) {
      ragged_combine_tokens_fp32<<<input.size(0), 256, 0, stream>>>(
          projected.data_ptr<c10::BFloat16>(),
          links.data_ptr<int32_t>(),
          weights.data_ptr<float>(),
          output.data_ptr<float>(),
          width,
          ids.size(1));
    } else {
      ragged_combine_fp32<<<grid, 256, 0, stream>>>(
          projected.data_ptr<c10::BFloat16>(),
          links.data_ptr<int32_t>(),
          weights.data_ptr<float>(),
          output.data_ptr<float>(),
          width,
          ids.size(1));
    }
    check_musa_kernel_launch("V4.1 segmented expert FP32 weighted output");
  }
  LOG_FIRST_N(INFO, 4) << "V41_PREFILL_RAGGED_S4FP8 input=" << input.size(0)
                       << " local_experts=" << e << " padded_rows=" << total
                       << " inner=" << inner << " alignment=" << alignment;
  return output;
}

}  // namespace

torch::Tensor deepseek_v41_prefill_ragged_experts(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_scale,
    const torch::Tensor& down,
    const torch::Tensor& down_scale,
    int64_t first,
    double input_scale,
    double activation_scale,
    double limit,
    const std::string& directory,
    bool output_bf16,
    int64_t token_parity) {
  return prefill_ragged_experts_impl(input, ids, weights, gate_up, gate_scale,
                                     down, down_scale, first, input_scale,
                                     activation_scale, limit, directory,
                                     output_bf16, token_parity, 0ULL, -1);
}


// Wave 9Z-1: Zero-Sync Ragged Decode W4A8 (1-block SMEM prep + 1-pass vec8 pack + dynm 16x128_s5 GU + 16x256 DN)
__global__ void __launch_bounds__(256) w9z_decode_ragged_prep_kernel(
    const int64_t* __restrict__ ids,
    int32_t* __restrict__ links,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ labels,
    int32_t num_routes,
    int32_t first_expert,
    int32_t local_experts,
    int32_t total_labels) {
  __shared__ int32_t s_cnt[64];
  __shared__ int32_t s_off[65];
  __shared__ int32_t s_w0_sum;
  __shared__ int8_t s_re[256];
  __shared__ int32_t s_loc[256];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 64) s_cnt[tid] = 0;
  __syncthreads();

  // Deterministic ascending-route-index assignment (zero atomicAdd, broadcast SMEM reads).
  for (int32_t base = 0; base < num_routes; base += 256) {
    const int32_t chunk_n = min(256, num_routes - base);
    const int32_t r = base + tid;
    int8_t my_e = -1;
    if (r < num_routes) {
      const int64_t e = ids[r] - static_cast<int64_t>(first_expert);
      if (e >= 0 && e < local_experts) {
        my_e = static_cast<int8_t>(e);
      }
    }
    s_re[tid] = my_e;
    s_loc[tid] = -1;
    __syncthreads();
    if (tid < local_experts) {
      int32_t c = s_cnt[tid];
      const int8_t target = static_cast<int8_t>(tid);
      for (int32_t j = 0; j < chunk_n; ++j) {
        if (s_re[j] == target) {
          s_loc[j] = c++;
        }
      }
      s_cnt[tid] = c;
    }
    __syncthreads();
    if (r < num_routes) {
      links[r] = s_loc[tid];
    }
    __syncthreads();
  }

  // Wave 10A: 2-warp parallel prefix sum over up to 64 local experts (zero serial 48-iter loop!)
  if (tid < 64) {
    const int32_t c = (tid < local_experts) ? s_cnt[tid] : 0;
    const int32_t pad = (c > 0) ? ((c + 15) & ~15) : 0;
    int32_t sc = pad;
    const int32_t lane = tid & 31;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int32_t up = __shfl_up_sync(0xffffffffu, sc, off);
      if (lane >= off) sc += up;
    }
    if (tid == 31) s_w0_sum = sc;
    __syncwarp();
    s_off[tid] = sc - pad;
    if (tid == 63) s_off[64] = sc;
  }
  __syncthreads();
  if (tid >= 32 && tid < 64) {
    s_off[tid] += s_w0_sum;
  }
  if (tid == 63) {
    s_off[64] += s_w0_sum;
  }
  __syncthreads();
  if (tid <= local_experts) {
    offsets[tid] = s_off[tid];
  }

  // Convert within-expert local slot to flat ragged row directly!
  for (int32_t r = tid; r < num_routes; r += 256) {
    const int32_t loc = links[r];
    if (loc >= 0) {
      const int32_t e = static_cast<int32_t>(ids[r] - static_cast<int64_t>(first_expert));
      links[r] = s_off[e] + loc;
    }
  }

  // Coalesced parallel fill of labels[0 .. total_live-1] via 6-step binary search in SMEM,
  // and initialize labels[total_live .. total_labels-1] = -1 so no tail entry is ever uninitialized.
  const int32_t total_live = s_off[local_experts];
  for (int32_t pos = tid; pos < total_labels; pos += 256) {
    if (pos >= total_live) {
      labels[pos] = -1;
      continue;
    }
    int32_t lo = 0, hi = local_experts;
    while (lo + 1 < hi) {
      const int32_t mid = (lo + hi) >> 1;
      if (s_off[mid] <= pos) lo = mid;
      else hi = mid;
    }
    labels[pos] = (pos < s_off[lo] + s_cnt[lo]) ? lo : -1;
  }
}

__global__ void __launch_bounds__(256) w9z_decode_ragged_pack_vec8_kernel(
    const c10::BFloat16* __restrict__ input,
    const int32_t* __restrict__ links,
    c10::Float8_e4m3fn* __restrict__ q,
    int32_t hidden,
    int32_t topk,
    float inv_scale) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ int32_t s_slots[16];
  __shared__ int32_t s_nactive;
  if (tid == 0) {
    int32_t n = 0;
    const int32_t base = tok * topk;
    for (int32_t k = 0; k < topk; ++k) {
      const int32_t sl = links[base + k];
      if (sl >= 0) s_slots[n++] = sl;
    }
    s_nactive = n;
  }
  __syncthreads();
  const int32_t nact = s_nactive;
  if (nact == 0) return;

  const int32_t chunks = hidden >> 3;  // 5120 / 8 = 640 uint4s
  const uint4* src = reinterpret_cast<const uint4*>(input + static_cast<int64_t>(tok) * hidden);
  for (int32_t c = tid; c < chunks; c += 256) {
    const uint4 raw = __ldg(src + c);
    const c10::BFloat16* in_e = reinterpret_cast<const c10::BFloat16*>(&raw);
    uint2 packed;
    packed.x = w5s_cvt_f32x4_e4m3x4(
        static_cast<float>(in_e[0]) * inv_scale,
        static_cast<float>(in_e[1]) * inv_scale,
        static_cast<float>(in_e[2]) * inv_scale,
        static_cast<float>(in_e[3]) * inv_scale);
    packed.y = w5s_cvt_f32x4_e4m3x4(
        static_cast<float>(in_e[4]) * inv_scale,
        static_cast<float>(in_e[5]) * inv_scale,
        static_cast<float>(in_e[6]) * inv_scale,
        static_cast<float>(in_e[7]) * inv_scale);
    for (int32_t a = 0; a < nact; ++a) {
      reinterpret_cast<uint2*>(q + static_cast<int64_t>(s_slots[a]) * hidden)[c] = packed;
    }
  }
}

// MK-1C: Fused 1-Launch W9Z Decode Ragged Prep + Pack MegaKernel!
__global__ void __launch_bounds__(256) mk_w9z_decode_ragged_prep_pack_fused_kernel(
    const c10::BFloat16* __restrict__ input,
    const int64_t* __restrict__ ids,
    int32_t* __restrict__ links,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ labels,
    c10::Float8_e4m3fn* __restrict__ q,
    int32_t m,
    int32_t hidden,
    int32_t topk,
    int32_t first_expert,
    int32_t local_experts,
    int32_t total_labels,
    float inv_scale) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t num_routes = m * topk;
  __shared__ int32_t s_cnt[64];
  __shared__ int32_t s_off[65];
  __shared__ int8_t s_re[256];
  __shared__ int32_t s_loc[256];
  __shared__ int32_t s_w0_sum;
  __shared__ int32_t s_my_slots[16];
  __shared__ int32_t s_nactive;

  if (tid < 64) s_cnt[tid] = 0;
  int8_t my_e = -1;
  if (tid < num_routes) {
    const int64_t e = __ldg(ids + tid) - static_cast<int64_t>(first_expert);
    if (e >= 0 && e < local_experts) {
      my_e = static_cast<int8_t>(e);
    }
  }
  s_re[tid] = my_e;
  s_loc[tid] = -1;
  __syncthreads();

  if (tid < local_experts) {
    int32_t c = 0;
    const int8_t target = static_cast<int8_t>(tid);
    for (int32_t j = 0; j < num_routes; ++j) {
      if (s_re[j] == target) {
        s_loc[j] = c++;
      }
    }
    s_cnt[tid] = c;
  }
  __syncthreads();

  if (tid < 64) {
    const int32_t c = (tid < local_experts) ? s_cnt[tid] : 0;
    const int32_t pad = (c > 0) ? ((c + 15) & ~15) : 0;
    int32_t sc = pad;
    const int32_t lane = tid & 31;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int32_t up = __shfl_up_sync(0xffffffffu, sc, off);
      if (lane >= off) sc += up;
    }
    if (tid == 31) s_w0_sum = sc;
    __syncwarp();
    s_off[tid] = sc - pad;
    if (tid == 63) s_off[64] = sc;
  }
  __syncthreads();
  if (tid >= 32 && tid < 64) {
    s_off[tid] += s_w0_sum;
  }
  if (tid == 63) {
    s_off[64] += s_w0_sum;
  }
  __syncthreads();

  if (tid == 0) {
    int32_t n = 0;
    const int32_t base = tok * topk;
    for (int32_t k = 0; k < topk; ++k) {
      const int32_t r = base + k;
      const int32_t loc = s_loc[r];
      if (loc >= 0) {
        s_my_slots[n++] = s_off[static_cast<int32_t>(s_re[r])] + loc;
      }
    }
    s_nactive = n;
  }
  if (tok == 0) {
    if (tid <= local_experts) {
      offsets[tid] = s_off[tid];
    }
    if (tid < num_routes) {
      const int32_t loc = s_loc[tid];
      links[tid] = (loc >= 0) ? (s_off[static_cast<int32_t>(s_re[tid])] + loc) : -1;
    }
    const int32_t total_live = s_off[local_experts];
    for (int32_t pos = tid; pos < total_labels; pos += 256) {
      if (pos >= total_live) {
        labels[pos] = -1;
        continue;
      }
      int32_t lo = 0, hi = local_experts;
      while (lo + 1 < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (s_off[mid] <= pos) lo = mid;
        else hi = mid;
      }
      labels[pos] = (pos < s_off[lo] + s_cnt[lo]) ? lo : -1;
    }
  }
  __syncthreads();

  const int32_t nact = s_nactive;
  if (nact == 0) return;

  const int32_t chunks = hidden >> 3;
  const uint4* src = reinterpret_cast<const uint4*>(input + static_cast<int64_t>(tok) * hidden);
  for (int32_t c = tid; c < chunks; c += 256) {
    const uint4 raw = __ldg(src + c);
    const c10::BFloat16* in_e = reinterpret_cast<const c10::BFloat16*>(&raw);
    uint2 packed;
    packed.x = w5s_cvt_f32x4_e4m3x4(
        static_cast<float>(in_e[0]) * inv_scale,
        static_cast<float>(in_e[1]) * inv_scale,
        static_cast<float>(in_e[2]) * inv_scale,
        static_cast<float>(in_e[3]) * inv_scale);
    packed.y = w5s_cvt_f32x4_e4m3x4(
        static_cast<float>(in_e[4]) * inv_scale,
        static_cast<float>(in_e[5]) * inv_scale,
        static_cast<float>(in_e[6]) * inv_scale,
        static_cast<float>(in_e[7]) * inv_scale);
    for (int32_t a = 0; a < nact; ++a) {
      reinterpret_cast<uint2*>(q + static_cast<int64_t>(s_my_slots[a]) * hidden)[c] = packed;
    }
  }
}

static torch::Tensor w9z_cached_zero_ids(const torch::Device& dev, int64_t m, int64_t topk) {
  // Wave 11.1b: separate static slots for topk=3 (Draft) and topk=6 (Target) so MUSA Graph pointers never thrash!
  static std::mutex mu;
  static std::array<std::array<torch::Tensor, 3>, 16> cache;
  const int idx = dev.index();
  const int slot = (topk == 3) ? 0 : ((topk == 6) ? 1 : 2);
  std::lock_guard<std::mutex> lock(mu);
  auto& entry = cache[idx][slot];
  if (!entry.defined() || entry.size(0) < m || entry.size(1) != topk) {
    entry = torch::zeros(
        {std::max<int64_t>(128, m), topk},
        torch::TensorOptions().device(dev).dtype(torch::kInt64));
  }
  return entry.narrow(0, 0, m);
}

void deepseek_v41_w4a8_prewarm_zero_ids(const torch::Device& device) {
  torch::DeviceGuard guard(device);
  (void)w9z_cached_zero_ids(device, 128, 3);
  (void)w9z_cached_zero_ids(device, 128, 6);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t>
deepseek_v41_w4a8_forward_raw_ragged_decode(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_scale,
    const torch::Tensor& down,
    const torch::Tensor& down_scale,
    int64_t first_expert,
    double input_scale,
    double activation_scale,
    double limit) {
  torch::DeviceGuard guard(input.device());
  const auto dev = input.device();
  const auto stream = current_musa_stream(dev);
  const int64_t m = input.size(0);
  const int64_t width = input.size(1);
  const int64_t topk = expert_ids.size(1);
  const int64_t e = gate_up.size(0);
  CHECK_LE(e, 64);
  CHECK_EQ(width % 16, 0);
  const int64_t max_e_rows = e * ((m + 15) & ~15);
  const int64_t bound = std::min<int64_t>(max_e_rows, expert_ids.numel() + e * 15);
  const int64_t total = (bound / 16) * 16;

  auto i32 = torch::TensorOptions().device(dev).dtype(torch::kInt32);
  auto fp8 = torch::TensorOptions().device(dev).dtype(torch::kFloat8_e4m3fn);
  torch::Tensor links = torch::empty({m, topk}, i32);
  torch::Tensor offsets = torch::empty({e + 1}, i32);
  torch::Tensor labels = torch::empty({total}, i32);
  torch::Tensor q = torch::empty({total, width}, fp8);

  static const bool mk_w9z_fused =
      util::get_bool_env("XLLM_DSV41_MK_W9Z_PREP_PACK_FUSED", true);
  if (mk_w9z_fused && m > 0 && m <= 32 && topk <= 8 && (m * topk) <= 256 &&
      e <= 64 && (width % 16) == 0) {
    mk_w9z_decode_ragged_prep_pack_fused_kernel<<<static_cast<uint32_t>(m), 256, 0, stream>>>(
        input.data_ptr<c10::BFloat16>(),
        expert_ids.data_ptr<int64_t>(),
        links.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        labels.data_ptr<int32_t>(),
        q.data_ptr<c10::Float8_e4m3fn>(),
        static_cast<int32_t>(m),
        static_cast<int32_t>(width),
        static_cast<int32_t>(topk),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(e),
        static_cast<int32_t>(total),
        static_cast<float>(1.0 / input_scale));
    check_musa_kernel_launch("V4.1 MK W9Z fused prep+pack");
  } else {
    w9z_decode_ragged_prep_kernel<<<1, 256, 0, stream>>>(
        expert_ids.data_ptr<int64_t>(),
        links.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        labels.data_ptr<int32_t>(),
        static_cast<int32_t>(expert_ids.numel()),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(e),
        static_cast<int32_t>(total));
    w9z_decode_ragged_pack_vec8_kernel<<<static_cast<uint32_t>(m), 256, 0, stream>>>(
        input.data_ptr<c10::BFloat16>(),
        links.data_ptr<int32_t>(),
        q.data_ptr<c10::Float8_e4m3fn>(),
        static_cast<int32_t>(width),
        static_cast<int32_t>(topk),
        static_cast<float>(1.0 / input_scale));
    check_musa_kernel_launch("V4.1 W9Z decode ragged prep + pack");
  }

  torch::Tensor live_m_t = offsets.narrow(0, e, 1);
  torch::Tensor activated = deepseek_v41_ragged_s4fp8_gemm_swiglu_fp8(
      q,
      cached_const_scale_f32(dev, input_scale, total),
      gate_up,
      gate_scale,
      labels,
      limit,
      activation_scale,
      /*alignment=*/16,
      live_m_t);
  q = torch::Tensor();
  torch::Tensor projected = deepseek_v41_ragged_s4fp8_gemm(
      activated,
      cached_const_scale_f32(dev, activation_scale, total),
      down,
      down_scale,
      labels,
      /*directory=*/"",
      /*alignment=*/16,
      live_m_t);
  LOG_FIRST_N(INFO, 6) << "V41_W9Z_DECODE_RAGGED_W4A8_ACTIVE M=" << m
                       << " total_pad=" << total << " G=" << e;
  return {projected.view({1, total, width}), links, w9z_cached_zero_ids(dev, m, topk), int64_t{0}};
}

torch::Tensor deepseek_v41_prefill_ragged_experts_masked(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_scale,
    const torch::Tensor& down,
    const torch::Tensor& down_scale,
    int64_t first,
    double input_scale,
    double activation_scale,
    double limit,
    const std::string& directory,
    bool output_bf16,
    uint64_t skip_mask,
    int64_t known_total) {
  return prefill_ragged_experts_impl(input, ids, weights, gate_up, gate_scale,
                                     down, down_scale, first, input_scale,
                                     activation_scale, limit, directory,
                                     output_bf16, -1, skip_mask, known_total);
}

torch::Tensor deepseek_v41_count_global_experts(const torch::Tensor& ids,
                                                int64_t num_experts) {
  CHECK_EQ(ids.dim(), 2);
  CHECK_EQ(ids.scalar_type(), torch::kInt64);
  CHECK(ids.is_contiguous());
  torch::DeviceGuard guard(ids.device());
  const auto stream = current_musa_stream(ids.device());
  auto counts =
      torch::zeros({num_experts}, ids.options().dtype(torch::kInt32));
  count_global_experts_kernel<<<(ids.numel() + 255) / 256, 256, 0, stream>>>(
      ids.data_ptr<int64_t>(),
      counts.data_ptr<int32_t>(),
      static_cast<int>(ids.numel()),
      static_cast<int>(num_experts));
  check_musa_kernel_launch("V4.1 W4A count_global_experts");
  return counts;
}

torch::Tensor deepseek_v41_count_global_and_rem_experts(const torch::Tensor& ids,
                                                        int64_t token_rem,
                                                        int64_t num_experts) {
  CHECK_EQ(ids.dim(), 2);
  CHECK_EQ(ids.scalar_type(), torch::kInt64);
  CHECK(ids.is_contiguous());
  CHECK_GE(token_rem, 0);
  CHECK_LT(token_rem, 8);
  torch::DeviceGuard guard(ids.device());
  const auto stream = current_musa_stream(ids.device());
  auto counts =
      torch::zeros({2, num_experts}, ids.options().dtype(torch::kInt32));
  count_global_and_rem_experts_kernel<<<(ids.numel() + 255) / 256, 256, 0, stream>>>(
      ids.data_ptr<int64_t>(),
      counts.data_ptr<int32_t>(),
      static_cast<int>(ids.numel()),
      static_cast<int>(ids.size(1)),
      static_cast<int>(token_rem),
      static_cast<int>(num_experts));
  check_musa_kernel_launch("V4.1 W4A count_global_and_rem_experts");
  return counts;
}

torch::Tensor deepseek_v41_prefill_ragged_experts_unified(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_scale,
    const torch::Tensor& down,
    const torch::Tensor& down_scale,
    const torch::Tensor& expert_map,
    int64_t token_rem,
    int64_t alignment,
    double input_scale,
    double activation_scale,
    double limit,
    const std::string& directory,
    bool output_bf16,
    int64_t known_total) {
  const auto dev = input.device();
  CHECK_EQ(input.dim(), 2);
  CHECK_GE(token_rem, 0);
  CHECK_LT(token_rem, 8);
  CHECK(alignment == 128 || alignment == 256);
  const int64_t e = gate_up.size(0);
  const int64_t width = input.size(1);
  const int64_t inner = gate_up.size(1) / 2;
  torch::DeviceGuard guard(dev);
  const auto stream = current_musa_stream(dev);
  const auto i32 = input.options().dtype(torch::kInt32);
  const auto f32 = input.options().dtype(torch::kFloat32);
  const auto fp8 = input.options().dtype(torch::kFloat8_e4m3fn);

  if (known_total == 0) {
    return torch::zeros(
        input.sizes(),
        output_bf16 ? input.options().dtype(torch::kBFloat16) : f32);
  }

  torch::Tensor counts = torch::zeros({e}, i32);
  torch::Tensor offsets = torch::empty({e + 1}, i32);
  torch::Tensor links = torch::empty(ids.sizes(), i32);
  ragged_route_counts_unified<<<(ids.numel() + 255) / 256, 256, 0, stream>>>(
      ids.data_ptr<int64_t>(),
      expert_map.data_ptr<int32_t>(),
      counts.data_ptr<int32_t>(),
      links.data_ptr<int32_t>(),
      static_cast<int>(ids.numel()),
      static_cast<int>(ids.size(1)),
      static_cast<int>(token_rem),
      static_cast<int>(expert_map.numel()));
  check_musa_kernel_launch("V4.3 unified route counts");
  ragged_offsets<<<1, 1, 0, stream>>>(
      counts.data_ptr<int32_t>(),
      offsets.data_ptr<int32_t>(),
      static_cast<int>(e),
      static_cast<int>(alignment));
  check_musa_kernel_launch("V4.3 unified offsets");
  const int total =
      known_total >= 0 ? static_cast<int>(known_total)
                       : offsets.select(0, e).item<int32_t>();
  if (total <= 0) {
    return torch::zeros(
        input.sizes(),
        output_bf16 ? input.options().dtype(torch::kBFloat16) : f32);
  }

  auto labels = torch::full({total}, -1, i32);
  static const bool ragged_q_empty =
      util::get_bool_env("XLLM_DSV41_Q_EMPTY", true);
  auto q = ragged_q_empty ? torch::empty({total, width}, fp8)
                          : torch::zeros({total, width}, fp8);
  if (input.scalar_type() == torch::kUInt8) {
    ragged_pack_tokens_unified<<<input.size(0), 256, 0, stream>>>(
        input.data_ptr<uint8_t>(),
        ids.data_ptr<int64_t>(),
        expert_map.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        links.data_ptr<int32_t>(),
        labels.data_ptr<int32_t>(),
        q.data_ptr<c10::Float8_e4m3fn>(),
        static_cast<int>(width),
        static_cast<int>(ids.size(1)),
        static_cast<float>(input_scale));
  } else {
    ragged_pack_tokens_unified<<<input.size(0), 256, 0, stream>>>(
        input.data_ptr<c10::BFloat16>(),
        ids.data_ptr<int64_t>(),
        expert_map.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        links.data_ptr<int32_t>(),
        labels.data_ptr<int32_t>(),
        q.data_ptr<c10::Float8_e4m3fn>(),
        static_cast<int>(width),
        static_cast<int>(ids.size(1)),
        static_cast<float>(input_scale));
  }
  check_musa_kernel_launch("V4.3 unified pack");

  auto up = deepseek_v41_ragged_s4fp8_gemm(
      q,
      cached_const_scale_f32(dev, input_scale, total),
      gate_up,
      gate_scale,
      labels,
      directory,
      alignment);
  q = torch::Tensor();
  auto activated = torch::empty({total, inner}, fp8);
  static const bool w9p_ragged_blk8_2 =
      util::get_bool_env("XLLM_DSV41_W9P_FUSED_GU_SWIGLU", false);
  ragged_swiglu_static<<<total, 256, 0, stream>>>(
      up.data_ptr<c10::BFloat16>(),
      labels.data_ptr<int32_t>(),
      activated.data_ptr<c10::Float8_e4m3fn>(),
      static_cast<int>(inner),
      static_cast<float>(limit),
      1.f / static_cast<float>(activation_scale),
      w9p_ragged_blk8_2 && activation_scale > 0.0 && (inner % 8) == 0);
  check_musa_kernel_launch("V4.3 unified SwiGLU");
  up = torch::Tensor();
  auto projected = deepseek_v41_ragged_s4fp8_gemm(
      activated,
      cached_const_scale_f32(dev, activation_scale, total),
      down,
      down_scale,
      labels,
      directory,
      alignment);
  torch::Tensor output;
  if (output_bf16) {
    output =
        torch::empty(input.sizes(), input.options().dtype(torch::kBFloat16));
    ragged_combine_tokens_bf16<<<input.size(0), 256, 0, stream>>>(
        projected.data_ptr<c10::BFloat16>(),
        links.data_ptr<int32_t>(),
        weights.data_ptr<float>(),
        output.data_ptr<c10::BFloat16>(),
        static_cast<int>(width),
        static_cast<int>(ids.size(1)));
    check_musa_kernel_launch("V4.3 unified combine BF16");
  } else {
    output = torch::empty(input.sizes(), f32);
    ragged_combine_tokens_fp32<<<input.size(0), 256, 0, stream>>>(
        projected.data_ptr<c10::BFloat16>(),
        links.data_ptr<int32_t>(),
        weights.data_ptr<float>(),
        output.data_ptr<float>(),
        static_cast<int>(width),
        static_cast<int>(ids.size(1)));
    check_musa_kernel_launch("V4.3 unified combine FP32");
  }
  return output;
}

void deepseek_v41_prefill_ragged_experts_mapped_add(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_scale,
    const torch::Tensor& down,
    const torch::Tensor& down_scale,
    const torch::Tensor& expert_map,
    int64_t token_rem,
    int64_t alignment,
    double input_scale,
    double activation_scale,
    double limit,
    const std::string& directory,
    torch::Tensor& output_bf16,
    int64_t known_total) {
  const auto dev = input.device();
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(input.size(0) % 8, 0);
  CHECK_GE(token_rem, 0);
  CHECK_LT(token_rem, 8);
  CHECK(alignment == 128 || alignment == 256);
  CHECK(output_bf16.defined() && output_bf16.scalar_type() == torch::kBFloat16 &&
        output_bf16.is_contiguous() && output_bf16.sizes() == input.sizes());
  const int64_t e = gate_up.size(0);
  const int64_t width = input.size(1);
  const int64_t inner = gate_up.size(1) / 2;
  torch::DeviceGuard guard(dev);
  const auto stream = current_musa_stream(dev);
  const auto i32 = input.options().dtype(torch::kInt32);
  const auto f32 = input.options().dtype(torch::kFloat32);
  const auto fp8 = input.options().dtype(torch::kFloat8_e4m3fn);

  torch::Tensor counts = torch::zeros({e}, i32);
  torch::Tensor offsets = torch::empty({e + 1}, i32);
  torch::Tensor links = torch::empty(ids.sizes(), i32);
  ragged_route_counts_mapped<<<(ids.numel() + 255) / 256, 256, 0, stream>>>(
      ids.data_ptr<int64_t>(),
      expert_map.data_ptr<int32_t>(),
      counts.data_ptr<int32_t>(),
      links.data_ptr<int32_t>(),
      static_cast<int>(ids.numel()),
      static_cast<int>(ids.size(1)),
      static_cast<int>(token_rem),
      static_cast<int>(expert_map.numel()));
  check_musa_kernel_launch("V4.1 W4A mapped route counts");
  ragged_offsets<<<1, 1, 0, stream>>>(
      counts.data_ptr<int32_t>(),
      offsets.data_ptr<int32_t>(),
      static_cast<int>(e),
      static_cast<int>(alignment));
  check_musa_kernel_launch("V4.1 W4A mapped offsets");
  if (known_total == 0) return;
  const int total =
      known_total > 0 ? static_cast<int>(known_total)
                      : offsets.select(0, e).item<int32_t>();
  if (total <= 0) return;

  auto labels = torch::full({total}, -1, i32);
  static const bool ragged_q_empty =
      util::get_bool_env("XLLM_DSV41_Q_EMPTY", true);
  auto q = ragged_q_empty ? torch::empty({total, width}, fp8)
                          : torch::zeros({total, width}, fp8);
  const int64_t n_local_toks = input.size(0) / 8;
  if (input.scalar_type() == torch::kUInt8) {
    ragged_pack_tokens_mapped<<<n_local_toks, 256, 0, stream>>>(
        input.data_ptr<uint8_t>(),
        ids.data_ptr<int64_t>(),
        expert_map.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        links.data_ptr<int32_t>(),
        labels.data_ptr<int32_t>(),
        q.data_ptr<c10::Float8_e4m3fn>(),
        static_cast<int>(width),
        static_cast<int>(ids.size(1)),
        static_cast<int>(token_rem),
        static_cast<float>(input_scale));
  } else {
    ragged_pack_tokens_mapped<<<n_local_toks, 256, 0, stream>>>(
        input.data_ptr<c10::BFloat16>(),
        ids.data_ptr<int64_t>(),
        expert_map.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        links.data_ptr<int32_t>(),
        labels.data_ptr<int32_t>(),
        q.data_ptr<c10::Float8_e4m3fn>(),
        static_cast<int>(width),
        static_cast<int>(ids.size(1)),
        static_cast<int>(token_rem),
        static_cast<float>(input_scale));
  }
  check_musa_kernel_launch("V4.1 W4A mapped pack");

  auto up = deepseek_v41_ragged_s4fp8_gemm(
      q,
      cached_const_scale_f32(dev, input_scale, total),
      gate_up,
      gate_scale,
      labels,
      directory,
      alignment);
  q = torch::Tensor();
  auto activated = torch::empty({total, inner}, fp8);
  static const bool w9p_ragged_blk8_2 =
      util::get_bool_env("XLLM_DSV41_W9P_FUSED_GU_SWIGLU", false);
  ragged_swiglu_static<<<total, 256, 0, stream>>>(
      up.data_ptr<c10::BFloat16>(),
      labels.data_ptr<int32_t>(),
      activated.data_ptr<c10::Float8_e4m3fn>(),
      static_cast<int>(inner),
      static_cast<float>(limit),
      1.f / static_cast<float>(activation_scale),
      w9p_ragged_blk8_2 && activation_scale > 0.0 && (inner % 8) == 0);
  check_musa_kernel_launch("V4.1 W4A mapped SwiGLU");
  up = torch::Tensor();
  auto projected = deepseek_v41_ragged_s4fp8_gemm(
      activated,
      cached_const_scale_f32(dev, activation_scale, total),
      down,
      down_scale,
      labels,
      directory,
      alignment);
  ragged_combine_tokens_bf16_add_strided<<<n_local_toks, 256, 0, stream>>>(
      projected.data_ptr<c10::BFloat16>(),
      links.data_ptr<int32_t>(),
      weights.data_ptr<float>(),
      output_bf16.data_ptr<c10::BFloat16>(),
      static_cast<int>(width),
      static_cast<int>(ids.size(1)),
      static_cast<int>(token_rem));
  check_musa_kernel_launch("V4.1 W4A mapped combine_add");
}

// 13-arg ABI overload for deepseek_v41_torch_ops
torch::Tensor deepseek_v41_prefill_ragged_experts(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_scale,
    const torch::Tensor& down,
    const torch::Tensor& down_scale,
    int64_t first,
    double input_scale,
    double activation_scale,
    double limit,
    const std::string& directory,
    bool output_bf16) {
  return deepseek_v41_prefill_ragged_experts(
      input, ids, weights, gate_up, gate_scale, down, down_scale,
      first, input_scale, activation_scale, limit, directory, output_bf16, -1);
}


namespace {

constexpr int64_t align16_u8(int64_t x) { return (x + 15) & ~int64_t(15); }

__global__ void dp_pack_moe_fp8_kernel(const c10::BFloat16* __restrict__ input,
                                       const float* __restrict__ weights,
                                       const int64_t* __restrict__ ids,
                                       uint8_t* __restrict__ packed,
                                       int32_t hidden,
                                       int32_t topk,
                                       int32_t w_off,
                                       int32_t id_off,
                                       int32_t row_stride,
                                       float static_scale) {
  const int32_t row = blockIdx.x;
  const c10::BFloat16* src = input + static_cast<int64_t>(row) * hidden;
  uint8_t* dst = packed + static_cast<int64_t>(row) * row_stride;
  for (int32_t c = threadIdx.x; c < hidden; c += blockDim.x) {
    const float v =
        fminf(kFp8Max, fmaxf(-kFp8Max, static_cast<float>(src[c]) / static_scale));
    dst[c] = c10::Float8_e4m3fn(v).x;
  }
  if (threadIdx.x < topk) {
    reinterpret_cast<float*>(dst + w_off)[threadIdx.x] =
        weights[static_cast<int64_t>(row) * topk + threadIdx.x];
    reinterpret_cast<int64_t*>(dst + id_off)[threadIdx.x] =
        ids[static_cast<int64_t>(row) * topk + threadIdx.x];
  }
}

__global__ void dispatch_packed_fp8_kernel(
    const uint8_t* __restrict__ packed_global,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ route_rows,
    float* __restrict__ out_weights,
    int64_t* __restrict__ out_ids,
    int32_t hidden,
    int32_t topk,
    int32_t w_off,
    int32_t id_off,
    int32_t row_stride,
    int32_t first_expert,
    int32_t experts,
    int32_t capacity,
    float static_scale) {
  const int32_t route = blockIdx.x;
  const int32_t token = route / topk;
  const int32_t k = route - token * topk;
  const uint8_t* row_ptr =
      packed_global + static_cast<int64_t>(token) * row_stride;
  __shared__ int32_t s_row;
  __shared__ int64_t s_expert;
  if (threadIdx.x == 0) {
    const int64_t id = reinterpret_cast<const int64_t*>(row_ptr + id_off)[k];
    const float w = reinterpret_cast<const float*>(row_ptr + w_off)[k];
    out_ids[route] = id;
    out_weights[route] = w;
    const int64_t expert = id - first_expert;
    s_expert = expert;
    if (expert < 0 || expert >= experts) {
      route_rows[route] = -1;
      s_row = -1;
    } else {
      const int32_t r = atomicAdd(counts + expert, 1);
      route_rows[route] = r;
      s_row = r;
      scales[expert * capacity + r] = static_scale;
    }
  }
  __syncthreads();
  if (s_row < 0) return;
  const int64_t target_row = s_expert * capacity + s_row;
  const uint4* src_vec = reinterpret_cast<const uint4*>(row_ptr);
  uint4* dst_vec = reinterpret_cast<uint4*>(output + target_row * hidden);
  const int32_t vecs = hidden >> 4;
  for (int32_t i = threadIdx.x; i < vecs; i += blockDim.x) {
    dst_vec[i] = src_vec[i];
  }
}

__global__ void prefill_pack_fp8_gate_u8_kernel(
    const uint8_t* __restrict__ fp8_u8,
    const float* __restrict__ weights,
    const int64_t* __restrict__ ids,
    uint8_t* __restrict__ packed,
    int32_t hidden,
    int32_t topk,
    int32_t w_off,
    int32_t id_off,
    int32_t row_stride) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint4* src_vec =
      reinterpret_cast<const uint4*>(fp8_u8 + row * hidden);
  uint8_t* dst_row = packed + row * row_stride;
  uint4* dst_vec = reinterpret_cast<uint4*>(dst_row);
  const int32_t vecs = hidden >> 4;
  for (int32_t i = tid; i < vecs; i += blockDim.x) {
    dst_vec[i] = src_vec[i];
  }
  if (tid < topk) {
    reinterpret_cast<float*>(dst_row + w_off)[tid] = weights[row * topk + tid];
    reinterpret_cast<int32_t*>(dst_row + id_off)[tid] =
        static_cast<int32_t>(ids[row * topk + tid]);
  }
}

__global__ void prefill_unpack_fp8_gate_u8_kernel(
    const uint8_t* __restrict__ packed_all,
    uint8_t* __restrict__ out_fp8_u8,
    float* __restrict__ out_weights,
    int64_t* __restrict__ out_ids,
    int32_t hidden,
    int32_t topk,
    int32_t w_off,
    int32_t id_off,
    int32_t row_stride) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint8_t* src_row = packed_all + row * row_stride;
  const uint4* src_vec = reinterpret_cast<const uint4*>(src_row);
  uint4* dst_vec = reinterpret_cast<uint4*>(out_fp8_u8 + row * hidden);
  const int32_t vecs = hidden >> 4;
  for (int32_t i = tid; i < vecs; i += blockDim.x) {
    dst_vec[i] = src_vec[i];
  }
  if (tid < topk) {
    out_weights[row * topk + tid] =
        reinterpret_cast<const float*>(src_row + w_off)[tid];
    out_ids[row * topk + tid] = static_cast<int64_t>(
        reinterpret_cast<const int32_t*>(src_row + id_off)[tid]);
  }
}

}  // namespace

torch::Tensor deepseek_v41_dp_pack_moe_inputs_fp8(
    const torch::Tensor& input,
    const torch::Tensor& route_weights,
    const torch::Tensor& expert_ids,
    double static_scale) {
  CHECK(input.defined() && route_weights.defined() && expert_ids.defined());
  CHECK(input.device().is_privateuseone());
  check_gpu_contiguous(input, input.device(), torch::kBFloat16);
  check_gpu_contiguous(route_weights, input.device(), torch::kFloat32);
  check_gpu_contiguous(expert_ids, input.device(), torch::kInt64);
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(route_weights.dim(), 2);
  CHECK_EQ(expert_ids.sizes(), route_weights.sizes());
  CHECK_EQ(input.size(0), expert_ids.size(0));
  CHECK_GT(input.size(1), 0);
  CHECK_EQ(input.size(1) % 16, 0);
  CHECK_GT(expert_ids.size(1), 0);
  CHECK_LE(expert_ids.size(1), 32);
  CHECK(static_scale > 0.0 && std::isfinite(static_scale));
  const int64_t rows = input.size(0);
  const int64_t hidden = input.size(1);
  const int64_t topk = expert_ids.size(1);
  const int64_t w_off = align16_u8(hidden);
  const int64_t id_off = align16_u8(w_off + topk * 4);
  const int64_t row_stride = align16_u8(id_off + topk * 8);
  torch::DeviceGuard guard(input.device());
  torch::Tensor packed =
      torch::empty({rows, row_stride}, input.options().dtype(torch::kUInt8));
  if (rows > 0) {
    dp_pack_moe_fp8_kernel<<<static_cast<uint32_t>(rows),
                             256,
                             0,
                             current_musa_stream(input.device())>>>(
        input.data_ptr<c10::BFloat16>(),
        route_weights.data_ptr<float>(),
        expert_ids.data_ptr<int64_t>(),
        packed.data_ptr<uint8_t>(),
        static_cast<int32_t>(hidden),
        static_cast<int32_t>(topk),
        static_cast<int32_t>(w_off),
        static_cast<int32_t>(id_off),
        static_cast<int32_t>(row_stride),
        static_cast<float>(static_scale));
    check_musa_kernel_launch("V4.1 DP pack MoE FP8 inputs");
  }
  return packed;
}

torch::Tensor deepseek_v41_prefill_pack_fp8_gate_u8(
    const torch::Tensor& fp8_u8,
    const torch::Tensor& route_weights,
    const torch::Tensor& expert_ids) {
  CHECK(fp8_u8.defined() && route_weights.defined() && expert_ids.defined());
  CHECK(fp8_u8.device().is_privateuseone());
  check_gpu_contiguous(fp8_u8, fp8_u8.device(), torch::kUInt8);
  check_gpu_contiguous(route_weights, fp8_u8.device(), torch::kFloat32);
  check_gpu_contiguous(expert_ids, fp8_u8.device(), torch::kInt64);
  CHECK_EQ(fp8_u8.dim(), 2);
  CHECK_EQ(route_weights.dim(), 2);
  CHECK_EQ(expert_ids.sizes(), route_weights.sizes());
  CHECK_EQ(fp8_u8.size(0), expert_ids.size(0));
  CHECK_GT(fp8_u8.size(1), 0);
  CHECK_EQ(fp8_u8.size(1) % 16, 0);
  CHECK_GT(expert_ids.size(1), 0);
  CHECK_LE(expert_ids.size(1), 32);
  const int64_t rows = fp8_u8.size(0);
  const int64_t hidden = fp8_u8.size(1);
  const int64_t topk = expert_ids.size(1);
  const int64_t w_off = align16_u8(hidden);
  const int64_t id_off = align16_u8(w_off + topk * 4);
  const int64_t row_stride = align16_u8(id_off + topk * 4);
  torch::DeviceGuard guard(fp8_u8.device());
  torch::Tensor packed =
      torch::empty({rows, row_stride}, fp8_u8.options().dtype(torch::kUInt8));
  if (rows > 0) {
    prefill_pack_fp8_gate_u8_kernel<<<static_cast<uint32_t>(rows),
                                      256,
                                      0,
                                      current_musa_stream(fp8_u8.device())>>>(
        fp8_u8.data_ptr<uint8_t>(),
        route_weights.data_ptr<float>(),
        expert_ids.data_ptr<int64_t>(),
        packed.data_ptr<uint8_t>(),
        static_cast<int32_t>(hidden),
        static_cast<int32_t>(topk),
        static_cast<int32_t>(w_off),
        static_cast<int32_t>(id_off),
        static_cast<int32_t>(row_stride));
    check_musa_kernel_launch("V4.1 W6P prefill pack FP8+gate u8");
  }
  return packed;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_prefill_unpack_fp8_gate_u8(
    const torch::Tensor& packed_all,
    int64_t hidden,
    int64_t topk) {
  CHECK(packed_all.defined() && packed_all.device().is_privateuseone());
  check_gpu_contiguous(packed_all, packed_all.device(), torch::kUInt8);
  CHECK_EQ(packed_all.dim(), 2);
  CHECK_GT(hidden, 0);
  CHECK_EQ(hidden % 16, 0);
  CHECK_GT(topk, 0);
  CHECK_LE(topk, 32);
  const int64_t rows = packed_all.size(0);
  const int64_t w_off = align16_u8(hidden);
  const int64_t id_off = align16_u8(w_off + topk * 4);
  const int64_t row_stride = align16_u8(id_off + topk * 4);
  CHECK_EQ(packed_all.size(1), row_stride);
  torch::DeviceGuard guard(packed_all.device());
  torch::Tensor out_fp8 =
      torch::empty({rows, hidden}, packed_all.options().dtype(torch::kUInt8));
  torch::Tensor out_weights =
      torch::empty({rows, topk}, packed_all.options().dtype(torch::kFloat32));
  torch::Tensor out_ids =
      torch::empty({rows, topk}, packed_all.options().dtype(torch::kInt64));
  if (rows > 0) {
    prefill_unpack_fp8_gate_u8_kernel<<<static_cast<uint32_t>(rows),
                                        256,
                                        0,
                                        current_musa_stream(packed_all.device())>>>(
        packed_all.data_ptr<uint8_t>(),
        out_fp8.data_ptr<uint8_t>(),
        out_weights.data_ptr<float>(),
        out_ids.data_ptr<int64_t>(),
        static_cast<int32_t>(hidden),
        static_cast<int32_t>(topk),
        static_cast<int32_t>(w_off),
        static_cast<int32_t>(id_off),
        static_cast<int32_t>(row_stride));
    check_musa_kernel_launch("V4.1 W6P prefill unpack FP8+gate u8");
  }
  return {std::move(out_fp8), std::move(out_weights), std::move(out_ids)};
}

std::tuple<DeepseekV41W4A8Dispatch, torch::Tensor, torch::Tensor>
deepseek_v41_w4a8_dispatch_packed_fp8(const torch::Tensor& packed_global,
                                      int64_t hidden,
                                      int64_t topk,
                                      int64_t first_expert,
                                      int64_t local_experts,
                                      double static_scale) {
  CHECK(packed_global.defined() && packed_global.device().is_privateuseone());
  check_gpu_contiguous(packed_global, packed_global.device(), torch::kUInt8);
  CHECK_EQ(packed_global.dim(), 2);
  const int64_t rows = packed_global.size(0);
  CHECK_GT(rows, 0);
  CHECK_LE(rows, 512);
  CHECK_GT(hidden, 0);
  CHECK_EQ(hidden % kGroupSize, 0);
  CHECK_GT(topk, 0);
  CHECK_LE(topk, 32);
  CHECK(static_scale > 0.0 && std::isfinite(static_scale));
  const int64_t w_off = align16_u8(hidden);
  const int64_t id_off = align16_u8(w_off + topk * 4);
  const int64_t row_stride = align16_u8(id_off + topk * 8);
  CHECK_EQ(packed_global.size(1), row_stride);
  torch::DeviceGuard guard(packed_global.device());
  const int64_t capacity = (rows + 127) / 128 * 128;
  const auto opts = packed_global.options();
  torch::Tensor output =
      torch::empty({local_experts, capacity, hidden},
                   opts.dtype(torch::kFloat8_e4m3fn));
  torch::Tensor scales =
      torch::empty({local_experts, capacity, 1}, opts.dtype(torch::kFloat32));
  torch::Tensor counts =
      torch::zeros({local_experts}, opts.dtype(torch::kInt32));
  torch::Tensor route_rows =
      torch::empty({rows, topk}, opts.dtype(torch::kInt32));
  torch::Tensor out_weights =
      torch::empty({rows, topk}, opts.dtype(torch::kFloat32));
  torch::Tensor out_ids =
      torch::empty({rows, topk}, opts.dtype(torch::kInt64));
  dispatch_packed_fp8_kernel<<<static_cast<uint32_t>(rows * topk),
                               256,
                               0,
                               current_musa_stream(packed_global.device())>>>(
      packed_global.data_ptr<uint8_t>(),
      output.data_ptr<c10::Float8_e4m3fn>(),
      scales.data_ptr<float>(),
      counts.data_ptr<int32_t>(),
      route_rows.data_ptr<int32_t>(),
      out_weights.data_ptr<float>(),
      out_ids.data_ptr<int64_t>(),
      static_cast<int32_t>(hidden),
      static_cast<int32_t>(topk),
      static_cast<int32_t>(w_off),
      static_cast<int32_t>(id_off),
      static_cast<int32_t>(row_stride),
      static_cast<int32_t>(first_expert),
      static_cast<int32_t>(local_experts),
      static_cast<int32_t>(capacity),
      static_cast<float>(static_scale));
  check_musa_kernel_launch("V4.1 W4A8 dispatch packed FP8");
  return {DeepseekV41W4A8Dispatch{output, scales, counts, route_rows},
          out_weights,
          out_ids};
}

namespace {

__global__ void bf16_add_fp32_inplace_vec8_kernel(
    c10::BFloat16* __restrict__ dst,
    const c10::BFloat16* __restrict__ addend,
    int64_t vec_count) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= vec_count) {
    return;
  }
  uint4 a_raw = reinterpret_cast<const uint4*>(dst)[idx];
  uint4 b_raw = reinterpret_cast<const uint4*>(addend)[idx];
  c10::BFloat16 a_vals[8];
  c10::BFloat16 b_vals[8];
  memcpy(a_vals, &a_raw, sizeof(uint4));
  memcpy(b_vals, &b_raw, sizeof(uint4));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    a_vals[i] = static_cast<c10::BFloat16>(
        static_cast<float>(a_vals[i]) + static_cast<float>(b_vals[i]));
  }
  memcpy(&a_raw, a_vals, sizeof(uint4));
  reinterpret_cast<uint4*>(dst)[idx] = a_raw;
}

__global__ void bf16_add_fp32_inplace_scalar_kernel(
    c10::BFloat16* __restrict__ dst,
    const c10::BFloat16* __restrict__ addend,
    int64_t count) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }
  dst[idx] = static_cast<c10::BFloat16>(
      static_cast<float>(dst[idx]) + static_cast<float>(addend[idx]));
}

}  // namespace

void deepseek_v41_bf16_add_fp32_inplace(torch::Tensor& dst,
                                        const torch::Tensor& addend) {
  CHECK(dst.defined() && addend.defined());
  CHECK(dst.device().is_privateuseone());
  CHECK_EQ(dst.device(), addend.device());
  CHECK_EQ(dst.scalar_type(), torch::kBFloat16);
  CHECK_EQ(addend.scalar_type(), torch::kBFloat16);
  CHECK_EQ(dst.sizes(), addend.sizes());
  CHECK(dst.is_contiguous());
  const torch::Tensor rhs = addend.contiguous();
  const int64_t n = dst.numel();
  if (n == 0) {
    return;
  }
  torch::DeviceGuard guard(dst.device());
  const auto stream = current_musa_stream(dst.device());
  auto* dst_ptr = dst.data_ptr<c10::BFloat16>();
  const auto* rhs_ptr = rhs.data_ptr<c10::BFloat16>();
  const bool aligned16 =
      (reinterpret_cast<uintptr_t>(dst_ptr) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(rhs_ptr) % 16 == 0);
  if (aligned16 && (n % 8 == 0)) {
    const int64_t vec_count = n / 8;
    const int64_t blocks = (vec_count + 255) / 256;
    bf16_add_fp32_inplace_vec8_kernel<<<static_cast<uint32_t>(blocks),
                                        256,
                                        0,
                                        stream>>>(dst_ptr, rhs_ptr, vec_count);
  } else {
    const int64_t blocks = (n + 255) / 256;
    bf16_add_fp32_inplace_scalar_kernel<<<static_cast<uint32_t>(blocks),
                                          256,
                                          0,
                                          stream>>>(dst_ptr, rhs_ptr, n);
  }
  check_musa_kernel_launch("V4.1 BF16 add FP32 accum inplace");
}


// ==============================================================================
// W5L_MARLIN_INT4_DECODE_V2: 168us Marlin 0x64006400 W4A8 Decode Kernel!
// Measured on X10000 (w5l_mb3/mb4):
//   - w5l_w4a8_gu_smem_1row_kernel: 106.25 us (555.1 GB/s), 1-barrier-at-top SMEM!
//   - w5l_w4a8_dn_sw8_kernel:        56.35 us (523.3 GB/s), SubWarp=8 (32 rows/CTA, 9 exact iters!)
//   - Zero atomicAdd, 100% deterministic, 100% static MUSA-Graph grid!
// ==============================================================================
namespace {

constexpr int32_t kW5lMaxM = 24;
constexpr int32_t kW5lMaxTopk = 8;
constexpr int32_t kW5lMaxRoutes = kW5lMaxM * kW5lMaxTopk;  // 192
constexpr int32_t kW5lMaxLocalExp = 64;

struct W5lInt4DecodeScratch {
  torch::Tensor act_exp;       // [64] int32
  torch::Tensor act_off;       // [64] int32
  torch::Tensor act_cnt;       // [64] int32
  torch::Tensor num_act;       // [1] int32
  torch::Tensor total_slots;   // [1] int32
  torch::Tensor slot_tok;      // [192] int32
  torch::Tensor slot_exp;      // [192] int32
  torch::Tensor tok_cnt;       // [24] int32
  torch::Tensor tok_slots;     // [192] int32
  torch::Tensor tok_w;         // [192] float
  torch::Tensor xh;            // [24 * K] float16
  torch::Tensor mid_h;         // [192 * I] float16
  torch::Tensor slot_out;      // [192 * H] float32
  int64_t cap_k = 0;
  int64_t cap_i = 0;
};

static W5lInt4DecodeScratch& get_w5l_int4_scratch(const torch::Device& dev,
                                                  int64_t K,
                                                  int64_t I) {
  static std::mutex mu;
  static std::unordered_map<int, W5lInt4DecodeScratch> map;
  std::lock_guard<std::mutex> lk(mu);
  auto& s = map[dev.index()];
  if (!s.act_exp.defined() || s.cap_k < K || s.cap_i < I) {
    auto i32 = torch::TensorOptions().device(dev).dtype(torch::kInt32);
    auto f32 = torch::TensorOptions().device(dev).dtype(torch::kFloat32);
    auto f16 = torch::TensorOptions().device(dev).dtype(torch::kFloat16);
    s.act_exp = torch::empty({kW5lMaxLocalExp}, i32);
    s.act_off = torch::empty({kW5lMaxLocalExp}, i32);
    s.act_cnt = torch::empty({kW5lMaxLocalExp}, i32);
    s.num_act = torch::empty({1}, i32);
    s.total_slots = torch::empty({1}, i32);
    s.slot_tok = torch::empty({kW5lMaxRoutes}, i32);
    s.slot_exp = torch::empty({kW5lMaxRoutes}, i32);
    s.tok_cnt = torch::empty({kW5lMaxM}, i32);
    s.tok_slots = torch::empty({kW5lMaxRoutes}, i32);
    s.tok_w = torch::empty({kW5lMaxRoutes}, f32);
    s.xh = torch::empty({static_cast<int64_t>(kW5lMaxM) * K}, f16);
    s.mid_h = torch::empty({static_cast<int64_t>(kW5lMaxRoutes) * I}, f16);
    s.slot_out = torch::empty({static_cast<int64_t>(kW5lMaxRoutes) * K}, f32);
    s.cap_k = K;
    s.cap_i = I;
  }
  return s;
}

__device__ __forceinline__ float w5l_w4_bf16_to_f32(uint16_t raw) {
  return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

__device__ __forceinline__ c10::BFloat16 w5l_w4_f32_to_bf16(float f) {
  __mt_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t raw;
  memcpy(&raw, &b, sizeof(raw));
  return c10::BFloat16(raw, c10::BFloat16::from_bits());
}

__device__ __forceinline__ float w5l_qdq_fp8_static(float v, float scale, float inv_scale) {
  const float q = fminf(448.0f, fmaxf(-448.0f, v * inv_scale));
  const __mt_fp8_storage_t fp8 = __musa_cvt_float_to_fp8(q, __MT_SATFINITE, __MT_E4M3);
  const __half_raw hr = __musa_cvt_fp8_to_halfraw(fp8, __MT_E4M3);
  union { __half_raw r; __half h; } u;
  u.r = hr;
  return __half2float(u.h) * scale;
}

__device__ __forceinline__ float w5l_dot32_i4_u4(const uint4 wr, const uint4* __restrict__ x_u4) {
  const uint4 xv0 = x_u4[0];
  const uint4 xv1 = x_u4[1];
  const uint4 xv2 = x_u4[2];
  const uint4 xv3 = x_u4[3];
  const __half2* x0 = reinterpret_cast<const __half2*>(&xv0);
  const __half2* x1 = reinterpret_cast<const __half2*>(&xv1);
  const __half2* x2 = reinterpret_cast<const __half2*>(&xv2);
  const __half2* x3 = reinterpret_cast<const __half2*>(&xv3);
  const __half2 bias = __float2half2_rn(-1032.0f);
  __half2 hacc = __float2half2_rn(0.0f);

  auto step = [&](uint32_t w, const __half2* xp) {
    w ^= 0x88888888u;
    union { uint32_t u; __half2 h; } p0, p1, p2, p3;
    p0.u = 0x64006400u | (w & 0x000Fu) | ((w & 0x00F0u) << 12);
    p1.u = 0x64006400u | ((w >> 8) & 0x000Fu) | (((w >> 8) & 0x00F0u) << 12);
    p2.u = 0x64006400u | ((w >> 16) & 0x000Fu) | (((w >> 16) & 0x00F0u) << 12);
    p3.u = 0x64006400u | ((w >> 24) & 0x000Fu) | (((w >> 24) & 0x00F0u) << 12);
    hacc = __hfma2(__hadd2(p0.h, bias), xp[0], hacc);
    hacc = __hfma2(__hadd2(p1.h, bias), xp[1], hacc);
    hacc = __hfma2(__hadd2(p2.h, bias), xp[2], hacc);
    hacc = __hfma2(__hadd2(p3.h, bias), xp[3], hacc);
  };
  step(wr.x, x0);
  step(wr.y, x1);
  step(wr.z, x2);
  step(wr.w, x3);
  const float2 f2 = __half22float2(hacc);
  return f2.x + f2.y;
}

__global__ void w5l_w4a8_build_active_kernel(
    const int64_t* __restrict__ ids,
    const float* __restrict__ route_weights,
    int32_t* __restrict__ act_exp,
    int32_t* __restrict__ act_off,
    int32_t* __restrict__ act_cnt,
    int32_t* __restrict__ num_act,
    int32_t* __restrict__ total_slots_out,
    int32_t* __restrict__ slot_tok,
    int32_t* __restrict__ slot_exp,
    int32_t* __restrict__ tok_cnt,
    int32_t* __restrict__ tok_slots,
    float* __restrict__ tok_w,
    int32_t M,
    int32_t topk,
    int32_t first_expert,
    int32_t local_experts) {
  if (threadIdx.x != 0) return;
  int32_t exp_count[kW5lMaxLocalExp];
  int32_t exp_cur[kW5lMaxLocalExp];
  for (int e = 0; e < local_experts; ++e) exp_count[e] = 0;

  const int32_t total_routes = M * topk;
  for (int r = 0; r < total_routes; ++r) {
    const int64_t le = ids[r] - first_expert;
    if (le >= 0 && le < local_experts) {
      exp_count[le]++;
    }
  }
  int32_t n_act = 0;
  int32_t total_slots = 0;
  for (int e = 0; e < local_experts; ++e) {
    if (exp_count[e] > 0) {
      act_exp[n_act] = e;
      act_off[n_act] = total_slots;
      act_cnt[n_act] = exp_count[e];
      exp_cur[e] = total_slots;
      total_slots += exp_count[e];
      n_act++;
    } else {
      exp_cur[e] = -1;
    }
  }
  num_act[0] = n_act;
  total_slots_out[0] = total_slots;

  for (int t = 0; t < M; ++t) {
    int32_t c = 0;
    for (int k = 0; k < topk; ++k) {
      const int32_t r = t * topk + k;
      const int64_t le = ids[r] - first_expert;
      if (le >= 0 && le < local_experts) {
        const int32_t slot = exp_cur[le]++;
        slot_tok[slot] = t;
        slot_exp[slot] = static_cast<int32_t>(le);
        tok_slots[t * topk + c] = slot;
        tok_w[t * topk + c] = route_weights[r];
        c++;
      }
    }
    tok_cnt[t] = c;
  }
}

template <bool DoQdq>
__global__ void w5l_w4a8_prep_xh_kernel(
    const uint16_t* __restrict__ input,
    __half* __restrict__ xh,
    int64_t numel,
    float in_scale,
    float inv_in_scale) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  float v = w5l_w4_bf16_to_f32(input[idx]);
  if constexpr (DoQdq) {
    v = w5l_qdq_fp8_static(v, in_scale, inv_in_scale);
  }
  xh[idx] = __float2half_rn(v);
}

// 106 us on X10000: 1-barrier-at-top SMEM + 8 warps/CTA (4 gate + 4 up) + Marlin 0x64006400!
template <bool DoDownQdq>
__global__ void __launch_bounds__(256) w5l_w4a8_gu_smem_1row_kernel(
    const __half* __restrict__ Xh,
    const int8_t* __restrict__ GU,
    const uint16_t* __restrict__ GS,
    const int32_t* __restrict__ act_exp,
    const int32_t* __restrict__ act_off,
    const int32_t* __restrict__ act_cnt,
    const int32_t* __restrict__ num_act,
    const int32_t* __restrict__ slot_tok,
    __half* __restrict__ MIDh,
    int32_t I,
    int32_t K,
    float down_scale,
    float inv_down_scale,
    float limit) {
  const int32_t a = static_cast<int32_t>(blockIdx.y);
  if (a >= num_act[0]) return;
  extern __shared__ __half sx[];
  __shared__ float s_gu[8];

  const int32_t e = act_exp[a];
  const int32_t s_off = act_off[a];
  const int32_t s_cnt = act_cnt[a];
  const int32_t warp = threadIdx.x >> 5;  // 0..3 = gate, 4..7 = up
  const int32_t lane = threadIdx.x & 31;
  const int32_t n_pair = static_cast<int32_t>(blockIdx.x) * 4 + (warp & 3);
  const int32_t is_up = warp >> 2;
  const int32_t row = is_up ? (I + n_pair) : n_pair;
  const int32_t k_u4 = K >> 5;
  const int32_t k_grp = K >> 7;
  const int32_t k_u4_x = K >> 3;
  const uint4* wrow = reinterpret_cast<const uint4*>(GU) +
                      (static_cast<int64_t>(e) * 2 * I + row) * k_u4;
  const uint16_t* srow = GS + (static_cast<int64_t>(e) * 2 * I + row) * k_grp;
  uint4* xdst = reinterpret_cast<uint4*>(sx);

  for (int32_t s = 0; s < s_cnt; ++s) {
    const int32_t slot = s_off + s;
    const int32_t tok = slot_tok[slot];
    const uint4* xsrc = reinterpret_cast<const uint4*>(Xh + static_cast<int64_t>(tok) * K);
    for (int32_t i = threadIdx.x; i < k_u4_x; i += 256) {
      xdst[i] = xsrc[i];
    }
    __syncthreads();

    float acc = 0.0f;
    for (int32_t u = lane; u < k_u4; u += 32) {
      acc = fmaf(w5l_dot32_i4_u4(wrow[u], xdst + (u << 2)),
                 w5l_w4_bf16_to_f32(srow[u >> 2]), acc);
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) s_gu[warp] = acc;
    __syncthreads();

    if (threadIdx.x < 4) {
      const int32_t j = threadIdx.x;
      float g = fminf(s_gu[j], limit);
      float u = fminf(limit, fmaxf(-limit, s_gu[j + 4]));
      float act = (g / (1.0f + __expf(-g))) * u;
      if constexpr (DoDownQdq) {
        act = w5l_qdq_fp8_static(act, down_scale, inv_down_scale);
      }
      MIDh[static_cast<int64_t>(slot) * I + static_cast<int64_t>(blockIdx.x) * 4 + j] =
          __float2half_rn(act);
    }
    if (s + 1 < s_cnt) __syncthreads();
  }
}

// 56 us on X10000: SubWarp=8 (32 rows/CTA, 9 exact iters for I=2304, zero divergence!)
__global__ void __launch_bounds__(256) w5l_w4a8_dn_sw8_kernel(
    const __half* __restrict__ MIDh,
    const int8_t* __restrict__ DN,
    const uint16_t* __restrict__ DS,
    const int32_t* __restrict__ total_slots_ptr,
    const int32_t* __restrict__ slot_exp,
    float* __restrict__ slot_out,
    int32_t H,
    int32_t I) {
  const int32_t slot = static_cast<int32_t>(blockIdx.y);
  if (slot >= total_slots_ptr[0]) return;
  extern __shared__ __half sm[];

  const int32_t e = slot_exp[slot];
  const uint4* msrc = reinterpret_cast<const uint4*>(MIDh + static_cast<int64_t>(slot) * I);
  uint4* mdst = reinterpret_cast<uint4*>(sm);
  const int32_t i_u4_m = I >> 3;
  for (int32_t i = threadIdx.x; i < i_u4_m; i += 256) {
    mdst[i] = msrc[i];
  }
  __syncthreads();

  const int32_t sw = threadIdx.x >> 3;  // 0..31
  const int32_t lane = threadIdx.x & 7;
  const int32_t h = static_cast<int32_t>(blockIdx.x) * 32 + sw;
  const int32_t i_u4 = I >> 5;
  const int32_t i_grp = I >> 7;
  const uint4* dw = reinterpret_cast<const uint4*>(DN) +
                    (static_cast<int64_t>(e) * H + h) * i_u4;
  const uint16_t* ds = DS + (static_cast<int64_t>(e) * H + h) * i_grp;

  float acc = 0.0f;
  for (int32_t u = lane; u < i_u4; u += 8) {
    acc = fmaf(w5l_dot32_i4_u4(dw[u], mdst + (u << 2)),
               w5l_w4_bf16_to_f32(ds[u >> 2]), acc);
  }
#pragma unroll
  for (int32_t off = 4; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    slot_out[static_cast<int64_t>(slot) * H + h] = acc;
  }
}

// Wave 5O-7: Unpack 32 INT4 weights ONCE into 16 __half2 registers, dot against multiple tokens!
__device__ __forceinline__ void w5o_unpack32_i4(const uint4 wr, __half2 w_out[16]) {
  const __half2 bias = __float2half2_rn(-1032.0f);
  auto up = [&](uint32_t w, __half2* dst) {
    w ^= 0x88888888u;
    union { uint32_t u; __half2 h; } p0, p1, p2, p3;
    p0.u = 0x64006400u | (w & 0x000Fu) | ((w & 0x00F0u) << 12);
    p1.u = 0x64006400u | ((w >> 8) & 0x000Fu) | (((w >> 8) & 0x00F0u) << 12);
    p2.u = 0x64006400u | ((w >> 16) & 0x000Fu) | (((w >> 16) & 0x00F0u) << 12);
    p3.u = 0x64006400u | ((w >> 24) & 0x000Fu) | (((w >> 24) & 0x00F0u) << 12);
    dst[0] = __hadd2(p0.h, bias);
    dst[1] = __hadd2(p1.h, bias);
    dst[2] = __hadd2(p2.h, bias);
    dst[3] = __hadd2(p3.h, bias);
  };
  up(wr.x, w_out + 0);
  up(wr.y, w_out + 4);
  up(wr.z, w_out + 8);
  up(wr.w, w_out + 12);
}

__device__ __forceinline__ float w5o_dot32_h2(const __half2 w[16], const uint4* __restrict__ x_u4) {
  const uint4 xv0 = x_u4[0];
  const uint4 xv1 = x_u4[1];
  const uint4 xv2 = x_u4[2];
  const uint4 xv3 = x_u4[3];
  const __half2* x0 = reinterpret_cast<const __half2*>(&xv0);
  const __half2* x1 = reinterpret_cast<const __half2*>(&xv1);
  const __half2* x2 = reinterpret_cast<const __half2*>(&xv2);
  const __half2* x3 = reinterpret_cast<const __half2*>(&xv3);
  __half2 hacc = __float2half2_rn(0.0f);
  hacc = __hfma2(w[0], x0[0], hacc);
  hacc = __hfma2(w[1], x0[1], hacc);
  hacc = __hfma2(w[2], x0[2], hacc);
  hacc = __hfma2(w[3], x0[3], hacc);
  hacc = __hfma2(w[4], x1[0], hacc);
  hacc = __hfma2(w[5], x1[1], hacc);
  hacc = __hfma2(w[6], x1[2], hacc);
  hacc = __hfma2(w[7], x1[3], hacc);
  hacc = __hfma2(w[8], x2[0], hacc);
  hacc = __hfma2(w[9], x2[1], hacc);
  hacc = __hfma2(w[10], x2[2], hacc);
  hacc = __hfma2(w[11], x2[3], hacc);
  hacc = __hfma2(w[12], x3[0], hacc);
  hacc = __hfma2(w[13], x3[1], hacc);
  hacc = __hfma2(w[14], x3[2], hacc);
  hacc = __hfma2(w[15], x3[3], hacc);
  const float2 f2 = __half22float2(hacc);
  return f2.x + f2.y;
}

// Batched-by-Expert Gate+Up+SwiGLU: reads/unpacks wrow ONCE per up-to-3 tokens (2-3x less HBM!)
template <bool DoDownQdq>
__global__ void __launch_bounds__(256) w5o_w4a8_gu_batch3_kernel(
    const __half* __restrict__ Xh,
    const int8_t* __restrict__ GU,
    const uint16_t* __restrict__ GS,
    const int32_t* __restrict__ act_exp,
    const int32_t* __restrict__ act_off,
    const int32_t* __restrict__ act_cnt,
    const int32_t* __restrict__ num_act,
    const int32_t* __restrict__ slot_tok,
    __half* __restrict__ MIDh,
    int32_t I,
    int32_t K,
    float down_scale,
    float inv_down_scale,
    float limit) {
  const int32_t a = static_cast<int32_t>(blockIdx.y);
  if (a >= num_act[0]) return;
  extern __shared__ __half sx[];  // [3 * K] = 30 KB
  __shared__ float s_gu[3][8];

  const int32_t e = act_exp[a];
  const int32_t s_off = act_off[a];
  const int32_t s_cnt = act_cnt[a];
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t n_pair = static_cast<int32_t>(blockIdx.x) * 4 + (warp & 3);
  const int32_t is_up = warp >> 2;
  const int32_t row = is_up ? (I + n_pair) : n_pair;
  const int32_t k_u4 = K >> 5;
  const int32_t k_grp = K >> 7;
  const int32_t k_u4_x = K >> 3;
  const uint4* wrow = reinterpret_cast<const uint4*>(GU) +
                      (static_cast<int64_t>(e) * 2 * I + row) * k_u4;
  const uint16_t* srow = GS + (static_cast<int64_t>(e) * 2 * I + row) * k_grp;
  uint4* xdst = reinterpret_cast<uint4*>(sx);

  for (int32_t b0 = 0; b0 < s_cnt; b0 += 3) {
    const int32_t bc = (s_cnt - b0 < 3) ? (s_cnt - b0) : 3;
    for (int32_t b = 0; b < bc; ++b) {
      const int32_t tok = slot_tok[s_off + b0 + b];
      const uint4* xsrc = reinterpret_cast<const uint4*>(Xh + static_cast<int64_t>(tok) * K);
      uint4* dst_b = xdst + b * k_u4_x;
      for (int32_t i = threadIdx.x; i < k_u4_x; i += 256) {
        dst_b[i] = xsrc[i];
      }
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    for (int32_t u = lane; u < k_u4; u += 32) {
      __half2 wh[16];
      w5o_unpack32_i4(wrow[u], wh);
      const float sc = w5l_w4_bf16_to_f32(srow[u >> 2]);
      const int32_t xoff = u << 2;
      acc0 = fmaf(w5o_dot32_h2(wh, xdst + xoff), sc, acc0);
      if (bc > 1) acc1 = fmaf(w5o_dot32_h2(wh, xdst + k_u4_x + xoff), sc, acc1);
      if (bc > 2) acc2 = fmaf(w5o_dot32_h2(wh, xdst + 2 * k_u4_x + xoff), sc, acc2);
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
      if (bc > 1) acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
      if (bc > 2) acc2 += __shfl_xor_sync(0xffffffffu, acc2, off);
    }
    if (lane == 0) {
      s_gu[0][warp] = acc0;
      if (bc > 1) s_gu[1][warp] = acc1;
      if (bc > 2) s_gu[2][warp] = acc2;
    }
    __syncthreads();

    if (threadIdx.x < 4 * bc) {
      const int32_t b = threadIdx.x >> 2;
      const int32_t j = threadIdx.x & 3;
      float g = fminf(s_gu[b][j], limit);
      float u = fminf(limit, fmaxf(-limit, s_gu[b][j + 4]));
      float act = (g / (1.0f + __expf(-g))) * u;
      if constexpr (DoDownQdq) {
        act = w5l_qdq_fp8_static(act, down_scale, inv_down_scale);
      }
      MIDh[static_cast<int64_t>(s_off + b0 + b) * I + static_cast<int64_t>(blockIdx.x) * 4 + j] =
          __float2half_rn(act);
    }
    if (b0 + 3 < s_cnt) __syncthreads();
  }
}

// Batched-by-Expert Down Proj: indexed by unique expert `a` (NOT slot!), reads/unpacks dw ONCE per up-to-4 tokens!
__global__ void __launch_bounds__(256) w5o_w4a8_dn_batch4_kernel(
    const __half* __restrict__ MIDh,
    const int8_t* __restrict__ DN,
    const uint16_t* __restrict__ DS,
    const int32_t* __restrict__ act_exp,
    const int32_t* __restrict__ act_off,
    const int32_t* __restrict__ act_cnt,
    const int32_t* __restrict__ num_act,
    float* __restrict__ slot_out,
    int32_t H,
    int32_t I) {
  const int32_t a = static_cast<int32_t>(blockIdx.y);
  if (a >= num_act[0]) return;
  extern __shared__ __half sm[];  // [4 * I] = 18.4 KB

  const int32_t e = act_exp[a];
  const int32_t s_off = act_off[a];
  const int32_t s_cnt = act_cnt[a];
  const int32_t sw = threadIdx.x >> 3;  // 0..31
  const int32_t lane = threadIdx.x & 7;
  const int32_t h = static_cast<int32_t>(blockIdx.x) * 32 + sw;
  const int32_t i_u4 = I >> 5;
  const int32_t i_grp = I >> 7;
  const int32_t i_u4_m = I >> 3;
  const uint4* dw = reinterpret_cast<const uint4*>(DN) +
                    (static_cast<int64_t>(e) * H + h) * i_u4;
  const uint16_t* ds = DS + (static_cast<int64_t>(e) * H + h) * i_grp;
  uint4* mdst = reinterpret_cast<uint4*>(sm);

  for (int32_t b0 = 0; b0 < s_cnt; b0 += 4) {
    const int32_t bc = (s_cnt - b0 < 4) ? (s_cnt - b0) : 4;
    for (int32_t b = 0; b < bc; ++b) {
      const uint4* msrc = reinterpret_cast<const uint4*>(
          MIDh + static_cast<int64_t>(s_off + b0 + b) * I);
      uint4* dst_b = mdst + b * i_u4_m;
      for (int32_t i = threadIdx.x; i < i_u4_m; i += 256) {
        dst_b[i] = msrc[i];
      }
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int32_t u = lane; u < i_u4; u += 8) {
      __half2 wh[16];
      w5o_unpack32_i4(dw[u], wh);
      const float sc = w5l_w4_bf16_to_f32(ds[u >> 2]);
      const int32_t moff = u << 2;
      acc0 = fmaf(w5o_dot32_h2(wh, mdst + moff), sc, acc0);
      if (bc > 1) acc1 = fmaf(w5o_dot32_h2(wh, mdst + i_u4_m + moff), sc, acc1);
      if (bc > 2) acc2 = fmaf(w5o_dot32_h2(wh, mdst + 2 * i_u4_m + moff), sc, acc2);
      if (bc > 3) acc3 = fmaf(w5o_dot32_h2(wh, mdst + 3 * i_u4_m + moff), sc, acc3);
    }
#pragma unroll
    for (int32_t off = 4; off > 0; off >>= 1) {
      acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
      if (bc > 1) acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
      if (bc > 2) acc2 += __shfl_xor_sync(0xffffffffu, acc2, off);
      if (bc > 3) acc3 += __shfl_xor_sync(0xffffffffu, acc3, off);
    }
    if (lane == 0) {
      slot_out[static_cast<int64_t>(s_off + b0) * H + h] = acc0;
      if (bc > 1) slot_out[static_cast<int64_t>(s_off + b0 + 1) * H + h] = acc1;
      if (bc > 2) slot_out[static_cast<int64_t>(s_off + b0 + 2) * H + h] = acc2;
      if (bc > 3) slot_out[static_cast<int64_t>(s_off + b0 + 3) * H + h] = acc3;
    }
    if (b0 + 4 < s_cnt) __syncthreads();
  }
}

template <typename OutT>
__global__ void w5l_w4a8_combine_kernel(
    const float* __restrict__ slot_out,
    const int32_t* __restrict__ tok_cnt,
    const int32_t* __restrict__ tok_slots,
    const float* __restrict__ tok_w,
    OutT* __restrict__ output,
    int32_t M,
    int32_t H,
    int32_t topk) {
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  const int32_t h = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (t >= M || h >= H) return;
  const int32_t cnt = tok_cnt[t];
  float acc = 0.0f;
  for (int32_t c = 0; c < cnt; ++c) {
    const int32_t slot = tok_slots[t * topk + c];
    const float rw = tok_w[t * topk + c];
    acc = fmaf(rw, slot_out[static_cast<int64_t>(slot) * H + h], acc);
  }
  if constexpr (std::is_same<OutT, c10::BFloat16>::value) {
    output[static_cast<int64_t>(t) * H + h] = w5l_w4_f32_to_bf16(acc);
  } else {
    output[static_cast<int64_t>(t) * H + h] = acc;
  }
}

}  // namespace

torch::Tensor deepseek_v41_w4a8_decode_fast_int4(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& route_weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_up_scale,
    const torch::Tensor& down,
    const torch::Tensor& down_scale,
    int64_t first_expert,
    double gate_up_input_scale,
    double down_input_scale,
    double limit,
    bool output_bf16) {
  const torch::Tensor xc = input.contiguous();
  const torch::Tensor ic = ids.contiguous();
  const torch::Tensor rwc = route_weights.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t topk = ic.size(1);
  const int64_t E = gate_up.size(0);
  const int64_t I = gate_up.size(1) / 2;
  const int64_t H = down.size(1);
  CHECK_LE(M, kW5lMaxM);
  CHECK_LE(topk, kW5lMaxTopk);
  CHECK_LE(E, kW5lMaxLocalExp);
  CHECK_EQ(K % 128, 0);
  CHECK_EQ(I % 128, 0);
  CHECK_EQ(H, K);
  torch::DeviceGuard guard(xc.device());
  auto stream = current_musa_stream(xc.device());
  auto& sc = get_w5l_int4_scratch(xc.device(), K, I);

  w5l_w4a8_build_active_kernel<<<1, 32, 0, stream>>>(
      ic.data_ptr<int64_t>(),
      rwc.data_ptr<float>(),
      sc.act_exp.data_ptr<int32_t>(),
      sc.act_off.data_ptr<int32_t>(),
      sc.act_cnt.data_ptr<int32_t>(),
      sc.num_act.data_ptr<int32_t>(),
      sc.total_slots.data_ptr<int32_t>(),
      sc.slot_tok.data_ptr<int32_t>(),
      sc.slot_exp.data_ptr<int32_t>(),
      sc.tok_cnt.data_ptr<int32_t>(),
      sc.tok_slots.data_ptr<int32_t>(),
      sc.tok_w.data_ptr<float>(),
      static_cast<int32_t>(M),
      static_cast<int32_t>(topk),
      static_cast<int32_t>(first_expert),
      static_cast<int32_t>(E));
  check_musa_kernel_launch("w5l_w4a8_build_active");

  static const bool do_qdq =
      util::get_bool_env("XLLM_DSV41_W4A8_FAST_INT4_QDQ", true);
  const float in_s = static_cast<float>(gate_up_input_scale);
  const float inv_in_s = (in_s > 0.0f) ? (1.0f / in_s) : 0.0f;
  const float dn_s = static_cast<float>(down_input_scale);
  const float inv_dn_s = (dn_s > 0.0f) ? (1.0f / dn_s) : 0.0f;

  const int64_t x_numel = M * K;
  const uint32_t prep_blocks = static_cast<uint32_t>((x_numel + 255) / 256);
  if (do_qdq && in_s > 0.0f) {
    w5l_w4a8_prep_xh_kernel<true><<<prep_blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(xc.data_ptr<c10::BFloat16>()),
        reinterpret_cast<__half*>(sc.xh.data_ptr()),
        x_numel, in_s, inv_in_s);
  } else {
    w5l_w4a8_prep_xh_kernel<false><<<prep_blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(xc.data_ptr<c10::BFloat16>()),
        reinterpret_cast<__half*>(sc.xh.data_ptr()),
        x_numel, in_s, inv_in_s);
  }
  check_musa_kernel_launch("w5l_w4a8_prep_xh");

  const uint32_t max_act = static_cast<uint32_t>(std::min<int64_t>(E, M * topk));
  const dim3 gu_grid(static_cast<uint32_t>(I / 4), max_act);
  const size_t gu_smem = static_cast<size_t>(3 * K) * sizeof(__half);
  if (do_qdq && dn_s > 0.0f) {
    w5o_w4a8_gu_batch3_kernel<true><<<gu_grid, 256, gu_smem, stream>>>(
        reinterpret_cast<const __half*>(sc.xh.data_ptr()),
        gate_up.data_ptr<int8_t>(),
        reinterpret_cast<const uint16_t*>(gate_up_scale.data_ptr<c10::BFloat16>()),
        sc.act_exp.data_ptr<int32_t>(),
        sc.act_off.data_ptr<int32_t>(),
        sc.act_cnt.data_ptr<int32_t>(),
        sc.num_act.data_ptr<int32_t>(),
        sc.slot_tok.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(sc.mid_h.data_ptr()),
        static_cast<int32_t>(I),
        static_cast<int32_t>(K),
        dn_s, inv_dn_s,
        static_cast<float>(limit));
  } else {
    w5o_w4a8_gu_batch3_kernel<false><<<gu_grid, 256, gu_smem, stream>>>(
        reinterpret_cast<const __half*>(sc.xh.data_ptr()),
        gate_up.data_ptr<int8_t>(),
        reinterpret_cast<const uint16_t*>(gate_up_scale.data_ptr<c10::BFloat16>()),
        sc.act_exp.data_ptr<int32_t>(),
        sc.act_off.data_ptr<int32_t>(),
        sc.act_cnt.data_ptr<int32_t>(),
        sc.num_act.data_ptr<int32_t>(),
        sc.slot_tok.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(sc.mid_h.data_ptr()),
        static_cast<int32_t>(I),
        static_cast<int32_t>(K),
        dn_s, inv_dn_s,
        static_cast<float>(limit));
  }
  check_musa_kernel_launch("w5o_w4a8_gu_batch3");

  const dim3 dn_grid(static_cast<uint32_t>(H / 32), max_act);
  const size_t dn_smem = static_cast<size_t>(4 * I) * sizeof(__half);
  w5o_w4a8_dn_batch4_kernel<<<dn_grid, 256, dn_smem, stream>>>(
      reinterpret_cast<const __half*>(sc.mid_h.data_ptr()),
      down.data_ptr<int8_t>(),
      reinterpret_cast<const uint16_t*>(down_scale.data_ptr<c10::BFloat16>()),
      sc.act_exp.data_ptr<int32_t>(),
      sc.act_off.data_ptr<int32_t>(),
      sc.act_cnt.data_ptr<int32_t>(),
      sc.num_act.data_ptr<int32_t>(),
      sc.slot_out.data_ptr<float>(),
      static_cast<int32_t>(H),
      static_cast<int32_t>(I));
  check_musa_kernel_launch("w5o_w4a8_dn_batch4");

  const dim3 cb_grid(static_cast<uint32_t>((H + 255) / 256), static_cast<uint32_t>(M));
  if (output_bf16) {
    torch::Tensor out = torch::empty({M, H}, xc.options().dtype(torch::kBFloat16));
    w5l_w4a8_combine_kernel<c10::BFloat16><<<cb_grid, 256, 0, stream>>>(
        sc.slot_out.data_ptr<float>(),
        sc.tok_cnt.data_ptr<int32_t>(),
        sc.tok_slots.data_ptr<int32_t>(),
        sc.tok_w.data_ptr<float>(),
        out.data_ptr<c10::BFloat16>(),
        static_cast<int32_t>(M),
        static_cast<int32_t>(H),
        static_cast<int32_t>(topk));
    check_musa_kernel_launch("w5l_w4a8_combine_bf16");
    return out;
  }
  torch::Tensor out = torch::empty({M, H}, xc.options().dtype(torch::kFloat32));
  w5l_w4a8_combine_kernel<float><<<cb_grid, 256, 0, stream>>>(
      sc.slot_out.data_ptr<float>(),
      sc.tok_cnt.data_ptr<int32_t>(),
      sc.tok_slots.data_ptr<int32_t>(),
      sc.tok_w.data_ptr<float>(),
      out.data_ptr<float>(),
      static_cast<int32_t>(M),
      static_cast<int32_t>(H),
      static_cast<int32_t>(topk));
  check_musa_kernel_launch("w5l_w4a8_combine_fp32");
  return out;
}

// ============================================================================
// Wave 8B v2: Coalesced 128B-Cacheline SMEM MP31 BF16-WMMA Zero-Sub INT4 MoE!
// - 32 threads x uint32_t = 128B coalesced HBM read (2 K-groups = 256 INT4s/row!)
// - Zero-bank-conflict sm_w[Warps][16][36] (stride 36: unique banks on BOTH R & W!)
// - TileM=8, streaming 1 uint4 A at a time -> ~44-52 regs/thread (4x occupancy!)
// - Persistent 480-CTA L2-pinned grid (all tiles of same expert run together!)
// ============================================================================
namespace {

constexpr int32_t kW8MaxM = 128;
constexpr int32_t kW8MaxLocalExp = 64;
constexpr int32_t kW8MaxTopk = 8;
constexpr int32_t kW8MaxRoutes = kW8MaxM * kW8MaxTopk;  // 1024
constexpr int32_t kW8MaxTiles = 192;                    // >= 64 + 1024/8 = 192

struct W8WmmaInt4Scratch {
  torch::Tensor tile_exp;   // [kW8MaxTiles] i32
  torch::Tensor tile_off;   // [kW8MaxTiles] i32
  torch::Tensor tile_cnt;   // [kW8MaxTiles] i32
  torch::Tensor num_tiles;  // [1] i32
  torch::Tensor slot_tok;   // [kW8MaxRoutes] i32
  torch::Tensor tok_cnt;    // [kW8MaxM] i32
  torch::Tensor tok_slots;  // [kW8MaxRoutes] i32
  torch::Tensor tok_w;      // [kW8MaxRoutes] f32
  torch::Tensor x_bf16;     // [kW8MaxM * K] bf16
  torch::Tensor sum_x;      // [kW8MaxM * (K/128)] f32
  torch::Tensor mid_bf16;   // [kW8MaxRoutes * I] bf16
  torch::Tensor sum_mid;    // [kW8MaxRoutes * (I/128)] f32
  torch::Tensor slot_out;   // [kW8MaxRoutes * K] bf16
  int64_t cap_k = 0;
  int64_t cap_i = 0;
};

W8WmmaInt4Scratch& get_w8_wmma_int4_scratch(const torch::Device& dev,
                                            int64_t K,
                                            int64_t I) {
  static std::mutex mu;
  static std::unordered_map<int, std::unique_ptr<W8WmmaInt4Scratch>> map;
  std::lock_guard<std::mutex> lk(mu);
  auto& ptr = map[dev.index()];
  if (!ptr) ptr = std::make_unique<W8WmmaInt4Scratch>();
  auto& s = *ptr;
  if (s.cap_k < K || s.cap_i < I || !s.tile_exp.defined()) {
    const int64_t ck = std::max<int64_t>(K, s.cap_k);
    const int64_t ci = std::max<int64_t>(I, s.cap_i);
    auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(dev);
    s.tile_exp = torch::empty({kW8MaxTiles}, i32);
    s.tile_off = torch::empty({kW8MaxTiles}, i32);
    s.tile_cnt = torch::empty({kW8MaxTiles}, i32);
    s.num_tiles = torch::empty({1}, i32);
    s.slot_tok = torch::empty({kW8MaxRoutes}, i32);
    s.tok_cnt = torch::empty({kW8MaxM}, i32);
    s.tok_slots = torch::empty({kW8MaxRoutes}, i32);
    s.tok_w = torch::empty({kW8MaxRoutes}, f32);
    s.x_bf16 = torch::empty({static_cast<int64_t>(kW8MaxM) * ck}, bf16);
    s.sum_x = torch::empty({static_cast<int64_t>(kW8MaxM) * (ck / 128)}, f32);
    s.mid_bf16 = torch::empty({static_cast<int64_t>(kW8MaxRoutes) * ci}, bf16);
    s.sum_mid = torch::empty({static_cast<int64_t>(kW8MaxRoutes) * (ci / 128)}, f32);
    s.slot_out = torch::empty({static_cast<int64_t>(kW8MaxRoutes) * ck}, bf16);
    s.cap_k = ck;
    s.cap_i = ci;
  }
  return s;
}

__device__ __forceinline__ void w8_mma_bf16_m8n16k16(int32_t* acc,
                                                     const int32_t* a,
                                                     const int32_t* b) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
  __musa_wmma_m8n16k16_mma(acc, a, b, acc, 0, 0, 0, 0, 0, 1, 3);
#endif
}

__device__ __forceinline__ void w8_i4_word_mma2_m1(int32_t* acc,
                                                   uint4 va,
                                                   uint32_t w0,
                                                   uint32_t w1) {
  w0 ^= 0x88888888u;
  w1 ^= 0x88888888u;
  const int32_t b0[4] = {
      static_cast<int32_t>(0x43004300u | (w0 & 0x000Fu) | ((w0 & 0x00F0u) << 12)),
      static_cast<int32_t>(0x43004300u | ((w0 >> 8) & 0x000Fu) | (((w0 >> 8) & 0x00F0u) << 12)),
      static_cast<int32_t>(0x43004300u | (w1 & 0x000Fu) | ((w1 & 0x00F0u) << 12)),
      static_cast<int32_t>(0x43004300u | ((w1 >> 8) & 0x000Fu) | (((w1 >> 8) & 0x00F0u) << 12)),
  };
  const int32_t a0[2] = {static_cast<int32_t>(va.x), static_cast<int32_t>(va.y)};
  w8_mma_bf16_m8n16k16(acc, a0, b0);

  const int32_t b1[4] = {
      static_cast<int32_t>(0x43004300u | ((w0 >> 16) & 0x000Fu) | (((w0 >> 16) & 0x00F0u) << 12)),
      static_cast<int32_t>(0x43004300u | ((w0 >> 24) & 0x000Fu) | (((w0 >> 24) & 0x00F0u) << 12)),
      static_cast<int32_t>(0x43004300u | ((w1 >> 16) & 0x000Fu) | (((w1 >> 16) & 0x00F0u) << 12)),
      static_cast<int32_t>(0x43004300u | ((w1 >> 24) & 0x000Fu) | (((w1 >> 24) & 0x00F0u) << 12)),
  };
  const int32_t a1[2] = {static_cast<int32_t>(va.z), static_cast<int32_t>(va.w)};
  w8_mma_bf16_m8n16k16(acc, a1, b1);
}

__global__ void w8_wmma_build_tiles_kernel(
    const int64_t* __restrict__ ids,
    const float* __restrict__ route_weights,
    int32_t* __restrict__ tile_exp,
    int32_t* __restrict__ tile_off,
    int32_t* __restrict__ tile_cnt,
    int32_t* __restrict__ num_tiles_out,
    int32_t* __restrict__ slot_tok,
    int32_t* __restrict__ tok_cnt,
    int32_t* __restrict__ tok_slots,
    float* __restrict__ tok_w,
    int32_t M,
    int32_t topk,
    int32_t first_expert,
    int32_t local_experts) {
  __shared__ int32_t s_cnt[kW8MaxLocalExp];
  __shared__ int32_t s_cur[kW8MaxLocalExp];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  for (int32_t e = tid; e < local_experts; e += 32) {
    s_cnt[e] = 0;
  }
  __syncthreads();
  const int32_t total_routes = M * topk;
  for (int32_t r = tid; r < total_routes; r += 32) {
    const int64_t le = ids[r] - first_expert;
    if (le >= 0 && le < local_experts) {
      atomicAdd(&s_cnt[le], 1);
    }
  }
  __syncthreads();
  if (tid != 0) return;

  int32_t n_tiles = 0;
  int32_t total_slots = 0;
  for (int32_t e = 0; e < local_experts; ++e) {
    const int32_t cnt = s_cnt[e];
    if (cnt > 0) {
      s_cur[e] = total_slots;
      for (int32_t s = 0; s < cnt; s += 8) {
        tile_exp[n_tiles] = e;
        tile_off[n_tiles] = total_slots + s;
        tile_cnt[n_tiles] = (cnt - s < 8) ? (cnt - s) : 8;
        n_tiles++;
      }
      total_slots += cnt;
    } else {
      s_cur[e] = -1;
    }
  }
  num_tiles_out[0] = n_tiles;

  for (int32_t t = 0; t < M; ++t) {
    int32_t c = 0;
    for (int32_t k = 0; k < topk; ++k) {
      const int32_t r = t * topk + k;
      const int64_t le = ids[r] - first_expert;
      if (le >= 0 && le < local_experts) {
        const int32_t slot = s_cur[le]++;
        slot_tok[slot] = t;
        tok_slots[t * topk + c] = slot;
        tok_w[t * topk + c] = route_weights[r];
        c++;
      }
    }
    tok_cnt[t] = c;
  }
}

template <bool DoQdq>
__global__ void __launch_bounds__(128) w8_wmma_prep_x_sum_kernel(
    const uint16_t* __restrict__ input,
    __mt_bfloat16* __restrict__ x_bf16,
    float* __restrict__ sum_x,
    int32_t K,
    float in_scale,
    float inv_in_scale) {
  const int32_t g = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t idx = static_cast<int64_t>(t) * K + static_cast<int64_t>(g) * 128 + tid;
  float v = w5l_w4_bf16_to_f32(input[idx]);
  if constexpr (DoQdq) {
    v = w5l_qdq_fp8_static(v, in_scale, inv_in_scale);
    const __mt_bfloat16 b = __float2bfloat16_rn(v);
    x_bf16[idx] = b;
    v = __bfloat162float(b);
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  __shared__ float s_w[4];
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  if (lane == 0) s_w[warp] = v;
  __syncthreads();
  if (tid == 0) {
    sum_x[static_cast<int64_t>(t) * (K >> 7) + g] =
        s_w[0] + s_w[1] + s_w[2] + s_w[3];
  }
}

// Wave 8B v2: Coalesced 128B SMEM Gate+Up+SwiGLU (persistent L2-pinned grid, <=52 regs/thread!)
template <int Warps, bool DoDownQdq>
__global__ void __launch_bounds__(Warps * 32, 3) w8_wmma_gu_swiglu_v2_kernel(
    const __mt_bfloat16* __restrict__ X_bf16,
    const float* __restrict__ sum_x,
    const int8_t* __restrict__ GU,
    const uint16_t* __restrict__ GS,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_off,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ num_tiles,
    const int32_t* __restrict__ slot_tok,
    __mt_bfloat16* __restrict__ mid_bf16,
    int32_t I,
    int32_t K,
    float down_scale,
    float inv_down_scale,
    float limit) {
  const int32_t nt = num_tiles[0];
  if (nt <= 0) return;

  __shared__ uint32_t sm_w[Warps][16][36];  // 9216B for Warps=4 (reused as partials!)
  __shared__ int32_t s_tok[8];

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t frag_row = lane >> 2;  // 0..7
  const int32_t quad = lane & 3;       // 0..3
  const int32_t acc_row = lane >> 3;   // 0..3
  const int32_t acc_col = lane & 7;    // 0..7

  const int32_t n_col_blks = I >> 4;
  const int32_t total_work = nt * n_col_blks;
  const int32_t k_grp = K >> 7;
  const int32_t k_dg = K >> 8;     // double-groups (256 INT4s = 128B per row)
  const int32_t k_u32 = K >> 3;    // uint32_t per INT4 row (= 32 * k_dg)
  const uint32_t* gu_u32 = reinterpret_cast<const uint32_t*>(GU);
  const uint4 z4 = make_uint4(0, 0, 0, 0);

  for (int32_t work = static_cast<int32_t>(blockIdx.x); work < total_work;
       work += static_cast<int32_t>(gridDim.x)) {
    const int32_t col_blk = work / nt;
    const int32_t tile = work - col_blk * nt;
    const int32_t col_base = col_blk << 4;
    const int32_t e = tile_exp[tile];
    const int32_t s_off = tile_off[tile];
    const int32_t bc = tile_cnt[tile];

    if (threadIdx.x < 8) {
      s_tok[threadIdx.x] =
          (static_cast<int32_t>(threadIdx.x) < bc) ? slot_tok[s_off + threadIdx.x] : -1;
    }
    __syncthreads();

    const bool a_valid = (frag_row < bc);
    const uint4* a_u4 = a_valid
        ? reinterpret_cast<const uint4*>(X_bf16 + static_cast<int64_t>(s_tok[frag_row]) * K)
        : nullptr;
    const float* sx0_ptr = (acc_row < bc)
        ? (sum_x + static_cast<int64_t>(s_tok[acc_row]) * k_grp) : nullptr;
    const float* sx4_ptr = ((acc_row + 4) < bc)
        ? (sum_x + static_cast<int64_t>(s_tok[acc_row + 4]) * k_grp) : nullptr;

    const int64_t exp_gu = static_cast<int64_t>(e) * (2 * I);
    float tot_g[4] = {0.f, 0.f, 0.f, 0.f};
    float tot_u[4] = {0.f, 0.f, 0.f, 0.f};

    for (int32_t dg = warp; dg < k_dg; dg += Warps) {
      const int32_t g0 = dg << 1;
      const int32_t g1 = g0 + 1;
      const float b0_g0 = sx0_ptr ? (136.0f * __ldg(sx0_ptr + g0)) : 0.0f;
      const float b4_g0 = sx4_ptr ? (136.0f * __ldg(sx4_ptr + g0)) : 0.0f;
      const float b0_g1 = sx0_ptr ? (136.0f * __ldg(sx0_ptr + g1)) : 0.0f;
      const float b4_g1 = sx4_ptr ? (136.0f * __ldg(sx4_ptr + g1)) : 0.0f;

      // Pass 0 = Gate (row_off = col_base), Pass 1 = Up (row_off = I + col_base)
      for (int pass = 0; pass < 2; ++pass) {
        const int64_t rbase = exp_gu + (pass ? I : 0) + col_base;
        const uint32_t* wp = gu_u32 + rbase * k_u32 + (dg << 5) + lane;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
          sm_w[warp][r][lane] = __ldg(wp + static_cast<int64_t>(r) * k_u32);
        }
        // Group g0 (cols 0..15 of sm_w[warp])
        {
          int32_t acc[4] = {0, 0, 0, 0};
#pragma unroll
          for (int sub = 0; sub < 4; ++sub) {
            const int32_t c_idx = (sub << 2) + quad;
            const uint4 va = a_valid ? __ldg(a_u4 + (g0 << 4) + c_idx) : z4;
            w8_i4_word_mma2_m1(acc, va, sm_w[warp][frag_row][c_idx],
                               sm_w[warp][frag_row + 8][c_idx]);
          }
          const float s0 = w5l_w4_bf16_to_f32(__ldg(GS + (rbase + acc_col) * k_grp + g0));
          const float s1 = w5l_w4_bf16_to_f32(__ldg(GS + (rbase + acc_col + 8) * k_grp + g0));
          float* dst = pass ? tot_u : tot_g;
          dst[0] = fmaf(s0, __int_as_float(acc[0]) - b0_g0, dst[0]);
          dst[1] = fmaf(s1, __int_as_float(acc[1]) - b0_g0, dst[1]);
          dst[2] = fmaf(s0, __int_as_float(acc[2]) - b4_g0, dst[2]);
          dst[3] = fmaf(s1, __int_as_float(acc[3]) - b4_g0, dst[3]);
        }
        // Group g1 (cols 16..31 of sm_w[warp])
        {
          int32_t acc[4] = {0, 0, 0, 0};
#pragma unroll
          for (int sub = 0; sub < 4; ++sub) {
            const int32_t c_idx = (sub << 2) + quad;
            const uint4 va = a_valid ? __ldg(a_u4 + (g1 << 4) + c_idx) : z4;
            w8_i4_word_mma2_m1(acc, va, sm_w[warp][frag_row][16 + c_idx],
                               sm_w[warp][frag_row + 8][16 + c_idx]);
          }
          const float s0 = w5l_w4_bf16_to_f32(__ldg(GS + (rbase + acc_col) * k_grp + g1));
          const float s1 = w5l_w4_bf16_to_f32(__ldg(GS + (rbase + acc_col + 8) * k_grp + g1));
          float* dst = pass ? tot_u : tot_g;
          dst[0] = fmaf(s0, __int_as_float(acc[0]) - b0_g1, dst[0]);
          dst[1] = fmaf(s1, __int_as_float(acc[1]) - b0_g1, dst[1]);
          dst[2] = fmaf(s0, __int_as_float(acc[2]) - b4_g1, dst[2]);
          dst[3] = fmaf(s1, __int_as_float(acc[3]) - b4_g1, dst[3]);
        }
      }
    }

    __syncthreads();
    float* p_buf = reinterpret_cast<float*>(&sm_w[0][0][0]);
    // Layout: [warp][2][4][32] = warp*256 + gu*128 + i*32 + lane
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      p_buf[warp * 256 + 0 * 128 + i * 32 + lane] = tot_g[i];
      p_buf[warp * 256 + 1 * 128 + i * 32 + lane] = tot_u[i];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int32_t local_row = acc_row + (i >= 2 ? 4 : 0);
        if (local_row < bc) {
          float gv = p_buf[0 * 256 + 0 * 128 + i * 32 + lane];
          float uv = p_buf[0 * 256 + 1 * 128 + i * 32 + lane];
#pragma unroll
          for (int w = 1; w < Warps; ++w) {
            gv += p_buf[w * 256 + 0 * 128 + i * 32 + lane];
            uv += p_buf[w * 256 + 1 * 128 + i * 32 + lane];
          }
          const float gc = fminf(gv, limit);
          const float uc = fminf(limit, fmaxf(-limit, uv));
          float act = (gc / (1.0f + __expf(-gc))) * uc;
          if constexpr (DoDownQdq) {
            act = w5l_qdq_fp8_static(act, down_scale, inv_down_scale);
          }
          const int32_t col = col_base + acc_col + ((i & 1) ? 8 : 0);
          mid_bf16[static_cast<int64_t>(s_off + local_row) * I + col] =
              __float2bfloat16_rn(act);
        }
      }
    }
    if (work + static_cast<int32_t>(gridDim.x) < total_work) __syncthreads();
  }
}

// Persistent deterministic group-128 sum over mid_bf16 (zero empty CTA waste!)
__global__ void __launch_bounds__(128) w8_wmma_sum_mid_v2_kernel(
    const __mt_bfloat16* __restrict__ mid_bf16,
    const int32_t* __restrict__ tile_off,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ num_tiles,
    float* __restrict__ sum_mid,
    int32_t I) {
  const int32_t nt = num_tiles[0];
  if (nt <= 0) return;
  const int32_t i_grp = I >> 7;
  const int32_t total_work = nt * i_grp;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  __shared__ float s_w[4];

  for (int32_t work = static_cast<int32_t>(blockIdx.x); work < total_work;
       work += static_cast<int32_t>(gridDim.x)) {
    const int32_t g = work / nt;
    const int32_t tile = work - g * nt;
    const int32_t s_off = tile_off[tile];
    const int32_t bc = tile_cnt[tile];
    for (int32_t s = 0; s < bc; ++s) {
      const int32_t slot = s_off + s;
      float v = __bfloat162float(
          mid_bf16[static_cast<int64_t>(slot) * I + static_cast<int64_t>(g) * 128 + tid]);
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
      }
      if (lane == 0) s_w[warp] = v;
      __syncthreads();
      if (tid == 0) {
        sum_mid[static_cast<int64_t>(slot) * i_grp + g] =
            s_w[0] + s_w[1] + s_w[2] + s_w[3];
      }
      __syncthreads();
    }
  }
}

// Wave 8B v2: Coalesced 128B SMEM Down (TileN=16, TileM=8, Warps=3 -> exact 3 double-groups/warp for I=2304!)
template <int Warps>
__global__ void __launch_bounds__(Warps * 32, 4) w8_wmma_down_v2_kernel(
    const __mt_bfloat16* __restrict__ mid_bf16,
    const float* __restrict__ sum_mid,
    const int8_t* __restrict__ DN,
    const uint16_t* __restrict__ DS,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_off,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ num_tiles,
    __mt_bfloat16* __restrict__ slot_out,
    int32_t H,
    int32_t I) {
  const int32_t nt = num_tiles[0];
  if (nt <= 0) return;

  __shared__ uint32_t sm_w[Warps][16][36];  // 6912B for Warps=3!

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t frag_row = lane >> 2;
  const int32_t quad = lane & 3;
  const int32_t acc_row = lane >> 3;
  const int32_t acc_col = lane & 7;

  const int32_t n_col_blks = H >> 4;
  const int32_t total_work = nt * n_col_blks;
  const int32_t i_grp = I >> 7;
  const int32_t i_dg = I >> 8;
  const int32_t i_u32 = I >> 3;
  const uint32_t* dn_u32 = reinterpret_cast<const uint32_t*>(DN);
  const uint4 z4 = make_uint4(0, 0, 0, 0);

  for (int32_t work = static_cast<int32_t>(blockIdx.x); work < total_work;
       work += static_cast<int32_t>(gridDim.x)) {
    const int32_t col_blk = work / nt;
    const int32_t tile = work - col_blk * nt;
    const int32_t col_base = col_blk << 4;
    const int32_t e = tile_exp[tile];
    const int32_t s_off = tile_off[tile];
    const int32_t bc = tile_cnt[tile];

    const bool a_valid = (frag_row < bc);
    const uint4* a_u4 = a_valid
        ? reinterpret_cast<const uint4*>(mid_bf16 + static_cast<int64_t>(s_off + frag_row) * I)
        : nullptr;
    const float* sm0_ptr = (acc_row < bc)
        ? (sum_mid + static_cast<int64_t>(s_off + acc_row) * i_grp) : nullptr;
    const float* sm4_ptr = ((acc_row + 4) < bc)
        ? (sum_mid + static_cast<int64_t>(s_off + acc_row + 4) * i_grp) : nullptr;

    const int64_t rbase = static_cast<int64_t>(e) * H + col_base;
    float tot[4] = {0.f, 0.f, 0.f, 0.f};

    for (int32_t dg = warp; dg < i_dg; dg += Warps) {
      const int32_t g0 = dg << 1;
      const int32_t g1 = g0 + 1;
      const uint32_t* wp = dn_u32 + rbase * i_u32 + (dg << 5) + lane;
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        sm_w[warp][r][lane] = __ldg(wp + static_cast<int64_t>(r) * i_u32);
      }
      // Group g0
      {
        int32_t acc[4] = {0, 0, 0, 0};
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          const int32_t c_idx = (sub << 2) + quad;
          const uint4 va = a_valid ? __ldg(a_u4 + (g0 << 4) + c_idx) : z4;
          w8_i4_word_mma2_m1(acc, va, sm_w[warp][frag_row][c_idx],
                             sm_w[warp][frag_row + 8][c_idx]);
        }
        const float b0 = sm0_ptr ? (136.0f * __ldg(sm0_ptr + g0)) : 0.0f;
        const float b4 = sm4_ptr ? (136.0f * __ldg(sm4_ptr + g0)) : 0.0f;
        const float s0 = w5l_w4_bf16_to_f32(__ldg(DS + (rbase + acc_col) * i_grp + g0));
        const float s1 = w5l_w4_bf16_to_f32(__ldg(DS + (rbase + acc_col + 8) * i_grp + g0));
        tot[0] = fmaf(s0, __int_as_float(acc[0]) - b0, tot[0]);
        tot[1] = fmaf(s1, __int_as_float(acc[1]) - b0, tot[1]);
        tot[2] = fmaf(s0, __int_as_float(acc[2]) - b4, tot[2]);
        tot[3] = fmaf(s1, __int_as_float(acc[3]) - b4, tot[3]);
      }
      // Group g1
      {
        int32_t acc[4] = {0, 0, 0, 0};
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          const int32_t c_idx = (sub << 2) + quad;
          const uint4 va = a_valid ? __ldg(a_u4 + (g1 << 4) + c_idx) : z4;
          w8_i4_word_mma2_m1(acc, va, sm_w[warp][frag_row][16 + c_idx],
                             sm_w[warp][frag_row + 8][16 + c_idx]);
        }
        const float b0 = sm0_ptr ? (136.0f * __ldg(sm0_ptr + g1)) : 0.0f;
        const float b4 = sm4_ptr ? (136.0f * __ldg(sm4_ptr + g1)) : 0.0f;
        const float s0 = w5l_w4_bf16_to_f32(__ldg(DS + (rbase + acc_col) * i_grp + g1));
        const float s1 = w5l_w4_bf16_to_f32(__ldg(DS + (rbase + acc_col + 8) * i_grp + g1));
        tot[0] = fmaf(s0, __int_as_float(acc[0]) - b0, tot[0]);
        tot[1] = fmaf(s1, __int_as_float(acc[1]) - b0, tot[1]);
        tot[2] = fmaf(s0, __int_as_float(acc[2]) - b4, tot[2]);
        tot[3] = fmaf(s1, __int_as_float(acc[3]) - b4, tot[3]);
      }
    }

    __syncthreads();
    float* p_buf = reinterpret_cast<float*>(&sm_w[0][0][0]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      p_buf[warp * 128 + i * 32 + lane] = tot[i];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int32_t local_row = acc_row + (i >= 2 ? 4 : 0);
        if (local_row < bc) {
          float v = p_buf[0 * 128 + i * 32 + lane];
#pragma unroll
          for (int w = 1; w < Warps; ++w) {
            v += p_buf[w * 128 + i * 32 + lane];
          }
          const int32_t col = col_base + acc_col + ((i & 1) ? 8 : 0);
          slot_out[static_cast<int64_t>(s_off + local_row) * H + col] =
              __float2bfloat16_rn(v);
        }
      }
    }
    if (work + static_cast<int32_t>(gridDim.x) < total_work) __syncthreads();
  }
}

template <bool OutputBf16>
__global__ void __launch_bounds__(128) w8_wmma_combine_vec8_kernel(
    const __mt_bfloat16* __restrict__ slot_out,
    const int32_t* __restrict__ tok_cnt,
    const int32_t* __restrict__ tok_slots,
    const float* __restrict__ tok_w,
    void* __restrict__ out_ptr,
    int32_t H,
    int32_t topk) {
  const int32_t vec_h = H >> 3;
  const int32_t vc = static_cast<int32_t>(blockIdx.x) * 128 + static_cast<int32_t>(threadIdx.x);
  if (vc >= vec_h) return;
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  const int32_t c = tok_cnt[t];
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const uint4* src_u4 = reinterpret_cast<const uint4*>(slot_out);
  for (int32_t k = 0; k < c; ++k) {
    const int32_t slot = tok_slots[t * topk + k];
    const float w = tok_w[t * topk + k];
    const uint4 raw = __ldg(src_u4 + static_cast<int64_t>(slot) * vec_h + vc);
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[i] = fmaf(w5l_w4_bf16_to_f32(bp[i]), w, acc[i]);
    }
  }
  if constexpr (OutputBf16) {
    uint4 out_u4;
    __mt_bfloat16* dst_b = reinterpret_cast<__mt_bfloat16*>(&out_u4);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      dst_b[i] = __float2bfloat16_rn(acc[i]);
    }
    reinterpret_cast<uint4*>(out_ptr)[static_cast<int64_t>(t) * vec_h + vc] = out_u4;
  } else {
    float* dst_f = reinterpret_cast<float*>(out_ptr) + static_cast<int64_t>(t) * H + (vc << 3);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      dst_f[i] = acc[i];
    }
  }
}

}  // namespace

torch::Tensor deepseek_v41_w4a8_decode_wmma_int4(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& route_weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_up_scale,
    const torch::Tensor& down,
    const torch::Tensor& down_scale,
    int64_t first_expert,
    double gate_up_input_scale,
    double down_input_scale,
    double limit,
    bool output_bf16) {
  const torch::Tensor xc = input.contiguous();
  const torch::Tensor ic = ids.contiguous();
  const torch::Tensor rwc = route_weights.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t topk = ic.size(1);
  const int64_t E = gate_up.size(0);
  const int64_t I = gate_up.size(1) / 2;
  const int64_t H = down.size(1);
  CHECK_LE(M, kW8MaxM);
  CHECK_LE(topk, kW8MaxTopk);
  CHECK_LE(E, kW8MaxLocalExp);
  CHECK_EQ(K % 256, 0);
  CHECK_EQ(I % 256, 0);
  CHECK_EQ(H % 16, 0);
  CHECK_EQ(H, K);
  torch::DeviceGuard guard(xc.device());
  auto stream = current_musa_stream(xc.device());
  auto& sc = get_w8_wmma_int4_scratch(xc.device(), K, I);

  w8_wmma_build_tiles_kernel<<<1, 32, 0, stream>>>(
      ic.data_ptr<int64_t>(),
      rwc.data_ptr<float>(),
      sc.tile_exp.data_ptr<int32_t>(),
      sc.tile_off.data_ptr<int32_t>(),
      sc.tile_cnt.data_ptr<int32_t>(),
      sc.num_tiles.data_ptr<int32_t>(),
      sc.slot_tok.data_ptr<int32_t>(),
      sc.tok_cnt.data_ptr<int32_t>(),
      sc.tok_slots.data_ptr<int32_t>(),
      sc.tok_w.data_ptr<float>(),
      static_cast<int32_t>(M),
      static_cast<int32_t>(topk),
      static_cast<int32_t>(first_expert),
      static_cast<int32_t>(E));
  check_musa_kernel_launch("w8_wmma_build_tiles");

  static const bool do_qdq =
      util::get_bool_env("XLLM_DSV41_W8_WMMA_W4A8_QDQ", true);
  static const int64_t gu_ctas =
      util::get_int_env("XLLM_DSV41_W8_WMMA_GU_CTAS", 480);
  static const int64_t dn_ctas =
      util::get_int_env("XLLM_DSV41_W8_WMMA_DN_CTAS", 480);
  const float in_s = static_cast<float>(gate_up_input_scale);
  const float inv_in_s = (in_s > 0.0f) ? (1.0f / in_s) : 0.0f;
  const float dn_s = static_cast<float>(down_input_scale);
  const float inv_dn_s = (dn_s > 0.0f) ? (1.0f / dn_s) : 0.0f;

  const bool use_in_qdq = do_qdq && (in_s > 0.0f);
  const dim3 prep_grid(static_cast<uint32_t>(K / 128), static_cast<uint32_t>(M));
  const __mt_bfloat16* x_for_gu = nullptr;
  if (use_in_qdq) {
    w8_wmma_prep_x_sum_kernel<true><<<prep_grid, 128, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(xc.data_ptr<c10::BFloat16>()),
        reinterpret_cast<__mt_bfloat16*>(sc.x_bf16.data_ptr()),
        sc.sum_x.data_ptr<float>(),
        static_cast<int32_t>(K), in_s, inv_in_s);
    x_for_gu = reinterpret_cast<const __mt_bfloat16*>(sc.x_bf16.data_ptr());
  } else {
    w8_wmma_prep_x_sum_kernel<false><<<prep_grid, 128, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(xc.data_ptr<c10::BFloat16>()),
        reinterpret_cast<__mt_bfloat16*>(sc.x_bf16.data_ptr()),
        sc.sum_x.data_ptr<float>(),
        static_cast<int32_t>(K), in_s, inv_in_s);
    x_for_gu = reinterpret_cast<const __mt_bfloat16*>(xc.data_ptr<c10::BFloat16>());
  }
  check_musa_kernel_launch("w8_wmma_prep_x_sum");

  const int64_t w8_mps = static_cast<int64_t>(get_musa_mp_count(xc.device().index()));
  const bool use_dn_qdq = do_qdq && (dn_s > 0.0f);
  const uint32_t gu_grid = static_cast<uint32_t>(std::max<int64_t>(2 * w8_mps, gu_ctas));
  if (use_dn_qdq) {
    w8_wmma_gu_swiglu_v2_kernel<4, true><<<gu_grid, 128, 0, stream>>>(
        x_for_gu, sc.sum_x.data_ptr<float>(), gate_up.data_ptr<int8_t>(),
        reinterpret_cast<const uint16_t*>(gate_up_scale.data_ptr<c10::BFloat16>()),
        sc.tile_exp.data_ptr<int32_t>(), sc.tile_off.data_ptr<int32_t>(),
        sc.tile_cnt.data_ptr<int32_t>(), sc.num_tiles.data_ptr<int32_t>(),
        sc.slot_tok.data_ptr<int32_t>(),
        reinterpret_cast<__mt_bfloat16*>(sc.mid_bf16.data_ptr()),
        static_cast<int32_t>(I), static_cast<int32_t>(K),
        dn_s, inv_dn_s, static_cast<float>(limit));
  } else {
    w8_wmma_gu_swiglu_v2_kernel<4, false><<<gu_grid, 128, 0, stream>>>(
        x_for_gu, sc.sum_x.data_ptr<float>(), gate_up.data_ptr<int8_t>(),
        reinterpret_cast<const uint16_t*>(gate_up_scale.data_ptr<c10::BFloat16>()),
        sc.tile_exp.data_ptr<int32_t>(), sc.tile_off.data_ptr<int32_t>(),
        sc.tile_cnt.data_ptr<int32_t>(), sc.num_tiles.data_ptr<int32_t>(),
        sc.slot_tok.data_ptr<int32_t>(),
        reinterpret_cast<__mt_bfloat16*>(sc.mid_bf16.data_ptr()),
        static_cast<int32_t>(I), static_cast<int32_t>(K),
        dn_s, inv_dn_s, static_cast<float>(limit));
  }
  check_musa_kernel_launch("w8_wmma_gu_swiglu_v2");

  w8_wmma_sum_mid_v2_kernel<<<static_cast<uint32_t>(4 * w8_mps), 128, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(sc.mid_bf16.data_ptr()),
      sc.tile_off.data_ptr<int32_t>(),
      sc.tile_cnt.data_ptr<int32_t>(),
      sc.num_tiles.data_ptr<int32_t>(),
      sc.sum_mid.data_ptr<float>(),
      static_cast<int32_t>(I));
  check_musa_kernel_launch("w8_wmma_sum_mid_v2");

  const uint32_t dn_grid = static_cast<uint32_t>(std::max<int64_t>(2 * w8_mps, dn_ctas));
  w8_wmma_down_v2_kernel<3><<<dn_grid, 96, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(sc.mid_bf16.data_ptr()),
      sc.sum_mid.data_ptr<float>(),
      down.data_ptr<int8_t>(),
      reinterpret_cast<const uint16_t*>(down_scale.data_ptr<c10::BFloat16>()),
      sc.tile_exp.data_ptr<int32_t>(),
      sc.tile_off.data_ptr<int32_t>(),
      sc.tile_cnt.data_ptr<int32_t>(),
      sc.num_tiles.data_ptr<int32_t>(),
      reinterpret_cast<__mt_bfloat16*>(sc.slot_out.data_ptr()),
      static_cast<int32_t>(H),
      static_cast<int32_t>(I));
  check_musa_kernel_launch("w8_wmma_down_v2");

  const dim3 cb_grid(static_cast<uint32_t>((H / 8 + 127) / 128), static_cast<uint32_t>(M));
  if (output_bf16) {
    torch::Tensor out = torch::empty({M, H}, xc.options().dtype(torch::kBFloat16));
    w8_wmma_combine_vec8_kernel<true><<<cb_grid, 128, 0, stream>>>(
        reinterpret_cast<const __mt_bfloat16*>(sc.slot_out.data_ptr()),
        sc.tok_cnt.data_ptr<int32_t>(),
        sc.tok_slots.data_ptr<int32_t>(),
        sc.tok_w.data_ptr<float>(),
        out.data_ptr(),
        static_cast<int32_t>(H),
        static_cast<int32_t>(topk));
    check_musa_kernel_launch("w8_wmma_combine_bf16");
    return out;
  }
  torch::Tensor out = torch::empty({M, H}, xc.options().dtype(torch::kFloat32));
  w8_wmma_combine_vec8_kernel<false><<<cb_grid, 128, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(sc.slot_out.data_ptr()),
      sc.tok_cnt.data_ptr<int32_t>(),
      sc.tok_slots.data_ptr<int32_t>(),
      sc.tok_w.data_ptr<float>(),
      out.data_ptr(),
      static_cast<int32_t>(H),
      static_cast<int32_t>(topk));
  check_musa_kernel_launch("w8_wmma_combine_fp32");
  return out;
}

}  // namespace xllm::kernel::musa

