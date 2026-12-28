/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/

#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_fp8.h>
#include <musa_runtime.h>
#include <torch/utils.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/kernels/musa/deepseek_v41/w4a8.h"
#include "core/kernels/musa/musa_aot_config.h"
#include "core/kernels/musa/musa_kernel_utils.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "core/util/env_var.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kGroupSize = 128;
constexpr float kFp8Max = 448.0f;

bool py_w9p_blk8_enabled() {
  return is_musa_operator_built(aot::kDsv41W4a8MaskedGuSwigluUri);
}

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta /= 2) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, delta));
  }
  return value;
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
    if (lane == 0 && (static_scale == 0.0f || group == 0)) {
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

// Hardware vectorized static-scale W4A8 quant kernels.
__device__ __forceinline__ uint32_t w5s_cvt_f32x4_e4m3x4(float v0,
                                                         float v1,
                                                         float v2,
                                                         float v3) {
  const float2 p0 = make_float2(fminf(kFp8Max, fmaxf(-kFp8Max, v0)),
                                fminf(kFp8Max, fmaxf(-kFp8Max, v1)));
  const float2 p1 = make_float2(fminf(kFp8Max, fmaxf(-kFp8Max, v2)),
                                fminf(kFp8Max, fmaxf(-kFp8Max, v3)));
  return static_cast<uint32_t>(
             __musa_cvt_float2_to_fp8x2(p0, __MT_SATFINITE, __MT_E4M3)) |
         (static_cast<uint32_t>(
              __musa_cvt_float2_to_fp8x2(p1, __MT_SATFINITE, __MT_E4M3))
          << 16);
}

__global__ void __launch_bounds__(256)
    w5s_dispatch_quant_static_hw_kernel(const c10::BFloat16* __restrict__ input,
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
  const int32_t route = static_cast<int32_t>(blockIdx.x);
  const int64_t local_expert = expert_ids[route] - first_expert;
  if (local_expert < 0 || local_expert >= local_experts) {
    if (threadIdx.x == 0) {
      route_rows[route] = -1;
    }
    return;
  }
  __shared__ int32_t shared_row;
  if (threadIdx.x == 0) {
    const int32_t row = atomicAdd(&counts[local_expert], 1);
    shared_row = row;
    route_rows[route] = row;
    scales[local_expert * capacity + row] = static_scale;
  }
  __syncthreads();
  const int32_t row = shared_row;
  const int32_t token = route / topk;
  const int64_t dst_row = local_expert * capacity + row;
  const float inv_s = 1.0f / static_scale;
  if ((hidden & 7) == 0) {
    const int32_t vec8_cols = hidden >> 3;
    const uint4* src_v = reinterpret_cast<const uint4*>(
        input + static_cast<int64_t>(token) * hidden);
    uint2* dst_v = reinterpret_cast<uint2*>(output + dst_row * hidden);
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec8_cols;
         c += 256) {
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
    uint32_t* dst_v = reinterpret_cast<uint32_t*>(output + dst_row * hidden);
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec4_cols;
         c += 256) {
      const uint2 iv = __ldg(src_v + c);
      const float f0 = __uint_as_float((iv.x & 0xffffu) << 16) * inv_s;
      const float f1 = __uint_as_float(iv.x & 0xffff0000u) * inv_s;
      const float f2 = __uint_as_float((iv.y & 0xffffu) << 16) * inv_s;
      const float f3 = __uint_as_float(iv.y & 0xffff0000u) * inv_s;
      dst_v[c] = w5s_cvt_f32x4_e4m3x4(f0, f1, f2, f3);
    }
  }
}

__global__ void __launch_bounds__(256)
    w5v_dispatch_quant_static_hw_nozero_kernel(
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
  if (b < local_experts) {
    __shared__ int32_t s_cnt[8];
    const int64_t target_exp = static_cast<int64_t>(first_expert + b);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const int32_t n_iters = (total_routes + 255) >> 8;
    int32_t wcnt = 0;
    for (int32_t it = 0; it < n_iters; ++it) {
      const int32_t j = (it << 8) + lane;
      const bool hit = (j < total_routes && expert_ids[j] == target_exp);
      const uint32_t m = __ballot_sync(0xffffffffu, hit);
      if ((lane & 31) == 0) {
        wcnt += __popc(m);
      }
    }
    if ((lane & 31) == 0) {
      s_cnt[lane >> 5] = wcnt;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      counts[b] = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3] + s_cnt[4] +
                  s_cnt[5] + s_cnt[6] + s_cnt[7];
    }
  }
  if (b >= total_routes) {
    return;
  }
  const int64_t exp_id = expert_ids[b];
  const int64_t local_expert = exp_id - first_expert;
  if (local_expert < 0 || local_expert >= local_experts) {
    if (threadIdx.x == 0) {
      route_rows[b] = -1;
    }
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
      const bool hit = (j < b && expert_ids[j] == exp_id);
      const uint32_t m = __ballot_sync(0xffffffffu, hit);
      if ((lane & 31) == 0) {
        wrow += __popc(m);
      }
    }
    if ((lane & 31) == 0) {
      s_row[lane >> 5] = wrow;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int32_t row = s_row[0] + s_row[1] + s_row[2] + s_row[3] + s_row[4] +
                        s_row[5] + s_row[6] + s_row[7];
    shared_row = row;
    route_rows[b] = row;
    scales[local_expert * capacity + row] = static_scale;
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
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec8_cols;
         c += 256) {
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
    uint32_t* dst_v = reinterpret_cast<uint32_t*>(output + dst_row * hidden);
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec4_cols;
         c += 256) {
      const uint2 iv = __ldg(src_v + c);
      const float f0 = __uint_as_float((iv.x & 0xffffu) << 16) * inv_s;
      const float f1 = __uint_as_float(iv.x & 0xffff0000u) * inv_s;
      const float f2 = __uint_as_float((iv.y & 0xffffu) << 16) * inv_s;
      const float f3 = __uint_as_float(iv.y & 0xffff0000u) * inv_s;
      dst_v[c] = w5s_cvt_f32x4_e4m3x4(f0, f1, f2, f3);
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
                                    float static_scale,
                                    bool blk8_interleaved = false) {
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
      const int32_t g_col =
          blk8_interleaved ? (((column >> 3) << 4) | (column & 7)) : column;
      const int32_t u_col =
          blk8_interleaved ? (g_col + 8) : (intermediate + column);
      const float gate =
          fminf(static_cast<float>(gate_up[offset * 2 * intermediate + g_col]),
                limit);
      const float up = fminf(
          limit,
          fmaxf(
              -limit,
              static_cast<float>(gate_up[offset * 2 * intermediate + u_col])));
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

template <typename Out>
__global__ void combine_kernel(const c10::BFloat16* expert_output,
                               const int64_t* expert_ids,
                               const int32_t* route_rows,
                               const float* route_weights,
                               Out* output,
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
    // Weights multiply the completed down projection, not before activation
    // quantization.
    value += static_cast<float>(expert_output[offset]) * route_weights[route];
  }
  output[token * hidden + column] = static_cast<Out>(value);
}

void check_gpu_contiguous(const torch::Tensor& tensor,
                          const torch::Device& device,
                          torch::ScalarType dtype) {
  CHECK(tensor.defined());
  CHECK_EQ(tensor.device(), device);
  CHECK_EQ(tensor.scalar_type(), dtype);
  CHECK(tensor.is_contiguous());
}

}  // namespace

DeepseekV41W4A8Dispatch deepseek_v41_w4a8_dispatch(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    int64_t first_expert,
    int64_t local_experts,
    double static_scale) {
  CHECK(std::isfinite(static_scale) && static_scale >= 0.0);
  CHECK(input.defined() && input.device().type() == torch::kPrivateUse1);
  check_gpu_contiguous(input, input.device(), torch::kBFloat16);
  check_gpu_contiguous(expert_ids, input.device(), torch::kInt64);
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(expert_ids.dim(), 2);
  CHECK_EQ(input.size(0), expert_ids.size(0));
  CHECK_GT(input.size(0), 0);
  CHECK_LE(input.size(0), 512);
  CHECK_GT(input.size(1), 0);
  CHECK_EQ(input.size(1) % kGroupSize, 0);
  CHECK_GT(expert_ids.size(1), 0);
  CHECK_LE(expert_ids.size(1), 32);
  CHECK_GE(first_expert, 0);
  CHECK_GT(local_experts, 0);
  CHECK_LE(first_expert + local_experts, 1024);
  torch::DeviceGuard guard(input.device());
  const int64_t rows_per_expert = input.size(0);
  const bool has_small_tile_builtin =
      is_musa_operator_built(aot::kDsv41W4a8MaskedGemmUri);
  static const bool w8_cap32 =
      util::get_bool_env("XLLM_DSV41_W8_W4A8_CAP32", true);
  static const bool w6t_cap64 =
      util::get_bool_env("XLLM_DSV41_W6T_W4A8_CAP64", true);
  static const bool w7a_cap96 =
      util::get_bool_env("XLLM_DSV41_W7A_W4A8_CAP96", true);
  static const int64_t w7g_cap64_max_m =
      util::get_int_env("XLLM_DSV41_W7G_W4A8_CAP64_MAX_M", 64);
  const bool w4_small_eligible =
      has_small_tile_builtin && static_scale > 0.0 &&
      (local_experts == 48 || local_experts == 96 || local_experts == 192 ||
       local_experts == 16) &&
      (input.size(1) == 5120 || input.size(1) == 2304 ||
       (input.size(1) % 256) == 0);
  const int64_t eff_cap64_lim =
      (local_experts >= 48) ? w7g_cap64_max_m : int64_t{64};
  const bool use_cap32 = w8_cap32 && w4_small_eligible && rows_per_expert <= 32;
  const bool use_cap64 = !use_cap32 && w6t_cap64 && w4_small_eligible &&
                         rows_per_expert <= eff_cap64_lim;
  const bool use_cap96 = w7a_cap96 && w4_small_eligible && !use_cap32 &&
                         !use_cap64 && rows_per_expert > 64 &&
                         rows_per_expert <= 96;
  const int64_t capacity =
      use_cap32
          ? int64_t{32}
          : (use_cap64 ? int64_t{64}
                       : (use_cap96 ? int64_t{96}
                                    : ((rows_per_expert + 127) / 128 * 128)));
  torch::Tensor output =
      torch::empty({local_experts, capacity, input.size(1)},
                   input.options().dtype(torch::kFloat8_e4m3fn));
  torch::Tensor scales =
      torch::empty({local_experts,
                    capacity,
                    static_scale > 0.0 ? 1 : input.size(1) / kGroupSize},
                   input.options().dtype(torch::kFloat32));
  static const bool w5s_hw_fp8 =
      util::get_bool_env("XLLM_DSV41_W5S_HW_FP8_W4A8", true);
  static const bool w5v_zero_free =
      util::get_bool_env("XLLM_DSV41_W5V_ZERO_FREE_DISPATCH", true);
  const bool use_nozero = w5v_zero_free && w5s_hw_fp8 && static_scale > 0.0 &&
                          (input.size(1) % 4) == 0 &&
                          expert_ids.numel() <= 1024 && local_experts <= 192;
  torch::Tensor counts =
      use_nozero
          ? torch::empty({local_experts}, input.options().dtype(torch::kInt32))
          : torch::zeros({local_experts}, input.options().dtype(torch::kInt32));
  torch::Tensor rows =
      torch::empty(expert_ids.sizes(), input.options().dtype(torch::kInt32));
  if (use_nozero) {
    const uint32_t grid_blocks = static_cast<uint32_t>(
        std::max<int64_t>(expert_ids.numel(), local_experts));
    w5v_dispatch_quant_static_hw_nozero_kernel<<<grid_blocks,
                                                 256,
                                                 0,
                                                 current_musa_stream(
                                                     input.device())>>>(
        input.data_ptr<c10::BFloat16>(),
        expert_ids.data_ptr<int64_t>(),
        output.data_ptr<c10::Float8_e4m3fn>(),
        scales.data_ptr<float>(),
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
    w5s_dispatch_quant_static_hw_kernel<<<
        static_cast<uint32_t>(expert_ids.numel()),
        256,
        0,
        current_musa_stream(input.device())>>>(
        input.data_ptr<c10::BFloat16>(),
        expert_ids.data_ptr<int64_t>(),
        output.data_ptr<c10::Float8_e4m3fn>(),
        scales.data_ptr<float>(),
        counts.data_ptr<int32_t>(),
        rows.data_ptr<int32_t>(),
        static_cast<int32_t>(input.size(1)),
        static_cast<int32_t>(expert_ids.size(1)),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(local_experts),
        static_cast<int32_t>(capacity),
        static_cast<float>(static_scale));
  } else {
    dispatch_quant_kernel<<<static_cast<uint32_t>(expert_ids.numel()),
                            256,
                            0,
                            current_musa_stream(input.device())>>>(
        input.data_ptr<c10::BFloat16>(),
        expert_ids.data_ptr<int64_t>(),
        output.data_ptr<c10::Float8_e4m3fn>(),
        scales.data_ptr<float>(),
        counts.data_ptr<int32_t>(),
        rows.data_ptr<int32_t>(),
        static_cast<int32_t>(input.size(1)),
        static_cast<int32_t>(expert_ids.size(1)),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(local_experts),
        static_cast<int32_t>(capacity),
        static_cast<float>(static_scale));
  }
  check_musa_kernel_launch("V4.1 W4A8 group128 dispatch");
  return DeepseekV41W4A8Dispatch{output, scales, counts, rows};
}

std::pair<torch::Tensor, torch::Tensor> deepseek_v41_w4a8_swiglu_quant(
    const torch::Tensor& gate_up,
    const torch::Tensor& counts,
    double limit,
    double static_scale,
    bool valid_prefix) {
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
  const dim3 grid(
      static_cast<uint32_t>(intermediate / kGroupSize),
      static_cast<uint32_t>(valid_prefix ? std::min<int64_t>(row_groups, 1)
                                         : row_groups),
      static_cast<uint32_t>(gate_up.size(0)));
  const bool blk8_interleaved =
      py_w9p_blk8_enabled() && static_scale > 0.0 &&
      (gate_up.size(0) == 48 || gate_up.size(0) == 16);
  if (valid_prefix) {
    swiglu_quant_kernel<true>
        <<<grid, dim3(32, 4), 0, current_musa_stream(gate_up.device())>>>(
            gate_up.data_ptr<c10::BFloat16>(),
            counts.data_ptr<int32_t>(),
            output.data_ptr<c10::Float8_e4m3fn>(),
            scales.data_ptr<float>(),
            static_cast<int32_t>(intermediate),
            static_cast<int32_t>(gate_up.size(1)),
            static_cast<float>(limit),
            static_cast<float>(static_scale),
            blk8_interleaved);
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
            static_cast<float>(static_scale),
            blk8_interleaved);
  }
  check_musa_kernel_launch("V4.1 W4A8 SwiGLU group128 quantization");
  return {output, scales};
}

namespace {

// Wave 5R-4: Vectorized uint4 (8x BF16/thread) weighted combine with shared
// route table for BF16 output.
__global__ void __launch_bounds__(64)
    combine_vec8_bf16_kernel(const c10::BFloat16* __restrict__ expert_output,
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
        s_off[nloc] =
            (exp_idx * static_cast<int64_t>(capacity) + row) * (hidden >> 3);
        s_wt[nloc] = route_weights[route];
        ++nloc;
      }
    }
    s_nloc = nloc;
  }
  __syncthreads();
  const int32_t vec_h = hidden >> 3;
  const int32_t col =
      static_cast<int32_t>(blockIdx.x) * 64 + static_cast<int32_t>(threadIdx.x);
  if (col >= vec_h) {
    return;
  }
  const int32_t nloc = s_nloc;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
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
  for (int32_t i = 0; i < 8; ++i) {
    const c10::BFloat16 bv(acc[i]);
    b[i] = bv.x;
  }
  uint4 ov;
  ov.x = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 16);
  ov.y = static_cast<uint32_t>(b[2]) | (static_cast<uint32_t>(b[3]) << 16);
  ov.z = static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 16);
  ov.w = static_cast<uint32_t>(b[6]) | (static_cast<uint32_t>(b[7]) << 16);
  reinterpret_cast<uint4*>(output + static_cast<int64_t>(token) * hidden)[col] =
      ov;
}

}  // namespace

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
    if ((expert_output.size(2) % 8) == 0 && expert_ids.size(1) <= 16) {
      const dim3 vgrid(
          static_cast<uint32_t>(((expert_output.size(2) >> 3) + 63) / 64),
          static_cast<uint32_t>(expert_ids.size(0)));
      combine_vec8_bf16_kernel<<<vgrid,
                                 64,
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
      check_musa_kernel_launch("V4.1 W5R vec8 weighted combine BF16");
      return output;
    }
    combine_kernel<c10::BFloat16>
        <<<grid, 256, 0, current_musa_stream(expert_output.device())>>>(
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
  combine_kernel<float>
      <<<grid, 256, 0, current_musa_stream(expert_output.device())>>>(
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
__global__ void ragged_route_counts(const int64_t* ids,
                                    int32_t* counts,
                                    int32_t* links,
                                    int32_t routes,
                                    int32_t first,
                                    int32_t experts) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= routes) {
    return;
  }
  const int64_t e = ids[i] - first;
  links[i] = e < 0 || e >= experts ? -1 : atomicAdd(counts + e, 1);
}

__global__ void ragged_offsets(const int32_t* counts,
                               int32_t* offsets,
                               int32_t experts,
                               int32_t alignment) {
  int32_t total = 0;
  for (int32_t e = 0; e < experts; ++e) {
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
  if (index < n) {
    packed[index] = route_value(input[index], scale).x;
  }
}

template <typename Input>
__global__ void ragged_pack_static(const Input* input,
                                   const int64_t* ids,
                                   const int32_t* offsets,
                                   int32_t* links,
                                   int32_t* labels,
                                   c10::Float8_e4m3fn* q,
                                   int32_t hidden,
                                   int32_t topk,
                                   int32_t first,
                                   float scale) {
  const int32_t route = blockIdx.x;
  __shared__ int32_t slot;
  if (threadIdx.x == 0) {
    const int32_t local = links[route];
    slot = local < 0 ? -1 : offsets[ids[route] - first] + local;
    links[route] = slot;
    if (slot >= 0) {
      labels[slot] = static_cast<int32_t>(ids[route] - first);
    }
  }
  __syncthreads();
  if (slot < 0) {
    return;
  }
  const int64_t in = static_cast<int64_t>(route / topk) * hidden;
  const int64_t out = static_cast<int64_t>(slot) * hidden;
  for (int32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    q[out + i] = route_value(input[in + i], scale);
  }
}

__global__ void ragged_swiglu_static(const c10::BFloat16* source,
                                     const int32_t* labels,
                                     c10::Float8_e4m3fn* q,
                                     int32_t width,
                                     float limit,
                                     float inverse,
                                     bool blk8_interleaved = false) {
  const int32_t row = blockIdx.x;
  if (labels[row] < 0) {
    return;
  }
  const int64_t start = static_cast<int64_t>(row) * width;
  if ((width & 7) == 0 && (reinterpret_cast<uintptr_t>(source) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(q) & 7u) == 0u) {
    const int32_t vec_w = width >> 3;
    uint2* const out_v = reinterpret_cast<uint2*>(q + start);
    if (blk8_interleaved) {
      const uint4* const src_v =
          reinterpret_cast<const uint4*>(source + 2 * start);
      for (int32_t v = threadIdx.x; v < vec_w; v += blockDim.x) {
        const uint4 gate_raw = src_v[2 * v];
        const uint4 up_raw = src_v[2 * v + 1];
        c10::BFloat16 gate_elems[8];
        c10::BFloat16 up_elems[8];
        memcpy(gate_elems, &gate_raw, sizeof(uint4));
        memcpy(up_elems, &up_raw, sizeof(uint4));
        c10::Float8_e4m3fn out_elems[8];
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          const float gate = fminf(static_cast<float>(gate_elems[j]), limit);
          const float up =
              fminf(limit, fmaxf(-limit, static_cast<float>(up_elems[j])));
          out_elems[j] = c10::Float8_e4m3fn(fminf(
              448.f,
              fmaxf(-448.f, (gate / (1.f + __expf(-gate))) * up * inverse)));
        }
        uint2 out_raw;
        memcpy(&out_raw, out_elems, sizeof(uint2));
        out_v[v] = out_raw;
      }
      return;
    }
    const uint4* const gate_v =
        reinterpret_cast<const uint4*>(source + 2 * start);
    const uint4* const up_v =
        reinterpret_cast<const uint4*>(source + 2 * start + width);
    for (int32_t v = threadIdx.x; v < vec_w; v += blockDim.x) {
      const uint4 gate_raw = gate_v[v];
      const uint4 up_raw = up_v[v];
      c10::BFloat16 gate_elems[8];
      c10::BFloat16 up_elems[8];
      memcpy(gate_elems, &gate_raw, sizeof(uint4));
      memcpy(up_elems, &up_raw, sizeof(uint4));
      c10::Float8_e4m3fn out_elems[8];
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) {
        const float gate = fminf(static_cast<float>(gate_elems[j]), limit);
        const float up =
            fminf(limit, fmaxf(-limit, static_cast<float>(up_elems[j])));
        out_elems[j] = c10::Float8_e4m3fn(fminf(
            448.f,
            fmaxf(-448.f, (gate / (1.f + __expf(-gate))) * up * inverse)));
      }
      uint2 out_raw;
      memcpy(&out_raw, out_elems, sizeof(uint2));
      out_v[v] = out_raw;
    }
    return;
  }
  if (blk8_interleaved) {
    for (int32_t col = threadIdx.x; col < width; col += blockDim.x) {
      const int32_t g_col = ((col >> 3) << 4) | (col & 7);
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
  for (int32_t col = threadIdx.x; col < width; col += blockDim.x) {
    const float gate =
        fminf(static_cast<float>(source[2 * start + col]), limit);
    const float up = fminf(
        limit,
        fmaxf(-limit, static_cast<float>(source[2 * start + width + col])));
    q[start + col] = c10::Float8_e4m3fn(fminf(
        448.f, fmaxf(-448.f, (gate / (1.f + __expf(-gate))) * up * inverse)));
  }
}

template <typename Out>
__global__ void ragged_combine_kernel(const c10::BFloat16* expert,
                                      const int32_t* links,
                                      const float* weights,
                                      Out* output,
                                      int32_t width,
                                      int32_t topk) {
  const int32_t token = blockIdx.y;
  const int32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) {
    return;
  }
  float sum = 0.f;
  for (int32_t k = 0; k < topk; ++k) {
    const int32_t route = token * topk + k;
    const int32_t row = links[route];
    if (row >= 0) {
      sum +=
          weights[route] *
          static_cast<float>(expert[static_cast<int64_t>(row) * width + col]);
    }
  }
  output[static_cast<int64_t>(token) * width + col] = static_cast<Out>(sum);
}

// Token-block geometry for ragged pack: one block per token resolves all
// routes once in shared memory before copying.
template <typename Input>
__global__ void ragged_pack_tokens(const Input* input,
                                   const int64_t* ids,
                                   const int32_t* offsets,
                                   int32_t* links,
                                   int32_t* labels,
                                   c10::Float8_e4m3fn* q,
                                   int32_t hidden,
                                   int32_t topk,
                                   int32_t first,
                                   float scale) {
  const int32_t token = blockIdx.x;
  __shared__ int32_t s_slots[32];
  if (threadIdx.x < topk) {
    const int32_t route = token * topk + threadIdx.x;
    const int32_t local = links[route];
    const int32_t slot = local < 0 ? -1 : offsets[ids[route] - first] + local;
    links[route] = slot;
    if (slot >= 0) {
      labels[slot] = static_cast<int32_t>(ids[route] - first);
    }
    s_slots[threadIdx.x] = slot;
  }
  __syncthreads();
  const int64_t in = static_cast<int64_t>(token) * hidden;
  for (int32_t k = 0; k < topk; ++k) {
    const int32_t slot = s_slots[k];
    if (slot >= 0) {
      const int64_t out = static_cast<int64_t>(slot) * hidden;
      for (int32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        q[out + i] = route_value(input[in + i], scale);
      }
    }
  }
}

// Vectorized token-block ragged pack: moves 16-byte input vectors per thread
// while preserving elementwise route_value semantics.
template <typename Input>
__global__ void ragged_pack_tokens_vec8(const Input* input,
                                        const int64_t* ids,
                                        const int32_t* offsets,
                                        int32_t* links,
                                        int32_t* labels,
                                        c10::Float8_e4m3fn* q,
                                        int32_t hidden,
                                        int32_t topk,
                                        int32_t first,
                                        float scale) {
  constexpr int32_t kVec =
      static_cast<int32_t>(sizeof(uint4)) / static_cast<int32_t>(sizeof(Input));
  const int32_t token = blockIdx.x;
  __shared__ int32_t s_slots[32];
  if (threadIdx.x < topk) {
    const int32_t route = token * topk + threadIdx.x;
    const int32_t local = links[route];
    const int32_t slot = local < 0 ? -1 : offsets[ids[route] - first] + local;
    links[route] = slot;
    if (slot >= 0) {
      labels[slot] = static_cast<int32_t>(ids[route] - first);
    }
    s_slots[threadIdx.x] = slot;
  }
  __syncthreads();
  const int64_t in = static_cast<int64_t>(token) * hidden;
  const int32_t chunks = hidden / kVec;
  for (int32_t k = 0; k < topk; ++k) {
    const int32_t slot = s_slots[k];
    if (slot >= 0) {
      const int64_t out = static_cast<int64_t>(slot) * hidden;
      const uint4* src = reinterpret_cast<const uint4*>(input + in);
      for (int32_t c = threadIdx.x; c < chunks; c += blockDim.x) {
        const uint4 raw = src[c];
        Input in_elems[kVec];
        memcpy(in_elems, &raw, sizeof(uint4));
        c10::Float8_e4m3fn out_elems[kVec];
#pragma unroll
        for (int32_t j = 0; j < kVec; ++j) {
          out_elems[j] = route_value(in_elems[j], scale);
        }
        if constexpr (kVec == 16) {
          uint4 oraw;
          memcpy(&oraw, out_elems, sizeof(uint4));
          reinterpret_cast<uint4*>(q + out)[c] = oraw;
        } else {
          uint2 oraw;
          memcpy(&oraw, out_elems, sizeof(uint2));
          reinterpret_cast<uint2*>(q + out)[c] = oraw;
        }
      }
    }
  }
}

template <typename Out>
__global__ void ragged_combine_tokens_kernel(const c10::BFloat16* expert,
                                             const int32_t* links,
                                             const float* weights,
                                             Out* output,
                                             int32_t width,
                                             int32_t topk) {
  const int32_t token = blockIdx.x;
  __shared__ int32_t s_rows[32];
  __shared__ float s_w[32];
  __shared__ int32_t s_n;
  if (threadIdx.x == 0) {
    int32_t n = 0;
    for (int32_t k = 0; k < topk; ++k) {
      const int32_t route = token * topk + k;
      const int32_t row = links[route];
      if (row >= 0) {
        s_w[n] = weights[route];
        s_rows[n] = row;
        ++n;
      }
    }
    s_n = n;
  }
  __syncthreads();
  const int32_t n = s_n;
  if ((width & 7) == 0 && (reinterpret_cast<uintptr_t>(expert) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(output) & 15u) == 0u) {
    const int32_t vec_w = width >> 3;
    for (int32_t v = threadIdx.x; v < vec_w; v += blockDim.x) {
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int32_t j = 0; j < n; ++j) {
        const float wj = s_w[j];
        const uint4 ld = reinterpret_cast<const uint4*>(
            expert + static_cast<int64_t>(s_rows[j]) * width)[v];
        const c10::BFloat16* const b =
            reinterpret_cast<const c10::BFloat16*>(&ld);
#pragma unroll
        for (int32_t t = 0; t < 8; ++t) {
          acc[t] += wj * static_cast<float>(b[t]);
        }
      }
      if constexpr (std::is_same_v<Out, c10::BFloat16>) {
        uint4 st;
        c10::BFloat16* const o = reinterpret_cast<c10::BFloat16*>(&st);
#pragma unroll
        for (int32_t t = 0; t < 8; ++t) {
          o[t] = static_cast<c10::BFloat16>(acc[t]);
        }
        reinterpret_cast<uint4*>(output +
                                 static_cast<int64_t>(token) * width)[v] = st;
      } else {
        const float4 lo{acc[0], acc[1], acc[2], acc[3]};
        const float4 hi{acc[4], acc[5], acc[6], acc[7]};
        float4* const out_v = reinterpret_cast<float4*>(
            output + static_cast<int64_t>(token) * width);
        out_v[v << 1] = lo;
        out_v[(v << 1) + 1] = hi;
      }
    }
    return;
  }
  for (int32_t col = threadIdx.x; col < width; col += blockDim.x) {
    float sum = 0.f;
    for (int32_t j = 0; j < n; ++j) {
      sum +=
          s_w[j] * static_cast<float>(
                       expert[static_cast<int64_t>(s_rows[j]) * width + col]);
    }
    output[static_cast<int64_t>(token) * width + col] = static_cast<Out>(sum);
  }
}

__device__ __forceinline__ uint32_t mk_pack_f32x2_bf16x2(float a, float b) {
  const __mt_bfloat16 lo = __float2bfloat16_rn(a);
  const __mt_bfloat16 hi = __float2bfloat16_rn(b);
  uint16_t lo_u = 0;
  uint16_t hi_u = 0;
  memcpy(&lo_u, &lo, sizeof(lo_u));
  memcpy(&hi_u, &hi, sizeof(hi_u));
  return static_cast<uint32_t>(lo_u) | (static_cast<uint32_t>(hi_u) << 16);
}

// 160 threads (5 warps) give exact 640 / 160 = 4 iterations for width=5120,
// eliminating the half-idle tail iteration of 256-thread launches and avoiding
// local-memory address-taking on uint4 temporaries.
__global__ void __launch_bounds__(160)
    mk_ragged_combine_tokens_bf16_fast_kernel(
        const c10::BFloat16* __restrict__ expert,
        const int32_t* __restrict__ links,
        const float* __restrict__ weights,
        c10::BFloat16* __restrict__ output,
        int32_t width,
        int32_t topk) {
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ int32_t s_rows[16];
  __shared__ float s_w[16];
  __shared__ int32_t s_n;
  if (tid == 0) {
    int32_t n = 0;
    const int32_t base = token * topk;
    for (int32_t k = 0; k < topk; ++k) {
      const int32_t row = __ldg(links + base + k);
      if (row >= 0) {
        s_w[n] = __ldg(weights + base + k);
        s_rows[n] = row;
        ++n;
      }
    }
    s_n = n;
  }
  __syncthreads();
  const int32_t n = s_n;
  const int32_t vec_w = width >> 3;
  uint4* const out_v =
      reinterpret_cast<uint4*>(output + static_cast<int64_t>(token) * width);
  if (n == 0) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (int32_t v = tid; v < vec_w; v += 160) {
      out_v[v] = z;
    }
    return;
  }
  for (int32_t v = tid; v < vec_w; v += 160) {
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    float a4 = 0.0f;
    float a5 = 0.0f;
    float a6 = 0.0f;
    float a7 = 0.0f;
    for (int32_t j = 0; j < n; ++j) {
      const float wj = s_w[j];
      const uint4* const src_v = reinterpret_cast<const uint4*>(
          expert + static_cast<int64_t>(s_rows[j]) * width);
      const uint4 ld = __ldg(src_v + v);
      a0 = fmaf(wj, __uint_as_float(ld.x << 16), a0);
      a1 = fmaf(wj, __uint_as_float(ld.x & 0xffff0000u), a1);
      a2 = fmaf(wj, __uint_as_float(ld.y << 16), a2);
      a3 = fmaf(wj, __uint_as_float(ld.y & 0xffff0000u), a3);
      a4 = fmaf(wj, __uint_as_float(ld.z << 16), a4);
      a5 = fmaf(wj, __uint_as_float(ld.z & 0xffff0000u), a5);
      a6 = fmaf(wj, __uint_as_float(ld.w << 16), a6);
      a7 = fmaf(wj, __uint_as_float(ld.w & 0xffff0000u), a7);
    }
    uint4 st;
    st.x = mk_pack_f32x2_bf16x2(a0, a1);
    st.y = mk_pack_f32x2_bf16x2(a2, a3);
    st.z = mk_pack_f32x2_bf16x2(a4, a5);
    st.w = mk_pack_f32x2_bf16x2(a6, a7);
    out_v[v] = st;
  }
}

void launch_ragged_combine_tokens_bf16(const c10::BFloat16* expert,
                                       const int32_t* links,
                                       const float* weights,
                                       c10::BFloat16* output,
                                       int64_t num_tokens,
                                       int32_t width,
                                       int32_t topk,
                                       musaStream_t stream) {
  if ((width & 7) == 0 && topk <= 16) {
    mk_ragged_combine_tokens_bf16_fast_kernel<<<static_cast<uint32_t>(
                                                    num_tokens),
                                                160,
                                                0,
                                                stream>>>(
        expert, links, weights, output, width, topk);
    return;
  }
  ragged_combine_tokens_kernel<c10::BFloat16>
      <<<static_cast<uint32_t>(num_tokens), 256, 0, stream>>>(
          expert, links, weights, output, width, topk);
}

int32_t ragged_alignment(int64_t rows,
                         int64_t experts,
                         int64_t inner,
                         int64_t width,
                         int64_t topk) {
  static const bool use_m256 =
      util::get_bool_env("XLLM_DSV41_PREFILL_RAGGED_M256", true);
  static const int64_t m256_min_rows =
      util::get_int_env("XLLM_DSV41_PREFILL_RAGGED_M256_MIN_ROWS", 3072);
  return use_m256 && rows >= m256_min_rows && experts == 48 && inner == 2304 &&
                 width == 5120 && topk == 6
             ? 256
             : 128;
}

// Host-only pinned readback pool for async ragged total without stream drain.
class RaggedTotalPool final {
 public:
  class Slot final {
   public:
    explicit Slot(int32_t device_index) : device_index_(device_index) {
      const musaError_t alloc =
          musaHostAlloc(&host_, kSlotBytes, musaHostAllocPortable);
      CHECK_EQ(alloc, musaSuccess)
          << "V4.1 ragged total pinned host alloc failed: "
          << musaGetErrorString(alloc);
      const musaError_t created =
          musaEventCreateWithFlags(&event_, musaEventDisableTiming);
      CHECK_EQ(created, musaSuccess)
          << "V4.1 ragged total event creation failed: "
          << musaGetErrorString(created);
    }

    ~Slot() {
      musaEventDestroy(event_);
      musaFreeHost(host_);
    }

    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;

    int32_t device_index() const { return device_index_; }
    int32_t* host() const { return host_; }
    musaEvent_t event() const { return event_; }

   private:
    friend class RaggedTotalPool;
    static constexpr size_t kSlotBytes = 4096;
    int32_t device_index_ = -1;
    int32_t* host_ = nullptr;
    musaEvent_t event_ = nullptr;
    bool busy_ = false;
  };

  static RaggedTotalPool& instance() {
    // Intentionally immortal: MUSA driver teardown may precede atexit().
    static RaggedTotalPool* const pool = new RaggedTotalPool();
    return *pool;
  }

  std::shared_ptr<void> acquire(const torch::Device& device) {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& slot : slots_) {
      if (slot->device_index() == device.index() && !slot->busy_) {
        slot->busy_ = true;
        return std::shared_ptr<void>(slot.get(), release_slot);
      }
    }
    slots_.emplace_back(std::make_unique<Slot>(device.index()));
    slots_.back()->busy_ = true;
    return std::shared_ptr<void>(slots_.back().get(), release_slot);
  }

  static Slot* slot_of(const std::shared_ptr<void>& guard) {
    return static_cast<Slot*>(guard.get());
  }

 private:
  static void release_slot(void* raw) {
    RaggedTotalPool& pool = instance();
    std::lock_guard<std::mutex> lock(pool.mu_);
    static_cast<Slot*>(raw)->busy_ = false;
  }

  std::mutex mu_;
  std::vector<std::unique_ptr<Slot>> slots_;
};

struct ConstScaleKey {
  int32_t device_index = -1;
  uint64_t value_bits = 0;
};

bool operator==(const ConstScaleKey& lhs, const ConstScaleKey& rhs) {
  return lhs.device_index == rhs.device_index &&
         lhs.value_bits == rhs.value_bits;
}

class ConstScaleKeyHash final {
 public:
  size_t operator()(const ConstScaleKey& key) const {
    const size_t h1 = std::hash<int32_t>{}(key.device_index);
    const size_t h2 = std::hash<uint64_t>{}(key.value_bits);
    return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
  }
};

torch::Tensor cached_const_scale_f32(const torch::Device& device,
                                     double value,
                                     int64_t rows) {
  const torch::DeviceGuard guard(device);
  using ConstScaleMap =
      std::unordered_map<ConstScaleKey, torch::Tensor, ConstScaleKeyHash>;
  // Intentionally immortal: MUSA driver teardown may precede atexit().
  static std::mutex* const cache_mutex = new std::mutex();
  static ConstScaleMap* const scale_cache = new ConstScaleMap();
  static auto* const retired_scales = new std::vector<torch::Tensor>();
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const ConstScaleKey key{static_cast<int32_t>(device.index()), bits};
  {
    std::lock_guard<std::mutex> lock(*cache_mutex);
    auto it = scale_cache->find(key);
    if (it != scale_cache->end() && it->second.defined() &&
        it->second.size(0) >= rows) {
      return it->second.narrow(/*dim=*/0, /*start=*/0, rows);
    }
  }
  const torch::TensorOptions opts =
      torch::TensorOptions().dtype(torch::kFloat32).device(device);
  if (is_stream_capturing()) {
    return torch::full({rows, 1}, value, opts);
  }
  const int64_t capacity = std::max<int64_t>(65536, rows);
  torch::Tensor fresh = torch::full({capacity, 1}, value, opts);
  CHECK_EQ(musaStreamSynchronize(current_musa_stream(device)), musaSuccess);
  std::lock_guard<std::mutex> lock(*cache_mutex);
  auto it = scale_cache->find(key);
  if (it != scale_cache->end() && it->second.defined()) {
    if (it->second.size(0) >= rows) {
      return it->second.narrow(/*dim=*/0, /*start=*/0, rows);
    }
    // Keep replaced tensor alive so captured MUSA graphs never UAF.
    retired_scales->emplace_back(std::move(it->second));
    it->second = fresh;
  } else {
    (*scale_cache)[key] = fresh;
  }
  return fresh.narrow(/*dim=*/0, /*start=*/0, rows);
}

class RaggedHandleRegistry final {
 public:
  static RaggedHandleRegistry& instance() {
    static RaggedHandleRegistry* const registry = new RaggedHandleRegistry();
    return *registry;
  }

  int64_t insert(std::shared_ptr<void> readback) {
    CHECK(readback != nullptr);
    std::lock_guard<std::mutex> lock(mu_);
    const int64_t handle = next_id_++;
    handles_.emplace(handle, std::move(readback));
    return handle;
  }

  std::shared_ptr<void> take(int64_t handle) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = handles_.find(handle);
    CHECK(it != handles_.end())
        << "Unknown V4.1 ragged metadata handle: " << handle;
    std::shared_ptr<void> readback = std::move(it->second);
    handles_.erase(it);
    return readback;
  }

 private:
  std::mutex mu_;
  int64_t next_id_ = 1;
  std::unordered_map<int64_t, std::shared_ptr<void>> handles_;
};

torch::Tensor prefill_ragged_experts_execute(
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
    const torch::Tensor& offsets,
    const torch::Tensor& links,
    int32_t total,
    int32_t alignment,
    bool use_w9s_fused_rag = false,
    const torch::Tensor& live_m = torch::Tensor(),
    int64_t output_row_align = 1);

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
    pack_gather_fp8_kernel<<<blocks,
                             256,
                             0,
                             current_musa_stream(input.device())>>>(
        input.data_ptr<c10::BFloat16>(),
        bytes.data_ptr<uint8_t>(),
        input.numel(),
        static_cast<float>(input_scale));
    check_musa_kernel_launch("V4.1 FP8 expert input before EP all-gather");
  }
  return bytes;
}

DeepseekV41RaggedMetadata deepseek_v41_prefill_ragged_metadata_begin(
    const torch::Tensor& ids,
    int64_t first,
    int64_t local_experts,
    int64_t width,
    int64_t inner) {
  CHECK(ids.defined() && ids.device().type() == torch::kPrivateUse1);
  check_gpu_contiguous(ids, ids.device(), torch::kInt64);
  CHECK_EQ(ids.dim(), 2);
  CHECK_GT(ids.size(0), 0);
  CHECK_LE(ids.size(0), 16384);
  CHECK_GT(ids.size(1), 0);
  CHECK_LE(ids.size(1), 32);
  CHECK_GE(first, 0);
  CHECK_GT(local_experts, 0);
  const torch::DeviceGuard guard(ids.device());
  const auto stream = current_musa_stream(ids.device());
  const auto i32 = ids.options().dtype(torch::kInt32);
  DeepseekV41RaggedMetadata metadata;
  metadata.counts = torch::zeros({local_experts}, i32);
  metadata.offsets = torch::empty({local_experts + 1}, i32);
  metadata.links = torch::empty(ids.sizes(), i32);
  ragged_route_counts<<<(ids.numel() + 255) / 256, 256, 0, stream>>>(
      ids.data_ptr<int64_t>(),
      metadata.counts.data_ptr<int32_t>(),
      metadata.links.data_ptr<int32_t>(),
      static_cast<int32_t>(ids.numel()),
      static_cast<int32_t>(first),
      static_cast<int32_t>(local_experts));
  check_musa_kernel_launch("V4.1 segmented expert route counts");
  ragged_offsets<<<1, 1, 0, stream>>>(
      metadata.counts.data_ptr<int32_t>(),
      metadata.offsets.data_ptr<int32_t>(),
      static_cast<int32_t>(local_experts),
      ragged_alignment(ids.size(0), local_experts, inner, width, ids.size(1)));
  check_musa_kernel_launch("V4.1 segmented expert offsets");
  metadata.readback = RaggedTotalPool::instance().acquire(ids.device());
  RaggedTotalPool::Slot* slot = RaggedTotalPool::slot_of(metadata.readback);
  const musaError_t copy =
      musaMemcpyAsync(slot->host(),
                      metadata.offsets.data_ptr<int32_t>() + local_experts,
                      sizeof(int32_t),
                      musaMemcpyDeviceToHost,
                      stream);
  CHECK_EQ(copy, musaSuccess) << "V4.1 ragged total pinned readback failed: "
                              << musaGetErrorString(copy);
  const musaError_t record = musaEventRecord(slot->event(), stream);
  CHECK_EQ(record, musaSuccess) << "V4.1 ragged total event record failed: "
                                << musaGetErrorString(record);
  return metadata;
}

int32_t deepseek_v41_ragged_metadata_total(
    DeepseekV41RaggedMetadata& metadata) {
  CHECK(metadata.readback != nullptr)
      << "V4.1 ragged metadata total requires an async readback";
  RaggedTotalPool::Slot* slot = RaggedTotalPool::slot_of(metadata.readback);
  const musaError_t wait = musaEventSynchronize(slot->event());
  CHECK_EQ(wait, musaSuccess)
      << "V4.1 ragged total event wait failed: " << musaGetErrorString(wait);
  return *slot->host();
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t>
deepseek_v41_prefill_ragged_metadata_begin_handle(const torch::Tensor& ids,
                                                  int64_t first,
                                                  int64_t local_experts,
                                                  int64_t width,
                                                  int64_t inner) {
  DeepseekV41RaggedMetadata metadata =
      deepseek_v41_prefill_ragged_metadata_begin(
          ids, first, local_experts, width, inner);
  const int64_t handle =
      RaggedHandleRegistry::instance().insert(std::move(metadata.readback));
  return {std::move(metadata.counts),
          std::move(metadata.offsets),
          std::move(metadata.links),
          handle};
}

int64_t deepseek_v41_prefill_ragged_metadata_finish_handle(int64_t handle) {
  std::shared_ptr<void> readback =
      RaggedHandleRegistry::instance().take(handle);
  RaggedTotalPool::Slot* slot = RaggedTotalPool::slot_of(readback);
  const musaError_t wait = musaEventSynchronize(slot->event());
  CHECK_EQ(wait, musaSuccess)
      << "V4.1 ragged total event wait failed: " << musaGetErrorString(wait);
  return static_cast<int64_t>(*slot->host());
}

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
    DeepseekV41RaggedMetadata* metadata,
    int64_t output_row_align) {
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
  CHECK_LE(input.size(0), 16384);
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
  int32_t alignment =
      ragged_alignment(input.size(0), e, inner, width, ids.size(1));
  bool use_w9s_fused_rag = false;
  bool use_w9w_zsync = false;
  if (metadata == nullptr) {
    const int64_t w9s_rag16_max =
        (get_musa_mp_count(input.device()) >= kS5000FullMpCount) ? 1024 : 512;
    constexpr int64_t kW9sRag32Max = 3072;
    const bool w9s_has_builtins =
        is_musa_operator_built(aot::kDsv41W4a8RaggedGuSwigluUri) &&
        is_musa_operator_built(aot::kDsv41W4a8RaggedDnUri);
    const bool w9s_shape_ok =
        (inner % 128) == 0 && (width % 256) == 0 && activation_scale > 0.0;
    if (w9s_shape_ok && w9s_has_builtins && input.size(0) <= w9s_rag16_max) {
      alignment = 16;
      use_w9s_fused_rag = true;
    } else if (w9s_shape_ok && w9s_has_builtins &&
               input.size(0) <= kW9sRag32Max) {
      alignment = 32;
      use_w9s_fused_rag = true;
    }
    constexpr int64_t kW9wZsyncMaxRows = 3072;
    use_w9w_zsync = use_w9s_fused_rag && input.size(0) <= kW9wZsyncMaxRows;
  }
  torch::Tensor counts;
  torch::Tensor offsets;
  torch::Tensor links;
  torch::Tensor live_m_t;
  int32_t total = -1;
  if (metadata != nullptr && metadata->readback != nullptr) {
    counts = std::move(metadata->counts);
    offsets = std::move(metadata->offsets);
    links = std::move(metadata->links);
    total = deepseek_v41_ragged_metadata_total(*metadata);
  } else {
    counts = torch::zeros({e}, i32);
    offsets = torch::empty({e + 1}, i32);
    links = torch::empty(ids.sizes(), i32);
    ragged_route_counts<<<(ids.numel() + 255) / 256, 256, 0, stream>>>(
        ids.data_ptr<int64_t>(),
        counts.data_ptr<int32_t>(),
        links.data_ptr<int32_t>(),
        static_cast<int32_t>(ids.numel()),
        static_cast<int32_t>(first),
        static_cast<int32_t>(e));
    check_musa_kernel_launch("V4.1 segmented expert route counts");
    ragged_offsets<<<1, 1, 0, stream>>>(counts.data_ptr<int32_t>(),
                                        offsets.data_ptr<int32_t>(),
                                        static_cast<int32_t>(e),
                                        alignment);
    check_musa_kernel_launch("V4.1 segmented expert offsets");
    if (use_w9w_zsync) {
      const int64_t bound = ids.numel() + e * (alignment - 1);
      total = static_cast<int32_t>((bound / alignment) * alignment);
      live_m_t = offsets.narrow(0, e, 1);
    } else {
      std::shared_ptr<void> readback = RaggedTotalPool::instance().acquire(dev);
      RaggedTotalPool::Slot* slot = RaggedTotalPool::slot_of(readback);
      const musaError_t copy = musaMemcpyAsync(slot->host(),
                                               offsets.data_ptr<int32_t>() + e,
                                               sizeof(int32_t),
                                               musaMemcpyDeviceToHost,
                                               stream);
      CHECK_EQ(copy, musaSuccess)
          << "V4.1 ragged total pinned readback failed: "
          << musaGetErrorString(copy);
      const musaError_t record = musaEventRecord(slot->event(), stream);
      CHECK_EQ(record, musaSuccess) << "V4.1 ragged total event record failed: "
                                    << musaGetErrorString(record);
      const musaError_t wait = musaEventSynchronize(slot->event());
      CHECK_EQ(wait, musaSuccess) << "V4.1 ragged total event wait failed: "
                                  << musaGetErrorString(wait);
      total = *slot->host();
    }
  }
  return prefill_ragged_experts_execute(input,
                                        ids,
                                        weights,
                                        gate_up,
                                        gate_scale,
                                        down,
                                        down_scale,
                                        first,
                                        input_scale,
                                        activation_scale,
                                        limit,
                                        directory,
                                        output_bf16,
                                        offsets,
                                        links,
                                        total,
                                        alignment,
                                        use_w9s_fused_rag,
                                        live_m_t,
                                        output_row_align);
}

torch::Tensor deepseek_v41_prefill_ragged_experts_prepared(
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
    const torch::Tensor& counts,
    const torch::Tensor& offsets,
    const torch::Tensor& links,
    int64_t precomputed_total,
    int64_t output_row_align) {
  const torch::Device dev = input.device();
  CHECK(dev.is_privateuseone());
  CHECK(input.scalar_type() == torch::kBFloat16 ||
        input.scalar_type() == torch::kUInt8);
  check_gpu_contiguous(input, dev, input.scalar_type());
  check_gpu_contiguous(ids, dev, torch::kInt64);
  check_gpu_contiguous(weights, dev, torch::kFloat32);
  check_gpu_contiguous(counts, dev, torch::kInt32);
  check_gpu_contiguous(offsets, dev, torch::kInt32);
  check_gpu_contiguous(links, dev, torch::kInt32);
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(ids.dim(), 2);
  CHECK_EQ(weights.sizes(), ids.sizes());
  CHECK_EQ(links.sizes(), ids.sizes());
  CHECK_EQ(ids.size(0), input.size(0));
  CHECK_GT(ids.size(1), 0);
  CHECK_LE(ids.size(1), 32);
  CHECK_GT(input.size(0), 0);
  CHECK_LE(input.size(0), 16384);
  CHECK(input_scale > 0 && std::isfinite(input_scale) && activation_scale > 0 &&
        std::isfinite(activation_scale));
  const int64_t e = gate_up.size(0);
  const int64_t width = input.size(1);
  const int64_t inner = gate_up.size(1) / 2;
  CHECK_GT(e, 0);
  CHECK_LE(e, 1024);
  CHECK_EQ(counts.dim(), 1);
  CHECK_EQ(counts.size(0), e);
  CHECK_EQ(offsets.dim(), 1);
  CHECK_EQ(offsets.size(0), e + 1);
  CHECK_EQ(gate_up.size(1), 2 * inner);
  CHECK_EQ(width, 2 * gate_up.size(2));
  CHECK_EQ(down.size(0), e);
  CHECK_EQ(down.size(1), width);
  CHECK_EQ(2 * down.size(2), inner);
  const int32_t alignment =
      ragged_alignment(input.size(0), e, inner, width, ids.size(1));
  return prefill_ragged_experts_execute(input,
                                        ids,
                                        weights,
                                        gate_up,
                                        gate_scale,
                                        down,
                                        down_scale,
                                        first,
                                        input_scale,
                                        activation_scale,
                                        limit,
                                        directory,
                                        output_bf16,
                                        offsets,
                                        links,
                                        static_cast<int32_t>(precomputed_total),
                                        alignment,
                                        /*use_w9s_fused_rag=*/false,
                                        /*live_m=*/torch::Tensor(),
                                        output_row_align);
}

namespace {

torch::Tensor prefill_ragged_experts_execute(const torch::Tensor& input,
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
                                             const torch::Tensor& offsets,
                                             const torch::Tensor& links,
                                             int32_t total,
                                             int32_t alignment,
                                             bool use_w9s_fused_rag,
                                             const torch::Tensor& live_m,
                                             int64_t output_row_align) {
  CHECK_GE(output_row_align, 1);
  const torch::Device dev = input.device();
  const int64_t e = gate_up.size(0);
  const int64_t width = input.size(1);
  const int64_t inner = gate_up.size(1) / 2;
  torch::DeviceGuard guard(dev);
  const auto stream = current_musa_stream(dev);
  const auto i32 = input.options().dtype(torch::kInt32);
  const auto f32 = input.options().dtype(torch::kFloat32);
  const auto fp8 = input.options().dtype(torch::kFloat8_e4m3fn);
  CHECK_GE(total, 0);
  CHECK_LE(total, ids.numel() + e * (alignment - 1));
  if (!total) {
    const int64_t rows = input.size(0);
    const int64_t pad_rows =
        (output_row_align > 1)
            ? ((rows + output_row_align - 1) / output_row_align) *
                  output_row_align
            : rows;
    return torch::zeros(
        {pad_rows, width},
        output_bf16 ? input.options().dtype(torch::kBFloat16) : f32);
  }
  static const bool ragged_q_empty =
      util::get_bool_env("XLLM_DSV41_Q_EMPTY", true);
  constexpr int64_t kW5pWsMaxRows = 24576;
  musaStreamCaptureStatus cap_status = musaStreamCaptureStatusNone;
  const bool is_capturing =
      (musaStreamIsCapturing(stream, &cap_status) == musaSuccess) &&
      (cap_status != musaStreamCaptureStatusNone);
  const bool use_persistent_ws = ragged_q_empty && live_m.defined() &&
                                 use_w9s_fused_rag && !is_capturing &&
                                 total > 0 && total <= kW5pWsMaxRows &&
                                 dev.index() >= 0 && dev.index() < 16;
  torch::Tensor labels;
  torch::Tensor q;
  torch::Tensor ws_activated;
  torch::Tensor ws_projected;
  if (use_persistent_ws) {
    struct W5pRaggedWorkspace {
      uintptr_t stream_id = 0;
      torch::Tensor labels;
      torch::Tensor q_proj_bf16;
      torch::Tensor activated;
      int64_t cap_rows = 0;
      int64_t width = 0;
      int64_t inner = 0;
    };
    constexpr size_t kMaxCachedW5pStreamsPerDevice = 4;
    // Intentionally immortal: MUSA driver teardown may precede atexit().
    static std::mutex* const ws_init_mu = new std::mutex();
    static auto* const ws_table = new std::array<
        std::array<W5pRaggedWorkspace*, kMaxCachedW5pStreamsPerDevice>,
        16>{};
    const int32_t dev_idx = static_cast<int32_t>(dev.index());
    const uintptr_t stream_id = reinterpret_cast<uintptr_t>(stream);
    W5pRaggedWorkspace* ws = nullptr;
    {
      std::lock_guard<std::mutex> g(*ws_init_mu);
      auto& slots = (*ws_table)[dev_idx];
      for (W5pRaggedWorkspace* entry : slots) {
        if (entry != nullptr && entry->stream_id == stream_id) {
          ws = entry;
          break;
        }
      }
      if (ws == nullptr) {
        for (W5pRaggedWorkspace*& entry : slots) {
          if (entry == nullptr) {
            entry = new W5pRaggedWorkspace();
            entry->stream_id = stream_id;
            ws = entry;
            break;
          }
        }
      }
    }
    if (ws != nullptr) {
      if (ws->cap_rows < total || ws->width != width || ws->inner != inner) {
        const int64_t new_cap =
            std::min<int64_t>(kW5pWsMaxRows, ((total + 1023) / 1024) * 1024);
        ws->labels = torch::empty({new_cap}, i32);
        ws->q_proj_bf16 = torch::empty({new_cap, width},
                                       input.options().dtype(torch::kBFloat16));
        ws->activated = torch::empty({new_cap, inner}, fp8);
        ws->cap_rows = new_cap;
        ws->width = width;
        ws->inner = inner;
      }
      labels = ws->labels.narrow(0, 0, total);
      CHECK_EQ(musaMemsetAsync(labels.data_ptr<int32_t>(),
                               0xFF,
                               static_cast<size_t>(total) * sizeof(int32_t),
                               stream),
               musaSuccess);
      ws_projected = ws->q_proj_bf16.narrow(0, 0, total);
      q = ws_projected.view(torch::kFloat8_e4m3fn)
              .reshape({total * 2, width})
              .narrow(0, 0, total);
      ws_activated = ws->activated.narrow(0, 0, total);
    } else {
      labels = torch::full({total}, -1, i32);
      q = ragged_q_empty ? torch::empty({total, width}, fp8)
                         : torch::zeros({total, width}, fp8);
    }
  } else {
    labels = torch::full({total}, -1, i32);
    // Alignment pad rows have labels == -1 and are skipped by SwiGLU/combine
    // and isolated in the ragged S4FP8 kernel, so zero-fill is skipped by
    // default.
    q = ragged_q_empty ? torch::empty({total, width}, fp8)
                       : torch::zeros({total, width}, fp8);
  }
  static const bool ragged_token_blocks =
      util::get_bool_env("XLLM_DSV41_PREFILL_RAGGED_TOKEN_BLOCKS", true);
  static const bool ragged_pack_token_blocks =
      util::get_bool_env("XLLM_DSV41_PREFILL_RAGGED_PACK_TOKEN_BLOCKS", true);
  static const bool ragged_vec8 =
      util::get_bool_env("XLLM_DSV41_RAGGED_VEC8", true);
  auto copy_routes = [&](auto* values) {
    if (ragged_vec8 && ragged_pack_token_blocks && ids.size(1) <= 32 &&
        width % 16 == 0 && (reinterpret_cast<uintptr_t>(values) & 0xF) == 0 &&
        (reinterpret_cast<uintptr_t>(q.data_ptr<c10::Float8_e4m3fn>()) & 0xF) ==
            0) {
      ragged_pack_tokens_vec8<<<input.size(0), 256, 0, stream>>>(
          values,
          ids.data_ptr<int64_t>(),
          offsets.data_ptr<int32_t>(),
          links.data_ptr<int32_t>(),
          labels.data_ptr<int32_t>(),
          q.data_ptr<c10::Float8_e4m3fn>(),
          static_cast<int32_t>(width),
          static_cast<int32_t>(ids.size(1)),
          static_cast<int32_t>(first),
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
          static_cast<int32_t>(width),
          static_cast<int32_t>(ids.size(1)),
          static_cast<int32_t>(first),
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
        static_cast<int32_t>(width),
        static_cast<int32_t>(ids.size(1)),
        static_cast<int32_t>(first),
        static_cast<float>(input_scale));
  };
  if (input.scalar_type() == torch::kUInt8) {
    copy_routes(input.data_ptr<uint8_t>());
  } else {
    copy_routes(input.data_ptr<c10::BFloat16>());
  }
  check_musa_kernel_launch("V4.1 segmented expert pack with checkpoint scale");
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
        live_m,
        ws_activated);
    q = torch::Tensor();
  } else {
    auto up = deepseek_v41_ragged_s4fp8_gemm(
        q,
        cached_const_scale_f32(dev, input_scale, total),
        gate_up,
        gate_scale,
        labels,
        directory,
        alignment);
    q = torch::Tensor();
    activated = ragged_q_empty ? torch::empty({total, inner}, fp8)
                               : torch::zeros({total, inner}, fp8);
    const bool blk8_interleaved =
        py_w9p_blk8_enabled() && activation_scale > 0.0;
    ragged_swiglu_static<<<total, 256, 0, stream>>>(
        up.data_ptr<c10::BFloat16>(),
        labels.data_ptr<int32_t>(),
        activated.data_ptr<c10::Float8_e4m3fn>(),
        static_cast<int32_t>(inner),
        static_cast<float>(limit),
        1.f / static_cast<float>(activation_scale),
        blk8_interleaved);
    check_musa_kernel_launch("V4.1 segmented expert static SwiGLU");
    up = torch::Tensor();
  }
  auto projected = deepseek_v41_ragged_s4fp8_gemm(
      activated,
      cached_const_scale_f32(dev, activation_scale, total),
      down,
      down_scale,
      labels,
      directory,
      alignment,
      live_m,
      ws_projected);
  const dim3 grid((width + 255) / 256, input.size(0));
  torch::Tensor output;
  if (output_bf16) {
    const int64_t rows = input.size(0);
    const int64_t pad_rows =
        (output_row_align > 1)
            ? ((rows + output_row_align - 1) / output_row_align) *
                  output_row_align
            : rows;
    output = torch::empty({pad_rows, width},
                          input.options().dtype(torch::kBFloat16));
    if (pad_rows > rows) {
      CHECK_EQ(musaMemsetAsync(output.data_ptr<c10::BFloat16>() + rows * width,
                               0,
                               static_cast<size_t>(pad_rows - rows) *
                                   static_cast<size_t>(width) *
                                   sizeof(c10::BFloat16),
                               stream),
               musaSuccess);
    }
    if (ragged_token_blocks) {
      launch_ragged_combine_tokens_bf16(projected.data_ptr<c10::BFloat16>(),
                                        links.data_ptr<int32_t>(),
                                        weights.data_ptr<float>(),
                                        output.data_ptr<c10::BFloat16>(),
                                        input.size(0),
                                        static_cast<int32_t>(width),
                                        static_cast<int32_t>(ids.size(1)),
                                        stream);
    } else {
      ragged_combine_kernel<c10::BFloat16>
          <<<grid, 256, 0, stream>>>(projected.data_ptr<c10::BFloat16>(),
                                     links.data_ptr<int32_t>(),
                                     weights.data_ptr<float>(),
                                     output.data_ptr<c10::BFloat16>(),
                                     static_cast<int32_t>(width),
                                     static_cast<int32_t>(ids.size(1)));
    }
    check_musa_kernel_launch("V4.1 segmented expert BF16 weighted output");
  } else {
    const int64_t rows = input.size(0);
    const int64_t pad_rows =
        (output_row_align > 1)
            ? ((rows + output_row_align - 1) / output_row_align) *
                  output_row_align
            : rows;
    output = torch::empty({pad_rows, width}, f32);
    if (pad_rows > rows) {
      CHECK_EQ(musaMemsetAsync(output.data_ptr<float>() + rows * width,
                               0,
                               static_cast<size_t>(pad_rows - rows) *
                                   static_cast<size_t>(width) * sizeof(float),
                               stream),
               musaSuccess);
    }
    if (ragged_token_blocks) {
      ragged_combine_tokens_kernel<float><<<input.size(0), 256, 0, stream>>>(
          projected.data_ptr<c10::BFloat16>(),
          links.data_ptr<int32_t>(),
          weights.data_ptr<float>(),
          output.data_ptr<float>(),
          static_cast<int32_t>(width),
          static_cast<int32_t>(ids.size(1)));
    } else {
      ragged_combine_kernel<float>
          <<<grid, 256, 0, stream>>>(projected.data_ptr<c10::BFloat16>(),
                                     links.data_ptr<int32_t>(),
                                     weights.data_ptr<float>(),
                                     output.data_ptr<float>(),
                                     static_cast<int32_t>(width),
                                     static_cast<int32_t>(ids.size(1)));
    }
    check_musa_kernel_launch("V4.1 segmented expert FP32 weighted output");
  }
  return output;
}
}  // namespace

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
  for (int32_t i = 0; i < 8; ++i) {
    a_vals[i] = static_cast<c10::BFloat16>(static_cast<float>(a_vals[i]) +
                                           static_cast<float>(b_vals[i]));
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
  dst[idx] = static_cast<c10::BFloat16>(static_cast<float>(dst[idx]) +
                                        static_cast<float>(addend[idx]));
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
  const bool aligned16 = (reinterpret_cast<uintptr_t>(dst_ptr) % 16 == 0) &&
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

namespace {

inline int64_t align16_u8(int64_t value) { return (value + 15) & ~int64_t{15}; }

__global__ void __launch_bounds__(256)
    w9z_decode_ragged_prep_kernel(const int64_t* __restrict__ ids,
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
  if (tid < 64) {
    s_cnt[tid] = 0;
  }
  __syncthreads();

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

  if (tid < 64) {
    const int32_t c = (tid < local_experts) ? s_cnt[tid] : 0;
    const int32_t pad = (c > 0) ? ((c + 15) & ~15) : 0;
    int32_t sc = pad;
    const int32_t lane = tid & 31;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
      const int32_t up = __shfl_up_sync(0xffffffffu, sc, off);
      if (lane >= off) {
        sc += up;
      }
    }
    if (tid == 31) {
      s_w0_sum = sc;
    }
    __syncwarp();
    s_off[tid] = sc - pad;
    if (tid == 63) {
      s_off[64] = sc;
    }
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

  for (int32_t r = tid; r < num_routes; r += 256) {
    const int32_t loc = links[r];
    if (loc >= 0) {
      const int32_t e =
          static_cast<int32_t>(ids[r] - static_cast<int64_t>(first_expert));
      links[r] = s_off[e] + loc;
    }
  }

  const int32_t total_live = s_off[local_experts];
  for (int32_t pos = tid; pos < total_labels; pos += 256) {
    if (pos >= total_live) {
      labels[pos] = -1;
      continue;
    }
    int32_t lo = 0;
    int32_t hi = local_experts;
    while (lo + 1 < hi) {
      const int32_t mid = (lo + hi) >> 1;
      if (s_off[mid] <= pos) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    labels[pos] = (pos < s_off[lo] + s_cnt[lo]) ? lo : -1;
  }
}

// Single-CTA atomic histogram prep scan (avoids serial 4-way expert loop).
__global__ void __launch_bounds__(256)
    decode_ragged_prep_atomic_kernel(const int64_t* __restrict__ ids,
                                     int32_t* __restrict__ links,
                                     int32_t* __restrict__ offsets,
                                     int32_t* __restrict__ labels,
                                     int32_t num_routes,
                                     int32_t first_expert,
                                     int32_t local_experts,
                                     int32_t total_labels) {
  constexpr int32_t kMaxRoutes = 1024;
  constexpr int32_t kMaxLocalExperts = 64;
  __shared__ int8_t s_re[kMaxRoutes];
  __shared__ int16_t s_loc[kMaxRoutes];
  __shared__ int32_t s_cnt[kMaxLocalExperts];
  __shared__ int32_t s_off[kMaxLocalExperts + 1];
  __shared__ int32_t s_w0_sum;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < kMaxLocalExperts) {
    s_cnt[tid] = 0;
  }
  __syncthreads();

  for (int32_t r = tid; r < num_routes; r += 256) {
    const int64_t e = __ldg(ids + r) - static_cast<int64_t>(first_expert);
    if (e >= 0 && e < local_experts) {
      s_re[r] = static_cast<int8_t>(e);
      s_loc[r] = static_cast<int16_t>(atomicAdd(&s_cnt[e], 1));
    } else {
      s_re[r] = -1;
      s_loc[r] = -1;
    }
  }
  __syncthreads();

  if (tid < kMaxLocalExperts) {
    const int32_t c = (tid < local_experts) ? s_cnt[tid] : 0;
    const int32_t pad = (c > 0) ? ((c + 15) & ~15) : 0;
    int32_t sc = pad;
    const int32_t lane = tid & 31;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
      const int32_t up = __shfl_up_sync(0xffffffffu, sc, off);
      if (lane >= off) {
        sc += up;
      }
    }
    if (tid == 31) {
      s_w0_sum = sc;
    }
    __syncwarp();
    s_off[tid] = sc - pad;
    if (tid == 63) {
      s_off[64] = sc;
    }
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

  for (int32_t r = tid; r < num_routes; r += 256) {
    const int32_t e = static_cast<int32_t>(s_re[r]);
    links[r] = (e < 0) ? -1 : (s_off[e] + static_cast<int32_t>(s_loc[r]));
  }

  const int32_t exp_idx = tid >> 2;
  if (exp_idx < local_experts) {
    const int32_t sub = tid & 3;
    const int32_t base = s_off[exp_idx];
    const int32_t end = s_off[exp_idx + 1];
    const int32_t cnt = s_cnt[exp_idx];
    for (int32_t pos = base + sub; pos < end; pos += 4) {
      if (pos < total_labels) {
        labels[pos] = (pos < base + cnt) ? exp_idx : -1;
      }
    }
  }
  const int32_t total_live = s_off[local_experts];
  for (int32_t pos = total_live + tid; pos < total_labels; pos += 256) {
    labels[pos] = -1;
  }
}

// Single-CTA 4-way parallel prep scan (zero redundant multi-CTA scanning).
__global__ void __launch_bounds__(256)
    decode_ragged_prep_4way_kernel(const int64_t* __restrict__ ids,
                                   int32_t* __restrict__ links,
                                   int32_t* __restrict__ offsets,
                                   int32_t* __restrict__ labels,
                                   int32_t num_routes,
                                   int32_t first_expert,
                                   int32_t local_experts,
                                   int32_t total_labels) {
  constexpr int32_t kMaxRoutes = 1024;
  constexpr int32_t kNumQuarters = 4;
  constexpr int32_t kMaxLocalExperts = 64;
  constexpr int32_t kPrepBlockThreads = 256;
  __shared__ int8_t s_re[kMaxRoutes];
  __shared__ int16_t s_loc[kMaxRoutes];
  __shared__ int16_t s_qcnt[kNumQuarters][kMaxLocalExperts];
  __shared__ int16_t s_qbase[kNumQuarters][kMaxLocalExperts];
  __shared__ int32_t s_cnt[kMaxLocalExperts];
  __shared__ int32_t s_off[kMaxLocalExperts + 1];
  __shared__ int32_t s_w0_sum;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t qlen = (num_routes + (kNumQuarters - 1)) / kNumQuarters;

  for (int32_t r = tid; r < num_routes; r += kPrepBlockThreads) {
    const int64_t e = __ldg(ids + r) - static_cast<int64_t>(first_expert);
    s_re[r] = (e >= 0 && e < local_experts) ? static_cast<int8_t>(e) : -1;
    s_loc[r] = -1;
  }
  __syncthreads();

  const int32_t quarter = tid >> 6;
  const int32_t exp_id = tid & 63;
  const int32_t r_begin = quarter * qlen;
  const int32_t r_end = min(num_routes, r_begin + qlen);
  int16_t q_cnt = 0;
  if (exp_id < local_experts) {
    const int8_t target = static_cast<int8_t>(exp_id);
    for (int32_t r = r_begin; r < r_end; ++r) {
      if (s_re[r] == target) {
        s_loc[r] = q_cnt++;
      }
    }
  }
  s_qcnt[quarter][exp_id] = q_cnt;
  __syncthreads();

  if (tid < 64) {
    const int16_t c0 = s_qcnt[0][tid];
    const int16_t c1 = s_qcnt[1][tid];
    const int16_t c2 = s_qcnt[2][tid];
    const int16_t c3 = s_qcnt[3][tid];
    s_qbase[0][tid] = 0;
    s_qbase[1][tid] = c0;
    s_qbase[2][tid] = static_cast<int16_t>(c0 + c1);
    s_qbase[3][tid] = static_cast<int16_t>(c0 + c1 + c2);
    const int32_t c =
        (tid < local_experts) ? static_cast<int32_t>(c0 + c1 + c2 + c3) : 0;
    s_cnt[tid] = c;
    const int32_t pad = (c > 0) ? ((c + 15) & ~15) : 0;
    int32_t sc = pad;
    const int32_t lane = tid & 31;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
      const int32_t up = __shfl_up_sync(0xffffffffu, sc, off);
      if (lane >= off) {
        sc += up;
      }
    }
    if (tid == 31) {
      s_w0_sum = sc;
    }
    __syncwarp();
    s_off[tid] = sc - pad;
    if (tid == 63) {
      s_off[64] = sc;
    }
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

  for (int32_t r = tid; r < num_routes; r += 256) {
    const int32_t e = static_cast<int32_t>(s_re[r]);
    if (e < 0) {
      links[r] = -1;
      continue;
    }
    const int32_t q = (r >= qlen) + (r >= 2 * qlen) + (r >= 3 * qlen);
    links[r] = s_off[e] + static_cast<int32_t>(s_qbase[q][e]) +
               static_cast<int32_t>(s_loc[r]);
  }

  const int32_t total_live = s_off[local_experts];
  for (int32_t pos = tid; pos < total_labels; pos += 256) {
    if (pos >= total_live) {
      labels[pos] = -1;
      continue;
    }
    int32_t lo = 0;
    int32_t hi = local_experts;
    while (lo + 1 < hi) {
      const int32_t mid = (lo + hi) >> 1;
      if (s_off[mid] <= pos) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    labels[pos] = (pos < s_off[lo] + s_cnt[lo]) ? lo : -1;
  }
}

__global__ void __launch_bounds__(256)
    w9z_decode_ragged_pack_vec8_kernel(const c10::BFloat16* __restrict__ input,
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
      if (sl >= 0) {
        s_slots[n++] = sl;
      }
    }
    s_nactive = n;
  }
  __syncthreads();
  const int32_t nact = s_nactive;
  if (nact == 0) {
    return;
  }

  const int32_t chunks = hidden >> 3;
  const uint4* src = reinterpret_cast<const uint4*>(
      input + static_cast<int64_t>(tok) * hidden);
  for (int32_t c = tid; c < chunks; c += 256) {
    const uint4 raw = __ldg(src + c);
    const c10::BFloat16* in_e = reinterpret_cast<const c10::BFloat16*>(&raw);
    uint2 packed;
    packed.x = w5s_cvt_f32x4_e4m3x4(static_cast<float>(in_e[0]) * inv_scale,
                                    static_cast<float>(in_e[1]) * inv_scale,
                                    static_cast<float>(in_e[2]) * inv_scale,
                                    static_cast<float>(in_e[3]) * inv_scale);
    packed.y = w5s_cvt_f32x4_e4m3x4(static_cast<float>(in_e[4]) * inv_scale,
                                    static_cast<float>(in_e[5]) * inv_scale,
                                    static_cast<float>(in_e[6]) * inv_scale,
                                    static_cast<float>(in_e[7]) * inv_scale);
    for (int32_t a = 0; a < nact; ++a) {
      reinterpret_cast<uint2*>(q + static_cast<int64_t>(s_slots[a]) *
                                       hidden)[c] = packed;
    }
  }
}

__global__ void __launch_bounds__(256)
    mk_w9z_decode_ragged_prep_pack_fused_kernel(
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

  if (tid < 64) {
    s_cnt[tid] = 0;
  }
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
    for (int32_t off = 1; off < 32; off <<= 1) {
      const int32_t up = __shfl_up_sync(0xffffffffu, sc, off);
      if (lane >= off) {
        sc += up;
      }
    }
    if (tid == 31) {
      s_w0_sum = sc;
    }
    __syncwarp();
    s_off[tid] = sc - pad;
    if (tid == 63) {
      s_off[64] = sc;
    }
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
      links[tid] =
          (loc >= 0) ? (s_off[static_cast<int32_t>(s_re[tid])] + loc) : -1;
    }
    const int32_t total_live = s_off[local_experts];
    for (int32_t pos = tid; pos < total_labels; pos += 256) {
      if (pos >= total_live) {
        labels[pos] = -1;
        continue;
      }
      int32_t lo = 0;
      int32_t hi = local_experts;
      while (lo + 1 < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (s_off[mid] <= pos) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      labels[pos] = (pos < s_off[lo] + s_cnt[lo]) ? lo : -1;
    }
  }
  __syncthreads();

  const int32_t nact = s_nactive;
  if (nact == 0) {
    return;
  }

  const int32_t chunks = hidden >> 3;
  const uint4* src = reinterpret_cast<const uint4*>(
      input + static_cast<int64_t>(tok) * hidden);
  for (int32_t c = tid; c < chunks; c += 256) {
    const uint4 raw = __ldg(src + c);
    const c10::BFloat16* in_e = reinterpret_cast<const c10::BFloat16*>(&raw);
    uint2 packed;
    packed.x = w5s_cvt_f32x4_e4m3x4(static_cast<float>(in_e[0]) * inv_scale,
                                    static_cast<float>(in_e[1]) * inv_scale,
                                    static_cast<float>(in_e[2]) * inv_scale,
                                    static_cast<float>(in_e[3]) * inv_scale);
    packed.y = w5s_cvt_f32x4_e4m3x4(static_cast<float>(in_e[4]) * inv_scale,
                                    static_cast<float>(in_e[5]) * inv_scale,
                                    static_cast<float>(in_e[6]) * inv_scale,
                                    static_cast<float>(in_e[7]) * inv_scale);
    for (int32_t a = 0; a < nact; ++a) {
      reinterpret_cast<uint2*>(q + static_cast<int64_t>(s_my_slots[a]) *
                                       hidden)[c] = packed;
    }
  }
}

torch::Tensor w9z_cached_zero_ids(const torch::Device& dev,
                                  int64_t m,
                                  int64_t topk) {
  const torch::DeviceGuard guard(dev);
  // Intentionally immortal: MUSA driver teardown may precede atexit().
  static std::mutex* const mu = new std::mutex();
  static auto* const cache = new std::unordered_map<uint64_t, torch::Tensor>();
  static auto* const retired_zero_ids = new std::vector<torch::Tensor>();
  const int32_t idx = static_cast<int32_t>(dev.index());
  CHECK_GE(idx, 0);
  CHECK_LT(idx, 16);
  CHECK_GT(topk, 0);
  const uint64_t key =
      (static_cast<uint64_t>(static_cast<uint32_t>(idx)) << 32) |
      static_cast<uint32_t>(topk);
  {
    std::lock_guard<std::mutex> lock(*mu);
    auto it = cache->find(key);
    if (it != cache->end() && it->second.defined() && it->second.size(0) >= m) {
      return it->second.narrow(0, 0, m);
    }
  }
  const torch::TensorOptions opts =
      torch::TensorOptions().device(dev).dtype(torch::kInt64);
  if (is_stream_capturing()) {
    return torch::zeros({m, topk}, opts);
  }
  torch::Tensor fresh = torch::zeros({std::max<int64_t>(128, m), topk}, opts);
  CHECK_EQ(musaStreamSynchronize(current_musa_stream(dev)), musaSuccess);
  std::lock_guard<std::mutex> lock(*mu);
  auto it = cache->find(key);
  if (it != cache->end() && it->second.defined()) {
    if (it->second.size(0) >= m) {
      return it->second.narrow(0, 0, m);
    }
    // Keep replaced tensor alive so captured MUSA graphs never UAF.
    retired_zero_ids->emplace_back(std::move(it->second));
    it->second = fresh;
  } else {
    (*cache)[key] = fresh;
  }
  return fresh.narrow(0, 0, m);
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
  const uint4* src_vec = reinterpret_cast<const uint4*>(fp8_u8 + row * hidden);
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

void deepseek_v41_w4a8_prewarm_ragged_const_scale(const torch::Device& device,
                                                  double scale_val) {
  if (scale_val <= 0.0 || !std::isfinite(scale_val)) {
    return;
  }
  const torch::DeviceGuard guard(device);
  if (is_stream_capturing()) {
    return;
  }
  (void)cached_const_scale_f32(device, scale_val, 65536);
}

void deepseek_v41_w4a8_prewarm_zero_ids(const torch::Device& device) {
  torch::DeviceGuard guard(device);
  (void)w9z_cached_zero_ids(device, 256, 3);
  (void)w9z_cached_zero_ids(device, 256, 6);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t>
deepseek_v41_w4a8_forward_raw_ragged_decode(const torch::Tensor& input,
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
  const torch::Device dev = input.device();
  const auto stream = current_musa_stream(dev);
  const int64_t m = input.size(0);
  const int64_t width = input.size(1);
  const int64_t topk = expert_ids.size(1);
  const int64_t e = gate_up.size(0);
  CHECK_LE(e, 64);
  CHECK_EQ(width % 16, 0);
  const int64_t max_e_rows = e * ((m + 15) & ~int64_t{15});
  const int64_t bound =
      std::min<int64_t>(max_e_rows, expert_ids.numel() + e * 15);
  const int64_t total = (bound / 16) * 16;

  auto i32 = torch::TensorOptions().device(dev).dtype(torch::kInt32);
  auto fp8 = torch::TensorOptions().device(dev).dtype(torch::kFloat8_e4m3fn);
  torch::Tensor links = torch::empty({m, topk}, i32);
  torch::Tensor offsets = torch::empty({e + 1}, i32);
  torch::Tensor labels = torch::empty({total}, i32);
  torch::Tensor q = torch::empty({total, width}, fp8);

  if (m > 0 && m <= 32 && topk <= 8 && (m * topk) <= 256 && e <= 64 &&
      (width % 16) == 0) {
    mk_w9z_decode_ragged_prep_pack_fused_kernel<<<static_cast<uint32_t>(m),
                                                  256,
                                                  0,
                                                  stream>>>(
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
  } else if (expert_ids.numel() > 0 && expert_ids.numel() <= 1024 && e <= 64) {
    // kMaxRoutes=1024 caps atomic/4-way prep at rows=170 for topk=6 (b=28);
    // b=29..32 (rows=174..192) intentionally take the chunked prep branch
    // below instead of falling back to padded MoE.
    static const bool use_atomic_prep =
        util::get_bool_env("XLLM_DSV41_RAGGED_PREP_ATOMIC", true);
    if (use_atomic_prep) {
      decode_ragged_prep_atomic_kernel<<<1, 256, 0, stream>>>(
          expert_ids.data_ptr<int64_t>(),
          links.data_ptr<int32_t>(),
          offsets.data_ptr<int32_t>(),
          labels.data_ptr<int32_t>(),
          static_cast<int32_t>(expert_ids.numel()),
          static_cast<int32_t>(first_expert),
          static_cast<int32_t>(e),
          static_cast<int32_t>(total));
    } else {
      decode_ragged_prep_4way_kernel<<<1, 256, 0, stream>>>(
          expert_ids.data_ptr<int64_t>(),
          links.data_ptr<int32_t>(),
          offsets.data_ptr<int32_t>(),
          labels.data_ptr<int32_t>(),
          static_cast<int32_t>(expert_ids.numel()),
          static_cast<int32_t>(first_expert),
          static_cast<int32_t>(e),
          static_cast<int32_t>(total));
    }
    w9z_decode_ragged_pack_vec8_kernel<<<static_cast<uint32_t>(m),
                                         256,
                                         0,
                                         stream>>>(
        input.data_ptr<c10::BFloat16>(),
        links.data_ptr<int32_t>(),
        q.data_ptr<c10::Float8_e4m3fn>(),
        static_cast<int32_t>(width),
        static_cast<int32_t>(topk),
        static_cast<float>(1.0 / input_scale));
    check_musa_kernel_launch("V4.1 decode ragged 4-way prep + pack");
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
    w9z_decode_ragged_pack_vec8_kernel<<<static_cast<uint32_t>(m),
                                         256,
                                         0,
                                         stream>>>(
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
  return {projected.view({1, total, width}),
          links,
          w9z_cached_zero_ids(dev, m, topk),
          int64_t{0}};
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
deepseek_v41_prefill_unpack_fp8_gate_u8(const torch::Tensor& packed_all,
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
                                        current_musa_stream(
                                            packed_all.device())>>>(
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

}  // namespace xllm::kernel::musa
