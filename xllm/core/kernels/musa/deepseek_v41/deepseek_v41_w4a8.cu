/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/

#include <glog/logging.h>
#include <torch/utils.h>

#include <musa_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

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
  const int64_t capacity = (rows_per_expert + 127) / 128 * 128;
  torch::Tensor output =
      torch::empty({local_experts, capacity, input.size(1)},
                   input.options().dtype(torch::kFloat8_e4m3fn));
  torch::Tensor scales =
      torch::empty({local_experts,
                    capacity,
                    static_scale > 0.0 ? 1 : input.size(1) / kGroupSize},
                   input.options().dtype(torch::kFloat32));
  if (!compact) {
    counts =
        torch::zeros({local_experts}, input.options().dtype(torch::kInt32));
  }
  torch::Tensor rows =
      torch::empty(expert_ids.sizes(), input.options().dtype(torch::kInt32));
  dispatch_quant_kernel<<<expert_ids.numel(),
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
  check_musa_kernel_launch("V4.1 W4A8 group128 dispatch");
  return DeepseekV41W4A8Dispatch{output, scales, counts, rows};
}

}  // namespace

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
__global__ void ragged_route_counts(const int64_t* ids,
                                    int32_t* counts,
                                    int32_t* links,
                                    int routes,
                                    int first,
                                    int experts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= routes) return;
  const int64_t e = ids[i] - first;
  links[i] = e < 0 || e >= experts ? -1 : atomicAdd(counts + e, 1);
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

__global__ void ragged_swiglu_static(const c10::BFloat16* source,
                                     const int32_t* labels,
                                     c10::Float8_e4m3fn* q,
                                     int width,
                                     float limit,
                                     float inverse) {
  const int row = blockIdx.x;
  if (labels[row] < 0) return;
  const int64_t start = static_cast<int64_t>(row) * width;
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
  const int chunks = hidden / kVec;
  for (int k = 0; k < topk; ++k) {
    const int slot = s_slots[k];
    if (slot >= 0) {
      const int64_t out = static_cast<int64_t>(slot) * hidden;
      const uint4* src = reinterpret_cast<const uint4*>(input + in);
      for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
        const uint4 raw = src[c];
        Input in_elems[kVec];
        memcpy(in_elems, &raw, sizeof(uint4));
        c10::Float8_e4m3fn out_elems[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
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

// Segment-alignment selection shared by the metadata begin and the expert
// stages so both always agree (a pure function of shapes + the env flag).
int32_t ragged_alignment(int64_t rows,
                         int64_t experts,
                         int64_t inner,
                         int64_t width,
                         int64_t topk) {
  static const bool use_m256 =
      util::get_bool_env("XLLM_DSV41_PREFILL_RAGGED_M256", false);
  return use_m256 && rows >= 1024 && experts == 48 && inner == 2304 &&
                 width == 5120 && topk == 6
             ? 256
             : 128;
}

// Round 32: one pinned host scalar + one MUSA event per readback slot. The
// pool hands a slot to the metadata begin and takes it back when the
// metadata handle drops. begin/total pair on the prefill host thread keeps
// one slot in flight; the pool only grows if a future caller genuinely
// overlaps more. Host memory only (one 4 KiB page per slot): no device-side
// worst-case sizing, so the Round 24 tensor-inflation OOM failure mode
// cannot recur.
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
    static RaggedTotalPool pool;
    return pool;
  }

  // Returns a guard owning an acquired slot; dropping the guard releases
  // the slot back to the pool.
  std::shared_ptr<void> acquire(const torch::Device& device) {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& slot : slots_) {
      if (slot->device_index() == device.index() && !slot->busy_) {
        slot->busy_ = true;
        return std::shared_ptr<void>(slot.get(), release_slot);
      }
    }
    slots_.push_back(std::make_unique<Slot>(device.index()));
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

}  // namespace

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
      ids.numel(),
      first,
      local_experts);
  check_musa_kernel_launch("V4.1 segmented expert route counts");
  ragged_offsets<<<1, 1, 0, stream>>>(
      metadata.counts.data_ptr<int32_t>(),
      metadata.offsets.data_ptr<int32_t>(),
      local_experts,
      ragged_alignment(ids.size(0), local_experts, inner, width,
                       ids.size(1)));
  check_musa_kernel_launch("V4.1 segmented expert offsets");
  // Pinned async readback of the final offset: the host will later wait on
  // this event — the producing chain only — never a full stream drain.
  metadata.readback = RaggedTotalPool::instance().acquire(ids.device());
  auto* slot = RaggedTotalPool::slot_of(metadata.readback);
  const musaError_t copy = musaMemcpyAsync(
      slot->host(),
      metadata.offsets.data_ptr<int32_t>() + local_experts,
      sizeof(int32_t),
      musaMemcpyDeviceToHost,
      stream);
  CHECK_EQ(copy, musaSuccess)
      << "V4.1 ragged total pinned readback failed: "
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
  auto* slot = RaggedTotalPool::slot_of(metadata.readback);
  const musaError_t wait = musaEventSynchronize(slot->event());
  CHECK_EQ(wait, musaSuccess) << "V4.1 ragged total event wait failed: "
                              << musaGetErrorString(wait);
  return *slot->host();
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
    DeepseekV41RaggedMetadata* metadata) {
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
  const auto f32 = input.options().dtype(torch::kFloat32);
  const auto fp8 = input.options().dtype(torch::kFloat8_e4m3fn);
  const int alignment =
      ragged_alignment(input.size(0), e, inner, width, ids.size(1));
  torch::Tensor counts;
  torch::Tensor offsets;
  torch::Tensor links;
  int32_t total = -1;
  if (metadata != nullptr && metadata->readback != nullptr) {
    // Round 32: the partitioned-prefill caller already launched this chain
    // ahead of the EP all-gather join (it only reads the router ids). The
    // host now waits on the readback event — the producing chain only —
    // instead of the .item() full-stream drain that also covered the gather
    // join and its cross-rank skew.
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
        ids.numel(),
        first,
        e);
    check_musa_kernel_launch("V4.1 segmented expert route counts");
    ragged_offsets<<<1, 1, 0, stream>>>(
        counts.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), e, alignment);
    check_musa_kernel_launch("V4.1 segmented expert offsets");
    total = offsets.select(0, e).item<int32_t>();
  }
  CHECK_GE(total, 0);
  CHECK_LE(total, ids.numel() + e * (alignment - 1));
  if (!total) {
    return torch::zeros(
        input.sizes(),
        output_bf16 ? input.options().dtype(torch::kBFloat16) : f32);
  }
  auto labels = torch::full({total}, -1, i32);
  // Round 42: the q zero-fill only ever served the alignment pad
  // rows (labels == -1). The pack kernels write every real row,
  // swiglu/combine skip pad rows by construction, both GEMM outputs
  // are torch::empty, and the ragged S4FP8 mubin was bitwise-verified
  // to have no cross-row data flow from pad rows (NaN canary, 96/0
  // PASS — scripts/113, logs/r42_pad_semantics.txt). The fill is
  // dead work (~66us per MoE cycle): allocate empty and skip it.
  static const bool ragged_q_empty = util::get_bool_env(
      "XLLM_DSV41_Q_EMPTY", true);
  auto q = ragged_q_empty ? torch::empty({total, width}, fp8)
                          : torch::zeros({total, width}, fp8);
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
  if (input.scalar_type() == torch::kUInt8) {
    copy_routes(input.data_ptr<uint8_t>());
  } else {
    copy_routes(input.data_ptr<c10::BFloat16>());
  }
  check_musa_kernel_launch("V4.1 segmented expert pack with checkpoint scale");
  auto up =
      deepseek_v41_ragged_s4fp8_gemm(q,
                                     torch::full({total, 1}, input_scale, f32),
                                     gate_up,
                                     gate_scale,
                                     labels,
                                     directory,
                                     alignment);
  q = torch::Tensor();
  // Round 42: same pad-row semantics as q above — swiglu skips
  // labels < 0 rows, and the down GEMM mubin is pad-safe by the
  // same 96/0 verification.
  auto activated = ragged_q_empty ? torch::empty({total, inner}, fp8)
                                  : torch::zeros({total, inner}, fp8);
  ragged_swiglu_static<<<total, 256, 0, stream>>>(
      up.data_ptr<c10::BFloat16>(),
      labels.data_ptr<int32_t>(),
      activated.data_ptr<c10::Float8_e4m3fn>(),
      inner,
      static_cast<float>(limit),
      1.f / static_cast<float>(activation_scale));
  check_musa_kernel_launch("V4.1 segmented expert static SwiGLU");
  up = torch::Tensor();
  auto projected = deepseek_v41_ragged_s4fp8_gemm(
      activated,
      torch::full({total, 1}, activation_scale, f32),
      down,
      down_scale,
      labels,
      directory,
      alignment);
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

}  // namespace xllm::kernel::musa
