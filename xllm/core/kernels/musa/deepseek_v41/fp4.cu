/* Copyright 2026 The xLLM Authors.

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

#include <glog/logging.h>
#include <torch/utils.h>

#include <cmath>
#include <cstdint>

#include "core/kernels/musa/deepseek_v41/ops_api.h"
#include "core/kernels/musa/musa_fp8_quant_utils.cuh"
#include "core/kernels/musa/musa_kernel_utils.h"

namespace xllm::kernel::musa {
namespace {

// Official act_quant: max(abs(x), 1e-4) / 448, then ceil to a power of two.
__device__ __forceinline__ c10::BFloat16 qdq_group32(float value,
                                                     float& scale) {
  float maximum = fabsf(value);
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta /= 2) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta));
  }
  const float raw_scale = fmaxf(maximum, 1.0e-4f) * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(raw_scale);
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 255u) - 127 +
                           ((bits & 0x7fffffu) != 0);
  scale = ldexpf(1.0f, exponent);
  const c10::Float8_e4m3fn quantized =
      scaled_fp8_conversion<false, c10::Float8_e4m3fn>(value, scale);
  return static_cast<c10::BFloat16>(static_cast<float>(quantized) * scale);
}

// V4's group128 quantizer clamps AFTER division, so it cannot be reused as is.
__global__ void block32_qdq_kernel(const c10::BFloat16* input,
                                   c10::BFloat16* output,
                                   float* scales,
                                   int64_t groups) {
  const int32_t lane = threadIdx.x;
  const int64_t group = static_cast<int64_t>(blockIdx.x) * 4 + threadIdx.y;
  if (group >= groups) {
    return;
  }
  const int64_t index = group * 32 + lane;
  const float value = static_cast<float>(input[index]);
  float scale;
  output[index] = qdq_group32(value, scale);
  if (lane == 0) {
    scales[group] = scale;
  }
}

__global__ void transpose_block32_qdq_kernel(const c10::BFloat16* input,
                                             c10::BFloat16* output,
                                             int64_t groups_dim,
                                             int64_t rows,
                                             int64_t inner,
                                             int64_t blocks_per_inner,
                                             int64_t total_blocks) {
  const int32_t lane = threadIdx.x;
  const int64_t block = static_cast<int64_t>(blockIdx.x) * 4 + threadIdx.y;
  if (block >= total_blocks) {
    return;
  }
  const int64_t b = block % blocks_per_inner;
  const int64_t gn = block / blocks_per_inner;
  const int64_t row = gn % rows;
  const int64_t grp = gn / rows;
  const int64_t in_index = ((grp * rows + row) * inner) + b * 32 + lane;
  const int64_t out_index = ((row * groups_dim + grp) * inner) + b * 32 + lane;
  const float value = static_cast<float>(input[in_index]);
  float scale = 0.0f;
  output[out_index] = qdq_group32(value, scale);
}

void check_input(const torch::Tensor& input) {
  CHECK(input.defined());
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK_EQ(input.dim(), 2);
  CHECK_GT(input.size(1), 0);
  CHECK_EQ(input.size(1) % 32, 0);
  CHECK(input.is_contiguous());
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_block32_qdq(
    const torch::Tensor& input) {
  check_input(input);
  torch::DeviceGuard guard(input.device());
  torch::Tensor output = torch::empty_like(input);
  torch::Tensor scales = torch::empty({input.size(0), input.size(1) / 32},
                                      input.options().dtype(torch::kFloat32));
  const int64_t groups = input.numel() / 32;
  if (groups == 0) {
    return {output, scales};
  }
  block32_qdq_kernel<<<static_cast<uint32_t>((groups + 3) / 4),
                       dim3(32, 4),
                       0,
                       current_musa_stream(input.device())>>>(
      input.data_ptr<c10::BFloat16>(),
      output.data_ptr<c10::BFloat16>(),
      scales.data_ptr<float>(),
      groups);
  check_musa_kernel_launch("V4.1 block32 activation QDQ");
  return {output, scales};
}

torch::Tensor deepseek_v41_transpose_block32_qdq(const torch::Tensor& input) {
  CHECK(input.defined());
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK_EQ(input.dim(), 3);
  CHECK(input.is_contiguous());
  const int64_t groups_dim = input.size(0);
  const int64_t rows = input.size(1);
  const int64_t inner = input.size(2);
  CHECK_GT(groups_dim, 0);
  CHECK_GT(inner, 0);
  CHECK_EQ(inner % 32, 0);
  torch::DeviceGuard guard(input.device());
  torch::Tensor output =
      torch::empty({rows, groups_dim * inner}, input.options());
  if (rows == 0) {
    return output;
  }
  const int64_t blocks_per_inner = inner / 32;
  const int64_t total_blocks = groups_dim * rows * blocks_per_inner;
  transpose_block32_qdq_kernel<<<static_cast<uint32_t>((total_blocks + 3) / 4),
                                 dim3(32, 4),
                                 0,
                                 current_musa_stream(input.device())>>>(
      input.data_ptr<c10::BFloat16>(),
      output.data_ptr<c10::BFloat16>(),
      groups_dim,
      rows,
      inner,
      blocks_per_inner,
      total_blocks);
  check_musa_kernel_launch("V4.1 fused transpose block32 activation QDQ");
  return output;
}

}  // namespace xllm::kernel::musa
