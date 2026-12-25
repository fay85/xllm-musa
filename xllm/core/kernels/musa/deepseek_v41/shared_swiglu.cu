/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// MUSA-only DeepSeek-V4 shared-expert SwiGLU kernels.

#include <torch/torch.h>

#include <cstdint>

#include "core/kernels/musa/deepseek_v41/ops_api.h"
#include "core/kernels/musa/musa_kernel_utils.h"

namespace xllm::kernel::musa {
namespace {

__global__ void deepseek_v4_shared_swiglu_kernel(
    const torch::BFloat16* __restrict__ input,
    torch::BFloat16* __restrict__ output,
    int64_t intermediate_size,
    int64_t total_elements,
    float swiglu_limit) {
  const int64_t output_index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (output_index >= total_elements) {
    return;
  }

  const int64_t row = output_index / intermediate_size;
  const int64_t column = output_index - row * intermediate_size;
  const int64_t input_row_offset = row * 2 * intermediate_size;
  float gate = static_cast<float>(input[input_row_offset + column]);
  float up =
      static_cast<float>(input[input_row_offset + intermediate_size + column]);
  if (swiglu_limit > 0.0f) {
    gate = fminf(gate, swiglu_limit);
    up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
  }
  output[output_index] =
      static_cast<torch::BFloat16>(gate / (1.0f + expf(-gate)) * up);
}

constexpr int32_t kPairSwigluThreads = 256;
constexpr int32_t kPairSwigluVec = 8;

// Two-tensor SwiGLU for the shared expert: reads separate [rows, intermediate]
// gate and up tensors with a (column-tile, row) grid while preserving exact
// bit-for-bit activation arithmetic with deepseek_v4_shared_swiglu_kernel.
__global__ void deepseek_v4_shared_swiglu_pair_kernel(
    const torch::BFloat16* __restrict__ gate_in,
    const torch::BFloat16* __restrict__ up_in,
    torch::BFloat16* __restrict__ output,
    int64_t intermediate_size,
    float swiglu_limit) {
  const int64_t row = static_cast<int64_t>(blockIdx.y);
  const int64_t column =
      (static_cast<int64_t>(blockIdx.x) * kPairSwigluThreads +
       static_cast<int64_t>(threadIdx.x)) *
      kPairSwigluVec;
  if (column >= intermediate_size) {
    return;
  }
  const int64_t row_offset = row * intermediate_size + column;
  const uint4 gate_raw = *reinterpret_cast<const uint4*>(gate_in + row_offset);
  const uint4 up_raw = *reinterpret_cast<const uint4*>(up_in + row_offset);
  const torch::BFloat16* gate_v =
      reinterpret_cast<const torch::BFloat16*>(&gate_raw);
  const torch::BFloat16* up_v =
      reinterpret_cast<const torch::BFloat16*>(&up_raw);
  uint4 out_raw;
  torch::BFloat16* out_v = reinterpret_cast<torch::BFloat16*>(&out_raw);
#pragma unroll
  for (int32_t v = 0; v < kPairSwigluVec; ++v) {
    float gate = static_cast<float>(gate_v[v]);
    float up = static_cast<float>(up_v[v]);
    if (swiglu_limit > 0.0f) {
      gate = fminf(gate, swiglu_limit);
      up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
    }
    out_v[v] = static_cast<torch::BFloat16>(gate / (1.0f + expf(-gate)) * up);
  }
  *reinterpret_cast<uint4*>(output + row_offset) = out_raw;
}

}  // namespace

torch::Tensor deepseek_v4_shared_swiglu(const torch::Tensor& input,
                                        double swiglu_limit,
                                        const torch::Tensor& output) {
  const bool contract =
      input.defined() && output.defined() && !input.device().is_cpu() &&
      input.device() == output.device() &&
      input.scalar_type() == torch::kBFloat16 &&
      output.scalar_type() == torch::kBFloat16 && input.dim() == 2 &&
      input.size(0) > 0 && input.size(1) > 0 && input.size(1) % 2 == 0 &&
      output.dim() == 2 && output.size(0) == input.size(0) &&
      output.size(1) * 2 == input.size(1) && input.is_contiguous() &&
      output.is_contiguous();
  if (!contract) {
    return torch::Tensor();
  }

  const int64_t total_elements = output.numel();
  constexpr int64_t kThreads = 256;
  torch::DeviceGuard device_guard(input.device());
  deepseek_v4_shared_swiglu_kernel<<<(total_elements + kThreads - 1) / kThreads,
                                     kThreads,
                                     0,
                                     current_musa_stream(input.device())>>>(
      input.data_ptr<torch::BFloat16>(),
      output.data_ptr<torch::BFloat16>(),
      output.size(1),
      total_elements,
      static_cast<float>(swiglu_limit));
  check_musa_kernel_launch("DeepSeek-V4 shared SwiGLU");
  return output;
}

torch::Tensor deepseek_v4_shared_swiglu_pair(const torch::Tensor& gate,
                                             const torch::Tensor& up,
                                             double swiglu_limit,
                                             const torch::Tensor& output) {
  const bool contract =
      gate.defined() && up.defined() && output.defined() &&
      !gate.device().is_cpu() && gate.device() == up.device() &&
      gate.device() == output.device() &&
      gate.scalar_type() == torch::kBFloat16 &&
      up.scalar_type() == torch::kBFloat16 &&
      output.scalar_type() == torch::kBFloat16 && gate.dim() == 2 &&
      up.dim() == 2 && output.dim() == 2 && gate.size(0) > 0 &&
      gate.size(1) > 0 && gate.size(1) % kPairSwigluVec == 0 &&
      gate.size(0) <= 65535 && up.sizes() == gate.sizes() &&
      output.sizes() == gate.sizes() && gate.is_contiguous() &&
      up.is_contiguous() && output.is_contiguous() &&
      reinterpret_cast<uintptr_t>(gate.data_ptr()) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(up.data_ptr()) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0;
  if (!contract) {
    return torch::Tensor();
  }
  const int64_t intermediate_size = gate.size(1);
  constexpr int64_t kThreads = kPairSwigluThreads;
  constexpr int64_t kVec = kPairSwigluVec;
  const dim3 grid(
      static_cast<uint32_t>((intermediate_size + kThreads * kVec - 1) /
                            (kThreads * kVec)),
      static_cast<uint32_t>(gate.size(0)));
  torch::DeviceGuard device_guard(gate.device());
  deepseek_v4_shared_swiglu_pair_kernel<<<grid,
                                          kThreads,
                                          0,
                                          current_musa_stream(gate.device())>>>(
      gate.data_ptr<torch::BFloat16>(),
      up.data_ptr<torch::BFloat16>(),
      output.data_ptr<torch::BFloat16>(),
      intermediate_size,
      static_cast<float>(swiglu_limit));
  check_musa_kernel_launch("DeepSeek-V4 shared pair SwiGLU");
  return output;
}

}  // namespace xllm::kernel::musa
