/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

// MUSA-only DeepSeek-V4 wo_a decode GEMV.  This is the C++/MUSA equivalent of
// SGLang's TileLang m1_splitk implementation: two output rows share a block,
// while 128 lanes split the 4096-element reduction.  Keeping this in the MUSA
// directory avoids changing the CUDA implementation used by other vendors.

#include <torch/torch.h>

#include "kernels/cuda/device_guard.h"
#include "kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
namespace {

constexpr int64_t kInputSize = 4096;
constexpr int64_t kOutputSize = 1024;
constexpr int64_t kRowsPerBlock = 2;
constexpr int64_t kReduceThreads = 128;
constexpr int64_t kValuesPerLane = 8;
constexpr int64_t kChunks =
    kInputSize / (kReduceThreads * kValuesPerLane);

template <typename scalar_t>
__global__ void deepseek_v4_wo_a_m1_kernel(
    const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ weight,
    scalar_t* __restrict__ output) {
  const int64_t output_row =
      static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + threadIdx.x;
  const int64_t reduce_lane = threadIdx.y;
  float sum = 0.0f;

#pragma unroll
  for (int64_t chunk = 0; chunk < kChunks; ++chunk) {
    const int64_t begin =
        chunk * kReduceThreads * kValuesPerLane +
        reduce_lane * kValuesPerLane;
    // The production SGLang TileLang kernel uses one 16-byte load for the
    // eight BF16 values in this inner loop.  Keep the same aligned load shape
    // here; the contract guarantees that begin and every weight row are
    // 16-byte aligned.
    const uint4 input_vec =
        *reinterpret_cast<const uint4*>(input + begin);
    const uint4 weight_vec = *reinterpret_cast<const uint4*>(
        weight + output_row * kInputSize + begin);
    const auto* input_values =
        reinterpret_cast<const at::BFloat16*>(&input_vec);
    const auto* weight_values =
        reinterpret_cast<const at::BFloat16*>(&weight_vec);
#pragma unroll
    for (int64_t item = 0; item < kValuesPerLane; ++item) {
      sum += static_cast<float>(input_values[item]) *
             static_cast<float>(weight_values[item]);
    }
  }

  __shared__ float partial[kRowsPerBlock][kReduceThreads];
  partial[threadIdx.x][reduce_lane] = sum;
  __syncthreads();

#pragma unroll
  for (int64_t stride = kReduceThreads / 2; stride > 0; stride >>= 1) {
    if (reduce_lane < stride) {
      partial[threadIdx.x][reduce_lane] +=
          partial[threadIdx.x][reduce_lane + stride];
    }
    __syncthreads();
  }

  if (reduce_lane == 0) {
    output[output_row] = static_cast<scalar_t>(partial[threadIdx.x][0]);
  }
}

bool matches_wo_a_m1_contract(const torch::Tensor& input,
                              const torch::Tensor& weight) {
  return input.defined() && weight.defined() && !input.device().is_cpu() &&
         input.device() == weight.device() &&
         input.scalar_type() == torch::kBFloat16 &&
         weight.scalar_type() == torch::kBFloat16 && input.dim() == 3 &&
         weight.dim() == 3 && input.size(0) == 1 && input.size(1) == 1 &&
         input.size(2) == kInputSize && weight.size(0) == 1 &&
         weight.size(1) == kOutputSize && weight.size(2) == kInputSize &&
         input.is_contiguous() && weight.is_contiguous();
}

}  // namespace

torch::Tensor deepseek_v4_wo_a_m1(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const std::optional<torch::Tensor>& output) {
  if (!matches_wo_a_m1_contract(input, weight)) {
    return torch::Tensor();
  }

  torch::Tensor result;
  if (output.has_value() && output->defined()) {
    if (output->device() != input.device() ||
        output->scalar_type() != torch::kBFloat16 || output->dim() != 3 ||
        output->size(0) != 1 || output->size(1) != 1 ||
        output->size(2) != kOutputSize || !output->is_contiguous()) {
      return torch::Tensor();
    }
    result = *output;
  } else {
    result = torch::empty({1, 1, kOutputSize}, input.options());
  }

  const XLLMOptionalDeviceGuard device_guard(at::device_of(input));
  const dim3 grid(kOutputSize / kRowsPerBlock);
  const dim3 block(kRowsPerBlock, kReduceThreads);
  deepseek_v4_wo_a_m1_kernel<at::BFloat16>
      <<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
          input.data_ptr<at::BFloat16>(),
          weight.data_ptr<at::BFloat16>(),
          result.data_ptr<at::BFloat16>());
  const cudaError_t status = cudaGetLastError();
  CHECK(status == cudaSuccess)
      << "DeepSeek-V4 wo_a M=1 kernel failed: "
      << cudaGetErrorString(status);
  return result;
}

}  // namespace xllm::kernel::musa
