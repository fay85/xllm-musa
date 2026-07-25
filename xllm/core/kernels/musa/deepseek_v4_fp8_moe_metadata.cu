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

// MUSA-only device metadata for Mate ragged FP8 MoE. This replaces the Torch
// composite chain (cumsum/where/index_copy/nonzero) used by the first bridge.
// Keeping route ids and expert padding in int32 avoids PrivateUse1 integer
// promotion and removes host synchronization from the prefill data path.

#include "device_guard.h"
#include <torch/torch.h>

#include "kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kMetadataBlock = 256;

void check_last_error(const char* stage) {
  const auto status = cudaGetLastError();
  TORCH_CHECK(status == cudaSuccess,
              "DeepSeek-V4 FP8 MoE ",
              stage,
              " kernel failed: ",
              cudaGetErrorString(status));
}

__global__ void build_padded_metadata_kernel(
    const int32_t* __restrict__ sorted_assignment,
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ padded_assignment,
    int32_t* __restrict__ m_indices,
    int64_t padded_m,
    int32_t num_experts,
    int32_t alignment_m) {
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= padded_m) {
    return;
  }

  int32_t route = -1;
  int32_t expert = -1;
  int32_t source_offset = 0;
  int32_t padded_offset = 0;
  for (int32_t expert_id = 0; expert_id < num_experts; ++expert_id) {
    const int32_t count = expert_counts[expert_id];
    const int32_t padded_count =
        (count + alignment_m - 1) & ~(alignment_m - 1);
    const int64_t row_in_expert = row - padded_offset;
    if (row_in_expert >= 0 && row_in_expert < count) {
      route = sorted_assignment[source_offset + row_in_expert];
      expert = expert_id;
      break;
    }
    if (row_in_expert >= count && row_in_expert < padded_count) {
      break;
    }
    source_offset += count;
    padded_offset += padded_count;
  }
  padded_assignment[row] = route;
  m_indices[row] = expert;
}

template <typename scalar_t>
__global__ void gather_padded_input_kernel(
    const scalar_t* __restrict__ input,
    const int32_t* __restrict__ padded_assignment,
    scalar_t* __restrict__ sorted_input,
    int64_t padded_m,
    int64_t hidden_size,
    int32_t topk) {
  const int64_t linear =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = padded_m * hidden_size;
  if (linear >= total) {
    return;
  }
  const int64_t row = linear / hidden_size;
  const int64_t column = linear - row * hidden_size;
  const int32_t route = padded_assignment[row];
  scalar_t value = static_cast<scalar_t>(0.0f);
  if (route >= 0) {
    const int64_t token = route / topk;
    value = input[token * hidden_size + column];
  }
  sorted_input[linear] = value;
}

template <typename scalar_t>
__global__ void restore_padded_output_kernel(
    const scalar_t* __restrict__ sorted_output,
    const int32_t* __restrict__ padded_assignment,
    scalar_t* __restrict__ output,
    int64_t padded_m,
    int64_t hidden_size,
    int64_t num_assignments) {
  const int64_t linear =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = padded_m * hidden_size;
  if (linear >= total) {
    return;
  }
  const int64_t row = linear / hidden_size;
  const int64_t column = linear - row * hidden_size;
  const int32_t route = padded_assignment[row];
  if (route >= 0 && route < num_assignments) {
    output[static_cast<int64_t>(route) * hidden_size + column] =
        sorted_output[linear];
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v4_fp8_moe_prepare(const torch::Tensor& input,
                            const torch::Tensor& sorted_assignment,
                            const torch::Tensor& expert_counts,
                            int64_t topk,
                            int64_t alignment_m,
                            int64_t max_padded_assignments) {
  TORCH_CHECK(input.defined() && input.dim() == 2 && input.is_contiguous());
  TORCH_CHECK(sorted_assignment.defined() && sorted_assignment.dim() == 1 &&
              sorted_assignment.is_contiguous());
  TORCH_CHECK(expert_counts.defined() && expert_counts.dim() == 1 &&
              expert_counts.is_contiguous());
  TORCH_CHECK(sorted_assignment.scalar_type() == torch::kInt32);
  TORCH_CHECK(expert_counts.scalar_type() == torch::kInt32);
  TORCH_CHECK(input.device() == sorted_assignment.device());
  TORCH_CHECK(input.device() == expert_counts.device());
  TORCH_CHECK(topk > 0);
  TORCH_CHECK(alignment_m == 128 || alignment_m == 256);
  TORCH_CHECK(max_padded_assignments > 0);

  const auto int_options = input.options().dtype(torch::kInt32);
  auto padded_assignment =
      torch::empty({max_padded_assignments}, int_options);
  auto m_indices = torch::empty({max_padded_assignments}, int_options);
  auto sorted_input = torch::empty(
      {max_padded_assignments, input.size(1)}, input.options());

  const XLLMOptionalDeviceGuard device_guard(at::device_of(input));
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t metadata_grid =
      (max_padded_assignments + kMetadataBlock - 1) / kMetadataBlock;
  build_padded_metadata_kernel<<<metadata_grid, kMetadataBlock, 0, stream>>>(
      sorted_assignment.data_ptr<int32_t>(),
      expert_counts.data_ptr<int32_t>(),
      padded_assignment.data_ptr<int32_t>(),
      m_indices.data_ptr<int32_t>(),
      max_padded_assignments,
      static_cast<int32_t>(expert_counts.numel()),
      static_cast<int32_t>(alignment_m));
  check_last_error("metadata");

  const int64_t values = max_padded_assignments * input.size(1);
  const int64_t gather_grid =
      (values + kMetadataBlock - 1) / kMetadataBlock;
  AT_DISPATCH_FLOATING_TYPES_AND2(
      torch::kHalf,
      torch::kBFloat16,
      input.scalar_type(),
      "deepseek_v4_fp8_moe_gather",
      [&] {
        gather_padded_input_kernel<scalar_t>
            <<<gather_grid, kMetadataBlock, 0, stream>>>(
                input.data_ptr<scalar_t>(),
                padded_assignment.data_ptr<int32_t>(),
                sorted_input.data_ptr<scalar_t>(),
                max_padded_assignments,
                input.size(1),
                static_cast<int32_t>(topk));
      });
  check_last_error("gather");
  return {sorted_input, padded_assignment, m_indices};
}

torch::Tensor deepseek_v4_fp8_moe_restore(
    const torch::Tensor& sorted_output,
    const torch::Tensor& padded_assignment,
    int64_t num_assignments) {
  TORCH_CHECK(sorted_output.defined() && sorted_output.dim() == 2 &&
              sorted_output.is_contiguous());
  TORCH_CHECK(padded_assignment.defined() && padded_assignment.dim() == 1 &&
              padded_assignment.is_contiguous());
  TORCH_CHECK(padded_assignment.scalar_type() == torch::kInt32);
  TORCH_CHECK(sorted_output.size(0) == padded_assignment.size(0));
  TORCH_CHECK(sorted_output.device() == padded_assignment.device());
  TORCH_CHECK(num_assignments > 0);

  auto output = torch::zeros(
      {num_assignments, sorted_output.size(1)}, sorted_output.options());
  const int64_t values = sorted_output.numel();
  const int64_t grid = (values + kMetadataBlock - 1) / kMetadataBlock;
  const XLLMOptionalDeviceGuard device_guard(
      at::device_of(sorted_output));
  const auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      torch::kHalf,
      torch::kBFloat16,
      sorted_output.scalar_type(),
      "deepseek_v4_fp8_moe_restore",
      [&] {
        restore_padded_output_kernel<scalar_t>
            <<<grid, kMetadataBlock, 0, stream>>>(
                sorted_output.data_ptr<scalar_t>(),
                padded_assignment.data_ptr<int32_t>(),
                output.data_ptr<scalar_t>(),
                sorted_output.size(0),
                sorted_output.size(1),
                num_assignments);
      });
  check_last_error("restore");
  return output;
}

}  // namespace xllm::kernel::musa
