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

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "kernels/cuda/device_guard.h"
#include "kernels/cuda/fp8_quant_utils.cuh"
#include "kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kMetadataBlock = 256;
constexpr int32_t kQuantBlock = 128;
constexpr int32_t kWarpSize = 32;
constexpr float kFp8Max = 448.0f;

void check_last_error(const char* stage) {
  const cudaError_t status = cudaGetLastError();
  CHECK(status == cudaSuccess)
      << "DeepSeek-V4 FP8 MoE " << stage
      << " kernel failed: " << cudaGetErrorString(status);
}

__global__ void build_padded_metadata_kernel(
    const int32_t* __restrict__ sorted_assignment,
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ padded_assignment,
    int32_t* __restrict__ m_indices,
    int32_t* __restrict__ route_to_padded,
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
    const int32_t padded_count = (count + alignment_m - 1) & ~(alignment_m - 1);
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
  if (route_to_padded != nullptr && route >= 0) {
    route_to_padded[route] = static_cast<int32_t>(row);
  }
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
__global__ void token_blockwise_fp8_scatter_kernel(
    const scalar_t* __restrict__ input,
    const int32_t* __restrict__ route_to_padded,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int64_t num_tokens,
    int64_t hidden_size,
    int64_t blocks_per_row,
    int32_t topk) {
  const int64_t token = blockIdx.x;
  const int64_t block = blockIdx.y;
  if (token >= num_tokens || block >= blocks_per_row) {
    return;
  }

  const int32_t tid = threadIdx.x;
  const int64_t column = block * kQuantBlock + tid;
  const float value =
      column < hidden_size
          ? static_cast<float>(input[token * hidden_size + column])
          : 0.0f;
  float max_abs = fabsf(value);

#pragma unroll
  for (int32_t delta = kWarpSize / 2; delta > 0; delta >>= 1) {
    max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffffu, max_abs, delta));
  }

  __shared__ float warp_max[kQuantBlock / kWarpSize];
  __shared__ float block_scale;
  const int32_t lane = tid % kWarpSize;
  const int32_t warp = tid / kWarpSize;
  if (lane == 0) {
    warp_max[warp] = max_abs;
  }
  __syncthreads();

  if (warp == 0) {
    max_abs = lane < kQuantBlock / kWarpSize ? warp_max[lane] : 0.0f;
#pragma unroll
    for (int32_t delta = kWarpSize / 2; delta > 0; delta >>= 1) {
      max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffffu, max_abs, delta));
    }
    if (lane == 0) {
      const float raw_scale = fmaxf(max_abs / kFp8Max, 1.0e-4f);
      block_scale = exp2f(ceilf(log2f(raw_scale)));
    }
  }
  __syncthreads();

  const auto quantized = cuda::scaled_fp8_conversion<true, c10::Float8_e4m3fn>(
      value, 1.0f / block_scale);
  const int64_t route_base = token * topk;
  for (int32_t route_slot = 0; route_slot < topk; ++route_slot) {
    const int32_t dst = route_to_padded[route_base + route_slot];
    if (dst < 0) {
      continue;
    }
    if (tid == 0) {
      scales[static_cast<int64_t>(dst) * blocks_per_row + block] = block_scale;
    }
    if (column < hidden_size) {
      output[static_cast<int64_t>(dst) * hidden_size + column] = quantized;
    }
  }
}

struct QuantPrepareWorkspaceKey {
  int32_t device = -1;
  int32_t dtype = 0;
  int64_t hidden_size = 0;

  bool operator==(const QuantPrepareWorkspaceKey& other) const {
    return device == other.device && dtype == other.dtype &&
           hidden_size == other.hidden_size;
  }
};

struct QuantPrepareWorkspaceKeyHash {
  size_t operator()(const QuantPrepareWorkspaceKey& key) const {
    size_t seed = static_cast<size_t>(key.device + 1);
    seed ^= static_cast<size_t>(key.dtype) + 0x9e3779b97f4a7c15ULL +
            (seed << 6) + (seed >> 2);
    seed ^= static_cast<size_t>(key.hidden_size) + 0x9e3779b97f4a7c15ULL +
            (seed << 6) + (seed >> 2);
    return seed;
  }
};

struct QuantPrepareWorkspace {
  int64_t capacity_rows = 0;
  int64_t capacity_routes = 0;
  torch::Tensor input_fp8;
  torch::Tensor input_scale;
  torch::Tensor padded_assignment;
  torch::Tensor m_indices;
  torch::Tensor route_to_padded;
};

struct SwigluQuantWorkspaceKey {
  int32_t device = -1;
  int32_t dtype = 0;
  int64_t hidden_size = 0;

  bool operator==(const SwigluQuantWorkspaceKey& other) const {
    return device == other.device && dtype == other.dtype &&
           hidden_size == other.hidden_size;
  }
};

struct SwigluQuantWorkspaceKeyHash {
  size_t operator()(const SwigluQuantWorkspaceKey& key) const {
    size_t seed = static_cast<size_t>(key.device + 1);
    seed ^= static_cast<size_t>(key.dtype) + 0x9e3779b97f4a7c15ULL +
            (seed << 6) + (seed >> 2);
    seed ^= static_cast<size_t>(key.hidden_size) + 0x9e3779b97f4a7c15ULL +
            (seed << 6) + (seed >> 2);
    return seed;
  }
};

struct SwigluQuantWorkspace {
  int64_t capacity_rows = 0;
  torch::Tensor output;
  torch::Tensor scale;
};

QuantPrepareWorkspace& get_quant_prepare_workspace(const torch::Tensor& input,
                                                   int64_t rows,
                                                   int64_t routes) {
  static thread_local std::unordered_map<QuantPrepareWorkspaceKey,
                                         QuantPrepareWorkspace,
                                         QuantPrepareWorkspaceKeyHash>
      workspaces;
  const QuantPrepareWorkspaceKey key{input.device().index(),
                                     static_cast<int32_t>(input.scalar_type()),
                                     input.size(1)};
  auto& workspace = workspaces[key];
  if (workspace.capacity_rows < rows || !workspace.input_fp8.defined()) {
    const int64_t capacity = std::max<int64_t>(
        rows, workspace.capacity_rows > 0 ? workspace.capacity_rows * 2 : 1);
    const int64_t scale_cols = (input.size(1) + kQuantBlock - 1) / kQuantBlock;
    workspace.capacity_rows = capacity;
    workspace.input_fp8 =
        torch::empty({capacity, input.size(1)},
                     input.options().dtype(torch::kFloat8_e4m3fn));
    workspace.input_scale = torch::empty(
        {capacity, scale_cols}, input.options().dtype(torch::kFloat32));
    workspace.padded_assignment =
        torch::empty({capacity}, input.options().dtype(torch::kInt32));
    workspace.m_indices =
        torch::empty({capacity}, input.options().dtype(torch::kInt32));
  }
  if (workspace.capacity_routes < routes ||
      !workspace.route_to_padded.defined()) {
    const int64_t capacity = std::max<int64_t>(
        routes,
        workspace.capacity_routes > 0 ? workspace.capacity_routes * 2 : 1);
    workspace.capacity_routes = capacity;
    workspace.route_to_padded =
        torch::empty({capacity}, input.options().dtype(torch::kInt32));
  }
  return workspace;
}

SwigluQuantWorkspace& get_swiglu_quant_workspace(const torch::Tensor& gate_up,
                                                 int64_t rows,
                                                 int64_t hidden_size,
                                                 int64_t scale_cols) {
  static thread_local std::unordered_map<SwigluQuantWorkspaceKey,
                                         SwigluQuantWorkspace,
                                         SwigluQuantWorkspaceKeyHash>
      workspaces;
  const SwigluQuantWorkspaceKey key{gate_up.device().index(),
                                    static_cast<int32_t>(gate_up.scalar_type()),
                                    hidden_size};
  auto& workspace = workspaces[key];
  if (workspace.capacity_rows < rows || !workspace.output.defined() ||
      !workspace.scale.defined()) {
    const int64_t capacity = std::max<int64_t>(
        rows, workspace.capacity_rows > 0 ? workspace.capacity_rows * 2 : 1);
    workspace.capacity_rows = capacity;
    workspace.output =
        torch::empty({capacity, hidden_size},
                     gate_up.options().dtype(torch::kFloat8_e4m3fn));
    workspace.scale = torch::empty({capacity, scale_cols},
                                   gate_up.options().dtype(torch::kFloat32));
  }
  return workspace;
}

template <typename scalar_t>
__global__ void swiglu_blockwise_fp8_quant_kernel(
    const scalar_t* __restrict__ gate_up,
    const int32_t* __restrict__ ragged_tokens_info,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int64_t rows,
    int64_t hidden_size,
    int64_t blocks_per_row,
    float swiglu_limit) {
  const int64_t row = blockIdx.x;
  const int64_t block = blockIdx.y;
  if (row >= rows || block >= blocks_per_row || ragged_tokens_info[row] < 0) {
    return;
  }

  const int32_t tid = threadIdx.x;
  const int64_t column = block * kQuantBlock + tid;
  float value = 0.0f;
  if (column < hidden_size) {
    const int64_t input_offset = row * hidden_size * 2 + column;
    float gate = static_cast<float>(gate_up[input_offset]);
    float up = static_cast<float>(gate_up[input_offset + hidden_size]);
    if (swiglu_limit > 0.0f) {
      gate = fminf(gate, swiglu_limit);
      up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
    }
    // Match the existing split path: active() stores BF16/FP16 before the
    // blockwise quantizer reads the value back as FP32.
    const scalar_t rounded =
        static_cast<scalar_t>(gate / (1.0f + expf(-gate)) * up);
    value = static_cast<float>(rounded);
  }
  float max_abs = fabsf(value);

#pragma unroll
  for (int32_t delta = kWarpSize / 2; delta > 0; delta >>= 1) {
    max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffffu, max_abs, delta));
  }

  __shared__ float warp_max[kQuantBlock / kWarpSize];
  __shared__ float block_scale;
  const int32_t lane = tid % kWarpSize;
  const int32_t warp = tid / kWarpSize;
  if (lane == 0) {
    warp_max[warp] = max_abs;
  }
  __syncthreads();

  if (warp == 0) {
    max_abs = lane < kQuantBlock / kWarpSize ? warp_max[lane] : 0.0f;
#pragma unroll
    for (int32_t delta = kWarpSize / 2; delta > 0; delta >>= 1) {
      max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffffu, max_abs, delta));
    }
    if (lane == 0) {
      const float raw_scale = fmaxf(max_abs / kFp8Max, 1.0e-4f);
      block_scale = exp2f(ceilf(log2f(raw_scale)));
      scales[row * blocks_per_row + block] = block_scale;
    }
  }
  __syncthreads();

  if (column < hidden_size) {
    output[row * hidden_size + column] =
        cuda::scaled_fp8_conversion<true, c10::Float8_e4m3fn>(
            value, 1.0f / block_scale);
  }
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

template <typename scalar_t, typename weight_t>
__global__ void restore_combine_kernel(
    const scalar_t* __restrict__ sorted_output,
    const int32_t* __restrict__ route_to_padded,
    const weight_t* __restrict__ topk_weights,
    scalar_t* __restrict__ output,
    int64_t num_tokens,
    int64_t hidden_size,
    int32_t topk) {
  const int64_t token = blockIdx.x;
  if (token >= num_tokens) {
    return;
  }
  for (int64_t column = threadIdx.x; column < hidden_size;
       column += blockDim.x) {
    float value = 0.0f;
#pragma unroll
    for (int32_t slot = 0; slot < topk; ++slot) {
      const int64_t route = token * topk + slot;
      const int32_t row = route_to_padded[route];
      if (row >= 0) {
        value += static_cast<float>(topk_weights[route]) *
                 static_cast<float>(
                     sorted_output[static_cast<int64_t>(row) * hidden_size +
                                   column]);
      }
    }
    output[token * hidden_size + column] = static_cast<scalar_t>(value);
  }
}

template <typename scalar_t, typename weight_t>
void launch_restore_combine(const torch::Tensor& sorted_output,
                            const torch::Tensor& route_to_padded,
                            const torch::Tensor& topk_weights,
                            torch::Tensor& output,
                            cudaStream_t stream) {
  restore_combine_kernel<scalar_t, weight_t>
      <<<topk_weights.size(0), kMetadataBlock, 0, stream>>>(
          sorted_output.data_ptr<scalar_t>(),
          route_to_padded.data_ptr<int32_t>(),
          topk_weights.data_ptr<weight_t>(),
          output.data_ptr<scalar_t>(),
          topk_weights.size(0),
          sorted_output.size(1),
          static_cast<int32_t>(topk_weights.size(1)));
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v4_fp8_moe_prepare(const torch::Tensor& input,
                            const torch::Tensor& sorted_assignment,
                            const torch::Tensor& expert_counts,
                            int64_t topk,
                            int64_t alignment_m,
                            int64_t max_padded_assignments) {
  CHECK(input.defined() && input.dim() == 2 && input.is_contiguous());
  CHECK(sorted_assignment.defined() && sorted_assignment.dim() == 1 &&
        sorted_assignment.is_contiguous());
  CHECK(expert_counts.defined() && expert_counts.dim() == 1 &&
        expert_counts.is_contiguous());
  CHECK(sorted_assignment.scalar_type() == torch::kInt32);
  CHECK(expert_counts.scalar_type() == torch::kInt32);
  CHECK(input.device() == sorted_assignment.device());
  CHECK(input.device() == expert_counts.device());
  CHECK(topk > 0);
  CHECK(alignment_m == 128 || alignment_m == 256);
  CHECK(max_padded_assignments > 0);

  const auto int_options = input.options().dtype(torch::kInt32);
  auto padded_assignment = torch::empty({max_padded_assignments}, int_options);
  auto m_indices = torch::empty({max_padded_assignments}, int_options);
  auto sorted_input =
      torch::empty({max_padded_assignments, input.size(1)}, input.options());

  const XLLMOptionalDeviceGuard device_guard(at::device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t metadata_grid =
      (max_padded_assignments + kMetadataBlock - 1) / kMetadataBlock;
  build_padded_metadata_kernel<<<metadata_grid, kMetadataBlock, 0, stream>>>(
      sorted_assignment.data_ptr<int32_t>(),
      expert_counts.data_ptr<int32_t>(),
      padded_assignment.data_ptr<int32_t>(),
      m_indices.data_ptr<int32_t>(),
      nullptr,
      max_padded_assignments,
      static_cast<int32_t>(expert_counts.numel()),
      static_cast<int32_t>(alignment_m));
  check_last_error("metadata");

  const int64_t values = max_padded_assignments * input.size(1);
  const int64_t gather_grid = (values + kMetadataBlock - 1) / kMetadataBlock;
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

std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
deepseek_v4_fp8_moe_quant_prepare(const torch::Tensor& input,
                                  const torch::Tensor& sorted_assignment,
                                  const torch::Tensor& expert_counts,
                                  int64_t topk,
                                  int64_t alignment_m,
                                  int64_t max_padded_assignments) {
  CHECK(input.defined() && input.dim() == 2 && input.is_contiguous());
  CHECK(sorted_assignment.defined() && sorted_assignment.dim() == 1 &&
        sorted_assignment.is_contiguous());
  CHECK(expert_counts.defined() && expert_counts.dim() == 1 &&
        expert_counts.is_contiguous());
  CHECK(sorted_assignment.scalar_type() == torch::kInt32);
  CHECK(expert_counts.scalar_type() == torch::kInt32);
  CHECK(input.device() == sorted_assignment.device());
  CHECK(input.device() == expert_counts.device());
  CHECK(input.size(1) > 0 && input.size(1) % kQuantBlock == 0);
  CHECK(topk > 0);
  CHECK(alignment_m == 128 || alignment_m == 256);
  CHECK(max_padded_assignments > 0);

  const int64_t num_assignments = input.size(0) * topk;
  auto& workspace = get_quant_prepare_workspace(
      input, max_padded_assignments, num_assignments);
  auto input_fp8 = workspace.input_fp8.narrow(0, 0, max_padded_assignments);
  auto input_scale = workspace.input_scale.narrow(0, 0, max_padded_assignments);
  auto padded_assignment =
      workspace.padded_assignment.narrow(0, 0, max_padded_assignments);
  auto m_indices = workspace.m_indices.narrow(0, 0, max_padded_assignments);
  auto route_to_padded =
      workspace.route_to_padded.narrow(0, 0, num_assignments);

  const XLLMOptionalDeviceGuard device_guard(at::device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const cudaError_t route_init_status =
      cudaMemsetAsync(route_to_padded.data_ptr<int32_t>(),
                      0xff,
                      route_to_padded.numel() * sizeof(int32_t),
                      stream);
  CHECK(route_init_status == cudaSuccess)
      << "DeepSeek-V4 FP8 MoE route metadata initialization failed: "
      << cudaGetErrorString(route_init_status);
  const int64_t metadata_grid =
      (max_padded_assignments + kMetadataBlock - 1) / kMetadataBlock;
  build_padded_metadata_kernel<<<metadata_grid, kMetadataBlock, 0, stream>>>(
      sorted_assignment.data_ptr<int32_t>(),
      expert_counts.data_ptr<int32_t>(),
      padded_assignment.data_ptr<int32_t>(),
      m_indices.data_ptr<int32_t>(),
      route_to_padded.data_ptr<int32_t>(),
      max_padded_assignments,
      static_cast<int32_t>(expert_counts.numel()),
      static_cast<int32_t>(alignment_m));
  check_last_error("quant metadata");

  const int64_t scale_cols = input.size(1) / kQuantBlock;
  const cudaError_t scale_init_status =
      cudaMemsetAsync(input_scale.data_ptr<float>(),
                      0,
                      input_scale.numel() * sizeof(float),
                      stream);
  CHECK(scale_init_status == cudaSuccess)
      << "DeepSeek-V4 FP8 MoE scale initialization failed: "
      << cudaGetErrorString(scale_init_status);
  const dim3 grid(input.size(0), scale_cols);
  const dim3 block(kQuantBlock);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      torch::kHalf,
      torch::kBFloat16,
      input.scalar_type(),
      "deepseek_v4_fp8_moe_quant_prepare",
      [&] {
        token_blockwise_fp8_scatter_kernel<scalar_t>
            <<<grid, block, 0, stream>>>(
                input.data_ptr<scalar_t>(),
                route_to_padded.data_ptr<int32_t>(),
                input_fp8.data_ptr<c10::Float8_e4m3fn>(),
                input_scale.data_ptr<float>(),
                input.size(0),
                input.size(1),
                scale_cols,
                static_cast<int32_t>(topk));
      });
  check_last_error("quant gather");
  return {
      input_fp8, input_scale, padded_assignment, m_indices, route_to_padded};
}

std::tuple<torch::Tensor, torch::Tensor> deepseek_v4_fp8_moe_swiglu_quantize(
    const torch::Tensor& gate_up,
    const torch::Tensor& ragged_tokens_info,
    double swiglu_limit) {
  CHECK(gate_up.defined() && gate_up.dim() == 2 && gate_up.is_contiguous());
  CHECK(gate_up.scalar_type() == torch::kBFloat16 ||
        gate_up.scalar_type() == torch::kFloat16);
  CHECK(gate_up.size(1) > 0 && gate_up.size(1) % (2 * kQuantBlock) == 0);
  CHECK(ragged_tokens_info.defined() && ragged_tokens_info.dim() == 1 &&
        ragged_tokens_info.is_contiguous());
  CHECK(ragged_tokens_info.scalar_type() == torch::kInt32);
  CHECK(gate_up.size(0) == ragged_tokens_info.size(0));
  CHECK(gate_up.device() == ragged_tokens_info.device());

  const int64_t rows = gate_up.size(0);
  const int64_t hidden_size = gate_up.size(1) / 2;
  const int64_t scale_cols = hidden_size / kQuantBlock;
  auto& workspace =
      get_swiglu_quant_workspace(gate_up, rows, hidden_size, scale_cols);
  auto output = workspace.output.narrow(0, 0, rows);
  auto scale = workspace.scale.narrow(0, 0, rows);
  if (rows == 0) {
    return {output, scale};
  }

  float limit = static_cast<float>(swiglu_limit);
  if (!std::isfinite(limit) || limit >= 1000000.0f) {
    limit = 0.0f;
  }
  const XLLMOptionalDeviceGuard device_guard(at::device_of(gate_up));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(rows, scale_cols);
  const dim3 block(kQuantBlock);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      torch::kHalf,
      torch::kBFloat16,
      gate_up.scalar_type(),
      "deepseek_v4_fp8_moe_swiglu_quantize",
      [&] {
        swiglu_blockwise_fp8_quant_kernel<scalar_t>
            <<<grid, block, 0, stream>>>(gate_up.data_ptr<scalar_t>(),
                                         ragged_tokens_info.data_ptr<int32_t>(),
                                         output.data_ptr<c10::Float8_e4m3fn>(),
                                         scale.data_ptr<float>(),
                                         rows,
                                         hidden_size,
                                         scale_cols,
                                         limit);
      });
  check_last_error("SwiGLU quant");
  return {output, scale};
}

torch::Tensor deepseek_v4_fp8_moe_restore(
    const torch::Tensor& sorted_output,
    const torch::Tensor& padded_assignment,
    int64_t num_assignments) {
  CHECK(sorted_output.defined() && sorted_output.dim() == 2 &&
        sorted_output.is_contiguous());
  CHECK(padded_assignment.defined() && padded_assignment.dim() == 1 &&
        padded_assignment.is_contiguous());
  CHECK(padded_assignment.scalar_type() == torch::kInt32);
  CHECK(sorted_output.size(0) == padded_assignment.size(0));
  CHECK(sorted_output.device() == padded_assignment.device());
  CHECK(num_assignments > 0);

  auto output = torch::zeros({num_assignments, sorted_output.size(1)},
                             sorted_output.options());
  const int64_t values = sorted_output.numel();
  const int64_t grid = (values + kMetadataBlock - 1) / kMetadataBlock;
  const XLLMOptionalDeviceGuard device_guard(at::device_of(sorted_output));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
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

torch::Tensor deepseek_v4_fp8_moe_restore_combine(
    const torch::Tensor& sorted_output,
    const torch::Tensor& route_to_padded,
    const torch::Tensor& topk_weights) {
  CHECK(sorted_output.defined() && sorted_output.dim() == 2 &&
        sorted_output.is_contiguous());
  CHECK(route_to_padded.defined() && route_to_padded.dim() == 1 &&
        route_to_padded.is_contiguous());
  CHECK(route_to_padded.scalar_type() == torch::kInt32);
  CHECK(topk_weights.defined() && topk_weights.dim() == 2 &&
        topk_weights.is_contiguous());
  CHECK(topk_weights.scalar_type() == torch::kFloat32 ||
        topk_weights.scalar_type() == torch::kFloat16 ||
        topk_weights.scalar_type() == torch::kBFloat16);
  CHECK(sorted_output.device() == route_to_padded.device());
  CHECK(sorted_output.device() == topk_weights.device());
  CHECK(route_to_padded.numel() == topk_weights.numel());

  auto output = torch::empty(
      {topk_weights.size(0), sorted_output.size(1)}, sorted_output.options());
  const XLLMOptionalDeviceGuard device_guard(at::device_of(sorted_output));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      torch::kHalf,
      torch::kBFloat16,
      sorted_output.scalar_type(),
      "deepseek_v4_fp8_moe_restore_combine_output",
      [&] {
        if (topk_weights.scalar_type() == torch::kFloat32) {
          launch_restore_combine<scalar_t, float>(
              sorted_output, route_to_padded, topk_weights, output, stream);
        } else if (topk_weights.scalar_type() == torch::kFloat16) {
          launch_restore_combine<scalar_t, c10::Half>(
              sorted_output, route_to_padded, topk_weights, output, stream);
        } else {
          launch_restore_combine<scalar_t, c10::BFloat16>(
              sorted_output, route_to_padded, topk_weights, output, stream);
        }
      });
  check_last_error("restore combine");
  return output;
}

}  // namespace xllm::kernel::musa
