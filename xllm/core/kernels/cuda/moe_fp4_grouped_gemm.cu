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

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <torch/cuda.h>
#include <tvm/ffi/extra/stl.h>

#if defined(XLLM_TORCH_MUSA)
#include <torch_musa/csrc/core/MUSAStream.h>
#endif

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cctype>
#include <algorithm>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#include "cuda_ops_api.h"
#include "device_utils.cuh"
#include "utils.h"

namespace xllm::kernel::cuda {
namespace {

constexpr int32_t kBlockSize = 256;

cudaStream_t current_grouped_fp4_stream() {
#if defined(XLLM_TORCH_MUSA)
  return c10::musa::getCurrentMUSAStream().stream();
#else
  return at::cuda::getCurrentCUDAStream();
#endif
}

bool use_serial_grouped_fp4_reference() {
  const char* env =
      std::getenv("XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_SERIAL");
  return env != nullptr && std::string(env) != "0" &&
         std::string(env) != "false" && std::string(env) != "FALSE";
}

bool env_flag_enabled(const char* name, bool default_value = false) {
  const char* env = std::getenv(name);
  if (env == nullptr) {
    return default_value;
  }
  const std::string value(env);
  return value != "0" && value != "false" && value != "FALSE";
}

int64_t env_int64(const char* name, int64_t default_value) {
  const char* env = std::getenv(name);
  if (env == nullptr || std::string(env).empty()) {
    return default_value;
  }
  char* end = nullptr;
  const int64_t value = std::strtoll(env, &end, 10);
  return end == env ? default_value : value;
}

bool mate8_token_eligible(int64_t num_tokens) {
  if (!env_flag_enabled("XLLM_FP4_MOE_OPS_MATE_8BIT", true)) {
    return false;
  }
  const int64_t min_tokens =
      env_int64("XLLM_FP4_MOE_OPS_MATE_8BIT_MIN_TOKENS", 64);
  const int64_t max_tokens =
      env_int64("XLLM_FP4_MOE_OPS_MATE_8BIT_MAX_TOKENS", 0);
  return (min_tokens <= 0 || num_tokens >= min_tokens) &&
         (max_tokens <= 0 || num_tokens <= max_tokens);
}

std::string grouped_fp4_backend() {
  const char* env = std::getenv("XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_BACKEND");
  if (env == nullptr) {
    return "mate";
  }
  std::string backend(env);
  std::transform(backend.begin(), backend.end(), backend.begin(), ::tolower);
  return backend;
}

bool use_flashinfer_grouped_fp4_backend() {
  const std::string backend = grouped_fp4_backend();
  return backend == "flashinfer" || backend == "trtllm";
}

bool use_mutlass_grouped_fp4_backend() {
  const std::string backend = grouped_fp4_backend();
  return backend == "mutlass" || backend == "mate";
}

std::string mate_grouped_fp4_uri() {
  const char* env = std::getenv("XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_URI");
  if (env == nullptr || std::string(env).empty()) {
    return "fp4_moe_ops";
  }
  return std::string(env);
}

std::string mate_grouped_fp4_func() {
  const char* env = std::getenv("XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_FUNC");
  if (env == nullptr || std::string(env).empty()) {
    return "fp4_grouped_moe";
  }
  return std::string(env);
}

void handle_mutlass_fallback(const std::string& reason) {
  if (env_flag_enabled("XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_STRICT")) {
    CHECK(false) << "MUTLASS FP4 grouped MoE backend unavailable: " << reason;
  }
  static std::once_flag once;
  std::call_once(once, [&reason]() {
    LOG(WARNING) << "MUTLASS FP4 grouped MoE backend fallback: " << reason
                 << ". Internal xLLM FP4 grouped kernel will be used.";
  });
}

void handle_flashinfer_fallback(const std::string& reason) {
  if (env_flag_enabled("XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_STRICT")) {
    CHECK(false) << "FlashInfer/TRTLLM FP4 grouped MoE backend unavailable: "
                 << reason;
  }
  static std::once_flag once;
  std::call_once(once, [&reason]() {
    LOG(WARNING)
        << "FlashInfer/TRTLLM FP4 grouped MoE backend fallback: " << reason
        << ". Internal xLLM FP4 grouped kernel will be used.";
  });
}

ffi::Optional<ffi::Function> try_get_tvm_function(const std::string& uri,
                                                  const std::string& func_name,
                                                  std::string* reason) {
  const char* ops_path = std::getenv("FLASHINFER_OPS_PATH");
  if (ops_path == nullptr || std::string(ops_path).empty()) {
    if (reason != nullptr) {
      *reason = "FLASHINFER_OPS_PATH is not set";
    }
    return ffi::Optional<ffi::Function>();
  }

  const std::string so_path = path_to_uri_so_lib(uri);
  std::ifstream so_file(so_path);
  if (!so_file.good()) {
    if (reason != nullptr) {
      *reason = "TVM-FFI module is missing: " + so_path;
    }
    return ffi::Optional<ffi::Function>();
  }

  try {
    auto func_opt = get_module(uri)->GetFunction(func_name);
    if (!func_opt.defined()) {
      if (reason != nullptr) {
        *reason = "TVM-FFI function " + func_name +
                  " is not exported by module " + so_path;
      }
      return ffi::Optional<ffi::Function>();
    }
    return func_opt;
  } catch (const std::exception& ex) {
    if (reason != nullptr) {
      *reason = "failed to load TVM-FFI function " + uri + "::" + func_name +
                ": " + ex.what();
    }
    return ffi::Optional<ffi::Function>();
  }
}

__global__ void XLLM_KERNEL_ATTR(kBlockSize)
    count_grouped_fp4_assignments_kernel(
        const int32_t* __restrict__ local_expert_ids,
        int32_t* __restrict__ expert_counts,
        int64_t num_assignments) {
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < num_assignments;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int32_t expert = local_expert_ids[idx];
    if (expert >= 0) {
      atomicAdd(expert_counts + expert, 1);
    }
  }
}

__global__ void XLLM_KERNEL_ATTR(kBlockSize)
    build_grouped_fp4_metadata_kernel(
        const int32_t* __restrict__ expert_counts,
        int32_t* __restrict__ expert_offsets,
        int32_t* __restrict__ blockscale_offsets,
        int32_t* __restrict__ write_offsets,
        int32_t* __restrict__ problem_sizes1,
        int32_t* __restrict__ problem_sizes2,
        int32_t num_experts,
        int32_t hidden_size,
        int32_t local_intermediate_size) {
  if (blockIdx.x != 0 || threadIdx.x != 0) {
    return;
  }

  int32_t token_offset = 0;
  int32_t scale_offset = 0;
  for (int32_t expert = 0; expert < num_experts; ++expert) {
    const int32_t count = expert_counts[expert];
    expert_offsets[expert] = token_offset;
    blockscale_offsets[expert] = scale_offset;
    write_offsets[expert] = token_offset;

    problem_sizes1[expert * 3 + 0] = count;
    problem_sizes1[expert * 3 + 1] = local_intermediate_size * 2;
    problem_sizes1[expert * 3 + 2] = hidden_size;
    problem_sizes2[expert * 3 + 0] = count;
    problem_sizes2[expert * 3 + 1] = hidden_size;
    problem_sizes2[expert * 3 + 2] = local_intermediate_size;

    token_offset += count;
    scale_offset += static_cast<int32_t>(ceil_div(count, 128) * 128);
  }
  expert_offsets[num_experts] = token_offset;
  blockscale_offsets[num_experts] = scale_offset;
}

__global__ void XLLM_KERNEL_ATTR(kBlockSize)
    fill_grouped_fp4_assignments_kernel(
        const int32_t* __restrict__ local_expert_ids,
        int32_t* __restrict__ write_offsets,
        int32_t* __restrict__ assignment_indices,
        int64_t num_assignments) {
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < num_assignments;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int32_t expert = local_expert_ids[idx];
    if (expert >= 0) {
      const int32_t dst = atomicAdd(write_offsets + expert, 1);
      assignment_indices[dst] = static_cast<int32_t>(idx);
    }
  }
}

struct GroupedFp4Metadata {
  torch::Tensor expert_counts;
  torch::Tensor expert_offsets;
  torch::Tensor blockscale_offsets;
  torch::Tensor assignment_indices;
  torch::Tensor problem_sizes1;
  torch::Tensor problem_sizes2;
};

GroupedFp4Metadata build_grouped_fp4_metadata(
    const torch::Tensor& local_expert_ids,
    int64_t num_experts,
    int64_t hidden_size,
    int64_t local_intermediate_size) {
  auto ids = local_expert_ids.contiguous();
  const int64_t num_assignments = ids.numel();
  const auto int_options = ids.options().dtype(torch::kInt32);

  GroupedFp4Metadata metadata;
  metadata.expert_counts = torch::zeros({num_experts}, int_options);
  metadata.expert_offsets = torch::empty({num_experts + 1}, int_options);
  metadata.blockscale_offsets = torch::empty({num_experts + 1}, int_options);
  metadata.assignment_indices = torch::empty({num_assignments}, int_options);
  metadata.problem_sizes1 = torch::empty({num_experts, 3}, int_options);
  metadata.problem_sizes2 = torch::empty({num_experts, 3}, int_options);
  auto write_offsets = torch::empty({num_experts}, int_options);

  if (num_assignments == 0 || num_experts == 0) {
    return metadata;
  }

  const cudaStream_t stream = current_grouped_fp4_stream();
  const int64_t blocks = (num_assignments + kBlockSize - 1) / kBlockSize;
  count_grouped_fp4_assignments_kernel<<<static_cast<unsigned int>(blocks),
                                         kBlockSize,
                                         0,
                                         stream>>>(
      ids.data_ptr<int32_t>(),
      metadata.expert_counts.data_ptr<int32_t>(),
      num_assignments);
  build_grouped_fp4_metadata_kernel<<<1, kBlockSize, 0, stream>>>(
      metadata.expert_counts.data_ptr<int32_t>(),
      metadata.expert_offsets.data_ptr<int32_t>(),
      metadata.blockscale_offsets.data_ptr<int32_t>(),
      write_offsets.data_ptr<int32_t>(),
      metadata.problem_sizes1.data_ptr<int32_t>(),
      metadata.problem_sizes2.data_ptr<int32_t>(),
      static_cast<int32_t>(num_experts),
      static_cast<int32_t>(hidden_size),
      static_cast<int32_t>(local_intermediate_size));
  fill_grouped_fp4_assignments_kernel<<<static_cast<unsigned int>(blocks),
                                        kBlockSize,
                                        0,
                                        stream>>>(
      ids.data_ptr<int32_t>(),
      write_offsets.data_ptr<int32_t>(),
      metadata.assignment_indices.data_ptr<int32_t>(),
      num_assignments);
  return metadata;
}

__device__ __forceinline__ float fp4_value(uint8_t code) {
  const uint8_t mag = code & 0x7;
  float value = 0.0f;
  if (mag <= 4) {
    value = 0.5f * static_cast<float>(mag);
  } else if (mag == 5) {
    value = 3.0f;
  } else if (mag == 6) {
    value = 4.0f;
  } else {
    value = 6.0f;
  }
  return (code & 0x8) ? -value : value;
}

__device__ __forceinline__ float load_fp4_weight(
    const int8_t* __restrict__ packed,
    const float* __restrict__ scale,
    int64_t row,
    int64_t logical_col,
    int64_t packed_cols,
    int64_t scale_cols) {
  const int64_t packed_col = logical_col >> 1;
  const uint8_t byte =
      static_cast<uint8_t>(packed[row * packed_cols + packed_col]);
  const uint8_t code = (logical_col & 1) ? (byte >> 4) : (byte & 0x0f);
  return fp4_value(code) * scale[row * scale_cols + logical_col / 32];
}

template <typename scalar_t>
__global__ void XLLM_KERNEL_ATTR(kBlockSize)
    moe_fp4_swiglu_stage_kernel(const scalar_t* __restrict__ input,
                                const int32_t* __restrict__ local_expert_ids,
                                const int8_t* __restrict__ w13_packed,
                                const float* __restrict__ w13_scale,
                                float* __restrict__ activated,
                                int64_t num_tokens,
                                int64_t topk,
                                int64_t hidden_size,
                                int64_t local_intermediate_size,
                                int64_t w13_packed_cols,
                                int64_t w13_scale_cols,
                                float swiglu_limit) {
  const int64_t num_assignments = num_tokens * topk;
  const int64_t total = num_assignments * local_intermediate_size;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t intermediate_idx = idx % local_intermediate_size;
    const int64_t assignment = idx / local_intermediate_size;
    const int64_t token = assignment / topk;
    const int32_t expert = local_expert_ids[assignment];

    float value = 0.0f;
    if (expert >= 0) {
      const scalar_t* input_row = input + token * hidden_size;
      const int64_t expert_w13_offset =
          static_cast<int64_t>(expert) * 2 * local_intermediate_size *
          w13_packed_cols;
      const int64_t expert_scale_offset =
          static_cast<int64_t>(expert) * 2 * local_intermediate_size *
          w13_scale_cols;
      const int8_t* expert_w13 = w13_packed + expert_w13_offset;
      const float* expert_scale = w13_scale + expert_scale_offset;
      const int64_t gate_row = intermediate_idx;
      const int64_t up_row = local_intermediate_size + intermediate_idx;

      float gate = 0.0f;
      float up = 0.0f;
      for (int64_t h = 0; h < hidden_size; ++h) {
        const float x = convert_to_float(input_row[h]);
        gate += x * load_fp4_weight(
                        expert_w13, expert_scale, gate_row, h,
                        w13_packed_cols, w13_scale_cols);
        up += x * load_fp4_weight(
                    expert_w13, expert_scale, up_row, h, w13_packed_cols,
                    w13_scale_cols);
      }

      if (swiglu_limit > 0.0f) {
        gate = fminf(gate, swiglu_limit);
        up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
      }
      value = (gate / (1.0f + expf(-gate))) * up;
    }

    activated[idx] = value;
  }
}

template <typename scalar_t>
__global__ void XLLM_KERNEL_ATTR(kBlockSize)
    moe_fp4_output_stage_kernel(const float* __restrict__ activated,
                                const float* __restrict__ topk_weights,
                                const int32_t* __restrict__ local_expert_ids,
                                const int8_t* __restrict__ w2_packed,
                                const float* __restrict__ w2_scale,
                                scalar_t* __restrict__ output,
                                int64_t num_tokens,
                                int64_t topk,
                                int64_t hidden_size,
                                int64_t local_intermediate_size,
                                int64_t w2_packed_cols,
                                int64_t w2_scale_cols) {
  const int64_t total = num_tokens * hidden_size;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t token = idx / hidden_size;
    const int64_t hidden_idx = idx - token * hidden_size;
    float acc = 0.0f;

    for (int64_t k = 0; k < topk; ++k) {
      const int64_t assignment = token * topk + k;
      const int32_t expert = local_expert_ids[assignment];
      if (expert < 0) {
        continue;
      }

      const int64_t expert_w2_offset =
          static_cast<int64_t>(expert) * hidden_size * w2_packed_cols;
      const int64_t expert_scale_offset =
          static_cast<int64_t>(expert) * hidden_size * w2_scale_cols;
      const int8_t* expert_w2 = w2_packed + expert_w2_offset;
      const float* expert_scale = w2_scale + expert_scale_offset;
      const float* activated_row =
          activated + assignment * local_intermediate_size;

      float expert_acc = 0.0f;
      for (int64_t i = 0; i < local_intermediate_size; ++i) {
        expert_acc += activated_row[i] *
                      load_fp4_weight(expert_w2,
                                      expert_scale,
                                      hidden_idx,
                                      i,
                                      w2_packed_cols,
                                      w2_scale_cols);
      }
      acc += topk_weights[assignment] * expert_acc;
    }

    output[idx] = static_cast<scalar_t>(acc);
  }
}

template <typename scalar_t>
__global__ void XLLM_KERNEL_ATTR(kBlockSize)
    moe_fp4_swiglu_stage_tiled_kernel(
        const scalar_t* __restrict__ input,
        const int32_t* __restrict__ local_expert_ids,
        const int8_t* __restrict__ w13_packed,
        const float* __restrict__ w13_scale,
        float* __restrict__ activated,
        int64_t topk,
        int64_t hidden_size,
        int64_t local_intermediate_size,
        int64_t w13_packed_cols,
        int64_t w13_scale_cols,
        float swiglu_limit) {
  const int64_t assignment = blockIdx.x;
  const int64_t intermediate_idx = blockIdx.y;
  const int64_t token = assignment / topk;
  const int32_t expert = local_expert_ids[assignment];

  __shared__ float gate_partials[kBlockSize];
  __shared__ float up_partials[kBlockSize];

  float gate = 0.0f;
  float up = 0.0f;
  if (expert >= 0) {
    const scalar_t* input_row = input + token * hidden_size;
    const int64_t expert_w13_offset =
        static_cast<int64_t>(expert) * 2 * local_intermediate_size *
        w13_packed_cols;
    const int64_t expert_scale_offset =
        static_cast<int64_t>(expert) * 2 * local_intermediate_size *
        w13_scale_cols;
    const int8_t* expert_w13 = w13_packed + expert_w13_offset;
    const float* expert_scale = w13_scale + expert_scale_offset;
    const int64_t gate_row = intermediate_idx;
    const int64_t up_row = local_intermediate_size + intermediate_idx;

    for (int64_t h = threadIdx.x; h < hidden_size; h += blockDim.x) {
      const float x = convert_to_float(input_row[h]);
      gate += x * load_fp4_weight(
                      expert_w13, expert_scale, gate_row, h, w13_packed_cols,
                      w13_scale_cols);
      up += x * load_fp4_weight(expert_w13,
                                expert_scale,
                                up_row,
                                h,
                                w13_packed_cols,
                                w13_scale_cols);
    }
  }

  gate_partials[threadIdx.x] = gate;
  up_partials[threadIdx.x] = up;
  __syncthreads();

  for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      gate_partials[threadIdx.x] += gate_partials[threadIdx.x + stride];
      up_partials[threadIdx.x] += up_partials[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    float value = 0.0f;
    if (expert >= 0) {
      gate = gate_partials[0];
      up = up_partials[0];
      if (swiglu_limit > 0.0f) {
        gate = fminf(gate, swiglu_limit);
        up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
      }
      value = (gate / (1.0f + expf(-gate))) * up;
    }
    activated[assignment * local_intermediate_size + intermediate_idx] = value;
  }
}

template <typename scalar_t>
__global__ void XLLM_KERNEL_ATTR(kBlockSize)
    moe_fp4_output_stage_tiled_kernel(
        const float* __restrict__ activated,
        const float* __restrict__ topk_weights,
        const int32_t* __restrict__ local_expert_ids,
        const int8_t* __restrict__ w2_packed,
        const float* __restrict__ w2_scale,
        scalar_t* __restrict__ output,
        int64_t topk,
        int64_t hidden_size,
        int64_t local_intermediate_size,
        int64_t w2_packed_cols,
        int64_t w2_scale_cols) {
  const int64_t token = blockIdx.x;
  const int64_t hidden_idx = blockIdx.y;

  __shared__ float partials[kBlockSize];
  float acc = 0.0f;

  for (int64_t k = 0; k < topk; ++k) {
    const int64_t assignment = token * topk + k;
    const int32_t expert = local_expert_ids[assignment];
    if (expert < 0) {
      continue;
    }

    const int64_t expert_w2_offset =
        static_cast<int64_t>(expert) * hidden_size * w2_packed_cols;
    const int64_t expert_scale_offset =
        static_cast<int64_t>(expert) * hidden_size * w2_scale_cols;
    const int8_t* expert_w2 = w2_packed + expert_w2_offset;
    const float* expert_scale = w2_scale + expert_scale_offset;
    const float* activated_row =
        activated + assignment * local_intermediate_size;
    const float route_weight = topk_weights[assignment];

    for (int64_t i = threadIdx.x; i < local_intermediate_size;
         i += blockDim.x) {
      acc += route_weight * activated_row[i] *
             load_fp4_weight(expert_w2,
                             expert_scale,
                             hidden_idx,
                             i,
                             w2_packed_cols,
                             w2_scale_cols);
    }
  }

  partials[threadIdx.x] = acc;
  __syncthreads();

  for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] += partials[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    output[token * hidden_size + hidden_idx] =
        static_cast<scalar_t>(partials[0]);
  }
}

void check_same_device(const torch::Tensor& ref,
                       const torch::Tensor& tensor,
                       const char* name) {
  CHECK_EQ(tensor.device(), ref.device())
      << "moe_fp4_grouped_gemm expects " << name
      << " on the same device as input.";
}

torch::Tensor try_flashinfer_trtllm_fp4_moe(
    const torch::Tensor& input,
    const torch::Tensor& topk_weights,
    const torch::Tensor& global_expert_ids,
    const torch::Tensor& w13_packed,
    const torch::Tensor& w13_scale_fp8,
    const torch::Tensor& w2_packed,
    const torch::Tensor& w2_scale_fp8,
    double swiglu_limit,
    int64_t num_total_experts,
    int64_t local_expert_offset,
    int64_t local_num_experts,
    int64_t flashinfer_tile_tokens_dim,
    int64_t flashinfer_routing_method_type,
    int64_t flashinfer_tune_max_num_tokens,
    bool flashinfer_weights_preformatted,
    const torch::Tensor& output) {
  if (!use_flashinfer_grouped_fp4_backend()) {
    return torch::Tensor();
  }

  const bool allow_raw_layout =
      env_flag_enabled("XLLM_DSV4_MUSA_FLASHINFER_RAW_LAYOUT");
  if (!flashinfer_weights_preformatted && !allow_raw_layout) {
    handle_flashinfer_fallback(
        "FlashInfer requires shuffled FP4 weights and interleaved FP8 scales; "
        "set XLLM_DSV4_MUSA_FLASHINFER_RAW_LAYOUT=1 only for layout debugging");
    return torch::Tensor();
  }
  if (!global_expert_ids.defined()) {
    handle_flashinfer_fallback("global_expert_ids is not defined");
    return torch::Tensor();
  }
  if (!w13_scale_fp8.defined() || !w2_scale_fp8.defined()) {
    handle_flashinfer_fallback("raw one-byte FP8/E8M0 scale tensors are missing");
    return torch::Tensor();
  }
  if (input.scalar_type() != torch::kBFloat16) {
    handle_flashinfer_fallback("FlashInfer FP4 MoE path currently expects BF16 input");
    return torch::Tensor();
  }
  if (global_expert_ids.scalar_type() != torch::kInt32) {
    handle_flashinfer_fallback("global_expert_ids must be int32");
    return torch::Tensor();
  }
  if (w13_scale_fp8.element_size() != 1 || w2_scale_fp8.element_size() != 1) {
    handle_flashinfer_fallback("FP4 scale tensors must be one-byte E8M0/FP8 data");
    return torch::Tensor();
  }
  if (num_total_experts <= 0 || local_num_experts <= 0) {
    handle_flashinfer_fallback("expert metadata is incomplete");
    return torch::Tensor();
  }

  auto op = c10::Dispatcher::singleton().findSchema(
      c10::OperatorName("flashinfer::trtllm_fp4_block_scale_moe", ""));
  if (!op.has_value()) {
    handle_flashinfer_fallback(
        "torch operator flashinfer::trtllm_fp4_block_scale_moe is not registered");
    return torch::Tensor();
  }

  try {
    auto input_bf16 = input.contiguous();
    auto ids_contig = global_expert_ids.contiguous();
    auto expert_weights = topk_weights.to(torch::kBFloat16).contiguous();
    auto w13_uint8 = w13_packed.contiguous().view(torch::kUInt8);
    auto w2_uint8 = w2_packed.contiguous().view(torch::kUInt8);
    auto w13_scale_e4m3 =
        w13_scale_fp8.contiguous().view(at::ScalarType::Float8_e4m3fn);
    auto w2_scale_e4m3 =
        w2_scale_fp8.contiguous().view(at::ScalarType::Float8_e4m3fn);
    auto out = output.defined()
                   ? output.contiguous()
                   : torch::empty({input.size(0), input.size(1)}, input.options());

    c10::IValue none;
    c10::Stack stack;
    stack.reserve(33);
    stack.emplace_back(none);                 // routing_logits
    stack.emplace_back(ids_contig);           // topk_ids
    stack.emplace_back(expert_weights);       // expert_weights
    stack.emplace_back(none);                 // routing_bias
    stack.emplace_back(input_bf16);           // hidden_states
    stack.emplace_back(none);                 // hidden_states_scale
    stack.emplace_back(w13_uint8);            // gemm1_weights
    stack.emplace_back(w13_scale_e4m3);       // gemm1_weights_scale
    stack.emplace_back(none);                 // gemm1_bias
    stack.emplace_back(none);                 // gemm1_alpha
    stack.emplace_back(none);                 // gemm1_beta
    if (swiglu_limit > 0.0) {
      stack.emplace_back(torch::full({local_num_experts},
                                     swiglu_limit,
                                     input.options().dtype(torch::kFloat32)));
    } else {
      stack.emplace_back(none);               // gemm1_clamp_limit
    }
    stack.emplace_back(w2_uint8);             // gemm2_weights
    stack.emplace_back(w2_scale_e4m3);        // gemm2_weights_scale
    stack.emplace_back(none);                 // gemm2_bias
    stack.emplace_back(none);                 // output1_scale_scalar
    stack.emplace_back(none);                 // output1_scale_gate_scalar
    stack.emplace_back(none);                 // output2_scale_scalar
    stack.emplace_back(num_total_experts);
    stack.emplace_back(topk_weights.size(1));
    stack.emplace_back(none);                 // n_group
    stack.emplace_back(none);                 // topk_group
    stack.emplace_back(w13_packed.size(1) / 2);
    stack.emplace_back(local_expert_offset);
    stack.emplace_back(local_num_experts);
    stack.emplace_back(none);                 // routed_scaling_factor
    stack.emplace_back(flashinfer_tile_tokens_dim);
    stack.emplace_back(flashinfer_routing_method_type);
    stack.emplace_back(true);                 // do_finalize
    stack.emplace_back(false);                // enable_pdl
    stack.emplace_back(static_cast<int64_t>(0));  // SwiGlu
    stack.emplace_back(out);
    stack.emplace_back(flashinfer_tune_max_num_tokens);

    op.value().callBoxed(&stack);
    if (stack.empty()) {
      handle_flashinfer_fallback("FlashInfer op returned an empty stack");
      return torch::Tensor();
    }
    const auto result = stack.back();
    if (result.isTensor()) {
      return result.toTensor();
    }
    const auto tensors = result.toTensorVector();
    if (tensors.empty() || !tensors[0].defined()) {
      handle_flashinfer_fallback("FlashInfer op returned no output tensor");
      return torch::Tensor();
    }
    return tensors[0];
  } catch (const c10::Error& err) {
    handle_flashinfer_fallback(err.what_without_backtrace());
  } catch (const std::exception& err) {
    handle_flashinfer_fallback(err.what());
  }
  return torch::Tensor();
}

torch::Tensor try_mate_mutlass_fp4_moe(
    const torch::Tensor& input,
    const torch::Tensor& topk_weights,
    const torch::Tensor& global_expert_ids,
    const torch::Tensor& local_expert_ids,
    const torch::Tensor& w13_packed,
    const torch::Tensor& w13_scale_fp8,
    const torch::Tensor& w2_packed,
    const torch::Tensor& w2_scale_fp8,
    double swiglu_limit,
    int64_t num_total_experts,
    int64_t local_expert_offset,
    int64_t local_num_experts,
    int64_t hidden_size,
    int64_t local_intermediate_size,
    const torch::Tensor& output) {
  if (!use_mutlass_grouped_fp4_backend()) {
    return torch::Tensor();
  }
  if (!mate8_token_eligible(input.size(0))) {
    return torch::Tensor();
  }
  if (!w13_scale_fp8.defined() || !w2_scale_fp8.defined()) {
    handle_mutlass_fallback(
        "raw one-byte FP8/E8M0 scale tensors are missing");
    return torch::Tensor();
  }
  if (local_num_experts <= 0) {
    handle_mutlass_fallback("local_num_experts must be positive");
    return torch::Tensor();
  }
  if (w13_scale_fp8.element_size() != 1 || w2_scale_fp8.element_size() != 1) {
    handle_mutlass_fallback("FP4 scale tensors must be one byte per scale");
    return torch::Tensor();
  }

  const std::string uri = mate_grouped_fp4_uri();
  const std::string func_name = mate_grouped_fp4_func();
  std::string reason;
  auto func_opt = try_get_tvm_function(uri, func_name, &reason);
  if (!func_opt.defined()) {
    handle_mutlass_fallback(reason);
    return torch::Tensor();
  }

  try {
    auto input_contig = input.contiguous();
    auto weights_contig = topk_weights.contiguous();
    auto local_ids_contig = local_expert_ids.contiguous();
    auto global_ids_contig =
        global_expert_ids.defined() ? global_expert_ids.contiguous()
                                    : local_ids_contig;
    auto w13_uint8 = w13_packed.contiguous().view(torch::kUInt8);
    auto w2_uint8 = w2_packed.contiguous().view(torch::kUInt8);
    auto w13_scale_uint8 = w13_scale_fp8.contiguous().view(torch::kUInt8);
    auto w2_scale_uint8 = w2_scale_fp8.contiguous().view(torch::kUInt8);
    auto out_contig = output.contiguous();

    auto metadata = build_grouped_fp4_metadata(local_ids_contig,
                                               local_num_experts,
                                               hidden_size,
                                               local_intermediate_size);

    bind_tvmffi_stream_to_current_torch_stream(input_contig.device());
    auto func = func_opt.value();
    func(to_ffi_tensor(out_contig),
         to_ffi_tensor(input_contig),
         to_ffi_tensor(weights_contig),
         to_ffi_tensor(global_ids_contig),
         to_ffi_tensor(local_ids_contig),
         to_ffi_tensor(w13_uint8),
         to_ffi_tensor(w13_scale_uint8),
         to_ffi_tensor(w2_uint8),
         to_ffi_tensor(w2_scale_uint8),
         to_ffi_tensor(metadata.assignment_indices),
         to_ffi_tensor(metadata.expert_counts),
         to_ffi_tensor(metadata.expert_offsets),
         to_ffi_tensor(metadata.blockscale_offsets),
         to_ffi_tensor(metadata.problem_sizes1),
         to_ffi_tensor(metadata.problem_sizes2),
         static_cast<double>(swiglu_limit),
         static_cast<int64_t>(num_total_experts),
         static_cast<int64_t>(local_expert_offset),
         static_cast<int64_t>(local_num_experts));

    if (!output.is_contiguous()) {
      output.copy_(out_contig);
      return output;
    }
    return out_contig;
  } catch (const c10::Error& err) {
    handle_mutlass_fallback(std::string("TVM-FFI call failed for ") + uri +
                            "::" + func_name + ": " +
                            err.what_without_backtrace());
  } catch (const std::exception& err) {
    handle_mutlass_fallback(std::string("TVM-FFI call failed for ") + uri +
                            "::" + func_name + ": " + err.what());
  }
  return torch::Tensor();
}

}  // namespace

torch::Tensor moe_fp4_grouped_gemm(
    const torch::Tensor& input,
    const torch::Tensor& topk_weights,
    const torch::Tensor& global_expert_ids,
    const torch::Tensor& local_expert_ids,
    const torch::Tensor& w13_packed,
    const torch::Tensor& w13_scale,
    const torch::Tensor& w13_scale_fp8,
    const torch::Tensor& w2_packed,
    const torch::Tensor& w2_scale,
    const torch::Tensor& w2_scale_fp8,
    double swiglu_limit,
    int64_t num_total_experts,
    int64_t local_expert_offset,
    int64_t local_num_experts,
    int64_t flashinfer_tile_tokens_dim,
    int64_t flashinfer_routing_method_type,
    int64_t flashinfer_tune_max_num_tokens,
    bool flashinfer_weights_preformatted,
    const std::optional<torch::Tensor>& output) {
  CHECK(input.defined()) << "moe_fp4_grouped_gemm expects input tensor.";
  CHECK(topk_weights.defined())
      << "moe_fp4_grouped_gemm expects topk_weights tensor.";
  CHECK(local_expert_ids.defined())
      << "moe_fp4_grouped_gemm expects local_expert_ids tensor.";
  CHECK(w13_packed.defined()) << "moe_fp4_grouped_gemm expects w13_packed.";
  CHECK(w13_scale.defined()) << "moe_fp4_grouped_gemm expects w13_scale.";
  CHECK(w2_packed.defined()) << "moe_fp4_grouped_gemm expects w2_packed.";
  CHECK(w2_scale.defined()) << "moe_fp4_grouped_gemm expects w2_scale.";

  CHECK_EQ(input.dim(), 2) << "moe_fp4_grouped_gemm input must be [T, H].";
  CHECK_EQ(topk_weights.dim(), 2)
      << "moe_fp4_grouped_gemm topk_weights must be [T, topk].";
  CHECK_EQ(local_expert_ids.dim(), 2)
      << "moe_fp4_grouped_gemm local_expert_ids must be [T, topk].";
  CHECK_EQ(w13_packed.dim(), 3)
      << "moe_fp4_grouped_gemm w13_packed must be [E, 2I, H/2].";
  CHECK_EQ(w13_scale.dim(), 3)
      << "moe_fp4_grouped_gemm w13_scale must be [E, 2I, H/32].";
  CHECK_EQ(w2_packed.dim(), 3)
      << "moe_fp4_grouped_gemm w2_packed must be [E, H, I/2].";
  CHECK_EQ(w2_scale.dim(), 3)
      << "moe_fp4_grouped_gemm w2_scale must be [E, H, I/32].";
  CHECK_EQ(topk_weights.scalar_type(), torch::kFloat32)
      << "moe_fp4_grouped_gemm topk_weights must be fp32.";
  CHECK_EQ(local_expert_ids.scalar_type(), torch::kInt32)
      << "moe_fp4_grouped_gemm local_expert_ids must be int32.";
  if (global_expert_ids.defined()) {
    CHECK_EQ(global_expert_ids.dim(), 2)
        << "moe_fp4_grouped_gemm global_expert_ids must be [T, topk].";
    CHECK_EQ(global_expert_ids.scalar_type(), torch::kInt32)
        << "moe_fp4_grouped_gemm global_expert_ids must be int32.";
  }
  CHECK_EQ(w13_packed.scalar_type(), torch::kInt8)
      << "moe_fp4_grouped_gemm w13_packed must be int8.";
  CHECK_EQ(w2_packed.scalar_type(), torch::kInt8)
      << "moe_fp4_grouped_gemm w2_packed must be int8.";
  CHECK_EQ(w13_scale.scalar_type(), torch::kFloat32)
      << "moe_fp4_grouped_gemm w13_scale must be fp32.";
  CHECK_EQ(w2_scale.scalar_type(), torch::kFloat32)
      << "moe_fp4_grouped_gemm w2_scale must be fp32.";

  check_same_device(input, topk_weights, "topk_weights");
  if (global_expert_ids.defined()) {
    check_same_device(input, global_expert_ids, "global_expert_ids");
  }
  check_same_device(input, local_expert_ids, "local_expert_ids");
  check_same_device(input, w13_packed, "w13_packed");
  check_same_device(input, w13_scale, "w13_scale");
  if (w13_scale_fp8.defined()) {
    check_same_device(input, w13_scale_fp8, "w13_scale_fp8");
  }
  check_same_device(input, w2_packed, "w2_packed");
  check_same_device(input, w2_scale, "w2_scale");
  if (w2_scale_fp8.defined()) {
    check_same_device(input, w2_scale_fp8, "w2_scale_fp8");
  }

  const int64_t num_tokens = input.size(0);
  const int64_t hidden_size = input.size(1);
  const int64_t topk = topk_weights.size(1);
  const int64_t num_experts = w13_packed.size(0);
  const int64_t local_intermediate_size = w13_packed.size(1) / 2;
  CHECK_EQ(topk_weights.size(0), num_tokens)
      << "moe_fp4_grouped_gemm topk_weights token count mismatch.";
  CHECK_EQ(local_expert_ids.size(0), num_tokens)
      << "moe_fp4_grouped_gemm local_expert_ids token count mismatch.";
  CHECK_EQ(local_expert_ids.size(1), topk)
      << "moe_fp4_grouped_gemm local_expert_ids topk mismatch.";
  if (global_expert_ids.defined()) {
    CHECK_EQ(global_expert_ids.size(0), num_tokens)
        << "moe_fp4_grouped_gemm global_expert_ids token count mismatch.";
    CHECK_EQ(global_expert_ids.size(1), topk)
        << "moe_fp4_grouped_gemm global_expert_ids topk mismatch.";
  }
  CHECK_EQ(w13_packed.size(1) % 2, 0)
      << "moe_fp4_grouped_gemm w13 row count must be even.";
  CHECK_EQ(w13_packed.size(2) * 2, hidden_size)
      << "moe_fp4_grouped_gemm w13 hidden size mismatch.";
  CHECK_EQ(w13_scale.size(0), num_experts)
      << "moe_fp4_grouped_gemm w13 scale expert mismatch.";
  CHECK_EQ(w13_scale.size(1), w13_packed.size(1))
      << "moe_fp4_grouped_gemm w13 scale row mismatch.";
  CHECK_EQ(w13_scale.size(2) * 32, hidden_size)
      << "moe_fp4_grouped_gemm w13 scale hidden mismatch.";
  if (w13_scale_fp8.defined()) {
    CHECK_EQ(w13_scale_fp8.dim(), w13_scale.dim())
        << "moe_fp4_grouped_gemm w13_scale_fp8 dim mismatch.";
    CHECK_EQ(w13_scale_fp8.size(0), w13_scale.size(0))
        << "moe_fp4_grouped_gemm w13_scale_fp8 expert mismatch.";
    CHECK_EQ(w13_scale_fp8.size(1), w13_scale.size(1))
        << "moe_fp4_grouped_gemm w13_scale_fp8 row mismatch.";
    CHECK_EQ(w13_scale_fp8.size(2), w13_scale.size(2))
        << "moe_fp4_grouped_gemm w13_scale_fp8 hidden mismatch.";
    CHECK_EQ(w13_scale_fp8.element_size(), 1)
        << "moe_fp4_grouped_gemm w13_scale_fp8 must be one byte per scale.";
  }
  CHECK_EQ(w2_packed.size(0), num_experts)
      << "moe_fp4_grouped_gemm w2 expert mismatch.";
  CHECK_EQ(w2_packed.size(1), hidden_size)
      << "moe_fp4_grouped_gemm w2 hidden size mismatch.";
  CHECK_EQ(w2_packed.size(2) * 2, local_intermediate_size)
      << "moe_fp4_grouped_gemm w2 intermediate size mismatch.";
  CHECK_EQ(w2_scale.size(0), num_experts)
      << "moe_fp4_grouped_gemm w2 scale expert mismatch.";
  CHECK_EQ(w2_scale.size(1), hidden_size)
      << "moe_fp4_grouped_gemm w2 scale hidden mismatch.";
  CHECK_EQ(w2_scale.size(2) * 32, local_intermediate_size)
      << "moe_fp4_grouped_gemm w2 scale intermediate mismatch.";
  if (w2_scale_fp8.defined()) {
    CHECK_EQ(w2_scale_fp8.dim(), w2_scale.dim())
        << "moe_fp4_grouped_gemm w2_scale_fp8 dim mismatch.";
    CHECK_EQ(w2_scale_fp8.size(0), w2_scale.size(0))
        << "moe_fp4_grouped_gemm w2_scale_fp8 expert mismatch.";
    CHECK_EQ(w2_scale_fp8.size(1), w2_scale.size(1))
        << "moe_fp4_grouped_gemm w2_scale_fp8 row mismatch.";
    CHECK_EQ(w2_scale_fp8.size(2), w2_scale.size(2))
        << "moe_fp4_grouped_gemm w2_scale_fp8 intermediate mismatch.";
    CHECK_EQ(w2_scale_fp8.element_size(), 1)
        << "moe_fp4_grouped_gemm w2_scale_fp8 must be one byte per scale.";
  }

  torch::Tensor out;
  if (output.has_value() && output.value().defined()) {
    out = output.value();
    CHECK_EQ(out.dim(), 2) << "moe_fp4_grouped_gemm output must be 2D.";
    CHECK_EQ(out.size(0), num_tokens)
        << "moe_fp4_grouped_gemm output token count mismatch.";
    CHECK_EQ(out.size(1), hidden_size)
        << "moe_fp4_grouped_gemm output hidden size mismatch.";
    CHECK_EQ(out.scalar_type(), input.scalar_type())
        << "moe_fp4_grouped_gemm output dtype mismatch.";
  } else {
    out = torch::empty({num_tokens, hidden_size}, input.options());
  }

  if (num_tokens == 0 || topk == 0 || hidden_size == 0 ||
      local_intermediate_size == 0) {
    return out;
  }

  auto input_contig = input.contiguous();
  auto weights_contig = topk_weights.contiguous();
  auto ids_contig = local_expert_ids.contiguous();
  auto w13_packed_contig = w13_packed.contiguous();
  auto w13_scale_contig = w13_scale.contiguous();
  auto w2_packed_contig = w2_packed.contiguous();
  auto w2_scale_contig = w2_scale.contiguous();
  auto out_contig = out.contiguous();
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input_contig));

  auto mate_output = try_mate_mutlass_fp4_moe(
      input_contig,
      weights_contig,
      global_expert_ids,
      ids_contig,
      w13_packed_contig,
      w13_scale_fp8,
      w2_packed_contig,
      w2_scale_fp8,
      swiglu_limit,
      num_total_experts,
      local_expert_offset,
      local_num_experts > 0 ? local_num_experts : num_experts,
      hidden_size,
      local_intermediate_size,
      out_contig);
  if (mate_output.defined()) {
    if (!out.is_contiguous()) {
      out.copy_(mate_output);
      return out;
    }
    return mate_output;
  }

  auto flashinfer_output = try_flashinfer_trtllm_fp4_moe(
      input_contig,
      weights_contig,
      global_expert_ids,
      w13_packed_contig,
      w13_scale_fp8,
      w2_packed_contig,
      w2_scale_fp8,
      swiglu_limit,
      num_total_experts,
      local_expert_offset,
      local_num_experts > 0 ? local_num_experts : num_experts,
      flashinfer_tile_tokens_dim,
      flashinfer_routing_method_type,
      flashinfer_tune_max_num_tokens,
      flashinfer_weights_preformatted,
      out_contig);
  if (flashinfer_output.defined()) {
    if (!out.is_contiguous()) {
      out.copy_(flashinfer_output);
      return out;
    }
    return flashinfer_output;
  }
  if (flashinfer_weights_preformatted && use_flashinfer_grouped_fp4_backend()) {
    return torch::Tensor();
  }

  auto activated = torch::empty({num_tokens * topk, local_intermediate_size},
                                input.options().dtype(torch::kFloat32));

  const cudaStream_t stream = current_grouped_fp4_stream();
  const float swiglu_limit_f = static_cast<float>(swiglu_limit);

  DISPATCH_FLOATING_TYPES(input_contig.scalar_type(),
                          "moe_fp4_grouped_gemm",
                          [&] {
                            if (use_serial_grouped_fp4_reference()) {
                              const int64_t swiglu_total =
                                  num_tokens * topk *
                                  local_intermediate_size;
                              const int64_t output_total =
                                  num_tokens * hidden_size;
                              const int64_t swiglu_blocks =
                                  (swiglu_total + kBlockSize - 1) /
                                  kBlockSize;
                              const int64_t output_blocks =
                                  (output_total + kBlockSize - 1) /
                                  kBlockSize;
                              const dim3 swiglu_serial_grid(
                                  static_cast<unsigned int>(swiglu_blocks));
                              const dim3 output_serial_grid(
                                  static_cast<unsigned int>(output_blocks));
                              moe_fp4_swiglu_stage_kernel<scalar_t>
                                  <<<swiglu_serial_grid,
                                     kBlockSize,
                                     0,
                                     stream>>>(
                                      input_contig.data_ptr<scalar_t>(),
                                      ids_contig.data_ptr<int32_t>(),
                                      w13_packed_contig.data_ptr<int8_t>(),
                                      w13_scale_contig.data_ptr<float>(),
                                      activated.data_ptr<float>(),
                                      num_tokens,
                                      topk,
                                      hidden_size,
                                      local_intermediate_size,
                                      w13_packed_contig.size(2),
                                      w13_scale_contig.size(2),
                                      swiglu_limit_f);
                              moe_fp4_output_stage_kernel<scalar_t>
                                  <<<output_serial_grid,
                                     kBlockSize,
                                     0,
                                     stream>>>(
                                      activated.data_ptr<float>(),
                                      weights_contig.data_ptr<float>(),
                                      ids_contig.data_ptr<int32_t>(),
                                      w2_packed_contig.data_ptr<int8_t>(),
                                      w2_scale_contig.data_ptr<float>(),
                                      out_contig.data_ptr<scalar_t>(),
                                      num_tokens,
                                      topk,
                                      hidden_size,
                                      local_intermediate_size,
                                      w2_packed_contig.size(2),
                                      w2_scale_contig.size(2));
                            } else {
                              const dim3 swiglu_grid(num_tokens * topk,
                                                     local_intermediate_size);
                              const dim3 output_grid(num_tokens, hidden_size);
                              moe_fp4_swiglu_stage_tiled_kernel<scalar_t>
                                  <<<swiglu_grid,
                                     kBlockSize,
                                     0,
                                     stream>>>(
                                      input_contig.data_ptr<scalar_t>(),
                                      ids_contig.data_ptr<int32_t>(),
                                      w13_packed_contig.data_ptr<int8_t>(),
                                      w13_scale_contig.data_ptr<float>(),
                                      activated.data_ptr<float>(),
                                      topk,
                                      hidden_size,
                                      local_intermediate_size,
                                      w13_packed_contig.size(2),
                                      w13_scale_contig.size(2),
                                      swiglu_limit_f);
                              moe_fp4_output_stage_tiled_kernel<scalar_t>
                                  <<<output_grid,
                                     kBlockSize,
                                     0,
                                     stream>>>(
                                      activated.data_ptr<float>(),
                                      weights_contig.data_ptr<float>(),
                                      ids_contig.data_ptr<int32_t>(),
                                      w2_packed_contig.data_ptr<int8_t>(),
                                      w2_scale_contig.data_ptr<float>(),
                                      out_contig.data_ptr<scalar_t>(),
                                      topk,
                                      hidden_size,
                                      local_intermediate_size,
                                      w2_packed_contig.size(2),
                                      w2_scale_contig.size(2));
                            }
                          });

  if (!out.is_contiguous()) {
    out.copy_(out_contig);
  }
  return out;
}

}  // namespace xllm::kernel::cuda
