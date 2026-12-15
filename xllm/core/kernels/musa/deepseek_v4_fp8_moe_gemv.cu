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

// Low-M FP8 expert GEMV adapted from SGLang's MUSA moe_gemv_swiglu block
// organization. W13 consumes BF16/FP16 activations directly and fuses SwiGLU;
// W2 combines all routes and their router weights in one launch. This avoids
// padding six single-token routes to TensorCore block-M tiles.

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>

#include "core/kernels/musa/musa_kernel_utils.h"
#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
namespace {

using Fp8LoadVector = uint32_t __attribute__((vector_size(16)));
using InputLoadVector = float __attribute__((vector_size(32)));
using Half4 = _Float16 __attribute__((ext_vector_type(4)));

template <typename scalar_t>
__device__ __forceinline__ float bf16_fp8_dot16(
    const scalar_t* __restrict__ input,
    const c10::Float8_e4m3fn* __restrict__ weight,
    float scale) {
  scalar_t input_values[16];
  uint8_t weight_values[16];
  *reinterpret_cast<InputLoadVector*>(input_values) =
      *reinterpret_cast<const InputLoadVector*>(input);
  *reinterpret_cast<Fp8LoadVector*>(weight_values) =
      *reinterpret_cast<const Fp8LoadVector*>(weight);
  float value = 0.0f;
#pragma unroll
  for (int32_t chunk = 0; chunk < 4; ++chunk) {
    Half4 weight_half4;
    asm("CVT.RTE.DENORM.BST4 %0.f16, %1.e4m3;"
        : "=R"(weight_half4)
        : "R"(reinterpret_cast<float*>(weight_values)[chunk]));
#pragma unroll
    for (int32_t item = 0; item < 4; ++item) {
      value += musa_convert_to_float(input_values[chunk * 4 + item]) *
               static_cast<float>(weight_half4[item]);
    }
  }
  return scale * value;
}

template <typename scalar_t, int32_t kBlockN, int32_t kBlockK>
__global__ void fp8_moe_w13_gemv_swiglu_kernel(
    const scalar_t* __restrict__ input,
    const int32_t* __restrict__ local_ids,
    const c10::Float8_e4m3fn* __restrict__ weight,
    const float* __restrict__ weight_scale,
    scalar_t* __restrict__ activated,
    int64_t num_tokens,
    int64_t topk,
    int64_t num_experts,
    int64_t hidden,
    int64_t intermediate,
    int64_t scale_k_cols,
    float swiglu_limit) {
  const int32_t thread_n = threadIdx.x / kBlockK;
  const int32_t thread_k = threadIdx.x % kBlockK;
  const int64_t token = blockIdx.z;
  const int64_t route = blockIdx.y;
  const int64_t assignment = token * topk + route;
  const int32_t expert = local_ids[assignment];
  const int64_t output_n =
      static_cast<int64_t>(blockIdx.x) * kBlockN + thread_n;
  const bool valid = token < num_tokens && route < topk && expert >= 0 &&
                     expert < num_experts && output_n < intermediate;
  float gate = 0.0f;
  float up = 0.0f;
  if (valid) {
    const scalar_t* input_row = input + token * hidden;
    const int64_t expert_weight_offset =
        static_cast<int64_t>(expert) * 2 * intermediate * hidden;
    const int64_t expert_scale_offset =
        static_cast<int64_t>(expert) * (2 * intermediate / 128) * scale_k_cols;
    const int64_t gate_row = output_n;
    const int64_t up_row = intermediate + output_n;
    const c10::Float8_e4m3fn* w_gate =
        weight + expert_weight_offset + gate_row * hidden;
    const c10::Float8_e4m3fn* w_up =
        weight + expert_weight_offset + up_row * hidden;
    const float* s_gate =
        weight_scale + expert_scale_offset + (gate_row / 128) * scale_k_cols;
    const float* s_up =
        weight_scale + expert_scale_offset + (up_row / 128) * scale_k_cols;
    for (int64_t column = static_cast<int64_t>(thread_k) * 16; column < hidden;
         column += static_cast<int64_t>(kBlockK) * 16) {
      scalar_t input_values[16];
      uint8_t gate_w[16];
      uint8_t up_w[16];
      *reinterpret_cast<InputLoadVector*>(input_values) =
          *reinterpret_cast<const InputLoadVector*>(input_row + column);
      *reinterpret_cast<Fp8LoadVector*>(gate_w) =
          *reinterpret_cast<const Fp8LoadVector*>(w_gate + column);
      *reinterpret_cast<Fp8LoadVector*>(up_w) =
          *reinterpret_cast<const Fp8LoadVector*>(w_up + column);
      float dg = 0.0f;
      float du = 0.0f;
#pragma unroll
      for (int32_t chunk = 0; chunk < 4; ++chunk) {
        Half4 wg_h4;
        Half4 wu_h4;
        asm("CVT.RTE.DENORM.BST4 %0.f16, %1.e4m3;"
            : "=R"(wg_h4)
            : "R"(reinterpret_cast<float*>(gate_w)[chunk]));
        asm("CVT.RTE.DENORM.BST4 %0.f16, %1.e4m3;"
            : "=R"(wu_h4)
            : "R"(reinterpret_cast<float*>(up_w)[chunk]));
#pragma unroll
        for (int32_t item = 0; item < 4; ++item) {
          const float x = musa_convert_to_float(input_values[chunk * 4 + item]);
          dg += x * static_cast<float>(wg_h4[item]);
          du += x * static_cast<float>(wu_h4[item]);
        }
      }
      const int64_t scale_k = column >> 7;
      gate += s_gate[scale_k] * dg;
      up += s_up[scale_k] * du;
    }
  }
  if constexpr (kBlockK <= 32 && (kBlockK & (kBlockK - 1)) == 0) {
#pragma unroll
    for (int32_t offset = kBlockK / 2; offset > 0; offset >>= 1) {
      gate += __shfl_xor_sync(0xffffffffU, gate, offset, kBlockK);
      up += __shfl_xor_sync(0xffffffffU, up, offset, kBlockK);
    }
    if (thread_k == 0 && valid) {
      if (swiglu_limit > 0.0f) {
        gate = fminf(gate, swiglu_limit);
        up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
      }
      activated[assignment * intermediate + output_n] =
          static_cast<scalar_t>((gate / (1.0f + expf(-gate))) * up);
    }
  } else {
    __shared__ float gate_partials[kBlockN * kBlockK];
    __shared__ float up_partials[kBlockN * kBlockK];
    gate_partials[threadIdx.x] = gate;
    up_partials[threadIdx.x] = up;
    __syncthreads();
    if (thread_k == 0 && valid) {
      gate = 0.0f;
      up = 0.0f;
#pragma unroll
      for (int32_t k = 0; k < kBlockK; ++k) {
        gate += gate_partials[thread_n * kBlockK + k];
        up += up_partials[thread_n * kBlockK + k];
      }
      if (swiglu_limit > 0.0f) {
        gate = fminf(gate, swiglu_limit);
        up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
      }
      activated[assignment * intermediate + output_n] =
          static_cast<scalar_t>((gate / (1.0f + expf(-gate))) * up);
    }
  }
}

template <typename scalar_t,
          typename weight_t,
          int32_t kBlockN,
          int32_t kBlockK>
__global__ void fp8_moe_w2_gemv_kernel(
    const scalar_t* __restrict__ activated,
    const weight_t* __restrict__ topk_weights,
    const int32_t* __restrict__ local_ids,
    const c10::Float8_e4m3fn* __restrict__ weight,
    const float* __restrict__ weight_scale,
    scalar_t* __restrict__ routed_output,
    int64_t num_tokens,
    int64_t topk,
    int64_t num_experts,
    int64_t hidden,
    int64_t intermediate,
    int64_t scale_k_cols) {
  __shared__ float partials[kBlockN * kBlockK];
  const int32_t thread_n = threadIdx.x / kBlockK;
  const int32_t thread_k = threadIdx.x % kBlockK;
  const int64_t token = blockIdx.z;
  const int64_t route = blockIdx.y;
  const int64_t assignment = token * topk + route;
  const int32_t expert = local_ids[assignment];
  const int64_t output_n =
      static_cast<int64_t>(blockIdx.x) * kBlockN + thread_n;
  float value = 0.0f;
  const bool valid = token < num_tokens && route < topk && expert >= 0 &&
                     expert < num_experts && output_n < hidden;
  if (valid) {
    const scalar_t* activated_row = activated + assignment * intermediate;
    const int64_t expert_weight_offset =
        static_cast<int64_t>(expert) * hidden * intermediate;
    const int64_t expert_scale_offset =
        static_cast<int64_t>(expert) * (hidden / 128) * scale_k_cols;
    for (int64_t column = static_cast<int64_t>(thread_k) * 16;
         column < intermediate;
         column += static_cast<int64_t>(kBlockK) * 16) {
      const float scale =
          weight_scale[expert_scale_offset + (output_n / 128) * scale_k_cols +
                       column / 128];
      value += bf16_fp8_dot16(
          activated_row + column,
          weight + expert_weight_offset + output_n * intermediate + column,
          scale);
    }
  }
  if constexpr (kBlockK <= 32 && (kBlockK & (kBlockK - 1)) == 0) {
#pragma unroll
    for (int32_t offset = kBlockK / 2; offset > 0; offset >>= 1) {
      value += __shfl_xor_sync(0xffffffffU, value, offset, kBlockK);
    }
    if (thread_k == 0 && token < num_tokens && route < topk &&
        output_n < hidden) {
      if (valid) {
        value *= musa_convert_to_float(topk_weights[assignment]);
      }
      routed_output[assignment * hidden + output_n] =
          static_cast<scalar_t>(value);
    }
  } else {
    partials[threadIdx.x] = value;
    __syncthreads();
    if (thread_k == 0 && token < num_tokens && route < topk &&
        output_n < hidden) {
      value = 0.0f;
#pragma unroll
      for (int32_t k = 0; k < kBlockK; ++k) {
        value += partials[thread_n * kBlockK + k];
      }
      if (valid) {
        value *= musa_convert_to_float(topk_weights[assignment]);
      }
      routed_output[assignment * hidden + output_n] =
          static_cast<scalar_t>(value);
    }
  }
}

template <typename scalar_t>
__global__ void fp8_moe_route_combine_kernel(
    const scalar_t* __restrict__ routed_output,
    scalar_t* __restrict__ output,
    int64_t num_tokens,
    int64_t topk,
    int64_t hidden) {
  const int64_t token = blockIdx.y;
  const int64_t output_n =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (token < num_tokens && output_n < hidden) {
    float value = 0.0f;
#pragma unroll
    for (int64_t route = 0; route < topk; ++route) {
      value += musa_convert_to_float(
          routed_output[(token * topk + route) * hidden + output_n]);
    }
    output[token * hidden + output_n] = static_cast<scalar_t>(value);
  }
}

// Group adjacent sorted routes in fours. Every route still writes to its
// original assignment index, so route-combine order and rounding are unchanged.
// Invalid expert IDs have their own final bucket and are not discarded.
__global__ void fp8_moe_count_routes_kernel(const int32_t* ids,
                                           int32_t* counts,
                                           int64_t routes,
                                           int32_t experts) {
  const int64_t route = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (route < routes) {
    const int32_t expert = ids[route];
    const int32_t key = expert >= 0 && expert < experts ? expert : experts;
    atomicAdd(counts + key + 1, 1);
  }
}

__global__ void fp8_moe_route_offsets_kernel(int32_t* counts,
                                            int32_t* group_offsets,
                                            int32_t size) {
  // There are only 258 entries for the target checkpoint. This avoids a
  // dynamic workspace or host read while recording a Graph.
  int32_t offset = 0;
  for (int32_t i = 0; i < size; ++i) {
    offset += counts[i];
    counts[i] = offset;
  }
  int32_t groups = 0;
  group_offsets[0] = 0;
  for (int32_t expert = 0; expert + 1 < size; ++expert) {
    groups += (counts[expert + 1] - counts[expert] + 3) / 4;
    group_offsets[expert + 1] = groups;
  }
}

__global__ void fp8_moe_sort_routes_kernel(const int32_t* ids,
                                          const int32_t* offsets,
                                          int32_t* cursors,
                                          int32_t* sorted,
                                          int64_t routes,
                                          int32_t experts) {
  const int64_t route = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (route < routes) {
    const int32_t expert = ids[route];
    const int32_t key = expert >= 0 && expert < experts ? expert : experts;
    const int32_t slot = offsets[key] + atomicAdd(cursors + key, 1);
    sorted[slot] = static_cast<int32_t>(route);
  }
}

__global__ void fp8_moe_pack_route_groups_kernel(
    const int32_t* offsets, const int32_t* group_offsets,
    const int32_t* sorted, int32_t* grouped_routes, int32_t* group_experts) {
  const int32_t expert = static_cast<int32_t>(blockIdx.x);
  const int32_t begin = offsets[expert];
  const int32_t end = offsets[expert + 1];
  const int32_t first_group = group_offsets[expert];
  const int32_t groups = group_offsets[expert + 1] - first_group;
  for (int32_t group = static_cast<int32_t>(threadIdx.x); group < groups;
       group += static_cast<int32_t>(blockDim.x)) {
    const int32_t destination = first_group + group;
    group_experts[destination] = expert;
#pragma unroll
    for (int32_t g = 0; g < 4; ++g) {
      const int32_t source = begin + group * 4 + g;
      grouped_routes[destination * 4 + g] = source < end ? sorted[source] : -1;
    }
  }
}

struct Fp8DecodedWeights16 {
  Half4 values[4];
};

__device__ __forceinline__ Fp8DecodedWeights16 decode_fp8_weights16(
    const c10::Float8_e4m3fn* weight) {
  const Fp8LoadVector packed = *reinterpret_cast<const Fp8LoadVector*>(weight);
  const float* words = reinterpret_cast<const float*>(&packed);
  Fp8DecodedWeights16 decoded;
#pragma unroll
  for (int32_t chunk = 0; chunk < 4; ++chunk) {
    asm("CVT.RTE.DENORM.BST4 %0.f16, %1.e4m3;"
        : "=R"(decoded.values[chunk]) : "R"(words[chunk]));
  }
  return decoded;
}

template <typename Scalar>
__device__ __forceinline__ float dot16_decoded_weights(
    const Scalar* input, const Fp8DecodedWeights16& decoded) {
  Scalar values[16];
  *reinterpret_cast<InputLoadVector*>(values) =
      *reinterpret_cast<const InputLoadVector*>(input);
  float sum = 0.0f;
#pragma unroll
  for (int32_t chunk = 0; chunk < 4; ++chunk) {
#pragma unroll
    for (int32_t item = 0; item < 4; ++item) {
      sum += musa_convert_to_float(values[chunk * 4 + item]) *
             static_cast<float>(decoded.values[chunk][item]);
    }
  }
  return sum;
}

template <typename Scalar>
__device__ __forceinline__ float dot16_warp_shared_weight(
    const Scalar* input, const c10::Float8_e4m3fn* weight,
    float scale, int32_t source_lane) {
  Scalar input_values[16];
  *reinterpret_cast<InputLoadVector*>(input_values) =
      *reinterpret_cast<const InputLoadVector*>(input);
  Fp8LoadVector packed = {};
  // Four token routes use the same eight K lanes. Only the first token's
  // lanes fetch weights; shuffle distributes the exact FP8 bits to the rest.
  if ((threadIdx.x % 32) < 8) {
    packed = *reinterpret_cast<const Fp8LoadVector*>(weight);
  }
  const float* words = reinterpret_cast<const float*>(&packed);
  float value = 0.0f;
#pragma unroll
  for (int32_t chunk = 0; chunk < 4; ++chunk) {
    const float word = __shfl_sync(0xffffffffU, words[chunk], source_lane);
    Half4 half_weights;
    asm("CVT.RTE.DENORM.BST4 %0.f16, %1.e4m3;"
        : "=R"(half_weights) : "R"(word));
#pragma unroll
    for (int32_t item = 0; item < 4; ++item) {
      value += musa_convert_to_float(input_values[chunk * 4 + item]) *
               static_cast<float>(half_weights[item]);
    }
  }
  return scale * value;
}

template <typename Scalar, int32_t kGroup = 4>
__global__ __launch_bounds__(128, 1) void fp8_moe_grouped_w13_kernel(
    const Scalar* __restrict__ input, const int32_t* __restrict__ grouped_routes,
    const int32_t* __restrict__ group_experts, const int32_t* __restrict__ group_count,
    const c10::Float8_e4m3fn* __restrict__ weight, const float* __restrict__ scales,
    Scalar* __restrict__ activated,
    int64_t routes, int64_t topk, int64_t experts, int64_t hidden,
    int64_t intermediate, int64_t scale_cols, float limit) {
  constexpr int32_t kBlockN = 4;
  constexpr int32_t kBlockK = 32;
  constexpr int32_t kThreads = kBlockN * kBlockK;
  if (blockIdx.y >= *group_count) {
    return;
  }
  __shared__ float gate_partials[kGroup][kThreads];
  __shared__ float up_partials[kGroup][kThreads];
  const int32_t thread_n = threadIdx.x / 32;
  const int32_t thread_k = threadIdx.x % 8;
  const int32_t token_group = (threadIdx.x % 32) / 8;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kBlockN + thread_n;
  const int32_t assignment = grouped_routes[
      static_cast<int64_t>(blockIdx.y) * kGroup + token_group];
  const int32_t expert = group_experts[blockIdx.y];
  // Recreate exactly the scalar kernel's 32 K partials. Each token's eight
  // lanes visit four independent partial IDs, never folding their sums.
#pragma unroll
  for (int32_t part = 0; part < 4; ++part) {
    const int32_t partial_id = thread_k + part * 8;
    float gate = 0.0f;
    float up = 0.0f;
    // This condition is uniform within each warp, including padded routes.
    // Padding uses input row0 but never writes an activation or output row.
    if (expert >= 0 && expert < experts && row < intermediate) {
      const int64_t token = assignment >= 0 ? assignment / topk : 0;
      const Scalar* input_row = input + token * hidden;
      const int64_t weight_base = static_cast<int64_t>(expert) * 2 * intermediate * hidden;
      const int64_t scale_base = static_cast<int64_t>(expert) * (2 * intermediate / 128) * scale_cols;
      for (int64_t column = static_cast<int64_t>(partial_id) * 16; column < hidden;
           column += kBlockK * 16) {
        const float gate_scale = scales[scale_base + row / 128 * scale_cols + column / 128];
        const float up_scale = scales[scale_base + (intermediate + row) / 128 * scale_cols + column / 128];
        gate += dot16_warp_shared_weight(
            input_row + column, weight + weight_base + row * hidden + column,
            gate_scale, thread_k);
        up += dot16_warp_shared_weight(
            input_row + column, weight + weight_base + (intermediate + row) * hidden + column,
            up_scale, thread_k);
      }
    }
    gate_partials[token_group][thread_n * kBlockK + partial_id] = gate;
    up_partials[token_group][thread_n * kBlockK + partial_id] = up;
  }
  __syncthreads();
  if (thread_k == 0 && assignment >= 0 && row < intermediate &&
      expert >= 0 && expert < experts) {
    float gate = 0.0f;
    float up = 0.0f;
#pragma unroll
    for (int32_t k = 0; k < kBlockK; ++k) {
      gate += gate_partials[token_group][thread_n * kBlockK + k];
      up += up_partials[token_group][thread_n * kBlockK + k];
    }
    if (limit > 0.0f) {
      gate = fminf(gate, limit);
      up = fminf(fmaxf(up, -limit), limit);
    }
    activated[static_cast<int64_t>(assignment) * intermediate + row] =
        static_cast<Scalar>((gate / (1.0f + expf(-gate))) * up);
  }
}

template <typename Scalar, typename Weight, int32_t kGroup = 4>
__global__ __launch_bounds__(128, 1) void fp8_moe_grouped_w2_kernel(
    const Scalar* __restrict__ activated, const Weight* __restrict__ router_weights,
    const int32_t* __restrict__ grouped_routes, const int32_t* __restrict__ group_experts,
    const int32_t* __restrict__ group_count,
    const c10::Float8_e4m3fn* __restrict__ weight, const float* __restrict__ scales,
    Scalar* __restrict__ output,
    int64_t routes, int64_t experts, int64_t hidden,
    int64_t intermediate, int64_t scale_cols) {
  constexpr int32_t kBlockN = 32;
  constexpr int32_t kBlockK = 4;
  constexpr int32_t kThreads = kBlockN * kBlockK;
  if (blockIdx.y >= *group_count) {
    return;
  }
  __shared__ float partials[kGroup][kThreads];
  const int32_t thread_n = threadIdx.x / kBlockK;
  const int32_t thread_k = threadIdx.x % kBlockK;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kBlockN + thread_n;
  int32_t assignments[kGroup];
  const int32_t expert = group_experts[blockIdx.y];
  float accum[kGroup] = {};
#pragma unroll
  for (int32_t g = 0; g < kGroup; ++g) {
    assignments[g] = grouped_routes[static_cast<int64_t>(blockIdx.y) * kGroup + g];
  }
  if (expert >= 0 && expert < experts && row < hidden) {
    const int64_t weight_base = static_cast<int64_t>(expert) * hidden * intermediate;
    const int64_t scale_base = static_cast<int64_t>(expert) * (hidden / 128) * scale_cols;
    for (int64_t column = static_cast<int64_t>(thread_k) * 16; column < intermediate;
         column += kBlockK * 16) {
      const auto decoded = decode_fp8_weights16(weight + weight_base + row * intermediate + column);
      const float scale = scales[scale_base + row / 128 * scale_cols + column / 128];
#pragma unroll
      for (int32_t g = 0; g < kGroup; ++g) {
        if (assignments[g] < 0) {
          continue;
        }
        const Scalar* values = activated + static_cast<int64_t>(assignments[g]) * intermediate + column;
        accum[g] += scale * dot16_decoded_weights(values, decoded);
      }
    }
  }
#pragma unroll
  for (int32_t g = 0; g < kGroup; ++g) {
    partials[g][threadIdx.x] = accum[g];
  }
  __syncthreads();
  if (thread_k == 0 && row < hidden) {
#pragma unroll
    for (int32_t g = 0; g < kGroup; ++g) {
      if (assignments[g] < 0) {
        continue;
      }
      float value = 0.0f;
#pragma unroll
      for (int32_t k = 0; k < kBlockK; ++k) {
        value += partials[g][thread_n * kBlockK + k];
      }
      if (expert >= 0 && expert < experts) {
        value *= musa_convert_to_float(router_weights[assignments[g]]);
      }
      // Invalid routes explicitly write zero, matching the scalar kernel.
      output[static_cast<int64_t>(assignments[g]) * hidden + row] = static_cast<Scalar>(value);
    }
  }
}

template <typename Scalar, typename Weight>
void launch_fp8_moe_grouped_routes(
    const torch::Tensor& input, const torch::Tensor& local_ids,
    const torch::Tensor& topk_weights, const torch::Tensor& w13,
    const torch::Tensor& w13_scale, const torch::Tensor& w2,
    const torch::Tensor& w2_scale, float limit, const torch::Tensor& activated,
    const torch::Tensor& routed_output, const torch::Tensor& output,
    musaStream_t stream) {
  const int64_t tokens = input.size(0);
  const int64_t topk = local_ids.size(1);
  const int64_t routes = tokens * topk;
  CHECK(routes <= std::numeric_limits<int32_t>::max());
  CHECK(w13.size(0) < std::numeric_limits<int32_t>::max() - 2);
  const int32_t experts = static_cast<int32_t>(w13.size(0));
  const int64_t hidden = input.size(1);
  const int64_t intermediate = w2.size(2);
  auto offsets = torch::zeros({experts + 2}, local_ids.options());
  auto group_offsets = torch::empty({experts + 2}, local_ids.options());
  auto cursors = torch::zeros({experts + 1}, local_ids.options());
  auto sorted = torch::empty({routes}, local_ids.options());
  // Four-route padding has at most three unused rows per expert, never the
  // 127-row padding needed by the prefill TensorCore path.
  const int64_t max_groups = (routes + 3) / 4 + experts + 1;
  CHECK(max_groups <= 65535);
  auto grouped_routes = torch::empty({max_groups * 4}, local_ids.options());
  auto group_experts = torch::empty({max_groups}, local_ids.options());
  constexpr int32_t kSortThreads = 256;
  const int32_t blocks = static_cast<int32_t>((routes + kSortThreads - 1) / kSortThreads);
  fp8_moe_count_routes_kernel<<<blocks, kSortThreads, 0, stream>>>(
      local_ids.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), routes, experts);
  fp8_moe_route_offsets_kernel<<<1, 1, 0, stream>>>(
      offsets.data_ptr<int32_t>(), group_offsets.data_ptr<int32_t>(), experts + 2);
  fp8_moe_sort_routes_kernel<<<blocks, kSortThreads, 0, stream>>>(
      local_ids.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(),
      cursors.data_ptr<int32_t>(), sorted.data_ptr<int32_t>(), routes, experts);
  fp8_moe_pack_route_groups_kernel<<<experts + 1, 128, 0, stream>>>(
      offsets.data_ptr<int32_t>(), group_offsets.data_ptr<int32_t>(),
      sorted.data_ptr<int32_t>(), grouped_routes.data_ptr<int32_t>(),
      group_experts.data_ptr<int32_t>());
  const uint32_t route_groups = static_cast<uint32_t>(max_groups);
  const int32_t* group_count = group_offsets.data_ptr<int32_t>() + experts + 1;
  const dim3 w13_grid(static_cast<uint32_t>((intermediate + 3) / 4), route_groups);
  fp8_moe_grouped_w13_kernel<Scalar><<<w13_grid, 128, 0, stream>>>(
      input.data_ptr<Scalar>(), grouped_routes.data_ptr<int32_t>(),
      group_experts.data_ptr<int32_t>(), group_count,
      w13.data_ptr<c10::Float8_e4m3fn>(), w13_scale.data_ptr<float>(),
      activated.data_ptr<Scalar>(), routes, topk, experts, hidden, intermediate,
      w13_scale.size(2), limit);
  const dim3 w2_grid(static_cast<uint32_t>((hidden + 31) / 32), route_groups);
  fp8_moe_grouped_w2_kernel<Scalar, Weight><<<w2_grid, 128, 0, stream>>>(
      activated.data_ptr<Scalar>(), topk_weights.data_ptr<Weight>(),
      grouped_routes.data_ptr<int32_t>(), group_experts.data_ptr<int32_t>(), group_count,
      w2.data_ptr<c10::Float8_e4m3fn>(), w2_scale.data_ptr<float>(),
      routed_output.data_ptr<Scalar>(), routes, experts, hidden, intermediate, w2_scale.size(2));
  const dim3 combine_grid(static_cast<uint32_t>((hidden + 255) / 256),
                          static_cast<uint32_t>(tokens));
  fp8_moe_route_combine_kernel<Scalar><<<combine_grid, 256, 0, stream>>>(
      routed_output.data_ptr<Scalar>(), output.data_ptr<Scalar>(), tokens, topk, hidden);
}

template <typename scalar_t, typename weight_t, int32_t kW13BlockN, int32_t kW2BlockN, int32_t kW13BlockK = 32>
void launch_fp8_moe_gemv(const torch::Tensor& input,
                         const torch::Tensor& local_ids,
                         const torch::Tensor& topk_weights,
                         const torch::Tensor& w13,
                         const torch::Tensor& w13_scale,
                         const torch::Tensor& w2,
                         const torch::Tensor& w2_scale,
                         float swiglu_limit,
                         const torch::Tensor& activated,
                         const torch::Tensor& routed_output,
                         const torch::Tensor& output,
                         musaStream_t stream) {
  constexpr int32_t kW2BlockK = 4;
  const int64_t tokens = input.size(0);
  const int64_t topk = local_ids.size(1);
  const int64_t experts = w13.size(0);
  const int64_t hidden = input.size(1);
  const int64_t intermediate = w2.size(2);
  const dim3 w13_grid(
      static_cast<unsigned int>((intermediate + kW13BlockN - 1) / kW13BlockN),
      static_cast<unsigned int>(topk),
      static_cast<unsigned int>(tokens));
  fp8_moe_w13_gemv_swiglu_kernel<scalar_t, kW13BlockN, kW13BlockK>
      <<<w13_grid, kW13BlockN * kW13BlockK, 0, stream>>>(
          input.data_ptr<scalar_t>(),
          local_ids.data_ptr<int32_t>(),
          w13.data_ptr<c10::Float8_e4m3fn>(),
          w13_scale.data_ptr<float>(),
          activated.data_ptr<scalar_t>(),
          tokens,
          topk,
          experts,
          hidden,
          intermediate,
          w13_scale.size(2),
          swiglu_limit);
  const dim3 w2_grid(
      static_cast<unsigned int>((hidden + kW2BlockN - 1) / kW2BlockN),
      static_cast<unsigned int>(topk),
      static_cast<unsigned int>(tokens));
  fp8_moe_w2_gemv_kernel<scalar_t, weight_t, kW2BlockN, kW2BlockK>
      <<<w2_grid, kW2BlockN * kW2BlockK, 0, stream>>>(
          activated.data_ptr<scalar_t>(),
          topk_weights.data_ptr<weight_t>(),
          local_ids.data_ptr<int32_t>(),
          w2.data_ptr<c10::Float8_e4m3fn>(),
          w2_scale.data_ptr<float>(),
          routed_output.data_ptr<scalar_t>(),
          tokens,
          topk,
          experts,
          hidden,
          intermediate,
          w2_scale.size(2));
  if (output.defined()) {
    constexpr int32_t kCombineThreads = 256;
    const dim3 combine_grid(static_cast<unsigned int>(
                                (hidden + kCombineThreads - 1) / kCombineThreads),
                            static_cast<unsigned int>(tokens));
    fp8_moe_route_combine_kernel<scalar_t>
        <<<combine_grid, kCombineThreads, 0, stream>>>(
            routed_output.data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>(),
            tokens,
            topk,
            hidden);
  }
}

template <typename Scalar, typename Weight>
void dispatch_fp8_moe_tiles(
    const torch::Tensor& input, const torch::Tensor& local_ids,
    const torch::Tensor& topk_weights, const torch::Tensor& w13,
    const torch::Tensor& w13_scale, const torch::Tensor& w2,
    const torch::Tensor& w2_scale, float limit, const torch::Tensor& activated,
    const torch::Tensor& routed_output, const torch::Tensor& output,
    musaStream_t stream) {
  const char* group_env = std::getenv("XLLM_DSV4_MOE_ROUTE_GROUP");
  const std::string route_group = group_env == nullptr ? "1" : group_env;
  CHECK(route_group == "1" || route_group == "4");
  // Preserve the N6 B1 target/draft paths; grouping is opt-in and large-M only.
  const char* min_m_env = std::getenv("XLLM_DSV4_MOE_ROUTE_GROUP_MIN_M");
  const int64_t rg_min_m = min_m_env != nullptr ? std::atoll(min_m_env) : 18;
  if (route_group == "4" && input.size(0) >= rg_min_m && input.size(0) <= 128) {
    launch_fp8_moe_grouped_routes<Scalar, Weight>(
        input, local_ids, topk_weights, w13, w13_scale, w2, w2_scale, limit,
        activated, routed_output, output, stream);
    return;
  }
  const char* fast_env = std::getenv("XLLM_DSV4_MOE_W13_FAST");
  const bool use_fast_w13 = (fast_env == nullptr || fast_env[0] != '0');
  if (use_fast_w13 && input.size(1) % 256 == 0) {
    const char* n32_env = std::getenv("XLLM_DSV4_MOE_W13_N32");
    const bool use_n32 = (n32_env != nullptr && n32_env[0] == '1');
    if (use_n32 && input.size(0) > 1) {
      launch_fp8_moe_gemv<Scalar, Weight, 32, 64, 8>(
          input, local_ids, topk_weights, w13, w13_scale, w2, w2_scale, limit,
          activated, routed_output, output, stream);
    } else {
      launch_fp8_moe_gemv<Scalar, Weight, 16, 64, 16>(
          input, local_ids, topk_weights, w13, w13_scale, w2, w2_scale, limit,
          activated, routed_output, output, stream);
    }
    return;
  }
  const char* w13_env = std::getenv("XLLM_DSV4_MOE_W13_TILE_N");
  const char* w2_env = std::getenv("XLLM_DSV4_MOE_W2_TILE_N");
  const std::string w13_tile = w13_env == nullptr ? "8" : w13_env;
  const std::string w2_tile = w2_env == nullptr ? "64" : w2_env;
  CHECK(w13_tile == "4" || w13_tile == "8" || w13_tile == "16");
  CHECK(w2_tile == "32" || w2_tile == "64" || w2_tile == "128");
  auto launch = [&](auto w13_tag, auto w2_tag) {
    launch_fp8_moe_gemv<Scalar, Weight, decltype(w13_tag)::value,
                       decltype(w2_tag)::value>(
        input, local_ids, topk_weights, w13, w13_scale, w2, w2_scale, limit,
        activated, routed_output, output, stream);
  };
  auto dispatch_w2 = [&](auto w13_tag) {
    if (w2_tile == "64") {
      launch(w13_tag, std::integral_constant<int32_t, 64>{});
    } else if (w2_tile == "128") {
      launch(w13_tag, std::integral_constant<int32_t, 128>{});
    } else {
      launch(w13_tag, std::integral_constant<int32_t, 32>{});
    }
  };
  if (w13_tile == "8") {
    dispatch_w2(std::integral_constant<int32_t, 8>{});
  } else if (w13_tile == "16") {
    dispatch_w2(std::integral_constant<int32_t, 16>{});
  } else {
    dispatch_w2(std::integral_constant<int32_t, 4>{});
  }
}

}  // namespace

torch::Tensor deepseek_v4_fp8_moe_gemv_decode(
    const torch::Tensor& input,
    const torch::Tensor& local_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& w13,
    const torch::Tensor& w13_scale,
    const torch::Tensor& w2,
    const torch::Tensor& w2_scale,
    const torch::Tensor& activated_workspace,
    const torch::Tensor& routed_output_workspace,
    const torch::Tensor& output_workspace,
    double swiglu_limit) {
  CHECK(input.defined() && input.dim() == 2 && input.is_contiguous());
  CHECK(input.size(0) > 0 && input.size(1) > 0 && input.size(1) % 128 == 0);
  CHECK(input.scalar_type() == torch::kBFloat16 ||
        input.scalar_type() == torch::kFloat16);
  CHECK(local_ids.defined() && local_ids.dim() == 2 &&
        local_ids.is_contiguous() && local_ids.scalar_type() == torch::kInt32);
  CHECK(local_ids.size(0) == input.size(0) && local_ids.size(1) > 0 &&
        local_ids.size(1) <= 8);
  CHECK(topk_weights.defined() && topk_weights.dim() == 2 &&
        topk_weights.is_contiguous() &&
        topk_weights.sizes() == local_ids.sizes());
  CHECK(topk_weights.scalar_type() == torch::kFloat32 ||
        topk_weights.scalar_type() == torch::kBFloat16 ||
        topk_weights.scalar_type() == torch::kFloat16);
  CHECK(w13.defined() && w13.dim() == 3 && w13.is_contiguous() &&
        w13.scalar_type() == torch::kFloat8_e4m3fn);
  CHECK(w2.defined() && w2.dim() == 3 && w2.is_contiguous() &&
        w2.scalar_type() == torch::kFloat8_e4m3fn);
  CHECK(w13_scale.defined() && w13_scale.dim() == 3 &&
        w13_scale.is_contiguous() &&
        w13_scale.scalar_type() == torch::kFloat32);
  CHECK(w2_scale.defined() && w2_scale.dim() == 3 && w2_scale.is_contiguous() &&
        w2_scale.scalar_type() == torch::kFloat32);
  CHECK(w13.size(0) == w2.size(0) && w13.size(2) == input.size(1));
  CHECK(w13.size(1) == 2 * w2.size(2) && w2.size(1) == input.size(1));
  CHECK(w13.size(1) % 128 == 0 && w2.size(2) % 128 == 0);
  CHECK(w13_scale.size(0) == w13.size(0) &&
        w13_scale.size(1) == w13.size(1) / 128 &&
        w13_scale.size(2) == w13.size(2) / 128);
  CHECK(w2_scale.size(0) == w2.size(0) &&
        w2_scale.size(1) == w2.size(1) / 128 &&
        w2_scale.size(2) == w2.size(2) / 128);
  CHECK(input.device() == local_ids.device() &&
        input.device() == topk_weights.device() &&
        input.device() == w13.device() &&
        input.device() == w13_scale.device() && input.device() == w2.device() &&
        input.device() == w2_scale.device());
  const std::vector<int64_t> activated_shape{input.size(0) * local_ids.size(1),
                                             w2.size(2)};
  const std::vector<int64_t> routed_output_shape{
      input.size(0) * local_ids.size(1), input.size(1)};
  CHECK(activated_workspace.defined() &&
        activated_workspace.sizes() == activated_shape &&
        activated_workspace.scalar_type() == input.scalar_type() &&
        activated_workspace.device() == input.device() &&
        activated_workspace.is_contiguous());
  CHECK(routed_output_workspace.defined() &&
        routed_output_workspace.sizes() == routed_output_shape &&
        routed_output_workspace.scalar_type() == input.scalar_type() &&
        routed_output_workspace.device() == input.device() &&
        routed_output_workspace.is_contiguous());
  if (output_workspace.defined()) {
    CHECK(output_workspace.sizes() == input.sizes() &&
          output_workspace.scalar_type() == input.scalar_type() &&
          output_workspace.device() == input.device() &&
          output_workspace.is_contiguous());
  }
  float limit = static_cast<float>(swiglu_limit);
  if (!std::isfinite(limit) || limit >= 1000000.0f) {
    limit = 0.0f;
  }
  const XLLMOptionalDeviceGuard device_guard(at::device_of(input));
  const musaStream_t stream = current_musa_stream(input.device());
  AT_DISPATCH_FLOATING_TYPES_AND2(
      torch::kHalf,
      torch::kBFloat16,
      input.scalar_type(),
      "deepseek_v4_fp8_moe_gemv_decode_input",
      [&] {
        if (topk_weights.scalar_type() == torch::kFloat32) {
          dispatch_fp8_moe_tiles<scalar_t, float>(input,
                                               local_ids,
                                               topk_weights,
                                               w13,
                                               w13_scale,
                                               w2,
                                               w2_scale,
                                               limit,
                                               activated_workspace,
                                               routed_output_workspace,
                                               output_workspace,
                                               stream);
        } else if (topk_weights.scalar_type() == torch::kFloat16) {
          dispatch_fp8_moe_tiles<scalar_t, c10::Half>(input,
                                                   local_ids,
                                                   topk_weights,
                                                   w13,
                                                   w13_scale,
                                                   w2,
                                                   w2_scale,
                                                   limit,
                                                   activated_workspace,
                                                   routed_output_workspace,
                                                   output_workspace,
                                                   stream);
        } else {
          dispatch_fp8_moe_tiles<scalar_t, c10::BFloat16>(input,
                                                       local_ids,
                                                       topk_weights,
                                                       w13,
                                                       w13_scale,
                                                       w2,
                                                       w2_scale,
                                                       limit,
                                                       activated_workspace,
                                                       routed_output_workspace,
                                                       output_workspace,
                                                       stream);
        }
      });
  const musaError_t status = musaGetLastError();
  CHECK(status == musaSuccess) << "DeepSeek-V4 FP8 MoE GEMV launch failed: "
                               << musaGetErrorString(status);
  return output_workspace;
}



namespace {

__device__ __forceinline__ void q4_unpack_bf16x8(const uint4& raw, float* out) {
  const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    out[2 * i] = __uint_as_float(w[i] << 16);
    out[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}

__device__ __forceinline__ float q4_sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

template <int32_t kRows>
__global__ void __launch_bounds__(256)
    qwen4_bf16_router_and_shared_gate_kernel(
        const __mt_bfloat16* __restrict__ x,
        const __mt_bfloat16* __restrict__ w_router,
        const __mt_bfloat16* __restrict__ w_sgate,
        __mt_bfloat16* __restrict__ router_out,
        float* __restrict__ sgate_out,
        int32_t num_experts,
        int32_t hidden) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / 32;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % 32;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (col > num_experts) return;
  float acc[kRows];
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) acc[r] = 0.0f;
  const uint4* w_ptr = (col < num_experts)
      ? reinterpret_cast<const uint4*>(w_router + static_cast<int64_t>(col) * hidden)
      : reinterpret_cast<const uint4*>(w_sgate);
  const int32_t vecs = hidden / 8;
  for (int32_t v = lane; v < vecs; v += 32) {
    float wf[8];
    q4_unpack_bf16x8(__ldg(w_ptr + v), wf);
#pragma unroll
    for (int32_t r = 0; r < kRows; ++r) {
      float xf[8];
      q4_unpack_bf16x8(
          __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r) * hidden) + v),
          xf);
#pragma unroll
      for (int32_t e = 0; e < 8; ++e) acc[r] += xf[e] * wf[e];
    }
  }
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    float val = acc[r];
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      val += __shfl_xor_sync(0xffffffffU, val, off, 32);
    }
    if (lane == 0) {
      if (col < num_experts) {
        router_out[static_cast<int64_t>(r) * num_experts + col] =
            __float2bfloat16_rn(val);
      } else {
        sgate_out[r] = q4_sigmoid_f32(val);
      }
    }
  }
}

template <int32_t kRows>
__global__ void __launch_bounds__(256)
    qwen4_bf16_shared_w13_swiglu_kernel(
        const __mt_bfloat16* __restrict__ x,
        const __mt_bfloat16* __restrict__ w13,
        __mt_bfloat16* __restrict__ act,
        int32_t inter,
        int32_t hidden) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / 32;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % 32;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (col >= inter) return;
  float gate[kRows], up[kRows];
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) { gate[r] = 0.0f; up[r] = 0.0f; }
  const uint4* wg_ptr = reinterpret_cast<const uint4*>(w13 + static_cast<int64_t>(col) * hidden);
  const uint4* wu_ptr = reinterpret_cast<const uint4*>(w13 + static_cast<int64_t>(inter + col) * hidden);
  const int32_t vecs = hidden / 8;
  for (int32_t v = lane; v < vecs; v += 32) {
    float gf[8], uf[8];
    q4_unpack_bf16x8(__ldg(wg_ptr + v), gf);
    q4_unpack_bf16x8(__ldg(wu_ptr + v), uf);
#pragma unroll
    for (int32_t r = 0; r < kRows; ++r) {
      float xf[8];
      q4_unpack_bf16x8(
          __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r) * hidden) + v),
          xf);
#pragma unroll
      for (int32_t e = 0; e < 8; ++e) {
        gate[r] += xf[e] * gf[e];
        up[r] += xf[e] * uf[e];
      }
    }
  }
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    float g = gate[r], u = up[r];
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      g += __shfl_xor_sync(0xffffffffU, g, off, 32);
      u += __shfl_xor_sync(0xffffffffU, u, off, 32);
    }
    if (lane == 0) {
      const float gb = __bfloat162float(__float2bfloat16_rn(g));
      const float ub = __bfloat162float(__float2bfloat16_rn(u));
      act[static_cast<int64_t>(r) * inter + col] =
          __float2bfloat16_rn((gb * q4_sigmoid_f32(gb)) * ub);
    }
  }
}

template <int32_t kRows>
__global__ void __launch_bounds__(256)
    qwen4_bf16_shared_w2_add_routed_kernel(
        const __mt_bfloat16* __restrict__ act,
        const __mt_bfloat16* __restrict__ w2,
        const __mt_bfloat16* __restrict__ routed,
        const float* __restrict__ sgate,
        __mt_bfloat16* __restrict__ out,
        int32_t hidden,
        int32_t inter) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / 32;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % 32;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (col >= hidden) return;
  float acc[kRows];
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) acc[r] = 0.0f;
  const uint4* w_ptr = reinterpret_cast<const uint4*>(w2 + static_cast<int64_t>(col) * inter);
  const int32_t vecs = inter / 8;
  for (int32_t v = lane; v < vecs; v += 32) {
    float wf[8];
    q4_unpack_bf16x8(__ldg(w_ptr + v), wf);
#pragma unroll
    for (int32_t r = 0; r < kRows; ++r) {
      float af[8];
      q4_unpack_bf16x8(
          __ldg(reinterpret_cast<const uint4*>(act + static_cast<int64_t>(r) * inter) + v),
          af);
#pragma unroll
      for (int32_t e = 0; e < 8; ++e) acc[r] += af[e] * wf[e];
    }
  }
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    float val = acc[r];
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      val += __shfl_xor_sync(0xffffffffU, val, off, 32);
    }
    if (lane == 0) {
      const float r_val = __bfloat162float(routed[static_cast<int64_t>(r) * hidden + col]);
      const float s_val = __bfloat162float(__float2bfloat16_rn(val)) * sgate[r];
      const float s_bf16 = __bfloat162float(__float2bfloat16_rn(s_val));
      out[static_cast<int64_t>(r) * hidden + col] = __float2bfloat16_rn(r_val + s_bf16);
    }
  }
}


template <int32_t kRows>
__global__ void __launch_bounds__(256)
    qwen4_bf16_shared_w2_route_combine_kernel(
        const __mt_bfloat16* __restrict__ act,
        const __mt_bfloat16* __restrict__ w2,
        const __mt_bfloat16* __restrict__ routed_per_route,
        const float* __restrict__ sgate,
        __mt_bfloat16* __restrict__ out,
        int32_t hidden,
        int32_t inter,
        int32_t topk) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / 32;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % 32;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (col >= hidden) return;
  float acc[kRows];
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) acc[r] = 0.0f;
  const uint4* w_ptr = reinterpret_cast<const uint4*>(w2 + static_cast<int64_t>(col) * inter);
  const int32_t vecs = inter / 8;
  for (int32_t v = lane; v < vecs; v += 32) {
    float wf[8];
    q4_unpack_bf16x8(__ldg(w_ptr + v), wf);
#pragma unroll
    for (int32_t r = 0; r < kRows; ++r) {
      float af[8];
      q4_unpack_bf16x8(
          __ldg(reinterpret_cast<const uint4*>(act + static_cast<int64_t>(r) * inter) + v),
          af);
#pragma unroll
      for (int32_t e = 0; e < 8; ++e) acc[r] += af[e] * wf[e];
    }
  }
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    float val = acc[r];
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      val += __shfl_xor_sync(0xffffffffU, val, off, 32);
    }
    if (lane == 0) {
      float r_sum = 0.0f;
      const __mt_bfloat16* r_base =
          routed_per_route + static_cast<int64_t>(r * topk) * hidden + col;
      for (int32_t k = 0; k < topk; ++k) {
        r_sum += __bfloat162float(r_base[static_cast<int64_t>(k) * hidden]);
      }
      const float r_bf16 = __bfloat162float(__float2bfloat16_rn(r_sum));
      const float s_val = __bfloat162float(__float2bfloat16_rn(val)) * sgate[r];
      const float s_bf16 = __bfloat162float(__float2bfloat16_rn(s_val));
      out[static_cast<int64_t>(r) * hidden + col] = __float2bfloat16_rn(r_bf16 + s_bf16);
    }
  }
}

__global__ void __launch_bounds__(256)
    qwen4_bf16_swiglu_from_merged_kernel(
        const __mt_bfloat16* __restrict__ merged,
        __mt_bfloat16* __restrict__ act_out,
        int32_t rows,
        int32_t merged_stride,
        int32_t gate_offset,
        int32_t inter) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (idx >= rows * inter) return;
  const int32_t r = idx / inter;
  const int32_t c = idx % inter;
  const __mt_bfloat16* row_ptr = merged + static_cast<int64_t>(r) * merged_stride + gate_offset;
  const float g = __bfloat162float(row_ptr[c]);
  const float u = __bfloat162float(row_ptr[inter + c]);
  act_out[idx] = __float2bfloat16_rn((g * q4_sigmoid_f32(g)) * u);
}

__global__ void __launch_bounds__(256)
    qwen4_bf16_combine_gated_shared_and_routed_kernel(
        const __mt_bfloat16* __restrict__ shared_down,
        const __mt_bfloat16* __restrict__ merged,
        const __mt_bfloat16* __restrict__ routed_per_route,
        __mt_bfloat16* __restrict__ out,
        int32_t rows,
        int32_t hidden,
        int32_t merged_stride,
        int32_t sgate_col,
        int32_t topk) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (idx >= rows * hidden) return;
  const int32_t r = idx / hidden;
  const int32_t c = idx % hidden;
  const float sg_logit = __bfloat162float(merged[static_cast<int64_t>(r) * merged_stride + sgate_col]);
  const float sg = q4_sigmoid_f32(sg_logit);
  float r_sum = 0.0f;
  const __mt_bfloat16* r_base =
      routed_per_route + static_cast<int64_t>(r * topk) * hidden + c;
  for (int32_t k = 0; k < topk; ++k) {
    r_sum += __bfloat162float(r_base[static_cast<int64_t>(k) * hidden]);
  }
  const float r_bf16 = __bfloat162float(__float2bfloat16_rn(r_sum));
  const float s_val = __bfloat162float(shared_down[idx]) * sg;
  const float s_bf16 = __bfloat162float(__float2bfloat16_rn(s_val));
  out[idx] = __float2bfloat16_rn(r_bf16 + s_bf16);
}

#define DISPATCH_Q4_ROWS(M, CALL)   switch (M) {     case 1: CALL(1); break;     case 2: CALL(2); break;     case 3: CALL(3); break;     case 4: CALL(4); break;     case 5: CALL(5); break;     case 6: CALL(6); break;     case 7: CALL(7); break;     case 8: CALL(8); break;     default: CHECK(false) << "unsupported M=" << (M);   }

}  // namespace

std::pair<torch::Tensor, torch::Tensor> qwen4_moe_router_and_shared_gate_bf16(
    const torch::Tensor& hidden_states,
    const torch::Tensor& router_weight,
    const torch::Tensor& shared_gate_weight) {
  const int64_t rows = hidden_states.size(0);
  const int64_t hidden = hidden_states.size(1);
  const int64_t num_experts = router_weight.size(0);
  auto router_out = torch::empty({rows, num_experts}, hidden_states.options());
  auto sgate_out = torch::empty({rows}, hidden_states.options().dtype(torch::kFloat32));
  const XLLMDeviceGuard device_guard(hidden_states.device());
  const musaStream_t stream = current_musa_stream(hidden_states.device());
  const auto* x_ptr = reinterpret_cast<const __mt_bfloat16*>(hidden_states.data_ptr<at::BFloat16>());
  const auto* wr_ptr = reinterpret_cast<const __mt_bfloat16*>(router_weight.data_ptr<at::BFloat16>());
  const auto* wsg_ptr = reinterpret_cast<const __mt_bfloat16*>(shared_gate_weight.data_ptr<at::BFloat16>());
  auto* ro_ptr = reinterpret_cast<__mt_bfloat16*>(router_out.data_ptr<at::BFloat16>());
  auto* sg_ptr = sgate_out.data_ptr<float>();
  const int32_t blocks = static_cast<int32_t>((num_experts + 1 + 7) / 8);
#define LAUNCH_RSG(R)   qwen4_bf16_router_and_shared_gate_kernel<R><<<blocks, 256, 0, stream>>>(       x_ptr, wr_ptr, wsg_ptr, ro_ptr, sg_ptr,       static_cast<int32_t>(num_experts), static_cast<int32_t>(hidden))
  DISPATCH_Q4_ROWS(rows, LAUNCH_RSG);
#undef LAUNCH_RSG
  check_musa_kernel_launch("qwen4_bf16_router_and_shared_gate");
  return {router_out, sgate_out};
}

torch::Tensor qwen4_moe_shared_mlp_add_routed_bf16(
    const torch::Tensor& hidden_states,
    const torch::Tensor& w13_shared,
    const torch::Tensor& w2_shared,
    const torch::Tensor& routed_output,
    const torch::Tensor& sgate_sigmoid) {
  const int64_t rows = hidden_states.size(0);
  const int64_t hidden = hidden_states.size(1);
  const int64_t inter = w2_shared.size(1);
  auto act = torch::empty({rows, inter}, hidden_states.options());
  auto out = torch::empty_like(routed_output);
  const XLLMDeviceGuard device_guard(hidden_states.device());
  const musaStream_t stream = current_musa_stream(hidden_states.device());
  const auto* x_ptr = reinterpret_cast<const __mt_bfloat16*>(hidden_states.data_ptr<at::BFloat16>());
  const auto* w13_ptr = reinterpret_cast<const __mt_bfloat16*>(w13_shared.data_ptr<at::BFloat16>());
  const auto* w2_ptr = reinterpret_cast<const __mt_bfloat16*>(w2_shared.data_ptr<at::BFloat16>());
  const auto* r_ptr = reinterpret_cast<const __mt_bfloat16*>(routed_output.data_ptr<at::BFloat16>());
  auto* a_ptr = reinterpret_cast<__mt_bfloat16*>(act.data_ptr<at::BFloat16>());
  auto* o_ptr = reinterpret_cast<__mt_bfloat16*>(out.data_ptr<at::BFloat16>());
  const float* sg_ptr = sgate_sigmoid.data_ptr<float>();
  const int32_t b1 = static_cast<int32_t>((inter + 7) / 8);
  const int32_t b2 = static_cast<int32_t>((hidden + 7) / 8);
#define LAUNCH_SMLP(R)   qwen4_bf16_shared_w13_swiglu_kernel<R><<<b1, 256, 0, stream>>>(       x_ptr, w13_ptr, a_ptr, static_cast<int32_t>(inter), static_cast<int32_t>(hidden));   qwen4_bf16_shared_w2_add_routed_kernel<R><<<b2, 256, 0, stream>>>(       a_ptr, w2_ptr, r_ptr, sg_ptr, o_ptr, static_cast<int32_t>(hidden), static_cast<int32_t>(inter))
  DISPATCH_Q4_ROWS(rows, LAUNCH_SMLP);
#undef LAUNCH_SMLP
  check_musa_kernel_launch("qwen4_bf16_shared_mlp_add_routed");
  return out;
}


torch::Tensor qwen4_moe_shared_mlp_route_combine_bf16(
    const torch::Tensor& hidden_states,
    const torch::Tensor& w13_shared,
    const torch::Tensor& w2_shared,
    const torch::Tensor& routed_per_route,
    int64_t topk,
    const torch::Tensor& sgate_sigmoid) {
  const int64_t rows = hidden_states.size(0);
  const int64_t hidden = hidden_states.size(1);
  const int64_t inter = w2_shared.size(1);
  auto act = torch::empty({rows, inter}, hidden_states.options());
  auto out = torch::empty({rows, hidden}, hidden_states.options());
  const XLLMDeviceGuard device_guard(hidden_states.device());
  const musaStream_t stream = current_musa_stream(hidden_states.device());
  const auto* x_ptr = reinterpret_cast<const __mt_bfloat16*>(hidden_states.data_ptr<at::BFloat16>());
  const auto* w13_ptr = reinterpret_cast<const __mt_bfloat16*>(w13_shared.data_ptr<at::BFloat16>());
  const auto* w2_ptr = reinterpret_cast<const __mt_bfloat16*>(w2_shared.data_ptr<at::BFloat16>());
  const auto* r_ptr = reinterpret_cast<const __mt_bfloat16*>(routed_per_route.data_ptr<at::BFloat16>());
  auto* a_ptr = reinterpret_cast<__mt_bfloat16*>(act.data_ptr<at::BFloat16>());
  auto* o_ptr = reinterpret_cast<__mt_bfloat16*>(out.data_ptr<at::BFloat16>());
  const float* sg_ptr = sgate_sigmoid.data_ptr<float>();
  const int32_t b1 = static_cast<int32_t>((inter + 7) / 8);
  const int32_t b2 = static_cast<int32_t>((hidden + 7) / 8);
#define LAUNCH_SMLPRC(R)   qwen4_bf16_shared_w13_swiglu_kernel<R><<<b1, 256, 0, stream>>>(       x_ptr, w13_ptr, a_ptr, static_cast<int32_t>(inter), static_cast<int32_t>(hidden));   qwen4_bf16_shared_w2_route_combine_kernel<R><<<b2, 256, 0, stream>>>(       a_ptr, w2_ptr, r_ptr, sg_ptr, o_ptr, static_cast<int32_t>(hidden),       static_cast<int32_t>(inter), static_cast<int32_t>(topk))
  DISPATCH_Q4_ROWS(rows, LAUNCH_SMLPRC);
#undef LAUNCH_SMLPRC
  check_musa_kernel_launch("qwen4_bf16_shared_mlp_route_combine");
  return out;
}

torch::Tensor qwen4_moe_swiglu_from_merged_bf16(
    const torch::Tensor& merged,
    int64_t gate_offset,
    int64_t inter) {
  const int64_t rows = merged.size(0);
  const int64_t stride = merged.size(1);
  auto act = torch::empty({rows, inter}, merged.options());
  const XLLMDeviceGuard device_guard(merged.device());
  const musaStream_t stream = current_musa_stream(merged.device());
  const int32_t total = static_cast<int32_t>(rows * inter);
  qwen4_bf16_swiglu_from_merged_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(merged.data_ptr<at::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(act.data_ptr<at::BFloat16>()),
      static_cast<int32_t>(rows),
      static_cast<int32_t>(stride),
      static_cast<int32_t>(gate_offset),
      static_cast<int32_t>(inter));
  check_musa_kernel_launch("qwen4_bf16_swiglu_from_merged");
  return act;
}

torch::Tensor qwen4_moe_combine_gated_shared_and_routed_bf16(
    const torch::Tensor& shared_down,
    const torch::Tensor& merged,
    const torch::Tensor& routed_per_route,
    int64_t sgate_col,
    int64_t topk) {
  const int64_t rows = shared_down.size(0);
  const int64_t hidden = shared_down.size(1);
  const int64_t stride = merged.size(1);
  auto out = torch::empty_like(shared_down);
  const XLLMDeviceGuard device_guard(shared_down.device());
  const musaStream_t stream = current_musa_stream(shared_down.device());
  const int32_t total = static_cast<int32_t>(rows * hidden);
  qwen4_bf16_combine_gated_shared_and_routed_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(shared_down.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(merged.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(routed_per_route.data_ptr<at::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(out.data_ptr<at::BFloat16>()),
      static_cast<int32_t>(rows),
      static_cast<int32_t>(hidden),
      static_cast<int32_t>(stride),
      static_cast<int32_t>(sgate_col),
      static_cast<int32_t>(topk));
  check_musa_kernel_launch("qwen4_bf16_combine_gated_shared_and_routed");
  return out;
}

}  // namespace xllm::kernel::musa
