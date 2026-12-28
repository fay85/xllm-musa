/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <torch_musa/csrc/core/MUSAGuard.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/qwen4/kernel_utils.cuh"

namespace xllm::kernel::musa {
namespace {

using Bf16 = __mt_bfloat16;
using Half4 = _Float16 __attribute__((ext_vector_type(4)));

constexpr int32_t kWarpSize = 32;
constexpr int32_t kTopK = 8;
constexpr int32_t kDecodeHidden = 2048;
constexpr int32_t kDecodeIntermediate = 256;
constexpr int32_t kRowsPerTile = 8;
constexpr int32_t kMaxRouterRows = 32;
constexpr int32_t kTileAssignments = kMaxRouterRows * kTopK;
constexpr int32_t kFp8RoutesPerBlock = 2;
constexpr int32_t kBf16RoutesPerBlock = 4;
static_assert(kTopK % kFp8RoutesPerBlock == 0);
static_assert(kTopK % kBf16RoutesPerBlock == 0);
constexpr int32_t kSortedAsgnBits = 10;
constexpr int32_t kSortedAsgnMask = (1 << kSortedAsgnBits) - 1;  // 1023

__device__ __forceinline__ float bf16_round(float value) {
  return __bfloat162float(__float2bfloat16_rn(value));
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t pair) {
  return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t pair) {
  return __uint_as_float(pair & 0xffff0000u);
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

template <bool kBf16>
__device__ __forceinline__ Bf16 swiglu_to_bf16(float gate, float up) {
  if constexpr (kBf16) {
    gate = bf16_round(gate);
    up = bf16_round(up);
    gate = bf16_round(gate * fast_sigmoid(gate));
  } else {
    gate = gate * fast_sigmoid(gate);
  }
  return __float2bfloat16_rn(gate * up);
}

__device__ __forceinline__ bool topk_better(float va,
                                            int32_t ia,
                                            float vb,
                                            int32_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ bool try_bf16_topk8(const float* vals,
                                               const int32_t* idxs,
                                               float* top_v,
                                               int32_t* top_i) {
  uint32_t keys[8];
  bool has_nan = false;
#pragma unroll
  for (int32_t index = 0; index < 8; ++index) {
    uint32_t bits = __float_as_uint(vals[index]) >> 16;
    has_nan |= (bits & 0x7fffu) > 0x7f80u;
    if (bits == 0x8000u) {
      bits = 0;
    }
    const uint32_t score = bits ^ ((bits & 0x8000u) ? 0xffffu : 0x8000u);
    keys[index] = (score << 16) | (0xffffu - idxs[index]);
  }
  if (__any_sync(0xffffffffu, has_nan)) {
    return false;
  }
#pragma unroll
  for (int32_t choice = 0; choice < kTopK; ++choice) {
    uint32_t best = keys[0];
#pragma unroll
    for (int32_t index = 1; index < 8; ++index) {
      best = max(best, keys[index]);
    }
#pragma unroll
    for (int32_t off = kWarpSize / 2; off > 0; off >>= 1) {
      best = max(best, __shfl_xor_sync(0xffffffffu, best, off, kWarpSize));
    }
    top_i[choice] = 0xffffu - (best & 0xffffu);
    const uint32_t score = best >> 16;
    const uint32_t bits = score ^ ((score & 0x8000u) ? 0x8000u : 0xffffu);
    top_v[choice] = __uint_as_float(bits << 16);
    constexpr uint32_t kNegInfScore = 0xffffu ^ 0xff80u;
#pragma unroll
    for (int32_t index = 0; index < 8; ++index) {
      if (keys[index] == best) {
        keys[index] = (kNegInfScore << 16) | (0xffffu - idxs[index]);
      }
    }
  }
  return true;
}

// One warp per row. Sort locally for L2 reuse, keeping global assignment
// indices so each expert writes the original token and route.
template <typename logit_t, bool kSortAssignments>
__global__ void moe_softmax_topk8_kernel(
    const logit_t* __restrict__ router_logits,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_assignments,
    int32_t num_tokens,
    int32_t num_experts) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / kWarpSize;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % kWarpSize;
  __shared__ int32_t s_ids[kTileAssignments];

  const int32_t tile_rows = blockDim.x / kWarpSize;
  const int32_t start = blockIdx.x * tile_rows;
  const int32_t row = start + warp;
  if (row < num_tokens) {
    const logit_t* row_ptr =
        router_logits + static_cast<int64_t>(row) * num_experts;
    float vals[8];
    int32_t idxs[8];
    if constexpr (std::is_same_v<logit_t, Bf16>) {
      if (num_experts == 256) {
        const uint4 raw = reinterpret_cast<const uint4*>(row_ptr)[lane];
        vals[0] = bf16_lo_to_f32(raw.x);
        vals[1] = bf16_hi_to_f32(raw.x);
        vals[2] = bf16_lo_to_f32(raw.y);
        vals[3] = bf16_hi_to_f32(raw.y);
        vals[4] = bf16_lo_to_f32(raw.z);
        vals[5] = bf16_hi_to_f32(raw.z);
        vals[6] = bf16_lo_to_f32(raw.w);
        vals[7] = bf16_hi_to_f32(raw.w);
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          idxs[i] = lane * 8 + i;
        }
      } else {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t e = lane * 8 + i;
          idxs[i] = e;
          vals[i] =
              (e < num_experts) ? __bfloat162float(row_ptr[e]) : -INFINITY;
        }
      }
    } else {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t e = lane * 8 + i;
        idxs[i] = e;
        vals[i] = (e < num_experts) ? row_ptr[e] : -INFINITY;
      }
    }

    float top_v[kTopK];
    int32_t top_i[kTopK];
    bool selected = false;
    if constexpr (std::is_same_v<logit_t, Bf16>) {
      selected = try_bf16_topk8(vals, idxs, top_v, top_i);
    }
    if (!selected) {
#pragma unroll
      for (int32_t choice = 0; choice < kTopK; ++choice) {
        float best_v = vals[0];
        int32_t best_i = idxs[0];
#pragma unroll
        for (int32_t index = 1; index < 8; ++index) {
          if (topk_better(vals[index], idxs[index], best_v, best_i)) {
            best_v = vals[index];
            best_i = idxs[index];
          }
        }
#pragma unroll
        for (int32_t off = kWarpSize / 2; off > 0; off >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, kWarpSize);
          const int32_t oi =
              __shfl_xor_sync(0xffffffffu, best_i, off, kWarpSize);
          if (topk_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
          }
        }
        if ((best_i >> 3) == lane) {
          vals[best_i & 7] = -INFINITY;
        }
        top_v[choice] = best_v;
        top_i[choice] = best_i;
      }
    }

    if (lane == 0) {
      const float max_v = top_v[0];
      float w[kTopK];
      float sum_w = 0.0f;
#pragma unroll
      for (int32_t k = 0; k < kTopK; ++k) {
        w[k] = __expf(top_v[k] - max_v);
        sum_w += w[k];
      }
      const float inv_sum = 1.0f / sum_w;
      const int32_t base = row * kTopK;
#pragma unroll
      for (int32_t choice = 0; choice < kTopK; ++choice) {
        topk_weights[base + choice] = w[choice] * inv_sum;
        topk_ids[base + choice] = top_i[choice];
        if constexpr (kSortAssignments) {
          s_ids[warp * kTopK + choice] =
              (top_i[choice] << kSortedAsgnBits) | (base + choice);
        }
      }
    }
  }

  if constexpr (kSortAssignments) {
    __syncthreads();
    const int32_t total_assign = min(tile_rows, num_tokens - start) * kTopK;
    const int32_t assignment = static_cast<int32_t>(threadIdx.x);
    if (assignment < total_assign) {
      const int32_t key = s_ids[assignment];
      int32_t rank = 0;
#pragma unroll 8
      for (int32_t other_index = 0; other_index < total_assign; ++other_index) {
        rank += s_ids[other_index] < key;
      }
      sorted_assignments[start * kTopK + rank] = key;
    }
  }
}

template <int32_t kBlockN, int32_t kBlockK, bool kUseSorted, bool kFixed>
__global__ void moe_w13_fp8_swiglu_kernel(
    const Bf16* __restrict__ input,
    const int32_t* __restrict__ local_ids,
    const int32_t* __restrict__ sorted_assignments,
    const uint8_t* __restrict__ weight,
    const float* __restrict__ weight_scale,
    Bf16* __restrict__ activated,
    int64_t num_tokens,
    int64_t topk,
    int64_t num_experts,
    int64_t runtime_hidden,
    int64_t runtime_intermediate) {
  using Index = std::conditional_t<kFixed, int32_t, int64_t>;
  const Index hidden = kFixed ? kDecodeHidden : runtime_hidden;
  const Index intermediate =
      kFixed ? kDecodeIntermediate : runtime_intermediate;
  const Index scale_k_cols = hidden / 128;
  static_assert(kBlockK <= 32 && (kBlockK & (kBlockK - 1)) == 0);
  constexpr int32_t kRoutes = kFixed ? kFp8RoutesPerBlock : 1;
  const int32_t thread_n = (threadIdx.x / kBlockK) % kBlockN;
  const int32_t thread_k = threadIdx.x % kBlockK;
  Index assignment;
  Index token;
  int32_t expert;
  if constexpr (kUseSorted) {
    const int32_t route =
        blockIdx.x * kRoutes + threadIdx.x / (kBlockK * kBlockN);
    const int32_t packed = sorted_assignments[route];
    expert = packed >> kSortedAsgnBits;
    assignment = packed & kSortedAsgnMask;
    token = assignment >> 3;
  } else {
    const Index route = blockIdx.x;
    token = blockIdx.y;
    assignment = token * topk + route;
    expert = (token < num_tokens) ? local_ids[assignment] : -1;
  }
  const Index n_tile = blockIdx.z;
  const Index output_n = n_tile * kBlockN + thread_n;
  const bool valid =
      expert >= 0 && expert < num_experts && output_n < intermediate;
  float gate = 0.0f;
  float up = 0.0f;
  if (valid) {
    const Bf16* input_row = input + token * hidden;
    const Index expert_weight_offset =
        static_cast<Index>(expert) * 2 * intermediate * hidden;
    const Index expert_scale_offset =
        static_cast<Index>(expert) * (2 * intermediate / 128) * scale_k_cols;
    const Index gate_row = output_n;
    const Index up_row = intermediate + output_n;
    const uint8_t* w_gate = weight + expert_weight_offset + gate_row * hidden;
    const uint8_t* w_up = weight + expert_weight_offset + up_row * hidden;
    const float* s_gate =
        weight_scale + expert_scale_offset + (gate_row / 128) * scale_k_cols;
    const float* s_up =
        weight_scale + expert_scale_offset + (up_row / 128) * scale_k_cols;
    for (Index column = static_cast<Index>(thread_k) * 16; column < hidden;
         column += static_cast<Index>(kBlockK) * 16) {
      const uint4 wg_u = *reinterpret_cast<const uint4*>(w_gate + column);
      const uint4 wu_u = *reinterpret_cast<const uint4*>(w_up + column);
      const uint4 in0 = *reinterpret_cast<const uint4*>(input_row + column);
      const uint4 in1 = *reinterpret_cast<const uint4*>(input_row + column + 8);
      const Index scale_k = column >> 7;
      const float gate_scale = s_gate[scale_k];
      const float up_scale = s_up[scale_k];
      const uint32_t wg_words[4] = {wg_u.x, wg_u.y, wg_u.z, wg_u.w};
      const uint32_t wu_words[4] = {wu_u.x, wu_u.y, wu_u.z, wu_u.w};
      const uint32_t in_words[8] = {
          in0.x, in0.y, in0.z, in0.w, in1.x, in1.y, in1.z, in1.w};
      float dot_gate = 0.0f;
      float dot_up = 0.0f;
#pragma unroll
      for (int32_t chunk = 0; chunk < 4; ++chunk) {
        Half4 hg;
        Half4 hu;
        asm("CVT.RTE.DENORM.BST4 %0.f16, %1.e4m3;"
            : "=R"(hg)
            : "R"(wg_words[chunk]));
        asm("CVT.RTE.DENORM.BST4 %0.f16, %1.e4m3;"
            : "=R"(hu)
            : "R"(wu_words[chunk]));
        const uint32_t pair0 = in_words[chunk * 2];
        const uint32_t pair1 = in_words[chunk * 2 + 1];
        const float x0 = bf16_lo_to_f32(pair0);
        const float x1 = bf16_hi_to_f32(pair0);
        const float x2 = bf16_lo_to_f32(pair1);
        const float x3 = bf16_hi_to_f32(pair1);
        dot_gate = fmaf(x0, static_cast<float>(hg[0]), dot_gate);
        dot_up = fmaf(x0, static_cast<float>(hu[0]), dot_up);
        dot_gate = fmaf(x1, static_cast<float>(hg[1]), dot_gate);
        dot_up = fmaf(x1, static_cast<float>(hu[1]), dot_up);
        dot_gate = fmaf(x2, static_cast<float>(hg[2]), dot_gate);
        dot_up = fmaf(x2, static_cast<float>(hu[2]), dot_up);
        dot_gate = fmaf(x3, static_cast<float>(hg[3]), dot_gate);
        dot_up = fmaf(x3, static_cast<float>(hu[3]), dot_up);
      }
      gate = fmaf(gate_scale, dot_gate, gate);
      up = fmaf(up_scale, dot_up, up);
    }
  }
#pragma unroll
  for (int32_t offset = kBlockK / 2; offset > 0; offset >>= 1) {
    gate += __shfl_xor_sync(0xffffffffu, gate, offset, kBlockK);
    up += __shfl_xor_sync(0xffffffffu, up, offset, kBlockK);
  }
  if (thread_k == 0 && valid) {
    activated[assignment * intermediate + output_n] =
        swiglu_to_bf16<false>(gate, up);
  }
}

template <int32_t kBlockN, int32_t kBlockK, bool kUseSorted, bool kFixed>
__global__ void moe_w13_bf16_swiglu_kernel(
    const Bf16* __restrict__ input,
    const int32_t* __restrict__ local_ids,
    const int32_t* __restrict__ sorted_assignments,
    const Bf16* __restrict__ weight,
    Bf16* __restrict__ activated,
    int64_t num_tokens,
    int64_t topk,
    int64_t num_experts,
    int64_t runtime_hidden,
    int64_t runtime_intermediate) {
  using Index = std::conditional_t<kFixed, int32_t, int64_t>;
  const Index hidden = kFixed ? kDecodeHidden : runtime_hidden;
  const Index intermediate =
      kFixed ? kDecodeIntermediate : runtime_intermediate;
  constexpr int32_t kRoutes = kFixed ? kBf16RoutesPerBlock : 1;
  static_assert(kBlockK <= 32 && (kBlockK & (kBlockK - 1)) == 0);
  const int32_t thread_n = (threadIdx.x / kBlockK) % kBlockN;
  const int32_t thread_k = threadIdx.x % kBlockK;
  Index assignment;
  Index token;
  int32_t expert;
  if constexpr (kUseSorted) {
    const int32_t route =
        blockIdx.x * kRoutes + threadIdx.x / (kBlockK * kBlockN);
    const int32_t packed = sorted_assignments[route];
    expert = packed >> kSortedAsgnBits;
    assignment = packed & kSortedAsgnMask;
    token = assignment >> 3;
  } else {
    const Index route = blockIdx.x;
    token = blockIdx.y;
    assignment = token * topk + route;
    expert = (token < num_tokens) ? local_ids[assignment] : -1;
  }
  const Index n_tile = blockIdx.z;
  const Index output_n = n_tile * kBlockN + thread_n;
  const bool valid =
      expert >= 0 && expert < num_experts && output_n < intermediate;
  float gate = 0.0f;
  float up = 0.0f;
  if (valid) {
    const Bf16* input_row = input + token * hidden;
    const Index expert_weight_offset =
        static_cast<Index>(expert) * 2 * intermediate * hidden;
    const Bf16* w_gate = weight + expert_weight_offset + output_n * hidden;
    const Bf16* w_up =
        weight + expert_weight_offset + (intermediate + output_n) * hidden;
    for (Index column = static_cast<Index>(thread_k) * 8; column < hidden;
         column += static_cast<Index>(kBlockK) * 8) {
      const uint4 in_u = *reinterpret_cast<const uint4*>(input_row + column);
      const uint4 wg_u = *reinterpret_cast<const uint4*>(w_gate + column);
      const uint4 wu_u = *reinterpret_cast<const uint4*>(w_up + column);
      const uint32_t in_words[4] = {in_u.x, in_u.y, in_u.z, in_u.w};
      const uint32_t wg_words[4] = {wg_u.x, wg_u.y, wg_u.z, wg_u.w};
      const uint32_t wu_words[4] = {wu_u.x, wu_u.y, wu_u.z, wu_u.w};
#pragma unroll
      for (int32_t pair_idx = 0; pair_idx < 4; ++pair_idx) {
        const float x0 = bf16_lo_to_f32(in_words[pair_idx]);
        const float x1 = bf16_hi_to_f32(in_words[pair_idx]);
        gate = fmaf(x0, bf16_lo_to_f32(wg_words[pair_idx]), gate);
        up = fmaf(x0, bf16_lo_to_f32(wu_words[pair_idx]), up);
        gate = fmaf(x1, bf16_hi_to_f32(wg_words[pair_idx]), gate);
        up = fmaf(x1, bf16_hi_to_f32(wu_words[pair_idx]), up);
      }
    }
  }
#pragma unroll
  for (int32_t offset = kBlockK / 2; offset > 0; offset >>= 1) {
    gate += __shfl_xor_sync(0xffffffffu, gate, offset, kBlockK);
    up += __shfl_xor_sync(0xffffffffu, up, offset, kBlockK);
  }
  if (thread_k == 0 && valid) {
    activated[assignment * intermediate + output_n] =
        swiglu_to_bf16<true>(gate, up);
  }
}

template <int32_t kBlockN, int32_t kBlockK, bool kUseSorted, bool kFixed>
__global__ void moe_w2_fp8_gemv_kernel(
    const Bf16* __restrict__ activated,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ local_ids,
    const int32_t* __restrict__ sorted_assignments,
    const uint8_t* __restrict__ weight,
    const float* __restrict__ weight_scale,
    Bf16* __restrict__ routed_output,
    int64_t num_tokens,
    int64_t topk,
    int64_t num_experts,
    int64_t runtime_hidden,
    int64_t runtime_intermediate) {
  using Index = std::conditional_t<kFixed, int32_t, int64_t>;
  const Index hidden = kFixed ? kDecodeHidden : runtime_hidden;
  const Index intermediate =
      kFixed ? kDecodeIntermediate : runtime_intermediate;
  const Index scale_k_cols = intermediate / 128;
  static_assert(kBlockK <= 32 && (kBlockK & (kBlockK - 1)) == 0);
  constexpr int32_t kRoutes = kFixed ? kFp8RoutesPerBlock : 1;
  const int32_t thread_n = (threadIdx.x / kBlockK) % kBlockN;
  const int32_t thread_k = threadIdx.x % kBlockK;
  Index assignment;
  Index token;
  int32_t expert;
  if constexpr (kUseSorted) {
    const int32_t route =
        blockIdx.x * kRoutes + threadIdx.x / (kBlockK * kBlockN);
    const int32_t packed = sorted_assignments[route];
    expert = packed >> kSortedAsgnBits;
    assignment = packed & kSortedAsgnMask;
    token = assignment >> 3;
  } else {
    const Index route = blockIdx.x;
    token = blockIdx.y;
    assignment = token * topk + route;
    expert = (token < num_tokens) ? local_ids[assignment] : -1;
  }
  const Index n_tile = blockIdx.z;
  const Index output_n = n_tile * kBlockN + thread_n;
  const bool valid = expert >= 0 && expert < num_experts && output_n < hidden;
  float value = 0.0f;
  if (valid) {
    const Bf16* activated_row = activated + assignment * intermediate;
    const Index expert_weight_offset =
        static_cast<Index>(expert) * hidden * intermediate;
    const Index expert_scale_offset =
        static_cast<Index>(expert) * (hidden / 128) * scale_k_cols;
    const uint8_t* w_row =
        weight + expert_weight_offset + output_n * intermediate;
    const float* s_row =
        weight_scale + expert_scale_offset + (output_n / 128) * scale_k_cols;
    for (Index column = static_cast<Index>(thread_k) * 16;
         column < intermediate;
         column += static_cast<Index>(kBlockK) * 16) {
      const uint4 w_u = *reinterpret_cast<const uint4*>(w_row + column);
      const uint4 a0 = *reinterpret_cast<const uint4*>(activated_row + column);
      const uint4 a1 =
          *reinterpret_cast<const uint4*>(activated_row + column + 8);
      const uint32_t w_words[4] = {w_u.x, w_u.y, w_u.z, w_u.w};
      const uint32_t a_words[8] = {
          a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      float dot = 0.0f;
#pragma unroll
      for (int32_t chunk = 0; chunk < 4; ++chunk) {
        Half4 hw;
        asm("CVT.RTE.DENORM.BST4 %0.f16, %1.e4m3;"
            : "=R"(hw)
            : "R"(w_words[chunk]));
        const uint32_t pair0 = a_words[chunk * 2];
        const uint32_t pair1 = a_words[chunk * 2 + 1];
        dot = fmaf(bf16_lo_to_f32(pair0), static_cast<float>(hw[0]), dot);
        dot = fmaf(bf16_hi_to_f32(pair0), static_cast<float>(hw[1]), dot);
        dot = fmaf(bf16_lo_to_f32(pair1), static_cast<float>(hw[2]), dot);
        dot = fmaf(bf16_hi_to_f32(pair1), static_cast<float>(hw[3]), dot);
      }
      value = fmaf(s_row[column >> 7], dot, value);
    }
  }
#pragma unroll
  for (int32_t offset = kBlockK / 2; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset, kBlockK);
  }
  if (thread_k == 0 && token < num_tokens && output_n < hidden) {
    if (valid) {
      value *= topk_weights[assignment];
    }
    routed_output[assignment * hidden + output_n] = __float2bfloat16_rn(value);
  }
}

template <int32_t kBlockN, int32_t kBlockK, bool kUseSorted, bool kFixed>
__global__ void moe_w2_bf16_gemv_kernel(
    const Bf16* __restrict__ activated,
    const int32_t* __restrict__ local_ids,
    const int32_t* __restrict__ sorted_assignments,
    const Bf16* __restrict__ weight,
    Bf16* __restrict__ routed_output,
    int64_t num_tokens,
    int64_t topk,
    int64_t num_experts,
    int64_t runtime_hidden,
    int64_t runtime_intermediate) {
  using Index = std::conditional_t<kFixed, int32_t, int64_t>;
  const Index hidden = kFixed ? kDecodeHidden : runtime_hidden;
  const Index intermediate =
      kFixed ? kDecodeIntermediate : runtime_intermediate;
  constexpr int32_t kRoutes = kFixed ? kBf16RoutesPerBlock : 1;
  static_assert(kBlockK <= 32 && (kBlockK & (kBlockK - 1)) == 0);
  const int32_t thread_n = (threadIdx.x / kBlockK) % kBlockN;
  const int32_t thread_k = threadIdx.x % kBlockK;
  Index assignment;
  Index token;
  int32_t expert;
  if constexpr (kUseSorted) {
    const int32_t route =
        blockIdx.x * kRoutes + threadIdx.x / (kBlockK * kBlockN);
    const int32_t packed = sorted_assignments[route];
    expert = packed >> kSortedAsgnBits;
    assignment = packed & kSortedAsgnMask;
    token = assignment >> 3;
  } else {
    const Index route = blockIdx.x;
    token = blockIdx.y;
    assignment = token * topk + route;
    expert = (token < num_tokens) ? local_ids[assignment] : -1;
  }
  const Index n_tile = blockIdx.z;
  const Index output_n = n_tile * kBlockN + thread_n;
  const bool valid = expert >= 0 && expert < num_experts && output_n < hidden;
  float value = 0.0f;
  if (valid) {
    const Bf16* activated_row = activated + assignment * intermediate;
    const Index expert_weight_offset =
        static_cast<Index>(expert) * hidden * intermediate;
    const Bf16* w_row = weight + expert_weight_offset + output_n * intermediate;
    for (Index column = static_cast<Index>(thread_k) * 8; column < intermediate;
         column += static_cast<Index>(kBlockK) * 8) {
      const uint4 act_u =
          *reinterpret_cast<const uint4*>(activated_row + column);
      const uint4 w_u = *reinterpret_cast<const uint4*>(w_row + column);
      const uint32_t act_words[4] = {act_u.x, act_u.y, act_u.z, act_u.w};
      const uint32_t w_words[4] = {w_u.x, w_u.y, w_u.z, w_u.w};
#pragma unroll
      for (int32_t pair_idx = 0; pair_idx < 4; ++pair_idx) {
        value = fmaf(bf16_lo_to_f32(act_words[pair_idx]),
                     bf16_lo_to_f32(w_words[pair_idx]),
                     value);
        value = fmaf(bf16_hi_to_f32(act_words[pair_idx]),
                     bf16_hi_to_f32(w_words[pair_idx]),
                     value);
      }
    }
  }
#pragma unroll
  for (int32_t offset = kBlockK / 2; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset, kBlockK);
  }
  if (thread_k == 0 && token < num_tokens && output_n < hidden) {
    routed_output[assignment * hidden + output_n] = __float2bfloat16_rn(value);
  }
}

constexpr int32_t kMaxGemvTokens = 64;
static_assert(kMaxGemvTokens * kTopK <= kSortedAsgnMask + 1);

template <bool kApplyWeights, bool kFuseShared = false>
__global__ void moe_route_combine_vec8_kernel(
    const Bf16* __restrict__ routed_output,
    const float* __restrict__ topk_weights,
    const Bf16* __restrict__ shared_out,
    const Bf16* __restrict__ shared_gate_logits,
    Bf16* __restrict__ output,
    int64_t num_tokens,
    int64_t topk,
    int64_t hidden) {
  const int64_t token = blockIdx.y;
  const int64_t base_n =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (token >= num_tokens || base_n >= hidden) {
    return;
  }
  float acc[8] = {};
  for (int64_t route = 0; route < topk; ++route) {
    const int64_t assignment = token * topk + route;
    Bf16 vals[8];
    *reinterpret_cast<uint4*>(vals) = *reinterpret_cast<const uint4*>(
        routed_output + assignment * hidden + base_n);
    const float weight = kApplyWeights ? topk_weights[assignment] : 1.0f;
#pragma unroll
    for (int32_t item = 0; item < 8; ++item) {
      const float routed = __bfloat162float(vals[item]);
      acc[item] = kApplyWeights ? fmaf(routed, weight, acc[item])
                                : (acc[item] + routed);
    }
  }
  Bf16 out_vals[8];
  if constexpr (kFuseShared) {
    const float s_scale =
        fast_sigmoid(__bfloat162float(shared_gate_logits[token]));
    Bf16 svals[8];
    *reinterpret_cast<uint4*>(svals) =
        *reinterpret_cast<const uint4*>(shared_out + token * hidden + base_n);
#pragma unroll
    for (int32_t item = 0; item < 8; ++item) {
      const float routed_bf16 = bf16_round(acc[item]);
      out_vals[item] = __float2bfloat16_rn(
          fmaf(s_scale, __bfloat162float(svals[item]), routed_bf16));
    }
  } else {
#pragma unroll
    for (int32_t item = 0; item < 8; ++item) {
      out_vals[item] = __float2bfloat16_rn(acc[item]);
    }
  }
  *reinterpret_cast<uint4*>(output + token * hidden + base_n) =
      *reinterpret_cast<const uint4*>(out_vals);
}

// Fuses shared_w2 GEMV + sigmoid(shared_gate) + 8-route combine in one kernel.
// Lanes 0..7 load the 8 routed outputs in parallel and reduce in 3 shuffles!
template <int32_t kRows, bool kApplyRouteWeights, bool kTail>
__global__ void __launch_bounds__(256) moe_shared_w2_and_route_combine_kernel(
    const Bf16* __restrict__ shared_activated,
    const Bf16* __restrict__ shared_w2_weight,
    const Bf16* __restrict__ shared_gate_logits,
    const Bf16* __restrict__ routed_per_route,
    const float* __restrict__ topk_weights,
    Bf16* __restrict__ out,
    int64_t hidden_size,
    int64_t shared_inter,
    int32_t tokens) {
  const int32_t start = blockIdx.y * kRows;
  const int32_t rows = kTail ? min(kRows, tokens - start) : kRows;
  shared_activated += start * shared_inter;
  shared_gate_logits += start;
  routed_per_route += start * kTopK * hidden_size;
  topk_weights += start * kTopK;
  out += start * hidden_size;
  constexpr int32_t kWarps = 8;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / kWarpSize;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % kWarpSize;
  const int64_t col_base = static_cast<int64_t>(blockIdx.x) * kWarps;
  const int64_t col = col_base + warp;
  __shared__ float s_routed[kRows][kWarps];

  constexpr int32_t kRouteWarps = (kRows + 3) / 4;
  static_assert(kRouteWarps <= kWarps);
  if (warp < kRouteWarps) {
    const int32_t total_asgn = rows * kTopK;
    const int32_t asgn = warp * kWarpSize + lane;
    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (asgn < total_asgn && col_base + 7 < hidden_size) {
      const uint4 ru = *reinterpret_cast<const uint4*>(
          routed_per_route + static_cast<int64_t>(asgn) * hidden_size +
          col_base);
      const float wt = kApplyRouteWeights ? topk_weights[asgn] : 1.0f;
      v[0] = bf16_lo_to_f32(ru.x) * wt;
      v[1] = bf16_hi_to_f32(ru.x) * wt;
      v[2] = bf16_lo_to_f32(ru.y) * wt;
      v[3] = bf16_hi_to_f32(ru.y) * wt;
      v[4] = bf16_lo_to_f32(ru.z) * wt;
      v[5] = bf16_hi_to_f32(ru.z) * wt;
      v[6] = bf16_lo_to_f32(ru.w) * wt;
      v[7] = bf16_hi_to_f32(ru.w) * wt;
    } else if (asgn < total_asgn) {
      const float wt = kApplyRouteWeights ? topk_weights[asgn] : 1.0f;
#pragma unroll
      for (int32_t c = 0; c < 8; ++c) {
        if (col_base + c < hidden_size) {
          v[c] = __bfloat162float(
                     routed_per_route[static_cast<int64_t>(asgn) * hidden_size +
                                      col_base + c]) *
                 wt;
        }
      }
    }
#pragma unroll
    for (int32_t c = 0; c < 8; ++c) {
      v[c] += __shfl_xor_sync(0xffffffffu, v[c], 4, kWarpSize);
      v[c] += __shfl_xor_sync(0xffffffffu, v[c], 2, kWarpSize);
      v[c] += __shfl_xor_sync(0xffffffffu, v[c], 1, kWarpSize);
    }
    if ((lane & 7) == 0 && (asgn >> 3) < rows) {
      const int32_t r = asgn >> 3;
#pragma unroll
      for (int32_t c = 0; c < 8; ++c) {
        s_routed[r][c] = bf16_round(v[c]);
      }
    }
  }

  float acc[kRows];
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    acc[r] = 0.0f;
  }

  if (col < hidden_size) {
    const uint4* w_vec =
        reinterpret_cast<const uint4*>(shared_w2_weight + col * shared_inter);
    const int32_t vectors = static_cast<int32_t>(shared_inter / 8);

    for (int32_t v = lane; v < vectors; v += kWarpSize) {
      const uint4 w_u = w_vec[v];
      const float w0 = bf16_lo_to_f32(w_u.x);
      const float w1 = bf16_hi_to_f32(w_u.x);
      const float w2 = bf16_lo_to_f32(w_u.y);
      const float w3 = bf16_hi_to_f32(w_u.y);
      const float w4 = bf16_lo_to_f32(w_u.z);
      const float w5 = bf16_hi_to_f32(w_u.z);
      const float w6 = bf16_lo_to_f32(w_u.w);
      const float w7 = bf16_hi_to_f32(w_u.w);
#pragma unroll
      for (int32_t r = 0; r < kRows; ++r) {
        if (r >= rows) {
          continue;
        }
        const uint4 x_u = reinterpret_cast<const uint4*>(
            shared_activated + static_cast<int64_t>(r) * shared_inter)[v];
        acc[r] = fmaf(w0, bf16_lo_to_f32(x_u.x), acc[r]);
        acc[r] = fmaf(w1, bf16_hi_to_f32(x_u.x), acc[r]);
        acc[r] = fmaf(w2, bf16_lo_to_f32(x_u.y), acc[r]);
        acc[r] = fmaf(w3, bf16_hi_to_f32(x_u.y), acc[r]);
        acc[r] = fmaf(w4, bf16_lo_to_f32(x_u.z), acc[r]);
        acc[r] = fmaf(w5, bf16_hi_to_f32(x_u.z), acc[r]);
        acc[r] = fmaf(w6, bf16_lo_to_f32(x_u.w), acc[r]);
        acc[r] = fmaf(w7, bf16_hi_to_f32(x_u.w), acc[r]);
      }
    }
  }
  __syncthreads();

  if (col >= hidden_size) {
    return;
  }
  if constexpr (kRows == kRowsPerTile && !kTail) {
    constexpr int32_t kLanesPerRow = kWarpSize / kRows;
    const float total = qwen4_detail::warp_reduce_rows(acc, lane);
    if (lane % kLanesPerRow == 0) {
      const int32_t row = lane / kLanesPerRow;
      const float scale =
          fast_sigmoid(__bfloat162float(shared_gate_logits[row]));
      out[static_cast<int64_t>(row) * hidden_size + col] = __float2bfloat16_rn(
          fmaf(scale, bf16_round(total), s_routed[row][warp]));
    }
    return;
  }
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    if (r >= rows) {
      continue;
    }
    float sum = acc[r];
#pragma unroll
    for (int32_t off = kWarpSize / 2; off > 0; off >>= 1) {
      sum += __shfl_xor_sync(0xffffffffu, sum, off, kWarpSize);
    }
    if (lane == 0) {
      const float scale = fast_sigmoid(__bfloat162float(shared_gate_logits[r]));
      out[static_cast<int64_t>(r) * hidden_size + col] =
          __float2bfloat16_rn(fmaf(scale, bf16_round(sum), s_routed[r][warp]));
    }
  }
}

template <typename expert_t>
void launch_moe_w13_w2(const torch::Tensor& input,
                       const torch::Tensor& local_ids,
                       const torch::Tensor& topk_weights,
                       const int32_t* sorted_asgn_ptr,
                       const torch::Tensor& w13,
                       const torch::Tensor& w13_scale,
                       const torch::Tensor& w2,
                       const torch::Tensor& w2_scale,
                       const torch::Tensor& activated,
                       const torch::Tensor& routed_output,
                       musaStream_t stream) {
  const int64_t tokens = input.size(0);
  const int64_t topk = local_ids.size(1);
  const int64_t experts = w13.size(0);
  const int64_t hidden = input.size(1);
  const int64_t intermediate = w2.size(2);
  const auto* input_ptr =
      reinterpret_cast<const Bf16*>(input.data_ptr<c10::BFloat16>());
  auto* activated_ptr =
      reinterpret_cast<Bf16*>(activated.data_ptr<c10::BFloat16>());
  auto* routed_ptr =
      reinterpret_cast<Bf16*>(routed_output.data_ptr<c10::BFloat16>());
  const auto* w13_ptr = reinterpret_cast<const expert_t*>(w13.data_ptr());
  const auto* w2_ptr = reinterpret_cast<const expert_t*>(w2.data_ptr());
  const bool use_sorted = (tokens > 1 && sorted_asgn_ptr != nullptr);

  constexpr bool kFp8 = std::is_same_v<expert_t, uint8_t>;
  constexpr int32_t kW13BlockK = 32;
  constexpr int32_t kW2BlockK = kFp8 ? 4 : 8;
  const auto launch = [&](auto sorted, auto fixed) {
    constexpr bool kSorted = decltype(sorted)::value;
    constexpr bool kFixed = decltype(fixed)::value;
    constexpr int32_t kRoutes =
        kFixed ? (kFp8 ? kFp8RoutesPerBlock : kBf16RoutesPerBlock) : 1;
    constexpr int32_t kW13BlockN = 8 / kRoutes;
    constexpr int32_t kW2BlockN = (kFp8 ? 32 : 16) / kRoutes;
    const uint32_t routes =
        static_cast<uint32_t>(kSorted ? tokens * topk / kRoutes : topk);
    const uint32_t batches = static_cast<uint32_t>(kSorted ? 1 : tokens);
    const dim3 w13_grid(routes,
                        batches,
                        static_cast<unsigned int>(
                            (intermediate + kW13BlockN - 1) / kW13BlockN));
    const dim3 w2_grid(
        routes,
        batches,
        static_cast<unsigned int>((hidden + kW2BlockN - 1) / kW2BlockN));
    if constexpr (kFp8) {
      moe_w13_fp8_swiglu_kernel<kW13BlockN, kW13BlockK, kSorted, kFixed>
          <<<w13_grid, kRoutes * kW13BlockN * kW13BlockK, 0, stream>>>(
              input_ptr,
              local_ids.data_ptr<int32_t>(),
              sorted_asgn_ptr,
              w13_ptr,
              w13_scale.data_ptr<float>(),
              activated_ptr,
              tokens,
              topk,
              experts,
              hidden,
              intermediate);
      moe_w2_fp8_gemv_kernel<kW2BlockN, kW2BlockK, kSorted, kFixed>
          <<<w2_grid, kRoutes * kW2BlockN * kW2BlockK, 0, stream>>>(
              activated_ptr,
              topk_weights.data_ptr<float>(),
              local_ids.data_ptr<int32_t>(),
              sorted_asgn_ptr,
              w2_ptr,
              w2_scale.data_ptr<float>(),
              routed_ptr,
              tokens,
              topk,
              experts,
              hidden,
              intermediate);
    } else {
      moe_w13_bf16_swiglu_kernel<kW13BlockN, kW13BlockK, kSorted, kFixed>
          <<<w13_grid, kRoutes * kW13BlockN * kW13BlockK, 0, stream>>>(
              input_ptr,
              local_ids.data_ptr<int32_t>(),
              sorted_asgn_ptr,
              w13_ptr,
              activated_ptr,
              tokens,
              topk,
              experts,
              hidden,
              intermediate);
      moe_w2_bf16_gemv_kernel<kW2BlockN, kW2BlockK, kSorted, kFixed>
          <<<w2_grid, kRoutes * kW2BlockN * kW2BlockK, 0, stream>>>(
              activated_ptr,
              local_ids.data_ptr<int32_t>(),
              sorted_asgn_ptr,
              w2_ptr,
              routed_ptr,
              tokens,
              topk,
              experts,
              hidden,
              intermediate);
    }
  };
  if (!use_sorted) {
    launch(std::false_type{}, std::false_type{});
  } else if (hidden == kDecodeHidden && intermediate == kDecodeIntermediate &&
             w13.numel() <= INT32_MAX) {
    launch(std::true_type{}, std::true_type{});
  } else {
    launch(std::true_type{}, std::false_type{});
  }
}

template <typename expert_t>
void launch_moe_combine_only(const torch::Tensor& routed_output,
                             const torch::Tensor& topk_weights,
                             const torch::Tensor& output,
                             int64_t tokens,
                             int64_t topk,
                             int64_t hidden,
                             musaStream_t stream,
                             const Bf16* shared_out_ptr = nullptr,
                             const Bf16* shared_gate_ptr = nullptr) {
  constexpr int32_t kCombineThreads = 256;
  const int64_t vec_cols = hidden / 8;
  const dim3 combine_grid(
      static_cast<unsigned int>((vec_cols + kCombineThreads - 1) /
                                kCombineThreads),
      static_cast<unsigned int>(tokens));
  if (shared_out_ptr != nullptr && shared_gate_ptr != nullptr) {
    moe_route_combine_vec8_kernel<std::is_same_v<expert_t, Bf16>, true>
        <<<combine_grid, kCombineThreads, 0, stream>>>(
            reinterpret_cast<const Bf16*>(
                routed_output.data_ptr<c10::BFloat16>()),
            topk_weights.data_ptr<float>(),
            shared_out_ptr,
            shared_gate_ptr,
            reinterpret_cast<Bf16*>(output.data_ptr<c10::BFloat16>()),
            tokens,
            topk,
            hidden);
  } else {
    moe_route_combine_vec8_kernel<std::is_same_v<expert_t, Bf16>, false>
        <<<combine_grid, kCombineThreads, 0, stream>>>(
            reinterpret_cast<const Bf16*>(
                routed_output.data_ptr<c10::BFloat16>()),
            topk_weights.data_ptr<float>(),
            nullptr,
            nullptr,
            reinterpret_cast<Bf16*>(output.data_ptr<c10::BFloat16>()),
            tokens,
            topk,
            hidden);
  }
}

template <bool kApplyRouteWeights>
void launch_shared_w2_combine(const torch::Tensor& shared_activated,
                              const torch::Tensor& shared_down_weight,
                              const torch::Tensor& shared_gate_logits,
                              const torch::Tensor& routed_output,
                              const torch::Tensor& topk_weights,
                              const torch::Tensor& output,
                              int64_t tokens,
                              int64_t hidden,
                              int64_t shared_inter,
                              musaStream_t stream) {
  const auto* sa_ptr =
      reinterpret_cast<const Bf16*>(shared_activated.data_ptr<c10::BFloat16>());
  const auto* sw_ptr = reinterpret_cast<const Bf16*>(
      shared_down_weight.data_ptr<c10::BFloat16>());
  const auto* sg_ptr = reinterpret_cast<const Bf16*>(
      shared_gate_logits.data_ptr<c10::BFloat16>());
  const auto* rt_ptr =
      reinterpret_cast<const Bf16*>(routed_output.data_ptr<c10::BFloat16>());
  const float* tw_ptr = topk_weights.data_ptr<float>();
  auto* out_ptr = reinterpret_cast<Bf16*>(output.data_ptr<c10::BFloat16>());
  const dim3 grid(
      static_cast<unsigned int>((hidden + 7) / 8),
      static_cast<unsigned int>((tokens + kRowsPerTile - 1) / kRowsPerTile),
      1);
#define LAUNCH_SHARED_W2_COMBINE(ROWS, TAIL)                             \
  moe_shared_w2_and_route_combine_kernel<ROWS, kApplyRouteWeights, TAIL> \
      <<<grid, 256, 0, stream>>>(sa_ptr,                                 \
                                 sw_ptr,                                 \
                                 sg_ptr,                                 \
                                 rt_ptr,                                 \
                                 tw_ptr,                                 \
                                 out_ptr,                                \
                                 hidden,                                 \
                                 shared_inter,                           \
                                 tokens)
  switch (tokens) {
    case 1:
      LAUNCH_SHARED_W2_COMBINE(1, false);
      break;
    case 2:
      LAUNCH_SHARED_W2_COMBINE(2, false);
      break;
    case 3:
      LAUNCH_SHARED_W2_COMBINE(3, false);
      break;
    case 4:
      LAUNCH_SHARED_W2_COMBINE(4, false);
      break;
    case 5:
      LAUNCH_SHARED_W2_COMBINE(5, false);
      break;
    case 6:
      LAUNCH_SHARED_W2_COMBINE(6, false);
      break;
    case 7:
      LAUNCH_SHARED_W2_COMBINE(7, false);
      break;
    default:
      if (tokens % kRowsPerTile == 0) {
        LAUNCH_SHARED_W2_COMBINE(kRowsPerTile, false);
      } else {
        LAUNCH_SHARED_W2_COMBINE(kRowsPerTile, true);
      }
      break;
  }
#undef LAUNCH_SHARED_W2_COMBINE
}

constexpr int32_t kSortWarps = 4;
constexpr int32_t kSortThreads = kSortWarps * kWarpSize;
static_assert(kTopK % kSortWarps == 0);

__global__ void __launch_bounds__(kSortThreads)
    moe_sort_assignments_by_expert_kernel(const int32_t* __restrict__ ids,
                                          int32_t* __restrict__ sorted_asgn,
                                          int32_t assignments) {
  const int32_t assignment = blockIdx.x * kSortWarps + threadIdx.x / kWarpSize;
  const int32_t lane = threadIdx.x % kWarpSize;
  const int32_t expert = ids[assignment];
  int32_t rank = 0;
#pragma unroll 4
  for (int32_t base = 0; base < assignments; base += kWarpSize) {
    const int32_t other_index = base + lane;
    const int32_t other =
        other_index < assignments ? ids[other_index] : INT32_MAX;
    const bool before =
        other < expert || (other == expert && other_index < assignment);
    rank += __popc(__ballot_sync(0xffffffffu, before));
  }
  if (lane == 0) {
    sorted_asgn[rank] = static_cast<int32_t>(
        (static_cast<uint32_t>(expert) << kSortedAsgnBits) |
        static_cast<uint32_t>(assignment));
  }
}

}  // namespace

torch::Tensor qwen4_moe_gemv(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    const torch::Tensor& gate_up,
    const std::optional<torch::Tensor>& gate_up_scale,
    const torch::Tensor& down,
    const std::optional<torch::Tensor>& down_scale,
    const std::optional<torch::Tensor>& shared_out,
    const std::optional<torch::Tensor>& shared_gate_logits,
    const std::optional<torch::Tensor>& out) {
  CHECK(input.device().is_privateuseone());
  for (const auto& tensor : {input, ids, weights, gate_up, down}) {
    CHECK(tensor.device() == input.device() && tensor.is_contiguous());
    CHECK_EQ(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 32, 0);
  }
  CHECK(input.dim() == 2 && input.scalar_type() == torch::kBFloat16);
  CHECK(input.size(0) >= 1 && input.size(0) <= kMaxGemvTokens);
  CHECK(ids.dim() == 2 && ids.size(0) == input.size(0) && ids.size(1) == 8);
  CHECK(ids.scalar_type() == torch::kInt32 &&
        weights.scalar_type() == torch::kFloat32);
  CHECK(weights.sizes() == ids.sizes());
  CHECK(gate_up.dim() == 3 && down.dim() == 3);
  const bool fp8 = gate_up.scalar_type() == torch::kFloat8_e4m3fn;
  CHECK(fp8 || gate_up.scalar_type() == torch::kBFloat16);
  CHECK_EQ(gate_up.scalar_type(), down.scalar_type());
  CHECK_EQ(gate_up_scale.has_value(), fp8);
  CHECK_EQ(down_scale.has_value(), fp8);
  const int64_t tokens = input.size(0);
  const int64_t hidden = input.size(1);
  const int64_t intermediate = down.size(2);
  const int64_t experts = down.size(0);
  CHECK(hidden > 0 && hidden % 128 == 0 && intermediate > 0 &&
        intermediate % 128 == 0 && experts > 0);
  CHECK(gate_up.sizes() ==
        torch::IntArrayRef({experts, intermediate * 2, hidden}));
  CHECK_EQ(down.size(1), hidden);
  if (fp8) {
    for (const auto& scale : {*gate_up_scale, *down_scale}) {
      CHECK(scale.device() == input.device() && scale.is_contiguous() &&
            scale.scalar_type() == torch::kFloat32);
    }
    CHECK(gate_up_scale->sizes() ==
          torch::IntArrayRef({experts, intermediate * 2 / 128, hidden / 128}));
    CHECK(down_scale->sizes() ==
          torch::IntArrayRef({experts, hidden / 128, intermediate / 128}));
  }
  const c10::musa::MUSAGuard device_guard(input.device().index());
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const int64_t assignments = ids.numel();
  const auto activated =
      torch::empty({assignments, intermediate}, input.options());
  const auto routed = torch::empty({assignments, hidden}, input.options());
  torch::Tensor output;
  if (out.has_value() && out->defined()) {
    CHECK(out->device() == input.device() &&
          out->scalar_type() == torch::kBFloat16 &&
          out->sizes() == input.sizes() && out->is_contiguous());
    CHECK_EQ(reinterpret_cast<uintptr_t>(out->data_ptr()) % alignof(uint4), 0)
        << "out must be 16-byte aligned";
    output = *out;
  } else {
    output = torch::empty_like(input);
  }
  const bool fuse_shared = shared_out.has_value() && shared_out->defined() &&
                           shared_gate_logits.has_value() &&
                           shared_gate_logits->defined();
  torch::Tensor so_c;
  torch::Tensor sg_c;
  const Bf16* so_ptr = nullptr;
  const Bf16* sg_ptr = nullptr;
  if (fuse_shared) {
    so_c = shared_out->contiguous();
    sg_c = shared_gate_logits->contiguous();
    CHECK(so_c.device() == input.device() &&
          so_c.scalar_type() == torch::kBFloat16 &&
          so_c.sizes() == input.sizes());
    CHECK_EQ(reinterpret_cast<uintptr_t>(so_c.data_ptr()) % alignof(uint4), 0)
        << "shared_out must be 16-byte aligned";
    CHECK(sg_c.device() == input.device() &&
          sg_c.scalar_type() == torch::kBFloat16 && sg_c.numel() == tokens);
    so_ptr = reinterpret_cast<const Bf16*>(so_c.data_ptr<c10::BFloat16>());
    sg_ptr = reinterpret_cast<const Bf16*>(sg_c.data_ptr<c10::BFloat16>());
  }
  torch::Tensor sorted_asgn;
  int32_t* sorted_asgn_ptr = nullptr;
  if (tokens > 1) {
    sorted_asgn = torch::empty({assignments}, ids.options());
    sorted_asgn_ptr = sorted_asgn.data_ptr<int32_t>();
    moe_sort_assignments_by_expert_kernel<<<assignments / kSortWarps,
                                            kSortThreads,
                                            0,
                                            stream>>>(
        ids.data_ptr<int32_t>(),
        sorted_asgn_ptr,
        static_cast<int32_t>(assignments));
  }

  if (fp8) {
    launch_moe_w13_w2<uint8_t>(input,
                               ids,
                               weights,
                               sorted_asgn_ptr,
                               gate_up,
                               *gate_up_scale,
                               down,
                               *down_scale,
                               activated,
                               routed,
                               stream);
    launch_moe_combine_only<uint8_t>(
        routed, weights, output, tokens, kTopK, hidden, stream, so_ptr, sg_ptr);
  } else {
    const torch::Tensor no_scale;
    launch_moe_w13_w2<Bf16>(input,
                            ids,
                            weights,
                            sorted_asgn_ptr,
                            gate_up,
                            no_scale,
                            down,
                            no_scale,
                            activated,
                            routed,
                            stream);
    launch_moe_combine_only<Bf16>(
        routed, weights, output, tokens, kTopK, hidden, stream, so_ptr, sg_ptr);
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return output;
}

torch::Tensor qwen4_moe_decode_fused(
    const torch::Tensor& input,
    const torch::Tensor& router_logits,
    const torch::Tensor& gate_up,
    const std::optional<torch::Tensor>& gate_up_scale,
    const torch::Tensor& down,
    const std::optional<torch::Tensor>& down_scale,
    const std::optional<torch::Tensor>& shared_activated,
    const std::optional<torch::Tensor>& shared_down_weight,
    const std::optional<torch::Tensor>& shared_gate_logits) {
  CHECK(input.device().is_privateuseone());
  auto input_c = input.contiguous();
  auto logits_c = router_logits.contiguous();
  CHECK(input_c.dim() == 2 && input_c.scalar_type() == torch::kBFloat16);
  const int64_t tokens = input_c.size(0);
  const int64_t hidden = input_c.size(1);
  CHECK(tokens >= 1 && tokens <= kMaxGemvTokens);
  CHECK(logits_c.dim() == 2 && logits_c.size(0) == tokens);
  const int64_t experts = logits_c.size(1);
  CHECK(experts >= kTopK && experts <= 256);
  CHECK(gate_up.dim() == 3 && down.dim() == 3);
  CHECK(gate_up.is_contiguous() && down.is_contiguous());
  const bool fp8 = gate_up.scalar_type() == torch::kFloat8_e4m3fn;
  CHECK(fp8 || gate_up.scalar_type() == torch::kBFloat16);
  CHECK_EQ(gate_up.scalar_type(), down.scalar_type());
  CHECK_EQ(gate_up_scale.has_value(), fp8);
  CHECK_EQ(down_scale.has_value(), fp8);
  const int64_t intermediate = down.size(2);
  CHECK(hidden > 0 && hidden % 128 == 0 && intermediate > 0 &&
        intermediate % 128 == 0 && down.size(0) == experts &&
        down.size(1) == hidden);
  CHECK(gate_up.sizes() ==
        torch::IntArrayRef({experts, intermediate * 2, hidden}));
  if (fp8) {
    for (const auto& scale : {*gate_up_scale, *down_scale}) {
      CHECK(scale.device() == input_c.device() && scale.is_contiguous() &&
            scale.scalar_type() == torch::kFloat32);
    }
    CHECK(gate_up_scale->sizes() ==
          torch::IntArrayRef({experts, intermediate * 2 / 128, hidden / 128}));
    CHECK(down_scale->sizes() ==
          torch::IntArrayRef({experts, hidden / 128, intermediate / 128}));
  }

  const bool fuse_shared =
      shared_activated.has_value() && shared_activated->defined() &&
      shared_down_weight.has_value() && shared_down_weight->defined() &&
      shared_gate_logits.has_value() && shared_gate_logits->defined();
  torch::Tensor sa_c;
  torch::Tensor sw_c;
  torch::Tensor sg_c;
  if (fuse_shared) {
    sa_c = shared_activated->contiguous();
    sw_c = shared_down_weight->contiguous();
    sg_c = shared_gate_logits->reshape({tokens}).contiguous();
    CHECK(sa_c.dim() == 2 && sa_c.size(0) == tokens &&
          sa_c.scalar_type() == torch::kBFloat16);
    CHECK(sw_c.dim() == 2 && sw_c.size(0) == hidden &&
          sw_c.size(1) == sa_c.size(1) &&
          sw_c.scalar_type() == torch::kBFloat16);
    CHECK(sg_c.scalar_type() == torch::kBFloat16);
    CHECK_EQ(sa_c.size(1) % 8, 0);
  }

  const c10::musa::MUSAGuard device_guard(input_c.device().index());
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();

  const int64_t assignments = tokens * kTopK;
  auto topk_weights =
      torch::empty({tokens, kTopK}, input_c.options().dtype(torch::kFloat32));
  auto topk_ids =
      torch::empty({tokens, kTopK}, input_c.options().dtype(torch::kInt32));
  torch::Tensor sorted_asgn;
  int32_t* sa_idx_ptr = nullptr;
  const bool do_sort = (tokens > 1);
  if (do_sort) {
    sorted_asgn = torch::empty({assignments}, topk_ids.options());
    sa_idx_ptr = sorted_asgn.data_ptr<int32_t>();
  }

  const int32_t tile_rows =
      hidden == kDecodeHidden && intermediate == kDecodeIntermediate
          ? kMaxRouterRows
          : kRowsPerTile;
  const unsigned int topk_threads = static_cast<unsigned int>(
      std::min<int64_t>(tokens, tile_rows) * kWarpSize);
  const unsigned int tiles = (tokens + tile_rows - 1) / tile_rows;
  const auto launch_topk = [&](const auto* logits) {
    using Logit = std::remove_cv_t<std::remove_pointer_t<decltype(logits)>>;
    if (do_sort) {
      moe_softmax_topk8_kernel<Logit, true>
          <<<tiles, topk_threads, 0, stream>>>(logits,
                                               topk_weights.data_ptr<float>(),
                                               topk_ids.data_ptr<int32_t>(),
                                               sa_idx_ptr,
                                               static_cast<int32_t>(tokens),
                                               static_cast<int32_t>(experts));
    } else {
      moe_softmax_topk8_kernel<Logit, false>
          <<<1, topk_threads, 0, stream>>>(logits,
                                           topk_weights.data_ptr<float>(),
                                           topk_ids.data_ptr<int32_t>(),
                                           nullptr,
                                           static_cast<int32_t>(tokens),
                                           static_cast<int32_t>(experts));
    }
  };
  if (logits_c.scalar_type() == torch::kBFloat16) {
    launch_topk(
        reinterpret_cast<const Bf16*>(logits_c.data_ptr<c10::BFloat16>()));
  } else {
    CHECK_EQ(logits_c.scalar_type(), torch::kFloat32);
    launch_topk(logits_c.data_ptr<float>());
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);

  const auto activated =
      torch::empty({assignments, intermediate}, input_c.options());
  const auto routed = torch::empty({assignments, hidden}, input_c.options());
  auto output = torch::empty_like(input_c);

  if (fp8) {
    launch_moe_w13_w2<uint8_t>(input_c,
                               topk_ids,
                               topk_weights,
                               sa_idx_ptr,
                               gate_up,
                               *gate_up_scale,
                               down,
                               *down_scale,
                               activated,
                               routed,
                               stream);
    if (fuse_shared) {
      launch_shared_w2_combine<false>(sa_c,
                                      sw_c,
                                      sg_c,
                                      routed,
                                      topk_weights,
                                      output,
                                      tokens,
                                      hidden,
                                      sa_c.size(1),
                                      stream);
    } else {
      launch_moe_combine_only<uint8_t>(
          routed, topk_weights, output, tokens, kTopK, hidden, stream);
    }
  } else {
    const torch::Tensor no_scale;
    launch_moe_w13_w2<Bf16>(input_c,
                            topk_ids,
                            topk_weights,
                            sa_idx_ptr,
                            gate_up,
                            no_scale,
                            down,
                            no_scale,
                            activated,
                            routed,
                            stream);
    if (fuse_shared) {
      launch_shared_w2_combine<true>(sa_c,
                                     sw_c,
                                     sg_c,
                                     routed,
                                     topk_weights,
                                     output,
                                     tokens,
                                     hidden,
                                     sa_c.size(1),
                                     stream);
    } else {
      launch_moe_combine_only<Bf16>(
          routed, topk_weights, output, tokens, kTopK, hidden, stream);
    }
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return output;
}

}  // namespace xllm::kernel::musa
