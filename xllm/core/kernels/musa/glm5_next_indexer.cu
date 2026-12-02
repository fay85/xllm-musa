/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <ATen/record_function.h>
#include <glog/logging.h>
#include <musa_runtime_api.h>

#include <algorithm>
#include <cub/block/block_scan.cuh>
#include <limits>
#include <vector>

#include "core/kernels/musa/glm5_next_indexer.h"
#include "core/kernels/musa/musa_fp8_quant_utils.cuh"
#include "core/kernels/musa/musa_kernel_utils.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"

namespace xllm::kernel::musa {
namespace {
constexpr int64_t kPoolPacketBytes = 132;
constexpr uint32_t kPoolSelectionThreads = 512;
constexpr int64_t kMqaLogitsSkipChunkElements = 8'000'000;
constexpr int64_t kMqaLogitsFreeMemNumerator = 1;
constexpr int64_t kMqaLogitsFreeMemDenominator = 5;
constexpr int64_t kMqaLogitsTotalMemNumerator = 3;
constexpr int64_t kMqaLogitsTotalMemDenominator = 10;

// Each MATE page stores 64 payload rows followed by their four-byte scales.
__global__ void fill_pool_byte_indices(const int64_t* slots,
                                       int64_t* indices,
                                       int64_t elements) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const int64_t slot = slots[index / kPoolPacketBytes];
  const int32_t column = index % kPoolPacketBytes;
  const int64_t page_base = (slot / 64) * 64 * kPoolPacketBytes;
  const int32_t row = slot % 64;
  indices[index] =
      page_base +
      (column < 128 ? row * 128 + column : 64 * 128 + row * 4 + column - 128);
}

// Every thread owns one channel. Each butterfly reads the previous stage
// before any lane overwrites shared memory.
__device__ float hadamard(float value, float* shared) {
  const int32_t lane = threadIdx.x;
#pragma unroll
  for (int32_t stride = 1; stride < 32; stride <<= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, value, stride, 32);
    value = (lane & stride) ? other - value : value + other;
  }
#pragma unroll
  for (int32_t stride = 32; stride < 128; stride <<= 1) {
    shared[lane] = value;
    __syncthreads();
    const float other = shared[lane ^ stride];
    value = (lane & stride) ? other - value : value + other;
    __syncthreads();
  }
  return static_cast<float>(c10::BFloat16(value * 0.08838834764831845f));
}

__device__ float quant_scale(float value, float* shared) {
  const int32_t lane = threadIdx.x;
  float maximum = fabsf(value);
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta >>= 1) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta, 32));
  }
  if (lane % 32 == 0) {
    shared[lane / 32] = maximum;
  }
  __syncthreads();
  maximum = fmaxf(fmaxf(shared[0], shared[1]), fmaxf(shared[2], shared[3]));
  return exp2f(ceilf(log2f(fmaxf(maximum, 1.0e-4f) / 448.0f)));
}

__global__ void update_pools(const c10::BFloat16* keys,
                             const c10::BFloat16* gates,
                             const float* ape,
                             const int64_t* positions,
                             const int32_t* cu,
                             const int32_t* state_ids,
                             const int32_t* read_ids,
                             const int32_t* table,
                             uint8_t* cache,
                             const c10::BFloat16* read_tail,
                             c10::BFloat16* tail,
                             int32_t* rows,
                             int32_t* pool_lengths,
                             int64_t states,
                             int64_t tail_len,
                             int64_t pages,
                             int64_t table_width) {
  const int32_t request = blockIdx.x;
  const int32_t lane = threadIdx.x;
  const int64_t state = state_ids[request];
  const int64_t source = read_ids[request];
  const bool valid = state > 0 && state < states;
  __shared__ float shared[128];
  if (valid && source > 0 && source < states && source != state) {
    for (int32_t field = 0; field < 2 * tail_len; ++field) {
      tail[state * (2 * tail_len * 128) + field * 128 + lane] =
          read_tail[source * (2 * tail_len * 128) + field * 128 + lane];
    }
  }
  __syncthreads();
  for (int32_t row = cu[request]; row < cu[request + 1]; ++row) {
    const int64_t position = positions[row];
    if (lane == 0) {
      rows[row] = valid && position >= 0 ? request : -1;
      pool_lengths[row] = valid && position >= 0 ? (position + 1) / 4 : 0;
    }
    if (!valid || position < 0) {
      continue;
    }
    if (position == 0) {
      for (int32_t field = 0; field < 2 * tail_len; ++field) {
        tail[state * (2 * tail_len * 128) + field * 128 + lane] =
            c10::BFloat16(0.0f);
      }
    }
    const int64_t ring = position % tail_len;
    tail[state * (2 * tail_len * 128) + ring * 128 + lane] =
        keys[row * 128 + lane];
    tail[state * (2 * tail_len * 128) + tail_len * 128 + ring * 128 + lane] =
        gates[row * 128 + lane];
    __syncthreads();
    if (position % 4 != 3) {
      continue;
    }
    const int64_t pool = position / 4;
    const int64_t column = pool / 64;
    const int64_t page =
        column < table_width ? table[request * table_width + column] : -1;
    if (page < 0 || page >= pages) {
      continue;
    }
    float logits[4];
    float maximum = -INFINITY;
    for (int32_t j = 0; j < 4; ++j) {
      logits[j] = static_cast<float>(
                      tail[state * (2 * tail_len * 128) + tail_len * 128 +
                           ((position - 3 + j) % tail_len) * 128 + lane]) +
                  ape[j * 128 + lane];
      maximum = fmaxf(maximum, logits[j]);
    }
    float numerator = 0;
    float denominator = 0;
    for (int32_t j = 0; j < 4; ++j) {
      const float probability = expf(logits[j] - maximum);
      numerator +=
          probability * static_cast<float>(
                            tail[state * (2 * tail_len * 128) +
                                 ((position - 3 + j) % tail_len) * 128 + lane]);
      denominator += probability;
    }
    float value =
        static_cast<float>(c10::BFloat16(__fdiv_rn(numerator, denominator)));
    value = hadamard(value, shared);
    const float scale = quant_scale(value, shared);
    // MATE stores payload and scales in separate planes within each page.
    uint8_t* page_data = cache + page * 64 * 132;
    reinterpret_cast<c10::Float8_e4m3fn*>(page_data)[(pool % 64) * 128 + lane] =
        QuantConverter<c10::Float8_e4m3fn>::convert(__fdiv_rn(value, scale));
    if (lane == 0) {
      reinterpret_cast<float*>(page_data + 64 * 128)[pool % 64] = scale;
    }
    __syncthreads();
  }
}

__global__ void update_pools_parallel(const c10::BFloat16* keys,
                                      const c10::BFloat16* gates,
                                      const float* ape,
                                      const int64_t* positions,
                                      const int32_t* cu,
                                      const int32_t* state_ids,
                                      const int32_t* read_ids,
                                      const int32_t* table,
                                      uint8_t* cache,
                                      const c10::BFloat16* read_tail,
                                      int32_t* rows,
                                      int32_t* pool_lengths,
                                      int64_t states,
                                      int64_t tail_len,
                                      int64_t pages,
                                      int64_t table_width,
                                      int64_t first_row = 0,
                                      int64_t key_begin = 0) {
  const int32_t row = blockIdx.x + first_row;
  const int32_t lane = threadIdx.x;
  int32_t request = 0;
  while (cu[request + 1] <= row) {
    ++request;
  }
  const int64_t state = state_ids[request];
  const int64_t source = read_ids[request];
  const int64_t position = positions[row];
  const bool valid = state > 0 && state < states && position >= 0;
  if (lane == 0) {
    rows[blockIdx.x] = valid ? request : -1;
    pool_lengths[blockIdx.x] = valid ? (position + 1) / 4 : 0;
  }
  if (!valid || position % 4 != 3) {
    return;
  }
  __shared__ float shared[128];
  float pool_keys[4];
  float pool_gates[4];
  for (int32_t j = 0; j < 4; ++j) {
    const int64_t read_state = source > 0 && source < states ? source : state;
    pool_keys[j] = static_cast<float>(
        read_tail[read_state * (2 * tail_len * 128) +
                  ((position - 3 + j) % tail_len) * 128 + lane]);
    pool_gates[j] = static_cast<float>(
        read_tail[read_state * (2 * tail_len * 128) + tail_len * 128 +
                  ((position - 3 + j) % tail_len) * 128 + lane]);
    // Find the most recent write to this ring entry. Normally this reads at
    // most four positions; padding is skipped just as in the decode kernel.
    for (int32_t input_row = row;
         input_row >= cu[request] && input_row >= key_begin;
         --input_row) {
      const int64_t input_position = positions[input_row];
      if (input_position >= 0 && input_position % 4 == j) {
        pool_keys[j] =
            static_cast<float>(keys[(input_row - key_begin) * 128 + lane]);
        pool_gates[j] =
            static_cast<float>(gates[(input_row - key_begin) * 128 + lane]);
        break;
      }
      if (input_position == 0) {
        pool_keys[j] = 0;
        pool_gates[j] = 0;
        break;
      }
    }
  }
  const int64_t pool = position / 4;
  const int64_t column = pool / 64;
  const int64_t page =
      column < table_width ? table[request * table_width + column] : -1;
  if (page < 0 || page >= pages) {
    return;
  }
  float logits[4];
  float maximum = -INFINITY;
  for (int32_t j = 0; j < 4; ++j) {
    logits[j] = pool_gates[j] + ape[j * 128 + lane];
    maximum = fmaxf(maximum, logits[j]);
  }
  float numerator = 0;
  float denominator = 0;
  for (int32_t j = 0; j < 4; ++j) {
    const float probability = expf(logits[j] - maximum);
    numerator += probability * pool_keys[j];
    denominator += probability;
  }
  float value =
      static_cast<float>(c10::BFloat16(__fdiv_rn(numerator, denominator)));
  value = hadamard(value, shared);
  const float scale = quant_scale(value, shared);
  // MATE stores payload and scales in separate planes within each page.
  uint8_t* page_data = cache + page * 64 * 132;
  reinterpret_cast<c10::Float8_e4m3fn*>(page_data)[(pool % 64) * 128 + lane] =
      QuantConverter<c10::Float8_e4m3fn>::convert(__fdiv_rn(value, scale));
  if (lane == 0) {
    reinterpret_cast<float*>(page_data + 64 * 128)[pool % 64] = scale;
  }
}

// Finalize only the request's four-entry ring after all pools read its old
// tail. Keys/gates are either native row tensors or rows embedded in the
// combined CP payload.
__device__ void update_pool_tails_impl(int32_t request,
                                       int32_t lane,
                                       const c10::BFloat16* keys,
                                       const c10::BFloat16* gates,
                                       const uint8_t* gathered,
                                       const int64_t* tail_offsets,
                                       const int64_t* positions,
                                       const int32_t* cu,
                                       const int32_t* state_ids,
                                       const int32_t* read_ids,
                                       const c10::BFloat16* snapshot,
                                       c10::BFloat16* tail,
                                       int64_t states,
                                       int64_t tail_len) {
  const int64_t state = state_ids[request];
  const int64_t source = read_ids[request];
  if (state <= 0 || state >= states) {
    return;
  }
  for (int32_t field = 0; field < 2 * tail_len; ++field) {
    if (source > 0 && source < states && source != state) {
      tail[state * (2 * tail_len * 128) + field * 128 + lane] =
          snapshot[source * (2 * tail_len * 128) + field * 128 + lane];
    }
  }
  // Rows are consecutive within a request. Only the newest full ring
  // survives this update. CP supplies the last pool of committed rows.
  const int32_t begin = cu[request];
  const int32_t end = cu[request + 1];
  if (begin < end && positions[begin] == 0) {
    for (int64_t field = 0; field < 2 * tail_len; ++field) {
      tail[(state * 2 * tail_len + field) * 128 + lane] = c10::BFloat16(0.0f);
    }
  }
  int32_t first = end;
  for (int64_t live = 0; first > begin && live < tail_len;) {
    if (positions[--first] >= 0) ++live;
  }
  for (int32_t row = first; row < end; ++row) {
    const int64_t position = positions[row];
    if (position < 0) continue;
    const auto* row_keys = gathered == nullptr
                               ? keys + row * 128
                               : reinterpret_cast<const c10::BFloat16*>(
                                     gathered + tail_offsets[row]);
    const auto* row_gates =
        gathered == nullptr ? gates + row * 128 : row_keys + 128;
    const int64_t offset =
        (state * 2 * tail_len + position % tail_len) * 128 + lane;
    tail[offset] = row_keys[lane];
    tail[offset + tail_len * 128] = row_gates[lane];
  }
}

__global__ void update_pool_tails(const c10::BFloat16* keys,
                                  const c10::BFloat16* gates,
                                  const int64_t* positions,
                                  const int32_t* cu,
                                  const int32_t* state_ids,
                                  const int32_t* read_ids,
                                  const c10::BFloat16* snapshot,
                                  c10::BFloat16* tail,
                                  int64_t states,
                                  int64_t tail_len) {
  update_pool_tails_impl(blockIdx.x,
                         threadIdx.x,
                         keys,
                         gates,
                         nullptr,
                         nullptr,
                         positions,
                         cu,
                         state_ids,
                         read_ids,
                         snapshot,
                         tail,
                         states,
                         tail_len);
}

// Materialize all gathered compressed pools and the recurrent tail in one
// launch. The two halves touch disjoint cache regions and run independently in
// the same block grid.
__global__ void scatter_indexer_cp(const uint8_t* gathered,
                                   const int64_t* pool_source_offsets,
                                   const int64_t* pool_cache_byte_indices,
                                   int64_t pool_count,
                                   const int64_t* tail_source_offsets,
                                   const int64_t* positions,
                                   const int32_t* cu,
                                   const int32_t* state_ids,
                                   const int32_t* read_ids,
                                   uint8_t* cache,
                                   const c10::BFloat16* snapshot,
                                   c10::BFloat16* tail,
                                   int64_t states,
                                   int64_t tail_len,
                                   int32_t request_count,
                                   int64_t tail_count) {
  const int64_t block = blockIdx.x;
  if (block < pool_count) {
    for (int64_t byte = threadIdx.x; byte < kPoolPacketBytes;
         byte += blockDim.x) {
      cache[pool_cache_byte_indices[block * kPoolPacketBytes + byte]] =
          gathered[pool_source_offsets[block] + byte];
    }
  }
  if (block < request_count && tail_count > 0) {
    update_pool_tails_impl(static_cast<int32_t>(block),
                           threadIdx.x,
                           nullptr,
                           nullptr,
                           gathered,
                           tail_source_offsets,
                           positions,
                           cu,
                           state_ids,
                           read_ids,
                           snapshot,
                           tail,
                           states,
                           tail_len);
  }
}

// Sixteen lanes transform one 128-element head; one block handles 16 of
// the 32 heads in a token. All lanes participate in every shuffle.
__global__ void quantize_indexer_query(const c10::BFloat16* query,
                                       const float* weights,
                                       c10::Float8_e4m3fn* output,
                                       float* scaled_weights) {
  constexpr int32_t kGroupLanes = 16;
  constexpr int32_t kItemsPerLane = 8;
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * 16 + threadIdx.x / kGroupLanes;
  const int32_t lane = threadIdx.x % kGroupLanes;
  const int64_t base = row * 128 + lane * kItemsPerLane;
  float value[kItemsPerLane];
  if (reinterpret_cast<uintptr_t>(query) % alignof(uint4) == 0) {
    const uint4 packed = *reinterpret_cast<const uint4*>(query + base);
    const uint32_t pairs[] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      value[2 * i] = __uint_as_float(pairs[i] << 16);
      value[2 * i + 1] = __uint_as_float(pairs[i] & 0xffff0000u);
    }
  } else {
#pragma unroll
    for (int32_t i = 0; i < kItemsPerLane; ++i) {
      value[i] = static_cast<float>(query[base + i]);
    }
  }

#pragma unroll
  for (int32_t step = 1; step < kItemsPerLane; step <<= 1) {
#pragma unroll
    for (int32_t group = 0; group < kItemsPerLane; group += 2 * step) {
#pragma unroll
      for (int32_t offset = 0; offset < step; ++offset) {
        const float left = value[group + offset];
        const float right = value[group + step + offset];
        value[group + offset] = left + right;
        value[group + step + offset] = left - right;
      }
    }
  }
#pragma unroll
  for (int32_t lane_mask = 1; lane_mask < kGroupLanes; lane_mask <<= 1) {
#pragma unroll
    for (int32_t item = 0; item < kItemsPerLane; ++item) {
      const float other =
          __shfl_xor_sync(0xffffffffu, value[item], lane_mask, kGroupLanes);
      value[item] =
          (lane & lane_mask) ? other - value[item] : value[item] + other;
    }
  }

#pragma unroll
  for (int32_t item = 0; item < kItemsPerLane; ++item) {
    value[item] =
        static_cast<float>(c10::BFloat16(value[item] * 0.08838834764831845f));
  }
  float max_value = 0.0f;
#pragma unroll
  for (int32_t item = 0; item < kItemsPerLane; ++item) {
    max_value = fmaxf(max_value, fabsf(value[item]));
  }
#pragma unroll
  for (int32_t offset = kGroupLanes / 2; offset > 0; offset >>= 1) {
    max_value =
        fmaxf(max_value,
              __shfl_xor_sync(0xffffffffu, max_value, offset, kGroupLanes));
  }
  const float scale = exp2f(ceilf(log2f(fmaxf(max_value, 1.0e-4f) / 448.0f)));
  // The scale is a power of two, so multiplying by its inverse preserves
  // the scaled values while allowing a packed four-value FP8 conversion.
  const float inv_scale = 1.0f / scale;
#pragma unroll
  for (int32_t i = 0; i < kItemsPerLane; i += 4) {
    const float4 scaled = {value[i] * inv_scale,
                           value[i + 1] * inv_scale,
                           value[i + 2] * inv_scale,
                           value[i + 3] * inv_scale};
    *reinterpret_cast<uint32_t*>(output + base + i) =
        __musa_cvt_float4_to_fp8x4(scaled, __MT_SATFINITE, __MT_E4M3);
  }
  if (lane == 0) {
    scaled_weights[row] = weights[row] * scale * (1.0f / 64.0f);
  }
}

// Map finite FP32 scores to ascending integer keys, including equal signed
// zeros.
__device__ __forceinline__ uint32_t pool_score_key(float score) {
  const uint32_t bits = score == 0.0f ? 0u : __float_as_uint(score);
  return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}

__device__ void select_pools_in_logical_order(const float* scores,
                                              int32_t* selected,
                                              uint32_t length,
                                              uint32_t wanted) {
  using Scan = cub::BlockScan<uint32_t, kPoolSelectionThreads>;
  __shared__ typename Scan::TempStorage scan;
  __shared__ uint32_t histogram[256];
  __shared__ uint32_t threshold;
  __shared__ uint32_t remaining;
  const uint32_t lane = threadIdx.x;
  if (lane == 0) {
    threshold = 0;
    remaining = wanted;
  }
  __syncthreads();

  // Find the exact kth score. Only counts are atomic; membership must not
  // depend on which thread writes an equal-scoring pool first.
  uint32_t mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (lane < 256) {
      histogram[lane] = 0;
    }
    __syncthreads();
    for (uint32_t i = lane; i < length; i += kPoolSelectionThreads) {
      const uint32_t key = pool_score_key(scores[i]);
      if ((key & mask) == threshold) {
        atomicAdd(&histogram[(key >> shift) & 255u], 1u);
      }
    }
    __syncthreads();
    if (lane == 0) {
      uint32_t rank = remaining;
      for (int bin = 255; bin >= 0; --bin) {
        if (rank <= histogram[bin]) {
          threshold |= static_cast<uint32_t>(bin) << shift;
          remaining = rank;
          break;
        }
        rank -= histogram[bin];
      }
    }
    __syncthreads();
    mask |= 255u << shift;
  }

  // Consecutive ranges make both the boundary tie break and the output order
  // follow logical pool IDs. Keep all higher scores and the first remaining
  // ties.
  const uint32_t span =
      (length + kPoolSelectionThreads - 1) / kPoolSelectionThreads;
  const uint32_t begin = lane * span;
  const uint32_t end = min(length, begin + span);
  uint32_t higher = 0;
  uint32_t ties = 0;
  for (uint32_t i = begin; i < end; ++i) {
    const uint32_t key = pool_score_key(scores[i]);
    higher += key > threshold;
    ties += key == threshold;
  }
  uint32_t prior_ties;
  Scan(scan).ExclusiveSum(ties, prior_ties);
  __syncthreads();
  uint32_t keep =
      prior_ties < remaining ? min(ties, remaining - prior_ties) : 0;
  uint32_t output_index;
  Scan(scan).ExclusiveSum(higher + keep, output_index);
  for (uint32_t i = begin; i < end; ++i) {
    const uint32_t key = pool_score_key(scores[i]);
    if (key > threshold) {
      selected[output_index++] = i;
    } else if (key == threshold && keep > 0) {
      selected[output_index++] = i;
      --keep;
    }
  }
}

__global__ void select_pool_tokens_sgl(const float* scores,
                                       const int32_t* pool_lengths,
                                       const int64_t* positions,
                                       const int32_t* rows,
                                       int32_t* tokens,
                                       int32_t* lengths,
                                       int64_t score_stride,
                                       int64_t pools,
                                       int64_t first_request,
                                       int64_t request_end,
                                       int64_t width,
                                       int64_t token_topk) {
  __shared__ int32_t selected[512];
  const int64_t row = blockIdx.x;
  const int32_t lane = threadIdx.x;
  const int64_t request = max(rows[row], 0);
  if (request < first_request || request >= request_end) {
    return;
  }
  const int64_t visible = rows[row] >= 0 ? positions[row] + 1 : 0;
  const int64_t tail = visible % 4;
  const int64_t end = visible <= token_topk ? visible : token_topk + tail;
  const uint32_t pool_length = static_cast<uint32_t>(max(pool_lengths[row], 0));
  const uint32_t wanted = static_cast<uint32_t>(
      (token_topk / 4 < pool_length) ? token_topk / 4 : pool_length);
  if (lane == 0) {
    lengths[row] = static_cast<int32_t>(end);
  }
  if (visible > token_topk && wanted > 0) {
    if (pool_length == wanted) {
      if (lane < static_cast<int32_t>(pool_length)) {
        selected[lane] = lane;
      }
    } else {
      select_pools_in_logical_order(
          scores + row * score_stride + (request - first_request) * pools,
          selected,
          pool_length,
          wanted);
    }
  }
  __syncthreads_lm();
  for (int64_t column = lane; column < width; column += kPoolSelectionThreads) {
    int32_t token = -1;
    if (visible <= token_topk) {
      if (column < end) {
        token = static_cast<int32_t>(column);
      }
    } else if (column < token_topk) {
      const int64_t pool_slot = column / 4;
      if (pool_slot < wanted) {
        token = selected[pool_slot] * 4 + static_cast<int32_t>(column % 4);
      }
    } else if (column < end) {
      token = static_cast<int32_t>((visible / 4) * 4 + column - token_topk);
    }
    tokens[row * width + column] = token;
  }
}

// A physical page stores 64 FP8 keys followed by 64 FP32 scales.
__global__ void gather_pool_prefix(const uint8_t* cache,
                                   const int32_t* table,
                                   uint8_t* keys,
                                   float* scales,
                                   int64_t pools,
                                   int64_t table_stride,
                                   int64_t physical_pages) {
  const int64_t page = blockIdx.x;
  const int64_t request = blockIdx.y;
  const int64_t count = min(int64_t{64}, pools - page * 64);
  const int32_t physical = table[request * table_stride + page];
  const int64_t offset = request * pools + page * 64;
  // Shorter requests and graph padding can have unmapped trailing pages.
  if (physical < 0 || physical >= physical_pages) {
    return;
  }
  const uint8_t* source = cache + static_cast<int64_t>(physical) * 64 * 132;
  uint8_t* destination = keys + offset * 128;
  if (reinterpret_cast<uintptr_t>(source) % alignof(uint4) == 0 &&
      reinterpret_cast<uintptr_t>(destination) % alignof(uint4) == 0) {
    for (int64_t i = threadIdx.x; i < count * 128 / sizeof(uint4);
         i += blockDim.x) {
      reinterpret_cast<uint4*>(destination)[i] =
          reinterpret_cast<const uint4*>(source)[i];
    }
  } else {
    for (int64_t i = threadIdx.x; i < count * 128; i += blockDim.x) {
      destination[i] = source[i];
    }
  }
  if (threadIdx.x < count) {
    scales[offset + threadIdx.x] =
        reinterpret_cast<const float*>(source + 64 * 128)[threadIdx.x];
  }
}

void check_tensor(const torch::Tensor& value,
                  const torch::Tensor& anchor,
                  torch::ScalarType dtype) {
  CHECK(value.defined());
  CHECK_EQ(value.device(), anchor.device());
  CHECK_EQ(value.scalar_type(), dtype);
  CHECK(value.is_contiguous());
}

// Keep the foreign allocator's tensor alive until the Torch consumer finishes.
// The existing FFI stream guard orders its producer before Torch reads it.
torch::Tensor own_logits(ffi::Tensor tensor,
                         const torch::TensorOptions& options) {
  std::vector<int64_t> shape(tensor.shape().begin(), tensor.shape().end());
  std::vector<int64_t> strides;
  for (int32_t dim = 0; dim < tensor.ndim(); ++dim) {
    strides.push_back(tensor.stride(dim));
  }
  void* data = tensor.data_ptr();
  return torch::from_blob(
      data,
      shape,
      strides,
      [owner = std::move(tensor)](void*) {},
      options.dtype(torch::kFloat32));
}
}  // namespace

Glm5NextIndexerSelection glm5_next_indexer(const torch::Tensor& query,
                                           const torch::Tensor& raw_key,
                                           const torch::Tensor& gate,
                                           const torch::Tensor& weights,
                                           const torch::Tensor& ape,
                                           const torch::Tensor& positions,
                                           const torch::Tensor& cu_seqlens,
                                           const torch::Tensor& state_ids,
                                           const torch::Tensor& read_state_ids,
                                           const torch::Tensor& block_table,
                                           torch::Tensor& cache,
                                           torch::Tensor& tail,
                                           int64_t max_context,
                                           int64_t token_topk) {
  RECORD_USER_SCOPE("kernel: glm5_next_indexer");
  CHECK(query.device().is_privateuseone());
  XLLMDeviceGuard device_guard(query.device());
  check_tensor(query, query, torch::kBFloat16);
  check_tensor(raw_key, query, torch::kBFloat16);
  check_tensor(gate, query, torch::kBFloat16);
  check_tensor(weights, query, torch::kFloat32);
  check_tensor(ape, query, torch::kFloat32);
  check_tensor(positions, query, torch::kInt64);
  check_tensor(cu_seqlens, query, torch::kInt32);
  check_tensor(state_ids, query, torch::kInt32);
  check_tensor(read_state_ids, query, torch::kInt32);
  check_tensor(block_table, query, torch::kInt32);
  check_tensor(cache, query, torch::kUInt8);
  check_tensor(tail, query, torch::kBFloat16);
  CHECK_EQ(query.dim(), 3);
  const int64_t tokens = query.size(0);
  CHECK_EQ(query.sizes(), torch::IntArrayRef({tokens, 32, 128}));
  CHECK_EQ(raw_key.sizes(), torch::IntArrayRef({tokens, 128}));
  CHECK_EQ(gate.sizes(), raw_key.sizes());
  CHECK_EQ(weights.sizes(), torch::IntArrayRef({tokens, 32}));
  CHECK_EQ(ape.sizes(), torch::IntArrayRef({4, 128}));
  CHECK_EQ(positions.sizes(), torch::IntArrayRef({tokens}));
  CHECK_EQ(block_table.dim(), 2);
  const int64_t batch = block_table.size(0);
  CHECK_EQ(cu_seqlens.sizes(), torch::IntArrayRef({batch + 1}));
  CHECK_EQ(state_ids.sizes(), torch::IntArrayRef({batch}));
  CHECK_EQ(read_state_ids.sizes(), state_ids.sizes());
  CHECK_EQ(cache.dim(), 4);
  CHECK_EQ(cache.sizes().slice(1), torch::IntArrayRef({64, 1, 132}));
  CHECK_EQ(tail.dim(), 4);
  CHECK_EQ(tail.size(1), 2);
  CHECK_GE(tail.size(2), 4);
  CHECK_EQ(tail.size(3), 128);
  CHECK_GT(token_topk, 0);
  CHECK_EQ(token_topk % 4, 0);
  CHECK_LE(token_topk, 2048);
  CHECK_GT(max_context, 0);
  CHECK_LE(max_context, block_table.size(1) * 256);
  CHECK_LE(max_context, std::numeric_limits<int32_t>::max());
  auto ints = query.options().dtype(torch::kInt32);
  if (tokens == 0) {
    return glm5_next_indexer_select(query,
                                    weights,
                                    positions,
                                    torch::empty({0}, ints),
                                    block_table,
                                    cache,
                                    max_context,
                                    token_topk);
  }
  auto query_rows = torch::empty({tokens}, ints);
  musaDeviceProp properties{};
  CHECK_EQ(musaGetDeviceProperties(&properties, query.device().index()),
           musaSuccess);
  CHECK_EQ(properties.major * 10 + properties.minor, 31);
  if (max_context > token_topk) {
    get_function("glm_kpool_nonpaged_v1", "fp8_mqa_logits");
  }
  const auto stream = current_musa_stream(query.device());
  auto pool_lengths = torch::empty({tokens}, ints);
  auto snapshot =
      read_state_ids.data_ptr() != state_ids.data_ptr() ? tail.clone() : tail;
  if (tokens > batch) {
    update_pools_parallel<<<tokens, 128, 0, stream>>>(
        raw_key.data_ptr<c10::BFloat16>(),
        gate.data_ptr<c10::BFloat16>(),
        ape.data_ptr<float>(),
        positions.data_ptr<int64_t>(),
        cu_seqlens.data_ptr<int32_t>(),
        state_ids.data_ptr<int32_t>(),
        read_state_ids.data_ptr<int32_t>(),
        block_table.data_ptr<int32_t>(),
        cache.data_ptr<uint8_t>(),
        snapshot.data_ptr<c10::BFloat16>(),
        query_rows.data_ptr<int32_t>(),
        pool_lengths.data_ptr<int32_t>(),
        tail.size(0),
        tail.size(2),
        cache.size(0),
        block_table.size(1));
    update_pool_tails<<<batch, 128, 0, stream>>>(
        raw_key.data_ptr<c10::BFloat16>(),
        gate.data_ptr<c10::BFloat16>(),
        positions.data_ptr<int64_t>(),
        cu_seqlens.data_ptr<int32_t>(),
        state_ids.data_ptr<int32_t>(),
        read_state_ids.data_ptr<int32_t>(),
        snapshot.data_ptr<c10::BFloat16>(),
        tail.data_ptr<c10::BFloat16>(),
        tail.size(0),
        tail.size(2));
  } else {
    update_pools<<<batch, 128, 0, stream>>>(raw_key.data_ptr<c10::BFloat16>(),
                                            gate.data_ptr<c10::BFloat16>(),
                                            ape.data_ptr<float>(),
                                            positions.data_ptr<int64_t>(),
                                            cu_seqlens.data_ptr<int32_t>(),
                                            state_ids.data_ptr<int32_t>(),
                                            read_state_ids.data_ptr<int32_t>(),
                                            block_table.data_ptr<int32_t>(),
                                            cache.data_ptr<uint8_t>(),
                                            snapshot.data_ptr<c10::BFloat16>(),
                                            tail.data_ptr<c10::BFloat16>(),
                                            query_rows.data_ptr<int32_t>(),
                                            pool_lengths.data_ptr<int32_t>(),
                                            tail.size(0),
                                            tail.size(2),
                                            cache.size(0),
                                            block_table.size(1));
  }
  check_musa_kernel_launch("GLM IndexPool update");
  Glm5NextIndexerQuery prepared;
  if (max_context > token_topk) {
    prepared = glm5_next_indexer_prepare_query(query, weights);
  }
  return glm5_next_indexer_select(prepared,
                                  positions,
                                  query_rows,
                                  block_table,
                                  cache,
                                  max_context,
                                  token_topk,
                                  pool_lengths);
}

Glm5NextIndexerQuery glm5_next_indexer_prepare_query(
    const torch::Tensor& query,
    const torch::Tensor& weights) {
  XLLMDeviceGuard device_guard(query.device());
  check_tensor(query, query, torch::kBFloat16);
  check_tensor(weights, query, torch::kFloat32);
  const int64_t tokens = query.size(0);
  CHECK_GT(tokens, 0);
  CHECK_EQ(query.sizes(), torch::IntArrayRef({tokens, 32, 128}));
  CHECK_EQ(weights.sizes(), torch::IntArrayRef({tokens, 32}));
  auto quant = torch::empty({tokens, 32, 128},
                            query.options().dtype(torch::kFloat8_e4m3fn));
  // MATE checks the row stride even for single-token decode.
  auto scaled_weights = torch::empty({tokens, 32}, weights.options());
  quantize_indexer_query<<<tokens * 2,
                           256,
                           0,
                           current_musa_stream(query.device())>>>(
      query.data_ptr<c10::BFloat16>(),
      weights.data_ptr<float>(),
      quant.data_ptr<c10::Float8_e4m3fn>(),
      scaled_weights.data_ptr<float>());
  check_musa_kernel_launch("GLM IndexPool query quantization");

  return {std::move(quant), std::move(scaled_weights)};
}

Glm5NextIndexerSelection glm5_next_indexer_select(
    const torch::Tensor& query,
    const torch::Tensor& weights,
    const torch::Tensor& positions,
    const torch::Tensor& rows,
    const torch::Tensor& block_table,
    const torch::Tensor& cache,
    int64_t max_context,
    int64_t token_topk) {
  const int64_t tokens = query.size(0);
  check_tensor(query, positions, torch::kBFloat16);
  check_tensor(weights, positions, torch::kFloat32);
  CHECK_EQ(query.sizes(), torch::IntArrayRef({positions.size(0), 32, 128}));
  CHECK_EQ(weights.sizes(), torch::IntArrayRef({tokens, 32}));
  Glm5NextIndexerQuery prepared;
  if (tokens > 0 && max_context > token_topk) {
    prepared = glm5_next_indexer_prepare_query(query, weights);
  }
  return glm5_next_indexer_select(
      prepared, positions, rows, block_table, cache, max_context, token_topk);
}

Glm5NextIndexerSelection glm5_next_indexer_select(
    const Glm5NextIndexerQuery& prepared,
    const torch::Tensor& positions,
    const torch::Tensor& rows,
    const torch::Tensor& block_table,
    const torch::Tensor& cache,
    int64_t max_context,
    int64_t token_topk,
    const torch::Tensor& updated_pool_lengths) {
  RECORD_USER_SCOPE("kernel: glm5_next_indexer_select");
  XLLMDeviceGuard device_guard(positions.device());
  check_tensor(positions, positions, torch::kInt64);
  check_tensor(rows, positions, torch::kInt32);
  check_tensor(block_table, positions, torch::kInt32);
  check_tensor(cache, positions, torch::kUInt8);
  const int64_t tokens = positions.size(0);
  CHECK_EQ(positions.sizes(), torch::IntArrayRef({tokens}));
  CHECK_EQ(rows.sizes(), positions.sizes());
  CHECK_EQ(block_table.dim(), 2);
  CHECK_EQ(cache.dim(), 4);
  CHECK_EQ(cache.sizes().slice(1), torch::IntArrayRef({64, 1, 132}));
  CHECK_GT(max_context, 0);
  CHECK_LE(max_context, std::numeric_limits<int32_t>::max());
  CHECK_LE(max_context, block_table.size(1) * 256);
  CHECK_GT(token_topk, 0);
  CHECK_EQ(token_topk % 4, 0);
  CHECK_LE(token_topk, 2048);
  const int64_t width = ((token_topk + 3 + 127) / 128) * 128;
  auto ints = positions.options().dtype(torch::kInt32);
  Glm5NextIndexerSelection result{
      torch::empty({tokens, width}, ints), torch::empty({tokens}, ints), rows};
  if (tokens == 0) {
    return result;
  }
  if (updated_pool_lengths.defined()) {
    check_tensor(updated_pool_lengths, positions, torch::kInt32);
    CHECK_EQ(updated_pool_lengths.sizes(), positions.sizes());
  }
  const torch::Tensor pool_lengths =
      updated_pool_lengths.defined()
          ? updated_pool_lengths
          : torch::where(rows.ge(0), (positions + 1).div(4, "floor"), 0)
                .to(torch::kInt32);
  musaDeviceProp properties{};
  CHECK_EQ(musaGetDeviceProperties(&properties, positions.device().index()),
           musaSuccess);
  CHECK_EQ(properties.major * 10 + properties.minor, 31);
  const auto stream = current_musa_stream(positions.device());
  const int64_t pools = max_context / 4;
  const int64_t batch = block_table.size(0);
  CHECK_GT(batch, 0);
  const auto select_rows = [&](const float* scores,
                               int64_t stride,
                               int64_t first,
                               int64_t size,
                               int64_t first_request,
                               int64_t request_end) {
    select_pool_tokens_sgl<<<size, kPoolSelectionThreads, 0, stream>>>(
        scores,
        pool_lengths.data_ptr<int32_t>() + first,
        positions.data_ptr<int64_t>() + first,
        rows.data_ptr<int32_t>() + first,
        result.tokens.data_ptr<int32_t>() + first * width,
        result.lengths.data_ptr<int32_t>() + first,
        stride,
        pools,
        first_request,
        request_end,
        width,
        token_topk);
    check_musa_kernel_launch("GLM IndexPool fused candidate selection");
  };
  if (max_context <= token_topk) {
    select_rows(nullptr, 0, 0, tokens, 0, batch);
    return result;
  }

  const auto& quant = prepared.fp8;
  const auto& scaled_weights = prepared.scaled_weights;
  check_tensor(quant, positions, torch::kFloat8_e4m3fn);
  check_tensor(scaled_weights, positions, torch::kFloat32);
  CHECK_EQ(quant.sizes(), torch::IntArrayRef({tokens, 32, 128}));
  CHECK_EQ(scaled_weights.sizes(), torch::IntArrayRef({tokens, 32}));

  // Pack consecutive requests so every Q has a contiguous logical K range.
  // Bound the replicated prefix storage for batches with widely varying
  // lengths.
  constexpr int64_t kGatherBudget = 64 * 1024 * 1024;
  const int64_t group_size =
      std::clamp<int64_t>(kGatherBudget / (pools * kPoolPacketBytes),
                          1,
                          std::min<int64_t>(batch, 65535));
  const int64_t max_keys = group_size * pools;
  int64_t chunk = tokens;
  if (tokens * max_keys >= kMqaLogitsSkipChunkElements) {
    int64_t budget = kMqaLogitsSkipChunkElements * sizeof(float);
    // Allocation recording and graph capture must agree on Q chunk shapes.
    if (get_ffi_alloc_mode() == FfiAllocMode::kPassthrough &&
        !is_stream_capturing()) {
      size_t free_memory = 0;
      size_t total_memory = 0;
      CHECK_EQ(musaMemGetInfo(&free_memory, &total_memory), musaSuccess);
      budget = std::min(free_memory * kMqaLogitsFreeMemNumerator /
                            kMqaLogitsFreeMemDenominator,
                        total_memory * kMqaLogitsTotalMemNumerator /
                            kMqaLogitsTotalMemDenominator);
    }
    chunk = std::clamp<int64_t>(
        budget / ((max_keys + 128) * sizeof(float)), 1, tokens);
  }
  auto score_fn = get_function("glm_kpool_nonpaged_v1", "fp8_mqa_logits");
  for (int64_t request = 0; request < batch; request += group_size) {
    const int64_t count = std::min(group_size, batch - request);
    auto keys = torch::empty({count * pools, 128}, quant.options());
    auto scales = torch::empty({count * pools}, scaled_weights.options());
    gather_pool_prefix<<<dim3((pools + 63) / 64, count), 256, 0, stream>>>(
        cache.data_ptr<uint8_t>(),
        block_table.data_ptr<int32_t>() + request * block_table.size(1),
        static_cast<uint8_t*>(keys.data_ptr()),
        scales.data_ptr<float>(),
        pools,
        block_table.size(1),
        cache.size(0));
    check_musa_kernel_launch("GLM IndexPool prefix gather");
    auto starts = torch::zeros_like(pool_lengths);
    auto ends = pool_lengths;
    if (batch > 1) {
      starts = (rows - request).clamp(0, count - 1) * pools;
      ends = starts + torch::where(rows.ge(request) & rows.lt(request + count),
                                   pool_lengths,
                                   0);
    }
    for (int64_t first = 0; first < tokens; first += chunk) {
      const int64_t size = std::min(chunk, tokens - first);
      ffi::Tensor logits;
      {
        TvmffiStreamGuard guard(positions.device());
        logits = score_fn(to_ffi_tensor(quant.narrow(0, first, size)),
                          to_ffi_tensor(keys),
                          to_ffi_tensor(scaled_weights.narrow(0, first, size)),
                          to_ffi_tensor(starts.narrow(0, first, size)),
                          to_ffi_tensor(ends.narrow(0, first, size)),
                          to_ffi_tensor(scales),
                          false,
                          int64_t{0})
                     .cast<ffi::Tensor>();
      }
      auto scores = own_logits(std::move(logits), positions.options());
      select_rows(scores.data_ptr<float>(),
                  scores.stride(0),
                  first,
                  size,
                  request,
                  request + count);
    }
  }
  return result;
}
// CP owns a contiguous range of pool-ending rows. Only the preceding three
// projected key/gate rows are needed from other ranks. The recurrent tail is
// read here and finalized after the compressed pool exchange.
void glm5_next_indexer_update_cp(const torch::Tensor& keys,
                                 const torch::Tensor& gates,
                                 const torch::Tensor& ape,
                                 const torch::Tensor& positions,
                                 const torch::Tensor& cu,
                                 const torch::Tensor& ids,
                                 const torch::Tensor& read_ids,
                                 const torch::Tensor& table,
                                 torch::Tensor& cache,
                                 const torch::Tensor& tail,
                                 int64_t first_row,
                                 int64_t count,
                                 int64_t key_begin) {
  RECORD_USER_SCOPE("kernel: glm5_next_indexer_update_cp");
  XLLMDeviceGuard device_guard(keys.device());
  CHECK_GE(count, 0);
  CHECK_GE(first_row, key_begin);
  CHECK_GE(key_begin, 0);
  CHECK_LE(first_row + count, positions.numel());
  CHECK_EQ(keys.sizes(),
           torch::IntArrayRef({first_row + count - key_begin, 128}));
  CHECK_EQ(gates.sizes(), keys.sizes());
  CHECK_EQ(ape.sizes(), torch::IntArrayRef({4, 128}));
  CHECK_EQ(positions.dim(), 1);
  CHECK_EQ(table.dim(), 2);
  CHECK_EQ(cu.sizes(), torch::IntArrayRef({table.size(0) + 1}));
  CHECK_EQ(ids.sizes(), torch::IntArrayRef({table.size(0)}));
  CHECK_EQ(read_ids.sizes(), ids.sizes());
  CHECK_EQ(cache.dim(), 4);
  CHECK_EQ(cache.sizes().slice(1), torch::IntArrayRef({64, 1, 132}));
  CHECK_EQ(tail.dim(), 4);
  CHECK_EQ(tail.size(1), 2);
  CHECK_GE(tail.size(2), 4);
  CHECK_EQ(tail.size(3), 128);
  for (const auto& value : {keys, gates, tail}) {
    check_tensor(value, keys, torch::kBFloat16);
  }
  check_tensor(ape, keys, torch::kFloat32);
  check_tensor(positions, keys, torch::kInt64);
  for (const auto& value : {cu, ids, read_ids, table}) {
    check_tensor(value, keys, torch::kInt32);
  }
  check_tensor(cache, keys, torch::kUInt8);
  if (count == 0) {
    return;
  }
  auto rows = torch::empty({count}, keys.options().dtype(torch::kInt32));
  auto lengths = torch::empty_like(rows);
  update_pools_parallel<<<count, 128, 0, current_musa_stream(keys.device())>>>(
      keys.data_ptr<c10::BFloat16>(),
      gates.data_ptr<c10::BFloat16>(),
      ape.data_ptr<float>(),
      positions.data_ptr<int64_t>(),
      cu.data_ptr<int32_t>(),
      ids.data_ptr<int32_t>(),
      read_ids.data_ptr<int32_t>(),
      table.data_ptr<int32_t>(),
      cache.data_ptr<uint8_t>(),
      tail.data_ptr<c10::BFloat16>(),
      rows.data_ptr<int32_t>(),
      lengths.data_ptr<int32_t>(),
      tail.size(0),
      tail.size(2),
      cache.size(0),
      table.size(1),
      first_row,
      key_begin);
  check_musa_kernel_launch("GLM CP IndexPool update");
}

void glm5_next_indexer_update_tail(const torch::Tensor& keys,
                                   const torch::Tensor& gates,
                                   const torch::Tensor& positions,
                                   const torch::Tensor& cu,
                                   const torch::Tensor& ids,
                                   const torch::Tensor& read_ids,
                                   torch::Tensor& tail) {
  RECORD_USER_SCOPE("kernel: glm5_next_indexer_update_tail");
  XLLMDeviceGuard device_guard(keys.device());
  for (const auto& value : {keys, gates, tail}) {
    check_tensor(value, keys, torch::kBFloat16);
  }
  for (const auto& value : {cu, ids, read_ids}) {
    check_tensor(value, keys, torch::kInt32);
  }
  check_tensor(positions, keys, torch::kInt64);
  CHECK_EQ(keys.sizes(), torch::IntArrayRef({positions.numel(), 128}));
  CHECK_EQ(gates.sizes(), keys.sizes());
  CHECK_GT(ids.numel(), 0);
  CHECK_EQ(cu.numel(), ids.numel() + 1);
  CHECK_EQ(read_ids.sizes(), ids.sizes());
  CHECK_EQ(tail.dim(), 4);
  CHECK_EQ(tail.size(1), 2);
  CHECK_GE(tail.size(2), 4);
  CHECK_EQ(tail.size(3), 128);
  auto snapshot = tail.clone();
  update_pool_tails<<<ids.numel(),
                      128,
                      0,
                      current_musa_stream(keys.device())>>>(
      keys.data_ptr<c10::BFloat16>(),
      gates.data_ptr<c10::BFloat16>(),
      positions.data_ptr<int64_t>(),
      cu.data_ptr<int32_t>(),
      ids.data_ptr<int32_t>(),
      read_ids.data_ptr<int32_t>(),
      snapshot.data_ptr<c10::BFloat16>(),
      tail.data_ptr<c10::BFloat16>(),
      tail.size(0),
      tail.size(2));
  check_musa_kernel_launch("GLM CP IndexPool tail update");
}

torch::Tensor glm5_next_pool_byte_indices(const torch::Tensor& physical) {
  XLLMDeviceGuard guard(physical.device());
  CHECK_EQ(physical.dim(), 1);
  CHECK(physical.is_contiguous());
  auto output =
      torch::empty({physical.numel() * kPoolPacketBytes}, physical.options());
  if (output.numel() > 0) {
    constexpr int32_t threads = 256;
    const int64_t blocks = (output.numel() + threads - 1) / threads;
    CHECK_LE(blocks, std::numeric_limits<int32_t>::max());
    fill_pool_byte_indices<<<blocks,
                             threads,
                             0,
                             current_musa_stream(physical.device())>>>(
        physical.data_ptr<int64_t>(),
        output.data_ptr<int64_t>(),
        output.numel());
    check_musa_kernel_launch("GLM CP pool byte indices");
  }
  return output;
}

void glm5_next_indexer_scatter_cp(const torch::Tensor& gathered,
                                  const torch::Tensor& pool_source_offsets,
                                  const torch::Tensor& pool_cache_byte_indices,
                                  const torch::Tensor& tail_source_offsets,
                                  const torch::Tensor& positions,
                                  const torch::Tensor& cu,
                                  const torch::Tensor& ids,
                                  const torch::Tensor& read_ids,
                                  torch::Tensor& cache,
                                  torch::Tensor& tail) {
  RECORD_USER_SCOPE("kernel: glm5_next_indexer_scatter_cp");
  XLLMDeviceGuard device_guard(gathered.device());
  check_tensor(gathered, gathered, torch::kUInt8);
  for (const auto& value : {pool_source_offsets,
                            pool_cache_byte_indices,
                            tail_source_offsets,
                            positions}) {
    check_tensor(value, gathered, torch::kInt64);
  }
  for (const auto& value : {cu, ids, read_ids}) {
    check_tensor(value, gathered, torch::kInt32);
  }
  check_tensor(cache, gathered, torch::kUInt8);
  check_tensor(tail, gathered, torch::kBFloat16);
  CHECK_EQ(gathered.dim(), 1);
  CHECK_EQ(pool_cache_byte_indices.numel(),
           pool_source_offsets.numel() * kPoolPacketBytes);
  CHECK_EQ(tail_source_offsets.numel(), positions.numel());
  CHECK_GT(ids.numel(), 0);
  CHECK_EQ(cu.numel(), ids.numel() + 1);
  CHECK_EQ(read_ids.sizes(), ids.sizes());
  CHECK_EQ(cache.dim(), 4);
  CHECK_EQ(cache.sizes().slice(1), torch::IntArrayRef({64, 1, 132}));
  CHECK_EQ(tail.dim(), 4);
  CHECK_EQ(tail.size(1), 2);
  CHECK_GE(tail.size(2), 4);
  CHECK_EQ(tail.size(3), 128);
  const int64_t pool_count = pool_source_offsets.numel();
  const int64_t blocks = std::max(pool_count, ids.numel());
  CHECK_LE(blocks, std::numeric_limits<int32_t>::max());
  auto snapshot = tail.clone();
  scatter_indexer_cp<<<static_cast<int32_t>(blocks),
                       128,
                       0,
                       current_musa_stream(gathered.device())>>>(
      gathered.data_ptr<uint8_t>(),
      pool_source_offsets.data_ptr<int64_t>(),
      pool_cache_byte_indices.data_ptr<int64_t>(),
      pool_count,
      tail_source_offsets.data_ptr<int64_t>(),
      positions.data_ptr<int64_t>(),
      cu.data_ptr<int32_t>(),
      ids.data_ptr<int32_t>(),
      read_ids.data_ptr<int32_t>(),
      cache.data_ptr<uint8_t>(),
      snapshot.data_ptr<c10::BFloat16>(),
      tail.data_ptr<c10::BFloat16>(),
      tail.size(0),
      tail.size(2),
      static_cast<int32_t>(ids.numel()),
      tail_source_offsets.numel());
  check_musa_kernel_launch("GLM CP Indexed cache and tail scatter");
}
}  // namespace xllm::kernel::musa
