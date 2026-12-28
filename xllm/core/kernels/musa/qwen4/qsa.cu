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

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <limits>

#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kDim = 128;
constexpr int32_t kHeads = 4;
constexpr int32_t kRotary = 64;
constexpr int32_t kRatio = 4;
constexpr int32_t kTopK = 512;
constexpr int32_t kLogicalBlocks = 2 * kTopK;
constexpr int32_t kBlocksPerTile = 16;
static_assert(kTopK % (kBlocksPerTile * 16) == 0);
constexpr int32_t kShards = 32;
constexpr int32_t kSelectShards = 32;
constexpr int32_t kMaxCandidates = kSelectShards * kTopK;
constexpr int32_t kOutWidth = kTopK * kRatio + kRatio - 1;
constexpr int32_t kThreads = 128;
constexpr int32_t kSelectThreads = 256;
constexpr int32_t kGroupThreads = 16;
constexpr int32_t kWidth = kDim / kGroupThreads;
constexpr int32_t kItemsPerThread = 2 * kTopK / kThreads;
constexpr int32_t kInvalidGroup = std::numeric_limits<int32_t>::max();

using Bf16 = __mt_bfloat16;
using Sort = cub::BlockRadixSort<float, kThreads, kItemsPerThread, int32_t>;

struct QsaParams {
  const Bf16* query;
  const Bf16* cache;
  const int32_t* table;
  const int32_t* complete;
  float* scores;
  int32_t* groups;
  int32_t page_size;
  int32_t table_width;
  int32_t num_pages;
};

struct QsaSelectParams {
  const Bf16* query;
  const Bf16* cache;
  const int32_t* table;
  const int32_t* lengths;
  const int32_t* complete;
  float* scores;
  int32_t* groups;
  int32_t* slots;
  int32_t page_size;
  int32_t table_width;
  int32_t num_pages;
  int32_t candidate_stride;
  int64_t table_stride;
  int32_t* decode_masks;
  int64_t mask_count;
  int32_t* active_tiles;
  int32_t group_size;
  int32_t capacity;
};

__device__ __forceinline__ void clear_qsa_masks(const QsaSelectParams& params) {
  static_assert(kSelectShards * kSelectThreads >=
                kRatio * (kLogicalBlocks + kBlocksPerTile));
  const int64_t index =
      (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x +
      threadIdx.x;
  if (index < params.mask_count) {
    params.decode_masks[index] = 0;
  }
}

struct QsaStoreParams {
  const Bf16* raw;
  Bf16* cache;
  const Bf16* gamma;
  const Bf16* rotary;
  const int32_t* slots;
  const int32_t* lengths;
  const int32_t* boundaries;
  const int32_t* positions;
  const int64_t* mrope_axes;
  int32_t* group_positions;
  int64_t axis_stride;
  int64_t position_stride;
  int64_t num_slots;
  int64_t raw_stride;
  int32_t tokens;
  int32_t requests;
  int32_t num_positions;
  float eps;
};

__device__ __forceinline__ float rounded_bf16(float value) {
  return __bfloat162float(__float2bfloat16_rn(value));
}

template <bool FinalizeOnly>
__global__ void store_qsa_keys(QsaStoreParams params) {
  const int32_t thread = threadIdx.x;
  const int32_t token =
      blockIdx.x * (kThreads / kGroupThreads) + thread / kGroupThreads;
  if (token >= params.tokens) {
    return;
  }
  const int32_t slot = params.slots[token];
  if (slot < 0 || slot >= params.num_slots) {
    return;
  }
  const int32_t lane = thread % kGroupThreads;
  const int32_t group = slot / kRatio;
  // A chunk can stop inside a four-token group. Retain its first position
  // alongside the raw keys until the next chunk completes it.
  if (params.group_positions && slot % kRatio == 0 && lane < 3) {
    params.group_positions[group * 3 + lane] =
        params.positions[lane * params.axis_stride +
                         token * params.position_stride];
  }
  Bf16* target =
      params.cache + static_cast<int64_t>(slot) * kDim + lane * kWidth;
  const Bf16* raw = params.raw + token * params.raw_stride + lane * kWidth;
  if (slot % kRatio != kRatio - 1) {
    if constexpr (!FinalizeOnly) {
#pragma unroll
      for (int32_t item = 0; item < kWidth; ++item) {
        target[item] = raw[item];
      }
    }
    return;
  }
  int32_t group_position = 0;
  int32_t height_position = 0;
  int32_t width_position = 0;
  if (params.mrope_axes) {
    // In the same launch the group-head warp may still be writing
    // group_positions. Read the input directly for complete groups.
    const int32_t first = token - (kRatio - 1);
    const bool in_chunk =
        first >= 0 && params.slots[first] == slot - (kRatio - 1);
    const int32_t* start =
        in_chunk ? params.positions + first * params.position_stride
                 : params.group_positions + group * 3;
    const int64_t stride = in_chunk ? params.axis_stride : 1;
    group_position = start[0];
    height_position = start[stride];
    width_position = start[2 * stride];
    if (height_position < 0 || height_position >= params.num_positions ||
        width_position < 0 || width_position >= params.num_positions) {
      return;
    }
  } else if (params.positions) {
    // Generated text advances by one even when images shift RoPE positions
    // relative to the logical KV length.
    group_position =
        params.positions[token * params.position_stride] - (kRatio - 1);
  } else if constexpr (FinalizeOnly) {
    int32_t begin = 0;
    int32_t end = params.requests;
    while (begin + 1 < end) {
      const int32_t middle = (begin + end) / 2;
      if (params.boundaries[middle] <= token) {
        begin = middle;
      } else {
        end = middle;
      }
    }
    group_position = params.lengths[begin] -
                     (params.boundaries[begin + 1] - token) - kRatio + 1;
  } else {
    group_position = params.lengths[token] - kRatio;
  }
  if (group_position < 0 || group_position >= params.num_positions) {
    return;
  }
  const uint32_t mask = 0xffffu
                        << ((thread % 32) / kGroupThreads * kGroupThreads);
  const Bf16* members[kRatio];
#pragma unroll
  for (int32_t offset = 1 - kRatio; offset <= 0; ++offset) {
    const bool in_chunk = !FinalizeOnly && token + offset >= 0 &&
                          params.slots[token + offset] == slot + offset;
    members[offset + kRatio - 1] =
        in_chunk ? raw + offset * params.raw_stride : target + offset * kDim;
  }
  float values[kWidth];
  float square_sum = 0.0f;
#pragma unroll
  for (int32_t item = 0; item < kWidth; ++item) {
    float sum = 0.0f;
#pragma unroll
    for (int32_t member = 0; member < kRatio; ++member) {
      sum += __bfloat162float(members[member][item]);
    }
    values[item] = rounded_bf16(sum / kRatio);
    square_sum += values[item] * values[item];
  }
#pragma unroll
  for (int32_t shift = kGroupThreads / 2; shift > 0; shift /= 2) {
    square_sum += __shfl_xor_sync(mask, square_sum, shift, kGroupThreads);
  }
  const float inverse = rsqrtf(square_sum / kDim + params.eps);
#pragma unroll
  for (int32_t item = 0; item < kWidth; ++item) {
    const int32_t column = lane * kWidth + item;
    const float gamma = 1.0f + __bfloat162float(params.gamma[column]);
    float value = rounded_bf16(values[item] * inverse * gamma);
    const float partner =
        __shfl_xor_sync(mask, value, (kRotary / 2) / kWidth, kGroupThreads);
    if (column < kRotary) {
      const int32_t frequency = column % (kRotary / 2);
      const int64_t axis = params.mrope_axes ? params.mrope_axes[frequency] : 0;
      const int32_t position =
          axis == 1 ? height_position
                    : (axis == 2 ? width_position : group_position);
      const Bf16* rotary =
          params.rotary + static_cast<int64_t>(position) * kRotary;
      const float cosine = __bfloat162float(rotary[frequency]);
      const float sine = __bfloat162float(rotary[kRotary / 2 + frequency]);
      value = rounded_bf16(value * cosine) +
              rounded_bf16((column < kRotary / 2 ? -partner : partner) * sine);
    }
    target[item] = __float2bfloat16_rn(value);
  }
}

__device__ __forceinline__ float score_group(const QsaParams& params,
                                             const Bf16* query,
                                             int32_t row,
                                             int32_t group,
                                             int32_t lane,
                                             bool active) {
  const int32_t position = active ? group * kRatio : 0;
  const int32_t page =
      params.table[row * params.table_width + position / params.page_size];
  const int32_t slot = position % params.page_size + kRatio - 1;
  const bool valid = active && page >= 0 && page < params.num_pages;
  const int64_t key_offset =
      valid ? (static_cast<int64_t>(page) * params.page_size + slot) * kDim : 0;
  const Bf16* key = params.cache + key_offset;
  float dots[kHeads] = {};
#pragma unroll
  for (int32_t item = 0; item < kWidth; ++item) {
    const int32_t column = lane * kWidth + item;
    const float value = __bfloat162float(key[column]);
#pragma unroll
    for (int32_t head = 0; head < kHeads; ++head) {
      dots[head] += value * __bfloat162float(query[head * kDim + column]);
    }
  }
  float score = 0.0f;
#pragma unroll
  for (int32_t head = 0; head < kHeads; ++head) {
#pragma unroll
    for (int32_t shift = kGroupThreads / 2; shift > 0; shift /= 2) {
      dots[head] +=
          __shfl_xor_sync(0xffffffffu, dots[head], shift, kGroupThreads);
    }
    score += fmaxf(dots[head], 0.0f);
  }
  return valid ? score : -INFINITY;
}

__device__ __forceinline__ float score_group_vec(
    const QsaSelectParams& params,
    const float q_reg[kHeads][kWidth],
    int32_t row,
    int32_t group,
    int32_t lane,
    bool active) {
  const int32_t position = active ? group * kRatio : 0;
  const int32_t page =
      params.table[row * params.table_stride + position / params.page_size];
  const int32_t slot = position % params.page_size + kRatio - 1;
  const bool valid = active && page >= 0 && page < params.num_pages;
  const int64_t key_offset =
      valid ? (static_cast<int64_t>(page) * params.page_size + slot) * kDim : 0;
  const Bf16* key = params.cache + key_offset + lane * kWidth;
  alignas(16) Bf16 key_buf[kWidth];
  *reinterpret_cast<uint4*>(key_buf) = *reinterpret_cast<const uint4*>(key);
  float k_val[kWidth];
#pragma unroll
  for (int32_t item = 0; item < kWidth; ++item) {
    k_val[item] = __bfloat162float(key_buf[item]);
  }
  float dots[kHeads] = {};
#pragma unroll
  for (int32_t head = 0; head < kHeads; ++head) {
    float acc = 0.0f;
#pragma unroll
    for (int32_t item = 0; item < kWidth; ++item) {
      acc = fmaf(k_val[item], q_reg[head][item], acc);
    }
    dots[head] = acc;
  }
  float score = 0.0f;
#pragma unroll
  for (int32_t head = 0; head < kHeads; ++head) {
#pragma unroll
    for (int32_t shift = kGroupThreads / 2; shift > 0; shift /= 2) {
      dots[head] +=
          __shfl_xor_sync(0xffffffffu, dots[head], shift, kGroupThreads);
    }
    score += fmaxf(dots[head], 0.0f);
  }
  return valid ? score : -INFINITY;
}

__global__ void paged_qsa_candidates(QsaParams params) {
  const int32_t row = blockIdx.y;
  const int32_t shard = blockIdx.x;
  const int32_t thread = threadIdx.x;
  const int32_t complete = min(
      params.complete[row], params.table_width * (params.page_size / kRatio));
  const int32_t per_shard = (complete + kShards - 1) / kShards;
  const int32_t first = shard * per_shard;
  const int32_t count = max(0, min(per_shard, complete - first));
  const int64_t output = (static_cast<int64_t>(row) * kShards + shard) * kTopK;
  __shared__ Bf16 query[kHeads * kDim];
  __shared__ float best_score[2 * kTopK];
  __shared__ int32_t best_group[2 * kTopK];
  __shared__ Sort::TempStorage sort_storage;
  for (int32_t column = thread; column < kHeads * kDim; column += kThreads) {
    query[column] = params.query[row * kHeads * kDim + column];
  }
  __syncthreads();
  const int32_t lane = thread % kGroupThreads;
  const int32_t local_group = thread / kGroupThreads;
  constexpr int32_t kGroupsPerBlock = kThreads / kGroupThreads;

  if (count <= kTopK) {
    for (int32_t local = thread + count; local < kTopK; local += kThreads) {
      params.scores[output + local] = -INFINITY;
      params.groups[output + local] = kInvalidGroup;
    }
    for (int32_t base = 0; base < count; base += kGroupsPerBlock) {
      const int32_t local = base + local_group;
      const int32_t group = first + local;
      const float score =
          score_group(params, query, row, group, lane, local < count);
      if (lane == 0 && local < count) {
        params.scores[output + local] = score;
        params.groups[output + local] =
            score == -INFINITY ? kInvalidGroup : group;
      }
    }
    return;
  }

  for (int32_t index = thread; index < kTopK; index += kThreads) {
    best_score[index] = -INFINITY;
    best_group[index] = kInvalidGroup;
  }
  for (int32_t tile = 0; tile < count; tile += kTopK) {
    for (int32_t base = 0; base < kTopK; base += kGroupsPerBlock) {
      const int32_t local = base + local_group;
      const int32_t group = first + tile + local;
      const bool active = tile + local < count;
      const float score = score_group(params, query, row, group, lane, active);
      if (lane == 0) {
        best_score[kTopK + local] = score;
        best_group[kTopK + local] = score == -INFINITY ? kInvalidGroup : group;
      }
    }
    __syncthreads();
    float local_scores[kItemsPerThread];
    int32_t local_groups[kItemsPerThread];
#pragma unroll
    for (int32_t item = 0; item < kItemsPerThread; ++item) {
      const int32_t index = thread * kItemsPerThread + item;
      local_scores[item] = best_score[index];
      local_groups[item] = best_group[index];
    }
    Sort(sort_storage).SortDescending(local_scores, local_groups);
#pragma unroll
    for (int32_t item = 0; item < kItemsPerThread; ++item) {
      const int32_t index = thread * kItemsPerThread + item;
      if (index < kTopK) {
        best_score[index] = local_scores[item];
        best_group[index] = local_groups[item];
      }
    }
    __syncthreads();
  }
  for (int32_t index = thread; index < kTopK; index += kThreads) {
    params.scores[output + index] = best_score[index];
    params.groups[output + index] = best_group[index];
  }
}

__device__ __forceinline__ uint32_t score_to_radix_key(float score) {
  if (!(score >= 0.0f)) {
    return 0u;
  }
  return (__float_as_uint(score) & 0x7fffffffu) + 1u;
}

__device__ __forceinline__ void find_radix_bucket_256(const uint32_t hist[256],
                                                      uint32_t warp_sums[8],
                                                      int32_t thread,
                                                      int32_t shift,
                                                      uint32_t& prefix,
                                                      uint32_t& mask,
                                                      int32_t& remaining,
                                                      int32_t& gt_total,
                                                      int32_t& done) {
  const int32_t target = remaining;
  const int32_t bin = 255 - thread;
  const int32_t lane = thread & 31;
  const int32_t warp = thread >> 5;
  const int32_t count = static_cast<int32_t>(hist[bin]);
  int32_t inclusive = count;
#pragma unroll
  for (int32_t offset = 1; offset < 32; offset <<= 1) {
    const int32_t neighbor = __shfl_up_sync(0xffffffffu, inclusive, offset);
    if (lane >= offset) {
      inclusive += neighbor;
    }
  }
  if (lane == 31) {
    warp_sums[warp] = static_cast<uint32_t>(inclusive);
  }
  __syncthreads();
  if (warp == 0) {
    int32_t warp_val = lane < 8 ? static_cast<int32_t>(warp_sums[lane]) : 0;
#pragma unroll
    for (int32_t offset = 1; offset < 8; offset <<= 1) {
      const int32_t neighbor = __shfl_up_sync(0xffffffffu, warp_val, offset);
      if (lane >= offset) {
        warp_val += neighbor;
      }
    }
    if (lane < 8) {
      warp_sums[lane] = static_cast<uint32_t>(warp_val);
    }
  }
  __syncthreads();
  const int32_t warp_base =
      warp > 0 ? static_cast<int32_t>(warp_sums[warp - 1]) : 0;
  const int32_t total_incl = warp_base + inclusive;
  const int32_t total_excl = total_incl - count;
  if (total_excl < target && total_incl >= target) {
    gt_total += total_excl;
    const int32_t new_remaining = target - total_excl;
    remaining = new_remaining;
    prefix |= (static_cast<uint32_t>(bin) << shift);
    mask |= (0xffu << shift);
    if (count == new_remaining) {
      done = 1;
    }
  }
  __syncthreads();
}

__global__ void paged_qsa_select_candidates(QsaSelectParams params) {
  clear_qsa_masks(params);
  const int32_t row = blockIdx.y;
  const int32_t shard = blockIdx.x;
  const int32_t thread = threadIdx.x;
  const int32_t complete = min(
      params.complete[row], params.table_width * (params.page_size / kRatio));
  if (complete <= 0) {
    return;
  }
  const int32_t lane = thread % kGroupThreads;
  const int32_t local_group = thread / kGroupThreads;
  constexpr int32_t kGroupsPerBlock = kSelectThreads / kGroupThreads;

  float q_reg[kHeads][kWidth];
  const Bf16* query_row =
      params.query + static_cast<int64_t>(row) * kHeads * kDim;
#pragma unroll
  for (int32_t head = 0; head < kHeads; ++head) {
    alignas(16) Bf16 q_buf[kWidth];
    *reinterpret_cast<uint4*>(q_buf) = *reinterpret_cast<const uint4*>(
        query_row + head * kDim + lane * kWidth);
#pragma unroll
    for (int32_t item = 0; item < kWidth; ++item) {
      q_reg[head][item] = __bfloat162float(q_buf[item]);
    }
  }

  const int32_t shards = static_cast<int32_t>(gridDim.x);
  const int32_t per_shard = (complete + shards - 1) / shards;
  const int32_t first = shard * per_shard;
  const int32_t count = max(0, min(per_shard, complete - first));

  if (complete <= kMaxCandidates) {
    const int64_t output =
        static_cast<int64_t>(row) * params.candidate_stride + first;
    for (int32_t base = 0; base < count; base += kGroupsPerBlock) {
      const int32_t local = base + local_group;
      const int32_t group = first + local;
      const float score =
          score_group_vec(params, q_reg, row, group, lane, local < count);
      if (lane == 0 && local < count) {
        params.scores[output + local] = score;
        if (params.groups != nullptr) {
          params.groups[output + local] =
              score == -INFINITY ? kInvalidGroup : group;
        }
      }
    }
    return;
  }

  const int64_t output =
      (static_cast<int64_t>(row) * kSelectShards + shard) * kTopK;
  if (count <= kTopK) {
    for (int32_t local = thread + count; local < kTopK;
         local += kSelectThreads) {
      params.scores[output + local] = -INFINITY;
      params.groups[output + local] = kInvalidGroup;
    }
    for (int32_t base = 0; base < count; base += kGroupsPerBlock) {
      const int32_t local = base + local_group;
      const int32_t group = first + local;
      const float score =
          score_group_vec(params, q_reg, row, group, lane, local < count);
      if (lane == 0 && local < count) {
        params.scores[output + local] = score;
        params.groups[output + local] =
            score == -INFINITY ? kInvalidGroup : group;
      }
    }
    return;
  }

  constexpr int32_t kItems = 2 * kTopK / kSelectThreads;
  using ShardSort = cub::BlockRadixSort<float, kSelectThreads, kItems, int32_t>;
  __shared__ typename ShardSort::TempStorage sort_storage;
  __shared__ float best_score[2 * kTopK];
  __shared__ int32_t best_group[2 * kTopK];
  for (int32_t index = thread; index < kTopK; index += kSelectThreads) {
    best_score[index] = -INFINITY;
    best_group[index] = kInvalidGroup;
  }
  for (int32_t tile = 0; tile < count; tile += kTopK) {
    for (int32_t base = 0; base < kTopK; base += kGroupsPerBlock) {
      const int32_t local = base + local_group;
      const int32_t group = first + tile + local;
      const float score = score_group_vec(
          params, q_reg, row, group, lane, tile + local < count);
      if (lane == 0) {
        best_score[kTopK + local] = score;
        best_group[kTopK + local] = score == -INFINITY ? kInvalidGroup : group;
      }
    }
    __syncthreads();
    float scores[kItems];
    int32_t groups[kItems];
#pragma unroll
    for (int32_t item = 0; item < kItems; ++item) {
      const int32_t index = thread * kItems + item;
      scores[item] = best_score[index];
      groups[item] = best_group[index];
    }
    ShardSort(sort_storage).SortDescending(scores, groups);
#pragma unroll
    for (int32_t item = 0; item < kItems; ++item) {
      const int32_t index = thread * kItems + item;
      if (index < kTopK) {
        best_score[index] = scores[item];
        best_group[index] = groups[item];
      }
    }
    __syncthreads();
  }
  for (int32_t index = thread; index < kTopK; index += kSelectThreads) {
    params.scores[output + index] = best_score[index];
    params.groups[output + index] = best_group[index];
  }
}

__device__ __forceinline__ void load_qsa_key(const QsaSelectParams& params,
                                             int32_t page,
                                             int32_t slot,
                                             int32_t lane,
                                             float* values) {
  const int64_t offset =
      (static_cast<int64_t>(page) * params.page_size + slot) * kDim +
      lane * kWidth;
  alignas(16) Bf16 packed[kWidth];
  *reinterpret_cast<uint4*>(packed) =
      *reinterpret_cast<const uint4*>(params.cache + offset);
#pragma unroll
  for (int32_t item = 0; item < kWidth; ++item) {
    values[item] = __bfloat162float(packed[item]);
  }
}

__device__ __forceinline__ float grouped_qsa_score(const Bf16* query,
                                                   const float* key,
                                                   int32_t lane) {
  float dots[kHeads];
#pragma unroll
  for (int32_t head = 0; head < kHeads; ++head) {
    alignas(16) Bf16 packed[kWidth];
    *reinterpret_cast<uint4*>(packed) =
        *reinterpret_cast<const uint4*>(query + head * kDim + lane * kWidth);
    float dot = 0.0f;
#pragma unroll
    for (int32_t item = 0; item < kWidth; ++item) {
      dot = fmaf(key[item], __bfloat162float(packed[item]), dot);
    }
    dots[head] = dot;
  }
  const uint32_t group_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
  float score = 0.0f;
#pragma unroll
  for (int32_t head = 0; head < kHeads; ++head) {
#pragma unroll
    for (int32_t shift = kGroupThreads / 2; shift > 0; shift >>= 1) {
      dots[head] +=
          __shfl_xor_sync(group_mask, dots[head], shift, kGroupThreads);
    }
    score += fmaxf(dots[head], 0.0f);
  }
  return score;
}

template <bool kSharedTable, bool kCheckTail>
__global__ void __launch_bounds__(kSelectThreads)
    paged_qsa_select_candidates_m4(QsaSelectParams params, int32_t rows) {
  clear_qsa_masks(params);
  constexpr int32_t kRows = 4;
  constexpr int32_t kQueryVectors = kHeads * kDim / kWidth;
  static_assert(kRows * kQueryVectors == kSelectThreads);
  const int32_t row_base = static_cast<int32_t>(blockIdx.y) * kRows;
  const int32_t thread = threadIdx.x;
  const int32_t max_groups = params.table_width * (params.page_size / kRatio);
  int32_t counts[kRows];
  int32_t max_count = 0;
#pragma unroll
  for (int32_t offset = 0; offset < kRows; ++offset) {
    counts[offset] = kCheckTail && row_base + offset >= rows
                         ? 0
                         : min(params.complete[row_base + offset], max_groups);
    max_count = max(max_count, counts[offset]);
  }
  const int32_t per_shard = (max_count + kSelectShards - 1) / kSelectShards;
  const int32_t first = static_cast<int32_t>(blockIdx.x) * per_shard;
  const int32_t count = min(per_shard, max_count - first);
  if (count <= 0) {
    return;
  }
  __shared__ uint4 queries[kRows * kQueryVectors];
  if (!kCheckTail || row_base + thread / kQueryVectors < rows) {
    queries[thread] = reinterpret_cast<const uint4*>(
        params.query)[static_cast<int64_t>(row_base) * kQueryVectors + thread];
  }
  __syncthreads();

  const int32_t lane = thread % kGroupThreads;
  const int32_t groups_per_page = params.page_size / kRatio;
  for (int32_t local = thread / kGroupThreads; local < count;
       local += kSelectThreads / kGroupThreads) {
    const int32_t group = first + local;
    const int32_t page_index = group / groups_per_page;
    const int32_t slot = (group % groups_per_page) * kRatio + kRatio - 1;
    int32_t cached_page = -1;
    float key[kWidth];
    if constexpr (kSharedTable) {
      cached_page = params.table[page_index];
      if (cached_page >= 0 && cached_page < params.num_pages) {
        load_qsa_key(params, cached_page, slot, lane, key);
      }
    }
#pragma unroll
    for (int32_t offset = 0; offset < kRows; ++offset) {
      if (group >= counts[offset]) {
        continue;
      }
      const int32_t row = row_base + offset;
      const int32_t page =
          kSharedTable
              ? cached_page
              : params.table[static_cast<int64_t>(row) * params.table_stride +
                             page_index];
      const bool valid = page >= 0 && page < params.num_pages;
      float score = -INFINITY;
      if (valid) {
        if (!kSharedTable && page != cached_page) {
          load_qsa_key(params, page, slot, lane, key);
          cached_page = page;
        }
        score = grouped_qsa_score(
            reinterpret_cast<const Bf16*>(queries + offset * kQueryVectors),
            key,
            lane);
      }
      if (lane == 0) {
        const int64_t index =
            static_cast<int64_t>(row) * params.candidate_stride + group;
        params.scores[index] = score;
      }
    }
  }
}

template <bool kSharedTable>
void launch_grouped_qsa(const QsaSelectParams& params,
                        int32_t rows,
                        musaStream_t stream) {
  const dim3 grid(kSelectShards, static_cast<uint32_t>((rows + 3) / 4));
  if (rows % 4 == 0) {
    paged_qsa_select_candidates_m4<kSharedTable, false>
        <<<grid, kSelectThreads, 0, stream>>>(params, rows);
  } else {
    paged_qsa_select_candidates_m4<kSharedTable, true>
        <<<grid, kSelectThreads, 0, stream>>>(params, rows);
  }
}

__device__ __forceinline__ uint2 compare_qsa_lane(uint2 item,
                                                  int32_t index,
                                                  int32_t width,
                                                  int32_t stride) {
  const uint2 other = make_uint2(__shfl_xor_sync(0xffffffffu, item.x, stride),
                                 __shfl_xor_sync(0xffffffffu, item.y, stride));
  const bool left_le_right =
      (index & stride) == 0 ? item.x <= other.x : other.x <= item.x;
  return left_le_right == ((index & width) == 0) ? other : item;
}

__device__ __forceinline__ void sort_qsa_topk_descending(uint2* selected) {
  static_assert(kTopK == 2 * kSelectThreads);
  const int32_t thread = threadIdx.x;
  const int32_t upper = thread + kSelectThreads;
  uint2 low_item = selected[thread];
  uint2 high_item = selected[upper];
#pragma unroll
  for (int32_t width = 2; width <= kTopK; width *= 2) {
    if (width > 32) {
      selected[thread] = low_item;
      selected[upper] = high_item;
      __syncthreads();
#pragma unroll
      for (int32_t stride = width / 2; stride >= 32; stride /= 2) {
        const int32_t left = 2 * thread - (thread & (stride - 1));
        const int32_t right = left + stride;
        const uint2 first = selected[left];
        const uint2 second = selected[right];
        if ((first.x <= second.x) == ((left & width) == 0)) {
          selected[left] = second;
          selected[right] = first;
        }
        __syncthreads();
      }
      low_item = selected[thread];
      high_item = selected[upper];
    }
#pragma unroll
    for (int32_t stride = min(16, width / 2); stride > 0; stride /= 2) {
      low_item = compare_qsa_lane(low_item, thread, width, stride);
      high_item = compare_qsa_lane(high_item, upper, width, stride);
    }
  }
  selected[thread] = low_item;
  selected[upper] = high_item;
}

__device__ __forceinline__ void map_decode_blocks(const QsaSelectParams& params,
                                                  uint2* selected) {
  constexpr int32_t kFirstLong = (kLogicalBlocks - kRatio + 1) * kRatio;
  const int32_t row = blockIdx.x;
  const int32_t thread = threadIdx.x;
  const int32_t group = row / params.group_size;
  const int32_t query = row % params.group_size;
  const int32_t last = row - query + params.group_size - 1;
  const int32_t length = max(0, params.lengths[row]);
  const int32_t end = max(0, params.lengths[last]);
  const int32_t ranked = min(params.group_size, max(0, end - kFirstLong + 1));
  const int32_t prefix = params.group_size - ranked;
  const int32_t full = prefix > 0 ? (end - ranked) / kRatio : 0;
  const int32_t aligned = prefix > 0 ? (full + kRatio + kBlocksPerTile - 1) /
                                           kBlocksPerTile * kBlocksPerTile
                                     : 0;
  const int32_t tail = aligned + ranked * kTopK;
  const int64_t base = static_cast<int64_t>(group) * params.capacity;
  int32_t* blocks = params.slots + base;
  int32_t* masks = params.decode_masks + base;
  const int32_t* table = params.table + last * params.table_stride;
  auto physical = [&](int32_t position) {
    const int32_t column = position / params.page_size;
    const int32_t page = column < params.table_width ? table[column] : -1;
    return page >= 0 && page < params.num_pages
               ? page * params.page_size + position % params.page_size
               : -1;
  };
  if (query == 0) {
    if (thread == 0) {
      params.active_tiles[group] = tail / kBlocksPerTile + (ranked > 0);
    }
    for (int32_t index = thread + kRatio; index < aligned;
         index += kSelectThreads) {
      blocks[index] = index - kRatio < full
                          ? physical((index - kRatio + 1) * kRatio - 1)
                          : -1;
    }
  }
  const int32_t member = 1 << query;
  if (query < prefix) {
    for (int32_t index = thread; index < kTopK; index += kSelectThreads) {
      const int32_t logical = selected[index].y;
      if (logical >= 0 && logical < full) {
        atomicOr(masks + kRatio + logical, member);
      }
    }
  } else {
    sort_qsa_topk_descending(selected);
    for (int32_t index = thread; index < kTopK; index += kSelectThreads) {
      const int32_t logical = selected[index].y;
      const int32_t position = aligned + (query - prefix) * kTopK + index;
      blocks[position] = logical >= 0 && logical < length / kRatio
                             ? physical((logical + 1) * kRatio - 1)
                             : -1;
      masks[position] = member;
    }
  }
  if (query == 0 && thread < kRatio && prefix > 0) {
    const int32_t offset = (end - ranked - thread) & (kRatio - 1);
    const bool valid = thread != 0 && offset < prefix && end - ranked > offset;
    blocks[thread] = valid ? physical(end - ranked - offset - 1) : -1;
    masks[thread] = valid ? 1 << (prefix - 1 - offset) : 0;
  }
  if (query == 0 && ranked > 0 && thread < kBlocksPerTile) {
    const int32_t position = end - params.group_size + thread;
    const bool valid = thread >= prefix && thread < params.group_size &&
                       (position + 1) % kRatio != 0;
    blocks[tail + thread] = valid ? physical(position) : -1;
    masks[tail + thread] = valid ? 1 << thread : 0;
  }
}

__global__ void reduce_and_map_qsa_slots(QsaSelectParams params) {
  const int32_t row = blockIdx.x;
  const int32_t thread = threadIdx.x;
  const int32_t complete = min(
      params.complete[row], params.table_width * (params.page_size / kRatio));
  const int32_t length = params.lengths[row];
  __shared__ uint2 selected[kTopK];
  __shared__ uint32_t hist[256];
  __shared__ uint32_t warp_sums[8];
  __shared__ uint32_t prefix;
  __shared__ uint32_t mask;
  __shared__ int32_t remaining;
  __shared__ int32_t gt_total;
  __shared__ int32_t done;

  const float* row_scores =
      params.scores + static_cast<int64_t>(row) * params.candidate_stride;
  const auto group_at = [&](int32_t index) {
    return params.groups == nullptr
               ? index
               : params.groups[static_cast<int64_t>(row) *
                                   params.candidate_stride +
                               index];
  };
  if (complete < kTopK) {
    for (int32_t index = thread; index < kTopK; index += kSelectThreads) {
      selected[index] = index < complete
                            ? make_uint2(score_to_radix_key(row_scores[index]),
                                         group_at(index))
                            : make_uint2(0u, kInvalidGroup);
    }
    __syncthreads();
  } else {
    __shared__ uint16_t s_keys[kMaxCandidates];
    const int32_t total = min(complete, kMaxCandidates);
    if (thread == 0) {
      prefix = 0u;
      mask = 0u;
      remaining = kTopK;
      gt_total = 0;
      done = 0;
    }
    hist[thread] = 0u;
    __syncthreads();

    for (int32_t idx = thread; idx < total; idx += kSelectThreads) {
      const uint16_t k16 =
          static_cast<uint16_t>(score_to_radix_key(row_scores[idx]) >> 16);
      s_keys[idx] = k16;
      atomicAdd(&hist[k16 >> 8], 1u);
    }
    __syncthreads();
    find_radix_bucket_256(
        hist, warp_sums, thread, 24, prefix, mask, remaining, gt_total, done);

    hist[thread] = 0u;
    __syncthreads();
    const uint32_t cur_hi = prefix >> 16;
    const uint32_t cur_m16 = mask >> 16;
    for (int32_t idx = thread; idx < total; idx += kSelectThreads) {
      const uint32_t k16 = s_keys[idx];
      if ((k16 & cur_m16) == cur_hi) {
        atomicAdd(&hist[k16 & 0xffu], 1u);
      }
    }
    __syncthreads();
    find_radix_bucket_256(
        hist, warp_sums, thread, 16, prefix, mask, remaining, gt_total, done);

    const uint32_t hi16_prefix = prefix >> 16;
    const uint32_t hi16_mask = mask >> 16;
    for (int32_t shift = 8; shift >= 0; shift -= 8) {
      if (done && remaining == 1) {
        break;
      }
      hist[thread] = 0u;
      __syncthreads();
      const uint32_t cur_prefix = prefix;
      const uint32_t cur_mask = mask;
      for (int32_t idx = thread; idx < total; idx += kSelectThreads) {
        if ((static_cast<uint32_t>(s_keys[idx]) & hi16_mask) == hi16_prefix) {
          const uint32_t key = score_to_radix_key(row_scores[idx]);
          if ((key & cur_mask) == cur_prefix) {
            atomicAdd(&hist[(key >> shift) & 0xffu], 1u);
          }
        }
      }
      __syncthreads();
      find_radix_bucket_256(hist,
                            warp_sums,
                            thread,
                            shift,
                            prefix,
                            mask,
                            remaining,
                            gt_total,
                            done);
    }

    const uint32_t threshold = prefix;
    const uint32_t threshold_mask = mask;
    const uint32_t thresh_hi16 = threshold >> 16;
    const int32_t gt_base = gt_total;
    const int32_t eq_need = remaining;
    using RankScan = cub::BlockScan<uint32_t, kSelectThreads>;
    __shared__ typename RankScan::TempStorage scan_storage;
    constexpr uint32_t kEqualUnit = 1u << 16;
    static_assert(kMaxCandidates < kEqualUnit);
    constexpr int32_t kItems = 4;
    uint32_t preceding = 0;
    for (int32_t base = 0; base < total; base += kItems * kSelectThreads) {
      const int32_t start = base + thread * kItems;
      uint32_t keys[kItems];
      uint32_t counts[kItems];
#pragma unroll
      for (int32_t item = 0; item < kItems; ++item) {
        const int32_t idx = start + item;
        const bool candidate = idx < total && s_keys[idx] >= thresh_hi16;
        const uint32_t key =
            candidate ? score_to_radix_key(row_scores[idx]) : 0u;
        keys[item] = key;
        const uint32_t masked = key & threshold_mask;
        counts[item] = !candidate || masked < threshold
                           ? 0u
                           : (masked == threshold ? kEqualUnit : 1u);
      }
      uint32_t ranks[kItems];
      uint32_t block_total;
      RankScan(scan_storage).ExclusiveSum(counts, ranks, block_total);
#pragma unroll
      for (int32_t item = 0; item < kItems; ++item) {
        const uint32_t rank = ranks[item] + preceding;
        const int32_t idx = start + item;
        if (counts[item] == 1u) {
          selected[rank % kEqualUnit] = make_uint2(keys[item], group_at(idx));
        } else if (counts[item] == kEqualUnit && rank / kEqualUnit < eq_need) {
          selected[gt_base + rank / kEqualUnit] =
              make_uint2(keys[item], group_at(idx));
        }
      }
      preceding += block_total;
      __syncthreads();
    }
  }

  if (params.group_size > 0) {
    map_decode_blocks(params, selected);
    return;
  }
  sort_qsa_topk_descending(selected);
  int32_t* out_slots = params.slots + static_cast<int64_t>(row) * kOutWidth;
  const int32_t* row_table = params.table + row * params.table_stride;
  for (int32_t g_idx = thread; g_idx < kTopK; g_idx += kSelectThreads) {
    const int32_t group = selected[g_idx].y;
    int32_t base_phys = -1;
    if (group >= 0 && group < complete) {
      const int32_t logical = group * kRatio;
      const int32_t page_idx = logical / params.page_size;
      if (page_idx < params.table_width) {
        const int32_t page = row_table[page_idx];
        if (page >= 0 && page < params.num_pages) {
          base_phys = page * params.page_size + (logical % params.page_size);
        }
      }
    }
    const int32_t col = g_idx * kRatio;
    if (base_phys >= 0) {
#pragma unroll
      for (int32_t sub = 0; sub < kRatio; ++sub) {
        out_slots[col + sub] = base_phys + sub;
      }
    } else {
#pragma unroll
      for (int32_t sub = 0; sub < kRatio; ++sub) {
        out_slots[col + sub] = -1;
      }
    }
  }
  if (thread < kRatio - 1) {
    const int32_t tail = complete * kRatio + thread;
    int32_t phys = -1;
    if (tail >= 0 && tail < length) {
      const int32_t page_idx = tail / params.page_size;
      if (page_idx < params.table_width) {
        const int32_t page = row_table[page_idx];
        if (page >= 0 && page < params.num_pages) {
          phys = page * params.page_size + (tail % params.page_size);
        }
      }
    }
    out_slots[kTopK * kRatio + thread] = phys;
  }
}

__global__ void __launch_bounds__(kThreads)
    qwen4_qsa_prepare_graph_rows_kernel(const int32_t* kv_seq_lens,
                                        const int32_t* block_table,
                                        int32_t* out_lengths,
                                        int32_t* out_block_table,
                                        int32_t* __restrict__ out_complete,
                                        int32_t width,
                                        int32_t num_blocks,
                                        int32_t ratio,
                                        int32_t page_size) {
  const int32_t req = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t kv_len = kv_seq_lens[req];
  for (int32_t offset = tid; offset < width; offset += kThreads) {
    const int32_t len = kv_len + (offset - width + 1);
    const int32_t row = req * width + offset;
    out_lengths[row] = len;
    out_complete[row] = len / ratio;
  }
  int32_t active_blocks = (kv_len + page_size - 1) / page_size;
  if (active_blocks > num_blocks) {
    active_blocks = num_blocks;
  }
  if (active_blocks < 0) {
    active_blocks = 0;
  }
  const int32_t* src_row = block_table + static_cast<int64_t>(req) * num_blocks;
  int32_t* dst_base =
      out_block_table + static_cast<int64_t>(req * width) * num_blocks;
  for (int32_t col = tid; col < active_blocks; col += kThreads) {
    const int32_t blk = src_row[col];
    for (int32_t w = 0; w < width; ++w) {
      dst_base[static_cast<int64_t>(w) * num_blocks + col] = blk;
    }
  }
}

}  // namespace

void qwen4_store_qsa_keys(torch::Tensor& cache,
                          const torch::Tensor& raw,
                          const torch::Tensor& slots,
                          const torch::Tensor& lengths,
                          const torch::Tensor& boundaries,
                          const torch::Tensor& gamma,
                          const torch::Tensor& rotary,
                          double eps,
                          bool finalize_only,
                          const std::optional<torch::Tensor>& positions,
                          const std::optional<torch::Tensor>& mrope_axes,
                          const std::optional<torch::Tensor>& group_positions) {
  const bool mrope = positions && positions->dim() == 2;
  CHECK(mrope == mrope_axes.has_value() && mrope == group_positions.has_value())
      << "QSA mRoPE requires positions, axes and group state together";
  if (positions) {
    CHECK(positions->device() == raw.device() &&
          positions->scalar_type() == torch::kInt32 &&
          (positions->dim() == 1 || mrope) &&
          positions->size(-1) == raw.size(0))
        << "QSA positions must be int32 [tokens] or [3, tokens]";
  }
  if (mrope) {
    CHECK(positions->size(0) == 3 && mrope_axes->device() == raw.device() &&
          mrope_axes->scalar_type() == torch::kInt64 &&
          mrope_axes->is_contiguous() && mrope_axes->numel() == kRotary / 2)
        << "Invalid QSA mRoPE axes";
    CHECK(group_positions->device() == raw.device() &&
          group_positions->scalar_type() == torch::kInt32 &&
          group_positions->is_contiguous() && group_positions->dim() == 2 &&
          group_positions->size(0) == cache.numel() / (kDim * kRatio) &&
          group_positions->size(1) == 3)
        << "Invalid QSA group position cache";
  }
  CHECK(cache.dim() == 4 && cache.size(1) % kRatio == 0 && cache.size(2) == 1 &&
        cache.size(3) == kDim);
  CHECK(raw.dim() == 2 && raw.size(1) == kDim && raw.stride(1) == 1);
  CHECK(slots.dim() == 1 && slots.size(0) == raw.size(0));
  CHECK(lengths.dim() == 1 && boundaries.dim() == 1 &&
        boundaries.size(0) == lengths.size(0) + 1 &&
        (positions || finalize_only || lengths.size(0) == raw.size(0)));
  CHECK(gamma.numel() == kDim && rotary.dim() == 2 && rotary.size(0) > 0 &&
        rotary.size(1) == kRotary);
  for (const auto& tensor : {cache, raw, gamma, rotary}) {
    CHECK(tensor.scalar_type() == torch::kBFloat16);
  }
  for (const auto& tensor : {slots, lengths, boundaries}) {
    CHECK(tensor.scalar_type() == torch::kInt32);
  }
  for (const auto& tensor :
       {cache, slots, lengths, boundaries, gamma, rotary}) {
    CHECK(tensor.is_contiguous() && tensor.device() == raw.device());
  }
  const c10::cuda::CUDAGuard guard(raw.device());
  const int32_t tokens = static_cast<int32_t>(raw.size(0));
  if (tokens == 0) {
    return;
  }
  const QsaStoreParams params{
      reinterpret_cast<const Bf16*>(raw.data_ptr<torch::BFloat16>()),
      reinterpret_cast<Bf16*>(cache.data_ptr<torch::BFloat16>()),
      reinterpret_cast<const Bf16*>(gamma.data_ptr<torch::BFloat16>()),
      reinterpret_cast<const Bf16*>(rotary.data_ptr<torch::BFloat16>()),
      slots.data_ptr<int32_t>(),
      lengths.data_ptr<int32_t>(),
      boundaries.data_ptr<int32_t>(),
      positions ? positions->data_ptr<int32_t>() : nullptr,
      mrope ? mrope_axes->data_ptr<int64_t>() : nullptr,
      mrope ? group_positions->data_ptr<int32_t>() : nullptr,
      mrope ? positions->stride(0) : 0,
      positions ? positions->stride(-1) : 0,
      cache.numel() / kDim,
      raw.stride(0),
      tokens,
      static_cast<int32_t>(lengths.size(0)),
      static_cast<int32_t>(rotary.size(0)),
      static_cast<float>(eps)};
  constexpr int32_t kTokensPerBlock = kThreads / kGroupThreads;
  const int32_t blocks = (tokens + kTokensPerBlock - 1) / kTokensPerBlock;
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (finalize_only) {
    store_qsa_keys<true><<<blocks, kThreads, 0, stream>>>(params);
  } else {
    store_qsa_keys<false><<<blocks, kThreads, 0, stream>>>(params);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<torch::Tensor, torch::Tensor> qwen4_qsa_candidates(
    const torch::Tensor& query,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    const torch::Tensor& complete) {
  const int64_t rows = query.size(0);
  CHECK(query.dim() == 3 && query.size(1) == kHeads && query.size(2) == kDim &&
        rows > 0);
  CHECK(cache.dim() == 4 && cache.size(0) > 0 && cache.size(1) > 0 &&
        cache.size(1) % kRatio == 0 && cache.size(2) == 1 &&
        cache.size(3) == kDim);
  CHECK(block_table.dim() == 2 && block_table.size(0) == rows &&
        block_table.size(1) > 0 && block_table.scalar_type() == torch::kInt32);
  CHECK(complete.dim() == 1 && complete.size(0) == rows &&
        complete.scalar_type() == torch::kInt32);
  for (const auto& tensor : {query, cache}) {
    CHECK(tensor.scalar_type() == torch::kBFloat16);
  }
  for (const auto& tensor : {query, cache, block_table, complete}) {
    CHECK(tensor.is_contiguous() && tensor.device() == query.device());
  }
  const c10::cuda::CUDAGuard guard(query.device());
  auto scores = torch::empty({rows, kShards * kTopK},
                             query.options().dtype(torch::kFloat));
  auto groups =
      torch::empty({rows, kShards * kTopK}, query.options().dtype(torch::kInt));
  const auto bf16_ptr = [](const torch::Tensor& tensor) {
    return reinterpret_cast<const Bf16*>(tensor.data_ptr<torch::BFloat16>());
  };
  const QsaParams params{bf16_ptr(query),
                         bf16_ptr(cache),
                         block_table.data_ptr<int32_t>(),
                         complete.data_ptr<int32_t>(),
                         scores.data_ptr<float>(),
                         groups.data_ptr<int32_t>(),
                         static_cast<int32_t>(cache.size(1)),
                         static_cast<int32_t>(block_table.size(1)),
                         static_cast<int32_t>(cache.size(0))};
  const dim3 grid(kShards, static_cast<uint32_t>(rows));
  paged_qsa_candidates<<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {scores, groups};
}

namespace {
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> select_qsa(
    const torch::Tensor& query,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    const torch::Tensor& lengths,
    const torch::Tensor& complete,
    int64_t width) {
  const int64_t rows = query.size(0);
  CHECK(query.dim() == 3 && query.size(1) == kHeads && query.size(2) == kDim &&
        rows > 0);
  CHECK(cache.dim() == 4 && cache.size(0) > 0 && cache.size(1) > 0 &&
        cache.size(1) % kRatio == 0 && cache.size(2) == 1 &&
        cache.size(3) == kDim);
  CHECK(block_table.dim() == 2 && block_table.size(0) == rows &&
        block_table.size(1) > 0 && block_table.scalar_type() == torch::kInt32);
  CHECK(lengths.dim() == 1 && lengths.size(0) == rows &&
        lengths.scalar_type() == torch::kInt32);
  CHECK(complete.dim() == 1 && complete.size(0) == rows &&
        complete.scalar_type() == torch::kInt32);
  for (const auto& tensor : {query, cache}) {
    CHECK(tensor.scalar_type() == torch::kBFloat16);
  }
  CHECK(block_table.device() == query.device() && block_table.stride(1) == 1);
  for (const auto& tensor : {query, cache, lengths, complete}) {
    CHECK(tensor.is_contiguous() && tensor.device() == query.device());
  }
  const c10::cuda::CUDAGuard guard(query.device());
  const int64_t max_groups = block_table.size(1) * (cache.size(1) / kRatio);
  const int32_t candidate_stride =
      static_cast<int32_t>(std::min<int64_t>(max_groups, kMaxCandidates));
  auto scores = torch::empty({rows, candidate_stride},
                             query.options().dtype(torch::kFloat));
  const bool direct = max_groups <= kMaxCandidates;
  torch::Tensor groups;
  if (!direct) {
    groups = torch::empty({rows, candidate_stride},
                          query.options().dtype(torch::kInt));
  }
  const int64_t capacity =
      width > 0 ? kLogicalBlocks + (width - 1) * kTopK + kBlocksPerTile
                : kOutWidth;
  const auto options = query.options().dtype(torch::kInt);
  auto slots =
      torch::empty({width > 0 ? rows / width : rows, capacity}, options);
  torch::Tensor masks;
  torch::Tensor tiles;
  if (width > 0) {
    masks = torch::empty_like(slots);
    tiles = torch::empty({rows / width}, options);
  }
  const auto bf16_ptr = [](const torch::Tensor& tensor) {
    return reinterpret_cast<const Bf16*>(tensor.data_ptr<torch::BFloat16>());
  };
  const QsaSelectParams params{bf16_ptr(query),
                               bf16_ptr(cache),
                               block_table.data_ptr<int32_t>(),
                               lengths.data_ptr<int32_t>(),
                               complete.data_ptr<int32_t>(),
                               scores.data_ptr<float>(),
                               direct ? nullptr : groups.data_ptr<int32_t>(),
                               slots.data_ptr<int32_t>(),
                               static_cast<int32_t>(cache.size(1)),
                               static_cast<int32_t>(block_table.size(1)),
                               static_cast<int32_t>(cache.size(0)),
                               candidate_stride,
                               block_table.stride(0),
                               width > 0 ? masks.data_ptr<int32_t>() : nullptr,
                               width > 0 ? masks.numel() : 0,
                               width > 0 ? tiles.data_ptr<int32_t>() : nullptr,
                               static_cast<int32_t>(width),
                               static_cast<int32_t>(capacity)};
  const auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int64_t kMinGroupedRows = 32;
  if (rows >= kMinGroupedRows && direct) {
    if (params.table_stride == 0) {
      launch_grouped_qsa<true>(params, static_cast<int32_t>(rows), stream);
    } else {
      launch_grouped_qsa<false>(params, static_cast<int32_t>(rows), stream);
    }
  } else {
    const uint32_t shards =
        direct && rows <= 4 ? (rows <= 2 ? 128 : 64) : kSelectShards;
    const dim3 grid(shards, static_cast<uint32_t>(rows));
    paged_qsa_select_candidates<<<grid, kSelectThreads, 0, stream>>>(params);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  reduce_and_map_qsa_slots<<<static_cast<uint32_t>(rows),
                             kSelectThreads,
                             0,
                             stream>>>(params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {slots, masks, tiles};
}
}  // namespace

torch::Tensor qwen4_qsa_select_slots(const torch::Tensor& query,
                                     const torch::Tensor& cache,
                                     const torch::Tensor& block_table,
                                     const torch::Tensor& lengths,
                                     const torch::Tensor& complete) {
  return std::get<0>(
      select_qsa(query, cache, block_table, lengths, complete, 0));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qwen4_qsa_select_decode(
    const torch::Tensor& query,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    const torch::Tensor& lengths,
    const torch::Tensor& complete,
    int64_t group_size) {
  CHECK(group_size >= 1 && group_size <= kRatio &&
        query.size(0) % group_size == 0);
  return select_qsa(query, cache, block_table, lengths, complete, group_size);
}

namespace {

constexpr int32_t kAttnWarpSize = 32;
constexpr int32_t kAttnHeadDim = 256;
constexpr int32_t kAttnVecWidth = 8;  // 8 BF16 per uint4 (32 lanes * 8 = 256)
constexpr int32_t kAttnTileK = 4;
constexpr int32_t kAttnMaxSplits = 128;
constexpr float kAttnLog2E = 1.44269504088896340736f;

__device__ __forceinline__ void qsa_unpack_bf16x8(const uint4& raw,
                                                  float* out) {
  out[0] = __uint_as_float(raw.x << 16);
  out[1] = __uint_as_float(raw.x & 0xffff0000u);
  out[2] = __uint_as_float(raw.y << 16);
  out[3] = __uint_as_float(raw.y & 0xffff0000u);
  out[4] = __uint_as_float(raw.z << 16);
  out[5] = __uint_as_float(raw.z & 0xffff0000u);
  out[6] = __uint_as_float(raw.w << 16);
  out[7] = __uint_as_float(raw.w & 0xffff0000u);
}

__device__ __forceinline__ float qsa_dot_bf16x8(const float* q,
                                                const uint4& raw) {
  float s0 = q[0] * __uint_as_float(raw.x << 16);
  float s1 = q[1] * __uint_as_float(raw.x & 0xffff0000u);
  s0 = fmaf(q[2], __uint_as_float(raw.y << 16), s0);
  s1 = fmaf(q[3], __uint_as_float(raw.y & 0xffff0000u), s1);
  s0 = fmaf(q[4], __uint_as_float(raw.z << 16), s0);
  s1 = fmaf(q[5], __uint_as_float(raw.z & 0xffff0000u), s1);
  s0 = fmaf(q[6], __uint_as_float(raw.w << 16), s0);
  s1 = fmaf(q[7], __uint_as_float(raw.w & 0xffff0000u), s1);
  return s0 + s1;
}

__device__ __forceinline__ void qsa_axpy_bf16x8(float prob,
                                                const uint4& raw,
                                                float* acc) {
  acc[0] = fmaf(prob, __uint_as_float(raw.x << 16), acc[0]);
  acc[1] = fmaf(prob, __uint_as_float(raw.x & 0xffff0000u), acc[1]);
  acc[2] = fmaf(prob, __uint_as_float(raw.y << 16), acc[2]);
  acc[3] = fmaf(prob, __uint_as_float(raw.y & 0xffff0000u), acc[3]);
  acc[4] = fmaf(prob, __uint_as_float(raw.z << 16), acc[4]);
  acc[5] = fmaf(prob, __uint_as_float(raw.z & 0xffff0000u), acc[5]);
  acc[6] = fmaf(prob, __uint_as_float(raw.w << 16), acc[6]);
  acc[7] = fmaf(prob, __uint_as_float(raw.w & 0xffff0000u), acc[7]);
}

__device__ __forceinline__ uint32_t qsa_pack_bf16x2(float a, float b) {
  const Bf16 ba = __float2bfloat16_rn(a);
  const Bf16 bb = __float2bfloat16_rn(b);
  const uint16_t ua = *reinterpret_cast<const uint16_t*>(&ba);
  const uint16_t ub = *reinterpret_cast<const uint16_t*>(&bb);
  return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}

__device__ __forceinline__ uint4 qsa_pack_bf16x8(const float* in) {
  return make_uint4(qsa_pack_bf16x2(in[0], in[1]),
                    qsa_pack_bf16x2(in[2], in[3]),
                    qsa_pack_bf16x2(in[4], in[5]),
                    qsa_pack_bf16x2(in[6], in[7]));
}

// Cooperative-SMEM double-buffered GQA sparse attention kernel (BK=4, 8KB
// SMEM).
// - kFixedRepeat == 4 (TP4): 4 warps/CTA, each warp prefetches 1 K + 1 V token.
// - kFixedRepeat == 8 (TP1/TP2): 8 warps/CTA, warps 0..3 prefetch K and warps
//   4..7 prefetch V for the 4-token tile, cutting SMEM to 8KB and regs <= 64
//   for 2x higher MP occupancy on MTT S5000.
// - kFixedRepeat == 0: generic fallback for arbitrary repeat in [1, 16].
template <bool kSplit, bool kHasGate, int32_t kFixedRepeat>
__global__ void __launch_bounds__(
    kFixedRepeat == 4 ? 128 : (kFixedRepeat == 8 ? 256 : 512),
    kFixedRepeat == 4 ? 8 : (kFixedRepeat == 8 ? 4 : 1))
    qwen4_qsa_sparse_attn_coop_kernel(const Bf16* __restrict__ query,
                                      const Bf16* __restrict__ key,
                                      const Bf16* __restrict__ value,
                                      const int32_t* __restrict__ indices,
                                      const Bf16* __restrict__ gate,
                                      Bf16* __restrict__ out,
                                      float* __restrict__ split_out,
                                      float2* __restrict__ split_stats,
                                      int64_t q_row_stride,
                                      int64_t q_head_stride,
                                      int64_t g_row_stride,
                                      int64_t g_head_stride,
                                      int32_t num_slots,
                                      int32_t width,
                                      int32_t num_heads,
                                      int32_t num_kv_heads,
                                      float scale_log2e,
                                      int32_t split_width,
                                      int32_t splits) {
  constexpr uint32_t kFullWarp = 0xffffffffu;
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t repeat =
      (kFixedRepeat > 0) ? kFixedRepeat
                         : (static_cast<int32_t>(blockDim.x) / kAttnWarpSize);
  const int32_t head = kv_head * repeat + warp;
  const int64_t b = static_cast<int64_t>(row) * num_heads + head;

  const int32_t begin =
      kSplit ? static_cast<int32_t>(blockIdx.z) * split_width : 0;
  const int32_t end = kSplit ? min(begin + split_width, width) : width;

  if (begin >= end) {
    if constexpr (kSplit) {
      const int64_t out_slot = b * splits + static_cast<int64_t>(blockIdx.z);
      if (lane == 0) {
        split_stats[out_slot] = make_float2(-INFINITY, 0.0f);
      }
      float4* dst_f4 =
          reinterpret_cast<float4*>(split_out + out_slot * kAttnHeadDim);
      dst_f4[lane * 2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      dst_f4[lane * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
      uint4* out_vec = reinterpret_cast<uint4*>(out + b * kAttnHeadDim);
      out_vec[lane] = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }

  const Bf16* q_head_ptr = query + static_cast<int64_t>(row) * q_row_stride +
                           static_cast<int64_t>(head) * q_head_stride;
  float q[8];
  qsa_unpack_bf16x8(reinterpret_cast<const uint4*>(q_head_ptr)[lane], q);
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    q[i] *= scale_log2e;
  }

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float running_max = -INFINITY;
  float running_sum = 0.0f;

  __shared__ uint4 smem_k[2][kAttnTileK][kAttnWarpSize];
  __shared__ uint4 smem_v[2][kAttnTileK][kAttnWarpSize];
  __shared__ uint32_t smem_valid[2][kAttnTileK];

  const int32_t* index_row = indices + static_cast<int64_t>(row) * width;
  const int32_t num_tiles = (end - begin + kAttnTileK - 1) / kAttnTileK;

  constexpr bool kPrefetchSlots = kSplit && kFixedRepeat == 8;
  const int32_t slot_offset = warp & (kAttnTileK - 1);
  const bool load_value = warp >= kAttnTileK;
  const Bf16* cache = load_value ? value : key;
  auto load_indices = [&](int32_t first_tile) {
    const int32_t pos = begin + (first_tile + lane) * kAttnTileK + slot_offset;
    return pos < end ? __ldg(index_row + pos) : -1;
  };
  int32_t prefetched_slot = kPrefetchSlots ? load_indices(0) : -1;
  auto slot_at = [&](int32_t tile) {
    if constexpr (kPrefetchSlots) {
      const int32_t source = tile & (kAttnWarpSize - 1);
      if (source == 0 && tile != 0) {
        prefetched_slot = load_indices(tile);
      }
      return __shfl_sync(kFullWarp, prefetched_slot, source, kAttnWarpSize);
    } else {
      const int32_t pos = begin + tile * kAttnTileK + slot_offset;
      return pos < end ? __ldg(index_row + pos) : -1;
    }
  };

  auto load_vectors = [&](int32_t tile, uint4& next_k, uint4& next_v) {
    const int32_t slot = slot_at(tile);
    const bool valid = slot >= 0 && slot < num_slots;
    if (valid) {
      const int64_t base =
          (static_cast<int64_t>(slot) * num_kv_heads + kv_head) * kAttnHeadDim;
      next_k = __ldg(reinterpret_cast<const uint4*>(cache + base) + lane);
      if constexpr (kFixedRepeat == 4) {
        next_v = __ldg(reinterpret_cast<const uint4*>(value + base) + lane);
      }
    }
    return valid;
  };
  auto store_vectors =
      [&](int32_t stage, bool valid, uint4 next_k, uint4 next_v) {
        if (!load_value && lane == 0) {
          smem_valid[stage][slot_offset] = valid;
        }
        if (valid) {
          if (load_value) {
            smem_v[stage][slot_offset][lane] = next_k;
          } else {
            smem_k[stage][slot_offset][lane] = next_k;
          }
          if constexpr (kFixedRepeat == 4) {
            smem_v[stage][slot_offset][lane] = next_v;
          }
        }
      };
  auto load_generic = [&](int32_t stage, int32_t tile) {
    for (int32_t token = warp; token < kAttnTileK; token += repeat) {
      const int32_t pos = begin + tile * kAttnTileK + token;
      const int32_t slot = pos < end ? __ldg(index_row + pos) : -1;
      const bool valid = slot >= 0 && slot < num_slots;
      if (lane == 0) {
        smem_valid[stage][token] = valid;
      }
      if (valid) {
        const int64_t base =
            (static_cast<int64_t>(slot) * num_kv_heads + kv_head) *
            kAttnHeadDim;
        smem_k[stage][token][lane] =
            __ldg(reinterpret_cast<const uint4*>(key + base) + lane);
        smem_v[stage][token][lane] =
            __ldg(reinterpret_cast<const uint4*>(value + base) + lane);
      }
    }
  };
  if constexpr (kFixedRepeat > 0) {
    uint4 first_k{}, first_v{};
    const bool valid = load_vectors(0, first_k, first_v);
    store_vectors(0, valid, first_k, first_v);
  } else {
    load_generic(0, 0);
  }
  __syncthreads();

  for (int32_t tile = 0; tile < num_tiles; ++tile) {
    const int32_t cur = tile & 1;
    const int32_t nxt = cur ^ 1;
    const bool has_next = tile + 1 < num_tiles;
    uint4 next_k{}, next_v{};
    bool next_valid = false;
    if constexpr (kFixedRepeat > 0) {
      if (has_next) {
        next_valid = load_vectors(tile + 1, next_k, next_v);
      }
    }

    const uint32_t v0 = smem_valid[cur][0];
    const uint32_t v1 = smem_valid[cur][1];
    const uint32_t v2 = smem_valid[cur][2];
    const uint32_t v3 = smem_valid[cur][3];
    if ((v0 | v1 | v2 | v3) != 0u) {
      float d0 = v0 ? qsa_dot_bf16x8(q, smem_k[cur][0][lane]) : -INFINITY;
      float d1 = v1 ? qsa_dot_bf16x8(q, smem_k[cur][1][lane]) : -INFINITY;
      float d2 = v2 ? qsa_dot_bf16x8(q, smem_k[cur][2][lane]) : -INFINITY;
      float d3 = v3 ? qsa_dot_bf16x8(q, smem_k[cur][3][lane]) : -INFINITY;
#pragma unroll
      for (int32_t off = kAttnWarpSize / 2; off > 0; off >>= 1) {
        d0 += __shfl_xor_sync(kFullWarp, d0, off, kAttnWarpSize);
        d1 += __shfl_xor_sync(kFullWarp, d1, off, kAttnWarpSize);
        d2 += __shfl_xor_sync(kFullWarp, d2, off, kAttnWarpSize);
        d3 += __shfl_xor_sync(kFullWarp, d3, off, kAttnWarpSize);
      }
      const float tile_max = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
      const float new_max =
          (running_sum > 0.0f) ? fmaxf(running_max, tile_max) : tile_max;
      if (running_sum > 0.0f && new_max > running_max) {
        const float corr = exp2f(running_max - new_max);
        running_sum *= corr;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          acc[i] *= corr;
        }
      }
      running_max = new_max;
      if (v0) {
        const float prob = exp2f(d0 - new_max);
        running_sum += prob;
        qsa_axpy_bf16x8(prob, smem_v[cur][0][lane], acc);
      }
      if (v1) {
        const float prob = exp2f(d1 - new_max);
        running_sum += prob;
        qsa_axpy_bf16x8(prob, smem_v[cur][1][lane], acc);
      }
      if (v2) {
        const float prob = exp2f(d2 - new_max);
        running_sum += prob;
        qsa_axpy_bf16x8(prob, smem_v[cur][2][lane], acc);
      }
      if (v3) {
        const float prob = exp2f(d3 - new_max);
        running_sum += prob;
        qsa_axpy_bf16x8(prob, smem_v[cur][3][lane], acc);
      }
    }

    if (has_next) {
      if constexpr (kFixedRepeat > 0) {
        store_vectors(nxt, next_valid, next_k, next_v);
      } else {
        load_generic(nxt, tile + 1);
      }
      __syncthreads();
    }
  }

  if constexpr (kSplit) {
    const int64_t out_slot = b * splits + static_cast<int64_t>(blockIdx.z);
    if (lane == 0) {
      split_stats[out_slot] = make_float2(running_max, running_sum);
    }
    float4* dst_f4 =
        reinterpret_cast<float4*>(split_out + out_slot * kAttnHeadDim);
    dst_f4[lane * 2] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    dst_f4[lane * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    return;
  }

  const float inv = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
  uint4* out_vec = reinterpret_cast<uint4*>(out + b * kAttnHeadDim);
  if constexpr (kHasGate) {
    const uint4* g_vec = reinterpret_cast<const uint4*>(
        gate + static_cast<int64_t>(row) * g_row_stride +
        static_cast<int64_t>(head) * g_head_stride);
    float g[8];
    qsa_unpack_bf16x8(g_vec[lane], g);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const float o_bf = rounded_bf16(acc[i] * inv);
      const float s_bf = rounded_bf16(1.0f / (1.0f + __expf(-g[i])));
      acc[i] = o_bf * s_bf;
    }
  } else {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc[i] *= inv;
    }
  }
  out_vec[lane] = qsa_pack_bf16x8(acc);
}

// 512-thread 8-way parallel split reduction over contiguous [rows*heads,
// splits, 256].
template <bool kHasGate>
__global__ void __launch_bounds__(512)
    qwen4_qsa_reduce_decode_vec_kernel(const float* __restrict__ accum,
                                       const float2* __restrict__ stats,
                                       const Bf16* __restrict__ gate,
                                       Bf16* __restrict__ out,
                                       int64_t g_row_stride,
                                       int64_t g_head_stride,
                                       int32_t num_heads,
                                       int32_t splits) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ float weights[kAttnMaxSplits];
  __shared__ float warp_max[4];
  __shared__ float warp_sum[4];
  __shared__ float4 smem_acc[8][64];

  float max_score = -INFINITY;
  float sum = 0.0f;
  if (tid < kAttnMaxSplits) {
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    if (tid < splits) {
      const float2 st = stats[b * splits + tid];
      max_score = st.x;
      sum = st.y;
    }
    float local_max = max_score;
#pragma unroll
    for (int32_t delta = kAttnWarpSize / 2; delta > 0; delta >>= 1) {
      local_max =
          fmaxf(local_max,
                __shfl_xor_sync(0xffffffffu, local_max, delta, kAttnWarpSize));
    }
    if (lane == 0) {
      warp_max[warp] = local_max;
    }
  }
  __syncthreads();

  if (tid < kAttnMaxSplits) {
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const float global_max =
        fmaxf(fmaxf(warp_max[0], warp_max[1]), fmaxf(warp_max[2], warp_max[3]));
    const float weight = (sum > 0.0f) ? exp2f(max_score - global_max) : 0.0f;
    float local_div = sum * weight;
#pragma unroll
    for (int32_t delta = kAttnWarpSize / 2; delta > 0; delta >>= 1) {
      local_div +=
          __shfl_xor_sync(0xffffffffu, local_div, delta, kAttnWarpSize);
    }
    if (lane == 0) {
      warp_sum[warp] = local_div;
    }
    weights[tid] = weight;
  }
  __syncthreads();

  const int32_t g = tid >> 6;   // 0..7 (8 parallel split groups)
  const int32_t d4 = tid & 63;  // 0..63 (64 float4 = 256 floats)
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float4* accum4 =
      reinterpret_cast<const float4*>(accum + (b * splits) * kAttnHeadDim);
  for (int32_t s = g; s < splits; s += 8) {
    const float w = weights[s];
    const float4 v = accum4[static_cast<int64_t>(s) * 64 + d4];
    acc.x = fmaf(w, v.x, acc.x);
    acc.y = fmaf(w, v.y, acc.y);
    acc.z = fmaf(w, v.z, acc.z);
    acc.w = fmaf(w, v.w, acc.w);
  }
  smem_acc[g][d4] = acc;
  __syncthreads();

  if (g == 0) {
    const float divisor =
        (warp_sum[0] + warp_sum[1]) + (warp_sum[2] + warp_sum[3]);
    const float inv_divisor = (divisor > 0.0f) ? (1.0f / divisor) : 0.0f;
#pragma unroll
    for (int32_t k = 1; k < 8; ++k) {
      const float4 a = smem_acc[k][d4];
      acc.x += a.x;
      acc.y += a.y;
      acc.z += a.z;
      acc.w += a.w;
    }
    float r0 = acc.x * inv_divisor;
    float r1 = acc.y * inv_divisor;
    float r2 = acc.z * inv_divisor;
    float r3 = acc.w * inv_divisor;
    if constexpr (kHasGate) {
      const int64_t row = b / num_heads;
      const int64_t head = b % num_heads;
      const uint2 g_raw = *reinterpret_cast<const uint2*>(
          gate + row * g_row_stride + head * g_head_stride + d4 * 4);
      const float g0 = __uint_as_float(g_raw.x << 16);
      const float g1 = __uint_as_float(g_raw.x & 0xffff0000u);
      const float g2 = __uint_as_float(g_raw.y << 16);
      const float g3 = __uint_as_float(g_raw.y & 0xffff0000u);
      r0 = rounded_bf16(r0) * rounded_bf16(1.0f / (1.0f + __expf(-g0)));
      r1 = rounded_bf16(r1) * rounded_bf16(1.0f / (1.0f + __expf(-g1)));
      r2 = rounded_bf16(r2) * rounded_bf16(1.0f / (1.0f + __expf(-g2)));
      r3 = rounded_bf16(r3) * rounded_bf16(1.0f / (1.0f + __expf(-g3)));
    }
    uint2* out_u2 = reinterpret_cast<uint2*>(out + b * kAttnHeadDim);
    out_u2[d4] = make_uint2(qsa_pack_bf16x2(r0, r1), qsa_pack_bf16x2(r2, r3));
  }
}

}  // namespace

torch::Tensor qwen4_qsa_sparse_attention(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& indices,
    double scale,
    const std::optional<torch::Tensor>& gate) {
  CHECK(query.dim() == 3 && key.dim() == 3 && value.dim() == 3 &&
        indices.dim() == 2);
  const int64_t rows = query.size(0);
  const int64_t num_heads = query.size(1);
  const int64_t head_dim = query.size(2);
  const int64_t num_slots = key.size(0);
  const int64_t num_kv_heads = key.size(1);
  const int64_t width = indices.size(1);
  CHECK(head_dim == kAttnHeadDim);
  CHECK(key.size(2) == kAttnHeadDim && value.sizes() == key.sizes());
  CHECK(indices.size(0) == rows && indices.scalar_type() == torch::kInt32);
  CHECK(num_heads % num_kv_heads == 0);
  const int64_t repeat = num_heads / num_kv_heads;
  CHECK(repeat >= 1 && repeat <= 16);
  CHECK(query.scalar_type() == torch::kBFloat16 &&
        key.scalar_type() == torch::kBFloat16 &&
        value.scalar_type() == torch::kBFloat16);

  const auto is_16b_aligned = [](const torch::Tensor& t) {
    return reinterpret_cast<uintptr_t>(t.data_ptr()) % alignof(uint4) == 0;
  };
  auto q_ref = (query.stride(2) == 1 && query.stride(1) % kAttnVecWidth == 0 &&
                query.stride(0) % kAttnVecWidth == 0 && is_16b_aligned(query))
                   ? query
                   : query.contiguous();
  auto k_c = key.contiguous();
  auto v_c = value.contiguous();
  auto idx_c = indices.contiguous();

  const bool has_gate = gate.has_value() && gate->defined();
  torch::Tensor g_ref;
  const Bf16* g_ptr = nullptr;
  int64_t g_row_stride = 0;
  int64_t g_head_stride = 0;
  if (has_gate) {
    CHECK(gate->dim() == 3 && gate->sizes() == query.sizes() &&
          gate->scalar_type() == torch::kBFloat16);
    g_ref = (gate->stride(2) == 1 && gate->stride(1) % kAttnVecWidth == 0 &&
             gate->stride(0) % kAttnVecWidth == 0 && is_16b_aligned(*gate))
                ? *gate
                : gate->contiguous();
    g_ptr = reinterpret_cast<const Bf16*>(g_ref.data_ptr<torch::BFloat16>());
    g_row_stride = g_ref.stride(0);
    g_head_stride = g_ref.stride(1);
  }

  torch::Tensor out =
      has_gate ? torch::empty({rows, num_heads * kAttnHeadDim}, q_ref.options())
               : torch::empty({rows, num_heads, kAttnHeadDim}, q_ref.options());
  if (rows == 0) {
    return out;
  }

  const c10::cuda::CUDAGuard guard(q_ref.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* q_ptr =
      reinterpret_cast<const Bf16*>(q_ref.data_ptr<torch::BFloat16>());
  const auto* k_ptr =
      reinterpret_cast<const Bf16*>(k_c.data_ptr<torch::BFloat16>());
  const auto* v_ptr =
      reinterpret_cast<const Bf16*>(v_c.data_ptr<torch::BFloat16>());
  auto* o_ptr = reinterpret_cast<Bf16*>(out.data_ptr<torch::BFloat16>());
  const float scale_log2e = static_cast<float>(scale) * kAttnLog2E;

  const auto ceil_to_tile = [](int64_t x) -> int32_t {
    return static_cast<int32_t>(((x + kAttnTileK - 1) / kAttnTileK) *
                                kAttnTileK);
  };
  int32_t target_splits = 1;
  int32_t min_split_width = 64;
  if (repeat <= 4) {
    if (rows <= 4) {
      target_splits = kAttnMaxSplits;
      min_split_width = 16;
    } else if (rows <= 8) {
      target_splits = 64;
      min_split_width = 32;
    } else if (rows <= 16) {
      target_splits = kAttnMaxSplits;
      min_split_width = 16;
    } else if (rows <= 32) {
      target_splits = 64;
      min_split_width = 32;
    } else if (rows <= 64) {
      target_splits = 32;
      min_split_width = 64;
    }
  } else {
    if (rows == 1) {
      target_splits = (num_kv_heads <= 2) ? kAttnMaxSplits : 64;
      min_split_width = 16;
    } else if (rows == 2) {
      target_splits = (num_kv_heads <= 2) ? 64 : 32;
      min_split_width = 32;
    } else if (rows <= 4) {
      target_splits = (num_kv_heads <= 2) ? 32 : 64;
      min_split_width = 32;
    } else if (rows <= 16) {
      target_splits = 32;
      min_split_width = 64;
    } else if (rows <= 32) {
      target_splits = (num_kv_heads <= 2) ? 16 : 32;
      min_split_width = 64;
    } else if (rows <= 64) {
      target_splits = (num_kv_heads <= 2) ? 8 : 16;
      min_split_width = 64;
    }
  }
  const int32_t split_width = std::max<int32_t>(
      min_split_width,
      ceil_to_tile((width + target_splits - 1) / target_splits));
  const int32_t splits =
      static_cast<int32_t>((width + split_width - 1) / split_width);
  const dim3 block(static_cast<unsigned int>(kAttnWarpSize * repeat));

#define LAUNCH_QSA_ATTN(                                               \
    SPLIT, GATE, FIXREP, GRID, G_PTR, O_PTR, PO_PTR, PS_PTR, SW, SP)   \
  qwen4_qsa_sparse_attn_coop_kernel<SPLIT, GATE, FIXREP>               \
      <<<GRID, block, 0, stream>>>(q_ptr,                              \
                                   k_ptr,                              \
                                   v_ptr,                              \
                                   idx_c.data_ptr<int32_t>(),          \
                                   G_PTR,                              \
                                   O_PTR,                              \
                                   PO_PTR,                             \
                                   PS_PTR,                             \
                                   q_ref.stride(0),                    \
                                   q_ref.stride(1),                    \
                                   g_row_stride,                       \
                                   g_head_stride,                      \
                                   static_cast<int32_t>(num_slots),    \
                                   static_cast<int32_t>(width),        \
                                   static_cast<int32_t>(num_heads),    \
                                   static_cast<int32_t>(num_kv_heads), \
                                   scale_log2e,                        \
                                   SW,                                 \
                                   SP)

  if (rows <= 64 && splits > 1 && splits <= kAttnMaxSplits) {
    auto partial_out = torch::empty({rows, num_heads, splits, kAttnHeadDim},
                                    q_ref.options().dtype(torch::kFloat32));
    auto partial_stats =
        torch::empty({rows, num_heads, splits, 2}, partial_out.options());
    auto* ps_ptr = reinterpret_cast<float2*>(partial_stats.data_ptr<float>());
    const dim3 split_grid(static_cast<unsigned int>(rows),
                          static_cast<unsigned int>(num_kv_heads),
                          static_cast<unsigned int>(splits));
    if (repeat == 4) {
      LAUNCH_QSA_ATTN(true,
                      false,
                      4,
                      split_grid,
                      nullptr,
                      nullptr,
                      partial_out.data_ptr<float>(),
                      ps_ptr,
                      split_width,
                      splits);
    } else if (repeat == 8) {
      LAUNCH_QSA_ATTN(true,
                      false,
                      8,
                      split_grid,
                      nullptr,
                      nullptr,
                      partial_out.data_ptr<float>(),
                      ps_ptr,
                      split_width,
                      splits);
    } else {
      LAUNCH_QSA_ATTN(true,
                      false,
                      0,
                      split_grid,
                      nullptr,
                      nullptr,
                      partial_out.data_ptr<float>(),
                      ps_ptr,
                      split_width,
                      splits);
    }
    const int64_t rows_heads = rows * num_heads;
    if (has_gate) {
      qwen4_qsa_reduce_decode_vec_kernel<true>
          <<<static_cast<unsigned int>(rows_heads), 512, 0, stream>>>(
              partial_out.data_ptr<float>(),
              ps_ptr,
              g_ptr,
              o_ptr,
              g_row_stride,
              g_head_stride,
              static_cast<int32_t>(num_heads),
              splits);
    } else {
      qwen4_qsa_reduce_decode_vec_kernel<false>
          <<<static_cast<unsigned int>(rows_heads), 512, 0, stream>>>(
              partial_out.data_ptr<float>(),
              ps_ptr,
              nullptr,
              o_ptr,
              0,
              0,
              static_cast<int32_t>(num_heads),
              splits);
    }
  } else {
    const dim3 grid(static_cast<unsigned int>(rows),
                    static_cast<unsigned int>(num_kv_heads),
                    1);
    const int32_t full_w = static_cast<int32_t>(width);
    if (has_gate) {
      if (repeat == 4) {
        LAUNCH_QSA_ATTN(
            false, true, 4, grid, g_ptr, o_ptr, nullptr, nullptr, full_w, 1);
      } else if (repeat == 8) {
        LAUNCH_QSA_ATTN(
            false, true, 8, grid, g_ptr, o_ptr, nullptr, nullptr, full_w, 1);
      } else {
        LAUNCH_QSA_ATTN(
            false, true, 0, grid, g_ptr, o_ptr, nullptr, nullptr, full_w, 1);
      }
    } else {
      if (repeat == 4) {
        LAUNCH_QSA_ATTN(
            false, false, 4, grid, nullptr, o_ptr, nullptr, nullptr, full_w, 1);
      } else if (repeat == 8) {
        LAUNCH_QSA_ATTN(
            false, false, 8, grid, nullptr, o_ptr, nullptr, nullptr, full_w, 1);
      } else {
        LAUNCH_QSA_ATTN(
            false, false, 0, grid, nullptr, o_ptr, nullptr, nullptr, full_w, 1);
      }
    }
  }
#undef LAUNCH_QSA_ATTN
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

namespace {

template <typename PosT, bool kIsMrope>
__global__ void __launch_bounds__(128)
    qwen4_qsa_index_q_norm_rope_kernel(const Bf16* __restrict__ projected,
                                       const Bf16* __restrict__ weight,
                                       const Bf16* __restrict__ cos_sin,
                                       const PosT* __restrict__ positions,
                                       Bf16* __restrict__ output,
                                       int32_t rows,
                                       int32_t num_heads,
                                       int64_t row_stride,
                                       int64_t head_stride,
                                       float eps,
                                       int32_t mrope_sec0,
                                       int32_t mrope_sec1,
                                       int32_t mrope_sec2,
                                       bool mrope_interleaved) {
  const int32_t warp_in_block = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t global_warp =
      static_cast<int32_t>(blockIdx.x) * 4 + warp_in_block;
  const int32_t total_warps = rows * num_heads;
  if (global_warp >= total_warps) {
    return;
  }
  const int32_t row = global_warp / num_heads;
  const int32_t head = global_warp % num_heads;
  const Bf16* src = projected + static_cast<int64_t>(row) * row_stride +
                    static_cast<int64_t>(head) * head_stride;
  Bf16* dst = output + (static_cast<int64_t>(row) * num_heads + head) * kDim;

  float vals[4];
  float sq = 0.0f;
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const float v = __bfloat162float(src[lane + i * 32]);
    vals[i] = v;
    sq = fmaf(v, v, sq);
  }
#pragma unroll
  for (int32_t shift = 16; shift > 0; shift >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, shift, 32);
  }
  const float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t col = lane + i * 32;
    const float gamma = 1.0f + __bfloat162float(weight[col]);
    vals[i] = __bfloat162float(__float2bfloat16_rn(vals[i] * rstd * gamma));
  }
  int32_t axis = 0;
  if constexpr (kIsMrope) {
    if (mrope_interleaved) {
      if (lane % 3 == 1 && lane < 3 * mrope_sec1) {
        axis = 1;
      } else if (lane % 3 == 2 && lane < 3 * mrope_sec2) {
        axis = 2;
      }
    } else if (lane >= mrope_sec0 + mrope_sec1) {
      axis = 2;
    } else if (lane >= mrope_sec0) {
      axis = 1;
    }
  }
  const int64_t pos =
      static_cast<int64_t>(positions[static_cast<int64_t>(axis) * rows + row]);
  const Bf16* cs = cos_sin + pos * kRotary;
  const float c = __bfloat162float(cs[lane]);
  const float s = __bfloat162float(cs[32 + lane]);
  const float r0 = __bfloat162float(__float2bfloat16_rn(vals[0] * c)) +
                   __bfloat162float(__float2bfloat16_rn(-vals[1] * s));
  const float r1 = __bfloat162float(__float2bfloat16_rn(vals[1] * c)) +
                   __bfloat162float(__float2bfloat16_rn(vals[0] * s));
  dst[lane] = __float2bfloat16_rn(r0);
  dst[32 + lane] = __float2bfloat16_rn(r1);
  dst[64 + lane] = __float2bfloat16_rn(vals[2]);
  dst[96 + lane] = __float2bfloat16_rn(vals[3]);
}

}  // namespace

torch::Tensor qwen4_qsa_index_q_norm_rope(const torch::Tensor& projected,
                                          const torch::Tensor& weight,
                                          const torch::Tensor& cos_sin_cache,
                                          const torch::Tensor& positions,
                                          double eps,
                                          int64_t mrope_sec0,
                                          int64_t mrope_sec1,
                                          int64_t mrope_sec2,
                                          bool mrope_interleaved) {
  CHECK(projected.dim() == 3 && projected.size(2) == kDim);
  CHECK(projected.stride(2) == 1);
  CHECK(weight.dim() == 1 && weight.size(0) == kDim && weight.is_contiguous());
  CHECK(cos_sin_cache.dim() == 2 && cos_sin_cache.size(1) == kRotary &&
        cos_sin_cache.is_contiguous());
  const bool is_mrope = positions.dim() == 2;
  if (is_mrope) {
    CHECK(positions.size(0) == 3 && positions.size(1) == projected.size(0) &&
          positions.is_contiguous());
    CHECK(mrope_sec0 + mrope_sec1 + mrope_sec2 == 32);
  } else {
    CHECK(positions.dim() == 1 && positions.size(0) == projected.size(0) &&
          positions.is_contiguous());
  }
  CHECK(projected.scalar_type() == torch::kBFloat16 &&
        weight.scalar_type() == torch::kBFloat16 &&
        cos_sin_cache.scalar_type() == torch::kBFloat16);
  CHECK(positions.scalar_type() == torch::kInt32 ||
        positions.scalar_type() == torch::kInt64);
  const int64_t rows = projected.size(0);
  const int64_t num_heads = projected.size(1);
  auto output = torch::empty({rows, num_heads, kDim}, projected.options());
  if (rows == 0 || num_heads == 0) {
    return output;
  }
  const c10::cuda::CUDAGuard guard(projected.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* proj_ptr =
      reinterpret_cast<const Bf16*>(projected.data_ptr<torch::BFloat16>());
  const auto* w_ptr =
      reinterpret_cast<const Bf16*>(weight.data_ptr<torch::BFloat16>());
  const auto* cs_ptr =
      reinterpret_cast<const Bf16*>(cos_sin_cache.data_ptr<torch::BFloat16>());
  auto* out_ptr = reinterpret_cast<Bf16*>(output.data_ptr<torch::BFloat16>());
  const uint32_t blocks = static_cast<uint32_t>((rows * num_heads + 3) / 4);
#define XLLM_LAUNCH_INDEX_Q_NORM_ROPE(PosT, IsMrope)                 \
  qwen4_qsa_index_q_norm_rope_kernel<PosT, IsMrope>                  \
      <<<blocks, 128, 0, stream>>>(proj_ptr,                         \
                                   w_ptr,                            \
                                   cs_ptr,                           \
                                   positions.data_ptr<PosT>(),       \
                                   out_ptr,                          \
                                   static_cast<int32_t>(rows),       \
                                   static_cast<int32_t>(num_heads),  \
                                   projected.stride(0),              \
                                   projected.stride(1),              \
                                   static_cast<float>(eps),          \
                                   static_cast<int32_t>(mrope_sec0), \
                                   static_cast<int32_t>(mrope_sec1), \
                                   static_cast<int32_t>(mrope_sec2), \
                                   mrope_interleaved)
  if (positions.scalar_type() == torch::kInt32) {
    if (is_mrope) {
      XLLM_LAUNCH_INDEX_Q_NORM_ROPE(int32_t, true);
    } else {
      XLLM_LAUNCH_INDEX_Q_NORM_ROPE(int32_t, false);
    }
  } else {
    if (is_mrope) {
      XLLM_LAUNCH_INDEX_Q_NORM_ROPE(int64_t, true);
    } else {
      XLLM_LAUNCH_INDEX_Q_NORM_ROPE(int64_t, false);
    }
  }
#undef XLLM_LAUNCH_INDEX_Q_NORM_ROPE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

void qwen4_qsa_prepare_graph_rows(const torch::Tensor& kv_seq_lens,
                                  const torch::Tensor& block_table,
                                  torch::Tensor& out_lengths,
                                  torch::Tensor& out_block_table,
                                  torch::Tensor& out_complete,
                                  int64_t width,
                                  int64_t ratio,
                                  int64_t page_size) {
  CHECK(kv_seq_lens.scalar_type() == torch::kInt32 &&
        kv_seq_lens.is_contiguous() && kv_seq_lens.dim() == 1);
  CHECK(block_table.scalar_type() == torch::kInt32 &&
        block_table.is_contiguous() && block_table.dim() == 2);
  CHECK(out_lengths.scalar_type() == torch::kInt32 &&
        out_lengths.is_contiguous() && out_lengths.dim() == 1);
  CHECK(out_block_table.scalar_type() == torch::kInt32 &&
        out_block_table.is_contiguous() && out_block_table.dim() == 2);
  CHECK(out_complete.scalar_type() == torch::kInt32 &&
        out_complete.is_contiguous() && out_complete.dim() == 1);
  const int64_t reqs = kv_seq_lens.size(0);
  const int64_t num_blocks = block_table.size(1);
  CHECK_EQ(block_table.size(0), reqs);
  CHECK_EQ(out_lengths.size(0), reqs * width);
  CHECK_EQ(out_complete.size(0), reqs * width);
  CHECK_EQ(out_block_table.size(0), reqs * width);
  CHECK_EQ(out_block_table.size(1), num_blocks);
  CHECK_GT(width, 0);
  CHECK_GT(ratio, 0);
  CHECK_GT(page_size, 0);
  if (reqs == 0) {
    return;
  }
  const c10::musa::OptionalMUSAGuard device_guard(device_of(kv_seq_lens));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  qwen4_qsa_prepare_graph_rows_kernel<<<static_cast<unsigned int>(reqs),
                                        kThreads,
                                        0,
                                        stream>>>(
      kv_seq_lens.data_ptr<int32_t>(),
      block_table.data_ptr<int32_t>(),
      out_lengths.data_ptr<int32_t>(),
      out_block_table.data_ptr<int32_t>(),
      out_complete.data_ptr<int32_t>(),
      static_cast<int32_t>(width),
      static_cast<int32_t>(num_blocks),
      static_cast<int32_t>(ratio),
      static_cast<int32_t>(page_size));
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

namespace {

template <typename ChosenT, bool kPacked>
__global__ void __launch_bounds__(256)
    qwen4_qsa_map_slots_kernel(const ChosenT* __restrict__ chosen,
                               const int32_t* __restrict__ block_table,
                               const int32_t* __restrict__ lengths,
                               const int32_t* __restrict__ complete,
                               const int32_t* __restrict__ request_ids,
                               int32_t* __restrict__ slots,
                               int32_t rows,
                               int32_t topk,
                               int32_t width,
                               int32_t table_stride,
                               int32_t page_size,
                               int32_t ratio) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t col =
      static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows || col >= width) {
    return;
  }
  const int32_t comp = complete[row];
  const int32_t len = lengths[row];
  int32_t logical = -1;
  if (col < topk * ratio) {
    const int32_t group = static_cast<int32_t>(
        chosen[static_cast<int64_t>(row) * topk + col / ratio]);
    if (group >= 0 && group < comp) {
      logical = group * ratio + (col % ratio);
    }
  } else {
    const int32_t tail = comp * ratio + (col - topk * ratio);
    if (tail < len) {
      logical = tail;
    }
  }
  int32_t phys = -1;
  if (logical >= 0) {
    const int32_t req = kPacked ? request_ids[row] : row;
    const int32_t p = block_table[static_cast<int64_t>(req) * table_stride +
                                  logical / page_size];
    phys = p * page_size + (logical % page_size);
  }
  slots[static_cast<int64_t>(row) * width + col] = phys;
}

}  // namespace

torch::Tensor qwen4_qsa_map_slots(
    const torch::Tensor& chosen,
    const torch::Tensor& block_table,
    const torch::Tensor& lengths,
    const torch::Tensor& complete,
    const std::optional<torch::Tensor>& request_ids,
    int64_t page_size,
    int64_t ratio) {
  auto chosen_c = chosen.contiguous();
  auto table_c = block_table.contiguous();
  auto len_c = lengths.contiguous();
  auto comp_c = complete.contiguous();
  CHECK_EQ(chosen_c.dim(), 2);
  CHECK_EQ(table_c.dim(), 2);
  CHECK(len_c.dim() == 1 && comp_c.dim() == 1);
  CHECK(chosen_c.scalar_type() == torch::kInt64 ||
        chosen_c.scalar_type() == torch::kInt32);
  CHECK_EQ(table_c.scalar_type(), torch::kInt32);
  CHECK_EQ(len_c.scalar_type(), torch::kInt32);
  CHECK_EQ(comp_c.scalar_type(), torch::kInt32);
  const int64_t rows = chosen_c.size(0);
  const int64_t topk = chosen_c.size(1);
  CHECK(len_c.size(0) == rows && comp_c.size(0) == rows);
  CHECK(page_size > 0 && ratio > 0);
  const int64_t width = topk * ratio + ratio - 1;
  auto slots = torch::empty({rows, width}, table_c.options());
  if (rows == 0 || width == 0) {
    return slots;
  }
  torch::Tensor req_c;
  const int32_t* req_ptr = nullptr;
  const bool packed = request_ids.has_value() && request_ids->defined();
  if (packed) {
    req_c = request_ids->contiguous();
    CHECK(req_c.dim() == 1 && req_c.size(0) == rows &&
          req_c.scalar_type() == torch::kInt32);
    req_ptr = req_c.data_ptr<int32_t>();
  }
  const c10::cuda::CUDAGuard guard(chosen_c.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned int>((width + 255) / 256),
                  static_cast<unsigned int>(rows),
                  1);
#define XLLM_LAUNCH_MAP_SLOTS(T, PACKED)                                \
  qwen4_qsa_map_slots_kernel<T, PACKED>                                 \
      <<<grid, 256, 0, stream>>>(chosen_c.data_ptr<T>(),                \
                                 table_c.data_ptr<int32_t>(),           \
                                 len_c.data_ptr<int32_t>(),             \
                                 comp_c.data_ptr<int32_t>(),            \
                                 req_ptr,                               \
                                 slots.data_ptr<int32_t>(),             \
                                 static_cast<int32_t>(rows),            \
                                 static_cast<int32_t>(topk),            \
                                 static_cast<int32_t>(width),           \
                                 static_cast<int32_t>(table_c.size(1)), \
                                 static_cast<int32_t>(page_size),       \
                                 static_cast<int32_t>(ratio))
  if (chosen_c.scalar_type() == torch::kInt64) {
    if (packed) {
      XLLM_LAUNCH_MAP_SLOTS(int64_t, true);
    } else {
      XLLM_LAUNCH_MAP_SLOTS(int64_t, false);
    }
  } else {
    if (packed) {
      XLLM_LAUNCH_MAP_SLOTS(int32_t, true);
    } else {
      XLLM_LAUNCH_MAP_SLOTS(int32_t, false);
    }
  }
#undef XLLM_LAUNCH_MAP_SLOTS
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return slots;
}

namespace {

__global__ void __launch_bounds__(kSelectThreads)
    qwen4_qsa_topk_map_slots_kernel(const float* __restrict__ scores,
                                    const int32_t* __restrict__ starts,
                                    const int32_t* __restrict__ block_table,
                                    const int32_t* __restrict__ lengths,
                                    const int32_t* __restrict__ complete,
                                    const int32_t* __restrict__ request_ids,
                                    int32_t* __restrict__ out_slots,
                                    int32_t num_cols,
                                    int32_t table_stride,
                                    int32_t page_size,
                                    int32_t num_pages) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t thread = static_cast<int32_t>(threadIdx.x);
  const int32_t start = starts[row];
  const int32_t comp_raw = complete[row];
  const int32_t max_valid = max(0, min(comp_raw, num_cols - start));
  const int32_t length = lengths[row];
  const int32_t req = request_ids != nullptr ? request_ids[row] : row;

  __shared__ int32_t best_group[kTopK];
  __shared__ uint32_t hist_banks[4][256];
  __shared__ uint32_t hist[256];
  __shared__ uint32_t warp_sums[8];
  __shared__ uint32_t prefix;
  __shared__ uint32_t mask;
  __shared__ int32_t remaining;
  __shared__ int32_t gt_total;
  __shared__ int32_t gt_pos;
  __shared__ int32_t eq_pos;
  __shared__ int32_t done;

  if (max_valid <= kTopK) {
    for (int32_t index = thread; index < kTopK; index += kSelectThreads) {
      best_group[index] = index < max_valid ? index : kInvalidGroup;
    }
    __syncthreads();
  } else {
    const float* row_scores =
        scores + static_cast<int64_t>(row) * num_cols + start;
    const int32_t bank = (thread >> 5) & 3;
    if (thread == 0) {
      prefix = 0u;
      mask = 0u;
      remaining = kTopK;
      gt_total = 0;
      gt_pos = 0;
      eq_pos = 0;
      done = 0;
    }
    __syncthreads();
    for (int32_t shift = 24; shift >= 0; shift -= 8) {
      if (done) {
        break;
      }
      hist_banks[0][thread] = 0u;
      hist_banks[1][thread] = 0u;
      hist_banks[2][thread] = 0u;
      hist_banks[3][thread] = 0u;
      __syncthreads();
      const uint32_t cur_prefix = prefix;
      const uint32_t cur_mask = mask;
      for (int32_t idx = thread; idx < max_valid; idx += kSelectThreads) {
        const uint32_t key = score_to_radix_key(row_scores[idx]);
        if ((key & cur_mask) == cur_prefix) {
          atomicAdd(&hist_banks[bank][(key >> shift) & 0xffu], 1u);
        }
      }
      __syncthreads();
      hist[thread] = hist_banks[0][thread] + hist_banks[1][thread] +
                     hist_banks[2][thread] + hist_banks[3][thread];
      __syncthreads();
      find_radix_bucket_256(hist,
                            warp_sums,
                            thread,
                            shift,
                            prefix,
                            mask,
                            remaining,
                            gt_total,
                            done);
    }
    const uint32_t threshold = prefix;
    const uint32_t thresh_mask = mask;
    const int32_t gt_base = gt_total;
    const int32_t eq_need = remaining;
    for (int32_t idx = thread; idx < max_valid; idx += kSelectThreads) {
      const uint32_t masked = score_to_radix_key(row_scores[idx]) & thresh_mask;
      if (masked > threshold) {
        const int32_t pos = atomicAdd(&gt_pos, 1);
        if (pos < kTopK) {
          best_group[pos] = idx;
        }
      } else if (masked == threshold) {
        const int32_t pos = atomicAdd(&eq_pos, 1);
        if (pos < eq_need && gt_base + pos < kTopK) {
          best_group[gt_base + pos] = idx;
        }
      }
    }
    __syncthreads();
  }

  int32_t* dst = out_slots + static_cast<int64_t>(row) * kOutWidth;
  const int32_t* row_table =
      block_table + static_cast<int64_t>(req) * table_stride;
  for (int32_t g_idx = thread; g_idx < kTopK; g_idx += kSelectThreads) {
    const int32_t group = best_group[g_idx];
    int32_t base_phys = -1;
    if (group >= 0 && group < comp_raw) {
      const int32_t logical = group * kRatio;
      const int32_t page_idx = logical / page_size;
      if (page_idx < table_stride) {
        const int32_t page = row_table[page_idx];
        if (page >= 0 && (num_pages <= 0 || page < num_pages)) {
          base_phys = page * page_size + (logical % page_size);
        }
      }
    }
    const int32_t col = g_idx * kRatio;
    if (base_phys >= 0) {
#pragma unroll
      for (int32_t sub = 0; sub < kRatio; ++sub) {
        dst[col + sub] = base_phys + sub;
      }
    } else {
#pragma unroll
      for (int32_t sub = 0; sub < kRatio; ++sub) {
        dst[col + sub] = -1;
      }
    }
  }
  if (thread < kRatio - 1) {
    const int32_t tail = comp_raw * kRatio + thread;
    int32_t phys = -1;
    if (tail < length) {
      const int32_t page_idx = tail / page_size;
      if (page_idx < table_stride) {
        const int32_t page = row_table[page_idx];
        if (page >= 0 && (num_pages <= 0 || page < num_pages)) {
          phys = page * page_size + (tail % page_size);
        }
      }
    }
    dst[kTopK * kRatio + thread] = phys;
  }
}

}  // namespace

torch::Tensor qwen4_qsa_topk_map_slots(
    const torch::Tensor& scores,
    const torch::Tensor& starts,
    const torch::Tensor& block_table,
    const torch::Tensor& lengths,
    const torch::Tensor& complete,
    const std::optional<torch::Tensor>& request_ids,
    int64_t page_size,
    int64_t ratio) {
  auto scores_c = scores.contiguous();
  auto starts_c = starts.contiguous();
  auto table_c = block_table.contiguous();
  auto len_c = lengths.contiguous();
  auto comp_c = complete.contiguous();
  CHECK_EQ(scores_c.dim(), 2);
  CHECK_EQ(scores_c.scalar_type(), torch::kFloat32);
  CHECK_EQ(starts_c.dim(), 1);
  CHECK_EQ(starts_c.scalar_type(), torch::kInt32);
  CHECK_EQ(table_c.dim(), 2);
  CHECK_EQ(table_c.scalar_type(), torch::kInt32);
  CHECK_EQ(len_c.dim(), 1);
  CHECK_EQ(len_c.scalar_type(), torch::kInt32);
  CHECK_EQ(comp_c.dim(), 1);
  CHECK_EQ(comp_c.scalar_type(), torch::kInt32);
  CHECK_EQ(ratio, kRatio);
  CHECK_GT(page_size, 0);
  CHECK_EQ(page_size % kRatio, 0) << "QSA groups must fit within one page";
  const int64_t rows = scores_c.size(0);
  const int64_t num_cols = scores_c.size(1);
  CHECK(starts_c.size(0) == rows && len_c.size(0) == rows &&
        comp_c.size(0) == rows);
  auto slots = torch::empty({rows, kOutWidth}, table_c.options());
  if (rows == 0) {
    return slots;
  }
  torch::Tensor req_c;
  const int32_t* req_ptr = nullptr;
  if (request_ids.has_value() && request_ids->defined()) {
    req_c = request_ids->contiguous();
    CHECK(req_c.dim() == 1 && req_c.size(0) == rows &&
          req_c.scalar_type() == torch::kInt32);
    req_ptr = req_c.data_ptr<int32_t>();
  }
  const c10::cuda::CUDAGuard guard(scores_c.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  qwen4_qsa_topk_map_slots_kernel<<<static_cast<uint32_t>(rows),
                                    kSelectThreads,
                                    0,
                                    stream>>>(
      scores_c.data_ptr<float>(),
      starts_c.data_ptr<int32_t>(),
      table_c.data_ptr<int32_t>(),
      len_c.data_ptr<int32_t>(),
      comp_c.data_ptr<int32_t>(),
      req_ptr,
      slots.data_ptr<int32_t>(),
      static_cast<int32_t>(num_cols),
      static_cast<int32_t>(table_c.size(1)),
      static_cast<int32_t>(page_size),
      0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return slots;
}

namespace {

constexpr int32_t kHistBits = 11;
constexpr int32_t kFastHistBins = 1 << kHistBits;
constexpr int32_t kBf16LowBits = 15 - kHistBits;
constexpr int32_t kFloatLowBits = 31 - kHistBits;
constexpr int32_t kBf16SubBins = 1 << kBf16LowBits;
constexpr uint32_t kFloatLowMask = (1u << kFloatLowBits) - 1u;
static_assert(kFastHistBins == 8 * kSelectThreads);
constexpr int32_t kMaxEqBuf = 1024;

__device__ __forceinline__ float bf16_relu_lo(uint32_t w) {
  const __mt_bfloat16 b = *reinterpret_cast<const __mt_bfloat16*>(&w);
  const float f = __bfloat162float(b);
  return f > 0.0f ? f : 0.0f;
}

__device__ __forceinline__ float bf16_relu_hi(uint32_t w) {
  const uint16_t hi = static_cast<uint16_t>(w >> 16);
  const __mt_bfloat16 b = *reinterpret_cast<const __mt_bfloat16*>(&hi);
  const float f = __bfloat162float(b);
  return f > 0.0f ? f : 0.0f;
}

template <bool CompactDescs, bool SingleHead>
__global__ void __launch_bounds__(kSelectThreads)
    qwen4_qsa_mqa_topk_map_slots_kernel(
        const __mt_bfloat16* __restrict__ raw_dots,
        float* __restrict__ scratch,
        const int32_t* __restrict__ starts,
        const int32_t* __restrict__ block_table,
        const int32_t* __restrict__ lengths,
        const int32_t* __restrict__ complete,
        const int32_t* __restrict__ request_ids,
        int32_t* __restrict__ out_slots,
        int32_t num_cols,
        int32_t table_stride,
        int32_t page_size,
        int32_t num_pages) {
  using SortEq = cub::BlockRadixSort<uint32_t, kSelectThreads, 4, int32_t>;
  using SortOut = cub::BlockRadixSort<uint32_t, kSelectThreads, 2>;

  union SharedScratch {
    uint32_t hist[kFastHistBins];
    typename SortEq::TempStorage sort_eq;
    typename SortOut::TempStorage sort_out;
  };

  __shared__ SharedScratch smem;
  __shared__ int32_t best_group[kTopK];
  __shared__ uint32_t eq_keys[kMaxEqBuf];
  __shared__ int32_t eq_idx[kMaxEqBuf];
  __shared__ uint32_t warp_totals[8];
  __shared__ uint32_t warp_prefix[8];
  __shared__ uint32_t thresh_bin;
  __shared__ int32_t gt_total;
  __shared__ int32_t gt_pos;
  __shared__ int32_t eq_pos;

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t thread = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = thread & 31;
  const int32_t warp = thread >> 5;
  const int32_t start = starts[row];
  const int32_t comp_raw = complete[row];
  const int32_t max_valid = max(0, min(comp_raw, num_cols - start));
  const int32_t length = lengths[row];
  const int32_t req = request_ids != nullptr ? request_ids[row] : row;

  if (max_valid <= kTopK) {
    int32_t g0 = (thread * 2 < max_valid) ? (thread * 2) : kInvalidGroup;
    int32_t g1 =
        (thread * 2 + 1 < max_valid) ? (thread * 2 + 1) : kInvalidGroup;
    constexpr int32_t kStride = CompactDescs ? (kTopK + 1) : kOutWidth;
    int32_t* dst = out_slots + static_cast<int64_t>(row) * kStride;
    const int32_t* row_table =
        block_table + static_cast<int64_t>(req) * table_stride;
    const int32_t gs[2] = {g0, g1};
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
      const int32_t g_idx = thread * 2 + j;
      const int32_t group = gs[j];
      int32_t base_phys = -1;
      if (group >= 0 && group < comp_raw) {
        const int32_t logical = group * kRatio;
        const int32_t page_idx = logical / page_size;
        if (page_idx < table_stride) {
          const int32_t page = row_table[page_idx];
          if (page >= 0 && (num_pages <= 0 || page < num_pages)) {
            base_phys = page * page_size + (logical % page_size);
          }
        }
      }
      if constexpr (CompactDescs) {
        dst[g_idx] = base_phys >= 0 ? (base_phys + (kRatio - 1)) : -1;
      } else {
        const int32_t col = g_idx * kRatio;
        if (base_phys >= 0) {
#pragma unroll
          for (int32_t sub = 0; sub < kRatio; ++sub) {
            dst[col + sub] = base_phys + sub;
          }
        } else {
#pragma unroll
          for (int32_t sub = 0; sub < kRatio; ++sub) {
            dst[col + sub] = -1;
          }
        }
      }
    }
    if constexpr (CompactDescs) {
      if (thread == 0) {
        const int32_t tail0 = comp_raw * kRatio;
        const int32_t rem_valid = min(length - tail0, kRatio - 1);
        int32_t desc = -1;
        if (rem_valid > 0) {
          const int32_t page_idx = tail0 / page_size;
          if (page_idx < table_stride) {
            const int32_t page = row_table[page_idx];
            if (page >= 0 && (num_pages <= 0 || page < num_pages)) {
              desc = page * page_size + (tail0 % page_size) + (rem_valid - 1);
            }
          }
        }
        dst[kTopK] = desc;
      }
    } else if (thread < kRatio - 1) {
      const int32_t tail = comp_raw * kRatio + thread;
      int32_t phys = -1;
      if (tail < length) {
        const int32_t page_idx = tail / page_size;
        if (page_idx < table_stride) {
          const int32_t page = row_table[page_idx];
          if (page >= 0 && (num_pages <= 0 || page < num_pages)) {
            phys = page * page_size + (tail % page_size);
          }
        }
      }
      dst[kTopK * kRatio + thread] = phys;
    }
    return;
  }

  // Zero 2048-bin histogram (8 bins per thread).
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    smem.hist[thread + i * kSelectThreads] = 0u;
  }
  if (thread == 0) {
    thresh_bin = 0u;
    gt_total = 0;
    gt_pos = 0;
    eq_pos = 0;
  }
  __syncthreads();

  extern __shared__ uint16_t smem_scores_u16[];
  const bool use_u16_smem = (scratch == nullptr);
  float* row_scratch =
      use_u16_smem ? nullptr : (scratch + static_cast<int64_t>(row) * num_cols);
  const bool scratch_vec4_ok =
      (!use_u16_smem) &&
      ((reinterpret_cast<uintptr_t>(row_scratch) & 15u) == 0u);

  uint32_t zero_cnt = 0u;
  if constexpr (SingleHead) {
    const __mt_bfloat16* s0 =
        raw_dots + static_cast<int64_t>(row) * num_cols + start;
    const uintptr_t s_addr = reinterpret_cast<uintptr_t>(s0);
    const bool s_vec8_ok = (s_addr & 15u) == 0u;
    int32_t s_vec_end = 0;
    if (s_vec8_ok) {
      const int32_t num_vecs = max_valid >> 3;
      s_vec_end = num_vecs << 3;
      for (int32_t v = thread; v < num_vecs; v += kSelectThreads) {
        const uint4 uv = reinterpret_cast<const uint4*>(s0)[v];
        const uint32_t ws[4] = {uv.x, uv.y, uv.z, uv.w};
        const int32_t base_k = v << 3;
        if (use_u16_smem) {
          uint16_t q16[8];
#pragma unroll
          for (int32_t p = 0; p < 4; ++p) {
            const uint32_t u0 = ws[p] & 0xffffu;
            const uint32_t u1 = ws[p] >> 16;
            if (u0 == 0u || (u0 & 0x8000u)) {
              q16[p * 2] = 0u;
              ++zero_cnt;
            } else {
              q16[p * 2] = static_cast<uint16_t>(u0);
              atomicAdd(&smem.hist[u0 >> kBf16LowBits], 1u);
            }
            if (u1 == 0u || (u1 & 0x8000u)) {
              q16[p * 2 + 1] = 0u;
              ++zero_cnt;
            } else {
              q16[p * 2 + 1] = static_cast<uint16_t>(u1);
              atomicAdd(&smem.hist[u1 >> kBf16LowBits], 1u);
            }
          }
          reinterpret_cast<uint4*>(smem_scores_u16 + base_k)[0] =
              make_uint4(static_cast<uint32_t>(q16[0]) |
                             (static_cast<uint32_t>(q16[1]) << 16),
                         static_cast<uint32_t>(q16[2]) |
                             (static_cast<uint32_t>(q16[3]) << 16),
                         static_cast<uint32_t>(q16[4]) |
                             (static_cast<uint32_t>(q16[5]) << 16),
                         static_cast<uint32_t>(q16[6]) |
                             (static_cast<uint32_t>(q16[7]) << 16));
        } else {
          float s[8];
#pragma unroll
          for (int32_t p = 0; p < 4; ++p) {
            s[p * 2] = bf16_relu_lo(ws[p]);
            s[p * 2 + 1] = bf16_relu_hi(ws[p]);
          }
          if (scratch_vec4_ok) {
            reinterpret_cast<float4*>(row_scratch + base_k)[0] =
                make_float4(s[0], s[1], s[2], s[3]);
            reinterpret_cast<float4*>(row_scratch + base_k)[1] =
                make_float4(s[4], s[5], s[6], s[7]);
          } else {
#pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
              row_scratch[base_k + j] = s[j];
            }
          }
#pragma unroll
          for (int32_t j = 0; j < 8; ++j) {
            const float sv = s[j];
            if (!(sv > 0.0f)) {
              ++zero_cnt;
            } else {
              atomicAdd(&smem.hist[__float_as_uint(sv) >> kFloatLowBits], 1u);
            }
          }
        }
      }
    }
    for (int32_t k = s_vec_end + thread; k < max_valid; k += kSelectThreads) {
      const uint16_t raw = reinterpret_cast<const uint16_t*>(s0)[k];
      if (use_u16_smem) {
        const uint32_t u = static_cast<uint32_t>(raw);
        if (u == 0u || (u & 0x8000u)) {
          smem_scores_u16[k] = 0u;
          ++zero_cnt;
        } else {
          smem_scores_u16[k] = raw;
          atomicAdd(&smem.hist[u >> kBf16LowBits], 1u);
        }
      } else {
        const float sv =
            (raw & 0x8000u) ? 0.0f
                            : __uint_as_float(static_cast<uint32_t>(raw) << 16);
        row_scratch[k] = sv;
        if (!(sv > 0.0f)) {
          ++zero_cnt;
        } else {
          atomicAdd(&smem.hist[__float_as_uint(sv) >> kFloatLowBits], 1u);
        }
      }
    }
  } else {
    const int64_t row_head_base =
        static_cast<int64_t>(row) * 4 * num_cols + start;
    const __mt_bfloat16* h0 = raw_dots + row_head_base;
    const __mt_bfloat16* h1 = raw_dots + row_head_base + num_cols;
    const __mt_bfloat16* h2 =
        raw_dots + row_head_base + static_cast<int64_t>(2) * num_cols;
    const __mt_bfloat16* h3 =
        raw_dots + row_head_base + static_cast<int64_t>(3) * num_cols;

    const uintptr_t h_or =
        reinterpret_cast<uintptr_t>(h0) | reinterpret_cast<uintptr_t>(h1) |
        reinterpret_cast<uintptr_t>(h2) | reinterpret_cast<uintptr_t>(h3);
    const bool vec8_ok = (h_or & 15u) == 0u;
    const bool vec4_ok = (!vec8_ok) && ((h_or & 7u) == 0u);

    int32_t vec_end = 0;
    if (vec8_ok) {
      const int32_t num_vecs = max_valid >> 3;
      vec_end = num_vecs << 3;
      for (int32_t v = thread; v < num_vecs; v += kSelectThreads) {
        const uint4 u0 = reinterpret_cast<const uint4*>(h0)[v];
        const uint4 u1 = reinterpret_cast<const uint4*>(h1)[v];
        const uint4 u2 = reinterpret_cast<const uint4*>(h2)[v];
        const uint4 u3 = reinterpret_cast<const uint4*>(h3)[v];
        const uint32_t w0[4] = {u0.x, u0.y, u0.z, u0.w};
        const uint32_t w1[4] = {u1.x, u1.y, u1.z, u1.w};
        const uint32_t w2[4] = {u2.x, u2.y, u2.z, u2.w};
        const uint32_t w3[4] = {u3.x, u3.y, u3.z, u3.w};
        float s[8];
#pragma unroll
        for (int32_t p = 0; p < 4; ++p) {
          s[p * 2] = bf16_relu_lo(w0[p]) + bf16_relu_lo(w1[p]) +
                     bf16_relu_lo(w2[p]) + bf16_relu_lo(w3[p]);
          s[p * 2 + 1] = bf16_relu_hi(w0[p]) + bf16_relu_hi(w1[p]) +
                         bf16_relu_hi(w2[p]) + bf16_relu_hi(w3[p]);
        }
        const int32_t base_k = v << 3;
        if (use_u16_smem) {
          uint16_t q16[8];
#pragma unroll
          for (int32_t j = 0; j < 8; ++j) {
            const float sv = s[j];
            if (!(sv > 0.0f)) {
              q16[j] = 0u;
              ++zero_cnt;
            } else {
              const uint32_t u = __float_as_uint(sv) >> 16;
              q16[j] = static_cast<uint16_t>(u);
              const uint32_t bin = u >> kBf16LowBits;
              atomicAdd(&smem.hist[bin], 1u);
            }
          }
          reinterpret_cast<uint4*>(smem_scores_u16 + base_k)[0] =
              make_uint4(static_cast<uint32_t>(q16[0]) |
                             (static_cast<uint32_t>(q16[1]) << 16),
                         static_cast<uint32_t>(q16[2]) |
                             (static_cast<uint32_t>(q16[3]) << 16),
                         static_cast<uint32_t>(q16[4]) |
                             (static_cast<uint32_t>(q16[5]) << 16),
                         static_cast<uint32_t>(q16[6]) |
                             (static_cast<uint32_t>(q16[7]) << 16));
        } else {
          if (scratch_vec4_ok) {
            reinterpret_cast<float4*>(row_scratch + base_k)[0] =
                make_float4(s[0], s[1], s[2], s[3]);
            reinterpret_cast<float4*>(row_scratch + base_k)[1] =
                make_float4(s[4], s[5], s[6], s[7]);
          } else {
#pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
              row_scratch[base_k + j] = s[j];
            }
          }
#pragma unroll
          for (int32_t j = 0; j < 8; ++j) {
            const float sv = s[j];
            if (!(sv > 0.0f)) {
              ++zero_cnt;
            } else {
              const uint32_t bin = __float_as_uint(sv) >> kFloatLowBits;
              atomicAdd(&smem.hist[bin], 1u);
            }
          }
        }
      }
    } else if (vec4_ok) {
      const int32_t num_vecs = max_valid >> 2;
      vec_end = num_vecs << 2;
      for (int32_t v = thread; v < num_vecs; v += kSelectThreads) {
        const uint2 u0 = reinterpret_cast<const uint2*>(h0)[v];
        const uint2 u1 = reinterpret_cast<const uint2*>(h1)[v];
        const uint2 u2 = reinterpret_cast<const uint2*>(h2)[v];
        const uint2 u3 = reinterpret_cast<const uint2*>(h3)[v];
        const uint32_t w0[2] = {u0.x, u0.y};
        const uint32_t w1[2] = {u1.x, u1.y};
        const uint32_t w2[2] = {u2.x, u2.y};
        const uint32_t w3[2] = {u3.x, u3.y};
        float s[4];
#pragma unroll
        for (int32_t p = 0; p < 2; ++p) {
          s[p * 2] = bf16_relu_lo(w0[p]) + bf16_relu_lo(w1[p]) +
                     bf16_relu_lo(w2[p]) + bf16_relu_lo(w3[p]);
          s[p * 2 + 1] = bf16_relu_hi(w0[p]) + bf16_relu_hi(w1[p]) +
                         bf16_relu_hi(w2[p]) + bf16_relu_hi(w3[p]);
        }
        const int32_t base_k = v << 2;
        if (use_u16_smem) {
          uint16_t q16[4];
#pragma unroll
          for (int32_t j = 0; j < 4; ++j) {
            const float sv = s[j];
            if (!(sv > 0.0f)) {
              q16[j] = 0u;
              ++zero_cnt;
            } else {
              const uint32_t u = __float_as_uint(sv) >> 16;
              q16[j] = static_cast<uint16_t>(u);
              const uint32_t bin = u >> kBf16LowBits;
              atomicAdd(&smem.hist[bin], 1u);
            }
          }
          reinterpret_cast<uint2*>(smem_scores_u16 + base_k)[0] =
              make_uint2(static_cast<uint32_t>(q16[0]) |
                             (static_cast<uint32_t>(q16[1]) << 16),
                         static_cast<uint32_t>(q16[2]) |
                             (static_cast<uint32_t>(q16[3]) << 16));
        } else {
          if (scratch_vec4_ok) {
            reinterpret_cast<float4*>(row_scratch + base_k)[0] =
                make_float4(s[0], s[1], s[2], s[3]);
          } else {
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
              row_scratch[base_k + j] = s[j];
            }
          }
#pragma unroll
          for (int32_t j = 0; j < 4; ++j) {
            const float sv = s[j];
            if (!(sv > 0.0f)) {
              ++zero_cnt;
            } else {
              const uint32_t bin = __float_as_uint(sv) >> kFloatLowBits;
              atomicAdd(&smem.hist[bin], 1u);
            }
          }
        }
      }
    }
    for (int32_t k = vec_end + thread; k < max_valid; k += kSelectThreads) {
      const float a = __bfloat162float(h0[k]);
      const float b = __bfloat162float(h1[k]);
      const float c = __bfloat162float(h2[k]);
      const float d = __bfloat162float(h3[k]);
      const float sv = (a > 0.0f ? a : 0.0f) + (b > 0.0f ? b : 0.0f) +
                       (c > 0.0f ? c : 0.0f) + (d > 0.0f ? d : 0.0f);
      if (use_u16_smem) {
        if (!(sv > 0.0f)) {
          smem_scores_u16[k] = 0u;
          ++zero_cnt;
        } else {
          const uint32_t u = __float_as_uint(sv) >> 16;
          smem_scores_u16[k] = static_cast<uint16_t>(u);
          const uint32_t bin = u >> kBf16LowBits;
          atomicAdd(&smem.hist[bin], 1u);
        }
      } else {
        row_scratch[k] = sv;
        if (!(sv > 0.0f)) {
          ++zero_cnt;
        } else {
          const uint32_t bin = __float_as_uint(sv) >> kFloatLowBits;
          atomicAdd(&smem.hist[bin], 1u);
        }
      }
    }
  }
  // Warp-reduce zero_cnt to avoid bin-0 atomic contention.
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    zero_cnt += __shfl_down_sync(0xffffffffu, zero_cnt, off);
  }
  if (lane == 0 && zero_cnt > 0u) {
    atomicAdd(&smem.hist[0], zero_cnt);
  }
  __syncthreads();

  // Descending scan over 2048 bins (8 bins per thread).
  uint32_t local_sum = 0u;
#pragma unroll
  for (int32_t j = 0; j < 8; ++j) {
    local_sum += smem.hist[kFastHistBins - 1 - thread * 8 - j];
  }
  uint32_t warp_scan = local_sum;
#pragma unroll
  for (int32_t off = 1; off < 32; off <<= 1) {
    const uint32_t prev = __shfl_up_sync(0xffffffffu, warp_scan, off);
    if (lane >= off) {
      warp_scan += prev;
    }
  }
  if (lane == 31) {
    warp_totals[warp] = warp_scan;
  }
  __syncthreads();
  if (warp == 0) {
    uint32_t wv = (lane < 8) ? warp_totals[lane] : 0u;
    uint32_t wp = wv;
#pragma unroll
    for (int32_t off = 1; off < 8; off <<= 1) {
      const uint32_t prev = __shfl_up_sync(0xffffffffu, wp, off);
      if (lane >= off) {
        wp += prev;
      }
    }
    if (lane < 8) {
      warp_prefix[lane] = wp - wv;
    }
  }
  __syncthreads();

  const uint32_t incl_after = warp_prefix[warp] + warp_scan;
  const uint32_t excl_before = incl_after - local_sum;
  if (excl_before < static_cast<uint32_t>(kTopK) &&
      incl_after >= static_cast<uint32_t>(kTopK)) {
    uint32_t acc = excl_before;
    for (int32_t j = 0; j < 8; ++j) {
      const int32_t b = kFastHistBins - 1 - thread * 8 - j;
      const uint32_t c = smem.hist[b];
      if (acc + c >= static_cast<uint32_t>(kTopK)) {
        thresh_bin = static_cast<uint32_t>(b);
        gt_total = static_cast<int32_t>(acc);
        break;
      }
      acc += c;
    }
  }
  __syncthreads();

  const uint32_t tb = thresh_bin;
  const int32_t gt_base = gt_total;
  const int32_t need = kTopK - gt_base;
  const uint32_t lane_mask_lt = (1u << lane) - 1u;

  const auto full_score_key = [&](int32_t group) {
    if (use_u16_smem) {
      const auto* dots = raw_dots +
                         static_cast<int64_t>(row) * kHeads * num_cols + start +
                         group;
      float sum = 0.0f;
#pragma unroll
      for (int32_t head = 0; head < kHeads; ++head) {
        sum += fmaxf(__bfloat162float(dots[head * num_cols]), 0.0f);
      }
      return __float_as_uint(sum);
    }
    const float score = row_scratch[group];
    return score > 0.0f ? __float_as_uint(score) : 0u;
  };

  // Pass 2: warp-aggregated collection (1 atomicAdd per warp instead of 32).
  for (int32_t k_base = 0; k_base < max_valid; k_base += kSelectThreads) {
    const int32_t k = k_base + thread;
    bool is_gt = false;
    bool is_eq = false;
    uint32_t sub_key = 0u;
    if (k < max_valid) {
      uint32_t bin = 0u;
      if (use_u16_smem) {
        const uint32_t u = static_cast<uint32_t>(smem_scores_u16[k]);
        bin = u >> kBf16LowBits;
        if constexpr (SingleHead) {
          sub_key = u & (kBf16SubBins - 1u);
        } else if (bin == tb) {
          sub_key = full_score_key(k) & kFloatLowMask;
        }
      } else {
        const uint32_t key = full_score_key(k);
        bin = key >> kFloatLowBits;
        sub_key = key & kFloatLowMask;
      }
      is_gt = (bin > tb);
      is_eq = (bin == tb);
    }
    const uint32_t gt_mask = __ballot_sync(0xffffffffu, is_gt);
    if (gt_mask != 0u) {
      int32_t wbase = 0;
      const int32_t leader = __ffs(gt_mask) - 1;
      if (lane == leader) {
        wbase = atomicAdd(&gt_pos, __popc(gt_mask));
      }
      wbase = __shfl_sync(0xffffffffu, wbase, leader);
      if (is_gt) {
        const int32_t pos = wbase + __popc(gt_mask & lane_mask_lt);
        if (pos < kTopK) {
          best_group[pos] = k;
        }
      }
    }
    const uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
    if (eq_mask != 0u) {
      int32_t wbase = 0;
      const int32_t leader = __ffs(eq_mask) - 1;
      if (lane == leader) {
        wbase = atomicAdd(&eq_pos, __popc(eq_mask));
      }
      wbase = __shfl_sync(0xffffffffu, wbase, leader);
      if (is_eq) {
        const int32_t pos = wbase + __popc(eq_mask & lane_mask_lt);
        if (pos < kMaxEqBuf) {
          eq_keys[pos] = sub_key;
          eq_idx[pos] = k;
        }
      }
    }
  }
  __syncthreads();

  if (need > 0) {
    const int32_t eq_cnt = eq_pos;
    if (eq_cnt <= need) {
      for (int32_t i = thread; i < eq_cnt; i += kSelectThreads) {
        if (gt_base + i < kTopK) {
          best_group[gt_base + i] = eq_idx[i];
        }
      }
      __syncthreads();
    } else if (SingleHead && use_u16_smem && eq_cnt <= kMaxEqBuf) {
      __shared__ uint32_t sub_hist_s[kBf16SubBins];
      __shared__ uint32_t sub_tb_s;
      __shared__ int32_t sub_gt_base_s;
      __shared__ int32_t sub_gt_pos_s;
      __shared__ int32_t sub_eq_pos_s;
      if (thread < kBf16SubBins) {
        sub_hist_s[thread] = 0u;
      }
      if (thread == 0) {
        sub_tb_s = 0u;
        sub_gt_base_s = 0;
        sub_gt_pos_s = 0;
        sub_eq_pos_s = 0;
      }
      __syncthreads();
      for (int32_t i = thread; i < eq_cnt; i += kSelectThreads) {
        atomicAdd(&sub_hist_s[eq_keys[i]], 1u);
      }
      __syncthreads();
      if (thread == 0) {
        int32_t acc = 0;
        for (int32_t bin = kBf16SubBins - 1; bin >= 0; --bin) {
          const int32_t c = static_cast<int32_t>(sub_hist_s[bin]);
          if (acc + c >= need) {
            sub_tb_s = static_cast<uint32_t>(bin);
            sub_gt_base_s = acc;
            break;
          }
          acc += c;
        }
      }
      __syncthreads();
      const uint32_t stb = sub_tb_s;
      const int32_t sgt = sub_gt_base_s;
      const int32_t sneed = need - sgt;
      for (int32_t i_base = 0; i_base < eq_cnt; i_base += kSelectThreads) {
        const int32_t i = i_base + thread;
        const uint32_t sk = (i < eq_cnt) ? eq_keys[i] : 0u;
        const bool is_sgt = (i < eq_cnt) && (sk > stb);
        const bool is_seq = (i < eq_cnt) && (sk == stb);
        const uint32_t sgt_m = __ballot_sync(0xffffffffu, is_sgt);
        if (sgt_m != 0u) {
          int32_t wb = 0;
          const int32_t ld = __ffs(sgt_m) - 1;
          if (lane == ld) {
            wb = atomicAdd(&sub_gt_pos_s, __popc(sgt_m));
          }
          wb = __shfl_sync(0xffffffffu, wb, ld);
          if (is_sgt) {
            const int32_t p = wb + __popc(sgt_m & lane_mask_lt);
            if (gt_base + p < kTopK) {
              best_group[gt_base + p] = eq_idx[i];
            }
          }
        }
        const uint32_t seq_m = __ballot_sync(0xffffffffu, is_seq);
        if (seq_m != 0u) {
          int32_t wb = 0;
          const int32_t ld = __ffs(seq_m) - 1;
          if (lane == ld) {
            wb = atomicAdd(&sub_eq_pos_s, __popc(seq_m));
          }
          wb = __shfl_sync(0xffffffffu, wb, ld);
          if (is_seq) {
            const int32_t p = wb + __popc(seq_m & lane_mask_lt);
            if (p < sneed && gt_base + sgt + p < kTopK) {
              best_group[gt_base + sgt + p] = eq_idx[i];
            }
          }
        }
      }
      __syncthreads();
    } else if (eq_cnt <= kMaxEqBuf) {
      uint32_t rkeys[4];
      int32_t rvals[4];
      constexpr uint32_t inv_base = kFloatLowMask;
      constexpr uint32_t inv_pad = 1u << kFloatLowBits;
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const int32_t idx = thread * 4 + i;
        if (idx < eq_cnt) {
          rkeys[i] = inv_base - eq_keys[idx];
          rvals[i] = eq_idx[idx];
        } else {
          rkeys[i] = inv_pad;
          rvals[i] = kInvalidGroup;
        }
      }
      SortEq(smem.sort_eq).Sort(rkeys, rvals, 0, kFloatLowBits + 1);
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const int32_t pos = thread * 4 + i;
        if (pos < need && gt_base + pos < kTopK) {
          best_group[gt_base + pos] = rvals[i];
        }
      }
      __syncthreads();
    } else if (SingleHead && use_u16_smem) {
      __shared__ uint32_t sub_hist[kBf16SubBins];
      __shared__ int32_t sub_gt_pos;
      __shared__ int32_t sub_eq_pos;
      __shared__ uint32_t sub_tb;
      __shared__ int32_t sub_gt_base;
      if (thread < kBf16SubBins) {
        sub_hist[thread] = 0u;
      }
      if (thread == 0) {
        sub_gt_pos = 0;
        sub_eq_pos = 0;
        sub_tb = 0u;
        sub_gt_base = 0;
      }
      __syncthreads();
      for (int32_t k = thread; k < max_valid; k += kSelectThreads) {
        const uint32_t u = static_cast<uint32_t>(smem_scores_u16[k]);
        if ((u >> kBf16LowBits) == tb) {
          atomicAdd(&sub_hist[u & (kBf16SubBins - 1u)], 1u);
        }
      }
      __syncthreads();
      if (thread == 0) {
        int32_t acc = 0;
        for (int32_t bin = kBf16SubBins - 1; bin >= 0; --bin) {
          const int32_t c = static_cast<int32_t>(sub_hist[bin]);
          if (acc + c >= need) {
            sub_tb = static_cast<uint32_t>(bin);
            sub_gt_base = acc;
            break;
          }
          acc += c;
        }
      }
      __syncthreads();
      const uint32_t stb = sub_tb;
      const int32_t sgt = sub_gt_base;
      const int32_t sneed = need - sgt;
      for (int32_t k = thread; k < max_valid; k += kSelectThreads) {
        const uint32_t u = static_cast<uint32_t>(smem_scores_u16[k]);
        if ((u >> kBf16LowBits) == tb) {
          const uint32_t sb = u & (kBf16SubBins - 1u);
          if (sb > stb) {
            const int32_t p = atomicAdd(&sub_gt_pos, 1);
            if (gt_base + p < kTopK) {
              best_group[gt_base + p] = k;
            }
          } else if (sb == stb) {
            const int32_t p = atomicAdd(&sub_eq_pos, 1);
            if (p < sneed && gt_base + sgt + p < kTopK) {
              best_group[gt_base + sgt + p] = k;
            }
          }
        }
      }
      __syncthreads();
    } else {
      __shared__ uint32_t f_hist[256];
      __shared__ uint32_t f_prefix;
      __shared__ uint32_t f_mask;
      __shared__ int32_t f_rem;
      __shared__ int32_t f_gt;
      __shared__ int32_t f_done;
      __shared__ int32_t f_gt_pos;
      __shared__ int32_t f_eq_pos;
      if (thread == 0) {
        f_prefix = tb << kFloatLowBits;
        f_mask = ~kFloatLowMask;
        f_rem = need;
        f_gt = 0;
        f_done = 0;
        f_gt_pos = 0;
        f_eq_pos = 0;
      }
      __syncthreads();
      const int32_t shifts[3] = {kFloatLowBits - 8, kFloatLowBits - 16, 0};
      for (int32_t pass = 0; pass < 3; ++pass) {
        if (f_done) {
          break;
        }
        const int32_t sh = shifts[pass];
        f_hist[thread] = 0u;
        __syncthreads();
        const uint32_t cp = f_prefix;
        const uint32_t cm = f_mask;
        for (int32_t k = thread; k < max_valid; k += kSelectThreads) {
          const uint32_t key = full_score_key(k);
          if ((key & cm) == cp) {
            atomicAdd(&f_hist[(key >> sh) & 0xffu], 1u);
          }
        }
        __syncthreads();
        find_radix_bucket_256(f_hist,
                              warp_totals,
                              thread,
                              sh,
                              f_prefix,
                              f_mask,
                              f_rem,
                              f_gt,
                              f_done);
      }
      const uint32_t fp = f_prefix;
      const uint32_t fm = f_mask;
      const int32_t f_gt_base = gt_base + f_gt;
      const int32_t f_eq_need = f_rem;
      for (int32_t k = thread; k < max_valid; k += kSelectThreads) {
        const uint32_t key = full_score_key(k);
        if ((key >> kFloatLowBits) == tb) {
          const uint32_t masked = key & fm;
          if (masked > fp) {
            const int32_t p = atomicAdd(&f_gt_pos, 1);
            if (gt_base + p < kTopK) {
              best_group[gt_base + p] = k;
            }
          } else if (masked == fp) {
            const int32_t p = atomicAdd(&f_eq_pos, 1);
            if (p < f_eq_need && f_gt_base + p < kTopK) {
              best_group[f_gt_base + p] = k;
            }
          }
        }
      }
      __syncthreads();
    }
  }

  uint32_t chosen_g[2] = {static_cast<uint32_t>(best_group[thread * 2]),
                          static_cast<uint32_t>(best_group[thread * 2 + 1])};
  if constexpr (!CompactDescs) {
    // Sort chosen 512 groups ascending in SMEM with bit-bounded radix sort.
    if (max_valid <= 16384) {
      SortOut(smem.sort_out).Sort(chosen_g, 0, 14);
    } else if (max_valid <= 65536) {
      SortOut(smem.sort_out).Sort(chosen_g, 0, 16);
    } else {
      SortOut(smem.sort_out).Sort(chosen_g);
    }
  }

  constexpr int32_t kStride = CompactDescs ? (kTopK + 1) : kOutWidth;
  int32_t* dst = out_slots + static_cast<int64_t>(row) * kStride;
  const int32_t* row_table =
      block_table + static_cast<int64_t>(req) * table_stride;
#pragma unroll
  for (int32_t j = 0; j < 2; ++j) {
    const int32_t g_idx = thread * 2 + j;
    const int32_t group = static_cast<int32_t>(chosen_g[j]);
    int32_t base_phys = -1;
    if (group >= 0 && group < comp_raw) {
      const int32_t logical = group * kRatio;
      const int32_t page_idx = logical / page_size;
      if (page_idx < table_stride) {
        const int32_t page = row_table[page_idx];
        if (page >= 0 && (num_pages <= 0 || page < num_pages)) {
          base_phys = page * page_size + (logical % page_size);
        }
      }
    }
    if constexpr (CompactDescs) {
      dst[g_idx] = base_phys >= 0 ? (base_phys + (kRatio - 1)) : -1;
    } else {
      const int32_t col = g_idx * kRatio;
      if (base_phys >= 0) {
#pragma unroll
        for (int32_t sub = 0; sub < kRatio; ++sub) {
          dst[col + sub] = base_phys + sub;
        }
      } else {
#pragma unroll
        for (int32_t sub = 0; sub < kRatio; ++sub) {
          dst[col + sub] = -1;
        }
      }
    }
  }
  if constexpr (CompactDescs) {
    if (thread == 0) {
      const int32_t tail0 = comp_raw * kRatio;
      const int32_t rem_valid = min(length - tail0, kRatio - 1);
      int32_t desc = -1;
      if (rem_valid > 0) {
        const int32_t page_idx = tail0 / page_size;
        if (page_idx < table_stride) {
          const int32_t page = row_table[page_idx];
          if (page >= 0 && (num_pages <= 0 || page < num_pages)) {
            desc = page * page_size + (tail0 % page_size) + (rem_valid - 1);
          }
        }
      }
      dst[kTopK] = desc;
    }
  } else if (thread < kRatio - 1) {
    const int32_t tail = comp_raw * kRatio + thread;
    int32_t phys = -1;
    if (tail < length) {
      const int32_t page_idx = tail / page_size;
      if (page_idx < table_stride) {
        const int32_t page = row_table[page_idx];
        if (page >= 0 && (num_pages <= 0 || page < num_pages)) {
          phys = page * page_size + (tail % page_size);
        }
      }
    }
    dst[kTopK * kRatio + thread] = phys;
  }
}

__device__ __forceinline__ uint32_t qsa_descriptor_hash(int32_t desc) {
  // Complete microblocks all end in 3. Hash the group before mixing the tail.
  return ((static_cast<uint32_t>(desc) >> 2) * 2654435761u) ^
         (static_cast<uint32_t>(desc) & 3u);
}

// A hash bucket stores the earliest input position of a descriptor. Hash
// collisions can change the bucket but never the order in which KV blocks
// reach the attention reduction.
template <int32_t kTableSize, int32_t kThreads>
__global__ void __launch_bounds__(kThreads)
    qwen4_qsa_build_group_union_kernel(const int32_t* __restrict__ selected,
                                       int32_t* __restrict__ union_blocks,
                                       int32_t* __restrict__ union_masks,
                                       int32_t* __restrict__ active_tiles,
                                       int32_t rows,
                                       int32_t width,
                                       int32_t group_size,
                                       int32_t max_out_blocks) {
  static_assert((kTableSize & (kTableSize - 1)) == 0);
  constexpr uint32_t kMask = static_cast<uint32_t>(kTableSize - 1);

  using Scan = cub::BlockScan<int32_t, kThreads>;
  __shared__ typename Scan::TempStorage scan;
  __shared__ int32_t descriptors[kTableSize];
  __shared__ int32_t first[kTableSize];
  __shared__ uint32_t masks[kTableSize];
  __shared__ int16_t buckets[kTableSize];
  __shared__ int32_t offsets[kTableSize / 32];
  __shared__ uint32_t winners[kTableSize / 32];
  static_assert(kTableSize <= 32768 && kTableSize <= kThreads * 32);

  const int32_t tid = threadIdx.x;
  const int32_t grp = blockIdx.x;
  const int32_t row_base = grp * group_size;
  const bool compact = width == kTopK + 1;
  const int32_t stride = compact ? width : (width + kRatio - 1) / kRatio;
  const int32_t count = min(rows - row_base, group_size) * stride;
  const auto* group = selected + static_cast<int64_t>(row_base) * width;
  auto* blocks_out = union_blocks + static_cast<int64_t>(grp) * max_out_blocks;
  auto* masks_out = union_masks + static_cast<int64_t>(grp) * max_out_blocks;
  // Prefill can provide descriptors directly. Decode provides physical slots
  // with up to three valid tokens in the final microblock.
  auto read_descriptor = [&](int32_t i) {
    if (compact) {
      return group[i];
    }
    const int32_t col = (i % stride) * kRatio;
    const int32_t* block = group + (i / stride) * width + col;
    if (col + kRatio <= width) {
      return block[0] < 0 ? -1 : block[0] + kRatio - 1;
    }
    int32_t valid = 0;
    while (col + valid < width && block[valid] >= 0) {
      ++valid;
    }
    return valid ? block[0] + valid - 1 : -1;
  };
  for (int32_t i = tid; i < kTableSize; i += kThreads) {
    first[i] = -1;
    masks[i] = 0;
  }
  // Hash probes and the final scatter both revisit the same slots.
  for (int32_t i = tid; i < count; i += kThreads) {
    descriptors[i] = read_descriptor(i);
  }
  __syncthreads();
  for (int32_t i = tid; i < count; i += kThreads) {
    const int32_t desc = descriptors[i];
    if (desc < 0) {
      buckets[i] = -1;
      continue;
    }
    uint32_t h = qsa_descriptor_hash(desc) & kMask;
    while (true) {
      const int32_t prev = atomicCAS(&first[h], -1, i);
      if (prev < 0 || descriptors[prev] == desc) {
        if (prev > i) {
          atomicMin(&first[h], i);
        }
        atomicOr(&masks[h], 1u << (i / stride));
        buckets[i] = static_cast<int16_t>(h);
        break;
      }
      h = (h + 1u) & kMask;
    }
  }
  __syncthreads();
  for (int32_t i = tid; i < ((count + 31) & ~31); i += kThreads) {
    const bool keep = i < count && buckets[i] >= 0 && first[buckets[i]] == i;
    const uint32_t bits = __ballot_sync(0xffffffffu, keep);
    if ((tid & 31) == 0) {
      winners[i / 32] = bits;
    }
  }
  __syncthreads();
  uint32_t bits = tid * 32 < count ? winners[tid] : 0u;
  int32_t pos = 0;
  int32_t total = 0;
  Scan(scan).ExclusiveSum(__popc(bits), pos, total);
  if (tid * 32 < count) {
    offsets[tid] = pos;
  }
  __syncthreads();
  // Scatter each winning warp in parallel. A serial walk of the mask
  // would issue up to 32 dependent slot reads on a single lane.
  const uint32_t lane = tid & 31;
  for (int32_t i = tid; i < count; i += kThreads) {
    const uint32_t word = winners[i / 32];
    if ((word >> lane) & 1u) {
      const int32_t out = offsets[i / 32] + __popc(word & ((1u << lane) - 1u));
      blocks_out[out] = descriptors[i];
      masks_out[out] = static_cast<int32_t>(masks[buckets[i]]);
    }
  }
  const int32_t tiles = (total + 15) / 16;
  const int32_t padded = tiles * 16;
  if (tid == 0) {
    active_tiles[grp] = tiles;
  }
  for (int32_t i = total + tid; i < padded && i < max_out_blocks;
       i += kThreads) {
    blocks_out[i] = -1;
    masks_out[i] = 0;
  }
}

}  // namespace

void qwen4_qsa_mqa_topk_map_slots(
    const torch::Tensor& raw_dots,
    torch::Tensor& scratch,
    const torch::Tensor& starts,
    const torch::Tensor& block_table,
    const torch::Tensor& lengths,
    const torch::Tensor& complete,
    const std::optional<torch::Tensor>& request_ids,
    torch::Tensor& out_slots,
    int64_t page_size,
    int64_t ratio) {
  auto dots_c = raw_dots.contiguous();
  auto starts_c = starts.contiguous();
  auto table_c = block_table.contiguous();
  auto len_c = lengths.contiguous();
  auto comp_c = complete.contiguous();
  const bool single_head = (dots_c.dim() == 2);
  if (!single_head) {
    CHECK_EQ(dots_c.dim(), 3);
    CHECK_EQ(dots_c.size(1), kHeads);
  }
  CHECK_EQ(dots_c.scalar_type(), torch::kBFloat16);
  CHECK_EQ(scratch.dim(), 2);
  CHECK_EQ(scratch.scalar_type(), torch::kFloat32);
  CHECK(scratch.is_contiguous());
  CHECK_EQ(out_slots.dim(), 2);
  CHECK_EQ(out_slots.scalar_type(), torch::kInt32);
  CHECK(out_slots.is_contiguous());
  CHECK_EQ(ratio, kRatio);
  CHECK_GT(page_size, 0);
  CHECK_EQ(page_size % kRatio, 0) << "QSA groups must fit within one page";
  const int64_t rows = dots_c.size(0);
  const int64_t num_cols = single_head ? dots_c.size(1) : dots_c.size(2);
  constexpr int64_t kMaxSmemScoreCols = 12288;
  const bool use_smem_scores = (num_cols <= kMaxSmemScoreCols);
  if (!use_smem_scores) {
    CHECK(scratch.size(0) >= rows && scratch.size(1) == num_cols);
  }
  const bool compact_descs = (out_slots.size(1) == kTopK + 1);
  CHECK(out_slots.size(0) == rows &&
        (compact_descs || out_slots.size(1) == kOutWidth));
  CHECK(starts_c.size(0) == rows && len_c.size(0) == rows &&
        comp_c.size(0) == rows);
  if (rows == 0) {
    return;
  }
  torch::Tensor req_c;
  const int32_t* req_ptr = nullptr;
  if (request_ids.has_value() && request_ids->defined()) {
    req_c = request_ids->contiguous();
    CHECK(req_c.dim() == 1 && req_c.size(0) == rows &&
          req_c.scalar_type() == torch::kInt32);
    req_ptr = req_c.data_ptr<int32_t>();
  }
  const c10::cuda::CUDAGuard guard(dots_c.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const size_t dyn_smem_bytes =
      use_smem_scores
          ? static_cast<size_t>((num_cols + 7) & ~7LL) * sizeof(uint16_t)
          : 0;
  auto launch_mqa = [&](auto compact_tag, auto single_tag) {
    qwen4_qsa_mqa_topk_map_slots_kernel<decltype(compact_tag)::value,
                                        decltype(single_tag)::value>
        <<<static_cast<uint32_t>(rows),
           kSelectThreads,
           dyn_smem_bytes,
           stream>>>(
            reinterpret_cast<const __mt_bfloat16*>(
                dots_c.data_ptr<torch::BFloat16>()),
            use_smem_scores ? nullptr : scratch.data_ptr<float>(),
            starts_c.data_ptr<int32_t>(),
            table_c.data_ptr<int32_t>(),
            len_c.data_ptr<int32_t>(),
            comp_c.data_ptr<int32_t>(),
            req_ptr,
            out_slots.data_ptr<int32_t>(),
            static_cast<int32_t>(num_cols),
            static_cast<int32_t>(table_c.size(1)),
            static_cast<int32_t>(page_size),
            0);
  };
  if (compact_descs && single_head) {
    launch_mqa(std::true_type{}, std::true_type{});
  } else if (compact_descs) {
    launch_mqa(std::true_type{}, std::false_type{});
  } else if (single_head) {
    launch_mqa(std::false_type{}, std::true_type{});
  } else {
    launch_mqa(std::false_type{}, std::false_type{});
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
qwen4_qsa_build_group_union(const torch::Tensor& selected_slots,
                            int64_t group_size) {
  auto sel_c = selected_slots.contiguous();
  CHECK_EQ(sel_c.dim(), 2);
  CHECK_EQ(sel_c.scalar_type(), torch::kInt32);
  CHECK((group_size >= 1 && group_size <= kRatio) || group_size == 6);
  const int64_t rows = sel_c.size(0);
  const int64_t width = sel_c.size(1);
  CHECK_GT(width, 0);
  const int64_t max_blocks_per_row =
      (width == kTopK + 1) ? width : ((width + kRatio - 1) / kRatio);
  const int64_t max_out_blocks =
      ((group_size * max_blocks_per_row + 15) / 16) * 16;
  CHECK_LE(max_out_blocks, 4096);
  const int64_t num_groups = (rows + group_size - 1) / group_size;

  auto opts = sel_c.options();
  auto union_blocks = torch::empty({num_groups, max_out_blocks}, opts);
  auto union_masks = torch::empty({num_groups, max_out_blocks}, opts);
  auto active_tiles = torch::empty({num_groups}, opts);
  if (rows == 0) {
    return {union_blocks, union_masks, active_tiles};
  }

  const c10::cuda::CUDAGuard guard(sel_c.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  qwen4_qsa_build_group_union_kernel<4096, 512>
      <<<static_cast<uint32_t>(num_groups), 512, 0, stream>>>(
          sel_c.data_ptr<int32_t>(),
          union_blocks.data_ptr<int32_t>(),
          union_masks.data_ptr<int32_t>(),
          active_tiles.data_ptr<int32_t>(),
          static_cast<int32_t>(rows),
          static_cast<int32_t>(width),
          static_cast<int32_t>(group_size),
          static_cast<int32_t>(max_out_blocks));
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return {union_blocks, union_masks, active_tiles};
}

}  // namespace xllm::kernel::musa
