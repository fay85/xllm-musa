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

#include <cstdint>
#include <cub/block/block_radix_sort.cuh>
#include <limits>

#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kDim = 128;
constexpr int32_t kHeads = 4;
constexpr int32_t kRotary = 64;
constexpr int32_t kRatio = 4;
constexpr int32_t kTopK = 512;
constexpr int32_t kShards = 32;
constexpr int32_t kSelectShards = 16;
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
};

struct QsaStoreParams {
  const Bf16* raw;
  Bf16* cache;
  const Bf16* gamma;
  const Bf16* rotary;
  const int32_t* slots;
  const int32_t* lengths;
  const int32_t* boundaries;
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
  if (token >= params.tokens || params.slots[token] < 0) {
    return;
  }
  const int32_t slot = params.slots[token];
  const int32_t lane = thread % kGroupThreads;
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
  int32_t group_position;
  if constexpr (FinalizeOnly) {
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
  const Bf16* rotary =
      params.rotary + static_cast<int64_t>(group_position) * kRotary;
  const uint32_t mask = 0xffffu
                        << ((thread % 32) / kGroupThreads * kGroupThreads);
  float values[kWidth];
  float square_sum = 0.0f;
#pragma unroll
  for (int32_t item = 0; item < kWidth; ++item) {
    float sum = 0.0f;
#pragma unroll
    for (int32_t offset = 1 - kRatio; offset < 0; ++offset) {
      sum += __bfloat162float(target[offset * kDim + item]);
    }
    sum += __bfloat162float(FinalizeOnly ? target[item] : raw[item]);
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
      params.table[row * params.table_width + position / params.page_size];
  const int32_t slot = position % params.page_size + kRatio - 1;
  const bool valid = active && page >= 0 && page < params.num_pages;
  const int64_t key_offset =
      valid ? (static_cast<int64_t>(page) * params.page_size + slot) * kDim : 0;
  const Bf16* key = params.cache + key_offset + lane * kWidth;
  Bf16 key_buf[kWidth];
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
  const int32_t target = remaining;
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
  const int32_t row = blockIdx.y;
  const int32_t shard = blockIdx.x;
  const int32_t thread = threadIdx.x;
  const int32_t complete = min(
      params.complete[row], params.table_width * (params.page_size / kRatio));
  if (complete <= kTopK) {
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
    Bf16 q_buf[kWidth];
    *reinterpret_cast<uint4*>(q_buf) = *reinterpret_cast<const uint4*>(
        query_row + head * kDim + lane * kWidth);
#pragma unroll
    for (int32_t item = 0; item < kWidth; ++item) {
      q_reg[head][item] = __bfloat162float(q_buf[item]);
    }
  }

  const int32_t per_shard = (complete + kSelectShards - 1) / kSelectShards;
  const int32_t first = shard * per_shard;
  const int32_t count = max(0, min(per_shard, complete - first));

  if (complete <= kMaxCandidates) {
    const int64_t output = static_cast<int64_t>(row) * kMaxCandidates + first;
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

  __shared__ float best_score[2 * kTopK];
  __shared__ int32_t best_group[2 * kTopK];
  __shared__ float next_score[kTopK];
  __shared__ int32_t next_group[kTopK];
  __shared__ uint32_t hist[256];
  __shared__ uint32_t warp_sums[8];
  __shared__ uint32_t prefix;
  __shared__ uint32_t mask;
  __shared__ int32_t remaining;
  __shared__ int32_t gt_total;
  __shared__ int32_t gt_pos;
  __shared__ int32_t eq_pos;
  __shared__ int32_t done;
  for (int32_t index = thread; index < kTopK; index += kSelectThreads) {
    best_score[index] = -INFINITY;
    best_group[index] = kInvalidGroup;
  }
  for (int32_t tile = 0; tile < count; tile += kTopK) {
    for (int32_t base = 0; base < kTopK; base += kGroupsPerBlock) {
      const int32_t local = base + local_group;
      const int32_t group = first + tile + local;
      const bool active = tile + local < count;
      const float score =
          score_group_vec(params, q_reg, row, group, lane, active);
      if (lane == 0) {
        best_score[kTopK + local] = score;
        best_group[kTopK + local] = score == -INFINITY ? kInvalidGroup : group;
      }
    }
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
    const uint32_t key0 = score_to_radix_key(best_score[thread]);
    const uint32_t key1 = score_to_radix_key(best_score[thread + 256]);
    const uint32_t key2 = score_to_radix_key(best_score[thread + 512]);
    const uint32_t key3 = score_to_radix_key(best_score[thread + 768]);
    for (int32_t shift = 24; shift >= 0; shift -= 8) {
      if (done) {
        break;
      }
      hist[thread] = 0u;
      __syncthreads();
      const uint32_t cur_prefix = prefix;
      const uint32_t cur_mask = mask;
      if ((key0 & cur_mask) == cur_prefix) {
        atomicAdd(&hist[(key0 >> shift) & 0xffu], 1u);
      }
      if ((key1 & cur_mask) == cur_prefix) {
        atomicAdd(&hist[(key1 >> shift) & 0xffu], 1u);
      }
      if ((key2 & cur_mask) == cur_prefix) {
        atomicAdd(&hist[(key2 >> shift) & 0xffu], 1u);
      }
      if ((key3 & cur_mask) == cur_prefix) {
        atomicAdd(&hist[(key3 >> shift) & 0xffu], 1u);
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
    const uint32_t thresh_mask = mask;
    const int32_t gt_base = gt_total;
    const int32_t eq_need = remaining;
    auto emit_item = [&](uint32_t key, int32_t idx) {
      const uint32_t masked = key & thresh_mask;
      if (masked > threshold) {
        const int32_t pos = atomicAdd(&gt_pos, 1);
        if (pos < kTopK) {
          next_score[pos] = best_score[idx];
          next_group[pos] = best_group[idx];
        }
      } else if (masked == threshold) {
        const int32_t pos = atomicAdd(&eq_pos, 1);
        if (pos < eq_need && gt_base + pos < kTopK) {
          next_score[gt_base + pos] = best_score[idx];
          next_group[gt_base + pos] = best_group[idx];
        }
      }
    };
    emit_item(key0, thread);
    emit_item(key1, thread + 256);
    emit_item(key2, thread + 512);
    emit_item(key3, thread + 768);
    __syncthreads();
    for (int32_t index = thread; index < kTopK; index += kSelectThreads) {
      best_score[index] = next_score[index];
      best_group[index] = next_group[index];
    }
    __syncthreads();
  }
  for (int32_t index = thread; index < kTopK; index += kSelectThreads) {
    params.scores[output + index] = best_score[index];
    params.groups[output + index] = best_group[index];
  }
}

__global__ void reduce_and_map_qsa_slots(QsaSelectParams params) {
  const int32_t row = blockIdx.x;
  const int32_t thread = threadIdx.x;
  const int32_t complete = min(
      params.complete[row], params.table_width * (params.page_size / kRatio));
  const int32_t length = params.lengths[row];
  __shared__ int32_t best_group[kTopK];
  __shared__ uint32_t hist[256];
  __shared__ uint32_t warp_sums[8];
  __shared__ uint32_t prefix;
  __shared__ uint32_t mask;
  __shared__ int32_t remaining;
  __shared__ int32_t gt_total;
  __shared__ int32_t gt_pos;
  __shared__ int32_t eq_pos;
  __shared__ int32_t done;

  if (complete <= kTopK) {
    for (int32_t index = thread; index < kTopK; index += kSelectThreads) {
      best_group[index] = index < complete ? index : kInvalidGroup;
    }
    __syncthreads();
  } else {
    const int32_t total = min(complete, kMaxCandidates);
    const float* row_scores =
        params.scores + static_cast<int64_t>(row) * kMaxCandidates;
    const int32_t* row_groups =
        params.groups + static_cast<int64_t>(row) * kMaxCandidates;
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
      hist[thread] = 0u;
      __syncthreads();
      const uint32_t cur_prefix = prefix;
      const uint32_t cur_mask = mask;
      for (int32_t idx = thread; idx < total; idx += kSelectThreads) {
        const uint32_t key = score_to_radix_key(row_scores[idx]);
        if ((key & cur_mask) == cur_prefix) {
          atomicAdd(&hist[(key >> shift) & 0xffu], 1u);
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
    const uint32_t thresh_mask = mask;
    const int32_t gt_base = gt_total;
    const int32_t eq_need = remaining;
    for (int32_t idx = thread; idx < total; idx += kSelectThreads) {
      const uint32_t masked = score_to_radix_key(row_scores[idx]) & thresh_mask;
      if (masked > threshold) {
        const int32_t pos = atomicAdd(&gt_pos, 1);
        if (pos < kTopK) {
          best_group[pos] = row_groups[idx];
        }
      } else if (masked == threshold) {
        const int32_t pos = atomicAdd(&eq_pos, 1);
        if (pos < eq_need && gt_base + pos < kTopK) {
          best_group[gt_base + pos] = row_groups[idx];
        }
      }
    }
    __syncthreads();
  }

  int32_t* out_slots = params.slots + static_cast<int64_t>(row) * kOutWidth;
  const int32_t* row_table =
      params.table + static_cast<int64_t>(row) * params.table_width;
  for (int32_t g_idx = thread; g_idx < kTopK; g_idx += kSelectThreads) {
    const int32_t group = best_group[g_idx];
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
    if (tail < length) {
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

}  // namespace

void qwen4_store_qsa_keys(torch::Tensor& cache,
                          const torch::Tensor& raw,
                          const torch::Tensor& slots,
                          const torch::Tensor& lengths,
                          const torch::Tensor& boundaries,
                          const torch::Tensor& gamma,
                          const torch::Tensor& rotary,
                          double eps,
                          bool finalize_only) {
  CHECK(cache.dim() == 4 && cache.size(1) % kRatio == 0 && cache.size(2) == 1 &&
        cache.size(3) == kDim);
  CHECK(raw.dim() == 2 && raw.size(1) == kDim && raw.stride(1) == 1);
  CHECK(slots.dim() == 1 && slots.size(0) == raw.size(0));
  CHECK(lengths.dim() == 1 && boundaries.dim() == 1 &&
        boundaries.size(0) == lengths.size(0) + 1 &&
        (finalize_only || lengths.size(0) == raw.size(0)));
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

torch::Tensor qwen4_qsa_select_slots(const torch::Tensor& query,
                                     const torch::Tensor& cache,
                                     const torch::Tensor& block_table,
                                     const torch::Tensor& lengths,
                                     const torch::Tensor& complete) {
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
  for (const auto& tensor : {query, cache, block_table, lengths, complete}) {
    CHECK(tensor.is_contiguous() && tensor.device() == query.device());
  }
  const c10::cuda::CUDAGuard guard(query.device());
  auto scores = torch::empty({rows, kMaxCandidates},
                             query.options().dtype(torch::kFloat));
  auto groups =
      torch::empty({rows, kMaxCandidates}, query.options().dtype(torch::kInt));
  auto slots =
      torch::empty({rows, kOutWidth}, query.options().dtype(torch::kInt));
  const auto bf16_ptr = [](const torch::Tensor& tensor) {
    return reinterpret_cast<const Bf16*>(tensor.data_ptr<torch::BFloat16>());
  };
  const QsaSelectParams params{bf16_ptr(query),
                               bf16_ptr(cache),
                               block_table.data_ptr<int32_t>(),
                               lengths.data_ptr<int32_t>(),
                               complete.data_ptr<int32_t>(),
                               scores.data_ptr<float>(),
                               groups.data_ptr<int32_t>(),
                               slots.data_ptr<int32_t>(),
                               static_cast<int32_t>(cache.size(1)),
                               static_cast<int32_t>(block_table.size(1)),
                               static_cast<int32_t>(cache.size(0))};
  const auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(kSelectShards, static_cast<uint32_t>(rows));
  paged_qsa_select_candidates<<<grid, kSelectThreads, 0, stream>>>(params);
  reduce_and_map_qsa_slots<<<static_cast<uint32_t>(rows),
                             kSelectThreads,
                             0,
                             stream>>>(params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return slots;
}

namespace {

constexpr int32_t kAttnWarpSize = 32;
constexpr int32_t kAttnHeadDim = 256;
constexpr int32_t kAttnVecWidth = 8;  // 8 BF16 per uint4 (32 lanes * 8 = 256)
constexpr int32_t kAttnTileK = 8;
constexpr int32_t kAttnMaxSplits = 64;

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
  float sum = q[0] * __uint_as_float(raw.x << 16);
  sum = fmaf(q[1], __uint_as_float(raw.x & 0xffff0000u), sum);
  sum = fmaf(q[2], __uint_as_float(raw.y << 16), sum);
  sum = fmaf(q[3], __uint_as_float(raw.y & 0xffff0000u), sum);
  sum = fmaf(q[4], __uint_as_float(raw.z << 16), sum);
  sum = fmaf(q[5], __uint_as_float(raw.z & 0xffff0000u), sum);
  sum = fmaf(q[6], __uint_as_float(raw.w << 16), sum);
  sum = fmaf(q[7], __uint_as_float(raw.w & 0xffff0000u), sum);
  return sum;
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

// Cooperative-SMEM double-buffered GQA sparse attention kernel.
// All `repeat` warps in a CTA share ONE coalesced global load of each K/V tile
// (BK=8 tokens), eliminating 8x redundant global KV loads and keeping
// per-thread state to 16 floats (q[8] + acc[8]) for high occupancy and zero
// register spills.
template <bool kSplit, bool kHasGate, bool kRepeat8>
__global__ void __launch_bounds__(256)
    qwen4_qsa_sparse_attn_coop_kernel(const Bf16* __restrict__ query,
                                      const Bf16* __restrict__ key,
                                      const Bf16* __restrict__ value,
                                      const int32_t* __restrict__ indices,
                                      const Bf16* __restrict__ gate,
                                      Bf16* __restrict__ out,
                                      float* __restrict__ split_out,
                                      float* __restrict__ split_stats,
                                      int64_t q_row_stride,
                                      int64_t q_head_stride,
                                      int64_t g_row_stride,
                                      int64_t g_head_stride,
                                      int32_t num_slots,
                                      int32_t width,
                                      int32_t num_heads,
                                      int32_t num_kv_heads,
                                      float scale,
                                      int32_t split_width) {
  constexpr uint32_t kFullWarp = 0xffffffffu;
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / kAttnWarpSize;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % kAttnWarpSize;
  const int32_t repeat =
      kRepeat8 ? 8 : static_cast<int32_t>(blockDim.x) / kAttnWarpSize;
  const int32_t head = kv_head * repeat + warp;

  const int32_t begin =
      kSplit ? static_cast<int32_t>(blockIdx.z) * split_width : 0;
  const int32_t end = kSplit ? min(begin + split_width, width) : width;

  if (begin >= end) {
    if constexpr (kSplit) {
      const int64_t row_head =
          (static_cast<int64_t>(blockIdx.z) * gridDim.x + row) * num_heads +
          head;
      if (lane == 0) {
        split_stats[row_head * 2] = -INFINITY;
        split_stats[row_head * 2 + 1] = 0.0f;
      }
      float4* dst_f4 =
          reinterpret_cast<float4*>(split_out + row_head * kAttnHeadDim);
      dst_f4[lane * 2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      dst_f4[lane * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
      uint4* out_vec = reinterpret_cast<uint4*>(
          out + (static_cast<int64_t>(row) * num_heads + head) * kAttnHeadDim);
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
    q[i] *= scale;
  }

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float running_max = -INFINITY;
  float running_sum = 0.0f;

  __shared__ uint4 smem_k[2][kAttnTileK][kAttnWarpSize];
  __shared__ uint4 smem_v[2][kAttnTileK][kAttnWarpSize];
  __shared__ uint8_t smem_valid[2][kAttnTileK];

  const int32_t* index_row = indices + static_cast<int64_t>(row) * width;
  const int32_t num_tiles = (end - begin + kAttnTileK - 1) / kAttnTileK;

  // Prologue: load tile 0 into buffer 0.
  if constexpr (kRepeat8) {
    const int32_t j0 = begin + warp;
    const int32_t s0 = (j0 < end) ? index_row[j0] : -1;
    const bool v0 = (s0 >= 0 && s0 < num_slots);
    if (lane == 0) {
      smem_valid[0][warp] = v0 ? 1u : 0u;
    }
    if (v0) {
      const int64_t kv_base =
          (static_cast<int64_t>(s0) * num_kv_heads + kv_head) * kAttnHeadDim;
      smem_k[0][warp][lane] =
          reinterpret_cast<const uint4*>(key + kv_base)[lane];
      smem_v[0][warp][lane] =
          reinterpret_cast<const uint4*>(value + kv_base)[lane];
    }
  } else {
    for (int32_t t = warp; t < kAttnTileK; t += repeat) {
      const int32_t j0 = begin + t;
      const int32_t s0 = (j0 < end) ? index_row[j0] : -1;
      const bool v0 = (s0 >= 0 && s0 < num_slots);
      if (lane == 0) {
        smem_valid[0][t] = v0 ? 1u : 0u;
      }
      if (v0) {
        const int64_t kv_base =
            (static_cast<int64_t>(s0) * num_kv_heads + kv_head) * kAttnHeadDim;
        smem_k[0][t][lane] =
            reinterpret_cast<const uint4*>(key + kv_base)[lane];
        smem_v[0][t][lane] =
            reinterpret_cast<const uint4*>(value + kv_base)[lane];
      }
    }
  }
  __syncthreads();

  for (int32_t tile = 0; tile < num_tiles; ++tile) {
    const int32_t cur = tile & 1;
    const int32_t nxt = cur ^ 1;
    const bool has_next = (tile + 1 < num_tiles);

    // Issue global loads for tile + 1 into registers while computing cur tile.
    uint4 next_k = make_uint4(0u, 0u, 0u, 0u);
    uint4 next_v = make_uint4(0u, 0u, 0u, 0u);
    bool next_valid = false;
    if constexpr (kRepeat8) {
      if (has_next) {
        const int32_t jn = begin + (tile + 1) * kAttnTileK + warp;
        const int32_t sn = (jn < end) ? index_row[jn] : -1;
        next_valid = (sn >= 0 && sn < num_slots);
        if (next_valid) {
          const int64_t kv_base =
              (static_cast<int64_t>(sn) * num_kv_heads + kv_head) *
              kAttnHeadDim;
          next_k = reinterpret_cast<const uint4*>(key + kv_base)[lane];
          next_v = reinterpret_cast<const uint4*>(value + kv_base)[lane];
        }
      }
    }

    uint32_t valid_mask = 0u;
#pragma unroll
    for (int32_t t = 0; t < kAttnTileK; ++t) {
      if (smem_valid[cur][t]) {
        valid_mask |= (1u << t);
      }
    }

    if (valid_mask != 0u) {
      float dots[kAttnTileK];
#pragma unroll
      for (int32_t t = 0; t < kAttnTileK; ++t) {
        dots[t] = (valid_mask & (1u << t))
                      ? qsa_dot_bf16x8(q, smem_k[cur][t][lane])
                      : 0.0f;
      }
      // Interleaved butterfly reduction across all 8 tokens hides shuffle
      // latency.
#pragma unroll
      for (int32_t off = kAttnWarpSize / 2; off > 0; off >>= 1) {
#pragma unroll
        for (int32_t t = 0; t < kAttnTileK; ++t) {
          dots[t] += __shfl_xor_sync(kFullWarp, dots[t], off, kAttnWarpSize);
        }
      }

      float tile_max = -INFINITY;
#pragma unroll
      for (int32_t t = 0; t < kAttnTileK; ++t) {
        if (valid_mask & (1u << t)) {
          tile_max = fmaxf(tile_max, dots[t]);
        }
      }

      const float new_max =
          (running_sum > 0.0f) ? fmaxf(running_max, tile_max) : tile_max;
      if (running_sum > 0.0f) {
        const float corr = __expf(running_max - new_max);
        running_sum *= corr;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          acc[i] *= corr;
        }
      }
      running_max = new_max;

#pragma unroll
      for (int32_t t = 0; t < kAttnTileK; ++t) {
        if (valid_mask & (1u << t)) {
          const float prob = __expf(dots[t] - new_max);
          running_sum += prob;
          qsa_axpy_bf16x8(prob, smem_v[cur][t][lane], acc);
        }
      }
    }

    if (has_next) {
      if constexpr (kRepeat8) {
        if (lane == 0) {
          smem_valid[nxt][warp] = next_valid ? 1u : 0u;
        }
        if (next_valid) {
          smem_k[nxt][warp][lane] = next_k;
          smem_v[nxt][warp][lane] = next_v;
        }
      } else {
        for (int32_t t = warp; t < kAttnTileK; t += repeat) {
          const int32_t jn = begin + (tile + 1) * kAttnTileK + t;
          const int32_t sn = (jn < end) ? index_row[jn] : -1;
          const bool vn = (sn >= 0 && sn < num_slots);
          if (lane == 0) {
            smem_valid[nxt][t] = vn ? 1u : 0u;
          }
          if (vn) {
            const int64_t kv_base =
                (static_cast<int64_t>(sn) * num_kv_heads + kv_head) *
                kAttnHeadDim;
            smem_k[nxt][t][lane] =
                reinterpret_cast<const uint4*>(key + kv_base)[lane];
            smem_v[nxt][t][lane] =
                reinterpret_cast<const uint4*>(value + kv_base)[lane];
          }
        }
      }
      __syncthreads();
    }
  }

  if constexpr (kSplit) {
    const int64_t row_head =
        (static_cast<int64_t>(blockIdx.z) * gridDim.x + row) * num_heads + head;
    if (lane == 0) {
      split_stats[row_head * 2] = running_max;
      split_stats[row_head * 2 + 1] = running_sum;
    }
    float4* dst_f4 =
        reinterpret_cast<float4*>(split_out + row_head * kAttnHeadDim);
    dst_f4[lane * 2] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    dst_f4[lane * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    return;
  }

  const float inv = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
  uint4* out_vec = reinterpret_cast<uint4*>(
      out + (static_cast<int64_t>(row) * num_heads + head) * kAttnHeadDim);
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

template <bool kHasGate>
__global__ void __launch_bounds__(256)
    qwen4_qsa_reduce_decode_vec_kernel(const float* __restrict__ accum,
                                       const float* __restrict__ stats,
                                       const Bf16* __restrict__ gate,
                                       Bf16* __restrict__ out,
                                       int64_t g_row_stride,
                                       int64_t g_head_stride,
                                       int32_t num_heads,
                                       int64_t rows_heads,
                                       int32_t splits) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  __shared__ float weights[kAttnMaxSplits];
  __shared__ float warp_max[2];
  __shared__ float warp_sum[2];

  if (d < kAttnMaxSplits) {
    const int32_t warp = d / kAttnWarpSize;
    const int32_t lane = d % kAttnWarpSize;
    const int64_t stat_slot = (static_cast<int64_t>(d) * rows_heads + b) * 2;
    const float max_score = (d < splits) ? stats[stat_slot] : -INFINITY;
    const float sum = (d < splits) ? stats[stat_slot + 1] : 0.0f;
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

  if (d < kAttnMaxSplits) {
    const int32_t warp = d / kAttnWarpSize;
    const int32_t lane = d % kAttnWarpSize;
    const float global_max = fmaxf(warp_max[0], warp_max[1]);
    const int64_t stat_slot = (static_cast<int64_t>(d) * rows_heads + b) * 2;
    const float max_score = (d < splits) ? stats[stat_slot] : -INFINITY;
    const float sum = (d < splits) ? stats[stat_slot + 1] : 0.0f;
    const float weight = (sum > 0.0f) ? __expf(max_score - global_max) : 0.0f;
    float local_div = sum * weight;
#pragma unroll
    for (int32_t delta = kAttnWarpSize / 2; delta > 0; delta >>= 1) {
      local_div +=
          __shfl_xor_sync(0xffffffffu, local_div, delta, kAttnWarpSize);
    }
    if (lane == 0) {
      warp_sum[warp] = local_div;
    }
    weights[d] = weight;
  }
  __syncthreads();

  const float divisor = warp_sum[0] + warp_sum[1];
  const float inv_divisor = (divisor > 0.0f) ? (1.0f / divisor) : 0.0f;

  float result = 0.0f;
  for (int32_t s = 0; s < splits; ++s) {
    result = fmaf(
        weights[s],
        accum[(static_cast<int64_t>(s) * rows_heads + b) * kAttnHeadDim + d],
        result);
  }
  result *= inv_divisor;
  if constexpr (kHasGate) {
    const int64_t row = b / num_heads;
    const int64_t head = b % num_heads;
    const float g =
        __bfloat162float(gate[row * g_row_stride + head * g_head_stride + d]);
    const float o_bf = rounded_bf16(result);
    const float s_bf = rounded_bf16(1.0f / (1.0f + __expf(-g)));
    out[b * kAttnHeadDim + d] = __float2bfloat16_rn(o_bf * s_bf);
  } else {
    out[b * kAttnHeadDim + d] = __float2bfloat16_rn(result);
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

  const auto ceil_to_tile = [](int64_t x) -> int32_t {
    return static_cast<int32_t>(((x + kAttnTileK - 1) / kAttnTileK) *
                                kAttnTileK);
  };
  int32_t target_splits = 1;
  if (rows == 1) {
    target_splits = kAttnMaxSplits;
  } else if (rows == 2) {
    target_splits = 48;
  } else if (rows <= 4) {
    target_splits = 32;
  } else if (rows <= 8) {
    target_splits = 16;
  } else if (rows <= 16) {
    target_splits = 8;
  } else if (rows <= 64) {
    target_splits = 4;
  }
  const int32_t min_split_width = (rows <= 1) ? 32 : 64;
  const int32_t split_width = std::max<int32_t>(
      min_split_width,
      ceil_to_tile((width + target_splits - 1) / target_splits));
  const int32_t splits =
      static_cast<int32_t>((width + split_width - 1) / split_width);
  const dim3 block(static_cast<unsigned int>(kAttnWarpSize * repeat));
  const bool is_repeat8 = (repeat == 8);

#define LAUNCH_QSA_ATTN(                                               \
    SPLIT, GATE, REP8, GRID, G_PTR, O_PTR, PO_PTR, PS_PTR, SW)         \
  qwen4_qsa_sparse_attn_coop_kernel<SPLIT, GATE, REP8>                 \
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
                                   static_cast<float>(scale),          \
                                   SW)

  if (rows <= 64 && splits > 1 && splits <= kAttnMaxSplits) {
    auto partial_out = torch::empty({splits, rows, num_heads, kAttnHeadDim},
                                    q_ref.options().dtype(torch::kFloat32));
    auto partial_stats =
        torch::empty({splits, rows, num_heads, 2}, partial_out.options());
    const dim3 split_grid(static_cast<unsigned int>(rows),
                          static_cast<unsigned int>(num_kv_heads),
                          static_cast<unsigned int>(splits));
    if (is_repeat8) {
      LAUNCH_QSA_ATTN(true,
                      false,
                      true,
                      split_grid,
                      nullptr,
                      nullptr,
                      partial_out.data_ptr<float>(),
                      partial_stats.data_ptr<float>(),
                      split_width);
    } else {
      LAUNCH_QSA_ATTN(true,
                      false,
                      false,
                      split_grid,
                      nullptr,
                      nullptr,
                      partial_out.data_ptr<float>(),
                      partial_stats.data_ptr<float>(),
                      split_width);
    }
    const int64_t rows_heads = rows * num_heads;
    if (has_gate) {
      qwen4_qsa_reduce_decode_vec_kernel<true>
          <<<static_cast<unsigned int>(rows_heads), kAttnHeadDim, 0, stream>>>(
              partial_out.data_ptr<float>(),
              partial_stats.data_ptr<float>(),
              g_ptr,
              o_ptr,
              g_row_stride,
              g_head_stride,
              static_cast<int32_t>(num_heads),
              rows_heads,
              splits);
    } else {
      qwen4_qsa_reduce_decode_vec_kernel<false>
          <<<static_cast<unsigned int>(rows_heads), kAttnHeadDim, 0, stream>>>(
              partial_out.data_ptr<float>(),
              partial_stats.data_ptr<float>(),
              nullptr,
              o_ptr,
              0,
              0,
              static_cast<int32_t>(num_heads),
              rows_heads,
              splits);
    }
  } else {
    const dim3 grid(static_cast<unsigned int>(rows),
                    static_cast<unsigned int>(num_kv_heads),
                    1);
    const int32_t full_w = static_cast<int32_t>(width);
    if (has_gate) {
      if (is_repeat8) {
        LAUNCH_QSA_ATTN(
            false, true, true, grid, g_ptr, o_ptr, nullptr, nullptr, full_w);
      } else {
        LAUNCH_QSA_ATTN(
            false, true, false, grid, g_ptr, o_ptr, nullptr, nullptr, full_w);
      }
    } else {
      if (is_repeat8) {
        LAUNCH_QSA_ATTN(
            false, false, true, grid, nullptr, o_ptr, nullptr, nullptr, full_w);
      } else {
        LAUNCH_QSA_ATTN(false,
                        false,
                        false,
                        grid,
                        nullptr,
                        o_ptr,
                        nullptr,
                        nullptr,
                        full_w);
      }
    }
  }
#undef LAUNCH_QSA_ATTN
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace xllm::kernel::musa
