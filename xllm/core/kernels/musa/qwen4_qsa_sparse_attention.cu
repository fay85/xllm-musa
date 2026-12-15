#include <musa_bf16.h>
#include <cstdlib>
/* Copyright 2026 The xLLM Authors.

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
#include <glog/logging.h>
#include <torch/cuda.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "core/kernels/musa/musa_kernel_utils.h"
#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kWarpSize = 32;

constexpr int32_t kDimsPerLane = 8;
constexpr int32_t kHeadDim = kWarpSize * kDimsPerLane;

constexpr int32_t kSparseSplitWidth = 128;

template <typename ScalarT, bool kSplit>
__global__ void qwen4_qsa_sparse_attention_kernel(
    const ScalarT* __restrict__ query,
    const ScalarT* __restrict__ key,
    const ScalarT* __restrict__ value,
    const int64_t* __restrict__ indices,
    const bool* __restrict__ valid,
    ScalarT* __restrict__ out,
    int64_t width,
    int64_t num_heads,
    int64_t num_kv_heads,
    float scale,
    int32_t split_width,
    float* __restrict__ split_out,
    float* __restrict__ split_stats) {
  // Different subwarps process different token streams for one query head.
  // Merge their online softmax states after all sparse rows are consumed.
  constexpr int32_t kTokensPerWarp = 2;
  constexpr int32_t kGroupLanes = kWarpSize / kTokensPerWarp;
  constexpr int32_t kLaneDims = kHeadDim / kGroupLanes;
  constexpr uint32_t kFullWarp = 0xffffffffU;
  const int64_t row = blockIdx.x;
  const int64_t kv_head = blockIdx.y;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % kWarpSize;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / kWarpSize;
  const int32_t repeat = static_cast<int32_t>(blockDim.x) / kWarpSize;
  const int64_t head = kv_head * repeat + warp;
  const int32_t group = lane / kGroupLanes;
  const int32_t dim = (lane % kGroupLanes) * kDimsPerLane;
  const int64_t* index_row = indices + row * width;
  const bool* valid_row = valid + row * width;
  const ScalarT* q_ptr = query + (row * num_heads + head) * kHeadDim + dim;

  float q_reg[kLaneDims];
  float acc[kLaneDims] = {};
#pragma unroll
  for (int32_t d = 0; d < kLaneDims; ++d) {
    const int32_t offset =
        (d / kDimsPerLane) * (kHeadDim / kTokensPerWarp) + d % kDimsPerLane;
    q_reg[d] = musa_convert_to_float(q_ptr[offset]);
  }
  float running_max = -INFINITY;
  float running_sum = 0.0f;

  const int64_t begin = kSplit ? static_cast<int64_t>(blockIdx.z) * split_width : 0;
  const int64_t end = kSplit ? min(begin + split_width, width) : width;
  for (int64_t start = begin; start < end; start += kTokensPerWarp) {
    const int64_t j = start + group;
    const bool keep = j < end && valid_row[j];
    const int64_t token = keep ? index_row[j] : 0;
    const int64_t kv_offset = (token * num_kv_heads + kv_head) * kHeadDim + dim;
    float partial = 0.0f;
    if (keep) {
#pragma unroll
      for (int32_t d = 0; d < kLaneDims; ++d) {
        const int32_t offset =
            (d / kDimsPerLane) * (kHeadDim / kTokensPerWarp) + d % kDimsPerLane;
        partial += q_reg[d] * musa_convert_to_float(key[kv_offset + offset]);
      }
    }
#pragma unroll
    for (int32_t off = kGroupLanes / 2; off > 0; off >>= 1) {
      partial += __shfl_xor_sync(kFullWarp, partial, off, kWarpSize);
    }
    if (keep) {
      const float score = partial * scale;
      // One of the rescale factors is one. Compute the other with one exp.
      const float delta = score - running_max;
      const float factor = expf(-fabsf(delta));
      const float correction = delta > 0.0f ? factor : 1.0f;
      const float prob = delta > 0.0f ? 1.0f : factor;
      running_sum = running_sum * correction + prob;
#pragma unroll
      for (int32_t d = 0; d < kLaneDims; ++d) {
        const int32_t offset =
            (d / kDimsPerLane) * (kHeadDim / kTokensPerWarp) + d % kDimsPerLane;
        acc[d] = acc[d] * correction +
                 prob * musa_convert_to_float(value[kv_offset + offset]);
      }
      running_max = fmaxf(running_max, score);
    }
  }

  const float other_max =
      __shfl_xor_sync(kFullWarp, running_max, kGroupLanes, kWarpSize);
  const float max_score = fmaxf(running_max, other_max);
  const float merge_scale =
      running_sum > 0.0f ? expf(running_max - max_score) : 0.0f;
  running_sum *= merge_scale;
  running_sum +=
      __shfl_xor_sync(kFullWarp, running_sum, kGroupLanes, kWarpSize);
#pragma unroll
  for (int32_t d = 0; d < kLaneDims; ++d) {
    acc[d] *= merge_scale;
    acc[d] += __shfl_xor_sync(kFullWarp, acc[d], kGroupLanes, kWarpSize);
  }
  if constexpr (kSplit) {
    if (group != 0) {
      return;
    }
    const int64_t row_head = (blockIdx.z * gridDim.x + row) * num_heads + head;
    if (lane == 0) {
      split_stats[row_head * 2] = max_score;
      split_stats[row_head * 2 + 1] = running_sum;
    }
    float* out_ptr = split_out + row_head * kHeadDim + dim;
#pragma unroll
    for (int32_t d = 0; d < kLaneDims; ++d) {
      const int32_t offset =
          (d / kDimsPerLane) * (kHeadDim / kTokensPerWarp) + d % kDimsPerLane;
      out_ptr[offset] = acc[d];
    }
    return;
  }
  if (group == 0) {
    const float inv = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    ScalarT* out_ptr = out + (row * num_heads + head) * kHeadDim + dim;
#pragma unroll
    for (int32_t d = 0; d < kLaneDims; ++d) {
      const int32_t offset =
          (d / kDimsPerLane) * (kHeadDim / kTokensPerWarp) + d % kDimsPerLane;
      out_ptr[offset] = static_cast<ScalarT>(acc[d] * inv);
    }
  }
}

template <typename ScalarT>
__global__ void qwen4_qsa_reduce_decode_kernel(const float* __restrict__ accum,
                                               const float* __restrict__ stats,
                                               ScalarT* __restrict__ out,
                                               int64_t rows_heads,
                                               int32_t splits) {
  const int64_t b = blockIdx.x;
  const int32_t d = threadIdx.x;
  __shared__ float weights[kWarpSize];
  const int32_t lane = d % kWarpSize;
  if (d < kWarpSize) {
    const int64_t stat_slot = (lane * rows_heads + b) * 2;
    const float max_score = lane < splits ? stats[stat_slot] : -INFINITY;
    const float sum = lane < splits ? stats[stat_slot + 1] : 0.0f;
    float global_max = max_score;
#pragma unroll
    for (int32_t delta = kWarpSize / 2; delta > 0; delta >>= 1) {
      global_max =
          fmaxf(global_max,
                __shfl_xor_sync(0xffffffffU, global_max, delta, kWarpSize));
    }
    const float weight = sum > 0.0f ? expf(max_score - global_max) : 0.0f;
    float divisor = sum * weight;
#pragma unroll
    for (int32_t delta = kWarpSize / 2; delta > 0; delta >>= 1) {
      divisor += __shfl_xor_sync(0xffffffffU, divisor, delta, kWarpSize);
    }
    weights[lane] = divisor > 0.0f ? weight / divisor : 0.0f;
  }
  __syncthreads();
  float result = 0.0f;
  for (int32_t s = 0; s < splits; ++s) {
    result += weights[s] * accum[(s * rows_heads + b) * kHeadDim + d];
  }
  out[b * kHeadDim + d] = static_cast<ScalarT>(result);
}

template <typename scalar_t>
void launch_qwen4_qsa_sparse_attention(const torch::Tensor& query,
                                       const torch::Tensor& key,
                                       const torch::Tensor& value,
                                       const torch::Tensor& indices,
                                       const torch::Tensor& valid,
                                       torch::Tensor& out,
                                       float scale) {
  const int64_t rows = query.size(0);
  const int64_t num_heads = query.size(1);
  const int64_t num_kv_heads = key.size(1);
  const int64_t width = indices.size(1);
  const int64_t repeat = num_heads / num_kv_heads;
  const dim3 grid(static_cast<unsigned>(rows),
                  static_cast<unsigned>(num_kv_heads));
  const dim3 block(static_cast<unsigned>(kWarpSize * repeat));
  const musaStream_t stream = current_musa_stream(query.device());
  static const bool adapt_splitkv = [] {
    const char* env = std::getenv("XLLM_QWEN4_QSA_ADAPT_SPLITKV");
    return env == nullptr || env[0] != '0';
  }();
  int32_t split_width = kSparseSplitWidth;
  int64_t max_split_rows = 32;
  if (adapt_splitkv) {
    max_split_rows = 512;
    if (rows <= 3) {
      split_width = std::max<int32_t>(64, static_cast<int32_t>((width + kWarpSize - 1) / kWarpSize));
    } else if (rows <= 9) {
      split_width = 128;
    } else if (rows <= 16) {
      split_width = std::max<int32_t>(64, static_cast<int32_t>((width + kWarpSize - 1) / kWarpSize));
    } else if (rows <= 32) {
      split_width = 128;
    } else if (rows <= 64) {
      split_width = 256;
    } else {
      split_width = 512;
    }
  }
  const int64_t splits = (width + split_width - 1) / split_width;
  if (rows <= max_split_rows && splits > 1 && splits <= kWarpSize) {
    auto partial_out = torch::empty({splits, rows, num_heads, kHeadDim},
                                    query.options().dtype(torch::kFloat32));
    auto partial_stats =
        torch::empty({splits, rows, num_heads, 2}, partial_out.options());
    const dim3 split_grid(grid.x, grid.y, splits);
    qwen4_qsa_sparse_attention_kernel<scalar_t, true>
        <<<split_grid, block, 0, stream>>>(query.data_ptr<scalar_t>(),
                                           key.data_ptr<scalar_t>(),
                                           value.data_ptr<scalar_t>(),
                                           indices.data_ptr<int64_t>(),
                                           valid.data_ptr<bool>(),
                                           nullptr,
                                           width,
                                           num_heads,
                                           num_kv_heads,
                                           scale,
                                           split_width,
                                           partial_out.data_ptr<float>(),
                                           partial_stats.data_ptr<float>());
    check_musa_kernel_launch("qwen4_qsa_sparse_attention_split");
    qwen4_qsa_reduce_decode_kernel<scalar_t>
        <<<rows * num_heads, kHeadDim, 0, stream>>>(
            partial_out.data_ptr<float>(),
            partial_stats.data_ptr<float>(),
            out.data_ptr<scalar_t>(),
            rows * num_heads,
            splits);
  } else {
    qwen4_qsa_sparse_attention_kernel<scalar_t, false>
        <<<grid, block, 0, stream>>>(query.data_ptr<scalar_t>(),
                                     key.data_ptr<scalar_t>(),
                                     value.data_ptr<scalar_t>(),
                                     indices.data_ptr<int64_t>(),
                                     valid.data_ptr<bool>(),
                                     out.data_ptr<scalar_t>(),
                                     width,
                                     num_heads,
                                     num_kv_heads,
                                     scale,
                                     static_cast<int32_t>(width),
                                     nullptr,
                                     nullptr);
  }
  check_musa_kernel_launch("qwen4_qsa_sparse_attention");
}

// The slot mapping owns physical page placement for both K/V and index keys.
template <typename ScalarT>
__global__ void scatter_qwen4_index_rows_kernel(
    const ScalarT* __restrict__ keys,
    const int32_t* __restrict__ slots,
    ScalarT* __restrict__ cache,
    int64_t width,
    int64_t stride,
    int64_t cache_stride,
    const int32_t* positions,
    int64_t position_axis_stride) {
  const int64_t row = blockIdx.x;
  const int64_t slot = slots[row];
  if (slot < 0) {
    return;
  }
  for (int64_t col = threadIdx.x; col < width; col += blockDim.x) {
    cache[slot * cache_stride + col] = keys[row * stride + col];
  }
  if (positions != nullptr && threadIdx.x < 3) {
    auto* cached_positions =
        reinterpret_cast<int32_t*>(cache + slot * cache_stride + width);
    cached_positions[threadIdx.x] =
        positions[row + threadIdx.x * position_axis_stride];
  }
}

template <typename ScalarT>
void launch_qwen4_index_scatter(const torch::Tensor& keys,
                                const torch::Tensor& slots,
                                const torch::Tensor& cache,
                                const torch::Tensor& positions) {
  scatter_qwen4_index_rows_kernel<ScalarT>
      <<<keys.size(0), 128, 0, current_musa_stream(keys.device())>>>(
          keys.data_ptr<ScalarT>(),
          slots.data_ptr<int32_t>(),
          cache.data_ptr<ScalarT>(),
          keys.size(1),
          keys.stride(0),
          cache.size(3),
          positions.defined() ? positions.data_ptr<int32_t>() : nullptr,
          positions.defined() && positions.dim() == 2 ? positions.stride(0)
                                                      : 0);
}

// Expand selected logical groups directly into physical token slots. The
// attention kernel receives the same order and causal mask as before.
template <typename IndexT>
__global__ void qwen4_qsa_expand_prefill_indices_kernel(
    const int64_t* __restrict__ groups,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ block_table,
    IndexT* __restrict__ output,
    bool* __restrict__ valid,
    int32_t budget,
    int32_t width,
    int32_t page_size,
    int32_t group_size) {
  const int32_t row = blockIdx.x;
  const int32_t logical_position = positions[row];
  const int32_t selected_width = budget * group_size;
  const int64_t start = static_cast<int64_t>(row) * width;
  const int32_t tail = logical_position % group_size;
  const int32_t current_group_start = logical_position - tail;

  for (int32_t i = threadIdx.x; i < width; i += blockDim.x) {
    const bool from_topk = i < selected_width;
    int32_t token = current_group_start + i - selected_width;
    bool visible = tail < group_size - 1 && token <= logical_position;
    if (from_topk) {
      const int32_t group =
          groups[static_cast<int64_t>(row) * budget + i / group_size];
      const int32_t begin = group * group_size;
      token = begin + i % group_size;
      visible = begin + group_size - 1 <= logical_position;
    }
    if (visible && block_table != nullptr) {
      token = max(
          0, block_table[token / page_size] * page_size + token % page_size);
    }
    if constexpr (sizeof(IndexT) == sizeof(int32_t)) {
      // MATE uses signed physical slots and reads -1 as masked.
      output[start + i] = visible ? token : -1;
    } else {
      valid[start + i] = visible;
      output[start + i] = visible ? token : 0;
    }
  }
}

constexpr int32_t kQwen4IndexHeads = 4;

__global__ void qwen4_qsa_reduce_prefill_scores_kernel(
    const float* __restrict__ input,
    const int64_t* __restrict__ positions,
    float* __restrict__ output,
    int32_t groups,
    int32_t group_size) {
  const int32_t row = blockIdx.y;
  const int32_t group = blockIdx.x * blockDim.x + threadIdx.x;
  if (group >= groups) {
    return;
  }
  const int32_t result_slot = row * groups + group;
  if ((group + 1) * group_size - 1 > positions[row]) {
    output[result_slot] = -INFINITY;
    return;
  }
  const float* src = input + row * kQwen4IndexHeads * groups + group;
  // Preserve torch::sum's addition order for the four index heads.
  float score = 0.0f;
#pragma unroll
  for (int32_t head = 0; head < kQwen4IndexHeads; ++head) {
    const float value = src[head * groups];
    score += value < 0.0f ? 0.0f : value;
  }
  output[result_slot] = score;
}

template <typename ScalarT, int32_t kIndexHeadDim>
__global__ void qwen4_qsa_paged_index_score_kernel(
    const ScalarT* __restrict__ index_query,
    const ScalarT* __restrict__ index_cache,
    const int32_t* __restrict__ block_table,
    const int64_t* __restrict__ query_positions,
    float* __restrict__ scores,
    int64_t num_seqs,
    int64_t width,
    int64_t index_heads,
    int64_t groups,
    int64_t max_blocks,
    int64_t page_size,
    int32_t group_size,
    int64_t cache_stride) {
  // Each block processes one (seq, group_tile) across all `width` query rows of
  // that seq. 1 warp (32 lanes) per group, 4 warps (4 groups) per block => 128
  // threads/block.
  constexpr int32_t kWarpsPerBlock = 4;
  constexpr int32_t kDimsPerLane = kIndexHeadDim / kWarpSize;  // 128 / 32 = 4
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % kWarpSize;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / kWarpSize;
  const int64_t g = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
  const int64_t seq = static_cast<int64_t>(blockIdx.y);
  if (g >= groups || seq >= num_seqs) {
    return;
  }

  const int64_t group_end = (g + 1) * group_size - 1;
  // Early exit if group_end is past the last query position in this sequence!
  const int64_t max_q_pos = query_positions[seq * width + (width - 1)];
  if (group_end > max_q_pos) {
    if (lane == 0) {
      for (int64_t w = 0; w < width; ++w) {
        scores[(seq * width + w) * groups + g] = -INFINITY;
      }
    }
    return;
  }

  const int64_t logical_page = group_end / page_size;
  const int64_t page_off = group_end % page_size;
  const int64_t clamped_page = min(logical_page, max_blocks - 1);
  const int64_t phys_page =
      static_cast<int64_t>(block_table[seq * max_blocks + clamped_page]);
  const int64_t slot =
      max(static_cast<int64_t>(0), phys_page * page_size + page_off);
  const ScalarT* k_ptr =
      index_cache + slot * cache_stride + lane * kDimsPerLane;

  float k_reg[kDimsPerLane];
#pragma unroll
  for (int32_t d = 0; d < kDimsPerLane; ++d) {
    k_reg[d] = musa_convert_to_float(k_ptr[d]);
  }

  for (int64_t w = 0; w < width; ++w) {
    const int64_t row = seq * width + w;
    const int64_t q_pos = query_positions[row];
    if (group_end > q_pos) {
      if (lane == 0) {
        scores[row * groups + g] = -INFINITY;
      }
      continue;
    }
    float total_score = 0.0f;
    for (int64_t h = 0; h < index_heads; ++h) {
      const ScalarT* q_ptr = index_query +
                             (row * index_heads + h) * kIndexHeadDim +
                             lane * kDimsPerLane;
      float dot = 0.0f;
#pragma unroll
      for (int32_t d = 0; d < kDimsPerLane; ++d) {
        dot += musa_convert_to_float(q_ptr[d]) * k_reg[d];
      }
#pragma unroll
      for (int32_t off = kWarpSize / 2; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffU, dot, off, kWarpSize);
      }
      if (dot > 0.0f) {
        total_score += dot;
      }
    }
    if (lane == 0) {
      scores[row * groups + g] = total_score;
    }
  }
}

__global__ void qwen4_qsa_expand_decode_indices_kernel(
    const int64_t* __restrict__ selected_groups,
    const int64_t* __restrict__ query_positions,
    const bool* __restrict__ valid_rows,
    const int32_t* __restrict__ block_table,
    int64_t* __restrict__ out_ids,
    bool* __restrict__ out_valid,
    int64_t width_per_seq,
    int64_t max_blocks,
    int32_t budget,
    int32_t out_width,
    int32_t page_size,
    int32_t group_size) {
  const int64_t row = blockIdx.x;
  const int64_t seq = row / width_per_seq;
  const bool row_valid = valid_rows[row];
  const int64_t q_pos = query_positions[row];
  const int32_t selected_width = budget * group_size;
  const int64_t start = row * out_width;
  const int64_t tail_off = q_pos >= 0 ? (q_pos % group_size) : 0;
  const int64_t group_start = q_pos >= 0 ? (q_pos - tail_off) : 0;
  const int32_t* seq_table = block_table + seq * max_blocks;

  for (int32_t i = threadIdx.x; i < out_width; i += blockDim.x) {
    bool visible = false;
    int64_t token = 0;
    if (row_valid && q_pos >= 0) {
      if (i < selected_width) {
        const int64_t g = selected_groups[row * budget + i / group_size];
        const int64_t g_begin = g * group_size;
        token = g_begin + (i % group_size);
        visible = (g_begin + group_size - 1) <= q_pos;
      } else {
        token = group_start + (i - selected_width);
        visible = (tail_off < group_size - 1) && (token <= q_pos);
      }
      if (visible) {
        const int64_t logical_page = min(token / page_size, max_blocks - 1);
        const int64_t phys_page = static_cast<int64_t>(seq_table[logical_page]);
        token = max(static_cast<int64_t>(0),
                    phys_page * page_size + (token % page_size));
      } else {
        token = 0;
      }
    }
    out_valid[start + i] = visible;
    out_ids[start + i] = token;
  }
}

}  // namespace

void scatter_qwen4_index_rows(const torch::Tensor& keys,
                              const torch::Tensor& slots,
                              const torch::Tensor& cache,
                              const torch::Tensor& positions) {
  CHECK_EQ(keys.dim(), 2);
  CHECK_EQ(keys.stride(1), 1);
  CHECK_EQ(cache.dim(), 4);
  CHECK_EQ(cache.size(2), 1);
  CHECK_GE(cache.size(3), keys.size(1));
  if (positions.defined()) {
    CHECK_EQ(keys.size(1) % 2, 0);
    CHECK_EQ(cache.size(3), keys.size(1) + 6);
    CHECK_EQ(positions.scalar_type(), torch::kInt32);
    CHECK(positions.is_contiguous());
    CHECK(positions.dim() == 1 ||
          (positions.dim() == 2 && positions.size(0) == 3));
    CHECK_EQ(positions.size(-1), keys.size(0));
  }
  CHECK_EQ(cache.scalar_type(), keys.scalar_type());
  CHECK(cache.is_contiguous());
  CHECK_EQ(slots.scalar_type(), torch::kInt32);
  CHECK(slots.is_contiguous());
  CHECK_EQ(slots.numel(), keys.size(0));
  if (keys.size(0) == 0) {
    return;
  }
  const XLLMDeviceGuard device_guard(keys.device());
  if (keys.scalar_type() == torch::kBFloat16) {
    launch_qwen4_index_scatter<at::BFloat16>(keys, slots, cache, positions);
  } else {
    CHECK_EQ(keys.scalar_type(), torch::kFloat16);
    launch_qwen4_index_scatter<at::Half>(keys, slots, cache, positions);
  }
  check_musa_kernel_launch("scatter_qwen4_index_rows");
}

std::tuple<torch::Tensor, torch::Tensor> qwen4_qsa_expand_prefill_indices(
    const torch::Tensor& groups,
    const torch::Tensor& row_positions,
    const torch::Tensor& block_table,
    int64_t page_size,
    int32_t group_size,
    bool pack_for_mate) {
  CHECK_EQ(groups.dim(), 2);
  CHECK_EQ(groups.size(0), row_positions.numel());
  CHECK_EQ(groups.scalar_type(), torch::kLong);
  CHECK_EQ(row_positions.scalar_type(), torch::kLong);
  CHECK(groups.is_contiguous());
  CHECK(row_positions.is_contiguous());
  if (block_table.defined()) {
    CHECK_EQ(block_table.dim(), 1);
    CHECK_EQ(block_table.scalar_type(), torch::kInt32);
    CHECK(block_table.is_contiguous());
    CHECK_GT(page_size, 0);
  }

  const int64_t rows = groups.size(0);
  const int64_t budget = groups.size(1);
  const int64_t width = (budget + 1) * group_size - 1;
  auto ids = torch::empty(
      {rows, width},
      groups.options().dtype(pack_for_mate ? torch::kInt32 : torch::kLong));
  torch::Tensor valid;
  const XLLMDeviceGuard device_guard(groups.device());
  const auto launch = [&](auto* data, bool* mask) {
    using IndexT = std::remove_pointer_t<decltype(data)>;
    qwen4_qsa_expand_prefill_indices_kernel<IndexT>
        <<<rows, 256, 0, current_musa_stream(groups.device())>>>(
            groups.data_ptr<int64_t>(),
            row_positions.data_ptr<int64_t>(),
            block_table.defined() ? block_table.data_ptr<int32_t>() : nullptr,
            data,
            mask,
            budget,
            width,
            page_size,
            group_size);
  };
  if (pack_for_mate) {
    launch(ids.data_ptr<int32_t>(), nullptr);
  } else {
    valid = torch::empty({rows, width}, groups.options().dtype(torch::kBool));
    launch(ids.data_ptr<int64_t>(), valid.data_ptr<bool>());
  }
  check_musa_kernel_launch("qwen4_qsa_expand_prefill_indices");
  return {ids, valid};
}

torch::Tensor qwen4_qsa_sparse_attention(const torch::Tensor& query,
                                         const torch::Tensor& key,
                                         const torch::Tensor& value,
                                         const torch::Tensor& indices,
                                         const torch::Tensor& valid,
                                         double scale) {
  CHECK(query.dim() == 3 && key.dim() == 3 && value.dim() == 3)
      << "Qwen4 QSA sparse attention expects [rows, heads, head_dim]";
  CHECK_EQ(indices.dim(), 2) << "indices must be [rows, width]";
  CHECK_EQ(valid.dim(), 2) << "valid must be [rows, width]";
  CHECK_EQ(indices.size(0), query.size(0));
  CHECK_EQ(valid.size(0), query.size(0));
  CHECK_EQ(valid.size(1), indices.size(1));
  CHECK_EQ(query.size(1) % key.size(1), 0)
      << "query heads must divide evenly across KV heads";
  CHECK_EQ(query.size(2), kHeadDim);
  CHECK(query.scalar_type() == key.scalar_type() &&
        query.scalar_type() == value.scalar_type());

  const XLLMDeviceGuard device_guard(query.device());
  const auto q = query.contiguous();
  const auto k = key.contiguous();
  const auto v = value.contiguous();
  const auto idx = indices.contiguous();
  const auto msk = valid.contiguous();
  auto out = torch::empty_like(q);
  if (q.scalar_type() == torch::kBFloat16) {
    launch_qwen4_qsa_sparse_attention<at::BFloat16>(
        q, k, v, idx, msk, out, static_cast<float>(scale));
  } else if (q.scalar_type() == torch::kFloat16) {
    launch_qwen4_qsa_sparse_attention<at::Half>(
        q, k, v, idx, msk, out, static_cast<float>(scale));
  } else {
    LOG(FATAL) << "Qwen4 QSA sparse attention supports BF16 and FP16, got "
               << q.scalar_type();
  }
  return out;
}

torch::Tensor qwen4_qsa_reduce_prefill_scores(
    const torch::Tensor& head_scores,
    const torch::Tensor& query_positions,
    int32_t group_size) {
  CHECK_EQ(head_scores.dim(), 3);
  CHECK_EQ(head_scores.size(1), kQwen4IndexHeads);
  CHECK_EQ(head_scores.scalar_type(), torch::kFloat32);
  CHECK(head_scores.is_contiguous());
  CHECK_EQ(query_positions.numel(), head_scores.size(0));
  CHECK_EQ(query_positions.scalar_type(), torch::kLong);
  CHECK(query_positions.is_contiguous());
  const int32_t rows = static_cast<int32_t>(head_scores.size(0));
  const int32_t groups = static_cast<int32_t>(head_scores.size(2));
  auto output = torch::empty({rows, groups}, head_scores.options());
  if (rows == 0 || groups == 0) {
    return output;
  }
  constexpr int32_t kThreads = 256;
  const dim3 grid((groups + kThreads - 1) / kThreads, rows);
  const XLLMDeviceGuard device_guard(output.device());
  qwen4_qsa_reduce_prefill_scores_kernel<<<grid,
                                           kThreads,
                                           0,
                                           current_musa_stream(
                                               output.device())>>>(
      head_scores.data_ptr<float>(),
      query_positions.data_ptr<int64_t>(),
      output.data_ptr<float>(),
      groups,
      group_size);
  check_musa_kernel_launch("qwen4_qsa_reduce_prefill_scores");
  return output;
}

torch::Tensor qwen4_qsa_paged_index_score(const torch::Tensor& index_query,
                                          const torch::Tensor& index_cache,
                                          const torch::Tensor& block_table,
                                          const torch::Tensor& query_positions,
                                          int64_t width,
                                          int64_t groups,
                                          int64_t page_size,
                                          int32_t group_size,
                                          int64_t index_head_dim) {
  CHECK_EQ(index_query.dim(), 3);
  CHECK_EQ(index_head_dim, 128);
  CHECK_EQ(index_query.size(2), index_head_dim);
  CHECK(index_query.is_contiguous());
  CHECK(index_cache.is_contiguous());
  CHECK(block_table.is_contiguous());
  CHECK(query_positions.is_contiguous());
  const int64_t rows = index_query.size(0);
  const int64_t index_heads = index_query.size(1);
  const int64_t num_seqs = block_table.size(0);
  const int64_t max_blocks = block_table.size(1);
  CHECK_EQ(rows, num_seqs * width);
  const int64_t cache_stride = index_cache.size(3);
  auto scores = torch::empty({rows, groups},
                             index_query.options().dtype(torch::kFloat32));
  if (rows == 0 || groups == 0) {
    return scores;
  }
  const XLLMDeviceGuard device_guard(index_query.device());
  constexpr int32_t kWarpsPerBlock = 4;
  const dim3 grid(
      static_cast<unsigned>((groups + kWarpsPerBlock - 1) / kWarpsPerBlock),
      static_cast<unsigned>(num_seqs));
  const dim3 block(static_cast<unsigned>(kWarpSize * kWarpsPerBlock));
  const musaStream_t stream = current_musa_stream(index_query.device());
  if (index_query.scalar_type() == torch::kBFloat16) {
    qwen4_qsa_paged_index_score_kernel<at::BFloat16, 128>
        <<<grid, block, 0, stream>>>(index_query.data_ptr<at::BFloat16>(),
                                     index_cache.data_ptr<at::BFloat16>(),
                                     block_table.data_ptr<int32_t>(),
                                     query_positions.data_ptr<int64_t>(),
                                     scores.data_ptr<float>(),
                                     num_seqs,
                                     width,
                                     index_heads,
                                     groups,
                                     max_blocks,
                                     page_size,
                                     group_size,
                                     cache_stride);
  } else {
    CHECK_EQ(index_query.scalar_type(), torch::kFloat16);
    qwen4_qsa_paged_index_score_kernel<at::Half, 128>
        <<<grid, block, 0, stream>>>(index_query.data_ptr<at::Half>(),
                                     index_cache.data_ptr<at::Half>(),
                                     block_table.data_ptr<int32_t>(),
                                     query_positions.data_ptr<int64_t>(),
                                     scores.data_ptr<float>(),
                                     num_seqs,
                                     width,
                                     index_heads,
                                     groups,
                                     max_blocks,
                                     page_size,
                                     group_size,
                                     cache_stride);
  }
  check_musa_kernel_launch("qwen4_qsa_paged_index_score");
  return scores;
}

std::tuple<torch::Tensor, torch::Tensor> qwen4_qsa_expand_decode_indices(
    const torch::Tensor& selected_groups,
    const torch::Tensor& query_positions,
    const torch::Tensor& valid_rows,
    const torch::Tensor& block_table,
    int64_t width,
    int64_t page_size,
    int32_t group_size) {
  CHECK_EQ(selected_groups.dim(), 2);
  CHECK(selected_groups.is_contiguous());
  CHECK(query_positions.is_contiguous());
  CHECK(valid_rows.is_contiguous());
  CHECK(block_table.is_contiguous());
  const int64_t rows = selected_groups.size(0);
  const int64_t budget = selected_groups.size(1);
  const int64_t out_width = (budget + 1) * group_size - 1;
  auto ids = torch::empty({rows, out_width}, selected_groups.options());
  auto valid = torch::empty({rows, out_width},
                            selected_groups.options().dtype(torch::kBool));
  if (rows == 0) {
    return {ids, valid};
  }
  const XLLMDeviceGuard device_guard(selected_groups.device());
  qwen4_qsa_expand_decode_indices_kernel<<<static_cast<unsigned>(rows),
                                           256,
                                           0,
                                           current_musa_stream(
                                               selected_groups.device())>>>(
      selected_groups.data_ptr<int64_t>(),
      query_positions.data_ptr<int64_t>(),
      valid_rows.data_ptr<bool>(),
      block_table.data_ptr<int32_t>(),
      ids.data_ptr<int64_t>(),
      valid.data_ptr<bool>(),
      width,
      block_table.size(1),
      static_cast<int32_t>(budget),
      static_cast<int32_t>(out_width),
      static_cast<int32_t>(page_size),
      group_size);
  check_musa_kernel_launch("qwen4_qsa_expand_decode_indices");
  return {ids, valid};
}


namespace {

__device__ __forceinline__ float qsa_bf16_to_f(__mt_bfloat16 x) {
  return __bfloat162float(x);
}
__device__ __forceinline__ __mt_bfloat16 qsa_f_to_bf16(float x) {
  return __float2bfloat16_rn(x);
}

// Fused QSA QK-GemmaRMSNorm + partial mRoPE (head_dim=256, rotary_dim=64) +
// contiguous Q/K/V extraction directly from qkv_proj output [M, 2*q_size+2*kv_size].
// Grid: (num_q_heads + 2*num_kv_heads, M), Block: 32 (1 warp per head).
template <typename PosT>
__global__ void qwen4_qsa_qknorm_mrope_vcopy_bf16_kernel(
    const __mt_bfloat16* __restrict__ qkv,
    const __mt_bfloat16* __restrict__ q_weight,
    const __mt_bfloat16* __restrict__ k_weight,
    const PosT* __restrict__ positions,
    const __mt_bfloat16* __restrict__ cos_sin,
    __mt_bfloat16* __restrict__ q_out,
    __mt_bfloat16* __restrict__ k_out,
    __mt_bfloat16* __restrict__ v_out,
    int64_t qkv_stride,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t pos_axis_stride,
    int64_t pos_tok_stride,
    bool is_mrope,
    bool interleaved,
    int32_t t_sec,
    int32_t h_sec,
    int32_t w_sec,
    float eps) {
  const int64_t h = static_cast<int64_t>(blockIdx.x);
  const int64_t t = static_cast<int64_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int64_t q_size = num_q_heads * 256;
  const int64_t kv_size = num_kv_heads * 256;

  if (h >= num_q_heads + num_kv_heads) {
    const int64_t vh = h - num_q_heads - num_kv_heads;
    const __mt_bfloat16* src =
        qkv + t * qkv_stride + 2 * q_size + kv_size + vh * 256;
    __mt_bfloat16* dst = v_out + (t * num_kv_heads + vh) * 256;
    reinterpret_cast<uint4*>(dst)[lane] =
        reinterpret_cast<const uint4*>(src)[lane];
    return;
  }

  const bool is_k = (h >= num_q_heads);
  const int64_t local_h = is_k ? (h - num_q_heads) : h;
  const __mt_bfloat16* src =
      is_k ? (qkv + t * qkv_stride + 2 * q_size + local_h * 256)
           : (qkv + t * qkv_stride + local_h * 256);
  const __mt_bfloat16* w_ptr = is_k ? k_weight : q_weight;
  __mt_bfloat16* dst = is_k ? (k_out + (t * num_kv_heads + local_h) * 256)
                            : (q_out + (t * num_q_heads + local_h) * 256);

  float x[8];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = qsa_bf16_to_f(src[lane + i * 32]);
    x[i] = v;
    sq += v * v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  const float inv = rsqrtf(sq * (1.0f / 256.0f) + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float w = 1.0f + qsa_bf16_to_f(w_ptr[lane + i * 32]);
    x[i] = x[i] * inv * w;
  }

  int64_t axis = 0;
  if (is_mrope) {
    if (interleaved) {
      const int32_t phase = lane % 3;
      if (phase == 1 && lane < h_sec * 3) {
        axis = 1;
      } else if (phase == 2 && lane < w_sec * 3) {
        axis = 2;
      }
    } else if (lane >= t_sec + h_sec) {
      axis = 2;
    } else if (lane >= t_sec) {
      axis = 1;
    }
  }
  const int64_t pos = static_cast<int64_t>(
      positions[axis * pos_axis_stride + t * pos_tok_stride]);
  const float c = qsa_bf16_to_f(cos_sin[pos * 64 + lane]);
  const float s = qsa_bf16_to_f(cos_sin[pos * 64 + 32 + lane]);
  const float x0 = x[0];
  const float x1 = x[1];
  x[0] = x0 * c - x1 * s;
  x[1] = x1 * c + x0 * s;

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    dst[lane + i * 32] = qsa_f_to_bf16(x[i]);
  }
}

}  // namespace

void qwen4_qsa_fused_qknorm_mrope_vcopy(
    const torch::Tensor& qkv,
    const torch::Tensor& q_weight,
    const torch::Tensor& k_weight,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin_cache,
    torch::Tensor& q_out,
    torch::Tensor& k_out,
    torch::Tensor& v_out,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    const std::vector<int64_t>& mrope_section,
    bool interleaved,
    double eps) {
  const int64_t tokens = qkv.size(0);
  if (tokens == 0) {
    return;
  }
  const XLLMDeviceGuard device_guard(qkv.device());
  const musaStream_t stream = current_musa_stream(qkv.device());
  const bool is_mrope = !mrope_section.empty() && positions.dim() == 2;
  const int64_t pos_axis_stride = is_mrope ? positions.stride(0) : 0;
  const int64_t pos_tok_stride = is_mrope ? positions.stride(1) : positions.stride(0);
  const int32_t t_sec = is_mrope ? static_cast<int32_t>(mrope_section[0]) : 0;
  const int32_t h_sec = is_mrope ? static_cast<int32_t>(mrope_section[1]) : 0;
  const int32_t w_sec = is_mrope ? static_cast<int32_t>(mrope_section[2]) : 0;
  const dim3 grid(static_cast<unsigned>(num_q_heads + 2 * num_kv_heads),
                  static_cast<unsigned>(tokens));
  const auto* qkv_ptr = reinterpret_cast<const __mt_bfloat16*>(qkv.data_ptr<at::BFloat16>());
  const auto* qw_ptr = reinterpret_cast<const __mt_bfloat16*>(q_weight.data_ptr<at::BFloat16>());
  const auto* kw_ptr = reinterpret_cast<const __mt_bfloat16*>(k_weight.data_ptr<at::BFloat16>());
  const auto* cs_ptr = reinterpret_cast<const __mt_bfloat16*>(cos_sin_cache.data_ptr<at::BFloat16>());
  auto* qo_ptr = reinterpret_cast<__mt_bfloat16*>(q_out.data_ptr<at::BFloat16>());
  auto* ko_ptr = reinterpret_cast<__mt_bfloat16*>(k_out.data_ptr<at::BFloat16>());
  auto* vo_ptr = reinterpret_cast<__mt_bfloat16*>(v_out.data_ptr<at::BFloat16>());
  if (positions.scalar_type() == torch::kInt32) {
    qwen4_qsa_qknorm_mrope_vcopy_bf16_kernel<int32_t><<<grid, 32, 0, stream>>>(
        qkv_ptr, qw_ptr, kw_ptr, positions.data_ptr<int32_t>(), cs_ptr,
        qo_ptr, ko_ptr, vo_ptr, qkv.stride(0), num_q_heads, num_kv_heads,
        pos_axis_stride, pos_tok_stride, is_mrope, interleaved,
        t_sec, h_sec, w_sec, static_cast<float>(eps));
  } else {
    qwen4_qsa_qknorm_mrope_vcopy_bf16_kernel<int64_t><<<grid, 32, 0, stream>>>(
        qkv_ptr, qw_ptr, kw_ptr, positions.data_ptr<int64_t>(), cs_ptr,
        qo_ptr, ko_ptr, vo_ptr, qkv.stride(0), num_q_heads, num_kv_heads,
        pos_axis_stride, pos_tok_stride, is_mrope, interleaved,
        t_sec, h_sec, w_sec, static_cast<float>(eps));
  }
  check_musa_kernel_launch("qwen4_qsa_qknorm_mrope_vcopy_bf16");
}

}  // namespace xllm::kernel::musa
