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


constexpr float kQsaLog2E = 1.4426950408889634074f;

// Shared-memory K/V GQA-8 + uint4 vectorized 2-tokens/warp sparse attention
// (BF16, head_dim=256, repeat=8). Cuts HBM K/V traffic 8x across the 8 query
// heads sharing each KV head and uses hardware exp2f in log2 space.
template <bool kSplit, bool kPackedInt32, int32_t kTile = 16, int32_t kRepeat = 8>
__global__ void qwen4_qsa_sparse_attention_smem2tok_bf16_kernel(
    const __mt_bfloat16* __restrict__ query,
    const __mt_bfloat16* __restrict__ key,
    const __mt_bfloat16* __restrict__ value,
    const int64_t* __restrict__ indices64,
    const bool* __restrict__ valid_mask,
    const int32_t* __restrict__ packed_ids32,
    __mt_bfloat16* __restrict__ out,
    int64_t width,
    int64_t num_heads,
    int64_t num_kv_heads,
    float scale_log2,
    int32_t split_width,
    float* __restrict__ split_out,
    float* __restrict__ split_stats) {
  const int64_t row = blockIdx.x;
  const int64_t kv_head = blockIdx.y;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int64_t head = kv_head * kRepeat + warp;
  const int32_t group = lane >> 4;
  const int32_t sublane = lane & 15;
  const int32_t d0 = sublane * 8;
  const int32_t d1 = 128 + sublane * 8;

  __shared__ uint4 s_K[kTile][32];
  __shared__ uint4 s_V[kTile][32];
  __shared__ uint8_t s_valid[kTile];

  const __mt_bfloat16* q_base = query + (row * num_heads + head) * kHeadDim;
  const uint4 qr0 = *reinterpret_cast<const uint4*>(q_base + d0);
  const uint4 qr1 = *reinterpret_cast<const uint4*>(q_base + d1);
  const __mt_bfloat162* q2_0 = reinterpret_cast<const __mt_bfloat162*>(&qr0);
  const __mt_bfloat162* q2_1 = reinterpret_cast<const __mt_bfloat162*>(&qr1);
  float q_reg[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    q_reg[2 * i] = __low2float(q2_0[i]);
    q_reg[2 * i + 1] = __high2float(q2_0[i]);
    q_reg[8 + 2 * i] = __low2float(q2_1[i]);
    q_reg[9 + 2 * i] = __high2float(q2_1[i]);
  }

  float acc[16] = {};
  float running_max = -INFINITY;
  float running_sum = 0.0f;

  const int64_t* idx64_row = kPackedInt32 ? nullptr : (indices64 + row * width);
  const bool* val_row = kPackedInt32 ? nullptr : (valid_mask + row * width);
  const int32_t* id32_row = kPackedInt32 ? (packed_ids32 + row * width) : nullptr;
  const int64_t begin =
      kSplit ? static_cast<int64_t>(blockIdx.z) * split_width : 0;
  const int64_t end = kSplit ? min(begin + split_width, width) : width;

  for (int64_t start = begin; start < end; start += kTile) {
#pragma unroll
    for (int32_t it = 0; it < kTile / kRepeat; ++it) {
      const int32_t t = it * kRepeat + warp;
      const int64_t j = start + t;
      bool v = false;
      int64_t tok = 0;
      if (j < end) {
        if constexpr (kPackedInt32) {
          const int32_t p = id32_row[j];
          v = (p >= 0);
          tok = static_cast<int64_t>(p);
        } else {
          v = val_row[j];
          if (v) {
            tok = idx64_row[j];
          }
        }
      }
      if (lane == 0) {
        s_valid[t] = v ? 1 : 0;
      }
      if (v) {
        const int64_t kv_base =
            (tok * num_kv_heads + kv_head) * kHeadDim + lane * 8;
        s_K[t][lane] = *reinterpret_cast<const uint4*>(key + kv_base);
        s_V[t][lane] = *reinterpret_cast<const uint4*>(value + kv_base);
      }
    }
    __syncthreads();

#pragma unroll
    for (int32_t t2 = 0; t2 < kTile; t2 += 2) {
      const int32_t t = t2 + group;
      const bool v = s_valid[t] != 0;
      float partial = 0.0f;
      if (v) {
        const uint4 kr0 = s_K[t][sublane];
        const uint4 kr1 = s_K[t][16 + sublane];
        const __mt_bfloat162* k2_0 =
            reinterpret_cast<const __mt_bfloat162*>(&kr0);
        const __mt_bfloat162* k2_1 =
            reinterpret_cast<const __mt_bfloat162*>(&kr1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          partial = fmaf(q_reg[2 * i], __low2float(k2_0[i]), partial);
          partial = fmaf(q_reg[2 * i + 1], __high2float(k2_0[i]), partial);
          partial = fmaf(q_reg[8 + 2 * i], __low2float(k2_1[i]), partial);
          partial = fmaf(q_reg[9 + 2 * i], __high2float(k2_1[i]), partial);
        }
      }
#pragma unroll
      for (int32_t off = 8; off > 0; off >>= 1) {
        partial += __shfl_xor_sync(0xffffffffu, partial, off, 32);
      }
      if (v) {
        const float score = partial * scale_log2;
        const float delta = score - running_max;
        const float factor = exp2f(-fabsf(delta));
        const float correction = delta > 0.0f ? factor : 1.0f;
        const float prob = delta > 0.0f ? 1.0f : factor;
        running_sum = running_sum * correction + prob;
        running_max = fmaxf(running_max, score);
        const uint4 vr0 = s_V[t][sublane];
        const uint4 vr1 = s_V[t][16 + sublane];
        const __mt_bfloat162* v2_0 =
            reinterpret_cast<const __mt_bfloat162*>(&vr0);
        const __mt_bfloat162* v2_1 =
            reinterpret_cast<const __mt_bfloat162*>(&vr1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc[2 * i] = fmaf(prob, __low2float(v2_0[i]), acc[2 * i] * correction);
          acc[2 * i + 1] =
              fmaf(prob, __high2float(v2_0[i]), acc[2 * i + 1] * correction);
          acc[8 + 2 * i] =
              fmaf(prob, __low2float(v2_1[i]), acc[8 + 2 * i] * correction);
          acc[9 + 2 * i] =
              fmaf(prob, __high2float(v2_1[i]), acc[9 + 2 * i] * correction);
        }
      }
    }
    __syncthreads();
  }

  const float other_max = __shfl_xor_sync(0xffffffffu, running_max, 16, 32);
  const float max_score = fmaxf(running_max, other_max);
  const float merge_scale =
      running_sum > 0.0f ? exp2f(running_max - max_score) : 0.0f;
  running_sum *= merge_scale;
  running_sum += __shfl_xor_sync(0xffffffffu, running_sum, 16, 32);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    acc[i] *= merge_scale;
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 16, 32);
  }
  if (group != 0) {
    return;
  }

  if constexpr (kSplit) {
    const int64_t row_head = (blockIdx.z * gridDim.x + row) * num_heads + head;
    if (lane == 0) {
      split_stats[row_head * 2] = max_score;
      split_stats[row_head * 2 + 1] = running_sum;
    }
    float* op = split_out + row_head * kHeadDim;
    *reinterpret_cast<float4*>(op + d0) =
        make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(op + d0 + 4) =
        make_float4(acc[4], acc[5], acc[6], acc[7]);
    *reinterpret_cast<float4*>(op + d1) =
        make_float4(acc[8], acc[9], acc[10], acc[11]);
    *reinterpret_cast<float4*>(op + d1 + 4) =
        make_float4(acc[12], acc[13], acc[14], acc[15]);
    return;
  }
  const float inv = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
  uint4 o0, o1;
  __mt_bfloat162* p0 = reinterpret_cast<__mt_bfloat162*>(&o0);
  __mt_bfloat162* p1 = reinterpret_cast<__mt_bfloat162*>(&o1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p0[i] = __floats2bfloat162_rn(acc[2 * i] * inv, acc[2 * i + 1] * inv);
    p1[i] = __floats2bfloat162_rn(acc[8 + 2 * i] * inv, acc[9 + 2 * i] * inv);
  }
  __mt_bfloat16* op = out + (row * num_heads + head) * kHeadDim;
  *reinterpret_cast<uint4*>(op + d0) = o0;
  *reinterpret_cast<uint4*>(op + d1) = o1;
}

__global__ void qwen4_qsa_reduce_decode_log2_bf16_kernel(
    const float* __restrict__ accum,
    const float* __restrict__ stats,
    __mt_bfloat16* __restrict__ out,
    int64_t rows_heads,
    int32_t splits) {
  const int64_t b = blockIdx.x;
  const int32_t d = threadIdx.x;
  __shared__ float weights[kWarpSize];
  if (d < kWarpSize) {
    const int64_t stat_slot = (d * rows_heads + b) * 2;
    const float max_score = d < splits ? stats[stat_slot] : -INFINITY;
    const float sum = d < splits ? stats[stat_slot + 1] : 0.0f;
    float global_max = max_score;
#pragma unroll
    for (int32_t delta = kWarpSize / 2; delta > 0; delta >>= 1) {
      global_max = fmaxf(
          global_max,
          __shfl_xor_sync(0xffffffffU, global_max, delta, kWarpSize));
    }
    const float weight = sum > 0.0f ? exp2f(max_score - global_max) : 0.0f;
    float divisor = sum * weight;
#pragma unroll
    for (int32_t delta = kWarpSize / 2; delta > 0; delta >>= 1) {
      divisor += __shfl_xor_sync(0xffffffffU, divisor, delta, kWarpSize);
    }
    weights[d] = divisor > 0.0f ? weight / divisor : 0.0f;
  }
  __syncthreads();
  float result = 0.0f;
  for (int32_t s = 0; s < splits; ++s) {
    result = fmaf(weights[s], accum[(s * rows_heads + b) * kHeadDim + d], result);
  }
  out[b * kHeadDim + d] = __float2bfloat16_rn(result);
}

template <bool kPackedInt32>
void launch_qwen4_qsa_sparse_attention_smem2tok_bf16(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const int64_t* indices64,
    const bool* valid_mask,
    const int32_t* packed_ids32,
    int64_t width,
    torch::Tensor& out,
    float scale) {
  const int64_t rows = query.size(0);
  const int64_t num_heads = query.size(1);
  const int64_t num_kv_heads = key.size(1);
  const dim3 grid(static_cast<unsigned>(rows),
                  static_cast<unsigned>(num_kv_heads));
  const dim3 block(256);
  const musaStream_t stream = current_musa_stream(query.device());
  const float scale_log2 = scale * kQsaLog2E;

  int32_t split_width = 128;
  if (rows <= 6) {
    split_width = std::max<int32_t>(
        65, static_cast<int32_t>((width + kWarpSize - 1) / kWarpSize));
  } else if (rows <= 24) {
    split_width = 128;
  } else if (rows <= 64) {
    split_width = 256;
  } else {
    split_width = 512;
  }
  const int64_t splits = (width + split_width - 1) / split_width;
  const auto* qp =
      reinterpret_cast<const __mt_bfloat16*>(query.data_ptr<at::BFloat16>());
  const auto* kp =
      reinterpret_cast<const __mt_bfloat16*>(key.data_ptr<at::BFloat16>());
  const auto* vp =
      reinterpret_cast<const __mt_bfloat16*>(value.data_ptr<at::BFloat16>());
  auto* op = reinterpret_cast<__mt_bfloat16*>(out.data_ptr<at::BFloat16>());

  if (rows <= 512 && splits > 1 && splits <= kWarpSize) {
    auto partial_out = torch::empty({splits, rows, num_heads, kHeadDim},
                                    query.options().dtype(torch::kFloat32));
    auto partial_stats =
        torch::empty({splits, rows, num_heads, 2}, partial_out.options());
    const dim3 split_grid(grid.x, grid.y, static_cast<unsigned>(splits));
    qwen4_qsa_sparse_attention_smem2tok_bf16_kernel<true, kPackedInt32, 16, 8>
        <<<split_grid, block, 0, stream>>>(qp,
                                           kp,
                                           vp,
                                           indices64,
                                           valid_mask,
                                           packed_ids32,
                                           nullptr,
                                           width,
                                           num_heads,
                                           num_kv_heads,
                                           scale_log2,
                                           split_width,
                                           partial_out.data_ptr<float>(),
                                           partial_stats.data_ptr<float>());
    check_musa_kernel_launch("qwen4_qsa_sparse_attention_smem2tok_split");
    qwen4_qsa_reduce_decode_log2_bf16_kernel<<<rows * num_heads,
                                               kHeadDim,
                                               0,
                                               stream>>>(
        partial_out.data_ptr<float>(),
        partial_stats.data_ptr<float>(),
        op,
        rows * num_heads,
        static_cast<int32_t>(splits));
  } else {
    qwen4_qsa_sparse_attention_smem2tok_bf16_kernel<false, kPackedInt32, 16, 8>
        <<<grid, block, 0, stream>>>(qp,
                                     kp,
                                     vp,
                                     indices64,
                                     valid_mask,
                                     packed_ids32,
                                     op,
                                     width,
                                     num_heads,
                                     num_kv_heads,
                                     scale_log2,
                                     static_cast<int32_t>(width),
                                     nullptr,
                                     nullptr);
  }
  check_musa_kernel_launch("qwen4_qsa_sparse_attention_smem2tok");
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


// Tiled BF16 paged index score kernel: caches index_query in shared float,
// uses 16 lanes/group (2 groups/warp, 4-head interleaved shuffle), and skips
// out-of-range -INF writes when kFillOob=false.
template <int32_t kGroupsPerBlock, bool kFillOob>
__global__ void qwen4_qsa_paged_index_score_tiled_bf16_kernel(
    const __mt_bfloat16* __restrict__ index_query,
    const __mt_bfloat16* __restrict__ index_cache,
    const int32_t* __restrict__ block_table,
    const int64_t* __restrict__ query_positions,
    float* __restrict__ scores,
    int64_t num_seqs,
    int64_t width,
    int64_t groups,
    int64_t max_blocks,
    int64_t page_size,
    int32_t group_size,
    int64_t cache_stride) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t half = lane >> 4;
  const int32_t sublane = lane & 15;
  const int64_t tile_g = static_cast<int64_t>(blockIdx.x) * kGroupsPerBlock;
  const int64_t seq = static_cast<int64_t>(blockIdx.y);
  if (seq >= num_seqs || tile_g >= groups) {
    return;
  }

  const int64_t first_group_end = (tile_g + 1) * group_size - 1;
  int64_t max_q_pos = query_positions[seq * width];
  for (int64_t w = 1; w < width; ++w) {
    const int64_t qp = query_positions[seq * width + w];
    if (qp > max_q_pos) {
      max_q_pos = qp;
    }
  }
  if (first_group_end > max_q_pos) {
    if constexpr (kFillOob) {
      if (tid < kGroupsPerBlock && tile_g + tid < groups) {
        for (int64_t w = 0; w < width; ++w) {
          scores[(seq * width + w) * groups + tile_g + tid] = -INFINITY;
        }
      }
    }
    return;
  }

  __shared__ float s_Q[4 * 4 * 128];
  __shared__ int64_t s_qpos[4];
  if (tid < width) {
    s_qpos[tid] = query_positions[seq * width + tid];
  }
  const int32_t total_vec4 = static_cast<int32_t>(width) * 4 * 32;
  const uint2* q_src4 =
      reinterpret_cast<const uint2*>(index_query + seq * width * 512);
  float4* q_dst4 = reinterpret_cast<float4*>(s_Q);
  for (int32_t idx = tid; idx < total_vec4; idx += 128) {
    const uint2 v = q_src4[idx];
    const __mt_bfloat162* b2 = reinterpret_cast<const __mt_bfloat162*>(&v);
    q_dst4[idx] = make_float4(__low2float(b2[0]),
                              __high2float(b2[0]),
                              __low2float(b2[1]),
                              __high2float(b2[1]));
  }
  __syncthreads();

  const int32_t* seq_table = block_table + seq * max_blocks;
  for (int32_t g_base = 0; g_base < kGroupsPerBlock; g_base += 8) {
    const int32_t g_local = g_base + warp * 2 + half;
    const int64_t g = tile_g + g_local;
    const int64_t group_end = (g + 1) * group_size - 1;
    const bool g_in_bounds = (g < groups);
    const bool g_live = g_in_bounds && (group_end <= max_q_pos);
    float k0 = 0.0f, k1 = 0.0f, k2f = 0.0f, k3 = 0.0f;
    float k4 = 0.0f, k5 = 0.0f, k6 = 0.0f, k7 = 0.0f;
    if (g_live) {
      const int64_t logical_page = min(group_end / page_size, max_blocks - 1);
      const int64_t page_off = group_end % page_size;
      const int64_t phys_page = static_cast<int64_t>(seq_table[logical_page]);
      const int64_t slot =
          max(static_cast<int64_t>(0), phys_page * page_size + page_off);
      const __mt_bfloat162* k2 = reinterpret_cast<const __mt_bfloat162*>(
          index_cache + slot * cache_stride + sublane * 8);
      k0 = __low2float(k2[0]);
      k1 = __high2float(k2[0]);
      k2f = __low2float(k2[1]);
      k3 = __high2float(k2[1]);
      k4 = __low2float(k2[2]);
      k5 = __high2float(k2[2]);
      k6 = __low2float(k2[3]);
      k7 = __high2float(k2[3]);
    } else if constexpr (kFillOob) {
      if (g_in_bounds && sublane == 0) {
        for (int64_t w = 0; w < width; ++w) {
          scores[(seq * width + w) * groups + g] = -INFINITY;
        }
      }
    }

    // All 32 lanes of the warp remain convergent across the entire w loop so
    // __shfl_xor_sync(0xffffffffu, ...) never executes with exited lanes!
    for (int64_t w = 0; w < width; ++w) {
      const bool w_live = g_live && (group_end <= s_qpos[w]);
      float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (w_live) {
        const float4* qw =
            reinterpret_cast<const float4*>(&s_Q[w * 512 + sublane * 8]);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const float4 qa = qw[h * 32];
          const float4 qb = qw[h * 32 + 1];
          d[h] = fmaf(
              qa.x,
              k0,
              fmaf(qa.y,
                   k1,
                   fmaf(qa.z,
                        k2f,
                        fmaf(qa.w,
                             k3,
                             fmaf(qb.x,
                                  k4,
                                  fmaf(qb.y, k5, fmaf(qb.z, k6, qb.w * k7)))))));
        }
      }
#pragma unroll
      for (int32_t off = 8; off > 0; off >>= 1) {
        d[0] += __shfl_xor_sync(0xffffffffu, d[0], off, 32);
        d[1] += __shfl_xor_sync(0xffffffffu, d[1], off, 32);
        d[2] += __shfl_xor_sync(0xffffffffu, d[2], off, 32);
        d[3] += __shfl_xor_sync(0xffffffffu, d[3], off, 32);
      }
      if (sublane == 0) {
        if (w_live) {
          const float tot = (d[0] > 0.0f ? d[0] : 0.0f) +
                            (d[1] > 0.0f ? d[1] : 0.0f) +
                            (d[2] > 0.0f ? d[2] : 0.0f) +
                            (d[3] > 0.0f ? d[3] : 0.0f);
          scores[(seq * width + w) * groups + g] = tot;
        } else if constexpr (kFillOob) {
          if (g_live) {
            scores[(seq * width + w) * groups + g] = -INFINITY;
          }
        }
      }
    }
  }
}

__device__ __forceinline__ uint32_t qsa_float_to_ordered(float x) {
  const uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint32_t qsa_ord_to_bin11(uint32_t ord) {
  return (ord >= 0x80000000u) ? ((ord - 0x80000000u) >> 20) : 0u;
}

template <int32_t kBinsPerThread>
__device__ __forceinline__ void qsa_find_thresh_bin_desc(
    const uint32_t* s_hist,
    uint32_t rem_k,
    uint32_t* s_warp_sums,
    uint32_t* s_warp_offs,
    uint32_t* s_found_bin,
    uint32_t* s_found_above,
    uint32_t* s_found_cnt) {
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t base_bin = (255 - tid) * kBinsPerThread;
  uint32_t my_sum = 0;
#pragma unroll
  for (int i = kBinsPerThread - 1; i >= 0; --i) {
    my_sum += s_hist[base_bin + i];
  }
  uint32_t val = my_sum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xffffffffu, val, off, 32);
    if (lane >= off) {
      val += n;
    }
  }
  if (lane == 31) {
    s_warp_sums[warp] = val;
  }
  __syncthreads();
  if (warp == 0) {
    uint32_t wv = (lane < 8) ? s_warp_sums[lane] : 0;
    const uint32_t orig = wv;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xffffffffu, wv, off, 32);
      if (lane >= off) {
        wv += n;
      }
    }
    if (lane < 8) {
      s_warp_offs[lane] = wv - orig;
    }
  }
  __syncthreads();
  const uint32_t excl = s_warp_offs[warp] + (val - my_sum);
  const uint32_t incl = excl + my_sum;
  if (excl < rem_k && incl >= rem_k) {
    uint32_t acc = excl;
    for (int i = kBinsPerThread - 1; i >= 0; --i) {
      const uint32_t b = base_bin + i;
      const uint32_t c = s_hist[b];
      if (acc + c >= rem_k) {
        *s_found_bin = b;
        *s_found_above = acc;
        *s_found_cnt = c;
        break;
      }
      acc += c;
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void qsa_warp_append(
    bool pred, int32_t val, int32_t* dst, uint32_t* cnt, uint32_t cap) {
  const int32_t lane = threadIdx.x & 31;
  const uint32_t mask = __ballot_sync(0xffffffffu, pred);
  if (mask == 0) {
    return;
  }
  uint32_t base = 0;
  const int32_t leader = __ffs(mask) - 1;
  if (lane == leader) {
    base = atomicAdd(cnt, static_cast<uint32_t>(__popc(mask)));
  }
  base = __shfl_sync(0xffffffffu, base, leader, 32);
  if (pred) {
    const uint32_t idx = base + __popc(mask & ((1u << lane) - 1u));
    if (idx < cap) {
      dst[idx] = val;
    }
  }
}

__device__ __forceinline__ void qsa_warp_append_pair(bool pred,
                                                     uint32_t v0,
                                                     int32_t v1,
                                                     uint32_t* dst0,
                                                     int32_t* dst1,
                                                     uint32_t* cnt,
                                                     uint32_t cap) {
  const int32_t lane = threadIdx.x & 31;
  const uint32_t mask = __ballot_sync(0xffffffffu, pred);
  if (mask == 0) {
    return;
  }
  uint32_t base = 0;
  const int32_t leader = __ffs(mask) - 1;
  if (lane == leader) {
    base = atomicAdd(cnt, static_cast<uint32_t>(__popc(mask)));
  }
  base = __shfl_sync(0xffffffffu, base, leader, 32);
  if (pred) {
    const uint32_t idx = base + __popc(mask & ((1u << lane) - 1u));
    if (idx < cap) {
      dst0[idx] = v0;
      dst1[idx] = v1;
    }
  }
}

// Fused exact top-K (budget <= 512) + physical slot expansion to packed int32
// (-1 = masked). Scans only live groups [0, (q_pos + 1) / group_size).
__global__ void qwen4_qsa_topk_expand_packed_kernel(
    const float* __restrict__ scores,
    const int64_t* __restrict__ query_positions,
    const bool* __restrict__ valid_rows,
    const int32_t* __restrict__ block_table,
    int32_t* __restrict__ out_ids32,
    int64_t width_per_seq,
    int64_t groups,
    int64_t max_blocks,
    int32_t budget,
    int32_t out_width,
    int32_t page_size,
    int32_t group_size) {
  const int64_t row = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const bool row_valid = (valid_rows == nullptr) ? true : valid_rows[row];
  const int64_t q_pos = query_positions[row];
  const int64_t seq = (width_per_seq > 0) ? (row / width_per_seq) : 0;
  const int32_t* seq_table =
      (block_table != nullptr) ? (block_table + seq * max_blocks) : nullptr;
  const int64_t out_base = row * out_width;
  const int32_t selected_width = budget * group_size;

  if (!row_valid || q_pos < 0) {
    for (int32_t i = tid; i < out_width; i += 256) {
      out_ids32[out_base + i] = -1;
    }
    return;
  }

  const int32_t live_groups = static_cast<int32_t>(
      min(groups, (q_pos + 1) / static_cast<int64_t>(group_size)));
  const int64_t tail_off = q_pos % group_size;
  const int64_t group_start = q_pos - tail_off;

  if (live_groups <= budget) {
    for (int32_t i = tid; i < out_width; i += 256) {
      bool vis = false;
      int64_t tok = 0;
      if (i < selected_width) {
        const int32_t g = i / group_size;
        if (g < live_groups) {
          tok = static_cast<int64_t>(g) * group_size + (i % group_size);
          vis = true;
        }
      } else {
        tok = group_start + (i - selected_width);
        vis = (tail_off < group_size - 1) && (tok <= q_pos);
      }
      if (vis && seq_table != nullptr) {
        const int64_t lp = min(tok / page_size, max_blocks - 1);
        tok = max(static_cast<int64_t>(0),
                  static_cast<int64_t>(seq_table[lp]) * page_size +
                      (tok % page_size));
      }
      out_ids32[out_base + i] = vis ? static_cast<int32_t>(tok) : -1;
    }
    return;
  }

  constexpr int32_t kCandCap = 1024;
  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_warp_sums[8];
  __shared__ uint32_t s_warp_offs[8];
  __shared__ uint32_t s_found_bin, s_found_above, s_found_cnt;
  __shared__ int32_t s_sel_groups[512];
  __shared__ uint32_t s_cand_ord[kCandCap];
  __shared__ int32_t s_cand_g[kCandCap];
  __shared__ uint32_t s_sel_cnt, s_cand_cnt;
  __shared__ uint32_t s_wgt[8], s_weq[8];

  const float* row_scores = scores + row * groups;

  for (int i = tid; i < 2048; i += 256) {
    s_hist[i] = 0;
  }
  if (tid == 0) {
    s_sel_cnt = 0;
    s_cand_cnt = 0;
  }
  __syncthreads();

  if ((reinterpret_cast<uintptr_t>(row_scores) & 15u) == 0u) {
    const int32_t vec_n = live_groups >> 2;
    const float4* row_f4 = reinterpret_cast<const float4*>(row_scores);
    for (int32_t vi = tid; vi < vec_n; vi += 256) {
      const float4 v = row_f4[vi];
      atomicAdd(&s_hist[qsa_ord_to_bin11(qsa_float_to_ordered(v.x))], 1u);
      atomicAdd(&s_hist[qsa_ord_to_bin11(qsa_float_to_ordered(v.y))], 1u);
      atomicAdd(&s_hist[qsa_ord_to_bin11(qsa_float_to_ordered(v.z))], 1u);
      atomicAdd(&s_hist[qsa_ord_to_bin11(qsa_float_to_ordered(v.w))], 1u);
    }
    for (int32_t g = (vec_n << 2) + tid; g < live_groups; g += 256) {
      atomicAdd(&s_hist[qsa_ord_to_bin11(qsa_float_to_ordered(row_scores[g]))],
                1u);
    }
  } else {
    for (int32_t g = tid; g < live_groups; g += 256) {
      atomicAdd(&s_hist[qsa_ord_to_bin11(qsa_float_to_ordered(row_scores[g]))],
                1u);
    }
  }
  __syncthreads();

  qsa_find_thresh_bin_desc<8>(s_hist,
                              static_cast<uint32_t>(budget),
                              s_warp_sums,
                              s_warp_offs,
                              &s_found_bin,
                              &s_found_above,
                              &s_found_cnt);

  const uint32_t b1 = s_found_bin;
  const uint32_t above1 = s_found_above;
  const uint32_t cnt1 = s_found_cnt;
  const uint32_t rem2 = static_cast<uint32_t>(budget) - above1;

  if (b1 > 0 && above1 + cnt1 == static_cast<uint32_t>(budget)) {
    for (int32_t base = 0; base < live_groups; base += 256) {
      const int32_t g = base + tid;
      const bool ok =
          (g < live_groups) &&
          (qsa_ord_to_bin11(qsa_float_to_ordered(row_scores[g])) >= b1);
      qsa_warp_append(
          ok, g, s_sel_groups, &s_sel_cnt, static_cast<uint32_t>(budget));
    }
    __syncthreads();
  } else if (b1 > 0 && cnt1 <= static_cast<uint32_t>(kCandCap)) {
    // Fast 2-pass path: collect strict > b1 directly and bin == b1 into smem.
    // Loops stride by base += 256 so all 32 lanes of every warp stay 100%
    // convergent at __ballot_sync / __shfl_sync inside qsa_warp_append.
    for (int32_t base = 0; base < live_groups; base += 256) {
      const int32_t g = base + tid;
      const bool in_range = (g < live_groups);
      const uint32_t ord =
          in_range ? qsa_float_to_ordered(row_scores[g]) : 0u;
      const uint32_t b = in_range ? qsa_ord_to_bin11(ord) : 0u;
      qsa_warp_append(in_range && (b > b1),
                      g,
                      s_sel_groups,
                      &s_sel_cnt,
                      static_cast<uint32_t>(budget));
      qsa_warp_append_pair(in_range && (b == b1),
                           ord,
                           g,
                           s_cand_ord,
                           s_cand_g,
                           &s_cand_cnt,
                           kCandCap);
    }
    __syncthreads();

    const uint32_t nc = min(s_cand_cnt, static_cast<uint32_t>(kCandCap));
    for (int i = tid; i < 1024; i += 256) {
      s_hist[i] = 0;
    }
    __syncthreads();
    for (uint32_t i = tid; i < nc; i += 256) {
      atomicAdd(&s_hist[(s_cand_ord[i] >> 10) & 0x3FFu], 1u);
    }
    __syncthreads();
    qsa_find_thresh_bin_desc<4>(s_hist,
                                rem2,
                                s_warp_sums,
                                s_warp_offs,
                                &s_found_bin,
                                &s_found_above,
                                &s_found_cnt);
    const uint32_t b2 = s_found_bin;
    const uint32_t above2 = s_found_above;
    const uint32_t rem3 = rem2 - above2;
    if (above2 + s_found_cnt == rem2) {
      for (uint32_t base = 0; base < nc; base += 256) {
        const uint32_t i = base + tid;
        const bool in_range = (i < nc);
        const uint32_t lo2 = in_range ? ((s_cand_ord[i] >> 10) & 0x3FFu) : 0u;
        qsa_warp_append(in_range && (lo2 >= b2),
                        in_range ? s_cand_g[i] : 0,
                        s_sel_groups,
                        &s_sel_cnt,
                        static_cast<uint32_t>(budget));
      }
      __syncthreads();
    } else {
      for (int i = tid; i < 1024; i += 256) {
        s_hist[i] = 0;
      }
      __syncthreads();
      for (uint32_t i = tid; i < nc; i += 256) {
        const uint32_t o = s_cand_ord[i];
        if (((o >> 10) & 0x3FFu) == b2) {
          atomicAdd(&s_hist[o & 0x3FFu], 1u);
        }
      }
      __syncthreads();
      qsa_find_thresh_bin_desc<4>(s_hist,
                                  rem3,
                                  s_warp_sums,
                                  s_warp_offs,
                                  &s_found_bin,
                                  &s_found_above,
                                  &s_found_cnt);
      const uint32_t b3 = s_found_bin;
      const uint32_t ties_needed = rem3 - s_found_above;
      const uint32_t thresh_low20 = (b2 << 10) | b3;
      for (uint32_t base = 0; base < nc; base += 256) {
        const uint32_t i = base + tid;
        const bool in_range = (i < nc);
        const uint32_t lo20 = in_range ? (s_cand_ord[i] & 0xFFFFFu) : 0u;
        qsa_warp_append(in_range && (lo20 > thresh_low20),
                        in_range ? s_cand_g[i] : 0,
                        s_sel_groups,
                        &s_sel_cnt,
                        static_cast<uint32_t>(budget));
      }
      __syncthreads();
      if (ties_needed > 0) {
        for (uint32_t base = 0; base < nc; base += 256) {
          const uint32_t i = base + tid;
          const bool in_range = (i < nc);
          const uint32_t lo20 = in_range ? (s_cand_ord[i] & 0xFFFFFu) : 0u;
          qsa_warp_append(in_range && (lo20 == thresh_low20),
                          in_range ? s_cand_g[i] : 0,
                          s_sel_groups,
                          &s_sel_cnt,
                          static_cast<uint32_t>(budget));
        }
        __syncthreads();
      }
    }
  } else {
    // 100% general 3-pass IEEE-754 ordered radix select + deterministic ballot
    // gather (handles b1 == 0, all-zeros ties, negative values, >1024/bin).
    for (int i = tid; i < 2048; i += 256) {
      s_hist[i] = 0;
    }
    __syncthreads();
    for (int32_t g = tid; g < live_groups; g += 256) {
      atomicAdd(&s_hist[qsa_float_to_ordered(row_scores[g]) >> 21], 1u);
    }
    __syncthreads();
    qsa_find_thresh_bin_desc<8>(s_hist,
                                static_cast<uint32_t>(budget),
                                s_warp_sums,
                                s_warp_offs,
                                &s_found_bin,
                                &s_found_above,
                                &s_found_cnt);
    const uint32_t fb1 = s_found_bin;
    const uint32_t fabove1 = s_found_above;
    const uint32_t frem2 = static_cast<uint32_t>(budget) - fabove1;
    for (int i = tid; i < 2048; i += 256) {
      s_hist[i] = 0;
    }
    __syncthreads();
    for (int32_t g = tid; g < live_groups; g += 256) {
      const uint32_t ord = qsa_float_to_ordered(row_scores[g]);
      if ((ord >> 21) == fb1) {
        atomicAdd(&s_hist[(ord >> 10) & 0x7FFu], 1u);
      }
    }
    __syncthreads();
    qsa_find_thresh_bin_desc<8>(s_hist,
                                frem2,
                                s_warp_sums,
                                s_warp_offs,
                                &s_found_bin,
                                &s_found_above,
                                &s_found_cnt);
    const uint32_t fb2 = s_found_bin;
    const uint32_t fabove2 = fabove1 + s_found_above;
    const uint32_t frem3 = frem2 - s_found_above;
    const uint32_t prefix2 = (fb1 << 21) | (fb2 << 10);
    for (int i = tid; i < 1024; i += 256) {
      s_hist[i] = 0;
    }
    __syncthreads();
    for (int32_t g = tid; g < live_groups; g += 256) {
      const uint32_t ord = qsa_float_to_ordered(row_scores[g]);
      if ((ord >> 10) == (prefix2 >> 10)) {
        atomicAdd(&s_hist[ord & 0x3FFu], 1u);
      }
    }
    __syncthreads();
    qsa_find_thresh_bin_desc<4>(s_hist,
                                frem3,
                                s_warp_sums,
                                s_warp_offs,
                                &s_found_bin,
                                &s_found_above,
                                &s_found_cnt);
    const uint32_t thresh_ord = prefix2 | s_found_bin;
    const uint32_t strict_total = fabove2 + s_found_above;
    const uint32_t ties_needed = static_cast<uint32_t>(budget) - strict_total;

    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    uint32_t strict_pos = 0;
    uint32_t tie_pos = 0;
    for (int32_t base = 0; base < live_groups; base += 256) {
      const int32_t g = base + tid;
      bool is_gt = false;
      bool is_eq = false;
      if (g < live_groups) {
        const uint32_t ord = qsa_float_to_ordered(row_scores[g]);
        is_gt = (ord > thresh_ord);
        is_eq =
            (ties_needed > 0) && (tie_pos < ties_needed) && (ord == thresh_ord);
      }
      const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
      const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
      if (lane == 0) {
        s_wgt[warp] = __popc(m_gt);
        s_weq[warp] = __popc(m_eq);
      }
      __syncthreads();
      uint32_t w_off_gt = 0, w_off_eq = 0;
      uint32_t tot_gt = 0, tot_eq = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (w == warp) {
          w_off_gt = tot_gt;
          w_off_eq = tot_eq;
        }
        tot_gt += s_wgt[w];
        tot_eq += s_weq[w];
      }
      if (is_gt) {
        const uint32_t idx = strict_pos + w_off_gt + __popc(m_gt & lane_mask_lt);
        if (idx < strict_total) {
          s_sel_groups[idx] = g;
        }
      } else if (is_eq) {
        const uint32_t idx = tie_pos + w_off_eq + __popc(m_eq & lane_mask_lt);
        if (idx < ties_needed) {
          s_sel_groups[strict_total + idx] = g;
        }
      }
      strict_pos += tot_gt;
      tie_pos += tot_eq;
      __syncthreads();
      if (strict_pos >= strict_total && tie_pos >= ties_needed) {
        break;
      }
    }
  }

  for (int32_t i = tid; i < out_width; i += 256) {
    bool vis = false;
    int64_t tok = 0;
    if (i < selected_width) {
      const int32_t g = s_sel_groups[i / group_size];
      tok = static_cast<int64_t>(g) * group_size + (i % group_size);
      vis = true;
    } else {
      tok = group_start + (i - selected_width);
      vis = (tail_off < group_size - 1) && (tok <= q_pos);
    }
    if (vis && seq_table != nullptr) {
      const int64_t lp = min(tok / page_size, max_blocks - 1);
      tok = max(static_cast<int64_t>(0),
                static_cast<int64_t>(seq_table[lp]) * page_size +
                    (tok % page_size));
    }
    out_ids32[out_base + i] = vis ? static_cast<int32_t>(tok) : -1;
  }
}

template <typename KvLenT>
__global__ void qwen4_qsa_decode_prepare_compress_bf16_kernel(
    const KvLenT* __restrict__ kv_seq_lens,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ block_table,
    __mt_bfloat16* __restrict__ index_cache,
    const __mt_bfloat16* __restrict__ k_weight,
    const __mt_bfloat16* __restrict__ cos_sin,
    int64_t* __restrict__ out_qpos,
    bool* __restrict__ out_valid,
    int64_t width,
    int64_t max_blocks,
    int64_t page_size,
    int64_t cache_stride,
    int64_t max_pos,
    bool is_mrope,
    bool interleaved,
    int32_t t_sec,
    int32_t h_sec,
    int32_t w_sec,
    float eps) {
  const int64_t row = blockIdx.x;
  const int32_t lane = threadIdx.x;
  const int64_t seq = row / width;
  const int64_t w = row % width;
  const int64_t q_pos = static_cast<int64_t>(kv_seq_lens[seq]) - width + w;
  const int32_t slot = slots[row];
  const bool valid = (slot >= 0) && (q_pos >= 0);
  if (lane == 0) {
    out_qpos[row] = q_pos;
    out_valid[row] = valid;
  }
  if (!valid || (q_pos & 3) != 3) {
    return;
  }
  const int32_t* seq_table = block_table + seq * max_blocks;
  const int64_t g_start = q_pos - 3;
  int64_t ps[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int64_t tok = g_start + k;
    const int64_t lp = min(tok / page_size, max_blocks - 1);
    ps[k] = max(static_cast<int64_t>(0),
                static_cast<int64_t>(seq_table[lp]) * page_size +
                    (tok % page_size));
  }
  float x[4];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int32_t col = lane + i * 32;
    const float sum = __bfloat162float(index_cache[ps[0] * cache_stride + col]) +
                      __bfloat162float(index_cache[ps[1] * cache_stride + col]) +
                      __bfloat162float(index_cache[ps[2] * cache_stride + col]) +
                      __bfloat162float(index_cache[ps[3] * cache_stride + col]);
    const float v = __bfloat162float(__float2bfloat16_rn(sum * 0.25f));
    x[i] = v;
    sq += v * v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float wt = 1.0f + __bfloat162float(k_weight[lane + i * 32]);
    x[i] = __bfloat162float(__float2bfloat16_rn(x[i] * inv * wt));
  }
  int32_t axis = 0;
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
  const int32_t* cached_pos = reinterpret_cast<const int32_t*>(
      index_cache + ps[0] * cache_stride + 128);
  const int64_t pos = max(static_cast<int64_t>(0),
                          min(static_cast<int64_t>(cached_pos[axis]), max_pos - 1));
  const float c = __bfloat162float(cos_sin[pos * 64 + lane]);
  const float s = __bfloat162float(cos_sin[pos * 64 + 32 + lane]);
  const float x0 = x[0];
  const float x1 = x[1];
  x[0] = x0 * c - x1 * s;
  x[1] = x1 * c + x0 * s;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    index_cache[static_cast<int64_t>(slot) * cache_stride + lane + i * 32] =
        __float2bfloat16_rn(x[i]);
  }
}

template <typename PosT, typename SlotT>
__global__ void qwen4_qsa_fused_index_qnorm_mrope_kscatter_bf16_kernel(
    const __mt_bfloat16* __restrict__ index_qk,
    const __mt_bfloat16* __restrict__ q_weight,
    const PosT* __restrict__ positions,
    const __mt_bfloat16* __restrict__ cos_sin,
    const SlotT* __restrict__ slots,
    __mt_bfloat16* __restrict__ index_q_out,
    __mt_bfloat16* __restrict__ index_cache,
    int64_t qk_stride,
    int64_t cache_stride,
    int64_t pos_axis_stride,
    int64_t pos_tok_stride,
    int64_t max_pos,
    bool is_mrope,
    bool interleaved,
    int32_t t_sec,
    int32_t h_sec,
    int32_t w_sec,
    float eps) {
  const int64_t h = static_cast<int64_t>(blockIdx.x);
  const int64_t t = static_cast<int64_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);

  if (h == 4) {
    if (slots == nullptr || index_cache == nullptr) {
      return;
    }
    const int64_t slot = static_cast<int64_t>(slots[t]);
    if (slot < 0) {
      return;
    }
    const __mt_bfloat16* src = index_qk + t * qk_stride + 4 * 128;
    __mt_bfloat16* dst = index_cache + slot * cache_stride;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      dst[lane + i * 32] = src[lane + i * 32];
    }
    if (lane < 3) {
      auto* cached_pos = reinterpret_cast<int32_t*>(dst + 128);
      cached_pos[lane] = static_cast<int32_t>(
          positions[(is_mrope ? lane : 0) * pos_axis_stride + t * pos_tok_stride]);
    }
    return;
  }

  const __mt_bfloat16* src = index_qk + t * qk_stride + h * 128;
  __mt_bfloat16* dst = index_q_out + (t * 4 + h) * 128;
  float x[4];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float v = __bfloat162float(src[lane + i * 32]);
    x[i] = v;
    sq += v * v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float w = 1.0f + __bfloat162float(q_weight[lane + i * 32]);
    x[i] = __bfloat162float(__float2bfloat16_rn(x[i] * inv * w));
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
  const int64_t raw_pos = static_cast<int64_t>(
      positions[axis * pos_axis_stride + t * pos_tok_stride]);
  const int64_t pos = max(static_cast<int64_t>(0), min(raw_pos, max_pos - 1));
  const float c = __bfloat162float(cos_sin[pos * 64 + lane]);
  const float s = __bfloat162float(cos_sin[pos * 64 + 32 + lane]);
  const float x0 = x[0];
  const float x1 = x[1];
  x[0] = x0 * c - x1 * s;
  x[1] = x1 * c + x0 * s;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dst[lane + i * 32] = __float2bfloat16_rn(x[i]);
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
  static const bool use_smem_attn = [] {
    const char* env = std::getenv("XLLM_QWEN4_QSA_FAST_DECODE");
    return env == nullptr || env[0] != '0';
  }();
  if (q.scalar_type() == torch::kBFloat16) {
    if (use_smem_attn && q.size(1) / k.size(1) == 8 && q.size(2) == kHeadDim) {
      launch_qwen4_qsa_sparse_attention_smem2tok_bf16<false>(
          q,
          k,
          v,
          idx.data_ptr<int64_t>(),
          msk.data_ptr<bool>(),
          nullptr,
          idx.size(1),
          out,
          static_cast<float>(scale));
    } else {
      launch_qwen4_qsa_sparse_attention<at::BFloat16>(
          q, k, v, idx, msk, out, static_cast<float>(scale));
    }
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
                                          int64_t index_head_dim,
                                          bool fill_oob) {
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
  const musaStream_t stream = current_musa_stream(index_query.device());
  static const bool use_tiled_score = [] {
    const char* env = std::getenv("XLLM_QWEN4_QSA_FAST_DECODE");
    return env == nullptr || env[0] != '0';
  }();
  if (use_tiled_score && index_query.scalar_type() == torch::kBFloat16 &&
      index_heads == 4 && width > 0 && width <= 4) {
    const auto* qp = reinterpret_cast<const __mt_bfloat16*>(
        index_query.data_ptr<at::BFloat16>());
    const auto* kp = reinterpret_cast<const __mt_bfloat16*>(
        index_cache.data_ptr<at::BFloat16>());
    const auto launch_tiled = [&](auto gpb_tag, auto fill_tag) {
      constexpr int32_t kGPB = decltype(gpb_tag)::value;
      constexpr bool kFill = decltype(fill_tag)::value;
      const dim3 grid(static_cast<unsigned>((groups + kGPB - 1) / kGPB),
                      static_cast<unsigned>(num_seqs));
      qwen4_qsa_paged_index_score_tiled_bf16_kernel<kGPB, kFill>
          <<<grid, 128, 0, stream>>>(qp,
                                     kp,
                                     block_table.data_ptr<int32_t>(),
                                     query_positions.data_ptr<int64_t>(),
                                     scores.data_ptr<float>(),
                                     num_seqs,
                                     width,
                                     groups,
                                     max_blocks,
                                     page_size,
                                     group_size,
                                     cache_stride);
    };
    if (num_seqs <= 8) {
      if (fill_oob) {
        launch_tiled(std::integral_constant<int32_t, 16>{},
                     std::integral_constant<bool, true>{});
      } else {
        launch_tiled(std::integral_constant<int32_t, 16>{},
                     std::integral_constant<bool, false>{});
      }
    } else {
      if (fill_oob) {
        launch_tiled(std::integral_constant<int32_t, 32>{},
                     std::integral_constant<bool, true>{});
      } else {
        launch_tiled(std::integral_constant<int32_t, 32>{},
                     std::integral_constant<bool, false>{});
      }
    }
    check_musa_kernel_launch("qwen4_qsa_paged_index_score_tiled");
    return scores;
  }
  const dim3 grid(
      static_cast<unsigned>((groups + kWarpsPerBlock - 1) / kWarpsPerBlock),
      static_cast<unsigned>(num_seqs));
  const dim3 block(static_cast<unsigned>(kWarpSize * kWarpsPerBlock));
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

torch::Tensor qwen4_qsa_sparse_attention_packed(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& packed_indices,
    double scale) {
  CHECK(query.dim() == 3 && key.dim() == 3 && value.dim() == 3)
      << "Qwen4 QSA packed sparse attention expects [rows, heads, head_dim]";
  CHECK_EQ(packed_indices.dim(), 2);
  CHECK_EQ(packed_indices.size(0), query.size(0));
  CHECK_EQ(packed_indices.scalar_type(), torch::kInt32);
  CHECK_EQ(query.size(1) % key.size(1), 0);
  CHECK_EQ(query.size(2), kHeadDim);
  const auto q = query.contiguous();
  const auto k = key.contiguous();
  const auto v = value.contiguous();
  const auto idx = packed_indices.contiguous();
  if (q.scalar_type() == torch::kBFloat16 && q.size(1) / k.size(1) == 8) {
    const XLLMDeviceGuard device_guard(q.device());
    auto out = torch::empty_like(q);
    launch_qwen4_qsa_sparse_attention_smem2tok_bf16<true>(
        q,
        k,
        v,
        nullptr,
        nullptr,
        idx.data_ptr<int32_t>(),
        idx.size(1),
        out,
        static_cast<float>(scale));
    return out;
  }
  auto mask = idx.ge(0);
  auto ids64 = idx.clamp_min(0).to(torch::kLong);
  return qwen4_qsa_sparse_attention(q, k, v, ids64, mask, scale);
}

torch::Tensor qwen4_qsa_topk_expand_decode_packed(
    const torch::Tensor& scores,
    const torch::Tensor& query_positions,
    const torch::Tensor& valid_rows,
    const torch::Tensor& block_table,
    int64_t width,
    int32_t budget,
    int64_t page_size,
    int32_t group_size) {
  CHECK_EQ(scores.dim(), 2);
  CHECK_EQ(scores.scalar_type(), torch::kFloat32);
  CHECK(scores.is_contiguous());
  CHECK(query_positions.is_contiguous());
  CHECK(valid_rows.is_contiguous());
  CHECK(block_table.is_contiguous());
  CHECK_LE(budget, 512);
  const int64_t rows = scores.size(0);
  const int64_t groups = scores.size(1);
  const int32_t out_width = (budget + 1) * group_size - 1;
  auto packed = torch::empty({rows, out_width},
                             scores.options().dtype(torch::kInt32));
  if (rows == 0) {
    return packed;
  }
  const XLLMDeviceGuard device_guard(scores.device());
  qwen4_qsa_topk_expand_packed_kernel<<<static_cast<unsigned>(rows),
                                        256,
                                        0,
                                        current_musa_stream(scores.device())>>>(
      scores.data_ptr<float>(),
      query_positions.data_ptr<int64_t>(),
      valid_rows.data_ptr<bool>(),
      block_table.data_ptr<int32_t>(),
      packed.data_ptr<int32_t>(),
      width,
      groups,
      block_table.size(1),
      budget,
      out_width,
      static_cast<int32_t>(page_size),
      group_size);
  check_musa_kernel_launch("qwen4_qsa_topk_expand_decode_packed");
  return packed;
}

torch::Tensor qwen4_qsa_topk_expand_prefill_packed(
    const torch::Tensor& scores,
    const torch::Tensor& query_positions,
    const torch::Tensor& block_table,
    int32_t budget,
    int64_t page_size,
    int32_t group_size) {
  CHECK_EQ(scores.dim(), 2);
  CHECK_EQ(scores.scalar_type(), torch::kFloat32);
  CHECK(scores.is_contiguous());
  CHECK_EQ(query_positions.scalar_type(), torch::kLong);
  CHECK(query_positions.is_contiguous());
  CHECK_LE(budget, 512);
  if (block_table.defined()) {
    CHECK_EQ(block_table.dim(), 1);
    CHECK_EQ(block_table.scalar_type(), torch::kInt32);
    CHECK(block_table.is_contiguous());
  }
  const int64_t rows = scores.size(0);
  const int64_t groups = scores.size(1);
  const int32_t out_width = (budget + 1) * group_size - 1;
  auto packed = torch::empty({rows, out_width},
                             scores.options().dtype(torch::kInt32));
  if (rows == 0) {
    return packed;
  }
  const XLLMDeviceGuard device_guard(scores.device());
  qwen4_qsa_topk_expand_packed_kernel<<<static_cast<unsigned>(rows),
                                        256,
                                        0,
                                        current_musa_stream(scores.device())>>>(
      scores.data_ptr<float>(),
      query_positions.data_ptr<int64_t>(),
      nullptr,
      block_table.defined() ? block_table.data_ptr<int32_t>() : nullptr,
      packed.data_ptr<int32_t>(),
      0,
      groups,
      block_table.defined() ? block_table.numel() : 0,
      budget,
      out_width,
      static_cast<int32_t>(page_size),
      group_size);
  check_musa_kernel_launch("qwen4_qsa_topk_expand_prefill_packed");
  return packed;
}

std::tuple<torch::Tensor, torch::Tensor>
qwen4_qsa_decode_prepare_and_compress_index(
    const torch::Tensor& kv_seq_lens,
    const torch::Tensor& slots,
    const torch::Tensor& block_table,
    const torch::Tensor& index_cache,
    const torch::Tensor& k_weight,
    const torch::Tensor& cos_sin_cache,
    int64_t width,
    int64_t page_size,
    int32_t compress_ratio,
    const std::vector<int64_t>& mrope_section,
    bool interleaved,
    double eps) {
  CHECK_EQ(compress_ratio, 4);
  CHECK_EQ(index_cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(index_cache.size(3), 134);
  CHECK(index_cache.is_contiguous());
  CHECK_EQ(k_weight.scalar_type(), torch::kBFloat16);
  CHECK(k_weight.is_contiguous());
  CHECK_EQ(cos_sin_cache.scalar_type(), torch::kBFloat16);
  CHECK(cos_sin_cache.is_contiguous());
  CHECK_EQ(cos_sin_cache.size(1), 64);
  const auto kv_lens = kv_seq_lens.contiguous();
  const auto int_slots = slots.scalar_type() == torch::kInt32
                             ? slots.contiguous()
                             : slots.to(torch::kInt32).contiguous();
  const auto table = block_table.contiguous();
  const int64_t rows = int_slots.numel();
  auto out_qpos =
      torch::empty({rows}, int_slots.options().dtype(torch::kLong));
  auto out_valid =
      torch::empty({rows}, int_slots.options().dtype(torch::kBool));
  if (rows == 0) {
    return {out_qpos, out_valid};
  }
  const bool is_mrope = !mrope_section.empty() && mrope_section.size() == 3;
  const int32_t t_sec = is_mrope ? static_cast<int32_t>(mrope_section[0]) : 0;
  const int32_t h_sec = is_mrope ? static_cast<int32_t>(mrope_section[1]) : 0;
  const int32_t w_sec = is_mrope ? static_cast<int32_t>(mrope_section[2]) : 0;
  const XLLMDeviceGuard device_guard(index_cache.device());
  const musaStream_t stream = current_musa_stream(index_cache.device());
  auto* cache_ptr = reinterpret_cast<__mt_bfloat16*>(
      const_cast<at::BFloat16*>(index_cache.data_ptr<at::BFloat16>()));
  const auto* kw_ptr =
      reinterpret_cast<const __mt_bfloat16*>(k_weight.data_ptr<at::BFloat16>());
  const auto* cs_ptr = reinterpret_cast<const __mt_bfloat16*>(
      cos_sin_cache.data_ptr<at::BFloat16>());
  if (kv_lens.scalar_type() == torch::kInt32) {
    qwen4_qsa_decode_prepare_compress_bf16_kernel<int32_t>
        <<<static_cast<unsigned>(rows), 32, 0, stream>>>(
            kv_lens.data_ptr<int32_t>(),
            int_slots.data_ptr<int32_t>(),
            table.data_ptr<int32_t>(),
            cache_ptr,
            kw_ptr,
            cs_ptr,
            out_qpos.data_ptr<int64_t>(),
            out_valid.data_ptr<bool>(),
            width,
            table.size(1),
            page_size,
            index_cache.size(3),
            cos_sin_cache.size(0),
            is_mrope,
            interleaved,
            t_sec,
            h_sec,
            w_sec,
            static_cast<float>(eps));
  } else {
    qwen4_qsa_decode_prepare_compress_bf16_kernel<int64_t>
        <<<static_cast<unsigned>(rows), 32, 0, stream>>>(
            kv_lens.data_ptr<int64_t>(),
            int_slots.data_ptr<int32_t>(),
            table.data_ptr<int32_t>(),
            cache_ptr,
            kw_ptr,
            cs_ptr,
            out_qpos.data_ptr<int64_t>(),
            out_valid.data_ptr<bool>(),
            width,
            table.size(1),
            page_size,
            index_cache.size(3),
            cos_sin_cache.size(0),
            is_mrope,
            interleaved,
            t_sec,
            h_sec,
            w_sec,
            static_cast<float>(eps));
  }
  check_musa_kernel_launch("qwen4_qsa_decode_prepare_compress_bf16");
  return {out_qpos, out_valid};
}

void qwen4_qsa_fused_index_qnorm_mrope_kscatter(
    const torch::Tensor& index_qk,
    const torch::Tensor& q_weight,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& slots,
    torch::Tensor& index_q_out,
    const torch::Tensor& index_cache,
    const std::vector<int64_t>& mrope_section,
    bool interleaved,
    double eps) {
  const int64_t tokens = index_qk.size(0);
  if (tokens == 0) {
    return;
  }
  const bool do_scatter = slots.defined() && index_cache.defined();
  const XLLMDeviceGuard device_guard(index_qk.device());
  const musaStream_t stream = current_musa_stream(index_qk.device());
  const bool is_mrope = !mrope_section.empty() && positions.dim() == 2;
  const int64_t pos_axis_stride = is_mrope ? positions.stride(0) : 0;
  const int64_t pos_tok_stride =
      is_mrope ? positions.stride(1) : positions.stride(0);
  const int32_t t_sec = is_mrope ? static_cast<int32_t>(mrope_section[0]) : 0;
  const int32_t h_sec = is_mrope ? static_cast<int32_t>(mrope_section[1]) : 0;
  const int32_t w_sec = is_mrope ? static_cast<int32_t>(mrope_section[2]) : 0;
  const dim3 grid(static_cast<unsigned>(do_scatter ? 5 : 4),
                  static_cast<unsigned>(tokens));
  const auto* qk_ptr =
      reinterpret_cast<const __mt_bfloat16*>(index_qk.data_ptr<at::BFloat16>());
  const auto* qw_ptr =
      reinterpret_cast<const __mt_bfloat16*>(q_weight.data_ptr<at::BFloat16>());
  const auto* cs_ptr = reinterpret_cast<const __mt_bfloat16*>(
      cos_sin_cache.data_ptr<at::BFloat16>());
  auto* iq_ptr =
      reinterpret_cast<__mt_bfloat16*>(index_q_out.data_ptr<at::BFloat16>());
  __mt_bfloat16* cache_ptr =
      do_scatter
          ? reinterpret_cast<__mt_bfloat16*>(
                const_cast<at::BFloat16*>(index_cache.data_ptr<at::BFloat16>()))
          : nullptr;
  const int64_t cache_stride = do_scatter ? index_cache.size(3) : 0;
  const int64_t max_pos = cos_sin_cache.size(0);

  const auto launch = [&](auto* pos_ptr, auto* slot_ptr) {
    using PosT = std::remove_const_t<std::remove_pointer_t<decltype(pos_ptr)>>;
    using SlotT =
        std::remove_const_t<std::remove_pointer_t<decltype(slot_ptr)>>;
    qwen4_qsa_fused_index_qnorm_mrope_kscatter_bf16_kernel<PosT, SlotT>
        <<<grid, 32, 0, stream>>>(qk_ptr,
                                  qw_ptr,
                                  pos_ptr,
                                  cs_ptr,
                                  slot_ptr,
                                  iq_ptr,
                                  cache_ptr,
                                  index_qk.stride(0),
                                  cache_stride,
                                  pos_axis_stride,
                                  pos_tok_stride,
                                  max_pos,
                                  is_mrope,
                                  interleaved,
                                  t_sec,
                                  h_sec,
                                  w_sec,
                                  static_cast<float>(eps));
  };
  const auto slot_contig = do_scatter ? slots.contiguous() : torch::Tensor();
  const bool pos_i32 = positions.scalar_type() == torch::kInt32;
  const bool slot_i64 = do_scatter && slot_contig.scalar_type() == torch::kInt64;
  if (pos_i32 && !slot_i64) {
    launch(positions.data_ptr<int32_t>(),
           do_scatter ? slot_contig.data_ptr<int32_t>()
                      : static_cast<const int32_t*>(nullptr));
  } else if (pos_i32 && slot_i64) {
    launch(positions.data_ptr<int32_t>(), slot_contig.data_ptr<int64_t>());
  } else if (!pos_i32 && !slot_i64) {
    launch(positions.data_ptr<int64_t>(),
           do_scatter ? slot_contig.data_ptr<int32_t>()
                      : static_cast<const int32_t*>(nullptr));
  } else {
    launch(positions.data_ptr<int64_t>(), slot_contig.data_ptr<int64_t>());
  }
  check_musa_kernel_launch("qwen4_qsa_fused_index_qnorm_mrope_kscatter");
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
