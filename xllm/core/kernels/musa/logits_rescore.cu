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

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <glog/logging.h>
#include <musa_bf16.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <type_traits>

#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {

namespace {

constexpr int32_t kWarpThreads = 32;
constexpr int32_t kThreads = 256;
constexpr int32_t kWarps = kThreads / kWarpThreads;
constexpr int32_t kMaxTopK = 8;
constexpr int32_t kChunksPerRow = kThreads / kMaxTopK;
constexpr int32_t kBf16PerVector = 8;
constexpr int32_t kInvalidIndex = std::numeric_limits<int32_t>::max();

// Candidates of one thread, best first. Ties prefer the lower index so the
// selection is deterministic.
struct TopKList {
  float values[kMaxTopK];
  int32_t indices[kMaxTopK];
};

__device__ __forceinline__ bool ranks_before(float value,
                                             int32_t index,
                                             float other_value,
                                             int32_t other_index) {
  return value > other_value || (value == other_value && index < other_index);
}

__device__ __forceinline__ void init_list(TopKList& list) {
#pragma unroll
  for (int32_t i = 0; i < kMaxTopK; ++i) {
    list.values[i] = -INFINITY;
    list.indices[i] = kInvalidIndex;
  }
}

__device__ __forceinline__ void insert(TopKList& list,
                                       float value,
                                       int32_t index) {
  if (!ranks_before(value,
                    index,
                    list.values[kMaxTopK - 1],
                    list.indices[kMaxTopK - 1])) {
    return;
  }
  list.values[kMaxTopK - 1] = value;
  list.indices[kMaxTopK - 1] = index;
#pragma unroll
  for (int32_t i = kMaxTopK - 1; i > 0; --i) {
    if (ranks_before(list.values[i],
                     list.indices[i],
                     list.values[i - 1],
                     list.indices[i - 1])) {
      const float value_swap = list.values[i];
      list.values[i] = list.values[i - 1];
      list.values[i - 1] = value_swap;
      const int32_t index_swap = list.indices[i];
      list.indices[i] = list.indices[i - 1];
      list.indices[i - 1] = index_swap;
    }
  }
}

__device__ __forceinline__ void pop_front(TopKList& list) {
#pragma unroll
  for (int32_t i = 0; i < kMaxTopK - 1; ++i) {
    list.values[i] = list.values[i + 1];
    list.indices[i] = list.indices[i + 1];
  }
  list.values[kMaxTopK - 1] = -INFINITY;
  list.indices[kMaxTopK - 1] = kInvalidIndex;
}

__device__ __forceinline__ void reduce_best(float& value,
                                            int32_t& index,
                                            int32_t& owner) {
#pragma unroll
  for (int32_t offset = kWarpThreads / 2; offset > 0; offset >>= 1) {
    const float other_value =
        __shfl_xor_sync(0xffffffff, value, offset, kWarpThreads);
    const int32_t other_index =
        __shfl_xor_sync(0xffffffff, index, offset, kWarpThreads);
    const int32_t other_owner =
        __shfl_xor_sync(0xffffffff, owner, offset, kWarpThreads);
    if (ranks_before(other_value, other_index, value, index)) {
      value = other_value;
      index = other_index;
      owner = other_owner;
    }
  }
}

// Writes the `top_k` best candidates over all threads of the block, best
// first, by repeatedly taking the best list head of the block.
__device__ void select_block_top_k(TopKList& list,
                                   int32_t top_k,
                                   int32_t* __restrict__ out_indices) {
  __shared__ float warp_values[kWarps];
  __shared__ int32_t warp_indices[kWarps];
  __shared__ int32_t warp_owners[kWarps];
  __shared__ int32_t winner;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid % kWarpThreads;
  const int32_t warp = tid / kWarpThreads;
  for (int32_t rank = 0; rank < top_k; ++rank) {
    float value = list.values[0];
    int32_t index = list.indices[0];
    int32_t owner = tid;
    reduce_best(value, index, owner);
    if (lane == 0) {
      warp_values[warp] = value;
      warp_indices[warp] = index;
      warp_owners[warp] = owner;
    }
    __syncthreads();
    if (warp == 0) {
      value = lane < kWarps ? warp_values[lane] : -INFINITY;
      index = lane < kWarps ? warp_indices[lane] : kInvalidIndex;
      owner = lane < kWarps ? warp_owners[lane] : -1;
      reduce_best(value, index, owner);
      if (lane == 0) {
        out_indices[rank] = index;
        winner = owner;
      }
    }
    __syncthreads();
    if (tid == winner) {
      pop_front(list);
    }
  }
}

// One block selects the top-k entries of one vocab chunk of one row.
__global__ void __launch_bounds__(kThreads)
    chunk_top_k_kernel(const __mt_bfloat16* __restrict__ logits,
                       int64_t row_stride,
                       int32_t vocab,
                       int32_t top_k,
                       int32_t* __restrict__ chunk_indices) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t chunk = static_cast<int32_t>(blockIdx.x);
  const int32_t chunk_len = (vocab + kChunksPerRow - 1) / kChunksPerRow;
  const int32_t begin = chunk * chunk_len;
  const int32_t end = min(vocab, begin + chunk_len);
  const __mt_bfloat16* row_logits = logits + row * row_stride;
  TopKList list;
  init_list(list);
  const int32_t count = end - begin;
  const uint16_t* chunk_bits =
      reinterpret_cast<const uint16_t*>(row_logits + begin);
  if (count > 0 && (reinterpret_cast<uintptr_t>(chunk_bits) & 15u) == 0u &&
      (count & 7) == 0) {
    const int32_t vec_count = count >> 3;
    const uint4* vec_in = reinterpret_cast<const uint4*>(chunk_bits);
    uint16_t tail_key = 0u;
    for (int32_t v = static_cast<int32_t>(threadIdx.x); v < vec_count;
         v += kThreads) {
      const uint4 raw = vec_in[v];
      const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
      const int32_t col_base = begin + (v << 3);
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const uint16_t b0 = static_cast<uint16_t>(w[j] & 0xffffu);
        const uint16_t b1 = static_cast<uint16_t>(w[j] >> 16);
        const uint16_t k0 = ((b0 & 0x7f80u) == 0x7f80u && (b0 & 0x007fu) != 0u)
                                ? 0xffffu
                                : ((b0 & 0x8000u)
                                       ? static_cast<uint16_t>(~b0)
                                       : static_cast<uint16_t>(b0 ^ 0x8000u));
        if (k0 >= tail_key) {
          insert(list,
                 __uint_as_float(static_cast<uint32_t>(b0) << 16),
                 col_base + 2 * j);
          const uint16_t tb = static_cast<uint16_t>(
              __float_as_uint(list.values[kMaxTopK - 1]) >> 16);
          tail_key = ((tb & 0x7f80u) == 0x7f80u && (tb & 0x007fu) != 0u)
                         ? 0xffffu
                         : ((tb & 0x8000u)
                                ? static_cast<uint16_t>(~tb)
                                : static_cast<uint16_t>(tb ^ 0x8000u));
        }
        const uint16_t k1 = ((b1 & 0x7f80u) == 0x7f80u && (b1 & 0x007fu) != 0u)
                                ? 0xffffu
                                : ((b1 & 0x8000u)
                                       ? static_cast<uint16_t>(~b1)
                                       : static_cast<uint16_t>(b1 ^ 0x8000u));
        if (k1 >= tail_key) {
          insert(list,
                 __uint_as_float(static_cast<uint32_t>(b1) << 16),
                 col_base + 2 * j + 1);
          const uint16_t tb = static_cast<uint16_t>(
              __float_as_uint(list.values[kMaxTopK - 1]) >> 16);
          tail_key = ((tb & 0x7f80u) == 0x7f80u && (tb & 0x007fu) != 0u)
                         ? 0xffffu
                         : ((tb & 0x8000u)
                                ? static_cast<uint16_t>(~tb)
                                : static_cast<uint16_t>(tb ^ 0x8000u));
        }
      }
    }
  } else {
    for (int32_t i = begin + static_cast<int32_t>(threadIdx.x); i < end;
         i += kThreads) {
      insert(list, __bfloat162float(row_logits[i]), i);
    }
  }
  select_block_top_k(
      list,
      top_k,
      chunk_indices +
          (static_cast<int64_t>(row) * kChunksPerRow + chunk) * top_k);
}

// One block merges the chunk candidates of one row into its top-k indices.
__global__ void __launch_bounds__(kThreads)
    merge_top_k_kernel(const __mt_bfloat16* __restrict__ logits,
                       int64_t row_stride,
                       int32_t top_k,
                       const int32_t* __restrict__ chunk_indices,
                       int32_t* __restrict__ top_indices) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  TopKList list;
  init_list(list);
  if (tid < kChunksPerRow * top_k) {
    const int32_t index =
        chunk_indices[static_cast<int64_t>(row) * kChunksPerRow * top_k + tid];
    if (index != kInvalidIndex) {
      list.values[0] = __bfloat162float(logits[row * row_stride + index]);
      list.indices[0] = index;
    }
  }
  select_block_top_k(
      list, top_k, top_indices + static_cast<int64_t>(row) * top_k);
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& raw, float* out) {
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    out[2 * i] = __uint_as_float(words[i] << 16);
    out[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
  }
}

// One warp recomputes one selected logit from the unquantized weight row.
__global__ void __launch_bounds__(kThreads)
    rescore_kernel(const __mt_bfloat16* __restrict__ input,
                   const __mt_bfloat16* __restrict__ weight,
                   const int32_t* __restrict__ top_indices,
                   __mt_bfloat16* __restrict__ logits,
                   int64_t row_stride,
                   int32_t hidden,
                   int32_t top_k) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / kWarpThreads;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % kWarpThreads;
  if (warp >= top_k) {
    return;
  }
  const int32_t index = top_indices[static_cast<int64_t>(row) * top_k + warp];
  if (index == kInvalidIndex) {
    return;
  }
  const __mt_bfloat16* input_row = input + static_cast<int64_t>(row) * hidden;
  const __mt_bfloat16* weight_row =
      weight + static_cast<int64_t>(index) * hidden;
  float acc = 0.0f;
  for (int32_t v = lane; v < hidden / kBf16PerVector; v += kWarpThreads) {
    float input_f[kBf16PerVector];
    float weight_f[kBf16PerVector];
    unpack_bf16x8(
        *reinterpret_cast<const uint4*>(input_row + v * kBf16PerVector),
        input_f);
    unpack_bf16x8(
        *reinterpret_cast<const uint4*>(weight_row + v * kBf16PerVector),
        weight_f);
#pragma unroll
    for (int32_t e = 0; e < kBf16PerVector; ++e) {
      acc += input_f[e] * weight_f[e];
    }
  }
#pragma unroll
  for (int32_t offset = kWarpThreads / 2; offset > 0; offset >>= 1) {
    acc += __shfl_xor_sync(0xffffffff, acc, offset, kWarpThreads);
  }
  if (lane == 0) {
    logits[row * row_stride + index] = __float2bfloat16_rn(acc);
  }
}

__device__ __forceinline__ uint16_t bf16_bits_to_key(uint16_t bits) {
  if ((bits & 0x7f80u) == 0x7f80u && (bits & 0x007fu) != 0u) {
    return 0xffffu;
  }
  return (bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                          : static_cast<uint16_t>(bits ^ 0x8000u);
}

// O(1)-barrier 256-bin descending suffix-sum select for MP_31 (replaces serial
// tid==0 scan loops, which cost ~95 us per pass on S5000).
__device__ __forceinline__ void fast_hist256_select(uint32_t* s_hist,
                                                    uint32_t* s_wsum,
                                                    int32_t k,
                                                    int32_t tid,
                                                    int32_t* s_bin,
                                                    int32_t* s_need) {
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const uint32_t my_c = s_hist[255 - tid];
  uint32_t inc = my_c;
#pragma unroll
  for (int32_t off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xffffffffu, inc, off);
    if (lane >= off) {
      inc += n;
    }
  }
  if (lane == 31) {
    s_wsum[warp] = inc;
  }
  __syncthreads();
  uint32_t w_pre = 0u;
#pragma unroll
  for (int32_t w = 0; w < 7; ++w) {
    if (w < warp) {
      w_pre += s_wsum[w];
    }
  }
  const uint32_t total_ge = w_pre + inc;
  const uint32_t total_gt = total_ge - my_c;
  if (total_ge >= static_cast<uint32_t>(k) &&
      total_gt < static_cast<uint32_t>(k)) {
    *s_bin = 255 - tid;
    *s_need = k - static_cast<int32_t>(total_gt);
  }
}

// Thread-Max superset filter + fast_hist256_select for rescore chunk top-k
// (k <= 8, 32 chunks). Bit-exact with chunk_top_k_kernel including -0.0/+0.0
// ties and NaN semantics (falls back to TopKList on NaN, overflow, or tail).
__global__ void __launch_bounds__(kThreads)
    chunk_top_k_fast_kernel(const __mt_bfloat16* __restrict__ logits,
                            int64_t row_stride,
                            int32_t vocab,
                            int32_t top_k,
                            int32_t* __restrict__ chunk_indices) {
  constexpr int32_t kCandCap = 256;
  __shared__ uint32_t s_hist_hi[256];
  __shared__ uint32_t s_hist_lo[256];
  __shared__ uint32_t s_wsum[8];
  __shared__ int32_t s_hi;
  __shared__ int32_t s_lo;
  __shared__ int32_t s_need;
  __shared__ uint32_t s_ncand;
  __shared__ uint32_t s_has_nan;
  __shared__ uint16_t s_cand_raw[kCandCap];
  __shared__ int32_t s_cand_idx[kCandCap];

  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t chunk = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t chunk_len = (vocab + kChunksPerRow - 1) / kChunksPerRow;
  const int32_t begin = chunk * chunk_len;
  const int32_t end = min(vocab, begin + chunk_len);
  const int32_t count = end - begin;
  const __mt_bfloat16* row_logits = logits + row * row_stride;
  const uint16_t* chunk_bits =
      reinterpret_cast<const uint16_t*>(row_logits + begin);
  int32_t* out_ptr =
      chunk_indices +
      (static_cast<int64_t>(row) * kChunksPerRow + chunk) * top_k;
  const bool aligned =
      (count > 0) &&
      ((reinterpret_cast<uintptr_t>(chunk_bits) & 15u) == 0u) &&
      ((count & 7) == 0);
  const int32_t vc = count >> 3;

  s_hist_hi[tid] = 0u;
  s_hist_lo[tid] = 0u;
  if (tid == 0) {
    s_ncand = 0u;
    s_has_nan = 0u;
  }

  bool run_fallback = !(aligned && vc >= kThreads);
  if (!run_fallback) {
    const uint4* vec_in = reinterpret_cast<const uint4*>(chunk_bits);
    uint16_t mx = 0u;
    for (int32_t v = tid; v < vc; v += kThreads) {
      const uint4 raw = vec_in[v];
      const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const uint16_t ka =
            bf16_bits_to_key(static_cast<uint16_t>(w[j] & 0xffffu));
        const uint16_t kb = bf16_bits_to_key(static_cast<uint16_t>(w[j] >> 16));
        if (ka > mx) {
          mx = ka;
        }
        if (kb > mx) {
          mx = kb;
        }
      }
    }
    __syncthreads();
    if (mx == 0xffffu) {
      atomicOr(&s_has_nan, 1u);
    }
    atomicAdd(&s_hist_hi[mx >> 8], 1u);
    __syncthreads();
    fast_hist256_select(s_hist_hi, s_wsum, top_k, tid, &s_hi, &s_need);
    __syncthreads();
    const int32_t hi = s_hi;
    const int32_t need = s_need;
    if ((mx >> 8) == hi) {
      atomicAdd(&s_hist_lo[mx & 0xffu], 1u);
    }
    __syncthreads();
    fast_hist256_select(s_hist_lo, s_wsum, need, tid, &s_lo, &s_need);
    __syncthreads();
    const uint16_t raw_thresh = static_cast<uint16_t>((hi << 8) | s_lo);
    const uint16_t thresh = (raw_thresh == 0x8000u) ? 0x7fffu : raw_thresh;
    if (!s_has_nan && mx >= thresh) {
      for (int32_t v = tid; v < vc; v += kThreads) {
        const uint4 raw = vec_in[v];
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        const int32_t base = begin + (v << 3);
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          const uint16_t a = static_cast<uint16_t>(w[j] & 0xffffu);
          const uint16_t b = static_cast<uint16_t>(w[j] >> 16);
          if (bf16_bits_to_key(a) >= thresh) {
            const uint32_t p = atomicAdd(&s_ncand, 1u);
            if (p < kCandCap) {
              s_cand_raw[p] = a;
              s_cand_idx[p] = base + 2 * j;
            }
          }
          if (bf16_bits_to_key(b) >= thresh) {
            const uint32_t p = atomicAdd(&s_ncand, 1u);
            if (p < kCandCap) {
              s_cand_raw[p] = b;
              s_cand_idx[p] = base + 2 * j + 1;
            }
          }
        }
      }
    }
    __syncthreads();
    if (!s_has_nan && s_ncand <= kCandCap) {
      const int32_t nc = static_cast<int32_t>(s_ncand);
      for (int32_t i = tid; i < nc; i += kThreads) {
        const float vi =
            __uint_as_float(static_cast<uint32_t>(s_cand_raw[i]) << 16);
        const int32_t ii = s_cand_idx[i];
        int32_t rank = 0;
        for (int32_t j = 0; j < nc; ++j) {
          const float vj =
              __uint_as_float(static_cast<uint32_t>(s_cand_raw[j]) << 16);
          if (ranks_before(vj, s_cand_idx[j], vi, ii)) {
            ++rank;
          }
        }
        if (rank < top_k) {
          out_ptr[rank] = ii;
        }
      }
      return;
    }
    run_fallback = true;
  }
  if (run_fallback) {
    TopKList list;
    init_list(list);
    for (int32_t i = begin + tid; i < end; i += kThreads) {
      insert(list, __bfloat162float(row_logits[i]), i);
    }
    select_block_top_k(list, top_k, out_ptr);
  }
}

bool fastscan_topk_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_MUSA_FASTSCAN_TOPK");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

bool is_16b_aligned(const torch::Tensor& tensor) {
  return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % alignof(uint4) == 0;
}

}  // namespace

void rescore_top_logits(const torch::Tensor& input,
                        const torch::Tensor& weight,
                        torch::Tensor& logits,
                        int64_t top_k) {
  CHECK(input.dim() == 2 && weight.dim() == 2 && logits.dim() == 2)
      << "rescore_top_logits expects 2-D input, weight and logits";
  CHECK(input.scalar_type() == torch::kBFloat16 &&
        weight.scalar_type() == torch::kBFloat16 &&
        logits.scalar_type() == torch::kBFloat16)
      << "rescore_top_logits expects bf16 tensors";
  CHECK(input.is_contiguous() && weight.is_contiguous() &&
        logits.stride(1) == 1)
      << "rescore_top_logits expects contiguous input/weight rows";
  CHECK(is_16b_aligned(input) && is_16b_aligned(weight));
  const int64_t rows = input.size(0);
  const int64_t hidden = input.size(1);
  const int64_t vocab = weight.size(0);
  CHECK_EQ(weight.size(1), hidden);
  CHECK_EQ(logits.size(0), rows);
  CHECK_EQ(logits.size(1), vocab);
  CHECK_EQ(hidden % kBf16PerVector, 0);
  CHECK(top_k >= 1 && top_k <= kMaxTopK) << "top_k must be in [1, 8]";
  CHECK_GE(vocab, kChunksPerRow * top_k);
  if (rows == 0) {
    return;
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto index_options = input.options().dtype(torch::kInt32);
  torch::Tensor chunk_indices =
      torch::empty({rows, kChunksPerRow, top_k}, index_options);
  torch::Tensor top_indices = torch::empty({rows, top_k}, index_options);
  auto* logits_ptr =
      reinterpret_cast<__mt_bfloat16*>(logits.data_ptr<at::BFloat16>());
  const int32_t k = static_cast<int32_t>(top_k);

  if (fastscan_topk_enabled()) {
    chunk_top_k_fast_kernel<<<dim3(kChunksPerRow, static_cast<uint32_t>(rows)),
                              kThreads,
                              0,
                              stream>>>(logits_ptr,
                                        logits.stride(0),
                                        static_cast<int32_t>(vocab),
                                        k,
                                        chunk_indices.data_ptr<int32_t>());
  } else {
    chunk_top_k_kernel<<<dim3(kChunksPerRow, static_cast<uint32_t>(rows)),
                         kThreads,
                         0,
                         stream>>>(logits_ptr,
                                   logits.stride(0),
                                   static_cast<int32_t>(vocab),
                                   k,
                                   chunk_indices.data_ptr<int32_t>());
  }
  merge_top_k_kernel<<<static_cast<uint32_t>(rows), kThreads, 0, stream>>>(
      logits_ptr,
      logits.stride(0),
      k,
      chunk_indices.data_ptr<int32_t>(),
      top_indices.data_ptr<int32_t>());
  rescore_kernel<<<static_cast<uint32_t>(rows), kThreads, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(input.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(weight.data_ptr<at::BFloat16>()),
      top_indices.data_ptr<int32_t>(),
      logits_ptr,
      logits.stride(0),
      static_cast<int32_t>(hidden),
      k);
  C10_CUDA_CHECK(cudaGetLastError());
}

namespace {

constexpr int32_t kFastTopKChunks = 64;
constexpr int32_t kFastTopKMaxK = 64;
constexpr int32_t kFastTopKMaxChunkLen = 4096;

// Each warp scans 4 words per step so grid.x stays compact (<= 243 for 248K).
template <typename Scalar, typename WordT>
__global__ void __launch_bounds__(256)
    apply_token_bitmask_inplace_grid_kernel(Scalar* __restrict__ logits,
                                            const WordT* __restrict__ bitmask,
                                            int32_t vocab,
                                            int32_t words,
                                            float mask_f) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warps_per_block = static_cast<int32_t>(blockDim.x) >> 5;
  const int32_t step = warps_per_block * 4;
  const int32_t base = static_cast<int32_t>(blockIdx.x) * step + warp;
  const int64_t bm_row = static_cast<int64_t>(row) * words;
  const int64_t log_row = static_cast<int64_t>(row) * vocab;
  const Scalar mask_val = static_cast<Scalar>(mask_f);
  const float mask_val_f = static_cast<float>(mask_val);
#pragma unroll
  for (int32_t it = 0; it < 4; ++it) {
    const int32_t w_idx = base + it * warps_per_block;
    if (w_idx >= words) {
      return;
    }
    const uint32_t word =
        static_cast<uint32_t>(__ldg(&bitmask[bm_row + w_idx]));
    if (word == 0xffffffffu) {
      continue;
    }
    const int32_t col = (w_idx << 5) + lane;
    if (col < vocab && ((word >> lane) & 1u) == 0u) {
      const int64_t off = log_row + col;
      logits[off] =
          static_cast<Scalar>(static_cast<float>(logits[off]) + mask_val_f);
    }
  }
}

__device__ __forceinline__ void find_kth_key_2pass(const uint16_t* s_keys,
                                                   int32_t count,
                                                   int32_t k,
                                                   uint32_t* hist,
                                                   uint16_t* kth_key,
                                                   int32_t* eq_budget) {
  __shared__ uint32_t warp_hist[8][256];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
#pragma unroll
  for (int32_t w = 0; w < 8; ++w) {
    warp_hist[w][tid] = 0u;
  }
  __syncthreads();
  for (int32_t i = tid; i < count; i += 256) {
    atomicAdd(&warp_hist[warp][s_keys[i] >> 8], 1u);
  }
  __syncthreads();
  uint32_t hsum = 0u;
#pragma unroll
  for (int32_t w = 0; w < 8; ++w) {
    hsum += warp_hist[w][tid];
  }
  hist[tid] = hsum;
  __syncthreads();
  __shared__ int32_t s_hi;
  __shared__ int32_t s_need;
  __shared__ int32_t s_lo;
  __shared__ int32_t s_eq;
  if (tid == 0) {
    int32_t acc = 0;
    int32_t hi = 0;
    for (int32_t b = 255; b >= 0; --b) {
      const int32_t c = static_cast<int32_t>(hist[b]);
      if (acc + c >= k) {
        hi = b;
        s_need = k - acc;
        break;
      }
      acc += c;
    }
    s_hi = hi;
  }
  __syncthreads();
#pragma unroll
  for (int32_t w = 0; w < 8; ++w) {
    warp_hist[w][tid] = 0u;
  }
  __syncthreads();
  const uint32_t target_hi = static_cast<uint32_t>(s_hi);
  for (int32_t i = tid; i < count; i += 256) {
    const uint16_t key = s_keys[i];
    if ((key >> 8) == target_hi) {
      atomicAdd(&warp_hist[warp][key & 0xffu], 1u);
    }
  }
  __syncthreads();
  uint32_t lsum = 0u;
#pragma unroll
  for (int32_t w = 0; w < 8; ++w) {
    lsum += warp_hist[w][tid];
  }
  hist[tid] = lsum;
  __syncthreads();
  if (tid == 0) {
    int32_t acc = 0;
    int32_t lo = 0;
    for (int32_t b = 255; b >= 0; --b) {
      const int32_t c = static_cast<int32_t>(hist[b]);
      if (acc + c >= s_need) {
        lo = b;
        s_eq = s_need - acc;
        break;
      }
      acc += c;
    }
    s_lo = lo;
  }
  __syncthreads();
  *kth_key = static_cast<uint16_t>((s_hi << 8) | s_lo);
  *eq_budget = s_eq;
}

__global__ void __launch_bounds__(256)
    bf16_topk_stage1_kernel(const uint16_t* __restrict__ logits_bits,
                            int32_t vocab,
                            int32_t k,
                            uint16_t* __restrict__ chunk_raw,
                            int32_t* __restrict__ chunk_idx) {
  __shared__ uint16_t s_raw[kFastTopKMaxChunkLen];
  __shared__ uint16_t s_keys[kFastTopKMaxChunkLen];
  __shared__ uint32_t hist[256];
  __shared__ uint32_t out_gt;
  __shared__ uint32_t out_eq;

  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t chunk = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t chunk_len = (vocab + kFastTopKChunks - 1) / kFastTopKChunks;
  const int32_t begin = chunk * chunk_len;
  const int32_t end = min(vocab, begin + chunk_len);
  const int32_t count = end - begin;
  const int64_t out_base =
      (static_cast<int64_t>(row) * kFastTopKChunks + chunk) * k;
  if (count <= 0) {
    for (int32_t i = tid; i < k; i += 256) {
      chunk_raw[out_base + i] = 0xff80u;
      chunk_idx[out_base + i] = -1;
    }
    return;
  }
  const uint16_t* row_bits =
      logits_bits + static_cast<int64_t>(row) * vocab + begin;

  if ((reinterpret_cast<uintptr_t>(row_bits) & 15u) == 0u && (count & 7) == 0) {
    const int32_t vec_count = count >> 3;
    const uint4* vec_in = reinterpret_cast<const uint4*>(row_bits);
    for (int32_t v = tid; v < vec_count; v += 256) {
      const uint4 raw = vec_in[v];
      const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
      const int32_t base = v << 3;
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const uint16_t r0 = static_cast<uint16_t>(w[j] & 0xffffu);
        const uint16_t r1 = static_cast<uint16_t>(w[j] >> 16);
        s_raw[base + 2 * j] = r0;
        s_raw[base + 2 * j + 1] = r1;
        s_keys[base + 2 * j] = bf16_bits_to_key(r0);
        s_keys[base + 2 * j + 1] = bf16_bits_to_key(r1);
      }
    }
  } else {
    for (int32_t i = tid; i < count; i += 256) {
      const uint16_t r = row_bits[i];
      s_raw[i] = r;
      s_keys[i] = bf16_bits_to_key(r);
    }
  }

  const int32_t out_k = min(k, count);
  uint16_t kth_key = 0;
  int32_t eq_budget = 0;
  find_kth_key_2pass(s_keys, count, out_k, hist, &kth_key, &eq_budget);
  if (tid == 0) {
    out_gt = 0u;
    out_eq = 0u;
  }
  __syncthreads();

  const int32_t eq_offset = out_k - eq_budget;
  for (int32_t i = tid; i < count; i += 256) {
    const uint16_t key = s_keys[i];
    if (key > kth_key) {
      const uint32_t pos = atomicAdd(&out_gt, 1u);
      chunk_raw[out_base + pos] = s_raw[i];
      chunk_idx[out_base + pos] = begin + i;
    } else if (key == kth_key) {
      const uint32_t pos = atomicAdd(&out_eq, 1u);
      if (static_cast<int32_t>(pos) < eq_budget) {
        chunk_raw[out_base + eq_offset + pos] = s_raw[i];
        chunk_idx[out_base + eq_offset + pos] = begin + i;
      }
    }
  }
  if (out_k < k) {
    for (int32_t i = out_k + tid; i < k; i += 256) {
      chunk_raw[out_base + i] = 0xff80u;
      chunk_idx[out_base + i] = -1;
    }
  }
}

__global__ void __launch_bounds__(256)
    bf16_topk_stage2_kernel(const uint16_t* __restrict__ chunk_raw,
                            const int32_t* __restrict__ chunk_idx,
                            int32_t k,
                            int32_t num_cands,
                            uint16_t* __restrict__ out_raw,
                            int64_t* __restrict__ out_idx) {
  __shared__ uint16_t s_raw[kFastTopKMaxChunkLen];
  __shared__ uint16_t s_keys[kFastTopKMaxChunkLen];
  __shared__ int32_t s_idx[kFastTopKMaxChunkLen];
  __shared__ uint32_t hist[256];
  __shared__ uint32_t out_gt;
  __shared__ uint32_t out_eq;
  __shared__ uint16_t win_raw[kFastTopKMaxK];
  __shared__ uint16_t win_key[kFastTopKMaxK];
  __shared__ int32_t win_idx[kFastTopKMaxK];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t in_base = static_cast<int64_t>(row) * num_cands;
  for (int32_t i = tid; i < num_cands; i += 256) {
    const int32_t idx = chunk_idx[in_base + i];
    const uint16_t raw = chunk_raw[in_base + i];
    s_idx[i] = idx;
    s_raw[i] = raw;
    s_keys[i] = (idx >= 0) ? bf16_bits_to_key(raw) : 0u;
  }

  uint16_t kth_key = 0;
  int32_t eq_budget = 0;
  find_kth_key_2pass(s_keys, num_cands, k, hist, &kth_key, &eq_budget);
  if (tid == 0) {
    out_gt = 0u;
    out_eq = 0u;
  }
  __syncthreads();

  const int32_t eq_offset = k - eq_budget;
  for (int32_t i = tid; i < num_cands; i += 256) {
    const int32_t idx = s_idx[i];
    if (idx < 0) {
      continue;
    }
    const uint16_t key = s_keys[i];
    if (key > kth_key) {
      const uint32_t pos = atomicAdd(&out_gt, 1u);
      win_raw[pos] = s_raw[i];
      win_key[pos] = key;
      win_idx[pos] = idx;
    } else if (key == kth_key) {
      const uint32_t pos = atomicAdd(&out_eq, 1u);
      if (static_cast<int32_t>(pos) < eq_budget) {
        win_raw[eq_offset + pos] = s_raw[i];
        win_key[eq_offset + pos] = key;
        win_idx[eq_offset + pos] = idx;
      }
    }
  }
  __syncthreads();

  if (tid < k) {
    const uint16_t my_key = win_key[tid];
    const int32_t my_idx = win_idx[tid];
    int32_t rank = 0;
    for (int32_t j = 0; j < k; ++j) {
      const uint16_t ok = win_key[j];
      const int32_t oi = win_idx[j];
      if (ok > my_key || (ok == my_key && oi < my_idx)) {
        ++rank;
      }
    }
    const int64_t out_off = static_cast<int64_t>(row) * k + rank;
    out_raw[out_off] = win_raw[tid];
    out_idx[out_off] = static_cast<int64_t>(my_idx);
  }
}

template <int32_t CHUNKS>
__global__ void __launch_bounds__(256)
    bf16_topk_stage1_tmax_kernel(const uint16_t* __restrict__ logits_bits,
                                 int32_t vocab,
                                 int32_t k,
                                 uint16_t* __restrict__ chunk_raw,
                                 int32_t* __restrict__ chunk_idx) {
  constexpr int32_t kCandCap = 512;
  __shared__ uint32_t s_hist_hi[256];
  __shared__ uint32_t s_hist_lo[256];
  __shared__ uint32_t s_wsum[8];
  __shared__ int32_t s_hi;
  __shared__ int32_t s_lo;
  __shared__ int32_t s_need;
  __shared__ uint32_t s_ncand;
  __shared__ uint32_t out_gt;
  __shared__ uint32_t out_eq;
  __shared__ uint16_t s_cand_raw[kCandCap];
  __shared__ uint16_t s_cand_key[kCandCap];
  __shared__ int32_t s_cand_idx[kCandCap];

  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t chunk = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t chunk_len = (vocab + CHUNKS - 1) / CHUNKS;
  const int32_t begin = chunk * chunk_len;
  const int32_t end = min(vocab, begin + chunk_len);
  const int32_t count = end - begin;
  const int64_t out_base = (static_cast<int64_t>(row) * CHUNKS + chunk) * k;
  if (count <= 0) {
    for (int32_t i = tid; i < k; i += 256) {
      chunk_raw[out_base + i] = 0xff80u;
      chunk_idx[out_base + i] = -1;
    }
    return;
  }
  const int32_t out_k = min(k, count);
  const uint16_t* row_bits =
      logits_bits + static_cast<int64_t>(row) * vocab + begin;
  const bool aligned =
      ((reinterpret_cast<uintptr_t>(row_bits) & 15u) == 0u) &&
      ((count & 7) == 0);
  const int32_t vc = count >> 3;

  s_hist_hi[tid] = 0u;
  s_hist_lo[tid] = 0u;
  if (tid == 0) {
    s_ncand = 0u;
    out_gt = 0u;
    out_eq = 0u;
  }

  bool run_fallback = !(aligned && vc >= 256);
  if (!run_fallback) {
    const uint4* vec_in = reinterpret_cast<const uint4*>(row_bits);
    uint16_t mx = 0u;
    for (int32_t v = tid; v < vc; v += 256) {
      const uint4 raw = vec_in[v];
      const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const uint16_t ka =
            bf16_bits_to_key(static_cast<uint16_t>(w[j] & 0xffffu));
        const uint16_t kb = bf16_bits_to_key(static_cast<uint16_t>(w[j] >> 16));
        if (ka > mx) {
          mx = ka;
        }
        if (kb > mx) {
          mx = kb;
        }
      }
    }
    __syncthreads();
    atomicAdd(&s_hist_hi[mx >> 8], 1u);
    __syncthreads();
    fast_hist256_select(s_hist_hi, s_wsum, out_k, tid, &s_hi, &s_need);
    __syncthreads();
    const int32_t hi = s_hi;
    const int32_t need = s_need;
    if ((mx >> 8) == hi) {
      atomicAdd(&s_hist_lo[mx & 0xffu], 1u);
    }
    __syncthreads();
    fast_hist256_select(s_hist_lo, s_wsum, need, tid, &s_lo, &s_need);
    __syncthreads();
    const uint16_t thresh = static_cast<uint16_t>((hi << 8) | s_lo);
    if (mx >= thresh) {
      for (int32_t v = tid; v < vc; v += 256) {
        const uint4 raw = vec_in[v];
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        const int32_t base = begin + (v << 3);
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          const uint16_t a = static_cast<uint16_t>(w[j] & 0xffffu);
          const uint16_t b = static_cast<uint16_t>(w[j] >> 16);
          const uint16_t ka = bf16_bits_to_key(a);
          const uint16_t kb = bf16_bits_to_key(b);
          if (ka >= thresh) {
            const uint32_t p = atomicAdd(&s_ncand, 1u);
            if (p < kCandCap) {
              s_cand_raw[p] = a;
              s_cand_key[p] = ka;
              s_cand_idx[p] = base + 2 * j;
            }
          }
          if (kb >= thresh) {
            const uint32_t p = atomicAdd(&s_ncand, 1u);
            if (p < kCandCap) {
              s_cand_raw[p] = b;
              s_cand_key[p] = kb;
              s_cand_idx[p] = base + 2 * j + 1;
            }
          }
        }
      }
    }
    __syncthreads();
    if (s_ncand <= kCandCap) {
      const int32_t nc = static_cast<int32_t>(s_ncand);
      for (int32_t i = tid; i < nc; i += 256) {
        const uint16_t ki = s_cand_key[i];
        const int32_t ii = s_cand_idx[i];
        int32_t rank = 0;
        for (int32_t j = 0; j < nc; ++j) {
          const uint16_t kj = s_cand_key[j];
          rank += (kj > ki) + (kj == ki && s_cand_idx[j] < ii);
        }
        if (rank < out_k) {
          chunk_raw[out_base + rank] = s_cand_raw[i];
          chunk_idx[out_base + rank] = ii;
        }
      }
    } else {
      run_fallback = true;
      s_hist_hi[tid] = 0u;
      s_hist_lo[tid] = 0u;
    }
  }
  if (run_fallback) {
    __syncthreads();
    for (int32_t i = tid; i < count; i += 256) {
      atomicAdd(&s_hist_hi[bf16_bits_to_key(row_bits[i]) >> 8], 1u);
    }
    __syncthreads();
    fast_hist256_select(s_hist_hi, s_wsum, out_k, tid, &s_hi, &s_need);
    __syncthreads();
    const int32_t hi = s_hi;
    const int32_t need = s_need;
    for (int32_t i = tid; i < count; i += 256) {
      const uint16_t key = bf16_bits_to_key(row_bits[i]);
      if ((key >> 8) == hi) {
        atomicAdd(&s_hist_lo[key & 0xffu], 1u);
      }
    }
    __syncthreads();
    fast_hist256_select(s_hist_lo, s_wsum, need, tid, &s_lo, &s_need);
    __syncthreads();
    const uint16_t kth = static_cast<uint16_t>((hi << 8) | s_lo);
    const int32_t eq_b = s_need;
    const int32_t eq_off = out_k - eq_b;
    for (int32_t i = tid; i < count; i += 256) {
      const uint16_t r = row_bits[i];
      const uint16_t key = bf16_bits_to_key(r);
      if (key > kth) {
        const uint32_t p = atomicAdd(&out_gt, 1u);
        chunk_raw[out_base + p] = r;
        chunk_idx[out_base + p] = begin + i;
      } else if (key == kth) {
        const uint32_t p = atomicAdd(&out_eq, 1u);
        if (static_cast<int32_t>(p) < eq_b) {
          chunk_raw[out_base + eq_off + p] = r;
          chunk_idx[out_base + eq_off + p] = begin + i;
        }
      }
    }
  }
  if (out_k < k) {
    for (int32_t i = out_k + tid; i < k; i += 256) {
      chunk_raw[out_base + i] = 0xff80u;
      chunk_idx[out_base + i] = -1;
    }
  }
}

template <int32_t CHUNKS>
__global__ void __launch_bounds__(256)
    bf16_topk_stage2_fast_kernel(const uint16_t* __restrict__ chunk_raw,
                                 const int32_t* __restrict__ chunk_idx,
                                 int32_t k,
                                 int32_t num_cands,
                                 uint16_t* __restrict__ out_raw,
                                 int64_t* __restrict__ out_idx) {
  constexpr int32_t kMaxCands = CHUNKS * kFastTopKMaxK;
  __shared__ uint16_t s_raw[kMaxCands];
  __shared__ uint16_t s_keys[kMaxCands];
  __shared__ int32_t s_idx[kMaxCands];
  __shared__ uint32_t s_hist_hi[256];
  __shared__ uint32_t s_hist_lo[256];
  __shared__ uint32_t s_wsum[8];
  __shared__ int32_t s_hi;
  __shared__ int32_t s_lo;
  __shared__ int32_t s_need;
  __shared__ uint32_t out_gt;
  __shared__ uint32_t out_eq;
  __shared__ uint16_t win_raw[kFastTopKMaxK];
  __shared__ uint16_t win_key[kFastTopKMaxK];
  __shared__ int32_t win_idx[kFastTopKMaxK];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t in_base = static_cast<int64_t>(row) * num_cands;
  s_hist_hi[tid] = 0u;
  s_hist_lo[tid] = 0u;
  if (tid == 0) {
    out_gt = 0u;
    out_eq = 0u;
  }
  for (int32_t i = tid; i < num_cands; i += 256) {
    const int32_t idx = chunk_idx[in_base + i];
    const uint16_t raw = chunk_raw[in_base + i];
    s_idx[i] = idx;
    s_raw[i] = raw;
    s_keys[i] = (idx >= 0) ? bf16_bits_to_key(raw) : 0u;
  }
  __syncthreads();
  for (int32_t i = tid; i < num_cands; i += 256) {
    if (s_idx[i] >= 0) {
      atomicAdd(&s_hist_hi[s_keys[i] >> 8], 1u);
    }
  }
  __syncthreads();
  fast_hist256_select(s_hist_hi, s_wsum, k, tid, &s_hi, &s_need);
  __syncthreads();
  const int32_t hi = s_hi;
  const int32_t need = s_need;
  for (int32_t i = tid; i < num_cands; i += 256) {
    if (s_idx[i] >= 0 && (s_keys[i] >> 8) == hi) {
      atomicAdd(&s_hist_lo[s_keys[i] & 0xffu], 1u);
    }
  }
  __syncthreads();
  fast_hist256_select(s_hist_lo, s_wsum, need, tid, &s_lo, &s_need);
  __syncthreads();
  const uint16_t kth = static_cast<uint16_t>((hi << 8) | s_lo);
  const int32_t eq_b = s_need;
  const int32_t eq_off = k - eq_b;
  for (int32_t i = tid; i < num_cands; i += 256) {
    const int32_t idx = s_idx[i];
    if (idx < 0) {
      continue;
    }
    const uint16_t key = s_keys[i];
    if (key > kth) {
      const uint32_t p = atomicAdd(&out_gt, 1u);
      win_raw[p] = s_raw[i];
      win_key[p] = key;
      win_idx[p] = idx;
    } else if (key == kth) {
      const uint32_t p = atomicAdd(&out_eq, 1u);
      if (static_cast<int32_t>(p) < eq_b) {
        win_raw[eq_off + p] = s_raw[i];
        win_key[eq_off + p] = key;
        win_idx[eq_off + p] = idx;
      }
    }
  }
  __syncthreads();
  if (tid < k) {
    const uint16_t my_key = win_key[tid];
    const int32_t my_idx = win_idx[tid];
    int32_t rank = 0;
    for (int32_t j = 0; j < k; ++j) {
      rank += (win_key[j] > my_key) +
              (win_key[j] == my_key && win_idx[j] < my_idx);
    }
    const int64_t out_off = static_cast<int64_t>(row) * k + rank;
    out_raw[out_off] = win_raw[tid];
    out_idx[out_off] = static_cast<int64_t>(my_idx);
  }
}

}  // namespace

bool apply_token_bitmask_inplace_musa(torch::Tensor& logits,
                                      const torch::Tensor& bitmask,
                                      float disallowed_mask) {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_MUSA_FUSED_BITMASK");
    return env == nullptr || env[0] != '0';
  }();
  if (!enabled || !logits.defined() || !bitmask.defined() ||
      logits.dim() != 2 || bitmask.dim() != 2 || !logits.is_contiguous() ||
      !bitmask.is_contiguous() || logits.device() != bitmask.device() ||
      !(logits.is_cuda() || logits.is_privateuseone()) ||
      logits.size(0) != bitmask.size(0)) {
    return false;
  }
  const int64_t batch = logits.size(0);
  const int64_t vocab = logits.size(1);
  const int64_t words = (vocab + 31) / 32;
  if (batch == 0 || vocab == 0 || bitmask.size(1) != words) {
    return false;
  }
  if (bitmask.scalar_type() != torch::kInt32 &&
      bitmask.scalar_type() != torch::kInt64) {
    return false;
  }
  if (logits.scalar_type() != torch::kBFloat16 &&
      logits.scalar_type() != torch::kFloat16 &&
      logits.scalar_type() != torch::kFloat32) {
    return false;
  }
  const at::cuda::OptionalCUDAGuard device_guard(device_of(logits));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr int32_t kWordsPerBlock = 32;  // 8 warps * 4 words/warp
  const dim3 grid(
      static_cast<uint32_t>((words + kWordsPerBlock - 1) / kWordsPerBlock),
      static_cast<uint32_t>(batch));
  auto launch_typed = [&](auto* lptr) {
    using Scalar = std::remove_pointer_t<decltype(lptr)>;
    if (bitmask.scalar_type() == torch::kInt32) {
      apply_token_bitmask_inplace_grid_kernel<Scalar, int32_t>
          <<<grid, 256, 0, stream>>>(lptr,
                                     bitmask.data_ptr<int32_t>(),
                                     static_cast<int32_t>(vocab),
                                     static_cast<int32_t>(words),
                                     disallowed_mask);
    } else {
      apply_token_bitmask_inplace_grid_kernel<Scalar, int64_t>
          <<<grid, 256, 0, stream>>>(lptr,
                                     bitmask.data_ptr<int64_t>(),
                                     static_cast<int32_t>(vocab),
                                     static_cast<int32_t>(words),
                                     disallowed_mask);
    }
  };
  if (logits.scalar_type() == torch::kBFloat16) {
    launch_typed(
        reinterpret_cast<__mt_bfloat16*>(logits.data_ptr<at::BFloat16>()));
  } else if (logits.scalar_type() == torch::kFloat16) {
    launch_typed(reinterpret_cast<__half*>(logits.data_ptr<at::Half>()));
  } else {
    launch_typed(logits.data_ptr<float>());
  }
  C10_CUDA_CHECK(cudaGetLastError());
  return true;
}

std::pair<torch::Tensor, torch::Tensor> bf16_top_k_musa(
    const torch::Tensor& logits,
    int64_t top_k) {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_MUSA_FAST_BF16_TOPK");
    return env == nullptr || env[0] != '0';
  }();
  if (!enabled || !logits.defined() || logits.dim() != 2 ||
      !logits.is_contiguous() ||
      !(logits.is_cuda() || logits.is_privateuseone()) ||
      logits.scalar_type() != torch::kBFloat16 || top_k < 1 ||
      top_k > kFastTopKMaxK) {
    return {};
  }
  const int64_t rows = logits.size(0);
  const int64_t vocab = logits.size(1);
  if (rows == 0 || vocab < 16 * top_k) {
    return {};
  }
  const bool use_fastscan = fastscan_topk_enabled();
  if (use_fastscan) {
    const bool use_32 = (rows <= 8) && (vocab >= 32 * top_k);
    const int32_t chunks = use_32 ? 32 : 16;
    const at::cuda::OptionalCUDAGuard device_guard(device_of(logits));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int32_t k = static_cast<int32_t>(top_k);
    const int32_t num_cands = chunks * k;
    auto chunk_raw = torch::empty({rows, num_cands}, logits.options());
    auto chunk_idx =
        torch::empty({rows, num_cands}, logits.options().dtype(torch::kInt32));
    auto out_vals = torch::empty({rows, top_k}, logits.options());
    auto out_idx =
        torch::empty({rows, top_k}, logits.options().dtype(torch::kInt64));
    const auto* logits_u16 =
        reinterpret_cast<const uint16_t*>(logits.data_ptr<at::BFloat16>());
    auto* raw_u16 =
        reinterpret_cast<uint16_t*>(chunk_raw.data_ptr<at::BFloat16>());
    auto* idx_i32 = chunk_idx.data_ptr<int32_t>();
    auto* out_u16 =
        reinterpret_cast<uint16_t*>(out_vals.data_ptr<at::BFloat16>());
    auto* out_i64 = out_idx.data_ptr<int64_t>();
    if (use_32) {
      bf16_topk_stage1_tmax_kernel<32>
          <<<dim3(32, static_cast<uint32_t>(rows)), 256, 0, stream>>>(
              logits_u16, static_cast<int32_t>(vocab), k, raw_u16, idx_i32);
      bf16_topk_stage2_fast_kernel<32>
          <<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
              raw_u16, idx_i32, k, num_cands, out_u16, out_i64);
    } else {
      bf16_topk_stage1_tmax_kernel<16>
          <<<dim3(16, static_cast<uint32_t>(rows)), 256, 0, stream>>>(
              logits_u16, static_cast<int32_t>(vocab), k, raw_u16, idx_i32);
      bf16_topk_stage2_fast_kernel<16>
          <<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
              raw_u16, idx_i32, k, num_cands, out_u16, out_i64);
    }
    C10_CUDA_CHECK(cudaGetLastError());
    return {out_vals, out_idx};
  }
  if (vocab < kFastTopKChunks * top_k ||
      (vocab + kFastTopKChunks - 1) / kFastTopKChunks > kFastTopKMaxChunkLen ||
      kFastTopKChunks * top_k > kFastTopKMaxChunkLen) {
    return {};
  }
  const at::cuda::OptionalCUDAGuard device_guard(device_of(logits));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int32_t k = static_cast<int32_t>(top_k);
  const int32_t num_cands = kFastTopKChunks * k;
  auto chunk_raw = torch::empty({rows, num_cands}, logits.options());
  auto chunk_idx =
      torch::empty({rows, num_cands}, logits.options().dtype(torch::kInt32));
  auto out_vals = torch::empty({rows, top_k}, logits.options());
  auto out_idx =
      torch::empty({rows, top_k}, logits.options().dtype(torch::kInt64));

  bf16_topk_stage1_kernel<<<dim3(kFastTopKChunks, static_cast<uint32_t>(rows)),
                            256,
                            0,
                            stream>>>(
      reinterpret_cast<const uint16_t*>(logits.data_ptr<at::BFloat16>()),
      static_cast<int32_t>(vocab),
      k,
      reinterpret_cast<uint16_t*>(chunk_raw.data_ptr<at::BFloat16>()),
      chunk_idx.data_ptr<int32_t>());
  bf16_topk_stage2_kernel<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(chunk_raw.data_ptr<at::BFloat16>()),
      chunk_idx.data_ptr<int32_t>(),
      k,
      num_cands,
      reinterpret_cast<uint16_t*>(out_vals.data_ptr<at::BFloat16>()),
      out_idx.data_ptr<int64_t>());
  C10_CUDA_CHECK(cudaGetLastError());
  return {out_vals, out_idx};
}

namespace {

__device__ __forceinline__ float read_penalty_f32(const void* ptr,
                                                  int32_t dt,
                                                  int64_t idx) {
  if (dt == 0) {
    return static_cast<const float*>(ptr)[idx];
  }
  if (dt == 1) {
    const uint16_t b = static_cast<const uint16_t*>(ptr)[idx];
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
  }
  return __half2float(static_cast<const __half*>(ptr)[idx]);
}

inline int32_t penalty_dtype_code(torch::ScalarType dt) {
  if (dt == torch::kFloat32) return 0;
  if (dt == torch::kBFloat16) return 1;
  if (dt == torch::kFloat16) return 2;
  return -1;
}

template <typename Scalar, typename IdT>
__global__ void __launch_bounds__(256)
    apply_penalties_fused_kernel(Scalar* __restrict__ logits,
                                 const IdT* __restrict__ unique_ids,
                                 const int32_t* __restrict__ unique_counts,
                                 const int32_t* __restrict__ unique_lens,
                                 const void* __restrict__ freq_p,
                                 const void* __restrict__ pres_p,
                                 const void* __restrict__ rep_p,
                                 int32_t fp_dt,
                                 int32_t pp_dt,
                                 int32_t rp_dt,
                                 int64_t ids_s0,
                                 int64_t ids_s1,
                                 int64_t cnt_s0,
                                 int64_t cnt_s1,
                                 int64_t lens_s0,
                                 int64_t fp_s0,
                                 int64_t pp_s0,
                                 int64_t rp_s0,
                                 int32_t vocab,
                                 int32_t max_len) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t col =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  const int32_t len =
      (unique_lens != nullptr) ? unique_lens[row * lens_s0] : max_len;
  if (col >= len || col >= max_len) {
    return;
  }
  const int64_t id_off =
      static_cast<int64_t>(row) * ids_s0 + static_cast<int64_t>(col) * ids_s1;
  const int64_t tid = static_cast<int64_t>(unique_ids[id_off]);
  if (tid < 0 || tid >= vocab) {
    return;
  }
  const int64_t log_off = static_cast<int64_t>(row) * vocab + tid;
  float x = static_cast<float>(logits[log_off]);
  const bool has_fp = (freq_p != nullptr && pres_p != nullptr);
  const bool has_rep = (rep_p != nullptr);
  if (has_fp) {
    const int64_t cnt_off =
        static_cast<int64_t>(row) * cnt_s0 + static_cast<int64_t>(col) * cnt_s1;
    const int32_t cnt =
        (unique_counts != nullptr) ? unique_counts[cnt_off] : 0;
    const float fp = read_penalty_f32(freq_p, fp_dt, row * fp_s0);
    const float pp = read_penalty_f32(pres_p, pp_dt, row * pp_s0);
    // Match ATen score.sub_(cnt * fp); score.sub_((cnt > 0) * pp) rounding.
    x = static_cast<float>(static_cast<Scalar>(x - static_cast<float>(cnt) * fp));
    if (cnt > 0) {
      x = static_cast<float>(static_cast<Scalar>(x - pp));
    }
  }
  if (has_rep) {
    const float rp = read_penalty_f32(rep_p, rp_dt, row * rp_s0);
    x = (x < 0.0f) ? (x * rp) : (x / rp);
  }
  logits[log_off] = static_cast<Scalar>(x);
}

}  // namespace

bool apply_penalties_fused_musa(torch::Tensor& logits,
                                const torch::Tensor& unique_token_ids,
                                const torch::Tensor& unique_token_counts,
                                const torch::Tensor& unique_token_lens,
                                const torch::Tensor& frequency_penalties,
                                const torch::Tensor& presence_penalties,
                                const torch::Tensor& repetition_penalties) {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_MUSA_FUSED_PENALTIES");
    return env == nullptr || env[0] != '0';
  }();
  if (!enabled || !logits.defined() || logits.dim() != 2 ||
      !logits.is_contiguous() ||
      !(logits.is_cuda() || logits.is_privateuseone())) {
    return false;
  }
  const bool has_freq = frequency_penalties.defined();
  const bool has_pres = presence_penalties.defined();
  const bool has_rep = repetition_penalties.defined();
  if (!has_freq && !has_rep) {
    return true;
  }
  if (has_freq != has_pres) {
    return false;
  }
  const int64_t rows = logits.size(0);
  const int64_t vocab = logits.size(1);
  if (rows == 0 || vocab == 0) {
    return true;
  }
  if (!unique_token_ids.defined() || unique_token_ids.dim() != 2 ||
      unique_token_ids.size(0) != rows ||
      unique_token_ids.stride(0) < 0 || unique_token_ids.stride(1) < 0 ||
      (unique_token_ids.scalar_type() != torch::kInt64 &&
       unique_token_ids.scalar_type() != torch::kInt32)) {
    return false;
  }
  const int64_t max_len = unique_token_ids.size(1);
  if (max_len == 0) {
    return true;
  }
  const auto dtype = logits.scalar_type();
  if (dtype != torch::kBFloat16 && dtype != torch::kFloat16 &&
      dtype != torch::kFloat32) {
    return false;
  }
  int32_t fp_dt = -1;
  int32_t pp_dt = -1;
  int32_t rp_dt = -1;
  int64_t cnt_s0 = 0;
  int64_t cnt_s1 = 0;
  int64_t fp_s0 = 0;
  int64_t pp_s0 = 0;
  int64_t rp_s0 = 0;
  if (has_freq) {
    fp_dt = penalty_dtype_code(frequency_penalties.scalar_type());
    pp_dt = penalty_dtype_code(presence_penalties.scalar_type());
    if (!unique_token_counts.defined() || unique_token_counts.dim() != 2 ||
        unique_token_counts.scalar_type() != torch::kInt32 ||
        unique_token_counts.size(0) != rows ||
        unique_token_counts.size(1) != max_len ||
        unique_token_counts.stride(0) < 0 ||
        unique_token_counts.stride(1) < 0 ||
        frequency_penalties.dim() != 1 || frequency_penalties.size(0) != rows ||
        frequency_penalties.stride(0) < 0 || fp_dt < 0 ||
        presence_penalties.dim() != 1 || presence_penalties.size(0) != rows ||
        presence_penalties.stride(0) < 0 || pp_dt < 0) {
      return false;
    }
    cnt_s0 = unique_token_counts.stride(0);
    cnt_s1 = unique_token_counts.stride(1);
    fp_s0 = frequency_penalties.stride(0);
    pp_s0 = presence_penalties.stride(0);
  }
  if (has_rep) {
    rp_dt = penalty_dtype_code(repetition_penalties.scalar_type());
    if (repetition_penalties.dim() != 1 ||
        repetition_penalties.size(0) != rows ||
        repetition_penalties.stride(0) < 0 || rp_dt < 0) {
      return false;
    }
    rp_s0 = repetition_penalties.stride(0);
  }
  const int32_t* lens_ptr = nullptr;
  int64_t lens_s0 = 0;
  if (unique_token_lens.defined()) {
    if (unique_token_lens.dim() != 1 ||
        unique_token_lens.scalar_type() != torch::kInt32 ||
        unique_token_lens.size(0) != rows ||
        unique_token_lens.stride(0) < 0) {
      return false;
    }
    lens_ptr = unique_token_lens.data_ptr<int32_t>();
    lens_s0 = unique_token_lens.stride(0);
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(logits));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr int32_t kBlock = 256;
  const dim3 grid(static_cast<uint32_t>((max_len + kBlock - 1) / kBlock),
                  static_cast<uint32_t>(rows));
  const int32_t* counts_ptr =
      has_freq ? unique_token_counts.data_ptr<int32_t>() : nullptr;
  const void* fp_ptr = has_freq ? frequency_penalties.data_ptr() : nullptr;
  const void* pp_ptr = has_freq ? presence_penalties.data_ptr() : nullptr;
  const void* rp_ptr = has_rep ? repetition_penalties.data_ptr() : nullptr;
  const int64_t ids_s0 = unique_token_ids.stride(0);
  const int64_t ids_s1 = unique_token_ids.stride(1);

  auto launch_typed = [&](auto* lptr) {
    using Scalar = std::remove_pointer_t<decltype(lptr)>;
    if (unique_token_ids.scalar_type() == torch::kInt64) {
      apply_penalties_fused_kernel<Scalar, int64_t><<<grid, kBlock, 0, stream>>>(
          lptr,
          unique_token_ids.data_ptr<int64_t>(),
          counts_ptr,
          lens_ptr,
          fp_ptr,
          pp_ptr,
          rp_ptr,
          fp_dt,
          pp_dt,
          rp_dt,
          ids_s0,
          ids_s1,
          cnt_s0,
          cnt_s1,
          lens_s0,
          fp_s0,
          pp_s0,
          rp_s0,
          static_cast<int32_t>(vocab),
          static_cast<int32_t>(max_len));
    } else {
      apply_penalties_fused_kernel<Scalar, int32_t><<<grid, kBlock, 0, stream>>>(
          lptr,
          unique_token_ids.data_ptr<int32_t>(),
          counts_ptr,
          lens_ptr,
          fp_ptr,
          pp_ptr,
          rp_ptr,
          fp_dt,
          pp_dt,
          rp_dt,
          ids_s0,
          ids_s1,
          cnt_s0,
          cnt_s1,
          lens_s0,
          fp_s0,
          pp_s0,
          rp_s0,
          static_cast<int32_t>(vocab),
          static_cast<int32_t>(max_len));
    }
  };

  if (dtype == torch::kBFloat16) {
    launch_typed(
        reinterpret_cast<__mt_bfloat16*>(logits.data_ptr<at::BFloat16>()));
  } else if (dtype == torch::kFloat16) {
    launch_typed(reinterpret_cast<__half*>(logits.data_ptr<at::Half>()));
  } else {
    launch_typed(logits.data_ptr<float>());
  }
  C10_CUDA_CHECK(cudaGetLastError());
  return true;
}

namespace {

__device__ __forceinline__ float read_f32_maybe_bf16(const void* ptr,
                                                     bool is_bf16,
                                                     int64_t idx) {
  if (is_bf16) {
    const uint16_t b = static_cast<const uint16_t*>(ptr)[idx];
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
  }
  return static_cast<const float*>(ptr)[idx];
}

// One warp (32 lanes) per row, k <= 64 (2 elements per lane).
// Replaces ~12 small ATen ops (temp div, top_k mask, softmax, cumsum, top_p
// mask, final softmax) with zero shared memory and zero __syncthreads().
__global__ void __launch_bounds__(128)
    apply_topk_temp_topp_window_kernel(const void* __restrict__ sorted_vals,
                                       bool vals_bf16,
                                       const void* __restrict__ temperatures,
                                       bool temp_bf16,
                                       int64_t temp_s0,
                                       const void* __restrict__ top_k_ptr,
                                       bool topk_i64,
                                       int64_t topk_s0,
                                       const void* __restrict__ top_p_ptr,
                                       bool topp_bf16,
                                       int64_t topp_s0,
                                       float* __restrict__ out_vals,
                                       float* __restrict__ out_probs,
                                       int32_t rows,
                                       int32_t k) {
  const int32_t row =
      static_cast<int32_t>(blockIdx.x) * 4 + (static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  if (row >= rows) {
    return;
  }
  float t = 1.0f;
  if (temperatures != nullptr) {
    t = read_f32_maybe_bf16(temperatures, temp_bf16, row * temp_s0);
    if (t == 0.0f) {
      t = 1.0f;
    }
  }
  int32_t k_lim = k;
  if (top_k_ptr != nullptr) {
    const int64_t kv =
        topk_i64
            ? static_cast<const int64_t*>(top_k_ptr)[row * topk_s0]
            : static_cast<int64_t>(
                  static_cast<const int32_t*>(top_k_ptr)[row * topk_s0]);
    k_lim = static_cast<int32_t>(kv < 1 ? 1 : (kv > k ? k : kv));
  }
  const int64_t row_off = static_cast<int64_t>(row) * k;
  const int32_t c0 = lane;
  const int32_t c1 = lane + 32;
  float v0 = -INFINITY;
  float v1 = -INFINITY;
  if (c0 < k_lim) {
    v0 = read_f32_maybe_bf16(sorted_vals, vals_bf16, row_off + c0) / t;
  }
  if (c1 < k_lim) {
    v1 = read_f32_maybe_bf16(sorted_vals, vals_bf16, row_off + c1) / t;
  }

  // First softmax (only needed if top_p is active OR directly returned if no top_p).
  float m = fmaxf(v0, v1);
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
  }
  const float e0 = (c0 < k_lim && isfinite(m)) ? expf(v0 - m) : ((c0 < k_lim && v0 == m) ? 1.0f : 0.0f);
  const float e1 = (c1 < k_lim && isfinite(m)) ? expf(v1 - m) : ((c1 < k_lim && v1 == m) ? 1.0f : 0.0f);
  float s = e0 + e1;
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, off);
  }
  float p0 = (s > 0.0f) ? (e0 / s) : 0.0f;
  float p1 = (s > 0.0f) ? (e1 / s) : 0.0f;

  if (top_p_ptr != nullptr) {
    const float p_lim = read_f32_maybe_bf16(top_p_ptr, topp_bf16, row * topp_s0);
    float cum0 = p0;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
      const float n = __shfl_up_sync(0xffffffffu, cum0, off);
      if (lane >= off) {
        cum0 += n;
      }
    }
    const float sum_lo = __shfl_sync(0xffffffffu, cum0, 31);
    float cum1 = p1;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
      const float n = __shfl_up_sync(0xffffffffu, cum1, off);
      if (lane >= off) {
        cum1 += n;
      }
    }
    cum1 += sum_lo;
    // Match logits_utils.cpp: keep token crossing threshold and always keep col 0.
    if (c0 > 0 && (cum0 - p0) > p_lim) {
      v0 = -INFINITY;
    }
    if (c1 < k && (cum1 - p1) > p_lim) {
      v1 = -INFINITY;
    }
    // Recompute final probs over surviving entries.
    float m2 = fmaxf(v0, v1);
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, off));
    }
    const float f0 = (c0 < k_lim && isfinite(m2) && isfinite(v0)) ? expf(v0 - m2) : ((c0 < k_lim && v0 == m2 && m2 != -INFINITY) ? 1.0f : 0.0f);
    const float f1 = (c1 < k_lim && isfinite(m2) && isfinite(v1)) ? expf(v1 - m2) : ((c1 < k_lim && v1 == m2 && m2 != -INFINITY) ? 1.0f : 0.0f);
    float s2 = f0 + f1;
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      s2 += __shfl_xor_sync(0xffffffffu, s2, off);
    }
    p0 = (s2 > 0.0f) ? (f0 / s2) : 0.0f;
    p1 = (s2 > 0.0f) ? (f1 / s2) : 0.0f;
  }

  if (c0 < k) {
    out_vals[row_off + c0] = v0;
    out_probs[row_off + c0] = p0;
  }
  if (c1 < k) {
    out_vals[row_off + c1] = v1;
    out_probs[row_off + c1] = p1;
  }
}

}  // namespace

std::pair<torch::Tensor, torch::Tensor> apply_topk_temp_topp_window_musa(
    const torch::Tensor& sorted_vals,
    const torch::Tensor& temperatures,
    const torch::Tensor& top_k,
    const torch::Tensor& top_p) {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_MUSA_FUSED_TOPK_WINDOW");
    return env == nullptr || env[0] != '0';
  }();
  if (!enabled || !sorted_vals.defined() || sorted_vals.dim() != 2 ||
      !sorted_vals.is_contiguous() ||
      !(sorted_vals.is_cuda() || sorted_vals.is_privateuseone()) ||
      (sorted_vals.scalar_type() != torch::kBFloat16 &&
       sorted_vals.scalar_type() != torch::kFloat32)) {
    return {};
  }
  const int64_t rows = sorted_vals.size(0);
  const int64_t k = sorted_vals.size(1);
  if (rows == 0 || k < 1 || k > 64) {
    return {};
  }
  const bool has_t = temperatures.defined();
  const bool has_k = top_k.defined();
  const bool has_p = top_p.defined();
  if (has_t && (temperatures.dim() != 1 || temperatures.size(0) != rows ||
                temperatures.stride(0) < 0 ||
                (temperatures.scalar_type() != torch::kBFloat16 &&
                 temperatures.scalar_type() != torch::kFloat32))) {
    return {};
  }
  if (has_k && (top_k.dim() != 1 || top_k.size(0) != rows ||
                top_k.stride(0) < 0 ||
                (top_k.scalar_type() != torch::kInt64 &&
                 top_k.scalar_type() != torch::kInt32))) {
    return {};
  }
  if (has_p && (top_p.dim() != 1 || top_p.size(0) != rows ||
                top_p.stride(0) < 0 ||
                (top_p.scalar_type() != torch::kBFloat16 &&
                 top_p.scalar_type() != torch::kFloat32))) {
    return {};
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(sorted_vals));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto fp32_opts = sorted_vals.options().dtype(torch::kFloat32);
  auto out_vals = torch::empty({rows, k}, fp32_opts);
  auto out_probs = torch::empty({rows, k}, fp32_opts);
  const int32_t grid = static_cast<int32_t>((rows + 3) / 4);
  apply_topk_temp_topp_window_kernel<<<grid, 128, 0, stream>>>(
      sorted_vals.data_ptr(),
      sorted_vals.scalar_type() == torch::kBFloat16,
      has_t ? temperatures.data_ptr() : nullptr,
      has_t && temperatures.scalar_type() == torch::kBFloat16,
      has_t ? temperatures.stride(0) : 0,
      has_k ? top_k.data_ptr() : nullptr,
      has_k && top_k.scalar_type() == torch::kInt64,
      has_k ? top_k.stride(0) : 0,
      has_p ? top_p.data_ptr() : nullptr,
      has_p && top_p.scalar_type() == torch::kBFloat16,
      has_p ? top_p.stride(0) : 0,
      out_vals.data_ptr<float>(),
      out_probs.data_ptr<float>(),
      static_cast<int32_t>(rows),
      static_cast<int32_t>(k));
  C10_CUDA_CHECK(cudaGetLastError());
  return {out_vals, out_probs};
}

}  // namespace xllm::kernel::musa

