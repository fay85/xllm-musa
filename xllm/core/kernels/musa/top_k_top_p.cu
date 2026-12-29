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

#include <ATen/Dispatch.h>
#include <torch/torch.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <cmath>
#include <cstdint>
#include <cub/block/block_scan.cuh>
#include <limits>
#include <type_traits>

#include "core/kernels/musa/sampling.cuh"
#include "core/kernels/musa/sampling.h"

namespace xllm::kernel::musa {

namespace {

constexpr int32_t kTopKPThreads = 512;
constexpr int32_t kTopKPWarps = kTopKPThreads / 32;
constexpr int32_t kSmallTopKMax = 2048;

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
  if (isnan(v)) {
    v = -INFINITY;
  }
  if (v == 0.0f) {
    v = 0.0f;
  }
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t k) {
  const uint32_t u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
  return __uint_as_float(u);
}

template <typename T>
__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
  for (int32_t offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ float block_max_f(float v, float* warp_buf) {
  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  v = warp_max_f<float>(v);
  if (lane == 0) {
    warp_buf[warp] = v;
  }
  __syncthreads();
  float res = -INFINITY;
  if (warp == 0) {
    res = (lane < kTopKPWarps) ? warp_buf[lane] : -INFINITY;
    res = warp_max_f<float>(res);
    if (lane == 0) {
      warp_buf[0] = res;
    }
  }
  __syncthreads();
  return warp_buf[0];
}

__device__ __forceinline__ float block_sum_f(float v, float* warp_buf) {
  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
#pragma unroll
  for (int32_t offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  if (lane == 0) {
    warp_buf[warp] = v;
  }
  __syncthreads();
  float res = 0.0f;
  if (warp == 0) {
    res = (lane < kTopKPWarps) ? warp_buf[lane] : 0.0f;
#pragma unroll
    for (int32_t offset = 8; offset > 0; offset >>= 1) {
      res += __shfl_down_sync(0xffffffffu, res, offset);
    }
    if (lane == 0) {
      warp_buf[0] = res;
    }
  }
  __syncthreads();
  return warp_buf[0];
}

__device__ __forceinline__ uint32_t block_sum_u32(uint32_t v,
                                                  uint32_t* warp_buf) {
  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
#pragma unroll
  for (int32_t offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  if (lane == 0) {
    warp_buf[warp] = v;
  }
  __syncthreads();
  uint32_t res = 0u;
  if (warp == 0) {
    res = (lane < kTopKPWarps) ? warp_buf[lane] : 0u;
#pragma unroll
    for (int32_t offset = 8; offset > 0; offset >>= 1) {
      res += __shfl_down_sync(0xffffffffu, res, offset);
    }
    if (lane == 0) {
      warp_buf[0] = res;
    }
  }
  __syncthreads();
  return warp_buf[0];
}

__device__ __forceinline__ int32_t coarse_bucket_16(float v, float row_max) {
  if (!isfinite(v)) {
    return 16;
  }
  const float diff = v - row_max;
  if (diff <= -15.0f) {
    return 15;
  }
  const int32_t b = static_cast<int32_t>(-diff);
  return b < 0 ? 0 : (b > 15 ? 15 : b);
}

template <typename T, typename Fn>
__device__ __forceinline__ void for_each_row_elem(const T* __restrict__ row,
                                                  int32_t vocab,
                                                  bool vec_aligned,
                                                  Fn&& fn) {
  constexpr int32_t kVec = 16 / static_cast<int32_t>(sizeof(T));
  if (vec_aligned) {
    const int32_t nvec = vocab / kVec;
    const uint4* vptr = reinterpret_cast<const uint4*>(row);
    for (int32_t vi = threadIdx.x; vi < nvec; vi += kTopKPThreads) {
      alignas(16) T buf[kVec];
      *reinterpret_cast<uint4*>(buf) = vptr[vi];
      const int32_t base = vi * kVec;
#pragma unroll
      for (int32_t j = 0; j < kVec; ++j) {
        fn(base + j, static_cast<float>(buf[j]));
      }
    }
  } else {
    for (int32_t i = threadIdx.x; i < vocab; i += kTopKPThreads) {
      fn(i, static_cast<float>(row[i]));
    }
  }
}

// Only a split boundary bucket needs a tie break. Scan it in token order
// so radix selection agrees with the bitonic sort's (score, -token) order.
template <typename T>
__device__ __forceinline__ int32_t last_kept_token(const T* row,
                                                   int32_t vocab,
                                                   uint32_t pivot,
                                                   uint32_t mask,
                                                   int32_t keep,
                                                   uint32_t count) {
  if (keep <= 0) {
    return -1;
  }
  if (static_cast<uint32_t>(keep) >= count) {
    return vocab - 1;
  }
  using CountScan = cub::BlockScan<int32_t, kTopKPThreads>;
  __shared__ typename CountScan::TempStorage scan;
  __shared__ uint32_t matches[kTopKPThreads];
  __shared__ int32_t cutoff;
  const int32_t tid = threadIdx.x;
  constexpr int32_t kTile = kTopKPThreads * 32;
  for (int64_t base = 0; base < vocab; base += kTile) {
    const int32_t width = min(kTile, vocab - static_cast<int32_t>(base));
    for (int32_t i = tid; i < ((width + 31) & ~31); i += kTopKPThreads) {
      const bool equal =
          i < width &&
          (float_to_ordered_u32(static_cast<float>(row[base + i])) & mask) ==
              pivot;
      const uint32_t bits = __ballot_sync(0xffffffffu, equal);
      if ((tid & 31) == 0) {
        matches[i / 32] = bits;
      }
    }
    __syncthreads();
    uint32_t bits = tid * 32 < width ? matches[tid] : 0u;
    const int32_t n = __popc(bits);
    int32_t before = 0;
    int32_t total = 0;
    CountScan(scan).ExclusiveSum(n, before, total);
    __syncthreads();
    if (keep <= total) {
      if (before < keep && keep <= before + n) {
        for (int32_t rank = before + 1; rank < keep; ++rank) {
          bits &= bits - 1;
        }
        cutoff = static_cast<int32_t>(base) + tid * 32 + __ffs(bits) - 1;
      }
      __syncthreads();
      return cutoff;
    }
    keep -= total;
  }
  return -1;
}

template <typename T>
__device__ __forceinline__ void mask_row_by_threshold(T* __restrict__ row,
                                                      int32_t vocab,
                                                      bool vec_aligned,
                                                      uint32_t pivot,
                                                      uint32_t pivot_mask,
                                                      int32_t cutoff) {
  const T neg_inf = static_cast<T>(-INFINITY);
  constexpr int32_t kVec = 16 / static_cast<int32_t>(sizeof(T));
  if (vec_aligned) {
    const int32_t nvec = vocab / kVec;
    uint4* vptr = reinterpret_cast<uint4*>(row);
    for (int32_t vi = threadIdx.x; vi < nvec; vi += kTopKPThreads) {
      alignas(16) T buf[kVec];
      *reinterpret_cast<uint4*>(buf) = vptr[vi];
      bool modified = false;
#pragma unroll
      for (int32_t j = 0; j < kVec; ++j) {
        const float v = static_cast<float>(buf[j]);
        const uint32_t key = float_to_ordered_u32(v) & pivot_mask;
        const bool keep =
            key > pivot || (key == pivot && vi * kVec + j <= cutoff);
        if (!keep || isnan(v)) {
          buf[j] = neg_inf;
          modified = true;
        }
      }
      if (modified) {
        vptr[vi] = *reinterpret_cast<const uint4*>(buf);
      }
    }
  } else {
    for (int32_t i = threadIdx.x; i < vocab; i += kTopKPThreads) {
      const float v = static_cast<float>(row[i]);
      const uint32_t key = float_to_ordered_u32(v) & pivot_mask;
      const bool keep = key > pivot || (key == pivot && i <= cutoff);
      if (!keep || isnan(v)) {
        row[i] = neg_inf;
      }
    }
  }
}

constexpr int32_t kRowModeScaleOnly = 0;
constexpr int32_t kRowModeTopPFast = 1;
constexpr int32_t kRowModeTopKFast = 2;
constexpr int32_t kRowModeFallback = 3;

__device__ __forceinline__ float get_effective_temp(
    const float* __restrict__ temp_ptr,
    int32_t row_idx,
    int32_t temp_repeat) {
  if (!temp_ptr) {
    return 1.0f;
  }
  const float raw_t = temp_ptr[row_idx / temp_repeat];
  return (raw_t == 0.0f) ? 1.0f : raw_t;
}

template <typename T>
__device__ __forceinline__ T scale_elem_t(T raw, float eff_t, bool do_temp) {
  if (!do_temp) {
    return raw;
  }
  return static_cast<T>(static_cast<float>(raw) / eff_t);
}

template <typename T>
__global__ void __launch_bounds__(kTopKPThreads)
    apply_temperatures_only_kernel(T* __restrict__ logits,
                                   int64_t row_stride,
                                   int32_t vocab,
                                   int32_t num_shards,
                                   bool vec_aligned,
                                   const float* __restrict__ temp_ptr,
                                   int32_t temp_repeat) {
  const int32_t shard = static_cast<int32_t>(blockIdx.x);
  const int32_t row_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float eff_t = get_effective_temp(temp_ptr, row_idx, temp_repeat);
  if (eff_t == 1.0f) {
    return;
  }
  T* row = logits + static_cast<int64_t>(row_idx) * row_stride;
  constexpr int32_t kVec = 16 / static_cast<int32_t>(sizeof(T));
  if (vec_aligned) {
    const int32_t nvec = vocab / kVec;
    const int32_t vi_begin =
        static_cast<int32_t>((static_cast<int64_t>(nvec) * shard) / num_shards);
    const int32_t vi_end = static_cast<int32_t>(
        (static_cast<int64_t>(nvec) * (shard + 1)) / num_shards);
    uint4* vptr = reinterpret_cast<uint4*>(row);
    for (int32_t vi = vi_begin + tid; vi < vi_end; vi += kTopKPThreads) {
      alignas(16) T buf[kVec];
      *reinterpret_cast<uint4*>(buf) = vptr[vi];
#pragma unroll
      for (int32_t j = 0; j < kVec; ++j) {
        buf[j] = static_cast<T>(static_cast<float>(buf[j]) / eff_t);
      }
      vptr[vi] = *reinterpret_cast<const uint4*>(buf);
    }
  } else {
    const int32_t i_begin = static_cast<int32_t>(
        (static_cast<int64_t>(vocab) * shard) / num_shards);
    const int32_t i_end = static_cast<int32_t>(
        (static_cast<int64_t>(vocab) * (shard + 1)) / num_shards);
    for (int32_t i = i_begin + tid; i < i_end; i += kTopKPThreads) {
      row[i] = static_cast<T>(static_cast<float>(row[i]) / eff_t);
    }
  }
}

template <typename T>
__global__ void __launch_bounds__(kTopKPThreads)
    sharded_row_max_kernel(const T* __restrict__ logits,
                           int64_t row_stride,
                           int32_t vocab,
                           int32_t num_shards,
                           const float* __restrict__ temp_ptr,
                           int32_t temp_repeat,
                           const int64_t* __restrict__ top_k_ptr,
                           int32_t top_k_repeat,
                           const float* __restrict__ top_p_ptr,
                           int32_t top_p_repeat,
                           float* __restrict__ partial_max) {
  const int32_t shard = static_cast<int32_t>(blockIdx.x);
  const int32_t row_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const int64_t raw_k =
      top_k_ptr ? static_cast<int64_t>(top_k_ptr[row_idx / top_k_repeat]) : 0;
  const bool do_k = (raw_k > 0 && raw_k < vocab);
  const float p =
      top_p_ptr ? static_cast<float>(top_p_ptr[row_idx / top_p_repeat]) : 1.0f;
  const bool do_p = (top_p_ptr != nullptr) && (p < 1.0f);
  if (!do_k && !do_p) {
    return;
  }

  const float eff_t = get_effective_temp(temp_ptr, row_idx, temp_repeat);
  const bool do_temp = (temp_ptr != nullptr) && (eff_t != 1.0f);
  const T* row = logits + static_cast<int64_t>(row_idx) * row_stride;
  constexpr int32_t kVec = 16 / static_cast<int32_t>(sizeof(T));
  const int32_t nvec = vocab / kVec;
  const int32_t vi_begin =
      static_cast<int32_t>((static_cast<int64_t>(nvec) * shard) / num_shards);
  const int32_t vi_end = static_cast<int32_t>(
      (static_cast<int64_t>(nvec) * (shard + 1)) / num_shards);
  const uint4* vptr = reinterpret_cast<const uint4*>(row);

  float t_max = -INFINITY;
  for (int32_t vi = vi_begin + tid; vi < vi_end; vi += kTopKPThreads) {
    alignas(16) T buf[kVec];
    *reinterpret_cast<uint4*>(buf) = vptr[vi];
#pragma unroll
    for (int32_t j = 0; j < kVec; ++j) {
      const float v = static_cast<float>(scale_elem_t(buf[j], eff_t, do_temp));
      t_max = fmaxf(t_max, v);
    }
  }

  __shared__ float warp_f[kTopKPWarps];
  const float b_max = block_max_f(t_max, warp_f);
  if (tid == 0) {
    partial_max[static_cast<int64_t>(row_idx) * num_shards + shard] = b_max;
  }
}

template <typename T>
__global__ void __launch_bounds__(kTopKPThreads)
    sharded_coarse_hist_kernel(const T* __restrict__ logits,
                               int64_t row_stride,
                               int32_t vocab,
                               int32_t num_shards,
                               const float* __restrict__ temp_ptr,
                               int32_t temp_repeat,
                               const int64_t* __restrict__ top_k_ptr,
                               int32_t top_k_repeat,
                               const float* __restrict__ top_p_ptr,
                               int32_t top_p_repeat,
                               const float* __restrict__ partial_max,
                               float* __restrict__ row_max_out,
                               float* __restrict__ partial_cb_exp,
                               uint32_t* __restrict__ partial_cb_cnt) {
  const int32_t shard = static_cast<int32_t>(blockIdx.x);
  const int32_t row_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  const int64_t raw_k =
      top_k_ptr ? static_cast<int64_t>(top_k_ptr[row_idx / top_k_repeat]) : 0;
  const bool do_k = (raw_k > 0 && raw_k < vocab);
  const float p =
      top_p_ptr ? static_cast<float>(top_p_ptr[row_idx / top_p_repeat]) : 1.0f;
  const bool do_p = (top_p_ptr != nullptr) && (p < 1.0f);
  if (!do_k && !do_p) {
    return;
  }

  __shared__ float s_row_max;
  if (warp == 0) {
    float m = -INFINITY;
    const float* pm = partial_max + static_cast<int64_t>(row_idx) * num_shards;
    for (int32_t s = lane; s < num_shards; s += 32) {
      m = fmaxf(m, pm[s]);
    }
    m = warp_max_f<float>(m);
    if (lane == 0) {
      s_row_max = m;
      if (shard == 0) {
        row_max_out[row_idx] = m;
      }
    }
  }
  __syncthreads();
  const float row_max = s_row_max;
  if (!isfinite(row_max)) {
    return;
  }

  const float eff_t = get_effective_temp(temp_ptr, row_idx, temp_repeat);
  const bool do_temp = (temp_ptr != nullptr) && (eff_t != 1.0f);
  const bool need_exp = (!do_k) && do_p;

  const T* row = logits + static_cast<int64_t>(row_idx) * row_stride;
  constexpr int32_t kVec = 16 / static_cast<int32_t>(sizeof(T));
  const int32_t nvec = vocab / kVec;
  const int32_t vi_begin =
      static_cast<int32_t>((static_cast<int64_t>(nvec) * shard) / num_shards);
  const int32_t vi_end = static_cast<int32_t>(
      (static_cast<int64_t>(nvec) * (shard + 1)) / num_shards);
  const uint4* vptr = reinterpret_cast<const uint4*>(row);

  float reg_exp[16];
  uint32_t reg_cnt[16];
#pragma unroll
  for (int32_t b = 0; b < 16; ++b) {
    reg_exp[b] = 0.0f;
    reg_cnt[b] = 0u;
  }

  for (int32_t vi = vi_begin + tid; vi < vi_end; vi += kTopKPThreads) {
    alignas(16) T buf[kVec];
    *reinterpret_cast<uint4*>(buf) = vptr[vi];
#pragma unroll
    for (int32_t j = 0; j < kVec; ++j) {
      const float v = static_cast<float>(scale_elem_t(buf[j], eff_t, do_temp));
      const int32_t cb = coarse_bucket_16(v, row_max);
      if (cb < 16) {
        reg_cnt[cb] += 1u;
        if (need_exp) {
          reg_exp[cb] += __expf(v - row_max);
        }
      }
    }
  }

  __shared__ uint32_t s_warp_cnt[16][17];
  __shared__ float s_warp_exp[16][17];
#pragma unroll
  for (int32_t b = 0; b < 16; ++b) {
    uint32_t c = reg_cnt[b];
    float e = reg_exp[b];
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset >>= 1) {
      c += __shfl_down_sync(0xffffffffu, c, offset);
      if (need_exp) {
        e += __shfl_down_sync(0xffffffffu, e, offset);
      }
    }
    if (lane == 0) {
      s_warp_cnt[b][warp] = c;
      if (need_exp) {
        s_warp_exp[b][warp] = e;
      }
    }
  }
  __syncthreads();

  if (tid < 256) {
    const int32_t b = tid >> 4;
    const int32_t w = tid & 15;
    uint32_t c = s_warp_cnt[b][w];
    float e = need_exp ? s_warp_exp[b][w] : 0.0f;
#pragma unroll
    for (int32_t offset = 8; offset > 0; offset >>= 1) {
      c += __shfl_down_sync(0xffffffffu, c, offset);
      if (need_exp) {
        e += __shfl_down_sync(0xffffffffu, e, offset);
      }
    }
    if (w == 0) {
      const int64_t out_idx =
          (static_cast<int64_t>(row_idx) * num_shards + shard) * 16 + b;
      partial_cb_cnt[out_idx] = c;
      if (need_exp) {
        partial_cb_exp[out_idx] = e;
      }
    }
  }
}

__global__ void __launch_bounds__(256)
    sharded_decide_row_kernel(int32_t vocab,
                              int32_t num_shards,
                              const int64_t* __restrict__ top_k_ptr,
                              int32_t top_k_repeat,
                              const float* __restrict__ top_p_ptr,
                              int32_t top_p_repeat,
                              const float* __restrict__ row_max_in,
                              const float* __restrict__ partial_cb_exp,
                              const uint32_t* __restrict__ partial_cb_cnt,
                              int32_t* __restrict__ row_mode,
                              int32_t* __restrict__ row_chosen_cb,
                              float* __restrict__ row_target_exp,
                              float* __restrict__ row_cum_exp,
                              int32_t* __restrict__ row_cum_cnt,
                              int32_t* __restrict__ row_kept_cnt) {
  const int32_t row_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const int64_t raw_k =
      top_k_ptr ? static_cast<int64_t>(top_k_ptr[row_idx / top_k_repeat]) : 0;
  const int32_t eff_k =
      (raw_k <= 0 || raw_k >= vocab) ? vocab : static_cast<int32_t>(raw_k);
  const bool do_k = (eff_k < vocab);
  const float p =
      top_p_ptr ? static_cast<float>(top_p_ptr[row_idx / top_p_repeat]) : 1.0f;
  const bool do_p = (top_p_ptr != nullptr) && (p < 1.0f);

  if (tid == 0) {
    row_kept_cnt[row_idx] = 0;
  }
  if (!do_k && !do_p) {
    if (tid == 0) {
      row_mode[row_idx] = kRowModeScaleOnly;
    }
    return;
  }
  const float row_max = row_max_in[row_idx];
  if (!isfinite(row_max)) {
    if (tid == 0) {
      // A positive infinity still participates in radix Top-K selection.
      row_mode[row_idx] = kRowModeFallback;
    }
    return;
  }

  const bool need_exp = (!do_k) && do_p;
  const int32_t b = tid >> 4;
  const int32_t w = tid & 15;
  const int64_t row_base = static_cast<int64_t>(row_idx) * num_shards * 16;
  uint32_t c = 0u;
  float e = 0.0f;
  for (int32_t s = w; s < num_shards; s += 16) {
    const int64_t idx = row_base + static_cast<int64_t>(s) * 16 + b;
    c += partial_cb_cnt[idx];
    if (need_exp) {
      e += partial_cb_exp[idx];
    }
  }
#pragma unroll
  for (int32_t offset = 8; offset > 0; offset >>= 1) {
    c += __shfl_down_sync(0xffffffffu, c, offset);
    if (need_exp) {
      e += __shfl_down_sync(0xffffffffu, e, offset);
    }
  }
  __shared__ uint32_t s_cb_cnt[16];
  __shared__ float s_cb_exp[16];
  if (w == 0) {
    s_cb_cnt[b] = c;
    s_cb_exp[b] = e;
  }
  __syncthreads();

  if (tid == 0) {
    if (do_k) {
      uint32_t cum_c = 0u;
      int32_t chosen = -1;
      for (int32_t bi = 0; bi < 16; ++bi) {
        cum_c += s_cb_cnt[bi];
        if (cum_c >= static_cast<uint32_t>(eff_k)) {
          chosen = bi;
          break;
        }
      }
      if (chosen < 0) {
        // Fewer than eff_k finite elements exist in the entire row.
        if (cum_c <= static_cast<uint32_t>(kSmallTopKMax)) {
          row_mode[row_idx] = kRowModeTopKFast;
          row_chosen_cb[row_idx] = 15;
        } else {
          row_mode[row_idx] = kRowModeFallback;
        }
      } else if (cum_c <= static_cast<uint32_t>(kSmallTopKMax)) {
        row_mode[row_idx] = kRowModeTopKFast;
        row_chosen_cb[row_idx] = chosen;
      } else {
        row_mode[row_idx] = kRowModeFallback;
      }
    } else {
      float total = 0.0f;
      for (int32_t bi = 0; bi < 16; ++bi) {
        total += s_cb_exp[bi];
      }
      const float target = p * total;
      float cum_e = 0.0f;
      int32_t cum_c = 0;
      int32_t chosen = -1;
      int32_t last_nonempty = 0;
      float last_cum_e = 0.0f;
      int32_t last_cum_c = 0;
      for (int32_t bi = 0; bi < 16; ++bi) {
        if (s_cb_cnt[bi] == 0u) {
          continue;
        }
        last_nonempty = bi;
        last_cum_e = cum_e;
        last_cum_c = cum_c;
        if (cum_e + s_cb_exp[bi] > target) {
          chosen = bi;
          break;
        }
        cum_e += s_cb_exp[bi];
        cum_c += static_cast<int32_t>(s_cb_cnt[bi]);
      }
      if (chosen < 0) {
        chosen = last_nonempty;
        cum_e = last_cum_e;
        cum_c = last_cum_c;
      }
      if (s_cb_cnt[chosen] <= static_cast<uint32_t>(kSmallTopKMax)) {
        row_mode[row_idx] = kRowModeTopPFast;
        row_chosen_cb[row_idx] = chosen;
        row_target_exp[row_idx] = target;
        row_cum_exp[row_idx] = cum_e;
        row_cum_cnt[row_idx] = cum_c;
      } else {
        row_mode[row_idx] = kRowModeFallback;
      }
    }
  }
}

template <typename T>
__global__ void __launch_bounds__(kTopKPThreads)
    sharded_mask_gather_kernel(T* __restrict__ logits,
                               int64_t row_stride,
                               int32_t vocab,
                               int32_t num_shards,
                               const float* __restrict__ temp_ptr,
                               int32_t temp_repeat,
                               const float* __restrict__ row_max_in,
                               const int32_t* __restrict__ row_mode,
                               const int32_t* __restrict__ row_chosen_cb,
                               int32_t* __restrict__ row_kept_cnt,
                               float* __restrict__ cand_vals,
                               int32_t* __restrict__ cand_idxs) {
  const int32_t shard = static_cast<int32_t>(blockIdx.x);
  const int32_t row_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const int32_t mode = row_mode[row_idx];
  const float eff_t = get_effective_temp(temp_ptr, row_idx, temp_repeat);
  const bool do_temp = (temp_ptr != nullptr) && (eff_t != 1.0f);

  T* row = logits + static_cast<int64_t>(row_idx) * row_stride;
  constexpr int32_t kVec = 16 / static_cast<int32_t>(sizeof(T));
  const int32_t nvec = vocab / kVec;
  const int32_t vi_begin =
      static_cast<int32_t>((static_cast<int64_t>(nvec) * shard) / num_shards);
  const int32_t vi_end = static_cast<int32_t>(
      (static_cast<int64_t>(nvec) * (shard + 1)) / num_shards);
  uint4* vptr = reinterpret_cast<uint4*>(row);

  if (mode == kRowModeScaleOnly || mode == kRowModeFallback) {
    if (!do_temp) {
      return;
    }
    for (int32_t vi = vi_begin + tid; vi < vi_end; vi += kTopKPThreads) {
      alignas(16) T buf[kVec];
      *reinterpret_cast<uint4*>(buf) = vptr[vi];
#pragma unroll
      for (int32_t j = 0; j < kVec; ++j) {
        buf[j] = static_cast<T>(static_cast<float>(buf[j]) / eff_t);
      }
      vptr[vi] = *reinterpret_cast<const uint4*>(buf);
    }
    return;
  }

  const int32_t chosen_cb = row_chosen_cb[row_idx];
  const float row_max = row_max_in[row_idx];
  const T neg_inf = static_cast<T>(-INFINITY);
  const bool gather_le = (mode == kRowModeTopKFast);
  float* r_vals = cand_vals + static_cast<int64_t>(row_idx) * kSmallTopKMax;
  int32_t* r_idxs = cand_idxs + static_cast<int64_t>(row_idx) * kSmallTopKMax;

  for (int32_t vi = vi_begin + tid; vi < vi_end; vi += kTopKPThreads) {
    alignas(16) T buf[kVec];
    *reinterpret_cast<uint4*>(buf) = vptr[vi];
    const int32_t base = vi * kVec;
    bool modified = do_temp;
#pragma unroll
    for (int32_t j = 0; j < kVec; ++j) {
      const T st = scale_elem_t(buf[j], eff_t, do_temp);
      const float v = static_cast<float>(st);
      const int32_t cb = coarse_bucket_16(v, row_max);
      if (cb > chosen_cb) {
        if (cb < 16 || isnan(v)) {
          buf[j] = neg_inf;
          modified = true;
        } else if (do_temp) {
          buf[j] = st;
        }
      } else {
        if (do_temp) {
          buf[j] = st;
        }
        if (gather_le || cb == chosen_cb) {
          const int32_t pos = atomicAdd(&row_kept_cnt[row_idx], 1);
          if (pos < kSmallTopKMax) {
            r_vals[pos] = v;
            r_idxs[pos] = base + j;
          }
        }
      }
    }
    if (modified) {
      vptr[vi] = *reinterpret_cast<const uint4*>(buf);
    }
  }
}

// The sentinel sorts after every real token, including masked scores.
__device__ __forceinline__ void sort_candidates(float* scores,
                                                int32_t* ids,
                                                int32_t count,
                                                int32_t vocab) {
  const int32_t tid = threadIdx.x;
  int32_t size = 1;
  while (size < count) {
    size <<= 1;
  }
  for (int32_t i = count + tid; i < size; i += kTopKPThreads) {
    scores[i] = -INFINITY;
    ids[i] = vocab;
  }
  __syncthreads();
  for (int32_t k = 2; k <= size; k <<= 1) {
    for (int32_t j = k >> 1; j > 0; j >>= 1) {
      for (int32_t i = tid; i < size; i += kTopKPThreads) {
        const int32_t other = i ^ j;
        if (other <= i) {
          continue;
        }
        const float a = scores[i];
        const float b = scores[other];
        const uint32_t key_a = float_to_ordered_u32(a);
        const uint32_t key_b = float_to_ordered_u32(b);
        const int32_t id_a = ids[i];
        const int32_t id_b = ids[other];
        const bool lower = key_a < key_b || (key_a == key_b && id_a > id_b);
        if (lower != ((i & k) != 0)) {
          scores[i] = b;
          scores[other] = a;
          ids[i] = id_b;
          ids[other] = id_a;
        }
      }
      __syncthreads();
    }
  }
}

// For joint filtering the sorted candidates are the entire Top-K set.
// For Top-P alone they are the boundary bucket, with a known mass before it.
template <typename T>
__device__ __forceinline__ void mask_sorted_top_p(T* row,
                                                  int32_t vocab,
                                                  const float* scores,
                                                  const int32_t* ids,
                                                  int32_t count,
                                                  float row_max,
                                                  float p,
                                                  float mass_before = 0.0f,
                                                  int32_t count_before = 0,
                                                  float target_mass = -1.0f) {
  // Softmax is undefined for a +inf maximum. Keep the Top-K decision.
  if (count == 0 || !isfinite(row_max)) {
    return;
  }
  constexpr int32_t kItems = kSmallTopKMax / kTopKPThreads;
  const int32_t tid = threadIdx.x;
  const int32_t base = tid * kItems;
  float weights[kItems];
  double local_mass = 0.0;
#pragma unroll
  for (int32_t j = 0; j < kItems; ++j) {
    const int32_t pos = base + j;
    weights[j] = pos < count && isfinite(scores[pos])
                     ? __expf(scores[pos] - row_max)
                     : 0.0f;
    local_mass += weights[j];
  }
  // Accumulate small tail weights without losing them next to the maximum.
  using Scan = cub::BlockScan<double, kTopKPThreads>;
  __shared__ typename Scan::TempStorage storage;
  __shared__ int32_t cutoff;
  double prefix = 0.0;
  double total = 0.0;
  Scan(storage).ExclusiveSum(local_mass, prefix, total);
  const double target = target_mass < 0.0f ? p * total : target_mass;
  prefix += mass_before;
  if (tid == 0) {
    cutoff = count;
  }
  __syncthreads();
  int32_t first_removed = count;
#pragma unroll
  for (int32_t j = 0; j < kItems; ++j) {
    const int32_t pos = base + j;
    if (pos < count && count_before + pos > 0 && prefix > target) {
      first_removed = min(first_removed, pos);
    }
    prefix += weights[j];
  }
  if (first_removed < count) {
    atomicMin(&cutoff, first_removed);
  }
  __syncthreads();
  for (int32_t pos = cutoff + tid; pos < count; pos += kTopKPThreads) {
    const int32_t id = ids[pos];
    if (id >= 0 && id < vocab) {
      row[id] = static_cast<T>(-INFINITY);
    }
  }
}

template <typename T>
__global__ void __launch_bounds__(kTopKPThreads)
    sharded_bitonic_tail_kernel(T* __restrict__ logits,
                                int64_t row_stride,
                                int32_t vocab,
                                const int64_t* __restrict__ top_k_ptr,
                                int32_t top_k_repeat,
                                const float* __restrict__ top_p_ptr,
                                int32_t top_p_repeat,
                                const float* __restrict__ row_max_in,
                                const int32_t* __restrict__ row_mode,
                                const float* __restrict__ row_target_exp,
                                const float* __restrict__ row_cum_exp,
                                const int32_t* __restrict__ row_cum_cnt,
                                const int32_t* __restrict__ row_kept_cnt,
                                const float* __restrict__ cand_vals,
                                const int32_t* __restrict__ cand_idxs) {
  const int32_t row_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t mode = row_mode[row_idx];
  if (mode != kRowModeTopPFast && mode != kRowModeTopKFast) {
    return;
  }

  const int32_t n = min(row_kept_cnt[row_idx], kSmallTopKMax);
  if (n <= 0) {
    return;
  }

  __shared__ float s_vals[kSmallTopKMax];
  __shared__ int32_t s_idxs[kSmallTopKMax];
  const int64_t offset = static_cast<int64_t>(row_idx) * kSmallTopKMax;
  for (int32_t i = tid; i < n; i += kTopKPThreads) {
    s_vals[i] = cand_vals[offset + i];
    s_idxs[i] = cand_idxs[offset + i];
  }
  sort_candidates(s_vals, s_idxs, n, vocab);

  T* row = logits + static_cast<int64_t>(row_idx) * row_stride;
  const float p = top_p_ptr ? top_p_ptr[row_idx / top_p_repeat] : 1.0f;
  if (mode == kRowModeTopKFast) {
    const int32_t keep =
        min(n, static_cast<int32_t>(top_k_ptr[row_idx / top_k_repeat]));
    for (int32_t pos = keep + tid; pos < n; pos += kTopKPThreads) {
      const int32_t id = s_idxs[pos];
      if (id >= 0 && id < vocab) {
        row[id] = static_cast<T>(-INFINITY);
      }
    }
    if (p < 1.0f && keep > 1) {
      mask_sorted_top_p(row, vocab, s_vals, s_idxs, keep, s_vals[0], p);
    }
    return;
  }
  mask_sorted_top_p(row,
                    vocab,
                    s_vals,
                    s_idxs,
                    n,
                    row_max_in[row_idx],
                    p,
                    row_cum_exp[row_idx],
                    row_cum_cnt[row_idx],
                    row_target_exp[row_idx]);
}

template <typename T, typename TopKT, typename TopPT>
__global__ void __launch_bounds__(kTopKPThreads) apply_top_k_top_p_kernel(
    T* __restrict__ logits,
    int64_t row_stride,
    int32_t vocab,
    const TopKT* __restrict__ top_k_ptr,
    const TopPT* __restrict__ top_p_ptr,
    int32_t top_k_repeat = 1,
    int32_t top_p_repeat = 1,
    const int32_t* __restrict__ row_mode_ptr = nullptr) {
  const int32_t row_idx = static_cast<int32_t>(blockIdx.x);
  if (row_mode_ptr != nullptr && row_mode_ptr[row_idx] != kRowModeFallback) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const int64_t raw_k =
      top_k_ptr ? static_cast<int64_t>(top_k_ptr[row_idx / top_k_repeat]) : 0;
  const int32_t eff_k =
      (raw_k <= 0 || raw_k >= vocab) ? vocab : static_cast<int32_t>(raw_k);
  const float p =
      top_p_ptr ? static_cast<float>(top_p_ptr[row_idx / top_p_repeat]) : 1.0f;
  const bool do_k = (eff_k < vocab);
  const bool do_p = (top_p_ptr != nullptr) && (p < 1.0f);
  if (!do_k && !do_p) {
    return;
  }

  T* row = logits + static_cast<int64_t>(row_idx) * row_stride;
  constexpr int32_t kVec = 16 / static_cast<int32_t>(sizeof(T));
  const bool vec_aligned =
      (vocab % kVec == 0) && (reinterpret_cast<uintptr_t>(row) % 16 == 0);
  // BF16 cast to FP32 always has lower 16 bits zeroed -> only 2 radix passes.
  constexpr int32_t kMinShift = std::is_same_v<T, c10::BFloat16> ? 16 : 0;

  __shared__ uint32_t hist_cnt[4][256];
  __shared__ float hist_exp[2][256];
  __shared__ float s_vals[kSmallTopKMax];
  __shared__ int32_t s_idxs[kSmallTopKMax];
  __shared__ float warp_f[kTopKPWarps];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_mask;
  __shared__ int32_t s_remaining;
  __shared__ int32_t s_gt_cnt;
  __shared__ float s_gt_exp;
  __shared__ float s_target_exp;
  __shared__ uint32_t s_bucket_cnt;
  __shared__ int32_t s_done;
  __shared__ int32_t s_kept_cnt;

  float row_max = -INFINITY;

  // Step 1: Exact Top-K radix selection when eff_k < vocab.
  if (do_k) {
    if (tid == 0) {
      s_prefix = 0u;
      s_mask = 0u;
      s_remaining = eff_k;
      s_gt_cnt = 0;
      s_done = 0;
    }
    __syncthreads();

    for (int32_t shift = 24; shift >= kMinShift; shift -= 8) {
      if (s_done) {
        break;
      }
      for (int32_t b = tid; b < 4 * 256; b += kTopKPThreads) {
        hist_cnt[b >> 8][b & 255] = 0u;
      }
      __syncthreads();

      const uint32_t cur_prefix = s_prefix;
      const uint32_t cur_mask = s_mask;
      const int32_t copy = tid & 3;
      if (shift == 24) {
        float t_max = -INFINITY;
        for_each_row_elem(row, vocab, vec_aligned, [&](int32_t, float v) {
          t_max = fmaxf(t_max, v);
          const uint32_t key = float_to_ordered_u32(v);
          atomicAdd(&hist_cnt[copy][key >> 24], 1u);
        });
        row_max = block_max_f(t_max, warp_f);
      } else {
        for_each_row_elem(row, vocab, vec_aligned, [&](int32_t, float v) {
          const uint32_t key = float_to_ordered_u32(v);
          if ((key & cur_mask) == cur_prefix) {
            atomicAdd(&hist_cnt[copy][(key >> shift) & 0xffu], 1u);
          }
        });
        __syncthreads();
      }

      if (tid < 256) {
        hist_cnt[0][tid] +=
            hist_cnt[1][tid] + hist_cnt[2][tid] + hist_cnt[3][tid];
      }
      __syncthreads();

      if (tid == 0) {
        int32_t rem = s_remaining;
        int32_t cum = 0;
        uint32_t chosen = 0u;
        for (int32_t b = 255; b >= 0; --b) {
          const int32_t c = static_cast<int32_t>(hist_cnt[0][b]);
          if (cum + c >= rem) {
            chosen = static_cast<uint32_t>(b);
            break;
          }
          cum += c;
        }
        s_prefix |= (chosen << shift);
        s_mask |= (0xffu << shift);
        s_gt_cnt += cum;
        s_remaining = rem - cum;
        s_bucket_cnt = hist_cnt[0][chosen];
        if (static_cast<int32_t>(s_bucket_cnt) == s_remaining ||
            shift == kMinShift) {
          s_done = 1;
        }
      }
      __syncthreads();
    }

    const uint32_t pivot_k = s_prefix;
    const uint32_t mask_k = s_mask;
    const int32_t cutoff =
        last_kept_token(row, vocab, pivot_k, mask_k, s_remaining, s_bucket_cnt);

    if (!do_p) {
      mask_row_by_threshold(row, vocab, vec_aligned, pivot_k, mask_k, cutoff);
      return;
    }

    // Subcase 2A: eff_k <= 2048 and do_p -> single pass masks non-Top-K and
    // gathers surviving <= 2048 items into SMEM for exact Top-P filtering.
    if (eff_k <= kSmallTopKMax) {
      if (tid == 0) {
        s_kept_cnt = 0;
      }
      __syncthreads();

      const T neg_inf = static_cast<T>(-INFINITY);
      if (vec_aligned) {
        const int32_t nvec = vocab / kVec;
        uint4* vptr = reinterpret_cast<uint4*>(row);
        for (int32_t vi = tid; vi < nvec; vi += kTopKPThreads) {
          alignas(16) T buf[kVec];
          *reinterpret_cast<uint4*>(buf) = vptr[vi];
          const int32_t base = vi * kVec;
          bool modified = false;
#pragma unroll
          for (int32_t j = 0; j < kVec; ++j) {
            const float v = static_cast<float>(buf[j]);
            const uint32_t key = float_to_ordered_u32(v) & mask_k;
            const bool keep =
                key > pivot_k || (key == pivot_k && base + j <= cutoff);
            if (keep && !isnan(v)) {
              const int32_t pos = atomicAdd(&s_kept_cnt, 1);
              if (pos < kSmallTopKMax) {
                s_vals[pos] = v;
                s_idxs[pos] = base + j;
              }
            } else {
              buf[j] = neg_inf;
              modified = true;
            }
          }
          if (modified) {
            vptr[vi] = *reinterpret_cast<const uint4*>(buf);
          }
        }
      } else {
        for (int32_t i = tid; i < vocab; i += kTopKPThreads) {
          const float v = static_cast<float>(row[i]);
          const uint32_t key = float_to_ordered_u32(v) & mask_k;
          const bool keep = key > pivot_k || (key == pivot_k && i <= cutoff);
          if (keep && !isnan(v)) {
            const int32_t pos = atomicAdd(&s_kept_cnt, 1);
            if (pos < kSmallTopKMax) {
              s_vals[pos] = v;
              s_idxs[pos] = i;
            }
          } else {
            row[i] = neg_inf;
          }
        }
      }
      __syncthreads();

      const int32_t n = min(s_kept_cnt, kSmallTopKMax);
      if (n <= 1) {
        return;
      }
      sort_candidates(s_vals, s_idxs, n, vocab);
      mask_sorted_top_p(row, vocab, s_vals, s_idxs, n, s_vals[0], p);
      return;
    }

    // Large eff_k > 2048 with top_p: apply Top-K mask first, then run Subcase
    // 2B Top-P radix selection on the masked row.
    mask_row_by_threshold(row, vocab, vec_aligned, pivot_k, mask_k, cutoff);
    __syncthreads();
  }

  // Subcase 2B: Top-P selection (top_p-only or eff_k > 2048).
  // Uses a zero-atomic 16-bucket register histogram over (v - row_max) first
  // so 99.9% of cases resolve in 1 pass + SMEM bitonic sort with zero SMEM
  // float atomicAdd contention.
  if (!do_k) {
    float t_max = -INFINITY;
    for_each_row_elem(row, vocab, vec_aligned, [&](int32_t, float v) {
      t_max = fmaxf(t_max, v);
    });
    row_max = block_max_f(t_max, warp_f);
  }
  if (!isfinite(row_max)) {
    // No finite softmax denominator. Mask NaNs and leave ordered values intact.
    mask_row_by_threshold(row, vocab, vec_aligned, 0u, 0u, vocab - 1);
    return;
  }

  __shared__ uint32_t warp_u[kTopKPWarps];
  __shared__ float s_cb_exp[16];
  __shared__ uint32_t s_cb_cnt[16];
  __shared__ int32_t s_chosen_cb;

  float reg_exp[16];
  uint32_t reg_cnt[16];
#pragma unroll
  for (int32_t b = 0; b < 16; ++b) {
    reg_exp[b] = 0.0f;
    reg_cnt[b] = 0u;
  }
  for_each_row_elem(row, vocab, vec_aligned, [&](int32_t, float v) {
    const int32_t cb = coarse_bucket_16(v, row_max);
    if (cb < 16) {
      reg_exp[cb] += __expf(v - row_max);
      reg_cnt[cb] += 1u;
    }
  });
#pragma unroll
  for (int32_t b = 0; b < 16; ++b) {
    const float sum_e = block_sum_f(reg_exp[b], warp_f);
    const uint32_t sum_c = block_sum_u32(reg_cnt[b], warp_u);
    if (tid == 0) {
      s_cb_exp[b] = sum_e;
      s_cb_cnt[b] = sum_c;
    }
  }
  __syncthreads();

  if (tid == 0) {
    float total = 0.0f;
    for (int32_t b = 0; b < 16; ++b) {
      total += s_cb_exp[b];
    }
    const float target = p * total;
    s_target_exp = target;
    float cum_e = 0.0f;
    int32_t cum_c = 0;
    int32_t chosen = -1;
    int32_t last_nonempty = 0;
    float last_cum_e = 0.0f;
    int32_t last_cum_c = 0;
    for (int32_t b = 0; b < 16; ++b) {
      if (s_cb_cnt[b] == 0u) {
        continue;
      }
      last_nonempty = b;
      last_cum_e = cum_e;
      last_cum_c = cum_c;
      if (cum_e + s_cb_exp[b] > target) {
        chosen = b;
        break;
      }
      cum_e += s_cb_exp[b];
      cum_c += static_cast<int32_t>(s_cb_cnt[b]);
    }
    if (chosen < 0) {
      chosen = last_nonempty;
      cum_e = last_cum_e;
      cum_c = last_cum_c;
    }
    s_chosen_cb = chosen;
    s_gt_exp = cum_e;
    s_gt_cnt = cum_c;
    s_kept_cnt = 0;
  }
  __syncthreads();

  const int32_t chosen_cb = s_chosen_cb;
  const uint32_t cb_count = s_cb_cnt[chosen_cb];
  const float cum_exp_before = s_gt_exp;
  const int32_t cum_cnt_before = s_gt_cnt;
  const float target_exp_total = s_target_exp;
  const T neg_inf = static_cast<T>(-INFINITY);

  // Fast path: <= 2048 elements in the boundary coarse bucket -> single pass
  // masks buckets > chosen_cb, gathers chosen_cb into SMEM, bitonic-sorts,
  // and masks dropped tail items in-place!
  if (cb_count <= static_cast<uint32_t>(kSmallTopKMax)) {
    if (vec_aligned) {
      const int32_t nvec = vocab / kVec;
      uint4* vptr = reinterpret_cast<uint4*>(row);
      for (int32_t vi = tid; vi < nvec; vi += kTopKPThreads) {
        alignas(16) T buf[kVec];
        *reinterpret_cast<uint4*>(buf) = vptr[vi];
        const int32_t base = vi * kVec;
        bool modified = false;
#pragma unroll
        for (int32_t j = 0; j < kVec; ++j) {
          const float v = static_cast<float>(buf[j]);
          const int32_t cb = coarse_bucket_16(v, row_max);
          if (cb > chosen_cb) {
            if (cb < 16 || isnan(v)) {
              buf[j] = neg_inf;
              modified = true;
            }
          } else if (cb == chosen_cb) {
            const int32_t pos = atomicAdd(&s_kept_cnt, 1);
            if (pos < kSmallTopKMax) {
              s_vals[pos] = v;
              s_idxs[pos] = base + j;
            }
          }
        }
        if (modified) {
          vptr[vi] = *reinterpret_cast<const uint4*>(buf);
        }
      }
    } else {
      for (int32_t i = tid; i < vocab; i += kTopKPThreads) {
        const float v = static_cast<float>(row[i]);
        const int32_t cb = coarse_bucket_16(v, row_max);
        if (cb > chosen_cb && (cb < 16 || isnan(v))) {
          row[i] = neg_inf;
        } else if (cb == chosen_cb) {
          const int32_t pos = atomicAdd(&s_kept_cnt, 1);
          if (pos < kSmallTopKMax) {
            s_vals[pos] = v;
            s_idxs[pos] = i;
          }
        }
      }
    }
    __syncthreads();

    const int32_t n = min(s_kept_cnt, kSmallTopKMax);
    if (n == 0) {
      return;
    }
    sort_candidates(s_vals, s_idxs, n, vocab);
    mask_sorted_top_p(row,
                      vocab,
                      s_vals,
                      s_idxs,
                      n,
                      row_max,
                      p,
                      cum_exp_before,
                      cum_cnt_before,
                      target_exp_total);
    return;
  }

  // Fallback when >2048 elements lie in chosen_cb: radix refine restricted
  // strictly to elements inside chosen_cb.
  if (tid == 0) {
    s_prefix = 0u;
    s_mask = 0u;
  }
  __syncthreads();

  // Refine the complete key even for a singleton. A partial prefix can also
  // match lower scores outside the coarse bucket when masking the full row.
  for (int32_t shift = 24; shift >= kMinShift; shift -= 8) {
    for (int32_t b = tid; b < 4 * 256; b += kTopKPThreads) {
      hist_cnt[b >> 8][b & 255] = 0u;
    }
    for (int32_t b = tid; b < 2 * 256; b += kTopKPThreads) {
      hist_exp[b >> 8][b & 255] = 0.0f;
    }
    __syncthreads();

    const uint32_t cur_prefix = s_prefix;
    const uint32_t cur_mask = s_mask;
    const int32_t c_copy = tid & 3;
    const int32_t e_copy = tid & 1;
    for_each_row_elem(row, vocab, vec_aligned, [&](int32_t, float v) {
      if (coarse_bucket_16(v, row_max) != chosen_cb) {
        return;
      }
      const uint32_t key = float_to_ordered_u32(v);
      if (shift == 24 || (key & cur_mask) == cur_prefix) {
        const uint32_t bin = (key >> shift) & 0xffu;
        const float ev = __expf(v - row_max);
        atomicAdd(&hist_cnt[c_copy][bin], 1u);
        atomicAdd(&hist_exp[e_copy][bin], ev);
      }
    });
    __syncthreads();

    if (tid < 256) {
      hist_cnt[0][tid] +=
          hist_cnt[1][tid] + hist_cnt[2][tid] + hist_cnt[3][tid];
      hist_exp[0][tid] += hist_exp[1][tid];
    }
    __syncthreads();

    if (tid == 0) {
      const float target = s_target_exp;
      float cum_e = s_gt_exp;
      int32_t cum_c = s_gt_cnt;
      int32_t chosen = -1;
      int32_t last_nonempty = -1;
      float last_cum_e = cum_e;
      int32_t last_cum_c = cum_c;
      for (int32_t b = 255; b >= 0; --b) {
        const uint32_t c = hist_cnt[0][b];
        if (c == 0u) {
          continue;
        }
        const float e = hist_exp[0][b];
        last_nonempty = b;
        last_cum_e = cum_e;
        last_cum_c = cum_c;
        if (cum_e + e > target) {
          chosen = b;
          break;
        }
        cum_e += e;
        cum_c += static_cast<int32_t>(c);
      }
      if (chosen < 0) {
        chosen = (last_nonempty >= 0) ? last_nonempty : 0;
        cum_e = last_cum_e;
        cum_c = last_cum_c;
      }
      s_prefix |= (static_cast<uint32_t>(chosen) << shift);
      s_mask |= (0xffu << shift);
      s_gt_exp = cum_e;
      s_gt_cnt = cum_c;
      s_bucket_cnt = hist_cnt[0][chosen];
    }
    __syncthreads();
  }

  const uint32_t pivot_p = s_prefix;
  const uint32_t mask_p = s_mask;
  int32_t eq_allow_p = 0;
  if (s_gt_cnt == 0 && s_gt_exp >= s_target_exp) {
    eq_allow_p = 1;
  } else if (s_gt_exp > s_target_exp) {
    eq_allow_p = 0;
  } else {
    // Negative ordered keys complement the low zero bits of BF16 values.
    const uint32_t full_key =
        (pivot_p & 0x80000000u) ? pivot_p : pivot_p | ~mask_p;
    const float pv = ordered_u32_to_float(full_key);
    const float pe = isfinite(pv) ? __expf(pv - row_max) : 0.0f;
    const int32_t bc = static_cast<int32_t>(s_bucket_cnt);
    int32_t m =
        (pe > 0.0f)
            ? (static_cast<int32_t>(floorf((s_target_exp - s_gt_exp) / pe)) + 1)
            : bc;
    const int32_t min_keep = (s_gt_cnt == 0) ? 1 : 0;
    eq_allow_p = max(min_keep, min(m, bc));
  }

  const int32_t cutoff =
      last_kept_token(row, vocab, pivot_p, mask_p, eq_allow_p, s_bucket_cnt);
  mask_row_by_threshold(row, vocab, vec_aligned, pivot_p, mask_p, cutoff);
}

}  // namespace

bool sampling_logits_supported(const torch::Tensor& logits) {
  return logits.defined() && logits.device().is_privateuseone() &&
         logits.dim() == 2 && logits.stride(1) == 1 && logits.size(1) > 0 &&
         (logits.size(0) <= 1 || logits.stride(0) >= logits.size(1)) &&
         (logits.scalar_type() == torch::kFloat32 ||
          logits.scalar_type() == torch::kFloat16 ||
          logits.scalar_type() == torch::kBFloat16);
}

// Keep the bounded Torch top-k path for layouts the fused kernel cannot read.
// The framework has already scaled the logits and expanded per-request filters.
bool apply_small_top_k(torch::Tensor& logits,
                       const torch::Tensor& top_k,
                       const torch::Tensor& top_p,
                       int64_t host_max_top_k) {
  if (logits.device().is_cpu() || !top_k.defined() || host_max_top_k < 1 ||
      host_max_top_k > 256 || host_max_top_k >= logits.size(-1)) {
    return false;
  }
  const float filter_value = -std::numeric_limits<float>::infinity();
  auto [topk_vals, topk_idx] = logits.topk(
      host_max_top_k, /*dim=*/-1, /*largest=*/true, /*sorted=*/true);
  auto rank_idx = torch::arange(host_max_top_k, topk_vals.device())
                      .unsqueeze(/*dim=*/0)
                      .expand_as(topk_vals);
  auto mask_k = rank_idx >= top_k.unsqueeze(/*dim=*/1);
  topk_vals.masked_fill_(mask_k, filter_value);
  if (top_p.defined()) {
    const torch::Tensor probs =
        topk_vals.softmax(/*dim=*/-1, /*dtype=*/torch::kFloat32);
    const torch::Tensor probs_sum = probs.cumsum(/*dim=*/-1);
    const torch::Tensor mask_p =
        (probs_sum - probs) > top_p.unsqueeze(/*dim=*/1);
    topk_vals.masked_fill_(mask_p, filter_value);
  }
  logits.fill_(filter_value);
  logits.scatter_(/*dim=*/-1,
                  /*index=*/topk_idx,
                  /*src=*/topk_vals.to(logits.scalar_type()));
  return true;
}

void apply_top_k_top_p(torch::Tensor& logits,
                       const torch::Tensor& temperatures,
                       const torch::Tensor& top_k,
                       const torch::Tensor& top_p,
                       int64_t param_repeat) {
  CHECK(sampling_logits_supported(logits))
      << "MUSA Top-K/Top-P requires disjoint rows with unit vocabulary stride";
  CHECK_GT(param_repeat, 0);
  const int64_t rows = logits.size(0);
  const int64_t vocab = logits.size(1);
  if (rows == 0 ||
      (!temperatures.defined() && !top_k.defined() && !top_p.defined())) {
    return;
  }
  CHECK_LE(vocab, INT32_MAX);
  const torch::DeviceGuard guard(logits.device());
  const musaStream_t stream =
      c10::musa::getCurrentMUSAStream(logits.device().index()).stream();

  auto resolve_repeat = [&](const torch::Tensor& t,
                            const char* name) -> int32_t {
    if (!t.defined()) {
      return 1;
    }
    CHECK_EQ(t.device(), logits.device()) << name;
    const int64_t n = t.numel();
    if (n == rows) {
      return 1;
    }
    CHECK_EQ(n * param_repeat, rows)
        << "MUSA " << name << " numel=" << n << " * repeat=" << param_repeat
        << " != rows=" << rows;
    return static_cast<int32_t>(param_repeat);
  };

  const int32_t temp_repeat = resolve_repeat(temperatures, "temperatures");
  const int32_t top_k_repeat = resolve_repeat(top_k, "top_k");
  const int32_t top_p_repeat = resolve_repeat(top_p, "top_p");

  const auto temp_c =
      temperatures.defined()
          ? (temperatures.scalar_type() == torch::kFloat32
                 ? temperatures.contiguous()
                 : temperatures.to(torch::kFloat32).contiguous())
          : torch::Tensor();
  const auto top_k_c = top_k.defined()
                           ? (top_k.scalar_type() == torch::kInt64
                                  ? top_k.contiguous()
                                  : top_k.to(torch::kInt64).contiguous())
                           : torch::Tensor();
  const auto top_p_c = top_p.defined()
                           ? (top_p.scalar_type() == torch::kFloat32
                                  ? top_p.contiguous()
                                  : top_p.to(torch::kFloat32).contiguous())
                           : torch::Tensor();

  const float* temp_ptr =
      temp_c.defined() ? temp_c.const_data_ptr<float>() : nullptr;
  const int64_t* top_k_ptr =
      top_k_c.defined() ? top_k_c.const_data_ptr<int64_t>() : nullptr;
  const float* top_p_ptr =
      top_p_c.defined() ? top_p_c.const_data_ptr<float>() : nullptr;

  const int32_t elem_size = static_cast<int32_t>(logits.element_size());
  const int32_t kvec = 16 / elem_size;
  const bool vec_aligned =
      (vocab % kvec == 0) && (logits.stride(0) % kvec == 0) &&
      (reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0);

  int32_t num_shards = static_cast<int32_t>(
      std::min<int64_t>(64, std::max<int64_t>(1, (256 + rows - 1) / rows)));
  num_shards = std::min<int32_t>(
      num_shards, std::max<int32_t>(1, static_cast<int32_t>(vocab / 4096)));

  // Fast path 0: temperature-only scaling (no top-k / top-p).
  if (!top_k_ptr && !top_p_ptr) {
    const dim3 grid(static_cast<uint32_t>(num_shards),
                    static_cast<uint32_t>(rows));
    AT_DISPATCH_FLOATING_TYPES_AND2(
        torch::kHalf,
        torch::kBFloat16,
        logits.scalar_type(),
        "musa_apply_temperatures_only",
        [&] {
          apply_temperatures_only_kernel<scalar_t>
              <<<grid, kTopKPThreads, 0, stream>>>(
                  logits.mutable_data_ptr<scalar_t>(),
                  logits.stride(0),
                  static_cast<int32_t>(vocab),
                  num_shards,
                  vec_aligned,
                  temp_ptr,
                  temp_repeat);
        });
    CHECK_EQ(musaGetLastError(), musaSuccess);
    return;
  }

  // Multi-CTA sharded + fused-temperature path for large vocab & aligned rows.
  if (vec_aligned && num_shards >= 2 && vocab >= 8192 && rows <= 256) {
    auto align256 = [](size_t x) -> size_t {
      return (x + 255u) & ~size_t{255u};
    };
    const size_t sz_pmax =
        align256(static_cast<size_t>(rows) * num_shards * sizeof(float));
    const size_t sz_pexp =
        align256(static_cast<size_t>(rows) * num_shards * 16 * sizeof(float));
    const size_t sz_pcnt = align256(static_cast<size_t>(rows) * num_shards *
                                    16 * sizeof(uint32_t));
    const size_t sz_rmax = align256(static_cast<size_t>(rows) * sizeof(float));
    const size_t sz_rmode =
        align256(static_cast<size_t>(rows) * sizeof(int32_t));
    const size_t sz_rcb = align256(static_cast<size_t>(rows) * sizeof(int32_t));
    const size_t sz_rtgt = align256(static_cast<size_t>(rows) * sizeof(float));
    const size_t sz_rce = align256(static_cast<size_t>(rows) * sizeof(float));
    const size_t sz_rcc = align256(static_cast<size_t>(rows) * sizeof(int32_t));
    const size_t sz_rkept =
        align256(static_cast<size_t>(rows) * sizeof(int32_t));
    const size_t sz_cvals =
        align256(static_cast<size_t>(rows) * kSmallTopKMax * sizeof(float));
    const size_t sz_cidxs =
        align256(static_cast<size_t>(rows) * kSmallTopKMax * sizeof(int32_t));
    const size_t total_bytes = sz_pmax + sz_pexp + sz_pcnt + sz_rmax +
                               sz_rmode + sz_rcb + sz_rtgt + sz_rce + sz_rcc +
                               sz_rkept + sz_cvals + sz_cidxs;

    auto ws = torch::empty({static_cast<int64_t>(total_bytes)},
                           logits.options().dtype(torch::kUInt8));
    uint8_t* base = ws.mutable_data_ptr<uint8_t>();
    size_t off = 0;
    auto take = [&]<typename U>(size_t sz) -> U* {
      U* ptr = reinterpret_cast<U*>(base + off);
      off += sz;
      return ptr;
    };
    float* partial_max = take.template operator()<float>(sz_pmax);
    float* partial_cb_exp = take.template operator()<float>(sz_pexp);
    uint32_t* partial_cb_cnt = take.template operator()<uint32_t>(sz_pcnt);
    float* row_max_buf = take.template operator()<float>(sz_rmax);
    int32_t* row_mode = take.template operator()<int32_t>(sz_rmode);
    int32_t* row_chosen_cb = take.template operator()<int32_t>(sz_rcb);
    float* row_target_exp = take.template operator()<float>(sz_rtgt);
    float* row_cum_exp = take.template operator()<float>(sz_rce);
    int32_t* row_cum_cnt = take.template operator()<int32_t>(sz_rcc);
    int32_t* row_kept_cnt = take.template operator()<int32_t>(sz_rkept);
    float* cand_vals = take.template operator()<float>(sz_cvals);
    int32_t* cand_idxs = take.template operator()<int32_t>(sz_cidxs);

    const dim3 sharded_grid(static_cast<uint32_t>(num_shards),
                            static_cast<uint32_t>(rows));
    const uint32_t row_grid = static_cast<uint32_t>(rows);

    AT_DISPATCH_FLOATING_TYPES_AND2(
        torch::kHalf,
        torch::kBFloat16,
        logits.scalar_type(),
        "musa_apply_temperatures_and_top_k_top_p_sharded",
        [&] {
          scalar_t* data = logits.mutable_data_ptr<scalar_t>();
          const int64_t stride = logits.stride(0);
          const int32_t v = static_cast<int32_t>(vocab);
          sharded_row_max_kernel<scalar_t>
              <<<sharded_grid, kTopKPThreads, 0, stream>>>(data,
                                                           stride,
                                                           v,
                                                           num_shards,
                                                           temp_ptr,
                                                           temp_repeat,
                                                           top_k_ptr,
                                                           top_k_repeat,
                                                           top_p_ptr,
                                                           top_p_repeat,
                                                           partial_max);
          sharded_coarse_hist_kernel<scalar_t>
              <<<sharded_grid, kTopKPThreads, 0, stream>>>(data,
                                                           stride,
                                                           v,
                                                           num_shards,
                                                           temp_ptr,
                                                           temp_repeat,
                                                           top_k_ptr,
                                                           top_k_repeat,
                                                           top_p_ptr,
                                                           top_p_repeat,
                                                           partial_max,
                                                           row_max_buf,
                                                           partial_cb_exp,
                                                           partial_cb_cnt);
          sharded_decide_row_kernel<<<row_grid, 256, 0, stream>>>(
              v,
              num_shards,
              top_k_ptr,
              top_k_repeat,
              top_p_ptr,
              top_p_repeat,
              row_max_buf,
              partial_cb_exp,
              partial_cb_cnt,
              row_mode,
              row_chosen_cb,
              row_target_exp,
              row_cum_exp,
              row_cum_cnt,
              row_kept_cnt);
          sharded_mask_gather_kernel<scalar_t>
              <<<sharded_grid, kTopKPThreads, 0, stream>>>(data,
                                                           stride,
                                                           v,
                                                           num_shards,
                                                           temp_ptr,
                                                           temp_repeat,
                                                           row_max_buf,
                                                           row_mode,
                                                           row_chosen_cb,
                                                           row_kept_cnt,
                                                           cand_vals,
                                                           cand_idxs);
          sharded_bitonic_tail_kernel<scalar_t>
              <<<row_grid, kTopKPThreads, 0, stream>>>(data,
                                                       stride,
                                                       v,
                                                       top_k_ptr,
                                                       top_k_repeat,
                                                       top_p_ptr,
                                                       top_p_repeat,
                                                       row_max_buf,
                                                       row_mode,
                                                       row_target_exp,
                                                       row_cum_exp,
                                                       row_cum_cnt,
                                                       row_kept_cnt,
                                                       cand_vals,
                                                       cand_idxs);
          apply_top_k_top_p_kernel<scalar_t, int64_t, float>
              <<<row_grid, kTopKPThreads, 0, stream>>>(data,
                                                       stride,
                                                       v,
                                                       top_k_ptr,
                                                       top_p_ptr,
                                                       top_k_repeat,
                                                       top_p_repeat,
                                                       row_mode);
        });
    CHECK_EQ(musaGetLastError(), musaSuccess);
    return;
  }

  // Fallback path (small vocab, high row count, or unaligned layout).
  if (temp_ptr != nullptr) {
    const dim3 grid(static_cast<uint32_t>(num_shards),
                    static_cast<uint32_t>(rows));
    AT_DISPATCH_FLOATING_TYPES_AND2(
        torch::kHalf,
        torch::kBFloat16,
        logits.scalar_type(),
        "musa_apply_temperatures_fallback",
        [&] {
          apply_temperatures_only_kernel<scalar_t>
              <<<grid, kTopKPThreads, 0, stream>>>(
                  logits.mutable_data_ptr<scalar_t>(),
                  logits.stride(0),
                  static_cast<int32_t>(vocab),
                  num_shards,
                  vec_aligned,
                  temp_ptr,
                  temp_repeat);
        });
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(
      torch::kHalf,
      torch::kBFloat16,
      logits.scalar_type(),
      "musa_apply_top_k_top_p",
      [&] {
        apply_top_k_top_p_kernel<scalar_t, int64_t, float>
            <<<static_cast<uint32_t>(rows), kTopKPThreads, 0, stream>>>(
                logits.mutable_data_ptr<scalar_t>(),
                logits.stride(0),
                static_cast<int32_t>(vocab),
                top_k_ptr,
                top_p_ptr,
                top_k_repeat,
                top_p_repeat,
                nullptr);
      });
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

}  // namespace xllm::kernel::musa
