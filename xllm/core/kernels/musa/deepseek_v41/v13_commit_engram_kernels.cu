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

#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

#include "core/kernels/musa/deepseek_v41/v13_musa_common.cuh"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/kernels/musa/musa_fp8_quant_utils.cuh"

namespace xllm::kernel::musa {

using namespace v13_detail;

namespace {

__device__ __forceinline__ c10::BFloat16 v13_qdq_group32(float value) {
  float maximum = fabsf(value);
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta /= 2) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta));
  }
  const float raw_scale = fmaxf(maximum, 1.0e-4f) * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(raw_scale);
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 255u) - 127 +
                           ((bits & 0x7fffffu) != 0);
  const float scale = ldexpf(1.0f, exponent);
  const c10::Float8_e4m3fn quantized =
      scaled_fp8_conversion<false, c10::Float8_e4m3fn>(value, scale);
  return w5l_to_bf16(w5l_to_f32(quantized) * scale);
}

__global__ void v13_engram_map_kernel(const int64_t* __restrict__ ids,
                                      const int64_t* __restrict__ token_map,
                                      int64_t* __restrict__ mapped,
                                      bool* __restrict__ active,
                                      int64_t n,
                                      int64_t map_size) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t tok = ids[i];
  const bool dead = (tok == 129264LL);
  active[i] = !dead;
  if (dead) {
    mapped[i] = -1LL;
  } else {
    const int64_t clamped =
        tok < 0 ? 0 : (tok >= map_size ? map_size - 1 : tok);
    mapped[i] = token_map[clamped];
  }
}

__global__ void v13_engram_hash_kernel(const int64_t* __restrict__ pos,
                                       const int64_t* __restrict__ mapped,
                                       const int64_t* __restrict__ swa_table,
                                       const int32_t* __restrict__ history,
                                       const int64_t* __restrict__ token_map,
                                       const int64_t* __restrict__ multipliers,
                                       const int64_t* __restrict__ primes,
                                       const int64_t* __restrict__ offsets,
                                       const int64_t* __restrict__ lookback,
                                       int32_t* __restrict__ output,
                                       int64_t n,
                                       int64_t map_size,
                                       int64_t table_size,
                                       int64_t history_size,
                                       int64_t lookback_depth,
                                       int64_t pad_id,
                                       int64_t block_size,
                                       int64_t start_position) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t p = pos[i];
  bool blocked = false;
  int64_t rolling0 = 0;
  int64_t rolling1 = 0;
  int32_t* out_row = output + i * 48;
  for (int shift = 0; shift < 4; ++shift) {
    const int64_t prev_p = p - shift;
    int64_t src = -1LL;
    if (prev_p >= start_position) {
      int64_t idx = i - shift;
      if (idx < 0) idx = 0;
      if (idx >= n) idx = n - 1;
      src = mapped[idx];
    } else {
      bool from_lb = false;
      if (lookback != nullptr && lookback_depth > 0) {
        const int64_t col = start_position - 1 - prev_p;
        if (col >= 0 && col < lookback_depth) {
          const int64_t lt = lookback[col];
          if (lt >= 0) {
            from_lb = true;
            if (lt == 129264LL) {
              src = -1LL;
            } else {
              const int64_t cl = lt >= map_size ? map_size - 1 : lt;
              src = token_map[cl];
            }
          }
        }
      }
      if (!from_lb) {
        const int64_t pp = prev_p < 0 ? 0 : prev_p;
        const int64_t col = (pp / block_size) % table_size;
        const int64_t blk = swa_table[col];
        const int64_t slot = blk * block_size + (pp % block_size);
        if (slot >= 0) {
          const int64_t hs = slot < history_size ? slot : history_size - 1;
          src = static_cast<int64_t>(history[hs]);
        } else {
          src = -1LL;
        }
      }
    }
    if (prev_p < 0 || src == -1LL) {
      blocked = true;
    }
    const int64_t val = blocked ? pad_id : src;
    rolling0 ^= (val * multipliers[shift]);
    rolling1 ^= (val * multipliers[4 + shift]);
    if (shift > 0) {
      const int base_h = (shift - 1) * 8;
      for (int h = 0; h < 8; ++h) {
        const int64_t pr0 = primes[base_h + h];
        int64_t r0 = rolling0 % pr0;
        if (r0 < 0) r0 += pr0;
        out_row[base_h + h] = static_cast<int32_t>(r0 + offsets[base_h + h]);

        const int64_t pr1 = primes[24 + base_h + h];
        int64_t r1 = rolling1 % pr1;
        if (r1 < 0) r1 += pr1;
        out_row[24 + base_h + h] =
            static_cast<int32_t>(r1 + offsets[24 + base_h + h]);
      }
    }
  }
}

__global__ void v13_engram_write_history_kernel(
    const int64_t* __restrict__ pos,
    const int64_t* __restrict__ mapped,
    const int64_t* __restrict__ swa_table,
    int32_t* __restrict__ history,
    int64_t n,
    int64_t start_i,
    int64_t table_size,
    int64_t history_size,
    int64_t block_size) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t i = start_i + idx;
  if (i >= n) return;
  const int64_t p = pos[i];
  if (p < 0) return;
  const int64_t col = (p / block_size) % table_size;
  const int64_t blk = swa_table[col];
  const int64_t slot = blk * block_size + (p % block_size);
  if (slot >= 0 && slot < history_size) {
    history[slot] = static_cast<int32_t>(mapped[i]);
  }
}

__device__ __forceinline__ int64_t w5_floor_div_i64(int64_t value,
                                                    int64_t divisor) {
  const int64_t q = value / divisor;
  const int64_t r = value % divisor;
  return (r != 0 && ((r < 0) != (divisor < 0))) ? q - 1 : q;
}

__global__ void __launch_bounds__(64) w6j_batched_swa_commit_multi_layer_kernel(
    const int64_t* __restrict__ layer_meta,
    const int64_t* __restrict__ slot_indices,
    const int64_t* __restrict__ val_indices,
    int64_t head_dim) {
  const int64_t row_i = static_cast<int64_t>(blockIdx.x);
  const int64_t layer_i = static_cast<int64_t>(blockIdx.y);
  const int64_t s_idx = slot_indices[row_i];
  const int64_t v_idx = val_indices[row_i];
  if (s_idx < 0 || v_idx < 0) {
    return;
  }
  const int64_t* meta = layer_meta + layer_i * 4;
  c10::BFloat16* storage =
      reinterpret_cast<c10::BFloat16*>(static_cast<uintptr_t>(meta[0]));
  const int64_t* slots =
      reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(meta[1]));
  const c10::BFloat16* values =
      reinterpret_cast<const c10::BFloat16*>(static_cast<uintptr_t>(meta[2]));
  const int64_t total_slots = meta[3];
  const int64_t dst_slot = slots[s_idx];
  if (dst_slot < 0 || dst_slot >= total_slots) {
    return;
  }
  const c10::BFloat16* src = values + v_idx * head_dim;
  c10::BFloat16* dst = storage + dst_slot * head_dim;
  if ((head_dim & 7) == 0 &&
      (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) &
        15u) == 0u)) {
    const int64_t vec_n = head_dim >> 3;
    const uint4* sv = reinterpret_cast<const uint4*>(src);
    uint4* dv = reinterpret_cast<uint4*>(dst);
    for (int64_t v = threadIdx.x; v < vec_n; v += blockDim.x) {
      dv[v] = sv[v];
    }
  } else {
    for (int64_t c = threadIdx.x; c < head_dim; c += blockDim.x) {
      dst[c] = src[c];
    }
  }
}

template <typename TableT>
__global__ void __launch_bounds__(256) w6j_batched_paged_scatter_2caches_kernel(
    c10::BFloat16* __restrict__ cache_a,
    const TableT* __restrict__ table_a,
    const c10::BFloat16* __restrict__ vals_a,
    int64_t bs_a,
    int64_t tc_a,
    int64_t crows_a,
    int64_t ch_a,
    c10::BFloat16* __restrict__ cache_b,
    const TableT* __restrict__ table_b,
    const c10::BFloat16* __restrict__ vals_b,
    int64_t bs_b,
    int64_t tc_b,
    int64_t crows_b,
    int64_t ch_b,
    const int64_t* __restrict__ rows,
    int64_t rows_ratio,
    int64_t rows_per_req) {
  const int64_t r_idx = static_cast<int64_t>(blockIdx.x);
  const int64_t req = r_idx / rows_per_req;
  const int64_t logical = w5_floor_div_i64(rows[r_idx], rows_ratio);

  // Cache A (index)
  {
    const int64_t pg = w5_floor_div_i64(logical, bs_a);
    const int64_t in_blk = logical - pg * bs_a;
    if (pg >= 0 && pg < tc_a) {
      const int64_t page = static_cast<int64_t>(table_a[req * tc_a + pg]);
      const int64_t target = page * bs_a + in_blk;
      if (target >= 0 && target < crows_a) {
        const c10::BFloat16* src = vals_a + r_idx * ch_a;
        c10::BFloat16* dst = cache_a + target * ch_a;
        if ((ch_a & 7) == 0 && (((reinterpret_cast<uintptr_t>(src) |
                                  reinterpret_cast<uintptr_t>(dst)) &
                                 15u) == 0u)) {
          const int64_t vec_n = ch_a >> 3;
          const uint4* sv = reinterpret_cast<const uint4*>(src);
          uint4* dv = reinterpret_cast<uint4*>(dst);
          for (int64_t v = threadIdx.x; v < vec_n; v += blockDim.x)
            dv[v] = sv[v];
        } else {
          for (int64_t c = threadIdx.x; c < ch_a; c += blockDim.x)
            dst[c] = src[c];
        }
      }
    }
  }

  // Cache B (key)
  {
    const int64_t pg = w5_floor_div_i64(logical, bs_b);
    const int64_t in_blk = logical - pg * bs_b;
    if (pg >= 0 && pg < tc_b) {
      const int64_t page = static_cast<int64_t>(table_b[req * tc_b + pg]);
      const int64_t target = page * bs_b + in_blk;
      if (target >= 0 && target < crows_b) {
        const c10::BFloat16* src = vals_b + r_idx * ch_b;
        c10::BFloat16* dst = cache_b + target * ch_b;
        if ((ch_b & 7) == 0 && (((reinterpret_cast<uintptr_t>(src) |
                                  reinterpret_cast<uintptr_t>(dst)) &
                                 15u) == 0u)) {
          const int64_t vec_n = ch_b >> 3;
          const uint4* sv = reinterpret_cast<const uint4*>(src);
          uint4* dv = reinterpret_cast<uint4*>(dst);
          for (int64_t v = threadIdx.x; v < vec_n; v += blockDim.x)
            dv[v] = sv[v];
        } else {
          for (int64_t c = threadIdx.x; c < ch_b; c += blockDim.x)
            dst[c] = src[c];
        }
      }
    }
  }
}

__global__ void __launch_bounds__(64)
    w6j_batched_engram_commit_kernel(int32_t* __restrict__ history,
                                     int64_t history_len,
                                     const int64_t* __restrict__ slots,
                                     const int32_t* __restrict__ mapped,
                                     int64_t src_len,
                                     const int64_t* __restrict__ val_indices,
                                     int64_t num_rows) {
  for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < num_rows;
       idx += static_cast<int64_t>(blockDim.x)) {
    const int64_t v_idx = val_indices[idx];
    if (v_idx < 0 || v_idx >= src_len) {
      continue;
    }
    const int64_t dst_slot = slots[v_idx];
    if (dst_slot < 0 || dst_slot >= history_len) {
      continue;
    }
    history[dst_slot] = mapped[v_idx];
  }
}

template <typename TableT>
__global__ void __launch_bounds__(256)
    w6j_batched_compressed_commit_multi_layer_kernel(
        const int64_t* __restrict__ layer_meta,
        const TableT* __restrict__ table,
        int64_t table_cols,
        const int64_t* __restrict__ gather_indices,
        int64_t rows_ratio,
        int64_t max_rows) {
  const int64_t r_idx = static_cast<int64_t>(blockIdx.x);
  const int64_t layer_i = static_cast<int64_t>(blockIdx.y);
  const int64_t g_idx = gather_indices[r_idx];
  if (g_idx < 0) {
    return;
  }
  const int64_t req = r_idx / max_rows;
  const int64_t* meta = layer_meta + layer_i * 11;
  const int64_t* rope_starts =
      reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(meta[4]));
  const int64_t raw_row = rope_starts[g_idx];
  if (raw_row < 0) {
    return;
  }
  const int64_t logical = w5_floor_div_i64(raw_row, rows_ratio);

  // Cache A (index)
  {
    c10::BFloat16* cache_a =
        reinterpret_cast<c10::BFloat16*>(static_cast<uintptr_t>(meta[0]));
    const c10::BFloat16* vals_a =
        reinterpret_cast<const c10::BFloat16*>(static_cast<uintptr_t>(meta[2]));
    const int64_t bs_a = meta[5];
    const int64_t crows_a = meta[6];
    const int64_t ch_a = meta[7];
    const int64_t pg = w5_floor_div_i64(logical, bs_a);
    const int64_t in_blk = logical - pg * bs_a;
    if (pg >= 0 && pg < table_cols) {
      const int64_t page = static_cast<int64_t>(table[req * table_cols + pg]);
      const int64_t target = page * bs_a + in_blk;
      if (target >= 0 && target < crows_a) {
        const c10::BFloat16* src = vals_a + g_idx * ch_a;
        c10::BFloat16* dst = cache_a + target * ch_a;
        if ((ch_a & 7) == 0 && (((reinterpret_cast<uintptr_t>(src) |
                                  reinterpret_cast<uintptr_t>(dst)) &
                                 15u) == 0u)) {
          const int64_t vec_n = ch_a >> 3;
          const uint4* sv = reinterpret_cast<const uint4*>(src);
          uint4* dv = reinterpret_cast<uint4*>(dst);
          for (int64_t v = static_cast<int64_t>(threadIdx.x); v < vec_n;
               v += static_cast<int64_t>(blockDim.x)) {
            dv[v] = sv[v];
          }
        } else {
          for (int64_t c = static_cast<int64_t>(threadIdx.x); c < ch_a;
               c += static_cast<int64_t>(blockDim.x)) {
            dst[c] = src[c];
          }
        }
      }
    }
  }

  // Cache B (key)
  {
    c10::BFloat16* cache_b =
        reinterpret_cast<c10::BFloat16*>(static_cast<uintptr_t>(meta[1]));
    const c10::BFloat16* vals_b =
        reinterpret_cast<const c10::BFloat16*>(static_cast<uintptr_t>(meta[3]));
    const int64_t bs_b = meta[8];
    const int64_t crows_b = meta[9];
    const int64_t ch_b = meta[10];
    const int64_t pg = w5_floor_div_i64(logical, bs_b);
    const int64_t in_blk = logical - pg * bs_b;
    if (pg >= 0 && pg < table_cols) {
      const int64_t page = static_cast<int64_t>(table[req * table_cols + pg]);
      const int64_t target = page * bs_b + in_blk;
      if (target >= 0 && target < crows_b) {
        const c10::BFloat16* src = vals_b + g_idx * ch_b;
        c10::BFloat16* dst = cache_b + target * ch_b;
        if ((ch_b & 7) == 0 && (((reinterpret_cast<uintptr_t>(src) |
                                  reinterpret_cast<uintptr_t>(dst)) &
                                 15u) == 0u)) {
          const int64_t vec_n = ch_b >> 3;
          const uint4* sv = reinterpret_cast<const uint4*>(src);
          uint4* dv = reinterpret_cast<uint4*>(dst);
          for (int64_t v = static_cast<int64_t>(threadIdx.x); v < vec_n;
               v += static_cast<int64_t>(blockDim.x)) {
            dv[v] = sv[v];
          }
        } else {
          for (int64_t c = static_cast<int64_t>(threadIdx.x); c < ch_b;
               c += static_cast<int64_t>(blockDim.x)) {
            dst[c] = src[c];
          }
        }
      }
    }
  }
}

__global__ void __launch_bounds__(128)
    w6j_batched_park_commit_multi_layer_kernel(
        const int64_t* __restrict__ layer_meta,
        const int64_t* __restrict__ park_indices) {
  const int64_t row_i = static_cast<int64_t>(blockIdx.x);
  const int64_t layer_i = static_cast<int64_t>(blockIdx.y);
  const int64_t p_idx = park_indices[row_i];
  if (p_idx < 0) {
    return;
  }
  const int64_t* meta = layer_meta + layer_i * 9;
  const int64_t* park_slots =
      reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(meta[2]));
  const int64_t dst_slot = park_slots[p_idx];
  if (dst_slot < 0) {
    return;
  }
  // Parked KV row (FP32)
  {
    const int64_t kv_total_slots = meta[5];
    const int64_t kv_dim = meta[6];
    if (dst_slot < kv_total_slots) {
      float* kv_cache =
          reinterpret_cast<float*>(static_cast<uintptr_t>(meta[0]));
      const float* kv_src =
          reinterpret_cast<const float*>(static_cast<uintptr_t>(meta[3])) +
          p_idx * kv_dim;
      float* kv_dst = kv_cache + dst_slot * kv_dim;
      if ((kv_dim & 3) == 0 && (((reinterpret_cast<uintptr_t>(kv_src) |
                                  reinterpret_cast<uintptr_t>(kv_dst)) &
                                 15u) == 0u)) {
        const int64_t vec_n = kv_dim >> 2;
        const float4* sv = reinterpret_cast<const float4*>(kv_src);
        float4* dv = reinterpret_cast<float4*>(kv_dst);
        for (int64_t v = static_cast<int64_t>(threadIdx.x); v < vec_n;
             v += static_cast<int64_t>(blockDim.x)) {
          dv[v] = sv[v];
        }
      } else {
        for (int64_t c = static_cast<int64_t>(threadIdx.x); c < kv_dim;
             c += static_cast<int64_t>(blockDim.x)) {
          kv_dst[c] = kv_src[c];
        }
      }
    }
  }
  // Parked score row (FP32)
  {
    const int64_t score_total_slots = meta[7];
    const int64_t score_dim = meta[8];
    if (dst_slot < score_total_slots) {
      float* score_cache =
          reinterpret_cast<float*>(static_cast<uintptr_t>(meta[1]));
      const float* score_src =
          reinterpret_cast<const float*>(static_cast<uintptr_t>(meta[4])) +
          p_idx * score_dim;
      float* score_dst = score_cache + dst_slot * score_dim;
      if ((score_dim & 3) == 0 && (((reinterpret_cast<uintptr_t>(score_src) |
                                     reinterpret_cast<uintptr_t>(score_dst)) &
                                    15u) == 0u)) {
        const int64_t vec_n = score_dim >> 2;
        const float4* sv = reinterpret_cast<const float4*>(score_src);
        float4* dv = reinterpret_cast<float4*>(score_dst);
        for (int64_t v = static_cast<int64_t>(threadIdx.x); v < vec_n;
             v += static_cast<int64_t>(blockDim.x)) {
          dv[v] = sv[v];
        }
      } else {
        for (int64_t c = static_cast<int64_t>(threadIdx.x); c < score_dim;
             c += static_cast<int64_t>(blockDim.x)) {
          score_dst[c] = score_src[c];
        }
      }
    }
  }
}

template <typename PosT, typename SlotT>
__global__ void w6s_draft_kv_norm_rope_qdq_scatter_3l_kernel(
    const c10::BFloat16* __restrict__ kv_all,
    const c10::BFloat16* __restrict__ norm_w_3l,
    const PosT* __restrict__ positions,
    const float* __restrict__ rope_table,
    const SlotT* __restrict__ slots,
    c10::BFloat16* __restrict__ cache0,
    c10::BFloat16* __restrict__ cache1,
    c10::BFloat16* __restrict__ cache2,
    int32_t rows,
    int64_t total_slots0,
    int64_t total_slots1,
    int64_t total_slots2,
    int64_t table_rows,
    float eps,
    int32_t do_qdq) {
  constexpr int32_t kHidden = 512;
  constexpr int32_t kRotary = 64;
  constexpr int32_t kStart = kHidden - kRotary;  // 448
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t layer = bid / rows;
  const int32_t row = bid - layer * rows;
  const int64_t slot = static_cast<int64_t>(slots[row]);
  if (slot < 0) return;
  const int64_t max_slots = (layer == 0)
                                ? total_slots0
                                : ((layer == 1) ? total_slots1 : total_slots2);
  if (slot >= max_slots) return;
  // Latest-wins dedup (exact match to scatter_small_cache_native; rows <= 384,
  // typically <= 24)
  for (int32_t r2 = row + 1; r2 < rows; ++r2) {
    if (static_cast<int64_t>(slots[r2]) == slot) return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const c10::BFloat16* src =
      kv_all +
      (static_cast<size_t>(row) * 3 + static_cast<size_t>(layer)) * kHidden;
  const c10::BFloat16* nw = norm_w_3l + static_cast<size_t>(layer) * kHidden;

  const float x0 = w5l_to_f32(src[tid]);
  const float x1 = w5l_to_f32(src[tid + 256]);
  float sq = x0 * x0 + x1 * x1;
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, delta);
  }
  __shared__ float warp_sq[8];
  __shared__ c10::BFloat16 smem[kHidden];
  if (lane == 0) {
    warp_sq[warp] = sq;
  }
  __syncthreads();
  float sum_sq = 0.0f;
#pragma unroll
  for (int32_t w = 0; w < 8; ++w) {
    sum_sq += warp_sq[w];
  }
  const float inv = rsqrtf(sum_sq * (1.0f / 512.0f) + eps);
  smem[tid] = w5l_to_bf16(x0 * inv * w5l_to_f32(nw[tid]));
  smem[tid + 256] = w5l_to_bf16(x1 * inv * w5l_to_f32(nw[tid + 256]));
  __syncthreads();

  if (tid < 32) {
    const int64_t pos = static_cast<int64_t>(positions[row]);
    if (pos >= 0 && pos < table_rows) {
      const float* tbl = rope_table + pos * kRotary;
      const int32_t c0 = kStart + tid * 2;
      const float rx = w5l_to_f32(smem[c0]);
      const float ry = w5l_to_f32(smem[c0 + 1]);
      const float cv = tbl[tid];
      const float sv = tbl[32 + tid];
      smem[c0] = w5l_to_bf16(rx * cv - ry * sv);
      smem[c0 + 1] = w5l_to_bf16(ry * cv + rx * sv);
    }
  }
  __syncthreads();

  c10::BFloat16* dst_base =
      (layer == 0) ? cache0 : ((layer == 1) ? cache1 : cache2);
  c10::BFloat16* dst = dst_base + slot * kHidden;
  if (do_qdq) {
    dst[tid] = v13_qdq_group32(w5l_to_f32(smem[tid]));
    dst[tid + 256] = v13_qdq_group32(w5l_to_f32(smem[tid + 256]));
  } else {
    dst[tid] = smem[tid];
    dst[tid + 256] = smem[tid + 256];
  }
}

template <typename PosT, typename SlotT>
__global__ void w6t_wctx_stage_inputs_kernel(
    const c10::BFloat16* __restrict__ src_cap,
    int64_t src_cap_stride,
    const PosT* __restrict__ src_pos,
    const SlotT* __restrict__ src_slots,
    c10::BFloat16* __restrict__ dst_cap,
    PosT* __restrict__ dst_pos,
    SlotT* __restrict__ dst_slots,
    int32_t rows,
    int32_t loc_k_vec8,
    int64_t col_offset) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (r < rows) {
    if (tid == 0) {
      dst_pos[r] = src_pos[r];
      dst_slots[r] = src_slots[r];
    }
    const uint4* srow = reinterpret_cast<const uint4*>(
        src_cap + static_cast<size_t>(r) * src_cap_stride + col_offset);
    uint4* drow = reinterpret_cast<uint4*>(
        dst_cap +
        static_cast<size_t>(r) * (static_cast<size_t>(loc_k_vec8) * 8));
    for (int32_t c = tid; c < loc_k_vec8; c += blockDim.x) {
      drow[c] = srow[c];
    }
  } else {
    if (tid == 0) {
      dst_pos[r] = static_cast<PosT>(0);
      dst_slots[r] = static_cast<SlotT>(-1);
    }
  }
}

}  // namespace

std::pair<torch::Tensor, torch::Tensor> v13_paged_engram_hash(
    const torch::Tensor& ids,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    torch::Tensor& history,
    const torch::Tensor& token_map,
    const torch::Tensor& multipliers,
    const torch::Tensor& primes,
    const torch::Tensor& offsets,
    int64_t pad_id,
    int64_t block_size,
    int64_t start,
    const std::optional<torch::Tensor>& lookback) {
  CHECK(ids.defined() && positions.defined() && table.defined() &&
        history.defined());
  CHECK_EQ(ids.dim(), 1);
  CHECK_EQ(positions.sizes(), ids.sizes());
  CHECK_EQ(table.dim(), 2);
  CHECK_EQ(table.size(0), 1);
  CHECK_EQ(multipliers.sizes(), torch::IntArrayRef({2, 4}));
  CHECK_EQ(primes.sizes(), torch::IntArrayRef({2, 3, 8}));
  CHECK_EQ(offsets.sizes(), torch::IntArrayRef({2, 24}));
  torch::DeviceGuard guard(ids.device());
  const int64_t n = ids.numel();
  torch::Tensor output =
      torch::empty({n, 2, 24}, ids.options().dtype(torch::kInt32));
  torch::Tensor active = torch::empty({n}, ids.options().dtype(torch::kBool));
  if (n == 0) {
    return {std::move(output), std::move(active)};
  }
  const torch::Tensor ids_i64 = ids.to(torch::kInt64).contiguous();
  const torch::Tensor pos_i64 = positions.to(torch::kInt64).contiguous();
  const torch::Tensor tbl_i64 =
      table.select(0, 0).to(torch::kInt64).contiguous();
  torch::Tensor lb_i64;
  const int64_t* lb_ptr = nullptr;
  int64_t lb_depth = 0;
  if (lookback.has_value()) {
    lb_i64 = lookback->select(0, 0).to(torch::kInt64).contiguous();
    lb_ptr = lb_i64.data_ptr<int64_t>();
    lb_depth = lb_i64.numel();
  }
  torch::Tensor mapped = torch::empty({n}, ids_i64.options());
  const auto stream = v13_current_musa_stream(ids.device());
  const uint32_t block_sz = 256;
  const uint32_t grid_n = static_cast<uint32_t>((n + block_sz - 1) / block_sz);
  v13_engram_map_kernel<<<grid_n, block_sz, 0, stream>>>(
      ids_i64.data_ptr<int64_t>(),
      token_map.contiguous().data_ptr<int64_t>(),
      mapped.data_ptr<int64_t>(),
      active.data_ptr<bool>(),
      n,
      token_map.numel());
  v13_engram_hash_kernel<<<grid_n, block_sz, 0, stream>>>(
      pos_i64.data_ptr<int64_t>(),
      mapped.data_ptr<int64_t>(),
      tbl_i64.data_ptr<int64_t>(),
      history.data_ptr<int32_t>(),
      token_map.contiguous().data_ptr<int64_t>(),
      multipliers.contiguous().data_ptr<int64_t>(),
      primes.contiguous().data_ptr<int64_t>(),
      offsets.contiguous().data_ptr<int64_t>(),
      lb_ptr,
      output.data_ptr<int32_t>(),
      n,
      token_map.numel(),
      tbl_i64.numel(),
      history.numel(),
      lb_depth,
      pad_id,
      block_size,
      start);
  const int64_t ring_cap = tbl_i64.numel() * block_size;
  const int64_t start_i = n > ring_cap ? (n - ring_cap) : 0;
  const int64_t write_n = n - start_i;
  if (write_n > 0) {
    const uint32_t grid_w =
        static_cast<uint32_t>((write_n + block_sz - 1) / block_sz);
    v13_engram_write_history_kernel<<<grid_w, block_sz, 0, stream>>>(
        pos_i64.data_ptr<int64_t>(),
        mapped.data_ptr<int64_t>(),
        tbl_i64.data_ptr<int64_t>(),
        history.data_ptr<int32_t>(),
        n,
        start_i,
        tbl_i64.numel(),
        history.numel(),
        block_size);
  }
  v13_check_musa_kernel_launch("v13_paged_engram_hash");
  return {std::move(output), std::move(active)};
}

void v13_w6j_batched_paged_scatter_2caches(torch::Tensor& cache_a,
                                           const torch::Tensor& table_a,
                                           const torch::Tensor& vals_a,
                                           torch::Tensor& cache_b,
                                           const torch::Tensor& table_b,
                                           const torch::Tensor& vals_b,
                                           const torch::Tensor& rows,
                                           int64_t rows_ratio,
                                           int64_t num_reqs,
                                           int64_t rows_per_req) {
  const int64_t total_rows = num_reqs * rows_per_req;
  if (total_rows == 0) return;
  CHECK_EQ(table_a.scalar_type(), table_b.scalar_type());
  CHECK_EQ(rows.scalar_type(), torch::kInt64);
  torch::DeviceGuard guard(cache_a.device());
  const torch::Tensor ta = table_a.contiguous();
  const torch::Tensor tb = table_b.contiguous();
  const torch::Tensor va = vals_a.contiguous();
  const torch::Tensor vb = vals_b.contiguous();
  const torch::Tensor rc = rows.contiguous();
  const auto stream = v13_current_musa_stream(cache_a.device());
  auto launch = [&](auto* pa, auto* pb) {
    w6j_batched_paged_scatter_2caches_kernel<<<static_cast<uint32_t>(
                                                   total_rows),
                                               256,
                                               0,
                                               stream>>>(
        cache_a.data_ptr<c10::BFloat16>(),
        pa,
        va.data_ptr<c10::BFloat16>(),
        cache_a.size(1),
        ta.size(1),
        cache_a.size(0) * cache_a.size(1),
        cache_a.size(2),
        cache_b.data_ptr<c10::BFloat16>(),
        pb,
        vb.data_ptr<c10::BFloat16>(),
        cache_b.size(1),
        tb.size(1),
        cache_b.size(0) * cache_b.size(1),
        cache_b.size(2),
        rc.data_ptr<int64_t>(),
        rows_ratio,
        rows_per_req);
  };
  if (ta.scalar_type() == torch::kInt32) {
    launch(ta.data_ptr<int32_t>(), tb.data_ptr<int32_t>());
  } else {
    launch(ta.data_ptr<int64_t>(), tb.data_ptr<int64_t>());
  }
  v13_check_musa_kernel_launch("v13_w6j_batched_paged_scatter_2caches");
}

void v13_w6j_batched_swa_commit_multi_layer(const torch::Tensor& layer_meta,
                                            const torch::Tensor& slot_indices,
                                            const torch::Tensor& val_indices,
                                            int64_t head_dim) {
  CHECK(layer_meta.defined() && slot_indices.defined() &&
        val_indices.defined());
  CHECK(layer_meta.device().type() == torch::kPrivateUse1);
  CHECK_EQ(slot_indices.device(), layer_meta.device());
  CHECK_EQ(val_indices.device(), layer_meta.device());
  CHECK_EQ(layer_meta.dim(), 2);
  CHECK_EQ(layer_meta.size(1), 4);
  CHECK_EQ(layer_meta.scalar_type(), torch::kInt64);
  CHECK_EQ(slot_indices.dim(), 1);
  CHECK_EQ(val_indices.dim(), 1);
  CHECK_EQ(slot_indices.size(0), val_indices.size(0));
  CHECK_EQ(slot_indices.scalar_type(), torch::kInt64);
  CHECK_EQ(val_indices.scalar_type(), torch::kInt64);
  CHECK_GT(head_dim, 0);
  const int64_t num_layers = layer_meta.size(0);
  const int64_t num_rows = slot_indices.size(0);
  if (num_layers == 0 || num_rows == 0) {
    return;
  }
  torch::DeviceGuard guard(layer_meta.device());
  const torch::Tensor meta_c = layer_meta.contiguous();
  const torch::Tensor slot_c = slot_indices.contiguous();
  const torch::Tensor val_c = val_indices.contiguous();
  const musaStream_t stream = v13_current_musa_stream(layer_meta.device());
  const dim3 grid(static_cast<uint32_t>(num_rows),
                  static_cast<uint32_t>(num_layers));
  w6j_batched_swa_commit_multi_layer_kernel<<<grid, 64, 0, stream>>>(
      meta_c.data_ptr<int64_t>(),
      slot_c.data_ptr<int64_t>(),
      val_c.data_ptr<int64_t>(),
      head_dim);
  v13_check_musa_kernel_launch("v13_w6j_batched_swa_commit_multi_layer");
}

void v13_w6j_batched_engram_commit(torch::Tensor& history,
                                   const torch::Tensor& slots,
                                   const torch::Tensor& mapped,
                                   const torch::Tensor& val_indices) {
  CHECK(history.defined() && slots.defined() && mapped.defined() &&
        val_indices.defined());
  CHECK(history.device().type() == torch::kPrivateUse1);
  CHECK_EQ(slots.device(), history.device());
  CHECK_EQ(mapped.device(), history.device());
  CHECK_EQ(val_indices.device(), history.device());
  CHECK(history.is_contiguous());
  CHECK_EQ(history.scalar_type(), torch::kInt32);
  CHECK_EQ(slots.scalar_type(), torch::kInt64);
  CHECK_EQ(mapped.scalar_type(), torch::kInt32);
  CHECK_EQ(val_indices.scalar_type(), torch::kInt64);
  CHECK_EQ(slots.numel(), mapped.numel());
  const int64_t num_rows = val_indices.numel();
  if (num_rows == 0 || history.numel() == 0 || slots.numel() == 0) {
    return;
  }
  torch::DeviceGuard guard(history.device());
  const torch::Tensor slots_c = slots.contiguous();
  const torch::Tensor mapped_c = mapped.contiguous();
  const torch::Tensor val_c = val_indices.contiguous();
  const musaStream_t stream = v13_current_musa_stream(history.device());
  w6j_batched_engram_commit_kernel<<<1, 64, 0, stream>>>(
      history.data_ptr<int32_t>(),
      history.numel(),
      slots_c.data_ptr<int64_t>(),
      mapped_c.data_ptr<int32_t>(),
      slots_c.numel(),
      val_c.data_ptr<int64_t>(),
      num_rows);
  v13_check_musa_kernel_launch("v13_w6j_batched_engram_commit");
}

void v13_w6j_batched_compressed_commit_multi_layer(
    const torch::Tensor& layer_meta,
    const torch::Tensor& table,
    const torch::Tensor& gather_indices,
    int64_t rows_ratio,
    int64_t num_reqs,
    int64_t max_rows) {
  CHECK(layer_meta.defined() && table.defined() && gather_indices.defined());
  CHECK(layer_meta.device().type() == torch::kPrivateUse1);
  CHECK_EQ(table.device(), layer_meta.device());
  CHECK_EQ(gather_indices.device(), layer_meta.device());
  CHECK_EQ(layer_meta.dim(), 2);
  CHECK_EQ(layer_meta.size(1), 11);
  CHECK_EQ(layer_meta.scalar_type(), torch::kInt64);
  CHECK_EQ(table.dim(), 2);
  CHECK_EQ(gather_indices.dim(), 1);
  CHECK_EQ(gather_indices.scalar_type(), torch::kInt64);
  CHECK_GT(rows_ratio, 0);
  const int64_t num_layers = layer_meta.size(0);
  const int64_t total_rows = num_reqs * max_rows;
  if (num_layers == 0 || total_rows == 0) {
    return;
  }
  CHECK_EQ(gather_indices.size(0), total_rows);
  CHECK_GE(table.size(0), num_reqs);
  torch::DeviceGuard guard(layer_meta.device());
  const torch::Tensor meta_c = layer_meta.contiguous();
  const torch::Tensor table_c = table.contiguous();
  const torch::Tensor gather_c = gather_indices.contiguous();
  const musaStream_t stream = v13_current_musa_stream(layer_meta.device());
  const dim3 grid(static_cast<uint32_t>(total_rows),
                  static_cast<uint32_t>(num_layers));
  if (table_c.scalar_type() == torch::kInt32) {
    w6j_batched_compressed_commit_multi_layer_kernel<int32_t>
        <<<grid, 256, 0, stream>>>(meta_c.data_ptr<int64_t>(),
                                   table_c.data_ptr<int32_t>(),
                                   table_c.size(1),
                                   gather_c.data_ptr<int64_t>(),
                                   rows_ratio,
                                   max_rows);
  } else {
    CHECK_EQ(table_c.scalar_type(), torch::kInt64);
    w6j_batched_compressed_commit_multi_layer_kernel<int64_t>
        <<<grid, 256, 0, stream>>>(meta_c.data_ptr<int64_t>(),
                                   table_c.data_ptr<int64_t>(),
                                   table_c.size(1),
                                   gather_c.data_ptr<int64_t>(),
                                   rows_ratio,
                                   max_rows);
  }
  v13_check_musa_kernel_launch("v13_w6j_batched_compressed_commit_multi_layer");
}

void v13_w6j_batched_park_commit_multi_layer(
    const torch::Tensor& layer_meta,
    const torch::Tensor& park_indices) {
  CHECK(layer_meta.defined() && park_indices.defined());
  CHECK(layer_meta.device().type() == torch::kPrivateUse1);
  CHECK_EQ(park_indices.device(), layer_meta.device());
  CHECK_EQ(layer_meta.dim(), 2);
  CHECK_EQ(layer_meta.size(1), 9);
  CHECK_EQ(layer_meta.scalar_type(), torch::kInt64);
  CHECK_EQ(park_indices.dim(), 1);
  CHECK_EQ(park_indices.scalar_type(), torch::kInt64);
  const int64_t num_layers = layer_meta.size(0);
  const int64_t num_rows = park_indices.size(0);
  if (num_layers == 0 || num_rows == 0) {
    return;
  }
  torch::DeviceGuard guard(layer_meta.device());
  const torch::Tensor meta_c = layer_meta.contiguous();
  const torch::Tensor park_c = park_indices.contiguous();
  const musaStream_t stream = v13_current_musa_stream(layer_meta.device());
  const dim3 grid(static_cast<uint32_t>(num_rows),
                  static_cast<uint32_t>(num_layers));
  w6j_batched_park_commit_multi_layer_kernel<<<grid, 128, 0, stream>>>(
      meta_c.data_ptr<int64_t>(), park_c.data_ptr<int64_t>());
  v13_check_musa_kernel_launch("v13_w6j_batched_park_commit_multi_layer");
}

void v13_w6s_draft_kv_norm_rope_qdq_scatter_3L(
    const torch::Tensor& kv_all,
    const torch::Tensor& norm_weights_3l,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    const torch::Tensor& slots,
    const torch::Tensor& cache0,
    const torch::Tensor& cache1,
    const torch::Tensor& cache2,
    double epsilon,
    bool do_qdq) {
  CHECK_EQ(kv_all.dim(), 2);
  CHECK_EQ(kv_all.size(1), 1536);
  CHECK_EQ(kv_all.scalar_type(), torch::kBFloat16);
  CHECK_EQ(norm_weights_3l.sizes(), torch::IntArrayRef({3, 512}));
  CHECK_EQ(norm_weights_3l.scalar_type(), torch::kBFloat16);
  CHECK_EQ(rope_table.dim(), 2);
  CHECK_EQ(rope_table.size(1), 64);
  CHECK_EQ(rope_table.scalar_type(), torch::kFloat32);
  const int64_t rows = kv_all.size(0);
  if (rows <= 0) return;
  CHECK_EQ(positions.numel(), rows);
  CHECK_EQ(slots.numel(), rows);
  torch::DeviceGuard guard(kv_all.device());
  const torch::Tensor kv_c = kv_all.contiguous();
  const torch::Tensor nw_c = norm_weights_3l.contiguous();
  const torch::Tensor pos_c = positions.contiguous();
  const torch::Tensor tbl_c = rope_table.contiguous();
  const torch::Tensor sl_c = slots.contiguous();
  const auto stream = v13_current_musa_stream(kv_c.device());
  const dim3 grid(static_cast<uint32_t>(3 * rows));
  const int64_t ts0 = cache0.numel() / 512;
  const int64_t ts1 = cache1.numel() / 512;
  const int64_t ts2 = cache2.numel() / 512;
  const int64_t tr = tbl_c.size(0);
  const float eps_f = static_cast<float>(epsilon);
  const int32_t qdq_i = do_qdq ? 1 : 0;
  auto launch = [&](auto pos_tag, auto slot_tag) {
    using PosT = decltype(pos_tag);
    using SlotT = decltype(slot_tag);
    w6s_draft_kv_norm_rope_qdq_scatter_3l_kernel<PosT, SlotT>
        <<<grid, 256, 0, stream>>>(kv_c.data_ptr<c10::BFloat16>(),
                                   nw_c.data_ptr<c10::BFloat16>(),
                                   pos_c.data_ptr<PosT>(),
                                   tbl_c.data_ptr<float>(),
                                   sl_c.data_ptr<SlotT>(),
                                   cache0.data_ptr<c10::BFloat16>(),
                                   cache1.data_ptr<c10::BFloat16>(),
                                   cache2.data_ptr<c10::BFloat16>(),
                                   static_cast<int32_t>(rows),
                                   ts0,
                                   ts1,
                                   ts2,
                                   tr,
                                   eps_f,
                                   qdq_i);
  };
  const bool pos_i32 = (pos_c.scalar_type() == torch::kInt32);
  const bool slot_i32 = (sl_c.scalar_type() == torch::kInt32);
  if (pos_i32 && slot_i32)
    launch(int32_t{}, int32_t{});
  else if (pos_i32 && !slot_i32)
    launch(int32_t{}, int64_t{});
  else if (!pos_i32 && slot_i32)
    launch(int64_t{}, int32_t{});
  else
    launch(int64_t{}, int64_t{});
  v13_check_musa_kernel_launch("v13_w6s_draft_kv_norm_rope_qdq_scatter_3L");
}

void v13_w6t_wctx_stage_inputs(const torch::Tensor& src_cap,
                               const torch::Tensor& src_pos,
                               const torch::Tensor& src_slots,
                               torch::Tensor& dst_cap,
                               torch::Tensor& dst_pos,
                               torch::Tensor& dst_slots,
                               int64_t col_offset) {
  const int64_t rows = src_cap.size(0);
  const int64_t bucket_rows = dst_cap.size(0);
  const int64_t loc_k = dst_cap.size(1);
  CHECK_LE(rows, bucket_rows);
  CHECK_EQ(loc_k % 8, 0);
  CHECK_EQ(col_offset % 8, 0);
  CHECK(src_cap.is_contiguous() && dst_cap.is_contiguous());
  CHECK(src_pos.is_contiguous() && dst_pos.is_contiguous());
  CHECK(src_slots.is_contiguous() && dst_slots.is_contiguous());
  torch::DeviceGuard guard(dst_cap.device());
  const auto stream = v13_current_musa_stream(dst_cap.device());
  const dim3 grid(static_cast<uint32_t>(bucket_rows));
  const int64_t src_stride = src_cap.size(1);
  const int32_t loc_k_v8 = static_cast<int32_t>(loc_k / 8);
  const bool pos_i32 = (src_pos.scalar_type() == torch::kInt32);
  const bool sl_i32 = (src_slots.scalar_type() == torch::kInt32);
  auto launch = [&](auto pos_tag, auto slot_tag) {
    using PosT = decltype(pos_tag);
    using SlotT = decltype(slot_tag);
    w6t_wctx_stage_inputs_kernel<PosT, SlotT>
        <<<grid, 256, 0, stream>>>(src_cap.data_ptr<c10::BFloat16>(),
                                   src_stride,
                                   src_pos.data_ptr<PosT>(),
                                   src_slots.data_ptr<SlotT>(),
                                   dst_cap.data_ptr<c10::BFloat16>(),
                                   dst_pos.data_ptr<PosT>(),
                                   dst_slots.data_ptr<SlotT>(),
                                   static_cast<int32_t>(rows),
                                   loc_k_v8,
                                   col_offset);
  };
  if (pos_i32 && sl_i32)
    launch(int32_t{}, int32_t{});
  else if (pos_i32 && !sl_i32)
    launch(int32_t{}, int64_t{});
  else if (!pos_i32 && sl_i32)
    launch(int64_t{}, int32_t{});
  else
    launch(int64_t{}, int64_t{});
  v13_check_musa_kernel_launch("v13_w6t_wctx_stage_inputs");
}

}  // namespace xllm::kernel::musa
