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

#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>

#include "core/kernels/musa/deepseek_v41/kernel_common.cuh"
#include "core/kernels/musa/deepseek_v41/kernels.h"
#include "core/kernels/musa/musa_kernel_utils.h"

namespace xllm::kernel::musa {

// ============================================================================
// Fused Non-Greedy TP-Sharded Penalty + Top-K / Merge Top-P / Sparse Verify
// ============================================================================
namespace {

__device__ __forceinline__ uint16_t ng_f32_to_bf16_bits(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float ng_bf16_bits_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float ng_read_param_f32(const void* ptr,
                                                   int64_t idx,
                                                   bool is_bf16) {
  if (is_bf16) {
    return ng_bf16_bits_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
  }
  return static_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ uint16_t ng_bf16_to_ordered_u16(uint16_t b) {
  if ((b & 0x7fffu) > 0x7f80u) {
    return 0u;  // NaN -> lowest
  }
  if (b == 0x8000u) {
    b = 0x0000u;  // -0.0 -> +0.0
  }
  return (b & 0x8000u) ? static_cast<uint16_t>(~b)
                       : static_cast<uint16_t>(b ^ 0x8000u);
}

__device__ __forceinline__ bool ng_cand_better(float va,
                                               int32_t ia,
                                               float vb,
                                               int32_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ float splitmix64_u01(uint64_t seed, uint64_t idx) {
  uint64_t z = seed + idx * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

// Wave 4B: Multi-block (P=8 chunks/row -> 8*M blocks) zero-atomic 4-pass 16-bin
// warp-reduced radix top-K kernel. 100% read-only on local_logits, 100%
// bit-exact. Wave 8.2: 1-Kernel SMEM 2-Pass 256-Bin Radix Local Penalty + Top-K
// (V_local <= 16384, k_out <= 64). 100% bit-exact with
// local_penalty_topk_chunk8 + merge8, ZERO 512-elem bitonic sort, ZERO 2nd
// kernel!
__device__ __forceinline__ uint16_t desc16_to_bf16_bits(uint16_t d) {
  const uint16_t ord = static_cast<uint16_t>(~d);
  return (ord & 0x8000u) ? static_cast<uint16_t>(ord ^ 0x8000u)
                         : static_cast<uint16_t>(~ord);
}

__global__ void __launch_bounds__(512) local_penalty_topk_bf16_radix256_kernel(
    const uint16_t* __restrict__ local_logits,
    int32_t* __restrict__ out_packed,
    int64_t M,
    int64_t V_local,
    int64_t vocab_offset,
    int32_t k_out,
    const int64_t* __restrict__ unique_ids,
    const int32_t* __restrict__ unique_counts,
    const int32_t* __restrict__ unique_lens,
    int64_t max_unique,
    const void* __restrict__ freq_pen,
    bool freq_bf16,
    const void* __restrict__ pres_pen,
    bool pres_bf16,
    const void* __restrict__ rep_pen,
    bool rep_bf16,
    const void* __restrict__ temps,
    bool temp_bf16) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t hs = wid & 3;
  const int32_t len = static_cast<int32_t>(V_local);

  __shared__ uint16_t s_chunk[16384];
  __shared__ uint32_t hp[4][256];
  __shared__ uint32_t s_wsum[16];
  __shared__ uint32_t s_wbase[16];
  __shared__ uint32_t s_b0, s_rem0, s_thresh16, s_gt_cnt, s_need_ties, s_mode;
  __shared__ uint32_t s_gt_cur;
  __shared__ int32_t s_eq_written, s_saw_tok0;

  const uint16_t* g_row = local_logits + r * V_local;
  int32_t* out_row = out_packed + r * static_cast<int64_t>(k_out) * 2;

  if (((reinterpret_cast<uintptr_t>(g_row) & 15u) == 0u) && ((len & 7) == 0)) {
    const uint4* g_v = reinterpret_cast<const uint4*>(g_row);
    uint4* s_v = reinterpret_cast<uint4*>(s_chunk);
    const int32_t nvec = len >> 3;
    for (int32_t i = tid; i < nvec; i += 512) {
      s_v[i] = __ldg(g_v + i);
    }
  } else {
    for (int32_t c = tid; c < len; c += 512) {
      s_chunk[c] = g_row[c];
    }
  }
  for (int32_t i = tid; i < 4 * 256; i += 512) {
    hp[i >> 8][i & 255] = 0u;
  }
  __syncthreads();

  // Step 1: Exact local-shard penalties (fast-skipped when fp==0 && pp==0 &&
  // rp==1).
  const bool has_freq = (freq_pen != nullptr && unique_ids != nullptr &&
                         unique_counts != nullptr && max_unique > 0);
  const bool has_pres = (pres_pen != nullptr && unique_ids != nullptr &&
                         unique_counts != nullptr && max_unique > 0);
  const bool has_fp = has_freq || has_pres;
  const bool has_rep =
      (rep_pen != nullptr && unique_ids != nullptr && max_unique > 0);
  if (has_fp || has_rep) {
    const float fp =
        has_freq ? ng_read_param_f32(freq_pen, r, freq_bf16) : 0.0f;
    const float pp =
        has_pres ? ng_read_param_f32(pres_pen, r, pres_bf16) : 0.0f;
    const float rp = has_rep ? ng_read_param_f32(rep_pen, r, rep_bf16) : 1.0f;
    if (fp != 0.0f || pp != 0.0f || rp != 1.0f) {
      if (tid == 0) s_saw_tok0 = 0;
      __syncthreads();
      int64_t u_len = max_unique;
      if (unique_lens != nullptr) {
        int64_t l = static_cast<int64_t>(unique_lens[r]);
        if (l < 0) l = 0;
        if (l < u_len) u_len = l;
      }
      const int64_t* u_ids = unique_ids + r * max_unique;
      const int32_t* u_cnts =
          has_fp ? (unique_counts + r * max_unique) : nullptr;
      const int64_t g_lo = vocab_offset;
      const int64_t g_hi = vocab_offset + V_local;
      for (int64_t j = tid; j < u_len; j += 512) {
        const int64_t tok = u_ids[j];
        if (tok == 0) s_saw_tok0 = 1;
        if (tok >= g_lo && tok < g_hi) {
          const int32_t col = static_cast<int32_t>(tok - g_lo);
          float s = ng_bf16_bits_to_f32(s_chunk[col]);
          if (has_fp) {
            const int32_t c = u_cnts[j];
            if (has_freq) {
              const float c_fp = ng_bf16_bits_to_f32(
                  ng_f32_to_bf16_bits(static_cast<float>(c) * fp));
              s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - c_fp));
            }
            if (has_pres && c > 0) {
              s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - pp));
            }
          }
          if (has_rep) {
            s = (s < 0.0f) ? (s * rp) : (s / rp);
            s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s));
          }
          s_chunk[col] = ng_f32_to_bf16_bits(s);
        }
      }
      __syncthreads();
      if (tid == 0 && has_rep && u_len < max_unique && vocab_offset == 0 &&
          len > 0 && s_saw_tok0 == 0) {
        float s = ng_bf16_bits_to_f32(s_chunk[0]);
        s = (s < 0.0f) ? (s * rp) : (s / rp);
        s_chunk[0] = ng_f32_to_bf16_bits(s);
      }
      __syncthreads();
    }
  }

  float temp = 1.0f;
  if (temps != nullptr) {
    float t = ng_read_param_f32(temps, r, temp_bf16);
    temp = (t == 0.0f) ? 1.0f : t;
  }
  const bool apply_temp = (temps != nullptr && temp != 1.0f);

  // Step 2: Convert in-place to descending uint16 (largest -> 0, NaN -> 0xFFFF)
  // + 256-bin Pass-0 hist!
  for (int32_t c = tid; c < len; c += 512) {
    uint16_t b = s_chunk[c];
    if (apply_temp) {
      b = ng_f32_to_bf16_bits(ng_bf16_bits_to_f32(b) / temp);
    }
    const uint16_t d16 = static_cast<uint16_t>(~ng_bf16_to_ordered_u16(b));
    s_chunk[c] = d16;
    atomicAdd(&hp[hs][d16 >> 8], 1u);
  }
  __syncthreads();

  // Pass-0 prefix scan over 256 bins (8 warps, tid < 256).
  uint32_t bc0 = 0u, sc0 = 0u;
  if (tid < 256) {
    bc0 = hp[0][tid] + hp[1][tid] + hp[2][tid] + hp[3][tid];
    sc0 = bc0;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
      const uint32_t up = __shfl_up_sync(0xffffffffu, sc0, off);
      if (lane >= off) sc0 += up;
    }
    if (lane == 31) s_wsum[wid] = sc0;
  }
  __syncthreads();
  if (wid == 0) {
    uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
    uint32_t wi = ws;
#pragma unroll
    for (int32_t off = 1; off < 8; off <<= 1) {
      const uint32_t up = __shfl_up_sync(0xffffffffu, wi, off);
      if (lane >= off) wi += up;
    }
    if (lane < 8) s_wbase[lane] = wi - ws;
  }
  if (tid == 0) {
    s_mode = 0u;
    s_gt_cnt = 0u;
    s_need_ties = 0u;
    s_gt_cur = 0u;
    s_eq_written = 0;
  }
  __syncthreads();

  const uint32_t uk = static_cast<uint32_t>(k_out);
  if (tid < 256) {
    const uint32_t incl = sc0 + s_wbase[wid];
    const uint32_t excl = incl - bc0;
    if (excl < uk && incl >= uk) {
      s_b0 = static_cast<uint32_t>(tid);
      s_rem0 = uk - excl;
      s_gt_cnt = excl;
      if (bc0 == (uk - excl)) {
        s_thresh16 = (static_cast<uint32_t>(tid) << 8) | 0xFFu;
        s_mode = 2u;  // exact cut at bin boundary: take all d16 <= thresh16
      }
    }
  }
  __syncthreads();

  // Pass-1: refine lower 8 bits only for elements inside bin s_b0.
  if (s_mode == 0u) {
    for (int32_t i = tid; i < 4 * 256; i += 512) hp[i >> 8][i & 255] = 0u;
    __syncthreads();
    const uint32_t b0 = s_b0;
    for (int32_t c = tid; c < len; c += 512) {
      const uint32_t d16 = s_chunk[c];
      if ((d16 >> 8) == b0) {
        atomicAdd(&hp[hs][d16 & 0xFFu], 1u);
      }
    }
    __syncthreads();
    uint32_t bc1 = 0u, sc1 = 0u;
    if (tid < 256) {
      bc1 = hp[0][tid] + hp[1][tid] + hp[2][tid] + hp[3][tid];
      sc1 = bc1;
#pragma unroll
      for (int32_t off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, sc1, off);
        if (lane >= off) sc1 += up;
      }
      if (lane == 31) s_wsum[wid] = sc1;
    }
    __syncthreads();
    if (wid == 0) {
      uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
      uint32_t wi = ws;
#pragma unroll
      for (int32_t off = 1; off < 8; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, wi, off);
        if (lane >= off) wi += up;
      }
      if (lane < 8) s_wbase[lane] = wi - ws;
    }
    __syncthreads();
    if (tid < 256) {
      const uint32_t rem0 = s_rem0;
      const uint32_t incl = sc1 + s_wbase[wid];
      const uint32_t excl = incl - bc1;
      if (excl < rem0 && incl >= rem0) {
        s_thresh16 = (b0 << 8) | static_cast<uint32_t>(tid);
        s_gt_cnt = s_gt_cnt + excl;
        s_need_ties = rem0 - excl;
        if (bc1 == (rem0 - excl)) s_mode = 2u;
      }
    }
    __syncthreads();
  }

  // Step 3: Collect strictly-greater (or <= thresh16 if exact boundary) +
  // deterministic ascending-ID ties!
  const uint32_t mode = s_mode;
  const uint16_t thresh16 = static_cast<uint16_t>(s_thresh16);
  const uint32_t gt_cnt = s_gt_cnt;
  const int32_t need_ties = static_cast<int32_t>(s_need_ties);

  if (mode == 2u) {
    for (int32_t c = tid; c < len; c += 512) {
      const uint16_t d16 = s_chunk[c];
      if (d16 <= thresh16) {
        const uint32_t pos = atomicAdd(&s_gt_cur, 1u);
        if (pos < uk) {
          const bool is_nan = (d16 >= 0xFF81u);
          out_row[pos * 2] = __float_as_int(
              is_nan ? -INFINITY
                     : ng_bf16_bits_to_f32(desc16_to_bf16_bits(d16)));
          out_row[pos * 2 + 1] =
              is_nan ? -1 : static_cast<int32_t>(vocab_offset + c);
        }
      }
    }
  } else {
    if (gt_cnt > 0u) {
      for (int32_t c = tid; c < len; c += 512) {
        const uint16_t d16 = s_chunk[c];
        if (d16 < thresh16) {
          const uint32_t pos = atomicAdd(&s_gt_cur, 1u);
          if (pos < gt_cnt) {
            const bool is_nan = (d16 >= 0xFF81u);
            out_row[pos * 2] = __float_as_int(
                is_nan ? -INFINITY
                       : ng_bf16_bits_to_f32(desc16_to_bf16_bits(d16)));
            out_row[pos * 2 + 1] =
                is_nan ? -1 : static_cast<int32_t>(vocab_offset + c);
          }
        }
      }
      __syncthreads();
    }
    const uint32_t lane_mask_lt = (lane == 0) ? 0u : ((1u << lane) - 1u);
    for (int32_t base = 0; base < len; base += 512) {
      if (s_eq_written >= need_ties) break;
      const int32_t c = base + tid;
      const bool match = (c < len) && (s_chunk[c] == thresh16);
      const uint32_t bm = __ballot_sync(0xffffffffu, match);
      const int32_t w_tot = __popc(bm);
      const int32_t w_rank = __popc(bm & lane_mask_lt);
      if (lane == 0) s_wsum[wid] = static_cast<uint32_t>(w_tot);
      __syncthreads();
      if (wid == 0) {
        uint32_t ws = (lane < 16) ? s_wsum[lane] : 0u;
        uint32_t wi = ws;
#pragma unroll
        for (int32_t off = 1; off < 16; off <<= 1) {
          const uint32_t up = __shfl_up_sync(0xffffffffu, wi, off);
          if (lane >= off) wi += up;
        }
        if (lane < 16) s_wbase[lane] = wi - ws;
        if (lane == 15) s_wsum[0] = wi;
      }
      __syncthreads();
      const int32_t prev_w = s_eq_written;
      if (match) {
        const int32_t tie_idx =
            prev_w + static_cast<int32_t>(s_wbase[wid]) + w_rank;
        if (tie_idx < need_ties) {
          const int32_t pos = static_cast<int32_t>(gt_cnt) + tie_idx;
          const bool is_nan = (thresh16 >= 0xFF81u);
          out_row[pos * 2] = __float_as_int(
              is_nan ? -INFINITY
                     : ng_bf16_bits_to_f32(desc16_to_bf16_bits(thresh16)));
          out_row[pos * 2 + 1] =
              is_nan ? -1 : static_cast<int32_t>(vocab_offset + c);
        }
      }
      __syncthreads();
      if (tid == 0) {
        s_eq_written = prev_w + static_cast<int32_t>(s_wsum[0]);
      }
      __syncthreads();
    }
  }
}

__global__ void __launch_bounds__(256)
    local_penalty_topk_chunk8_kernel(const uint16_t* __restrict__ local_logits,
                                     int32_t* __restrict__ tmp_packed,
                                     int64_t M,
                                     int64_t V_local,
                                     int64_t chunk_len,
                                     int64_t vocab_offset,
                                     int32_t k_out,
                                     const int64_t* __restrict__ unique_ids,
                                     const int32_t* __restrict__ unique_counts,
                                     const int32_t* __restrict__ unique_lens,
                                     int64_t max_unique,
                                     const void* __restrict__ freq_pen,
                                     bool freq_bf16,
                                     const void* __restrict__ pres_pen,
                                     bool pres_bf16,
                                     const void* __restrict__ rep_pen,
                                     bool rep_bf16,
                                     const void* __restrict__ temps,
                                     bool temp_bf16) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x);
  const int64_t r = blk >> 3;
  const int64_t p = blk & 7;
  if (r >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int64_t c_start = p * chunk_len;
  const int64_t c_end =
      (c_start + chunk_len < V_local) ? (c_start + chunk_len) : V_local;
  const int32_t len =
      static_cast<int32_t>(c_end > c_start ? (c_end - c_start) : 0);
  int32_t* out_row = tmp_packed + blk * static_cast<int64_t>(k_out) * 2;
  if (len <= 0) {
    for (int32_t i = tid; i < k_out; i += 256) {
      out_row[i * 2] = __float_as_int(-INFINITY);
      out_row[i * 2 + 1] = -1;
    }
    return;
  }

  __shared__ uint16_t s_chunk[2048];
  __shared__ uint16_t s_ord[2048];
  __shared__ uint64_t s_whist[8][4];
  __shared__ int32_t s_wcnt[8];
  __shared__ int32_t s_saw_tok0;
  __shared__ uint32_t s_prefix_val;
  __shared__ uint32_t s_gt_count;
  __shared__ uint32_t s_need_ties;
  __shared__ uint32_t s_gt_cursor;
  __shared__ int32_t s_eq_written;

  const uint16_t* g_chunk = local_logits + r * V_local + c_start;
  if (((reinterpret_cast<uintptr_t>(g_chunk) & 15u) == 0u) &&
      ((len & 7) == 0)) {
    const uint4* g_v = reinterpret_cast<const uint4*>(g_chunk);
    uint4* s_v = reinterpret_cast<uint4*>(s_chunk);
    const int32_t nvec = len >> 3;
    for (int32_t i = tid; i < nvec; i += 256) {
      s_v[i] = g_v[i];
    }
  } else {
    for (int32_t c = tid; c < len; c += 256) {
      s_chunk[c] = g_chunk[c];
    }
  }
  __syncthreads();

  // Step 1: Exact local-shard penalties on tokens falling in this chunk.
  const bool has_freq = (freq_pen != nullptr && unique_ids != nullptr &&
                         unique_counts != nullptr && max_unique > 0);
  const bool has_pres = (pres_pen != nullptr && unique_ids != nullptr &&
                         unique_counts != nullptr && max_unique > 0);
  const bool has_fp = has_freq || has_pres;
  const bool has_rep =
      (rep_pen != nullptr && unique_ids != nullptr && max_unique > 0);
  if (has_fp || has_rep) {
    const float fp =
        has_freq ? ng_read_param_f32(freq_pen, r, freq_bf16) : 0.0f;
    const float pp =
        has_pres ? ng_read_param_f32(pres_pen, r, pres_bf16) : 0.0f;
    const float rp = has_rep ? ng_read_param_f32(rep_pen, r, rep_bf16) : 1.0f;
    if (fp != 0.0f || pp != 0.0f || rp != 1.0f) {
      if (tid == 0) s_saw_tok0 = 0;
      __syncthreads();
      int64_t u_len = max_unique;
      if (unique_lens != nullptr) {
        int64_t l = static_cast<int64_t>(unique_lens[r]);
        if (l < 0) l = 0;
        if (l < u_len) u_len = l;
      }
      const int64_t* u_ids = unique_ids + r * max_unique;
      const int32_t* u_cnts =
          has_fp ? (unique_counts + r * max_unique) : nullptr;
      const int64_t g_lo = vocab_offset + c_start;
      const int64_t g_hi = vocab_offset + c_end;
      for (int64_t j = tid; j < u_len; j += 256) {
        const int64_t tok = u_ids[j];
        if (tok == 0 && p == 0) {
          s_saw_tok0 = 1;
        }
        if (tok >= g_lo && tok < g_hi) {
          const int32_t col = static_cast<int32_t>(tok - g_lo);
          float s = ng_bf16_bits_to_f32(s_chunk[col]);
          if (has_fp) {
            const int32_t c = u_cnts[j];
            if (has_freq) {
              const float c_fp = ng_bf16_bits_to_f32(
                  ng_f32_to_bf16_bits(static_cast<float>(c) * fp));
              s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - c_fp));
            }
            if (has_pres && c > 0) {
              s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - pp));
            }
          }
          if (has_rep) {
            s = (s < 0.0f) ? (s * rp) : (s / rp);
            s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s));
          }
          s_chunk[col] = ng_f32_to_bf16_bits(s);
        }
      }
      __syncthreads();
      if (tid == 0 && p == 0 && has_rep && u_len < max_unique &&
          vocab_offset == 0 && len > 0 && s_saw_tok0 == 0) {
        float s = ng_bf16_bits_to_f32(s_chunk[0]);
        s = (s < 0.0f) ? (s * rp) : (s / rp);
        s_chunk[0] = ng_f32_to_bf16_bits(s);
      }
      __syncthreads();
    }
  }

  // Step 2: Temperature scaling + compute ordered_u16 in SMEM.
  float temp = 1.0f;
  if (temps != nullptr) {
    float t = ng_read_param_f32(temps, r, temp_bf16);
    temp = (t == 0.0f) ? 1.0f : t;
  }
  const bool apply_temp = (temps != nullptr && temp != 1.0f);

  if (len <= k_out) {
    for (int32_t i = tid; i < k_out; i += 256) {
      if (i < len) {
        uint16_t b = s_chunk[i];
        if (apply_temp) b = ng_f32_to_bf16_bits(ng_bf16_bits_to_f32(b) / temp);
        out_row[i * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
        out_row[i * 2 + 1] = static_cast<int32_t>(vocab_offset + c_start + i);
      } else {
        out_row[i * 2] = __float_as_int(-INFINITY);
        out_row[i * 2 + 1] = -1;
      }
    }
    return;
  }

  // Load up to 8 elements per thread into registers while computing temp +
  // ordered key!
  uint16_t r_ord[8];
  int32_t n_mine = 0;
  for (int32_t c = tid; c < len; c += 256) {
    uint16_t b = s_chunk[c];
    if (apply_temp) {
      b = ng_f32_to_bf16_bits(ng_bf16_bits_to_f32(b) / temp);
      s_chunk[c] = b;
    }
    const uint16_t o = ng_bf16_to_ordered_u16(b);
    s_ord[c] = o;
    r_ord[n_mine++] = o;
  }
  if (tid == 0) {
    s_prefix_val = 0u;
    s_gt_count = 0u;
  }
  __syncthreads();

  // Step 3: 4-pass 16-bin ZERO-ATOMIC warp-reduced radix selection (bits 12, 8,
  // 4, 0).
  uint32_t prefix_mask = 0u;
  uint32_t prefix_val = 0u;
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const uint32_t shift = static_cast<uint32_t>(12 - pass * 4);
    uint64_t h0 = 0ULL, h1 = 0ULL, h2 = 0ULL, h3 = 0ULL;
    for (int i = 0; i < n_mine; ++i) {
      const uint32_t o = static_cast<uint32_t>(r_ord[i]);
      if ((o & prefix_mask) == prefix_val) {
        const uint32_t nib = (o >> shift) & 0xFu;
        const uint32_t grp = nib >> 2;
        const uint64_t add = 1ULL << ((nib & 3u) * 16u);
        if (grp == 0u)
          h0 += add;
        else if (grp == 1u)
          h1 += add;
        else if (grp == 2u)
          h2 += add;
        else
          h3 += add;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      h0 += __shfl_down_sync(0xffffffffu, h0, off);
      h1 += __shfl_down_sync(0xffffffffu, h1, off);
      h2 += __shfl_down_sync(0xffffffffu, h2, off);
      h3 += __shfl_down_sync(0xffffffffu, h3, off);
    }
    if (lane == 0) {
      s_whist[warp][0] = h0;
      s_whist[warp][1] = h1;
      s_whist[warp][2] = h2;
      s_whist[warp][3] = h3;
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t bins[16];
#pragma unroll
      for (int b = 0; b < 16; ++b) bins[b] = 0u;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        uint64_t v0 = s_whist[w][0], v1 = s_whist[w][1], v2 = s_whist[w][2],
                 v3 = s_whist[w][3];
        bins[0] += static_cast<uint32_t>(v0 & 0xFFFFu);
        bins[1] += static_cast<uint32_t>((v0 >> 16) & 0xFFFFu);
        bins[2] += static_cast<uint32_t>((v0 >> 32) & 0xFFFFu);
        bins[3] += static_cast<uint32_t>((v0 >> 48) & 0xFFFFu);
        bins[4] += static_cast<uint32_t>(v1 & 0xFFFFu);
        bins[5] += static_cast<uint32_t>((v1 >> 16) & 0xFFFFu);
        bins[6] += static_cast<uint32_t>((v1 >> 32) & 0xFFFFu);
        bins[7] += static_cast<uint32_t>((v1 >> 48) & 0xFFFFu);
        bins[8] += static_cast<uint32_t>(v2 & 0xFFFFu);
        bins[9] += static_cast<uint32_t>((v2 >> 16) & 0xFFFFu);
        bins[10] += static_cast<uint32_t>((v2 >> 32) & 0xFFFFu);
        bins[11] += static_cast<uint32_t>((v2 >> 48) & 0xFFFFu);
        bins[12] += static_cast<uint32_t>(v3 & 0xFFFFu);
        bins[13] += static_cast<uint32_t>((v3 >> 16) & 0xFFFFu);
        bins[14] += static_cast<uint32_t>((v3 >> 32) & 0xFFFFu);
        bins[15] += static_cast<uint32_t>((v3 >> 48) & 0xFFFFu);
      }
      uint32_t acc = s_gt_count;
      uint32_t win = 0u;
      for (int b = 15; b >= 0; --b) {
        if (acc + bins[b] >= static_cast<uint32_t>(k_out)) {
          win = static_cast<uint32_t>(b);
          break;
        }
        acc += bins[b];
      }
      s_gt_count = acc;
      s_prefix_val = prefix_val | (win << shift);
      if (pass == 3) {
        s_need_ties = static_cast<uint32_t>(k_out) - acc;
        s_gt_cursor = 0u;
        s_eq_written = 0;
      }
    }
    __syncthreads();
    prefix_mask |= (0xFu << shift);
    prefix_val = s_prefix_val;
  }

  const uint16_t thresh_ord = static_cast<uint16_t>(prefix_val);
  const uint32_t gt_count = s_gt_count;
  const int32_t need_ties = static_cast<int32_t>(s_need_ties);

  // Step 4a: Collect strictly-greater elements (at most k_out-1 <= 63 hits).
  if (gt_count > 0u) {
    for (int32_t c = tid; c < len; c += 256) {
      if (s_ord[c] > thresh_ord) {
        const uint32_t pos = atomicAdd(&s_gt_cursor, 1u);
        if (pos < gt_count) {
          out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(s_chunk[c]));
          out_row[pos * 2 + 1] =
              static_cast<int32_t>(vocab_offset + c_start + c);
        }
      }
    }
    __syncthreads();
  }

  // Step 4b: Deterministic ascending-ID tie collection via warp __ballot_sync
  // (<= 8 iters!).
  const uint32_t lane_mask_lt = (1u << lane) - 1u;
  for (int32_t base = 0; base < len; base += 256) {
    if (s_eq_written >= need_ties) break;
    const int32_t c = base + tid;
    const bool match = (c < len) && (s_ord[c] == thresh_ord);
    const uint32_t bm = __ballot_sync(0xffffffffu, match);
    const int32_t w_tot = __popc(bm);
    const int32_t w_rank = __popc(bm & lane_mask_lt);
    if (lane == 0) s_wcnt[warp] = w_tot;
    __syncthreads();
    int32_t w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += s_wcnt[w];
    const int32_t prev_w = s_eq_written;
    if (match && (prev_w + w_off + w_rank) < need_ties) {
      const int32_t pos =
          static_cast<int32_t>(gt_count) + prev_w + w_off + w_rank;
      out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(s_chunk[c]));
      out_row[pos * 2 + 1] = static_cast<int32_t>(vocab_offset + c_start + c);
    }
    __syncthreads();
    if (tid == 0) {
      int32_t tot_iter = 0;
      for (int w = 0; w < 8; ++w) tot_iter += s_wcnt[w];
      s_eq_written = prev_w + tot_iter;
    }
    __syncthreads();
  }
}

// Kernel 2: Merge 8 chunks * k_out (<= 512) candidates per row into exact
// top-k_out.
__global__ void __launch_bounds__(256)
    local_penalty_topk_merge8_kernel(const int32_t* __restrict__ tmp_packed,
                                     int32_t* __restrict__ out_packed,
                                     int64_t M,
                                     int32_t k_out,
                                     int32_t P) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t N = 8 * k_out;
  const int32_t* in_row = tmp_packed + r * static_cast<int64_t>(N) * 2;
  int32_t* out_row = out_packed + r * static_cast<int64_t>(k_out) * 2;

  __shared__ float s_v[512];
  __shared__ int32_t s_i[512];
  for (int idx = tid; idx < P; idx += 256) {
    if (idx < N) {
      const float v = __int_as_float(in_row[idx * 2]);
      const int32_t id = in_row[idx * 2 + 1];
      if (id >= 0 && !isnan(v)) {
        s_v[idx] = v;
        s_i[idx] = id;
      } else {
        s_v[idx] = -INFINITY;
        s_i[idx] = 0x7fffffff;
      }
    } else {
      s_v[idx] = -INFINITY;
      s_i[idx] = 0x7fffffff;
    }
  }
  __syncthreads();

  // Wave 9.5b: Relative-max 256-bin filter + 1-warp 64-elem register bitonic
  // sort!
  bool m8_fast_sorted = false;
  if (P <= 512 && k_out <= 64 && N > 64) {
    __shared__ uint32_t m8h[256];
    __shared__ uint32_t m8wsum[8];
    __shared__ uint32_t m8wbase[8];
    __shared__ uint32_t m8_cut;
    __shared__ uint32_t m8_cnt;
    __shared__ uint32_t m8_max_asc;
    __shared__ float m8v64[64];
    __shared__ int32_t m8i64[64];
    auto m8_to_asc = [](float v, int32_t id) -> uint32_t {
      if (id == 0x7fffffff || isnan(v) || (isinf(v) && v < 0.0f)) return 0u;
      if (isinf(v)) return 0xffffffffu;
      uint32_t u = __float_as_uint(v);
      if (u == 0x80000000u) u = 0u;
      return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };
    uint32_t lmax = 0u;
    for (int idx = tid; idx < N; idx += 256) {
      const uint32_t a = m8_to_asc(s_v[idx], s_i[idx]);
      if (a > lmax) lmax = a;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const uint32_t o = __shfl_xor_sync(0xffffffffu, lmax, off, 32);
      if (o > lmax) lmax = o;
    }
    if ((tid & 31) == 0) m8wsum[tid >> 5] = lmax;
    m8h[tid] = 0u;
    if (tid == 0) {
      m8_cut = 255u;
      m8_cnt = 0u;
    }
    __syncthreads();
    if (tid < 32) {
      uint32_t m = (tid < 8) ? m8wsum[tid] : 0u;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, m, off, 32);
        if (o > m) m = o;
      }
      if (tid == 0) m8_max_asc = m;
    }
    __syncthreads();
    const uint32_t max_asc = m8_max_asc;
    auto m8_bin = [max_asc, &m8_to_asc](float v, int32_t id) -> uint32_t {
      if (id == 0x7fffffff || isnan(v) || (isinf(v) && v < 0.0f)) return 255u;
      if (isinf(v)) return 0u;
      const uint32_t asc = m8_to_asc(v, id);
      const uint32_t diff = (max_asc >= asc) ? (max_asc - asc) : 0u;
      const uint32_t b = diff >> 15;
      return (b < 255u) ? b : 255u;
    };
    for (int idx = tid; idx < N; idx += 256) {
      atomicAdd(&m8h[m8_bin(s_v[idx], s_i[idx])], 1u);
    }
    __syncthreads();
    const int w = tid >> 5;
    const int ln = tid & 31;
    uint32_t bc = m8h[tid];
    uint32_t sc = bc;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      uint32_t up = __shfl_up_sync(0xffffffffu, sc, off);
      if (ln >= off) sc += up;
    }
    if (ln == 31) m8wsum[w] = sc;
    __syncthreads();
    if (w == 0) {
      uint32_t ws = (ln < 8) ? m8wsum[ln] : 0u;
      uint32_t wi = ws;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        uint32_t up = __shfl_up_sync(0xffffffffu, wi, off);
        if (ln >= off) wi += up;
      }
      if (ln < 8) m8wbase[ln] = wi - ws;
    }
    __syncthreads();
    const uint32_t incl = sc + m8wbase[w];
    const uint32_t excl = incl - bc;
    if (excl < static_cast<uint32_t>(k_out) &&
        incl >= static_cast<uint32_t>(k_out)) {
      m8_cut = static_cast<uint32_t>(tid);
      m8_cnt = incl;
    }
    __syncthreads();
    if (m8_cnt >= static_cast<uint32_t>(k_out) && m8_cnt <= 64u) {
      const uint32_t cut = m8_cut;
      if (tid == 0) m8wsum[0] = 0u;
      if (tid < 64) {
        m8v64[tid] = -INFINITY;
        m8i64[tid] = 0x7fffffff;
      }
      __syncthreads();
      for (int idx = tid; idx < N; idx += 256) {
        if (m8_bin(s_v[idx], s_i[idx]) <= cut) {
          uint32_t pos = atomicAdd(&m8wsum[0], 1u);
          if (pos < 64u) {
            m8v64[pos] = s_v[idx];
            m8i64[pos] = s_i[idx];
          }
        }
      }
      __syncthreads();
      if (tid < 32) {
        float v0 = m8v64[tid], v1 = m8v64[tid + 32];
        int32_t i0 = m8i64[tid], i1 = m8i64[tid + 32];
        auto cmp_shfl = [&](int k_st, int j_st) {
          for (int j = j_st; j > 0; j >>= 1) {
            if (j == 32) {
              const bool desc0 = ((tid & k_st) == 0);
              const bool a_bet = ng_cand_better(v0, i0, v1, i1);
              if (desc0 ? !a_bet : a_bet) {
                float tv = v0;
                v0 = v1;
                v1 = tv;
                int32_t ti = i0;
                i0 = i1;
                i1 = ti;
              }
            } else {
              const float o0v = __shfl_xor_sync(0xffffffffu, v0, j, 32);
              const int32_t o0i = __shfl_xor_sync(0xffffffffu, i0, j, 32);
              const bool d0 = ((tid & k_st) == 0) == ((tid & j) == 0);
              const bool b0 = ng_cand_better(v0, i0, o0v, o0i);
              if (d0 ? !b0 : b0) {
                v0 = o0v;
                i0 = o0i;
              }
              const float o1v = __shfl_xor_sync(0xffffffffu, v1, j, 32);
              const int32_t o1i = __shfl_xor_sync(0xffffffffu, i1, j, 32);
              const bool d1 =
                  (((tid + 32) & k_st) == 0) == (((tid + 32) & j) == 0);
              const bool b1 = ng_cand_better(v1, i1, o1v, o1i);
              if (d1 ? !b1 : b1) {
                v1 = o1v;
                i1 = o1i;
              }
            }
          }
        };
        for (int k = 2; k <= 64; k <<= 1) cmp_shfl(k, k >> 1);
        s_v[tid] = v0;
        s_i[tid] = i0;
        s_v[tid + 32] = v1;
        s_i[tid + 32] = i1;
      }
      __syncthreads();
      m8_fast_sorted = true;
    }
  }
  // Wave 6: Register warp-shuffle bitonic sort for all j < 32 (cuts 35/45
  // barriers at P=512!).
  if (!m8_fast_sorted && P <= 512) {
    auto shfl_j_lt32 = [&](int k_stage, int start_j) {
      const int idx0 = tid;
      float v0 = (idx0 < P) ? s_v[idx0] : -INFINITY;
      int32_t i0 = (idx0 < P) ? s_i[idx0] : 0x7fffffff;
      const int idx1 = tid + 256;
      float v1 = (idx1 < P) ? s_v[idx1] : -INFINITY;
      int32_t i1 = (idx1 < P) ? s_i[idx1] : 0x7fffffff;
      const bool desc0 = ((idx0 & k_stage) == 0);
      const bool desc1 = ((idx1 & k_stage) == 0);
      for (int j = start_j; j > 0; j >>= 1) {
        const float o0v = __shfl_xor_sync(0xffffffffu, v0, j, 32);
        const int32_t o0i = __shfl_xor_sync(0xffffffffu, i0, j, 32);
        const bool is_lo0 = ((idx0 & j) == 0);
        const bool keep_better0 = (desc0 == is_lo0);
        const bool a_bet0 = ng_cand_better(v0, i0, o0v, o0i);
        if (keep_better0 ? !a_bet0 : a_bet0) {
          v0 = o0v;
          i0 = o0i;
        }
        if (P > 256) {
          const float o1v = __shfl_xor_sync(0xffffffffu, v1, j, 32);
          const int32_t o1i = __shfl_xor_sync(0xffffffffu, i1, j, 32);
          const bool is_lo1 = ((idx1 & j) == 0);
          const bool keep_better1 = (desc1 == is_lo1);
          const bool a_bet1 = ng_cand_better(v1, i1, o1v, o1i);
          if (keep_better1 ? !a_bet1 : a_bet1) {
            v1 = o1v;
            i1 = o1i;
          }
        }
      }
      if (idx0 < P) {
        s_v[idx0] = v0;
        s_i[idx0] = i0;
      }
      if (idx1 < P) {
        s_v[idx1] = v1;
        s_i[idx1] = i1;
      }
      __syncthreads();
    };
    for (int k = 2; k <= P; k <<= 1) {
      int j = k >> 1;
      for (; j >= 32; j >>= 1) {
        for (int idx = tid; idx < P; idx += 256) {
          const int ixj = idx ^ j;
          if (ixj > idx) {
            const bool want_desc = ((idx & k) == 0);
            const float va = s_v[idx];
            const float vb = s_v[ixj];
            const int32_t ia = s_i[idx];
            const int32_t ib = s_i[ixj];
            const bool a_better = ng_cand_better(va, ia, vb, ib);
            if (want_desc ? !a_better : a_better) {
              s_v[idx] = vb;
              s_i[idx] = ib;
              s_v[ixj] = va;
              s_i[ixj] = ia;
            }
          }
        }
        __syncthreads();
      }
      if (j > 0) {
        shfl_j_lt32(k, j);
      }
    }
  } else {
    for (int k = 2; k <= P; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        for (int idx = tid; idx < P; idx += 256) {
          const int ixj = idx ^ j;
          if (ixj > idx) {
            const bool want_desc = ((idx & k) == 0);
            const float va = s_v[idx];
            const float vb = s_v[ixj];
            const int32_t ia = s_i[idx];
            const int32_t ib = s_i[ixj];
            const bool a_better = ng_cand_better(va, ia, vb, ib);
            if (want_desc ? !a_better : a_better) {
              s_v[idx] = vb;
              s_i[idx] = ib;
              s_v[ixj] = va;
              s_i[ixj] = ia;
            }
          }
        }
        __syncthreads();
      }
    }
  }

  for (int i = tid; i < k_out; i += 256) {
    out_row[i * 2] = __float_as_int(s_v[i]);
    out_row[i * 2 + 1] = (s_i[i] != 0x7fffffff) ? s_i[i] : -1;
  }
}

__global__ void local_penalty_topk_bf16_smem16k_kernel(
    const uint16_t* __restrict__ local_logits,
    int32_t* __restrict__ out_packed,
    int64_t M,
    int64_t V_local,
    int64_t vocab_offset,
    int32_t k_out,
    const int64_t* __restrict__ unique_ids,
    const int32_t* __restrict__ unique_counts,
    const int32_t* __restrict__ unique_lens,
    int64_t max_unique,
    const void* __restrict__ freq_pen,
    bool freq_bf16,
    const void* __restrict__ pres_pen,
    bool pres_bf16,
    const void* __restrict__ rep_pen,
    bool rep_bf16,
    const void* __restrict__ temps,
    bool temp_bf16) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const uint16_t* g_row = local_logits + r * V_local;
  int32_t* out_row = out_packed + r * static_cast<int64_t>(k_out) * 2;

  __shared__ uint16_t s_row[16384];
  __shared__ uint32_t s_hist[256];
  __shared__ int32_t s_scan[256];
  __shared__ int32_t s_saw_tok0;
  __shared__ uint32_t s_hi_bin;
  __shared__ uint32_t s_lo_bin;
  __shared__ uint32_t s_gt_count;
  __shared__ uint32_t s_need_ties;
  __shared__ uint32_t s_gt_cursor;
  __shared__ int32_t s_eq_written;

  if (((reinterpret_cast<uintptr_t>(g_row) & 15u) == 0u) &&
      ((V_local & 7) == 0)) {
    const uint4* g_v = reinterpret_cast<const uint4*>(g_row);
    uint4* s_v = reinterpret_cast<uint4*>(s_row);
    const int64_t nvec = V_local >> 3;
    for (int64_t i = tid; i < nvec; i += 256) {
      s_v[i] = g_v[i];
    }
  } else {
    for (int64_t c = tid; c < V_local; c += 256) {
      s_row[c] = g_row[c];
    }
  }
  __syncthreads();

  const bool has_freq = (freq_pen != nullptr && unique_ids != nullptr &&
                         unique_counts != nullptr && max_unique > 0);
  const bool has_pres = (pres_pen != nullptr && unique_ids != nullptr &&
                         unique_counts != nullptr && max_unique > 0);
  const bool has_fp = has_freq || has_pres;
  const bool has_rep =
      (rep_pen != nullptr && unique_ids != nullptr && max_unique > 0);
  if (has_fp || has_rep) {
    if (tid == 0) s_saw_tok0 = 0;
    __syncthreads();
    const float fp =
        has_freq ? ng_read_param_f32(freq_pen, r, freq_bf16) : 0.0f;
    const float pp =
        has_pres ? ng_read_param_f32(pres_pen, r, pres_bf16) : 0.0f;
    const float rp = has_rep ? ng_read_param_f32(rep_pen, r, rep_bf16) : 1.0f;
    int64_t u_len = max_unique;
    if (unique_lens != nullptr) {
      int64_t l = static_cast<int64_t>(unique_lens[r]);
      if (l < 0) l = 0;
      if (l < u_len) u_len = l;
    }
    const int64_t* u_ids = unique_ids + r * max_unique;
    const int32_t* u_cnts = has_fp ? (unique_counts + r * max_unique) : nullptr;
    for (int64_t j = tid; j < u_len; j += 256) {
      const int64_t tok = u_ids[j];
      if (tok == 0) {
        s_saw_tok0 = 1;
      }
      if (tok >= vocab_offset && tok < vocab_offset + V_local) {
        const int64_t col = tok - vocab_offset;
        float s = ng_bf16_bits_to_f32(s_row[col]);
        if (has_fp) {
          const int32_t c = u_cnts[j];
          if (has_freq) {
            const float c_fp = ng_bf16_bits_to_f32(
                ng_f32_to_bf16_bits(static_cast<float>(c) * fp));
            s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - c_fp));
          }
          if (has_pres && c > 0) {
            s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - pp));
          }
        }
        if (has_rep) {
          s = (s < 0.0f) ? (s * rp) : (s / rp);
          s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s));
        }
        s_row[col] = ng_f32_to_bf16_bits(s);
      }
    }
    __syncthreads();
    if (tid == 0 && has_rep && u_len < max_unique && vocab_offset == 0 &&
        V_local > 0 && s_saw_tok0 == 0) {
      float s = ng_bf16_bits_to_f32(s_row[0]);
      s = (s < 0.0f) ? (s * rp) : (s / rp);
      s_row[0] = ng_f32_to_bf16_bits(s);
    }
    __syncthreads();
  }

  float temp = 1.0f;
  if (temps != nullptr) {
    float t = ng_read_param_f32(temps, r, temp_bf16);
    temp = (t == 0.0f) ? 1.0f : t;
  }
  const bool apply_temp = (temps != nullptr && temp != 1.0f);

  s_hist[tid] = 0u;
  __syncthreads();
  for (int64_t c = tid; c < V_local; c += 256) {
    uint16_t b = s_row[c];
    if (apply_temp) {
      b = ng_f32_to_bf16_bits(ng_bf16_bits_to_f32(b) / temp);
      s_row[c] = b;
    }
    const uint16_t ord = ng_bf16_to_ordered_u16(b);
    atomicAdd(&s_hist[ord >> 8], 1u);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t acc = 0u;
    uint32_t hb = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (acc + cnt >= static_cast<uint32_t>(k_out)) {
        hb = static_cast<uint32_t>(b);
        break;
      }
      acc += cnt;
    }
    s_hi_bin = hb;
    s_gt_count = acc;
  }
  __syncthreads();

  const uint32_t hi_bin = s_hi_bin;
  s_hist[tid] = 0u;
  __syncthreads();
  for (int64_t c = tid; c < V_local; c += 256) {
    const uint16_t ord = ng_bf16_to_ordered_u16(s_row[c]);
    if (static_cast<uint32_t>(ord >> 8) == hi_bin) {
      atomicAdd(&s_hist[ord & 0xffu], 1u);
    }
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t acc = s_gt_count;
    uint32_t lb = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (acc + cnt >= static_cast<uint32_t>(k_out)) {
        lb = static_cast<uint32_t>(b);
        break;
      }
      acc += cnt;
    }
    s_lo_bin = lb;
    s_gt_count = acc;
    s_need_ties = static_cast<uint32_t>(k_out) - acc;
    s_gt_cursor = 0u;
    s_eq_written = 0;
  }
  __syncthreads();

  const uint16_t thresh_ord = static_cast<uint16_t>((hi_bin << 8) | s_lo_bin);
  const uint32_t gt_count = s_gt_count;
  const int32_t need_ties = static_cast<int32_t>(s_need_ties);

  if (gt_count > 0u) {
    for (int64_t c = tid; c < V_local; c += 256) {
      const uint16_t b = s_row[c];
      if (ng_bf16_to_ordered_u16(b) > thresh_ord) {
        const uint32_t pos = atomicAdd(&s_gt_cursor, 1u);
        if (pos < gt_count) {
          out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
          out_row[pos * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
        }
      }
    }
    __syncthreads();
  }

  for (int64_t base = 0; base < V_local; base += 256) {
    if (s_eq_written >= need_ties) {
      break;
    }
    const int64_t c = base + tid;
    int32_t match = 0;
    uint16_t b = 0u;
    if (c < V_local) {
      b = s_row[c];
      if (ng_bf16_to_ordered_u16(b) == thresh_ord) {
        match = 1;
      }
    }
    s_scan[tid] = match;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
      int32_t v = (tid >= off) ? s_scan[tid - off] : 0;
      __syncthreads();
      s_scan[tid] += v;
      __syncthreads();
    }
    const int32_t local_rank = s_scan[tid] - match;
    const int32_t prev_written = s_eq_written;
    if (match != 0 && (prev_written + local_rank) < need_ties) {
      const int32_t pos =
          static_cast<int32_t>(gt_count) + prev_written + local_rank;
      out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
      out_row[pos * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
    }
    __syncthreads();
    if (tid == 0) {
      s_eq_written = prev_written + s_scan[255];
    }
    __syncthreads();
  }
}

__global__ void local_penalty_topk_bf16_kernel(
    uint16_t* __restrict__ local_logits,
    int32_t* __restrict__ out_packed,
    int64_t M,
    int64_t V_local,
    int64_t vocab_offset,
    int32_t k_out,
    const int64_t* __restrict__ unique_ids,
    const int32_t* __restrict__ unique_counts,
    const int32_t* __restrict__ unique_lens,
    int64_t max_unique,
    const void* __restrict__ freq_pen,
    bool freq_bf16,
    const void* __restrict__ pres_pen,
    bool pres_bf16,
    const void* __restrict__ rep_pen,
    bool rep_bf16,
    const void* __restrict__ temps,
    bool temp_bf16) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  uint16_t* row = local_logits + r * V_local;
  int32_t* out_row = out_packed + r * static_cast<int64_t>(k_out) * 2;

  __shared__ uint32_t s_hist[256];
  __shared__ int32_t s_scan[256];
  __shared__ int32_t s_saw_tok0;
  __shared__ uint32_t s_hi_bin;
  __shared__ uint32_t s_lo_bin;
  __shared__ uint32_t s_gt_count;
  __shared__ uint32_t s_need_ties;
  __shared__ uint32_t s_gt_cursor;
  __shared__ int32_t s_eq_written;

  // Step 1: Apply exact local-shard penalties in-place on `row` (matching
  // Sampler::apply_logits_processors order: freq+pres -> BF16 -> rep -> BF16).
  const bool has_freq = (freq_pen != nullptr && unique_ids != nullptr &&
                         unique_counts != nullptr && max_unique > 0);
  const bool has_pres = (pres_pen != nullptr && unique_ids != nullptr &&
                         unique_counts != nullptr && max_unique > 0);
  const bool has_fp = has_freq || has_pres;
  const bool has_rep =
      (rep_pen != nullptr && unique_ids != nullptr && max_unique > 0);
  if (has_fp || has_rep) {
    if (tid == 0) s_saw_tok0 = 0;
    __syncthreads();
    const float fp =
        has_freq ? ng_read_param_f32(freq_pen, r, freq_bf16) : 0.0f;
    const float pp =
        has_pres ? ng_read_param_f32(pres_pen, r, pres_bf16) : 0.0f;
    const float rp = has_rep ? ng_read_param_f32(rep_pen, r, rep_bf16) : 1.0f;
    int64_t u_len = max_unique;
    if (unique_lens != nullptr) {
      int64_t l = static_cast<int64_t>(unique_lens[r]);
      if (l < 0) l = 0;
      if (l < u_len) u_len = l;
    }
    const int64_t* u_ids = unique_ids + r * max_unique;
    const int32_t* u_cnts = has_fp ? (unique_counts + r * max_unique) : nullptr;
    for (int64_t j = tid; j < u_len; j += 256) {
      const int64_t tok = u_ids[j];
      if (tok == 0) {
        s_saw_tok0 = 1;
      }
      if (tok >= vocab_offset && tok < vocab_offset + V_local) {
        const int64_t col = tok - vocab_offset;
        float s = ng_bf16_bits_to_f32(row[col]);
        if (has_fp) {
          const int32_t c = u_cnts[j];
          // Match logits_utils.cpp:31-32 exact two-step BF16 sub_ rounding.
          if (has_freq) {
            const float c_fp = ng_bf16_bits_to_f32(
                ng_f32_to_bf16_bits(static_cast<float>(c) * fp));
            s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - c_fp));
          }
          if (has_pres && c > 0) {
            s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - pp));
          }
        }
        if (has_rep) {
          s = (s < 0.0f) ? (s * rp) : (s / rp);
          s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s));
        }
        row[col] = ng_f32_to_bf16_bits(s);
      }
    }
    __syncthreads();
    // Exact parity with dense gather/scatter repetition penalty when
    // unique_token_ids is zero-padded beyond u_len (applies rep once to tok 0).
    if (tid == 0 && has_rep && u_len < max_unique && vocab_offset == 0 &&
        V_local > 0 && s_saw_tok0 == 0) {
      float s = ng_bf16_bits_to_f32(row[0]);
      s = (s < 0.0f) ? (s * rp) : (s / rp);
      row[0] = ng_f32_to_bf16_bits(s);
    }
    __syncthreads();
  }

  // Step 2: Apply temperature in-place (matching
  // logits_utils::apply_temperatures) and build pass-1 radix histogram over top
  // 8 bits of ordered BF16.
  float temp = 1.0f;
  if (temps != nullptr) {
    float t = ng_read_param_f32(temps, r, temp_bf16);
    temp = (t == 0.0f) ? 1.0f : t;
  }
  const bool apply_temp = (temps != nullptr && temp != 1.0f);

  // Trivial small-shard fast path (V_local <= k_out).
  if (V_local <= static_cast<int64_t>(k_out)) {
    for (int32_t c = tid; c < k_out; c += 256) {
      if (static_cast<int64_t>(c) < V_local) {
        uint16_t b = row[c];
        if (apply_temp) {
          b = ng_f32_to_bf16_bits(ng_bf16_bits_to_f32(b) / temp);
        }
        out_row[c * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
        out_row[c * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
      } else {
        out_row[c * 2] = __float_as_int(-INFINITY);
        out_row[c * 2 + 1] = -1;
      }
    }
    return;
  }

  s_hist[tid] = 0u;
  __syncthreads();
  for (int64_t c = tid; c < V_local; c += 256) {
    uint16_t b = row[c];
    if (apply_temp) {
      b = ng_f32_to_bf16_bits(ng_bf16_bits_to_f32(b) / temp);
      row[c] = b;
    }
    const uint16_t ord = ng_bf16_to_ordered_u16(b);
    atomicAdd(&s_hist[ord >> 8], 1u);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t acc = 0u;
    uint32_t hb = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (acc + cnt >= static_cast<uint32_t>(k_out)) {
        hb = static_cast<uint32_t>(b);
        break;
      }
      acc += cnt;
    }
    s_hi_bin = hb;
    s_gt_count = acc;
  }
  __syncthreads();

  // Pass 2: low 8 bits histogram within s_hi_bin.
  const uint32_t hi_bin = s_hi_bin;
  s_hist[tid] = 0u;
  __syncthreads();
  for (int64_t c = tid; c < V_local; c += 256) {
    const uint16_t ord = ng_bf16_to_ordered_u16(row[c]);
    if (static_cast<uint32_t>(ord >> 8) == hi_bin) {
      atomicAdd(&s_hist[ord & 0xffu], 1u);
    }
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t acc = s_gt_count;
    uint32_t lb = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (acc + cnt >= static_cast<uint32_t>(k_out)) {
        lb = static_cast<uint32_t>(b);
        break;
      }
      acc += cnt;
    }
    s_lo_bin = lb;
    s_gt_count = acc;
    s_need_ties = static_cast<uint32_t>(k_out) - acc;
    s_gt_cursor = 0u;
    s_eq_written = 0;
  }
  __syncthreads();

  const uint16_t thresh_ord = static_cast<uint16_t>((hi_bin << 8) | s_lo_bin);
  const uint32_t gt_count = s_gt_count;
  const int32_t need_ties = static_cast<int32_t>(s_need_ties);

  // Pass 3a: Collect all strictly-greater elements (count == gt_count < k_out).
  if (gt_count > 0u) {
    for (int64_t c = tid; c < V_local; c += 256) {
      const uint16_t b = row[c];
      if (ng_bf16_to_ordered_u16(b) > thresh_ord) {
        const uint32_t pos = atomicAdd(&s_gt_cursor, 1u);
        if (pos < gt_count) {
          out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
          out_row[pos * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
        }
      }
    }
    __syncthreads();
  }

  // Pass 3b: Collect first `need_ties` elements with ord == thresh_ord in
  // strictly ascending global token ID order via deterministic SMEM scan.
  for (int64_t base = 0; base < V_local; base += 256) {
    if (s_eq_written >= need_ties) {
      break;
    }
    const int64_t c = base + tid;
    int32_t match = 0;
    uint16_t b = 0u;
    if (c < V_local) {
      b = row[c];
      if (ng_bf16_to_ordered_u16(b) == thresh_ord) {
        match = 1;
      }
    }
    s_scan[tid] = match;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
      int32_t v = (tid >= off) ? s_scan[tid - off] : 0;
      __syncthreads();
      s_scan[tid] += v;
      __syncthreads();
    }
    const int32_t local_rank = s_scan[tid] - match;
    const int32_t prev_written = s_eq_written;
    if (match != 0 && (prev_written + local_rank) < need_ties) {
      const int32_t pos =
          static_cast<int32_t>(gt_count) + prev_written + local_rank;
      out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
      out_row[pos * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
    }
    __syncthreads();
    if (tid == 0) {
      s_eq_written = prev_written + s_scan[255];
    }
    __syncthreads();
  }
}

__global__ void penalty_table_init_slots_kernel(
    uint16_t* __restrict__ penalty_table,
    const int32_t* __restrict__ slot_ids,
    const uint8_t* __restrict__ init_mask,
    const int64_t* __restrict__ unique_ids,
    const int32_t* __restrict__ unique_counts,
    const int32_t* __restrict__ unique_lens,
    int64_t B,
    int64_t max_slots,
    int64_t V_local,
    int64_t max_unique,
    int64_t vocab_offset) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (b >= B) {
    return;
  }
  if (init_mask == nullptr || init_mask[b] == 0u) {
    return;
  }
  const int32_t slot = slot_ids[b];
  if (slot < 0 || static_cast<int64_t>(slot) >= max_slots) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  uint16_t* row = penalty_table + static_cast<int64_t>(slot) * V_local;

  for (int64_t c = tid; c < V_local; c += 256) {
    row[c] = 0u;
  }
  __syncthreads();

  if (unique_ids != nullptr && max_unique > 0) {
    int64_t u_len = max_unique;
    if (unique_lens != nullptr) {
      int64_t l = static_cast<int64_t>(unique_lens[b]);
      if (l < 0) {
        l = 0;
      }
      if (l < u_len) {
        u_len = l;
      }
    }
    const int64_t* u_ids = unique_ids + b * max_unique;
    const int32_t* u_cnts =
        (unique_counts != nullptr) ? (unique_counts + b * max_unique) : nullptr;
    for (int64_t j = tid; j < u_len; j += 256) {
      const int64_t tok = u_ids[j];
      if (tok >= vocab_offset && tok < vocab_offset + V_local) {
        const int32_t c = (u_cnts != nullptr) ? u_cnts[j] : 0;
        uint16_t enc = 1u;
        if (c > 0) {
          enc = (c >= 65534) ? static_cast<uint16_t>(65535u)
                             : static_cast<uint16_t>(1 + c);
        }
        row[tok - vocab_offset] = enc;
      }
    }
  }
}

__device__ __forceinline__ uint16_t
apply_penalty_and_temp_bf16(uint16_t b,
                            const uint16_t* pen_row,
                            int64_t c,
                            bool row_has_pen,
                            bool row_has_fp,
                            bool row_has_rep,
                            float fp,
                            float pp,
                            float rp,
                            bool apply_temp,
                            float temp) {
  if (row_has_pen) {
    const uint16_t e = pen_row[c];
    if (e > 0u) {
      float s = ng_bf16_bits_to_f32(b);
      if (row_has_fp && e >= 2u) {
        const int32_t cnt = static_cast<int32_t>(e) - 1;
        const float c_fp = ng_bf16_bits_to_f32(
            ng_f32_to_bf16_bits(static_cast<float>(cnt) * fp));
        s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - c_fp));
        s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - pp));
      }
      if (row_has_rep) {
        s = (s < 0.0f) ? (s * rp) : (s / rp);
        s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s));
      }
      b = ng_f32_to_bf16_bits(s);
    }
  }
  if (apply_temp) {
    b = ng_f32_to_bf16_bits(ng_bf16_bits_to_f32(b) / temp);
  }
  return b;
}

__device__ __forceinline__ uint16_t
apply_penalty_and_temp_bf16(uint16_t b,
                            uint16_t e,
                            bool row_has_pen,
                            bool row_has_fp,
                            bool row_has_rep,
                            float fp,
                            float pp,
                            float rp,
                            bool apply_temp,
                            float temp) {
  if (row_has_pen && e > 0u) {
    float s = ng_bf16_bits_to_f32(b);
    if (row_has_fp && e >= 2u) {
      const int32_t cnt = static_cast<int32_t>(e) - 1;
      const float c_fp = ng_bf16_bits_to_f32(
          ng_f32_to_bf16_bits(static_cast<float>(cnt) * fp));
      s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - c_fp));
      s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s - pp));
    }
    if (row_has_rep) {
      s = (s < 0.0f) ? (s * rp) : (s / rp);
      s = ng_bf16_bits_to_f32(ng_f32_to_bf16_bits(s));
    }
    b = ng_f32_to_bf16_bits(s);
  }
  if (apply_temp) {
    b = ng_f32_to_bf16_bits(ng_bf16_bits_to_f32(b) / temp);
  }
  return b;
}

__global__ void __launch_bounds__(256)
    local_penalty_topk_table_bf16_fast_kernel(
        uint16_t* __restrict__ local_logits,
        int32_t* __restrict__ out_packed,
        int64_t B,
        int64_t Q,
        int64_t V_local,
        int64_t vocab_offset,
        int32_t k_out,
        const uint16_t* __restrict__ penalty_table,
        int64_t max_slots,
        const int32_t* __restrict__ slot_ids_b,
        const float* __restrict__ freq_pen_b,
        const float* __restrict__ pres_pen_b,
        const float* __restrict__ rep_pen_b,
        const void* __restrict__ temps,
        bool temp_bf16) {
  const int64_t M = B * Q;
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= M) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int64_t seq = r / Q;
  const int64_t vec_v = V_local >> 3;
  uint16_t* row = local_logits + r * V_local;
  uint4* row_v = reinterpret_cast<uint4*>(row);
  int32_t* out_row = out_packed + r * static_cast<int64_t>(k_out) * 2;

  __shared__ uint32_t s_hist4[4][256];
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_warp_cnt[2][8];
  __shared__ uint32_t s_hi_bin;
  __shared__ uint32_t s_lo_bin;
  __shared__ uint32_t s_gt_count;
  __shared__ uint32_t s_need_ties;
  __shared__ uint32_t s_gt_cursor;

  const int32_t slot =
      (slot_ids_b != nullptr && seq < B) ? slot_ids_b[seq] : -1;
  const bool valid_slot = (penalty_table != nullptr && slot >= 0 &&
                           static_cast<int64_t>(slot) < max_slots);
  const float fp =
      (valid_slot && freq_pen_b != nullptr) ? freq_pen_b[seq] : 0.0f;
  const float pp =
      (valid_slot && pres_pen_b != nullptr) ? pres_pen_b[seq] : 0.0f;
  const float rp = (valid_slot && rep_pen_b != nullptr) ? rep_pen_b[seq] : 1.0f;
  const bool row_has_fp = valid_slot && (fp != 0.0f || pp != 0.0f);
  const bool row_has_rep = valid_slot && (rp != 1.0f);
  const bool row_has_pen = row_has_fp || row_has_rep;
  const uint4* pen_v =
      row_has_pen ? reinterpret_cast<const uint4*>(
                        penalty_table + static_cast<int64_t>(slot) * V_local)
                  : nullptr;

  float temp = 1.0f;
  if (temps != nullptr) {
    const float t = ng_read_param_f32(temps, r, temp_bf16);
    temp = (t == 0.0f) ? 1.0f : t;
  }
  const bool apply_temp = (temps != nullptr && temp != 1.0f);
  const bool mutate_row = row_has_pen || apply_temp;

  // Pass 1: 4-bank histogram + optional vectorized penalty/temp update.
  s_hist4[0][tid] = 0u;
  s_hist4[1][tid] = 0u;
  s_hist4[2][tid] = 0u;
  s_hist4[3][tid] = 0u;
  __syncthreads();
  uint32_t* my_hist = s_hist4[tid & 3];
  for (int64_t c = tid; c < vec_v; c += 256) {
    const uint4 rv = row_v[c];
    uint4 pv = make_uint4(0u, 0u, 0u, 0u);
    if (row_has_pen) {
      pv = __ldg(pen_v + c);
    }
    uint16_t b0 = static_cast<uint16_t>(rv.x & 0xffffu);
    uint16_t b1 = static_cast<uint16_t>(rv.x >> 16);
    uint16_t b2 = static_cast<uint16_t>(rv.y & 0xffffu);
    uint16_t b3 = static_cast<uint16_t>(rv.y >> 16);
    uint16_t b4 = static_cast<uint16_t>(rv.z & 0xffffu);
    uint16_t b5 = static_cast<uint16_t>(rv.z >> 16);
    uint16_t b6 = static_cast<uint16_t>(rv.w & 0xffffu);
    uint16_t b7 = static_cast<uint16_t>(rv.w >> 16);
    if (mutate_row) {
      b0 = apply_penalty_and_temp_bf16(b0,
                                       static_cast<uint16_t>(pv.x & 0xffffu),
                                       row_has_pen,
                                       row_has_fp,
                                       row_has_rep,
                                       fp,
                                       pp,
                                       rp,
                                       apply_temp,
                                       temp);
      b1 = apply_penalty_and_temp_bf16(b1,
                                       static_cast<uint16_t>(pv.x >> 16),
                                       row_has_pen,
                                       row_has_fp,
                                       row_has_rep,
                                       fp,
                                       pp,
                                       rp,
                                       apply_temp,
                                       temp);
      b2 = apply_penalty_and_temp_bf16(b2,
                                       static_cast<uint16_t>(pv.y & 0xffffu),
                                       row_has_pen,
                                       row_has_fp,
                                       row_has_rep,
                                       fp,
                                       pp,
                                       rp,
                                       apply_temp,
                                       temp);
      b3 = apply_penalty_and_temp_bf16(b3,
                                       static_cast<uint16_t>(pv.y >> 16),
                                       row_has_pen,
                                       row_has_fp,
                                       row_has_rep,
                                       fp,
                                       pp,
                                       rp,
                                       apply_temp,
                                       temp);
      b4 = apply_penalty_and_temp_bf16(b4,
                                       static_cast<uint16_t>(pv.z & 0xffffu),
                                       row_has_pen,
                                       row_has_fp,
                                       row_has_rep,
                                       fp,
                                       pp,
                                       rp,
                                       apply_temp,
                                       temp);
      b5 = apply_penalty_and_temp_bf16(b5,
                                       static_cast<uint16_t>(pv.z >> 16),
                                       row_has_pen,
                                       row_has_fp,
                                       row_has_rep,
                                       fp,
                                       pp,
                                       rp,
                                       apply_temp,
                                       temp);
      b6 = apply_penalty_and_temp_bf16(b6,
                                       static_cast<uint16_t>(pv.w & 0xffffu),
                                       row_has_pen,
                                       row_has_fp,
                                       row_has_rep,
                                       fp,
                                       pp,
                                       rp,
                                       apply_temp,
                                       temp);
      b7 = apply_penalty_and_temp_bf16(b7,
                                       static_cast<uint16_t>(pv.w >> 16),
                                       row_has_pen,
                                       row_has_fp,
                                       row_has_rep,
                                       fp,
                                       pp,
                                       rp,
                                       apply_temp,
                                       temp);
      uint4 st;
      st.x = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
      st.y = static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16);
      st.z = static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 16);
      st.w = static_cast<uint32_t>(b6) | (static_cast<uint32_t>(b7) << 16);
      row_v[c] = st;
    }
    atomicAdd(&my_hist[ng_bf16_to_ordered_u16(b0) >> 8], 1u);
    atomicAdd(&my_hist[ng_bf16_to_ordered_u16(b1) >> 8], 1u);
    atomicAdd(&my_hist[ng_bf16_to_ordered_u16(b2) >> 8], 1u);
    atomicAdd(&my_hist[ng_bf16_to_ordered_u16(b3) >> 8], 1u);
    atomicAdd(&my_hist[ng_bf16_to_ordered_u16(b4) >> 8], 1u);
    atomicAdd(&my_hist[ng_bf16_to_ordered_u16(b5) >> 8], 1u);
    atomicAdd(&my_hist[ng_bf16_to_ordered_u16(b6) >> 8], 1u);
    atomicAdd(&my_hist[ng_bf16_to_ordered_u16(b7) >> 8], 1u);
  }
  __syncthreads();
  s_hist[tid] =
      s_hist4[0][tid] + s_hist4[1][tid] + s_hist4[2][tid] + s_hist4[3][tid];
  __syncthreads();
  if (tid == 0) {
    uint32_t acc = 0u;
    uint32_t hb = 0u;
    for (int32_t b = 255; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (acc + cnt >= static_cast<uint32_t>(k_out)) {
        hb = static_cast<uint32_t>(b);
        break;
      }
      acc += cnt;
    }
    s_hi_bin = hb;
    s_gt_count = acc;
  }
  __syncthreads();

  // Pass 2: low-byte histogram inside s_hi_bin (plain global reads coherent
  // with Pass 1).
  const uint32_t hi_bin = s_hi_bin;
  s_hist[tid] = 0u;
  __syncthreads();
  for (int64_t c = tid; c < vec_v; c += 256) {
    const uint4 rv = row_v[c];
    const uint16_t o0 =
        ng_bf16_to_ordered_u16(static_cast<uint16_t>(rv.x & 0xffffu));
    const uint16_t o1 =
        ng_bf16_to_ordered_u16(static_cast<uint16_t>(rv.x >> 16));
    const uint16_t o2 =
        ng_bf16_to_ordered_u16(static_cast<uint16_t>(rv.y & 0xffffu));
    const uint16_t o3 =
        ng_bf16_to_ordered_u16(static_cast<uint16_t>(rv.y >> 16));
    const uint16_t o4 =
        ng_bf16_to_ordered_u16(static_cast<uint16_t>(rv.z & 0xffffu));
    const uint16_t o5 =
        ng_bf16_to_ordered_u16(static_cast<uint16_t>(rv.z >> 16));
    const uint16_t o6 =
        ng_bf16_to_ordered_u16(static_cast<uint16_t>(rv.w & 0xffffu));
    const uint16_t o7 =
        ng_bf16_to_ordered_u16(static_cast<uint16_t>(rv.w >> 16));
    if (static_cast<uint32_t>(o0 >> 8) == hi_bin)
      atomicAdd(&s_hist[o0 & 0xffu], 1u);
    if (static_cast<uint32_t>(o1 >> 8) == hi_bin)
      atomicAdd(&s_hist[o1 & 0xffu], 1u);
    if (static_cast<uint32_t>(o2 >> 8) == hi_bin)
      atomicAdd(&s_hist[o2 & 0xffu], 1u);
    if (static_cast<uint32_t>(o3 >> 8) == hi_bin)
      atomicAdd(&s_hist[o3 & 0xffu], 1u);
    if (static_cast<uint32_t>(o4 >> 8) == hi_bin)
      atomicAdd(&s_hist[o4 & 0xffu], 1u);
    if (static_cast<uint32_t>(o5 >> 8) == hi_bin)
      atomicAdd(&s_hist[o5 & 0xffu], 1u);
    if (static_cast<uint32_t>(o6 >> 8) == hi_bin)
      atomicAdd(&s_hist[o6 & 0xffu], 1u);
    if (static_cast<uint32_t>(o7 >> 8) == hi_bin)
      atomicAdd(&s_hist[o7 & 0xffu], 1u);
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t acc = s_gt_count;
    uint32_t lb = 0u;
    for (int32_t b = 255; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (acc + cnt >= static_cast<uint32_t>(k_out)) {
        lb = static_cast<uint32_t>(b);
        break;
      }
      acc += cnt;
    }
    s_lo_bin = lb;
    s_gt_count = acc;
    s_need_ties = static_cast<uint32_t>(k_out) - acc;
    s_gt_cursor = 0u;
  }
  __syncthreads();

  const uint16_t thresh_ord = static_cast<uint16_t>((hi_bin << 8) | s_lo_bin);
  const uint32_t gt_count = s_gt_count;
  const int32_t need_ties = static_cast<int32_t>(s_need_ties);

  // Pass 3: collect all elements strictly greater than threshold.
  if (gt_count > 0u) {
    for (int64_t c = tid; c < vec_v; c += 256) {
      const uint4 rv = row_v[c];
      const int64_t base_col = c << 3;
      const uint16_t vals[8] = {
          static_cast<uint16_t>(rv.x & 0xffffu),
          static_cast<uint16_t>(rv.x >> 16),
          static_cast<uint16_t>(rv.y & 0xffffu),
          static_cast<uint16_t>(rv.y >> 16),
          static_cast<uint16_t>(rv.z & 0xffffu),
          static_cast<uint16_t>(rv.z >> 16),
          static_cast<uint16_t>(rv.w & 0xffffu),
          static_cast<uint16_t>(rv.w >> 16),
      };
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        if (ng_bf16_to_ordered_u16(vals[i]) > thresh_ord) {
          const uint32_t pos = atomicAdd(&s_gt_cursor, 1u);
          if (pos < gt_count) {
            out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(vals[i]));
            out_row[pos * 2 + 1] =
                static_cast<int32_t>(vocab_offset + base_col + i);
          }
        }
      }
    }
    __syncthreads();
  }

  // Pass 4: deterministic ascending-ID tie collection via warp ballot +
  // double-buffered counts.
  const uint32_t lane_mask_lt = (1u << lane) - 1u;
  int32_t eq_written = 0;
  int32_t iter = 0;
  for (int64_t base = 0; base < V_local && eq_written < need_ties;
       base += 256, ++iter) {
    const int64_t c = base + tid;
    const uint16_t b = (c < V_local) ? row[c] : 0u;
    const bool match =
        (c < V_local) && (ng_bf16_to_ordered_u16(b) == thresh_ord);
    const uint32_t mask = __ballot_sync(0xffffffffu, match);
    const int32_t buf = iter & 1;
    if (lane == 0) {
      s_warp_cnt[buf][warp] = static_cast<uint32_t>(__popc(mask));
    }
    __syncthreads();
    int32_t warp_off = 0;
    int32_t chunk_tot = 0;
#pragma unroll
    for (int32_t w = 0; w < 8; ++w) {
      const int32_t wc = static_cast<int32_t>(s_warp_cnt[buf][w]);
      if (w < warp) {
        warp_off += wc;
      }
      chunk_tot += wc;
    }
    if (chunk_tot > 0 && match) {
      const int32_t local_rank = warp_off + __popc(mask & lane_mask_lt);
      if (eq_written + local_rank < need_ties) {
        const int32_t pos =
            static_cast<int32_t>(gt_count) + eq_written + local_rank;
        out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
        out_row[pos * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
      }
    }
    eq_written += chunk_tot;
  }
}

__global__ void local_penalty_topk_table_bf16_kernel(
    uint16_t* __restrict__ local_logits,
    int32_t* __restrict__ out_packed,
    int64_t B,
    int64_t Q,
    int64_t V_local,
    int64_t vocab_offset,
    int32_t k_out,
    const uint16_t* __restrict__ penalty_table,
    int64_t max_slots,
    const int32_t* __restrict__ slot_ids_b,
    const float* __restrict__ freq_pen_b,
    const float* __restrict__ pres_pen_b,
    const float* __restrict__ rep_pen_b,
    const void* __restrict__ temps,
    bool temp_bf16) {
  const int64_t M = B * Q;
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= M) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t seq = r / Q;
  uint16_t* row = local_logits + r * V_local;
  int32_t* out_row = out_packed + r * static_cast<int64_t>(k_out) * 2;

  __shared__ uint32_t s_hist[256];
  __shared__ int32_t s_scan[256];
  __shared__ uint32_t s_hi_bin;
  __shared__ uint32_t s_lo_bin;
  __shared__ uint32_t s_gt_count;
  __shared__ uint32_t s_need_ties;
  __shared__ uint32_t s_gt_cursor;
  __shared__ int32_t s_eq_written;

  const int32_t slot =
      (slot_ids_b != nullptr && seq < B) ? slot_ids_b[seq] : -1;
  const bool valid_slot = (penalty_table != nullptr && slot >= 0 &&
                           static_cast<int64_t>(slot) < max_slots);
  const float fp =
      (valid_slot && freq_pen_b != nullptr) ? freq_pen_b[seq] : 0.0f;
  const float pp =
      (valid_slot && pres_pen_b != nullptr) ? pres_pen_b[seq] : 0.0f;
  const float rp = (valid_slot && rep_pen_b != nullptr) ? rep_pen_b[seq] : 1.0f;
  const bool row_has_fp = valid_slot && (fp != 0.0f || pp != 0.0f);
  const bool row_has_rep = valid_slot && (rp != 1.0f);
  const bool row_has_pen = row_has_fp || row_has_rep;
  const uint16_t* pen_row =
      row_has_pen ? (penalty_table + static_cast<int64_t>(slot) * V_local)
                  : nullptr;

  float temp = 1.0f;
  if (temps != nullptr) {
    float t = ng_read_param_f32(temps, r, temp_bf16);
    temp = (t == 0.0f) ? 1.0f : t;
  }
  const bool apply_temp = (temps != nullptr && temp != 1.0f);
  const bool mutate_row = row_has_pen || apply_temp;

  if (V_local <= static_cast<int64_t>(k_out)) {
    for (int32_t c = tid; c < k_out; c += 256) {
      if (static_cast<int64_t>(c) < V_local) {
        uint16_t b = row[c];
        if (mutate_row) {
          b = apply_penalty_and_temp_bf16(b,
                                          pen_row,
                                          c,
                                          row_has_pen,
                                          row_has_fp,
                                          row_has_rep,
                                          fp,
                                          pp,
                                          rp,
                                          apply_temp,
                                          temp);
        }
        out_row[c * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
        out_row[c * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
      } else {
        out_row[c * 2] = __float_as_int(-INFINITY);
        out_row[c * 2 + 1] = -1;
      }
    }
    return;
  }

  s_hist[tid] = 0u;
  __syncthreads();
  for (int64_t c = tid; c < V_local; c += 256) {
    uint16_t b = row[c];
    if (mutate_row) {
      b = apply_penalty_and_temp_bf16(b,
                                      pen_row,
                                      c,
                                      row_has_pen,
                                      row_has_fp,
                                      row_has_rep,
                                      fp,
                                      pp,
                                      rp,
                                      apply_temp,
                                      temp);
      row[c] = b;
    }
    const uint16_t ord = ng_bf16_to_ordered_u16(b);
    atomicAdd(&s_hist[ord >> 8], 1u);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t acc = 0u;
    uint32_t hb = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (acc + cnt >= static_cast<uint32_t>(k_out)) {
        hb = static_cast<uint32_t>(b);
        break;
      }
      acc += cnt;
    }
    s_hi_bin = hb;
    s_gt_count = acc;
  }
  __syncthreads();

  const uint32_t hi_bin = s_hi_bin;
  s_hist[tid] = 0u;
  __syncthreads();
  for (int64_t c = tid; c < V_local; c += 256) {
    const uint16_t ord = ng_bf16_to_ordered_u16(row[c]);
    if (static_cast<uint32_t>(ord >> 8) == hi_bin) {
      atomicAdd(&s_hist[ord & 0xffu], 1u);
    }
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t acc = s_gt_count;
    uint32_t lb = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (acc + cnt >= static_cast<uint32_t>(k_out)) {
        lb = static_cast<uint32_t>(b);
        break;
      }
      acc += cnt;
    }
    s_lo_bin = lb;
    s_gt_count = acc;
    s_need_ties = static_cast<uint32_t>(k_out) - acc;
    s_gt_cursor = 0u;
    s_eq_written = 0;
  }
  __syncthreads();

  const uint16_t thresh_ord = static_cast<uint16_t>((hi_bin << 8) | s_lo_bin);
  const uint32_t gt_count = s_gt_count;
  const int32_t need_ties = static_cast<int32_t>(s_need_ties);

  if (gt_count > 0u) {
    for (int64_t c = tid; c < V_local; c += 256) {
      const uint16_t b = row[c];
      if (ng_bf16_to_ordered_u16(b) > thresh_ord) {
        const uint32_t pos = atomicAdd(&s_gt_cursor, 1u);
        if (pos < gt_count) {
          out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
          out_row[pos * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
        }
      }
    }
    __syncthreads();
  }

  for (int64_t base = 0; base < V_local; base += 256) {
    if (s_eq_written >= need_ties) {
      break;
    }
    const int64_t c = base + tid;
    int32_t match = 0;
    uint16_t b = 0u;
    if (c < V_local) {
      b = row[c];
      if (ng_bf16_to_ordered_u16(b) == thresh_ord) {
        match = 1;
      }
    }
    s_scan[tid] = match;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
      int32_t v = (tid >= off) ? s_scan[tid - off] : 0;
      __syncthreads();
      s_scan[tid] += v;
      __syncthreads();
    }
    const int32_t local_rank = s_scan[tid] - match;
    const int32_t prev_written = s_eq_written;
    if (match != 0 && (prev_written + local_rank) < need_ties) {
      const int32_t pos =
          static_cast<int32_t>(gt_count) + prev_written + local_rank;
      out_row[pos * 2] = __float_as_int(ng_bf16_bits_to_f32(b));
      out_row[pos * 2 + 1] = static_cast<int32_t>(vocab_offset + c);
    }
    __syncthreads();
    if (tid == 0) {
      s_eq_written = prev_written + s_scan[255];
    }
    __syncthreads();
  }
}

__global__ void penalty_table_update_accepted_kernel(
    uint16_t* __restrict__ penalty_table,
    const int32_t* __restrict__ slot_ids,
    const int64_t* __restrict__ next_tokens,
    int64_t B,
    int64_t Q,
    int64_t max_slots,
    int64_t V_local,
    int64_t vocab_offset) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (b >= B || threadIdx.x != 0) {
    return;
  }
  const int32_t slot = slot_ids[b];
  if (slot < 0 || static_cast<int64_t>(slot) >= max_slots) {
    return;
  }
  uint16_t* row = penalty_table + static_cast<int64_t>(slot) * V_local;
  const int64_t* toks = next_tokens + b * Q;
  for (int64_t q = 0; q < Q; ++q) {
    const int64_t tok = toks[q];
    if (tok < 0) {
      continue;
    }
    if (tok >= vocab_offset && tok < vocab_offset + V_local) {
      const int64_t col = tok - vocab_offset;
      const uint16_t cur = row[col];
      if (cur == 0u) {
        row[col] = 2u;
      } else if (cur < 65535u) {
        row[col] = static_cast<uint16_t>(cur + 1u);
      }
    }
  }
}

// Wave 4D: Stateless Philox-4x32-10 PRNG (Salmon et al. SC11 constants) for
// TP8-lockstep in-graph sampling & rejection verify with 0 torch::rand / 0 AG.
__device__ __forceinline__ uint4 w4_philox4x32_10(uint4 ctr, uint2 key) {
  constexpr uint32_t kPhiloxM4x32A = 0xD2511F53u;
  constexpr uint32_t kPhiloxM4x32B = 0xCD9E8D57u;
  constexpr uint32_t kPhiloxW32A = 0x9E3779B9u;
  constexpr uint32_t kPhiloxW32B = 0xBB67AE85u;
#pragma unroll
  for (int round = 0; round < 10; ++round) {
    const uint32_t hi0 = __umulhi(kPhiloxM4x32A, ctr.x);
    const uint32_t lo0 = kPhiloxM4x32A * ctr.x;
    const uint32_t hi1 = __umulhi(kPhiloxM4x32B, ctr.z);
    const uint32_t lo1 = kPhiloxM4x32B * ctr.z;
    ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    key.x += kPhiloxW32A;
    key.y += kPhiloxW32B;
  }
  return ctr;
}

__device__ __forceinline__ float w4_philox_u01(uint32_t x) {
  return static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
}

__global__ void merge_topk_topp_sample_kernel(
    const int32_t* __restrict__ gathered,
    int64_t world,
    int64_t M,
    int32_t k_in,
    int32_t P,
    const int64_t* __restrict__ top_k,
    const void* __restrict__ top_p,
    bool top_p_bf16,
    const bool* __restrict__ do_sample,
    const float* __restrict__ uniform_rand,
    uint64_t rng_seed,
    int64_t* __restrict__ out_next_tokens,
    int32_t* __restrict__ out_sparse_ids,
    float* __restrict__ out_sparse_probs,
    const uint32_t* __restrict__ rng_meta = nullptr) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t N = static_cast<int32_t>(world) * k_in;

  __shared__ float s_v[2048];
  __shared__ int32_t s_i[2048];
  __shared__ float s_p[256];

  // Load world * k_in candidates for row r; pad up to power-of-2 P <= 2048.
  for (int idx = tid; idx < P; idx += 256) {
    if (idx < N) {
      const int32_t w = idx / k_in;
      const int32_t k = idx - w * k_in;
      const int64_t off =
          ((static_cast<int64_t>(w) * M + r) * static_cast<int64_t>(k_in) + k) *
          2;
      const float v = __int_as_float(gathered[off]);
      const int32_t id = gathered[off + 1];
      if (id >= 0 && !isnan(v)) {
        s_v[idx] = v;
        s_i[idx] = id;
      } else {
        s_v[idx] = -INFINITY;
        s_i[idx] = 0x7fffffff;
      }
    } else {
      s_v[idx] = -INFINITY;
      s_i[idx] = 0x7fffffff;
    }
  }
  __syncthreads();

  // Wave 9.5a: Relative-to-max fine mantissa 256-bin filter ((max_asc - asc) >>
  // 15) reduces 320 -> <=64 elements in 99.99% of rows, then 1 warp (ZERO
  // __syncthreads) sorts top-64!
  bool use_radix256_fast_sort = false;
  if (P <= 512 && k_in <= 64 && N > 64) {
    __shared__ uint32_t mh[256];
    __shared__ uint32_t mwsum[8];
    __shared__ uint32_t mwbase[8];
    __shared__ uint32_t mb_cut;
    __shared__ uint32_t valid_count;
    __shared__ uint32_t m_max_asc;
    __shared__ float kv64[64];
    __shared__ int32_t ki64[64];
    auto f32_to_asc = [](float v, int32_t id) -> uint32_t {
      if (id == 0x7fffffff || isnan(v) || (isinf(v) && v < 0.0f)) return 0u;
      if (isinf(v)) return 0xffffffffu;
      uint32_t u = __float_as_uint(v);
      if (u == 0x80000000u) u = 0u;
      return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };
    uint32_t local_max = 0u;
    for (int idx = tid; idx < N; idx += 256) {
      const uint32_t a = f32_to_asc(s_v[idx], s_i[idx]);
      if (a > local_max) local_max = a;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const uint32_t o = __shfl_xor_sync(0xffffffffu, local_max, off, 32);
      if (o > local_max) local_max = o;
    }
    if ((tid & 31) == 0) mwsum[tid >> 5] = local_max;
    mh[tid] = 0u;
    if (tid == 0) {
      mb_cut = 255u;
      valid_count = 0u;
    }
    __syncthreads();
    if (tid < 32) {
      uint32_t m = (tid < 8) ? mwsum[tid] : 0u;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, m, off, 32);
        if (o > m) m = o;
      }
      if (tid == 0) m_max_asc = m;
    }
    __syncthreads();
    const uint32_t max_asc = m_max_asc;
    auto f32_hi8_desc = [max_asc, &f32_to_asc](float v,
                                               int32_t id) -> uint32_t {
      if (id == 0x7fffffff || isnan(v) || (isinf(v) && v < 0.0f)) return 255u;
      if (isinf(v)) return 0u;
      const uint32_t asc = f32_to_asc(v, id);
      const uint32_t diff = (max_asc >= asc) ? (max_asc - asc) : 0u;
      const uint32_t b = diff >> 15;
      return (b < 255u) ? b : 255u;
    };
    for (int idx = tid; idx < N; idx += 256) {
      atomicAdd(&mh[f32_hi8_desc(s_v[idx], s_i[idx])], 1u);
    }
    __syncthreads();
    const int w = tid >> 5;
    const int ln = tid & 31;
    uint32_t bc = mh[tid];
    uint32_t sc = bc;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      uint32_t up = __shfl_up_sync(0xffffffffu, sc, off);
      if (ln >= off) sc += up;
    }
    if (ln == 31) mwsum[w] = sc;
    __syncthreads();
    if (w == 0) {
      uint32_t ws = (ln < 8) ? mwsum[ln] : 0u;
      uint32_t wi = ws;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        uint32_t up = __shfl_up_sync(0xffffffffu, wi, off);
        if (ln >= off) wi += up;
      }
      if (ln < 8) mwbase[ln] = wi - ws;
    }
    __syncthreads();
    const uint32_t incl = sc + mwbase[w];
    const uint32_t excl = incl - bc;
    if (excl < static_cast<uint32_t>(k_in) &&
        incl >= static_cast<uint32_t>(k_in)) {
      mb_cut = static_cast<uint32_t>(tid);
      valid_count = incl;
    }
    __syncthreads();
    if (valid_count >= static_cast<uint32_t>(k_in) && valid_count <= 64u) {
      const uint32_t cut = mb_cut;
      if (tid == 0) mwsum[0] = 0u;
      if (tid < 64) {
        kv64[tid] = -INFINITY;
        ki64[tid] = 0x7fffffff;
      }
      __syncthreads();
      for (int idx = tid; idx < N; idx += 256) {
        if (f32_hi8_desc(s_v[idx], s_i[idx]) <= cut) {
          uint32_t pos = atomicAdd(&mwsum[0], 1u);
          if (pos < 64u) {
            kv64[pos] = s_v[idx];
            ki64[pos] = s_i[idx];
          }
        }
      }
      __syncthreads();
      // 1-warp 64-element bitonic sort (2 elems/lane, ZERO __syncthreads!)
      if (tid < 32) {
        float v0 = kv64[tid], v1 = kv64[tid + 32];
        int32_t i0 = ki64[tid], i1 = ki64[tid + 32];
        auto cmp_shfl = [&](int k_st, int j_st) {
          for (int j = j_st; j > 0; j >>= 1) {
            if (j == 32) {
              const bool desc0 = ((tid & k_st) == 0);
              const bool a_bet = ng_cand_better(v0, i0, v1, i1);
              if (desc0 ? !a_bet : a_bet) {
                float tv = v0;
                v0 = v1;
                v1 = tv;
                int32_t ti = i0;
                i0 = i1;
                i1 = ti;
              }
            } else {
              const float o0v = __shfl_xor_sync(0xffffffffu, v0, j, 32);
              const int32_t o0i = __shfl_xor_sync(0xffffffffu, i0, j, 32);
              const bool d0 = ((tid & k_st) == 0) == ((tid & j) == 0);
              const bool b0 = ng_cand_better(v0, i0, o0v, o0i);
              if (d0 ? !b0 : b0) {
                v0 = o0v;
                i0 = o0i;
              }
              const float o1v = __shfl_xor_sync(0xffffffffu, v1, j, 32);
              const int32_t o1i = __shfl_xor_sync(0xffffffffu, i1, j, 32);
              const bool d1 =
                  (((tid + 32) & k_st) == 0) == (((tid + 32) & j) == 0);
              const bool b1 = ng_cand_better(v1, i1, o1v, o1i);
              if (d1 ? !b1 : b1) {
                v1 = o1v;
                i1 = o1i;
              }
            }
          }
        };
        for (int k = 2; k <= 64; k <<= 1) cmp_shfl(k, k >> 1);
        s_v[tid] = v0;
        s_i[tid] = i0;
        s_v[tid + 32] = v1;
        s_i[tid + 32] = i1;
      }
      __syncthreads();
      use_radix256_fast_sort = true;
    }
  }
  if (!use_radix256_fast_sort && P <= 512) {
    auto shfl_j_lt32 = [&](int k_stage, int start_j) {
      const int idx0 = tid;
      float v0 = (idx0 < P) ? s_v[idx0] : -INFINITY;
      int32_t i0 = (idx0 < P) ? s_i[idx0] : 0x7fffffff;
      const int idx1 = tid + 256;
      float v1 = (idx1 < P) ? s_v[idx1] : -INFINITY;
      int32_t i1 = (idx1 < P) ? s_i[idx1] : 0x7fffffff;
      const bool desc0 = ((idx0 & k_stage) == 0);
      const bool desc1 = ((idx1 & k_stage) == 0);
      for (int j = start_j; j > 0; j >>= 1) {
        const float o0v = __shfl_xor_sync(0xffffffffu, v0, j, 32);
        const int32_t o0i = __shfl_xor_sync(0xffffffffu, i0, j, 32);
        const bool is_lo0 = ((idx0 & j) == 0);
        const bool keep_better0 = (desc0 == is_lo0);
        const bool a_bet0 = ng_cand_better(v0, i0, o0v, o0i);
        if (keep_better0 ? !a_bet0 : a_bet0) {
          v0 = o0v;
          i0 = o0i;
        }
        if (P > 256) {
          const float o1v = __shfl_xor_sync(0xffffffffu, v1, j, 32);
          const int32_t o1i = __shfl_xor_sync(0xffffffffu, i1, j, 32);
          const bool is_lo1 = ((idx1 & j) == 0);
          const bool keep_better1 = (desc1 == is_lo1);
          const bool a_bet1 = ng_cand_better(v1, i1, o1v, o1i);
          if (keep_better1 ? !a_bet1 : a_bet1) {
            v1 = o1v;
            i1 = o1i;
          }
        }
      }
      if (idx0 < P) {
        s_v[idx0] = v0;
        s_i[idx0] = i0;
      }
      if (idx1 < P) {
        s_v[idx1] = v1;
        s_i[idx1] = i1;
      }
      __syncthreads();
    };
    for (int k = 2; k <= P; k <<= 1) {
      int j = k >> 1;
      for (; j >= 32; j >>= 1) {
        for (int idx = tid; idx < P; idx += 256) {
          const int ixj = idx ^ j;
          if (ixj > idx) {
            const bool want_desc = ((idx & k) == 0);
            const float va = s_v[idx];
            const float vb = s_v[ixj];
            const int32_t ia = s_i[idx];
            const int32_t ib = s_i[ixj];
            const bool a_better = ng_cand_better(va, ia, vb, ib);
            if (want_desc ? !a_better : a_better) {
              s_v[idx] = vb;
              s_i[idx] = ib;
              s_v[ixj] = va;
              s_i[ixj] = ia;
            }
          }
        }
        __syncthreads();
      }
      if (j > 0) {
        shfl_j_lt32(k, j);
      }
    }
  } else if (!use_radix256_fast_sort) {
    for (int k = 2; k <= P; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        for (int idx = tid; idx < P; idx += 256) {
          const int ixj = idx ^ j;
          if (ixj > idx) {
            const bool want_desc = ((idx & k) == 0);
            const float va = s_v[idx];
            const float vb = s_v[ixj];
            const int32_t ia = s_i[idx];
            const int32_t ib = s_i[ixj];
            const bool a_better = ng_cand_better(va, ia, vb, ib);
            if (want_desc ? !a_better : a_better) {
              s_v[idx] = vb;
              s_i[idx] = ib;
              s_v[ixj] = va;
              s_i[ixj] = ia;
            }
          }
        }
        __syncthreads();
      }
    }
  }

  // Wave 8.2: Compute expf(s_v[i] - max_v) in parallel across threads 0..rk-1,
  // then thread 0 runs exact left-to-right FP32 cumsum (100% bit-exact!).
  int32_t rk_par = k_in;
  if (top_k != nullptr) {
    int64_t tk = top_k[r];
    if (tk > 0 && tk < static_cast<int64_t>(rk_par)) {
      rk_par = static_cast<int32_t>(tk);
    }
  }
  if (rk_par > N) rk_par = N;
  const float max_v_par = s_v[0];
  for (int32_t i = tid; i < rk_par; i += 256) {
    if (s_i[i] != 0x7fffffff && isfinite(s_v[i])) {
      s_p[i] = expf(s_v[i] - max_v_par);
    } else {
      s_p[i] = 0.0f;
    }
  }
  __syncthreads();
  if (tid == 0) {
    const int32_t rk = rk_par;
    const bool sample_row = (do_sample == nullptr) ? true : do_sample[r];
    float z1 = 0.0f;
    for (int32_t i = 0; i < rk; ++i) {
      z1 += s_p[i];
    }
    if (z1 > 0.0f) {
      const float inv_z1 = 1.0f / z1;
      for (int32_t i = 0; i < rk; ++i) {
        s_p[i] *= inv_z1;
      }
    } else if (rk > 0) {
      s_p[0] = 1.0f;
    }

    if (top_p != nullptr) {
      const float tp = ng_read_param_f32(top_p, r, top_p_bf16);
      if (tp < 1.0f) {
        float csum = 0.0f;
        float z2 = 0.0f;
        for (int32_t i = 0; i < rk; ++i) {
          const float p = s_p[i];
          const float prev_sum = csum;
          csum += p;
          if (i > 0 && prev_sum > tp) {
            s_p[i] = 0.0f;
          } else {
            z2 += p;
          }
        }
        if (z2 > 0.0f) {
          const float inv_z2 = 1.0f / z2;
          for (int32_t i = 0; i < rk; ++i) {
            s_p[i] *= inv_z2;
          }
        } else if (rk > 0) {
          s_p[0] = 1.0f;
        }
      }
    }

    int32_t* dst_ids = out_sparse_ids + r * static_cast<int64_t>(k_in);
    float* dst_probs = out_sparse_probs + r * static_cast<int64_t>(k_in);
    for (int32_t i = 0; i < k_in; ++i) {
      if (i < rk && s_i[i] != 0x7fffffff && s_p[i] > 0.0f) {
        dst_ids[i] = s_i[i];
        dst_probs[i] = s_p[i];
      } else {
        dst_ids[i] = -1;
        dst_probs[i] = 0.0f;
      }
    }

    if (!sample_row) {
      out_next_tokens[r] =
          static_cast<int64_t>(s_i[0] != 0x7fffffff ? s_i[0] : 0);
    } else {
      float u;
      if (rng_meta != nullptr) {
        const uint4 rv = w4_philox4x32_10(
            make_uint4(rng_meta[2], rng_meta[3], static_cast<uint32_t>(r), 0u),
            make_uint2(rng_meta[0], rng_meta[1]));
        u = w4_philox_u01(rv.x);
      } else {
        u = (uniform_rand != nullptr)
                ? uniform_rand[r]
                : splitmix64_u01(rng_seed, static_cast<uint64_t>(r));
      }
      float csum = 0.0f;
      int32_t picked = (s_i[0] != 0x7fffffff ? s_i[0] : 0);
      for (int32_t i = 0; i < rk; ++i) {
        const float p = s_p[i];
        if (p > 0.0f && s_i[i] != 0x7fffffff) {
          picked = s_i[i];
          csum += p;
          if (csum > u) {
            break;
          }
        }
      }
      out_next_tokens[r] = static_cast<int64_t>(picked);
    }
  }
}

__global__ void sparse_rejection_verify_kernel(
    const int64_t* __restrict__ draft_ids,
    const int32_t* __restrict__ sparse_ids,
    const float* __restrict__ sparse_probs,
    const int64_t* __restrict__ bonus_ids,
    const bool* __restrict__ do_sample,
    const float* __restrict__ u_acc,
    const float* __restrict__ u_rec,
    const int32_t* __restrict__ draft_sids,
    const float* __restrict__ draft_sprobs,
    int64_t* __restrict__ out_tokens,
    int64_t B,
    int64_t n_spec,
    int64_t num_val,
    int64_t K,
    int64_t K_d) {
  __shared__ float s_res[256];
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (b >= B || threadIdx.x != 0) return;
  const bool sample_row = (do_sample == nullptr) ? true : do_sample[b];
  const int64_t* d_row = draft_ids + b * n_spec;
  int64_t* o_row = out_tokens + b * num_val;
  const float* ua_row = u_acc + b * n_spec;
  const float* ur_row = u_rec + b * n_spec;

  for (int64_t s = 0; s < n_spec; ++s) {
    const int64_t dt = d_row[s];
    const int64_t base = (b * num_val + s) * K;
    const int32_t* sids = sparse_ids + base;
    const float* sprobs = sparse_probs + base;

    if (!sample_row) {
      const int32_t best = (K > 0 && sids[0] >= 0) ? sids[0] : 0;
      if (dt == static_cast<int64_t>(best)) {
        o_row[s] = dt;
        continue;
      }
      o_row[s] = static_cast<int64_t>(best);
      for (int64_t t = s + 1; t < num_val; ++t) {
        o_row[t] = -1;
      }
      return;
    }

    int64_t match_j = -1;
    float p_t = 0.0f;
    for (int64_t j = 0; j < K; ++j) {
      const int32_t sid = sids[j];
      if (sid < 0) continue;
      if (static_cast<int64_t>(sid) == dt) {
        match_j = j;
        p_t = sprobs[j];
        break;
      }
    }

    if (draft_sids != nullptr) {
      const int32_t* dsids = draft_sids + (b * n_spec + s) * K_d;
      const float* dsprobs = draft_sprobs + (b * n_spec + s) * K_d;
      float q_d = 0.0f;
      for (int64_t m = 0; m < K_d; ++m) {
        const int32_t did = dsids[m];
        if (did < 0) continue;
        if (static_cast<int64_t>(did) == dt) {
          q_d = dsprobs[m];
          break;
        }
      }
      // Exact division-free min(1, p_t / q_d) acceptance check.
      const bool accept =
          (q_d > 0.0f) ? (ua_row[s] * q_d < p_t) : (ua_row[s] < p_t);
      if (accept) {
        o_row[s] = dt;
        continue;
      }

      // Rejected: exact lossless residual norm(max(0, p_t - q_d)).
      // 100% of positive support lies inside sids (since p_t == 0 outside
      // sids).
      float rem_sum = 0.0f;
      for (int64_t j = 0; j < K; ++j) {
        const int32_t tid = sids[j];
        if (tid < 0) {
          s_res[j] = 0.0f;
          continue;
        }
        const float pt = sprobs[j];
        if (pt <= 0.0f) {
          s_res[j] = 0.0f;
          continue;
        }
        float qd = 0.0f;
        for (int64_t m = 0; m < K_d; ++m) {
          const int32_t did = dsids[m];
          if (did < 0) continue;
          if (did == tid) {
            qd = dsprobs[m];
            break;
          }
        }
        const float r = (pt > qd) ? (pt - qd) : 0.0f;
        s_res[j] = r;
        rem_sum += r;
      }
      int32_t recovered = (K > 0 && sids[0] >= 0) ? sids[0] : 0;
      if (rem_sum > 1e-6f) {
        const float thresh = ur_row[s] * rem_sum;
        float csum = 0.0f;
        for (int64_t j = 0; j < K; ++j) {
          if (sids[j] < 0) continue;
          const float r = s_res[j];
          if (r > 0.0f) {
            recovered = sids[j];
            csum += r;
            if (csum > thresh) {
              break;
            }
          }
        }
      } else {
        // FP rounding edge case where p_t == q_d: sample directly from p_t.
        float t_sum = 0.0f;
        for (int64_t j = 0; j < K; ++j) {
          if (sids[j] >= 0 && sprobs[j] > 0.0f) t_sum += sprobs[j];
        }
        if (t_sum > 0.0f) {
          const float thresh = ur_row[s] * t_sum;
          float csum = 0.0f;
          for (int64_t j = 0; j < K; ++j) {
            if (sids[j] >= 0 && sprobs[j] > 0.0f) {
              recovered = sids[j];
              csum += sprobs[j];
              if (csum > thresh) {
                break;
              }
            }
          }
        }
      }
      o_row[s] = static_cast<int64_t>(recovered);
      for (int64_t t = s + 1; t < num_val; ++t) {
        o_row[t] = -1;
      }
      return;
    }

    if (ua_row[s] < p_t) {
      o_row[s] = dt;
      continue;
    }

    // Rejected (greedy draft q_d = delta(dt)): sample from normalized (p_t with
    // p[dt]=0).
    float rem_sum = 0.0f;
    for (int64_t j = 0; j < K; ++j) {
      if (j == match_j || sids[j] < 0) continue;
      const float p = sprobs[j];
      if (p > 0.0f) rem_sum += p;
    }
    int32_t recovered = (K > 0 && sids[0] >= 0) ? sids[0] : 0;
    if (rem_sum > 0.0f) {
      const float thresh = ur_row[s] * rem_sum;
      float csum = 0.0f;
      for (int64_t j = 0; j < K; ++j) {
        if (j == match_j || sids[j] < 0) continue;
        const float p = sprobs[j];
        if (p > 0.0f) {
          recovered = sids[j];
          csum += p;
          if (csum > thresh) {
            break;
          }
        }
      }
    }
    o_row[s] = static_cast<int64_t>(recovered);
    for (int64_t t = s + 1; t < num_val; ++t) {
      o_row[t] = -1;
    }
    return;
  }

  // All n_spec draft tokens accepted -> emit bonus token.
  o_row[n_spec] = bonus_ids[b];
}

template <typename PosT>
__global__ void sparse_tree_2b_rejection_verify_kernel(
    const int64_t* __restrict__ draft,       // [B, K]
    const int32_t* __restrict__ sparse_ids,  // [B, Q, K_s]
    const float* __restrict__ sparse_probs,  // [B, Q, K_s]
    const PosT* __restrict__ positions,      // [B * Q]
    const bool* __restrict__ do_sample,      // [B] or nullptr
    const float* __restrict__ u_acc,         // [B, Q]
    const float* __restrict__ u_rec,         // [B, Q]
    int64_t* __restrict__ output,            // [B, Q]
    int64_t* __restrict__ branch_b_win,      // [B]
    uint8_t* __restrict__ embeddings,        // [B, Q, emb_row_bytes] or nullptr
    int64_t emb_row_bytes,
    int32_t K,
    int32_t Q,
    int32_t K_s,
    int32_t is_tree_2l,
    uint64_t rng_seed,
    const uint32_t* __restrict__ rng_meta = nullptr) {
  __shared__ int32_t s_bwin;
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t b_slot = Q - 2;
  const int32_t b_draft = K - 2;

  if (tid == 0) {
    const bool sample_row = (do_sample == nullptr) ? true : do_sample[r];
    const int64_t* d = draft + r * K;
    int64_t* o = output + r * Q;
    float ua_local[16];
    float ur_local[16];
    const float* ua = nullptr;
    const float* ur = nullptr;
    const int32_t eff_tree_2l =
        (rng_meta != nullptr) ? static_cast<int32_t>(rng_meta[4]) : is_tree_2l;
    if (rng_meta != nullptr) {
      const uint2 key = make_uint2(rng_meta[0], rng_meta[1]);
      const uint32_t s_lo = rng_meta[2];
      const uint32_t s_hi = rng_meta[3];
      for (int32_t s = 0; s < Q && s < 16; ++s) {
        const uint4 rv = w4_philox4x32_10(
            make_uint4(s_lo, s_hi, static_cast<uint32_t>(r * 32 + s), 1u), key);
        ua_local[s] = w4_philox_u01(rv.x);
        ur_local[s] = w4_philox_u01(rv.y);
      }
      ua = ua_local;
      ur = ur_local;
    } else if (u_acc != nullptr && u_rec != nullptr) {
      ua = u_acc + r * Q;
      ur = u_rec + r * Q;
    } else {
      for (int32_t s = 0; s < Q && s < 16; ++s) {
        ua_local[s] =
            splitmix64_u01(rng_seed, static_cast<uint64_t>(r * 32 + s * 2));
        ur_local[s] =
            splitmix64_u01(rng_seed, static_cast<uint64_t>(r * 32 + s * 2 + 1));
      }
      ua = ua_local;
      ur = ur_local;
    }

    auto slot_sids = [&](int32_t s) -> const int32_t* {
      return sparse_ids + (r * Q + s) * K_s;
    };
    auto slot_sprobs = [&](int32_t s) -> const float* {
      return sparse_probs + (r * Q + s) * K_s;
    };
    auto top0_of = [&](int32_t s) -> int64_t {
      const int32_t* sids = slot_sids(s);
      for (int32_t j = 0; j < K_s; ++j) {
        if (sids[j] >= 0) return static_cast<int64_t>(sids[j]);
      }
      return int64_t{0};
    };
    auto lookup_p = [&](int32_t s, int64_t tok) -> float {
      if (tok < 0) return 0.0f;
      const int32_t* sids = slot_sids(s);
      const float* sprobs = slot_sprobs(s);
      for (int32_t j = 0; j < K_s; ++j) {
        const int32_t sid = sids[j];
        if (sid < 0) continue;
        if (static_cast<int64_t>(sid) == tok) {
          return sprobs[j];
        }
      }
      return 0.0f;
    };
    auto sample_slot = [&](int32_t s, float u_val) -> int64_t {
      if (!sample_row) return top0_of(s);
      const int32_t* sids = slot_sids(s);
      const float* sprobs = slot_sprobs(s);
      float t_sum = 0.0f;
      for (int32_t j = 0; j < K_s; ++j) {
        if (sids[j] >= 0 && sprobs[j] > 0.0f) t_sum += sprobs[j];
      }
      int64_t picked = top0_of(s);
      if (t_sum > 0.0f) {
        const float thresh = u_val * t_sum;
        float csum = 0.0f;
        for (int32_t j = 0; j < K_s; ++j) {
          if (sids[j] >= 0 && sprobs[j] > 0.0f) {
            picked = static_cast<int64_t>(sids[j]);
            csum += sprobs[j];
            if (csum > thresh) break;
          }
        }
      }
      return picked;
    };
    auto sample_excl =
        [&](int32_t s, int64_t ex0, int64_t ex1, float u_val) -> int64_t {
      const int32_t* sids = slot_sids(s);
      const float* sprobs = slot_sprobs(s);
      float rem_sum = 0.0f;
      for (int32_t j = 0; j < K_s; ++j) {
        const int32_t sid = sids[j];
        if (sid < 0) continue;
        const int64_t id64 = static_cast<int64_t>(sid);
        if (id64 == ex0 || id64 == ex1) continue;
        const float p = sprobs[j];
        if (p > 0.0f) rem_sum += p;
      }
      if (rem_sum > 1e-6f) {
        const float thresh = u_val * rem_sum;
        float csum = 0.0f;
        int64_t picked = top0_of(s);
        for (int32_t j = 0; j < K_s; ++j) {
          const int32_t sid = sids[j];
          if (sid < 0) continue;
          const int64_t id64 = static_cast<int64_t>(sid);
          if (id64 == ex0 || id64 == ex1) continue;
          const float p = sprobs[j];
          if (p > 0.0f) {
            picked = id64;
            csum += p;
            if (csum > thresh) break;
          }
        }
        return picked;
      }
      return sample_slot(s, u_val);
    };
    auto verify_1 = [&](int32_t s, int64_t dt, int64_t& emitted) -> bool {
      if (!sample_row) {
        const int64_t t0 = top0_of(s);
        if (dt == t0) {
          emitted = dt;
          return true;
        }
        emitted = t0;
        return false;
      }
      const float pa = lookup_p(s, dt);
      if (ua[s] < pa) {
        emitted = dt;
        return true;
      }
      emitted = sample_excl(s, dt, int64_t{-1}, ur[s]);
      return false;
    };
    // Returns 1 if da accepted, 2 if db accepted (db >= 0 && db != da), 0 if
    // both rejected.
    auto verify_2 =
        [&](int32_t s, int64_t da, int64_t db, int64_t& emitted) -> int32_t {
      const bool has_b = (db >= 0 && db != da);
      if (!sample_row) {
        const int64_t t0 = top0_of(s);
        if (da == t0) {
          emitted = da;
          return 1;
        }
        if (has_b && db == t0) {
          emitted = db;
          return 2;
        }
        emitted = t0;
        return 0;
      }
      const float pa = lookup_p(s, da);
      if (ua[s] < pa) {
        emitted = da;
        return 1;
      }
      if (has_b) {
        const float pb = lookup_p(s, db);
        if (pb > 0.0f && ua[s] < pa + pb) {
          emitted = db;
          return 2;
        }
        emitted = sample_excl(s, da, db, ur[s]);
        return 0;
      }
      emitted = sample_excl(s, da, int64_t{-1}, ur[s]);
      return 0;
    };
    auto fill_tail = [&](int32_t start) {
      for (int32_t i = start; i < Q; ++i) o[i] = int64_t{-1};
    };

    auto sample_excl_k = [&](int32_t s,
                             const int64_t* ex,
                             int32_t n_ex,
                             float u_val) -> int64_t {
      const int32_t* sids = slot_sids(s);
      const float* sprobs = slot_sprobs(s);
      float rem_sum = 0.0f;
      for (int32_t j = 0; j < K_s; ++j) {
        const int32_t sid = sids[j];
        if (sid < 0) continue;
        const int64_t id64 = static_cast<int64_t>(sid);
        bool skip = false;
        for (int32_t e = 0; e < n_ex; ++e) {
          if (id64 == ex[e]) {
            skip = true;
            break;
          }
        }
        if (skip) continue;
        const float p = sprobs[j];
        if (p > 0.0f) rem_sum += p;
      }
      if (rem_sum > 1e-6f) {
        const float thresh = u_val * rem_sum;
        float csum = 0.0f;
        int64_t picked = top0_of(s);
        for (int32_t j = 0; j < K_s; ++j) {
          const int32_t sid = sids[j];
          if (sid < 0) continue;
          const int64_t id64 = static_cast<int64_t>(sid);
          bool skip = false;
          for (int32_t e = 0; e < n_ex; ++e) {
            if (id64 == ex[e]) {
              skip = true;
              break;
            }
          }
          if (skip) continue;
          const float p = sprobs[j];
          if (p > 0.0f) {
            picked = id64;
            csum += p;
            if (csum > thresh) break;
          }
        }
        return picked;
      }
      return sample_slot(s, u_val);
    };
    auto verify_k = [&](int32_t s,
                        const int64_t* cands,
                        int32_t n_c,
                        int64_t& emitted) -> int32_t {
      int64_t uniq[4];
      int32_t orig_idx[4];
      int32_t nu = 0;
      for (int32_t i = 0; i < n_c; ++i) {
        const int64_t tok = cands[i];
        if (tok < 0) continue;
        bool dup = false;
        for (int32_t u = 0; u < nu; ++u) {
          if (uniq[u] == tok) {
            dup = true;
            break;
          }
        }
        if (!dup) {
          uniq[nu] = tok;
          orig_idx[nu] = i + 1;
          ++nu;
        }
      }
      if (!sample_row) {
        const int64_t t0 = top0_of(s);
        for (int32_t u = 0; u < nu; ++u) {
          if (uniq[u] == t0) {
            emitted = t0;
            return orig_idx[u];
          }
        }
        emitted = t0;
        return 0;
      }
      float cum_p = 0.0f;
      for (int32_t u = 0; u < nu; ++u) {
        const float pu = lookup_p(s, uniq[u]);
        if (pu > 0.0f && ua[s] < cum_p + pu) {
          emitted = uniq[u];
          return orig_idx[u];
        }
        cum_p += pu;
      }
      emitted = sample_excl_k(s, uniq, nu, ur[s]);
      return 0;
    };

    const int64_t p0 = static_cast<int64_t>(positions[r * Q]);
    const int64_t pb = static_cast<int64_t>(positions[r * Q + b_slot]);
    const bool is_wide_rej = ((Q == 12 || Q == 16) && pb == p0 + 2);
    const int32_t branch_depth =
        is_wide_rej ? ((Q == 12) ? 4 : 5)
                    : ((Q == 6 || Q == 8 || Q == 10)
                           ? ((pb == p0 + 1) ? 0 : ((pb == p0 + 2) ? 1 : -1))
                           : -1);
    int32_t bwin = 0;

    if (is_wide_rej) {
      int64_t d0_cands[4] = {d[0], d[5], d[7], (Q == 16) ? d[9] : int64_t{-1}};
      int32_t n_d0 = (Q == 16) ? 4 : 3;
      int64_t tok0 = 0;
      const int32_t res0 = verify_k(0, d0_cands, n_d0, tok0);
      o[0] = tok0;
      if (res0 == 0) {
        fill_tail(1);
      } else if (res0 >= 2) {
        const int32_t win_grp = 3 + (res0 - 2);
        const int32_t win_slot = win_grp * 2;
        const int32_t cont_draft = win_slot;
        int64_t tok1 = 0;
        if (verify_1(win_slot, d[cont_draft], tok1)) {
          o[1] = tok1;
          o[2] = sample_slot(win_slot + 1, ur[win_slot + 1]);
          bwin = (win_grp << 8) | 3;
          fill_tail(3);
        } else {
          o[1] = tok1;
          bwin = (win_grp << 8) | 2;
          fill_tail(2);
        }
      } else {
        const int32_t d1_base_grp = (Q == 12) ? 5 : 6;
        int64_t d1_cands[4] = {
            d[1],
            d[d1_base_grp * 2 - 1],
            (Q == 16) ? d[(d1_base_grp + 1) * 2 - 1] : int64_t{-1},
            int64_t{-1}};
        int32_t n_d1 = (Q == 16) ? 3 : 2;
        int64_t tok1 = 0;
        const int32_t res1 = verify_k(1, d1_cands, n_d1, tok1);
        o[1] = tok1;
        if (res1 == 0) {
          fill_tail(2);
        } else if (res1 >= 2) {
          const int32_t win_grp = d1_base_grp + (res1 - 2);
          const int32_t win_slot = win_grp * 2;
          const int32_t cont_draft = win_slot;
          int64_t tok2 = 0;
          if (verify_1(win_slot, d[cont_draft], tok2)) {
            o[2] = tok2;
            o[3] = sample_slot(win_slot + 1, ur[win_slot + 1]);
            bwin = (win_grp << 8) | 14;
            fill_tail(4);
          } else {
            o[2] = tok2;
            bwin = (win_grp << 8) | 13;
            fill_tail(3);
          }
        } else {
          bool all_a = true;
          for (int32_t i = 2; i < 5; ++i) {
            int64_t tok = 0;
            if (!verify_1(i, d[i], tok)) {
              o[i] = tok;
              fill_tail(i + 1);
              all_a = false;
              break;
            }
            o[i] = tok;
          }
          if (all_a) {
            o[5] = sample_slot(5, ur[5]);
            fill_tail(6);
          }
        }
      }
    } else if (branch_depth < 0) {
      // Linear fallback when tree positions are linear.
      bool all_acc = true;
      for (int32_t i = 0; i < K; ++i) {
        int64_t tok = 0;
        if (!verify_1(i, d[i], tok)) {
          o[i] = tok;
          fill_tail(i + 1);
          all_acc = false;
          break;
        }
        o[i] = tok;
      }
      if (all_acc) {
        o[K] = sample_slot(K, ur[K]);
      }
    } else if (branch_depth == 0 && eff_tree_2l != 0) {
      // Tree-2L: Leaf 0 = d[b_draft] at b_slot (parent=root), Leaf 1 =
      // d[b_draft+1] at b_slot+1 (parent=a0).
      int64_t tok0 = 0;
      const int32_t res0 = verify_2(0, d[0], d[b_draft], tok0);
      o[0] = tok0;
      if (res0 == 2) {
        o[1] = sample_slot(b_slot, ur[b_slot]);
        bwin = 2;
        fill_tail(2);
      } else if (res0 == 0) {
        fill_tail(1);
      } else {
        int64_t tok1 = 0;
        const int32_t res1 = verify_2(1, d[1], d[b_draft + 1], tok1);
        o[1] = tok1;
        if (res1 == 2) {
          o[2] = sample_slot(b_slot + 1, ur[b_slot + 1]);
          bwin = 23;
          fill_tail(3);
        } else if (res1 == 0) {
          fill_tail(2);
        } else {
          bool all_a = true;
          for (int32_t i = 2; i < b_draft; ++i) {
            int64_t tok = 0;
            if (!verify_1(i, d[i], tok)) {
              o[i] = tok;
              fill_tail(i + 1);
              all_a = false;
              break;
            }
            o[i] = tok;
          }
          if (all_a) {
            o[b_draft] = sample_slot(b_draft, ur[b_draft]);
            fill_tail(b_draft + 1);
          }
        }
      }
    } else if (branch_depth == 0) {
      // Depth-0 Tree-2B: Branch B = [d[b_draft], d[b_draft+1]] at [b_slot,
      // b_slot+1].
      int64_t tok0 = 0;
      const int32_t res0 = verify_2(0, d[0], d[b_draft], tok0);
      o[0] = tok0;
      if (res0 == 1) {
        bool all_a = true;
        for (int32_t i = 1; i < b_draft; ++i) {
          int64_t tok = 0;
          if (!verify_1(i, d[i], tok)) {
            o[i] = tok;
            fill_tail(i + 1);
            all_a = false;
            break;
          }
          o[i] = tok;
        }
        if (all_a) {
          o[b_draft] = sample_slot(b_draft, ur[b_draft]);
          fill_tail(b_draft + 1);
        }
      } else if (res0 == 2) {
        int64_t tok1 = 0;
        if (verify_1(b_slot, d[b_draft + 1], tok1)) {
          o[1] = tok1;
          o[2] = sample_slot(b_slot + 1, ur[b_slot + 1]);
          bwin = 3;
          fill_tail(3);
        } else {
          o[1] = tok1;
          o[2] = int64_t{-1};
          bwin = 2;
          fill_tail(3);
        }
      } else {
        fill_tail(1);
      }
    } else {
      // Depth-1 Tree-2B: Branch B forks from a0 (slot 1): [d[b_draft],
      // d[b_draft+1]] at [b_slot, b_slot+1].
      int64_t tok0 = 0;
      if (!verify_1(0, d[0], tok0)) {
        o[0] = tok0;
        fill_tail(1);
      } else {
        o[0] = tok0;
        int64_t tok1 = 0;
        const int32_t res1 = verify_2(1, d[1], d[b_draft], tok1);
        o[1] = tok1;
        if (res1 == 1) {
          bool all_a = true;
          for (int32_t i = 2; i < b_draft; ++i) {
            int64_t tok = 0;
            if (!verify_1(i, d[i], tok)) {
              o[i] = tok;
              fill_tail(i + 1);
              all_a = false;
              break;
            }
            o[i] = tok;
          }
          if (all_a) {
            o[b_draft] = sample_slot(b_draft, ur[b_draft]);
            fill_tail(b_draft + 1);
          }
        } else if (res1 == 2) {
          int64_t tok2 = 0;
          if (verify_1(b_slot, d[b_draft + 1], tok2)) {
            o[2] = tok2;
            o[3] = sample_slot(b_slot + 1, ur[b_slot + 1]);
            bwin = 14;
            fill_tail(4);
          } else {
            o[2] = tok2;
            o[3] = int64_t{-1};
            bwin = 13;
            fill_tail(4);
          }
        } else {
          fill_tail(2);
        }
      }
    }
    branch_b_win[r] = static_cast<int64_t>(bwin);
    s_bwin = bwin;
  }
  __syncthreads();
  const int32_t bwin = s_bwin;
  const int64_t src_b = static_cast<int64_t>(b_slot);
  if (bwin >= 2 && embeddings != nullptr && emb_row_bytes > 0) {
    uint8_t* base = embeddings + r * Q * emb_row_bytes;
    auto copy_row = [&](int64_t src_slot, int64_t dst_slot) {
      const uint8_t* src = base + src_slot * emb_row_bytes;
      uint8_t* dst = base + dst_slot * emb_row_bytes;
      if ((emb_row_bytes & 15) == 0 && ((reinterpret_cast<uintptr_t>(src) |
                                         reinterpret_cast<uintptr_t>(dst)) &
                                        15u) == 0u) {
        const int64_t vecs = emb_row_bytes >> 4;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        for (int64_t v = tid; v < vecs; v += blockDim.x) {
          dv[v] = sv[v];
        }
      } else {
        for (int64_t b = tid; b < emb_row_bytes; b += blockDim.x) {
          dst[b] = src[b];
        }
      }
    };
    if (bwin >= 256) {
      const int64_t w_src = static_cast<int64_t>(bwin >> 8) * 2;
      const int32_t w_low = bwin & 0xFF;
      if (w_low < 10) {
        copy_row(w_src, 1);
        if (w_low >= 3) copy_row(w_src + 1, 2);
      } else {
        copy_row(w_src, 2);
        if (w_low >= 14) copy_row(w_src + 1, 3);
      }
    } else if (bwin == 23) {
      copy_row(src_b + 1, 2);
    } else if (bwin < 10) {
      copy_row(src_b, 1);
      if (bwin >= 3) copy_row(src_b + 1, 2);
    } else {
      copy_row(src_b, 2);
      if (bwin >= 14) copy_row(src_b + 1, 3);
    }
  }
}

}  // namespace

bool deepseek_v41_local_penalty_topk_uses_radix256(int64_t m,
                                                   int64_t v_local,
                                                   int64_t k_out) {
  return v_local <= 16384 && v_local > k_out && k_out <= 64 && m >= 4 &&
         m <= 256;
}

torch::Tensor deepseek_v41_local_penalty_topk_bf16(
    const torch::Tensor& local_logits,
    int64_t vocab_offset,
    int64_t k_out,
    const torch::Tensor& unique_token_ids,
    const torch::Tensor& unique_token_counts,
    const torch::Tensor& unique_token_ids_lens,
    const torch::Tensor& frequency_penalties,
    const torch::Tensor& presence_penalties,
    const torch::Tensor& repetition_penalties,
    const torch::Tensor& temperatures) {
  CHECK_EQ(local_logits.dim(), 2);
  CHECK_EQ(local_logits.scalar_type(), torch::kBFloat16);
  CHECK(local_logits.is_contiguous());
  CHECK_GE(k_out, 1);
  CHECK_LE(k_out, 256);
  const int64_t M = local_logits.size(0);
  const int64_t V_local = local_logits.size(1);
  auto out_packed = torch::empty({M, k_out, 2},
                                 torch::TensorOptions()
                                     .dtype(torch::kInt32)
                                     .device(local_logits.device()));
  if (M == 0) {
    return out_packed;
  }

  torch::Tensor uid = unique_token_ids.defined() ? unique_token_ids.contiguous()
                                                 : torch::Tensor();
  torch::Tensor ucnt = unique_token_counts.defined()
                           ? unique_token_counts.contiguous()
                           : torch::Tensor();
  torch::Tensor ulen = unique_token_ids_lens.defined()
                           ? unique_token_ids_lens.contiguous()
                           : torch::Tensor();
  torch::Tensor fpen = frequency_penalties.defined()
                           ? frequency_penalties.contiguous()
                           : torch::Tensor();
  torch::Tensor ppen = presence_penalties.defined()
                           ? presence_penalties.contiguous()
                           : torch::Tensor();
  torch::Tensor rpen = repetition_penalties.defined()
                           ? repetition_penalties.contiguous()
                           : torch::Tensor();
  torch::Tensor tvec =
      temperatures.defined() ? temperatures.contiguous() : torch::Tensor();

  const int64_t max_unique =
      (uid.defined() && uid.dim() == 2) ? uid.size(1) : 0;
  if (uid.defined()) {
    CHECK_GE(uid.size(0), M);
  }
  if (ucnt.defined()) {
    CHECK_GE(ucnt.size(0), M);
  }
  if (ulen.defined()) {
    CHECK_GE(ulen.size(0), M);
  }
  if (fpen.defined()) {
    CHECK_GE(fpen.size(0), M);
    CHECK(fpen.scalar_type() == torch::kBFloat16 ||
          fpen.scalar_type() == torch::kFloat32);
  }
  if (ppen.defined()) {
    CHECK_GE(ppen.size(0), M);
    CHECK(ppen.scalar_type() == torch::kBFloat16 ||
          ppen.scalar_type() == torch::kFloat32);
  }
  if (rpen.defined()) {
    CHECK_GE(rpen.size(0), M);
    CHECK(rpen.scalar_type() == torch::kBFloat16 ||
          rpen.scalar_type() == torch::kFloat32);
  }
  if (tvec.defined()) {
    CHECK_GE(tvec.size(0), M);
    CHECK(tvec.scalar_type() == torch::kBFloat16 ||
          tvec.scalar_type() == torch::kFloat32);
  }

  const auto stream = current_musa_stream(local_logits.device());
  if (deepseek_v41_local_penalty_topk_uses_radix256(M, V_local, k_out)) {
    local_penalty_topk_bf16_radix256_kernel<<<static_cast<uint32_t>(M),
                                              512,
                                              0,
                                              stream>>>(
        reinterpret_cast<const uint16_t*>(local_logits.data_ptr()),
        out_packed.data_ptr<int32_t>(),
        M,
        V_local,
        vocab_offset,
        static_cast<int32_t>(k_out),
        uid.defined() ? uid.data_ptr<int64_t>() : nullptr,
        ucnt.defined() ? ucnt.data_ptr<int32_t>() : nullptr,
        ulen.defined() ? ulen.data_ptr<int32_t>() : nullptr,
        max_unique,
        fpen.defined() ? fpen.data_ptr() : nullptr,
        fpen.defined() && fpen.scalar_type() == torch::kBFloat16,
        ppen.defined() ? ppen.data_ptr() : nullptr,
        ppen.defined() && ppen.scalar_type() == torch::kBFloat16,
        rpen.defined() ? rpen.data_ptr() : nullptr,
        rpen.defined() && rpen.scalar_type() == torch::kBFloat16,
        tvec.defined() ? tvec.data_ptr() : nullptr,
        tvec.defined() && tvec.scalar_type() == torch::kBFloat16);
    check_musa_kernel_launch("local_penalty_topk_bf16_radix256_kernel");
    return out_packed;
  }
  const int64_t chunk_len = (V_local + 7) / 8;
  if (V_local <= 16384 && V_local > k_out && k_out <= 64 && M <= 256 &&
      chunk_len <= 2048 && chunk_len >= k_out) {
    const int64_t need_elems = M * 8 * k_out * 2;
    torch::Tensor tmp_packed = torch::empty({need_elems},
                                            torch::TensorOptions()
                                                .dtype(torch::kInt32)
                                                .device(local_logits.device()));
    local_penalty_topk_chunk8_kernel<<<static_cast<uint32_t>(M * 8),
                                       256,
                                       0,
                                       stream>>>(
        reinterpret_cast<const uint16_t*>(local_logits.data_ptr()),
        tmp_packed.data_ptr<int32_t>(),
        M,
        V_local,
        chunk_len,
        vocab_offset,
        static_cast<int32_t>(k_out),
        uid.defined() ? uid.data_ptr<int64_t>() : nullptr,
        ucnt.defined() ? ucnt.data_ptr<int32_t>() : nullptr,
        ulen.defined() ? ulen.data_ptr<int32_t>() : nullptr,
        max_unique,
        fpen.defined() ? fpen.data_ptr() : nullptr,
        fpen.defined() && fpen.scalar_type() == torch::kBFloat16,
        ppen.defined() ? ppen.data_ptr() : nullptr,
        ppen.defined() && ppen.scalar_type() == torch::kBFloat16,
        rpen.defined() ? rpen.data_ptr() : nullptr,
        rpen.defined() && rpen.scalar_type() == torch::kBFloat16,
        tvec.defined() ? tvec.data_ptr() : nullptr,
        tvec.defined() && tvec.scalar_type() == torch::kBFloat16);
    int32_t Pm = 1;
    while (Pm < static_cast<int32_t>(8 * k_out)) Pm <<= 1;
    local_penalty_topk_merge8_kernel<<<static_cast<uint32_t>(M),
                                       256,
                                       0,
                                       stream>>>(tmp_packed.data_ptr<int32_t>(),
                                                 out_packed.data_ptr<int32_t>(),
                                                 M,
                                                 static_cast<int32_t>(k_out),
                                                 Pm);
    check_musa_kernel_launch("local_penalty_topk_chunk8");
    return out_packed;
  }
  if (V_local <= 16384 && V_local > k_out) {
    local_penalty_topk_bf16_smem16k_kernel<<<static_cast<uint32_t>(M),
                                             256,
                                             0,
                                             stream>>>(
        reinterpret_cast<const uint16_t*>(local_logits.data_ptr()),
        out_packed.data_ptr<int32_t>(),
        M,
        V_local,
        vocab_offset,
        static_cast<int32_t>(k_out),
        uid.defined() ? uid.data_ptr<int64_t>() : nullptr,
        ucnt.defined() ? ucnt.data_ptr<int32_t>() : nullptr,
        ulen.defined() ? ulen.data_ptr<int32_t>() : nullptr,
        max_unique,
        fpen.defined() ? fpen.data_ptr() : nullptr,
        fpen.defined() && fpen.scalar_type() == torch::kBFloat16,
        ppen.defined() ? ppen.data_ptr() : nullptr,
        ppen.defined() && ppen.scalar_type() == torch::kBFloat16,
        rpen.defined() ? rpen.data_ptr() : nullptr,
        rpen.defined() && rpen.scalar_type() == torch::kBFloat16,
        tvec.defined() ? tvec.data_ptr() : nullptr,
        tvec.defined() && tvec.scalar_type() == torch::kBFloat16);
    CHECK_EQ(musaGetLastError(), musaSuccess)
        << "local_penalty_topk_bf16_smem16k_kernel";
    return out_packed;
  }
  torch::Tensor work_logits = local_logits.clone();
  local_penalty_topk_bf16_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
      reinterpret_cast<uint16_t*>(work_logits.data_ptr()),
      out_packed.data_ptr<int32_t>(),
      M,
      V_local,
      vocab_offset,
      static_cast<int32_t>(k_out),
      uid.defined() ? uid.data_ptr<int64_t>() : nullptr,
      ucnt.defined() ? ucnt.data_ptr<int32_t>() : nullptr,
      ulen.defined() ? ulen.data_ptr<int32_t>() : nullptr,
      max_unique,
      fpen.defined() ? fpen.data_ptr() : nullptr,
      fpen.defined() && fpen.scalar_type() == torch::kBFloat16,
      ppen.defined() ? ppen.data_ptr() : nullptr,
      ppen.defined() && ppen.scalar_type() == torch::kBFloat16,
      rpen.defined() ? rpen.data_ptr() : nullptr,
      rpen.defined() && rpen.scalar_type() == torch::kBFloat16,
      tvec.defined() ? tvec.data_ptr() : nullptr,
      tvec.defined() && tvec.scalar_type() == torch::kBFloat16);
  check_musa_kernel_launch("deepseek_v41_local_penalty_topk_bf16");
  return out_packed;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_merge_topk_topp_sample(const torch::Tensor& gathered,
                                    const torch::Tensor& top_k,
                                    const torch::Tensor& top_p,
                                    const torch::Tensor& do_sample,
                                    const torch::Tensor& uniform_rand,
                                    uint64_t rng_seed) {
  CHECK_EQ(gathered.dim(), 4);
  CHECK_EQ(gathered.size(3), 2);
  CHECK_EQ(gathered.scalar_type(), torch::kInt32);
  const int64_t world = gathered.size(0);
  const int64_t M = gathered.size(1);
  const int64_t k_in = gathered.size(2);
  CHECK_GE(k_in, 1);
  CHECK_LE(k_in, 256);
  CHECK_LE(world * k_in, 2048);

  const auto dev = gathered.device();
  auto next_tokens = torch::empty(
      {M}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
  auto sparse_ids = torch::empty(
      {M, k_in}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
  auto sparse_probs = torch::empty(
      {M, k_in}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
  if (M == 0) {
    return {next_tokens, sparse_ids, sparse_probs};
  }

  const torch::Tensor g = gathered.contiguous();
  const torch::Tensor tk =
      top_k.defined() ? top_k.contiguous() : torch::Tensor();
  const torch::Tensor tp =
      top_p.defined() ? top_p.contiguous() : torch::Tensor();
  const torch::Tensor ds =
      do_sample.defined() ? do_sample.contiguous() : torch::Tensor();
  const torch::Tensor ur =
      uniform_rand.defined() ? uniform_rand.contiguous() : torch::Tensor();
  if (tk.defined()) {
    CHECK_GE(tk.size(0), M);
  }
  if (tp.defined()) {
    CHECK_GE(tp.size(0), M);
    CHECK(tp.scalar_type() == torch::kBFloat16 ||
          tp.scalar_type() == torch::kFloat32);
  }
  if (ds.defined()) {
    CHECK_GE(ds.size(0), M);
  }
  if (ur.defined()) {
    CHECK_GE(ur.size(0), M);
  }

  int32_t P = 1;
  while (P < static_cast<int32_t>(world * k_in)) P <<= 1;
  CHECK_LE(P, 2048);

  const auto stream = current_musa_stream(dev);
  merge_topk_topp_sample_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
      g.data_ptr<int32_t>(),
      world,
      M,
      static_cast<int32_t>(k_in),
      P,
      tk.defined() ? tk.data_ptr<int64_t>() : nullptr,
      tp.defined() ? tp.data_ptr() : nullptr,
      tp.defined() && tp.scalar_type() == torch::kBFloat16,
      ds.defined() ? ds.data_ptr<bool>() : nullptr,
      ur.defined() ? ur.data_ptr<float>() : nullptr,
      rng_seed,
      next_tokens.data_ptr<int64_t>(),
      sparse_ids.data_ptr<int32_t>(),
      sparse_probs.data_ptr<float>());
  check_musa_kernel_launch("deepseek_v41_merge_topk_topp_sample");
  return {next_tokens, sparse_ids, sparse_probs};
}

torch::Tensor deepseek_v41_sparse_rejection_verify(
    const torch::Tensor& draft_token_ids,
    const torch::Tensor& sparse_ids,
    const torch::Tensor& sparse_probs,
    const torch::Tensor& bonus_token_ids,
    const torch::Tensor& do_sample,
    const torch::Tensor& u_acc,
    const torch::Tensor& u_rec,
    const torch::Tensor& draft_sparse_ids,
    const torch::Tensor& draft_sparse_probs) {
  CHECK_EQ(draft_token_ids.dim(), 2);
  CHECK_EQ(sparse_ids.dim(), 3);
  CHECK_EQ(sparse_probs.dim(), 3);
  const int64_t B = draft_token_ids.size(0);
  const int64_t n_spec = draft_token_ids.size(1);
  const int64_t num_val = sparse_ids.size(1);
  const int64_t K = sparse_ids.size(2);
  CHECK_LE(K, 256);
  CHECK_EQ(sparse_ids.size(0), B);
  CHECK_EQ(num_val, n_spec + 1);
  CHECK_EQ(sparse_probs.sizes(), sparse_ids.sizes());

  const auto dev = sparse_ids.device();
  auto out_tokens = torch::empty(
      {B, num_val}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
  if (B == 0) return out_tokens;

  const torch::Tensor d = draft_token_ids.to(dev, torch::kInt64).contiguous();
  const torch::Tensor sids = sparse_ids.contiguous();
  const torch::Tensor sprobs = sparse_probs.contiguous();
  const torch::Tensor bonus =
      bonus_token_ids.to(dev, torch::kInt64).reshape({B}).contiguous();
  const torch::Tensor ds = do_sample.defined()
                               ? do_sample.to(dev, torch::kBool).contiguous()
                               : torch::Tensor();
  const torch::Tensor ua = u_acc.to(dev, torch::kFloat32).contiguous();
  const torch::Tensor ur = u_rec.to(dev, torch::kFloat32).contiguous();

  torch::Tensor dsids;
  torch::Tensor dsprobs;
  int64_t K_d = 0;
  if (draft_sparse_ids.defined() && draft_sparse_probs.defined()) {
    CHECK_EQ(draft_sparse_ids.dim(), 3);
    CHECK_EQ(draft_sparse_probs.dim(), 3);
    CHECK_EQ(draft_sparse_ids.size(0), B);
    CHECK_EQ(draft_sparse_ids.size(1), n_spec);
    CHECK_EQ(draft_sparse_probs.sizes(), draft_sparse_ids.sizes());
    K_d = draft_sparse_ids.size(2);
    dsids = draft_sparse_ids.to(dev, torch::kInt32).contiguous();
    dsprobs = draft_sparse_probs.to(dev, torch::kFloat32).contiguous();
  }

  const auto stream = current_musa_stream(dev);
  sparse_rejection_verify_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
      d.data_ptr<int64_t>(),
      sids.data_ptr<int32_t>(),
      sprobs.data_ptr<float>(),
      bonus.data_ptr<int64_t>(),
      ds.defined() ? ds.data_ptr<bool>() : nullptr,
      ua.data_ptr<float>(),
      ur.data_ptr<float>(),
      dsids.defined() ? dsids.data_ptr<int32_t>() : nullptr,
      dsprobs.defined() ? dsprobs.data_ptr<float>() : nullptr,
      out_tokens.data_ptr<int64_t>(),
      B,
      n_spec,
      num_val,
      K,
      K_d);
  check_musa_kernel_launch("deepseek_v41_sparse_rejection_verify");
  return out_tokens;
}

torch::Tensor deepseek_v41_sparse_tree_2b_rejection_verify(
    const torch::Tensor& draft_token_ids,
    const torch::Tensor& sparse_ids,
    const torch::Tensor& sparse_probs,
    const torch::Tensor& positions,
    const torch::Tensor& do_sample,
    const torch::Tensor& u_acc,
    const torch::Tensor& u_rec,
    torch::Tensor& branch_b_win_out,
    torch::Tensor& embeddings_inout,
    int32_t is_tree_2l_override,
    uint64_t rng_seed) {
  CHECK_EQ(draft_token_ids.dim(), 2);
  CHECK_EQ(sparse_ids.dim(), 3);
  CHECK_EQ(sparse_probs.dim(), 3);
  const int64_t B = draft_token_ids.size(0);
  const int32_t K = static_cast<int32_t>(draft_token_ids.size(1));
  const int32_t Q = static_cast<int32_t>(sparse_ids.size(1));
  const int32_t K_s = static_cast<int32_t>(sparse_ids.size(2));
  CHECK(Q == K + 1 && (Q == 6 || Q == 8 || Q == 10 || Q == 12 || Q == 16));
  CHECK_LE(K_s, 256);
  CHECK_EQ(sparse_ids.size(0), B);
  CHECK_EQ(sparse_probs.sizes(), sparse_ids.sizes());
  CHECK_EQ(branch_b_win_out.numel(), B);

  const auto dev = sparse_ids.device();
  auto out_tokens = torch::empty(
      {B, Q}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
  if (B == 0) return out_tokens;

  const torch::Tensor d = draft_token_ids.to(dev, torch::kInt64).contiguous();
  const torch::Tensor sids = sparse_ids.contiguous();
  const torch::Tensor sprobs = sparse_probs.contiguous();
  CHECK(positions.dim() == 1 || positions.dim() == 2);
  CHECK_EQ(positions.size(-1), B * Q);
  const torch::Tensor pos_c =
      (positions.dim() == 2 ? positions.select(0, 0) : positions)
          .to(dev)
          .contiguous();
  const torch::Tensor ds = do_sample.defined()
                               ? do_sample.to(dev, torch::kBool).contiguous()
                               : torch::Tensor();
  const bool use_ext_u = u_acc.defined() && u_rec.defined() &&
                         u_acc.numel() > 0 && u_rec.numel() > 0;
  torch::Tensor ua, ur;
  if (use_ext_u) {
    ua = u_acc.to(dev, torch::kFloat32).contiguous();
    ur = u_rec.to(dev, torch::kFloat32).contiguous();
    CHECK_EQ(ua.size(0), B);
    CHECK_GE(ua.size(1), Q);
    CHECK_EQ(ur.size(0), B);
    CHECK_GE(ur.size(1), Q);
  }
  CHECK(branch_b_win_out.is_contiguous());
  CHECK_EQ(branch_b_win_out.scalar_type(), torch::kInt64);

  uint8_t* emb_ptr = nullptr;
  int64_t emb_row_bytes = 0;
  if (embeddings_inout.defined() && embeddings_inout.numel() > 0 &&
      embeddings_inout.is_contiguous() && embeddings_inout.size(0) == B &&
      embeddings_inout.size(1) == Q) {
    emb_ptr = static_cast<uint8_t*>(embeddings_inout.data_ptr());
    emb_row_bytes = (embeddings_inout.numel() / (B * Q)) *
                    static_cast<int64_t>(embeddings_inout.element_size());
  }

  const int32_t is_tree_2l = (is_tree_2l_override > 0) ? 1 : 0;
  const auto stream = current_musa_stream(dev);
  if (pos_c.scalar_type() == torch::kInt64) {
    sparse_tree_2b_rejection_verify_kernel<int64_t>
        <<<static_cast<uint32_t>(B), 256, 0, stream>>>(
            d.data_ptr<int64_t>(),
            sids.data_ptr<int32_t>(),
            sprobs.data_ptr<float>(),
            pos_c.data_ptr<int64_t>(),
            ds.defined() ? ds.data_ptr<bool>() : nullptr,
            use_ext_u ? ua.data_ptr<float>() : nullptr,
            use_ext_u ? ur.data_ptr<float>() : nullptr,
            out_tokens.data_ptr<int64_t>(),
            branch_b_win_out.data_ptr<int64_t>(),
            emb_ptr,
            emb_row_bytes,
            K,
            Q,
            K_s,
            is_tree_2l,
            rng_seed);
  } else {
    sparse_tree_2b_rejection_verify_kernel<int32_t>
        <<<static_cast<uint32_t>(B), 256, 0, stream>>>(
            d.data_ptr<int64_t>(),
            sids.data_ptr<int32_t>(),
            sprobs.data_ptr<float>(),
            pos_c.data_ptr<int32_t>(),
            ds.defined() ? ds.data_ptr<bool>() : nullptr,
            use_ext_u ? ua.data_ptr<float>() : nullptr,
            use_ext_u ? ur.data_ptr<float>() : nullptr,
            out_tokens.data_ptr<int64_t>(),
            branch_b_win_out.data_ptr<int64_t>(),
            emb_ptr,
            emb_row_bytes,
            K,
            Q,
            K_s,
            is_tree_2l,
            rng_seed);
  }
  check_musa_kernel_launch("deepseek_v41_sparse_tree_2b_rejection_verify");
  return out_tokens;
}

namespace {

__global__ void apply_tree_2b_emb_copy_kernel(
    uint8_t* __restrict__ embeddings,
    const int64_t* __restrict__ branch_b_win,
    int64_t emb_row_bytes,
    int32_t Q) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t bwin = static_cast<int32_t>(branch_b_win[r]);
  if (bwin < 2 || emb_row_bytes <= 0) {
    return;
  }
  const int64_t src_b = static_cast<int64_t>(Q - 2);
  uint8_t* base = embeddings + r * Q * emb_row_bytes;
  auto copy_row = [&](int64_t src_slot, int64_t dst_slot) {
    if (src_slot < 0 || src_slot >= Q || dst_slot < 0 || dst_slot >= Q) {
      return;
    }
    const uint8_t* src = base + src_slot * emb_row_bytes;
    uint8_t* dst = base + dst_slot * emb_row_bytes;
    if ((emb_row_bytes & 15) == 0 &&
        ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) &
         15u) == 0u) {
      const int64_t vecs = emb_row_bytes >> 4;
      const uint4* sv = reinterpret_cast<const uint4*>(src);
      uint4* dv = reinterpret_cast<uint4*>(dst);
      for (int64_t v = tid; v < vecs; v += blockDim.x) {
        dv[v] = sv[v];
      }
    } else {
      for (int64_t b = tid; b < emb_row_bytes; b += blockDim.x) {
        dst[b] = src[b];
      }
    }
  };
  if (bwin >= 256) {
    const int64_t w_src = static_cast<int64_t>(bwin >> 8) * 2;
    const int32_t w_low = bwin & 0xFF;
    if (w_low >= 2) {
      if (w_low < 10) {
        copy_row(w_src, 1);
        if (w_low >= 3) {
          copy_row(w_src + 1, 2);
        }
      } else {
        copy_row(w_src, 2);
        if (w_low >= 14) {
          copy_row(w_src + 1, 3);
        }
      }
    }
  } else if (bwin == 23) {
    copy_row(src_b + 1, 2);
  } else if (bwin < 10) {
    copy_row(src_b, 1);
    if (bwin >= 3) {
      copy_row(src_b + 1, 2);
    }
  } else {
    copy_row(src_b, 2);
    if (bwin >= 14) {
      copy_row(src_b + 1, 3);
    }
  }
}

__device__ __forceinline__ float sample_verify_read_f32(const void* ptr,
                                                        int64_t len,
                                                        int64_t b,
                                                        bool is_bf16,
                                                        float def_val) {
  if (ptr == nullptr || len <= 0) {
    return def_val;
  }
  const int64_t i = (b < len) ? b : 0;
  if (is_bf16) {
    const uint32_t bits =
        static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(ptr)[i]) << 16;
    return __uint_as_float(bits);
  }
  return reinterpret_cast<const float*>(ptr)[i];
}

__global__ void sample_verify_pack_params_kernel(
    const int64_t* __restrict__ top_k_b,
    int64_t top_k_len,
    const void* __restrict__ top_p_b,
    int64_t top_p_len,
    bool top_p_bf16,
    const void* __restrict__ temps_b,
    int64_t temps_len,
    bool temps_bf16,
    const bool* __restrict__ ds_b,
    int64_t ds_len,
    const void* __restrict__ freq_b,
    int64_t freq_len,
    bool freq_bf16,
    const void* __restrict__ pres_b,
    int64_t pres_len,
    bool pres_bf16,
    const void* __restrict__ rep_b,
    int64_t rep_len,
    bool rep_bf16,
    const int32_t* __restrict__ slot_b,
    int64_t slot_len,
    int64_t B,
    int64_t Q,
    int64_t k_pad,
    int64_t pen_max_slots,
    uint32_t seed_lo,
    uint32_t seed_hi,
    uint32_t step_lo,
    uint32_t step_hi,
    int32_t is_tree_2l,
    int64_t* __restrict__ out_top_k,
    float* __restrict__ out_top_p,
    float* __restrict__ out_temps,
    int32_t* __restrict__ out_rng_meta,
    bool* __restrict__ out_ds_m,
    bool* __restrict__ out_ds_b,
    float* __restrict__ out_freq_b,
    float* __restrict__ out_pres_b,
    float* __restrict__ out_rep_b,
    int32_t* __restrict__ out_slot_b) {
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t M = B * Q;
  for (int64_t b = static_cast<int64_t>(tid); b < B; b += blockDim.x) {
    const bool dsv =
        (ds_b != nullptr && ds_len > 0) ? ds_b[(b < ds_len) ? b : 0] : true;
    out_ds_b[b] = dsv;
    out_freq_b[b] =
        sample_verify_read_f32(freq_b, freq_len, b, freq_bf16, 0.0f);
    out_pres_b[b] =
        sample_verify_read_f32(pres_b, pres_len, b, pres_bf16, 0.0f);
    out_rep_b[b] = sample_verify_read_f32(rep_b, rep_len, b, rep_bf16, 1.0f);
    int32_t sl = (slot_b != nullptr && slot_len >= B) ? slot_b[b] : int32_t{-1};
    if (sl < 0 || static_cast<int64_t>(sl) >= pen_max_slots) {
      sl = -1;
    }
    out_slot_b[b] = sl;
  }
  for (int64_t m = static_cast<int64_t>(tid); m < M; m += blockDim.x) {
    const int64_t b = m / Q;
    const int64_t tkv = (top_k_b != nullptr && top_k_len > 0)
                            ? top_k_b[(b < top_k_len) ? b : 0]
                            : k_pad;
    out_top_k[m] = tkv;
    out_top_p[m] =
        sample_verify_read_f32(top_p_b, top_p_len, b, top_p_bf16, 1.0f);
    out_temps[m] =
        sample_verify_read_f32(temps_b, temps_len, b, temps_bf16, 1.0f);
    out_ds_m[m] =
        (ds_b != nullptr && ds_len > 0) ? ds_b[(b < ds_len) ? b : 0] : true;
  }
  if (tid == 0) {
    out_rng_meta[0] = static_cast<int32_t>(seed_lo);
    out_rng_meta[1] = static_cast<int32_t>(seed_hi);
    out_rng_meta[2] = static_cast<int32_t>(step_lo);
    out_rng_meta[3] = static_cast<int32_t>(step_hi);
    out_rng_meta[4] = is_tree_2l;
    out_rng_meta[5] = 0;
    out_rng_meta[6] = 0;
    out_rng_meta[7] = 0;
  }
}

}  // namespace

void deepseek_v41_local_topk_temp_bf16_out(torch::Tensor& local_logits,
                                           int64_t vocab_offset,
                                           int64_t k_out,
                                           const torch::Tensor& temperatures,
                                           torch::Tensor& packed_out) {
  CHECK_EQ(local_logits.dim(), 2);
  CHECK_EQ(local_logits.scalar_type(), torch::kBFloat16);
  CHECK(local_logits.is_contiguous());
  CHECK(packed_out.is_contiguous());
  CHECK_EQ(packed_out.scalar_type(), torch::kInt32);
  const int64_t M = local_logits.size(0);
  const int64_t V_local = local_logits.size(1);
  CHECK_GE(k_out, 1);
  CHECK_LE(k_out, 256);
  CHECK_GE(packed_out.numel(), M * k_out * 2);
  if (M == 0) {
    return;
  }
  const auto dev = local_logits.device();
  torch::DeviceGuard guard(dev);
  const bool has_temps = temperatures.defined() && temperatures.numel() >= M;
  const bool temp_bf16 =
      has_temps && (temperatures.scalar_type() == torch::kBFloat16);
  local_penalty_topk_bf16_kernel<<<static_cast<uint32_t>(M),
                                   256,
                                   0,
                                   current_musa_stream(dev)>>>(
      reinterpret_cast<uint16_t*>(local_logits.data_ptr<c10::BFloat16>()),
      packed_out.data_ptr<int32_t>(),
      M,
      V_local,
      vocab_offset,
      static_cast<int32_t>(k_out),
      nullptr,
      nullptr,
      nullptr,
      0,
      nullptr,
      false,
      nullptr,
      false,
      nullptr,
      false,
      has_temps ? temperatures.data_ptr() : nullptr,
      temp_bf16);
  check_musa_kernel_launch("deepseek_v41_local_topk_temp_bf16_out");
}

void deepseek_v41_penalty_table_init_slots(
    torch::Tensor& penalty_table,
    const torch::Tensor& slot_ids,
    const torch::Tensor& init_mask,
    const torch::Tensor& unique_token_ids,
    const torch::Tensor& unique_token_counts,
    const torch::Tensor& unique_token_ids_lens,
    int64_t B,
    int64_t vocab_offset) {
  if (B <= 0) {
    return;
  }
  CHECK(penalty_table.defined() && penalty_table.dim() == 2 &&
        penalty_table.scalar_type() == torch::kInt16 &&
        penalty_table.is_contiguous());
  CHECK(slot_ids.defined() && slot_ids.scalar_type() == torch::kInt32 &&
        slot_ids.numel() >= B && slot_ids.is_contiguous());
  CHECK(init_mask.defined() && init_mask.scalar_type() == torch::kUInt8 &&
        init_mask.numel() >= B && init_mask.is_contiguous());
  const int64_t max_slots = penalty_table.size(0);
  const int64_t V_local = penalty_table.size(1);
  const int64_t max_unique =
      (unique_token_ids.defined() && unique_token_ids.dim() == 2 &&
       unique_token_ids.size(0) >= B)
          ? unique_token_ids.size(1)
          : int64_t{0};
  const int64_t* u_ids_ptr =
      (max_unique > 0) ? unique_token_ids.data_ptr<int64_t>() : nullptr;
  const int32_t* u_cnts_ptr =
      (max_unique > 0 && unique_token_counts.defined() &&
       unique_token_counts.dim() == 2 && unique_token_counts.size(0) >= B &&
       unique_token_counts.size(1) >= max_unique)
          ? unique_token_counts.data_ptr<int32_t>()
          : nullptr;
  const int32_t* u_lens_ptr =
      (max_unique > 0 && unique_token_ids_lens.defined() &&
       unique_token_ids_lens.numel() >= B)
          ? unique_token_ids_lens.data_ptr<int32_t>()
          : nullptr;
  const auto dev = penalty_table.device();
  torch::DeviceGuard guard(dev);
  penalty_table_init_slots_kernel<<<static_cast<uint32_t>(B),
                                    256,
                                    0,
                                    current_musa_stream(dev)>>>(
      reinterpret_cast<uint16_t*>(penalty_table.data_ptr<int16_t>()),
      slot_ids.data_ptr<int32_t>(),
      init_mask.data_ptr<uint8_t>(),
      u_ids_ptr,
      u_cnts_ptr,
      u_lens_ptr,
      B,
      max_slots,
      V_local,
      max_unique,
      vocab_offset);
  check_musa_kernel_launch("deepseek_v41_penalty_table_init_slots");
}

void deepseek_v41_local_penalty_topk_table_bf16_out(
    torch::Tensor& local_logits,
    int64_t vocab_offset,
    int64_t k_out,
    const torch::Tensor& penalty_table,
    const torch::Tensor& slot_ids_b,
    const torch::Tensor& freq_pen_b,
    const torch::Tensor& pres_pen_b,
    const torch::Tensor& rep_pen_b,
    const torch::Tensor& temperatures,
    int64_t B,
    int64_t Q,
    torch::Tensor& packed_out) {
  CHECK_EQ(local_logits.dim(), 2);
  CHECK_EQ(local_logits.scalar_type(), torch::kBFloat16);
  CHECK(local_logits.is_contiguous());
  CHECK_GE(k_out, 1);
  CHECK_LE(k_out, 256);
  CHECK(B >= 0 && Q >= 1);
  const int64_t M = local_logits.size(0);
  const int64_t V_local = local_logits.size(1);
  CHECK_EQ(M, B * Q);
  CHECK(packed_out.defined() && packed_out.scalar_type() == torch::kInt32 &&
        packed_out.is_contiguous() && packed_out.numel() >= M * k_out * 2);
  CHECK(penalty_table.defined() && penalty_table.dim() == 2 &&
        penalty_table.scalar_type() == torch::kInt16 &&
        penalty_table.is_contiguous() && penalty_table.size(1) == V_local);
  if (M == 0) {
    return;
  }
  const auto dev = local_logits.device();
  torch::DeviceGuard guard(dev);
  const bool has_slots = slot_ids_b.defined() && slot_ids_b.numel() >= B &&
                         slot_ids_b.scalar_type() == torch::kInt32 &&
                         slot_ids_b.is_contiguous();
  const bool has_fp = freq_pen_b.defined() && freq_pen_b.numel() >= B &&
                      freq_pen_b.scalar_type() == torch::kFloat32 &&
                      freq_pen_b.is_contiguous();
  const bool has_pp = pres_pen_b.defined() && pres_pen_b.numel() >= B &&
                      pres_pen_b.scalar_type() == torch::kFloat32 &&
                      pres_pen_b.is_contiguous();
  const bool has_rp = rep_pen_b.defined() && rep_pen_b.numel() >= B &&
                      rep_pen_b.scalar_type() == torch::kFloat32 &&
                      rep_pen_b.is_contiguous();
  const bool has_temps = temperatures.defined() && temperatures.numel() >= M;
  const bool temp_bf16 =
      has_temps && (temperatures.scalar_type() == torch::kBFloat16);
  if (V_local > k_out && (V_local & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(local_logits.data_ptr()) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(penalty_table.data_ptr()) & 15) == 0)) {
    local_penalty_topk_table_bf16_fast_kernel<<<static_cast<uint32_t>(M),
                                                256,
                                                0,
                                                current_musa_stream(dev)>>>(
        reinterpret_cast<uint16_t*>(local_logits.data_ptr<c10::BFloat16>()),
        packed_out.data_ptr<int32_t>(),
        B,
        Q,
        V_local,
        vocab_offset,
        static_cast<int32_t>(k_out),
        reinterpret_cast<const uint16_t*>(
            penalty_table.const_data_ptr<int16_t>()),
        penalty_table.size(0),
        has_slots ? slot_ids_b.const_data_ptr<int32_t>() : nullptr,
        has_fp ? freq_pen_b.const_data_ptr<float>() : nullptr,
        has_pp ? pres_pen_b.const_data_ptr<float>() : nullptr,
        has_rp ? rep_pen_b.const_data_ptr<float>() : nullptr,
        has_temps ? temperatures.data_ptr() : nullptr,
        temp_bf16);
    check_musa_kernel_launch("local_penalty_topk_table_bf16_fast");
    return;
  }
  local_penalty_topk_table_bf16_kernel<<<static_cast<uint32_t>(M),
                                         256,
                                         0,
                                         current_musa_stream(dev)>>>(
      reinterpret_cast<uint16_t*>(local_logits.data_ptr<c10::BFloat16>()),
      packed_out.data_ptr<int32_t>(),
      B,
      Q,
      V_local,
      vocab_offset,
      static_cast<int32_t>(k_out),
      reinterpret_cast<const uint16_t*>(
          penalty_table.const_data_ptr<int16_t>()),
      penalty_table.size(0),
      has_slots ? slot_ids_b.const_data_ptr<int32_t>() : nullptr,
      has_fp ? freq_pen_b.const_data_ptr<float>() : nullptr,
      has_pp ? pres_pen_b.const_data_ptr<float>() : nullptr,
      has_rp ? rep_pen_b.const_data_ptr<float>() : nullptr,
      has_temps ? temperatures.data_ptr() : nullptr,
      temp_bf16);
  check_musa_kernel_launch("deepseek_v41_local_penalty_topk_table_bf16_out");
}

void deepseek_v41_penalty_table_update_accepted(
    torch::Tensor& penalty_table,
    const torch::Tensor& slot_ids_b,
    const torch::Tensor& next_tokens_2d,
    int64_t B,
    int64_t Q,
    int64_t vocab_offset) {
  if (B <= 0 || Q <= 0) {
    return;
  }
  CHECK(penalty_table.defined() && penalty_table.dim() == 2 &&
        penalty_table.scalar_type() == torch::kInt16 &&
        penalty_table.is_contiguous());
  CHECK(slot_ids_b.defined() && slot_ids_b.scalar_type() == torch::kInt32 &&
        slot_ids_b.numel() >= B && slot_ids_b.is_contiguous());
  CHECK(next_tokens_2d.defined() &&
        next_tokens_2d.scalar_type() == torch::kInt64 &&
        next_tokens_2d.numel() >= B * Q && next_tokens_2d.is_contiguous());
  const auto dev = penalty_table.device();
  torch::DeviceGuard guard(dev);
  penalty_table_update_accepted_kernel<<<static_cast<uint32_t>(B),
                                         32,
                                         0,
                                         current_musa_stream(dev)>>>(
      reinterpret_cast<uint16_t*>(penalty_table.data_ptr<int16_t>()),
      slot_ids_b.const_data_ptr<int32_t>(),
      next_tokens_2d.const_data_ptr<int64_t>(),
      B,
      Q,
      penalty_table.size(0),
      penalty_table.size(1),
      vocab_offset);
  check_musa_kernel_launch("deepseek_v41_penalty_table_update_accepted");
}

void deepseek_v41_merge_topk_topp_sample_philox_out(
    const torch::Tensor& gathered,
    const torch::Tensor& top_k,
    const torch::Tensor& top_p,
    const torch::Tensor& do_sample,
    const torch::Tensor& rng_meta,
    torch::Tensor& out_next_tokens,
    torch::Tensor& out_sparse_ids,
    torch::Tensor& out_sparse_probs) {
  CHECK_EQ(gathered.dim(), 4);
  CHECK_EQ(gathered.scalar_type(), torch::kInt32);
  CHECK(gathered.is_contiguous());
  CHECK(rng_meta.defined() && rng_meta.numel() >= 5 &&
        rng_meta.is_contiguous());
  const int64_t world = gathered.size(0);
  const int64_t M = gathered.size(1);
  const int32_t k_in = static_cast<int32_t>(gathered.size(2));
  CHECK_EQ(gathered.size(3), 2);
  const int32_t N = static_cast<int32_t>(world) * k_in;
  CHECK_LE(N, 2048);
  CHECK_LE(k_in, 256);
  if (M == 0) {
    return;
  }
  int32_t P = 1;
  while (P < N) {
    P <<= 1;
  }
  const auto dev = gathered.device();
  torch::DeviceGuard guard(dev);
  const bool has_top_k = top_k.defined() && top_k.numel() >= M;
  const bool has_top_p = top_p.defined() && top_p.numel() >= M;
  const bool top_p_bf16 =
      has_top_p && (top_p.scalar_type() == torch::kBFloat16);
  const bool has_ds = do_sample.defined() && do_sample.numel() >= M;
  merge_topk_topp_sample_kernel<<<static_cast<uint32_t>(M),
                                  256,
                                  0,
                                  current_musa_stream(dev)>>>(
      gathered.data_ptr<int32_t>(),
      world,
      M,
      k_in,
      P,
      has_top_k ? top_k.data_ptr<int64_t>() : nullptr,
      has_top_p ? top_p.data_ptr() : nullptr,
      top_p_bf16,
      has_ds ? do_sample.data_ptr<bool>() : nullptr,
      nullptr,
      0ULL,
      out_next_tokens.data_ptr<int64_t>(),
      out_sparse_ids.data_ptr<int32_t>(),
      out_sparse_probs.data_ptr<float>(),
      reinterpret_cast<const uint32_t*>(rng_meta.data_ptr<int32_t>()));
  check_musa_kernel_launch("deepseek_v41_merge_topk_topp_sample_philox_out");
}

void deepseek_v41_sparse_tree_2b_rejection_verify_philox_out(
    const torch::Tensor& draft_token_ids,
    const torch::Tensor& sparse_ids,
    const torch::Tensor& sparse_probs,
    const torch::Tensor& positions,
    const torch::Tensor& do_sample,
    const torch::Tensor& rng_meta,
    torch::Tensor& out_next_tokens,
    torch::Tensor& out_branch_b_win) {
  CHECK_EQ(draft_token_ids.dim(), 2);
  CHECK_EQ(sparse_ids.dim(), 3);
  CHECK_EQ(sparse_probs.dim(), 3);
  CHECK(draft_token_ids.is_contiguous());
  CHECK(sparse_ids.is_contiguous());
  CHECK(sparse_probs.is_contiguous());
  CHECK(positions.is_contiguous());
  CHECK(rng_meta.defined() && rng_meta.numel() >= 5 &&
        rng_meta.is_contiguous());
  const int64_t B = draft_token_ids.size(0);
  const int32_t K = static_cast<int32_t>(draft_token_ids.size(1));
  const int32_t Q = static_cast<int32_t>(sparse_ids.size(1));
  const int32_t K_s = static_cast<int32_t>(sparse_ids.size(2));
  CHECK_EQ(Q, K + 1);
  CHECK_LE(Q, 12);
  CHECK_EQ(sparse_ids.size(0), B);
  CHECK_EQ(sparse_probs.sizes(), sparse_ids.sizes());
  if (B == 0) {
    return;
  }
  CHECK(positions.dim() == 1 || positions.dim() == 2);
  CHECK_EQ(positions.size(-1), B * Q);
  const torch::Tensor pos_c =
      (positions.dim() == 2 ? positions.select(0, 0) : positions).contiguous();
  const auto dev = sparse_ids.device();
  torch::DeviceGuard guard(dev);
  const bool has_ds = do_sample.defined() && do_sample.numel() >= B;
  const auto stream = current_musa_stream(dev);
  const uint32_t* rng_ptr =
      reinterpret_cast<const uint32_t*>(rng_meta.data_ptr<int32_t>());
  if (pos_c.scalar_type() == torch::kInt64) {
    sparse_tree_2b_rejection_verify_kernel<int64_t>
        <<<static_cast<uint32_t>(B), 256, 0, stream>>>(
            draft_token_ids.data_ptr<int64_t>(),
            sparse_ids.data_ptr<int32_t>(),
            sparse_probs.data_ptr<float>(),
            pos_c.data_ptr<int64_t>(),
            has_ds ? do_sample.data_ptr<bool>() : nullptr,
            nullptr,
            nullptr,
            out_next_tokens.data_ptr<int64_t>(),
            out_branch_b_win.data_ptr<int64_t>(),
            nullptr,
            0,
            K,
            Q,
            K_s,
            0,
            0ULL,
            rng_ptr);
  } else {
    sparse_tree_2b_rejection_verify_kernel<int32_t>
        <<<static_cast<uint32_t>(B), 256, 0, stream>>>(
            draft_token_ids.data_ptr<int64_t>(),
            sparse_ids.data_ptr<int32_t>(),
            sparse_probs.data_ptr<float>(),
            pos_c.data_ptr<int32_t>(),
            has_ds ? do_sample.data_ptr<bool>() : nullptr,
            nullptr,
            nullptr,
            out_next_tokens.data_ptr<int64_t>(),
            out_branch_b_win.data_ptr<int64_t>(),
            nullptr,
            0,
            K,
            Q,
            K_s,
            0,
            0ULL,
            rng_ptr);
  }
  check_musa_kernel_launch(
      "deepseek_v41_sparse_tree_2b_rejection_verify_philox_out");
}

void deepseek_v41_apply_tree_2b_emb_copy(torch::Tensor& embeddings_inout,
                                         const torch::Tensor& branch_b_win,
                                         int32_t Q) {
  if (!embeddings_inout.defined() || !branch_b_win.defined() || Q <= 2) {
    return;
  }
  CHECK_EQ(embeddings_inout.dim(), 3);
  const int64_t B = embeddings_inout.size(0);
  if (B == 0) {
    return;
  }
  CHECK_EQ(embeddings_inout.size(1), Q);
  CHECK(embeddings_inout.is_contiguous());
  torch::Tensor bw =
      branch_b_win.is_contiguous() ? branch_b_win : branch_b_win.contiguous();
  const int64_t emb_row_bytes =
      embeddings_inout.size(2) *
      static_cast<int64_t>(embeddings_inout.element_size());
  const auto dev = embeddings_inout.device();
  torch::DeviceGuard guard(dev);
  apply_tree_2b_emb_copy_kernel<<<static_cast<uint32_t>(B),
                                  256,
                                  0,
                                  current_musa_stream(dev)>>>(
      static_cast<uint8_t*>(embeddings_inout.data_ptr()),
      bw.data_ptr<int64_t>(),
      emb_row_bytes,
      Q);
  check_musa_kernel_launch("deepseek_v41_apply_tree_2b_emb_copy");
}

void deepseek_v41_sample_verify_pack_params(const torch::Tensor& top_k_b,
                                            const torch::Tensor& top_p_b,
                                            const torch::Tensor& temps_b,
                                            const torch::Tensor& do_sample_b,
                                            const torch::Tensor& freq_b,
                                            const torch::Tensor& pres_b,
                                            const torch::Tensor& rep_b,
                                            const torch::Tensor& slot_b,
                                            int64_t B,
                                            int64_t Q,
                                            int64_t k_pad,
                                            int64_t pen_max_slots,
                                            uint32_t seed_lo,
                                            uint32_t seed_hi,
                                            uint32_t step_lo,
                                            uint32_t step_hi,
                                            int32_t is_tree_2l,
                                            torch::Tensor& out_top_k,
                                            torch::Tensor& out_top_p,
                                            torch::Tensor& out_temps,
                                            torch::Tensor& out_rng_meta,
                                            torch::Tensor& out_ds_m,
                                            torch::Tensor& out_ds_b,
                                            torch::Tensor& out_freq_b,
                                            torch::Tensor& out_pres_b,
                                            torch::Tensor& out_rep_b,
                                            torch::Tensor& out_slot_b) {
  const auto dev = out_top_k.device();
  CHECK_GE(B, 1);
  CHECK_GE(Q, 1);
  CHECK_GE(out_top_k.numel(), B * Q);
  CHECK_GE(out_rng_meta.numel(), 8);
  auto prep_dev = [&](const torch::Tensor& t) -> torch::Tensor {
    if (!t.defined() || t.numel() == 0) {
      return torch::Tensor();
    }
    torch::Tensor d =
        (t.device() == dev) ? t : t.to(dev, /*non_blocking=*/true);
    return d.is_contiguous() ? d : d.contiguous();
  };
  torch::Tensor tk = prep_dev(top_k_b);
  if (tk.defined() && tk.scalar_type() != torch::kInt64) {
    tk = tk.to(torch::kInt64);
  }
  torch::Tensor tp = prep_dev(top_p_b);
  if (tp.defined() && tp.scalar_type() != torch::kFloat32 &&
      tp.scalar_type() != torch::kBFloat16) {
    tp = tp.to(torch::kFloat32);
  }
  torch::Tensor tm = prep_dev(temps_b);
  if (tm.defined() && tm.scalar_type() != torch::kFloat32 &&
      tm.scalar_type() != torch::kBFloat16) {
    tm = tm.to(torch::kFloat32);
  }
  torch::Tensor ds = prep_dev(do_sample_b);
  if (ds.defined() && ds.scalar_type() != torch::kBool) {
    ds = ds.to(torch::kBool);
  }
  torch::Tensor fp = prep_dev(freq_b);
  if (fp.defined() && fp.scalar_type() != torch::kFloat32 &&
      fp.scalar_type() != torch::kBFloat16) {
    fp = fp.to(torch::kFloat32);
  }
  torch::Tensor pp = prep_dev(pres_b);
  if (pp.defined() && pp.scalar_type() != torch::kFloat32 &&
      pp.scalar_type() != torch::kBFloat16) {
    pp = pp.to(torch::kFloat32);
  }
  torch::Tensor rp = prep_dev(rep_b);
  if (rp.defined() && rp.scalar_type() != torch::kFloat32 &&
      rp.scalar_type() != torch::kBFloat16) {
    rp = rp.to(torch::kFloat32);
  }
  torch::Tensor sl = prep_dev(slot_b);
  if (sl.defined() && sl.scalar_type() != torch::kInt32) {
    sl = sl.to(torch::kInt32);
  }
  torch::DeviceGuard guard(dev);
  sample_verify_pack_params_kernel<<<1, 256, 0, current_musa_stream(dev)>>>(
      tk.defined() ? tk.data_ptr<int64_t>() : nullptr,
      tk.defined() ? tk.numel() : 0,
      tp.defined() ? tp.data_ptr() : nullptr,
      tp.defined() ? tp.numel() : 0,
      tp.defined() && tp.scalar_type() == torch::kBFloat16,
      tm.defined() ? tm.data_ptr() : nullptr,
      tm.defined() ? tm.numel() : 0,
      tm.defined() && tm.scalar_type() == torch::kBFloat16,
      ds.defined() ? ds.data_ptr<bool>() : nullptr,
      ds.defined() ? ds.numel() : 0,
      fp.defined() ? fp.data_ptr() : nullptr,
      fp.defined() ? fp.numel() : 0,
      fp.defined() && fp.scalar_type() == torch::kBFloat16,
      pp.defined() ? pp.data_ptr() : nullptr,
      pp.defined() ? pp.numel() : 0,
      pp.defined() && pp.scalar_type() == torch::kBFloat16,
      rp.defined() ? rp.data_ptr() : nullptr,
      rp.defined() ? rp.numel() : 0,
      rp.defined() && rp.scalar_type() == torch::kBFloat16,
      sl.defined() ? sl.data_ptr<int32_t>() : nullptr,
      sl.defined() ? sl.numel() : 0,
      B,
      Q,
      k_pad,
      pen_max_slots,
      seed_lo,
      seed_hi,
      step_lo,
      step_hi,
      is_tree_2l,
      out_top_k.data_ptr<int64_t>(),
      out_top_p.data_ptr<float>(),
      out_temps.data_ptr<float>(),
      out_rng_meta.data_ptr<int32_t>(),
      out_ds_m.data_ptr<bool>(),
      out_ds_b.data_ptr<bool>(),
      out_freq_b.data_ptr<float>(),
      out_pres_b.data_ptr<float>(),
      out_rep_b.data_ptr<float>(),
      out_slot_b.data_ptr<int32_t>());
  check_musa_kernel_launch("deepseek_v41_sample_verify_pack_params");
}

}  // namespace xllm::kernel::musa
