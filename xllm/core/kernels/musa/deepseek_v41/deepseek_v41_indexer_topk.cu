/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#include "core/kernels/musa/deepseek_v41/deepseek_v41_indexer_topk.h"

#include <glog/logging.h>
#include <torch/utils.h>

#include <cmath>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <cstdint>
#include <mutex>
#include <limits>

#include "core/kernels/musa/musa_kernel_utils.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kThreads = 512;
constexpr int32_t kWarps = kThreads / 32;
constexpr int32_t kMaxTopK = 1024;
constexpr int32_t kMaxCandidateBlocks = 6144;
constexpr uint32_t kFullWarp = 0xFFFFFFFFu;

__device__ __forceinline__ bool float_to_desc_key_finite(float v,
                                                         uint32_t& desc,
                                                         uint32_t& low16) {
  if (!isfinite(v)) {
    return false;
  }
  if (v == 0.0f) {
    v = 0.0f;
  }
  const uint32_t u = __float_as_uint(v);
  low16 = u & 0xFFFFu;
  const uint32_t asc = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  desc = ~asc;
  return true;
}

// Includes +inf as strictly highest valid key (desc=0x007FFFFF < all finite),
// rejects -inf and NaN.
__device__ __forceinline__ bool float_to_desc_key_allow_posinf(
    float v,
    uint32_t& desc,
    uint32_t& low16) {
  if (isnan(v) || (isinf(v) && v < 0.0f)) {
    return false;
  }
  if (v == 0.0f) {
    v = 0.0f;
  }
  const uint32_t u = __float_as_uint(v);
  low16 = u & 0xFFFFu;
  const uint32_t asc = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  desc = ~asc;
  return true;
}

__device__ __forceinline__ void warp_collect_unordered(bool pred,
                                                       int32_t col,
                                                       int32_t lane,
                                                       uint32_t* s_out_count,
                                                       int32_t* selected,
                                                       uint32_t count) {
  const uint32_t wmask = __ballot_sync(kFullWarp, pred);
  const int32_t wcount = __popc(wmask);
  uint32_t wbase = 0u;
  if (lane == 0 && wcount > 0) {
    wbase = atomicAdd(s_out_count, static_cast<uint32_t>(wcount));
  }
  wbase = __shfl_sync(kFullWarp, wbase, 0);
  if (pred) {
    const uint32_t lane_mask = lane == 0 ? 0u : ((1u << lane) - 1u);
    const uint32_t pos = wbase + static_cast<uint32_t>(__popc(wmask & lane_mask));
    if (pos < count) {
      selected[pos] = col;
    }
  }
}

template <typename VisibleT>
__global__ void __launch_bounds__(kThreads) indexer_select_native_kernel(
    const float* __restrict__ scores,
    const bool* __restrict__ candidates,
    const VisibleT* __restrict__ visible,
    int32_t* __restrict__ output,
    int32_t width,
    int32_t count,
    int32_t sort_len,
    int32_t pos_ratio = 0,
    int64_t score_row_stride = -1) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;

  const int64_t row_stride = score_row_stride > 0 ? score_row_stride : static_cast<int64_t>(width);
  const float* score_row = scores + static_cast<int64_t>(row) * row_stride;
  const bool* cand_row =
      candidates != nullptr ? candidates + static_cast<int64_t>(row) * width
                            : nullptr;
  int32_t* out_row = output + static_cast<int64_t>(row) * count;

  int64_t vis64 = static_cast<int64_t>(visible[row]);
  if (pos_ratio > 0) vis64 = (vis64 + 1) / pos_ratio;
  if (vis64 < 0) vis64 = 0;
  if (vis64 > width) vis64 = width;
  const int32_t valid_len = static_cast<int32_t>(vis64);

  __shared__ uint32_t hist_priv[8][256];
  __shared__ uint32_t hist[256];
  __shared__ int32_t selected[kMaxTopK];
  __shared__ uint32_t warp_counts[kWarps];
  __shared__ uint32_t warp_offsets[kWarps];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_mask;
  __shared__ uint32_t s_remaining;
  __shared__ uint32_t s_mode;  // 0: normal, 1: all_valid, 2: include_bin_all
  __shared__ uint32_t s_out_count;
  __shared__ uint32_t s_low16_nonzero;
  __shared__ uint32_t s_tile_base;
  __shared__ uint32_t s_tile_total;

  if (tid == 0) {
    s_prefix = 0u;
    s_mask = 0u;
    s_remaining = static_cast<uint32_t>(count);
    s_mode = 0u;
    s_out_count = 0u;
    s_low16_nonzero = 0u;
  }
  __syncthreads();

  if (valid_len == 0) {
    for (int32_t i = tid; i < count; i += kThreads) {
      out_row[i] = -1;
    }
    return;
  }

  for (int32_t pass = 0; pass < 4; ++pass) {
    if (pass == 2 && s_low16_nonzero == 0u) {
      // All valid scores are BF16-rounded (low 16 mantissa bits == 0):
      // 2 passes (16 bits) already uniquely determine the exact threshold!
      break;
    }
    const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
    const uint32_t prefix = s_prefix;
    const uint32_t mask = s_mask;
    const int32_t h_slot = warp_id & 7;
    for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) {
      hist_priv[idx >> 8][idx & 255] = 0u;
    }
    __syncthreads();

    uint32_t local_low16 = 0u;
    for (int32_t col = tid; col < valid_len; col += kThreads) {
      if (cand_row != nullptr && !cand_row[col]) {
        continue;
      }
      uint32_t desc, low16;
      if (!float_to_desc_key_finite(score_row[col], desc, low16)) {
        continue;
      }
      if (pass == 0) {
        local_low16 |= low16;
      }
      if ((desc & mask) == prefix) {
        atomicAdd(&hist_priv[h_slot][(desc >> shift) & 0xFFu], 1u);
      }
    }
    if (pass == 0) {
      const uint32_t any_low = __any_sync(kFullWarp, local_low16 != 0u);
      if (lane == 0 && any_low != 0u) {
        atomicOr(&s_low16_nonzero, 1u);
      }
    }
    __syncthreads();
    if (tid < 256) {
      uint32_t sum = 0u;
#pragma unroll
      for (int32_t s = 0; s < 8; ++s) {
        sum += hist_priv[s][tid];
      }
      hist[tid] = sum;
    }
    __syncthreads();

    if (tid == 0) {
      if (pass == 0) {
        uint32_t total = 0u;
        for (int32_t b = 0; b < 256; ++b) {
          total += hist[b];
        }
        if (total <= static_cast<uint32_t>(count)) {
          s_mode = 1u;
        }
      }
      if (s_mode == 0u) {
        uint32_t cum = 0u;
        const uint32_t rem = s_remaining;
        for (int32_t b = 0; b < 256; ++b) {
          const uint32_t c = hist[b];
          if (cum + c >= rem) {
            s_prefix = prefix | (static_cast<uint32_t>(b) << shift);
            s_mask = mask | (0xFFu << shift);
            s_remaining = rem - cum;
            if (c == s_remaining) {
              s_mode = 2u;
            }
            break;
          }
          cum += c;
        }
      }
    }
    __syncthreads();
    if (s_mode != 0u) {
      break;
    }
  }

  const uint32_t mode = s_mode;
  const uint32_t thresh = s_prefix;
  const uint32_t mask = s_mask;
  const uint32_t ucount = static_cast<uint32_t>(count);

  if (mode == 1u) {
    for (int32_t base = 0; base < valid_len; base += kThreads) {
      const int32_t col = base + tid;
      bool pred = false;
      if (col < valid_len && (cand_row == nullptr || cand_row[col])) {
        uint32_t desc, low16;
        pred = float_to_desc_key_finite(score_row[col], desc, low16);
      }
      warp_collect_unordered(pred, col, lane, &s_out_count, selected, ucount);
    }
    __syncthreads();
  } else if (mode == 2u) {
    for (int32_t base = 0; base < valid_len; base += kThreads) {
      const int32_t col = base + tid;
      bool pred = false;
      if (col < valid_len && (cand_row == nullptr || cand_row[col])) {
        uint32_t desc, low16;
        if (float_to_desc_key_finite(score_row[col], desc, low16) &&
            (desc & mask) <= thresh) {
          pred = true;
        }
      }
      warp_collect_unordered(pred, col, lane, &s_out_count, selected, ucount);
    }
    __syncthreads();
  } else {
    // Pass A: collect all strictly better elements ((desc & mask) < thresh).
    for (int32_t base = 0; base < valid_len; base += kThreads) {
      const int32_t col = base + tid;
      bool pred = false;
      if (col < valid_len && (cand_row == nullptr || cand_row[col])) {
        uint32_t desc, low16;
        if (float_to_desc_key_finite(score_row[col], desc, low16) &&
            (desc & mask) < thresh) {
          pred = true;
        }
      }
      warp_collect_unordered(pred, col, lane, &s_out_count, selected, ucount);
    }
    __syncthreads();

    // Pass B: warp-ballot ascending-index tie collection ((desc & mask) == thresh).
    for (int32_t base = 0; base < valid_len; base += kThreads) {
      if (s_out_count >= ucount) {
        break;
      }
      const int32_t col = base + tid;
      bool is_tie = false;
      if (col < valid_len && (cand_row == nullptr || cand_row[col])) {
        uint32_t desc, low16;
        if (float_to_desc_key_finite(score_row[col], desc, low16) &&
            (desc & mask) == thresh) {
          is_tie = true;
        }
      }
      const uint32_t wmask = __ballot_sync(kFullWarp, is_tie);
      if (lane == 0) {
        warp_counts[warp_id] = static_cast<uint32_t>(__popc(wmask));
      }
      __syncthreads();
      if (tid == 0) {
        uint32_t acc = 0u;
        for (int32_t w = 0; w < kWarps; ++w) {
          warp_offsets[w] = acc;
          acc += warp_counts[w];
        }
        s_tile_base = s_out_count;
        s_tile_total = acc;
        s_out_count = min(ucount, s_tile_base + acc);
      }
      __syncthreads();
      if (s_tile_total > 0u && is_tie) {
        const uint32_t lane_mask = lane == 0 ? 0u : ((1u << lane) - 1u);
        const uint32_t pos =
            s_tile_base + warp_offsets[warp_id] +
            static_cast<uint32_t>(__popc(wmask & lane_mask));
        if (pos < ucount) {
          selected[pos] = col;
        }
      }
      __syncthreads();
    }
  }

  const int32_t n_sel = min(static_cast<int32_t>(s_out_count), count);
  for (int32_t i = tid; i < sort_len; i += kThreads) {
    if (i >= n_sel) {
      selected[i] = INT32_MAX;
    }
  }
  __syncthreads();

  // Wave 5O-3: Warp-shuffle bitonic sort for k<=32 (zero __syncthreads!), then SMEM for k>=64!
  for (int32_t base_i = 0; base_i < sort_len; base_i += kThreads) {
    const int32_t i = base_i + tid;
    if (i < sort_len) {
      int32_t val = selected[i];
      for (int32_t k = 2; k <= 32 && k <= sort_len; k <<= 1) {
        const bool asc = (i & k) == 0;
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
          const int32_t other = __shfl_xor_sync(kFullWarp, val, j, 32);
          const bool high_lane = (lane & j) != 0;
          const bool want_max = (asc == high_lane);
          val = want_max ? max(val, other) : min(val, other);
        }
      }
      selected[i] = val;
    }
  }
  __syncthreads();
  for (int32_t k = 64; k <= sort_len; k <<= 1) {
    for (int32_t j = k >> 1; j >= 32; j >>= 1) {
      for (int32_t i = tid; i < sort_len; i += kThreads) {
        const int32_t ixj = i ^ j;
        if (ixj > i) {
          const bool ascending = (i & k) == 0;
          const int32_t a = selected[i];
          const int32_t b = selected[ixj];
          if ((ascending && a > b) || (!ascending && a < b)) {
            selected[i] = b;
            selected[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
    // Finish j = 16, 8, 4, 2, 1 inside warp registers!
    for (int32_t base_i = 0; base_i < sort_len; base_i += kThreads) {
      const int32_t i = base_i + tid;
      if (i < sort_len) {
        int32_t val = selected[i];
        const bool asc = (i & k) == 0;
        for (int32_t j = 16; j > 0; j >>= 1) {
          const int32_t other = __shfl_xor_sync(kFullWarp, val, j, 32);
          const bool high_lane = (lane & j) != 0;
          const bool want_max = (asc == high_lane);
          val = want_max ? max(val, other) : min(val, other);
        }
        selected[i] = val;
      }
    }
    __syncthreads();
  }

  for (int32_t i = tid; i < count; i += kThreads) {
    out_row[i] = i < n_sel ? selected[i] : -1;
  }
}

// Wave 5Q-4a: 16-Block Multi-Block Bit-Exact Radix Select for q==1, width>=4096!
// Speeds up select1_us from 112.5us (1 SM) -> ~25us (16 SMs) with 100% bit-exact tiebreaks!
constexpr int32_t kMbBlocks = 16;
// W7B_D2_KMAXMBQ16: allow 16-block radix select up to local_toks=16 (B=12,16)
constexpr int32_t kMaxMbQ = 16;

struct W5qMbSelectState {
  uint32_t prefix0;
  uint32_t mask0;
  uint32_t rem0;
  uint32_t mode0;     // 0: normal, 1: all_valid, 2: include_bin_all
  uint32_t thresh;    // 16-bit threshold (pass0|pass1)
  uint32_t mask1;
  uint32_t rem1;
  uint32_t mode1;     // 0: normal (strict + ties), 1: all_valid, 2: include_bin_all
  uint32_t strict_total;
  uint32_t strict_cursor;
  uint32_t low16_any;
  int32_t valid_len;
  uint32_t tie_prefix[kMbBlocks];
  uint32_t bar_cnt[6];  // monotonic L2 barrier counters for 1-launch cooperative select!
};


// Exact 16-bit low-mantissa FP32 refinement for multi-block select when low16_any != 0.
// Refines ONLY elements matching (desc & 0xFFFF0000u) == thresh16 into selected[strict_total..count),
// using 2-pass radix (bits 15..8, bits 7..0) + ascending-index ballot tie-break (matching indexer_select_native_kernel).
__device__ __forceinline__ void w5q_refine_fp32_into_smem(
    const float* __restrict__ scores,
    const bool* __restrict__ cand,
    int32_t valid_len,
    uint32_t thresh16,
    uint32_t rem1,
    uint32_t strict_total,
    int32_t count,
    int32_t* __restrict__ selected) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const uint32_t ucount = static_cast<uint32_t>(count);

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_mask;
  __shared__ uint32_t s_rem;
  __shared__ uint32_t s_mode;
  __shared__ uint32_t s_cur;
  __shared__ uint32_t s_wc[kWarps];
  __shared__ uint32_t s_wo[kWarps];

  if (tid == 0) {
    s_prefix = thresh16;
    s_mask = 0xFFFF0000u;
    s_rem = rem1;
    s_mode = 0u;
    s_cur = strict_total;
  }
  __syncthreads();

  for (int32_t pass = 2; pass < 4; ++pass) {
    const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
    const uint32_t prefix = s_prefix;
    const uint32_t mask = s_mask;
    if (tid < 256) s_hist[tid] = 0u;
    __syncthreads();

    for (int32_t col = tid; col < valid_len; col += kThreads) {
      if (cand != nullptr && !cand[col]) continue;
      uint32_t desc, low16;
      if (!float_to_desc_key_finite(scores[col], desc, low16)) continue;
      if ((desc & mask) == prefix) {
        atomicAdd(&s_hist[(desc >> shift) & 0xFFu], 1u);
      }
    }
    __syncthreads();

    if (tid == 0) {
      uint32_t cum = 0u;
      const uint32_t rem = s_rem;
      for (int32_t b = 0; b < 256; ++b) {
        const uint32_t c = s_hist[b];
        if (cum + c >= rem) {
          s_prefix = prefix | (static_cast<uint32_t>(b) << shift);
          s_mask = mask | (0xFFu << shift);
          s_rem = rem - cum;
          if (c == s_rem) {
            s_mode = 2u;
          }
          break;
        }
        cum += c;
      }
    }
    __syncthreads();
    if (s_mode == 2u) break;
  }

  const uint32_t fmode = s_mode;
  const uint32_t fthresh = s_prefix;
  const uint32_t fmask = s_mask;

  for (int32_t base = 0; base < valid_len; base += kThreads) {
    const int32_t col = base + tid;
    bool pred = false;
    if (col < valid_len && (cand == nullptr || cand[col])) {
      uint32_t desc, low16;
      if (float_to_desc_key_finite(scores[col], desc, low16) &&
          (desc & 0xFFFF0000u) == thresh16) {
        const uint32_t k = desc & fmask;
        pred = (fmode == 2u) ? (k <= fthresh) : (k < fthresh);
      }
    }
    warp_collect_unordered(pred, col, lane, &s_cur, selected, ucount);
  }
  __syncthreads();

  if (fmode == 0u) {
    for (int32_t base = 0; base < valid_len; base += kThreads) {
      if (s_cur >= ucount) break;
      const int32_t col = base + tid;
      bool is_tie = false;
      if (col < valid_len && (cand == nullptr || cand[col])) {
        uint32_t desc, low16;
        if (float_to_desc_key_finite(scores[col], desc, low16) &&
            (desc & fmask) == fthresh) {
          is_tie = true;
        }
      }
      const uint32_t wmask = __ballot_sync(kFullWarp, is_tie);
      if (lane == 0) s_wc[warp_id] = static_cast<uint32_t>(__popc(wmask));
      __syncthreads();
      if (tid == 0) {
        uint32_t acc = 0u;
        for (int32_t w = 0; w < kWarps; ++w) {
          s_wo[w] = acc;
          acc += s_wc[w];
        }
        s_wc[0] = s_cur;
        s_cur += acc;
      }
      __syncthreads();
      if (is_tie) {
        const uint32_t lane_mask = lane == 0 ? 0u : ((1u << lane) - 1u);
        const uint32_t out_idx =
            s_wc[0] + s_wo[warp_id] + static_cast<uint32_t>(__popc(wmask & lane_mask));
        if (out_idx < ucount) {
          selected[out_idx] = col;
        }
      }
      __syncthreads();
    }
  }
}

template <typename VisibleT>
__global__ void __launch_bounds__(kThreads) w5q_mb_select_pass0_kernel(
    const float* __restrict__ scores,
    const bool* __restrict__ cand,
    const VisibleT* __restrict__ visible,
    uint32_t* __restrict__ part_hist0,  // [Q, 16, 256]
    uint32_t* __restrict__ part_low16,  // [Q, 16]
    int32_t width,
    int32_t pos_ratio = 0) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  scores += static_cast<int64_t>(q) * width;
  if (cand != nullptr) cand += static_cast<int64_t>(q) * width;
  visible += q;
  part_hist0 += q * (kMbBlocks * 256);
  part_low16 += q * kMbBlocks;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  int64_t vis64 = static_cast<int64_t>(visible[0]);
  if (pos_ratio > 0) vis64 = (vis64 + 1) / pos_ratio;
  if (vis64 < 0) vis64 = 0;
  if (vis64 > width) vis64 = width;
  const int32_t valid_len = static_cast<int32_t>(vis64);
  const int32_t chunk = (valid_len + kMbBlocks - 1) / kMbBlocks;
  const int32_t c0 = b * chunk;
  const int32_t c1 = min(valid_len, c0 + chunk);

  __shared__ uint32_t hp[8][256];
  __shared__ uint32_t s_low;
  for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) hp[idx >> 8][idx & 255] = 0u;
  if (tid == 0) s_low = 0u;
  __syncthreads();

  uint32_t local_low = 0u;
  const int32_t h_slot = warp_id & 7;
  for (int32_t col = c0 + tid; col < c1; col += kThreads) {
    if (cand != nullptr && !cand[col]) continue;
    uint32_t desc, low16;
    if (!float_to_desc_key_finite(scores[col], desc, low16)) continue;
    local_low |= low16;
    atomicAdd(&hp[h_slot][(desc >> 24) & 0xFFu], 1u);
  }
  const uint32_t any_low = __any_sync(kFullWarp, local_low != 0u);
  if (lane == 0 && any_low) atomicOr(&s_low, 1u);
  __syncthreads();

  if (tid < 256) {
    uint32_t sum = 0u;
#pragma unroll
    for (int32_t s = 0; s < 8; ++s) sum += hp[s][tid];
    part_hist0[b * 256 + tid] = sum;
  }
  if (tid == 0) part_low16[b] = s_low;
}

template <typename VisibleT>
__global__ void __launch_bounds__(256) w5q_mb_select_red0_kernel(
    const uint32_t* __restrict__ part_hist0,
    const uint32_t* __restrict__ part_low16,
    const VisibleT* __restrict__ visible,
    W5qMbSelectState* __restrict__ st,
    int32_t width,
    int32_t count,
    int32_t pos_ratio = 0) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  part_hist0 += q * (kMbBlocks * 256);
  part_low16 += q * kMbBlocks;
  visible += q;
  st += q;
  // W5X_PARALLEL_SCAN_RED0
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  uint32_t s = 0u;
#pragma unroll
  for (int32_t b = 0; b < kMbBlocks; ++b) s += part_hist0[b * 256 + tid];

  uint32_t v = s;
#pragma unroll
  for (int32_t off = 1; off < 32; off <<= 1) {
    const uint32_t prev = __shfl_up_sync(kFullWarp, v, off);
    if (lane >= off) v += prev;
  }
  __shared__ uint32_t warp_tot[8];
  if (lane == 31) warp_tot[warp] = v;
  __syncthreads();
  if (warp == 0) {
    uint32_t wt = (lane < 8) ? warp_tot[lane] : 0u;
#pragma unroll
    for (int32_t off = 1; off < 8; off <<= 1) {
      const uint32_t prev = __shfl_up_sync(kFullWarp, wt, off);
      if (lane >= off) wt += prev;
    }
    if (lane < 8) warp_tot[lane] = wt;
    // Also reduce part_low16 in parallel across lanes 0..kMbBlocks-1
    uint32_t lv = (lane < kMbBlocks) ? part_low16[lane] : 0u;
#pragma unroll
    for (int32_t off = 8; off > 0; off >>= 1) {
      lv |= __shfl_xor_sync(kFullWarp, lv, off);
    }
    if (lane == 0) {
      int64_t vis64 = static_cast<int64_t>(visible[0]);
      if (pos_ratio > 0) vis64 = (vis64 + 1) / pos_ratio;
      if (vis64 < 0) vis64 = 0;
      if (vis64 > width) vis64 = width;
      st->valid_len = static_cast<int32_t>(vis64);
      st->low16_any = lv;
      st->strict_cursor = 0u;
    }
  }
  __syncthreads();

  const uint32_t total = warp_tot[7];
  const uint32_t ucount = static_cast<uint32_t>(count);
  if (total <= ucount) {
    if (tid == 0) {
      st->mode0 = 1u;
      st->mode1 = 1u;
      st->prefix0 = 0u; st->mask0 = 0u; st->rem0 = ucount;
      st->thresh = 0u; st->mask1 = 0u; st->rem1 = ucount;
      st->strict_total = total;
    }
    return;
  }
  const uint32_t warp_base = (warp > 0) ? warp_tot[warp - 1] : 0u;
  const uint32_t inc = warp_base + v;
  const uint32_t exc = inc - s;
  if (exc < ucount && inc >= ucount) {
    const uint32_t p0 = static_cast<uint32_t>(tid) << 24;
    const uint32_t r0 = ucount - exc;
    const uint32_t m0 = (s == r0) ? 2u : 0u;
    st->prefix0 = p0;
    st->mask0 = 0xFF000000u;
    st->rem0 = r0;
    st->mode0 = m0;
    st->thresh = p0;
    st->mask1 = 0xFF000000u;
    st->rem1 = r0;
    st->mode1 = m0;
    st->strict_total = exc;
  }
}

__global__ void __launch_bounds__(kThreads) w5q_mb_select_pass1_kernel(
    const float* __restrict__ scores,
    const bool* __restrict__ cand,
    const W5qMbSelectState* __restrict__ st,
    uint32_t* __restrict__ part_hist1,
    int32_t width) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  scores += static_cast<int64_t>(q) * width;
  if (cand != nullptr) cand += static_cast<int64_t>(q) * width;
  st += q;
  part_hist1 += q * (kMbBlocks * 256);
  if (st->mode0 != 0u) return;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t valid_len = st->valid_len;
  const uint32_t prefix0 = st->prefix0;
  const int32_t chunk = (valid_len + kMbBlocks - 1) / kMbBlocks;
  const int32_t c0 = b * chunk;
  const int32_t c1 = min(valid_len, c0 + chunk);

  __shared__ uint32_t hp[8][256];
  for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) hp[idx >> 8][idx & 255] = 0u;
  __syncthreads();

  const int32_t h_slot = warp_id & 7;
  for (int32_t col = c0 + tid; col < c1; col += kThreads) {
    if (cand != nullptr && !cand[col]) continue;
    uint32_t desc, low16;
    if (!float_to_desc_key_finite(scores[col], desc, low16)) continue;
    if ((desc & 0xFF000000u) == prefix0) {
      atomicAdd(&hp[h_slot][(desc >> 16) & 0xFFu], 1u);
    }
  }
  __syncthreads();
  if (tid < 256) {
    uint32_t sum = 0u;
#pragma unroll
    for (int32_t s = 0; s < 8; ++s) sum += hp[s][tid];
    part_hist1[b * 256 + tid] = sum;
  }
}

__global__ void __launch_bounds__(256) w5q_mb_select_red1_kernel(
    const uint32_t* __restrict__ part_hist1,
    W5qMbSelectState* __restrict__ st) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  part_hist1 += q * (kMbBlocks * 256);
  st += q;
  if (st->mode0 != 0u) return;
  // W5X_PARALLEL_SCAN_RED1
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  uint32_t s = 0u;
#pragma unroll
  for (int32_t b = 0; b < kMbBlocks; ++b) s += part_hist1[b * 256 + tid];

  uint32_t v = s;
#pragma unroll
  for (int32_t off = 1; off < 32; off <<= 1) {
    const uint32_t prev = __shfl_up_sync(kFullWarp, v, off);
    if (lane >= off) v += prev;
  }
  __shared__ uint32_t warp_tot[8];
  __shared__ int32_t s_found;
  if (lane == 31) warp_tot[warp] = v;
  if (tid == 0) s_found = -1;
  __syncthreads();
  if (warp == 0) {
    uint32_t wt = (lane < 8) ? warp_tot[lane] : 0u;
#pragma unroll
    for (int32_t off = 1; off < 8; off <<= 1) {
      const uint32_t prev = __shfl_up_sync(kFullWarp, wt, off);
      if (lane >= off) wt += prev;
    }
    if (lane < 8) warp_tot[lane] = wt;
  }
  __syncthreads();

  const uint32_t warp_base = (warp > 0) ? warp_tot[warp - 1] : 0u;
  const uint32_t inc = warp_base + v;
  const uint32_t exc = inc - s;
  const uint32_t rem = st->rem0;
  if (exc < rem && inc >= rem) {
    s_found = tid;
    const uint32_t r1 = rem - exc;
    st->thresh = st->prefix0 | (static_cast<uint32_t>(tid) << 16);
    st->mask1 = 0xFFFF0000u;
    st->rem1 = r1;
    st->strict_total = st->strict_total + exc;
    st->mode1 = (s == r1) ? 2u : 0u;
  }
  __syncthreads();

  const int32_t fi = s_found;
  if (fi >= 0 && warp == 0) {
    const uint32_t cb = (lane < kMbBlocks) ? part_hist1[lane * 256 + fi] : 0u;
    uint32_t pv = cb;
#pragma unroll
    for (int32_t off = 1; off < kMbBlocks; off <<= 1) {
      const uint32_t pr = __shfl_up_sync(kFullWarp, pv, off);
      if (lane >= off) pv += pr;
    }
    if (lane < kMbBlocks) st->tie_prefix[lane] = pv - cb;
  }
}

__global__ void __launch_bounds__(kThreads) w5q_mb_select_collect_kernel(
    const float* __restrict__ scores,
    const bool* __restrict__ cand,
    W5qMbSelectState* __restrict__ st,
    int32_t* __restrict__ selected_buf,
    int32_t width,
    int32_t count) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  scores += static_cast<int64_t>(q) * width;
  if (cand != nullptr) cand += static_cast<int64_t>(q) * width;
  st += q;
  selected_buf += q * kMaxTopK;
  const uint32_t low16_any = st->low16_any;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t valid_len = st->valid_len;
  const int32_t chunk = (valid_len + kMbBlocks - 1) / kMbBlocks;
  const int32_t c0 = b * chunk;
  const int32_t c1 = min(valid_len, c0 + chunk);
  const uint32_t mode = st->mode1;
  const uint32_t thresh = st->thresh;
  const uint32_t mask = st->mask1;
  const uint32_t ucount = static_cast<uint32_t>(count);

  if (mode == 1u || mode == 2u) {
    for (int32_t base = c0; base < c1; base += kThreads) {
      const int32_t col = base + tid;
      bool pred = false;
      if (col < c1 && (cand == nullptr || cand[col])) {
        uint32_t desc, low16;
        if (float_to_desc_key_finite(scores[col], desc, low16)) {
          pred = (mode == 1u) || ((desc & mask) <= thresh);
        }
      }
      warp_collect_unordered(pred, col, lane, &st->strict_cursor, selected_buf, ucount);
    }
    return;
  }

  // mode == 0: strictly better into [0..strict_total) + ascending-index ties into [strict_total + tie_prefix[b] .. ucount)
  const uint32_t strict_total = st->strict_total;
  const uint32_t my_tie_start = st->tie_prefix[b];
  const uint32_t rem1 = st->rem1;
  const bool need_ties = (low16_any == 0u) && (my_tie_start < rem1);

  __shared__ uint32_t warp_counts[kWarps];
  __shared__ uint32_t warp_offsets[kWarps];
  __shared__ uint32_t s_tie_cur;
  if (tid == 0) s_tie_cur = my_tie_start;
  __syncthreads();

  for (int32_t base = c0; base < c1; base += kThreads) {
    const int32_t col = base + tid;
    bool is_strict = false;
    bool is_tie = false;
    if (col < c1 && (cand == nullptr || cand[col])) {
      uint32_t desc, low16;
      if (float_to_desc_key_finite(scores[col], desc, low16)) {
        const uint32_t k = desc & mask;
        if (k < thresh) is_strict = true;
        else if (need_ties && k == thresh) is_tie = true;
      }
    }
    warp_collect_unordered(is_strict, col, lane, &st->strict_cursor, selected_buf, strict_total);
    if (need_ties) {
      const uint32_t wmask = __ballot_sync(kFullWarp, is_tie);
      if (lane == 0) warp_counts[warp_id] = static_cast<uint32_t>(__popc(wmask));
      __syncthreads();
      if (tid == 0) {
        uint32_t acc = 0u;
        for (int32_t w = 0; w < kWarps; ++w) {
          warp_offsets[w] = acc;
          acc += warp_counts[w];
        }
        warp_counts[0] = s_tie_cur;
        s_tie_cur += acc;
      }
      __syncthreads();
      if (is_tie) {
        const uint32_t lane_mask = lane == 0 ? 0u : ((1u << lane) - 1u);
        const uint32_t t_idx = warp_counts[0] + warp_offsets[warp_id] +
                               static_cast<uint32_t>(__popc(wmask & lane_mask));
        if (t_idx < rem1) {
          selected_buf[strict_total + t_idx] = col;
        }
      }
      __syncthreads();
    }
  }
}

template <typename VisibleT>
__global__ void __launch_bounds__(kThreads) w5q_mb_select_sort_kernel(
    const float* __restrict__ scores,
    const bool* __restrict__ cand,
    const VisibleT* __restrict__ visible,
    const W5qMbSelectState* __restrict__ st,
    const int32_t* __restrict__ selected_buf,
    int32_t* __restrict__ out_row,
    int32_t width,
    int32_t count,
    int32_t sort_len,
    int32_t pos_ratio = 0) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  scores += static_cast<int64_t>(q) * width;
  if (cand != nullptr) cand += static_cast<int64_t>(q) * width;
  visible += q;
  st += q;
  selected_buf += q * kMaxTopK;
  out_row += static_cast<int64_t>(q) * count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  __shared__ int32_t selected[kMaxTopK];

  const uint32_t mode1 = st->mode1;
  const bool need_fp32_refine = (st->low16_any != 0u) && (mode1 == 0u);
  const int32_t n_sel = (mode1 == 1u)
      ? min(static_cast<int32_t>(st->strict_total), count)
      : count;
  const int32_t pre_loaded = need_fp32_refine
      ? min(static_cast<int32_t>(st->strict_total), count)
      : n_sel;
  for (int32_t i = tid; i < sort_len; i += kThreads) {
    selected[i] = (i < pre_loaded) ? selected_buf[i] : INT32_MAX;
  }
  __syncthreads();
  if (need_fp32_refine) {
    w5q_refine_fp32_into_smem(
        scores, cand, st->valid_len, st->thresh, st->rem1, st->strict_total, count, selected);
  }

  for (int32_t base_i = 0; base_i < sort_len; base_i += kThreads) {
    const int32_t i = base_i + tid;
    if (i < sort_len) {
      int32_t val = selected[i];
      for (int32_t k = 2; k <= 32 && k <= sort_len; k <<= 1) {
        const bool asc = (i & k) == 0;
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
          const int32_t other = __shfl_xor_sync(kFullWarp, val, j, 32);
          const bool high_lane = (lane & j) != 0;
          const bool want_max = (asc == high_lane);
          val = want_max ? max(val, other) : min(val, other);
        }
      }
      selected[i] = val;
    }
  }
  __syncthreads();
  for (int32_t k = 64; k <= sort_len; k <<= 1) {
    for (int32_t j = k >> 1; j >= 32; j >>= 1) {
      for (int32_t i = tid; i < sort_len; i += kThreads) {
        const int32_t ixj = i ^ j;
        if (ixj > i) {
          const bool ascending = (i & k) == 0;
          const int32_t a = selected[i];
          const int32_t b = selected[ixj];
          if ((ascending && a > b) || (!ascending && a < b)) {
            selected[i] = b;
            selected[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
    for (int32_t base_i = 0; base_i < sort_len; base_i += kThreads) {
      const int32_t i = base_i + tid;
      if (i < sort_len) {
        int32_t val = selected[i];
        const bool asc = (i & k) == 0;
        for (int32_t j = 16; j > 0; j >>= 1) {
          const int32_t other = __shfl_xor_sync(kFullWarp, val, j, 32);
          const bool high_lane = (lane & j) != 0;
          const bool want_max = (asc == high_lane);
          val = want_max ? max(val, other) : min(val, other);
        }
        selected[i] = val;
      }
    }
    __syncthreads();
  }
  for (int32_t i = tid; i < count; i += kThreads) {
    out_row[i] = i < n_sel ? selected[i] : -1;
  }
}

// Wave 5R-6b: 1-Launch 16-Block Persistent Cooperative Bit-Exact Radix Select!
// Replaces 6 separate kernel launches (83us -> ~18us on real!) with monotonic L2 barriers!
template <typename VisibleT>
__global__ void __launch_bounds__(kThreads) w5r_mb_select_single_kernel(
    const float* __restrict__ scores,
    const bool* __restrict__ cand,
    const VisibleT* __restrict__ visible,
    uint32_t* __restrict__ part_hist0,
    uint32_t* __restrict__ part_hist1,
    uint32_t* __restrict__ part_low16,
    W5qMbSelectState* __restrict__ st,
    int32_t* __restrict__ selected_buf,
    int32_t* __restrict__ out_row,
    int32_t width,
    int32_t count,
    int32_t sort_len,
    int32_t pos_ratio = 0) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;

  int64_t vis64 = static_cast<int64_t>(visible[0]);
  if (pos_ratio > 0) vis64 = (vis64 + 1) / pos_ratio;
  if (vis64 < 0) vis64 = 0;
  if (vis64 > width) vis64 = width;
  const int32_t valid_len = static_cast<int32_t>(vis64);
  const int32_t chunk = (valid_len + kMbBlocks - 1) / kMbBlocks;
  const int32_t c0 = b * chunk;
  const int32_t c1 = min(valid_len, c0 + chunk);

  __shared__ uint32_t hp[8][256];
  __shared__ uint32_t s_low;
  __shared__ uint32_t s_epoch;
  __shared__ uint32_t s_is_last;

  // --- PASS 0 ---
  for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) hp[idx >> 8][idx & 255] = 0u;
  if (tid == 0) s_low = 0u;
  __syncthreads();
  uint32_t local_low = 0u;
  const int32_t h_slot = warp_id & 7;
  for (int32_t col = c0 + tid; col < c1; col += kThreads) {
    if (cand != nullptr && !cand[col]) continue;
    uint32_t desc, low16;
    if (!float_to_desc_key_finite(scores[col], desc, low16)) continue;
    local_low |= low16;
    atomicAdd(&hp[h_slot][(desc >> 24) & 0xFFu], 1u);
  }
  const uint32_t any_low = __any_sync(kFullWarp, local_low != 0u);
  if (lane == 0 && any_low) atomicOr(&s_low, 1u);
  __syncthreads();
  if (tid < 256) {
    uint32_t sum = 0u;
#pragma unroll
    for (int32_t s = 0; s < 8; ++s) sum += hp[s][tid];
    *reinterpret_cast<volatile uint32_t*>(part_hist0 + b * 256 + tid) = sum;
  }
  if (tid == 0) *reinterpret_cast<volatile uint32_t*>(part_low16 + b) = s_low;
  __syncthreads();

  // Barrier 0: all 16 blocks finish Pass 0 -> Block 0 reduces hist0
  if (tid == 0) {
    __threadfence();
    const uint32_t tk = atomicAdd(&st->bar_cnt[0], 1u) + 1u;
    const uint32_t ep = (tk - 1u) / static_cast<uint32_t>(kMbBlocks) + 1u;
    s_epoch = ep;
    const uint32_t tgt = ep * static_cast<uint32_t>(kMbBlocks);
    if (b == 0) {
      while (atomicAdd(&st->bar_cnt[0], 0u) < tgt) {}
      __threadfence();
    }
  }
  __syncthreads();

  __shared__ uint32_t s_rsum[8];
  __shared__ uint32_t s_rbase[8];
  __shared__ uint32_t s_rtot;
  if (b == 0) {
    uint32_t bin_c = 0u;
    uint32_t scan = 0u;
    if (tid < 256) {
#pragma unroll
      for (int32_t kb = 0; kb < kMbBlocks; ++kb) {
        bin_c += *reinterpret_cast<const volatile uint32_t*>(part_hist0 + kb * 256 + tid);
      }
      scan = bin_c;
#pragma unroll
      for (int32_t off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(kFullWarp, scan, off);
        if (lane >= off) scan += up;
      }
      if (lane == 31) s_rsum[warp_id] = scan;
    }
    __syncthreads();
    if (warp_id == 0) {
      uint32_t ws = (lane < 8) ? s_rsum[lane] : 0u;
      uint32_t wi = ws;
#pragma unroll
      for (int32_t off = 1; off < 8; off <<= 1) {
        const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
        if (lane >= off) wi += up;
      }
      if (lane < 8) s_rbase[lane] = wi - ws;
      if (lane == 7) s_rtot = wi;
    }
    __syncthreads();
    const uint32_t ucount = static_cast<uint32_t>(count);
    if (tid == 0) {
      st->valid_len = valid_len;
      uint32_t low = 0u;
      for (int32_t kb = 0; kb < kMbBlocks; ++kb) {
        low |= *reinterpret_cast<const volatile uint32_t*>(part_low16 + kb);
      }
      st->low16_any = low;
      st->strict_cursor = 0u;
      if (s_rtot <= ucount) {
        st->mode0 = 1u; st->mode1 = 1u;
        st->prefix0 = 0u; st->mask0 = 0u; st->rem0 = ucount;
        st->thresh = 0u; st->mask1 = 0u; st->rem1 = ucount;
        st->strict_total = s_rtot;
      }
    }
    if (s_rtot > ucount && tid < 256) {
      const uint32_t incl = scan + s_rbase[warp_id];
      const uint32_t excl = incl - bin_c;
      if (excl < ucount && incl >= ucount) {
        const uint32_t p0 = static_cast<uint32_t>(tid) << 24;
        const uint32_t r0 = ucount - excl;
        const uint32_t m0 = (bin_c == r0) ? 2u : 0u;
        st->prefix0 = p0;
        st->mask0 = 0xFF000000u;
        st->rem0 = r0;
        st->mode0 = m0;
        st->thresh = p0;
        st->mask1 = 0xFF000000u;
        st->rem1 = r0;
        st->mode1 = m0;
        st->strict_total = excl;
      }
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      atomicAdd(&st->bar_cnt[1], 1u);
    }
  } else if (tid == 0) {
    const uint32_t ep = s_epoch;
    while (atomicAdd(&st->bar_cnt[1], 0u) < ep) {}
    __threadfence();
  }
  __syncthreads();

  const uint32_t low16_any = *reinterpret_cast<const volatile uint32_t*>(&st->low16_any);
  const uint32_t mode0 = *reinterpret_cast<const volatile uint32_t*>(&st->mode0);

  // --- PASS 1 (only when mode0 == 0) ---
  if (mode0 == 0u) {
    const uint32_t prefix0 = *reinterpret_cast<const volatile uint32_t*>(&st->prefix0);
    for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) hp[idx >> 8][idx & 255] = 0u;
    __syncthreads();
    for (int32_t col = c0 + tid; col < c1; col += kThreads) {
      if (cand != nullptr && !cand[col]) continue;
      uint32_t desc, low16;
      if (!float_to_desc_key_finite(scores[col], desc, low16)) continue;
      if ((desc & 0xFF000000u) == prefix0) {
        atomicAdd(&hp[h_slot][(desc >> 16) & 0xFFu], 1u);
      }
    }
    __syncthreads();
    if (tid < 256) {
      uint32_t sum = 0u;
#pragma unroll
      for (int32_t s = 0; s < 8; ++s) sum += hp[s][tid];
      *reinterpret_cast<volatile uint32_t*>(part_hist1 + b * 256 + tid) = sum;
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      const uint32_t tk = atomicAdd(&st->bar_cnt[2], 1u) + 1u;
      const uint32_t ep1 = (tk - 1u) / static_cast<uint32_t>(kMbBlocks) + 1u;
      s_epoch = ep1;
      const uint32_t tgt = ep1 * static_cast<uint32_t>(kMbBlocks);
      if (b == 0) {
        while (atomicAdd(&st->bar_cnt[2], 0u) < tgt) {}
        __threadfence();
      }
    }
    __syncthreads();
    if (b == 0) {
      uint32_t bin_c = 0u;
      uint32_t scan = 0u;
      if (tid < 256) {
#pragma unroll
        for (int32_t kb = 0; kb < kMbBlocks; ++kb) {
          bin_c += *reinterpret_cast<const volatile uint32_t*>(part_hist1 + kb * 256 + tid);
        }
        scan = bin_c;
#pragma unroll
        for (int32_t off = 1; off < 32; off <<= 1) {
          const uint32_t up = __shfl_up_sync(kFullWarp, scan, off);
          if (lane >= off) scan += up;
        }
        if (lane == 31) s_rsum[warp_id] = scan;
      }
      __syncthreads();
      if (warp_id == 0) {
        uint32_t ws = (lane < 8) ? s_rsum[lane] : 0u;
        uint32_t wi = ws;
#pragma unroll
        for (int32_t off = 1; off < 8; off <<= 1) {
          const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
          if (lane >= off) wi += up;
        }
        if (lane < 8) s_rbase[lane] = wi - ws;
      }
      __syncthreads();
      if (tid < 256) {
        const uint32_t rem = st->rem0;
        const uint32_t incl = scan + s_rbase[warp_id];
        const uint32_t excl = incl - bin_c;
        if (excl < rem && incl >= rem) {
          st->thresh = st->prefix0 | (static_cast<uint32_t>(tid) << 16);
          st->mask1 = 0xFFFF0000u;
          const uint32_t r1 = rem - excl;
          st->rem1 = r1;
          st->strict_total = st->strict_total + excl;
          st->mode1 = (bin_c == r1) ? 2u : 0u;
          uint32_t tp = 0u;
          for (int32_t kb = 0; kb < kMbBlocks; ++kb) {
            st->tie_prefix[kb] = tp;
            tp += *reinterpret_cast<const volatile uint32_t*>(part_hist1 + kb * 256 + tid);
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        atomicAdd(&st->bar_cnt[3], 1u);
      }
    } else if (tid == 0) {
      const uint32_t ep1 = s_epoch;
      while (atomicAdd(&st->bar_cnt[3], 0u) < ep1) {}
      __threadfence();
    }
    __syncthreads();
  }

  // --- COLLECT ---
  const uint32_t mode = *reinterpret_cast<const volatile uint32_t*>(&st->mode1);
  const uint32_t thresh = *reinterpret_cast<const volatile uint32_t*>(&st->thresh);
  const uint32_t mask = *reinterpret_cast<const volatile uint32_t*>(&st->mask1);
  const uint32_t ucount = static_cast<uint32_t>(count);

  if (mode == 1u || mode == 2u) {
    for (int32_t base = c0; base < c1; base += kThreads) {
      const int32_t col = base + tid;
      bool pred = false;
      if (col < c1 && (cand == nullptr || cand[col])) {
        uint32_t desc, low16;
        if (float_to_desc_key_finite(scores[col], desc, low16)) {
          pred = (mode == 1u) || ((desc & mask) <= thresh);
        }
      }
      warp_collect_unordered(pred, col, lane, &st->strict_cursor, selected_buf, ucount);
    }
  } else {
    const uint32_t strict_total = *reinterpret_cast<const volatile uint32_t*>(&st->strict_total);
    const uint32_t my_tie_start = *reinterpret_cast<const volatile uint32_t*>(&st->tie_prefix[b]);
    const uint32_t rem1 = *reinterpret_cast<const volatile uint32_t*>(&st->rem1);
    const bool need_ties = (low16_any == 0u) && (my_tie_start < rem1);
    __shared__ uint32_t warp_counts[kWarps];
    __shared__ uint32_t warp_offsets[kWarps];
    __shared__ uint32_t s_tie_cur;
    if (tid == 0) s_tie_cur = my_tie_start;
    __syncthreads();
    for (int32_t base = c0; base < c1; base += kThreads) {
      const int32_t col = base + tid;
      bool is_strict = false;
      bool is_tie = false;
      if (col < c1 && (cand == nullptr || cand[col])) {
        uint32_t desc, low16;
        if (float_to_desc_key_finite(scores[col], desc, low16)) {
          const uint32_t k = desc & mask;
          if (k < thresh) is_strict = true;
          else if (need_ties && k == thresh) is_tie = true;
        }
      }
      warp_collect_unordered(is_strict, col, lane, &st->strict_cursor, selected_buf, strict_total);
      if (need_ties) {
        const uint32_t wmask = __ballot_sync(kFullWarp, is_tie);
        if (lane == 0) warp_counts[warp_id] = static_cast<uint32_t>(__popc(wmask));
        __syncthreads();
        if (tid == 0) {
          uint32_t acc = 0u;
          for (int32_t w = 0; w < kWarps; ++w) {
            warp_offsets[w] = acc;
            acc += warp_counts[w];
          }
          warp_counts[0] = s_tie_cur;
          s_tie_cur += acc;
        }
        __syncthreads();
        if (is_tie) {
          const uint32_t lane_mask = lane == 0 ? 0u : ((1u << lane) - 1u);
          const uint32_t t_idx = warp_counts[0] + warp_offsets[warp_id] +
                                 static_cast<uint32_t>(__popc(wmask & lane_mask));
          if (t_idx < rem1) {
            selected_buf[strict_total + t_idx] = col;
          }
        }
        __syncthreads();
      }
    }
  }

  // Last block arriving sorts selected_buf[0..n_sel) and writes out_row!
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const uint32_t fin = atomicAdd(&st->bar_cnt[4], 1u) + 1u;
    s_is_last = ((fin % static_cast<uint32_t>(kMbBlocks)) == 0u) ? 1u : 0u;
  }
  __syncthreads();
  if (!s_is_last) return;
  __threadfence();

  __shared__ int32_t selected[kMaxTopK];
  const uint32_t strict_total_fin = *reinterpret_cast<const volatile uint32_t*>(&st->strict_total);
  const bool need_fp32_refine = (low16_any != 0u) && (mode == 0u);
  const int32_t n_sel = (mode == 1u)
      ? min(static_cast<int32_t>(strict_total_fin), count)
      : count;
  const int32_t pre_loaded = need_fp32_refine
      ? min(static_cast<int32_t>(strict_total_fin), count)
      : n_sel;
  for (int32_t i = tid; i < sort_len; i += kThreads) {
    selected[i] = (i < pre_loaded) ? *reinterpret_cast<const volatile int32_t*>(selected_buf + i) : INT32_MAX;
  }
  __syncthreads();
  if (need_fp32_refine) {
    const uint32_t rem1_fin = *reinterpret_cast<const volatile uint32_t*>(&st->rem1);
    w5q_refine_fp32_into_smem(
        scores, cand, valid_len, thresh, rem1_fin, strict_total_fin, count, selected);
  }
  for (int32_t base_i = 0; base_i < sort_len; base_i += kThreads) {
    const int32_t i = base_i + tid;
    if (i < sort_len) {
      int32_t val = selected[i];
      for (int32_t k = 2; k <= 32 && k <= sort_len; k <<= 1) {
        const bool asc = (i & k) == 0;
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
          const int32_t other = __shfl_xor_sync(kFullWarp, val, j, 32);
          const bool high_lane = (lane & j) != 0;
          const bool want_max = (asc == high_lane);
          val = want_max ? max(val, other) : min(val, other);
        }
      }
      selected[i] = val;
    }
  }
  __syncthreads();
  for (int32_t k = 64; k <= sort_len; k <<= 1) {
    for (int32_t j = k >> 1; j >= 32; j >>= 1) {
      for (int32_t i = tid; i < sort_len; i += kThreads) {
        const int32_t ixj = i ^ j;
        if (ixj > i) {
          const bool ascending = (i & k) == 0;
          const int32_t a = selected[i];
          const int32_t b_val = selected[ixj];
          if ((ascending && a > b_val) || (!ascending && a < b_val)) {
            selected[i] = b_val;
            selected[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
    for (int32_t base_i = 0; base_i < sort_len; base_i += kThreads) {
      const int32_t i = base_i + tid;
      if (i < sort_len) {
        int32_t val = selected[i];
        const bool asc = (i & k) == 0;
        for (int32_t j = 16; j > 0; j >>= 1) {
          const int32_t other = __shfl_xor_sync(kFullWarp, val, j, 32);
          const bool high_lane = (lane & j) != 0;
          const bool want_max = (asc == high_lane);
          val = want_max ? max(val, other) : min(val, other);
        }
        selected[i] = val;
      }
    }
    __syncthreads();
  }
  for (int32_t i = tid; i < count; i += kThreads) {
    out_row[i] = i < n_sel ? selected[i] : -1;
  }
}

// W8T_FAST_SMEM_HP8_SELECT: Fast 1-launch 40KB-smem BF16 select (hp[8][256], 1-inst uniform fast-path, ZERO while-loop!)
__device__ __forceinline__ uint16_t w8q_float_to_desc16(float v) {
  if (!isfinite(v)) return 0xFFFFu;
  if (v == 0.0f) v = 0.0f;
  const uint32_t u = __float_as_uint(v);
  const uint32_t asc = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return static_cast<uint16_t>((~asc) >> 16);
}

template <typename VisibleT>
__global__ void __launch_bounds__(kThreads) w8t_smem_bf16_select_kernel(
    const float* __restrict__ scores,
    const bool* __restrict__ cand,
    const VisibleT* __restrict__ visible,
    int32_t* __restrict__ output,
    int32_t width,
    int32_t count,
    int32_t pos_ratio) {
  constexpr int32_t kMaxSmemWidth = 16384;
  __shared__ uint16_t s_key[kMaxSmemWidth];
  __shared__ uint32_t hp[8][256];  // 8 KB: 2x less atomic contention than hp[4][256]!
  __shared__ uint32_t s_wsum[16];
  __shared__ uint32_t s_wbase[16];
  __shared__ uint32_t s_total;
  __shared__ uint32_t s_bin0;
  __shared__ uint32_t s_rem0;
  __shared__ uint32_t s_thresh16;
  __shared__ uint32_t s_rem1;
  __shared__ uint32_t s_mode;
  __shared__ uint32_t s_sel_seen;
  __shared__ uint32_t s_tie_seen;

  const int32_t q = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);

  const float* s_row = scores + static_cast<int64_t>(q) * width;
  const bool* c_row = (cand != nullptr) ? (cand + static_cast<int64_t>(q) * width) : nullptr;
  int32_t* out_row = output + static_cast<int64_t>(q) * count;

  int64_t vis64 = static_cast<int64_t>(visible[q]);
  if (pos_ratio > 0) vis64 = (vis64 + 1) / pos_ratio;
  if (vis64 < 0) vis64 = 0;
  if (vis64 > width) vis64 = width;
  const int32_t valid_len = static_cast<int32_t>(vis64);

  for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) {
    hp[idx >> 8][idx & 255] = 0u;
  }
  __syncthreads();

  // W8U1_NO_ALLSYNC_SMEM_HP8: straight coalesced pass (ZERO __all_sync/__shfl_sync on MP31!)
  const int32_t h_slot = warp_id & 7;
  if (c_row == nullptr) {
    for (int32_t col = tid; col < valid_len; col += kThreads) {
      const uint16_t k16 = w8q_float_to_desc16(s_row[col]);
      s_key[col] = k16;
      if (k16 != 0xFFFFu) {
        atomicAdd(&hp[h_slot][k16 >> 8], 1u);
      }
    }
  } else {
    for (int32_t col = tid; col < valid_len; col += kThreads) {
      uint16_t k16 = 0xFFFFu;
      if (c_row[col]) {
        k16 = w8q_float_to_desc16(s_row[col]);
        if (k16 != 0xFFFFu) {
          atomicAdd(&hp[h_slot][k16 >> 8], 1u);
        }
      }
      s_key[col] = k16;
    }
  }
  __syncthreads();

  uint32_t bin_c = 0u;
  uint32_t scan = 0u;
  if (tid < 256) {
    bin_c = hp[0][tid] + hp[1][tid] + hp[2][tid] + hp[3][tid] +
            hp[4][tid] + hp[5][tid] + hp[6][tid] + hp[7][tid];
    scan = bin_c;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
      const uint32_t up = __shfl_up_sync(kFullWarp, scan, off);
      if (lane >= off) scan += up;
    }
    if (lane == 31) s_wsum[warp_id] = scan;
  }
  __syncthreads();
  if (warp_id == 0) {
    uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
    uint32_t wi = ws;
#pragma unroll
    for (int32_t off = 1; off < 8; off <<= 1) {
      const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
      if (lane >= off) wi += up;
    }
    if (lane < 8) s_wbase[lane] = wi - ws;
    if (lane == 7) s_total = wi;
  }
  __syncthreads();

  const uint32_t ucount = static_cast<uint32_t>(count);
  if (tid == 0) {
    s_mode = (s_total <= ucount) ? 1u : 0u;
    s_sel_seen = 0u;
    s_tie_seen = 0u;
  }
  if (s_total > ucount && tid < 256) {
    const uint32_t incl = scan + s_wbase[warp_id];
    const uint32_t excl = incl - bin_c;
    if (excl < ucount && incl >= ucount) {
      s_bin0 = static_cast<uint32_t>(tid);
      s_rem0 = ucount - excl;
    }
  }
  __syncthreads();

  if (s_mode == 0u) {
    for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) {
      hp[idx >> 8][idx & 255] = 0u;
    }
    __syncthreads();
    const uint32_t b0 = s_bin0;
    for (int32_t col = tid; col < valid_len; col += kThreads) {
      const uint16_t k16 = s_key[col];
      if (static_cast<uint32_t>(k16 >> 8) == b0) {
        atomicAdd(&hp[h_slot][k16 & 0xFFu], 1u);
      }
    }
    __syncthreads();

    uint32_t bc1 = 0u;
    uint32_t sc1 = 0u;
    if (tid < 256) {
      bc1 = hp[0][tid] + hp[1][tid] + hp[2][tid] + hp[3][tid] +
            hp[4][tid] + hp[5][tid] + hp[6][tid] + hp[7][tid];
      sc1 = bc1;
#pragma unroll
      for (int32_t off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(kFullWarp, sc1, off);
        if (lane >= off) sc1 += up;
      }
      if (lane == 31) s_wsum[warp_id] = sc1;
    }
    __syncthreads();
    if (warp_id == 0) {
      uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
      uint32_t wi = ws;
#pragma unroll
      for (int32_t off = 1; off < 8; off <<= 1) {
        const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
        if (lane >= off) wi += up;
      }
      if (lane < 8) s_wbase[lane] = wi - ws;
    }
    __syncthreads();
    if (tid < 256) {
      const uint32_t rem0 = s_rem0;
      const uint32_t incl = sc1 + s_wbase[warp_id];
      const uint32_t excl = incl - bc1;
      if (excl < rem0 && incl >= rem0) {
        s_thresh16 = (b0 << 8) | static_cast<uint32_t>(tid);
        s_rem1 = rem0 - excl;
      }
    }
    __syncthreads();
  }

  const uint32_t mode = s_mode;
  const uint32_t thresh16 = (mode == 0u) ? s_thresh16 : 0xFFFEu;
  const uint32_t rem1 = (mode == 0u) ? s_rem1 : 0u;

  for (int32_t base = 0; base < valid_len; base += kThreads) {
    const int32_t col = base + tid;
    const uint16_t k16 = (col < valid_len) ? s_key[col] : 0xFFFFu;
    bool pred = false;
    if (mode == 1u) {
      pred = (k16 != 0xFFFFu);
    } else {
      const bool is_strict = (static_cast<uint32_t>(k16) < thresh16);
      const uint32_t cur_tie_seen = s_tie_seen;
      if (cur_tie_seen < rem1) {
        const bool is_tie = (static_cast<uint32_t>(k16) == thresh16);
        const uint32_t wmask_t = __ballot_sync(kFullWarp, is_tie);
        if (__syncthreads_or(wmask_t != 0u)) {
          if (lane == 0) s_wsum[warp_id] = static_cast<uint32_t>(__popc(wmask_t));
          __syncthreads();
          if (warp_id == 0) {
            uint32_t wt = (lane < kWarps) ? s_wsum[lane] : 0u;
            uint32_t wi = wt;
#pragma unroll
            for (int32_t off = 1; off < kWarps; off <<= 1) {
              const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
              if (lane >= off) wi += up;
            }
            if (lane < kWarps) s_wbase[lane] = wi - wt;
            if (lane == kWarps - 1) s_tie_seen = cur_tie_seen + wi;
          }
          __syncthreads();
          const uint32_t tie_rank = cur_tie_seen + s_wbase[warp_id] +
                                    static_cast<uint32_t>(__popc(wmask_t & lane_mask));
          pred = is_strict || (is_tie && tie_rank < rem1);
        } else {
          pred = is_strict;
        }
      } else {
        pred = is_strict;
      }
    }
    const uint32_t wmask_p = __ballot_sync(kFullWarp, pred);
    if (__syncthreads_or(wmask_p != 0u)) {
      const uint32_t cur_sel_seen = s_sel_seen;
      if (lane == 0) s_wsum[warp_id] = static_cast<uint32_t>(__popc(wmask_p));
      __syncthreads();
      if (warp_id == 0) {
        uint32_t wp = (lane < kWarps) ? s_wsum[lane] : 0u;
        uint32_t wi = wp;
#pragma unroll
        for (int32_t off = 1; off < kWarps; off <<= 1) {
          const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
          if (lane >= off) wi += up;
        }
        if (lane < kWarps) s_wbase[lane] = wi - wp;
        if (lane == kWarps - 1) s_sel_seen = cur_sel_seen + wi;
      }
      __syncthreads();
      if (pred) {
        const uint32_t out_pos = cur_sel_seen + s_wbase[warp_id] +
                                 static_cast<uint32_t>(__popc(wmask_p & lane_mask));
        if (out_pos < ucount) {
          out_row[out_pos] = col;
        }
      }
      __syncthreads();
      if (s_sel_seen >= ucount) break;
    }
  }
  const uint32_t final_sel = s_sel_seen;
  for (int32_t i = static_cast<int32_t>(final_sel) + tid; i < count; i += kThreads) {
    out_row[i] = -1;
  }
}

// Wave 9P-2: 1-kernel, 1-read (float4 coalesced), zero-sync nosort SMEM BF16 indexer select!
// Eliminates 2 kernel launches, 2 extra DRAM reads of scores, cross-block atomics, AND
// up to 128 __syncthreads() in w8t's sorted collect loop.
// Wave 9P-2 (Restored proven 256-thread + c4 cand-skip): 1-kernel nosort SMEM BF16 select!
template <typename VisibleT>
__global__ void __launch_bounds__(kThreads) w9p_smem_bf16_nosort_select_kernel(
    const float* __restrict__ scores,
    const bool* __restrict__ cand,
    const VisibleT* __restrict__ visible,
    int32_t* __restrict__ output,
    int32_t width,
    int32_t count,
    int32_t pos_ratio) {
  constexpr int32_t kMaxSmemWidth = 16384;
  __shared__ uint16_t s_key[kMaxSmemWidth];
  __shared__ uint32_t hp[8][256];
  __shared__ uint32_t s_wsum[kWarps];
  __shared__ uint32_t s_wbase[kWarps];
  __shared__ uint32_t s_total;
  __shared__ uint32_t s_bin0;
  __shared__ uint32_t s_rem0;
  __shared__ uint32_t s_thresh16;
  __shared__ uint32_t s_rem1;
  __shared__ uint32_t s_mode;
  __shared__ uint32_t s_sel_seen;
  __shared__ uint32_t s_tie_seen;

  const int32_t q = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);

  const float* s_row = scores + static_cast<int64_t>(q) * width;
  const bool* c_row = (cand != nullptr) ? (cand + static_cast<int64_t>(q) * width) : nullptr;
  int32_t* out_row = output + static_cast<int64_t>(q) * count;

  int64_t vis64 = static_cast<int64_t>(visible[q]);
  if (pos_ratio > 0) vis64 = (vis64 + 1) / pos_ratio;
  if (vis64 < 0) vis64 = 0;
  if (vis64 > width) vis64 = width;
  const int32_t valid_len = static_cast<int32_t>(vis64);

  for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) {
    hp[idx >> 8][idx & 255] = 0u;
  }
  __syncthreads();

  const int32_t h_slot = warp_id & 7;
  if (c_row == nullptr && ((reinterpret_cast<uintptr_t>(s_row) & 15u) == 0u)) {
    const int32_t vec4_len = valid_len >> 2;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s_row);
    uint2* __restrict__ sk4 = reinterpret_cast<uint2*>(s_key);
    for (int32_t i = tid; i < vec4_len; i += kThreads) {
      const float4 v = __ldg(s4 + i);
      const uint16_t k0 = w8q_float_to_desc16(v.x);
      const uint16_t k1 = w8q_float_to_desc16(v.y);
      const uint16_t k2 = w8q_float_to_desc16(v.z);
      const uint16_t k3 = w8q_float_to_desc16(v.w);
      sk4[i] = make_uint2(
          static_cast<uint32_t>(k0) | (static_cast<uint32_t>(k1) << 16),
          static_cast<uint32_t>(k2) | (static_cast<uint32_t>(k3) << 16));
      if (k0 != 0xFFFFu) atomicAdd(&hp[h_slot][k0 >> 8], 1u);
      if (k1 != 0xFFFFu) atomicAdd(&hp[h_slot][k1 >> 8], 1u);
      if (k2 != 0xFFFFu) atomicAdd(&hp[h_slot][k2 >> 8], 1u);
      if (k3 != 0xFFFFu) atomicAdd(&hp[h_slot][k3 >> 8], 1u);
    }
    const int32_t tail_col = (vec4_len << 2) + tid;
    if (tail_col < valid_len) {
      const uint16_t k16 = w8q_float_to_desc16(s_row[tail_col]);
      s_key[tail_col] = k16;
      if (k16 != 0xFFFFu) atomicAdd(&hp[h_slot][k16 >> 8], 1u);
    }
  } else if (c_row == nullptr) {
    for (int32_t col = tid; col < valid_len; col += kThreads) {
      const uint16_t k16 = w8q_float_to_desc16(s_row[col]);
      s_key[col] = k16;
      if (k16 != 0xFFFFu) atomicAdd(&hp[h_slot][k16 >> 8], 1u);
    }
  } else {
    for (int32_t col = tid; col < valid_len; col += kThreads) {
      uint16_t k16 = 0xFFFFu;
      if (c_row[col]) {
        k16 = w8q_float_to_desc16(s_row[col]);
        if (k16 != 0xFFFFu) atomicAdd(&hp[h_slot][k16 >> 8], 1u);
      }
      s_key[col] = k16;
    }
  }
  __syncthreads();

  uint32_t bin_c = 0u;
  uint32_t scan = 0u;
  if (tid < 256) {
    bin_c = hp[0][tid] + hp[1][tid] + hp[2][tid] + hp[3][tid] +
            hp[4][tid] + hp[5][tid] + hp[6][tid] + hp[7][tid];
    scan = bin_c;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
      const uint32_t up = __shfl_up_sync(kFullWarp, scan, off);
      if (lane >= off) scan += up;
    }
    if (lane == 31) s_wsum[warp_id] = scan;
  }
  __syncthreads();
  if (warp_id == 0) {
    uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
    uint32_t wi = ws;
#pragma unroll
    for (int32_t off = 1; off < 8; off <<= 1) {
      const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
      if (lane >= off) wi += up;
    }
    if (lane < 8) s_wbase[lane] = wi - ws;
    if (lane == 7) s_total = wi;
  }
  __syncthreads();

  const uint32_t ucount = static_cast<uint32_t>(count);
  if (tid == 0) {
    s_mode = (s_total <= ucount) ? 1u : 0u;
    s_sel_seen = 0u;
    s_tie_seen = 0u;
    s_thresh16 = 0xFFFEu;
    s_rem1 = 0u;
  }
  __syncthreads();
  if (tid < 256 && s_total > ucount) {
    const uint32_t incl = scan + s_wbase[warp_id];
    const uint32_t excl = incl - bin_c;
    if (excl < ucount && incl >= ucount) {
      const uint32_t rem0 = ucount - excl;
      s_bin0 = static_cast<uint32_t>(tid);
      s_rem0 = rem0;
      if (bin_c == rem0) {
        s_thresh16 = (static_cast<uint32_t>(tid) << 8) | 0xFFu;
        s_mode = 2u;
      }
    }
  }
  __syncthreads();

  if (s_mode == 0u) {
    for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) {
      hp[idx >> 8][idx & 255] = 0u;
    }
    __syncthreads();
    const uint32_t b0 = s_bin0;
    const int32_t vec4_len = valid_len >> 2;
    const uint2* __restrict__ sk4 = reinterpret_cast<const uint2*>(s_key);
    for (int32_t i = tid; i < vec4_len; i += kThreads) {
      const uint2 p = sk4[i];
      const uint32_t k0 = p.x & 0xFFFFu;
      const uint32_t k1 = p.x >> 16;
      const uint32_t k2 = p.y & 0xFFFFu;
      const uint32_t k3 = p.y >> 16;
      if ((k0 >> 8) == b0) atomicAdd(&hp[h_slot][k0 & 0xFFu], 1u);
      if ((k1 >> 8) == b0) atomicAdd(&hp[h_slot][k1 & 0xFFu], 1u);
      if ((k2 >> 8) == b0) atomicAdd(&hp[h_slot][k2 & 0xFFu], 1u);
      if ((k3 >> 8) == b0) atomicAdd(&hp[h_slot][k3 & 0xFFu], 1u);
    }
    const int32_t tail_col = (vec4_len << 2) + tid;
    if (tail_col < valid_len) {
      const uint32_t k16 = s_key[tail_col];
      if ((k16 >> 8) == b0) atomicAdd(&hp[h_slot][k16 & 0xFFu], 1u);
    }
    __syncthreads();

    uint32_t bc1 = 0u;
    uint32_t sc1 = 0u;
    if (tid < 256) {
      bc1 = hp[0][tid] + hp[1][tid] + hp[2][tid] + hp[3][tid] +
            hp[4][tid] + hp[5][tid] + hp[6][tid] + hp[7][tid];
      sc1 = bc1;
#pragma unroll
      for (int32_t off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(kFullWarp, sc1, off);
        if (lane >= off) sc1 += up;
      }
      if (lane == 31) s_wsum[warp_id] = sc1;
    }
    __syncthreads();
    if (warp_id == 0) {
      uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
      uint32_t wi = ws;
#pragma unroll
      for (int32_t off = 1; off < 8; off <<= 1) {
        const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
        if (lane >= off) wi += up;
      }
      if (lane < 8) s_wbase[lane] = wi - ws;
    }
    __syncthreads();
    if (tid < 256) {
      const uint32_t rem0 = s_rem0;
      const uint32_t incl = sc1 + s_wbase[warp_id];
      const uint32_t excl = incl - bc1;
      if (excl < rem0 && incl >= rem0) {
        const uint32_t rem1 = rem0 - excl;
        s_thresh16 = (b0 << 8) | static_cast<uint32_t>(tid);
        s_rem1 = rem1;
        if (bc1 == rem1) {
          s_mode = 2u;
        }
      }
    }
    __syncthreads();
  }

  const uint32_t mode = s_mode;
  const uint32_t thresh16 = s_thresh16;
  const uint32_t rem1 = s_rem1;

  for (int32_t base = 0; base < valid_len; base += kThreads) {
    const int32_t col = base + tid;
    bool pred = false;
    if (col < valid_len) {
      const uint32_t k16 = s_key[col];
      if (mode == 1u) {
        pred = (k16 != 0xFFFFu);
      } else if (mode == 2u) {
        pred = (k16 <= thresh16);
      } else {
        pred = (k16 < thresh16);
      }
    }
    const uint32_t wm = __ballot_sync(kFullWarp, pred);
    uint32_t wbase = 0u;
    if (lane == 0 && wm != 0u) {
      wbase = atomicAdd(&s_sel_seen, static_cast<uint32_t>(__popc(wm)));
    }
    wbase = __shfl_sync(kFullWarp, wbase, 0);
    if (pred) {
      const uint32_t out_pos = wbase + static_cast<uint32_t>(__popc(wm & lane_mask));
      if (out_pos < ucount) {
        out_row[out_pos] = col;
      }
    }
  }
  __syncthreads();

  if (mode == 0u && rem1 > 0u) {
    const uint32_t strict_total = s_sel_seen;
    for (int32_t base = 0; base < valid_len; base += kThreads) {
      const uint32_t cur_tie_seen = s_tie_seen;
      if (cur_tie_seen >= rem1) break;
      const int32_t col = base + tid;
      const bool is_tie =
          (col < valid_len) && (static_cast<uint32_t>(s_key[col]) == thresh16);
      const uint32_t wmask_t = __ballot_sync(kFullWarp, is_tie);
      if (lane == 0) s_wsum[warp_id] = static_cast<uint32_t>(__popc(wmask_t));
      __syncthreads();
      if (warp_id == 0) {
        uint32_t wt = (lane < kWarps) ? s_wsum[lane] : 0u;
        uint32_t wi = wt;
#pragma unroll
        for (int32_t off = 1; off < kWarps; off <<= 1) {
          const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
          if (lane >= off) wi += up;
        }
        if (lane < kWarps) s_wbase[lane] = wi - wt;
        if (lane == kWarps - 1) s_tie_seen = cur_tie_seen + wi;
      }
      __syncthreads();
      if (is_tie) {
        const uint32_t tie_rank = cur_tie_seen + s_wbase[warp_id] +
                                  static_cast<uint32_t>(__popc(wmask_t & lane_mask));
        if (tie_rank < rem1) {
          const uint32_t out_pos = strict_total + tie_rank;
          if (out_pos < ucount) {
            out_row[out_pos] = col;
          }
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const uint32_t added = (s_tie_seen < rem1) ? s_tie_seen : rem1;
      s_sel_seen = strict_total + added;
    }
    __syncthreads();
  }

  const uint32_t final_sel = s_sel_seen;
  for (int32_t i = static_cast<int32_t>(final_sel) + tid; i < count; i += kThreads) {
    out_row[i] = -1;
  }
}


// Wave 9Y: 1024-thread, 16-bank zero-contention + thread-local 0x7F zero-ballot,
// 1-kernel dynamic-SMEM BIT0-exact nosort BF16 select supporting width <= 32768!
template <typename VisibleT>
__global__ void __launch_bounds__(1024) w9y_smem_sel_1024_u32_kernel(
    const float* __restrict__ scores,
    const bool* __restrict__ cand,
    const VisibleT* __restrict__ visible,
    int32_t* __restrict__ output,
    int32_t width,
    int32_t count,
    int32_t pos_ratio) {
  constexpr int32_t kT = 1024;
  extern __shared__ uint16_t s_key[];
  __shared__ uint32_t hp[16][256];
  __shared__ uint32_t s_wsum[32];
  __shared__ uint32_t s_wbase[32];
  __shared__ uint32_t s_total, s_bin0, s_rem0, s_thresh16, s_rem1, s_mode, s_sel_seen, s_tie_seen;

  const int32_t q = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const uint32_t lmask = (lane == 0) ? 0u : ((1u << lane) - 1u);

  const float* s_row = scores + static_cast<int64_t>(q) * width;
  const uint8_t* c_row = (cand != nullptr)
      ? (reinterpret_cast<const uint8_t*>(cand) + static_cast<int64_t>(q) * width)
      : nullptr;
  int32_t* out_row = output + static_cast<int64_t>(q) * count;

  int64_t vis64 = static_cast<int64_t>(visible[q]);
  if (pos_ratio > 0) vis64 = (vis64 + 1) / pos_ratio;
  if (vis64 < 0) vis64 = 0;
  if (vis64 > width) vis64 = width;
  const int32_t valid_len = static_cast<int32_t>(vis64);

  for (int32_t idx = tid; idx < 16 * 256; idx += kT) {
    hp[idx >> 8][idx & 255] = 0u;
  }
  __syncthreads();

  const int32_t hs = wid & 15;
  uint32_t my_zcnt = 0u;
  if (c_row == nullptr && ((reinterpret_cast<uintptr_t>(s_row) & 15u) == 0u)) {
    const int32_t v4 = valid_len >> 2;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s_row);
    uint2* __restrict__ sk4 = reinterpret_cast<uint2*>(s_key);
    for (int32_t i = tid; i < v4; i += kT) {
      const float4 v = __ldg(s4 + i);
      const uint16_t k0 = w8q_float_to_desc16(v.x);
      const uint16_t k1 = w8q_float_to_desc16(v.y);
      const uint16_t k2 = w8q_float_to_desc16(v.z);
      const uint16_t k3 = w8q_float_to_desc16(v.w);
      sk4[i] = make_uint2(
          static_cast<uint32_t>(k0) | (static_cast<uint32_t>(k1) << 16),
          static_cast<uint32_t>(k2) | (static_cast<uint32_t>(k3) << 16));
      if (k0 != 0xFFFFu) { uint32_t b = k0 >> 8; if (b == 0x7Fu) ++my_zcnt; else atomicAdd(&hp[hs][b], 1u); }
      if (k1 != 0xFFFFu) { uint32_t b = k1 >> 8; if (b == 0x7Fu) ++my_zcnt; else atomicAdd(&hp[hs][b], 1u); }
      if (k2 != 0xFFFFu) { uint32_t b = k2 >> 8; if (b == 0x7Fu) ++my_zcnt; else atomicAdd(&hp[hs][b], 1u); }
      if (k3 != 0xFFFFu) { uint32_t b = k3 >> 8; if (b == 0x7Fu) ++my_zcnt; else atomicAdd(&hp[hs][b], 1u); }
    }
    const int32_t tc = (v4 << 2) + tid;
    if (tc < valid_len) {
      const uint16_t k16 = w8q_float_to_desc16(s_row[tc]);
      s_key[tc] = k16;
      if (k16 != 0xFFFFu) { uint32_t b = k16 >> 8; if (b == 0x7Fu) ++my_zcnt; else atomicAdd(&hp[hs][b], 1u); }
    }
  } else if (c_row == nullptr) {
    for (int32_t col = tid; col < valid_len; col += kT) {
      const uint16_t k16 = w8q_float_to_desc16(s_row[col]);
      s_key[col] = k16;
      if (k16 != 0xFFFFu) { uint32_t b = k16 >> 8; if (b == 0x7Fu) ++my_zcnt; else atomicAdd(&hp[hs][b], 1u); }
    }
  } else if (((reinterpret_cast<uintptr_t>(c_row) & 3u) == 0u) &&
             ((reinterpret_cast<uintptr_t>(s_row) & 15u) == 0u)) {
    const int32_t v4 = valid_len >> 2;
    const uint32_t* __restrict__ c4 = reinterpret_cast<const uint32_t*>(c_row);
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s_row);
    uint2* __restrict__ sk4 = reinterpret_cast<uint2*>(s_key);
    for (int32_t i = tid; i < v4; i += kT) {
      const uint32_t cm = __ldg(c4 + i);
      if (cm == 0u) { sk4[i] = make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu); continue; }
      const float4 v = __ldg(s4 + i);
      const uint16_t k0 = (cm & 0x000000FFu) ? w8q_float_to_desc16(v.x) : 0xFFFFu;
      const uint16_t k1 = (cm & 0x0000FF00u) ? w8q_float_to_desc16(v.y) : 0xFFFFu;
      const uint16_t k2 = (cm & 0x00FF0000u) ? w8q_float_to_desc16(v.z) : 0xFFFFu;
      const uint16_t k3 = (cm & 0xFF000000u) ? w8q_float_to_desc16(v.w) : 0xFFFFu;
      sk4[i] = make_uint2(
          static_cast<uint32_t>(k0) | (static_cast<uint32_t>(k1) << 16),
          static_cast<uint32_t>(k2) | (static_cast<uint32_t>(k3) << 16));
      if (k0 != 0xFFFFu) { uint32_t b = k0 >> 8; if (b == 0x7Fu) ++my_zcnt; else atomicAdd(&hp[hs][b], 1u); }
      if (k1 != 0xFFFFu) { uint32_t b = k1 >> 8; if (b == 0x7Fu) ++my_zcnt; else atomicAdd(&hp[hs][b], 1u); }
      if (k2 != 0xFFFFu) { uint32_t b = k2 >> 8; if (b == 0x7Fu) ++my_zcnt; else atomicAdd(&hp[hs][b], 1u); }
      if (k3 != 0xFFFFu) { uint32_t b = k3 >> 8; if (b == 0x7Fu) ++my_zcnt; else atomicAdd(&hp[hs][b], 1u); }
    }
    const int32_t tc = (v4 << 2) + tid;
    if (tc < valid_len) {
      uint16_t k16 = 0xFFFFu;
      if (c_row[tc]) {
        k16 = w8q_float_to_desc16(s_row[tc]);
        if (k16 != 0xFFFFu) { uint32_t b = k16 >> 8; if (b == 0x7Fu) ++my_zcnt; else atomicAdd(&hp[hs][b], 1u); }
      }
      s_key[tc] = k16;
    }
  } else {
    for (int32_t col = tid; col < valid_len; col += kT) {
      uint16_t k16 = 0xFFFFu;
      if (c_row[col]) {
        k16 = w8q_float_to_desc16(s_row[col]);
        if (k16 != 0xFFFFu) { uint32_t b = k16 >> 8; if (b == 0x7Fu) ++my_zcnt; else atomicAdd(&hp[hs][b], 1u); }
      }
      s_key[col] = k16;
    }
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) my_zcnt += __shfl_down_sync(kFullWarp, my_zcnt, off);
  if (lane == 0 && my_zcnt > 0u) atomicAdd(&hp[hs][0x7F], my_zcnt);
  __syncthreads();

  uint32_t bin_c = 0u, scan = 0u;
  if (tid < 256) {
    uint32_t s = 0u;
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) s += hp[j][tid];
    bin_c = s;
    scan = bin_c;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
      const uint32_t up = __shfl_up_sync(kFullWarp, scan, off);
      if (lane >= off) scan += up;
    }
    if (lane == 31) s_wsum[wid] = scan;
  }
  __syncthreads();
  if (wid == 0) {
    const uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
    uint32_t wi = ws;
#pragma unroll
    for (int32_t off = 1; off < 8; off <<= 1) {
      const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
      if (lane >= off) wi += up;
    }
    if (lane < 8) s_wbase[lane] = wi - ws;
    if (lane == 7) s_total = wi;
  }
  __syncthreads();

  const uint32_t ucount = static_cast<uint32_t>(count);
  if (tid == 0) {
    s_mode = (s_total <= ucount) ? 1u : 0u;
    s_sel_seen = 0u; s_tie_seen = 0u; s_thresh16 = 0xFFFEu; s_rem1 = 0u;
  }
  __syncthreads();
  if (tid < 256 && s_total > ucount) {
    const uint32_t incl = scan + s_wbase[wid];
    const uint32_t excl = incl - bin_c;
    if (excl < ucount && incl >= ucount) {
      const uint32_t rem0 = ucount - excl;
      s_bin0 = static_cast<uint32_t>(tid);
      s_rem0 = rem0;
      if (bin_c == rem0) {
        s_thresh16 = (tid == 255) ? 0xFFFEu : ((static_cast<uint32_t>(tid) << 8) | 0xFFu);
        s_mode = 2u;
      }
    }
  }
  __syncthreads();

  if (s_mode == 0u) {
    for (int32_t idx = tid; idx < 16 * 256; idx += kT) hp[idx >> 8][idx & 255] = 0u;
    __syncthreads();
    const uint32_t b0 = s_bin0;
    const int32_t v4 = valid_len >> 2;
    const uint2* __restrict__ sk4 = reinterpret_cast<const uint2*>(s_key);
    for (int32_t i = tid; i < v4; i += kT) {
      const uint2 p = sk4[i];
      const uint32_t k0 = p.x & 0xFFFFu, k1 = p.x >> 16, k2 = p.y & 0xFFFFu, k3 = p.y >> 16;
      if (k0 != 0xFFFFu && (k0 >> 8) == b0) atomicAdd(&hp[hs][k0 & 0xFFu], 1u);
      if (k1 != 0xFFFFu && (k1 >> 8) == b0) atomicAdd(&hp[hs][k1 & 0xFFu], 1u);
      if (k2 != 0xFFFFu && (k2 >> 8) == b0) atomicAdd(&hp[hs][k2 & 0xFFu], 1u);
      if (k3 != 0xFFFFu && (k3 >> 8) == b0) atomicAdd(&hp[hs][k3 & 0xFFu], 1u);
    }
    const int32_t tc = (v4 << 2) + tid;
    if (tc < valid_len) {
      const uint32_t k16 = s_key[tc];
      if (k16 != 0xFFFFu && (k16 >> 8) == b0) atomicAdd(&hp[hs][k16 & 0xFFu], 1u);
    }
    __syncthreads();
    uint32_t bc1 = 0u, sc1 = 0u;
    if (tid < 256) {
      uint32_t s = 0u;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) s += hp[j][tid];
      bc1 = s; sc1 = bc1;
#pragma unroll
      for (int32_t off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(kFullWarp, sc1, off);
        if (lane >= off) sc1 += up;
      }
      if (lane == 31) s_wsum[wid] = sc1;
    }
    __syncthreads();
    if (wid == 0) {
      const uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
      uint32_t wi = ws;
#pragma unroll
      for (int32_t off = 1; off < 8; off <<= 1) {
        const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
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
        const uint32_t rem1 = rem0 - excl;
        s_thresh16 = (b0 << 8) | static_cast<uint32_t>(tid);
        s_rem1 = rem1;
        if (bc1 == rem1) s_mode = 2u;
      }
    }
    __syncthreads();
  }

  // Deterministic single-pass strictly-ascending-index collection (zero atomicAdd, zero sort needed!).
  const uint32_t mode = s_mode, thresh16 = s_thresh16, rem1 = s_rem1;
  for (int32_t base = 0; base < valid_len; base += kT) {
    const uint32_t cur_sel = s_sel_seen;
    if (mode != 1u && cur_sel >= ucount) break;
    const uint32_t cur_tie = s_tie_seen;
    const int32_t col = base + tid;
    bool is_strict = false;
    bool is_tie = false;
    if (col < valid_len) {
      const uint32_t k16 = s_key[col];
      is_strict = (mode == 1u)
          ? (k16 != 0xFFFFu)
          : ((mode == 2u) ? (k16 != 0xFFFFu && k16 <= thresh16) : (k16 < thresh16));
      is_tie = (mode == 0u) && (cur_tie < rem1) && (k16 == thresh16);
    }
    bool take = is_strict;
    if (mode == 0u && cur_tie < rem1) {
      const uint32_t wmt = __ballot_sync(kFullWarp, is_tie);
      if (lane == 0) s_wsum[wid] = static_cast<uint32_t>(__popc(wmt));
      __syncthreads();
      if (wid == 0) {
        const uint32_t wt = s_wsum[lane];
        uint32_t wi = wt;
#pragma unroll
        for (int32_t off = 1; off < 32; off <<= 1) {
          const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
          if (lane >= off) wi += up;
        }
        s_wbase[lane] = wi - wt;
        if (lane == 31) s_tie_seen = cur_tie + wi;
      }
      __syncthreads();
      if (is_tie) {
        const uint32_t tr = cur_tie + s_wbase[wid] + static_cast<uint32_t>(__popc(wmt & lmask));
        if (tr < rem1) take = true;
      }
      __syncthreads();
    }
    const uint32_t wms = __ballot_sync(kFullWarp, take);
    if (lane == 0) s_wsum[wid] = static_cast<uint32_t>(__popc(wms));
    __syncthreads();
    if (wid == 0) {
      const uint32_t ws = s_wsum[lane];
      uint32_t wi = ws;
#pragma unroll
      for (int32_t off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
        if (lane >= off) wi += up;
      }
      s_wbase[lane] = wi - ws;
      if (lane == 31) s_sel_seen = cur_sel + wi;
    }
    __syncthreads();
    if (take) {
      const uint32_t out_pos = cur_sel + s_wbase[wid] + static_cast<uint32_t>(__popc(wms & lmask));
      if (out_pos < ucount) out_row[out_pos] = col;
    }
    __syncthreads();
  }

  const uint32_t final_sel = s_sel_seen;
  for (int32_t i = static_cast<int32_t>(final_sel) + tid; i < count; i += kT) {
    out_row[i] = -1;
  }
}

// Wave 9T: Multi-Block (8 blocks/query) BF16 Nosort Select for width > 16384 (58-80us vs 106-110us!)
struct W9tMb8State {
  uint32_t mode;
  uint32_t bin0;
  uint32_t rem0;
  uint32_t thresh16;
  uint32_t rem1;
  uint32_t done0;
  uint32_t done1;
  uint32_t sel_seen;
  uint32_t tie_seen;
};

constexpr int32_t kW9tMb = 8;

template <typename VisibleT>
__global__ void __launch_bounds__(kThreads) w9t_mb8_p0_kernel(
    const float* __restrict__ scores,
    const bool* __restrict__ cand,
    const VisibleT* __restrict__ visible,
    uint16_t* __restrict__ keys_g,
    uint32_t* __restrict__ part_h0,
    W9tMb8State* __restrict__ st,
    int32_t width,
    int32_t count,
    int32_t pos_ratio) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;

  int64_t vis64 = static_cast<int64_t>(visible[q]);
  if (pos_ratio > 0) vis64 = (vis64 + 1) / pos_ratio;
  if (vis64 < 0) vis64 = 0;
  if (vis64 > width) vis64 = width;
  const int32_t valid_len = static_cast<int32_t>(vis64);

  const int32_t vec4_tot = (valid_len + 3) >> 2;
  const int32_t vchunk = (vec4_tot + kW9tMb - 1) / kW9tMb;
  const int32_t v0 = b * vchunk;
  const int32_t v1 = min(vec4_tot, v0 + vchunk);
  const int32_t c0 = v0 << 2;
  const int32_t c1 = min(valid_len, v1 << 2);
  const int32_t full_v1 = min(v1, valid_len >> 2);

  __shared__ uint32_t hp[8][256];
  __shared__ uint32_t s_wsum[8];
  __shared__ uint32_t s_wbase[8];
  __shared__ uint32_t s_is_last;
  for (int32_t i = tid; i < 8 * 256; i += kThreads) hp[i >> 8][i & 255] = 0u;
  __syncthreads();

  const float* s_row = scores + static_cast<int64_t>(q) * width;
  const bool* c_row = cand ? (cand + static_cast<int64_t>(q) * width) : nullptr;
  uint16_t* k_row = keys_g + static_cast<int64_t>(q) * width;

  if (c_row == nullptr && ((reinterpret_cast<uintptr_t>(s_row) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(k_row) & 7u) == 0u)) {
    const float4* s4 = reinterpret_cast<const float4*>(s_row);
    uint2* k4 = reinterpret_cast<uint2*>(k_row);
    for (int32_t i = v0 + tid; i < full_v1; i += kThreads) {
      const float4 v = __ldg(s4 + i);
      const uint16_t k0 = w8q_float_to_desc16(v.x), k1 = w8q_float_to_desc16(v.y);
      const uint16_t k2 = w8q_float_to_desc16(v.z), k3 = w8q_float_to_desc16(v.w);
      k4[i] = make_uint2(uint32_t(k0) | (uint32_t(k1) << 16), uint32_t(k2) | (uint32_t(k3) << 16));
      if (k0 != 0xFFFFu) atomicAdd(&hp[warp_id][k0 >> 8], 1u);
      if (k1 != 0xFFFFu) atomicAdd(&hp[warp_id][k1 >> 8], 1u);
      if (k2 != 0xFFFFu) atomicAdd(&hp[warp_id][k2 >> 8], 1u);
      if (k3 != 0xFFFFu) atomicAdd(&hp[warp_id][k3 >> 8], 1u);
    }
    const int32_t tail0 = full_v1 << 2;
    if (tail0 < c1 && tail0 + tid < c1) {
      const uint16_t k16 = w8q_float_to_desc16(s_row[tail0 + tid]);
      k_row[tail0 + tid] = k16;
      if (k16 != 0xFFFFu) atomicAdd(&hp[warp_id][k16 >> 8], 1u);
    }
  } else if (c_row != nullptr && ((reinterpret_cast<uintptr_t>(s_row) & 15u) == 0u) &&
             ((reinterpret_cast<uintptr_t>(c_row) & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(k_row) & 7u) == 0u)) {
    const float4* s4 = reinterpret_cast<const float4*>(s_row);
    const uint32_t* c4 = reinterpret_cast<const uint32_t*>(c_row);
    uint2* k4 = reinterpret_cast<uint2*>(k_row);
    for (int32_t i = v0 + tid; i < full_v1; i += kThreads) {
      const uint32_t cm = __ldg(c4 + i);
      if (cm == 0u) {
        k4[i] = make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
        continue;
      }
      const float4 v = __ldg(s4 + i);
      const uint16_t k0 = (cm & 0x000000FFu) ? w8q_float_to_desc16(v.x) : 0xFFFFu;
      const uint16_t k1 = (cm & 0x0000FF00u) ? w8q_float_to_desc16(v.y) : 0xFFFFu;
      const uint16_t k2 = (cm & 0x00FF0000u) ? w8q_float_to_desc16(v.z) : 0xFFFFu;
      const uint16_t k3 = (cm & 0xFF000000u) ? w8q_float_to_desc16(v.w) : 0xFFFFu;
      k4[i] = make_uint2(uint32_t(k0) | (uint32_t(k1) << 16), uint32_t(k2) | (uint32_t(k3) << 16));
      if (k0 != 0xFFFFu) atomicAdd(&hp[warp_id][k0 >> 8], 1u);
      if (k1 != 0xFFFFu) atomicAdd(&hp[warp_id][k1 >> 8], 1u);
      if (k2 != 0xFFFFu) atomicAdd(&hp[warp_id][k2 >> 8], 1u);
      if (k3 != 0xFFFFu) atomicAdd(&hp[warp_id][k3 >> 8], 1u);
    }
    const int32_t tail0 = full_v1 << 2;
    if (tail0 < c1 && tail0 + tid < c1) {
      uint16_t k16 = 0xFFFFu;
      if (c_row[tail0 + tid]) {
        k16 = w8q_float_to_desc16(s_row[tail0 + tid]);
        if (k16 != 0xFFFFu) atomicAdd(&hp[warp_id][k16 >> 8], 1u);
      }
      k_row[tail0 + tid] = k16;
    }
  } else {
    for (int32_t col = c0 + tid; col < c1; col += kThreads) {
      uint16_t k16 = 0xFFFFu;
      if (!c_row || c_row[col]) {
        k16 = w8q_float_to_desc16(s_row[col]);
        if (k16 != 0xFFFFu) atomicAdd(&hp[warp_id][k16 >> 8], 1u);
      }
      k_row[col] = k16;
    }
  }
  __syncthreads();

  uint32_t* ph = part_h0 + (q * kW9tMb + b) * 256;
  ph[tid] = hp[0][tid] + hp[1][tid] + hp[2][tid] + hp[3][tid] +
            hp[4][tid] + hp[5][tid] + hp[6][tid] + hp[7][tid];
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    const uint32_t prev = atomicAdd(&st[q].done0, 1u);
    s_is_last = (prev == static_cast<uint32_t>(kW9tMb - 1)) ? 1u : 0u;
  }
  __syncthreads();
  if (!s_is_last) return;

  uint32_t bin_c = 0u;
  const uint32_t* base_h = part_h0 + q * kW9tMb * 256;
#pragma unroll
  for (int32_t k = 0; k < kW9tMb; ++k) bin_c += base_h[k * 256 + tid];
  uint32_t scan = bin_c;
#pragma unroll
  for (int32_t off = 1; off < 32; off <<= 1) {
    const uint32_t up = __shfl_up_sync(kFullWarp, scan, off);
    if (lane >= off) scan += up;
  }
  if (lane == 31) s_wsum[warp_id] = scan;
  __syncthreads();
  if (warp_id == 0) {
    uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
    uint32_t wi = ws;
#pragma unroll
    for (int32_t off = 1; off < 8; off <<= 1) {
      const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
      if (lane >= off) wi += up;
    }
    if (lane < 8) s_wbase[lane] = wi - ws;
    if (lane == 7) {
      st[q].mode = (wi <= static_cast<uint32_t>(count)) ? 1u : 0u;
      st[q].thresh16 = 0xFFFEu;
      st[q].rem1 = 0u;
      st[q].done0 = 0u;
      st[q].done1 = 0u;
      st[q].sel_seen = 0u;
      st[q].tie_seen = 0u;
    }
  }
  __syncthreads();
  if (st[q].mode == 0u) {
    const uint32_t ucount = static_cast<uint32_t>(count);
    const uint32_t incl = scan + s_wbase[warp_id];
    const uint32_t excl = incl - bin_c;
    if (excl < ucount && incl >= ucount) {
      const uint32_t rem0 = ucount - excl;
      st[q].bin0 = static_cast<uint32_t>(tid);
      st[q].rem0 = rem0;
      if (bin_c == rem0) {
        st[q].thresh16 = (static_cast<uint32_t>(tid) << 8) | 0xFFu;
        st[q].mode = 2u;
      }
    }
  }
}

template <typename VisibleT>
__global__ void __launch_bounds__(kThreads) w9t_mb8_p1_kernel(
    const uint16_t* __restrict__ keys_g,
    const VisibleT* __restrict__ visible,
    uint32_t* __restrict__ part_h1,
    W9tMb8State* __restrict__ st,
    int32_t width,
    int32_t pos_ratio) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  if (st[q].mode != 0u) return;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;

  int64_t vis64 = static_cast<int64_t>(visible[q]);
  if (pos_ratio > 0) vis64 = (vis64 + 1) / pos_ratio;
  if (vis64 < 0) vis64 = 0;
  if (vis64 > width) vis64 = width;
  const int32_t valid_len = static_cast<int32_t>(vis64);
  const int32_t vec4_tot = (valid_len + 3) >> 2;
  const int32_t vchunk = (vec4_tot + kW9tMb - 1) / kW9tMb;
  const int32_t v0 = b * vchunk;
  const int32_t v1 = min(vec4_tot, v0 + vchunk);
  const int32_t full_v1 = min(v1, valid_len >> 2);
  const int32_t c1 = min(valid_len, v1 << 2);

  __shared__ uint32_t hp[8][256];
  __shared__ uint32_t s_wsum[8];
  __shared__ uint32_t s_wbase[8];
  __shared__ uint32_t s_is_last;
  for (int32_t i = tid; i < 8 * 256; i += kThreads) hp[i >> 8][i & 255] = 0u;
  __syncthreads();

  const uint32_t b0 = st[q].bin0;
  const uint16_t* k_row = keys_g + static_cast<int64_t>(q) * width;
  if ((reinterpret_cast<uintptr_t>(k_row) & 7u) == 0u) {
    const uint2* k4 = reinterpret_cast<const uint2*>(k_row);
    for (int32_t i = v0 + tid; i < full_v1; i += kThreads) {
      const uint2 p = __ldg(k4 + i);
      const uint32_t k0 = p.x & 0xFFFFu, k1 = p.x >> 16, k2 = p.y & 0xFFFFu, k3 = p.y >> 16;
      if ((k0 >> 8) == b0) atomicAdd(&hp[warp_id][k0 & 0xFFu], 1u);
      if ((k1 >> 8) == b0) atomicAdd(&hp[warp_id][k1 & 0xFFu], 1u);
      if ((k2 >> 8) == b0) atomicAdd(&hp[warp_id][k2 & 0xFFu], 1u);
      if ((k3 >> 8) == b0) atomicAdd(&hp[warp_id][k3 & 0xFFu], 1u);
    }
    const int32_t tail0 = full_v1 << 2;
    if (tail0 < c1 && tail0 + tid < c1) {
      const uint32_t k16 = k_row[tail0 + tid];
      if ((k16 >> 8) == b0) atomicAdd(&hp[warp_id][k16 & 0xFFu], 1u);
    }
  } else {
    for (int32_t col = (v0 << 2) + tid; col < c1; col += kThreads) {
      const uint32_t k16 = k_row[col];
      if ((k16 >> 8) == b0) atomicAdd(&hp[warp_id][k16 & 0xFFu], 1u);
    }
  }
  __syncthreads();

  uint32_t* ph = part_h1 + (q * kW9tMb + b) * 256;
  ph[tid] = hp[0][tid] + hp[1][tid] + hp[2][tid] + hp[3][tid] +
            hp[4][tid] + hp[5][tid] + hp[6][tid] + hp[7][tid];
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    const uint32_t prev = atomicAdd(&st[q].done1, 1u);
    s_is_last = (prev == static_cast<uint32_t>(kW9tMb - 1)) ? 1u : 0u;
  }
  __syncthreads();
  if (!s_is_last) return;

  uint32_t bc1 = 0u;
  const uint32_t* base_h = part_h1 + q * kW9tMb * 256;
#pragma unroll
  for (int32_t k = 0; k < kW9tMb; ++k) bc1 += base_h[k * 256 + tid];
  uint32_t sc1 = bc1;
#pragma unroll
  for (int32_t off = 1; off < 32; off <<= 1) {
    const uint32_t up = __shfl_up_sync(kFullWarp, sc1, off);
    if (lane >= off) sc1 += up;
  }
  if (lane == 31) s_wsum[warp_id] = sc1;
  __syncthreads();
  if (warp_id == 0) {
    uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
    uint32_t wi = ws;
#pragma unroll
    for (int32_t off = 1; off < 8; off <<= 1) {
      const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
      if (lane >= off) wi += up;
    }
    if (lane < 8) s_wbase[lane] = wi - ws;
  }
  __syncthreads();
  const uint32_t rem0 = st[q].rem0;
  const uint32_t incl = sc1 + s_wbase[warp_id];
  const uint32_t excl = incl - bc1;
  if (excl < rem0 && incl >= rem0) {
    const uint32_t rem1 = rem0 - excl;
    st[q].thresh16 = (b0 << 8) | static_cast<uint32_t>(tid);
    st[q].rem1 = rem1;
    if (bc1 == rem1) st[q].mode = 2u;
  }
}

template <typename VisibleT>
__global__ void __launch_bounds__(kThreads) w9t_mb8_collect_kernel(
    const uint16_t* __restrict__ keys_g,
    const VisibleT* __restrict__ visible,
    W9tMb8State* __restrict__ st,
    int32_t* __restrict__ output,
    int32_t width,
    int32_t count,
    int32_t pos_ratio) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);

  int64_t vis64 = static_cast<int64_t>(visible[q]);
  if (pos_ratio > 0) vis64 = (vis64 + 1) / pos_ratio;
  if (vis64 < 0) vis64 = 0;
  if (vis64 > width) vis64 = width;
  const int32_t valid_len = static_cast<int32_t>(vis64);
  const int32_t vec4_tot = (valid_len + 3) >> 2;
  const int32_t vchunk = (vec4_tot + kW9tMb - 1) / kW9tMb;
  const int32_t c0 = (b * vchunk) << 2;
  const int32_t c1 = min(valid_len, ((b + 1) * vchunk) << 2);

  const uint32_t mode = st[q].mode;
  const uint32_t thresh16 = st[q].thresh16;
  const uint32_t rem1 = st[q].rem1;
  const uint32_t ucount = static_cast<uint32_t>(count);
  const uint16_t* k_row = keys_g + static_cast<int64_t>(q) * width;
  int32_t* out_row = output + static_cast<int64_t>(q) * count;

  for (int32_t base = c0; base < c1; base += kThreads) {
    const int32_t col = base + tid;
    bool is_strict = false;
    bool is_tie = false;
    if (col < c1) {
      const uint32_t k16 = k_row[col];
      if (mode == 1u) {
        is_strict = (k16 != 0xFFFFu);
      } else if (mode == 2u) {
        is_strict = (k16 <= thresh16);
      } else {
        is_strict = (k16 < thresh16);
        is_tie = (k16 == thresh16);
      }
    }
    const uint32_t ws = __ballot_sync(kFullWarp, is_strict);
    uint32_t wbase = 0u;
    if (lane == 0 && ws != 0u) wbase = atomicAdd(&st[q].sel_seen, static_cast<uint32_t>(__popc(ws)));
    wbase = __shfl_sync(kFullWarp, wbase, 0);
    if (is_strict) {
      const uint32_t pos = wbase + static_cast<uint32_t>(__popc(ws & lane_mask));
      if (pos < ucount) out_row[pos] = col;
    }
    if (mode == 0u && rem1 > 0u) {
      const uint32_t wt = __ballot_sync(kFullWarp, is_tie);
      if (wt != 0u) {
        uint32_t tbase = 0u;
        if (lane == 0) tbase = atomicAdd(&st[q].tie_seen, static_cast<uint32_t>(__popc(wt)));
        tbase = __shfl_sync(kFullWarp, tbase, 0);
        if (is_tie) {
          const uint32_t tr = tbase + static_cast<uint32_t>(__popc(wt & lane_mask));
          if (tr < rem1) {
            const uint32_t pos = atomicAdd(&st[q].sel_seen, 1u);
            if (pos < ucount) out_row[pos] = col;
          }
        }
      }
    }
  }
  __threadfence();
  __syncthreads();
  __shared__ uint32_t s_last;
  if (tid == 0) {
    const uint32_t p = atomicAdd(&st[q].done0, 1u);
    s_last = (p == static_cast<uint32_t>(kW9tMb - 1)) ? 1u : 0u;
  }
  __syncthreads();
  if (s_last) {
    const uint32_t final_sel = st[q].sel_seen;
    for (int32_t i = static_cast<int32_t>(final_sel) + tid; i < count; i += kThreads) out_row[i] = -1;
    if (tid == 0) st[q].done0 = 0u;
  }
}

// Wave 5Z2-2: Zero-spin 3-launch last-block-reduces multi-block indexer select!
template <typename VisibleT>
__global__ void __launch_bounds__(kThreads) w5z2_mb_select_p0_r0_kernel(
    const float* __restrict__ scores,
    const bool* __restrict__ cand,
    const VisibleT* __restrict__ visible,
    uint32_t* __restrict__ part_hist0,
    uint32_t* __restrict__ part_low16,
    W5qMbSelectState* __restrict__ st,
    int32_t width,
    int32_t count,
    int32_t pos_ratio = 0) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  scores += static_cast<int64_t>(q) * width;
  if (cand != nullptr) cand += static_cast<int64_t>(q) * width;
  visible += q;
  part_hist0 += q * (kMbBlocks * 256);
  part_low16 += q * kMbBlocks;
  st += q;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  int64_t vis64 = static_cast<int64_t>(visible[0]);
  if (pos_ratio > 0) vis64 = (vis64 + 1) / pos_ratio;
  if (vis64 < 0) vis64 = 0;
  if (vis64 > width) vis64 = width;
  const int32_t valid_len = static_cast<int32_t>(vis64);
  const int32_t chunk = (valid_len + kMbBlocks - 1) / kMbBlocks;
  const int32_t c0 = b * chunk;
  const int32_t c1 = min(valid_len, c0 + chunk);

  __shared__ uint32_t hp[8][256];
  __shared__ uint32_t s_low;
  __shared__ uint32_t s_is_last;
  __shared__ uint32_t s_wsum[8];
  __shared__ uint32_t s_wbase[8];
  __shared__ uint32_t s_total;
  for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) hp[idx >> 8][idx & 255] = 0u;
  if (tid == 0) s_low = 0u;
  __syncthreads();

  // W8U1_RESTORE_W5Z2_P0_NO_ALLSYNC
  uint32_t local_low = 0u;
  const int32_t h_slot = warp_id & 7;
  for (int32_t col = c0 + tid; col < c1; col += kThreads) {
    if (cand != nullptr && !cand[col]) continue;
    uint32_t desc, low16;
    if (!float_to_desc_key_finite(scores[col], desc, low16)) continue;
    local_low |= low16;
    atomicAdd(&hp[h_slot][(desc >> 24) & 0xFFu], 1u);
  }
  const uint32_t any_low = __any_sync(kFullWarp, local_low != 0u);
  if (lane == 0 && any_low) atomicOr(&s_low, 1u);
  __syncthreads();

  if (tid < 256) {
    uint32_t sum = 0u;
#pragma unroll
    for (int32_t s = 0; s < 8; ++s) sum += hp[s][tid];
    part_hist0[b * 256 + tid] = sum;
  }
  if (tid == 0) part_low16[b] = s_low;
  __syncthreads();

  if (tid == 0) {
    __threadfence();
    const uint32_t fin = atomicAdd(&st->bar_cnt[0], 1u) + 1u;
    s_is_last = ((fin % static_cast<uint32_t>(kMbBlocks)) == 0u) ? 1u : 0u;
  }
  __syncthreads();
  if (!s_is_last) return;
  __threadfence();

  uint32_t bin_c = 0u;
  uint32_t scan = 0u;
  if (tid < 256) {
#pragma unroll
    for (int32_t kb = 0; kb < kMbBlocks; ++kb) {
      bin_c += *reinterpret_cast<const volatile uint32_t*>(part_hist0 + kb * 256 + tid);
    }
    scan = bin_c;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
      const uint32_t up = __shfl_up_sync(kFullWarp, scan, off);
      if (lane >= off) scan += up;
    }
    if (lane == 31) s_wsum[warp_id] = scan;
  }
  __syncthreads();
  if (warp_id == 0) {
    uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
    uint32_t wi = ws;
#pragma unroll
    for (int32_t off = 1; off < 8; off <<= 1) {
      const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
      if (lane >= off) wi += up;
    }
    if (lane < 8) s_wbase[lane] = wi - ws;
    if (lane == 7) s_total = wi;
  }
  __syncthreads();
  const uint32_t ucount = static_cast<uint32_t>(count);
  if (tid == 0) {
    st->valid_len = valid_len;
    uint32_t low = 0u;
    for (int32_t kb = 0; kb < kMbBlocks; ++kb) {
      low |= *reinterpret_cast<const volatile uint32_t*>(part_low16 + kb);
    }
    st->low16_any = low;
    st->strict_cursor = 0u;
    if (s_total <= ucount) {
      st->mode0 = 1u; st->mode1 = 1u;
      st->prefix0 = 0u; st->mask0 = 0u; st->rem0 = ucount;
      st->thresh = 0u; st->mask1 = 0u; st->rem1 = ucount;
      st->strict_total = s_total;
    }
  }
  if (s_total > ucount && tid < 256) {
    const uint32_t incl = scan + s_wbase[warp_id];
    const uint32_t excl = incl - bin_c;
    if (excl < ucount && incl >= ucount) {
      const uint32_t p0 = static_cast<uint32_t>(tid) << 24;
      const uint32_t r0 = ucount - excl;
      const uint32_t m0 = (bin_c == r0) ? 2u : 0u;
      st->prefix0 = p0;
      st->mask0 = 0xFF000000u;
      st->rem0 = r0;
      st->mode0 = m0;
      st->thresh = p0;
      st->mask1 = 0xFF000000u;
      st->rem1 = r0;
      st->mode1 = m0;
      st->strict_total = excl;
    }
  }
}

__global__ void __launch_bounds__(kThreads) w5z2_mb_select_p1_r1_kernel(
    const float* __restrict__ scores,
    const bool* __restrict__ cand,
    W5qMbSelectState* __restrict__ st,
    uint32_t* __restrict__ part_hist1,
    int32_t width) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  scores += static_cast<int64_t>(q) * width;
  if (cand != nullptr) cand += static_cast<int64_t>(q) * width;
  st += q;
  part_hist1 += q * (kMbBlocks * 256);
  if (st->mode0 != 0u) return;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t valid_len = st->valid_len;
  const uint32_t prefix0 = st->prefix0;
  const int32_t chunk = (valid_len + kMbBlocks - 1) / kMbBlocks;
  const int32_t c0 = b * chunk;
  const int32_t c1 = min(valid_len, c0 + chunk);

  __shared__ uint32_t hp[8][256];
  __shared__ uint32_t s_is_last;
  __shared__ uint32_t s_wsum[8];
  __shared__ uint32_t s_wbase[8];
  __shared__ int32_t s_found;
  for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) hp[idx >> 8][idx & 255] = 0u;
  __syncthreads();

  const int32_t h_slot = warp_id & 7;
  for (int32_t col = c0 + tid; col < c1; col += kThreads) {
    if (cand != nullptr && !cand[col]) continue;
    uint32_t desc, low16;
    if (!float_to_desc_key_finite(scores[col], desc, low16)) continue;
    if ((desc & 0xFF000000u) == prefix0) {
      atomicAdd(&hp[h_slot][(desc >> 16) & 0xFFu], 1u);
    }
  }
  __syncthreads();
  if (tid < 256) {
    uint32_t sum = 0u;
#pragma unroll
    for (int32_t s = 0; s < 8; ++s) sum += hp[s][tid];
    part_hist1[b * 256 + tid] = sum;
  }
  __syncthreads();

  if (tid == 0) {
    __threadfence();
    const uint32_t fin = atomicAdd(&st->bar_cnt[1], 1u) + 1u;
    s_is_last = ((fin % static_cast<uint32_t>(kMbBlocks)) == 0u) ? 1u : 0u;
  }
  __syncthreads();
  if (!s_is_last) return;
  __threadfence();

  uint32_t bin_c = 0u;
  uint32_t scan = 0u;
  if (tid == 0) s_found = -1;
  if (tid < 256) {
#pragma unroll
    for (int32_t kb = 0; kb < kMbBlocks; ++kb) {
      bin_c += *reinterpret_cast<const volatile uint32_t*>(part_hist1 + kb * 256 + tid);
    }
    scan = bin_c;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
      const uint32_t up = __shfl_up_sync(kFullWarp, scan, off);
      if (lane >= off) scan += up;
    }
    if (lane == 31) s_wsum[warp_id] = scan;
  }
  __syncthreads();
  if (warp_id == 0) {
    uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
    uint32_t wi = ws;
#pragma unroll
    for (int32_t off = 1; off < 8; off <<= 1) {
      const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
      if (lane >= off) wi += up;
    }
    if (lane < 8) s_wbase[lane] = wi - ws;
  }
  __syncthreads();
  if (tid < 256) {
    const uint32_t rem = st->rem0;
    const uint32_t incl = scan + s_wbase[warp_id];
    const uint32_t excl = incl - bin_c;
    if (excl < rem && incl >= rem) {
      s_found = tid;
      const uint32_t r1 = rem - excl;
      st->thresh = st->prefix0 | (static_cast<uint32_t>(tid) << 16);
      st->mask1 = 0xFFFF0000u;
      st->rem1 = r1;
      st->strict_total = st->strict_total + excl;
      st->mode1 = (bin_c == r1) ? 2u : 0u;
    }
  }
  __syncthreads();
  const int32_t fi = s_found;
  if (fi >= 0 && warp_id == 0) {
    const uint32_t cb = (lane < kMbBlocks) ? *reinterpret_cast<const volatile uint32_t*>(part_hist1 + lane * 256 + fi) : 0u;
    uint32_t pv = cb;
#pragma unroll
    for (int32_t off = 1; off < kMbBlocks; off <<= 1) {
      const uint32_t pr = __shfl_up_sync(kFullWarp, pv, off);
      if (lane >= off) pv += pr;
    }
    if (lane < kMbBlocks) st->tie_prefix[lane] = pv - cb;
  }
}

__global__ void __launch_bounds__(kThreads) w5z2_mb_select_collect_sort_kernel(
    const float* __restrict__ scores,
    const bool* __restrict__ cand,
    W5qMbSelectState* __restrict__ st,
    int32_t* __restrict__ selected_buf,
    int32_t* __restrict__ out_row,
    int32_t width,
    int32_t count,
    int32_t sort_len,
    bool skip_sort = false) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  scores += static_cast<int64_t>(q) * width;
  if (cand != nullptr) cand += static_cast<int64_t>(q) * width;
  st += q;
  selected_buf += q * kMaxTopK;
  out_row += static_cast<int64_t>(q) * count;
  const uint32_t low16_any = st->low16_any;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t valid_len = st->valid_len;
  const int32_t chunk = (valid_len + kMbBlocks - 1) / kMbBlocks;
  const int32_t c0 = b * chunk;
  const int32_t c1 = min(valid_len, c0 + chunk);
  const uint32_t mode = st->mode1;
  const uint32_t thresh = st->thresh;
  const uint32_t mask = st->mask1;
  const uint32_t ucount = static_cast<uint32_t>(count);

  __shared__ uint32_t warp_counts[kWarps];
  __shared__ uint32_t warp_offsets[kWarps];
  __shared__ uint32_t s_tie_cur;
  __shared__ uint32_t s_is_last;
  __shared__ int32_t selected[kMaxTopK];

  if (mode == 1u || mode == 2u) {
    for (int32_t base = c0; base < c1; base += kThreads) {
      const int32_t col = base + tid;
      bool pred = false;
      if (col < c1 && (cand == nullptr || cand[col])) {
        uint32_t desc, low16;
        if (float_to_desc_key_finite(scores[col], desc, low16)) {
          pred = (mode == 1u) || ((desc & mask) <= thresh);
        }
      }
      warp_collect_unordered(pred, col, lane, &st->strict_cursor, selected_buf, ucount);
    }
  } else {
    const uint32_t strict_total = st->strict_total;
    const uint32_t my_tie_start = st->tie_prefix[b];
    const uint32_t rem1 = st->rem1;
    const bool need_ties = (low16_any == 0u) && (my_tie_start < rem1);
    if (tid == 0) s_tie_cur = my_tie_start;
    __syncthreads();
    for (int32_t base = c0; base < c1; base += kThreads) {
      const int32_t col = base + tid;
      bool is_strict = false;
      bool is_tie = false;
      if (col < c1 && (cand == nullptr || cand[col])) {
        uint32_t desc, low16;
        if (float_to_desc_key_finite(scores[col], desc, low16)) {
          const uint32_t k = desc & mask;
          if (k < thresh) is_strict = true;
          else if (need_ties && k == thresh) is_tie = true;
        }
      }
      warp_collect_unordered(is_strict, col, lane, &st->strict_cursor, selected_buf, strict_total);
      if (need_ties) {
        const uint32_t wmask = __ballot_sync(kFullWarp, is_tie);
        if (lane == 0) warp_counts[warp_id] = static_cast<uint32_t>(__popc(wmask));
        __syncthreads();
        if (tid == 0) {
          uint32_t acc = 0u;
          for (int32_t w = 0; w < kWarps; ++w) {
            warp_offsets[w] = acc;
            acc += warp_counts[w];
          }
          warp_counts[0] = s_tie_cur;
          s_tie_cur += acc;
        }
        __syncthreads();
        if (is_tie) {
          const uint32_t lane_mask = lane == 0 ? 0u : ((1u << lane) - 1u);
          const uint32_t t_idx = warp_counts[0] + warp_offsets[warp_id] +
                                 static_cast<uint32_t>(__popc(wmask & lane_mask));
          if (t_idx < rem1) {
            selected_buf[strict_total + t_idx] = col;
          }
        }
        __syncthreads();
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const uint32_t fin = atomicAdd(&st->bar_cnt[2], 1u) + 1u;
    s_is_last = ((fin % static_cast<uint32_t>(kMbBlocks)) == 0u) ? 1u : 0u;
  }
  __syncthreads();
  if (!s_is_last) return;
  __threadfence();

  const bool need_fp32_refine = (low16_any != 0u) && (mode == 0u);
  const int32_t n_sel = (mode == 1u)
      ? min(static_cast<int32_t>(st->strict_total), count)
      : count;
  if (skip_sort && !need_fp32_refine) {
    for (int32_t i = tid; i < count; i += kThreads) {
      out_row[i] = (i < n_sel) ? *reinterpret_cast<const volatile int32_t*>(selected_buf + i) : -1;
    }
    return;
  }
  const int32_t pre_loaded = need_fp32_refine
      ? min(static_cast<int32_t>(st->strict_total), count)
      : n_sel;
  for (int32_t i = tid; i < sort_len; i += kThreads) {
    selected[i] = (i < pre_loaded) ? *reinterpret_cast<const volatile int32_t*>(selected_buf + i) : INT32_MAX;
  }
  __syncthreads();
  if (need_fp32_refine) {
    w5q_refine_fp32_into_smem(
        scores, cand, valid_len, thresh, st->rem1, st->strict_total, count, selected);
    if (skip_sort) {
      for (int32_t i = tid; i < count; i += kThreads) {
        out_row[i] = (i < n_sel) ? selected[i] : -1;
      }
      return;
    }
  }
  for (int32_t base_i = 0; base_i < sort_len; base_i += kThreads) {
    const int32_t i = base_i + tid;
    if (i < sort_len) {
      int32_t val = selected[i];
      for (int32_t k = 2; k <= 32 && k <= sort_len; k <<= 1) {
        const bool asc = (i & k) == 0;
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
          const int32_t other = __shfl_xor_sync(kFullWarp, val, j, 32);
          const bool high_lane = (lane & j) != 0;
          const bool want_max = (asc == high_lane);
          val = want_max ? max(val, other) : min(val, other);
        }
      }
      selected[i] = val;
    }
  }
  __syncthreads();
  for (int32_t k = 64; k <= sort_len; k <<= 1) {
    for (int32_t j = k >> 1; j >= 32; j >>= 1) {
      for (int32_t i = tid; i < sort_len; i += kThreads) {
        const int32_t ixj = i ^ j;
        if (ixj > i) {
          const bool ascending = (i & k) == 0;
          const int32_t a = selected[i];
          const int32_t b_val = selected[ixj];
          if ((ascending && a > b_val) || (!ascending && a < b_val)) {
            selected[i] = b_val;
            selected[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
    for (int32_t base_i = 0; base_i < sort_len; base_i += kThreads) {
      const int32_t i = base_i + tid;
      if (i < sort_len) {
        int32_t val = selected[i];
        const bool asc = (i & k) == 0;
        for (int32_t j = 16; j > 0; j >>= 1) {
          const int32_t other = __shfl_xor_sync(kFullWarp, val, j, 32);
          const bool high_lane = (lane & j) != 0;
          const bool want_max = (asc == high_lane);
          val = want_max ? max(val, other) : min(val, other);
        }
        selected[i] = val;
      }
    }
    __syncthreads();
  }
  for (int32_t i = tid; i < count; i += kThreads) {
    out_row[i] = i < n_sel ? selected[i] : -1;
  }
}

// Wave 8H: 1-Kernel Multi-Q Cooperative Bit-Exact Radix Select (kBlocks * num_q <= 48 <= 60 SMs!)
template <typename VisibleT, int32_t kBlocks>
__global__ void __launch_bounds__(kThreads) w8_mb_select_single_multiq_kernel(
    const float* __restrict__ scores_all,
    const bool* __restrict__ cand_all,
    const VisibleT* __restrict__ visible_all,
    uint32_t* __restrict__ part_hist0_all,
    uint32_t* __restrict__ part_hist1_all,
    uint32_t* __restrict__ part_low16_all,
    W5qMbSelectState* __restrict__ st_all,
    int32_t* __restrict__ selected_buf_all,
    int32_t* __restrict__ out_all,
    int32_t width,
    int32_t count,
    int32_t sort_len,
    int32_t pos_ratio = 0,
    bool nosort = false) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;

  const float* __restrict__ scores = scores_all + static_cast<int64_t>(q) * width;
  const bool* __restrict__ cand = cand_all != nullptr ? (cand_all + static_cast<int64_t>(q) * width) : nullptr;
  uint32_t* __restrict__ part_hist0 = part_hist0_all + static_cast<int64_t>(q) * kMbBlocks * 256;
  uint32_t* __restrict__ part_hist1 = part_hist1_all + static_cast<int64_t>(q) * kMbBlocks * 256;
  uint32_t* __restrict__ part_low16 = part_low16_all + static_cast<int64_t>(q) * kMbBlocks;
  W5qMbSelectState* __restrict__ st = st_all + q;
  int32_t* __restrict__ selected_buf = selected_buf_all + static_cast<int64_t>(q) * kMaxTopK;
  int32_t* __restrict__ out_row = out_all + static_cast<int64_t>(q) * count;

  int64_t vis64 = static_cast<int64_t>(visible_all[q]);
  if (pos_ratio > 0) vis64 = (vis64 + 1) / pos_ratio;
  if (vis64 < 0) vis64 = 0;
  if (vis64 > width) vis64 = width;
  const int32_t valid_len = static_cast<int32_t>(vis64);
  const int32_t chunk = (valid_len + kBlocks - 1) / kBlocks;
  const int32_t c0 = min(b * chunk, valid_len);
  const int32_t c1 = min(c0 + chunk, valid_len);

  __shared__ uint32_t hp[8][256];
  __shared__ uint32_t s_low;
  __shared__ uint32_t s_epoch;
  __shared__ uint32_t s_is_last;

  for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) hp[idx >> 8][idx & 255] = 0u;
  if (tid == 0) s_low = 0u;
  __syncthreads();

  uint32_t local_low = 0u;
  const int32_t h_slot = warp_id & 7;
  for (int32_t col = c0 + tid; col < c1; col += kThreads) {
    if (cand != nullptr && !cand[col]) continue;
    uint32_t desc, low16;
    if (!float_to_desc_key_finite(scores[col], desc, low16)) continue;
    local_low |= low16;
    atomicAdd(&hp[h_slot][(desc >> 24) & 0xFFu], 1u);
  }
  const uint32_t any_low = __any_sync(kFullWarp, local_low != 0u);
  if (lane == 0 && any_low) atomicOr(&s_low, 1u);
  __syncthreads();
  if (tid < 256) {
    uint32_t sum = 0u;
#pragma unroll
    for (int32_t s = 0; s < 8; ++s) sum += hp[s][tid];
    *reinterpret_cast<volatile uint32_t*>(part_hist0 + b * 256 + tid) = sum;
  }
  if (tid == 0) *reinterpret_cast<volatile uint32_t*>(part_low16 + b) = s_low;
  __syncthreads();

  if (tid == 0) {
    __threadfence();
    const uint32_t tk = atomicAdd(&st->bar_cnt[0], 1u) + 1u;
    const uint32_t ep = (tk - 1u) / static_cast<uint32_t>(kBlocks) + 1u;
    s_epoch = ep;
    const uint32_t tgt = ep * static_cast<uint32_t>(kBlocks);
    if (b == 0) {
      while (atomicAdd(&st->bar_cnt[0], 0u) < tgt) {}
      __threadfence();
    }
  }
  __syncthreads();

  __shared__ uint32_t s_rsum[8];
  __shared__ uint32_t s_rbase[8];
  __shared__ uint32_t s_rtot;
  if (b == 0) {
    uint32_t bin_c = 0u;
    uint32_t scan = 0u;
    if (tid < 256) {
#pragma unroll
      for (int32_t kb = 0; kb < kBlocks; ++kb) {
        bin_c += *reinterpret_cast<const volatile uint32_t*>(part_hist0 + kb * 256 + tid);
      }
      scan = bin_c;
#pragma unroll
      for (int32_t off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(kFullWarp, scan, off);
        if (lane >= off) scan += up;
      }
      if (lane == 31) s_rsum[warp_id] = scan;
    }
    __syncthreads();
    if (warp_id == 0) {
      uint32_t ws = (lane < 8) ? s_rsum[lane] : 0u;
      uint32_t wi = ws;
#pragma unroll
      for (int32_t off = 1; off < 8; off <<= 1) {
        const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
        if (lane >= off) wi += up;
      }
      if (lane < 8) s_rbase[lane] = wi - ws;
      if (lane == 7) s_rtot = wi;
    }
    __syncthreads();
    const uint32_t ucount = static_cast<uint32_t>(count);
    if (tid == 0) {
      st->valid_len = valid_len;
      uint32_t low = 0u;
      for (int32_t kb = 0; kb < kBlocks; ++kb) {
        low |= *reinterpret_cast<const volatile uint32_t*>(part_low16 + kb);
      }
      st->low16_any = low;
      st->strict_cursor = 0u;
      if (s_rtot <= ucount) {
        st->mode0 = 1u; st->mode1 = 1u;
        st->prefix0 = 0u; st->mask0 = 0u; st->rem0 = ucount;
        st->thresh = 0u; st->mask1 = 0u; st->rem1 = ucount;
        st->strict_total = s_rtot;
      }
    }
    if (s_rtot > ucount && tid < 256) {
      const uint32_t incl = scan + s_rbase[warp_id];
      const uint32_t excl = incl - bin_c;
      if (excl < ucount && incl >= ucount) {
        const uint32_t p0 = static_cast<uint32_t>(tid) << 24;
        const uint32_t r0 = ucount - excl;
        const uint32_t m0 = (bin_c == r0) ? 2u : 0u;
        st->prefix0 = p0;
        st->mask0 = 0xFF000000u;
        st->rem0 = r0;
        st->mode0 = m0;
        st->thresh = p0;
        st->mask1 = 0xFF000000u;
        st->rem1 = r0;
        st->mode1 = m0;
        st->strict_total = excl;
      }
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      atomicAdd(&st->bar_cnt[1], 1u);
    }
  } else if (tid == 0) {
    const uint32_t ep = s_epoch;
    while (atomicAdd(&st->bar_cnt[1], 0u) < ep) {}
    __threadfence();
  }
  __syncthreads();

  const uint32_t low16_any = *reinterpret_cast<const volatile uint32_t*>(&st->low16_any);
  const uint32_t mode0 = *reinterpret_cast<const volatile uint32_t*>(&st->mode0);

  if (mode0 == 0u) {
    const uint32_t prefix0 = *reinterpret_cast<const volatile uint32_t*>(&st->prefix0);
    for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) hp[idx >> 8][idx & 255] = 0u;
    __syncthreads();
    for (int32_t col = c0 + tid; col < c1; col += kThreads) {
      if (cand != nullptr && !cand[col]) continue;
      uint32_t desc, low16;
      if (!float_to_desc_key_finite(scores[col], desc, low16)) continue;
      if ((desc & 0xFF000000u) == prefix0) {
        atomicAdd(&hp[h_slot][(desc >> 16) & 0xFFu], 1u);
      }
    }
    __syncthreads();
    if (tid < 256) {
      uint32_t sum = 0u;
#pragma unroll
      for (int32_t s = 0; s < 8; ++s) sum += hp[s][tid];
      *reinterpret_cast<volatile uint32_t*>(part_hist1 + b * 256 + tid) = sum;
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      const uint32_t tk = atomicAdd(&st->bar_cnt[2], 1u) + 1u;
      const uint32_t ep1 = (tk - 1u) / static_cast<uint32_t>(kBlocks) + 1u;
      s_epoch = ep1;
      const uint32_t tgt = ep1 * static_cast<uint32_t>(kBlocks);
      if (b == 0) {
        while (atomicAdd(&st->bar_cnt[2], 0u) < tgt) {}
        __threadfence();
      }
    }
    __syncthreads();
    if (b == 0) {
      uint32_t bin_c = 0u;
      uint32_t scan = 0u;
      if (tid < 256) {
#pragma unroll
        for (int32_t kb = 0; kb < kBlocks; ++kb) {
          bin_c += *reinterpret_cast<const volatile uint32_t*>(part_hist1 + kb * 256 + tid);
        }
        scan = bin_c;
#pragma unroll
        for (int32_t off = 1; off < 32; off <<= 1) {
          const uint32_t up = __shfl_up_sync(kFullWarp, scan, off);
          if (lane >= off) scan += up;
        }
        if (lane == 31) s_rsum[warp_id] = scan;
      }
      __syncthreads();
      if (warp_id == 0) {
        uint32_t ws = (lane < 8) ? s_rsum[lane] : 0u;
        uint32_t wi = ws;
#pragma unroll
        for (int32_t off = 1; off < 8; off <<= 1) {
          const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
          if (lane >= off) wi += up;
        }
        if (lane < 8) s_rbase[lane] = wi - ws;
      }
      __syncthreads();
      if (tid < 256) {
        const uint32_t rem = st->rem0;
        const uint32_t incl = scan + s_rbase[warp_id];
        const uint32_t excl = incl - bin_c;
        if (excl < rem && incl >= rem) {
          st->thresh = st->prefix0 | (static_cast<uint32_t>(tid) << 16);
          st->mask1 = 0xFFFF0000u;
          const uint32_t r1 = rem - excl;
          st->rem1 = r1;
          st->strict_total = st->strict_total + excl;
          st->mode1 = (bin_c == r1) ? 2u : 0u;
          uint32_t tp = 0u;
          for (int32_t kb = 0; kb < kBlocks; ++kb) {
            st->tie_prefix[kb] = tp;
            tp += *reinterpret_cast<const volatile uint32_t*>(part_hist1 + kb * 256 + tid);
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        atomicAdd(&st->bar_cnt[3], 1u);
      }
    } else if (tid == 0) {
      const uint32_t ep1 = s_epoch;
      while (atomicAdd(&st->bar_cnt[3], 0u) < ep1) {}
      __threadfence();
    }
    __syncthreads();
  }

  const uint32_t mode = *reinterpret_cast<const volatile uint32_t*>(&st->mode1);
  const uint32_t thresh = *reinterpret_cast<const volatile uint32_t*>(&st->thresh);
  const uint32_t mask = *reinterpret_cast<const volatile uint32_t*>(&st->mask1);
  const uint32_t ucount = static_cast<uint32_t>(count);

  if (mode == 1u || mode == 2u) {
    for (int32_t base = c0; base < c1; base += kThreads) {
      const int32_t col = base + tid;
      bool pred = false;
      if (col < c1 && (cand == nullptr || cand[col])) {
        uint32_t desc, low16;
        if (float_to_desc_key_finite(scores[col], desc, low16)) {
          pred = (mode == 1u) || ((desc & mask) <= thresh);
        }
      }
      warp_collect_unordered(pred, col, lane, &st->strict_cursor, selected_buf, ucount);
    }
  } else {
    const uint32_t strict_total = *reinterpret_cast<const volatile uint32_t*>(&st->strict_total);
    const uint32_t my_tie_start = *reinterpret_cast<const volatile uint32_t*>(&st->tie_prefix[b]);
    const uint32_t rem1 = *reinterpret_cast<const volatile uint32_t*>(&st->rem1);
    const bool need_ties = (low16_any == 0u) && (my_tie_start < rem1);
    __shared__ uint32_t warp_counts[kWarps];
    __shared__ uint32_t warp_offsets[kWarps];
    __shared__ uint32_t s_tie_cur;
    if (tid == 0) s_tie_cur = my_tie_start;
    __syncthreads();
    for (int32_t base = c0; base < c1; base += kThreads) {
      const int32_t col = base + tid;
      bool is_strict = false;
      bool is_tie = false;
      if (col < c1 && (cand == nullptr || cand[col])) {
        uint32_t desc, low16;
        if (float_to_desc_key_finite(scores[col], desc, low16)) {
          const uint32_t k = desc & mask;
          if (k < thresh) is_strict = true;
          else if (need_ties && k == thresh) is_tie = true;
        }
      }
      warp_collect_unordered(is_strict, col, lane, &st->strict_cursor, selected_buf, strict_total);
      if (need_ties) {
        const uint32_t wmask = __ballot_sync(kFullWarp, is_tie);
        if (lane == 0) warp_counts[warp_id] = static_cast<uint32_t>(__popc(wmask));
        __syncthreads();
        if (tid == 0) {
          uint32_t acc = 0u;
          for (int32_t w = 0; w < kWarps; ++w) {
            warp_offsets[w] = acc;
            acc += warp_counts[w];
          }
          warp_counts[0] = s_tie_cur;
          s_tie_cur += acc;
        }
        __syncthreads();
        if (is_tie) {
          const uint32_t lane_mask = lane == 0 ? 0u : ((1u << lane) - 1u);
          const uint32_t t_idx = warp_counts[0] + warp_offsets[warp_id] +
                                 static_cast<uint32_t>(__popc(wmask & lane_mask));
          if (t_idx < rem1) {
            selected_buf[strict_total + t_idx] = col;
          }
        }
        __syncthreads();
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const uint32_t fin = atomicAdd(&st->bar_cnt[4], 1u) + 1u;
    s_is_last = ((fin % static_cast<uint32_t>(kBlocks)) == 0u) ? 1u : 0u;
  }
  __syncthreads();
  if (!s_is_last) return;
  __threadfence();

  const uint32_t strict_total_fin = *reinterpret_cast<const volatile uint32_t*>(&st->strict_total);
  const bool need_fp32_refine = (low16_any != 0u) && (mode == 0u);
  const int32_t n_sel = (mode == 1u)
      ? min(static_cast<int32_t>(strict_total_fin), count)
      : count;
  if (nosort && !need_fp32_refine) {
    for (int32_t i = tid; i < count; i += kThreads) {
      out_row[i] = (i < n_sel) ? *reinterpret_cast<const volatile int32_t*>(selected_buf + i) : -1;
    }
    return;
  }
  __shared__ int32_t selected[kMaxTopK];
  const int32_t pre_loaded = need_fp32_refine
      ? min(static_cast<int32_t>(strict_total_fin), count)
      : n_sel;
  for (int32_t i = tid; i < sort_len; i += kThreads) {
    selected[i] = (i < pre_loaded) ? *reinterpret_cast<const volatile int32_t*>(selected_buf + i) : INT32_MAX;
  }
  __syncthreads();
  if (need_fp32_refine) {
    const uint32_t rem1_fin = *reinterpret_cast<const volatile uint32_t*>(&st->rem1);
    w5q_refine_fp32_into_smem(
        scores, cand, valid_len, thresh, rem1_fin, strict_total_fin, count, selected);
    if (nosort) {
      for (int32_t i = tid; i < count; i += kThreads) {
        out_row[i] = (i < n_sel) ? selected[i] : -1;
      }
      return;
    }
  }
  for (int32_t base_i = 0; base_i < sort_len; base_i += kThreads) {
    const int32_t i = base_i + tid;
    if (i < sort_len) {
      int32_t val = selected[i];
      for (int32_t k = 2; k <= 32 && k <= sort_len; k <<= 1) {
        const bool asc = (i & k) == 0;
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
          const int32_t other = __shfl_xor_sync(kFullWarp, val, j, 32);
          const bool high_lane = (lane & j) != 0;
          const bool want_max = (asc == high_lane);
          val = want_max ? max(val, other) : min(val, other);
        }
      }
      selected[i] = val;
    }
  }
  __syncthreads();
  for (int32_t k = 64; k <= sort_len; k <<= 1) {
    for (int32_t j = k >> 1; j >= 32; j >>= 1) {
      for (int32_t i = tid; i < sort_len; i += kThreads) {
        const int32_t ixj = i ^ j;
        if (ixj > i) {
          const bool ascending = (i & k) == 0;
          const int32_t a = selected[i];
          const int32_t b_val = selected[ixj];
          if ((ascending && a > b_val) || (!ascending && a < b_val)) {
            selected[i] = b_val;
            selected[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
    for (int32_t base_i = 0; base_i < sort_len; base_i += kThreads) {
      const int32_t i = base_i + tid;
      if (i < sort_len) {
        int32_t val = selected[i];
        const bool asc = (i & k) == 0;
        for (int32_t j = 16; j > 0; j >>= 1) {
          const int32_t other = __shfl_xor_sync(kFullWarp, val, j, 32);
          const bool high_lane = (lane & j) != 0;
          const bool want_max = (asc == high_lane);
          val = want_max ? max(val, other) : min(val, other);
        }
        selected[i] = val;
      }
    }
    __syncthreads();
  }
  for (int32_t i = tid; i < count; i += kThreads) {
    out_row[i] = i < n_sel ? selected[i] : -1;
  }
}

struct W5qMbScratch {
  torch::Tensor part_hist0;
  torch::Tensor part_hist1;
  torch::Tensor part_low16;
  torch::Tensor state;
  torch::Tensor state_b16;
  torch::Tensor state_b8;
  torch::Tensor state_b4;
  torch::Tensor state_b3;
  torch::Tensor sel_buf;
};

struct W5qMbScratchKey {
  int32_t dev;
  uintptr_t stream;
  bool operator==(const W5qMbScratchKey& o) const {
    return dev == o.dev && stream == o.stream;
  }
};
struct W5qMbScratchKeyHash {
  size_t operator()(const W5qMbScratchKey& k) const noexcept {
    return std::hash<int32_t>{}(k.dev) ^ (std::hash<uintptr_t>{}(k.stream) << 1);
  }
};

static W5qMbScratch& get_w5q_mb_scratch(const torch::Device& dev, musaStream_t stream) {
  static std::mutex mu;
  static std::unordered_map<W5qMbScratchKey, W5qMbScratch, W5qMbScratchKeyHash> map;
  std::lock_guard<std::mutex> lk(mu);
  auto& sc = map[W5qMbScratchKey{static_cast<int32_t>(dev.index()), reinterpret_cast<uintptr_t>(stream)}];
  if (!sc.part_hist0.defined()) {
    auto u32 = torch::TensorOptions().device(dev).dtype(torch::kInt32);
    auto u8 = torch::TensorOptions().device(dev).dtype(torch::kUInt8);
    sc.part_hist0 = torch::empty({kMaxMbQ * kMbBlocks * 256}, u32);
    sc.part_hist1 = torch::empty({kMaxMbQ * kMbBlocks * 256}, u32);
    sc.part_low16 = torch::empty({kMaxMbQ * kMbBlocks}, u32);
    sc.state = torch::zeros({kMaxMbQ * static_cast<int64_t>(sizeof(W5qMbSelectState))}, u8);
    sc.state_b16 = torch::zeros({kMaxMbQ * static_cast<int64_t>(sizeof(W5qMbSelectState))}, u8);
    sc.state_b8 = torch::zeros({kMaxMbQ * static_cast<int64_t>(sizeof(W5qMbSelectState))}, u8);
    sc.state_b4 = torch::zeros({kMaxMbQ * static_cast<int64_t>(sizeof(W5qMbSelectState))}, u8);
    sc.state_b3 = torch::zeros({kMaxMbQ * static_cast<int64_t>(sizeof(W5qMbSelectState))}, u8);
    sc.sel_buf = torch::empty({kMaxMbQ * kMaxTopK}, u32);
  }
  return sc;
}

__device__ __forceinline__ float compute_candidate_block_max(
    const float* __restrict__ score_row,
    int32_t b,
    int32_t block_size,
    int32_t width,
    int64_t latest_blk) {
  if (static_cast<int64_t>(b) == latest_blk) {
    return INFINITY;
  }
  const int32_t start = b * block_size;
  const int32_t end = min(start + block_size, width);
  bool any_valid = false;
  float m = -INFINITY;
  for (int32_t c = start; c < end; ++c) {
    const float v = score_row[c];
    if (!(isinf(v) && v < 0.0f)) {
      if (!any_valid || v > m || isnan(v)) {
        m = v;
      }
      any_valid = true;
    }
  }
  return m;
}

template <typename VisibleT>
__global__ void __launch_bounds__(kThreads) indexer_candidates_native_wide_kernel(
    const float* __restrict__ scores,
    const VisibleT* __restrict__ visible,
    bool* __restrict__ output,
    int32_t width,
    int32_t topk_blocks,
    int32_t block_size,
    int32_t num_blocks,
    int32_t pos_ratio = 0,
    int64_t score_row_stride = -1) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  const int64_t row_stride = score_row_stride > 0 ? score_row_stride : static_cast<int64_t>(width);
  const float* score_row = scores + static_cast<int64_t>(row) * row_stride;
  bool* out_row = output + static_cast<int64_t>(row) * width;

  const int64_t vis_in = static_cast<int64_t>(visible[row]);
  const int64_t vis_raw = (pos_ratio > 0) ? ((vis_in + 1) / pos_ratio) : vis_in;
  int64_t vis_clamped = vis_raw;
  if (vis_clamped < 0) vis_clamped = 0;
  if (vis_clamped > width) vis_clamped = width;
  const int32_t valid_len = static_cast<int32_t>(vis_clamped);
  const int32_t active_blocks =
      valid_len > 0 ? (valid_len + block_size - 1) / block_size : 0;
  const int64_t latest_blk =
      vis_raw > 0 ? (vis_raw - 1) / block_size
                  : -((block_size - (vis_raw - 1) - 1) / block_size);

  const int32_t count = min(topk_blocks, num_blocks);
  if (active_blocks <= count) {
    const int32_t active_end = min(active_blocks * block_size, width);
    for (int32_t b = tid; b < active_blocks; b += kThreads) {
      const float m =
          compute_candidate_block_max(score_row, b, block_size, width, latest_blk);
      uint32_t desc, low16;
      const bool keep = float_to_desc_key_allow_posinf(m, desc, low16);
      const int32_t start = b * block_size;
      const int32_t end = min(start + block_size, width);
      uint8_t* dst = reinterpret_cast<uint8_t*>(out_row) + start;
      if (block_size == 8 && start + 8 <= width &&
          (reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
        *reinterpret_cast<uint64_t*>(dst) =
            keep ? 0x0101010101010101ull : 0ull;
      } else {
        for (int32_t c = start; c < end; ++c) {
          out_row[c] = keep;
        }
      }
    }
    for (int32_t col = active_end + tid; col < width; col += kThreads) {
      out_row[col] = false;
    }
    return;
  }

  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_wsum[8];
  __shared__ uint32_t s_wbase[8];
  __shared__ uint32_t s_total;
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_mask;
  __shared__ uint32_t s_remaining;
  __shared__ uint32_t s_mode;
  __shared__ uint32_t s_low16_nonzero;
  __shared__ uint32_t s_ties_left;
  __shared__ uint32_t s_tie_wcnt[kWarps];

  if (tid == 0) {
    s_prefix = 0u;
    s_mask = 0u;
    s_remaining = static_cast<uint32_t>(count);
    s_mode = 0u;
    s_low16_nonzero = 0u;
  }
  __syncthreads();

  for (int32_t pass = 0; pass < 4; ++pass) {
    if (pass == 2 && s_low16_nonzero == 0u) {
      break;
    }
    const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
    const uint32_t prefix = s_prefix;
    const uint32_t mask = s_mask;
    if (tid < 256) {
      hist[tid] = 0u;
    }
    __syncthreads();

    uint32_t local_low16_nz = 0u;
    for (int32_t b = tid; b < active_blocks; b += kThreads) {
      const float m =
          compute_candidate_block_max(score_row, b, block_size, width, latest_blk);
      uint32_t desc, low16;
      if (!float_to_desc_key_allow_posinf(m, desc, low16)) {
        continue;
      }
      if (pass == 0) {
        local_low16_nz |= low16;
      }
      if ((desc & mask) != prefix) {
        continue;
      }
      atomicAdd(&hist[(desc >> shift) & 0xFFu], 1u);
    }
    if (pass == 0 && local_low16_nz != 0u) {
      atomicOr(&s_low16_nonzero, local_low16_nz);
    }
    __syncthreads();

    uint32_t bin_c = 0u;
    uint32_t scan = 0u;
    if (tid < 256) {
      bin_c = hist[tid];
      scan = bin_c;
#pragma unroll
      for (int32_t off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(kFullWarp, scan, off);
        if (lane >= off) scan += up;
      }
      if (lane == 31) s_wsum[warp] = scan;
    }
    __syncthreads();
    if (warp == 0) {
      uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
      uint32_t wi = ws;
#pragma unroll
      for (int32_t off = 1; off < 8; off <<= 1) {
        const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
        if (lane >= off) wi += up;
      }
      if (lane < 8) s_wbase[lane] = wi - ws;
      if (lane == 7) s_total = wi;
    }
    __syncthreads();
    if (pass == 0 && s_total <= static_cast<uint32_t>(count)) {
      if (tid == 0) s_mode = 1u;
    } else if (tid < 256) {
      const uint32_t incl = scan + s_wbase[warp];
      const uint32_t excl = incl - bin_c;
      const uint32_t rem = s_remaining;
      if (excl < rem && incl >= rem) {
        s_prefix = prefix | (static_cast<uint32_t>(tid) << shift);
        s_mask = mask | (0xFFu << shift);
        const uint32_t new_rem = rem - excl;
        s_remaining = new_rem;
        if (bin_c == new_rem) {
          s_mode = 2u;
        }
      }
    }
    __syncthreads();
    if (s_mode != 0u) {
      break;
    }
  }

  const uint32_t mode = s_mode;
  const uint32_t thresh = s_prefix;
  const uint32_t mask = s_mask;
  if (tid == 0) {
    s_ties_left = (mode == 0u) ? s_remaining : 0u;
  }
  __syncthreads();

  const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
  for (int32_t base = 0; base < active_blocks; base += kThreads) {
    const uint32_t rem_ties = (mode == 0u) ? s_ties_left : 0u;
    const int32_t b = base + tid;
    bool valid = false;
    uint32_t desc = 0u;
    uint32_t low16 = 0u;
    if (b < active_blocks) {
      const float m =
          compute_candidate_block_max(score_row, b, block_size, width, latest_blk);
      valid = float_to_desc_key_allow_posinf(m, desc, low16);
    }

    bool keep = false;
    if (mode == 1u) {
      keep = valid;
    } else if (mode == 2u) {
      keep = valid && ((desc & mask) <= thresh);
    } else {
      keep = valid && ((desc & mask) < thresh);
      if (rem_ties > 0u) {
        const bool is_tie = valid && ((desc & mask) == thresh);
        const uint32_t ballot = __ballot_sync(kFullWarp, is_tie);
        if (lane == 0) s_tie_wcnt[warp] = static_cast<uint32_t>(__popc(ballot));
        __syncthreads();
        uint32_t w_off = 0u;
#pragma unroll
        for (int32_t w = 0; w < kWarps; ++w) {
          if (w < warp) w_off += s_tie_wcnt[w];
        }
        if (is_tie) {
          const uint32_t my_rank =
              w_off + static_cast<uint32_t>(__popc(ballot & lane_mask));
          if (my_rank < rem_ties) {
            keep = true;
          }
        }
        if (tid == 0) {
          uint32_t chunk_ties = 0u;
#pragma unroll
          for (int32_t w = 0; w < kWarps; ++w) chunk_ties += s_tie_wcnt[w];
          s_ties_left = (chunk_ties >= rem_ties) ? 0u : (rem_ties - chunk_ties);
        }
        __syncthreads();
      }
    }

    if (b < active_blocks) {
      const int32_t start = b * block_size;
      const int32_t end = min(start + block_size, width);
      uint8_t* dst = reinterpret_cast<uint8_t*>(out_row) + start;
      if (block_size == 8 && start + 8 <= width &&
          (reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
        *reinterpret_cast<uint64_t*>(dst) =
            keep ? 0x0101010101010101ull : 0ull;
      } else {
        for (int32_t c = start; c < end; ++c) {
          out_row[c] = keep;
        }
      }
    }
  }

  const int32_t active_end = min(active_blocks * block_size, width);
  for (int32_t col = active_end + tid; col < width; col += kThreads) {
    out_row[col] = false;
  }
}

template <typename VisibleT>
__global__ void __launch_bounds__(kThreads) indexer_candidates_native_kernel(
    const float* __restrict__ scores,
    const VisibleT* __restrict__ visible,
    bool* __restrict__ output,
    int32_t width,
    int32_t topk_blocks,
    int32_t block_size,
    int32_t num_blocks,
    int32_t pos_ratio = 0,
    int64_t score_row_stride = -1) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;

  const int64_t row_stride = score_row_stride > 0 ? score_row_stride : static_cast<int64_t>(width);
  const float* score_row = scores + static_cast<int64_t>(row) * row_stride;
  bool* out_row = output + static_cast<int64_t>(row) * width;

  const int64_t vis_in = static_cast<int64_t>(visible[row]);
  const int64_t vis_raw = (pos_ratio > 0) ? ((vis_in + 1) / pos_ratio) : vis_in;
  int64_t vis_clamped = vis_raw;
  if (vis_clamped < 0) vis_clamped = 0;
  if (vis_clamped > width) vis_clamped = width;
  const int32_t valid_len = static_cast<int32_t>(vis_clamped);
  const int32_t active_blocks =
      valid_len > 0 ? (valid_len + block_size - 1) / block_size : 0;
  const int64_t latest_blk =
      vis_raw > 0 ? (vis_raw - 1) / block_size
                  : -((block_size - (vis_raw - 1) - 1) / block_size);

  // W5X-1: Fast dynamic all-fit path (avoids 6720 uncoalesced reads + 21504 idivs on R1!)
  const int32_t count_early = min(topk_blocks, num_blocks);
  if (active_blocks <= count_early) {
    const int32_t keep_end = min(active_blocks * block_size, width);
    uint8_t* out_u8 = reinterpret_cast<uint8_t*>(out_row);
    if ((reinterpret_cast<uintptr_t>(out_u8) & 15u) == 0u) {
      const int32_t vec16 = width >> 4;
      uint4* out_v = reinterpret_cast<uint4*>(out_u8);
      const uint4 ones = make_uint4(0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u);
      const uint4 zeros = make_uint4(0u, 0u, 0u, 0u);
      for (int32_t v = tid; v < vec16; v += kThreads) {
        const int32_t c0 = v << 4;
        if (c0 + 16 <= keep_end) {
          out_v[v] = ones;
        } else if (c0 >= keep_end) {
          out_v[v] = zeros;
        } else {
          uint32_t w[4] = {0u, 0u, 0u, 0u};
#pragma unroll
          for (int32_t k = 0; k < 16; ++k) {
            if (c0 + k < keep_end) w[k >> 2] |= (1u << ((k & 3) << 3));
          }
          out_v[v] = make_uint4(w[0], w[1], w[2], w[3]);
        }
      }
      for (int32_t col = (vec16 << 4) + tid; col < width; col += kThreads) {
        out_u8[col] = (col < keep_end) ? 1u : 0u;
      }
    } else {
      for (int32_t col = tid; col < width; col += kThreads) {
        out_u8[col] = (col < keep_end) ? 1u : 0u;
      }
    }
    return;
  }

  __shared__ float blk_max[kMaxCandidateBlocks];
  __shared__ uint8_t blk_keep[kMaxCandidateBlocks];
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_mask;
  __shared__ uint32_t s_remaining;
  __shared__ uint32_t s_mode;
  __shared__ uint32_t s_low16_nonzero;

  // Wave 8.5: Coalesced warp-per-block Step 1 amax (fixes 16-64x uncoalesced stride loads!).
  if (block_size >= 16) {
    const int32_t warp_id_c = tid >> 5;
    const int32_t n_warps_c = kThreads >> 5;
    for (int32_t b = warp_id_c; b < active_blocks; b += n_warps_c) {
      const int32_t start = b * block_size;
      const int32_t end = min(start + block_size, width);
      bool any_valid = false;
      float m = -INFINITY;
      for (int32_t c = start + lane; c < end; c += 32) {
        const float v = __ldg(score_row + c);
        if (!(isinf(v) && v < 0.0f)) {
          if (!any_valid || v > m || isnan(v)) m = v;
          any_valid = true;
        }
      }
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(kFullWarp, m, off);
        const uint32_t oa = __shfl_down_sync(kFullWarp, any_valid ? 1u : 0u, off);
        if (oa) {
          if (!any_valid || ov > m || isnan(ov)) m = ov;
          any_valid = true;
        }
      }
      if (lane == 0) {
        if (static_cast<int64_t>(b) == latest_blk) m = INFINITY;
        blk_max[b] = m;
        blk_keep[b] = 0u;
      }
    }
  } else {
    for (int32_t b = tid; b < active_blocks; b += kThreads) {
      const int32_t start = b * block_size;
      const int32_t end = min(start + block_size, width);
      bool any_valid = false;
      float m = -INFINITY;
      for (int32_t c = start; c < end; ++c) {
        const float v = score_row[c];
        if (!(isinf(v) && v < 0.0f)) {
          if (!any_valid || v > m || isnan(v)) m = v;
          any_valid = true;
        }
      }
      if (static_cast<int64_t>(b) == latest_blk) m = INFINITY;
      blk_max[b] = m;
      blk_keep[b] = 0u;
    }
  }
  __syncthreads();

  const int32_t count = min(topk_blocks, num_blocks);
  if (active_blocks <= count) {
    for (int32_t b = tid; b < active_blocks; b += kThreads) {
      blk_keep[b] = (blk_max[b] > -INFINITY) ? 1u : 0u;
    }
    __syncthreads();
  } else {
    if (tid == 0) {
      s_prefix = 0u;
      s_mask = 0u;
      s_remaining = static_cast<uint32_t>(count);
      s_mode = 0u;
      s_low16_nonzero = 0u;
    }
    __syncthreads();

    for (int32_t pass = 0; pass < 4; ++pass) {
      if (pass == 2 && s_low16_nonzero == 0u) {
        break;
      }
      const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
      const uint32_t prefix = s_prefix;
      const uint32_t mask = s_mask;
      if (tid < 256) {
        hist[tid] = 0u;
      }
      __syncthreads();

      uint32_t local_low16 = 0u;
      for (int32_t b = tid; b < active_blocks; b += kThreads) {
        uint32_t desc, low16;
        if (float_to_desc_key_allow_posinf(blk_max[b], desc, low16)) {
          if (pass == 0) {
            local_low16 |= low16;
          }
          if ((desc & mask) == prefix) {
            atomicAdd(&hist[(desc >> shift) & 0xFFu], 1u);
          }
        }
      }
      if (pass == 0) {
        const uint32_t any_low = __any_sync(kFullWarp, local_low16 != 0u);
        if (lane == 0 && any_low != 0u) {
          atomicOr(&s_low16_nonzero, 1u);
        }
      }
      __syncthreads();

      // W5Z-0: Strictly tid<256 guarded 8-warp scan (kThreads==512 has 16 warps!)
      __shared__ uint32_t s_wsum[8];
      __shared__ uint32_t s_wbase[8];
      __shared__ uint32_t s_total;
      const int32_t warp = tid >> 5;
      uint32_t bin_c = 0u;
      uint32_t scan = 0u;
      if (tid < 256) {
        bin_c = hist[tid];
        scan = bin_c;
#pragma unroll
        for (int32_t off = 1; off < 32; off <<= 1) {
          const uint32_t up = __shfl_up_sync(kFullWarp, scan, off);
          if (lane >= off) scan += up;
        }
        if (lane == 31) s_wsum[warp] = scan;
      }
      __syncthreads();
      if (warp == 0) {
        uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
        uint32_t wi = ws;
#pragma unroll
        for (int32_t off = 1; off < 8; off <<= 1) {
          const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
          if (lane >= off) wi += up;
        }
        if (lane < 8) s_wbase[lane] = wi - ws;
        if (lane == 7) s_total = wi;
      }
      __syncthreads();
      if (pass == 0 && s_total <= static_cast<uint32_t>(count)) {
        if (tid == 0) s_mode = 1u;
      } else if (tid < 256) {
        const uint32_t incl = scan + s_wbase[warp];
        const uint32_t excl = incl - bin_c;
        const uint32_t rem = s_remaining;
        if (excl < rem && incl >= rem) {
          s_prefix = prefix | (static_cast<uint32_t>(tid) << shift);
          s_mask = mask | (0xFFu << shift);
          const uint32_t new_rem = rem - excl;
          s_remaining = new_rem;
          if (bin_c == new_rem) {
            s_mode = 2u;
          }
        }
      }
      __syncthreads();
      if (s_mode != 0u) {
        break;
      }
    }

    const uint32_t mode = s_mode;
    const uint32_t thresh = s_prefix;
    const uint32_t mask = s_mask;

    if (mode == 1u) {
      for (int32_t b = tid; b < active_blocks; b += kThreads) {
        uint32_t desc, low16;
        if (float_to_desc_key_allow_posinf(blk_max[b], desc, low16)) {
          blk_keep[b] = 1u;
        }
      }
    } else if (mode == 2u) {
      for (int32_t b = tid; b < active_blocks; b += kThreads) {
        uint32_t desc, low16;
        if (float_to_desc_key_allow_posinf(blk_max[b], desc, low16) &&
            (desc & mask) <= thresh) {
          blk_keep[b] = 1u;
        }
      }
    } else {
      for (int32_t b = tid; b < active_blocks; b += kThreads) {
        uint32_t desc, low16;
        if (float_to_desc_key_allow_posinf(blk_max[b], desc, low16) &&
            (desc & mask) < thresh) {
          blk_keep[b] = 1u;
        }
      }
      // W5Z-0: Full kWarps (16-warp) 512-thread chunked ballot tie-breaker (bit-exact!)
      __shared__ uint32_t s_ties_left;
      __shared__ uint32_t s_tie_wcnt[kWarps];
      if (tid == 0) s_ties_left = s_remaining;
      __syncthreads();
      const int32_t warp = tid >> 5;
      const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
      for (int32_t base = 0; base < active_blocks; base += kThreads) {
        const uint32_t rem_ties = s_ties_left;
        if (rem_ties == 0u) break;
        const int32_t b = base + tid;
        bool is_tie = false;
        if (b < active_blocks) {
          uint32_t desc, low16;
          if (float_to_desc_key_allow_posinf(blk_max[b], desc, low16) &&
              (desc & mask) == thresh) {
            is_tie = true;
          }
        }
        const uint32_t ballot = __ballot_sync(kFullWarp, is_tie);
        if (lane == 0) s_tie_wcnt[warp] = static_cast<uint32_t>(__popc(ballot));
        __syncthreads();
        uint32_t w_off = 0u;
#pragma unroll
        for (int32_t w = 0; w < kWarps; ++w) {
          if (w < warp) w_off += s_tie_wcnt[w];
        }
        if (is_tie) {
          const uint32_t my_rank = w_off + static_cast<uint32_t>(__popc(ballot & lane_mask));
          if (my_rank < rem_ties) blk_keep[b] = 1u;
        }
        if (tid == 0) {
          uint32_t chunk_ties = 0u;
#pragma unroll
          for (int32_t w = 0; w < kWarps; ++w) chunk_ties += s_tie_wcnt[w];
          s_ties_left = (chunk_ties >= rem_ties) ? 0u : (rem_ties - chunk_ties);
        }
        __syncthreads();
      }
    }
    __syncthreads();
  }

  // W5Y-2c: Zero-idiv block index lookup for block_size 5 & 8!
  if (block_size == 8) {
    for (int32_t col = tid; col < width; col += kThreads) {
      const int32_t b = col >> 3;
      out_row[col] = (b < active_blocks && blk_keep[b] != 0u);
    }
  } else if (block_size == 5) {
    for (int32_t col = tid; col < width; col += kThreads) {
      const int32_t b = static_cast<int32_t>((static_cast<uint64_t>(col) * 0xCCCCCCCDull) >> 34);
      out_row[col] = (b < active_blocks && blk_keep[b] != 0u);
    }
  } else {
    for (int32_t col = tid; col < width; col += kThreads) {
      const int32_t b = col / block_size;
      out_row[col] = (b < active_blocks && blk_keep[b] != 0u);
    }
  }
}

}  // namespace

torch::Tensor deepseek_v41_indexer_select_native(
    const torch::Tensor& scores,
    const torch::Tensor& visible,
    int64_t topk,
    const std::optional<torch::Tensor>& candidates,
    int64_t pos_ratio,
    bool bf16_scores_guaranteed) {
  CHECK(scores.defined() && visible.defined());
  CHECK(scores.device().type() == torch::kPrivateUse1);
  CHECK_EQ(scores.scalar_type(), torch::kFloat32);
  CHECK_EQ(scores.dim(), 2);
  CHECK_EQ(visible.device(), scores.device());
  CHECK_EQ(visible.dim(), 1);
  CHECK_EQ(visible.size(0), scores.size(0));
  CHECK(visible.scalar_type() == torch::kInt64 ||
        visible.scalar_type() == torch::kInt32);
  CHECK_GT(scores.size(1), 0);
  CHECK_LE(scores.size(1), std::numeric_limits<int32_t>::max());
  CHECK_GT(topk, 0);
  CHECK_LE(topk, kMaxTopK);
  torch::DeviceGuard guard(scores.device());
  const bool row_strided_ok =
      scores.stride(1) == 1 && scores.stride(0) >= scores.size(1);
  const torch::Tensor s_view = row_strided_ok ? scores : scores.contiguous();
  const int64_t score_row_stride = s_view.stride(0);
  const torch::Tensor v_contig = visible.contiguous();
  torch::Tensor c_contig;
  if (candidates.has_value()) {
    CHECK(candidates->defined());
    CHECK_EQ(candidates->device(), scores.device());
    CHECK_EQ(candidates->scalar_type(), torch::kBool);
    CHECK_EQ(candidates->sizes(), scores.sizes());
    c_contig = candidates->contiguous();
  }
  const int32_t width = static_cast<int32_t>(s_view.size(1));
  const int32_t count = static_cast<int32_t>(std::min(topk, s_view.size(1)));
  int32_t sort_len = 1;
  while (sort_len < count) {
    sort_len <<= 1;
  }
  torch::Tensor output = torch::empty({s_view.size(0), count},
                                      s_view.options().dtype(torch::kInt32));
  if (s_view.size(0) == 0) {
    return output;
  }
  const bool* cand_ptr = c_contig.defined() ? c_contig.data_ptr<bool>() : nullptr;
  static const bool w5q_mb_select = []() {
    const char* e = std::getenv("XLLM_DSV41_W5Q_MULTIBLOCK_SELECT");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  static const int64_t w6d_mb_max_q = []() {
    const char* e = std::getenv("XLLM_DSV41_W6D_MB_SELECT_MAX_Q");
    return (e != nullptr && e[0] != '\0') ? std::stoll(e) : int64_t{kMaxMbQ};
  }();
  const int64_t num_q = s_view.size(0);
  // Wave 9Y: 1024-thread zero-contention dynamic-SMEM BIT0-exact BF16 nosort select (width <= 32768!)
  static const bool w9y_smem1024_sel = []() {
    const char* e = std::getenv("XLLM_DSV41_W9Y_SMEM1024_SELECT");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  static const int64_t w9y_smem1024_min_q = []() {
    const char* e = std::getenv("XLLM_DSV41_W9Y_SMEM1024_MIN_Q");
    return (e && e[0]) ? std::stoll(e) : int64_t{2};
  }();
  static const int64_t w9y_smem1024_max_q = []() {
    const char* e = std::getenv("XLLM_DSV41_W9Y_SMEM1024_MAX_Q");
    return (e && e[0]) ? std::stoll(e) : int64_t{512};
  }();
  static const int64_t w9y_smem1024_max_w = []() {
    const char* e = std::getenv("XLLM_DSV41_W9Y_SMEM1024_MAX_W");
    return (e && e[0]) ? std::stoll(e) : int64_t{32768};
  }();
  static const bool w9y_nosort_env = []() {
    const char* e = std::getenv("XLLM_DSV41_W9G_SELECT_NOSORT");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  (void)w9y_nosort_env;
  static const int64_t w8_single_prio_max_q = []() {
    const char* e = std::getenv("XLLM_DSV41_W8_SINGLE_SELECT_MAX_Q");
    return (e != nullptr && e[0] != '\0') ? std::stoll(e) : int64_t{0};
  }();
  const bool prefer_w8_single =
      w5q_mb_select && w8_single_prio_max_q > 0 && num_q >= 1 &&
      num_q <= w8_single_prio_max_q && num_q <= kMaxMbQ && width >= 4096;
  if (!prefer_w8_single && w9y_smem1024_sel && bf16_scores_guaranteed &&
      num_q >= w9y_smem1024_min_q && num_q <= w9y_smem1024_max_q &&
      width > 0 && count > 0 && width <= w9y_smem1024_max_w && width <= 32768 && count <= kMaxTopK) {
    static std::once_flag w9y_smem_attr_once;
    std::call_once(w9y_smem_attr_once, []() {
      (void)musaFuncSetAttribute(
          w9y_smem_sel_1024_u32_kernel<int64_t>,
          musaFuncAttributeMaxDynamicSharedMemorySize, 65536);
      (void)musaFuncSetAttribute(
          w9y_smem_sel_1024_u32_kernel<int32_t>,
          musaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    });
    const torch::Tensor s_contig = s_view.contiguous();
    auto stream = current_musa_stream(s_contig.device());
    const int32_t pr = static_cast<int32_t>(pos_ratio);
    const size_t smem_bytes = static_cast<size_t>((width + 3) & ~3) * sizeof(uint16_t);
    if (v_contig.scalar_type() == torch::kInt64) {
      w9y_smem_sel_1024_u32_kernel<int64_t>
          <<<static_cast<uint32_t>(num_q), 1024, smem_bytes, stream>>>(
              s_contig.data_ptr<float>(), cand_ptr, v_contig.data_ptr<int64_t>(),
              output.data_ptr<int32_t>(), width, count, pr);
    } else {
      w9y_smem_sel_1024_u32_kernel<int32_t>
          <<<static_cast<uint32_t>(num_q), 1024, smem_bytes, stream>>>(
              s_contig.data_ptr<float>(), cand_ptr, v_contig.data_ptr<int32_t>(),
              output.data_ptr<int32_t>(), width, count, pr);
    }
    check_musa_kernel_launch("V4.1 W9Y 1024-thread zero-contention smem BF16 select");
    LOG_FIRST_N(INFO, 6) << "V41_W9Y_SMEM1024_SELECT_ACTIVE num_q=" << num_q
                         << " width=" << width << " count=" << count;
    return output;
  }
  // Wave 9P-2: 1-kernel 1-read float4 zero-sync nosort SMEM BF16 select
  static const bool w9p_fast_smem_sel = []() {
    const char* e = std::getenv("XLLM_DSV41_W9P_FAST_SMEM_SELECT");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  static const bool w9p_nosort_env = []() {
    const char* e = std::getenv("XLLM_DSV41_W9G_SELECT_NOSORT");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  static const int64_t w9p_smem_min_q = []() {
    const char* e = std::getenv("XLLM_DSV41_W9P_SMEM_SELECT_MIN_Q");
    return (e && e[0]) ? std::stoll(e) : int64_t{6};
  }();
  static const int64_t w9p_smem_max_q = []() {
    const char* e = std::getenv("XLLM_DSV41_W9P_SMEM_SELECT_MAX_Q");
    return (e && e[0]) ? std::stoll(e) : int64_t{256};
  }();
  if (w9p_fast_smem_sel && w9p_nosort_env && bf16_scores_guaranteed &&
      num_q >= w9p_smem_min_q && num_q <= w9p_smem_max_q &&
      width > 0 && count > 0 && width <= 16384 && count <= kMaxTopK) {
    const torch::Tensor s_contig = s_view.contiguous();
    auto stream = current_musa_stream(s_contig.device());
    const int32_t pr = static_cast<int32_t>(pos_ratio);
    if (v_contig.scalar_type() == torch::kInt64) {
      w9p_smem_bf16_nosort_select_kernel<int64_t>
          <<<static_cast<uint32_t>(num_q), kThreads, 0, stream>>>(
              s_contig.data_ptr<float>(), cand_ptr, v_contig.data_ptr<int64_t>(),
              output.data_ptr<int32_t>(), width, count, pr);
    } else {
      w9p_smem_bf16_nosort_select_kernel<int32_t>
          <<<static_cast<uint32_t>(num_q), kThreads, 0, stream>>>(
              s_contig.data_ptr<float>(), cand_ptr, v_contig.data_ptr<int32_t>(),
              output.data_ptr<int32_t>(), width, count, pr);
    }
    check_musa_kernel_launch("V4.1 W9P float4 zero-sync nosort smem BF16 select");
    LOG_FIRST_N(INFO, 4) << "V41_W9P_FAST_SMEM_SELECT_ACTIVE num_q=" << num_q
                         << " width=" << width << " count=" << count;
    return output;
  }
  // W8T_FAST_SMEM_HP8_DISPATCH: active ONLY for num_q <= max_q (default 4 -> B<=4!) & width <= 16384!
  static const bool w8q_smem_sel = []() {
    const char* e = std::getenv("XLLM_DSV41_W8Q_SMEM_BF16_SELECT");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  static const int64_t w8t_sel_max_q = []() {
    const char* e = std::getenv("XLLM_DSV41_W8Q_SELECT_MAX_Q");
    return (e && e[0]) ? std::stoll(e) : int64_t{4};
  }();
  if (w8q_smem_sel && bf16_scores_guaranteed && num_q >= 1 && num_q <= w8t_sel_max_q &&
      width > 0 && count > 0 && width <= 16384 && count <= kMaxTopK) {
    const torch::Tensor s_contig = s_view.contiguous();
    auto stream = current_musa_stream(s_contig.device());
    const int32_t pr = static_cast<int32_t>(pos_ratio);
    if (v_contig.scalar_type() == torch::kInt64) {
      w8t_smem_bf16_select_kernel<int64_t><<<static_cast<uint32_t>(num_q), kThreads, 0, stream>>>(
          s_contig.data_ptr<float>(), cand_ptr, v_contig.data_ptr<int64_t>(),
          output.data_ptr<int32_t>(), width, count, pr);
    } else {
      w8t_smem_bf16_select_kernel<int32_t><<<static_cast<uint32_t>(num_q), kThreads, 0, stream>>>(
          s_contig.data_ptr<float>(), cand_ptr, v_contig.data_ptr<int32_t>(),
          output.data_ptr<int32_t>(), width, count, pr);
    }
    check_musa_kernel_launch("V4.1 W8T hp8 smem BF16 indexer select");
    LOG_FIRST_N(INFO, 2) << "V41_W8T_SMEM_HP8_SELECT_ACTIVE num_q=" << num_q
                         << " width=" << width << " count=" << count;
    return output;
  }
  if (w5q_mb_select && num_q >= 1 && num_q <= w6d_mb_max_q &&
      num_q <= kMaxMbQ && width >= 4096 && count <= kMaxTopK) {
    const torch::Tensor s_contig = s_view.contiguous();
    auto stream = current_musa_stream(s_contig.device());
    auto& sc = get_w5q_mb_scratch(s_contig.device(), stream);
    uint32_t* ph0 = reinterpret_cast<uint32_t*>(sc.part_hist0.data_ptr<int32_t>());
    uint32_t* ph1 = reinterpret_cast<uint32_t*>(sc.part_hist1.data_ptr<int32_t>());
    uint32_t* pl16 = reinterpret_cast<uint32_t*>(sc.part_low16.data_ptr<int32_t>());
    W5qMbSelectState* st_ptr = reinterpret_cast<W5qMbSelectState*>(sc.state.data_ptr<uint8_t>());
    int32_t* sel_ptr = sc.sel_buf.data_ptr<int32_t>();
    static const bool w5r_single_sel = []() {
      const char* e = std::getenv("XLLM_DSV41_W5R_SINGLE_SELECT");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    const dim3 mb_grid(static_cast<uint32_t>(kMbBlocks),
                       static_cast<uint32_t>(num_q), 1);
    const dim3 red_grid(1u, static_cast<uint32_t>(num_q), 1);
    auto run_mb = [&](auto vis_tag) {
      using VT = decltype(vis_tag);
      const VT* vp = v_contig.data_ptr<VT>();
      const int32_t pr = static_cast<int32_t>(pos_ratio);
      static const int64_t w8_single_sel_max_q = []() {
        const char* e = std::getenv("XLLM_DSV41_W8_SINGLE_SELECT_MAX_Q");
        return (e != nullptr && e[0] != '\0') ? std::stoll(e) : int64_t{0};
      }();
      static const bool w9k_single_nosort = []() {
        const char* e = std::getenv("XLLM_DSV41_W9G_SELECT_NOSORT");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
      }();
      if (bf16_scores_guaranteed && w8_single_sel_max_q > 0 && num_q >= 1 && num_q <= w8_single_sel_max_q && num_q <= kMaxMbQ) {
        if (num_q <= 3) {
          auto* st16 = reinterpret_cast<W5qMbSelectState*>(sc.state_b16.data_ptr<uint8_t>());
          w8_mb_select_single_multiq_kernel<VT, 16><<<dim3(16u, static_cast<uint32_t>(num_q), 1u), kThreads, 0, stream>>>(
              s_contig.data_ptr<float>(), cand_ptr, vp, ph0, ph1, pl16, st16,
              sel_ptr, output.data_ptr<int32_t>(), width, count, sort_len, pr, w9k_single_nosort);
        } else if (num_q <= 7) {
          auto* st8 = reinterpret_cast<W5qMbSelectState*>(sc.state_b8.data_ptr<uint8_t>());
          w8_mb_select_single_multiq_kernel<VT, 8><<<dim3(8u, static_cast<uint32_t>(num_q), 1u), kThreads, 0, stream>>>(
              s_contig.data_ptr<float>(), cand_ptr, vp, ph0, ph1, pl16, st8,
              sel_ptr, output.data_ptr<int32_t>(), width, count, sort_len, pr, w9k_single_nosort);
        } else if (num_q <= 12) {
          auto* st4 = reinterpret_cast<W5qMbSelectState*>(sc.state_b4.data_ptr<uint8_t>());
          w8_mb_select_single_multiq_kernel<VT, 4><<<dim3(4u, static_cast<uint32_t>(num_q), 1u), kThreads, 0, stream>>>(
              s_contig.data_ptr<float>(), cand_ptr, vp, ph0, ph1, pl16, st4,
              sel_ptr, output.data_ptr<int32_t>(), width, count, sort_len, pr, w9k_single_nosort);
        } else {
          auto* st3 = reinterpret_cast<W5qMbSelectState*>(sc.state_b3.data_ptr<uint8_t>());
          w8_mb_select_single_multiq_kernel<VT, 3><<<dim3(3u, static_cast<uint32_t>(num_q), 1u), kThreads, 0, stream>>>(
              s_contig.data_ptr<float>(), cand_ptr, vp, ph0, ph1, pl16, st3,
              sel_ptr, output.data_ptr<int32_t>(), width, count, sort_len, pr, w9k_single_nosort);
        }
        return;
      }
      if (bf16_scores_guaranteed && w5r_single_sel && num_q == 1) {
        w5r_mb_select_single_kernel<VT><<<kMbBlocks, kThreads, 0, stream>>>(
            s_contig.data_ptr<float>(), cand_ptr, vp, ph0, ph1, pl16, st_ptr,
            sel_ptr, output.data_ptr<int32_t>(), width, count, sort_len, pr);
        return;
      }
      static const bool w5z2_fused3 = []() {
        const char* e = std::getenv("XLLM_DSV41_W5Z2_FUSED3_SELECT");
        return e == nullptr || !(e[0] == '0' && e[1] == '\0');
      }();
      if (w5z2_fused3) {
        static const bool w9g_nosort = []() {
          const char* e = std::getenv("XLLM_DSV41_W9G_SELECT_NOSORT");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        w5z2_mb_select_p0_r0_kernel<VT><<<mb_grid, kThreads, 0, stream>>>(
            s_contig.data_ptr<float>(), cand_ptr, vp, ph0, pl16, st_ptr, width, count, pr);
        w5z2_mb_select_p1_r1_kernel<<<mb_grid, kThreads, 0, stream>>>(
            s_contig.data_ptr<float>(), cand_ptr, st_ptr, ph1, width);
        w5z2_mb_select_collect_sort_kernel<<<mb_grid, kThreads, 0, stream>>>(
            s_contig.data_ptr<float>(), cand_ptr, st_ptr, sel_ptr,
            output.data_ptr<int32_t>(), width, count, sort_len, w9g_nosort);
        return;
      }
      w5q_mb_select_pass0_kernel<VT><<<mb_grid, kThreads, 0, stream>>>(
          s_contig.data_ptr<float>(), cand_ptr, vp, ph0, pl16, width, pr);
      w5q_mb_select_red0_kernel<VT><<<red_grid, 256, 0, stream>>>(
          ph0, pl16, vp, st_ptr, width, count, pr);
      w5q_mb_select_pass1_kernel<<<mb_grid, kThreads, 0, stream>>>(
          s_contig.data_ptr<float>(), cand_ptr, st_ptr, ph1, width);
      w5q_mb_select_red1_kernel<<<red_grid, 256, 0, stream>>>(ph1, st_ptr);
      w5q_mb_select_collect_kernel<<<mb_grid, kThreads, 0, stream>>>(
          s_contig.data_ptr<float>(), cand_ptr, st_ptr, sel_ptr, width, count);
      w5q_mb_select_sort_kernel<VT><<<red_grid, kThreads, 0, stream>>>(
          s_contig.data_ptr<float>(), cand_ptr, vp, st_ptr, sel_ptr,
          output.data_ptr<int32_t>(), width, count, sort_len, pr);
    };
    if (v_contig.scalar_type() == torch::kInt64) run_mb(int64_t{});
    else run_mb(int32_t{});
    check_musa_kernel_launch("V4.1 W5Q 16-block multi-block indexer select");
    return output;
  }
  const int32_t pr = static_cast<int32_t>(pos_ratio);
  if (v_contig.scalar_type() == torch::kInt64) {
    indexer_select_native_kernel<int64_t>
        <<<static_cast<uint32_t>(s_view.size(0)),
           kThreads,
           0,
           current_musa_stream(s_view.device())>>>(
            s_view.data_ptr<float>(),
            cand_ptr,
            v_contig.data_ptr<int64_t>(),
            output.data_ptr<int32_t>(),
            width,
            count,
            sort_len,
            pr,
            score_row_stride);
  } else {
    indexer_select_native_kernel<int32_t>
        <<<static_cast<uint32_t>(s_view.size(0)),
           kThreads,
           0,
           current_musa_stream(s_view.device())>>>(
            s_view.data_ptr<float>(),
            cand_ptr,
            v_contig.data_ptr<int32_t>(),
            output.data_ptr<int32_t>(),
            width,
            count,
            sort_len,
            pr,
            score_row_stride);
  }
  check_musa_kernel_launch("V4.1 native 2-pass radix indexer select");
  return output;
}

torch::Tensor deepseek_v41_indexer_candidates_native(
    const torch::Tensor& scores,
    const torch::Tensor& visible,
    int64_t topk_blocks,
    int64_t block_size,
    int64_t pos_ratio) {
  CHECK(scores.defined() && visible.defined());
  CHECK(scores.device().type() == torch::kPrivateUse1);
  CHECK_EQ(scores.scalar_type(), torch::kFloat32);
  CHECK_EQ(scores.dim(), 2);
  CHECK_EQ(visible.device(), scores.device());
  CHECK_EQ(visible.dim(), 1);
  CHECK_EQ(visible.size(0), scores.size(0));
  CHECK(visible.scalar_type() == torch::kInt64 ||
        visible.scalar_type() == torch::kInt32);
  CHECK_GT(scores.size(1), 0);
  CHECK_LE(scores.size(1), std::numeric_limits<int32_t>::max());
  CHECK_GT(topk_blocks, 0);
  CHECK_GT(block_size, 0);
  const int64_t num_blocks = (scores.size(1) + block_size - 1) / block_size;
  CHECK_LE(num_blocks, std::numeric_limits<int32_t>::max());
  torch::DeviceGuard guard(scores.device());
  const bool row_strided_ok =
      scores.stride(1) == 1 && scores.stride(0) >= scores.size(1);
  const torch::Tensor s_view = row_strided_ok ? scores : scores.contiguous();
  const int64_t score_row_stride = s_view.stride(0);
  const torch::Tensor v_contig = visible.contiguous();
  torch::Tensor output =
      torch::empty(s_view.sizes(), s_view.options().dtype(torch::kBool));
  if (s_view.size(0) == 0) {
    return output;
  }
  const int32_t pr = static_cast<int32_t>(pos_ratio);
  if (num_blocks <= kMaxCandidateBlocks) {
    if (v_contig.scalar_type() == torch::kInt64) {
      indexer_candidates_native_kernel<int64_t>
          <<<static_cast<uint32_t>(s_view.size(0)),
             kThreads,
             0,
             current_musa_stream(s_view.device())>>>(
              s_view.data_ptr<float>(),
              v_contig.data_ptr<int64_t>(),
              output.data_ptr<bool>(),
              static_cast<int32_t>(s_view.size(1)),
              static_cast<int32_t>(topk_blocks),
              static_cast<int32_t>(block_size),
              static_cast<int32_t>(num_blocks),
              pr,
              score_row_stride);
    } else {
      indexer_candidates_native_kernel<int32_t>
          <<<static_cast<uint32_t>(s_view.size(0)),
             kThreads,
             0,
             current_musa_stream(s_view.device())>>>(
              s_view.data_ptr<float>(),
              v_contig.data_ptr<int32_t>(),
              output.data_ptr<bool>(),
              static_cast<int32_t>(s_view.size(1)),
              static_cast<int32_t>(topk_blocks),
              static_cast<int32_t>(block_size),
              static_cast<int32_t>(num_blocks),
              pr,
              score_row_stride);
    }
  } else {
    LOG_FIRST_N(INFO, 2) << "V41_NATIVE_CANDIDATES_WIDE queries="
                         << s_view.size(0) << " width=" << s_view.size(1)
                         << " num_blocks=" << num_blocks
                         << " topk_blocks=" << topk_blocks;
    if (v_contig.scalar_type() == torch::kInt64) {
      indexer_candidates_native_wide_kernel<int64_t>
          <<<static_cast<uint32_t>(s_view.size(0)),
             kThreads,
             0,
             current_musa_stream(s_view.device())>>>(
              s_view.data_ptr<float>(),
              v_contig.data_ptr<int64_t>(),
              output.data_ptr<bool>(),
              static_cast<int32_t>(s_view.size(1)),
              static_cast<int32_t>(topk_blocks),
              static_cast<int32_t>(block_size),
              static_cast<int32_t>(num_blocks),
              pr,
              score_row_stride);
    } else {
      indexer_candidates_native_wide_kernel<int32_t>
          <<<static_cast<uint32_t>(s_view.size(0)),
             kThreads,
             0,
             current_musa_stream(s_view.device())>>>(
              s_view.data_ptr<float>(),
              v_contig.data_ptr<int32_t>(),
              output.data_ptr<bool>(),
              static_cast<int32_t>(s_view.size(1)),
              static_cast<int32_t>(topk_blocks),
              static_cast<int32_t>(block_size),
              static_cast<int32_t>(num_blocks),
              pr,
              score_row_stride);
    }
  }
  check_musa_kernel_launch("V4.1 native 2-pass fused candidate mask expand");
  return output;
}

}  // namespace xllm::kernel::musa
