/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#include <glog/logging.h>
#include <torch/utils.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_indexer_topk.h"
#include "core/kernels/musa/musa_kernel_utils.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "core/util/env_var.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kThreads = 512;
constexpr int32_t kWarps = kThreads / 32;
constexpr int32_t kMaxTopK = 1024;
constexpr int32_t kMaxCandidateBlocks = 4096;
constexpr uint32_t kFullWarp = 0xFFFFFFFFu;

__device__ __forceinline__ int64_t resolve_visible_length(int64_t raw,
                                                          int32_t pos_ratio,
                                                          int32_t width) {
  if (width <= 0) {
    return 0;
  }
  const int64_t max_vis = static_cast<int64_t>(width);
  if (pos_ratio > 0) {
    if (raw < 0) {
      return 0;
    }
    const uint64_t num = static_cast<uint64_t>(raw) + 1ULL;
    const uint64_t denom = static_cast<uint64_t>(pos_ratio);
    const uint64_t vis = num / denom;
    return vis >= static_cast<uint64_t>(max_vis) ? max_vis
                                                 : static_cast<int64_t>(vis);
  }
  if (raw <= 0) {
    return 0;
  }
  return raw > max_vis ? max_vis : raw;
}

__device__ __forceinline__ void update_block_max(float v,
                                                 float& m,
                                                 bool& any_valid) {
  if (!(isinf(v) && v < 0.0f)) {
    if (!any_valid || v > m || isnan(v)) {
      m = v;
    }
    any_valid = true;
  }
}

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
__device__ __forceinline__ bool
float_to_desc_key_allow_posinf(float v, uint32_t& desc, uint32_t& low16) {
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

template <bool Bf16Guaranteed>
__device__ __forceinline__ void accumulate_pass0_score(float score,
                                                       uint32_t* hist_row,
                                                       uint32_t& local_low) {
  uint32_t desc = 0u;
  uint32_t low16 = 0u;
  if (!float_to_desc_key_finite(score, desc, low16)) {
    return;
  }
  if constexpr (!Bf16Guaranteed) {
    local_low |= low16;
  }
  atomicAdd(&hist_row[(desc >> 24) & 0xFFu], 1u);
}

template <int32_t Shift>
__device__ __forceinline__ void accumulate_refine_score(float score,
                                                        uint32_t prefix,
                                                        uint32_t* hist_row) {
  constexpr uint32_t kPrefixMask = 0xFFFFFFFFu << (Shift + 8);
  uint32_t desc = 0u;
  uint32_t low16 = 0u;
  if (!float_to_desc_key_finite(score, desc, low16)) {
    return;
  }
  if ((desc & kPrefixMask) == prefix) {
    atomicAdd(&hist_row[(desc >> Shift) & 0xFFu], 1u);
  }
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
    const uint32_t pos =
        wbase + static_cast<uint32_t>(__popc(wmask & lane_mask));
    if (pos < count) {
      selected[pos] = col;
    }
  }
}

__device__ __forceinline__ void sort_selected_indices(int32_t* selected,
                                                      int32_t sort_len,
                                                      int32_t tid) {
  // In-place bitonic sort ascending on selected[0..sort_len-1].
  for (int32_t k = 2; k <= sort_len; k <<= 1) {
    for (int32_t j = k >> 1; j > 0; j >>= 1) {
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
  }
}

template <typename VisibleT>
__global__ void __launch_bounds__(kThreads)
    indexer_select_native_kernel(const float* __restrict__ scores,
                                 const bool* __restrict__ candidates,
                                 const VisibleT* __restrict__ visible,
                                 int32_t* __restrict__ output,
                                 int32_t width,
                                 int32_t count,
                                 int32_t sort_len,
                                 int32_t pos_ratio) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;

  const float* score_row = scores + static_cast<int64_t>(row) * width;
  const bool* cand_row = candidates != nullptr
                             ? candidates + static_cast<int64_t>(row) * width
                             : nullptr;
  int32_t* out_row = output + static_cast<int64_t>(row) * count;

  const int64_t vis64 = resolve_visible_length(
      static_cast<int64_t>(visible[row]), pos_ratio, width);
  const int32_t valid_len = static_cast<int32_t>(vis64);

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
    if (tid < 256) {
      hist[tid] = 0u;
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
        atomicAdd(&hist[(desc >> shift) & 0xFFu], 1u);
      }
    }
    if (pass == 0) {
      const uint32_t any_low = __any_sync(kFullWarp, local_low16 != 0u);
      if (lane == 0 && any_low != 0u) {
        atomicOr(&s_low16_nonzero, 1u);
      }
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

    // Pass B: warp-ballot ascending-index tie collection ((desc & mask) ==
    // thresh).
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
        const uint32_t pos = s_tile_base + warp_offsets[warp_id] +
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

  sort_selected_indices(selected, sort_len, tid);

  for (int32_t i = tid; i < count; i += kThreads) {
    out_row[i] = i < n_sel ? selected[i] : -1;
  }
}

constexpr int32_t kMbBlocks = 16;
constexpr int32_t kMaxMbQ = 16;
constexpr int32_t kMinMbWidth = 4096;

enum class IndexerSelectionMode : uint32_t {
  STRICT_AND_TIES,
  KEEP_ALL_VALID,
  KEEP_THRESHOLD_BIN,
};

struct IndexerSelectionState {
  uint32_t threshold;
  uint32_t threshold_mask;
  uint32_t remaining;
  IndexerSelectionMode mode;
  uint32_t strict_total;
  uint32_t strict_cursor;
  uint32_t has_low_bits;
  int32_t valid_len;
  uint32_t strict_prefix[kMbBlocks];
  uint32_t tie_prefix[kMbBlocks];
  uint32_t arrivals[4];  // One completion counter per refine or collect launch.
};

// Compute per-block exclusive strict and boundary-tie prefixes directly from
// the 16-CTA 256-bin histogram so stable compaction runs in one launch without
// an intermediate mask buffer.
__device__ __forceinline__ void update_block_strict_tie_prefixes(
    const uint32_t* __restrict__ part_hist,
    IndexerSelectionState* __restrict__ st,
    int32_t found_bin,
    bool accumulate_strict,
    bool read_volatile,
    int32_t tid,
    int32_t warp_id,
    int32_t lane,
    uint32_t* s_block_strict) {
  static_assert(kMbBlocks == 16);
  const IndexerSelectionMode mode = st->mode;
  const int32_t limit =
      (mode == IndexerSelectionMode::KEEP_ALL_VALID)
          ? 256
          : ((mode == IndexerSelectionMode::KEEP_THRESHOLD_BIN)
                 ? (found_bin + 1)
                 : found_bin);
  if (tid < 256) {
    const int32_t kb = tid >> 4;
    const int32_t sub = tid & 15;
    uint32_t local_strict = 0u;
    for (int32_t bin = sub; bin < limit; bin += 16) {
      local_strict += read_volatile
                          ? *reinterpret_cast<const volatile uint32_t*>(
                                part_hist + kb * 256 + bin)
                          : part_hist[kb * 256 + bin];
    }
#pragma unroll
    for (int32_t off = 8; off > 0; off >>= 1) {
      local_strict += __shfl_xor_sync(kFullWarp, local_strict, off);
    }
    if (sub == 0) {
      s_block_strict[kb] = local_strict;
    }
  }
  __syncthreads();
  if (warp_id == 0) {
    const uint32_t sb = (lane < kMbBlocks) ? s_block_strict[lane] : 0u;
    uint32_t sp = sb;
#pragma unroll
    for (int32_t off = 1; off < kMbBlocks; off <<= 1) {
      const uint32_t pr = __shfl_up_sync(kFullWarp, sp, off);
      if (lane >= off) {
        sp += pr;
      }
    }
    const bool need_ties =
        (mode == IndexerSelectionMode::STRICT_AND_TIES) && found_bin >= 0;
    const uint32_t tb =
        (need_ties && lane < kMbBlocks)
            ? (read_volatile ? *reinterpret_cast<const volatile uint32_t*>(
                                   part_hist + lane * 256 + found_bin)
                             : part_hist[lane * 256 + found_bin])
            : 0u;
    uint32_t tp = tb;
#pragma unroll
    for (int32_t off = 1; off < kMbBlocks; off <<= 1) {
      const uint32_t pr = __shfl_up_sync(kFullWarp, tp, off);
      if (lane >= off) {
        tp += pr;
      }
    }
    if (lane < kMbBlocks) {
      const uint32_t delta = sp - sb;
      st->strict_prefix[lane] =
          accumulate_strict ? (st->strict_prefix[lane] + delta) : delta;
      st->tie_prefix[lane] = need_ties ? (tp - tb) : 0u;
    }
  }
}

struct P0ArrivalsEntry {
  int32_t dev_index;
  musaStream_t stream;
  torch::Tensor counter;
};

// Per-(device, stream) monotonic arrival counters for the fused pass0+reduce
// kernel. Each stream warmed up outside graph capture gets its own counter so
// concurrent eager streams or graphs do not race. An uncached capturing stream
// returns nullptr and falls back to the stateless two-kernel histogram+reduce
// path without recording allocations or sharing cross-stream counters.
uint32_t* get_or_create_p0_arrivals(const torch::Device& device,
                                    musaStream_t stream) {
  static std::mutex mu;
  static std::vector<P0ArrivalsEntry> entries;
  const int32_t dev_index = static_cast<int32_t>(device.index());
  std::lock_guard<std::mutex> lock(mu);
  for (const auto& entry : entries) {
    if (entry.dev_index != dev_index) {
      continue;
    }
    if (entry.stream == stream) {
      return reinterpret_cast<uint32_t*>(entry.counter.data_ptr<int32_t>());
    }
  }
  if (is_stream_capturing()) {
    return nullptr;
  }
  torch::Tensor counter = torch::zeros(
      {kMaxMbQ}, torch::TensorOptions().dtype(torch::kInt32).device(device));
  uint32_t* const ptr =
      reinterpret_cast<uint32_t*>(counter.data_ptr<int32_t>());
  entries.push_back(P0ArrivalsEntry{dev_index, stream, std::move(counter)});
  return ptr;
}

// Fused pass0 histogram + last-CTA reduce for 16-block radix select.
template <typename VisibleT, bool Bf16Guaranteed, bool HasCand>
__global__ void __launch_bounds__(kThreads)
    indexer_multiblock_pass0_reduce_kernel(
        const float* __restrict__ scores,
        const bool* __restrict__ cand,
        const VisibleT* __restrict__ visible,
        uint32_t* __restrict__ part_hist0,
        uint32_t* __restrict__ part_low16,
        uint32_t* __restrict__ p0_arrivals,
        IndexerSelectionState* __restrict__ st,
        int32_t width,
        int32_t count,
        int32_t pos_ratio) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  scores += static_cast<int64_t>(q) * width;
  if constexpr (HasCand) {
    cand += static_cast<int64_t>(q) * width;
  }
  visible += q;
  part_hist0 += q * (kMbBlocks * 256);
  if constexpr (!Bf16Guaranteed) {
    part_low16 += q * kMbBlocks;
  }
  st += q;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t vis64 = resolve_visible_length(
      static_cast<int64_t>(visible[0]), pos_ratio, width);
  const int32_t valid_len = static_cast<int32_t>(vis64);
  const int32_t chunk = valid_len / kMbBlocks + (valid_len % kMbBlocks != 0);
  const int32_t c0 = b * chunk;
  const int32_t c1 = c0 + max(0, min(chunk, valid_len - c0));

  __shared__ uint32_t hp[8][256];
  __shared__ uint32_t s_low;
  __shared__ uint32_t s_is_last;
  __shared__ uint32_t s_wsum[8];
  __shared__ uint32_t s_wbase[8];
  __shared__ uint32_t s_total;
  __shared__ int32_t s_found;
  __shared__ uint32_t s_block_strict[kMbBlocks];
  for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) {
    hp[idx >> 8][idx & 255] = 0u;
  }
  if constexpr (!Bf16Guaranteed) {
    if (tid == 0) {
      s_low = 0u;
    }
  }
  __syncthreads();

  uint32_t local_low = 0u;
  const int32_t h_slot = warp_id & 7;
  uint32_t* const hist_row = hp[h_slot];
  static_assert(sizeof(bool) == 1);
  const bool aligned_vec =
      ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u) &&
      (!HasCand || ((reinterpret_cast<uintptr_t>(cand) & 3u) == 0u));
  const int32_t c0_vec = (c0 + 3) & ~3;
  const int32_t c1_vec = c1 & ~3;
  if (aligned_vec && c0_vec < c1_vec) {
    for (int32_t col = c0 + tid; col < c0_vec; col += kThreads) {
      if constexpr (HasCand) {
        if (!cand[col]) {
          continue;
        }
      }
      accumulate_pass0_score<Bf16Guaranteed>(scores[col], hist_row, local_low);
    }
    const float4* const scores_v4 = reinterpret_cast<const float4*>(scores);
    const uint32_t* const cand_u32 =
        HasCand ? reinterpret_cast<const uint32_t*>(cand) : nullptr;
    const int32_t v_end = c1_vec >> 2;
    for (int32_t v = (c0_vec >> 2) + tid; v < v_end; v += kThreads) {
      if constexpr (HasCand) {
        const uint32_t cv = cand_u32[v];
        if (cv == 0u) {
          continue;
        }
        const float4 sv = scores_v4[v];
        if ((cv & 0xFFu) != 0u) {
          accumulate_pass0_score<Bf16Guaranteed>(sv.x, hist_row, local_low);
        }
        if ((cv & 0xFF00u) != 0u) {
          accumulate_pass0_score<Bf16Guaranteed>(sv.y, hist_row, local_low);
        }
        if ((cv & 0xFF0000u) != 0u) {
          accumulate_pass0_score<Bf16Guaranteed>(sv.z, hist_row, local_low);
        }
        if ((cv & 0xFF000000u) != 0u) {
          accumulate_pass0_score<Bf16Guaranteed>(sv.w, hist_row, local_low);
        }
      } else {
        const float4 sv = scores_v4[v];
        accumulate_pass0_score<Bf16Guaranteed>(sv.x, hist_row, local_low);
        accumulate_pass0_score<Bf16Guaranteed>(sv.y, hist_row, local_low);
        accumulate_pass0_score<Bf16Guaranteed>(sv.z, hist_row, local_low);
        accumulate_pass0_score<Bf16Guaranteed>(sv.w, hist_row, local_low);
      }
    }
    for (int32_t col = c1_vec + tid; col < c1; col += kThreads) {
      if constexpr (HasCand) {
        if (!cand[col]) {
          continue;
        }
      }
      accumulate_pass0_score<Bf16Guaranteed>(scores[col], hist_row, local_low);
    }
  } else {
    for (int32_t col = c0 + tid; col < c1; col += kThreads) {
      if constexpr (HasCand) {
        if (!cand[col]) {
          continue;
        }
      }
      accumulate_pass0_score<Bf16Guaranteed>(scores[col], hist_row, local_low);
    }
  }
  if constexpr (!Bf16Guaranteed) {
    const uint32_t any_low = __any_sync(kFullWarp, local_low != 0u);
    if (lane == 0 && any_low != 0u) {
      atomicOr(&s_low, 1u);
    }
  }
  __syncthreads();

  if (tid < 256) {
    uint32_t sum = 0u;
#pragma unroll
    for (int32_t s = 0; s < 8; ++s) {
      sum += hp[s][tid];
    }
    *reinterpret_cast<volatile uint32_t*>(part_hist0 + b * 256 + tid) = sum;
    __threadfence();
  }
  if constexpr (!Bf16Guaranteed) {
    if (tid == 0) {
      *reinterpret_cast<volatile uint32_t*>(part_low16 + b) = s_low;
      __threadfence();
    }
  }
  __syncthreads();

  if (tid == 0) {
    __threadfence();
    const uint32_t fin = atomicAdd(&p0_arrivals[q], 1u) + 1u;
    s_is_last = ((fin % static_cast<uint32_t>(kMbBlocks)) == 0u) ? 1u : 0u;
  }
  __syncthreads();
  if (!s_is_last) {
    return;
  }
  __threadfence();

  uint32_t bin_c = 0u;
  uint32_t scan = 0u;
  if (tid < 256) {
#pragma unroll
    for (int32_t kb = 0; kb < kMbBlocks; ++kb) {
      bin_c += *reinterpret_cast<const volatile uint32_t*>(part_hist0 +
                                                           kb * 256 + tid);
    }
    scan = bin_c;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
      const uint32_t up = __shfl_up_sync(kFullWarp, scan, off);
      if (lane >= off) {
        scan += up;
      }
    }
    if (lane == 31) {
      s_wsum[warp_id] = scan;
    }
  }
  __syncthreads();

  if (warp_id == 0) {
    const uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
    uint32_t wi = ws;
#pragma unroll
    for (int32_t off = 1; off < 8; off <<= 1) {
      const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
      if (lane >= off) {
        wi += up;
      }
    }
    if (lane < 8) {
      s_wbase[lane] = wi - ws;
    }
    if (lane == 7) {
      s_total = wi;
    }
    uint32_t lv = 0u;
    if constexpr (!Bf16Guaranteed) {
      lv = (lane < kMbBlocks)
               ? *reinterpret_cast<const volatile uint32_t*>(part_low16 + lane)
               : 0u;
#pragma unroll
      for (int32_t off = 8; off > 0; off >>= 1) {
        lv |= __shfl_xor_sync(kFullWarp, lv, off);
      }
    }
    if (lane == 0) {
      st->valid_len = valid_len;
      st->has_low_bits = lv;
      st->strict_cursor = 0u;
      for (uint32_t& counter : st->arrivals) {
        counter = 0u;
      }
      s_found = -1;
    }
  }
  __syncthreads();

  const uint32_t total = s_total;
  const uint32_t ucount = static_cast<uint32_t>(count);
  if (total <= ucount) {
    if (tid == 0) {
      st->mode = IndexerSelectionMode::KEEP_ALL_VALID;
      st->threshold = 0u;
      st->threshold_mask = 0u;
      st->remaining = ucount;
      st->strict_total = total;
      s_found = 256;
    }
  } else if (tid < 256) {
    const uint32_t incl = scan + s_wbase[warp_id];
    const uint32_t excl = incl - bin_c;
    if (excl < ucount && incl >= ucount) {
      s_found = tid;
      const uint32_t p0 = static_cast<uint32_t>(tid) << 24;
      const uint32_t remaining = ucount - excl;
      st->threshold = p0;
      st->threshold_mask = 0xFF000000u;
      st->remaining = remaining;
      st->mode = (bin_c == remaining) ? IndexerSelectionMode::KEEP_THRESHOLD_BIN
                                      : IndexerSelectionMode::STRICT_AND_TIES;
      st->strict_total = excl;
    }
  }
  __syncthreads();
  update_block_strict_tie_prefixes(part_hist0,
                                   st,
                                   s_found,
                                   /*accumulate_strict=*/false,
                                   /*read_volatile=*/true,
                                   tid,
                                   warp_id,
                                   lane,
                                   s_block_strict);
}

// Port of the donor's full-precision 16-CTA radix select. Visible lengths
// are measured in score columns by the caller.
template <typename VisibleT>
__global__ void __launch_bounds__(kThreads) indexer_multiblock_histogram_kernel(
    const float* __restrict__ scores,
    const bool* __restrict__ cand,
    const VisibleT* __restrict__ visible,
    uint32_t* __restrict__ part_hist0,  // [Q, 16, 256]
    uint32_t* __restrict__ part_low16,  // [Q, 16]
    int32_t width,
    int32_t pos_ratio) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  scores += static_cast<int64_t>(q) * width;
  if (cand != nullptr) {
    cand += static_cast<int64_t>(q) * width;
  }
  visible += q;
  part_hist0 += q * (kMbBlocks * 256);
  part_low16 += q * kMbBlocks;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t vis64 = resolve_visible_length(
      static_cast<int64_t>(visible[0]), pos_ratio, width);
  const int32_t valid_len = static_cast<int32_t>(vis64);
  const int32_t chunk = valid_len / kMbBlocks + (valid_len % kMbBlocks != 0);
  const int32_t c0 = b * chunk;
  const int32_t c1 = c0 + max(0, min(chunk, valid_len - c0));

  __shared__ uint32_t hp[8][256];
  __shared__ uint32_t s_low;
  for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) {
    hp[idx >> 8][idx & 255] = 0u;
  }
  if (tid == 0) {
    s_low = 0u;
  }
  __syncthreads();

  uint32_t local_low = 0u;
  const int32_t h_slot = warp_id & 7;
  for (int32_t col = c0 + tid; col < c1; col += kThreads) {
    if (cand != nullptr && !cand[col]) {
      continue;
    }
    uint32_t desc, low16;
    if (!float_to_desc_key_finite(scores[col], desc, low16)) {
      continue;
    }
    local_low |= low16;
    atomicAdd(&hp[h_slot][(desc >> 24) & 0xFFu], 1u);
  }
  const uint32_t any_low = __any_sync(kFullWarp, local_low != 0u);
  if (lane == 0 && any_low) {
    atomicOr(&s_low, 1u);
  }
  __syncthreads();

  if (tid < 256) {
    uint32_t sum = 0u;
#pragma unroll
    for (int32_t s = 0; s < 8; ++s) {
      sum += hp[s][tid];
    }
    part_hist0[b * 256 + tid] = sum;
  }
  if (tid == 0) {
    part_low16[b] = s_low;
  }
}

template <typename VisibleT>
__global__ void __launch_bounds__(256)
    indexer_multiblock_reduce_kernel(const uint32_t* __restrict__ part_hist0,
                                     const uint32_t* __restrict__ part_low16,
                                     const VisibleT* __restrict__ visible,
                                     IndexerSelectionState* __restrict__ st,
                                     int32_t width,
                                     int32_t count,
                                     int32_t pos_ratio) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  part_hist0 += q * (kMbBlocks * 256);
  part_low16 += q * kMbBlocks;
  visible += q;
  st += q;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  uint32_t s = 0u;
#pragma unroll
  for (int32_t b = 0; b < kMbBlocks; ++b) {
    s += part_hist0[b * 256 + tid];
  }

  uint32_t v = s;
#pragma unroll
  for (int32_t off = 1; off < 32; off <<= 1) {
    const uint32_t prev = __shfl_up_sync(kFullWarp, v, off);
    if (lane >= off) {
      v += prev;
    }
  }
  __shared__ uint32_t warp_tot[8];
  __shared__ int32_t s_found;
  __shared__ uint32_t s_block_strict[kMbBlocks];
  if (lane == 31) {
    warp_tot[warp] = v;
  }
  __syncthreads();
  if (warp == 0) {
    uint32_t wt = (lane < 8) ? warp_tot[lane] : 0u;
#pragma unroll
    for (int32_t off = 1; off < 8; off <<= 1) {
      const uint32_t prev = __shfl_up_sync(kFullWarp, wt, off);
      if (lane >= off) {
        wt += prev;
      }
    }
    if (lane < 8) {
      warp_tot[lane] = wt;
    }
    // Also reduce part_low16 in parallel across lanes 0..kMbBlocks-1
    uint32_t lv = (lane < kMbBlocks) ? part_low16[lane] : 0u;
#pragma unroll
    for (int32_t off = 8; off > 0; off >>= 1) {
      lv |= __shfl_xor_sync(kFullWarp, lv, off);
    }
    if (lane == 0) {
      const int64_t vis64 = resolve_visible_length(
          static_cast<int64_t>(visible[0]), pos_ratio, width);
      st->valid_len = static_cast<int32_t>(vis64);
      st->has_low_bits = lv;
      st->strict_cursor = 0u;
      for (uint32_t& counter : st->arrivals) {
        counter = 0u;
      }
      s_found = -1;
    }
  }
  __syncthreads();

  const uint32_t total = warp_tot[7];
  const uint32_t ucount = static_cast<uint32_t>(count);
  if (total <= ucount) {
    if (tid == 0) {
      st->mode = IndexerSelectionMode::KEEP_ALL_VALID;
      st->threshold = 0u;
      st->threshold_mask = 0u;
      st->remaining = ucount;
      st->strict_total = total;
      s_found = 256;
    }
  } else {
    const uint32_t warp_base = (warp > 0) ? warp_tot[warp - 1] : 0u;
    const uint32_t inc = warp_base + v;
    const uint32_t exc = inc - s;
    if (exc < ucount && inc >= ucount) {
      s_found = tid;
      const uint32_t p0 = static_cast<uint32_t>(tid) << 24;
      const uint32_t remaining = ucount - exc;
      st->threshold = p0;
      st->threshold_mask = 0xFF000000u;
      st->remaining = remaining;
      st->mode = (s == remaining) ? IndexerSelectionMode::KEEP_THRESHOLD_BIN
                                  : IndexerSelectionMode::STRICT_AND_TIES;
      st->strict_total = exc;
    }
  }
  __syncthreads();
  update_block_strict_tie_prefixes(part_hist0,
                                   st,
                                   s_found,
                                   /*accumulate_strict=*/false,
                                   /*read_volatile=*/false,
                                   tid,
                                   warp,
                                   lane,
                                   s_block_strict);
}

template <int32_t Shift, bool HasCand>
__global__ void __launch_bounds__(kThreads)
    indexer_multiblock_refine_kernel(const float* __restrict__ scores,
                                     const bool* __restrict__ cand,
                                     IndexerSelectionState* __restrict__ st,
                                     uint32_t* __restrict__ part_hist1,
                                     int32_t width) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  scores += static_cast<int64_t>(q) * width;
  if constexpr (HasCand) {
    cand += static_cast<int64_t>(q) * width;
  }
  st += q;
  part_hist1 += q * (kMbBlocks * 256);
  static_assert(Shift == 16 || Shift == 8 || Shift == 0);
  if (st->mode != IndexerSelectionMode::STRICT_AND_TIES ||
      (Shift < 16 && st->has_low_bits == 0u)) {
    return;
  }
  constexpr uint32_t kPrefixMask = 0xFFFFFFFFu << (Shift + 8);
  constexpr uint32_t kCounter = (16 - Shift) / 8;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t valid_len = st->valid_len;
  const uint32_t prefix = st->threshold;
  const uint32_t remaining = st->remaining;
  const int32_t chunk = valid_len / kMbBlocks + (valid_len % kMbBlocks != 0);
  const int32_t c0 = b * chunk;
  const int32_t c1 = c0 + max(0, min(chunk, valid_len - c0));

  __shared__ uint32_t hp[8][256];
  __shared__ uint32_t s_is_last;
  __shared__ uint32_t s_wsum[8];
  __shared__ uint32_t s_wbase[8];
  __shared__ int32_t s_found;
  __shared__ uint32_t s_block_strict[kMbBlocks];
  for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) {
    hp[idx >> 8][idx & 255] = 0u;
  }
  __syncthreads();

  const int32_t h_slot = warp_id & 7;
  uint32_t* const hist_row = hp[h_slot];
  static_assert(sizeof(bool) == 1);
  const bool aligned_vec =
      ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u) &&
      (!HasCand || ((reinterpret_cast<uintptr_t>(cand) & 3u) == 0u));
  const int32_t c0_vec = (c0 + 3) & ~3;
  const int32_t c1_vec = c1 & ~3;
  if (aligned_vec && c0_vec < c1_vec) {
    for (int32_t col = c0 + tid; col < c0_vec; col += kThreads) {
      if constexpr (HasCand) {
        if (!cand[col]) {
          continue;
        }
      }
      accumulate_refine_score<Shift>(scores[col], prefix, hist_row);
    }
    const float4* const scores_v4 = reinterpret_cast<const float4*>(scores);
    const uint32_t* const cand_u32 =
        HasCand ? reinterpret_cast<const uint32_t*>(cand) : nullptr;
    const int32_t v_end = c1_vec >> 2;
    for (int32_t v = (c0_vec >> 2) + tid; v < v_end; v += kThreads) {
      if constexpr (HasCand) {
        const uint32_t cv = cand_u32[v];
        if (cv == 0u) {
          continue;
        }
        const float4 sv = scores_v4[v];
        if ((cv & 0xFFu) != 0u) {
          accumulate_refine_score<Shift>(sv.x, prefix, hist_row);
        }
        if ((cv & 0xFF00u) != 0u) {
          accumulate_refine_score<Shift>(sv.y, prefix, hist_row);
        }
        if ((cv & 0xFF0000u) != 0u) {
          accumulate_refine_score<Shift>(sv.z, prefix, hist_row);
        }
        if ((cv & 0xFF000000u) != 0u) {
          accumulate_refine_score<Shift>(sv.w, prefix, hist_row);
        }
      } else {
        const float4 sv = scores_v4[v];
        accumulate_refine_score<Shift>(sv.x, prefix, hist_row);
        accumulate_refine_score<Shift>(sv.y, prefix, hist_row);
        accumulate_refine_score<Shift>(sv.z, prefix, hist_row);
        accumulate_refine_score<Shift>(sv.w, prefix, hist_row);
      }
    }
    for (int32_t col = c1_vec + tid; col < c1; col += kThreads) {
      if constexpr (HasCand) {
        if (!cand[col]) {
          continue;
        }
      }
      accumulate_refine_score<Shift>(scores[col], prefix, hist_row);
    }
  } else {
    for (int32_t col = c0 + tid; col < c1; col += kThreads) {
      if constexpr (HasCand) {
        if (!cand[col]) {
          continue;
        }
      }
      accumulate_refine_score<Shift>(scores[col], prefix, hist_row);
    }
  }
  __syncthreads();
  if (tid < 256) {
    uint32_t sum = 0u;
#pragma unroll
    for (int32_t s = 0; s < 8; ++s) {
      sum += hp[s][tid];
    }
    // Publish each producer's histogram before this CTA announces completion.
    *reinterpret_cast<volatile uint32_t*>(part_hist1 + b * 256 + tid) = sum;
    __threadfence();
  }
  __syncthreads();

  if (tid == 0) {
    __threadfence();
    const uint32_t fin = atomicAdd(&st->arrivals[kCounter], 1u) + 1u;
    s_is_last = (fin == static_cast<uint32_t>(kMbBlocks)) ? 1u : 0u;
  }
  __syncthreads();
  if (!s_is_last) {
    return;
  }
  __threadfence();

  uint32_t bin_c = 0u;
  uint32_t scan = 0u;
  if (tid == 0) {
    s_found = -1;
  }
  if (tid < 256) {
#pragma unroll
    for (int32_t kb = 0; kb < kMbBlocks; ++kb) {
      bin_c += *reinterpret_cast<const volatile uint32_t*>(part_hist1 +
                                                           kb * 256 + tid);
    }
    scan = bin_c;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
      const uint32_t up = __shfl_up_sync(kFullWarp, scan, off);
      if (lane >= off) {
        scan += up;
      }
    }
    if (lane == 31) {
      s_wsum[warp_id] = scan;
    }
  }
  __syncthreads();
  if (warp_id == 0) {
    uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
    uint32_t wi = ws;
#pragma unroll
    for (int32_t off = 1; off < 8; off <<= 1) {
      const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
      if (lane >= off) {
        wi += up;
      }
    }
    if (lane < 8) {
      s_wbase[lane] = wi - ws;
    }
  }
  __syncthreads();
  if (tid < 256) {
    const uint32_t incl = scan + s_wbase[warp_id];
    const uint32_t excl = incl - bin_c;
    if (excl < remaining && incl >= remaining) {
      s_found = tid;
      const uint32_t r1 = remaining - excl;
      st->threshold = prefix | (static_cast<uint32_t>(tid) << Shift);
      st->threshold_mask = kPrefixMask | (0xFFu << Shift);
      st->remaining = r1;
      st->strict_total = st->strict_total + excl;
      st->mode = (bin_c == r1) ? IndexerSelectionMode::KEEP_THRESHOLD_BIN
                               : IndexerSelectionMode::STRICT_AND_TIES;
    }
  }
  __syncthreads();
  const int32_t fi = s_found;
  if (fi >= 0) {
    update_block_strict_tie_prefixes(part_hist1,
                                     st,
                                     fi,
                                     /*accumulate_strict=*/true,
                                     /*read_volatile=*/true,
                                     tid,
                                     warp_id,
                                     lane,
                                     s_block_strict);
  }
}

__global__ void __launch_bounds__(kThreads)
    indexer_multiblock_collect_sort_kernel(
        const float* __restrict__ scores,
        const bool* __restrict__ cand,
        IndexerSelectionState* __restrict__ st,
        int32_t* __restrict__ selected_buf,
        int32_t* __restrict__ out_row,
        int32_t width,
        int32_t count,
        int32_t sort_len) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  scores += static_cast<int64_t>(q) * width;
  if (cand != nullptr) {
    cand += static_cast<int64_t>(q) * width;
  }
  st += q;
  selected_buf += q * kMaxTopK;
  out_row += static_cast<int64_t>(q) * count;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t valid_len = st->valid_len;
  const int32_t chunk = valid_len / kMbBlocks + (valid_len % kMbBlocks != 0);
  const int32_t c0 = b * chunk;
  const int32_t c1 = c0 + max(0, min(chunk, valid_len - c0));
  const IndexerSelectionMode mode = st->mode;
  const uint32_t threshold = st->threshold;
  const uint32_t mask = st->threshold_mask;
  const uint32_t ucount = static_cast<uint32_t>(count);

  __shared__ uint32_t warp_counts[kWarps];
  __shared__ uint32_t warp_offsets[kWarps];
  __shared__ uint32_t s_tie_cur;
  __shared__ uint32_t s_is_last;
  __shared__ int32_t selected[kMaxTopK];

  if (mode == IndexerSelectionMode::KEEP_ALL_VALID ||
      mode == IndexerSelectionMode::KEEP_THRESHOLD_BIN) {
    for (int32_t base = c0; base < c1; base += kThreads) {
      const int32_t col = base + tid;
      bool pred = false;
      if (col < c1 && (cand == nullptr || cand[col])) {
        uint32_t desc, low16;
        if (float_to_desc_key_finite(scores[col], desc, low16)) {
          pred = (mode == IndexerSelectionMode::KEEP_ALL_VALID) ||
                 ((desc & mask) <= threshold);
        }
      }
      warp_collect_unordered(
          pred, col, lane, &st->strict_cursor, selected_buf, ucount);
    }
  } else {
    const uint32_t strict_total = st->strict_total;
    const uint32_t my_tie_start = st->tie_prefix[b];
    const uint32_t remaining = st->remaining;
    const bool need_ties = (my_tie_start < remaining);
    if (tid == 0) {
      s_tie_cur = my_tie_start;
    }
    __syncthreads();
    for (int32_t base = c0; base < c1; base += kThreads) {
      const int32_t col = base + tid;
      bool is_strict = false;
      bool is_tie = false;
      if (col < c1 && (cand == nullptr || cand[col])) {
        uint32_t desc, low16;
        if (float_to_desc_key_finite(scores[col], desc, low16)) {
          const uint32_t k = desc & mask;
          is_strict = k < threshold;
          is_tie = need_ties && k == threshold;
        }
      }
      warp_collect_unordered(
          is_strict, col, lane, &st->strict_cursor, selected_buf, strict_total);
      if (need_ties) {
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
          warp_counts[0] = s_tie_cur;
          s_tie_cur += acc;
        }
        __syncthreads();
        if (is_tie) {
          const uint32_t lane_mask = lane == 0 ? 0u : ((1u << lane) - 1u);
          const uint32_t t_idx =
              warp_counts[0] + warp_offsets[warp_id] +
              static_cast<uint32_t>(__popc(wmask & lane_mask));
          if (t_idx < remaining) {
            selected_buf[strict_total + t_idx] = col;
          }
        }
        __syncthreads();
      }
    }
  }

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const uint32_t fin = atomicAdd(&st->arrivals[3], 1u) + 1u;
    s_is_last = (fin == static_cast<uint32_t>(kMbBlocks)) ? 1u : 0u;
  }
  __syncthreads();
  if (!s_is_last) {
    return;
  }
  __threadfence();

  const int32_t n_sel = (mode == IndexerSelectionMode::KEEP_ALL_VALID)
                            ? min(static_cast<int32_t>(st->strict_total), count)
                            : count;
  for (int32_t i = tid; i < sort_len; i += kThreads) {
    selected[i] =
        (i < n_sel)
            ? *reinterpret_cast<const volatile int32_t*>(selected_buf + i)
            : INT32_MAX;
  }
  __syncthreads();
  sort_selected_indices(selected, sort_len, tid);
  for (int32_t i = tid; i < count; i += kThreads) {
    out_row[i] = i < n_sel ? selected[i] : -1;
  }
}

// Emit strict picks and boundary ties directly into column-ordered output using
// per-block prefixes precomputed by pass0/refine (no intermediate mask buffer).
template <bool HasCand>
__global__ void __launch_bounds__(kThreads)
    indexer_multiblock_stable_collect_kernel(
        const float* __restrict__ scores,
        const bool* __restrict__ candidates,
        const IndexerSelectionState* __restrict__ state,
        int32_t* __restrict__ output,
        int32_t width,
        int32_t count) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t block = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
  const IndexerSelectionState& st = state[row];
  const int32_t valid_len = st.valid_len;
  const int32_t chunk = valid_len / kMbBlocks + (valid_len % kMbBlocks != 0);
  const int32_t first_col = block * chunk;
  const int32_t block_len = max(0, min(chunk, valid_len - first_col));
  const IndexerSelectionMode mode = st.mode;
  const uint32_t threshold = st.threshold;
  const uint32_t prefix_mask = st.threshold_mask;
  const bool mode_ties = (mode == IndexerSelectionMode::STRICT_AND_TIES);
  const uint32_t ties_limit = mode_ties ? st.remaining : 0u;
  uint32_t strict_before = st.strict_prefix[block];
  uint32_t ties_before = mode_ties ? st.tie_prefix[block] : 0u;
  const int64_t score_offset = static_cast<int64_t>(row) * width;
  const float* const score_row = scores + score_offset;
  const bool* const cand_row = HasCand ? (candidates + score_offset) : nullptr;
  int32_t* const out_row = output + static_cast<int64_t>(row) * count;

  __shared__ uint32_t s_warp_strict[2][kWarps];
  __shared__ uint32_t s_warp_tie[2][kWarps];

  int32_t buf = 0;
  for (int32_t base = 0; base < block_len; base += kThreads) {
    const int32_t index = base + tid;
    bool keep = false;
    bool tie = false;
    const bool can_take_ties = mode_ties && (ties_before < ties_limit);
    if (index < block_len) {
      const int32_t col = first_col + index;
      if (!HasCand || cand_row[col]) {
        uint32_t desc = 0u;
        uint32_t low16 = 0u;
        if (float_to_desc_key_finite(score_row[col], desc, low16)) {
          const uint32_t prefix = desc & prefix_mask;
          keep = (mode == IndexerSelectionMode::KEEP_ALL_VALID) ||
                 (prefix < threshold) ||
                 (mode == IndexerSelectionMode::KEEP_THRESHOLD_BIN &&
                  prefix == threshold);
          tie = can_take_ties && (prefix == threshold);
        }
      }
    }
    const uint32_t strict_mask = __ballot_sync(kFullWarp, keep);
    const uint32_t tie_mask =
        can_take_ties ? __ballot_sync(kFullWarp, tie) : 0u;
    if (lane == 0) {
      s_warp_strict[buf][warp] = static_cast<uint32_t>(__popc(strict_mask));
      if (can_take_ties) {
        s_warp_tie[buf][warp] = static_cast<uint32_t>(__popc(tie_mask));
      }
    }
    __syncthreads();
    uint32_t warp_strict_off = 0u;
    uint32_t warp_tie_off = 0u;
    uint32_t chunk_strict = 0u;
    uint32_t chunk_tie = 0u;
#pragma unroll
    for (int32_t w = 0; w < kWarps; ++w) {
      const uint32_t ws = s_warp_strict[buf][w];
      if (w < warp) {
        warp_strict_off += ws;
      }
      chunk_strict += ws;
    }
    if (can_take_ties) {
#pragma unroll
      for (int32_t w = 0; w < kWarps; ++w) {
        const uint32_t wt = s_warp_tie[buf][w];
        if (w < warp) {
          warp_tie_off += wt;
        }
        chunk_tie += wt;
      }
    }
    if (keep || tie) {
      const uint32_t strict_off =
          strict_before + warp_strict_off +
          static_cast<uint32_t>(__popc(strict_mask & lane_mask));
      const uint32_t tie_off =
          can_take_ties ? (ties_before + warp_tie_off +
                           static_cast<uint32_t>(__popc(tie_mask & lane_mask)))
                        : ties_limit;
      if (keep) {
        const uint32_t accepted_ties_before = min(ties_limit, tie_off);
        out_row[strict_off + accepted_ties_before] = first_col + index;
      } else if (tie_off < ties_limit) {
        out_row[strict_off + tie_off] = first_col + index;
      }
    }
    strict_before += chunk_strict;
    ties_before += chunk_tie;
    buf ^= 1;
  }

  if (block == 0 && mode == IndexerSelectionMode::KEEP_ALL_VALID) {
    for (int32_t i = static_cast<int32_t>(st.strict_total) + tid; i < count;
         i += kThreads) {
      out_row[i] = -1;
    }
  }
}

template <typename VisibleT>
__global__ void __launch_bounds__(kThreads)
    indexer_candidates_native_kernel(const float* __restrict__ scores,
                                     const VisibleT* __restrict__ visible,
                                     bool* __restrict__ output,
                                     int32_t width,
                                     int32_t topk_blocks,
                                     int32_t block_size,
                                     int32_t num_blocks,
                                     int32_t pos_ratio) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;

  const float* score_row = scores + static_cast<int64_t>(row) * width;
  bool* out_row = output + static_cast<int64_t>(row) * width;

  const int64_t raw_in = static_cast<int64_t>(visible[row]);
  const int64_t vis_raw =
      pos_ratio > 0 ? resolve_visible_length(raw_in, pos_ratio, width) : raw_in;
  int64_t vis_clamped = vis_raw;
  if (vis_clamped < 0) {
    vis_clamped = 0;
  }
  if (vis_clamped > width) {
    vis_clamped = width;
  }
  const int32_t valid_len = static_cast<int32_t>(vis_clamped);
  const int32_t active_blocks =
      valid_len > 0 ? (valid_len + block_size - 1) / block_size : 0;
  const int64_t latest_blk = vis_raw > 0 ? (vis_raw - 1) / block_size : -1;

  __shared__ float blk_max[kMaxCandidateBlocks];
  __shared__ uint8_t blk_keep[kMaxCandidateBlocks];
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_mask;
  __shared__ uint32_t s_remaining;
  __shared__ uint32_t s_mode;
  __shared__ uint32_t s_low16_nonzero;

  // Step 1: compute per-block amax over [0, active_blocks).
  if (block_size == 8 && (reinterpret_cast<uintptr_t>(score_row) & 15u) == 0u) {
    const int32_t full_blocks = min(active_blocks, width >> 3);
    const float4* const score_vec = reinterpret_cast<const float4*>(score_row);
    const int32_t pair_id = tid >> 1;
    const int32_t half = tid & 1;
    constexpr int32_t kPairs = kThreads >> 1;
    for (int32_t base = 0; base < full_blocks; base += kPairs) {
      const int32_t b = base + pair_id;
      bool any_valid = false;
      float m = -INFINITY;
      if (b < full_blocks) {
        const float4 vec = score_vec[(b << 1) + half];
        update_block_max(vec.x, m, any_valid);
        update_block_max(vec.y, m, any_valid);
        update_block_max(vec.z, m, any_valid);
        update_block_max(vec.w, m, any_valid);
      }
      const float other_m = __shfl_xor_sync(kFullWarp, m, 1);
      const int32_t other_any =
          __shfl_xor_sync(kFullWarp, any_valid ? 1 : 0, 1);
      if (half == 0 && b < full_blocks) {
        if (other_any != 0) {
          if (!any_valid || other_m > m || isnan(other_m)) {
            m = other_m;
          }
        }
        if (static_cast<int64_t>(b) == latest_blk) {
          m = INFINITY;
        }
        blk_max[b] = m;
        blk_keep[b] = 0u;
      }
    }
    if (full_blocks < active_blocks && tid == 0) {
      const int32_t b = full_blocks;
      const int32_t start = b << 3;
      bool any_valid = false;
      float m = -INFINITY;
      for (int32_t c = start; c < width; ++c) {
        update_block_max(score_row[c], m, any_valid);
      }
      if (static_cast<int64_t>(b) == latest_blk) {
        m = INFINITY;
      }
      blk_max[b] = m;
      blk_keep[b] = 0u;
    }
  } else {
    for (int32_t b = tid; b < active_blocks; b += kThreads) {
      const int32_t start = b * block_size;
      const int32_t end = min(start + block_size, width);
      bool any_valid = false;
      float m = -INFINITY;
      for (int32_t c = start; c < end; ++c) {
        update_block_max(score_row[c], m, any_valid);
      }
      if (static_cast<int64_t>(b) == latest_blk) {
        m = INFINITY;
      }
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

      // Only the first eight warps participate in the 256-bin prefix scan.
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
          if (lane >= off) {
            scan += up;
          }
        }
        if (lane == 31) {
          s_wsum[warp] = scan;
        }
      }
      __syncthreads();
      if (warp == 0) {
        uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
        uint32_t wi = ws;
#pragma unroll
        for (int32_t off = 1; off < 8; off <<= 1) {
          const uint32_t up = __shfl_up_sync(kFullWarp, wi, off);
          if (lane >= off) {
            wi += up;
          }
        }
        if (lane < 8) {
          s_wbase[lane] = wi - ws;
        }
        if (lane == 7) {
          s_total = wi;
        }
      }
      __syncthreads();
      const uint32_t remaining = s_remaining;
      __syncthreads();
      if (pass == 0 && s_total <= static_cast<uint32_t>(count)) {
        if (tid == 0) {
          s_mode = 1u;
        }
      } else if (tid < 256) {
        const uint32_t incl = scan + s_wbase[warp];
        const uint32_t excl = incl - bin_c;
        const uint32_t rem = remaining;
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
      // Walk chunks in block order. Within each chunk use the ballot prefix to
      // keep the earliest blocks tied at the cutoff.
      __shared__ uint32_t s_ties_left;
      __shared__ uint32_t s_tie_wcnt[kWarps];
      if (tid == 0) {
        s_ties_left = s_remaining;
      }
      __syncthreads();
      const int32_t warp = tid >> 5;
      const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
      for (int32_t base = 0; base < active_blocks; base += kThreads) {
        const uint32_t rem_ties = s_ties_left;
        if (rem_ties == 0u) {
          break;
        }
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
        if (lane == 0) {
          s_tie_wcnt[warp] = static_cast<uint32_t>(__popc(ballot));
        }
        __syncthreads();
        uint32_t w_off = 0u;
#pragma unroll
        for (int32_t w = 0; w < kWarps; ++w) {
          if (w < warp) {
            w_off += s_tie_wcnt[w];
          }
        }
        if (is_tie) {
          const uint32_t my_rank =
              w_off + static_cast<uint32_t>(__popc(ballot & lane_mask));
          if (my_rank < rem_ties) {
            blk_keep[b] = 1u;
          }
        }
        if (tid == 0) {
          uint32_t chunk_ties = 0u;
#pragma unroll
          for (int32_t w = 0; w < kWarps; ++w) {
            chunk_ties += s_tie_wcnt[w];
          }
          s_ties_left = (chunk_ties >= rem_ties) ? 0u : (rem_ties - chunk_ties);
        }
        __syncthreads();
      }
    }
    __syncthreads();
  }

  static_assert(sizeof(bool) == 1);
  if (block_size == 8 && (reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u) {
    const int32_t vec16 = width >> 4;
    uint4* const out_vec = reinterpret_cast<uint4*>(out_row);
    for (int32_t v = tid; v < vec16; v += kThreads) {
      const int32_t b0 = v << 1;
      const int32_t b1 = b0 + 1;
      const uint32_t w0 =
          (b0 < active_blocks && blk_keep[b0] != 0u) ? 0x01010101u : 0u;
      const uint32_t w1 =
          (b1 < active_blocks && blk_keep[b1] != 0u) ? 0x01010101u : 0u;
      const uint4 packed{w0, w0, w1, w1};
      out_vec[v] = packed;
    }
    for (int32_t col = (vec16 << 4) + tid; col < width; col += kThreads) {
      const int32_t b = col >> 3;
      out_row[col] = (b < active_blocks && blk_keep[b] != 0u);
    }
  } else {
    for (int32_t col = tid; col < width; col += kThreads) {
      const int32_t b = block_size == 8 ? col >> 3 : col / block_size;
      out_row[col] = (b < active_blocks && blk_keep[b] != 0u);
    }
  }
}

__device__ __forceinline__ uint16_t w8q_float_to_desc16(float v) {
  if (!isfinite(v)) return 0xFFFFu;
  if (v == 0.0f) v = 0.0f;
  const uint32_t u = __float_as_uint(v);
  const uint32_t asc = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return static_cast<uint16_t>((~asc) >> 16);
}

template <typename VisibleT>
__global__ void __launch_bounds__(1024)
    w9y_smem_sel_1024_u32_kernel(const float* __restrict__ scores,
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
  __shared__ uint32_t s_total, s_bin0, s_rem0, s_thresh16, s_rem1, s_mode,
      s_sel_seen, s_tie_seen;

  const int32_t q = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const uint32_t lmask = (lane == 0) ? 0u : ((1u << lane) - 1u);

  const float* s_row = scores + static_cast<int64_t>(q) * width;
  const uint8_t* c_row = (cand != nullptr)
                             ? (reinterpret_cast<const uint8_t*>(cand) +
                                static_cast<int64_t>(q) * width)
                             : nullptr;
  int32_t* out_row = output + static_cast<int64_t>(q) * count;

  const int32_t valid_len = static_cast<int32_t>(resolve_visible_length(
      static_cast<int64_t>(visible[q]), pos_ratio, width));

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
      if (k0 != 0xFFFFu) {
        uint32_t b = k0 >> 8;
        if (b == 0x7Fu)
          ++my_zcnt;
        else
          atomicAdd(&hp[hs][b], 1u);
      }
      if (k1 != 0xFFFFu) {
        uint32_t b = k1 >> 8;
        if (b == 0x7Fu)
          ++my_zcnt;
        else
          atomicAdd(&hp[hs][b], 1u);
      }
      if (k2 != 0xFFFFu) {
        uint32_t b = k2 >> 8;
        if (b == 0x7Fu)
          ++my_zcnt;
        else
          atomicAdd(&hp[hs][b], 1u);
      }
      if (k3 != 0xFFFFu) {
        uint32_t b = k3 >> 8;
        if (b == 0x7Fu)
          ++my_zcnt;
        else
          atomicAdd(&hp[hs][b], 1u);
      }
    }
    const int32_t tc = (v4 << 2) + tid;
    if (tc < valid_len) {
      const uint16_t k16 = w8q_float_to_desc16(s_row[tc]);
      s_key[tc] = k16;
      if (k16 != 0xFFFFu) {
        uint32_t b = k16 >> 8;
        if (b == 0x7Fu)
          ++my_zcnt;
        else
          atomicAdd(&hp[hs][b], 1u);
      }
    }
  } else if (c_row == nullptr) {
    for (int32_t col = tid; col < valid_len; col += kT) {
      const uint16_t k16 = w8q_float_to_desc16(s_row[col]);
      s_key[col] = k16;
      if (k16 != 0xFFFFu) {
        uint32_t b = k16 >> 8;
        if (b == 0x7Fu)
          ++my_zcnt;
        else
          atomicAdd(&hp[hs][b], 1u);
      }
    }
  } else if (((reinterpret_cast<uintptr_t>(c_row) & 3u) == 0u) &&
             ((reinterpret_cast<uintptr_t>(s_row) & 15u) == 0u)) {
    const int32_t v4 = valid_len >> 2;
    const uint32_t* __restrict__ c4 = reinterpret_cast<const uint32_t*>(c_row);
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s_row);
    uint2* __restrict__ sk4 = reinterpret_cast<uint2*>(s_key);
    for (int32_t i = tid; i < v4; i += kT) {
      const uint32_t cm = __ldg(c4 + i);
      if (cm == 0u) {
        sk4[i] = make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
        continue;
      }
      const float4 v = __ldg(s4 + i);
      const uint16_t k0 =
          (cm & 0x000000FFu) ? w8q_float_to_desc16(v.x) : 0xFFFFu;
      const uint16_t k1 =
          (cm & 0x0000FF00u) ? w8q_float_to_desc16(v.y) : 0xFFFFu;
      const uint16_t k2 =
          (cm & 0x00FF0000u) ? w8q_float_to_desc16(v.z) : 0xFFFFu;
      const uint16_t k3 =
          (cm & 0xFF000000u) ? w8q_float_to_desc16(v.w) : 0xFFFFu;
      sk4[i] = make_uint2(
          static_cast<uint32_t>(k0) | (static_cast<uint32_t>(k1) << 16),
          static_cast<uint32_t>(k2) | (static_cast<uint32_t>(k3) << 16));
      if (k0 != 0xFFFFu) {
        uint32_t b = k0 >> 8;
        if (b == 0x7Fu)
          ++my_zcnt;
        else
          atomicAdd(&hp[hs][b], 1u);
      }
      if (k1 != 0xFFFFu) {
        uint32_t b = k1 >> 8;
        if (b == 0x7Fu)
          ++my_zcnt;
        else
          atomicAdd(&hp[hs][b], 1u);
      }
      if (k2 != 0xFFFFu) {
        uint32_t b = k2 >> 8;
        if (b == 0x7Fu)
          ++my_zcnt;
        else
          atomicAdd(&hp[hs][b], 1u);
      }
      if (k3 != 0xFFFFu) {
        uint32_t b = k3 >> 8;
        if (b == 0x7Fu)
          ++my_zcnt;
        else
          atomicAdd(&hp[hs][b], 1u);
      }
    }
    const int32_t tc = (v4 << 2) + tid;
    if (tc < valid_len) {
      uint16_t k16 = 0xFFFFu;
      if (c_row[tc]) {
        k16 = w8q_float_to_desc16(s_row[tc]);
        if (k16 != 0xFFFFu) {
          uint32_t b = k16 >> 8;
          if (b == 0x7Fu)
            ++my_zcnt;
          else
            atomicAdd(&hp[hs][b], 1u);
        }
      }
      s_key[tc] = k16;
    }
  } else {
    for (int32_t col = tid; col < valid_len; col += kT) {
      uint16_t k16 = 0xFFFFu;
      if (c_row[col]) {
        k16 = w8q_float_to_desc16(s_row[col]);
        if (k16 != 0xFFFFu) {
          uint32_t b = k16 >> 8;
          if (b == 0x7Fu)
            ++my_zcnt;
          else
            atomicAdd(&hp[hs][b], 1u);
        }
      }
      s_key[col] = k16;
    }
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1)
    my_zcnt += __shfl_down_sync(kFullWarp, my_zcnt, off);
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
    s_sel_seen = 0u;
    s_tie_seen = 0u;
    s_thresh16 = 0xFFFEu;
    s_rem1 = 0u;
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
        s_thresh16 = (tid == 255) ? 0xFFFEu
                                  : ((static_cast<uint32_t>(tid) << 8) | 0xFFu);
        s_mode = 2u;
      }
    }
  }
  __syncthreads();

  if (s_mode == 0u) {
    for (int32_t idx = tid; idx < 16 * 256; idx += kT)
      hp[idx >> 8][idx & 255] = 0u;
    __syncthreads();
    const uint32_t b0 = s_bin0;
    const int32_t v4 = valid_len >> 2;
    const uint2* __restrict__ sk4 = reinterpret_cast<const uint2*>(s_key);
    for (int32_t i = tid; i < v4; i += kT) {
      const uint2 p = sk4[i];
      const uint32_t k0 = p.x & 0xFFFFu, k1 = p.x >> 16, k2 = p.y & 0xFFFFu,
                     k3 = p.y >> 16;
      if (k0 != 0xFFFFu && (k0 >> 8) == b0) atomicAdd(&hp[hs][k0 & 0xFFu], 1u);
      if (k1 != 0xFFFFu && (k1 >> 8) == b0) atomicAdd(&hp[hs][k1 & 0xFFu], 1u);
      if (k2 != 0xFFFFu && (k2 >> 8) == b0) atomicAdd(&hp[hs][k2 & 0xFFu], 1u);
      if (k3 != 0xFFFFu && (k3 >> 8) == b0) atomicAdd(&hp[hs][k3 & 0xFFu], 1u);
    }
    const int32_t tc = (v4 << 2) + tid;
    if (tc < valid_len) {
      const uint32_t k16 = s_key[tc];
      if (k16 != 0xFFFFu && (k16 >> 8) == b0)
        atomicAdd(&hp[hs][k16 & 0xFFu], 1u);
    }
    __syncthreads();
    uint32_t bc1 = 0u, sc1 = 0u;
    if (tid < 256) {
      uint32_t s = 0u;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) s += hp[j][tid];
      bc1 = s;
      sc1 = bc1;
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

  // Deterministic single-pass strictly-ascending-index collection (zero
  // atomicAdd, zero sort needed!).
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
                      : ((mode == 2u) ? (k16 != 0xFFFFu && k16 <= thresh16)
                                      : (k16 < thresh16));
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
        const uint32_t tr =
            cur_tie + s_wbase[wid] + static_cast<uint32_t>(__popc(wmt & lmask));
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
      const uint32_t out_pos =
          cur_sel + s_wbase[wid] + static_cast<uint32_t>(__popc(wms & lmask));
      if (out_pos < ucount) out_row[out_pos] = col;
    }
    __syncthreads();
  }

  const uint32_t final_sel = s_sel_seen;
  for (int32_t i = static_cast<int32_t>(final_sel) + tid; i < count; i += kT) {
    out_row[i] = -1;
  }
}

torch::Tensor indexer_select_native_impl(
    const torch::Tensor& scores,
    const torch::Tensor& visible,
    int64_t topk,
    const std::optional<torch::Tensor>& candidates,
    bool bf16_scores_guaranteed,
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
  CHECK_GT(topk, 0);
  CHECK_LE(topk, kMaxTopK);
  CHECK_GE(pos_ratio, 0);
  CHECK_LE(pos_ratio, std::numeric_limits<int32_t>::max());
  const int32_t ratio_i32 = static_cast<int32_t>(pos_ratio);
  torch::DeviceGuard guard(scores.device());
  const torch::Tensor s_contig = scores.contiguous();
  const torch::Tensor v_contig = visible.contiguous();
  torch::Tensor c_contig;
  if (candidates.has_value()) {
    CHECK(candidates->defined());
    CHECK_EQ(candidates->device(), scores.device());
    CHECK_EQ(candidates->scalar_type(), torch::kBool);
    CHECK_EQ(candidates->sizes(), scores.sizes());
    c_contig = candidates->contiguous();
  }
  const int32_t width = static_cast<int32_t>(s_contig.size(1));
  const int32_t count = static_cast<int32_t>(std::min(topk, s_contig.size(1)));
  int32_t sort_len = 1;
  while (sort_len < count) {
    sort_len <<= 1;
  }
  torch::Tensor output = torch::empty({s_contig.size(0), count},
                                      s_contig.options().dtype(torch::kInt32));
  if (s_contig.size(0) == 0) {
    return output;
  }
  const bool* cand_ptr =
      c_contig.defined() ? c_contig.data_ptr<bool>() : nullptr;
  static const bool use_multiblock =
      util::get_bool_env("XLLM_DSV41_W5Q_MULTIBLOCK_SELECT", true);
  static const bool use_stable_compaction =
      util::get_bool_env("XLLM_DSV41_W9G_SELECT_NOSORT", false);
  static const int64_t max_multiblock_rows =
      util::get_int_env("XLLM_DSV41_W6D_MB_SELECT_MAX_Q", kMaxMbQ);
  const int64_t num_q = s_contig.size(0);
  const musaStream_t stream = current_musa_stream(s_contig.device());
  // Eagerly initialize a per-(device, stream) counter outside graph capture;
  // uncached capture streams receive nullptr and use the stateless path.
  uint32_t* const p0_arrivals =
      get_or_create_p0_arrivals(s_contig.device(), stream);
  if (!use_stable_compaction && bf16_scores_guaranteed && num_q >= 1 &&
      num_q <= 128 && width > 0 && count > 0 && width <= 32768 &&
      count <= kMaxTopK) {
    static std::once_flag w9y_smem_attr_once;
    std::call_once(w9y_smem_attr_once, []() {
      (void)musaFuncSetAttribute(w9y_smem_sel_1024_u32_kernel<int64_t>,
                                 musaFuncAttributeMaxDynamicSharedMemorySize,
                                 65536);
      (void)musaFuncSetAttribute(w9y_smem_sel_1024_u32_kernel<int32_t>,
                                 musaFuncAttributeMaxDynamicSharedMemorySize,
                                 65536);
    });
    const size_t smem_bytes =
        static_cast<size_t>((width + 3) & ~3) * sizeof(uint16_t);
    if (v_contig.scalar_type() == torch::kInt64) {
      w9y_smem_sel_1024_u32_kernel<int64_t>
          <<<static_cast<uint32_t>(num_q), 1024, smem_bytes, stream>>>(
              s_contig.data_ptr<float>(),
              cand_ptr,
              v_contig.data_ptr<int64_t>(),
              output.data_ptr<int32_t>(),
              width,
              count,
              ratio_i32);
    } else {
      w9y_smem_sel_1024_u32_kernel<int32_t>
          <<<static_cast<uint32_t>(num_q), 1024, smem_bytes, stream>>>(
              s_contig.data_ptr<float>(),
              cand_ptr,
              v_contig.data_ptr<int32_t>(),
              output.data_ptr<int32_t>(),
              width,
              count,
              ratio_i32);
    }
    check_musa_kernel_launch(
        "V4.1 W9Y 1024-thread zero-contention smem BF16 select");
    LOG_FIRST_N(INFO, 6) << "V41_W9Y_SMEM1024_SELECT_ACTIVE num_q=" << num_q
                         << " width=" << width << " count=" << count;
    return output;
  }
  if (use_multiblock && num_q <= max_multiblock_rows && num_q <= kMaxMbQ &&
      width >= kMinMbWidth &&
      width <= std::numeric_limits<int32_t>::max() - kThreads) {
    constexpr int64_t kHistogramWords = kMbBlocks * 256;
    constexpr int64_t kStateWords =
        sizeof(IndexerSelectionState) / sizeof(int32_t);
    static_assert(sizeof(IndexerSelectionState) % sizeof(int32_t) == 0);
    static_assert(alignof(IndexerSelectionState) <= alignof(int32_t));
    constexpr int64_t kThresholdWords =
        kHistogramWords + kMbBlocks + kStateWords;
    // Invocation-local scratch keeps graph/eager calls on different streams
    // independent. The first reduction initializes state and counters each
    // time.
    const int64_t selected_words = use_stable_compaction ? 0 : kMaxTopK;
    const torch::Tensor scratch =
        torch::empty({num_q * (kThresholdWords + selected_words)},
                     s_contig.options().dtype(torch::kInt32));
    int32_t* const storage = scratch.data_ptr<int32_t>();
    uint32_t* const hist = reinterpret_cast<uint32_t*>(storage);
    uint32_t* const low = hist + num_q * kHistogramWords;
    auto* const state =
        reinterpret_cast<IndexerSelectionState*>(low + num_q * kMbBlocks);
    const dim3 blocks(kMbBlocks, static_cast<uint32_t>(num_q));
    const dim3 rows(1u, static_cast<uint32_t>(num_q));
    const float* const values = s_contig.data_ptr<float>();
    const bool has_cand = (cand_ptr != nullptr);
    const auto start_selection = [&](auto visible_tag) {
      using VisibleT = decltype(visible_tag);
      const VisibleT* const lengths = v_contig.data_ptr<VisibleT>();
      if (p0_arrivals != nullptr) {
        if (bf16_scores_guaranteed) {
          if (has_cand) {
            indexer_multiblock_pass0_reduce_kernel<VisibleT, true, true>
                <<<blocks, kThreads, 0, stream>>>(values,
                                                  cand_ptr,
                                                  lengths,
                                                  hist,
                                                  nullptr,
                                                  p0_arrivals,
                                                  state,
                                                  width,
                                                  count,
                                                  ratio_i32);
          } else {
            indexer_multiblock_pass0_reduce_kernel<VisibleT, true, false>
                <<<blocks, kThreads, 0, stream>>>(values,
                                                  nullptr,
                                                  lengths,
                                                  hist,
                                                  nullptr,
                                                  p0_arrivals,
                                                  state,
                                                  width,
                                                  count,
                                                  ratio_i32);
          }
        } else {
          if (has_cand) {
            indexer_multiblock_pass0_reduce_kernel<VisibleT, false, true>
                <<<blocks, kThreads, 0, stream>>>(values,
                                                  cand_ptr,
                                                  lengths,
                                                  hist,
                                                  low,
                                                  p0_arrivals,
                                                  state,
                                                  width,
                                                  count,
                                                  ratio_i32);
          } else {
            indexer_multiblock_pass0_reduce_kernel<VisibleT, false, false>
                <<<blocks, kThreads, 0, stream>>>(values,
                                                  nullptr,
                                                  lengths,
                                                  hist,
                                                  low,
                                                  p0_arrivals,
                                                  state,
                                                  width,
                                                  count,
                                                  ratio_i32);
          }
        }
      } else {
        indexer_multiblock_histogram_kernel<VisibleT>
            <<<blocks, kThreads, 0, stream>>>(
                values, cand_ptr, lengths, hist, low, width, ratio_i32);
        indexer_multiblock_reduce_kernel<VisibleT><<<rows, 256, 0, stream>>>(
            hist, low, lengths, state, width, count, ratio_i32);
      }
    };
    if (v_contig.scalar_type() == torch::kInt64) {
      start_selection(int64_t{});
    } else {
      start_selection(int32_t{});
    }
    if (has_cand) {
      indexer_multiblock_refine_kernel<16, true>
          <<<blocks, kThreads, 0, stream>>>(
              values, cand_ptr, state, hist, width);
      if (!bf16_scores_guaranteed) {
        indexer_multiblock_refine_kernel<8, true>
            <<<blocks, kThreads, 0, stream>>>(
                values, cand_ptr, state, hist, width);
        indexer_multiblock_refine_kernel<0, true>
            <<<blocks, kThreads, 0, stream>>>(
                values, cand_ptr, state, hist, width);
      }
    } else {
      indexer_multiblock_refine_kernel<16, false>
          <<<blocks, kThreads, 0, stream>>>(
              values, nullptr, state, hist, width);
      if (!bf16_scores_guaranteed) {
        indexer_multiblock_refine_kernel<8, false>
            <<<blocks, kThreads, 0, stream>>>(
                values, nullptr, state, hist, width);
        indexer_multiblock_refine_kernel<0, false>
            <<<blocks, kThreads, 0, stream>>>(
                values, nullptr, state, hist, width);
      }
    }
    if (use_stable_compaction) {
      if (has_cand) {
        indexer_multiblock_stable_collect_kernel<true>
            <<<blocks, kThreads, 0, stream>>>(values,
                                              cand_ptr,
                                              state,
                                              output.data_ptr<int32_t>(),
                                              width,
                                              count);
      } else {
        indexer_multiblock_stable_collect_kernel<false>
            <<<blocks, kThreads, 0, stream>>>(values,
                                              nullptr,
                                              state,
                                              output.data_ptr<int32_t>(),
                                              width,
                                              count);
      }
      LOG_FIRST_N(INFO, 1) << "V41_W9G_STABLE_NOSORT_SELECT_ACTIVE num_q="
                           << num_q << " width=" << width << " fused3_stable=1";
    } else {
      int32_t* const selected = storage + num_q * kThresholdWords;
      indexer_multiblock_collect_sort_kernel<<<blocks, kThreads, 0, stream>>>(
          values,
          cand_ptr,
          state,
          selected,
          output.data_ptr<int32_t>(),
          width,
          count,
          sort_len);
    }
    check_musa_kernel_launch(
        "V4.1 W5Q full-precision multi-block indexer select");
    LOG_FIRST_N(INFO, 2) << "V41_W5Q_FP32_MULTIBLOCK_SELECT_ACTIVE num_q="
                         << num_q << " width=" << width << " count=" << count
                         << " bf16_2b=" << (bf16_scores_guaranteed ? 1 : 0)
                         << " fused_p0=" << (p0_arrivals != nullptr ? 1 : 0);
    return output;
  }
  if (v_contig.scalar_type() == torch::kInt64) {
    indexer_select_native_kernel<int64_t>
        <<<static_cast<uint32_t>(s_contig.size(0)),
           kThreads,
           0,
           current_musa_stream(s_contig.device())>>>(
            s_contig.data_ptr<float>(),
            cand_ptr,
            v_contig.data_ptr<int64_t>(),
            output.data_ptr<int32_t>(),
            width,
            count,
            sort_len,
            ratio_i32);
  } else {
    indexer_select_native_kernel<int32_t>
        <<<static_cast<uint32_t>(s_contig.size(0)),
           kThreads,
           0,
           current_musa_stream(s_contig.device())>>>(
            s_contig.data_ptr<float>(),
            cand_ptr,
            v_contig.data_ptr<int32_t>(),
            output.data_ptr<int32_t>(),
            width,
            count,
            sort_len,
            ratio_i32);
  }
  check_musa_kernel_launch("V4.1 native 2-pass radix indexer select");
  return output;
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
__global__ void __launch_bounds__(kThreads)
    indexer_candidates_native_wide_kernel(const float* __restrict__ scores,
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

  const int64_t row_stride =
      score_row_stride > 0 ? score_row_stride : static_cast<int64_t>(width);
  const float* score_row = scores + static_cast<int64_t>(row) * row_stride;
  bool* out_row = output + static_cast<int64_t>(row) * width;

  const int64_t vis_in = static_cast<int64_t>(visible[row]);
  const int64_t vis_raw =
      pos_ratio > 0 ? resolve_visible_length(vis_in, pos_ratio, width) : vis_in;
  const int64_t vis_clamped = resolve_visible_length(vis_in, pos_ratio, width);
  const int32_t valid_len = static_cast<int32_t>(vis_clamped);
  const int32_t active_blocks =
      valid_len > 0 ? (valid_len + block_size - 1) / block_size : 0;
  const int64_t latest_blk = vis_raw > 0 ? (vis_raw - 1) / block_size : -1;

  const int32_t count = min(topk_blocks, num_blocks);
  if (active_blocks <= count) {
    const int32_t active_end = min(active_blocks * block_size, width);
    for (int32_t b = tid; b < active_blocks; b += kThreads) {
      const float m = compute_candidate_block_max(
          score_row, b, block_size, width, latest_blk);
      uint32_t desc, low16;
      const bool keep = float_to_desc_key_allow_posinf(m, desc, low16);
      const int32_t start = b * block_size;
      const int32_t end = min(start + block_size, width);
      uint8_t* dst = reinterpret_cast<uint8_t*>(out_row) + start;
      if (block_size == 8 && start + 8 <= width &&
          (reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
        *reinterpret_cast<uint64_t*>(dst) = keep ? 0x0101010101010101ull : 0ull;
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
      const float m = compute_candidate_block_max(
          score_row, b, block_size, width, latest_blk);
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
      const float m = compute_candidate_block_max(
          score_row, b, block_size, width, latest_blk);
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
        *reinterpret_cast<uint64_t*>(dst) = keep ? 0x0101010101010101ull : 0ull;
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

}  // namespace

torch::Tensor deepseek_v41_indexer_select_native(
    const torch::Tensor& scores,
    const torch::Tensor& visible,
    int64_t topk,
    const std::optional<torch::Tensor>& candidates,
    int64_t pos_ratio) {
  return indexer_select_native_impl(scores,
                                    visible,
                                    topk,
                                    candidates,
                                    /*bf16_scores_guaranteed=*/false,
                                    pos_ratio);
}

torch::Tensor deepseek_v41_indexer_select_bf16_native(
    const torch::Tensor& scores,
    const torch::Tensor& visible,
    int64_t topk,
    const std::optional<torch::Tensor>& candidates,
    int64_t pos_ratio) {
  return indexer_select_native_impl(scores,
                                    visible,
                                    topk,
                                    candidates,
                                    /*bf16_scores_guaranteed=*/true,
                                    pos_ratio);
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
  CHECK_GE(pos_ratio, 0);
  CHECK_LE(pos_ratio, std::numeric_limits<int32_t>::max());
  const int32_t ratio_i32 = static_cast<int32_t>(pos_ratio);
  const int64_t num_blocks = (scores.size(1) + block_size - 1) / block_size;
  torch::DeviceGuard guard(scores.device());
  const torch::Tensor s_contig = scores.contiguous();
  const torch::Tensor v_contig = visible.contiguous();
  torch::Tensor output =
      torch::empty(s_contig.sizes(), s_contig.options().dtype(torch::kBool));
  if (s_contig.size(0) == 0) {
    return output;
  }
  if (num_blocks <= kMaxCandidateBlocks) {
    if (v_contig.scalar_type() == torch::kInt64) {
      indexer_candidates_native_kernel<int64_t>
          <<<static_cast<uint32_t>(s_contig.size(0)),
             kThreads,
             0,
             current_musa_stream(s_contig.device())>>>(
              s_contig.data_ptr<float>(),
              v_contig.data_ptr<int64_t>(),
              output.data_ptr<bool>(),
              static_cast<int32_t>(s_contig.size(1)),
              static_cast<int32_t>(topk_blocks),
              static_cast<int32_t>(block_size),
              static_cast<int32_t>(num_blocks),
              ratio_i32);
    } else {
      indexer_candidates_native_kernel<int32_t>
          <<<static_cast<uint32_t>(s_contig.size(0)),
             kThreads,
             0,
             current_musa_stream(s_contig.device())>>>(
              s_contig.data_ptr<float>(),
              v_contig.data_ptr<int32_t>(),
              output.data_ptr<bool>(),
              static_cast<int32_t>(s_contig.size(1)),
              static_cast<int32_t>(topk_blocks),
              static_cast<int32_t>(block_size),
              static_cast<int32_t>(num_blocks),
              ratio_i32);
    }
  } else {
    LOG_FIRST_N(INFO, 2) << "V41_NATIVE_CANDIDATES_WIDE queries="
                         << s_contig.size(0) << " width=" << s_contig.size(1)
                         << " num_blocks=" << num_blocks
                         << " topk_blocks=" << topk_blocks;
    if (v_contig.scalar_type() == torch::kInt64) {
      indexer_candidates_native_wide_kernel<int64_t>
          <<<static_cast<uint32_t>(s_contig.size(0)),
             kThreads,
             0,
             current_musa_stream(s_contig.device())>>>(
              s_contig.data_ptr<float>(),
              v_contig.data_ptr<int64_t>(),
              output.data_ptr<bool>(),
              static_cast<int32_t>(s_contig.size(1)),
              static_cast<int32_t>(topk_blocks),
              static_cast<int32_t>(block_size),
              static_cast<int32_t>(num_blocks),
              ratio_i32,
              /*score_row_stride=*/-1);
    } else {
      indexer_candidates_native_wide_kernel<int32_t>
          <<<static_cast<uint32_t>(s_contig.size(0)),
             kThreads,
             0,
             current_musa_stream(s_contig.device())>>>(
              s_contig.data_ptr<float>(),
              v_contig.data_ptr<int32_t>(),
              output.data_ptr<bool>(),
              static_cast<int32_t>(s_contig.size(1)),
              static_cast<int32_t>(topk_blocks),
              static_cast<int32_t>(block_size),
              static_cast<int32_t>(num_blocks),
              ratio_i32,
              /*score_row_stride=*/-1);
    }
  }
  check_musa_kernel_launch("V4.1 native 2-pass fused candidate mask expand");
  return output;
}

}  // namespace xllm::kernel::musa
