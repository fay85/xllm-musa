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
                                 int32_t sort_len) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;

  const float* score_row = scores + static_cast<int64_t>(row) * width;
  const bool* cand_row = candidates != nullptr
                             ? candidates + static_cast<int64_t>(row) * width
                             : nullptr;
  int32_t* out_row = output + static_cast<int64_t>(row) * count;

  int64_t vis64 = static_cast<int64_t>(visible[row]);
  if (vis64 < 0) vis64 = 0;
  if (vis64 > width) vis64 = width;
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
  uint32_t tie_prefix[kMbBlocks];
  uint32_t arrivals[4];  // One completion counter per refine or collect launch.
};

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
template <typename VisibleT, bool Bf16Guaranteed>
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
        int32_t count) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  scores += static_cast<int64_t>(q) * width;
  if (cand != nullptr) {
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
  int64_t vis64 = static_cast<int64_t>(visible[0]);
  if (vis64 < 0) {
    vis64 = 0;
  }
  if (vis64 > width) {
    vis64 = width;
  }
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
  for (int32_t col = c0 + tid; col < c1; col += kThreads) {
    if (cand != nullptr && !cand[col]) {
      continue;
    }
    uint32_t desc, low16;
    if (!float_to_desc_key_finite(scores[col], desc, low16)) {
      continue;
    }
    if constexpr (!Bf16Guaranteed) {
      local_low |= low16;
    }
    atomicAdd(&hp[h_slot][(desc >> 24) & 0xFFu], 1u);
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
    }
    return;
  }
  if (tid < 256) {
    const uint32_t incl = scan + s_wbase[warp_id];
    const uint32_t excl = incl - bin_c;
    if (excl < ucount && incl >= ucount) {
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
    int32_t width) {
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
  int64_t vis64 = static_cast<int64_t>(visible[0]);

  if (vis64 < 0) {
    vis64 = 0;
  }
  if (vis64 > width) {
    vis64 = width;
  }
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
                                     int32_t count) {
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
      int64_t vis64 = static_cast<int64_t>(visible[0]);

      if (vis64 < 0) {
        vis64 = 0;
      }
      if (vis64 > width) {
        vis64 = width;
      }
      st->valid_len = static_cast<int32_t>(vis64);
      st->has_low_bits = lv;
      st->strict_cursor = 0u;
      for (uint32_t& counter : st->arrivals) {
        counter = 0u;
      }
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
    }
    return;
  }
  const uint32_t warp_base = (warp > 0) ? warp_tot[warp - 1] : 0u;
  const uint32_t inc = warp_base + v;
  const uint32_t exc = inc - s;
  if (exc < ucount && inc >= ucount) {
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

template <int32_t Shift>
__global__ void __launch_bounds__(kThreads)
    indexer_multiblock_refine_kernel(const float* __restrict__ scores,
                                     const bool* __restrict__ cand,
                                     IndexerSelectionState* __restrict__ st,
                                     uint32_t* __restrict__ part_hist1,
                                     int32_t width) {
  const int32_t q = static_cast<int32_t>(blockIdx.y);
  scores += static_cast<int64_t>(q) * width;
  if (cand != nullptr) {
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
  for (int32_t idx = tid; idx < 8 * 256; idx += kThreads) {
    hp[idx >> 8][idx & 255] = 0u;
  }
  __syncthreads();

  const int32_t h_slot = warp_id & 7;
  for (int32_t col = c0 + tid; col < c1; col += kThreads) {
    if (cand != nullptr && !cand[col]) {
      continue;
    }
    uint32_t desc, low16;
    if (!float_to_desc_key_finite(scores[col], desc, low16)) {
      continue;
    }
    if ((desc & kPrefixMask) == prefix) {
      atomicAdd(&hp[h_slot][(desc >> Shift) & 0xFFu], 1u);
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
  if (fi >= 0 && warp_id == 0) {
    const uint32_t cb = (lane < kMbBlocks)
                            ? *reinterpret_cast<const volatile uint32_t*>(
                                  part_hist1 + lane * 256 + fi)
                            : 0u;
    uint32_t pv = cb;
#pragma unroll
    for (int32_t off = 1; off < kMbBlocks; off <<= 1) {
      const uint32_t pr = __shfl_up_sync(kFullWarp, pv, off);
      if (lane >= off) {
        pv += pr;
      }
    }
    if (lane < kMbBlocks) {
      st->tie_prefix[lane] = pv - cb;
    }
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

// Capture strict picks and boundary ties in column order. Each word belongs
// to one warp and each count belongs to one block, so producers never contend.
__global__ void __launch_bounds__(kThreads) indexer_compaction_mask_kernel(
    const float* __restrict__ scores,
    const bool* __restrict__ candidates,
    const IndexerSelectionState* __restrict__ state,
    uint2* __restrict__ masks,
    uint32_t* __restrict__ block_counts,
    int32_t width,
    int32_t words_per_block) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t block = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t valid_len = state[row].valid_len;
  const int32_t chunk = valid_len / kMbBlocks + (valid_len % kMbBlocks != 0);
  const int32_t first_col = block * chunk;
  const int32_t block_len = max(0, min(chunk, valid_len - first_col));
  const IndexerSelectionMode mode = state[row].mode;
  const uint32_t threshold = state[row].threshold;
  const uint32_t prefix_mask = state[row].threshold_mask;
  const bool needs_ties = mode == IndexerSelectionMode::STRICT_AND_TIES &&
                          state[row].tie_prefix[block] < state[row].remaining;
  const int64_t score_offset = static_cast<int64_t>(row) * width;
  const int32_t block_offset = row * kMbBlocks + block;
  uint2* const words =
      masks + static_cast<int64_t>(block_offset) * words_per_block;
  __shared__ uint32_t warp_counts[kWarps];
  uint32_t strict_count = 0u;

  for (int32_t base = 0; base < block_len; base += kThreads) {
    const int32_t index = base + tid;
    bool keep = false;
    bool tie = false;
    if (index < block_len) {
      const int64_t col = score_offset + first_col + index;
      if (candidates == nullptr || candidates[col]) {
        uint32_t desc, low16;
        if (float_to_desc_key_finite(scores[col], desc, low16)) {
          const uint32_t prefix = desc & prefix_mask;
          keep = mode == IndexerSelectionMode::KEEP_ALL_VALID ||
                 prefix < threshold ||
                 (mode == IndexerSelectionMode::KEEP_THRESHOLD_BIN &&
                  prefix == threshold);
          tie = needs_ties && prefix == threshold;
        }
      }
    }
    const uint32_t strict_mask = __ballot_sync(kFullWarp, keep);
    const uint32_t tie_mask = __ballot_sync(kFullWarp, tie);
    if (lane == 0 && index < block_len) {
      words[index >> 5] = make_uint2(strict_mask, tie_mask);
      strict_count += static_cast<uint32_t>(__popc(strict_mask));
    }
  }
  if (lane == 0) {
    warp_counts[warp] = strict_count;
  }
  __syncthreads();
  if (warp == 0) {
    uint32_t count = lane < kWarps ? warp_counts[lane] : 0u;
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset >>= 1) {
      count += __shfl_xor_sync(kFullWarp, count, offset);
    }
    if (lane == 0) {
      block_counts[block_offset] = count;
    }
  }
}

// The preceding kernel has published every block's counts and masks. Scan one
// warp of consecutive words at a time and write picks into disjoint intervals.
__global__ void __launch_bounds__(32) indexer_compaction_scatter_kernel(
    const IndexerSelectionState* __restrict__ state,
    const uint2* __restrict__ masks,
    const uint32_t* __restrict__ block_counts,
    int32_t* __restrict__ output,
    int32_t count,
    int32_t words_per_block) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t block = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t valid_len = state[row].valid_len;
  const int32_t chunk = valid_len / kMbBlocks + (valid_len % kMbBlocks != 0);
  const int32_t first_col = block * chunk;
  const int32_t block_len = max(0, min(chunk, valid_len - first_col));
  const int32_t word_count = (block_len + 31) / 32;
  const uint2* const words =
      masks + static_cast<int64_t>(row * kMbBlocks + block) * words_per_block;
  int32_t* const out_row = output + static_cast<int64_t>(row) * count;

  // Each block receives an exclusive count of earlier boundary ties.
  const IndexerSelectionMode mode = state[row].mode;
  const bool needs_ties = mode == IndexerSelectionMode::STRICT_AND_TIES;
  const uint32_t ties_limit = needs_ties ? state[row].remaining : 0u;
  uint32_t ties_before = needs_ties ? state[row].tie_prefix[block] : 0u;
  uint32_t strict_before =
      lane < block ? block_counts[row * kMbBlocks + lane] : 0u;
#pragma unroll
  for (int32_t offset = 16; offset > 0; offset >>= 1) {
    strict_before += __shfl_xor_sync(kFullWarp, strict_before, offset);
  }

  for (int32_t base = 0; base < word_count; base += 32) {
    const int32_t word = base + lane;
    const uint2 ballot = word < word_count ? words[word] : make_uint2(0u, 0u);
    const uint32_t strict_count = static_cast<uint32_t>(__popc(ballot.x));
    const uint32_t tie_count = static_cast<uint32_t>(__popc(ballot.y));
    uint32_t strict_scan = strict_count;
    uint32_t tie_scan = tie_count;
#pragma unroll
    for (int32_t offset = 1; offset < 32; offset <<= 1) {
      const uint32_t strict_up = __shfl_up_sync(kFullWarp, strict_scan, offset);
      const uint32_t tie_up = __shfl_up_sync(kFullWarp, tie_scan, offset);
      if (lane >= offset) {
        strict_scan += strict_up;
        tie_scan += tie_up;
      }
    }

    const uint32_t prior_ties =
        min(ties_limit, ties_before + tie_scan - tie_count);
    uint32_t available_ties = ties_limit - prior_ties;
    uint32_t position = strict_before + strict_scan - strict_count + prior_ties;
    uint32_t picks = ballot.x | ballot.y;
    while (picks != 0u) {
      const int32_t bit = __ffs(static_cast<int32_t>(picks)) - 1;
      picks &= picks - 1u;
      if ((ballot.x & (1u << bit)) != 0u) {
        out_row[position++] = first_col + 32 * word + bit;
      } else if (available_ties > 0u) {
        out_row[position++] = first_col + 32 * word + bit;
        --available_ties;
      }
    }
    strict_before += __shfl_sync(kFullWarp, strict_scan, 31);
    ties_before += __shfl_sync(kFullWarp, tie_scan, 31);
  }

  if (block == 0 && mode == IndexerSelectionMode::KEEP_ALL_VALID) {
    for (int32_t i = static_cast<int32_t>(state[row].strict_total) + lane;
         i < count;
         i += 32) {
      out_row[i] = -1;
    }
  }
}

void compact_selected_indices(const torch::Tensor& scores,
                              const bool* candidates,
                              const IndexerSelectionState* state,
                              const torch::Tensor& output,
                              musaStream_t stream) {
  constexpr int32_t kColumnsPerWord = kMbBlocks * 32;
  const int64_t rows = scores.size(0);
  const int64_t width = scores.size(1);
  const int32_t count = static_cast<int32_t>(output.size(1));
  const int32_t words_per_block =
      static_cast<int32_t>((width + kColumnsPerWord - 1) / kColumnsPerWord);
  const int64_t masks_words = rows * kMbBlocks * words_per_block * 2;
  const torch::Tensor scratch = torch::empty(
      {masks_words + rows * kMbBlocks}, scores.options().dtype(torch::kInt32));
  int32_t* const storage = scratch.data_ptr<int32_t>();
  uint2* const masks = reinterpret_cast<uint2*>(storage);
  uint32_t* const block_counts =
      reinterpret_cast<uint32_t*>(storage + masks_words);
  const dim3 grid(kMbBlocks, static_cast<uint32_t>(rows));
  indexer_compaction_mask_kernel<<<grid, kThreads, 0, stream>>>(
      scores.data_ptr<float>(),
      candidates,
      state,
      masks,
      block_counts,
      static_cast<int32_t>(width),
      words_per_block);
  indexer_compaction_scatter_kernel<<<grid, 32, 0, stream>>>(
      state,
      masks,
      block_counts,
      output.data_ptr<int32_t>(),
      count,
      words_per_block);
}

template <typename VisibleT>
__global__ void __launch_bounds__(kThreads)
    indexer_candidates_native_kernel(const float* __restrict__ scores,
                                     const VisibleT* __restrict__ visible,
                                     bool* __restrict__ output,
                                     int32_t width,
                                     int32_t topk_blocks,
                                     int32_t block_size,
                                     int32_t num_blocks) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;

  const float* score_row = scores + static_cast<int64_t>(row) * width;
  bool* out_row = output + static_cast<int64_t>(row) * width;

  const int64_t vis_raw = static_cast<int64_t>(visible[row]);
  int64_t vis_clamped = vis_raw;
  if (vis_clamped < 0) vis_clamped = 0;
  if (vis_clamped > width) vis_clamped = width;
  const int32_t valid_len = static_cast<int32_t>(vis_clamped);
  const int32_t active_blocks =
      valid_len > 0 ? (valid_len + block_size - 1) / block_size : 0;
  const int64_t latest_blk =
      vis_raw > 0 ? (vis_raw - 1) / block_size
                  : -((block_size - (vis_raw - 1) - 1) / block_size);

  __shared__ float blk_max[kMaxCandidateBlocks];
  __shared__ uint8_t blk_keep[kMaxCandidateBlocks];
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_mask;
  __shared__ uint32_t s_remaining;
  __shared__ uint32_t s_mode;
  __shared__ uint32_t s_low16_nonzero;

  // Step 1: compute per-block amax over [0, active_blocks).
  for (int32_t b = tid; b < active_blocks; b += kThreads) {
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
    if (static_cast<int64_t>(b) == latest_blk) {
      m = INFINITY;
    }
    blk_max[b] = m;
    blk_keep[b] = 0u;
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

  for (int32_t col = tid; col < width; col += kThreads) {
    const int32_t b = block_size == 8 ? col >> 3 : col / block_size;
    out_row[col] = (b < active_blocks && blk_keep[b] != 0u);
  }
}

torch::Tensor indexer_select_native_impl(
    const torch::Tensor& scores,
    const torch::Tensor& visible,
    int64_t topk,
    const std::optional<torch::Tensor>& candidates,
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
    const auto start_selection = [&](auto visible_tag) {
      using VisibleT = decltype(visible_tag);
      const VisibleT* const lengths = v_contig.data_ptr<VisibleT>();
      if (p0_arrivals != nullptr) {
        if (bf16_scores_guaranteed) {
          indexer_multiblock_pass0_reduce_kernel<VisibleT, true>
              <<<blocks, kThreads, 0, stream>>>(values,
                                                cand_ptr,
                                                lengths,
                                                hist,
                                                nullptr,
                                                p0_arrivals,
                                                state,
                                                width,
                                                count);
        } else {
          indexer_multiblock_pass0_reduce_kernel<VisibleT, false>
              <<<blocks, kThreads, 0, stream>>>(values,
                                                cand_ptr,
                                                lengths,
                                                hist,
                                                low,
                                                p0_arrivals,
                                                state,
                                                width,
                                                count);
        }
      } else {
        indexer_multiblock_histogram_kernel<VisibleT>
            <<<blocks, kThreads, 0, stream>>>(
                values, cand_ptr, lengths, hist, low, width);
        indexer_multiblock_reduce_kernel<VisibleT>
            <<<rows, 256, 0, stream>>>(hist, low, lengths, state, width, count);
      }
    };
    if (v_contig.scalar_type() == torch::kInt64) {
      start_selection(int64_t{});
    } else {
      start_selection(int32_t{});
    }
    indexer_multiblock_refine_kernel<16>
        <<<blocks, kThreads, 0, stream>>>(values, cand_ptr, state, hist, width);
    if (!bf16_scores_guaranteed) {
      indexer_multiblock_refine_kernel<8><<<blocks, kThreads, 0, stream>>>(
          values, cand_ptr, state, hist, width);
      indexer_multiblock_refine_kernel<0><<<blocks, kThreads, 0, stream>>>(
          values, cand_ptr, state, hist, width);
    }
    if (use_stable_compaction) {
      compact_selected_indices(s_contig, cand_ptr, state, output, stream);
      LOG_FIRST_N(INFO, 1) << "V41_W9G_STABLE_NOSORT_SELECT_ACTIVE num_q="
                           << num_q << " width=" << width;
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
            sort_len);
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
            sort_len);
  }
  check_musa_kernel_launch("V4.1 native 2-pass radix indexer select");
  return output;
}

}  // namespace

torch::Tensor deepseek_v41_indexer_select_native(
    const torch::Tensor& scores,
    const torch::Tensor& visible,
    int64_t topk,
    const std::optional<torch::Tensor>& candidates) {
  return indexer_select_native_impl(
      scores, visible, topk, candidates, /*bf16_scores_guaranteed=*/false);
}

torch::Tensor deepseek_v41_indexer_select_bf16_native(
    const torch::Tensor& scores,
    const torch::Tensor& visible,
    int64_t topk,
    const std::optional<torch::Tensor>& candidates) {
  return indexer_select_native_impl(
      scores, visible, topk, candidates, /*bf16_scores_guaranteed=*/true);
}

torch::Tensor deepseek_v41_indexer_candidates_native(
    const torch::Tensor& scores,
    const torch::Tensor& visible,
    int64_t topk_blocks,
    int64_t block_size) {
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
  CHECK_LE(num_blocks, kMaxCandidateBlocks);
  torch::DeviceGuard guard(scores.device());
  const torch::Tensor s_contig = scores.contiguous();
  const torch::Tensor v_contig = visible.contiguous();
  torch::Tensor output =
      torch::empty(s_contig.sizes(), s_contig.options().dtype(torch::kBool));
  if (s_contig.size(0) == 0) {
    return output;
  }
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
            static_cast<int32_t>(num_blocks));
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
            static_cast<int32_t>(num_blocks));
  }
  check_musa_kernel_launch("V4.1 native 2-pass fused candidate mask expand");
  return output;
}

}  // namespace xllm::kernel::musa
