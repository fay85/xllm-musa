/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#include "core/kernels/musa/deepseek_v41/deepseek_v41_indexer_topk.h"

#include <glog/logging.h>
#include <torch/utils.h>

#include <cmath>
#include <cstdint>
#include <limits>

#include "core/kernels/musa/musa_kernel_utils.h"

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
    int32_t sort_len) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;

  const float* score_row = scores + static_cast<int64_t>(row) * width;
  const bool* cand_row =
      candidates != nullptr ? candidates + static_cast<int64_t>(row) * width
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

  for (int32_t i = tid; i < count; i += kThreads) {
    out_row[i] = i < n_sel ? selected[i] : -1;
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

      if (tid == 0) {
        if (pass == 0) {
          uint32_t total = 0u;
          for (int32_t i = 0; i < 256; ++i) {
            total += hist[i];
          }
          if (total <= static_cast<uint32_t>(count)) {
            s_mode = 1u;
          }
        }
        if (s_mode == 0u) {
          uint32_t cum = 0u;
          const uint32_t rem = s_remaining;
          for (int32_t i = 0; i < 256; ++i) {
            const uint32_t c = hist[i];
            if (cum + c >= rem) {
              s_prefix = prefix | (static_cast<uint32_t>(i) << shift);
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
      __syncthreads();
      if (tid == 0) {
        uint32_t ties_left = s_remaining;
        for (int32_t b = 0; b < active_blocks && ties_left > 0u; ++b) {
          uint32_t desc, low16;
          if (float_to_desc_key_allow_posinf(blk_max[b], desc, low16) &&
              (desc & mask) == thresh) {
            blk_keep[b] = 1u;
            --ties_left;
          }
        }
      }
    }
    __syncthreads();
  }

  for (int32_t col = tid; col < width; col += kThreads) {
    const int32_t b = col / block_size;
    out_row[col] = (b < active_blocks && blk_keep[b] != 0u);
  }
}

}  // namespace

torch::Tensor deepseek_v41_indexer_select_native(
    const torch::Tensor& scores,
    const torch::Tensor& visible,
    int64_t topk,
    const std::optional<torch::Tensor>& candidates) {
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
  const bool* cand_ptr = c_contig.defined() ? c_contig.data_ptr<bool>() : nullptr;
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
