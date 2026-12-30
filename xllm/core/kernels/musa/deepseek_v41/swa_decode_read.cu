/* Copyright 2026 The xLLM Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
http://www.apache.org/licenses/LICENSE-2.0 Unless required by applicable law or
agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
or implied. See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#include <c10/macros/Macros.h>
#include <glog/logging.h>
#include <torch/utils.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "core/kernels/musa/deepseek_v41/swa_decode_read.h"
#include "core/kernels/musa/musa_kernel_utils.h"
#include "core/util/env_var.h"

namespace xllm::kernel::musa {
namespace {

__global__ void swa_draft_read_kernel(const c10::BFloat16* cache,
                                      const c10::BFloat16* current,
                                      const int64_t* table,
                                      const int64_t* previous_context,
                                      c10::BFloat16* rows,
                                      int64_t* picks,
                                      int64_t physical_blocks,
                                      int64_t block_size,
                                      int64_t table_columns,
                                      int64_t width,
                                      int64_t window,
                                      int64_t queries) {
  const int64_t context = previous_context[0];
  CUDA_KERNEL_ASSERT(context >= 0);
  const int64_t row = blockIdx.x;
  const int64_t position = context - window + row;
  int64_t slot = 0;
  if (row < window && position >= 0) {
    const int64_t block = table[(position / block_size) % table_columns];
    const int64_t read_block = block < 0 ? 0 : block;
    CUDA_KERNEL_ASSERT(read_block < physical_blocks);
    slot = read_block * block_size + position % block_size;
  }
  for (int64_t column = threadIdx.x; column < width; column += blockDim.x) {
    c10::BFloat16 value = static_cast<c10::BFloat16>(0.0f);
    if (row >= window) {
      value = current[(row - window) * width + column];
    } else if (position >= 0) {
      value = cache[slot * width + column];
    }
    rows[row * width + column] = value;
  }
  if (threadIdx.x < queries) {
    // Every draft query sees every proposed KV row, including future rows.
    picks[threadIdx.x * (window + queries) + row] = position >= 0 ? row : -1;
  }
}

template <bool PackSelected>
__device__ int64_t verify_pick(const int64_t* extra,
                               int64_t position,
                               int64_t window,
                               int64_t compressed_start,
                               int64_t compressed_rows,
                               int64_t extra_columns,
                               int64_t query,
                               int64_t column) {
  if (column < window) {
    return position + query - window + 1 + column >= 0 ? query + column + 1
                                                       : -1;
  }
  const int64_t offset = query * extra_columns + column - window;
  const int64_t selected = extra[offset];
  return selected >= 0 && selected < compressed_rows
             ? compressed_start + (PackSelected ? offset : selected)
             : -1;
}

__device__ int64_t verify_write_slot(const int64_t* table,
                                     int64_t position,
                                     int64_t physical_blocks,
                                     int64_t block_size,
                                     int64_t table_columns) {
  const int64_t block = table[(position / block_size) % table_columns];
  CUDA_KERNEL_ASSERT(block < physical_blocks);
  // The existing scatter filters the negative slots.
  return block * block_size + position % block_size;
}

template <typename TableT>
__device__ __forceinline__ int64_t verify_write_slot_t(const TableT* table,
                                                       int64_t position,
                                                       int64_t physical_blocks,
                                                       int64_t block_size,
                                                       int64_t table_columns) {
  int64_t blk_idx = 0;
  int64_t blk_off = 0;
  if ((block_size & (block_size - 1)) == 0 && position >= 0) {
    const int64_t shift = __ffsll(block_size) - 1;
    blk_idx = position >> shift;
    blk_off = position & (block_size - 1);
  } else {
    blk_idx = position / block_size;
    blk_off = position % block_size;
  }
  const int64_t block = static_cast<int64_t>(table[blk_idx % table_columns]);
  CUDA_KERNEL_ASSERT(block < physical_blocks);
  return block * block_size + blk_off;
}

__device__ __forceinline__ void copy_bf16_row_warp(const c10::BFloat16* source,
                                                   c10::BFloat16* dst_row,
                                                   int64_t width,
                                                   int32_t lane,
                                                   bool allow_ldg = true) {
  if ((width & 7) == 0 && ((reinterpret_cast<uintptr_t>(dst_row) |
                            reinterpret_cast<uintptr_t>(source)) &
                           15u) == 0u) {
    const int64_t vec_width = width >> 3;
    uint4* const dst_vec = reinterpret_cast<uint4*>(dst_row);
    const uint4* const src_vec = reinterpret_cast<const uint4*>(source);
    const uint4 zero_vec = make_uint4(0u, 0u, 0u, 0u);
    if (src_vec == nullptr) {
      for (int64_t v = lane; v < vec_width; v += 32) {
        dst_vec[v] = zero_vec;
      }
    } else if (vec_width == 64) {
      const uint4 v0 = allow_ldg ? __ldg(src_vec + lane) : src_vec[lane];
      const uint4 v1 =
          allow_ldg ? __ldg(src_vec + lane + 32) : src_vec[lane + 32];
      dst_vec[lane] = v0;
      dst_vec[lane + 32] = v1;
    } else {
      for (int64_t v = lane; v < vec_width; v += 32) {
        dst_vec[v] = allow_ldg ? __ldg(src_vec + v) : src_vec[v];
      }
    }
  } else {
    for (int64_t col = lane; col < width; col += 32) {
      dst_row[col] =
          (source == nullptr) ? static_cast<c10::BFloat16>(0.0f) : source[col];
    }
  }
}

__device__ __forceinline__ void copy_bf16_row_warp_dual(
    const c10::BFloat16* source,
    c10::BFloat16* dst_row,
    c10::BFloat16* scatter_dst,
    int64_t width,
    int32_t lane,
    bool allow_ldg = true) {
  if (scatter_dst == nullptr) {
    copy_bf16_row_warp(source, dst_row, width, lane, allow_ldg);
    return;
  }
  if ((width & 7) == 0 && ((reinterpret_cast<uintptr_t>(dst_row) |
                            reinterpret_cast<uintptr_t>(source) |
                            reinterpret_cast<uintptr_t>(scatter_dst)) &
                           15u) == 0u) {
    const int64_t vec_width = width >> 3;
    uint4* const dst_vec = reinterpret_cast<uint4*>(dst_row);
    uint4* const sc_vec = reinterpret_cast<uint4*>(scatter_dst);
    const uint4* const src_vec = reinterpret_cast<const uint4*>(source);
    const uint4 zero_vec = make_uint4(0u, 0u, 0u, 0u);
    if (src_vec == nullptr) {
      for (int64_t v = lane; v < vec_width; v += 32) {
        dst_vec[v] = zero_vec;
        sc_vec[v] = zero_vec;
      }
    } else if (vec_width == 64) {
      const uint4 v0 = allow_ldg ? __ldg(src_vec + lane) : src_vec[lane];
      const uint4 v1 =
          allow_ldg ? __ldg(src_vec + lane + 32) : src_vec[lane + 32];
      dst_vec[lane] = v0;
      sc_vec[lane] = v0;
      dst_vec[lane + 32] = v1;
      sc_vec[lane + 32] = v1;
    } else {
      for (int64_t v = lane; v < vec_width; v += 32) {
        const uint4 val = allow_ldg ? __ldg(src_vec + v) : src_vec[v];
        dst_vec[v] = val;
        sc_vec[v] = val;
      }
    }
  } else {
    for (int64_t col = lane; col < width; col += 32) {
      const c10::BFloat16 val =
          (source == nullptr) ? static_cast<c10::BFloat16>(0.0f) : source[col];
      dst_row[col] = val;
      scatter_dst[col] = val;
    }
  }
}

__device__ __forceinline__ int32_t map_tree_comp_source_id(int64_t sel,
                                                           int64_t q_local,
                                                           int64_t start,
                                                           int64_t pos4,
                                                           int64_t pos5,
                                                           int64_t s_slot,
                                                           int64_t ratio,
                                                           int64_t committed) {
  if (sel < 0 || sel >= committed) {
    return -1;
  }
  if (ratio == 2) {
    const int64_t m = start >> 1;
    if (q_local >= 4 && sel == s_slot) {
      return static_cast<int32_t>(committed + 2);
    }
    if (sel == m) {
      return static_cast<int32_t>(committed);
    }
    if (sel == m + 1) {
      return static_cast<int32_t>(committed + 1);
    }
    return static_cast<int32_t>(sel);
  }
  if (q_local >= 4 && sel == pos5) {
    return static_cast<int32_t>(committed + 5);
  }
  if (q_local >= 4 && sel == pos4) {
    return static_cast<int32_t>(committed + 4);
  }
  if (sel >= start && sel < start + 4) {
    return static_cast<int32_t>(committed + (sel - start));
  }
  return static_cast<int32_t>(sel);
}

// 4 rows/CTA (1 warp/row) SWA-only tree refresh and slot computation.
template <typename TableT, typename PosT>
__global__ void __launch_bounds__(128) swa_verify_refresh_tree_fast_kernel(
    c10::BFloat16* cache,
    const c10::BFloat16* __restrict__ current,
    const TableT* __restrict__ table,
    const PosT* __restrict__ positions,
    c10::BFloat16* __restrict__ rows_inout,
    int64_t* __restrict__ slots_out,
    int64_t physical_blocks,
    int64_t block_size,
    int64_t table_columns,
    int64_t width,
    int64_t window,
    int64_t queries,
    int64_t rows_per_req,
    bool fuse_branch_a_scatter) {
  const int64_t req = static_cast<int64_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  if (row >= window + queries) {
    return;
  }
  const int64_t q_base = req * queries;
  const int64_t row_base = req * rows_per_req;
  const TableT* const req_table = table + req * table_columns;
  const int64_t position = static_cast<int64_t>(positions[q_base]);
  CUDA_KERNEL_ASSERT(position >= 0);

  const c10::BFloat16* source = nullptr;
  c10::BFloat16* scatter_dst = nullptr;
  if (row < window) {
    const int64_t history_position = position - window + row;
    if (history_position >= 0) {
      int64_t h_blk = 0;
      int64_t h_off = 0;
      if ((block_size & (block_size - 1)) == 0) {
        const int64_t shift = __ffsll(block_size) - 1;
        h_blk = history_position >> shift;
        h_off = history_position & (block_size - 1);
      } else {
        h_blk = history_position / block_size;
        h_off = history_position % block_size;
      }
      const int64_t block =
          static_cast<int64_t>(req_table[h_blk % table_columns]);
      if (block >= 0) {
        CUDA_KERNEL_ASSERT(block < physical_blocks);
        const int64_t physical = block * block_size + h_off;
        source = cache + physical * width;
      }
    }
  } else {
    const int64_t q_local = row - window;
    const int64_t q_idx = q_base + q_local;
    source = current + q_idx * width;
    const int64_t cur_pos = static_cast<int64_t>(positions[q_idx]);
    const int64_t slot = verify_write_slot_t(
        req_table, cur_pos, physical_blocks, block_size, table_columns);
    if (lane == 0 && slots_out != nullptr) {
      slots_out[q_idx] = slot;
    }
    if (fuse_branch_a_scatter) {
      const bool is_linear =
          (queries <= 4) ||
          (static_cast<int64_t>(positions[q_base + 4]) == position + 4);
      if ((q_local < 4 || is_linear) && slot >= 0 &&
          slot < physical_blocks * block_size) {
        scatter_dst = cache + slot * width;
      }
    }
  }
  c10::BFloat16* const dst_row = rows_inout + (row_base + row) * width;
  const bool allow_ldg = !(fuse_branch_a_scatter && row < window);
  copy_bf16_row_warp_dual(source, dst_row, scatter_dst, width, lane, allow_ldg);
}

template <typename TableT, typename PosT>
__global__ void __launch_bounds__(256)
    swa_tree_picks_only_kernel(const TableT* __restrict__ swa_table,
                               const PosT* __restrict__ positions,
                               int32_t* __restrict__ picks_out,
                               int64_t* __restrict__ slots_out,
                               int64_t swa_blocks,
                               int64_t swa_page,
                               int64_t swa_cols,
                               int64_t window,
                               int64_t rows_per_req,
                               int64_t padded_stride) {
  constexpr int64_t kQueries = 6;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t req = static_cast<int64_t>(blockIdx.x);
  const int64_t q_base = req * kQueries;
  const int64_t row_base = req * rows_per_req;
  const int64_t start = static_cast<int64_t>(positions[q_base]);
  const int64_t tail_start =
      static_cast<int64_t>(positions[q_base + 4]) - start;
  const int64_t total_picks = kQueries * padded_stride;
  for (int64_t p = tid; p < total_picks; p += 256) {
    const int64_t q = p / padded_stride;
    const int64_t col = p - q * padded_stride;
    int32_t pick = -1;
    if (col < window) {
      const bool is_tail = q >= 4;
      const int64_t logical_row = is_tail ? (tail_start + q - 4) : q;
      const int64_t off = logical_row - window + 1 + col;
      if (start + off >= 0) {
        const int64_t packed =
            (is_tail && off >= tail_start) ? (off + 4 - tail_start) : off;
        pick = static_cast<int32_t>(row_base + window + packed);
      }
    }
    picks_out[(q_base + q) * padded_stride + col] = pick;
  }
  if (tid < kQueries) {
    const TableT* const req_table = swa_table + req * swa_cols;
    const int64_t cur_pos = static_cast<int64_t>(positions[q_base + tid]);
    slots_out[q_base + tid] =
        verify_write_slot_t(req_table, cur_pos, swa_blocks, swa_page, swa_cols);
  }
}

// O(1) lock-free 8KB shared-memory bitmap deduplication for unified Q6 trees.
// Encodes regular paged compressed keys as [0, committed) and unified per-req
// tail keys as [committed, committed + tail_rows) so main/side branch tails
// sharing a logical slot never alias.
template <typename ExtraT, typename TableT, typename PosT, typename SideT>
__global__ void __launch_bounds__(256)
    swa_tree_paged_dedup_bitmap_kernel(const TableT* __restrict__ swa_table,
                                       const PosT* __restrict__ positions,
                                       const SideT* __restrict__ side_slots,
                                       const ExtraT* __restrict__ extra_picks,
                                       int32_t* __restrict__ unique_ids_out,
                                       int32_t* __restrict__ num_uniq_out,
                                       int32_t* __restrict__ picks_out,
                                       int64_t* __restrict__ slots_out,
                                       int64_t swa_blocks,
                                       int64_t swa_page,
                                       int64_t swa_cols,
                                       int64_t committed,
                                       int64_t tail_rows,
                                       int64_t ratio,
                                       int64_t window,
                                       int64_t extra_cols,
                                       int64_t rows_per_req,
                                       int64_t padded_stride) {
  constexpr int32_t kWords = 2048;  // 65536 bits = 8 KB
  constexpr int64_t kQueries = 6;
  __shared__ uint32_t s_bm[kWords];
  __shared__ uint16_t s_pref[kWords];
  __shared__ uint32_t s_wsum[8];
  __shared__ uint32_t s_wbase[8];
  __shared__ uint32_t s_total;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t req = static_cast<int64_t>(blockIdx.x);
  const int64_t q_base = req * kQueries;
  const int64_t row_base = req * rows_per_req;
  const int64_t max_extra = kQueries * extra_cols;
  const int64_t compressed_start = window + kQueries;
  const int32_t num_words =
      static_cast<int32_t>((committed + tail_rows + 31) >> 5);

  for (int32_t w = tid; w < num_words; w += 256) {
    s_bm[w] = 0u;
  }
  __syncthreads();

  const ExtraT* const req_extra = extra_picks + q_base * extra_cols;
  const int64_t start = static_cast<int64_t>(positions[q_base]);
  const int64_t pos4 = static_cast<int64_t>(positions[q_base + 4]);
  const int64_t pos5 = static_cast<int64_t>(positions[q_base + 5]);
  const int64_t s_slot = static_cast<int64_t>(side_slots[req]);
  const int64_t tail_start = pos4 - start;

  const int32_t extra_cols_i = static_cast<int32_t>(extra_cols);
  for (int32_t q_local = 0; q_local < static_cast<int32_t>(kQueries);
       ++q_local) {
    const ExtraT* const q_extra = req_extra + q_local * extra_cols_i;
    for (int32_t c = tid; c < extra_cols_i; c += 256) {
      const int64_t sel = static_cast<int64_t>(q_extra[c]);
      const int32_t src_id = map_tree_comp_source_id(
          sel, q_local, start, pos4, pos5, s_slot, ratio, committed);
      if (src_id >= 0) {
        atomicOr(&s_bm[src_id >> 5], 1u << (src_id & 31));
      }
    }
  }
  __syncthreads();

  int32_t* const req_u = unique_ids_out + req * max_extra;
  // Single-pass 8-words-per-thread scan reduces barriers from 24 to 3.
  uint32_t bm_regs[8];
  uint32_t word_cnt = 0u;
  const int32_t word_base = tid << 3;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t w = word_base + i;
    const uint32_t bits = (w < num_words) ? s_bm[w] : 0u;
    bm_regs[i] = bits;
    word_cnt += static_cast<uint32_t>(__popc(bits));
  }
  uint32_t sc = word_cnt;
#pragma unroll
  for (int32_t off = 1; off < 32; off <<= 1) {
    const uint32_t up = __shfl_up_sync(0xffffffffu, sc, off);
    if (lane >= off) {
      sc += up;
    }
  }
  if (lane == 31) {
    s_wsum[warp] = sc;
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
    uint32_t wi = ws;
#pragma unroll
    for (int32_t off = 1; off < 8; off <<= 1) {
      const uint32_t up = __shfl_up_sync(0xffffffffu, wi, off);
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
  uint32_t pos = s_wbase[warp] + (sc - word_cnt);
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t w = word_base + i;
    if (w < num_words) {
      s_pref[w] = static_cast<uint16_t>(pos);
      uint32_t m = bm_regs[i];
      while (m != 0u) {
        const int32_t b = __ffs(static_cast<int>(m)) - 1;
        req_u[pos++] = (w << 5) | b;
        m &= (m - 1u);
      }
    }
  }
  if (tid == 0) {
    num_uniq_out[req] = static_cast<int32_t>(s_total);
  }
  __syncthreads();

  const int32_t stride_i = static_cast<int32_t>(window + extra_cols);
  const int32_t window_i = static_cast<int32_t>(window);
  const int32_t padded_stride_i = static_cast<int32_t>(padded_stride);
  for (int32_t q = 0; q < static_cast<int32_t>(kQueries); ++q) {
    const bool is_tail = q >= 4;
    const int64_t logical_row = is_tail ? (tail_start + q - 4) : q;
    const ExtraT* const q_extra = req_extra + q * extra_cols_i;
    int32_t* const q_picks = picks_out + (q_base + q) * padded_stride;
    for (int32_t col = tid; col < padded_stride_i; col += 256) {
      int32_t pick = -1;
      if (col < window_i) {
        const int64_t off = logical_row - window + 1 + col;
        if (start + off >= 0) {
          const int64_t packed =
              (is_tail && off >= tail_start) ? (off + 4 - tail_start) : off;
          pick = static_cast<int32_t>(row_base + window + packed);
        }
      } else if (col < stride_i) {
        const int64_t sel = static_cast<int64_t>(q_extra[col - window_i]);
        const int32_t src_id = map_tree_comp_source_id(
            sel, q, start, pos4, pos5, s_slot, ratio, committed);
        if (src_id >= 0) {
          const int32_t w = src_id >> 5;
          const int32_t b = src_id & 31;
          const uint32_t mask = (b == 0) ? 0u : ((1u << b) - 1u);
          const int32_t slot =
              static_cast<int32_t>(s_pref[w]) + __popc(s_bm[w] & mask);
          pick = static_cast<int32_t>(row_base + compressed_start + slot);
        }
      }
      q_picks[col] = pick;
    }
  }

  if (tid < kQueries) {
    const TableT* const req_table = swa_table + req * swa_cols;
    const int64_t cur_pos = static_cast<int64_t>(positions[q_base + tid]);
    slots_out[q_base + tid] =
        verify_write_slot_t(req_table, cur_pos, swa_blocks, swa_page, swa_cols);
  }
}

// 2-barrier shared-memory hash-table deduplication for unified Q6 trees when
// max_extra <= 3072. Every pick resolves to the same source KV vector.
template <typename ExtraT, typename TableT, typename PosT, typename SideT>
__global__ void __launch_bounds__(256)
    swa_tree_paged_dedup_hash_kernel(const TableT* __restrict__ swa_table,
                                     const PosT* __restrict__ positions,
                                     const SideT* __restrict__ side_slots,
                                     const ExtraT* __restrict__ extra_picks,
                                     int32_t* __restrict__ unique_ids_out,
                                     int32_t* __restrict__ num_uniq_out,
                                     int32_t* __restrict__ picks_out,
                                     int64_t* __restrict__ slots_out,
                                     int64_t swa_blocks,
                                     int64_t swa_page,
                                     int64_t swa_cols,
                                     int64_t committed,
                                     int64_t ratio,
                                     int64_t window,
                                     int64_t extra_cols,
                                     int64_t rows_per_req,
                                     int64_t padded_stride) {
  constexpr int32_t kHtSize = 4096;
  constexpr uint32_t kHtMask = static_cast<uint32_t>(kHtSize - 1);
  constexpr int64_t kQueries = 6;
  __shared__ int32_t ht_key[kHtSize];
  __shared__ int16_t ht_slot[kHtSize];
  __shared__ int32_t s_num_uniq;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  for (int32_t i = tid; i < kHtSize; i += 256) {
    ht_key[i] = -1;
  }
  if (tid == 0) {
    s_num_uniq = 0;
  }
  __syncthreads();

  const int64_t req = static_cast<int64_t>(blockIdx.x);
  const int64_t q_base = req * kQueries;
  const int64_t row_base = req * rows_per_req;
  const int64_t max_extra = kQueries * extra_cols;
  const int64_t compressed_start = window + kQueries;
  const ExtraT* const req_extra = extra_picks + q_base * extra_cols;
  int32_t* const req_u = unique_ids_out + req * max_extra;

  const int64_t start = static_cast<int64_t>(positions[q_base]);
  const int64_t pos4 = static_cast<int64_t>(positions[q_base + 4]);
  const int64_t pos5 = static_cast<int64_t>(positions[q_base + 5]);
  const int64_t s_slot = static_cast<int64_t>(side_slots[req]);
  const int64_t tail_start = pos4 - start;

  const int32_t extra_cols_i = static_cast<int32_t>(extra_cols);
  for (int32_t q_local = 0; q_local < static_cast<int32_t>(kQueries);
       ++q_local) {
    const ExtraT* const q_extra = req_extra + q_local * extra_cols_i;
    for (int32_t c = tid; c < extra_cols_i; c += 256) {
      const int64_t sel = static_cast<int64_t>(q_extra[c]);
      const int32_t src_id = map_tree_comp_source_id(
          sel, q_local, start, pos4, pos5, s_slot, ratio, committed);
      if (src_id >= 0) {
        uint32_t h = (static_cast<uint32_t>(src_id) * 2654435761u) & kHtMask;
        while (true) {
          const int32_t cur = ht_key[h];
          if (cur == src_id) {
            break;
          }
          if (cur == -1) {
            const int32_t prev = atomicCAS(&ht_key[h], -1, src_id);
            if (prev == -1) {
              const int32_t u = atomicAdd(&s_num_uniq, 1);
              ht_slot[h] = static_cast<int16_t>(u);
              req_u[u] = src_id;
              break;
            }
            if (prev == src_id) {
              break;
            }
          }
          h = (h + 1u) & kHtMask;
        }
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    num_uniq_out[req] = s_num_uniq;
  }

  const int32_t stride_i = static_cast<int32_t>(window + extra_cols);
  const int32_t window_i = static_cast<int32_t>(window);
  const int32_t padded_stride_i = static_cast<int32_t>(padded_stride);
  for (int32_t q = 0; q < static_cast<int32_t>(kQueries); ++q) {
    const bool is_tail = q >= 4;
    const int64_t logical_row = is_tail ? (tail_start + q - 4) : q;
    const ExtraT* const q_extra = req_extra + q * extra_cols_i;
    int32_t* const q_picks = picks_out + (q_base + q) * padded_stride;
    for (int32_t col = tid; col < padded_stride_i; col += 256) {
      int32_t pick = -1;
      if (col < window_i) {
        const int64_t off = logical_row - window + 1 + col;
        if (start + off >= 0) {
          const int64_t packed =
              (is_tail && off >= tail_start) ? (off + 4 - tail_start) : off;
          pick = static_cast<int32_t>(row_base + window + packed);
        }
      } else if (col < stride_i) {
        const int64_t sel = static_cast<int64_t>(q_extra[col - window_i]);
        const int32_t src_id = map_tree_comp_source_id(
            sel, q, start, pos4, pos5, s_slot, ratio, committed);
        if (src_id >= 0) {
          uint32_t h = (static_cast<uint32_t>(src_id) * 2654435761u) & kHtMask;
          while (ht_key[h] != src_id) {
            h = (h + 1u) & kHtMask;
          }
          pick = static_cast<int32_t>(row_base + compressed_start +
                                      static_cast<int32_t>(ht_slot[h]));
        }
      }
      q_picks[col] = pick;
    }
  }

  if (tid < kQueries) {
    const TableT* const req_table = swa_table + req * swa_cols;
    const int64_t cur_pos = static_cast<int64_t>(positions[q_base + tid]);
    slots_out[q_base + tid] =
        verify_write_slot_t(req_table, cur_pos, swa_blocks, swa_page, swa_cols);
  }
}

// 4 rows/CTA (1 warp/row) bounded grid-stride copy with early exit above
// active deduplicated rows.
template <typename TableT, typename CompTableT, typename PosT>
__global__ void __launch_bounds__(128) swa_tree_paged_copy_dedup_kernel(
    c10::BFloat16* swa_cache,
    const c10::BFloat16* __restrict__ current,
    const TableT* __restrict__ swa_table,
    const PosT* __restrict__ positions,
    const c10::BFloat16* __restrict__ comp_cache,
    const CompTableT* __restrict__ comp_table,
    const c10::BFloat16* __restrict__ tail_keys,
    const int32_t* __restrict__ unique_ids,
    const int32_t* __restrict__ num_uniq,
    c10::BFloat16* __restrict__ rows_out,
    int64_t swa_blocks,
    int64_t swa_page,
    int64_t swa_cols,
    int64_t comp_blocks,
    int64_t comp_page,
    int64_t comp_cols,
    int64_t committed,
    int64_t tail_rows,
    int64_t width,
    int64_t window,
    int64_t max_extra,
    int64_t rows_per_req,
    bool fuse_branch_a_scatter) {
  constexpr int64_t kQueries = 6;
  const int64_t req = static_cast<int64_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int64_t compressed_start = window + kQueries;
  const int64_t active_rows =
      compressed_start + static_cast<int64_t>(num_uniq[req]);
  const int64_t row_step = static_cast<int64_t>(gridDim.x) * 4;
  const int64_t q_base = req * kQueries;
  const int64_t row_base = req * rows_per_req;
  const int64_t start = static_cast<int64_t>(positions[q_base]);
  const bool is_linear =
      static_cast<int64_t>(positions[q_base + 4]) == start + 4;
  const TableT* const req_swa_table = swa_table + req * swa_cols;
  const CompTableT* const req_comp_table = comp_table + req * comp_cols;
  const int32_t* const req_unique = unique_ids + req * max_extra;

  for (int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
       row < active_rows;
       row += row_step) {
    const c10::BFloat16* source = nullptr;
    c10::BFloat16* scatter_dst = nullptr;
    if (row < window) {
      const int64_t history_pos = start - window + row;
      if (history_pos >= 0) {
        const int64_t block = static_cast<int64_t>(
            req_swa_table[(history_pos / swa_page) % swa_cols]);
        if (block >= 0) {
          CUDA_KERNEL_ASSERT(block < swa_blocks);
          source =
              swa_cache + (block * swa_page + history_pos % swa_page) * width;
        }
      }
    } else if (row < compressed_start) {
      const int64_t q_local = row - window;
      const int64_t q_idx = q_base + q_local;
      source = current + q_idx * width;
      if (fuse_branch_a_scatter && (q_local < 4 || is_linear)) {
        const int64_t cur_pos = static_cast<int64_t>(positions[q_idx]);
        const int64_t slot = verify_write_slot_t(
            req_swa_table, cur_pos, swa_blocks, swa_page, swa_cols);
        if (slot >= 0 && slot < swa_blocks * swa_page) {
          scatter_dst = swa_cache + slot * width;
        }
      }
    } else {
      const int64_t src_id =
          static_cast<int64_t>(req_unique[row - compressed_start]);
      if (src_id >= committed) {
        const int64_t tail_idx = src_id - committed;
        if (tail_idx < tail_rows) {
          source = tail_keys + (req * tail_rows + tail_idx) * width;
        }
      } else if (src_id >= 0) {
        const int64_t page_idx = min(src_id / comp_page, comp_cols - 1);
        const int64_t kblock = static_cast<int64_t>(req_comp_table[page_idx]);
        if (kblock >= 0 && kblock < comp_blocks) {
          source =
              comp_cache + (kblock * comp_page + (src_id % comp_page)) * width;
        }
      }
    }
    c10::BFloat16* const dst_row = rows_out + (row_base + row) * width;
    const bool allow_ldg = !(fuse_branch_a_scatter && row < window);
    copy_bf16_row_warp_dual(
        source, dst_row, scatter_dst, width, lane, allow_ldg);
  }
}

// Non-deduplicating fallback for contexts exceeding the 65536-bit bitmap.
template <typename ExtraT, typename TableT, typename PosT>
__global__ void __launch_bounds__(256)
    swa_tree_paged_nodup_picks_kernel(const TableT* __restrict__ swa_table,
                                      const PosT* __restrict__ positions,
                                      const ExtraT* __restrict__ extra_picks,
                                      int32_t* __restrict__ picks_out,
                                      int64_t* __restrict__ slots_out,
                                      int64_t swa_blocks,
                                      int64_t swa_page,
                                      int64_t swa_cols,
                                      int64_t committed,
                                      int64_t window,
                                      int64_t extra_cols,
                                      int64_t rows_per_req,
                                      int64_t padded_stride) {
  constexpr int64_t kQueries = 6;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t req = static_cast<int64_t>(blockIdx.x);
  const int64_t q_base = req * kQueries;
  const int64_t row_base = req * rows_per_req;
  const int64_t start = static_cast<int64_t>(positions[q_base]);
  const int64_t tail_start =
      static_cast<int64_t>(positions[q_base + 4]) - start;
  const int64_t stride = window + extra_cols;
  const int64_t total_picks = kQueries * padded_stride;
  const ExtraT* const req_extra = extra_picks + q_base * extra_cols;
  for (int64_t p = tid; p < total_picks; p += 256) {
    const int64_t q = p / padded_stride;
    const int64_t col = p - q * padded_stride;
    int32_t pick = -1;
    if (col < window) {
      const bool is_tail = q >= 4;
      const int64_t logical_row = is_tail ? (tail_start + q - 4) : q;
      const int64_t off = logical_row - window + 1 + col;
      if (start + off >= 0) {
        const int64_t packed =
            (is_tail && off >= tail_start) ? (off + 4 - tail_start) : off;
        pick = static_cast<int32_t>(row_base + window + packed);
      }
    } else if (col < stride) {
      const int64_t offset = q * extra_cols + (col - window);
      const int64_t sel = static_cast<int64_t>(req_extra[offset]);
      if (sel >= 0 && sel < committed) {
        pick = static_cast<int32_t>(row_base + window + kQueries + offset);
      }
    }
    picks_out[(q_base + q) * padded_stride + col] = pick;
  }
  if (tid < kQueries) {
    const TableT* const req_table = swa_table + req * swa_cols;
    const int64_t cur_pos = static_cast<int64_t>(positions[q_base + tid]);
    slots_out[q_base + tid] =
        verify_write_slot_t(req_table, cur_pos, swa_blocks, swa_page, swa_cols);
  }
}

template <typename ExtraT,
          typename TableT,
          typename CompTableT,
          typename PosT,
          typename SideT>
__global__ void __launch_bounds__(128) swa_tree_paged_copy_nodup_kernel(
    c10::BFloat16* swa_cache,
    const c10::BFloat16* __restrict__ current,
    const TableT* __restrict__ swa_table,
    const PosT* __restrict__ positions,
    const c10::BFloat16* __restrict__ comp_cache,
    const CompTableT* __restrict__ comp_table,
    const c10::BFloat16* __restrict__ tail_keys,
    const SideT* __restrict__ side_slots,
    const ExtraT* __restrict__ extra_picks,
    c10::BFloat16* __restrict__ rows_out,
    int64_t swa_blocks,
    int64_t swa_page,
    int64_t swa_cols,
    int64_t comp_blocks,
    int64_t comp_page,
    int64_t comp_cols,
    int64_t committed,
    int64_t tail_rows,
    int64_t ratio,
    int64_t width,
    int64_t window,
    int64_t extra_cols,
    int64_t rows_per_req,
    bool fuse_branch_a_scatter) {
  constexpr int64_t kQueries = 6;
  const int64_t req = static_cast<int64_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int64_t compressed_start = window + kQueries;
  const int64_t row_step = static_cast<int64_t>(gridDim.x) * 4;
  const int64_t q_base = req * kQueries;
  const int64_t row_base = req * rows_per_req;
  const int64_t start = static_cast<int64_t>(positions[q_base]);
  const int64_t pos4 = static_cast<int64_t>(positions[q_base + 4]);
  const int64_t pos5 = static_cast<int64_t>(positions[q_base + 5]);
  const bool is_linear = (pos4 == start + 4);
  const int64_t s_slot = static_cast<int64_t>(side_slots[req]);
  const TableT* const req_swa_table = swa_table + req * swa_cols;
  const CompTableT* const req_comp_table = comp_table + req * comp_cols;
  const ExtraT* const req_extra = extra_picks + q_base * extra_cols;

  for (int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
       row < rows_per_req;
       row += row_step) {
    const c10::BFloat16* source = nullptr;
    c10::BFloat16* scatter_dst = nullptr;
    if (row < window) {
      const int64_t history_pos = start - window + row;
      if (history_pos >= 0) {
        const int64_t block = static_cast<int64_t>(
            req_swa_table[(history_pos / swa_page) % swa_cols]);
        if (block >= 0) {
          CUDA_KERNEL_ASSERT(block < swa_blocks);
          source =
              swa_cache + (block * swa_page + history_pos % swa_page) * width;
        }
      }
    } else if (row < compressed_start) {
      const int64_t q_local = row - window;
      const int64_t q_idx = q_base + q_local;
      source = current + q_idx * width;
      if (fuse_branch_a_scatter && (q_local < 4 || is_linear)) {
        const int64_t cur_pos = static_cast<int64_t>(positions[q_idx]);
        const int64_t slot = verify_write_slot_t(
            req_swa_table, cur_pos, swa_blocks, swa_page, swa_cols);
        if (slot >= 0 && slot < swa_blocks * swa_page) {
          scatter_dst = swa_cache + slot * width;
        }
      }
    } else {
      const int64_t offset = row - compressed_start;
      const int64_t q_local = offset / extra_cols;
      const int64_t sel = static_cast<int64_t>(req_extra[offset]);
      const int32_t src_id = map_tree_comp_source_id(
          sel, q_local, start, pos4, pos5, s_slot, ratio, committed);
      if (src_id >= committed) {
        const int64_t tail_idx = src_id - committed;
        if (tail_idx < tail_rows) {
          source = tail_keys + (req * tail_rows + tail_idx) * width;
        }
      } else if (src_id >= 0) {
        const int64_t page_idx = min(src_id / comp_page, comp_cols - 1);
        const int64_t kblock = static_cast<int64_t>(req_comp_table[page_idx]);
        if (kblock >= 0 && kblock < comp_blocks) {
          source =
              comp_cache + (kblock * comp_page + (src_id % comp_page)) * width;
        }
      }
    }
    c10::BFloat16* const dst_row = rows_out + (row_base + row) * width;
    const bool allow_ldg = !(fuse_branch_a_scatter && row < window);
    copy_bf16_row_warp_dual(
        source, dst_row, scatter_dst, width, lane, allow_ldg);
  }
}

template <bool PackSelected, typename Pick>
__global__ void swa_verify_read_kernel(const c10::BFloat16* cache,
                                       const c10::BFloat16* current,
                                       const int64_t* table,
                                       const int64_t* positions,
                                       const c10::BFloat16* compressed,
                                       const int64_t* extra,
                                       c10::BFloat16* rows,
                                       Pick* picks,
                                       int64_t* slot,
                                       int64_t physical_blocks,
                                       int64_t block_size,
                                       int64_t table_columns,
                                       int64_t width,
                                       int64_t window,
                                       int64_t compressed_rows,
                                       int64_t extra_columns,
                                       int64_t queries) {
  const int64_t position = positions[0];
  CUDA_KERNEL_ASSERT(position >= 0);
  const int64_t row = blockIdx.x;
  const int64_t history_position = position - window + row;
  int64_t physical = 0;
  if (row < window && history_position >= 0) {
    const int64_t block =
        table[(history_position / block_size) % table_columns];
    const int64_t read_block = block < 0 ? 0 : block;
    CUDA_KERNEL_ASSERT(read_block < physical_blocks);
    physical = read_block * block_size + history_position % block_size;
  }
  const int64_t compressed_start = window + queries;
  const c10::BFloat16* source = nullptr;
  if (row < window) {
    if (history_position >= 0) {
      source = cache + physical * width;
    }
  } else if (row < compressed_start) {
    source = current + (row - window) * width;
  } else {
    const int64_t offset = row - compressed_start;
    const int64_t selected = PackSelected ? extra[offset] : offset;
    if (selected >= 0 && selected < compressed_rows) {
      source = compressed + selected * width;
    }
  }
  c10::BFloat16* dst_row = rows + row * width;
  if ((width & 7) == 0) {
    const int64_t vec_width = width >> 3;
    uint4* dst_vec = reinterpret_cast<uint4*>(dst_row);
    const uint4* src_vec = reinterpret_cast<const uint4*>(source);
    const uint4 zero_vec = make_uint4(0u, 0u, 0u, 0u);
    for (int64_t v = threadIdx.x; v < vec_width; v += blockDim.x) {
      dst_vec[v] = src_vec == nullptr ? zero_vec : src_vec[v];
    }
  } else {
    for (int64_t column = threadIdx.x; column < width; column += blockDim.x) {
      dst_row[column] =
          source == nullptr ? static_cast<c10::BFloat16>(0.0f) : source[column];
    }
  }
  const int64_t stride = window + extra_columns;
  if constexpr (std::is_same_v<Pick, int32_t>) {
    // Assign one query's contiguous picks to each of the first query CTAs.
    if (row >= queries) {
      return;
    }
    for (int64_t column = threadIdx.x; column < stride; column += blockDim.x) {
      picks[row * stride + column] =
          static_cast<int32_t>(verify_pick<PackSelected>(extra,
                                                         position,
                                                         window,
                                                         compressed_start,
                                                         compressed_rows,
                                                         extra_columns,
                                                         row,
                                                         column));
    }
    if (threadIdx.x == 0) {
      const int64_t current = positions[row];
      CUDA_KERNEL_ASSERT(current == position + row);
      slot[row] = verify_write_slot(
          table, current, physical_blocks, block_size, table_columns);
    }
  } else {
    if (row != 0) {
      return;
    }
    for (int64_t index = threadIdx.x; index < queries * stride;
         index += blockDim.x) {
      const int64_t query = index / stride;
      const int64_t column = index % stride;
      CUDA_KERNEL_ASSERT(positions[query] == position + query);
      picks[index] = verify_pick<PackSelected>(extra,
                                               position,
                                               window,
                                               compressed_start,
                                               compressed_rows,
                                               extra_columns,
                                               query,
                                               column);
    }
    if (threadIdx.x < queries) {
      slot[threadIdx.x] = verify_write_slot(table,
                                            positions[threadIdx.x],
                                            physical_blocks,
                                            block_size,
                                            table_columns);
    }
  }
}

constexpr int32_t kMaxBatchedDecodeReqs = 64;
constexpr int32_t kMaxPackedTreeViews = kMaxBatchedDecodeReqs * 2;
constexpr int32_t kVerifyThreads = 128;
constexpr int32_t kKeyThreads = 16;
constexpr int32_t kKeysPerBlock = kVerifyThreads / kKeyThreads;

// A packed tree uses two views per request. Keep the common four-request
// launch small without reducing the supported batch size.
constexpr int32_t kSmallViewCapacity = 8;

template <int32_t Capacity>
struct BatchedCompressedViews {
  const c10::BFloat16* ptrs[Capacity];
  int64_t rows[Capacity];
};

template <bool HasCompressed, typename ExtraDtype, int32_t Capacity>
__global__ void swa_verify_read_batched_kernel(
    const c10::BFloat16* __restrict__ cache,
    const c10::BFloat16* __restrict__ current,
    const int64_t* __restrict__ table,
    const int64_t* __restrict__ positions,
    BatchedCompressedViews<Capacity> comp_views,
    const ExtraDtype* __restrict__ extra,
    c10::BFloat16* __restrict__ rows_out,
    int32_t* __restrict__ picks_out,
    int64_t* __restrict__ slots_out,
    int64_t physical_blocks,
    int64_t block_size,
    int64_t table_columns,
    int64_t width,
    int64_t window,
    int64_t extra_columns,
    int64_t queries,
    int64_t rows_per_req,
    int64_t padded_stride,
    bool packed_tree) {
  const int64_t req = static_cast<int64_t>(blockIdx.y);
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t q_base = req * queries;
  const int64_t row_base = req * rows_per_req;
  // One 512-wide key is 64 vector loads. Group adjacent compressed keys
  // in a block and leave history, query picks and slot ownership unchanged.
  if constexpr (HasCompressed) {
    const int64_t first_key = window + queries;
    if (row >= first_key && width == 512) {
      const int64_t offset =
          (row - first_key) * kKeysPerBlock + threadIdx.x / kKeyThreads;
      if (offset >= queries * extra_columns) {
        return;
      }
      const int64_t view =
          packed_tree
              ? 2 * req + static_cast<int64_t>(offset >= 4 * extra_columns)
              : req;
      const int64_t selected = extra[q_base * extra_columns + offset];
      const bool valid = selected >= 0 && selected < comp_views.rows[view];
      const c10::BFloat16* keys = comp_views.ptrs[view];
      // A contiguous view may start at a non-vector-aligned storage offset.
      if (valid && reinterpret_cast<uintptr_t>(keys) % alignof(uint4) != 0) {
        c10::BFloat16* output =
            rows_out + (row_base + first_key + offset) * 512;
        for (int32_t col = threadIdx.x % kKeyThreads; col < 512;
             col += kKeyThreads) {
          output[col] = keys[selected * 512 + col];
        }
        return;
      }
      const uint4* source = reinterpret_cast<const uint4*>(keys);
      uint4* dest = reinterpret_cast<uint4*>(rows_out) +
                    (row_base + first_key + offset) * 64;
      for (int32_t col = threadIdx.x % kKeyThreads; col < 64;
           col += kKeyThreads) {
        dest[col] =
            valid ? source[selected * 64 + col] : make_uint4(0u, 0u, 0u, 0u);
      }
      return;
    }
  }
  const int64_t* req_table = table + req * table_columns;
  const int64_t position = positions[q_base];
  CUDA_KERNEL_ASSERT(position >= 0);

  const int64_t history_position = position - window + row;
  int64_t physical = -1;
  if (row < window && history_position >= 0) {
    const int64_t block =
        req_table[(history_position / block_size) % table_columns];
    if (block >= 0) {
      CUDA_KERNEL_ASSERT(block < physical_blocks);
      physical = block * block_size + history_position % block_size;
    }
  }

  const int64_t compressed_start = window + queries;
  // Compressed keys are materialized per branch by the source layer.
  // The continuation contributes the last two of the six packed queries.
  const bool side_key = row >= compressed_start + 4 * extra_columns;
  const int64_t view =
      packed_tree ? 2 * req + static_cast<int64_t>(side_key) : req;
  const int64_t comp_rows = HasCompressed ? comp_views.rows[view] : 0;
  const c10::BFloat16* comp_ptr =
      HasCompressed ? comp_views.ptrs[view] : nullptr;
  const ExtraDtype* req_extra =
      HasCompressed ? extra + q_base * extra_columns : nullptr;

  const c10::BFloat16* source = nullptr;
  if (row < window) {
    if (history_position >= 0 && physical >= 0) {
      source = cache + physical * width;
    }
  } else if (row < compressed_start) {
    source = current + (q_base + (row - window)) * width;
  } else if constexpr (HasCompressed) {
    const int64_t offset = row - compressed_start;
    const int64_t selected = static_cast<int64_t>(req_extra[offset]);
    if (selected >= 0 && selected < comp_rows) {
      source = comp_ptr + selected * width;
    }
  }

  c10::BFloat16* dst_row = rows_out + (row_base + row) * width;
  if ((width & 7) == 0 &&
      reinterpret_cast<uintptr_t>(dst_row) % alignof(uint4) == 0 &&
      reinterpret_cast<uintptr_t>(source) % alignof(uint4) == 0) {
    const int64_t vec_width = width >> 3;
    uint4* dst_vec = reinterpret_cast<uint4*>(dst_row);
    const uint4* src_vec = reinterpret_cast<const uint4*>(source);
    const uint4 zero_vec = make_uint4(0u, 0u, 0u, 0u);
    for (int64_t v = threadIdx.x; v < vec_width; v += blockDim.x) {
      dst_vec[v] = src_vec == nullptr ? zero_vec : src_vec[v];
    }
  } else {
    for (int64_t column = threadIdx.x; column < width; column += blockDim.x) {
      dst_row[column] =
          source == nullptr ? static_cast<c10::BFloat16>(0.0f) : source[column];
    }
  }

  if (row >= queries) {
    return;
  }

  // A fork starts one or two positions after the anchor. A linear
  // continuation starts four positions after it. History stays contiguous.
  const int64_t tail_start = packed_tree ? positions[q_base + 4] - position : 4;
  CUDA_KERNEL_ASSERT(tail_start == 1 || tail_start == 2 || tail_start == 4);
  const bool tail = packed_tree && row >= 4;
  const int64_t logical_row = tail ? tail_start + row - 4 : row;
  const int64_t stride = window + extra_columns;
  // A refresh uses zero pick stride. Keep the existing sparse indices and
  // still compute slots from this layer's page table below.
  for (int64_t column = threadIdx.x; column < padded_stride;
       column += blockDim.x) {
    int32_t pick = -1;
    if (column < window) {
      const int64_t offset = logical_row - window + 1 + column;
      if (position + offset >= 0) {
        const int64_t packed =
            tail && offset >= tail_start ? offset + 4 - tail_start : offset;
        pick = static_cast<int32_t>(row_base + window + packed);
      }
    } else if constexpr (HasCompressed) {
      if (column < stride) {
        const int64_t offset = row * extra_columns + (column - window);
        const int64_t selected = static_cast<int64_t>(req_extra[offset]);
        const int64_t pick_view =
            packed_tree ? 2 * req + static_cast<int64_t>(tail) : req;
        if (selected >= 0 && selected < comp_views.rows[pick_view]) {
          pick = static_cast<int32_t>(row_base + compressed_start + offset);
        }
      }
    }
    picks_out[(q_base + row) * padded_stride + column] = pick;
  }

  if (threadIdx.x == 0) {
    const int64_t cur_pos = positions[q_base + row];
    CUDA_KERNEL_ASSERT(cur_pos == position + logical_row);
    slots_out[q_base + row] = verify_write_slot(
        req_table, cur_pos, physical_blocks, block_size, table_columns);
  }
}

__global__ void swa_draft_read_batched_kernel(
    const c10::BFloat16* __restrict__ cache,
    const c10::BFloat16* __restrict__ current,
    const int64_t* __restrict__ table,
    const int64_t* __restrict__ previous_context,
    c10::BFloat16* __restrict__ rows_out,
    int32_t* __restrict__ picks_out,
    int64_t physical_blocks,
    int64_t block_size,
    int64_t table_columns,
    int64_t width,
    int64_t window,
    int64_t queries,
    int64_t padded_stride) {
  const int64_t req = static_cast<int64_t>(blockIdx.y);
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t rows_per_req = window + queries;
  const int64_t row_base = req * rows_per_req;
  const int64_t q_base = req * queries;
  const int64_t* req_table = table + req * table_columns;
  const int64_t context = previous_context[req];
  CUDA_KERNEL_ASSERT(context >= 0);

  const int64_t position = context - window + row;
  int64_t slot = 0;
  if (row < window && position >= 0) {
    const int64_t block = req_table[(position / block_size) % table_columns];
    const int64_t read_block = block < 0 ? 0 : block;
    CUDA_KERNEL_ASSERT(read_block < physical_blocks);
    slot = read_block * block_size + position % block_size;
  }

  c10::BFloat16* dst_row = rows_out + (row_base + row) * width;
  const c10::BFloat16* src_row = nullptr;
  if (row >= window) {
    src_row = current + (q_base + (row - window)) * width;
  } else if (position >= 0) {
    src_row = cache + slot * width;
  }
  if ((width & 7) == 0) {
    const int64_t vec_width = width >> 3;
    uint4* dst_vec = reinterpret_cast<uint4*>(dst_row);
    const uint4* src_vec = reinterpret_cast<const uint4*>(src_row);
    const uint4 zero_vec = make_uint4(0u, 0u, 0u, 0u);
    for (int64_t v = threadIdx.x; v < vec_width; v += blockDim.x) {
      dst_vec[v] = src_vec == nullptr ? zero_vec : src_vec[v];
    }
  } else {
    for (int64_t column = threadIdx.x; column < width; column += blockDim.x) {
      dst_row[column] = src_row == nullptr ? static_cast<c10::BFloat16>(0.0f)
                                           : src_row[column];
    }
  }

  if (row < queries) {
    int32_t* dst_picks = picks_out + (q_base + row) * padded_stride;
    for (int64_t col = threadIdx.x; col < padded_stride; col += blockDim.x) {
      int32_t pick = -1;
      if (col < rows_per_req && (context - window + col) >= 0) {
        pick = static_cast<int32_t>(row_base + col);
      }
      dst_picks[col] = pick;
    }
  }
}

template <typename Pick>
__global__ void swa_prefill_sparse_picks_kernel(
    const int64_t* __restrict__ positions,
    const Pick* __restrict__ compressed,
    int32_t* __restrict__ output,
    int64_t floor,
    int64_t previous,
    int32_t window,
    int32_t columns,
    int32_t compressed_start,
    int32_t compressed_rows,
    int32_t output_width) {
  const int32_t row = blockIdx.x;
  const int64_t first = positions[row] - window + 1;
  for (int32_t col = threadIdx.x; col < output_width; col += blockDim.x) {
    int32_t selected = -1;
    if (col < window) {
      const int64_t desired = first + col;
      const int64_t slot = desired - previous + window;
      if (desired >= floor && slot >= 0 &&
          slot < compressed_start + compressed_rows) {
        selected = static_cast<int32_t>(slot);
      }
    } else if (col < window + columns) {
      const int64_t key = compressed[row * columns + col - window];
      if (key >= 0 && key < compressed_rows) {
        selected = compressed_start + static_cast<int32_t>(key);
      }
    }
    output[row * output_width + col] = selected;
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_swa_draft_read(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& table,
    const torch::Tensor& previous_context,
    int64_t window) {
  CHECK(cache.defined() && current_kv.defined() && table.defined() &&
        previous_context.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(current_kv.device(), cache.device());
  CHECK_EQ(table.device(), cache.device());
  CHECK_EQ(previous_context.device(), cache.device());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(current_kv.scalar_type(), torch::kBFloat16);
  CHECK_EQ(previous_context.scalar_type(), torch::kInt64);
  CHECK_EQ(cache.dim(), 3);
  CHECK_GT(cache.size(0), 0);
  CHECK_GT(cache.size(1), 0);
  CHECK_GT(cache.size(2), 0);
  CHECK_EQ(current_kv.dim(), 2);
  CHECK_GT(current_kv.size(0), 0);
  CHECK_LE(current_kv.size(0), 8);
  CHECK_EQ(current_kv.size(1), cache.size(2));
  CHECK(cache.is_contiguous() && current_kv.is_contiguous());
  CHECK_EQ(previous_context.numel(), 1);
  CHECK(previous_context.is_contiguous());
  CHECK_EQ(table.dim(), 2);
  CHECK_EQ(table.size(0), 1);
  CHECK_GT(table.size(1), 0);
  CHECK(table.scalar_type() == torch::kInt32 ||
        table.scalar_type() == torch::kInt64);
  CHECK_GT(window, 0);
  CHECK_GE(table.size(1) * cache.size(1), window);
  torch::DeviceGuard guard(cache.device());
  const torch::Tensor pages = table.to(torch::kInt64).contiguous();
  const int64_t queries = current_kv.size(0);
  const int64_t count = window + queries;
  torch::Tensor rows = torch::empty({count, cache.size(2)}, cache.options());
  torch::Tensor picks = torch::empty({queries, count}, pages.options());
  swa_draft_read_kernel<<<static_cast<uint32_t>(count),
                          128,
                          0,
                          current_musa_stream(cache.device())>>>(
      cache.data_ptr<c10::BFloat16>(),
      current_kv.data_ptr<c10::BFloat16>(),
      pages.data_ptr<int64_t>(),
      previous_context.data_ptr<int64_t>(),
      rows.data_ptr<c10::BFloat16>(),
      picks.data_ptr<int64_t>(),
      cache.size(0),
      cache.size(1),
      table.size(1),
      cache.size(2),
      window,
      queries);
  check_musa_kernel_launch("V4.1 fused noncausal draft SWA read");
  return {rows, picks};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_swa_verify_read(const torch::Tensor& cache,
                             const torch::Tensor& current_kv,
                             const torch::Tensor& table,
                             const torch::Tensor& positions,
                             int64_t window,
                             const std::optional<torch::Tensor>& compressed,
                             const std::optional<torch::Tensor>& extra) {
  CHECK(cache.defined() && current_kv.defined() && table.defined() &&
        positions.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(current_kv.device(), cache.device());
  CHECK_EQ(table.device(), cache.device());
  CHECK_EQ(positions.device(), cache.device());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(current_kv.scalar_type(), torch::kBFloat16);
  CHECK_EQ(cache.dim(), 3);
  CHECK_EQ(current_kv.dim(), 2);
  CHECK_GT(current_kv.size(0), 0);
  CHECK_LE(current_kv.size(0), 6);
  CHECK_LE(current_kv.size(0), cache.size(1));
  CHECK_EQ(current_kv.size(1), cache.size(2));
  CHECK(cache.is_contiguous() && current_kv.is_contiguous());
  CHECK_GT(cache.size(0), 0);
  CHECK_GT(cache.size(1), 0);
  CHECK_GT(cache.size(2), 0);
  CHECK_EQ(table.dim(), 2);
  CHECK_EQ(table.size(0), 1);
  CHECK_GT(table.size(1), 0);
  CHECK(table.scalar_type() == torch::kInt64 ||
        table.scalar_type() == torch::kInt32);
  CHECK_EQ(positions.dim(), 1);
  CHECK_EQ(positions.numel(), current_kv.size(0));
  CHECK(positions.scalar_type() == torch::kInt64 ||
        positions.scalar_type() == torch::kInt32);
  CHECK_GT(window, 0);
  CHECK_GE(table.size(1) * cache.size(1), window);
  CHECK_EQ(compressed.has_value(), extra.has_value());
  torch::DeviceGuard guard(cache.device());
  const torch::Tensor pages = table.to(torch::kInt64).contiguous();
  const torch::Tensor pos = positions.to(torch::kInt64).contiguous();
  int64_t compressed_rows = 0;
  int64_t extra_columns = 0;
  torch::Tensor extra_long;
  if (compressed.has_value()) {
    CHECK(compressed->defined() && extra->defined());
    CHECK_EQ(compressed->device(), cache.device());
    CHECK_EQ(extra->device(), cache.device());
    CHECK_EQ(compressed->scalar_type(), torch::kBFloat16);
    CHECK_EQ(compressed->dim(), 2);
    CHECK_EQ(compressed->size(1), cache.size(2));
    CHECK(compressed->is_contiguous());
    CHECK(extra->scalar_type() == torch::kInt64 ||
          extra->scalar_type() == torch::kInt32);
    CHECK_EQ(extra->dim(), 2);
    CHECK_EQ(extra->size(0), current_kv.size(0));
    extra_long = extra->to(torch::kInt64).contiguous();
    compressed_rows = compressed->size(0);
    extra_columns = extra->size(1);
  }
  const int64_t queries = current_kv.size(0);
  // Keep the sparse pick order unchanged. Each query gets a private copy of
  // its selected compressed rows, so no device-wide deduplication is needed.
  const int64_t selected_rows = queries * extra_columns;
  const bool pack_selected =
      queries > 1 && selected_rows > 0 && selected_rows < compressed_rows;
  const int64_t rows_count =
      window + queries + (pack_selected ? selected_rows : compressed_rows);
  if (pack_selected) {
    LOG_FIRST_N(INFO, 1)
        << "Native V4.1 verify packs selected compressed KV rows: source="
        << compressed_rows << ", packed=" << selected_rows
        << ", queries=" << queries;
  }
  const int64_t stride = window + extra_columns;
  const bool prepare_picks = pack_selected && stride % 64 == 0 &&
                             rows_count <= std::numeric_limits<int32_t>::max();
  if (prepare_picks) {
    LOG_FIRST_N(INFO, 1)
        << "Native V4.1 verify writes normalized int32 sparse picks: columns="
        << stride << ", queries=" << queries;
  }
  torch::Tensor rows =
      torch::empty({rows_count, cache.size(2)}, cache.options());
  torch::Tensor picks = torch::empty(
      {queries, stride},
      pages.options().dtype(prepare_picks ? torch::kInt32 : torch::kInt64));
  torch::Tensor slot = torch::empty({queries}, pages.options());
  const auto launch = [&](auto mode, auto pick_type) {
    using Pick = decltype(pick_type);
    swa_verify_read_kernel<decltype(mode)::value, Pick>
        <<<static_cast<uint32_t>(rows_count),
           128,
           0,
           current_musa_stream(cache.device())>>>(
            cache.data_ptr<c10::BFloat16>(),
            current_kv.data_ptr<c10::BFloat16>(),
            pages.data_ptr<int64_t>(),
            pos.data_ptr<int64_t>(),
            compressed.has_value() ? compressed->data_ptr<c10::BFloat16>()
                                   : nullptr,
            extra.has_value() ? extra_long.data_ptr<int64_t>() : nullptr,
            rows.data_ptr<c10::BFloat16>(),
            picks.data_ptr<Pick>(),
            slot.data_ptr<int64_t>(),
            cache.size(0),
            cache.size(1),
            table.size(1),
            cache.size(2),
            window,
            compressed_rows,
            extra_columns,
            queries);
  };
  if (prepare_picks) {
    launch(std::true_type{}, int32_t{});
  } else if (pack_selected) {
    launch(std::true_type{}, int64_t{});
  } else {
    launch(std::false_type{}, int64_t{});
  }
  check_musa_kernel_launch("V4.1 causal verify fused SWA read and picks");
  return {rows, picks, slot};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_swa_decode_read(const torch::Tensor& cache,
                             const torch::Tensor& current_kv,
                             const torch::Tensor& table,
                             const torch::Tensor& positions,
                             int64_t window,
                             const std::optional<torch::Tensor>& compressed,
                             const std::optional<torch::Tensor>& extra) {
  CHECK_EQ(current_kv.size(0), 1);
  return deepseek_v41_swa_verify_read(
      cache, current_kv, table, positions, window, compressed, extra);
}

namespace {
template <int32_t Capacity>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> swa_verify_read_impl(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& table,
    const torch::Tensor& positions,
    int64_t window,
    const std::vector<torch::Tensor>& compressed_views,
    const std::optional<torch::Tensor>& extra_batched,
    bool packed_tree,
    const torch::Tensor* packed_rows) {
  CHECK(cache.defined() && current_kv.defined() && table.defined() &&
        positions.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(current_kv.device(), cache.device());
  CHECK_EQ(table.device(), cache.device());
  CHECK_EQ(positions.device(), cache.device());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(current_kv.scalar_type(), torch::kBFloat16);
  CHECK_EQ(cache.dim(), 3);
  CHECK_EQ(current_kv.dim(), 2);
  CHECK_EQ(table.dim(), 2);
  const int64_t num_reqs = table.size(0);
  CHECK_GT(num_reqs, 0);
  CHECK_LE(num_reqs, kMaxBatchedDecodeReqs);
  CHECK_EQ(current_kv.size(0) % num_reqs, 0);
  const int64_t queries = current_kv.size(0) / num_reqs;
  CHECK_GT(queries, 0);
  CHECK_LE(queries, 6);
  if (packed_tree) {
    CHECK_EQ(queries, 6);
    CHECK_LE(num_reqs, kMaxBatchedDecodeReqs);
  }
  CHECK_LE(queries, cache.size(1));
  CHECK_EQ(current_kv.size(1), cache.size(2));
  CHECK_EQ(positions.dim(), 1);
  CHECK_EQ(positions.numel(), current_kv.size(0));
  CHECK_GT(window, 0);
  CHECK_GE(table.size(1) * cache.size(1), window);
  const bool has_compressed = !compressed_views.empty();
  CHECK_EQ(has_compressed, extra_batched.has_value());
  torch::DeviceGuard guard(cache.device());
  const torch::Tensor cur = current_kv.contiguous();
  const torch::Tensor pages = table.to(torch::kInt64).contiguous();
  const torch::Tensor pos = positions.to(torch::kInt64).contiguous();
  BatchedCompressedViews<Capacity> views{};
  int64_t extra_columns = 0;
  torch::Tensor extra_contig;
  if (has_compressed) {
    const int64_t view_count = packed_tree ? 2 * num_reqs : num_reqs;
    CHECK_EQ(static_cast<int64_t>(compressed_views.size()), view_count);
    CHECK_LE(view_count, Capacity);
    CHECK(extra_batched->defined());
    CHECK_EQ(extra_batched->device(), cache.device());
    CHECK_EQ(extra_batched->dim(), 2);
    CHECK_EQ(extra_batched->size(0), cur.size(0));
    CHECK(extra_batched->scalar_type() == torch::kInt32 ||
          extra_batched->scalar_type() == torch::kInt64);
    extra_contig = extra_batched->contiguous();
    extra_columns = extra_contig.size(1);
    for (int64_t r = 0; r < view_count; ++r) {
      const torch::Tensor& cv = compressed_views[r];
      CHECK(cv.defined() && cv.is_contiguous());
      CHECK_EQ(cv.device(), cache.device());
      CHECK_EQ(cv.scalar_type(), torch::kBFloat16);
      CHECK_EQ(cv.dim(), 2);
      CHECK_EQ(cv.size(1), cache.size(2));
      views.ptrs[r] = cv.data_ptr<c10::BFloat16>();
      views.rows[r] = cv.size(0);
    }
  }
  int64_t rows_per_req =
      window + queries + (has_compressed ? queries * extra_columns : 0);
  if (packed_rows != nullptr) {
    CHECK(packed_tree && !has_compressed);
    CHECK(cache.is_contiguous());
    CHECK_GT(cache.size(0), 0);
    CHECK_GT(cache.size(2), 0);
    CHECK(packed_rows->defined() && packed_rows->is_contiguous());
    CHECK_EQ(packed_rows->device(), cache.device());
    CHECK_EQ(packed_rows->scalar_type(), cache.scalar_type());
    CHECK_EQ(packed_rows->dim(), 2);
    CHECK_EQ(packed_rows->size(1), cache.size(2));
    CHECK_EQ(packed_rows->size(0) % num_reqs, 0);
    CHECK(!packed_rows->is_alias_of(cache) &&
          !packed_rows->is_alias_of(current_kv) &&
          !packed_rows->is_alias_of(table) &&
          !packed_rows->is_alias_of(positions));
    // The grid covers only history and current rows. Each request still
    // strides over all six compressed selections left by the full read.
    rows_per_req = packed_rows->size(0) / num_reqs;
    CHECK_GE(rows_per_req, window + queries);
    CHECK_EQ((rows_per_req - window - queries) % queries, 0);
  }
  const int64_t total_rows = num_reqs * rows_per_req;
  CHECK_LE(total_rows, std::numeric_limits<int32_t>::max());
  const int64_t stride = window + extra_columns;
  const int64_t padded_stride =
      packed_rows == nullptr ? ((stride + 63) / 64) * 64 : 0;
  torch::Tensor rows;
  torch::Tensor picks;
  if (packed_rows == nullptr) {
    rows = torch::empty({total_rows, cache.size(2)}, cache.options());
    picks = torch::empty({cur.size(0), padded_stride},
                         pages.options().dtype(torch::kInt32));
  } else {
    rows = *packed_rows;
  }
  torch::Tensor slots = torch::empty({cur.size(0)}, pages.options());
  const int64_t keys_per_block = cache.size(2) == 512 ? kKeysPerBlock : 1;
  const int64_t compressed_blocks =
      (queries * extra_columns + keys_per_block - 1) / keys_per_block;
  const dim3 grid(static_cast<uint32_t>(window + queries + compressed_blocks),
                  static_cast<uint32_t>(num_reqs),
                  1);
  if (has_compressed) {
    if (extra_contig.scalar_type() == torch::kInt32) {
      swa_verify_read_batched_kernel<true, int32_t>
          <<<grid, kVerifyThreads, 0, current_musa_stream(cache.device())>>>(
              cache.data_ptr<c10::BFloat16>(),
              cur.data_ptr<c10::BFloat16>(),
              pages.data_ptr<int64_t>(),
              pos.data_ptr<int64_t>(),
              views,
              extra_contig.data_ptr<int32_t>(),
              rows.data_ptr<c10::BFloat16>(),
              picks.data_ptr<int32_t>(),
              slots.data_ptr<int64_t>(),
              cache.size(0),
              cache.size(1),
              pages.size(1),
              cache.size(2),
              window,
              extra_columns,
              queries,
              rows_per_req,
              padded_stride,
              packed_tree);
    } else {
      swa_verify_read_batched_kernel<true, int64_t>
          <<<grid, kVerifyThreads, 0, current_musa_stream(cache.device())>>>(
              cache.data_ptr<c10::BFloat16>(),
              cur.data_ptr<c10::BFloat16>(),
              pages.data_ptr<int64_t>(),
              pos.data_ptr<int64_t>(),
              views,
              extra_contig.data_ptr<int64_t>(),
              rows.data_ptr<c10::BFloat16>(),
              picks.data_ptr<int32_t>(),
              slots.data_ptr<int64_t>(),
              cache.size(0),
              cache.size(1),
              pages.size(1),
              cache.size(2),
              window,
              extra_columns,
              queries,
              rows_per_req,
              padded_stride,
              packed_tree);
    }
  } else {
    swa_verify_read_batched_kernel<false, int32_t>
        <<<grid, kVerifyThreads, 0, current_musa_stream(cache.device())>>>(
            cache.data_ptr<c10::BFloat16>(),
            cur.data_ptr<c10::BFloat16>(),
            pages.data_ptr<int64_t>(),
            pos.data_ptr<int64_t>(),
            views,
            nullptr,
            rows.data_ptr<c10::BFloat16>(),
            packed_rows == nullptr ? picks.data_ptr<int32_t>() : nullptr,
            slots.data_ptr<int64_t>(),
            cache.size(0),
            cache.size(1),
            pages.size(1),
            cache.size(2),
            window,
            0,
            queries,
            rows_per_req,
            padded_stride,
            packed_tree);
  }
  check_musa_kernel_launch("V4.1 batched causal verify SWA read and picks");
  return {rows, picks, slots};
}

auto select_verify_reader(size_t view_count) {
  if (view_count <= kSmallViewCapacity) {
    return swa_verify_read_impl<kSmallViewCapacity>;
  }
  if (view_count <= kMaxBatchedDecodeReqs) {
    return swa_verify_read_impl<kMaxBatchedDecodeReqs>;
  }
  return swa_verify_read_impl<kMaxPackedTreeViews>;
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_swa_verify_read_batched(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& table,
    const torch::Tensor& positions,
    int64_t window,
    const std::vector<torch::Tensor>& compressed_views,
    const std::optional<torch::Tensor>& extra_batched) {
  const auto read = select_verify_reader(compressed_views.size());
  return read(cache,
              current_kv,
              table,
              positions,
              window,
              compressed_views,
              extra_batched,
              /*packed_tree=*/false,
              /*packed_rows=*/nullptr);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_swa_verify_read_tree(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& table,
    const torch::Tensor& positions,
    int64_t window,
    const std::vector<torch::Tensor>& compressed_views,
    const std::optional<torch::Tensor>& extra_batched) {
  const auto read = select_verify_reader(compressed_views.size());
  return read(cache,
              current_kv,
              table,
              positions,
              window,
              compressed_views,
              extra_batched,
              /*packed_tree=*/true,
              /*packed_rows=*/nullptr);
}

torch::Tensor deepseek_v41_swa_verify_refresh_tree(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& table,
    const torch::Tensor& positions,
    int64_t window,
    torch::Tensor& packed_rows,
    bool fuse_branch_a_scatter) {
  CHECK(cache.defined() && current_kv.defined() && table.defined() &&
        positions.defined() && packed_rows.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(current_kv.device(), cache.device());
  CHECK_EQ(table.device(), cache.device());
  CHECK_EQ(positions.device(), cache.device());
  CHECK_EQ(packed_rows.device(), cache.device());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(current_kv.scalar_type(), torch::kBFloat16);
  CHECK_EQ(packed_rows.scalar_type(), torch::kBFloat16);
  CHECK(cache.is_contiguous() && packed_rows.is_contiguous());
  CHECK_EQ(cache.dim(), 3);
  CHECK_GT(cache.size(0), 0);
  CHECK_GT(cache.size(2), 0);
  CHECK_EQ(current_kv.dim(), 2);
  CHECK_EQ(table.dim(), 2);
  CHECK(table.scalar_type() == torch::kInt32 ||
        table.scalar_type() == torch::kInt64);
  CHECK_EQ(positions.dim(), 1);
  CHECK(positions.scalar_type() == torch::kInt32 ||
        positions.scalar_type() == torch::kInt64);
  const int64_t num_reqs = table.size(0);
  CHECK_GT(num_reqs, 0);
  CHECK_LE(num_reqs, kMaxBatchedDecodeReqs);
  constexpr int64_t kQueries = 6;
  CHECK_EQ(current_kv.size(0), num_reqs * kQueries);
  CHECK_EQ(current_kv.size(1), cache.size(2));
  CHECK_LE(kQueries, cache.size(1));
  CHECK_EQ(positions.numel(), current_kv.size(0));
  CHECK_GT(window, 0);
  CHECK_GE(table.size(1) * cache.size(1), window);
  CHECK_EQ(packed_rows.dim(), 2);
  CHECK_EQ(packed_rows.size(1), cache.size(2));
  CHECK_EQ(packed_rows.size(0) % num_reqs, 0);
  CHECK(!packed_rows.is_alias_of(cache) &&
        !packed_rows.is_alias_of(current_kv) &&
        !packed_rows.is_alias_of(table) && !packed_rows.is_alias_of(positions));
  const int64_t rows_per_req = packed_rows.size(0) / num_reqs;
  CHECK_GE(rows_per_req, window + kQueries);
  CHECK_EQ((rows_per_req - window - kQueries) % kQueries, 0);

  torch::DeviceGuard guard(cache.device());
  const torch::Tensor cur = current_kv.contiguous();
  const torch::Tensor pages = table.contiguous();
  const torch::Tensor pos = positions.contiguous();
  torch::Tensor slots =
      torch::empty({cur.size(0)}, pages.options().dtype(torch::kInt64));
  const bool do_scatter = fuse_branch_a_scatter &&
                          (pages.size(1) * cache.size(1) >= window + kQueries);
  const dim3 grid(static_cast<uint32_t>((window + kQueries + 3) / 4),
                  static_cast<uint32_t>(num_reqs),
                  1);
  const musaStream_t stream = current_musa_stream(cache.device());
  const auto launch = [&](auto table_tag, auto pos_tag) {
    using TableT = decltype(table_tag);
    using PosT = decltype(pos_tag);
    swa_verify_refresh_tree_fast_kernel<TableT, PosT>
        <<<grid, 128, 0, stream>>>(cache.data_ptr<c10::BFloat16>(),
                                   cur.data_ptr<c10::BFloat16>(),
                                   pages.data_ptr<TableT>(),
                                   pos.data_ptr<PosT>(),
                                   packed_rows.data_ptr<c10::BFloat16>(),
                                   slots.data_ptr<int64_t>(),
                                   cache.size(0),
                                   cache.size(1),
                                   pages.size(1),
                                   cache.size(2),
                                   window,
                                   kQueries,
                                   rows_per_req,
                                   do_scatter);
  };
  if (pages.scalar_type() == torch::kInt32) {
    if (pos.scalar_type() == torch::kInt32) {
      launch(int32_t{}, int32_t{});
    } else {
      launch(int32_t{}, int64_t{});
    }
  } else {
    if (pos.scalar_type() == torch::kInt32) {
      launch(int64_t{}, int32_t{});
    } else {
      launch(int64_t{}, int64_t{});
    }
  }
  check_musa_kernel_launch("V4.1 fast batched tree SWA refresh");
  return slots;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_swa_verify_read_tree_paged(
    const torch::Tensor& swa_cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& swa_table,
    const torch::Tensor& positions,
    int64_t window,
    const std::optional<torch::Tensor>& comp_cache,
    const std::optional<torch::Tensor>& comp_table,
    const std::optional<torch::Tensor>& tail_keys,
    const std::optional<torch::Tensor>& side_slots,
    const std::optional<torch::Tensor>& extra_picks,
    int64_t ratio,
    int64_t committed,
    bool fuse_branch_a_scatter) {
  constexpr int64_t kQueries = 6;
  CHECK(swa_cache.defined() && current_kv.defined() && swa_table.defined() &&
        positions.defined());
  CHECK(swa_cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(current_kv.device(), swa_cache.device());
  CHECK_EQ(swa_table.device(), swa_cache.device());
  CHECK_EQ(positions.device(), swa_cache.device());
  CHECK_EQ(swa_cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(current_kv.scalar_type(), torch::kBFloat16);
  CHECK_EQ(swa_cache.dim(), 3);
  CHECK_EQ(current_kv.dim(), 2);
  CHECK_EQ(swa_table.dim(), 2);
  CHECK_EQ(positions.dim(), 1);
  CHECK(swa_table.scalar_type() == torch::kInt32 ||
        swa_table.scalar_type() == torch::kInt64);
  CHECK(positions.scalar_type() == torch::kInt32 ||
        positions.scalar_type() == torch::kInt64);
  const int64_t num_reqs = swa_table.size(0);
  const int64_t width = swa_cache.size(2);
  CHECK_GT(num_reqs, 0);
  CHECK_LE(num_reqs, kMaxBatchedDecodeReqs);
  CHECK_EQ(current_kv.size(0), num_reqs * kQueries);
  CHECK_EQ(current_kv.size(1), width);
  CHECK_EQ(positions.numel(), num_reqs * kQueries);
  CHECK_GT(window, 0);
  CHECK_GE(swa_table.size(1) * swa_cache.size(1), window);

  const bool has_compressed = comp_cache.has_value();
  int64_t extra_cols = 0;
  int64_t tail_rows = 0;
  if (has_compressed) {
    CHECK(comp_table.has_value() && tail_keys.has_value() &&
          side_slots.has_value() && extra_picks.has_value());
    CHECK(ratio == 1 || ratio == 2);
    CHECK_GT(committed, 0);
    tail_rows = (ratio == 2) ? 3 : 6;
    CHECK_EQ(comp_cache->device(), swa_cache.device());
    CHECK_EQ(comp_cache->scalar_type(), torch::kBFloat16);
    CHECK_EQ(comp_cache->dim(), 3);
    CHECK_EQ(comp_cache->size(2), width);
    CHECK_EQ(comp_table->device(), swa_cache.device());
    CHECK_EQ(comp_table->dim(), 2);
    CHECK_EQ(comp_table->size(0), num_reqs);
    CHECK(comp_table->scalar_type() == torch::kInt32 ||
          comp_table->scalar_type() == torch::kInt64);
    CHECK_EQ(tail_keys->device(), swa_cache.device());
    CHECK_EQ(tail_keys->scalar_type(), torch::kBFloat16);
    CHECK_EQ(tail_keys->dim(), 3);
    CHECK_EQ(tail_keys->size(0), num_reqs);
    CHECK_EQ(tail_keys->size(1), tail_rows);
    CHECK_EQ(tail_keys->size(2), width);
    CHECK_EQ(side_slots->device(), swa_cache.device());
    CHECK_EQ(side_slots->dim(), 1);
    CHECK_EQ(side_slots->size(0), num_reqs);
    CHECK(side_slots->scalar_type() == torch::kInt32 ||
          side_slots->scalar_type() == torch::kInt64);
    CHECK_EQ(extra_picks->device(), swa_cache.device());
    CHECK_EQ(extra_picks->dim(), 2);
    CHECK_EQ(extra_picks->size(0), num_reqs * kQueries);
    CHECK(extra_picks->scalar_type() == torch::kInt32 ||
          extra_picks->scalar_type() == torch::kInt64);
    extra_cols = extra_picks->size(1);
  }

  CHECK(!current_kv.is_alias_of(swa_cache))
      << "current_kv must not alias swa_cache in swa_verify_read_tree_paged";
  torch::DeviceGuard guard(swa_cache.device());
  if (fuse_branch_a_scatter) {
    CHECK(swa_cache.is_contiguous())
        << "Fused Branch-A SWA scatter requires contiguous swa_cache";
  }
  const torch::Tensor swa_c = swa_cache.contiguous();
  const torch::Tensor cur_c = current_kv.contiguous();
  const torch::Tensor swa_t = swa_table.contiguous();
  const torch::Tensor pos_c = positions.contiguous();
  const bool do_scatter = fuse_branch_a_scatter &&
                          (swa_t.size(1) * swa_c.size(1) >= window + kQueries);
  const int64_t rows_per_req =
      window + kQueries + (has_compressed ? kQueries * extra_cols : 0);
  const int64_t total_rows = num_reqs * rows_per_req;
  CHECK_LE(total_rows, std::numeric_limits<int32_t>::max());
  const int64_t stride = window + extra_cols;
  const int64_t padded_stride = ((stride + 63) / 64) * 64;
  torch::Tensor rows = torch::empty({total_rows, width}, swa_c.options());
  torch::Tensor picks = torch::empty({num_reqs * kQueries, padded_stride},
                                     swa_t.options().dtype(torch::kInt32));
  torch::Tensor slots =
      torch::empty({num_reqs * kQueries}, swa_t.options().dtype(torch::kInt64));
  const musaStream_t stream = current_musa_stream(swa_cache.device());

  if (!has_compressed || extra_cols == 0) {
    const dim3 copy_grid(static_cast<uint32_t>((window + kQueries + 3) / 4),
                         static_cast<uint32_t>(num_reqs),
                         1);
    const auto launch_pure = [&](auto table_tag, auto pos_tag) {
      using TableT = decltype(table_tag);
      using PosT = decltype(pos_tag);
      swa_tree_picks_only_kernel<TableT, PosT>
          <<<static_cast<uint32_t>(num_reqs), 256, 0, stream>>>(
              swa_t.data_ptr<TableT>(),
              pos_c.data_ptr<PosT>(),
              picks.data_ptr<int32_t>(),
              slots.data_ptr<int64_t>(),
              swa_c.size(0),
              swa_c.size(1),
              swa_t.size(1),
              window,
              rows_per_req,
              padded_stride);
      swa_verify_refresh_tree_fast_kernel<TableT, PosT>
          <<<copy_grid, 128, 0, stream>>>(swa_c.data_ptr<c10::BFloat16>(),
                                          cur_c.data_ptr<c10::BFloat16>(),
                                          swa_t.data_ptr<TableT>(),
                                          pos_c.data_ptr<PosT>(),
                                          rows.data_ptr<c10::BFloat16>(),
                                          /*slots_out=*/nullptr,
                                          swa_c.size(0),
                                          swa_c.size(1),
                                          swa_t.size(1),
                                          width,
                                          window,
                                          kQueries,
                                          rows_per_req,
                                          do_scatter);
    };
    if (swa_t.scalar_type() == torch::kInt32) {
      if (pos_c.scalar_type() == torch::kInt32) {
        launch_pure(int32_t{}, int32_t{});
      } else {
        launch_pure(int32_t{}, int64_t{});
      }
    } else {
      if (pos_c.scalar_type() == torch::kInt32) {
        launch_pure(int64_t{}, int32_t{});
      } else {
        launch_pure(int64_t{}, int64_t{});
      }
    }
    check_musa_kernel_launch("V4.1 pure-SWA paged tree verify read");
    return {rows, picks, slots};
  }

  const torch::Tensor comp_c = comp_cache->contiguous();
  const torch::Tensor comp_t = comp_table->contiguous();
  const torch::Tensor tail_c = tail_keys->contiguous();
  const torch::Tensor side_c = side_slots->contiguous();
  const torch::Tensor extra_c = extra_picks->contiguous();
  const int64_t max_extra = kQueries * extra_cols;
  const int64_t mp_count =
      static_cast<int64_t>(get_musa_mp_count(swa_cache.device()));
  static const int64_t copy_cap_mult = std::clamp<int64_t>(
      util::get_int_env("XLLM_DSV41_SWA_COPY_CAP_MULT", /*defaultValue=*/8),
      1,
      32);
  const int64_t raw_gx = (rows_per_req + 3) / 4;
  const int64_t cap_gx = std::max<int64_t>(
      8, (copy_cap_mult * mp_count) / std::max<int64_t>(1, num_reqs));
  const dim3 copy_grid(static_cast<uint32_t>(std::min<int64_t>(raw_gx, cap_gx)),
                       static_cast<uint32_t>(num_reqs),
                       1);
  // Shared-memory bitmap covers up to 64K KV rows (8 KiB) and fits extra
  // pick counts in uint16_t; beyond that fall back to the bounded hash table.
  constexpr int64_t kBitmapDedupMaxRows = 65536;
  constexpr int64_t kBitmapDedupMaxExtra = 65535;
  constexpr int64_t kHashDedupMaxExtra = 3072;
  const bool use_bitmap_dedup = committed >= 0 && tail_rows >= 0 &&
                                tail_rows <= kBitmapDedupMaxRows &&
                                committed <= kBitmapDedupMaxRows - tail_rows &&
                                max_extra <= kBitmapDedupMaxExtra;
  const bool use_hash_dedup =
      !use_bitmap_dedup && max_extra > 0 && max_extra <= kHashDedupMaxExtra;

  const auto launch_comp = [&](auto extra_tag,
                               auto swa_t_tag,
                               auto comp_t_tag,
                               auto pos_tag,
                               auto side_tag) {
    using ExtraT = decltype(extra_tag);
    using TableT = decltype(swa_t_tag);
    using CompTableT = decltype(comp_t_tag);
    using PosT = decltype(pos_tag);
    using SideT = decltype(side_tag);
    if (use_hash_dedup || use_bitmap_dedup) {
      torch::Tensor unique_ids = torch::empty(
          {num_reqs, max_extra}, swa_t.options().dtype(torch::kInt32));
      torch::Tensor num_uniq =
          torch::empty({num_reqs}, swa_t.options().dtype(torch::kInt32));
      if (use_hash_dedup) {
        swa_tree_paged_dedup_hash_kernel<ExtraT, TableT, PosT, SideT>
            <<<static_cast<uint32_t>(num_reqs), 256, 0, stream>>>(
                swa_t.data_ptr<TableT>(),
                pos_c.data_ptr<PosT>(),
                side_c.data_ptr<SideT>(),
                extra_c.data_ptr<ExtraT>(),
                unique_ids.data_ptr<int32_t>(),
                num_uniq.data_ptr<int32_t>(),
                picks.data_ptr<int32_t>(),
                slots.data_ptr<int64_t>(),
                swa_c.size(0),
                swa_c.size(1),
                swa_t.size(1),
                committed,
                ratio,
                window,
                extra_cols,
                rows_per_req,
                padded_stride);
      } else {
        swa_tree_paged_dedup_bitmap_kernel<ExtraT, TableT, PosT, SideT>
            <<<static_cast<uint32_t>(num_reqs), 256, 0, stream>>>(
                swa_t.data_ptr<TableT>(),
                pos_c.data_ptr<PosT>(),
                side_c.data_ptr<SideT>(),
                extra_c.data_ptr<ExtraT>(),
                unique_ids.data_ptr<int32_t>(),
                num_uniq.data_ptr<int32_t>(),
                picks.data_ptr<int32_t>(),
                slots.data_ptr<int64_t>(),
                swa_c.size(0),
                swa_c.size(1),
                swa_t.size(1),
                committed,
                tail_rows,
                ratio,
                window,
                extra_cols,
                rows_per_req,
                padded_stride);
      }
      swa_tree_paged_copy_dedup_kernel<TableT, CompTableT, PosT>
          <<<copy_grid, 128, 0, stream>>>(swa_c.data_ptr<c10::BFloat16>(),
                                          cur_c.data_ptr<c10::BFloat16>(),
                                          swa_t.data_ptr<TableT>(),
                                          pos_c.data_ptr<PosT>(),
                                          comp_c.data_ptr<c10::BFloat16>(),
                                          comp_t.data_ptr<CompTableT>(),
                                          tail_c.data_ptr<c10::BFloat16>(),
                                          unique_ids.data_ptr<int32_t>(),
                                          num_uniq.data_ptr<int32_t>(),
                                          rows.data_ptr<c10::BFloat16>(),
                                          swa_c.size(0),
                                          swa_c.size(1),
                                          swa_t.size(1),
                                          comp_c.size(0),
                                          comp_c.size(1),
                                          comp_t.size(1),
                                          committed,
                                          tail_rows,
                                          width,
                                          window,
                                          max_extra,
                                          rows_per_req,
                                          do_scatter);
      if (use_hash_dedup) {
        LOG_FIRST_N(INFO, 2)
            << "V41_P1S_HASH_DEDUP_SWA_TREE_ACTIVE reqs=" << num_reqs
            << " ratio=" << ratio << " committed=" << committed
            << " copy_gx=" << copy_grid.x
            << " fuse_scatter=" << (do_scatter ? 1 : 0);
      } else {
        LOG_FIRST_N(INFO, 2)
            << "V41_P1I_BITMAP_DEDUP_SWA_TREE_ACTIVE reqs=" << num_reqs
            << " ratio=" << ratio << " committed=" << committed
            << " copy_gx=" << copy_grid.x
            << " fuse_scatter=" << (do_scatter ? 1 : 0);
      }
    } else {
      swa_tree_paged_nodup_picks_kernel<ExtraT, TableT, PosT>
          <<<static_cast<uint32_t>(num_reqs), 256, 0, stream>>>(
              swa_t.data_ptr<TableT>(),
              pos_c.data_ptr<PosT>(),
              extra_c.data_ptr<ExtraT>(),
              picks.data_ptr<int32_t>(),
              slots.data_ptr<int64_t>(),
              swa_c.size(0),
              swa_c.size(1),
              swa_t.size(1),
              committed,
              window,
              extra_cols,
              rows_per_req,
              padded_stride);
      swa_tree_paged_copy_nodup_kernel<ExtraT, TableT, CompTableT, PosT, SideT>
          <<<copy_grid, 128, 0, stream>>>(swa_c.data_ptr<c10::BFloat16>(),
                                          cur_c.data_ptr<c10::BFloat16>(),
                                          swa_t.data_ptr<TableT>(),
                                          pos_c.data_ptr<PosT>(),
                                          comp_c.data_ptr<c10::BFloat16>(),
                                          comp_t.data_ptr<CompTableT>(),
                                          tail_c.data_ptr<c10::BFloat16>(),
                                          side_c.data_ptr<SideT>(),
                                          extra_c.data_ptr<ExtraT>(),
                                          rows.data_ptr<c10::BFloat16>(),
                                          swa_c.size(0),
                                          swa_c.size(1),
                                          swa_t.size(1),
                                          comp_c.size(0),
                                          comp_c.size(1),
                                          comp_t.size(1),
                                          committed,
                                          tail_rows,
                                          ratio,
                                          width,
                                          window,
                                          extra_cols,
                                          rows_per_req,
                                          do_scatter);
    }
  };

  const auto disp_side = [&](auto e_tag, auto s_tag, auto c_tag, auto p_tag) {
    if (side_c.scalar_type() == torch::kInt32) {
      launch_comp(e_tag, s_tag, c_tag, p_tag, int32_t{});
    } else {
      launch_comp(e_tag, s_tag, c_tag, p_tag, int64_t{});
    }
  };
  const auto disp_pos = [&](auto e_tag, auto s_tag, auto c_tag) {
    if (pos_c.scalar_type() == torch::kInt32) {
      disp_side(e_tag, s_tag, c_tag, int32_t{});
    } else {
      disp_side(e_tag, s_tag, c_tag, int64_t{});
    }
  };
  const auto disp_comp_t = [&](auto e_tag, auto s_tag) {
    if (comp_t.scalar_type() == torch::kInt32) {
      disp_pos(e_tag, s_tag, int32_t{});
    } else {
      disp_pos(e_tag, s_tag, int64_t{});
    }
  };
  const auto disp_swa_t = [&](auto e_tag) {
    if (swa_t.scalar_type() == torch::kInt32) {
      disp_comp_t(e_tag, int32_t{});
    } else {
      disp_comp_t(e_tag, int64_t{});
    }
  };
  if (extra_c.scalar_type() == torch::kInt32) {
    disp_swa_t(int32_t{});
  } else {
    disp_swa_t(int64_t{});
  }
  check_musa_kernel_launch("V4.1 paged tree SWA verify read");
  return {rows, picks, slots};
}

std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_swa_draft_read_batched(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& table,
    const torch::Tensor& previous_context,
    int64_t window) {
  CHECK(cache.defined() && current_kv.defined() && table.defined() &&
        previous_context.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(current_kv.device(), cache.device());
  CHECK_EQ(table.device(), cache.device());
  CHECK_EQ(previous_context.device(), cache.device());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(current_kv.scalar_type(), torch::kBFloat16);
  CHECK_EQ(cache.dim(), 3);
  CHECK_EQ(current_kv.dim(), 2);
  CHECK_EQ(table.dim(), 2);
  const int64_t num_reqs = table.size(0);
  CHECK_GT(num_reqs, 0);
  CHECK_LE(num_reqs, kMaxBatchedDecodeReqs);
  CHECK_EQ(previous_context.numel(), num_reqs);
  CHECK_EQ(current_kv.size(0) % num_reqs, 0);
  const int64_t queries = current_kv.size(0) / num_reqs;
  CHECK_GT(queries, 0);
  CHECK_LE(queries, 8);
  CHECK_EQ(current_kv.size(1), cache.size(2));
  CHECK_GT(window, 0);
  CHECK_GE(table.size(1) * cache.size(1), window);
  torch::DeviceGuard guard(cache.device());
  const torch::Tensor cur = current_kv.contiguous();
  const torch::Tensor pages = table.to(torch::kInt64).contiguous();
  const torch::Tensor prev = previous_context.to(torch::kInt64).contiguous();
  const int64_t rows_per_req = window + queries;
  const int64_t padded_stride = ((rows_per_req + 63) / 64) * 64;
  torch::Tensor rows =
      torch::empty({num_reqs * rows_per_req, cache.size(2)}, cache.options());
  torch::Tensor picks = torch::empty({cur.size(0), padded_stride},
                                     pages.options().dtype(torch::kInt32));
  const dim3 grid(
      static_cast<uint32_t>(rows_per_req), static_cast<uint32_t>(num_reqs), 1);
  swa_draft_read_batched_kernel<<<grid,
                                  128,
                                  0,
                                  current_musa_stream(cache.device())>>>(
      cache.data_ptr<c10::BFloat16>(),
      cur.data_ptr<c10::BFloat16>(),
      pages.data_ptr<int64_t>(),
      prev.data_ptr<int64_t>(),
      rows.data_ptr<c10::BFloat16>(),
      picks.data_ptr<int32_t>(),
      cache.size(0),
      cache.size(1),
      pages.size(1),
      cache.size(2),
      window,
      queries,
      padded_stride);
  check_musa_kernel_launch("V4.1 batched noncausal draft SWA read");
  return {rows, picks};
}

torch::Tensor deepseek_v41_swa_prefill_sparse_picks(
    const torch::Tensor& positions,
    const std::optional<torch::Tensor>& extra,
    int64_t previous,
    int64_t floor,
    int64_t window,
    int64_t compressed_start,
    int64_t compressed_rows) {
  CHECK(positions.is_contiguous());
  CHECK_EQ(positions.dim(), 1);
  CHECK_EQ(positions.scalar_type(), torch::kInt64);
  CHECK_EQ(positions.device().type(), torch::kPrivateUse1);
  CHECK_GT(positions.numel(), 0);
  CHECK_LE(positions.numel(), 16384);
  CHECK_GE(previous, floor);
  CHECK_GE(floor, 0);
  CHECK_GT(window, 0);
  CHECK_LE(window, 4096);
  CHECK_GE(compressed_start, window);
  CHECK_GE(compressed_rows, 0);
  CHECK_LT(compressed_start + compressed_rows, (1 << 22));
  const int64_t columns = extra.has_value() ? extra->size(1) : 0;
  const int64_t output_width = (window + columns + 63) / 64 * 64;
  CHECK_LE(output_width, 4096);
  if (extra.has_value()) {
    CHECK_EQ(extra->device(), positions.device());
    CHECK(extra->is_contiguous() && extra->dim() == 2);
    CHECK_EQ(extra->size(0), positions.numel());
    CHECK(extra->scalar_type() == torch::kInt32 ||
          extra->scalar_type() == torch::kInt64);
  } else {
    CHECK_EQ(compressed_rows, 0);
  }
  torch::DeviceGuard guard(positions.device());
  auto output = torch::empty({positions.numel(), output_width},
                             positions.options().dtype(torch::kInt32));
  const auto launch = [&](const auto* view) {
    swa_prefill_sparse_picks_kernel<<<static_cast<uint32_t>(positions.numel()),
                                      256,
                                      0,
                                      current_musa_stream(
                                          positions.device())>>>(
        positions.data_ptr<int64_t>(),
        view,
        output.data_ptr<int32_t>(),
        floor,
        previous,
        window,
        columns,
        compressed_start,
        compressed_rows,
        output_width);
  };
  if (extra.has_value() && extra->scalar_type() == torch::kInt32) {
    launch(extra->data_ptr<int32_t>());
  } else {
    launch(extra.has_value() ? extra->data_ptr<int64_t>() : nullptr);
  }
  check_musa_kernel_launch("V4.1 partition prefill sparse picks");
  return output;
}

namespace {

constexpr int32_t kW9pMaxLateReqs = 64;

struct W9pPackedLateMeta {
  int64_t t_start[kW9pMaxLateReqs];
  int64_t t_len[kW9pMaxLateReqs];
  int64_t prev[kW9pMaxLateReqs];
  int64_t w_floor[kW9pMaxLateReqs];
  int64_t row_base[kW9pMaxLateReqs];
};

template <typename TableT>
__global__ void w9p_swa_packed_late_read_kernel(
    const c10::BFloat16* __restrict__ cache,
    const c10::BFloat16* __restrict__ current_kv,
    const TableT* __restrict__ swa_table,
    c10::BFloat16* __restrict__ out_rows,
    int32_t* __restrict__ out_picks,
    W9pPackedLateMeta meta,
    int64_t window,
    int64_t padded_stride,
    int64_t block_size,
    int64_t table_cols,
    int64_t cache_rows,
    int64_t channels) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int64_t local_row = static_cast<int64_t>(blockIdx.x);
  const int64_t tl = meta.t_len[r];
  if (local_row >= window + tl) {
    return;
  }
  const int64_t prev = meta.prev[r];
  const int64_t rb = meta.row_base[r];
  const int64_t ts = meta.t_start[r];
  c10::BFloat16* dst = out_rows + (rb + local_row) * channels;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if (local_row < window) {
    const int64_t pos = prev - window + local_row;
    if (pos < 0) {
      if ((channels & 7) == 0 &&
          (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int64_t c = tid; c < (channels >> 3); c += blockDim.x) {
          dst4[c] = z;
        }
      } else {
        for (int64_t c = tid; c < channels; c += blockDim.x) {
          dst[c] = c10::BFloat16(0);
        }
      }
    } else {
      const int64_t page_idx = pos / block_size;
      const int64_t page_col = page_idx % table_cols;
      const int64_t in_blk = pos - page_idx * block_size;
      int64_t page = static_cast<int64_t>(
          swa_table[static_cast<int64_t>(r) * table_cols + page_col]);
      if (page < 0) {
        page = 0;
      }
      int64_t src_row = page * block_size + in_blk;
      if (src_row >= cache_rows) {
        src_row = cache_rows - 1;
      }
      const c10::BFloat16* src = cache + src_row * channels;
      if ((channels & 7) == 0 && ((reinterpret_cast<uintptr_t>(src) |
                                   reinterpret_cast<uintptr_t>(dst)) &
                                  15u) == 0u) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        for (int64_t c = tid; c < (channels >> 3); c += blockDim.x) {
          dst4[c] = src4[c];
        }
      } else {
        for (int64_t c = tid; c < channels; c += blockDim.x) {
          dst[c] = src[c];
        }
      }
    }
  } else {
    const int64_t q = local_row - window;
    const c10::BFloat16* src = current_kv + (ts + q) * channels;
    if ((channels & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) &
         15u) == 0u) {
      const uint4* src4 = reinterpret_cast<const uint4*>(src);
      uint4* dst4 = reinterpret_cast<uint4*>(dst);
      for (int64_t c = tid; c < (channels >> 3); c += blockDim.x) {
        dst4[c] = src4[c];
      }
    } else {
      for (int64_t c = tid; c < channels; c += blockDim.x) {
        dst[c] = src[c];
      }
    }
    const int64_t w_floor = meta.w_floor[r];
    const int64_t q_pos = prev + q;
    int32_t* p_row = out_picks + (ts + q) * padded_stride;
    for (int64_t j = tid; j < padded_stride; j += blockDim.x) {
      if (j < window) {
        const int64_t desired = q_pos - window + 1 + j;
        p_row[j] =
            (desired >= w_floor) ? static_cast<int32_t>(rb + q + 1 + j) : -1;
      } else {
        p_row[j] = -1;
      }
    }
  }
}

template <typename TableT>
__global__ void w9p_swa_packed_late_commit_kernel(
    c10::BFloat16* __restrict__ cache,
    const c10::BFloat16* __restrict__ current_kv,
    const TableT* __restrict__ swa_table,
    W9pPackedLateMeta meta,
    int64_t block_size,
    int64_t table_cols,
    int64_t cache_rows,
    int64_t channels) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int64_t q = static_cast<int64_t>(blockIdx.x);
  if (q >= meta.t_len[r]) {
    return;
  }
  const int64_t pos = meta.prev[r] + q;
  if (pos < 0) {
    return;
  }
  const int64_t page_idx = pos / block_size;
  const int64_t page_col = page_idx % table_cols;
  const int64_t in_blk = pos - page_idx * block_size;
  const int64_t page = static_cast<int64_t>(
      swa_table[static_cast<int64_t>(r) * table_cols + page_col]);
  if (page < 0) {
    return;
  }
  const int64_t dst_row = page * block_size + in_blk;
  if (dst_row < 0 || dst_row >= cache_rows) {
    return;
  }
  const c10::BFloat16* src = current_kv + (meta.t_start[r] + q) * channels;
  c10::BFloat16* dst = cache + dst_row * channels;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if ((channels & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) &
       15u) == 0u) {
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    for (int64_t c = tid; c < (channels >> 3); c += blockDim.x) {
      dst4[c] = src4[c];
    }
  } else {
    for (int64_t c = tid; c < channels; c += blockDim.x) {
      dst[c] = src[c];
    }
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_swa_packed_late_read(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& swa_table,
    const std::vector<int64_t>& t_starts,
    const std::vector<int64_t>& t_lens,
    const std::vector<int64_t>& kv_lens,
    const std::vector<int64_t>& w_floors,
    int64_t window) {
  const int64_t num_reqs = static_cast<int64_t>(t_lens.size());
  CHECK_GT(num_reqs, 0);
  CHECK_LE(num_reqs, kW9pMaxLateReqs);
  CHECK_EQ(static_cast<int64_t>(t_starts.size()), num_reqs);
  CHECK_EQ(static_cast<int64_t>(kv_lens.size()), num_reqs);
  CHECK_EQ(static_cast<int64_t>(w_floors.size()), num_reqs);
  CHECK_GE(window, 0);
  CHECK(cache.defined() && cache.dim() == 3 && cache.is_contiguous() &&
        cache.scalar_type() == torch::kBFloat16);
  CHECK(current_kv.defined() && current_kv.dim() == 2 &&
        current_kv.scalar_type() == torch::kBFloat16 &&
        current_kv.device() == cache.device());
  CHECK(swa_table.defined() && swa_table.dim() == 2 &&
        swa_table.device() == cache.device() &&
        (swa_table.scalar_type() == torch::kInt32 ||
         swa_table.scalar_type() == torch::kInt64));
  CHECK_GT(cache.size(0), 0);
  CHECK_GT(cache.size(1), 0);
  CHECK_GT(cache.size(2), 0);
  CHECK_EQ(current_kv.size(1), cache.size(2));
  CHECK_GE(swa_table.size(0), num_reqs);
  CHECK_GT(swa_table.size(1), 0);
  W9pPackedLateMeta meta{};
  int64_t total_rows = 0;
  int64_t max_rows_per_req = 0;
  for (int64_t r = 0; r < num_reqs; ++r) {
    meta.t_start[r] = t_starts[static_cast<size_t>(r)];
    meta.t_len[r] = t_lens[static_cast<size_t>(r)];
    CHECK_GE(meta.t_start[r], 0);
    CHECK_GE(meta.t_len[r], 0);
    CHECK_LE(meta.t_start[r] + meta.t_len[r], current_kv.size(0));
    meta.prev[r] = kv_lens[static_cast<size_t>(r)] - meta.t_len[r];
    meta.w_floor[r] = w_floors[static_cast<size_t>(r)];
    meta.row_base[r] = total_rows;
    const int64_t rr = window + meta.t_len[r];
    total_rows += rr;
    if (rr > max_rows_per_req) {
      max_rows_per_req = rr;
    }
  }
  torch::DeviceGuard guard(cache.device());
  const torch::Tensor cur = current_kv.contiguous();
  const torch::Tensor tbl = swa_table.contiguous();
  const int64_t channels = cache.size(2);
  const int64_t block_size = cache.size(1);
  const int64_t cache_rows = cache.size(0) * block_size;
  const int64_t table_cols = tbl.size(1);
  const int64_t padded_stride = ((window + 63) / 64) * 64;
  torch::Tensor out_rows =
      torch::empty({total_rows, channels}, cache.options());
  torch::Tensor out_picks = torch::empty({cur.size(0), padded_stride},
                                         tbl.options().dtype(torch::kInt32));
  if (max_rows_per_req == 0) {
    return {out_rows, out_picks};
  }
  const dim3 grid(static_cast<uint32_t>(max_rows_per_req),
                  static_cast<uint32_t>(num_reqs),
                  1u);
  musaStream_t stream = current_musa_stream(cache.device());
  if (tbl.scalar_type() == torch::kInt32) {
    w9p_swa_packed_late_read_kernel<int32_t>
        <<<grid, 128, 0, stream>>>(cache.data_ptr<c10::BFloat16>(),
                                   cur.data_ptr<c10::BFloat16>(),
                                   tbl.data_ptr<int32_t>(),
                                   out_rows.data_ptr<c10::BFloat16>(),
                                   out_picks.data_ptr<int32_t>(),
                                   meta,
                                   window,
                                   padded_stride,
                                   block_size,
                                   table_cols,
                                   cache_rows,
                                   channels);
  } else {
    w9p_swa_packed_late_read_kernel<int64_t>
        <<<grid, 128, 0, stream>>>(cache.data_ptr<c10::BFloat16>(),
                                   cur.data_ptr<c10::BFloat16>(),
                                   tbl.data_ptr<int64_t>(),
                                   out_rows.data_ptr<c10::BFloat16>(),
                                   out_picks.data_ptr<int32_t>(),
                                   meta,
                                   window,
                                   padded_stride,
                                   block_size,
                                   table_cols,
                                   cache_rows,
                                   channels);
  }
  check_musa_kernel_launch("V4.1 W9P batched packed late SWA read");
  return {out_rows, out_picks};
}

void deepseek_v41_swa_packed_late_commit(torch::Tensor& cache,
                                         const torch::Tensor& current_kv,
                                         const torch::Tensor& swa_table,
                                         const std::vector<int64_t>& t_starts,
                                         const std::vector<int64_t>& t_lens,
                                         const std::vector<int64_t>& kv_lens) {
  const int64_t num_reqs = static_cast<int64_t>(t_lens.size());
  CHECK_GT(num_reqs, 0);
  CHECK_LE(num_reqs, kW9pMaxLateReqs);
  CHECK_EQ(static_cast<int64_t>(t_starts.size()), num_reqs);
  CHECK_EQ(static_cast<int64_t>(kv_lens.size()), num_reqs);
  CHECK(cache.defined() && cache.dim() == 3 && cache.is_contiguous() &&
        cache.scalar_type() == torch::kBFloat16);
  CHECK(current_kv.defined() && current_kv.dim() == 2 &&
        current_kv.scalar_type() == torch::kBFloat16 &&
        current_kv.device() == cache.device());
  CHECK(swa_table.defined() && swa_table.dim() == 2 &&
        swa_table.device() == cache.device() &&
        (swa_table.scalar_type() == torch::kInt32 ||
         swa_table.scalar_type() == torch::kInt64));
  CHECK_GT(cache.size(0), 0);
  CHECK_GT(cache.size(1), 0);
  CHECK_GT(cache.size(2), 0);
  CHECK_EQ(current_kv.size(1), cache.size(2));
  CHECK_GE(swa_table.size(0), num_reqs);
  CHECK_GT(swa_table.size(1), 0);
  W9pPackedLateMeta meta{};
  int64_t max_tl = 0;
  for (int64_t r = 0; r < num_reqs; ++r) {
    meta.t_start[r] = t_starts[static_cast<size_t>(r)];
    meta.t_len[r] = t_lens[static_cast<size_t>(r)];
    CHECK_GE(meta.t_start[r], 0);
    CHECK_GE(meta.t_len[r], 0);
    CHECK_LE(meta.t_start[r] + meta.t_len[r], current_kv.size(0));
    meta.prev[r] = kv_lens[static_cast<size_t>(r)] - meta.t_len[r];
    if (meta.t_len[r] > max_tl) {
      max_tl = meta.t_len[r];
    }
  }
  if (max_tl == 0) {
    return;
  }
  torch::DeviceGuard guard(cache.device());
  const torch::Tensor cur = current_kv.contiguous();
  const torch::Tensor tbl = swa_table.contiguous();
  const int64_t channels = cache.size(2);
  const int64_t block_size = cache.size(1);
  const int64_t cache_rows = cache.size(0) * block_size;
  const int64_t table_cols = tbl.size(1);
  const dim3 grid(
      static_cast<uint32_t>(max_tl), static_cast<uint32_t>(num_reqs), 1u);
  musaStream_t stream = current_musa_stream(cache.device());
  if (tbl.scalar_type() == torch::kInt32) {
    w9p_swa_packed_late_commit_kernel<int32_t>
        <<<grid, 64, 0, stream>>>(cache.data_ptr<c10::BFloat16>(),
                                  cur.data_ptr<c10::BFloat16>(),
                                  tbl.data_ptr<int32_t>(),
                                  meta,
                                  block_size,
                                  table_cols,
                                  cache_rows,
                                  channels);
  } else {
    w9p_swa_packed_late_commit_kernel<int64_t>
        <<<grid, 64, 0, stream>>>(cache.data_ptr<c10::BFloat16>(),
                                  cur.data_ptr<c10::BFloat16>(),
                                  tbl.data_ptr<int64_t>(),
                                  meta,
                                  block_size,
                                  table_cols,
                                  cache_rows,
                                  channels);
  }
  check_musa_kernel_launch("V4.1 W9P batched packed late SWA commit");
}

}  // namespace xllm::kernel::musa
