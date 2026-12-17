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

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <type_traits>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_swa_decode_read.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/kernels/musa/musa_kernel_utils.h"

namespace xllm::kernel::musa {
namespace {

// W9E_DRAFT_BLOCK_MASK: preserve K=5 training distribution for q=0..4 when queries > 5
__device__ __forceinline__ bool w9_draft_allow_cur(
    int64_t q_row, int64_t cur_k, int64_t queries, int32_t mask_mode) {
  if (mask_mode <= 0 || queries <= 5) return true;
  if (q_row < 5) return cur_k < 5;
  if (mask_mode == 1) return cur_k <= q_row;
  if (mask_mode == 2) return (cur_k == 0) || (cur_k >= q_row - 3 && cur_k <= q_row);
  if (mask_mode == 3) return true;
  if (mask_mode == 4) return (cur_k >= q_row - 4 && cur_k <= q_row);
  return true;
}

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
                                      int64_t queries,
                                      int32_t mask_mode) {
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
    const int64_t q_row = static_cast<int64_t>(threadIdx.x);
    bool allow = (position >= 0);
    if (allow && row >= window) {
      allow = w9_draft_allow_cur(q_row, row - window, queries, mask_mode);
    }
    picks[q_row * (window + queries) + row] = allow ? row : -1;
  }
}

// W10E_SWA_TREE2L_HELPERS: branch_depth = -1 (linear), 0 (d0), 1 (d1), 2 (3B), 3 (Tree-2L: b_slot=b0@d0, b_slot+1=b1_d1@d1!)
__device__ __forceinline__ int64_t w8t_detect_tree_depth(
    int64_t queries, int64_t pos0, int64_t pos_b, int32_t is_tree_2l = 0) {
  if ((queries == 12 || queries == 16) && pos_b == pos0 + 2) {
    return (queries == 12) ? 4 : 5;
  }
  if (queries != 6 && queries != 8 && queries != 10) return -1;
  if (pos_b == pos0 + 1) return (is_tree_2l != 0) ? 3 : 0;
  if (pos_b == pos0 + 2) return 1;
  return -1;
}

__device__ __forceinline__ int64_t w8o_tree_swa_row_index(
    int64_t window, int64_t queries, int64_t q, int64_t col, int64_t position, int64_t branch_depth) {
  int64_t b_slot = queries - 2;  // 4 for q=6, 6 for q=8, 8 for q=10
  int64_t bd = branch_depth;
  if (branch_depth == 3) {
    if (q < b_slot) {
      return (position + q - window + 1 + col >= 0) ? (q + col + 1) : -1;
    }
    if (q == b_slot) {
      // Leaf 0 (b0, parent=root, eff_q=1)
      if (position + 1 - window + 1 + col < 0) return -1;
      const int64_t anchor_col = window - 2;
      if (col < anchor_col) return col + 2;
      if (col == anchor_col) return window;         // current[0] (root)
      return window + b_slot;                       // current[b_slot] (b0)
    } else {
      // Leaf 1 (b1_d1, parent=a0, eff_q=2)
      if (position + 2 - window + 1 + col < 0) return -1;
      const int64_t anchor_col = window - 3;
      if (col < anchor_col) return col + 3;
      if (col == anchor_col) return window;         // current[0] (root)
      if (col == anchor_col + 1) return window + 1; // current[1] (a0!)
      return window + b_slot + 1;                   // current[b_slot+1] (b1_d1!)
    }
  } else if (branch_depth == 4 || branch_depth == 5) {
    if (q < 6) {
      return (position + q - window + 1 + col >= 0) ? (q + col + 1) : -1;
    }
    b_slot = q & ~int64_t{1};
    bd = (branch_depth == 4) ? ((q >= 10) ? 1 : 0) : ((q >= 12) ? 1 : 0);
  } else if (branch_depth == 2) {
    if (q < 6) {
      return (position + q - window + 1 + col >= 0) ? (q + col + 1) : -1;
    }
    b_slot = (q < 8) ? 6 : 8;
    bd = (q < 8) ? 0 : 1;
  } else if (branch_depth < 0 || q < b_slot) {
    return (position + q - window + 1 + col >= 0) ? (q + col + 1) : -1;
  }
  const int64_t eff_q = (q - b_slot) + 1 + bd;  // d=0: 1,2; d=1: 2,3
  if (position + eff_q - window + 1 + col < 0) return -1;
  const int64_t anchor_col = window - 1 - eff_q;
  if (col < anchor_col) return col + eff_q + 1;
  if (col <= anchor_col + bd) return window + (col - anchor_col);  // current[0] (and current[1] for d=1)
  return window + b_slot + (col - (anchor_col + bd + 1));  // window+b_slot, window+b_slot+1
}

__device__ __forceinline__ int64_t w8o_tree_remap_comp_key(
    int64_t sel, int64_t position, int64_t queries, int64_t q, int64_t comp_ratio, int64_t branch_depth) {
  int64_t b_slot = queries - 2;
  int64_t bd = branch_depth;
  if (branch_depth == 3) {
    if (q < b_slot || comp_ratio <= 0) return sel;
    if (comp_ratio == 2) {
      const int64_t m = position >> 1;
      const int64_t g_off = b_slot >> 1;
      if ((position & 1) == 0) {
        if (q == b_slot && sel == m) return m + g_off;
      } else {
        if (q == b_slot + 1 && sel == m + 1) return m + g_off;
      }
    } else if (comp_ratio == 1) {
      if (q == b_slot && sel == position + 1) return position + b_slot;
      if (q == b_slot + 1 && sel == position + 2) return position + b_slot + 1;
    }
    return sel;
  }
  if (branch_depth == 4 || branch_depth == 5) {
    if (q < 6 || comp_ratio <= 0) return sel;
    b_slot = q & ~int64_t{1};
    bd = (branch_depth == 4) ? ((q >= 10) ? 1 : 0) : ((q >= 12) ? 1 : 0);
  } else if (branch_depth == 2) {
    if (q < 6 || comp_ratio <= 0) return sel;
    b_slot = (q < 8) ? 6 : 8;
    bd = (q < 8) ? 0 : 1;
  } else if (branch_depth < 0 || q < b_slot || comp_ratio <= 0) {
    return sel;
  }
  if (comp_ratio == 2) {
    const int64_t m = position >> 1;
    const int64_t g_off = b_slot >> 1;  // 2 for q=6, 3 for q=8/B, 4 for C
    if (bd == 0) {
      if ((position & 1) == 0) {
        if (sel == m) return m + g_off;
      } else {
        if (q == b_slot + 1 && sel == m + 1) return m + g_off;
      }
    } else {  // bd == 1
      if ((position & 1) == 0) {
        if (q == b_slot + 1 && sel == m + 1) return m + g_off;
      } else {
        if (sel == m + 1) return m + g_off;
      }
    }
  } else if (comp_ratio == 1) {
    if (sel == position + 1 + bd) return position + b_slot;
    if (q == b_slot + 1 && sel == position + 2 + bd) return position + b_slot + 1;
  }
  return sel;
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
  if ((width & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(dst_row) |
        reinterpret_cast<uintptr_t>(source)) &
       15u) == 0u) {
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

struct BatchedCompressedViews {
  const c10::BFloat16* ptrs[kMaxBatchedDecodeReqs];
  int64_t rows[kMaxBatchedDecodeReqs];
};

// Wave 5C-OPT2: Templatized TableT/PosT to accept native int32 without cast kernels!
template <bool HasCompressed, typename ExtraT, typename TableT, typename PosT>
__global__ void swa_verify_read_batched_kernel(
    c10::BFloat16* cache,
    const c10::BFloat16* __restrict__ current,
    const TableT* __restrict__ table,
    const PosT* __restrict__ positions,
    BatchedCompressedViews comp_views,
    const ExtraT* __restrict__ extra,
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
    int64_t comp_ratio,
    int32_t do_fuse_scatter,
    int32_t is_tree_2l = 0) {
  // W8O_SWA_BATCHED_TREE2B
  const int64_t req = static_cast<int64_t>(blockIdx.y);
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t q_base = req * queries;
  const int64_t row_base = req * rows_per_req;
  const TableT* req_table = table + req * table_columns;
  const int64_t position = static_cast<int64_t>(positions[q_base]);
  CUDA_KERNEL_ASSERT(position >= 0);
  const int64_t is_tree_2b = w8t_detect_tree_depth(queries, position, static_cast<int64_t>(positions[q_base + queries - 2]), is_tree_2l);  // W8T_SWA_DEPTH_CALLS

  const int64_t history_position = position - window + row;
  int64_t physical = 0;
  if (row < window && history_position >= 0) {
    const int64_t block =
        static_cast<int64_t>(req_table[(history_position / block_size) % table_columns]);
    const int64_t read_block = block < 0 ? 0 : block;
    CUDA_KERNEL_ASSERT(read_block < physical_blocks);
    physical = read_block * block_size + history_position % block_size;
  }

  const int64_t compressed_start = window + queries;
  const int64_t comp_rows = HasCompressed ? comp_views.rows[req] : 0;
  const c10::BFloat16* comp_ptr = HasCompressed ? comp_views.ptrs[req] : nullptr;
  const ExtraT* req_extra =
      HasCompressed ? extra + q_base * extra_columns : nullptr;

  const c10::BFloat16* source = nullptr;
  c10::BFloat16* scatter_dst = nullptr;
  if (row < window) {
    if (history_position >= 0) {
      source = cache + physical * width;
    }
  } else if (row < compressed_start) {
    const int64_t q_local = row - window;
    source = current + (q_base + q_local) * width;
    if (do_fuse_scatter != 0) {
      const int64_t write_pos = (is_tree_2b >= 0)
          ? (position + q_local)
          : static_cast<int64_t>(positions[q_base + q_local]);
      const int64_t wblock =
          static_cast<int64_t>(req_table[(write_pos / block_size) % table_columns]);
      if (wblock >= 0) {
        CUDA_KERNEL_ASSERT(wblock < physical_blocks);
        const int64_t wslot = wblock * block_size + (write_pos % block_size);
        scatter_dst = cache + wslot * width;
      }
    }
  } else if constexpr (HasCompressed) {
    const int64_t offset = row - compressed_start;
    const int64_t eq = extra_columns > 0 ? (offset / extra_columns) : 0;
    const int64_t selected = w8o_tree_remap_comp_key(
        static_cast<int64_t>(req_extra[offset]), position, queries, eq, comp_ratio, is_tree_2b);
    if (selected >= 0 && selected < comp_rows) {
      source = comp_ptr + selected * width;
    }
  }

  c10::BFloat16* dst_row = rows_out + (row_base + row) * width;
  if ((width & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(dst_row) |
        reinterpret_cast<uintptr_t>(source) |
        reinterpret_cast<uintptr_t>(scatter_dst)) &
       15u) == 0u) {
    const int64_t vec_width = width >> 3;
    uint4* dst_vec = reinterpret_cast<uint4*>(dst_row);
    const uint4* src_vec = reinterpret_cast<const uint4*>(source);
    uint4* sc_vec = reinterpret_cast<uint4*>(scatter_dst);
    const uint4 zero_vec = make_uint4(0u, 0u, 0u, 0u);
    if (sc_vec != nullptr && src_vec != nullptr) {
      for (int64_t v = threadIdx.x; v < vec_width; v += blockDim.x) {
        const uint4 val = src_vec[v];
        dst_vec[v] = val;
        sc_vec[v] = val;
      }
    } else {
      for (int64_t v = threadIdx.x; v < vec_width; v += blockDim.x) {
        dst_vec[v] = src_vec == nullptr ? zero_vec : src_vec[v];
      }
    }
  } else {
    for (int64_t column = threadIdx.x; column < width; column += blockDim.x) {
      const c10::BFloat16 val =
          source == nullptr ? static_cast<c10::BFloat16>(0.0f) : source[column];
      dst_row[column] = val;
      if (scatter_dst != nullptr) scatter_dst[column] = val;
    }
  }

  if (row >= queries) {
    return;
  }

  // W8O_SWA_BATCHED_PICKS_TREE2B
  const int64_t stride = window + extra_columns;
  int32_t* dst_picks = picks_out + (q_base + row) * padded_stride;
  for (int64_t column = threadIdx.x; column < padded_stride;
       column += blockDim.x) {
    int32_t pick = -1;
    if (column < window) {
      const int64_t local_row = w8o_tree_swa_row_index(window, queries, row, column, position, is_tree_2b);
      if (local_row >= 0) {
        pick = static_cast<int32_t>(row_base + local_row);
      }
    } else if constexpr (HasCompressed) {
      if (column < stride) {
        const int64_t offset = row * extra_columns + (column - window);
        const int64_t selected = w8o_tree_remap_comp_key(
            static_cast<int64_t>(req_extra[offset]), position, queries, row, comp_ratio, is_tree_2b);
        if (selected >= 0 && selected < comp_rows) {
          pick = static_cast<int32_t>(row_base + compressed_start + offset);
        }
      }
    }
    dst_picks[column] = pick;
  }

  if (threadIdx.x == 0) {
    const int64_t write_pos = (is_tree_2b >= 0) ? (position + row) : static_cast<int64_t>(positions[q_base + row]);
    CUDA_KERNEL_ASSERT((is_tree_2b >= 0) || write_pos == position + row);
    const int64_t wblock =
        static_cast<int64_t>(req_table[(write_pos / block_size) % table_columns]);
    int64_t wslot = -1;
    if (wblock >= 0) {
      CUDA_KERNEL_ASSERT(wblock < physical_blocks);
      wslot = wblock * block_size + (write_pos % block_size);
    }
    slots_out[q_base + row] = wslot;
  }
}

template <typename TableT, typename PosT>
__global__ void __launch_bounds__(128) swa_verify_update_swa_only_batched_kernel(
    c10::BFloat16* cache,
    const c10::BFloat16* __restrict__ current,
    const TableT* __restrict__ table,
    const PosT* __restrict__ positions,
    c10::BFloat16* __restrict__ rows_inout,
    const int64_t* __restrict__ scatter_slots,
    int64_t physical_blocks,
    int64_t block_size,
    int64_t table_columns,
    int64_t width,
    int64_t window,
    int64_t queries,
    int64_t rows_per_req) {
  const int64_t req = static_cast<int64_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  if (row >= window + queries) return;
  const int64_t q_base = req * queries;
  const int64_t row_base = req * rows_per_req;
  const TableT* req_table = table + req * table_columns;
  const int64_t position = static_cast<int64_t>(positions[q_base]);

  const c10::BFloat16* source = nullptr;
  c10::BFloat16* scatter_dst = nullptr;
  if (row < window) {
    const int64_t history_position = position - window + row;
    if (history_position >= 0) {
      const int64_t block =
          static_cast<int64_t>(req_table[(history_position / block_size) % table_columns]);
      const int64_t read_block = block < 0 ? 0 : block;
      CUDA_KERNEL_ASSERT(read_block < physical_blocks);
      const int64_t physical = read_block * block_size + history_position % block_size;
      source = cache + physical * width;
    }
  } else {
    const int64_t q_idx = q_base + (row - window);
    source = current + q_idx * width;
    if (scatter_slots != nullptr) {
      const int64_t slot = scatter_slots[q_idx];
      if (slot >= 0 && slot < physical_blocks * block_size) {
        scatter_dst = cache + slot * width;
      }
    }
  }

  c10::BFloat16* dst_row = rows_inout + (row_base + row) * width;
  if ((width & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(dst_row) | reinterpret_cast<uintptr_t>(source) |
        reinterpret_cast<uintptr_t>(scatter_dst)) & 15u) == 0u) {
    const int64_t vec_width = width >> 3;
    uint4* dst_vec = reinterpret_cast<uint4*>(dst_row);
    const uint4* src_vec = reinterpret_cast<const uint4*>(source);
    uint4* sc_vec = reinterpret_cast<uint4*>(scatter_dst);
    const uint4 zero_vec = make_uint4(0u, 0u, 0u, 0u);
    if (sc_vec != nullptr && src_vec != nullptr) {
      for (int64_t v = lane; v < vec_width; v += 32) {
        const uint4 val = src_vec[v];
        dst_vec[v] = val;
        sc_vec[v] = val;
      }
    } else {
      for (int64_t v = lane; v < vec_width; v += 32) {
        dst_vec[v] = src_vec == nullptr ? zero_vec : src_vec[v];
      }
    }
  } else {
    for (int64_t column = lane; column < width; column += 32) {
      const c10::BFloat16 val =
          source == nullptr ? static_cast<c10::BFloat16>(0.0f) : source[column];
      dst_row[column] = val;
      if (scatter_dst != nullptr) scatter_dst[column] = val;
    }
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
    int64_t padded_stride,
    int32_t mask_mode) {  // W9E_DRAFT_BATCHED_MASK_SIG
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
  if ((width & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(dst_row) |
        reinterpret_cast<uintptr_t>(src_row)) &
       15u) == 0u) {
    const int64_t vec_width = width >> 3;
    uint4* dst_vec = reinterpret_cast<uint4*>(dst_row);
    const uint4* src_vec = reinterpret_cast<const uint4*>(src_row);
    const uint4 zero_vec = make_uint4(0u, 0u, 0u, 0u);
    for (int64_t v = threadIdx.x; v < vec_width; v += blockDim.x) {
      dst_vec[v] = src_vec == nullptr ? zero_vec : src_vec[v];
    }
  } else {
    for (int64_t column = threadIdx.x; column < width; column += blockDim.x) {
      dst_row[column] =
          src_row == nullptr ? static_cast<c10::BFloat16>(0.0f) : src_row[column];
    }
  }

  // W9E_DRAFT_BATCHED_MASK_BODY
  if (row < queries) {
    int32_t* dst_picks = picks_out + (q_base + row) * padded_stride;
    for (int64_t col = threadIdx.x; col < padded_stride; col += blockDim.x) {
      int32_t pick = -1;
      if (col < rows_per_req && (context - window + col) >= 0) {
        if (col < window || w9_draft_allow_cur(row, col - window, queries, mask_mode)) {
          pick = static_cast<int32_t>(row_base + col);
        }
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
  CHECK_LE(current_kv.size(0), 16);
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
  static const int32_t w9_draft_mask_mode_s = []() {
    const char* e = std::getenv("XLLM_DSV41_W9_DRAFT_MASK_MODE");
    return (e && e[0]) ? std::atoi(e) : 0;
  }();
  // W9E_DRAFT_MASK_LAUNCH_S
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
      queries,
      w9_draft_mask_mode_s);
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
  CHECK_LE(current_kv.size(0), 16);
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
  const char* packing = std::getenv("XLLM_DSV41_VERIFY_PACKED_COMPRESSED_READ");
  // Keep the sparse pick order unchanged. Each query gets a private copy of
  // its selected compressed rows, so no device-wide deduplication is needed.
  const int64_t selected_rows = queries * extra_columns;
  const bool pack_selected =
      packing != nullptr && packing[0] == '1' && packing[1] == '\0' &&
      queries > 1 && selected_rows > 0 && selected_rows < compressed_rows;
  const int64_t rows_count =
      window + queries + (pack_selected ? selected_rows : compressed_rows);
  if (pack_selected) {
    LOG_FIRST_N(INFO, 1)
        << "Native V4.1 verify packs selected compressed KV rows: source="
        << compressed_rows << ", packed=" << selected_rows
        << ", queries=" << queries;
  }
  const char* normalized = std::getenv("XLLM_DSV41_VERIFY_NORMALIZED_PICKS");
  const int64_t stride = window + extra_columns;
  const bool prepare_picks = pack_selected && normalized != nullptr &&
                             normalized[0] == '1' && normalized[1] == '\0' &&
                             stride % 64 == 0 &&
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


// Wave 5H-2: Direct paged compressed-key lookup struct & kernel (zero key_read->materialize()!)
template <typename KeyTableT>
struct BatchedPagedKeyTables {
  const KeyTableT* ptrs[kMaxBatchedDecodeReqs];
  int64_t cols[kMaxBatchedDecodeReqs];
};

template <typename ExtraT, typename TableT, typename KeyTableT, typename PosT>
__global__ void swa_verify_read_batched_paged_kernel(
    c10::BFloat16* cache,
    const c10::BFloat16* __restrict__ current,
    const TableT* __restrict__ table,
    const PosT* __restrict__ positions,
    const c10::BFloat16* __restrict__ key_cache,
    BatchedPagedKeyTables<KeyTableT> key_tables,
    const ExtraT* __restrict__ extra,
    c10::BFloat16* __restrict__ rows_out,
    int32_t* __restrict__ picks_out,
    int64_t* __restrict__ slots_out,
    int64_t physical_blocks,
    int64_t block_size,
    int64_t table_columns,
    int64_t key_physical_blocks,
    int64_t key_block_size,
    int64_t comp_committed,
    int64_t width,
    int64_t window,
    int64_t extra_columns,
    int64_t queries,
    int64_t rows_per_req,
    int64_t padded_stride,
    int64_t comp_ratio,
    int32_t do_fuse_scatter,
    int32_t is_tree_2l = 0) {
  // W8O_SWA_PAGED_TREE2B
  const int64_t req = static_cast<int64_t>(blockIdx.y);
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t q_base = req * queries;
  const int64_t row_base = req * rows_per_req;
  const TableT* req_table = table + req * table_columns;
  const int64_t position = static_cast<int64_t>(positions[q_base]);
  CUDA_KERNEL_ASSERT(position >= 0);
  const int64_t is_tree_2b = w8t_detect_tree_depth(queries, position, static_cast<int64_t>(positions[q_base + queries - 2]), is_tree_2l);  // W8T_SWA_DEPTH_CALLS

  const int64_t history_position = position - window + row;
  int64_t physical = 0;
  if (row < window && history_position >= 0) {
    const int64_t block =
        static_cast<int64_t>(req_table[(history_position / block_size) % table_columns]);
    const int64_t read_block = block < 0 ? 0 : block;
    CUDA_KERNEL_ASSERT(read_block < physical_blocks);
    physical = read_block * block_size + history_position % block_size;
  }

  const int64_t compressed_start = window + queries;
  const ExtraT* req_extra = extra + q_base * extra_columns;
  const KeyTableT* req_kt = key_tables.ptrs[req];
  const int64_t kt_cols = key_tables.cols[req];

  const c10::BFloat16* source = nullptr;
  c10::BFloat16* scatter_dst = nullptr;
  if (row < window) {
    if (history_position >= 0) {
      source = cache + physical * width;
    }
  } else if (row < compressed_start) {
    const int64_t q_local = row - window;
    source = current + (q_base + q_local) * width;
    if (do_fuse_scatter != 0) {
      const int64_t write_pos = (is_tree_2b >= 0)
          ? (position + q_local)
          : static_cast<int64_t>(positions[q_base + q_local]);
      const int64_t wblock =
          static_cast<int64_t>(req_table[(write_pos / block_size) % table_columns]);
      if (wblock >= 0) {
        CUDA_KERNEL_ASSERT(wblock < physical_blocks);
        const int64_t wslot = wblock * block_size + (write_pos % block_size);
        scatter_dst = cache + wslot * width;
      }
    }
  } else {
    const int64_t offset = row - compressed_start;
    const int64_t eq = extra_columns > 0 ? (offset / extra_columns) : 0;
    const int64_t selected = w8o_tree_remap_comp_key(
        static_cast<int64_t>(req_extra[offset]), position, queries, eq, comp_ratio, is_tree_2b);
    if (selected >= 0 && selected < comp_committed) {
      const int64_t page_idx = selected / key_block_size;
      if (page_idx < kt_cols) {
        const int64_t kblock = static_cast<int64_t>(req_kt[page_idx]);
        if (kblock >= 0 && kblock < key_physical_blocks) {
          source = key_cache + (kblock * key_block_size + (selected % key_block_size)) * width;
        }
      }
    }
  }

  c10::BFloat16* dst_row = rows_out + (row_base + row) * width;
  if ((width & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(dst_row) |
        reinterpret_cast<uintptr_t>(source) |
        reinterpret_cast<uintptr_t>(scatter_dst)) &
       15u) == 0u) {
    const int64_t vec_width = width >> 3;
    uint4* dst_vec = reinterpret_cast<uint4*>(dst_row);
    const uint4* src_vec = reinterpret_cast<const uint4*>(source);
    uint4* sc_vec = reinterpret_cast<uint4*>(scatter_dst);
    const uint4 zero_vec = make_uint4(0u, 0u, 0u, 0u);
    if (sc_vec != nullptr && src_vec != nullptr) {
      for (int64_t v = threadIdx.x; v < vec_width; v += blockDim.x) {
        const uint4 val = src_vec[v];
        dst_vec[v] = val;
        sc_vec[v] = val;
      }
    } else {
      for (int64_t v = threadIdx.x; v < vec_width; v += blockDim.x) {
        dst_vec[v] = src_vec == nullptr ? zero_vec : src_vec[v];
      }
    }
  } else {
    for (int64_t column = threadIdx.x; column < width; column += blockDim.x) {
      const c10::BFloat16 val =
          source == nullptr ? static_cast<c10::BFloat16>(0.0f) : source[column];
      dst_row[column] = val;
      if (scatter_dst != nullptr) scatter_dst[column] = val;
    }
  }

  if (row >= queries) {
    return;
  }

  // W8O_SWA_PAGED_PICKS_TREE2B
  const int64_t stride = window + extra_columns;
  int32_t* dst_picks = picks_out + (q_base + row) * padded_stride;
  for (int64_t column = threadIdx.x; column < padded_stride;
       column += blockDim.x) {
    int32_t pick = -1;
    if (column < window) {
      const int64_t local_row = w8o_tree_swa_row_index(window, queries, row, column, position, is_tree_2b);
      if (local_row >= 0) {
        pick = static_cast<int32_t>(row_base + local_row);
      }
    } else if (column < stride) {
      const int64_t offset = row * extra_columns + (column - window);
      const int64_t selected = w8o_tree_remap_comp_key(
          static_cast<int64_t>(req_extra[offset]), position, queries, row, comp_ratio, is_tree_2b);
      if (selected >= 0 && selected < comp_committed) {
        pick = static_cast<int32_t>(row_base + compressed_start + offset);
      }
    }
    dst_picks[column] = pick;
  }

  if (threadIdx.x == 0) {
    const int64_t write_pos = (is_tree_2b >= 0) ? (position + row) : static_cast<int64_t>(positions[q_base + row]);
    CUDA_KERNEL_ASSERT((is_tree_2b >= 0) || write_pos == position + row);
    const int64_t wblock =
        static_cast<int64_t>(req_table[(write_pos / block_size) % table_columns]);
    int64_t wslot = -1;
    if (wblock >= 0) {
      CUDA_KERNEL_ASSERT(wblock < physical_blocks);
      wslot = wblock * block_size + (write_pos % block_size);
    }
    slots_out[q_base + row] = wslot;
  }
}

// W6J-3: 2-phase race-free smem hash dedup of extra[queries, extra_columns] per request!
// Cuts ~80% duplicate KV row copies + shrinks L2 footprint 5x for dsa_prefill_kernel across 38 layers.
template <typename ExtraT, typename TableT, typename PosT>
__global__ void __launch_bounds__(256) w6j_swa_verify_dedup_picks_kernel(
    const TableT* __restrict__ table,
    const PosT* __restrict__ positions,
    const ExtraT* __restrict__ extra,
    int32_t* __restrict__ unique_keys_out,
    int32_t* __restrict__ num_uniq_out,
    int32_t* __restrict__ picks_out,
    int64_t* __restrict__ slots_out,
    int64_t physical_blocks,
    int64_t block_size,
    int64_t table_columns,
    int64_t comp_committed,
    int64_t window,
    int64_t extra_columns,
    int64_t queries,
    int64_t rows_per_req,
    int64_t padded_stride,
    int64_t comp_ratio,
    int32_t is_tree_2l = 0) {
  // W8O_SWA_DEDUP_TREE2B
  constexpr int32_t kHtSize = 4096;
  constexpr uint32_t kHtMask = kHtSize - 1u;
  __shared__ int32_t ht_key[kHtSize];
  __shared__ int16_t ht_slot[kHtSize];
  __shared__ int32_t s_num_uniq;

  const int32_t tid = threadIdx.x;
  for (int32_t i = tid; i < kHtSize; i += 256) {
    ht_key[i] = -1;
  }
  if (tid == 0) s_num_uniq = 0;
  __syncthreads();

  const int64_t req = static_cast<int64_t>(blockIdx.x);
  const int64_t q_base = req * queries;
  const int64_t row_base = req * rows_per_req;
  const int64_t max_extra = queries * extra_columns;
  const int64_t compressed_start = window + queries;
  const ExtraT* req_extra = extra + q_base * extra_columns;
  int32_t* req_u = unique_keys_out + req * max_extra;

  // W8O_SWA_DEDUP_BODY_TREE2B
  const int64_t position = static_cast<int64_t>(positions[q_base]);
  const int64_t is_tree_2b = w8t_detect_tree_depth(queries, position, static_cast<int64_t>(positions[q_base + queries - 2]), is_tree_2l);  // W8T_SWA_DEPTH_CALLS

  // Phase 1: Insert every valid selected key into smem hash table
  for (int64_t idx = tid; idx < max_extra; idx += 256) {
    const int64_t eq = extra_columns > 0 ? (idx / extra_columns) : 0;
    const int64_t sel64 = w8o_tree_remap_comp_key(
        static_cast<int64_t>(req_extra[idx]), position, queries, eq, comp_ratio, is_tree_2b);
    if (sel64 >= 0 && sel64 < comp_committed) {
      const int32_t key = static_cast<int32_t>(sel64);
      uint32_t h = (static_cast<uint32_t>(key) * 2654435761u) & kHtMask;
      while (true) {
        const int32_t cur = ht_key[h];
        if (cur == key) break;
        if (cur == -1) {
          const int32_t prev = atomicCAS(&ht_key[h], -1, key);
          if (prev == -1) {
            const int32_t u = atomicAdd(&s_num_uniq, 1);
            ht_slot[h] = static_cast<int16_t>(u);
            req_u[u] = key;
            break;
          }
          if (prev == key) break;
        }
        h = (h + 1u) & kHtMask;
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    num_uniq_out[req] = s_num_uniq;
  }

  // Phase 2: Fill picks_out (100% read-only hash lookup!) and slots_out
  const int64_t stride = window + extra_columns;
  const int64_t total_picks = queries * padded_stride;
  for (int64_t p = tid; p < total_picks; p += 256) {
    const int64_t q = p / padded_stride;
    const int64_t col = p - q * padded_stride;
    int32_t pick = -1;
    if (col < window) {
      const int64_t local_row = w8o_tree_swa_row_index(window, queries, q, col, position, is_tree_2b);
      if (local_row >= 0) {
        pick = static_cast<int32_t>(row_base + local_row);
      }
    } else if (col < stride) {
      const int64_t sel64 = w8o_tree_remap_comp_key(
          static_cast<int64_t>(req_extra[q * extra_columns + (col - window)]),
          position, queries, q, comp_ratio, is_tree_2b);
      if (sel64 >= 0 && sel64 < comp_committed) {
        const int32_t key = static_cast<int32_t>(sel64);
        uint32_t h = (static_cast<uint32_t>(key) * 2654435761u) & kHtMask;
        while (ht_key[h] != key) {
          h = (h + 1u) & kHtMask;
        }
        pick = static_cast<int32_t>(row_base + compressed_start + static_cast<int32_t>(ht_slot[h]));
      }
    }
    picks_out[(q_base + q) * padded_stride + col] = pick;
  }

  if (tid < queries) {
    const TableT* req_table = table + req * table_columns;
    const int64_t write_pos = (is_tree_2b >= 0) ? (position + tid) : static_cast<int64_t>(positions[q_base + tid]);
    const int64_t wblock =
        static_cast<int64_t>(req_table[(write_pos / block_size) % table_columns]);
    int64_t wslot = -1;
    if (wblock >= 0) {
      CUDA_KERNEL_ASSERT(wblock < physical_blocks);
      wslot = wblock * block_size + (write_pos % block_size);
    }
    slots_out[q_base + tid] = wslot;
  }
}


// Wave 9Q-3a: O(1) 8KB SMEM Bitmap Dedup (ZERO atomicCAS hash collisions!) for comp_committed <= 65536
template <typename ExtraT, typename TableT, typename PosT>
__global__ void __launch_bounds__(256) w9q_swa_verify_dedup_bitmap_kernel(
    const TableT* __restrict__ table,
    const PosT* __restrict__ positions,
    const ExtraT* __restrict__ extra,
    int32_t* __restrict__ unique_keys_out,
    int32_t* __restrict__ num_uniq_out,
    int32_t* __restrict__ picks_out,
    int64_t* __restrict__ slots_out,
    int64_t physical_blocks,
    int64_t block_size,
    int64_t table_columns,
    int64_t comp_committed,
    int64_t window,
    int64_t extra_columns,
    int64_t queries,
    int64_t rows_per_req,
    int64_t padded_stride,
    int64_t comp_ratio,
    int32_t is_tree_2l = 0) {
  constexpr int32_t kWords = 2048;  // 65536 bits = 8KB
  __shared__ uint32_t s_bm[kWords];
  __shared__ uint16_t s_pref[kWords];
  __shared__ uint32_t s_wsum[8];
  __shared__ uint32_t s_wbase[8];
  __shared__ uint32_t s_total;

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t req = static_cast<int64_t>(blockIdx.x);
  const int64_t q_base = req * queries;
  const int64_t row_base = req * rows_per_req;
  const int64_t max_extra = queries * extra_columns;
  const int64_t compressed_start = window + queries;
  const int32_t num_words = static_cast<int32_t>((comp_committed + 31) >> 5);

  for (int32_t w = tid; w < num_words; w += 256) {
    s_bm[w] = 0u;
  }
  __syncthreads();

  const ExtraT* req_extra = extra + q_base * extra_columns;
  const int64_t position = static_cast<int64_t>(positions[q_base]);
  const int64_t is_tree_2b = w8t_detect_tree_depth(
      queries, position, static_cast<int64_t>(positions[q_base + queries - 2]), is_tree_2l);

  for (int64_t idx = tid; idx < max_extra; idx += 256) {
    const int64_t eq = extra_columns > 0 ? (idx / extra_columns) : 0;
    const int64_t sel64 = w8o_tree_remap_comp_key(
        static_cast<int64_t>(req_extra[idx]), position, queries, eq, comp_ratio, is_tree_2b);
    if (sel64 >= 0 && sel64 < comp_committed) {
      const int32_t k = static_cast<int32_t>(sel64);
      atomicOr(&s_bm[k >> 5], 1u << (k & 31));
    }
  }
  __syncthreads();

  uint32_t running = 0u;
  int32_t* req_u = unique_keys_out + req * max_extra;
  for (int32_t base = 0; base < num_words; base += 256) {
    const int32_t w = base + tid;
    const uint32_t bits = (w < num_words) ? s_bm[w] : 0u;
    const uint32_t cnt = static_cast<uint32_t>(__popc(bits));
    uint32_t sc = cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t up = __shfl_up_sync(0xffffffffu, sc, off);
      if (lane >= off) sc += up;
    }
    if (lane == 31) s_wsum[warp] = sc;
    __syncthreads();
    if (warp == 0) {
      uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
      uint32_t wi = ws;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, wi, off);
        if (lane >= off) wi += up;
      }
      if (lane < 8) s_wbase[lane] = wi - ws;
      if (lane == 7) s_total = wi;
    }
    __syncthreads();
    if (w < num_words) {
      const uint32_t excl = running + s_wbase[warp] + (sc - cnt);
      s_pref[w] = static_cast<uint16_t>(excl);
      uint32_t m = bits;
      uint32_t pos = excl;
      while (m != 0u) {
        const int b = __ffs(static_cast<int>(m)) - 1;
        req_u[pos++] = (w << 5) | b;
        m &= (m - 1u);
      }
    }
    running += s_total;
    __syncthreads();
  }
  if (tid == 0) {
    num_uniq_out[req] = static_cast<int32_t>(running);
  }

  const int64_t stride = window + extra_columns;
  const int64_t total_picks = queries * padded_stride;
  for (int64_t p = tid; p < total_picks; p += 256) {
    const int64_t q = p / padded_stride;
    const int64_t col = p - q * padded_stride;
    int32_t pick = -1;
    if (col < window) {
      const int64_t local_row = w8o_tree_swa_row_index(window, queries, q, col, position, is_tree_2b);
      if (local_row >= 0) {
        pick = static_cast<int32_t>(row_base + local_row);
      }
    } else if (col < stride) {
      const int64_t sel64 = w8o_tree_remap_comp_key(
          static_cast<int64_t>(req_extra[q * extra_columns + (col - window)]),
          position, queries, q, comp_ratio, is_tree_2b);
      if (sel64 >= 0 && sel64 < comp_committed) {
        const int32_t k = static_cast<int32_t>(sel64);
        const int32_t w = k >> 5;
        const int32_t b = k & 31;
        const uint32_t mask = (b == 0) ? 0u : ((1u << b) - 1u);
        const int32_t slot = static_cast<int32_t>(s_pref[w]) + __popc(s_bm[w] & mask);
        pick = static_cast<int32_t>(row_base + compressed_start + slot);
      }
    }
    picks_out[(q_base + q) * padded_stride + col] = pick;
  }

  if (tid < queries) {
    const TableT* req_table = table + req * table_columns;
    const int64_t write_pos = (is_tree_2b >= 0) ? (position + tid) : static_cast<int64_t>(positions[q_base + tid]);
    const int64_t wblock =
        static_cast<int64_t>(req_table[(write_pos / block_size) % table_columns]);
    int64_t wslot = -1;
    if (wblock >= 0) {
      CUDA_KERNEL_ASSERT(wblock < physical_blocks);
      wslot = wblock * block_size + (write_pos % block_size);
    }
    slots_out[q_base + tid] = wslot;
  }
}

// W6J-3 Kernel 2: 1 warp per row (4 rows/CTA, 128 threads), instant early-exit above active unique rows!
template <typename TableT, typename KeyTableT, typename PosT>
__global__ void __launch_bounds__(128) w6j_swa_verify_copy_dedup_kernel(
    c10::BFloat16* cache,
    const c10::BFloat16* __restrict__ current,
    const TableT* __restrict__ table,
    const PosT* __restrict__ positions,
    const c10::BFloat16* __restrict__ key_cache,
    BatchedPagedKeyTables<KeyTableT> key_tables,
    const int32_t* __restrict__ unique_keys,
    const int32_t* __restrict__ num_uniq,
    c10::BFloat16* __restrict__ rows_out,
    const int64_t* __restrict__ scatter_slots,
    int64_t physical_blocks,
    int64_t block_size,
    int64_t table_columns,
    int64_t key_physical_blocks,
    int64_t key_block_size,
    int64_t width,
    int64_t window,
    int64_t max_extra,
    int64_t queries,
    int64_t rows_per_req) {
  const int64_t req = static_cast<int64_t>(blockIdx.y);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t compressed_start = window + queries;
  const int64_t active_rows = compressed_start + static_cast<int64_t>(num_uniq[req]);
  const int64_t row_step = static_cast<int64_t>(gridDim.x) * 4;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp; row < active_rows; row += row_step) {

  const int64_t q_base = req * queries;
  const int64_t row_base = req * rows_per_req;
  const c10::BFloat16* source = nullptr;
  c10::BFloat16* scatter_dst = nullptr;
  if (row < window) {
    const int64_t position = static_cast<int64_t>(positions[q_base]);
    const int64_t history_position = position - window + row;
    if (history_position >= 0) {
      const TableT* req_table = table + req * table_columns;
      const int64_t block =
          static_cast<int64_t>(req_table[(history_position / block_size) % table_columns]);
      const int64_t read_block = block < 0 ? 0 : block;
      const int64_t physical = read_block * block_size + history_position % block_size;
      source = cache + physical * width;
    }
  } else if (row < compressed_start) {
    const int64_t q_idx = q_base + (row - window);
    source = current + q_idx * width;
    if (scatter_slots != nullptr) {
      const int64_t slot = scatter_slots[q_idx];
      if (slot >= 0 && slot < physical_blocks * block_size) {
        scatter_dst = cache + slot * width;
      }
    }
  } else {
    const int64_t selected =
        static_cast<int64_t>(unique_keys[req * max_extra + (row - compressed_start)]);
    const KeyTableT* req_kt = key_tables.ptrs[req];
    const int64_t kt_cols = key_tables.cols[req];
    const int64_t page_idx = selected / key_block_size;
    if (page_idx >= 0 && page_idx < kt_cols) {
      const int64_t kblock = static_cast<int64_t>(req_kt[page_idx]);
      if (kblock >= 0 && kblock < key_physical_blocks) {
        source = key_cache + (kblock * key_block_size + (selected % key_block_size)) * width;
      }
    }
  }

  c10::BFloat16* dst_row = rows_out + (row_base + row) * width;
  if ((width & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(dst_row) | reinterpret_cast<uintptr_t>(source) |
        reinterpret_cast<uintptr_t>(scatter_dst)) & 15u) == 0u) {
    const int64_t vec_width = width >> 3;
    uint4* dst_vec = reinterpret_cast<uint4*>(dst_row);
    const uint4* src_vec = reinterpret_cast<const uint4*>(source);
    uint4* sc_vec = reinterpret_cast<uint4*>(scatter_dst);
    const uint4 zero_vec = make_uint4(0u, 0u, 0u, 0u);
    if (sc_vec != nullptr && src_vec != nullptr) {
      for (int64_t v = lane; v < vec_width; v += 32) {
        const uint4 val = src_vec[v];
        dst_vec[v] = val;
        sc_vec[v] = val;
      }
    } else {
      for (int64_t v = lane; v < vec_width; v += 32) {
        dst_vec[v] = (src_vec == nullptr) ? zero_vec : src_vec[v];
      }
    }
  } else {
    for (int64_t c = lane; c < width; c += 32) {
      const c10::BFloat16 val =
          (source == nullptr) ? static_cast<c10::BFloat16>(0.0f) : source[c];
      dst_row[c] = val;
      if (scatter_dst != nullptr) scatter_dst[c] = val;
    }
  }
  }
}

// W8O_SWA_BATCHED_WRAPPER
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_swa_verify_read_batched(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& table,
    const torch::Tensor& positions,
    int64_t window,
    const std::vector<torch::Tensor>& compressed_views,
    const std::optional<torch::Tensor>& extra_batched,
    int64_t comp_ratio,
    bool fuse_scatter,
    bool* did_fuse_scatter) {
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
  CHECK_LE(queries, 16);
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
  const torch::Tensor pages = table.contiguous();
  const torch::Tensor pos = positions.contiguous();
  BatchedCompressedViews views{};
  int64_t extra_columns = 0;
  torch::Tensor extra_contig;
  if (has_compressed) {
    CHECK_EQ(static_cast<int64_t>(compressed_views.size()), num_reqs);
    CHECK(extra_batched->defined());
    CHECK_EQ(extra_batched->device(), cache.device());
    CHECK_EQ(extra_batched->dim(), 2);
    CHECK_EQ(extra_batched->size(0), cur.size(0));
    CHECK(extra_batched->scalar_type() == torch::kInt32 ||
          extra_batched->scalar_type() == torch::kInt64);
    extra_contig = extra_batched->contiguous();
    extra_columns = extra_contig.size(1);
    for (int64_t r = 0; r < num_reqs; ++r) {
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
  const int64_t rows_per_req =
      window + queries + (has_compressed ? queries * extra_columns : 0);
  const int64_t total_rows = num_reqs * rows_per_req;
  CHECK_LE(total_rows, std::numeric_limits<int32_t>::max());
  const int64_t stride = window + extra_columns;
  const int64_t padded_stride = ((stride + 63) / 64) * 64;
  torch::Tensor rows =
      torch::empty({total_rows, cache.size(2)}, cache.options());
  torch::Tensor picks = torch::empty({cur.size(0), padded_stride},
                                     pages.options().dtype(torch::kInt32));
  torch::Tensor slots = torch::empty({cur.size(0)}, pages.options().dtype(torch::kInt64));
  const bool do_fuse_scatter =
      fuse_scatter && (pages.size(1) * cache.size(1)) >= (window + queries);
  if (did_fuse_scatter != nullptr) *did_fuse_scatter = do_fuse_scatter;
  const dim3 grid(static_cast<uint32_t>(rows_per_req),
                  static_cast<uint32_t>(num_reqs),
                  1);
  auto dispatch_tp = [&](auto has_comp_tag, auto extra_tag, auto table_tag, auto pos_tag) {
    using ExtraT = decltype(extra_tag);
    using TableT = decltype(table_tag);
    using PosT = decltype(pos_tag);
    constexpr bool kHC = decltype(has_comp_tag)::value;
    swa_verify_read_batched_kernel<kHC, ExtraT, TableT, PosT>
        <<<grid, 128, 0, current_musa_stream(cache.device())>>>(
            cache.data_ptr<c10::BFloat16>(),
            cur.data_ptr<c10::BFloat16>(),
            pages.data_ptr<TableT>(),
            pos.data_ptr<PosT>(),
            views,
            kHC ? extra_contig.data_ptr<ExtraT>() : nullptr,
            rows.data_ptr<c10::BFloat16>(),
            picks.data_ptr<int32_t>(),
            slots.data_ptr<int64_t>(),
            cache.size(0),
            cache.size(1),
            pages.size(1),
            cache.size(2),
            window,
            kHC ? extra_columns : 0,
            queries,
            rows_per_req,
            padded_stride,
            comp_ratio,
            do_fuse_scatter ? 1 : 0,
            w10e_tree_2l_active_for_batch(num_reqs, queries));  // W8O_SWA_BATCHED_CALLS
  };
  auto dispatch_table_pos = [&](auto has_comp_tag, auto extra_tag) {
    if (pages.scalar_type() == torch::kInt32) {
      if (pos.scalar_type() == torch::kInt32) {
        dispatch_tp(has_comp_tag, extra_tag, int32_t{}, int32_t{});
      } else {
        dispatch_tp(has_comp_tag, extra_tag, int32_t{}, int64_t{});
      }
    } else {
      if (pos.scalar_type() == torch::kInt32) {
        dispatch_tp(has_comp_tag, extra_tag, int64_t{}, int32_t{});
      } else {
        dispatch_tp(has_comp_tag, extra_tag, int64_t{}, int64_t{});
      }
    }
  };
  if (has_compressed) {
    if (extra_contig.scalar_type() == torch::kInt32) {
      dispatch_table_pos(std::true_type{}, int32_t{});
    } else {
      dispatch_table_pos(std::true_type{}, int64_t{});
    }
  } else {
    dispatch_table_pos(std::false_type{}, int32_t{});
  }
  check_musa_kernel_launch("V4.1 batched verify fused SWA read and picks");
  return {rows, picks, slots};
}


// W8O_SWA_PAGED_WRAPPER
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_swa_verify_read_batched_paged(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& table,
    const torch::Tensor& positions,
    int64_t window,
    const torch::Tensor& key_cache,
    const std::vector<torch::Tensor>& key_tables,
    int64_t comp_committed,
    const torch::Tensor& extra_batched,
    int64_t comp_ratio,
    bool fuse_scatter,
    bool* did_fuse_scatter) {
  CHECK(cache.defined() && current_kv.defined() && table.defined() &&
        positions.defined() && key_cache.defined() && extra_batched.defined());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(key_cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(key_cache.dim(), 3);
  CHECK_EQ(key_cache.size(2), cache.size(2));
  const int64_t num_reqs = table.size(0);
  CHECK_GT(num_reqs, 0);
  CHECK_LE(num_reqs, kMaxBatchedDecodeReqs);
  CHECK_EQ(static_cast<int64_t>(key_tables.size()), num_reqs);
  const int64_t queries = current_kv.size(0) / num_reqs;
  CHECK_GT(queries, 0);
  CHECK_LE(queries, 16);
  torch::DeviceGuard guard(cache.device());
  const torch::Tensor cur = current_kv.contiguous();
  const torch::Tensor pages = table.contiguous();
  const torch::Tensor pos = positions.contiguous();
  const torch::Tensor extra_c = extra_batched.contiguous();
  const int64_t extra_columns = extra_c.size(1);
  const auto kt_dtype = key_tables[0].scalar_type();
  CHECK(kt_dtype == torch::kInt32 || kt_dtype == torch::kInt64);
  std::vector<torch::Tensor> kt_keep;
  kt_keep.reserve(num_reqs);
  for (int64_t r = 0; r < num_reqs; ++r) {
    CHECK_EQ(key_tables[r].scalar_type(), kt_dtype);
    kt_keep.push_back(key_tables[r].contiguous());
  }
  const int64_t rows_per_req = window + queries + queries * extra_columns;
  const int64_t total_rows = num_reqs * rows_per_req;
  const int64_t stride = window + extra_columns;
  const int64_t padded_stride = ((stride + 63) / 64) * 64;
  torch::Tensor rows =
      torch::empty({total_rows, cache.size(2)}, cache.options());
  torch::Tensor picks =
      torch::empty({cur.size(0), padded_stride}, pages.options().dtype(torch::kInt32));
  torch::Tensor slots =
      torch::empty({cur.size(0)}, pages.options().dtype(torch::kInt64));
  const dim3 grid(static_cast<uint32_t>(rows_per_req),
                  static_cast<uint32_t>(num_reqs),
                  1);
  const bool do_fuse_scatter =
      fuse_scatter && (pages.size(1) * cache.size(1)) >= (window + queries);
  if (did_fuse_scatter != nullptr) *did_fuse_scatter = do_fuse_scatter;
  auto launch = [&](auto extra_tag, auto table_tag, auto kt_tag, auto pos_tag) {
    using ExtraT = decltype(extra_tag);
    using TableT = decltype(table_tag);
    using KeyTableT = decltype(kt_tag);
    using PosT = decltype(pos_tag);
    BatchedPagedKeyTables<KeyTableT> kts{};
    for (int64_t r = 0; r < num_reqs; ++r) {
      kts.ptrs[r] = kt_keep[r].data_ptr<KeyTableT>();
      kts.cols[r] = kt_keep[r].numel();
    }
    static const bool w6j_dedup = []() {
      const char* e = std::getenv("XLLM_DSV41_W6J_SWA_READ_DEDUP");
      return e == nullptr || !(e[0] == '0' && e[1] == '\0');
    }();
    const auto stream = current_musa_stream(cache.device());
    // W9R2_BITMAP_DEDUP_Q8_Q10: 8KB bitmap dedup handles max_extra up to 8192 (Q=8: 4096, Q=10: 5120) O(1)!
    static const bool w9q_bitmap_dedup = []() {
      const char* e = std::getenv("XLLM_DSV41_W9Q_BITMAP_DEDUP");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    static const bool w9q_persist_copy = []() {
      const char* e = std::getenv("XLLM_DSV41_W9Q_PERSIST_COPY");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    const bool can_w9q_bitmap = w9q_bitmap_dedup && comp_committed > 0 && comp_committed <= 65536;
    if (w6j_dedup && (queries * extra_columns) > 0 &&
        ((queries * extra_columns) <= 3072 || (can_w9q_bitmap && (queries * extra_columns) <= 8192))) {
      const int64_t max_extra = queries * extra_columns;
      torch::Tensor uniq_keys =
          torch::empty({num_reqs, max_extra}, pages.options().dtype(torch::kInt32));
      torch::Tensor num_uniq =
          torch::empty({num_reqs}, pages.options().dtype(torch::kInt32));
      if (can_w9q_bitmap) {
        w9q_swa_verify_dedup_bitmap_kernel<ExtraT, TableT, PosT>
            <<<static_cast<uint32_t>(num_reqs), 256, 0, stream>>>(
                pages.data_ptr<TableT>(),
                pos.data_ptr<PosT>(),
                extra_c.data_ptr<ExtraT>(),
                uniq_keys.data_ptr<int32_t>(),
                num_uniq.data_ptr<int32_t>(),
                picks.data_ptr<int32_t>(),
                slots.data_ptr<int64_t>(),
                cache.size(0),
                cache.size(1),
                pages.size(1),
                comp_committed,
                window,
                extra_columns,
                queries,
                rows_per_req,
                padded_stride,
                comp_ratio,
                w10e_tree_2l_active_for_batch(num_reqs, queries));
      } else {
        w6j_swa_verify_dedup_picks_kernel<ExtraT, TableT, PosT>
            <<<static_cast<uint32_t>(num_reqs), 256, 0, stream>>>(
                pages.data_ptr<TableT>(),
                pos.data_ptr<PosT>(),
                extra_c.data_ptr<ExtraT>(),
                uniq_keys.data_ptr<int32_t>(),
                num_uniq.data_ptr<int32_t>(),
                picks.data_ptr<int32_t>(),
                slots.data_ptr<int64_t>(),
                cache.size(0),
                cache.size(1),
                pages.size(1),
                comp_committed,
                window,
                extra_columns,
                queries,
                rows_per_req,
                padded_stride,
                comp_ratio,
                w10e_tree_2l_active_for_batch(num_reqs, queries));  // W8O_SWA_DEDUP_CALL
      }
      const int64_t raw_gx = (rows_per_req + 3) / 4;
      const int64_t swa_mps = static_cast<int64_t>(get_musa_mp_count(cache.device().index()));
      const int64_t cap_gx = std::max<int64_t>(8, (4 * swa_mps) / std::max<int64_t>(1, num_reqs));
      const uint32_t gx = static_cast<uint32_t>(w9q_persist_copy ? std::min<int64_t>(raw_gx, cap_gx) : raw_gx);
      const dim3 copy_grid(gx, static_cast<uint32_t>(num_reqs), 1);
      w6j_swa_verify_copy_dedup_kernel<TableT, KeyTableT, PosT>
          <<<copy_grid, 128, 0, stream>>>(
              cache.data_ptr<c10::BFloat16>(),
              cur.data_ptr<c10::BFloat16>(),
              pages.data_ptr<TableT>(),
              pos.data_ptr<PosT>(),
              key_cache.data_ptr<c10::BFloat16>(),
              kts,
              uniq_keys.data_ptr<int32_t>(),
              num_uniq.data_ptr<int32_t>(),
              rows.data_ptr<c10::BFloat16>(),
              do_fuse_scatter ? slots.data_ptr<int64_t>() : nullptr,
              cache.size(0),
              cache.size(1),
              pages.size(1),
              key_cache.size(0),
              key_cache.size(1),
              cache.size(2),
              window,
              max_extra,
              queries,
              rows_per_req);
    } else {
      swa_verify_read_batched_paged_kernel<ExtraT, TableT, KeyTableT, PosT>
          <<<grid, 128, 0, stream>>>(
              cache.data_ptr<c10::BFloat16>(),
              cur.data_ptr<c10::BFloat16>(),
              pages.data_ptr<TableT>(),
              pos.data_ptr<PosT>(),
              key_cache.data_ptr<c10::BFloat16>(),
              kts,
              extra_c.data_ptr<ExtraT>(),
              rows.data_ptr<c10::BFloat16>(),
              picks.data_ptr<int32_t>(),
              slots.data_ptr<int64_t>(),
              cache.size(0),
              cache.size(1),
              pages.size(1),
              key_cache.size(0),
              key_cache.size(1),
              comp_committed,
              cache.size(2),
              window,
              extra_columns,
              queries,
              rows_per_req,
              padded_stride,
              comp_ratio,
              do_fuse_scatter ? 1 : 0,
              w10e_tree_2l_active_for_batch(num_reqs, queries));  // W8O_SWA_PAGED_CALL
    }
  };
  auto disp_pos = [&](auto e_tag, auto t_tag, auto k_tag) {
    if (pos.scalar_type() == torch::kInt32) {
      launch(e_tag, t_tag, k_tag, int32_t{});
    } else {
      launch(e_tag, t_tag, k_tag, int64_t{});
    }
  };
  auto disp_kt = [&](auto e_tag, auto t_tag) {
    if (kt_dtype == torch::kInt32) {
      disp_pos(e_tag, t_tag, int32_t{});
    } else {
      disp_pos(e_tag, t_tag, int64_t{});
    }
  };
  auto disp_tab = [&](auto e_tag) {
    if (pages.scalar_type() == torch::kInt32) {
      disp_kt(e_tag, int32_t{});
    } else {
      disp_kt(e_tag, int64_t{});
    }
  };
  if (extra_c.scalar_type() == torch::kInt32) {
    disp_tab(int32_t{});
  } else {
    disp_tab(int64_t{});
  }
  check_musa_kernel_launch("V4.1 causal verify batched paged SWA read");
  return {rows, picks, slots};
}

bool deepseek_v41_swa_verify_update_swa_only_batched(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& table,
    const torch::Tensor& positions,
    int64_t window,
    int64_t rows_per_req,
    torch::Tensor& rows_inout,
    const torch::Tensor& scatter_slots) {
  const int64_t num_reqs = table.size(0);
  const int64_t queries = current_kv.size(0) / num_reqs;
  torch::DeviceGuard guard(cache.device());
  const torch::Tensor cur = current_kv.contiguous();
  const torch::Tensor pages = table.contiguous();
  const torch::Tensor pos = positions.contiguous();
  const int64_t block_size = cache.size(1);
  // Disjointness check: ring capacity >= window + queries guarantees [pos-window, pos-1]
  // and [pos, pos+queries-1] map to completely disjoint physical slots in cache!
  const bool do_fuse_scatter =
      scatter_slots.defined() &&
      scatter_slots.device() == cache.device() &&
      scatter_slots.scalar_type() == torch::kInt64 &&
      scatter_slots.numel() == num_reqs * queries &&
      (pages.size(1) * block_size) >= (window + queries);
  const torch::Tensor slots_c =
      do_fuse_scatter ? scatter_slots.contiguous() : torch::Tensor{};
  const int64_t* slots_ptr = do_fuse_scatter ? slots_c.data_ptr<int64_t>() : nullptr;
  const dim3 grid(static_cast<uint32_t>((window + queries + 3) / 4),
                  static_cast<uint32_t>(num_reqs),
                  1);
  auto launch = [&](auto table_tag, auto pos_tag) {
    using TableT = decltype(table_tag);
    using PosT = decltype(pos_tag);
    swa_verify_update_swa_only_batched_kernel<TableT, PosT>
        <<<grid, 128, 0, current_musa_stream(cache.device())>>>(
            cache.data_ptr<c10::BFloat16>(),
            cur.data_ptr<c10::BFloat16>(),
            pages.data_ptr<TableT>(),
            pos.data_ptr<PosT>(),
            rows_inout.data_ptr<c10::BFloat16>(),
            slots_ptr,
            cache.size(0),
            block_size,
            pages.size(1),
            cache.size(2),
            window,
            queries,
            rows_per_req);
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
  check_musa_kernel_launch("V4.1 batched verify SWA-only update");
  return do_fuse_scatter;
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
  CHECK_LE(queries, 16);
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
  const dim3 grid(static_cast<uint32_t>(rows_per_req),
                  static_cast<uint32_t>(num_reqs),
                  1);
  static const int32_t w9_draft_mask_mode_b = []() {
    const char* e = std::getenv("XLLM_DSV41_W9_DRAFT_MASK_MODE");
    return (e && e[0]) ? std::atoi(e) : 0;
  }();
  // W9E_DRAFT_MASK_LAUNCH_B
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
      padded_stride,
      w9_draft_mask_mode_b);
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
  CHECK_LE(positions.numel(), 65536);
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
constexpr int32_t kW9pMaxLateReqs = 32;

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
  if (local_row >= window + tl) return;

  const int64_t prev = meta.prev[r];
  const int64_t rb = meta.row_base[r];
  const int64_t ts = meta.t_start[r];
  c10::BFloat16* dst = out_rows + (rb + local_row) * channels;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if (local_row < window) {
    const int64_t pos = prev - window + local_row;
    if (pos < 0) {
      if ((channels & 7) == 0) {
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
      int64_t page = static_cast<int64_t>(swa_table[static_cast<int64_t>(r) * table_cols + page_col]);
      if (page < 0) page = 0;
      int64_t src_row = page * block_size + in_blk;
      if (src_row >= cache_rows) src_row = cache_rows - 1;
      const c10::BFloat16* src = cache + src_row * channels;
      if ((channels & 7) == 0) {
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
    if ((channels & 7) == 0) {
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
        p_row[j] = (desired >= w_floor)
                       ? static_cast<int32_t>(rb + q + 1 + j)
                       : -1;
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
  if (q >= meta.t_len[r]) return;
  const int64_t pos = meta.prev[r] + q;
  if (pos < 0) return;
  const int64_t page_idx = pos / block_size;
  const int64_t page_col = page_idx % table_cols;
  const int64_t in_blk = pos - page_idx * block_size;
  const int64_t page = static_cast<int64_t>(
      swa_table[static_cast<int64_t>(r) * table_cols + page_col]);
  if (page < 0) return;
  const int64_t dst_row = page * block_size + in_blk;
  if (dst_row < 0 || dst_row >= cache_rows) return;
  const c10::BFloat16* src = current_kv + (meta.t_start[r] + q) * channels;
  c10::BFloat16* dst = cache + dst_row * channels;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if ((channels & 7) == 0) {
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
  W9pPackedLateMeta meta{};
  int64_t total_rows = 0;
  int64_t max_rows_per_req = 0;
  for (int64_t r = 0; r < num_reqs; ++r) {
    meta.t_start[r] = t_starts[r];
    meta.t_len[r] = t_lens[r];
    meta.prev[r] = kv_lens[r] - t_lens[r];
    meta.w_floor[r] = w_floors[r];
    meta.row_base[r] = total_rows;
    const int64_t rr = window + t_lens[r];
    total_rows += rr;
    if (rr > max_rows_per_req) max_rows_per_req = rr;
  }
  torch::DeviceGuard guard(cache.device());
  const torch::Tensor cur = current_kv.contiguous();
  const torch::Tensor tbl = swa_table.contiguous();
  const int64_t channels = cache.size(2);
  const int64_t block_size = cache.size(1);
  const int64_t cache_rows = cache.size(0) * block_size;
  const int64_t table_cols = tbl.size(1);
  const int64_t padded_stride = ((window + 63) / 64) * 64;
  torch::Tensor out_rows = torch::empty({total_rows, channels}, cache.options());
  torch::Tensor out_picks = torch::empty(
      {cur.size(0), padded_stride}, tbl.options().dtype(torch::kInt32));
  const dim3 grid(static_cast<uint32_t>(max_rows_per_req),
                  static_cast<uint32_t>(num_reqs),
                  1u);
  auto stream = current_musa_stream(cache.device());
  if (tbl.scalar_type() == torch::kInt32) {
    w9p_swa_packed_late_read_kernel<int32_t><<<grid, 128, 0, stream>>>(
        cache.data_ptr<c10::BFloat16>(), cur.data_ptr<c10::BFloat16>(),
        tbl.data_ptr<int32_t>(), out_rows.data_ptr<c10::BFloat16>(),
        out_picks.data_ptr<int32_t>(), meta, window, padded_stride,
        block_size, table_cols, cache_rows, channels);
  } else {
    w9p_swa_packed_late_read_kernel<int64_t><<<grid, 128, 0, stream>>>(
        cache.data_ptr<c10::BFloat16>(), cur.data_ptr<c10::BFloat16>(),
        tbl.data_ptr<int64_t>(), out_rows.data_ptr<c10::BFloat16>(),
        out_picks.data_ptr<int32_t>(), meta, window, padded_stride,
        block_size, table_cols, cache_rows, channels);
  }
  check_musa_kernel_launch("V4.1 W9P batched packed late SWA read");
  return {out_rows, out_picks};
}

void deepseek_v41_swa_packed_late_commit(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& swa_table,
    const std::vector<int64_t>& t_starts,
    const std::vector<int64_t>& t_lens,
    const std::vector<int64_t>& kv_lens) {
  const int64_t num_reqs = static_cast<int64_t>(t_lens.size());
  CHECK_GT(num_reqs, 0);
  CHECK_LE(num_reqs, kW9pMaxLateReqs);
  W9pPackedLateMeta meta{};
  int64_t max_tl = 0;
  for (int64_t r = 0; r < num_reqs; ++r) {
    meta.t_start[r] = t_starts[r];
    meta.t_len[r] = t_lens[r];
    meta.prev[r] = kv_lens[r] - t_lens[r];
    if (t_lens[r] > max_tl) max_tl = t_lens[r];
  }
  torch::DeviceGuard guard(cache.device());
  const torch::Tensor cur = current_kv.contiguous();
  const torch::Tensor tbl = swa_table.contiguous();
  const int64_t channels = cache.size(2);
  const int64_t block_size = cache.size(1);
  const int64_t cache_rows = cache.size(0) * block_size;
  const int64_t table_cols = tbl.size(1);
  const dim3 grid(static_cast<uint32_t>(max_tl),
                  static_cast<uint32_t>(num_reqs),
                  1u);
  auto stream = current_musa_stream(cache.device());
  if (tbl.scalar_type() == torch::kInt32) {
    w9p_swa_packed_late_commit_kernel<int32_t><<<grid, 64, 0, stream>>>(
        cache.data_ptr<c10::BFloat16>(), cur.data_ptr<c10::BFloat16>(),
        tbl.data_ptr<int32_t>(), meta, block_size, table_cols, cache_rows, channels);
  } else {
    w9p_swa_packed_late_commit_kernel<int64_t><<<grid, 64, 0, stream>>>(
        cache.data_ptr<c10::BFloat16>(), cur.data_ptr<c10::BFloat16>(),
        tbl.data_ptr<int64_t>(), meta, block_size, table_cols, cache_rows, channels);
  }
  check_musa_kernel_launch("V4.1 W9P batched packed late SWA commit");
}

}  // namespace xllm::kernel::musa
