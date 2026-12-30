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

#include <c10/cuda/CUDAStream.h>
#include <glog/logging.h>
#include <musa_runtime_api.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>
#include <type_traits>

#include "core/kernels/musa/deepseek_v41/ops_api.h"
#include "core/kernels/musa/musa_kernel_utils.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "core/kernels/scalar_type_dispatch.h"
#include "core/util/env_var.h"

namespace xllm::kernel::musa {

namespace {

constexpr int32_t kHcPreCombineBlockSize = 256;
constexpr int32_t kHcPost2DBlockSize = 256;
constexpr int32_t kHcPost2DHiddenTile = 512;
constexpr int32_t kHcMetadataBlockSize = 32;
constexpr int32_t kHcMaxMult = 16;
constexpr int32_t kScatterCacheBlockSize = 256;

musaStream_t current_dsv4_cache_stream() {
  // Graph capture is entered through torch_musa's MUSA stream guard. Prefer the
  // native MUSA stream during capture; retain the CUDA-mapped stream for eager
  // execution so cache kernels stay ordered with surrounding attention/RoPE/HC
  // kernels.
  if (is_stream_capturing()) {
    return c10::musa::getCurrentMUSAStream().stream();
  }
  return c10::cuda::getCurrentCUDAStream();
}

template <typename PosT>
__global__ void dsv4_tree_2b_greedy_verify_kernel(
    const int64_t* __restrict__ draft,
    const int64_t* __restrict__ target,
    const PosT* __restrict__ positions,
    int64_t* __restrict__ output,
    int64_t* __restrict__ branch_b_win,
    uint8_t* __restrict__ embeddings,
    int64_t emb_row_bytes,
    int64_t* __restrict__ target_rows,
    int32_t K,
    int32_t Q) {
  __shared__ int32_t s_bwin;
  __shared__ int32_t s_is_tree3b;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t b_slot = Q - 2;
  const int32_t b_draft = K - 2;
  if (tid == 0) {
    const int64_t* d = draft + row * K;
    const int64_t* t = target + row * Q;
    int64_t* o = output + row * Q;
    const int64_t p0 = static_cast<int64_t>(positions[row * Q]);
    const int64_t pb = static_cast<int64_t>(positions[row * Q + b_slot]);
    const bool is_tree3b = (Q == 10 && pb == p0 + 2);
    const int32_t branch_depth =
        is_tree3b ? 2
                  : ((Q == 6 || Q == 8)
                         ? ((pb == p0 + 1) ? 0 : ((pb == p0 + 2) ? 1 : -1))
                         : -1);
    int32_t bwin = 0;
    if (branch_depth == 2) {
      const int64_t t0 = t[0];
      if (t0 != d[0]) {
        if (t0 == d[5]) {
          o[0] = t0;
          o[1] = t[6];
          if (t[6] == d[6]) {
            o[2] = t[7];
            bwin = 3;
          } else {
            o[2] = int64_t{-1};
            bwin = 2;
          }
          for (int32_t i = 3; i < Q; ++i) {
            o[i] = int64_t{-1};
          }
        } else {
          o[0] = t0;
          for (int32_t i = 1; i < Q; ++i) {
            o[i] = int64_t{-1};
          }
        }
      } else if (t[1] == d[1]) {
        int32_t first_rej = 5;
        for (int32_t i = 2; i < 5; ++i) {
          if (d[i] != t[i]) {
            first_rej = i;
            break;
          }
        }
        for (int32_t i = 0; i < Q; ++i) {
          o[i] = (i <= first_rej) ? t[i] : int64_t{-1};
        }
      } else if (t[1] == d[7]) {
        o[0] = t0;
        o[1] = t[1];
        o[2] = t[8];
        if (t[8] == d[8]) {
          o[3] = t[9];
          bwin = 14;
        } else {
          o[3] = int64_t{-1};
          bwin = 13;
        }
        for (int32_t i = 4; i < Q; ++i) {
          o[i] = int64_t{-1};
        }
      } else {
        o[0] = t0;
        o[1] = t[1];
        for (int32_t i = 2; i < Q; ++i) {
          o[i] = int64_t{-1};
        }
      }
    } else if (branch_depth < 0) {
      int32_t first_rej = K;
      for (int32_t i = 0; i < K; ++i) {
        if (d[i] != t[i]) {
          first_rej = i;
          break;
        }
      }
      for (int32_t i = 0; i < Q; ++i) {
        o[i] = (i <= first_rej) ? t[i] : int64_t{-1};
      }
    } else if (branch_depth == 0) {
      const int64_t t0 = t[0];
      if (t0 == d[0]) {
        int32_t first_rej = b_draft;
        for (int32_t i = 1; i < b_draft; ++i) {
          if (d[i] != t[i]) {
            first_rej = i;
            break;
          }
        }
        for (int32_t i = 0; i < Q; ++i) {
          o[i] = (i <= first_rej) ? t[i] : int64_t{-1};
        }
      } else if (t0 == d[b_draft]) {
        o[0] = t0;
        o[1] = t[b_slot];
        if (t[b_slot] == d[b_draft + 1]) {
          o[2] = t[b_slot + 1];
          bwin = 3;
        } else {
          o[2] = int64_t{-1};
          bwin = 2;
        }
        for (int32_t i = 3; i < Q; ++i) {
          o[i] = int64_t{-1};
        }
      } else {
        o[0] = t0;
        for (int32_t i = 1; i < Q; ++i) {
          o[i] = int64_t{-1};
        }
      }
    } else {
      const int64_t t0 = t[0];
      if (t0 != d[0]) {
        o[0] = t0;
        for (int32_t i = 1; i < Q; ++i) {
          o[i] = int64_t{-1};
        }
      } else if (t[1] == d[1]) {
        int32_t first_rej = b_draft;
        for (int32_t i = 2; i < b_draft; ++i) {
          if (d[i] != t[i]) {
            first_rej = i;
            break;
          }
        }
        for (int32_t i = 0; i < Q; ++i) {
          o[i] = (i <= first_rej) ? t[i] : int64_t{-1};
        }
      } else if (t[1] == d[b_draft]) {
        o[0] = t0;
        o[1] = t[1];
        o[2] = t[b_slot];
        if (t[b_slot] == d[b_draft + 1]) {
          o[3] = t[b_slot + 1];
          bwin = 14;
        } else {
          o[3] = int64_t{-1};
          bwin = 13;
        }
        for (int32_t i = 4; i < Q; ++i) {
          o[i] = int64_t{-1};
        }
      } else {
        o[0] = t0;
        o[1] = t[1];
        for (int32_t i = 2; i < Q; ++i) {
          o[i] = int64_t{-1};
        }
      }
    }
    branch_b_win[row] = static_cast<int64_t>(bwin);
    s_bwin = bwin;
    s_is_tree3b = is_tree3b ? 1 : 0;
  }
  __syncthreads();
  const int32_t bwin = s_bwin;
  const bool first_branch = bwin < 10;
  const int32_t src_branch = (s_is_tree3b != 0 && first_branch) ? 6 : b_slot;
  const int32_t dst_branch = first_branch ? 1 : 2;
  const int32_t branch_rows = bwin >= 2 ? (bwin == 3 || bwin == 14 ? 2 : 1) : 0;
  if (target_rows != nullptr && tid < Q) {
    const int32_t offset = tid - dst_branch;
    const int32_t source =
        offset >= 0 && offset < branch_rows ? src_branch + offset : tid;
    target_rows[row * Q + tid] = row * Q + source;
  }
  if (branch_rows > 0 && embeddings != nullptr && emb_row_bytes > 0) {
    uint8_t* base = embeddings + row * Q * emb_row_bytes;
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
    for (int32_t offset = 0; offset < branch_rows; ++offset) {
      copy_row(src_branch + offset, dst_branch + offset);
    }
  }
}

template <typename IndexT, typename VecT>
__global__ void __launch_bounds__(kScatterCacheBlockSize, 1)
    dsv4_scatter_cache_kernel(const char* __restrict__ values,
                              char* __restrict__ cache,
                              const IndexT* __restrict__ slot_ids,
                              int64_t update_rows,
                              int64_t cache_rows,
                              int64_t row_bytes) {
  const int64_t row = blockIdx.x;
  if (row >= update_rows) {
    return;
  }

  const int64_t slot = static_cast<int64_t>(slot_ids[row]);
  if (slot < 0 || slot >= cache_rows) {
    return;
  }

  const int64_t vec_count = row_bytes / static_cast<int64_t>(sizeof(VecT));
  const VecT* src = reinterpret_cast<const VecT*>(values + row * row_bytes);
  VecT* dst = reinterpret_cast<VecT*>(cache + slot * row_bytes);
  for (int64_t idx = threadIdx.x; idx < vec_count; idx += blockDim.x) {
    dst[idx] = src[idx];
  }
}

template <typename IndexT>
__global__ void __launch_bounds__(kScatterCacheBlockSize, 1)
    dsv41_scatter_small_cache_kernel(const uint16_t* __restrict__ values,
                                     uint16_t* __restrict__ cache,
                                     const IndexT* __restrict__ slots,
                                     int64_t rows,
                                     int64_t cache_rows,
                                     int64_t width) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t slot = static_cast<int64_t>(slots[row]);
  if (slot < 0 || slot >= cache_rows) {
    return;
  }
  // Resolve duplicate destinations on-device with stable last-write-wins.
  for (int64_t later = row + 1; later < rows; ++later) {
    if (static_cast<int64_t>(slots[later]) == slot) {
      return;
    }
  }
  for (int64_t column = threadIdx.x; column < width; column += blockDim.x) {
    cache[slot * width + column] = values[row * width + column];
  }
}

// Resolve at most 512 destinations entirely on-device. One CTA owns an
// input row; parallel duplicate detection preserves stable last-write-wins.
template <typename IndexT>
__global__ void __launch_bounds__(kScatterCacheBlockSize, 1)
    dsv41_scatter_prefill_cache_kernel(const uint16_t* __restrict__ values,
                                       uint16_t* __restrict__ cache,
                                       const IndexT* __restrict__ slots,
                                       int64_t rows,
                                       int64_t cache_rows,
                                       int64_t width) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t slot = static_cast<int64_t>(slots[row]);
  if (slot < 0 || slot >= cache_rows) {
    return;
  }
  __shared__ int32_t has_later;
  if (threadIdx.x == 0) {
    has_later = 0;
  }
  __syncthreads();
  for (int64_t later = row + 1 + threadIdx.x; later < rows;
       later += blockDim.x) {
    if (static_cast<int64_t>(slots[later]) == slot) {
      atomicExch(&has_later, 1);
    }
  }
  __syncthreads();
  if (has_later != 0) {
    return;
  }
  for (int64_t column = threadIdx.x; column < width; column += blockDim.x) {
    cache[slot * width + column] = values[row * width + column];
  }
}

template <typename IndexT>
void launch_dsv41_scatter_prefill_cache(const torch::Tensor& cache,
                                        const torch::Tensor& slots,
                                        const torch::Tensor& values) {
  const int64_t width = cache.size(-1);
  dsv41_scatter_prefill_cache_kernel<IndexT>
      <<<static_cast<uint32_t>(slots.numel()),
         kScatterCacheBlockSize,
         0,
         c10::musa::getCurrentMUSAStream().stream()>>>(
          reinterpret_cast<const uint16_t*>(values.data_ptr()),
          reinterpret_cast<uint16_t*>(cache.data_ptr()),
          slots.data_ptr<IndexT>(),
          slots.numel(),
          cache.numel() / width,
          width);
}

// Claim each physical slot before copying any payload. The greatest row
// preserves latest-wins semantics even when the table reuses physical blocks.
template <typename IndexT, bool Claim>
__global__ void dsv41_scatter_wide_prefill_cache_kernel(
    const IndexT* __restrict__ table,
    const uint16_t* __restrict__ values,
    uint16_t* __restrict__ cache,
    int32_t* __restrict__ owners,
    int64_t start_position,
    int32_t rows,
    int64_t table_blocks,
    int64_t cache_blocks,
    int64_t block_rows,
    int64_t width) {
  const int32_t row = static_cast<int32_t>(
      Claim ? blockIdx.x * blockDim.x + threadIdx.x : blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int64_t position = start_position + row;
  const int64_t block = table[(position / block_rows) % table_blocks];
  if (block < 0 || block >= cache_blocks) {
    return;
  }
  const int64_t slot = block * block_rows + position % block_rows;
  if constexpr (Claim) {
    atomicMax(owners + slot, row + 1);
  } else if (owners[slot] == row + 1) {
    for (int64_t column = threadIdx.x; column < width; column += blockDim.x) {
      cache[slot * width + column] = values[row * width + column];
    }
  }
}

template <typename IndexT>
__global__ void dsv41_scatter_wide_prefill_cache_direct_kernel(
    const IndexT* __restrict__ table,
    const uint16_t* __restrict__ values,
    uint16_t* __restrict__ cache,
    int64_t start_position,
    int32_t rows,
    int64_t table_blocks,
    int64_t cache_blocks,
    int64_t block_rows,
    int64_t width) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int64_t position = start_position + row;
  const int64_t block =
      static_cast<int64_t>(table[(position / block_rows) % table_blocks]);
  if (block < 0 || block >= cache_blocks) {
    return;
  }
  // Preserve latest-wins semantics if the ring table aliases physical blocks.
  for (int64_t r2 = static_cast<int64_t>(row) + block_rows; r2 < rows;
       r2 += block_rows) {
    const int64_t p2 = start_position + r2;
    const int64_t b2 =
        static_cast<int64_t>(table[(p2 / block_rows) % table_blocks]);
    if (b2 == block) {
      return;
    }
  }
  const int64_t slot = block * block_rows + position % block_rows;
  const uint16_t* src = values + static_cast<int64_t>(row) * width;
  uint16_t* dst = cache + slot * width;
  const uintptr_t ptr_or =
      reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
  if ((width & 7) == 0 && (ptr_or & 15u) == 0u) {
    const int64_t vec_width = width >> 3;
    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    uint4* dst_v = reinterpret_cast<uint4*>(dst);
    for (int64_t col = threadIdx.x; col < vec_width; col += blockDim.x) {
      dst_v[col] = src_v[col];
    }
  } else {
    for (int64_t column = threadIdx.x; column < width; column += blockDim.x) {
      dst[column] = src[column];
    }
  }
}

template <typename IndexT>
void launch_dsv41_scatter_wide_prefill_cache(const torch::Tensor& cache,
                                             const torch::Tensor& table,
                                             int64_t start_position,
                                             const torch::Tensor& values) {
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const int64_t table_blocks = table.size(1);
  const int64_t cache_blocks = cache.size(0);
  const int64_t block_rows = cache.size(1);
  const int64_t width = cache.size(2);
  const int64_t total_rows = values.size(0);
  // Modular ring addressing repeats every table_blocks * block_rows tokens;
  // earlier rows are strictly overwritten by rows exactly one period later.
  const int64_t period = table_blocks * block_rows;
  const int64_t row_offset =
      (period > 0 && total_rows > period) ? (total_rows - period) : 0;
  const int32_t eff_rows = static_cast<int32_t>(total_rows - row_offset);
  const int64_t eff_start = start_position + row_offset;
  const IndexT* blocks = table.data_ptr<IndexT>();
  const uint16_t* input =
      reinterpret_cast<const uint16_t*>(values.data_ptr()) +
      row_offset * width;
  uint16_t* output = reinterpret_cast<uint16_t*>(cache.data_ptr());
  if (table_blocks <= 32) {
    dsv41_scatter_wide_prefill_cache_direct_kernel<IndexT>
        <<<static_cast<uint32_t>(eff_rows),
           kScatterCacheBlockSize,
           0,
           stream>>>(blocks,
                     input,
                     output,
                     eff_start,
                     eff_rows,
                     table_blocks,
                     cache_blocks,
                     block_rows,
                     width);
    check_musa_kernel_launch("dsv41 wide prefill cache direct commit");
    return;
  }
  torch::Tensor owners = torch::zeros({cache_blocks * block_rows},
                                      table.options().dtype(torch::kInt32));
  constexpr int32_t kOwnerThreads = 128;
  int32_t* owner = owners.data_ptr<int32_t>();
  dsv41_scatter_wide_prefill_cache_kernel<IndexT, true>
      <<<(eff_rows + kOwnerThreads - 1) / kOwnerThreads,
         kOwnerThreads,
         0,
         stream>>>(blocks,
                   input,
                   output,
                   owner,
                   eff_start,
                   eff_rows,
                   table_blocks,
                   cache_blocks,
                   block_rows,
                   width);
  check_musa_kernel_launch("dsv41 wide prefill cache ownership");
  dsv41_scatter_wide_prefill_cache_kernel<IndexT, false>
      <<<eff_rows, kScatterCacheBlockSize, 0, stream>>>(blocks,
                                                        input,
                                                        output,
                                                        owner,
                                                        eff_start,
                                                        eff_rows,
                                                        table_blocks,
                                                        cache_blocks,
                                                        block_rows,
                                                        width);
  check_musa_kernel_launch("dsv41 wide prefill cache commit");
}

template <typename IndexT>
void launch_dsv41_scatter_small_cache(const torch::Tensor& cache,
                                      const torch::Tensor& slots,
                                      const torch::Tensor& values) {
  const int64_t width = cache.size(-1);
  dsv41_scatter_small_cache_kernel<IndexT>
      <<<static_cast<uint32_t>(slots.numel()),
         kScatterCacheBlockSize,
         0,
         c10::musa::getCurrentMUSAStream().stream()>>>(
          reinterpret_cast<const uint16_t*>(values.data_ptr()),
          reinterpret_cast<uint16_t*>(cache.data_ptr()),
          slots.data_ptr<IndexT>(),
          slots.numel(),
          cache.numel() / width,
          width);
}

template <typename ScalarT, typename IndexT>
__global__ void __launch_bounds__(kScatterCacheBlockSize, 1)
    dsv4_scatter_flashmla_cache_kernel(const ScalarT* __restrict__ values,
                                       ScalarT* __restrict__ cache,
                                       const IndexT* __restrict__ slot_ids,
                                       int64_t update_rows,
                                       int64_t cache_rows,
                                       int64_t value_width,
                                       int64_t cache_width,
                                       int64_t rope_head_dim) {
  const int64_t row = blockIdx.x;
  if (row >= update_rows) {
    return;
  }

  const int64_t slot = static_cast<int64_t>(slot_ids[row]);
  if (slot < 0 || slot >= cache_rows) {
    return;
  }

  const ScalarT* src = values + row * value_width;
  ScalarT* dst = cache + slot * cache_width;
  for (int64_t col = threadIdx.x; col < cache_width; col += blockDim.x) {
    const int64_t src_col =
        col < value_width ? col
                          : value_width - rope_head_dim + (col - value_width);
    dst[col] = src[src_col];
  }
}

template <typename IndexT>
void dispatch_dsv4_scatter_flashmla_cache(const torch::Tensor& value_2d,
                                          torch::Tensor& cache_2d,
                                          const torch::Tensor& slots,
                                          int64_t update_rows,
                                          int64_t cache_rows,
                                          int64_t value_width,
                                          int64_t cache_width,
                                          int64_t rope_head_dim) {
  const dim3 grid(update_rows);
  const dim3 block(kScatterCacheBlockSize);
  DISPATCH_FLOATING_TYPES(
      value_2d.scalar_type(), "dsv4_scatter_flashmla_cache", [&] {
        dsv4_scatter_flashmla_cache_kernel<scalar_t, IndexT>
            <<<grid, block, 0, current_dsv4_cache_stream()>>>(
                value_2d.data_ptr<scalar_t>(),
                cache_2d.data_ptr<scalar_t>(),
                slots.data_ptr<IndexT>(),
                update_rows,
                cache_rows,
                value_width,
                cache_width,
                rope_head_dim);
      });
  check_musa_kernel_launch("dsv4 scatter flashmla cache");
}

template <typename IndexT, typename VecT>
void launch_dsv4_scatter_cache_typed(const torch::Tensor& value_2d,
                                     torch::Tensor& cache_2d,
                                     const torch::Tensor& slots,
                                     int64_t update_rows,
                                     int64_t cache_rows,
                                     int64_t row_bytes) {
  const dim3 grid(update_rows);
  const dim3 block(kScatterCacheBlockSize);
  dsv4_scatter_cache_kernel<IndexT, VecT>
      <<<grid, block, 0, current_dsv4_cache_stream()>>>(
          reinterpret_cast<const char*>(value_2d.data_ptr()),
          reinterpret_cast<char*>(cache_2d.data_ptr()),
          slots.data_ptr<IndexT>(),
          update_rows,
          cache_rows,
          row_bytes);
}

template <typename IndexT>
void dispatch_dsv4_scatter_cache(const torch::Tensor& value_2d,
                                 torch::Tensor& cache_2d,
                                 const torch::Tensor& slots,
                                 int64_t update_rows,
                                 int64_t cache_rows,
                                 int64_t row_bytes) {
  const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(value_2d.data_ptr()) |
                           reinterpret_cast<uintptr_t>(cache_2d.data_ptr());
  if (row_bytes % 16 == 0 && (ptr_or & 0xF) == 0) {
    launch_dsv4_scatter_cache_typed<IndexT, uint4>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  } else if (row_bytes % 4 == 0 && (ptr_or & 0x3) == 0) {
    launch_dsv4_scatter_cache_typed<IndexT, uint32_t>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  } else if (row_bytes % 2 == 0 && (ptr_or & 0x1) == 0) {
    launch_dsv4_scatter_cache_typed<IndexT, uint16_t>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  } else {
    launch_dsv4_scatter_cache_typed<IndexT, uint8_t>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  }
  check_musa_kernel_launch("dsv4 scatter cache");
}

template <typename ScalarT>
__global__ void __launch_bounds__(kHcPreCombineBlockSize, 1)
    dsv4_hc_pre_combine_kernel(const ScalarT* __restrict__ x_hc,
                               const float* __restrict__ pre,
                               ScalarT* __restrict__ output,
                               int64_t num_tokens,
                               int64_t hc_mult,
                               int64_t hidden_size) {
  const int64_t token = blockIdx.x;
  const int64_t hidden = blockIdx.y * blockDim.x + threadIdx.x;
  if (token >= num_tokens || hidden >= hidden_size) {
    return;
  }

  float acc = 0.0f;
  const int64_t x_base = token * hc_mult * hidden_size + hidden;
  const int64_t pre_base = token * hc_mult;
  for (int64_t i = 0; i < hc_mult; ++i) {
    acc +=
        static_cast<float>(x_hc[x_base + i * hidden_size]) * pre[pre_base + i];
  }
  output[token * hidden_size + hidden] = static_cast<ScalarT>(acc);
}

// Vectorized pre-combine contraction for 2-byte scalars with hc_mult == 4.
// Preserves the ascending stream accumulation order of the scalar kernel.
template <typename ScalarT>
__global__ void __launch_bounds__(kHcPreCombineBlockSize, 1)
    dsv4_hc_pre_combine_v2_kernel(const ScalarT* __restrict__ x_hc,
                                  const float* __restrict__ pre,
                                  ScalarT* __restrict__ output,
                                  int64_t num_tokens,
                                  int64_t hc_mult,
                                  int64_t hidden_size) {
  const int64_t token = blockIdx.x;
  const int64_t hidden_base = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
  if (token >= num_tokens || hidden_base >= hidden_size) {
    return;
  }
  float pre_value[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    pre_value[i] = pre[token * 4 + i];
  }
  const int64_t x_base = token * hc_mult * hidden_size + hidden_base;
  uint4 x_vec[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    x_vec[i] = *reinterpret_cast<const uint4*>(x_hc + x_base + i * hidden_size);
  }
  uint4 out_vec;
  ScalarT* out_elems = reinterpret_cast<ScalarT*>(&out_vec);
#pragma unroll
  for (int32_t elem = 0; elem < 8; ++elem) {
    float acc = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      acc += static_cast<float>(
                 reinterpret_cast<const ScalarT*>(&x_vec[i])[elem]) *
             pre_value[i];
    }
    out_elems[elem] = static_cast<ScalarT>(acc);
  }
  *reinterpret_cast<uint4*>(output + token * hidden_size + hidden_base) =
      out_vec;
}

template <typename ScalarT>
__global__ void __launch_bounds__(kHcPreCombineBlockSize, 1)
    dsv4_hc_post_kernel(const ScalarT* __restrict__ x,
                        const ScalarT* __restrict__ residual,
                        const float* __restrict__ post,
                        const float* __restrict__ comb,
                        ScalarT* __restrict__ output,
                        int64_t hc_mult,
                        int64_t hidden_size) {
  const int64_t stream = blockIdx.x;
  const int64_t hidden = blockIdx.y * blockDim.x + threadIdx.x;
  if (hidden >= hidden_size) {
    return;
  }

  const int64_t token = stream / hc_mult;
  const int64_t output_stream = stream % hc_mult;
  const int64_t comb_base = token * hc_mult * hc_mult + output_stream;
  const int64_t residual_base = token * hc_mult * hidden_size + hidden;
  float value = 0.0f;
  for (int64_t input_stream = 0; input_stream < hc_mult; ++input_stream) {
    value += comb[comb_base + input_stream * hc_mult] *
             static_cast<float>(
                 residual[residual_base + input_stream * hidden_size]);
  }
  value += static_cast<float>(x[token * hidden_size + hidden]) *
           post[token * hc_mult + output_stream];
  output[stream * hidden_size + hidden] = static_cast<ScalarT>(value);
}

template <typename ScalarT>
__global__ void __launch_bounds__(kHcPost2DBlockSize, 1)
    dsv4_hc_post_2d_h4_kernel(const ScalarT* __restrict__ x,
                              const ScalarT* __restrict__ residual,
                              const float* __restrict__ post,
                              const float* __restrict__ comb,
                              ScalarT* __restrict__ output,
                              int64_t hidden_size) {
  __shared__ float shared_post[4];
  __shared__ float shared_comb[16];

  const int64_t token = blockIdx.x;
  if (threadIdx.x < 4) {
    shared_post[threadIdx.x] = post[token * 4 + threadIdx.x];
  }
  if (threadIdx.x < 16) {
    shared_comb[threadIdx.x] = comb[token * 16 + threadIdx.x];
  }
  __syncthreads();

  const int64_t hidden_begin = blockIdx.y * kHcPost2DHiddenTile;
  const int64_t token_residual_base = token * 4 * hidden_size;
  const int64_t token_output_base = token * 4 * hidden_size;
  for (int64_t hidden_offset = threadIdx.x; hidden_offset < kHcPost2DHiddenTile;
       hidden_offset += blockDim.x) {
    const int64_t hidden = hidden_begin + hidden_offset;
    if (hidden >= hidden_size) {
      continue;
    }

    const float x_value = static_cast<float>(x[token * hidden_size + hidden]);
    float residual_values[4];
#pragma unroll
    for (int64_t input_stream = 0; input_stream < 4; ++input_stream) {
      residual_values[input_stream] = static_cast<float>(
          residual[token_residual_base + input_stream * hidden_size + hidden]);
    }

#pragma unroll
    for (int64_t output_stream = 0; output_stream < 4; ++output_stream) {
      float value = 0.0f;
#pragma unroll
      for (int64_t input_stream = 0; input_stream < 4; ++input_stream) {
        value += shared_comb[input_stream * 4 + output_stream] *
                 residual_values[input_stream];
      }
      value += x_value * shared_post[output_stream];
      output[token_output_base + output_stream * hidden_size + hidden] =
          static_cast<ScalarT>(value);
    }
  }
}

// Keeps the 4x4 Sinkhorn coefficients in registers and uses warp shuffles to
// preserve the block kernel's row/column addition order without CTA barriers.
__global__ void hc_metadata_warp_kernel(const float* mixes,
                                        const float* scale,
                                        const float* base,
                                        float* pre,
                                        float* post,
                                        float* comb,
                                        int64_t iterations,
                                        float eps) {
  const int32_t lane = threadIdx.x;
  const int64_t token = blockIdx.x;
  const float* input = mixes + token * 24;
  float row[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (lane < 4) {
    const float pre_value = input[lane] * scale[0] + base[lane];
    const float post_value = input[4 + lane] * scale[1] + base[4 + lane];
    pre[token * 4 + lane] = 1.0f / (1.0f + expf(-pre_value)) + eps;
    post[token * 4 + lane] = 2.0f / (1.0f + expf(-post_value));
    const int32_t offset = 8 + lane * 4;
    float maximum = -INFINITY;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      maximum =
          fmaxf(maximum, input[offset + col] * scale[2] + base[offset + col]);
    }
    float sum = 0.0f;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] =
          expf(input[offset + col] * scale[2] + base[offset + col] - maximum);
      sum += row[col];
    }
    const float reciprocal = 1.0f / sum;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] = row[col] * reciprocal + eps;
    }
  }
#pragma unroll
  for (int32_t col = 0; col < 4; ++col) {
    float sum = 0.0f;
#pragma unroll
    for (int32_t source = 0; source < 4; ++source) {
      sum += __shfl_sync(0xffffffffu, row[col], source, 32);
    }
    row[col] *= 1.0f / (sum + eps);
  }
  for (int64_t iteration = 1; iteration < iterations; ++iteration) {
    float sum = 0.0f;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      sum += row[col];
    }
    const float reciprocal = 1.0f / (sum + eps);
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] *= reciprocal;
    }
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      float column_sum = 0.0f;
#pragma unroll
      for (int32_t source = 0; source < 4; ++source) {
        column_sum += __shfl_sync(0xffffffffu, row[col], source, 32);
      }
      row[col] *= 1.0f / (column_sum + eps);
    }
  }
  if (lane < 4) {
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      comb[token * 16 + lane * 4 + col] = row[col];
    }
  }
}

__global__ void __launch_bounds__(kHcMetadataBlockSize, 1)
    dsv4_hc_pre_metadata_kernel(const float* __restrict__ mixes,
                                const float* __restrict__ hc_scale,
                                const float* __restrict__ hc_base,
                                float* __restrict__ pre,
                                float* __restrict__ post,
                                float* __restrict__ comb,
                                int64_t hc_mult,
                                int64_t sinkhorn_iters,
                                float eps) {
  __shared__ float matrix[kHcMaxMult * kHcMaxMult];
  const int64_t token = blockIdx.x;
  const int64_t tid = threadIdx.x;
  const int64_t coeffs_per_token = (2 + hc_mult) * hc_mult;
  const float* token_mixes = mixes + token * coeffs_per_token;
  float* token_pre = pre + token * hc_mult;
  float* token_post = post + token * hc_mult;
  float* token_comb = comb + token * hc_mult * hc_mult;

  if (tid < hc_mult) {
    const float pre_value = token_mixes[tid] * hc_scale[0] + hc_base[tid];
    const float post_value =
        token_mixes[hc_mult + tid] * hc_scale[1] + hc_base[hc_mult + tid];
    token_pre[tid] = 1.0f / (1.0f + expf(-pre_value)) + eps;
    token_post[tid] = 2.0f / (1.0f + expf(-post_value));

    const int64_t row_offset = tid * hc_mult;
    const int64_t mix_offset = 2 * hc_mult + row_offset;
    float max_value = -INFINITY;
    for (int64_t col = 0; col < hc_mult; ++col) {
      max_value = fmaxf(max_value,
                        token_mixes[mix_offset + col] * hc_scale[2] +
                            hc_base[mix_offset + col]);
    }
    float row_sum = 0.0f;
    for (int64_t col = 0; col < hc_mult; ++col) {
      const float value = expf(token_mixes[mix_offset + col] * hc_scale[2] +
                               hc_base[mix_offset + col] - max_value);
      matrix[row_offset + col] = value;
      row_sum += value;
    }
    const float inv_sum = 1.0f / row_sum;
    for (int64_t col = 0; col < hc_mult; ++col) {
      matrix[row_offset + col] = matrix[row_offset + col] * inv_sum + eps;
    }
  }
  __syncthreads();

  if (tid < hc_mult) {
    float col_sum = 0.0f;
    for (int64_t row = 0; row < hc_mult; ++row) {
      col_sum += matrix[row * hc_mult + tid];
    }
    const float inv_sum = 1.0f / (col_sum + eps);
    for (int64_t row = 0; row < hc_mult; ++row) {
      matrix[row * hc_mult + tid] *= inv_sum;
    }
  }
  __syncthreads();

  for (int64_t iter = 1; iter < sinkhorn_iters; ++iter) {
    if (tid < hc_mult) {
      const int64_t row_offset = tid * hc_mult;
      float row_sum = 0.0f;
      for (int64_t col = 0; col < hc_mult; ++col) {
        row_sum += matrix[row_offset + col];
      }
      const float inv_sum = 1.0f / (row_sum + eps);
      for (int64_t col = 0; col < hc_mult; ++col) {
        matrix[row_offset + col] *= inv_sum;
      }
    }
    __syncthreads();
    if (tid < hc_mult) {
      float col_sum = 0.0f;
      for (int64_t row = 0; row < hc_mult; ++row) {
        col_sum += matrix[row * hc_mult + tid];
      }
      const float inv_sum = 1.0f / (col_sum + eps);
      for (int64_t row = 0; row < hc_mult; ++row) {
        matrix[row * hc_mult + tid] *= inv_sum;
      }
    }
    __syncthreads();
  }

  for (int64_t idx = tid; idx < hc_mult * hc_mult; idx += blockDim.x) {
    token_comb[idx] = matrix[idx];
  }
}

union Bf16x8Vec {
  uint4 v;
  torch::BFloat16 b[8];
};

__global__ void __launch_bounds__(256) dsv4_hc_pre_combine_vec8_bf16_kernel(
    const torch::BFloat16* __restrict__ x_hc,
    const float* __restrict__ pre,
    torch::BFloat16* __restrict__ output,
    int64_t vec_hidden) {
  const int64_t token = blockIdx.x;
  const float p0 = pre[token * 4 + 0];
  const float p1 = pre[token * 4 + 1];
  const float p2 = pre[token * 4 + 2];
  const float p3 = pre[token * 4 + 3];
  const uint4* base =
      reinterpret_cast<const uint4*>(x_hc) + token * 4 * vec_hidden;
  uint4* out_v = reinterpret_cast<uint4*>(output) + token * vec_hidden;
  for (int64_t vh = threadIdx.x; vh < vec_hidden; vh += blockDim.x) {
    Bf16x8Vec r0, r1, r2, r3, ov;
    r0.v = base[0 * vec_hidden + vh];
    r1.v = base[1 * vec_hidden + vh];
    r2.v = base[2 * vec_hidden + vh];
    r3.v = base[3 * vec_hidden + vh];
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      const float acc =
          static_cast<float>(r0.b[j]) * p0 + static_cast<float>(r1.b[j]) * p1 +
          static_cast<float>(r2.b[j]) * p2 + static_cast<float>(r3.b[j]) * p3;
      ov.b[j] = static_cast<torch::BFloat16>(acc);
    }
    out_v[vh] = ov.v;
  }
}

template <typename ScalarT>
void dispatch_dsv4_hc_pre_combine(const torch::Tensor& x_hc,
                                  const torch::Tensor& pre,
                                  torch::Tensor& output,
                                  int64_t num_tokens,
                                  int64_t hc_mult,
                                  int64_t hidden_size) {
  static const bool pre_combine_v2 = util::get_bool_env(
      "XLLM_DSV41_HC_PRE_COMBINE_V2", /*default_value=*/true);
  if constexpr (std::is_same_v<ScalarT, torch::BFloat16>) {
    if (pre_combine_v2 && num_tokens >= 16 && hc_mult == 4 &&
        (hidden_size & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(x_hc.data_ptr()) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(output.data_ptr()) & 15) == 0) {
      dsv4_hc_pre_combine_vec8_bf16_kernel<<<static_cast<uint32_t>(num_tokens),
                                             256,
                                             0,
                                             current_dsv4_cache_stream()>>>(
          x_hc.data_ptr<torch::BFloat16>(),
          pre.data_ptr<float>(),
          output.data_ptr<torch::BFloat16>(),
          hidden_size >> 3);
      return;
    }
  }
  if constexpr (sizeof(ScalarT) == 2) {
    if (pre_combine_v2 && hc_mult == 4 && hidden_size % 8 == 0 &&
        reinterpret_cast<uintptr_t>(x_hc.data_ptr()) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0) {
      dim3 grid_v2(num_tokens,
                   (hidden_size + kHcPreCombineBlockSize * 8 - 1) /
                       (kHcPreCombineBlockSize * 8));
      dsv4_hc_pre_combine_v2_kernel<ScalarT>
          <<<grid_v2,
             dim3(kHcPreCombineBlockSize),
             0,
             current_dsv4_cache_stream()>>>(x_hc.data_ptr<ScalarT>(),
                                            pre.data_ptr<float>(),
                                            output.data_ptr<ScalarT>(),
                                            num_tokens,
                                            hc_mult,
                                            hidden_size);
      return;
    }
  }
  dim3 grid(
      num_tokens,
      (hidden_size + kHcPreCombineBlockSize - 1) / kHcPreCombineBlockSize);
  dim3 block(kHcPreCombineBlockSize);
  dsv4_hc_pre_combine_kernel<ScalarT>
      <<<grid, block, 0, current_dsv4_cache_stream()>>>(
          x_hc.data_ptr<ScalarT>(),
          pre.data_ptr<float>(),
          output.data_ptr<ScalarT>(),
          num_tokens,
          hc_mult,
          hidden_size);
}

}  // namespace

torch::Tensor deepseek_v4_tree_2b_greedy_verify_tokens(
    const torch::Tensor& draft_tokens,
    const torch::Tensor& target_tokens,
    const torch::Tensor& positions,
    const torch::Tensor& output,
    const torch::Tensor& branch_b_win_out,
    const torch::Tensor& embeddings_inout,
    const torch::Tensor& target_rows_out) {
  CHECK_EQ(draft_tokens.dim(), 2);
  CHECK_EQ(target_tokens.dim(), 2);
  const int32_t K = static_cast<int32_t>(draft_tokens.size(1));
  const int32_t Q = static_cast<int32_t>(target_tokens.size(1));
  CHECK(Q == K + 1 && (Q == 6 || Q == 8 || Q == 10));
  CHECK_EQ(target_tokens.size(0), draft_tokens.size(0));
  CHECK_EQ(output.sizes(), target_tokens.sizes());
  CHECK_EQ(branch_b_win_out.numel(), draft_tokens.size(0));
  CHECK_GT(draft_tokens.size(0), 0);
  for (const torch::Tensor& tensor :
       {draft_tokens, target_tokens, output, branch_b_win_out}) {
    CHECK_EQ(tensor.scalar_type(), torch::kInt64);
    CHECK(tensor.is_contiguous());
    CHECK_EQ(tensor.device(), target_tokens.device());
  }
  CHECK(positions.dim() == 1 || positions.dim() == 2);
  CHECK_EQ(positions.size(-1), target_tokens.numel());
  CHECK_EQ(positions.device(), target_tokens.device());
  CHECK(positions.scalar_type() == torch::kInt32 ||
        positions.scalar_type() == torch::kInt64);
  int64_t* target_rows = nullptr;
  if (target_rows_out.defined()) {
    CHECK_EQ(target_rows_out.sizes(), target_tokens.sizes());
    CHECK_EQ(target_rows_out.device(), target_tokens.device());
    CHECK(target_rows_out.is_contiguous());
    target_rows = target_rows_out.data_ptr<int64_t>();
  }
  const XLLMOptionalDeviceGuard guard(target_tokens.device());
  torch::Tensor pos_c =
      (positions.dim() == 2 ? positions.select(0, 0) : positions).contiguous();
  uint8_t* emb_ptr = nullptr;
  int64_t emb_row_bytes = 0;
  if (embeddings_inout.defined()) {
    CHECK_EQ(embeddings_inout.dim(), 3);
    CHECK_EQ(embeddings_inout.size(0), draft_tokens.size(0));
    CHECK_EQ(embeddings_inout.size(1), Q);
    CHECK_EQ(embeddings_inout.device(), target_tokens.device());
    CHECK(embeddings_inout.is_contiguous());
    emb_ptr = static_cast<uint8_t*>(embeddings_inout.data_ptr());
    emb_row_bytes = (embeddings_inout.numel() / (draft_tokens.size(0) * Q)) *
                    static_cast<int64_t>(embeddings_inout.element_size());
  }
  const musaStream_t stream = current_musa_stream(target_tokens.device());
  if (pos_c.scalar_type() == torch::kInt64) {
    dsv4_tree_2b_greedy_verify_kernel<int64_t>
        <<<static_cast<uint32_t>(draft_tokens.size(0)), 256, 0, stream>>>(
            draft_tokens.data_ptr<int64_t>(),
            target_tokens.data_ptr<int64_t>(),
            pos_c.data_ptr<int64_t>(),
            output.data_ptr<int64_t>(),
            branch_b_win_out.data_ptr<int64_t>(),
            emb_ptr,
            emb_row_bytes,
            target_rows,
            K,
            Q);
  } else {
    dsv4_tree_2b_greedy_verify_kernel<int32_t>
        <<<static_cast<uint32_t>(draft_tokens.size(0)), 256, 0, stream>>>(
            draft_tokens.data_ptr<int64_t>(),
            target_tokens.data_ptr<int64_t>(),
            pos_c.data_ptr<int32_t>(),
            output.data_ptr<int64_t>(),
            branch_b_win_out.data_ptr<int64_t>(),
            emb_ptr,
            emb_row_bytes,
            target_rows,
            K,
            Q);
  }
  check_musa_kernel_launch("dsv4 tree 2b greedy verify");
  return output;
}

void deepseek_v41_scatter_small_cache_native(const torch::Tensor& cache,
                                             const torch::Tensor& slots,
                                             const torch::Tensor& values) {
  CHECK(cache.defined() && slots.defined() && values.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(cache.device(), values.device());
  CHECK_EQ(cache.device(), slots.device());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(values.scalar_type(), cache.scalar_type());
  CHECK(slots.scalar_type() == torch::kInt32 ||
        slots.scalar_type() == torch::kInt64);
  CHECK(cache.is_contiguous() && slots.is_contiguous() &&
        values.is_contiguous());
  CHECK(!cache.is_alias_of(values) && !cache.is_alias_of(slots));
  CHECK_GE(cache.dim(), 2);
  CHECK_EQ(slots.dim(), 1);
  CHECK_EQ(values.dim(), 2);
  CHECK_EQ(values.size(0), slots.numel());
  CHECK_LE(slots.numel(), 48);
  const int64_t width = cache.size(-1);
  CHECK_GT(width, 0);
  CHECK_EQ(values.size(1), width);
  if (slots.numel() == 0) {
    return;
  }
  const XLLMDeviceGuard guard(cache.device());
  if (slots.scalar_type() == torch::kInt32) {
    launch_dsv41_scatter_small_cache<int32_t>(cache, slots, values);
  } else {
    launch_dsv41_scatter_small_cache<int64_t>(cache, slots, values);
  }
  check_musa_kernel_launch("dsv41 native small-row latest-wins cache scatter");
}

void deepseek_v41_scatter_prefill_cache_native(const torch::Tensor& cache,
                                               const torch::Tensor& slots,
                                               const torch::Tensor& values) {
  CHECK(cache.defined() && slots.defined() && values.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(cache.device(), values.device());
  CHECK_EQ(cache.device(), slots.device());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(values.scalar_type(), cache.scalar_type());
  CHECK(slots.scalar_type() == torch::kInt32 ||
        slots.scalar_type() == torch::kInt64);
  CHECK(cache.is_contiguous() && slots.is_contiguous() &&
        values.is_contiguous());
  CHECK(!cache.is_alias_of(values) && !cache.is_alias_of(slots));
  CHECK_GE(cache.dim(), 2);
  CHECK_EQ(slots.dim(), 1);
  CHECK_EQ(values.dim(), 2);
  CHECK_EQ(values.size(0), slots.numel());
  CHECK_LE(slots.numel(), 512);
  const int64_t width = cache.size(-1);
  CHECK_GT(width, 0);
  CHECK_EQ(values.size(1), width);
  if (slots.numel() == 0) {
    return;
  }
  const XLLMDeviceGuard guard(cache.device());
  if (slots.scalar_type() == torch::kInt32) {
    launch_dsv41_scatter_prefill_cache<int32_t>(cache, slots, values);
  } else {
    launch_dsv41_scatter_prefill_cache<int64_t>(cache, slots, values);
  }
  check_musa_kernel_launch(
      "dsv41 native prefill-row latest-wins cache scatter");
}

void deepseek_v41_scatter_wide_prefill_cache_native(
    const torch::Tensor& cache,
    const torch::Tensor& table,
    int64_t start_position,
    const torch::Tensor& values) {
  CHECK(cache.defined() && table.defined() && values.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(cache.device(), values.device());
  CHECK_EQ(cache.device(), table.device());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(values.scalar_type(), cache.scalar_type());
  CHECK(table.scalar_type() == torch::kInt32 ||
        table.scalar_type() == torch::kInt64);
  CHECK(cache.is_contiguous() && table.is_contiguous() &&
        values.is_contiguous());
  CHECK(!cache.is_alias_of(values) && !cache.is_alias_of(table));
  CHECK_EQ(cache.dim(), 3);
  CHECK_EQ(table.dim(), 2);
  CHECK_EQ(table.size(0), 1);
  CHECK_GT(table.size(1), 0);
  CHECK_EQ(values.dim(), 2);
  CHECK_EQ(values.size(1), cache.size(2));
  CHECK_GE(values.size(0), 1);
  CHECK_LE(values.size(0), 16384);
  CHECK_GE(start_position, 0);
  const XLLMDeviceGuard guard(cache.device());
  if (table.scalar_type() == torch::kInt32) {
    launch_dsv41_scatter_wide_prefill_cache<int32_t>(
        cache, table, start_position, values);
  } else {
    launch_dsv41_scatter_wide_prefill_cache<int64_t>(
        cache, table, start_position, values);
  }
}

void deepseek_v4_scatter_cache(torch::Tensor cache,
                               torch::Tensor slot_ids,
                               torch::Tensor values) {
  if (!cache.defined() || !slot_ids.defined() || !values.defined() ||
      cache.numel() == 0 || slot_ids.numel() == 0 || values.numel() == 0) {
    return;
  }
  CHECK_EQ(cache.scalar_type(), values.scalar_type())
      << "DeepSeek-V4 scatter cache expects cache/value dtype match.";
  CHECK_EQ(cache.device(), values.device())
      << "DeepSeek-V4 scatter cache expects cache/value device match.";
  CHECK(cache.is_contiguous())
      << "DeepSeek-V4 scatter cache expects contiguous cache.";
  CHECK_GE(values.dim(), 1)
      << "DeepSeek-V4 scatter cache expects value dim >= 1.";
  CHECK(slot_ids.scalar_type() == torch::kInt32 ||
        slot_ids.scalar_type() == torch::kInt64)
      << "DeepSeek-V4 scatter cache expects int32/int64 slot mapping.";

  torch::Tensor value_2d =
      values.reshape({-1, values.size(values.dim() - 1)}).contiguous();
  const int64_t value_width = value_2d.size(1);
  const int64_t cache_width = cache.size(cache.dim() - 1);
  CHECK_GT(value_width, 0);
  CHECK_GT(cache_width, 0);
  CHECK_EQ(cache.numel() % cache_width, 0)
      << "DeepSeek-V4 scatter cache cannot flatten destination cache.";
  torch::Tensor cache_2d = cache.view({-1, cache_width});
  const int64_t cache_rows = cache_2d.size(0);
  torch::Tensor slots = slot_ids.reshape({-1});
  if (slots.device() != cache.device()) {
    slots = slots.to(cache.device());
  }
  slots = slots.contiguous();

  const int64_t update_rows =
      std::min<int64_t>(slots.size(0), value_2d.size(0));
  if (update_rows <= 0) {
    return;
  }
  constexpr int64_t kFlashMlaRopeHeadDim = 64;
  if (cache_width != value_width) {
    CHECK_EQ(cache_width, value_width + kFlashMlaRopeHeadDim)
        << "DeepSeek-V4 scatter only supports equal row widths or the "
           "FlashMLA [V, Kpe] cache layout.";
    if (slots.scalar_type() == torch::kInt32) {
      dispatch_dsv4_scatter_flashmla_cache<int32_t>(value_2d,
                                                    cache_2d,
                                                    slots,
                                                    update_rows,
                                                    cache_rows,
                                                    value_width,
                                                    cache_width,
                                                    kFlashMlaRopeHeadDim);
    } else {
      dispatch_dsv4_scatter_flashmla_cache<int64_t>(value_2d,
                                                    cache_2d,
                                                    slots,
                                                    update_rows,
                                                    cache_rows,
                                                    value_width,
                                                    cache_width,
                                                    kFlashMlaRopeHeadDim);
    }
    return;
  }

  const int64_t row_bytes = value_width * value_2d.element_size();
  if (slots.scalar_type() == torch::kInt32) {
    dispatch_dsv4_scatter_cache<int32_t>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  } else {
    dispatch_dsv4_scatter_cache<int64_t>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  }
}

torch::Tensor deepseek_v4_hc_pre_combine(
    const torch::Tensor& x_hc,
    const torch::Tensor& pre,
    const std::optional<torch::Tensor>& output) {
  CHECK(x_hc.defined() && pre.defined())
      << "deepseek_v4_hc_pre_combine expects x_hc and pre.";
  CHECK_EQ(x_hc.dim(), 3)
      << "DeepSeek-V4 hc_pre_combine expects x_hc [tokens, hc_mult, hidden].";
  CHECK_EQ(pre.dim(), 2)
      << "DeepSeek-V4 hc_pre_combine expects pre [tokens, hc_mult].";
  CHECK(x_hc.is_contiguous())
      << "DeepSeek-V4 hc_pre_combine expects contiguous x_hc.";
  CHECK(pre.is_contiguous())
      << "DeepSeek-V4 hc_pre_combine expects contiguous pre.";
  CHECK_EQ(pre.scalar_type(), torch::kFloat32)
      << "DeepSeek-V4 hc_pre_combine expects fp32 pre.";
  CHECK_EQ(pre.device(), x_hc.device());

  const int64_t num_tokens = x_hc.size(0);
  const int64_t hc_mult = x_hc.size(1);
  const int64_t hidden_size = x_hc.size(2);
  CHECK_GT(num_tokens, 0);
  CHECK_GT(hc_mult, 0);
  CHECK_GT(hidden_size, 0);
  CHECK_EQ(pre.size(0), num_tokens);
  CHECK_EQ(pre.size(1), hc_mult);

  torch::Tensor out =
      output.has_value()
          ? output.value()
          : torch::empty({num_tokens, hidden_size}, x_hc.options());
  CHECK(out.defined());
  CHECK_EQ(out.dim(), 2);
  CHECK_EQ(out.size(0), num_tokens);
  CHECK_EQ(out.size(1), hidden_size);
  CHECK_EQ(out.scalar_type(), x_hc.scalar_type());
  CHECK_EQ(out.device(), x_hc.device());
  CHECK(out.is_contiguous())
      << "DeepSeek-V4 hc_pre_combine output must be contiguous.";

  DISPATCH_FLOATING_TYPES(x_hc.scalar_type(), "dsv4_hc_pre_combine", [&] {
    dispatch_dsv4_hc_pre_combine<scalar_t>(
        x_hc, pre, out, num_tokens, hc_mult, hidden_size);
  });
  check_musa_kernel_launch("dsv4 hc pre combine");
  return out;
}

torch::Tensor deepseek_v4_hc_post(const torch::Tensor& x,
                                  const torch::Tensor& residual,
                                  const torch::Tensor& post,
                                  const torch::Tensor& comb,
                                  const std::optional<torch::Tensor>& output) {
  CHECK(x.defined() && residual.defined() && post.defined() && comb.defined())
      << "deepseek_v4_hc_post expects all inputs.";
  CHECK_GE(residual.dim(), 3);
  CHECK_EQ(x.scalar_type(), residual.scalar_type());
  CHECK_EQ(post.scalar_type(), torch::kFloat32);
  CHECK_EQ(comb.scalar_type(), torch::kFloat32);
  CHECK(x.is_contiguous() && residual.is_contiguous() && post.is_contiguous() &&
        comb.is_contiguous());
  CHECK_EQ(x.device(), residual.device());
  CHECK_EQ(x.device(), post.device());
  CHECK_EQ(x.device(), comb.device());

  const int64_t hc_mult = residual.size(-2);
  const int64_t hidden_size = residual.size(-1);
  const int64_t num_tokens = residual.numel() / (hc_mult * hidden_size);
  CHECK_GT(hc_mult, 0);
  CHECK_LE(hc_mult, kHcMaxMult);
  CHECK_EQ(x.numel(), num_tokens * hidden_size);
  CHECK_EQ(post.numel(), num_tokens * hc_mult);
  CHECK_EQ(comb.numel(), num_tokens * hc_mult * hc_mult);

  torch::Tensor out =
      output.has_value() ? output.value() : torch::empty_like(residual);
  CHECK_EQ(out.sizes(), residual.sizes());
  CHECK_EQ(out.scalar_type(), residual.scalar_type());
  CHECK_EQ(out.device(), residual.device());
  CHECK(out.is_contiguous());
  if (num_tokens == 0) {
    return out;
  }

  const dim3 grid(
      num_tokens * hc_mult,
      (hidden_size + kHcPreCombineBlockSize - 1) / kHcPreCombineBlockSize);
  const dim3 block(kHcPreCombineBlockSize);
  DISPATCH_FLOATING_TYPES(residual.scalar_type(), "dsv4_hc_post", [&] {
    if (hc_mult == 4) {
      const dim3 grid_2d(
          num_tokens,
          (hidden_size + kHcPost2DHiddenTile - 1) / kHcPost2DHiddenTile);
      dsv4_hc_post_2d_h4_kernel<scalar_t>
          <<<grid_2d, kHcPost2DBlockSize, 0, current_dsv4_cache_stream()>>>(
              x.data_ptr<scalar_t>(),
              residual.data_ptr<scalar_t>(),
              post.data_ptr<float>(),
              comb.data_ptr<float>(),
              out.data_ptr<scalar_t>(),
              hidden_size);
    } else {
      dsv4_hc_post_kernel<scalar_t>
          <<<grid, block, 0, current_dsv4_cache_stream()>>>(
              x.data_ptr<scalar_t>(),
              residual.data_ptr<scalar_t>(),
              post.data_ptr<float>(),
              comb.data_ptr<float>(),
              out.data_ptr<scalar_t>(),
              hc_mult,
              hidden_size);
    }
  });
  check_musa_kernel_launch("dsv4 hc post");
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v4_hc_pre_metadata(const torch::Tensor& mixes,
                            const torch::Tensor& hc_scale,
                            const torch::Tensor& hc_base,
                            int64_t hc_mult,
                            int64_t sinkhorn_iters,
                            double eps) {
  CHECK(mixes.defined() && hc_scale.defined() && hc_base.defined());
  CHECK_EQ(mixes.dim(), 2);
  CHECK_EQ(mixes.scalar_type(), torch::kFloat32);
  CHECK_EQ(hc_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(hc_base.scalar_type(), torch::kFloat32);
  CHECK(mixes.is_contiguous() && hc_scale.is_contiguous() &&
        hc_base.is_contiguous());
  CHECK_EQ(mixes.device(), hc_scale.device());
  CHECK_EQ(mixes.device(), hc_base.device());
  CHECK_GT(hc_mult, 0);
  CHECK_LE(hc_mult, kHcMaxMult);
  CHECK_GE(sinkhorn_iters, 1);
  CHECK_GE(eps, 0.0);
  CHECK_GE(hc_scale.numel(), 3);
  CHECK_EQ(mixes.size(1), (2 + hc_mult) * hc_mult);
  CHECK_EQ(hc_base.numel(), mixes.size(1));

  const int64_t num_tokens = mixes.size(0);
  torch::Tensor pre = torch::empty({num_tokens, hc_mult}, mixes.options());
  torch::Tensor post = torch::empty({num_tokens, hc_mult}, mixes.options());
  torch::Tensor comb =
      torch::empty({num_tokens, hc_mult, hc_mult}, mixes.options());
  if (num_tokens == 0) {
    return std::make_tuple(pre, post, comb);
  }
  static const bool warp_metadata =
      util::get_bool_env("XLLM_DSV41_HC_METADATA_WARP", /*default_value=*/true);
  if (warp_metadata && hc_mult == 4) {
    hc_metadata_warp_kernel<<<dim3(static_cast<uint32_t>(num_tokens)),
                              dim3(32),
                              0,
                              current_dsv4_cache_stream()>>>(
        mixes.data_ptr<float>(),
        hc_scale.data_ptr<float>(),
        hc_base.data_ptr<float>(),
        pre.data_ptr<float>(),
        post.data_ptr<float>(),
        comb.data_ptr<float>(),
        sinkhorn_iters,
        static_cast<float>(eps));
  } else {
    dsv4_hc_pre_metadata_kernel<<<dim3(num_tokens),
                                  dim3(kHcMetadataBlockSize),
                                  0,
                                  current_dsv4_cache_stream()>>>(
        mixes.data_ptr<float>(),
        hc_scale.data_ptr<float>(),
        hc_base.data_ptr<float>(),
        pre.data_ptr<float>(),
        post.data_ptr<float>(),
        comb.data_ptr<float>(),
        hc_mult,
        sinkhorn_iters,
        static_cast<float>(eps));
  }
  check_musa_kernel_launch("dsv4 hc pre metadata");
  return std::make_tuple(pre, post, comb);
}

}  // namespace xllm::kernel::musa
