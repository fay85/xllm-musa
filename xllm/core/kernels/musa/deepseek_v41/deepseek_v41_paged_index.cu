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
#include <torch/utils.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_paged_index.h"
#include "core/kernels/musa/musa_kernel_utils.h"
namespace xllm::kernel::musa {
namespace {

// Scalar reads and writes use one block per row and column tile. The
// aligned BF16 gather below assigns a group of eight threads to each row.
constexpr int32_t kSlotThreads = 128;

// torch::floor_divide semantics: round toward negative infinity. The engine
// feeds non-negative positions, but the exact negative-domain behavior
// keeps the fused path bit-identical by construction.
__device__ int64_t floor_div_i64(int64_t value, int64_t divisor) {
  const int64_t quotient = value / divisor;
  const int64_t rest = value % divisor;
  return (rest != 0 && ((rest < 0) != (divisor < 0))) ? quotient - 1 : quotient;
}

// Fused TokenCache::commit. Each row independently resolves
// table[rows[i] / block] * block + rows[i] % block and copies values[i]
// bitwise. Destination rows are unique per the compressor invariant, so no
// ordering or atomics are needed. Invalid metadata skips the write instead
// of corrupting the cache (the original index_copy_ path treats it as an
// error; valid engine metadata is unaffected).
template <typename TableType, typename RowsType>
__global__ void paged_scatter_rows(c10::BFloat16* cache,
                                   const TableType* table,
                                   const c10::BFloat16* values,
                                   const RowsType* rows,
                                   int64_t rows_ratio,
                                   int64_t block_size,
                                   int64_t table_columns,
                                   int64_t cache_rows,
                                   int64_t channels) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t logical =
      floor_div_i64(static_cast<int64_t>(rows[row]), rows_ratio);
  const int64_t page_column = floor_div_i64(logical, block_size);
  const int64_t in_block = logical - page_column * block_size;
  if (page_column < 0 || page_column >= table_columns) {
    return;
  }
  const int64_t page = static_cast<int64_t>(table[page_column]);
  const int64_t target = page * block_size + in_block;
  if (target < 0 || target >= cache_rows) {
    return;
  }
  const c10::BFloat16* source = values + row * channels;
  c10::BFloat16* destination = cache + target * channels;
  for (int64_t column = static_cast<int64_t>(threadIdx.x) +
                        static_cast<int64_t>(blockDim.x) * blockIdx.y;
       column < channels;
       column += static_cast<int64_t>(blockDim.x) * gridDim.y) {
    destination[column] = source[column];
  }
}

// Each group copies adjacent 16-byte vectors from the same physical row.
template <int32_t kVectors,
          int32_t kGroup,
          typename TableType,
          typename LimitType>
__global__ void paged_gather_vectors(uint4* output,
                                     const uint4* cache,
                                     const TableType* table,
                                     const LimitType* visible,
                                     int64_t committed,
                                     int64_t block_size,
                                     int64_t table_columns,
                                     int64_t cache_rows,
                                     int64_t capacity) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x / kGroup) +
                      threadIdx.x / kGroup;
  if (row >= capacity) {
    return;
  }
  int64_t limit = committed;
  if (visible != nullptr) {
    const int64_t raw_visible = static_cast<int64_t>(visible[0]);
    limit = raw_visible < 0
                ? 0
                : (raw_visible < committed ? raw_visible : committed);
  }
  const uint4* source = nullptr;
  if (row < limit) {
    const int64_t page_column = row / block_size;
    if (page_column >= 0 && page_column < table_columns) {
      const int64_t page = static_cast<int64_t>(table[page_column]);
      const int64_t offset = row - page_column * block_size;
      const int64_t physical = (page < 0 ? 0 : page) * block_size + offset;
      const int64_t bounded =
          physical < 0 ? 0
                       : (physical < cache_rows ? physical : cache_rows - 1);
      source = cache + bounded * kVectors;
    }
  }
  uint4* destination = output + row * kVectors;
#pragma unroll
  for (int32_t column = threadIdx.x % kGroup; column < kVectors;
       column += kGroup) {
    destination[column] = source == nullptr ? uint4{} : source[column];
  }
}

// Fused TokenCache::gather / gather_visible. Row r is arange(r) by
// construction (no ring wrap, unlike the SWA physical slots): page column
// r / block, in-block offset r % block, unallocated pages clamped into
// physical block 0 for the read, and rows at or beyond the visible limit
// zeroed exactly like the original torch::where(mask, values, 0).
template <typename TableType, typename LimitType>
__global__ void paged_gather_rows(c10::BFloat16* output,
                                  const c10::BFloat16* cache,
                                  const TableType* table,
                                  const LimitType* visible,
                                  int64_t committed,
                                  int64_t block_size,
                                  int64_t table_columns,
                                  int64_t cache_rows,
                                  int64_t channels) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t column_base = static_cast<int64_t>(threadIdx.x) +
                              static_cast<int64_t>(blockDim.x) * blockIdx.y;
  const int64_t column_stride = static_cast<int64_t>(blockDim.x) * gridDim.y;
  c10::BFloat16* target = output + row * channels;
  int64_t limit = committed;
  if (visible != nullptr) {
    const int64_t raw_visible = static_cast<int64_t>(visible[0]);
    limit = raw_visible < 0
                ? 0
                : (raw_visible < committed ? raw_visible : committed);
  }
  const int64_t page_column = floor_div_i64(row, block_size);
  if (row >= limit || page_column < 0 || page_column >= table_columns) {
    for (int64_t column = column_base; column < channels;
         column += column_stride) {
      target[column] = c10::BFloat16(0);
    }
    return;
  }
  const int64_t in_block = row - page_column * block_size;
  const int64_t page = static_cast<int64_t>(table[page_column]);
  int64_t source_row = (page < 0 ? 0 : page) * block_size + in_block;
  if (source_row < 0) {
    source_row = 0;
  }
  if (source_row >= cache_rows) {
    source_row = cache_rows - 1;
  }
  const c10::BFloat16* source = cache + source_row * channels;
  for (int64_t column = column_base; column < channels;
       column += column_stride) {
    target[column] = source[column];
  }
}

// Fused non-static SWA ring read. Output row w maps to position
// previous - window + w: positions before the sequence start zero out
// (replacing the clamp + torch::where), and live positions resolve the
// ring-wrapped physical slot floor(position / block) % table_columns,
// page clamp_min(0), in-block offset position % block - the identical
// int64 arithmetic of physical_slots(block_table, positions, true).
template <typename TableType>
__global__ void paged_ring_rows(c10::BFloat16* output,
                                const c10::BFloat16* cache,
                                const TableType* table,
                                int64_t previous,
                                int64_t window,
                                int64_t block_size,
                                int64_t table_columns,
                                int64_t cache_rows,
                                int64_t channels) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t column_base = static_cast<int64_t>(threadIdx.x) +
                              static_cast<int64_t>(blockDim.x) * blockIdx.y;
  const int64_t column_stride = static_cast<int64_t>(blockDim.x) * gridDim.y;
  c10::BFloat16* target = output + row * channels;
  const int64_t position = previous - window + row;
  if (position < 0) {
    for (int64_t column = column_base; column < channels;
         column += column_stride) {
      target[column] = c10::BFloat16(0);
    }
    return;
  }
  const int64_t page_index = floor_div_i64(position, block_size);
  const int64_t page_column = page_index % table_columns;
  const int64_t in_block = position - page_index * block_size;
  const int64_t page = static_cast<int64_t>(table[page_column]);
  int64_t source_row = (page < 0 ? 0 : page) * block_size + in_block;
  if (source_row < 0) {
    source_row = 0;
  }
  if (source_row >= cache_rows) {
    source_row = cache_rows - 1;
  }
  const c10::BFloat16* source = cache + source_row * channels;
  for (int64_t column = column_base; column < channels;
       column += column_stride) {
    target[column] = source[column];
  }
}

int64_t column_blocks_of(int64_t channels) {
  return (channels + kSlotThreads - 1) / kSlotThreads;
}

}  // namespace

void deepseek_v41_paged_scatter_commit(const torch::Tensor& cache,
                                       const torch::Tensor& table,
                                       const torch::Tensor& values,
                                       const torch::Tensor& rows,
                                       int64_t rows_ratio) {
  CHECK(cache.defined() && table.defined() && values.defined() &&
        rows.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(cache.device(), table.device());
  CHECK_EQ(cache.device(), values.device());
  CHECK_EQ(cache.device(), rows.device());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(cache.dim(), 3);
  CHECK(cache.is_contiguous());
  CHECK_GT(cache.size(0), 0);
  CHECK_GT(cache.size(1), 0);
  CHECK_GT(cache.size(2), 0);
  CHECK_EQ(table.dim(), 2);
  CHECK_EQ(table.size(0), 1);
  CHECK_GT(table.size(1), 0);
  CHECK(table.scalar_type() == torch::kInt32 ||
        table.scalar_type() == torch::kInt64);
  CHECK(rows.scalar_type() == torch::kInt32 ||
        rows.scalar_type() == torch::kInt64);
  CHECK_EQ(values.scalar_type(), torch::kBFloat16);
  CHECK_EQ(values.dim(), 2);
  CHECK_EQ(values.size(1), cache.size(2));
  CHECK_EQ(rows.dim(), 1);
  CHECK_EQ(rows.size(0), values.size(0));
  CHECK_GE(rows_ratio, 1);
  if (values.size(0) == 0) {
    return;
  }
  torch::DeviceGuard guard(cache.device());
  const torch::Tensor table_contiguous = table.contiguous();
  const torch::Tensor values_contiguous = values.contiguous();
  const torch::Tensor rows_contiguous = rows.contiguous();
  const int64_t channels = cache.size(2);
  const dim3 grid(static_cast<uint32_t>(values.size(0)),
                  static_cast<uint32_t>(column_blocks_of(channels)));
  const auto launch = [&](auto* pages, auto* row_ids) {
    paged_scatter_rows<<<grid,
                         kSlotThreads,
                         0,
                         current_musa_stream(cache.device())>>>(
        static_cast<c10::BFloat16*>(cache.data_ptr()),
        pages,
        static_cast<const c10::BFloat16*>(values_contiguous.data_ptr()),
        row_ids,
        rows_ratio,
        cache.size(1),
        table_contiguous.size(1),
        cache.size(0) * cache.size(1),
        channels);
    check_musa_kernel_launch("V4.1 paged scatter commit");
  };
  if (table_contiguous.scalar_type() == torch::kInt32) {
    if (rows_contiguous.scalar_type() == torch::kInt32) {
      launch(static_cast<const int32_t*>(table_contiguous.data_ptr()),
             static_cast<const int32_t*>(rows_contiguous.data_ptr()));
    } else {
      launch(static_cast<const int32_t*>(table_contiguous.data_ptr()),
             static_cast<const int64_t*>(rows_contiguous.data_ptr()));
    }
  } else {
    if (rows_contiguous.scalar_type() == torch::kInt32) {
      launch(static_cast<const int64_t*>(table_contiguous.data_ptr()),
             static_cast<const int32_t*>(rows_contiguous.data_ptr()));
    } else {
      launch(static_cast<const int64_t*>(table_contiguous.data_ptr()),
             static_cast<const int64_t*>(rows_contiguous.data_ptr()));
    }
  }
}

torch::Tensor deepseek_v41_paged_gather(const torch::Tensor& cache,
                                        const torch::Tensor& table,
                                        int64_t committed,
                                        const torch::Tensor& visible,
                                        int64_t capacity) {
  CHECK(cache.defined() && table.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(cache.device(), table.device());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(cache.dim(), 3);
  CHECK(cache.is_contiguous());
  CHECK_GT(cache.size(0), 0);
  CHECK_GT(cache.size(1), 0);
  CHECK_GT(cache.size(2), 0);
  CHECK_EQ(table.dim(), 2);
  CHECK_EQ(table.size(0), 1);
  CHECK_GT(table.size(1), 0);
  CHECK(table.scalar_type() == torch::kInt32 ||
        table.scalar_type() == torch::kInt64);
  CHECK_GE(committed, 0);
  CHECK_GE(capacity, 0);
  if (visible.defined()) {
    CHECK_EQ(visible.device(), cache.device());
    CHECK_EQ(visible.numel(), 1);
    CHECK(visible.scalar_type() == torch::kInt32 ||
          visible.scalar_type() == torch::kInt64);
  }
  torch::DeviceGuard guard(cache.device());
  torch::Tensor output =
      torch::empty({capacity, cache.size(2)}, cache.options());
  if (capacity == 0) {
    return output;
  }
  const torch::Tensor table_contiguous = table.contiguous();
  const torch::Tensor visible_contiguous =
      visible.defined() ? visible.contiguous() : visible;
  const int64_t channels = cache.size(2);
  const dim3 grid(static_cast<uint32_t>(capacity),
                  static_cast<uint32_t>(column_blocks_of(channels)));
  const auto launch = [&](auto* pages, auto* limit) {
    // A contiguous cache view can still start on a non-vector storage offset.
    if ((channels == 128 || channels == 512) &&
        reinterpret_cast<uintptr_t>(cache.data_ptr()) % alignof(uint4) == 0 &&
        reinterpret_cast<uintptr_t>(output.data_ptr()) % alignof(uint4) == 0) {
      constexpr int32_t kThreads = 128;
      constexpr int32_t kGroup = 8;
      constexpr int32_t kRows = kThreads / kGroup;
      const uint32_t blocks =
          static_cast<uint32_t>((capacity + kRows - 1) / kRows);
      const auto stream = current_musa_stream(cache.device());
      const auto copy = [&](auto vectors) {
        paged_gather_vectors<decltype(vectors)::value, kGroup>
            <<<blocks, kThreads, 0, stream>>>(
                static_cast<uint4*>(output.data_ptr()),
                static_cast<const uint4*>(cache.data_ptr()),
                pages,
                limit,
                committed,
                cache.size(1),
                table_contiguous.size(1),
                cache.size(0) * cache.size(1),
                capacity);
      };
      if (channels == 128) {
        copy(std::integral_constant<int32_t, 16>{});
      } else {
        copy(std::integral_constant<int32_t, 64>{});
      }
      check_musa_kernel_launch("V4.1 vector paged gather");
      return;
    }
    paged_gather_rows<<<grid,
                        kSlotThreads,
                        0,
                        current_musa_stream(cache.device())>>>(
        static_cast<c10::BFloat16*>(output.data_ptr()),
        static_cast<const c10::BFloat16*>(cache.data_ptr()),
        pages,
        limit,
        committed,
        cache.size(1),
        table_contiguous.size(1),
        cache.size(0) * cache.size(1),
        channels);
    check_musa_kernel_launch("V4.1 paged gather");
  };
  if (!visible_contiguous.defined()) {
    if (table_contiguous.scalar_type() == torch::kInt32) {
      launch(static_cast<const int32_t*>(table_contiguous.data_ptr()),
             static_cast<const int64_t*>(nullptr));
    } else {
      launch(static_cast<const int64_t*>(table_contiguous.data_ptr()),
             static_cast<const int64_t*>(nullptr));
    }
  } else if (table_contiguous.scalar_type() == torch::kInt32) {
    if (visible_contiguous.scalar_type() == torch::kInt32) {
      launch(static_cast<const int32_t*>(table_contiguous.data_ptr()),
             static_cast<const int32_t*>(visible_contiguous.data_ptr()));
    } else {
      launch(static_cast<const int32_t*>(table_contiguous.data_ptr()),
             static_cast<const int64_t*>(visible_contiguous.data_ptr()));
    }
  } else {
    if (visible_contiguous.scalar_type() == torch::kInt32) {
      launch(static_cast<const int64_t*>(table_contiguous.data_ptr()),
             static_cast<const int32_t*>(visible_contiguous.data_ptr()));
    } else {
      launch(static_cast<const int64_t*>(table_contiguous.data_ptr()),
             static_cast<const int64_t*>(visible_contiguous.data_ptr()));
    }
  }
  return output;
}

torch::Tensor deepseek_v41_paged_ring_read(const torch::Tensor& cache,
                                           const torch::Tensor& table,
                                           int64_t previous,
                                           int64_t window) {
  CHECK(cache.defined() && table.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(cache.device(), table.device());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(cache.dim(), 3);
  CHECK(cache.is_contiguous());
  CHECK_GT(cache.size(0), 0);
  CHECK_GT(cache.size(1), 0);
  CHECK_GT(cache.size(2), 0);
  CHECK_EQ(table.dim(), 2);
  CHECK_EQ(table.size(0), 1);
  CHECK_GT(table.size(1), 0);
  CHECK(table.scalar_type() == torch::kInt32 ||
        table.scalar_type() == torch::kInt64);
  CHECK_GE(window, 0);
  CHECK_GT(cache.size(0) * cache.size(1), 0);
  torch::DeviceGuard guard(cache.device());
  torch::Tensor output = torch::empty({window, cache.size(2)}, cache.options());
  if (window == 0) {
    return output;
  }
  const torch::Tensor table_contiguous = table.contiguous();
  const int64_t channels = cache.size(2);
  const dim3 grid(static_cast<uint32_t>(window),
                  static_cast<uint32_t>(column_blocks_of(channels)));
  const auto launch = [&](auto* pages) {
    paged_ring_rows<<<grid,
                      kSlotThreads,
                      0,
                      current_musa_stream(cache.device())>>>(
        static_cast<c10::BFloat16*>(output.data_ptr()),
        static_cast<const c10::BFloat16*>(cache.data_ptr()),
        pages,
        previous,
        window,
        cache.size(1),
        table_contiguous.size(1),
        cache.size(0) * cache.size(1),
        channels);
    check_musa_kernel_launch("V4.1 paged ring read");
  };
  if (table_contiguous.scalar_type() == torch::kInt32) {
    launch(static_cast<const int32_t*>(table_contiguous.data_ptr()));
  } else {
    launch(static_cast<const int64_t*>(table_contiguous.data_ptr()));
  }
  return output;
}

}  // namespace xllm::kernel::musa
