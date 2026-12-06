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

#include "core/kernels/musa/deepseek_v41/deepseek_v41_paged_index.h"
#include "core/kernels/musa/musa_kernel_utils.h"
namespace xllm::kernel::musa {
namespace {

// One block per (row, 128-thread column team). Rows ride grid.x (the 2^31
// axis); column blocks ride grid.y. Every launch therefore keeps at least
// the CTA count of the ATen index ops it replaces (R17/R18 lesson: fusion
// must not reduce parallelism).
constexpr int32_t kSlotThreads = 128;

// torch::floor_divide semantics: round toward negative infinity. The engine
// feeds non-negative positions, but the exact negative-domain behavior
// keeps the fused path bit-identical by construction.
__device__ int64_t floor_div_i64(int64_t value, int64_t divisor) {
  const int64_t quotient = value / divisor;
  const int64_t rest = value % divisor;
  return (rest != 0 && ((rest < 0) != (divisor < 0))) ? quotient - 1
                                                      : quotient;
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
  const int64_t page = static_cast<int64_t>(table[page_column]);
  const int64_t target = page * block_size + in_block;
  if (page_column < 0 || page_column >= table_columns || target < 0 ||
      target >= cache_rows) {
    return;
  }
  const c10::BFloat16* source = values + row * channels;
  c10::BFloat16* destination = cache + target * channels;
  for (int64_t column =
           static_cast<int64_t>(threadIdx.x) +
           static_cast<int64_t>(blockDim.x) * blockIdx.y;
       column < channels;
       column += static_cast<int64_t>(blockDim.x) * gridDim.y) {
    destination[column] = source[column];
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
                                  int64_t cache_rows,
                                  int64_t channels) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t column_base =
      static_cast<int64_t>(threadIdx.x) +
      static_cast<int64_t>(blockDim.x) * blockIdx.y;
  const int64_t column_stride =
      static_cast<int64_t>(blockDim.x) * gridDim.y;
  c10::BFloat16* target = output + row * channels;
  int64_t limit = committed;
  if (visible != nullptr) {
    limit = static_cast<int64_t>(visible[0]);
  }
  if (row >= limit) {
    for (int64_t column = column_base; column < channels;
         column += column_stride) {
      target[column] = c10::BFloat16(0);
    }
    return;
  }
  const int64_t page_column = floor_div_i64(row, block_size);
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
  const int64_t column_base =
      static_cast<int64_t>(threadIdx.x) +
      static_cast<int64_t>(blockDim.x) * blockIdx.y;
  const int64_t column_stride =
      static_cast<int64_t>(blockDim.x) * gridDim.y;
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

// Round 71/72: combined ring read plus row concatenation for the eager
// verify chain. Rows [0, window) reproduce paged_ring_rows exactly (same
// page arithmetic, zero rows before the sequence start); rows [window,
// window + queries) copy current_kv; the compressed tail copies compressed.
// The two torch::cat calls this replaces produced the same bytes in the
// same layout.
//
// Round 72 copy engine: the grid is flat over copy units (one unit per
// thread; grid.x = ceil(total_units / blockDim)) instead of R71's one
// small block per row, and a unit is one 16-byte int4 (8 bf16) whenever
// channels % 8 == 0 and the base pointers are 16-byte aligned — the
// access-width class the aten concat kernels used. R71's 2-byte-per-thread
// row blocks ran at ~60 GB/s; this recovers concat-class bandwidth.
// The scalar fallback (unaligned/odd channels) reproduces the R71 body
// byte-for-byte. Row sources: identical int64 arithmetic, bitwise copies.
template <typename TableType>
__global__ void paged_ring_rows_with_tail(
    c10::BFloat16* __restrict__ output,
    const c10::BFloat16* __restrict__ cache,
    const TableType* __restrict__ table,
    const c10::BFloat16* __restrict__ current,
    const c10::BFloat16* __restrict__ compressed,
    int64_t previous,
    int64_t window,
    int64_t queries,
    int64_t compressed_rows,
    int64_t block_size,
    int64_t table_columns,
    int64_t cache_rows,
    int64_t channels,
    int32_t units_per_row,
    int32_t total_units) {
  // Round 72 v3 copy engine: flat grid-stride loop over copy units so each
  // thread issues several independent 16-byte accesses (ILP), with the
  // unit -> row mapping in 32-bit — the round-1 kernel's per-thread int64
  // division serialized it at ~200 GB/s (cat runs ~425). The mapping is
  // launch arithmetic only; the source resolution below keeps the exact
  // int64 page math and the copies stay bitwise, so the output bytes are
  // identical to round-1, to R71, and to the two aten concatenations.
  const int32_t unit_stride =
      static_cast<int32_t>(blockDim.x) *
      static_cast<int32_t>(gridDim.x);
  for (int32_t unit = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                      static_cast<int32_t>(threadIdx.x);
       unit < total_units; unit += unit_stride) {
    const int32_t row32 = unit / units_per_row;
    const int32_t unit_in_row = unit - row32 * units_per_row;
    const int64_t row = static_cast<int64_t>(row32);
    const bool vectorized =
        static_cast<int64_t>(units_per_row) * 8 == channels;
    const c10::BFloat16* source = nullptr;
    if (row < window) {
      const int64_t position = previous - window + row;
      if (position >= 0) {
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
        source = cache + source_row * channels;
      }
    } else if (row < window + queries) {
      source = current + (row - window) * channels;
    } else {
      source = compressed + (row - window - queries) * channels;
    }
    c10::BFloat16* __restrict__ target = output + row * channels;
    if (vectorized) {
      // 16-byte alignment holds by construction: the wrapper only takes
      // this path when channels % 8 == 0 and every base pointer is 16-byte
      // aligned, so row * channels and unit_in_row * 8 stay 16-byte steps.
      int4 value{0, 0, 0, 0};
      if (source != nullptr) {
        value = *reinterpret_cast<const int4*>(source + unit_in_row * 8);
      }
      *reinterpret_cast<int4*>(target + unit_in_row * 8) = value;
    } else {
      target[unit_in_row] =
          source == nullptr ? c10::BFloat16(0) : source[unit_in_row];
    }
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
    paged_scatter_rows<<<grid, kSlotThreads, 0,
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
    paged_gather_rows<<<grid, kSlotThreads, 0,
                        current_musa_stream(cache.device())>>>(
        static_cast<c10::BFloat16*>(output.data_ptr()),
        static_cast<const c10::BFloat16*>(cache.data_ptr()),
        pages,
        limit,
        committed,
        cache.size(1),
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
  torch::Tensor output =
      torch::empty({window, cache.size(2)}, cache.options());
  if (window == 0) {
    return output;
  }
  const torch::Tensor table_contiguous = table.contiguous();
  const int64_t channels = cache.size(2);
  const dim3 grid(static_cast<uint32_t>(window),
                  static_cast<uint32_t>(column_blocks_of(channels)));
  const auto launch = [&](auto* pages) {
    paged_ring_rows<<<grid, kSlotThreads, 0,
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

torch::Tensor deepseek_v41_paged_ring_read_full(
    const torch::Tensor& cache,
    const torch::Tensor& table,
    int64_t previous,
    int64_t window,
    const torch::Tensor& current,
    const std::optional<torch::Tensor>& compressed) {
  CHECK(cache.defined() && current.defined());
  const int64_t total = window + current.size(0) +
                        (compressed.has_value() ? compressed->size(0) : 0);
  torch::Tensor output =
      torch::empty({total, cache.size(2)}, cache.options());
  if (total != 0) {
    deepseek_v41_paged_ring_read_full_into(
        cache, table, previous, window, current, compressed, output);
  }
  return output;
}

// Round 74 (XLLM_DSV41_VERIFY_DSA_BATCHED): pooled-output variant of the
// ring read above — identical checks and identical launch; the kernel
// writes the same bytes into the caller's [total, channels] slice of the
// pooled rows tensor (only the destination base differs). The batched
// eager verify chain pools every request's rows so the MATE kernel runs
// as one multi-row launch.
void deepseek_v41_paged_ring_read_full_into(
    const torch::Tensor& cache,
    const torch::Tensor& table,
    int64_t previous,
    int64_t window,
    const torch::Tensor& current,
    const std::optional<torch::Tensor>& compressed,
    const torch::Tensor& output) {
  CHECK(cache.defined() && table.defined() && current.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(cache.device(), table.device());
  CHECK_EQ(cache.device(), current.device());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(current.scalar_type(), torch::kBFloat16);
  CHECK_EQ(cache.dim(), 3);
  CHECK_EQ(current.dim(), 2);
  CHECK_GT(current.size(0), 0);
  CHECK_LE(current.size(0), 6);
  CHECK_GT(cache.size(2), 0);
  CHECK_EQ(current.size(1), cache.size(2));
  CHECK(cache.is_contiguous() && current.is_contiguous());
  int64_t compressed_rows = 0;
  const c10::BFloat16* compressed_ptr = nullptr;
  if (compressed.has_value()) {
    CHECK(compressed->defined());
    CHECK_EQ(compressed->device(), cache.device());
    CHECK_EQ(compressed->scalar_type(), torch::kBFloat16);
    CHECK_EQ(compressed->dim(), 2);
    CHECK_EQ(compressed->size(1), cache.size(2));
    CHECK(compressed->is_contiguous());
    compressed_rows = compressed->size(0);
    compressed_ptr =
        static_cast<const c10::BFloat16*>(compressed->data_ptr());
  }
  CHECK_EQ(table.dim(), 2);
  CHECK_EQ(table.size(0), 1);
  CHECK_GT(table.size(1), 0);
  CHECK(table.scalar_type() == torch::kInt32 ||
        table.scalar_type() == torch::kInt64);
  CHECK_GE(window, 0);
  CHECK_GT(cache.size(0) * cache.size(1), 0);
  torch::DeviceGuard guard(cache.device());
  const int64_t queries = current.size(0);
  const int64_t total = window + queries + compressed_rows;
  CHECK_EQ(output.sizes(), torch::IntArrayRef({total, cache.size(2)}));
  CHECK_EQ(output.scalar_type(), cache.scalar_type());
  CHECK_EQ(output.device(), cache.device());
  CHECK(output.is_contiguous());
  if (total == 0) {
    return;
  }
  const torch::Tensor table_contiguous = table.contiguous();
  const int64_t channels = cache.size(2);
  // Round 72: 16-byte vector units when the row stride (channels) is a
  // multiple of 8 elements and every base pointer is 16-byte aligned
  // (fresh torch allocations are; views could in principle break it —
  // the scalar fallback covers that and the census would surface it).
  const auto aligned16 = [](const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15) == 0;
  };
  const bool vectorized =
      (channels % 8) == 0 && aligned16(output.data_ptr()) &&
      aligned16(cache.data_ptr()) && aligned16(current.data_ptr()) &&
      (compressed_ptr == nullptr || aligned16(compressed_ptr));
  const int64_t units_per_row = vectorized ? channels / 8 : channels;
  const int64_t total_units = total * units_per_row;
  CHECK_LT(total_units, (int64_t(1) << 31));
  // Round 72 v3: ~4 units per thread via the kernel's grid-stride loop
  // (several independent 16-byte accesses in flight per thread).
  constexpr int64_t kUnitsPerThread = 4;
  const int64_t unit_stride = kSlotThreads * kUnitsPerThread;
  const dim3 grid(static_cast<uint32_t>(
      (total_units + unit_stride - 1) / unit_stride));
  const auto launch = [&](const auto* pages) {
    paged_ring_rows_with_tail<<<grid, kSlotThreads, 0,
                                current_musa_stream(cache.device())>>>(
        static_cast<c10::BFloat16*>(output.data_ptr()),
        static_cast<const c10::BFloat16*>(cache.data_ptr()),
        pages,
        static_cast<const c10::BFloat16*>(current.data_ptr()),
        compressed_ptr,
        previous,
        window,
        queries,
        compressed_rows,
        cache.size(1),
        table_contiguous.size(1),
        cache.size(0) * cache.size(1),
        channels,
        static_cast<int32_t>(units_per_row),
        static_cast<int32_t>(total_units));
    check_musa_kernel_launch("V4.1 paged ring read full");
  };
  if (table_contiguous.scalar_type() == torch::kInt32) {
    launch(static_cast<const int32_t*>(table_contiguous.data_ptr()));
  } else {
    launch(static_cast<const int64_t*>(table_contiguous.data_ptr()));
  }
}

namespace {

// Round 30: one int64 fill replaces the ATen arange + scalar-add pair at
// the compressor publish sites. Grid-stride keeps every element covered
// regardless of the count.
__global__ void starts_arange_rows(int64_t* out,
                                   int64_t start,
                                   int64_t count) {
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                   threadIdx.x;
       i < count;
       i += stride) {
    out[i] = start + i;
  }
}

}  // namespace

torch::Tensor deepseek_v41_starts_arange(int64_t count,
                                         int64_t start,
                                         const torch::TensorOptions& options) {
  CHECK_GE(count, 0);
  torch::Tensor out = torch::empty({count}, options);
  if (count == 0) {
    return out;
  }
  constexpr int32_t kThreads = 256;
  const int64_t wanted = (count + kThreads - 1) / kThreads;
  const uint32_t blocks =
      static_cast<uint32_t>(std::min<int64_t>(wanted, 2048));
  starts_arange_rows<<<blocks, kThreads, 0,
                       current_musa_stream(out.device())>>>(
      out.data_ptr<int64_t>(), start, count);
  check_musa_kernel_launch("V4.1 starts arange fill");
  return out;
}

}  // namespace xllm::kernel::musa
