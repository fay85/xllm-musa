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
#pragma once
#include <cnrt.h>

#include <cstdint>
#include <numeric>

namespace xllm::kernel::mlu::bangc {
// Joint K/V run gathers require every supported pool to divide both
// compiled tile widths. Other pools retain the generic BangC path.
inline constexpr int32_t kFastSmallKeyTile = 128;
inline constexpr int32_t kFastLargeKeyTile = 192;
// One minimum BF16 matrix key block avoids padding short cache histories
// to the long-history tiles. Host dispatch bounds the full table extent.
inline constexpr int32_t kFastCompactKeyTile = 64;
inline constexpr int32_t kFastPoolAlignment =
    std::gcd(std::gcd(kFastSmallKeyTile, kFastLargeKeyTile),
             kFastCompactKeyTile);

// Non-owning device pointer. Strides are in elements; data includes the
// storage offset.
struct QsaView {
  void* data;
  int64_t stride[4];
};

// Metadata is int32: visible [N], table [requests, T], optional ids [N, K].
// Selection is the original QSA pool expansion; the expanded slot matrix is
// never materialized.
struct QsaFusedArgs {
  QsaView query;
  QsaView gate;
  QsaView key;
  QsaView value;
  QsaView ids;
  QsaView visible;
  QsaView table;
  int64_t rows;
  int64_t table_columns;
  int32_t heads;
  int32_t kv_heads;
  int32_t dim;
  int32_t span;
  int32_t cohort_rows;  // shared kernel query cohort; zero keeps whole request
  int32_t page_shift;   // log2(block_size); block_size == cache page size
  int32_t pool_shift;   // log2(pool_size)
  int32_t candidates;   // token_budget / pool_size
  int32_t id_columns;   // K; zero without ids
  int32_t parts;        // per-owner key partitions of the fast kernel
  int32_t kv_joint;     // K and V spans share one 32-bit offset base
  // Fast-kernel K/V run offsets count 2^offset_shift bytes. Nonzero only past
  // 32-bit byte spans; the kernel then gathers with 64-bit byte offsets and
  // kv_joint is zero.
  int32_t offset_shift;
  float scale_log2;
  int32_t launch_cores;
  int32_t cluster_cores;
  cnrtFunctionType_t union_type;
};

// Contiguous cache tokens, cache spans of at most 2^32 offset units, a 32-bit
// table byte span and at most 16 query heads per KV head. dim is padded to a
// multiple of 64 internally.
void launch_fast(cnrtQueue_t queue,
                 const QsaFusedArgs& args,
                 void* output,
                 float* scratch);

// Dense one-page cohorts use at most 32 query-head rows and 64 key slots.
inline constexpr int32_t kTinyQueryRows = 4;
inline constexpr int32_t kTinyQueryHeadCapacity = 32;
inline constexpr int32_t kTinyTokenCapacity = 64;
void launch_tiny_dense(cnrtQueue_t queue,
                       const QsaFusedArgs& args,
                       void* output);

// Request-union kernel: at most 16 rows per cohort, pool size 4..16,
// joint K/V addressing, contiguous query features and ids. Scratch holds
// rows * kv_heads * parts states. The older geometry has 64 column slots.
// Long histories use a wider cohort to amortize union preparation and K/V
// reads; the older geometry remains available for the shorter history range.
inline constexpr int32_t kSharedLongQueryRows = 16;
inline constexpr int32_t kSharedLongColumnCapacity = 96;
inline constexpr int32_t kSharedLongPassKeys = 128;
void launch_shared(cnrtQueue_t queue,
                   const QsaFusedArgs& args,
                   void* output,
                   float* scratch);

// Arbitrary nonnegative strides and wide (>4 GiB) addressing.
void launch_generic(cnrtQueue_t queue, const QsaFusedArgs& args, void* output);
}  // namespace xllm::kernel::mlu::bangc
