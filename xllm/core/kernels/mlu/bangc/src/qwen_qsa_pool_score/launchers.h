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

#include "kernels/mlu/bangc/src/common/qsa_types.h"

namespace xllm::kernel::mlu::bangc {
struct PoolScoreParams {
  View query;
  View cache;
  View table;
  View offsets;
  View visible;
  View commit_bounds;
  const float* norm_weight;
  float* scores;
  int64_t batch;
  int64_t max_queries;
  int64_t groups;
  int32_t heads;
  int32_t dim;
  int32_t rotary_dim;
  int32_t pool_size;
  // log2(pool_size) for powers of two; -1 keeps general integer division.
  int32_t pool_shift;
  int32_t page_size;
  int32_t query_tile;
  float eps;
  bool commit_summaries;
  // Caller guarantees all groups before commit_begin have valid BF16 summaries.
  bool historical_summaries;
  // Proven from cache shape/strides on Host; never inferred from page-ID casts.
  bool cache_offsets_fit_uint32;
};

// Single-token decode uses the score kernel's paged cache contract. The
// visible view becomes an output. Offsets and commit bounds are derived in
// NRAM from the device-resident valid prefix and cumulative KV lengths.
inline constexpr int32_t kDecodeIndexerMaxBatch = 128;
inline constexpr int32_t kDecodeIndexerTopK = 512;
inline constexpr int32_t kDecodeIndexerMaxGroups = 8192;  // Exclusive.

struct DecodeIndexerParams : PoolScoreParams {
  const int32_t* kv_cu_lens;
  const int32_t* valid;
  int32_t* ids;
};

void launch_qwen_qsa_decode_indexer(cnrtQueue_t queue,
                                    const DecodeIndexerParams& params);

// With tail_shards == 0, every owner uses query_shards. Otherwise complete
// scheduling waves retain whole Queries and only the final owner wave splits.
struct WideTaskPlan {
  int64_t whole_owners;
  int32_t query_shards;
  int32_t tail_shards;
};

bool try_launch_fast_short_history(cnrtQueue_t queue,
                                   const PoolScoreParams& params,
                                   int32_t hardware_cores,
                                   int32_t cores_per_cluster,
                                   int32_t nram_bytes,
                                   int32_t wram_bytes);

void launch_pool_score(cnrtQueue_t queue,
                       const PoolScoreParams& params,
                       int32_t hardware_cores,
                       int32_t cores_per_cluster,
                       int32_t sram_bytes,
                       int32_t nram_bytes,
                       int32_t wram_bytes);

void launch_qsa_uniform_metadata(cnrtQueue_t queue,
                                 const int32_t* kv,
                                 const int32_t* valid,
                                 int64_t slots,
                                 int64_t capacity,
                                 int64_t groups,
                                 int64_t span,
                                 int64_t score_span,
                                 int32_t pool,
                                 int32_t* visible,
                                 int32_t* offsets,
                                 int32_t* bounds);

void launch_qsa_ragged_metadata(cnrtQueue_t queue,
                                const int32_t* kv,
                                const int32_t* valid,
                                int64_t slots,
                                int64_t capacity,
                                int64_t groups,
                                const int32_t* qo,
                                const int32_t* go,
                                int32_t pool,
                                int32_t* visible,
                                int32_t* offsets,
                                int32_t* bounds);
}  // namespace xllm::kernel::mlu::bangc
