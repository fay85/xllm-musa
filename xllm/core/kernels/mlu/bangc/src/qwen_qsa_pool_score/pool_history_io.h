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

// Copyright 2026 The xLLM Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0.
// Included after the shared paged-cache IO definitions.
// clang-format off
#include "kernels/mlu/bangc/src/qwen_qsa_pool_score/history_vector_descriptors.h"
// clang-format on
template <int32_t Pools, int32_t MaxDim>
__mlu_func__ void load_historical_cache_groups(bfloat16_t* output,
                                               float* scratch,
                                               const PoolScoreParams& p,
                                               int64_t request,
                                               int64_t group_start,
                                               int32_t dpad,
                                               int32_t count) {
  if (count == 0) {
    return;
  }
  const int32_t integer_bytes =
      p.table.int64 ? sizeof(int64_t) : sizeof(int32_t);
  const int64_t first_logical = (group_start + 1) * p.pool_size - 1;
  // The descriptor DMA has signed 32-bit source strides. Keep the original
  // general loader for unsupported feature/table layouts, without a Torch path.
  if (p.cache.stride[3] != 1 || p.pool_size <= 0 ||
      p.page_size % p.pool_size != 0 || p.table.stride[1] <= 0 ||
      p.table.stride[1] > INT32_MAX / integer_bytes) {
    load_cache_groups(
        output, p, request, first_logical, p.dim, p.dim, dpad, count);
    return;
  }
  // Norm/RoPE have finished, so this FP32 view is dead. Reserve one uint64
  // page-ID region and one uint64 byte-offset region in the existing scratch.
  static_assert(2 * sizeof(uint64_t) <= MaxDim * sizeof(float),
                "Historical gather descriptors must fit the dead FP32 view");
  auto* page_ids32 = reinterpret_cast<int32_t*>(scratch);
  auto* page_ids64 = reinterpret_cast<int64_t*>(scratch);
  auto* offsets = reinterpret_cast<uint64_t*>(scratch) + Pools;
  const int64_t first_page = first_logical / p.page_size;
  const int64_t last_logical = (group_start + count) * p.pool_size - 1;
  const int32_t pages =
      static_cast<int32_t>(last_logical / p.page_size - first_page + 1);
  const int64_t table_offset =
      request * p.table.stride[0] + first_page * p.table.stride[1];
  __memcpy(
      scratch,
      static_cast<const char*>(p.table.data) + table_offset * integer_bytes,
      integer_bytes,
      GDRAM2NRAM,
      integer_bytes,
      p.table.stride[1] * integer_bytes,
      pages - 1);
  __sync();  // RAW: descriptor DMA -> NRAM page-ID scalar reads.
  if (gather_historical_vector_descriptors<Pools, MaxDim>(
          output, scratch, p, group_start, dpad, count, pages)) {
    return;
  }
  const uint64_t group_stride = static_cast<uint64_t>(p.pool_size) *
                                p.cache.stride[2] * sizeof(bfloat16_t);
  for (int32_t first = 0; first < count;) {
    const int64_t logical = (group_start + first + 1) * p.pool_size - 1;
    const int64_t page_index = logical / p.page_size - first_page;
    const int64_t physical = std::max<int64_t>(
        0, p.table.int64 ? page_ids64[page_index] : page_ids32[page_index]);
    const int32_t within = logical % p.page_size;
    const int32_t run =
        std::min(count - first, (p.page_size - 1 - within) / p.pool_size + 1);
    const uint64_t begin =
        (static_cast<uint64_t>(physical) * p.cache.stride[0] +
         int64_t{within} * p.cache.stride[2] + p.dim) *
        sizeof(bfloat16_t);
    for (int32_t row = 0; row < run; ++row) {
      offsets[first + row] = begin + row * group_stride;
    }
    first += run;
  }
  __sync();  // RAW: GPR writes of offsets -> IO gather descriptor reads.
  __gather(output,
           p.cache.data,
           offsets,
           p.dim * sizeof(bfloat16_t),
           GDRAM2NRAM,
           dpad * sizeof(bfloat16_t),
           count);
  __sync();  // RAW/WAR: K is ready and both descriptor regions can be reused.
}
