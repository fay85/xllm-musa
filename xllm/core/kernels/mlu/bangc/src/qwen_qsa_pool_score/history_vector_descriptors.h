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
// Namespace fragment. The caller has already loaded page IDs into scratch.
template <int32_t Pools, int32_t MaxDim>
__mlu_func__ bool gather_historical_vector_descriptors(bfloat16_t* output,
                                                       float* scratch,
                                                       const PoolScoreParams& p,
                                                       int64_t group_start,
                                                       int32_t dpad,
                                                       int32_t count,
                                                       int32_t pages) {
  static_assert(3 * sizeof(uint64_t) <= MaxDim * sizeof(float),
                "Three descriptor regions must fit the dead squares view");
  const int32_t groups_per_page = p.page_size / p.pool_size;
  // Four pages amortize the vector/Move completion boundaries. Aligned tiles
  // permit a regular page-base expansion, including an inactive last-page tail.
  if (groups_per_page <= 0 || Pools % groups_per_page != 0 ||
      group_start % groups_per_page != 0 || pages < 4 ||
      pages * groups_per_page > Pools || p.cache.stride[0] < 0 ||
      p.cache.stride[2] < 0) {
    return false;
  }
  // Keep the full 64-bit scalar descriptor builder for large cache views.
  if (!p.cache_offsets_fit_uint32) {
    return false;
  }
  const int32_t expanded = pages * groups_per_page;
  const uint64_t page_bytes =
      static_cast<uint64_t>(p.cache.stride[0]) * sizeof(bfloat16_t);
  auto* ids32 = reinterpret_cast<int32_t*>(scratch);
  auto* bases32 =
      reinterpret_cast<uint32_t*>(reinterpret_cast<uint64_t*>(scratch) + Pools);
  auto* offsets32 = reinterpret_cast<uint32_t*>(
      reinterpret_cast<uint64_t*>(scratch) + 2 * Pools);
  if (p.table.int64) {
    // A valid nonnegative ID is bounded by cache extent. Negative int64 IDs
    // need their high-word sign, including values with positive low words.
    auto* signs = reinterpret_cast<int32_t*>(offsets32);
    __memcpy_async(bases32, ids32, 4, NRAM2NRAM, 4, 8, pages - 1);
    __memcpy_async(signs, ids32 + 1, 4, NRAM2NRAM, 4, 8, pages - 1);
    __sync();  // RAW: deinterleaved words -> CP clamp.
    __bang_ge_scalar(signs, signs, int32_t{0}, pages);
    __bang_mul(bases32, bases32, reinterpret_cast<uint32_t*>(signs), pages);
  } else {
    auto* mask = reinterpret_cast<int32_t*>(bases32);
    __bang_ge_scalar(mask, ids32, int32_t{0}, pages);
    __bang_mul(bases32,
               reinterpret_cast<uint32_t*>(ids32),
               reinterpret_cast<uint32_t*>(mask),
               pages);
  }
  __bang_mul_scalar(bases32, bases32, static_cast<uint32_t>(page_bytes), pages);
  __sync();  // RAW CP base -> Move; WAR IDs -> GPR pattern reuse.
  __memcpy_async(offsets32,
                 bases32,
                 4,
                 NRAM2NRAM,
                 4,
                 groups_per_page - 1,
                 groups_per_page * 4,
                 pages - 1,
                 0,
                 groups_per_page - 1,
                 4,
                 pages - 1);
  auto* pattern = reinterpret_cast<uint32_t*>(scratch);
  for (int32_t row = 0; row < groups_per_page; ++row) {
    const int64_t within = int64_t{row + 1} * p.pool_size - 1;
    pattern[row] = static_cast<uint32_t>((within * p.cache.stride[2] + p.dim) *
                                         sizeof(bfloat16_t));
  }
  __sync();  // RAW Move/GPR -> CP cycle add.
  __bang_cycle_add(offsets32, offsets32, pattern, expanded, groups_per_page);
  __sync();  // RAW CP descriptor -> IO gather.
  __gather(output,
           p.cache.data,
           offsets32,
           p.dim * sizeof(bfloat16_t),
           GDRAM2NRAM,
           dpad * sizeof(bfloat16_t),
           count);
  __sync();  // RAW/WAR: K and all descriptor views ready for score reuse.
  return true;
}
