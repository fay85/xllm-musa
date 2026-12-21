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
// Included after the shared paged-cache helpers inside the implementation
// namespace.

// Read consecutive raw token rows, stopping each DMA at a physical-page edge.
// Auxiliary/cache-summary features are never over-read, including slots that
// other pool owners may update concurrently.
__mlu_func__ void load_cache_tokens(bfloat16_t* output,
                                    const PoolScoreParams& p,
                                    int64_t request,
                                    int64_t first_logical,
                                    int32_t output_stride,
                                    int32_t count) {
  for (int32_t first = 0; first < count;) {
    const int64_t logical = first_logical + first;
    const int32_t run =
        std::min<int64_t>(count - first, p.page_size - logical % p.page_size);
    const int64_t offset = cache_offset(p, request, logical);
    if (p.cache.stride[3] == 1 &&
        p.cache.stride[2] <= INT32_MAX / sizeof(bfloat16_t)) {
      __memcpy(output + first * output_stride,
               static_cast<const bfloat16_t*>(p.cache.data) + offset,
               p.dim * sizeof(bfloat16_t),
               GDRAM2NRAM,
               output_stride * sizeof(bfloat16_t),
               p.cache.stride[2] * sizeof(bfloat16_t),
               run - 1);
    } else {
      for (int32_t row = 0; row < run; ++row) {
        load_bf16(output + (first + row) * output_stride,
                  p.cache,
                  offset + int64_t{row} * p.cache.stride[2],
                  p.cache.stride[3],
                  p.dim);
      }
    }
    first += run;
  }
}

template <int32_t Pools, int32_t MaxDim>
__mlu_func__ void accumulate_cache_groups(bfloat16_t* raw_bf,
                                          bfloat16_t* staging,
                                          float* raw,
                                          float* even,
                                          float* odd,
                                          const PoolScoreParams& p,
                                          int64_t request,
                                          int64_t group_start,
                                          int32_t dpad,
                                          int32_t valid_groups) {
  // The existing RoPE buffer is dead during raw pooling and needs no extra
  // NRAM. Bound each chunk by its actual capacity, including padded columns.
  constexpr int32_t capacity = Pools * 2 * MaxDim;
  const int32_t chunk_pools = static_cast<int32_t>(
      std::min<int64_t>(Pools, capacity / (int64_t{p.pool_size} * dpad)));
  if (chunk_pools == 0) {
    // General large pool ratios retain the original streamed implementation.
    for (int32_t token = 0; token < p.pool_size; ++token) {
      __bang_write_value(raw_bf, Pools * dpad, static_cast<bfloat16_t>(0));
      load_cache_groups(raw_bf,
                        p,
                        request,
                        group_start * p.pool_size + token,
                        0,
                        p.dim,
                        dpad,
                        valid_groups);
      __bang_bfloat162float(raw, raw_bf, Pools * dpad);
      float* accumulator = (token & 1) == 0 ? even : odd;
      __bang_add(accumulator, accumulator, raw, Pools * dpad);
    }
    return;
  }
  for (int32_t first = 0; first < Pools; first += chunk_pools) {
    const int32_t count = std::min(chunk_pools, Pools - first);
    const int32_t valid = std::min(count, std::max(0, valid_groups - first));
    __bang_write_value(
        staging, count * p.pool_size * dpad, static_cast<bfloat16_t>(0));
    load_cache_tokens(staging,
                      p,
                      request,
                      (group_start + first) * p.pool_size,
                      dpad,
                      valid * p.pool_size);
    const int32_t offset = first * dpad;
    // Staging is HWC: [group, token, padded feature]. Reduce the token
    // dimension directly, converting BF16 inputs before the FP32 sum. The
    // public sumpool overloads do not expose this mixed-dtype instruction.
    // Only the summation order changes; the caller retains the FP32 divide
    // and the original BF16 mean rounding before normalization. Odd stays
    // zero, and the large-ratio fallback above retains streamed accumulation.
    asm volatile(
        "pool.sum.nram.precvt.f32.bf16 [%[dst]], [%[src]], %[c], %[h], %[w], "
        "1, %[w], %[w], 1;\n\t"
        :
        : [dst] "r"(even + offset),
          [src] "r"(staging),
          [c] "r"(dpad),
          [h] "r"(count),
          [w] "r"(p.pool_size)
        : "memory");
  }
}

// Jointly fetch group-first raw/RoPE and the remaining raw rows. The two
// streams read exactly the same byte set as the separate paged loaders.
// Dead preparation views hold page IDs and RoPE; no extra NRAM is reserved.
template <int32_t Pools, int32_t MaxDim, bool Expanded = false>
__mlu_func__ bool prepare_cache_groups_joint(bfloat16_t* first_rows,
                                             bfloat16_t* staging,
                                             float* page_scratch,
                                             float* sums,
                                             float* odd,
                                             const PoolScoreParams& p,
                                             int64_t request,
                                             int64_t group_start,
                                             int32_t dpad,
                                             int32_t valid_groups) {
  // Expanded preparation borrows the normalized output and transpose storage
  // while they are dead. It lends [0,2) tiles to group-first rows, [2,6) to raw
  // staging, [6,8) to sums, [8,10) to saved RoPE, and [10,12) to page IDs.
  // A tile here is Pools * MaxDim BF16 bytes, not an additional allocation.
  // The original layout retains one FirstRows tile and two staging tiles.
  constexpr int32_t first_capacity = (Expanded ? 2 : 1) * Pools * MaxDim;
  constexpr int32_t raw_capacity = 2 * first_capacity;
  // The 2D group-first source stride uses a signed 32-bit argument on both
  // supported architectures. General layouts retain the existing loader.
  const int64_t stride_limit =
      INT32_MAX / (std::max<int64_t>(1, p.pool_size) * sizeof(bfloat16_t));
  if (p.pool_size <= 1 || p.page_size % p.pool_size != 0 || p.dim != dpad ||
      p.rotary_dim <= 0 || 2 * p.rotary_dim > p.dim || p.cache.stride[3] != 1 ||
      p.cache.stride[2] < p.dim + 2 * p.rotary_dim ||
      p.cache.stride[2] > stride_limit || p.table.stride[1] <= 0 ||
      p.table.stride[1] > INT32_MAX / sizeof(int64_t)) {
    return false;
  }
  const int32_t width = p.dim + 2 * p.rotary_dim;
  const int32_t chunk = static_cast<int32_t>(std::min<int64_t>(
      Pools,
      std::min<int64_t>(first_capacity / width,
                        raw_capacity / (int64_t{p.pool_size} * dpad))));
  if (chunk <= 0) {
    return false;
  }
  auto* saved_rope = reinterpret_cast<bfloat16_t*>(odd);
  auto* page_ids32 = reinterpret_cast<int32_t*>(page_scratch);
  auto* page_ids64 = reinterpret_cast<int64_t*>(page_scratch);
  const int64_t first_page = group_start * p.pool_size / p.page_size;
  if (valid_groups > 0) {
    const int64_t last_page =
        ((group_start + valid_groups) * p.pool_size - 1) / p.page_size;
    const int32_t pages = static_cast<int32_t>(last_page - first_page + 1);
    // With pool_size <= page_size and page_size divisible by pool_size,
    // at most Pools+1 page IDs cover this owner, fitting the dead FP32 view.
    const int64_t offset =
        request * p.table.stride[0] + first_page * p.table.stride[1];
    if (p.table.int64) {
      __memcpy(page_ids64,
               static_cast<const int64_t*>(p.table.data) + offset,
               sizeof(int64_t),
               GDRAM2NRAM,
               sizeof(int64_t),
               p.table.stride[1] * sizeof(int64_t),
               pages - 1);
    } else {
      __memcpy(page_ids32,
               static_cast<const int32_t*>(p.table.data) + offset,
               sizeof(int32_t),
               GDRAM2NRAM,
               sizeof(int32_t),
               p.table.stride[1] * sizeof(int32_t),
               pages - 1);
    }
  }
  // The caller initialized odd to zero. Its BF16 alias stores only the
  // valid RoPE rows until raw staging is dead and can hold the final RoPE.
  for (int32_t begin = 0; begin < valid_groups; begin += chunk) {
    const int32_t count = std::min(chunk, valid_groups - begin);
    for (int32_t first = 0; first < count;) {
      const int64_t logical = (group_start + begin + first) * p.pool_size;
      const int64_t page_index = logical / p.page_size - first_page;
      const int64_t physical = std::max<int64_t>(
          0, p.table.int64 ? page_ids64[page_index] : page_ids32[page_index]);
      const int32_t within = logical % p.page_size;
      const int32_t run =
          std::min(count - first, (p.page_size - within) / p.pool_size);
      const auto* source = static_cast<const bfloat16_t*>(p.cache.data) +
                           physical * p.cache.stride[0] +
                           within * p.cache.stride[2];
      __memcpy_io1_async(first_rows + first * width,
                         source,
                         width * sizeof(bfloat16_t),
                         GDRAM2NRAM,
                         width * sizeof(bfloat16_t),
                         p.pool_size * p.cache.stride[2] * sizeof(bfloat16_t),
                         run - 1);
      __memcpy_io0_async(staging + (first * p.pool_size + 1) * dpad,
                         source + p.cache.stride[2],
                         p.dim * sizeof(bfloat16_t),
                         GDRAM2NRAM,
                         dpad * sizeof(bfloat16_t),
                         p.pool_size - 2,
                         p.pool_size * dpad * sizeof(bfloat16_t),
                         run - 1,
                         p.cache.stride[2] * sizeof(bfloat16_t),
                         p.pool_size - 2,
                         p.pool_size * p.cache.stride[2] * sizeof(bfloat16_t),
                         run - 1);
      first += run;
    }
    __sync();  // RAW: IO0/IO1 -> Move/Compute.
    __memcpy(staging,
             first_rows,
             p.dim * sizeof(bfloat16_t),
             NRAM2NRAM,
             p.pool_size * dpad * sizeof(bfloat16_t),
             width * sizeof(bfloat16_t),
             count - 1);
    __memcpy(saved_rope + begin * 2 * p.rotary_dim,
             first_rows + p.dim,
             2 * p.rotary_dim * sizeof(bfloat16_t),
             NRAM2NRAM,
             2 * p.rotary_dim * sizeof(bfloat16_t),
             width * sizeof(bfloat16_t),
             count - 1);
    __sync();  // RAW: Move -> pool.precvt.
    asm volatile(
        "pool.sum.nram.precvt.f32.bf16 [%[dst]], [%[src]], %[c], %[h], %[w], "
        "1, %[w], %[w], 1;\n\t"
        :
        : [dst] "r"(sums + begin * dpad),
          [src] "r"(staging),
          [c] "r"(dpad),
          [h] "r"(count),
          [w] "r"(p.pool_size)
        : "memory");
    __sync();  // WAR: finish readers before the next chunk overwrites staging.
  }
  __sync();  // Also covers the caller zero fill when valid_groups is zero.
  __memcpy(staging,
           saved_rope,
           Pools * 2 * p.rotary_dim * sizeof(bfloat16_t),
           NRAM2NRAM);
  __sync();  // WAR: finish the saved RoPE read before restoring odd's role.
  __bang_write_value(odd, Pools * dpad, 0.0f);
  return true;
}

// Commit only newly closed summaries. A run within one physical page has
// regular destination spacing even when adjacent logical pages are shuffled.
__mlu_func__ void commit_cache_summaries(const PoolScoreParams& p,
                                         const bfloat16_t* pooled,
                                         int64_t request,
                                         int64_t group_start,
                                         int32_t group_count,
                                         int64_t commit_begin,
                                         int64_t complete_end,
                                         int32_t dpad) {
  int64_t group = std::max(group_start, commit_begin);
  const int64_t end = std::min(group_start + group_count, complete_end);
  if (group >= end) {
    return;
  }
  // Bound the multiplication before forming the byte stride. The generic
  // feature-wise path retains arbitrary supported positive cache strides.
  const int64_t token_stride_limit =
      UINT32_MAX / (static_cast<int64_t>(p.pool_size) * sizeof(bfloat16_t));
  const bool stride_fits =
      p.cache.stride[2] > 0 && p.cache.stride[2] <= token_stride_limit;
  const int64_t destination_stride =
      stride_fits ? p.pool_size * p.cache.stride[2] * sizeof(bfloat16_t) : 0;
  const bool batched = p.cache.stride[3] == 1 &&
                       destination_stride >= p.dim * sizeof(bfloat16_t);
  while (group < end) {
    const int64_t logical = (group + 1) * p.pool_size - 1;
    const int64_t closing = cache_offset(p, request, logical);
    auto* output = static_cast<bfloat16_t*>(p.cache.data) + closing +
                   p.dim * p.cache.stride[3];
    const auto* source = pooled + (group - group_start) * dpad;
    if (batched) {
      const int64_t slots = p.page_size - logical % p.page_size;
      const int32_t count = static_cast<int32_t>(
          std::min(end - group, 1 + (slots - 1) / p.pool_size));
      __memcpy(output,
               source,
               p.dim * sizeof(bfloat16_t),
               NRAM2GDRAM,
               static_cast<uint32_t>(destination_stride),
               dpad * sizeof(bfloat16_t),
               count - 1);
      group += count;
    } else {
      if (p.cache.stride[3] == 1) {
        __memcpy(output, source, p.dim * sizeof(bfloat16_t), NRAM2GDRAM);
      } else {
        for (int32_t feature = 0; feature < p.dim; ++feature) {
          __memcpy(output + feature * p.cache.stride[3],
                   source + feature,
                   sizeof(bfloat16_t),
                   NRAM2GDRAM);
        }
      }
      ++group;
    }
  }
}
