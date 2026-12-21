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
// Included inside the implementation namespace.

template <int32_t Rows, int32_t Pools>
__mlu_func__ bool apply_affine_causal_mask(float* scores,
                                           float* mask_scratch,
                                           float* metadata,
                                           int32_t row_count,
                                           int32_t pool_size,
                                           int64_t group_start,
                                           int64_t first_visibility) {
  // Only this bounded command-count range amortizes construction. The caller
  // proves exact FP32 integer conversion and a partially visible score tile.
  if (row_count < 8 || pool_size > Pools / 8) {
    return false;
  }
  static_assert(2 * Pools + 2 * Rows + 1 <= 3 * Rows,
                "Metadata must hold the complete reusable mask pattern");
  // A min/max range alone does not prove causal order. Check every adjacent
  // difference before replacing the original per-row visibility semantics.
  __bang_sub(metadata + Rows, metadata + 1, metadata, row_count - 1);
  __bang_add_scalar(metadata + Rows, metadata + Rows, -1.0f, row_count - 1);
  __bang_abs(metadata + Rows, metadata + Rows, row_count - 1);
  __bang_maxpool(metadata + 2 * Rows,
                 metadata + Rows,
                 1,
                 1,
                 row_count - 1,
                 1,
                 row_count - 1,
                 1,
                 1);
  if (metadata[2 * Rows] != 0.0f) {
    return false;
  }

  // For residue r, complete(r+j*pool_size) advances by exactly j. A negative
  // source stride therefore expands one pattern into all rows of that residue.
  // Its two margins cover both initially invisible and finally visible rows.
  // The original visibility values are dead after the affine proof above.
  const int32_t radius = (row_count + pool_size - 1) / pool_size;
  const int32_t zeros = Pools + radius;
  const int32_t pattern_count = 2 * zeros + 1;
  auto* pattern = reinterpret_cast<int32_t*>(metadata);
  auto* keep_bits = reinterpret_cast<int32_t*>(mask_scratch);
  __bang_write_value(pattern, zeros, int32_t{-1});
  __bang_write_value(pattern + zeros, pattern_count - zeros, int32_t{0});
  for (int32_t residue = 0; residue < pool_size && residue < row_count;
       ++residue) {
    const int32_t count = (row_count - 1 - residue) / pool_size + 1;
    const int64_t valid =
        (first_visibility + residue) / pool_size - group_start;
    __memcpy(keep_bits + residue * Pools,
             pattern + zeros - valid,
             Pools * sizeof(int32_t),
             NRAM2NRAM,
             pool_size * Pools * sizeof(int32_t),
             -static_cast<int32_t>(sizeof(int32_t)),
             count - 1);
  }
  // Bitwise selection implements masked_fill exactly, including visible NaN,
  // signed zero and masked infinities. Adding a floating -inf mask would turn
  // masked +inf into NaN, so it cannot replace these four operations.
  const int32_t elements = row_count * Pools;
  auto* score_bits = reinterpret_cast<int32_t*>(scores);
  constexpr int32_t kNegativeInfinityBits = -8388608;  // IEEE FP32 0xff800000.
  __bang_band(score_bits, score_bits, keep_bits, elements);
  __bang_bnot(keep_bits, keep_bits, elements);
  __bang_band_scalar(keep_bits, keep_bits, kNegativeInfinityBits, elements);
  __bang_bor(score_bits, score_bits, keep_bits, elements);
  return true;
}
