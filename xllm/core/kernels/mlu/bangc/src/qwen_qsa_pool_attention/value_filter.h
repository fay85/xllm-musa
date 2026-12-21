/* Copyright (C) 2019-2025 Cambricon, Inc.
 * Copyright 2026 The xLLM Authors.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#pragma once

// Copied from the frozen baseline value_filter.h (runtime-width variant).
// Input [Keys,Features] row-major -> WRAM filter [Features,Keys]; the
// translation unit and the convolution consumer use walign16.

// Runtime width is an internal padded descriptor: a positive multiple of64.
// The native transpose+reshape equivalence was checked at64/128/256/512.
template <int32_t Features>
__mlu_func__ void transpose_value_filter_runtime(bfloat16_t* destination,
                                                 const bfloat16_t* source,
                                                 int32_t keys) {
  constexpr int32_t kLineBytes = 64;
  constexpr int32_t kTileElements = kLineBytes / sizeof(bfloat16_t);
  constexpr int32_t kLogicalLanes = 64;
  constexpr int32_t kLaneMaps = 16;
  constexpr int32_t kLanesPerMap = kLogicalLanes / kLaneMaps;
  const int32_t bank_stride_bytes = __wram_size__ / kLaneMaps;
  static_assert(Features % kLogicalLanes == 0,
                "Aligned BF16 transpose requires whole Move and WRAM tiles");
  asm volatile(
      "trans.tiling.async.wram.nram.b16 [%[dst]], [%[src]], "
      "%[line], %[tile], %[src_row], 1, 0, %[lane_tiles], %[line], "
      "%[feature_tiles], %[src_features], %[key_tiles], %[src_keys], "
      "%[line], %[lanes_per_map], %[dst_row], %[map_tiles], %[bank_stride], "
      "%[lane_tiles], %[dst_lanes], %[feature_tiles], %[dst_features], "
      "%[key_tiles], %[line];\n\t"
      :
      : [dst] "r"(destination),
        [src] "r"(source),
        [line] "i"(kLineBytes),
        [tile] "i"(kTileElements),
        [src_row] "i"(Features * sizeof(bfloat16_t)),
        [lane_tiles] "i"(kLogicalLanes / kTileElements),
        [feature_tiles] "i"(Features / kLogicalLanes),
        [src_features] "i"(kLogicalLanes * sizeof(bfloat16_t)),
        [key_tiles] "r"(keys / kTileElements),
        [src_keys] "i"(kTileElements * Features * sizeof(bfloat16_t)),
        [lanes_per_map] "i"(kLanesPerMap),
        [dst_row] "r"(keys * sizeof(bfloat16_t)),
        [map_tiles] "i"(kTileElements / kLanesPerMap),
        [bank_stride] "r"(bank_stride_bytes),
        [dst_lanes] "r"(kTileElements / kLanesPerMap * bank_stride_bytes),
        [dst_features] "r"(keys * sizeof(bfloat16_t) * kLanesPerMap));
}
