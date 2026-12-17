// Copyright 2026 The xLLM Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace xllm::layer {

// Only for the C1 static decoder. Zero means the selected bucket set does not
// support this length; callers must select eager before mutating cache state.
// Length already includes every verification row, not just committed tokens.
constexpr int64_t deepseek_v41_decode_capacity(int64_t length,
                                               bool middle,
                                               bool long_context = false,
                                               bool enable_41216 = false,
                                               bool enable_long_buckets = false,
                                               bool skip_33k_micro = false) {
  if (length <= 0) {
    return 0;
  }
  if (length <= 512) {
    return 512;
  }
  if (length <= 4096) {
    return middle && length <= 3072 ? 3072 : 4096;
  }
  // Wave 5C-OPT3: Tighter buckets (12288, 21504, 24576, 33792) aligned to 128.
  if (long_context && length <= 12288) {
    return 12288;
  }
  if (long_context && length <= 16384) {
    return 16384;
  }
  if (long_context && length <= 21504) {
    return 21504;
  }
  if (long_context && enable_41216 && length <= 24576) {
    return 24576;
  }
  if (long_context && enable_41216 && length <= 28672) {
    return 28672;
  }
  // W6J-4: 32768 (committed=16384 <= 2048*8) keeps 100% of <=32K requests cand_all_fit!
  if (long_context && enable_41216 && length <= 32768) {
    return 32768;
  }
  // 32k+1k+6 <= 33792 (264*128); 34816 (272*128); 41216 (322*128) covers 40k.
  if (!skip_33k_micro) {
    if (enable_41216 && length <= 33792) {
      return 33792;
    }
    if (enable_41216 && length <= 34816) {
      return 34816;
    }
  }
  if (enable_41216 && length <= 41216) {
    return 41216;
  }
  if (enable_41216 && enable_long_buckets) {
    // Lazy 128-aligned long buckets (>41K) to avoid eager-decode fallback
    // on long-tail contexts while keeping zero startup precapture cost.
    if (length <= 65536) {
      return 65536;
    }
    if (length <= 114688) {
      return 114688;
    }
    if (length <= 163840) {
      return 163840;
    }
  }
  return 0;
}

}  // namespace xllm::layer
