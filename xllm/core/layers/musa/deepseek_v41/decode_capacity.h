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
                                               bool enable_41216 = false) {
  if (length <= 0) {
    return 0;
  }
  if (length <= 512) {
    return 512;
  }
  if (length <= 4096) {
    return middle && length <= 3072 ? 3072 : 4096;
  }
  // 20000 input + 1024 output + up to six verification rows; aligned for
  // both compressed-cache ratios and 128-row physical pages.
  if (long_context && length <= 21504) {
    return 21504;
  }
  // 32k+1k+6 <= 33792 (264*128); 34816 (272*128); 41216 (322*128) covers 40k.
  if (enable_41216 && length <= 33792) {
    return 33792;
  }
  if (enable_41216 && length <= 34816) {
    return 34816;
  }
  return enable_41216 && length <= 41216 ? 41216 : 0;
}

}  // namespace xllm::layer
