/* Copyright 2025-2026 The xLLM Authors.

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

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace xllm {

int64_t get_swa_blocks_per_seq(int64_t window_size, int64_t block_size);

inline size_t swa_tail_blocks(size_t available_blocks,
                              size_t blocks_per_window) {
  return std::min(available_blocks, blocks_per_window);
}

// Both prefetch and metadata-only routing must leave one token for forward
// and must never request a partial logical KV allocation unit.
inline size_t store_prefetch_target_tokens(size_t input_tokens, size_t unit) {
  return input_tokens == 0 ? 0 : (input_tokens - 1) / unit * unit;
}

}  // namespace xllm
