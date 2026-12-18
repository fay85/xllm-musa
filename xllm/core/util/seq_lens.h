/* Copyright 2026 The xLLM Authors.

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

#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include "core/util/slice.h"

namespace xllm::util {

inline std::vector<int32_t> query_start_loc(const Slice<int32_t>& lengths) {
  std::vector<int32_t> offsets(lengths.size() + 1);
  std::partial_sum(lengths.begin(), lengths.end(), offsets.begin() + 1);
  return offsets;
}

inline int32_t kv_page_count(int32_t kv_seq_len, int32_t block_size) {
  return (std::max(/*a=*/kv_seq_len, /*b=*/1) - 1) / block_size + 1;
}

inline int32_t kv_last_page_len(int32_t kv_seq_len, int32_t block_size) {
  return (std::max(/*a=*/kv_seq_len, /*b=*/1) - 1) % block_size + 1;
}

inline int64_t verify_block_table_capacity(int64_t max_positions,
                                           int64_t block_size) {
  CHECK_GT(max_positions, 0);
  CHECK_GT(block_size, 0);
  return (max_positions - 1) / block_size + 2;
}

}  // namespace xllm::util
