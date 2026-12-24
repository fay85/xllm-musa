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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <vector>

#include "framework/block/block.h"
#include "util/hash_util.h"

namespace xllm {

struct StorageProbeKey final {
  BlockType block_type = BlockType::KV;
  XXH3Key hash_key{};
  bool pinned = false;
};

struct StorageProbeKeys final {
  std::vector<XXH3Key> hash_keys;
  // Empty means no keys are pinned; otherwise matches hash_keys.size().
  std::vector<uint8_t> pinned;
};

class StorageProbeRequest final {
 public:
  bool valid() const {
    const auto kv_it = keys.find(BlockType::KV);
    if (kv_it == keys.end() || kv_it->second.hash_keys.empty() ||
        !kv_it->second.pinned.empty()) {
      return false;
    }
    const size_t kv = kv_it->second.hash_keys.size();
    for (const auto& [block_type, group] : keys) {
      if (block_type != BlockType::KV && block_type != BlockType::LINEAR &&
          block_type != BlockType::SWA) {
        return false;
      }
      if (group.hash_keys.empty() ||
          (!group.pinned.empty() &&
           group.pinned.size() != group.hash_keys.size())) {
        return false;
      }
    }
    const size_t count = boundaries.size();
    const size_t linear = block_count(BlockType::LINEAR);
    const size_t swa = block_count(BlockType::SWA);
    const bool has_aux = linear > 0 || swa > 0;
    if ((count == 0) == has_aux) {
      return false;
    }
    if (count > 0 &&
        (boundaries.front() == 0 || boundaries.back() > kv ||
         std::adjacent_find(boundaries.begin(),
                            boundaries.end(),
                            std::greater_equal<>()) != boundaries.end())) {
      return false;
    }
    if (linear > 0 && linear != count) {
      return false;
    }
    if ((swa > 0) != (swa_width > 0) || (swa_width > 0) != (swa_stride > 0)) {
      return false;
    }
    if (swa > 0 && swa_width + (count - 1) * swa_stride != swa) {
      return false;
    }
    return true;
  }

  size_t block_count(BlockType block_type) const {
    const auto it = keys.find(block_type);
    return it == keys.end() ? 0 : it->second.hash_keys.size();
  }

  bool is_pinned(BlockType block_type, size_t index) const {
    const auto it = keys.find(block_type);
    return it != keys.end() && index < it->second.pinned.size() &&
           it->second.pinned[index] != 0;
  }

  std::map<BlockType, size_t> expected_hit_counts() const {
    std::map<BlockType, size_t> expected;
    for (const auto& [block_type, group] : keys) {
      expected.emplace(block_type, group.hash_keys.size());
    }
    return expected;
  }

  std::map<BlockType, StorageProbeKeys> keys;
  std::vector<uint32_t> boundaries;
  size_t swa_width = 0;
  size_t swa_stride = 0;
};

struct StorageProbeResult final {
  std::map<BlockType, std::vector<uint8_t>> hits;
};

}  // namespace xllm
