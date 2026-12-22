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

#include <torch/torch.h>

#include <cstdint>
#include <list>
#include <optional>
#include <unordered_map>
#include <utility>

#include "util/hash_util.h"

namespace xllm {
namespace proto {
class EncoderItemTrace;
}

// Byte-bounded LRU. Single-rank callers can keep referenced storage charged
// without changing Tensor ownership or device allocator behavior.
class EncoderCache final {
 public:
  // The same submitted bytes can be decoded as different modalities.
  using Key = std::pair<XXH3Key, uint32_t>;
  struct KeyHash {
    size_t operator()(const Key& key) const {
      return FixedStringKeyHash{}(key.first) ^ key.second;
    }
  };

  struct Stats {
    uint64_t inserted = 0;
    uint64_t existing = 0;
    uint64_t oversized = 0;
    uint64_t no_space = 0;
    uint64_t evicted = 0;
    uint64_t evicted_bytes = 0;
  };

  const Stats& stats() const { return stats_; }
  size_t used_bytes() const { return current_size_; }
  size_t entries() const { return entries_.size(); }

  explicit EncoderCache(int64_t max_size, bool account_live = true);

  std::optional<torch::Tensor> lookup(const XXH3Key& hash,
                                      uint32_t modality = 0);
  // The caller keeps the output read-only. Views of larger storage are copied
  // so the cache budget counts the bytes kept alive by the entry.
  std::optional<torch::Tensor> insert_read_only(
      const XXH3Key& hash,
      torch::Tensor embedding,
      uint32_t modality = 0,
      proto::EncoderItemTrace* trace = nullptr);

 private:
  using LruList = std::list<Key>;

  struct Entry {
    torch::Tensor tensor;
    int64_t size = 0;
    LruList::iterator lru_it;
  };

  using EntryMap = std::unordered_map<Key, Entry, KeyHash>;

  void touch(EntryMap::iterator it);
  void evict_until_fit(int64_t size);

  Stats stats_;
  const bool account_live_;
  int64_t max_size_ = 0;
  int64_t current_size_ = 0;
  LruList lru_keys_;
  EntryMap entries_;
};

// Stores CTC side outputs independently of the encoder embedding cache.
class MMSideOutputCache final {
 public:
  using SideOutput = std::pair<torch::Tensor, torch::Tensor>;

  explicit MMSideOutputCache(int64_t max_size);
  std::optional<SideOutput> lookup(const XXH3Key& key);
  void insert(const XXH3Key& key, torch::Tensor ids, torch::Tensor conf);
  void clear();

 private:
  using LruList = std::list<XXH3Key>;

  struct Entry {
    SideOutput output;
    int64_t size = 0;
    LruList::iterator lru_it;
  };

  using EntryMap = std::
      unordered_map<XXH3Key, Entry, FixedStringKeyHash, FixedStringKeyEqual>;

  int64_t max_size_ = 0;
  int64_t current_size_ = 0;
  LruList lru_keys_;
  EntryMap entries_;
};

}  // namespace xllm
