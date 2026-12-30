/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <absl/container/flat_hash_map.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#include "core/framework/block/block.h"
#include "core/util/blockingconcurrentqueue.h"
#include "core/util/hash_util.h"

namespace xllm {

// Engine-local prefix-cache records. Identity, contract version, event
// reasons, and RPC failure state are filled by XServiceClient.
enum class PrefixCacheEventKind : int8_t {
  STORED = 1,
  REMOVED = 2,
  CLEARED = 3,
};

struct PrefixCacheEntry {
  XXH3Key hash;
  BlockType type = BlockType::KV;
  uint64_t scope = 0;
};

struct PrefixCacheEvent {
  PrefixCacheEventKind kind = PrefixCacheEventKind::STORED;
  PrefixCacheEntry entry;
};

struct PrefixCacheEvents {
  std::vector<PrefixCacheEvent> events;
  uint64_t commit_version = 0;
  // Covers the backlog observed at the start of this drain.
  bool caught_up = false;
};

struct PrefixCacheSnapshot {
  std::vector<PrefixCacheEntry> entries;
  uint64_t commit_version = 0;
};

// Engine-local event source. Publishers only enqueue. Within each local
// cache_scope (e.g., per-machine host_owner pool merging HBM and Host),
// resident_ deduplicates holders by refcount per (scope, BlockType) under the
// commit lock. Snapshot copies active entries under the same lock. RPC stays
// outside this object.
class PrefixCacheJournal final {
 public:
  static PrefixCacheJournal* instance();

  // The pending queue is unbounded. Publishing stays off until the KV-event
  // consumer starts, so instances that never drain the journal do not retain
  // every insert and eviction.
  void set_publishing_enabled(bool enabled);

  void publish_stored(const XXH3Key& hash, BlockType type, uint64_t scope = 0);
  void publish_removed(const XXH3Key& hash, BlockType type, uint64_t scope = 0);
  void publish_cleared();

  PrefixCacheSnapshot get_snapshot();

  // The adaptive drain may exceed its target, never the caller's hard limit.
  PrefixCacheEvents get_prefixcache_events(size_t max_events,
                                           size_t hard_limit = SIZE_MAX);

  size_t pending_event_count() const {
    return pending_events_.load(std::memory_order_acquire);
  }

 private:
  using ResidentMap = absl::
      flat_hash_map<XXH3Key, uint32_t, FixedStringKeyHash, FixedStringKeyEqual>;
  using PoolResource = std::pair<uint64_t, BlockType>;

  void enqueue_event(PrefixCacheEventKind kind,
                     const XXH3Key& hash,
                     BlockType type,
                     uint64_t scope);
  // Applies one dequeued event to resident_. Appends it when the published
  // hash set changes.
  void apply_dequeued_event(const PrefixCacheEvent& event,
                            std::vector<PrefixCacheEvent>* emitted);

  mutable std::mutex mutex_;
  uint64_t commit_version_ = 0;
  std::atomic<bool> publishing_enabled_{false};
  std::atomic<size_t> pending_events_{0};
  moodycamel::BlockingConcurrentQueue<PrefixCacheEvent> pending_;
  // Holder count per (scope, BlockType, hash). Updated only while draining, in
  // the same critical section that advances commit_version_.
  std::map<PoolResource, ResidentMap> resident_;
};

}  // namespace xllm
