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

#include "prefix_cache_journal.h"

#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <mutex>
#include <utility>

#include "core/util/hash_util.h"

namespace xllm {
namespace {

// Minimum capacity used to compute the queue high-water mark.
constexpr size_t kDefaultDrainCapacity = 8192;

// Steady occupancy is 60% of the queue. Each further 10% occupied, rounded
// up, adds another 10% of capacity on top of max_events. One drain then
// leaves the queue near 60%. A capacity under 10 still adds one event per
// occupied slot above the line.
size_t drain_batch_size(size_t pending, size_t capacity, size_t max_events) {
  const size_t high_watermark = capacity * 60 / 100;
  if (pending <= high_watermark) {
    return std::min(pending, max_events);
  }
  const size_t band = std::max<size_t>(capacity / 10, 1);
  const size_t above = pending - high_watermark;
  const size_t extra_bands = (above + band - 1) / band;
  if (band > 1 &&
      extra_bands > (std::numeric_limits<size_t>::max() - max_events) / band) {
    return pending;
  }
  return std::min(pending, max_events + extra_bands * band);
}

}  // namespace

PrefixCacheJournal* PrefixCacheJournal::instance() {
  static PrefixCacheJournal journal;
  return &journal;
}

void PrefixCacheJournal::set_publishing_enabled(bool enabled) {
  publishing_enabled_.store(enabled, std::memory_order_release);
}

void PrefixCacheJournal::publish_stored(const XXH3Key& hash,
                                        BlockType type,
                                        uint64_t scope) {
  enqueue_event(PrefixCacheEventKind::STORED, hash, type, scope);
}

void PrefixCacheJournal::publish_removed(const XXH3Key& hash,
                                         BlockType type,
                                         uint64_t scope) {
  enqueue_event(PrefixCacheEventKind::REMOVED, hash, type, scope);
}

void PrefixCacheJournal::publish_cleared() {
  enqueue_event(PrefixCacheEventKind::CLEARED, {}, BlockType::KV, 0);
}

void PrefixCacheJournal::apply_dequeued_event(
    const PrefixCacheEvent& event,
    std::vector<PrefixCacheEvent>* emitted) {
  if (event.kind == PrefixCacheEventKind::CLEARED) {
    resident_.clear();
    emitted->push_back(event);
    return;
  }
  const PrefixCacheEntry& entry = event.entry;
  const PoolResource key{entry.scope, entry.type};
  if (event.kind == PrefixCacheEventKind::STORED) {
    // Host, HBM, and DP ranks in the same scope share one refcount entry per
    // (scope, BlockType, hash); emit STORED only for the first holder.
    auto [it, inserted] = resident_[key].emplace(entry.hash, 1);
    if (inserted) {
      emitted->push_back(event);
    } else if (it->second < std::numeric_limits<uint32_t>::max()) {
      ++it->second;
    }
    return;
  }
  auto pool = resident_.find(key);
  if (pool == resident_.end()) {
    return;
  }
  auto it = pool->second.find(entry.hash);
  if (it == pool->second.end() || it->second == 0) {
    return;
  }
  --it->second;
  if (it->second != 0) {
    return;
  }
  pool->second.erase(it);
  emitted->push_back(event);
  if (pool->second.empty()) {
    resident_.erase(pool);
  }
}

void PrefixCacheJournal::enqueue_event(PrefixCacheEventKind kind,
                                       const XXH3Key& hash,
                                       BlockType type,
                                       uint64_t scope) {
  if (!publishing_enabled_.load(std::memory_order_acquire)) {
    return;
  }
  if (kind != PrefixCacheEventKind::CLEARED && type != BlockType::KV &&
      (scope == 0 || (type != BlockType::LINEAR && type != BlockType::SWA))) {
    return;
  }
  PrefixCacheEvent event{kind, {hash, type, scope}};

  if (pending_.enqueue(std::move(event))) {
    pending_events_.fetch_add(1, std::memory_order_acq_rel);
  }
}

PrefixCacheEvents PrefixCacheJournal::get_prefixcache_events(
    size_t max_events,
    size_t hard_limit) {
  PrefixCacheEvents result;
  if (max_events == 0) {
    return result;
  }
  // One lock covers the dequeue, the resident_ update, and the commit
  // version. try_dequeue does not wait. Publish only enqueues and does not
  // take mutex_.
  std::lock_guard<std::mutex> lock(mutex_);
  // resident_ is a holder count, not the unpublished queue. Size the drain
  // from the events still waiting to be reported.
  const size_t pending = pending_events_.load(std::memory_order_acquire);
  const size_t capacity = std::max(kDefaultDrainCapacity, pending);
  const size_t batch_size =
      std::min(hard_limit, drain_batch_size(pending, capacity, max_events));
  std::vector<PrefixCacheEvent> taken;
  taken.reserve(batch_size);
  while (taken.size() < batch_size) {
    PrefixCacheEvent event;
    if (!pending_.try_dequeue(event)) {
      break;
    }
    taken.push_back(std::move(event));
  }

  result.caught_up = taken.size() == pending;
  if (taken.empty()) {
    result.commit_version = commit_version_;
    return result;
  }
  pending_events_.fetch_sub(taken.size(), std::memory_order_acq_rel);
  std::vector<PrefixCacheEvent> emitted;
  emitted.reserve(taken.size());
  for (const PrefixCacheEvent& event : taken) {
    apply_dequeued_event(event, &emitted);
  }
  if (emitted.empty() ||
      commit_version_ == std::numeric_limits<uint64_t>::max()) {
    result.commit_version = commit_version_;
    result.events = std::move(emitted);
    return result;
  }
  ++commit_version_;
  result.commit_version = commit_version_;
  result.events = std::move(emitted);
  return result;
}

PrefixCacheSnapshot PrefixCacheJournal::get_snapshot() {
  std::lock_guard<std::mutex> lock(mutex_);
  PrefixCacheSnapshot snapshot;
  snapshot.commit_version = commit_version_;
  size_t total_entries = 0;
  for (const auto& [pool_key, hashes] : resident_) {
    (void)pool_key;
    total_entries += hashes.size();
  }
  snapshot.entries.reserve(total_entries);
  for (const auto& [pool_key, hashes] : resident_) {
    const auto& [scope, type] = pool_key;
    for (const auto& [hash, holders] : hashes) {
      if (holders > 0) {
        snapshot.entries.push_back(PrefixCacheEntry{hash, type, scope});
      }
    }
  }
  return snapshot;
}

}  // namespace xllm
