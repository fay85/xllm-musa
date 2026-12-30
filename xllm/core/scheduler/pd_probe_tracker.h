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

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace xllm {

// Canaries have an independent execution budget on each Engine, including
// after loss of the Coordinator. Never hold the Request alive just to track it.
template <class Owner>
class PdProbeTracker {
 public:
  bool track(const std::string& id,
             const std::shared_ptr<Owner>& request,
             uint64_t now,
             uint32_t timeout_ms) {
    if (id.empty() || id.size() > 128 || !timeout_ms || timeout_ms > kFenceMs) {
      return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = entries_.find(id);
    if (found != entries_.end()) {
      return !found->second.retiring && found->second.owner.lock() == request;
    }
    if (entries_.size() >= kMaxTracked) {
      return false;
    }
    entries_.emplace(id, Entry{request, now + timeout_ms, false});
    return true;
  }

  // Tombstone even a not-yet-enqueued request. A delayed allocation cannot
  // resurrect a canary after both peers have acknowledged its retirement.
  bool retire(const std::string& id, uint64_t now) {
    if (id.empty() || id.size() > 128) {
      return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (entries_.size() >= kMaxTracked && !entries_.count(id)) {
      return false;
    }
    auto& entry = entries_[id];
    // Retries observe the original fence without extending it.
    if (!entry.retiring) {
      entry.retiring = true;
      entry.deadline = now + kFenceMs;
    }
    return entry.owner.expired();
  }

  struct Counts {
    size_t inflight = 0;
    size_t retiring = 0;
  };

  // Cancellation itself is executed by the scheduler owner, never by brpc.
  std::vector<std::shared_ptr<Owner>> due(uint64_t now,
                                          Counts* counts = nullptr) {
    if (counts) {
      *counts = {};
    }
    std::vector<std::shared_ptr<Owner>> result;
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = entries_.begin(); it != entries_.end();) {
      auto& entry = it->second;
      auto owner = entry.owner.lock();
      if (!owner && (!entry.retiring || now >= entry.deadline)) {
        it = entries_.erase(it);
        continue;
      }
      if (owner && entry.attempts < 3 &&
          (entry.retiring || now >= entry.deadline) &&
          now >= entry.next_cancel) {
        if (!entry.retiring) {
          entry.deadline = now + kFenceMs;
          entry.retiring = true;
        }
        ++entry.attempts;
        entry.next_cancel = now + 500;
        result.push_back(owner);
      }
      if (counts && owner) {
        ++counts->inflight;
        counts->retiring += entry.retiring;
      }
      ++it;
    }
    return result;
  }

 private:
  struct Entry {
    std::weak_ptr<Owner> owner;
    uint64_t deadline = 0;
    bool retiring = false;
    uint64_t next_cancel = 0;
    uint32_t attempts = 0;
  };
  static constexpr uint64_t kFenceMs = 600000;
  static constexpr size_t kMaxTracked = 4096;
  std::mutex mutex_;
  std::unordered_map<std::string, Entry> entries_;
};

}  // namespace xllm
