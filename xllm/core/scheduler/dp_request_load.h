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

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "core/common/load_change_observation.h"
#include "framework/request/request.h"

namespace xllm {

// Counts owned by the scheduler's existing per-DP ledger. Unbound admission
// requests have no DP identity and are deliberately absent from these counts.
struct DPRequestLoadSnapshot {
  std::vector<uint64_t> waiting;
  std::vector<uint64_t> running;
  std::optional<LoadChangeObservation> load_changes;
};

class DPRequestLoad final {
 public:
  explicit DPRequestLoad(size_t dp_size)
      : waiting_(dp_size, 0), running_(dp_size, 0) {}

  // Reference access is restricted to the scheduler owner thread. Monitoring
  // threads must copy snapshot() so transitions cannot tear the two vectors.
  const std::vector<size_t>& waiting() const { return waiting_; }
  const std::vector<size_t>& running() const { return running_; }

  // One sampler owns the cursor. Mutations between sampling and parking
  // remain visible, and a burst requires only one read of the latest ledger.
  void wait_for_change(uint64_t& cursor,
                       std::chrono::steady_clock::time_point deadline,
                       const std::atomic<bool>& stopped) const {
    std::unique_lock lock(mutex_);
    changed_.wait_until(lock, deadline, [&] {
      return stopped.load(std::memory_order_acquire) || cursor != revision_;
    });
    cursor = revision_;
  }

  // Synchronize shutdown with the predicate check before joining the sampler.
  void wake_sampler() const {
    std::lock_guard lock(mutex_);
    changed_.notify_one();
  }

  DPRequestLoadSnapshot snapshot(uint64_t after_sequence = 0) const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return {{waiting_.begin(), waiting_.end()},
            {running_.begin(), running_.end()},
            changes_.snapshot_since(after_sequence)};
  }

  void track_waiting(const std::shared_ptr<Request>& request) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (track_waiting_locked(request)) {
      record_change_locked();
    }
  }

  void mark_running(const std::shared_ptr<Request>& request) {
    const std::lock_guard<std::mutex> lock(mutex_);
    const bool added = track_waiting_locked(request);
    const bool moved = transition(request, true);
    if (added || moved) {
      record_change_locked();
    }
  }

  void mark_waiting(const std::shared_ptr<Request>& request) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (transition(request, false)) {
      record_change_locked();
    }
  }

  void remove(const std::shared_ptr<Request>& request) {
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto iter = entries_.find(request.get());
    if (iter != entries_.end()) {
      --(iter->second.running ? running_[iter->second.rank]
                              : waiting_[iter->second.rank]);
      entries_.erase(iter);
      record_change_locked();
    }
  }

 private:
  // Caller owns mutex_; request lifecycle remains scheduler-thread owned.
  bool track_waiting_locked(const std::shared_ptr<Request>& request) {
    if (!request || request->finished() || request->cancelled() ||
        request->sequences().empty()) {
      return false;
    }
    const auto& sequence = request->sequences().front();
    const int32_t rank = sequence->dp_rank();
    if (rank < 0 || static_cast<size_t>(rank) >= waiting_.size()) {
      return false;
    }
    if (entries_.emplace(request.get(), Entry{rank, false}).second) {
      ++waiting_[rank];
      return true;
    }
    return false;
  }

  bool transition(const std::shared_ptr<Request>& request, bool running) {
    const auto iter = entries_.find(request.get());
    if (iter == entries_.end() || iter->second.running == running) {
      return false;
    }
    const int32_t rank = iter->second.rank;
    --(running ? waiting_[rank] : running_[rank]);
    ++(running ? running_[rank] : waiting_[rank]);
    iter->second.running = running;
    return true;
  }

  // All mutations of the vectors and their timing cursor share mutex_. Record
  // once per public operation so an internal waiting->running transition of a
  // newly tracked request cannot manufacture two externally visible changes.
  void record_change_locked() {
    const uint64_t now_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    changes_.record(now_ms);
    ++revision_;
    changed_.notify_one();
  }

  struct Entry {
    int32_t rank;
    bool running;
  };
  std::unordered_map<const Request*, Entry> entries_;
  mutable std::mutex mutex_;
  mutable std::condition_variable changed_;
  uint64_t revision_ = 0;
  std::vector<size_t> waiting_;
  std::vector<size_t> running_;
  LoadChangeHistory changes_;
};

}  // namespace xllm
