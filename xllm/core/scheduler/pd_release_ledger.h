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
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>

#include "disagg_pd.pb.h"

namespace xllm {

// Decode owns this proof under its reservation lock. The cancellation TTL
// governs delayed allocations, never the lifetime of an unacknowledged proof.
class PdLeaseProof {
 public:
  void record_lease(std::string uid = {}, std::string incarnation = {}) {
    leased_ = true;
    uid_ = std::move(uid);
    incarnation_ = std::move(incarnation);
  }
  // A dead writer cannot ACK. Never shorten the physical safety lease.
  bool retire_writer(const std::string& uid, const std::string& incarnation) {
    return ended_ && !uid.empty() && !incarnation.empty() && uid == uid_ &&
           incarnation == incarnation_ && acknowledge();
  }
  // The cancellation owner may have parked the buffers before the release
  // RPC arrives. Upgrade that proof once, without re-pinning a delayed retry.
  bool retain() {
    if (!leased_ || acknowledged_ || awaiting_ack_) {
      return false;
    }
    awaiting_ack_ = true;
    return true;
  }
  void returned() { ended_ = leased_; }
  bool acknowledge() {
    const bool pending = awaiting_ack_;
    acknowledged_ = acknowledged_ || pending;
    awaiting_ack_ = false;
    return pending;
  }
  bool leased() const { return leased_; }
  bool prunable() const { return !awaiting_ack_ && (!leased_ || ended_); }

 private:
  std::string uid_;
  std::string incarnation_;
  bool leased_ = false;
  bool awaiting_ack_ = false;
  bool acknowledged_ = false;
  bool ended_ = false;
};

// Reserve cleanup capacity BEFORE sending AddNewRequests. Each accepted
// grant keeps exactly one slot through handoff or confirmed retirement.
class PdReleaseLedger {
 public:
  explicit PdReleaseLedger(size_t capacity = 65536) : capacity_(capacity) {}

  static constexpr uint64_t kQuickRounds = 2;
  enum class Admission { RESERVED, DUPLICATE, FULL };
  struct Stats {
    size_t pending;
    size_t unresolved;
    uint64_t oldest_ms;
    uint64_t exhausted;
    uint64_t rejected;
  };

  struct Entry {
    std::string request;
    std::string reservation;
    std::string address;
    std::string incarnation;
    bool unsafe;
    std::string probe_id;
    uint64_t retry_at = 0;
    uint64_t round = 0;
    // Once the release is proven, retries may only acknowledge that proof.
    bool ack_only = false;
    std::string decode_uid{};
  };

  // Only Decode can verify the target generation. A successful RPC still
  // needs a phase-specific result and, for UNSAFE, an actual lease decision.
  static bool confirmed(const proto::ReleaseReservationResponse& response,
                        const Entry& entry) {
    using Reply = proto::ReleaseReservationResponse;
    if (entry.incarnation.empty()) {
      return false;
    }
    if (entry.ack_only) {
      return entry.unsafe &&
             response.result() == Reply::LEASE_PROOF_ACKNOWLEDGED;
    }
    return (response.result() == Reply::RELEASED ||
            response.result() == Reply::ALREADY_RETIRED) &&
           (!entry.unsafe || response.unsafe_leased());
  }

  Admission reserve(const std::string& request,
                    const std::string& reservation) {
    const auto id = key(request, reservation);
    std::lock_guard<std::mutex> lock(mutex_);
    if (slots_.count(id)) {
      return Admission::DUPLICATE;
    }
    if (slots_.size() >= capacity_) {
      ++rejected_;
      return Admission::FULL;
    }
    slots_.emplace(id, Slot{});
    ++pending_;
    return Admission::RESERVED;
  }

  // A definite rejection or a successful handoff ends Prefill ownership.
  // A raced release stays fenced until its own matching reply arrives.
  void relinquish(const std::string& request, const std::string& reservation) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = slots_.find(key(request, reservation));
    if (it != slots_.end() && !it->second.release) {
      slots_.erase(it);
      --pending_;
    }
  }

  bool begin(const Entry& entry, uint64_t now) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto id = key(entry.request, entry.reservation);
    const auto it = slots_.find(id);
    if (it == slots_.end() || it->second.release) {
      return false;
    }
    it->second.release = entry;
    it->second.started = now;
    if (outstanding_.empty()) {
      backlog_started_ = now;
    }
    outstanding_.emplace(now, id);
    if (!entry.probe_id.empty()) {
      probes_[entry.probe_id].insert(id);
    }
    return true;
  }

  std::optional<uint64_t> complete(const Entry& entry,
                                   bool confirmed,
                                   uint64_t now) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto id = key(entry.request, entry.reservation);
    const auto it = slots_.find(id);
    if (it == slots_.end() || !it->second.release) {
      return std::nullopt;
    }
    auto& current = *it->second.release;
    if (current.round != entry.round || current.retry_at != 0 ||
        current.incarnation != entry.incarnation) {
      return std::nullopt;
    }
    const bool first_ack = !current.ack_only && entry.ack_only;
    current.ack_only = current.ack_only || entry.ack_only;
    if (entry.round != 0) {
      retry_inflight_ = false;
    }
    if (confirmed) {
      release_locked(id, it->second);
    } else {
      if (current.round == kQuickRounds) {
        ++exhausted_;
      }
      // A late successful proof may consume the last release RPC in this
      // round. Queue its first ACK promptly, then back off repeated ACK loss.
      const uint64_t backoff = current.round < kQuickRounds ? 5000 : 60000;
      current.retry_at = now + (first_ack ? 1 : backoff);
      it->second.retry = retries_.emplace(current.retry_at, id);
    }
    publish_next_retry();
    if (outstanding_.empty() && now >= backlog_started_) {
      return now - backlog_started_;
    }
    return std::nullopt;
  }

  // The scheduler does no table scan or RPC. At most one reconciliation
  // task can queue behind the initial releases on the single FIFO worker.
  std::optional<Entry> claim(uint64_t now) {
    const auto due = next_retry_.load();
    if (!due || now < due) {
      return std::nullopt;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (retry_inflight_ || retries_.empty() || retries_.begin()->first > now) {
      return std::nullopt;
    }
    auto it = retries_.begin();
    auto& entry = *slots_.at(it->second).release;
    retries_.erase(it);
    ++entry.round;
    entry.retry_at = 0;
    retry_inflight_ = true;
    publish_next_retry();
    return entry;
  }

  // Only an authenticated, exact Decode termination may settle a missing
  // reply. A running RPC keeps ownership until its worker completes. The
  // next retirement poll can then consume its queued retry in constant time.
  void retire_terminated(const std::string& probe,
                         const std::string& incarnation) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = probes_.find(probe);
    if (it == probes_.end() || incarnation.empty()) {
      return;
    }
    const auto ids = it->second;
    for (const auto& id : ids) {
      auto& slot = slots_.at(id);
      if (slot.release->incarnation == incarnation &&
          slot.release->retry_at != 0) {
        retries_.erase(slot.retry);
        release_locked(id, slot);
      }
    }
    publish_next_retry();
  }

  // Only a queued retry can be retired. An executing RPC still owns its slot.
  bool retire_peer(const std::string& uid,
                   const std::string& incarnation,
                   const std::string& request,
                   const std::string& reservation) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto id = key(request, reservation);
    auto it = slots_.find(id);
    if (uid.empty() || incarnation.empty() || it == slots_.end() ||
        !it->second.release || !it->second.release->retry_at ||
        it->second.release->decode_uid != uid ||
        it->second.release->incarnation != incarnation ||
        !it->second.release->probe_id.empty()) {
      return false;
    }
    retries_.erase(it->second.retry);
    release_locked(id, it->second);
    publish_next_retry();
    return true;
  }

  bool pending_for(const std::string& id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return probes_.count(id) != 0;
  }

  size_t pending() const { return pending_.load(); }

  Stats stats(uint64_t now) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t oldest =
        outstanding_.empty() ? now : outstanding_.begin()->first;
    return {slots_.size(),
            outstanding_.size(),
            now > oldest ? now - oldest : 0,
            exhausted_,
            rejected_};
  }

 private:
  struct Slot {
    std::optional<Entry> release;
    uint64_t started = 0;
    std::multimap<uint64_t, std::string>::iterator retry;
  };

  void release_locked(const std::string& id, const Slot& slot) {
    const auto& probe = slot.release->probe_id;
    if (!probe.empty()) {
      auto it = probes_.find(probe);
      it->second.erase(id);
      if (it->second.empty()) {
        probes_.erase(it);
      }
    }
    outstanding_.erase({slot.started, id});
    slots_.erase(id);
    --pending_;
  }
  static std::string key(const std::string& request,
                         const std::string& reservation) {
    return std::to_string(request.size()) + "/" + request + reservation;
  }
  void publish_next_retry() {
    next_retry_ =
        retry_inflight_ || retries_.empty() ? 0 : retries_.begin()->first;
  }

  const size_t capacity_;
  mutable std::mutex mutex_;
  std::unordered_map<std::string, Slot> slots_;
  std::unordered_map<std::string, std::set<std::string>> probes_;
  uint64_t backlog_started_ = 0;
  std::set<std::pair<uint64_t, std::string>> outstanding_;
  std::multimap<uint64_t, std::string> retries_;
  bool retry_inflight_ = false;
  uint64_t exhausted_ = 0;
  uint64_t rejected_ = 0;
  std::atomic<size_t> pending_{0};
  std::atomic<uint64_t> next_retry_{0};
};

}  // namespace xllm
