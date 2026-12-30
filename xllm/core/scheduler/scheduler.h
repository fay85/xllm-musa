/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <absl/time/time.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "framework/request/request.h"
#include "scheduler/dp_request_load.h"

namespace xllm {

struct PrefillRegistration {
  std::string incarnation_id;
  int64_t revision = 0;

  bool operator==(const PrefillRegistration&) const = default;
};

enum class PrefillLookupStatus : int8_t {
  kFound,
  kNotFound,
  kUnavailable,
};

struct PrefillLookupResult {
  PrefillLookupStatus status = PrefillLookupStatus::kUnavailable;
  PrefillRegistration registration;
};

using PrefillRegistrationResolver =
    std::function<PrefillLookupResult(const std::string& /*instance_name*/)>;

class SchedulerBase {
 public:
  virtual ~SchedulerBase() = default;

  // scheduler forward execute
  virtual void step(const absl::Duration& timeout) = 0;

  // offline running
  virtual void generate() = 0;

  // incr/decr pending requests
  virtual void incr_pending_requests(size_t count) {}
  virtual void decr_pending_requests() {}
  virtual size_t num_pending_requests() { return 0; }

  virtual uint32_t get_waiting_requests_num() const { return 0; }

  virtual void get_latency_metrics(std::vector<int64_t>& ttft,
                                   std::vector<int64_t>& tbt) {
    ttft.clear();
    tbt.clear();
  }

  // Etcd membership notifications for Prefill/Mix peers observed by Decode.
  // `registration_revision` carries the monotonic etcd create_revision when
  // available (> 0). When `seed_only` is true, the notification originates from
  // an initial prefix snapshot and must not supersede an incarnation already
  // observed through live watch events or RPCs.
  virtual void on_prefill_instance_up(const std::string& /*instance_name*/,
                                      const std::string& /*incarnation_id*/,
                                      int64_t /*registration_revision*/ = 0,
                                      bool /*seed_only*/ = false) {}
  virtual void on_prefill_instance_down(const std::string& /*instance_name*/,
                                        const std::string& /*incarnation_id*/,
                                        int64_t /*revision*/ = 0) {}
  // Reconciles Decode's view of Prefill/Mix peers against a fresh etcd
  // snapshot (covering both PREFILL and MIX prefixes) after watch resync.
  virtual void reconcile_prefill_instances(
      const std::unordered_map<std::string, PrefillRegistration>&
      /*live_peers*/,
      int64_t /*snapshot_revision*/) {}

  // Background monitoring reads the last owner-published queue observation.
  // The live queue accessor above remains scheduler-thread only. Absence
  // means no scheduling round has published a count yet, not an empty queue.
  std::optional<uint32_t> waiting_requests_observation() const {
    const int64_t value =
        observed_waiting_requests_.load(std::memory_order_relaxed);
    return value < 0 ? std::nullopt
                     : std::optional<uint32_t>(static_cast<uint32_t>(value));
  }

  // Borrowed until the Engine state producer is joined. Schedulers without
  // a per-DP ledger continue to use periodic sampling.
  virtual const DPRequestLoad* observable_dp_load() const { return nullptr; }

  // Optional observation, not an admission grant. Unsupported schedulers leave
  // both vectors empty; callers must preserve absence rather than report zero.
  virtual DPRequestLoadSnapshot get_dp_request_load_snapshot(
      uint64_t /*after_sequence*/ = 0) const {
    return {};
  }

  virtual bool retire_pd_reservation(const std::string&,
                                     const std::string&,
                                     const std::string&,
                                     const std::string&) {
    return false;
  }
  virtual bool retire_pd_probe(const std::string&, const std::string& = {}) {
    return false;
  }

 protected:
  void publish_waiting_requests_observation(uint32_t count) {
    observed_waiting_requests_.store(count, std::memory_order_relaxed);
  }

 private:
  std::atomic<int64_t> observed_waiting_requests_{-1};
};

class Scheduler : public SchedulerBase {
 public:
  virtual ~Scheduler() = default;

  // add a new request to scheduler.
  virtual bool add_request(std::shared_ptr<Request>& request) = 0;

  // Admission queue capacity and current pending count shared with
  // HierarchyCacheCoordinator so backpressure enforces one unified queue limit.
  virtual size_t request_queue_capacity() const { return 0; }
  virtual size_t admission_pending_requests() const { return 0; }

  // Rerank-only atomic submission. Other scheduler implementations reject it
  // explicitly rather than silently scheduling members independently.
  virtual Status add_rerank_group(
      std::vector<std::shared_ptr<Request>> /*requests*/) {
    return {StatusCode::INVALID_ARGUMENT,
            "Atomic rerank groups are unsupported by this scheduler"};
  }

  virtual void get_latency_metrics(std::vector<int64_t>& ttft,
                                   std::vector<int64_t>& tbt) = 0;

  virtual const InstanceInfo& get_instance_info() = 0;

  // Drop all prefix-cache entries. Used by RL wake_up: discarded KV after deep
  // sleep makes cached prefixes point to garbage. Default no-op.
  virtual void reset_prefix_cache() {}
};

}  // namespace xllm
