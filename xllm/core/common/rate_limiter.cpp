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

#include "rate_limiter.h"

#include <gflags/gflags.h>

#include <limits>

#include "common/global_flags.h"
#include "common/metrics.h"
#include "core/framework/config/service_config.h"

namespace xllm {

bool RateLimiter::is_limited() { return is_limited(/*num_requests=*/1); }

bool RateLimiter::is_limited(int32_t num_requests) {
  CHECK_GT(num_requests, 0);
  const int32_t max =
      ::xllm::ServiceConfig::get_instance().max_concurrent_requests();
  int32_t expected = num_concurrent_requests_.load(std::memory_order_relaxed);
  while (true) {
    // Check if sleeping.
    if (expected == kSleeping) {
      return true;
    }
    // Check rate limit.
    const int64_t requested = static_cast<int64_t>(expected) + num_requests;
    if (requested > std::numeric_limits<int32_t>::max() ||
        (max > 0 && requested > max)) {
      COUNTER_INC(server_request_total_limit);
      return true;
    }
    // Atomic check+increment. On CAS failure, `expected` is refreshed and we
    // retry (re-checking the sleep/limit conditions above with the new value).
    if (num_concurrent_requests_.compare_exchange_weak(
            expected,
            expected + num_requests,
            std::memory_order_acq_rel,
            std::memory_order_relaxed)) {
      GAUGE_SET(num_concurrent_requests, expected + num_requests);
      return false;
    }
  }
}

RequestAdmissionSnapshot RateLimiter::admission_snapshot() const {
  const int32_t configured =
      ServiceConfig::get_instance().max_concurrent_requests();
  const int32_t count =
      num_concurrent_requests_.load(std::memory_order_relaxed);
  RequestAdmissionSnapshot snapshot;
  snapshot.total =
      configured > 0 ? configured : std::numeric_limits<int32_t>::max();
  snapshot.sleeping = count == kSleeping;
  // A transient accounting slip can leave the counter below zero without
  // meaning sleep. Publishing the wrapped uint64 would fail the admission
  // contract and silence EngineState for the whole process, so clamp to zero
  // and report the anomaly instead of blocking observability.
  snapshot.active =
      snapshot.sleeping || count <= 0 ? 0 : static_cast<uint64_t>(count);
  if (!snapshot.sleeping && count < 0) {
    LOG_EVERY_N(WARNING, 100)
        << "rate limiter counter is negative without sleep: count=" << count;
  }
  snapshot.free = !snapshot.sleeping && snapshot.active < snapshot.total
                      ? snapshot.total - snapshot.active
                      : 0;
  return snapshot;
}

void RateLimiter::decrease_one_request() {
  // A late release must not turn an empty ledger into extra capacity or
  // wrap the sleep sentinel. Recheck after every concurrent transition.
  int32_t count = num_concurrent_requests_.load(std::memory_order_relaxed);
  while (count > 0) {
    if (num_concurrent_requests_.compare_exchange_weak(
            count, count - 1, std::memory_order_relaxed)) {
      GAUGE_SET(num_concurrent_requests,
                num_concurrent_requests_.load(std::memory_order_relaxed));
      return;
    }
  }
  LOG_EVERY_N(WARNING, 100)
      << "Ignoring request slot release without an owner, count=" << count;
}

bool RateLimiter::try_set_sleeping() {
  int32_t expected = 0;
  // CAS: only succeed if current value is 0.
  return num_concurrent_requests_.compare_exchange_strong(
      expected, kSleeping, std::memory_order_acq_rel);
}

bool RateLimiter::try_wakeup() {
  int32_t expected = kSleeping;
  // CAS: only succeed if current value is kSleeping.
  return num_concurrent_requests_.compare_exchange_strong(
      expected, 0, std::memory_order_acq_rel);
}

}  // namespace xllm
