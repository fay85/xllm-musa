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

#include <absl/time/time.h>
#include <bvar/status.h>
#include <folly/MPMCQueue.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "core/common/macros.h"
#include "core/common/types.h"
#include "core/scheduler/scheduler.h"
#include "core/util/threadpool.h"

namespace xllm {

// Per-request-type policy of DynamicBatchScheduler. Every specialization lives
// next to its request type's scheduler wiring (DiT:
// scheduler/dit_scheduler.h), so the generic scheduler never names a concrete
// request, batch or engine type.
//
// Default policy hooks for DynamicBatchTraits specializations.
template <typename RequestT>
class DynamicBatchTraitsBase {
 public:
  static bool compatible(const std::shared_ptr<RequestT>& /*batch_head*/,
                         const std::shared_ptr<RequestT>& /*candidate*/) {
    return true;
  }
  static int64_t cost(const std::shared_ptr<RequestT>& /*request*/) {
    return 0;
  }
  static uint64_t bytes(const std::shared_ptr<RequestT>& /*request*/) {
    return 0;
  }
  static void on_cancelled(const std::shared_ptr<RequestT>& /*request*/) {}
};

// A specialization (typically inheriting DynamicBatchTraitsBase<RequestT>)
// must provide:
//   using Batch = ...;   // add(const std::shared_ptr<RequestT>&), size(),
//                        // empty()
//   static void respond(const std::shared_ptr<RequestT>& request,
//                       bool disable_log_stats);
//   static void fail(const std::shared_ptr<RequestT>& request, Status status);
//   static constexpr std::string_view kDeferredQueueMetric;
template <typename RequestT>
class DynamicBatchTraits;

// Runs output generation and the terminal callback in one task per request.
template <typename RequestT>
class DynamicBatchResponseProcessor final {
 public:
  explicit DynamicBatchResponseProcessor(bool disable_log_stats = false);
  ~DynamicBatchResponseProcessor();

  void process_completed_request(std::shared_ptr<RequestT> request);
  void process_failed_request(std::shared_ptr<RequestT> request, Status status);
  void process_cancelled_request(std::shared_ptr<RequestT> request);

  void wait_completion();

 private:
  DISALLOW_COPY_AND_ASSIGN(DynamicBatchResponseProcessor);

  ThreadPool response_threadpool_;

  bool disable_log_stats_ = false;
};

// Request-level dynamic batching: one batch per step, never shared across
// request types.
template <typename RequestT>
class DynamicBatchScheduler final : public SchedulerBase {
 public:
  using Batch = typename DynamicBatchTraits<RequestT>::Batch;
  using StepFn = std::function<void(Batch&)>;

  struct Options {
    PROPERTY(int32_t, max_request_per_batch) = 4;
    // <= 0 disables cost bounding.
    PROPERTY(int64_t, max_cost_per_batch) = 0;
    // 0 disables byte bounding.
    PROPERTY(uint64_t, max_bytes_per_batch) = 0;
    // Max wait in microseconds to coalesce a batch after the first item
    // arrives; 0 disables waiting.
    PROPERTY(int64_t, max_queue_delay_us) = 0;
    PROPERTY(size_t, request_queue_size) = 100;
    PROPERTY(bool, disable_log_stats) = false;
    PROPERTY(int64_t, server_idx) = 0;
  };

  DynamicBatchScheduler(StepFn step, const Options& options);
  ~DynamicBatchScheduler() override;

  bool add_request(std::shared_ptr<RequestT>& request);

  void step(const absl::Duration& timeout) override;
  void generate() override;
  void incr_pending_requests(size_t count) override;
  void decr_pending_requests() override;
  size_t num_pending_requests() override {
    return pending_requests_.load(std::memory_order_relaxed);
  }

  uint32_t get_waiting_requests_num() const override;

 private:
  void report_request_queue_metrics();

  const Options options_;

  StepFn step_;

  // The scheduler owns the queued requests.
  folly::MPMCQueue<std::shared_ptr<RequestT>> request_queue_;

  std::vector<std::shared_ptr<RequestT>> running_requests_;

  // Read first; batching stops at the first deferred request, so at most one
  // request stays deferred. Only the scheduler thread mutates it; metrics and
  // heartbeats read has_deferred_request_.
  std::shared_ptr<RequestT> deferred_request_;
  std::atomic<bool> has_deferred_request_{false};

  std::unique_ptr<DynamicBatchResponseProcessor<RequestT>> response_handler_;

  // the number of requests whose input-handling tasks have not finished
  std::atomic<size_t> pending_requests_{0};

  // Builds one batch of requests from the deferred slot and ingress queue.
  Batch prepare_batch();

  Batch schedule_request(const absl::Duration& timeout);

  const std::string server_label_;
  bvar::Status<double>* ingress_requests_metric_ = nullptr;
  bvar::Status<double>* deferred_requests_metric_ = nullptr;
  bvar::Status<double>* waiting_requests_metric_ = nullptr;

  // process the batch output
  void process_batch_output();

  // Cancel queued/deferred/running requests and notify their callbacks.
  void abort_all_requests();

  size_t ingress_count() const {
    return static_cast<size_t>(std::max<ssize_t>(request_queue_.size(), 0));
  }

  size_t deferred_count() const {
    return has_deferred_request_.load(std::memory_order_relaxed) ? 1 : 0;
  }

  size_t waiting_count() const { return ingress_count() + deferred_count(); }

  // Waits until a request is queued, stopping_ is set, or deadline passes.
  // Returns true only when work may be available before deadline.
  bool wait_for_request_until(std::chrono::steady_clock::time_point deadline);

  std::mutex wakeup_mutex_;
  std::condition_variable wakeup_cv_;
  bool stopping_ = false;
};

}  // namespace xllm
