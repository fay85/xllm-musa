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

#include "core/scheduler/dynamic_batch_scheduler.h"

#include <absl/time/time.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/common/metrics.h"
#include "core/framework/config/service_config.h"
// The explicit instantiations at the bottom of this file need the traits.
#include "core/scheduler/dit_scheduler.h"
#include "core/scheduler/encode_scheduler.h"
#include "core/util/blocking_counter.h"
#include "core/util/timer.h"

namespace xllm {

template <typename RequestT>
DynamicBatchResponseProcessor<RequestT>::DynamicBatchResponseProcessor(
    bool disable_log_stats)
    : response_threadpool_(
          ServiceConfig::get_instance().num_response_handling_threads(),
          /*cpu_binding=*/false,
          /*pool_name=*/"DynamicBatchResponseProcessor.response"),
      disable_log_stats_(disable_log_stats) {}

template <typename RequestT>
DynamicBatchResponseProcessor<RequestT>::~DynamicBatchResponseProcessor() {
  wait_completion();
}

template <typename RequestT>
void DynamicBatchResponseProcessor<RequestT>::wait_completion() {
  size_t thread_num = response_threadpool_.size();
  BlockingCounter counter(static_cast<int32_t>(thread_num));
  for (size_t i = 0; i < thread_num; ++i) {
    response_threadpool_.schedule_with_tid(
        [&counter]() mutable { counter.decrement_count(); }, i);
  }
  counter.wait();
}

template <typename RequestT>
void DynamicBatchResponseProcessor<RequestT>::process_completed_request(
    std::shared_ptr<RequestT> request) {
  const bool disable_log_stats = disable_log_stats_;
  response_threadpool_.schedule(
      [disable_log_stats, request = std::move(request)]() {
        // Skip expensive output generation if the client has already
        // disconnected.
        request->update_connection_status();
        if (request->cancelled()) {
          DynamicBatchTraits<RequestT>::on_cancelled(request);
          return;
        }
        DynamicBatchTraits<RequestT>::respond(request, disable_log_stats);
      });
}

template <typename RequestT>
void DynamicBatchResponseProcessor<RequestT>::process_failed_request(
    std::shared_ptr<RequestT> request,
    Status status) {
  response_threadpool_.schedule(
      [request = std::move(request), status = std::move(status)]() mutable {
        DynamicBatchTraits<RequestT>::fail(request, std::move(status));
      });
}

template <typename RequestT>
void DynamicBatchResponseProcessor<RequestT>::process_cancelled_request(
    std::shared_ptr<RequestT> request) {
  response_threadpool_.schedule([request = std::move(request)]() {
    DynamicBatchTraits<RequestT>::on_cancelled(request);
  });
}

template <typename RequestT>
DynamicBatchScheduler<RequestT>::DynamicBatchScheduler(StepFn step,
                                                       const Options& options)
    : options_(options),
      step_(std::move(step)),
      request_queue_(std::max<size_t>(options.request_queue_size(), 1)),
      server_label_(std::to_string(options.server_idx())) {
  CHECK(step_ != nullptr);
  CHECK_GT(options_.max_request_per_batch(), 0);
  CHECK_GE(options_.max_queue_delay_us(), 0);
  response_handler_ = std::make_unique<DynamicBatchResponseProcessor<RequestT>>(
      options_.disable_log_stats());
}

template <typename RequestT>
DynamicBatchScheduler<RequestT>::~DynamicBatchScheduler() {
  {
    std::lock_guard<std::mutex> lock(wakeup_mutex_);
    stopping_ = true;
  }
  wakeup_cv_.notify_all();
  abort_all_requests();
  response_handler_->wait_completion();
  if (ingress_requests_metric_ != nullptr) {
    ingress_requests_metric_->set_value(0.0);
  }
  if (deferred_requests_metric_ != nullptr) {
    deferred_requests_metric_->set_value(0.0);
  }
  if (waiting_requests_metric_ != nullptr) {
    waiting_requests_metric_->set_value(0.0);
  }
}

template <typename RequestT>
void DynamicBatchScheduler<RequestT>::report_request_queue_metrics() {
  // Heartbeat reads the last owner-published depth for Encoder queues too.
  publish_waiting_requests_observation(get_waiting_requests_num());
  if (ingress_requests_metric_ == nullptr) {
    ingress_requests_metric_ = MULTI_GAUGE_scheduler_queue_requests.get_stats(
        {scheduler_queue_metric::kIngress, server_label_});
  }
  if (deferred_requests_metric_ == nullptr) {
    deferred_requests_metric_ = MULTI_GAUGE_scheduler_queue_requests.get_stats(
        {std::string(DynamicBatchTraits<RequestT>::kDeferredQueueMetric),
         server_label_});
  }
  if (waiting_requests_metric_ == nullptr) {
    waiting_requests_metric_ =
        MULTI_GAUGE_scheduler_waiting_requests.get_stats({server_label_});
  }
  const size_t ingress_requests = ingress_count();
  const size_t deferred_requests = deferred_count();
  if (ingress_requests_metric_ != nullptr) {
    ingress_requests_metric_->set_value(static_cast<double>(ingress_requests));
  }
  if (deferred_requests_metric_ != nullptr) {
    deferred_requests_metric_->set_value(
        static_cast<double>(deferred_requests));
  }
  if (waiting_requests_metric_ != nullptr) {
    waiting_requests_metric_->set_value(
        static_cast<double>(ingress_requests + deferred_requests));
  }
  if (ingress_requests_metric_ == nullptr ||
      deferred_requests_metric_ == nullptr ||
      waiting_requests_metric_ == nullptr) {
    LOG_EVERY_N(WARNING, 100)
        << "Failed to register dynamic batch scheduler queue metrics, "
           "server_idx="
        << server_label_;
  }
}

template <typename RequestT>
bool DynamicBatchScheduler<RequestT>::add_request(
    std::shared_ptr<RequestT>& request) {
  CHECK(request != nullptr);

  if (request_queue_.write(request)) {
    {
      std::lock_guard<std::mutex> lock(wakeup_mutex_);
    }
    wakeup_cv_.notify_one();
    GAUGE_SET(num_waiting_requests, waiting_count());
    return true;
  }

  LOG(WARNING) << " request queue is full, size is " << request_queue_.size();
  return false;
}

template <typename RequestT>
uint32_t DynamicBatchScheduler<RequestT>::get_waiting_requests_num() const {
  return static_cast<uint32_t>(waiting_count());
}

template <typename RequestT>
void DynamicBatchScheduler<RequestT>::step(const absl::Duration& timeout) {
  using Batch = typename DynamicBatchTraits<RequestT>::Batch;

  Batch batch = schedule_request(timeout);
  if (batch.empty()) {
    return;
  }

  step_(batch);

  process_batch_output();
}

template <typename RequestT>
void DynamicBatchScheduler<RequestT>::generate() {
  while (num_pending_requests() > 0 || request_queue_.size() > 0 ||
         deferred_request_ != nullptr || !running_requests_.empty()) {
    step(absl::Milliseconds(50));
  }
  response_handler_->wait_completion();
}

template <typename RequestT>
void DynamicBatchScheduler<RequestT>::incr_pending_requests(size_t count) {
  pending_requests_.fetch_add(count, std::memory_order_relaxed);
  GAUGE_SET(num_pending_requests,
            pending_requests_.load(std::memory_order_relaxed));
}

template <typename RequestT>
void DynamicBatchScheduler<RequestT>::decr_pending_requests() {
  const size_t old_value =
      pending_requests_.fetch_sub(1, std::memory_order_relaxed);
  CHECK_GT(old_value, 0) << "pending requests underflow";
  GAUGE_SET(num_pending_requests,
            pending_requests_.load(std::memory_order_relaxed));
}

template <typename RequestT>
bool DynamicBatchScheduler<RequestT>::wait_for_request_until(
    std::chrono::steady_clock::time_point deadline) {
  std::unique_lock<std::mutex> lock(wakeup_mutex_);
  if (stopping_ || std::chrono::steady_clock::now() >= deadline) {
    return false;
  }
  return wakeup_cv_.wait_until(lock, deadline, [this]() {
    return stopping_ || !request_queue_.isEmpty() ||
           has_deferred_request_.load(std::memory_order_relaxed);
  }) && !stopping_;
}

template <typename RequestT>
typename DynamicBatchTraits<RequestT>::Batch
DynamicBatchScheduler<RequestT>::prepare_batch() {
  using Batch = typename DynamicBatchTraits<RequestT>::Batch;

  Timer timer;

  int32_t count = 0;
  std::shared_ptr<RequestT> request;
  auto read_next_request = [this](std::shared_ptr<RequestT>& next_request) {
    if (deferred_request_ != nullptr) {
      next_request = std::move(deferred_request_);
      has_deferred_request_.store(false, std::memory_order_relaxed);
      return true;
    }
    return request_queue_.read(next_request);
  };

  auto read_next_active_request =
      [this, &read_next_request](std::shared_ptr<RequestT>& next_request) {
        while (read_next_request(next_request)) {
          next_request->update_connection_status();
          if (!next_request->cancelled()) {
            return true;
          }
          response_handler_->process_cancelled_request(std::move(next_request));
        }
        return false;
      };

  double coalescing_wait_seconds = 0.0;
  if (read_next_active_request(request)) {
    std::shared_ptr<RequestT> batch_request = request;
    int64_t batch_cost = DynamicBatchTraits<RequestT>::cost(request);
    uint64_t batch_bytes = DynamicBatchTraits<RequestT>::bytes(request);
    running_requests_.emplace_back(request);
    count = 1;

    const int64_t max_cost = options_.max_cost_per_batch();
    const uint64_t max_bytes = options_.max_bytes_per_batch();
    bool deferred = false;
    auto drain_available = [&]() {
      while (count < options_.max_request_per_batch() &&
             read_next_active_request(request)) {
        const int64_t request_cost =
            DynamicBatchTraits<RequestT>::cost(request);
        const uint64_t request_bytes =
            DynamicBatchTraits<RequestT>::bytes(request);
        const bool exceeds_cost =
            max_cost > 0 && batch_cost + request_cost > max_cost;
        const bool exceeds_bytes =
            max_bytes > 0 && batch_bytes + request_bytes > max_bytes;
        if (exceeds_cost || exceeds_bytes ||
            !DynamicBatchTraits<RequestT>::compatible(batch_request, request)) {
          CHECK(deferred_request_ == nullptr) << "deferred slot is occupied";
          deferred_request_ = std::move(request);
          has_deferred_request_.store(true, std::memory_order_relaxed);
          deferred = true;
          break;
        }

        running_requests_.emplace_back(request);
        batch_cost += request_cost;
        batch_bytes += request_bytes;
        ++count;
      }
    };

    drain_available();

    if (options_.max_queue_delay_us() > 0) {
      const auto coalesce_deadline =
          std::chrono::steady_clock::now() +
          std::chrono::microseconds(options_.max_queue_delay_us());
      auto batch_ready = [&]() {
        return deferred || count >= options_.max_request_per_batch() ||
               (max_cost > 0 && batch_cost >= max_cost) ||
               (max_bytes > 0 && batch_bytes >= max_bytes);
      };
      while (!batch_ready()) {
        Timer wait_timer;
        const bool has_more = wait_for_request_until(coalesce_deadline);
        coalescing_wait_seconds += wait_timer.elapsed_seconds();
        if (!has_more) {
          break;
        }
        drain_available();
      }
    }
  }

  Batch batch;
  for (const auto& running_request : running_requests_) {
    batch.add(running_request);
  }

  if (!batch.empty()) {
    COUNTER_ADD(
        scheduling_latency_seconds,
        std::max(0.0, timer.elapsed_seconds() - coalescing_wait_seconds));
  }

  GAUGE_SET(num_pending_requests,
            pending_requests_.load(std::memory_order_relaxed));
  GAUGE_SET(num_running_requests, running_requests_.size());
  GAUGE_SET(num_waiting_requests, waiting_count());
  report_request_queue_metrics();

  return batch;
}

template <typename RequestT>
typename DynamicBatchTraits<RequestT>::Batch
DynamicBatchScheduler<RequestT>::schedule_request(
    const absl::Duration& timeout) {
  using Batch = typename DynamicBatchTraits<RequestT>::Batch;

  const auto deadline =
      std::chrono::steady_clock::now() + absl::ToChronoNanoseconds(timeout);

  while (true) {
    Batch batch = prepare_batch();
    if (!batch.empty() || !wait_for_request_until(deadline)) {
      return batch;
    }
  }
}

template <typename RequestT>
void DynamicBatchScheduler<RequestT>::process_batch_output() {
  for (auto& request : running_requests_) {
    request->update_connection_status();
    if (request->cancelled()) {
      response_handler_->process_cancelled_request(std::move(request));
      continue;
    }
    response_handler_->process_completed_request(std::move(request));
  }

  running_requests_.clear();
  GAUGE_SET(num_running_requests, 0);
}

template <typename RequestT>
void DynamicBatchScheduler<RequestT>::abort_all_requests() {
  auto abort_request = [this](std::shared_ptr<RequestT> request) {
    if (request == nullptr) {
      return;
    }
    request->set_cancel();
    response_handler_->process_failed_request(
        std::move(request),
        {StatusCode::CANCELLED, "Request aborted during scheduler shutdown"});
  };

  for (auto& request : running_requests_) {
    abort_request(std::move(request));
  }
  running_requests_.clear();
  GAUGE_SET(num_running_requests, 0);

  if (deferred_request_ != nullptr) {
    has_deferred_request_.store(false, std::memory_order_relaxed);
    abort_request(std::move(deferred_request_));
  }
  std::shared_ptr<RequestT> request;
  while (request_queue_.read(request)) {
    abort_request(std::move(request));
  }
  GAUGE_SET(num_waiting_requests, waiting_count());
}

// DiT is instantiated here; a new request type adds its traits header and one
// instantiation line to this block.
template class DynamicBatchResponseProcessor<DiTRequest>;
template class DynamicBatchScheduler<DiTRequest>;
template class DynamicBatchResponseProcessor<EncodeRequest>;
template class DynamicBatchScheduler<EncodeRequest>;

}  // namespace xllm
