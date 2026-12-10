/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "core/scheduler/dit_scheduler.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/common/metrics.h"
#include "core/framework/request/dit_request.h"
#include "core/framework/request/dit_request_state.h"
#include "core/framework/request/encode_request.h"
#include "core/scheduler/encode_scheduler.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

constexpr auto kWaitTimeout = std::chrono::milliseconds(10000);

class CallbackRecorder final {
 public:
  void Record(const std::string& id) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ids_.emplace_back(id);
    }
    cv_.notify_all();
  }

  bool WaitFor(size_t count) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(
        lock, kWaitTimeout, [this, count] { return ids_.size() >= count; });
  }

  std::vector<std::string> ids() {
    std::lock_guard<std::mutex> lock(mutex_);
    return ids_;
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<std::string> ids_;
};

bool Contains(const std::vector<std::string>& ids, const std::string& id) {
  return std::find(ids.begin(), ids.end(), id) != ids.end();
}

DiTScheduler::Options make_options(int64_t server_idx) {
  DiTScheduler::Options options;
  options.server_idx(server_idx).max_request_per_batch(2);
  return options;
}

std::shared_ptr<DiTRequest> make_request(
    const std::string& request_id,
    int32_t width = 512,
    DiTOutputFunc output = [](const DiTRequestOutput&) { return true; }) {
  DiTGenerationParams generation_params;
  generation_params.width = width;
  DiTRequestState state(DiTInputParams{},
                        std::move(generation_params),
                        std::move(output),
                        DiTOutputsFunc{},
                        DiTRequestKind::kText);
  return std::make_shared<DiTRequest>(
      request_id, "x-request", "time", std::move(state));
}

TEST(DiTSchedulerTest, WaitingTracksQueuesSelectionCancellationAndDestruction) {
  auto* ingress =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"ingress", "433"});
  auto* deferred =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"dit_deferred", "433"});
  auto* waiting = MULTI_GAUGE_scheduler_waiting_requests.get_stats({"433"});
  ASSERT_NE(ingress, nullptr);
  ASSERT_NE(deferred, nullptr);
  ASSERT_NE(waiting, nullptr);

  std::vector<size_t> batch_sizes;
  {
    DiTScheduler scheduler(
        [&batch_sizes](DiTBatch& batch) {
          batch_sizes.push_back(batch.size());
        },
        make_options(433));
    auto first = make_request("first", 512);
    auto second = make_request("second", 256);
    auto third = make_request("third", 128);
    ASSERT_TRUE(scheduler.add_request(first));
    ASSERT_TRUE(scheduler.add_request(second));
    ASSERT_TRUE(scheduler.add_request(third));
    EXPECT_EQ(scheduler.get_waiting_requests_num(), 3u);
    EXPECT_EQ(GAUGE_VALUE(num_waiting_requests), 3);

    scheduler.step(absl::ZeroDuration());
    ASSERT_EQ(batch_sizes.size(), 1u);
    EXPECT_EQ(batch_sizes[0], 1u);
    EXPECT_DOUBLE_EQ(ingress->get_value(), 1.0);
    EXPECT_DOUBLE_EQ(deferred->get_value(), 1.0);
    EXPECT_DOUBLE_EQ(waiting->get_value(), 2.0);

    scheduler.step(absl::ZeroDuration());
    ASSERT_EQ(batch_sizes.size(), 2u);
    EXPECT_EQ(batch_sizes[1], 1u);
    EXPECT_DOUBLE_EQ(ingress->get_value(), 0.0);
    EXPECT_DOUBLE_EQ(deferred->get_value(), 1.0);
    EXPECT_DOUBLE_EQ(waiting->get_value(), 1.0);

    third->set_cancel();
    scheduler.step(absl::ZeroDuration());
    EXPECT_EQ(batch_sizes.size(), 2u);
    EXPECT_DOUBLE_EQ(ingress->get_value(), 0.0);
    EXPECT_DOUBLE_EQ(deferred->get_value(), 0.0);
    EXPECT_DOUBLE_EQ(waiting->get_value(), 0.0);

    auto remaining = make_request("remaining");
    ASSERT_TRUE(scheduler.add_request(remaining));
    EXPECT_EQ(scheduler.get_waiting_requests_num(), 1u);
  }
  EXPECT_DOUBLE_EQ(ingress->get_value(), 0.0);
  EXPECT_DOUBLE_EQ(deferred->get_value(), 0.0);
  EXPECT_DOUBLE_EQ(waiting->get_value(), 0.0);
}

TEST(DiTSchedulerTest, CompatibilityRequiresMatchingGenerationParams) {
  auto first = make_request("first", 512);
  auto same = make_request("same", 512);
  auto other = make_request("other", 256);
  EXPECT_TRUE(DynamicBatchTraits<DiTRequest>::compatible(first, same));
  EXPECT_FALSE(DynamicBatchTraits<DiTRequest>::compatible(first, other));
}

std::shared_ptr<DiTRequest> make_request(DiTOutputFunc callback) {
  DiTInputParams input;
  input.prompt = "prompt";
  DiTGenerationParams generation;
  generation.height = 2;
  generation.width = 2;
  DiTRequestState state(std::move(input),
                        std::move(generation),
                        std::move(callback),
                        nullptr,
                        DiTRequestKind::kImage);
  return std::make_shared<DiTRequest>(
      "request", "x-request", "time", std::move(state));
}

TEST(DiTResponseMetricsTest, OutputBuildEndsBeforeCallback) {
  DynamicBatchResponseProcessor<DiTRequest> processor(
      /*disable_log_stats=*/true);
  std::promise<void> callback_started;
  auto started = callback_started.get_future();
  std::promise<void> callback_release;
  auto release = callback_release.get_future().share();
  const int64_t output_before =
      HISTOGRAM_dit_output_build_latency_milliseconds.count();
  const double response_before =
      COUNTER_VALUE(responsing_latency_seconds_non_stream);
  auto request = make_request([&](const DiTRequestOutput& output) {
    EXPECT_TRUE(output.status.has_value() && output.status->ok());
    EXPECT_EQ(output.outputs.size(), 1u);
    callback_started.set_value();
    release.wait();
    return true;
  });
  request->handle_forward_output(torch::zeros({1, 3, 2, 2}));
  processor.process_completed_request(request);
  ScopeGuard unblock([&] {
    callback_release.set_value();
    processor.wait_completion();
  });
  ASSERT_EQ(started.wait_for(kWaitTimeout), std::future_status::ready);
  EXPECT_EQ(HISTOGRAM_dit_output_build_latency_milliseconds.count(),
            output_before + 1);
  EXPECT_EQ(COUNTER_VALUE(responsing_latency_seconds_non_stream),
            response_before);
  callback_release.set_value();
  unblock.dismiss();
  processor.wait_completion();
  EXPECT_GT(COUNTER_VALUE(responsing_latency_seconds_non_stream),
            response_before);
}

TEST(DiTResponseMetricsTest, CancelledAndFailedResponsesDoNotBuildOutput) {
  DynamicBatchResponseProcessor<DiTRequest> processor(
      /*disable_log_stats=*/true);
  std::atomic<int32_t> callbacks{0};
  auto request = make_request([&](const DiTRequestOutput& output) {
    EXPECT_TRUE(output.status.has_value() &&
                output.status->code() == StatusCode::CANCELLED);
    ++callbacks;
    return true;
  });
  request->set_cancel();
  const int64_t output_before =
      HISTOGRAM_dit_output_build_latency_milliseconds.count();
  const int64_t e2e_before = HISTOGRAM_end_2_end_latency_milliseconds.count();
  const double response_before =
      COUNTER_VALUE(responsing_latency_seconds_non_stream);
  processor.process_completed_request(request);
  processor.process_failed_request(request,
                                   {StatusCode::CANCELLED, "cancelled"});
  processor.wait_completion();
  EXPECT_EQ(callbacks.load(), 1);
  EXPECT_EQ(HISTOGRAM_dit_output_build_latency_milliseconds.count(),
            output_before);
  EXPECT_EQ(HISTOGRAM_end_2_end_latency_milliseconds.count(), e2e_before);
  EXPECT_EQ(COUNTER_VALUE(responsing_latency_seconds_non_stream),
            response_before);
}

std::shared_ptr<EncodeRequest> make_encode_request(
    int64_t cost,
    EncodeRequest::Callback callback,
    size_t payload_bytes = 0) {
  MMItemVec items;
  if (payload_bytes > 0) {
    items.emplace_back(
        MMType::IMAGE,
        MMDict{{"pixel_values",
                torch::zeros({static_cast<int64_t>(payload_bytes)},
                             torch::kUInt8)}});
  } else {
    items.emplace_back(MMType::IMAGE);
  }
  MMData item(MMType::IMAGE, std::move(items));
  item.items<MMItemVec>().front().mutable_state().mutable_mm_item_index() = 0;
  return std::make_shared<EncodeRequest>(
      EncodeRequestState{
          .item = std::move(item), .request_uid = "encode-req", .cost = cost},
      std::move(callback));
}

TEST(EncodeSchedulerTest, CancelsWithCallbackAndBoundsBatchCost) {
  CallbackRecorder recorder;
  std::vector<size_t> batch_sizes;
  EncodeScheduler::Options options;
  options.max_request_per_batch(4).max_cost_per_batch(8).disable_log_stats(
      true);
  EncodeScheduler scheduler(
      [&batch_sizes](EncodeBatch& batch) {
        batch_sizes.push_back(batch.size());
      },
      options);

  auto noop = [](const EncoderResult& /*unused*/) { return true; };
  auto cancelled_req = make_encode_request(
      /*cost=*/2, [&recorder](const EncoderResult& result) {
        recorder.Record(result.status.code() == StatusCode::CANCELLED
                            ? "cancelled"
                            : "wrong_cancelled_code");
        return true;
      });
  cancelled_req->set_cancel();
  auto req_a = make_encode_request(
      /*cost=*/5, [&recorder](const EncoderResult& /*result*/) {
        recorder.Record("a");
        return true;
      });
  auto req_b = make_encode_request(
      /*cost=*/5, [&recorder](const EncoderResult& /*result*/) {
        recorder.Record("b");
        return true;
      });

  ASSERT_TRUE(scheduler.add_request(cancelled_req));
  ASSERT_TRUE(scheduler.add_request(req_a));
  ASSERT_TRUE(scheduler.add_request(req_b));

  // Cancelled request runs its callback; req_b is deferred by cost budget.
  scheduler.step(absl::ZeroDuration());
  ASSERT_TRUE(recorder.WaitFor(2));
  EXPECT_TRUE(Contains(recorder.ids(), "cancelled"));
  EXPECT_TRUE(Contains(recorder.ids(), "a"));
  ASSERT_EQ(batch_sizes.size(), 1u);
  EXPECT_EQ(batch_sizes[0], 1u);

  // The deferred request runs next.
  scheduler.step(absl::ZeroDuration());
  ASSERT_TRUE(recorder.WaitFor(3));
  EXPECT_TRUE(Contains(recorder.ids(), "b"));
  ASSERT_EQ(batch_sizes.size(), 2u);
  EXPECT_EQ(batch_sizes[1], 1u);

  {
    SCOPED_TRACE("max_bytes_per_batch bounds and runs oversized head alone");
    auto small_a =
        make_encode_request(/*cost=*/1, noop, /*payload_bytes=*/1024);
    auto small_b =
        make_encode_request(/*cost=*/1, noop, /*payload_bytes=*/1024);
    auto oversized =
        make_encode_request(/*cost=*/1, noop, /*payload_bytes=*/4096);
    const uint64_t single_small = small_a->input_bytes();
    EncodeScheduler::Options byte_options;
    byte_options.max_request_per_batch(4)
        .max_bytes_per_batch(single_small + 512)
        .disable_log_stats(true);
    std::vector<size_t> byte_batch_sizes;
    EncodeScheduler byte_scheduler(
        [&byte_batch_sizes](EncodeBatch& batch) {
          byte_batch_sizes.push_back(batch.size());
        },
        byte_options);
    ASSERT_TRUE(byte_scheduler.add_request(small_a));
    ASSERT_TRUE(byte_scheduler.add_request(small_b));
    ASSERT_TRUE(byte_scheduler.add_request(oversized));

    for (int32_t index = 0; index < 3; ++index) {
      byte_scheduler.step(absl::ZeroDuration());
      ASSERT_EQ(byte_batch_sizes.size(), static_cast<size_t>(index + 1));
      EXPECT_EQ(byte_batch_sizes[index], 1u);
    }
  }

  {
    SCOPED_TRACE("event wakeup and max_queue_delay_us coalescing");
    EncodeScheduler::Options coalesce_options;
    coalesce_options.max_request_per_batch(2)
        .max_queue_delay_us(50000)
        .disable_log_stats(true);
    std::vector<size_t> coalesced_sizes;
    EncodeScheduler coalesce_scheduler(
        [&coalesced_sizes](EncodeBatch& batch) {
          coalesced_sizes.push_back(batch.size());
        },
        coalesce_options);

    auto w1 = make_encode_request(/*cost=*/1, noop);
    auto w2 = make_encode_request(/*cost=*/1, noop);
    const auto start = std::chrono::steady_clock::now();
    std::thread producer([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      EXPECT_TRUE(coalesce_scheduler.add_request(w1));
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      EXPECT_TRUE(coalesce_scheduler.add_request(w2));
    });
    coalesce_scheduler.step(absl::Milliseconds(500));
    producer.join();
    const auto elapsed = std::chrono::steady_clock::now() - start;
    ASSERT_EQ(coalesced_sizes.size(), 1u);
    EXPECT_EQ(coalesced_sizes[0], 2u);
    // Woke on arrival and dispatched early once batch filled.
    EXPECT_LT(elapsed, std::chrono::milliseconds(200));
  }
}

}  // namespace
}  // namespace xllm
