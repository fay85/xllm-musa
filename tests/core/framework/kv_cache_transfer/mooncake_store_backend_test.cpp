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

#include <gtest/gtest.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "core/framework/kv_cache_transfer/store_io_scheduler.h"
#include "core/util/env_var.h"
#include "framework/kv_cache_transfer/mooncake_store_backend_internal.h"

namespace xllm {

namespace {

TEST(MooncakeStoreBackendTest, ValidatesGetBufferByteLimits) {
  int32_t value = 0;
  const size_t max_bytes =
      static_cast<size_t>(std::numeric_limits<int32_t>::max());
  EXPECT_EQ(internal::get_bytes({{}, {}}), 0);
  EXPECT_FALSE(internal::get_bytes({{&value}, {}}));
  EXPECT_FALSE(internal::get_bytes({{}, {4}}));
  EXPECT_EQ(internal::get_bytes({{&value}, {max_bytes}}),
            std::numeric_limits<int32_t>::max());
  EXPECT_FALSE(internal::get_bytes({{&value}, {max_bytes + 1}}));
  EXPECT_FALSE(internal::get_bytes({{&value, &value}, {max_bytes, 1}}));
  EXPECT_FALSE(
      internal::get_bytes({{&value}, {std::numeric_limits<size_t>::max()}}));
  EXPECT_EQ(internal::get_bytes({{&value, &value}, {4, 8}}), 12);
}

TEST(MooncakeStoreBackendTest, MapsGetResultsToExactByteCounts) {
  EXPECT_TRUE(internal::get_statuses({}, {}).empty());
  EXPECT_EQ(internal::get_statuses({32}, {32}), std::vector<uint8_t>({1}));
  EXPECT_EQ(internal::get_statuses({32}, {}), std::vector<uint8_t>({0}));
  EXPECT_EQ(internal::get_statuses({32}, {32, 32}), std::vector<uint8_t>({1}));
  EXPECT_EQ(internal::get_statuses({32, 32, 32, 32, 0}, {32, -1, 31, 33, 0}),
            std::vector<uint8_t>({1, 0, 0, 0, 1}));
  EXPECT_EQ(internal::get_statuses({32, 64}, {32}),
            std::vector<uint8_t>({1, 0}));
}

TEST(MooncakeStoreBackendTest, TreatsExistingObjectsAsPutSuccess) {
  EXPECT_TRUE(internal::put_succeeded(0));
  EXPECT_TRUE(internal::put_succeeded(
      static_cast<int>(mooncake::ErrorCode::OBJECT_ALREADY_EXISTS)));
  EXPECT_FALSE(internal::put_succeeded(-1));
}

TEST(MooncakeStoreBackendTest, ValidatesRegistrationRangesBeforeSetup) {
  const auto valid_ranges =
      internal::unique_ranges({{reinterpret_cast<void*>(0x1000), 64},
                               {reinterpret_cast<void*>(0x1000), 64},
                               {reinterpret_cast<void*>(0x2000), 32}});
  ASSERT_TRUE(valid_ranges.has_value());
  ASSERT_EQ(valid_ranges->size(), 2U);
  EXPECT_EQ((*valid_ranges)[0].address, reinterpret_cast<void*>(0x1000));
  EXPECT_EQ((*valid_ranges)[1].address, reinterpret_cast<void*>(0x2000));

  EXPECT_FALSE(internal::unique_ranges({{nullptr, 1}}).has_value());
  EXPECT_FALSE(internal::unique_ranges({{reinterpret_cast<void*>(0x1000), 0}})
                   .has_value());
  EXPECT_FALSE(internal::unique_ranges({{reinterpret_cast<void*>(0x1000), 64},
                                        {reinterpret_cast<void*>(0x1000), 32}})
                   .has_value());
  EXPECT_FALSE(internal::unique_ranges({{reinterpret_cast<void*>(0x1000), 64},
                                        {reinterpret_cast<void*>(0x1020), 64}})
                   .has_value());
  EXPECT_FALSE(
      internal::unique_ranges({{reinterpret_cast<void*>(UINTPTR_MAX - 7), 8}})
          .has_value());
}

MultiBuffer make_test_buffer(size_t bytes) {
  MultiBuffer buf;
  buf.addresses.push_back(reinterpret_cast<void*>(0x1000));
  buf.sizes.push_back(bytes);
  return buf;
}

TEST(StoreIoSchedulerTest, SplitsOversizedGetAndPropagatesStats) {
  std::vector<std::vector<std::string>> seen_batches;
  StoreIoSchedulerOptions opts;
  opts.max_batch_bytes = 256;
  opts.max_inflight = 1;
  StoreIoScheduler scheduler(
      std::move(opts),
      [&](const std::vector<std::string>& keys,
          const std::vector<MultiBuffer>& buffers) {
        seen_batches.push_back(keys);
        StoreBatchGetResult res;
        res.query_us = 15;
        res.statuses.assign(keys.size(), 1);
        res.from_memory.assign(keys.size(), 1);
        res.source_location.assign(keys.size(), 1);
        for (const MultiBuffer& b : buffers) {
          res.bytes.push_back(b.sizes[0]);
        }
        return res;
      },
      [](const std::vector<std::string>& keys,
         const std::vector<MultiBuffer>&) {
        return std::vector<uint8_t>(keys.size(), 1);
      });

  const std::vector<std::string> keys = {"k0", "k1", "k2", "k3"};
  const std::vector<MultiBuffer> bufs(4, make_test_buffer(128));
  StoreGetStats stats;
  const std::vector<uint8_t> hits = scheduler.submit_get(keys, bufs, &stats);
  ASSERT_EQ(hits, (std::vector<uint8_t>{1, 1, 1, 1}));
  ASSERT_EQ(seen_batches.size(), 2U);
  EXPECT_EQ(seen_batches[0], (std::vector<std::string>{"k0", "k1"}));
  EXPECT_EQ(seen_batches[1], (std::vector<std::string>{"k2", "k3"}));
  EXPECT_EQ(stats.read_bytes, 512U);
  EXPECT_EQ(stats.remote_objects, 4U);
  EXPECT_EQ(stats.memory_objects, 4U);
  EXPECT_EQ(stats.mooncake_query_us, 30U);
}

TEST(StoreIoSchedulerTest, CoalescesConcurrentGetsAndSplitsDuplicateKeys) {
  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool gate_entered = false;
  bool gate_release = false;
  std::vector<std::vector<std::string>> seen_batches;

  StoreIoSchedulerOptions opts;
  opts.max_batch_bytes = 512;
  opts.max_inflight = 1;
  StoreIoScheduler scheduler(
      std::move(opts),
      [&](const std::vector<std::string>& keys,
          const std::vector<MultiBuffer>& buffers) {
        if (keys.size() == 1 && keys[0] == "gate") {
          std::unique_lock<std::mutex> lock(gate_mu);
          gate_entered = true;
          gate_cv.notify_all();
          gate_cv.wait(lock, [&]() { return gate_release; });
        } else {
          seen_batches.push_back(keys);
        }
        StoreBatchGetResult res;
        res.statuses.assign(keys.size(), 1);
        res.from_memory.assign(keys.size(), 1);
        res.source_location.assign(keys.size(), 0);
        for (const MultiBuffer& b : buffers) {
          res.bytes.push_back(b.sizes[0]);
        }
        return res;
      },
      [](const std::vector<std::string>& keys,
         const std::vector<MultiBuffer>&) {
        return std::vector<uint8_t>(keys.size(), 1);
      });

  const std::vector<std::string> gate_keys = {"gate"};
  const std::vector<MultiBuffer> gate_bufs = {make_test_buffer(64)};
  auto gate_fut = std::async(std::launch::async, [&]() {
    return scheduler.submit_get(gate_keys, gate_bufs, nullptr);
  });
  {
    std::unique_lock<std::mutex> lock(gate_mu);
    gate_cv.wait(lock, [&]() { return gate_entered; });
  }

  const std::vector<std::string> req1_keys = {"k1", "k2"};
  const std::vector<std::string> req2_keys = {"k2", "k3"};
  const std::vector<MultiBuffer> two_bufs(2, make_test_buffer(128));
  auto f1 = std::async(std::launch::async, [&]() {
    return scheduler.submit_get(req1_keys, two_bufs, nullptr);
  });
  auto f2 = std::async(std::launch::async, [&]() {
    return scheduler.submit_get(req2_keys, two_bufs, nullptr);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));

  {
    std::lock_guard<std::mutex> lock(gate_mu);
    gate_release = true;
  }
  gate_cv.notify_all();

  EXPECT_EQ(gate_fut.get(), (std::vector<uint8_t>{1}));
  EXPECT_EQ(f1.get(), (std::vector<uint8_t>{1, 1}));
  EXPECT_EQ(f2.get(), (std::vector<uint8_t>{1, 1}));
  for (const auto& batch : seen_batches) {
    std::unordered_set<std::string> uniq(batch.begin(), batch.end());
    EXPECT_EQ(uniq.size(), batch.size());
  }
}

TEST(StoreIoSchedulerTest, PrioritizesGetOverPutWithoutStarvingPut) {
  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool gate_entered = false;
  bool gate_release = false;
  std::vector<std::string> order;

  StoreIoSchedulerOptions opts;
  opts.max_batch_bytes = 128;
  opts.max_inflight = 1;
  opts.max_consecutive_gets_before_put = 2;
  StoreIoScheduler scheduler(
      std::move(opts),
      [&](const std::vector<std::string>& keys,
          const std::vector<MultiBuffer>&) {
        if (keys[0] == "gate") {
          std::unique_lock<std::mutex> lock(gate_mu);
          gate_entered = true;
          gate_cv.notify_all();
          gate_cv.wait(lock, [&]() { return gate_release; });
        } else {
          order.push_back("G:" + keys[0]);
        }
        StoreBatchGetResult res;
        res.statuses.assign(keys.size(), 1);
        return res;
      },
      [&](const std::vector<std::string>& keys,
          const std::vector<MultiBuffer>&) {
        order.push_back("P:" + keys[0]);
        return std::vector<uint8_t>(keys.size(), 1);
      });

  const std::vector<std::string> gate_keys = {"gate"};
  const std::vector<MultiBuffer> one_buf = {make_test_buffer(128)};
  auto gate_fut = std::async(std::launch::async, [&]() {
    return scheduler.submit_get(gate_keys, one_buf, nullptr);
  });
  {
    std::unique_lock<std::mutex> lock(gate_mu);
    gate_cv.wait(lock, [&]() { return gate_entered; });
  }

  const std::vector<std::string> p1 = {"p1"};
  const std::vector<std::string> g1 = {"g1"};
  const std::vector<std::string> g2 = {"g2"};
  auto fp = std::async(std::launch::async,
                       [&]() { return scheduler.submit_put(p1, one_buf); });
  auto fg1 = std::async(std::launch::async, [&]() {
    return scheduler.submit_get(g1, one_buf, nullptr);
  });
  auto fg2 = std::async(std::launch::async, [&]() {
    return scheduler.submit_get(g2, one_buf, nullptr);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));

  {
    std::lock_guard<std::mutex> lock(gate_mu);
    gate_release = true;
  }
  gate_cv.notify_all();

  EXPECT_EQ(gate_fut.get(), (std::vector<uint8_t>{1}));
  EXPECT_EQ(fp.get(), (std::vector<uint8_t>{1}));
  EXPECT_EQ(fg1.get(), (std::vector<uint8_t>{1}));
  EXPECT_EQ(fg2.get(), (std::vector<uint8_t>{1}));
  ASSERT_EQ(order.size(), 3U);
  // gate already counted as consecutive_gets_ == 1, so one GET runs next, then
  // PUT runs (anti-starvation at 2), then remaining GET runs.
  EXPECT_EQ(order[0][0], 'G');
  EXPECT_EQ(order[1], "P:p1");
  EXPECT_EQ(order[2][0], 'G');
}

TEST(StoreIoSchedulerTest, ShortCircuitsTrailingBlocksAfterPrefixMiss) {
  std::vector<std::string> fetched;
  StoreIoSchedulerOptions opts;
  opts.max_batch_bytes = 128;
  opts.max_inflight = 1;
  StoreIoScheduler scheduler(
      std::move(opts),
      [&](const std::vector<std::string>& keys,
          const std::vector<MultiBuffer>&) {
        fetched.insert(fetched.end(), keys.begin(), keys.end());
        StoreBatchGetResult res;
        res.statuses.assign(keys.size(), 0);
        return res;
      },
      [](const std::vector<std::string>& keys,
         const std::vector<MultiBuffer>&) {
        return std::vector<uint8_t>(keys.size(), 1);
      });

  const std::vector<std::string> keys = {"m0", "m1", "m2"};
  const std::vector<MultiBuffer> bufs(3, make_test_buffer(128));
  const std::vector<uint8_t> hits = scheduler.submit_get(keys, bufs, nullptr);
  EXPECT_EQ(hits, (std::vector<uint8_t>{0, 0, 0}));
  EXPECT_EQ(fetched, (std::vector<std::string>{"m0"}));
}

TEST(StoreIoSchedulerTest, DoubleBuffersSingleLargeRequestAcrossTwoWorkers) {
  std::mutex mu;
  std::condition_variable cv;
  int32_t inflight = 0;
  int32_t peak_inflight = 0;

  StoreIoSchedulerOptions opts;
  opts.max_batch_bytes = 128;
  opts.max_inflight = 2;
  StoreIoScheduler scheduler(
      std::move(opts),
      [&](const std::vector<std::string>& keys,
          const std::vector<MultiBuffer>&) {
        {
          std::unique_lock<std::mutex> lock(mu);
          ++inflight;
          peak_inflight = std::max(peak_inflight, inflight);
          cv.notify_all();
          cv.wait_for(lock, std::chrono::milliseconds(500), [&]() {
            return peak_inflight >= 2;
          });
          --inflight;
        }
        StoreBatchGetResult res;
        res.statuses.assign(keys.size(), 1);
        return res;
      },
      [](const std::vector<std::string>& keys,
         const std::vector<MultiBuffer>&) {
        return std::vector<uint8_t>(keys.size(), 1);
      });

  const std::vector<std::string> keys = {"a0", "a1"};
  const std::vector<MultiBuffer> bufs(2, make_test_buffer(128));
  EXPECT_EQ(scheduler.submit_get(keys, bufs, nullptr),
            (std::vector<uint8_t>{1, 1}));
  EXPECT_EQ(peak_inflight, 2);
}

TEST(StoreIoSchedulerTest, PropagatesExceptionsWithoutDeadlock) {
  StoreIoSchedulerOptions opts;
  opts.max_batch_bytes = 128;
  opts.max_inflight = 1;
  StoreIoScheduler scheduler(
      std::move(opts),
      [](const std::vector<std::string>& keys,
         const std::vector<MultiBuffer>&) -> StoreBatchGetResult {
        if (keys[0] == "boom") {
          throw std::runtime_error("boom");
        }
        StoreBatchGetResult res;
        res.statuses.assign(keys.size(), 1);
        return res;
      },
      [](const std::vector<std::string>& keys,
         const std::vector<MultiBuffer>&) {
        return std::vector<uint8_t>(keys.size(), 1);
      });

  const std::vector<MultiBuffer> one_buf = {make_test_buffer(64)};
  EXPECT_THROW(scheduler.submit_get({"boom"}, one_buf, nullptr),
               std::runtime_error);
  EXPECT_EQ(scheduler.submit_get({"ok"}, one_buf, nullptr),
            (std::vector<uint8_t>{1}));
}

TEST(StoreIoSchedulerTest, ReportsTrueCoalescedBatchGetStatsAndLog) {
  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool gate_entered = false;
  bool gate_release = false;

  std::mutex stats_mu;
  std::vector<StoreBatchGetStats> batch_events;
  std::vector<StoreGetWindowStats> window_events;

  constexpr uint64_t kItemBytes = uint64_t{64} * 1024 * 1024;
  StoreIoSchedulerOptions opts;
  opts.max_batch_bytes = static_cast<size_t>(kItemBytes * 2);
  opts.max_inflight = 1;
  opts.endpoint = "10.0.0.1:8201";
  opts.on_batch_get = [&](const StoreBatchGetStats& stats) {
    std::lock_guard<std::mutex> lock(stats_mu);
    batch_events.push_back(stats);
  };
  opts.on_get_window = [&](const StoreGetWindowStats& stats) {
    std::lock_guard<std::mutex> lock(stats_mu);
    window_events.push_back(stats);
  };
  StoreIoScheduler scheduler(
      std::move(opts),
      [&](const std::vector<std::string>& keys,
          const std::vector<MultiBuffer>&) {
        if (keys[0] == "gate") {
          std::unique_lock<std::mutex> lock(gate_mu);
          gate_entered = true;
          gate_cv.notify_all();
          gate_cv.wait(lock, [&]() { return gate_release; });
        } else {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        StoreBatchGetResult res;
        res.statuses.assign(keys.size(), 1);
        res.from_memory.assign(keys.size(), 1);
        res.source_location.assign(keys.size(), 1);
        res.bytes.assign(keys.size(), kItemBytes);
        res.query_us = 1000;
        return res;
      },
      [](const std::vector<std::string>& keys,
         const std::vector<MultiBuffer>&) {
        return std::vector<uint8_t>(keys.size(), 1);
      });

  const std::vector<MultiBuffer> one_buf = {
      make_test_buffer(static_cast<size_t>(kItemBytes))};
  StoreGetStats gate_stats;
  StoreGetStats stats1;
  StoreGetStats stats2;
  auto f_gate = std::async(std::launch::async, [&]() {
    return scheduler.submit_get({"gate"}, one_buf, &gate_stats);
  });
  {
    std::unique_lock<std::mutex> lock(gate_mu);
    gate_cv.wait(lock, [&]() { return gate_entered; });
  }

  auto f1 = std::async(std::launch::async, [&]() {
    return scheduler.submit_get({"a"}, one_buf, &stats1);
  });
  auto f2 = std::async(std::launch::async, [&]() {
    return scheduler.submit_get({"b"}, one_buf, &stats2);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(25));
  {
    std::lock_guard<std::mutex> lock(gate_mu);
    gate_release = true;
  }
  gate_cv.notify_all();

  EXPECT_EQ(f_gate.get(), (std::vector<uint8_t>{1}));
  EXPECT_EQ(f1.get(), (std::vector<uint8_t>{1}));
  EXPECT_EQ(f2.get(), (std::vector<uint8_t>{1}));
  EXPECT_LT(gate_stats.store_queue_wait_us, 15000U);
  EXPECT_GE(stats1.store_queue_wait_us, 15000U);
  EXPECT_GE(stats2.store_queue_wait_us, 15000U);

  ASSERT_EQ(batch_events.size(), 2U);
  const StoreBatchGetStats& coalesced = batch_events[1];
  EXPECT_EQ(coalesced.endpoint, "10.0.0.1:8201");
  EXPECT_EQ(coalesced.req_count, 2U);
  EXPECT_EQ(coalesced.total_objects, 2U);
  EXPECT_EQ(coalesced.hit_objects, 2U);
  EXPECT_EQ(coalesced.peak_inflight, 1);
  EXPECT_EQ(coalesced.get.read_bytes, kItemBytes * 2);
  EXPECT_EQ(coalesced.get.memory_bytes, kItemBytes * 2);
  EXPECT_EQ(coalesced.get.remote_bytes, kItemBytes * 2);
  EXPECT_EQ(coalesced.get.mooncake_query_us, 1000U);
  EXPECT_GT(coalesced.batch_us, 0U);

  const std::string line = format_store_batch_get_log(coalesced);
  EXPECT_NE(line.find("[StoreBatchGet] endpoint: 10.0.0.1:8201"),
            std::string::npos);
  EXPECT_NE(line.find("inflight: 1, reqs: 2, objs: 2/2"), std::string::npos);
  EXPECT_NE(line.find("read_bytes: 128.00MiB"), std::string::npos);
  EXPECT_NE(line.find("transfer_bw: "), std::string::npos);
  EXPECT_NE(line.find("batch_bw: "), std::string::npos);
}

TEST(StoreIoSchedulerTest, ReportsAggregateWindowStatsAcrossOverlappedBatches) {
  std::mutex barrier_mu;
  std::condition_variable barrier_cv;
  int32_t arrived = 0;

  std::mutex stats_mu;
  std::vector<StoreBatchGetStats> batch_events;
  std::vector<StoreGetWindowStats> window_events;

  constexpr uint64_t kItemBytes = uint64_t{128} * 1024 * 1024;
  StoreIoSchedulerOptions opts;
  opts.max_batch_bytes = static_cast<size_t>(kItemBytes);
  opts.max_inflight = 2;
  opts.endpoint = "10.0.0.1:8202";
  opts.on_batch_get = [&](const StoreBatchGetStats& stats) {
    std::lock_guard<std::mutex> lock(stats_mu);
    batch_events.push_back(stats);
  };
  opts.on_get_window = [&](const StoreGetWindowStats& stats) {
    std::lock_guard<std::mutex> lock(stats_mu);
    window_events.push_back(stats);
  };
  StoreIoScheduler scheduler(
      std::move(opts),
      [&](const std::vector<std::string>& keys,
          const std::vector<MultiBuffer>&) {
        {
          std::unique_lock<std::mutex> lock(barrier_mu);
          ++arrived;
          barrier_cv.notify_all();
          barrier_cv.wait_for(lock, std::chrono::milliseconds(500), [&]() {
            return arrived >= 2;
          });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        StoreBatchGetResult res;
        res.statuses.assign(keys.size(), 1);
        res.from_memory.assign(keys.size(), 1);
        res.source_location.assign(keys.size(), 0);
        res.bytes.assign(keys.size(), kItemBytes);
        res.query_us = 500;
        return res;
      },
      [](const std::vector<std::string>& keys,
         const std::vector<MultiBuffer>&) {
        return std::vector<uint8_t>(keys.size(), 1);
      });

  const std::vector<std::string> keys = {"w0", "w1"};
  const std::vector<MultiBuffer> bufs(
      2, make_test_buffer(static_cast<size_t>(kItemBytes)));
  EXPECT_EQ(scheduler.submit_get(keys, bufs, nullptr),
            (std::vector<uint8_t>{1, 1}));

  ASSERT_EQ(batch_events.size(), 2U);
  EXPECT_EQ(batch_events[0].peak_inflight, 2);
  EXPECT_EQ(batch_events[1].peak_inflight, 2);

  ASSERT_EQ(window_events.size(), 1U);
  const StoreGetWindowStats& win = window_events[0];
  EXPECT_EQ(win.endpoint, "10.0.0.1:8202");
  EXPECT_EQ(win.batches, 2U);
  EXPECT_EQ(win.total_objects, 2U);
  EXPECT_EQ(win.hit_objects, 2U);
  EXPECT_EQ(win.peak_inflight, 2);
  EXPECT_EQ(win.read_bytes, kItemBytes * 2);
  EXPECT_GT(win.window_us, 0U);

  const std::string win_line = format_store_get_window_log(win);
  EXPECT_NE(win_line.find("[StoreBatchGetWindow] endpoint: 10.0.0.1:8202"),
            std::string::npos);
  EXPECT_NE(win_line.find("batches: 2, peak_inflight: 2, objs: 2/2"),
            std::string::npos);
  EXPECT_NE(win_line.find("read_bytes: 256.00MiB"), std::string::npos);
  EXPECT_NE(win_line.find("window_bw: "), std::string::npos);
}

TEST(StoreIoSchedulerTest,
     DefaultResolvedBudgetPreventsMultiWorkerStagingExhaustion) {
  const size_t inflight_budget =
      StoreIoScheduler::resolve_max_inflight_bytes(0);
  const int32_t workers = StoreIoScheduler::resolve_max_inflight(0);
  const size_t per_batch =
      StoreIoScheduler::resolve_max_batch_bytes(0, workers, inflight_budget);
  EXPECT_GT(inflight_budget, 0U);
  EXPECT_GT(per_batch, 0U);
  EXPECT_LE(per_batch * static_cast<size_t>(workers), inflight_budget);
}

TEST(StoreIoSchedulerTest, BoundsTotalInflightBytesAcrossConcurrentWorkers) {
  std::mutex mu;
  size_t current_inflight_bytes = 0;
  size_t peak_inflight_bytes = 0;
  int32_t current_workers = 0;
  int32_t peak_workers = 0;
  bool exceeded_when_concurrent = false;

  constexpr size_t kBudget = 200;
  StoreIoSchedulerOptions opts;
  opts.max_inflight = 2;
  opts.max_batch_bytes = 128;
  opts.max_inflight_bytes = kBudget;

  auto run_io = [&](const std::vector<std::string>& keys,
                    const std::vector<MultiBuffer>& buffers) {
    size_t bytes = 0;
    for (const auto& b : buffers) {
      for (size_t s : b.sizes) bytes += s;
    }
    {
      std::lock_guard<std::mutex> lock(mu);
      ++current_workers;
      current_inflight_bytes += bytes;
      peak_workers = std::max(peak_workers, current_workers);
      peak_inflight_bytes =
          std::max(peak_inflight_bytes, current_inflight_bytes);
      if (current_workers > 1 && current_inflight_bytes > kBudget) {
        exceeded_when_concurrent = true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    {
      std::lock_guard<std::mutex> lock(mu);
      --current_workers;
      current_inflight_bytes -= bytes;
    }
    return bytes;
  };

  StoreIoScheduler scheduler(
      std::move(opts),
      [&](const std::vector<std::string>& keys,
          const std::vector<MultiBuffer>& buffers) {
        run_io(keys, buffers);
        StoreBatchGetResult res;
        res.statuses.assign(keys.size(), 1);
        res.from_memory.assign(keys.size(), 1);
        res.source_location.assign(keys.size(), 0);
        res.bytes.reserve(buffers.size());
        for (const auto& b : buffers) {
          res.bytes.push_back(b.sizes.empty() ? 0 : b.sizes[0]);
        }
        return res;
      },
      [&](const std::vector<std::string>& keys,
          const std::vector<MultiBuffer>& buffers) {
        run_io(keys, buffers);
        return std::vector<uint8_t>(keys.size(), 1);
      });

  std::thread put_thread([&]() {
    const std::vector<std::string> keys = {"p0", "p1", "p2", "p3"};
    const std::vector<MultiBuffer> bufs = {
        make_test_buffer(144),
        make_test_buffer(144),
        make_test_buffer(40),
        make_test_buffer(40),
    };
    EXPECT_EQ(scheduler.submit_put(keys, bufs),
              (std::vector<uint8_t>{1, 1, 1, 1}));
  });

  const std::vector<std::string> get_keys = {
      "g0", "g1", "g2", "g3", "g4", "g5"};
  const std::vector<MultiBuffer> get_bufs = {
      make_test_buffer(144),
      make_test_buffer(40),
      make_test_buffer(40),
      make_test_buffer(40),
      make_test_buffer(40),
      make_test_buffer(40),
  };
  EXPECT_EQ(scheduler.submit_get(get_keys, get_bufs, nullptr),
            (std::vector<uint8_t>{1, 1, 1, 1, 1, 1}));
  put_thread.join();

  EXPECT_FALSE(exceeded_when_concurrent);
  EXPECT_LE(peak_inflight_bytes, kBudget);
  EXPECT_EQ(peak_workers, 2);
}

TEST(StoreIoSchedulerTest, EnvToggleControlsStoreIoSchedulerEnabled) {
  struct ScopedEnvGuard {
    std::string key;
    std::optional<std::string> prev;
    explicit ScopedEnvGuard(std::string k) : key(std::move(k)) {
      if (const char* v = std::getenv(key.c_str()); v != nullptr) {
        prev = std::string(v);
      }
    }
    ~ScopedEnvGuard() {
      if (prev.has_value()) {
        setenv(key.c_str(), prev->c_str(), /*overwrite=*/1);
      } else {
        unsetenv(key.c_str());
      }
    }
  };

  ScopedEnvGuard guard("XLLM_STORE_IO_SCHEDULER");
  unsetenv("XLLM_STORE_IO_SCHEDULER");
  EXPECT_TRUE(util::store_io_scheduler_enabled());

  setenv("XLLM_STORE_IO_SCHEDULER", "false", /*overwrite=*/1);
  EXPECT_FALSE(util::store_io_scheduler_enabled());

  setenv("XLLM_STORE_IO_SCHEDULER", "0", /*overwrite=*/1);
  EXPECT_FALSE(util::store_io_scheduler_enabled());

  setenv("XLLM_STORE_IO_SCHEDULER", "true", /*overwrite=*/1);
  EXPECT_TRUE(util::store_io_scheduler_enabled());

  setenv("XLLM_STORE_IO_SCHEDULER", "1", /*overwrite=*/1);
  EXPECT_TRUE(util::store_io_scheduler_enabled());
}

}  // namespace
}  // namespace xllm
