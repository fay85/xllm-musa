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

#include "framework/kv_cache_transfer/prefetch_result.h"

#include <gtest/gtest.h>

#include <optional>

namespace xllm {

TEST(PrefetchResultTest, WaitsForAllWorkersAndUsesShortestPrefix) {
  for (const size_t prefix : {0u, 3u, 512u}) {
    size_t completions = 0;
    PrefetchResult result(2, 512, [&](PrefetchSummary summary) {
      ++completions;
      EXPECT_EQ(summary.prefix, prefix);
      EXPECT_FALSE(summary.unconfirmed_writes);
      EXPECT_EQ(summary.stop_reason,
                prefix == 512 ? PrefetchStopReason::COMPLETE
                              : PrefetchStopReason::MISS);
    });
    result.complete(prefix);
    EXPECT_EQ(completions, 0u);
    result.complete(512);
    EXPECT_EQ(completions, 1u);
  }
}

TEST(PrefetchResultTest, DistinguishesRejectedAndUnconfirmedWrites) {
  for (bool unconfirmed : {false, true}) {
    size_t completions = 0;
    PrefetchResult result(2, 8, [&](PrefetchSummary summary) {
      ++completions;
      EXPECT_EQ(summary.prefix, 0u);
      EXPECT_EQ(summary.stop_reason, PrefetchStopReason::WORKER_FAILED);
      EXPECT_EQ(summary.unconfirmed_writes, unconfirmed);
    });
    result.complete(0, false, unconfirmed);
    EXPECT_EQ(completions, 0u);
    result.complete(5);
    EXPECT_EQ(completions, 1u);
  }
}

TEST(PrefetchResultTest, AggregatesWorkerStatsAcrossWorkersAndFormatsLog) {
  std::optional<PrefetchSummary> summary;
  PrefetchResult result(/*worker_count=*/2,
                        /*block_count=*/8,
                        [&](PrefetchSummary s) { summary = std::move(s); },
                        /*worker_ranks=*/{2, 10});

  PrefetchWorkerStats w0;
  w0.requested_blocks = 8;
  w0.hit_blocks = 8;
  w0.prefetch_queue_wait_us = 100;
  w0.mooncake_get_us = 20000;
  w0.total_us = 21000;
  w0.get.read_bytes = 64ULL * 1024 * 1024;
  w0.get.memory_objects = 4;
  w0.get.memory_bytes = 32ULL * 1024 * 1024;
  w0.get.disk_objects = 4;
  w0.get.disk_bytes = 32ULL * 1024 * 1024;
  w0.get.local_objects = 2;
  w0.get.local_bytes = 16ULL * 1024 * 1024;
  w0.get.remote_objects = 6;
  w0.get.remote_bytes = 48ULL * 1024 * 1024;
  w0.get.mooncake_query_us = 500;
  w0.get.store_queue_wait_us = 1200;

  PrefetchWorkerStats w1;
  w1.requested_blocks = 8;
  w1.hit_blocks = 6;
  w1.prefetch_queue_wait_us = 250;
  w1.mooncake_get_us = 40000;
  w1.total_us = 42000;
  w1.get.read_bytes = 64ULL * 1024 * 1024;
  w1.get.memory_objects = 6;
  w1.get.memory_bytes = 48ULL * 1024 * 1024;
  w1.get.disk_objects = 2;
  w1.get.disk_bytes = 16ULL * 1024 * 1024;
  w1.get.local_objects = 4;
  w1.get.local_bytes = 32ULL * 1024 * 1024;
  w1.get.remote_objects = 4;
  w1.get.remote_bytes = 32ULL * 1024 * 1024;
  w1.get.location_unknown_objects = 1;
  w1.get.mooncake_query_us = 900;
  w1.get.store_queue_wait_us = 3500;

  result.complete(/*prefix=*/8, /*worker_ok=*/true, false, w0);
  result.complete(/*prefix=*/6, /*worker_ok=*/true, false, w1);

  ASSERT_TRUE(summary.has_value());
  EXPECT_EQ(summary->prefix, 6u);
  EXPECT_EQ(summary->stop_reason, PrefetchStopReason::MISS);
  EXPECT_EQ(summary->worker_count, 2u);
  EXPECT_EQ(summary->worker_stats.requested_blocks, 8u);
  EXPECT_EQ(summary->worker_stats.hit_blocks, 6u);
  EXPECT_EQ(summary->worker_stats.prefetch_queue_wait_us, 250u);
  EXPECT_EQ(summary->worker_stats.mooncake_get_us, 40000u);
  EXPECT_EQ(summary->worker_stats.total_us, 42000u);
  EXPECT_EQ(summary->worker_stats.get.read_bytes, 128ULL * 1024 * 1024);
  EXPECT_EQ(summary->worker_stats.get.memory_objects, 10u);
  EXPECT_EQ(summary->worker_stats.get.memory_bytes, 80ULL * 1024 * 1024);
  EXPECT_EQ(summary->worker_stats.get.disk_objects, 6u);
  EXPECT_EQ(summary->worker_stats.get.disk_bytes, 48ULL * 1024 * 1024);
  EXPECT_EQ(summary->worker_stats.get.local_objects, 6u);
  EXPECT_EQ(summary->worker_stats.get.local_bytes, 48ULL * 1024 * 1024);
  EXPECT_EQ(summary->worker_stats.get.remote_objects, 10u);
  EXPECT_EQ(summary->worker_stats.get.remote_bytes, 80ULL * 1024 * 1024);
  EXPECT_EQ(summary->worker_stats.get.location_unknown_objects, 1u);
  EXPECT_EQ(summary->worker_stats.get.mooncake_query_us, 900u);
  EXPECT_EQ(summary->worker_stats.get.store_queue_wait_us, 3500u);

  StorePrefetchLogInfo info;
  info.request_id = "req-1";
  info.dp_rank = 0;
  info.prompt_tokens = 2048;
  info.target_tokens = 1920;
  info.host_hit_tokens = 512;
  info.store_hit_tokens = 768;
  info.probe_status = "hit";
  info.probe_kv_hit = 8;
  info.probe_kv_total = 11;
  info.has_linear = true;
  info.probe_linear_hit = 1;
  info.probe_linear_total = 2;
  info.has_swa = false;
  info.probe_selected_blocks = 8;
  info.probe_rpc_ms = 1.25;
  info.get_expected_blocks = 8;
  info.get_prefix_blocks = 6;
  info.prefetch_ms = 50.0;
  info.total_ms = 52.0;
  info.stop_reason = summary->stop_reason;
  info.worker_stats = summary->worker_stats;
  info.worker_count = summary->worker_count;
  info.worker_ranks = summary->worker_ranks;

  const std::string line =
      format_store_prefetch_log(info, /*hbm_hit_tokens=*/256);
  EXPECT_NE(line.find("io_ranks: 2,10"), std::string::npos);
  EXPECT_NE(line.find("hbm_hit_tokens: 256"), std::string::npos);
  EXPECT_NE(line.find("host_hit_tokens: 512"), std::string::npos);
  EXPECT_NE(line.find("store_hit_tokens: 768"), std::string::npos);
  EXPECT_NE(line.find("probe_kv: 8/11"), std::string::npos);
  EXPECT_NE(line.find("probe_linear: 1/2"), std::string::npos);
  EXPECT_NE(line.find("probe_swa: na"), std::string::npos);
  EXPECT_NE(line.find("read_bytes: 128.00MiB"), std::string::npos);
  EXPECT_NE(line.find("disk_bytes: 48.00MiB"), std::string::npos);
  EXPECT_NE(line.find("prefetch_queue_wait: 0.25ms"), std::string::npos);
  EXPECT_NE(line.find("store_queue_wait: 3.50ms"), std::string::npos);
  EXPECT_NE(line.find("mooncake_get_time: 40.00ms"), std::string::npos);
  EXPECT_NE(line.find("mooncake_query_time: 0.90ms"), std::string::npos);
  EXPECT_NE(line.find("prefetch_time: 50.00ms"), std::string::npos);
  EXPECT_NE(line.find("mooncake_get_bw: 3.12GiB/s"), std::string::npos);
  EXPECT_EQ(line.find("worker_total"), std::string::npos);
  EXPECT_EQ(line.find(", get_bw:"), std::string::npos);
  EXPECT_EQ(line.find("local_objects"), std::string::npos);
  EXPECT_EQ(line.find("remote_objects"), std::string::npos);
}

}  // namespace xllm
