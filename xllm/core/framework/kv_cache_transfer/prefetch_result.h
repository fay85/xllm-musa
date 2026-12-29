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

#pragma once

#include <glog/logging.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/kv_cache_transfer/kv_transfer_types.h"
#include "framework/model/model_input_params.h"

namespace xllm {

class StoragePrefetchRequest final {
 public:
  // Identifies the owning request in worker-side prefetch logs.
  std::string request_id;
  std::vector<BlockTransferInfo> blocks;

  bool valid() const {
    return !blocks.empty() &&
           std::all_of(
               blocks.begin(), blocks.end(), [](const BlockTransferInfo& info) {
                 return info.transfer_type == TransferType::G2H;
               });
  }

  size_t block_count() const { return blocks.size(); }
};

struct PrefetchSummary final {
  size_t prefix = 0;
  bool unconfirmed_writes = false;

  // Measurement fields, valid even when a worker failed.
  PrefetchStopReason stop_reason = PrefetchStopReason::COMPLETE;
  double latency_ms = 0.0;
  PrefetchWorkerStats worker_stats;
  size_t worker_count = 0;
  std::vector<uint32_t> worker_ranks;
};

class PrefetchResult final {
 public:
  using DoneCallback = std::function<void(PrefetchSummary)>;

  PrefetchResult(size_t worker_count,
                 size_t block_count,
                 DoneCallback done,
                 std::vector<uint32_t> worker_ranks = {})
      : remaining_(worker_count),
        block_count_(block_count),
        done_(std::move(done)) {
    CHECK_GT(worker_count, 0u);
    CHECK_GT(block_count, 0u);
    CHECK(done_);
    summary_.prefix = block_count;
    summary_.worker_ranks = std::move(worker_ranks);
  }

  void complete(size_t prefix,
                bool worker_ok = true,
                bool unconfirmed_writes = false,
                const PrefetchWorkerStats& worker_stats = {}) {
    DoneCallback done;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      CHECK_GT(remaining_, 0u);
      if (!worker_ok || prefix > block_count_ || unconfirmed_writes) {
        summary_.stop_reason = PrefetchStopReason::WORKER_FAILED;
        summary_.unconfirmed_writes |= unconfirmed_writes;
        prefix = 0;
      } else if (prefix < block_count_ &&
                 summary_.stop_reason == PrefetchStopReason::COMPLETE) {
        summary_.stop_reason = PrefetchStopReason::MISS;
      }
      summary_.prefix = std::min(summary_.prefix, prefix);
      PrefetchWorkerStats& agg = summary_.worker_stats;
      const bool first_worker = summary_.worker_count == 0;
      ++summary_.worker_count;
      agg.requested_blocks =
          std::max(agg.requested_blocks, worker_stats.requested_blocks);
      agg.hit_blocks = first_worker
                           ? worker_stats.hit_blocks
                           : std::min(agg.hit_blocks, worker_stats.hit_blocks);
      agg.prefetch_queue_wait_us = std::max(
          agg.prefetch_queue_wait_us, worker_stats.prefetch_queue_wait_us);
      agg.mooncake_get_us =
          std::max(agg.mooncake_get_us, worker_stats.mooncake_get_us);
      agg.total_us = std::max(agg.total_us, worker_stats.total_us);
      agg.get.read_bytes += worker_stats.get.read_bytes;
      agg.get.memory_objects += worker_stats.get.memory_objects;
      agg.get.memory_bytes += worker_stats.get.memory_bytes;
      agg.get.disk_objects += worker_stats.get.disk_objects;
      agg.get.disk_bytes += worker_stats.get.disk_bytes;
      agg.get.local_objects += worker_stats.get.local_objects;
      agg.get.local_bytes += worker_stats.get.local_bytes;
      agg.get.remote_objects += worker_stats.get.remote_objects;
      agg.get.remote_bytes += worker_stats.get.remote_bytes;
      agg.get.location_unknown_objects +=
          worker_stats.get.location_unknown_objects;
      agg.get.mooncake_query_us = std::max(agg.get.mooncake_query_us,
                                           worker_stats.get.mooncake_query_us);
      agg.get.store_queue_wait_us = std::max(
          agg.get.store_queue_wait_us, worker_stats.get.store_queue_wait_us);
      if (--remaining_ != 0) {
        return;
      }
      done = std::move(done_);
    }
    done(std::move(summary_));
  }

 private:
  std::mutex mutex_;
  size_t remaining_;
  const size_t block_count_;
  DoneCallback done_;
  PrefetchSummary summary_;
};

}  // namespace xllm
