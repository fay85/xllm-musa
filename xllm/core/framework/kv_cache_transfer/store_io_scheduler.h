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

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/framework/kv_cache_transfer/kv_cache_store_transport.h"
#include "core/framework/kv_cache_transfer/kv_transfer_types.h"

namespace xllm {

struct StoreBatchGetResult {
  std::vector<uint8_t> statuses;
  std::vector<uint8_t> from_memory;
  std::vector<uint8_t> source_location;
  std::vector<uint64_t> bytes;
  uint64_t query_us = 0;
};

struct StoreBatchGetStats {
  std::string endpoint;
  size_t req_count = 0;
  size_t total_objects = 0;
  size_t hit_objects = 0;
  int32_t peak_inflight = 1;
  uint64_t batch_us = 0;
  StoreGetStats get;
};

struct StoreGetWindowStats {
  std::string endpoint;
  size_t batches = 0;
  size_t total_objects = 0;
  size_t hit_objects = 0;
  int32_t peak_inflight = 1;
  uint64_t window_us = 0;
  uint64_t read_bytes = 0;
};

std::string format_store_batch_get_log(const StoreBatchGetStats& stats);
std::string format_store_get_window_log(const StoreGetWindowStats& stats);

struct StoreIoSchedulerOptions {
  // Target byte ceiling per dispatched Store batch (default: partitioned from
  // MC_STORE_STAGING_MB across workers, bounded by MC_STORE_STAGING_CHUNK_MB).
  size_t max_batch_bytes = 0;
  // Global byte ceiling across all concurrently inflight Store batches
  // (default: 7/8 of MC_STORE_STAGING_MB when max_batch_bytes == 0, preventing
  // AB-BA staging pool deadlocks across workers).
  size_t max_inflight_bytes = 0;
  // Number of worker threads executing Store batches concurrently per rank.
  int32_t max_inflight = 0;
  // Maximum consecutive GET batches before yielding one PUT batch when PUTs
  // are queued.
  int32_t max_consecutive_gets_before_put = 4;
  // When true, skip remaining queued keys of a GET request once any earlier
  // key misses (matches contiguous prefix prefetch semantics).
  bool stop_on_miss = true;
  // Optional client/worker endpoint label used in batch GET stats logs.
  std::string endpoint;
  // Optional per-worker thread initializer (e.g. NPU ACL device binding).
  std::function<void()> thread_init;
  // Optional observers invoked after each dispatched GET batch or multi-batch
  // busy window completes.
  std::function<void(const StoreBatchGetStats&)> on_batch_get;
  std::function<void(const StoreGetWindowStats&)> on_get_window;
};

// Per-rank bounded-batch scheduler for Mooncake Store GET/PUT operations.
// Multiple caller threads enqueue requests; a small fixed pool of workers
// prioritizes GET over PUT and packs/splits blocks into staging-safe batches.
class StoreIoScheduler final {
 public:
  using BatchGetFn = std::function<StoreBatchGetResult(
      const std::vector<std::string>& keys,
      const std::vector<MultiBuffer>& buffers)>;
  using BatchPutFn = std::function<std::vector<uint8_t>(
      const std::vector<std::string>& keys,
      const std::vector<MultiBuffer>& buffers)>;

  StoreIoScheduler(StoreIoSchedulerOptions options,
                   BatchGetFn get_fn,
                   BatchPutFn put_fn);
  ~StoreIoScheduler();

  StoreIoScheduler(const StoreIoScheduler&) = delete;
  StoreIoScheduler& operator=(const StoreIoScheduler&) = delete;

  static size_t resolve_max_inflight_bytes(size_t configured_bytes);
  static size_t resolve_max_batch_bytes(size_t configured_bytes,
                                        int32_t worker_count = 0,
                                        size_t max_inflight_bytes = 0);
  static int32_t resolve_max_inflight(int32_t configured_inflight);

  std::vector<uint8_t> submit_get(const std::vector<std::string>& keys,
                                  const std::vector<MultiBuffer>& buffers,
                                  StoreGetStats* stats = nullptr);
  std::vector<uint8_t> submit_put(const std::vector<std::string>& keys,
                                  const std::vector<MultiBuffer>& buffers);
  void stop();

 private:
  struct RequestState;
  struct DispatchedBatch;

  std::vector<uint8_t> submit_request(bool is_get,
                                      const std::vector<std::string>& keys,
                                      const std::vector<MultiBuffer>& buffers,
                                      StoreGetStats* stats);
  void worker_loop();
  void drain_missed_gets_locked();
  size_t available_dispatch_bytes_locked() const;
  bool can_dispatch_queue_locked(
      const std::deque<std::shared_ptr<RequestState>>& queue,
      size_t budget_bytes) const;
  bool can_dispatch_locked();
  bool pop_next_batch_locked(DispatchedBatch* batch);
  bool pack_queue_locked(std::deque<std::shared_ptr<RequestState>>& queue,
                         bool is_get,
                         size_t budget_bytes,
                         DispatchedBatch* batch);
  void execute_batch(const DispatchedBatch& batch);

  size_t max_inflight_bytes_ = 0;
  size_t max_batch_bytes_ = 0;
  int32_t max_consecutive_gets_before_put_ = 4;
  bool stop_on_miss_ = true;
  std::string endpoint_;
  std::function<void()> thread_init_;
  std::function<void(const StoreBatchGetStats&)> on_batch_get_;
  std::function<void(const StoreGetWindowStats&)> on_get_window_;
  BatchGetFn get_fn_;
  BatchPutFn put_fn_;

  std::mutex stats_mutex_;
  int32_t active_get_batches_ = 0;
  int32_t window_peak_inflight_ = 0;
  size_t window_batches_ = 0;
  size_t window_total_objects_ = 0;
  size_t window_hit_objects_ = 0;
  uint64_t window_read_bytes_ = 0;
  std::chrono::steady_clock::time_point window_start_;
  std::vector<int32_t*> active_get_peaks_;

  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::deque<std::shared_ptr<RequestState>> get_queue_;
  std::deque<std::shared_ptr<RequestState>> put_queue_;
  size_t inflight_bytes_ = 0;
  int32_t active_workers_ = 0;
  int32_t consecutive_gets_ = 0;
  bool stopped_ = false;
  std::vector<std::thread> workers_;
};

}  // namespace xllm
