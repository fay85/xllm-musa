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

#include "core/framework/kv_cache_transfer/store_io_scheduler.h"

#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <exception>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <string_view>
#include <unordered_set>
#include <utility>

#include "core/util/env_var.h"

namespace xllm {
namespace {

constexpr int64_t kDefaultStagingMb = 256;
constexpr int64_t kMaxStagingMb = 2048;
constexpr int64_t kDefaultChunkMb = 256;
constexpr int32_t kDefaultMaxInflight = 2;
constexpr int32_t kMaxInflightCap = 8;
constexpr size_t kMiB = size_t{1024} * 1024;

size_t buffer_bytes(const MultiBuffer& buffer) {
  size_t total = 0;
  for (const size_t size : buffer.sizes) {
    if (size > std::numeric_limits<size_t>::max() - total) {
      return std::numeric_limits<size_t>::max();
    }
    total += size;
  }
  return total;
}

}  // namespace

struct StoreIoScheduler::RequestState {
  const std::vector<std::string>* keys = nullptr;
  const std::vector<MultiBuffer>* buffers = nullptr;
  std::vector<size_t> item_bytes;
  StoreGetStats* stats = nullptr;
  size_t next_index = 0;
  std::chrono::steady_clock::time_point enqueued_at;
  bool first_dispatched = false;
  uint64_t queue_wait_us = 0;

  std::mutex mutex;
  std::condition_variable cv;
  std::vector<uint8_t> statuses;
  size_t remaining = 0;
  bool done = false;
  std::atomic<bool> prefix_missed{false};
  std::exception_ptr exception;

  void complete_items(size_t count, std::exception_ptr err = nullptr) {
    if (count == 0) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex);
    if (err && !exception) {
      exception = err;
    }
    if (remaining <= count) {
      remaining = 0;
      done = true;
      cv.notify_one();
    } else {
      remaining -= count;
    }
  }
};

struct StoreIoScheduler::DispatchedBatch {
  struct ItemRef {
    std::shared_ptr<RequestState> request;
    size_t item_index = 0;
  };

  bool is_get = true;
  size_t total_bytes = 0;
  std::vector<std::string> keys;
  std::vector<MultiBuffer> buffers;
  std::vector<ItemRef> refs;
};

size_t StoreIoScheduler::resolve_max_inflight_bytes(size_t configured_bytes) {
  if (configured_bytes > 0) {
    return configured_bytes;
  }
  const int64_t staging_mb = std::clamp<int64_t>(
      util::get_int_env("MC_STORE_STAGING_MB", kDefaultStagingMb),
      1,
      kMaxStagingMb);
  const size_t staging_bytes = static_cast<size_t>(staging_mb) * kMiB;
  // Reserve 1/8 headroom for Mooncake OffsetAllocator SmallFloat bin rounding
  // and allocator fragmentation so concurrent workers never exhaust staging.
  const size_t safe_bytes = (staging_bytes / 8) * 7;
  return std::max(kMiB, safe_bytes);
}

size_t StoreIoScheduler::resolve_max_batch_bytes(size_t configured_bytes,
                                                 int32_t worker_count,
                                                 size_t max_inflight_bytes) {
  if (configured_bytes > 0) {
    return configured_bytes;
  }
  const int32_t workers =
      worker_count > 0 ? worker_count : resolve_max_inflight(0);
  const size_t inflight_budget = max_inflight_bytes > 0
                                     ? max_inflight_bytes
                                     : resolve_max_inflight_bytes(0);
  // Bound each worker batch to inflight_budget / (2 * workers) when concurrent
  // workers share Mooncake's contiguous OffsetAllocator staging pool so a
  // mid-pool allocation never bisects free space below another worker's batch
  // (e.g. 56 MiB on default 256 MiB / 2 workers; full 256 MiB on 2048 MiB).
  const size_t divisor = workers > 1 ? static_cast<size_t>(workers) * 2 : 1;
  const size_t per_worker_budget = std::max(kMiB, inflight_budget / divisor);
  const int64_t chunk_mb = std::max<int64_t>(
      1, util::get_int_env("MC_STORE_STAGING_CHUNK_MB", kDefaultChunkMb));
  const size_t chunk_bytes = static_cast<size_t>(chunk_mb) * kMiB;
  return std::min(per_worker_budget, chunk_bytes);
}

int32_t StoreIoScheduler::resolve_max_inflight(int32_t configured_inflight) {
  int64_t value = configured_inflight;
  if (value <= 0) {
    value =
        util::get_int_env("XLLM_STORE_IO_MAX_INFLIGHT", kDefaultMaxInflight);
  }
  return static_cast<int32_t>(std::clamp<int64_t>(value, 1, kMaxInflightCap));
}

std::string format_store_batch_get_log(const StoreBatchGetStats& stats) {
  const double batch_ms = static_cast<double>(stats.batch_us) / 1e3;
  const double query_ms =
      static_cast<double>(stats.get.mooncake_query_us) / 1e3;
  const double transfer_ms = std::max(0.0, batch_ms - query_ms);
  const double batch_bw =
      prefetch_compute_bw_gibs(stats.get.read_bytes, batch_ms);
  const double transfer_bw =
      prefetch_compute_bw_gibs(stats.get.read_bytes, transfer_ms);
  std::ostringstream out;
  out << std::fixed << std::setprecision(2) << "[StoreBatchGet] endpoint: "
      << (stats.endpoint.empty() ? "unknown" : stats.endpoint)
      << ", inflight: " << stats.peak_inflight << ", reqs: " << stats.req_count
      << ", objs: " << stats.hit_objects << "/" << stats.total_objects
      << ", read_bytes: " << prefetch_bytes_to_mib(stats.get.read_bytes)
      << "MiB, mem_bytes: " << prefetch_bytes_to_mib(stats.get.memory_bytes)
      << "MiB, disk_bytes: " << prefetch_bytes_to_mib(stats.get.disk_bytes)
      << "MiB, local_bytes: " << prefetch_bytes_to_mib(stats.get.local_bytes)
      << "MiB, remote_bytes: " << prefetch_bytes_to_mib(stats.get.remote_bytes)
      << "MiB, query_time: " << query_ms << "ms, transfer_time: " << transfer_ms
      << "ms, batch_time: " << batch_ms << "ms, transfer_bw: " << transfer_bw
      << "GiB/s, batch_bw: " << batch_bw << "GiB/s";
  return out.str();
}

std::string format_store_get_window_log(const StoreGetWindowStats& stats) {
  const double window_ms = static_cast<double>(stats.window_us) / 1e3;
  const double window_bw =
      prefetch_compute_bw_gibs(stats.read_bytes, window_ms);
  std::ostringstream out;
  out << std::fixed << std::setprecision(2)
      << "[StoreBatchGetWindow] endpoint: "
      << (stats.endpoint.empty() ? "unknown" : stats.endpoint)
      << ", batches: " << stats.batches
      << ", peak_inflight: " << stats.peak_inflight
      << ", objs: " << stats.hit_objects << "/" << stats.total_objects
      << ", read_bytes: " << prefetch_bytes_to_mib(stats.read_bytes)
      << "MiB, window_time: " << window_ms << "ms, window_bw: " << window_bw
      << "GiB/s";
  return out.str();
}

StoreIoScheduler::StoreIoScheduler(StoreIoSchedulerOptions options,
                                   BatchGetFn get_fn,
                                   BatchPutFn put_fn)
    : max_consecutive_gets_before_put_(
          std::max<int32_t>(1, options.max_consecutive_gets_before_put)),
      stop_on_miss_(options.stop_on_miss),
      endpoint_(std::move(options.endpoint)),
      thread_init_(std::move(options.thread_init)),
      on_batch_get_(std::move(options.on_batch_get)),
      on_get_window_(std::move(options.on_get_window)),
      get_fn_(std::move(get_fn)),
      put_fn_(std::move(put_fn)) {
  const int32_t worker_count = resolve_max_inflight(options.max_inflight);
  if (options.max_inflight_bytes > 0) {
    max_inflight_bytes_ = options.max_inflight_bytes;
  } else if (options.max_batch_bytes > 0) {
    const size_t w = static_cast<size_t>(worker_count);
    max_inflight_bytes_ =
        options.max_batch_bytes > std::numeric_limits<size_t>::max() / w
            ? std::numeric_limits<size_t>::max()
            : options.max_batch_bytes * w;
  } else {
    max_inflight_bytes_ = resolve_max_inflight_bytes(0);
  }
  max_batch_bytes_ = resolve_max_batch_bytes(
      options.max_batch_bytes, worker_count, max_inflight_bytes_);
  workers_.reserve(static_cast<size_t>(worker_count));
  for (int32_t i = 0; i < worker_count; ++i) {
    workers_.emplace_back(&StoreIoScheduler::worker_loop, this);
  }
}

StoreIoScheduler::~StoreIoScheduler() { stop(); }

void StoreIoScheduler::stop() {
  std::deque<std::shared_ptr<RequestState>> pending_gets;
  std::deque<std::shared_ptr<RequestState>> pending_puts;
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (stopped_) {
      return;
    }
    stopped_ = true;
    pending_gets.swap(get_queue_);
    pending_puts.swap(put_queue_);
  }
  queue_cv_.notify_all();
  for (std::thread& worker : workers_) {
    if (worker.joinable()) {
      worker.join();
    }
  }
  workers_.clear();
  for (const auto& req : pending_gets) {
    req->complete_items(req->keys->size() - req->next_index);
  }
  for (const auto& req : pending_puts) {
    req->complete_items(req->keys->size() - req->next_index);
  }
}

std::vector<uint8_t> StoreIoScheduler::submit_get(
    const std::vector<std::string>& keys,
    const std::vector<MultiBuffer>& buffers,
    StoreGetStats* stats) {
  return submit_request(/*is_get=*/true, keys, buffers, stats);
}

std::vector<uint8_t> StoreIoScheduler::submit_put(
    const std::vector<std::string>& keys,
    const std::vector<MultiBuffer>& buffers) {
  return submit_request(/*is_get=*/false, keys, buffers, nullptr);
}

std::vector<uint8_t> StoreIoScheduler::submit_request(
    bool is_get,
    const std::vector<std::string>& keys,
    const std::vector<MultiBuffer>& buffers,
    StoreGetStats* stats) {
  if (keys.empty() || keys.size() != buffers.size()) {
    return std::vector<uint8_t>(keys.size(), 0);
  }
  auto req = std::make_shared<RequestState>();
  req->keys = &keys;
  req->buffers = &buffers;
  req->stats = stats;
  req->statuses.assign(keys.size(), 0);
  req->remaining = keys.size();
  req->item_bytes.reserve(buffers.size());
  for (const MultiBuffer& buffer : buffers) {
    req->item_bytes.push_back(buffer_bytes(buffer));
  }

  req->enqueued_at = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (stopped_) {
      return req->statuses;
    }
    (is_get ? get_queue_ : put_queue_).push_back(req);
  }
  queue_cv_.notify_one();

  std::unique_lock<std::mutex> wait_lock(req->mutex);
  req->cv.wait(wait_lock, [&req]() { return req->done; });
  if (is_get && stats != nullptr) {
    stats->store_queue_wait_us += req->queue_wait_us;
  }
  if (req->exception) {
    std::rethrow_exception(req->exception);
  }
  return std::move(req->statuses);
}

void StoreIoScheduler::drain_missed_gets_locked() {
  if (!stop_on_miss_) {
    return;
  }
  while (!get_queue_.empty()) {
    std::shared_ptr<RequestState> req = get_queue_.front();
    if (!req->prefix_missed.load(std::memory_order_relaxed)) {
      break;
    }
    const size_t skipped = req->keys->size() - req->next_index;
    req->next_index = req->keys->size();
    get_queue_.pop_front();
    req->complete_items(skipped);
  }
}

size_t StoreIoScheduler::available_dispatch_bytes_locked() const {
  if (active_workers_ == 0) {
    return max_batch_bytes_;
  }
  if (active_workers_ == 1 && inflight_bytes_ > max_batch_bytes_) {
    // An oversized single-item batch (> max_batch_bytes_) runs exclusively so
    // it cannot fragment the staging pool for a concurrent worker.
    return 0;
  }
  if (inflight_bytes_ >= max_inflight_bytes_) {
    return 0;
  }
  return std::min(max_batch_bytes_, max_inflight_bytes_ - inflight_bytes_);
}

bool StoreIoScheduler::can_dispatch_queue_locked(
    const std::deque<std::shared_ptr<RequestState>>& queue,
    size_t budget_bytes) const {
  if (queue.empty()) {
    return false;
  }
  if (active_workers_ == 0) {
    return true;
  }
  const std::shared_ptr<RequestState>& head = queue.front();
  if (head->next_index >= head->keys->size()) {
    return true;
  }
  return head->item_bytes[head->next_index] <= budget_bytes;
}

bool StoreIoScheduler::can_dispatch_locked() {
  drain_missed_gets_locked();
  const size_t budget = available_dispatch_bytes_locked();
  return can_dispatch_queue_locked(get_queue_, budget) ||
         can_dispatch_queue_locked(put_queue_, budget);
}

void StoreIoScheduler::worker_loop() {
  if (thread_init_) {
    thread_init_();
  }
  while (true) {
    DispatchedBatch batch;
    {
      std::unique_lock<std::mutex> lock(queue_mutex_);
      queue_cv_.wait(lock,
                     [this]() { return stopped_ || can_dispatch_locked(); });
      if (stopped_) {
        return;
      }
      if (!pop_next_batch_locked(&batch)) {
        continue;
      }
      inflight_bytes_ += batch.total_bytes;
      ++active_workers_;
      if (can_dispatch_locked()) {
        queue_cv_.notify_one();
      }
    }
    struct InflightReleaseGuard {
      StoreIoScheduler* self;
      size_t bytes;
      ~InflightReleaseGuard() {
        {
          std::lock_guard<std::mutex> lock(self->queue_mutex_);
          self->inflight_bytes_ = self->inflight_bytes_ >= bytes
                                      ? self->inflight_bytes_ - bytes
                                      : 0;
          --self->active_workers_;
        }
        self->queue_cv_.notify_all();
      }
    } release_guard{this, batch.total_bytes};
    execute_batch(batch);
  }
}

bool StoreIoScheduler::pop_next_batch_locked(DispatchedBatch* batch) {
  drain_missed_gets_locked();
  const size_t budget = available_dispatch_bytes_locked();
  const bool get_ready = can_dispatch_queue_locked(get_queue_, budget);
  const bool put_ready = can_dispatch_queue_locked(put_queue_, budget);
  const bool prefer_put =
      put_ready &&
      (!get_ready || consecutive_gets_ >= max_consecutive_gets_before_put_);
  if (!prefer_put && get_ready &&
      pack_queue_locked(get_queue_, /*is_get=*/true, budget, batch)) {
    ++consecutive_gets_;
    return true;
  }
  if (put_ready &&
      pack_queue_locked(put_queue_, /*is_get=*/false, budget, batch)) {
    consecutive_gets_ = 0;
    return true;
  }
  if (prefer_put && get_ready &&
      pack_queue_locked(get_queue_, /*is_get=*/true, budget, batch)) {
    ++consecutive_gets_;
    return true;
  }
  return false;
}

bool StoreIoScheduler::pack_queue_locked(
    std::deque<std::shared_ptr<RequestState>>& queue,
    bool is_get,
    size_t budget_bytes,
    DispatchedBatch* batch) {
  batch->is_get = is_get;
  batch->total_bytes = 0;
  batch->keys.clear();
  batch->buffers.clear();
  batch->refs.clear();

  std::unordered_set<std::string_view> seen_keys;
  size_t batch_bytes = 0;

  while (!queue.empty()) {
    std::shared_ptr<RequestState> req = queue.front();
    if (is_get && stop_on_miss_ &&
        req->prefix_missed.load(std::memory_order_relaxed)) {
      const size_t skipped = req->keys->size() - req->next_index;
      req->next_index = req->keys->size();
      queue.pop_front();
      req->complete_items(skipped);
      continue;
    }

    bool stopped_early = false;
    while (req->next_index < req->keys->size()) {
      const size_t idx = req->next_index;
      const std::string& key = (*req->keys)[idx];
      const size_t item_size = req->item_bytes[idx];
      const bool fits_budget =
          item_size <= budget_bytes && batch_bytes <= budget_bytes - item_size;
      if (batch->keys.empty()) {
        // Always allow a single oversized item when no other worker is active;
        // when another worker is active, wait so concurrent staging never
        // exceeds max_inflight_bytes_.
        if (active_workers_ > 0 && !fits_budget) {
          stopped_early = true;
          break;
        }
      } else if (!fits_budget || seen_keys.find(key) != seen_keys.end()) {
        stopped_early = true;
        break;
      }
      if (is_get && !req->first_dispatched) {
        req->first_dispatched = true;
        const std::chrono::steady_clock::time_point dispatch_time =
            std::chrono::steady_clock::now();
        req->queue_wait_us = static_cast<uint64_t>(std::max<int64_t>(
            0,
            std::chrono::duration_cast<std::chrono::microseconds>(
                dispatch_time - req->enqueued_at)
                .count()));
      }
      seen_keys.emplace(key);
      batch->keys.push_back(key);
      batch->buffers.push_back((*req->buffers)[idx]);
      batch->refs.push_back({req, idx});
      batch_bytes += item_size;
      ++req->next_index;
    }

    if (req->next_index == req->keys->size()) {
      queue.pop_front();
    }
    if (stopped_early) {
      break;
    }
  }
  batch->total_bytes = batch_bytes;
  return !batch->keys.empty();
}

void StoreIoScheduler::execute_batch(const DispatchedBatch& batch) {
  if (batch.is_get) {
    const bool log_stats = util::store_prefetch_stats_enabled();
    const bool track_stats =
        log_stats || on_batch_get_ != nullptr || on_get_window_ != nullptr;
    int32_t batch_peak_inflight = 1;
    std::chrono::steady_clock::time_point batch_start;
    if (track_stats) {
      batch_start = std::chrono::steady_clock::now();
      std::lock_guard<std::mutex> lock(stats_mutex_);
      if (active_get_batches_ == 0) {
        window_start_ = batch_start;
        window_peak_inflight_ = 0;
        window_batches_ = 0;
        window_total_objects_ = 0;
        window_hit_objects_ = 0;
        window_read_bytes_ = 0;
      }
      ++active_get_batches_;
      batch_peak_inflight = active_get_batches_;
      window_peak_inflight_ =
          std::max(window_peak_inflight_, active_get_batches_);
      active_get_peaks_.push_back(&batch_peak_inflight);
      for (int32_t* peak : active_get_peaks_) {
        *peak = std::max(*peak, active_get_batches_);
      }
    }

    StoreBatchGetResult result;
    std::exception_ptr err;
    try {
      result = get_fn_(batch.keys, batch.buffers);
    } catch (...) {
      err = std::current_exception();
    }

    if (track_stats) {
      const std::chrono::steady_clock::time_point batch_end =
          std::chrono::steady_clock::now();
      StoreBatchGetStats batch_stats;
      if (!err) {
        batch_stats.endpoint = endpoint_;
        batch_stats.total_objects = batch.keys.size();
        batch_stats.batch_us = static_cast<uint64_t>(std::max<int64_t>(
            0,
            std::chrono::duration_cast<std::chrono::microseconds>(batch_end -
                                                                  batch_start)
                .count()));
        batch_stats.get.mooncake_query_us = result.query_us;
        std::unordered_set<const RequestState*> unique_reqs;
        for (size_t i = 0; i < batch.refs.size(); ++i) {
          unique_reqs.emplace(batch.refs[i].request.get());
          const uint8_t hit =
              (i < result.statuses.size() && result.statuses[i] != 0) ? 1 : 0;
          if (hit != 0) {
            ++batch_stats.hit_objects;
            if (i < result.from_memory.size() &&
                i < result.source_location.size() && i < result.bytes.size()) {
              batch_stats.get.record_read(result.from_memory[i] != 0,
                                          result.source_location[i],
                                          result.bytes[i]);
            }
          }
        }
        batch_stats.req_count = unique_reqs.size();
      }

      std::optional<StoreGetWindowStats> closed_window;
      {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        batch_stats.peak_inflight = batch_peak_inflight;
        const auto peak_it = std::find(active_get_peaks_.begin(),
                                       active_get_peaks_.end(),
                                       &batch_peak_inflight);
        if (peak_it != active_get_peaks_.end()) {
          *peak_it = active_get_peaks_.back();
          active_get_peaks_.pop_back();
        }
        if (!err) {
          ++window_batches_;
          window_total_objects_ += batch_stats.total_objects;
          window_hit_objects_ += batch_stats.hit_objects;
          window_read_bytes_ += batch_stats.get.read_bytes;
        }
        --active_get_batches_;
        if (active_get_batches_ == 0 && window_batches_ > 1) {
          StoreGetWindowStats window_stats;
          window_stats.endpoint = endpoint_;
          window_stats.batches = window_batches_;
          window_stats.total_objects = window_total_objects_;
          window_stats.hit_objects = window_hit_objects_;
          window_stats.peak_inflight = window_peak_inflight_;
          window_stats.read_bytes = window_read_bytes_;
          window_stats.window_us = static_cast<uint64_t>(std::max<int64_t>(
              0,
              std::chrono::duration_cast<std::chrono::microseconds>(
                  batch_end - window_start_)
                  .count()));
          closed_window = std::move(window_stats);
        }
      }

      if (!err) {
        if (log_stats) {
          LOG(INFO) << format_store_batch_get_log(batch_stats);
        }
        if (on_batch_get_ != nullptr) {
          on_batch_get_(batch_stats);
        }
      }
      if (closed_window.has_value()) {
        if (log_stats) {
          LOG(INFO) << format_store_get_window_log(*closed_window);
        }
        if (on_get_window_ != nullptr) {
          on_get_window_(*closed_window);
        }
      }
    }

    std::unordered_set<RequestState*> query_recorded;
    for (size_t i = 0; i < batch.refs.size(); ++i) {
      const DispatchedBatch::ItemRef& ref = batch.refs[i];
      RequestState& req = *ref.request;
      std::lock_guard<std::mutex> lock(req.mutex);
      if (err) {
        if (!req.exception) {
          req.exception = err;
        }
      } else {
        const uint8_t hit =
            (i < result.statuses.size() && result.statuses[i] != 0) ? 1 : 0;
        req.statuses[ref.item_index] = hit;
        if (hit == 0 && stop_on_miss_) {
          req.prefix_missed.store(true, std::memory_order_relaxed);
        }
        if (req.stats != nullptr) {
          if (query_recorded.emplace(&req).second) {
            req.stats->mooncake_query_us += result.query_us;
          }
          if (hit != 0 && i < result.from_memory.size() &&
              i < result.source_location.size() && i < result.bytes.size()) {
            req.stats->record_read(result.from_memory[i] != 0,
                                   result.source_location[i],
                                   result.bytes[i]);
          }
        }
      }
      if (req.remaining <= 1) {
        req.remaining = 0;
        req.done = true;
        req.cv.notify_one();
      } else {
        --req.remaining;
      }
    }
    return;
  }

  std::vector<uint8_t> statuses;
  std::exception_ptr err;
  try {
    statuses = put_fn_(batch.keys, batch.buffers);
  } catch (...) {
    err = std::current_exception();
  }
  for (size_t i = 0; i < batch.refs.size(); ++i) {
    const DispatchedBatch::ItemRef& ref = batch.refs[i];
    RequestState& req = *ref.request;
    std::lock_guard<std::mutex> lock(req.mutex);
    if (err) {
      if (!req.exception) {
        req.exception = err;
      }
    } else if (i < statuses.size()) {
      req.statuses[ref.item_index] = statuses[i];
    }
    if (req.remaining <= 1) {
      req.remaining = 0;
      req.done = true;
      req.cv.notify_one();
    } else {
      --req.remaining;
    }
  }
}

}  // namespace xllm
