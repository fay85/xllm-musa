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

#include "core/runtime/engine_state_sampler.h"

#include <glog/logging.h>

#include <chrono>
#include <utility>

#include "framework/block/block_manager_pool.h"
#include "scheduler/dp_request_load.h"
#include "scheduler/scheduler.h"

namespace xllm {

void EngineStateSampler::start(int32_t interval_ms, const DPRequestLoad* load) {
  if (interval_ms <= 0 || thread_.joinable()) {
    return;
  }
  load_ = load;
  stopped_.store(false);
  thread_ = std::thread(&EngineStateSampler::run, this, interval_ms);
}

void EngineStateSampler::stop() {
  if (thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopped_.store(true);
    }
    wake_.notify_all();
    if (load_) {
      load_->wake_sampler();
    }
    thread_.join();
  }
  // A new scheduler starts its load ledger at zero, including after a
  // restart from heartbeat-only mode where no worker thread was created.
  std::lock_guard<std::mutex> lock(mutex_);
  load_ = nullptr;
  sampled_load_sequence_ = 0;
}

bool EngineStateSampler::collect(const Source& source,
                                 EngineStateSnapshot* snapshot) const {
  if (source.task_only) {
    return true;
  }
  if (!source.scheduler) {
    return false;
  }
  // Encoders publish liveness without a KV pool or per-DP capacity.
  if (source.encoder) {
    return true;
  }
  if (!source.blocks) {
    return false;
  }
  if (source.limiter != nullptr) {
    snapshot->request_admission = source.limiter->admission_snapshot();
  }
  // P/D leaves serialize allocation and prefix eviction. The qualified
  // accessor reports device admission headroom, not a hierarchy's host
  // pool.
  const auto available =
      source.blocks->BlockManagerPool::num_available_blocks();
  const auto total = source.blocks->BlockManagerPool::num_total_blocks();
  if (available.size() != total.size()) {
    LOG_EVERY_N(ERROR, 100)
        << "Engine state capacity dimensions disagree: free="
        << available.size() << " total=" << total.size();
    return false;
  }
  snapshot->kv_free_blocks.assign(available.begin(), available.end());
  snapshot->kv_total_blocks.assign(total.begin(), total.end());
  snapshot->kv_used_blocks.reserve(total.size());
  for (size_t rank = 0; rank < total.size(); ++rank) {
    snapshot->kv_used_blocks.push_back(
        total[rank] >= available[rank] ? total[rank] - available[rank] : 0);
  }
  auto load =
      source.scheduler->get_dp_request_load_snapshot(sampled_load_sequence_);
  snapshot->running_requests = std::move(load.running);
  snapshot->waiting_requests = std::move(load.waiting);
  snapshot->load_changes = load.load_changes;
  return true;
}

void EngineStateSampler::sample() {
  // Shutdown can race the first timer tick or heartbeat. Serialize collection
  // through cursor commit so each sample observes the last published window.
  std::unique_lock<std::mutex> lock(mutex_);
  const auto source = source_();
  // Include collection time in sample age. A failed collection keeps the
  // last published version aging and preserves the load observation window.
  const uint64_t sampled_at = engine_state_now_ms();
  EngineStateSnapshot snapshot;
  if (!source.publisher || !collect(source, &snapshot)) {
    return;
  }
  // The publisher also fences samples collected before a planned shutdown.
  std::string error;
  bool changed = false;
  if (!source.publisher->publish(snapshot, sampled_at, &error, &changed)) {
    LOG_EVERY_N(ERROR, 100) << "Engine state sample rejected: " << error;
    return;
  }
  if (snapshot.load_changes) {
    sampled_load_sequence_ = snapshot.load_changes->last_sequence;
  }
  lock.unlock();
  if (changed) {
    notify_();
  }
}

void EngineStateSampler::run(int32_t interval_ms) {
  const auto interval = std::chrono::milliseconds(interval_ms);
  uint64_t cursor = 0;
  while (!stopped_.load(std::memory_order_acquire)) {
    const auto next_sample = std::chrono::steady_clock::now() + interval;
    sample();
    // Load mutations wake this producer immediately. The deadline still
    // covers KV-only changes and health updates without a queue transition.
    if (load_) {
      load_->wait_for_change(cursor, next_sample, stopped_);
      continue;
    }
    std::unique_lock<std::mutex> lock(mutex_);
    if (wake_.wait_until(
            lock, next_sample, [this] { return stopped_.load(); })) {
      break;
    }
  }
}

}  // namespace xllm
