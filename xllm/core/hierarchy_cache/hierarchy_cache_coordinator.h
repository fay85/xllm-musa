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

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include "core/framework/batch/batch.h"
#include "core/framework/block/hierarchy_block_manager_pool.h"
#include "core/framework/kv_cache_transfer/kv_transfer_completion.h"
#include "core/framework/model/model_input_params.h"
#include "core/framework/request/request.h"

namespace xllm {

class Engine;
class Scheduler;

// Peer to Scheduler that owns all multi-tier KV cache transfer orchestration:
// G2H Prefetch (+ ProbeStorage), H2D Host Restore, and D2H -> publish -> H2G
// Offload. HierarchyBlockManagerPool remains a pure block/metadata pool with
// no Engine or RPC dependency.
class HierarchyCacheCoordinator final {
 public:
  using PrefetchDoneCallback = std::function<void(std::shared_ptr<Request>)>;

  HierarchyCacheCoordinator(Engine* engine,
                            HierarchyBlockManagerPool* pool,
                            Scheduler* scheduler = nullptr);
  ~HierarchyCacheCoordinator();

  HierarchyCacheCoordinator(const HierarchyCacheCoordinator&) = delete;
  HierarchyCacheCoordinator& operator=(const HierarchyCacheCoordinator&) =
      delete;

  // Bind the peer Scheduler so submit() shares its admission queue and limit.
  void bind_scheduler(Scheduler* scheduler);

  // Prevent further submit() / callback re-enqueues during shutdown.
  void stop_ingress();

  // Request admission entry point: applies queue backpressure, runs async G2H
  // prefetch when applicable, and enqueues the ready request into Scheduler.
  bool submit(std::shared_ptr<Request> request);

  // Direct async G2H prefetch entry point (invokes done on completion).
  void prefetch(std::shared_ptr<Request> request, PrefetchDoneCallback done);

  // Attaches pending H2D restore transfers and pins source Host blocks onto
  // each Batch (for Worker-side launch in step_async()), and flushes pending
  // D2H -> H2G offloads across all DPs before Engine::step().
  void dispatch_before_step(std::vector<Batch>& batches);

  // Per-DP variant for async prefill DP execution before moving batch into its
  // worker slot.
  void dispatch_before_step_for_dp(size_t dp_rank, Batch& batch);

  // Drains pending D2H -> H2G offloads and drops any orphan pending loads when
  // no inference batch is scheduled in the current round.
  void flush_offload();

  // True if either the pool has collected un-dispatched offload pairs or an
  // async OffloadTask is still holding HBM/Host blocks in flight.
  bool has_pending_async_block_release() const;

  size_t inflight_prefetch_count() const {
    return inflight_prefetches_.load(std::memory_order_acquire);
  }

  // Builds flat H2D BlockTransferInfo entries from Host -> HBM LoadBlockPairs.
  static std::vector<BlockTransferInfo> build_load_transfer_batch(
      const std::vector<LoadBlockPair>& pairs);

 private:
  class OffloadTask;
  class PrefetchTask;

  void dispatch_load_for_dp(size_t dp_rank, Batch& batch);
  void flush_offload_for_dp(size_t dp_rank);
  bool should_skip_pre_admission_prefetch(Request& request) const;

  Engine* engine_ = nullptr;
  HierarchyBlockManagerPool* pool_ = nullptr;
  Scheduler* scheduler_ = nullptr;
  bool write_store_ = false;
  std::atomic<bool> stopping_{false};
  std::atomic<size_t> inflight_prefetches_{0};

  // Declared last so destruction waits for all in-flight prefetch and offload
  // completions while pool_ and engine_ remain valid.
  KVTransferTracker prefetch_transfers_;
  KVTransferTracker offload_transfers_;
};

}  // namespace xllm
