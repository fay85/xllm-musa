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

#include <folly/Function.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/util/threadpool.h"

namespace xllm {

class EmbeddingReceiveState;
class WorkerClient;

// Prefill-side coordinator running Prepare -> Accept -> Report -> Free on a
// single control thread.
class EmbeddingReceiveCoordinator final {
 public:
  // `workers` is dense and DP-major: `dp_rank * dp_group_size + local_rank`.
  EmbeddingReceiveCoordinator(
      uint32_t dp_size,
      uint32_t dp_group_size,
      std::vector<std::shared_ptr<WorkerClient>> workers,
      std::string report_endpoint,
      std::chrono::milliseconds receive_timeout,
      std::chrono::milliseconds shutdown_timeout,
      std::chrono::milliseconds write_quarantine_guard =
          kEmbeddingWriteQuarantineGuard);
  ~EmbeddingReceiveCoordinator();

  std::shared_ptr<EmbeddingReceiveState> start(std::string request_uid,
                                               std::string attach_id,
                                               int32_t dp_rank,
                                               EmbeddingReceiveRequest request);
  bool cancel_receive(std::string uid);
  void shutdown();
  bool report(std::vector<EmbeddingItemDelivery> items);

 private:
  using TimePoint = std::chrono::steady_clock::time_point;

  struct ItemProgress {
    EmbeddingReceiveItem descriptor;
    std::string source_endpoint;
    std::vector<EmbeddingWriteTarget> targets;
    bool may_write = false;
    bool settled = false;
  };

  struct PendingReceive {
    std::string request_uid;
    std::shared_ptr<EmbeddingReceiveState> consumer_state;
    std::string attach_id;
    uint32_t first_global_rank = 0;
    TimePoint lease_expires_at{};
    uint32_t inflight_prepares = 0;
    uint32_t inflight_accepts = 0;
    bool delivery_settled = false;
    // Bitmask of local ranks in the DP group that may hold receive slabs.
    uint64_t allocated_ranks_mask = 0;
    std::vector<ItemProgress> items;
    std::unordered_map<uint32_t, size_t> item_positions;
  };

  class CallbackLink;
  using Event = folly::Function<void(EmbeddingReceiveCoordinator&)>;
  static bool post(const std::weak_ptr<CallbackLink>& link, Event event);
  void schedule(TimePoint due, Event event);
  void start_on_control(EmbeddingReceiveRequest request,
                        std::string attach_id,
                        uint32_t first_global_rank,
                        std::shared_ptr<EmbeddingReceiveState> consumer_state);
  void record_early_cancel(std::string uid);
  PendingReceive* find_receive(const std::string& request_uid);
  void prepare(PendingReceive& receive);
  void complete_prepare(PendingReceive& receive,
                        uint32_t local_rank,
                        EmbeddingReceivePreparation preparation);
  void submit_accepts(PendingReceive& receive);
  void apply_delivery(const EmbeddingItemDelivery& delivery);
  void fail(PendingReceive& receive, Status status);
  bool all_writes_settled(const PendingReceive& receive) const;
  void progress_cleanup(PendingReceive& receive);
  void erase_receive(const std::string& request_uid);
  void notify_drained();

  const uint32_t dp_size_;
  const uint32_t dp_group_size_;
  const uint64_t all_ranks_mask_;
  const std::vector<std::shared_ptr<WorkerClient>> workers_;
  const std::chrono::milliseconds receive_timeout_;
  const std::chrono::milliseconds shutdown_timeout_;
  const uint32_t quarantine_ttl_ms_;
  const std::shared_ptr<CallbackLink> callback_link_;
  std::atomic<bool> stopping_{false};
  std::mutex shutdown_mutex_;

  // Accessed only on control_.
  const std::string report_endpoint_;
  std::unordered_set<std::string> early_cancels_;
  std::unordered_map<std::string, PendingReceive> receives_;
  size_t inflight_frees_ = 0;
  std::optional<std::promise<void>> drained_;
  ThreadPool control_{/*num_threads=*/1,
                      /*cpu_binding=*/false,
                      /*pool_name=*/"embedding-receive"};
};

}  // namespace xllm
