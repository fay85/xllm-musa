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
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/framework/embedding_transfer/embedding_receive_request.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/util/threadpool.h"

namespace xllm {

class EmbeddingReceiveState;
class WorkerClient;

// Runs the Prefill protocol from embedding_transfer.h on a single control
// queue. The scheduler sees readiness through EmbeddingReceiveState.
class EmbeddingReceiveCoordinator final {
 public:
  // workers must be dense and DP-major: index
  // dp_rank * dp_group_size + local_rank is the local_rank-th worker (spanning
  // CP x TP) of DP group dp_rank.
  EmbeddingReceiveCoordinator(
      uint32_t dp_size,
      uint32_t dp_group_size,
      std::vector<std::shared_ptr<WorkerClient>> workers,
      std::string report_endpoint,
      std::chrono::milliseconds receive_timeout,
      std::chrono::milliseconds shutdown_timeout);
  ~EmbeddingReceiveCoordinator();

  // Starts a receive for a Service-assigned request UID. The DP rank must
  // be in [0, dp_size). Ingress validation guarantees unique mm_item_index
  // values across sources. The request carries the source manifest shared with
  // the request state, so the coordinator iterates it without copying. The
  // receive lifetime is Prefill's own `receive_timeout_`, not a Service value.
  // `attach_id` is the internal request id carried by the scheduled sequence,
  // which lets workers attach received tensors to this exact session. A
  // Service cancel may arrive before the UID is registered; the coordinator
  // records it and honors it here.
  std::shared_ptr<EmbeddingReceiveState> start(std::string request_uid,
                                               std::string attach_id,
                                               int32_t dp_rank,
                                               EmbeddingReceiveRequest request);
  // Cancels the logical receive. True means the cancel was accepted for
  // processing; it does not mean the session existed. False means the
  // coordinator is closed. The Service's optional expiry is ignored: Prefill
  // decides how long a cancel stays meaningful.
  bool cancel_receive(std::string uid, int64_t deadline_unix_ms);
  void shutdown();
  // Forwards each report to the worker of its rank and invokes `done` exactly
  // once with their acks, on the thread that completes the last worker reply,
  // or inline on the calling thread when no report can be forwarded. `done`
  // never runs on the receive control thread. Acks are applied there as a
  // separate event, so readiness may lag this callback by one event.
  void report_async(std::vector<EmbeddingTargetReport> reports,
                    EmbeddingReportAckCallback done);

 private:
  using TimePoint = std::chrono::steady_clock::time_point;

  struct ItemProgress {
    // Identity and row count from the source manifest, in manifest order.
    EmbeddingReceiveItem descriptor;
    std::string source_endpoint;
    std::vector<EmbeddingWriteTarget> targets;
    // Only definitive rejection lets Finish assert that a write never began.
    bool may_write = false;
    // Bit `r` is set once local rank `r` acknowledges a successful write.
    uint64_t readable_ranks_mask = 0;
  };

  struct PendingReceive {
    std::string request_uid;
    std::shared_ptr<EmbeddingReceiveState> consumer_state;
    // Internal request id the worker uses to attach this receive.
    std::string attach_id;
    uint32_t first_global_rank = 0;
    int64_t late_prepare_fence_unix_ms = 0;
    // Prefill-owned lease on the target buffers this receive reserves.
    TimePoint lease_expires_at{};
    // Explicit per-stage in-flight RPC counters.
    uint32_t inflight_prepares = 0;
    uint32_t inflight_accepts = 0;
    uint32_t inflight_finishes = 0;
    // True once all items are readable or a failure has been published.
    bool delivery_settled = false;
    // True once Finish cleanup has frozen `not_written_mm_item_indices`.
    bool finish_started = false;
    bool retry_scheduled = false;
    // Bit `r` is 1 while local rank `r` may hold memory and must drain Finish.
    uint64_t finish_pending_ranks_mask = 0;
    // One entry per source, in manifest order; cleared once Finish begins.
    std::vector<ItemProgress> items;
    std::unordered_map<uint32_t, size_t> item_positions;
    std::vector<uint32_t> not_written_mm_item_indices;
  };

  // The link gates posting by late callbacks without extending the lifetime
  // of the coordinator or letting its control thread destroy its own queue.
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
  PendingReceive& require_receive(const std::string& request_uid);
  void prepare(PendingReceive& receive);
  void complete_prepare(PendingReceive& receive,
                        uint32_t local_rank,
                        EmbeddingReceivePreparation preparation);
  void submit_accepts(PendingReceive& receive);
  void apply_ack(const EmbeddingTargetAck& ack);
  void fail(PendingReceive& receive, Status status);
  void progress_finish(PendingReceive& receive);
  void complete_finish(const std::string& request_uid,
                       uint32_t local_rank,
                       bool writes_drained);
  bool erase_if_finished(const PendingReceive& receive);

  const uint32_t dp_size_;
  const uint32_t dp_group_size_;
  const uint64_t all_ranks_mask_;
  const std::vector<std::shared_ptr<WorkerClient>> workers_;
  const std::chrono::milliseconds receive_timeout_;
  const std::chrono::milliseconds shutdown_timeout_;
  const std::shared_ptr<CallbackLink> callback_link_;
  std::atomic<bool> stopping_{false};
  std::mutex shutdown_mutex_;

  // Accessed only on control_.
  const std::string report_endpoint_;
  std::unordered_set<std::string> early_cancels_;
  std::unordered_map<std::string, PendingReceive> receives_;
  std::optional<std::promise<void>> drained_;
  ThreadPool control_{/*num_threads=*/1,
                      /*cpu_binding=*/false,
                      /*pool_name=*/"embedding-receive"};
};

}  // namespace xllm
