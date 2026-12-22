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

#include <absl/hash/hash.h>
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
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/framework/embedding_transfer/embedding_send_pool.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/encoder_result.h"
#include "core/util/threadpool.h"

namespace xllm {

namespace runtime {
struct Options;
}

class EmbeddingDeliveryManager final {
 public:
  EmbeddingDeliveryManager(size_t max_inflight_deliveries,
                           std::unique_ptr<EmbeddingSendPool> pool,
                           std::shared_ptr<EmbeddingTransfer> transfer);
  ~EmbeddingDeliveryManager();

  // Returns the manager and the resolved encoder cache budget in bytes.
  [[nodiscard]] static std::pair<std::unique_ptr<EmbeddingDeliveryManager>,
                                 int64_t>
  create(const torch::Device& device,
         const runtime::Options& options,
         size_t max_inflight_deliveries,
         int64_t encoder_cache_bytes,
         int64_t send_pool_capacity_bytes,
         int64_t device_budget_bytes);

  struct StageOutcome {
    // True once staging takes responsibility for the producer input lifetime.
    bool retains_producer_inputs = false;
    std::vector<EncoderResult> results;
  };

  // Identities, tensors, and results follow multimodal input order.
  [[nodiscard]] StageOutcome stage_and_publish(
      std::vector<EmbeddingDeliveryIdentity> delivery_ids,
      const std::vector<torch::Tensor>& tensors,
      const MMBatchData& cpu_inputs,
      const MMBatchData& device_inputs,
      StreamEventPtr producer_event,
      const std::vector<std::shared_ptr<proto::EncoderDeliveryTrace>>& reports =
          {});
  void accept(EmbeddingDeliveryPlan plan,
              std::function<void(EmbeddingDeliveryAcceptance)> done);
  void accept_batch(
      std::vector<EmbeddingDeliveryPlan> plans,
      std::function<void(std::vector<EmbeddingDeliveryAcceptance>)> done);
  bool cancel_embedding_request(const std::string& uid);
  bool shutdown(std::chrono::milliseconds timeout);

 private:
  using TimePoint = std::chrono::steady_clock::time_point;

  enum class PlanState : uint8_t { UNCLAIMED, WAITING_SOURCE, WRITING };

  struct DeliveryHandle {
    EmbeddingDeliveryIdentity key;
    uint64_t generation = 0;
  };

  struct Delivery {
    uint64_t generation = 0;
    PlanState plan_state = PlanState::UNCLAIMED;
    bool staging_in_flight = false;
    bool all_writes_ok = true;
    std::shared_ptr<std::atomic<bool>> cancelled =
        std::make_shared<std::atomic<bool>>(false);
    // Unclaimed output TTL while UNCLAIMED; receiver lease deadline afterwards.
    TimePoint expires_at{};
    torch::Tensor source;
    std::string attach_id;
    std::string report_endpoint;
    std::vector<EmbeddingWriteTarget> targets;
    size_t pending_writes = 0;
    std::shared_ptr<proto::EncoderDeliveryTrace> trace;
    TimePoint write_start{};
  };

  struct QueuedWrite {
    DeliveryHandle handle;
    torch::Tensor source;
    EmbeddingWriteTarget target;
    TimePoint lease_expires_at{};
    std::shared_ptr<const std::atomic<bool>> cancelled;
  };

  struct WriteResult {
    DeliveryHandle handle;
    bool ok = false;
  };

  class IdentityHash final {
   public:
    size_t operator()(const EmbeddingDeliveryIdentity& identity) const {
      return absl::HashOf(
          identity.request_uid,
          identity.mm_item_index,
          std::string_view(reinterpret_cast<const char*>(identity.mm_hash.data),
                           sizeof(identity.mm_hash.data)));
    }
  };

  using Deliveries =
      std::unordered_map<EmbeddingDeliveryIdentity, Delivery, IdentityHash>;

  class CallbackLink;
  using Event = folly::Function<void(EmbeddingDeliveryManager&)>;
  static bool post(const std::weak_ptr<CallbackLink>& link, Event event);
  void schedule(TimePoint due, Event event);

  void stage_on_control(
      std::vector<EmbeddingDeliveryIdentity>& delivery_ids,
      const std::vector<torch::Tensor>& tensors,
      const MMBatchData& cpu_inputs,
      const MMBatchData& device_inputs,
      StreamEventPtr producer_event,
      StageOutcome& outcome,
      std::vector<size_t>& output_indices,
      const std::vector<std::shared_ptr<proto::EncoderDeliveryTrace>>& reports);
  EmbeddingDeliveryAcceptance accept_on_control(EmbeddingDeliveryPlan plan,
                                                TimePoint received_at);
  void on_staged(const std::vector<DeliveryHandle>& handles,
                 std::vector<torch::Tensor> sources,
                 TimePoint staged_at);
  void start_writes(const EmbeddingDeliveryIdentity& key, Delivery& delivery);
  static bool targets_match_source(
      const std::vector<EmbeddingWriteTarget>& targets,
      const torch::Tensor& source);
  void drain_writes();
  void complete_writes(std::vector<WriteResult> completions);
  void settle_not_written(const EmbeddingDeliveryIdentity& key,
                          Delivery& delivery,
                          const char* reason);
  void enqueue_notification(const std::string& endpoint,
                            EmbeddingDeliveryIdentity identity,
                            std::string attach_id,
                            bool ok,
                            Delivery& delivery);
  void flush_notifications();
  Delivery* find_delivery(const EmbeddingDeliveryIdentity& key);
  Delivery* find_delivery(const DeliveryHandle& handle);
  void erase_delivery(const EmbeddingDeliveryIdentity& key);
  void index_delivery(const EmbeddingDeliveryIdentity& key);
  void unindex_delivery(const EmbeddingDeliveryIdentity& key);
  void notify_drain();

  const size_t max_inflight_deliveries_;
  const std::unique_ptr<EmbeddingSendPool> pool_;
  const std::shared_ptr<EmbeddingTransfer> transfer_;
  const std::shared_ptr<CallbackLink> callback_link_;

  std::mutex shutdown_mutex_;
  std::atomic<bool> stopping_{false};
  bool notifications_drained_on_shutdown_ = false;

  // Accessed exclusively on control_.
  uint64_t next_generation_ = 1;
  Deliveries deliveries_;
  std::unordered_map<std::string, std::vector<EmbeddingDeliveryIdentity>>
      deliveries_by_uid_;
  std::unordered_set<std::string> cancelled_requests_;
  std::unordered_map<std::string, std::vector<EmbeddingItemDelivery>>
      pending_notifications_;
  size_t inflight_notifications_ = 0;
  size_t total_pending_write_count_ = 0;
  std::optional<std::promise<void>> writes_drained_;
  std::optional<std::promise<void>> notifications_drained_;
  ThreadPool control_{/*num_threads=*/1,
                      /*cpu_binding=*/false,
                      /*pool_name=*/"embedding-delivery"};

  // Hands self-contained QueuedWrite batches from control_ to writers_.
  std::mutex writes_mutex_;
  std::vector<QueuedWrite> pending_writes_;
  bool writes_draining_ = false;
  ThreadPool writers_{/*num_threads=*/1,
                      /*cpu_binding=*/false,
                      /*pool_name=*/"embedding-write"};
};

}  // namespace xllm
