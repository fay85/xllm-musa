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

#include "core/distributed_runtime/embedding_receive_coordinator.h"

#include <brpc/channel.h>
#include <brpc/controller.h>
#include <folly/executors/InlineExecutor.h>
#include <folly/futures/Future.h>
#include <folly/futures/HeapTimekeeper.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

#include "core/framework/embedding_transfer/embedding_receive_state.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/embedding_transfer/embedding_transfer_codec.h"
#include "core/runtime/worker_client.h"

namespace xllm {
namespace {

uint64_t make_all_ranks_mask(uint32_t rank_count) {
  CHECK_GT(rank_count, 0u);
  CHECK_LE(rank_count, 64u)
      << "Embedding receive bitmask supports at most 64 DP group ranks";
  return rank_count == 64 ? ~uint64_t{0} : ((uint64_t{1} << rank_count) - 1);
}

uint32_t compute_quarantine_ttl_ms(
    std::chrono::milliseconds receive_timeout,
    std::chrono::milliseconds write_quarantine_guard) {
  CHECK_GT(receive_timeout.count(), 0)
      << "Embedding receive budget must be positive";
  CHECK_GE(write_quarantine_guard.count(), 0)
      << "Embedding write quarantine guard must be non-negative";
  const int64_t total_ms =
      receive_timeout.count() + write_quarantine_guard.count();
  return static_cast<uint32_t>(std::min<int64_t>(
      total_ms, static_cast<int64_t>(std::numeric_limits<uint32_t>::max())));
}

// Receive timers must run without libevent.
folly::Timekeeper* embedding_receive_timekeeper() {
  static folly::HeapTimekeeper timekeeper;
  return &timekeeper;
}

class DeliveryBatchClosure final : public google::protobuf::Closure {
 public:
  void Run() override {
    std::unique_ptr<DeliveryBatchClosure> owner(this);
    if (controller_.Failed()) {
      done_(std::vector<EmbeddingDeliveryAcceptance>(
          expected_count_,
          EmbeddingDeliveryAcceptance{EmbeddingAcceptCode::UNKNOWN,
                                      controller_.ErrorText()}));
      return;
    }
    if (expected_count_ == 1) {
      done_({proto_to_embedding_delivery_acceptance(std::move(response_))});
      return;
    }
    done_(proto_to_embedding_delivery_acceptances(std::move(response_),
                                                  expected_count_));
  }
  size_t expected_count_ = 1;
  std::shared_ptr<brpc::Channel> channel_;
  brpc::Controller controller_;
  proto::AcceptEmbeddingDeliveryRequest request_;
  proto::AcceptEmbeddingDeliveryResponse response_;
  std::function<void(std::vector<EmbeddingDeliveryAcceptance>)> done_;
};

void accept_deliveries_async(
    const std::string& endpoint,
    const std::vector<EmbeddingDeliveryPlan>& plans,
    std::function<void(std::vector<EmbeddingDeliveryAcceptance>)> done) {
  std::shared_ptr<brpc::Channel> channel =
      open_embedding_control_channel(endpoint);
  if (channel == nullptr) {
    done(std::vector<EmbeddingDeliveryAcceptance>(
        plans.size(),
        EmbeddingDeliveryAcceptance{EmbeddingAcceptCode::REJECTED,
                                    "source endpoint is unavailable"}));
    return;
  }
  auto call = std::make_unique<DeliveryBatchClosure>();
  call->controller_.set_max_retry(0);
  call->expected_count_ = plans.size();
  if (call->expected_count_ == 1) {
    embedding_delivery_plan_to_proto(plans.front(),
                                     call->request_.mutable_plan());
  } else {
    for (const auto& plan : plans) {
      embedding_delivery_plan_to_proto(plan, call->request_.add_plans());
    }
  }
  call->channel_ = channel;
  call->done_ = std::move(done);
  proto::EmbeddingControlService_Stub stub(channel.get());
  DeliveryBatchClosure* pending = call.release();
  stub.AcceptEmbeddingDelivery(
      &pending->controller_, &pending->request_, &pending->response_, pending);
}

}  // namespace

class EmbeddingReceiveCoordinator::CallbackLink final {
 public:
  explicit CallbackLink(EmbeddingReceiveCoordinator* coordinator)
      : coordinator_(coordinator) {}

  std::mutex mutex_;
  EmbeddingReceiveCoordinator* coordinator_;
};

EmbeddingReceiveCoordinator::EmbeddingReceiveCoordinator(
    uint32_t dp_size,
    uint32_t dp_group_size,
    std::vector<std::shared_ptr<WorkerClient>> workers,
    std::string report_endpoint,
    std::chrono::milliseconds receive_timeout,
    std::chrono::milliseconds shutdown_timeout,
    std::chrono::milliseconds write_quarantine_guard)
    : dp_size_(dp_size),
      dp_group_size_(dp_group_size),
      all_ranks_mask_(make_all_ranks_mask(dp_group_size)),
      workers_(std::move(workers)),
      receive_timeout_(receive_timeout),
      shutdown_timeout_(shutdown_timeout),
      quarantine_ttl_ms_(
          compute_quarantine_ttl_ms(receive_timeout, write_quarantine_guard)),
      callback_link_(std::make_shared<CallbackLink>(this)),
      report_endpoint_(std::move(report_endpoint)) {
  CHECK_GT(dp_size_, 0u);
  CHECK(!report_endpoint_.empty())
      << "Embedding report endpoint must be set before the coordinator";
  const size_t required_workers =
      static_cast<size_t>(dp_size_) * dp_group_size_;
  CHECK_EQ(workers_.size(), required_workers)
      << "Embedding receive requires exactly one worker per DP group rank; got "
      << workers_.size() << " workers for dp_size=" << dp_size_
      << " and dp_group_size=" << dp_group_size_;
  CHECK(std::all_of(workers_.begin(), workers_.end(), [](const auto& worker) {
    return worker != nullptr;
  }));
}

EmbeddingReceiveCoordinator::~EmbeddingReceiveCoordinator() { shutdown(); }

bool EmbeddingReceiveCoordinator::post(const std::weak_ptr<CallbackLink>& link,
                                       Event event) {
  std::shared_ptr<CallbackLink> shared = link.lock();
  if (shared != nullptr) {
    std::lock_guard<std::mutex> lock(shared->mutex_);
    EmbeddingReceiveCoordinator* coordinator = shared->coordinator_;
    if (coordinator != nullptr) {
      coordinator->control_.schedule(
          [coordinator, event = std::move(event)]() mutable {
            event(*coordinator);
          });
      return true;
    }
  }
  return false;
}

void EmbeddingReceiveCoordinator::schedule(TimePoint due, Event event) {
  const auto delay = std::chrono::ceil<std::chrono::microseconds>(
      std::max(due - std::chrono::steady_clock::now(),
               std::chrono::steady_clock::duration::zero()));
  folly::futures::sleep(delay, embedding_receive_timekeeper())
      .via(&folly::InlineExecutor::instance())
      .thenValue([link = std::weak_ptr(callback_link_),
                  event = std::move(event)](folly::Unit /*unused*/) mutable {
        post(link, std::move(event));
      });
}

void EmbeddingReceiveCoordinator::shutdown() {
  std::lock_guard<std::mutex> shutdown_lock(shutdown_mutex_);
  if (stopping_.exchange(true)) {
    return;
  }
  std::promise<void> drained;
  std::future<void> future = drained.get_future();
  post(
      callback_link_,
      [drained = std::move(drained)](
          EmbeddingReceiveCoordinator& coordinator) mutable {
        if (coordinator.receives_.empty() && coordinator.inflight_frees_ == 0) {
          drained.set_value();
          return;
        }
        coordinator.drained_.emplace(std::move(drained));
        for (const auto& [request_uid, receive] : coordinator.receives_) {
          receive.consumer_state->request_release();
        }
      });
  if (future.wait_for(shutdown_timeout_) != std::future_status::ready) {
    LOG(WARNING) << "Embedding receive coordinator shutdown timed out";
  }

  std::promise<void> closed;
  std::future<void> closed_future = closed.get_future();
  {
    std::lock_guard<std::mutex> lock(callback_link_->mutex_);
    callback_link_->coordinator_ = nullptr;
    control_.schedule([this, closed = std::move(closed)]() mutable {
      receives_.clear();
      early_cancels_.clear();
      drained_.reset();
      closed.set_value();
    });
  }
  closed_future.wait();
}

std::shared_ptr<EmbeddingReceiveState> EmbeddingReceiveCoordinator::start(
    std::string request_uid,
    std::string attach_id,
    int32_t dp_rank,
    EmbeddingReceiveRequest request) {
  CHECK_GE(dp_rank, 0);
  CHECK_LT(static_cast<uint32_t>(dp_rank), dp_size_);
  CHECK(!request_uid.empty()) << "Embedding receive requires a request UID";
  CHECK(!attach_id.empty()) << "Embedding receive requires an attach id";
  CHECK(has_remote_embeddings(request))
      << "Embedding receive requires a source manifest";
  CHECK(!request.sources->empty())
      << "Embedding receive requires at least one source";
  const uint32_t first_global_rank =
      static_cast<uint32_t>(dp_rank) * dp_group_size_;
  auto on_consumer_done = [link = std::weak_ptr(callback_link_),
                           request_uid]() mutable {
    post(link,
         [request_uid = std::move(request_uid)](
             EmbeddingReceiveCoordinator& coordinator) {
           PendingReceive* receive = coordinator.find_receive(request_uid);
           if (receive != nullptr) {
             coordinator.progress_cleanup(*receive);
           }
         });
  };
  auto consumer_state =
      std::make_shared<EmbeddingReceiveState>(request.sources->size(),
                                              std::move(request_uid),
                                              std::move(on_consumer_done),
                                              std::move(request.spans),
                                              request.trace);
  {
    std::lock_guard<std::mutex> lock(callback_link_->mutex_);
    if (stopping_.load()) {
      consumer_state->publish_failure(
          {StatusCode::CANCELLED, "embedding receive stopped"});
      return consumer_state;
    }
    control_.schedule([this,
                       consumer_state,
                       attach_id = std::move(attach_id),
                       first_global_rank,
                       request = std::move(request)]() mutable {
      start_on_control(std::move(request),
                       std::move(attach_id),
                       first_global_rank,
                       std::move(consumer_state));
    });
  }
  return consumer_state;
}

bool EmbeddingReceiveCoordinator::cancel_receive(std::string uid) {
  if (uid.empty() || stopping_.load()) {
    return false;
  }
  return post(callback_link_,
              [uid = std::move(uid)](EmbeddingReceiveCoordinator& coordinator) {
                PendingReceive* receive = coordinator.find_receive(uid);
                if (receive == nullptr) {
                  coordinator.record_early_cancel(std::move(uid));
                  return;
                }
                coordinator.fail(
                    *receive,
                    {StatusCode::CANCELLED, "embedding request cancelled"});
              });
}

void EmbeddingReceiveCoordinator::record_early_cancel(std::string uid) {
  if (!early_cancels_.insert(uid).second) {
    return;
  }
  schedule(std::chrono::steady_clock::now() + receive_timeout_,
           [uid = std::move(uid)](EmbeddingReceiveCoordinator& coordinator) {
             coordinator.early_cancels_.erase(uid);
           });
}

void EmbeddingReceiveCoordinator::start_on_control(
    EmbeddingReceiveRequest request,
    std::string attach_id,
    uint32_t first_global_rank,
    std::shared_ptr<EmbeddingReceiveState> consumer_state) {
  const std::string& request_uid = consumer_state->request_uid();
  if (stopping_.load() || consumer_state->can_finish()) {
    consumer_state->publish_failure(
        {StatusCode::CANCELLED, "embedding receive cancelled"});
    return;
  }
  if (early_cancels_.contains(request_uid)) {
    consumer_state->publish_failure(
        {StatusCode::CANCELLED, "embedding request cancelled"});
    return;
  }
  auto [entry, inserted] = receives_.try_emplace(request_uid);
  if (!inserted) {
    consumer_state->publish_failure(
        {StatusCode::UNAVAILABLE, "embedding receive already active"});
    return;
  }
  PendingReceive& receive = entry->second;
  receive.request_uid = request_uid;
  receive.consumer_state = consumer_state;
  receive.attach_id = std::move(attach_id);
  receive.first_global_rank = first_global_rank;
  const TimePoint now = std::chrono::steady_clock::now();
  receive.lease_expires_at = now + receive_timeout_;
  receive.items.reserve(request.sources->size());
  receive.item_positions.reserve(request.sources->size());
  for (const EmbeddingReceiveSource& source : *request.sources) {
    const bool unique_index =
        receive.item_positions
            .emplace(source.item.mm_item_index, receive.items.size())
            .second;
    CHECK(unique_index) << "Duplicate mm_item_index: "
                        << source.item.mm_item_index;
    receive.items.emplace_back(ItemProgress{
        .descriptor = source.item,
        .source_endpoint = source.endpoint,
        .targets = std::vector<EmbeddingWriteTarget>(dp_group_size_)});
  }
  schedule(
      receive.lease_expires_at,
      [request_uid, owner = std::weak_ptr(consumer_state)](
          EmbeddingReceiveCoordinator& coordinator) {
        PendingReceive* pending = coordinator.find_receive(request_uid);
        if (pending == nullptr || pending->consumer_state != owner.lock() ||
            pending->delivery_settled) {
          return;
        }
        const size_t settled_items = std::count_if(
            pending->items.begin(),
            pending->items.end(),
            [](const ItemProgress& item) { return item.settled; });
        LOG(WARNING) << "Embedding receive timed out: request_uid="
                     << request_uid << ", attach_id=" << pending->attach_id
                     << ", settled_items=" << settled_items << "/"
                     << pending->items.size();
        coordinator.fail(
            *pending,
            {StatusCode::DEADLINE_EXCEEDED, "embedding receive timed out"});
      });
  prepare(receive);
}

EmbeddingReceiveCoordinator::PendingReceive*
EmbeddingReceiveCoordinator::find_receive(const std::string& request_uid) {
  const auto found = receives_.find(request_uid);
  return found == receives_.end() ? nullptr : &found->second;
}

void EmbeddingReceiveCoordinator::prepare(PendingReceive& receive) {
  const std::string& request_uid = receive.request_uid;
  const std::string& attach_id = receive.attach_id;
  const std::weak_ptr<CallbackLink> link = callback_link_;
  receive.allocated_ranks_mask = all_ranks_mask_;
  receive.inflight_prepares = dp_group_size_;

  std::vector<EmbeddingReceiveItem> manifest;
  manifest.reserve(receive.items.size());
  for (const ItemProgress& item : receive.items) {
    manifest.emplace_back(item.descriptor);
  }
  for (uint32_t local_rank = 0; local_rank < dp_group_size_; ++local_rank) {
    workers_[receive.first_global_rank + local_rank]
        ->prepare_embedding_receive_async(
            receive.attach_id, quarantine_ttl_ms_, manifest)
        .via(&folly::InlineExecutor::instance())
        .thenTry([link,
                  request_uid = request_uid,
                  attach_id = attach_id,
                  local_rank](
                     folly::Try<EmbeddingReceivePreparation> result) mutable {
          EmbeddingReceivePreparation preparation =
              result.hasValue()
                  ? std::move(result).value()
                  : EmbeddingReceivePreparation{
                        {StatusCode::UNAVAILABLE,
                         "worker receive response is unavailable"}};
          post(link,
               [request_uid = std::move(request_uid),
                attach_id = std::move(attach_id),
                local_rank,
                preparation = std::move(preparation)](
                   EmbeddingReceiveCoordinator& coordinator) mutable {
                 PendingReceive* pending =
                     coordinator.find_receive(request_uid);
                 if (pending == nullptr || pending->attach_id != attach_id) {
                   return;
                 }
                 coordinator.complete_prepare(
                     *pending, local_rank, std::move(preparation));
               });
        });
  }
}

void EmbeddingReceiveCoordinator::complete_prepare(
    PendingReceive& receive,
    uint32_t local_rank,
    EmbeddingReceivePreparation preparation) {
  CHECK_GT(receive.inflight_prepares, 0u);
  --receive.inflight_prepares;
  const bool prepared = preparation.status.ok();
  if (!prepared && !preparation.may_hold_allocation) {
    receive.allocated_ranks_mask &= ~(uint64_t{1} << local_rank);
  }
  if (receive.delivery_settled) {
    progress_cleanup(receive);
    return;
  }
  if (!prepared) {
    fail(receive, std::move(preparation.status));
    return;
  }
  constexpr char kInvalidResponse[] = "invalid embedding Prepare response";
  if (preparation.targets.size() != receive.items.size()) {
    fail(receive, {StatusCode::UNAVAILABLE, kInvalidResponse});
    return;
  }

  const uint32_t global_rank = receive.first_global_rank + local_rank;
  for (size_t index = 0; index < receive.items.size(); ++index) {
    ItemProgress& item = receive.items[index];
    EmbeddingWriteTarget& target = preparation.targets[index];
    if (!is_valid_embedding_receive_target(target, global_rank)) {
      fail(receive, {StatusCode::UNAVAILABLE, kInvalidResponse});
      return;
    }
    item.targets[local_rank] = std::move(target);
  }
  if (receive.inflight_prepares == 0 && !receive.consumer_state->can_finish()) {
    submit_accepts(receive);
    return;
  }
  progress_cleanup(receive);
}

void EmbeddingReceiveCoordinator::submit_accepts(PendingReceive& receive) {
  const std::string& request_uid = receive.request_uid;
  const std::string& attach_id = receive.attach_id;
  if (receive.consumer_state->can_finish()) {
    progress_cleanup(receive);
    return;
  }
  const auto remaining_budget =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          receive.lease_expires_at - std::chrono::steady_clock::now());
  if (remaining_budget <= std::chrono::milliseconds::zero()) {
    fail(receive,
         {StatusCode::DEADLINE_EXCEEDED, "embedding receive timed out"});
    return;
  }
  struct EndpointAcceptGroup {
    std::string endpoint;
    std::vector<size_t> item_indices;
    std::vector<EmbeddingDeliveryPlan> plans;
  };
  std::vector<EndpointAcceptGroup> groups;
  std::unordered_map<std::string, size_t> group_by_endpoint;
  groups.reserve(receive.items.size());
  for (size_t index = 0; index < receive.items.size(); ++index) {
    ItemProgress& item = receive.items[index];
    const EmbeddingReceiveItem& descriptor = item.descriptor;
    item.may_write = true;
    auto [it, inserted] =
        group_by_endpoint.try_emplace(item.source_endpoint, groups.size());
    if (inserted) {
      groups.emplace_back(
          EndpointAcceptGroup{.endpoint = item.source_endpoint});
    }
    EndpointAcceptGroup& group = groups[it->second];
    group.item_indices.emplace_back(index);
    group.plans.emplace_back(EmbeddingDeliveryPlan{
        .identity = {request_uid, descriptor.mm_item_index, descriptor.mm_hash},
        .attach_id = attach_id,
        .report_endpoint = report_endpoint_,
        .targets = std::move(item.targets),
        .remaining_budget = remaining_budget});
  }
  const std::weak_ptr<CallbackLink> link = callback_link_;
  for (EndpointAcceptGroup& group : groups) {
    ++receive.inflight_accepts;
    accept_deliveries_async(
        group.endpoint,
        group.plans,
        [link,
         request_uid = request_uid,
         attach_id = attach_id,
         item_indices = std::move(group.item_indices)](
            std::vector<EmbeddingDeliveryAcceptance> acceptances) mutable {
          post(link,
               [request_uid = std::move(request_uid),
                attach_id = std::move(attach_id),
                item_indices = std::move(item_indices),
                acceptances = std::move(acceptances)](
                   EmbeddingReceiveCoordinator& coordinator) mutable {
                 PendingReceive* pending =
                     coordinator.find_receive(request_uid);
                 if (pending == nullptr || pending->attach_id != attach_id) {
                   return;
                 }
                 CHECK_GT(pending->inflight_accepts, 0u);
                 --pending->inflight_accepts;
                 std::optional<std::string> failure_detail;
                 for (size_t i = 0; i < item_indices.size(); ++i) {
                   const size_t item_index = item_indices[i];
                   EmbeddingDeliveryAcceptance acceptance =
                       i < acceptances.size()
                           ? std::move(acceptances[i])
                           : EmbeddingDeliveryAcceptance{
                                 EmbeddingAcceptCode::UNKNOWN,
                                 "missing embedding Accept response"};
                   if (acceptance.code == EmbeddingAcceptCode::ACCEPTED) {
                     continue;
                   }
                   if (acceptance.code == EmbeddingAcceptCode::REJECTED) {
                     pending->items[item_index].may_write = false;
                     if (!failure_detail.has_value()) {
                       failure_detail = std::move(acceptance.detail);
                     }
                     continue;
                   }
                   // Preserve settled state if Report arrived before UNKNOWN.
                   if (!pending->items[item_index].settled &&
                       !failure_detail.has_value()) {
                     failure_detail = std::move(acceptance.detail);
                   }
                 }
                 if (failure_detail.has_value()) {
                   coordinator.fail(
                       *pending,
                       {StatusCode::UNAVAILABLE, std::move(*failure_detail)});
                   return;
                 }
                 coordinator.progress_cleanup(*pending);
               });
        });
  }
}

void EmbeddingReceiveCoordinator::fail(PendingReceive& receive, Status status) {
  receive.delivery_settled = true;
  receive.consumer_state->publish_failure(std::move(status));
  progress_cleanup(receive);
}

void EmbeddingReceiveCoordinator::apply_delivery(
    const EmbeddingItemDelivery& delivery) {
  const std::string& request_uid = delivery.identity.request_uid;
  const uint32_t mm_item_index = delivery.identity.mm_item_index;
  PendingReceive* receive = find_receive(request_uid);
  if (receive == nullptr || receive->attach_id != delivery.attach_id ||
      receive->inflight_prepares != 0) {
    return;
  }
  const auto position = receive->item_positions.find(mm_item_index);
  if (position == receive->item_positions.end()) {
    LOG(ERROR) << "Embedding delivery allocation mismatch: request_uid="
               << request_uid << ", mm_item_index=" << mm_item_index;
    return;
  }
  ItemProgress& item = receive->items[position->second];
  if (item.descriptor.mm_hash != delivery.identity.mm_hash || !item.may_write ||
      item.settled) {
    return;
  }
  item.settled = true;
  if (!delivery.ok) {
    LOG(WARNING) << "Embedding item delivery failed: request_uid="
                 << request_uid << ", mm_item_index=" << mm_item_index;
  }
  if (receive->delivery_settled) {
    return;
  }
  if (std::chrono::steady_clock::now() >= receive->lease_expires_at) {
    fail(*receive,
         {StatusCode::DEADLINE_EXCEEDED, "embedding receive timed out"});
  } else if (!delivery.ok) {
    receive->consumer_state->mark_item_ready(
        mm_item_index, item.descriptor.rows, delivery.trace.get(), false);
    fail(*receive,
         {StatusCode::UNAVAILABLE, "encoder item delivery did not succeed"});
  } else if (receive->consumer_state->mark_item_ready(
                 mm_item_index, item.descriptor.rows, delivery.trace.get())) {
    receive->delivery_settled = true;
    progress_cleanup(*receive);
  }
}

bool EmbeddingReceiveCoordinator::all_writes_settled(
    const PendingReceive& receive) const {
  for (const ItemProgress& item : receive.items) {
    if (item.may_write && !item.settled) {
      return false;
    }
  }
  return true;
}

void EmbeddingReceiveCoordinator::progress_cleanup(PendingReceive& receive) {
  if (!receive.consumer_state->can_finish() || receive.inflight_prepares != 0 ||
      receive.inflight_accepts != 0) {
    return;
  }
  const std::string request_uid = receive.request_uid;
  const std::string attach_id = receive.attach_id;
  const uint32_t first_global_rank = receive.first_global_rank;
  const uint64_t allocated_ranks_mask = receive.allocated_ranks_mask;
  const bool immediate = all_writes_settled(receive);
  erase_receive(request_uid);
  if (allocated_ranks_mask == 0) {
    notify_drained();
    return;
  }
  const std::weak_ptr<CallbackLink> link = callback_link_;
  for (uint32_t local_rank = 0; local_rank < dp_group_size_; ++local_rank) {
    if ((allocated_ranks_mask & (uint64_t{1} << local_rank)) == 0) {
      continue;
    }
    ++inflight_frees_;
    const uint32_t global_rank = first_global_rank + local_rank;
    workers_[global_rank]
        ->free_embedding_receive_async(attach_id, immediate)
        .via(&folly::InlineExecutor::instance())
        .thenTry([link, request_uid, attach_id, global_rank](
                     folly::Try<bool> result) {
          if (!result.hasValue() || !result.value()) {
            LOG(ERROR) << "Embedding receive Free RPC failed: request_uid="
                       << request_uid << ", attach_id=" << attach_id
                       << ", rank=" << global_rank;
          }
          post(link, [](EmbeddingReceiveCoordinator& coordinator) {
            CHECK_GT(coordinator.inflight_frees_, 0u);
            --coordinator.inflight_frees_;
            coordinator.notify_drained();
          });
        });
  }
}

void EmbeddingReceiveCoordinator::erase_receive(
    const std::string& request_uid) {
  const auto entry = receives_.find(request_uid);
  CHECK(entry != receives_.end());
  CHECK_EQ(entry->second.inflight_prepares, 0u);
  CHECK_EQ(entry->second.inflight_accepts, 0u);
  receives_.erase(entry);
}

void EmbeddingReceiveCoordinator::notify_drained() {
  if (drained_.has_value() && receives_.empty() && inflight_frees_ == 0) {
    drained_->set_value();
    drained_.reset();
  }
}

bool EmbeddingReceiveCoordinator::report(
    std::vector<EmbeddingItemDelivery> items) {
  if (stopping_.load()) {
    return false;
  }
  if (items.empty()) {
    return true;
  }
  return post(
      callback_link_,
      [items = std::move(items)](EmbeddingReceiveCoordinator& coordinator) {
        for (const EmbeddingItemDelivery& item : items) {
          coordinator.apply_delivery(item);
        }
      });
}

}  // namespace xllm
