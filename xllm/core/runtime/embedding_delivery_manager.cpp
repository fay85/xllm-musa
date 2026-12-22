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

#include "core/runtime/embedding_delivery_manager.h"

#include <brpc/channel.h>
#include <brpc/controller.h>
#include <folly/executors/InlineExecutor.h>
#include <folly/futures/HeapTimekeeper.h>
#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>

#include "core/framework/embedding_transfer/embedding_transfer_codec.h"
#include "core/runtime/options.h"
#include "core/util/scope_guard.h"

#if defined(USE_NPU)
#include <c10/core/DeviceGuard.h>

#include "core/framework/embedding_transfer/mooncake_embedding_transfer.h"
#endif

#include "core/framework/observability/encoder_trace.h"

namespace xllm {
namespace {

// Outlives one receive lease so staged outputs survive delayed Accept RPCs.
constexpr std::chrono::seconds kUnclaimedOutputTtl{120};

class ReportCall final : public google::protobuf::Closure {
 public:
  void Run() override {
    std::unique_ptr<ReportCall> self(this);
    if (controller_.Failed()) {
      LOG(WARNING) << "Embedding item delivery notification failed: endpoint="
                   << endpoint_ << ", items=" << request_.items_size()
                   << ", error=" << controller_.ErrorText();
    }
    if (done_) {
      done_();
    }
  }

  std::shared_ptr<brpc::Channel> channel_;
  std::string endpoint_;
  brpc::Controller controller_;
  proto::ReportEmbeddingDeliveryRequest request_;
  proto::ReportEmbeddingDeliveryResponse response_;
  std::function<void()> done_;
};

void notify_embedding_delivery(const std::string& endpoint,
                               const std::vector<EmbeddingItemDelivery>& items,
                               std::function<void()> done) {
  std::shared_ptr<brpc::Channel> channel =
      open_embedding_control_channel(endpoint);
  if (channel == nullptr) {
    LOG(WARNING) << "Embedding item delivery channel unavailable: endpoint="
                 << endpoint << ", items=" << items.size();
    if (done) {
      done();
    }
    return;
  }
  auto call = std::make_unique<ReportCall>();
  call->controller_.set_max_retry(3);
  call->channel_ = channel;
  call->endpoint_ = endpoint;
  embedding_item_deliveries_to_proto(items, &call->request_);
  call->done_ = std::move(done);
  proto::EmbeddingControlService_Stub stub(channel.get());
  ReportCall* pending = call.release();
  stub.ReportEmbeddingDelivery(
      &pending->controller_, &pending->request_, &pending->response_, pending);
}

folly::Timekeeper* embedding_delivery_timekeeper() {
  static folly::HeapTimekeeper timekeeper;
  return &timekeeper;
}

}  // namespace

class EmbeddingDeliveryManager::CallbackLink final {
 public:
  explicit CallbackLink(EmbeddingDeliveryManager* manager)
      : manager_(manager) {}
  std::mutex mutex_;
  EmbeddingDeliveryManager* manager_;
};

EmbeddingDeliveryManager::EmbeddingDeliveryManager(
    size_t max_inflight_deliveries,
    std::unique_ptr<EmbeddingSendPool> pool,
    std::shared_ptr<EmbeddingTransfer> transfer)
    : max_inflight_deliveries_(max_inflight_deliveries),
      pool_(std::move(pool)),
      transfer_(std::move(transfer)),
      callback_link_(std::make_shared<CallbackLink>(this)) {
  CHECK(pool_ && transfer_);
  CHECK_GT(max_inflight_deliveries_, 0u);
}

EmbeddingDeliveryManager::~EmbeddingDeliveryManager() {
  shutdown(kEmbeddingShutdownTimeout);
}

std::pair<std::unique_ptr<EmbeddingDeliveryManager>, int64_t>
EmbeddingDeliveryManager::create(
    [[maybe_unused]] const torch::Device& device,
    const runtime::Options& options,
    [[maybe_unused]] size_t max_inflight_deliveries,
    [[maybe_unused]] int64_t encoder_cache_bytes,
    [[maybe_unused]] int64_t send_pool_capacity_bytes,
    [[maybe_unused]] int64_t device_budget_bytes) {
  const double utilization = options.max_memory_utilization();
  if (!(utilization > 0.0 && utilization <= 1.0)) {
    LOG(ERROR) << "max_memory_utilization must be in (0, 1]";
    return {};
  }
#if defined(USE_NPU)
  if (device.type() != torch::kPrivateUse1) {
    return {};
  }
  if (max_inflight_deliveries == 0) {
    LOG(ERROR) << "embedding_delivery_max_inflight_deliveries must be positive";
    return {};
  }
  const torch::DeviceGuard guard(device);
  std::shared_ptr<MooncakeEmbeddingTransfer> transfer =
      MooncakeEmbeddingTransfer::open(options.transfer_listen_port(), device);
  if (!transfer) {
    return {};
  }
  const int64_t budget_bytes =
      std::max<int64_t>(0, device_budget_bytes - encoder_cache_bytes);
  if (send_pool_capacity_bytes <= 0 ||
      send_pool_capacity_bytes > budget_bytes) {
    LOG(ERROR) << "Embedding send pool will not fit on device "
               << device.index()
               << ": requested_bytes=" << send_pool_capacity_bytes
               << ", budget_bytes=" << budget_bytes
               << ", encoder_cache_bytes=" << encoder_cache_bytes;
    return {};
  }

  LOG(INFO) << "Allocating embedding send pool on device " << device.index()
            << ": capacity_bytes=" << send_pool_capacity_bytes
            << ", budget_bytes=" << budget_bytes
            << ", encoder_cache_bytes=" << encoder_cache_bytes;
  auto pool = std::make_unique<EmbeddingSendPool>(
      MooncakeEmbeddingTransfer::build_slab_options(
          transfer, send_pool_capacity_bytes, device));
  return {std::make_unique<EmbeddingDeliveryManager>(
              max_inflight_deliveries, std::move(pool), std::move(transfer)),
          encoder_cache_bytes};
#else
  LOG(ERROR) << "Embedding transfer requires an NPU device";
  return {};
#endif
}

bool EmbeddingDeliveryManager::post(const std::weak_ptr<CallbackLink>& link,
                                    Event event) {
  std::shared_ptr<CallbackLink> shared = link.lock();
  if (shared != nullptr) {
    std::lock_guard<std::mutex> lock(shared->mutex_);
    EmbeddingDeliveryManager* manager = shared->manager_;
    if (manager != nullptr) {
      manager->control_.schedule([manager, event = std::move(event)]() mutable {
        event(*manager);
        manager->flush_notifications();
      });
      return true;
    }
  }
  return false;
}

void EmbeddingDeliveryManager::schedule(TimePoint due, Event event) {
  const auto delay = std::chrono::ceil<std::chrono::microseconds>(
      std::max(due - std::chrono::steady_clock::now(),
               std::chrono::steady_clock::duration::zero()));
  folly::futures::sleep(delay, embedding_delivery_timekeeper())
      .via(&folly::InlineExecutor::instance())
      .thenValue([link = std::weak_ptr(callback_link_),
                  event = std::move(event)](folly::Unit /*unused*/) mutable {
        post(link, std::move(event));
      });
}

EmbeddingDeliveryManager::StageOutcome
EmbeddingDeliveryManager::stage_and_publish(
    std::vector<EmbeddingDeliveryIdentity> delivery_ids,
    const std::vector<torch::Tensor>& tensors,
    const MMBatchData& cpu_inputs,
    const MMBatchData& device_inputs,
    StreamEventPtr producer_event,
    const std::vector<std::shared_ptr<proto::EncoderDeliveryTrace>>& reports) {
  const auto& inputs = cpu_inputs.mm_data_vec();
  CHECK_EQ(tensors.size(), inputs.size());
  CHECK_EQ(delivery_ids.size(), inputs.size());
  StageOutcome outcome;
  if (inputs.empty()) {
    return outcome;
  }
  outcome.results.resize(inputs.size());
  if (stopping_.load()) {
    outcome.results.assign(
        inputs.size(),
        EncoderResult{.status = {StatusCode::UNAVAILABLE,
                                 "Encoder delivery is stopping"}});
    return outcome;
  }

  std::vector<size_t> output_indices;
  std::promise<void> staged_promise;
  std::future<void> staged_future = staged_promise.get_future();
  const bool posted = post(
      callback_link_,
      [&delivery_ids,
       &reports,
       &tensors,
       &cpu_inputs,
       &device_inputs,
       &producer_event,
       &outcome,
       &output_indices,
       &staged_promise](EmbeddingDeliveryManager& manager) {
        ScopeGuard notify([&staged_promise] { staged_promise.set_value(); });
        manager.stage_on_control(delivery_ids,
                                 tensors,
                                 cpu_inputs,
                                 device_inputs,
                                 std::move(producer_event),
                                 outcome,
                                 output_indices,
                                 reports);
      });
  if (!posted) {
    outcome.results.assign(
        inputs.size(),
        EncoderResult{.status = {StatusCode::UNAVAILABLE,
                                 "Encoder delivery is stopping"}});
    return outcome;
  }
  // Serialize admission and slab reservation on control_; copies run on pool_.
  staged_future.wait();
  if (!outcome.retains_producer_inputs) {
    return outcome;
  }

  for (size_t index : output_indices) {
    const MMDataItem& item = inputs[index].items<MMItemVec>().front();
    const auto& state = item.state();
    MMDataItem media_identity(item.type());
    media_identity.mutable_state().mutable_mm_item_index() =
        state.mm_item_index();
    media_identity.mutable_state().mutable_schedule_data().key =
        state.schedule_data().key;
    const torch::Tensor& tensor = tensors[index];
    outcome.results[index] = {.shape = tensor.sizes().vec(),
                              .dtype = tensor.scalar_type(),
                              .mm_item = std::move(media_identity)};
  }
  return outcome;
}

void EmbeddingDeliveryManager::stage_on_control(
    std::vector<EmbeddingDeliveryIdentity>& delivery_ids,
    const std::vector<torch::Tensor>& tensors,
    const MMBatchData& cpu_inputs,
    const MMBatchData& device_inputs,
    StreamEventPtr producer_event,
    StageOutcome& outcome,
    std::vector<size_t>& output_indices,
    const std::vector<std::shared_ptr<proto::EncoderDeliveryTrace>>& reports) {
  std::vector<EncoderResult>& results = outcome.results;
  if (stopping_.load()) {
    results.assign(delivery_ids.size(),
                   EncoderResult{.status = {StatusCode::UNAVAILABLE,
                                            "Encoder delivery is stopping"}});
    return;
  }

  const size_t max_batch_embeddings =
      std::min(delivery_ids.size(), max_inflight_deliveries_);
  auto handles = std::make_shared<std::vector<DeliveryHandle>>();
  handles->reserve(max_batch_embeddings);
  output_indices.reserve(max_batch_embeddings);
  std::unordered_set<EmbeddingDeliveryIdentity, IdentityHash> batch_keys;
  batch_keys.reserve(max_batch_embeddings);

  size_t projected_inflight = deliveries_.size();
  for (size_t index = 0; index < delivery_ids.size(); ++index) {
    EmbeddingDeliveryIdentity& key = delivery_ids[index];
    if (cancelled_requests_.contains(key.request_uid)) {
      results[index].status = {StatusCode::CANCELLED,
                               "encoder request cancelled"};
      continue;
    }
    if (!batch_keys.insert(key).second) {
      results[index].status = {StatusCode::UNAVAILABLE,
                               "Encoder output identity is already reserved"};
      continue;
    }
    const auto found = deliveries_.find(key);
    uint64_t generation = 0;
    if (found == deliveries_.end()) {
      if (projected_inflight == max_inflight_deliveries_) {
        results[index].status = {StatusCode::RESOURCE_EXHAUSTED,
                                 "Encoder output capacity exhausted"};
        continue;
      }
      ++projected_inflight;
      generation = next_generation_++;
    } else if (found->second.plan_state == PlanState::WAITING_SOURCE &&
               !found->second.staging_in_flight) {
      CHECK(!found->second.source.defined() &&
            found->second.pending_writes == 0);
      generation = found->second.generation;
    } else {
      results[index].status = {StatusCode::UNAVAILABLE,
                               "Encoder output identity is already reserved"};
      continue;
    }
    handles->emplace_back(DeliveryHandle{std::move(key), generation});
    output_indices.emplace_back(index);
  }
  if (output_indices.empty()) {
    return;
  }

  auto on_ready = [link = std::weak_ptr(callback_link_),
                   handles](std::vector<torch::Tensor> sources) {
    const TimePoint staged_at = std::chrono::steady_clock::now();
    post(link,
         [handles, staged_at, sources = std::move(sources)](
             EmbeddingDeliveryManager& manager) mutable {
           manager.on_staged(*handles, std::move(sources), staged_at);
         });
  };
  const Status staging_status = pool_->stage_async(tensors,
                                                   output_indices,
                                                   cpu_inputs,
                                                   device_inputs,
                                                   std::move(producer_event),
                                                   std::move(on_ready));
  if (!staging_status.ok()) {
    for (size_t index : output_indices) {
      results[index].status = staging_status;
    }
    output_indices.clear();
    for (const DeliveryHandle& handle : *handles) {
      Delivery* delivery = find_delivery(handle);
      if (delivery != nullptr &&
          delivery->plan_state == PlanState::WAITING_SOURCE &&
          !delivery->staging_in_flight) {
        settle_not_written(
            handle.key, *delivery, "encoder output could not be staged");
      }
    }
    return;
  }

  for (const DeliveryHandle& handle : *handles) {
    const auto found = deliveries_.find(handle.key);
    if (found == deliveries_.end()) {
      auto [inserted, ok] = deliveries_.try_emplace(handle.key);
      CHECK(ok);
      inserted->second.generation = handle.generation;
      inserted->second.staging_in_flight = true;
      index_delivery(handle.key);
    } else {
      found->second.staging_in_flight = true;
    }
  }
  for (size_t i = 0; i < handles->size() && i < output_indices.size(); ++i) {
    const size_t pos = output_indices[i];
    if (pos < reports.size()) {
      if (auto* delivery = find_delivery((*handles)[i])) {
        delivery->trace = reports[pos];
      }
    }
  }
  outcome.retains_producer_inputs = true;
}

void EmbeddingDeliveryManager::accept(
    EmbeddingDeliveryPlan plan,
    std::function<void(EmbeddingDeliveryAcceptance)> done) {
  const TimePoint received_at = std::chrono::steady_clock::now();
  auto completion =
      std::make_shared<std::function<void(EmbeddingDeliveryAcceptance)>>(
          std::move(done));
  if (!post(callback_link_,
            [plan = std::move(plan), completion, received_at](
                EmbeddingDeliveryManager& manager) mutable {
              (*completion)(
                  manager.accept_on_control(std::move(plan), received_at));
            })) {
    (*completion)(
        {EmbeddingAcceptCode::REJECTED, "embedding delivery is stopped"});
  }
}

void EmbeddingDeliveryManager::accept_batch(
    std::vector<EmbeddingDeliveryPlan> plans,
    std::function<void(std::vector<EmbeddingDeliveryAcceptance>)> done) {
  const TimePoint received_at = std::chrono::steady_clock::now();
  const size_t count = plans.size();
  auto completion = std::make_shared<
      std::function<void(std::vector<EmbeddingDeliveryAcceptance>)>>(
      std::move(done));
  if (!post(callback_link_,
            [plans = std::move(plans), completion, received_at](
                EmbeddingDeliveryManager& manager) mutable {
              std::vector<EmbeddingDeliveryAcceptance> results;
              results.reserve(plans.size());
              for (auto& plan : plans) {
                results.emplace_back(
                    manager.accept_on_control(std::move(plan), received_at));
              }
              (*completion)(std::move(results));
            })) {
    (*completion)(std::vector<EmbeddingDeliveryAcceptance>(
        count,
        EmbeddingDeliveryAcceptance{EmbeddingAcceptCode::REJECTED,
                                    "embedding delivery is stopped"}));
  }
}

bool EmbeddingDeliveryManager::targets_match_source(
    const std::vector<EmbeddingWriteTarget>& targets,
    const torch::Tensor& source) {
  const uint64_t bytes = static_cast<uint64_t>(source.nbytes());
  // Fast path: shards already ordered by ascending `source_offset`.
  uint64_t next = 0;
  bool ordered_tiling = true;
  for (const EmbeddingWriteTarget& target : targets) {
    if (!is_valid_source_target(target, bytes)) {
      return false;
    }
    if (ordered_tiling && target.source_offset == next) {
      next += target.length;
    } else {
      ordered_tiling = false;
    }
  }
  if (ordered_tiling) {
    return next == bytes;
  }

  std::vector<const EmbeddingWriteTarget*> slices;
  slices.reserve(targets.size());
  for (const EmbeddingWriteTarget& target : targets) {
    slices.emplace_back(&target);
  }
  std::sort(
      slices.begin(),
      slices.end(),
      [](const EmbeddingWriteTarget* left, const EmbeddingWriteTarget* right) {
        return left->source_offset < right->source_offset;
      });
  next = 0;
  for (const EmbeddingWriteTarget* slice : slices) {
    if (slice->source_offset != next) {
      return false;
    }
    next += slice->length;
  }
  return next == bytes;
}

EmbeddingDeliveryAcceptance EmbeddingDeliveryManager::accept_on_control(
    EmbeddingDeliveryPlan plan,
    TimePoint received_at) {
  const TimePoint plan_lease_expires_at = received_at + plan.remaining_budget;
  if (std::chrono::steady_clock::now() >= plan_lease_expires_at) {
    return {EmbeddingAcceptCode::REJECTED, "request deadline expired"};
  }
  const EmbeddingDeliveryIdentity& key = plan.identity;
  if (cancelled_requests_.contains(key.request_uid)) {
    return {EmbeddingAcceptCode::REJECTED, "encoder request cancelled"};
  }
  if (stopping_.load()) {
    return {EmbeddingAcceptCode::REJECTED, "embedding delivery is stopping"};
  }

  Delivery* delivery = find_delivery(key);
  if (delivery != nullptr && delivery->plan_state != PlanState::UNCLAIMED) {
    return {EmbeddingAcceptCode::REJECTED, "delivery identity already exists"};
  }
  if (delivery == nullptr) {
    if (deliveries_.size() == max_inflight_deliveries_) {
      return {EmbeddingAcceptCode::REJECTED,
              "encoder output capacity exhausted"};
    }
    auto [inserted, ok] = deliveries_.try_emplace(key);
    CHECK(ok);
    inserted->second.generation = next_generation_++;
    index_delivery(key);
    delivery = &inserted->second;
  } else if (!delivery->staging_in_flight) {
    if (received_at >= delivery->expires_at) {
      erase_delivery(key);
      return {EmbeddingAcceptCode::REJECTED, "source output has expired"};
    }
    if (!targets_match_source(plan.targets, delivery->source)) {
      erase_delivery(key);
      return {EmbeddingAcceptCode::REJECTED,
              "target tensors do not match the source output"};
    }
  }

  delivery->plan_state = PlanState::WAITING_SOURCE;
  delivery->expires_at = plan_lease_expires_at;
  delivery->attach_id = std::move(plan.attach_id);
  delivery->report_endpoint = std::move(plan.report_endpoint);
  delivery->targets = std::move(plan.targets);

  if (!delivery->staging_in_flight && delivery->source.defined()) {
    start_writes(key, *delivery);
    return {EmbeddingAcceptCode::ACCEPTED, {}};
  }

  const DeliveryHandle handle{key, delivery->generation};
  schedule(plan_lease_expires_at, [handle](EmbeddingDeliveryManager& manager) {
    Delivery* current = manager.find_delivery(handle);
    if (current == nullptr ||
        current->plan_state != PlanState::WAITING_SOURCE) {
      return;
    }
    manager.settle_not_written(
        handle.key,
        *current,
        "request deadline expired waiting for encoder output");
  });
  return {EmbeddingAcceptCode::ACCEPTED, {}};
}

bool EmbeddingDeliveryManager::cancel_embedding_request(
    const std::string& uid) {
  if (uid.empty() || stopping_.load()) {
    return false;
  }
  return post(callback_link_, [uid](EmbeddingDeliveryManager& manager) {
    const TimePoint now = std::chrono::steady_clock::now();
    if (manager.cancelled_requests_.insert(uid).second) {
      manager.schedule(now + kUnclaimedOutputTtl,
                       [uid](EmbeddingDeliveryManager& owner) {
                         owner.cancelled_requests_.erase(uid);
                       });
    }
    const auto indexed = manager.deliveries_by_uid_.find(uid);
    if (indexed == manager.deliveries_by_uid_.end()) {
      return;
    }
    const std::vector<EmbeddingDeliveryIdentity> keys = indexed->second;
    for (const EmbeddingDeliveryIdentity& key : keys) {
      Delivery* delivery = manager.find_delivery(key);
      if (delivery == nullptr) {
        continue;
      }
      delivery->cancelled->store(true, std::memory_order_relaxed);
      if (delivery->plan_state == PlanState::UNCLAIMED) {
        if (!delivery->staging_in_flight) {
          manager.erase_delivery(key);
        }
        continue;
      }
      if (delivery->plan_state == PlanState::WAITING_SOURCE) {
        manager.settle_not_written(key, *delivery, "encoder request cancelled");
        continue;
      }
    }
  });
}

void EmbeddingDeliveryManager::on_staged(
    const std::vector<DeliveryHandle>& handles,
    std::vector<torch::Tensor> sources,
    TimePoint staged_at) {
  CHECK(sources.empty() || sources.size() == handles.size());
  const TimePoint unclaimed_expiry = staged_at + kUnclaimedOutputTtl;
  std::vector<DeliveryHandle> unclaimed;
  for (size_t index = 0; index < handles.size(); ++index) {
    const DeliveryHandle& handle = handles[index];
    Delivery* delivery = find_delivery(handle);
    if (delivery == nullptr) {
      continue;
    }
    delivery->staging_in_flight = false;
    const bool discard = stopping_.load() || sources.empty() ||
                         delivery->cancelled->load(std::memory_order_relaxed);

    if (delivery->plan_state == PlanState::UNCLAIMED) {
      if (discard) {
        if (!sources.empty()) {
          sources[index].reset();
        }
        erase_delivery(handle.key);
      } else {
        delivery->source = std::move(sources[index]);
        delivery->expires_at = unclaimed_expiry;
        if (unclaimed.empty()) {
          unclaimed.reserve(handles.size());
        }
        unclaimed.emplace_back(handle);
      }
      continue;
    }

    if (delivery->plan_state != PlanState::WAITING_SOURCE) {
      if (!sources.empty()) {
        sources[index].reset();
      }
      continue;
    }

    if (stopping_.load()) {
      settle_not_written(handle.key, *delivery, "encoder delivery is stopping");
    } else if (sources.empty()) {
      settle_not_written(
          handle.key, *delivery, "encoder output could not be staged");
    } else if (std::chrono::steady_clock::now() >= delivery->expires_at) {
      settle_not_written(handle.key,
                         *delivery,
                         "request deadline expired waiting for encoder output");
    } else if (!targets_match_source(delivery->targets, sources[index])) {
      settle_not_written(handle.key,
                         *delivery,
                         "target tensors do not match the source output");
    } else {
      delivery->source = std::move(sources[index]);
      start_writes(handle.key, *delivery);
    }
  }

  if (!unclaimed.empty()) {
    schedule(
        unclaimed_expiry,
        [unclaimed = std::move(unclaimed)](EmbeddingDeliveryManager& manager) {
          for (const DeliveryHandle& handle : unclaimed) {
            Delivery* delivery = manager.find_delivery(handle);
            if (delivery != nullptr &&
                delivery->plan_state == PlanState::UNCLAIMED &&
                !delivery->staging_in_flight) {
              manager.erase_delivery(handle.key);
            }
          }
        });
  }
}

void EmbeddingDeliveryManager::settle_not_written(
    const EmbeddingDeliveryIdentity& key,
    Delivery& delivery,
    const char* reason) {
  CHECK(delivery.plan_state == PlanState::WAITING_SOURCE);
  LOG(WARNING) << "Embedding delivery abandoned: request_uid="
               << key.request_uid << ", mm_item_index=" << key.mm_item_index
               << ", reason=" << reason;
  enqueue_notification(delivery.report_endpoint,
                       key,
                       std::move(delivery.attach_id),
                       /*ok=*/false,
                       delivery);
  erase_delivery(key);
}

void EmbeddingDeliveryManager::start_writes(
    const EmbeddingDeliveryIdentity& key,
    Delivery& delivery) {
  if (delivery.trace) {
    delivery.write_start = std::chrono::steady_clock::now();
  }
  CHECK(delivery.plan_state == PlanState::WAITING_SOURCE);
  CHECK(delivery.source.defined() && !delivery.targets.empty() &&
        delivery.pending_writes == 0);
  if (std::chrono::steady_clock::now() >= delivery.expires_at) {
    settle_not_written(key, delivery, "receive lease expired before writing");
    return;
  }

  size_t non_empty_writes = 0;
  for (const EmbeddingWriteTarget& target : delivery.targets) {
    if (target.length != 0) {
      ++non_empty_writes;
    }
  }
  if (non_empty_writes == 0) {
    enqueue_notification(delivery.report_endpoint,
                         key,
                         std::move(delivery.attach_id),
                         /*ok=*/true,
                         delivery);
    erase_delivery(key);
    return;
  }

  const DeliveryHandle handle{key, delivery.generation};
  delivery.plan_state = PlanState::WRITING;
  delivery.all_writes_ok = true;
  delivery.pending_writes = non_empty_writes;
  total_pending_write_count_ += non_empty_writes;
  bool start_drain = false;
  {
    std::lock_guard<std::mutex> lock(writes_mutex_);
    pending_writes_.reserve(pending_writes_.size() + non_empty_writes);
    for (EmbeddingWriteTarget& target : delivery.targets) {
      if (target.length == 0) {
        continue;
      }
      pending_writes_.emplace_back(
          QueuedWrite{.handle = handle,
                      .source = delivery.source,
                      .target = std::move(target),
                      .lease_expires_at = delivery.expires_at,
                      .cancelled = delivery.cancelled});
    }
    start_drain = !std::exchange(writes_draining_, true);
  }
  if (delivery.trace) {
    delivery.trace->set_payload_bytes(delivery.source.nbytes());
  }
  delivery.source.reset();
  delivery.targets.clear();
  if (start_drain) {
    writers_.schedule([this] { drain_writes(); });
  }
}

void EmbeddingDeliveryManager::drain_writes() {
  const std::weak_ptr<CallbackLink> link = callback_link_;
  while (true) {
    std::vector<QueuedWrite> batch;
    {
      std::lock_guard<std::mutex> lock(writes_mutex_);
      if (pending_writes_.empty()) {
        writes_draining_ = false;
        return;
      }
      batch.swap(pending_writes_);
    }

    std::vector<WriteResult> completions;
    completions.reserve(batch.size());
    if (stopping_.load()) {
      for (QueuedWrite& item : batch) {
        completions.emplace_back(
            WriteResult{.handle = std::move(item.handle), .ok = false});
      }
    } else {
      const TimePoint now = std::chrono::steady_clock::now();
      std::vector<EmbeddingWrite> active_writes;
      std::vector<size_t> active_indices;
      active_writes.reserve(batch.size());
      active_indices.reserve(batch.size());
      for (size_t index = 0; index < batch.size(); ++index) {
        QueuedWrite& item = batch[index];
        if (item.cancelled->load(std::memory_order_relaxed) ||
            now >= item.lease_expires_at) {
          completions.emplace_back(
              WriteResult{.handle = std::move(item.handle), .ok = false});
          continue;
        }
        active_writes.emplace_back(
            EmbeddingWrite{.source = &item.source,
                           .target = item.target,
                           .deadline = item.lease_expires_at,
                           .cancelled = item.cancelled});
        active_indices.emplace_back(index);
      }
      if (!active_writes.empty()) {
        transfer_->write_batch(
            active_writes,
            [&batch, &active_indices, &completions](size_t active_pos,
                                                    bool ok) {
              QueuedWrite& item = batch[active_indices[active_pos]];
              completions.emplace_back(
                  WriteResult{.handle = std::move(item.handle), .ok = ok});
            });
      }
    }
    // Release staged Tensor references on writers_ before posting completion.
    batch.clear();
    post(link,
         [completions = std::move(completions)](
             EmbeddingDeliveryManager& manager) mutable {
           manager.complete_writes(std::move(completions));
         });
  }
}

void EmbeddingDeliveryManager::complete_writes(
    std::vector<WriteResult> completions) {
  for (WriteResult& result : completions) {
    Delivery* delivery = find_delivery(result.handle);
    CHECK(delivery != nullptr);
    CHECK(delivery->plan_state == PlanState::WRITING);
    delivery->all_writes_ok = delivery->all_writes_ok && result.ok;
    CHECK_GT(total_pending_write_count_, 0u);
    --total_pending_write_count_;
    CHECK_GT(delivery->pending_writes, 0u);
    if (--delivery->pending_writes == 0) {
      enqueue_notification(delivery->report_endpoint,
                           result.handle.key,
                           std::move(delivery->attach_id),
                           delivery->all_writes_ok,
                           *delivery);
      erase_delivery(result.handle.key);
    }
  }
  notify_drain();
}

void EmbeddingDeliveryManager::enqueue_notification(
    const std::string& endpoint,
    EmbeddingDeliveryIdentity identity,
    std::string attach_id,
    bool ok,
    Delivery& delivery) {
  if (delivery.trace && delivery.write_start != TimePoint{}) {
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - delivery.write_start)
                        .count();
    delivery.trace->set_write_us(us);
    if (!ok) {
      delivery.trace->clear_payload_bytes();
    }
    if (delivery.trace->has_decision()) {
      trace_encoder_op(delivery.trace->mutable_decision(),
                       "delivery_write",
                       ok ? "ok" : "error",
                       us);
    }
  }
  pending_notifications_[endpoint].emplace_back(
      EmbeddingItemDelivery{.identity = std::move(identity),
                            .attach_id = std::move(attach_id),
                            .ok = ok,
                            .trace = std::move(delivery.trace)});
}

void EmbeddingDeliveryManager::flush_notifications() {
  if (pending_notifications_.empty()) {
    return;
  }
  std::unordered_map<std::string, std::vector<EmbeddingItemDelivery>>
      batches_by_endpoint;
  batches_by_endpoint.swap(pending_notifications_);

  const std::weak_ptr<CallbackLink> link = callback_link_;
  for (auto& [endpoint, items] : batches_by_endpoint) {
    ++inflight_notifications_;
    notify_embedding_delivery(endpoint, items, [link]() {
      post(link, [](EmbeddingDeliveryManager& manager) {
        CHECK_GT(manager.inflight_notifications_, 0u);
        --manager.inflight_notifications_;
        manager.notify_drain();
      });
    });
  }
}

EmbeddingDeliveryManager::Delivery* EmbeddingDeliveryManager::find_delivery(
    const EmbeddingDeliveryIdentity& key) {
  const auto found = deliveries_.find(key);
  return found == deliveries_.end() ? nullptr : &found->second;
}

EmbeddingDeliveryManager::Delivery* EmbeddingDeliveryManager::find_delivery(
    const DeliveryHandle& handle) {
  const auto found = deliveries_.find(handle.key);
  if (found == deliveries_.end() ||
      found->second.generation != handle.generation) {
    return nullptr;
  }
  return &found->second;
}

void EmbeddingDeliveryManager::index_delivery(
    const EmbeddingDeliveryIdentity& key) {
  deliveries_by_uid_[key.request_uid].emplace_back(key);
}

void EmbeddingDeliveryManager::unindex_delivery(
    const EmbeddingDeliveryIdentity& key) {
  const auto found = deliveries_by_uid_.find(key.request_uid);
  if (found == deliveries_by_uid_.end()) {
    return;
  }
  std::erase(found->second, key);
  if (found->second.empty()) {
    deliveries_by_uid_.erase(found);
  }
}

void EmbeddingDeliveryManager::erase_delivery(
    const EmbeddingDeliveryIdentity& key) {
  const auto found = deliveries_.find(key);
  CHECK(found != deliveries_.end());
  found->second.source.reset();
  unindex_delivery(key);
  deliveries_.erase(found);
}

void EmbeddingDeliveryManager::notify_drain() {
  if (writes_drained_.has_value() && total_pending_write_count_ == 0) {
    writes_drained_->set_value();
    writes_drained_.reset();
  }
  if (notifications_drained_.has_value() && total_pending_write_count_ == 0 &&
      inflight_notifications_ == 0 && pending_notifications_.empty()) {
    notifications_drained_->set_value();
    notifications_drained_.reset();
  }
}

bool EmbeddingDeliveryManager::shutdown(std::chrono::milliseconds timeout) {
  std::lock_guard<std::mutex> lock(shutdown_mutex_);
  if (stopping_.exchange(true)) {
    return notifications_drained_on_shutdown_;
  }
  std::promise<void> writes_drained;
  std::promise<void> notifications_drained;
  std::future<void> writes = writes_drained.get_future();
  std::future<void> notifications = notifications_drained.get_future();
  const TimePoint deadline = std::chrono::steady_clock::now() + timeout;
  post(callback_link_,
       [writes_drained = std::move(writes_drained),
        notifications_drained = std::move(notifications_drained)](
           EmbeddingDeliveryManager& manager) mutable {
         std::vector<EmbeddingDeliveryIdentity> unclaimed_to_erase;
         std::vector<EmbeddingDeliveryIdentity> waiting_to_settle;
         unclaimed_to_erase.reserve(manager.deliveries_.size());
         waiting_to_settle.reserve(manager.deliveries_.size());
         for (const auto& [key, delivery] : manager.deliveries_) {
           if (delivery.plan_state == PlanState::UNCLAIMED) {
             if (!delivery.staging_in_flight) {
               unclaimed_to_erase.emplace_back(key);
             }
           } else if (delivery.plan_state == PlanState::WAITING_SOURCE) {
             waiting_to_settle.emplace_back(key);
           }
         }
         for (const EmbeddingDeliveryIdentity& key : unclaimed_to_erase) {
           manager.erase_delivery(key);
         }
         for (const EmbeddingDeliveryIdentity& key : waiting_to_settle) {
           Delivery* delivery = manager.find_delivery(key);
           if (delivery != nullptr &&
               delivery->plan_state == PlanState::WAITING_SOURCE) {
             manager.settle_not_written(
                 key, *delivery, "encoder delivery is stopping");
           }
         }
         manager.flush_notifications();
         manager.writes_drained_.emplace(std::move(writes_drained));
         manager.notifications_drained_.emplace(
             std::move(notifications_drained));
         manager.notify_drain();
       });
  CHECK(writes.wait_until(deadline) == std::future_status::ready)
      << "Embedding delivery shutdown timed out with active writes";
  notifications_drained_on_shutdown_ =
      notifications.wait_until(deadline) == std::future_status::ready;
  if (!notifications_drained_on_shutdown_) {
    LOG(WARNING)
        << "Embedding delivery shutdown timed out waiting for notifications";
  }
  pool_->shutdown();

  std::promise<void> closed;
  std::future<void> completion = closed.get_future();
  {
    std::lock_guard<std::mutex> link_lock(callback_link_->mutex_);
    callback_link_->manager_ = nullptr;
    control_.schedule([this, closed = std::move(closed)]() mutable {
      deliveries_.clear();
      deliveries_by_uid_.clear();
      cancelled_requests_.clear();
      pending_notifications_.clear();
      closed.set_value();
    });
  }
  completion.wait();
  return notifications_drained_on_shutdown_;
}

}  // namespace xllm
