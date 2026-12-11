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
#include <cmath>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>

#include "core/runtime/options.h"
#include "core/util/scope_guard.h"

#if defined(USE_NPU)
#include <c10/core/DeviceGuard.h>

#include "core/common/constants.h"
#include "core/framework/embedding_transfer/mooncake_embedding_transfer.h"
#include "core/platform/device.h"
#endif

namespace xllm {
namespace {

using ReportCallback = std::function<void(std::vector<EmbeddingTargetReport>,
                                          std::vector<EmbeddingTargetAck>)>;
// Must outlive one receive lease: an encoder can finish staging before the
// receiver sends Accept, and the output has to survive that gap. Twice the
// default lease leaves room for a late Accept and network jitter.
constexpr std::chrono::seconds kUnclaimedOutputTtl{120};

class ReportCall final : public google::protobuf::Closure {
 public:
  void Run() override {
    std::unique_ptr<ReportCall> self(this);
    done_(std::move(sent_reports_),
          controller_.Failed() ? std::vector<EmbeddingTargetAck>{}
                               : proto_to_embedding_target_acks(response_));
  }

  std::shared_ptr<brpc::Channel> channel_;
  brpc::Controller controller_;
  proto::ReportEmbeddingDeliveryRequest request_;
  proto::ReportEmbeddingDeliveryResponse response_;
  std::vector<EmbeddingTargetReport> sent_reports_;
  ReportCallback done_;
};

std::shared_ptr<brpc::Channel> get_report_channel(const std::string& endpoint) {
  static std::mutex cache_mutex;
  static std::unordered_map<std::string, std::shared_ptr<brpc::Channel>>
      channel_cache;

  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = channel_cache.find(endpoint);
    if (it != channel_cache.end()) {
      return it->second;
    }
  }

  auto channel = std::make_shared<brpc::Channel>();
  brpc::ChannelOptions channel_options;
  channel_options.timeout_ms = kEmbeddingRpcTimeoutMs;
  channel_options.connect_timeout_ms = kEmbeddingRpcTimeoutMs;
  channel_options.max_retry = 0;
  if (channel->Init(endpoint.c_str(), "", &channel_options) != 0) {
    return nullptr;
  }

  std::lock_guard<std::mutex> lock(cache_mutex);
  return channel_cache.try_emplace(endpoint, std::move(channel)).first->second;
}

void report_embedding_delivery(const std::string& endpoint,
                               std::vector<EmbeddingTargetReport> reports,
                               ReportCallback done) {
  std::shared_ptr<brpc::Channel> channel = get_report_channel(endpoint);
  if (channel == nullptr) {
    done(std::move(reports), {});
    return;
  }
  auto call = std::make_unique<ReportCall>();
  call->channel_ = channel;
  embedding_target_reports_to_proto(reports, &call->request_);
  call->sent_reports_ = std::move(reports);
  call->done_ = std::move(done);
  proto::EmbeddingControlService_Stub stub(channel.get());
  ReportCall* pending = call.release();
  stub.ReportEmbeddingDelivery(
      &pending->controller_, &pending->request_, &pending->response_, pending);
}

// A heap and one thread serve report retries and expiries without libevent.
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
    [[maybe_unused]] size_t max_inflight_deliveries) {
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
  const int64_t send_bytes = options.embedding_send_pool_size() * kBytesPerMiB;

  Device encoder_device(device);
  Device::empty_cache(encoder_device.index());
  const int64_t total_bytes = encoder_device.total_memory();
  const int64_t free_bytes = encoder_device.free_memory();
  // Keep runtime headroom and reserve the enabled encoder cache at its limit.
  const int64_t headroom_bytes =
      static_cast<int64_t>(std::ceil(total_bytes * (1.0 - utilization)));
  const int64_t available_bytes =
      std::max<int64_t>(0, free_bytes - headroom_bytes);
  const int64_t send_reserve =
      send_bytes == 0 ? available_bytes / 2 : send_bytes;
  const int64_t encoder_cache_bytes =
      options.encoder_cache_bytes(available_bytes - send_reserve);
  const int64_t budget_bytes =
      std::max<int64_t>(0, available_bytes - encoder_cache_bytes);
  const int64_t capacity_bytes = send_bytes == 0 ? budget_bytes : send_bytes;
  if (capacity_bytes <= 0 || capacity_bytes > budget_bytes) {
    LOG(ERROR) << "Embedding send pool will not fit on device "
               << encoder_device.index()
               << ": requested_bytes=" << capacity_bytes
               << ", budget_bytes=" << budget_bytes
               << ", free_bytes=" << free_bytes
               << ", headroom_bytes=" << headroom_bytes
               << ", encoder_cache_bytes=" << encoder_cache_bytes;
    return {};
  }

  LOG(INFO) << "Allocating embedding send pool on device "
            << encoder_device.index() << ": capacity_bytes=" << capacity_bytes
            << ", budget_bytes=" << budget_bytes
            << ", automatic=" << (send_bytes == 0);
  auto pool = std::make_unique<EmbeddingSendPool>(
      MooncakeEmbeddingTransfer::build_slab_options(
          transfer, capacity_bytes, device));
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
        manager->flush_reports();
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
    StreamEventPtr producer_event) {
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
                                 output_indices);
      });
  if (!posted) {
    outcome.results.assign(
        inputs.size(),
        EncoderResult{.status = {StatusCode::UNAVAILABLE,
                                 "Encoder delivery is stopping"}});
    return outcome;
  }
  // Intentional once-per-batch control_ round-trip: serializing admission with
  // host-side slab reservation keeps Delivery state single-threaded and
  // lock-free on control_ while copies still run asynchronously on pool_.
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
    std::vector<size_t>& output_indices) {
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
  std::unordered_set<EmbeddingDeliveryIdentity, EmbeddingDeliveryIdentityHash>
      batch_keys;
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

bool EmbeddingDeliveryManager::targets_match_source(
    const std::vector<EmbeddingWriteTarget>& targets,
    const torch::Tensor& source) {
  const uint64_t bytes = static_cast<uint64_t>(source.nbytes());
  // Fast path: receiver shards are normally in ascending source_offset order
  // and tile [0, bytes) contiguously without needing any heap allocation.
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
    if (received_at >= delivery->unclaimed_expires_at) {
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
  delivery->lease_expires_at = plan_lease_expires_at;
  delivery->report_endpoint = std::move(plan.report_endpoint);
  delivery->targets = std::move(plan.targets);
  ++accepted_delivery_count_;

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
    const std::string& uid,
    int64_t deadline_unix_ms) {
  if (uid.empty() || stopping_.load()) {
    return false;
  }
  return post(
      callback_link_,
      [uid, deadline_unix_ms](EmbeddingDeliveryManager& manager) {
        const TimePoint now = std::chrono::steady_clock::now();
        const auto wait = remaining_wait_unix_ms(deadline_unix_ms);
        if (wait.has_value() &&
            manager.cancelled_requests_.insert(uid).second) {
          manager.schedule(now + *wait, [uid](EmbeddingDeliveryManager& owner) {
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
          if (delivery->lease_expires_at > now) {
            delivery->lease_expires_at = now;
          }
          if (delivery->plan_state == PlanState::UNCLAIMED) {
            if (!delivery->staging_in_flight) {
              manager.erase_delivery(key);
            }
            continue;
          }
          if (delivery->plan_state == PlanState::WAITING_SOURCE) {
            manager.settle_not_written(
                key, *delivery, "encoder request cancelled");
            continue;
          }
          if (delivery->plan_state == PlanState::REPORTING &&
              delivery->inflight_reports == 0 &&
              !delivery->pending_reports.empty()) {
            delivery->pending_reports.clear();
            manager.erase_if_finished(key, *delivery);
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
        delivery->unclaimed_expires_at = unclaimed_expiry;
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
      erase_if_finished(handle.key, *delivery);
      continue;
    }

    if (stopping_.load()) {
      settle_not_written(handle.key, *delivery, "encoder delivery is stopping");
    } else if (sources.empty()) {
      settle_not_written(
          handle.key, *delivery, "encoder output could not be staged");
    } else if (std::chrono::steady_clock::now() >= delivery->lease_expires_at) {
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
  delivery.source.reset();
  delivery.plan_state = PlanState::REPORTING;
  delivery.pending_reports.reserve(delivery.targets.size());
  for (const EmbeddingWriteTarget& target : delivery.targets) {
    delivery.pending_reports.emplace_back(EmbeddingTargetReport{
        .identity = key,
        .rank = target.rank,
        .write_state = EmbeddingTargetWriteState::NOT_WRITTEN});
  }
  delivery.targets.clear();
  ready_report_handles_.emplace_back(DeliveryHandle{key, delivery.generation});
}

void EmbeddingDeliveryManager::start_writes(
    const EmbeddingDeliveryIdentity& key,
    Delivery& delivery) {
  CHECK(delivery.plan_state == PlanState::WAITING_SOURCE);
  CHECK(delivery.source.defined() && !delivery.targets.empty() &&
        delivery.pending_writes == 0);
  if (std::chrono::steady_clock::now() >= delivery.lease_expires_at) {
    settle_not_written(key, delivery, "receive lease expired before writing");
    return;
  }

  const DeliveryHandle handle{key, delivery.generation};
  delivery.plan_state = PlanState::WRITING;
  delivery.pending_reports.reserve(delivery.targets.size());
  size_t non_empty_writes = 0;
  for (const EmbeddingWriteTarget& target : delivery.targets) {
    const EmbeddingTargetWriteState initial_state =
        target.length == 0 ? EmbeddingTargetWriteState::SUCCEEDED
                           : EmbeddingTargetWriteState::PENDING;
    delivery.pending_reports.emplace_back(EmbeddingTargetReport{
        .identity = key, .rank = target.rank, .write_state = initial_state});
    if (target.length != 0) {
      ++non_empty_writes;
    }
  }

  if (non_empty_writes == 0) {
    delivery.targets.clear();
    delivery.source.reset();
    delivery.plan_state = PlanState::REPORTING;
    ready_report_handles_.emplace_back(handle);
    return;
  }

  delivery.pending_writes = non_empty_writes;
  total_pending_write_count_ += non_empty_writes;
  bool start_drain = false;
  {
    std::lock_guard<std::mutex> lock(writes_mutex_);
    pending_writes_.reserve(pending_writes_.size() + non_empty_writes);
    for (size_t index = 0; index < delivery.targets.size(); ++index) {
      if (delivery.targets[index].length == 0) {
        continue;
      }
      pending_writes_.emplace_back(
          QueuedWrite{.handle = handle,
                      .target_index = index,
                      .source = delivery.source,
                      .target = std::move(delivery.targets[index]),
                      .lease_expires_at = delivery.lease_expires_at,
                      .cancelled = delivery.cancelled});
    }
    start_drain = !std::exchange(writes_draining_, true);
  }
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
            WriteResult{.handle = std::move(item.handle),
                        .target_index = item.target_index,
                        .state = EmbeddingTargetWriteState::NOT_WRITTEN});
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
              WriteResult{.handle = std::move(item.handle),
                          .target_index = item.target_index,
                          .state = EmbeddingTargetWriteState::NOT_WRITTEN});
          continue;
        }
        active_writes.emplace_back(EmbeddingWrite{&item.source, item.target});
        active_indices.emplace_back(index);
      }
      if (!active_writes.empty()) {
        transfer_->write_batch(
            active_writes,
            [&batch, &active_indices, &completions](
                size_t active_pos, EmbeddingTargetWriteState state) {
              QueuedWrite& item = batch[active_indices[active_pos]];
              completions.emplace_back(
                  WriteResult{.handle = std::move(item.handle),
                              .target_index = item.target_index,
                              .state = state});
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
    CHECK_LT(result.target_index, delivery->pending_reports.size());
    delivery->pending_reports[result.target_index].write_state = result.state;
    CHECK_GT(total_pending_write_count_, 0u);
    --total_pending_write_count_;
    CHECK_GT(delivery->pending_writes, 0u);
    if (--delivery->pending_writes == 0) {
      delivery->source.reset();
      delivery->plan_state = PlanState::REPORTING;
      ready_report_handles_.emplace_back(std::move(result.handle));
    }
  }
  notify_drain();
}

void EmbeddingDeliveryManager::flush_reports() {
  if (ready_report_handles_.empty()) {
    return;
  }
  // Single pass to sum pending reports per endpoint so each outgoing vector
  // reserves its exact final capacity once without quadratic reallocations.
  std::unordered_map<std::string_view, size_t> counts_by_endpoint;
  counts_by_endpoint.reserve(ready_report_handles_.size());
  for (const DeliveryHandle& handle : ready_report_handles_) {
    const Delivery* delivery = find_delivery(handle);
    if (delivery == nullptr || delivery->pending_reports.empty()) {
      continue;
    }
    counts_by_endpoint[delivery->report_endpoint] +=
        delivery->pending_reports.size();
  }
  if (counts_by_endpoint.empty()) {
    ready_report_handles_.clear();
    return;
  }

  struct EndpointBatch {
    std::vector<uint64_t> generations;
    std::vector<EmbeddingTargetReport> reports;
  };
  std::unordered_map<std::string, EndpointBatch> batches_by_endpoint;
  batches_by_endpoint.reserve(counts_by_endpoint.size());
  for (const auto& [endpoint, total_reports] : counts_by_endpoint) {
    EndpointBatch& batch = batches_by_endpoint[std::string(endpoint)];
    batch.generations.reserve(total_reports);
    batch.reports.reserve(total_reports);
  }

  // Each EmbeddingTargetReport already owns its EmbeddingDeliveryIdentity, so
  // only the 8-byte generation scalar travels alongside it.
  for (const DeliveryHandle& handle : ready_report_handles_) {
    Delivery* delivery = find_delivery(handle);
    if (delivery == nullptr || delivery->pending_reports.empty()) {
      continue;
    }
    auto batch_it = batches_by_endpoint.find(delivery->report_endpoint);
    CHECK(batch_it != batches_by_endpoint.end());
    EndpointBatch& batch = batch_it->second;
    delivery->inflight_reports += delivery->pending_reports.size();
    for (EmbeddingTargetReport& report : delivery->pending_reports) {
      batch.generations.emplace_back(handle.generation);
      batch.reports.emplace_back(std::move(report));
    }
    delivery->pending_reports.clear();
  }
  ready_report_handles_.clear();

  const std::weak_ptr<CallbackLink> link = callback_link_;
  for (auto& [endpoint, batch] : batches_by_endpoint) {
    report_embedding_delivery(
        endpoint,
        std::move(batch.reports),
        [link, generations = std::move(batch.generations)](
            std::vector<EmbeddingTargetReport> sent_reports,
            std::vector<EmbeddingTargetAck> acks) mutable {
          post(link,
               [generations = std::move(generations),
                sent_reports = std::move(sent_reports),
                acks = std::move(acks)](
                   EmbeddingDeliveryManager& manager) mutable {
                 manager.complete_report_batch(
                     generations, std::move(sent_reports), acks);
               });
        });
  }
}

void EmbeddingDeliveryManager::complete_report_batch(
    const std::vector<uint64_t>& generations,
    std::vector<EmbeddingTargetReport> sent_reports,
    const std::vector<EmbeddingTargetAck>& acks) {
  CHECK_EQ(generations.size(), sent_reports.size());
  const TimePoint now = std::chrono::steady_clock::now();
  std::vector<DeliveryHandle> retry_handles;

  for (size_t index = 0; index < sent_reports.size(); ++index) {
    EmbeddingTargetReport& report = sent_reports[index];
    const uint64_t generation = generations[index];
    Delivery* delivery = find_delivery(report.identity, generation);
    if (delivery == nullptr) {
      continue;
    }
    CHECK_GT(delivery->inflight_reports, 0u);
    --delivery->inflight_reports;

    const bool acknowledged =
        std::ranges::any_of(acks, [&report](const EmbeddingTargetAck& ack) {
          return ack.rank == report.rank && ack.identity == report.identity;
        });
    const bool lease_closed = now >= delivery->lease_expires_at;
    if (acknowledged || lease_closed) {
      if (!acknowledged) {
        LOG(WARNING) << "Embedding Report abandoned at lease expiry: endpoint="
                     << delivery->report_endpoint << " rank=" << report.rank
                     << " request_uid=" << report.identity.request_uid
                     << " mm_item_index=" << report.identity.mm_item_index;
      }
      if (delivery->inflight_reports == 0 &&
          delivery->pending_reports.empty()) {
        erase_if_finished(report.identity, *delivery);
      }
    } else {
      if (!delivery->report_retry_scheduled) {
        delivery->report_retry_scheduled = true;
        retry_handles.emplace_back(DeliveryHandle{report.identity, generation});
      }
      delivery->pending_reports.emplace_back(std::move(report));
    }
  }

  if (!retry_handles.empty()) {
    const TimePoint retry_at = now + kEmbeddingRetryInterval;
    schedule(retry_at,
             [retry_handles =
                  std::move(retry_handles)](EmbeddingDeliveryManager& manager) {
               for (const DeliveryHandle& handle : retry_handles) {
                 Delivery* delivery = manager.find_delivery(handle);
                 if (delivery != nullptr) {
                   delivery->report_retry_scheduled = false;
                   manager.ready_report_handles_.emplace_back(handle);
                 }
               }
             });
  }
}

EmbeddingDeliveryManager::Delivery* EmbeddingDeliveryManager::find_delivery(
    const EmbeddingDeliveryIdentity& key) {
  const auto found = deliveries_.find(key);
  return found == deliveries_.end() ? nullptr : &found->second;
}

EmbeddingDeliveryManager::Delivery* EmbeddingDeliveryManager::find_delivery(
    const EmbeddingDeliveryIdentity& key,
    uint64_t generation) {
  const auto found = deliveries_.find(key);
  if (found == deliveries_.end() || found->second.generation != generation) {
    return nullptr;
  }
  return &found->second;
}

EmbeddingDeliveryManager::Delivery* EmbeddingDeliveryManager::find_delivery(
    const DeliveryHandle& handle) {
  return find_delivery(handle.key, handle.generation);
}

void EmbeddingDeliveryManager::erase_if_finished(
    const EmbeddingDeliveryIdentity& key,
    Delivery& delivery) {
  if (!delivery.staging_in_flight &&
      delivery.plan_state == PlanState::REPORTING &&
      delivery.pending_reports.empty() && delivery.inflight_reports == 0) {
    erase_delivery(key);
  }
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
  const bool had_accepted_plan =
      found->second.plan_state != PlanState::UNCLAIMED;
  found->second.source.reset();
  unindex_delivery(key);
  deliveries_.erase(found);
  if (had_accepted_plan) {
    CHECK_GT(accepted_delivery_count_, 0u);
    --accepted_delivery_count_;
  }
  notify_drain();
}

void EmbeddingDeliveryManager::notify_drain() {
  if (writes_drained_.has_value() && total_pending_write_count_ == 0) {
    writes_drained_->set_value();
    writes_drained_.reset();
  }
  if (reports_drained_.has_value() && accepted_delivery_count_ == 0) {
    reports_drained_->set_value();
    reports_drained_.reset();
  }
}

bool EmbeddingDeliveryManager::shutdown(std::chrono::milliseconds timeout) {
  std::lock_guard<std::mutex> lock(shutdown_mutex_);
  if (stopping_.exchange(true)) {
    return reports_drained_on_shutdown_;
  }
  std::promise<void> writes_drained;
  std::promise<void> reports_drained;
  std::future<void> writes = writes_drained.get_future();
  std::future<void> reports = reports_drained.get_future();
  const TimePoint deadline = std::chrono::steady_clock::now() + timeout;
  post(callback_link_,
       [writes_drained = std::move(writes_drained),
        reports_drained = std::move(reports_drained)](
           EmbeddingDeliveryManager& manager) mutable {
         manager.writes_drained_.emplace(std::move(writes_drained));
         manager.reports_drained_.emplace(std::move(reports_drained));
         std::vector<EmbeddingDeliveryIdentity> unclaimed_to_erase;
         for (auto& [key, delivery] : manager.deliveries_) {
           if (delivery.plan_state == PlanState::UNCLAIMED) {
             if (!delivery.staging_in_flight) {
               unclaimed_to_erase.emplace_back(key);
             }
           } else if (delivery.plan_state == PlanState::WAITING_SOURCE) {
             manager.settle_not_written(
                 key, delivery, "encoder delivery is stopping");
           }
         }
         for (const EmbeddingDeliveryIdentity& key : unclaimed_to_erase) {
           manager.erase_delivery(key);
         }
         manager.notify_drain();
       });
  CHECK(writes.wait_until(deadline) == std::future_status::ready)
      << "Embedding delivery shutdown timed out with active writes";
  reports_drained_on_shutdown_ =
      reports.wait_until(deadline) == std::future_status::ready;
  if (!reports_drained_on_shutdown_) {
    LOG(WARNING) << "Embedding delivery shutdown timed out waiting for reports";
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
      ready_report_handles_.clear();
      accepted_delivery_count_ = 0;
      closed.set_value();
    });
  }
  completion.wait();
  return reports_drained_on_shutdown_;
}

}  // namespace xllm
