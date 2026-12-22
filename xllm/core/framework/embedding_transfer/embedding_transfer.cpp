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

#include "core/framework/embedding_transfer/embedding_transfer.h"

#include <brpc/channel.h>
#include <glog/logging.h>
#include <google/protobuf/service.h>

#include <algorithm>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <utility>

#include "core/framework/embedding_transfer/embedding_transfer_codec.h"
#include "core/framework/observability/encoder_trace_contract.h"
#include "core/util/registered_slab_pool.h"
#include "core/util/scope_guard.h"

namespace xllm {

std::optional<int64_t> embedding_nbytes(torch::IntArrayRef shape,
                                        torch::ScalarType dtype) {
  if (static_cast<uint32_t>(dtype) >=
          static_cast<uint32_t>(torch::ScalarType::Undefined) ||
      shape.empty()) {
    return std::nullopt;
  }
  int64_t bytes = static_cast<int64_t>(torch::elementSize(dtype));
  for (const int64_t size : shape) {
    if (size <= 0 || size > std::numeric_limits<int64_t>::max() / bytes) {
      return std::nullopt;
    }
    bytes *= size;
  }
  return bytes;
}
namespace {

static_assert(static_cast<int32_t>(EmbeddingAcceptCode::ACCEPTED) ==
              proto::EMBEDDING_ACCEPT_CODE_ACCEPTED);
static_assert(static_cast<int32_t>(EmbeddingAcceptCode::REJECTED) ==
              proto::EMBEDDING_ACCEPT_CODE_REJECTED);
static_assert(static_cast<int32_t>(EmbeddingAcceptCode::UNKNOWN) ==
              proto::EMBEDDING_ACCEPT_CODE_UNKNOWN);

proto::EmbeddingReceiveCode embedding_receive_code_to_proto(StatusCode code) {
  switch (code) {
    case StatusCode::OK:
      return proto::EMBEDDING_RECEIVE_CODE_OK;
    case StatusCode::INVALID_ARGUMENT:
      return proto::EMBEDDING_RECEIVE_CODE_INVALID;
    case StatusCode::RESOURCE_EXHAUSTED:
      return proto::EMBEDDING_RECEIVE_CODE_RESOURCE_EXHAUSTED;
    case StatusCode::DEADLINE_EXCEEDED:
      return proto::EMBEDDING_RECEIVE_CODE_DEADLINE_EXCEEDED;
    case StatusCode::UNAVAILABLE:
      return proto::EMBEDDING_RECEIVE_CODE_UNAVAILABLE;
    default:
      LOG(FATAL) << "Unsupported embedding receive status code: "
                 << static_cast<int32_t>(code);
  }
}

Status proto_to_embedding_receive_error(proto::EmbeddingReceiveCode code,
                                        const std::string& detail) {
  switch (code) {
    case proto::EMBEDDING_RECEIVE_CODE_INVALID:
      return {StatusCode::INVALID_ARGUMENT, detail};
    case proto::EMBEDDING_RECEIVE_CODE_RESOURCE_EXHAUSTED:
      return {StatusCode::RESOURCE_EXHAUSTED, detail};
    case proto::EMBEDDING_RECEIVE_CODE_DEADLINE_EXCEEDED:
      return {StatusCode::DEADLINE_EXCEEDED, detail};
    case proto::EMBEDDING_RECEIVE_CODE_UNAVAILABLE:
      return {StatusCode::UNAVAILABLE, detail};
    default:
      return {StatusCode::UNAVAILABLE,
              "worker receive response is unavailable"};
  }
}

void embedding_write_target_to_proto(
    const EmbeddingWriteTarget& target,
    proto::EmbeddingWriteTarget* proto_target) {
  proto_target->set_rank(target.rank);
  proto_target->set_address(target.address);
  proto_target->set_length(target.length);
  proto_target->set_endpoint(target.endpoint);
  proto_target->set_source_offset(target.source_offset);
}

EmbeddingWriteTarget proto_to_embedding_write_target(
    const proto::EmbeddingWriteTarget& proto_target) {
  return EmbeddingWriteTarget{.rank = proto_target.rank(),
                              .address = proto_target.address(),
                              .length = proto_target.length(),
                              .endpoint = proto_target.endpoint(),
                              .source_offset = proto_target.source_offset()};
}

proto::EmbeddingAcceptCode embedding_accept_code_to_proto(
    EmbeddingAcceptCode code) {
  return static_cast<proto::EmbeddingAcceptCode>(code);
}

// An unset or unknown wire code has no domain value.
std::optional<EmbeddingAcceptCode> proto_to_embedding_accept_code(
    proto::EmbeddingAcceptCode code) {
  if (code == proto::EMBEDDING_ACCEPT_CODE_UNSPECIFIED ||
      !proto::EmbeddingAcceptCode_IsValid(code)) {
    return std::nullopt;
  }
  return static_cast<EmbeddingAcceptCode>(code);
}

// A wire hash is either the full key or an encoding error. It must not fold
// into the all-zero key, which is itself a legal identity.
std::optional<XXH3Key> proto_to_mm_hash(const std::string& bytes) {
  if (bytes.size() != sizeof(XXH3Key::data)) {
    return std::nullopt;
  }
  return XXH3Key(reinterpret_cast<const uint8_t*>(bytes.data()));
}

void mm_hash_to_proto(const XXH3Key& key, std::string* bytes) {
  bytes->assign(reinterpret_cast<const char*>(key.data), sizeof(key.data));
}

void embedding_delivery_identity_to_proto(
    const EmbeddingDeliveryIdentity& identity,
    proto::EmbeddingDeliveryIdentity* proto_identity) {
  proto_identity->set_request_uid(identity.request_uid);
  proto_identity->set_mm_item_index(identity.mm_item_index);
  mm_hash_to_proto(identity.mm_hash, proto_identity->mutable_mm_hash());
}

// A plan is decoded before the source exists, so only its range structure can
// be checked here; the sender checks each slice against the staged tensor. A
// rank whose row block is empty still receives a zero-length target, so the
// length may be zero but address + length must not wrap.
bool is_valid_unbounded_target(const EmbeddingWriteTarget& target) {
  return target.address != 0 &&
         target.address <= std::numeric_limits<uint64_t>::max() - target.length;
}

}  // namespace

std::shared_ptr<brpc::Channel> open_embedding_control_channel(
    const std::string& endpoint) {
  static std::shared_mutex cache_mutex;
  static std::unordered_map<std::string, std::shared_ptr<brpc::Channel>>
      channel_cache;

  {
    std::shared_lock<std::shared_mutex> lock(cache_mutex);
    auto it = channel_cache.find(endpoint);
    if (it != channel_cache.end()) {
      return it->second;
    }
  }

  auto channel = std::make_shared<brpc::Channel>();
  brpc::ChannelOptions options;
  options.connection_type = "pooled";
  options.timeout_ms = kEmbeddingRpcTimeoutMs;
  options.connect_timeout_ms = kEmbeddingRpcTimeoutMs;
  options.max_retry = 0;
  if (channel->Init(endpoint.c_str(), "", &options) != 0) {
    return nullptr;
  }

  std::unique_lock<std::shared_mutex> lock(cache_mutex);
  return channel_cache.try_emplace(endpoint, std::move(channel)).first->second;
}

void embedding_delivery_plan_to_proto(
    const EmbeddingDeliveryPlan& plan,
    proto::EmbeddingDeliveryPlan* proto_plan) {
  embedding_delivery_identity_to_proto(plan.identity,
                                       proto_plan->mutable_identity());
  proto_plan->set_attach_id(plan.attach_id);
  proto_plan->set_report_endpoint(plan.report_endpoint);
  proto_plan->mutable_targets()->Reserve(
      static_cast<int32_t>(plan.targets.size()));
  for (const auto& target : plan.targets) {
    embedding_write_target_to_proto(target, proto_plan->add_targets());
  }
  proto_plan->set_remaining_budget_ms(static_cast<uint32_t>(std::min<int64_t>(
      plan.remaining_budget.count(), std::numeric_limits<uint32_t>::max())));
}

std::optional<EmbeddingDeliveryPlan> proto_to_embedding_delivery_plan(
    const proto::EmbeddingDeliveryPlan& proto_plan) {
  const auto& identity = proto_plan.identity();
  const auto mm_hash = proto_to_mm_hash(identity.mm_hash());
  if (identity.request_uid().empty() || proto_plan.attach_id().empty() ||
      proto_plan.report_endpoint().empty() || proto_plan.targets_size() == 0 ||
      proto_plan.remaining_budget_ms() == 0 || !mm_hash) {
    return std::nullopt;
  }
  EmbeddingDeliveryPlan plan;
  plan.identity = {identity.request_uid(), identity.mm_item_index(), *mm_hash};
  plan.attach_id = proto_plan.attach_id();
  plan.report_endpoint = proto_plan.report_endpoint();
  plan.remaining_budget =
      std::chrono::milliseconds(proto_plan.remaining_budget_ms());
  plan.targets.reserve(proto_plan.targets_size());
  for (const auto& proto_target : proto_plan.targets()) {
    auto target = proto_to_embedding_write_target(proto_target);
    if (!is_valid_unbounded_target(target) ||
        (!plan.targets.empty() && target.rank <= plan.targets.back().rank)) {
      return std::nullopt;
    }
    plan.targets.emplace_back(std::move(target));
  }
  return plan;
}

namespace {

EmbeddingDeliveryAcceptance decode_embedding_delivery_acceptance(
    std::optional<EmbeddingAcceptCode> code,
    std::string detail) {
  if (!code) {
    return {EmbeddingAcceptCode::UNKNOWN, "embedding acceptance is unknown"};
  }
  if (*code == EmbeddingAcceptCode::ACCEPTED) {
    return {*code, {}};
  }
  return {*code, std::move(detail)};
}

}  // namespace

void embedding_delivery_acceptance_to_proto(
    const EmbeddingDeliveryAcceptance& acceptance,
    proto::AcceptEmbeddingDeliveryResponse* response) {
  response->set_code(embedding_accept_code_to_proto(acceptance.code));
  response->set_detail(acceptance.detail);
}

void embedding_delivery_acceptance_to_proto(
    const EmbeddingDeliveryAcceptance& acceptance,
    proto::EmbeddingDeliveryAcceptance* proto_acceptance) {
  proto_acceptance->set_code(embedding_accept_code_to_proto(acceptance.code));
  proto_acceptance->set_detail(acceptance.detail);
}

EmbeddingDeliveryAcceptance proto_to_embedding_delivery_acceptance(
    proto::AcceptEmbeddingDeliveryResponse response) {
  return decode_embedding_delivery_acceptance(
      proto_to_embedding_accept_code(response.code()),
      std::move(*response.mutable_detail()));
}

EmbeddingDeliveryAcceptance proto_to_embedding_delivery_acceptance(
    proto::EmbeddingDeliveryAcceptance acceptance) {
  return decode_embedding_delivery_acceptance(
      proto_to_embedding_accept_code(acceptance.code()),
      std::move(*acceptance.mutable_detail()));
}

std::vector<EmbeddingDeliveryAcceptance>
proto_to_embedding_delivery_acceptances(
    proto::AcceptEmbeddingDeliveryResponse response,
    size_t expected_count) {
  std::vector<EmbeddingDeliveryAcceptance> results;
  results.reserve(expected_count);
  if (static_cast<size_t>(response.acceptances_size()) == expected_count) {
    for (int32_t i = 0; i < response.acceptances_size(); ++i) {
      results.emplace_back(proto_to_embedding_delivery_acceptance(
          std::move(*response.mutable_acceptances(i))));
    }
    return results;
  }
  results.assign(
      expected_count,
      EmbeddingDeliveryAcceptance{EmbeddingAcceptCode::UNKNOWN,
                                  "invalid batched embedding Accept response"});
  return results;
}

EmbeddingDeliveryPlanBatch proto_to_embedding_delivery_plan_batch(
    const proto::AcceptEmbeddingDeliveryRequest& request) {
  const size_t total = static_cast<size_t>(request.plans_size());
  EmbeddingDeliveryPlanBatch batch;
  batch.plans.reserve(total);
  batch.plan_indices.reserve(total);
  batch.results.assign(
      total,
      EmbeddingDeliveryAcceptance{EmbeddingAcceptCode::REJECTED,
                                  "invalid embedding delivery plan"});
  for (size_t i = 0; i < total; ++i) {
    auto plan =
        proto_to_embedding_delivery_plan(request.plans(static_cast<int>(i)));
    if (plan) {
      batch.plans.emplace_back(std::move(*plan));
      batch.plan_indices.emplace_back(i);
    }
  }
  return batch;
}

void embedding_delivery_acceptance_batch_to_proto(
    std::vector<EmbeddingDeliveryAcceptance> acceptances,
    const std::vector<size_t>& plan_indices,
    std::vector<EmbeddingDeliveryAcceptance> results,
    proto::AcceptEmbeddingDeliveryResponse* response) {
  for (size_t i = 0; i < plan_indices.size(); ++i) {
    results[plan_indices[i]] =
        i < acceptances.size()
            ? std::move(acceptances[i])
            : EmbeddingDeliveryAcceptance{EmbeddingAcceptCode::UNKNOWN,
                                          "missing embedding Accept response"};
  }
  response->mutable_acceptances()->Reserve(static_cast<int>(results.size()));
  for (const auto& acceptance : results) {
    embedding_delivery_acceptance_to_proto(acceptance,
                                           response->add_acceptances());
  }
}

bool handle_batched_accept_embedding_delivery(
    google::protobuf::RpcController* controller,
    const proto::AcceptEmbeddingDeliveryRequest& request,
    proto::AcceptEmbeddingDeliveryResponse* response,
    google::protobuf::Closure* done,
    const EmbeddingDeliveryBatchDispatch& dispatch) {
  if (request.plans_size() == 0) {
    return false;
  }
  if (controller != nullptr && controller->IsCanceled()) {
    ScopeGuard guard([done] {
      if (done != nullptr) {
        done->Run();
      }
    });
    std::vector<EmbeddingDeliveryAcceptance> cancelled(
        static_cast<size_t>(request.plans_size()),
        EmbeddingDeliveryAcceptance{EmbeddingAcceptCode::REJECTED,
                                    "accept RPC was cancelled"});
    embedding_delivery_acceptance_batch_to_proto(
        {}, {}, std::move(cancelled), response);
    return true;
  }
  EmbeddingDeliveryPlanBatch batch =
      proto_to_embedding_delivery_plan_batch(request);
  std::vector<EmbeddingDeliveryPlan> plans = std::move(batch.plans);
  std::vector<size_t> plan_indices = std::move(batch.plan_indices);
  std::vector<EmbeddingDeliveryAcceptance> results = std::move(batch.results);
  auto finish =
      [response,
       done,
       plan_indices = std::move(plan_indices),
       results = std::move(results)](
          std::vector<EmbeddingDeliveryAcceptance> acceptances) mutable {
        ScopeGuard guard([done] {
          if (done != nullptr) {
            done->Run();
          }
        });
        embedding_delivery_acceptance_batch_to_proto(
            std::move(acceptances), plan_indices, std::move(results), response);
      };
  if (plans.empty()) {
    finish({});
    return true;
  }
  dispatch(std::move(plans), std::move(finish));
  return true;
}

void embedding_item_deliveries_to_proto(
    const std::vector<EmbeddingItemDelivery>& items,
    proto::ReportEmbeddingDeliveryRequest* request) {
  request->mutable_items()->Reserve(static_cast<int32_t>(items.size()));
  for (const EmbeddingItemDelivery& item : items) {
    auto* proto_item = request->add_items();
    embedding_delivery_identity_to_proto(item.identity,
                                         proto_item->mutable_identity());
    proto_item->set_attach_id(item.attach_id);
    proto_item->set_ok(item.ok);
    if (item.trace &&
        item.trace->ByteSizeLong() <= encoder_trace_contract::kMaxItemBytes) {
      *proto_item->mutable_encoder_trace() = *item.trace;
    }
  }
}

std::vector<EmbeddingItemDelivery> proto_to_embedding_item_deliveries(
    const proto::ReportEmbeddingDeliveryRequest& request) {
  std::vector<EmbeddingItemDelivery> items;
  items.reserve(request.items_size());
  for (const auto& proto_item : request.items()) {
    const auto& identity = proto_item.identity();
    const auto mm_hash = proto_to_mm_hash(identity.mm_hash());
    if (identity.request_uid().empty() || proto_item.attach_id().empty() ||
        !mm_hash) {
      LOG(ERROR) << "Dropping malformed embedding delivery item notification";
      continue;
    }
    items.emplace_back(
        EmbeddingItemDelivery{.identity = {identity.request_uid(),
                                           identity.mm_item_index(),
                                           *mm_hash},
                              .attach_id = proto_item.attach_id(),
                              .ok = proto_item.ok()});
    if (proto_item.has_encoder_trace() &&
        proto_item.encoder_trace().ByteSizeLong() <=
            encoder_trace_contract::kMaxItemBytes) {
      items.back().trace = std::make_shared<proto::EncoderDeliveryTrace>(
          proto_item.encoder_trace());
    }
  }
  return items;
}

void embedding_receive_item_to_proto(const EmbeddingReceiveItem& item,
                                     proto::EmbeddingReceiveItem* proto_item) {
  proto_item->set_mm_item_index(item.mm_item_index);
  mm_hash_to_proto(item.mm_hash, proto_item->mutable_mm_hash());
  proto_item->set_rows(static_cast<uint64_t>(item.rows));
}

std::optional<std::vector<EmbeddingReceiveItem>>
proto_to_embedding_receive_items(
    const proto::PrepareEmbeddingReceiveRequest& request) {
  std::vector<EmbeddingReceiveItem> items;
  items.reserve(request.items_size());
  for (const auto& proto_item : request.items()) {
    const auto mm_hash = proto_to_mm_hash(proto_item.mm_hash());
    if (!proto_item.has_mm_item_index() || proto_item.rows() == 0 ||
        proto_item.rows() >
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        !mm_hash) {
      return std::nullopt;
    }
    items.emplace_back(
        EmbeddingReceiveItem{.mm_item_index = proto_item.mm_item_index(),
                             .mm_hash = *mm_hash,
                             .rows = static_cast<int64_t>(proto_item.rows())});
  }
  return items;
}

void embedding_receive_preparation_to_proto(
    const EmbeddingReceivePreparation& preparation,
    proto::PrepareEmbeddingReceiveResponse* response) {
  response->set_code(
      embedding_receive_code_to_proto(preparation.status.code()));
  response->set_detail(preparation.status.message());
  response->set_may_hold_allocation(preparation.may_hold_allocation);
  response->mutable_targets()->Reserve(
      static_cast<int32_t>(preparation.targets.size()));
  for (const auto& target : preparation.targets) {
    embedding_write_target_to_proto(target, response->add_targets());
  }
}

EmbeddingReceivePreparation proto_to_embedding_receive_preparation(
    const proto::PrepareEmbeddingReceiveResponse& response) {
  EmbeddingReceivePreparation preparation;
  if (response.code() != proto::EMBEDDING_RECEIVE_CODE_OK) {
    preparation.status =
        proto_to_embedding_receive_error(response.code(), response.detail());
  }
  preparation.may_hold_allocation =
      !response.has_may_hold_allocation() || response.may_hold_allocation();
  preparation.targets.reserve(response.targets_size());
  for (const auto& target : response.targets()) {
    preparation.targets.emplace_back(proto_to_embedding_write_target(target));
  }
  return preparation;
}

bool is_valid_embedding_receive_target(const EmbeddingWriteTarget& target,
                                       uint32_t rank) {
  return target.rank == rank && is_valid_unbounded_target(target) &&
         target.address % RegisteredSlabPool::kAlignment == 0;
}

// A target must be a nonnull range that stays inside the source tensor. Every
// rank receives a slice of the source, so the length need not span it.
bool is_valid_source_target(const EmbeddingWriteTarget& target,
                            uint64_t nbytes) {
  return target.address != 0 && target.source_offset <= nbytes &&
         target.length <= nbytes - target.source_offset;
}

}  // namespace xllm
