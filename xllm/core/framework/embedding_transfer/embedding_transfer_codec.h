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

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "embedding_transfer.pb.h"

namespace brpc {
class Channel;
}  // namespace brpc

namespace xllm {

// Returns a cached pooled brpc::Channel (`kEmbeddingRpcTimeoutMs`,
// max_retry=0).
std::shared_ptr<brpc::Channel> open_embedding_control_channel(
    const std::string& endpoint);

void embedding_delivery_plan_to_proto(const EmbeddingDeliveryPlan& plan,
                                      proto::EmbeddingDeliveryPlan* proto_plan);
std::optional<EmbeddingDeliveryPlan> proto_to_embedding_delivery_plan(
    const proto::EmbeddingDeliveryPlan& proto_plan);

void embedding_delivery_acceptance_to_proto(
    const EmbeddingDeliveryAcceptance& acceptance,
    proto::AcceptEmbeddingDeliveryResponse* response);
void embedding_delivery_acceptance_to_proto(
    const EmbeddingDeliveryAcceptance& acceptance,
    proto::EmbeddingDeliveryAcceptance* proto_acceptance);
EmbeddingDeliveryAcceptance proto_to_embedding_delivery_acceptance(
    proto::AcceptEmbeddingDeliveryResponse response);
EmbeddingDeliveryAcceptance proto_to_embedding_delivery_acceptance(
    proto::EmbeddingDeliveryAcceptance acceptance);
// A count mismatch yields one UNKNOWN per expected plan.
std::vector<EmbeddingDeliveryAcceptance>
proto_to_embedding_delivery_acceptances(
    proto::AcceptEmbeddingDeliveryResponse response,
    size_t expected_count);

// Decoded batched Accept; rejected plans keep their placeholder.
struct EmbeddingDeliveryPlanBatch {
  std::vector<EmbeddingDeliveryPlan> plans;
  // Request index of each decoded plan.
  std::vector<size_t> plan_indices;
  // One result per request plan, pre-filled as rejected.
  std::vector<EmbeddingDeliveryAcceptance> results;
};
EmbeddingDeliveryPlanBatch proto_to_embedding_delivery_plan_batch(
    const proto::AcceptEmbeddingDeliveryRequest& request);
// Merges per-plan acceptances and emits them in request plan order.
void embedding_delivery_acceptance_batch_to_proto(
    std::vector<EmbeddingDeliveryAcceptance> acceptances,
    const std::vector<size_t>& plan_indices,
    std::vector<EmbeddingDeliveryAcceptance> results,
    proto::AcceptEmbeddingDeliveryResponse* response);
using EmbeddingDeliveryBatchCallback =
    std::function<void(std::vector<EmbeddingDeliveryAcceptance>)>;
using EmbeddingDeliveryBatchDispatch =
    std::function<void(std::vector<EmbeddingDeliveryPlan>,
                       EmbeddingDeliveryBatchCallback)>;
// Handles a batched Accept RPC when `request.plans_size() > 0`.
// Returns false for single-plan requests so the caller takes the single path.
bool handle_batched_accept_embedding_delivery(
    google::protobuf::RpcController* controller,
    const proto::AcceptEmbeddingDeliveryRequest& request,
    proto::AcceptEmbeddingDeliveryResponse* response,
    google::protobuf::Closure* done,
    const EmbeddingDeliveryBatchDispatch& dispatch);

void embedding_item_deliveries_to_proto(
    const std::vector<EmbeddingItemDelivery>& items,
    proto::ReportEmbeddingDeliveryRequest* request);
std::vector<EmbeddingItemDelivery> proto_to_embedding_item_deliveries(
    const proto::ReportEmbeddingDeliveryRequest& request);

void embedding_receive_item_to_proto(const EmbeddingReceiveItem& item,
                                     proto::EmbeddingReceiveItem* proto_item);
std::optional<std::vector<EmbeddingReceiveItem>>
proto_to_embedding_receive_items(
    const proto::PrepareEmbeddingReceiveRequest& request);

void embedding_receive_preparation_to_proto(
    const EmbeddingReceivePreparation& preparation,
    proto::PrepareEmbeddingReceiveResponse* response);
// Empty/unknown response decodes as UNAVAILABLE with may_hold_allocation=true.
EmbeddingReceivePreparation proto_to_embedding_receive_preparation(
    const proto::PrepareEmbeddingReceiveResponse& response);

}  // namespace xllm
