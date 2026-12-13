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

#include "core/distributed_runtime/embedding_control_service.h"

#include <brpc/closure_guard.h>

#include <utility>

#include "core/distributed_runtime/engine.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/embedding_transfer/embedding_transfer_codec.h"

namespace xllm {

void EmbeddingControlService::ReportEmbeddingDelivery(
    google::protobuf::RpcController* controller,
    const proto::ReportEmbeddingDeliveryRequest* request,
    proto::ReportEmbeddingDeliveryResponse* /*response*/,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  if (!engine_.report_embedding_delivery(
          proto_to_embedding_item_deliveries(*request))) {
    controller->SetFailed("Embedding receiver is unavailable");
  }
}

void EmbeddingControlService::AcceptEmbeddingDelivery(
    google::protobuf::RpcController* controller,
    const proto::AcceptEmbeddingDeliveryRequest* request,
    proto::AcceptEmbeddingDeliveryResponse* response,
    google::protobuf::Closure* done) {
  if (handle_batched_accept_embedding_delivery(
          controller,
          *request,
          response,
          done,
          [this](std::vector<EmbeddingDeliveryPlan> plans,
                 EmbeddingDeliveryBatchCallback complete) {
            engine_.accept_embedding_deliveries_async(std::move(plans),
                                                      std::move(complete));
          })) {
    return;
  }
  if (controller != nullptr && controller->IsCanceled()) {
    brpc::ClosureGuard guard(done);
    embedding_delivery_acceptance_to_proto(
        {EmbeddingAcceptCode::REJECTED, "accept RPC was cancelled"}, response);
    return;
  }
  auto plan = proto_to_embedding_delivery_plan(request->plan());
  if (!plan) {
    brpc::ClosureGuard guard(done);
    embedding_delivery_acceptance_to_proto(
        {EmbeddingAcceptCode::REJECTED, "invalid embedding delivery plan"},
        response);
    return;
  }
  engine_.accept_embedding_delivery_async(
      std::move(*plan),
      [response, done](EmbeddingDeliveryAcceptance acceptance) {
        brpc::ClosureGuard guard(done);
        embedding_delivery_acceptance_to_proto(acceptance, response);
      });
}

}  // namespace xllm
