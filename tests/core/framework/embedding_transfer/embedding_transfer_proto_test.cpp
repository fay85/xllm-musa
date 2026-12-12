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

#include <gtest/gtest.h>

#include <string>

#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/embedding_transfer/embedding_transfer_codec.h"
#include "embedding_transfer.pb.h"

namespace xllm {
namespace {

constexpr size_t kHashBytes = sizeof(XXH3Key::data);

std::string hash_bytes(size_t size) { return std::string(size, '\1'); }

proto::EmbeddingDeliveryPlan delivery_plan(const std::string& mm_hash) {
  proto::EmbeddingDeliveryPlan plan;
  plan.mutable_identity()->set_request_uid("request-uid");
  plan.mutable_identity()->set_mm_hash(mm_hash);
  plan.set_attach_id("attach-id");
  plan.set_report_endpoint("report-endpoint");
  plan.set_remaining_budget_ms(1'000);
  auto* target = plan.add_targets();
  target->set_address(4096);
  target->set_length(16);
  return plan;
}

proto::PrepareEmbeddingReceiveRequest receive_request(
    const std::string& mm_hash) {
  proto::PrepareEmbeddingReceiveRequest request;
  auto* item = request.add_items();
  item->set_mm_item_index(0);
  item->set_mm_hash(mm_hash);
  item->set_rows(4);
  return request;
}

// A wire hash is either the full key or an encoding error: a short or long one
// used to fold into the all-zero key, which is itself a legal identity.
TEST(EmbeddingTransferProtoTest, DecodeRejectsMalformedHash) {
  const std::string full = hash_bytes(kHashBytes);
  ASSERT_TRUE(
      proto_to_embedding_delivery_plan(delivery_plan(full)).has_value());
  ASSERT_TRUE(
      proto_to_embedding_receive_items(receive_request(full)).has_value());

  auto missing_attach = delivery_plan(full);
  missing_attach.clear_attach_id();
  EXPECT_FALSE(proto_to_embedding_delivery_plan(missing_attach).has_value());

  for (const size_t size : {size_t{0}, kHashBytes - 1, kHashBytes + 1}) {
    const std::string malformed = hash_bytes(size);
    EXPECT_FALSE(
        proto_to_embedding_delivery_plan(delivery_plan(malformed)).has_value());
    EXPECT_FALSE(proto_to_embedding_receive_items(receive_request(malformed))
                     .has_value());
  }
}

TEST(EmbeddingTransferProtoTest, DropsReportsWithMalformedHash) {
  proto::ReportEmbeddingDeliveryRequest request;
  for (const std::string& mm_hash : {hash_bytes(kHashBytes), std::string()}) {
    auto* item = request.add_items();
    item->mutable_identity()->set_request_uid("request-uid");
    item->mutable_identity()->set_mm_hash(mm_hash);
    item->set_attach_id("attach-id");
    item->set_ok(true);
  }
  auto* missing_attach = request.add_items();
  missing_attach->mutable_identity()->set_request_uid("request-uid");
  missing_attach->mutable_identity()->set_mm_hash(hash_bytes(kHashBytes));
  missing_attach->set_ok(true);

  EXPECT_EQ(proto_to_embedding_item_deliveries(request).size(), 1u);
}

}  // namespace
}  // namespace xllm
