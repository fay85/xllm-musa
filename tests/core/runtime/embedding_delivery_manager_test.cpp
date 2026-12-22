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

#include <brpc/server.h>
#include <butil/endpoint.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/framework/embedding_transfer/embedding_transfer_codec.h"
#include "core/util/scope_guard.h"
#include "tests/core/framework/embedding_transfer/transfer_test_helpers.h"

namespace xllm {
namespace {

// Targets are byte ranges into the staged source, so a test compares each
// target against the source's [source_offset, source_offset + length) bytes.
torch::Tensor source_byte_slice(const torch::Tensor& source,
                                uint64_t source_offset,
                                uint64_t length) {
  return source.contiguous()
      .flatten()
      .view(torch::kByte)
      .narrow(/*dim=*/0,
              static_cast<int64_t>(source_offset),
              static_cast<int64_t>(length));
}

std::unique_ptr<EmbeddingSendPool> make_send_pool() {
  return std::make_unique<EmbeddingSendPool>(RegisteredSlabPool::Options{
      .capacity_bytes = 4096, .register_memory = [](const torch::Tensor&) {
        return RegisteredSlabPool::RegistrationResult{
            .owner = std::make_shared<int32_t>(0)};
      }});
}

MMData encoder_input(uint32_t index) {
  MMDataItem item(MMType::IMAGE);
  item.mutable_state().mutable_mm_item_index() = index;
  item.mutable_data().emplace("image_grid_thw",
                              torch::ones({1, 3}, torch::kInt64));
  return MMData(MMType::IMAGE, MMItemVec{std::move(item)});
}

EncoderResult publish_embedding(
    EmbeddingDeliveryManager& manager,
    const torch::Tensor& source,
    uint32_t index = 0,
    std::string request_uid = "encoder-request",
    std::shared_ptr<proto::EncoderDeliveryTrace> trace = nullptr) {
  MMBatchData inputs;
  inputs.batch({encoder_input(index)});
  auto stage = manager.stage_and_publish({{std::move(request_uid), index}},
                                         {source},
                                         inputs,
                                         {},
                                         nullptr,
                                         {std::move(trace)});
  EXPECT_EQ(stage.results.size(), 1u);
  return std::move(stage.results.front());
}

EmbeddingDeliveryAcceptance accept_embedding(
    EmbeddingDeliveryManager& manager,
    const EmbeddingDeliveryPlan& plan) {
  auto promise = std::make_shared<std::promise<EmbeddingDeliveryAcceptance>>();
  auto future = promise->get_future();
  manager.accept(plan, [promise](EmbeddingDeliveryAcceptance response) {
    promise->set_value(std::move(response));
  });
  if (future.wait_for(std::chrono::seconds(3)) != std::future_status::ready) {
    ADD_FAILURE() << "Accept did not complete";
    return {};
  }
  return future.get();
}

class DeliveryReportServer final : public proto::EmbeddingControlService {
 public:
  bool start() {
    return server_.AddService(this, brpc::SERVER_DOESNT_OWN_SERVICE) == 0 &&
           server_.Start("127.0.0.1:0", nullptr) == 0;
  }

  std::string endpoint() const {
    return butil::endpoint2str(server_.listen_address()).c_str();
  }

  ~DeliveryReportServer() override {
    server_.Stop(0);
    server_.Join();
  }

  void ReportEmbeddingDelivery(
      google::protobuf::RpcController* /*controller*/,
      const proto::ReportEmbeddingDeliveryRequest* request,
      proto::ReportEmbeddingDeliveryResponse* /*response*/,
      google::protobuf::Closure* done) override {
    entered_.store(true);
    if (gate.valid()) {
      gate.wait();
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++request_count_;
      for (const auto& item : request->items()) {
        items_.emplace_back(item);
      }
    }
    done->Run();
  }

  bool entered() const { return entered_.load(); }
  std::shared_future<void> gate;

  std::vector<proto::EmbeddingItemDelivery> items() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return items_;
  }

  size_t request_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return request_count_;
  }

  std::optional<proto::EmbeddingItemDelivery> item(
      uint32_t mm_item_index) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& entry : items_) {
      if (entry.identity().mm_item_index() == mm_item_index) {
        return entry;
      }
    }
    return std::nullopt;
  }

 private:
  std::atomic<bool> entered_{false};
  mutable std::mutex mutex_;
  size_t request_count_ = 0;
  std::vector<proto::EmbeddingItemDelivery> items_;
  brpc::Server server_;
};

class CpuWrite final : public EmbeddingTransfer {
 public:
  void write_batch(std::span<const EmbeddingWrite> writes,
                   const WriteCompletion& complete) override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      batch_sizes_.emplace_back(writes.size());
    }
    ++batches;
    if (gate.valid()) {
      gate.wait();
    }
    const int64_t fail_rank = fail_rank_.load();
    for (size_t index = 0; index < writes.size(); ++index) {
      const auto& write = writes[index];
      if (fail_rank >= 0 &&
          write.target.rank == static_cast<uint32_t>(fail_rank)) {
        complete(index, /*ok=*/false);
        continue;
      }
      std::memcpy(reinterpret_cast<void*>(write.target.address),
                  static_cast<const char*>(write.source->data_ptr()) +
                      write.target.source_offset,
                  write.target.length);
      complete(index, /*ok=*/true);
    }
  }

  void set_fail_rank(uint32_t rank) {
    fail_rank_.store(static_cast<int64_t>(rank));
  }

  std::vector<size_t> batch_sizes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return batch_sizes_;
  }

  std::atomic<size_t> batches{0};
  // Assigned before the first write. Each batch waits until it is ready.
  std::shared_future<void> gate;

 private:
  std::atomic<int64_t> fail_rank_{-1};
  mutable std::mutex mutex_;
  std::vector<size_t> batch_sizes_;
};

class EmbeddingDeliveryManagerTest : public ::testing::Test {
 protected:
  void create(size_t max_inflight_deliveries = 1) {
    ASSERT_TRUE(reports_.start());
    auto transfer = std::make_unique<CpuWrite>();
    writer_ = transfer.get();
    manager_ = std::make_unique<EmbeddingDeliveryManager>(
        max_inflight_deliveries, make_send_pool(), std::move(transfer));
  }

  EmbeddingDeliveryPlan plan(
      const torch::Tensor& source,
      uint32_t index = 0,
      std::chrono::milliseconds budget = std::chrono::seconds(10)) {
    EmbeddingDeliveryPlan plan{.identity = {"encoder-request", index},
                               .attach_id = "attach-" + std::to_string(index),
                               .report_endpoint = reports_.endpoint(),
                               .remaining_budget = budget};
    targets_.reserve(2);
    plan.targets.reserve(2);
    // The two ranks split the source, so their slices tile it exactly once.
    const auto bytes = static_cast<uint64_t>(source.nbytes());
    const uint64_t half = bytes / 2;
    for (auto [rank, offset] :
         {std::pair{2u, uint64_t{0}}, std::pair{3u, half}}) {
      const uint64_t length = offset == 0 ? half : bytes - half;
      targets_.emplace_back(
          torch::zeros({static_cast<int64_t>(length)}, torch::kByte));
      plan.targets.emplace_back(EmbeddingWriteTarget{
          rank,
          reinterpret_cast<uint64_t>(targets_.back().data_ptr()),
          length,
          /*endpoint=*/{},
          offset});
    }
    return plan;
  }

  void TearDown() override {
    if (manager_) {
      manager_->shutdown(std::chrono::seconds(3));
    }
  }

  DeliveryReportServer reports_;
  std::vector<torch::Tensor> targets_;
  CpuWrite* writer_ = nullptr;
  std::unique_ptr<EmbeddingDeliveryManager> manager_;
};

TEST_F(EmbeddingDeliveryManagerTest, AcceptBeforeStagingWritesOnce) {
  ASSERT_NO_FATAL_FAILURE(create());
  const auto source = torch::ones({1, 8}, torch::kBFloat16);
  auto delivery = plan(source);
  // A request can still use a ready transport even with less than one
  // Report RPC timeout left in its overall budget.
  delivery.remaining_budget = std::chrono::milliseconds(1900);
  ASSERT_EQ(accept_embedding(*manager_, delivery).code,
            EmbeddingAcceptCode::ACCEPTED);
  EXPECT_EQ(accept_embedding(*manager_, delivery).code,
            EmbeddingAcceptCode::REJECTED);
  EXPECT_EQ(writer_->batches.load(), 0u);

  auto trace = std::make_shared<proto::EncoderDeliveryTrace>();
  trace->set_attempt_seq(0);
  trace->set_executor_us(123);
  trace->mutable_decision()->set_item_index(0);
  ASSERT_TRUE(publish_embedding(*manager_, source, 0, "encoder-request", trace)
                  .status.ok());
  ASSERT_TRUE(
      test::await_transfer([&] { return reports_.item(0).has_value(); }));
  EXPECT_EQ(writer_->batches.load(), 1u);
  EXPECT_EQ(reports_.request_count(), 1u);
  const auto items = reports_.items();
  ASSERT_EQ(items.size(), 1u);
  EXPECT_TRUE(items.front().ok());
  const auto& observed = items.front().encoder_trace();
  EXPECT_TRUE(observed.has_attempt_seq());
  EXPECT_EQ(observed.executor_us(), 123);
  EXPECT_EQ(observed.payload_bytes(), source.nbytes());
  EXPECT_TRUE(observed.has_write_us());
  ASSERT_EQ(observed.decision().operations_size(), 1);
  EXPECT_EQ(observed.decision().operations(0).op(), "delivery_write");
  for (size_t index = 0; index < delivery.targets.size(); ++index) {
    const auto& target = delivery.targets[index];
    EXPECT_TRUE(torch::equal(
        targets_[index],
        source_byte_slice(source, target.source_offset, target.length)));
  }

  // Stage failure after Accept notifies ok=false immediately.
  auto failed_plan = plan(source, /*index=*/1, std::chrono::seconds(10));
  ASSERT_EQ(accept_embedding(*manager_, failed_plan).code,
            EmbeddingAcceptCode::ACCEPTED);
  const auto invalid_source = torch::ones({1, 8}, torch::kInt64);
  EXPECT_EQ(
      publish_embedding(*manager_, invalid_source, /*index=*/1).status.code(),
      StatusCode::INVALID_ARGUMENT);
  ASSERT_TRUE(
      test::await_transfer([&] { return reports_.item(1).has_value(); }));
  EXPECT_FALSE(reports_.item(1)->ok());
  ASSERT_TRUE(manager_->shutdown(std::chrono::seconds(3)));
}

TEST_F(EmbeddingDeliveryManagerTest, LeaseExpiryDoesNotRetireAnActiveWrite) {
  ASSERT_NO_FATAL_FAILURE(create(1));
  auto source = torch::ones({1, 8}, torch::kBFloat16);
  std::promise<void> release_writer;
  writer_->gate = release_writer.get_future().share();
  ScopeGuard release([&] { release_writer.set_value(); });
  // The write starts inside a short lease and then outlives it.
  auto delivery = plan(source, /*index=*/0, std::chrono::milliseconds(150));
  ASSERT_EQ(accept_embedding(*manager_, delivery).code,
            EmbeddingAcceptCode::ACCEPTED);
  ASSERT_TRUE(publish_embedding(*manager_, source).status.ok());
  ASSERT_TRUE(
      test::await_transfer([&] { return writer_->batches.load() == 1; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  // Lease expiry does not retire an in-flight write while the writer owns it.
  EXPECT_FALSE(reports_.item(0).has_value());
  EXPECT_EQ(publish_embedding(*manager_, source, /*index=*/1).status.code(),
            StatusCode::RESOURCE_EXHAUSTED);
  release_writer.set_value();
  release.dismiss();
  ASSERT_TRUE(
      test::await_transfer([&] { return reports_.item(0).has_value(); }));
  EXPECT_TRUE(reports_.item(0)->ok());
}

TEST_F(EmbeddingDeliveryManagerTest, StagedSourceWaitsForPlanBeforeLease) {
  ASSERT_NO_FATAL_FAILURE(create(1));
  const auto source = torch::ones({1, 8}, torch::kBFloat16);
  ASSERT_TRUE(publish_embedding(*manager_, source).status.ok());
  // No plan means no lease yet, so the staged output waits under the unclaimed
  // TTL instead of starting its own clock.
  std::this_thread::sleep_for(std::chrono::milliseconds(220));
  EXPECT_EQ(writer_->batches.load(), 0u);
  ASSERT_EQ(accept_embedding(*manager_, plan(source)).code,
            EmbeddingAcceptCode::ACCEPTED);
  ASSERT_TRUE(
      test::await_transfer([&] { return reports_.item(0).has_value(); }));
  EXPECT_TRUE(reports_.item(0)->ok());
}

TEST_F(EmbeddingDeliveryManagerTest, RejectsSlicesOutsideTheStagedSource) {
  ASSERT_NO_FATAL_FAILURE(create());
  const auto source = torch::ones({1, 8}, torch::kBFloat16);
  auto delivery = plan(source);
  // A rank may claim only its own row block, never bytes the source lacks.
  delivery.targets.front().source_offset = source.nbytes();
  ASSERT_TRUE(publish_embedding(*manager_, source).status.ok());
  // Staging copies the output off the calling thread. Wait for it to land so
  // Accept compares against the staged tensor instead of taking the
  // late-staging path that only abandons the delivery after the fact.
  std::this_thread::sleep_for(std::chrono::milliseconds(220));
  EXPECT_EQ(accept_embedding(*manager_, delivery).code,
            EmbeddingAcceptCode::REJECTED);
  EXPECT_EQ(writer_->batches.load(), 0u);
}

TEST_F(EmbeddingDeliveryManagerTest, CancellationBeforeAcceptFencesLateSource) {
  ASSERT_NO_FATAL_FAILURE(create(/*max_inflight_deliveries=*/2));
  const auto source = torch::ones({1, 8}, torch::kBFloat16);
  auto delivery = plan(source);
  ASSERT_TRUE(
      manager_->cancel_embedding_request(delivery.identity.request_uid));
  EXPECT_EQ(accept_embedding(*manager_, delivery).code,
            EmbeddingAcceptCode::REJECTED);
  EXPECT_EQ(publish_embedding(*manager_, source).status.code(),
            StatusCode::CANCELLED);
  EXPECT_EQ(writer_->batches.load(), 0u);

  // Shutdown drains failure notifications before returning.
  ASSERT_TRUE(
      publish_embedding(*manager_, source, /*index=*/1, "unclaimed-request")
          .status.ok());
  EmbeddingDeliveryPlan waiting = plan(source, /*index=*/2);
  waiting.identity.request_uid = "waiting-request";
  ASSERT_EQ(accept_embedding(*manager_, waiting).code,
            EmbeddingAcceptCode::ACCEPTED);

  std::promise<void> release_report;
  reports_.gate = release_report.get_future().share();
  ScopeGuard release([&] { release_report.set_value(); });
  auto shutdown_done = std::async(std::launch::async, [&] {
    return manager_->shutdown(std::chrono::seconds(3));
  });
  ASSERT_TRUE(test::await_transfer([&] { return reports_.entered(); }));
  EXPECT_EQ(shutdown_done.wait_for(std::chrono::milliseconds(50)),
            std::future_status::timeout);
  release_report.set_value();
  release.dismiss();
  EXPECT_TRUE(shutdown_done.get());
  ASSERT_TRUE(reports_.item(2).has_value());
  EXPECT_FALSE(reports_.item(2)->ok());
  EXPECT_EQ(reports_.item(2)->attach_id(), "attach-2");
}

TEST_F(EmbeddingDeliveryManagerTest, WritesQueuedDuringSubmissionShareNext) {
  ASSERT_NO_FATAL_FAILURE(create(/*max_inflight_deliveries=*/3));
  std::promise<void> release_writer;
  writer_->gate = release_writer.get_future().share();
  ScopeGuard release([&] { release_writer.set_value(); });
  std::vector<torch::Tensor> sources;
  std::vector<EmbeddingDeliveryPlan> plans;
  for (uint32_t index = 0; index < 3; ++index) {
    sources.emplace_back(torch::full({4}, static_cast<float>(index + 1)));
    ASSERT_TRUE(publish_embedding(*manager_, sources.back(), index).mm_item);
    plans.emplace_back(plan(sources.back(), index));
  }

  ASSERT_EQ(accept_embedding(*manager_, plans[0]).code,
            EmbeddingAcceptCode::ACCEPTED);
  ASSERT_TRUE(
      test::await_transfer([&] { return writer_->batches.load() == 1; }));
  ASSERT_EQ(accept_embedding(*manager_, plans[1]).code,
            EmbeddingAcceptCode::ACCEPTED);
  ASSERT_EQ(accept_embedding(*manager_, plans[2]).code,
            EmbeddingAcceptCode::ACCEPTED);
  release_writer.set_value();
  release.dismiss();

  ASSERT_TRUE(
      test::await_transfer([&] { return reports_.items().size() == 3u; }));
  EXPECT_EQ(writer_->batch_sizes(), (std::vector<size_t>{2, 4}));
  EXPECT_EQ(reports_.request_count(), 2u);
  for (const auto& entry : reports_.items()) {
    EXPECT_TRUE(entry.ok());
  }
  for (size_t index = 0; index < targets_.size(); ++index) {
    const auto& target = plans[index / 2].targets[index % 2];
    EXPECT_TRUE(torch::equal(
        targets_[index],
        source_byte_slice(
            sources[index / 2], target.source_offset, target.length)));
  }
}

TEST_F(EmbeddingDeliveryManagerTest,
       PartialWriteFailureNotifiesFailedAndReleasesCapacityImmediately) {
  ASSERT_NO_FATAL_FAILURE(create(/*max_inflight_deliveries=*/1));
  writer_->set_fail_rank(3u);
  const auto source = torch::tensor({2.f, 4.f, 6.f, 8.f});
  ASSERT_TRUE(publish_embedding(*manager_, source, /*index=*/7).mm_item);
  const auto delivery = plan(source, /*index=*/7);
  ASSERT_EQ(accept_embedding(*manager_, delivery).code,
            EmbeddingAcceptCode::ACCEPTED);
  ASSERT_TRUE(
      test::await_transfer([&] { return reports_.item(7).has_value(); }));
  EXPECT_FALSE(reports_.item(7)->ok());
  EXPECT_TRUE(torch::equal(targets_[0],
                           source_byte_slice(source,
                                             delivery.targets[0].source_offset,
                                             delivery.targets[0].length)));
  // Capacity returns right after writes complete without waiting on ACK retry.
  ASSERT_TRUE(test::await_transfer([&] {
    return publish_embedding(*manager_, source).mm_item.has_value();
  }));
}

TEST(EmbeddingDeliveryPlanValidation, AcceptsOnlyInBoundsShardSlices) {
  constexpr uint64_t kSourceBytes = 32;
  const EmbeddingDeliveryPlan plan{.identity = {"plan-request", 0},
                                   .attach_id = "plan-attach",
                                   .report_endpoint = "127.0.0.1:1",
                                   .targets = {{2, 0x1000, 8, "endpoint", 8}},
                                   .remaining_budget = std::chrono::seconds(1)};
  proto::EmbeddingDeliveryPlan proto_plan;
  embedding_delivery_plan_to_proto(plan, &proto_plan);
  auto decoded = proto_to_embedding_delivery_plan(proto_plan);
  ASSERT_TRUE(decoded.has_value());
  EXPECT_EQ(decoded->targets.front().source_offset, 8u);
  EXPECT_EQ(decoded->targets.front().length, 8u);
  // Their row blocks together must stay inside the staged source.
  EXPECT_TRUE(is_valid_source_target(decoded->targets.front(), kSourceBytes));

  // A rank whose row block is empty still receives a zero-length target.
  proto_plan.mutable_targets(0)->set_source_offset(kSourceBytes);
  proto_plan.mutable_targets(0)->set_length(0);
  const auto empty = proto_to_embedding_delivery_plan(proto_plan);
  ASSERT_TRUE(empty.has_value());
  EXPECT_TRUE(is_valid_source_target(empty->targets.front(), kSourceBytes));

  // A slice that runs past the source is rejected by the sender.
  proto_plan.mutable_targets(0)->set_source_offset(8);
  proto_plan.mutable_targets(0)->set_length(kSourceBytes);
  const auto overrun = proto_to_embedding_delivery_plan(proto_plan);
  ASSERT_TRUE(overrun.has_value());
  EXPECT_FALSE(is_valid_source_target(overrun->targets.front(), kSourceBytes));

  // Prefill checks each range structure against the worker rank.
  EXPECT_TRUE(is_valid_embedding_receive_target(
      EmbeddingWriteTarget{.rank = 5,
                           .address = 0x1000,
                           .length = 8,
                           .endpoint = "endpoint",
                           .source_offset = 8},
      /*rank=*/5));
  EXPECT_TRUE(is_valid_embedding_receive_target(
      EmbeddingWriteTarget{.rank = 5,
                           .address = 0x1000,
                           .length = 0,
                           .endpoint = "endpoint",
                           .source_offset = kSourceBytes},
      /*rank=*/5));
  EXPECT_FALSE(is_valid_embedding_receive_target(
      EmbeddingWriteTarget{.rank = 4,
                           .address = 0x1000,
                           .length = 8,
                           .endpoint = "endpoint",
                           .source_offset = 8},
      /*rank=*/5));
}

}  // namespace
}  // namespace xllm
