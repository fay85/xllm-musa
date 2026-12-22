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

#include <brpc/server.h>
#include <butil/endpoint.h>
#include <folly/futures/Future.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/embedding_transfer/embedding_receive_pool.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/embedding_transfer/embedding_transfer_codec.h"
#include "core/framework/observability/encoder_trace.h"
#include "core/runtime/worker_client.h"
#include "core/util/registered_slab_pool.h"
#include "tests/core/framework/embedding_transfer/transfer_test_helpers.h"

namespace xllm {
namespace {

constexpr auto kTimeout = std::chrono::seconds(3);
// Prefill's own receive window. Long enough that the happy-path assertions on
// the remaining delivery budget stay well inside it.
constexpr auto kReceiveTimeout = std::chrono::minutes(3);
constexpr char kRequest[] = "prefill-request";
constexpr char kAttach[] = "prefill-request-attach";
constexpr char kReportEndpoint[] = "127.0.0.1:19000";
// The coordinator hands one row block per rank of the selected DP group.
constexpr uint32_t kShardCount = 2;
const EmbeddingReceiveItem kItem{.mm_item_index = 7, .rows = 1};
using SourceList = std::vector<EmbeddingReceiveSource>;

EmbeddingReceiveRequest make_request(std::string endpoint,
                                     const EmbeddingReceiveItem& item = kItem) {
  return EmbeddingReceiveRequest{
      .sources = std::make_shared<const SourceList>(SourceList{
          EmbeddingReceiveSource{.endpoint = std::move(endpoint), .item = item},
      })};
}

struct PrepareCall {
  std::string attach_id;
  uint32_t quarantine_ttl_ms = 0;
  std::vector<EmbeddingReceiveItem> items;
};

struct FreeCall {
  std::string attach_id;
  bool immediate = false;
};

class ReceiveWorker final : public WorkerClient {
 public:
  explicit ReceiveWorker(uint32_t rank,
                         bool lose_prepare_reply = false,
                         uint32_t shard_count = kShardCount)
      : rank_(rank),
        lose_prepare_reply_(lose_prepare_reply),
        shard_count_(shard_count) {}

  folly::SemiFuture<EmbeddingReceivePreparation>
  prepare_embedding_receive_async(
      const std::string& attach_id,
      uint32_t quarantine_ttl_ms,
      const std::vector<EmbeddingReceiveItem>& items) override {
    prepared.set_value({attach_id, quarantine_ttl_ms, items});
    if (lose_prepare_reply_) {
      return folly::makeSemiFuture(proto_to_embedding_receive_preparation({}));
    }
    std::vector<EmbeddingWriteTarget> targets;
    targets.reserve(items.size());
    // The worker owns the row layout, so the mock only needs a well-formed
    // target for this rank: four float32 bytes per row, in shard order. The
    // mock group splits each item across the ranks it is given.
    constexpr int64_t kRowBytes = 4;
    for (const auto& item : items) {
      const auto layout = embedding_shard_layout(
          item.rows, kRowBytes, rank_ % shard_count_, shard_count_);
      targets.emplace_back(EmbeddingWriteTarget{
          .rank = rank_,
          .address = RegisteredSlabPool::kAlignment,
          .length = static_cast<uint64_t>(layout.length),
          .endpoint = "127.0.0.1:19001",
          .source_offset = static_cast<uint64_t>(layout.source_offset)});
    }
    return folly::makeSemiFuture(
        EmbeddingReceivePreparation{.targets = std::move(targets)});
  }

  folly::SemiFuture<bool> free_embedding_receive_async(
      const std::string& attach_id,
      bool immediate) override {
    std::lock_guard<std::mutex> lock(mutex_);
    frees_.emplace_back(FreeCall{attach_id, immediate});
    freed.set_value(frees_.back());
    return folly::makeSemiFuture(true);
  }

  std::promise<PrepareCall> prepared;
  std::promise<FreeCall> freed;

 private:
  const uint32_t rank_;
  const bool lose_prepare_reply_;
  const uint32_t shard_count_;
  mutable std::mutex mutex_;
  std::vector<FreeCall> frees_;
};

class AcceptServer final : public proto::EmbeddingControlService {
 public:
  bool start() {
    return server_.AddService(this, brpc::SERVER_DOESNT_OWN_SERVICE) == 0 &&
           server_.Start("127.0.0.1:0", nullptr) == 0;
  }

  std::string endpoint() const {
    return butil::endpoint2str(server_.listen_address()).c_str();
  }

  ~AcceptServer() override {
    server_.Stop(0);
    server_.Join();
  }

  void AcceptEmbeddingDelivery(
      google::protobuf::RpcController* /*controller*/,
      const proto::AcceptEmbeddingDeliveryRequest* request,
      proto::AcceptEmbeddingDeliveryResponse* response,
      google::protobuf::Closure* done) override {
    auto plan = proto_to_embedding_delivery_plan(request->plan());
    response->set_code(plan ? proto::EMBEDDING_ACCEPT_CODE_ACCEPTED
                            : proto::EMBEDDING_ACCEPT_CODE_REJECTED);
    if (!accepted_recorded_.exchange(true)) {
      accepted.set_value(std::move(plan));
    }
    done->Run();
  }

  std::promise<std::optional<EmbeddingDeliveryPlan>> accepted;

 private:
  brpc::Server server_;
  std::atomic<bool> accepted_recorded_{false};
};

TEST(EmbeddingReceiveCoordinatorTest, PreparesAcceptsReportsAndFrees) {
  AcceptServer service;
  ASSERT_TRUE(service.start());
  auto accepted = service.accepted.get_future();

  auto first = std::make_shared<ReceiveWorker>(0);
  auto second = std::make_shared<ReceiveWorker>(1);
  auto first_free = first->freed.get_future();
  auto second_free = second->freed.get_future();
  EmbeddingReceiveCoordinator coordinator(/*dp_size=*/1,
                                          /*dp_group_size=*/2,
                                          {first, second},
                                          kReportEndpoint,
                                          kReceiveTimeout,
                                          kTimeout);
  auto request = make_request(service.endpoint());
  proto::RequestObservationContext context;
  context.set_trace_level(3);
  context.mutable_correlation()->set_attempt_seq(0);
  auto trace = std::make_shared<EncoderTrace>(context, 1, true);
  request.trace = trace;
  auto state =
      coordinator.start(kRequest, kAttach, /*dp_rank=*/0, std::move(request));

  ASSERT_EQ(accepted.wait_for(kTimeout), std::future_status::ready);
  const auto plan = accepted.get();
  ASSERT_TRUE(plan);
  EXPECT_EQ(plan->identity, (EmbeddingDeliveryIdentity{kRequest, 7}));
  EXPECT_EQ(plan->attach_id, kAttach);
  EXPECT_EQ(plan->report_endpoint, kReportEndpoint);
  EXPECT_GT(plan->remaining_budget, std::chrono::minutes(2));
  ASSERT_EQ(plan->targets.size(), 2u);
  EXPECT_EQ(plan->targets[0].rank, 0u);
  EXPECT_EQ(plan->targets[1].rank, 1u);
  EXPECT_FALSE(state->can_admit());

  // Stale reports with a different attach_id are ignored.
  ASSERT_TRUE(
      coordinator.report({{plan->identity, "stale-attach", /*ok=*/false}}));
  auto report = std::make_shared<proto::EncoderDeliveryTrace>();
  report->set_attempt_seq(0);
  report->set_executor_us(750);
  report->set_write_us(200);
  report->set_payload_bytes(128);
  auto* decision = report->mutable_decision();
  decision->set_item_index(7);
  decision->set_mm_tokens(1);
  decision->set_modality("image");
  decision->set_source(proto::EncoderItemTrace::STORE);
  decision->set_action(proto::EncoderItemTrace::REUSED);
  EmbeddingItemDelivery delivered{
      plan->identity, plan->attach_id, true, report};
  ASSERT_TRUE(coordinator.report({delivered, delivered}));
  ASSERT_TRUE(test::await_transfer([&] { return state->can_admit(); }));
  EXPECT_FALSE(state->failure().has_value());
  proto::EngineTraceVisit visit;
  trace->snapshot(visit);
  const auto& cache = visit.encoder_cache();
  EXPECT_EQ(cache.delivery().ready_items(), 1);
  EXPECT_EQ(cache.delivery().observed_items(), 1);
  EXPECT_EQ(cache.delivery().delivered_bytes(), 128);
  EXPECT_EQ(cache.delivery().blocked_intervals(), 1);
  EXPECT_EQ(cache.first().store().items(), 1);
  EXPECT_EQ(cache.net_reduction().mm_tokens(), 1);
  EXPECT_DOUBLE_EQ(visit.timing().encoder().delivery_write_max_ms(), 0.2);
  EXPECT_DOUBLE_EQ(visit.timing().encoder().executor_max_ms(), 0.75);
  EXPECT_TRUE(visit.timing().encoder().has_embedding_receive_ms());

  state->request_release();
  ASSERT_EQ(first_free.wait_for(kTimeout), std::future_status::ready);
  ASSERT_EQ(second_free.wait_for(kTimeout), std::future_status::ready);
  for (const auto& call : {first_free.get(), second_free.get()}) {
    EXPECT_EQ(call.attach_id, kAttach);
    EXPECT_TRUE(call.immediate);
  }
}

TEST(EmbeddingReceiveCoordinatorTest,
     CancellationBeforeStartFencesLateReceives) {
  auto worker = std::make_shared<ReceiveWorker>(0);
  auto prepared = worker->prepared.get_future();
  EmbeddingReceiveCoordinator coordinator(
      1, 1, {worker}, kReportEndpoint, kReceiveTimeout, kTimeout);
  ASSERT_TRUE(coordinator.cancel_receive(kRequest));
  for (int attempt = 0; attempt < 2; ++attempt) {
    auto state =
        coordinator.start(kRequest, kAttach, 0, make_request("127.0.0.1:1"));
    ASSERT_TRUE(
        test::await_transfer([&] { return state->failure().has_value(); }));
    EXPECT_EQ(state->failure()->code(), StatusCode::CANCELLED);
  }
  EXPECT_EQ(prepared.wait_for(std::chrono::milliseconds(0)),
            std::future_status::timeout);
}

TEST(EmbeddingReceiveCoordinatorTest, ReceiveExpiresWhileWaitingForEncoder) {
  AcceptServer service;
  ASSERT_TRUE(service.start());
  auto accepted = service.accepted.get_future();
  auto worker = std::make_shared<ReceiveWorker>(0);
  auto freed = worker->freed.get_future();
  EmbeddingReceiveCoordinator coordinator(1,
                                          1,
                                          {worker},
                                          kReportEndpoint,
                                          std::chrono::milliseconds(500),
                                          kTimeout);
  const auto request = make_request(service.endpoint());
  auto state = coordinator.start(kRequest, kAttach, 0, request);
  ASSERT_EQ(accepted.wait_for(kTimeout), std::future_status::ready);
  ASSERT_TRUE(accepted.get());
  ASSERT_EQ(freed.wait_for(kTimeout), std::future_status::ready);
  ASSERT_TRUE(state->failure());
  EXPECT_EQ(state->failure()->code(), StatusCode::DEADLINE_EXCEEDED);
  const auto call = freed.get();
  EXPECT_EQ(call.attach_id, kAttach);
  EXPECT_FALSE(call.immediate);

  // Sub-1ms budget expires in submit_accepts() and frees immediately.
  auto short_worker = std::make_shared<ReceiveWorker>(0);
  auto short_freed = short_worker->freed.get_future();
  EmbeddingReceiveCoordinator short_coordinator(1,
                                                1,
                                                {short_worker},
                                                kReportEndpoint,
                                                std::chrono::milliseconds(1),
                                                kTimeout);
  auto short_state =
      short_coordinator.start("short-uid", "short-attach", 0, request);
  ASSERT_EQ(short_freed.wait_for(kTimeout), std::future_status::ready);
  ASSERT_TRUE(short_state->failure());
  EXPECT_EQ(short_state->failure()->code(), StatusCode::DEADLINE_EXCEEDED);
  EXPECT_TRUE(short_freed.get().immediate);
}

TEST(EmbeddingReceiveCoordinatorTest, LostPrepareReplyFreesImmediately) {
  auto worker = std::make_shared<ReceiveWorker>(0, /*lose_prepare_reply=*/true);
  auto prepared = worker->prepared.get_future();
  auto freed = worker->freed.get_future();
  EmbeddingReceiveCoordinator coordinator(/*dp_size=*/1,
                                          /*dp_group_size=*/1,
                                          {worker},
                                          kReportEndpoint,
                                          kReceiveTimeout,
                                          kTimeout);
  const auto state = coordinator.start(
      kRequest, kAttach, /*dp_rank=*/0, make_request("127.0.0.1:1"));

  ASSERT_EQ(prepared.wait_for(kTimeout), std::future_status::ready);
  const auto prepare = prepared.get();
  EXPECT_EQ(prepare.attach_id, kAttach);
  const uint32_t expected_ttl_ms = static_cast<uint32_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          kReceiveTimeout + kEmbeddingWriteQuarantineGuard)
          .count());
  EXPECT_EQ(prepare.quarantine_ttl_ms, expected_ttl_ms);
  ASSERT_EQ(prepare.items.size(), 1u);
  const auto& descriptor = prepare.items.front();
  EXPECT_EQ(descriptor.mm_item_index, kItem.mm_item_index);
  EXPECT_EQ(descriptor.mm_hash, kItem.mm_hash);
  EXPECT_EQ(descriptor.rows, kItem.rows);
  ASSERT_EQ(freed.wait_for(kTimeout), std::future_status::ready);
  const auto call = freed.get();
  EXPECT_EQ(call.attach_id, kAttach);
  EXPECT_TRUE(call.immediate);
  const auto failure = state->failure();
  ASSERT_TRUE(failure);
  EXPECT_EQ(failure->code(), StatusCode::UNAVAILABLE);
  EXPECT_FALSE(state->can_admit());
}

TEST(EmbeddingReceiveCoordinatorTest, ShardsAcrossFullDpGroupWithCpAndTp) {
  AcceptServer service;
  ASSERT_TRUE(service.start());
  auto accepted = service.accepted.get_future();

  constexpr uint32_t kDpSize = 2;
  constexpr uint32_t kDpGroupSize = 4;  // Models CP2 x TP2 per DP replica.
  constexpr uint32_t kTotalWorkers = kDpSize * kDpGroupSize;
  const EmbeddingReceiveItem kMultiRowItem{.mm_item_index = 9, .rows = 5};

  std::vector<std::shared_ptr<WorkerClient>> workers;
  std::vector<std::future<PrepareCall>> prepared_futures;
  std::vector<std::future<FreeCall>> free_futures;
  workers.reserve(kTotalWorkers);
  prepared_futures.reserve(kTotalWorkers);
  free_futures.reserve(kTotalWorkers);
  for (uint32_t rank = 0; rank < kTotalWorkers; ++rank) {
    auto worker = std::make_shared<ReceiveWorker>(
        rank, /*lose_prepare_reply=*/false, /*shard_count=*/kDpGroupSize);
    prepared_futures.emplace_back(worker->prepared.get_future());
    free_futures.emplace_back(worker->freed.get_future());
    workers.emplace_back(std::move(worker));
  }

  EmbeddingReceiveCoordinator coordinator(kDpSize,
                                          kDpGroupSize,
                                          std::move(workers),
                                          kReportEndpoint,
                                          kReceiveTimeout,
                                          kTimeout);
  auto state =
      coordinator.start(kRequest,
                        kAttach,
                        /*dp_rank=*/1,
                        make_request(service.endpoint(), kMultiRowItem));

  ASSERT_EQ(accepted.wait_for(kTimeout), std::future_status::ready);
  const auto plan = accepted.get();
  ASSERT_TRUE(plan);
  ASSERT_EQ(plan->targets.size(), kDpGroupSize);
  uint64_t next_offset = 0;
  for (uint32_t local_rank = 0; local_rank < kDpGroupSize; ++local_rank) {
    EXPECT_EQ(plan->targets[local_rank].rank, kDpGroupSize + local_rank);
    EXPECT_EQ(plan->targets[local_rank].source_offset, next_offset);
    next_offset += plan->targets[local_rank].length;
    EXPECT_EQ(
        prepared_futures[local_rank].wait_for(std::chrono::milliseconds(0)),
        std::future_status::timeout);
  }
  EXPECT_EQ(next_offset, static_cast<uint64_t>(kMultiRowItem.rows * 4));

  EXPECT_FALSE(state->can_admit());
  ASSERT_TRUE(coordinator.report({{plan->identity, plan->attach_id, true}}));
  ASSERT_TRUE(test::await_transfer([&] { return state->can_admit(); }));

  state->request_release();
  for (uint32_t rank = 0; rank < kTotalWorkers; ++rank) {
    if (rank < kDpGroupSize) {
      EXPECT_EQ(free_futures[rank].wait_for(std::chrono::milliseconds(0)),
                std::future_status::timeout);
    } else {
      ASSERT_EQ(free_futures[rank].wait_for(kTimeout),
                std::future_status::ready);
      const auto call = free_futures[rank].get();
      EXPECT_EQ(call.attach_id, kAttach);
      EXPECT_TRUE(call.immediate);
    }
  }
}

TEST(EmbeddingReceiveCoordinatorTest, RejectsMismatchedDpGroupWorkers) {
  auto first = std::make_shared<ReceiveWorker>(0);
  auto second = std::make_shared<ReceiveWorker>(1);
  EXPECT_DEATH(EmbeddingReceiveCoordinator(/*dp_size=*/1,
                                           /*dp_group_size=*/1,
                                           {first, second},
                                           kReportEndpoint,
                                           kReceiveTimeout,
                                           kTimeout),
               "exactly one worker per DP group rank");
}

}  // namespace
}  // namespace xllm
