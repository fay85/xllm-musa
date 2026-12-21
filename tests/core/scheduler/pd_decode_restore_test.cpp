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

#include <absl/time/time.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/distributed_runtime/engine.h"
#include "core/framework/batch/batch.h"
#include "core/framework/block/block_manager_pool.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/request/request.h"
#include "core/framework/request/request_state.h"
#include "core/framework/tokenizer/tokenizer.h"
#include "core/scheduler/async_response_processor.h"
#include "core/scheduler/disagg_pd_scheduler.h"
#include "core/scheduler/scheduler_test_adapter.h"

namespace xllm {
namespace {

class FakeTokenizer final : public Tokenizer {
 public:
  bool encode(const std::string_view& /*text*/,
              std::vector<int32_t>* /*ids*/,
              bool /*add_special_tokens*/) const override {
    NOT_IMPLEMENTED();
  }

  std::string decode(const Slice<int32_t>& /*ids*/,
                     bool /*skip_special_tokens*/) const override {
    return "";
  }

  std::optional<int32_t> token_to_id(
      const std::string_view& /*token*/) const override {
    NOT_IMPLEMENTED();
  }

  std::string id_to_token(int32_t /*id*/) const override { NOT_IMPLEMENTED(); }

  size_t vocab_size() const override { NOT_IMPLEMENTED(); }

  std::unique_ptr<Tokenizer> clone() const override {
    return std::make_unique<FakeTokenizer>();
  }
};

// Keep real allocation and eviction; model a backend that permits Host restore.
class RestoreBlockManager final : public BlockManagerPool {
 public:
  using BlockManagerPool::BlockManagerPool;
  bool supports_host_cache_restore() const override { return true; }
  bool has_pending_async_block_release() const override {
    return pending_release_.load();
  }
  void set_pending_release(bool pending) { pending_release_.store(pending); }
  bool allocate(Sequence* sequence, size_t num_tokens) override {
    if (sequence == fail_allocate_for_) {
      return false;
    }
    return BlockManagerPool::allocate(sequence, num_tokens);
  }
  void fail_allocate_for(Sequence* sequence) { fail_allocate_for_ = sequence; }

 private:
  std::atomic<bool> pending_release_{false};
  Sequence* fail_allocate_for_ = nullptr;
};

// Stop inside allocation so admission overlaps a scheduler operation while
// retaining real block allocation and rollback behavior.
class GatedAdmissionPool final : public BlockManagerPool {
 public:
  explicit GatedAdmissionPool(const Options& options)
      : BlockManagerPool(options),
        release_(release_promise_.get_future().share()) {}

  bool try_allocate(Sequence* sequence) override {
    if (allocation_calls_.fetch_add(1) == 0) {
      entered_.set_value();
      release_.wait();
    }
    return BlockManagerPool::try_allocate(sequence);
  }

  std::future<void> entered() { return entered_.get_future(); }
  void release() { release_promise_.set_value(); }
  int32_t allocation_calls() const { return allocation_calls_.load(); }

 private:
  std::atomic<int32_t> allocation_calls_{0};
  std::promise<void> entered_;
  std::promise<void> release_promise_;
  std::shared_future<void> release_;
};

class FakeEngine final : public Engine {
 public:
  FakeEngine(int32_t num_blocks,
             int32_t block_size,
             int32_t speculative_tokens,
             int32_t dp_size) {
    BlockManagerPool::Options options;
    options.num_blocks(static_cast<uint32_t>(num_blocks))
        .kv_block_size(block_size)
        .enable_prefix_cache(true)
        .enable_disagg_pd(true)
        .num_speculative_tokens(static_cast<uint32_t>(speculative_tokens));
    options.kv_block_size(block_size);
    options.block_pools()[BlockType::KV] = static_cast<uint32_t>(num_blocks);
    if (speculative_tokens > 0) {
      options.block_pools()[BlockType::EMBEDDING] =
          static_cast<uint32_t>(num_blocks);
    }
    block_manager_ =
        std::make_unique<RestoreBlockManager>(options.dp_size(dp_size));
    model_args_.num_speculative_tokens(speculative_tokens);
  }
  ForwardOutput step(std::vector<Batch>& /*batch*/) override {
    NOT_IMPLEMENTED();
  }
  void update_last_step_result(std::vector<Batch>& /*batch*/) override {
    NOT_IMPLEMENTED();
  }
  const Tokenizer* tokenizer() const override { return &tokenizer_; }
  RestoreBlockManager* block_manager_pool() const override {
    return block_manager_.get();
  }
  const ModelArgs& model_args() const override { return model_args_; }
  const TokenizerArgs& tokenizer_args() const override { NOT_IMPLEMENTED(); }
  std::vector<int64_t> get_active_activation_memory() const override {
    return {0};
  }
  bool init() override { return true; }
  bool pull_kv_blocks(int32_t /*src_dp_size*/,
                      int32_t /*src_dp_rank*/,
                      const std::vector<uint64_t>& /*src_cluster_ids*/,
                      const std::vector<std::string>& /*src_addrs*/,
                      int32_t /*dst_dp_rank*/,
                      const std::vector<KVTransferMapping>& /*mappings*/,
                      const std::string& rpc_attempt_id) override {
    return pull ? pull() : true;
  }
  std::function<bool()> pull;

 private:
  FakeTokenizer tokenizer_;
  std::unique_ptr<RestoreBlockManager> block_manager_;
  ModelArgs model_args_;
};

class TestDisaggPDScheduler final
    : public scheduler_test::SchedulerAdapter<DisaggPDScheduler> {
 public:
  TestDisaggPDScheduler(Engine* engine, const Options& options)
      : scheduler_test::SchedulerAdapter<DisaggPDScheduler>(
            engine,
            options,
            /*start_services=*/false) {}

  void wait_for_responses() { response_processor_->wait_completion(); }
};

DisaggPDScheduler::Options make_decode_options() {
  DisaggPDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .max_seqs_per_batch(4);
  return options;
}

std::shared_ptr<Request> make_request(
    const std::vector<int32_t>& prompt_token_ids,
    const std::string& req_id = "req") {
  RequestSamplingParam sampling_param;
  SchedulerParam scheduler_param;

  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  stopping_checker.set_max_context_len(64);
  stopping_checker.set_ignore_eos(true);

  RequestState state("prompt",
                     prompt_token_ids,
                     sampling_param,
                     scheduler_param,
                     stopping_checker,
                     prompt_token_ids.size() + 8,
                     /*n=*/1,
                     /*best_of=*/1,
                     /*logprobs=*/false,
                     /*stream=*/false,
                     /*echo=*/false,
                     /*skip_special_tokens=*/false,
                     /*enable_schedule_overlap=*/false,
                     /*output_func=*/nullptr,
                     /*outputs_func=*/nullptr);

  return std::make_shared<Request>(req_id,
                                   "x-request-id",
                                   "x-request-time",
                                   std::move(state),
                                   "service-req");
}

class DecodeAdmissionConcurrencyTest : public ::testing::Test {
 protected:
  void SetUp() override {
    BlockManagerPool::Options options;
    options.num_blocks(7).kv_block_size(2).enable_prefix_cache(false);
    pool_ = std::make_unique<GatedAdmissionPool>(options);
    admission_ = std::make_unique<DecodeAdmission>(
        pool_.get(),
        DecodeAdmission::Options{.dp_size = 1,
                                 .reserved_tokens_per_request = 4});
  }

  std::unique_ptr<GatedAdmissionPool> pool_;
  std::unique_ptr<DecodeAdmission> admission_;
};

TEST_F(DecodeAdmissionConcurrencyTest, PublishKeepsConcurrentAdmissionReserve) {
  auto request = make_request({1, 2});
  request->sequences()[0]->set_dp_rank(0);
  auto entered = pool_->entered();
  auto admit = std::async(std::launch::async,
                          [&] { return admission_->admit(request); });
  const std::future_status entered_status =
      entered.wait_for(std::chrono::seconds(5));
  EXPECT_EQ(entered_status, std::future_status::ready);
  DecodeRankLoad load{.reserved_blocks = {0}, .num_requests = {0}};
  std::promise<void> publishing;
  auto publishing_started = publishing.get_future();
  auto publish = std::async(std::launch::async, [&] {
    publishing.set_value();
    admission_->publish(load);
  });
  publishing_started.wait();
  EXPECT_EQ(publish.wait_for(std::chrono::milliseconds(50)),
            std::future_status::timeout);
  pool_->release();
  EXPECT_EQ(admit.get(), DecodeAdmissionResult::ADMITTED);
  publish.get();

  // A stale scheduler snapshot must retain the concurrent pending reserve.
  auto too_large = make_request({11, 12, 13, 14, 15, 16});
  too_large->sequences()[0]->set_dp_rank(0);
  EXPECT_EQ(admission_->admit(too_large), DecodeAdmissionResult::RETRY_LATER);
  too_large->sequences()[0]->reset();
  EXPECT_EQ(pool_->num_used_blocks()[0], 1u);

  // Scheduler ownership replaces the pending reserve instead of adding it.
  load.reserved_blocks[0] = 1;
  load.num_requests[0] = 1;
  load.requests.insert(request.get());
  admission_->publish(load);
  auto fits = make_request({21, 22, 23, 24});
  fits->sequences()[0]->set_dp_rank(0);
  EXPECT_EQ(admission_->admit(fits), DecodeAdmissionResult::ADMITTED);
  fits->sequences()[0]->reset();
  request->sequences()[0]->reset();
}

TEST_F(DecodeAdmissionConcurrencyTest,
       PauseWaitsForAllocationAndBlocksArrivals) {
  auto request = make_request({1, 2});
  request->sequences()[0]->set_dp_rank(0);
  auto entered = pool_->entered();
  auto admit = std::async(std::launch::async,
                          [&] { return admission_->admit(request); });
  const std::future_status entered_status =
      entered.wait_for(std::chrono::seconds(5));
  EXPECT_EQ(entered_status, std::future_status::ready);
  std::promise<void> pausing;
  auto pausing_started = pausing.get_future();
  auto pause = std::async(std::launch::async, [&] {
    pausing.set_value();
    admission_->pause();
  });
  pausing_started.wait();
  EXPECT_EQ(pause.wait_for(std::chrono::milliseconds(50)),
            std::future_status::timeout);
  pool_->release();
  EXPECT_EQ(admit.get(), DecodeAdmissionResult::ADMITTED);
  pause.get();

  auto probe = make_request({11, 12});
  probe->sequences()[0]->set_dp_rank(0);
  EXPECT_EQ(admission_->admit(probe), DecodeAdmissionResult::RETRY_LATER);
  EXPECT_EQ(pool_->allocation_calls(), 1);
  EXPECT_EQ(pool_->num_used_blocks()[0], 1u);
  probe->sequences()[0]->reset();
  request->sequences()[0]->reset();
  admission_->reopen();
  EXPECT_EQ(admission_->admit(probe), DecodeAdmissionResult::ADMITTED);
  probe->sequences()[0]->reset();
}

TEST(DecodeAdmissionBalanceTest, BalancesByRequestCountOverFreeBlocks) {
  BlockManagerPool::Options options;
  options.num_blocks(16).kv_block_size(2).enable_prefix_cache(false);
  options.dp_size(4);
  BlockManagerPool pool(options);
  DecodeAdmission admission(
      &pool,
      DecodeAdmission::Options{.dp_size = 4, .reserved_tokens_per_request = 2});

  // Rank 0 holds 1 long request (10 tokens -> 5 blocks).
  // Ranks 1..3 hold 2 short requests each (2 tokens -> 1 block each, 2 blocks total).
  // Ranks 1..3 therefore have MORE free blocks than rank 0, yet rank 0 has
  // fewer active requests and must receive the next admitted request.
  auto long_req = make_request({1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  long_req->sequences()[0]->set_dp_rank(0);
  ASSERT_EQ(admission.admit(long_req), DecodeAdmissionResult::ADMITTED);

  std::vector<std::shared_ptr<Request>> short_reqs;
  for (int32_t rank = 1; rank < 4; ++rank) {
    for (int k = 0; k < 2; ++k) {
      auto req = make_request({100 + rank * 10 + k, 200 + rank * 10 + k});
      req->sequences()[0]->set_dp_rank(rank);
      ASSERT_EQ(admission.admit(req), DecodeAdmissionResult::ADMITTED);
      short_reqs.push_back(std::move(req));
    }
  }
  ASSERT_GT(pool.num_used_blocks()[0], pool.num_used_blocks()[1]);

  auto incoming = make_request({501, 502});
  ASSERT_EQ(admission.admit(incoming), DecodeAdmissionResult::ADMITTED);
  EXPECT_EQ(incoming->sequences()[0]->dp_rank(), 0);

  incoming->sequences()[0]->reset();
  long_req->sequences()[0]->reset();
  for (auto& req : short_reqs) {
    req->sequences()[0]->reset();
  }
}

TEST(DecodeAdmissionBalanceTest, TieBreaksEqualRequestCountByActiveTokens) {
  BlockManagerPool::Options options;
  options.num_blocks(20).kv_block_size(4).enable_prefix_cache(false);
  options.dp_size(3);
  BlockManagerPool pool(options);
  DecodeAdmission admission(
      &pool,
      DecodeAdmission::Options{.dp_size = 3, .reserved_tokens_per_request = 4});

  // Publish equal request counts (1 each) with different active token lengths:
  // rank 0 = 64 tokens, rank 1 = 8 tokens, rank 2 = 32 tokens.
  DecodeRankLoad load{.reserved_blocks = {1, 1, 1},
                      .num_requests = {1, 1, 1},
                      .active_tokens = {64, 8, 32}};
  admission.publish(load);

  auto incoming = make_request({1, 2, 3, 4});
  ASSERT_EQ(admission.admit(incoming), DecodeAdmissionResult::ADMITTED);
  EXPECT_EQ(incoming->sequences()[0]->dp_rank(), 1);
  incoming->sequences()[0]->reset();
}

TEST(DecodeAdmissionBalanceTest, FallsBackWhenLeastLoadedRankLacksHeadroom) {
  BlockManagerPool::Options options;
  options.num_blocks(7).kv_block_size(2).enable_prefix_cache(false);
  options.dp_size(2);
  BlockManagerPool pool(options);
  DecodeAdmission admission(
      &pool,
      DecodeAdmission::Options{.dp_size = 2, .reserved_tokens_per_request = 2});

  // Rank 0 holds 1 large request consuming 5 of 6 usable blocks (1 free block
  // left, which equals its own 1-block reserve -> 0 headroom for new requests).
  // Rank 1 holds 2 small requests consuming 2 of 6 usable blocks (4 free
  // blocks left, 2 reserved -> 2 blocks of headroom).
  auto huge = make_request({1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  huge->sequences()[0]->set_dp_rank(0);
  ASSERT_EQ(admission.admit(huge), DecodeAdmissionResult::ADMITTED);

  auto r1_a = make_request({11, 12});
  r1_a->sequences()[0]->set_dp_rank(1);
  ASSERT_EQ(admission.admit(r1_a), DecodeAdmissionResult::ADMITTED);
  auto r1_b = make_request({13, 14});
  r1_b->sequences()[0]->set_dp_rank(1);
  ASSERT_EQ(admission.admit(r1_b), DecodeAdmissionResult::ADMITTED);

  // Incoming 2-token request (1 prompt block + 1 reserve block) cannot fit on
  // rank 0 despite rank 0 having fewer requests; admission must cleanly fall
  // back to rank 1 without leaking blocks on rank 0.
  auto fit = make_request({31, 32});
  ASSERT_EQ(admission.admit(fit), DecodeAdmissionResult::ADMITTED);
  EXPECT_EQ(fit->sequences()[0]->dp_rank(), 1);
  EXPECT_EQ(pool.num_used_blocks()[0], 5u);

  fit->sequences()[0]->reset();
  huge->sequences()[0]->reset();
  r1_a->sequences()[0]->reset();
  r1_b->sequences()[0]->reset();
}

TEST(DecodeAdmissionBalanceTest, WorksWithZeroReservedTokensAndTracksRelease) {
  BlockManagerPool::Options options;
  options.num_blocks(16).kv_block_size(2).enable_prefix_cache(false);
  options.dp_size(4);
  BlockManagerPool pool(options);
  DecodeAdmission admission(
      &pool,
      DecodeAdmission::Options{.dp_size = 4, .reserved_tokens_per_request = 0});

  std::vector<std::shared_ptr<Request>> reqs;
  std::vector<int32_t> ranks;
  for (int i = 0; i < 4; ++i) {
    auto req = make_request({i * 10 + 1, i * 10 + 2});
    ASSERT_EQ(admission.admit(req), DecodeAdmissionResult::ADMITTED);
    ranks.push_back(req->sequences()[0]->dp_rank());
    reqs.push_back(std::move(req));
  }
  EXPECT_EQ(ranks, (std::vector<int32_t>{0, 1, 2, 3}));

  // Releasing rank 1's pending request frees a slot on rank 1, so the next
  // unpinned request must be routed straight to rank 1.
  reqs[1]->sequences()[0]->reset();
  admission.release(reqs[1].get());

  auto refill = make_request({991, 992});
  ASSERT_EQ(admission.admit(refill), DecodeAdmissionResult::ADMITTED);
  EXPECT_EQ(refill->sequences()[0]->dp_rank(), 1);

  refill->sequences()[0]->reset();
  for (auto& req : reqs) {
    req->sequences()[0]->reset();
  }
}

template <typename T>
class RestoreConfigGuard final {
 public:
  RestoreConfigGuard(T& value, T replacement) : value_(value), saved_(value) {
    value_ = std::move(replacement);
  }
  ~RestoreConfigGuard() { value_ = std::move(saved_); }

 private:
  T& value_;
  T saved_;
};

class PDDecodeSchedulerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    init_scheduler(/*block_size=*/2, /*speculative_tokens=*/0);
  }

  void init_scheduler(int32_t block_size,
                      int32_t speculative_tokens,
                      int32_t num_blocks = 5,
                      const std::string& strategy = "fcfs") {
    scheduler_.reset();
    engine_.reset();
    speculative_tokens_ = speculative_tokens;
    engine_ = std::make_unique<FakeEngine>(num_blocks,
                                           block_size,
                                           speculative_tokens,
                                           /*dp_size=*/2);
    auto options = make_decode_options();
    options.priority_strategy(strategy)
        .enable_chunked_prefill(true)
        .dp_size(2)
        .num_speculative_tokens(speculative_tokens)
        .max_tokens_per_batch(std::max(block_size, speculative_tokens + 1))
        .max_tokens_per_chunk_for_prefill(block_size);
    scheduler_ =
        std::make_unique<TestDisaggPDScheduler>(engine_.get(), options);
  }

  std::shared_ptr<Request> reserve(const std::string& id,
                                   int32_t rank,
                                   const std::vector<int32_t>& tokens) {
    auto request = make_request(tokens, id);
    request->state().pd_reservation_id = id + "-reservation";
    request->state().output_func = [](const RequestOutput&) { return true; };
    request->sequences()[0]->set_dp_rank(rank);
    EXPECT_EQ(scheduler_->try_admit(request), DecodeAdmissionResult::ADMITTED);
    EXPECT_TRUE(scheduler_->decode_schedule(request, "prefill"));
    return request;
  }

  bool deliver(const std::shared_ptr<Request>& request,
               const std::string& mode = "PUSH") {
    return scheduler_->decode_recv_first_generation(
        request->request_id(),
        /*token_id=*/9,
        /*has_logprob=*/false,
        /*logprob=*/0.0f,
        /*time_to_first_token_latency_seconds=*/0.0,
        /*upstream_elapsed_seconds=*/0.0,
        /*top_tokens=*/{},
        /*top_logprobs=*/{},
        /*kv_cache_transfer_mode=*/mode,
        /*src_cluster_ids=*/{},
        /*src_addrs=*/{},
        /*source_mappings=*/{},
        /*src_dp_size=*/2,
        /*src_dp_rank=*/0,
        /*prefill_text_withheld=*/false,
        speculative_tokens_ > 0 ? torch::zeros({1, 2}) : torch::Tensor());
  }

  int32_t speculative_tokens_ = 0;
  RestoreConfigGuard<std::string> algorithm_{
      SpeculativeConfig::get_instance().speculative_algorithm(),
      "MTP"};
  RestoreConfigGuard<bool> prefix_{
      KVCacheConfig::get_instance().enable_prefix_cache(),
      true};
  RestoreConfigGuard<bool> mix_{
      SchedulerConfig::get_instance().enable_mix_batch(),
      false};
  // Tiny block pools exercise the reserve only when explicitly configured.
  RestoreConfigGuard<int32_t> reserve_{
      SchedulerConfig::get_instance().decode_reserved_tokens_per_request(),
      0};
  std::unique_ptr<FakeEngine> engine_;
  std::unique_ptr<TestDisaggPDScheduler> scheduler_;
};

using Replies = std::vector<RequestOutput>;

std::shared_ptr<Replies> capture_replies(Request& request) {
  auto replies = std::make_shared<Replies>();
  request.state().output_func = [replies](const RequestOutput& reply) {
    replies->emplace_back(reply);
    return true;
  };
  return replies;
}

void expect_failed(Request& victim, const Replies& replies) {
  ASSERT_EQ(replies.size(), 1u);
  ASSERT_TRUE(replies.front().status.has_value());
  EXPECT_EQ(replies.front().status->code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_EQ(replies.front().status->reason(),
            FailureReason::TEMPORARY_OVERLOAD);
  EXPECT_EQ(replies.front().service_request_id, victim.service_request_id());
  EXPECT_FALSE(victim.preempted());
  EXPECT_FALSE(victim.sequences().front()->has_any_blocks());
}

TEST_F(PDDecodeSchedulerTest, UnifiedEvictionDoesNotRequeue) {
  SchedulerConfig::get_instance().enable_mix_batch(true);
  init_scheduler(/*block_size=*/2,
                 /*speculative_tokens=*/0,
                 /*num_blocks=*/5,
                 "multi_slo_and_prio");
  auto first = reserve("first", /*rank=*/0, {1, 2, 3, 4});
  auto victim = reserve("victim", /*rank=*/0, {5, 6, 7, 8});
  first->state().scheduler_param.tpot_slo_ms = 10000;
  victim->state().scheduler_param.tpot_slo_ms = 20000;
  auto replies = capture_replies(*victim);
  ASSERT_TRUE(deliver(first));
  ASSERT_TRUE(deliver(victim));
  ASSERT_EQ(scheduler_->prepare()[0].size(), 1u);
  first->set_cancel();
  EXPECT_TRUE(scheduler_->prepare()[0].empty());
  EXPECT_EQ(scheduler_->get_waiting_requests_num(), 0u);
  scheduler_->wait_for_responses();
  expect_failed(*victim, *replies);
}

TEST_F(PDDecodeSchedulerTest, BeamAllocationFailureTerminatesRequest) {
  auto victim = reserve("beam", /*rank=*/0, {5, 6, 7, 8});
  auto replies = capture_replies(*victim);
  victim->state().sampling_param.beam_width = 2;
  ASSERT_TRUE(deliver(victim));
  engine_->block_manager_pool()->fail_allocate_for(
      victim->sequences().front().get());
  EXPECT_TRUE(scheduler_->prepare()[0].empty());
  EXPECT_TRUE(scheduler_->prepare()[0].empty());
  EXPECT_EQ(scheduler_->get_waiting_requests_num(), 0u);
  scheduler_->wait_for_responses();
  expect_failed(*victim, *replies);
}

TEST_F(PDDecodeSchedulerTest, FailedAdmissionHandoffReleasesBlocks) {
  auto reservation = reserve("reservation", /*rank=*/1, {11, 12});
  auto duplicate = make_request({21, 22}, "reservation");
  duplicate->sequences()[0]->set_dp_rank(1);
  ASSERT_EQ(scheduler_->try_admit(duplicate), DecodeAdmissionResult::ADMITTED);
  EXPECT_FALSE(scheduler_->decode_schedule(duplicate, "prefill"));
  EXPECT_EQ(engine_->block_manager_pool()->num_used_blocks()[1], 1u);
  EXPECT_TRUE(scheduler_->release_reservation(
      reservation->request_id(), reservation->state().pd_reservation_id));
}

TEST_F(PDDecodeSchedulerTest, DecodeReserveGatesAdmission) {
  for (int32_t reserved_tokens : {0, 8}) {
    RestoreConfigGuard<int32_t> reserve_guard(
        SchedulerConfig::get_instance().decode_reserved_tokens_per_request(),
        reserved_tokens);
    init_scheduler(/*block_size=*/2, /*speculative_tokens=*/0);
    auto first = reserve("first", /*rank=*/0, {1, 2, 3, 4});
    ASSERT_TRUE(deliver(first));
    ASSERT_EQ(scheduler_->prepare()[0].size(), 1u);
    const auto used = engine_->block_manager_pool()->num_used_blocks();

    // Rank 0 has 1 free block. With the reserve, `first` keeps 2 blocks to
    // finish its 3 remaining tokens, so a 1-block arrival must retry later.
    auto probe = make_request({21, 22}, "probe");
    probe->sequences()[0]->set_dp_rank(0);
    const DecodeAdmissionResult admission = scheduler_->try_admit(probe);
    EXPECT_EQ(admission,
              reserved_tokens == 0 ? DecodeAdmissionResult::ADMITTED
                                   : DecodeAdmissionResult::RETRY_LATER)
        << "reserved_tokens=" << reserved_tokens;
    if (admission == DecodeAdmissionResult::ADMITTED) {
      probe->sequences()[0]->reset();
    }
    EXPECT_EQ(engine_->block_manager_pool()->num_used_blocks(), used);
    first->set_cancel();
    scheduler_->prepare();
  }
}

TEST_F(PDDecodeSchedulerTest, ReservationsCountTowardDecodeReserve) {
  RestoreConfigGuard<int32_t> reserve_guard(
      SchedulerConfig::get_instance().decode_reserved_tokens_per_request(), 8);
  init_scheduler(/*block_size=*/2, /*speculative_tokens=*/0);
  // Registered but not yet delivered: holds 1 block and, as the first request
  // on its rank, keeps 1 more for its next decode step.
  auto accepted = reserve("accepted", /*rank=*/1, {11, 12});
  scheduler_->prepare();
  auto probe = make_request({21, 22}, "probe");
  probe->sequences()[0]->set_dp_rank(1);
  EXPECT_EQ(scheduler_->try_admit(probe), DecodeAdmissionResult::RETRY_LATER);
  EXPECT_EQ(engine_->block_manager_pool()->num_used_blocks()[1], 1u);
  EXPECT_TRUE(scheduler_->release_reservation(
      accepted->request_id(), accepted->state().pd_reservation_id));
}

TEST_F(PDDecodeSchedulerTest, AdmittedRequestKeepsReserveUntilScheduled) {
  RestoreConfigGuard<int32_t> reserve_guard(
      SchedulerConfig::get_instance().decode_reserved_tokens_per_request(), 8);
  init_scheduler(/*block_size=*/2, /*speculative_tokens=*/0);
  // Admitted but not yet handed to the scheduler: a publish in between must
  // not drop its reserve.
  auto admitted = make_request({11, 12}, "admitted");
  admitted->sequences()[0]->set_dp_rank(1);
  ASSERT_EQ(scheduler_->try_admit(admitted), DecodeAdmissionResult::ADMITTED);
  scheduler_->prepare();
  auto probe = make_request({21, 22}, "probe");
  probe->sequences()[0]->set_dp_rank(1);
  EXPECT_EQ(scheduler_->try_admit(probe), DecodeAdmissionResult::RETRY_LATER);

  // Once the admitted request is dropped, its reserve goes with it.
  admitted->sequences()[0]->reset();
  admitted.reset();
  scheduler_->prepare();
  EXPECT_EQ(scheduler_->try_admit(probe), DecodeAdmissionResult::ADMITTED);
  probe->sequences()[0]->reset();
}

TEST_F(PDDecodeSchedulerTest,
       ReclaimedOrExpiredPendingAdmissionRestoresReserveWithoutPublish) {
  RestoreConfigGuard<int32_t> reserve_guard(
      SchedulerConfig::get_instance().decode_reserved_tokens_per_request(), 8);
  init_scheduler(/*block_size=*/2, /*speculative_tokens=*/0);

  // 1) Explicit DecodeAdmission::release() when a waiting reservation is
  // released restores headroom immediately without waiting for publish(), even
  // while the caller still holds a shared_ptr<Request>.
  auto reserved = reserve("reserved", /*rank=*/1, {11, 12});
  auto probe = make_request({21, 22}, "probe");
  probe->sequences()[0]->set_dp_rank(1);
  EXPECT_EQ(scheduler_->try_admit(probe), DecodeAdmissionResult::RETRY_LATER);

  ASSERT_TRUE(scheduler_->release_reservation(
      reserved->request_id(), reserved->state().pd_reservation_id));
  EXPECT_EQ(scheduler_->try_admit(probe), DecodeAdmissionResult::ADMITTED);
  probe->sequences()[0]->reset();
  probe.reset();
  reserved.reset();

  // 2) An admitted request dropped before publish() is reclaimed on the next
  // tight-headroom admit().
  auto orphan = make_request({31, 32}, "orphan");
  orphan->sequences()[0]->set_dp_rank(1);
  ASSERT_EQ(scheduler_->try_admit(orphan), DecodeAdmissionResult::ADMITTED);
  auto probe2 = make_request({41, 42}, "probe-2");
  probe2->sequences()[0]->set_dp_rank(1);
  EXPECT_EQ(scheduler_->try_admit(probe2), DecodeAdmissionResult::RETRY_LATER);

  orphan->sequences()[0]->reset();
  orphan.reset();
  EXPECT_EQ(scheduler_->try_admit(probe2), DecodeAdmissionResult::ADMITTED);
  probe2->sequences()[0]->reset();
  probe2.reset();

  // 3) Batch reclamation via on_prefill_instance_down() releases reserve in one
  // batch without waiting for publish().
  auto batch_req = make_request({51, 52}, "batch-req");
  batch_req->state().pd_reservation_id = "batch-resv";
  batch_req->sequences()[0]->set_dp_rank(1);
  ASSERT_EQ(scheduler_->try_admit(batch_req), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(
      scheduler_->decode_schedule(batch_req, "prefill-batch", "inc-b", 10));
  auto probe3 = make_request({61, 62}, "probe-3");
  probe3->sequences()[0]->set_dp_rank(1);
  EXPECT_EQ(scheduler_->try_admit(probe3), DecodeAdmissionResult::RETRY_LATER);
  scheduler_->on_prefill_instance_down("prefill-batch", "inc-b", 11);
  // Note: PDDecodeSchedulerTest uses PUSH mode by default, so physical blocks
  // are leased while DecodeAdmission reserve is released immediately; once the
  // lease expires the probe fits immediately without publish().
  EXPECT_EQ(scheduler_->try_admit(probe3), DecodeAdmissionResult::ADMITTED);
  probe3->sequences()[0]->reset();
  batch_req->sequences()[0]->reset();
}

TEST_F(PDDecodeSchedulerTest, IdleRankKeepsRoomForNextMtpStep) {
  RestoreConfigGuard<int32_t> reserve_guard(
      SchedulerConfig::get_instance().decode_reserved_tokens_per_request(), 8);
  init_scheduler(/*block_size=*/2, /*speculative_tokens=*/3);
  // 8 prompt tokens fill all 4 usable blocks even on an idle rank. There is
  // no room for the sampled token and 3 speculative tokens of the first step.
  auto full = make_request(std::vector<int32_t>(8, 1), "full");
  full->sequences()[0]->set_dp_rank(0);
  EXPECT_EQ(scheduler_->try_admit(full), DecodeAdmissionResult::REJECTED);
  EXPECT_EQ(engine_->block_manager_pool()->num_used_blocks()[0], 0u);

  auto fits = make_request(std::vector<int32_t>(4, 1), "fits");
  fits->sequences()[0]->set_dp_rank(0);
  EXPECT_EQ(scheduler_->try_admit(fits), DecodeAdmissionResult::ADMITTED);
  fits->sequences()[0]->reset();
}

}  // namespace
}  // namespace xllm
