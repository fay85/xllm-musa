/* Copyright 2025-2026 The xLLM Authors.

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

#include "core/scheduler/disagg_pd_scheduler.h"

#include <brpc/closure_guard.h>
#include <brpc/server.h>
#include <folly/ScopeGuard.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <torch/torch.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/common/metrics.h"
#include "core/common/public_error.h"
#include "core/common/rate_limiter.h"
#include "core/framework/block/hierarchy_block_manager_pool.h"
#include "core/framework/observability/request_observation_collector.h"
#include "core/hierarchy_cache/hierarchy_cache_coordinator.h"
#include "core/platform/device.h"
#include "core/scheduler/perf_model.h"
#include "core/scheduler/scheduler_test_adapter.h"
#include "distributed_runtime/engine.h"
#include "framework/batch/batch.h"
#include "framework/block/block_manager_impl.h"
#include "framework/block/block_manager_pool.h"
#include "framework/block/block_manager_test_access.h"
#include "framework/config/disagg_pd_config.h"
#include "framework/config/kv_cache_config.h"
#include "framework/config/model_config.h"
#include "framework/config/parallel_config.h"
#include "framework/config/scheduler_config.h"
#include "framework/config/service_config.h"
#include "framework/kv_cache_transfer/kv_transfer_completion.h"
#include "framework/model/model_args.h"
#include "framework/request/request.h"
#include "framework/request/request_state.h"
#include "framework/tokenizer/tokenizer.h"
#include "runtime/provider_contract.h"
#include "runtime/xservice_client.h"
#include "scheduler/async_response_processor.h"
#include "util/scope_guard.h"

namespace xllm {
namespace {

// allocate_decode reads the process-global chunk size. Scheduler Options do
// not publish it, so a test that declares a chunk must install the same value
// here and restore the previous one when it returns.
class ScopedPrefillChunkSize final {
 public:
  explicit ScopedPrefillChunkSize(int32_t chunk_size)
      : previous_(SchedulerConfig::get_instance()
                      .max_tokens_per_chunk_for_prefill()) {
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
        chunk_size;
  }

  ~ScopedPrefillChunkSize() {
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
        previous_;
  }

  ScopedPrefillChunkSize(const ScopedPrefillChunkSize&) = delete;
  ScopedPrefillChunkSize& operator=(const ScopedPrefillChunkSize&) = delete;

 private:
  int32_t previous_;
};

class FakeTokenizer final : public Tokenizer {
 public:
  bool encode(const std::string_view& /*text*/,
              std::vector<int32_t>* /*ids*/,
              bool /*add_special_tokens*/) const override {
    NOT_IMPLEMENTED();
  }

  std::string decode(const Slice<int32_t>& ids,
                     bool /*skip_special_tokens*/) const override {
    std::string text;
    for (int32_t id : ids) {
      text += std::to_string(id);
    }
    return text;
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

class FakeEngine : public Engine {
 public:
  FakeEngine(int32_t num_blocks,
             int32_t block_size,
             int32_t num_speculative_tokens = 0,
             int32_t dp_size = 1,
             int32_t embedding_blocks = 0,
             bool enable_linear_state = false) {
    BlockManagerPool::Options options;
    options.num_blocks(static_cast<uint32_t>(num_blocks))
        .kv_block_size(block_size)
        .enable_prefix_cache(true)
        .enable_disagg_pd(true)
        .num_speculative_tokens(static_cast<uint32_t>(num_speculative_tokens));
    options.kv_block_size(block_size);
    options.block_pools()[BlockType::KV] = static_cast<uint32_t>(num_blocks);
    if (num_speculative_tokens > 0) {
      const uint32_t emb_blocks = static_cast<uint32_t>(
          embedding_blocks == 0 ? num_blocks : embedding_blocks);
      options.block_pools()[BlockType::EMBEDDING] = emb_blocks;
    }
    if (enable_linear_state) {
      options.instance_is_decode(true);
      options.block_pools()[BlockType::LINEAR] =
          static_cast<uint32_t>(num_blocks);
      model_args_.model_type("qwen3_5")
          .num_speculative_tokens(num_speculative_tokens)
          .layer_types({"linear_attention"});
    }
    tokenizer_ = std::make_unique<FakeTokenizer>();
    block_manager_ = std::make_unique<block_test::TestBlockManagerPool>(
        options.dp_size(dp_size));
  }

  explicit FakeEngine(const BlockManagerPool::Options& options)
      : tokenizer_(std::make_unique<FakeTokenizer>()),
        block_manager_(
            std::make_unique<block_test::TestBlockManagerPool>(options)) {}

  void replace_block_manager(std::unique_ptr<BlockManagerPool> manager) {
    block_manager_ = std::move(manager);
  }

  std::function<ForwardOutput(std::vector<Batch>&)> forward;
  std::function<void(std::vector<Batch>&)> complete_forward;
  std::function<void()> on_link_cluster;
  std::function<void()> on_unlink_cluster;
  bool link_result = true;
  bool unlink_result = true;

  ForwardOutput step(std::vector<Batch>& batch) override {
    if (forward) {
      return forward(batch);
    }
    NOT_IMPLEMENTED();
  }

  void update_last_step_result(std::vector<Batch>& batch) override {
    if (complete_forward) {
      complete_forward(batch);
      return;
    }
    NOT_IMPLEMENTED();
  }

  const Tokenizer* tokenizer() const override { return tokenizer_.get(); }

  BlockManagerPool* block_manager_pool() const override {
    return block_manager_.get();
  }

  const ModelArgs& model_args() const override { return model_args_; }

  void set_model_args(ModelArgs model_args) {
    model_args_ = std::move(model_args);
  }

  const TokenizerArgs& tokenizer_args() const override {
    static const TokenizerArgs args;
    return args;
  }

  std::vector<int64_t> get_active_activation_memory() const override {
    return {0};
  }

  bool init() override { return true; }

  bool link_cluster(const std::vector<uint64_t>& /*cluster_ids*/,
                    const std::vector<std::string>& /*addrs*/,
                    const std::vector<uint16_t>& /*ports*/,
                    int32_t /*src_dp_size*/,
                    int32_t /*src_kv_split_size*/) override {
    if (on_link_cluster) {
      on_link_cluster();
    }
    return link_result;
  }

  bool unlink_cluster(const std::vector<uint64_t>& /*cluster_ids*/,
                      const std::vector<std::string>& /*addrs*/,
                      const std::vector<uint16_t>& /*ports*/,
                      int32_t /*src_dp_size*/,
                      int32_t /*src_kv_split_size*/) override {
    if (on_unlink_cluster) {
      on_unlink_cluster();
    }
    return unlink_result;
  }

  bool pull_kv_blocks(int32_t /*src_dp_size*/,
                      int32_t /*src_dp_rank*/,
                      const std::vector<uint64_t>& /*src_cluster_ids*/,
                      const std::vector<std::string>& /*src_addrs*/,
                      int32_t /*dst_dp_rank*/,
                      const std::vector<KVTransferMapping>& mappings,
                      const std::string& rpc_attempt_id) override {
    pulled_mappings = mappings;
    pull_rpc_attempt_id = rpc_attempt_id;
    if (pull) {
      return pull();
    }
    return true;
  }

  std::function<bool()> pull;
  std::string pull_rpc_attempt_id;
  std::vector<KVTransferMapping> pulled_mappings;

 private:
  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<BlockManagerPool> block_manager_;
  ModelArgs model_args_;
};

template <typename Scheduler>
class PrefillTestScheduler
    : public scheduler_test::SchedulerAdapter<Scheduler> {
 public:
  using Base = scheduler_test::SchedulerAdapter<Scheduler>;
  using Base::Base;

  void track_decode_reservation(const std::shared_ptr<Request>& request) {
    // Mirror the release slot taken before the allocation RPC. A local
    // request without an accepted remote reservation owns no such slot.
    auto& state = request->state();
    if (!state.decode_rpc_address.empty() && !state.pd_reservation_id.empty()) {
      if (state.pd_decode_incarnation.empty()) {
        state.pd_decode_incarnation = "decode-test";
      }
      ASSERT_EQ(this->release_ledger_.reserve(request->request_id(),
                                              state.pd_reservation_id),
                PdReleaseLedger::Admission::RESERVED);
    }
  }

  void admit_prefill(std::shared_ptr<Request> request,
                     proto::DisaggPDService_Stub* stub = nullptr) {
    // Seed an accepted request and its D channel, bypassing discovery and
    // remote KV reservation. The test uses step() for scheduling and output.
    track_decode_reservation(request);
    {
      std::lock_guard<std::mutex> lock(this->req_to_channel_map_mutex_);
      // Fixture owns the fake stub for the lifetime of the scheduler.
      this->req_to_channel_map_[request->request_id()] =
          std::shared_ptr<proto::DisaggPDService_Stub>(stub, [](auto*) {});
    }
    this->request_queue_.write(std::move(request));
  }

  void enable_batched_responses() {
    // Exercise batched delivery without initializing service discovery.
    this->response_processor_ = std::make_unique<AsyncResponseProcessor>(
        this->engine_->tokenizer(),
        this->options_.instance_role(),
        /*enable_service_routing=*/true,
        this->options_.disable_log_stats(),
        [cancel_queue =
             this->cancel_request_queue_](std::shared_ptr<Request> request) {
          cancel_queue->submit(std::move(request));
        });
  }

  void queue_stream_response(std::shared_ptr<Request> request) {
    this->response_processor_->process_stream_request(std::move(request));
  }

  std::future<void> prefill_completion() {
    // One FIFO worker makes this marker wait for handoff and its cleanup.
    std::promise<void> done;
    auto completed = done.get_future();
    this->prefill_threadpool_.schedule(
        [done = std::move(done)]() mutable { done.set_value(); });
    return completed;
  }

  void wait_prefill_completion() {
    // Async response continuations must enqueue their handoffs before we add
    // the handoff marker. Callers have already released their response gates.
    this->response_processor_->wait_completion();
    auto completed = prefill_completion();
    ASSERT_EQ(completed.wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
  }
};

class TestDisaggPDScheduler final
    : public PrefillTestScheduler<DisaggPDScheduler> {
 public:
  TestDisaggPDScheduler(Engine* engine, const Options& options)
      : PrefillTestScheduler<DisaggPDScheduler>(engine,
                                                options,
                                                /*start_services=*/false) {}

  using DisaggPDScheduler::finish_dispatch_waiter;
  using DisaggPDScheduler::should_dispatch_retry;
  using DisaggPDScheduler::sweep_dispatch_retries;

  bool reject_queued_for_test(const std::shared_ptr<Request>& request) {
    return reject_queued_request(request);
  }

  std::optional<InstanceInfo> admit_kv_split_for_test(
      const std::shared_ptr<Request>& request,
      int32_t prefill_width,
      const InstanceInfo& decode) {
    instance_info_.kv_split_size = prefill_width;
    instance_info_.cp_index_write_mode = kCpIndexWriteModeReplicated;
    remote_instances_info_.emplace(decode.name, decode);
    return admit_kv_split_request(
        request, decode.name, /*release_prefill_blocks=*/false);
  }

  bool has_channel(const std::string& req_id) {
    std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
    return req_to_channel_map_.contains(req_id);
  }

  void track_channel_for_test(const std::string& req_id) {
    std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
    req_to_channel_map_[req_id] = nullptr;
  }

  bool reservations_empty() {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    return received_request_map_.empty() &&
           instance_to_received_requests_map_.empty() &&
           request_to_instance_map_.empty() &&
           waiting_reservation_meta_.empty();
  }

  bool retired_incarnations_empty() {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    return retired_prefill_incarnations_.empty();
  }

  void report_queues() { report_request_queue_metrics(); }

  using DisaggPDScheduler::update_token_latency_metrics;

  void set_decode_head(const std::shared_ptr<Request>& request) {
    if (request) {
      decode_queue_->push(request);
    } else {
      decode_queue_->pop_top();
    }
    report_queues();
  }

  void release_expired_waiting_reservations_for_test(
      absl::Time now = absl::Now()) {
    release_expired_waiting_reservations(now);
  }

  void release_expired_kv_leases_for_test(absl::Time now = absl::Now()) {
    release_expired_kv_unsafe_leases(now);
  }

  void set_prefill_registration_resolver_for_test(
      PrefillRegistrationResolver resolver) {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    prefill_registration_resolver_ = std::move(resolver);
  }

  void enqueue_dispatch(std::shared_ptr<Request> request) {
    enqueue_ready_request(std::move(request));
  }

  // Drive the ordinary dispatch cancellation boundary without a Decode RPC.
  bool sweep_offline_dispatch_for_test() {
    if (!prefill_dispatch_cancel_pending_.exchange(false)) {
      return false;
    }
    sweep_offline_dispatch_waiters(true);
    return true;
  }

  void expire_offline_tail() {
    std::lock_guard<std::mutex> lock(offline_dispatch_waiters_mutex_);
    offline_waiter_deadline_ =
        RequestTiming::Clock::now() - std::chrono::milliseconds(1);
    offline_dispatch_waiters_.back()->state().pd_decode_admission_deadline =
        offline_waiter_deadline_;
  }

  using DisaggPDScheduler::pop_offline_dispatch_waiter;
  using DisaggPDScheduler::sweep_offline_dispatch_waiters;

  size_t dispatch_waiting() const {
    return dispatch_waiting_requests_.load(std::memory_order_relaxed);
  }

  // Reproduce an offline waiter already moved to the shared ready queue.
  void enqueue_ready_for_test(const std::shared_ptr<Request>& request) {
    dispatch_waiting_requests_.fetch_add(1, std::memory_order_relaxed);
    prefill_request_queue_.enqueue(request);
  }

  void stop_dispatch() { prefill_request_queue_.enqueue(nullptr); }

  void start_dispatch_for_shutdown_test() {
    dispatch_thread_ =
        std::make_unique<std::thread>([this] { dispatch_requests(); });
  }
  void wait_notifications() {
    std::promise<void> done;
    auto future = done.get_future();
    reservation_release_threadpool_.schedule(
        [done = std::move(done)]() mutable { done.set_value(); });
    ASSERT_EQ(future.wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
    future.get();
  }

  void wait_responses() { response_processor_->wait_completion(); }
  std::shared_ptr<CancelRequestQueue> cancel_queue_for_test() {
    return cancel_request_queue_;
  }

  void cache_prefill_blocks_for_test(Request* request) {
    cache_prefill_blocks(request);
  }

  using DisaggPDScheduler::create_rpc_channel;
  using DisaggPDScheduler::do_permanent_rejection;
  using DisaggPDScheduler::submit_reserved_prefill;

  bool pop_decode_request_for_test(std::shared_ptr<Request>* request) {
    return request_queue_.read(*request);
  }

  static int64_t amortized_token_latency_for_test(int64_t latency,
                                                  size_t num_tokens) {
    return amortized_token_latency(latency, num_tokens);
  }
};

class FirstGenerationOrderService final : public proto::DisaggPDService {
 public:
  std::future<void> received() { return received_.get_future(); }
  std::function<void(const proto::DisaggGenerationsRequests&)> on_handoff_;

  void FirstGeneration(google::protobuf::RpcController* /*controller*/,
                       const proto::DisaggGenerationsRequests* request,
                       proto::Status* response,
                       google::protobuf::Closure* done) override {
    receive_handoff(request, response, done);
  }

 private:
  void receive_handoff(const proto::DisaggGenerationsRequests* request,
                       proto::Status* response,
                       google::protobuf::Closure* done) {
    brpc::ClosureGuard done_guard(done);
    if (received_count_.fetch_add(1, std::memory_order_relaxed) == 0) {
      received_.set_value();
    }
    if (on_handoff_) {
      on_handoff_(*request);
    }
    response->set_ok(true);
  }

  std::atomic<int32_t> received_count_{0};
  std::promise<void> received_;
};

class DelayedReservationService final : public proto::DisaggPDService {
 public:
  explicit DelayedReservationService(DisaggPDScheduler* scheduler)
      : scheduler_(scheduler) {
    pending_releases_.reserve(3);
  }

  std::future<void> release_started() { return release_started_.get_future(); }

  std::function<void()> before_first_generation_ack;

  void ReleaseReservation(google::protobuf::RpcController* /*controller*/,
                          const proto::ReleaseReservationRequest* request,
                          proto::ReleaseReservationResponse* response,
                          google::protobuf::Closure* done) override {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!delay_releases_) {
      lock.unlock();
      complete_release(request, response, done);
      return;
    }
    // Keep the server-side RPC alive without blocking a brpc worker.
    pending_releases_.emplace_back([this, request, response, done] {
      complete_release(request, response, done);
    });
    if (pending_releases_.size() == 1) {
      release_started_.set_value();
    }
  }

  void FirstGeneration(google::protobuf::RpcController* /*controller*/,
                       const proto::DisaggGenerationsRequests* request,
                       proto::Status* response,
                       google::protobuf::Closure* done) override {
    brpc::ClosureGuard done_guard(done);
    CHECK_EQ(request->multi_gens_size(), 1);
    const auto& gen = request->multi_gens(0);
    CHECK_EQ(gen.tokens_size(), 1);
    CHECK_EQ(gen.kv_cache_transfer_mode(), "PUSH");
    const auto& token = gen.tokens(0);
    response->set_ok(scheduler_->decode_recv_first_generation(
        gen.req_id(),
        token.token_id(),
        token.has_logprob(),
        token.logprob(),
        token.time_to_first_token_latency_seconds(),
        gen.upstream_elapsed_seconds(),
        /*top_tokens=*/{},
        /*top_logprobs=*/{},
        gen.kv_cache_transfer_mode(),
        /*src_cluster_ids=*/{},
        /*src_addrs=*/{},
        /*source_mappings=*/{},
        gen.dp_size(),
        gen.dp_rank(),
        token.prefill_text_withheld()));
    if (before_first_generation_ack) {
      before_first_generation_ack();
    }
  }

  void resume_releases() {
    std::vector<std::function<void()>> pending;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      delay_releases_ = false;
      pending.swap(pending_releases_);
    }
    for (auto& release : pending) {
      release();
    }
  }

 private:
  void complete_release(const proto::ReleaseReservationRequest* request,
                        proto::ReleaseReservationResponse* response,
                        google::protobuf::Closure* done) {
    brpc::ClosureGuard done_guard(done);
    bool unsafe_leased = false;
    const bool released =
        scheduler_->release_reservation(request->req_id(),
                                        request->reservation_id(),
                                        request->unsafe(),
                                        &unsafe_leased);
    response->set_unsafe_leased(unsafe_leased);
    response->set_result(released
                             ? proto::ReleaseReservationResponse::RELEASED
                             : proto::ReleaseReservationResponse::NOT_WAITING);
  }

  DisaggPDScheduler* scheduler_;
  std::mutex mutex_;
  bool delay_releases_ = true;
  std::promise<void> release_started_;
  std::vector<std::function<void()>> pending_releases_;
};

class ReservationService final : public proto::DisaggPDService {
 public:
  explicit ReservationService(DisaggPDScheduler* scheduler)
      : scheduler_(scheduler) {}

  enum class Failure { NONE, LOST_ACK, TRANSPORT, UNSUPPORTED };
  Failure failure = Failure::NONE;
  std::atomic<int32_t> calls{0};
  std::atomic<int32_t> released{0};
  std::atomic<int32_t> unsafe_calls{0};
  std::atomic<int32_t> unsafe_leased_calls{0};
  std::atomic<int32_t> proof_acks{0};

  void ReleaseReservation(google::protobuf::RpcController* controller,
                          const proto::ReleaseReservationRequest* request,
                          proto::ReleaseReservationResponse* response,
                          google::protobuf::Closure* done) override {
    // A lease proof ACK retires the receipt without releasing blocks again.
    EXPECT_EQ(request->decode_incarnation(), "decode-test");
    if (request->acknowledge_lease_proof()) {
      EXPECT_TRUE(request->unsafe());
      scheduler_->acknowledge_lease_proof(request->req_id(),
                                          request->reservation_id());
      ++proof_acks;
      response->set_result(
          proto::ReleaseReservationResponse::LEASE_PROOF_ACKNOWLEDGED);
      if (done != nullptr) {
        done->Run();
      }
      return;
    }
    const int32_t attempt = ++calls;
    if (failure == Failure::UNSUPPORTED) {
      proto::DisaggPDService::ReleaseReservation(
          controller, request, response, done);
      return;
    }
    if (failure == Failure::TRANSPORT) {
      controller->SetFailed("injected transport error");
    } else {
      if (request->unsafe()) {
        ++unsafe_calls;
      }
      bool unsafe_leased = false;
      bool retired = false;
      const bool freed =
          scheduler_->release_reservation(request->req_id(),
                                          request->reservation_id(),
                                          request->unsafe(),
                                          &unsafe_leased,
                                          &retired,
                                          /*retain_proof=*/request->unsafe());
      released += freed ? 1 : 0;
      if (unsafe_leased) {
        ++unsafe_leased_calls;
      }
      response->set_unsafe_leased(unsafe_leased);
      // A lost confirmation must not turn a retired reservation into an
      // ambiguous NOT_WAITING reply on the second RPC.
      using Reply = proto::ReleaseReservationResponse;
      response->set_result(freed     ? Reply::RELEASED
                           : retired ? Reply::ALREADY_RETIRED
                                     : Reply::NOT_WAITING);
      if (failure == Failure::LOST_ACK && attempt == 1) {
        controller->SetFailed("injected lost release confirmation");
      }
    }
    if (done != nullptr) {
      done->Run();
    }
  }

 private:
  DisaggPDScheduler* scheduler_;
};

DisaggPDScheduler::Options make_options() {
  DisaggPDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::PREFILL)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  return options;
}

TEST(DisaggPDSchedulerDeathTest, DestructorWakesDispatchWithoutRpcServer) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        alarm(5);
        {
          FakeEngine engine(/*num_blocks=*/4, /*block_size=*/16);
          auto options = make_options();
          TestDisaggPDScheduler scheduler(&engine, options);
          scheduler.start_dispatch_for_shutdown_test();
        }
        _exit(0);
      },
      ::testing::ExitedWithCode(0),
      ".*");
}

DisaggPDScheduler::Options make_mtp_decode_options(int32_t dp_size = 1) {
  DisaggPDScheduler::Options options = make_options();
  options.instance_role(InstanceRole::DECODE)
      .num_speculative_tokens(1)
      .dp_size(dp_size);
  return options;
}

DisaggPDScheduler::Options make_decode_options() {
  DisaggPDScheduler::Options options = make_options();
  options.instance_role(InstanceRole::DECODE);
  return options;
}

std::shared_ptr<Request> make_request(
    const std::vector<int32_t>& prompt_token_ids,
    const std::string& req_id = "req",
    size_t num_sequences = 1,
    const std::string& x_request_id = "x-request-id",
    const std::string& x_request_time = "x-request-time",
    std::shared_ptr<RequestObservationCollector> observation = nullptr,
    RateLimiter* rate_limiter = nullptr) {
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
                     /*n=*/num_sequences,
                     /*best_of=*/num_sequences,
                     /*stream=*/false,
                     /*echo=*/false,
                     /*logprobs=*/false,
                     /*skip_special_tokens=*/false,
                     /*include_usage=*/false,
                     /*mm_data=*/nullptr,
                     /*service_request_id=*/nullptr);

  return std::make_shared<Request>(req_id,
                                   x_request_id,
                                   x_request_time,
                                   std::move(state),
                                   "service-req",
                                   /*source_xservice_addr=*/"service-source",
                                   rate_limiter,
                                   std::move(observation));
}

TEST(DisaggPDSchedulerTest, ShutdownWaitsForAdmittedRequestBeforeWithdrawal) {
  using namespace std::chrono_literals;
  for (const auto role : {InstanceRole::PREFILL, InstanceRole::DECODE}) {
    RateLimiter limiter;
    FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
    auto options = make_options();
    options.instance_role(role).rate_limiter(&limiter);
    TestDisaggPDScheduler scheduler(&engine, options);
    auto request = make_request({1, 2}, "active");
    ASSERT_TRUE(request->try_acquire_concurrency_slot(limiter));
    auto shutdown = std::async(std::launch::async,
                               [&] { scheduler.withdraw_and_drain_links(); });
    const auto deadline = std::chrono::steady_clock::now() + 1s;
    while (scheduler.prepare_prefill_reservation("late", "", 0) &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(1ms);
    }
    EXPECT_FALSE(scheduler.prepare_prefill_reservation("late", "", 0));
    EXPECT_EQ(shutdown.wait_for(0ms), std::future_status::timeout);
    request.reset();
    EXPECT_EQ(shutdown.wait_for(1s), std::future_status::ready);
    shutdown.get();

    // An idle sleeping owner has no slots to drain. Do not wake it on exit.
    ASSERT_TRUE(limiter.try_set_sleeping());
    TestDisaggPDScheduler sleeping(&engine, options);
    sleeping.withdraw_and_drain_links();
    EXPECT_TRUE(limiter.is_sleeping());
  }
}

TEST(DisaggPDSchedulerTest, ExpiredAdmissionSkipsChannelDiscovery) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestDisaggPDScheduler scheduler(&engine, make_options());
  // The uncached peer must not reach discovery after the deadline.
  EXPECT_EQ(scheduler.create_rpc_channel(
                "uncached-decode",
                RequestTiming::Clock::now() - std::chrono::milliseconds(1)),
            nullptr);
}

TEST(DisaggPDSchedulerTest, ExpiredDecodeAdmissionReleasesPrefillSlot) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  RateLimiter rate_limiter;
  auto options = make_options();
  TestDisaggPDScheduler scheduler(&engine, options);
  ASSERT_FALSE(rate_limiter.is_limited());
  auto request = make_request({1, 2},
                              "expired-decode-admission",
                              /*num_sequences=*/1,
                              "x-request-id",
                              "x-request-time",
                              /*observation=*/nullptr,
                              &rate_limiter);
  request->state().decode_address = "decode";
  auto failed = std::make_shared<std::promise<Status>>();
  auto failure = failed->get_future();
  request->state().output_func = [failed](const RequestOutput& output) {
    failed->set_value(output.status.value());
    return true;
  };
  scheduler.enqueue_dispatch(request);
  // No dispatch thread yet. Expire the real queued request without sleeping.
  request->state().pd_decode_admission_deadline =
      RequestTiming::Clock::now() - std::chrono::milliseconds(1);
  request.reset();
  ASSERT_EQ(rate_limiter.get_num_concurrent_requests(), 1);

  auto dispatch =
      std::async(std::launch::async, [&] { scheduler.dispatch_requests(); });
  ScopeGuard stop_dispatch([&] {
    scheduler.stop_dispatch();
    dispatch.get();
  });
  ASSERT_EQ(failure.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  EXPECT_EQ(failure.get().reason(), FailureReason::TEMPORARY_OVERLOAD);
  scheduler.stop_dispatch();
  dispatch.get();
  stop_dispatch.dismiss();
  scheduler.wait_responses();
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 0);
  EXPECT_FALSE(scheduler.has_channel("expired-decode-admission"));
}

void finish_prefill(Sequence* sequence) {
  CHECK(sequence != nullptr);
  sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
  sequence->kv_state().set_kv_written_tokens_num(sequence->num_prompt_tokens());
  sequence->append_token(Token(999));
}

class TerminalLogSink final : public google::LogSink {
 public:
  TerminalLogSink() { google::AddLogSink(this); }
  ~TerminalLogSink() override { google::RemoveLogSink(this); }

  void send(google::LogSeverity severity,
            const char* /*full_filename*/,
            const char* /*base_filename*/,
            int /*line*/,
            const google::LogMessageTime& /*logmsgtime*/,
            const char* message,
            size_t message_len) override {
    if (severity != google::GLOG_INFO) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    messages_.append(message, message_len);
    messages_.push_back('\n');
  }

  std::string messages() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return messages_;
  }

 private:
  mutable std::mutex mutex_;
  std::string messages_;
};

size_t first_cache_size(const BlockManagerPool& block_manager) {
  const std::vector<size_t> cache_sizes =
      block_manager.num_blocks_in_prefix_cache();
  CHECK(!cache_sizes.empty());
  return cache_sizes[0];
}

void release_prefix_cache(BlockManagerPool* block_manager) {
  CHECK(block_manager != nullptr);
  const size_t num_data_blocks = block_manager->num_blocks() - 1;
  std::vector<int32_t> token_ids;
  token_ids.reserve(num_data_blocks * block_manager->block_size());
  for (size_t i = 0; i < num_data_blocks * block_manager->block_size(); ++i) {
    token_ids.push_back(static_cast<int32_t>(1000 + i));
  }

  std::shared_ptr<Request> request = make_request(token_ids);
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(block_manager->allocate(sequence));
  block_manager->deallocate(sequence);
  EXPECT_EQ(first_cache_size(*block_manager), 0u);
}

bool recv_first_generation(
    DisaggPDScheduler* scheduler,
    const torch::Tensor& mtp_embedding,
    int32_t num_cached_tokens = 0,
    double time_to_first_token_latency_seconds = 0.1,
    double upstream_elapsed_seconds = 0.0,
    const std::string& transfer_mode = "PUSH",
    const std::string& rpc_attempt_id = {},
    const proto::RequestObservationContext* context = nullptr) {
  return scheduler->decode_recv_first_generation(
      "req",
      /*token_id=*/42,
      /*has_logprob=*/false,
      /*logprob=*/0.0f,
      time_to_first_token_latency_seconds,
      upstream_elapsed_seconds,
      /*top_tokens=*/{},
      /*top_logprobs=*/{},
      transfer_mode,
      /*src_cluster_ids=*/{},
      /*src_addrs=*/{},
      /*source_mappings=*/{},
      /*src_dp_size=*/1,
      /*src_dp_rank=*/0,
      /*prefill_text_withheld=*/false,
      mtp_embedding,
      num_cached_tokens,
      /*phase_timing=*/nullptr,
      /*mrope_position_delta=*/std::nullopt,
      /*confirmed_upstream_output_tokens=*/std::nullopt,
      /*prefill_engine_trace=*/nullptr,
      rpc_attempt_id,
      context);
}

void expect_queue_sample(
    const std::string& label,
    std::initializer_list<std::pair<std::string, double>> queues,
    double waiting_count) {
  for (const auto& [queue, count] : queues) {
    auto* gauge =
        MULTI_GAUGE_scheduler_queue_requests.get_stats({queue, label});
    ASSERT_NE(gauge, nullptr);
    EXPECT_DOUBLE_EQ(gauge->get_value(), count) << queue;
  }
  auto* waiting = MULTI_GAUGE_scheduler_waiting_requests.get_stats({label});
  ASSERT_NE(waiting, nullptr);
  EXPECT_DOUBLE_EQ(waiting->get_value(), waiting_count);
}

void set_metrics_model(FakeEngine& engine) {
  ModelArgs model;
  model.n_layers(1)
      .vocab_size(128)
      .hidden_size(64)
      .intermediate_size(128)
      .n_heads(4)
      .n_kv_heads(4);
  engine.set_model_args(std::move(model));
}

template <typename Scheduler, typename Receive>
void check_kv_prepare_metrics(
    Scheduler& scheduler,
    FakeEngine& engine,
    const std::string& label,
    bool succeeds,
    Receive receive,
    const std::function<void(Sequence*)>& inspect_queued = {}) {
  scheduler.report_queues();
  expect_queue_sample(label, {{"pd_reservation", 1}, {"pd_kv_prepare", 0}}, 1);
  engine.pull = [&] {
    scheduler.report_queues();
    expect_queue_sample(
        label,
        {{"pd_reservation", 0}, {"pd_kv_prepare", 1}, {"ingress", 0}},
        0);
    return succeeds;
  };
  ScopeGuard clear_pull([&] { engine.pull = nullptr; });
  EXPECT_EQ(receive(), succeeds);
  scheduler.report_queues();
  expect_queue_sample(label,
                      {{"pd_reservation", 0},
                       {"pd_kv_prepare", 0},
                       {"ingress", succeeds ? 1.0 : 0.0}},
                      succeeds ? 1.0 : 0.0);
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks()[0],
            succeeds ? 1u : 0u);
  std::shared_ptr<Request> queued;
  EXPECT_EQ(scheduler.pop_decode_request_for_test(&queued), succeeds);
  if (queued != nullptr) {
    if (inspect_queued) {
      inspect_queued(queued->sequences()[0].get());
    }
    engine.block_manager_pool()->deallocate(queued.get());
  }
  scheduler.report_queues();
  expect_queue_sample(label, {{"ingress", 0}}, 0);
}

}  // namespace

class KVPrepareMetricsTest : public ::testing::TestWithParam<bool> {};

TEST_P(KVPrepareMetricsTest, FirstGenerationTracksPullUntilCompletion) {
  FakeEngine engine(8, 2);
  auto options = make_decode_options();
  options.server_idx(421);
  TestDisaggPDScheduler scheduler(&engine, options);
  auto request = make_request({1, 2});
  request->sequences().front()->kv_state().set_kv_cache_tokens_num(
      request->sequences().front()->num_prompt_tokens());
  ASSERT_TRUE(
      engine.block_manager_pool()->allocate(request->sequences()[0].get()));
  ASSERT_TRUE(scheduler.decode_schedule(request, "prefill"));
  check_kv_prepare_metrics(scheduler, engine, "421", GetParam(), [&] {
    return recv_first_generation(
        &scheduler, torch::Tensor(), 0, 0.0, 0.0, "PULL");
  });
}

INSTANTIATE_TEST_SUITE_P(PullResults, KVPrepareMetricsTest, ::testing::Bool());

class DispatchRemovalMetricsTest : public ::testing::TestWithParam<bool> {};

TEST_P(DispatchRemovalMetricsTest, ReadyQueueExpiresBehindOnlineWithMetrics) {
  FakeEngine engine(8, 2);
  TestDisaggPDScheduler scheduler(&engine, make_options());
  auto* latency =
      MULTI_HISTOGRAM_xllm_pd_handoff_latency_microseconds.get_stats(
          {"prefill_dispatch_queue"});
  auto* failed = MULTI_COUNTER_xllm_pd_handoff_attempts_total.get_stats(
      {"prefill_allocation", "failed", "decode_admission_timeout"});
  ASSERT_NE(latency, nullptr);
  ASSERT_NE(failed, nullptr);
  const auto samples = latency->count();
  const auto failures = failed->get_value();
  pd_dispatch::PendingQueue pending;
  auto online = make_request({1, 2}, "online");
  online->state().pd_decode_admission_deadline =
      RequestTiming::TimePoint::max();
  pending.push(online);
  auto offline = make_request({3, 4}, "offline");
  offline->state().scheduler_param.offline = true;
  std::atomic<int> outputs{0};
  offline->state().output_func = [&](const RequestOutput& output) {
    EXPECT_EQ(output.status.value().code(), StatusCode::RESOURCE_EXHAUSTED);
    ++outputs;
    return true;
  };
  scheduler.enqueue_dispatch(offline);
  const auto deadline =
      RequestTiming::Clock::now() + std::chrono::milliseconds(20);
  offline->state().pd_decode_admission_deadline = deadline;
  pending.push(scheduler.pop_offline_dispatch_waiter());
  ASSERT_EQ(pending.top(), online);
  ASSERT_LT(RequestTiming::Clock::now(), deadline);
  std::this_thread::sleep_until(deadline);
  pending.sweep(false, [&](const auto& waiter) {
    if (waiter == online) return false;
    scheduler.finish_dispatch_waiter(
        waiter, GetParam() ? std::optional<int64_t>(1000) : std::nullopt);
    return true;
  });
  scheduler.wait_responses();
  EXPECT_EQ(outputs.load(), 1);
  EXPECT_EQ(scheduler.dispatch_waiting(), 0u);
  EXPECT_EQ(latency->count(), samples + 1);
  EXPECT_EQ(failed->get_value(), failures + 1);
  ASSERT_EQ(pending.top(), online);
  pending.pop();
  EXPECT_TRUE(pending.empty());
}

TEST_P(DispatchRemovalMetricsTest, ReadyOfflineTimeoutPrecedesMissingPeer) {
  FakeEngine engine(8, 2);
  TestDisaggPDScheduler scheduler(&engine, make_options());
  auto request = make_request({1, 2}, "expired-ready");
  request->state().scheduler_param.offline = true;
  request->state().pd_decode_admission_deadline = RequestTiming::Clock::now();
  auto failed = std::make_shared<std::promise<Status>>();
  auto failure = failed->get_future();
  request->state().output_func = [failed](const RequestOutput& output) {
    failed->set_value(output.status.value());
    return true;
  };
  if (GetParam()) {
    request->set_cancel();
  }
  scheduler.enqueue_ready_for_test(request);
  scheduler.stop_dispatch();
  scheduler.dispatch_requests();
  scheduler.wait_responses();
  ASSERT_EQ(failure.wait_for(std::chrono::seconds(3)),
            std::future_status::ready);
  EXPECT_EQ(
      failure.get().code(),
      GetParam() ? StatusCode::CANCELLED : StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_EQ(scheduler.dispatch_waiting(), 0u);
  EXPECT_FALSE(scheduler.has_channel(request->request_id()));
}

TEST_P(DispatchRemovalMetricsTest, OfflineExpiryDoesNotRequireAnIdleTurn) {
  FakeEngine engine(8, 2);
  TestDisaggPDScheduler scheduler(&engine, make_options());
  auto head = make_request({1, 2}, "head");
  auto tail = make_request({3, 4}, "tail");
  std::atomic<int> completions{0};
  for (auto request : {head, tail}) {
    request->state().scheduler_param.offline = true;
    request->state().output_func = [&](const RequestOutput& output) {
      EXPECT_EQ(
          output.status.value().code(),
          GetParam() ? StatusCode::CANCELLED : StatusCode::RESOURCE_EXHAUSTED);
      ++completions;
      return true;
    };
    scheduler.enqueue_dispatch(request);
  }
  scheduler.expire_offline_tail();
  if (GetParam()) {
    tail->set_cancel();
  }
  scheduler.sweep_offline_dispatch_waiters(false);
  scheduler.sweep_offline_dispatch_waiters(true);
  scheduler.wait_responses();
  EXPECT_EQ(completions.load(), 1);
  EXPECT_EQ(scheduler.dispatch_waiting(), 1u);
  EXPECT_EQ(scheduler.pop_offline_dispatch_waiter(), head);
  EXPECT_FALSE(scheduler.pop_offline_dispatch_waiter());
}

TEST_P(DispatchRemovalMetricsTest, ExpiredRetryBehindLiveHeadReturnsOneSlot) {
  FakeEngine engine(8, 2);
  TestDisaggPDScheduler scheduler(&engine, make_options());
  auto live = make_request({1, 2}, "live");
  live->state().output_func = [](const RequestOutput& output) {
    EXPECT_EQ(output.status.value().code(), StatusCode::CANCELLED);
    return true;
  };
  auto expired = make_request({3, 4}, "expired");
  auto failed = std::make_shared<std::promise<Status>>();
  auto failure = failed->get_future();
  expired->state().output_func = [failed](const RequestOutput& output) {
    failed->set_value(output.status.value());
    return true;
  };
  for (auto request : {live, expired}) {
    request->state().scheduler_param.offline = true;
    scheduler.enqueue_dispatch(request);
  }
  std::deque<std::shared_ptr<Request>> retries{
      scheduler.pop_offline_dispatch_waiter(),
      scheduler.pop_offline_dispatch_waiter()};
  auto earliest = RequestTiming::Clock::now() - std::chrono::milliseconds(1);
  expired->state().pd_decode_admission_deadline = earliest;
  if (GetParam()) {
    expired->set_cancel();
  }
  scheduler.sweep_dispatch_retries(retries, earliest, GetParam());
  scheduler.sweep_dispatch_retries(retries, earliest, false);
  ASSERT_EQ(retries.size(), 1u);
  EXPECT_EQ(retries.front(), live);
  EXPECT_EQ(earliest, live->state().pd_decode_admission_deadline);
  EXPECT_EQ(scheduler.dispatch_waiting(), 1u);
  ASSERT_EQ(failure.wait_for(std::chrono::seconds(3)),
            std::future_status::ready);
  EXPECT_EQ(
      failure.get().code(),
      GetParam() ? StatusCode::CANCELLED : StatusCode::RESOURCE_EXHAUSTED);
  live->set_cancel();
  scheduler.sweep_dispatch_retries(retries, earliest, true);
  scheduler.wait_responses();
  EXPECT_EQ(scheduler.dispatch_waiting(), 0u);
}

TEST_P(DispatchRemovalMetricsTest, RefusalYieldsToReadyPeersBeforeDeadline) {
  auto retry = make_request({1, 2}, "busy");
  auto ready = make_request({3, 4}, "ready");
  retry->state().scheduler_param.offline = GetParam();
  ready->state().scheduler_param.offline = GetParam();
  const auto queued = RequestTiming::Clock::now();
  retry->state().pd_dispatch_queued_at = queued;
  const auto due = queued + std::chrono::milliseconds(1);
  const auto select = TestDisaggPDScheduler::should_dispatch_retry;
  EXPECT_FALSE(select(nullptr, *retry, false, queued));
  EXPECT_TRUE(select(nullptr, *retry, true, due));
  EXPECT_TRUE(select(ready.get(), *retry, false, due));
  EXPECT_FALSE(select(ready.get(), *retry, true, due));
  ready->state().scheduler_param.offline = !GetParam();
  EXPECT_EQ(select(ready.get(), *retry, true, due), !GetParam());
  EXPECT_EQ(select(ready.get(), *retry, false, due), !GetParam());
}

TEST_P(DispatchRemovalMetricsTest, CancelledOrInvalidDispatchFallsBackToIdle) {
  FakeEngine engine(8, 2);
  auto options = make_options();
  options.server_idx(424);
  TestDisaggPDScheduler scheduler(&engine, options);
  auto request = make_request({1, 2});
  auto failed = std::make_shared<std::promise<Status>>();
  auto failure = failed->get_future();
  request->state().output_func = [failed](const RequestOutput& output) {
    failed->set_value(output.status.value());
    return true;
  };
  if (GetParam()) {
    ASSERT_TRUE(
        engine.block_manager_pool()->allocate(request->sequences()[0].get()));
    request->set_cancel();
  }
  scheduler.enqueue_dispatch(request);
  scheduler.report_queues();
  expect_queue_sample("424", {{"pd_dispatch", 1}}, 1);
  auto result =
      std::async(std::launch::async, [&] { scheduler.dispatch_requests(); });
  ScopeGuard stop_dispatch([&] {
    scheduler.stop_dispatch();
    result.get();
  });
  ASSERT_EQ(failure.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  EXPECT_EQ(failure.get().code(),
            GetParam() ? StatusCode::CANCELLED : StatusCode::INVALID_ARGUMENT);
  scheduler.stop_dispatch();
  result.get();
  stop_dispatch.dismiss();
  scheduler.report_queues();
  expect_queue_sample(
      "424", {{"pd_dispatch", 0}, {"pd_dispatch_active", 0}}, 0);
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks()[0], 0u);
}

INSTANTIATE_TEST_SUITE_P(TerminalStates,
                         DispatchRemovalMetricsTest,
                         ::testing::Bool());

TEST(DisaggPDSchedulerTest, RelinkedDecodeRetainsOldEpochRejection) {
  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/2);
  auto options = make_options();
  options.disable_log_stats(true);
  TestDisaggPDScheduler scheduler(&engine, options);
  auto old_request = make_request({11, 12}, "old-reservation");
  old_request->state().decode_address = "decode-1";
  old_request->state().pd_reservation_id = "old-reservation";
  old_request->state().output_func = [](const RequestOutput&) { return true; };
  scheduler.admit_prefill(old_request);

  ASSERT_TRUE(scheduler.unlink_instance("decode-1",
                                        /*cluster_ids=*/{1},
                                        /*addrs=*/{"127.0.0.1"},
                                        /*ports=*/{9000},
                                        /*dp_size=*/1,
                                        /*src_kv_split_size=*/1));
  ASSERT_TRUE(scheduler.link_instance("decode-1",
                                      /*cluster_ids=*/{1},
                                      /*addrs=*/{"127.0.0.1"},
                                      /*ports=*/{9000},
                                      /*dp_size=*/1,
                                      /*src_kv_split_size=*/1));

  auto new_request = make_request({21, 22}, "new-reservation");
  new_request->state().decode_address = "decode-1";
  new_request->state().pd_reservation_id = "new-reservation";
  new_request->state().decode_link_epoch = 1;
  scheduler.admit_prefill(new_request);
  const auto batches = scheduler.prepare();
  scheduler.wait_responses();

  EXPECT_TRUE(old_request->has_terminal_outcome());
  EXPECT_FALSE(new_request->has_terminal_outcome());
  EXPECT_EQ(scheduler.running_requests().size(), 1u);
  EXPECT_TRUE(std::any_of(batches.begin(),
                          batches.end(),
                          [](const Batch& batch) { return !batch.empty(); }));
}

proto::InstanceClusterInfo single_rank_link(const std::string& name) {
  proto::InstanceClusterInfo link;
  link.set_instance_name(name);
  link.set_dp_size(1);
  link.add_cluster_ids(1);
  link.add_addrs("127.0.0.1");
  link.add_ports(9000);
  return link;
}

TEST(DisaggPDSchedulerTest, LinkRpcCoalescesAndAllowsOtherPeers) {
  FakeEngine engine(16, 2);
  std::atomic<int> calls{0};
  std::promise<void> entered;
  std::promise<void> release;
  auto released = release.get_future().share();
  engine.on_link_cluster = [&] {
    if (++calls == 1) {
      entered.set_value();
      released.wait_for(std::chrono::seconds(10));
    }
  };
  FakeEngine second_engine(16, 2);
  std::atomic<int> second_calls{0};
  second_engine.on_link_cluster = [&] { ++second_calls; };
  TestDisaggPDScheduler second_decode(&second_engine, make_options());
  TestDisaggPDScheduler scheduler(&engine, make_options());
  auto release_on_exit = folly::makeGuard([&] { release.set_value(); });
  auto req = single_rank_link("peer");
  req.set_incarnation_id("one");
  auto send = [&](TestDisaggPDScheduler& target) {
    auto done = std::make_shared<std::promise<bool>>();
    auto result = done->get_future();
    target.link_instance_async(req, [done](bool ok) { done->set_value(ok); });
    return result;
  };
  auto submit = [&] { return send(scheduler); };
  const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  auto first = submit();
  ASSERT_EQ(entered.get_future().wait_until(limit), std::future_status::ready);
  auto duplicate = submit();
  std::vector<std::future<bool>> waiters;
  for (int i = 2; i < 64; ++i) {
    waiters.push_back(submit());
  }
  auto overflow = submit();
  EXPECT_EQ(overflow.wait_for(std::chrono::seconds(0)),
            std::future_status::ready);
  EXPECT_FALSE(overflow.get());
  EXPECT_EQ(first.wait_for(std::chrono::seconds(0)),
            std::future_status::timeout);
  EXPECT_EQ(duplicate.wait_for(std::chrono::seconds(0)),
            std::future_status::timeout);
  // Six Routers can retry the same Prefill on a different Decode while the
  // first Decode still waits for its rank group. Each Decode negotiates once.
  std::vector<std::future<bool>> other_decode;
  for (int router = 0; router < 6; ++router) {
    other_decode.push_back(send(second_decode));
  }
  for (auto& reply : other_decode) {
    ASSERT_EQ(reply.wait_until(limit), std::future_status::ready);
    EXPECT_TRUE(reply.get());
  }
  EXPECT_EQ(second_calls.load(), 1);
  EXPECT_EQ(calls.load(), 1);
  req.set_instance_name("other");
  auto other = submit();
  ASSERT_EQ(other.wait_until(limit), std::future_status::ready);
  release_on_exit.dismiss();
  release.set_value();
  EXPECT_TRUE(other.get());
  EXPECT_TRUE(first.get());
  EXPECT_TRUE(duplicate.get());
  for (auto& waiter : waiters) {
    EXPECT_TRUE(waiter.get());
  }
  req.set_instance_name("peer");
  EXPECT_TRUE(submit().get());
  EXPECT_EQ(calls.load(), 2);
  req.set_ports(0, 9001);
  EXPECT_TRUE(submit().get());
  req.set_incarnation_id("two");
  EXPECT_TRUE(submit().get());
  EXPECT_EQ(calls.load(), 4);
  ASSERT_TRUE(scheduler.unlink_instance(
      "peer", {1}, {"127.0.0.1"}, {9001}, 1, 1, "two", 0));
  EXPECT_TRUE(submit().get());
  EXPECT_EQ(calls.load(), 5);
}

TEST(DisaggPDSchedulerTest, LinkFailureIsRetryableAndRetiredPeerCannotRelink) {
  FakeEngine engine(16, 2);
  auto options = make_options();
  options.instance_role(InstanceRole::DECODE);
  TestDisaggPDScheduler scheduler(&engine, options);
  int calls = 0;
  engine.on_link_cluster = [&] { ++calls; };
  engine.link_result = false;
  EXPECT_FALSE(scheduler.link_instance(
      "p", {1}, {"127.0.0.1"}, {9000}, 1, 1, "old", 10));
  engine.link_result = true;
  EXPECT_TRUE(scheduler.link_instance(
      "p", {1}, {"127.0.0.1"}, {9000}, 1, 1, "old", 10));
  EXPECT_TRUE(scheduler.link_instance(
      "p", {1}, {"127.0.0.1"}, {9000}, 1, 1, "new", 20));
  EXPECT_FALSE(scheduler.link_instance(
      "p", {1}, {"127.0.0.1"}, {9000}, 1, 1, "old", 10));
  EXPECT_EQ(calls, 3);
}

TEST(DisaggPDSchedulerTest, StalePrefillLinkDoesNotEnterPhysicalHandshake) {
  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/2);
  auto options = make_options();
  options.instance_role(InstanceRole::DECODE);
  options.disable_log_stats(true);
  TestDisaggPDScheduler scheduler(&engine, options);
  int physical_links = 0;
  engine.on_link_cluster = [&] { ++physical_links; };

  auto link = [&](const std::string& incarnation, int64_t revision) {
    return scheduler.link_instance("prefill",
                                   /*cluster_ids=*/{1},
                                   /*addrs=*/{"127.0.0.1"},
                                   /*ports=*/{9000},
                                   /*dp_size=*/1,
                                   /*src_kv_split_size=*/1,
                                   incarnation,
                                   revision);
  };

  ASSERT_TRUE(link("new-prefill", 11));
  EXPECT_FALSE(link("old-prefill", 10));
  EXPECT_FALSE(link("new-prefill", 10));
  EXPECT_EQ(physical_links, 1);
}

TEST(DisaggPDSchedulerTest, NewRevisionReusesEstablishedRankGroup) {
  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/2);
  auto options = make_options();
  options.instance_role(InstanceRole::DECODE);
  options.disable_log_stats(true);
  TestDisaggPDScheduler scheduler(&engine, options);
  int32_t links = 0;
  engine.on_link_cluster = [&] { ++links; };

  auto link = [&](int64_t revision) {
    return scheduler.link_instance("prefill",
                                   /*cluster_ids=*/{1},
                                   /*addrs=*/{"127.0.0.1"},
                                   /*ports=*/{9000},
                                   /*dp_size=*/1,
                                   /*src_kv_split_size=*/1,
                                   "same-session",
                                   revision);
  };
  ASSERT_TRUE(link(11));
  engine.link_result = false;
  EXPECT_TRUE(link(12));
  EXPECT_EQ(links, 1);
}

TEST(DisaggPDSchedulerTest, StalePrefillUnlinkKeepsCurrentLink) {
  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/2);
  auto options = make_options();
  options.instance_role(InstanceRole::DECODE);
  options.disable_log_stats(true);
  TestDisaggPDScheduler scheduler(&engine, options);
  int32_t unlinks = 0;
  engine.on_unlink_cluster = [&] { ++unlinks; };

  auto unlink = [&](const std::string& incarnation, int64_t revision) {
    return scheduler.unlink_instance("prefill",
                                     /*cluster_ids=*/{1},
                                     /*addrs=*/{"127.0.0.1"},
                                     /*ports=*/{9000},
                                     /*dp_size=*/1,
                                     /*src_kv_split_size=*/1,
                                     incarnation,
                                     revision);
  };
  ASSERT_TRUE(scheduler.link_instance("prefill",
                                      /*cluster_ids=*/{1},
                                      /*addrs=*/{"127.0.0.1"},
                                      /*ports=*/{9000},
                                      /*dp_size=*/1,
                                      /*src_kv_split_size=*/1,
                                      "current",
                                      /*prefill_registration_revision=*/11));
  EXPECT_TRUE(unlink("previous", 10));
  EXPECT_TRUE(unlink("current", 10));
  EXPECT_TRUE(unlink("", 0));
  EXPECT_TRUE(unlink("current", 0));
  EXPECT_TRUE(scheduler.unlink_instance(
      "prefill", {1}, {"other-address"}, {9000}, 1, 1, "current", 11));
  EXPECT_EQ(unlinks, 0);
  EXPECT_TRUE(unlink("current", 11));
  EXPECT_EQ(unlinks, 1);
}

TEST(DisaggPDSchedulerTest, StaleDecodeUnlinksPreserveQueuedReplacement) {
  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/2);
  auto options = make_options();
  options.disable_log_stats(true);
  TestDisaggPDScheduler scheduler(&engine, options);
  std::atomic<int> unlinks{0};
  engine.on_unlink_cluster = [&] { ++unlinks; };
  ASSERT_TRUE(
      scheduler.link_instance("decode-1", {1}, {"127.0.0.1"}, {9000}, 1, 1));
  ASSERT_TRUE(
      scheduler.link_instance("decode-1", {1}, {"127.0.0.1"}, {9001}, 1, 1));
  ASSERT_EQ(unlinks.load(), 1);

  auto queued = make_request({21, 22}, "replacement");
  queued->state().decode_address = "decode-1";
  queued->state().pd_reservation_id = "replacement";
  queued->state().decode_link_epoch = 1;
  queued->state().output_func = [](const RequestOutput&) { return true; };
  scheduler.admit_prefill(queued);

  // Both delayed notifications describe the retired port. Neither may
  // advance the replacement's epoch or leave it unavailable.
  std::barrier start(2);
  auto unlink_old = [&] {
    start.arrive_and_wait();
    return scheduler.unlink_instance(
        "decode-1", {1}, {"127.0.0.1"}, {9000}, 1, 1);
  };
  auto other = std::async(std::launch::async, unlink_old);
  EXPECT_TRUE(unlink_old());
  EXPECT_TRUE(other.get());
  EXPECT_EQ(unlinks.load(), 1);

  const auto batches = scheduler.prepare();
  scheduler.wait_responses();
  EXPECT_FALSE(queued->has_terminal_outcome());
  EXPECT_EQ(scheduler.running_requests().size(), 1u);
  EXPECT_TRUE(std::any_of(batches.begin(),
                          batches.end(),
                          [](const Batch& batch) { return !batch.empty(); }));
  EXPECT_TRUE(
      scheduler.unlink_instance("decode-1", {1}, {"127.0.0.1"}, {9001}, 1, 1));
  EXPECT_EQ(unlinks.load(), 2);
}

TEST(DisaggPDSchedulerTest, LinkBeforePendingUnlinkKeepsDecodeDown) {
  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/2);
  auto options = make_options();
  options.disable_log_stats(true);
  TestDisaggPDScheduler scheduler(&engine, options);

  std::promise<void> link_entered;
  std::promise<void> release_link;
  engine.on_link_cluster = [&] {
    link_entered.set_value();
    release_link.get_future().wait();
  };
  auto link = std::async(std::launch::async, [&] {
    return scheduler.link_instance(
        "decode-1", {1}, {"127.0.0.1"}, {9000}, 1, 1);
  });
  link_entered.get_future().wait();
  auto unlink = std::async(std::launch::async, [&] {
    return scheduler.unlink_instance(
        "decode-1", {1}, {"127.0.0.1"}, {9000}, 1, 1);
  });

  auto reserved = [](const std::string& id) {
    auto request = make_request({1, 2}, id);
    request->state().decode_address = "decode-1";
    request->state().pd_reservation_id = id;
    request->state().decode_link_epoch = 1;
    request->state().output_func = [](const RequestOutput&) { return true; };
    return request;
  };
  auto probe = reserved("probe");
  bool saw_down = false;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!saw_down && std::chrono::steady_clock::now() < deadline) {
    saw_down = scheduler.reject_queued_for_test(probe);
    std::this_thread::yield();
  }
  release_link.set_value();
  EXPECT_TRUE(link.get());
  EXPECT_TRUE(unlink.get());
  EXPECT_TRUE(saw_down);
  EXPECT_TRUE(scheduler.reject_queued_for_test(reserved("after-link")));
  scheduler.wait_responses();
}

TEST(RequestTerminalOutcomeTest, FirstTerminalEventWins) {
  auto failed = make_request({1, 2}, "failed");
  failed->log_prefill_statistic(/*total_latency=*/0.01);
  EXPECT_EQ(failed->claim_terminal_outcome(std::nullopt),
            RequestTerminalOutcome::NONE);
  EXPECT_EQ(failed->claim_terminal_outcome(
                Status(StatusCode::UNAVAILABLE, "handoff failed")),
            RequestTerminalOutcome::FAILURE);
  EXPECT_EQ(failed->claim_terminal_outcome(Status(StatusCode::OK)),
            RequestTerminalOutcome::NONE);

  auto cancelled = make_request({1, 2}, "cancelled");
  cancelled->set_cancel();
  EXPECT_EQ(cancelled->claim_terminal_outcome(Status(StatusCode::OK)),
            RequestTerminalOutcome::CANCELLED);
  EXPECT_EQ(cancelled->claim_terminal_outcome(
                Status(StatusCode::UNAVAILABLE, "late error")),
            RequestTerminalOutcome::NONE);

  auto status_cancelled = make_request({1, 2}, "status-cancelled");
  EXPECT_EQ(
      status_cancelled->claim_terminal_outcome(Status(StatusCode::CANCELLED)),
      RequestTerminalOutcome::CANCELLED);

  auto multi = make_request({1, 2}, "multi", /*num_sequences=*/2);
  ASSERT_TRUE(multi->expand_sequences(/*share_prefix=*/false));
  ASSERT_EQ(multi->sequences().size(), 2u);
  finish_prefill(multi->sequences()[0].get());
  for (int32_t i = 1; i < 4; ++i) {
    multi->sequences()[0]->append_token(Token(100 + i));
  }
  EXPECT_EQ(multi->claim_terminal_outcome(Status(StatusCode::OK)),
            RequestTerminalOutcome::NONE);
  finish_prefill(multi->sequences()[1].get());
  for (int32_t i = 1; i < 4; ++i) {
    multi->sequences()[1]->append_token(Token(100 + i));
  }
  EXPECT_EQ(multi->claim_terminal_outcome(Status(StatusCode::OK)),
            RequestTerminalOutcome::SUCCESS);
  EXPECT_EQ(multi->claim_terminal_outcome(Status(StatusCode::CANCELLED)),
            RequestTerminalOutcome::NONE);
}

TEST(AsyncResponseProcessorTest,
     BatchedDuplicatePreservesValidRequestIdentity) {
  FakeTokenizer tokenizer;
  AsyncResponseProcessor processor(&tokenizer,
                                   std::nullopt,
                                   /*enable_service_routing=*/true,
                                   /*disable_log_stats=*/true,
                                   [](std::shared_ptr<Request>) {});
  auto duplicate = make_request({1, 2}, "already-claimed");
  auto valid = make_request({1, 2}, "still-valid");
  duplicate->set_cancel();
  valid->set_cancel();
  ASSERT_EQ(duplicate->claim_terminal_outcome(Status(StatusCode::OK)),
            RequestTerminalOutcome::CANCELLED);

  std::atomic<int32_t> callbacks{0};
  duplicate->state().outputs_func =
      [&callbacks](const std::vector<RequestOutput>& outputs) {
        EXPECT_EQ(outputs.size(), 1u);
        if (!outputs.empty()) {
          EXPECT_EQ(outputs[0].request_id, "still-valid");
        }
        ++callbacks;
        return std::vector<bool>{true};
      };
  std::vector<std::shared_ptr<Request>> requests{duplicate, valid};
  processor.process_completed_requests(requests);
  processor.wait_completion();
  std::vector<std::shared_ptr<Request>> invalid_only{duplicate};
  processor.process_completed_requests(invalid_only);
  processor.wait_completion();
  EXPECT_EQ(callbacks.load(), 1);
}

TEST(DisaggPDSchedulerTest, PrefillTerminalTokenDoesNotHandoff) {
  for (const bool disable_log_stats : {false, true}) {
    for (const bool stream : {false, true}) {
      for (const bool eos : {false, true}) {
        TerminalLogSink sink;
        FakeEngine engine(/*num_blocks=*/16, /*block_size=*/2);
        auto options = make_options();
        options.enable_chunked_prefill(false)
            .kv_cache_transfer_mode("PUSH")
            .disable_log_stats(disable_log_stats);
        TestDisaggPDScheduler prefill(&engine, options);
        auto request = make_request({11, 12}, "prefill-terminal");
        request->state().stream = stream;
        Sequence* sequence = request->sequences()[0].get();
        if (eos) {
          request->state().stopping_checker.set_ignore_eos(false);
          request->state().stopping_checker.set_eos_token(999);
        } else {
          request->state().stopping_checker.set_max_generated_tokens(1);
        }
        std::atomic<int32_t> callbacks{0};
        request->state().output_func =
            [&callbacks](const RequestOutput& output) {
              EXPECT_TRUE(output.finished);
              EXPECT_FALSE(output.finished_on_prefill_instance);
              EXPECT_TRUE(output.status.has_value());
              EXPECT_TRUE(output.status->ok());
              EXPECT_EQ(output.outputs.size(), 1u);
              ++callbacks;
              return true;
            };
        prefill.admit_prefill(request);
        ASSERT_FALSE(prefill.prepare()[0].empty());
        EXPECT_EQ(prefill.get_dp_request_load().running()[0], 1u);
        finish_prefill(sequence);
        ASSERT_TRUE(request->finished());
        prefill.prefill_send_first_generation();
        EXPECT_EQ(prefill.get_dp_request_load().waiting()[0], 0u);
        EXPECT_EQ(prefill.get_dp_request_load().running()[0], 0u);
        prefill.wait_responses();
        EXPECT_EQ(callbacks.load(), 1);
        EXPECT_TRUE(request->has_terminal_outcome());
        EXPECT_FALSE(prefill.has_channel(request->request_id()));
        const std::string logged = sink.messages();
        const std::string record =
            "record_type: pd_prefill_stage, request_id: prefill-terminal,";
        const size_t first = logged.find(record);
        if (disable_log_stats) {
          EXPECT_EQ(first, std::string::npos) << logged;
        } else {
          ASSERT_NE(first, std::string::npos) << logged;
          EXPECT_NE(logged.find("prefill_generated_tokens: ", first),
                    std::string::npos);
          EXPECT_EQ(logged.find(record, first + 1), std::string::npos)
              << logged;
        }
      }
    }
  }
}

TEST(DisaggPDSchedulerTest, NonStreamHandoffFailureHasOneTerminalOutcome) {
  const auto previous = google::SetVLOGLevel("disagg_pd_scheduler", 1);
  ScopeGuard restore(
      [previous] { google::SetVLOGLevel("disagg_pd_scheduler", previous); });
  for (bool batch_response : {false, true}) {
    TerminalLogSink sink;
    FakeEngine engine(
        /*num_blocks=*/16, /*block_size=*/2, /*num_speculative_tokens=*/1);
    auto options = make_options();
    options.enable_chunked_prefill(false)
        .kv_cache_transfer_mode("PUSH")
        .num_speculative_tokens(1);
    TestDisaggPDScheduler prefill(&engine, options);
    if (batch_response) {
      prefill.enable_batched_responses();
    }
    auto request = make_request({11, 12}, "failed-nonstream-handoff");
    std::atomic<int32_t> callbacks{0};
    std::promise<void> terminal_delivered;
    std::future<void> terminal_delivery = terminal_delivered.get_future();
    request->state().output_func = [&callbacks, &terminal_delivered](
                                       const RequestOutput& output) {
      const int32_t index = callbacks.fetch_add(1);
      EXPECT_TRUE(output.status.has_value());
      if (index == 0) {
        EXPECT_TRUE(output.status->ok());
        EXPECT_TRUE(output.finished_on_prefill_instance);
        EXPECT_FALSE(output.finished);
      } else {
        EXPECT_EQ(index, 1);
        EXPECT_EQ(output.status->code(), StatusCode::UNKNOWN);
        EXPECT_EQ(output.status->message(), "Missing MTP bootstrap embedding");
      }
      if (!output.status->ok()) {
        terminal_delivered.set_value();
      }
      return true;
    };
    std::promise<void> phase_started;
    std::future<void> phase_start = phase_started.get_future();
    std::promise<void> release_phase;
    std::future<void> phase_release = release_phase.get_future();
    if (batch_response) {
      request->state().outputs_func =
          [&phase_started,
           &phase_release,
           callback = request->state().output_func](
              const std::vector<RequestOutput>& outputs) {
            EXPECT_EQ(outputs.size(), 1u);
            phase_started.set_value();
            phase_release.wait();
            return std::vector<bool>{callback(outputs.front())};
          };
    }
    prefill.admit_prefill(request);
    auto batches = prefill.prepare();
    ASSERT_FALSE(batches[0].empty());
    EXPECT_EQ(prefill.get_dp_request_load().running()[0], 1u);
    std::thread release_delivery;
    if (batch_response) {
      // Hold the real batch callback: a terminal response must not bypass it
      // on another worker. Release after a bounded observation, not a sleep.
      release_delivery =
          std::thread([&phase_start, &terminal_delivery, &release_phase] {
            EXPECT_EQ(phase_start.wait_for(std::chrono::seconds(5)),
                      std::future_status::ready);
            EXPECT_EQ(
                terminal_delivery.wait_for(std::chrono::milliseconds(100)),
                std::future_status::timeout);
            release_phase.set_value();
          });
    }
    finish_prefill(request->sequences()[0].get());
    prefill.prefill_send_first_generation();
    EXPECT_EQ(prefill.get_dp_request_load().waiting()[0], 0u);
    EXPECT_EQ(prefill.get_dp_request_load().running()[0], 0u);
    if (release_delivery.joinable()) {
      release_delivery.join();
    }
    ASSERT_NO_FATAL_FAILURE(prefill.wait_prefill_completion());

    EXPECT_EQ(prefill.get_dp_request_load().running()[0], 0u);
    EXPECT_EQ(callbacks.load(), 2);
    EXPECT_TRUE(request->has_terminal_outcome());
    EXPECT_FALSE(prefill.has_channel(request->request_id()));
    const std::string logged = sink.messages();
    EXPECT_NE(logged.find("event=pd_handoff phase=prefill_first_generation "
                          "result=failed"),
              std::string::npos)
        << logged;
    const std::string terminal_record = "record_type: request_terminal";
    const size_t first = logged.find(terminal_record);
    ASSERT_NE(first, std::string::npos) << logged;
    EXPECT_EQ(logged.find(terminal_record, first + 1), std::string::npos)
        << logged;
    const std::string terminal_log =
        logged.substr(first, logged.find('\n', first) - first);
    EXPECT_NE(terminal_log.find("outcome: failure"), std::string::npos);
    EXPECT_NE(terminal_log.find("request_id: failed-nonstream-handoff"),
              std::string::npos);
    const size_t prefill_record = logged.find("record_type: pd_prefill_stage");
    ASSERT_NE(prefill_record, std::string::npos);
    const std::string prefill_log = logged.substr(
        prefill_record, logged.find('\n', prefill_record) - prefill_record);
    EXPECT_EQ(prefill_log.find("record_type: pd_prefill_stage, request_id: "
                               "failed-nonstream-handoff, "
                               "x-request-id: x-request-id, sequence: 0"),
              0u);
    EXPECT_NE(prefill_log.find("sequence: 0"), std::string::npos);
    EXPECT_NE(prefill_log.find("request_id: failed-nonstream-handoff"),
              std::string::npos);
    EXPECT_NE(prefill_log.find("x-request-time: x-request-time"),
              std::string::npos);
    EXPECT_EQ(prefill_log.find("finish_reason:"), std::string::npos);
  }
}

TEST(DisaggPDSchedulerTest, CachesPrefillBlocksBeforeRelease) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestDisaggPDScheduler scheduler(&engine, make_options());
  BlockManagerPool* block_manager = engine.block_manager_pool();

  std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(block_manager->allocate(sequence));
  finish_prefill(sequence);

  scheduler.cache_prefill_blocks_for_test(request.get());
  EXPECT_EQ(first_cache_size(*block_manager), 2u);

  block_manager->deallocate(request.get());
  EXPECT_EQ(sequence->kv_state().num_blocks(BlockType::KV), 0u);
  EXPECT_EQ(first_cache_size(*block_manager), 2u);

  std::shared_ptr<Request> matched_request = make_request({1, 2, 3, 4, 5});
  Sequence* matched_sequence = matched_request->sequences()[0].get();
  block_manager->allocate_shared(matched_sequence);

  EXPECT_EQ(matched_sequence->kv_state().prefix_cached_blocks(BlockType::KV),
            2u);
  block_manager->deallocate(matched_sequence);
  release_prefix_cache(block_manager);
}

TEST(DisaggPDSchedulerTest, CacheSkipsExistingSharedBlocks) {
  FakeEngine engine(/*num_blocks=*/10, /*block_size=*/2);
  TestDisaggPDScheduler scheduler(&engine, make_options());
  BlockManagerPool* block_manager = engine.block_manager_pool();

  std::shared_ptr<Request> seed_request = make_request({1, 2, 3, 4});
  Sequence* seed_sequence = seed_request->sequences()[0].get();
  ASSERT_TRUE(block_manager->allocate(seed_sequence));
  finish_prefill(seed_sequence);
  scheduler.cache_prefill_blocks_for_test(seed_request.get());
  block_manager->deallocate(seed_request.get());
  ASSERT_EQ(first_cache_size(*block_manager), 2u);

  std::shared_ptr<Request> extended_request = make_request({1, 2, 3, 4, 5, 6});
  Sequence* extended_sequence = extended_request->sequences()[0].get();
  block_manager->allocate_shared(extended_sequence);
  ASSERT_EQ(extended_sequence->kv_state().prefix_cached_blocks(BlockType::KV),
            2u);
  ASSERT_TRUE(block_manager->allocate(extended_sequence,
                                      extended_sequence->num_prompt_tokens()));
  finish_prefill(extended_sequence);

  scheduler.cache_prefill_blocks_for_test(extended_request.get());
  EXPECT_EQ(first_cache_size(*block_manager), 3u);

  block_manager->deallocate(extended_request.get());
  EXPECT_EQ(first_cache_size(*block_manager), 3u);
  release_prefix_cache(block_manager);
}

TEST(DisaggPDSchedulerTest, MtpFirstGenerationRequiresBootstrapBeforeQueue) {
  FakeEngine engine(/*num_blocks=*/8,
                    /*block_size=*/2,
                    /*num_speculative_tokens=*/1);
  TestDisaggPDScheduler scheduler(&engine, make_mtp_decode_options());
  std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
  ASSERT_TRUE(
      engine.block_manager_pool()->allocate(request->sequences()[0].get()));
  ASSERT_TRUE(scheduler.decode_schedule(request, "prefill"));

  EXPECT_FALSE(recv_first_generation(&scheduler, torch::Tensor()));
  std::shared_ptr<Request> queued;
  EXPECT_FALSE(scheduler.pop_decode_request_for_test(&queued));
}

TEST(DisaggPDSchedulerTest, MtpFirstGenerationStoresBootstrapThenQueues) {
  FakeEngine engine(/*num_blocks=*/8,
                    /*block_size=*/2,
                    /*num_speculative_tokens=*/1);
  TestDisaggPDScheduler scheduler(&engine, make_mtp_decode_options());
  std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(engine.block_manager_pool()->allocate(sequence));
  sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
  ASSERT_GE(sequence->last_block_id(BlockType::EMBEDDING), 0);
  ASSERT_TRUE(scheduler.decode_schedule(request, "prefill"));

  torch::Tensor embedding = torch::tensor({1.0f, 2.0f});
  EXPECT_TRUE(recv_first_generation(&scheduler, embedding));

  std::shared_ptr<Request> queued;
  ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
  EXPECT_EQ(queued->request_id(), "req");
  EXPECT_EQ(queued->sequences()[0]->tokens().back(), 42);
  EXPECT_TRUE(torch::equal(
      queued->sequences()[0]->get_mtp_bootstrap_embedding(), embedding));
}

TEST(DisaggPDSchedulerTest, V41DecodePrefixHitWaitsForSwaHandoff) {
  const BlockType evicted = BlockType::KV;
  for (const auto& [mode, pull_succeeds] :
       {std::pair<std::string, bool>{"PUSH", true},
        {"PULL", true},
        {"PULL", false}}) {
    SCOPED_TRACE(static_cast<int32_t>(evicted));
    SCOPED_TRACE(mode);
    SCOPED_TRACE(pull_succeeds);
    BlockManagerPool::Options cache_options;
    cache_options.num_blocks(128)
        .kv_block_size(128)
        .enable_prefix_cache(true)
        .enable_disagg_pd(true)
        .instance_is_decode(true);
    cache_options.kv_block_size(128);
    cache_options.block_pools()[BlockType::KV] = 128;
    cache_options.swa_block_size(128)
        .sliding_window_size(512)
        .swa_blocks_per_seq(5);
    cache_options.block_pools()[BlockType::SWA] = 64;
    FakeEngine engine(cache_options);
    ModelArgs args;
    args.model_type("deepseek_v41").window_size(512);
    engine.set_model_args(args);
    BlockManagerPool* pool = engine.block_manager_pool();
    const std::vector<int32_t> tokens(1025, 7);
    auto seed = make_request(tokens, "seed");
    ASSERT_TRUE(pool->allocate(seed->sequences()[0].get(), tokens.size()));
    seed->sequences()[0]->kv_state().set_kv_cache_tokens_num(tokens.size());
    seed->sequences()[0]->kv_state().set_kv_written_tokens_num(tokens.size());
    pool->deallocate(seed.get());
    block_test::leaf_of(*pool, /*dp_rank=*/0, evicted)->reset_prefix_cache();
    auto shorter = make_request(std::vector<int32_t>(513, 7), "shorter");
    ASSERT_TRUE(pool->allocate(shorter->sequences()[0].get(), 513));
    shorter->sequences()[0]->kv_state().set_kv_cache_tokens_num(513);
    shorter->sequences()[0]->kv_state().set_kv_written_tokens_num(513);
    pool->deallocate(shorter.get());

    auto options = make_decode_options();
    TestDisaggPDScheduler scheduler(&engine, options);
    auto request = make_request(tokens);
    Sequence* sequence = request->sequences()[0].get();
    sequence->set_cache_allocation_mode(CacheAllocationMode::DECODE_RECEIVE);
    ASSERT_EQ(pool->prefix_hit_tokens(*sequence, /*rank=*/0), 512u);
    // Use Decode admission, which reserves the full prompt but does not
    // certify that P has filled these destination blocks.
    ASSERT_TRUE(pool->try_allocate(sequence));
    ASSERT_EQ(sequence->kv_state().prefix_cached_blocks(BlockType::KV), 4u);
    ASSERT_EQ(sequence->kv_state().num_cached_blocks(BlockType::SWA), 0u);
    ASSERT_EQ(sequence->kv_state().kv_cache_tokens_num(), tokens.size());
    EXPECT_EQ(sequence->kv_state().kv_written_tokens_num(), 512u);
    ASSERT_TRUE(scheduler.decode_schedule(request, "prefill"));
    std::shared_ptr<Request> queued;
    // Even a real Device-prefix hit and allocated SWA cannot execute yet.
    ASSERT_FALSE(scheduler.pop_decode_request_for_test(&queued));
    KVTransferMapping source;
    source.group_id = cache_group_id(BlockType::SWA);
    source.remote_ids = {101, 102, 103, 104, 105};
    std::promise<void> pull_started;
    auto started = pull_started.get_future();
    std::promise<void> finish_pull;
    auto finished = finish_pull.get_future();
    engine.pull = [&] {
      pull_started.set_value();
      const auto status = finished.wait_for(std::chrono::seconds(5));
      return status == std::future_status::ready && pull_succeeds;
    };
    auto receiving = std::async(std::launch::async, [&] {
      return scheduler.decode_recv_first_generation(
          "req",
          42,
          false,
          0.0f,
          0.1,
          0.0,
          {},
          {},
          mode,
          {1},
          {"remote"},
          mode == "PULL" ? std::vector{source}
                         : std::vector<KVTransferMapping>{},
          1,
          0,
          /*prefill_text_withheld=*/false,
          {},
          0,
          nullptr,
          std::nullopt,
          std::nullopt,
          nullptr,
          "pull-attempt");
    });
    std::optional<RequestTiming::TimePoint> pull_released;
    if (mode == "PULL") {
      EXPECT_EQ(started.wait_for(std::chrono::seconds(5)),
                std::future_status::ready);
      EXPECT_FALSE(scheduler.pop_decode_request_for_test(&queued));
      EXPECT_EQ(receiving.wait_for(std::chrono::milliseconds(0)),
                std::future_status::timeout);
      pull_released = RequestTiming::Clock::now();
      finish_pull.set_value();
    }
    EXPECT_EQ(receiving.get(), pull_succeeds);
    EXPECT_EQ(engine.pull_rpc_attempt_id, mode == "PULL" ? "pull-attempt" : "");
    if (pull_succeeds) {
      ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
      EXPECT_EQ(queued.get(), request.get());
      const auto& handoff = queued->state().decode_handoff;
      ASSERT_TRUE(handoff);
      ASSERT_TRUE(handoff->kv_ready_observed);
      EXPECT_LE(*handoff->kv_ready_observed, handoff->enqueue_started);
      if (pull_released) {
        EXPECT_GE(*handoff->kv_ready_observed, *pull_released);
      } else {
        EXPECT_EQ(*handoff->kv_ready_observed, handoff->received);
      }
      pool->deallocate(queued.get());
    } else {
      EXPECT_FALSE(request->state().decode_handoff);
      EXPECT_FALSE(scheduler.pop_decode_request_for_test(&queued));
      EXPECT_FALSE(sequence->has_any_blocks());
    }
  }
}

class GroupedSwaPullTest : public ::testing::TestWithParam<bool> {};

TEST_P(GroupedSwaPullTest, AlignsActiveSwaSuffix) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestDisaggPDScheduler scheduler(&engine, make_decode_options());
  std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(engine.block_manager_pool()->allocate(sequence));
  sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());

  BlockManager::Options swa_options;
  swa_options.num_blocks(8).kv_block_size(2);
  BlockManagerImpl swa_manager(swa_options);
  std::vector<Block> live_swa_blocks = swa_manager.allocate(2);
  const std::vector<uint64_t> live_swa_ids = {
      static_cast<uint64_t>(live_swa_blocks[0].id()),
      static_cast<uint64_t>(live_swa_blocks[1].id())};
  std::vector<Block> logical_swa_blocks(2);
  logical_swa_blocks.insert(logical_swa_blocks.end(),
                            std::make_move_iterator(live_swa_blocks.begin()),
                            std::make_move_iterator(live_swa_blocks.end()));
  sequence->kv_state().add_blocks(BlockType::SWA,
                                  std::move(logical_swa_blocks));
  ASSERT_TRUE(scheduler.decode_schedule(request, "prefill"));
  EXPECT_EQ(sequence->kv_state().kv_written_tokens_num(), 0u);

  KVTransferMapping source_mapping;
  source_mapping.group_id = cache_group_id(BlockType::SWA);
  source_mapping.remote_ids = {101, 102};
  if (GetParam()) {
    source_mapping.remote_ids.insert(source_mapping.remote_ids.begin(),
                                     {99, 100});
  }
  ASSERT_TRUE(scheduler.decode_recv_first_generation(
      "req",
      /*token_id=*/42,
      /*has_logprob=*/false,
      /*logprob=*/0.0f,
      /*time_to_first_token_latency_seconds=*/0.1,
      /*upstream_elapsed_seconds=*/0.0,
      /*top_tokens=*/{},
      /*top_logprobs=*/{},
      /*kv_cache_transfer_mode=*/"PULL",
      /*src_cluster_ids=*/{1},
      /*src_addrs=*/{"remote"},
      /*source_mappings=*/{source_mapping},
      /*src_dp_size=*/1,
      /*src_dp_rank=*/0,
      /*prefill_text_withheld=*/false));

  EXPECT_EQ(sequence->kv_state().kv_written_tokens_num(),
            sequence->num_prompt_tokens());
  ASSERT_EQ(engine.pulled_mappings.size(), 1U);
  EXPECT_EQ(engine.pulled_mappings[0].group_id, cache_group_id(BlockType::SWA));
  EXPECT_EQ(engine.pulled_mappings[0].local_ids, live_swa_ids);
  EXPECT_EQ(engine.pulled_mappings[0].remote_ids,
            (std::vector<uint64_t>{101, 102}));

  std::shared_ptr<Request> queued;
  ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
  engine.block_manager_pool()->deallocate(queued.get());
  queued->sequences()[0]->kv_state().erase_blocks(BlockType::SWA);
}

INSTANTIATE_TEST_SUITE_P(SourceWindow, GroupedSwaPullTest, ::testing::Bool());

TEST(DisaggPDSchedulerTest, LinearStatePullFeedsFrameworkDecodeSlot) {
#if defined(USE_MUSA)
  Device device(0);
  device.set_device();
  device.init_device_context();
#endif
  ScopedPrefillChunkSize chunk_size(/*chunk_size=*/32);
  FakeEngine engine(/*num_blocks=*/8,
                    /*block_size=*/2,
                    /*num_speculative_tokens=*/1,
                    /*dp_size=*/1,
                    /*embedding_blocks=*/8,
                    /*enable_linear_state=*/true);
  TestDisaggPDScheduler scheduler(&engine, make_mtp_decode_options());
  auto* pool = engine.block_manager_pool();
  auto seed = make_request({1, 2, 3, 4}, "seed");
  Sequence* previous = seed->sequences()[0].get();
  previous->set_cache_allocation_mode(CacheAllocationMode::DECODE_RECEIVE);
  ASSERT_TRUE(pool->try_allocate(previous));
  previous->kv_state().set_kv_written_tokens_num(previous->num_prompt_tokens());
  pool->cache(previous);
  std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  sequence->set_cache_allocation_mode(CacheAllocationMode::DECODE_RECEIVE);
  ASSERT_TRUE(pool->try_allocate(sequence));
  ASSERT_EQ(sequence->kv_state().prefix_cached_blocks(BlockType::KV), 1u);
  const auto suffix_id =
      static_cast<uint64_t>(sequence->last_block_id(BlockType::KV));
  const int32_t local_linear_state_id =
      sequence->last_block_id(BlockType::LINEAR);
  ASSERT_GE(local_linear_state_id, 0);
  EXPECT_NE(local_linear_state_id, previous->last_block_id(BlockType::LINEAR));
  pool->deallocate(seed.get());
  ASSERT_TRUE(scheduler.decode_schedule(request, "prefill"));

  KVTransferMapping kv_mapping;
  kv_mapping.group_id = cache_group_id(BlockType::KV);
  kv_mapping.remote_ids = {100, 101};
  KVTransferMapping source_mapping;
  source_mapping.group_id = cache_group_id(BlockType::LINEAR);
  // Prefill sends the one filled write. Decode admit holds that one slot.
  source_mapping.remote_ids = {102};
  torch::Tensor bootstrap_embedding = torch::tensor({1.0f, 2.0f});
  ASSERT_TRUE(scheduler.decode_recv_first_generation(
      "req",
      /*token_id=*/42,
      /*has_logprob=*/false,
      /*logprob=*/0.0f,
      /*time_to_first_token_latency_seconds=*/0.1,
      /*upstream_elapsed_seconds=*/0.0,
      /*top_tokens=*/{},
      /*top_logprobs=*/{},
      /*kv_cache_transfer_mode=*/"PULL",
      /*src_cluster_ids=*/{1},
      /*src_addrs=*/{"remote"},
      /*source_mappings=*/{source_mapping, kv_mapping},
      /*src_dp_size=*/1,
      /*src_dp_rank=*/0,
      /*prefill_text_withheld=*/false,
      bootstrap_embedding,
      /*num_cached_tokens=*/2));

  ASSERT_EQ(engine.pulled_mappings.size(), 2u);
  EXPECT_EQ(engine.pulled_mappings[1].local_ids,
            std::vector<uint64_t>{suffix_id});
  EXPECT_EQ(engine.pulled_mappings[1].remote_ids, std::vector<uint64_t>{101});
  EXPECT_EQ(engine.pulled_mappings[0].group_id,
            cache_group_id(BlockType::LINEAR));
  EXPECT_EQ(engine.pulled_mappings[0].remote_ids, (std::vector<uint64_t>{102}));
  const Slice<Block> linear_blocks =
      sequence->kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(linear_blocks.size(), 1u);
  EXPECT_EQ(linear_blocks.back().ref_count(), 1u);
  const int32_t transferred_id = linear_blocks.back().id();
  EXPECT_EQ(engine.pulled_mappings[0].local_ids,
            (std::vector<uint64_t>{static_cast<uint64_t>(transferred_id)}));

  std::vector<Batch> batches = scheduler.prepare();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches[0].size(), 1u);
  ForwardInput input = batches[0].prepare_forward_input(
      /*num_decoding_tokens=*/2,
      /*min_decoding_bach_size=*/0,
      engine.model_args());
  const Slice<Block> decode_blocks =
      sequence->kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(decode_blocks.size(), 1u);
  EXPECT_EQ(decode_blocks.back().id(), transferred_id);
  batches.clear();
  const Slice<Block> released = sequence->kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(released.size(), 1u);
  EXPECT_EQ(released.back().id(), transferred_id);
  EXPECT_EQ(released.back().ref_count(), 1u);
  EXPECT_EQ(input.input_params.embedding.linear_state_read_ids,
            std::vector<int32_t>({transferred_id}));
  EXPECT_EQ(input.input_params.embedding.linear_state_ids,
            std::vector<int32_t>({transferred_id}));
  ASSERT_EQ(input.input_params.attention.host.kv_cache_tokens_nums.size(), 1u);
  EXPECT_GT(input.input_params.attention.host.kv_cache_tokens_nums[0], 0);

  const RequestOutput usage_output =
      request->generate_output(*engine.tokenizer());
  ASSERT_TRUE(usage_output.usage.has_value());
  EXPECT_EQ(usage_output.usage->num_cached_tokens, 2);
  ASSERT_TRUE(usage_output.usage->num_decode_cached_tokens.has_value());
  EXPECT_EQ(*usage_output.usage->num_decode_cached_tokens, 2);
}

TEST(DisaggPDSchedulerTest, FirstGenerationQueuesLocalTimingBeforePublication) {
  for (const bool previously_scheduled : {false, true}) {
    FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
    TestDisaggPDScheduler scheduler(&engine, make_decode_options());
    auto request = make_request({1, 2, 3, 4});
    Sequence* sequence = request->sequences()[0].get();
    ASSERT_TRUE(engine.block_manager_pool()->allocate(sequence));
    sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
    if (previously_scheduled) {
      request->mark_first_scheduled(RequestTiming::TimePoint{});
    }
    ASSERT_TRUE(scheduler.decode_schedule(request, "prefill"));
    ASSERT_TRUE(recv_first_generation(&scheduler, torch::Tensor()));
    const auto waiting = request->state().timing->snapshot();
    EXPECT_TRUE(waiting.pd_imported);
    EXPECT_EQ(waiting.pd_decode_tokens_at_start, 1u);
    EXPECT_TRUE(request->state().timing->needs_pd_scheduling());
    // Receipt bypasses add_request(), and may have no upstream timing at all.
    EXPECT_EQ(waiting.pd_queued_time.reason, RequestTimingReason::WAITING_END);
    EXPECT_TRUE(waiting.pd_queued_time.milliseconds.has_value());
    const auto batches = scheduler.prepare();
    ASSERT_EQ(batches.front().size(), 1u);
    const auto scheduled = request->state().timing->snapshot();
    EXPECT_TRUE(scheduled.pd_queued_time.valid);
    EXPECT_FALSE(scheduled.pd_queued_time.partial);
    ASSERT_TRUE(scheduled.pd_queued_time.milliseconds.has_value());
    EXPECT_GE(*scheduled.pd_queued_time.milliseconds, 0.0);
    EXPECT_FALSE(request->state().timing->needs_pd_scheduling());
  }
}

TEST(DisaggPDSchedulerTest, FirstDecodeTokenLatencyIsNonNegative) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestDisaggPDScheduler scheduler(&engine, make_options());
  std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(engine.block_manager_pool()->allocate(sequence));
  sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
  ASSERT_TRUE(scheduler.decode_schedule(request, "prefill"));

  EXPECT_TRUE(recv_first_generation(&scheduler, torch::Tensor()));

  std::shared_ptr<Request> queued;
  ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
  // Base rebuilt in decode_recv_first_generation must not sit in the future:
  // pre-fix it was created_time + ttft (~now+100ms), yielding a negative ITL.
  int64_t first_itl = queued->sequences()[0]->tbt(absl::Now());
  EXPECT_GE(first_itl, 0);
}

TEST(DisaggPDSchedulerTest, DecodeLatencyIncludesPrefillTtft) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestDisaggPDScheduler scheduler(&engine, make_options());
  std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(engine.block_manager_pool()->allocate(sequence));
  sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
  ASSERT_TRUE(scheduler.decode_schedule(request, "prefill"));

  constexpr double kPrefillTtftSeconds = 10.0;
  EXPECT_TRUE(recv_first_generation(&scheduler,
                                    torch::Tensor(),
                                    /*num_cached_tokens=*/0,
                                    kPrefillTtftSeconds));

  std::shared_ptr<Request> queued;
  ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
  EXPECT_GE(queued->end_to_end_latency_seconds(), kPrefillTtftSeconds);
  EXPECT_LT(queued->elapsed_seconds(), kPrefillTtftSeconds);
}

TEST(DisaggPDSchedulerTest, DecodeLatencyUsesCumulativeUpstreamElapsed) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestDisaggPDScheduler scheduler(&engine, make_options());
  std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(engine.block_manager_pool()->allocate(sequence));
  sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
  ASSERT_TRUE(scheduler.decode_schedule(request, "prefill"));

  constexpr double kTtftSeconds = 2.0;
  constexpr double kUpstreamElapsedSeconds = 10.0;
  EXPECT_TRUE(recv_first_generation(&scheduler,
                                    torch::Tensor(),
                                    /*num_cached_tokens=*/0,
                                    kTtftSeconds,
                                    kUpstreamElapsedSeconds));

  std::shared_ptr<Request> queued;
  ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
  EXPECT_DOUBLE_EQ(
      queued->sequences()[0]->time_to_first_token_latency_seconds(),
      kTtftSeconds);
  EXPECT_GE(queued->end_to_end_latency_seconds(), kUpstreamElapsedSeconds);
  EXPECT_LT(queued->elapsed_seconds(), kTtftSeconds);

  queued->sequences()[0]->append_token(Token(43));
  queued->sequences()[0]->append_token(Token(44));
  queued->sequences()[0]->append_token(Token(45));
  const size_t generated_tokens =
      queued->sequences()[0]->num_generated_tokens();
  ASSERT_EQ(generated_tokens, 4U);
  const double generation_latency_seconds =
      queued->end_to_end_latency_seconds() - kTtftSeconds;
  const double average_tpot_milliseconds =
      generation_latency_seconds * 1000.0 / (generated_tokens - 1);
  EXPECT_GE(average_tpot_milliseconds,
            (kUpstreamElapsedSeconds - kTtftSeconds) * 1000.0 /
                (generated_tokens - 1));
}

TEST(DisaggPDSchedulerTest, ReportsPrefillAndDecodeCachedTokensSeparately) {
  for (const auto& [prefill_hit, decode_hit] :
       {std::pair<int32_t, int32_t>{0, 4}, {2, 4}, {2, 0}}) {
    SCOPED_TRACE(prefill_hit);
    SCOPED_TRACE(decode_hit);
    FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
    TestDisaggPDScheduler scheduler(&engine, make_decode_options());
    BlockManagerPool* pool = engine.block_manager_pool();
    if (decode_hit != 0) {
      auto seed = make_request({1, 2, 3, 4, 6}, /*req_id=*/"seed");
      Sequence* seq = seed->sequences().front().get();
      ASSERT_TRUE(pool->allocate(seq));
      seq->kv_state().set_kv_cache_tokens_num(seq->num_prompt_tokens());
      seq->kv_state().set_kv_written_tokens_num(seq->num_prompt_tokens());
      pool->deallocate(seed.get());
    }
    auto request = make_request({1, 2, 3, 4, 5});
    Sequence* sequence = request->sequences().front().get();
    ASSERT_EQ(scheduler.try_admit(request), DecodeAdmissionResult::ADMITTED);
    ASSERT_EQ(sequence->num_prefix_cache_tokens(),
              static_cast<size_t>(decode_hit));
    ASSERT_TRUE(scheduler.decode_schedule(request, "prefill"));
    ASSERT_TRUE(
        recv_first_generation(&scheduler, torch::Tensor(), prefill_hit));
    std::shared_ptr<Request> queued;
    ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
    auto& kv = sequence->kv_state();
    if (decode_hit == 0) {
      // Simulate a later rematch before the metric is recorded.
      kv.set_prefix_cached_tokens(4);
      ASSERT_EQ(sequence->num_prefix_cache_tokens(), 4u);
    }
    const double prompt_before =
        COUNTER_VALUE(prefix_cache_prompt_tokens_total);
    const double hit_before = COUNTER_VALUE(prefix_cache_hit_tokens_total);
    queued->record_num_prefix_cache_tokens();
    queued->record_num_prefix_cache_tokens();
    EXPECT_EQ(COUNTER_VALUE(prefix_cache_prompt_tokens_total),
              prompt_before + 5);
    EXPECT_EQ(COUNTER_VALUE(prefix_cache_hit_tokens_total),
              hit_before + decode_hit);
    if (decode_hit == 0) {
      kv.set_prefix_cached_tokens(0);
    }
    const auto output = queued->generate_output(*engine.tokenizer());
    ASSERT_TRUE(output.usage.has_value());
    EXPECT_EQ(output.usage->num_cached_tokens, prefill_hit);
    EXPECT_EQ(output.usage->num_decode_cached_tokens, decode_hit);
    pool->deallocate(queued.get());
  }
}

TEST(DisaggPDSchedulerTest, InvalidAndOversizedDecodeResponsesAreTerminal) {
  EXPECT_FALSE(is_permanent_rejection(/*status_code=*/404));
  EXPECT_TRUE(is_permanent_rejection(/*status_code=*/413));
  EXPECT_TRUE(is_permanent_rejection(kDecodeConstraintRejectedStatusCode));
  EXPECT_TRUE(is_permanent_rejection(kDecodeInvalidRequestStatusCode));
  EXPECT_FALSE(is_permanent_rejection(/*status_code=*/500));

  RequestState state;
  EXPECT_FALSE(decode_refusal_status(kDecodeBusyStatusCode, state));
  EXPECT_FALSE(decode_refusal_status(500, state));
  state.direct_admission = true;
  auto busy = decode_refusal_status(kDecodeBusyStatusCode, state);
  ASSERT_TRUE(busy);
  EXPECT_EQ(busy->reason(), FailureReason::DECODE_BUSY);
  EXPECT_FALSE(decode_refusal_status(500, state));

  state.direct_admission = false;
  state.pd_probe_timeout_ms = 50;
  auto probe_busy = decode_refusal_status(kDecodeBusyStatusCode, state);
  ASSERT_TRUE(probe_busy);
  EXPECT_EQ(probe_busy->reason(), FailureReason::DECODE_BUSY);
  auto replaced =
      decode_refusal_status(kDecodeIncarnationMismatchStatusCode, state);
  ASSERT_TRUE(replaced);
  EXPECT_EQ(replaced->reason(), FailureReason::DECODE_REPLACED);
  for (int32_t code : {500, 503}) {
    auto failure = decode_refusal_status(code, state);
    ASSERT_TRUE(failure);
    EXPECT_EQ(failure->code(), StatusCode::UNAVAILABLE);
    EXPECT_NE(failure->reason(), FailureReason::DECODE_BUSY);
  }
}

TEST(DisaggPDSchedulerTest, DetectsRankPreservingFlatKvGroups) {
  proto::DisaggResponse response;
  response.add_groups()->set_group_id(cache_group_id(BlockType::KV));
  response.add_groups()->set_group_id(cache_group_id(BlockType::LINEAR));

  EXPECT_TRUE(has_rank_preserving_kv_groups(response));
}

TEST(DisaggPDSchedulerTest, KeepsExpandedWindowCacheMappings) {
  proto::DisaggResponse response;
  response.add_groups()->set_group_id(cache_group_id(BlockType::SWA));

  EXPECT_FALSE(has_rank_preserving_kv_groups(response));
}

// The shared dispatch resolution (resolve_kv_split_plan) is what BOTH
// dispatch overrides -- DisaggPDScheduler::dispatch_requests and
// the info without the width plan, so an equal-width pair (decode declaring
// kv_split_size > 1) was always remapped by the kv_split stride and an
// unreconcilable pair was never rejected; these pins hold the helper to the
// contract that closed both holes.
namespace {

constexpr int32_t kTestSrcKvSplitSize = 2;

InstanceInfo make_remote_info(int32_t kv_split_size) {
  InstanceInfo remote;
  remote.name = "decode";
  remote.kv_split_size = kv_split_size;
  return remote;
}

InstanceInfo make_remote_info(int32_t kv_split_size,
                              int32_t cp_index_write_mode) {
  InstanceInfo remote = make_remote_info(kv_split_size);
  remote.cp_index_write_mode = cp_index_write_mode;
  return remote;
}

proto::DisaggResponse make_rank_preserving_response() {
  proto::DisaggResponse response;
  response.add_groups()->set_group_id(cache_group_id(BlockType::KV));
  response.add_groups()->set_group_id(cache_group_id(BlockType::LINEAR));
  return response;
}

}  // namespace

TEST(DisaggPDSchedulerTest,
     ResolveKvSplitPlanLicensesRankLocalMappingForEqualWidthPair) {
  const proto::DisaggResponse response = make_rank_preserving_response();

  // The pre-RPC resolution: the plan is already exact while the mapping
  // claim stays false because the destination's group layout is not yet
  // known -- this is the state the dispatch gates consume.
  const KvSplitDispatchPlan pre_rpc =
      resolve_kv_split_plan(kTestSrcKvSplitSize,
                            kCpIndexWriteModeReplicated,
                            make_remote_info(kTestSrcKvSplitSize),
                            /*response=*/nullptr);
  EXPECT_EQ(pre_rpc.plan, KvSplitWidthPlan::RANK_LOCAL);
  EXPECT_FALSE(pre_rpc.rank_local_mapping);
  EXPECT_TRUE(pre_rpc.reason.empty());

  // The post-RPC resolution with a rank-preserving allocation: the 1:1
  const KvSplitDispatchPlan post_rpc =
      resolve_kv_split_plan(kTestSrcKvSplitSize,
                            kCpIndexWriteModeReplicated,
                            make_remote_info(kTestSrcKvSplitSize),
                            &response);
  EXPECT_EQ(post_rpc.plan, KvSplitWidthPlan::RANK_LOCAL);
  EXPECT_TRUE(post_rpc.rank_local_mapping);
  EXPECT_TRUE(post_rpc.reason.empty());

  // A group layout that shards KV across ranks must not claim the rank-local
  // mapping even at equal widths: the strided filter remaps each rank's own
  // slice instead.
  proto::DisaggResponse expanded = make_rank_preserving_response();
  expanded.add_groups()->set_group_id(cache_group_id(BlockType::SWA));
  const KvSplitDispatchPlan expanded_plan =
      resolve_kv_split_plan(kTestSrcKvSplitSize,
                            kCpIndexWriteModeReplicated,
                            make_remote_info(kTestSrcKvSplitSize),
                            &expanded);
  EXPECT_EQ(expanded_plan.plan, KvSplitWidthPlan::RANK_LOCAL);
  EXPECT_FALSE(expanded_plan.rank_local_mapping);
}

TEST(DisaggPDSchedulerTest,
     ResolveKvSplitPlanRefusesUnreconcilablePairsWithReason) {
  // An inexpressible width pair: no mapping may be derived, and the reason
  // names both widths for the INVALID_ARGUMENT the dispatch paths emit.
  const KvSplitDispatchPlan mismatched =
      resolve_kv_split_plan(kTestSrcKvSplitSize,
                            kCpIndexWriteModeReplicated,
                            make_remote_info(/*kv_split_size=*/3),
                            /*response=*/nullptr);
  EXPECT_EQ(mismatched.plan, KvSplitWidthPlan::UNRECONCILABLE);
  EXPECT_FALSE(mismatched.rank_local_mapping);
  EXPECT_NE(mismatched.reason.find(std::to_string(kTestSrcKvSplitSize)),
            std::string::npos)
      << mismatched.reason;
  EXPECT_NE(mismatched.reason.find("3"), std::string::npos)
      << mismatched.reason;

  // An undeclared width (proto3's 0 on the registration record) is equally
  // refused rather than read as 1 -- for a SPLIT source, whose stride
  // remapping depends on the destination's declared width.
  const KvSplitDispatchPlan undeclared =
      resolve_kv_split_plan(kTestSrcKvSplitSize,
                            kCpIndexWriteModeReplicated,
                            make_remote_info(/*kv_split_size=*/0),
                            /*response=*/nullptr);
  EXPECT_EQ(undeclared.plan, KvSplitWidthPlan::UNRECONCILABLE);
  EXPECT_FALSE(undeclared.reason.empty());

  // A width-1 source against an undeclared destination stays expressible:
  // the source never splits, skips the stride filter, and maps onto the
  // destination's table one-to-one whatever the destination declares or
  // fails to declare -- the pre-field legacy semantics (a non-CP prefill
  // serving an old-service-registered decode transferred with stride=1).
  const KvSplitDispatchPlan legacy_pair =
      resolve_kv_split_plan(/*src_kv_split_size=*/1,
                            kCpIndexWriteModeReplicated,
                            make_remote_info(/*kv_split_size=*/0),
                            /*response=*/nullptr);
  EXPECT_EQ(legacy_pair.plan, KvSplitWidthPlan::RANK_LOCAL);
  EXPECT_TRUE(legacy_pair.reason.empty());

  // An undeclared SOURCE is always refused: nothing can be validated about
  // how its blocks are laid out.
  const KvSplitDispatchPlan undeclared_source =
      resolve_kv_split_plan(/*src_kv_split_size=*/0,
                            kCpIndexWriteModeReplicated,
                            make_remote_info(kTestSrcKvSplitSize),
                            /*response=*/nullptr);
  EXPECT_EQ(undeclared_source.plan, KvSplitWidthPlan::UNRECONCILABLE);
  EXPECT_FALSE(undeclared_source.reason.empty());

  // A sharded-write source against an equal-width destination: refused with
  // the write mode named (the registration-side half of the contract).
  const proto::DisaggResponse rank_preserving = make_rank_preserving_response();
  const KvSplitDispatchPlan sharded =
      resolve_kv_split_plan(kTestSrcKvSplitSize,
                            kCpIndexWriteModeSharded,
                            make_remote_info(kTestSrcKvSplitSize),
                            &rank_preserving);
  EXPECT_EQ(sharded.plan, KvSplitWidthPlan::UNRECONCILABLE);
  EXPECT_FALSE(sharded.rank_local_mapping);
  EXPECT_NE(sharded.reason.find("write mode"), std::string::npos)
      << sharded.reason;

  // A sharded-write DESTINATION against a replicated source: the same
  // refusal from the other direction. resolve_kv_split_plan reads
  // remote_info.cp_index_write_mode (the field the registration record
  // already publishes), so a destination's sharded declaration is enforced,
  // not silently ignored.
  const KvSplitDispatchPlan sharded_dst = resolve_kv_split_plan(
      kTestSrcKvSplitSize,
      kCpIndexWriteModeReplicated,
      make_remote_info(kTestSrcKvSplitSize, kCpIndexWriteModeSharded),
      &rank_preserving);
  EXPECT_EQ(sharded_dst.plan, KvSplitWidthPlan::UNRECONCILABLE);
  EXPECT_FALSE(sharded_dst.rank_local_mapping);
  EXPECT_NE(sharded_dst.reason.find("write mode"), std::string::npos)
      << sharded_dst.reason;
  EXPECT_NE(sharded_dst.reason.find("the destination"), std::string::npos)
      << sharded_dst.reason;

  // The settled heterogeneous pair stays expressible and strided.
  const KvSplitDispatchPlan settled =
      resolve_kv_split_plan(kTestSrcKvSplitSize,
                            kCpIndexWriteModeReplicated,
                            make_remote_info(/*kv_split_size=*/1),
                            &rank_preserving);
  EXPECT_EQ(settled.plan, KvSplitWidthPlan::STRIDED);
  EXPECT_FALSE(settled.rank_local_mapping);
  EXPECT_TRUE(settled.reason.empty());
}

TEST(DisaggPDSchedulerTest, AdmitsStridedKvSplitWithPrefillOffload) {
  int32_t& reuse_window =
      KVCacheConfig::get_instance().prefill_layerwise_reuse_window();
  const int32_t previous_window = reuse_window;
  ScopeGuard restore([&] { reuse_window = previous_window; });
  reuse_window = 2;

  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/16);
  TestDisaggPDScheduler scheduler(&engine, make_options());
  auto request = make_request({1, 2, 3});
  request->state().output_func = [](const RequestOutput&) { return true; };

  const auto admitted = scheduler.admit_kv_split_for_test(
      request, /*prefill_width=*/4, make_remote_info(/*kv_split_size=*/1));
  ASSERT_TRUE(admitted.has_value());
  EXPECT_EQ(admitted->kv_split_size, 1);
}

TEST(DisaggPDSchedulerTest, TemporaryDecodeBlockPressureIsNotPermanent) {
  FakeEngine engine(/*num_blocks=*/4, /*block_size=*/2);
  TestDisaggPDScheduler scheduler(&engine, make_options());
  BlockManagerPool* block_manager = engine.block_manager_pool();
  std::shared_ptr<Request> holder = make_request({1, 2, 3, 4});
  ASSERT_TRUE(block_manager->try_allocate(holder->sequences()[0].get()));
  // Two out of three usable blocks are occupied: below the watermark, but
  // not enough free blocks for another two-block prompt.
  std::shared_ptr<Request> request = make_request({5, 6, 7, 8});
  EXPECT_EQ(scheduler.try_admit(request), DecodeAdmissionResult::RETRY_LATER);

  block_manager->deallocate(holder.get());
}

TEST(DisaggPDSchedulerTest, OversizedDecodePromptIsPermanent) {
  FakeEngine engine(/*num_blocks=*/4, /*block_size=*/2);
  TestDisaggPDScheduler scheduler(&engine, make_options());
  BlockManagerPool* block_manager = engine.block_manager_pool();
  std::shared_ptr<Request> request = make_request({1, 2, 3, 4, 5, 6, 7});
  EXPECT_EQ(scheduler.try_admit(request), DecodeAdmissionResult::REJECTED);
  EXPECT_FALSE(request->sequences()[0]->has_any_blocks());

  block_manager->deallocate(request.get());
}

TEST(DisaggPDSchedulerTest, OversizedPromptSkipsStorePrefetch) {
  class PrefetchCountingEngine final : public FakeEngine {
   public:
    PrefetchCountingEngine() : FakeEngine(/*num_blocks=*/4, /*block_size=*/2) {}
    void prefetch_from_storage(
        const uint32_t /*dp_rank*/,
        std::shared_ptr<const StoragePrefetchRequest> /*request*/,
        PrefetchResult::DoneCallback on_complete) override {
      ++prefetch_calls;
      on_complete(PrefetchSummary{});
    }
    size_t prefetch_calls = 0;
  };
  BlockManagerPool::Options cache_options;
  cache_options.num_blocks(4)
      .host_num_blocks(8)
      .kv_block_size(2)
      .dp_size(2)
      .enable_prefix_cache(true)
      .enable_host_offload(true)
      .enable_disagg_pd(true)
      .enable_kvcache_store(true);
  for (const auto role : {InstanceRole::PREFILL, InstanceRole::MIX}) {
    PrefetchCountingEngine engine;
    auto pool = std::make_unique<HierarchyBlockManagerPool>(cache_options);
    HierarchyBlockManagerPool* raw_pool = pool.get();
    engine.replace_block_manager(std::move(pool));
    auto options = make_options();
    options.instance_role(role)
        .enable_disagg_pd(role == InstanceRole::PREFILL)
        .dp_size(2);
    ContinuousScheduler scheduler(&engine, options);
    HierarchyCacheCoordinator coordinator(&engine, raw_pool, &scheduler);
    scheduler.set_hierarchy_cache_coordinator(&coordinator);
    auto request = make_request({1, 2, 3, 4, 5, 6, 7});
    auto result = std::make_shared<std::promise<FailureReason>>();
    auto future = result->get_future();
    request->state().output_func = [result](const RequestOutput& output) {
      result->set_value(output.status.value().reason());
      return true;
    };
    ASSERT_TRUE(coordinator.submit(request));
    EXPECT_EQ(engine.prefetch_calls, 0u);
    EXPECT_EQ(scheduler.get_waiting_requests_num(), 0u);
    ASSERT_EQ(future.wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
    EXPECT_EQ(future.get(), FailureReason::PROMPT_TOO_LONG);
  }
}

TEST(DisaggPDSchedulerTest, PermanentDecodeRejectionIsPublicContextError) {
  FakeEngine engine(/*num_blocks=*/4, /*block_size=*/2);
  TestDisaggPDScheduler scheduler(&engine, make_options());
  std::shared_ptr<Request> request = make_request({1, 2, 3, 4, 5, 6, 7});
  std::promise<Status> result;
  auto future = result.get_future();
  request->state().output_func = [&result](const RequestOutput& output) {
    result.set_value(output.status.value());
    return true;
  };
  scheduler.do_permanent_rejection(request);
  ASSERT_EQ(future.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  const Status status = future.get();
  EXPECT_EQ(status.code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_EQ(status.reason(), FailureReason::PROMPT_TOO_LONG);
  const PublicHttpError error = public_error_from_status(status);
  EXPECT_EQ(error.status_code, 400);
  EXPECT_EQ(error.code, "context_length_exceeded");
  EXPECT_FALSE(scheduler.has_channel(request->request_id()));
}

TEST(DisaggPDSchedulerTest, InvalidDecodeRequestIsTerminalWithoutContextError) {
  FakeEngine engine(/*num_blocks=*/4, /*block_size=*/2);
  TestDisaggPDScheduler scheduler(&engine, make_options());
  auto request = make_request({1, 2});
  BlockManagerPool* pool = engine.block_manager_pool();
  const auto free_before = pool->num_free_blocks();
  ASSERT_TRUE(pool->try_allocate(request->sequences()[0].get()));
  ASSERT_LT(pool->num_free_blocks(), free_before);
  scheduler.track_channel_for_test(request->request_id());
  ASSERT_TRUE(scheduler.has_channel(request->request_id()));
  // Keep the promise alive if a delayed callback outlives a failed wait.
  auto result = std::make_shared<std::promise<Status>>();
  auto future = result->get_future();
  request->state().output_func = [result](const RequestOutput& output) {
    result->set_value(output.status.value());
    return true;
  };
  scheduler.do_permanent_rejection(request, kDecodeInvalidRequestStatusCode);
  ASSERT_EQ(future.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  const Status status = future.get();
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(status.reason(), FailureReason::PROMPT_TOO_LONG);
  const PublicHttpError error = public_error_from_status(status);
  EXPECT_EQ(error.status_code, 400);
  EXPECT_NE(error.code, "context_length_exceeded");
  scheduler.wait_responses();
  EXPECT_EQ(request->sequences()[0]->kv_state().num_blocks(BlockType::KV), 0u);
  // Prefix caching can retain freed blocks; eviction makes capacity observable.
  pool->reset_prefix_cache();
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_FALSE(scheduler.has_channel(request->request_id()));
}

TEST(DisaggPDSchedulerTest, InvalidPrefillCachedTokensFallBackToZero) {
  for (const int32_t num_cached_tokens :
       {-1, 5, std::numeric_limits<int32_t>::max()}) {
    FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
    TestDisaggPDScheduler scheduler(&engine, make_options());
    std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
    Sequence* sequence = request->sequences()[0].get();
    ASSERT_TRUE(engine.block_manager_pool()->allocate(sequence));
    sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
    ASSERT_TRUE(scheduler.decode_schedule(request, "prefill"));

    ASSERT_TRUE(
        recv_first_generation(&scheduler, torch::Tensor(), num_cached_tokens));

    std::shared_ptr<Request> queued;
    ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
    EXPECT_EQ(queued->num_prefix_cache_tokens(), 0u);
  }
}

TEST(DisaggPDSchedulerTest, AmortizedTokenLatencyRoundsHalfUp) {
  // Amortized per-token latency is round(latency / n) via (latency + n/2) / n.
  EXPECT_EQ(TestDisaggPDScheduler::amortized_token_latency_for_test(100, 4),
            25);
  EXPECT_EQ(TestDisaggPDScheduler::amortized_token_latency_for_test(101, 4),
            25);
  EXPECT_EQ(TestDisaggPDScheduler::amortized_token_latency_for_test(102, 4),
            26);
  EXPECT_EQ(TestDisaggPDScheduler::amortized_token_latency_for_test(50, 5), 10);
  EXPECT_EQ(TestDisaggPDScheduler::amortized_token_latency_for_test(53, 5), 11);
  // With a single committed token amortized latency equals the raw latency.
  EXPECT_EQ(TestDisaggPDScheduler::amortized_token_latency_for_test(37, 1), 37);
}

TEST(DisaggPDSchedulerTest, StructuredOutputFieldsPreserveWireTags) {
  EXPECT_EQ(proto::DisaggRequest::kIncludeStopStrInOutputFieldNumber, 39);
  EXPECT_EQ(proto::DisaggRequest::kJsonObjectFieldNumber, 40);
  EXPECT_EQ(proto::DisaggRequest::kJsonReasoningEnabledFieldNumber, 41);
}

TEST(DisaggPDSchedulerTest, GenerationLatencyFieldsPreserveWireTags) {
  EXPECT_EQ(proto::DisaggGenerationsRequest::kUpstreamElapsedSecondsFieldNumber,
            21);
  EXPECT_EQ(proto::RemoteToken::kTimeToFirstTokenLatencySecondsFieldNumber, 6);
}

TEST(DisaggPDSchedulerTest, LocalFailureReturnsDecodeReservation) {
  FakeEngine decode_engine(/*num_blocks=*/16,
                           /*block_size=*/2,
                           /*num_speculative_tokens=*/1);
  TestDisaggPDScheduler decode(&decode_engine, make_mtp_decode_options());
  auto remote = make_request({1, 2, 3, 4, 5, 6, 7, 8});
  auto* pool = decode_engine.block_manager_pool();
  const auto free_before = pool->num_free_blocks();
  ASSERT_EQ(decode.try_admit(remote), DecodeAdmissionResult::ADMITTED);
  remote->state().pd_reservation_id = "reservation";
  ASSERT_TRUE(decode.decode_schedule(remote, "prefill"));
  ASSERT_GE(remote->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);

  ReservationService service(&decode);
  brpc::Server server;
  ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);

  FakeEngine prefill_engine(/*num_blocks=*/2, /*block_size=*/2);
  TestDisaggPDScheduler prefill(&prefill_engine, make_options());
  auto local = make_request({1, 2, 3, 4, 5, 6, 7, 8});
  TransferKVInfo info;
  info.request_id = local->request_id();
  info.remote_instance_info.rpc_address =
      "127.0.0.1:" + std::to_string(server.listen_address().port);
  local->state().pd_reservation_id = "reservation";
  local->state().decode_rpc_address = info.remote_instance_info.rpc_address;
  local->sequences()[0]->kv_state().set_transfer_kv_info(std::move(info));
  local->state().output_func = [](const RequestOutput&) { return true; };
  prefill.admit_prefill(local);
  auto batch = prefill.prepare();
  EXPECT_TRUE(batch[0].empty());
  prefill.wait_notifications();

  EXPECT_FALSE(prefill.has_channel(local->request_id()));
  EXPECT_TRUE(decode.reservations_empty());
  EXPECT_EQ(service.calls, 1);
  EXPECT_EQ(pool->num_used_blocks()[0], 0u);
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(remote->sequences()[0]->last_block_id(BlockType::EMBEDDING), -1);
  EXPECT_EQ(first_cache_size(*pool), 0u);
  server.Stop(0);
  server.Join();
}

TEST(DisaggPDSchedulerTest, FullPrefillQueueReleasesDecodeReservation) {
  int32_t& capacity = SchedulerConfig::get_instance().request_queue_size();
  const int32_t previous_capacity = capacity;
  ScopeGuard restore_capacity([&] { capacity = previous_capacity; });
  capacity = 1;

  FakeEngine decode_engine(/*num_blocks=*/16,
                           /*block_size=*/2,
                           /*num_speculative_tokens=*/1);
  TestDisaggPDScheduler decode(&decode_engine, make_mtp_decode_options());
  auto remote = make_request({1, 2, 3, 4});
  remote->state().pd_reservation_id = "reservation";
  const auto free_before =
      decode_engine.block_manager_pool()->num_free_blocks();
  ASSERT_EQ(decode.try_admit(remote), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(decode.decode_schedule(remote, "prefill"));

  ReservationService service(&decode);
  brpc::Server server;
  ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);

  // Simulate a full local queue after the separate Decode reservation has
  // already been accepted. Only the newly submitted request should fail.
  std::atomic<int32_t> terminal_errors{0};
  FakeEngine prefill_engine(/*num_blocks=*/16, /*block_size=*/2);
  TestDisaggPDScheduler prefill(&prefill_engine, make_options());
  auto blocker = make_request({5, 6}, "blocker");
  prefill.admit_prefill(blocker);
  auto local = make_request({1, 2, 3, 4});
  local->state().pd_reservation_id = "reservation";
  local->state().decode_rpc_address =
      "127.0.0.1:" + std::to_string(server.listen_address().port);
  local->state().output_func = [&](const RequestOutput& output) {
    // Error delivery claims the terminal outcome through status. The
    // finished flag describes a completed generation output.
    EXPECT_TRUE(output.terminal_status_recorded);
    const Status status = output.status.value_or(Status());
    EXPECT_EQ(status.code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_EQ(status.reason(), FailureReason::TEMPORARY_OVERLOAD);
    ++terminal_errors;
    return true;
  };

  // The full queue rejects after remote admission, before admit_prefill.
  prefill.track_decode_reservation(local);
  EXPECT_FALSE(prefill.submit_reserved_prefill(local));
  prefill.wait_notifications();
  prefill.wait_responses();
  EXPECT_EQ(terminal_errors.load(), 1);
  EXPECT_TRUE(local->has_terminal_outcome());
  EXPECT_EQ(service.released.load(), 1);
  EXPECT_TRUE(decode.reservations_empty());
  EXPECT_EQ(decode_engine.block_manager_pool()->num_free_blocks(), free_before);
  std::shared_ptr<Request> queued;
  ASSERT_TRUE(prefill.pop_decode_request_for_test(&queued));
  EXPECT_EQ(queued, blocker);
  EXPECT_FALSE(prefill.pop_decode_request_for_test(&queued));
  server.Stop(0);
  server.Join();
}

TEST(DisaggPDSchedulerTest, UnsafeLocalFailureLeasesDecodeReservation) {
  FakeEngine decode_engine(/*num_blocks=*/16,
                           /*block_size=*/2,
                           /*num_speculative_tokens=*/1);
  auto decode_options = make_mtp_decode_options();
  // this case only needs the fake reservation server below.
  TestDisaggPDScheduler decode(&decode_engine, decode_options);
  auto remote = make_request({1, 2, 3, 4, 5, 6, 7, 8});
  ASSERT_EQ(decode.try_admit(remote), DecodeAdmissionResult::ADMITTED);
  remote->state().pd_reservation_id = "reservation";
  ASSERT_TRUE(decode.decode_schedule(remote, "prefill"));
  BlockManager* embedding = remote->sequences()[0]
                                ->kv_state()
                                .blocks(BlockType::EMBEDDING)[0]
                                .manager();
  ASSERT_EQ(embedding->num_used_blocks(), 1u);

  ReservationService service(&decode);
  brpc::Server server;
  ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);

  FakeEngine prefill_engine(/*num_blocks=*/2, /*block_size=*/2);
  TestDisaggPDScheduler prefill(&prefill_engine, make_options());
  auto local = make_request({1, 2, 3, 4, 5, 6, 7, 8});
  TransferKVInfo info;
  info.request_id = local->request_id();
  info.remote_instance_info.rpc_address =
      "127.0.0.1:" + std::to_string(server.listen_address().port);
  local->state().pd_reservation_id = "reservation";
  local->state().decode_rpc_address = info.remote_instance_info.rpc_address;
  local->sequences()[0]->kv_state().set_transfer_kv_info(std::move(info));
  local->state().output_func = [](const RequestOutput&) { return true; };
  local->sequences()[0]->mark_kv_push_unsafe();

  const int32_t previous_lease_seconds =
      DisaggPDConfig::get_instance().kv_unsafe_lease_seconds();
  DisaggPDConfig::get_instance().kv_unsafe_lease_seconds(1);
  ScopeGuard restore_lease([previous_lease_seconds] {
    DisaggPDConfig::get_instance().kv_unsafe_lease_seconds(
        previous_lease_seconds);
  });

  prefill.admit_prefill(local);
  auto batch = prefill.prepare();
  EXPECT_TRUE(batch[0].empty());
  prefill.wait_notifications();

  EXPECT_EQ(service.calls, 1);
  EXPECT_EQ(service.unsafe_calls, 1);
  EXPECT_EQ(service.unsafe_leased_calls, 1);
  EXPECT_EQ(service.proof_acks, 1);
  EXPECT_TRUE(decode.reservations_empty());
  EXPECT_EQ(embedding->num_used_blocks(), 1u);
  decode.report_queues();
  auto* leases =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"pd_kv_lease", "0"});
  ASSERT_NE(leases, nullptr);
  EXPECT_DOUBLE_EQ(leases->get_value(), 1.0);

  std::this_thread::sleep_for(std::chrono::milliseconds(1100));
  decode.release_expired_kv_leases_for_test();
  EXPECT_EQ(embedding->num_used_blocks(), 0u);
  decode.report_queues();
  EXPECT_DOUBLE_EQ(leases->get_value(), 0.0);

  server.Stop(0);
  server.Join();
}

TEST(DisaggPDSchedulerTest, CancelledPrefillReturnsDecodeReservation) {
  for (const bool running : {false, true}) {
    SCOPED_TRACE(running);
    FakeEngine decode_engine(/*num_blocks=*/16, /*block_size=*/2);
    TestDisaggPDScheduler decode(&decode_engine, make_decode_options());
    auto remote = make_request({1, 2, 3, 4, 5, 6, 7, 8});
    remote->state().pd_reservation_id = "reservation";
    const auto free_before =
        decode_engine.block_manager_pool()->num_free_blocks();
    ASSERT_EQ(decode.try_admit(remote), DecodeAdmissionResult::ADMITTED);
    ASSERT_TRUE(decode.decode_schedule(remote, "prefill"));
    ReservationService service(&decode);
    brpc::Server server;
    ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
    ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);

    FakeEngine prefill_engine(/*num_blocks=*/16, /*block_size=*/2);
    TestDisaggPDScheduler prefill(&prefill_engine, make_options());
    auto local = make_request({1, 2, 3, 4, 5, 6, 7, 8});
    local->state().pd_reservation_id = "reservation";
    local->state().decode_rpc_address =
        "127.0.0.1:" + std::to_string(server.listen_address().port);
    local->state().output_func = [](const RequestOutput&) { return true; };
    prefill.admit_prefill(local);
    if (running) {
      auto batch = prefill.prepare();
      ASSERT_FALSE(batch[0].empty());
    }
    local->set_cancel();
    auto batch = prefill.prepare();
    EXPECT_TRUE(batch[0].empty());
    prefill.wait_notifications();
    EXPECT_EQ(service.calls, 1);
    EXPECT_TRUE(decode.reservations_empty());
    EXPECT_EQ(decode_engine.block_manager_pool()->num_free_blocks(),
              free_before);
    EXPECT_FALSE(prefill.has_channel(local->request_id()));
    server.Stop(0);
    server.Join();
  }
}
TEST(DisaggPDSchedulerTest, PendingReleaseDoesNotDelayFirstGeneration) {
  FakeEngine decode_engine(/*num_blocks=*/16, /*block_size=*/2);
  TestDisaggPDScheduler decode(&decode_engine, make_decode_options());
  auto remote_failed = make_request({1, 2, 3, 4, 5, 6, 7, 8}, "failed");
  remote_failed->state().pd_reservation_id = "failed-reservation";
  ASSERT_EQ(decode.try_admit(remote_failed), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(decode.decode_schedule(remote_failed, "prefill"));
  auto remote_healthy = make_request({11, 12}, "healthy");
  remote_healthy->state().stream = true;
  ASSERT_EQ(decode.try_admit(remote_healthy), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(decode.decode_schedule(remote_healthy, "prefill"));

  DelayedReservationService service(&decode);
  brpc::Server server;
  ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);
  const std::string address =
      "127.0.0.1:" + std::to_string(server.listen_address().port);
  brpc::Channel channel;
  ASSERT_EQ(channel.Init(address.c_str(), nullptr), 0);
  proto::DisaggPDService_Stub stub(&channel);

  FakeEngine prefill_engine(/*num_blocks=*/4, /*block_size=*/2);
  auto options = make_options();
  options.enable_chunked_prefill(false).kv_cache_transfer_mode("PUSH");
  TestDisaggPDScheduler prefill(&prefill_engine, options);
  auto local_failed = make_request({1, 2, 3, 4, 5, 6, 7, 8}, "failed");
  local_failed->state().pd_reservation_id = "failed-reservation";
  local_failed->state().decode_rpc_address = address;
  local_failed->state().output_func = [](const RequestOutput&) { return true; };
  auto release_started = service.release_started();
  prefill.admit_prefill(local_failed);
  EXPECT_TRUE(prefill.prepare()[0].empty());
  // Always resume the deferred server RPCs below, including on test failure.
  EXPECT_EQ(release_started.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);

  auto local_healthy = make_request({11, 12}, "healthy");
  local_healthy->state().stream = true;
  local_healthy->state().timing->record_arrival(RequestTiming::Clock::now() -
                                                std::chrono::seconds(3));
  local_healthy->state().timing->mark_pd_local();
  const int64_t server_ttft_count =
      HISTOGRAM_server_time_to_first_token_latency_milliseconds.count();
  service.before_first_generation_ack = [&] {
    EXPECT_FALSE(local_healthy->state().timing->snapshot().server_ttft.valid);
    EXPECT_FALSE(remote_healthy->state().timing->snapshot().server_ttft.valid);
    EXPECT_EQ(HISTOGRAM_server_time_to_first_token_latency_milliseconds.count(),
              server_ttft_count);
  };
  prefill.admit_prefill(local_healthy, &stub);
  auto batch = prefill.prepare();
  EXPECT_FALSE(batch[0].empty());
  if (!batch[0].empty()) {
    finish_prefill(local_healthy->sequences()[0].get());
    local_healthy->state().timing->record_core_output(
        RequestTiming::Clock::now());
    // Supply the engine's PD output without enabling global PD configuration.
    local_healthy->sequences()[0]->first_token() = RemoteToken{.token_id = 999};
    prefill.prefill_send_first_generation();
  }
  auto prefill_done = prefill.prefill_completion();
  // Shorter than the release retry budget: handoff and local reclamation must
  // finish while the release RPC is still awaiting its server-side completion.
  const std::future_status status =
      prefill_done.wait_for(std::chrono::seconds(1));
  EXPECT_EQ(status, std::future_status::ready);
  std::shared_ptr<Request> queued;
  if (status == std::future_status::ready) {
    const auto sample = local_healthy->state().timing->snapshot().server_ttft;
    EXPECT_TRUE(sample.milliseconds.has_value());
    if (sample.milliseconds.has_value()) {
      EXPECT_GE(*sample.milliseconds, 3000.0);
    }
    EXPECT_TRUE(sample.valid);
    EXPECT_FALSE(sample.partial);
    EXPECT_EQ(sample.reason, RequestTimingReason::COMPLETE);
    EXPECT_TRUE(local_healthy->state().timing->snapshot().pd_handoff_accepted);
    EXPECT_FALSE(local_healthy->state().timing->snapshot().decode_time.valid);
    // PR #2588 counts the original ingress ACK once, not the Decode copy.
    EXPECT_EQ(HISTOGRAM_server_time_to_first_token_latency_milliseconds.count(),
              server_ttft_count + 1);
    EXPECT_FALSE(remote_healthy->record_server_first_token());
    EXPECT_FALSE(local_healthy->record_server_first_token());
    EXPECT_EQ(HISTOGRAM_server_time_to_first_token_latency_milliseconds.count(),
              server_ttft_count + 1);
    EXPECT_TRUE(decode.pop_decode_request_for_test(&queued));
    EXPECT_EQ(queued, remote_healthy);
    EXPECT_EQ(remote_healthy->sequences()[0]->num_generated_tokens(), 1u);
    EXPECT_EQ(prefill_engine.block_manager_pool()->num_used_blocks()[0], 1u);
    batch.clear();
    EXPECT_EQ(prefill_engine.block_manager_pool()->num_used_blocks()[0], 0u);
    EXPECT_FALSE(decode.reservations_empty());
  }

  service.resume_releases();
  prefill.wait_notifications();
  prefill_done.get();
  EXPECT_TRUE(decode.reservations_empty());
  if (queued == nullptr) {
    decode.pop_decode_request_for_test(&queued);
  }
  remote_healthy->sequences()[0]->reset();
  // Reuse the live handoff setup to verify a rejected first-generation ACK.
  service.before_first_generation_ack = {};
  auto rejected = make_request({11, 12}, "handoff-failed");
  rejected->state().timing->record_arrival();
  rejected->state().timing->mark_pd_local();
  rejected->state().pd_reservation_id = "missing-reservation";
  rejected->state().decode_rpc_address = address;
  std::atomic<int32_t> rejected_callbacks{0};
  rejected->state().output_func =
      [&rejected_callbacks](const RequestOutput& output) {
        const int32_t index = rejected_callbacks.fetch_add(1);
        EXPECT_TRUE(output.status.has_value());
        if (index == 0) {
          EXPECT_TRUE(output.status->ok());
          EXPECT_TRUE(output.finished_on_prefill_instance);
          EXPECT_FALSE(output.finished);
        } else {
          EXPECT_EQ(index, 1);
          EXPECT_EQ(output.status->code(), StatusCode::UNAVAILABLE);
          EXPECT_EQ(output.status->message(),
                    "Failed to send first generation to decode instance");
        }
        return true;
      };
  const int64_t before_rejection =
      HISTOGRAM_server_time_to_first_token_latency_milliseconds.count();
  prefill.admit_prefill(rejected, &stub);
  batch = prefill.prepare();
  EXPECT_FALSE(batch[0].empty());
  if (!batch[0].empty()) {
    finish_prefill(rejected->sequences()[0].get());
    rejected->state().timing->record_core_output(RequestTiming::Clock::now());
    rejected->sequences()[0]->first_token() = RemoteToken{.token_id = 999};
    prefill.prefill_send_first_generation();
    ASSERT_NO_FATAL_FAILURE(prefill.wait_prefill_completion());
    prefill.wait_notifications();
  }
  EXPECT_EQ(rejected_callbacks.load(), 2);
  EXPECT_TRUE(rejected->has_terminal_outcome());
  EXPECT_FALSE(prefill.has_channel(rejected->request_id()));
  EXPECT_FALSE(rejected->state().timing->snapshot().server_ttft.valid);
  EXPECT_EQ(HISTOGRAM_server_time_to_first_token_latency_milliseconds.count(),
            before_rejection);
  batch.clear();
  EXPECT_EQ(prefill_engine.block_manager_pool()->num_used_blocks()[0], 0u);
  server.Stop(0);
  server.Join();
}

namespace {
class ReservationTest : public ::testing::Test {
 protected:
  FakeEngine engine_{/*num_blocks=*/16,
                     /*block_size=*/2,
                     /*num_speculative_tokens=*/1,
                     /*dp_size=*/2};
  TestDisaggPDScheduler decode_{&engine_,
                                make_mtp_decode_options(/*dp_size=*/2)};
  ReservationService service_{&decode_};
  brpc::Server server_;

  void SetUp() override {
    ASSERT_EQ(server_.AddService(&service_, brpc::SERVER_DOESNT_OWN_SERVICE),
              0);
    ASSERT_EQ(server_.Start("127.0.0.1:0", nullptr), 0);
  }

  void TearDown() override {
    server_.Stop(0);
    server_.Join();
  }

  std::shared_ptr<Request> reserve(
      const std::string& id = "req",
      const std::string& identity = "reservation") {
    auto request = make_request({1, 2, 3, 4, 5, 6, 7, 8}, id);
    request->state().pd_reservation_id = identity;
    CHECK(decode_.try_admit(request) == DecodeAdmissionResult::ADMITTED);
    CHECK(decode_.decode_schedule(request, "prefill"));
    return request;
  }

  std::shared_ptr<Request> accepted(const std::string& id = "req") {
    auto request = make_request({1, 2, 3, 4, 5, 6, 7, 8}, id);
    request->state().pd_reservation_id = "reservation";
    request->state().pd_decode_incarnation = "decode-test";
    request->state().decode_rpc_address =
        "127.0.0.1:" + std::to_string(server_.listen_address().port);
    request->state().output_func = [](const RequestOutput&) { return true; };
    return request;
  }

  void fail_prefill() {
    FakeEngine engine(/*num_blocks=*/2, /*block_size=*/2);
    auto options = make_options();
    options.enable_chunked_prefill(false);
    TestDisaggPDScheduler prefill(&engine, options);
    auto request = accepted();
    std::promise<Status> error;
    auto status = error.get_future();
    request->state().output_func = [&error](const RequestOutput& output) {
      error.set_value(output.status.value());
      return true;
    };
    prefill.admit_prefill(request);
    EXPECT_TRUE(prefill.prepare()[0].empty());
    prefill.wait_notifications();
    EXPECT_EQ(status.get().code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_FALSE(prefill.has_channel(request->request_id()));
    EXPECT_TRUE(request->state().decode_rpc_address.empty());
    EXPECT_EQ(engine.block_manager_pool()->num_used_blocks()[0], 0u);
  }
};
}  // namespace

TEST_F(ReservationTest, DecodeWaitPublishedUntilDispatch) {
  auto request = make_request({1, 2});
  decode_.set_decode_head(request);
  EXPECT_EQ(decode_.get_waiting_requests_num(), 1u);
  EXPECT_EQ(decode_.waiting_requests_observation(), 1u);
  decode_.set_decode_head(nullptr);
  EXPECT_EQ(decode_.waiting_requests_observation(), 0u);
}

TEST_F(ReservationTest, DecodeIntervalsExcludeHandoffFromSteadyTokens) {
  const auto counts = [] {
    return std::make_pair(std::stoll(bvar::Variable::describe_exposed(
                              "pd_decode_first_interval_microseconds_count")),
                          std::stoll(bvar::Variable::describe_exposed(
                              "pd_decode_steady_token_microseconds_count")));
  };
  const auto before = counts();
  auto request = make_request({1, 2});
  auto* sequence = request->sequences().front().get();
  std::vector<Sequence*> batch{sequence};
  finish_prefill(sequence);
  sequence->mark_imported_output_tokens();
  // The first local commit shares its interval with the imported P token.
  sequence->append_token(17);
  decode_.update_token_latency_metrics(batch);
  EXPECT_EQ(counts(), std::make_pair(before.first + 1, before.second));
  decode_.update_token_latency_metrics(batch);
  EXPECT_EQ(counts(), std::make_pair(before.first + 1, before.second));
  sequence->append_token(18);
  decode_.update_token_latency_metrics(batch);
  EXPECT_EQ(counts(), std::make_pair(before.first + 1, before.second + 1));
}

TEST_F(ReservationTest, UnlinkedDecodeReleasesAcceptedQueuedReservation) {
  auto remote = reserve();
  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/2);
  auto options = make_options();
  options.disable_log_stats(true);
  TestDisaggPDScheduler prefill(&engine, options);
  auto local = accepted();
  local->state().decode_address = "decode-1";
  auto* pool = engine.block_manager_pool();
  ASSERT_TRUE(pool->allocate(local->sequences()[0].get(), /*num_tokens=*/4));
  ASSERT_GT(pool->num_used_blocks()[0], 0u);
  std::atomic<int32_t> failures{0};
  local->state().output_func = [&failures](const RequestOutput& output) {
    EXPECT_TRUE(output.status.has_value());
    if (output.status.has_value()) {
      EXPECT_EQ(output.status->code(), StatusCode::UNAVAILABLE);
    }
    ++failures;
    return true;
  };
  prefill.admit_prefill(local);
  ASSERT_TRUE(prefill.unlink_instance("decode-1",
                                      /*cluster_ids=*/{},
                                      /*addrs=*/{},
                                      /*ports=*/{},
                                      /*dp_size=*/1,
                                      /*src_kv_split_size=*/1));
  const auto batches = prefill.prepare();
  EXPECT_TRUE(std::all_of(batches.begin(),
                          batches.end(),
                          [](const Batch& batch) { return batch.empty(); }));
  prefill.wait_notifications();
  prefill.wait_responses();
  EXPECT_EQ(failures.load(), 1);
  EXPECT_TRUE(local->has_terminal_outcome());
  EXPECT_EQ(service_.released, 1);
  EXPECT_TRUE(decode_.reservations_empty());
  EXPECT_FALSE(prefill.has_channel(local->request_id()));
  EXPECT_TRUE(prefill.running_requests().empty());
  EXPECT_EQ(pool->num_used_blocks()[0], 0u);
  EXPECT_EQ(remote->sequences()[0]->last_block_id(BlockType::EMBEDDING), -1);
}

TEST_F(ReservationTest, LostConfirmationRetriesWithoutDoubleFree) {
  auto request = reserve();
  BlockManager* embedding = request->sequences()[0]
                                ->kv_state()
                                .blocks(BlockType::EMBEDDING)[0]
                                .manager();
  ASSERT_EQ(embedding->num_used_blocks(), 1u);
  service_.failure = ReservationService::Failure::LOST_ACK;
  fail_prefill();
  EXPECT_EQ(service_.calls, 2);
  EXPECT_EQ(service_.released, 1);
  EXPECT_TRUE(decode_.reservations_empty());
  EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0, 0}));
  EXPECT_EQ(embedding->num_used_blocks(), 0u);
  EXPECT_EQ(embedding->num_free_blocks(), 15u);
}

TEST_F(ReservationTest, TransportFailureHasBoundedRetries) {
  auto request = reserve();
  service_.failure = ReservationService::Failure::TRANSPORT;
  fail_prefill();
  EXPECT_EQ(service_.calls, 3);
  EXPECT_EQ(service_.released, 0);
  EXPECT_FALSE(decode_.reservations_empty());
  EXPECT_TRUE(decode_.release_reservation("req", "reservation"));
}

TEST_F(ReservationTest, UnsupportedRpcHasBoundedRetries) {
  auto request = reserve();
  service_.failure = ReservationService::Failure::UNSUPPORTED;
  fail_prefill();
  EXPECT_EQ(service_.calls, 3);
  EXPECT_EQ(service_.released, 0);
  EXPECT_FALSE(decode_.reservations_empty());
  EXPECT_TRUE(decode_.release_reservation("req", "reservation"));
}

TEST_F(ReservationTest, ReleaseNeverConsumesAnotherReservation) {
  auto first = reserve();
  auto other = reserve("other");
  decode_.report_queues();
  auto* reservations =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"pd_reservation", "0"});
  ASSERT_NE(reservations, nullptr);
  EXPECT_DOUBLE_EQ(reservations->get_value(), 2.0);
  EXPECT_FALSE(decode_.release_reservation("unknown", "reservation"));
  EXPECT_FALSE(decode_.release_reservation("req", "wrong"));
  EXPECT_FALSE(decode_.release_reservation("req", ""));
  EXPECT_TRUE(decode_.release_reservation("req", "reservation"));
  EXPECT_FALSE(decode_.release_reservation("req", "reservation"));
  decode_.report_queues();
  EXPECT_DOUBLE_EQ(reservations->get_value(), 1.0);
  auto replacement = reserve("req", "replacement");
  EXPECT_FALSE(decode_.release_reservation("req", "reservation"));
  EXPECT_GE(replacement->sequences()[0]->last_block_id(BlockType::EMBEDDING),
            0);
  EXPECT_GE(other->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);
  EXPECT_TRUE(decode_.release_reservation("other", "reservation"));
  EXPECT_TRUE(decode_.release_reservation("req", "replacement"));
  EXPECT_TRUE(decode_.reservations_empty());
  decode_.report_queues();
  EXPECT_DOUBLE_EQ(reservations->get_value(), 0.0);
  EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0, 0}));
}

TEST_F(ReservationTest, UnsafeReleaseLeasesBlocksUntilExpiry) {
  // lifecycle the change targets.
  auto options = make_mtp_decode_options();
  TestDisaggPDScheduler decode(&engine_, options);
  auto request = make_request({1, 2, 3, 4, 5, 6, 7, 8}, "req");
  request->state().pd_reservation_id = "reservation";
  ASSERT_EQ(decode.try_admit(request), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(decode.decode_schedule(request, "prefill"));
  BlockManager* embedding = request->sequences()[0]
                                ->kv_state()
                                .blocks(BlockType::EMBEDDING)[0]
                                .manager();
  ASSERT_EQ(embedding->num_used_blocks(), 1u);
  const int32_t previous_lease_seconds =
      DisaggPDConfig::get_instance().kv_unsafe_lease_seconds();
  DisaggPDConfig::get_instance().kv_unsafe_lease_seconds(1);
  // Restore even when an assertion below aborts the test body: the config is
  // a process-wide singleton shared with the remaining cases.
  ScopeGuard restore_lease([previous_lease_seconds] {
    DisaggPDConfig::get_instance().kv_unsafe_lease_seconds(
        previous_lease_seconds);
  });
  bool unsafe_leased = false;
  ASSERT_TRUE(decode.release_reservation("req",
                                         "reservation",
                                         /*unsafe=*/true,
                                         &unsafe_leased));
  EXPECT_TRUE(unsafe_leased);
  // The reservation is consumed, but its target blocks stay leased.
  EXPECT_TRUE(decode.reservations_empty());
  EXPECT_EQ(embedding->num_used_blocks(), 1u);
  decode.report_queues();
  auto* leases =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"pd_kv_lease", "0"});
  ASSERT_NE(leases, nullptr);
  EXPECT_DOUBLE_EQ(leases->get_value(), 1.0);

  std::this_thread::sleep_for(std::chrono::milliseconds(1100));
  decode.release_expired_kv_leases_for_test();
  EXPECT_EQ(embedding->num_used_blocks(), 0u);
  decode.report_queues();
  EXPECT_DOUBLE_EQ(leases->get_value(), 0.0);
}

TEST_F(ReservationTest, RetireLinkDuringShutdownWaitsOnlyForManagedPeers) {
  auto link = single_rank_link("legacy");
  ASSERT_TRUE(decode_.link_instance(link));
  link.set_instance_name("prefill");
  link.set_coordinator_epoch(4);
  link.set_adjacency_generation(1);
  ASSERT_TRUE(decode_.link_instance(link));

  auto active = reserve();
  auto shutdown = std::async(std::launch::async,
                             [&] { decode_.withdraw_and_drain_links(); });
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (decode_.prepare_prefill_reservation("other", "", 0) &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_FALSE(decode_.prepare_prefill_reservation("other", "", 0));
  EXPECT_EQ(shutdown.wait_for(std::chrono::milliseconds(0)),
            std::future_status::timeout);
  link.set_adjacency_generation(2);
  std::string reason;
  EXPECT_FALSE(decode_.retire_link(link, &reason));
  EXPECT_EQ(reason, "requests-in-flight");
  auto late = make_request({11, 12}, "late");
  ASSERT_EQ(decode_.try_admit(late), DecodeAdmissionResult::ADMITTED);
  EXPECT_FALSE(decode_.decode_schedule(late, "other"));
  active->state().pd_prefill_uid = "prefill";
  bool leased = false;
  ASSERT_TRUE(decode_.release_reservation("req", "reservation", true, &leased));
  ASSERT_TRUE(leased);
  EXPECT_FALSE(decode_.retire_link(link, &reason));
  EXPECT_EQ(reason, "unsafe-kv-lease");
  decode_.release_expired_kv_leases_for_test(absl::Now() + absl::Hours(2));
  EXPECT_TRUE(decode_.retire_link(link, &reason)) << reason;
  ASSERT_EQ(shutdown.wait_for(std::chrono::seconds(3)),
            std::future_status::ready);
  shutdown.get();
  link.set_adjacency_generation(3);
  EXPECT_FALSE(decode_.link_instance(link));
  std::promise<bool> reply;
  decode_.link_instance_async(link, [&](bool ok) { reply.set_value(ok); });
  auto result = reply.get_future();
  ASSERT_EQ(result.wait_for(std::chrono::seconds(3)),
            std::future_status::ready);
  EXPECT_FALSE(result.get());
}

TEST_F(ReservationTest, InvalidLinkTopologyKeepsTheActiveSession) {
  int opens = 0;
  int closes = 0;
  engine_.on_link_cluster = [&] { ++opens; };
  engine_.on_unlink_cluster = [&] { ++closes; };
  auto link = single_rank_link("prefill");
  ASSERT_TRUE(decode_.link_instance(link));

  auto invalid = link;
  invalid.clear_addrs();
  EXPECT_FALSE(decode_.link_instance(invalid));
  invalid = link;
  invalid.set_dp_size(2);
  EXPECT_FALSE(decode_.link_instance(invalid));
  invalid = link;
  invalid.set_kv_split_size(2);
  EXPECT_FALSE(decode_.link_instance(invalid));
  invalid = link;
  invalid.set_ports(0, 65536);
  EXPECT_FALSE(decode_.link_instance(invalid));

  EXPECT_TRUE(decode_.link_instance(link));
  EXPECT_EQ(opens, 1);
  EXPECT_EQ(closes, 0);
  link.set_ports(0, 9001);
  EXPECT_TRUE(decode_.link_instance(link));
  EXPECT_EQ(opens, 2);
  EXPECT_EQ(closes, 1);
}

TEST_F(ReservationTest, RetireLinkRetriesIncompleteRankRollback) {
  auto link = single_rank_link("prefill");
  link.set_coordinator_epoch(4);
  link.set_adjacency_generation(1);
  int closed = 0;
  engine_.on_unlink_cluster = [&] { ++closed; };
  engine_.link_result = false;
  engine_.unlink_result = false;
  EXPECT_FALSE(decode_.link_instance(link));
  EXPECT_EQ(closed, 1);
  engine_.link_result = true;
  EXPECT_FALSE(decode_.link_instance(link));
  EXPECT_EQ(closed, 2);
  auto retire = link;
  retire.set_adjacency_generation(2);
  std::string reason;
  EXPECT_FALSE(decode_.retire_link(retire, &reason));
  EXPECT_EQ(reason, "physical-unlink-failed");
  EXPECT_EQ(closed, 3);
  engine_.unlink_result = true;
  EXPECT_TRUE(decode_.retire_link(retire, &reason));
  EXPECT_TRUE(decode_.retire_link(retire, &reason));
  EXPECT_EQ(closed, 4);
  EXPECT_FALSE(decode_.link_instance(link));
}

TEST_F(ReservationTest, RetireLinkDrainsOnlyOneEdgeAndFencesLateRpcs) {
  auto link = single_rank_link("prefill");
  link.set_coordinator_epoch(4);
  link.set_adjacency_generation(1);
  ASSERT_TRUE(decode_.link_instance(link));
  int closed = 0;
  engine_.on_unlink_cluster = [&] { ++closed; };
  auto first = reserve();
  std::string reason;
  EXPECT_FALSE(decode_.retire_link(link, &reason));
  EXPECT_EQ(reason, "active-graph");
  auto retire = link;
  retire.set_adjacency_generation(2);
  EXPECT_FALSE(decode_.retire_link(retire, &reason));
  EXPECT_EQ(reason, "requests-in-flight");
  EXPECT_EQ(closed, 0);
  EXPECT_FALSE(decode_.link_instance(link));
  auto blocked = make_request({11, 12}, "blocked");
  ASSERT_EQ(decode_.try_admit(blocked), DecodeAdmissionResult::ADMITTED);
  EXPECT_FALSE(decode_.decode_schedule(blocked, "prefill"));
  auto other = make_request({11, 12}, "other");
  other->state().pd_reservation_id = "other_reservation";
  ASSERT_EQ(decode_.try_admit(other), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(decode_.decode_schedule(other, "other_prefill"));
  ASSERT_TRUE(decode_.release_reservation("req", "reservation"));
  EXPECT_TRUE(decode_.retire_link(retire, &reason));
  EXPECT_TRUE(reason.empty());
  EXPECT_TRUE(decode_.retire_link(retire));
  EXPECT_EQ(closed, 1);
  EXPECT_FALSE(decode_.link_instance(link));
  link.set_adjacency_generation(3);
  ASSERT_TRUE(decode_.link_instance(link));
  EXPECT_FALSE(decode_.retire_link(retire, &reason));
  EXPECT_EQ(reason, "stale-graph");
  EXPECT_EQ(closed, 1);
  EXPECT_TRUE(decode_.release_reservation("other", "other_reservation"));
  auto next = make_request({11, 12}, "next");
  next->state().pd_reservation_id = "next_reservation";
  ASSERT_EQ(decode_.try_admit(next), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(decode_.decode_schedule(next, "prefill"));
  EXPECT_TRUE(decode_.release_reservation("next", "next_reservation"));
}

TEST_F(ReservationTest, RetireLinkReportsOutstandingPushLease) {
  auto request = reserve();
  request->state().pd_prefill_uid = "prefill";
  bool leased = false;
  ASSERT_TRUE(decode_.release_reservation("req", "reservation", true, &leased));
  ASSERT_TRUE(leased);
  proto::InstanceClusterInfo retire;
  retire.set_coordinator_epoch(1);
  retire.set_adjacency_generation(1);
  retire.set_instance_name("prefill");
  std::string reason;
  EXPECT_FALSE(decode_.retire_link(retire, &reason));
  EXPECT_EQ(reason, "unsafe-kv-lease");
  retire.set_instance_name("other");
  EXPECT_TRUE(decode_.retire_link(retire, &reason));
  EXPECT_TRUE(reason.empty());
}

TEST_F(ReservationTest, UnlinkLeasesAllWaitingReservations) {
  auto options = make_mtp_decode_options();
  TestDisaggPDScheduler decode(&engine_, options);
  auto request = make_request({1, 2, 3, 4, 5, 6, 7, 8}, "req");
  request->state().pd_reservation_id = "reservation";
  ASSERT_EQ(decode.try_admit(request), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(decode.decode_schedule(request, "prefill"));
  BlockManager* embedding = request->sequences()[0]
                                ->kv_state()
                                .blocks(BlockType::EMBEDDING)[0]
                                .manager();
  ASSERT_EQ(embedding->num_used_blocks(), 1u);
  const int32_t previous_lease_seconds =
      DisaggPDConfig::get_instance().kv_unsafe_lease_seconds();
  DisaggPDConfig::get_instance().kv_unsafe_lease_seconds(1);
  ScopeGuard restore_lease([previous_lease_seconds] {
    DisaggPDConfig::get_instance().kv_unsafe_lease_seconds(
        previous_lease_seconds);
  });
  // Without per-request marks, unlink conservatively leases every waiting
  // reservation of the removed Prefill instance.
  ASSERT_TRUE(decode.unlink_instance("prefill", {}, {}, {}, 1, 1));
  EXPECT_TRUE(decode.reservations_empty());
  EXPECT_EQ(embedding->num_used_blocks(), 1u);

  std::this_thread::sleep_for(std::chrono::milliseconds(1100));
  decode.release_expired_kv_leases_for_test();
  EXPECT_EQ(embedding->num_used_blocks(), 0u);
}

TEST_F(ReservationTest, PullUnlinkDropsWaitingReservationWithoutLease) {
  // PULL waiting reservations have no writer yet (Decode pulls only after
  // FirstGeneration consumes them), so unlink must not park their blocks.
  auto options = make_mtp_decode_options();
  options.kv_cache_transfer_mode("PULL");
  TestDisaggPDScheduler decode(&engine_, options);
  auto request = make_request({1, 2, 3, 4, 5, 6, 7, 8}, "req");
  request->state().pd_reservation_id = "reservation";
  ASSERT_EQ(decode.try_admit(request), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(decode.decode_schedule(request, "prefill"));
  BlockManager* embedding = request->sequences()[0]
                                ->kv_state()
                                .blocks(BlockType::EMBEDDING)[0]
                                .manager();
  ASSERT_EQ(embedding->num_used_blocks(), 1u);
  ASSERT_TRUE(decode.unlink_instance("prefill", {}, {}, {}, 1, 1));
  EXPECT_TRUE(decode.reservations_empty());
  decode.report_queues();
  auto* leases =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"pd_kv_lease", "0"});
  ASSERT_NE(leases, nullptr);
  EXPECT_DOUBLE_EQ(leases->get_value(), 0.0);
  // No lease holds the blocks; dropping the test's own reference returns them
  // to the pool immediately.
  request.reset();
  EXPECT_EQ(embedding->num_used_blocks(), 0u);
}

TEST_F(ReservationTest,
       PrefillDownReclaimsWaitingReservationsInPushAndPullModes) {
  // PUSH mode: peer down moves waiting reservations into kv_unsafe_leases_
  // without touching other peers or already handed-off requests, then frees
  // blocks once the unsafe lease expires.
  {
    auto options = make_mtp_decode_options(/*dp_size=*/2);
    options.kv_cache_transfer_mode("PUSH");
    TestDisaggPDScheduler decode(&engine_, options);

    auto waiting_a = make_request({1, 2, 3, 4, 5, 6, 7, 8}, "wait-a");
    waiting_a->state().pd_reservation_id = "resv-a";
    waiting_a->state().pd_prefill_uid = "prefill-a";
    waiting_a->state().pd_prefill_incarnation = "inc-a1";
    ASSERT_EQ(decode.try_admit(waiting_a), DecodeAdmissionResult::ADMITTED);
    ASSERT_TRUE(decode.decode_schedule(waiting_a, "prefill-a", "inc-a1"));

    auto handed_off_a = make_request({1, 2, 3, 4}, "handoff-a");
    handed_off_a->state().pd_reservation_id = "resv-handoff";
    ASSERT_EQ(decode.try_admit(handed_off_a), DecodeAdmissionResult::ADMITTED);
    ASSERT_TRUE(decode.decode_schedule(handed_off_a, "prefill-a", "inc-a1"));
    ASSERT_TRUE(decode.decode_recv_first_generation(
        /*req_id=*/"handoff-a",
        /*token_id=*/42,
        /*has_logprob=*/false,
        /*logprob=*/0.0f,
        /*time_to_first_token_latency_seconds=*/0.1,
        /*upstream_elapsed_seconds=*/0.0,
        {},
        {},
        /*kv_cache_transfer_mode=*/"PUSH",
        {},
        {},
        {},
        /*src_dp_size=*/1,
        /*src_dp_rank=*/0,
        /*prefill_text_withheld=*/false,
        torch::tensor(/*values=*/{1.0f})));

    auto waiting_b = make_request({9, 10, 11, 12}, "wait-b");
    waiting_b->state().pd_reservation_id = "resv-b";
    ASSERT_EQ(decode.try_admit(waiting_b), DecodeAdmissionResult::ADMITTED);
    ASSERT_TRUE(decode.decode_schedule(waiting_b, "prefill-b", "inc-b1"));

    const int32_t previous_lease_seconds =
        DisaggPDConfig::get_instance().kv_unsafe_lease_seconds();
    DisaggPDConfig::get_instance().kv_unsafe_lease_seconds(1);
    ScopeGuard restore_lease([previous_lease_seconds] {
      DisaggPDConfig::get_instance().kv_unsafe_lease_seconds(
          previous_lease_seconds);
    });

    decode.on_prefill_instance_down("prefill-a", "inc-a1");
    // waiting_a is leased (blocks held temporarily), while waiting_b and
    // handed_off_a remain intact.
    EXPECT_FALSE(decode.release_reservation("wait-a", "resv-a"));
    // The original writer can still deliver an UNSAFE release after peer loss.
    bool leased = false;
    bool retired = false;
    EXPECT_FALSE(decode.release_reservation(
        "wait-a", "resv-a", true, &leased, &retired, /*retain_proof=*/true));
    EXPECT_TRUE(leased);
    EXPECT_TRUE(retired);
    EXPECT_FALSE(decode.retire_pd_reservation(
        "prefill-a", "inc-a1", "wait-a", "resv-a"));
    EXPECT_GE(waiting_a->sequences()[0]->last_block_id(BlockType::EMBEDDING),
              0);
    EXPECT_GE(handed_off_a->sequences()[0]->last_block_id(BlockType::EMBEDDING),
              0);
    EXPECT_GE(waiting_b->sequences()[0]->last_block_id(BlockType::EMBEDDING),
              0);

    // Late AddNewRequests from the retired incarnation is rejected immediately.
    auto stale_late = make_request({1, 2, 3, 4}, "late-a");
    stale_late->state().pd_reservation_id = "resv-late";
    ASSERT_EQ(decode.try_admit(stale_late), DecodeAdmissionResult::ADMITTED);
    EXPECT_FALSE(decode.decode_schedule(stale_late, "prefill-a", "inc-a1"));
    EXPECT_EQ(stale_late->sequences()[0]->last_block_id(BlockType::EMBEDDING),
              -1);

    decode.release_expired_kv_leases_for_test(absl::Now() + absl::Seconds(2));
    EXPECT_TRUE(decode.retire_pd_reservation(
        "prefill-a", "inc-a1", "wait-a", "resv-a"));
    EXPECT_EQ(waiting_a->sequences()[0]->last_block_id(BlockType::EMBEDDING),
              -1);
    EXPECT_EQ(waiting_a->sequences()[0]->kv_state().num_blocks(BlockType::KV),
              0u);

    // Clean up remaining live requests.
    EXPECT_TRUE(decode.release_reservation("wait-b", "resv-b"));
    std::shared_ptr<Request> queued;
    ASSERT_TRUE(decode.pop_decode_request_for_test(&queued));
    queued->reset();
    EXPECT_TRUE(decode.reservations_empty());
    EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
              (std::vector<size_t>{0, 0}));
  }

  // PULL mode: explicit incarnation down frees blocks immediately outside the
  // lock and retires the old incarnation, whereas a delayed unidentified down
  // event (empty incarnation_id) must NOT wipe out an active restarted peer's
  // existing reservation or block its subsequent admissions.
  {
    auto options = make_mtp_decode_options(/*dp_size=*/2);
    options.kv_cache_transfer_mode("PULL");
    TestDisaggPDScheduler decode(&engine_, options);

    auto waiting_pull = make_request({1, 2, 3, 4, 5, 6, 7, 8}, "wait-pull");
    waiting_pull->state().pd_reservation_id = "resv-pull";
    ASSERT_EQ(decode.try_admit(waiting_pull), DecodeAdmissionResult::ADMITTED);
    ASSERT_TRUE(decode.decode_schedule(
        waiting_pull, "prefill-pull", "inc-pull-1", /*revision=*/10));
    EXPECT_GT(waiting_pull->sequences()[0]->kv_state().num_blocks(
                  /*type=*/BlockType::KV),
              0u);

    decode.on_prefill_instance_down(/*instance_name=*/"prefill-pull",
                                    /*incarnation_id=*/"inc-pull-1",
                                    /*revision=*/11);
    EXPECT_TRUE(decode.reservations_empty());
    EXPECT_EQ(waiting_pull->sequences()[0]->kv_state().num_blocks(
                  /*type=*/BlockType::KV),
              0u);
    EXPECT_EQ(waiting_pull->sequences()[0]->last_block_id(BlockType::EMBEDDING),
              -1);
    EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
              (std::vector<size_t>{0, 0}));

    // Retired incarnation is rejected; a fresh incarnation from the restarted
    // peer is accepted.
    auto stale = make_request({1, 2, 3, 4}, "stale-pull");
    stale->state().pd_reservation_id = "resv-stale";
    ASSERT_EQ(decode.try_admit(stale), DecodeAdmissionResult::ADMITTED);
    EXPECT_FALSE(decode.decode_schedule(
        stale, "prefill-pull", "inc-pull-1", /*revision=*/10));
    EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
              (std::vector<size_t>{0, 0}));

    auto fresh = make_request({1, 2, 3, 4}, "fresh-pull");
    fresh->state().pd_reservation_id = "resv-fresh";
    ASSERT_EQ(decode.try_admit(fresh), DecodeAdmissionResult::ADMITTED);
    EXPECT_TRUE(decode.decode_schedule(
        fresh, "prefill-pull", "inc-pull-2", /*revision=*/20));

    // A delayed unidentified down event after the peer restarted to inc-pull-2
    // (both without a resolver and when the resolver confirms inc-pull-2 owns
    // the registration) must preserve inc-pull-2's existing waiting
    // reservation so it can still complete FirstGeneration and admit new work.
    decode.on_prefill_instance_down("prefill-pull", /*incarnation_id=*/"");
    EXPECT_FALSE(decode.reservations_empty());
    EXPECT_GE(fresh->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);

    bool resolver_called = false;
    decode.set_prefill_registration_resolver_for_test(
        [&](const std::string& name) -> PrefillLookupResult {
          resolver_called = (name == "prefill-pull");
          return {PrefillLookupStatus::kFound, {"inc-pull-2", 20}};
        });
    decode.on_prefill_instance_down("prefill-pull", /*incarnation_id=*/"");
    EXPECT_TRUE(resolver_called);
    EXPECT_FALSE(decode.reservations_empty());
    EXPECT_TRUE(decode.decode_recv_first_generation(
        "fresh-pull",
        /*token_id=*/11,
        /*has_logprob=*/false,
        /*logprob=*/0.0f,
        /*time_to_first_token_latency_seconds=*/0.01,
        /*upstream_elapsed_seconds=*/0.01,
        /*top_tokens=*/{},
        /*top_logprobs=*/{},
        /*kv_cache_transfer_mode=*/"PUSH",
        /*src_cluster_ids=*/{},
        /*src_addrs=*/{},
        /*source_mappings=*/{},
        /*src_dp_size=*/1,
        /*src_dp_rank=*/0,
        /*prefill_text_withheld=*/false,
        torch::tensor({1.0f})));
    std::shared_ptr<Request> handed_off;
    ASSERT_TRUE(decode.pop_decode_request_for_test(&handed_off));
    EXPECT_EQ(handed_off->request_id(), "fresh-pull");
    handed_off->reset();

    // Subsequent requests from inc-pull-2 are still admitted; when etcd
    // confirms the registration is genuinely absent (kNotFound), an
    // unidentified down event reclaims waiting reservations.
    auto after_unidentified_down =
        make_request({1, 2, 3, 4}, "fresh-after-down");
    after_unidentified_down->state().pd_reservation_id = "resv-fresh-2";
    ASSERT_EQ(decode.try_admit(after_unidentified_down),
              DecodeAdmissionResult::ADMITTED);
    EXPECT_TRUE(decode.decode_schedule(after_unidentified_down,
                                       "prefill-pull",
                                       "inc-pull-2",
                                       /*revision=*/20));
    decode.set_prefill_registration_resolver_for_test(
        [](const std::string&) -> PrefillLookupResult {
          return {PrefillLookupStatus::kNotFound, {}};
        });
    decode.on_prefill_instance_down("prefill-pull", /*incarnation_id=*/"");
    EXPECT_TRUE(decode.reservations_empty());
    EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
              (std::vector<size_t>{0, 0}));
  }
}

TEST_F(ReservationTest, PrefillRestartNewIncarnationReclaimsStaleReservations) {
  auto options = make_mtp_decode_options(/*dp_size=*/2);
  options.kv_cache_transfer_mode("PULL");
  TestDisaggPDScheduler decode(&engine_, options);

  // 1) Initial seed_only snapshot initializes an unseen peer without retiring
  // anything, and must never supersede a live incarnation already observed.
  decode.on_prefill_instance_up(/*instance_name=*/"prefill-seeded",
                                /*incarnation_id=*/"inc-seed",
                                /*registration_revision=*/5,
                                /*seed_only=*/true);
  auto live_first = make_request({1, 2, 3, 4}, "req-live-first");
  live_first->state().pd_reservation_id = "resv-live-first";
  ASSERT_EQ(decode.try_admit(live_first), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(decode.decode_schedule(
      live_first, "prefill-race", "inc-live-2", /*revision=*/20));
  // Stale startup snapshot arrives after live inc-live-2 is already active.
  decode.on_prefill_instance_up("prefill-race",
                                "inc-stale-1",
                                /*registration_revision=*/10,
                                /*seed_only=*/true);
  EXPECT_GE(live_first->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);

  // 2) Out-of-order unseen old process A arriving AFTER new process B (via
  // PUT or AddNewRequests, both with an older revision and with revision=0
  // verified against etcd) must NOT reclaim B's reservation or retire B.
  decode.on_prefill_instance_up("prefill-race",
                                "inc-unseen-old-rev",
                                /*registration_revision=*/10);
  auto stale_rpc_rev = make_request({5, 6, 7, 8}, "req-stale-old-rev");
  stale_rpc_rev->state().pd_reservation_id = "resv-stale-old-rev";
  ASSERT_EQ(decode.try_admit(stale_rpc_rev), DecodeAdmissionResult::ADMITTED);
  EXPECT_FALSE(decode.decode_schedule(
      stale_rpc_rev, "prefill-race", "inc-unseen-old-rev-2", /*revision=*/12));
  EXPECT_EQ(stale_rpc_rev->sequences()[0]->last_block_id(BlockType::EMBEDDING),
            -1);
  // B's reservation is still intact and B is not retired.
  EXPECT_GE(live_first->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);

  // Without revision on the stale peer, Decode verifies authoritative
  // ownership in etcd and rejects old A while preserving B.
  decode.set_prefill_registration_resolver_for_test(
      [](const std::string& name) -> PrefillLookupResult {
        if (name == "prefill-race") {
          return {PrefillLookupStatus::kFound, {"inc-live-2", 20}};
        }
        return {PrefillLookupStatus::kUnavailable, {}};
      });
  decode.on_prefill_instance_up("prefill-race",
                                "inc-unseen-old-norev",
                                /*registration_revision=*/0);
  auto stale_rpc_norev = make_request({5, 6, 7, 8}, "req-stale-norev");
  stale_rpc_norev->state().pd_reservation_id = "resv-stale-norev";
  ASSERT_EQ(decode.try_admit(stale_rpc_norev), DecodeAdmissionResult::ADMITTED);
  EXPECT_FALSE(decode.decode_schedule(
      stale_rpc_norev,
      /*prefill_instance_name=*/"prefill-race",
      /*prefill_incarnation_id=*/"inc-unseen-old-norev-2",
      /*revision=*/0));
  EXPECT_GE(live_first->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);
  auto live_second = make_request({5, 6, 7, 8}, "req-live-second");
  live_second->state().pd_reservation_id = "resv-live-second";
  ASSERT_EQ(decode.try_admit(live_second), DecodeAdmissionResult::ADMITTED);
  EXPECT_TRUE(decode.decode_schedule(
      live_second, "prefill-race", "inc-live-2", /*revision=*/20));
  EXPECT_TRUE(decode.release_reservation("req-live-first", "resv-live-first"));
  EXPECT_TRUE(
      decode.release_reservation("req-live-second", "resv-live-second"));
  decode.set_prefill_registration_resolver_for_test(nullptr);

  // 3) Verified same-name restart with strictly higher etcd revision reclaims
  // old-incarnation waiting reservations and retires the old incarnation.
  auto old_req = make_request({1, 2, 3, 4, 5, 6, 7, 8}, "req-old");
  old_req->state().pd_reservation_id = "resv-old";
  ASSERT_EQ(decode.try_admit(old_req), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(
      decode.decode_schedule(old_req, "prefill-a", "inc-1", /*revision=*/10));

  // Duplicate up / link for the same incarnation must not reclaim anything.
  decode.on_prefill_instance_up("prefill-a", "inc-1", /*revision=*/10);
  ASSERT_TRUE(decode.link_instance(
      "prefill-a", {1}, {"127.0.0.1"}, {9000}, 1, 1, "inc-1", /*revision=*/10));
  EXPECT_FALSE(decode.reservations_empty());
  EXPECT_GE(old_req->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);

  // Higher-revision restart reclaims inc-1 and retires it.
  ASSERT_TRUE(decode.link_instance(
      "prefill-a", {1}, {"127.0.0.1"}, {9000}, 1, 1, "inc-2", /*revision=*/20));
  EXPECT_TRUE(decode.reservations_empty());
  EXPECT_EQ(old_req->sequences()[0]->last_block_id(BlockType::EMBEDDING), -1);
  EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0, 0}));

  // Stale up notification for retired incarnation is ignored.
  decode.on_prefill_instance_up("prefill-a", "inc-1", /*revision=*/10);
  auto new_req = make_request({1, 2, 3, 4}, "req-new");
  new_req->state().pd_reservation_id = "resv-new";
  ASSERT_EQ(decode.try_admit(new_req), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(
      decode.decode_schedule(new_req, "prefill-a", "inc-2", /*revision=*/20));

  // Fast restart observed directly on AddNewRequests (higher revision before
  // etcd watch or LinkInstance) also reclaims prior incarnation's waiting
  // reservations.
  auto faster_req = make_request({5, 6, 7, 8}, "req-faster");
  faster_req->state().pd_reservation_id = "resv-faster";
  ASSERT_EQ(decode.try_admit(faster_req), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(decode.decode_schedule(
      faster_req, "prefill-a", "inc-3", /*revision=*/30));
  EXPECT_EQ(new_req->sequences()[0]->last_block_id(BlockType::EMBEDDING), -1);
  EXPECT_GE(faster_req->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);

  // 4) Watch disconnect resync reconciles peers missing from the new snapshot
  // without touching peers registered after `snapshot_revision`.
  auto newer_peer_req = make_request({1, 2, 3, 4}, "req-newer-peer");
  newer_peer_req->state().pd_reservation_id = "resv-newer-peer";
  ASSERT_EQ(decode.try_admit(newer_peer_req), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(decode.decode_schedule(
      newer_peer_req, "prefill-newer", "inc-n1", /*revision=*/50));
  decode.reconcile_prefill_instances(/*live_peers=*/{},
                                     /*snapshot_revision=*/40);
  EXPECT_EQ(faster_req->sequences()[0]->last_block_id(BlockType::EMBEDDING),
            -1);
  EXPECT_GE(newer_peer_req->sequences()[0]->last_block_id(BlockType::EMBEDDING),
            0);

  EXPECT_TRUE(decode.release_reservation(/*req_id=*/"req-newer-peer",
                                         /*reservation_id=*/"resv-newer-peer"));
  EXPECT_TRUE(decode.reservations_empty());
  EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0, 0}));
}

TEST_F(ReservationTest, WaitingReservationTtlExpiresAndPreventsLateHandoff) {
  const int32_t previous_ttl =
      DisaggPDConfig::get_instance().pd_reservation_ttl_seconds();
  const int32_t previous_lease =
      DisaggPDConfig::get_instance().kv_unsafe_lease_seconds();
  ScopeGuard restore_config([previous_ttl, previous_lease] {
    DisaggPDConfig::get_instance().pd_reservation_ttl_seconds(previous_ttl);
    DisaggPDConfig::get_instance().kv_unsafe_lease_seconds(previous_lease);
  });

  // PULL mode: TTL=10s keeps fresh reservations alive, then frees immediately
  // once expired and blocks late FirstGeneration. TTL=0 disables expiration.
  {
    DisaggPDConfig::get_instance().pd_reservation_ttl_seconds(10);
    auto options = make_mtp_decode_options(/*dp_size=*/2);
    options.kv_cache_transfer_mode("PULL");
    TestDisaggPDScheduler decode(&engine_, options);

    const absl::Time reserved_at = absl::Now();
    auto req = make_request({1, 2, 3, 4, 5, 6, 7, 8}, "req");
    req->state().pd_reservation_id = "ttl-pull";
    ASSERT_EQ(decode.try_admit(req), DecodeAdmissionResult::ADMITTED);
    ASSERT_TRUE(decode.decode_schedule(req, "prefill", "inc-1", /*rev=*/10));

    // Sweep at +9.5s sets the 1s throttle gate to +10.5s.
    decode.release_expired_waiting_reservations_for_test(
        reserved_at + absl::Milliseconds(9500));
    EXPECT_FALSE(decode.reservations_empty());
    EXPECT_GE(req->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);

    // A call within the 1s throttle window returns immediately on the lock-free
    // fast path without scanning waiting_reservation_meta_.
    decode.release_expired_waiting_reservations_for_test(
        reserved_at + absl::Milliseconds(10200));
    EXPECT_FALSE(decode.reservations_empty());

    decode.release_expired_waiting_reservations_for_test(reserved_at +
                                                         absl::Seconds(11));
    EXPECT_TRUE(decode.reservations_empty());
    EXPECT_EQ(req->sequences()[0]->last_block_id(BlockType::EMBEDDING), -1);
    EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
              (std::vector<size_t>{0, 0}));
    EXPECT_FALSE(recv_first_generation(&decode, torch::tensor({1.0f})));

    // TTL=0 disables expiration in PULL mode.
    DisaggPDConfig::get_instance().pd_reservation_ttl_seconds(0);
    auto persistent = make_request({1, 2, 3, 4}, "keep");
    persistent->state().pd_reservation_id = "ttl-disabled";
    ASSERT_EQ(decode.try_admit(persistent), DecodeAdmissionResult::ADMITTED);
    ASSERT_TRUE(
        decode.decode_schedule(persistent, "prefill", "inc-1", /*rev=*/10));
    decode.release_expired_waiting_reservations_for_test(reserved_at +
                                                         absl::Hours(24));
    EXPECT_FALSE(decode.reservations_empty());
    EXPECT_TRUE(decode.release_reservation("keep", "ttl-disabled"));
    EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
              (std::vector<size_t>{0, 0}));
  }

  // PUSH mode: proactive wall-clock TTL must NOT reclaim waiting reservations
  // of a live Prefill, because the sender could still issue RDMA writes into
  // reused physical blocks.
  {
    DisaggPDConfig::get_instance().pd_reservation_ttl_seconds(10);
    DisaggPDConfig::get_instance().kv_unsafe_lease_seconds(1);
    auto options = make_mtp_decode_options(/*dp_size=*/2);
    options.kv_cache_transfer_mode("PUSH");
    TestDisaggPDScheduler decode(&engine_, options);

    const absl::Time reserved_at = absl::Now();
    auto req = make_request({1, 2, 3, 4, 5, 6, 7, 8}, "req");
    req->state().pd_reservation_id = "ttl-push";
    ASSERT_EQ(decode.try_admit(req), DecodeAdmissionResult::ADMITTED);
    ASSERT_TRUE(decode.decode_schedule(req, "prefill", "inc-1", /*rev=*/10));

    decode.release_expired_waiting_reservations_for_test(reserved_at +
                                                         absl::Hours(1));
    decode.release_expired_kv_leases_for_test(reserved_at + absl::Hours(2));
    // Reservation and physical blocks remain intact for the live PUSH sender.
    EXPECT_FALSE(decode.reservations_empty());
    EXPECT_GE(req->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);
    EXPECT_TRUE(recv_first_generation(&decode, torch::tensor({1.0f})));
    std::shared_ptr<Request> queued;
    ASSERT_TRUE(decode.pop_decode_request_for_test(&queued));
    queued->reset();
    EXPECT_TRUE(decode.reservations_empty());
    EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
              (std::vector<size_t>{0, 0}));
  }
}

TEST_F(ReservationTest, PrefillDestructionReleasesQueuedReservations) {
  auto remote = reserve();
  ASSERT_FALSE(decode_.reservations_empty());
  {
    FakeEngine prefill_engine(/*num_blocks=*/16, /*block_size=*/2);
    auto options = make_options();
    options.enable_schedule_overlap(false);
    TestDisaggPDScheduler prefill(&prefill_engine, options);
    auto local = accepted();
    prefill.admit_prefill(local);
    // Unlinking a Decode peer on a PREFILL instance must not pollute Decode's
    // retired Prefill incarnation map.
    ASSERT_TRUE(prefill.unlink_instance("decode-1", {}, {}, {}, 1, 1, "dec-1"));
    EXPECT_TRUE(prefill.retired_incarnations_empty());
    // Destroy Prefill scheduler before step() runs the queued request.
  }
  EXPECT_EQ(service_.released.load(), 1);
  EXPECT_TRUE(decode_.reservations_empty());
  EXPECT_EQ(remote->sequences()[0]->last_block_id(BlockType::EMBEDDING), -1);
  EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0, 0}));
}

TEST_F(ReservationTest, ReleaseBeforeLateAllocationPreventsReservation) {
  EXPECT_FALSE(decode_.release_reservation("late", "expired-reservation"));
  auto expired = make_request({1, 2, 3, 4, 5, 6, 7, 8}, "late");
  expired->state().pd_reservation_id = "expired-reservation";
  ASSERT_EQ(decode_.try_admit(expired), DecodeAdmissionResult::ADMITTED);
  EXPECT_FALSE(decode_.decode_schedule(expired, "prefill"));
  EXPECT_TRUE(decode_.reservations_empty());
  EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0, 0}));

  reserve("late", "fresh-reservation");
  EXPECT_TRUE(decode_.release_reservation("late", "fresh-reservation"));
  auto replayed = make_request({1, 2, 3, 4, 5, 6, 7, 8}, "late");
  replayed->state().pd_reservation_id = "fresh-reservation";
  ASSERT_EQ(decode_.try_admit(replayed), DecodeAdmissionResult::ADMITTED);
  EXPECT_FALSE(decode_.decode_schedule(replayed, "prefill"));
  EXPECT_TRUE(decode_.reservations_empty());
  EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0, 0}));
}

TEST_F(ReservationTest, RepeatedLateAllocationsRemainCancelled) {
  auto released = reserve(/*id=*/"late", /*identity=*/"released-reservation");
  const Request& released_request = *released;
  EXPECT_EQ(released_request.state().pd_reservation_id, "released-reservation");
  ASSERT_TRUE(
      decode_.release_reservation(released_request.request_id(),
                                  released_request.state().pd_reservation_id));

  for (int32_t attempt = 0; attempt < 2; ++attempt) {
    SCOPED_TRACE(attempt);
    auto replayed = make_request(/*prompt_token_ids=*/{1, 2, 3, 4, 5, 6, 7, 8},
                                 /*req_id=*/"late");
    replayed->state().pd_reservation_id =
        released_request.state().pd_reservation_id;
    ASSERT_EQ(decode_.try_admit(replayed), DecodeAdmissionResult::ADMITTED);
    EXPECT_FALSE(
        decode_.decode_schedule(replayed, /*prefill_instance_name=*/"prefill"));
    EXPECT_TRUE(decode_.reservations_empty());
    EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
              (std::vector<size_t>{0, 0}));
    EXPECT_EQ(first_cache_size(*engine_.block_manager_pool()), 0u);
  }

  reserve(/*id=*/"late", /*identity=*/"fresh-reservation");
  EXPECT_TRUE(
      decode_.release_reservation(/*req_id=*/"late",
                                  /*reservation_id=*/"fresh-reservation"));
}

TEST_F(ReservationTest, UnlinkClearsOnlyMatchingReservationMetrics) {
  auto first = reserve();
  auto other = make_request({11, 12}, "other");
  other->state().pd_reservation_id = "other_reservation";
  ASSERT_EQ(decode_.try_admit(other), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(decode_.decode_schedule(other, "other_prefill"));
  decode_.report_queues();
  auto* reservations =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"pd_reservation", "0"});
  ASSERT_NE(reservations, nullptr);
  EXPECT_DOUBLE_EQ(reservations->get_value(), 2.0);
  EXPECT_TRUE(decode_.unlink_instance("prefill", {}, {}, {}, 1, 1));
  decode_.report_queues();
  EXPECT_DOUBLE_EQ(reservations->get_value(), 1.0);
  EXPECT_FALSE(decode_.release_reservation("req", "reservation"));
  // An unlinked waiting request must not block retries while still alive.
  auto replacement = reserve(/*id=*/"req", /*identity=*/"replacement");
  EXPECT_GE(first->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);
  EXPECT_FALSE(decode_.release_reservation("req", "reservation"));
  EXPECT_GE(replacement->sequences()[0]->last_block_id(BlockType::EMBEDDING),
            0);
  EXPECT_TRUE(decode_.release_reservation("req", "replacement"));
  engine_.block_manager_pool()->deallocate(first.get());
  EXPECT_TRUE(decode_.release_reservation("other", "other_reservation"));
  decode_.report_queues();
  EXPECT_DOUBLE_EQ(reservations->get_value(), 0.0);
}

TEST_F(ReservationTest, ReleasePreventsLateHandoff) {
  auto request = reserve();
  decode_.report_queues();
  auto* reservations =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"pd_reservation", "0"});
  ASSERT_NE(reservations, nullptr);
  EXPECT_DOUBLE_EQ(reservations->get_value(), 1.0);
  EXPECT_TRUE(decode_.release_reservation("req", "reservation"));
  decode_.report_queues();
  EXPECT_DOUBLE_EQ(reservations->get_value(), 0.0);
  EXPECT_FALSE(recv_first_generation(&decode_, torch::tensor({1.0f})));
  std::shared_ptr<Request> queued;
  EXPECT_FALSE(decode_.pop_decode_request_for_test(&queued));
  EXPECT_TRUE(decode_.reservations_empty());
}

class HandoffLogLevelTest : public ReservationTest,
                            public ::testing::WithParamInterface<int> {};

TEST(DisaggPDSchedulerTest, PrefillHandoffHonorsVerbosityAtOneSecond) {
  const auto previous = google::SetVLOGLevel("disagg_pd_scheduler", 0);
  ScopeGuard restore(
      [previous] { google::SetVLOGLevel("disagg_pd_scheduler", previous); });
  for (int32_t level : {0, 1, 2}) {
    SCOPED_TRACE(level);
    google::SetVLOGLevel("disagg_pd_scheduler", level);
    EXPECT_EQ(should_log_prefill_handoff(/*outcome_level=*/2, 999'999),
              level >= 2);
    EXPECT_EQ(should_log_prefill_handoff(/*outcome_level=*/2, 1'000'000),
              level >= 1);
    EXPECT_EQ(should_log_prefill_handoff(/*outcome_level=*/1, 999'999),
              level >= 1);
  }
}

TEST_P(HandoffLogLevelTest, RecordsOneDecodeOutcomePerAttempt) {
  const int level = GetParam();
  const auto previous = google::SetVLOGLevel("disagg_pd_scheduler", level);
  ScopeGuard restore(
      [previous] { google::SetVLOGLevel("disagg_pd_scheduler", previous); });
  TerminalLogSink sink;
  reserve();
  proto::RequestObservationContext context;
  context.mutable_correlation()->set_request_uid("uid-1");
  context.mutable_correlation()->set_attempt_seq(7);
  const auto receive = [&] {
    return recv_first_generation(&decode_,
                                 torch::tensor({1.0f}),
                                 0,
                                 0.1,
                                 0.0,
                                 "PUSH",
                                 "rpc-1",
                                 &context);
  };
  EXPECT_TRUE(receive());
  EXPECT_FALSE(receive());
  const std::string log = sink.messages();
  for (const std::string outcome :
       {"succeeded reason=none", "failed reason=missing_reservation"}) {
    const std::string marker =
        "event=pd_handoff phase=decode_first_generation result=" + outcome;
    const size_t offset = log.find(marker);
    if (level == 0) {
      EXPECT_EQ(offset, std::string::npos);
    } else {
      ASSERT_NE(offset, std::string::npos) << log;
      EXPECT_EQ(log.find(marker, offset + 1), std::string::npos);
      const auto line = log.substr(offset, log.find('\n', offset) - offset);
      EXPECT_NE(line.find("request_id=req"), std::string::npos);
      EXPECT_NE(line.find("rpc_attempt_id=rpc-1"), std::string::npos);
      EXPECT_NE(line.find("request_uid=uid-1 attempt_seq=7"),
                std::string::npos);
      EXPECT_NE(line.find("transfer_mode=PUSH"), std::string::npos);
      EXPECT_NE(line.find("elapsed_us="), std::string::npos);
      const bool enqueued = outcome == "succeeded reason=none";
      EXPECT_EQ(line.find(" prepare_us=") != std::string::npos, enqueued);
      EXPECT_EQ(line.find(" enqueue_us=") != std::string::npos, enqueued);
    }
  }
  std::shared_ptr<Request> queued;
  ASSERT_TRUE(decode_.pop_decode_request_for_test(&queued));
  queued->sequences()[0]->reset();
}

INSTANTIATE_TEST_SUITE_P(Verbosity,
                         HandoffLogLevelTest,
                         testing::Values(0, 1, 2));

// Decode already has an execution rank after reservation. Its scheduler load
// must remain observable even though Prefill load-aware routing is disabled.
TEST_F(ReservationTest, DecodeLedgerObservesHandoffAndCancellation) {
  auto request = reserve();
  const int32_t rank = request->sequences().front()->dp_rank();
  ASSERT_GE(rank, 0);
  ASSERT_LT(rank, 2);
  request->state().output_func = [](const RequestOutput&) { return true; };
  ASSERT_TRUE(recv_first_generation(&decode_, torch::tensor({1.0f})));

  // The real policy consumes ingress, tracks waiting, then selects this rank.
  // No device forward is submitted; clearing the Batch retires its block refs.
  auto batches = decode_.prepare();
  ASSERT_EQ(batches.size(), 2u);
  ASSERT_FALSE(batches[rank].empty());
  const auto running = decode_.get_dp_request_load_snapshot();
  EXPECT_EQ(running.waiting, (std::vector<uint64_t>{0, 0}));
  EXPECT_EQ(running.running[rank], 1u);
  EXPECT_EQ(running.running[1 - rank], 0u);
  ASSERT_TRUE(running.load_changes.has_value());
  EXPECT_EQ(running.load_changes->first_sequence, 1u);
  EXPECT_EQ(running.load_changes->last_sequence, 2u);
  batches.clear();

  proto::CancelRequestRequest cancellation;
  cancellation.set_req_id(request->request_id());
  cancellation.set_service_req_id(request->service_request_id());
  cancellation.set_source_xservice_addr(request->source_xservice_addr());
  ASSERT_EQ(decode_.cancel_request(cancellation),
            proto::CancelRequestResponse::ACCEPTED);
  decode_.step(absl::ZeroDuration());
  decode_.wait_responses();
  EXPECT_TRUE(request->has_terminal_outcome());
  const auto stopped = decode_.get_dp_request_load_snapshot(2);
  EXPECT_EQ(stopped.waiting, (std::vector<uint64_t>{0, 0}));
  EXPECT_EQ(stopped.running, (std::vector<uint64_t>{0, 0}));
  ASSERT_TRUE(stopped.load_changes.has_value());
  EXPECT_EQ(stopped.load_changes->first_sequence, 3u);
  EXPECT_EQ(stopped.load_changes->last_sequence, 3u);
  // An idle scheduler pass must not invent another load mutation.
  decode_.step(absl::ZeroDuration());
  const auto idle = decode_.get_dp_request_load_snapshot(3);
  ASSERT_TRUE(idle.load_changes.has_value());
  EXPECT_EQ(idle.load_changes->first_sequence, 0u);
  EXPECT_EQ(idle.load_changes->last_sequence, 3u);
}

TEST_F(ReservationTest, HandoffPreventsReleaseOfRunningResources) {
  auto request = reserve();
  EXPECT_TRUE(recv_first_generation(&decode_, torch::tensor({1.0f})));
  decode_.report_queues();
  auto* reservations =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"pd_reservation", "0"});
  auto* ingress =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"ingress", "0"});
  ASSERT_NE(reservations, nullptr);
  ASSERT_NE(ingress, nullptr);
  EXPECT_DOUBLE_EQ(reservations->get_value(), 0.0);
  EXPECT_DOUBLE_EQ(ingress->get_value(), 1.0);
  EXPECT_FALSE(decode_.release_reservation("req", "reservation"));
  EXPECT_GE(request->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);
  std::shared_ptr<Request> queued;
  ASSERT_TRUE(decode_.pop_decode_request_for_test(&queued));
  EXPECT_EQ(queued, request);
  EXPECT_TRUE(decode_.reservations_empty());
  queued->sequences()[0]->reset();
}

TEST(DisaggPDSchedulerTest, FullFirstGenerationQueueRollsBackOnlyTarget) {
  auto* queue_failures = MULTI_COUNTER_xllm_pd_handoff_attempts_total.get_stats(
      {"decode_first_generation", "failed", "decode_queue_full"});
  auto* successes = MULTI_COUNTER_xllm_pd_handoff_attempts_total.get_stats(
      {"decode_first_generation", "succeeded", "none"});
  auto* enqueue_latency =
      MULTI_HISTOGRAM_xllm_pd_handoff_latency_microseconds.get_stats(
          {"decode_enqueue"});
  ASSERT_NE(queue_failures, nullptr);
  ASSERT_NE(successes, nullptr);
  ASSERT_NE(enqueue_latency, nullptr);
  const double queue_failures_before = queue_failures->get_value();
  const double successes_before = successes->get_value();
  const int64_t enqueue_samples_before = enqueue_latency->count();
  int32_t& queue_capacity =
      SchedulerConfig::get_instance().request_queue_size();
  const int32_t previous_capacity = queue_capacity;
  ScopeGuard restore_capacity([&] { queue_capacity = previous_capacity; });
  queue_capacity = 1;

  FakeEngine engine(/*num_blocks=*/16,
                    /*block_size=*/2,
                    /*num_speculative_tokens=*/1);
  auto options = make_mtp_decode_options();
  TestDisaggPDScheduler decode(&engine, options);
  auto blocker = make_request({11, 12, 13, 14}, "blocker");
  ASSERT_EQ(decode.try_admit(blocker), DecodeAdmissionResult::ADMITTED);
  decode.admit_prefill(blocker);
  decode.report_queues();
  auto* ingress =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"ingress", "0"});
  ASSERT_NE(ingress, nullptr);
  ASSERT_DOUBLE_EQ(ingress->get_value(), 1.0);
  auto* pool = engine.block_manager_pool();
  const auto used_with_blocker = pool->num_used_blocks();
  const int32_t blocker_embedding =
      blocker->sequences()[0]->last_block_id(BlockType::EMBEDDING);

  auto request = make_request({1, 2, 3, 4});
  request->state().pd_reservation_id = "reservation";
  ASSERT_EQ(decode.try_admit(request), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(decode.decode_schedule(request, "prefill"));
  EXPECT_FALSE(decode.reservations_empty());
  proto::CancelRequestRequest cancellation;
  cancellation.set_req_id(request->request_id());
  cancellation.set_service_req_id(request->service_request_id());
  cancellation.set_source_xservice_addr(request->source_xservice_addr());
  EXPECT_EQ(decode.cancel_request(cancellation),
            proto::CancelRequestResponse::NOT_READY);

  EXPECT_FALSE(recv_first_generation(&decode, torch::tensor({1.0f})));
  EXPECT_TRUE(decode.reservations_empty());
  EXPECT_EQ(decode.cancel_request(cancellation),
            proto::CancelRequestResponse::NOT_FOUND);
  EXPECT_EQ(request->sequences()[0]->last_block_id(BlockType::EMBEDDING), -1);
  EXPECT_EQ(request->sequences()[0]->kv_state().num_blocks(BlockType::KV), 0u);
  // Restored prompt KV may remain in the evictable prefix cache.
  EXPECT_EQ(pool->num_used_blocks(), used_with_blocker);
  EXPECT_EQ(blocker->sequences()[0]->last_block_id(BlockType::EMBEDDING),
            blocker_embedding);
  std::shared_ptr<Request> queued;
  ASSERT_TRUE(decode.pop_decode_request_for_test(&queued));
  EXPECT_EQ(queued, blocker);
  EXPECT_FALSE(decode.pop_decode_request_for_test(&queued));

  auto retry = make_request({1, 2, 3, 4});
  retry->state().pd_reservation_id = "reservation";
  ASSERT_EQ(decode.try_admit(retry), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(decode.decode_schedule(retry, "prefill"));
  EXPECT_TRUE(recv_first_generation(&decode, torch::tensor({1.0f})));
  EXPECT_TRUE(decode.reservations_empty());
  ASSERT_TRUE(decode.pop_decode_request_for_test(&queued));
  EXPECT_EQ(queued, retry);
  pool->deallocate(retry.get());
  pool->deallocate(blocker.get());
  EXPECT_EQ(pool->num_used_blocks(), (std::vector<size_t>{0}));
  EXPECT_DOUBLE_EQ(queue_failures->get_value(), queue_failures_before + 1);
  EXPECT_DOUBLE_EQ(successes->get_value(), successes_before + 1);
  EXPECT_EQ(enqueue_latency->count(), enqueue_samples_before + 2);
}

TEST(DisaggPDSchedulerTest, CancelledOfflineWaitersRetireWithOnlineBacklog) {
  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/2);
  RateLimiter limiter;
  TestDisaggPDScheduler scheduler(&engine, make_options());
  // Leave the online head waiting: this boundary must not need to pop an
  // online request, nor admit a live offline request to Decode.
  scheduler.enqueue_dispatch(make_request({1, 2}, "online-head"));
  auto keep_first = make_request({1, 2}, "offline-first");
  keep_first->state().scheduler_param.offline = true;
  scheduler.enqueue_dispatch(std::move(keep_first));

  auto cancelled = std::make_shared<std::atomic<size_t>>(0);
  const auto callback = [cancelled](const RequestOutput& output) {
    if (output.status.has_value() &&
        output.status->code() == StatusCode::CANCELLED) {
      cancelled->fetch_add(1);
    }
    return true;
  };
  const auto make_cancel_candidate = [&](const char* id) {
    auto request = make_request({1, 2},
                                id,
                                /*num_sequences=*/1,
                                "x-request-id",
                                "x-request-time",
                                /*observation=*/nullptr,
                                &limiter);
    request->state().scheduler_param.offline = true;
    request->state().output_func = callback;
    return request;
  };
  ASSERT_FALSE(limiter.is_limited());
  auto early = make_cancel_candidate("cancelled-before-publication");
  // The first wake could already be consumed while prefetch still owns the
  // request. Publication must re-arm the signal.
  early->set_prefill_cancel_signal(std::make_shared<std::atomic<bool>>(true));
  EXPECT_FALSE(scheduler.sweep_offline_dispatch_for_test());
  scheduler.enqueue_dispatch(std::move(early));
  EXPECT_TRUE(scheduler.sweep_offline_dispatch_for_test());

  ASSERT_FALSE(limiter.is_limited());
  auto late = make_cancel_candidate("cancelled-after-publication");
  late->state().prefill_attempt_seq = 1;
  ASSERT_TRUE(scheduler.add_request(late));
  late.reset();
  proto::CancelRequestRequest cancel;
  cancel.set_service_req_id("service-req");
  cancel.set_source_xservice_addr("service-source");
  cancel.set_prefill_attempt_seq(1);
  ASSERT_EQ(scheduler.cancel_request(cancel),
            proto::CancelRequestResponse::ACCEPTED);

  auto keep_last = make_request({1, 2}, "offline-last");
  keep_last->state().scheduler_param.offline = true;
  scheduler.enqueue_dispatch(std::move(keep_last));
  EXPECT_TRUE(scheduler.sweep_offline_dispatch_for_test());
  scheduler.wait_responses();
  EXPECT_EQ(cancelled->load(), 2u);
  EXPECT_EQ(limiter.get_num_concurrent_requests(), 0);
  EXPECT_EQ(scheduler.dispatch_waiting(), 3u);
  auto first = scheduler.pop_offline_dispatch_waiter();
  auto last = scheduler.pop_offline_dispatch_waiter();
  ASSERT_NE(first, nullptr);
  ASSERT_NE(last, nullptr);
  EXPECT_EQ(first->request_id(), "offline-first");
  EXPECT_EQ(last->request_id(), "offline-last");
  EXPECT_EQ(scheduler.pop_offline_dispatch_waiter(), nullptr);
}

class PrefillCancellationRoleTest
    : public testing::TestWithParam<InstanceRole::RoleType> {};

TEST_P(PrefillCancellationRoleTest, PrefillCancellationIsAttemptScoped) {
  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/2);
  auto options = make_options();
  options.instance_role(GetParam());
  TestDisaggPDScheduler scheduler(&engine, options);
  using Cancellation = proto::CancelRequestResponse;
  proto::CancelRequestRequest cancel;
  cancel.set_service_req_id("service-req");
  cancel.set_source_xservice_addr("service-source");
  cancel.set_prefill_attempt_seq(0);
  ASSERT_EQ(scheduler.cancel_request(cancel), Cancellation::ACCEPTED);

  // Validation still wins when the same request was cancelled before arrival.
  auto oversized = make_request(std::vector<int32_t>(34, 1), "oversized");
  oversized->state().prefill_attempt_seq = 0;
  std::optional<StatusCode> invalid_status;
  oversized->state().output_func =
      [&invalid_status](const RequestOutput& output) {
        invalid_status = output.status->code();
        return true;
      };
  ASSERT_TRUE(scheduler.add_request(oversized));
  scheduler.wait_responses();
  EXPECT_EQ(invalid_status, StatusCode::INVALID_ARGUMENT);

  auto first = make_request({1, 2}, "old-engine-id");
  first->state().prefill_attempt_seq = 0;
  std::optional<StatusCode> status;
  first->state().output_func = [&status](const RequestOutput& output) {
    status = output.status->code();
    return true;
  };
  ASSERT_TRUE(scheduler.add_request(first));
  scheduler.wait_responses();
  EXPECT_EQ(status, StatusCode::CANCELLED);
  EXPECT_TRUE(first->cancelled());
  EXPECT_TRUE(first->state().timing->snapshot().pd_local);

  auto replacement = make_request({1, 2}, "new-engine-id");
  replacement->state().prefill_attempt_seq = 1;
  replacement->state().output_func = [](const RequestOutput&) { return true; };
  ASSERT_TRUE(scheduler.add_request(replacement));
  // A late duplicate from attempt zero must not cancel its replacement.
  ASSERT_EQ(scheduler.cancel_request(cancel), Cancellation::ACCEPTED);
  EXPECT_FALSE(replacement->cancelled());
  cancel.set_prefill_attempt_seq(1);
  ASSERT_EQ(scheduler.cancel_request(cancel), Cancellation::ACCEPTED);
  EXPECT_TRUE(replacement->cancelled());
}

INSTANTIATE_TEST_SUITE_P(PrefillSender,
                         PrefillCancellationRoleTest,
                         testing::Values(InstanceRole::PREFILL,
                                         InstanceRole::MIX));

TEST(DisaggPDSchedulerTest, CancelAfterHandoffUsesSchedulerAndOneTerminal) {
  using Response = proto::CancelRequestResponse;
  FakeEngine engine(/*num_blocks=*/16,
                    /*block_size=*/2,
                    /*num_speculative_tokens=*/1);
  auto options = make_mtp_decode_options();
  TestDisaggPDScheduler decode(&engine, options);
  auto request = make_request({1, 2, 3, 4, 5, 6, 7, 8});
  ASSERT_EQ(decode.try_admit(request), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(decode.decode_schedule(request, "prefill"));
  std::atomic<int32_t> callbacks{0};
  request->state().output_func = [&callbacks](const RequestOutput& output) {
    EXPECT_EQ(output.status->code(), StatusCode::CANCELLED);
    ++callbacks;
    return true;
  };
  proto::CancelRequestRequest cancellation;
  EXPECT_EQ(decode.cancel_request(cancellation), Response::INVALID_ARGUMENT);
  cancellation.set_req_id(request->request_id());
  cancellation.set_service_req_id(request->service_request_id());
  cancellation.set_source_xservice_addr("wrong-service");
  EXPECT_EQ(decode.cancel_request(cancellation), Response::NOT_FOUND);
  cancellation.set_source_xservice_addr(request->source_xservice_addr());
  EXPECT_EQ(decode.cancel_request(cancellation), Response::NOT_READY);
  ASSERT_TRUE(recv_first_generation(&decode, torch::tensor({1.0f})));
  ASSERT_TRUE(decode.unlink_instance(/*instance_name=*/"prefill",
                                     /*cluster_ids=*/{},
                                     /*addrs=*/{},
                                     /*ports=*/{},
                                     /*dp_size=*/1,
                                     /*src_kv_split_size=*/1));
  EXPECT_FALSE(decode.release_reservation(/*req_id=*/"req",
                                          /*reservation_id=*/"old-attempt"));
  cancellation.set_service_req_id("wrong-request");
  EXPECT_EQ(decode.cancel_request(cancellation), Response::NOT_FOUND);
  cancellation.set_service_req_id(request->service_request_id());
  auto concurrent_cancellation = std::async(
      std::launch::async, [&] { return decode.cancel_request(cancellation); });
  EXPECT_EQ(decode.cancel_request(cancellation), Response::ACCEPTED);
  EXPECT_EQ(concurrent_cancellation.get(), Response::ACCEPTED);
  EXPECT_EQ(decode.cancel_request(cancellation), Response::ACCEPTED);
  auto cancellation_queue = decode.cancel_queue_for_test();
  auto queued_cancellations = cancellation_queue->take_all();
  ASSERT_EQ(queued_cancellations.size(), 1);
  EXPECT_EQ(queued_cancellations.front(), request);
  cancellation_queue->submit(std::move(queued_cancellations.front()));
  EXPECT_FALSE(request->cancelled());
  EXPECT_GE(request->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);
  decode.step(absl::ZeroDuration());
  decode.wait_responses();
  EXPECT_TRUE(request->cancelled());
  EXPECT_TRUE(request->has_terminal_outcome());
  EXPECT_EQ(callbacks.load(), 1);
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0}));
  EXPECT_EQ(decode.cancel_request(cancellation), Response::ALREADY_FINISHED);
}

TEST_F(ReservationTest, ConcurrentHandoffAndReleaseHaveOneOwner) {
  auto request = reserve();
  std::barrier start(2);
  auto release = std::async(std::launch::async, [&] {
    start.arrive_and_wait();
    return decode_.release_reservation("req", "reservation");
  });
  start.arrive_and_wait();
  const bool handed_off =
      recv_first_generation(&decode_, torch::tensor({1.0f}));
  EXPECT_NE(release.get(), handed_off);
  EXPECT_TRUE(decode_.reservations_empty());
  std::shared_ptr<Request> queued;
  EXPECT_EQ(decode_.pop_decode_request_for_test(&queued), handed_off);
  if (handed_off) {
    queued->sequences()[0]->reset();
  }
  EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0, 0}));
}

TEST_F(ReservationTest, ReleasePreservesValidPrefixOnly) {
  auto* pool = engine_.block_manager_pool();
  auto seed = make_request({1, 2, 3, 4}, "seed");
  auto* seq = seed->sequences()[0].get();
  ASSERT_TRUE(pool->allocate(seq));
  const int32_t dp_rank = seq->dp_rank();
  finish_prefill(seq);
  decode_.cache_prefill_blocks_for_test(seed.get());
  pool->deallocate(seed.get());
  const auto cache_before = pool->num_blocks_in_prefix_cache();
  auto request = make_request({1, 2, 3, 4, 5, 6, 7, 8});
  request->state().pd_reservation_id = "reservation";
  request->sequences()[0]->set_dp_rank(dp_rank);
  ASSERT_EQ(decode_.try_admit(request), DecodeAdmissionResult::ADMITTED);
  ASSERT_EQ(
      request->sequences()[0]->kv_state().prefix_cached_blocks(BlockType::KV),
      2u);
  ASSERT_TRUE(decode_.decode_schedule(request, "prefill"));
  EXPECT_TRUE(decode_.release_reservation("req", "reservation"));
  EXPECT_EQ(pool->num_blocks_in_prefix_cache(), cache_before);
  EXPECT_EQ(pool->num_used_blocks(), (std::vector<size_t>{0, 0}));
  auto probe = make_request({1, 2, 3, 4, 5, 6, 7, 8}, "probe");
  probe->sequences()[0]->set_dp_rank(dp_rank);
  pool->allocate_shared(probe->sequences()[0].get());
  EXPECT_EQ(
      probe->sequences()[0]->kv_state().prefix_cached_blocks(BlockType::KV),
      2u);
  probe->sequences()[0]->reset();
}

TEST_F(ReservationTest, RejectedAllocationRollsBackWithoutReservation) {
  auto* pool = engine_.block_manager_pool();
  const auto free_before = pool->num_free_blocks();
  auto rejected = make_request(std::vector<int32_t>(40, 1));
  EXPECT_NE(decode_.try_admit(rejected), DecodeAdmissionResult::ADMITTED);
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(pool->num_used_blocks(), (std::vector<size_t>{0, 0}));
  EXPECT_EQ(rejected->sequences()[0]->last_block_id(BlockType::EMBEDDING), -1);
  EXPECT_TRUE(decode_.reservations_empty());
  EXPECT_FALSE(decode_.release_reservation("req", "reservation"));
}

TEST_F(ReservationTest, UnacceptedLocalFailureSendsNoRelease) {
  FakeEngine engine(/*num_blocks=*/2, /*block_size=*/2);
  TestDisaggPDScheduler prefill(&engine, make_options());
  auto local = accepted();
  local->state().decode_rpc_address.clear();
  prefill.admit_prefill(local);
  EXPECT_TRUE(prefill.prepare()[0].empty());
  prefill.wait_notifications();
  EXPECT_EQ(service_.calls, 0);
  EXPECT_FALSE(prefill.has_channel(local->request_id()));
}

class ChunkReservationTest : public ReservationTest,
                             public ::testing::WithParamInterface<bool> {};

TEST_P(ChunkReservationTest,
       ChunkFailureReleasesAfterPushWithoutWaitingForOutput) {
  auto remote = reserve();
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  auto options = make_options();
  options.enable_schedule_overlap(GetParam())
      .enable_chunked_prefill(true)
      .max_tokens_per_chunk_for_prefill(2)
      .max_tokens_per_batch(2);
  TestDisaggPDScheduler prefill(&engine, options);
  auto local = accepted();
  prefill.admit_prefill(local);
  folly::Promise<std::vector<KVTransferTaskResult>> push;
  std::promise<void> started;
  auto entered = started.get_future();
  engine.forward = [&](std::vector<Batch>& batch) {
    KVTransferCompletion completion;
    completion.add(push.getSemiFuture(), {local->request_id()});
    started.set_value();
    CHECK(completion.wait().empty());
    batch[0][0]->kv_state().set_kv_cache_tokens_num(2);
    return ForwardOutput{};
  };
  auto step = std::async(std::launch::async,
                         [&] { prefill.step(absl::ZeroDuration()); });
  entered.get();
  EXPECT_EQ(service_.calls, 0);
  EXPECT_FALSE(decode_.reservations_empty());
  EXPECT_GE(remote->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);
  push.setValue(std::vector<KVTransferTaskResult>{});
  step.get();
  auto blocker = make_request(std::vector<int32_t>(12, 99), "blocker");
  ASSERT_TRUE(
      engine.block_manager_pool()->allocate(blocker->sequences()[0].get()));
  EXPECT_TRUE(prefill.prepare()[0].empty());
  prefill.wait_notifications();
  if (!GetParam()) {
    EXPECT_EQ(service_.released, 1);
    EXPECT_TRUE(decode_.reservations_empty());
  } else {
    EXPECT_EQ(service_.released, 0);
    EXPECT_FALSE(decode_.reservations_empty());
    engine.complete_forward = [&](std::vector<Batch>&) {
      EXPECT_EQ(service_.released, 0);
    };
    prefill.step(absl::ZeroDuration());
    EXPECT_TRUE(prefill.prepare()[0].empty());
  }
  prefill.wait_notifications();
  EXPECT_EQ(service_.released, 1);
  EXPECT_TRUE(decode_.reservations_empty());
  EXPECT_EQ(engine_.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0, 0}));
  blocker->sequences()[0]->reset();
}
INSTANTIATE_TEST_SUITE_P(OverlapModes, ChunkReservationTest, ::testing::Bool());

TEST_F(ReservationTest, BudgetFailureReleasesOnlyTarget) {
  auto remote = reserve();
  auto other = reserve("other");
  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/2);
  auto options = make_options();
  options.enable_chunked_prefill(false).max_tokens_per_batch(2);
  TestDisaggPDScheduler prefill(&engine, options);
  auto local = accepted();
  prefill.admit_prefill(local);
  EXPECT_TRUE(prefill.prepare()[0].empty());
  prefill.wait_notifications();
  EXPECT_EQ(service_.released, 1);
  EXPECT_EQ(remote->sequences()[0]->last_block_id(BlockType::EMBEDDING), -1);
  EXPECT_GE(other->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);
  EXPECT_TRUE(decode_.release_reservation("other", "reservation"));
  EXPECT_TRUE(decode_.reservations_empty());
}

TEST_F(ReservationTest, DuplicateAdmissionRollsBackUncomputedResources) {
  auto original = reserve();
  auto duplicate = make_request({11, 12, 13, 14});
  duplicate->state().pd_reservation_id = "duplicate";
  ASSERT_EQ(decode_.try_admit(duplicate), DecodeAdmissionResult::ADMITTED);
  BlockManager* embedding = duplicate->sequences()[0]
                                ->kv_state()
                                .blocks(BlockType::EMBEDDING)[0]
                                .manager();
  const size_t embedding_used = embedding->num_used_blocks();
  EXPECT_FALSE(decode_.decode_schedule(duplicate, "prefill"));
  decode_.report_queues();
  auto* reservations =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"pd_reservation", "0"});
  ASSERT_NE(reservations, nullptr);
  EXPECT_DOUBLE_EQ(reservations->get_value(), 1.0);
  EXPECT_EQ(duplicate->sequences()[0]->last_block_id(BlockType::EMBEDDING), -1);
  EXPECT_EQ(embedding->num_used_blocks(), embedding_used - 1);
  EXPECT_EQ(engine_.block_manager_pool()->num_blocks_in_prefix_cache(),
            (std::vector<size_t>{0, 0}));
  EXPECT_GE(original->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);
  EXPECT_TRUE(decode_.release_reservation("req", "reservation"));

  // Handoff removes the waiting entry but must still reject the active ID.
  auto handed_off = reserve(/*id=*/"req", /*identity=*/"handed-off");
  ASSERT_TRUE(recv_first_generation(&decode_, torch::tensor({1.0f})));
  EXPECT_TRUE(decode_.reservations_empty());
  auto handed_off_duplicate = make_request({11, 12, 13, 14});
  ASSERT_EQ(decode_.try_admit(handed_off_duplicate),
            DecodeAdmissionResult::ADMITTED);
  EXPECT_FALSE(decode_.decode_schedule(handed_off_duplicate, "prefill"));
  EXPECT_GE(handed_off->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);
  EXPECT_FALSE(decode_.release_reservation("req", "reservation"));

  // An expired cancellation entry must not reject a new request with that ID.
  std::shared_ptr<Request> queued;
  ASSERT_TRUE(decode_.pop_decode_request_for_test(&queued));
  EXPECT_EQ(queued, handed_off);
  engine_.block_manager_pool()->deallocate(queued.get());
  queued.reset();
  handed_off.reset();
  auto retry = reserve(/*id=*/"req", /*identity=*/"retry");
  EXPECT_GE(retry->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);
  EXPECT_TRUE(decode_.release_reservation("req", "retry"));
}
TEST(DisaggPDSchedulerTest, MtpExhaustionRollsBackKvReservation) {
  FakeEngine engine(/*num_blocks=*/8,
                    /*block_size=*/2,
                    /*num_speculative_tokens=*/1,
                    /*dp_size=*/1,
                    /*embedding_blocks=*/2);
  TestDisaggPDScheduler decode(&engine, make_mtp_decode_options());
  auto original = make_request({1, 2, 3, 4});
  original->state().pd_reservation_id = "reservation";
  ASSERT_EQ(decode.try_admit(original), DecodeAdmissionResult::ADMITTED);
  ASSERT_TRUE(decode.decode_schedule(original, "prefill"));
  auto* pool = engine.block_manager_pool();
  const auto free_before = pool->num_free_blocks();
  auto rejected = make_request({11, 12, 13, 14}, "rejected");
  EXPECT_NE(decode.try_admit(rejected), DecodeAdmissionResult::ADMITTED);
  EXPECT_EQ(rejected->sequences()[0]->last_block_id(BlockType::EMBEDDING), -1);
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(pool->num_used_blocks()[0], 2u);
  EXPECT_EQ(first_cache_size(*pool), 0u);
  EXPECT_FALSE(decode.release_reservation("rejected", "reservation"));
  EXPECT_TRUE(decode.release_reservation("req", "reservation"));
  EXPECT_TRUE(decode.reservations_empty());
  EXPECT_EQ(pool->num_used_blocks()[0], 0u);
}

namespace {
void check_prefill_response_completes_before_decode_handoff(
    bool enable_service_routing,
    bool prefill_text_withheld,
    bool block_unrelated_response = false) {
  auto previous_perf_model = perf_model::get_perf_model();
  ScopeGuard restore_perf_model(
      [&] { perf_model::set_perf_model(previous_perf_model); });
  FirstGenerationOrderService service;
  auto received = service.received();
  brpc::Server server;
  ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);
  const std::string address =
      "127.0.0.1:" + std::to_string(server.listen_address().port);
  brpc::Channel channel;
  ASSERT_EQ(channel.Init(address.c_str(), nullptr), 0);
  proto::DisaggPDService_Stub stub(&channel);

  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/2);
  set_metrics_model(engine);
  auto options = make_options();
  options.enable_chunked_prefill(false).kv_cache_transfer_mode("PUSH");
  TestDisaggPDScheduler prefill(&engine, options);
  if (enable_service_routing) {
    prefill.enable_batched_responses();
  }
  auto request = make_request({11, 12}, "first-token-order");
  request->state().stream = true;
  if (prefill_text_withheld) {
    request->state().stopping_checker.set_stop_sequences({{7, 8}});
  }
  service.on_handoff_ =
      [prefill_text_withheld](const proto::DisaggGenerationsRequests& gens) {
        ASSERT_EQ(gens.multi_gens_size(), 1);
        ASSERT_EQ(gens.multi_gens(0).tokens_size(), 1);
        ASSERT_TRUE(gens.multi_gens(0).has_confirmed_upstream_output_tokens());
        EXPECT_EQ(gens.multi_gens(0).confirmed_upstream_output_tokens(), 1u);
        EXPECT_EQ(gens.multi_gens(0).tokens(0).prefill_text_withheld(),
                  prefill_text_withheld);
      };
  std::atomic<bool> first_token_observed{false};
  std::promise<void> response_started;
  auto started = response_started.get_future();
  std::promise<void> release_response;
  auto released = release_response.get_future().share();
  auto observe_output = [&response_started,
                         &first_token_observed,
                         released,
                         prefill_text_withheld](const RequestOutput& output) {
    first_token_observed =
        output.outputs.size() == 1 &&
        output.outputs[0].text == (prefill_text_withheld ? "" : "999") &&
        output.outputs[0].token_ids == std::vector<int32_t>{999};
    response_started.set_value();
    released.wait();
    return true;
  };
  request->state().output_func =
      [observe_output, enable_service_routing](const RequestOutput& output) {
        EXPECT_FALSE(enable_service_routing);
        return observe_output(output);
      };
  request->state().outputs_func =
      [observe_output,
       enable_service_routing](const std::vector<RequestOutput>& outputs) {
        EXPECT_TRUE(enable_service_routing);
        EXPECT_EQ(outputs.size(), 1u);
        if (outputs.size() != 1u) {
          return std::vector<bool>(outputs.size(), false);
        }
        return std::vector<bool>{observe_output(outputs[0])};
      };
  engine.forward = [](std::vector<Batch>& batch) {
    EXPECT_EQ(batch.size(), 1u);
    if (batch.size() != 1u) {
      return ForwardOutput{};
    }
    EXPECT_EQ(batch[0].size(), 1u);
    if (batch[0].size() != 1u) {
      return ForwardOutput{};
    }
    Sequence* sequence = batch[0][0];
    finish_prefill(sequence);
    sequence->first_token() = RemoteToken{.token_id = 999};
    return ForwardOutput{};
  };
  std::promise<void> release_unrelated;
  if (block_unrelated_response) {
    auto unrelated = make_request({21, 22}, "unrelated-output");
    unrelated->state().stream = true;
    unrelated->state().response_thread_id = 0;
    request->state().response_thread_id = 1;
    finish_prefill(unrelated->sequences()[0].get());
    auto started_unrelated = std::make_shared<std::promise<void>>();
    auto unrelated_started = started_unrelated->get_future();
    unrelated->state().output_func =
        [gate = release_unrelated.get_future().share(),
         started_unrelated](const RequestOutput&) {
          started_unrelated->set_value();
          gate.wait();
          return true;
        };
    prefill.queue_stream_response(std::move(unrelated));
    EXPECT_EQ(unrelated_started.wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
  }

  // Seed admission to isolate response ordering from discovery and KV RPCs.
  // step() drives the real output processor and the scheduler's handoff RPC.
  request->record_token_admission();
  prefill.admit_prefill(request, &stub);
  prefill.step(absl::ZeroDuration());
  EXPECT_EQ(prefill.get_dp_request_load().waiting()[0], 0u);
  EXPECT_EQ(prefill.get_dp_request_load().running()[0], 0u);
  const bool output_started =
      started.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
  EXPECT_TRUE(output_started);
  EXPECT_TRUE(first_token_observed.load());
  if (output_started) {
    const std::future_status before_response_completed =
        received.wait_for(std::chrono::milliseconds(250));
    EXPECT_EQ(before_response_completed, std::future_status::timeout)
        << "Decode received FirstGeneration while the Prefill response "
           "callback "
           "was still blocked; its later output can overtake the first token.";
  }
  release_response.set_value();
  if (output_started) {
    EXPECT_EQ(received.wait_for(std::chrono::seconds(5)),
              std::future_status::ready)
        << "The handoff is waiting on an unrelated response worker";
  }
  release_unrelated.set_value();
  if (output_started) {
    ASSERT_NO_FATAL_FAILURE(prefill.wait_prefill_completion());
  }
  server.Stop(0);
  server.Join();
}
std::shared_ptr<Request> make_overlap_request(std::vector<int32_t> prompt,
                                              const std::string& id,
                                              int32_t max_tokens) {
  RequestSamplingParam sampling;
  SchedulerParam scheduling;
  StoppingChecker stopping;
  stopping.set_max_generated_tokens(max_tokens);
  stopping.set_max_context_len(64);
  stopping.set_ignore_eos(true);
  RequestState state("prompt",
                     std::move(prompt),
                     std::move(sampling),
                     std::move(scheduling),
                     std::move(stopping),
                     /*seq_capacity=*/32,
                     /*n=*/1,
                     /*best_of=*/1,
                     /*logprobs=*/false,
                     /*stream=*/false,
                     /*echo=*/false,
                     /*skip_special_tokens=*/false,
                     /*enable_schedule_overlap=*/true,
                     [](const RequestOutput& /*output*/) { return true; },
                     {});
  return std::make_shared<Request>(id, id, "", std::move(state), "", "");
}

}  // namespace

TEST(DisaggPDSchedulerTest,
     PrefillOverlapDispatchesBeforeCollectingAndHandoff) {
  auto& scheduler_config = SchedulerConfig::get_instance();
  auto& pd_config = DisaggPDConfig::get_instance();
  const SchedulerConfig old_scheduler_config = scheduler_config;
  const DisaggPDConfig old_pd_config = pd_config;
  ScopeGuard restore([&] {
    scheduler_config = old_scheduler_config;
    pd_config = old_pd_config;
  });
  scheduler_config.enable_schedule_overlap(true).enable_chunked_prefill(true);
  ScopedPrefillChunkSize chunk_size(/*chunk_size=*/4);
  pd_config.enable_disagg_pd(true);

  FirstGenerationOrderService service;
  std::promise<void> ack;
  auto ack_gate = ack.get_future().share();
  brpc::Server server;
  ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);
  brpc::Channel channel;
  const std::string address =
      "127.0.0.1:" + std::to_string(server.listen_address().port);
  ASSERT_EQ(channel.Init(address.c_str(), nullptr), 0);
  proto::DisaggPDService_Stub stub(&channel);
  auto received = service.received();
  std::atomic<int32_t> handoffs{0};
  service.on_handoff_ = [&](const proto::DisaggGenerationsRequests& gens) {
    ++handoffs;
    ASSERT_EQ(gens.multi_gens_size(), 1);
    EXPECT_EQ(gens.multi_gens(0).req_id(), "short");
    ASSERT_EQ(gens.multi_gens(0).tokens_size(), 1);
    EXPECT_EQ(gens.multi_gens(0).tokens(0).token_id(), 999);
    ack_gate.wait();
  };

  FakeEngine engine(/*num_blocks=*/32, /*block_size=*/2);
  set_metrics_model(engine);
  auto options = make_options();
  options.enable_schedule_overlap(true)
      .enable_chunked_prefill(true)
      .max_tokens_per_chunk_for_prefill(4);
  std::vector<std::vector<std::string>> dispatched;
  std::vector<std::string> events;
  auto short_request = make_overlap_request({1, 2}, "short", 4);
  auto chunked =
      make_overlap_request({3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, "chunked", 1);
  auto independent = make_overlap_request({13, 14}, "independent", 1);
  std::vector<RawForwardOutput> replies;
  size_t collected = 0;
  engine.forward = [&](std::vector<Batch>& batches) {
    Batch& batch = batches.front();
    ForwardInput input = batch.prepare_forward_input(
        /*num_decoding_tokens=*/1,
        /*min_decoding_bach_size=*/0,
        engine.model_args());
    RawForwardOutput placeholder;
    if (input.sampling_params.sample_idxes.defined()) {
      placeholder.outputs.resize(input.sampling_params.sample_idxes.numel());
    }
    for (auto& sample : placeholder.outputs) {
      sample.tokens.push_back(RawToken{.id = -1});
    }
    batch.process_sample_output(placeholder, /*replace_fake_token=*/false);
    for (auto& sample : placeholder.outputs) {
      sample.tokens.front().id = 999;
    }
    replies.emplace_back(std::move(placeholder));
    auto& ids = dispatched.emplace_back();
    for (const auto* sequence : batch.get_sequences()) {
      ids.push_back(sequence->request_id());
    }
    events.push_back("dispatch");
    return ForwardOutput{};
  };
  engine.complete_forward = [&](std::vector<Batch>& batches) {
    events.push_back("collect");
    batches.front().process_sample_output(replies.at(collected++),
                                          /*replace_fake_token=*/true);
  };

  TestDisaggPDScheduler prefill(&engine, options);
  ScopeGuard release_ack([&] { ack.set_value(); });
  prefill.admit_prefill(short_request, &stub);
  prefill.admit_prefill(chunked, &stub);
  prefill.step(absl::ZeroDuration());
  EXPECT_EQ(short_request->sequences()[0]->num_committed_generated_tokens(),
            0u);
  EXPECT_EQ(events, (std::vector<std::string>{"dispatch"}));
  prefill.admit_prefill(independent, &stub);
  prefill.step(absl::ZeroDuration());
  ASSERT_GE(dispatched.size(), 2u);
  EXPECT_EQ(dispatched[0], (std::vector<std::string>{"short", "chunked"}));
  EXPECT_EQ(dispatched[1],
            (std::vector<std::string>{"chunked", "independent"}));
  EXPECT_EQ(events,
            (std::vector<std::string>{"dispatch", "dispatch", "collect"}));
  ASSERT_EQ(received.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  EXPECT_GT(short_request->sequences()[0]->kv_state().num_blocks(BlockType::KV),
            0u);
  prefill.step(absl::ZeroDuration());
  ASSERT_GE(dispatched.size(), 3u);
  EXPECT_EQ(dispatched[2], (std::vector<std::string>{"chunked"}));
  EXPECT_GT(short_request->sequences()[0]->kv_state().num_blocks(BlockType::KV),
            0u);
  release_ack.dismiss();
  ack.set_value();
  ASSERT_NO_FATAL_FAILURE(prefill.wait_prefill_completion());
  EXPECT_EQ(short_request->sequences()[0]->kv_state().num_blocks(BlockType::KV),
            0u);
  prefill.step(
      absl::ZeroDuration());  // Collect the final chunk on an empty turn.
  ASSERT_NO_FATAL_FAILURE(prefill.wait_prefill_completion());
  EXPECT_EQ(handoffs.load(), 1);
  EXPECT_TRUE(chunked->finished());
  EXPECT_TRUE(independent->finished());
}

TEST(DisaggPDSchedulerTest, PrefillOverlapDefersFailedReservationRelease) {
  auto& scheduler_config = SchedulerConfig::get_instance();
  const SchedulerConfig previous_config = scheduler_config;
  ScopeGuard restore([&] { scheduler_config = previous_config; });
  scheduler_config.enable_schedule_overlap(true).enable_chunked_prefill(true);
  ScopedPrefillChunkSize chunk_size(/*chunk_size=*/4);

  const std::vector<int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  auto decode_options = make_options();
  decode_options.instance_role(InstanceRole::DECODE);
  FakeEngine decode_engine(/*num_blocks=*/32, /*block_size=*/2);
  auto remote = make_request(prompt);
  TestDisaggPDScheduler decode(&decode_engine, decode_options);
  ASSERT_EQ(decode.try_admit(remote), DecodeAdmissionResult::ADMITTED);
  remote->state().pd_reservation_id = "reservation";
  ASSERT_TRUE(decode.decode_schedule(remote, "prefill"));

  ReservationService service(&decode);
  brpc::Server server;
  ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);

  auto local = make_overlap_request(prompt, remote->request_id(), 4);
  local->state().pd_reservation_id = remote->state().pd_reservation_id;
  local->state().decode_rpc_address =
      "127.0.0.1:" + std::to_string(server.listen_address().port);
  std::vector<std::string> events;
  size_t collected = 0;
  FakeEngine engine(/*num_blocks=*/32, /*block_size=*/2);
  set_metrics_model(engine);
  engine.forward = [&](std::vector<Batch>& batches) {
    Batch& batch = batches.front();
    EXPECT_EQ(batch.get_sequences(),
              (std::vector<Sequence*>{local->sequences()[0].get()}));
    batch.prepare_forward_input(/*num_decoding_tokens=*/1,
                                /*min_decoding_bach_size=*/0,
                                engine.model_args());
    batch.process_sample_output(RawForwardOutput{},
                                /*replace_fake_token=*/false);
    events.emplace_back("dispatch");
    return ForwardOutput{};
  };
  engine.complete_forward = [&](std::vector<Batch>& batches) {
    events.emplace_back("collect");
    RawForwardOutput output;
    output.failed_request_ids = {local->request_id()};
    if (++collected == 2) {
      output.unsafe_request_ids = {local->request_id()};
    }
    batches.front().process_sample_output(output, /*replace_fake_token=*/true);
  };

  auto options = make_options();
  options.enable_schedule_overlap(true)
      .enable_chunked_prefill(true)
      .priority_strategy("priority")
      .max_tokens_per_chunk_for_prefill(4);
  TestDisaggPDScheduler prefill(&engine, options);
  prefill.admit_prefill(local);
  prefill.step(absl::ZeroDuration());
  prefill.step(absl::ZeroDuration());
  EXPECT_EQ(events,
            (std::vector<std::string>{"dispatch", "dispatch", "collect"}));
  EXPECT_TRUE(local->error_status().has_value());
  EXPECT_FALSE(local->kv_push_unsafe());
  prefill.wait_notifications();
  EXPECT_EQ(service.calls, 0);
  EXPECT_FALSE(decode.reservations_empty());
  EXPECT_GT(local->sequences()[0]->kv_state().num_blocks(BlockType::KV), 0u);

  prefill.step(absl::ZeroDuration());
  prefill.step(absl::ZeroDuration());
  EXPECT_EQ(
      events,
      (std::vector<std::string>{"dispatch", "dispatch", "collect", "collect"}));
  prefill.wait_prefill_completion();
  prefill.wait_notifications();
  EXPECT_EQ(service.calls, 1);
  EXPECT_EQ(service.unsafe_leased_calls, 1);
  EXPECT_EQ(service.proof_acks, 1);
  EXPECT_TRUE(decode.reservations_empty());
  EXPECT_EQ(local->sequences()[0]->kv_state().num_blocks(BlockType::KV), 0u);
}

TEST(DisaggPDSchedulerTest, PrefillOverlapWaitsForInFlightKvCapacity) {
  auto options = make_options();
  options.enable_schedule_overlap(true).enable_chunked_prefill(false);
  FakeEngine engine(/*num_blocks=*/4, /*block_size=*/2);
  TestDisaggPDScheduler prefill(&engine, options);
  auto first = make_request({1, 2, 3, 4, 5, 6}, "first");
  auto waiting = make_request({7, 8, 9, 10, 11, 12}, "waiting");
  first->state().stopping_checker.set_max_generated_tokens(1);
  waiting->state().stopping_checker.set_max_generated_tokens(1);
  first->state().output_func = waiting->state().output_func =
      [](const RequestOutput& /*output*/) { return true; };
  std::vector<std::string> dispatched;
  engine.forward = [&](std::vector<Batch>& batches) {
    EXPECT_EQ(batches.front().size(), 1);
    dispatched.push_back(batches.front()[0]->request_id());
    return ForwardOutput{};
  };
  engine.complete_forward = [](std::vector<Batch>& batches) {
    finish_prefill(batches.front()[0]);
  };
  prefill.admit_prefill(first);
  prefill.step(absl::ZeroDuration());
  ASSERT_EQ(dispatched, std::vector<std::string>{"first"});
  prefill.admit_prefill(waiting);
  prefill.step(absl::ZeroDuration());  // Can't fit until first is collected.
  EXPECT_EQ(dispatched, std::vector<std::string>{"first"});
  EXPECT_TRUE(first->finished());
  EXPECT_FALSE(waiting->has_terminal_outcome());
  prefill.step(absl::ZeroDuration());
  EXPECT_EQ(dispatched, (std::vector<std::string>{"first", "waiting"}));
  prefill.step(absl::ZeroDuration());
  EXPECT_TRUE(waiting->finished());
}

TEST(DisaggPDSchedulerTest, PrefillResponseCompletesBeforeDecodeHandoff) {
  for (const bool enable_service_routing : {false, true}) {
    for (const bool prefill_text_withheld : {false, true}) {
      check_prefill_response_completes_before_decode_handoff(
          enable_service_routing, prefill_text_withheld);
    }
  }
}

TEST(DisaggPDSchedulerTest, PrefillHandoffDoesNotWaitForUnrelatedResponse) {
  check_prefill_response_completes_before_decode_handoff(
      /*enable_service_routing=*/false,
      /*prefill_text_withheld=*/false,
      /*block_unrelated_response=*/true);
}

TEST(DisaggPDSchedulerTest,
     NativeDescriptorUsesCanonicalGroupedCacheIdentities) {
  auto& disagg = DisaggPDConfig::get_instance();
  auto& parallel = ParallelConfig::get_instance();
  auto& model = ModelConfig::get_instance();
  const DisaggPDConfig previous_disagg = disagg;
  const ParallelConfig previous_parallel = parallel;
  const ModelConfig previous_model = model;
  ScopeGuard restore([&] {
    disagg = previous_disagg;
    parallel = previous_parallel;
    model = previous_model;
  });
  disagg.enable_disagg_pd() = true;
  disagg.kv_cache_transfer_mode() = "PUSH";
  parallel.tp_size() = 2;
  parallel.dp_size() = 1;
  parallel.cp_size() = 1;
  model.backend() = "llm";
  model.model_id() = "grouped-cache-regression";

  FakeEngine engine(/*num_blocks=*/128, /*block_size=*/128);
  BlockManagerPool::Options options;
  options.num_blocks(128)
      .kv_block_size(128)
      .num_speculative_tokens(5)
      .enable_prefix_cache(false);
  options.kv_block_size(128);
  options.block_pools()[BlockType::KV] = 128;
  options.swa_block_size(128).sliding_window_size(128).swa_blocks_per_seq(2);
  options.block_pools()[BlockType::SWA] = 128;
  options.block_pools()[BlockType::EMBEDDING] = 16;
  block_test::TestBlockManagerPool pool(options);
  InstanceInfo info;
  info.name = "127.0.0.1:28104";
  info.type = "PREFILL";
  info.cluster_ids = {0, 1};
  std::string error;
  const auto config =
      collect_native_provider_descriptor_config(info, engine, pool, &error);
  ASSERT_TRUE(config.has_value()) << error;
  EXPECT_EQ(config->cache_groups,
            (std::vector<std::string>{"group:0", "group:1"}));
  EXPECT_TRUE(build_native_provider_descriptor(*config, &error).has_value())
      << error;
}

namespace {

TEST(VlmPDMetadataTest, MissingDeltaConsumesReservationAndReleasesSlots) {
  FakeEngine engine(16, 2, /*num_speculative_tokens=*/1);
  TestDisaggPDScheduler decode(&engine, make_mtp_decode_options());
  auto request = make_request({1, 2, 3, 4});
  request->state().multimodal_metadata_only = true;
  ASSERT_TRUE(
      engine.block_manager_pool()->allocate(request->sequences()[0].get()));
  ASSERT_TRUE(decode.decode_schedule(request, "prefill"));
  ASSERT_FALSE(recv_first_generation(&decode, torch::ones({1, 4})));
  EXPECT_TRUE(decode.reservations_empty());
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks()[0], 0u);
  EXPECT_LT(request->sequences()[0]->last_block_id(BlockType::EMBEDDING), 0);
  EXPECT_FALSE(request->has_terminal_outcome());
  std::shared_ptr<Request> queued;
  EXPECT_FALSE(decode.pop_decode_request_for_test(&queued));
  EXPECT_FALSE(recv_first_generation(&decode, torch::ones({1, 4})));
}

}  // namespace

namespace {
class PositionHandoffChannel final : public google::protobuf::RpcChannel {
 public:
  std::optional<int32_t> delta;
  std::optional<proto::EngineRequestTrace> prefill_trace;
  void CallMethod(const google::protobuf::MethodDescriptor* method,
                  google::protobuf::RpcController*,
                  const google::protobuf::Message* request,
                  google::protobuf::Message* response,
                  google::protobuf::Closure* done) override {
    EXPECT_EQ(method->name(), "FirstGeneration");
    const auto& handoff =
        static_cast<const proto::DisaggGenerationsRequests&>(*request);
    if (handoff.multi_gens(0).has_mrope_position_delta()) {
      delta = handoff.multi_gens(0).mrope_position_delta();
    }
    if (handoff.multi_gens(0).has_prefill_engine_trace()) {
      prefill_trace = handoff.multi_gens(0).prefill_engine_trace();
    }
    static_cast<proto::Status*>(response)->set_ok(true);
    if (done != nullptr) {
      done->Run();
    }
  }
};

TEST(DisaggPDSchedulerTest, CancelDuringPrefillOutputSkipsHandoff) {
  FakeEngine engine(16, 2);
  auto options = make_options();
  options.disable_log_stats(true).kv_cache_transfer_mode("PUSH");
  PositionHandoffChannel channel;
  proto::DisaggPDService_Stub stub(&channel);
  TestDisaggPDScheduler prefill(&engine, options);
  auto request = make_request({1, 2, 3, 4}, "cancel-during-prefill");
  int32_t callbacks = 0;
  request->state().output_func = [&](const RequestOutput& output) {
    ++callbacks;
    if (output.finished_on_prefill_instance) {
      // Cancel after selection, before the queued FirstGeneration continuation.
      request->set_cancel();
    } else {
      EXPECT_TRUE(output.status &&
                  output.status->code() == StatusCode::CANCELLED);
    }
    return true;
  };
  request->sequences()[0]->set_mrope_position_delta(-9);
  prefill.admit_prefill(request, &stub);
  const auto batches = prefill.prepare();
  ASSERT_FALSE(batches[0].empty());
  finish_prefill(request->sequences()[0].get());
  prefill.prefill_send_first_generation();
  prefill.wait_prefill_completion();
  EXPECT_EQ(callbacks, 2);
  EXPECT_FALSE(channel.delta.has_value());
  EXPECT_TRUE(request->has_terminal_outcome());
}

TEST(VlmPDMetadataTest, ProductionFirstGenerationSendsNegativeDelta) {
  FakeEngine engine(16, 2);
  auto options = make_options();
  options.disable_log_stats(true).kv_cache_transfer_mode("PUSH");
  PositionHandoffChannel channel;
  proto::DisaggPDService_Stub stub(&channel);
  TestDisaggPDScheduler prefill(&engine, options);
  proto::RequestObservationContext context;
  context.set_schema_version(1);
  context.set_trace_level(3);
  context.set_return_trace(true);
  context.mutable_correlation()->set_request_uid("handoff-uid");
  auto request =
      make_request({1, 2, 3, 4},
                   "req",
                   /*num_sequences=*/1,
                   "x-request-id",
                   "x-request-time",
                   RequestObservationCollector::resolve(
                       context, nullptr, /*trust_wire_context=*/true));
  request->state().output_func = [](const RequestOutput&) { return true; };
  request->sequences()[0]->set_mrope_position_delta(-9);
  prefill.admit_prefill(request, &stub);
  const auto batches = prefill.prepare();
  ASSERT_FALSE(batches[0].empty());
  // The fake Engine stages the token without reclaim. Seed the known history
  // and inspect the production FirstGeneration payload at the mock channel.
  request->sequences()[0]->record_step(
      {.batch_id = 17, .tokens = 4, .prefill = true});
  finish_prefill(request->sequences()[0].get());
  prefill.prefill_send_first_generation();
  prefill.wait_prefill_completion();
  ASSERT_TRUE(channel.delta.has_value());
  EXPECT_EQ(*channel.delta, -9);
  ASSERT_TRUE(channel.prefill_trace.has_value());
  EXPECT_EQ(channel.prefill_trace->request_uid(), "handoff-uid");
  EXPECT_TRUE(
      channel.prefill_trace->prefill().producer_id().starts_with("prefill:"));
  ASSERT_EQ(channel.prefill_trace->prefill().sequences_size(), 1);
  ASSERT_EQ(channel.prefill_trace->prefill().sequences(0).steps_size(), 1);
  EXPECT_EQ(channel.prefill_trace->prefill().sequences(0).steps(0).batch_id(),
            17u);
}

TEST(DisaggPDSchedulerTest,
     PrefillOverlapHostCachePinsInflightAndGatesOffload) {
  class HierarchyOverlapEngine final : public FakeEngine {
   public:
    HierarchyOverlapEngine() : FakeEngine(16, 2) {}
    HostTransferDispatch transfer_kv_blocks(
        uint32_t,
        const std::vector<BlockTransferInfo>& blocks) override {
      for (const auto& b : blocks) {
        d2h += static_cast<size_t>(b.transfer_type == TransferType::D2H);
        h2g += static_cast<size_t>(b.transfer_type == TransferType::H2G);
      }
      HostTransferDispatch d;
      d.target_count = 1;
      d.replies.emplace_back(
          folly::makeSemiFuture(static_cast<uint32_t>(blocks.size())));
      return d;
    }
    size_t d2h = 0, h2g = 0;
  };

  BlockManagerPool::Options cache_opts;
  cache_opts.num_blocks(16)
      .host_num_blocks(16)
      .kv_block_size(2)
      .dp_size(1)
      .enable_prefix_cache(true)
      .enable_host_offload(true)
      .enable_disagg_pd(true)
      .enable_kvcache_store(true);
  HierarchyOverlapEngine engine;
  set_metrics_model(engine);
  auto pool = std::make_unique<HierarchyBlockManagerPool>(cache_opts);
  HierarchyBlockManagerPool* raw_pool = pool.get();
  engine.replace_block_manager(std::move(pool));
  auto host_evictable = [&]() {
    return raw_pool->host_manager_for_dp(0)
        ->leaf_entries()
        .at(BlockType::KV)
        .leaf->num_evictable_blocks();
  };
  auto opts = make_options();
  opts.enable_schedule_overlap(true)
      .enable_chunked_prefill(true)
      .max_tokens_per_chunk_for_prefill(4);
  TestDisaggPDScheduler prefill(&engine, opts);
  HierarchyCacheCoordinator coordinator(&engine, raw_pool, &prefill);
  prefill.set_hierarchy_cache_coordinator(&coordinator);

  {
    auto seed = make_request({1, 2, 3}, "seed");
    Sequence* seq = seed->sequences()[0].get();
    ASSERT_TRUE(raw_pool->allocate(seq, 3));
    seq->kv_state().set_kv_cache_tokens_num(2);
    seq->kv_state().set_kv_written_tokens_num(2);
    raw_pool->deallocate(seq);
    coordinator.flush_offload();
    ASSERT_EQ(engine.d2h, 1u);
    ASSERT_EQ(engine.h2g, 1u);
    ASSERT_EQ(host_evictable(), 1u);
    raw_pool->BlockManagerPool::reset_prefix_cache();
    engine.d2h = engine.h2g = 0;
  }

  std::vector<size_t> restores, evictable;
  std::vector<RawForwardOutput> replies;
  size_t collected = 0;
  bool fail_next = false;
  engine.forward = [&](std::vector<Batch>& batches) {
    Batch& b = batches.front();
    ForwardInput fi = b.prepare_forward_input(1, 0, engine.model_args());
    b.record_scheduled_token_ranges(fi);
    restores.push_back(fi.input_params.block_copy.host_restore_blocks.size());
    evictable.push_back(host_evictable());
    RawForwardOutput out;
    if (fi.sampling_params.sample_idxes.defined()) {
      out.outputs.resize(fi.sampling_params.sample_idxes.numel());
    }
    for (auto& s : out.outputs) s.tokens.push_back(RawToken{.id = -1});
    b.process_sample_output(out, false);
    for (auto& s : out.outputs) s.tokens.front().id = 99;
    replies.emplace_back(std::move(out));
    return ForwardOutput{};
  };
  engine.complete_forward = [&](std::vector<Batch>& batches) {
    Batch& b = batches.front();
    RawForwardOutput out = std::move(replies.at(collected++));
    if (fail_next) {
      out.failed_request_ids = {b[0]->request_id()};
      fail_next = false;
    }
    b.process_sample_output(out, true);
    b.update_hbm_token_progress();
  };

  // Part 1: Overlapped 2-chunk Prefill with Host restore + failed PUSH.
  auto fail_req =
      make_overlap_request({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, "fail-req", 1);
  prefill.admit_prefill(fail_req);
  prefill.step(absl::ZeroDuration());  // Dispatch Chunk 1 ([1..6], H2D [1,2]).
  EXPECT_EQ(restores, (std::vector<size_t>{1u}));
  EXPECT_EQ(evictable, (std::vector<size_t>{0u}));
  EXPECT_EQ(host_evictable(), 0u);
  EXPECT_EQ(engine.d2h, 0u);

  prefill.step(absl::ZeroDuration());  // Dispatch Chunk 2, collect Chunk 1.
  EXPECT_EQ(restores, (std::vector<size_t>{1u, 0u}));
  EXPECT_EQ(evictable, (std::vector<size_t>{0u, 0u}));
  EXPECT_EQ(host_evictable(), 1u);
  EXPECT_EQ(fail_req->sequences()[0]->kv_state().kv_written_tokens_num(), 6u);
  EXPECT_EQ(engine.d2h, 0u);

  fail_next = true;
  prefill.step(absl::ZeroDuration());  // Collect failed Chunk 2 & retire.
  prefill.step(absl::ZeroDuration());  // Idle flush_offload().
  EXPECT_TRUE(fail_req->error_status().has_value());
  EXPECT_EQ(engine.d2h, 0u);
  EXPECT_EQ(engine.h2g, 0u);

  // Part 2: Successful overlapped Prefill offloads newly written block {7, 8}.
  raw_pool->BlockManagerPool::reset_prefix_cache();
  auto ok_req = make_overlap_request({1, 2, 7, 8}, "ok-req", 1);
  prefill.admit_prefill(ok_req);
  prefill.step(absl::ZeroDuration());
  EXPECT_EQ(restores.back(), 1u);
  EXPECT_EQ(host_evictable(), 0u);
  prefill.step(absl::ZeroDuration());
  prefill.step(absl::ZeroDuration());
  EXPECT_TRUE(ok_req->finished());
  EXPECT_EQ(host_evictable(), 2u);
  EXPECT_EQ(engine.d2h, 1u);
  EXPECT_EQ(engine.h2g, 1u);
}

}  // namespace
}  // namespace xllm
