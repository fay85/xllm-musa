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

#include "core/runtime/xservice_client.h"

#include <brpc/closure_guard.h>
#include <brpc/controller.h>
#include <brpc/server.h>
#include <butil/endpoint.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <etcd/SyncClient.hpp>
#include <etcd/v3/action_constants.hpp>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <shared_mutex>
#include <string>
#include <thread>

#include "core/common/control_plane_status.h"
#include "core/common/etcd_schema.h"
#include "core/framework/request/request_output.h"
#include "core/framework/request/usage.h"
#include "core/util/scope_guard.h"
#include "tests/core/common/etcd_registry_fixture.h"
#include "xllm_service.pb.h"

namespace xllm {
namespace {

using test::FakeRegistry;

InstanceInfo instance() {
  InstanceInfo info;
  info.name = "127.0.0.1:9";
  info.type = "PREFILL";
  return info;
}

TEST(DisaggStreamGenerationProtoTest, RoundTripsRequestMetrics) {
  proto::DisaggStreamGeneration source;
  source.set_publish_usage(true);
  proto::PerRequestMetrics* metrics = source.mutable_metrics();
  metrics->set_queue_time_ms(12.5);
  metrics->set_time_to_first_token_ms(75.25);
  metrics->set_time_to_first_content_token_ms(90.75);
  metrics->set_generation_time_ms(200.5);

  proto::DisaggStreamGeneration decoded;
  ASSERT_TRUE(decoded.ParseFromString(source.SerializeAsString()));
  ASSERT_TRUE(decoded.has_metrics());
  EXPECT_TRUE(decoded.has_publish_usage());
  EXPECT_TRUE(decoded.publish_usage());
  EXPECT_DOUBLE_EQ(decoded.metrics().queue_time_ms(), 12.5);
  EXPECT_DOUBLE_EQ(decoded.metrics().time_to_first_token_ms(), 75.25);
  EXPECT_DOUBLE_EQ(decoded.metrics().time_to_first_content_token_ms(), 90.75);
  EXPECT_DOUBLE_EQ(decoded.metrics().generation_time_ms(), 200.5);
}

std::string registered_incarnation(const FakeRegistry& registry) {
  const std::string key =
      std::string(etcd_schema::kPrefillInstancePrefix) + instance().name;
  etcd::SyncClient reader(registry.address());
  const auto response = reader.get(key);
  if (response.error_code() == etcdv3::ERROR_KEY_NOT_FOUND) {
    return {};
  }
  CHECK(response.is_ok()) << response.error_message();
  CHECK_GT(response.value().lease(), 0);
  const auto lease = reader.leasetimetolive(response.value().lease());
  CHECK(lease.is_ok()) << lease.error_message();
  CHECK_GT(lease.value().ttl(), 0);
  return nlohmann::json::parse(response.value().as_string())
      .at("incarnation_id")
      .get<std::string>();
}

}  // namespace

class XServiceClientTestPeer final {
 public:
  static std::unique_ptr<XServiceClient> make_client() {
    return std::unique_ptr<XServiceClient>(new XServiceClient());
  }

  static bool publish_master(XServiceClient& client, const std::string& addr) {
    if (!client.connect_to_xservice(addr)) {
      return false;
    }
    std::string old_addr;
    {
      std::unique_lock<std::shared_mutex> lock(client.mutex_);
      old_addr = client.master_xservice_addr_;
      client.master_xservice_addr_ = addr;
    }
    if (!old_addr.empty() && old_addr != addr) {
      client.disconnect_xservice(old_addr);
    }
    return true;
  }

  static bool has_channel(XServiceClient& client, const std::string& address) {
    std::shared_lock<std::shared_mutex> lock(client.mutex_);
    return client.xservice_channels_.contains(address);
  }

  static void notify_master_change(XServiceClient& client) {
    std::lock_guard lock(client.kv_event_wait_mutex_);
    client.master_event_ = true;
    client.master_cv_.notify_one();
  }

  static void publish_router(XServiceClient& client,
                             int64_t revision,
                             bool expired = false) {
    std::unique_lock lock(client.mutex_);
    client.service_members_["127.0.0.1:8080"] = revision;
    client.service_members_valid_until_ =
        std::chrono::steady_clock::now() +
        std::chrono::seconds(expired ? 0 : 90);
  }

  static void remove_router(XServiceClient& client) {
    std::unique_lock lock(client.mutex_);
    client.service_members_.erase("127.0.0.1:8080");
  }

  static void reject_master(XServiceClient& client, const std::string& reason) {
    client.note_master_failure("REMOTE_REJECTED", reason, 1);
  }

  static bool with_master(
      XServiceClient& client,
      const std::function<void(xllm_service::proto::XllmRpcService_Stub*)>& fn,
      std::string* addr) {
    return client.with_master_stub(fn, addr);
  }

  // Exercise producer scheduling and shutdown without borrowing device state.
  // The task-only builder is used only as a CPU sample source; production init
  // independently restricts the opt-in timer to concurrent P/D caches.
  static void start_state_producer(
      XServiceClient& client,
      const std::string& model_revision = "model",
      Scheduler* scheduler = nullptr,
      BlockManagerPool* pool = nullptr,
      proto::EngineRole role = proto::ENGINE_ROLE_UNSPECIFIED) {
    proto::ProviderDescriptor descriptor;
    descriptor.mutable_serving()->set_role(role);
    descriptor.set_contract_version(kNativeProviderContractVersion);
    descriptor.mutable_identity()->set_provider_id(
        proto::PROVIDER_ID_XLLM_NATIVE);
    descriptor.mutable_identity()->set_engine_uid("cpu-state-source");
    descriptor.set_profile_digest("profile");
    descriptor.mutable_model()->set_model_revision(model_revision);
    descriptor.mutable_topology()->set_dp(1);
    descriptor.set_task_only(scheduler == nullptr);
    if (scheduler != nullptr && role != proto::ENGINE_ROLE_ENCODER) {
      descriptor.add_capabilities(proto::PROVIDER_CAPABILITY_PER_DP_STATE);
    }
    client.set_scheduler(scheduler);
    client.block_manager_pool_ = pool;
    client.incarnation_id_ = "producer-process";
    client.one_shot_device_count_ = scheduler == nullptr ? 1 : 0;
    client.engine_state_sample_interval_ms_ = 5;
    client.engine_state_publisher_ = std::make_shared<EngineStatePublisher>(
        descriptor, client.incarnation_id_);
    client.provider_descriptor_ = descriptor;
    publish_router(client, 17);
    client.register_done_.store(true);
    client.exited_.store(false);
    client.start_engine_state_sampler();
  }

  static bool kv_authorized(XServiceClient& client,
                            const proto::EngineStateSubscription& scope,
                            bool renewal = false) {
    return client.brpc_watch_.has_live_watch(scope, renewal);
  }

  static bool start_kv_listener(XServiceClient& client, int32_t offset) {
    // No valid listener can be derived from the highest TCP port.
    client.instance_name_ = "127.0.0.1:65535";
    return client.start_kv_transport(offset, true);
  }

  static KVEventPublisher& start_kv(XServiceClient& client) {
    client.start_kv_event_workers();
    return client.kv_publisher_;
  }

  static size_t active_watches(XServiceClient& client) {
    std::lock_guard<bthread::Mutex> lock(client.brpc_watch_.state_watch_mutex_);
    return client.brpc_watch_.active_state_watches_;
  }

  static void set_watch_capacity(XServiceClient& client, size_t capacity) {
    std::lock_guard<bthread::Mutex> lock(client.brpc_watch_.state_watch_mutex_);
    client.brpc_watch_.state_watch_max_subscribers_ = capacity;
  }

  static void expire_watch(XServiceClient& client,
                           const std::string& incarnation) {
    std::lock_guard<bthread::Mutex> lock(client.brpc_watch_.state_watch_mutex_);
    auto& session = client.brpc_watch_.state_watch_sessions_.at(incarnation);
    CHECK(!session->active);
    session->idle_deadline_ms = 1;
  }

  static void dispatch_prefill_watch_event(XServiceClient& client,
                                           const std::string& key_prefix,
                                           bool is_put,
                                           const std::string& raw_key,
                                           const std::string& payload,
                                           const std::string& prev_raw_key,
                                           const std::string& prev_payload,
                                           uint64_t prefix_len,
                                           int64_t event_revision = 0) {
    client.handle_prefill_instance_event(key_prefix,
                                         is_put,
                                         raw_key,
                                         payload,
                                         prev_raw_key,
                                         prev_payload,
                                         prefix_len,
                                         event_revision);
  }
};

namespace {

TEST(XServiceClientStateTest, OptionalKvListenerCannotBlockRegistration) {
  auto client = XServiceClientTestPeer::make_client();
  EXPECT_TRUE(XServiceClientTestPeer::start_kv_listener(*client, -1));
  EXPECT_TRUE(XServiceClientTestPeer::start_kv_listener(*client, 0));
  EXPECT_FALSE(XServiceClientTestPeer::start_kv_listener(*client, 1));
}

TEST(XServiceClientStateTest, SamplesWithoutCoordinatorAndStopsBeforeTeardown) {
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(*client);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(1);
  uint64_t observed_sequence = 0;
  while (std::chrono::steady_clock::now() < deadline && observed_sequence < 3) {
    if (const auto state = client->engine_state_snapshot(); state.has_value()) {
      EXPECT_GE(state->production_sequence(), observed_sequence);
      EXPECT_EQ(state->producer_incarnation(), "producer-process");
      observed_sequence = state->production_sequence();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_GE(observed_sequence, 3u);
  const auto started = std::chrono::steady_clock::now();
  client->stop_background_workers();
  EXPECT_LT(std::chrono::steady_clock::now() - started,
            std::chrono::milliseconds(500));
  EXPECT_FALSE(client->engine_state_snapshot().has_value());
  client->shutdown();
  EXPECT_FALSE(client->engine_state_snapshot().has_value());
}

class PeerLookupServer final : public xllm_service::proto::XllmRpcService {
 public:
  std::promise<uint64_t> first_kv;
  std::atomic<bool> release_kv{false};
  std::atomic<bool> first_kv_done{false};
  std::atomic<int> kv_calls{0};
  std::atomic<int> drain_heartbeats{0};
  std::promise<proto::DisaggStreamGenerations> delivered;

  void Generations(google::protobuf::RpcController*,
                   const proto::DisaggStreamGenerations* request,
                   proto::StatusSet* response,
                   google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    delivered.set_value(*request);
    response->add_all_status()->set_ok(true);
  }

  void Heartbeat(google::protobuf::RpcController*,
                 const xllm_service::proto::HeartbeatRequest* request,
                 xllm_service::proto::Status* response,
                 google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    if (request->name() == "cpu-state-source" &&
        request->incarnation_id() == "producer-process" &&
        request->engine_state().lifecycle() ==
            proto::ENGINE_LIFECYCLE_DRAINING) {
      ++drain_heartbeats;
    }
    response->set_ok(true);
  }

  explicit PeerLookupServer(int error_code = 0) : error_code_(error_code) {}

  bool start() {
    return server_.AddService(this, brpc::SERVER_DOESNT_OWN_SERVICE) == 0 &&
           server_.Start("127.0.0.1:0", nullptr) == 0;
  }

  std::string address() const {
    return butil::endpoint2str(server_.listen_address()).c_str();
  }

  std::future<void> first_call() { return first_call_.get_future(); }

  ~PeerLookupServer() override {
    server_.Stop(0);
    server_.Join();
  }

  void PushKVEvents(google::protobuf::RpcController*,
                    const proto::KVEventBatch* request,
                    xllm_service::proto::Status* response,
                    google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    if (++kv_calls == 1) {
      first_kv.set_value(request->commit_version());
      const auto limit =
          std::chrono::steady_clock::now() + std::chrono::milliseconds(160);
      while (!release_kv.load() && std::chrono::steady_clock::now() < limit) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      first_kv_done = true;
    }
    response->set_ok(true);
  }

  void GetInstanceInfo(google::protobuf::RpcController* controller,
                       const xllm_service::proto::InstanceID* request,
                       xllm_service::proto::InstanceMetaInfo* response,
                       google::protobuf::Closure* done) override {
    std::call_once(first_call_signal_, [this] { first_call_.set_value(); });
    if (error_code_ != 0) {
      static_cast<brpc::Controller*>(controller)
          ->SetFailed(error_code_, "old Coordinator connection dropped");
    } else {
      response->set_name(request->name());
      response->set_rpc_address("127.0.0.1:42");
      response->set_type(xllm_service::proto::InstanceType::DECODE);
    }
    done->Run();
  }

 private:
  const int error_code_;
  std::once_flag first_call_signal_;
  std::promise<void> first_call_;
  brpc::Server server_;
};

proto::EngineStateSubscription cpu_state_subscription() {
  proto::EngineStateSubscription request;
  request.set_contract_version(2);
  request.set_router_id("127.0.0.1:8080");
  request.set_router_incarnation("router-inc");
  request.set_router_registration_revision(17);
  request.set_model_pool("model");
  request.set_coordinator_epoch(1);
  request.set_membership_generation(1);
  request.mutable_engine()->set_provider_id(proto::PROVIDER_ID_XLLM_NATIVE);
  request.mutable_engine()->set_profile_digest("profile");
  request.mutable_engine()->set_engine_uid("cpu-state-source");
  request.mutable_engine()->set_incarnation_id("producer-process");
  return request;
}

proto::EngineStateWatchRequest cpu_state_watch(
    const std::string& router = "router-inc") {
  proto::EngineStateWatchRequest request;
  *request.mutable_subscription() = cpu_state_subscription();
  request.mutable_subscription()->set_router_incarnation(router);
  request.set_subscription_generation(1);
  request.set_max_wait_ms(500);
  request.set_max_bytes(65536);
  return request;
}

bool wait_for_active_watches(XServiceClient& client, size_t expected) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (std::chrono::steady_clock::now() < deadline) {
    if (XServiceClientTestPeer::active_watches(client) == expected) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

// Use the production ledger and sampler with a CPU cache pool. The scheduler
// shell supplies ownership only; it does not synthesize timing or load values.
class LoadObservationScheduler final : public Scheduler {
 public:
  bool add_request(std::shared_ptr<Request>& request) override {
    load.track_waiting(request);
    return true;
  }
  void step(const absl::Duration&) override {}
  void generate() override {}
  uint32_t get_waiting_requests_num() const override { return 0; }
  void get_latency_metrics(std::vector<int64_t>&,
                           std::vector<int64_t>&) override {}
  const InstanceInfo& get_instance_info() override { return info_; }
  DPRequestLoadSnapshot get_dp_request_load_snapshot(
      uint64_t after_sequence = 0) const override {
    if (before_snapshot) {
      before_snapshot();
    }
    return load.snapshot(after_sequence);
  }
  std::function<void()> before_snapshot;
  DPRequestLoad load{1};

 private:
  InstanceInfo info_ = instance();
};

TEST(XServiceClientStateTest, EncoderPublishesWithoutBlockPool) {
  LoadObservationScheduler scheduler;
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(
      *client, "model", &scheduler, nullptr, proto::ENGINE_ROLE_ENCODER);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(1);
  auto state = client->engine_state_snapshot();
  while (!state && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    state = client->engine_state_snapshot();
  }
  ASSERT_TRUE(state);
  EXPECT_EQ(state->lifecycle(), proto::ENGINE_LIFECYCLE_READY);
  EXPECT_EQ(state->per_dp_size(), 0);
}

TEST(XServiceClientStateTest, WithdrawnPrefillKeepsFailureIdentity) {
  PeerLookupServer router;
  ASSERT_TRUE(router.start());
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(
      *client, "model", nullptr, nullptr, proto::ENGINE_ROLE_PREFILL);
  client->withdraw_instance_registration();
  EXPECT_FALSE(client->registered_provider_snapshot());

  RequestOutput output;
  output.request_id = "failed-transfer";
  output.target_xservice_addr = router.address();
  output.pd_transfer_failure.emplace().set_reservation_id("reservation");
  auto delivery = router.delivered.get_future();
  ASSERT_EQ(client->generations({output}), std::vector<bool>{true});
  const auto batch = delivery.get();
  ASSERT_EQ(batch.gens_size(), 1);
  const auto& failure =
      batch.gens(0).generation_observation().pd_transfer_failure();
  EXPECT_EQ(failure.reservation_id(), "reservation");
  EXPECT_EQ(failure.prefill(), "cpu-state-source");
  EXPECT_EQ(failure.prefill_incarnation(), "producer-process");
  EXPECT_EQ(failure.prefill_incarnation(),
            batch.sender().holder().incarnation_id());
}

TEST(XServiceClientStateTest, KVBacklogKeepsCommitsWithinDirectFrameLimit) {
  PeerLookupServer master;
  ASSERT_TRUE(master.start());
  master.release_kv = true;
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(*client);
  ASSERT_TRUE(
      XServiceClientTestPeer::publish_master(*client, master.address()));

  auto* journal = PrefixCacheJournal::instance();
  // Start after a committed baseline, independent of test execution order.
  journal->set_publishing_enabled(true);
  journal->publish_cleared();
  const auto initial = journal->get_prefixcache_events(1).commit_version;
  ASSERT_GT(initial, 0u);
  journal->publish_cleared();
  constexpr uint32_t kEntries = 20000;
  for (uint32_t i = 0; i < kEntries; ++i) {
    XXH3Key key{};
    key.data[0] = static_cast<uint8_t>(i);
    key.data[1] = static_cast<uint8_t>(i >> 8);
    journal->publish_stored(key, BlockType::SWA, UINT64_MAX);
  }
  journal->publish_cleared();

  // Inspect the same immutable history used for direct replay.
  auto& publisher = XServiceClientTestPeer::start_kv(*client);
  auto cursor = initial;
  uint32_t seen = 0;
  for (int i = 0; i < 16 && seen < kEntries + 2; ++i) {
    auto batch = publisher.next_report(cursor, std::chrono::milliseconds(500));
    ASSERT_TRUE(batch);
    ASSERT_GT(batch->events_size(), 0);
    EXPECT_LE(batch->events_size(), 4096);
    EXPECT_LE(batch->ByteSizeLong(), 256u * 1024);
    EXPECT_EQ(batch->previous_commit_version(), cursor);
    EXPECT_EQ(batch->commit_version(), cursor + 1);
    seen += batch->events_size();
    cursor = batch->commit_version();
  }
  EXPECT_EQ(seen, kEntries + 2);
  EXPECT_GT(cursor, initial + 1);
  auto gap = publisher.next_report(initial - 1, std::chrono::milliseconds(0));
  ASSERT_TRUE(gap);
  EXPECT_EQ(gap->failed_commit_version(), cursor);
  const auto snapshot = journal->get_snapshot();
  EXPECT_EQ(snapshot.commit_version, cursor);
  EXPECT_TRUE(snapshot.entries.empty());
  client->shutdown();
}

// A real blocked Coordinator RPC must not delay the next journal drain or
// direct notification. Synchronize on RPC entry, not a guessed sleep.
TEST(XServiceClientStateTest, DirectKVProgressesDuringBlockedCoordinatorPush) {
  using namespace std::chrono;
  PeerLookupServer master;
  ASSERT_TRUE(master.start());
  auto first = master.first_kv.get_future();
  auto delivered = std::make_shared<std::promise<uint64_t>>();
  auto direct = delivered->get_future();
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(*client);
  ASSERT_TRUE(
      XServiceClientTestPeer::publish_master(*client, master.address()));
  auto watch = cpu_state_watch();
  auto* scope = watch.mutable_subscription();

  proto::EngineStateWatchResponse response;
  client->watch_engine_state(watch, &response);
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  auto& publisher = XServiceClientTestPeer::start_kv(*client);
  auto* journal = PrefixCacheJournal::instance();
  journal->publish_cleared();
  ASSERT_EQ(first.wait_for(seconds(1)), std::future_status::ready);
  const auto cursor = first.get();
  proto::KVEventSubscription request;
  *request.mutable_scope() = *scope;
  request.set_after_commit_version(cursor);
  request.set_cache_epoch(1);
  ASSERT_TRUE(publisher.subscribe(
      request,
      KVEventPublisher::Transport::BRPC,
      [delivered](const auto& wire) {
        proto::KVEventBatch batch;
        if (batch.ParseFromString(wire) && batch.events_size()) {
          delivered->set_value(batch.commit_version());
          return KVEventPublisher::Result::CLOSED;
        }
        return KVEventPublisher::Result::SENT;
      }));
  const auto started = steady_clock::now();
  journal->publish_cleared();
  ASSERT_EQ(direct.wait_for(milliseconds(100)), std::future_status::ready);
  EXPECT_EQ(direct.get(), cursor + 1);
  EXPECT_FALSE(master.first_kv_done.load());
  EXPECT_EQ(master.kv_calls.load(), 1);
  LOG(INFO)
      << "direct_kv_during_blocked_report_us="
      << duration_cast<microseconds>(steady_clock::now() - started).count();
  master.release_kv = true;
  const auto deadline = steady_clock::now() + seconds(1);
  while (master.kv_calls.load() < 2 && steady_clock::now() < deadline) {
    std::this_thread::sleep_for(milliseconds(1));
  }
  EXPECT_GE(master.kv_calls.load(), 2);
  client->shutdown();
}

TEST(XServiceClientStateTest, ZmqKVRequiresMatchingLiveBrpcWatch) {
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(*client);
  auto& publisher = XServiceClientTestPeer::start_kv(*client);
  const auto watch = cpu_state_watch();
  proto::KVEventSubscription request;
  *request.mutable_scope() = watch.subscription();
  const auto subscribe = [&] {
    return publisher.subscribe(
        request, KVEventPublisher::Transport::ZMQ, [](const auto&) {
          return KVEventPublisher::Result::SENT;
        });
  };
  EXPECT_FALSE(subscribe());
  proto::EngineStateWatchResponse response;
  client->watch_engine_state(watch, &response);
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  ASSERT_TRUE(subscribe());
  request.mutable_scope()->set_router_registration_revision(18);
  EXPECT_FALSE(subscribe());
  XServiceClientTestPeer::remove_router(*client);
  EXPECT_FALSE(publisher.pump(KVEventPublisher::Transport::ZMQ));
  *request.mutable_scope() = watch.subscription();
  EXPECT_FALSE(subscribe());
  client->shutdown();
}

TEST(XServiceClientStateTest, DelayedPollCannotRollbackKVWatch) {
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(*client);
  auto request = cpu_state_watch();
  auto* scope = request.mutable_subscription();
  proto::EngineStateWatchResponse response;
  scope->set_coordinator_epoch(2);
  scope->set_membership_generation(12);
  client->watch_engine_state(request, &response);
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  const auto current = *scope;
  scope->set_membership_generation(11);
  client->watch_engine_state(request, &response);
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_DENIED);
  EXPECT_FALSE(XServiceClientTestPeer::kv_authorized(*client, *scope));
  scope->set_coordinator_epoch(1);
  scope->set_membership_generation(13);
  client->watch_engine_state(request, &response);
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_DENIED);
  EXPECT_TRUE(XServiceClientTestPeer::kv_authorized(*client, current, true));
  *scope = current;
  client->watch_engine_state(request, &response);
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
}

TEST(XServiceClientStateTest, RegistrationReplacementAndExpiryFenceKV) {
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(*client);
  auto request = cpu_state_watch();
  auto* scope = request.mutable_subscription();
  proto::EngineStateWatchResponse response;
  client->watch_engine_state(request, &response);
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  XServiceClientTestPeer::publish_router(*client, 18);
  EXPECT_FALSE(XServiceClientTestPeer::kv_authorized(*client, *scope, true));
  client->watch_engine_state(request, &response);
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_DENIED);
  scope->set_router_registration_revision(18);
  scope->set_router_incarnation("replacement");
  client->watch_engine_state(request, &response);
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  XServiceClientTestPeer::publish_router(*client, 18, true);
  EXPECT_FALSE(XServiceClientTestPeer::kv_authorized(*client, *scope, true));
  client->watch_engine_state(request, &response);
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_DENIED);
  XServiceClientTestPeer::publish_router(*client, 18);
  client->watch_engine_state(request, &response);
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
}

TEST(XServiceClientStateTest, MembershipWatchFencesGenerationAndMixedScope) {
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(*client);
  auto request = cpu_state_watch();
  auto* scope = request.mutable_subscription();
  scope->clear_membership_generation();
  proto::EngineStateWatchResponse response;
  client->watch_engine_state(request, &response);
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_DENIED);

  scope->set_membership_generation(11);
  EXPECT_FALSE(XServiceClientTestPeer::kv_authorized(*client, *scope));
  client->watch_engine_state(request, &response);
  EXPECT_TRUE(XServiceClientTestPeer::kv_authorized(*client, *scope));
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  const auto old_scope = *scope;
  scope->set_membership_generation(12);
  EXPECT_FALSE(XServiceClientTestPeer::kv_authorized(*client, *scope));
  request.set_subscription_generation(2);
  client->watch_engine_state(request, &response);
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  EXPECT_FALSE(XServiceClientTestPeer::kv_authorized(*client, old_scope));
  EXPECT_TRUE(XServiceClientTestPeer::kv_authorized(*client, old_scope, true));
  auto wrong_pool = old_scope;
  wrong_pool.set_model_pool("another");
  EXPECT_FALSE(
      XServiceClientTestPeer::kv_authorized(*client, wrong_pool, true));
  EXPECT_TRUE(XServiceClientTestPeer::kv_authorized(*client, *scope));
  XServiceClientTestPeer::expire_watch(*client, scope->router_incarnation());
  EXPECT_FALSE(XServiceClientTestPeer::kv_authorized(*client, old_scope, true));
  EXPECT_FALSE(XServiceClientTestPeer::kv_authorized(*client, *scope));

  scope->set_adjacency_generation(7);
  client->watch_engine_state(request, &response);
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_DENIED);
  EXPECT_EQ(XServiceClientTestPeer::active_watches(*client), 0u);
}

TEST(XServiceClientStateTest, DrainNotifiesCoordinatorWithoutReaders) {
  using namespace std::chrono_literals;
  PeerLookupServer master;
  ASSERT_TRUE(master.start());
  LoadObservationScheduler scheduler;
  BlockManagerPool::Options options;
  options.num_blocks(4).kv_block_size(128).enable_prefix_cache(false);
  BlockManagerPool pool(options);
  // Hold the timer's first collection while shutdown finds an empty publisher.
  std::promise<void> entered;
  std::promise<void> release;
  auto resume = release.get_future().share();
  std::atomic<int> collections{0};
  scheduler.before_snapshot = [&] {
    if (++collections == 1) {
      entered.set_value();
      EXPECT_EQ(resume.wait_for(2s), std::future_status::ready);
    }
  };
  auto client = XServiceClientTestPeer::make_client();
  ASSERT_TRUE(
      XServiceClientTestPeer::publish_master(*client, master.address()));
  XServiceClientTestPeer::start_state_producer(
      *client, "model", &scheduler, &pool);
  ASSERT_EQ(entered.get_future().wait_for(1s), std::future_status::ready);
  auto drain =
      std::async(std::launch::async, [&] { client->announce_pd_drain(); });
  EXPECT_EQ(drain.wait_for(50ms), std::future_status::timeout);
  EXPECT_EQ(collections.load(), 1);
  release.set_value();
  drain.get();
  EXPECT_EQ(master.drain_heartbeats.load(), 1);
}

TEST(XServiceClientStateTest, DrainWaitsForRenewalAndFencesLaterSamples) {
  using namespace std::chrono_literals;
  LoadObservationScheduler scheduler;
  BlockManagerPool::Options options;
  options.num_blocks(4).kv_block_size(128).enable_prefix_cache(false);
  BlockManagerPool pool(options);
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(
      *client, "model", &scheduler, &pool);
  auto watch = cpu_state_watch();
  proto::EngineStateWatchResponse response;
  client->watch_engine_state(watch, &response);
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  ASSERT_EQ(response.state().lifecycle(), proto::ENGINE_LIFECYCLE_READY);
  watch.set_after_sequence(response.state().production_sequence());

  auto drain =
      std::async(std::launch::async, [&] { client->announce_pd_drain(); });
  const auto deadline = std::chrono::steady_clock::now() + 500ms;
  do {
    client->watch_engine_state(watch, &response);
    ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
    ASSERT_GT(response.state().production_sequence(), watch.after_sequence());
    watch.set_after_sequence(response.state().production_sequence());
  } while (response.state().lifecycle() == proto::ENGINE_LIFECYCLE_READY &&
           std::chrono::steady_clock::now() < deadline);
  ASSERT_EQ(response.state().lifecycle(), proto::ENGINE_LIFECYCLE_DRAINING);
  ASSERT_EQ(response.state().per_dp_size(), 1);
  EXPECT_EQ(response.state().per_dp(0).admission_credit(), 0u);
  EXPECT_EQ(drain.wait_for(0ms), std::future_status::timeout);

  // This renewal echoes the drain cursor. New samples must stay ineligible.
  client->watch_engine_state(watch, &response);
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  EXPECT_GT(response.state().production_sequence(), watch.after_sequence());
  EXPECT_EQ(response.state().lifecycle(), proto::ENGINE_LIFECYCLE_DRAINING);
  EXPECT_EQ(drain.wait_for(200ms), std::future_status::ready);
}

TEST(XServiceClientStateTest, ActualLedgerMutationSurvivesNewScheduler) {
  PeerLookupServer master;
  ASSERT_TRUE(master.start());
  LoadObservationScheduler scheduler;
  LoadObservationScheduler replacement;
  BlockManagerPool::Options options;
  options.num_blocks(4).kv_block_size(128).enable_prefix_cache(false);
  BlockManagerPool pool(options);
  // Borrowed objects outlive client shutdown, including assertion failures.
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(
      *client, "model", &scheduler, &pool);
  ASSERT_TRUE(
      XServiceClientTestPeer::publish_master(*client, master.address()));
  auto watch = cpu_state_watch();
  proto::EngineStateWatchResponse response;
  client->watch_engine_state(watch, &response);
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  ASSERT_TRUE(response.has_load_observation());
  EXPECT_EQ(response.load_observation().last_sequence(), 0u);
  watch.set_after_sequence(response.state().production_sequence());
  RequestState state;
  state.prompt_tokens = {1};
  state.seq_capacity = 8;
  state.n = state.best_of = 1;
  state.stopping_checker.set_max_generated_tokens(4);
  auto request = std::make_shared<Request>("load", "", "", std::move(state));
  request->sequences().front()->set_dp_rank(0);
  scheduler.add_request(request);
  scheduler.load.mark_running(request);
  scheduler.load.remove(request);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(1);
  do {
    client->watch_engine_state(watch, &response);
    ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
    ASSERT_TRUE(response.has_load_observation());
    EXPECT_EQ(response.load_observation().production_sequence(),
              response.state().production_sequence());
    watch.set_after_sequence(response.state().production_sequence());
  } while (response.load_observation().last_sequence() < 3 &&
           std::chrono::steady_clock::now() < deadline);
  EXPECT_EQ(response.load_observation().last_sequence(), 3u);
  EXPECT_GT(response.load_observation().first_change_age_ms(), 0u);
  ASSERT_EQ(response.state().per_dp_size(), 1);
  EXPECT_EQ(response.state().per_dp(0).running(), 0u);
  EXPECT_EQ(response.state().per_dp(0).waiting_capacity(), 0u);
  // A reused response cannot leak previous successful diagnostic coverage.
  client->stop_background_workers();
  client->watch_engine_state(watch, &response);
  EXPECT_NE(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  EXPECT_FALSE(response.has_load_observation());
  client->shutdown();
  // The new scheduler starts its own mutation domain at zero. A retained old
  // cursor would make every new sample unsupported until this ledger catches
  // up. Inspect the real sampler publication; Watch lifecycle is tested
  // independently, and both borrowed schedulers outlive the client.
  XServiceClientTestPeer::start_state_producer(
      *client, "model", &replacement, &pool);
  const auto restart_deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  std::optional<PublishedEngineState> restarted;
  do {
    restarted = client->published_engine_state();
    if (restarted && restarted->load_observation.has_value()) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  } while (std::chrono::steady_clock::now() < restart_deadline);
  ASSERT_TRUE(restarted.has_value());
  ASSERT_TRUE(restarted->load_observation.has_value());
  EXPECT_EQ(restarted->load_observation->last_sequence(), 0u);
  EXPECT_EQ(restarted->load_observation->first_sequence(), 0u);
}

TEST(XServiceClientStateTest, WatchProgressesWithoutCoordinator) {
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(*client);
  auto request = cpu_state_watch();
  proto::EngineStateWatchResponse response;
  client->watch_engine_state(request, &response);
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  EXPECT_EQ(response.state().producer_incarnation(), "producer-process");
  EXPECT_EQ(response.subscription_generation(), 1u);
  EXPECT_LE(response.ByteSizeLong(), request.max_bytes());
  const uint64_t sequence = response.state().production_sequence();
  request.set_after_sequence(sequence);
  request.set_subscription_generation(2);
  client->watch_engine_state(request, &response);
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  EXPECT_GT(response.state().production_sequence(), sequence);
  EXPECT_EQ(response.subscription_generation(), 2u);
  EXPECT_EQ(XServiceClientTestPeer::active_watches(*client), 0u);
  request.set_after_sequence(std::numeric_limits<uint64_t>::max());
  request.set_max_wait_ms(20);
  client->watch_engine_state(request, &response);
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_UNCHANGED);
  EXPECT_FALSE(response.has_state());
}

TEST(XServiceClientStateTest, RemovingRouterStopsOutstandingWatchAndKV) {
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(*client);
  auto request = cpu_state_watch();
  request.set_after_sequence(std::numeric_limits<uint64_t>::max());
  auto pending = std::async(std::launch::async, [&] {
    proto::EngineStateWatchResponse response;
    client->watch_engine_state(request, &response);
    return response;
  });
  ASSERT_TRUE(wait_for_active_watches(*client, 1));
  ASSERT_TRUE(
      XServiceClientTestPeer::kv_authorized(*client, request.subscription()));
  XServiceClientTestPeer::remove_router(*client);
  ASSERT_EQ(pending.wait_for(std::chrono::milliseconds(200)),
            std::future_status::ready);
  const auto response = pending.get();
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_DENIED);
  EXPECT_FALSE(response.has_state());
  EXPECT_FALSE(XServiceClientTestPeer::kv_authorized(
      *client, request.subscription(), true));
}

TEST(XServiceClientStateTest,
     WatchCapacitySingleFlightCancellationAndIndependentReader) {
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(*client);
  XServiceClientTestPeer::set_watch_capacity(*client, 2);
  proto::EngineStateWatchResponse response;
  client->watch_engine_state(cpu_state_watch("a"), &response);
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  client->watch_engine_state(cpu_state_watch("b"), &response);
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  client->watch_engine_state(cpu_state_watch("c"), &response);
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_BUSY);
  std::atomic<bool> cancelled{false};
  auto blocked = cpu_state_watch("a");
  blocked.set_after_sequence(std::numeric_limits<uint64_t>::max());
  auto pending = std::async(std::launch::async, [&] {
    proto::EngineStateWatchResponse result;
    client->watch_engine_state(
        blocked, &result, [&] { return cancelled.load(); });
    return result;
  });
  ASSERT_TRUE(wait_for_active_watches(*client, 1));
  client->watch_engine_state(cpu_state_watch("a"), &response);
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_BUSY);
  client->watch_engine_state(cpu_state_watch("b"), &response);
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  cancelled.store(true);
  ASSERT_EQ(pending.wait_for(std::chrono::milliseconds(100)),
            std::future_status::ready);
  EXPECT_EQ(pending.get().status(), proto::ENGINE_STATE_WATCH_STATUS_CANCELLED);
  XServiceClientTestPeer::expire_watch(*client, "a");
  // Reclaim only the expired session, keeping the healthy reader.
  client->watch_engine_state(cpu_state_watch("b"), &response);
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  client->watch_engine_state(cpu_state_watch("c"), &response);
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
}

TEST(XServiceClientStateTest, WatchRejectsInvalidOversizeAndCancelledRequests) {
  auto client = XServiceClientTestPeer::make_client();
  const std::string model(3000, 'm');
  XServiceClientTestPeer::start_state_producer(*client, model);
  auto request = cpu_state_watch();
  proto::EngineStateWatchResponse response;
  client->watch_engine_state(request, &response, [] { return true; });
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_CANCELLED);
  request.set_max_wait_ms(1001);
  client->watch_engine_state(request, &response);
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_INVALID);
  request.set_max_wait_ms(500);
  request.set_max_bytes(4096);
  request.mutable_subscription()->set_model_pool(model);
  client->watch_engine_state(request, &response);
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_INVALID);
  EXPECT_FALSE(response.has_state());
  EXPECT_LE(response.ByteSizeLong(), request.max_bytes());
  EXPECT_EQ(XServiceClientTestPeer::active_watches(*client), 0u);
}

TEST(XServiceClientStateTest, WatchShutdownDrainsOutstandingPoll) {
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(*client);
  auto pending = std::async(std::launch::async, [&] {
    proto::EngineStateWatchResponse response;
    auto request = cpu_state_watch();
    request.set_after_sequence(std::numeric_limits<uint64_t>::max());
    client->watch_engine_state(request, &response);
    return response;
  });
  ASSERT_TRUE(wait_for_active_watches(*client, 1));
  const auto started = std::chrono::steady_clock::now();
  client->stop_background_workers();
  EXPECT_LT(std::chrono::steady_clock::now() - started,
            std::chrono::milliseconds(500));
  const auto response = pending.get();
  EXPECT_FALSE(response.has_state());
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_UNAVAILABLE);
  EXPECT_EQ(XServiceClientTestPeer::active_watches(*client), 0u);
}

class StateWatchServer final : public proto::XllmAPIService {
 public:
  explicit StateWatchServer(XServiceClient* client) : client_(client) {}
  ~StateWatchServer() override {
    server_.Stop(0);
    server_.Join();
  }
  bool start() {
    return server_.AddService(this, brpc::SERVER_DOESNT_OWN_SERVICE) == 0 &&
           server_.Start("127.0.0.1:0", nullptr) == 0;
  }
  std::string address() const {
    return butil::endpoint2str(server_.listen_address()).c_str();
  }
  void WatchEngineState(google::protobuf::RpcController* controller,
                        const proto::EngineStateWatchRequest* request,
                        proto::EngineStateWatchResponse* response,
                        google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    client_->watch_engine_state(
        *request, response, [controller] { return controller->IsCanceled(); });
    ++completed;
  }
  std::atomic<size_t> completed{0};

 private:
  XServiceClient* client_;
  brpc::Server server_;
};

TEST(XServiceClientStateTest,
     WatchLoopbackYieldsWorkersAndDrainsEveryCallOnce) {
  PeerLookupServer master;
  ASSERT_TRUE(master.start());
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(*client);
  ASSERT_TRUE(
      XServiceClientTestPeer::publish_master(*client, master.address()));
  StateWatchServer server(client.get());
  ASSERT_TRUE(server.start());
  brpc::Channel channel;
  brpc::ChannelOptions options;
  options.timeout_ms = 1500;
  options.max_retry = 0;
  ASSERT_EQ(channel.Init(server.address().c_str(), &options), 0);
  proto::XllmAPIService_Stub stub(&channel);
  struct Pending {
    brpc::Controller controller;
    proto::EngineStateWatchRequest request;
    proto::EngineStateWatchResponse response;
  };
  std::vector<std::unique_ptr<Pending>> pending;
  ScopeGuard drain([&] {
    client->stop_background_workers();
    for (const auto& call : pending) {
      brpc::Join(call->controller.call_id());
    }
  });
  for (size_t index = 0; index < 32; ++index) {
    auto call = std::make_unique<Pending>();
    call->request = cpu_state_watch("slow-" + std::to_string(index));
    call->request.set_after_sequence(std::numeric_limits<uint64_t>::max());
    call->request.set_max_wait_ms(1000);
    stub.WatchEngineState(
        &call->controller, &call->request, &call->response, brpc::DoNothing());
    pending.push_back(std::move(call));
  }
  ASSERT_TRUE(wait_for_active_watches(*client, pending.size()));
  brpc::Controller fast;
  fast.set_timeout_ms(500);
  const auto request = cpu_state_watch("fast");
  proto::EngineStateWatchResponse response;
  stub.WatchEngineState(&fast, &request, &response, nullptr);
  EXPECT_FALSE(fast.Failed());
  EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  client->stop_background_workers();
  for (const auto& call : pending) {
    brpc::Join(call->controller.call_id());
    EXPECT_FALSE(call->controller.Failed());
    EXPECT_EQ(call->response.status(),
              proto::ENGINE_STATE_WATCH_STATUS_UNAVAILABLE);
  }
  EXPECT_EQ(server.completed.load(), 33u);
  EXPECT_EQ(XServiceClientTestPeer::active_watches(*client), 0u);
  drain.dismiss();
}

TEST(XServiceClientStateTest, WatchRejectsUnknownRouterAndWrongTarget) {
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(*client);
  const auto reject = [&](auto change) {
    auto request = cpu_state_watch();
    change(request.mutable_subscription());
    proto::EngineStateWatchResponse response;
    client->watch_engine_state(request, &response);
    EXPECT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_DENIED);
    EXPECT_FALSE(response.has_state());
    EXPECT_FALSE(
        XServiceClientTestPeer::kv_authorized(*client, request.subscription()));
  };
  reject([](auto* s) { s->set_router_id("127.0.0.1:9090"); });
  reject([](auto* s) { s->set_model_pool("other"); });
  reject([](auto* s) { s->clear_coordinator_epoch(); });
  reject([](auto* s) { s->set_contract_version(1); });
  reject([](auto* s) { s->mutable_engine()->set_engine_uid("other"); });
  reject([](auto* s) { s->mutable_engine()->set_profile_digest("other"); });
  reject([](auto* s) { s->mutable_engine()->set_incarnation_id("retired"); });
  reject([](auto* s) { s->mutable_engine()->clear_provider_id(); });
}

TEST(XServiceClientStateTest, WatchAndKVSurviveMasterAddressABA) {
  PeerLookupServer old_master;
  PeerLookupServer new_master;
  ASSERT_TRUE(old_master.start());
  ASSERT_TRUE(new_master.start());
  auto client = XServiceClientTestPeer::make_client();
  XServiceClientTestPeer::start_state_producer(*client);
  ASSERT_TRUE(
      XServiceClientTestPeer::publish_master(*client, old_master.address()));
  auto request = cpu_state_watch();
  proto::EngineStateWatchResponse response;
  client->watch_engine_state(request, &response);
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  ASSERT_TRUE(
      XServiceClientTestPeer::publish_master(*client, new_master.address()));
  ASSERT_TRUE(
      XServiceClientTestPeer::publish_master(*client, old_master.address()));
  EXPECT_TRUE(XServiceClientTestPeer::kv_authorized(
      *client, request.subscription(), true));
  const auto sequence = response.state().production_sequence();
  request.set_after_sequence(sequence);
  client->watch_engine_state(request, &response);
  ASSERT_EQ(response.status(), proto::ENGINE_STATE_WATCH_STATUS_OK);
  EXPECT_GT(response.state().production_sequence(), sequence);
  client->shutdown();
  EXPECT_FALSE(
      XServiceClientTestPeer::kv_authorized(*client, request.subscription()));
}

void expect_peer_lookup_recovers_across_coordinator_switch(int error_code) {
  using namespace std::chrono_literals;
  PeerLookupServer old_master(error_code);
  PeerLookupServer new_master;
  ASSERT_TRUE(old_master.start());
  ASSERT_TRUE(new_master.start());
  auto client = XServiceClientTestPeer::make_client();
  ASSERT_TRUE(
      XServiceClientTestPeer::publish_master(*client, old_master.address()));

  auto observed = old_master.first_call();
  auto lookup = std::async(std::launch::async, [&] {
    return client->get_instance_info("127.0.0.1:99",
                                     /*recovery_budget_ms=*/1500);
  });
  ASSERT_EQ(observed.wait_for(1s), std::future_status::ready);
  ASSERT_TRUE(
      XServiceClientTestPeer::publish_master(*client, new_master.address()));
  const InstanceInfo peer = lookup.get();
  EXPECT_EQ(peer.name, "127.0.0.1:99");
  EXPECT_EQ(peer.rpc_address, "127.0.0.1:42");
  EXPECT_TRUE(client
                  ->get_instance_info("127.0.0.1:99",
                                      /*recovery_budget_ms=*/1500,
                                      [] { return true; })
                  .name.empty());
}

TEST(XServiceClientControlPlaneTest,
     PeerLookupRecoversAcrossCoordinatorSwitch) {
  expect_peer_lookup_recovers_across_coordinator_switch(ECONNRESET);
}

TEST(XServiceClientControlPlaneTest, PeerLookupRecoversWhenOldHostIsDown) {
  expect_peer_lookup_recovers_across_coordinator_switch(EHOSTDOWN);
}

TEST(XServiceClientControlPlaneTest, StalledRenewalWakesAndPreservesLease) {
  using namespace std::chrono_literals;
  FakeRegistry registry(FakeRegistry::Mode::STALL_FIRST_RENEWAL);
  EtcdClient client(registry.address());
  auto signal = std::make_shared<std::promise<void>>();
  auto failed = signal->get_future();
  client.set_registration_wakeup([signal] { signal->set_value(); });
  const std::string key = "XLLM:PREFILL:127.0.0.1:9010";
  int64_t revision = 0;
  // Losing the create reply must not abandon the exact lease we will
  // recover after the stalled renewal, or adopt an unrelated grant.
  registry.lose_next_create_reply();
  ASSERT_TRUE(client.register_instance(key, "first", 15, &revision));
  ASSERT_GT(revision, 0);
  EtcdClient contender(registry.address());
  EXPECT_FALSE(contender.register_instance(key, "first", 15));
  ASSERT_EQ(failed.wait_for(8s), std::future_status::ready);
  ASSERT_EQ(client.lookup_registration(key), RegistrationLookupState::kPresent);
  EXPECT_GE(registry.renewal_attempts(), 2);
  EtcdEntry entry;
  ASSERT_EQ(client.get_entry(key, &entry), EtcdLookupStatus::kFound);
  EXPECT_EQ(entry.create_revision, revision);
  etcd::SyncClient writer(registry.address());
  ASSERT_TRUE(writer.rm(key).is_ok());
  EXPECT_EQ(client.lookup_registration(key), RegistrationLookupState::kMissing);
  EXPECT_EQ(client.get_entry(key, &entry), EtcdLookupStatus::kNotFound);
  ASSERT_TRUE(contender.register_instance(key, "replacement", 15));
  EXPECT_FALSE(client.withdraw_registration(key));
  ASSERT_EQ(contender.lookup_registration(key),
            RegistrationLookupState::kPresent);
  EXPECT_TRUE(contender.withdraw_registration(key));
  EXPECT_EQ(contender.get_entry(key, &entry), EtcdLookupStatus::kNotFound);
}

TEST(XServiceClientControlPlaneTest, ReconcilesServiceMembersAfterDisconnect) {
  using namespace std::chrono_literals;
  FakeRegistry registry;
  etcd::SyncClient writer(registry.address());
  const auto prefix = etcd_schema::router_member_prefix_for_shard(
      DistributedConfig::get_instance().control_plane_shard_id());
  const std::string old_peer = "127.0.0.1:9001";
  const std::string new_peer = "127.0.0.1:9002";
  ASSERT_TRUE(writer.put(prefix + old_peer, old_peer).is_ok());
  const std::string malformed = "127.0.0.1:9003";
  ASSERT_TRUE(writer.put(prefix + malformed, "").is_ok());
  ASSERT_TRUE(writer.put(prefix + "other", malformed).is_ok());
  auto client = XServiceClientTestPeer::make_client();
  ASSERT_TRUE(client->init(registry.address(), "127.0.0.1:9000"));
  ASSERT_TRUE(XServiceClientTestPeer::has_channel(*client, old_peer));
  EXPECT_FALSE(XServiceClientTestPeer::has_channel(*client, malformed));
  const auto wait_watch = [&](int64_t revision) {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (std::chrono::steady_clock::now() < deadline) {
      for (const auto& watch : registry.recorded_watches()) {
        if (watch.key == prefix && watch.start_revision == revision + 1) {
          return true;
        }
      }
      std::this_thread::sleep_for(10ms);
    }
    return false;
  };
  ASSERT_TRUE(wait_watch(registry.current_revision()));
  ASSERT_TRUE(writer.rm(prefix + old_peer).is_ok());
  ASSERT_TRUE(writer.put(prefix + new_peer, new_peer).is_ok());
  registry.drop_active_watches();
  ASSERT_TRUE(wait_watch(registry.current_revision()));
  EXPECT_FALSE(XServiceClientTestPeer::has_channel(*client, old_peer));
  EXPECT_TRUE(XServiceClientTestPeer::has_channel(*client, new_peer));
  client->shutdown();
}

TEST(XServiceClientControlPlaneTest, RecoversSilentHandoverAndDroppedWatch) {
  using namespace std::chrono_literals;
  FakeRegistry registry;
  auto client = XServiceClientTestPeer::make_client();
  ASSERT_TRUE(client->init(registry.address(), "127.0.0.1:9000"));
  const auto wait_until = [](auto ready) {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!ready()) {
      if (std::chrono::steady_clock::now() >= deadline) {
        return false;
      }
      std::this_thread::sleep_for(10ms);
    }
    return true;
  };
  const auto watching = [&](int64_t revision) {
    for (const auto& watch : registry.recorded_watches()) {
      if (watch.key == registry.master_key() &&
          watch.start_revision == revision + 1) {
        return true;
      }
    }
    return false;
  };
  const auto serving = [&](const std::string& expected) {
    std::string address;
    return XServiceClientTestPeer::with_master(
               *client, [](auto*) {}, &address) &&
           address == expected;
  };
  ASSERT_TRUE(
      wait_until([&] { return watching(registry.current_revision()); }));
  // A failed discovery read must preserve the pending refresh until recovery.
  registry.change_master_silently("127.0.0.1:9004");
  registry.fail_next_master_read();
  XServiceClientTestPeer::notify_master_change(*client);
  ASSERT_TRUE(wait_until([&] { return serving("127.0.0.1:9004"); }));
  registry.change_master_silently("127.0.0.1:9001");
  EXPECT_STREQ(kNotCurrentMaster, "NOT_CURRENT_MASTER");
  XServiceClientTestPeer::reject_master(*client, kNotCurrentMaster);
  ASSERT_TRUE(wait_until([&] { return serving("127.0.0.1:9001"); }));
  // Rolling upgrades can still deliver a legacy KV rejection.
  registry.change_master_silently("127.0.0.1:9003");
  XServiceClientTestPeer::reject_master(
      *client, "KV events are accepted only by the current master");
  ASSERT_TRUE(wait_until([&] { return serving("127.0.0.1:9003"); }));
  registry.change_master_silently("127.0.0.1:9002");
  registry.drop_active_watches();
  ASSERT_TRUE(wait_until([&] {
    return watching(registry.current_revision()) && serving("127.0.0.1:9002");
  }));
  client->shutdown();
}

TEST(XServiceClientControlPlaneTest, RebuildsWatchWhenProgressStalls) {
  using namespace std::chrono_literals;
  FakeRegistry registry(FakeRegistry::Mode::STALL_WATCH_PROGRESS);
  auto client = XServiceClientTestPeer::make_client();
  ASSERT_TRUE(client->init(registry.address(), "127.0.0.1:9000"));
  // The server accepts the stream and never closes it. A fresh create
  // before periodic reconciliation proves the progress deadline fired.
  const auto deadline = std::chrono::steady_clock::now() + 20s;
  size_t creates = 0;
  do {
    std::this_thread::sleep_for(20ms);
    creates = 0;
    for (const auto& watch : registry.recorded_watches()) {
      if (watch.key == registry.master_key()) {
        ++creates;
      }
    }
  } while (creates < 2 && std::chrono::steady_clock::now() < deadline);
  EXPECT_GE(creates, 2u);
  client->shutdown();
}

TEST(XServiceClientControlPlaneTest, HandoverDoesNotWaitForOldMasterRpc) {
  using namespace std::chrono_literals;
  auto client = XServiceClientTestPeer::make_client();
  const std::string old_addr = "127.0.0.1:9";
  const std::string new_addr = "127.0.0.1:10";
  ASSERT_TRUE(XServiceClientTestPeer::publish_master(*client, old_addr));

  std::promise<void> in_old_call;
  std::promise<void> release_old_call;
  auto old_started = in_old_call.get_future();
  auto may_finish = release_old_call.get_future();
  auto old_call = std::async(std::launch::async, [&] {
    std::string attempted;
    const bool issued = XServiceClientTestPeer::with_master(
        *client,
        [&](auto* stub) {
          in_old_call.set_value();
          may_finish.wait();
          // The peer can still make a call after the routing table has erased
          // it. The reply is irrelevant; use loopback and a bounded deadline.
          brpc::Controller controller;
          controller.set_timeout_ms(30);
          xllm_service::proto::HeartbeatRequest req;
          xllm_service::proto::Status response;
          stub->Heartbeat(&controller, &req, &response, nullptr);
        },
        &attempted);
    return issued && attempted == old_addr;
  });
  const bool entered = old_started.wait_for(2s) == std::future_status::ready;
  auto handover = std::async(std::launch::async, [&] {
    return XServiceClientTestPeer::publish_master(*client, new_addr);
  });
  const bool switched_while_old_call_pending =
      handover.wait_for(1s) == std::future_status::ready;
  std::string attempted;
  const bool new_call_issued =
      switched_while_old_call_pending &&
      XServiceClientTestPeer::with_master(*client, [](auto*) {}, &attempted);

  release_old_call.set_value();
  EXPECT_TRUE(old_call.get());
  EXPECT_TRUE(handover.get());
  EXPECT_TRUE(entered);
  EXPECT_TRUE(switched_while_old_call_pending);
  EXPECT_TRUE(new_call_issued);
  EXPECT_EQ(attempted, new_addr);
}

TEST(XServiceClientLifecycleDeathTest, WithdrawnOwnerCanOnlyFinishCleanup) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        alarm(8);
        char dir[] = "/tmp/xllm-owner-XXXXXX";
        if (!::mkdtemp(dir)) {
          _exit(1);
        }
        const auto path = std::string(dir) + "/owner";
        setenv("XLLM_TERMINATION_OWNER_FILE", path.c_str(), 1);
        FakeRegistry registry;
        auto* client = XServiceClient::get_instance();
        if (!client->init(registry.address(), "engine")) {
          _exit(2);
        }
        client->register_instance(instance());
        const auto id = registered_incarnation(registry);
        const auto owner = nlohmann::json::parse(std::ifstream(path));
        if (id.empty() || owner.at("engine_uid") != instance().name ||
            owner.at("incarnation_id") != id || owner.at("pid") != ::getpid() ||
            !client->accepts_pd_reservation(id)) {
          _exit(3);
        }
        client->withdraw_instance_registration();
        if (client->accepts_pd_reservation(id) ||
            !client->matches_cleanup_incarnation(id) ||
            client->matches_cleanup_incarnation("") ||
            client->matches_cleanup_incarnation("replacement")) {
          _exit(4);
        }
        client->shutdown();
        ::unlink(path.c_str());
        ::rmdir(dir);
        _exit(client->matches_cleanup_incarnation(id) ? 5 : 0);
      },
      ::testing::ExitedWithCode(0),
      ".*");
}

TEST(XServiceClientLifecycleDeathTest, ReinitializesAfterCompleteShutdown) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        alarm(5);
        // Exercise proxy isolation even when the runner has no proxy settings.
        setenv("grpc_proxy", "http://127.0.0.1:0", /*overwrite=*/1);
        unsetenv("no_grpc_proxy");
        unsetenv("no_proxy");
        FakeRegistry registry;
        auto* client = XServiceClient::get_instance();
        if (!client->init(registry.address(), "first")) {
          _exit(1);
        }
        client->register_instance(instance());
        const std::string first = registered_incarnation(registry);
        client->withdraw_instance_registration();
        if (!registered_incarnation(registry).empty()) {
          _exit(6);
        }
        client->shutdown();
        if (client->initialize_done()) {
          _exit(2);
        }
        if (!client->init(registry.address(), "second")) {
          _exit(3);
        }
        client->register_instance(instance());
        if (first.empty() || first == registered_incarnation(registry)) {
          _exit(4);
        }
        client->shutdown();
        client->shutdown();
        _exit(client->initialize_done() ? 5 : 0);
      },
      ::testing::ExitedWithCode(0),
      ".*");
}

TEST(XServiceClientLifecycleDeathTest, CancelsRegistrationThroughPublicEntry) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        alarm(5);
        FakeRegistry registry(
            /*mode=*/FakeRegistry::Mode::REGISTRATION_FAILURE);
        auto* client = XServiceClient::get_instance();
        if (!client->init(registry.address(), "cancel")) {
          _exit(1);
        }
        auto started = registry.first_attempt();
        std::thread registration(
            [&] { client->register_instance(instance()); });
        if (started.wait_for(std::chrono::seconds(1)) !=
            std::future_status::ready) {
          _exit(2);
        }
        // Snapshot readers must complete while registration is retrying.
        auto read = std::async(std::launch::async, [&] {
          return !client->registered_provider_snapshot().has_value();
        });
        if (read.wait_for(std::chrono::seconds(1)) !=
            std::future_status::ready) {
          _exit(5);
        }
        if (!read.get()) {
          _exit(6);
        }

        const auto start = std::chrono::steady_clock::now();
        client->shutdown();
        registration.join();
        if (std::chrono::steady_clock::now() - start >
            std::chrono::milliseconds(500)) {
          _exit(3);
        }
        const int32_t count = registry.attempts();
        client->register_instance(instance());
        _exit(!client->initialize_done() && registry.attempts() == count ? 0
                                                                         : 4);
      },
      ::testing::ExitedWithCode(0),
      ".*");
}

TEST(XServiceClientLifecycleDeathTest, CancelsInitializationWaitingForMaster) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        alarm(5);
        FakeRegistry registry(/*mode=*/FakeRegistry::Mode::MASTER_UNAVAILABLE);
        auto* client = XServiceClient::get_instance();
        auto started = registry.first_attempt();
        bool initialized = true;
        std::thread initialization(
            [&] { initialized = client->init(registry.address(), "waiting"); });
        if (started.wait_for(std::chrono::seconds(1)) !=
            std::future_status::ready) {
          _exit(1);
        }
        client->shutdown();
        initialization.join();
        _exit(!initialized && !client->initialize_done() ? 0 : 2);
      },
      ::testing::ExitedWithCode(0),
      ".*");
}

class RecordingPeerScheduler final : public SchedulerBase {
 public:
  struct UpEvent {
    std::string instance_name;
    std::string incarnation_id;
    int64_t revision = 0;
    bool seed_only = false;
    bool operator==(const UpEvent&) const = default;
  };
  struct DownEvent {
    std::string instance_name;
    std::string incarnation_id;
    int64_t revision = 0;
    bool operator==(const DownEvent&) const = default;
  };
  struct ReconcileEvent {
    std::unordered_map<std::string, PrefillRegistration> live_peers;
    int64_t snapshot_revision = 0;
  };

  void step(const absl::Duration& /*timeout*/) override {}
  void generate() override {}
  void on_prefill_instance_up(const std::string& instance_name,
                              const std::string& incarnation_id,
                              int64_t registration_revision,
                              bool seed_only) override {
    std::lock_guard<std::mutex> lock(mutex_);
    up_events_.push_back(
        {instance_name, incarnation_id, registration_revision, seed_only});
  }
  void on_prefill_instance_down(const std::string& instance_name,
                                const std::string& incarnation_id,
                                int64_t revision) override {
    std::lock_guard<std::mutex> lock(mutex_);
    down_events_.push_back({instance_name, incarnation_id, revision});
  }
  void reconcile_prefill_instances(
      const std::unordered_map<std::string, PrefillRegistration>& live_peers,
      int64_t snapshot_revision) override {
    std::lock_guard<std::mutex> lock(mutex_);
    reconcile_events_.push_back({live_peers, snapshot_revision});
  }

  std::vector<UpEvent> up_events() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return up_events_;
  }
  std::vector<DownEvent> down_events() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return down_events_;
  }
  std::vector<ReconcileEvent> reconcile_events() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return reconcile_events_;
  }

 private:
  mutable std::mutex mutex_;
  std::vector<UpEvent> up_events_;
  std::vector<DownEvent> down_events_;
  std::vector<ReconcileEvent> reconcile_events_;
};

TEST(XServiceClientPrefillWatchTest, SeedsActivePeersAndDispatchesWatchEvents) {
  FakeRegistry registry;
  etcd::SyncClient writer(registry.address());
  const std::string prefill_json =
      nlohmann::json{{"name", "127.0.0.1:8001"}, {"incarnation_id", "inc-p1"}}
          .dump();
  const std::string mix_json =
      nlohmann::json{{"name", "127.0.0.1:8002"}, {"incarnation_id", "inc-m1"}}
          .dump();
  const auto p_put = writer.put(
      std::string(etcd_schema::kPrefillInstancePrefix) + "127.0.0.1:8001",
      prefill_json);
  ASSERT_TRUE(p_put.is_ok());
  const int64_t p1_rev = p_put.index();
  const auto m_put = writer.put(
      std::string(etcd_schema::kMixInstancePrefix) + "127.0.0.1:8002",
      mix_json);
  ASSERT_TRUE(m_put.is_ok());
  const int64_t m1_rev = m_put.index();

  auto client = XServiceClientTestPeer::make_client();
  ASSERT_TRUE(client->init(registry.address(), "127.0.0.1:9000"));
  EXPECT_FALSE(client->get_incarnation_id().empty());

  // Authoritative etcd lookup returns exact incarnation and create_revision.
  const PrefillLookupResult found_p1 =
      client->lookup_prefill_registration("127.0.0.1:8001");
  EXPECT_EQ(found_p1.status, PrefillLookupStatus::kFound);
  EXPECT_EQ(found_p1.registration, (PrefillRegistration{"inc-p1", p1_rev}));
  const PrefillLookupResult missing =
      client->lookup_prefill_registration("127.0.0.1:8099");
  EXPECT_EQ(missing.status, PrefillLookupStatus::kNotFound);

  RecordingPeerScheduler scheduler;
  client->set_scheduler(&scheduler);
  const int64_t rev_before_watch = registry.current_revision();
  client->watch_prefill_instances();

  const auto seeded = scheduler.up_events();
  ASSERT_EQ(seeded.size(), 2u);
  auto has_seeded = [&](const RecordingPeerScheduler::UpEvent& expected) {
    return std::find(seeded.begin(), seeded.end(), expected) != seeded.end();
  };
  EXPECT_TRUE(
      has_seeded({"127.0.0.1:8001", "inc-p1", p1_rev, /*seed_only=*/true}));
  EXPECT_TRUE(
      has_seeded({"127.0.0.1:8002", "inc-m1", m1_rev, /*seed_only=*/true}));

  // Verify watches start at snapshot_revision + 1 to eliminate snapshot/watch
  // gaps.
  auto wait_for_watches = [&](size_t min_prefill_watches) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
      size_t count = 0;
      for (const auto& w : registry.recorded_watches()) {
        if (w.key == etcd_schema::kPrefillInstancePrefix ||
            w.key == etcd_schema::kMixInstancePrefix) {
          ++count;
        }
      }
      if (count >= min_prefill_watches) {
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
  };
  ASSERT_TRUE(wait_for_watches(2));
  for (const auto& w : registry.recorded_watches()) {
    if (w.key == etcd_schema::kPrefillInstancePrefix ||
        w.key == etcd_schema::kMixInstancePrefix) {
      EXPECT_EQ(w.start_revision, rev_before_watch + 1);
    }
  }

  // Delete peer 8001 and drop active watch streams; XServiceClient must
  // resync via reconcile_prefill_instances and re-watch from the new revision.
  ASSERT_TRUE(writer
                  .rm(std::string(etcd_schema::kPrefillInstancePrefix) +
                      "127.0.0.1:8001")
                  .is_ok());
  const int64_t rev_after_delete = registry.current_revision();
  registry.drop_active_watches();
  const auto resync_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (scheduler.reconcile_events().empty() &&
         std::chrono::steady_clock::now() < resync_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const auto reconciles = scheduler.reconcile_events();
  ASSERT_FALSE(reconciles.empty());
  EXPECT_GE(reconciles.back().snapshot_revision, rev_after_delete);
  EXPECT_FALSE(reconciles.back().live_peers.contains("127.0.0.1:8001"));
  ASSERT_TRUE(reconciles.back().live_peers.contains("127.0.0.1:8002"));
  EXPECT_EQ(reconciles.back().live_peers.at("127.0.0.1:8002"),
            (PrefillRegistration{"inc-m1", m1_rev}));
  ASSERT_TRUE(wait_for_watches(4));
  bool saw_resynced_watch = false;
  for (const auto& w : registry.recorded_watches()) {
    if (w.key == etcd_schema::kPrefillInstancePrefix &&
        w.start_revision == rev_after_delete + 1) {
      saw_resynced_watch = true;
    }
  }
  EXPECT_TRUE(saw_resynced_watch);

  // Simulated namespaced PUT and DELETE events with revisions.
  const std::string ns_prefix = "cluster-a/";
  XServiceClientTestPeer::dispatch_prefill_watch_event(
      *client,
      etcd_schema::kPrefillInstancePrefix,
      /*is_put=*/true,
      ns_prefix + etcd_schema::kPrefillInstancePrefix + "127.0.0.1:8003",
      nlohmann::json{{"name", "127.0.0.1:8003"}, {"incarnation_id", "inc-p3"}}
          .dump(),
      /*prev_raw_key=*/"",
      /*prev_payload=*/"",
      ns_prefix.size(),
      /*event_revision=*/100);
  XServiceClientTestPeer::dispatch_prefill_watch_event(
      *client,
      etcd_schema::kPrefillInstancePrefix,
      /*is_put=*/false,
      ns_prefix + etcd_schema::kPrefillInstancePrefix + "127.0.0.1:8001",
      /*payload=*/"",
      /*prev_raw_key=*/"",
      /*prev_payload=*/"",
      ns_prefix.size(),
      /*event_revision=*/101);
  XServiceClientTestPeer::dispatch_prefill_watch_event(
      *client,
      etcd_schema::kMixInstancePrefix,
      /*is_put=*/false,
      /*raw_key=*/"",
      /*payload=*/"",
      ns_prefix + etcd_schema::kMixInstancePrefix + "127.0.0.1:8002",
      mix_json,
      ns_prefix.size(),
      /*event_revision=*/102);

  const auto ups = scheduler.up_events();
  ASSERT_EQ(ups.size(), 3u);
  EXPECT_EQ(ups[2],
            (RecordingPeerScheduler::UpEvent{
                "127.0.0.1:8003", "inc-p3", 100, /*seed_only=*/false}));
  const auto downs = scheduler.down_events();
  ASSERT_EQ(downs.size(), 2u);
  EXPECT_EQ(downs[0],
            (RecordingPeerScheduler::DownEvent{"127.0.0.1:8001", "", 101}));
  EXPECT_EQ(
      downs[1],
      (RecordingPeerScheduler::DownEvent{"127.0.0.1:8002", "inc-m1", 102}));

  // clear_scheduler detaches notifications cleanly.
  client->clear_scheduler(&scheduler);
  XServiceClientTestPeer::dispatch_prefill_watch_event(
      *client,
      etcd_schema::kPrefillInstancePrefix,
      /*is_put=*/false,
      std::string(etcd_schema::kPrefillInstancePrefix) + "127.0.0.1:8003",
      "",
      "",
      "",
      0,
      103);
  EXPECT_EQ(scheduler.down_events().size(), 2u);

  client->shutdown();
}

}  // namespace
}  // namespace xllm
