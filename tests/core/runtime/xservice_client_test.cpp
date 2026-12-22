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

#include <brpc/controller.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <etcd/SyncClient.hpp>
#include <etcd/v3/action_constants.hpp>
#include <functional>
#include <future>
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
#include "tests/core/common/etcd_registry_fixture.h"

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

  static void reject_master(XServiceClient& client, const std::string& reason) {
    client.note_master_failure("REMOTE_REJECTED", reason, 1);
  }

  static bool with_master(
      XServiceClient& client,
      const std::function<void(xllm_service::proto::XllmRpcService_Stub*)>& fn,
      std::string* addr) {
    return client.with_master_stub(fn, addr);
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

TEST(XServiceClientPrefillWatchTest,
     SeedsActivePeersAndDispatchesWatchEvents) {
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
  EXPECT_TRUE(has_seeded(
      {"127.0.0.1:8001", "inc-p1", p1_rev, /*seed_only=*/true}));
  EXPECT_TRUE(has_seeded(
      {"127.0.0.1:8002", "inc-m1", m1_rev, /*seed_only=*/true}));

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
  ASSERT_TRUE(
      writer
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
  EXPECT_EQ(ups[2], (RecordingPeerScheduler::UpEvent{
                        "127.0.0.1:8003", "inc-p3", 100, /*seed_only=*/false}));
  const auto downs = scheduler.down_events();
  ASSERT_EQ(downs.size(), 2u);
  EXPECT_EQ(downs[0],
            (RecordingPeerScheduler::DownEvent{"127.0.0.1:8001", "", 101}));
  EXPECT_EQ(downs[1], (RecordingPeerScheduler::DownEvent{
                          "127.0.0.1:8002", "inc-m1", 102}));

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
