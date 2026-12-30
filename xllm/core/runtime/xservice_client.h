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

#pragma once
#include <brpc/channel.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/etcd_client.h"
#include "core/common/etcd_schema.h"
#include "core/runtime/brpc_state_watch.h"
#include "core/runtime/engine_state_sampler.h"
#include "core/runtime/kv_event_publisher.h"
#include "core/runtime/provider_contract.h"
#include "distributed_runtime/engine.h"
#include "forward_params.h"
#include "framework/block/block_manager_pool.h"
#include "framework/prefix_cache/prefix_cache_journal.h"
#include "framework/request/request_output.h"
#include "scheduler/scheduler.h"
#include "xservice.pb.h"
namespace xllm {

class ZmqKVPublisher;

class XServiceClient {
 public:
  static XServiceClient* get_instance() {
    static XServiceClient xservice_client;
    return &xservice_client;
  }

  ~XServiceClient();
  bool init(const std::string& etcd_addr,
            const std::string& instance_name = "",
            BlockManagerPool* block_manager_pool = nullptr,
            const std::string& etcd_namespace = "");
  void shutdown();
  // Stop readers of borrowed scheduler/engine/cache pointers before their
  // owners are destroyed. Keep output RPC channels alive while callbacks drain.
  void stop_background_workers();
  void set_scheduler(SchedulerBase* scheduler);
  void clear_scheduler(SchedulerBase* expected);
  // Watch Prefill/Mix peer registrations in etcd so Decode can reclaim waiting
  // KV reservations when a Prefill process crashes or restarts.
  void watch_prefill_instances();
  void set_engine(Engine* engine);
  // Borrowed from Master before init; background readers stop before teardown.
  void set_rate_limiter(RateLimiter* rate_limiter);
  // Immutable discovery profile for one-shot engines. Real node selection and
  // in-flight admission stay in xllm-service. Must be set before init().
  void set_one_shot_engine_profile(uint32_t device_count, uint32_t tp_size);
  bool initialize_done() { return initialize_done_.load() && !exited_.load(); }

  std::string get_instance_name();
  std::string get_incarnation_id() const;
  int64_t get_registration_revision() const;
  // Looks up a Prefill/Mix peer's authoritative registration in etcd.
  PrefillLookupResult lookup_prefill_registration(
      const std::string& instance_name);
  void register_instance(const InstanceInfo& instance_info);
  // Called while Watch RPCs can still renew with the drain cursor.
  void announce_pd_drain();
  // Deletes this process's instance key. Remote machines treat its absence as
  // the signal that the whole instance must stop together.
  void withdraw_instance_registration();
  void heartbeat();
  std::optional<std::pair<proto::ProviderDescriptor, std::string>>
  registered_provider_snapshot() const;
  // New PD reservations require live membership. Cleanup may outlive it.
  bool accepts_pd_reservation(const std::string& incarnation) const {
    std::lock_guard<std::mutex> lock(registration_mutex_);
    return !exited_.load() && register_done_.load() &&
           registration_revision_ > 0 && !incarnation.empty() &&
           incarnation == incarnation_id_;
  }
  bool matches_cleanup_incarnation(const std::string& incarnation) const;
  bool retire_pd_reservation(const std::string& target,
                             const std::string& uid,
                             const std::string& incarnation,
                             const std::string& request,
                             const std::string& reservation);
  bool retire_pd_probe(const std::string& id,
                       const std::string& incarnation,
                       const std::string& terminated_decode = {});
  // Full latest sample with local residence folded into its published age.
  // Membership/shutdown gates apply to every reader; this grants no credit.
  std::optional<proto::EngineState> engine_state_snapshot() const;
  std::optional<PublishedEngineState> published_engine_state(
      uint64_t after_sequence = 0) const;

  // Heartbeat-only production cannot satisfy a direct long poll.
  bool engine_state_watch_enabled() const {
    return !exited_.load(std::memory_order_acquire) &&
           engine_state_sample_interval_ms_ > 0;
  }
  // The accepted stream is owned by the publisher until revocation or stop.
  bool subscribe_kv_events(brpc::Controller& controller,
                           const proto::KVEventSubscription& request) {
    return kv_publisher_.accept(controller, request);
  }
  // The caller retains request/response ownership. Waiting yields a bthread;
  // every path releases its single-flight slot before returning. RPC adapters
  // keep their completion guard until this method returns.
  void watch_engine_state(const proto::EngineStateWatchRequest& request,
                          proto::EngineStateWatchResponse* response,
                          const std::function<bool()>& cancelled = {});
  // Prefill may wait for transport recovery before making a D reservation.
  // A successful lookup response is authoritative, including a missing peer.
  InstanceInfo get_instance_info(const std::string& instance_name,
                                 int32_t recovery_budget_ms = 0,
                                 const std::function<bool()>& cancelled = {});
  std::vector<std::string> get_static_decode_list();
  std::vector<std::string> get_static_prefill_list();

  // response generation tokens to xllm service
  std::vector<bool> generations(const std::vector<RequestOutput>& outputs);
  proto::KVCacheSnapshotPage get_kv_cache_snapshot(
      const proto::KVCacheSnapshotRequest& request);

 private:
  friend class XServiceClientTestPeer;

  // lifecycle_mutex_ must be held; output channels remain alive for callbacks.
  void stop_background_workers_locked();
  bool register_instance_with_retry(const std::string& key,
                                    const std::string& value,
                                    int64_t* registration_revision = nullptr);
  bool reconcile_registration();
  void reconcile_registration_loop();
  void start_kv_event_workers();
  void kv_event_loop();
  void kv_report_loop();
  bool start_kv_transport(int32_t offset, bool pd_cache);
  void start_engine_state_sampler();
  EngineStateSampler::Source sampling_source() const;
  std::shared_ptr<EngineStatePublisher> live_publisher() const;
  // Check the local process and the discovered Router, independent of leader
  // discovery. Subscription scope and TTL belong to the Router's Delta view.
  bool matches_state_subscriber(const proto::EngineStateSubscription& scope);
  bool sync_and_watch_prefill_instances(bool is_resync);
  void schedule_prefill_watch_resync(uint64_t expected_generation = 0);
  void prefill_watch_resync_loop();

  void note_master_failure(const std::string& reason,
                           const std::string& detail,
                           uint64_t consecutive_failures);
  void start_master_watch(int64_t snapshot_revision);
  void reconcile_master_loop(std::chrono::milliseconds interval);
  bool refresh_master(const std::string& trigger, bool rebuild, bool* changed);
  bool sync_service_members(bool rebuild);
  void reconcile_service_members(std::chrono::milliseconds interval);
  void handle_prefill_instance_event(const std::string& key_prefix,
                                     bool is_put,
                                     const std::string& raw_key,
                                     const std::string& payload,
                                     const std::string& prev_raw_key,
                                     const std::string& prev_payload,
                                     uint64_t prefix_len,
                                     int64_t event_revision = 0);
  void notify_prefill_instance_up(const std::string& instance_name,
                                  const std::string& incarnation_id,
                                  int64_t registration_revision = 0,
                                  bool seed_only = false);
  void notify_prefill_instance_down(const std::string& instance_name,
                                    const std::string& incarnation_id,
                                    int64_t revision = 0);
  void notify_reconcile_prefill_instances(
      const std::unordered_map<std::string, PrefillRegistration>& live_peers,
      int64_t snapshot_revision);

  // connect to specific xllm_service
  bool connect_to_xservice(const std::string& xservice_addr,
                           bool quiet = false);

  // remove the connection to specific xllm_service
  void disconnect_xservice(const std::string& xservice_addr);

  proto::KVStreamIdentity kv_stream_identity() const;
  proto::KVEventBatch make_kv_event_batch(const PrefixCacheEvents& events);
  proto::KVCacheSnapshotPage prefix_cache_snapshot_to_proto(
      const PrefixCacheSnapshot& snapshot) const;
  void note_kv_push_result(bool success,
                           uint64_t commit_version,
                           const std::string& error);

  // Return whether the RPC was issued. Callers classify transport and
  // application failures separately.
  bool send_heartbeat(const xllm_service::proto::HeartbeatRequest& request,
                      brpc::Controller& controller,
                      xllm_service::proto::Status& response,
                      std::string& master_addr);

  // Keep the selected channel alive, without holding the routing lock in RPC.
  bool with_master_stub(
      const std::function<void(xllm_service::proto::XllmRpcService_Stub*)>& fn,
      std::string* master_addr,
      bool quiet = false);

  // find stub by address, caller should hold mutex_
  xllm_service::proto::XllmRpcService_Stub* find_stub_locked(
      const std::string& xservice_addr);

 private:
  XServiceClient() = default;

  std::atomic_bool exited_{false};
  std::atomic_bool register_done_{false};
  // Serialize initialization, membership changes and teardown. Join
  // background workers before initializing resources for another master.
  std::mutex lifecycle_mutex_;
  std::atomic_bool initialize_done_{false};
  std::string instance_name_;
  // Stable for one initialized owner. Reinitialization gets a fresh identity
  // so Service cannot confuse the replacement with the retired owner.
  std::string incarnation_id_;
  int64_t registration_revision_ = 0;
  std::string registration_key_;

  std::string master_xservice_addr_;

  std::string master_service_key_ = etcd_schema::kDefaultMasterServiceKey;
  std::string xservices_key_prefix_ = etcd_schema::kDefaultRouterMemberPrefix;
  std::unordered_map<std::string, std::shared_ptr<brpc::Channel>>
      xservice_channels_;
  std::unordered_map<std::string,
                     std::unique_ptr<xllm_service::proto::XllmRpcService_Stub>>
      xservice_stubs_;
  // Only the discovery worker publishes addresses after startup. RPC and
  // watch callbacks coalesce hints under kv_event_wait_mutex_ without I/O.
  std::thread master_thread_;
  std::thread member_thread_;
  std::condition_variable member_cv_;
  bool member_changed_ = false;
  bool member_disconnected_ = false;
  // The member worker publishes this snapshot under mutex_ for Watch readers.
  std::unordered_map<std::string, int64_t> service_members_;
  std::chrono::steady_clock::time_point service_members_valid_until_{};
  std::condition_variable master_cv_;
  bool master_event_ = false;
  bool master_disconnected_ = false;
  std::string master_refresh_reason_;
  std::unique_ptr<std::thread> heartbeat_thread_;
  struct RegistrationWakeup {
    std::mutex mutex;
    std::condition_variable cv;
    bool pending = false;
  };
  std::shared_ptr<RegistrationWakeup> registration_wakeup_;
  std::unique_ptr<std::thread> reconcile_thread_;
  std::unique_ptr<std::thread> kv_event_thread_;
  std::thread kv_report_thread_;
  int32_t kv_event_publish_interval_ms_ = 5;
  int32_t engine_state_sample_interval_ms_ = 0;
  BrpcStateWatch brpc_watch_{
      {[this](uint64_t after) { return published_engine_state(after); },
       [this](const auto& scope) { return matches_state_subscriber(scope); },
       [this] { return engine_state_watch_enabled(); }}};
  std::atomic<bool> kv_journal_active_{false};
  KVEventPublisher kv_publisher_{
      [this](const auto& scope) {
        return kv_journal_active_.load(std::memory_order_acquire) &&
               brpc_watch_.has_live_watch(scope);
      },
      [this](const auto& scope) {
        return brpc_watch_.has_live_watch(scope, /*renewal=*/true);
      }};
  std::shared_ptr<ZmqKVPublisher> zmq_publisher_;
  EngineStateSampler sampler_{[this] { return sampling_source(); },
                              [this] { brpc_watch_.notify_sample(); }};
  std::unique_ptr<std::thread> prefill_watch_resync_thread_;

  struct WatchResyncState {
    std::mutex mutex;
    std::condition_variable cv;
    bool stopped = false;
    bool resync_requested = false;
    uint64_t generation = 0;
  };
  std::shared_ptr<WatchResyncState> watch_resync_state_;
  // Serializes initial seeding, timer recovery and final retirement.
  std::mutex prefill_sync_mutex_;

  std::shared_mutex mutex_;
  mutable std::mutex registration_mutex_;
  mutable std::mutex scheduler_mutex_;
  mutable std::mutex etcd_client_mutex_;
  std::mutex kv_event_wait_mutex_;
  std::condition_variable kv_event_wait_cv_;
  // Only the Coordinator reporter owns this failure state and cursor.
  // Only the previous push is remembered. A failed push replaces this
  // record. A successful push clears it. The journal only supplies events
  // and the resident version.
  std::optional<uint64_t> kv_failed_commit_version_;
  std::string kv_failed_commit_error_;
  uint64_t kv_last_pushed_version_ = 0;
  brpc::ChannelOptions chan_options_;
  std::shared_ptr<EtcdClient> etcd_client_;
  BlockManagerPool* block_manager_pool_ = nullptr;  // not own
  uint32_t one_shot_device_count_ = 0;
  uint32_t one_shot_tp_size_ = 0;
  RateLimiter* rate_limiter_ = nullptr;  // Master-owned, shared with Decode.
  SchedulerBase* scheduler_ = nullptr;   // not own
  Engine* engine_ =
      nullptr;  // not own; model and tokenizer args for registration
  std::shared_ptr<EngineStatePublisher> engine_state_publisher_;
  std::optional<proto::ProviderDescriptor> provider_descriptor_;
};

// Builds the in-process instance record from a GetInstanceInfo response.
//
// `kv_split_size` is copied verbatim so that proto3's 0 -- "the field was not
// present" -- stays distinguishable from a declared 1. Collapsing the two is a
// silent mis-addressing risk: the transfer plan keys on the peer's DECLARED
// width, and a peer that never declared one must be refused, not assumed to be
// 1. See plan_kv_split_widths(). `cp_index_write_mode` follows the same
// verbatim contract for the write mode.
InstanceInfo instance_info_from_proto(
    const xllm_service::proto::InstanceMetaInfo& response);

}  // namespace xllm
