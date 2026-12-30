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

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <brpc/channel.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "disagg_pd.pb.h"
#include "framework/kv_cache_transfer/kv_cache_transfer.h"
#include "framework/request/request.h"
#include "framework/tokenizer/tokenizer.h"
#include "runtime/xservice_client.h"
#include "scheduler/continuous_scheduler.h"
#include "scheduler/pd_probe_tracker.h"
#include "scheduler/pd_release_ledger.h"
#include "server/xllm_server_registry.h"
#include "util/blockingconcurrentqueue.h"
#include "util/threadpool.h"

namespace xllm {
namespace pd_dispatch {
using RequestPtr = std::shared_ptr<Request>;
// Returns true when |a| has lower scheduling priority than |b| (i.e. |a|
// should be dispatched after |b|).  std::priority_queue is a max-heap, so the
// comparator that returns true for "lower priority" places the highest-priority
// request on top.  Ordering mirrors the original
// wait_dequeue_timed(online) / try_dequeue(offline) loop:
//   1. online requests always come before offline ones, and
//   2. within each group the earliest created_time wins.
struct RequestPriorityComparator {
  bool operator()(const RequestPtr& a, const RequestPtr& b) const {
    const bool a_online = !a->offline();
    const bool b_online = !b->offline();
    if (a_online != b_online) {
      return !a_online;
    }
    return a->created_time() > b->created_time();
  }
};

// Every entry path (including completed lookups) contributes its original
// deadline. A stale lower bound after pop only triggers one early rebuild.
class PendingQueue {
 public:
  void push(RequestPtr request) {
    earliest_ =
        std::min(earliest_, request->state().pd_decode_admission_deadline);
    ready_.push(std::move(request));
  }

  bool empty() const { return ready_.empty(); }
  const RequestPtr& top() const { return ready_.top(); }
  void pop() { ready_.pop(); }

  template <typename Discard>
  void sweep(bool cancellation, const Discard& discard) {
    if (!cancellation && RequestTiming::Clock::now() < earliest_) {
      return;
    }
    PendingQueue live;
    while (!empty()) {
      auto request = top();
      pop();
      if (!discard(request)) {
        live.push(std::move(request));
      }
    }
    *this = std::move(live);
  }

 private:
  RequestTiming::TimePoint earliest_ = RequestTiming::TimePoint::max();
  std::priority_queue<RequestPtr,
                      std::vector<RequestPtr>,
                      RequestPriorityComparator>
      ready_;
};

}  // namespace pd_dispatch

// AddNewRequests uses 404 for a definitive temporary capacity refusal.
inline constexpr int32_t kDecodeBusyStatusCode = 404;
inline constexpr int32_t kDecodeAddNewPromptTooLongStatusCode = 413;
// Both failures are permanent. Keep the existing constraint code on the wire.
inline constexpr int32_t kDecodeConstraintRejectedStatusCode = 422;
// The target changed before admission. No reservation was created.
inline constexpr int32_t kDecodeIncarnationMismatchStatusCode = 409;
inline constexpr int32_t kDecodeInvalidRequestStatusCode = 400;

bool is_permanent_rejection(int32_t status_code);

// After permanent rejections, a missing terminal status leaves retry with P.
std::optional<Status> decode_refusal_status(int32_t code,
                                            const RequestState& state);

// Attempts taking at least one second use V1, subject to module verbosity.
bool should_log_prefill_handoff(int32_t outcome_level, int64_t elapsed_us);

bool has_rank_preserving_kv_groups(const proto::DisaggResponse& response);

// The KV-split admission decision one dispatched request resolves to: the
// width plan, the TransferKVInfo mapping claim it licenses, and the rejection
// reason when the width or allocation mapping contract is incompatible.
struct KvSplitDispatchPlan {
  KvSplitWidthPlan plan = KvSplitWidthPlan::UNRECONCILABLE;
  // Whether a TransferKVInfo built from the decode instance's allocation
  // response may claim the rank-local 1:1 mapping. Exact only when a response
  // was passed to resolve_kv_split_plan().
  bool rank_local_mapping = false;
  // Human-readable rejection reason; empty unless the plan is UNRECONCILABLE.
  std::string reason;
};

// KV-split width resolution determines how a PUSH toward `remote_info` may map
// source logical blocks onto the destination's declared block table, and
// assembles the TransferKVInfo rank-local mapping decision from the decode
// instance's allocation `response`.
//
// `src_kv_split_size` / `src_cp_index_write_mode` are the SOURCE's declared
// width and write mode (instance_info_); `remote_info` is the destination's
// registered record. `response` is nullptr until the AddNewRequests RPC has
// returned: only the width plan is known. After the RPC, destination group IDs
// are validated before installing transfer state. KV tables start after their
// shared prefix; other groups start at logical block zero.
KvSplitDispatchPlan resolve_kv_split_plan(
    int32_t src_kv_split_size,
    int32_t src_cp_index_write_mode,
    const InstanceInfo& remote_info,
    const proto::DisaggResponse* response);

class DisaggPDScheduler : public ContinuousScheduler {
 public:
  DisaggPDScheduler(Engine* engine, const Options& options);

  ~DisaggPDScheduler() override;

  bool retire_pd_reservation(const std::string& uid,
                             const std::string& incarnation,
                             const std::string& request,
                             const std::string& reservation) override;
  bool retire_pd_probe(const std::string& id,
                       const std::string& terminated_decode = {}) override;

  void step(const absl::Duration& timeout) override;

  // prefill-1: for prefill send new request to decode
  virtual void dispatch_requests();
  // prefill-2: for prefill send first token to decode
  virtual void prefill_send_first_generation();

  // Verifies Prefill incarnation/revision before Decode KV admission. Reclaims
  // stale waiting reservations from a superseded incarnation up front so a
  // restarted peer can be admitted even when the old incarnation filled KV.
  // Returns false when the incoming incarnation is retired, stale, or an
  // unverified conflict with an active incarnation.
  virtual bool prepare_prefill_reservation(
      const std::string& prefill_instance_name,
      const std::string& prefill_incarnation_id = {},
      int64_t prefill_registration_revision = 0);

  // decode-1: for decode recveive new request from prefill
  virtual bool decode_schedule(std::shared_ptr<Request>& request,
                               const std::string& prefill_instance_name,
                               const std::string& prefill_incarnation_id = {},
                               int64_t prefill_registration_revision = 0,
                               bool* rejected_for_drain = nullptr);
  // decode-2: for decode receive first token from prefill
  virtual bool decode_recv_first_generation(
      const std::string& req_id,
      int64_t token_id,
      bool has_logprob,
      float logprob,
      double time_to_first_token_latency_seconds,
      double upstream_elapsed_seconds,
      std::vector<int64_t> top_tokens,
      std::vector<float> top_logprobs,
      const std::string& kv_cache_transfer_mode,
      std::vector<uint64_t> src_cluster_ids,
      std::vector<std::string> src_addrs,
      std::vector<KVTransferMapping> source_mappings,
      int32_t src_dp_size,
      int32_t src_dp_rank,
      bool prefill_text_withheld,
      torch::Tensor mtp_bootstrap_embedding = torch::Tensor(),
      int32_t num_cached_tokens = 0,
      const proto::RequestPhaseTiming* phase_timing = nullptr,
      std::optional<int32_t> mrope_position_delta = std::nullopt,
      std::optional<uint64_t> confirmed_upstream_output_tokens = std::nullopt,
      const proto::EngineRequestTrace* prefill_engine_trace = nullptr,
      const std::string& rpc_attempt_id = {},
      const proto::RequestObservationContext* rpc_observation = nullptr,
      std::vector<int64_t> queried_token_ids = {},
      std::vector<float> queried_token_logprobs = {});

  // Only consumes a matching waiting reservation, never a running request.
  // `unsafe` comes from the Prefill transfer result: when set, the
  // reservation's target blocks are parked for a lease instead of returning to
  // the pool. `unsafe_leased` reports whether such a lease was actually
  // created.
  bool release_reservation(const std::string& req_id,
                           const std::string& reservation_id,
                           bool unsafe = false,
                           bool* unsafe_leased = nullptr,
                           bool* retirement_confirmed = nullptr,
                           bool retain_proof = false);
  void acknowledge_lease_proof(const std::string& request,
                               const std::string& reservation);

  bool add_request(std::shared_ptr<Request>& request) override;

  // Prefill cancellation signals the exact Router attempt. Decode keeps its
  // existing scheduler-thread cancellation after KV restore/handoff.
  proto::CancelRequestResponse::Result cancel_request(
      const proto::CancelRequestRequest& request);

  // Decode rejects an impossible prompt before attempting a reservation.
  // Otherwise admit using current cache pressure and the usual allocation.
  DecodeAdmissionResult try_admit(const std::shared_ptr<Request>& request);

  bool enable_schedule_overlap() { return options_.enable_schedule_overlap(); };

  int64_t num_speculative_tokens() const {
    return options_.num_speculative_tokens();
  }

  void get_latency_metrics(std::vector<int64_t>& ttft,
                           std::vector<int64_t>& tbt) override;

  // Called before stopping the scheduling loop and cleanup RPCs.
  void withdraw_and_drain_links();
  bool draining_requests() const { return link_shutdown_.load(); }

  // Concurrent identical RPCs share one physical handshake and result.
  void link_instance_async(const proto::InstanceClusterInfo& request,
                           std::function<void(bool)> complete);
  bool link_instance(const proto::InstanceClusterInfo& request,
                     std::optional<uint64_t> expected_epoch = std::nullopt);
  bool link_instance(const std::string& instance_name,
                     const std::vector<uint64_t>& cluster_ids,
                     const std::vector<std::string>& addrs,
                     const std::vector<uint16_t>& ports,
                     const int32_t dp_size,
                     const int32_t src_kv_split_size,
                     const std::string& prefill_incarnation_id = {},
                     int64_t prefill_registration_revision = 0);

  // A graph change must never revoke the Prefill registration or its requests.
  bool retire_link(const proto::InstanceClusterInfo& request,
                   std::string* reason = nullptr);

  bool unlink_instance(const std::string& instance_name,
                       const std::vector<uint64_t>& cluster_ids,
                       const std::vector<std::string>& addrs,
                       const std::vector<uint16_t>& ports,
                       const int32_t dp_size,
                       const int32_t src_kv_split_size,
                       const std::string& prefill_incarnation_id = {},
                       int64_t prefill_registration_revision = 0);

  void on_prefill_instance_up(const std::string& instance_name,
                              const std::string& incarnation_id,
                              int64_t registration_revision = 0,
                              bool seed_only = false) override;

  void on_prefill_instance_down(const std::string& instance_name,
                                const std::string& incarnation_id,
                                int64_t revision = 0) override;

  void reconcile_prefill_instances(
      const std::unordered_map<std::string, PrefillRegistration>& live_peers,
      int64_t snapshot_revision) override;

 protected:
  DisaggPDScheduler(Engine* engine,
                    const Options& options,
                    bool start_services);

  std::vector<std::shared_ptr<Request>> on_prefill_requests_completed(
      std::vector<std::shared_ptr<Request>> requests) override;
  void prefill_send_first_generation_for_requests(
      std::vector<std::shared_ptr<Request>>& candidate_requests,
      bool require_committed_generation = false);
  void send_prefill_first_generation(
      const std::shared_ptr<Request>& request,
      proto::EngineRequestTrace* prefill_trace,
      RequestTiming::TimePoint queued_at,
      RequestTiming::TimePoint response_ready_at);
  void wait_prefill_handoffs() override;
  void process_overlap_batch_result(
      std::span<const std::shared_ptr<Request>> dispatched_requests) override;
  void prefill_send_first_generation(
      std::vector<std::shared_ptr<Request>>& completed_requests);
  void release_failed_request(const std::shared_ptr<Request>& request) override;

  // Publishes the local request after Decode has reserved its KV blocks.
  // Failure releases that reservation and terminates the request on Prefill.
  bool submit_reserved_prefill(const std::shared_ptr<Request>& request);
  bool reject_queued_request(const std::shared_ptr<Request>& request) override;

  // Fail a request whose kv_split pair resolve_kv_split_plan marked
  // UNRECONCILABLE.
  void reject_unreconcilable_kv_split(const std::shared_ptr<Request>& request,
                                      const std::string& instance_name,
                                      const std::string& reason,
                                      bool release_prefill_blocks);

  // Caller-safe snapshot of a destination's registered record, taken under
  // instance_channel_map_mutex_: check_remote_instance_info inserts into
  // remote_instances_info_ on the RPC thread, so an
  // unlocked operator[] read races the map's rehash -- and for a missing
  // key operator[] would INSERT a default record (kv_split_size = 1,
  // empty name), silently flipping the width gate's failure direction to
  // "admit". Dispatch paths take one snapshot per request before the
  // width gate and carry it through the response handling, so the push
  // defense sees exactly the record the gate validated. std::nullopt when
  // the instance has no record (unlinked, or the cached channel predates
  // registration) -- callers must fail closed on that.
  std::optional<InstanceInfo> locked_remote_instance_info(
      const std::string& instance_name);

  // The full KV-split admission sequence every dispatch path runs before
  // touching a destination: snapshot the peer's registered record under the
  // registry lock, fail closed when the record is missing (the request is
  // already failed through process_failed_request), resolve the width plan
  // through resolve_kv_split_plan, and reject through
  // reject_unreconcilable_kv_split when the pair is UNRECONCILABLE. Returns
  // the snapshot on success.
  std::optional<InstanceInfo> admit_kv_split_request(
      const std::shared_ptr<Request>& request,
      const std::string& instance_name,
      bool release_prefill_blocks);

  // Caller holds received_request_map_mutex_. Deallocation stays outside it.
  std::shared_ptr<Request> take_waiting_request(const std::string& req_id);
  // Caller holds received_request_map_mutex_. Every exit that destroys a
  // waiting reservation must route through this: an unsafe reservation is
  // parked in kv_unsafe_leases_ and returns true; safe reservations return
  // false and stay owned by the caller (release resets them, unlink only drops
  // its reference).
  bool lease_waiting_reservation_if_unsafe_locked(
      const std::string& req_id,
      const std::shared_ptr<Request>& request,
      absl::Time now,
      bool unsafe);
  // Caller holds received_request_map_mutex_.
  void prune_cancelled_reservations(absl::Time now);

  // Returns waiting reservations whose TTL has elapsed without receiving
  // FirstGeneration or ReleaseReservation.
  void release_expired_waiting_reservations(absl::Time now = absl::Now());
  // Returns blocks held past their unsafe-transfer lease. Runs every scheduler
  // step so an expired lease is returned without waiting for new traffic.
  void release_expired_kv_unsafe_leases(absl::Time now = absl::Now());
  // Caller holds received_request_map_mutex_; check and insertion must be
  // atomic with respect to release_reservation.
  bool is_cancelled_reservation(const Request& request);
  bool is_cancelled_reservation_locked(const Request& request) const;
  bool is_retired_prefill_incarnation_locked(const std::string& instance_name,
                                             const std::string& incarnation_id,
                                             absl::Time now) const;
  bool has_identified_waiting_reservations_locked(
      const std::string& instance_name) const;
  // Reclaims a single waiting reservation under received_request_map_mutex_.
  bool reclaim_waiting_reservation_locked(
      const std::string& req_id,
      absl::Time now,
      bool tombstone_reservation,
      bool unsafe,
      std::vector<std::shared_ptr<Request>>* to_reset,
      std::vector<std::shared_ptr<Request>>* to_release_admission);
  // Resets non-leased reclaimed requests and batch-releases DecodeAdmission
  // reserve outside received_request_map_mutex_.
  void finish_reclaimed_reservations(
      const std::vector<std::shared_ptr<Request>>& to_reset,
      const std::vector<std::shared_ptr<Request>>& to_release_admission);
  bool observe_prefill_instance_up_internal(const std::string& instance_name,
                                            const std::string& incarnation_id,
                                            int64_t registration_revision,
                                            bool seed_only);
  size_t reclaim_prefill_reservations_locked(
      const std::string& instance_name,
      const std::optional<std::string>& matching_incarnation_id,
      const std::optional<std::string>& exclude_incarnation_id,
      absl::Time now,
      bool tombstone_reservations,
      bool reclaim_empty_incarnation,
      std::vector<std::shared_ptr<Request>>* to_reset,
      std::vector<std::shared_ptr<Request>>* to_release_admission);

  void do_permanent_rejection(
      const std::shared_ptr<Request>& request,
      int32_t status_code = kDecodeAddNewPromptTooLongStatusCode);

  void enqueue_ready_request(std::shared_ptr<Request> request) override;
  bool overlaps_decode_admission(const Request& request) const override;
  bool enqueue_input_ready_request(std::shared_ptr<Request> request) override;
  bool admit_decode_grant(std::shared_ptr<Request> request);

  // Pre-execute prefill requests of different lengths at startup and obtain the
  // corresponding TTFT for calculating the estimated TTFT of requests.
  void profile_ttft();

  void profile_tpot();

  void cache_prefill_blocks(Request* request);

  void restore_disaggregated_latency(Request* request,
                                     double time_to_first_token_latency_seconds,
                                     double upstream_elapsed_seconds);

  // check remote instance info, if not exist, get from master service
  bool check_remote_instance_info(const std::string& instance_name,
                                  int64_t timeout_ms);

  // create rpc channel to remote instance,
  // we can get remote instance info from master service.
  std::shared_ptr<proto::DisaggPDService_Stub> create_rpc_channel(
      const std::string& instance_name,
      std::optional<RequestTiming::TimePoint> deadline = std::nullopt);

  virtual void start_rpc_server();

  // Initialize RPC server and xservice client
  // This method waits for the RPC server to be initialized and sets up the
  // xservice client connection.
  void initialize_rpc_server(const std::string& server_name);

  // Register instance information including name, RPC address, type, and cache
  // info
  void register_instance_info(const std::string& server_name, Engine* engine);

  void update_token_latency_metrics(std::vector<Sequence*>& sequences) override;

  // remote instance name(ID) -> instance info
  std::unordered_map<std::string, InstanceInfo> remote_instances_info_;

  // rpc server for prefill/decode instance
  std::unique_ptr<std::thread> rpc_server_thread_;

  // request_id -> brpc channel
  // brpc channel is connected to remote instance rpc server
  std::unordered_map<std::string, std::shared_ptr<proto::DisaggPDService_Stub>>
      req_to_channel_map_;
  std::unordered_map<std::string, std::shared_ptr<proto::DisaggPDService_Stub>>
      instance_channel_map_;
  std::mutex req_to_channel_map_mutex_;
  std::mutex instance_channel_map_mutex_;

  // for prefill, dispatch request to Decode instance
  std::unique_ptr<std::thread> dispatch_thread_;

  moodycamel::BlockingConcurrentQueue<std::shared_ptr<Request>>
      prefill_request_queue_;
  // Ordinary PD offline work is only popped after the online wait expires.
  // Its FIFO permits removing cancelled waiters without dispatching live ones.
  std::mutex offline_dispatch_waiters_mutex_;
  std::deque<std::shared_ptr<Request>> offline_dispatch_waiters_;

  // Retry order follows refusal time, not the original admission deadline.
  // Sweep only when cancellation or the earliest deadline requires it.
  void sweep_dispatch_retries(std::deque<std::shared_ptr<Request>>& retries,
                              RequestTiming::TimePoint& earliest,
                              bool cancellation);

  // Preserve online priority and alternate equal-priority work once due.
  static bool should_dispatch_retry(const Request* ready,
                                    const Request& retry,
                                    bool last_was_retry,
                                    RequestTiming::TimePoint now);

  // Only for a cancelled or already expired waiter owned by this thread.
  void finish_dispatch_waiter(const std::shared_ptr<Request>& request,
                              std::optional<int64_t> lookup_us = std::nullopt);
  void sweep_offline_dispatch_waiters(bool cancellation);
  // Protected by offline_dispatch_waiters_mutex_. A popped head may leave an
  // earlier bound, which only causes an extra sweep.
  RequestTiming::TimePoint offline_waiter_deadline_ =
      RequestTiming::TimePoint::max();
  std::shared_ptr<Request> pop_offline_dispatch_waiter();

  // Independently consumed by the dispatch thread, not the batch scheduler.
  std::atomic<bool> prefill_dispatch_cancel_pending_{false};
  std::atomic<size_t> dispatch_waiting_requests_{0};
  std::atomic<size_t> dispatch_active_requests_{0};
  std::atomic<size_t> kv_preparing_requests_{0};
  bool discard_cancelled_dispatch_request(
      const std::shared_ptr<Request>& request);
  void _fail_queued_prefill(const std::shared_ptr<Request>& request,
                            Status status);
  // Positive RPC budget, or zero after terminating an expired admission.
  int64_t _decode_admission_timeout_or_fail(
      const std::shared_ptr<Request>& request);
  void append_request_queue_metrics(
      std::vector<std::pair<std::string, size_t>>& queues) override;

  // Use a threadpool to handle prefill-completed requests. MUST stay
  // single-threaded: wait_prefill_handoffs() fences completion by posting an
  // empty FIFO task, which only proves "all prior tasks done" with one worker.
  ThreadPool prefill_threadpool_{/*num_threads=*/1,
                                 /*cpu_binding=*/false,
                                 /*pool_name=*/"DisaggPDScheduler.prefill"};

  // Release retries must not delay FirstGeneration or local KV reclamation.
  // MUST stay single-threaded for the same FIFO fence reason (see
  // wait_prefill_handoffs).
  // Declared before the pool so the last release can still decrement it.
  void schedule_release(PdReleaseLedger::Entry entry);
  void notify_reservation_released(const Request& request);
  PdReleaseLedger release_ledger_;
  void expire_pd_probes();
  PdProbeTracker<Request> probe_tracker_;
  // Only step() samples physical owners, including requests held by a lease.
  PdProbeTracker<Request>::Counts probe_counts_;
  uint64_t next_probe_check_ms_ = 0;
  uint64_t next_release_sample_ms_ = 0;
  ThreadPool reservation_release_threadpool_{
      /*num_threads=*/1,
      /*cpu_binding=*/false,
      /*pool_name=*/"DisaggPDScheduler.reservation_release"};

  // related decode instance name(ID) list
  std::vector<std::string> decode_inst_names_;
  // TODO later
  // std::vector<std::string> updated_decode_inst_names;
  int current_decode_idx_ = 0;

  // for decode
  // Waiting reservations only; removed before FirstGeneration restores KV.
  std::unordered_map<std::string, std::shared_ptr<Request>>
      received_request_map_;
  struct DecodeCancellationEntry {
    std::weak_ptr<Request> request;
    bool ready = false;
    bool cancel_requested = false;
    std::string prefill;
  };
  // Protected by received_request_map_mutex_ together with reservation
  // insertion.
  std::unordered_set<std::string> draining_prefills_;
  // Covers waiting, restoring and handed-off requests under the same lock as
  // received_request_map_. Taking a waiting request must preserve this entry:
  // ready stays false through restore/enqueue, then becomes true after enqueue.
  // Release/unlink retire only waiting entries; enqueue failure erases its
  // entry. Weak entries do not retain finished requests and are pruned after
  // expiry.
  std::unordered_map<std::string, DecodeCancellationEntry>
      decode_cancellation_entries_;

  // Both indexes share received_request_map_mutex_. Live registrations are
  // weak and cannot hold a Request or consume the separate tombstone budget.
  std::unordered_map<std::string, std::weak_ptr<std::atomic<bool>>>
      prefill_cancellation_signals_;
  std::unordered_map<std::string, absl::Time> prefill_cancel_tombstones_;
  absl::Time next_prefill_cancellation_prune_ = absl::InfinitePast();
  bool supports_router_prefill_cancel() const {
    const auto role = options_.instance_role();
    return role == InstanceRole::PREFILL || role == InstanceRole::MIX;
  }
  void prune_prefill_cancellations(absl::Time now);
  proto::CancelRequestResponse::Result cancel_prefill_attempt(
      const proto::CancelRequestRequest& cancellation);
  // A release can arrive before a timed-out AddNewRequests finishes on Decode.
  struct ReleaseReceipt {
    absl::Time expires;
    PdLeaseProof proof;
  };
  std::unordered_map<std::string, ReleaseReceipt> cancelled_reservations_;
  // Each waiting reservation may need one retained proof on a failed PUSH.
  // Backpressure new reservations before exhaustion. Never evict a lost ACK.
  static constexpr size_t kMaxLeaseProofs = 65536;
  // A lost proof ACK must remain visible to the metrics reader even after
  // the reservation has left the waiting map.
  std::atomic<size_t> unacknowledged_leases_{0};
  absl::Time next_cancellation_prune_ = absl::InfinitePast();
  struct KvUnsafeLease {
    std::shared_ptr<Request> request;
    absl::Time deadline;
  };
  // Waiting reservations released after an unsafe PUSH. Holding the Request
  // keeps its blocks out of the pool until the lease expires; guarded by
  // received_request_map_mutex_.
  std::vector<KvUnsafeLease> kv_unsafe_leases_;
  std::atomic<size_t> kv_unsafe_lease_holders_{0};
  std::atomic<size_t> reservation_waiting_requests_{0};
  std::atomic<int64_t> next_waiting_reservation_sweep_ns_{0};
  // prefill_instance_name -> set of request_ids.
  // Used for bulk cleanup when a prefill instance is unlinked.
  std::unordered_map<std::string, std::unordered_set<std::string>>
      instance_to_received_requests_map_;
  // request_id -> prefill_instance_name.
  // Used to efficiently remove a request from
  // instance_to_received_requests_map_ when the request is processed.
  std::unordered_map<std::string, std::string> request_to_instance_map_;
  struct WaitingReservationMeta {
    std::string prefill_incarnation_id;
    absl::Time reserved_at;
  };
  std::unordered_map<std::string, WaitingReservationMeta>
      waiting_reservation_meta_;
  std::unordered_map<std::string, PrefillRegistration>
      active_prefill_incarnations_;
  std::unordered_map<std::string, absl::Time> retired_prefill_incarnations_;
  PrefillRegistrationResolver prefill_registration_resolver_;
  std::mutex received_request_map_mutex_;

  // Lock for multi-threaded read-write latency metrics
  std::vector<int64_t> recent_ttft_;
  std::vector<int64_t> recent_tbt_;
  std::mutex latency_metrics_mutex_;

  using GraphVersion = std::pair<uint64_t, uint64_t>;
  struct LinkIdentity {
    std::vector<uint64_t> cluster_ids;
    std::vector<std::string> addrs;
    std::vector<uint16_t> ports;
    int32_t dp_size;
    int32_t kv_split_size;
    std::string incarnation;
    int64_t revision;
    GraphVersion graph{};
    // Updating an etcd revision alone does not change the physical session.
    bool same_session(const LinkIdentity& other) const {
      return cluster_ids == other.cluster_ids && addrs == other.addrs &&
             ports == other.ports && dp_size == other.dp_size &&
             kv_split_size == other.kv_split_size &&
             incarnation == other.incarnation;
    }
  };
  struct PeerLink {
    std::mutex mutex;
    GraphVersion graph{};  // Persists after unlink to fence delayed opens.
    // Transport topology retained until unlink, including partial opens.
    std::shared_ptr<const LinkIdentity> session;
    // Protected by decode_availability_mutex_. Only an admitted session can
    // prove an unlink stale before we wait for the peer's transport lock.
    std::shared_ptr<const LinkIdentity> admitted;
    bool retire_pending = false;
  };
  using LinkClock = std::chrono::steady_clock;
  struct LinkFlight {
    std::string identity;
    uint64_t epoch;
    // Joining a flight must not extend its original admission window.
    LinkClock::time_point latest_start;
    std::vector<std::function<void(bool)>> waiters;
  };

  void run_link(const proto::InstanceClusterInfo& request, uint64_t epoch);
  bool link_peer(const std::string& name,
                 LinkIdentity identity,
                 std::optional<uint64_t> expected_epoch);
  // Caller holds peer.mutex across negotiation and the post-I/O identity check.
  bool close_peer(const std::string& name, PeerLink& peer);
  bool negotiate_peer(const std::string& name,
                      const LinkIdentity& identity,
                      PeerLink& peer,
                      bool check_incarnation,
                      LinkClock::time_point latest_start);
  bool prefill_still_active(const std::string& name,
                            const std::string& incarnation,
                            int64_t revision);
  // Caller holds received_request_map_mutex_ to compare against registration.
  bool is_stale_prefill_unlink_locked(const std::string& name,
                                      const std::string& incarnation,
                                      int64_t revision) const;
  // Availability protects admission and the peer index. Only the peer mutex
  // spans worker I/O, so unlink can publish DOWN before it waits.
  std::unordered_map<std::string, PeerLink> peer_links_;
  std::unordered_map<std::string, LinkFlight> link_flights_;
  std::once_flag link_workers_init_;
  std::unique_ptr<MPMCThreadPool> link_workers_;
  std::mutex decode_availability_mutex_;
  // Gate both link handshakes and Decode reservations during withdrawal.
  std::atomic_bool link_shutdown_{false};

  std::unordered_map<std::string, uint64_t> decode_link_epochs_;
  std::unordered_set<std::string> unlinked_instances_;
  std::unordered_map<std::string, size_t> pending_unlinks_;

  std::string server_name_;

 private:
  void drain_admitted_requests();
  void retire_finished_prefill_requests(
      std::vector<std::shared_ptr<Request>>& completed_batch_requests,
      std::span<const std::shared_ptr<Request>> in_flight_requests = {});
};

}  // namespace xllm
