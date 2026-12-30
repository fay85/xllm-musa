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

#include <absl/strings/str_cat.h>
#include <absl/strings/string_view.h>
#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <brpc/errno.pb.h>
#include <brpc/server.h>
#include <butil/endpoint.h>
#include <glog/logging.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <future>
#include <iomanip>
#include <limits>
#include <map>
#include <queue>
#include <random>
#include <sstream>
#include <vector>

#include "common/global_flags.h"
#include "common/macros.h"
#include "core/common/instance_role_util.h"
#include "core/common/metrics.h"
#include "core/common/rate_limiter.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/constraint/snapshot.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/framework/request/request_timing_proto.h"
#include "core/util/log_field.h"
#include "core/util/uuid.h"
#include "core/util/verbose_trace_logger.h"
#include "disagg_pd.pb.h"
#include "distributed_runtime/engine.h"
#include "framework/batch/batch_factory.h"
#include "framework/block/block_manager_pool.h"
#include "framework/kv_cache_transfer/kv_cache_transfer.h"
#include "framework/kv_cache_transfer/pd_topology_guard.h"
#include "framework/request/request.h"
#include "framework/request/request_state.h"
#include "framework/request/sequence.h"
#include "runtime/xservice_client.h"
#include "scheduler/continuous_scheduler.h"
#include "scheduler/request_priority_queue.h"
#include "scheduler/scheduler_policy.h"
#include "util/env_var.h"
#include "util/scope_guard.h"
#include "util/timer.h"
#include "util/utils.h"
#include "util/uuid.h"

namespace xllm {

bool should_log_prefill_handoff(int32_t outcome_level, int64_t elapsed_us) {
  constexpr int64_t kSlowHandoffLogUs = 1'000'000;
  return VLOG_IS_ON(elapsed_us >= kSlowHandoffLogUs ? 1 : outcome_level);
}

namespace {

DEFINE_HISTOGRAM(pd_decode_first_interval_microseconds,
                 "D receipt to first local output, including queue wait")
DEFINE_HISTOGRAM(pd_decode_steady_token_microseconds,
                 "D inter-token latency after first local output")

int64_t _decode_admission_rpc_timeout_ms(RequestTiming::TimePoint deadline) {
  const int64_t remaining = std::chrono::ceil<std::chrono::milliseconds>(
                                deadline - RequestTiming::Clock::now())
                                .count();
  const int32_t configured =
      ServiceConfig::get_instance().rpc_channel_timeout_ms();
  return configured > 0 ? std::min<int64_t>(remaining, configured) : remaining;
}

struct PrefillHandoff {
  std::shared_ptr<Request> request;
  std::unique_ptr<proto::EngineRequestTrace> trace;
};

int64_t observe_pd_elapsed(const char* phase,
                           RequestTiming::TimePoint started) {
  const auto elapsed = RequestTiming::Clock::now() - started;
  const int64_t elapsed_us =
      std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
  observe_pd_handoff_latency(phase, elapsed_us);
  return elapsed_us;
}

// One local attempt emits one outcome even when it ends before sending RPC.
// IDs are diagnostic fields and never participate in metric labels.
class PdHandoffAttempt final {
 public:
  PdHandoffAttempt(
      const char* phase,
      const Request& request,
      RequestTiming::TimePoint started = RequestTiming::Clock::now())
      : phase_(phase), request_(request), started_(started) {}

  ~PdHandoffAttempt() {
    const int64_t elapsed_us = observe_pd_elapsed(phase_, started_);
    record_pd_handoff_result(phase_, result_, reason_);
    const auto& context = request_.observation_context();
    const bool process_log = (context && context->trace_level() >= 3) ||
                             should_log_prefill_handoff(log_level_, elapsed_us);
    if (process_log || VerboseTraceLogger::get_instance().enabled()) {
      std::ostringstream line;
      line << "event=pd_handoff phase=" << phase_ << " result=" << result_
           << " reason=" << reason_ << " elapsed_us=" << elapsed_us
           << " request_id=" << encode_log_field(request_.request_id());
      if (context) {
        line << " request_uid="
             << encode_log_field(context->correlation().request_uid());
      }
      line << " reservation_id="
           << encode_log_field(request_.state().pd_reservation_id)
           << " rpc_attempt_id=" << rpc_attempt_id_
           << " peer=" << encode_log_field(request_.state().decode_address);
      if (context && context->correlation().has_attempt_seq()) {
        line << " attempt_seq=" << context->correlation().attempt_seq();
      }
      if (rpc_elapsed_us_) {
        line << " rpc_elapsed_us=" << *rpc_elapsed_us_;
      }
      if (prepare_us_) {
        line << " prepare_us=" << *prepare_us_;
      }
      if (dispatch_queue_us_) {
        line << " dispatch_queue_us=" << *dispatch_queue_us_;
      }
      if (peer_lookup_us_) {
        line << " peer_lookup_us=" << *peer_lookup_us_;
      }
      if (response_ready_wait_us_) {
        line << " response_ready_wait_us=" << *response_ready_wait_us_;
      }
      if (reserved_groups_) {
        line << " reserved_groups=" << *reserved_groups_
             << " reserved_block_ids=" << reserved_block_ids_;
      }
      const std::string message = line.str();
      LOG_IF(INFO, process_log) << message;
      XLLM_VERBOSE_TRACE() << message;
    }
  }

  void finish(const char* result, const char* reason, int32_t log_level = 1) {
    log_level_ = log_level;
    result_ = result;
    reason_ = reason;
  }

  bool collect_detail() const {
    const auto& context = request_.observation_context();
    return (context && context->trace_level() >= 3) ||
           VerboseTraceLogger::get_instance().enabled();
  }

  void record_rpc_elapsed(int64_t elapsed_us) { rpc_elapsed_us_ = elapsed_us; }
  void record_prepare(int64_t prepare_us) { prepare_us_ = prepare_us; }
  // Every dispatch turn records the same queue interval even if it expires
  // before sending an RPC. A shared lookup is charged only from this join.
  void record_dispatch_wait(std::optional<int64_t> lookup_us) {
    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                             RequestTiming::Clock::now() -
                             request_.state().pd_dispatch_queued_at)
                             .count();
    dispatch_queue_us_ = std::max<int64_t>(0, elapsed - lookup_us.value_or(0));
    observe_pd_handoff_latency("prefill_dispatch_queue", *dispatch_queue_us_);
    if (lookup_us) {
      record_peer_lookup(*lookup_us);
    }
  }
  void record_peer_lookup(int64_t lookup_us) { peer_lookup_us_ = lookup_us; }
  void record_response_ready_wait(int64_t drain_us) {
    response_ready_wait_us_ = drain_us;
  }

  // Reservation IDs describe the destination layout before workers merge
  // PUSHes.
  void record_reservation(const proto::DisaggResponse& status) {
    reserved_groups_ = status.groups_size();
    for (const auto& group : status.groups()) {
      reserved_block_ids_ += group.ids_size();
    }
  }

  const std::string& new_rpc_attempt_id() {
    rpc_attempt_id_ = ShortUUID().random();
    return rpc_attempt_id_;
  }

 private:
  const char* phase_;
  const Request& request_;
  const RequestTiming::TimePoint started_;
  const char* result_ = "failed";
  const char* reason_ = "prepare";
  int32_t log_level_ = 1;
  std::string rpc_attempt_id_;
  std::optional<int64_t> rpc_elapsed_us_;
  std::optional<int64_t> prepare_us_;
  std::optional<int64_t> dispatch_queue_us_;
  std::optional<int64_t> peer_lookup_us_;
  std::optional<int64_t> response_ready_wait_us_;
  std::optional<int32_t> reserved_groups_;
  uint64_t reserved_block_ids_ = 0;
};

bool fill_multimodal_metadata(Request& request, proto::DisaggRequest* output) {
  output->clear_mm_data();
  if (request.sequences().empty() || request.sequences().front() == nullptr) {
    return false;
  }
  const MMData& data = request.sequences().front()->mm_data();
  if (!data.valid()) {
    return !request.state().multimodal_metadata_only &&
           !request.state().mm_data.valid();
  }
  proto::MMDataEntry metadata;
  if (!mmdata_entry_to_proto(data, &metadata, /*include_tensors=*/false) ||
      !proto_to_mmdata_entry(metadata)) {
    return false;
  }
  *output->mutable_mm_data() = std::move(metadata);
  return true;
}

using RequestPtr = std::shared_ptr<Request>;

std::string reservation_key(const std::string& req_id,
                            const std::string& reservation_id) {
  return absl::StrCat(req_id.size(), "/", req_id, reservation_id);
}

std::string prefill_incarnation_key(const std::string& instance_name,
                                    const std::string& incarnation_id) {
  return absl::StrCat(instance_name.size(), ":", instance_name, incarnation_id);
}

constexpr absl::Duration kCancellationTombstoneTtl = absl::Minutes(5);
constexpr absl::Duration kCancellationPruneInterval = absl::Minutes(1);
constexpr size_t kMaxPrefillCancelTombstones = 32768;

std::string prefill_cancel_key(const std::string& service,
                               const std::string& request_uid,
                               uint64_t attempt_seq) {
  // Length-prefix the tuple so arbitrary IDs cannot alias another Router.
  return absl::StrCat(service.size(),
                      ":",
                      service,
                      request_uid.size(),
                      ":",
                      request_uid,
                      attempt_seq);
}

bool valid_prefill_cancel_identity(const std::string& service,
                                   const std::string& request_uid) {
  constexpr size_t kMaxIdLength = 256;
  return !service.empty() && service.size() <= kMaxIdLength &&
         !request_uid.empty() && request_uid.size() <= kMaxIdLength;
}

Status rpc_failure_status(const brpc::Controller& controller) {
  switch (controller.ErrorCode()) {
    case brpc::ERPCTIMEDOUT:
      return {StatusCode::DEADLINE_EXCEEDED, controller.ErrorText()};
    case ECONNREFUSED:
    case ECONNRESET:
    case ENOTCONN:
    case EHOSTDOWN:
    case EHOSTUNREACH:
    case ENETUNREACH:
    case EPIPE:
    case brpc::EFAILEDSOCKET:
    case brpc::EEOF:
    case brpc::ELOGOFF:
    case brpc::ECLOSE:
      return {StatusCode::UNAVAILABLE, controller.ErrorText()};
    default:
      return {StatusCode::UNKNOWN, controller.ErrorText()};
  }
}

struct DecodeAllocationFailure {
  Status status;
  const char* reason;
};

// Transport errors and malformed reply counts can both hide an existing
// reservation. The caller releases it against the peer that served the RPC.
std::optional<DecodeAllocationFailure> decode_allocation_failure(
    const brpc::Controller& controller,
    size_t expected_count,
    int32_t actual_count) {
  if (controller.Failed()) {
    return DecodeAllocationFailure{rpc_failure_status(controller), "transport"};
  }
  if (expected_count != static_cast<size_t>(actual_count)) {
    return DecodeAllocationFailure{
        {StatusCode::UNAVAILABLE,
         "Unexpected Decode allocation response count"},
        "response_count"};
  }
  return std::nullopt;
}

// Build one reservation item from Prefill's immutable request inputs. A
// missing multimodal payload prevents the item from being sent to Decode.
bool fill_decode_allocation_request(Request& request,
                                    proto::DisaggRequest* req) {
  if (!fill_multimodal_metadata(request, req)) {
    return false;
  }
  RequestState& state = request.state();
  req->set_req_id(request.request_id());
  ADD_VECTOR_TO_PROTO(req->mutable_logprob_token_ids(),
                      state.sampling_param.logprob_token_ids);
  req->set_request_token_accounting(request.token_accounting_enabled());
  req->set_reservation_id(state.pd_reservation_id);
  req->set_service_req_id(request.service_request_id());
  req->set_pd_probe_timeout_ms(state.pd_probe_timeout_ms);
  req->set_source_xservice_addr(request.source_xservice_addr());
  req->set_tokens_num(state.prompt_tokens.size());
  req->set_prompt(state.prompt);
  ADD_VECTOR_TO_PROTO(req->mutable_prompt_tokens(), state.prompt_tokens);
  req->set_stream(state.stream);
  req->set_x_request_id(request.x_request_id());
  req->set_x_request_time(request.x_request_time());
  req->set_seq_capacity(state.seq_capacity);
  req->set_max_tokens(state.stopping_checker.get_max_generated_tokens());
  req->set_max_context_len(state.stopping_checker.get_max_context_len());
  req->set_ignore_eos(state.stopping_checker.get_ignore_eos());
  req->set_eos_token_id(state.stopping_checker.get_eos_token());
  if (state.stopping_checker.get_stop_tokens().size() > 0) {
    ADD_VECTOR_TO_PROTO(req->mutable_stop_token_ids(),
                        state.stopping_checker.get_stop_tokens());
  }
  if (state.stopping_checker.get_stop_sequences().size() > 0) {
    for (auto& stop_sequence : state.stopping_checker.get_stop_sequences()) {
      auto proto_seq = req->mutable_stop_sequences()->Add();
      ADD_VECTOR_TO_PROTO(proto_seq->mutable_seq_tokens(), stop_sequence);
    }
  }
  req->set_n(state.n);
  req->set_best_of(state.best_of);
  req->set_frequency_penalty(state.sampling_param.frequency_penalty);
  req->set_presence_penalty(state.sampling_param.presence_penalty);
  req->set_repetition_penalty(state.sampling_param.repetition_penalty);
  req->set_temperature(state.sampling_param.temperature);
  req->set_top_p(state.sampling_param.top_p);
  req->set_top_k(state.sampling_param.top_k);
  req->set_logprobs(state.sampling_param.logprobs);
  req->set_top_logprobs(state.sampling_param.top_logprobs);
  req->set_is_embeddings(state.sampling_param.is_embeddings);
  req->set_echo(state.echo);
  req->set_skip_special_tokens(state.skip_special_tokens);
  req->set_include_stop_str_in_output(state.include_stop_str_in_output);
  if (state.publish_usage.has_value()) {
    req->set_publish_usage(*state.publish_usage);
  }
  req->set_json_object(state.sampling_param.json_object);
  req->set_json_reasoning_enabled(state.json_reasoning_enabled);
  // Split reasoning/body contract propagation: true only when the
  // factory-level effective gate held, so decode rebuilds the same
  // contract. Older senders leave it absent (legacy).
  req->set_split_reasoning_body(state.split_reasoning_body);
  req->set_json_object_reasoning_budget(state.json_object_reasoning_budget);
  // Forward the grammar identity so Decode rebuilds the same constraint.
  const GrammarSpec& spec = state.xgrammar_spec;
  req->set_grammar_type(static_cast<int32_t>(spec.type));
  req->set_grammar_source(spec.source);
  req->set_grammar_strict(spec.strict);
  if (request.observation_context().has_value()) {
    *req->mutable_observation_context() = *request.observation_context();
  }
  return true;
}

// Copy the retained first token into the handoff envelope. The RPC owns
// its copies of token metadata after the Prefill request is released.
void fill_first_generation_token(Sequence& sequence,
                                 proto::DisaggGenerationsRequest* gen) {
  const auto& first_token = sequence.first_token();
  if (!first_token.has_value()) {
    return;
  }
  auto* token = gen->add_tokens();
  token->set_token_id(first_token->token_id);
  ADD_VECTOR_TO_PROTO(token->mutable_queried_token_ids(),
                      first_token->queried_token_ids);
  ADD_VECTOR_TO_PROTO(token->mutable_queried_token_logprobs(),
                      first_token->queried_token_logprobs);
  token->set_time_to_first_token_latency_seconds(
      sequence.time_to_first_token_latency_seconds());
  token->set_prefill_text_withheld(sequence.prefill_text_withheld());
  token->set_has_logprob(first_token->token_logprob.has_value());
  if (first_token->token_logprob.has_value()) {
    token->set_logprob(*first_token->token_logprob);
  }
  ADD_VECTOR_TO_PROTO(token->mutable_top_tokens(),
                      first_token->token_top_tokens);
  ADD_VECTOR_TO_PROTO(token->mutable_top_logprobs(),
                      first_token->token_top_logprobs);
}

// Read the delivery counter after Prefill's callback is complete. Transfer
// the value snapshot so Decode never reads the upstream scheduler's state.
void fill_first_generation_observation(const Request& request,
                                       proto::EngineRequestTrace* prefill_trace,
                                       proto::DisaggGenerationsRequest* gen) {
  const std::optional<uint64_t> confirmed_tokens =
      request.confirmed_output_tokens();
  if (confirmed_tokens.has_value()) {
    gen->set_confirmed_upstream_output_tokens(*confirmed_tokens);
  }
  gen->set_upstream_elapsed_seconds(request.end_to_end_latency_seconds());
  request_timing_to_proto(request.state().timing->snapshot(),
                          gen->mutable_phase_timing());
  if (request.observation_context().has_value()) {
    *gen->mutable_observation_context() = *request.observation_context();
  }
  if (prefill_trace != nullptr) {
    gen->mutable_prefill_engine_trace()->Swap(prefill_trace);
  }
}

using pd_dispatch::PendingQueue;

// The dispatch thread owns and coalesces waiters. Two workers share a
// lookup queue so an idle worker can serve another peer during backoff.
class DecodePeerLookups {
 public:
  using Clock = RequestTiming::Clock;
  using Key = std::pair<std::string, std::string>;
  struct Result {
    InstanceInfo peer;
    int64_t wait_us;
  };

  ~DecodePeerLookups() { stopping_.store(true); }

  void defer(const RequestPtr& request, XServiceClient* client) {
    const auto& state = request->state();
    Key key{state.decode_address, state.pd_decode_incarnation};
    auto& group = groups_[key];
    group.waiters.push_back({request, Clock::now()});
    group.earliest =
        std::min(group.earliest, state.pd_decode_admission_deadline);
    if (group.result.valid()) {
      return;
    }
    // The query belongs to the group. Each waiter keeps its own deadline.
    group.cancel = std::make_shared<std::atomic<bool>>(false);
    std::promise<InstanceInfo> reply;
    group.result = reply.get_future();
    worker_.schedule([this,
                      client,
                      target = key.first,
                      cancel = group.cancel,
                      reply = std::move(reply)]() mutable {
      constexpr int32_t kRecoveryBudgetMs = 6500;
      const auto cancelled = [this, cancel] {
        return stopping_.load() || cancel->load();
      };
      if (!client || cancelled()) {
        reply.set_value({});
        return;
      }
      reply.set_value(
          client->get_instance_info(target, kRecoveryBudgetMs, cancelled));
    });
  }

  // Return each waiter to the existing deadline, cancellation and priority
  // checks before attempting any reservation. No lookup renews its budget.
  void collect(PendingQueue& pending, bool cancellation) {
    const auto now = Clock::now();
    for (auto it = groups_.begin(); it != groups_.end();) {
      auto& group = it->second;
      const bool ready =
          group.result.wait_for(std::chrono::milliseconds::zero()) ==
          std::future_status::ready;
      if (!ready && !cancellation && now < group.earliest) {
        ++it;
        continue;
      }
      const auto peer = ready ? group.result.get() : InstanceInfo{};
      group.earliest = Clock::time_point::max();
      std::erase_if(group.waiters, [&](const Waiter& waiter) {
        const auto& request = waiter.request;
        const auto deadline = request->state().pd_decode_admission_deadline;
        if (!ready && !request->cancelled() && now < deadline) {
          group.earliest = std::min(group.earliest, deadline);
          return false;
        }
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::microseconds>(now -
                                                                  waiter.joined)
                .count();
        ready_.emplace(request.get(), Result{peer, elapsed});
        pending.push(request);
        return true;
      });
      if (group.waiters.empty()) {
        group.cancel->store(true);
        it = groups_.erase(it);
      } else {
        ++it;
      }
    }
  }

  bool waiting() const { return !groups_.empty(); }

  std::optional<Result> take(const RequestPtr& request) {
    auto entry = ready_.extract(request.get());
    if (entry.empty()) {
      return std::nullopt;
    }
    return std::move(entry.mapped());
  }

 private:
  struct Waiter {
    RequestPtr request;
    Clock::time_point joined;
  };
  struct Group {
    Clock::time_point earliest = Clock::time_point::max();
    std::shared_ptr<std::atomic<bool>> cancel;
    std::future<InstanceInfo> result;
    std::vector<Waiter> waiters;
  };
  std::map<Key, Group> groups_;
  std::unordered_map<Request*, Result> ready_;
  std::atomic<bool> stopping_{false};
  // One recovering peer must not occupy the only cold lookup worker.
  MPMCThreadPool worker_{2, false, __FILE__, __LINE__, "PD.peer_lookup"};
};

// ConcurrentQueue is not FIFO across the HTTP handling threads. Drain what is
// currently queued so dispatch can restore created_time order.
template <typename Discard>
void drain_dispatch_queue(
    moodycamel::BlockingConcurrentQueue<RequestPtr>& queue,
    PendingQueue* pending,
    bool* exit_requested,
    const Discard& discard) {
  RequestPtr incoming;
  while (queue.try_dequeue(incoming)) {
    if (incoming == nullptr) {
      *exit_requested = true;
      return;
    }
    // A cancel can arrive before a producer publishes this waiter.
    if (!discard(incoming)) {
      pending->push(std::move(incoming));
    }
  }
}

bool send_reservation_release(PdReleaseLedger::Entry& entry) {
  const auto& req_id = entry.request;
  const auto& reservation_id = entry.reservation;
  const auto& address = entry.address;
  const auto& incarnation = entry.incarnation;
  const bool unsafe = entry.unsafe;
  const bool slow_check = entry.round > PdReleaseLedger::kQuickRounds;
  const int32_t max_attempts = slow_check ? 1 : 3;
  constexpr int32_t kTimeoutMs = 1000;
  constexpr int32_t kBackoffMs = 50;
  brpc::Channel channel;
  brpc::ChannelOptions options;
  options.timeout_ms = kTimeoutMs;
  options.connect_timeout_ms = kTimeoutMs;
  options.max_retry = 0;
  if (channel.Init(address.c_str(), nullptr, &options) != 0) {
    LOG(ERROR) << "Decode reservation release failed, request_id=" << req_id
               << ", peer=" << address << ", channel initialization failed; "
               << "reservation may remain allocated";
    return false;
  }
  proto::DisaggPDService_Stub stub(&channel);
  proto::ReleaseReservationRequest req;
  req.set_req_id(req_id);
  req.set_reservation_id(reservation_id);
  req.set_unsafe(unsafe);
  req.set_decode_incarnation(incarnation);
  for (int32_t attempt = 1; attempt <= max_attempts; ++attempt) {
    req.set_acknowledge_lease_proof(entry.ack_only);
    brpc::Controller cntl;
    proto::ReleaseReservationResponse resp;
    stub.ReleaseReservation(&cntl, &req, &resp, nullptr);
    if (!cntl.Failed() && PdReleaseLedger::confirmed(resp, entry)) {
      if (entry.ack_only) {
        return true;
      }
      VLOG(3) << "event=pd_release_confirmed reservation=" << reservation_id
              << " peer=" << address << " attempt=" << attempt
              << " unsafe_leased=" << resp.unsafe_leased();
      if (!unsafe) {
        return true;
      }
      // If this ACK is lost, the ledger retries only the idempotent ACK,
      // even after Decode has already garbage-collected the original receipt.
      entry.ack_only = true;
      continue;
    }
    LOG(WARNING) << "Decode reservation release retry, request_id=" << req_id
                 << ", peer=" << address << ", unsafe=" << unsafe
                 << ", attempt=" << attempt << ", result=" << resp.result()
                 << ", rpc_error=" << cntl.ErrorText();
    if (attempt < max_attempts) {
      absl::SleepFor(absl::Milliseconds(kBackoffMs));
    }
  }
  // A lost reply and an undelivered release are indistinguishable here.
  return false;
}

}  // namespace

bool is_permanent_rejection(int32_t status_code) {
  return status_code == kDecodeAddNewPromptTooLongStatusCode ||
         status_code == kDecodeConstraintRejectedStatusCode ||
         status_code == kDecodeInvalidRequestStatusCode;
}

std::optional<Status> decode_refusal_status(int32_t code,
                                            const RequestState& state) {
  if (code == kDecodeIncarnationMismatchStatusCode) {
    return Status(StatusCode::UNAVAILABLE,
                  "Decode instance was replaced",
                  FailureReason::DECODE_REPLACED);
  }
  if (code == kDecodeBusyStatusCode &&
      (state.direct_admission || state.is_pd_probe())) {
    return Status(StatusCode::RESOURCE_EXHAUSTED,
                  "Decode admission capacity exhausted",
                  FailureReason::DECODE_BUSY);
  }
  // Only the guard may retry a probe. Unknown refusals cannot prove pressure.
  if (state.is_pd_probe()) {
    return Status(StatusCode::UNAVAILABLE, "Decode probe admission failed");
  }
  return std::nullopt;
}

bool has_rank_preserving_kv_groups(const proto::DisaggResponse& response) {
  return std::all_of(
      response.groups().begin(),
      response.groups().end(),
      [](const proto::KVTransferGroup& group) {
        const std::optional<BlockType> block_type =
            block_type_from_cache_group_id(group.group_id());
        return block_type.has_value() &&
               (block_type.value() == BlockType::KV ||
                !is_kv_split_cache_block_type(block_type.value()));
      });
}

KvSplitDispatchPlan resolve_kv_split_plan(
    int32_t src_kv_split_size,
    int32_t src_cp_index_write_mode,
    const InstanceInfo& remote_info,
    const proto::DisaggResponse* response) {
  KvSplitDispatchPlan resolved;
  resolved.plan = plan_kv_split_widths(src_kv_split_size,
                                       remote_info.kv_split_size,
                                       src_cp_index_write_mode,
                                       remote_info.cp_index_write_mode,
                                       &resolved.reason);
  // Only a RANK_LOCAL plan licenses the 1:1 mapping, and only once the
  // destination's allocation response proves every KV-split group keeps this
  // rank's blocks (has_rank_preserving_kv_groups); anything else stays
  // strided so filter_kv_split_infos remaps each rank's own slice.
  resolved.rank_local_mapping = resolved.plan == KvSplitWidthPlan::RANK_LOCAL &&
                                response != nullptr &&
                                has_rank_preserving_kv_groups(*response);
  return resolved;
}

DisaggPDScheduler::DisaggPDScheduler(Engine* engine, const Options& options)
    : DisaggPDScheduler(engine, options, /*start_services=*/true) {}

DisaggPDScheduler::DisaggPDScheduler(Engine* engine,
                                     const Options& options,
                                     bool start_services)
    : ContinuousScheduler(engine, options), server_name_("DisaggPDServer") {
  if (!options_.instance_role().has_value()) {
    LOG(FATAL) << "Instance type is not set in disagg pd mode.";
  }
  const bool reserve_decode = options_.instance_role() == InstanceRole::DECODE;
  const ::xllm::SchedulerConfig& scheduler_config =
      ::xllm::SchedulerConfig::get_instance();
  decode_admission_ = std::make_unique<DecodeAdmission>(
      engine_->block_manager_pool(),
      DecodeAdmission::Options{
          .dp_size = options_.dp_size(),
          .reserved_tokens_per_request =
              reserve_decode
                  ? scheduler_config.decode_reserved_tokens_per_request()
                  : 0,
          .num_speculative_tokens = options_.num_speculative_tokens(),
          .max_kv_cache_utilization =
              scheduler_config.prefill_scheduling_memory_usage_threshold()});

  if (start_services) {
    CHECK(options_.rate_limiter() != nullptr)
        << "PD RPC admission requires the Master concurrency budget";
    // Start dispatch thread for prefill instance
    dispatch_thread_ = std::make_unique<std::thread>(
        &DisaggPDScheduler::dispatch_requests, this);

    // Start RPC server thread
    server_name_.append(std::to_string(options.server_idx()));
    rpc_server_thread_ = std::make_unique<std::thread>(
        &DisaggPDScheduler::start_rpc_server, this);
    initialize_rpc_server(server_name_);
    register_instance_info(server_name_, engine);

    // Profile ttft & topt and update instance info (for mix instances)
    if (!options_.disable_ttft_profiling() &&
        options_.instance_role().value() == InstanceRole::MIX) {
      profile_ttft();
      profile_tpot();
    }
  }
}

DisaggPDScheduler::~DisaggPDScheduler() {
  if (xservice_client_ != nullptr) {
    xservice_client_->clear_scheduler(this);
  }
  // start_rpc_server() waits in Server::Join; stop it and the dispatch thread
  // first so no new reservations are admitted while draining queues.
  auto* rpc_server = ServerRegistry::get_instance().get_server(server_name_);
  if (rpc_server != nullptr) {
    rpc_server->stop();
  }

  if (dispatch_thread_ && dispatch_thread_->joinable()) {
    prefill_request_queue_.enqueue(nullptr);
  }

  if (rpc_server_thread_ && rpc_server_thread_->joinable()) {
    rpc_server_thread_->join();
  }

  if (dispatch_thread_ && dispatch_thread_->joinable()) {
    dispatch_thread_->join();
  }

  // Join the RPC server before draining any remaining completion callbacks.
  link_workers_.reset();
  shutdown_async_prefill_dp();
  if (options_.enable_schedule_overlap() && is_pd_prefill_role(options_)) {
    if (std::any_of(last_batch_.begin(), last_batch_.end(), [](const Batch& b) {
          return !b.empty();
        })) {
      collect_last_step_result();
      running_requests_ = std::move(last_running_requests_);
      last_batch_.clear();
    }
    while (!chunk_queue_->empty()) {
      running_requests_.emplace_back(chunk_queue_->top());
      chunk_queue_->pop_top();
    }
    // No more chunks are scheduled during shutdown. Release only after the
    // worker has stopped writing the request's remote KV.
    for (const auto& request : running_requests_) {
      if (request != nullptr && !request->finished()) {
        request->set_cancel();
      }
    }
    retire_finished_prefill_requests(running_requests_);
    // A final result can enqueue a handoff. Let it finish before its release
    // pool and RPC dependencies are destroyed.
    std::promise<void> drained;
    auto done = drained.get_future();
    prefill_threadpool_.schedule(
        [drained = std::move(drained)]() mutable { drained.set_value(); });
    done.get();
  }

  clear_embedding_admission();
  if (options_.instance_role() != InstanceRole::DECODE) {
    auto release_reserved_prefill =
        [this](const std::shared_ptr<Request>& request) {
          if (request == nullptr ||
              request->state().decode_rpc_address.empty()) {
            return;
          }
          release_failed_request(request);
          kv_cache_manager_->deallocate(request.get());
        };
    std::shared_ptr<Request> queued;
    while (request_queue_.read(queued)) {
      release_reserved_prefill(queued);
    }
    while (prefill_queue_ != nullptr && !prefill_queue_->empty()) {
      auto request = prefill_queue_->top();
      prefill_queue_->pop_top();
      release_reserved_prefill(request);
    }
    while (chunk_queue_ != nullptr && !chunk_queue_->empty()) {
      auto request = chunk_queue_->top();
      chunk_queue_->pop_top();
      release_reserved_prefill(request);
    }
    for (const auto& request : unified_queue_) {
      release_reserved_prefill(request);
    }
    unified_queue_.clear();
    for (const auto& request : running_requests_) {
      release_reserved_prefill(request);
    }
    for (const auto& request : last_running_requests_) {
      release_reserved_prefill(request);
    }
  }

  wait_prefill_handoffs();

  // Keep the registry-owned server alive until its borrowed thread pointer
  // ends.
  if (rpc_server != nullptr) {
    ServerRegistry::get_instance().unregister_server(server_name_);
  }
}

void DisaggPDScheduler::initialize_rpc_server(const std::string& server_name) {
  // wait rpc server initialized
  auto rpc_server = ServerRegistry::get_instance().get_server(server_name);
  while (!rpc_server || !rpc_server->has_initialized()) {
    absl::SleepFor(absl::Milliseconds(100));
    rpc_server = ServerRegistry::get_instance().get_server(server_name);
  }
  // connect to master service
  xservice_client_ = XServiceClient::get_instance();
  if (!xservice_client_->initialize_done()) {
    LOG(FATAL) << "XServiceClient not init.";
    return;
  }
  xservice_client_->set_scheduler(this);
  if (options_.instance_role() == InstanceRole::DECODE ||
      options_.instance_role() == InstanceRole::MIX) {
    prefill_registration_resolver_ =
        [client = xservice_client_](const std::string& instance_name) {
          return client->lookup_prefill_registration(instance_name);
        };
    xservice_client_->watch_prefill_instances();
  }
}

void DisaggPDScheduler::register_instance_info(const std::string& server_name,
                                               Engine* engine) {
  // register instance info
  instance_info_.name = xservice_client_->get_instance_name();
  auto rpc_server = ServerRegistry::get_instance().get_server(server_name);
  instance_info_.rpc_address = rpc_server->listen_address();
  instance_info_.type = options_.instance_role().value().to_string();
  LOG(INFO) << "Instance info: instance name = " << instance_info_.name
            << ", instance rpc_address = " << instance_info_.rpc_address
            << ", instance type = " << instance_info_.type;

  engine->get_cache_info(
      instance_info_.cluster_ids, instance_info_.addrs, instance_info_.ports);
  instance_info_.dp_size = options_.dp_size();
  instance_info_.kv_split_size =
      ::xllm::ParallelConfig::get_instance().kv_split_size_effective();
  // The declared CP index write mode is the other half of the admission
  // input: a source in the sharded mode cannot serve an equal-width
  // kv_split_size > 1 decode (plan_kv_split_widths refuses the pair), so an
  // operator links kv_split instances only after checking this against the
  // peer's declaration.
  instance_info_.cp_index_write_mode = declared_cp_index_write_mode();
  // The declared width and write mode are the peer's only inputs to the PUSH
  // mapping plan, so print both at startup on both roles: this line is what
  // an operator checks against the other side before a kv_split_size > 1
  // decode is rolled out.
  LOG(INFO) << "Instance declares kv_split_size = "
            << instance_info_.kv_split_size
            << ", cp_index_write_mode = " << instance_info_.cp_index_write_mode
            << " ("
            << cp_index_write_mode_label(instance_info_.cp_index_write_mode)
            << "), dp_size = " << instance_info_.dp_size;
}

void DisaggPDScheduler::profile_ttft() {
  LOG(INFO) << "Start profiling TTFT.";
  // get the maximum prefill token length
  auto& model_args = engine_->model_args();
  int32_t max_context_len = model_args.max_position_embeddings();
  if (!options_.enable_chunked_prefill()) {
    max_context_len =
        std::min(max_context_len, options_.max_tokens_per_batch());
  }

  // warm up
  profile_manager_->run_request(max_context_len, 0);

  // get TTFT starting from max_context_len
  for (int32_t token_length = max_context_len; token_length > 1;
       token_length *= 0.9) {
    double latency = profile_manager_->run_request(token_length, 0);
    instance_info_.ttft_profiling_data.emplace_back(
        std::make_pair(token_length, latency));
  }
}

void DisaggPDScheduler::profile_tpot() {
  LOG(INFO) << "Start profiling TPOT.";
  // get the maximum token length
  auto& model_args = engine_->model_args();
  int32_t max_context_len = model_args.max_position_embeddings();
  if (!options_.enable_chunked_prefill()) {
    max_context_len =
        std::min(max_context_len, options_.max_tokens_per_batch());
  }

  int32_t num_blocks = kv_cache_manager_->num_blocks();
  int32_t block_size = kv_cache_manager_->block_size();
  int32_t max_seqs_per_batch = options_.max_seqs_per_batch();
  int32_t request_blocks = max_context_len / block_size + 1;
  int32_t max_batch_size = num_blocks / request_blocks;

  // warm up
  profile_manager_->run_request(
      max_context_len, max_context_len - 1, max_batch_size);

  // get TPOT starting from max_context_len, dividing the token length by 2 in
  // each loop iteration. Skip small token lengths to speed up profiling.
  for (int32_t token_length = max_context_len; token_length > 64;
       token_length >>= 1) {
    max_batch_size = num_blocks / (token_length / block_size + 1);
    int32_t current_max_batch_size = max_batch_size > max_seqs_per_batch
                                         ? max_seqs_per_batch
                                         : max_batch_size;
    for (int32_t batch_size = current_max_batch_size; batch_size > 0;
         batch_size *= 0.9) {
      double latency = profile_manager_->profile_decode_step_time(
          token_length, batch_size, /*min_context_len=*/64, max_context_len);
      instance_info_.tpot_profiling_data.emplace_back(
          token_length, batch_size, latency);
    }
  }
}

void DisaggPDScheduler::cache_prefill_blocks(Request* request) {
  CHECK(request != nullptr);
  for (auto& sequence : request->sequences()) {
    if (sequence->if_cache_block_for_prefill()) {
      kv_cache_manager_->cache(sequence.get());
    }
  }
}

// TODO: maybe we should consider update info case even if info already exists
// in local.
bool DisaggPDScheduler::check_remote_instance_info(
    const std::string& instance_name,
    int64_t timeout_ms) {
  if (remote_instances_info_.find(instance_name) !=
      remote_instances_info_.end()) {
    return true;
  }

  InstanceInfo instance_info =
      xservice_client_->get_instance_info(instance_name, timeout_ms);
  if (instance_info.name.empty()) {
    LOG(ERROR)
        << "Failed to get instance info from master server, instance name: "
        << instance_name;
    return false;
  }

  remote_instances_info_[instance_name] = instance_info;
  return true;
}

std::shared_ptr<proto::DisaggPDService_Stub>
DisaggPDScheduler::create_rpc_channel(
    const std::string& instance_name,
    std::optional<RequestTiming::TimePoint> deadline) {
  std::lock_guard<std::mutex> lock(instance_channel_map_mutex_);
  auto it = instance_channel_map_.find(instance_name);
  if (it == instance_channel_map_.end()) {
    LOG(INFO) << "Create rpc channel to instance: " << instance_name;
    const int64_t timeout_ms =
        deadline.has_value() ? _decode_admission_rpc_timeout_ms(*deadline) : -1;
    if (deadline.has_value() && timeout_ms <= 0) {
      return nullptr;
    }
    if (!check_remote_instance_info(instance_name, timeout_ms)) {
      LOG(ERROR) << "Check remote instance info failed, instance name: "
                 << instance_name;
      return nullptr;
    }
    // create channel to prefill instance
    brpc::Channel* channel = new brpc::Channel();
    brpc::ChannelOptions options;
    options.timeout_ms =
        ::xllm::ServiceConfig::get_instance().rpc_channel_timeout_ms();
    options.max_retry = 3;
    std::string load_balancer = "";
    if (channel->Init(remote_instances_info_[instance_name].rpc_address.c_str(),
                      load_balancer.c_str(),
                      &options) != 0) {
      LOG(ERROR) << "Fail to initialize channel for "
                 << remote_instances_info_[instance_name].rpc_address;
      remote_instances_info_.erase(instance_name);
      delete channel;
      return nullptr;
    }

    // The per-request handle keeps the old channel alive through handoff
    // even when discovery replaces the endpoint for subsequent requests.
    auto stub = std::make_shared<proto::DisaggPDService_Stub>(
        channel, google::protobuf::Service::STUB_OWNS_CHANNEL);
    instance_channel_map_[instance_name] = stub;
    return stub;
  }

  return it->second;
}

void DisaggPDScheduler::start_rpc_server() {
  std::unique_ptr<DisaggPDService> service =
      std::make_unique<DisaggPDService>(this, engine_, options_.rate_limiter());
  auto rpc_server =
      ServerRegistry::get_instance().register_server(server_name_);
  if (!rpc_server->start(std::move(service))) {
    LOG(ERROR) << "Failed to start brpc disagg pd server on port "
               << ::xllm::DisaggPDConfig::get_instance().disagg_pd_port();
    return;
  }
}

namespace {
uint64_t probe_clock_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
}  // namespace

// The caller authenticates both process generations. Never release a live
// request or substitute this evidence for a missing KV safety lease.
bool DisaggPDScheduler::retire_pd_reservation(const std::string& uid,
                                              const std::string& incarnation,
                                              const std::string& request,
                                              const std::string& reservation) {
  if (options_.instance_role() == InstanceRole::PREFILL) {
    return release_ledger_.retire_peer(uid, incarnation, request, reservation);
  }
  if (options_.instance_role() != InstanceRole::DECODE) {
    return false;
  }
  std::lock_guard<std::mutex> lock(received_request_map_mutex_);
  auto it = cancelled_reservations_.find(reservation_key(request, reservation));
  if (it == cancelled_reservations_.end() ||
      !it->second.proof.retire_writer(uid, incarnation)) {
    return false;
  }
  --unacknowledged_leases_;
  return true;
}

bool DisaggPDScheduler::retire_pd_probe(const std::string& id,
                                        const std::string& terminated_decode) {
  if (!probe_tracker_.retire(id, probe_clock_ms())) {
    return false;
  }
  // A quiescent Prefill may still be awaiting a dead Decode. This exact
  // termination was authenticated at ingress, independently of cancellation.
  if (!terminated_decode.empty()) {
    release_ledger_.retire_terminated(id, terminated_decode);
  }
  return !release_ledger_.pending_for(id);
}

void DisaggPDScheduler::expire_pd_probes() {
  const uint64_t now = probe_clock_ms();
  if (now < next_probe_check_ms_) {
    return;
  }
  next_probe_check_ms_ = now + 25;
  if (now >= next_release_sample_ms_) {
    next_release_sample_ms_ = now + 1000;
    GAUGE_SET(pd_release_pending_lease_acks, unacknowledged_leases_.load());
    GAUGE_SET(pd_release_oldest_ms, release_ledger_.stats(now).oldest_ms);
  }
  PdProbeTracker<Request>::Counts counts;
  const auto due = probe_tracker_.due(now, &counts);
  if (counts.inflight != probe_counts_.inflight ||
      counts.retiring != probe_counts_.retiring) {
    LOG(INFO) << "event=pd_probe_engine_population engine="
              << instance_info_.name << " inflight=" << counts.inflight
              << " retiring=" << counts.retiring;
    probe_counts_ = counts;
  }
  for (const auto& request : due) {
    if (request->cancelled() || request->has_terminal_outcome()) {
      continue;
    }
    if (options_.instance_role() != InstanceRole::DECODE) {
      cancel_request_queue_->submit(request);
      continue;
    }
    // Never free a waiting PUSH target while its writer may still be alive.
    // If handoff raced retirement, only the existing Decode owner may cancel.
    if (release_reservation(request->request_id(),
                            request->state().pd_reservation_id,
                            options_.kv_cache_transfer_mode() == "PUSH")) {
      continue;
    }
    proto::CancelRequestRequest cancellation;
    cancellation.set_req_id(request->request_id());
    cancellation.set_service_req_id(request->service_request_id());
    cancellation.set_source_xservice_addr(request->source_xservice_addr());
    cancel_request(cancellation);
  }
}

void DisaggPDScheduler::step(const absl::Duration& timeout) {
  expire_pd_probes();
  if (auto retry = release_ledger_.claim(probe_clock_ms())) {
    schedule_release(std::move(*retry));
  }
  const absl::Time now = absl::Now();
  release_expired_waiting_reservations(now);
  release_expired_kv_unsafe_leases(now);
  ContinuousScheduler::step(timeout);
  // Send first generation token to decode instance.
  // Always check (not gated on last_step_prefill_) because chunked prefill
  // mode does not set that flag and a chunked prefill may complete at any step.
  // prefill_send_first_generation() internally checks
  // num_generated_tokens() == 1 so spurious calls are harmless.
  // Async DP and overlapped Prefill submit handoffs from their completion path,
  // never from the just-dispatched batch with placeholder tokens.
  if (options_.instance_role() != InstanceRole::DECODE &&
      !use_async_prefill_dp() &&
      !(options_.enable_schedule_overlap() && is_pd_prefill_role(options_))) {
    prefill_send_first_generation();
  }
}

bool DisaggPDScheduler::overlaps_decode_admission(
    const Request& request) const {
  const auto& state = request.state();
  return !batch_mode_.enable_chunked_prefill &&
         options_.instance_role() == InstanceRole::PREFILL &&
         has_remote_embeddings(state.embedding_receive) &&
         !state.decode_address.empty();
}

bool DisaggPDScheduler::admit_decode_grant(std::shared_ptr<Request> request) {
  if (overlaps_decode_admission(*request)) {
    // Retain the grant while E input or ingress space is pending.
    queue_embedding_admission(std::move(request));
    return true;
  }
  return submit_reserved_prefill(request);
}

bool DisaggPDScheduler::enqueue_input_ready_request(
    std::shared_ptr<Request> request) {
  if (overlaps_decode_admission(*request)) {
    CHECK(!request->state().decode_rpc_address.empty());
    return request_queue_.write(request);
  }
  enqueue_ready_request(std::move(request));
  return true;
}

void DisaggPDScheduler::process_overlap_batch_result(
    std::span<const std::shared_ptr<Request>> dispatched_requests) {
  if (!is_pd_prefill_role(options_)) {
    ContinuousScheduler::process_overlap_batch_result(dispatched_requests);
    return;
  }

  apply_cancel_requests();
  for (const auto& request : last_running_requests_) {
    if (request != nullptr) {
      request->update_connection_status();
    }
  }
  ContinuousScheduler::process_overlap_batch_result(dispatched_requests);
  prefill_send_first_generation(last_running_requests_);
  retire_finished_prefill_requests(last_running_requests_, dispatched_requests);
}

void DisaggPDScheduler::retire_finished_prefill_requests(
    std::vector<std::shared_ptr<Request>>& completed_batch_requests,
    std::span<const std::shared_ptr<Request>> in_flight_requests) {
  auto state = make_state();
  state.in_flight_prefill_requests = in_flight_requests;
  std::vector<std::shared_ptr<Request>> finished;
  for (auto it = completed_batch_requests.rbegin();
       it != completed_batch_requests.rend();
       ++it) {
    if (*it == nullptr) {
      continue;
    }
    policy_->collect_terminal(*it, state, finished);
  }
  if (finished.empty()) {
    return;
  }
  for (const auto& request : finished) {
    // An unselected continuation can still have a scheduling slot.
    chunk_queue_->erase(request);
  }
  response_processor_->process_completed_requests(finished);
}

void DisaggPDScheduler::enqueue_ready_request(
    std::shared_ptr<Request> request) {
  if (request->state().is_pd_probe() &&
      !probe_tracker_.track(request->service_request_id(),
                            request,
                            probe_clock_ms(),
                            request->state().pd_probe_timeout_ms)) {
    response_processor_->process_failed_request(
        request, {StatusCode::CANCELLED, "PD probe already retired"});
    return;
  }
  request->state().pd_decode_admission_deadline =
      RequestTiming::Clock::now() +
      std::chrono::milliseconds(
          DisaggPDConfig::get_instance().pd_decode_admission_timeout_ms());
  request->state().pd_dispatch_queued_at = RequestTiming::Clock::now();
  dispatch_waiting_requests_.fetch_add(1, std::memory_order_relaxed);
  if (request->offline()) {
    std::lock_guard<std::mutex> lock(offline_dispatch_waiters_mutex_);
    offline_waiter_deadline_ =
        std::min(offline_waiter_deadline_,
                 request->state().pd_decode_admission_deadline);
    offline_dispatch_waiters_.emplace_back(std::move(request));
    // The RPC signal may have been consumed before this producer published.
    // Check after publication so such a waiter triggers a new sweep.
    if (offline_dispatch_waiters_.back()->cancelled()) {
      prefill_dispatch_cancel_pending_.store(true, std::memory_order_release);
    }
    return;
  }
  prefill_request_queue_.enqueue(std::move(request));
}

void DisaggPDScheduler::append_request_queue_metrics(
    std::vector<std::pair<std::string, size_t>>& queues) {
  queues.emplace_back(
      scheduler_queue_metric::kPdDispatch,
      dispatch_waiting_requests_.load(std::memory_order_relaxed));
  queues.emplace_back(
      scheduler_queue_metric::kPdDispatchActive,
      dispatch_active_requests_.load(std::memory_order_relaxed));
  queues.emplace_back(scheduler_queue_metric::kPdKvPrepare,
                      kv_preparing_requests_.load(std::memory_order_relaxed));
  queues.emplace_back(
      scheduler_queue_metric::kPdReservation,
      reservation_waiting_requests_.load(std::memory_order_relaxed));
  queues.emplace_back(scheduler_queue_metric::kPdKvLease,
                      kv_unsafe_lease_holders_.load(std::memory_order_relaxed));
}

bool DisaggPDScheduler::discard_cancelled_dispatch_request(
    const std::shared_ptr<Request>& request) {
  if (has_remote_embeddings(request->state().embedding_receive) &&
      retire_terminal_input_request(request)) {
    kv_cache_manager_->deallocate(request.get());
    return true;
  }
  request->update_connection_status();
  if (!request->cancelled()) {
    return false;
  }
  _fail_queued_prefill(
      request, {StatusCode::CANCELLED, "Request cancelled before PD dispatch"});
  return true;
}

bool DisaggPDScheduler::submit_reserved_prefill(
    const std::shared_ptr<Request>& request) {
  if (request_queue_.write(request)) {
    return true;
  }
  LOG(ERROR) << "Prefill queue full after Decode reservation, request_id="
             << request->request_id()
             << ", reservation_id=" << request->state().pd_reservation_id
             << ", peer=" << request->state().decode_rpc_address;
  _fail_queued_prefill(request,
                       {StatusCode::RESOURCE_EXHAUSTED,
                        "Prefill scheduler queue is full",
                        FailureReason::TEMPORARY_OVERLOAD});
  return false;
}

void DisaggPDScheduler::_fail_queued_prefill(
    const std::shared_ptr<Request>& request,
    Status status) {
  release_failed_request(request);
  kv_cache_manager_->deallocate(request.get());
  response_processor_->process_failed_request(request, std::move(status));
}

int64_t DisaggPDScheduler::_decode_admission_timeout_or_fail(
    const std::shared_ptr<Request>& request) {
  const int64_t timeout_ms = _decode_admission_rpc_timeout_ms(
      request->state().pd_decode_admission_deadline);
  if (timeout_ms > 0) {
    return timeout_ms;
  }
  LOG(WARNING) << "Timed out waiting for Decode KV admission, request_id="
               << request->request_id()
               << ", decode=" << request->state().decode_address;
  _fail_queued_prefill(request,
                       {StatusCode::RESOURCE_EXHAUSTED,
                        "Timed out waiting for Decode KV admission",
                        FailureReason::TEMPORARY_OVERLOAD});
  return 0;
}

void DisaggPDScheduler::finish_dispatch_waiter(
    const std::shared_ptr<Request>& request,
    std::optional<int64_t> lookup_us) {
  PdHandoffAttempt attempt("prefill_allocation", *request);
  attempt.record_dispatch_wait(lookup_us);
  if (discard_cancelled_dispatch_request(request)) {
    attempt.finish("cancelled", "cancelled");
  } else {
    _decode_admission_timeout_or_fail(request);
    attempt.finish("failed", "decode_admission_timeout");
  }
  dispatch_waiting_requests_.fetch_sub(1, std::memory_order_relaxed);
}

void DisaggPDScheduler::sweep_offline_dispatch_waiters(bool cancellation) {
  std::deque<std::shared_ptr<Request>> removed;
  {
    std::lock_guard<std::mutex> lock(offline_dispatch_waiters_mutex_);
    const auto now = RequestTiming::Clock::now();
    if (!cancellation && now < offline_waiter_deadline_) {
      return;
    }
    offline_waiter_deadline_ = RequestTiming::TimePoint::max();
    std::erase_if(offline_dispatch_waiters_, [&](const auto& request) {
      const auto deadline = request->state().pd_decode_admission_deadline;
      if (!request->cancelled() && now < deadline) {
        offline_waiter_deadline_ = std::min(offline_waiter_deadline_, deadline);
        return false;
      }
      removed.emplace_back(request);
      return true;
    });
  }
  // Terminal callbacks and KV cleanup must run outside the producer lock.
  for (const auto& request : removed) {
    finish_dispatch_waiter(request);
  }
}

std::shared_ptr<Request> DisaggPDScheduler::pop_offline_dispatch_waiter() {
  std::lock_guard<std::mutex> lock(offline_dispatch_waiters_mutex_);
  if (offline_dispatch_waiters_.empty()) {
    return nullptr;
  }
  auto request = std::move(offline_dispatch_waiters_.front());
  offline_dispatch_waiters_.pop_front();
  return request;
}

void DisaggPDScheduler::sweep_dispatch_retries(
    std::deque<std::shared_ptr<Request>>& retries,
    RequestTiming::TimePoint& earliest,
    bool cancellation) {
  const auto now = RequestTiming::Clock::now();
  if (!cancellation && now < earliest) {
    return;
  }
  earliest = RequestTiming::TimePoint::max();
  std::erase_if(retries, [&](const auto& request) {
    const auto deadline = request->state().pd_decode_admission_deadline;
    if (request->cancelled() || now >= deadline) {
      finish_dispatch_waiter(request);
      return true;
    }
    earliest = std::min(earliest, deadline);
    return false;
  });
}

bool DisaggPDScheduler::should_dispatch_retry(const Request* ready,
                                              const Request& retry,
                                              bool last_was_retry,
                                              RequestTiming::TimePoint now) {
  constexpr auto retry_delay = std::chrono::milliseconds(1);
  if (now < retry.state().pd_dispatch_queued_at + retry_delay) {
    return false;
  }
  if (ready == nullptr) {
    return true;
  }
  if (ready->offline() != retry.offline()) {
    return !retry.offline();
  }
  return !last_was_retry;
}

// prefill send new request to remote instance
void DisaggPDScheduler::dispatch_requests() {
  DecodePeerLookups lookups;
  const auto discard_waiter = [this, &lookups](const RequestPtr& request) {
    if (!request->cancelled() &&
        RequestTiming::Clock::now() <
            request->state().pd_decode_admission_deadline) {
      return false;
    }
    const auto resolved = lookups.take(request);
    finish_dispatch_waiter(
        request,
        resolved ? std::optional<int64_t>(resolved->wait_us) : std::nullopt);
    return true;
  };
  PendingQueue pending;
  // Explicit refusals wait outside the creation-time heap. A retry gets
  // another turn after a bounded delay without blocking ready peers. The
  // original admission deadline remains authoritative across all turns.
  std::deque<RequestPtr> online_retries;
  std::deque<RequestPtr> offline_retries;
  auto online_deadline = RequestTiming::TimePoint::max();
  auto offline_deadline = RequestTiming::TimePoint::max();
  bool last_was_retry = false;
  while (true) {
    const bool cancellation = prefill_dispatch_cancel_pending_.exchange(
        false, std::memory_order_acq_rel);
    lookups.collect(pending, cancellation);
    pending.sweep(cancellation, discard_waiter);
    sweep_offline_dispatch_waiters(cancellation);
    sweep_dispatch_retries(online_retries, online_deadline, cancellation);
    sweep_dispatch_retries(offline_retries, offline_deadline, cancellation);
    bool exit_requested = false;
    drain_dispatch_queue(
        prefill_request_queue_, &pending, &exit_requested, discard_waiter);
    if (exit_requested) {
      break;
    }

    auto& retries = online_retries.empty() ? offline_retries : online_retries;
    if (pending.empty() && online_retries.empty() && !offline_retries.empty() &&
        last_was_retry) {
      auto next = pop_offline_dispatch_waiter();
      if (next && !discard_waiter(next)) {
        pending.push(std::move(next));
      }
    }
    const bool take_retry =
        !retries.empty() &&
        should_dispatch_retry(pending.empty() ? nullptr : pending.top().get(),
                              *retries.front(),
                              last_was_retry,
                              RequestTiming::Clock::now());
    if (pending.empty() && !take_retry) {
      const auto timeout = std::chrono::milliseconds(
          lookups.waiting() || !retries.empty() ? 1 : 100);
      // Wait for online request until timeout.
      // If timeout, try to get offline request once. If no offline request,
      // continue to wait for online request. This can avoid offline request
      // blocking online request for too long time.
      std::shared_ptr<Request> incoming;
      if (!prefill_request_queue_.wait_dequeue_timed(incoming, timeout)) {
        incoming = pop_offline_dispatch_waiter();
        if (incoming == nullptr) {
          continue;
        }
      }
      if (incoming == nullptr) {
        break;
      }
      if (!discard_waiter(incoming)) {
        pending.push(std::move(incoming));
      }
      // A retry can become due and a peer lookup can finish during the wait.
      // Re-enter selection with fresh priorities, cancellation and deadlines.
      continue;
    }

    last_was_retry = take_retry;
    auto request = take_retry ? retries.front() : pending.top();
    if (take_retry) {
      retries.pop_front();
    } else {
      pending.pop();
    }
    const auto resolved = lookups.take(request);
    const auto& expected = request->state().pd_decode_incarnation;
    const auto& target = request->state().decode_address;
    InstanceInfo remote_info;
    if (resolved) {
      remote_info = resolved->peer;
    } else if (!expected.empty()) {
      std::lock_guard<std::mutex> lock(instance_channel_map_mutex_);
      const auto cached = remote_instances_info_.find(target);
      if (cached != remote_instances_info_.end() &&
          cached->second.incarnation_id == expected) {
        remote_info = cached->second;
      }
    }
    if (!resolved && remote_info.name.empty() && !target.empty() &&
        !request->cancelled() &&
        RequestTiming::Clock::now() <
            request->state().pd_decode_admission_deadline) {
      lookups.defer(request, xservice_client_);
      continue;
    }
    dispatch_active_requests_.fetch_add(1, std::memory_order_relaxed);
    dispatch_waiting_requests_.fetch_sub(1, std::memory_order_relaxed);
    ScopeGuard dispatch_guard([this] {
      dispatch_active_requests_.fetch_sub(1, std::memory_order_relaxed);
    });
    PdHandoffAttempt attempt("prefill_allocation", *request);
    attempt.record_dispatch_wait(
        resolved ? std::optional<int64_t>(resolved->wait_us) : std::nullopt);
    auto admission_timeout_or_fail =
        [&](const std::shared_ptr<Request>& queued) {
          const int64_t timeout_ms = _decode_admission_timeout_or_fail(queued);
          if (timeout_ms == 0) {
            attempt.finish("failed", "decode_admission_timeout");
          }
          return timeout_ms;
        };
    if (discard_cancelled_dispatch_request(request)) {
      attempt.finish("cancelled", "cancelled");
      continue;
    }

    std::string selected_instance = request->state().decode_address;
    if (selected_instance.empty()) {
      attempt.finish("rejected", "missing_decode_address");
      response_processor_->process_failed_request(
          request,
          {StatusCode::INVALID_ARGUMENT,
           "No decode address provided to the prefill instance"});
      continue;
    }

    // Stamp the reservation attempt before the RPC: unlink may arrive while
    // AddNewRequests is in flight, even if the name is later linked again.
    {
      std::lock_guard<std::mutex> lock(decode_availability_mutex_);
      request->state().decode_link_epoch =
          decode_link_epochs_[selected_instance];
    }

    std::vector<std::shared_ptr<Request>> requests;
    requests.emplace_back(request);

    const int64_t lookup_timeout_ms = admission_timeout_or_fail(request);
    if (lookup_timeout_ms == 0) {
      continue;
    }
    if (discard_cancelled_dispatch_request(request)) {
      attempt.finish("cancelled", "cancelled");
      continue;
    }
    // Never reserve Decode blocks without the identity required to release
    // them after a timeout or a failed transfer.
    if (remote_info.name.empty() || remote_info.rpc_address.empty() ||
        remote_info.incarnation_id.empty()) {
      attempt.finish("failed", "peer_lookup");
      _fail_queued_prefill(request,
                           {StatusCode::UNAVAILABLE,
                            "failed to fetch remote decode instance info"});
      continue;
    }
    if (!expected.empty() && expected != remote_info.incarnation_id) {
      attempt.finish("rejected", "decode_incarnation");
      _fail_queued_prefill(request,
                           {StatusCode::UNAVAILABLE,
                            "Decode instance was replaced",
                            FailureReason::DECODE_REPLACED});
      continue;
    }
    {
      std::lock_guard<std::mutex> lock(instance_channel_map_mutex_);
      auto& cached = remote_instances_info_[selected_instance];
      if (cached.incarnation_id != remote_info.incarnation_id ||
          cached.rpc_address != remote_info.rpc_address) {
        instance_channel_map_.erase(selected_instance);
      }
      cached = remote_info;
    }
    request->state().pd_decode_incarnation = remote_info.incarnation_id;

    const PdTopoResult topo_result = check_pd_topo(
        instance_info_, remote_info, options_.kv_cache_transfer_mode());
    const bool allow_pd_topo = topo_result.status == PdTopoStatus::ALLOW_HOMO ||
                               topo_result.status == PdTopoStatus::ALLOW_HETERO;
    if (!allow_pd_topo) {
      attempt.finish("rejected", "topology");
      if (topo_result.status == PdTopoStatus::INVALID_REMOTE) {
        std::lock_guard<std::mutex> lock(instance_channel_map_mutex_);
        instance_channel_map_.erase(selected_instance);
        remote_instances_info_.erase(selected_instance);
      }
      response_processor_->process_failed_request(
          request,
          {StatusCode::INVALID_ARGUMENT,
           "decode instance " + selected_instance +
               " is incompatible: " + topo_result.reason});
      continue;
    }
    // The destination's DECLARED KV split width is what decides which block
    // mapping a push may use. Deriving it from the response's group types
    // instead made the gate width-blind: it was true for a destination that
    // declares kv_split_size = 1 -- the settled decode width -- and then every
    // source shard addressed the same destination blocks. Refuse before the
    // decode reservation and the AddNewRequests RPC when the pair is not
    // expressible as a mapping. resolve_kv_split_plan is the shared
    // validation compose the same decision.
    // The admission sequence (registry snapshot -> fail closed -> width
    // plan -> reject) lives in admit_kv_split_request; the record this
    // dispatch just seeded the registry with is the one the helper reads
    // back under the lock. remote_info stays in hand for the topology
    // checks above and the response-side re-resolve below.
    if (!admit_kv_split_request(request,
                                selected_instance,
                                /*release_prefill_blocks=*/false)
             .has_value()) {
      attempt.finish("rejected", "kv_layout");
      continue;
    }
    if (topo_result.status == PdTopoStatus::ALLOW_HETERO && VLOG_IS_ON(1)) {
      const PdTopo local_topo = get_pd_topo(instance_info_);
      const PdTopo remote_topo = get_pd_topo(remote_info);
      VLOG(1) << "Allow hetero pd topo guard: local dp/tp="
              << local_topo.dp_size << "/" << local_topo.tp_size
              << ", remote dp/tp=" << remote_topo.dp_size << "/"
              << remote_topo.tp_size;
    }
    auto stub = create_rpc_channel(
        selected_instance, request->state().pd_decode_admission_deadline);
    if (stub == nullptr) {
      if (admission_timeout_or_fail(request) == 0) {
        continue;
      }
      attempt.finish("failed", "channel");
      response_processor_->process_failed_request(
          request, {StatusCode::UNKNOWN, "Fail to create rpc channel"});
      continue;
    }

    if (request->state().pd_reservation_id.empty()) {
      request->state().pd_reservation_id = ShortUUID().random();
    }

    // NOTE: TODO: maybe we need to support batch disatch
    // later, this maybe decrease the communication cost.
    // currently we only support one request per dispatch.

    // TODO: try to get a batch request.

    // TODO: send the request to the selected D instance
    // Send 'DisaggRequests' and recv 'DisaggResponses'
    Timer decode_allocation_timer;
    const auto allocation_prepare_started = RequestTiming::Clock::now();
    xllm::proto::DisaggRequests reqs;
    xllm::proto::DisaggResponses resps;
    // prefill name (ID) and incarnation_id
    reqs.set_prefill_name(xservice_client_->get_instance_name());
    reqs.set_expected_decode_incarnation(remote_info.incarnation_id);
    const std::string prefill_incarnation_id =
        xservice_client_->get_incarnation_id();
    if (!prefill_incarnation_id.empty()) {
      reqs.set_prefill_incarnation_id(prefill_incarnation_id);
    }
    const int64_t prefill_registration_revision =
        xservice_client_->get_registration_revision();
    if (prefill_registration_revision > 0) {
      reqs.set_prefill_registration_revision(prefill_registration_revision);
    }
    // Covers this one AddNewRequests RPC as a whole; see
    // RpcObservationContext in observability.proto.
    reqs.mutable_rpc_context()->set_schema_version(1);
    reqs.mutable_reqs()->Reserve(requests.size());
    // currently we only support one request once.
    bool valid_requests = true;
    for (size_t i = 0; i < requests.size(); ++i) {
      if (!fill_decode_allocation_request(*requests[i], reqs.add_reqs())) {
        const Status status(StatusCode::INVALID_ARGUMENT,
                            "Invalid VLM PD metadata");
        response_processor_->process_failed_request(requests[i], status);
        valid_requests = false;
        break;
      }
    }
    if (!valid_requests) {
      attempt.finish("rejected", "request_metadata");
      std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
      for (const auto& failed : requests) {
        req_to_channel_map_.erase(failed->request_id());
      }
      continue;
    }
    reqs.mutable_cluster_infos()->mutable_cluster_ids()->Add(
        instance_info_.cluster_ids.begin(), instance_info_.cluster_ids.end());
    reqs.mutable_cluster_infos()->mutable_addrs()->Add(
        instance_info_.addrs.begin(), instance_info_.addrs.end());
    reqs.mutable_cluster_infos()->mutable_ports()->Add(
        instance_info_.ports.begin(), instance_info_.ports.end());
    reqs.mutable_cluster_infos()->set_dp_size(options_.dp_size());
    attempt.record_prepare(observe_pd_elapsed("prefill_allocation_prepare",
                                              allocation_prepare_started));
    const double allocation_prepare_microseconds =
        decode_allocation_timer.elapsed_microseconds();

    // Include every reservation RPC in the same non-renewable wait budget.
    const int64_t reservation_timeout_ms = admission_timeout_or_fail(request);
    if (reservation_timeout_ms == 0) {
      continue;
    }
    // One request per allocation RPC. Reserve bookkeeping before the peer
    // can allocate any blocks, even if its acknowledgement is lost.
    const auto admission = release_ledger_.reserve(
        request->request_id(), request->state().pd_reservation_id);
    if (admission != PdReleaseLedger::Admission::RESERVED) {
      const bool full = admission == PdReleaseLedger::Admission::FULL;
      attempt.finish("rejected",
                     full ? "release_capacity" : "duplicate_reservation");
      LOG_EVERY_N(WARNING, 100)
          << "event=pd_release_admission_rejected full=" << full
          << " pending=" << release_ledger_.pending();
      kv_cache_manager_->deallocate(request.get());
      response_processor_->process_failed_request(
          request,
          {StatusCode::RESOURCE_EXHAUSTED,
           full ? "Prefill release capacity exhausted"
                : "Duplicate Decode reservation",
           FailureReason::TEMPORARY_OVERLOAD});
      continue;
    }
    {
      std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
      for (auto& req : requests) {
        req_to_channel_map_[req->request_id()] = stub;
      }
    }

    // TODO: sync rpc here currently
    brpc::Controller cntl;
    // A replay may be rejected even though the first call reserved Decode KV.
    // Keep ambiguous outcomes on the release ledger instead of replaying them.
    cntl.set_max_retry(0);
    cntl.set_timeout_ms(reservation_timeout_ms);
    Timer allocation_rpc_timer;
    reqs.mutable_rpc_context()->set_rpc_attempt_id(
        attempt.new_rpc_attempt_id());
    const auto allocation_rpc_started = RequestTiming::Clock::now();
    stub->AddNewRequests(&cntl, &reqs, &resps, nullptr);
    attempt.record_rpc_elapsed(
        observe_pd_elapsed("prefill_allocation_rpc", allocation_rpc_started));
    const double allocation_rpc_microseconds =
        allocation_rpc_timer.elapsed_microseconds();
    // Use the actual reservation peer for both accepted and ambiguous replies.
    const std::string allocation_peer =
        cntl.remote_side().port == 0
            ? remote_info.rpc_address
            : butil::endpoint2str(cntl.remote_side()).c_str();
    const auto failure =
        decode_allocation_failure(cntl, requests.size(), resps.resps_size());
    if (failure.has_value()) {
      // Transport ambiguity still follows the original release ledger.
      // Force discovery on the next request in case the address changed.
      {
        std::lock_guard<std::mutex> lock(instance_channel_map_mutex_);
        instance_channel_map_.erase(selected_instance);
        remote_instances_info_.erase(selected_instance);
      }
      attempt.finish("failed", failure->reason);
      LOG(ERROR) << "Failed to add new requests to decode instance : "
                 << selected_instance << ", error text : " << cntl.ErrorText()
                 << ", expected_responses=" << requests.size()
                 << ", received_responses=" << resps.resps_size();
      for (auto& request : requests) {
        // The RPC may have allocated Decode blocks before its reply was lost.
        request->state().decode_rpc_address = allocation_peer;
        if (admission_timeout_or_fail(request) == 0) {
          continue;
        }
        release_failed_request(request);
        response_processor_->process_failed_request(request, failure->status);
      }
      continue;
    }

    // check reqs which can not dispatch to D instance,
    // and push back to prefill_request_queue_
    for (size_t i = 0; i < requests.size(); ++i) {
      if (resps.resps()[i].status_code() != 200) {
        release_ledger_.relinquish(requests[i]->request_id(),
                                   requests[i]->state().pd_reservation_id);
        if (discard_cancelled_dispatch_request(requests[i])) {
          attempt.finish("cancelled", "cancelled");
          continue;
        }
        if (resps.resps()[i].status_code() ==
            kDecodeConstraintRejectedStatusCode) {
          attempt.finish("rejected", "constraint");
          reject_unreconcilable_kv_split(
              requests[i],
              selected_instance,
              "cannot restore the forwarded structured-output constraint",
              /*release_prefill_blocks=*/true);
          continue;
        }
        if (is_permanent_rejection(resps.resps()[i].status_code())) {
          const int32_t code = resps.resps()[i].status_code();
          attempt.finish("rejected",
                         code == kDecodeInvalidRequestStatusCode
                             ? "invalid_request"
                             : "prompt_capacity");
          LOG(ERROR) << "Decode capacity rejection, status=" << code
                     << ", request_id=" << requests[i]->request_id()
                     << ", prompt_tokens="
                     << requests[i]->state().prompt_tokens.size()
                     << ", selected_instance=" << selected_instance;
          do_permanent_rejection(requests[i], code);
          continue;
        }
        const auto code = resps.resps()[i].status_code();
        if (auto refusal = decode_refusal_status(code, requests[i]->state())) {
          if (refusal->reason() == FailureReason::DECODE_REPLACED) {
            // The address can already belong to a different Decode process.
            {
              std::lock_guard<std::mutex> lock(instance_channel_map_mutex_);
              instance_channel_map_.erase(selected_instance);
              remote_instances_info_.erase(selected_instance);
            }
            attempt.finish("rejected", "decode_incarnation");
          } else if (refusal->reason() == FailureReason::DECODE_BUSY) {
            attempt.finish("rejected",
                           requests[i]->state().is_pd_probe() ? "probe_capacity"
                                                              : "decode_busy");
          } else {
            attempt.finish("failed", "decode_error");
          }
          _fail_queued_prefill(requests[i], std::move(*refusal));
          continue;
        }
        // A definitive refusal owns no Decode reservation. Do not carry the
        // previous RPC channel through another lookup or cancellation.
        release_failed_request(requests[i]);
        if (admission_timeout_or_fail(requests[i]) == 0) {
          continue;
        }
        attempt.finish(
            "retry",
            code == kDecodeBusyStatusCode ? "decode_capacity" : "decode_error",
            /*log_level=*/2);
        requests[i]->state().pd_dispatch_queued_at =
            RequestTiming::Clock::now();
        dispatch_waiting_requests_.fetch_add(1, std::memory_order_relaxed);
        auto& queue = requests[i]->offline() ? offline_retries : online_retries;
        auto& earliest =
            requests[i]->offline() ? offline_deadline : online_deadline;
        earliest = std::min(earliest,
                            requests[i]->state().pd_decode_admission_deadline);
        queue.push_back(requests[i]);

      } else {
        requests[i]->state().decode_rpc_address = allocation_peer;
        const auto& resp = resps.resps()[i];
        attempt.record_reservation(resp);
        for (auto& sequence : requests[i]->sequences()) {
          TransferKVInfo info;
          info.request_id = requests[i]->request_id();
          info.reservation_id = requests[i]->state().pd_reservation_id;
          // Re-resolve with the allocation response now at hand: the plan is
          // unchanged (same declared widths and write mode) while the
          // response's group layout decides whether the rank-local mapping
          // claim is appropriate for this destination.
          const KvSplitDispatchPlan resolved =
              resolve_kv_split_plan(instance_info_.kv_split_size,
                                    instance_info_.cp_index_write_mode,
                                    remote_info,
                                    &resp);
          info.rank_local_mapping = resolved.rank_local_mapping;
          info.replicated_swa = instance_info_.kv_split_size > 1 &&
                                util::is_deepseek_v41_model_type(
                                    engine_->model_args().model_type());
          info.mappings.reserve(resp.groups_size());
          for (const proto::KVTransferGroup& proto_group : resp.groups()) {
            KVTransferMapping mapping;
            mapping.group_id = proto_group.group_id();
            mapping.remote_ids.assign(proto_group.ids().begin(),
                                      proto_group.ids().end());
            mapping.remote_shared_num = proto_group.remote_shared_num();
            info.mappings.emplace_back(std::move(mapping));
          }
          info.dp_rank = resps.resps()[i].dp_rank();
          // The same record the gate above resolved against: the unlocked
          // operator[] read here could observe a mid-flight registration
          // (and inserts a default width-1 record for a missing key) while
          // the gate used the scoped snapshot -- keep one source of truth.
          info.remote_instance_info = remote_info;

          sequence->kv_state().set_transfer_kv_info(std::move(info));

          // Compress the per-group transfer cursors to the D-side shared
          // count so this rank starts pushing at the first block D needs.
          advance_transfer_cursor_to_shared_prefix(
              sequence.get(),
              static_cast<uint32_t>(instance_info_.kv_split_size));
        }

        if (discard_cancelled_dispatch_request(requests[i])) {
          attempt.finish("cancelled", "cancelled");
          continue;
        }
        if (admission_timeout_or_fail(requests[i]) == 0) {
          continue;
        }
        const auto enqueue_started = RequestTiming::Clock::now();
        const bool queued = admit_decode_grant(requests[i]);
        observe_pd_elapsed("prefill_enqueue", enqueue_started);
        attempt.finish(queued ? "succeeded" : "failed",
                       queued ? "none" : "prefill_queue_full",
                       /*log_level=*/queued ? 2 : 1);
      }
    }
    VLOG(20) << "Prefill Decode allocation request_id="
             << requests.front()->request_id()
             << ", request_count=" << requests.size()
             << ", prepare_ms=" << allocation_prepare_microseconds / 1000.0
             << ", rpc_ms=" << allocation_rpc_microseconds / 1000.0
             << ", total_ms="
             << decode_allocation_timer.elapsed_microseconds() / 1000.0;
  }
}

void DisaggPDScheduler::wait_prefill_handoffs() {
  // The empty-task fence below proves "all previously queued tasks finished"
  // only because each pool is a single FIFO worker. Fail loudly if that
  // invariant drifts: with >1 worker an empty task could run before an
  // in-flight handoff that still borrows req_to_channel_map_ / weights.
  CHECK_EQ(prefill_threadpool_.size(), 1u)
      << "prefill_threadpool_ must be single-threaded for the handoff fence";
  CHECK_EQ(reservation_release_threadpool_.size(), 1u)
      << "reservation_release_threadpool_ must be single-threaded for the "
         "handoff fence";
  // Response continuations can still post handoffs. Drain their producers
  // before fencing the two pools that consume those handoffs and releases.
  response_processor_->wait_completion();
  TaskGroup send_done(/*count=*/1);
  prefill_threadpool_.schedule(send_done.wrap([] {}));
  send_done.wait();
  TaskGroup release_done(/*count=*/1);
  reservation_release_threadpool_.schedule(release_done.wrap([] {}));
  release_done.wait();
  response_processor_->wait_completion();
}

std::vector<std::shared_ptr<Request>>
DisaggPDScheduler::on_prefill_requests_completed(
    std::vector<std::shared_ptr<Request>> requests) {
  prefill_send_first_generation_for_requests(
      requests, options_.enable_schedule_overlap());
  // The handoff consume nulls every entry it took; drop the holes so the
  // caller requeues only the survivors.
  requests.erase(std::remove(requests.begin(), requests.end(), nullptr),
                 requests.end());
  return requests;
}

void DisaggPDScheduler::prefill_send_first_generation() {
  // Isolation for the sync entry lives here, not only at the caller: in async
  // DP mode first tokens are delivered via on_prefill_requests_completed() at
  // harvest time, and running_requests_/running_sequences_ are emptied during
  // the async launch. A stray caller here would silently miss the handoff (or
  // double-send, since the num_generated_tokens()==1 check is shared).
  if (use_async_prefill_dp()) {
    LOG(DFATAL) << "prefill_send_first_generation() must not be called in "
                   "async DP prefill mode; first tokens go through "
                   "on_prefill_requests_completed()";
    return;
  }
  if (running_sequences_.empty()) {
    return;
  }
  prefill_send_first_generation_for_requests(running_requests_);
}

void DisaggPDScheduler::prefill_send_first_generation(
    std::vector<std::shared_ptr<Request>>& completed_requests) {
  prefill_send_first_generation_for_requests(
      completed_requests, /*require_committed_generation=*/true);
}

void DisaggPDScheduler::prefill_send_first_generation_for_requests(
    std::vector<std::shared_ptr<Request>>& candidate_requests,
    bool require_committed_generation) {
  std::vector<PrefillHandoff> requests;
  std::vector<std::shared_ptr<Request>> non_stream_requests;
  requests.reserve(candidate_requests.size());
  non_stream_requests.reserve(candidate_requests.size());
  for (auto& candidate : candidate_requests) {
    auto request = candidate;
    if (request == nullptr || request->cancelled() ||
        request->error_status().has_value()) {
      continue;
    }
    // Async execution can expose a speculative placeholder before the output
    // is committed. Overlap therefore gates on the committed token count.
    const int32_t generated_tokens =
        require_committed_generation
            ? request->sequences()[0]->num_committed_generated_tokens()
            : request->sequences()[0]->num_generated_tokens();
    if (generated_tokens == 1) {
      // Prefill forward finished; release receive sessions before handoff.
      request->release_embedding_receive();
      dp_request_load_.remove(request);
      if (!options_.disable_log_stats()) {
        request->log_prefill_statistic(request->elapsed_seconds());
      }
      // EOS or max_tokens=1 can finish generation on Prefill. Deliver a
      // terminal response instead of a handoff-only response: the service
      // discards non-stream Prefill responses while waiting for Decode.
      if (request->finished()) {
        candidate = nullptr;
        release_failed_request(request);
        response_processor_->process_completed_request(request);
        cache_prefill_blocks(request.get());
        kv_cache_manager_->deallocate(request.get());
        continue;
      }
      // Reclaim has published the Prefill step before this scheduler hands the
      // request to the worker. Pass a value snapshot, never the live step ring.
      auto trace = request->snapshot_engine_trace(InstanceRole::PREFILL);
      requests.emplace_back(PrefillHandoff{
          request,
          trace.has_value()
              ? std::make_unique<proto::EngineRequestTrace>(std::move(*trace))
              : nullptr});
      if (!request->state().stream) {
        non_stream_requests.emplace_back(request);
      }
      candidate = nullptr;
    }
  }
  // call non_stream_request's callback in P instance when its prefill ends
  if (!non_stream_requests.empty()) {
    response_processor_->process_completed_requests(non_stream_requests,
                                                    /*terminal=*/false);
  }

  for (auto& handoff : requests) {
    // Queue wait until the Prefill response is delivered is recorded
    // separately from the preparation work; the attempt starts later.
    const auto queued_at = RequestTiming::Clock::now();
    const Request& request = *handoff.request;
    // The delivery callback records the submitted token count. Enqueue
    // handoff behind that response on its owning FIFO to preserve token order.
    response_processor_->schedule_after_response(
        request, [this, handoff = std::move(handoff), queued_at]() mutable {
          const auto response_ready_at = RequestTiming::Clock::now();
          prefill_threadpool_.schedule([this,
                                        handoff = std::move(handoff),
                                        queued_at,
                                        response_ready_at]() {
            send_prefill_first_generation(handoff.request,
                                          handoff.trace.get(),
                                          queued_at,
                                          response_ready_at);
          });
        });
  }
}

void DisaggPDScheduler::send_prefill_first_generation(
    const std::shared_ptr<Request>& request,
    proto::EngineRequestTrace* prefill_trace,
    RequestTiming::TimePoint queued_at,
    RequestTiming::TimePoint response_ready_at) {
  // Preparation starts here, after the Prefill response has been delivered.
  // The Router already closed this request. The asynchronous cancellation
  // queue may still be pending, but P still owns the unsent reservation.
  if (request->prefill_output_closed()) {
    VLOG(1) << "event=pd_handoff_skipped reason=router_closed request_id="
            << encode_log_field(request->request_id()) << " reservation="
            << encode_log_field(request->state().pd_reservation_id);
    release_failed_request(request);
    kv_cache_manager_->deallocate(request.get());
    return;
  }

  // Using the enqueue time would double count the response drain that
  // record_response_ready_wait() already reports on the same attempt.
  const RequestTiming::TimePoint prepare_started = RequestTiming::Clock::now();
  PdHandoffAttempt attempt(
      "prefill_first_generation", *request, prepare_started);
  if (attempt.collect_detail()) {
    attempt.record_response_ready_wait(
        std::chrono::duration_cast<std::chrono::microseconds>(
            response_ready_at - queued_at)
            .count());
  }
  // send request first token to remote instance
  // TODO: here we only support one sequence for now.
  auto fail_request = [this](const std::shared_ptr<Request>& request,
                             Status status) {
    response_processor_->process_failed_request(request, status);
    {
      std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
      req_to_channel_map_.erase(request->request_id());
    }
    response_processor_->wait_completion();
    kv_cache_manager_->deallocate(request.get());
  };
  // Release the Decode reservation when handoff preparation or the
  // FirstGeneration RPC fails. The non-stream Prefill response is only a
  // phase output (finished=false), so failure must send a terminal error.
  auto fail_handoff_request = [this, &fail_request](
                                  const std::shared_ptr<Request>& request,
                                  Status status) {
    release_failed_request(request);
    if (request->state().stream) {
      fail_request(request, status);
      return;
    }
    response_processor_->process_failed_request(request, status);
    response_processor_->wait_completion();
    kv_cache_manager_->deallocate(request.get());
  };
  // TODO: support batch request later
  proto::DisaggGenerationsRequests gens;
  auto gen = gens.mutable_multi_gens()->Add();
  gen->set_req_id(request->request_id());
  gen->set_mrope_position_delta(
      request->sequences()[0]->get_mrope_position_delta());
  gen->set_x_request_id(request->x_request_id());
  gen->set_x_request_time(request->x_request_time());
  const size_t num_cached_tokens = request->num_prefix_cache_tokens();
  if (num_cached_tokens >
      static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    LOG(WARNING) << "Invalid num_cached_tokens on prefill, request_id: "
                 << request->request_id()
                 << ", num_cached_tokens: " << num_cached_tokens
                 << ". Falling back to 0.";
    gen->set_num_cached_tokens(0);
  } else {
    gen->set_num_cached_tokens(static_cast<int32_t>(num_cached_tokens));
  }
  fill_first_generation_token(*request->sequences().front(), gen);
  gen->set_kv_cache_transfer_mode(options_.kv_cache_transfer_mode());
  // PUSH is completed before FirstGeneration. Only native PULL needs
  // source cache metadata in this request.
  if (options_.kv_cache_transfer_mode() == "PULL") {
    ADD_VECTOR_TO_PROTO(gen->mutable_cluster_ids(), instance_info_.cluster_ids);
    ADD_VECTOR_TO_PROTO(gen->mutable_addrs(), instance_info_.addrs);
    Sequence* sequence = request->sequences()[0].get();
    for (const auto& [block_type, blocks] : sequence->kv_state().blocks()) {
      if (blocks.empty() || !is_kv_split_cache_block_type(block_type)) {
        continue;
      }
      proto::KVTransferGroup* group = gen->add_source_groups();
      group->set_group_id(cache_group_id(block_type));
      group->mutable_ids()->Reserve(blocks.size());
      for (const Block& block : blocks) {
        if (block.is_valid()) {
          group->add_ids(static_cast<uint64_t>(block.id()));
        } else {
          CHECK(block_type == BlockType::SWA)
              << "Prefill PULL source contains an invalid non-SWA block, "
              << "group_id=" << cache_group_id(block_type);
        }
      }
    }
    if (has_linear_attention_layers(engine_->model_args())) {
      const int32_t linear_state_id =
          sequence->last_block_id(BlockType::LINEAR);
      CHECK_GE(linear_state_id, 0)
          << "Prefill did not allocate a linear-state slot.";
      proto::KVTransferGroup* group = gen->add_source_groups();
      group->set_group_id(cache_group_id(BlockType::LINEAR));
      group->add_ids(static_cast<uint64_t>(linear_state_id));
    }
    gen->set_dp_size(instance_info_.dp_size);
    gen->set_dp_rank(sequence->dp_rank());
  }
  if (options_.num_speculative_tokens() > 0 &&
      SpeculativeConfig::is_eagle_family(options_.speculative_algorithm())) {
    torch::Tensor embedding =
        request->sequences()[0]->get_mtp_bootstrap_embedding();
    if (!embedding.defined()) {
      LOG(ERROR) << "Missing MTP bootstrap embedding, request_id: "
                 << request->request_id();
      fail_handoff_request(
          request, {StatusCode::UNKNOWN, "Missing MTP bootstrap embedding"});
      return;
    }
    torch::Tensor embedding_cpu = safe_to(embedding, torch::kCPU);
    if (!util::torch_to_proto(embedding_cpu,
                              gen->mutable_mtp_bootstrap_embedding())) {
      LOG(ERROR) << "Failed to serialize MTP bootstrap embedding, "
                 << "request_id: " << request->request_id();
      fail_handoff_request(
          request,
          {StatusCode::UNKNOWN, "Failed to serialize MTP bootstrap embedding"});
      return;
    }
    request->sequences()[0]->clear_mtp_bootstrap_embedding();
  }

  // send first gens to remote instance
  std::shared_ptr<proto::DisaggPDService_Stub> stub;
  {
    std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
    const auto it = req_to_channel_map_.find(request->request_id());
    if (it != req_to_channel_map_.end()) {
      stub = it->second;
    }
  }
  if (stub == nullptr) {
    attempt.finish("failed", "channel");
    fail_handoff_request(
        request, {StatusCode::UNAVAILABLE, "Missing Decode handoff channel"});
    return;
  }

  fill_first_generation_observation(*request, prefill_trace, gen);

  // TODO: Async call later
  proto::Status resp;
  brpc::Controller cntl;
  // Covers this one FirstGeneration RPC as a whole; see
  // RpcObservationContext in observability.proto.
  gens.mutable_rpc_context()->set_schema_version(1);
  gens.mutable_rpc_context()->set_rpc_attempt_id(attempt.new_rpc_attempt_id());
  const int64_t prepare_us =
      observe_pd_elapsed("prefill_first_generation_prepare", prepare_started);
  attempt.record_prepare(prepare_us);
  if (gen->has_prefill_engine_trace()) {
    gen->mutable_prefill_engine_trace()
        ->mutable_prefill()
        ->mutable_timing()
        ->set_handoff_prepare_ms(static_cast<double>(prepare_us) / 1000.0);
  }
  // Cancellation may arrive while the Prefill response or handoff is queued.
  if (request->cancelled()) {
    attempt.finish("cancelled", "cancelled");
    fail_handoff_request(
        request, {StatusCode::CANCELLED, "Request cancelled before handoff"});
    return;
  }
  const auto rpc_started = RequestTiming::Clock::now();
  stub->FirstGeneration(&cntl, &gens, &resp, nullptr);
  attempt.record_rpc_elapsed(
      observe_pd_elapsed("prefill_first_generation_rpc", rpc_started));

  const bool sent_first_generation = !cntl.Failed() && resp.ok();
  if (!sent_first_generation) {
    attempt.finish("failed", cntl.Failed() ? "transport" : "decode_rejected");
    LOG(ERROR) << "Failed to send first generation to decode instance : "
               << request->state().decode_address
               << ", error text : " << cntl.ErrorText()
               << ", response status: " << resp.ok();
    fail_handoff_request(
        request,
        {StatusCode::UNAVAILABLE,
         "Failed to send first generation to decode instance"});
    return;
  }

  // Use the original ingress clock after Decode acknowledges acceptance.
  // This completes ingress TTFT only; generation stages remain pd_local.
  // Never subtract clocks across hosts.
  request->state().timing->mark_pd_handoff_accepted();
  attempt.finish("succeeded", "none", /*log_level=*/2);
  request->record_server_first_token();
  request->end_inflight();

  // The handoff succeeded, so the Decode instance owns the reservation.
  {
    std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
    request->state().decode_rpc_address.clear();
    release_ledger_.relinquish(request->request_id(),
                               request->state().pd_reservation_id);
    req_to_channel_map_.erase(request->request_id());
  }
  cache_prefill_blocks(request.get());
  kv_cache_manager_->deallocate(request.get());
}

void DisaggPDScheduler::release_failed_request(
    const std::shared_ptr<Request>& request) {
  // Two terminal paths (batch output and terminal collection) can call this
  // for the same request. Serialize the gate with the channel erase: the first
  // caller takes the address and sends the release; later callers see it empty.
  std::string address;
  bool unsafe = false;
  {
    std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
    req_to_channel_map_.erase(request->request_id());
    unsafe = request->kv_push_unsafe();
    address = std::move(request->state().decode_rpc_address);
    request->state().decode_rpc_address.clear();
  }
  if (address.empty()) {
    if (unsafe) {
      LOG(WARNING) << "Unsafe KV push release skipped: the Decode address was "
                   << "already consumed by another terminal path or the "
                   << "request was never accepted, request_id="
                   << request->request_id();
    }
    return;
  }
  const std::string req_id = request->request_id();
  const std::string reservation_id = request->state().pd_reservation_id;
  if (reservation_id.empty()) {
    LOG(ERROR)
        << "Cannot release Decode reservation without identity, request_id="
        << req_id << ", peer=" << address << ", unsafe=" << unsafe;
    return;
  }

  if (unsafe) {
    const auto& context = request->observation_context();
    LOG(WARNING) << "event=pd_transfer_terminal result=unsafe_push"
                 << " service_request_id="
                 << encode_log_field(request->service_request_id())
                 << " attempt="
                 << (context ? context->correlation().attempt_seq() : 0)
                 << " p=" << instance_info_.name
                 << " d=" << request->state().decode_address
                 << " d_incarnation=" << request->state().pd_decode_incarnation
                 << " reservation=" << reservation_id
                 << " cancelled=" << request->cancelled();
  }
  // This request has been removed from the scheduling queue. LLMEngine::step
  // waits for every worker, whose step_internal waits for all PUSH futures
  // (also in overlap mode). Thus prior chunks cannot still write remote KV,
  // and this failed request cannot enter a later batch or FirstGeneration.
  // Capture values only: neither Request nor the scheduler's cached raw stub
  // is needed by retries. The pool drains these tasks during destruction.
  PdReleaseLedger::Entry entry{req_id,
                               reservation_id,
                               address,
                               request->state().pd_decode_incarnation,
                               unsafe,
                               request->state().is_pd_probe()
                                   ? request->service_request_id()
                                   : std::string{}};
  entry.decode_uid = request->state().decode_address;
  if (release_ledger_.begin(entry, probe_clock_ms())) {
    schedule_release(std::move(entry));
  } else {
    LOG(ERROR) << "event=pd_release_not_tracked reservation=" << reservation_id;
  }
}

void DisaggPDScheduler::schedule_release(PdReleaseLedger::Entry entry) {
  const auto queued = probe_clock_ms();
  reservation_release_threadpool_.schedule([this,
                                            entry = std::move(entry),
                                            queued]() mutable {
    const auto queue_ms = probe_clock_ms() - queued;
    const bool confirmed = send_reservation_release(entry);
    const auto now = probe_clock_ms();
    const auto drained = release_ledger_.complete(entry, confirmed, now);
    // The gauge reports stalls. Keep queue and drain timings on the
    // existing release path without exporting a distribution per phase.
    if (confirmed) {
      VLOG(1) << "event=pd_release_complete reservation=" << entry.reservation
              << " round=" << entry.round << " queue_ms=" << queue_ms
              << " drained=" << drained.has_value()
              << " drain_ms=" << drained.value_or(0);
    }
    if (entry.round >= PdReleaseLedger::kQuickRounds) {
      const auto stats = release_ledger_.stats(now);
      LOG(WARNING) << "event=pd_release_reconciliation reservation="
                   << entry.reservation << " peer=" << entry.address
                   << " round=" << entry.round << " confirmed=" << confirmed
                   << " ack_only=" << entry.ack_only << " queue_ms=" << queue_ms
                   << " pending=" << stats.pending
                   << " unresolved=" << stats.unresolved
                   << " oldest_ms=" << stats.oldest_ms
                   << " exhausted_total=" << stats.exhausted
                   << " rejected_total=" << stats.rejected;
    }
    if (!confirmed) {
      LOG(ERROR) << (entry.ack_only ? "event=pd_release_ack_pending"
                                    : "event=pd_release_unknown")
                 << " reservation=" << entry.reservation
                 << " peer=" << entry.address << " round=" << entry.round
                 << " queue_ms=" << queue_ms
                 << " pending=" << release_ledger_.pending();
    }
  });
}

bool DisaggPDScheduler::reject_queued_request(
    const std::shared_ptr<Request>& request) {
  // Only the normal Prefill dispatch queue holds a Decode reservation but
  // has not yet entered a forward. Do not release an already scheduled
  // chunk whose source KV may still be in use.
  if (options_.instance_role() == InstanceRole::DECODE ||
      request->cancelled() || request->has_terminal_outcome() ||
      request->state().decode_address.empty() ||
      request->state().pd_reservation_id.empty()) {
    return false;
  }
  const std::string& decode_name = request->state().decode_address;
  {
    std::lock_guard<std::mutex> lock(decode_availability_mutex_);
    const auto it = decode_link_epochs_.find(decode_name);
    if (!unlinked_instances_.contains(decode_name) &&
        (it == decode_link_epochs_.end() ||
         request->state().decode_link_epoch >= it->second)) {
      return false;
    }
  }
  LOG(WARNING) << "Decode instance unlinked before Prefill scheduling, "
               << "request_id=" << request->request_id()
               << ", decode_instance=" << decode_name;
  _fail_queued_prefill(request,
                       {StatusCode::UNAVAILABLE,
                        "Decode instance unlinked before Prefill KV transfer"});
  return true;
}

std::shared_ptr<Request> DisaggPDScheduler::take_waiting_request(
    const std::string& req_id) {
  auto it = received_request_map_.find(req_id);
  if (it == received_request_map_.end()) {
    return nullptr;
  }
  auto request = std::move(it->second);
  received_request_map_.erase(it);
  reservation_waiting_requests_.store(received_request_map_.size(),
                                      std::memory_order_relaxed);
  auto inst_it = request_to_instance_map_.find(req_id);
  if (inst_it != request_to_instance_map_.end()) {
    auto reverse_it = instance_to_received_requests_map_.find(inst_it->second);
    if (reverse_it != instance_to_received_requests_map_.end()) {
      reverse_it->second.erase(req_id);
      if (reverse_it->second.empty()) {
        instance_to_received_requests_map_.erase(reverse_it);
      }
    }
    request_to_instance_map_.erase(inst_it);
  }
  waiting_reservation_meta_.erase(req_id);
  return request;
}

void DisaggPDScheduler::prune_cancelled_reservations(absl::Time now) {
  if (now < next_cancellation_prune_) {
    return;
  }
  for (auto it = decode_cancellation_entries_.begin();
       it != decode_cancellation_entries_.end();) {
    if (it->second.request.expired()) {
      it = decode_cancellation_entries_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = cancelled_reservations_.begin();
       it != cancelled_reservations_.end();) {
    if (it->second.expires <= now && it->second.proof.prunable()) {
      it = cancelled_reservations_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = retired_prefill_incarnations_.begin();
       it != retired_prefill_incarnations_.end();) {
    if (it->second <= now) {
      it = retired_prefill_incarnations_.erase(it);
    } else {
      ++it;
    }
  }
  next_cancellation_prune_ = now + kCancellationPruneInterval;
}

bool DisaggPDScheduler::is_cancelled_reservation(const Request& request) {
  prune_cancelled_reservations(absl::Now());
  return is_cancelled_reservation_locked(request);
}

bool DisaggPDScheduler::is_cancelled_reservation_locked(
    const Request& request) const {
  return cancelled_reservations_.contains(
      reservation_key(request.request_id(), request.state().pd_reservation_id));
}

void DisaggPDScheduler::acknowledge_lease_proof(
    const std::string& request,
    const std::string& reservation) {
  std::lock_guard<std::mutex> lock(received_request_map_mutex_);
  const auto it =
      cancelled_reservations_.find(reservation_key(request, reservation));
  if (it != cancelled_reservations_.end() && it->second.proof.acknowledge()) {
    --unacknowledged_leases_;
  }
}

bool DisaggPDScheduler::is_retired_prefill_incarnation_locked(
    const std::string& instance_name,
    const std::string& incarnation_id,
    absl::Time now) const {
  if (instance_name.empty() || incarnation_id.empty()) {
    return false;
  }
  const auto it = retired_prefill_incarnations_.find(
      prefill_incarnation_key(instance_name, incarnation_id));
  return it != retired_prefill_incarnations_.end() && it->second > now;
}

bool DisaggPDScheduler::has_identified_waiting_reservations_locked(
    const std::string& instance_name) const {
  const auto inst_it = instance_to_received_requests_map_.find(instance_name);
  if (inst_it == instance_to_received_requests_map_.end()) {
    return false;
  }
  for (const std::string& req_id : inst_it->second) {
    const auto meta_it = waiting_reservation_meta_.find(req_id);
    if (meta_it != waiting_reservation_meta_.end() &&
        !meta_it->second.prefill_incarnation_id.empty()) {
      return true;
    }
  }
  return false;
}

bool DisaggPDScheduler::reclaim_waiting_reservation_locked(
    const std::string& req_id,
    absl::Time now,
    bool tombstone_reservation,
    bool unsafe,
    std::vector<std::shared_ptr<Request>>* to_reset,
    std::vector<std::shared_ptr<Request>>* to_release_admission) {
  std::shared_ptr<Request> request = take_waiting_request(req_id);
  decode_cancellation_entries_.erase(req_id);
  if (request == nullptr) {
    return false;
  }
  const bool leased =
      lease_waiting_reservation_if_unsafe_locked(req_id, request, now, unsafe);
  const auto& state = request->state();
  if (tombstone_reservation && !state.pd_reservation_id.empty()) {
    auto& receipt = cancelled_reservations_[reservation_key(
        req_id, state.pd_reservation_id)];
    receipt.expires = now + kCancellationTombstoneTtl;
    if (leased) {
      // A late UNSAFE release must see the lease. Only that RPC needs an ACK.
      receipt.proof.record_lease(state.pd_prefill_uid,
                                 state.pd_prefill_incarnation);
    }
  }
  if (to_release_admission != nullptr) {
    to_release_admission->emplace_back(request);
  }
  if (!leased && to_reset != nullptr) {
    to_reset->emplace_back(std::move(request));
  }
  return true;
}

void DisaggPDScheduler::finish_reclaimed_reservations(
    const std::vector<std::shared_ptr<Request>>& to_reset,
    const std::vector<std::shared_ptr<Request>>& to_release_admission) {
  for (const auto& request : to_reset) {
    if (request != nullptr) {
      request->reset();
      request->end_inflight();
    }
  }
  if (decode_admission_ != nullptr && !to_release_admission.empty()) {
    decode_admission_->release(to_release_admission);
  }
}

bool DisaggPDScheduler::observe_prefill_instance_up_internal(
    const std::string& instance_name,
    const std::string& incarnation_id,
    int64_t registration_revision,
    bool seed_only) {
  if (instance_name.empty() || incarnation_id.empty()) {
    return true;
  }

  std::vector<std::shared_ptr<Request>> to_reset;
  std::vector<std::shared_ptr<Request>> to_release_admission;
  size_t reclaimed = 0;
  std::string retired_incarnation;
  std::string active_after = incarnation_id;
  bool needs_lookup = false;
  bool accepted = false;
  PrefillRegistration observed_active;
  PrefillRegistrationResolver resolver;

  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    const absl::Time now = absl::Now();
    prune_cancelled_reservations(now);
    if (is_retired_prefill_incarnation_locked(
            instance_name, incarnation_id, now)) {
      return false;
    }
    auto active_it = active_prefill_incarnations_.find(instance_name);
    if (active_it == active_prefill_incarnations_.end()) {
      active_prefill_incarnations_.emplace(
          instance_name,
          PrefillRegistration{incarnation_id, registration_revision});
      if (!seed_only) {
        reclaimed = reclaim_prefill_reservations_locked(
            instance_name,
            /*matching_incarnation_id=*/std::nullopt,
            /*exclude_incarnation_id=*/incarnation_id,
            now,
            /*tombstone_reservations=*/true,
            /*reclaim_empty_incarnation=*/false,
            &to_reset,
            &to_release_admission);
      }
      accepted = true;
    } else if (active_it->second.incarnation_id == incarnation_id) {
      if (registration_revision > active_it->second.revision) {
        active_it->second.revision = registration_revision;
      }
      accepted = true;
    } else if (seed_only &&
               !(registration_revision > 0 && active_it->second.revision > 0 &&
                 registration_revision > active_it->second.revision)) {
      // An initial snapshot without a strictly higher etcd revision must never
      // supersede an incarnation already observed through live traffic.
      accepted = false;
    } else if (registration_revision > 0 && active_it->second.revision > 0) {
      if (registration_revision < active_it->second.revision) {
        // Provably stale registration from an older process.
        retired_prefill_incarnations_[prefill_incarnation_key(
            instance_name, incarnation_id)] = now + kCancellationTombstoneTtl;
        accepted = false;
      } else if (registration_revision > active_it->second.revision) {
        retired_incarnation = active_it->second.incarnation_id;
        retired_prefill_incarnations_[prefill_incarnation_key(
            instance_name, retired_incarnation)] =
            now + kCancellationTombstoneTtl;
        active_it->second =
            PrefillRegistration{incarnation_id, registration_revision};
        reclaimed = reclaim_prefill_reservations_locked(
            instance_name,
            /*matching_incarnation_id=*/std::nullopt,
            /*exclude_incarnation_id=*/incarnation_id,
            now,
            /*tombstone_reservations=*/true,
            /*reclaim_empty_incarnation=*/true,
            &to_reset,
            &to_release_admission);
        accepted = true;
      } else {
        needs_lookup = true;
        observed_active = active_it->second;
        resolver = prefill_registration_resolver_;
      }
    } else {
      // Random UUIDs without total etcd revision order cannot determine which
      // process is newer; verify authoritative ownership before superseding.
      needs_lookup = true;
      observed_active = active_it->second;
      resolver = prefill_registration_resolver_;
    }
  }

  if (needs_lookup) {
    if (!resolver) {
      LOG(WARNING) << "Rejecting unverified conflicting Prefill incarnation "
                      "without revision order, prefill="
                   << instance_name
                   << ", active_incarnation=" << observed_active.incarnation_id
                   << ", incoming_incarnation=" << incarnation_id;
      return false;
    }
    const PrefillLookupResult lookup = resolver(instance_name);
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    const absl::Time now = absl::Now();
    prune_cancelled_reservations(now);
    if (is_retired_prefill_incarnation_locked(
            instance_name, incarnation_id, now)) {
      return false;
    }
    auto active_it = active_prefill_incarnations_.find(instance_name);
    if (lookup.status == PrefillLookupStatus::kFound &&
        !lookup.registration.incarnation_id.empty()) {
      const PrefillRegistration& auth = lookup.registration;
      if (active_it != active_prefill_incarnations_.end() &&
          active_it->second.revision > 0 && auth.revision > 0 &&
          auth.revision < active_it->second.revision) {
        // A newer registration already won concurrently while lookup ran.
        accepted = active_it->second.incarnation_id == incarnation_id;
      } else {
        if (active_it == active_prefill_incarnations_.end()) {
          active_prefill_incarnations_.emplace(instance_name, auth);
          reclaimed = reclaim_prefill_reservations_locked(
              instance_name,
              /*matching_incarnation_id=*/std::nullopt,
              /*exclude_incarnation_id=*/auth.incarnation_id,
              now,
              /*tombstone_reservations=*/true,
              /*reclaim_empty_incarnation=*/false,
              &to_reset,
              &to_release_admission);
        } else if (active_it->second.incarnation_id != auth.incarnation_id) {
          retired_incarnation = active_it->second.incarnation_id;
          retired_prefill_incarnations_[prefill_incarnation_key(
              instance_name, retired_incarnation)] =
              now + kCancellationTombstoneTtl;
          active_it->second = auth;
          reclaimed = reclaim_prefill_reservations_locked(
              instance_name,
              /*matching_incarnation_id=*/std::nullopt,
              /*exclude_incarnation_id=*/auth.incarnation_id,
              now,
              /*tombstone_reservations=*/true,
              /*reclaim_empty_incarnation=*/true,
              &to_reset,
              &to_release_admission);
        } else if (auth.revision > active_it->second.revision) {
          active_it->second.revision = auth.revision;
        }
        active_after = auth.incarnation_id;
        if (incarnation_id == auth.incarnation_id) {
          accepted = true;
        } else {
          retired_prefill_incarnations_[prefill_incarnation_key(
              instance_name, incarnation_id)] = now + kCancellationTombstoneTtl;
          accepted = false;
        }
      }
    } else if (lookup.status == PrefillLookupStatus::kNotFound) {
      const bool active_unchanged =
          active_it == active_prefill_incarnations_.end() ||
          active_it->second == observed_active;
      if (active_it != active_prefill_incarnations_.end() &&
          active_it->second == observed_active) {
        retired_incarnation = active_it->second.incarnation_id;
        retired_prefill_incarnations_[prefill_incarnation_key(
            instance_name, retired_incarnation)] =
            now + kCancellationTombstoneTtl;
        active_prefill_incarnations_.erase(active_it);
        reclaimed = reclaim_prefill_reservations_locked(
            instance_name,
            /*matching_incarnation_id=*/std::nullopt,
            /*exclude_incarnation_id=*/std::nullopt,
            now,
            /*tombstone_reservations=*/true,
            /*reclaim_empty_incarnation=*/true,
            &to_reset,
            &to_release_admission);
      }
      if (active_unchanged) {
        retired_prefill_incarnations_[prefill_incarnation_key(
            instance_name, incarnation_id)] = now + kCancellationTombstoneTtl;
        accepted = false;
      } else {
        accepted = active_it->second.incarnation_id == incarnation_id;
      }
    } else {
      LOG(WARNING) << "Etcd lookup unavailable while verifying conflicting "
                      "Prefill incarnation; keeping active incarnation, "
                      "prefill="
                   << instance_name
                   << ", active_incarnation=" << observed_active.incarnation_id
                   << ", incoming_incarnation=" << incarnation_id;
      accepted = false;
    }
  }

  finish_reclaimed_reservations(to_reset, to_release_admission);
  if (reclaimed > 0) {
    LOG(WARNING) << "Reclaimed " << reclaimed
                 << " stale waiting Decode KV reservation(s) after Prefill "
                    "instance restarted, prefill="
                 << instance_name
                 << ", previous_incarnation=" << retired_incarnation
                 << ", new_incarnation=" << active_after;
  }
  return accepted;
}

size_t DisaggPDScheduler::reclaim_prefill_reservations_locked(
    const std::string& instance_name,
    const std::optional<std::string>& matching_incarnation_id,
    const std::optional<std::string>& exclude_incarnation_id,
    absl::Time now,
    bool tombstone_reservations,
    bool reclaim_empty_incarnation,
    std::vector<std::shared_ptr<Request>>* to_reset,
    std::vector<std::shared_ptr<Request>>* to_release_admission) {
  const auto inst_it = instance_to_received_requests_map_.find(instance_name);
  if (inst_it == instance_to_received_requests_map_.end()) {
    return 0;
  }
  std::vector<std::string> matching_req_ids;
  matching_req_ids.reserve(inst_it->second.size());
  for (const std::string& req_id : inst_it->second) {
    const auto meta_it = waiting_reservation_meta_.find(req_id);
    const std::string& req_inc = meta_it != waiting_reservation_meta_.end()
                                     ? meta_it->second.prefill_incarnation_id
                                     : std::string();
    if (req_inc.empty() && !reclaim_empty_incarnation) {
      continue;
    }
    if (exclude_incarnation_id.has_value() &&
        !exclude_incarnation_id->empty() &&
        req_inc == *exclude_incarnation_id) {
      continue;
    }
    if (matching_incarnation_id.has_value()) {
      if (matching_incarnation_id->empty()) {
        if (!req_inc.empty()) {
          continue;
        }
      } else if (!req_inc.empty() && req_inc != *matching_incarnation_id) {
        continue;
      }
    }
    matching_req_ids.push_back(req_id);
  }

  size_t reclaimed = 0;
  const bool unsafe = options_.kv_cache_transfer_mode() == "PUSH";
  for (const std::string& req_id : matching_req_ids) {
    if (reclaim_waiting_reservation_locked(req_id,
                                           now,
                                           tombstone_reservations,
                                           unsafe,
                                           to_reset,
                                           to_release_admission)) {
      ++reclaimed;
    }
  }
  return reclaimed;
}

bool DisaggPDScheduler::release_reservation(const std::string& req_id,
                                            const std::string& reservation_id,
                                            bool unsafe,
                                            bool* unsafe_leased,
                                            bool* retirement_confirmed,
                                            bool retain_proof) {
  if (retirement_confirmed) {
    *retirement_confirmed = false;
  }
  if (unsafe_leased != nullptr) {
    *unsafe_leased = false;
  }
  if (req_id.empty() || reservation_id.empty()) {
    return false;
  }
  std::shared_ptr<Request> request;
  bool leased = false;
  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    const absl::Time now = absl::Now();
    prune_cancelled_reservations(now);
    // Release may arrive before AddNewRequests registers the reservation.
    // Tombstone this attempt even if it is absent or a different attempt is
    // waiting; a late AddNewRequests must not resurrect a released allocation.
    auto& receipt =
        cancelled_reservations_[reservation_key(req_id, reservation_id)];
    receipt.expires = now + kCancellationTombstoneTtl;
    auto it = received_request_map_.find(req_id);
    if (it == received_request_map_.end() ||
        it->second->state().pd_reservation_id != reservation_id) {
      // Lost ACKs must return the original lease decision without touching
      // a replacement reservation or treating a running Decode as released.
      const auto owner = decode_cancellation_entries_.find(req_id);
      if (retain_proof && unsafe &&
          unacknowledged_leases_.load() + received_request_map_.size() <
              kMaxLeaseProofs &&
          receipt.proof.retain()) {
        ++unacknowledged_leases_;
      }
      if (retirement_confirmed) {
        *retirement_confirmed = receipt.proof.leased() ||
                                owner == decode_cancellation_entries_.end() ||
                                owner->second.request.expired();
      }
      if (unsafe_leased) {
        *unsafe_leased = receipt.proof.leased();
      }
      return false;
    }
    request = take_waiting_request(req_id);
    decode_cancellation_entries_.erase(req_id);
    leased = lease_waiting_reservation_if_unsafe_locked(
        req_id, request, now, unsafe);
    if (leased) {
      receipt.proof.record_lease(request->state().pd_prefill_uid,
                                 request->state().pd_prefill_incarnation);
      if (retain_proof && receipt.proof.retain()) {
        ++unacknowledged_leases_;
      }
    }
  }
  // Deallocation stays outside the lock, as in the clean path. Even when a
  // PUSH request is leased for physical-block safety, it will never enter
  // decode, so release its future decode growth reserve immediately.
  if (request != nullptr) {
    if (!leased) {
      request->reset();
      request->end_inflight();
    }
    if (decode_admission_ != nullptr) {
      decode_admission_->release(request.get());
    }
    if (!leased) {
      notify_reservation_released(*request);
    }
  }
  if (unsafe_leased != nullptr) {
    *unsafe_leased = leased;
  }
  return true;
}

// Only a matching, clean waiting reservation proves that Decode is done.
// Copy the callback and identity so the RPC never pins the request or its KV.
void DisaggPDScheduler::notify_reservation_released(const Request& request) {
  const auto& context = request.observation_context();
  if (request.state().is_pd_probe() || !request.state().output_func ||
      request.source_xservice_addr().empty() ||
      request.service_request_id().empty() || !context ||
      !context->correlation().has_attempt_seq() ||
      context->correlation().request_uid() != request.service_request_id()) {
    return;
  }
  RequestOutput receipt;
  receipt.request_id = request.request_id();
  receipt.service_request_id = request.service_request_id();
  receipt.target_xservice_addr = request.source_xservice_addr();
  receipt.decode_reservation_released = true;
  receipt.copy_attempt(context);
  reservation_release_threadpool_.schedule(
      [send = request.state().output_func, receipt = std::move(receipt)] {
        if (!send(receipt)) {
          LOG(WARNING) << "Decode reservation receipt not accepted, request_id="
                       << receipt.request_id;
        }
      });
}

bool DisaggPDScheduler::lease_waiting_reservation_if_unsafe_locked(
    const std::string& req_id,
    const std::shared_ptr<Request>& request,
    absl::Time now,
    bool unsafe) {
  if (request == nullptr || !unsafe) {
    return false;
  }
  // The sender could not prove it stopped writing these buffers. Park the
  // request (and with it every target block) until the lease expires instead
  // of returning the blocks to the pool for immediate reuse.
  const absl::Time lease_deadline =
      now +
      absl::Seconds(
          ::xllm::DisaggPDConfig::get_instance().kv_unsafe_lease_seconds());
  kv_unsafe_leases_.push_back({request, lease_deadline});
  kv_unsafe_lease_holders_.fetch_add(1, std::memory_order_relaxed);
  LOG(WARNING) << "Decode holds KV blocks of an unsafe PUSH transfer, "
               << "request_id=" << req_id
               << ", reservation_id=" << request->state().pd_reservation_id
               << ", release_at=" << lease_deadline;
  return true;
}

void DisaggPDScheduler::release_expired_waiting_reservations(absl::Time now) {
  // Proactive wall-clock TTL reclamation is only safe in PULL mode. In PUSH
  // mode, a live Prefill (queued, waiting on embeddings, or running chunked
  // prefill) has no pre-write reservation check and could still RDMA-write
  // into reused target blocks after TTL expiration.
  if (options_.kv_cache_transfer_mode() == "PUSH") {
    return;
  }
  const int32_t ttl_seconds =
      ::xllm::DisaggPDConfig::get_instance().pd_reservation_ttl_seconds();
  if (ttl_seconds <= 0 ||
      reservation_waiting_requests_.load(std::memory_order_relaxed) == 0) {
    return;
  }
  const absl::Duration ttl = absl::Seconds(ttl_seconds);
  const int64_t now_ns = absl::ToUnixNanos(now);
  if (now_ns <
      next_waiting_reservation_sweep_ns_.load(std::memory_order_relaxed)) {
    return;
  }
  const absl::Duration sweep_interval = std::min(ttl, absl::Seconds(1));
  next_waiting_reservation_sweep_ns_.store(
      absl::ToUnixNanos(now + sweep_interval), std::memory_order_relaxed);
  std::vector<std::shared_ptr<Request>> to_reset;
  std::vector<std::shared_ptr<Request>> to_release_admission;
  size_t expired_count = 0;
  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    prune_cancelled_reservations(now);
    std::vector<std::string> expired_ids;
    for (const auto& [req_id, meta] : waiting_reservation_meta_) {
      if (now - meta.reserved_at >= ttl) {
        expired_ids.push_back(req_id);
      }
    }
    for (const std::string& req_id : expired_ids) {
      if (reclaim_waiting_reservation_locked(req_id,
                                             now,
                                             /*tombstone_reservation=*/true,
                                             /*unsafe=*/false,
                                             &to_reset,
                                             &to_release_admission)) {
        ++expired_count;
      }
    }
  }
  finish_reclaimed_reservations(to_reset, to_release_admission);
  if (expired_count > 0) {
    LOG(WARNING) << "Expired " << expired_count
                 << " waiting Decode KV reservation(s) after ttl_seconds="
                 << ttl_seconds;
  }
}

void DisaggPDScheduler::release_expired_kv_unsafe_leases(absl::Time now) {
  if (kv_unsafe_lease_holders_.load(std::memory_order_relaxed) == 0) {
    return;
  }
  std::vector<std::shared_ptr<Request>> expired;
  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    for (auto it = kv_unsafe_leases_.begin(); it != kv_unsafe_leases_.end();) {
      if (it->deadline <= now) {
        expired.emplace_back(std::move(it->request));
        it = kv_unsafe_leases_.erase(it);
      } else {
        ++it;
      }
    }
  }
  if (expired.empty()) {
    return;
  }
  for (const auto& request : expired) {
    const auto request_id = request->request_id();
    const auto reservation = request->state().pd_reservation_id;
    const auto key = reservation_key(request_id, reservation);
    request->reset();
    request->end_inflight();
    LOG(INFO) << "event=pd_unsafe_lease_returned request_id="
              << encode_log_field(request_id)
              << " reservation=" << encode_log_field(reservation);
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    const auto it = cancelled_reservations_.find(key);
    if (it != cancelled_reservations_.end()) {
      it->second.proof.returned();
    }
  }
  kv_unsafe_lease_holders_.fetch_sub(expired.size(), std::memory_order_relaxed);
}

bool DisaggPDScheduler::add_request(std::shared_ptr<Request>& request) {
  if (!supports_router_prefill_cancel() ||
      !request->state().prefill_attempt_seq.has_value() ||
      !valid_prefill_cancel_identity(request->source_xservice_addr(),
                                     request->service_request_id())) {
    return ContinuousScheduler::add_request(request);
  }
  {
    const std::string key =
        prefill_cancel_key(request->source_xservice_addr(),
                           request->service_request_id(),
                           *request->state().prefill_attempt_seq);
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    const absl::Time now = absl::Now();
    prune_prefill_cancellations(now);
    auto& slot = prefill_cancellation_signals_[key];
    auto signal = slot.lock();
    if (!signal) {
      const auto tombstone = prefill_cancel_tombstones_.find(key);
      const bool cancelled = tombstone != prefill_cancel_tombstones_.end() &&
                             tombstone->second > now;
      signal = std::make_shared<std::atomic<bool>>(cancelled);
      slot = signal;
    }
    request->set_prefill_cancel_signal(std::move(signal));
  }
  return ContinuousScheduler::add_request(request);
}

void DisaggPDScheduler::prune_prefill_cancellations(absl::Time now) {
  if (now < next_prefill_cancellation_prune_) {
    return;
  }
  std::erase_if(prefill_cancellation_signals_,
                [](const auto& entry) { return entry.second.expired(); });
  std::erase_if(prefill_cancel_tombstones_,
                [now](const auto& entry) { return entry.second <= now; });
  next_prefill_cancellation_prune_ = now + kCancellationPruneInterval;
}

proto::CancelRequestResponse::Result DisaggPDScheduler::cancel_prefill_attempt(
    const proto::CancelRequestRequest& cancellation) {
  using Response = proto::CancelRequestResponse;
  if (!supports_router_prefill_cancel()) {
    return Response::NOT_SUPPORTED;
  }
  if (!valid_prefill_cancel_identity(cancellation.source_xservice_addr(),
                                     cancellation.service_req_id())) {
    return Response::INVALID_ARGUMENT;
  }
  const std::string key =
      prefill_cancel_key(cancellation.source_xservice_addr(),
                         cancellation.service_req_id(),
                         cancellation.prefill_attempt_seq());
  std::lock_guard<std::mutex> lock(received_request_map_mutex_);
  const absl::Time now = absl::Now();
  prune_prefill_cancellations(now);
  const auto live = prefill_cancellation_signals_.find(key);
  const auto signal = live == prefill_cancellation_signals_.end()
                          ? nullptr
                          : live->second.lock();
  if (signal && !signal->exchange(true, std::memory_order_acq_rel)) {
    prefill_dispatch_cancel_pending_.store(true, std::memory_order_release);
    prefill_cancel_pending_.store(true, std::memory_order_release);
  }
  // Keep a short receipt for cancel-before-create and duplicate dispatch. A
  // full receipt cache must never prevent cancelling a live request.
  const auto tombstone = prefill_cancel_tombstones_.find(key);
  if (tombstone != prefill_cancel_tombstones_.end()) {
    tombstone->second = now + kCancellationTombstoneTtl;
  } else if (prefill_cancel_tombstones_.size() < kMaxPrefillCancelTombstones) {
    prefill_cancel_tombstones_.emplace(key, now + kCancellationTombstoneTtl);
  } else if (!signal) {
    return Response::NOT_READY;
  }
  return Response::ACCEPTED;
}

proto::CancelRequestResponse::Result DisaggPDScheduler::cancel_request(
    const proto::CancelRequestRequest& cancellation) {
  using Response = proto::CancelRequestResponse;
  if (cancellation.has_prefill_attempt_seq()) {
    return cancel_prefill_attempt(cancellation);
  }
  if (cancellation.req_id().empty() || cancellation.service_req_id().empty() ||
      cancellation.source_xservice_addr().empty()) {
    return Response::INVALID_ARGUMENT;
  }
  if (options_.instance_role() != InstanceRole::DECODE) {
    return Response::NOT_SUPPORTED;
  }
  std::shared_ptr<Request> request;
  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    auto it = decode_cancellation_entries_.find(cancellation.req_id());
    if (it == decode_cancellation_entries_.end()) {
      return Response::NOT_FOUND;
    }
    request = it->second.request.lock();
    if (request == nullptr) {
      decode_cancellation_entries_.erase(it);
      return Response::NOT_FOUND;
    }
    if (request->service_request_id() != cancellation.service_req_id() ||
        request->source_xservice_addr() !=
            cancellation.source_xservice_addr()) {
      return Response::NOT_FOUND;
    }
    if (request->has_terminal_outcome()) {
      return Response::ALREADY_FINISHED;
    }
    if (!it->second.ready) {
      return Response::NOT_READY;
    }
    if (it->second.cancel_requested) {
      return Response::ACCEPTED;
    }
    // Claim the submission before unlocking so concurrent retries share it.
    it->second.cancel_requested = true;
  }
  // Scheduler-side apply_cancel_requests() skips requests finished meanwhile.
  cancel_request_queue_->submit(std::move(request));
  return Response::ACCEPTED;
}

bool DisaggPDScheduler::prepare_prefill_reservation(
    const std::string& prefill_instance_name,
    const std::string& prefill_incarnation_id,
    int64_t prefill_registration_revision) {
  if (link_shutdown_) {
    return false;
  }
  if (prefill_instance_name.empty() || prefill_incarnation_id.empty()) {
    return true;
  }
  return observe_prefill_instance_up_internal(prefill_instance_name,
                                              prefill_incarnation_id,
                                              prefill_registration_revision,
                                              /*seed_only=*/false);
}

// request is received from prefill
bool DisaggPDScheduler::decode_schedule(
    std::shared_ptr<Request>& request,
    const std::string& prefill_instance_name,
    const std::string& prefill_incarnation_id,
    int64_t prefill_registration_revision,
    bool* rejected_for_drain) {
  CHECK(request != nullptr);
  CHECK(!request->sequences().empty());
  if (rejected_for_drain) {
    *rejected_for_drain = false;
  }

  auto try_insert_locked = [&](absl::Time now) -> bool {
    // Classify under the insertion lock. A later shutdown must not turn a
    // duplicate or a cancelled reservation into a retryable rejection.
    if (link_shutdown_) {
      if (rejected_for_drain) {
        *rejected_for_drain = true;
      }
      return false;
    }
    if (draining_prefills_.contains(prefill_instance_name) ||
        unacknowledged_leases_.load() + received_request_map_.size() >=
            kMaxLeaseProofs ||
        is_cancelled_reservation_locked(*request)) {
      return false;
    }
    const auto cancellation_it =
        decode_cancellation_entries_.find(request->request_id());
    if (cancellation_it != decode_cancellation_entries_.end() &&
        !cancellation_it->second.request.expired()) {
      LOG(ERROR) << "Decode receive duplicate request_id from prefill: "
                 << request->request_id();
      return false;
    }
    if (request->state().is_pd_probe() &&
        !probe_tracker_.track(request->service_request_id(),
                              request,
                              probe_clock_ms(),
                              request->state().pd_probe_timeout_ms)) {
      return false;
    }
    request->begin_inflight();
    received_request_map_[request->request_id()] = request;
    decode_cancellation_entries_[request->request_id()] = {
        request,
        /*ready=*/false,
        /*cancel_requested=*/false,
        prefill_instance_name};
    instance_to_received_requests_map_[prefill_instance_name].insert(
        request->request_id());
    request_to_instance_map_[request->request_id()] = prefill_instance_name;
    waiting_reservation_meta_[request->request_id()] = {prefill_incarnation_id,
                                                        now};
    reservation_waiting_requests_.store(received_request_map_.size(),
                                        std::memory_order_relaxed);
    return true;
  };

  bool needs_observe = false;
  bool accepted = false;
  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    const absl::Time now = absl::Now();
    prune_cancelled_reservations(now);
    if (prefill_instance_name.empty() || prefill_incarnation_id.empty()) {
      accepted = try_insert_locked(now);
    } else if (is_retired_prefill_incarnation_locked(
                   prefill_instance_name, prefill_incarnation_id, now)) {
      LOG(WARNING) << "Rejecting Decode reservation from retired Prefill "
                      "incarnation, request_id="
                   << request->request_id()
                   << ", prefill=" << prefill_instance_name
                   << ", incarnation_id=" << prefill_incarnation_id;
      accepted = false;
    } else {
      auto active_it = active_prefill_incarnations_.find(prefill_instance_name);
      if (active_it != active_prefill_incarnations_.end() &&
          active_it->second.incarnation_id == prefill_incarnation_id) {
        if (prefill_registration_revision > active_it->second.revision) {
          active_it->second.revision = prefill_registration_revision;
        }
        accepted = try_insert_locked(now);
      } else {
        needs_observe = true;
      }
    }
  }

  if (needs_observe) {
    if (observe_prefill_instance_up_internal(prefill_instance_name,
                                             prefill_incarnation_id,
                                             prefill_registration_revision,
                                             /*seed_only=*/false)) {
      std::lock_guard<std::mutex> lock(received_request_map_mutex_);
      const absl::Time now = absl::Now();
      prune_cancelled_reservations(now);
      const auto active_it =
          active_prefill_incarnations_.find(prefill_instance_name);
      if (!is_retired_prefill_incarnation_locked(
              prefill_instance_name, prefill_incarnation_id, now) &&
          active_it != active_prefill_incarnations_.end() &&
          active_it->second.incarnation_id == prefill_incarnation_id) {
        accepted = try_insert_locked(now);
      }
    } else {
      LOG(WARNING) << "Rejecting Decode reservation from stale or unverified "
                      "Prefill incarnation, request_id="
                   << request->request_id()
                   << ", prefill=" << prefill_instance_name
                   << ", incarnation_id=" << prefill_incarnation_id
                   << ", revision=" << prefill_registration_revision;
    }
  }

  if (!accepted) {
    request->reset();
    if (decode_admission_ != nullptr) {
      decode_admission_->release(request.get());
    }
    return false;
  }

  return true;
}

bool DisaggPDScheduler::decode_recv_first_generation(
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
    torch::Tensor mtp_bootstrap_embedding,
    int32_t num_cached_tokens,
    const proto::RequestPhaseTiming* phase_timing,
    std::optional<int32_t> mrope_position_delta,
    std::optional<uint64_t> confirmed_upstream_output_tokens,
    const proto::EngineRequestTrace* prefill_engine_trace,
    const std::string& rpc_attempt_id,
    const proto::RequestObservationContext* rpc_observation,
    std::vector<int64_t> queried_token_ids,
    std::vector<float> queried_token_logprobs) {
  Timer receive_timer;
  const auto receive_started = RequestTiming::Clock::now();
  std::optional<int64_t> prepare_us;
  std::optional<int64_t> enqueue_us;
  const char* result = "failed";
  const char* reason = "missing_reservation";
  // Keep the owner alive until the receive outcome has been logged, even
  // when the scheduler consumes the request before this RPC returns.
  std::shared_ptr<Request> request;
  ScopeGuard receive_observation([&] {
    const int64_t elapsed_us =
        observe_pd_elapsed("decode_first_generation", receive_started);
    const bool process_log = VLOG_IS_ON(1);
    if (process_log || VerboseTraceLogger::get_instance().enabled()) {
      std::ostringstream line;
      line << "event=pd_handoff phase=decode_first_generation result=" << result
           << " reason=" << reason << " request_id=" << encode_log_field(req_id)
           << " rpc_attempt_id=" << encode_log_field(rpc_attempt_id)
           << " transfer_mode=" << encode_log_field(kv_cache_transfer_mode)
           << " elapsed_us=" << elapsed_us << " received_ns="
           << std::chrono::duration_cast<std::chrono::nanoseconds>(
                  receive_started.time_since_epoch())
                  .count();
      if (prepare_us) {
        line << " prepare_us=" << *prepare_us;
      }
      if (enqueue_us) {
        line << " enqueue_us=" << *enqueue_us;
      }
      if (request) {
        line << " reservation_id="
             << encode_log_field(request->state().pd_reservation_id);
      }
      const auto* context = rpc_observation;
      if (context == nullptr && request && request->observation_context()) {
        context = &*request->observation_context();
      }
      if (context) {
        line << " request_uid="
             << encode_log_field(context->correlation().request_uid());
        if (context->correlation().has_attempt_seq()) {
          line << " attempt_seq=" << context->correlation().attempt_seq();
        }
      }
      const std::string message = line.str();
      LOG_IF(INFO, process_log) << message;
      XLLM_VERBOSE_TRACE() << message;
    }
    record_pd_handoff_result("decode_first_generation", result, reason);
  });
  // Resolve the Decode reservation before preparing or queueing work.
  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    request = take_waiting_request(req_id);
  }
  if (!request) {
    LOG(ERROR) << "Failed to find request, request id: " << req_id;
    return false;
  }

  reason = "request_metadata";
  auto& sequences = request->sequences();
  kv_preparing_requests_.fetch_add(1, std::memory_order_relaxed);
  ScopeGuard prepare_guard([this] {
    kv_preparing_requests_.fetch_sub(1, std::memory_order_relaxed);
  });
  bool kv_restored = false;
  ScopeGuard release_unqueued_blocks([&] {
    if (kv_restored) {
      for (const auto& sequence : sequences) {
        if (sequence) {
          kv_cache_manager_->deallocate(sequence.get());
        }
      }
    } else {
      request->reset();
    }
    if (decode_admission_ != nullptr) {
      decode_admission_->release(request.get());
    }
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    decode_cancellation_entries_.erase(req_id);
  });
  if (sequences.empty() || sequences[0] == nullptr) {
    LOG(ERROR) << "Request has no valid sequences, request_id: " << req_id;
    return false;
  }
  Sequence* sequence = sequences.front().get();
  if (request->state().multimodal_metadata_only &&
      !mrope_position_delta.has_value()) {
    LOG(ERROR) << "Missing mRoPE position delta, request_id: " << req_id;
    return false;
  }
  const bool speculative = options_.num_speculative_tokens() > 0;
  if (speculative) {
    if (!sequence->has_block(BlockType::EMBEDDING)) {
      LOG(ERROR) << "Invalid MTP bootstrap slot, request_id: " << req_id;
      return false;
    }
    if (token_id < 0 ||
        token_id > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      LOG(ERROR) << "Invalid MTP bootstrap token, request_id: " << req_id
                 << ", token_id: " << token_id;
      return false;
    }
  }
  const bool needs_bootstrap_hidden =
      speculative &&
      SpeculativeConfig::is_eagle_family(options_.speculative_algorithm());
  if (needs_bootstrap_hidden && !mtp_bootstrap_embedding.defined()) {
    LOG(ERROR) << "Missing MTP bootstrap embedding, request_id: " << req_id;
    return false;
  }

  if (num_cached_tokens < 0 ||
      static_cast<size_t>(num_cached_tokens) > sequence->num_prompt_tokens()) {
    LOG(WARNING) << "Invalid num_cached_tokens from prefill, request_id: "
                 << req_id << ", num_cached_tokens: " << num_cached_tokens
                 << ", num_prompt_tokens: " << sequence->num_prompt_tokens()
                 << ". Falling back to 0.";
    num_cached_tokens = 0;
  }
  const size_t decode_cached_tokens = sequence->num_prefix_cache_tokens();

  const auto receive_token_time = RequestTiming::Clock::now();
  const auto receive_sequence_time = absl::Now();
  double pull_microseconds = 0;
  std::optional<RequestTiming::TimePoint> kv_ready_observed;
  std::optional<RequestTiming::TimePoint> pull_call_started;
  if (kv_cache_transfer_mode == "PUSH") {
    kv_ready_observed = receive_started;
  }
  if (kv_cache_transfer_mode == "PULL") {
    reason = "kv_pull";
    const auto pull_started = RequestTiming::Clock::now();
    ScopeGuard pull_observation(
        [pull_started] { observe_pd_elapsed("decode_kv_pull", pull_started); });
    for (KVTransferMapping& mapping : source_mappings) {
      const std::optional<BlockType> block_type =
          block_type_from_cache_group_id(mapping.group_id);
      if (!block_type.has_value()) {
        LOG(ERROR) << "Unknown source KV transfer group, request_id=" << req_id
                   << ", group_id=" << mapping.group_id;
        return false;
      }

      if (block_type.value() == BlockType::LINEAR ||
          block_type.value() == BlockType::EMBEDDING) {
        const int32_t local_id = sequence->last_block_id(block_type.value());
        if (local_id >= 0) {
          mapping.local_ids.emplace_back(static_cast<uint64_t>(local_id));
        }
      } else {
        const Slice<Block> blocks =
            sequence->kv_state().blocks(block_type.value());
        size_t local_begin = 0;
        if (block_type.value() == BlockType::KV &&
            mapping.remote_ids.size() == blocks.size()) {
          local_begin =
              sequence->kv_state().prefix_cached_blocks(BlockType::KV);
          CHECK_LE(local_begin, blocks.size());
          mapping.remote_ids.erase(mapping.remote_ids.begin(),
                                   mapping.remote_ids.begin() + local_begin);
        } else if (block_type.value() == BlockType::SWA &&
                   mapping.remote_ids.size() <= blocks.size()) {
          local_begin = blocks.size() - mapping.remote_ids.size();
          const size_t source_begin = local_begin;
          while (local_begin < blocks.size() &&
                 !blocks[local_begin].is_valid()) {
            ++local_begin;
          }
          mapping.remote_ids.erase(
              mapping.remote_ids.begin(),
              mapping.remote_ids.begin() + (local_begin - source_begin));
        }
        mapping.local_ids.reserve(blocks.size() - local_begin);
        for (size_t index = local_begin; index < blocks.size(); ++index) {
          const Block& block = blocks[index];
          if (block.is_valid()) {
            mapping.local_ids.emplace_back(static_cast<uint64_t>(block.id()));
          }
        }
      }
      if (mapping.local_ids.size() != mapping.remote_ids.size()) {
        LOG(ERROR) << "PULL KV mapping size mismatch, request_id=" << req_id
                   << ", group_id=" << mapping.group_id
                   << ", local=" << mapping.local_ids.size()
                   << ", remote=" << mapping.remote_ids.size();
        return false;
      }
    }

    Timer pull_timer;
    const int32_t dst_dp_rank = sequence->dp_rank();
    pull_call_started = RequestTiming::Clock::now();
    const bool pulled = engine_->pull_kv_blocks(src_dp_size,
                                                src_dp_rank,
                                                src_cluster_ids,
                                                src_addrs,
                                                dst_dp_rank,
                                                source_mappings,
                                                rpc_attempt_id);
    if (!pulled) {
      LOG(ERROR) << "Failed to pull KV blocks, request_id: " << req_id;
      return false;
    }
    kv_ready_observed = RequestTiming::Clock::now();
    pull_microseconds = pull_timer.elapsed_microseconds();
    VLOG(2) << "Decode KV restore request_id=" << req_id
            << ", pull_ms=" << pull_microseconds / 1000.0;
  }

  if (confirmed_upstream_output_tokens.has_value()) {
    request->confirm_upstream_output(*confirmed_upstream_output_tokens);
  }
  request->state().timing->restore_pd(request_timing_from_proto(phase_timing));
  if (mrope_position_delta.has_value()) {
    sequence->set_mrope_position_delta(*mrope_position_delta);
  }
  request->record_pd_prefix_cache_tokens(num_cached_tokens,
                                         decode_cached_tokens);
  if (needs_bootstrap_hidden) {
    sequence->update_mtp_bootstrap_embedding(mtp_bootstrap_embedding);
  }
  Token first_token(token_id);
  first_token.queried_token_ids = queried_token_ids;
  first_token.queried_token_logprobs = queried_token_logprobs;
  if (has_logprob) {
    first_token.logprob = logprob;
    if (!top_tokens.empty() && !top_logprobs.empty()) {
      first_token.top_tokens = top_tokens;
      first_token.top_logprobs = top_logprobs;
    }
  }
  if (request->state().stream) {
    sequence->enable_checking_prefill_token(prefill_text_withheld);
  }

  restore_disaggregated_latency(request.get(),
                                time_to_first_token_latency_seconds,
                                upstream_elapsed_seconds);
  sequence->tbt(receive_sequence_time);

  if (enable_schedule_overlap()) {
    Token fake_token(-1);
    sequence->append_token(fake_token);
    sequence->update_last_step_token(first_token);
  } else {
    sequence->append_token(first_token);
  }
  sequence->mark_imported_output_tokens();
  request->state().timing->record_pd_decode_start(
      sequence->num_committed_generated_tokens(), receive_token_time);

  const double prepare_microseconds =
      receive_timer.elapsed_microseconds() - pull_microseconds;
  prepare_us = static_cast<int64_t>(prepare_microseconds);
  observe_pd_handoff_latency("decode_first_generation_prepare", *prepare_us);
  // Remote KV transfer (PUSH or PULL) has completed; record the imported
  // prefix as confirmed HBM progress so Decode offload and subsequent
  // update_hbm_token_progress() use the same cursor as local compute.
  sequence->kv_state().set_kv_written_tokens_num(
      sequence->kv_state().kv_cache_tokens_num());
  kv_restored = true;
  reason = "decode_queue_full";
  // Merge the upstream visit before publishing the request to the scheduler.
  request->import_prefill_engine_trace(prefill_engine_trace);
  const auto enqueue_started = RequestTiming::Clock::now();
  request->state().decode_handoff.emplace(
      RequestState::DecodeHandoffObservation{receive_started,
                                             enqueue_started,
                                             rpc_attempt_id,
                                             kv_cache_transfer_mode,
                                             kv_ready_observed,
                                             pull_call_started});
  // Until ready is published, concurrent cancellation returns NOT_READY.
  request->state().timing->record_queued();
  const bool enqueued = request_queue_.write(request);
  enqueue_us = observe_pd_elapsed("decode_enqueue", enqueue_started);
  if (!enqueued) {
    LOG(ERROR) << "Failed to enqueue decode request, request_id: " << req_id;
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    auto cancellation_it = decode_cancellation_entries_.find(req_id);
    if (cancellation_it != decode_cancellation_entries_.end()) {
      cancellation_it->second.ready = true;
    }
  }
  release_unqueued_blocks.dismiss();
  result = "succeeded";
  reason = "none";
  return true;
}

void DisaggPDScheduler::restore_disaggregated_latency(
    Request* request,
    double time_to_first_token_latency_seconds,
    double upstream_elapsed_seconds) {
  CHECK(request != nullptr);
  CHECK(!request->sequences().empty());

  Sequence* sequence = request->sequences()[0].get();
  if (time_to_first_token_latency_seconds > 0 &&
      sequence->time_to_first_token_latency_seconds() <= 0) {
    sequence->set_time_to_first_token_latency_seconds(
        time_to_first_token_latency_seconds);
  }

  const double cumulative_upstream_latency_seconds =
      std::max(upstream_elapsed_seconds,
               sequence->time_to_first_token_latency_seconds());
  if (cumulative_upstream_latency_seconds > 0) {
    request->set_upstream_latency_seconds(cumulative_upstream_latency_seconds);
  }
}

DecodeAdmissionResult DisaggPDScheduler::try_admit(
    const std::shared_ptr<Request>& request) {
  CHECK(request != nullptr);
  CHECK(!request->sequences().empty());
  const Sequence& sequence = *request->sequences().front();
  // Reject an impossible bound before allocating. A fixed window still
  // uses only the minimum next step for an idle rank.
  const size_t reserve_blocks =
      decode_admission_->reserved_tokens_per_request() > 0
          ? decode_admission_->own_reserve_blocks(sequence, /*idle_rank=*/true)
          : 0;
  if (exceeds_capacity(sequence.num_tokens(), reserve_blocks)) {
    // The full prompt plus the minimum decode reserve exceeds one idle DP's
    // KV capacity. Waiting for other requests to finish cannot help.
    return DecodeAdmissionResult::REJECTED;
  }
  return decode_admission_->admit(request);
}

void DisaggPDScheduler::do_permanent_rejection(
    const std::shared_ptr<Request>& request,
    int32_t status_code) {
  CHECK(request != nullptr);
  if (status_code == kDecodeInvalidRequestStatusCode) {
    response_processor_->process_failed_request(
        request,
        {StatusCode::INVALID_ARGUMENT,
         "Request parameters are incompatible with the decode instance"});
  } else {
    response_processor_->process_failed_request(
        request,
        {StatusCode::RESOURCE_EXHAUSTED,
         "Request prompt exceeds decode KV cache capacity",
         FailureReason::PROMPT_TOO_LONG});
  }
  kv_cache_manager_->deallocate(request.get());
  std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
  req_to_channel_map_.erase(request->request_id());
}

void DisaggPDScheduler::reject_unreconcilable_kv_split(
    const std::shared_ptr<Request>& request,
    const std::string& instance_name,
    const std::string& reason,
    bool release_prefill_blocks) {
  LOG(ERROR) << "Rejecting " << (release_prefill_blocks ? "offline " : "")
             << "request " << request->request_id() << " for decode instance "
             << instance_name << ": " << reason;
  // The pair can never be expressed as a mapping, so requeueing against
  // the same pulled instance would spin forever; fail the request, and on
  // the offline path also release the prefill-side blocks it already
  // holds (the same cleanup do_permanent_rejection performs, with the
  // mismatch named in the status).
  response_processor_->process_failed_request(
      request,
      {StatusCode::INVALID_ARGUMENT,
       "decode instance " + instance_name + ": " + reason});
  if (release_prefill_blocks) {
    kv_cache_manager_->deallocate(request.get());
  }
  // The same channel-map cleanup do_permanent_rejection performs: the
  // request is terminal, so its stub mapping must not linger. The retry
  // paths re-dispatch a request WITHOUT erasing its earlier entry, so a
  // rejection after a retry would otherwise leave a dead mapping behind
  // (and the map only grows).
  {
    std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
    req_to_channel_map_.erase(request->request_id());
  }
}

std::optional<InstanceInfo> DisaggPDScheduler::admit_kv_split_request(
    const std::shared_ptr<Request>& request,
    const std::string& instance_name,
    bool release_prefill_blocks) {
  const std::optional<InstanceInfo> remote_record =
      locked_remote_instance_info(instance_name);
  if (!remote_record.has_value()) {
    LOG(ERROR) << "Rejecting request " << request->request_id()
               << ": no registered record for decode instance " << instance_name
               << " (unlinked or registration raced the dispatch)";
    response_processor_->process_failed_request(
        request,
        {StatusCode::INVALID_ARGUMENT,
         "decode instance " + instance_name +
             ": no registered instance record, KV split width cannot be "
             "validated"});
    return std::nullopt;
  }
  const KvSplitDispatchPlan kv_split_plan =
      resolve_kv_split_plan(instance_info_.kv_split_size,
                            instance_info_.cp_index_write_mode,
                            *remote_record,
                            /*response=*/nullptr);
  if (instance_info_.kv_split_size > 1 &&
      util::is_deepseek_v41_model_type(engine_->model_args().model_type()) &&
      remote_record->kv_split_size != 1) {
    reject_unreconcilable_kv_split(
        request,
        instance_name,
        "V4.1 sharded prefill requires Decode KV split 1",
        release_prefill_blocks);
    return std::nullopt;
  }
  if (kv_split_plan.plan == KvSplitWidthPlan::UNRECONCILABLE) {
    reject_unreconcilable_kv_split(
        request, instance_name, kv_split_plan.reason, release_prefill_blocks);
    return std::nullopt;
  }
  return remote_record;
}

std::optional<InstanceInfo> DisaggPDScheduler::locked_remote_instance_info(
    const std::string& instance_name) {
  std::lock_guard<std::mutex> lock(instance_channel_map_mutex_);
  const auto it = remote_instances_info_.find(instance_name);
  if (it == remote_instances_info_.end()) {
    return std::nullopt;
  }
  return it->second;
}

void DisaggPDScheduler::update_token_latency_metrics(
    std::vector<Sequence*>& sequences) {
  std::lock_guard<std::mutex> lock(latency_metrics_mutex_);

  const auto now = absl::Now();
  const bool speculative_metrics_enabled =
      options_.num_speculative_tokens() > 0;
  for (Sequence* sequence : sequences) {
    if (sequence->cancelled() || sequence->is_chunked_prefill_stage() ||
        sequence->last_token_handled()) {
      continue;
    }
    // Read the committed-token count before tbt(), which resets it.
    const size_t committed_tokens = sequence->generated_tokens_since_latency();
    if (committed_tokens == 0) {
      continue;
    }
    const int64_t tbt_microseconds = sequence->tbt_microseconds(now);
    const int64_t tbt_milliseconds =
        microseconds_to_milliseconds(tbt_microseconds);
    if (sequence->is_first_token()) {
      // Preserve the legacy Sequence TTFT and heartbeat/deadline value.
      sequence->set_time_to_first_token_latency_seconds(
          static_cast<double>(tbt_milliseconds) / 1000);
      HISTOGRAM_OBSERVE(time_to_first_token_latency_milliseconds,
                        tbt_milliseconds);
      recent_ttft_.emplace_back(tbt_milliseconds);
    } else {
      int64_t inter_token_latency_us = tbt_microseconds;
      recent_tbt_.emplace_back(tbt_milliseconds);
      if (speculative_metrics_enabled && committed_tokens > 0) {
        inter_token_latency_us =
            amortized_token_latency(tbt_microseconds, committed_tokens);
      }
      // The imported P token starts the D clock before enqueue. Only the
      // first local commit includes that wait. Keep its full interval even
      // when a speculative step commits several tokens at once.
      const size_t local = sequence->num_locally_committed_output_tokens();
      if (local > 0 && local < sequence->num_committed_generated_tokens()) {
        if (local <= committed_tokens) {
          HISTOGRAM_OBSERVE(pd_decode_first_interval_microseconds,
                            tbt_microseconds);
        } else {
          HISTOGRAM_OBSERVE(pd_decode_steady_token_microseconds,
                            inter_token_latency_us);
        }
      }
      HISTOGRAM_OBSERVE(inter_token_latency_microseconds,
                        inter_token_latency_us);
      HISTOGRAM_OBSERVE(inter_token_latency_milliseconds,
                        microseconds_to_milliseconds(inter_token_latency_us));
    }
  }
}

void DisaggPDScheduler::get_latency_metrics(std::vector<int64_t>& ttft,
                                            std::vector<int64_t>& tbt) {
  std::lock_guard<std::mutex> lock(latency_metrics_mutex_);
  ttft = std::move(recent_ttft_);
  tbt = std::move(recent_tbt_);
}

void DisaggPDScheduler::drain_admitted_requests() {
  // API ingress has joined. Decode has a separate reservation server, so
  // fence its inserts before observing the last Request-owned slot.
  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    link_shutdown_.store(true);
  }
  const auto* limiter = options_.rate_limiter();
  if (!limiter) {
    return;
  }
  const auto start = LinkClock::now();
  const auto deadline = start + std::chrono::seconds(5);
  // The raw limiter counter also encodes sleep, which owns no requests.
  const auto initial = limiter->admission_snapshot().active;
  auto remaining = initial;
  while (remaining > 0 && LinkClock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    remaining = limiter->admission_snapshot().active;
  }
  size_t observed = 0;
  if (remaining && options_.instance_role() == InstanceRole::DECODE) {
    // Local first-token observations do not imply client delivery. Copy
    // weak owners so the last Request cannot be destroyed under the map lock.
    std::vector<std::weak_ptr<Request>> owners;
    {
      std::lock_guard<std::mutex> lock(received_request_map_mutex_);
      for (const auto& [_, entry] : decode_cancellation_entries_) {
        owners.push_back(entry.request);
      }
    }
    for (const auto& owner : owners) {
      if (auto request = owner.lock()) {
        observed += request->state().timing->has_observed_token();
      }
    }
  }
  const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
      LinkClock::now() - start);
  LOG_IF(WARNING, remaining)
      << "PD request drain timed out, instance=" << instance_info_.name
      << " active=" << remaining << " decode_token_observed=" << observed;
  LOG(INFO) << "event=pd_request_drain instance=" << instance_info_.name
            << " initial=" << initial << " remaining=" << remaining
            << " elapsed_ms=" << elapsed.count()
            << " timed_out=" << (remaining > 0);
}

void DisaggPDScheduler::withdraw_and_drain_links() {
  const bool decode = options_.instance_role() == InstanceRole::DECODE;
  if (!decode && options_.instance_role() != InstanceRole::PREFILL) {
    return;
  }
  drain_admitted_requests();
  if (xservice_client_) {
    xservice_client_->withdraw_instance_registration();
  }
  if (!decode) {
    return;
  }
  // Keep the cleanup RPC alive without admitting new links. A timeout
  // hands off to the signed exit path and never acknowledges an unlink.
  const auto deadline = LinkClock::now() + std::chrono::seconds(15);
  while (LinkClock::now() < deadline) {
    {
      std::lock_guard<std::mutex> lock(decode_availability_mutex_);
      const auto drained = [](auto& entry) {
        auto& peer = entry.second;
        std::unique_lock<std::mutex> guard(peer.mutex, std::try_to_lock);
        if (!guard) {
          return false;
        }
        if (!peer.session) {
          return !peer.retire_pending;
        }
        // Unversioned peers have no Coordinator retirement protocol.
        return peer.graph == GraphVersion{} &&
               peer.session->graph == GraphVersion{};
      };
      if (link_flights_.empty() && pending_unlinks_.empty() &&
          std::all_of(peer_links_.begin(), peer_links_.end(), drained)) {
        return;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  LOG(WARNING) << "Timed out waiting for RetireLink, instance="
               << instance_info_.name;
}

void DisaggPDScheduler::link_instance_async(
    const proto::InstanceClusterInfo& request,
    std::function<void(bool)> complete) {
  constexpr size_t kMaxPeers = 64;
  constexpr size_t kMaxWaitersPerPeer = 64;
  constexpr auto kLinkStartBudget = std::chrono::seconds(4);
  const auto& name = request.instance_name();
  if (name.empty()) {
    complete(false);
    return;
  }
  const auto identity = request.SerializeAsString();
  std::call_once(link_workers_init_, [this] {
    link_workers_ = std::make_unique<MPMCThreadPool>(
        4, false, __func__, __LINE__, "DisaggPDScheduler.link");
  });
  std::unique_lock<std::mutex> lock(decode_availability_mutex_);
  const auto it = link_flights_.find(name);
  if (!link_shutdown_ && !pending_unlinks_.contains(name)) {
    if (it != link_flights_.end()) {
      auto& flight = it->second;
      if (flight.epoch == decode_link_epochs_[name] &&
          flight.identity == identity &&
          flight.waiters.size() < kMaxWaitersPerPeer) {
        flight.waiters.push_back(std::move(complete));
        return;
      }
    } else if (link_flights_.size() < kMaxPeers) {
      const auto epoch = decode_link_epochs_[name];
      const auto latest_start = LinkClock::now() + kLinkStartBudget;
      link_flights_.emplace(
          name,
          LinkFlight{identity, epoch, latest_start, {std::move(complete)}});
      link_workers_->schedule(
          [this, request, epoch] { run_link(request, epoch); });
      return;
    }
  }
  lock.unlock();
  LOG_EVERY_N(WARNING, 100) << "LinkInstance busy, peer=" << name;
  complete(false);
}

void DisaggPDScheduler::run_link(const proto::InstanceClusterInfo& request,
                                 uint64_t epoch) {
  const auto& name = request.instance_name();
  bool ok = false;
  try {
    ok = link_instance(request, epoch);
  } catch (const std::exception& error) {
    LOG(ERROR) << "LinkInstance failed, peer=" << name
               << ", error=" << error.what();
  }
  std::vector<std::function<void(bool)>> waiters;
  {
    std::lock_guard<std::mutex> lock(decode_availability_mutex_);
    auto& flight = link_flights_.at(name);
    ok = ok && decode_link_epochs_[name] == flight.epoch;
    waiters.swap(flight.waiters);
    link_flights_.erase(name);
  }
  for (auto& done : waiters) {
    done(ok);
  }
}

bool DisaggPDScheduler::link_instance(const proto::InstanceClusterInfo& request,
                                      std::optional<uint64_t> expected_epoch) {
  // The wire format has wider ports than the worker API.
  if (std::any_of(
          request.ports().begin(), request.ports().end(), [](uint32_t port) {
            return port > std::numeric_limits<uint16_t>::max();
          })) {
    LOG(WARNING) << "Invalid peer port, instance=" << request.instance_name();
    return false;
  }
  return link_peer(
      request.instance_name(),
      LinkIdentity{
          {request.cluster_ids().begin(), request.cluster_ids().end()},
          {request.addrs().begin(), request.addrs().end()},
          {request.ports().begin(), request.ports().end()},
          request.dp_size(),
          request.kv_split_size(),
          request.incarnation_id(),
          request.registration_revision(),
          {request.coordinator_epoch(), request.adjacency_generation()}},
      expected_epoch);
}

bool DisaggPDScheduler::link_instance(const std::string& instance_name,
                                      const std::vector<uint64_t>& cluster_ids,
                                      const std::vector<std::string>& addrs,
                                      const std::vector<uint16_t>& ports,
                                      const int32_t dp_size,
                                      const int32_t src_kv_split_size,
                                      const std::string& prefill_incarnation_id,
                                      int64_t prefill_registration_revision) {
  return link_peer(instance_name,
                   LinkIdentity{cluster_ids,
                                addrs,
                                ports,
                                dp_size,
                                src_kv_split_size,
                                prefill_incarnation_id,
                                prefill_registration_revision},
                   std::nullopt);
}

bool DisaggPDScheduler::link_peer(const std::string& instance_name,
                                  LinkIdentity identity,
                                  std::optional<uint64_t> expected_epoch) {
  // A legacy registration omits the split width (zero).
  if (identity.kv_split_size == 0) {
    identity.kv_split_size = 1;
  }
  if (instance_name.empty() ||
      !Engine::valid_link_topology(identity.cluster_ids,
                                   identity.addrs,
                                   identity.ports,
                                   identity.dp_size,
                                   identity.kv_split_size)) {
    LOG(WARNING) << "Invalid link topology, instance=" << instance_name
                 << " ranks=" << identity.cluster_ids.size()
                 << " addresses=" << identity.addrs.size()
                 << " ports=" << identity.ports.size()
                 << " dp_size=" << identity.dp_size
                 << " kv_split_size=" << identity.kv_split_size;
    return false;
  }
  PeerLink* peer;
  uint64_t observed_epoch;
  auto latest_start = LinkClock::time_point::max();
  {
    std::lock_guard<std::mutex> lock(decode_availability_mutex_);
    if (link_shutdown_) {
      return false;
    }
    peer = &peer_links_[instance_name];
    observed_epoch = decode_link_epochs_[instance_name];
    if (expected_epoch) {
      const auto it = link_flights_.find(instance_name);
      if (it == link_flights_.end() || *expected_epoch != observed_epoch) {
        return false;
      }
      latest_start = it->second.latest_start;
    }
  }
  const bool check_incarnation =
      !identity.incarnation.empty() &&
      (options_.instance_role() == InstanceRole::DECODE ||
       options_.instance_role() == InstanceRole::MIX);
  // Registration resolution can issue etcd RPCs. Keep it outside the peer lock
  // and revalidate the resulting identity before mutating connection state.
  if (LinkClock::now() >= latest_start ||
      (check_incarnation &&
       !prepare_prefill_reservation(
           instance_name, identity.incarnation, identity.revision))) {
    return false;
  }
  std::lock_guard<std::mutex> peer_lock(peer->mutex);
  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    if (identity.graph < peer->graph ||
        (identity.graph == peer->graph &&
         draining_prefills_.contains(instance_name))) {
      return false;
    }
  }
  if (LinkClock::now() >= latest_start ||
      (check_incarnation &&
       !prefill_still_active(
           instance_name, identity.incarnation, identity.revision))) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(decode_availability_mutex_);
    if (link_shutdown_ || pending_unlinks_.contains(instance_name) ||
        observed_epoch != decode_link_epochs_[instance_name]) {
      return false;
    }
    if (peer->session &&
        (peer->retire_pending || !peer->session->same_session(identity))) {
      unlinked_instances_.emplace(instance_name);
      // During replacement an unlink may target the incoming session.
      peer->admitted.reset();
      observed_epoch = ++decode_link_epochs_[instance_name];
      if (expected_epoch) {
        link_flights_.at(instance_name).epoch = observed_epoch;
      }
    }
  }
  // The start budget only fences new work. Once ranks have started, their
  // aggregate result owns the session even if a Router has stopped waiting.
  if (!negotiate_peer(
          instance_name, identity, *peer, check_incarnation, latest_start)) {
    return false;
  }
  {
    std::lock_guard<std::mutex> availability_lock(decode_availability_mutex_);
    // A queued unlink may have published down but not yet acquired the link
    // lock. Do not admit requests until that unlink finishes and a later link
    // succeeds.
    if (link_shutdown_) {
      return false;
    }
    if (decode_link_epochs_[instance_name] == observed_epoch &&
        !pending_unlinks_.contains(instance_name)) {
      peer->admitted = peer->session;
      unlinked_instances_.erase(instance_name);
    }
  }
  if (identity.graph > peer->graph) {
    peer->graph = identity.graph;
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    draining_prefills_.erase(instance_name);
  }
  return true;
}

bool DisaggPDScheduler::retire_link(const proto::InstanceClusterInfo& request,
                                    std::string* reason) {
  if (reason) {
    reason->clear();
  }
  const auto reject = [reason](const char* detail) {
    if (reason) {
      *reason = detail;
    }
    return false;
  };
  const auto& name = request.instance_name();
  const GraphVersion graph{request.coordinator_epoch(),
                           request.adjacency_generation()};
  if (options_.instance_role() != InstanceRole::DECODE || name.empty() ||
      graph.first == 0 || graph.second == 0) {
    return reject("invalid-retirement");
  }
  PeerLink* peer;
  {
    std::lock_guard<std::mutex> lock(decode_availability_mutex_);
    peer = &peer_links_[name];
  }
  std::unique_lock<std::mutex> peer_lock(peer->mutex, std::try_to_lock);
  if (!peer_lock) {
    return reject("peer-busy");
  }
  if (graph < peer->graph) {
    return reject("stale-graph");
  }
  if (peer->session && !request.incarnation_id().empty() &&
      peer->session->incarnation != request.incarnation_id()) {
    return reject("prefill-incarnation-mismatch");
  }
  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    if (graph == peer->graph && !draining_prefills_.contains(name)) {
      return reject("active-graph");
    }
    // Stop new reservations before checking owners, including FirstGeneration
    // restore and unsafe PUSH leases that outlive the waiting map.
    peer->graph = graph;
    draining_prefills_.insert(name);
    for (const auto& [_, entry] : decode_cancellation_entries_) {
      if (entry.prefill == name && !entry.request.expired()) {
        return reject("requests-in-flight");
      }
    }
    for (const auto& lease : kv_unsafe_leases_) {
      const auto& owner = lease.request->state().pd_prefill_uid;
      if (owner.empty() || owner == name) {
        return reject("unsafe-kv-lease");
      }
    }
  }
  {
    std::lock_guard<std::mutex> lock(decode_availability_mutex_);
    peer->admitted.reset();
    unlinked_instances_.insert(name);
  }
  return close_peer(name, *peer) || reject("physical-unlink-failed");
}

// Caller holds only the per-peer transport lock across the rank RPCs.
bool DisaggPDScheduler::close_peer(const std::string& name, PeerLink& peer) {
  if (!peer.session) {
    return true;
  }
  peer.retire_pending = true;
  const auto& old = *peer.session;
  try {
    if (!engine_->unlink_cluster(old.cluster_ids,
                                 old.addrs,
                                 old.ports,
                                 old.dp_size,
                                 old.kv_split_size)) {
      LOG(WARNING) << "Cannot close existing link, peer=" << name;
      return false;
    }
  } catch (const std::exception& error) {
    LOG(ERROR) << "Close link failed, peer=" << name
               << ", error=" << error.what();
    return false;
  }
  peer.session.reset();
  peer.retire_pending = false;
  return true;
}

bool DisaggPDScheduler::negotiate_peer(const std::string& name,
                                       const LinkIdentity& identity,
                                       PeerLink& peer,
                                       bool check_incarnation,
                                       LinkClock::time_point latest_start) {
  if (peer.session && !peer.retire_pending &&
      peer.session->same_session(identity)) {
    // A second negotiation could roll back a session already in use.
    return true;
  }
  if (!close_peer(name, peer)) {
    return false;
  }
  if (LinkClock::now() >= latest_start ||
      (check_incarnation &&
       !prefill_still_active(name, identity.incarnation, identity.revision))) {
    return false;
  }
  // A rank may have installed a session even when another rank fails or
  // its response is lost. Keep the topology until all ranks confirm unlink.
  peer.session = std::make_shared<const LinkIdentity>(identity);
  peer.retire_pending = true;
  if (!engine_->link_cluster(identity.cluster_ids,
                             identity.addrs,
                             identity.ports,
                             identity.dp_size,
                             identity.kv_split_size)) {
    LOG(ERROR) << "Link instance failed, instance_name: " << name;
    close_peer(name, peer);
    return false;
  }
  peer.retire_pending = false;
  LOG(INFO) << "Successfully linked instance, instance_name: " << name
            << ", prefill_kv_split_size: " << identity.kv_split_size;
  return !check_incarnation ||
         prefill_still_active(name, identity.incarnation, identity.revision);
}

bool DisaggPDScheduler::prefill_still_active(const std::string& name,
                                             const std::string& incarnation,
                                             int64_t revision) {
  std::lock_guard<std::mutex> lock(received_request_map_mutex_);
  const auto it = active_prefill_incarnations_.find(name);
  return it != active_prefill_incarnations_.end() &&
         it->second.incarnation_id == incarnation &&
         (revision <= 0 || it->second.revision <= revision);
}

bool DisaggPDScheduler::is_stale_prefill_unlink_locked(
    const std::string& name,
    const std::string& incarnation,
    int64_t revision) const {
  const auto active = active_prefill_incarnations_.find(name);
  if (active == active_prefill_incarnations_.end()) {
    return false;
  }
  return (active->second.revision > 0 &&
          (incarnation.empty() || revision <= 0)) ||
         (!incarnation.empty() &&
          active->second.incarnation_id != incarnation) ||
         (revision > 0 && active->second.revision > revision);
}

bool DisaggPDScheduler::unlink_instance(
    const std::string& instance_name,
    const std::vector<uint64_t>& cluster_ids,
    const std::vector<std::string>& addrs,
    const std::vector<uint16_t>& ports,
    const int32_t dp_size,
    const int32_t src_kv_split_size,
    const std::string& prefill_incarnation_id,
    int64_t prefill_registration_revision) {
  // Match the legacy width used by link_peer.
  const int32_t topology_kv_split_size =
      src_kv_split_size > 0 ? src_kv_split_size : 1;
  const LinkIdentity identity{cluster_ids,
                              addrs,
                              ports,
                              dp_size,
                              topology_kv_split_size,
                              prefill_incarnation_id,
                              prefill_registration_revision};
  PeerLink* peer;
  uint64_t unlink_epoch;
  bool was_available;
  const bool check_prefill = options_.instance_role() == InstanceRole::DECODE ||
                             options_.instance_role() == InstanceRole::MIX;
  // Fence the exact generation before publishing down or waiting for workers.
  {
    std::scoped_lock lock(received_request_map_mutex_,
                          decode_availability_mutex_);
    if (check_prefill &&
        is_stale_prefill_unlink_locked(instance_name,
                                       prefill_incarnation_id,
                                       prefill_registration_revision)) {
      return true;
    }
    peer = &peer_links_[instance_name];
    // A late unlink must not invalidate requests queued for a replacement.
    // Keep the registration check below for Decode/Mix, where an active
    // Prefill registration may need retiring even before transport switches.
    if (!check_prefill && peer->admitted &&
        !peer->admitted->same_session(identity)) {
      return true;
    }
    peer->admitted.reset();
    unlink_epoch = ++decode_link_epochs_[instance_name];
    was_available = unlinked_instances_.emplace(instance_name).second;
    ++pending_unlinks_[instance_name];
  }
  std::unique_lock<std::mutex> peer_lock(peer->mutex);
  bool stale = false;
  bool matches_active_prefill = false;
  if (check_prefill) {
    // A replacement may have registered while the unlink waited for its peer.
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    stale = is_stale_prefill_unlink_locked(
        instance_name, prefill_incarnation_id, prefill_registration_revision);
    const auto active = active_prefill_incarnations_.find(instance_name);
    matches_active_prefill =
        active != active_prefill_incarnations_.end() &&
        active->second.incarnation_id == prefill_incarnation_id;
  }
  const bool topology_matches =
      !peer->session || peer->session->same_session(identity);
  // AddNewRequests can register a new incarnation and reserve KV before
  // LinkInstance replaces the old physical session. Retire that registration
  // without closing the old session or discarding its cleanup state.
  const bool retiring_prefill =
      !stale && check_prefill && !prefill_incarnation_id.empty() &&
      (topology_matches ||
       (matches_active_prefill && peer->session &&
        peer->session->incarnation != prefill_incarnation_id));
  if (retiring_prefill) {
    on_prefill_instance_down(
        instance_name, prefill_incarnation_id, prefill_registration_revision);
  }

  bool unlinked = true;
  if (!stale && topology_matches) {
    peer->retire_pending = true;
    try {
      unlinked = engine_->unlink_cluster(
          cluster_ids, addrs, ports, dp_size, topology_kv_split_size);
    } catch (const std::exception& error) {
      LOG(ERROR) << "Unlink worker call failed, peer=" << instance_name
                 << ", error=" << error.what();
      unlinked = false;
    }
    if (unlinked) {
      peer->session.reset();
      peer->retire_pending = false;
    }
  }
  {
    std::lock_guard<std::mutex> availability_lock(decode_availability_mutex_);
    auto it = pending_unlinks_.find(instance_name);
    CHECK(it != pending_unlinks_.end());
    if (--it->second == 0) {
      pending_unlinks_.erase(it);
      // A mismatched topology cannot leave a healthy, unchanged link down.
      if (!stale && !topology_matches && !retiring_prefill && was_available &&
          !peer->retire_pending &&
          decode_link_epochs_[instance_name] == unlink_epoch) {
        unlinked_instances_.erase(instance_name);
      }
    }
  }
  peer_lock.unlock();
  if (!stale && topology_matches && check_prefill &&
      prefill_incarnation_id.empty()) {
    on_prefill_instance_down(
        instance_name, prefill_incarnation_id, prefill_registration_revision);
  }
  if (!unlinked) {
    LOG(ERROR) << "Unlink instance failed, instance_name: " << instance_name;
    return false;
  }
  if (!stale && topology_matches) {
    LOG(INFO) << "Successfully unlinked instance, instance_name: "
              << instance_name;
  }
  return true;
}

void DisaggPDScheduler::on_prefill_instance_up(
    const std::string& instance_name,
    const std::string& incarnation_id,
    int64_t registration_revision,
    bool seed_only) {
  observe_prefill_instance_up_internal(
      instance_name, incarnation_id, registration_revision, seed_only);
}

void DisaggPDScheduler::on_prefill_instance_down(
    const std::string& instance_name,
    const std::string& incarnation_id,
    int64_t revision) {
  if (instance_name.empty()) {
    return;
  }
  std::vector<std::shared_ptr<Request>> to_reset;
  std::vector<std::shared_ptr<Request>> to_release_admission;
  size_t reclaimed = 0;
  bool needs_lookup = false;
  std::optional<PrefillRegistration> observed_active;
  PrefillRegistrationResolver resolver;

  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    const absl::Time now = absl::Now();
    prune_cancelled_reservations(now);
    auto active_it = active_prefill_incarnations_.find(instance_name);
    if (!incarnation_id.empty()) {
      const bool matches_active =
          active_it != active_prefill_incarnations_.end() &&
          active_it->second.incarnation_id == incarnation_id;
      if (matches_active && revision > 0 &&
          active_it->second.revision > revision) {
        return;
      }
      retired_prefill_incarnations_[prefill_incarnation_key(
          instance_name, incarnation_id)] = now + kCancellationTombstoneTtl;
      const bool reclaim_legacy =
          matches_active || active_it == active_prefill_incarnations_.end();
      if (matches_active) {
        active_prefill_incarnations_.erase(active_it);
      }
      reclaimed = reclaim_prefill_reservations_locked(
          instance_name,
          /*matching_incarnation_id=*/incarnation_id,
          /*exclude_incarnation_id=*/std::nullopt,
          now,
          /*tombstone_reservations=*/true,
          /*reclaim_empty_incarnation=*/reclaim_legacy,
          &to_reset,
          &to_release_admission);
    } else if (active_it != active_prefill_incarnations_.end() &&
               revision > 0 && active_it->second.revision > 0 &&
               revision < active_it->second.revision) {
      // Unidentified DELETE predates the active registration; ignore it.
      return;
    } else if ((active_it != active_prefill_incarnations_.end() &&
                !active_it->second.incarnation_id.empty()) ||
               has_identified_waiting_reservations_locked(instance_name)) {
      if (prefill_registration_resolver_) {
        needs_lookup = true;
        if (active_it != active_prefill_incarnations_.end()) {
          observed_active = active_it->second;
        }
        resolver = prefill_registration_resolver_;
      } else if (active_it != active_prefill_incarnations_.end() &&
                 revision > 0 && active_it->second.revision > 0 &&
                 revision > active_it->second.revision) {
        // Etcd DELETE revision is strictly newer than the active registration.
        retired_prefill_incarnations_[prefill_incarnation_key(
            instance_name, active_it->second.incarnation_id)] =
            now + kCancellationTombstoneTtl;
        active_prefill_incarnations_.erase(active_it);
        reclaimed = reclaim_prefill_reservations_locked(
            instance_name,
            /*matching_incarnation_id=*/std::nullopt,
            /*exclude_incarnation_id=*/std::nullopt,
            now,
            /*tombstone_reservations=*/true,
            /*reclaim_empty_incarnation=*/true,
            &to_reset,
            &to_release_admission);
      } else {
        // Cannot verify that an active identified incarnation is down; reclaim
        // only legacy empty-incarnation reservations so a restarted peer's
        // live reservations remain intact.
        reclaimed = reclaim_prefill_reservations_locked(
            instance_name,
            /*matching_incarnation_id=*/std::string(),
            /*exclude_incarnation_id=*/std::nullopt,
            now,
            /*tombstone_reservations=*/true,
            /*reclaim_empty_incarnation=*/true,
            &to_reset,
            &to_release_admission);
      }
    } else {
      // Pure legacy peer (no identified active incarnation or reservations).
      reclaimed = reclaim_prefill_reservations_locked(
          instance_name,
          /*matching_incarnation_id=*/std::nullopt,
          /*exclude_incarnation_id=*/std::nullopt,
          now,
          /*tombstone_reservations=*/true,
          /*reclaim_empty_incarnation=*/true,
          &to_reset,
          &to_release_admission);
    }
  }

  if (needs_lookup) {
    const PrefillLookupResult lookup = resolver(instance_name);
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    const absl::Time now = absl::Now();
    prune_cancelled_reservations(now);
    auto active_it = active_prefill_incarnations_.find(instance_name);
    if (lookup.status == PrefillLookupStatus::kFound &&
        !lookup.registration.incarnation_id.empty()) {
      const PrefillRegistration& auth = lookup.registration;
      if (active_it != active_prefill_incarnations_.end() &&
          active_it->second.revision > 0 && auth.revision > 0 &&
          auth.revision < active_it->second.revision) {
        // Active already moved to a newer registration while lookup ran.
      } else {
        if (active_it == active_prefill_incarnations_.end()) {
          active_prefill_incarnations_.emplace(instance_name, auth);
        } else if (active_it->second.incarnation_id != auth.incarnation_id) {
          retired_prefill_incarnations_[prefill_incarnation_key(
              instance_name, active_it->second.incarnation_id)] =
              now + kCancellationTombstoneTtl;
          active_it->second = auth;
        } else if (auth.revision > active_it->second.revision) {
          active_it->second.revision = auth.revision;
        }
        // Keep the authoritative owner's reservations intact; reclaim only
        // stale reservations from older/empty incarnations.
        reclaimed = reclaim_prefill_reservations_locked(
            instance_name,
            /*matching_incarnation_id=*/std::nullopt,
            /*exclude_incarnation_id=*/auth.incarnation_id,
            now,
            /*tombstone_reservations=*/true,
            /*reclaim_empty_incarnation=*/true,
            &to_reset,
            &to_release_admission);
      }
    } else if (lookup.status == PrefillLookupStatus::kNotFound) {
      const bool active_unchanged =
          (active_it == active_prefill_incarnations_.end()) ||
          (observed_active.has_value() &&
           active_it->second == *observed_active);
      if (active_unchanged) {
        if (active_it != active_prefill_incarnations_.end()) {
          retired_prefill_incarnations_[prefill_incarnation_key(
              instance_name, active_it->second.incarnation_id)] =
              now + kCancellationTombstoneTtl;
          active_prefill_incarnations_.erase(active_it);
        }
        reclaimed = reclaim_prefill_reservations_locked(
            instance_name,
            /*matching_incarnation_id=*/std::nullopt,
            /*exclude_incarnation_id=*/std::nullopt,
            now,
            /*tombstone_reservations=*/true,
            /*reclaim_empty_incarnation=*/true,
            &to_reset,
            &to_release_admission);
      }
    } else {
      // Etcd unavailable: do not evict live identified reservations.
      reclaimed = reclaim_prefill_reservations_locked(
          instance_name,
          /*matching_incarnation_id=*/std::string(),
          /*exclude_incarnation_id=*/std::nullopt,
          now,
          /*tombstone_reservations=*/true,
          /*reclaim_empty_incarnation=*/true,
          &to_reset,
          &to_release_admission);
    }
  }

  finish_reclaimed_reservations(to_reset, to_release_admission);
  if (reclaimed > 0) {
    LOG(WARNING) << "Reclaimed " << reclaimed
                 << " waiting Decode KV reservation(s) from down Prefill "
                    "instance="
                 << instance_name << ", incarnation_id=" << incarnation_id;
  }
}

void DisaggPDScheduler::reconcile_prefill_instances(
    const std::unordered_map<std::string, PrefillRegistration>& live_peers,
    int64_t snapshot_revision) {
  std::vector<std::shared_ptr<Request>> to_reset;
  std::vector<std::shared_ptr<Request>> to_release_admission;
  std::vector<std::pair<std::string, PrefillRegistration>> needs_verify;
  PrefillRegistrationResolver resolver;
  size_t total_reclaimed = 0;

  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    const absl::Time now = absl::Now();
    prune_cancelled_reservations(now);
    resolver = prefill_registration_resolver_;

    for (const auto& [peer_name, live_reg] : live_peers) {
      if (peer_name.empty() || live_reg.incarnation_id.empty()) {
        continue;
      }
      auto active_it = active_prefill_incarnations_.find(peer_name);
      if (active_it == active_prefill_incarnations_.end()) {
        active_prefill_incarnations_.emplace(peer_name, live_reg);
        total_reclaimed += reclaim_prefill_reservations_locked(
            peer_name,
            /*matching_incarnation_id=*/std::nullopt,
            /*exclude_incarnation_id=*/live_reg.incarnation_id,
            now,
            /*tombstone_reservations=*/true,
            /*reclaim_empty_incarnation=*/false,
            &to_reset,
            &to_release_admission);
      } else if (active_it->second.incarnation_id == live_reg.incarnation_id) {
        if (live_reg.revision > active_it->second.revision) {
          active_it->second.revision = live_reg.revision;
        }
      } else if (live_reg.revision > 0 &&
                 (active_it->second.revision == 0 ||
                  live_reg.revision > active_it->second.revision)) {
        retired_prefill_incarnations_[prefill_incarnation_key(
            peer_name, active_it->second.incarnation_id)] =
            now + kCancellationTombstoneTtl;
        active_it->second = live_reg;
        total_reclaimed += reclaim_prefill_reservations_locked(
            peer_name,
            /*matching_incarnation_id=*/std::nullopt,
            /*exclude_incarnation_id=*/live_reg.incarnation_id,
            now,
            /*tombstone_reservations=*/true,
            /*reclaim_empty_incarnation=*/true,
            &to_reset,
            &to_release_admission);
      }
    }

    std::unordered_set<std::string> candidate_missing;
    for (const auto& [peer_name, _] : active_prefill_incarnations_) {
      if (!live_peers.contains(peer_name)) {
        candidate_missing.insert(peer_name);
      }
    }
    for (const auto& [peer_name, _] : instance_to_received_requests_map_) {
      if (!live_peers.contains(peer_name)) {
        candidate_missing.insert(peer_name);
      }
    }

    for (const std::string& peer_name : candidate_missing) {
      auto active_it = active_prefill_incarnations_.find(peer_name);
      if (active_it != active_prefill_incarnations_.end()) {
        if (snapshot_revision > 0 && active_it->second.revision > 0 &&
            active_it->second.revision > snapshot_revision) {
          continue;
        }
        if (active_it->second.revision == 0 && resolver) {
          needs_verify.emplace_back(peer_name, active_it->second);
          continue;
        }
        retired_prefill_incarnations_[prefill_incarnation_key(
            peer_name, active_it->second.incarnation_id)] =
            now + kCancellationTombstoneTtl;
        active_prefill_incarnations_.erase(active_it);
      }
      total_reclaimed += reclaim_prefill_reservations_locked(
          peer_name,
          /*matching_incarnation_id=*/std::nullopt,
          /*exclude_incarnation_id=*/std::nullopt,
          now,
          /*tombstone_reservations=*/true,
          /*reclaim_empty_incarnation=*/true,
          &to_reset,
          &to_release_admission);
    }
  }

  finish_reclaimed_reservations(to_reset, to_release_admission);

  if (!needs_verify.empty() && resolver) {
    for (const auto& [peer_name, observed] : needs_verify) {
      const PrefillLookupResult lookup = resolver(peer_name);
      if (lookup.status != PrefillLookupStatus::kNotFound) {
        continue;
      }
      std::vector<std::shared_ptr<Request>> verified_reset;
      std::vector<std::shared_ptr<Request>> verified_release;
      {
        std::lock_guard<std::mutex> lock(received_request_map_mutex_);
        const absl::Time now = absl::Now();
        auto active_it = active_prefill_incarnations_.find(peer_name);
        if (active_it != active_prefill_incarnations_.end() &&
            active_it->second == observed) {
          retired_prefill_incarnations_[prefill_incarnation_key(
              peer_name, active_it->second.incarnation_id)] =
              now + kCancellationTombstoneTtl;
          active_prefill_incarnations_.erase(active_it);
          total_reclaimed += reclaim_prefill_reservations_locked(
              peer_name,
              /*matching_incarnation_id=*/std::nullopt,
              /*exclude_incarnation_id=*/std::nullopt,
              now,
              /*tombstone_reservations=*/true,
              /*reclaim_empty_incarnation=*/true,
              &verified_reset,
              &verified_release);
        }
      }
      finish_reclaimed_reservations(verified_reset, verified_release);
    }
  }

  if (total_reclaimed > 0) {
    LOG(WARNING) << "Reclaimed " << total_reclaimed
                 << " stale waiting Decode KV reservation(s) during etcd watch "
                    "resync at snapshot_revision="
                 << snapshot_revision;
  }
}

}  // namespace xllm
