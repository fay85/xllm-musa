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

#ifdef XLLM_ENABLE_ZMQ
#include "core/runtime/zmq_kv_publisher.h"
#endif

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <brpc/errno.pb.h>
#include <fcntl.h>
#include <glog/logging.h>
#include <google/protobuf/util/json_util.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <limits>
#include <optional>
#include <unordered_map>
#include <utility>

#include "common/bounded_retry.h"
#include "common/metrics.h"
#include "core/common/control_plane_status.h"
#include "core/common/etcd_schema.h"
#include "core/common/instance_name.h"
#include "core/common/kv_event_endpoint.h"
#include "core/common/public_error.h"
#include "core/framework/config/distributed_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/prefix_cache/prefix_cache_journal.h"
#include "core/framework/request/request_metrics.h"
#include "core/runtime/provider_contract.h"
#include "core/runtime/xservice_client.h"
#include "util/env_var.h"
#include "util/hash_util.h"
#include "util/net.h"
#include "util/uuid.h"

namespace xllm {
namespace {

inline constexpr uint32_t kKVEventContractVersion =
    proto::KV_CACHE_CONTRACT_BASE;
constexpr int32_t kGenerationsRpcTimeoutMs = 1000;
constexpr int32_t kHeartbeatRpcTimeoutMs = 1000;
constexpr int32_t kPeerLookupRpcTimeoutMs = 500;

// Record the exact owner before a registration can create physical links.
// This is an identity handoff, never evidence that workers or devices stopped.
void record_termination_owner(const InstanceInfo& info) {
  const auto path =
      util::get_optional_string_env("XLLM_TERMINATION_OWNER_FILE");
  if (!path || path->empty()) {
    return;
  }
  const nlohmann::json owner{{"engine_uid", info.name},
                             {"incarnation_id", info.incarnation_id},
                             {"pid", ::getpid()}};
  const std::string payload = owner.dump() + "\n";
  // A launch must never overwrite another generation's pending cleanup.
  const int fd =
      ::open(path->c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  PCHECK(fd >= 0) << "Cannot create per-launch Engine owner record";
  size_t written = 0;
  while (written < payload.size()) {
    const auto n =
        ::write(fd, payload.data() + written, payload.size() - written);
    if (n < 0 && errno == EINTR) {
      continue;
    }
    PCHECK(n > 0) << "Cannot write Engine owner record";
    written += static_cast<size_t>(n);
  }
  PCHECK(::fsync(fd) == 0) << "Cannot sync Engine owner record";
  PCHECK(::close(fd) == 0) << "Cannot close Engine owner record";
}

bool retryable_peer_lookup_failure(int32_t code) {
  switch (code) {
    case ECONNREFUSED:
    case ECONNRESET:
    case ENOTCONN:
    case EHOSTDOWN:
    case EHOSTUNREACH:
    case ETIMEDOUT:
    case brpc::ERPCTIMEDOUT:
    case brpc::EEOF:
    case brpc::ELOGOFF:
    case brpc::ECLOSE:
      return true;
    default:
      return false;
  }
}

void fill_kv_entry(const PrefixCacheEntry& entry, proto::KVBlockEntry* block) {
  block->set_block_hash(entry.hash.data, XXH3_128BITS_HASH_VALUE_LEN);
  block->set_cache_scope(entry.scope);
  if (entry.type == BlockType::SWA) {
    block->set_resource(proto::KVBlockEntry::SWA);
  } else if (entry.type == BlockType::LINEAR) {
    block->set_resource(proto::KVBlockEntry::LINEAR);
  } else {
    block->set_resource(proto::KVBlockEntry::KV);
  }
}

proto::KVEventKind prefix_cache_kind_to_proto(PrefixCacheEventKind kind) {
  switch (kind) {
    case PrefixCacheEventKind::STORED:
      return proto::KV_EVENT_KIND_STORED;
    case PrefixCacheEventKind::REMOVED:
      return proto::KV_EVENT_KIND_REMOVED;
    case PrefixCacheEventKind::CLEARED:
      return proto::KV_EVENT_KIND_CLEARED;
  }
  return proto::KV_EVENT_KIND_UNSPECIFIED;
}

proto::KVEventReason prefix_cache_reason_to_proto(PrefixCacheEventKind kind) {
  switch (kind) {
    case PrefixCacheEventKind::STORED:
      return proto::KV_EVENT_REASON_PREFIX_PUBLISHED;
    case PrefixCacheEventKind::REMOVED:
      return proto::KV_EVENT_REASON_CAPACITY_EVICTED;
    case PrefixCacheEventKind::CLEARED:
      return proto::KV_EVENT_REASON_CACHE_RESET;
  }
  return proto::KV_EVENT_REASON_UNSPECIFIED;
}

// Converts an Engine-local output to the Service wire representation used by
// live delivery and D's bounded seq=0 recovery payload. Timing publication is
// independent from speculative metrics and follows the Engine-owned switch.
bool request_output_to_proto(const RequestOutput& output,
                             proto::DisaggStreamGeneration* generation,
                             bool include_timing) {
  if (generation == nullptr ||
      (output.pd_probe && output.decode_reservation_released) ||
      output.outputs.size() >
          static_cast<size_t>(std::numeric_limits<int>::max())) {
    return false;
  }

  generation->Clear();
  generation->set_req_id(output.request_id);
  generation->set_service_req_id(output.service_request_id);
  if (output.pd_probe) {
    generation->set_kind(proto::DisaggStreamGeneration::PD_PROBE);
  } else if (output.decode_reservation_released) {
    generation->set_kind(
        proto::DisaggStreamGeneration::DECODE_RESERVATION_RELEASED);
  }
  if (output.status.has_value()) {
    proto::GenerationStatus* status = generation->mutable_gen_status();
    status->set_status_code(static_cast<int32_t>(output.status->code()));
    status->set_status_msg(output.status->message());
    if (output.status->reason() != FailureReason::UNSPECIFIED) {
      status->set_failure_reason(static_cast<int32_t>(output.status->reason()));
    }
    if (output.status->param().has_value()) {
      status->set_param(*output.status->param());
    }
    if (!output.status->ok()) {
      const PublicHttpError error = public_error_from_status(*output.status);
      proto::PublicError* public_error = status->mutable_error();
      public_error->set_http_status_code(error.status_code);
      public_error->set_type(error.type);
      public_error->set_code(error.code);
      public_error->set_message(error.message);
      public_error->set_retryable(error.retryable);
      if (error.param.has_value()) {
        public_error->set_param(*error.param);
      }
    }
  }
  generation->set_finished(output.finished);
  generation->set_finished_on_prefill_instance(
      output.finished_on_prefill_instance);
  generation->set_disable_response_parsers(output.disable_response_parsers);
  // LEGACY stays unset so the field remains absent on the wire for old
  // readers; only split generations carry an explicit contract.
  if (output.response_contract == ResponseContract::SPLIT_REASONING_BODY) {
    generation->set_response_contract(
        proto::RESPONSE_CONTRACT_SPLIT_REASONING_BODY);
  }
  if (output.observation_context.has_value()) {
    proto::GenerationObservation* gen_obs =
        generation->mutable_generation_observation();
    *gen_obs->mutable_correlation() = output.observation_context->correlation();
    if (output.observation_context->has_trace()) {
      *gen_obs->mutable_trace() = output.observation_context->trace();
    }
    if (output.engine_trace.has_value()) {
      *gen_obs->mutable_engine_trace() = *output.engine_trace;
    }
    // A terminal trace carries the scheduler's role, including when Prefill
    // produced the terminal output without handing off to Decode. Outputs
    // without a trace retain the existing generation producer convention.
    if (output.engine_trace) {
      const auto& trace = *output.engine_trace;
      const auto& visit = trace.has_decode() ? trace.decode()
                          : trace.has_mix()  ? trace.mix()
                                             : trace.prefill();
      gen_obs->set_producer_id(visit.producer_id());
    } else {
      gen_obs->set_producer_id(
          (output.finished_on_prefill_instance ? "prefill:" : "decode:") +
          InstanceName::name()->get_name_hash());
    }
  }
  if (output.publish_usage.has_value()) {
    generation->set_publish_usage(*output.publish_usage);
  }
  if (output.first_content_candidate_ms.has_value()) {
    generation->set_first_content_candidate_ms(
        *output.first_content_candidate_ms);
  }
  // Only the terminal output carries a complete timing sample. Phase outputs
  // leave this absent so Service cannot publish partial request metrics.
  if (output.speculative_metrics.has_value() ||
      (include_timing && output.timing.has_value())) {
    proto::PerRequestMetrics metrics;
    if (populate_request_metrics(&metrics,
                                 output,
                                 include_timing,
                                 output.first_content_token_time)) {
      // Reuse the direct-service conversion so both delivery paths publish
      // identical timing and first-content semantics.
      *generation->mutable_metrics() = std::move(metrics);
    }
  }
  if (output.usage.has_value()) {
    const Usage& usage = *output.usage;
    // P and D can cover the same prompt prefix. Validate each role against
    // the prompt independently and preserve an unobserved D as absent.
    const int32_t decode_cached = usage.num_decode_cached_tokens.value_or(0);
    if (usage.num_prompt_tokens < 0 || usage.num_generated_tokens < 0 ||
        usage.num_cached_tokens < 0 ||
        usage.num_cached_tokens > usage.num_prompt_tokens ||
        decode_cached < 0 || decode_cached > usage.num_prompt_tokens ||
        usage.num_total_tokens !=
            static_cast<int64_t>(usage.num_prompt_tokens) +
                usage.num_generated_tokens) {
      return false;
    }
    proto::OutputUsage* proto_usage = generation->mutable_usage();
    proto_usage->set_num_prompt_tokens(usage.num_prompt_tokens);
    proto_usage->set_num_generated_tokens(usage.num_generated_tokens);
    proto_usage->set_num_total_tokens(usage.num_total_tokens);
    proto_usage->set_num_cached_tokens(usage.num_cached_tokens);
    if (usage.num_decode_cached_tokens.has_value()) {
      proto_usage->set_num_decode_cached_tokens(
          *usage.num_decode_cached_tokens);
    }
  }

  generation->mutable_outputs()->Reserve(
      static_cast<int>(output.outputs.size()));
  for (const SequenceOutput& sequence_output : output.outputs) {
    if (sequence_output.index >
            static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        sequence_output.token_ids.size() >
            static_cast<size_t>(std::numeric_limits<int>::max())) {
      return false;
    }
    proto::SequenceOutput* proto_output = generation->add_outputs();
    proto_output->set_index(static_cast<int32_t>(sequence_output.index));
    proto_output->set_text(sequence_output.text);
    // Split generations carry the reasoning channel per sequence; legacy
    // outputs must never write the field.
    if (output.response_contract == ResponseContract::SPLIT_REASONING_BODY) {
      proto_output->set_reasoning_text(sequence_output.reasoning_text);
    }
    proto_output->set_finish_reason(sequence_output.finish_reason.value_or(""));
    proto_output->mutable_token_ids()->Reserve(
        static_cast<int>(sequence_output.token_ids.size()));
    for (int32_t token_id : sequence_output.token_ids) {
      proto_output->add_token_ids(token_id);
    }
    // Query results are independent of top-k. Preserve order and duplicates,
    // and reject unpaired IDs and probabilities.
    if (sequence_output.queried_token_ids.size() !=
        sequence_output.queried_token_logprobs.size()) {
      return false;
    }
    for (size_t i = 0; i < sequence_output.queried_token_ids.size(); ++i) {
      proto_output->add_queried_token_ids(sequence_output.queried_token_ids[i]);
      proto_output->add_queried_token_logprobs(
          sequence_output.queried_token_logprobs[i]);
    }
    if (!sequence_output.logprobs.has_value()) {
      continue;
    }
    if (sequence_output.logprobs->size() >
        static_cast<size_t>(std::numeric_limits<int>::max())) {
      return false;
    }
    proto_output->mutable_logprobs()->Reserve(
        static_cast<int>(sequence_output.logprobs->size()));
    for (const LogProb& logprob : *sequence_output.logprobs) {
      proto::LogProb* proto_logprob = proto_output->add_logprobs();
      proto::LogProbData* data = proto_logprob->mutable_log_prob_data();
      data->set_token(logprob.token);
      data->set_token_id(logprob.token_id);
      data->set_logprob(logprob.logprob);
      data->set_finished_token(logprob.finished_token);
      if (!logprob.top_logprobs.has_value()) {
        continue;
      }
      if (logprob.top_logprobs->size() >
          static_cast<size_t>(std::numeric_limits<int>::max())) {
        return false;
      }
      proto_logprob->mutable_top_logprobs()->Reserve(
          static_cast<int>(logprob.top_logprobs->size()));
      for (const LogProbData& top_logprob : *logprob.top_logprobs) {
        proto::LogProbData* proto_top = proto_logprob->add_top_logprobs();
        proto_top->set_token(top_logprob.token);
        proto_top->set_token_id(top_logprob.token_id);
        proto_top->set_logprob(top_logprob.logprob);
        proto_top->set_finished_token(top_logprob.finished_token);
      }
    }
  }
  return true;
}

bool same_kv_identity(const proto::KVStreamIdentity& left,
                      const proto::KVStreamIdentity& right) {
  return left.engine().provider_id() == right.engine().provider_id() &&
         left.engine().profile_digest() == right.engine().profile_digest() &&
         left.engine().engine_uid() == right.engine().engine_uid() &&
         left.model_revision() == right.model_revision() &&
         left.incarnation_id() == right.incarnation_id();
}

constexpr const char* kEtcdUsernameEnvVar = "ETCD_USERNAME";
constexpr const char* kEtcdPasswordEnvVar = "ETCD_PASSWORD";
static std::unordered_map<xllm_service::proto::InstanceType, std::string>
    ETCD_KEYS_PREFIX_MAP = {
        {xllm_service::proto::InstanceType::DEFAULT,
         etcd_schema::kDefaultInstancePrefix},
        {xllm_service::proto::InstanceType::PREFILL,
         etcd_schema::kPrefillInstancePrefix},
        {xllm_service::proto::InstanceType::DECODE,
         etcd_schema::kDecodeInstancePrefix},
        {xllm_service::proto::InstanceType::MIX,
         etcd_schema::kMixInstancePrefix},
        {xllm_service::proto::InstanceType::ENCODER,
         etcd_schema::kEncoderInstancePrefix},
};

struct ControlPlaneFailure {
  std::string reason;
  std::string detail;
};

ControlPlaneFailure control_plane_failure(
    bool issued,
    const brpc::Controller& controller,
    const xllm_service::proto::Status& response) {
  if (!issued) {
    return {.reason = "MASTER_STUB_UNAVAILABLE",
            .detail = "master RPC stub is unavailable"};
  }
  if (controller.Failed()) {
    return {.reason = "RPC_FAILED", .detail = controller.ErrorText()};
  }
  return {.reason = "REMOTE_REJECTED",
          .detail = response.status_msg().empty()
                        ? "remote Service returned ok=false"
                        : response.status_msg()};
}

void log_control_plane_failure(const char* lane,
                               const std::string& master_addr,
                               const ControlPlaneFailure& failure,
                               const FailureObservation& observation) {
  if (observation.action == FailureReportAction::kFirstFailure) {
    LOG(WARNING) << "engine_control_state_change lane=" << lane
                 << " lifecycle=DEGRADED master=" << master_addr
                 << " reason=" << failure.reason
                 << " retry_delay_ms=" << observation.retry_delay.count()
                 << " detail=" << failure.detail;
  } else if (observation.action == FailureReportAction::kPeriodicSummary) {
    LOG(WARNING) << "engine_control_suppressed_summary lane=" << lane
                 << " lifecycle=DEGRADED consecutive_failures="
                 << observation.consecutive_failures
                 << " suppressed_since_last_report="
                 << observation.suppressed_since_last_report
                 << " total_suppressed=" << observation.total_suppressed
                 << " duration_ms=" << observation.duration_ms
                 << " last_reason=" << observation.last_reason;
  }
}

void log_control_plane_recovery(const char* lane,
                                const std::string& master_addr,
                                const FailureRecovery& recovery) {
  LOG(INFO) << "engine_control_state_change lane=" << lane
            << " lifecycle=READY master=" << master_addr
            << " recovered_after_failures=" << recovery.consecutive_failures
            << " suppressed=" << recovery.total_suppressed
            << " duration_ms=" << recovery.duration_ms
            << " last_reason=" << recovery.last_reason;
}

bool check_instance_name(const std::string& name) {
  if (!xllm::net::is_valid_host_port(name)) {
    LOG(ERROR) << "Invalid instance endpoint; expected host:port or "
                  "[ipv6]:port.";
    return false;
  }

  return true;
}

void parse_prefill_registration_json(const std::string& json_text,
                                     std::string* instance_name,
                                     std::string* incarnation_id) {
  if (json_text.empty()) {
    return;
  }
  const nlohmann::json parsed =
      nlohmann::json::parse(json_text, nullptr, /*allow_exceptions=*/false);
  if (parsed.is_discarded() || !parsed.is_object()) {
    return;
  }
  if (instance_name != nullptr && instance_name->empty()) {
    const auto name_it = parsed.find("name");
    if (name_it != parsed.end() && name_it->is_string()) {
      *instance_name = name_it->get<std::string>();
    }
  }
  if (incarnation_id != nullptr && incarnation_id->empty()) {
    const auto inc_it = parsed.find("incarnation_id");
    if (inc_it != parsed.end() && inc_it->is_string()) {
      *incarnation_id = inc_it->get<std::string>();
    }
  }
}

bool add_provider_descriptor_to_registration(
    const proto::ProviderDescriptor& descriptor,
    nlohmann::json* registration,
    std::string* error) {
  std::string descriptor_text;
  google::protobuf::util::JsonPrintOptions options;
  options.preserve_proto_field_names = true;
  const google::protobuf::util::Status status =
      google::protobuf::util::MessageToJsonString(
          descriptor, &descriptor_text, options);
  if (!status.ok()) {
    if (error != nullptr) {
      *error =
          "Failed to encode Native Provider Descriptor: " + status.ToString();
    }
    return false;
  }
  nlohmann::json descriptor_json = nlohmann::json::parse(
      descriptor_text, nullptr, /*allow_exceptions=*/false);
  if (descriptor_json.is_discarded()) {
    if (error != nullptr) {
      *error = "Native Provider Descriptor JSON is invalid";
    }
    return false;
  }
  (*registration)["provider_id"] =
      static_cast<int32_t>(descriptor.identity().provider_id());
  (*registration)["provider_contract_version"] = descriptor.contract_version();
  (*registration)["provider_profile_digest"] = descriptor.profile_digest();
  (*registration)["backend_type"] = "xllm";
  (*registration)["provider_descriptor"] = std::move(descriptor_json);
  return true;
}

}  // namespace

bool XServiceClient::init(const std::string& etcd_addr,
                          const std::string& instance_name,
                          BlockManagerPool* block_manager_pool,
                          const std::string& etcd_namespace) {
  std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
  if (initialize_done_) {
    if (exited_.load()) {
      LOG(ERROR) << "XServiceClient is stopping; initialization rejected.";
      return false;
    }
    LOG(INFO) << "XServiceClient is already initialized, skipping.";
    return true;
  }

  if (etcd_addr.empty()) {
    LOG(ERROR) << "etcd_addr address is empty.";
    return false;
  }

  const DistributedConfig& distributed_config =
      DistributedConfig::get_instance();
  const bool pd_cache = block_manager_pool != nullptr &&
                        block_manager_pool->options().enable_disagg_pd();
  int32_t state_interval = distributed_config.engine_state_sample_interval_ms();
  if (state_interval == DistributedConfig::kAutoEngineState) {
    state_interval = pd_cache ? 10 : 0;
  }
  if (state_interval < 0 || state_interval > 1000 ||
      (state_interval > 0 && !pd_cache)) {
    LOG(ERROR) << "Engine state sampler requires a P/D concurrent cache and "
                  "an interval in [1,1000] ms (0 disables it), interval_ms="
               << state_interval;
    return false;
  }
  const auto kv_interval = distributed_config.kv_event_publish_interval_ms();
  if (kv_interval < 1 || kv_interval > 20) {
    LOG(ERROR) << "kv_event_publish_interval_ms must be in [1,20], value="
               << kv_interval;
    return false;
  }
  kv_event_publish_interval_ms_ = kv_interval;
  engine_state_sample_interval_ms_ = state_interval;
  if (!etcd_schema::valid_control_plane_shard_id(
          distributed_config.control_plane_shard_id())) {
    LOG(ERROR) << "Invalid control_plane_shard_id; expected 1-64 ASCII "
                  "letters, digits, '.', '_' or '-'";
    return false;
  }
  master_service_key_ = etcd_schema::master_service_key_for_shard(
      distributed_config.control_plane_shard_id());
  xservices_key_prefix_ = etcd_schema::router_member_prefix_for_shard(
      distributed_config.control_plane_shard_id());
  if (!valid_registration_lease_timing(
          distributed_config.etcd_ttl(),
          distributed_config.heart_beat_interval())) {
    LOG(ERROR) << "Invalid service-routing membership timing: etcd_ttl="
               << distributed_config.etcd_ttl() << "s, heart_beat_interval="
               << distributed_config.heart_beat_interval()
               << "s. etcd_ttl must be at least "
               << kMinRegistrationLeaseTtlSeconds
               << "s and the reconcile interval must be in (0, ttl/3].";
    return false;
  }

  instance_name_ = instance_name;
  {
    std::lock_guard<std::mutex> lock(registration_mutex_);
    if (incarnation_id_.empty()) {
      incarnation_id_ = ShortUUID().random();
    }
  }
  chan_options_.max_retry = 3;
  chan_options_.timeout_ms =
      ::xllm::ServiceConfig::get_instance().rpc_channel_timeout_ms();

  const std::string etcd_username =
      util::get_optional_string_env(kEtcdUsernameEnvVar).value_or("");
  const std::string etcd_password =
      util::get_optional_string_env(kEtcdPasswordEnvVar).value_or("");
  const bool has_etcd_auth_user = !etcd_username.empty();
  const bool has_etcd_auth_password = !etcd_password.empty();
  if (has_etcd_auth_user != has_etcd_auth_password) {
    LOG(ERROR) << "Both " << kEtcdUsernameEnvVar << " and "
               << kEtcdPasswordEnvVar << " must be set together.";
    return false;
  }
  exited_.store(false, std::memory_order_release);
  brpc_watch_.open();
  // Bind the optional KV listener before publishing the Engine address.
  if (!start_kv_transport(distributed_config.engine_state_zmq_port_offset(),
                          pd_cache)) {
    exited_.store(true);
    brpc_watch_.stop();
    return false;
  }
  {
    std::lock_guard<std::mutex> etcd_lock(etcd_client_mutex_);
    if (has_etcd_auth_user) {
      etcd_client_ = std::make_shared<EtcdClient>(
          etcd_addr, etcd_username, etcd_password, etcd_namespace);
    } else {
      etcd_client_ = std::make_shared<EtcdClient>(etcd_addr, etcd_namespace);
    }
  }

  registration_wakeup_ = std::make_shared<RegistrationWakeup>();
  etcd_client_->set_registration_wakeup([wake = registration_wakeup_] {
    std::lock_guard<std::mutex> lock(wake->mutex);
    wake->pending = true;
    wake->cv.notify_one();
  });
  int64_t master_revision = 0;
  while (!exited_.load()) {
    if (etcd_client_->get_master_service(
            master_service_key_, &master_xservice_addr_, &master_revision) ==
        EtcdLookupStatus::kFound) {
      break;
    }
    LOG(ERROR) << "Master service not set, wait 2s!";
    std::unique_lock<std::mutex> lock(kv_event_wait_mutex_);
    kv_event_wait_cv_.wait_for(
        lock, std::chrono::seconds(2), [this]() { return exited_.load(); });
  }
  if (exited_.load()) {
    LOG(INFO) << "XServiceClient initialization cancelled during shutdown.";
    return false;
  }

  if (!check_instance_name(master_xservice_addr_)) {
    LOG(FATAL) << "Invalid master service name format, now only support "
                  "`ip:port` style.";
    return false;
  }

  if (!connect_to_xservice(master_xservice_addr_)) {
    LOG(FATAL) << "Fail to initialize connection to master xservice server "
               << master_xservice_addr_;
    return false;
  }

  // Failure to list peers is recoverable. A failed read cannot be treated
  // as an empty list, or it would drop every cached peer during an outage.
  if (!sync_service_members(true)) {
    member_disconnected_ = true;
  }

  block_manager_pool_ = block_manager_pool;

  // heartbeat thread
  heartbeat_thread_ =
      std::make_unique<std::thread>(&XServiceClient::heartbeat, this);
  reconcile_thread_ = std::make_unique<std::thread>(
      &XServiceClient::reconcile_registration_loop, this);

  start_master_watch(master_revision);
  // Use the immutable init argument. Registration can later replace the
  // instance name while the discovery thread is running.
  const auto interval =
      std::chrono::seconds(30) +
      std::chrono::milliseconds(std::hash<std::string>{}(instance_name) % 3000);
  master_thread_ =
      std::thread(&XServiceClient::reconcile_master_loop, this, interval);

  member_thread_ =
      std::thread(&XServiceClient::reconcile_service_members, this, interval);

  initialize_done_ = true;
  return true;
}

void XServiceClient::set_scheduler(SchedulerBase* scheduler) {
  std::lock_guard<std::mutex> lock(scheduler_mutex_);
  scheduler_ = scheduler;
}

void XServiceClient::clear_scheduler(SchedulerBase* expected) {
  std::lock_guard<std::mutex> lock(scheduler_mutex_);
  if (scheduler_ == expected) {
    scheduler_ = nullptr;
  }
}

void XServiceClient::watch_prefill_instances() {
  {
    std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
    if (exited_.load() || !initialize_done_.load() || etcd_client_ == nullptr) {
      return;
    }
    if (watch_resync_state_ == nullptr) {
      watch_resync_state_ = std::make_shared<WatchResyncState>();
    } else {
      std::lock_guard<std::mutex> state_lock(watch_resync_state_->mutex);
      watch_resync_state_->stopped = false;
    }
    if (prefill_watch_resync_thread_ == nullptr) {
      prefill_watch_resync_thread_ = std::make_unique<std::thread>(
          &XServiceClient::prefill_watch_resync_loop, this);
    }
  }
  if (!sync_and_watch_prefill_instances(/*is_resync=*/false)) {
    schedule_prefill_watch_resync();
  }
}

bool XServiceClient::sync_and_watch_prefill_instances(bool is_resync) {
  std::lock_guard<std::mutex> sync_lock(prefill_sync_mutex_);
  std::shared_ptr<EtcdClient> etcd;
  std::shared_ptr<WatchResyncState> resync_state;
  {
    std::lock_guard<std::mutex> etcd_lock(etcd_client_mutex_);
    etcd = etcd_client_;
  }
  if (etcd == nullptr || exited_.load() || !initialize_done_.load()) {
    return false;
  }
  resync_state = watch_resync_state_;
  if (resync_state == nullptr) {
    return false;
  }

  constexpr const char* kPrefixes[2] = {etcd_schema::kPrefillInstancePrefix,
                                        etcd_schema::kMixInstancePrefix};
  EtcdPrefixSnapshot snapshots[2];
  for (size_t i = 0; i < 2; ++i) {
    if (exited_.load() ||
        !etcd->get_prefix_snapshot(kPrefixes[i], &snapshots[i])) {
      return false;
    }
  }

  // Keep the old callbacks usable if either snapshot fails. New streams
  // replay any transitions concurrent with the reads.
  uint64_t watch_generation = 0;
  {
    std::lock_guard<std::mutex> lock(resync_state->mutex);
    if (resync_state->stopped || exited_.load()) {
      return false;
    }
    watch_generation = ++resync_state->generation;
  }
  std::unordered_map<std::string, PrefillRegistration> live_peers;
  int64_t min_snapshot_revision = 0;
  for (size_t i = 0; i < 2; ++i) {
    const std::string prefix(kPrefixes[i]);
    if (snapshots[i].revision > 0 &&
        (min_snapshot_revision == 0 ||
         snapshots[i].revision < min_snapshot_revision)) {
      min_snapshot_revision = snapshots[i].revision;
    }
    for (const EtcdEntry& entry : snapshots[i].entries) {
      std::string peer_name;
      if (entry.key.rfind(prefix, 0) == 0) {
        peer_name = entry.key.substr(prefix.size());
      }
      std::string peer_incarnation;
      parse_prefill_registration_json(
          entry.value, &peer_name, &peer_incarnation);
      if (peer_name.empty()) {
        continue;
      }
      const int64_t reg_revision = entry.create_revision > 0
                                       ? entry.create_revision
                                       : entry.mod_revision;
      auto it = live_peers.find(peer_name);
      if (it == live_peers.end() || reg_revision >= it->second.revision) {
        live_peers[peer_name] =
            PrefillRegistration{std::move(peer_incarnation), reg_revision};
      }
    }
  }

  if (exited_.load()) {
    return false;
  }

  if (is_resync) {
    notify_reconcile_prefill_instances(live_peers, min_snapshot_revision);
  } else {
    for (const auto& [peer_name, reg] : live_peers) {
      notify_prefill_instance_up(
          peer_name, reg.incarnation_id, reg.revision, /*seed_only=*/true);
    }
  }

  if (exited_.load()) {
    return false;
  }

  for (size_t i = 0; i < 2; ++i) {
    const std::string key_prefix(kPrefixes[i]);
    etcd->watch_prefix(
        key_prefix,
        snapshots[i].revision + 1,
        [this, key_prefix, resync_state, watch_generation](
            const EtcdWatchEvent& event) {
          {
            std::lock_guard<std::mutex> lock(resync_state->mutex);
            if (resync_state->stopped ||
                resync_state->generation != watch_generation) {
              return;
            }
          }
          handle_prefill_instance_event(key_prefix,
                                        event.is_put,
                                        event.key,
                                        event.value,
                                        event.previous_key,
                                        event.previous_value,
                                        0,
                                        event.revision);
        },
        [this, watch_generation] {
          schedule_prefill_watch_resync(watch_generation);
        });
  }
  return true;
}

void XServiceClient::schedule_prefill_watch_resync(
    uint64_t expected_generation) {
  auto resync_state = watch_resync_state_;
  if (resync_state == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> state_lock(resync_state->mutex);
  if (resync_state->stopped) {
    return;
  }
  if (expected_generation != 0 &&
      resync_state->generation != expected_generation) {
    return;
  }
  resync_state->resync_requested = true;
  resync_state->cv.notify_one();
}

void XServiceClient::prefill_watch_resync_loop() {
  auto resync_state = watch_resync_state_;
  if (resync_state == nullptr) {
    return;
  }
  while (!exited_.load()) {
    {
      std::unique_lock<std::mutex> state_lock(resync_state->mutex);
      resync_state->cv.wait_for(state_lock, std::chrono::seconds(30), [&] {
        return resync_state->stopped || resync_state->resync_requested ||
               exited_.load();
      });
      if (resync_state->stopped || exited_.load()) {
        break;
      }
      resync_state->resync_requested = false;
    }
    LOG(WARNING)
        << "Resyncing etcd Prefill/Mix watch after stream interruption";
    const bool ok = sync_and_watch_prefill_instances(/*is_resync=*/true);
    // Bound the rebuild rate when etcd closes a just-created stream. Do
    // not consume a disconnect reported by the replacement during this wait.
    std::unique_lock<std::mutex> state_lock(resync_state->mutex);
    resync_state->resync_requested |= !ok;
    resync_state->cv.wait_for(state_lock, std::chrono::milliseconds(500), [&] {
      return resync_state->stopped || exited_.load();
    });
  }
}

void XServiceClient::set_engine(Engine* engine) { engine_ = engine; }

void XServiceClient::set_rate_limiter(RateLimiter* rate_limiter) {
  rate_limiter_ = rate_limiter;
}

void XServiceClient::set_one_shot_engine_profile(uint32_t device_count,
                                                 uint32_t tp_size) {
  CHECK(!initialize_done_) << "One-shot profile must be set before init";
  CHECK_GT(device_count, 0);
  CHECK_GT(tp_size, 0);
  CHECK_EQ(device_count % tp_size, 0)
      << "One-shot topology must be divisible by TP";
  one_shot_device_count_ = device_count;
  one_shot_tp_size_ = tp_size;
}

std::optional<std::pair<proto::ProviderDescriptor, std::string>>
XServiceClient::registered_provider_snapshot() const {
  std::lock_guard<std::mutex> lock(registration_mutex_);
  if (exited_.load(std::memory_order_acquire) ||
      !register_done_.load(std::memory_order_acquire) ||
      !provider_descriptor_ || incarnation_id_.empty()) {
    return std::nullopt;
  }
  return std::make_pair(*provider_descriptor_, incarnation_id_);
}

XServiceClient::~XServiceClient() { shutdown(); }

void XServiceClient::stop_background_workers() {
  // Wake a registration/init wait before taking the lifecycle lock it owns.
  {
    std::lock_guard<std::mutex> lock(kv_event_wait_mutex_);
    exited_.store(true, std::memory_order_release);
  }
  kv_event_wait_cv_.notify_all();
  std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
  stop_background_workers_locked();
}

void XServiceClient::stop_background_workers_locked() {
  LOG(INFO) << "XServiceClient background workers stopping...";
  {
    std::lock_guard<std::mutex> lock(kv_event_wait_mutex_);
    exited_.store(true, std::memory_order_release);
  }
  kv_event_wait_cv_.notify_all();
  kv_publisher_.stop_reporting();
  brpc_watch_.stop();
  zmq_publisher_.reset();
  member_cv_.notify_all();
  master_cv_.notify_all();
  if (registration_wakeup_) {
    std::lock_guard<std::mutex> lock(registration_wakeup_->mutex);
    registration_wakeup_->cv.notify_one();
  }
  if (member_thread_.joinable()) {
    member_thread_.join();
  }
  if (master_thread_.joinable()) {
    master_thread_.join();
  }
  if (watch_resync_state_ != nullptr) {
    std::lock_guard<std::mutex> state_lock(watch_resync_state_->mutex);
    watch_resync_state_->stopped = true;
    watch_resync_state_->cv.notify_all();
  }
  if (prefill_watch_resync_thread_ &&
      prefill_watch_resync_thread_->joinable()) {
    prefill_watch_resync_thread_->join();
  }
  if (etcd_client_ != nullptr) {
    std::lock_guard<std::mutex> sync_lock(prefill_sync_mutex_);
    etcd_client_->stop_watch();
  }
  if (heartbeat_thread_ && heartbeat_thread_->joinable()) {
    heartbeat_thread_->join();
  }
  sampler_.stop();
  if (reconcile_thread_ && reconcile_thread_->joinable()) {
    reconcile_thread_->join();
  }
  if (kv_event_thread_ && kv_event_thread_->joinable()) {
    kv_event_thread_->join();
  }
  if (kv_report_thread_.joinable()) {
    kv_report_thread_.join();
  }
  if (kv_event_thread_ != nullptr) {
    // Retire the previous owner's queued hashes before a new publisher
    // starts.
    PrefixCacheJournal::instance()->publish_cleared();
    PrefixCacheJournal::instance()->set_publishing_enabled(false);
  }
  {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    service_members_.clear();
  }
  member_disconnected_ = false;
  member_changed_ = false;
  master_refresh_reason_.clear();
  master_event_ = false;
  master_disconnected_ = false;
  heartbeat_thread_.reset();
  reconcile_thread_.reset();
  kv_event_thread_.reset();
  kv_journal_active_.store(false, std::memory_order_release);
  kv_publisher_.reset();
  prefill_watch_resync_thread_.reset();

  // Wait for in-flight cleanup RPCs before Master destroys the scheduler.
  std::lock_guard<std::mutex> lock(scheduler_mutex_);
  scheduler_ = nullptr;
}

void XServiceClient::shutdown() {
  // Wake a registration/init wait before taking the lifecycle lock it owns.
  {
    std::lock_guard<std::mutex> lock(kv_event_wait_mutex_);
    exited_.store(true, std::memory_order_release);
  }
  kv_event_wait_cv_.notify_all();
  std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
  stop_background_workers_locked();

  {
    std::lock_guard<std::mutex> lock(registration_mutex_);
    register_done_.store(false, std::memory_order_release);
    registration_key_.clear();
    engine_state_publisher_.reset();
    provider_descriptor_.reset();
    incarnation_id_.clear();
    registration_revision_ = 0;
  }
  {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    master_xservice_addr_.clear();

    xservice_stubs_.clear();
    xservice_channels_.clear();
  }
  {
    std::lock_guard<std::mutex> etcd_lock(etcd_client_mutex_);
    etcd_client_.reset();
  }
  watch_resync_state_.reset();
  block_manager_pool_ = nullptr;
  one_shot_device_count_ = 0;
  one_shot_tp_size_ = 0;
  engine_ = nullptr;
  kv_failed_commit_version_.reset();
  kv_failed_commit_error_.clear();
  kv_last_pushed_version_ = 0;
  initialize_done_.store(false, std::memory_order_release);
  LOG(INFO) << "XServiceClient background workers stopped.";
}

std::string XServiceClient::get_instance_name() { return instance_name_; }

std::string XServiceClient::get_incarnation_id() const {
  std::lock_guard<std::mutex> lock(registration_mutex_);
  return incarnation_id_;
}

int64_t XServiceClient::get_registration_revision() const {
  std::lock_guard<std::mutex> lock(registration_mutex_);
  return registration_revision_;
}

PrefillLookupResult XServiceClient::lookup_prefill_registration(
    const std::string& instance_name) {
  PrefillLookupResult result;
  if (instance_name.empty() || exited_.load() || !initialize_done_.load()) {
    return result;
  }
  std::shared_ptr<EtcdClient> etcd;
  {
    std::lock_guard<std::mutex> etcd_lock(etcd_client_mutex_);
    etcd = etcd_client_;
  }
  if (etcd == nullptr) {
    return result;
  }
  bool saw_error = false;
  bool found = false;
  PrefillRegistration best;
  for (const char* prefix :
       {etcd_schema::kPrefillInstancePrefix, etcd_schema::kMixInstancePrefix}) {
    EtcdEntry entry;
    const EtcdLookupStatus status =
        etcd->get_entry(std::string(prefix) + instance_name, &entry);
    if (status == EtcdLookupStatus::kFound) {
      std::string parsed_name = instance_name;
      std::string incarnation_id;
      parse_prefill_registration_json(
          entry.value, &parsed_name, &incarnation_id);
      const int64_t revision = entry.create_revision > 0 ? entry.create_revision
                                                         : entry.mod_revision;
      if (!found || revision >= best.revision) {
        best = PrefillRegistration{std::move(incarnation_id), revision};
        found = true;
      }
    } else if (status == EtcdLookupStatus::kError) {
      saw_error = true;
    }
  }
  if (found) {
    result.status = PrefillLookupStatus::kFound;
    result.registration = std::move(best);
  } else if (!saw_error) {
    result.status = PrefillLookupStatus::kNotFound;
  }
  return result;
}

bool XServiceClient::register_instance_with_retry(
    const std::string& key,
    const std::string& value,
    int64_t* registration_revision) {
  for (int32_t retry_cnt = 0; retry_cnt <= 30 && !exited_.load(); ++retry_cnt) {
    if (etcd_client_->register_instance(
            key,
            value,
            ::xllm::DistributedConfig::get_instance().etcd_ttl(),
            registration_revision)) {
      return !exited_.load();
    }
    if (retry_cnt == 30) {
      LOG(ERROR) << "Register instance failed! key: " << key;
      return false;
    }
    LOG(WARNING) << "Register instance failed, wait 2s! key: " << key;
    std::unique_lock<std::mutex> lock(kv_event_wait_mutex_);
    kv_event_wait_cv_.wait_for(
        lock, std::chrono::seconds(2), [this]() { return exited_.load(); });
  }
  return false;
}

bool XServiceClient::reconcile_registration() {
  std::string registration_key;
  int64_t revision = 0;
  {
    std::lock_guard<std::mutex> lock(registration_mutex_);
    if (!register_done_.load() || registration_key_.empty()) {
      return true;
    }
    registration_key = registration_key_;
    revision = registration_revision_;
  }

  const RegistrationReconcileAction action = registration_reconcile_action(
      etcd_client_->lookup_registration(registration_key));
  if (action == RegistrationReconcileAction::kKeepServing) {
    return true;
  }
  if (action == RegistrationReconcileAction::kRetryLookup) {
    LOG(WARNING) << "Could not verify instance membership in etcd; retaining "
                    "the current registration while lookup is retried: "
                 << registration_key;
    return false;
  }

  // A lookup started before withdrawal may observe our own deletion.
  {
    std::lock_guard<std::mutex> lock(registration_mutex_);
    if (!register_done_.load() || registration_revision_ != revision) {
      return true;
    }
  }
  LOG(FATAL) << "Instance membership was lost in etcd. The current process "
                "must stop and a fresh process must register again. key="
             << registration_key;
  return false;
}

void XServiceClient::reconcile_registration_loop() {
  const auto wake = registration_wakeup_;
  while (!exited_.load()) {
    const auto interval = std::chrono::milliseconds(static_cast<int64_t>(
        ::xllm::DistributedConfig::get_instance().heart_beat_interval() *
        1000));
    {
      std::unique_lock<std::mutex> lock(wake->mutex);
      wake->cv.wait_for(
          lock, interval, [&] { return wake->pending || exited_.load(); });
      if (exited_.load()) {
        break;
      }
      wake->pending = false;
    }
    if (!register_done_.load()) continue;

    if (!reconcile_registration()) {
      LOG(ERROR) << "Failed to reconcile instance registration in etcd.";
    }
  }
}

void XServiceClient::register_instance(const InstanceInfo& instance_info) {
  std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
  if (exited_.load()) {
    LOG(INFO) << "Instance registration cancelled during shutdown.";
    return;
  }
  CHECK(initialize_done_.load() && etcd_client_ != nullptr)
      << "Instance registration requires an initialized XServiceClient.";
  InstanceInfo registered_info = instance_info;
  if (registered_info.register_ts_ms == 0) {
    registered_info.register_ts_ms =
        static_cast<uint64_t>(absl::ToUnixMillis(absl::Now()));
  }

  std::string key_prefix = "";
  if (InstanceRole(registered_info.type) == InstanceRole::DEFAULT) {
    key_prefix =
        ETCD_KEYS_PREFIX_MAP[xllm_service::proto::InstanceType::DEFAULT];
  } else if (InstanceRole(registered_info.type) == InstanceRole::PREFILL) {
    key_prefix =
        ETCD_KEYS_PREFIX_MAP[xllm_service::proto::InstanceType::PREFILL];
  } else if (InstanceRole(registered_info.type) == InstanceRole::DECODE) {
    key_prefix =
        ETCD_KEYS_PREFIX_MAP[xllm_service::proto::InstanceType::DECODE];
  } else if (InstanceRole(registered_info.type) == InstanceRole::ENCODER) {
    key_prefix =
        ETCD_KEYS_PREFIX_MAP[xllm_service::proto::InstanceType::ENCODER];
  } else if (InstanceRole(registered_info.type) == InstanceRole::MIX) {
    key_prefix = ETCD_KEYS_PREFIX_MAP[xllm_service::proto::InstanceType::MIX];
  } else {
    LOG(ERROR) << "Unsupported instance type: " << registered_info.type;
    return;
  }

  const std::string key = key_prefix + registered_info.name;
  if (registered_info.incarnation_id.empty()) {
    registered_info.incarnation_id = incarnation_id_;
  }
  std::shared_ptr<EngineStatePublisher> engine_state_publisher;
  std::optional<proto::ProviderDescriptor> provider_descriptor;
  std::optional<ProviderDescriptorConfig> descriptor_config;
  bool journal_ready = false;
  if (engine_ != nullptr && one_shot_device_count_ > 0) {
    std::string error;
    descriptor_config =
        collect_native_task_provider_descriptor_config(registered_info,
                                                       *engine_,
                                                       one_shot_device_count_,
                                                       one_shot_tp_size_,
                                                       &error);
    if (!descriptor_config.has_value()) {
      LOG(FATAL) << "Failed to collect one-shot Engine registration: " << error;
      return;
    }
  } else if (engine_ != nullptr &&
             InstanceRole(registered_info.type) == InstanceRole::ENCODER) {
    // Encoders own no KV cache, so their descriptor needs no block pool.
    std::string error;
    descriptor_config = collect_encoder_provider_descriptor_config(
        registered_info, *engine_, &error);
    if (!descriptor_config.has_value()) {
      LOG(FATAL) << "Failed to collect Encoder registration: " << error;
      return;
    }
  } else if (engine_ != nullptr && block_manager_pool_ != nullptr) {
    std::string error;
    descriptor_config = collect_native_provider_descriptor_config(
        registered_info, *engine_, *block_manager_pool_, &error);
    if (!descriptor_config.has_value() && !error.empty()) {
      LOG(FATAL) << "Failed to collect Native V2 registration: " << error;
      return;
    }
  }
  if (descriptor_config.has_value()) {
    // Keep the top-level registration field identical to
    // descriptor.topology.super_node_id. An empty value stays a wildcard.
    registered_info.super_node_id = descriptor_config->super_node_id;
    descriptor_config->supports_request_admission =
        rate_limiter_ != nullptr && !descriptor_config->task_only &&
        descriptor_config->role != proto::ENGINE_ROLE_ENCODER;
  }
  nlohmann::json registration = registered_info.serialize_to_json();
  if (descriptor_config.has_value()) {
    std::string error;
    provider_descriptor =
        build_native_provider_descriptor(*descriptor_config, &error);
    if (!provider_descriptor.has_value() ||
        !add_provider_descriptor_to_registration(
            *provider_descriptor, &registration, &error)) {
      LOG(FATAL) << "Failed to build Native V2 registration: " << error;
      return;
    }
    engine_state_publisher = std::make_shared<EngineStatePublisher>(
        *provider_descriptor, incarnation_id_);

    // The journal is ready for the life of the process. Its drain watermark
    // starts at 8192 and grows with the resident hash set; it does not need
    // the block-manager capacity.
    journal_ready = descriptor_config->supports_prefix_events;
  }
  // The lifecycle lock serializes membership changes. Request readers can
  // still use the last published snapshot while etcd is unavailable.
  const std::string value = registration.dump();
  if (registration_key_.empty() &&
      (InstanceRole(registered_info.type) == InstanceRole::PREFILL ||
       InstanceRole(registered_info.type) == InstanceRole::DECODE)) {
    record_termination_owner(registered_info);
  }
  int64_t registered_revision = 0;
  if (!register_instance_with_retry(key, value, &registered_revision)) {
    if (exited_.load()) {
      LOG(INFO) << "Instance registration cancelled during shutdown, key="
                << key;
      return;
    }
    LOG(FATAL) << "Register instance to etcd failed!";
    return;
  }

  {
    std::lock_guard<std::mutex> lock(registration_mutex_);
    instance_name_ = registered_info.name;
    registration_key_ = key;
    registration_revision_ = registered_revision;
    // Re-registering the same process must not reset its production sequence.
    // Runtime profile changes require a new Engine incarnation.
    if (engine_state_publisher_ != nullptr) {
      CHECK(provider_descriptor_.has_value() &&
            provider_descriptor.has_value());
      CHECK_EQ(provider_descriptor_->SerializeAsString(),
               provider_descriptor->SerializeAsString());
    } else {
      engine_state_publisher_ = std::move(engine_state_publisher);
    }
    provider_descriptor_ = std::move(provider_descriptor);
    register_done_.store(true, std::memory_order_release);
  }
  start_engine_state_sampler();
  // Membership is the fencing authority for KV events. Starting this sender
  // before etcd registration succeeds lets a valid journal race the Service
  // registry and produces a deterministic REMOTE_REJECTED first batch.
  if (journal_ready && kv_event_thread_ == nullptr) {
    start_kv_event_workers();
  }
  LOG(INFO) << "Success register instance to etcd.";
}

void XServiceClient::announce_pd_drain() {
  auto publisher = live_publisher();
  if (!publisher) {
    return;
  }
  const auto sequence = publisher->begin_drain();
  brpc_watch_.notify_sample();
  // A replacement poll may overlap a cancelled one. Allow a full Watch
  // session idle interval, but never let a disconnected Router block exit.
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(1);
  // Coordinator-only Routers never renew a Watch. Send the terminal state
  // once within the same budget, even when there are no direct readers.
  auto state = engine_state_snapshot();
  if (!state) {
    sampler_.sample();
    state = engine_state_snapshot();
  }
  bool confirmed = false;
  std::string master_addr;
  if (state && state->lifecycle() == proto::ENGINE_LIFECYCLE_DRAINING) {
    xllm_service::proto::HeartbeatRequest req;
    req.set_name(state->engine_uid());
    req.set_incarnation_id(state->producer_incarnation());
    *req.mutable_engine_state() = *state;
    brpc::Controller cntl;
    xllm_service::proto::Status resp;
    confirmed = send_heartbeat(req, cntl, resp, master_addr) &&
                !cntl.Failed() && resp.ok();
  }
  LOG_IF(WARNING, !confirmed)
      << "PD drain heartbeat unconfirmed, instance=" << get_instance_name()
      << " sequence=" << sequence << " master=" << master_addr;
  size_t pending = brpc_watch_.readers_behind(sequence);
  LOG(INFO) << "event=pd_drain_started instance=" << get_instance_name()
            << " incarnation=" << get_incarnation_id()
            << " sequence=" << sequence << " pending_readers=" << pending;
  while (pending && !exited_.load() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    pending = brpc_watch_.readers_behind(sequence);
  }
  LOG_IF(WARNING, pending) << "PD drain announcement timed out, instance="
                           << get_instance_name() << " sequence=" << sequence
                           << " pending_readers=" << pending;
}

void XServiceClient::withdraw_instance_registration() {
  std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
  std::string registration_key;
  {
    std::lock_guard<std::mutex> lock(registration_mutex_);
    registration_key = registration_key_;
    registration_revision_ = 0;
    register_done_.store(false, std::memory_order_release);
  }
  if (registration_key.empty() || etcd_client_ == nullptr) {
    return;
  }
  if (etcd_client_->withdraw_registration(registration_key)) {
    LOG(INFO) << "Withdrew instance registration from etcd: "
              << registration_key;
  }
}

InstanceInfo instance_info_from_proto(
    const xllm_service::proto::InstanceMetaInfo& response) {
  InstanceInfo result;
  result.name = response.name();
  result.rpc_address = response.rpc_address();
  result.incarnation_id = response.incarnation_id();
  result.register_ts_ms = response.register_ts_ms();
  if (response.type() == xllm_service::proto::InstanceType::PREFILL) {
    result.type = "PREFILL";
  } else if (response.type() == xllm_service::proto::InstanceType::DECODE) {
    result.type = "DECODE";
  } else if (response.type() == xllm_service::proto::InstanceType::MIX) {
    result.type = "MIX";
  } else if (response.type() == xllm_service::proto::InstanceType::ENCODER) {
    result.type = "ENCODER";
  } else {
    result.type = "DEFAULT";
  }
  // parse kv cache info
  result.cluster_ids.reserve(static_cast<size_t>(response.cluster_ids_size()));
  for (auto& cluster_id : response.cluster_ids()) {
    result.cluster_ids.emplace_back(cluster_id);
  }
  result.addrs.reserve(static_cast<size_t>(response.addrs_size()));
  for (auto& addr : response.addrs()) {
    result.addrs.emplace_back(addr);
  }
  result.dp_size = response.dp_size();
  // Copied verbatim, including proto3's 0 for "the field was not present": a
  // peer that never declared a width must stay distinguishable from one that
  // declares 1, because the PUSH transfer plan keys on the DECLARED width.
  // Folding 0 into the record's 1 default is what made a decode intending
  // dcp=4 (behind a service that does not carry InstanceMetaInfo.kv_split_size)
  // silently take the 1:1 mapping path. See plan_kv_split_widths().
  result.kv_split_size = response.kv_split_size();
  // Same verbatim contract for the CP index write mode: 0 is an instance
  // (or a serving master) that predates the field, and admission keeps the
  // legacy behavior for it rather than guessing a mode.
  result.cp_index_write_mode = response.cp_index_write_mode();
  // super_node_id: empty is a wildcard (engine opts out of cross super-node
  // isolation). Round-trip the wire value verbatim; InstanceInfo.super_node_id
  // defaults to "" so a peer that never declared one stays a wildcard.
  result.super_node_id = response.super_node_id();
  result.ports.reserve(static_cast<size_t>(response.ports_size()));
  for (auto& port : response.ports()) {
    result.ports.emplace_back(port);
  }

  return result;
}

proto::KVStreamIdentity XServiceClient::kv_stream_identity() const {
  proto::KVStreamIdentity identity;
  std::lock_guard<std::mutex> lock(registration_mutex_);
  if (!provider_descriptor_.has_value()) {
    return identity;
  }
  identity.mutable_engine()->set_provider_id(
      provider_descriptor_->identity().provider_id());
  identity.mutable_engine()->set_profile_digest(
      provider_descriptor_->profile_digest());
  identity.mutable_engine()->set_engine_uid(
      provider_descriptor_->identity().engine_uid());
  identity.set_model_revision(provider_descriptor_->model().model_revision());
  identity.set_incarnation_id(incarnation_id_);
  identity.set_cache_epoch(1);
  return identity;
}

proto::KVEventBatch XServiceClient::make_kv_event_batch(
    const PrefixCacheEvents& events) {
  proto::KVEventBatch message;
  message.set_contract_version(kKVEventContractVersion);
  *message.mutable_identity() = kv_stream_identity();
  message.set_commit_version(events.commit_version);
  // Journal commits advance independently of delivery cursors.
  message.set_previous_commit_version(events.events.empty() ||
                                              events.commit_version == 0
                                          ? events.commit_version
                                          : events.commit_version - 1);
  for (const PrefixCacheEvent& event : events.events) {
    proto::KVEvent* proto_event = message.add_events();
    proto_event->set_event_seq(message.events_size());
    proto_event->set_kind(prefix_cache_kind_to_proto(event.kind));
    proto_event->set_reason(prefix_cache_reason_to_proto(event.kind));
    if (event.kind != PrefixCacheEventKind::CLEARED) {
      fill_kv_entry(event.entry, proto_event->mutable_block());
      if (event.entry.scope != 0) {
        message.set_contract_version(proto::KV_CACHE_CONTRACT_SCOPED);
      }
    }
  }
  return message;
}

proto::KVCacheSnapshotPage XServiceClient::prefix_cache_snapshot_to_proto(
    const PrefixCacheSnapshot& snapshot) const {
  proto::KVCacheSnapshotPage page;
  page.set_contract_version(kKVEventContractVersion);
  page.set_status(proto::KV_SNAPSHOT_STATUS_OK);
  *page.mutable_identity() = kv_stream_identity();
  page.set_commit_version(snapshot.commit_version);
  uint64_t bytes = 0;
  for (const PrefixCacheEntry& block : snapshot.entries) {
    proto::KVBlockEntry* entry = page.add_entries();
    fill_kv_entry(block, entry);
    if (block.scope != 0) {
      page.set_contract_version(proto::KV_CACHE_CONTRACT_SCOPED);
    }
    bytes += entry->ByteSizeLong();
  }
  page.set_serialized_bytes(bytes);
  return page;
}

void XServiceClient::note_kv_push_result(bool success,
                                         uint64_t commit_version,
                                         const std::string& error) {
  if (!success) {
    if (commit_version > 0) {
      kv_failed_commit_version_ = commit_version;
      kv_failed_commit_error_ = error;
    }
    return;
  }
  kv_failed_commit_version_.reset();
  kv_failed_commit_error_.clear();
}

void XServiceClient::start_kv_event_workers() {
  // A reused client must start reporting with a clean cursor.
  kv_failed_commit_version_.reset();
  kv_failed_commit_error_.clear();
  kv_last_pushed_version_ = 0;
  // Queue inserts before starting the reader.
  PrefixCacheJournal::instance()->set_publishing_enabled(true);
  kv_event_thread_ =
      std::make_unique<std::thread>(&XServiceClient::kv_event_loop, this);
  kv_report_thread_ = std::thread(&XServiceClient::kv_report_loop, this);
  kv_journal_active_.store(true, std::memory_order_release);
  LOG(INFO) << "KV events started interval_ms="
            << kv_event_publish_interval_ms_;
}

void XServiceClient::kv_event_loop() {
  using Clock = std::chrono::steady_clock;
  const std::chrono::milliseconds interval(kv_event_publish_interval_ms_);
  constexpr size_t kBatchTarget = 2048;
  // A scoped event with its 16-byte hash needs at most 48 wire bytes.
  // Cap before committing so even a burst fits one 256 KiB direct frame.
  constexpr size_t kBatchLimit = 4096;
  auto* journal = PrefixCacheJournal::instance();
  bool first = true;
  while (!exited_.load(std::memory_order_acquire)) {
    const auto observed_at = Clock::now();
    const auto deadline = observed_at + interval;
    const auto pending = journal->pending_event_count();
    GAUGE_SET(kv_event_queue_length, static_cast<double>(pending));
    bool caught_up = true;
    bool more = false;
    if (first || pending != 0) {
      const auto drained =
          journal->get_prefixcache_events(kBatchTarget, kBatchLimit);
      caught_up = drained.caught_up;
      more = !caught_up && !drained.events.empty();
      if (drained.commit_version && (first || !drained.events.empty())) {
        kv_publisher_.publish(make_kv_event_batch(drained));
        HISTOGRAM_OBSERVE(kv_event_publish_batch_size,
                          static_cast<int64_t>(drained.events.size()));
      }
      first = false;
    }
    kv_publisher_.journal_polled(caught_up, observed_at);
    kv_publisher_.pump(KVEventPublisher::Transport::BRPC);
    // Drain a burst in bounded commits without sleeping between them.
    if (more) {
      continue;
    }
    std::unique_lock lock(kv_event_wait_mutex_);
    kv_event_wait_cv_.wait_until(
        lock, deadline, [this] { return exited_.load(); });
  }
}

void XServiceClient::kv_report_loop() {
  constexpr int kPushKVEventsTimeoutMs = 200;
  constexpr std::chrono::milliseconds kKeepalive(1000);
  FailureEpisodeTracker failure_episode(
      {.backoff = {.initial_delay = std::chrono::milliseconds(50),
                   .maximum_delay = std::chrono::seconds(1)},
       .summary_interval = std::chrono::seconds(30)});
  CHECK(failure_episode.valid());
  while (!exited_.load(std::memory_order_acquire)) {
    // After backoff, retry an idle watermark without a keepalive wait.
    auto frame = kv_publisher_.next_report(
        kv_last_pushed_version_,
        kv_failed_commit_version_ ? std::chrono::milliseconds(0) : kKeepalive);
    if (exited_.load(std::memory_order_acquire)) {
      break;
    }
    if (!frame) {
      continue;
    }
    if (frame->has_failed_commit_version()) {
      LOG_EVERY_N(WARNING, 100)
          << "KV Coordinator replay exhausted cursor="
          << kv_last_pushed_version_ << " commit=" << frame->commit_version();
    } else if (kv_failed_commit_version_) {
      auto retry = std::make_shared<proto::KVEventBatch>(*frame);
      retry->set_failed_commit_version(*kv_failed_commit_version_);
      retry->set_failed_commit_error(kv_failed_commit_error_);
      frame = std::move(retry);
    }
    const auto& batch = *frame;
    brpc::Controller controller;
    controller.set_timeout_ms(kPushKVEventsTimeoutMs);
    xllm_service::proto::Status response;
    std::string master_addr;
    const bool issued = with_master_stub(
        [&](xllm_service::proto::XllmRpcService_Stub* master_stub) {
          master_stub->PushKVEvents(&controller, &batch, &response, nullptr);
        },
        &master_addr,
        /*quiet=*/true);
    const bool success = issued && !controller.Failed() && response.ok();
    const ControlPlaneFailure failure =
        control_plane_failure(issued, controller, response);
    kv_last_pushed_version_ = batch.commit_version();
    note_kv_push_result(success, batch.commit_version(), failure.detail);
    if (success) {
      const std::optional<FailureRecovery> recovery =
          failure_episode.record_success();
      if (recovery.has_value()) {
        log_control_plane_recovery("KV_EVENT", master_addr, *recovery);
      }
    }
    if (!success) {
      COUNTER_INC(kv_event_publish_failures_total);
      const FailureObservation observation =
          failure_episode.record_failure(failure.reason);
      note_master_failure(
          failure.reason, failure.detail, observation.consecutive_failures);
      log_control_plane_failure("KV_EVENT", master_addr, failure, observation);
      std::unique_lock<std::mutex> lock(kv_event_wait_mutex_);
      kv_event_wait_cv_.wait_for(
          lock, observation.retry_delay, [this]() { return exited_.load(); });
    }
  }
}

proto::KVCacheSnapshotPage XServiceClient::get_kv_cache_snapshot(
    const proto::KVCacheSnapshotRequest& request) {
  const proto::KVStreamIdentity local = kv_stream_identity();
  const auto reject = [](const char* message) {
    proto::KVCacheSnapshotPage page;
    page.set_contract_version(kKVEventContractVersion);
    page.set_status(proto::KV_SNAPSHOT_STATUS_INVALID_REQUEST);
    page.set_status_message(message);
    return page;
  };
  if (local.engine().engine_uid().empty()) {
    return reject("KV event journal is unavailable");
  }
  if (!same_kv_identity(request.identity(), local)) {
    return reject("KV stream identity does not match this engine");
  }
  return prefix_cache_snapshot_to_proto(
      PrefixCacheJournal::instance()->get_snapshot());
}

InstanceInfo XServiceClient::get_instance_info(
    const std::string& instance_name,
    int32_t recovery_budget_ms,
    const std::function<bool()>& cancelled) {
  using Clock = std::chrono::steady_clock;
  using Milliseconds = std::chrono::milliseconds;
  const auto started = Clock::now();
  const auto deadline = started + Milliseconds(recovery_budget_ms);
  const BoundedRetryBackoff backoff(
      {.initial_delay = Milliseconds(50), .maximum_delay = Milliseconds(250)});
  xllm_service::proto::InstanceID req;
  req.set_name(instance_name);
  std::string master_addr;
  uint32_t failures = 0;
  const bool recovering_enabled = recovery_budget_ms > 0;
  while (!exited_.load() && !(cancelled && cancelled())) {
    brpc::Controller cntl;
    if (recovering_enabled) {
      const auto remaining =
          std::chrono::duration_cast<Milliseconds>(deadline - Clock::now());
      if (remaining.count() <= 0) {
        break;
      }
      cntl.set_timeout_ms(
          std::min<int64_t>(kPeerLookupRpcTimeoutMs, remaining.count()));
      cntl.set_max_retry(0);
    }
    xllm_service::proto::InstanceMetaInfo resp;
    const bool issued = with_master_stub(
        [&](xllm_service::proto::XllmRpcService_Stub* stub) {
          stub->GetInstanceInfo(&cntl, &req, &resp, nullptr);
        },
        &master_addr,
        /*quiet=*/recovering_enabled);
    if (issued && !cntl.Failed()) {
      if (failures > 0) {
        VLOG(1) << "pd_peer_lookup outcome=RECOVERED peer=" << instance_name
                << " master=" << master_addr << " failures=" << failures;
      }
      return instance_info_from_proto(resp);
    }
    if (!recovering_enabled ||
        (issued && !retryable_peer_lookup_failure(cntl.ErrorCode()))) {
      LOG(ERROR) << "pd_peer_lookup outcome=FAILED peer=" << instance_name
                 << " master=" << master_addr << " error=" << cntl.ErrorText();
      return {};
    }
    const auto pause = std::min(
        *backoff.delay(++failures),
        std::chrono::duration_cast<Milliseconds>(deadline - Clock::now()));
    std::this_thread::sleep_for(pause);
  }
  VLOG(1) << "pd_peer_lookup outcome=STOPPED peer=" << instance_name
          << " master=" << master_addr << " failures=" << failures;
  return {};
}

bool XServiceClient::matches_state_subscriber(
    const proto::EngineStateSubscription& scope) {
  if (scope.contract_version() != 2 || scope.router_id().empty() ||
      scope.router_incarnation().empty() || scope.model_pool().empty() ||
      scope.coordinator_epoch() == 0 || scope.membership_generation() == 0 ||
      scope.adjacency_generation() != 0) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(registration_mutex_);
    const auto& engine = scope.engine();
    if (!register_done_.load(std::memory_order_acquire) ||
        !provider_descriptor_ || incarnation_id_.empty() ||
        engine.incarnation_id() != incarnation_id_ ||
        engine.provider_id() !=
            provider_descriptor_->identity().provider_id() ||
        engine.engine_uid() != provider_descriptor_->identity().engine_uid() ||
        engine.profile_digest() != provider_descriptor_->profile_digest() ||
        scope.model_pool() != provider_descriptor_->model().model_revision()) {
      return false;
    }
  }
  std::shared_lock<std::shared_mutex> lock(mutex_);
  const auto member = service_members_.find(scope.router_id());
  return !exited_.load(std::memory_order_acquire) &&
         std::chrono::steady_clock::now() < service_members_valid_until_ &&
         member != service_members_.end() &&
         scope.router_registration_revision() > 0 &&
         member->second == scope.router_registration_revision();
}

void XServiceClient::watch_engine_state(
    const proto::EngineStateWatchRequest& request,
    proto::EngineStateWatchResponse* response,
    const std::function<bool()>& cancelled) {
  brpc_watch_.watch(request, response, cancelled);
}

std::shared_ptr<EngineStatePublisher> XServiceClient::live_publisher() const {
  std::lock_guard<std::mutex> lock(registration_mutex_);
  if (exited_.load() || !register_done_.load()) {
    return nullptr;
  }
  return engine_state_publisher_;
}

std::optional<proto::EngineState> XServiceClient::engine_state_snapshot()
    const {
  auto publisher = live_publisher();
  return publisher ? publisher->snapshot(engine_state_now_ms()) : std::nullopt;
}

std::optional<PublishedEngineState> XServiceClient::published_engine_state(
    uint64_t after_sequence) const {
  auto publisher = live_publisher();
  return publisher ? publisher->snapshot(engine_state_now_ms(), after_sequence)
                   : std::nullopt;
}

bool XServiceClient::matches_cleanup_incarnation(
    const std::string& incarnation) const {
  std::lock_guard<std::mutex> lock(registration_mutex_);
  return !exited_.load() && !incarnation.empty() &&
         incarnation == incarnation_id_;
}

bool XServiceClient::retire_pd_reservation(const std::string& target,
                                           const std::string& uid,
                                           const std::string& incarnation,
                                           const std::string& request,
                                           const std::string& reservation) {
  std::lock_guard<std::mutex> lock(scheduler_mutex_);
  return scheduler_ && matches_cleanup_incarnation(target) &&
         !request.empty() && !reservation.empty() &&
         scheduler_->retire_pd_reservation(
             uid, incarnation, request, reservation);
}

bool XServiceClient::retire_pd_probe(const std::string& id,
                                     const std::string& incarnation,
                                     const std::string& terminated_decode) {
  std::lock_guard<std::mutex> lock(scheduler_mutex_);
  // Withdrawal stops admission but still allows cleanup of the same process.
  return scheduler_ && matches_cleanup_incarnation(incarnation) &&
         scheduler_->retire_pd_probe(id, terminated_decode);
}

EngineStateSampler::Source XServiceClient::sampling_source() const {
  std::scoped_lock lock(scheduler_mutex_, registration_mutex_);
  if (!register_done_.load(std::memory_order_acquire) || exited_.load()) {
    return {};
  }
  const bool encoder =
      provider_descriptor_ &&
      provider_descriptor_->serving().role() == proto::ENGINE_ROLE_ENCODER;
  return {engine_state_publisher_,
          scheduler_,
          block_manager_pool_,
          rate_limiter_,
          one_shot_device_count_ > 0,
          encoder};
}

bool XServiceClient::start_kv_transport(int32_t offset, bool pd_cache) {
  // KV publication is independent of state sampling. An optional listener
  // must not block registration for BATCH or BRPC-only deployments.
  const bool automatic = offset == DistributedConfig::kAutoEngineState;
  if (automatic) {
    offset = pd_cache ? kDefaultKVZmqPortOffset : 0;
  }
  if (offset == 0) {
    return true;
  }
#ifdef XLLM_ENABLE_ZMQ
  const auto address = kv_event_endpoint(instance_name_, offset);
  auto publisher = std::make_shared<ZmqKVPublisher>(kv_publisher_);
  if (!pd_cache || !address || publisher->start(*address).empty()) {
    LOG_IF(WARNING, automatic)
        << "Optional KV listener unavailable, using BRPC offset=" << offset;
    LOG_IF(ERROR, !automatic)
        << "Required KV listener unavailable pd_cache=" << pd_cache
        << " offset=" << offset;
    return automatic;
  }
  zmq_publisher_ = std::move(publisher);
  LOG(INFO) << "KV event listener transport=ZMQ endpoint=" << *address
            << " publish_interval_ms=" << kv_event_publish_interval_ms_;
  return true;
#else
  LOG(ERROR) << "engine_state_zmq_port_offset requires XLLM_ENABLE_ZMQ";
  return false;
#endif
}

void XServiceClient::start_engine_state_sampler() {
  if (engine_state_sample_interval_ms_ > 0) {
    // Master stops the sampler before releasing the borrowed load ledger.
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    const auto* load = scheduler_ && one_shot_device_count_ == 0
                           ? scheduler_->observable_dp_load()
                           : nullptr;
    sampler_.start(engine_state_sample_interval_ms_, load);
  }
}

bool XServiceClient::send_heartbeat(
    const xllm_service::proto::HeartbeatRequest& request,
    brpc::Controller& controller,
    xllm_service::proto::Status& response,
    std::string& master_addr) {
  // A stuck old Coordinator must not stall subsequent heartbeats or shutdown.
  const int timeout = chan_options_.timeout_ms;
  controller.set_timeout_ms(timeout < 0
                                ? kHeartbeatRpcTimeoutMs
                                : std::min(timeout, kHeartbeatRpcTimeoutMs));
  const bool issued = with_master_stub(
      [&](xllm_service::proto::XllmRpcService_Stub* master_stub) {
        master_stub->Heartbeat(&controller, &request, &response, nullptr);
      },
      &master_addr,
      /*quiet=*/true);
  COUNTER_INC(engine_heartbeat_total);
  if (!issued || controller.Failed() || !response.ok()) {
    COUNTER_INC(engine_heartbeat_failures_total);
  }
  return issued;
}

void XServiceClient::heartbeat() {
  const auto heartbeat_interval = std::chrono::milliseconds(std::max<int64_t>(
      1,
      static_cast<int64_t>(
          ::xllm::DistributedConfig::get_instance().heart_beat_interval() *
          1000)));
  FailureEpisodeTracker failure_episode(
      {.backoff = {.initial_delay = heartbeat_interval,
                   .maximum_delay = heartbeat_interval},
       .summary_interval = std::chrono::seconds(30)});
  CHECK(failure_episode.valid());
  while (!exited_.load()) {
    std::unique_lock<std::mutex> lock(kv_event_wait_mutex_);
    if (kv_event_wait_cv_.wait_for(
            lock, heartbeat_interval, [this]() { return exited_.load(); })) {
      break;
    }
    lock.unlock();
    if (!register_done_.load()) continue;

    const bool one_shot = one_shot_device_count_ > 0;
    uint32_t waiting_requests_num = 0;
    std::vector<int64_t> ttft;
    std::vector<int64_t> tbt;
    if (!one_shot) {
      std::lock_guard<std::mutex> scheduler_lock(scheduler_mutex_);
      if (scheduler_ == nullptr) {
        continue;
      }
      waiting_requests_num =
          scheduler_->waiting_requests_observation().value_or(0);
      scheduler_->get_latency_metrics(ttft, tbt);
    }

    brpc::Controller cntl;
    xllm_service::proto::HeartbeatRequest req;
    req.set_name(instance_name_);
    req.set_incarnation_id(incarnation_id_);

    if (!one_shot) {
      if (block_manager_pool_ != nullptr) {
        req.mutable_load_metrics()->set_gpu_cache_usage_perc(
            block_manager_pool_->get_gpu_cache_usage_perc());
      }
      req.mutable_load_metrics()->set_waiting_requests_num(
          waiting_requests_num);
    }

    if (engine_state_sample_interval_ms_ == 0) {
      sampler_.sample();
    }
    if (const auto state = engine_state_snapshot(); state.has_value()) {
      *req.mutable_engine_state() = *state;
    }

    if (!one_shot) {
      if (!ttft.empty()) {
        auto max_ttft = std::max_element(ttft.begin(), ttft.end());
        req.mutable_latency_metrics()->set_recent_max_ttft(*max_ttft);
      }
      if (!tbt.empty()) {
        auto max_tbt = std::max_element(tbt.begin(), tbt.end());
        req.mutable_latency_metrics()->set_recent_max_tbt(*max_tbt);
      }
    }

    xllm_service::proto::Status resp;
    std::string master_addr;
    const bool issued = send_heartbeat(req, cntl, resp, master_addr);
    const bool success = issued && !cntl.Failed() && resp.ok();
    if (success) {
      const std::optional<FailureRecovery> recovery =
          failure_episode.record_success();
      if (recovery.has_value()) {
        log_control_plane_recovery("HEARTBEAT", master_addr, *recovery);
      }
    } else {
      const ControlPlaneFailure failure =
          control_plane_failure(issued, cntl, resp);
      const FailureObservation observation =
          failure_episode.record_failure(failure.reason);
      note_master_failure(
          failure.reason, failure.detail, observation.consecutive_failures);
      log_control_plane_failure("HEARTBEAT", master_addr, failure, observation);
    }
  }
}

std::vector<std::string> XServiceClient::get_static_decode_list() {
  brpc::Controller cntl;
  xllm_service::proto::InstanceID req;
  xllm_service::proto::InstanceIDs resp;
  req.set_name(instance_name_);

  std::string master_addr;
  if (!with_master_stub(
          [&](xllm_service::proto::XllmRpcService_Stub* master_stub) {
            master_stub->GetStaticDecodeList(&cntl, &req, &resp, nullptr);
          },
          &master_addr)) {
    return {};
  }

  if (cntl.Failed()) {
    LOG(ERROR) << "Fail to get static decode list from master xservice server "
               << master_addr << ", error text: " << cntl.ErrorText();
    return {};
  }
  return std::vector<std::string>(resp.names().begin(), resp.names().end());
}

std::vector<std::string> XServiceClient::get_static_prefill_list() {
  brpc::Controller cntl;
  xllm_service::proto::InstanceID req;
  xllm_service::proto::InstanceIDs resp;
  req.set_name(instance_name_);

  std::string master_addr;
  if (!with_master_stub(
          [&](xllm_service::proto::XllmRpcService_Stub* master_stub) {
            master_stub->GetStaticPrefillList(&cntl, &req, &resp, nullptr);
          },
          &master_addr)) {
    return {};
  }

  if (cntl.Failed()) {
    LOG(ERROR) << "Fail to get static prefill list from master xservice server "
               << master_addr << ", error text: " << cntl.ErrorText();
    return {};
  }
  return std::vector<std::string>(resp.names().begin(), resp.names().end());
}

std::vector<bool> XServiceClient::generations(
    const std::vector<RequestOutput>& outputs) {
  // true means the owning service accepted the output. A transport failure or
  // a rejected status is false so the baseline scheduler cancels the request.
  std::vector<bool> results(outputs.size(), false);

  // Group outputs by their owning Service. Each address gets one RPC.
  struct PendingBatch {
    std::string service_addr;
    std::vector<size_t> output_indices;
    proto::DisaggStreamGenerations gens;
  };
  std::vector<PendingBatch> pending_batches;
  std::unordered_map<std::string, size_t> batch_by_service;
  const bool include_timing =
      ServiceConfig::get_instance().enable_per_request_metrics();

  auto mark_batch_failed = [&](const std::vector<size_t>& indices) {
    for (size_t idx : indices) {
      results[idx] = false;
    }
  };

  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto& output = outputs[i];
    output.service_request_closed = false;
    if (output.target_xservice_addr.empty()) {
      LOG(ERROR) << "Reject service-routed output without its owning xservice "
                    "address, request_id="
                 << output.request_id;
      continue;
    }
    const std::string& target_service = output.target_xservice_addr;

    proto::DisaggStreamGeneration generation;
    if (!request_output_to_proto(output,
                                 &generation,
                                 /*include_timing=*/include_timing)) {
      LOG(ERROR) << "Failed to encode generation output for request_id: "
                 << output.request_id;
      continue;
    }
    const auto [batch_it, inserted] =
        batch_by_service.emplace(target_service, pending_batches.size());
    if (inserted) {
      pending_batches.emplace_back(
          PendingBatch{.service_addr = target_service});
    }
    PendingBatch& batch = pending_batches[batch_it->second];
    const bool refusal =
        output.status &&
        (output.status->reason() == FailureReason::DECODE_BUSY ||
         output.status->reason() == FailureReason::DECODE_REPLACED);
    const bool needs_sender =
        generation.kind() != proto::DisaggStreamGeneration::NORMAL || refusal ||
        output.pd_transfer_failure.has_value() ||
        (output.finished && !output.finished_on_prefill_instance);
    if (needs_sender && !batch.gens.has_sender()) {
      // Withdrawal stops new admissions. In-flight callbacks keep the
      // registered process identity until shutdown clears the descriptor.
      std::lock_guard<std::mutex> lock(registration_mutex_);
      if (provider_descriptor_ && !incarnation_id_.empty()) {
        auto* sender = batch.gens.mutable_sender();
        sender->set_role(provider_descriptor_->serving().role());
        auto* holder = sender->mutable_holder();
        holder->set_engine_uid(provider_descriptor_->identity().engine_uid());
        holder->set_incarnation_id(incarnation_id_);
      }
    }
    const auto& sender = batch.gens.sender();
    if (output.pd_transfer_failure &&
        sender.role() == proto::ENGINE_ROLE_PREFILL) {
      auto* failure = generation.mutable_generation_observation()
                          ->mutable_pd_transfer_failure();
      *failure = *output.pd_transfer_failure;
      failure->set_prefill(sender.holder().engine_uid());
      failure->set_prefill_incarnation(sender.holder().incarnation_id());
    }
    batch.output_indices.push_back(i);
    *batch.gens.add_gens() = std::move(generation);
  }

  // Use brpc semi-synchronous RPC pattern (DoNothing + Join) instead of
  // folly thread pool. brpc::Join is bthread-aware: it yields the brpc worker
  // thread via butex_wait, avoiding the deadlock that occurs when
  // folly::SemiFuture::wait() blocks all brpc workers with a pthread futex.
  struct AsyncCallContext {
    std::string service_addr;
    brpc::Controller cntl;
    proto::StatusSet resp;
    proto::DisaggStreamGenerations gens;
    std::vector<size_t> output_indices;
    bool issued = false;
  };

  std::vector<AsyncCallContext> contexts(pending_batches.size());

  // Fire all RPCs asynchronously
  for (size_t index = 0; index < pending_batches.size(); ++index) {
    PendingBatch& batch = pending_batches[index];
    AsyncCallContext& ctx = contexts[index];
    ctx.service_addr = std::move(batch.service_addr);
    ctx.gens = std::move(batch.gens);
    ctx.output_indices = std::move(batch.output_indices);
    // Correlation for the entire Generations RPC.
    ctx.gens.mutable_rpc_context()->set_schema_version(1);
    ctx.gens.mutable_rpc_context()->set_rpc_attempt_id(ShortUUID().random());

    if (!connect_to_xservice(ctx.service_addr)) {
      LOG(ERROR) << "Failed to connect target xservice: " << ctx.service_addr;
      continue;
    }

    std::shared_lock<std::shared_mutex> lock(mutex_);
    auto* service_stub = find_stub_locked(ctx.service_addr);
    if (service_stub == nullptr) {
      LOG(ERROR) << "No stub available for xservice: " << ctx.service_addr;
      continue;
    }
    ctx.issued = true;
    ctx.cntl.set_timeout_ms(kGenerationsRpcTimeoutMs);
    service_stub->Generations(
        &ctx.cntl, &ctx.gens, &ctx.resp, brpc::DoNothing());
  }

  // Wait for all RPCs — bthread-aware, yields brpc worker properly
  for (auto& ctx : contexts) {
    if (ctx.issued) {
      brpc::Join(ctx.cntl.call_id());
    }
  }

  // Process results
  for (auto& ctx : contexts) {
    const std::string& service_addr = ctx.service_addr;
    const std::vector<size_t>& indices = ctx.output_indices;

    if (!ctx.issued || ctx.cntl.Failed()) {
      if (ctx.cntl.ErrorCode() == brpc::ERPCTIMEDOUT) {
        LOG(ERROR) << "Generations RPC timed out, service=" << service_addr
                   << ", timeout_ms=" << kGenerationsRpcTimeoutMs
                   << ", outputs=" << indices.size();
      } else if (ctx.cntl.Failed()) {
        LOG(ERROR) << "Fail to response tokens to xservice server "
                   << service_addr << ", error text: " << ctx.cntl.ErrorText();
      }
      mark_batch_failed(indices);
      continue;
    }

    if (ctx.resp.all_status_size() != static_cast<int>(indices.size())) {
      LOG(ERROR) << "Generation delivery returned "
                 << ctx.resp.all_status_size() << " statuses for "
                 << indices.size() << " outputs, service=" << service_addr;
      continue;
    }

    for (size_t j = 0; j < indices.size(); ++j) {
      size_t original_idx = indices[j];
      const proto::Status& status = ctx.resp.all_status(j);
      results[original_idx] = status.ok();
      if (!status.ok()) {
        const auto code = status.delivery_code();
        outputs[original_idx].service_request_closed =
            code == proto::GENERATION_DELIVERY_CODE_UNKNOWN_REQUEST ||
            code == proto::GENERATION_DELIVERY_CODE_CLIENT_DISCONNECTED ||
            code == proto::GENERATION_DELIVERY_CODE_REQUEST_CLOSED;
        LOG(INFO) << "Output subscriber rejected request_id="
                  << outputs[original_idx].request_id << ", delivery_code="
                  << (status.has_delivery_code()
                          ? static_cast<int>(status.delivery_code())
                          : 0)
                  << ", message=" << status.status_msg();
      }
    }
  }

  return results;
}

bool XServiceClient::connect_to_xservice(const std::string& xservice_addr,
                                         bool quiet) {
  if (!check_instance_name(xservice_addr)) {
    if (quiet) {
      VLOG(1) << "Invalid xservice address format: " << xservice_addr;
    } else {
      LOG(ERROR) << "Invalid xservice address format: " << xservice_addr;
    }
    return false;
  }

  std::unique_lock<std::shared_mutex> lock(mutex_);

  // If already connected, directly return true
  if (xservice_channels_.find(xservice_addr) != xservice_channels_.end()) {
    return true;
  }

  auto channel = std::make_shared<brpc::Channel>();
  if (channel->Init(xservice_addr.c_str(), "", &chan_options_) != 0) {
    if (quiet) {
      VLOG(1) << "Fail to initialize xservice channel to server "
              << xservice_addr;
    } else {
      LOG(ERROR) << "Fail to initialize xservice channel to server "
                 << xservice_addr;
    }
    return false;
  }

  xservice_channels_[xservice_addr] = std::move(channel);
  xservice_stubs_[xservice_addr] =
      std::make_unique<xllm_service::proto::XllmRpcService_Stub>(
          xservice_channels_[xservice_addr].get());

  LOG(INFO) << "Successfully connected to xservice: " << xservice_addr;
  return true;
}

bool XServiceClient::with_master_stub(
    const std::function<void(xllm_service::proto::XllmRpcService_Stub*)>& fn,
    std::string* master_addr,
    bool quiet) {
  if (master_addr == nullptr) {
    return false;
  }

  auto run_with_current_master_stub = [&](bool* has_master_addr) -> bool {
    std::shared_ptr<brpc::Channel> channel;
    {
      std::shared_lock<std::shared_mutex> lock(mutex_);
      *master_addr = master_xservice_addr_;
      const auto it = xservice_channels_.find(*master_addr);
      if (it != xservice_channels_.end()) {
        channel = it->second;
      }
    }
    *has_master_addr = !master_addr->empty();
    if (!*has_master_addr) {
      if (quiet) {
        VLOG(1) << "Master xservice address is empty";
      } else {
        LOG(ERROR) << "Master xservice address is empty";
      }
      return false;
    }

    if (channel == nullptr) {
      return false;
    }

    // Let the route change while an RPC to the previous master is in flight.
    xllm_service::proto::XllmRpcService_Stub stub(channel.get());
    fn(&stub);
    return true;
  };

  bool has_master_addr = false;
  if (run_with_current_master_stub(&has_master_addr)) {
    return true;
  }
  if (!has_master_addr) {
    return false;
  }

  // try re-connecting once
  if (!connect_to_xservice(*master_addr, quiet)) {
    if (quiet) {
      VLOG(1) << "Failed to connect to master xservice: " << *master_addr;
    } else {
      LOG(ERROR) << "Failed to connect to master xservice: " << *master_addr;
    }
    return false;
  }

  if (run_with_current_master_stub(&has_master_addr)) {
    return true;
  }
  if (!has_master_addr) {
    return false;
  }

  if (quiet) {
    VLOG(1) << "No master stub available for address: " << *master_addr;
  } else {
    LOG(ERROR) << "No master stub available for address: " << *master_addr;
  }
  return false;
}

xllm_service::proto::XllmRpcService_Stub* XServiceClient::find_stub_locked(
    const std::string& xservice_addr) {
  auto it = xservice_stubs_.find(xservice_addr);
  if (it == xservice_stubs_.end() || it->second == nullptr) {
    return nullptr;
  }
  return it->second.get();
}

void XServiceClient::disconnect_xservice(const std::string& xservice_addr) {
  std::unique_lock<std::shared_mutex> lock(mutex_);

  if (xservice_stubs_.erase(xservice_addr) > 0) {
    xservice_channels_.erase(xservice_addr);
    LOG(INFO) << "Disconnected from xservice: " << xservice_addr;

    // if master disconnected，need to update master address
    if (xservice_addr == master_xservice_addr_) {
      LOG(WARNING) << "Master xservice disconnected: " << master_xservice_addr_;
    }
  }
}

void XServiceClient::note_master_failure(const std::string& reason,
                                         const std::string& detail,
                                         uint64_t consecutive_failures) {
  // Admission and incarnation rejections do not imply a stale master.
  // Older Services sent this KV rejection as prose. Keep accepting it
  // until the supported Service versions all emit kNotCurrentMaster.
  static constexpr char kLegacyKvRejection[] =
      "KV events are accepted only by the current master";
  const bool rejected = reason == "REMOTE_REJECTED";
  if (rejected && detail != kNotCurrentMaster && detail != kLegacyKvRejection) {
    return;
  }
  if (!rejected && consecutive_failures < 3) {
    return;
  }
  std::lock_guard<std::mutex> lock(kv_event_wait_mutex_);
  master_refresh_reason_ = rejected ? kNotCurrentMaster : reason;
  master_cv_.notify_one();
}

void XServiceClient::start_master_watch(int64_t snapshot_revision) {
  etcd_client_->watch_master(
      master_service_key_, snapshot_revision + 1, [this](bool disconnected) {
        std::lock_guard<std::mutex> lock(kv_event_wait_mutex_);
        if (disconnected) {
          master_disconnected_ = true;
        } else {
          master_event_ = true;
        }
        master_cv_.notify_one();
      });
  VLOG(1) << "master_watch from_revision=" << snapshot_revision + 1;
}

bool XServiceClient::refresh_master(const std::string& trigger,
                                    bool rebuild,
                                    bool* changed) {
  std::string address;
  int64_t revision = 0;
  const auto status = etcd_client_->get_master_service(
      master_service_key_, &address, &revision);
  if (status == EtcdLookupStatus::kError || exited_.load()) {
    return false;
  }
  if (status == EtcdLookupStatus::kFound && !connect_to_xservice(address)) {
    return false;
  }
  {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    *changed = address != master_xservice_addr_;

    if (*changed) {
      LOG(INFO) << "master_refresh trigger=" << trigger
                << " revision=" << revision
                << " previous=" << master_xservice_addr_
                << " current=" << address;
      master_xservice_addr_ = address;
    }
  }
  if (!*changed) {
    VLOG(2) << "master_refresh trigger=" << trigger << " revision=" << revision
            << " outcome=UNCHANGED";
  }
  if (rebuild) {
    LOG(INFO) << "master_watch outcome=REBUILD from_revision=" << revision + 1;
    start_master_watch(revision);
  }
  return true;
}

void XServiceClient::reconcile_master_loop(std::chrono::milliseconds interval) {
  using Clock = std::chrono::steady_clock;
  using namespace std::chrono_literals;
  const BoundedRetryBackoff backoff({1s, 30s});
  auto periodic = Clock::now() + interval;
  auto allowed = Clock::now();
  uint32_t failures = 0;
  // A failed lookup must retain the watch fence without bypassing backoff.
  bool watch_pending = false;
  std::unique_lock<std::mutex> lock(kv_event_wait_mutex_);
  while (!exited_.load()) {
    const bool pending =
        master_disconnected_ || !master_refresh_reason_.empty();
    const auto deadline = pending ? std::min(allowed, periodic) : periodic;
    // Real key changes bypass the failure cooldown, including the PUT that
    // follows a temporary election gap. Periodic reads survive silent loss.
    if (!master_event_ && Clock::now() < deadline) {
      master_cv_.wait_until(lock, deadline);
      continue;
    }
    const bool rebuild = std::exchange(master_disconnected_, false);
    const bool event = std::exchange(master_event_, false);
    std::string trigger = std::exchange(master_refresh_reason_, "");
    watch_pending |= event;
    const bool periodic_refresh = !event && !rebuild && trigger.empty();
    if (event || rebuild) {
      trigger = rebuild ? "REBUILD" : "WATCH";
    } else if (periodic_refresh) {
      trigger = "PERIODIC";
    }
    lock.unlock();
    bool changed = false;
    const bool ok = refresh_master(trigger, rebuild, &changed);
    lock.lock();
    const auto now = Clock::now();
    periodic = now + interval;
    if (!ok) {
      master_disconnected_ |= rebuild;
      master_refresh_reason_ = "RETRY";
    }
    if (ok && (changed || watch_pending || periodic_refresh)) {
      failures = 0;
      allowed = now;
    } else {
      allowed = now + backoff.delay(++failures).value_or(30s);
    }
    if (ok) {
      watch_pending = false;
    }
  }
}

bool XServiceClient::sync_service_members(bool rebuild) {
  EtcdPrefixSnapshot snapshot;
  const auto started = std::chrono::steady_clock::now();
  if (!etcd_client_->get_prefix_snapshot(xservices_key_prefix_, &snapshot) ||
      exited_.load()) {
    return false;
  }
  std::unordered_map<std::string, int64_t> live;
  for (const auto& entry : snapshot.entries) {
    // The default Router prefix also contains the master identity.
    if (entry.key == master_service_key_) {
      continue;
    }
    if (entry.key != xservices_key_prefix_ + entry.value ||
        !check_instance_name(entry.value)) {
      LOG_EVERY_N(WARNING, 100)
          << "service_member_sync outcome=INVALID_REGISTRATION prefix="
          << xservices_key_prefix_ << " revision=" << snapshot.revision
          << " mod_revision=" << entry.mod_revision;
      continue;
    }
    live.emplace(entry.value, entry.mod_revision);
    if (!connect_to_xservice(entry.value, /*quiet=*/true)) {
      LOG_EVERY_N(WARNING, 10)
          << "service_member_connect outcome=FAILED peer=" << entry.value;
    }
  }
  std::vector<std::string> removed;
  {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    for (const auto& [peer, revision] : service_members_) {
      // A membership DELETE has no authority to revoke the master channel
      // or a channel created solely for a request's explicit return address.
      if (peer != master_xservice_addr_ && !live.contains(peer)) {
        xservice_stubs_.erase(peer);
        if (xservice_channels_.erase(peer) != 0) {
          removed.push_back(peer);
        }
      }
    }
    service_members_.swap(live);
    // Allow two missed 30-33s refreshes. Watch traffic cannot extend this TTL.
    service_members_valid_until_ = started + std::chrono::seconds(90);
  }
  for (const auto& peer : removed) {
    VLOG(1) << "service_member_sync outcome=REMOVED peer=" << peer
            << " revision=" << snapshot.revision;
  }
  if (rebuild) {
    etcd_client_->watch_prefix(
        xservices_key_prefix_,
        snapshot.revision + 1,
        [this](const EtcdWatchEvent&) {
          std::lock_guard<std::mutex> lock(kv_event_wait_mutex_);
          member_changed_ = true;
          member_cv_.notify_one();
        },
        [this] {
          std::lock_guard<std::mutex> lock(kv_event_wait_mutex_);
          member_disconnected_ = true;
          member_cv_.notify_one();
        });
    LOG(INFO) << "service_member_watch outcome=INSTALLED from_revision="
              << snapshot.revision + 1
              << " members=" << service_members_.size();
  }
  return true;
}

void XServiceClient::reconcile_service_members(
    std::chrono::milliseconds interval) {
  using Clock = std::chrono::steady_clock;
  using namespace std::chrono_literals;
  auto due = Clock::now() + interval;
  auto allowed = Clock::now();
  std::unique_lock<std::mutex> lock(kv_event_wait_mutex_);
  while (!exited_.load()) {
    const bool pending = member_changed_ || member_disconnected_;
    const auto deadline = pending ? allowed : due;
    if (Clock::now() < deadline) {
      member_cv_.wait_until(lock, deadline);
      continue;
    }
    const bool rebuild = std::exchange(member_disconnected_, false);
    member_changed_ = false;
    lock.unlock();
    const bool ok = sync_service_members(rebuild);
    lock.lock();
    if (!ok) {
      member_disconnected_ |= rebuild;
      member_changed_ = true;
    }
    // Coalesce bursts of membership changes and pace failed opens, even
    // when the server accepts a new stream and immediately closes it.
    const auto now = Clock::now();
    allowed = now + (rebuild || !ok ? 1s : 100ms);
    due = now + interval;
  }
}

void XServiceClient::handle_prefill_instance_event(
    const std::string& key_prefix,
    bool is_put,
    const std::string& raw_key,
    const std::string& payload,
    const std::string& prev_raw_key,
    const std::string& prev_payload,
    uint64_t prefix_len,
    int64_t event_revision) {
  if (exited_.load()) {
    return;
  }
  std::string logical_key;
  std::string effective_payload;
  if (is_put) {
    if (raw_key.size() >= prefix_len) {
      logical_key = raw_key.substr(prefix_len);
    }
    effective_payload = payload;
  } else {
    if (!prev_raw_key.empty() && prev_raw_key.size() >= prefix_len) {
      logical_key = prev_raw_key.substr(prefix_len);
    } else if (!raw_key.empty() && raw_key.size() >= prefix_len) {
      logical_key = raw_key.substr(prefix_len);
    }
    effective_payload = !prev_payload.empty() ? prev_payload : payload;
  }

  std::string instance_name;
  if (!logical_key.empty() && logical_key.rfind(key_prefix, 0) == 0) {
    instance_name = logical_key.substr(key_prefix.size());
  }
  std::string incarnation_id;
  parse_prefill_registration_json(
      effective_payload, &instance_name, &incarnation_id);
  if (instance_name.empty()) {
    return;
  }

  if (is_put) {
    notify_prefill_instance_up(instance_name, incarnation_id, event_revision);
  } else {
    notify_prefill_instance_down(instance_name, incarnation_id, event_revision);
  }
}

void XServiceClient::notify_prefill_instance_up(
    const std::string& instance_name,
    const std::string& incarnation_id,
    int64_t registration_revision,
    bool seed_only) {
  if (instance_name.empty() || exited_.load()) {
    return;
  }
  std::lock_guard<std::mutex> lock(scheduler_mutex_);
  if (scheduler_ != nullptr) {
    scheduler_->on_prefill_instance_up(
        instance_name, incarnation_id, registration_revision, seed_only);
  }
}

void XServiceClient::notify_prefill_instance_down(
    const std::string& instance_name,
    const std::string& incarnation_id,
    int64_t revision) {
  if (instance_name.empty() || exited_.load()) {
    return;
  }
  std::lock_guard<std::mutex> lock(scheduler_mutex_);
  if (scheduler_ != nullptr) {
    scheduler_->on_prefill_instance_down(
        instance_name, incarnation_id, revision);
  }
}

void XServiceClient::notify_reconcile_prefill_instances(
    const std::unordered_map<std::string, PrefillRegistration>& live_peers,
    int64_t snapshot_revision) {
  if (exited_.load()) {
    return;
  }
  std::lock_guard<std::mutex> lock(scheduler_mutex_);
  if (scheduler_ != nullptr) {
    scheduler_->reconcile_prefill_instances(live_peers, snapshot_revision);
  }
}

}  // namespace xllm
