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

#include "core/distributed_runtime/disagg_pd_service_impl.h"

#include <glog/logging.h>

#include <chrono>
#include <sstream>
#include <unordered_set>
#include <utility>

#include "common/global_flags.h"
#include "common/types.h"
#include "core/common/metrics.h"
#include "core/common/rate_limiter.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/constraint/builtin_json_machine.h"
#include "core/framework/constraint/json_object_grammar.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/framework/observability/request_observation_collector.h"
#include "core/framework/request/request_params.h"
#include "core/framework/request/request_speculative_metrics.h"
#include "core/framework/request/request_timing.h"
#include "core/util/log_field.h"
#include "core/util/verbose_trace_logger.h"
#include "distributed_runtime/llm_engine.h"
#include "framework/request/request_output.h"
#include "parser/detector_registry.h"
#include "scheduler/decode_admission.h"
#include "scheduler/disagg_pd_scheduler.h"
#include "util/scope_guard.h"
#include "util/utils.h"

namespace xllm {

namespace {

// Use the authoritative per-item reply. Internal failures share status 500
// on the wire, but the caller supplies the local stage that failed.
std::pair<const char*, const char*> reservation_observation_result(
    int32_t status,
    const char* internal_failure) {
  switch (status) {
    case 200:
      return {"succeeded", "none"};
    case kDecodeBusyStatusCode:
      return {"rejected", "decode_capacity"};
    case kDecodeAddNewPromptTooLongStatusCode:
      return {"rejected", "prompt_capacity"};
    case kDecodeInvalidRequestStatusCode:
      return {"rejected", "invalid_request"};
    case kDecodeConstraintRejectedStatusCode:
      return {"rejected", "constraint"};
    default:
      return {"failed", internal_failure};
  }
}

}  // namespace

DisaggPDServiceImpl::DisaggPDServiceImpl(DisaggPDScheduler* scheduler,
                                         Engine* engine,
                                         RateLimiter* rate_limiter)
    : scheduler_(scheduler), engine_(engine), rate_limiter_(rate_limiter) {
  CHECK(rate_limiter_ != nullptr);
  xservice_client_ = XServiceClient::get_instance();
  if (!xservice_client_->initialize_done()) {
    LOG(FATAL) << "XServiceClient not init.";
    return;
  }
}

std::shared_ptr<const JsonObjectGrammar>
DisaggPDServiceImpl::get_json_object_grammar(bool reasoning_enabled,
                                             std::optional<int32_t> budget,
                                             std::string* error) {
  std::lock_guard<std::mutex> lock(json_object_grammar_mutex_);
  const int32_t effective_budget =
      reasoning_enabled
          ? budget.value_or(
                ServiceConfig::get_instance().json_object_reasoning_budget())
          : 0;
  std::shared_ptr<const JsonObjectGrammar>& grammar =
      reasoning_enabled ? json_reasoning_grammars_[effective_budget]
                        : json_object_grammar_;
  if (grammar == nullptr) {
    grammar = JsonObjectGrammar::create_from_tokenizer(
        *engine_->tokenizer(),
        engine_->model_args().eos_token_id(),
        engine_->model_args().stop_token_ids(),
        engine_->model_args().vocab_size(),
        reasoning_enabled,
        error,
        // Decode rebuilds the exact constraint prefill admitted: the migrated
        // budget wins; a legacy prefill (field unset) falls back to this
        // instance's flag, matching the pre-447 behaviour.
        effective_budget);
  }
  return grammar;
}

DisaggPDServiceImpl::RequestBuildResult DisaggPDServiceImpl::generate_request(
    const proto::DisaggRequest& req) {
  // best_of > 1 in disaggregated PD requires prefix cache on the decode
  // instance: only the first sequence's KV is pulled from prefill, and
  // the remaining best_of-1 sequences are expanded locally and reuse the
  // first sequence's prompt KV via prefix cache.
  const auto* pool =
      engine_ == nullptr ? nullptr : engine_->block_manager_pool();
  const bool can_share_prompt =
      ::xllm::KVCacheConfig::get_instance().enable_prefix_cache() &&
      (pool == nullptr || (pool->options().enable_prefix_cache() &&
                           !pool->options().has_block_pool(BlockType::LINEAR)));
  if (req.best_of() > 1 && !can_share_prompt) {
    LOG(ERROR) << "best_of > 1 in disaggregated PD mode requires "
               << "shareable prompt state on the decode instance, "
               << "request_id=" << req.req_id()
               << ", best_of=" << req.best_of();
    // Ordinary configuration failures retain main's retryable status. Query
    // admission is a permanent contract violation, even with a grammar present.
    if (!req.logprob_token_ids().empty()) {
      return {nullptr,
              Status::invalid_parameter("logprob_token_ids requires best_of<=1",
                                        "best_of")};
    }
    return {
        nullptr,
        {StatusCode::UNKNOWN,
         "best_of > 1 requires shareable prompt state on the decode instance"}};
  }

  if (!req.logprob_token_ids().empty()) {
    // Validate before copying or allocating query tensors on the decode side.
    // Prefill validation cannot establish the local vocabulary or MTP settings.
    if (const auto error = query_token_ids_error(req.logprob_token_ids())) {
      LOG(ERROR) << "Invalid decode-side query request, request_id="
                 << req.req_id() << ": " << *error;
      return {nullptr, Status::invalid_parameter(*error, "logprob_token_ids")};
    }
    if (const auto error = query_request_error(
            req.stream(), req.max_tokens(), req.n(), req.best_of())) {
      LOG(ERROR) << "Invalid decode-side query request, request_id="
                 << req.req_id() << ", param=" << error->first << ": "
                 << error->second;
      return {nullptr, Status::invalid_parameter(error->second, error->first)};
    }
    if (const auto error = query_vocab_error(
            req.logprob_token_ids(), engine_->model_args().vocab_size())) {
      LOG(ERROR) << "Invalid decode-side query request, request_id="
                 << req.req_id() << ": " << *error;
      return {nullptr, Status::invalid_parameter(*error, "logprob_token_ids")};
    }
    if (const auto error = query_capability_error(
            req.logprob_token_ids(), scheduler_->num_speculative_tokens())) {
      // Reject permanently to avoid retrying the same incompatible instance.
      LOG(ERROR) << "Invalid decode-side query request, request_id="
                 << req.req_id() << ": " << *error;
      return {nullptr, Status::invalid_parameter(*error, "logprob_token_ids")};
    }
  }

  std::string prompt = req.prompt();
  std::vector<int> prompt_tokens(req.prompt_tokens().begin(),
                                 req.prompt_tokens().end());

  RequestSamplingParam sampling_param;
  sampling_param.frequency_penalty = req.frequency_penalty();
  sampling_param.presence_penalty = req.presence_penalty();
  sampling_param.repetition_penalty = req.repetition_penalty();
  sampling_param.temperature = req.temperature();
  sampling_param.top_p = req.top_p();
  sampling_param.top_k = req.top_k();
  sampling_param.logprobs = req.logprobs();
  sampling_param.top_logprobs = req.top_logprobs();
  sampling_param.logprob_token_ids.assign(req.logprob_token_ids().begin(),
                                          req.logprob_token_ids().end());
  sampling_param.is_embeddings = req.is_embeddings();
  sampling_param.json_object = req.json_object();
  const bool json_object = sampling_param.json_object;

  SchedulerParam scheduler_param;
  scheduler_param.offline = req.offline();
  scheduler_param.priority = static_cast<xllm::RequestPriority>(req.priority());
  if (!req.offline()) {
    scheduler_param.ttft_slo_ms = req.ttft_slo_ms();
    scheduler_param.tpot_slo_ms = req.tpot_slo_ms();
    scheduler_param.ttlt_slo_ms = req.ttlt_slo_ms();
    scheduler_param.tpot_priority_weight = req.tpot_priority_weight();
    scheduler_param.ttft_priority_weight = req.ttft_priority_weight();
    scheduler_param.ttlt_priority_weight = req.ttlt_priority_weight();
    scheduler_param.priority_weight = req.priority_weight();
  }

  std::unordered_set<int32_t> stop_tokens;
  for (auto& stop_token_id : req.stop_token_ids()) {
    stop_tokens.insert(stop_token_id);
  }
  std::vector<std::vector<int32_t>> stop_sequences;
  for (auto& stop_sequence : req.stop_sequences()) {
    auto stop_seq_tokens = std::vector<int32_t>(
        stop_sequence.seq_tokens().begin(), stop_sequence.seq_tokens().end());
    stop_sequences.push_back(std::move(stop_seq_tokens));
  }
  StoppingChecker stopping_checker(req.max_tokens(),
                                   req.max_context_len(),
                                   req.eos_token_id(),
                                   req.ignore_eos(),
                                   std::move(stop_tokens),
                                   std::move(stop_sequences));

  // Requests can outlive the registry-owned RPC service during shutdown.
  // The master keeps the client and its channels alive until responses drain.
  auto output_callback = [xservice_client = xservice_client_](
                             const RequestOutput& output) -> bool {
    // response to xllm service to avoid the redirect cost.
    if (xservice_client == nullptr) {
      return false;
    }
    auto return_status = xservice_client->generations({output});
    CHECK_EQ(return_status.size(), 1)
        << "return size of generations is not equal to 1";
    return return_status[0];
  };

  auto batch_output_callback = [xservice_client = xservice_client_](
                                   const std::vector<RequestOutput>& outputs) {
    // response to xllm service to avoid the redirect cost.
    if (xservice_client == nullptr) {
      return std::vector<bool>(outputs.size(), false);
    }
    return xservice_client->generations(outputs);
  };

  RequestState req_state(std::move(prompt),
                         std::move(prompt_tokens),
                         std::move(sampling_param),
                         std::move(scheduler_param),
                         std::move(stopping_checker),
                         req.seq_capacity(),
                         req.n(),
                         req.best_of(),
                         req.logprobs(),
                         req.stream(),
                         req.echo(),
                         req.skip_special_tokens(),
                         scheduler_->enable_schedule_overlap(),
                         output_callback,
                         batch_output_callback);
  if (req.has_mm_data()) {
    auto metadata = proto_to_mmdata_entry(req.mm_data());
    if (!metadata) {
      LOG(ERROR) << "Invalid VLM PD metadata, request_id=" << req.req_id();
      return {nullptr, {StatusCode::UNKNOWN, "Invalid VLM PD metadata"}};
    }
    req_state.mm_data = std::move(*metadata);
    req_state.multimodal_metadata_only = true;
  }
  // Decode owns speculative verify in a P/D pair. Prefill only migrates KV,
  // so it cannot carry verify-round observations; recreate the response
  // collector here using Decode's local speculative configuration.
  req_state.speculative_metrics = make_speculative_metrics(
      req_state.n, req_state.best_of, req_state.sampling_param.beam_width);
  req_state.include_stop_str_in_output = req.include_stop_str_in_output();
  // New Prefill instances carry the Engine-owned terminal usage decision. A
  // missing field means an older sender; keep the decision unknown so it stays
  // absent on Decode's response wire and Service can fall back to the original
  // client stream_options instead of treating unknown as false.
  if (req.has_publish_usage()) {
    req_state.publish_usage = req.publish_usage();
  }

  if (json_object && req.grammar_source().empty()) {
    if (!ServiceConfig::get_instance().enable_json_object_output()) {
      // A true json_object flag proves prefill admitted this request with a
      // builtin constraint. Dropping that constraint on decode would change
      // the request's output contract, so reject it permanently instead of
      // generating unconstrained text. Requests originally admitted with the
      // flag disabled carry json_object=false and skip this branch.
      LOG(ERROR) << "Migrated builtin json_object constraint requires "
                    "enable_json_object_output=true on the decode instance"
                 << ", request_id=" << req.req_id();
      return {nullptr,
              Status::invalid_parameter(
                  "Cannot restore the forwarded json_object constraint",
                  "grammar_source")};
    } else {
      std::string grammar_error;
      req_state.json_object_grammar = get_json_object_grammar(
          req.json_reasoning_enabled(),
          req.has_json_object_reasoning_budget()
              ? std::optional<int32_t>(req.json_object_reasoning_budget())
              : std::nullopt,
          &grammar_error);
      if (req_state.json_object_grammar == nullptr) {
        LOG(ERROR) << "Failed to initialize json_object constraint: "
                   << grammar_error << ", request_id=" << req.req_id();
        // Deterministic for a given tokenizer: retrying the same decode
        // instance cannot succeed, so this is a permanent rejection rather
        // than a retryable failure.
        return {nullptr,
                Status::invalid_parameter(
                    "Cannot restore the forwarded json_object constraint",
                    "grammar_source")};
      }
      req_state.json_reasoning_enabled = req.json_reasoning_enabled();
      req_state.constraint_machine =
          wrap_builtin_machine(req_state.json_object_grammar);
    }
  }

  // The allocation request precedes prefill's first sampled token. Rebuild
  // the same grammar before that token arrives and is committed on decode.
  if (!req.grammar_source().empty()) {
#if defined(USE_XGRAMMAR)
    const ServiceConfig& service_config = ServiceConfig::get_instance();
    if ((!service_config.use_xgrammar() &&
         !service_config.use_auto_structured_output()) ||
        !service_config.xgrammar_unavailable_reason().empty()) {
      LOG(ERROR) << "Migrated xgrammar constraint is unavailable on this "
                    "decode instance: "
                 << (service_config.xgrammar_unavailable_reason().empty()
                         ? "structured_output_backend=builtin"
                         : service_config.xgrammar_unavailable_reason())
                 << ", request_id=" << req.req_id();
      return {nullptr,
              Status::invalid_parameter(
                  "Cannot restore the forwarded xgrammar constraint",
                  "grammar_source")};
    }
    XGrammarMachineCache* cache = nullptr;
    {
      // Admission RPCs may run concurrently; never replace a published cache.
      std::lock_guard<std::mutex> lock(json_object_grammar_mutex_);
      if (xgrammar_machines_ == nullptr) {
        xgrammar_machines_ = std::make_unique<XGrammarMachineCache>(
            *engine_->tokenizer(), engine_->model_args());
      }
      cache = xgrammar_machines_.get();
    }
    GrammarSpec spec;
    spec.type = static_cast<GrammarSpec::Type>(req.grammar_type());
    spec.source = req.grammar_source();
    spec.strict = req.grammar_strict();
    std::string grammar_error;
    std::shared_ptr<XGrammarConstraintMachine> machine =
        cache->get(spec, grammar_error);
    if (machine == nullptr) {
      LOG(ERROR) << "Failed to rebuild xgrammar constraint: " << grammar_error
                 << ", request_id=" << req.req_id();
      return {nullptr,
              Status::invalid_parameter(
                  "Cannot restore the forwarded xgrammar constraint",
                  "grammar_source")};
    }
    req_state.xgrammar_spec = std::move(spec);
    req_state.constraint_machine = machine;
    // The per-sequence matcher construction reads the compiled grammar;
    // expose it from the machine-wrapped grammar.
    req_state.xgrammar_constraint = machine->grammar();
#else
    // A build without xgrammar must not silently discard the incoming spec.
    LOG(ERROR) << "Migrated constraint requires a build with USE_XGRAMMAR"
               << ", request_id=" << req.req_id();
    return {nullptr,
            Status::invalid_parameter(
                "Migrated constraint requires a build with USE_XGRAMMAR",
                "grammar_source")};
#endif
  }

  // Split reasoning/body contract reconstruction: the engine owns the decision
  // on both sides, so decode re-derives it from the rebuilt XGrammar
  // constraint and the request-level thinking phase prefill forwarded. The
  // builtin json_object grammar never splits, and the contract is published
  // only when this instance can honor it locally.
  const std::string* marker = DetectorRegistry::get_instance().think_end_token(
      ModelConfig::get_instance().reasoning_parser());
  if (split_reasoning_body_available(req_state.xgrammar_constraint != nullptr,
                                     req.json_reasoning_enabled(),
                                     marker)) {
    req_state.split_reasoning_body = true;
    // Same marker source the prefill factory composed the thinking grammar
    // with; publication waits until it is present on this instance too.
    req_state.split_reasoning_end_marker = *marker;
  } else if (!req_state.xgrammar_constraint && req.json_reasoning_enabled() &&
             req_state.skip_special_tokens && marker != nullptr &&
             engine_->tokenizer()->reasoning_end_token_id(*marker)) {
    req_state.split_reasoning_end_marker = *marker;
  } else if (req_state.xgrammar_constraint != nullptr &&
             req.json_reasoning_enabled()) {
    // Prefill admitted the thinking phase only with a marker, so a null marker
    // here means the two instances disagree on --reasoning_parser. Publishing
    // SPLIT would promise a reasoning channel this instance cannot produce: an
    // empty marker makes the splitter body-only, so the end marker would leak
    // into the body while reasoning_content stayed empty. Fail closed to the
    // legacy single-text contract instead and make the drift observable.
    LOG(WARNING) << "Decode cannot honor the split reasoning/body contract: no "
                    "thinking-end marker for reasoning_parser="
                 << ModelConfig::get_instance().reasoning_parser()
                 << ", request_id=" << req.req_id()
                 << "; falling back to the legacy single-text contract";
  }

  req_state.pd_reservation_id = req.reservation_id();
  req_state.pd_probe_timeout_ms = req.pd_probe_timeout_ms();
  std::optional<proto::RequestObservationContext> observation_context;
  if (req.has_observation_context()) {
    observation_context = req.observation_context();
  }
  auto new_request = std::make_shared<Request>(
      req.req_id(),
      req.x_request_id(),
      req.x_request_time(),
      std::move(req_state),
      req.service_req_id(),
      req.source_xservice_addr(),
      /*rate_limiter=*/nullptr,
      RequestObservationCollector::resolve(std::move(observation_context),
                                           /*controller=*/nullptr));

  // add one sequence, rest will be added by scheduler
  if (req.request_token_accounting()) {
    new_request->enable_forwarded_token_output();
  }
  return {std::move(new_request), Status{StatusCode::OK}};
}

void DisaggPDServiceImpl::cancel_request(
    const proto::CancelRequestRequest* request,
    proto::CancelRequestResponse* response) {
  response->set_result(scheduler_->cancel_request(*request));
}

void DisaggPDServiceImpl::release_reservation(
    const proto::ReleaseReservationRequest* request,
    proto::ReleaseReservationResponse* response) {
  using Reply = proto::ReleaseReservationResponse;
  // A successful result belongs to this exact RPC. Verify the target before
  // touching the reservation, including on idempotent ACK retries.
  if (request->req_id().empty() || request->reservation_id().empty() ||
      !XServiceClient::get_instance()->matches_cleanup_incarnation(
          request->decode_incarnation())) {
    response->set_result(Reply::UNKNOWN);
    return;
  }
  if (request->acknowledge_lease_proof()) {
    if (!request->unsafe()) {
      response->set_result(Reply::UNKNOWN);
      return;
    }
    scheduler_->acknowledge_lease_proof(request->req_id(),
                                        request->reservation_id());
    response->set_result(Reply::LEASE_PROOF_ACKNOWLEDGED);
    return;
  }
  bool unsafe_leased = false;
  bool retired = false;
  const bool released =
      scheduler_->release_reservation(request->req_id(),
                                      request->reservation_id(),
                                      request->unsafe(),
                                      &unsafe_leased,
                                      &retired,
                                      /*retain_proof=*/request->unsafe());
  response->set_unsafe_leased(unsafe_leased);
  response->set_result(released  ? Reply::RELEASED
                       : retired ? Reply::ALREADY_RETIRED
                                 : Reply::NOT_WAITING);
}

void DisaggPDServiceImpl::decode_recv_new_requests(
    const proto::DisaggRequests* request,
    proto::DisaggResponses* response) {
  // Reject the entire envelope before touching either owner's reservations.
  const auto& expected = request->expected_decode_incarnation();
  if (!expected.empty() &&
      !XServiceClient::get_instance()->accepts_pd_reservation(expected)) {
    LOG_EVERY_N(WARNING, 100)
        << "Rejected Decode reservation for inactive or replaced target="
        << expected << " requests=" << request->reqs_size();
    for (const auto& req : request->reqs()) {
      auto* reply = response->add_resps();
      reply->set_req_id(req.req_id());
      reply->set_status_code(kDecodeIncarnationMismatchStatusCode);
    }
    return;
  }
  // Verify Prefill incarnation/revision before trying KV admission so a
  // restarted Prefill reclaims stale reservations even when the departed
  // process filled Decode's KV pool, and stale incarnations fail before
  // allocating blocks.
  const bool prefill_allowed = request->reqs_size() == 0 ||
                               scheduler_->prepare_prefill_reservation(
                                   request->prefill_name(),
                                   request->prefill_incarnation_id(),
                                   request->prefill_registration_revision());
  for (auto& req : request->reqs()) {
    const auto started = RequestTiming::Clock::now();
    auto resp = response->add_resps();
    const char* internal_failure = "request_rebuild";
    // Log the result of each reservation item, including early failures. The
    // outer RPC ID is shared with Prefill's send-side observation.
    ScopeGuard reservation_observation([&] {
      const auto elapsed = RequestTiming::Clock::now() - started;
      const int64_t elapsed_us =
          std::chrono::duration_cast<std::chrono::microseconds>(elapsed)
              .count();
      const auto [outcome, reason] =
          reservation_observation_result(resp->status_code(), internal_failure);
      observe_pd_handoff_latency("decode_reservation", elapsed_us);
      record_pd_handoff_result("decode_reservation", outcome, reason);
      VLOG(1) << "event=pd_handoff phase=decode_reservation result=" << outcome
              << " reason=" << reason << " elapsed_us=" << elapsed_us
              << " request_id=" << req.req_id() << " request_uid="
              << req.observation_context().correlation().request_uid()
              << " reservation_id=" << req.reservation_id()
              << " rpc_attempt_id=" << request->rpc_context().rpc_attempt_id()
              << " peer=" << request->prefill_name();
    });
    resp->set_req_id(req.req_id());
    // The old owner is still registered to finish accepted requests. A
    // new reservation refused here has acquired neither a slot nor KV.
    if (scheduler_->draining_requests()) {
      resp->set_status_code(kDecodeBusyStatusCode);
      continue;
    }
    if (!prefill_allowed) {
      internal_failure = "reservation_rejected";
      LOG(WARNING) << "Rejecting Decode reservation before admission for "
                      "stale or unverified Prefill incarnation, request_id="
                   << req.req_id() << ", prefill=" << request->prefill_name()
                   << ", incarnation_id=" << request->prefill_incarnation_id()
                   << ", revision=" << request->prefill_registration_revision();
      resp->set_status_code(500);
      continue;
    }

    auto result = generate_request(req);
    if (!result.status.ok()) {
      // Invalid arguments are not retryable; other construction failures
      // retain the existing 500 semantics.
      int code = 500;
      if (result.status.code() == StatusCode::INVALID_ARGUMENT) {
        code = result.status.param() == "grammar_source"
                   ? kDecodeConstraintRejectedStatusCode
                   : kDecodeInvalidRequestStatusCode;
      }
      resp->set_status_code(code);
      continue;
    }
    auto new_request = std::move(result.request);
    // Rebuilt requests have no API-owned slot. Acquire one before allocating
    // device resources; all later failures and terminal paths release through
    // the Request destructor, including retained unsafe transfer leases.
    if (!new_request->try_acquire_concurrency_slot(*rate_limiter_)) {
      resp->set_status_code(kDecodeBusyStatusCode);
      VLOG(1) << "Decode concurrency admission rejected: request_id="
              << req.req_id() << " reservation_id=" << req.reservation_id()
              << " observed_requests="
              << rate_limiter_->get_num_concurrent_requests()
              << " configured_limit="
              << ServiceConfig::get_instance().max_concurrent_requests();
      continue;
    }

    auto& sequences = new_request->sequences();
    Sequence* sequence = sequences[0].get();
    for (const auto& admitted_sequence : sequences) {
      admitted_sequence->set_cache_allocation_mode(
          CacheAllocationMode::DECODE_RECEIVE);
    }

    const DecodeAdmissionResult admission = scheduler_->try_admit(new_request);
    if (admission != DecodeAdmissionResult::ADMITTED) {
      if (admission == DecodeAdmissionResult::REJECTED) {
        resp->set_status_code(kDecodeAddNewPromptTooLongStatusCode);
      } else {
        // Current cache pressure can be relieved, so Prefill may retry.
        resp->set_status_code(kDecodeBusyStatusCode);
      }
    } else {
      new_request->state().pd_prefill_uid = request->prefill_name();
      new_request->state().pd_prefill_incarnation =
          request->prefill_incarnation_id();
      // Build the immutable response block snapshot while this RPC thread is
      // still the sole owner of `new_request`. Once `decode_schedule()`
      // publishes it to `received_request_map_`, a concurrent watch/release
      // callback may take and `reset()` it on another thread.
      auto dp_rank = sequence->dp_rank();
      resp->set_dp_rank(dp_rank);

      const bool has_swa = !sequence->kv_state().blocks(BlockType::SWA).empty();
      for (const auto& [block_type, blocks] : sequence->kv_state().blocks()) {
        if (blocks.empty() || !is_kv_split_cache_block_type(block_type)) {
          continue;
        }
        proto::KVTransferGroup* group = resp->add_groups();
        group->set_group_id(cache_group_id(block_type));
        const size_t shared_num =
            block_type == BlockType::KV
                ? sequence->kv_state().prefix_cached_blocks(BlockType::KV)
                : 0;
        CHECK_LE(shared_num, blocks.size());
        group->set_remote_shared_num(static_cast<uint32_t>(shared_num));
        // Flat KV omits shared IDs; grouped SWA+KV responses keep full
        // tables.
        const size_t start_idx =
            (block_type == BlockType::KV && !has_swa) ? shared_num : 0;
        group->mutable_ids()->Reserve(blocks.size() - start_idx);
        for (size_t idx = start_idx; idx < blocks.size(); ++idx) {
          const Block& block = blocks[idx];
          const int64_t block_id = block.is_valid() ? block.id() : -1;
          if (!block.is_valid()) {
            CHECK(block_type == BlockType::SWA)
                << "Decode allocated an invalid KV block under a non-SWA "
                   "leaf, "
                << "group_id=" << cache_group_id(block_type);
          }
          group->mutable_ids()->Add(static_cast<uint64_t>(block_id));
        }
      }
      if (has_linear_attention_layers(engine_->model_args())) {
        const int32_t linear_state_id =
            sequence->last_block_id(BlockType::LINEAR);
        CHECK_GE(linear_state_id, 0)
            << "Decode did not allocate a linear-state slot.";
        proto::KVTransferGroup* group = resp->add_groups();
        group->set_group_id(cache_group_id(BlockType::LINEAR));
        group->add_ids(static_cast<uint64_t>(linear_state_id));
      }

      // Publish the reservation only after the response payload is complete.
      bool rejected_for_drain = false;
      if (!scheduler_->decode_schedule(new_request,
                                       request->prefill_name(),
                                       request->prefill_incarnation_id(),
                                       request->prefill_registration_revision(),
                                       &rejected_for_drain)) {
        internal_failure = "reservation_rejected";
        LOG_IF(ERROR, !rejected_for_drain)
            << "Failed to schedule new decode instance request: "
            << req.req_id();
        // The scheduler has already released the unpublished reservation.
        resp->clear_dp_rank();
        resp->clear_groups();
        resp->set_status_code(rejected_for_drain ? kDecodeBusyStatusCode : 500);
        continue;
      }
      resp->set_status_code(200);
    }
  }
}

// TODO: support embedding later, now we only support tokens
void DisaggPDServiceImpl::decode_recv_first_generation(
    const proto::DisaggGenerationsRequests* request,
    proto::Status* response) {
  // TODO: we only support one request generation currently
  for (auto& gen : request->multi_gens()) {
    // Process the first token from the tokens array
    if (gen.tokens().empty()) {
      record_pd_handoff_result(
          "decode_first_generation", "rejected", "missing_token");
      const bool process_log = VLOG_IS_ON(1);
      if (process_log || VerboseTraceLogger::get_instance().enabled()) {
        const auto& ids = gen.observation_context().correlation();
        std::ostringstream line;
        line << "event=pd_handoff phase=decode_first_generation "
                "result=rejected"
             << " reason=missing_token request_id="
             << encode_log_field(gen.req_id())
             << " request_uid=" << encode_log_field(ids.request_uid())
             << " rpc_attempt_id="
             << encode_log_field(request->rpc_context().rpc_attempt_id())
             << " transfer_mode="
             << encode_log_field(gen.kv_cache_transfer_mode());
        if (ids.has_attempt_seq()) {
          line << " attempt_seq=" << ids.attempt_seq();
        }
        const std::string message = line.str();
        LOG_IF(INFO, process_log) << message;
        XLLM_VERBOSE_TRACE() << message;
      }
      response->set_ok(false);
      return;
    }

    const auto& first_token = gen.tokens(0);
    std::vector<int64_t> top_tokens(first_token.top_tokens().begin(),
                                    first_token.top_tokens().end());
    std::vector<float> top_logprobs(first_token.top_logprobs().begin(),
                                    first_token.top_logprobs().end());
    std::vector<uint64_t> cluster_ids(gen.cluster_ids().begin(),
                                      gen.cluster_ids().end());
    std::vector<std::string> addrs(gen.addrs().begin(), gen.addrs().end());
    std::vector<KVTransferMapping> source_mappings;
    source_mappings.reserve(gen.source_groups_size());
    for (const proto::KVTransferGroup& proto_group : gen.source_groups()) {
      KVTransferMapping mapping;
      mapping.group_id = proto_group.group_id();
      mapping.remote_ids.assign(proto_group.ids().begin(),
                                proto_group.ids().end());
      source_mappings.emplace_back(std::move(mapping));
    }
    torch::Tensor mtp_bootstrap_embedding;
    if (gen.has_mtp_bootstrap_embedding()) {
      mtp_bootstrap_embedding =
          util::proto_to_torch(gen.mtp_bootstrap_embedding());
    }

    bool success = scheduler_->decode_recv_first_generation(
        gen.req_id(),
        first_token.token_id(),
        first_token.has_logprob(),
        first_token.logprob(),
        first_token.time_to_first_token_latency_seconds(),
        gen.upstream_elapsed_seconds(),
        std::move(top_tokens),
        std::move(top_logprobs),
        gen.kv_cache_transfer_mode(),
        std::move(cluster_ids),
        std::move(addrs),
        std::move(source_mappings),
        gen.dp_size(),
        gen.dp_rank(),
        first_token.prefill_text_withheld(),
        mtp_bootstrap_embedding,
        gen.num_cached_tokens(),
        gen.has_phase_timing() ? &gen.phase_timing() : nullptr,
        gen.has_mrope_position_delta()
            ? std::optional<int32_t>(gen.mrope_position_delta())
            : std::nullopt,
        gen.has_confirmed_upstream_output_tokens()
            ? std::optional<uint64_t>(gen.confirmed_upstream_output_tokens())
            : std::nullopt,
        &gen.prefill_engine_trace(),
        request->rpc_context().rpc_attempt_id(),
        gen.has_observation_context() ? &gen.observation_context() : nullptr,
        std::vector<int64_t>(first_token.queried_token_ids().begin(),
                             first_token.queried_token_ids().end()),
        std::vector<float>(first_token.queried_token_logprobs().begin(),
                           first_token.queried_token_logprobs().end()));
    if (!success) {
      response->set_ok(false);
      return;
    }
  }

  response->set_ok(true);
}

void DisaggPDServiceImpl::link_instance_async(
    const proto::InstanceClusterInfo& request,
    std::function<void(bool)> complete) {
  const auto& target = request.expected_decode_incarnation();
  if (!target.empty() &&
      !XServiceClient::get_instance()->accepts_pd_reservation(target)) {
    complete(false);
    return;
  }
  scheduler_->link_instance_async(request, std::move(complete));
}

void DisaggPDServiceImpl::link_instance(
    const proto::InstanceClusterInfo* request,
    proto::Status* response) {
  response->set_ok(scheduler_->link_instance(*request));
}

bool DisaggPDServiceImpl::retire_link(const proto::InstanceClusterInfo& request,
                                      std::string* reason) {
  const auto& target = request.expected_decode_incarnation();
  // A withdrawn D may finish its own drains but cannot admit new work.
  if (!XServiceClient::get_instance()->matches_cleanup_incarnation(target)) {
    if (reason) {
      *reason = "decode-registration-mismatch";
    }
    return false;
  }
  return scheduler_->retire_link(request, reason);
}

void DisaggPDServiceImpl::unlink_instance(
    const proto::InstanceClusterInfo* request,
    proto::Status* response) {
  // Extract parameters from proto request
  std::vector<uint64_t> cluster_ids(request->cluster_ids().begin(),
                                    request->cluster_ids().end());
  std::vector<std::string> addrs(request->addrs().begin(),
                                 request->addrs().end());
  std::vector<uint16_t> ports(request->ports().begin(), request->ports().end());
  int32_t dp_size = request->dp_size();
  int32_t kv_split_size = request->kv_split_size();

  // Call scheduler's unlink_instance method
  bool success = scheduler_->unlink_instance(request->instance_name(),
                                             cluster_ids,
                                             addrs,
                                             ports,
                                             dp_size,
                                             kv_split_size,
                                             request->incarnation_id(),
                                             request->registration_revision());

  if (!success) {
    LOG(ERROR) << "Failed to unlink instance: " << request->instance_name();
    response->set_ok(false);
    return;
  }

  response->set_ok(true);
}

}  // namespace xllm
