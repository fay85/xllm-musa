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

#include <brpc/closure_guard.h>

#include <glog/logging.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "common/global_flags.h"
#include "common/types.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/sampling/json_object_grammar.h"
#if defined(USE_MUSA)
#include "core/framework/sampling/qwen4_tool_declarations.h"
#endif
#include "distributed_runtime/llm_engine.h"
#include "framework/request/request_output.h"
#include "scheduler/disagg_pd_scheduler.h"
#include "util/utils.h"

namespace xllm {

namespace {

constexpr uint32_t kEnsureLinkContractVersion = 2;

void set_ensure_link_rejection(proto::EnsureLinkDisposition disposition,
                               const std::string& reason,
                               proto::EnsureLinkResult* response) {
  response->set_disposition(disposition);
  response->set_link_generation(0);
  response->set_replayed(false);
  response->set_reason(reason);
}

bool local_decode_matches(const proto::ProviderDescriptor& local,
                          const proto::EnsureLinkSpec& spec) {
  return spec.decode().engine_uid() == local.identity().engine_uid() &&
         spec.decode().incarnation_id() == local.identity().incarnation_id() &&
         spec.decode().provider_id() == local.identity().provider_id();
}

bool supported_transfer_mode(proto::TransferMode mode) {
  return mode == proto::TRANSFER_MODE_PULL ||
         mode == proto::TRANSFER_MODE_LAYERWISE_PUSH;
}

void fill_absent_attempt(const proto::AttemptControlRequest* request,
                         proto::AttemptControlResponse* response) {
  if (response == nullptr) {
    return;
  }
  response->Clear();
  if (request == nullptr || !request->has_key() ||
      request->key().request_uid().empty() ||
      request->key().incarnation_id().empty()) {
    response->set_ok(false);
    response->set_reason(proto::ADMISSION_REASON_INVALID_REQUEST);
    return;
  }
  response->set_ok(true);
  response->set_reason(proto::ADMISSION_REASON_ATTEMPT_NOT_FOUND);
  proto::AttemptStatus* status = response->mutable_status();
  *status->mutable_key() = request->key();
  status->set_state(proto::ATTEMPT_LIFECYCLE_STATE_ABSENT);
  status->set_reason(proto::ADMISSION_REASON_ATTEMPT_NOT_FOUND);
}

}  // namespace
DisaggPDServiceImpl::DisaggPDServiceImpl(DisaggPDScheduler* scheduler,
                                         Engine* engine)
    : scheduler_(scheduler), engine_(engine) {
  xservice_client_ = XServiceClient::get_instance();
  if (!xservice_client_->initialize_done()) {
    LOG(FATAL) << "XServiceClient not init.";
    return;
  }
}

std::shared_ptr<const JsonObjectGrammar>
DisaggPDServiceImpl::get_json_object_grammar(bool reasoning_enabled,
                                             std::string* error) {
  std::lock_guard<std::mutex> lock(json_object_grammar_mutex_);
  std::shared_ptr<const JsonObjectGrammar>& grammar =
      reasoning_enabled ? json_reasoning_grammar_ : json_object_grammar_;
  if (grammar == nullptr) {
    grammar = JsonObjectGrammar::create_from_tokenizer(
        *engine_->tokenizer(),
        engine_->model_args().eos_token_id(),
        engine_->model_args().stop_token_ids(),
        engine_->model_args().vocab_size(),
        reasoning_enabled,
        error);
  }
  return grammar;
}

std::shared_ptr<Request> DisaggPDServiceImpl::generate_request(
    const proto::DisaggRequest& req) {
  // best_of > 1 in disaggregated PD requires prefix cache on the decode
  // instance: only the first sequence's KV is pulled from prefill, and
  // the remaining best_of-1 sequences are expanded locally and reuse the
  // first sequence's prompt KV via prefix cache.
  if (req.best_of() > 1 &&
      !::xllm::KVCacheConfig::get_instance().enable_prefix_cache()) {
    LOG(ERROR) << "best_of > 1 in disaggregated PD mode requires "
               << "prefix caching enabled on the decode instance, "
               << "request_id=" << req.req_id()
               << ", best_of=" << req.best_of();
    return nullptr;
  }

  std::string prompt = req.prompt();
  std::vector<int> prompt_tokens(req.prompt_tokens().begin(),
                                 req.prompt_tokens().end());
  MMData mm_data;
  mm_data.items<MMItemVec>().reserve(
      static_cast<size_t>(req.multimodal_prefix_identities_size()));
  for (const auto& identity : req.multimodal_prefix_identities()) {
    const uint32_t modality = identity.modality();
    const bool valid_modality =
        modality == MMType::IMAGE || modality == MMType::VIDEO ||
        modality == MMType::AUDIO || modality == MMType::EMBEDDING;
    const int64_t end =
        static_cast<int64_t>(identity.token_offset()) + identity.token_length();
    if (!valid_modality || identity.token_offset() < 0 ||
        identity.token_length() <= 0 ||
        end > static_cast<int64_t>(prompt_tokens.size()) ||
        identity.content_hash().size() != XXH3_128BITS_HASH_VALUE_LEN) {
      LOG(ERROR) << "Invalid multimodal prefix identity, request_id="
                 << req.req_id();
      return nullptr;
    }
    MMDataItem& item = mm_data.add(static_cast<MMType::Value>(modality));
    auto& state = item.mutable_state();
    state.mutable_token_pos().offset = identity.token_offset();
    state.mutable_token_pos().length = identity.token_length();
    auto& key = state.mutable_schedule_data().key;
    std::memcpy(key.data, identity.content_hash().data(), sizeof(key.data));
  }

  RequestSamplingParam sampling_param;
  sampling_param.frequency_penalty = req.frequency_penalty();
  sampling_param.presence_penalty = req.presence_penalty();
  sampling_param.repetition_penalty = req.repetition_penalty();
  sampling_param.temperature = req.temperature();
  sampling_param.top_p = req.top_p();
  sampling_param.top_k = req.top_k();
  sampling_param.logprobs = req.logprobs();
  sampling_param.top_logprobs = req.top_logprobs();
  sampling_param.is_embeddings = req.is_embeddings();
  sampling_param.json_object = req.json_object();
#if defined(USE_MUSA)
  if (req.has_qwen4_tool_names()) {
    if (engine_->model_args().model_type() != "qwen4_moe" ||
        !qwen4_tools::valid_declarations(req.qwen4_tool_names())) {
      LOG(ERROR) << "Invalid Qwen4 tool declarations, request_id="
                 << req.req_id();
      return nullptr;
    }
    sampling_param.qwen4_tool_names = req.qwen4_tool_names();
  }
#endif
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

  auto output_callback = [this](const RequestOutput& output) -> bool {
    // response to xllm service to avoid the redirect cost.
    if (xservice_client_ == nullptr) return false;
    auto return_status = xservice_client_->generations({output});
    CHECK_EQ(return_status.size(), 1)
        << "return size of generations is not equal to 1";
    return return_status[0];
  };

  auto batch_output_callback =
      [this](const std::vector<RequestOutput>& outputs) {
        // response to xllm service to avoid the redirect cost.
        if (xservice_client_ == nullptr) {
          return std::vector<bool>(outputs.size(), false);
        }
        return xservice_client_->generations(outputs);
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
  req_state.include_stop_str_in_output = req.include_stop_str_in_output();
  req_state.mm_data = std::move(mm_data);

  if (json_object) {
    std::string grammar_error;
    req_state.json_object_grammar =
        get_json_object_grammar(req.json_reasoning_enabled(), &grammar_error);
    if (req_state.json_object_grammar == nullptr) {
      LOG(ERROR) << "Failed to initialize json_object constraint: "
                 << grammar_error << ", request_id=" << req.req_id();
      return nullptr;
    }
    req_state.json_reasoning_enabled = req.json_reasoning_enabled();
  }

  req_state.pd_reservation_id = req.reservation_id();
  auto new_request = std::make_shared<Request>(req.req_id(),
                                               req.x_request_id(),
                                               req.x_request_time(),
                                               std::move(req_state),
                                               req.service_req_id(),
                                               req.source_xservice_addr());
  if (req.has_service_attempt_seq()) {
    new_request->set_v2_attempt_seq(req.service_attempt_seq());
  }

  // add one sequence, rest will be added by scheduler
  return new_request;
}

void DisaggPDServiceImpl::release_reservation(
    const proto::ReleaseReservationRequest* request,
    proto::ReleaseReservationResponse* response) {
  const bool released = scheduler_->release_reservation(
      request->req_id(), request->reservation_id());
  response->set_result(released
                           ? proto::ReleaseReservationResponse::RELEASED
                           : proto::ReleaseReservationResponse::NOT_WAITING);
}

void DisaggPDServiceImpl::release_reservation_async(
    const proto::ReleaseReservationRequest* request,
    proto::ReleaseReservationResponse* response,
    ::google::protobuf::Closure* done) {
  auto done_guard = std::make_shared<brpc::ClosureGuard>(done);
  if (request == nullptr || response == nullptr) {
    if (response != nullptr) {
      response->set_result(proto::ReleaseReservationResponse::NOT_WAITING);
    }
    return;
  }
  scheduler_->release_reservation_async(
      request->req_id(),
      request->reservation_id(),
      [response, done_guard](bool released) {
        response->set_result(
            released ? proto::ReleaseReservationResponse::RELEASED
                     : proto::ReleaseReservationResponse::NOT_WAITING);
      });
}

void DisaggPDServiceImpl::decode_recv_new_requests(
    const proto::DisaggRequests* request,
    proto::DisaggResponses* response) {
  for (auto& req : request->reqs()) {
    auto resp = response->add_resps();
    resp->set_req_id(req.req_id());

    auto new_request = generate_request(req);
    if (new_request == nullptr) {
      resp->set_status_code(500);
      continue;
    }

    auto& sequences = new_request->sequences();
    Sequence* sequence = sequences[0].get();

    if (!scheduler_->try_allocate(sequence)) {
      if (scheduler_->exceeds_decode_capacity(sequence)) {
        LOG(ERROR) << "Decode cannot fit request prompt at any load, "
                   << "request_id=" << req.req_id()
                   << ", prompt_tokens=" << sequence->num_prompt_tokens();
        resp->set_status_code(kDecodeAddNewPromptTooLongStatusCode);
      } else {
        // Current cache pressure can be relieved, so Prefill may retry.
        resp->set_status_code(404);
      }
    } else {
      // push the request to scheduler request buffer
      bool success =
          scheduler_->decode_schedule(new_request, request->prefill_name());
      if (!success) {
        LOG(ERROR) << "Failed to schedule new decode instance request: "
                   << req.req_id();
        // request and blocks are released in scheduler
        resp->set_status_code(500);
        continue;
      }

      auto dp_rank = sequence->dp_rank();
      resp->set_dp_rank(dp_rank);

      std::vector<int32_t> block_ids;
      if (sequence->kv_state().has_multi_block_export()) {
        const auto export_view = sequence->kv_state().multi_block_export_view();
        for (const auto& [block_type, blocks_ptr] : export_view) {
          proto::KVTransferGroup* group = resp->add_groups();
          group->set_group_id(cache_group_id(block_type));
          // D-side shared count for this group. P advances its per-group
          // transfer cursor to this value so it starts pushing at the first
          // block D actually needs. SWA / LINEAR under DECODE role return
          // 0 (prefix cache off), which is a no-op advance and reproduces
          // the pre-existing "push everything" behavior. C4 / C128 may
          // return >0 and let P skip the leading shared blocks.
          group->set_remote_shared_num(static_cast<uint32_t>(
              sequence->kv_state().shared_blocks_num(block_type)));
          group->mutable_ids()->Reserve(blocks_ptr->size());
          for (const auto& block : *blocks_ptr) {
            // Invalid placeholders are legitimate for SWA: the sliding
            // window release loop leaves moved-from Blocks in place so
            // positional indexing stays stable, and both P and D produce
            // the same invalid pattern for the slid-out window. Ship them
            // as max-uint64 sentinels; BatchInputBuilder skips
            // positions where the local block id is negative, so the
            // remote id at those positions is never dereferenced. The
            // CHECK below only refuses invalid blocks under types where
            // slide-out cannot produce them (C4 / C128), preserving the
            // guard for genuine allocation bugs.
            const int64_t block_id = block.is_valid() ? block.id() : -1;
            if (!block.is_valid()) {
              CHECK(block_type == BlockType::SWA)
                  << "Decode allocated an invalid grouped KV block under a "
                  << "non-SWA leaf, group_id=" << cache_group_id(block_type);
            }
            group->mutable_ids()->Add(static_cast<uint64_t>(block_id));
          }
        }
      } else {
        const size_t shared_num =
            sequence->kv_state().shared_blocks_num(BlockType::KV);
        const auto blocks = sequence->kv_state().blocks(BlockType::KV);

        // Collect block IDs
        block_ids.reserve(blocks.size() - shared_num);
        proto::KVTransferGroup* group = resp->add_groups();
        group->set_group_id(cache_group_id(BlockType::KV));
        group->set_remote_shared_num(static_cast<uint32_t>(shared_num));
        group->mutable_ids()->Reserve(blocks.size() - shared_num);
        for (size_t i = shared_num; i < blocks.size(); i++) {
          int32_t block_id = blocks[i].id();
          group->mutable_ids()->Add(block_id);
          block_ids.push_back(block_id);
        }
      }
      if (has_linear_attention_layers(engine_->model_args())) {
        const int32_t linear_state_id = sequence->get_linear_state_slot_id();
        CHECK_GE(linear_state_id, 0)
            << "Decode did not allocate a linear-state slot.";
        proto::KVTransferGroup* group = resp->add_groups();
        group->set_group_id(cache_group_id(BlockType::LINEAR));
        group->add_ids(static_cast<uint64_t>(linear_state_id));
      }
      // XTensor mode: calculate and return GlobalXTensor offsets
      if (::xllm::KVCacheConfig::get_instance().enable_xtensor() &&
          !block_ids.empty()) {
        std::vector<std::pair<std::vector<uint64_t>, std::vector<uint64_t>>>
            layer_offsets;
        if (engine_->get_xtensor_offsets_for_blocks(
                dp_rank, block_ids, layer_offsets)) {
          // Fill proto with per-layer offsets
          for (const auto& [k_offsets, v_offsets] : layer_offsets) {
            auto* layer_proto = resp->add_xtensor_layer_offsets();
            for (const auto& k_off : k_offsets) {
              layer_proto->add_k_offsets(k_off);
            }
            for (const auto& v_off : v_offsets) {
              layer_proto->add_v_offsets(v_off);
            }
          }
          VLOG(5) << "XTensor offsets added for request " << req.req_id()
                  << ", num_blocks=" << block_ids.size()
                  << ", num_layers=" << layer_offsets.size();
        } else {
          LOG(WARNING) << "Failed to get XTensor offsets for request "
                       << req.req_id();
        }
      }

      resp->set_status_code(200);
    }
  }
}

// TODO: support embedding later, now we only support tokens
void DisaggPDServiceImpl::decode_recv_first_generation(
    const proto::DisaggGenerationsRequests* request,
    proto::Status* response) {
  // Synchronous wrapper used by unit tests and multi-request fallback
  for (auto& gen : request->multi_gens()) {
    if (gen.tokens().empty()) {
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
      mapping.remote_shared_num = proto_group.remote_shared_num();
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
        mtp_bootstrap_embedding,
        gen.num_cached_tokens(),
        gen.mrope_position_delta());
    if (!success) {
      response->set_ok(false);
      return;
    }
  }

  response->set_ok(true);
}

void DisaggPDServiceImpl::decode_recv_first_generation_async(
    const proto::DisaggGenerationsRequests* request,
    proto::Status* response,
    ::google::protobuf::Closure* done) {
  auto done_guard = std::make_shared<brpc::ClosureGuard>(done);
  if (request->multi_gens_size() != 1) {
    decode_recv_first_generation(request, response);
    return;
  }

  const auto& gen = request->multi_gens(0);
  if (gen.tokens().empty()) {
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
    mapping.remote_shared_num = proto_group.remote_shared_num();
    mapping.remote_ids.assign(proto_group.ids().begin(),
                              proto_group.ids().end());
    source_mappings.emplace_back(std::move(mapping));
  }
  torch::Tensor mtp_bootstrap_embedding;
  if (gen.has_mtp_bootstrap_embedding()) {
    mtp_bootstrap_embedding =
        util::proto_to_torch(gen.mtp_bootstrap_embedding());
  }

  scheduler_->decode_recv_first_generation_async(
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
      std::move(mtp_bootstrap_embedding),
      gen.num_cached_tokens(),
      gen.mrope_position_delta(),
      [response, done_guard](bool ok) { response->set_ok(ok); });
}

void DisaggPDServiceImpl::link_instance(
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

  // Call scheduler's link_instance method
  bool success = scheduler_->link_instance(request->instance_name(),
                                           cluster_ids,
                                           addrs,
                                           ports,
                                           dp_size,
                                           kv_split_size);

  if (!success) {
    LOG(ERROR) << "Failed to link instance: " << request->instance_name();
    response->set_ok(false);
    return;
  }

  response->set_ok(true);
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
                                             kv_split_size);

  if (!success) {
    LOG(ERROR) << "Failed to unlink instance: " << request->instance_name();
    response->set_ok(false);
    return;
  }

  response->set_ok(true);
}

void DisaggPDServiceImpl::ensure_link(const proto::EnsureLinkRequest* request,
                                      proto::EnsureLinkResult* response) {
  if (response == nullptr) {
    return;
  }
  response->Clear();
  if (request == nullptr || !request->has_spec() ||
      !request->has_prefill_cluster()) {
    set_ensure_link_rejection(proto::ENSURE_LINK_DISPOSITION_INVALID,
                              "missing-ensure-link-request",
                              response);
    return;
  }
  const proto::EnsureLinkSpec& spec = request->spec();
  const proto::InstanceClusterInfo& cluster = request->prefill_cluster();
  if (spec.contract_version() != kEnsureLinkContractVersion ||
      !supported_transfer_mode(spec.transfer_mode()) ||
      spec.prefill().engine_uid().empty() ||
      spec.prefill().incarnation_id().empty() ||
      spec.decode().engine_uid().empty() ||
      spec.decode().incarnation_id().empty() ||
      cluster.instance_name() != spec.prefill().engine_uid() ||
      cluster.incarnation_id() != spec.prefill().incarnation_id() ||
      cluster.cluster_ids_size() == 0 ||
      cluster.cluster_ids_size() != cluster.addrs_size() ||
      cluster.cluster_ids_size() != cluster.ports_size() ||
      cluster.dp_size() <= 0 || cluster.kv_split_size() <= 0 ||
      cluster.cluster_ids_size() % cluster.dp_size() != 0 ||
      (cluster.cluster_ids_size() / cluster.dp_size()) %
              cluster.kv_split_size() !=
          0) {
    set_ensure_link_rejection(proto::ENSURE_LINK_DISPOSITION_INVALID,
                              "prefill-cluster-contract-mismatch",
                              response);
    return;
  }

  std::vector<uint16_t> ports;
  ports.reserve(static_cast<size_t>(cluster.ports_size()));
  for (uint32_t port : cluster.ports()) {
    if (port == 0 || port > std::numeric_limits<uint16_t>::max()) {
      set_ensure_link_rejection(proto::ENSURE_LINK_DISPOSITION_INVALID,
                                "prefill-cluster-port-invalid",
                                response);
      return;
    }
    ports.emplace_back(static_cast<uint16_t>(port));
  }
  for (const std::string& address : cluster.addrs()) {
    if (address.empty()) {
      set_ensure_link_rejection(proto::ENSURE_LINK_DISPOSITION_INVALID,
                                "prefill-cluster-address-empty",
                                response);
      return;
    }
  }

  if (xservice_client_ == nullptr) {
    set_ensure_link_rejection(proto::ENSURE_LINK_DISPOSITION_INVALID,
                              "local-provider-descriptor-unavailable",
                              response);
    return;
  }
  const std::optional<proto::ProviderDescriptor> local =
      xservice_client_->get_provider_descriptor();
  if (!local.has_value()) {
    set_ensure_link_rejection(proto::ENSURE_LINK_DISPOSITION_INVALID,
                              "local-provider-descriptor-unavailable",
                              response);
    return;
  }
  if (!local_decode_matches(*local, spec)) {
    set_ensure_link_rejection(proto::ENSURE_LINK_DISPOSITION_FENCED,
                              "decode-identity-mismatch",
                              response);
    return;
  }

  const auto started = std::chrono::steady_clock::now();
  *response = link_handshakes_.ensure(spec, cluster, [this, &cluster, &ports] {
    const auto physical_started = std::chrono::steady_clock::now();
    LOG(INFO) << "ensure_link physical_begin prefill="
              << cluster.instance_name();
    std::vector<uint64_t> cluster_ids(cluster.cluster_ids().begin(),
                                      cluster.cluster_ids().end());
    std::vector<std::string> addrs(cluster.addrs().begin(),
                                   cluster.addrs().end());
    const bool linked = scheduler_->link_instance(cluster.instance_name(),
                                                  cluster_ids,
                                                  addrs,
                                                  ports,
                                                  cluster.dp_size(),
                                                  cluster.kv_split_size());
    const double physical_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - physical_started)
            .count();
    LOG(INFO) << "ensure_link physical_end prefill=" << cluster.instance_name()
              << " linked=" << linked << " physical_ms=" << physical_ms;
    return linked;
  });
  const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - started)
                                .count();
  if (!response->replayed() || elapsed_ms >= 100.0) {
    LOG(INFO) << "ensure_link result prefill=" << spec.prefill().engine_uid()
              << " decode=" << spec.decode().engine_uid()
              << " link_generation=" << response->link_generation()
              << " disposition=" << response->disposition()
              << " replayed=" << response->replayed()
              << " elapsed_ms=" << elapsed_ms;
  }
}

void DisaggPDServiceImpl::drain_link(const proto::DrainLinkRequest* request,
                                     proto::EnsureLinkResult* response) {
  if (response == nullptr) {
    return;
  }
  response->Clear();
  if (request == nullptr || !request->has_spec()) {
    set_ensure_link_rejection(proto::ENSURE_LINK_DISPOSITION_INVALID,
                              "missing-drain-link-request",
                              response);
    return;
  }
  const proto::EnsureLinkSpec& spec = request->spec();
  if (xservice_client_ == nullptr) {
    set_ensure_link_rejection(proto::ENSURE_LINK_DISPOSITION_INVALID,
                              "local-provider-descriptor-unavailable",
                              response);
    return;
  }
  const std::optional<proto::ProviderDescriptor> local =
      xservice_client_->get_provider_descriptor();
  if (!local.has_value() || !local_decode_matches(*local, spec)) {
    set_ensure_link_rejection(proto::ENSURE_LINK_DISPOSITION_FENCED,
                              "decode-identity-mismatch",
                              response);
    return;
  }

  // Retire the service-facing authority without disrupting transfers already
  // owned by requests. The registry also fences completion of an older dial.
  *response = link_handshakes_.drain(spec);
}

void DisaggPDServiceImpl::query_request(
    const proto::AttemptControlRequest* request,
    proto::AttemptControlResponse* response) {
  fill_absent_attempt(request, response);
}

void DisaggPDServiceImpl::cancel_request(
    const proto::AttemptControlRequest* request,
    proto::AttemptControlResponse* response) {
  fill_absent_attempt(request, response);
}

}  // namespace xllm
