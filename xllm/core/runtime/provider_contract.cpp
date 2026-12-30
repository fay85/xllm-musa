/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/runtime/provider_contract.h"

#include <openssl/evp.h>
#include <torch/version.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/common/types.h"
#include "core/common/xllm_build_info.h"
#include "core/distributed_runtime/engine.h"
#include "core/framework/block/block.h"
#include "core/framework/block/block_manager_pool.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/distributed_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/kv_cache/kv_cache_capacity.h"
#include "core/platform/platform.h"
#include "core/util/env_var.h"

namespace xllm {
namespace {

constexpr std::string_view kDescriptorDigestDomain =
    "xllm-native-provider-descriptor-v1";
constexpr std::string_view kChatTemplateDigestDomain =
    "xllm-native-chat-template-v1";
constexpr std::string_view kRendererDigestDomain = "xllm-native-renderer-v1";
constexpr std::string_view kKVLayoutDigestDomain = "xllm-native-kv-layout-v1";
constexpr std::string_view kKVTransferDigestDomain =
    "xllm-native-kv-transfer-v1";
constexpr std::string_view kHeadShardDigestDomain = "xllm-native-head-shard-v1";
constexpr std::string_view kSchedulerDigestDomain = "xllm-native-scheduler-v1";

enum class NativeHashVersion : uint32_t {
  STANDARD_BLOCK = 1,
  ONE_TOKEN_LOOKAHEAD = 2,
};

void set_error(std::string message, std::string* error) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

std::optional<std::string> sha256_hex(std::string_view domain,
                                      std::string_view value) {
  EVP_MD_CTX* context = EVP_MD_CTX_new();
  if (context == nullptr) {
    return std::nullopt;
  }

  std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
  unsigned int digest_size = 0;
  const bool ok =
      EVP_DigestInit_ex(context, EVP_sha256(), nullptr) == 1 &&
      EVP_DigestUpdate(context, domain.data(), domain.size()) == 1 &&
      EVP_DigestUpdate(context, value.data(), value.size()) == 1 &&
      EVP_DigestFinal_ex(context, digest.data(), &digest_size) == 1;
  EVP_MD_CTX_free(context);
  if (!ok) {
    return std::nullopt;
  }

  std::ostringstream output;
  output << std::hex << std::setfill('0');
  for (unsigned int index = 0; index < digest_size; ++index) {
    output << std::setw(2) << static_cast<uint32_t>(digest[index]);
  }
  return output.str();
}

bool has_empty_required_string(const ProviderDescriptorConfig& config) {
  return config.engine_uid.empty() || config.api_address.empty() ||
         config.runtime_version.empty() ||
         config.hardware_runtime_version.empty() ||
         config.model_revision.empty() || config.tokenizer_revision.empty() ||
         config.renderer_contract.empty() || config.quantization.empty() ||
         config.soc.empty() || config.kv_layout_contract.empty() ||
         config.kv_cache_dtype.empty() ||
         config.head_shard_mapping_contract.empty() ||
         config.connector.empty() || config.connector_version.empty() ||
         config.scheduler_class.empty() ||
         config.scheduler_policy_contract.empty();
}

std::optional<NativeHashVersion> native_hash_version(
    size_t num_lookahead_tokens,
    std::string* error) {
  switch (num_lookahead_tokens) {
    case 0:
      return NativeHashVersion::STANDARD_BLOCK;
    case 1:
      return NativeHashVersion::ONE_TOKEN_LOOKAHEAD;
    default:
      set_error("Native V2 block hash lookahead " +
                    std::to_string(num_lookahead_tokens) +
                    " has no published hash_version",
                error);
      return std::nullopt;
  }
}

bool has_unique_nonempty_strings(const std::vector<std::string>& values) {
  std::unordered_set<std::string> unique;
  unique.reserve(values.size());
  for (const std::string& value : values) {
    if (value.empty() || !unique.insert(value).second) {
      return false;
    }
  }
  return true;
}

bool has_capability(const proto::ProviderDescriptor& descriptor,
                    proto::ProviderCapability capability) {
  return std::find(descriptor.capabilities().begin(),
                   descriptor.capabilities().end(),
                   capability) != descriptor.capabilities().end();
}

std::optional<std::string> required_digest(std::string_view domain,
                                           std::string_view contract,
                                           const std::string& field,
                                           std::string* error) {
  std::optional<std::string> digest = sha256_hex(domain, contract);
  if (!digest.has_value()) {
    set_error("Failed to compute " + field + " digest", error);
  }
  return digest;
}

std::optional<proto::ProviderDescriptor> finalize_provider_descriptor(
    proto::ProviderDescriptor descriptor,
    std::string* error) {
  proto::ProviderDescriptor profile = descriptor;
  // Equal execution configurations share a profile across exclusive pools.
  profile.clear_instance_pool_id();
  profile.mutable_identity()->clear_engine_uid();
  profile.mutable_endpoint()->clear_address();
  const std::optional<std::string> profile_digest =
      sha256_hex(kDescriptorDigestDomain, profile.SerializeAsString());
  if (!profile_digest.has_value()) {
    set_error("Failed to compute Native Provider profile digest", error);
    return std::nullopt;
  }
  descriptor.set_profile_digest(*profile_digest);
  return descriptor;
}

void append_namespace_value(std::string_view name,
                            std::string_view value,
                            std::string* contract) {
  contract->append(std::to_string(name.size()));
  contract->push_back(':');
  contract->append(name);
  contract->append(std::to_string(value.size()));
  contract->push_back(':');
  contract->append(value);
}

// Preserve the local hash identity byte-for-byte. Transfer identity uses the
// same isolation/model inputs but excludes the local logical block granularity.
std::string cache_contract(const ProviderDescriptorConfig& config,
                           const std::string& chat_template_digest,
                           const std::string& renderer_digest,
                           bool include_block_size) {
  std::string namespace_contract;
  append_namespace_value(
      "model_revision", config.model_revision, &namespace_contract);
  append_namespace_value(
      "tokenizer_revision", config.tokenizer_revision, &namespace_contract);
  append_namespace_value(
      "chat_template_digest", chat_template_digest, &namespace_contract);
  append_namespace_value(
      "renderer_digest", renderer_digest, &namespace_contract);
  if (include_block_size) {
    append_namespace_value(
        "block_size", std::to_string(config.block_size), &namespace_contract);
  }
  append_namespace_value(
      "hash_version", std::to_string(config.hash_version), &namespace_contract);
  append_namespace_value(
      "hash_seed", std::to_string(config.hash_seed), &namespace_contract);
  append_namespace_value(
      "quantization", config.quantization, &namespace_contract);
  append_namespace_value(
      "cache_dtype", config.kv_cache_dtype, &namespace_contract);
  append_namespace_value(
      "runtime_version", config.runtime_version, &namespace_contract);
  append_namespace_value("hardware_runtime_version",
                         config.hardware_runtime_version,
                         &namespace_contract);
  append_namespace_value("cache_isolation_domain",
                         config.cache_isolation_domain,
                         &namespace_contract);
  for (const std::string& cache_group : config.cache_groups) {
    append_namespace_value("cache_group", cache_group, &namespace_contract);
  }
  return namespace_contract;
}

bool same_provider_identity(proto::ProviderId provider_id,
                            const std::string& profile_digest,
                            const std::string& engine_uid,
                            const std::string& incarnation_id,
                            const proto::ProviderEngineKey& expected) {
  return provider_id == expected.provider_id() &&
         profile_digest == expected.profile_digest() &&
         engine_uid == expected.engine_uid() &&
         incarnation_id == expected.incarnation_id();
}

void store_probe_manifest_to_provider(const StoreProbeManifest& manifest,
                                      proto::KVDescriptor* descriptor);

}  // namespace

proto::ProviderEngineKey make_provider_engine_key(
    const proto::ProviderDescriptor& descriptor,
    const std::string& incarnation_id) {
  proto::ProviderEngineKey key;
  key.set_provider_id(descriptor.identity().provider_id());
  key.set_profile_digest(descriptor.profile_digest());
  key.set_engine_uid(descriptor.identity().engine_uid());
  key.set_incarnation_id(incarnation_id);
  return key;
}

bool provider_engine_key_matches(const proto::ProviderEngineKey& actual,
                                 const proto::ProviderEngineKey& expected) {
  return same_provider_identity(actual.provider_id(),
                                actual.profile_digest(),
                                actual.engine_uid(),
                                actual.incarnation_id(),
                                expected);
}

bool provider_engine_key_matches(const proto::ProviderDescriptor& descriptor,
                                 const std::string& incarnation_id,
                                 const proto::ProviderEngineKey& expected) {
  return same_provider_identity(descriptor.identity().provider_id(),
                                descriptor.profile_digest(),
                                descriptor.identity().engine_uid(),
                                incarnation_id,
                                expected);
}

// Publish the API surface this Engine actually opens, mirroring the
// ServiceImplFactory registry per serving mode. The previous hardcoded
// {"chat_completions", "completions"} advertised text-only endpoints on VLM
// Engines, so any multimodal CanonicalRequest carrying
// required_api_features=["chat_completions"] failed the Service-side
// descriptor fail-closed check and the VLM Engine could never be selected
// for multimodal traffic. Speculative variants (VLMSSM via the "vlm"
// backend) keep the same API surface as their base mode, matching
// to_serving_mode() in api_service/serving_mode.h.
// VLM modes additionally publish "multimodal_chat_completions": plain
// "chat_completions" is also published by LLM engines, so it cannot
// alone route multimodal traffic. Requiring the extra feature word keeps
// multimodal requests on multimodal Engines.
// NOTE: text-only chat traffic does NOT carry required_api_features, so the
// subset check never excludes a VLM Engine for it - a sole VLM instance
// serving text requests is a supported topology (the brpc entry routes
// them through MMChatServiceImpl, same as the VLM HTTP handler). Do not
// read this feature list as a text-traffic exclusion contract.
std::vector<std::string> api_features_for_backend(const std::string& backend) {
  const EngineType engine_type(backend);
  switch (static_cast<EngineType::Value>(engine_type)) {
    case EngineType::VLM:
    case EngineType::VLMSSM:
      return {"chat_completions",
              "multimodal_chat_completions",
              kMultimodalPreprocessApiFeature};
    case EngineType::DIT:
      return {"image_generation",
              "audio_generation",
              "text_generation",
              "video_generation"};
    case EngineType::LLM:
    case EngineType::SSM:
      return {"chat_completions", "completions"};
    default:
      return {};
  }
}

std::optional<proto::ProviderDescriptor> build_native_provider_descriptor(
    const ProviderDescriptorConfig& config,
    std::string* error) {
  if (error != nullptr) {
    error->clear();
  }
  const bool encoder = config.role == proto::ENGINE_ROLE_ENCODER;
  if (encoder) {
    if (config.engine_uid.empty() || config.api_address.empty() ||
        config.runtime_version.empty() ||
        config.hardware_runtime_version.empty() ||
        config.model_revision.empty() || config.tokenizer_revision.empty() ||
        config.tp == 0 || config.device_count != config.tp || config.dp != 1 ||
        config.pp != 1 || config.ep != 1 || config.cp != 1) {
      set_error("Encoder descriptor identity or topology is invalid", error);
      return std::nullopt;
    }
  } else {
    if (has_empty_required_string(config)) {
      set_error("Native Provider Descriptor has an empty required field",
                error);
      return std::nullopt;
    }
    if (config.role != proto::ENGINE_ROLE_PREFILL &&
        config.role != proto::ENGINE_ROLE_DECODE &&
        config.role != proto::ENGINE_ROLE_AGGREGATED) {
      set_error("Native V2 role is unsupported", error);
      return std::nullopt;
    }
    if (config.device_count == 0 || config.tp == 0 || config.dp == 0 ||
        config.pp == 0 || config.ep == 0 || config.cp == 0 ||
        config.block_size == 0 || config.max_num_seqs == 0 ||
        config.max_num_batched_tokens == 0 ||
        (!config.task_only &&
         (config.hash_version == 0 || config.hash_seed == 0 ||
          config.cache_isolation_domain.empty()))) {
      set_error("Native Provider Descriptor has an invalid zero capacity",
                error);
      return std::nullopt;
    }
    // A task-only Engine is discoverable through the common provider contract,
    // but it must not claim token execution or KV-transfer semantics.
    if (config.task_only &&
        (config.role != proto::ENGINE_ROLE_AGGREGATED || config.dp != 1 ||
         config.supports_local_prefill_decode || config.supports_prefill_only ||
         config.kv_cache_dtype != "none" || config.block_size != 1 ||
         config.connector != "none" || !config.cache_groups.empty() ||
         config.hash_version != 0 || config.hash_seed != 0 ||
         !config.kv_transfer_layout_contract.empty())) {
      set_error("Native task descriptor has an invalid token/KV contract",
                error);
      return std::nullopt;
    }
    if ((!config.task_only && config.cache_groups.empty()) ||
        config.api_features.empty() ||
        !has_unique_nonempty_strings(config.cache_groups) ||
        !has_unique_nonempty_strings(config.api_features)) {
      set_error("Native Provider Descriptor has invalid repeated fields",
                error);
      return std::nullopt;
    }
  }

  const std::optional<std::string> chat_template_digest =
      required_digest(kChatTemplateDigestDomain,
                      config.chat_template_contract,
                      "chat template",
                      error);
  const std::optional<std::string> renderer_digest = required_digest(
      kRendererDigestDomain, config.renderer_contract, "renderer", error);
  if (!chat_template_digest.has_value() || !renderer_digest.has_value()) {
    return std::nullopt;
  }

  proto::ProviderDescriptor descriptor;
  descriptor.set_instance_pool_id(config.instance_pool_id);
  descriptor.set_contract_version(kNativeProviderContractVersion);
  descriptor.set_task_only(!encoder && config.task_only);
  proto::ProviderIdentity* identity = descriptor.mutable_identity();
  identity->set_engine_uid(config.engine_uid);
  identity->set_provider_id(proto::PROVIDER_ID_XLLM_NATIVE);
  identity->set_runtime_family("xllm");
  identity->set_runtime_version(config.runtime_version);
  identity->set_plugin_version("builtin-" + config.runtime_version);
  identity->set_hardware_runtime_version(config.hardware_runtime_version);
  identity->set_protocol_version(kNativeProviderContractVersion);

  proto::ProviderEndpoint* endpoint = descriptor.mutable_endpoint();
  endpoint->set_control_transport("brpc");
  endpoint->set_data_transport(encoder || config.task_only ? "brpc"
                                                           : config.connector);
  endpoint->set_address(config.api_address);

  proto::ServingDescriptor* serving = descriptor.mutable_serving();
  serving->set_role(config.role);

  proto::ModelDescriptor* model = descriptor.mutable_model();
  model->set_model_revision(config.model_revision);
  model->set_tokenizer_revision(config.tokenizer_revision);
  model->set_chat_template_digest(*chat_template_digest);
  model->set_quantization(config.quantization);
  model->set_renderer_digest(*renderer_digest);

  proto::TopologyDescriptor* topology = descriptor.mutable_topology();
  topology->set_soc(config.soc);
  topology->set_device_count(config.device_count);
  topology->set_tp(config.tp);
  topology->set_dp(config.dp);
  topology->set_pp(config.pp);
  topology->set_ep(config.ep);
  topology->set_cp(config.cp);
  topology->set_super_node_id(config.super_node_id);

  if (encoder) {
    return finalize_provider_descriptor(std::move(descriptor), error);
  }

  // Always publish the layout digest. Deployed Service rejects a Native
  // descriptor when kv.kv_layout_digest is empty, even though it does not
  // compare that digest across Prefill and Decode.
  const std::optional<std::string> kv_layout_digest = required_digest(
      kKVLayoutDigestDomain, config.kv_layout_contract, "KV layout", error);
  const std::optional<std::string> head_shard_digest =
      required_digest(kHeadShardDigestDomain,
                      config.head_shard_mapping_contract,
                      "head shard mapping",
                      error);
  const std::optional<std::string> scheduler_digest =
      required_digest(kSchedulerDigestDomain,
                      config.scheduler_policy_contract,
                      "scheduler policy",
                      error);
  if (!kv_layout_digest.has_value() || !head_shard_digest.has_value() ||
      !scheduler_digest.has_value()) {
    return std::nullopt;
  }

  proto::ExecutionModeSpec* mode = serving->add_execution_modes();
  if (config.role == proto::ENGINE_ROLE_AGGREGATED) {
    mode->set_mode(proto::EXECUTION_MODE_AGGREGATED);
    mode->set_transfer_mode(proto::TRANSFER_MODE_NONE);
    mode->set_selection_order(proto::SELECTION_ORDER_SINGLE);
    mode->set_binding_stage(proto::BINDING_STAGE_AT_SUBMIT);
  } else {
    mode->set_mode(proto::EXECUTION_MODE_REMOTE_PD);
    mode->set_transfer_mode(proto::TRANSFER_MODE_LAYERWISE_PUSH);
    mode->set_selection_order(proto::SELECTION_ORDER_P_FIRST);
    mode->set_binding_stage(proto::BINDING_STAGE_BEFORE_PREFILL);
  }
  mode->set_p_selection_delegated(false);
  if (config.supports_local_prefill_decode) {
    if (config.role != proto::ENGINE_ROLE_DECODE) {
      set_error("Only a DECODE Engine can publish local Prefill/Decode", error);
      return std::nullopt;
    }
    proto::ExecutionModeSpec* local = serving->add_execution_modes();
    local->set_mode(proto::EXECUTION_MODE_LOCAL_PREFILL_DECODE);
    local->set_transfer_mode(proto::TRANSFER_MODE_NONE);
    local->set_selection_order(proto::SELECTION_ORDER_D_ONLY);
    local->set_binding_stage(proto::BINDING_STAGE_AT_SUBMIT);
    local->set_p_selection_delegated(false);
  }
  if (config.supports_prefill_only) {
    if (config.role != proto::ENGINE_ROLE_PREFILL) {
      set_error("Only a PREFILL Engine can publish Prefill-only", error);
      return std::nullopt;
    }
    proto::ExecutionModeSpec* prefill_only = serving->add_execution_modes();
    prefill_only->set_mode(proto::EXECUTION_MODE_PREFILL_ONLY);
    prefill_only->set_transfer_mode(proto::TRANSFER_MODE_NONE);
    prefill_only->set_selection_order(proto::SELECTION_ORDER_P_ONLY);
    prefill_only->set_binding_stage(proto::BINDING_STAGE_AT_SUBMIT);
    prefill_only->set_p_selection_delegated(false);
  }
  for (const std::string& feature : config.api_features) {
    serving->add_api_features(feature);
  }

  proto::KVDescriptor* kv = descriptor.mutable_kv();
  kv->set_kv_layout_digest(*kv_layout_digest);
  if (!config.task_only && !config.kv_transfer_layout_contract.empty()) {
    std::string transfer_contract =
        cache_contract(config,
                       *chat_template_digest,
                       *renderer_digest,
                       /*include_block_size=*/false);
    append_namespace_value(
        "kv_semantics", config.kv_transfer_layout_contract, &transfer_contract);
    const std::optional<std::string> transfer_digest = required_digest(
        kKVTransferDigestDomain, transfer_contract, "KV transfer", error);
    if (!transfer_digest.has_value()) {
      return std::nullopt;
    }
    kv->set_transfer_compatibility_digest(*transfer_digest);
  }
  kv->set_cache_dtype(config.kv_cache_dtype);
  kv->set_block_size(config.block_size);
  if (!config.task_only) {
    kv->set_prefix_hash_block_size(config.prefix_hash_block_size > 0
                                       ? config.prefix_hash_block_size
                                       : config.block_size);
    if (config.linear_checkpoint_stride > 0) {
      kv->set_linear_checkpoint_stride(config.linear_checkpoint_stride);
    }
    if (config.swa_prefix.has_value()) {
      *kv->mutable_swa_prefix() = *config.swa_prefix;
    }
    kv->set_hash_version(config.hash_version);
    kv->set_hash_seed(config.hash_seed);
    for (const std::string& cache_group : config.cache_groups) {
      kv->add_cache_groups(cache_group);
    }
  }
  kv->set_head_shard_mapping_digest(*head_shard_digest);
  kv->set_connector(config.connector);
  kv->set_connector_version(config.connector_version);
  if (!config.task_only) {
    kv->add_transfer_modes(proto::TRANSFER_MODE_LAYERWISE_PUSH);
  }
  if (config.role == proto::ENGINE_ROLE_AGGREGATED ||
      config.supports_local_prefill_decode || config.supports_prefill_only) {
    kv->add_transfer_modes(proto::TRANSFER_MODE_NONE);
  }

  proto::SchedulerDescriptor* scheduler = descriptor.mutable_scheduler();
  scheduler->set_scheduler_class(config.scheduler_class);
  scheduler->set_max_num_seqs(config.max_num_seqs);
  scheduler->set_max_num_batched_tokens(config.max_num_batched_tokens);
  scheduler->set_scheduler_policy_digest(*scheduler_digest);
  if (config.supports_request_admission && !config.task_only) {
    scheduler->set_request_admission_contract_version(1);
  }

  if (config.role == proto::ENGINE_ROLE_AGGREGATED) {
    descriptor.add_capabilities(proto::PROVIDER_CAPABILITY_AGGREGATED);
  } else {
    descriptor.add_capabilities(
        proto::PROVIDER_CAPABILITY_REMOTE_PD_LAYERWISE_PUSH);
  }
  if (!config.task_only) {
    descriptor.add_capabilities(proto::PROVIDER_CAPABILITY_PER_DP_STATE);
    descriptor.add_capabilities(proto::PROVIDER_CAPABILITY_NATIVE_RESERVATION);
    descriptor.add_capabilities(proto::PROVIDER_CAPABILITY_ATTEMPT_QUERY);
    descriptor.add_capabilities(proto::PROVIDER_CAPABILITY_CANCEL_FENCE);
    descriptor.add_capabilities(
        proto::PROVIDER_CAPABILITY_ENGINE_LOCAL_DEADLINE);
    descriptor.add_capabilities(proto::PROVIDER_CAPABILITY_SELF_FENCING);
    descriptor.add_capabilities(proto::PROVIDER_CAPABILITY_DRAIN);
    if (config.supports_prefix_events) {
      descriptor.add_capabilities(proto::PROVIDER_CAPABILITY_PREFIX_EVENTS);
    }
  }
  if (config.supports_local_prefill_decode) {
    descriptor.add_capabilities(
        proto::PROVIDER_CAPABILITY_LOCAL_PREFILL_DECODE);
    descriptor.add_capabilities(
        proto::PROVIDER_CAPABILITY_MIXED_PREFILL_DECODE_ACCOUNTING);
    descriptor.add_capabilities(
        proto::PROVIDER_CAPABILITY_STRUCTURED_ADMISSION);
  }
  if (config.supports_prefill_only) {
    descriptor.add_capabilities(proto::PROVIDER_CAPABILITY_PREFILL_ONLY);
    descriptor.add_capabilities(
        proto::PROVIDER_CAPABILITY_STRUCTURED_ADMISSION);
  }

  // Store keys are a routing hint, not part of the execution profile.
  auto result = finalize_provider_descriptor(std::move(descriptor), error);
  if (result && store_probe_manifest_has_report(config.store_probe)) {
    store_probe_manifest_to_provider(config.store_probe, result->mutable_kv());
  }
  return result;
}

namespace {

// The limiter can temporarily exceed a newly reduced limit. Keep those
// owners visible while publishing zero free slots; sleep never owns requests.
bool valid_request_admission_snapshot(const RequestAdmissionSnapshot& value) {
  const uint64_t free = !value.sleeping && value.active < value.total
                            ? value.total - value.active
                            : 0;
  return value.total > 0 && value.total <= INT32_MAX &&
         value.active <= INT32_MAX && (!value.sleeping || value.active == 0) &&
         value.free == free;
}

void mark_draining(proto::EngineState& state) {
  state.set_lifecycle(proto::ENGINE_LIFECYCLE_DRAINING);
  for (auto& rank : *state.mutable_per_dp()) {
    rank.set_admission_credit(0);
  }
}

bool populate_request_admission(const proto::ProviderDescriptor& descriptor,
                                const EngineStateSnapshot& snapshot,
                                proto::EngineState* state,
                                std::string* error) {
  const uint32_t admission_version =
      descriptor.scheduler().request_admission_contract_version();
  if (admission_version > 1 ||
      (admission_version == 1) != snapshot.request_admission.has_value()) {
    set_error("Native request admission snapshot contract is incomplete",
              error);
    return false;
  }
  if (snapshot.request_admission.has_value()) {
    const auto& admission = *snapshot.request_admission;
    if (descriptor.task_only() ||
        descriptor.serving().role() == proto::ENGINE_ROLE_ENCODER ||
        !valid_request_admission_snapshot(admission)) {
      set_error("Native request admission capacity is invalid", error);
      return false;
    }
    auto* capacity = state->mutable_request_admission();
    capacity->set_total(admission.total);
    capacity->set_free(admission.free);
    capacity->set_active(admission.active);
    capacity->set_sleeping(admission.sleeping);
  }
  return true;
}

}  // namespace

EngineStateBuilder::EngineStateBuilder(proto::ProviderDescriptor descriptor)
    : descriptor_(std::move(descriptor)) {
  descriptor_valid_ =
      descriptor_.contract_version() == kNativeProviderContractVersion &&
      descriptor_.identity().provider_id() == proto::PROVIDER_ID_XLLM_NATIVE &&
      !descriptor_.identity().engine_uid().empty() &&
      !descriptor_.profile_digest().empty() &&
      !descriptor_.model().model_revision().empty() &&
      descriptor_.topology().dp() > 0 &&
      (descriptor_.task_only() ||
       descriptor_.serving().role() == proto::ENGINE_ROLE_ENCODER ||
       has_capability(descriptor_, proto::PROVIDER_CAPABILITY_PER_DP_STATE));
}

std::optional<proto::EngineState> EngineStateBuilder::build(
    const EngineStateSnapshot& snapshot,
    std::string* error) {
  if (error != nullptr) {
    error->clear();
  }
  if (!descriptor_valid_) {
    set_error("Native EngineState builder has an invalid descriptor", error);
    return std::nullopt;
  }
  // Encoder Engines hold no KV cache and publish no per-DP capacity.
  const size_t expected_dp =
      descriptor_.serving().role() == proto::ENGINE_ROLE_ENCODER
          ? 0
          : static_cast<size_t>(descriptor_.topology().dp());
  const bool task_only = descriptor_.task_only();
  const bool has_request_load =
      !snapshot.running_requests.empty() || !snapshot.waiting_requests.empty();
  if (has_request_load && (task_only || expected_dp == 0 ||
                           snapshot.running_requests.size() != expected_dp ||
                           snapshot.waiting_requests.size() != expected_dp)) {
    set_error("Native EngineState request load is incomplete or unsupported",
              error);
    return std::nullopt;
  }
  if (task_only) {
    if (snapshot.lifecycle != proto::ENGINE_LIFECYCLE_READY ||
        !snapshot.kv_free_blocks.empty() || !snapshot.kv_used_blocks.empty() ||
        !snapshot.kv_total_blocks.empty()) {
      set_error("Native task EngineState must publish liveness only", error);
      return std::nullopt;
    }
  } else {
    if (snapshot.kv_free_blocks.size() != expected_dp ||
        snapshot.kv_used_blocks.size() != expected_dp ||
        snapshot.kv_total_blocks.size() != expected_dp ||
        snapshot.lifecycle != proto::ENGINE_LIFECYCLE_READY) {
      set_error("Native EngineState snapshot is incomplete", error);
      return std::nullopt;
    }
    for (size_t dp_rank = 0; dp_rank < expected_dp; ++dp_rank) {
      const uint64_t free = snapshot.kv_free_blocks[dp_rank];
      const uint64_t used = snapshot.kv_used_blocks[dp_rank];
      const uint64_t total = snapshot.kv_total_blocks[dp_rank];
      if (free > total || used > total) {
        set_error("Native EngineState KV capacity is invalid", error);
        return std::nullopt;
      }
    }
  }

  proto::EngineState state;
  if (!populate_request_admission(descriptor_, snapshot, &state, error)) {
    return std::nullopt;
  }
  state.set_engine_uid(descriptor_.identity().engine_uid());
  state.set_lifecycle(snapshot.lifecycle);
  state.set_ownership(proto::ENGINE_OWNERSHIP_OWNED);
  state.set_shallow_health(proto::HEALTH_STATUS_HEALTHY);
  state.set_deep_health(proto::HEALTH_STATUS_UNKNOWN);
  state.set_state_quality(proto::STATE_QUALITY_FULL);
  state.set_provider_id(descriptor_.identity().provider_id());
  state.set_profile_digest(descriptor_.profile_digest());
  state.set_model_revision(descriptor_.model().model_revision());
  state.set_heartbeat_age_ms_at_publish(0);
  state.set_state_age_ms_at_publish(0);

  if (task_only) {
    return state;
  }
  for (size_t dp_rank = 0; dp_rank < expected_dp; ++dp_rank) {
    proto::PerDpEngineState* per_dp = state.add_per_dp();
    per_dp->set_dp_rank(static_cast<uint32_t>(dp_rank));
    if (has_request_load) {
      per_dp->set_running(snapshot.running_requests[dp_rank]);
      per_dp->set_waiting_capacity(snapshot.waiting_requests[dp_rank]);
    }
    per_dp->set_kv_free_blocks(snapshot.kv_free_blocks[dp_rank]);
    per_dp->set_kv_total_blocks(snapshot.kv_total_blocks[dp_rank]);
    per_dp->set_admission_credit(snapshot.lifecycle ==
                                         proto::ENGINE_LIFECYCLE_READY
                                     ? snapshot.kv_free_blocks[dp_rank]
                                     : 0);
    const double used = static_cast<double>(snapshot.kv_used_blocks[dp_rank]);
    const double total = static_cast<double>(snapshot.kv_total_blocks[dp_rank]);
    per_dp->set_kv_used_ratio(total == 0.0 ? 0.0 : used / total);
  }
  return state;
}

EngineStatePublisher::EngineStatePublisher(proto::ProviderDescriptor descriptor,
                                           std::string incarnation)
    : builder_(std::move(descriptor)), incarnation_(std::move(incarnation)) {}

uint64_t EngineStatePublisher::begin_drain() {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (drain_sequence_ != 0 ||
      sequence_ == std::numeric_limits<uint64_t>::max()) {
    return drain_sequence_;
  }
  drain_sequence_ = sequence_ + 1;
  if (latest_) {
    // Change eligibility immediately without refreshing the capacity age.
    auto state = std::make_shared<proto::EngineState>(*latest_);
    mark_draining(*state);
    state->set_production_sequence(++sequence_);
    latest_ = std::move(state);
  }
  return drain_sequence_;
}

bool EngineStatePublisher::same_load_generation(
    const std::optional<LoadChangeObservation>& observation) const {
  if (!observation || !load_changes_) {
    return !observation && !load_changes_;
  }
  return observation->last_sequence == load_changes_->last_sequence;
}

// Called under mutex_ after sample-clock validation. Payload equality alone
// cannot suppress a generation when real load mutations cancel each other.
bool EngineStatePublisher::can_coalesce(const proto::EngineState& state,
                                        uint64_t sampled_at_ms,
                                        bool same_load) const {
  constexpr uint64_t kUnchangedRefreshMs = 100;
  return latest_ && same_load &&
         sampled_at_ms - sampled_at_ms_ < kUnchangedRefreshMs &&
         state.SerializeAsString() == latest_->SerializeAsString();
}

bool EngineStatePublisher::publish(const EngineStateSnapshot& snapshot,
                                   uint64_t sampled_at_ms,
                                   std::string* error,
                                   bool* changed) {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (changed != nullptr) {
    *changed = false;
  }
  if (incarnation_.empty() || sampled_at_ms == 0 ||
      sampled_at_ms < last_sampled_at_ms_ ||
      sequence_ == std::numeric_limits<uint64_t>::max()) {
    set_error(
        "Engine state publication identity, clock, or sequence is invalid",
        error);
    return false;
  }
  auto state = builder_.build(snapshot, error);
  if (!state.has_value()) {
    return false;
  }
  if (drain_sequence_ != 0) {
    mark_draining(*state);
  }
  state->set_producer_incarnation(incarnation_);
  state->set_production_sequence(sequence_);
  last_sampled_at_ms_ = sampled_at_ms;
  const bool same_load = same_load_generation(snapshot.load_changes);
  // Unchanged samples retain their original production time until a finite
  // refresh. This bounds idle fanout without rejuvenating a repeated version.
  if (can_coalesce(*state, sampled_at_ms, same_load)) {
    return true;
  }
  // A net-zero load change still advances production so it cannot disappear
  // from latency coverage. Idle reads keep the prior mutation origin instead
  // of refreshing it every sampling tick; ring gaps remain explicit.
  if (!same_load) {
    load_changes_ = snapshot.load_changes;
    if (!load_changes_ || !load_changes_->first_sequence ||
        !load_changes_->first_change_ms) {
      recent_changes_.clear();
    } else {
      if (recent_changes_.size() == LoadChangeHistory::kCapacity) {
        recent_changes_.pop_front();
      }
      recent_changes_.push_back({sequence_ + 1, *load_changes_});
    }
  }
  state->set_production_sequence(++sequence_);
  sampled_at_ms_ = sampled_at_ms;
  latest_ = std::make_shared<const proto::EngineState>(std::move(*state));
  if (changed != nullptr) {
    *changed = true;
  }
  return true;
}

std::optional<proto::EngineState> EngineStatePublisher::snapshot(
    uint64_t now_ms) const {
  auto sample = snapshot(now_ms, 0);
  if (!sample) {
    return std::nullopt;
  }
  return std::move(sample->state);
}

std::optional<PublishedEngineState> EngineStatePublisher::snapshot(
    uint64_t now_ms,
    uint64_t after_sequence) const {
  std::shared_ptr<const proto::EngineState> published;
  uint64_t age_ms;
  PublishedEngineState sample;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (!latest_ || now_ms < sampled_at_ms_ || sequence_ <= after_sequence) {
      return std::nullopt;
    }
    published = latest_;
    age_ms = now_ms - sampled_at_ms_;
    sample.load_observation = observation_locked(now_ms, after_sequence);
  }
  // Keep large repeated fields outside the publication critical section.
  sample.state = *published;
  sample.state.set_heartbeat_age_ms_at_publish(0);
  sample.state.set_state_age_ms_at_publish(age_ms);
  return sample;
}

std::optional<proto::SchedulerLoadChangeObservation>
EngineStatePublisher::observation_locked(uint64_t now_ms,
                                         uint64_t after_sequence) const {
  if (!load_changes_ || load_changes_->first_change_ms > now_ms) {
    return std::nullopt;
  }
  // A burst can outpace one Router's long-poll renewal. Include the oldest
  // provably contiguous change since its cursor and charge the entire suffix
  // from that time. Never bridge a ledger gap or consume another reader's data.
  auto changes = *load_changes_;
  if (after_sequence != 0 && changes.first_sequence != 0) {
    for (auto it = recent_changes_.rbegin(); it != recent_changes_.rend();
         ++it) {
      if (it->production <= after_sequence) {
        break;
      }
      const auto& previous = it->changes;
      if (previous.last_sequence == changes.last_sequence) {
        continue;
      }
      if (previous.last_sequence != changes.first_sequence - 1 ||
          previous.first_change_ms > changes.first_change_ms) {
        break;
      }
      changes.first_sequence = previous.first_sequence;
      changes.first_change_ms = previous.first_change_ms;
    }
  }
  proto::SchedulerLoadChangeObservation observation;
  observation.set_contract_version(1);
  observation.set_production_sequence(sequence_);
  observation.set_first_sequence(changes.first_sequence);
  observation.set_last_sequence(changes.last_sequence);
  if (changes.first_sequence != 0 && changes.first_change_ms != 0) {
    // Difference of two rounded local clocks can undercount by less than 1ms.
    observation.set_first_change_age_ms(now_ms - changes.first_change_ms + 1);
  }
  return observation;
}

namespace {

void append_contract_value(std::string_view value, std::string* contract) {
  contract->append(std::to_string(value.size()));
  contract->push_back(':');
  contract->append(value);
}

template <typename Value>
void append_numeric_contract_value(Value value, std::string* contract) {
  append_contract_value(std::to_string(value), contract);
}

std::string lowercase_ascii(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](char character) {
    return static_cast<char>(
        std::tolower(static_cast<unsigned char>(character)));
  });
  return value;
}

std::optional<proto::EngineRole> native_engine_role(
    const InstanceInfo& instance_info) {
  const InstanceRole role(instance_info.type);
  if (role == InstanceRole::PREFILL) {
    return proto::ENGINE_ROLE_PREFILL;
  }
  if (role == InstanceRole::DECODE) {
    return proto::ENGINE_ROLE_DECODE;
  }
  if (role == InstanceRole::DEFAULT) {
    return proto::ENGINE_ROLE_AGGREGATED;
  }
  return std::nullopt;
}

std::string tokenizer_contract(const TokenizerArgs& args) {
  std::string contract;
  append_contract_value(args.tokenizer_type(), &contract);
  append_contract_value(args.vocab_file(), &contract);
  append_contract_value(args.pattern(), &contract);
  append_contract_value(args.chat_template(), &contract);
  append_contract_value(args.tokenizer_class(), &contract);
  append_contract_value(args.bos_token(), &contract);
  append_contract_value(args.eos_token(), &contract);
  append_contract_value(args.pad_token(), &contract);
  append_numeric_contract_value(args.add_bos_token(), &contract);
  append_numeric_contract_value(args.add_eos_token(), &contract);
  for (const SpecialToken& token : args.special_tokens()) {
    append_contract_value(token.first, &contract);
    append_numeric_contract_value(token.second, &contract);
  }
  for (const std::string& token : args.visible_special_tokens()) {
    append_contract_value(token, &contract);
  }
  if (!args.reasoning_end_token().empty()) {
    append_contract_value(args.reasoning_end_token(), &contract);
  }
  for (const std::string& token : args.prefix_tokens()) {
    append_contract_value(token, &contract);
  }
  return contract;
}

std::string renderer_contract(const TokenizerArgs& tokenizer,
                              const ModelConfig& model) {
  std::string contract = tokenizer_contract(tokenizer);
  append_contract_value(model.backend(), &contract);
  append_contract_value(model.task(), &contract);
  append_contract_value(model.model_impl(), &contract);
  append_contract_value(model.reasoning_parser(), &contract);
  append_contract_value(model.tool_call_parser(), &contract);
  append_numeric_contract_value(model.use_cpp_chat_template(), &contract);
  return contract;
}

// Fingerprint the physical cache this Engine allocated. Service admission
// only requires the resulting digest to be present; Prefill and Decode may
// differ because block size, manager types, and compression are local.
std::string kv_layout_contract(const ModelArgs& args,
                               const BlockManagerPool::Options& options) {
  std::string contract;
  append_contract_value(args.model_type(), &contract);
  append_contract_value(args.dtype(), &contract);
  append_numeric_contract_value(args.n_layers(), &contract);
  append_numeric_contract_value(args.n_heads(), &contract);
  append_numeric_contract_value(args.n_kv_heads().value_or(args.n_heads()),
                                &contract);
  append_numeric_contract_value(args.head_dim(), &contract);
  append_numeric_contract_value(args.enable_mla(), &contract);
  append_numeric_contract_value(args.kv_lora_rank(), &contract);
  append_numeric_contract_value(args.window_size(), &contract);
  append_numeric_contract_value(options.kv_block_size(), &contract);
  if (options.block_pools().empty()) {
    append_numeric_contract_value(static_cast<int32_t>(BlockType::KV),
                                  &contract);
  } else {
    for (const auto& [block_type, num_blocks] : options.block_pools()) {
      (void)num_blocks;
      append_numeric_contract_value(static_cast<int32_t>(block_type),
                                    &contract);
      if (block_type == BlockType::KV) {
        append_numeric_contract_value(options.kv_block_size(), &contract);
      } else if (block_type == BlockType::SWA) {
        append_numeric_contract_value(options.swa_block_size(), &contract);
        append_numeric_contract_value(options.sliding_window_size(), &contract);
      } else if (block_type == BlockType::LINEAR) {
        append_numeric_contract_value(options.linear_checkpoint_stride(),
                                      &contract);
      }
    }
  }
  // Hash the loaded model ratios, not the block-manager copy. The same cache
  // groups with different compression must not share a layout digest.
  for (const int32_t ratio : args.compress_ratios()) {
    append_numeric_contract_value(ratio, &contract);
  }
  return contract;
}

std::vector<std::string> cache_groups(const BlockManagerPool& pool) {
  // Manager implementation IDs are not logical cache identities. Advertise
  // the actual pool leaves.
  const auto utilization = pool.block_utilization_by_type_per_dp();
  CHECK(!utilization.empty());
  std::vector<std::string> groups;
  groups.reserve(utilization.front().size());
  for (const auto& [block_type, unused_usage] : utilization.front()) {
    if (block_type == BlockType::EMBEDDING) {
      continue;
    }
    groups.emplace_back("group:" + std::to_string(cache_group_id(block_type)));
  }
  std::sort(groups.begin(), groups.end());
  return groups;
}

std::string head_shard_mapping_contract(const ModelArgs& args,
                                        uint32_t tp,
                                        uint32_t dp,
                                        uint32_t cp,
                                        uint32_t kv_split_size) {
  std::string contract;
  append_numeric_contract_value(args.n_heads(), &contract);
  append_numeric_contract_value(args.n_kv_heads().value_or(args.n_heads()),
                                &contract);
  append_numeric_contract_value(args.head_dim(), &contract);
  append_numeric_contract_value(tp, &contract);
  append_numeric_contract_value(dp, &contract);
  append_numeric_contract_value(cp, &contract);
  append_numeric_contract_value(kv_split_size, &contract);
  return contract;
}

std::string scheduler_policy_contract(const SchedulerConfig& scheduler) {
  std::string contract;
  append_contract_value(scheduler.priority_strategy(), &contract);
  append_numeric_contract_value(scheduler.enable_schedule_overlap(), &contract);
  append_numeric_contract_value(scheduler.enable_chunked_prefill(), &contract);
  append_numeric_contract_value(scheduler.max_tokens_per_chunk_for_prefill(),
                                &contract);
  append_numeric_contract_value(scheduler.enable_mix_batch(), &contract);
  append_numeric_contract_value(scheduler.enable_online_preempt_offline(),
                                &contract);
  return contract;
}

struct NativeTopology {
  uint32_t tp = 0;
  uint32_t dp = 0;
  uint32_t cp = 0;
  uint32_t ep = 0;
};

std::optional<NativeTopology> validate_native_topology(
    const InstanceInfo& instance_info,
    size_t device_count,
    bool last_cp_rank_only,
    std::string* error) {
  const ParallelConfig& parallel = ParallelConfig::get_instance();
  if (parallel.tp_size() <= 0 || parallel.dp_size() <= 0 ||
      parallel.ep_size() <= 0 || parallel.cp_size() <= 0 ||
      parallel.tp_size() >
          static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    set_error("Native V2 parallel topology is invalid", error);
    return std::nullopt;
  }
  if (instance_info.dp_size != parallel.dp_size()) {
    set_error("Native V2 runtime and registered DP topology disagree", error);
    return std::nullopt;
  }
  const uint32_t dp = static_cast<uint32_t>(parallel.dp_size());
  if (last_cp_rank_only) {
    const uint64_t expected_device_count =
        static_cast<uint64_t>(dp) * static_cast<uint64_t>(parallel.tp_size());
    if (device_count == 0 ||
        device_count > std::numeric_limits<uint32_t>::max() ||
        device_count != expected_device_count) {
      set_error("Native V2 observed worker topology is invalid", error);
      return std::nullopt;
    }
    return NativeTopology{
        .tp = static_cast<uint32_t>(parallel.tp_size()),
        .dp = dp,
        .cp = 1,
        .ep = static_cast<uint32_t>(parallel.ep_size()),
    };
  }
  const uint32_t cp = static_cast<uint32_t>(parallel.cp_size());
  const uint64_t dp_cp_size = static_cast<uint64_t>(dp) * cp;
  if (device_count == 0 ||
      device_count > std::numeric_limits<uint32_t>::max() ||
      device_count % dp_cp_size != 0) {
    set_error("Native V2 observed worker topology is invalid", error);
    return std::nullopt;
  }
  return NativeTopology{
      .tp = static_cast<uint32_t>(device_count / dp_cp_size),
      .dp = dp,
      .cp = cp,
      .ep = static_cast<uint32_t>(parallel.ep_size()),
  };
}

ProviderDescriptorConfig make_provider_descriptor_config(
    const InstanceInfo& instance_info,
    proto::EngineRole role,
    const NativeTopology& topology,
    const Engine& engine,
    uint32_t hash_version,
    std::vector<std::string> api_features) {
  const ModelConfig& model_config = ModelConfig::get_instance();
  const ModelArgs& model_args = engine.model_args();
  const TokenizerArgs& tokenizer_args = engine.tokenizer_args();
  const std::string& model_revision = model_config.model_revision();
  const std::string runtime_version = XLLM_BUILD_VERSION;
  const std::string hardware_runtime_version =
      Platform::type_str() + ";torch=" + std::to_string(TORCH_VERSION_MAJOR) +
      "." + std::to_string(TORCH_VERSION_MINOR) + "." +
      std::to_string(TORCH_VERSION_PATCH);
  const std::string model_dtype =
      model_args.dtype().empty() ? "unspecified" : model_args.dtype();
  return ProviderDescriptorConfig{
      .engine_uid = instance_info.name,
      .instance_pool_id = DistributedConfig::get_instance().instance_pool_id(),
      .api_address = instance_info.name,
      .role = role,
      .runtime_version = runtime_version,
      .hardware_runtime_version = hardware_runtime_version,
      .model_revision = model_revision,
      .tokenizer_revision = model_revision,
      .chat_template_contract = tokenizer_args.chat_template(),
      .renderer_contract = renderer_contract(tokenizer_args, model_config),
      .quantization = "model-dtype=" + model_dtype,
      .soc = Platform::type_str(),
      .device_count =
          static_cast<uint32_t>(topology.tp) * topology.dp * topology.cp,
      .tp = topology.tp,
      .dp = topology.dp,
      .pp = 1,
      .ep = topology.ep,
      .cp = topology.cp,
      .super_node_id =
          util::get_optional_string_env("EA_SUPER_POD_ID").value_or(""),
      .hash_version = hash_version,
      .api_features = std::move(api_features),
  };
}

std::optional<std::vector<std::string>> native_api_features(
    std::string* error) {
  const ModelConfig& model_config = ModelConfig::get_instance();
  std::vector<std::string> api_features =
      api_features_for_backend(model_config.backend());
  if (api_features.empty()) {
    set_error("Native V2 serving backend is unknown for API features", error);
    return std::nullopt;
  }
  return api_features;
}

void copy_store_probe_bytes(
    const std::vector<std::string>& values,
    google::protobuf::RepeatedPtrField<std::string>* target) {
  target->Clear();
  target->Reserve(static_cast<int32_t>(values.size()));
  for (const std::string& value : values) {
    *target->Add() = value;
  }
}

void copy_store_probe_key_groups(const StoreProbeKeyGroups& keys,
                                 proto::StoreProbeKeyGroups* target) {
  copy_store_probe_bytes(keys.kv, target->mutable_kv());
  copy_store_probe_bytes(keys.linear, target->mutable_linear());
  copy_store_probe_bytes(keys.swa, target->mutable_swa());
}

void store_probe_manifest_to_provider(const StoreProbeManifest& manifest,
                                      proto::KVDescriptor* descriptor) {
  proto::StoreProbeManifest* target = descriptor->mutable_store_probe();
  copy_store_probe_bytes(manifest.required_key_prefixes,
                         target->mutable_required_key_prefixes());
  if (manifest.physical_block_size > 0) {
    target->set_physical_block_size(manifest.physical_block_size);
  }
  if (has_grouped_store_probe_keys(manifest)) {
    copy_store_probe_key_groups(manifest.grouped_keys,
                                target->mutable_grouped_keys());
  }
  if (manifest.linear_checkpoint_alignment > 0) {
    target->set_linear_checkpoint_alignment(
        manifest.linear_checkpoint_alignment);
  }
  if (manifest.swa_block_size > 0) {
    target->set_swa_block_size(manifest.swa_block_size);
  }
  if (manifest.swa_window_blocks > 0) {
    target->set_swa_window_blocks(manifest.swa_window_blocks);
  }
}

StoreProbeManifest collect_store_probe_manifest(
    proto::EngineRole role,
    const Engine& engine,
    const BlockManagerPool& block_manager_pool) {
  // Store restore hints are published only by roles that admit requests. Keep
  // the observed keys and reporting DP geometry behind one registration seam.
  if (role == proto::ENGINE_ROLE_DECODE) {
    return {};
  }
  return block_manager_pool.store_probe_manifest(engine.store_key_prefixes());
}

}  // namespace

std::optional<ProviderDescriptorConfig>
collect_native_provider_descriptor_config(
    const InstanceInfo& instance_info,
    const Engine& engine,
    const BlockManagerPool& block_manager_pool,
    std::string* error) {
  if (error != nullptr) {
    error->clear();
  }
  const std::optional<proto::EngineRole> role =
      native_engine_role(instance_info);
  if (!role.has_value()) {
    return std::nullopt;
  }
  const DisaggPDConfig& disagg = DisaggPDConfig::get_instance();
  const bool aggregated = *role == proto::ENGINE_ROLE_AGGREGATED;
  if (aggregated) {
    if (disagg.enable_disagg_pd()) {
      return std::nullopt;
    }
  } else if (!disagg.enable_disagg_pd() ||
             disagg.kv_cache_transfer_mode() != "PUSH") {
    return std::nullopt;
  }

  const ParallelConfig& parallel = ParallelConfig::get_instance();
  const uint64_t dp_cp_size = static_cast<uint64_t>(parallel.dp_size()) *
                              static_cast<uint64_t>(parallel.cp_size());
  const uint64_t configured_device_count =
      static_cast<uint64_t>(parallel.tp_size()) * dp_cp_size;
  const size_t device_count = aggregated
                                  ? static_cast<size_t>(configured_device_count)
                                  : instance_info.cluster_ids.size();
  const bool last_cp_rank_only =
      !aggregated &&
      Platform::is_cp_kv_complete_on_last_rank(
          parallel.cp_size(), parallel.kv_split_size_effective());
  const std::optional<NativeTopology> topology = validate_native_topology(
      instance_info, device_count, last_cp_rank_only, error);
  if (!topology.has_value()) {
    return std::nullopt;
  }
  const std::optional<NativeHashVersion> hash_version = native_hash_version(
      block_manager_pool.options().num_lookahead_tokens(), error);
  if (!hash_version.has_value()) {
    return std::nullopt;
  }
  const int32_t kv_split_size = parallel.kv_split_size_effective();
  if (!kv_split_fits_cp_topology(
          parallel.cp_size(), topology->tp, kv_split_size) &&
      !kv_split_spans_cp_tp(parallel.cp_size(), topology->tp, kv_split_size)) {
    if (error != nullptr) {
      *error = "Native V2 effective KV split topology is invalid";
    }
    return std::nullopt;
  }

  const ModelConfig& model_config = ModelConfig::get_instance();
  const ModelArgs& model_args = engine.model_args();
  const SchedulerConfig& scheduler = SchedulerConfig::get_instance();
  if (block_manager_pool.block_size() <= 0 ||
      scheduler.max_seqs_per_batch() <= 0 ||
      scheduler.max_tokens_per_batch() <= 0) {
    if (error != nullptr) {
      *error = "Native V2 cache or scheduler capacity is invalid";
    }
    return std::nullopt;
  }
  std::optional<std::vector<std::string>> api_features =
      native_api_features(error);
  if (!api_features.has_value()) {
    return std::nullopt;
  }
  if (aggregated &&
      MultimodalConfig::get_instance().embedding_receive_pool_size() > 0) {
    // Service routes Encoder outputs only to aggregated Engines that
    // publish this feature.
    api_features->emplace_back(kEmbeddingReceiveApiFeature);
  }

  if (aggregated && model_config.enable_qwen3_reranker() &&
      parallel.cp_size() == 1 && !scheduler.enable_schedule_overlap() &&
      SpeculativeConfig::get_instance().num_speculative_tokens() == 0 &&
      !has_linear_attention_layers(model_args)) {
    api_features->emplace_back("rerank_v2_ordered_prompt_v1");
  }

  ProviderDescriptorConfig config =
      make_provider_descriptor_config(instance_info,
                                      *role,
                                      *topology,
                                      engine,
                                      static_cast<uint32_t>(*hash_version),
                                      std::move(*api_features));

  const KVCacheConfig& kv_cache = KVCacheConfig::get_instance();
  config.kv_layout_contract =
      kv_layout_contract(model_args, block_manager_pool.options());
  config.kv_cache_dtype = kv_cache.kv_cache_dtype();
  config.block_size = static_cast<uint32_t>(block_manager_pool.block_size());
  config.hash_seed = kv_cache.xxh3_128bits_seed();
  config.store_probe =
      collect_store_probe_manifest(*role, engine, block_manager_pool);
  config.cache_groups = cache_groups(block_manager_pool);
  config.supports_prefix_events =
      block_manager_pool.options().enable_prefix_cache();
  const auto& pool = block_manager_pool.options();
  config.prefix_hash_block_size =
      static_cast<uint32_t>(pool.physical_kv_block_size());
  if (pool.enable_prefix_cache() && !pool.instance_is_decode() &&
      *role != proto::ENGINE_ROLE_DECODE) {
    if (pool.block_pools().contains(BlockType::LINEAR)) {
      config.linear_checkpoint_stride =
          static_cast<uint32_t>(block_manager_pool.linear_checkpoint_stride());
    }
    if (pool.block_pools().contains(BlockType::SWA)) {
      auto& layout = config.swa_prefix.emplace();
      layout.set_block_size(pool.swa_block_size());
      layout.set_window_blocks(pool.swa_blocks_per_seq());
      layout.set_restore_alignment(block_manager_pool.prefix_unit_size());
      if (pool.enable_swa_prefix_replay()) {
        layout.set_replay_tokens(pool.sliding_window_size());
      }
    }
  }
  config.head_shard_mapping_contract =
      head_shard_mapping_contract(model_args,
                                  topology->tp,
                                  topology->dp,
                                  topology->cp,
                                  static_cast<uint32_t>(kv_split_size));
  config.connector = lowercase_ascii(disagg.kv_cache_transfer_mode());
  config.connector_version = "builtin-" + config.runtime_version;
  config.scheduler_class = aggregated ? "continuous" : "disagg_pd";
  config.max_num_seqs = static_cast<uint32_t>(scheduler.max_seqs_per_batch());
  config.max_num_batched_tokens =
      static_cast<uint64_t>(scheduler.max_tokens_per_batch());
  config.scheduler_policy_contract = scheduler_policy_contract(scheduler);
  config.supports_local_prefill_decode = *role == proto::ENGINE_ROLE_DECODE &&
                                         scheduler.enable_chunked_prefill() &&
                                         scheduler.enable_mix_batch();
  config.supports_prefill_only = *role == proto::ENGINE_ROLE_PREFILL;
  return config;
}

std::optional<ProviderDescriptorConfig>
collect_encoder_provider_descriptor_config(const InstanceInfo& instance_info,
                                           const Engine& engine,
                                           std::string* error) {
  if (error != nullptr) {
    error->clear();
  }
  if (InstanceRole(instance_info.type) != InstanceRole::ENCODER) {
    set_error("Encoder registration requires the ENCODER role", error);
    return std::nullopt;
  }
  const size_t device_count = engine.device_count();
  const std::optional<NativeTopology> topology = validate_native_topology(
      instance_info, device_count, /*last_cp_rank_only=*/false, error);
  if (!topology.has_value()) {
    return std::nullopt;
  }
  const SchedulerConfig& scheduler = SchedulerConfig::get_instance();
  if (scheduler.max_seqs_per_batch() <= 0 ||
      scheduler.max_tokens_per_batch() <= 0) {
    set_error("Native V2 scheduler capacity is invalid", error);
    return std::nullopt;
  }
  // An encoder descriptor carries no api_features; the builder drops them.
  return make_provider_descriptor_config(instance_info,
                                         proto::ENGINE_ROLE_ENCODER,
                                         *topology,
                                         engine,
                                         /*hash_version=*/0,
                                         /*api_features=*/{});
}

std::optional<ProviderDescriptorConfig>
collect_native_task_provider_descriptor_config(
    const InstanceInfo& instance_info,
    const Engine& engine,
    uint32_t device_count,
    uint32_t tp_size,
    std::string* error) {
  if (error != nullptr) {
    error->clear();
  }
  const ModelConfig& model_config = ModelConfig::get_instance();
  if (EngineType(model_config.backend()) != EngineType::DIT) {
    set_error("Native task registration requires a DiT backend", error);
    return std::nullopt;
  }
  if (instance_info.name.empty() || device_count == 0 || tp_size == 0) {
    set_error("Native task identity or topology is invalid", error);
    return std::nullopt;
  }
  const std::string& model_revision = model_config.model_revision();
  if (model_revision.empty()) {
    set_error("Native task model revision is empty", error);
    return std::nullopt;
  }
  // The existing api_service owns all DiT request parsing and execution.
  // Registration advertises only the endpoint routed by xllm-service; do not
  // claim the backend's other media capabilities here.
  std::vector<std::string> api_features = {"image_generation"};

  const std::string runtime_version = XLLM_BUILD_VERSION;
  const std::string hardware_runtime_version =
      Platform::type_str() + ";torch=" + std::to_string(TORCH_VERSION_MAJOR) +
      "." + std::to_string(TORCH_VERSION_MINOR) + "." +
      std::to_string(TORCH_VERSION_PATCH);
  const std::string model_dtype = engine.model_args().dtype().empty()
                                      ? "unspecified"
                                      : engine.model_args().dtype();
  constexpr std::string_view kTaskNoKvContract = "task-no-kv-v1";
  constexpr std::string_view kTaskRendererContract =
      "xllm-dit-task-renderer-v1";
  constexpr std::string_view kTaskSchedulerContract = "dit-one-shot-v1";

  return ProviderDescriptorConfig{
      .task_only = true,
      .engine_uid = instance_info.name,
      .instance_pool_id = DistributedConfig::get_instance().instance_pool_id(),
      .api_address = instance_info.name,
      .role = proto::ENGINE_ROLE_AGGREGATED,
      .runtime_version = runtime_version,
      .hardware_runtime_version = hardware_runtime_version,
      .model_revision = model_revision,
      .tokenizer_revision = model_revision,
      .chat_template_contract = std::string(kTaskRendererContract),
      .renderer_contract = std::string(kTaskRendererContract),
      .quantization = "model-dtype=" + model_dtype,
      .soc = Platform::type_str(),
      .device_count = device_count,
      .tp = tp_size,
      .dp = 1,
      .pp = 1,
      .ep = 1,
      .cp = 1,
      .super_node_id =
          util::get_optional_string_env("EA_SUPER_POD_ID").value_or(""),
      .kv_layout_contract = std::string(kTaskNoKvContract),
      .kv_cache_dtype = "none",
      .block_size = 1,
      .hash_version = 0,
      .hash_seed = 0,
      .cache_isolation_domain = "",
      .cache_groups = {},
      .head_shard_mapping_contract = std::string(kTaskNoKvContract),
      .connector = "none",
      .connector_version = "builtin-" + runtime_version,
      .scheduler_class = "dit_one_shot",
      .max_num_seqs = 1,
      .max_num_batched_tokens = 1,
      .scheduler_policy_contract = std::string(kTaskSchedulerContract),
      .supports_local_prefill_decode = false,
      .supports_prefill_only = false,
      .api_features = std::move(api_features),
  };
}

}  // namespace xllm
