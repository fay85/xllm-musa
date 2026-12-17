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

#include "core/framework/config/disagg_pd_config.h"

#include <glog/logging.h>

#include <string>

#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/scheduler_config.h"

DEFINE_bool(enable_disagg_pd,
            false,
            "Whether to enable disaggregated prefill and decode execution.");

DEFINE_int32(disagg_pd_port, 7777, "Port for brpc disagg pd server.");

DEFINE_int32(pd_decode_admission_timeout_ms,
             30000,
             "Total time in milliseconds for Prefill to wait for Decode KV "
             "admission, including queueing and retries. Must be positive.");

DEFINE_int32(pd_reservation_ttl_seconds,
             300,
             "Maximum time in seconds a Decode instance holds a waiting KV "
             "reservation without receiving FirstGeneration before reclaiming "
             "it in PULL mode; ignored in PUSH mode because a live sender may "
             "still write reused blocks. 0 disables TTL expiration.");

DEFINE_string(
    instance_role,
    "DEFAULT",
    "The role of instance(e.g. DEFAULT, ENCODER, PREFILL, DECODE, MIX).");

DEFINE_string(kv_cache_transfer_mode,
              "PUSH",
              "The mode of kv cache transfer(e.g. PUSH, PULL).");

DEFINE_int32(kv_unsafe_lease_seconds,
             60,
             "How long a Decode instance keeps the target blocks of a request "
             "whose PUSH transfer ended without a retirement proof before "
             "returning them to the pool.");

DEFINE_int32(transfer_listen_port, 26000, "The KVCacheTranfer listen port.");

DEFINE_bool(kv_push_dst_rotate,
            false,
            "Rotate the dst-worker traversal order in push_kv_blocks per "
            "KV-split rank to spread incast across D workers.");

namespace xllm {

void DisaggPDConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_disagg_pd);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(disagg_pd_port);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(pd_decode_admission_timeout_ms);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(pd_reservation_ttl_seconds);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(instance_role);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(kv_cache_transfer_mode);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(kv_unsafe_lease_seconds);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(transfer_listen_port);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(kv_push_dst_rotate);
}

void DisaggPDConfig::from_json(const JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_disagg_pd);
  XLLM_CONFIG_ASSIGN_FROM_JSON(disagg_pd_port);
  XLLM_CONFIG_ASSIGN_FROM_JSON(pd_decode_admission_timeout_ms);
  XLLM_CONFIG_ASSIGN_FROM_JSON(pd_reservation_ttl_seconds);
  // instance role is different for prefill and decode instances, so we don't
  // need to assign it from json XLLM_CONFIG_ASSIGN_FROM_JSON(instance_role);
  XLLM_CONFIG_ASSIGN_FROM_JSON(kv_cache_transfer_mode);
  XLLM_CONFIG_ASSIGN_FROM_JSON(kv_unsafe_lease_seconds);
  XLLM_CONFIG_ASSIGN_FROM_JSON(transfer_listen_port);
}

void DisaggPDConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const DisaggPDConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_disagg_pd);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, disagg_pd_port);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, pd_decode_admission_timeout_ms);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, pd_reservation_ttl_seconds);
  // we don't need to append it to config json for prefill and decode instances
  //  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
  //      config_json, default_config, instance_role);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, kv_cache_transfer_mode);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, kv_unsafe_lease_seconds);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, transfer_listen_port);
}

DisaggPDConfig& DisaggPDConfig::get_instance() {
  static DisaggPDConfig config;
  return config;
}

void DisaggPDConfig::initialize() {
  from_flags();
  if (const auto& json_config = config::get_parsed_json_config()) {
    from_json(*json_config);
  }
  CHECK_GT(pd_decode_admission_timeout_ms(), 0)
      << "pd_decode_admission_timeout_ms must be positive";
  CHECK_GE(pd_reservation_ttl_seconds(), 0)
      << "pd_reservation_ttl_seconds must be non-negative";
  // A non-positive lease would return unsafely written blocks to the pool
  // immediately, silently disabling the protection.
  CHECK_GT(kv_unsafe_lease_seconds(), 0)
      << "kv_unsafe_lease_seconds must be positive";
}

void DisaggPDConfig::normalize_mlu(KVCacheConfig& kv_cache_config,
                                   SchedulerConfig& scheduler_config) {
  if (kv_cache_config.kv_cache_dtype() != "auto") {
    LOG(WARNING) << "MLU disaggregated PD requires kv_cache_dtype=auto; "
                 << "forcing from " << kv_cache_config.kv_cache_dtype()
                 << " to auto.";
    kv_cache_config.kv_cache_dtype("auto");
  }
  if (scheduler_config.enable_schedule_overlap()) {
    LOG(WARNING) << "MLU disaggregated PD does not support schedule overlap; "
                 << "forcing enable_schedule_overlap=false.";
    scheduler_config.enable_schedule_overlap(false);
  }
}

void DisaggPDConfig::normalize_dcu(SchedulerConfig& scheduler_config) {
  if (kv_cache_transfer_mode() != "PUSH" &&
      kv_cache_transfer_mode() != "PULL") {
    LOG(WARNING) << "DCU disaggregated PD supports "
                 << "kv_cache_transfer_mode=PUSH or PULL; forcing from "
                 << kv_cache_transfer_mode() << " to PUSH.";
    kv_cache_transfer_mode("PUSH");
  }
  if (scheduler_config.enable_schedule_overlap()) {
    LOG(WARNING) << "DCU disaggregated PD does not support schedule overlap; "
                 << "forcing enable_schedule_overlap=false.";
    scheduler_config.enable_schedule_overlap(false);
  }
}

}  // namespace xllm
