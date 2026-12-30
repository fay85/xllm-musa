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

#include "core/framework/config/distributed_config.h"

#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"

DEFINE_string(master_node_addr,
              "127.0.0.1:19888",
              "The master address for multi-node distributed serving(e.g. "
              "10.18.1.1:9999).");

DEFINE_int32(nnodes, 1, "The number of multi-nodes.");

DEFINE_int32(node_rank, 0, "The node rank.");

DEFINE_string(etcd_addr, "", "Etcd address for save instance meta info.");

DEFINE_string(etcd_namespace,
              "",
              "Optional etcd namespace prefix for all xllm keys, e.g. prod-a.");

DEFINE_string(control_plane_shard_id,
              "default",
              "Static ModelPool/tenant-quota xllm-service control-plane "
              "shard id. The default retains the legacy master key.");

DEFINE_bool(enable_service_routing,
            false,
            "Whether to use xllm service routing.");

DEFINE_string(instance_pool_id,
              "",
              "Instance pool advertised to xllm-service. Must match the "
              "Service pool configuration; empty keeps unpooled registration.");

DEFINE_double(heart_beat_interval,
              0.5,
              "Heartbeat and membership reconcile interval in seconds.");

DEFINE_int32(etcd_ttl,
             60,
             "Engine membership lease TTL in seconds; service routing "
             "requires at least 15 seconds. A busy rank can stall the "
             "keepalive RPC for longer than 15 seconds.");

DEFINE_int32(engine_state_zmq_port_offset,
             xllm::DistributedConfig::kAutoEngineState,
             "KV events only. Auto (-1) tries inference port + 1000 on P/D "
             "and keeps BRPC on failure. Zero disables the extra listener.");

DEFINE_int32(kv_event_publish_interval_ms,
             5,
             "KV journal publication cadence in milliseconds (1-20). "
             "Independent of EngineState sampling and idle heartbeats.");

DEFINE_int32(
    engine_state_sample_interval_ms,
    xllm::DistributedConfig::kAutoEngineState,
    "State sampling in ms (1-1000). Auto (-1) uses 10 ms for P/D "
    "and heartbeat sampling otherwise. Zero forces heartbeat sampling.");

namespace xllm {

void DistributedConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(master_node_addr);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(nnodes);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(node_rank);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(etcd_addr);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(etcd_namespace);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(control_plane_shard_id);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_service_routing);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(instance_pool_id);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(heart_beat_interval);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(engine_state_sample_interval_ms);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(kv_event_publish_interval_ms);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(engine_state_zmq_port_offset);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(etcd_ttl);
}

void DistributedConfig::from_json(const JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(master_node_addr);
  XLLM_CONFIG_ASSIGN_FROM_JSON(nnodes);
  // don't read rank-related config
  // XLLM_CONFIG_ASSIGN_FROM_JSON(node_rank);
  XLLM_CONFIG_ASSIGN_FROM_JSON(etcd_addr);
  XLLM_CONFIG_ASSIGN_FROM_JSON(etcd_namespace);
  XLLM_CONFIG_ASSIGN_FROM_JSON(control_plane_shard_id);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_service_routing);
  XLLM_CONFIG_ASSIGN_FROM_JSON(instance_pool_id);
  XLLM_CONFIG_ASSIGN_FROM_JSON(heart_beat_interval);
  XLLM_CONFIG_ASSIGN_FROM_JSON(engine_state_sample_interval_ms);
  XLLM_CONFIG_ASSIGN_FROM_JSON(kv_event_publish_interval_ms);
  XLLM_CONFIG_ASSIGN_FROM_JSON(engine_state_zmq_port_offset);
  XLLM_CONFIG_ASSIGN_FROM_JSON(etcd_ttl);
}

void DistributedConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const DistributedConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, master_node_addr);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(config_json, default_config, nnodes);
  // don't dump rank-related config
  //   APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
  //       config_json, default_config, node_rank);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, etcd_addr);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, etcd_namespace);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, control_plane_shard_id);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_service_routing);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, instance_pool_id);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, heart_beat_interval);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, engine_state_sample_interval_ms);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, kv_event_publish_interval_ms);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, engine_state_zmq_port_offset);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, etcd_ttl);
}

DistributedConfig& DistributedConfig::get_instance() {
  static DistributedConfig config;
  return config;
}

void DistributedConfig::initialize() {
  from_flags();
  if (const auto& json_config = config::get_parsed_json_config()) {
    from_json(*json_config);
  }
}

}  // namespace xllm
