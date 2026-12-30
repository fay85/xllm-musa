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

#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <string>

#include "core/common/macros.h"
#include "core/framework/config/option_category.h"

namespace xllm {

class JsonReader;

class DistributedConfig final {
 public:
  // Resolve automatic sampling and transport once the runtime knows the cache.
  static constexpr int32_t kAutoEngineState = -1;

  DistributedConfig() = default;
  ~DistributedConfig() = default;

  static DistributedConfig& get_instance();

  void from_flags();
  void from_json(const JsonReader& json);
  void append_config_json(nlohmann::ordered_json& config_json) const;
  void initialize();

  [[nodiscard]] static const OptionCategory& option_category() {
    static const OptionCategory kOptionCategory = {
        "DISTRIBUTED OPTIONS",
        {"master_node_addr",
         "nnodes",
         "node_rank",
         "etcd_addr",
         "etcd_namespace",
         "control_plane_shard_id",
         "enable_service_routing",
         "instance_pool_id",
         "heart_beat_interval",
         "engine_state_sample_interval_ms",
         "kv_event_publish_interval_ms",
         "engine_state_zmq_port_offset",
         "etcd_ttl"}};
    return kOptionCategory;
  }

  PROPERTY(std::string, master_node_addr) = "127.0.0.1:19888";

  PROPERTY(int32_t, nnodes) = 1;

  PROPERTY(int32_t, node_rank) = 0;

  PROPERTY(std::string, etcd_addr);

  PROPERTY(std::string, etcd_namespace);

  PROPERTY(std::string, control_plane_shard_id) = "default";

  PROPERTY(bool, enable_service_routing) = false;

  // Startup-scoped deployment membership; empty keeps unpooled registration.
  PROPERTY(std::string, instance_pool_id) = "";

  PROPERTY(double, heart_beat_interval) = 0.5;

  // Explicit zero keeps heartbeat-only sampling or disables the ZMQ listener.
  PROPERTY(int32_t, engine_state_sample_interval_ms) = kAutoEngineState;
  // A fixed window bounds batching delay even under continuous writes.
  PROPERTY(int32_t, kv_event_publish_interval_ms) = 5;
  PROPERTY(int32_t, engine_state_zmq_port_offset) = kAutoEngineState;

  // 15 seconds expires while a rank is inside a long device step and cannot
  // service the keepalive RPC. The lease has to outlast that stall.
  PROPERTY(int32_t, etcd_ttl) = 60;
};

}  // namespace xllm
