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
class KVCacheConfig;
class SchedulerConfig;

class DisaggPDConfig final {
 public:
  DisaggPDConfig() = default;
  ~DisaggPDConfig() = default;

  static DisaggPDConfig& get_instance();

  void from_flags();
  void from_json(const JsonReader& json);
  void append_config_json(nlohmann::ordered_json& config_json) const;
  void initialize();
  void normalize_mlu(KVCacheConfig& kv_cache_config,
                     SchedulerConfig& scheduler_config);
  void normalize_dcu(SchedulerConfig& scheduler_config);

  [[nodiscard]] static const OptionCategory& option_category() {
    static const OptionCategory kOptionCategory = {
        "DISAGGREGATED PREFILL-DECODE OPTIONS",
        {"enable_disagg_pd",
         "disagg_pd_port",
         "pd_decode_admission_timeout_ms",
         "pd_reservation_ttl_seconds",
         "instance_role",
         "kv_cache_transfer_mode",
         "kv_unsafe_lease_seconds",
         "transfer_listen_port"}};
    return kOptionCategory;
  }

  PROPERTY(bool, enable_disagg_pd) = false;

  PROPERTY(int32_t, disagg_pd_port) = 7777;

  PROPERTY(int32_t, pd_decode_admission_timeout_ms) = 30000;

  // Maximum time Decode holds a waiting KV reservation without receiving
  // FirstGeneration before reclaiming it in PULL mode. Ignored in PUSH mode
  // because a live Prefill may still issue RDMA writes to reused target
  // blocks; PUSH relies on Prefill liveness/incarnation fencing and explicit
  // ReleaseReservation. Zero disables TTL expiration.
  PROPERTY(int32_t, pd_reservation_ttl_seconds) = 300;

  PROPERTY(std::string, instance_role) = "DEFAULT";

  PROPERTY(std::string, kv_cache_transfer_mode) = "PUSH";

  // Decode holds the target blocks of a request whose PUSH transfer ended
  // without a retirement proof (timeout or failed batch retirement) for this
  // long instead of returning them to the pool immediately. Covers the window
  // in which the sender may still write those buffers; after it expires the
  // residual hardware hazard is accepted.
  PROPERTY(int32_t, kv_unsafe_lease_seconds) = 60;

  PROPERTY(int32_t, transfer_listen_port) = 26000;

  PROPERTY(bool, kv_push_dst_rotate) = false;
};

}  // namespace xllm
