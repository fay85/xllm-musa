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

#include "core/framework/config/kv_cache_config.h"

#include <glog/logging.h>

#include <cmath>
#include <limits>

#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"
#include "core/platform/platform.h"

DEFINE_int32(block_size,
             128,
             "Number of slots per kv cache block. Default is 128.");

DEFINE_int64(max_cache_size,
             0,
             "Max gpu memory size for kv cache. Default is 0, which means "
             "cache size is calculated by available memory.");

DEFINE_double(max_memory_utilization,
              0.8,
              "The fraction of GPU memory to be used for model inference, "
              "including model weights and KV cache. On ENCODER, this budgets "
              "the send pool and encoder cache after model loading.");

DEFINE_string(
    kv_cache_dtype,
    "auto",
    "KV cache data type for quantization. \"auto\" (default): KV "
    "cache dtype aligns with model dtype (no quantization). "
    "\"int8\": Enables INT8 quantization. Only supported on MLU backend. "
    "\"fp8_e4m3\": Stores full-attention K/V as FP8 E4M3 and runs MUSA FA3 "
    "on those tensors. Query and new K/V are cast at the kernel boundary.");

DEFINE_string(indexer_cache_dtype,
              "auto",
              "Indexer cache data type for quantization. \"auto\" (default): "
              "Indexer cache dtype aligns with model dtype (no "
              "quantization). \"int8\": Enables INT8 quantization when "
              "supported. Supported on NPU and MLU backends.");

DEFINE_bool(enable_prefix_cache,
            true,
            "Whether to enable the prefix cache for the block manager.");

DEFINE_bool(enable_in_batch_prefix_cache,
            false,
            "Whether to cache admitted prefill full blocks into the prefix "
            "cache so that later requests in the same batch can share them.");

DEFINE_int64(
    max_linear_state_cache_slots,
    0,
    "Maximum active linear-attention state cache slots. 0 uses the smaller "
    "of ceil(1.5 * max_seqs_per_batch) and the proportional KV cache budget "
    "for Decode with prefix cache, otherwise derives capacity from the "
    "available KV cache budget.");

DEFINE_int32(
    prefill_layerwise_reuse_window,
    0,
    "Minimum distance in model layers between successive uses of the same "
    "device KV buffer in one forward. The peak count of each attention kind "
    "in a window determines how many buffers it gets (at least 2 when "
    "reuse_window >= 2 and the model has at least 2 layers of that kind). 0 "
    "disables offload; "
    "positive values require task=generate, NPU TORCH PREFILL-only/PUSH on "
    "glm_moe_dsa, glm5_next, or glm5_3_flash. Each DP replica has its own "
    "Host KV pool. KV split "
    "requires Python, cp_size divisible by "
    "effective kv_split_size and replicated Index writes. Otherwise use "
    "kv_split_size=1. Prefill stays eager even with enable_graph=true; "
    "piecewise prefill graph is unsupported. Speculative decoding requires a "
    "supported Python target with DFlash, DFlash2, or MTP, and a positive "
    "num_speculative_tokens counts as speculative intent.");

DEFINE_double(prefill_layerwise_host_memory_gb,
              0.0,
              "Per-node cap in GiB on the Prefill layerwise Host KV data pools "
              "when prefill_layerwise_reuse_window is positive, divided evenly "
              "across the node's independent Host pools (shared within each "
              "local TP/CP group per KV split). Zero sizes each pool to the "
              "block count allowed by the Device KV budget and skips the Host "
              "cap.");

DEFINE_double(decode_dsa_host_memory_gb,
              0.0,
              "Per-node Host memory budget in GiB for Python GLM DSA Decode "
              "latent and RoPE KV with PD PUSH, divided evenly across the "
              "node's independent Host pools (shared within each local TP "
              "group). Must fit an int64 byte count. Zero uses the Device "
              "cache.");

DEFINE_uint32(xxh3_128bits_seed, 1024, "Default XXH3 128-bits hash seed.");

DEFINE_int64(
    phy_page_granularity_size,
    2 * 1024 * 1024,
    "Granularity size for one physical page in bytes, default 2MB, when enable "
    "continuous kv cache.");

namespace xllm {

void KVCacheConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(block_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_cache_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_memory_utilization);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(kv_cache_dtype);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(indexer_cache_dtype);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_prefix_cache);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_in_batch_prefix_cache);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(prefill_layerwise_reuse_window);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(prefill_layerwise_host_memory_gb);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(decode_dsa_host_memory_gb);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_linear_state_cache_slots);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(xxh3_128bits_seed);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(phy_page_granularity_size);
}

void KVCacheConfig::from_json(const JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(block_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(max_cache_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(max_memory_utilization);
  XLLM_CONFIG_ASSIGN_FROM_JSON(kv_cache_dtype);
  XLLM_CONFIG_ASSIGN_FROM_JSON(indexer_cache_dtype);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_prefix_cache);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_in_batch_prefix_cache);
  XLLM_CONFIG_ASSIGN_FROM_JSON(prefill_layerwise_reuse_window);
  XLLM_CONFIG_ASSIGN_FROM_JSON(prefill_layerwise_host_memory_gb);
  XLLM_CONFIG_ASSIGN_FROM_JSON(decode_dsa_host_memory_gb);
  XLLM_CONFIG_ASSIGN_FROM_JSON(max_linear_state_cache_slots);
  XLLM_CONFIG_ASSIGN_FROM_JSON(xxh3_128bits_seed);
  XLLM_CONFIG_ASSIGN_FROM_JSON(phy_page_granularity_size);
}

void KVCacheConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const KVCacheConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, block_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_cache_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_memory_utilization);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, kv_cache_dtype);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, indexer_cache_dtype);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_prefix_cache);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_in_batch_prefix_cache);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, prefill_layerwise_reuse_window);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, prefill_layerwise_host_memory_gb);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, decode_dsa_host_memory_gb);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_linear_state_cache_slots);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, xxh3_128bits_seed);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, phy_page_granularity_size);
}

KVCacheConfig& KVCacheConfig::get_instance() {
  static KVCacheConfig config;
  return config;
}

void KVCacheConfig::initialize() {
  from_flags();
  if (const auto& json_config = config::get_parsed_json_config()) {
    from_json(*json_config);
  }
  validate();
}

void KVCacheConfig::validate() const {
  CHECK(max_memory_utilization_ > 0.0 && max_memory_utilization_ <= 1.0)
      << "max_memory_utilization must be in (0, 1]";
  constexpr int64_t kDecodeHostBudgetExclusiveLimitGiB =
      std::numeric_limits<int64_t>::max() / (int64_t{1} << 30) + 1;
  CHECK(decode_dsa_host_memory_gb_ >= 0.0 &&
        decode_dsa_host_memory_gb_ < kDecodeHostBudgetExclusiveLimitGiB)
      << "Decode DSA Host budget (--decode_dsa_host_memory_gb) must be "
         "nonnegative and fit an int64 byte count; got "
      << decode_dsa_host_memory_gb_ << " GiB.";
  CHECK_GE(prefill_layerwise_reuse_window_, 0);
  CHECK(std::isfinite(prefill_layerwise_host_memory_gb_));
  CHECK_GE(prefill_layerwise_host_memory_gb_, 0.0);
  CHECK_LE(prefill_layerwise_host_memory_gb_, 1048576.0)
      << "Prefill Host budget must fit in an int64 byte count.";
  CHECK(prefill_layerwise_host_memory_gb_ == 0.0 ||
        prefill_layerwise_host_memory_bytes() > 0)
      << "A positive Prefill Host budget must be at least one byte.";
  if (Platform::supports_unscaled_fp8_kv_cache() && kv_cache_dtype_ != "auto" &&
      kv_cache_dtype_ != "fp8_e4m3") {
    LOG(FATAL) << "kv_cache_dtype=\"" << kv_cache_dtype_
               << "\" is not supported on this platform; supported values "
               << "are \"auto\" and \"fp8_e4m3\".";
  }
  if (indexer_cache_dtype_ != "auto" && indexer_cache_dtype_ != "int8") {
    LOG(FATAL) << "Invalid indexer_cache_dtype=\"" << indexer_cache_dtype_
               << "\". Supported values are exactly \"auto\" and \"int8\".";
  }
}

}  // namespace xllm
