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

#include "core/framework/parallel_state/musa/dsv41_custom_all_reduce.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>
#include <musa_runtime_api.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_set>

#include "core/framework/config/model_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/parallel_state/musa/musa_custom_all_reduce_policy.h"
#include "core/framework/parallel_state/musa_process_group.h"
#include "core/kernels/musa/musa_device_utils.h"
#include "core/util/env_var.h"
#include "core/util/utils.h"
#include "torch_musa/csrc/core/MUSAStream.h"

namespace xllm {

void register_dsv41_custom_all_reduce_kernel();
void register_dsv41_fast_ccl_kernel();

namespace {

constexpr int64_t kSharedBufferAlignBytes = 8 * 1024 * 1024;
constexpr int64_t kMinSharedBufferBytes = 8 * 1024 * 1024;
constexpr int64_t kDefaultSharedBufferBytes = 64 * 1024 * 1024;
constexpr int64_t kMaxSharedBufferBytes = 128 * 1024 * 1024;
constexpr int64_t kPingPongBufferStages = 2;
constexpr int64_t kRankDataBufferBytes = 8 * 1024 * 1024;
constexpr int64_t kMaxFusedSlotBytes = 4 * 1024 * 1024;
// Fused AR+mHC kernels divide registered_bytes into two halves and four slots
// per half (slot_stride = max_bytes / 8), and 1-pass / push2s require half a
// slot (max_bytes / 16). Keep default 64 MiB aligned to 4 MiB (409 rows at
// hidden=5120, bf16, covering B=1..68 Q6).
static_assert(kMaxFusedSlotBytes == kDefaultSharedBufferBytes / 16);

int64_t fused_mhc_slot_limit_bytes(int64_t max_size_bytes) {
  return std::min(kMaxFusedSlotBytes, max_size_bytes / 16);
}
constexpr std::chrono::seconds kInitStoreTimeout{120};

std::mutex g_custom_allreduce_instances_mutex;
std::mutex g_custom_allreduce_algorithm_mutex;
std::unordered_set<Dsv41MusaCustomAllReduce*> g_custom_allreduce_instances;

void exchange_store_byte(const c10::intrusive_ptr<c10d::Store>& store,
                         int32_t rank,
                         int32_t world_size,
                         const std::string& prefix,
                         uint8_t selected,
                         std::chrono::seconds timeout,
                         const std::string& phase_desc) {
  std::vector<std::string> keys;
  keys.reserve(static_cast<size_t>(world_size));
  for (int32_t peer = 0; peer < world_size; ++peer) {
    keys.emplace_back(prefix + std::to_string(peer));
  }
  store->set(keys[rank], std::vector<uint8_t>{selected});
  store->wait(keys, timeout);
  for (int32_t peer = 0; peer < world_size; ++peer) {
    CHECK(store->get(keys[peer]) == std::vector<uint8_t>{selected})
        << "MUSA " << phase_desc
        << " must match on every rank; a split would deadlock the collective. "
           "rank="
        << rank << " selected=" << static_cast<int32_t>(selected)
        << " peer=" << peer;
  }
}

void write_u64_le(uint8_t* dst, uint64_t val) {
  for (int32_t i = 0; i < 8; ++i) {
    dst[i] = static_cast<uint8_t>((val >> (i * 8)) & 0xffu);
  }
}

uint64_t read_u64_le(const uint8_t* src) {
  uint64_t val = 0;
  for (int32_t i = 0; i < 8; ++i) {
    val |= static_cast<uint64_t>(src[i]) << (i * 8);
  }
  return val;
}

void write_u32_le(uint8_t* dst, uint32_t val) {
  for (int32_t i = 0; i < 4; ++i) {
    dst[i] = static_cast<uint8_t>((val >> (i * 8)) & 0xffu);
  }
}

uint32_t read_u32_le(const uint8_t* src) {
  uint32_t val = 0;
  for (int32_t i = 0; i < 4; ++i) {
    val |= static_cast<uint32_t>(src[i]) << (i * 8);
  }
  return val;
}

int32_t exchange_dsv41_policy(const c10::intrusive_ptr<c10d::Store>& store,
                              int32_t rank,
                              int32_t world_size,
                              bool enabled,
                              int64_t max_size_bytes,
                              int32_t local_mp_count,
                              std::chrono::seconds timeout) {
  constexpr size_t kPayloadBytes = 16;
  std::vector<uint8_t> local_payload(kPayloadBytes, 0);
  local_payload[0] = enabled ? 1u : 0u;
  write_u64_le(local_payload.data() + 4, static_cast<uint64_t>(max_size_bytes));
  write_u32_le(local_payload.data() + 12,
               static_cast<uint32_t>(local_mp_count));

  const std::string prefix = "xllm_custom_ar/tp_group/dsv41_policy/";
  std::vector<std::string> keys;
  keys.reserve(static_cast<size_t>(world_size));
  for (int32_t peer = 0; peer < world_size; ++peer) {
    keys.emplace_back(prefix + std::to_string(peer));
  }
  store->set(keys[rank], local_payload);
  store->wait(keys, timeout);

  int32_t agreed_mp_count = local_mp_count;
  for (int32_t peer = 0; peer < world_size; ++peer) {
    const std::vector<uint8_t> peer_payload = store->get(keys[peer]);
    CHECK_EQ(peer_payload.size(), kPayloadBytes)
        << "DSV4.1 TP custom-allreduce policy payload size mismatch on peer="
        << peer;
    const bool peer_enabled = peer_payload[0] != 0u;
    const int64_t peer_max_bytes =
        static_cast<int64_t>(read_u64_le(peer_payload.data() + 4));
    const int32_t peer_mp_count =
        static_cast<int32_t>(read_u32_le(peer_payload.data() + 12));
    CHECK_EQ(peer_enabled, enabled)
        << "DSV4.1 TP custom-allreduce enabled flag mismatch: rank=" << rank
        << " enabled=" << enabled << " peer=" << peer
        << " peer_enabled=" << peer_enabled;
    CHECK_EQ(peer_max_bytes, max_size_bytes)
        << "DSV4.1 TP custom-allreduce max_size_bytes mismatch: rank=" << rank
        << " max_bytes=" << max_size_bytes << " peer=" << peer
        << " peer_max_bytes=" << peer_max_bytes;
    CHECK_GT(peer_mp_count, 0)
        << "Invalid peer mp_count=" << peer_mp_count << " on peer=" << peer;
    agreed_mp_count = std::min(agreed_mp_count, peer_mp_count);
  }
  return agreed_mp_count;
}

bool extract_model_type(const nlohmann::json& config_json,
                        std::string* model_type_out) {
  if (!config_json.is_object()) {
    return false;
  }
  if (config_json.contains("model_type") &&
      config_json["model_type"].is_string()) {
    *model_type_out = config_json["model_type"].get<std::string>();
    return true;
  }
  for (const char* nested_key : {"transformer_layer_config", "text_config"}) {
    if (config_json.contains(nested_key) &&
        config_json[nested_key].is_object()) {
      const nlohmann::json& nested = config_json[nested_key];
      if (nested.contains("model_type") && nested["model_type"].is_string()) {
        *model_type_out = nested["model_type"].get<std::string>();
        return true;
      }
    }
  }
  return false;
}

int64_t op_meta_size() {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("_C_dsv41_custom_ar::meta_size", "")
                       .typed<int64_t()>();
  return op.call();
}

std::tuple<int64_t, torch::Tensor> op_allocate_shared_buffer_and_handle(
    int64_t size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow(
              "_C_dsv41_custom_ar::allocate_shared_buffer_and_handle", "")
          .typed<std::tuple<int64_t, torch::Tensor>(int64_t)>();
  return op.call(size);
}

int64_t op_open_mem_handle(torch::Tensor& handle) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_dsv41_custom_ar::open_mem_handle", "")
          .typed<int64_t(torch::Tensor&)>();
  return op.call(handle);
}

void op_close_mem_handle(int64_t ptr) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_dsv41_custom_ar::close_mem_handle", "")
          .typed<void(int64_t)>();
  op.call(ptr);
}

void op_free_shared_buffer(int64_t ptr) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_dsv41_custom_ar::free_shared_buffer", "")
          .typed<void(int64_t)>();
  op.call(ptr);
}

void release_shared_buffers(std::vector<int64_t>& ptrs, int32_t rank) {
  for (int32_t idx = 0; idx < static_cast<int32_t>(ptrs.size()); ++idx) {
    if (ptrs[idx] == 0) {
      continue;
    }
    if (idx == rank) {
      op_free_shared_buffer(ptrs[idx]);
    } else {
      op_close_mem_handle(ptrs[idx]);
    }
    ptrs[idx] = 0;
  }
  ptrs.clear();
}

int64_t op_init_custom_ar(const std::vector<int64_t>& ipc_ptrs,
                          torch::Tensor& rank_data,
                          int64_t rank,
                          bool fully_connected) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_dsv41_custom_ar::init_custom_ar", "")
          .typed<int64_t(
              const std::vector<int64_t>&, torch::Tensor&, int64_t, bool)>();
  return op.call(ipc_ptrs, rank_data, rank, fully_connected);
}

void op_set_algorithm(int64_t custom_ar_handle, int64_t algorithm) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_dsv41_custom_ar::set_algorithm", "")
          .typed<void(int64_t, int64_t)>();
  op.call(custom_ar_handle, algorithm);
}

void op_set_mp_count(int64_t custom_ar_handle, int64_t mp_count) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_dsv41_custom_ar::set_mp_count", "")
          .typed<void(int64_t, int64_t)>();
  op.call(custom_ar_handle, mp_count);
}

void op_register_buffer(int64_t custom_ar_handle,
                        const std::vector<int64_t>& ipc_ptrs) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_dsv41_custom_ar::register_buffer", "")
          .typed<void(int64_t, const std::vector<int64_t>&)>();
  op.call(custom_ar_handle, ipc_ptrs);
}

void op_all_reduce(int64_t custom_ar_handle,
                   torch::Tensor& input,
                   torch::Tensor& output,
                   int64_t registered_buffer,
                   int64_t registered_buffer_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_dsv41_custom_ar::all_reduce", "")
          .typed<void(
              int64_t, torch::Tensor&, torch::Tensor&, int64_t, int64_t)>();
  op.call(custom_ar_handle,
          input,
          output,
          registered_buffer,
          registered_buffer_size);
}

void op_dispose(int64_t custom_ar_handle) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("_C_dsv41_custom_ar::dispose", "")
                       .typed<void(int64_t)>();
  op.call(custom_ar_handle);
}

void op_all_gather(int64_t custom_ar_handle,
                   torch::Tensor& input,
                   torch::Tensor& output,
                   int64_t registered_buffer,
                   int64_t registered_buffer_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_dsv41_custom_ar::all_gather", "")
          .typed<void(
              int64_t, torch::Tensor&, torch::Tensor&, int64_t, int64_t)>();
  op.call(custom_ar_handle,
          input,
          output,
          registered_buffer,
          registered_buffer_size);
}

void op_all_reduce_mhc_post_norm(int64_t custom_ar_handle,
                                 torch::Tensor& input,
                                 torch::Tensor& opt_addend,
                                 torch::Tensor& residual,
                                 torch::Tensor& h_post,
                                 torch::Tensor& h_comb,
                                 torch::Tensor& h_pre,
                                 torch::Tensor& norm_w,
                                 double eps,
                                 torch::Tensor& res1_out,
                                 torch::Tensor& norm_out,
                                 int64_t registered_buffer,
                                 int64_t registered_buffer_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_dsv41_custom_ar::all_reduce_mhc_post_norm", "")
          .typed<void(int64_t,
                      torch::Tensor&,
                      torch::Tensor&,
                      torch::Tensor&,
                      torch::Tensor&,
                      torch::Tensor&,
                      torch::Tensor&,
                      torch::Tensor&,
                      double,
                      torch::Tensor&,
                      torch::Tensor&,
                      int64_t,
                      int64_t)>();
  op.call(custom_ar_handle,
          input,
          opt_addend,
          residual,
          h_post,
          h_comb,
          h_pre,
          norm_w,
          eps,
          res1_out,
          norm_out,
          registered_buffer,
          registered_buffer_size);
}

void op_w4a8_combine_ar_mhc(int64_t custom_ar_handle,
                            torch::Tensor& expert_output,
                            torch::Tensor& expert_ids,
                            torch::Tensor& route_rows,
                            torch::Tensor& route_weights,
                            int64_t first_expert,
                            torch::Tensor& opt_addend,
                            torch::Tensor& residual,
                            torch::Tensor& h_post,
                            torch::Tensor& h_comb,
                            torch::Tensor& h_pre,
                            torch::Tensor& norm_w,
                            double eps,
                            torch::Tensor& res1_out,
                            torch::Tensor& norm_out,
                            int64_t registered_buffer,
                            int64_t registered_buffer_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_dsv41_custom_ar::w4a8_combine_ar_mhc", "")
          .typed<void(int64_t,
                      torch::Tensor&,
                      torch::Tensor&,
                      torch::Tensor&,
                      torch::Tensor&,
                      int64_t,
                      torch::Tensor&,
                      torch::Tensor&,
                      torch::Tensor&,
                      torch::Tensor&,
                      torch::Tensor&,
                      torch::Tensor&,
                      double,
                      torch::Tensor&,
                      torch::Tensor&,
                      int64_t,
                      int64_t)>();
  op.call(custom_ar_handle,
          expert_output,
          expert_ids,
          route_rows,
          route_weights,
          first_expert,
          opt_addend,
          residual,
          h_post,
          h_comb,
          h_pre,
          norm_w,
          eps,
          res1_out,
          norm_out,
          registered_buffer,
          registered_buffer_size);
}

void op_all_gather_argmax(int64_t custom_ar_handle,
                          torch::Tensor& packed_in,
                          torch::Tensor& prev_out,
                          torch::Tensor& tokens_out,
                          int64_t step_col,
                          int64_t registered_buffer,
                          int64_t registered_buffer_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_dsv41_custom_ar::all_gather_argmax", "")
          .typed<void(int64_t,
                      torch::Tensor&,
                      torch::Tensor&,
                      torch::Tensor&,
                      int64_t,
                      int64_t,
                      int64_t)>();
  op.call(custom_ar_handle,
          packed_in,
          prev_out,
          tokens_out,
          step_col,
          registered_buffer,
          registered_buffer_size);
}

std::tuple<std::vector<int64_t>, std::vector<int64_t>>
op_get_graph_buffer_ipc_meta(int64_t custom_ar_handle) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_dsv41_custom_ar::get_graph_buffer_ipc_meta",
                             "")
          .typed<std::tuple<std::vector<int64_t>, std::vector<int64_t>>(
              int64_t)>();
  return op.call(custom_ar_handle);
}

void op_register_graph_buffers(
    int64_t custom_ar_handle,
    const std::vector<std::vector<int64_t>>& handles,
    const std::vector<std::vector<int64_t>>& offsets) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_dsv41_custom_ar::register_graph_buffers", "")
          .typed<void(int64_t,
                      const std::vector<std::vector<int64_t>>&,
                      const std::vector<std::vector<int64_t>>&)>();
  op.call(custom_ar_handle, handles, offsets);
}

bool supported_world_size(int32_t world_size) {
  return world_size == 2 || world_size == 4 || world_size == 6 ||
         world_size == 8;
}

bool supported_dtype(torch::ScalarType dtype) {
  return dtype == torch::kFloat32 || dtype == torch::kFloat16 ||
         dtype == torch::kBFloat16;
}

bool is_weak_contiguous(const torch::Tensor& tensor) {
  if (tensor.is_contiguous()) {
    return true;
  }
  const int64_t storage_nbytes =
      static_cast<int64_t>(tensor.storage().nbytes());
  return storage_nbytes - tensor.storage_offset() * tensor.element_size() ==
         tensor.numel() * tensor.element_size();
}

bool is_16_byte_aligned(const torch::Tensor& tensor) {
  return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0;
}

int64_t parse_max_shared_buffer_bytes() {
  const char* env_max = std::getenv("XLLM_MUSA_CUSTOM_AR_MAX_BYTES");
  if (env_max == nullptr || env_max[0] == '\0') {
    return kDefaultSharedBufferBytes;
  }
  errno = 0;
  char* end = nullptr;
  const long long requested = std::strtoll(env_max, &end, 10);
  if (errno == 0 && end != env_max && *end == '\0' &&
      requested >= kMinSharedBufferBytes &&
      (requested % kSharedBufferAlignBytes) == 0 &&
      requested <= kMaxSharedBufferBytes) {
    return static_cast<int64_t>(requested);
  }
  LOG(WARNING) << "Invalid XLLM_MUSA_CUSTOM_AR_MAX_BYTES=" << env_max
               << "; expected multiple of " << kSharedBufferAlignBytes
               << " in [" << kMinSharedBufferBytes << ", "
               << kMaxSharedBufferBytes << "]. Falling back to "
               << kDefaultSharedBufferBytes;
  return kDefaultSharedBufferBytes;
}

}  // namespace

bool should_use_dsv41_custom_all_reduce() {
  const std::string& model_path = ModelConfig::get_instance().model();
  if (!model_path.empty()) {
    const std::filesystem::path cfg_path =
        std::filesystem::path(model_path) / "config.json";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(cfg_path, ec)) {
      LOG(WARNING) << "config.json not found or not a regular file at "
                   << cfg_path.string() << " (ec=" << ec.message()
                   << "); falling back to SpeculativeConfig for DSV4.1 custom "
                      "all-reduce selection";
    } else {
      std::ifstream config_stream(cfg_path);
      if (!config_stream.good()) {
        LOG(WARNING) << "Failed to open " << cfg_path.string()
                     << "; falling back to SpeculativeConfig for DSV4.1 custom "
                        "all-reduce selection";
      } else {
        const nlohmann::json config_json = nlohmann::json::parse(
            config_stream, /*cb=*/nullptr, /*allow_exceptions=*/false);
        std::string model_type;
        if (!config_json.is_object()) {
          LOG(WARNING) << "Failed to parse JSON object from "
                       << cfg_path.string()
                       << "; falling back to SpeculativeConfig for DSV4.1 "
                          "custom all-reduce selection";
        } else if (extract_model_type(config_json, &model_type)) {
          return util::is_deepseek_v4_model_type(model_type) ||
                 util::is_deepseek_v41_family_model_type(model_type);
        } else {
          LOG(WARNING) << "Missing model_type in " << cfg_path.string()
                       << "; falling back to SpeculativeConfig for DSV4.1 "
                          "custom all-reduce selection";
        }
      }
    }
  }
  const bool fallback = SpeculativeConfig::is_dspark_algorithm(
      SpeculativeConfig::get_instance().speculative_algorithm());
  LOG_FIRST_N(INFO, 1)
      << "DSV4.1 custom all-reduce selection fell back to SpeculativeConfig: "
      << fallback;
  return fallback;
}

bool verify_and_select_dsv41_tp_custom_ar(
    const c10::intrusive_ptr<c10d::Store>& store,
    int32_t rank,
    int32_t rank_size) {
  const bool use_dsv41 = should_use_dsv41_custom_all_reduce();
  if (rank_size > 1) {
    CHECK(store != nullptr);
    const uint8_t backend_kind = use_dsv41 ? 2u : 1u;
    exchange_store_byte(store,
                        rank,
                        rank_size,
                        "xllm_custom_ar/tp_group/backend_kind/",
                        backend_kind,
                        kInitStoreTimeout,
                        "TP custom-allreduce backend kind");
  }
  return use_dsv41;
}

std::optional<torch::Tensor> dsv41_allreduce_tp_custom(
    ProcessGroup* process_group,
    torch::Tensor& input) {
  ProcessGroupImpl* musa_process_group =
      dynamic_cast<ProcessGroupImpl*>(process_group);
  if (musa_process_group == nullptr) {
    return std::nullopt;
  }
  return musa_process_group->dsv41_allreduce_tp_custom(input);
}

std::optional<torch::Tensor> dsv41_allgather_custom(
    ProcessGroup* process_group,
    torch::Tensor& input,
    const std::optional<torch::Tensor>& output) {
  ProcessGroupImpl* musa_process_group =
      dynamic_cast<ProcessGroupImpl*>(process_group);
  if (musa_process_group == nullptr) {
    return std::nullopt;
  }
  return musa_process_group->dsv41_allgather_custom(input, output);
}

std::optional<std::pair<torch::Tensor, torch::Tensor>>
dsv41_allreduce_mhc_post_norm_custom(
    ProcessGroup* process_group,
    torch::Tensor& input,
    const std::optional<torch::Tensor>& opt_addend,
    const torch::Tensor& residual,
    const torch::Tensor& h_post,
    const torch::Tensor& h_comb,
    const std::optional<torch::Tensor>& h_pre,
    const std::optional<torch::Tensor>& norm_w,
    double eps) {
  ProcessGroupImpl* musa_process_group =
      dynamic_cast<ProcessGroupImpl*>(process_group);
  if (musa_process_group == nullptr) {
    return std::nullopt;
  }
  return musa_process_group->dsv41_allreduce_mhc_post_norm_custom(
      input, opt_addend, residual, h_post, h_comb, h_pre, norm_w, eps);
}

std::optional<std::pair<torch::Tensor, torch::Tensor>>
dsv41_w4a8_combine_ar_mhc_custom(ProcessGroup* process_group,
                                 const torch::Tensor& expert_output,
                                 const torch::Tensor& expert_ids,
                                 const torch::Tensor& route_rows,
                                 const torch::Tensor& route_weights,
                                 int64_t first_expert,
                                 const std::optional<torch::Tensor>& opt_addend,
                                 const torch::Tensor& residual,
                                 const torch::Tensor& h_post,
                                 const torch::Tensor& h_comb,
                                 const std::optional<torch::Tensor>& h_pre,
                                 const std::optional<torch::Tensor>& norm_w,
                                 double eps) {
  ProcessGroupImpl* musa_process_group =
      dynamic_cast<ProcessGroupImpl*>(process_group);
  if (musa_process_group == nullptr) {
    return std::nullopt;
  }
  return musa_process_group->dsv41_w4a8_combine_ar_mhc_custom(expert_output,
                                                              expert_ids,
                                                              route_rows,
                                                              route_weights,
                                                              first_expert,
                                                              opt_addend,
                                                              residual,
                                                              h_post,
                                                              h_comb,
                                                              h_pre,
                                                              norm_w,
                                                              eps);
}

int64_t dsv41_fused_mhc_max_rows_custom(ProcessGroup* process_group,
                                        int64_t hidden_size) {
  ProcessGroupImpl* musa_process_group =
      dynamic_cast<ProcessGroupImpl*>(process_group);
  if (musa_process_group == nullptr) {
    return 0;
  }
  return musa_process_group->dsv41_fused_mhc_max_rows_custom(hidden_size);
}

bool dsv41_allgather_argmax_custom(ProcessGroup* process_group,
                                   torch::Tensor& packed_in,
                                   torch::Tensor& prev_out,
                                   torch::Tensor& tokens_out,
                                   int64_t step_col) {
  ProcessGroupImpl* musa_process_group =
      dynamic_cast<ProcessGroupImpl*>(process_group);
  if (musa_process_group == nullptr) {
    return false;
  }
  return musa_process_group->dsv41_allgather_argmax_custom(
      packed_in, prev_out, tokens_out, step_col);
}

Dsv41MusaCustomAllReduce::Dsv41MusaCustomAllReduce(
    int32_t rank,
    int32_t world_size,
    std::string group_name,
    const torch::Device& device,
    c10::intrusive_ptr<c10d::Store> store)
    : rank_(rank),
      world_size_(world_size),
      group_name_(std::move(group_name)),
      device_(device),
      store_(std::move(store)),
      disable_custom_ar_(util::get_bool_env("XLLM_DSV4_DISABLE_CUSTOM_AR",
                                            /*default_value=*/false)),
      enable_tp_allreduce_(!disable_custom_ar_ &&
                           util::get_bool_env("XLLM_MUSA_ENABLE_TP_CUSTOM_AR",
                                              /*default_value=*/true)),
      max_size_bytes_(parse_max_shared_buffer_bytes()) {
  const bool graph_two_shot = util::get_bool_env(
      "XLLM_DSV4_GRAPH_TP_BF16_TWO_SHOT", /*default_value=*/false);
  enable_graph_two_shot_ = (group_name_ == "tp_group" && graph_two_shot);

  if (group_name_ != "tp_group") {
    return;
  }
  agreed_mp_count_ =
      kernel::musa::get_musa_mp_count(static_cast<int32_t>(device_.index()));
  if (world_size_ > 1) {
    CHECK(store_ != nullptr);
    agreed_mp_count_ = exchange_dsv41_policy(store_,
                                             rank_,
                                             world_size_,
                                             enable_tp_allreduce_,
                                             max_size_bytes_,
                                             agreed_mp_count_,
                                             kInitStoreTimeout);
    LOG(INFO) << "[MUSA_TP_REDUCE_POLICY] group=" << group_name_
              << ", rank=" << rank_ << ", world_size=" << world_size_
              << ", enabled=" << enable_tp_allreduce_
              << ", disabled_by_env=" << disable_custom_ar_
              << ", max_bytes=" << max_size_bytes_
              << ", agreed_mp_count=" << agreed_mp_count_;
  }
  if (disable_custom_ar_ || !enable_tp_allreduce_) {
    return;
  }
  if (!supported_world_size(world_size_)) {
    enable_tp_allreduce_ = false;
    LOG(WARNING) << "DSV4.1 custom all-reduce disabled for " << group_name_
                 << ": unsupported world size " << world_size_
                 << ", falling back to MCCL";
    return;
  }
  init();
}

Dsv41MusaCustomAllReduce::~Dsv41MusaCustomAllReduce() {
  {
    std::lock_guard<std::mutex> lock(g_custom_allreduce_instances_mutex);
    g_custom_allreduce_instances.erase(this);
  }
  const c10::DeviceGuard device_guard(device_);
  if (custom_ar_handle_ != 0) {
    op_dispose(custom_ar_handle_);
    custom_ar_handle_ = 0;
  }
  release_shared_buffers(meta_ptrs_, rank_);
  release_shared_buffers(buffer_ptrs_, rank_);
}

void Dsv41MusaCustomAllReduce::init() {
  register_dsv41_custom_all_reduce_kernel();
  register_dsv41_fast_ccl_kernel();
  const c10::DeviceGuard device_guard(device_);
  CHECK(store_ != nullptr) << "Custom all-reduce requires a c10d store.";

  const int64_t meta_bytes = op_meta_size();
  const bool tp2_generic =
      enable_tp_allreduce_ && group_name_ == "tp_group" && world_size_ == 2;
  static const bool kWorldAuto = util::get_bool_env(
      "XLLM_MUSA_WORLD_CUSTOM_AR_AUTO", /*default_value=*/true);
  const int64_t algorithm =
      kWorldAuto ? 0 : (group_name_ == "tp_group" && !tp2_generic ? 1 : 2);
  auto abort_init = [this]() {
    if (custom_ar_handle_ != 0) {
      op_dispose(custom_ar_handle_);
      custom_ar_handle_ = 0;
    }
    enabled_ = false;
    release_shared_buffers(meta_ptrs_, rank_);
    release_shared_buffers(buffer_ptrs_, rank_);
    rank_data_ = torch::Tensor();
  };
  try {
    // cross_device_reduce_2stage writes at most (max_size_bytes_/2)/world_size
    // (<= max_size_bytes_/4) into meta_ptrs_ tmp_buf; capping tmp_buf at
    // max(8 MiB, max_size_bytes_/2) saves 32 MiB/rank of IPC VRAM at 64 MiB.
    const int64_t meta_tmp_bytes =
        std::max<int64_t>(kMinSharedBufferBytes, max_size_bytes_ / 2);
    meta_ptrs_ = create_shared_buffer(meta_bytes + meta_tmp_bytes, "meta");
    buffer_ptrs_ = create_shared_buffer(max_size_bytes_, "buffer");
    rank_data_ = torch::empty(
        {kRankDataBufferBytes},
        torch::TensorOptions().dtype(torch::kUInt8).device(device_));
    custom_ar_handle_ =
        op_init_custom_ar(meta_ptrs_, rank_data_, rank_, fully_connected_);
    op_set_algorithm(custom_ar_handle_, algorithm);
    op_set_mp_count(custom_ar_handle_, agreed_mp_count_);
    op_register_buffer(custom_ar_handle_, buffer_ptrs_);
    enabled_ = true;
  } catch (const std::exception& exc) {
    LOG(ERROR) << "DSV4.1 custom all-reduce init failed for group="
               << group_name_ << ", rank=" << rank_ << ": " << exc.what();
    abort_init();
    throw;
  } catch (...) {
    LOG(ERROR) << "DSV4.1 custom all-reduce init failed for group="
               << group_name_ << ", rank=" << rank_ << ": unknown error";
    abort_init();
    throw;
  }
  {
    std::lock_guard<std::mutex> lock(g_custom_allreduce_instances_mutex);
    g_custom_allreduce_instances.insert(this);
  }

  LOG(INFO) << "DSV4.1 custom all-reduce enabled for group " << group_name_
            << ", rank=" << rank_ << ", world_size=" << world_size_
            << ", algorithm=" << algorithm << ", max_bytes=" << max_size_bytes_;
}

std::vector<int64_t> Dsv41MusaCustomAllReduce::create_shared_buffer(
    int64_t size_in_bytes,
    const std::string& name) {
  const c10::DeviceGuard device_guard(device_);
  auto [local_ptr, local_handle] =
      op_allocate_shared_buffer_and_handle(size_in_bytes);

  const std::string key_prefix =
      "xllm_custom_ar/" + group_name_ + "/" + name + "/";
  const std::string local_key = key_prefix + std::to_string(rank_);
  std::vector<std::string> keys;
  keys.reserve(static_cast<size_t>(world_size_));
  for (int32_t idx = 0; idx < world_size_; ++idx) {
    keys.emplace_back(key_prefix + std::to_string(idx));
  }
  std::vector<int64_t> ptrs(static_cast<size_t>(world_size_), 0);
  ptrs[rank_] = local_ptr;
  try {
    store_->set(local_key, tensor_to_bytes(local_handle));
    store_->wait(keys, kInitStoreTimeout);
    for (int32_t idx = 0; idx < world_size_; ++idx) {
      if (idx == rank_) {
        continue;
      }
      std::vector<uint8_t> bytes = store_->get(keys[idx]);
      torch::Tensor handle_tensor = bytes_to_tensor(bytes);
      ptrs[idx] = op_open_mem_handle(handle_tensor);
    }
  } catch (...) {
    release_shared_buffers(ptrs, rank_);
    throw;
  }
  return ptrs;
}

std::vector<uint8_t> Dsv41MusaCustomAllReduce::tensor_to_bytes(
    const torch::Tensor& tensor) const {
  torch::Tensor cpu_tensor = tensor.to(torch::kCPU).contiguous();
  std::vector<uint8_t> bytes(
      static_cast<size_t>(cpu_tensor.numel() * cpu_tensor.element_size()));
  std::memcpy(bytes.data(), cpu_tensor.data_ptr<uint8_t>(), bytes.size());
  return bytes;
}

torch::Tensor Dsv41MusaCustomAllReduce::bytes_to_tensor(
    const std::vector<uint8_t>& bytes) const {
  torch::Tensor tensor = torch::empty(
      {static_cast<int64_t>(bytes.size())},
      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
  std::memcpy(tensor.data_ptr<uint8_t>(), bytes.data(), bytes.size());
  return tensor;
}

bool Dsv41MusaCustomAllReduce::should_use(const torch::Tensor& input) const {
  if (disable_custom_ar_ || !enabled_ || !input.defined() ||
      input.numel() == 0) {
    return false;
  }
  if (input.device() != device_) {
    return false;
  }
  if (!supported_dtype(input.scalar_type())) {
    return false;
  }
  if (!is_weak_contiguous(input) || !is_16_byte_aligned(input)) {
    return false;
  }
  const int64_t input_bytes = input.numel() * input.element_size();
  if (input_bytes % 16 != 0) {
    return false;
  }
  return input_bytes <= (max_size_bytes_ / kPingPongBufferStages);
}

std::optional<torch::Tensor> Dsv41MusaCustomAllReduce::allreduce(
    torch::Tensor& input,
    const std::optional<torch::Tensor>& output_workspace) {
  if (!should_use(input)) {
    return std::nullopt;
  }
  torch::Tensor output = output_workspace.has_value()
                             ? *output_workspace
                             : torch::empty_like(input);
  if (!output.defined() || output.sizes() != input.sizes() ||
      output.scalar_type() != input.scalar_type() ||
      output.device() != device_ || !is_weak_contiguous(output) ||
      !is_16_byte_aligned(output) || output.is_alias_of(input)) {
    return std::nullopt;
  }
  auto reduce = [&]() {
    op_all_reduce(
        custom_ar_handle_, input, output, buffer_ptrs_[rank_], max_size_bytes_);
  };
  if (!enable_graph_two_shot_) {
    reduce();
    return output;
  }
  std::lock_guard<std::mutex> algorithm_lock(
      g_custom_allreduce_algorithm_mutex);
  bool capture_two_shot = false;
  if (input.dim() == 2 &&
      musa_graph_tp_bf16_two_shot_shape(group_name_,
                                        world_size_,
                                        input.scalar_type() == torch::kBFloat16,
                                        input.size(0),
                                        input.size(1))) {
    musaStreamCaptureStatus capture_status = musaStreamCaptureStatusNone;
    const musaError_t capture_err = musaStreamIsCapturing(
        c10::musa::getCurrentMUSAStream(device_.index()), &capture_status);
    CHECK_EQ(static_cast<int32_t>(capture_err),
             static_cast<int32_t>(musaSuccess))
        << "musaStreamIsCapturing failed during two-shot capture check";
    capture_two_shot = (capture_status == musaStreamCaptureStatusActive);
  }
  musa_with_tp_two_shot(
      capture_two_shot,
      [&](int64_t algorithm) {
        op_set_algorithm(custom_ar_handle_, algorithm);
      },
      reduce);
  if (capture_two_shot && input.size(0) == 112) {
    LOG_FIRST_N(INFO, 1)
        << "[DSV4_GRAPH_TP_TWO_SHOT_B16] rows=112 width=4096 bf16=1 "
           "capture_algorithm=2 restored_host_algorithm=1";
  }
  return output;
}

std::optional<torch::Tensor> Dsv41MusaCustomAllReduce::allgather(
    torch::Tensor& input,
    const std::optional<torch::Tensor>& output_workspace) {
  if (disable_custom_ar_ || !enabled_ || custom_ar_handle_ == 0 ||
      !input.defined() || input.device() != device_ || !input.is_contiguous() ||
      !is_16_byte_aligned(input)) {
    return std::nullopt;
  }
  const int64_t bytes = static_cast<int64_t>(input.nbytes());
  const int64_t ag_limit = (max_size_bytes_ >= kMinSharedBufferBytes)
                               ? (max_size_bytes_ / 2)
                               : max_size_bytes_;
  if (bytes <= 0 || bytes % 16 != 0 || bytes > ag_limit) {
    return std::nullopt;
  }
  std::vector<int64_t> out_shape = input.sizes().vec();
  out_shape.insert(out_shape.begin(), world_size_);
  torch::Tensor output = output_workspace.has_value()
                             ? *output_workspace
                             : torch::empty(out_shape, input.options());
  if (!output.defined() || output.sizes() != torch::IntArrayRef(out_shape) ||
      output.scalar_type() != input.scalar_type() ||
      output.device() != device_ || !output.is_contiguous() ||
      !is_16_byte_aligned(output) || output.is_alias_of(input)) {
    return std::nullopt;
  }
  op_all_gather(
      custom_ar_handle_, input, output, buffer_ptrs_[rank_], max_size_bytes_);
  return output;
}

std::optional<torch::Tensor> Dsv41MusaCustomAllReduce::allreduce_in_slices(
    torch::Tensor& input) {
  const int64_t bytes = static_cast<int64_t>(input.nbytes());
  const int64_t slice_limit = (max_size_bytes_ >= kMinSharedBufferBytes)
                                  ? (max_size_bytes_ / 2)
                                  : max_size_bytes_;
  if (disable_custom_ar_ || !enabled_ || !input.defined() ||
      input.device() != device_ || !supported_dtype(input.scalar_type()) ||
      !input.is_contiguous() || !is_16_byte_aligned(input) ||
      bytes <= slice_limit || bytes % 16 != 0) {
    return std::nullopt;
  }
  const int64_t align_elems = 16 / static_cast<int64_t>(input.element_size());
  const int64_t num_slices = (bytes + slice_limit - 1) / slice_limit;
  const int64_t slice_elems =
      ((input.numel() + num_slices - 1) / num_slices + align_elems - 1) /
      align_elems * align_elems;
  torch::Tensor flat_input = input.view({-1});
  torch::Tensor output = torch::empty_like(input);
  torch::Tensor flat_output = output.view({-1});
  for (int64_t offset = 0; offset < flat_input.numel(); offset += slice_elems) {
    const int64_t count = std::min(slice_elems, flat_input.numel() - offset);
    torch::Tensor in_slice = flat_input.narrow(/*dim=*/0, offset, count);
    const std::optional<torch::Tensor> reduced =
        allreduce(in_slice, flat_output.narrow(/*dim=*/0, offset, count));
    if (!reduced.has_value()) {
      CHECK_EQ(offset, 0) << "TP custom all-reduce failed after a slice";
      return std::nullopt;
    }
  }
  return output;
}

std::optional<torch::Tensor> Dsv41MusaCustomAllReduce::allreduce_tp(
    torch::Tensor& input) {
  if (disable_custom_ar_ || !enable_tp_allreduce_ ||
      group_name_ != "tp_group" || world_size_ <= 1) {
    return std::nullopt;
  }
  CHECK(enabled_) << "Explicit MUSA TP custom all-reduce was not initialized";
  std::optional<torch::Tensor> output = allreduce(input);
  if (!output.has_value()) {
    output = allreduce_in_slices(input);
    if (output.has_value()) {
      LOG_FIRST_N(INFO, 1) << "[MUSA_TP_REDUCE] backend=custom_slices, group="
                           << group_name_ << ", rank=" << rank_
                           << ", world_size=" << world_size_
                           << ", dtype=" << input.scalar_type()
                           << ", shape=" << input.sizes()
                           << ", bytes=" << input.nbytes();
      return output;
    }
  }
  if (output.has_value()) {
    LOG_FIRST_N(INFO, 1) << "[MUSA_TP_REDUCE] backend=custom, group="
                         << group_name_ << ", rank=" << rank_
                         << ", world_size=" << world_size_
                         << ", dtype=" << input.scalar_type()
                         << ", shape=" << input.sizes()
                         << ", bytes=" << input.nbytes()
                         << ", out_of_place=true";
  } else {
    LOG_FIRST_N(INFO, 1)
        << "[MUSA_TP_REDUCE] backend=mccl, reason=unsupported_tensor, group="
        << group_name_ << ", rank=" << rank_ << ", world_size=" << world_size_
        << ", dtype=" << input.scalar_type() << ", shape=" << input.sizes()
        << ", bytes=" << input.nbytes();
  }
  return output;
}

bool Dsv41MusaCustomAllReduce::can_use_fused_mhc() const {
  return !disable_custom_ar_ && enabled_ && custom_ar_handle_ != 0 &&
         fully_connected_ && max_size_bytes_ >= kMinSharedBufferBytes &&
         (world_size_ == 2 || world_size_ == 4 || world_size_ == 8);
}

int64_t Dsv41MusaCustomAllReduce::fused_mhc_max_rows(
    int64_t hidden_size) const {
  if (!can_use_fused_mhc() || hidden_size <= 0 || hidden_size % 8 != 0) {
    return 0;
  }
  const int64_t slot_limit = fused_mhc_slot_limit_bytes(max_size_bytes_);
  if (hidden_size > slot_limit / 2) {
    return 0;
  }
  return slot_limit / (hidden_size * 2);
}

std::optional<std::pair<torch::Tensor, torch::Tensor>>
Dsv41MusaCustomAllReduce::allreduce_mhc_post_norm(
    torch::Tensor& input,
    const std::optional<torch::Tensor>& opt_addend,
    const torch::Tensor& residual,
    const torch::Tensor& h_post,
    const torch::Tensor& h_comb,
    const std::optional<torch::Tensor>& h_pre,
    const std::optional<torch::Tensor>& norm_w,
    double eps) {
  if (!can_use_fused_mhc()) {
    return std::nullopt;
  }
  if (!input.defined() || input.device() != device_ ||
      input.scalar_type() != torch::kBFloat16 || input.dim() != 2 ||
      !is_weak_contiguous(input) || !is_16_byte_aligned(input)) {
    return std::nullopt;
  }
  const int64_t rows = input.size(0);
  const int64_t hidden = input.size(1);
  if (rows <= 0 || rows > fused_mhc_max_rows(hidden)) {
    return std::nullopt;
  }
  torch::Tensor empty_bf16 = input.narrow(/*dim=*/0, /*start=*/0, /*length=*/0);
  torch::Tensor empty_f32 = h_post.narrow(/*dim=*/0, /*start=*/0, /*length=*/0);
  torch::Tensor add_tensor = (opt_addend.has_value() && opt_addend->defined())
                                 ? opt_addend->contiguous()
                                 : empty_bf16;
  torch::Tensor res_tensor = residual.contiguous();
  torch::Tensor h_post_tensor = h_post.contiguous();
  torch::Tensor h_comb_tensor = h_comb.contiguous();
  const bool do_norm = norm_w.has_value() && norm_w->defined() &&
                       h_pre.has_value() && h_pre->defined();
  torch::Tensor h_pre_tensor = do_norm ? h_pre->contiguous() : empty_f32;
  torch::Tensor norm_w_tensor = do_norm ? norm_w->contiguous() : empty_bf16;
  torch::Tensor res1_out = torch::empty_like(res_tensor);
  torch::Tensor norm_out =
      do_norm ? torch::empty({rows, hidden}, res_tensor.options()) : empty_bf16;
  op_all_reduce_mhc_post_norm(custom_ar_handle_,
                              input,
                              add_tensor,
                              res_tensor,
                              h_post_tensor,
                              h_comb_tensor,
                              h_pre_tensor,
                              norm_w_tensor,
                              eps,
                              res1_out,
                              norm_out,
                              buffer_ptrs_[rank_],
                              max_size_bytes_);
  return std::make_pair(std::move(res1_out),
                        do_norm ? std::move(norm_out) : torch::Tensor{});
}

std::optional<std::pair<torch::Tensor, torch::Tensor>>
Dsv41MusaCustomAllReduce::w4a8_combine_ar_mhc(
    const torch::Tensor& expert_output,
    const torch::Tensor& expert_ids,
    const torch::Tensor& route_rows,
    const torch::Tensor& route_weights,
    int64_t first_expert,
    const std::optional<torch::Tensor>& opt_addend,
    const torch::Tensor& residual,
    const torch::Tensor& h_post,
    const torch::Tensor& h_comb,
    const std::optional<torch::Tensor>& h_pre,
    const std::optional<torch::Tensor>& norm_w,
    double eps) {
  if (!can_use_fused_mhc()) {
    return std::nullopt;
  }
  const int64_t rows = expert_ids.size(0);
  const int64_t hidden = expert_output.size(2);
  if (rows <= 0 || rows > fused_mhc_max_rows(hidden) ||
      expert_output.scalar_type() != torch::kBFloat16 ||
      expert_ids.size(1) > 16) {
    return std::nullopt;
  }
  torch::Tensor expert_out_contig = expert_output.contiguous();
  torch::Tensor expert_ids_contig = expert_ids.contiguous();
  torch::Tensor route_rows_contig = route_rows.contiguous();
  torch::Tensor route_weights_contig = route_weights.contiguous();
  torch::Tensor empty_bf16 =
      expert_out_contig.narrow(/*dim=*/0, /*start=*/0, /*length=*/0).view({0});
  torch::Tensor empty_f32 = h_post.narrow(/*dim=*/0, /*start=*/0, /*length=*/0);
  torch::Tensor add_tensor = (opt_addend.has_value() && opt_addend->defined())
                                 ? opt_addend->contiguous()
                                 : empty_bf16;
  torch::Tensor res_tensor = residual.contiguous();
  torch::Tensor h_post_tensor = h_post.contiguous();
  torch::Tensor h_comb_tensor = h_comb.contiguous();
  const bool do_norm = norm_w.has_value() && norm_w->defined() &&
                       h_pre.has_value() && h_pre->defined();
  torch::Tensor h_pre_tensor = do_norm ? h_pre->contiguous() : empty_f32;
  torch::Tensor norm_w_tensor = do_norm ? norm_w->contiguous() : empty_bf16;
  torch::Tensor res1_out = torch::empty_like(res_tensor);
  torch::Tensor norm_out =
      do_norm ? torch::empty({rows, hidden}, res_tensor.options()) : empty_bf16;
  op_w4a8_combine_ar_mhc(custom_ar_handle_,
                         expert_out_contig,
                         expert_ids_contig,
                         route_rows_contig,
                         route_weights_contig,
                         first_expert,
                         add_tensor,
                         res_tensor,
                         h_post_tensor,
                         h_comb_tensor,
                         h_pre_tensor,
                         norm_w_tensor,
                         eps,
                         res1_out,
                         norm_out,
                         buffer_ptrs_[rank_],
                         max_size_bytes_);
  return std::make_pair(std::move(res1_out),
                        do_norm ? std::move(norm_out) : torch::Tensor{});
}

bool Dsv41MusaCustomAllReduce::allgather_argmax(torch::Tensor& packed_in,
                                                torch::Tensor& prev_out,
                                                torch::Tensor& tokens_out,
                                                int64_t step_col) {
  if (disable_custom_ar_ || !enabled_ || custom_ar_handle_ == 0 ||
      !fully_connected_ || max_size_bytes_ < kMinSharedBufferBytes ||
      (world_size_ != 2 && world_size_ != 4 && world_size_ != 8)) {
    return false;
  }
  if (!packed_in.defined() || packed_in.device() != device_ ||
      packed_in.dim() != 2 || packed_in.size(0) <= 0 ||
      packed_in.size(0) > 1024 || packed_in.size(1) != 4 ||
      !is_weak_contiguous(packed_in) || !is_16_byte_aligned(packed_in)) {
    return false;
  }
  op_all_gather_argmax(custom_ar_handle_,
                       packed_in,
                       prev_out,
                       tokens_out,
                       step_col,
                       buffer_ptrs_[rank_],
                       max_size_bytes_);
  return true;
}

std::vector<uint8_t> Dsv41MusaCustomAllReduce::serialize_graph_metadata(
    const std::vector<int64_t>& handles,
    const std::vector<int64_t>& offsets) const {
  const uint64_t handle_count = handles.size();
  const uint64_t offset_count = offsets.size();
  const uint64_t header_bytes = 2 * sizeof(uint64_t);
  CHECK_LE(handle_count, std::numeric_limits<uint64_t>::max() - offset_count);
  const uint64_t payload_count = handle_count + offset_count;
  CHECK_LE(
      payload_count,
      (std::numeric_limits<size_t>::max() - header_bytes) / sizeof(int64_t));
  std::vector<uint8_t> bytes(
      static_cast<size_t>(header_bytes + payload_count * sizeof(int64_t)));
  std::memcpy(bytes.data(), &handle_count, sizeof(handle_count));
  std::memcpy(
      bytes.data() + sizeof(handle_count), &offset_count, sizeof(offset_count));
  size_t cursor = static_cast<size_t>(header_bytes);
  if (!handles.empty()) {
    std::memcpy(bytes.data() + cursor,
                handles.data(),
                handles.size() * sizeof(int64_t));
    cursor += handles.size() * sizeof(int64_t);
  }
  if (!offsets.empty()) {
    std::memcpy(bytes.data() + cursor,
                offsets.data(),
                offsets.size() * sizeof(int64_t));
  }
  return bytes;
}

std::tuple<std::vector<int64_t>, std::vector<int64_t>>
Dsv41MusaCustomAllReduce::deserialize_graph_metadata(
    const std::vector<uint8_t>& bytes) const {
  CHECK_GE(bytes.size(), 2 * sizeof(uint64_t));
  uint64_t handle_count = 0;
  uint64_t offset_count = 0;
  std::memcpy(&handle_count, bytes.data(), sizeof(handle_count));
  std::memcpy(
      &offset_count, bytes.data() + sizeof(handle_count), sizeof(offset_count));
  CHECK_LE(handle_count, std::numeric_limits<uint64_t>::max() - offset_count);
  const uint64_t payload_count = handle_count + offset_count;
  const uint64_t expected_size =
      2 * sizeof(uint64_t) + payload_count * sizeof(int64_t);
  CHECK_EQ(bytes.size(), expected_size);
  CHECK_LE(handle_count,
           static_cast<uint64_t>(std::numeric_limits<size_t>::max()));
  CHECK_LE(offset_count,
           static_cast<uint64_t>(std::numeric_limits<size_t>::max()));

  std::vector<int64_t> handles(static_cast<size_t>(handle_count));
  std::vector<int64_t> offsets(static_cast<size_t>(offset_count));
  size_t cursor = 2 * sizeof(uint64_t);
  if (!handles.empty()) {
    std::memcpy(handles.data(),
                bytes.data() + cursor,
                handles.size() * sizeof(int64_t));
    cursor += handles.size() * sizeof(int64_t);
  }
  if (!offsets.empty()) {
    std::memcpy(offsets.data(),
                bytes.data() + cursor,
                offsets.size() * sizeof(int64_t));
  }
  return std::make_tuple(std::move(handles), std::move(offsets));
}

void Dsv41MusaCustomAllReduce::finalize_graph_buffers() {
  if (disable_custom_ar_ || !enabled_ || custom_ar_handle_ == 0 ||
      store_ == nullptr) {
    return;
  }

  const c10::DeviceGuard device_guard(device_);
  auto [local_handles, local_offsets] =
      op_get_graph_buffer_ipc_meta(custom_ar_handle_);
  if (local_handles.empty() && local_offsets.empty()) {
    return;
  }
  const std::string key_prefix = "xllm_custom_ar/" + group_name_ + "/graph/" +
                                 std::to_string(graph_capture_generation_) +
                                 "/";
  const std::string local_key = key_prefix + std::to_string(rank_);
  store_->set(local_key,
              serialize_graph_metadata(local_handles, local_offsets));

  std::vector<std::string> keys;
  keys.reserve(static_cast<size_t>(world_size_));
  for (int32_t idx = 0; idx < world_size_; ++idx) {
    keys.emplace_back(key_prefix + std::to_string(idx));
  }
  store_->wait(keys, kInitStoreTimeout);

  std::vector<std::vector<int64_t>> all_handles(
      static_cast<size_t>(world_size_));
  std::vector<std::vector<int64_t>> all_offsets(
      static_cast<size_t>(world_size_));
  for (int32_t idx = 0; idx < world_size_; ++idx) {
    auto [handles, offsets] =
        deserialize_graph_metadata(store_->get(keys[idx]));
    all_handles[idx] = std::move(handles);
    all_offsets[idx] = std::move(offsets);
  }

  const size_t expected_handle_count = all_handles[rank_].size();
  const size_t expected_offset_count = all_offsets[rank_].size();
  for (int32_t idx = 0; idx < world_size_; ++idx) {
    CHECK_EQ(all_handles[idx].size(), expected_handle_count)
        << "Graph custom-allreduce handle count mismatch for rank " << idx;
    CHECK_EQ(all_offsets[idx].size(), expected_offset_count)
        << "Graph custom-allreduce offset count mismatch for rank " << idx;
  }
  CHECK_EQ(expected_offset_count == 0, expected_handle_count == 0)
      << "Graph custom-allreduce metadata has an invalid handle payload";
  if (expected_offset_count != 0) {
    CHECK_EQ(expected_handle_count % expected_offset_count, 0)
        << "Graph custom-allreduce IPC handle payload is not divisible by the "
           "number of captured buffers";
    op_register_graph_buffers(custom_ar_handle_, all_handles, all_offsets);
    LOG(INFO) << "Registered " << expected_offset_count
              << " DSV4.1 custom-allreduce graph buffers for group "
              << group_name_ << ", generation=" << graph_capture_generation_;
  }
  ++graph_capture_generation_;
}

void finalize_dsv41_custom_allreduce_graphs() {
  std::vector<Dsv41MusaCustomAllReduce*> instances;
  {
    std::lock_guard<std::mutex> lock(g_custom_allreduce_instances_mutex);
    instances.assign(g_custom_allreduce_instances.begin(),
                     g_custom_allreduce_instances.end());
  }
  std::sort(instances.begin(),
            instances.end(),
            [](const Dsv41MusaCustomAllReduce* lhs,
               const Dsv41MusaCustomAllReduce* rhs) {
              return lhs->group_name_ < rhs->group_name_;
            });
  for (Dsv41MusaCustomAllReduce* instance : instances) {
    instance->finalize_graph_buffers();
  }
}

}  // namespace xllm
