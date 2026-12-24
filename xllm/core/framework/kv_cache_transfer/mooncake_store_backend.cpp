/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "framework/kv_cache_transfer/mooncake_store_backend.h"

#pragma push_macro("BLOCK_SIZE")
#include <Mooncake/mooncake-store/include/real_client.h>
#pragma pop_macro("BLOCK_SIZE")

#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <string_view>
#include <utility>

#include "core/common/metrics.h"
#include "core/framework/block/block.h"
#include "core/framework/kv_cache_transfer/kv_transfer_types.h"
#include "core/framework/kv_cache_transfer/mooncake_store_backend_internal.h"
#include "core/framework/observability/encoder_trace.h"
#include "core/util/env_var.h"
#include "core/util/pretty_print.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

// Capture the start even if the worker disappears before it can report a
// result. Subsequent fast requests stay off the logging path.
bool claim_first_store_call(std::atomic<bool>& seen) {
  // The load skips repeated read-modify-write traffic after the first claim.
  return !seen.load(std::memory_order_relaxed) &&
         !seen.exchange(true, std::memory_order_relaxed);
}

class StoreCallDiagnostic final {
 public:
  StoreCallDiagnostic(const char* operation, size_t key_count, bool first)
      : operation_(operation), key_count_(key_count), first_(first) {
    LOG_IF(INFO, first_) << "PREFILL_DIAG event=store_sdk_begin op="
                         << operation_ << " keys=" << key_count_;
  }

  ~StoreCallDiagnostic() {
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start_);
    if (first_) {
      LOG(INFO) << "PREFILL_DIAG event=store_sdk_end op=" << operation_
                << " keys=" << key_count_ << " sdk_returned=" << returned_
                << " successful_keys=" << successful_keys_
                << " elapsed_ms=" << elapsed.count();
    } else if (!returned_ || elapsed >= std::chrono::milliseconds(500)) {
      LOG_EVERY_N(WARNING, 32)
          << "PREFILL_DIAG event=store_sdk_slow_or_error op=" << operation_
          << " keys=" << key_count_ << " sdk_returned=" << returned_
          << " successful_keys=" << successful_keys_
          << " elapsed_ms=" << elapsed.count();
    }
  }

  void mark_returned(size_t successful_keys) {
    returned_ = true;
    successful_keys_ = successful_keys;
  }

 private:
  const char* operation_;
  size_t key_count_;
  bool first_;
  bool returned_ = false;
  size_t successful_keys_ = 0;
  const std::chrono::steady_clock::time_point start_ =
      std::chrono::steady_clock::now();
};

}  // namespace

static_assert(mooncake::RealClient::kOwnedStoreTransferVersion >= 1,
              "The paired Mooncake Store SDK with owned transfer buffers and "
              "I/O admission deadlines is required");

MooncakeStoreBackend::~MooncakeStoreBackend() { unregister_ranges(); }

bool MooncakeStoreBackend::init(
    const MooncakeStoreBackendConfig& config,
    const std::vector<StoreRegisteredRange>& ranges) {
  const std::optional<std::vector<StoreRegisteredRange>> unique =
      internal::unique_ranges(ranges);
  if (!unique.has_value()) {
    LOG(ERROR) << "Invalid Mooncake Host tensor registration ranges.";
    return false;
  }

  client_ptr_ = mooncake::RealClient::create();
  exist_options_.prefetch_to_memory = util::get_bool_env(
      "MOONCAKE_ENABLE_SSD_PREFETCH", /*defaultValue=*/false);
  const auto setup_result = client_ptr_->setup_internal(
      config.localhost_name,
      config.metadata_server,
      config.global_segment_size,
      /*local_buffer_size=*/0,
      config.protocol,
      config.protocol == "rdma" ? config.rdma_devices : "",
      config.master_server_address,
      /*transfer_engine=*/nullptr,
      /*ipc_socket_path=*/"",
      /*local_rpc_port=*/50052,
      /*enable_ssd_offload=*/false,
      /*start_offload_rpc_server=*/true,
      /*ssd_offload_path=*/"",
      /*tenant_id=*/"default",
      /*enable_client_http_server=*/false,
      mooncake::DEFAULT_CLIENT_HTTP_PORT,
      /*enable_embedded_master=*/false,
      /*enable_ssd_prefetch=*/exist_options_.prefetch_to_memory);
  if (!setup_result) {
    LOG(ERROR) << "Failed to initialize Mooncake RealClient: result="
               << static_cast<int32_t>(setup_result.error());
    client_ptr_.reset();
    return false;
  }
  // These buffers are registered host KV tensors. Keep the caller's block
  // memory out of any classic RDMA work that survives a Store timeout.
  if (config.protocol == "rdma" &&
      !client_ptr_->enable_classic_rdma_host_buffer_staging()) {
    LOG(ERROR) << "Mooncake Store cannot pre-register protected Host KV "
                  "staging for classic RDMA: client="
               << config.localhost_name << " devices=" << config.rdma_devices;
    client_ptr_.reset();
    return false;
  }
  rep_config_.replica_num = static_cast<size_t>(config.replica_num);
  registered_ranges_.reserve(unique->size());
  for (const StoreRegisteredRange& range : *unique) {
    const int register_result =
        client_ptr_->register_buffer(range.address, range.bytes);
    if (register_result != 0) {
      LOG(ERROR) << "Failed to register Mooncake Host tensor: result="
                 << register_result;
      unregister_ranges();
      client_ptr_.reset();
      return false;
    }
    registered_ranges_.emplace_back(range);
  }
  return true;
}

std::vector<uint8_t> MooncakeStoreBackend::batch_put(
    const std::vector<std::string>& keys,
    const std::vector<MultiBuffer>& buffers) {
  std::vector<uint8_t> statuses(keys.size(), /*value=*/0);
  if (client_ptr_ == nullptr || keys.size() != buffers.size()) {
    LOG(ERROR) << "Invalid Mooncake multi-buffer Put request.";
    return statuses;
  }

  std::vector<std::vector<void*>> all_buffers;
  std::vector<std::vector<size_t>> all_sizes;
  all_buffers.reserve(buffers.size());
  all_sizes.reserve(buffers.size());
  for (const MultiBuffer& buffer : buffers) {
    all_buffers.emplace_back(buffer.addresses);
    all_sizes.emplace_back(buffer.sizes);
  }

  static std::atomic<bool> put_seen{false};
  StoreCallDiagnostic diagnostic(
      "put", keys.size(), claim_first_store_call(put_seen));
  const std::vector<int> results = client_ptr_->batch_put_from_multi_buffers(
      keys, all_buffers, all_sizes, rep_config_);
  if (results.size() > keys.size()) {
    LOG(ERROR) << "Mooncake Put returned extra result items.";
  }
  const size_t result_count = std::min(keys.size(), results.size());
  for (size_t result_index = 0; result_index < result_count; ++result_index) {
    statuses[result_index] =
        internal::put_succeeded(results[result_index]) ? 1 : 0;
  }
  diagnostic.mark_returned(std::count(statuses.begin(), statuses.end(), 1));
  return statuses;
}

std::vector<uint8_t> MooncakeStoreBackend::batch_get(
    const std::vector<std::string>& keys,
    const std::vector<MultiBuffer>& buffers,
    StoreGetStats* stats) {
  std::vector<uint8_t> statuses(keys.size(), /*value=*/0);
  if (keys.size() != buffers.size()) {
    LOG(ERROR) << "Mismatched Mooncake batch Get keys and buffers: keys="
               << keys.size() << " buffers=" << buffers.size();
    return statuses;
  }
  if (keys.empty()) {
    return statuses;
  }
  if (client_ptr_ == nullptr) {
    LOG(ERROR) << "Mooncake batch Get client is not initialized: batch_size="
               << keys.size() << " first_key=" << keys.front();
    return statuses;
  }

  std::vector<std::string> get_keys;
  std::vector<std::vector<void*>> all_buffers;
  std::vector<std::vector<size_t>> all_sizes;
  std::vector<int32_t> expected_bytes;
  std::vector<size_t> request_indices;
  get_keys.reserve(keys.size());
  all_buffers.reserve(buffers.size());
  all_sizes.reserve(buffers.size());
  expected_bytes.reserve(buffers.size());
  request_indices.reserve(keys.size());
  for (size_t index = 0; index < buffers.size(); ++index) {
    const MultiBuffer& buffer = buffers[index];
    const std::optional<int32_t> bytes = internal::get_bytes(buffer);
    if (!bytes.has_value()) {
      LOG(ERROR) << "Invalid Mooncake Get buffer: index=" << index
                 << " key=" << keys[index] << " batch_size=" << keys.size()
                 << " addresses=" << buffer.addresses.size()
                 << " sizes=" << buffer.sizes.size()
                 << "; requires matching counts and total bytes <= INT32_MAX.";
      continue;
    }
    get_keys.emplace_back(keys[index]);
    expected_bytes.emplace_back(*bytes);
    all_buffers.emplace_back(buffer.addresses);
    all_sizes.emplace_back(buffer.sizes);
    request_indices.emplace_back(index);
  }
  if (get_keys.empty()) {
    return statuses;
  }

  // Error codes are per object. Unexpected exceptions cannot identify which
  // writes completed, so they propagate instead of being converted to misses.
  static std::atomic<bool> get_seen{false};
  StoreCallDiagnostic diagnostic(
      "get", get_keys.size(), claim_first_store_call(get_seen));
  const auto read = client_ptr_->batch_read(
      get_keys, all_buffers, all_sizes, /*prefer_same_node=*/true);
  const auto& results = read.results;
  if (stats != nullptr) {
    stats->mooncake_query_us += read.query_us;
  }
  if (results.size() != get_keys.size()) {
    LOG(ERROR) << "Mooncake batch Get result count mismatch: batch_size="
               << keys.size() << " submitted=" << get_keys.size()
               << " results=" << results.size()
               << " first_key=" << get_keys.front();
  }
  const std::vector<uint8_t> get_results =
      internal::get_statuses(expected_bytes, results);
  for (size_t index = 0; index < request_indices.size(); ++index) {
    statuses[request_indices[index]] = get_results[index];
    if (stats != nullptr && get_results[index]) {
      stats->record_read(read.from_memory[index],
                         read.source_location[index],
                         expected_bytes[index]);
    }
  }
  diagnostic.mark_returned(
      std::count(get_results.begin(), get_results.end(), 1));
  return statuses;
}

std::vector<uint8_t> MooncakeStoreBackend::batch_probe(
    const std::vector<std::string>& keys,
    BlockType recovery_type,
    size_t block_count,
    size_t swa_width,
    size_t swa_stride) {
  std::vector<uint8_t> hits(keys.size(), 0);
  if (client_ptr_ == nullptr || keys.empty() || block_count == 0) {
    return hits;
  }

  std::vector<int> results;
  if (recovery_type == BlockType::KV) {
    results = client_ptr_->batchIsExist(keys, exist_options_);
  } else if (recovery_type == BlockType::LINEAR ||
             recovery_type == BlockType::SWA) {
    if (keys.size() % block_count != 0) {
      LOG(ERROR) << "Invalid Mooncake probe candidate layout.";
      return hits;
    }
    const size_t components = keys.size() / block_count;
    mooncake::GrantLeasePolicy policy{mooncake::ProbeLeaseMode::LastHitOnly,
                                      components};
    if (recovery_type == BlockType::SWA) {
      if (!swa_width || swa_width > block_count || !swa_stride) {
        LOG(ERROR) << "Invalid SWA probe window layout.";
        return hits;
      }
      policy.candidate_size = swa_width;
      policy.candidate_stride = swa_stride;
      policy.keys_per_block = components;
    }
    results = client_ptr_->batchProbeKey(keys, policy);
  } else {
    results = client_ptr_->batchProbeKey(keys);
  }
  if (results.size() != keys.size()) {
    LOG(WARNING) << "Mooncake probe expected " << keys.size()
                 << " results, got " << results.size();
    return hits;
  }
  for (size_t index = 0; index < results.size(); ++index) {
    hits[index] = results[index] == 1;
  }
  return hits;
}

namespace internal {

std::optional<std::vector<StoreRegisteredRange>> unique_ranges(
    const std::vector<StoreRegisteredRange>& ranges) {
  std::vector<StoreRegisteredRange> unique;
  unique.reserve(ranges.size());
  for (const StoreRegisteredRange& range : ranges) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(range.address);
    if (range.address == nullptr || range.bytes == 0 ||
        range.bytes > std::numeric_limits<uintptr_t>::max() - address) {
      return std::nullopt;
    }
    const auto same_address = std::find_if(
        unique.begin(),
        unique.end(),
        [address](const StoreRegisteredRange& item) {
          return reinterpret_cast<uintptr_t>(item.address) == address;
        });
    if (same_address == unique.end()) {
      unique.emplace_back(range);
    } else if (same_address->bytes != range.bytes) {
      return std::nullopt;
    }
  }

  std::vector<StoreRegisteredRange> ordered = unique;
  std::sort(
      ordered.begin(),
      ordered.end(),
      [](const StoreRegisteredRange& lhs, const StoreRegisteredRange& rhs) {
        return reinterpret_cast<uintptr_t>(lhs.address) <
               reinterpret_cast<uintptr_t>(rhs.address);
      });
  for (size_t range_index = 1; range_index < ordered.size(); ++range_index) {
    const StoreRegisteredRange& previous = ordered[range_index - 1];
    const uintptr_t previous_end =
        reinterpret_cast<uintptr_t>(previous.address) + previous.bytes;
    if (reinterpret_cast<uintptr_t>(ordered[range_index].address) <
        previous_end) {
      return std::nullopt;
    }
  }
  return unique;
}

std::optional<int32_t> get_bytes(const MultiBuffer& buffer) {
  if (buffer.addresses.size() != buffer.sizes.size()) {
    return std::nullopt;
  }
  size_t bytes = 0;
  const size_t max_bytes =
      static_cast<size_t>(std::numeric_limits<int32_t>::max());
  for (const size_t size : buffer.sizes) {
    if (size > max_bytes - bytes) {
      return std::nullopt;
    }
    bytes += size;
  }
  return static_cast<int32_t>(bytes);
}

std::vector<uint8_t> get_statuses(const std::vector<int32_t>& expected_bytes,
                                  const std::vector<int>& results) {
  std::vector<uint8_t> statuses(expected_bytes.size(), /*value=*/0);
  const size_t result_count = std::min(expected_bytes.size(), results.size());
  for (size_t index = 0; index < result_count; ++index) {
    statuses[index] =
        results[index] >= 0 && results[index] == expected_bytes[index] ? 1 : 0;
  }
  return statuses;
}

bool put_succeeded(int result) {
  return result == 0 ||
         result == static_cast<int>(mooncake::ErrorCode::OBJECT_ALREADY_EXISTS);
}

}  // namespace internal

void MooncakeStoreBackend::enable_encoder_metrics(int32_t rank) {
  encoder_rank_ = std::to_string(rank);
  MULTI_GAUGE_SET(encoder_store_io_enabled, encoder_rank_, 1);
}

torch::Tensor MooncakeStoreBackend::get_blob(const std::string& key,
                                             size_t limit,
                                             const char*& result,
                                             proto::EncoderItemTrace* trace) {
  std::lock_guard<std::mutex> lock(blob_mutex_);
  if (!client_ptr_ || failed_blob_.defined()) {
    result = "disabled";
    return {};
  }
  const int64_t bytes = client_ptr_->getSize(key);
  if (bytes == static_cast<int64_t>(mooncake::ErrorCode::OBJECT_NOT_FOUND)) {
    result = "miss";
    return {};
  }
  if (bytes <= 0 || static_cast<uint64_t>(bytes) > limit) {
    result = bytes <= 0 ? "size_error" : "oversized";
    LOG_EVERY_N(WARNING, 100)
        << "[EncoderCache] op=store_get result=" << result
        << " code=" << std::min<int64_t>(bytes, 0)
        << " size=" << readable_size(std::max<int64_t>(bytes, 0))
        << " limit=" << readable_size(limit);
    return {};
  }
  auto data = torch::empty({bytes}, torch::kUInt8);
  if (!register_blob(data)) {
    trace_encoder_op(trace, "store_registration", "error");
    result = "register_failed";
    return {};
  }
  // Keep the registered storage alive even if the return moves data.
  ScopeGuard unregister([this, data, trace] { unregister_blob(data, trace); });
  const int64_t read = client_ptr_->get_into(key, data.data_ptr(), bytes);
  if (read != bytes) {
    result = read < 0 ? "read_failed" : "short_read";
    LOG_EVERY_N(WARNING, 100)
        << "[EncoderCache] op=store_get result=" << result
        << " code=" << std::min<int64_t>(read, 0)
        << " received=" << readable_size(std::max<int64_t>(read, 0))
        << " expected=" << readable_size(bytes);
    return {};
  }
  result = "hit";
  return data;
}

void MooncakeStoreBackend::put_blob(const std::string& key,
                                    const torch::Tensor& bytes,
                                    proto::EncoderItemTrace* trace) {
  const auto start = EncoderClock::now();
  const char* status = "disabled";
  ScopeGuard report([&] {
    const bool written = std::string_view(status) == "inserted";
    const int64_t elapsed = record_encoder_operation(
        "store_put", status, start, written ? bytes.nbytes() : 0);
    trace_encoder_op(
        trace, "store_put", status, elapsed, written ? bytes.nbytes() : 0);
    VLOG(2) << "[EncoderCache] op=store_put result=" << status
            << " blob=" << readable_size(bytes.nbytes())
            << " elapsed_us=" << elapsed;
  });
  std::lock_guard<std::mutex> lock(blob_mutex_);
  if (!client_ptr_ || failed_blob_.defined()) {
    return;
  }
  if (!register_blob(bytes)) {
    trace_encoder_op(trace, "store_registration", "error");
    status = "register_failed";
    return;
  }
  ScopeGuard unregister([&] { unregister_blob(bytes, trace); });
  const int result =
      client_ptr_->put_from(key, bytes.data_ptr(), bytes.nbytes(), rep_config_);
  status = result == 0 ? "inserted" : "exists";
  if (!internal::put_succeeded(result)) {
    status = "error";
    LOG_EVERY_N(WARNING, 100)
        << "[EncoderCache] op=store_put result=error code=" << result;
  }
}

bool MooncakeStoreBackend::register_blob(const torch::Tensor& data) {
  // Keep the buffer alive until registration is confirmed.
  failed_blob_ = data;
  if (client_ptr_->register_buffer(data.data_ptr(), data.nbytes()) == 0) {
    failed_blob_.reset();
    return true;
  }
  MULTI_GAUGE_SET(encoder_store_io_enabled, encoder_rank_, 0);
  MULTI_COUNTER_ADD_2_LABELS(
      encoder_cache_operations_total, "store_registration", "error", 1);
  LOG(ERROR) << "[EncoderCache] Disabling Encoder Store I/O after registration "
                "failure";
  return false;
}

void MooncakeStoreBackend::unregister_blob(
    const torch::Tensor& data,
    proto::EncoderItemTrace* trace) noexcept {
  if (client_ptr_->unregister_buffer(data.data_ptr()) == 0) {
    return;
  }
  MULTI_GAUGE_SET(encoder_store_io_enabled, encoder_rank_, 0);
  MULTI_COUNTER_ADD_2_LABELS(
      encoder_cache_operations_total, "store_deregistration", "error", 1);
  trace_encoder_op(trace, "store_deregistration", "error");
  LOG(ERROR) << "[EncoderCache] Disabling Encoder Store I/O after "
                "deregistration failure";
  failed_blob_ = data;
}

void MooncakeStoreBackend::unregister_ranges() {
  if (client_ptr_ == nullptr) {
    return;
  }
  for (auto range_it = registered_ranges_.rbegin();
       range_it != registered_ranges_.rend();
       ++range_it) {
    const int unregister_result =
        client_ptr_->unregister_buffer(range_it->address);
    if (unregister_result != 0) {
      LOG(WARNING) << "Failed to unregister Mooncake Host tensor: result="
                   << unregister_result;
    }
  }
  registered_ranges_.clear();
}

}  // namespace xllm
