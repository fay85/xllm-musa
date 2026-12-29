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
#if defined(USE_NPU)
#include <acl/acl.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <utility>

#include "core/common/metrics.h"
#include "core/framework/block/block.h"
#include "core/framework/kv_cache_transfer/kv_transfer_types.h"
#include "core/framework/kv_cache_transfer/mooncake_store_backend_internal.h"
#include "core/framework/kv_cache_transfer/store_io_scheduler.h"
#include "core/framework/observability/encoder_trace.h"
#include "core/util/env_var.h"
#include "core/util/pretty_print.h"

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

MooncakeStoreBackend::~MooncakeStoreBackend() {
  io_scheduler_.reset();
  unregister_ranges();
}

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
#if defined(USE_NPU)
  if (config.protocol == "ascend") {
    int32_t device_id = 0;
    if (aclrtGetDevice(&device_id) == ACL_SUCCESS) {
      blob_device_.emplace(torch::kPrivateUse1, device_id);
    }
  }
#endif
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
  if (util::store_io_scheduler_enabled()) {
    StoreIoSchedulerOptions scheduler_options;
    scheduler_options.endpoint = config.localhost_name;
    scheduler_options.thread_init = config.io_thread_init;
    io_scheduler_ = std::make_shared<StoreIoScheduler>(
        std::move(scheduler_options),
        [this](const std::vector<std::string>& keys,
               const std::vector<MultiBuffer>& buffers) {
          return execute_batch_get(keys, buffers);
        },
        [this](const std::vector<std::string>& keys,
               const std::vector<MultiBuffer>& buffers) {
          return execute_batch_put(keys, buffers);
        });
  } else {
    io_scheduler_.reset();
    LOG(INFO) << "[Mooncake][StoreIoScheduler] disabled via "
                 "XLLM_STORE_IO_SCHEDULER=false; using direct Mooncake SDK "
                 "batch_get/batch_put, endpoint="
              << config.localhost_name;
  }
  return true;
}

std::vector<uint8_t> MooncakeStoreBackend::batch_put(
    const std::vector<std::string>& keys,
    const std::vector<MultiBuffer>& buffers) {
  if (client_ptr_ == nullptr || keys.size() != buffers.size()) {
    LOG(ERROR) << "Invalid Mooncake multi-buffer Put request.";
    return std::vector<uint8_t>(keys.size(), /*value=*/0);
  }
  if (io_scheduler_ != nullptr) {
    return io_scheduler_->submit_put(keys, buffers);
  }
  return execute_batch_put(keys, buffers);
}

std::vector<uint8_t> MooncakeStoreBackend::execute_batch_put(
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
  if (keys.size() != buffers.size()) {
    LOG(ERROR) << "Mismatched Mooncake batch Get keys and buffers: keys="
               << keys.size() << " buffers=" << buffers.size();
    return std::vector<uint8_t>(keys.size(), /*value=*/0);
  }
  if (keys.empty()) {
    return {};
  }
  if (client_ptr_ == nullptr) {
    LOG(ERROR) << "Mooncake batch Get client is not initialized: batch_size="
               << keys.size() << " first_key=" << keys.front();
    return std::vector<uint8_t>(keys.size(), /*value=*/0);
  }
  if (io_scheduler_ != nullptr) {
    return io_scheduler_->submit_get(keys, buffers, stats);
  }
  const StoreBatchGetResult result = execute_batch_get(keys, buffers);
  if (stats != nullptr) {
    stats->mooncake_query_us += result.query_us;
    for (size_t i = 0; i < result.statuses.size(); ++i) {
      if (result.statuses[i] != 0) {
        stats->record_read(result.from_memory[i] != 0,
                           result.source_location[i],
                           result.bytes[i]);
      }
    }
  }
  return result.statuses;
}

StoreBatchGetResult MooncakeStoreBackend::execute_batch_get(
    const std::vector<std::string>& keys,
    const std::vector<MultiBuffer>& buffers) {
  StoreBatchGetResult batch_result;
  batch_result.statuses.assign(keys.size(), /*value=*/0);
  batch_result.from_memory.assign(keys.size(), /*value=*/0);
  batch_result.source_location.assign(keys.size(), /*value=*/2);
  batch_result.bytes.assign(keys.size(), /*value=*/0);
  if (keys.size() != buffers.size() || keys.empty() || client_ptr_ == nullptr) {
    return batch_result;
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
    return batch_result;
  }

  // Error codes are per object. Unexpected exceptions cannot identify which
  // writes completed, so they propagate instead of being converted to misses.
  static std::atomic<bool> get_seen{false};
  StoreCallDiagnostic diagnostic(
      "get", get_keys.size(), claim_first_store_call(get_seen));
  const auto read = client_ptr_->batch_read(
      get_keys, all_buffers, all_sizes, /*prefer_same_node=*/true);
  const auto& results = read.results;
  batch_result.query_us = read.query_us;
  if (results.size() != get_keys.size()) {
    LOG(ERROR) << "Mooncake batch Get result count mismatch: batch_size="
               << keys.size() << " submitted=" << get_keys.size()
               << " results=" << results.size()
               << " first_key=" << get_keys.front();
  }
  const std::vector<uint8_t> get_results =
      internal::get_statuses(expected_bytes, results);
  for (size_t index = 0; index < request_indices.size(); ++index) {
    const size_t out_idx = request_indices[index];
    batch_result.statuses[out_idx] = get_results[index];
    if (get_results[index] != 0) {
      batch_result.from_memory[out_idx] =
          (index < read.from_memory.size() && read.from_memory[index]) ? 1 : 0;
      batch_result.source_location[out_idx] =
          index < read.source_location.size() ? read.source_location[index] : 2;
      batch_result.bytes[out_idx] =
          static_cast<uint64_t>(expected_bytes[index]);
    }
  }
  diagnostic.mark_returned(
      std::count(get_results.begin(), get_results.end(), 1));
  return batch_result;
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

std::shared_ptr<const void> MooncakeStoreBackend::register_blob_payload(
    const torch::Tensor& payload) {
  std::lock_guard lock(registration_mutex_);
  if (!client_ptr_) {
    return {};
  }
  auto client = client_ptr_;
  auto failed = failed_registrations_;
  void* raw_ptr = payload.data_ptr();
  const int32_t rc = client->register_buffer(raw_ptr, payload.nbytes());
  if (rc != 0) {
    std::lock_guard lock(failed->mutex);
    failed->payloads.emplace_back(payload);
    MULTI_COUNTER_ADD_2_LABELS(
        encoder_cache_operations_total, "store_registration", "error", 1);
    LOG(ERROR) << "[EncoderCache] Store buffer registration failed: size="
               << readable_size(payload.nbytes()) << " code=" << rc;
    return {};
  }
  return std::shared_ptr<const void>(
      raw_ptr, [client, failed, payload](const void* ptr) mutable {
        const int32_t unregister_rc =
            client->unregister_buffer(const_cast<void*>(ptr));
        if (unregister_rc != 0) {
          MULTI_COUNTER_ADD_2_LABELS(encoder_cache_operations_total,
                                     "store_deregistration",
                                     "error",
                                     1);
          LOG(WARNING) << "[EncoderCache] Failed to unregister Encoder Store "
                          "buffer: result="
                       << unregister_rc;
          std::lock_guard<std::mutex> lock(failed->mutex);
          failed->payloads.emplace_back(payload);
        }
        // The registration may outlive the backend. Drop the client while
        // failed still owns its buffers, independent of capture order.
        client.reset();
      });
}

void MooncakeStoreBackend::get_blobs(
    std::vector<Blob>& blobs,
    StoreRegisteredRange payload,
    const std::function<MultiBuffer(size_t, size_t)>& reserve) {
  const size_t limit = payload.bytes;
  std::vector<std::string> keys;
  for (const auto& blob : blobs) {
    keys.push_back(blob.key);
  }
  const auto start = EncoderClock::now();
  auto query = client_ptr_->batch_query(keys);
  const auto size_us = record_encoder_operation(
      "store_size_batch", query.size() == keys.size() ? "ok" : "error", start);
  mooncake::RealClient::QueryResultCache snapshot;
  std::vector<Blob*> active;
  std::vector<std::vector<std::string>> names(1);
  std::vector<std::vector<std::vector<size_t>>> dst(1), src(1), lengths(1);
  std::vector<Blob*> fallback;
  for (size_t i = 0; i < blobs.size(); ++i) {
    auto& blob = blobs[i];
    if (i < query.size() && !query[i] &&
        query[i].error() == mooncake::ErrorCode::OBJECT_NOT_FOUND) {
      blob.result = "miss";
      continue;
    }
    const auto bytes =
        i < query.size() && query[i] && !query[i]->replicas.empty()
            ? mooncake::calculate_total_size(query[i]->replicas.front())
            : 0;
    if (!bytes || bytes > limit ||
        bytes > std::numeric_limits<int32_t>::max()) {
      blob.result = bytes ? "oversized" : "size_error";
      LOG_EVERY_N(WARNING, 100)
          << "[EncoderCache] op=store_get result=" << blob.result
          << " size=" << readable_size(bytes)
          << " limit=" << readable_size(limit) << " code="
          << (i < query.size() && !query[i] ? static_cast<int>(query[i].error())
                                            : 0);
      continue;
    }
    blob.buffer = reserve(i, bytes);
    if (blob.buffer.addresses.empty()) {
      blob.result = "no_space";
      continue;
    }
    blob.bytes = bytes;
    // Leave storage-tier routing to the whole-object API.
    if (!query[i]->replicas.front().is_memory_replica()) {
      fallback.push_back(&blob);
      continue;
    }
    snapshot.emplace(blob.key, std::move(query[i]));
    active.push_back(&blob);
    names.front().push_back(blob.key);
    auto& offsets = dst.front().emplace_back();
    auto& positions = src.front().emplace_back();
    size_t position = 0;
    for (size_t j = 0; j < blob.buffer.sizes.size(); ++j) {
      offsets.push_back(static_cast<char*>(blob.buffer.addresses[j]) -
                        static_cast<char*>(payload.address));
      positions.push_back(position);
      position += blob.buffer.sizes[j];
    }
    lengths.front().push_back(blob.buffer.sizes);
  }
  const auto record_hit =
      [](Blob& blob, const char* endpoint, bool from_memory, size_t ranges) {
        blob.result = "hit";
        MULTI_COUNTER_ADD_2_LABELS(
            encoder_cache_operations_total, "store_endpoint", endpoint, 1);
        VLOG(2) << "[EncoderCache] op=store_read endpoint=" << endpoint
                << " from_memory=" << from_memory
                << " size=" << readable_size(blob.bytes)
                << " ranges=" << ranges;
      };
  if (!active.empty()) {
    // Reuse the size query's placement and lease for every range of each key.
    const auto reads = client_ptr_->get_into_ranges_from_snapshot(
        {payload.address}, names, dst, src, lengths, snapshot);
    const auto local = client_ptr_->client_->GetLocalEndpoints();
    for (size_t i = 0; i < active.size(); ++i) {
      auto& blob = *active[i];
      const auto& buffer = blob.buffer;
      bool complete = reads.size() == 1 && i < reads.front().size() &&
                      reads.front()[i].size() == buffer.sizes.size();
      bool expired = false;
      if (complete) {
        for (size_t j = 0; j < buffer.sizes.size(); ++j) {
          const auto result = reads.front()[i][j];
          if (result != static_cast<int64_t>(buffer.sizes[j])) {
            complete = false;
            expired = result ==
                      static_cast<int64_t>(mooncake::ErrorCode::LEASE_EXPIRED);
            break;
          }
        }
      }
      if (complete) {
        const auto& metadata = snapshot.at(blob.key).value();
        // Checksums cover logical object order, independent of page addresses.
        if (metadata.object_checksum) {
          std::vector<mooncake::Slice> slices;
          for (size_t j = 0; j < buffer.sizes.size(); ++j) {
            slices.push_back({buffer.addresses[j], buffer.sizes[j]});
          }
          if (!client_ptr_->client_->VerifyObjectChecksum(
                  blob.key, slices, blob.bytes, metadata.object_checksum)) {
            blob.result = "checksum_error";
            continue;
          }
        }
        // Snapshot reads do not report replica selection. Only a single
        // replica identifies the endpoint unambiguously.
        const char* endpoint = "unknown";
        if (metadata.replicas.size() == 1) {
          const auto& address = metadata.replicas.front()
                                    .get_memory_descriptor()
                                    .buffer_descriptor.transport_endpoint_;
          if (!address.empty()) {
            endpoint = local.contains(address) ? "local" : "remote";
          }
        }
        record_hit(blob, endpoint, /*from_memory=*/true, buffer.sizes.size());
      } else {
        // Expired leases and unsuccessful ranges get one fresh, verified
        // whole-object read. Never repeat the successful part of a batch.
        MULTI_COUNTER_ADD(encoder_cache_fallback_total,
                          expired ? "store_lease" : "store_snapshot",
                          1);
        fallback.push_back(&blob);
      }
    }
  }
  VLOG(2) << "[EncoderCache] op=store_get_batch keys=" << blobs.size()
          << " size_query_us=" << size_us << " snapshot=" << active.size()
          << " fallback=" << fallback.size();
  if (fallback.empty()) {
    return;
  }
  keys.clear();
  std::vector<std::vector<void*>> buffers;
  std::vector<std::vector<size_t>> sizes;
  for (auto* blob : fallback) {
    keys.push_back(blob->key);
    buffers.emplace_back(std::move(blob->buffer.addresses));
    sizes.emplace_back(std::move(blob->buffer.sizes));
  }
  const auto read =
      client_ptr_->batch_read(keys, buffers, sizes, /*prefer_same_node=*/true);
  for (size_t i = 0; i < fallback.size(); ++i) {
    auto& blob = *fallback[i];
    const int result = i < read.results.size() ? read.results[i] : -1;
    if (result < 0 || static_cast<size_t>(result) != blob.bytes) {
      blob.result = result < 0 ? "read_failed" : "short_read";
      LOG_EVERY_N(WARNING, 100)
          << "[EncoderCache] op=store_get result=" << blob.result
          << " code=" << std::min(result, 0)
          << " received=" << readable_size(std::max(result, 0))
          << " expected=" << readable_size(blob.bytes);
      continue;
    }
    // Endpoint ownership does not identify the physical transport.
    const auto location =
        i < read.source_location.size() ? read.source_location[i] : 2;
    const char* endpoint = location == 0   ? "local"
                           : location == 1 ? "remote"
                                           : "unknown";
    record_hit(blob,
               endpoint,
               i < read.from_memory.size() && read.from_memory[i],
               sizes[i].size());
  }
}

void MooncakeStoreBackend::put_blobs(std::vector<BlobWrite>& writes) {
  const auto start = EncoderClock::now();
  const auto report = [&](const BlobWrite& write, size_t ranges, int32_t code) {
    const char* result = code == 0 ? "inserted" : "exists";
    if (!internal::put_succeeded(code)) {
      result = "error";
      LOG_EVERY_N(WARNING, 100)
          << "[EncoderCache] op=store_put result=error code=" << code;
    }
    const size_t bytes = code == 0 ? write.bytes : 0;
    const auto elapsed =
        record_encoder_operation("store_put", result, start, bytes);
    trace_encoder_op(write.trace, "store_put", result, elapsed, bytes);
    VLOG(2) << "[EncoderCache] op=store_put result=" << result
            << " blob=" << readable_size(write.bytes) << " ranges=" << ranges
            << " elapsed_us=" << elapsed;
  };
  if (writes.size() == 1 && writes.front().buffer.addresses.size() == 1) {
    const auto& write = writes.front();
    report(write,
           /*ranges=*/1,
           client_ptr_->put_from(write.key,
                                 write.buffer.addresses.front(),
                                 write.bytes,
                                 rep_config_));
    return;
  }
  std::vector<std::string> keys;
  std::vector<std::vector<void*>> buffers;
  std::vector<std::vector<size_t>> sizes;
  keys.reserve(writes.size());
  buffers.reserve(writes.size());
  sizes.reserve(writes.size());
  for (auto& write : writes) {
    keys.emplace_back(std::move(write.key));
    buffers.emplace_back(std::move(write.buffer.addresses));
    sizes.emplace_back(std::move(write.buffer.sizes));
  }
  const auto results = client_ptr_->batch_put_from_multi_buffers(
      keys, buffers, sizes, rep_config_);
  for (size_t i = 0; i < writes.size(); ++i) {
    report(writes[i], sizes[i].size(), i < results.size() ? results[i] : -1);
  }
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
