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

#include "framework/kv_cache_transfer/kv_cache_store.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "framework/kv_cache_transfer/mooncake_store_backend.h"
#include "util/hash_util.h"
#include "util/timer.h"

namespace xllm {
namespace {

void append_key_field(std::string& key, const std::string& value) {
  key.append(std::to_string(value.size()));
  key.push_back(':');
  key.append(value);
  key.push_back(':');
}

std::string store_block_type_name(BlockType type) {
  switch (type) {
    case BlockType::KV:
      return "kv";
    case BlockType::SWA:
      return "swa";
    case BlockType::LINEAR:
      return "linear";
    case BlockType::EMBEDDING:
      return "embedding";
    default:
      LOG(FATAL) << "Physical cache groups cannot name Store objects.";
      return {};
  }
}

}  // namespace

bool KVCacheStore::init(const KVCacheStoreInitConfig& config,
                        HostCacheStoreIndex store_index) {
  CHECK(!is_initialized_) << "KVCacheStore is already initialized.";
  CHECK(!config.model_id.empty())
      << "KVCacheStore requires a target model identity.";
  config_ = config;
  initialize_store_index(std::move(store_index));

  const std::optional<std::string> device_names =
      get_store_device_names(config_);
  if (config_.protocol == "rdma") {
    LOG(INFO) << "Mooncake RDMA device_names: "
              << device_names.value_or("auto-discover");
  } else if (!config_.rdma_devices.empty()) {
    LOG(WARNING) << "Ignoring store_rdma_devices for Store protocol "
                 << config_.protocol << ".";
  }

  const std::optional<std::vector<StoreRegisteredRange>> ranges =
      collect_ranges();
  if (!ranges.has_value()) {
    LOG(ERROR) << "Failed to collect Mooncake Host tensor ranges.";
    return false;
  }
  MooncakeStoreBackendConfig backend_config;
  backend_config.localhost_name = config_.localhost_name;
  backend_config.protocol = config_.protocol;
  backend_config.rdma_devices = device_names.value_or("");
  backend_config.metadata_server = config_.metadata_server;
  backend_config.master_server_address = config_.master_server_address;
  backend_config.replica_num = config_.replica_num;
  backend_config.global_segment_size = config_.global_segment_size;
  auto backend = std::make_unique<MooncakeStoreBackend>();
  if (!backend->init(backend_config, *ranges)) {
    return false;
  }

  transport_ = std::move(backend);
  is_initialized_ = true;
  return true;
}

std::optional<std::string> KVCacheStore::get_store_device_names(
    const KVCacheStoreInitConfig& config) {
  if (config.protocol != "rdma" || config.rdma_devices.empty()) {
    return std::nullopt;
  }
  return config.rdma_devices;
}

KVCacheStore::~KVCacheStore() = default;

MooncakeStoreBackend* KVCacheStore::mooncake_backend() const {
  return dynamic_cast<MooncakeStoreBackend*>(transport_.get());
}

void KVCacheStore::initialize_store_index(HostCacheStoreIndex store_index) {
  CHECK(store_index_.empty()) << "KVCacheStore index is already initialized.";
  CHECK(!store_index.empty()) << "KVCacheStore requires Host caches.";
  for (auto& [block_type, entries] : store_index) {
    CHECK(!entries.empty()) << "KVCacheStore block type has no entries.";
    std::set<std::pair<uint32_t, KVCacheTensorRole::Value>> cache_handle_roles;
    std::unordered_set<std::string> key_components;
    std::vector<StoreEntry>& store_entries = store_index_[block_type];
    store_entries.reserve(entries.size());
    max_entries_per_type_ = std::max(max_entries_per_type_, entries.size());
    for (HostCacheStoreEntry& entry : entries) {
      CHECK(!entry.groups.empty())
          << "KVCacheStore entry requires Host tensor groups.";
      CHECK(!entry.key_component.empty())
          << "KVCacheStore key component must not be empty.";
      CHECK(cache_handle_roles.emplace(entry.cache_handle, entry.store_role)
                .second)
          << "Duplicate KVCacheStore (cache_handle, store_role) for BlockType "
          << static_cast<int32_t>(block_type) << ".";
      CHECK(key_components.emplace(entry.key_component).second)
          << "Duplicate KVCacheStore key component for BlockType "
          << static_cast<int32_t>(block_type) << ": " << entry.key_component;
      std::vector<StorePlane> planes;
      std::vector<torch::Tensor> registration_tensors;
      int64_t host_blocks = -1;
      for (HostCacheStoreGroup& group : entry.groups) {
        const BlockTypeTensorMap& tensors = group.tensors;
        CHECK(!tensors.empty()) << "Host Store group has no tensors.";
        CHECK_EQ(group.logical_components.size(), tensors.size());
        planes.reserve(planes.size() + tensors.size());
        registration_tensors.reserve(registration_tensors.size() +
                                     tensors.size());
        for (const auto& [role, tensor] : tensors) {
          CHECK(tensor.defined() && tensor.is_cpu() && tensor.dim() > 2 &&
                tensor.is_contiguous());
          CHECK_GT(tensor.size(0), 0);
          if (host_blocks < 0) {
            host_blocks = tensor.size(0);
          } else {
            CHECK_EQ(host_blocks, tensor.size(0));
          }
          registration_tensors.emplace_back(tensor);
          auto& components = group.logical_components.at(role);
          CHECK(!components.empty());
          CHECK(!group.layer_ids.empty());
          CHECK_EQ(tensor.size(1),
                   static_cast<int64_t>(group.layer_ids.size()));
          planes.emplace_back(StorePlane{group.layer_ids.front(),
                                         role,
                                         tensor,
                                         std::move(components),
                                         group.layer_ids});
        }
      }
      std::sort(planes.begin(),
                planes.end(),
                [](const StorePlane& lhs, const StorePlane& rhs) {
                  return std::tie(lhs.source_layer_id, lhs.role) <
                         std::tie(rhs.source_layer_id, rhs.role);
                });
      for (size_t index = 1; index < planes.size(); ++index) {
        CHECK(planes[index - 1].source_layer_id !=
                  planes[index].source_layer_id ||
              planes[index - 1].role != planes[index].role)
            << "Duplicate Store source-layer/role plane.";
      }
      std::string schema_hash =
          build_schema_hash(block_type, planes, entry.block_size);
      std::string key_prefix =
          build_key_prefix(entry.key_component, block_type, schema_hash);
      uint64_t object_bytes = 0;
      for (const StorePlane& plane : planes) {
        object_bytes += plane.tensor.nbytes() / host_blocks;
      }
      LOG(INFO) << "[Mooncake][StoreLayout] component=" << entry.key_component
                << ", type=" << store_block_type_name(block_type)
                << ", block_tokens=" << entry.block_size
                << ", host_blocks=" << host_blocks
                << ", bytes_per_object=" << object_bytes
                << ", local_segment_bytes=" << config_.global_segment_size
                << ", key_prefix_hash=" << hash_string(key_prefix).to_hex();
      store_entries.emplace_back(StoreEntry{entry.cache_handle,
                                            std::move(entry.key_component),
                                            std::move(schema_hash),
                                            block_type,
                                            std::move(key_prefix),
                                            std::move(planes),
                                            std::move(registration_tensors),
                                            entry.store_role,
                                            std::move(entry.put_stripe_mask),
                                            std::move(entry.get_stripe_mask),
                                            entry.owns_unsplit_put,
                                            entry.host_block_id_offset});
    }
  }
}

std::string KVCacheStore::build_schema_hash(
    BlockType block_type,
    const std::vector<StorePlane>& planes,
    int64_t block_size) const {
  std::string cache_schema = "full-host-v2|type=";
  cache_schema.append(store_block_type_name(block_type));
  cache_schema.append("|block_size=");
  cache_schema.append(std::to_string(block_size));
  cache_schema.append("|slot_tokens=");
  cache_schema.append(std::to_string(block_size));
  for (const StorePlane& plane : planes) {
    const torch::Tensor& tensor = plane.tensor;
    CHECK(tensor[0].is_contiguous());
    cache_schema.append("|layer=");
    cache_schema.append(std::to_string(plane.source_layer_id));
    cache_schema.append(",role=");
    cache_schema.append(std::to_string(static_cast<int32_t>(plane.role)));
    cache_schema.append(",dtype=");
    cache_schema.append(
        std::to_string(static_cast<int32_t>(tensor.scalar_type())));
    cache_schema.append(",shape=");
    for (int64_t layer : plane.layer_ids) {
      append_key_field(cache_schema, std::to_string(layer));
    }
    for (int64_t dim : tensor.sizes().slice(2)) {
      cache_schema.append(std::to_string(dim));
      cache_schema.push_back('x');
    }
    for (const HostCacheLogicalComponent& part : plane.logical_components) {
      append_key_field(cache_schema, part.name);
      append_key_field(cache_schema, std::to_string(part.bytes));
    }
  }
  const XXH3Key schema_hash = hash_string(cache_schema);
  return std::string(reinterpret_cast<const char*>(schema_hash.data),
                     sizeof(schema_hash.data));
}

StoreProbeKeyGroups KVCacheStore::store_key_prefixes() const {
  StoreProbeKeyGroups keys;
  if (!is_initialized_ || !store_index_.contains(BlockType::KV)) {
    return keys;
  }
  size_t count = 0;
  for (const auto& [type, entries] : store_index_) {
    std::vector<std::string>* group = nullptr;
    switch (type) {
      case BlockType::KV:
        group = &keys.kv;
        break;
      case BlockType::LINEAR:
        group = &keys.linear;
        break;
      case BlockType::SWA:
        group = &keys.swa;
        break;
      default:
        return {};
    }
    for (const StoreEntry& entry : entries) {
      if (++count > 64 || entry.key_prefix.size() > 1024) {
        return {};
      }
      group->emplace_back(entry.key_prefix);
    }
    std::sort(group->begin(), group->end());
  }
  return keys;
}

std::string KVCacheStore::build_key_prefix(
    const std::string& key_component,
    BlockType block_type,
    const std::string& schema_hash) const {
  std::string prefix = "xllm-kv-full-host-v2:";
  append_key_field(prefix, config_.model_id);
  append_key_field(prefix, key_component);
  append_key_field(prefix, store_block_type_name(block_type));
  append_key_field(prefix, schema_hash);
  return prefix;
}

std::string KVCacheStore::build_key(const StoreEntry& entry,
                                    const BlockTransferInfo& block_info) const {
  CHECK(entry.block_type == block_info.block_type);
  std::string key = entry.key_prefix;
  key.append(reinterpret_cast<const char*>(block_info.hash_key),
             XXH3_128BITS_HASH_VALUE_LEN);
  return key;
}

bool KVCacheStore::matches_entry_for_op(const StoreEntry& entry,
                                        const BlockTransferInfo& block_info,
                                        StoreOp op) {
  if (op == StoreOp::EXIST) {
    // ProbeStorage / PrefetchTailProbe runs on a single store worker and must
    // verify presence of every object across all roles and stripes.
    return true;
  }
  if (block_info.token_stripe < 0) {
    return op == StoreOp::PUT ? entry.owns_unsplit_put : true;
  }
  const std::vector<uint8_t>& mask =
      op == StoreOp::PUT ? entry.put_stripe_mask : entry.get_stripe_mask;
  if (mask.empty()) {
    return true;
  }
  CHECK_LT(static_cast<size_t>(block_info.token_stripe), mask.size())
      << "Block token_stripe " << block_info.token_stripe
      << " exceeds Store stripe mask size " << mask.size();
  return mask[static_cast<size_t>(block_info.token_stripe)] != 0;
}

KVCacheStore::BuiltRequests KVCacheStore::build_requests(
    Slice<BlockTransferInfo>& block_transfer_info,
    StoreOp op) const {
  BuiltRequests built;
  built.requests.reserve(block_transfer_info.size() * max_entries_per_type_);
  built.skipped_by_ownership.assign(block_transfer_info.size(), /*value=*/0);
  for (size_t logical_index = 0; logical_index < block_transfer_info.size();
       ++logical_index) {
    const BlockTransferInfo& block_info = block_transfer_info[logical_index];
    const auto entries_it = store_index_.find(block_info.block_type);
    if (entries_it == store_index_.end()) {
      LOG(ERROR) << "KVCacheStore has no entry for BlockType "
                 << static_cast<int32_t>(block_info.block_type) << ".";
      continue;
    }
    size_t matched_entries = 0;
    for (const StoreEntry& entry : entries_it->second) {
      if (!matches_entry_for_op(entry, block_info, op)) {
        continue;
      }
      built.requests.emplace_back(
          PhysicalRequest{logical_index, &entry, build_key(entry, block_info)});
      ++matched_entries;
    }
    if (matched_entries == 0 && !entries_it->second.empty()) {
      built.skipped_by_ownership[logical_index] = 1;
    }
  }
  return built;
}

std::vector<KVCacheStore::RequestGroup> KVCacheStore::group_requests(
    const std::vector<PhysicalRequest>& requests) {
  std::vector<RequestGroup> groups;
  groups.reserve(requests.size());
  std::unordered_map<std::string, size_t> group_indices;
  group_indices.reserve(requests.size());
  for (size_t request_index = 0; request_index < requests.size();
       ++request_index) {
    const PhysicalRequest& request = requests[request_index];
    const auto [group_it, inserted] =
        group_indices.emplace(request.key, groups.size());
    if (inserted) {
      groups.emplace_back(RequestGroup{request.key, {}});
    }
    groups[group_it->second].request_indices.emplace_back(request_index);
  }
  return groups;
}

KVCacheStore::GroupedRequests KVCacheStore::build_grouped_requests(
    Slice<BlockTransferInfo>& block_transfer_info,
    StoreOp op) const {
  BuiltRequests built = build_requests(block_transfer_info, op);
  GroupedRequests grouped;
  grouped.requests = std::move(built.requests);
  grouped.groups = group_requests(grouped.requests);
  grouped.skipped_by_ownership = std::move(built.skipped_by_ownership);
  return grouped;
}

std::vector<uint8_t> KVCacheStore::aggregate_results(
    size_t logical_count,
    const std::vector<PhysicalRequest>& requests,
    const std::vector<uint8_t>& physical_results,
    const std::vector<uint8_t>& skipped_by_ownership) {
  CHECK_EQ(skipped_by_ownership.size(), logical_count);
  std::vector<uint32_t> required_counts(logical_count, 0);
  std::vector<uint32_t> success_counts(logical_count, 0);
  for (size_t request_index = 0; request_index < requests.size();
       ++request_index) {
    const size_t logical_index = requests[request_index].logical_index;
    CHECK_LT(logical_index, logical_count);
    ++required_counts[logical_index];
    if (request_index < physical_results.size() &&
        physical_results[request_index] != 0) {
      ++success_counts[logical_index];
    }
  }

  std::vector<uint8_t> logical_results(logical_count, /*value=*/0);
  for (size_t logical_index = 0; logical_index < logical_count;
       ++logical_index) {
    if (skipped_by_ownership[logical_index] != 0) {
      logical_results[logical_index] = 1;
    } else if (required_counts[logical_index] > 0 &&
               required_counts[logical_index] ==
                   success_counts[logical_index]) {
      logical_results[logical_index] = 1;
    }
  }
  return logical_results;
}

uint32_t KVCacheStore::batch_put(
    Slice<BlockTransferInfo>& block_transfer_info) {
  if (!is_initialized_ || block_transfer_info.empty()) {
    return 0;
  }
  const GroupedRequests grouped =
      build_grouped_requests(block_transfer_info, StoreOp::PUT);
  const std::vector<PhysicalRequest>& requests = grouped.requests;
  const std::vector<RequestGroup>& groups = grouped.groups;

  std::vector<uint8_t> physical_results(requests.size(), /*value=*/0);
  if (!groups.empty()) {
    std::vector<std::string> put_keys;
    std::vector<MultiBuffer> put_buffers;
    std::vector<size_t> put_group_indices;
    put_keys.reserve(groups.size());
    put_buffers.reserve(groups.size());
    put_group_indices.reserve(groups.size());
    for (size_t group_index = 0; group_index < groups.size(); ++group_index) {
      const RequestGroup& group = groups[group_index];
      const PhysicalRequest& request = requests[group.request_indices.front()];
      const std::optional<MultiBuffer> buffer = build_multi_buffer(
          *request.entry,
          block_transfer_info[request.logical_index].dst_block_id);
      if (!buffer.has_value()) {
        continue;
      }
      put_keys.emplace_back(group.key);
      put_buffers.emplace_back(*buffer);
      put_group_indices.emplace_back(group_index);
    }

    if (!put_keys.empty() && transport_ != nullptr) {
      const std::vector<uint8_t> results =
          transport_->batch_put(put_keys, put_buffers);
      CHECK_EQ(results.size(), put_keys.size());
      for (size_t result_index = 0; result_index < put_group_indices.size();
           ++result_index) {
        if (results[result_index] == 0) {
          continue;
        }
        for (size_t request_index :
             groups[put_group_indices[result_index]].request_indices) {
          physical_results[request_index] = 1;
        }
      }
    }
  }

  const std::vector<uint8_t> logical_results =
      aggregate_results(block_transfer_info.size(),
                        requests,
                        physical_results,
                        grouped.skipped_by_ownership);
  return static_cast<uint32_t>(std::count(
      logical_results.begin(), logical_results.end(), static_cast<uint8_t>(1)));
}

std::vector<uint8_t> KVCacheStore::batch_get_with_status(
    Slice<BlockTransferInfo>& block_transfer_info,
    StoreGetStats* stats) {
  std::vector<uint8_t> statuses(block_transfer_info.size(), /*value=*/0);
  if (!is_initialized_ || block_transfer_info.empty()) {
    return statuses;
  }

  const BuiltRequests built = build_requests(block_transfer_info, StoreOp::GET);
  const std::vector<PhysicalRequest>& requests = built.requests;
  if (requests.empty()) {
    return aggregate_results(block_transfer_info.size(),
                             requests,
                             /*physical_results=*/{},
                             built.skipped_by_ownership);
  }

  std::unordered_set<std::string> unique_keys;
  unique_keys.reserve(requests.size());
  for (const PhysicalRequest& request : requests) {
    if (!unique_keys.emplace(request.key).second) {
      LOG(ERROR) << "Duplicate KVCacheStore BatchGet key in one request.";
      return statuses;
    }
  }

  std::vector<MooncakeReplicaTier> tiers;
  if (stats != nullptr && transport_ != nullptr) {
    std::vector<std::string> keys;
    keys.reserve(requests.size());
    for (const PhysicalRequest& request : requests) {
      keys.emplace_back(request.key);
    }
    const Timer tier_timer;
    tiers = transport_->batch_query_tiers(keys);
    CHECK_EQ(tiers.size(), keys.size());
    stats->tier_query_us +=
        static_cast<uint64_t>(tier_timer.elapsed_microseconds());
  }

  std::vector<uint8_t> physical_results(requests.size(), /*value=*/0);
  std::vector<std::string> get_keys;
  std::vector<MultiBuffer> get_buffers;
  std::vector<size_t> get_request_indices;
  get_keys.reserve(requests.size());
  get_buffers.reserve(requests.size());
  get_request_indices.reserve(requests.size());
  for (size_t request_index = 0; request_index < requests.size();
       ++request_index) {
    const PhysicalRequest& request = requests[request_index];
    std::optional<MultiBuffer> buffer = build_multi_buffer(
        *request.entry,
        block_transfer_info[request.logical_index].dst_block_id);
    if (!buffer.has_value()) {
      continue;
    }
    get_keys.emplace_back(request.key);
    get_buffers.emplace_back(std::move(*buffer));
    get_request_indices.emplace_back(request_index);
  }
  if (!get_keys.empty() && transport_ != nullptr) {
    const std::vector<uint8_t> results =
        transport_->batch_get(get_keys, get_buffers);
    CHECK_EQ(results.size(), get_keys.size());
    for (size_t index = 0; index < get_request_indices.size(); ++index) {
      const size_t request_index = get_request_indices[index];
      physical_results[request_index] = results[index] != 0;
      if (physical_results[request_index] == 0) {
        continue;
      }
      if (stats == nullptr) {
        continue;
      }
      const MultiBuffer& buffer = get_buffers[index];
      const uint64_t bytes = std::accumulate(
          buffer.sizes.begin(), buffer.sizes.end(), static_cast<uint64_t>(0));
      record_get(tiers[request_index], bytes, stats);
    }
  }
  return aggregate_results(block_transfer_info.size(),
                           requests,
                           physical_results,
                           built.skipped_by_ownership);
}

std::vector<uint8_t> KVCacheStore::batch_exist(
    Slice<BlockTransferInfo>& block_transfer_info) {
  if (!is_initialized_ || block_transfer_info.empty() ||
      transport_ == nullptr) {
    return std::vector<uint8_t>(block_transfer_info.size(), /*value=*/0);
  }
  const BuiltRequests built =
      build_requests(block_transfer_info, StoreOp::EXIST);
  const std::vector<PhysicalRequest>& requests = built.requests;
  std::vector<std::string> keys;
  keys.reserve(requests.size());
  for (const PhysicalRequest& request : requests) {
    keys.emplace_back(request.key);
  }
  const std::vector<MooncakeReplicaTier> tiers =
      transport_->batch_query_tiers(keys);
  CHECK_EQ(tiers.size(), requests.size());
  return aggregate_results(block_transfer_info.size(),
                           requests,
                           present_objects(tiers),
                           built.skipped_by_ownership);
}

std::vector<uint8_t> KVCacheStore::present_objects(
    const std::vector<MooncakeReplicaTier>& tiers) {
  std::vector<uint8_t> present;
  present.reserve(tiers.size());
  for (const MooncakeReplicaTier tier : tiers) {
    present.emplace_back(tier != MooncakeReplicaTier::MISSING ? 1 : 0);
  }
  return present;
}

void KVCacheStore::record_get(MooncakeReplicaTier tier,
                              uint64_t bytes,
                              StoreGetStats* stats) {
  CHECK(stats != nullptr);
  stats->read_bytes += bytes;
  switch (tier) {
    case MooncakeReplicaTier::MEMORY:
      ++stats->memory_objects;
      stats->memory_bytes += bytes;
      break;
    case MooncakeReplicaTier::DISK:
      ++stats->disk_objects;
      stats->disk_bytes += bytes;
      break;
    case MooncakeReplicaTier::MISSING:
      break;
  }
}

std::optional<MultiBuffer> KVCacheStore::build_multi_buffer(
    const StoreEntry& entry,
    int32_t block_id) const {
  if (entry.planes.empty()) {
    LOG(ERROR) << "Missing Host cache for BlockType "
               << static_cast<int32_t>(entry.block_type);
    return std::nullopt;
  }

  MultiBuffer buffer;
  buffer.addresses.reserve(entry.planes.size());
  buffer.sizes.reserve(entry.planes.size());
  const int32_t tensor_row = block_id - entry.host_block_id_offset;
  for (const StorePlane& plane : entry.planes) {
    const torch::Tensor& tensor = plane.tensor;
    if (tensor_row < 0 || tensor_row >= tensor.size(0)) {
      LOG(ERROR) << "Invalid Host cache block id=" << block_id
                 << " (offset=" << entry.host_block_id_offset << ")";
      return std::nullopt;
    }
    torch::Tensor block = tensor[tensor_row];
    if (!block.is_contiguous() || block.numel() <= 0 ||
        static_cast<uint64_t>(block.numel()) >
            std::numeric_limits<size_t>::max() /
                static_cast<size_t>(block.element_size())) {
      LOG(ERROR) << "Invalid Host cache tensor for BlockType "
                 << static_cast<int32_t>(entry.block_type);
      return std::nullopt;
    }
    buffer.addresses.emplace_back(block.data_ptr());
    buffer.sizes.emplace_back(static_cast<size_t>(block.numel()) *
                              static_cast<size_t>(block.element_size()));
  }
  return buffer;
}

std::optional<std::vector<StoreRegisteredRange>> KVCacheStore::collect_ranges()
    const {
  std::vector<StoreRegisteredRange> ranges;
  for (const auto& [block_type, entries] : store_index_) {
    for (const StoreEntry& entry : entries) {
      for (const torch::Tensor& tensor : entry.registration_tensors) {
        if (!tensor.defined() || !tensor.is_contiguous() ||
            tensor.numel() <= 0 ||
            static_cast<uint64_t>(tensor.numel()) >
                std::numeric_limits<size_t>::max() /
                    static_cast<size_t>(tensor.element_size())) {
          LOG(ERROR) << "Invalid Host tensor registration range.";
          return std::nullopt;
        }
        ranges.emplace_back(StoreRegisteredRange{
            tensor.data_ptr(),
            static_cast<size_t>(tensor.numel()) *
                static_cast<size_t>(tensor.element_size())});
      }
    }
  }
  return ranges;
}

}  // namespace xllm
