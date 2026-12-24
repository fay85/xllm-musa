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
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "framework/kv_cache_transfer/mooncake_store_backend.h"
#include "framework/kv_cache_transfer/storage_probe.h"
#include "provider.pb.h"
#include "tests/core/common/scoped_environment_variable.h"
#include "tests/core/framework/kv_cache_transfer/kv_cache_store_test_utils.h"

namespace xllm {

namespace {

using StoreObjects = std::unordered_map<std::string, std::vector<uint8_t>>;
class MemoryStoreTransport final : public KVCacheStoreTransport {
 public:
  explicit MemoryStoreTransport(std::shared_ptr<StoreObjects> objects)
      : objects_(std::move(objects)) {}
  std::vector<uint8_t> batch_put(
      const std::vector<std::string>& keys,
      const std::vector<MultiBuffer>& buffers) override {
    last_put_keys_ = keys;
    std::vector<uint8_t> results(keys.size(), /*value=*/0);
    for (size_t index = 0; index < keys.size(); ++index) {
      if (objects_->count(keys[index]) != 0) {
        results[index] = 1;
        continue;
      }
      if (failed_puts_.count(keys[index]) != 0) {
        continue;
      }
      const auto& buffer = buffers[index];
      size_t bytes = 0;
      for (size_t size : buffer.sizes) {
        bytes += size;
      }
      auto& object = (*objects_)[keys[index]];
      object.resize(bytes);
      size_t offset = 0;
      for (size_t part = 0; part < buffer.sizes.size(); ++part) {
        std::memcpy(
            object.data() + offset, buffer.addresses[part], buffer.sizes[part]);
        offset += buffer.sizes[part];
      }
      results[index] = 1;
    }
    if (result_count_.has_value()) {
      results.resize(*result_count_);
    }
    return results;
  }
  std::vector<uint8_t> batch_get(const std::vector<std::string>& keys,
                                 const std::vector<MultiBuffer>& buffers,
                                 StoreGetStats* stats) override {
    ++batch_get_calls_;
    if (stats != nullptr) {
      stats->mooncake_query_us += 17;
    }
    std::vector<uint8_t> results(keys.size(), /*value=*/0);
    for (size_t index = 0; index < keys.size(); ++index) {
      if (failed_gets_.count(keys[index]) != 0) {
        continue;
      }
      const auto object = objects_->find(keys[index]);
      if (object == objects_->end()) {
        continue;
      }
      const auto& buffer = buffers[index];
      size_t bytes = 0;
      for (size_t size : buffer.sizes) {
        bytes += size;
      }
      if (object->second.size() != bytes) {
        continue;
      }
      size_t offset = 0;
      for (size_t part = 0; part < buffer.sizes.size(); ++part) {
        std::memcpy(buffer.addresses[part],
                    object->second.data() + offset,
                    buffer.sizes[part]);
        offset += buffer.sizes[part];
      }
      results[index] = 1;
      if (stats != nullptr) {
        stats->record_read(
            disk_keys_.count(keys[index]) == 0, /*source_location=*/2, bytes);
      }
    }
    if (result_count_.has_value()) {
      results.resize(*result_count_);
    }
    return results;
  }
  std::vector<uint8_t> batch_probe(const std::vector<std::string>& keys,
                                   BlockType recovery_type,
                                   size_t block_count,
                                   size_t swa_width,
                                   size_t swa_stride) override {
    ++probe_calls_;
    last_swa_width_ = swa_width;
    last_swa_stride_ = swa_stride;
    last_recovery_type_ = recovery_type;
    last_block_count_ = block_count;
    last_probe_keys_ = keys;
    std::vector<uint8_t> hits;
    hits.reserve(keys.size());
    for (const auto& key : keys) {
      hits.push_back((key.empty() && recovery_type == BlockType::SWA) ||
                     objects_->count(key) != 0);
    }
    return hits;
  }

  std::vector<std::string> last_put_keys_;
  size_t probe_calls_ = 0;
  std::vector<std::string> last_probe_keys_;
  std::optional<BlockType> last_recovery_type_;
  size_t last_block_count_ = 0;
  size_t last_swa_width_ = 0;
  size_t last_swa_stride_ = 0;
  std::unordered_set<std::string> disk_keys_;
  MooncakeStoreBackendConfig config_;
  std::vector<StoreRegisteredRange> ranges_;
  std::optional<size_t> result_count_;
  std::unordered_set<std::string> failed_gets_;
  std::unordered_set<std::string> failed_puts_;
  int32_t batch_get_calls_ = 0;

 private:
  std::shared_ptr<StoreObjects> objects_;
};

// Only this unit-test executable supplies these backend definitions. The
// separate integration target links the real Mooncake backend. Store itself
// always runs its public init/put/get/exist paths, including tensor
// registration.
std::shared_ptr<MemoryStoreTransport> pending_transport;
std::unordered_map<const MooncakeStoreBackend*,
                   std::shared_ptr<MemoryStoreTransport>>
    backend_transports;
std::unordered_map<const KVCacheStore*, const MooncakeStoreBackend*>
    store_backends;
const MooncakeStoreBackend* initialized_backend = nullptr;

MemoryStoreTransport& transport_for(const KVCacheStore& store) {
  return *backend_transports.at(store_backends.at(&store));
}

void initialize_store(KVCacheStore* store,
                      const KVCacheStoreInitConfig& config,
                      HostCacheStoreIndex index) {
  pending_transport =
      std::make_shared<MemoryStoreTransport>(std::make_shared<StoreObjects>());
  CHECK(store->init(config, std::move(index)));
  store_backends[store] = initialized_backend;
  pending_transport.reset();
}

void use_transport(KVCacheStore* store,
                   std::unique_ptr<MemoryStoreTransport> transport) {
  transport->config_ = transport_for(*store).config_;
  transport->ranges_ = transport_for(*store).ranges_;
  backend_transports.at(store_backends.at(store)) = std::move(transport);
}

std::vector<StorageProbeKey> to_probe_keys(
    const std::vector<BlockTransferInfo>& infos) {
  std::vector<StorageProbeKey> probe_keys;
  probe_keys.reserve(infos.size());
  for (const BlockTransferInfo& info : infos) {
    probe_keys.emplace_back(StorageProbeKey{
        info.block_type, XXH3Key(info.hash_key), /*pinned=*/false});
  }
  return probe_keys;
}

std::vector<std::string> observe_keys(KVCacheStore& store,
                                      std::vector<BlockTransferInfo> infos) {
  store.batch_exist(to_probe_keys(infos));
  return transport_for(store).last_probe_keys_;
}

}  // namespace

MooncakeStoreBackend::~MooncakeStoreBackend() {
  backend_transports.erase(this);
}
bool MooncakeStoreBackend::init(
    const MooncakeStoreBackendConfig& config,
    const std::vector<StoreRegisteredRange>& ranges) {
  CHECK(pending_transport != nullptr);
  pending_transport->config_ = config;
  pending_transport->ranges_ = ranges;
  backend_transports[this] = pending_transport;
  initialized_backend = this;
  return true;
}
std::vector<uint8_t> MooncakeStoreBackend::batch_put(
    const std::vector<std::string>& keys,
    const std::vector<MultiBuffer>& buffers) {
  return backend_transports.at(this)->batch_put(keys, buffers);
}
std::vector<uint8_t> MooncakeStoreBackend::batch_get(
    const std::vector<std::string>& keys,
    const std::vector<MultiBuffer>& buffers,
    StoreGetStats* stats) {
  return backend_transports.at(this)->batch_get(keys, buffers, stats);
}
std::vector<uint8_t> MooncakeStoreBackend::batch_probe(
    const std::vector<std::string>& keys,
    BlockType recovery_type,
    size_t block_count,
    size_t swa_width,
    size_t swa_stride) {
  return backend_transports.at(this)->batch_probe(
      keys, recovery_type, block_count, swa_width, swa_stride);
}

namespace {

using test::canonical_store_group;
using test::make_store_config;

KVCache make_attention_cache(int64_t host_blocks, int64_t width) {
  const torch::TensorOptions options =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  return KVCache(
      KVCacheTensors{torch::zeros({host_blocks, 2, width}, options),
                     torch::zeros({host_blocks, 2, width}, options)});
}

KVCache make_linear_cache(int64_t host_blocks, int64_t width) {
  const torch::TensorOptions options =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  return KVCache(LinearAttentionKVCacheTensors{
      torch::zeros({host_blocks, 1, width}, options),
      torch::zeros({host_blocks, 1, width}, options)});
}

KVCache make_compressed_kpool_cache(int64_t host_blocks,
                                    int64_t index_width,
                                    int64_t tail_blocks) {
  const torch::TensorOptions options =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  IndexedKVCacheTensors tensors;
  tensors.kv_cache_tensors.key_cache =
      torch::zeros({host_blocks, 2, 8}, options);
  tensors.index_cache = torch::zeros({host_blocks, 2, 1, index_width}, options);
  tensors.index_cache_scale = torch::zeros({host_blocks, 2, 1}, options);
  tensors.kpool_tail = torch::zeros({tail_blocks, 2, 4, index_width}, options);
  return KVCache(tensors);
}

BlockTransferInfo make_block_info(uint8_t hash_value,
                                  BlockType block_type = BlockType::KV,
                                  int32_t destination_block_id = 0) {
  std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN> hash_key;
  hash_key.fill(hash_value);
  return BlockTransferInfo(/*src_id=*/0,
                           destination_block_id,
                           hash_key.data(),
                           TransferType::G2H,
                           block_type);
}

std::string key_for_component(const std::vector<std::string>& keys,
                              const std::string& component) {
  const auto key =
      std::find_if(keys.begin(), keys.end(), [&component](const auto& entry) {
        return entry.find(":" + component + ":") != std::string::npos;
      });
  return key == keys.end() ? "" : *key;
}

TEST(KVCacheStoreDeathTest, RejectsTransportResultCountMismatch) {
  KVCache cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  KVCacheStore store;
  HostCacheStoreIndex index;
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/0,
                          "main",
                          {canonical_store_group(cache, BlockType::KV)}});
  initialize_store(&store, make_store_config(), std::move(index));
  auto objects = std::make_shared<StoreObjects>();
  auto transport = std::make_unique<MemoryStoreTransport>(objects);
  MemoryStoreTransport* transport_ptr = transport.get();
  use_transport(&store, std::move(transport));
  std::vector<BlockTransferInfo> infos = {make_block_info(102)};
  Slice<BlockTransferInfo> slice(infos);
  for (size_t result_count : {0U, 2U}) {
    transport_ptr->result_count_ = result_count;
    EXPECT_DEATH(store.batch_put(slice), "results.size\\(\\)");
    EXPECT_DEATH(store.batch_get_with_status(slice), "results.size\\(\\)");
  }
}

TEST(KVCacheStoreDeathTest, RejectsEmptyHostCachesBeforeStoreSetup) {
  EXPECT_DEATH(
      {
        KVCacheStore store;
        store.init(make_store_config(), {});
      },
      "requires Host caches");
}

TEST(KVCacheStoreTest, TargetKeyDoesNotDependOnDraftRegistration) {
  KVCache target_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  KVCache draft_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/4);

  KVCacheStore target_only_store;
  HostCacheStoreIndex target_only_index;
  target_only_index[BlockType::KV].emplace_back(HostCacheStoreEntry{
      /*cache_handle=*/0,
      "main",
      {canonical_store_group(target_cache, BlockType::KV)}});
  initialize_store(
      &target_only_store, make_store_config(), std::move(target_only_index));

  KVCacheStore speculative_store;
  HostCacheStoreIndex speculative_index;
  speculative_index[BlockType::KV].emplace_back(HostCacheStoreEntry{
      /*cache_handle=*/0,
      "main",
      {canonical_store_group(target_cache, BlockType::KV)}});
  speculative_index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/1,
                          "spec_draft::mtp::draft-model",
                          {canonical_store_group(draft_cache, BlockType::KV)}});
  initialize_store(
      &speculative_store, make_store_config(), std::move(speculative_index));

  const std::vector<BlockTransferInfo> block_info = {make_block_info(3)};
  const auto target_only_keys = observe_keys(target_only_store, block_info);
  const auto speculative_keys = observe_keys(speculative_store, block_info);

  ASSERT_EQ(target_only_keys.size(), 1U);
  ASSERT_EQ(speculative_keys.size(), 2U);
  const auto groups = speculative_store.store_key_prefixes();
  std::vector<std::string> prefixes = groups.kv;
  ASSERT_EQ(prefixes.size(), speculative_keys.size());
  for (auto& prefix : prefixes) {
    prefix.append(reinterpret_cast<const char*>(block_info.front().hash_key),
                  XXH3_128BITS_HASH_VALUE_LEN);
  }
  auto expected_keys = speculative_keys;
  std::sort(expected_keys.begin(), expected_keys.end());
  EXPECT_EQ(prefixes, expected_keys);

  EXPECT_EQ(target_only_keys.front(),
            key_for_component(speculative_keys, "main"));
  EXPECT_NE(
      key_for_component(speculative_keys, "main"),
      key_for_component(speculative_keys, "spec_draft::mtp::draft-model"));
}

TEST(KVCacheStoreTest, DraftKeyDependsOnTargetDraftAndAlgorithm) {
  KVCache draft_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/4);
  const std::vector<BlockTransferInfo> block_info = {make_block_info(5)};

  const auto build_draft_key = [&draft_cache, &block_info](
                                   const std::string& target_model_id,
                                   const std::string& component) {
    KVCacheStore store;
    HostCacheStoreIndex index;
    index[BlockType::KV].emplace_back(HostCacheStoreEntry{
        /*cache_handle=*/1,
        component,
        {canonical_store_group(draft_cache, BlockType::KV)}});
    initialize_store(
        &store, make_store_config(target_model_id), std::move(index));
    return observe_keys(store, block_info).front();
  };

  const std::string baseline =
      build_draft_key("target-a", "spec_draft::mtp::draft-a");
  EXPECT_NE(baseline, build_draft_key("target-b", "spec_draft::mtp::draft-a"));
  EXPECT_NE(baseline, build_draft_key("target-a", "spec_draft::mtp::draft-b"));
  EXPECT_NE(baseline,
            build_draft_key("target-a", "spec_draft::dspark::draft-a"));
  EXPECT_EQ(baseline, build_draft_key("target-a", "spec_draft::mtp::draft-a"));
}

// The CP index write mode changes which physical pages of an INDEX resource
// hold valid data while leaving every tensor shape identical, so the object
// keys must separate the modes: a replicated reader scoring a sharded
// writer's stale peer pages as valid is exactly the silent cross-mode hit
// the schema field exists to prevent.
TEST(KVCacheStoreTest, SchemaExcludesHostCapacity) {
  KVCache small_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  KVCache large_cache = make_attention_cache(/*host_blocks=*/5, /*width=*/8);
  KVCache different_cache =
      make_attention_cache(/*host_blocks=*/2, /*width=*/16);
  const std::vector<BlockTransferInfo> block_info = {make_block_info(7)};

  const auto build_target_key = [&block_info](KVCache* cache) {
    KVCacheStore store;
    HostCacheStoreIndex index;
    index[BlockType::KV].emplace_back(
        HostCacheStoreEntry{/*cache_handle=*/0,
                            "main",
                            {canonical_store_group(*cache, BlockType::KV)}});
    initialize_store(&store, make_store_config(), std::move(index));
    return observe_keys(store, block_info).front();
  };

  EXPECT_EQ(build_target_key(&small_cache), build_target_key(&large_cache));
  EXPECT_NE(build_target_key(&small_cache), build_target_key(&different_cache));
}

TEST(KVCacheStoreTest, KvOnlyStoreLeavesCompressedKPoolTailUntouched) {
  KVCache cache = make_compressed_kpool_cache(
      /*host_blocks=*/2, /*index_width=*/8, /*tail_blocks=*/3);
  auto kv_group = canonical_store_group(cache, BlockType::KV);
  const BlockTypeTensorMap kv_tensors = kv_group.tensors;
  ASSERT_EQ(kv_tensors.size(), 3U);
  ASSERT_EQ(kv_tensors.count(KVCacheTensorRole::INDEX), 1U);
  ASSERT_EQ(kv_tensors.count(KVCacheTensorRole::INDEX_SCALE), 1U);
  EXPECT_EQ(kv_tensors.count(KVCacheTensorRole::KPOOL_TAIL), 0U);
  HostCacheStoreIndex index;
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/0, "main", {std::move(kv_group)}});
  KVCacheStore store;
  initialize_store(
      &store, make_store_config("compressed-kpool"), std::move(index));

  const std::vector<BlockTransferInfo> kv_info = {
      make_block_info(81, BlockType::KV)};
  const std::vector<BlockTransferInfo> tail_info = {
      make_block_info(81, BlockType::LINEAR)};
  const torch::Tensor tail = cache.get_kpool_tail();
  tail[0].fill_(17);
  const torch::Tensor tail_before = tail.clone();
  for (const auto& [role, tensor] : kv_tensors) {
    tensor[0].fill_(1 + static_cast<int32_t>(role));
  }
  ASSERT_EQ(store.batch_put(kv_info), 1U);
  EXPECT_EQ(store.batch_put(tail_info), 0U);
  std::vector<BlockTransferInfo> kv_get = {
      make_block_info(81, BlockType::KV, 1)};
  Slice<BlockTransferInfo> kv_get_slice(kv_get);
  ASSERT_EQ(store.batch_get_with_status(kv_get_slice),
            std::vector<uint8_t>({1}));
  std::vector<BlockTransferInfo> lin_get = {
      make_block_info(81, BlockType::LINEAR, 1)};
  Slice<BlockTransferInfo> lin_get_slice(lin_get);
  EXPECT_EQ(store.batch_get_with_status(lin_get_slice),
            std::vector<uint8_t>({0}));
  for (const auto& [role, tensor] : kv_tensors) {
    EXPECT_TRUE(torch::equal(tensor[0], tensor[1]))
        << KVCacheTensorRole(role).to_string();
  }
  EXPECT_TRUE(torch::equal(tail, tail_before));

  KVCache different_index = make_compressed_kpool_cache(
      /*host_blocks=*/2, /*index_width=*/16, /*tail_blocks=*/3);
  HostCacheStoreIndex different_index_layout;
  different_index_layout[BlockType::KV].emplace_back(HostCacheStoreEntry{
      /*cache_handle=*/0,
      "main",
      {canonical_store_group(different_index, BlockType::KV)}});
  KVCacheStore different_store;
  initialize_store(&different_store,
                   make_store_config("compressed-kpool"),
                   std::move(different_index_layout));
  EXPECT_NE(observe_keys(store, kv_info).front(),
            observe_keys(different_store, kv_info).front());
}

TEST(KVCacheStoreTest, CanonicalKeyUsesFullHostPrefixAndTracksSlotTokens) {
  KVCache cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  const std::vector<BlockTransferInfo> block_info = {make_block_info(8)};

  const auto build_key = [&cache, &block_info](int64_t block_size) {
    KVCacheStore store;
    HostCacheStoreIndex index;
    index[BlockType::KV].emplace_back(
        HostCacheStoreEntry{/*cache_handle=*/0,
                            "main",
                            {canonical_store_group(cache, BlockType::KV)},
                            block_size});
    KVCacheStoreInitConfig config = make_store_config("target-model");
    initialize_store(&store, config, std::move(index));
    const auto keys = observe_keys(store, block_info);
    EXPECT_EQ(keys.size(), 1U);
    return keys.front();
  };

  const std::string key_64 = build_key(/*block_size=*/64);
  const std::string key_128 = build_key(/*block_size=*/128);
  EXPECT_EQ(key_64.rfind("xllm-kv-full-host-v2:", 0), 0U);
  EXPECT_NE(key_64, key_128);
}

TEST(KVCacheStoreTest, SelectsOnlyExplicitRdmaDevices) {
  KVCacheStoreInitConfig config = make_store_config();
  config.protocol = "rdma";
  config.rdma_devices = "mlx5_0,mlx5_1";
  KVCache cache = make_attention_cache(2, 8);
  KVCacheStore explicit_store;
  initialize_store(
      &explicit_store,
      config,
      {{BlockType::KV,
        {{0, "main", {canonical_store_group(cache, BlockType::KV)}}}}});
  EXPECT_EQ(transport_for(explicit_store).config_.rdma_devices,
            "mlx5_0,mlx5_1");

  config.rdma_devices.clear();
  xllm::tests::ScopedEnvironmentVariable device_names("DEVICE_NAMES");
  ASSERT_TRUE(device_names.set("legacy_hca"));
  KVCacheStore automatic_store;
  initialize_store(
      &automatic_store,
      config,
      {{BlockType::KV,
        {{0, "main", {canonical_store_group(cache, BlockType::KV)}}}}});
  EXPECT_TRUE(transport_for(automatic_store).config_.rdma_devices.empty());
}

TEST(KVCacheStoreTest, TcpIgnoresRdmaDevices) {
  KVCacheStoreInitConfig config = make_store_config();
  config.protocol = "tcp";
  config.rdma_devices = "mlx5_0";

  KVCache cache = make_attention_cache(2, 8);
  KVCacheStore store;
  initialize_store(
      &store,
      config,
      {{BlockType::KV,
        {{0, "main", {canonical_store_group(cache, BlockType::KV)}}}}});
  EXPECT_TRUE(transport_for(store).config_.rdma_devices.empty());
}

TEST(KVCacheStoreDeathTest, RejectsDuplicateKeyComponentsPerBlockType) {
  KVCache target_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  KVCache draft_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/4);

  EXPECT_DEATH(
      {
        KVCacheStore store;
        HostCacheStoreIndex index;
        index[BlockType::KV].emplace_back(HostCacheStoreEntry{
            /*cache_handle=*/0,
            "main",
            {canonical_store_group(target_cache, BlockType::KV)}});
        index[BlockType::KV].emplace_back(HostCacheStoreEntry{
            /*cache_handle=*/1,
            "main",
            {canonical_store_group(draft_cache, BlockType::KV)}});
        initialize_store(&store, make_store_config(), std::move(index));
      },
      "Duplicate KVCacheStore key component");
}

TEST(KVCacheStoreTest, ObjectPresenceRequiresEveryComponentObject) {
  KVCache target_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  KVCache draft_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/4);
  KVCacheStore store;
  HostCacheStoreIndex index;
  index[BlockType::KV].emplace_back(HostCacheStoreEntry{
      /*cache_handle=*/0,
      "main",
      {canonical_store_group(target_cache, BlockType::KV)}});
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/1,
                          "spec_draft::mtp::draft-model",
                          {canonical_store_group(draft_cache, BlockType::KV)}});
  initialize_store(&store, make_store_config(), std::move(index));

  const std::vector<BlockTransferInfo> block_info = {
      make_block_info(11, BlockType::KV, /*destination_block_id=*/0),
      make_block_info(12, BlockType::KV, /*destination_block_id=*/1),
      make_block_info(13, BlockType::KV, /*destination_block_id=*/0)};
  const auto keys = observe_keys(store, block_info);
  ASSERT_EQ(keys.size(), 6U);
  auto objects = std::make_shared<StoreObjects>();
  use_transport(&store, std::make_unique<MemoryStoreTransport>(objects));
  // Both components of the first block and only one of the second.
  for (size_t i = 0; i < 3; ++i) {
    (*objects)[keys[i]] = {};
  }
  EXPECT_EQ(store.batch_exist(to_probe_keys(block_info)),
            std::vector<uint8_t>({1, 0, 0}));
  EXPECT_EQ(transport_for(store).last_probe_keys_, keys);
  EXPECT_EQ(transport_for(store).batch_get_calls_, 0);
  EXPECT_EQ(transport_for(store).last_recovery_type_, BlockType::KV);
  EXPECT_EQ(transport_for(store).last_block_count_, 3u);
}

TEST(KVCacheStoreTest, GroupedProbeReturnsLogicalHitsAndSkipsEmptySlots) {
  KVCache cache = make_attention_cache(4, 8);
  KVCache linear = make_linear_cache(4, 8);
  KVCacheStore store;
  initialize_store(
      &store,
      make_store_config(),
      {{BlockType::KV,
        {{0, "main", {canonical_store_group(cache, BlockType::KV)}}}},
       {BlockType::LINEAR,
        {{0, "main", {canonical_store_group(linear, BlockType::LINEAR)}}}},
       {BlockType::SWA,
        {{0, "main", {canonical_store_group(cache, BlockType::KV)}}}}});
  std::vector<BlockTransferInfo> groups = {
      make_block_info(3, BlockType::LINEAR),
      make_block_info(2, BlockType::SWA),
      make_block_info(3, BlockType::SWA),
      make_block_info(4, BlockType::LINEAR),
      make_block_info(3, BlockType::SWA),
      make_block_info(4, BlockType::SWA)};
  auto objects = std::make_shared<StoreObjects>();
  for (const size_t index : {0, 2, 3}) {
    for (const auto& key : observe_keys(store, {groups[index]})) {
      (*objects)[key] = {};
    }
  }
  use_transport(&store, std::make_unique<MemoryStoreTransport>(objects));
  const auto& transport = transport_for(store);
  std::vector<StorageProbeKey> probe_groups = to_probe_keys(groups);
  probe_groups[1].pinned = true;
  EXPECT_EQ(store.batch_exist(probe_groups,
                              /*group_size=*/3,
                              /*window=*/1,
                              /*stride=*/1),
            std::vector<uint8_t>({1, 1, 1, 1, 1, 0}));
  EXPECT_EQ(transport.probe_calls_, 1u);
  EXPECT_EQ(transport.last_recovery_type_, BlockType::SWA);
  EXPECT_EQ(transport.last_block_count_, 2u);
  EXPECT_EQ(transport.last_swa_width_, 1u);
  EXPECT_EQ(transport.last_swa_stride_, 1u);
  ASSERT_EQ(transport.last_probe_keys_.size(), 6u);
  EXPECT_TRUE(transport.last_probe_keys_[1].empty());
}

TEST(KVCacheStoreTest, ExecuteStorageProbeReturnsPerBlockTypeHitMaps) {
  KVCache kv_cache = make_attention_cache(4, 8);
  KVCache linear_cache = make_linear_cache(4, 8);
  KVCache swa_cache = make_attention_cache(4, 8);
  KVCacheStore store;
  initialize_store(
      &store,
      make_store_config(),
      {{BlockType::KV,
        {{0, "main", {canonical_store_group(kv_cache, BlockType::KV)}}}},
       {BlockType::LINEAR,
        {{0,
          "main",
          {canonical_store_group(linear_cache, BlockType::LINEAR)}}}},
       {BlockType::SWA,
        {{0, "main", {canonical_store_group(swa_cache, BlockType::KV)}}}}});

  auto run_probe = [&](const StorageProbeRequest& probe) {
    return store.probe_storage(probe);
  };

  auto make_key = [](int32_t seed) {
    const BlockTransferInfo info = make_block_info(seed, BlockType::KV);
    return XXH3Key(info.hash_key);
  };

  // Pure KV: single metadata query, only BlockType::KV in result map.
  {
    auto objects = std::make_shared<StoreObjects>();
    StorageProbeRequest probe;
    probe.keys[BlockType::KV].hash_keys = {
        make_key(1), make_key(2), make_key(3)};
    for (const auto& key : observe_keys(store,
                                        {make_block_info(1, BlockType::KV),
                                         make_block_info(2, BlockType::KV)})) {
      (*objects)[key] = {};
    }
    use_transport(&store, std::make_unique<MemoryStoreTransport>(objects));
    const auto result = run_probe(probe);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(transport_for(store).probe_calls_, 1u);
    EXPECT_EQ(result->hits.size(), 1u);
    EXPECT_EQ(result->hits.at(BlockType::KV), std::vector<uint8_t>({1, 1, 0}));
  }

  // KV + LINEAR + SWA mixed: KV miss before boundary 0 skips aux query.
  {
    auto objects = std::make_shared<StoreObjects>();
    StorageProbeRequest probe;
    probe.boundaries = {2, 4};
    probe.swa_width = 2;
    probe.swa_stride = 1;
    probe.keys[BlockType::KV].hash_keys = {
        make_key(1), make_key(2), make_key(3), make_key(4)};
    probe.keys[BlockType::LINEAR] = {{make_key(10), make_key(11)}, {0, 0}};
    probe.keys[BlockType::SWA] = {{make_key(20), make_key(21), make_key(22)},
                                  {1, 0, 0}};
    for (const auto& key :
         observe_keys(store, {make_block_info(1, BlockType::KV)})) {
      (*objects)[key] = {};
    }
    use_transport(&store, std::make_unique<MemoryStoreTransport>(objects));
    const auto result = run_probe(probe);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(transport_for(store).probe_calls_, 1u);
    EXPECT_EQ(result->hits.at(BlockType::KV),
              std::vector<uint8_t>({1, 0, 0, 0}));
    EXPECT_EQ(result->hits.at(BlockType::LINEAR), std::vector<uint8_t>({0, 0}));
    EXPECT_EQ(result->hits.at(BlockType::SWA), std::vector<uint8_t>({0, 0, 0}));
  }

  // KV + LINEAR + SWA mixed: KV covers boundary 0 only (prefix=3), truncating
  // aux probe to candidate 0 with pinned SWA slot skipped as empty key.
  {
    auto objects = std::make_shared<StoreObjects>();
    StorageProbeRequest probe;
    probe.boundaries = {2, 4};
    probe.swa_width = 2;
    probe.swa_stride = 1;
    probe.keys[BlockType::KV].hash_keys = {
        make_key(1), make_key(2), make_key(3), make_key(4)};
    probe.keys[BlockType::LINEAR] = {{make_key(10), make_key(11)}, {0, 0}};
    probe.keys[BlockType::SWA] = {{make_key(20), make_key(21), make_key(22)},
                                  {1, 0, 0}};
    for (const BlockTransferInfo& info :
         {make_block_info(1, BlockType::KV),
          make_block_info(2, BlockType::KV),
          make_block_info(3, BlockType::KV),
          make_block_info(10, BlockType::LINEAR),
          make_block_info(11, BlockType::LINEAR),
          make_block_info(21, BlockType::SWA),
          make_block_info(22, BlockType::SWA)}) {
      for (const auto& key : observe_keys(store, {info})) {
        (*objects)[key] = {};
      }
    }
    use_transport(&store, std::make_unique<MemoryStoreTransport>(objects));
    const auto result = run_probe(probe);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(transport_for(store).probe_calls_, 2u);
    EXPECT_EQ(transport_for(store).last_block_count_, 1u);
    EXPECT_EQ(result->hits.at(BlockType::KV),
              std::vector<uint8_t>({1, 1, 1, 0}));
    EXPECT_EQ(result->hits.at(BlockType::LINEAR), std::vector<uint8_t>({1, 0}));
    EXPECT_EQ(result->hits.at(BlockType::SWA), std::vector<uint8_t>({1, 1, 0}));
  }

  // LINEAR-only: fixed-size mode does not send empty keys even if pinned set.
  {
    auto objects = std::make_shared<StoreObjects>();
    StorageProbeRequest probe;
    probe.boundaries = {1, 2};
    probe.keys[BlockType::KV].hash_keys = {make_key(1), make_key(2)};
    probe.keys[BlockType::LINEAR] = {{make_key(10), make_key(11)}, {1, 0}};
    for (const BlockTransferInfo& info :
         {make_block_info(1, BlockType::KV),
          make_block_info(2, BlockType::KV),
          make_block_info(10, BlockType::LINEAR),
          make_block_info(11, BlockType::LINEAR)}) {
      for (const auto& key : observe_keys(store, {info})) {
        (*objects)[key] = {};
      }
    }
    use_transport(&store, std::make_unique<MemoryStoreTransport>(objects));
    const auto result = run_probe(probe);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(transport_for(store).probe_calls_, 2u);
    EXPECT_EQ(transport_for(store).last_recovery_type_, BlockType::LINEAR);
    for (const std::string& key : transport_for(store).last_probe_keys_) {
      EXPECT_FALSE(key.empty());
    }
    EXPECT_EQ(result->hits.at(BlockType::LINEAR), std::vector<uint8_t>({1, 1}));
    EXPECT_FALSE(result->hits.contains(BlockType::SWA));
  }
}

TEST(KVCacheStoreTest, RecordsGetVolumePerReplicaTier) {
  KVCache cache = make_attention_cache(3, 8);
  KVCacheStore store;
  initialize_store(
      &store,
      make_store_config(),
      {{BlockType::KV,
        {{0, "main", {canonical_store_group(cache, BlockType::KV)}}}}});
  std::vector<BlockTransferInfo> infos = {
      make_block_info(20),
      make_block_info(21, BlockType::KV, 1),
      make_block_info(22, BlockType::KV, 2)};
  ASSERT_EQ(store.batch_put(infos), 3U);
  const auto keys = observe_keys(store, infos);
  ASSERT_EQ(keys.size(), 3U);
  transport_for(store).disk_keys_.insert(keys[1]);
  transport_for(store).failed_gets_.insert(keys[2]);
  StoreGetStats stats;
  Slice<BlockTransferInfo> slice(infos);
  ASSERT_EQ(store.batch_get_with_status(slice, &stats),
            std::vector<uint8_t>({1, 1, 0}));
  EXPECT_EQ(transport_for(store).batch_get_calls_, 1);
  EXPECT_EQ(stats.mooncake_query_us, 17U);
  const uint64_t object_bytes =
      cache.get_k_cache()[0].nbytes() + cache.get_v_cache()[0].nbytes();
  EXPECT_EQ(stats.read_bytes, 2 * object_bytes);
  EXPECT_EQ(stats.memory_objects, 1U);
  EXPECT_EQ(stats.memory_bytes, object_bytes);
  EXPECT_EQ(stats.disk_objects, 1U);
  EXPECT_EQ(stats.disk_bytes, object_bytes);
  EXPECT_EQ(stats.location_unknown_objects, 2U);
}

TEST(KVCacheStoreTest, RestoresBatchBlocksWithIndependentMisses) {
  KVCache cache = make_attention_cache(/*host_blocks=*/6, /*width=*/8);
  cache.get_k_cache()[0].fill_(7);
  cache.get_v_cache()[0].fill_(70);
  cache.get_k_cache()[1].fill_(9);
  cache.get_v_cache()[1].fill_(90);

  KVCacheStore store;
  HostCacheStoreIndex index;
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/0,
                          "main",
                          {canonical_store_group(cache, BlockType::KV)}});
  initialize_store(&store, make_store_config(), std::move(index));

  const std::vector<BlockTransferInfo> sources = {
      make_block_info(/*hash_value=*/94),
      make_block_info(
          /*hash_value=*/95, BlockType::KV, /*destination_block_id=*/1)};
  ASSERT_EQ(store.batch_put(sources), 2U);

  std::vector<BlockTransferInfo> destinations = {
      make_block_info(
          /*hash_value=*/97, BlockType::KV, /*destination_block_id=*/2),
      make_block_info(
          /*hash_value=*/94, BlockType::KV, /*destination_block_id=*/3),
      make_block_info(
          /*hash_value=*/96, BlockType::KV, /*destination_block_id=*/4),
      make_block_info(
          /*hash_value=*/95, BlockType::KV, /*destination_block_id=*/5)};
  Slice<BlockTransferInfo> destination_slice(destinations);
  EXPECT_EQ(store.batch_get_with_status(destination_slice),
            std::vector<uint8_t>({0, 1, 0, 1}));
  EXPECT_TRUE(torch::equal(cache.get_k_cache()[3], cache.get_k_cache()[0]));
  EXPECT_TRUE(torch::equal(cache.get_v_cache()[3], cache.get_v_cache()[0]));
  EXPECT_TRUE(torch::equal(cache.get_k_cache()[5], cache.get_k_cache()[1]));
  EXPECT_TRUE(torch::equal(cache.get_v_cache()[5], cache.get_v_cache()[1]));
  EXPECT_EQ(cache.get_k_cache()[2].count_nonzero().item<int64_t>(), 0);
  EXPECT_EQ(cache.get_v_cache()[2].count_nonzero().item<int64_t>(), 0);
  EXPECT_EQ(cache.get_k_cache()[4].count_nonzero().item<int64_t>(), 0);
  EXPECT_EQ(cache.get_v_cache()[4].count_nonzero().item<int64_t>(), 0);
}

TEST(KVCacheStoreTest, DeduplicatesPhysicalKeysAndRespectsBlockTypeEntries) {
  KVCache target_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  KVCache draft_cache = make_attention_cache(/*host_blocks=*/2, /*width=*/4);
  KVCache linear_cache = make_linear_cache(/*host_blocks=*/2, /*width=*/6);
  KVCacheStore store;
  HostCacheStoreIndex index;
  index[BlockType::KV].emplace_back(HostCacheStoreEntry{
      /*cache_handle=*/0,
      "main",
      {canonical_store_group(target_cache, BlockType::KV)}});
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/1,
                          "spec_draft::mtp::draft-model",
                          {canonical_store_group(draft_cache, BlockType::KV)}});
  index[BlockType::LINEAR].emplace_back(HostCacheStoreEntry{
      /*cache_handle=*/0,
      "main",
      {canonical_store_group(linear_cache, BlockType::LINEAR)}});
  initialize_store(&store, make_store_config(), std::move(index));

  const auto report = store.store_key_prefixes();
  for (const BlockType type : {BlockType::KV, BlockType::LINEAR}) {
    const auto item = make_block_info(11, type);
    const auto& group = type == BlockType::KV ? report.kv : report.linear;
    std::vector<std::string> actual;
    for (const auto& prefix : group) {
      actual.emplace_back(prefix).append(
          reinterpret_cast<const char*>(item.hash_key),
          XXH3_128BITS_HASH_VALUE_LEN);
    }
    auto expected = observe_keys(store, {item});
    std::sort(expected.begin(), expected.end());
    EXPECT_EQ(actual, expected);
  }
  const std::vector<BlockTransferInfo> duplicate_kv = {
      make_block_info(11, BlockType::KV, /*destination_block_id=*/0),
      make_block_info(11, BlockType::KV, /*destination_block_id=*/1)};
  ASSERT_EQ(store.batch_put(duplicate_kv), 2U);
  EXPECT_EQ(transport_for(store).last_put_keys_.size(), 2U);
  const std::vector<BlockTransferInfo> linear = {
      make_block_info(12, BlockType::LINEAR)};
  ASSERT_EQ(store.batch_put(linear), 1U);
  EXPECT_EQ(transport_for(store).last_put_keys_.size(), 1U);
}

TEST(KVCacheStoreTest, FailsDuplicateGetKeysWithoutStoreAccess) {
  KVCache cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  KVCacheStore store;
  HostCacheStoreIndex index;
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/0,
                          "main",
                          {canonical_store_group(cache, BlockType::KV)}});
  initialize_store(&store, make_store_config(), std::move(index));

  std::vector<BlockTransferInfo> block_info = {
      make_block_info(13, BlockType::KV, /*destination_block_id=*/0),
      make_block_info(13, BlockType::KV, /*destination_block_id=*/1)};
  Slice<BlockTransferInfo> slice(block_info);

  EXPECT_EQ(store.batch_get_with_status(slice), std::vector<uint8_t>({0, 0}));
  EXPECT_EQ(transport_for(store).batch_get_calls_, 0);
}

TEST(KVCacheStoreTest, RestoresIndexScaleWithoutAliasing) {
  const torch::TensorOptions options =
      torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCPU);
  DeepSeekV4KVCacheTensors tensors;
  tensors.key_cache = torch::zeros({3, 1, 128, 1, 16}, options);
  tensors.index_cache =
      torch::zeros({3, 1, 128, 1, 8}, options.dtype(torch::kInt8));
  tensors.indexer_cache_scale =
      torch::zeros({3, 1, 128, 1}, options.dtype(torch::kFloat16));
  KVCache c1(tensors);
  tensors.key_cache = torch::zeros_like(tensors.key_cache);
  tensors.index_cache = torch::zeros_like(tensors.index_cache);
  tensors.indexer_cache_scale = torch::zeros_like(tensors.indexer_cache_scale);
  KVCache c2(tensors);
  HostCacheStoreIndex index;
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/0,
                          "main",
                          {canonical_store_group(c1, BlockType::KV, {0}),
                           canonical_store_group(c2, BlockType::KV, {1})},
                          128});
  KVCacheStore store;
  auto objects = std::make_shared<StoreObjects>();
  KVCacheStoreInitConfig config = make_store_config("deepseek-v41");
  initialize_store(&store, config, std::move(index));
  use_transport(&store, std::make_unique<MemoryStoreTransport>(objects));
  const std::vector<KVCache*> caches = {&c1, &c2};
  for (size_t index = 0; index < caches.size(); ++index) {
    const auto roles = caches[index]->get_block_type_tensors(BlockType::KV);
    ASSERT_EQ(roles.size(), 3u);
    for (const auto& [role, tensor] : roles) {
      tensor[0].fill_(static_cast<int32_t>(index + 1) * 10 +
                      static_cast<int32_t>(role));
    }
  }
  ASSERT_EQ(store.batch_put({make_block_info(44, BlockType::KV)}), 1u);
  std::vector<BlockTransferInfo> infos = {
      make_block_info(44, BlockType::KV, 2)};
  Slice<BlockTransferInfo> slice(infos);
  ASSERT_EQ(store.batch_get_with_status(slice), (std::vector<uint8_t>{1}));
  for (KVCache* cache : caches) {
    for (const auto& [role, tensor] :
         cache->get_block_type_tensors(BlockType::KV)) {
      EXPECT_TRUE(torch::equal(tensor[0], tensor[2]))
          << static_cast<int32_t>(role);
    }
  }
  // Both execution groups belong to one logical KV Store object.
  EXPECT_EQ(objects->size(), 1u);
}

TEST(KVCacheStoreTest, RestoresRoleBytesAndRequiresEveryRegisteredShard) {
  const torch::TensorOptions options =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  KVCache target(IndexedKVCacheTensors{
      KVCacheTensors{torch::zeros({3, 2, 8}, options), torch::Tensor()},
      torch::zeros({3, 2, 4}, options.dtype(torch::kInt8)),
      torch::zeros({3, 2, 1}, options)});
  KVCache draft = make_attention_cache(/*host_blocks=*/3, /*width=*/4);
  HostCacheStoreIndex index;
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/0,
                          "main",
                          {canonical_store_group(target, BlockType::KV)}});
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/1,
                          "draft",
                          {canonical_store_group(draft, BlockType::KV)}});
  KVCacheStore store;
  initialize_store(&store, make_store_config(), std::move(index));
  auto objects = std::make_shared<StoreObjects>();
  auto transport = std::make_unique<MemoryStoreTransport>(objects);
  MemoryStoreTransport* transport_ptr = transport.get();
  use_transport(&store, std::move(transport));

  const std::vector<KVCache*> caches = {&target, &draft};
  for (size_t cache_index = 0; cache_index < caches.size(); ++cache_index) {
    for (const auto& [role, tensor] :
         caches[cache_index]->get_block_type_tensors(BlockType::KV)) {
      tensor[0].fill_(1 + cache_index * 10 + static_cast<size_t>(role));
    }
  }
  const std::vector<BlockTransferInfo> put_info = {
      make_block_info(/*hash_value=*/44)};
  EXPECT_EQ(store.batch_put(put_info), 1U);
  EXPECT_EQ(objects->size(), 2U);
  std::vector<BlockTransferInfo> get_info = {make_block_info(
      /*hash_value=*/44, BlockType::KV, /*destination_block_id=*/2)};
  Slice<BlockTransferInfo> get_slice(get_info);
  EXPECT_EQ(store.batch_get_with_status(get_slice), std::vector<uint8_t>({1}));
  const std::vector<StorageProbeKey> exist_keys = to_probe_keys(get_info);
  EXPECT_EQ(store.batch_exist(exist_keys), std::vector<uint8_t>({1}));
  StoreGetStats stats;
  EXPECT_EQ(store.batch_get_with_status(get_slice, &stats),
            std::vector<uint8_t>({1}));
  EXPECT_EQ(stats.memory_objects, 2U);
  EXPECT_GT(stats.read_bytes, 0U);
  for (KVCache* cache : caches) {
    for (const auto& [role, tensor] :
         cache->get_block_type_tensors(BlockType::KV)) {
      EXPECT_TRUE(torch::equal(tensor[0], tensor[2]));
      tensor[2].zero_();
    }
  }

  const auto keys = observe_keys(store, put_info);
  const std::string draft_key = key_for_component(keys, "draft");
  transport_ptr->failed_gets_.emplace(draft_key);
  // Both objects exist, but a failed actual GET must remain a logical miss.
  EXPECT_EQ(store.batch_get_with_status(get_slice), std::vector<uint8_t>({0}));
  transport_ptr->failed_gets_.clear();
  objects->erase(draft_key);
  target.get_k_cache()[2].zero_();
  EXPECT_EQ(store.batch_get_with_status(get_slice), std::vector<uint8_t>({0}));
  // A partial backend GET may write one shard, but the logical block remains
  // a miss and cannot be published until all registered shards succeed.
  EXPECT_TRUE(torch::equal(target.get_k_cache()[0], target.get_k_cache()[2]));
  EXPECT_EQ(draft.get_k_cache()[2].count_nonzero().item<int64_t>(), 0);
  transport_ptr->failed_puts_.emplace(draft_key);
  EXPECT_EQ(store.batch_put(put_info), 0U);
  EXPECT_EQ(store.batch_exist(exist_keys), std::vector<uint8_t>({0}));
  transport_ptr->failed_puts_.clear();
  EXPECT_EQ(store.batch_put(put_info), 1U);
  EXPECT_EQ(store.batch_exist(exist_keys), std::vector<uint8_t>({1}));
  EXPECT_EQ(store.batch_get_with_status(get_slice), std::vector<uint8_t>({1}));
}

TEST(KVCacheStoreTest, RoleGroupSplitFiltersPutGetButNotExist) {
  const auto options =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  torch::Tensor node0_k = torch::zeros({4, 1, 2, 4}, options);
  torch::Tensor node0_idx =
      torch::zeros({4, 1, 2, 2}, options.dtype(torch::kInt8));
  torch::Tensor node1_k = torch::zeros({4, 1, 2, 4}, options);
  torch::Tensor node1_idx =
      torch::zeros({4, 1, 2, 2}, options.dtype(torch::kInt8));
  // Stripe 0 lives on node0 (host block 0); stripe 1 lives on node1 (host block
  // 1).
  node0_k[0].fill_(11.0f);
  node0_idx[0].fill_(21);
  node1_k[1].fill_(31.0f);
  node1_idx[1].fill_(41);

  auto make_role_group = [](KVCacheTensorRole::Value role,
                            const torch::Tensor& tensor,
                            const std::string& comp_name) {
    HostCacheStoreGroup group;
    group.layer_ids = {0};
    group.tensors.emplace(role, tensor);
    group.logical_components.emplace(
        role,
        std::vector<HostCacheLogicalComponent>{
            {comp_name, static_cast<size_t>(tensor[0][0].nbytes())}});
    return group;
  };

  auto objects = std::make_shared<StoreObjects>();
  auto init_node = [&](KVCacheStore* store,
                       const torch::Tensor& k_tensor,
                       const torch::Tensor& idx_tensor,
                       std::vector<uint8_t> local_mask) {
    HostCacheStoreIndex index;
    index[BlockType::KV].emplace_back(HostCacheStoreEntry{
        /*cache_handle=*/0,
        "target:main:key",
        {make_role_group(KVCacheTensorRole::KEY, k_tensor, "key")},
        /*block_size=*/64,
        KVCacheTensorRole::KEY,
        /*put_stripe_mask=*/local_mask,
        /*get_stripe_mask=*/local_mask,
        /*owns_unsplit_put=*/true,
        /*host_block_id_offset=*/0});
    index[BlockType::KV].emplace_back(HostCacheStoreEntry{
        /*cache_handle=*/0,
        "target:main:index",
        {make_role_group(KVCacheTensorRole::INDEX, idx_tensor, "index")},
        /*block_size=*/64,
        KVCacheTensorRole::INDEX,
        /*put_stripe_mask=*/local_mask,
        /*get_stripe_mask=*/std::vector<uint8_t>{1, 1},
        /*owns_unsplit_put=*/true,
        /*host_block_id_offset=*/0});
    initialize_store(store, make_store_config("glm53"), std::move(index));
    use_transport(store, std::make_unique<MemoryStoreTransport>(objects));
  };

  KVCacheStore node0_store;
  KVCacheStore node1_store;
  init_node(&node0_store, node0_k, node0_idx, /*local_mask=*/{1, 0});
  init_node(&node1_store, node1_k, node1_idx, /*local_mask=*/{0, 1});

  BlockTransferInfo b0 =
      make_block_info(/*hash_value=*/100, BlockType::KV, /*dst=*/0);
  b0.token_stripe = 0;
  BlockTransferInfo b1 =
      make_block_info(/*hash_value=*/101, BlockType::KV, /*dst=*/1);
  b1.token_stripe = 1;

  // All-skipped batch_put on node0 (stripe 1 only) still reports logical
  // success.
  std::vector<BlockTransferInfo> only_b1 = {b1};
  EXPECT_EQ(node0_store.batch_put(only_b1), 1U);
  EXPECT_EQ(objects->size(), 0U);

  // Each node puts only its owned stripe (2 objects per stripe, 4 total).
  std::vector<BlockTransferInfo> both = {b0, b1};
  EXPECT_EQ(node0_store.batch_put(both), 2U);
  EXPECT_EQ(objects->size(), 2U);
  EXPECT_EQ(node1_store.batch_put(both), 2U);
  EXPECT_EQ(objects->size(), 4U);

  // G2H into slots 2 (stripe 0) and 3 (stripe 1):
  // Node 0 fetches DATA+INDEX for stripe 0, and ONLY INDEX for stripe 1.
  BlockTransferInfo g0 =
      make_block_info(/*hash_value=*/100, BlockType::KV, /*dst=*/2);
  g0.token_stripe = 0;
  BlockTransferInfo g1 =
      make_block_info(/*hash_value=*/101, BlockType::KV, /*dst=*/3);
  g1.token_stripe = 1;
  std::vector<BlockTransferInfo> get_both = {g0, g1};
  Slice<BlockTransferInfo> get_slice(get_both);

  EXPECT_EQ(node0_store.batch_get_with_status(get_slice),
            (std::vector<uint8_t>{1, 1}));
  EXPECT_TRUE(torch::equal(node0_k[2], node0_k[0]));
  EXPECT_TRUE(torch::equal(node0_idx[2], node0_idx[0]));
  EXPECT_EQ(node0_k[3].count_nonzero().item<int64_t>(), 0);
  EXPECT_TRUE(torch::equal(node0_idx[3], node1_idx[1]));

  EXPECT_EQ(node1_store.batch_get_with_status(get_slice),
            (std::vector<uint8_t>{1, 1}));
  EXPECT_EQ(node1_k[2].count_nonzero().item<int64_t>(), 0);
  EXPECT_TRUE(torch::equal(node1_idx[2], node0_idx[0]));
  EXPECT_TRUE(torch::equal(node1_k[3], node1_k[1]));
  EXPECT_TRUE(torch::equal(node1_idx[3], node1_idx[1]));

  // batch_exist on node0 ignores ownership and checks BOTH data and index for
  // stripe 1. Evicting stripe 1's data object must make node0 batch_exist miss!
  const std::vector<StorageProbeKey> both_exist_keys = to_probe_keys(get_both);
  EXPECT_EQ(node0_store.batch_exist(both_exist_keys),
            (std::vector<uint8_t>{1, 1}));
  std::string stripe1_data_key;
  for (const auto& [k, v] : *objects) {
    (void)v;
    if (k.find("target:main:key") != std::string::npos &&
        k.compare(k.size() - XXH3_128BITS_HASH_VALUE_LEN,
                  XXH3_128BITS_HASH_VALUE_LEN,
                  reinterpret_cast<const char*>(b1.hash_key),
                  XXH3_128BITS_HASH_VALUE_LEN) == 0) {
      stripe1_data_key = k;
      break;
    }
  }
  ASSERT_FALSE(stripe1_data_key.empty());
  objects->erase(stripe1_data_key);
  EXPECT_EQ(node0_store.batch_exist(both_exist_keys),
            (std::vector<uint8_t>{1, 0}));
  // Node 0 still sees stripe 1's INDEX, but Node 1 misses stripe 1's DATA ->
  // cross-node intersection marks stripe 1 as a miss.
  EXPECT_EQ(node0_store.batch_get_with_status(get_slice),
            (std::vector<uint8_t>{1, 1}));
  EXPECT_EQ(node1_store.batch_get_with_status(get_slice),
            (std::vector<uint8_t>{1, 0}));
}

TEST(KVCacheStoreTest, DataOnlyAllSkippedBatchGetReturnsOne) {
  const auto options =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  torch::Tensor k_tensor = torch::zeros({2, 1, 2, 4}, options);
  HostCacheStoreGroup group;
  group.layer_ids = {0};
  group.tensors.emplace(KVCacheTensorRole::KEY, k_tensor);
  group.logical_components.emplace(
      KVCacheTensorRole::KEY,
      std::vector<HostCacheLogicalComponent>{
          {"key", static_cast<size_t>(k_tensor[0][0].nbytes())}});

  HostCacheStoreIndex index;
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/0,
                          "target:main:key",
                          {std::move(group)},
                          /*block_size=*/64,
                          KVCacheTensorRole::KEY,
                          /*put_stripe_mask=*/{1, 0},
                          /*get_stripe_mask=*/{1, 0},
                          /*owns_unsplit_put=*/true,
                          /*host_block_id_offset=*/0});
  KVCacheStore store;
  initialize_store(&store, make_store_config("plain-kv"), std::move(index));
  auto objects = std::make_shared<StoreObjects>();
  use_transport(&store, std::make_unique<MemoryStoreTransport>(objects));

  BlockTransferInfo b1 =
      make_block_info(/*hash_value=*/77, BlockType::KV, /*dst=*/1);
  b1.token_stripe = 1;
  std::vector<BlockTransferInfo> req = {b1};
  Slice<BlockTransferInfo> slice(req);
  EXPECT_EQ(store.batch_get_with_status(slice), std::vector<uint8_t>({1}));
}

TEST(KVCacheStoreTest, CanonicalStoreRoleAndUnsplitPutOwnership) {
  EXPECT_EQ(canonical_store_role(KVCacheTensorRole::KEY),
            KVCacheTensorRole::KEY);
  EXPECT_EQ(canonical_store_role(KVCacheTensorRole::KEY_SCALE),
            KVCacheTensorRole::KEY);
  EXPECT_EQ(canonical_store_role(KVCacheTensorRole::VALUE),
            KVCacheTensorRole::VALUE);
  EXPECT_EQ(canonical_store_role(KVCacheTensorRole::VALUE_SCALE),
            KVCacheTensorRole::VALUE);
  EXPECT_EQ(canonical_store_role(KVCacheTensorRole::INDEX),
            KVCacheTensorRole::INDEX);
  EXPECT_EQ(canonical_store_role(KVCacheTensorRole::INDEX_SCALE),
            KVCacheTensorRole::INDEX);
  EXPECT_EQ(canonical_store_role(KVCacheTensorRole::CONV),
            KVCacheTensorRole::CONV);
  EXPECT_EQ(canonical_store_role(KVCacheTensorRole::SSM),
            KVCacheTensorRole::SSM);

  const auto options =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  torch::Tensor k_tensor = torch::ones({2, 1, 2, 4}, options);
  HostCacheStoreGroup group;
  group.layer_ids = {0};
  group.tensors.emplace(KVCacheTensorRole::KEY, k_tensor);
  group.logical_components.emplace(
      KVCacheTensorRole::KEY,
      std::vector<HostCacheLogicalComponent>{
          {"key", static_cast<size_t>(k_tensor[0][0].nbytes())}});

  HostCacheStoreIndex index;
  index[BlockType::KV].emplace_back(
      HostCacheStoreEntry{/*cache_handle=*/0,
                          "target:main:key",
                          {std::move(group)},
                          /*block_size=*/64,
                          KVCacheTensorRole::KEY,
                          /*put_stripe_mask=*/{},
                          /*get_stripe_mask=*/{},
                          /*owns_unsplit_put=*/false,
                          /*host_block_id_offset=*/0});
  KVCacheStore store;
  initialize_store(&store, make_store_config("unsplit-skip"), std::move(index));
  auto objects = std::make_shared<StoreObjects>();
  use_transport(&store, std::make_unique<MemoryStoreTransport>(objects));

  // Unsplit block (token_stripe == -1) skipped on secondary node, still reports
  // logical success without writing duplicate objects.
  BlockTransferInfo b0 =
      make_block_info(/*hash_value=*/88, BlockType::KV, /*dst=*/0);
  b0.token_stripe = -1;
  std::vector<BlockTransferInfo> req = {b0};
  EXPECT_EQ(store.batch_put(req), 1U);
  EXPECT_EQ(objects->size(), 0U);
}

}  // namespace
}  // namespace xllm
