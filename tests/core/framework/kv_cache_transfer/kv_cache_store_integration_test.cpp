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

#if defined(USE_NPU)
#include <acl/acl.h>
#endif
#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#pragma push_macro("BLOCK_SIZE")
#include <Mooncake/mooncake-store/include/embedded_master.h>
#pragma pop_macro("BLOCK_SIZE")

#include "core/common/metrics.h"
#include "core/framework/embedding_transfer/encoder_host_cache.h"
#include "framework/kv_cache_transfer/kv_cache_store.h"
#include "framework/kv_cache_transfer/mooncake_store_backend.h"
#include "tests/core/framework/kv_cache_transfer/kv_cache_store_test_utils.h"

namespace xllm {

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

class KVCacheStoreIntegrationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* master = std::getenv("XLLM_TEST_STORE_MASTER");
    config_ = make_store_config("split-store-test");
    config_.model_id +=
        ":" + std::to_string(getpid()) + ":" +
        ::testing::UnitTest::GetInstance()->current_test_info()->name();
    config_.metadata_server = "P2PHANDSHAKE";
    if (const char* protocol = std::getenv("XLLM_TEST_STORE_PROTOCOL")) {
      config_.protocol = protocol;
#if defined(USE_NPU)
      if (config_.protocol == "ascend") {
        ASSERT_EQ(aclrtSetDevice(0), ACL_SUCCESS);
      }
#endif
    }
    if (master != nullptr) {
      config_.master_server_address = master;
    } else {
      ASSERT_TRUE(
          local_master_.Start(mooncake::InProcMasterConfigBuilder().build()));
      config_.master_server_address = local_master_.master_address();
      auto storage_config = backend_config();
      storage_config.global_segment_size = 32 * 1024 * 1024;
      ASSERT_TRUE(storage_node_.init(storage_config, {}));
#if defined(USE_NPU)
      // Ascend Direct cannot connect to the same device as its peer.
      if (config_.protocol == "ascend") {
        ASSERT_EQ(aclrtSetDevice(1), ACL_SUCCESS);
      }
#endif
    }
  }

  bool init_store(KVCacheStore& store,
                  KVCache& cache,
                  const KVCacheStoreInitConfig& config) {
    HostCacheStoreIndex index;
    index[BlockType::KV].emplace_back(
        HostCacheStoreEntry{/*cache_handle=*/0,
                            "main",
                            {canonical_store_group(cache, BlockType::KV)},
                            /*block_size=*/128});
    return store.init(config, std::move(index));
  }

  MooncakeStoreBackendConfig backend_config() const {
    MooncakeStoreBackendConfig config;
    config.localhost_name = config_.localhost_name;
    config.protocol = config_.protocol;
    config.metadata_server = config_.metadata_server;
    config.master_server_address = config_.master_server_address;
    return config;
  }

  mooncake::EmbeddedMaster local_master_;
  MooncakeStoreBackend storage_node_;
  KVCacheStoreInitConfig config_;
};

TEST_F(KVCacheStoreIntegrationTest, EncoderStoreHitFillsHostOnlyOnce) {
  const auto reads =
      MULTI_COUNTER_encoder_cache_io_bytes_total.get_stats({"store_get"});
  const uint64_t before = reads->get_value();
  const XXH3Key key{};
  const auto embedding = torch::ones({32, 128});
  EncoderHostCache writer(config_.model_id + "-writer",
                          config_.model_id,
                          /*local_rank=*/0,
                          /*local_world_size=*/1,
                          /*bytes=*/256 * 1024);
  ASSERT_TRUE(writer.init_store(backend_config()));
  writer.report_capacity(0, /*owner=*/true, config_.protocol);
  EXPECT_EQ(MULTI_GAUGE_encoder_store_io_enabled.get_stats({"0"})->get_value(),
            1);
  EncoderHostCache::LookupInfo info;
  EXPECT_FALSE(writer.lookup(key, /*modality=*/1, &info).defined());
  EXPECT_STREQ(info.store, "miss");
  writer.insert(key, /*modality=*/1, embedding);
  writer.flush();

  EncoderHostCache reader(config_.model_id + "-reader",
                          config_.model_id,
                          /*local_rank=*/0,
                          /*local_world_size=*/1,
                          /*bytes=*/256 * 1024);
  ASSERT_TRUE(reader.init_store(backend_config()));
  EXPECT_TRUE(
      torch::equal(reader.lookup(key, /*modality=*/1, &info), embedding));
  EXPECT_STREQ(info.host, "miss");
  EXPECT_STREQ(info.store, "hit");
  const uint64_t after = reads->get_value();
  EXPECT_GE(after, before + embedding.nbytes());
  EXPECT_TRUE(
      torch::equal(reader.lookup(key, /*modality=*/1, &info), embedding));
  EXPECT_STREQ(info.host, "hit");
  EXPECT_STREQ(info.store, "skipped");
  EXPECT_EQ(reads->get_value(), after);
}

TEST_F(KVCacheStoreIntegrationTest, EncoderBatchDrainsAndPreservesLiveViews) {
  // Keep the burst resident until the asynchronous writer drains the queue.
  constexpr size_t kCacheBytes = 3 * 1024 * 1024;
  const XXH3Key key{};
  const auto a = torch::ones({32, 128});
  const auto b = torch::full({8, 64}, 2.0);
  const torch::Device device(
      config_.protocol == "ascend" ? torch::kPrivateUse1 : torch::kCPU, 0);
  using Item = EncoderHostCache::Item;
  MooncakeStoreBackend backend;
  ASSERT_TRUE(backend.init(backend_config(), {}));
  {
    EncoderHostCache::WriteBackLimits limits;
    limits.d2h_queue_max_items = 64;
    limits.store_queue_max_items = 64;
    EncoderHostCache writer(config_.model_id + "-writer",
                            config_.model_id,
                            0,
                            1,
                            kCacheBytes,
                            limits);
    writer.attach_store(&backend);
    const std::vector<Item> batch{{key, 1, nullptr, a}, {key, 2, nullptr, b}};
    writer.insert_batch(batch, &device);
    // Cross the 32-object boundary and queue more single-item submissions.
    std::vector<Item> burst;
    burst.reserve(35);
    for (uint8_t i = 1; i <= 35; ++i) {
      XXH3Key hash{};
      hash.data[0] = i;
      burst.emplace_back(Item{hash, 1, nullptr, torch::full_like(b, i)});
    }
    const std::span<const Item> items(burst);
    writer.insert_batch(items.first(33), &device);
    writer.insert_batch(items.subspan(33, 1), &device);
    writer.insert_batch(items.last(1), &device);
    // Destruction must join the writer even with a shared Store.
  }
  EncoderHostCache reader(
      config_.model_id + "-reader", config_.model_id, 0, 1, kCacheBytes);
  reader.attach_store(&backend);
  for (uint8_t i = 1; i <= 35; ++i) {
    XXH3Key hash{};
    hash.data[0] = i;
    const auto restored = reader.lookup(hash, 1);
    ASSERT_TRUE(restored.defined()) << static_cast<int32_t>(i);
    EXPECT_TRUE(torch::equal(restored, torch::full_like(b, i)));
  }
  const auto reads =
      MULTI_COUNTER_encoder_cache_io_bytes_total.get_stats({"store_get"});
  const auto before = reads->get_value();
  std::vector<Item> batch{
      {key, 2, nullptr, {}}, {key, 3, nullptr, {}}, {key, 1, nullptr, {}}};
  auto views = reader.lookup_unique(batch, /*read_store=*/true);
  ASSERT_EQ(views.size(), 3U);
  EXPECT_FALSE(views[0].ranges.empty());
  EXPECT_TRUE(views[1].ranges.empty());
  EXPECT_FALSE(views[2].ranges.empty());
  EXPECT_TRUE(torch::equal(views[0].materialize(), b));
  EXPECT_TRUE(torch::equal(views[2].materialize(), a));
  EXPECT_EQ(reads->get_value() - before,
            a.nbytes() + b.nbytes() + 2 * 3 * sizeof(int64_t));
  reader.insert(key, 3, torch::zeros_like(b));
  reader.flush();
  EXPECT_TRUE(torch::equal(views[0].materialize(), b));
  EXPECT_TRUE(torch::equal(views[2].materialize(), a));
  views.clear();
  auto cached = reader.lookup_unique(batch, /*read_store=*/true);
  EXPECT_TRUE(torch::equal(cached[1].materialize(), torch::zeros_like(b)));
  EXPECT_EQ(reads->get_value() - before,
            a.nbytes() + b.nbytes() + 2 * 3 * sizeof(int64_t));
}

TEST_F(KVCacheStoreIntegrationTest, EncoderWritesRegisteredHostPages) {
  MooncakeStoreBackend backend;
  ASSERT_TRUE(backend.init(backend_config(), {}));
  constexpr size_t kCacheBytes = 2 * 1024 * 1024;
  EncoderHostCache writer(
      config_.model_id + "-writer", config_.model_id, 0, 1, kCacheBytes);
  EncoderHostCache reader(
      config_.model_id + "-reader", config_.model_id, 0, 1, kCacheBytes);
  writer.attach_store(&backend);
  reader.attach_store(&backend);
  ASSERT_TRUE(writer.store_io_enabled());
  ASSERT_TRUE(reader.store_io_enabled());
  constexpr int32_t kWorkers = 4;
  std::vector<std::thread> threads;
  threads.reserve(kWorkers);
  for (int32_t w = 0; w < kWorkers; ++w) {
    threads.emplace_back([&, w] {
#if defined(USE_NPU)
      if (config_.protocol == "ascend") {
        ASSERT_TRUE(backend.blob_device().has_value());
        ASSERT_EQ(aclrtSetDevice(backend.blob_device()->index()), ACL_SUCCESS);
      }
#endif
      for (int32_t i = 0; i < 4; ++i) {
        XXH3Key key{};
        key.data[0] = static_cast<uint8_t>(w * 4 + i + 1);
        const auto payload =
            torch::full({32, 64}, static_cast<float>(key.data[0]));
        std::chrono::steady_clock::time_point copied;
        writer.insert(key, 1, payload, &copied);
        EncoderHostCache::LookupInfo info;
        const auto loaded = reader.lookup(key, 1, &info);
        EXPECT_STREQ(info.store, "hit");
        ASSERT_TRUE(loaded.defined());
        EXPECT_TRUE(torch::equal(loaded, payload));
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }

  const auto value =
      torch::arange(128 * 256, torch::kFloat32).reshape({128, 256});
  XXH3Key key{};
  std::chrono::steady_clock::time_point copied;
  // Touch pages 1 and 3 to force the eviction order 0, 2, 1, 3.
  const auto fragment = [&](EncoderHostCache& cache) {
    for (uint32_t i = 3; i < 7; ++i) {
      cache.insert(key, i, torch::ones({2, 2}), &copied);
    }
    ASSERT_TRUE(cache.lookup(key, 4).defined());
    ASSERT_TRUE(cache.lookup(key, 6).defined());
    cache.attach_store(&backend);
  };
  // Inline writes must drain before the next item evicts them.
  EncoderHostCache small(
      config_.model_id + "-small", config_.model_id, 0, 1, 5 * 64 * 1024);
  fragment(small);
  const std::vector<EncoderHostCache::Item> items{
      {key, 1, nullptr, value, nullptr, &copied},
      {key, 2, nullptr, -value, nullptr, &copied}};
  small.insert_batch(items, nullptr);
  auto first = reader.lookup(key, 1);
  ASSERT_TRUE(first.defined());
  EXPECT_TRUE(torch::equal(first, value));
  EncoderHostCache::LookupInfo info;
  auto second = reader.lookup(key, 2, &info);
  EXPECT_STREQ(info.store, "hit");
  ASSERT_TRUE(second.defined());
  EXPECT_TRUE(torch::equal(second, -value));
  EXPECT_TRUE(torch::equal(first, value));

  // Reclaim three disjoint pages. Pin the restored ranges until the
  // consumer finishes and check the next read can reclaim them afterwards.
  EncoderHostCache fragmented(
      config_.model_id + "-fragmented", config_.model_id, 0, 1, 5 * 64 * 1024);
  fragment(fragmented);
  EncoderHostCache::Item request{key, 1, nullptr, {}, &info};
  auto views = fragmented.lookup_unique({&request, 1}, true);
  EXPECT_STREQ(info.store, "hit");
  ASSERT_EQ(views.front().ranges.size(), 3U);
  EXPECT_FALSE(fragmented.lookup(key, 2, &info).defined());
  EXPECT_STREQ(info.store, "no_space");
  EXPECT_TRUE(fragmented.lookup(key, 6, &info).defined());
  EXPECT_STREQ(info.host, "hit");
  EXPECT_TRUE(torch::equal(views.front().materialize(), value));
  views.clear();

  // A complete transfer with an invalid header must neither publish nor
  // leak its three reserved pages. The next valid read needs all three.
  auto invalid = torch::zeros({3 * 64 * 1024}, torch::kUInt8);
  auto registration = backend.register_blob_payload(invalid);
  ASSERT_TRUE(registration);
  const std::string bad_key =
      "xllm:encoder:" + config_.model_id + ":v1:7:" + key.to_hex();
  ASSERT_EQ(backend.batch_put({bad_key},
                              {{{invalid.data_ptr()}, {invalid.nbytes()}}}),
            std::vector<uint8_t>{1});
  EXPECT_FALSE(fragmented.lookup(key, 7, &info).defined());
  EXPECT_STREQ(info.store, "invalid");
  EXPECT_TRUE(torch::equal(fragmented.lookup(key, 2, &info), -value));
  EXPECT_STREQ(info.store, "hit");
  EXPECT_TRUE(torch::equal(fragmented.lookup(key, 2, &info), -value));
  EXPECT_STREQ(info.host, "hit");
}

TEST_F(KVCacheStoreIntegrationTest, RestoresBatchBlocksWithIndependentMisses) {
  KVCache cache = make_attention_cache(/*host_blocks=*/5, /*width=*/8);
  cache.get_k_cache()[0].fill_(7);
  cache.get_v_cache()[0].fill_(70);
  cache.get_k_cache()[1].fill_(9);
  cache.get_v_cache()[1].fill_(90);
  KVCacheStore store;
  ASSERT_TRUE(init_store(store, cache, config_));
  const std::vector<BlockTransferInfo> sources = {
      make_block_info(/*hash_value=*/94),
      make_block_info(
          /*hash_value=*/95, BlockType::KV, /*destination_block_id=*/1)};
  ASSERT_EQ(store.batch_put(sources), 2U);

  std::vector<BlockTransferInfo> destinations = {
      make_block_info(
          /*hash_value=*/97, BlockType::KV, /*destination_block_id=*/99),
      make_block_info(
          /*hash_value=*/94, BlockType::KV, /*destination_block_id=*/2),
      make_block_info(
          /*hash_value=*/96, BlockType::KV, /*destination_block_id=*/3),
      make_block_info(
          /*hash_value=*/95, BlockType::KV, /*destination_block_id=*/4)};
  Slice<BlockTransferInfo> destination_slice(destinations);
  std::vector<StorageProbeKey> probes;
  for (const auto& info : destinations) {
    probes.push_back(
        {info.block_type, XXH3Key(info.hash_key), /*pinned=*/false});
  }
  EXPECT_EQ(store.batch_exist(probes), std::vector<uint8_t>({0, 1, 0, 1}));
  EXPECT_EQ(store.batch_get_with_status(destination_slice),
            std::vector<uint8_t>({0, 1, 0, 1}));
  EXPECT_TRUE(torch::equal(cache.get_k_cache()[2], cache.get_k_cache()[0]));
  EXPECT_TRUE(torch::equal(cache.get_v_cache()[2], cache.get_v_cache()[0]));
  EXPECT_TRUE(torch::equal(cache.get_k_cache()[4], cache.get_k_cache()[1]));
  EXPECT_TRUE(torch::equal(cache.get_v_cache()[4], cache.get_v_cache()[1]));
  EXPECT_EQ(cache.get_k_cache()[3].count_nonzero().item<int64_t>(), 0);
  EXPECT_EQ(cache.get_v_cache()[3].count_nonzero().item<int64_t>(), 0);
}

TEST_F(KVCacheStoreIntegrationTest, ReusesCanonicalBlocksWithMatchingSchema) {
  constexpr int64_t kBlockSize = 4;
  const auto make_index = [](const torch::Tensor& keys, int64_t block_size) {
    HostCacheStoreGroup group{
        /*layer_ids=*/{0},
        {{KVCacheTensorRole::KEY, keys}},
        {{KVCacheTensorRole::KEY, {{"key", keys[0].nbytes()}}}}};
    HostCacheStoreIndex index;
    index[BlockType::KV].emplace_back(
        HostCacheStoreEntry{0, "main", {std::move(group)}, block_size});
    return index;
  };
  const std::vector<BlockTransferInfo> blocks = {make_block_info(98)};
  const torch::Tensor source = torch::arange(8).reshape({1, 1, 8});
  {
    KVCacheStore writer;
    ASSERT_TRUE(writer.init(config_, make_index(source, kBlockSize)));
    ASSERT_EQ(writer.batch_put(blocks), 1U);
  }
  torch::Tensor restored = torch::full_like(source, -1);
  {
    KVCacheStore reader;
    ASSERT_TRUE(reader.init(config_, make_index(restored, kBlockSize)));
    Slice<BlockTransferInfo> read_slice(blocks);
    ASSERT_EQ(reader.batch_get_with_status(read_slice),
              std::vector<uint8_t>({1}));
    EXPECT_TRUE(torch::equal(source, restored));
  }
  restored.fill_(-1);
  KVCacheStore incompatible;
  ASSERT_TRUE(incompatible.init(config_, make_index(restored, 2 * kBlockSize)));
  Slice<BlockTransferInfo> incompatible_slice(blocks);
  EXPECT_EQ(incompatible.batch_get_with_status(incompatible_slice),
            std::vector<uint8_t>({0}));
  EXPECT_TRUE(restored.eq(-1).all().item<bool>());
}

TEST_F(KVCacheStoreIntegrationTest, CanonicalReplicaReadsPublishedBlock) {
  KVCache cache = make_attention_cache(/*host_blocks=*/2, /*width=*/8);
  cache.get_k_cache().fill_(23);
  cache.get_v_cache().fill_(47);
  const std::vector<BlockTransferInfo> infos = {make_block_info(92)};
  {
    KVCacheStore writer;
    ASSERT_TRUE(init_store(writer, cache, config_));
    ASSERT_EQ(writer.batch_put(infos), 1U);
    EXPECT_EQ(writer.batch_put(infos), 1U);
  }
  cache.get_k_cache().zero_();
  cache.get_v_cache().zero_();
  KVCacheStore replica;
  ASSERT_TRUE(init_store(replica, cache, config_));
  Slice<BlockTransferInfo> replica_slice(infos);
  ASSERT_EQ(replica.batch_get_with_status(replica_slice),
            std::vector<uint8_t>({1}));
  EXPECT_TRUE(torch::equal(cache.get_k_cache()[0],
                           torch::full_like(cache.get_k_cache()[0], 23)));
  EXPECT_TRUE(torch::equal(cache.get_v_cache()[0],
                           torch::full_like(cache.get_v_cache()[0], 47)));
  EXPECT_EQ(replica.batch_put(infos), 1U);
}

TEST_F(KVCacheStoreIntegrationTest, RestoresIndexScaleWithoutAliasing) {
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
  KVCacheStoreInitConfig config = make_store_config("deepseek-v41");
  config.model_id +=
      ":" + std::to_string(getpid()) + ":" +
      ::testing::UnitTest::GetInstance()->current_test_info()->name();
  config.master_server_address = config_.master_server_address;
  config.protocol = config_.protocol;
  config.metadata_server = config_.metadata_server;
  ASSERT_TRUE(store.init(config, std::move(index)));

  const std::vector<KVCache*> caches = {&c1, &c2};
  for (size_t index = 0; index < caches.size(); ++index) {
    const auto roles = caches[index]->get_block_type_tensors(BlockType::KV);
    ASSERT_EQ(roles.size(), 3u);
    for (const auto& [role, tensor] : roles) {
      tensor[0].fill_(static_cast<int32_t>(index + 1) * 10 +
                      static_cast<int32_t>(role));
    }
  }
  ASSERT_EQ(store.batch_put({make_block_info(44, BlockType::KV)}), 1U);
  for (KVCache* cache : caches) {
    const BlockType type = BlockType::KV;
    const auto roles = cache->get_block_type_tensors(type);
    const std::vector<BlockTransferInfo> infos = {
        make_block_info(44, type, /*destination_block_id=*/2)};
    Slice<BlockTransferInfo> slice(infos);
    ASSERT_EQ(store.batch_get_with_status(slice), (std::vector<uint8_t>{1}));
    for (const auto& [role, tensor] : roles) {
      EXPECT_TRUE(torch::equal(tensor[0], tensor[2]))
          << static_cast<int32_t>(role);
    }
  }
}

TEST_F(KVCacheStoreIntegrationTest, ReadsValidBuffersDespiteInvalidNeighbors) {
  KVCache cache = make_attention_cache(/*host_blocks=*/3, /*width=*/8);
  cache.get_k_cache()[0].fill_(7);
  cache.get_v_cache()[0].fill_(70);
  MooncakeStoreBackend backend;
  const MooncakeStoreBackendConfig config = backend_config();
  const StoreRegisteredRange key_range{cache.get_k_cache().data_ptr(),
                                       cache.get_k_cache().nbytes()};
  const StoreRegisteredRange value_range{cache.get_v_cache().data_ptr(),
                                         cache.get_v_cache().nbytes()};
  ASSERT_TRUE(backend.init(config, {key_range, key_range, value_range}));
  const std::string key = config_.model_id + ":buffers";
  MultiBuffer source{
      {cache.get_k_cache()[0].data_ptr(), cache.get_v_cache()[0].data_ptr()},
      {cache.get_k_cache()[0].nbytes(), cache.get_v_cache()[0].nbytes()}};
  ASSERT_EQ(backend.batch_put({key}, {source}), std::vector<uint8_t>({1}));
  MultiBuffer buffer{
      {cache.get_k_cache()[2].data_ptr(), cache.get_v_cache()[2].data_ptr()},
      source.sizes};
  MultiBuffer mismatched = buffer;
  mismatched.sizes.clear();
  MultiBuffer oversized = buffer;
  oversized.sizes.front() =
      static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 1;
  EXPECT_EQ(backend.batch_get({key, key, key}, {mismatched, buffer, oversized}),
            std::vector<uint8_t>({0, 1, 0}));
  EXPECT_TRUE(torch::equal(cache.get_k_cache()[0], cache.get_k_cache()[2]));
  EXPECT_TRUE(torch::equal(cache.get_v_cache()[0], cache.get_v_cache()[2]));
  EXPECT_EQ(backend.batch_get({key}, {mismatched}), std::vector<uint8_t>({0}));
  MultiBuffer short_buffer = buffer;
  short_buffer.sizes.back() -= sizeof(float);
  EXPECT_EQ(backend.batch_get({key}, {short_buffer}),
            std::vector<uint8_t>({0}));
  EXPECT_TRUE(backend.batch_get({}, {}).empty());
}

TEST_F(KVCacheStoreIntegrationTest, RejectsMismatchedRealClientGetByteCounts) {
  const torch::Tensor source = torch::arange(32, torch::kFloat32);
  torch::Tensor destination = torch::zeros_like(source);
  torch::Tensor missing_destination = torch::zeros_like(source);
  torch::Tensor larger_destination = torch::full({33}, -1.0, torch::kFloat32);
  MooncakeStoreBackend backend;
  ASSERT_TRUE(backend.init(
      backend_config(),
      {{source.data_ptr(), source.nbytes()},
       {destination.data_ptr(), destination.nbytes()},
       {missing_destination.data_ptr(), missing_destination.nbytes()},
       {larger_destination.data_ptr(), larger_destination.nbytes()}}));
  const std::string key = config_.model_id + ":read-bytes";
  const MultiBuffer source_buffer{{source.data_ptr()}, {source.nbytes()}};
  ASSERT_EQ(backend.batch_put({key}, {source_buffer}),
            std::vector<uint8_t>({1}));
  const MultiBuffer destination_buffer{{destination.data_ptr()},
                                       {destination.nbytes()}};
  const MultiBuffer missing_buffer{{missing_destination.data_ptr()},
                                   {missing_destination.nbytes()}};
  StoreGetStats stats;
  EXPECT_EQ(backend.batch_get({key, key + ":missing"},
                              {destination_buffer, missing_buffer},
                              &stats),
            std::vector<uint8_t>({1, 0}));
  EXPECT_EQ(stats.memory_objects, 1U);
  EXPECT_EQ(stats.memory_bytes, source.nbytes());
  EXPECT_EQ(stats.disk_objects, 0U);
  EXPECT_TRUE(torch::equal(destination, source));

  // The memory replica requires the destination slices to match its size.
  // Mooncake rejects the transfer before writing to an oversized destination.
  const MultiBuffer larger_buffer{{larger_destination.data_ptr()},
                                  {larger_destination.nbytes()}};
  EXPECT_EQ(backend.batch_get({key}, {larger_buffer}, &stats),
            std::vector<uint8_t>({0}));
  EXPECT_EQ(stats.read_bytes, source.nbytes());
  EXPECT_TRUE(torch::equal(larger_destination,
                           torch::full_like(larger_destination, -1.0F)));
}

}  // namespace
}  // namespace xllm
