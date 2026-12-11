/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/distributed_runtime/vlm_engine.h"

#include <folly/ScopeGuard.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <utility>

#include "core/distributed_runtime/engine_utils.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/platform/platform.h"
#include "core/runtime/options.h"
#include "framework/block/block_utils.h"
#include "framework/block/hierarchy_block_manager_pool.h"
#include "framework/kv_cache/deepseek_v4_cache_geometry.h"
#include "framework/kv_cache/kv_cache_capacity.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "runtime/worker_client.h"

namespace xllm {
namespace {

class CacheCapacityWorker final : public WorkerClient {
 public:
  CacheCapacityWorker(CacheBlockCounts profile, CacheAllocation allocation)
      : profile_(std::move(profile)), allocation_(std::move(allocation)) {}

  CacheBlockCounts probe_cache_capacity() override { return profile_; }

  CacheAllocation allocate_kv_cache(const CacheBlockCounts& hbm) override {
    requested = hbm;
    return allocation_;
  }

  CacheBlockCounts requested;

 private:
  CacheBlockCounts profile_;
  CacheAllocation allocation_;
};

TEST(EngineUtilsTest, UsesPerTypeMinimumAndChecksActualAllocation) {
  const CacheBlockCounts expected{{BlockType::KV, 8}, {BlockType::LINEAR, 4}};
  const CacheBlockCounts host{{BlockType::KV, 32}};
  auto first = std::make_shared<CacheCapacityWorker>(
      CacheBlockCounts{{BlockType::KV, 8}, {BlockType::LINEAR, 6}},
      CacheAllocation{true, expected, host});
  auto second = std::make_shared<CacheCapacityWorker>(
      CacheBlockCounts{{BlockType::KV, 12}, {BlockType::LINEAR, 4}},
      CacheAllocation{true, expected, host});
  const std::vector<std::shared_ptr<WorkerClient>> workers{first, second};
  ASSERT_EQ(profile_worker_cache(workers), expected);
  std::vector<CacheBlockCounts> host_by_rank;
  ASSERT_TRUE(allocate_worker_cache(workers, expected, &host_by_rank));
  EXPECT_EQ(first->requested, expected);
  EXPECT_EQ(second->requested, expected);
  EXPECT_EQ(host_by_rank, (std::vector<CacheBlockCounts>{host, host}));
  EXPECT_FALSE(allocate_worker_cache(
      workers, {{BlockType::KV, 12}, {BlockType::LINEAR, 4}}, &host_by_rank));
}

TEST(EngineUtilsTest, ForwardsOnlyDesignatedStoreKeyPrefixes) {
  const CacheBlockCounts capacity{{BlockType::KV, 8}};
  CacheAllocation other{true, capacity, capacity};
  other.store_key_prefixes.kv.emplace_back("other-key");
  CacheAllocation designated{true, capacity, {{BlockType::KV, 16}}};
  designated.store_key_prefixes.kv.emplace_back("key");
  designated.store_key_prefixes.linear.emplace_back("state");
  std::vector<std::shared_ptr<WorkerClient>> workers = {
      std::make_shared<CacheCapacityWorker>(capacity, other),
      std::make_shared<CacheCapacityWorker>(capacity, designated)};
  const std::vector<uint32_t> owners{1, 0};
  std::vector<CacheBlockCounts> host;
  StoreProbeKeyGroups prefixes;
  ASSERT_TRUE(
      allocate_worker_cache(workers, capacity, &host, owners, &prefixes));
  EXPECT_EQ(prefixes.kv, designated.store_key_prefixes.kv);
  EXPECT_EQ(prefixes.linear, designated.store_key_prefixes.linear);
  EXPECT_EQ(prefixes.swa, designated.store_key_prefixes.swa);
  EXPECT_EQ(host, (std::vector<CacheBlockCounts>{other.host, designated.host}));

  // No report from the designated owner: do not substitute another rank or
  // keep a stale report. Host/HBM allocation still succeeds.
  designated.store_key_prefixes = {};
  workers[1] = std::make_shared<CacheCapacityWorker>(capacity, designated);
  ASSERT_TRUE(
      allocate_worker_cache(workers, capacity, &host, owners, &prefixes));
  EXPECT_TRUE(store_probe_key_groups_empty(prefixes));
}

TEST(EngineUtilsTest, RejectsDifferentReportedHostCapacitiesOnOneMachine) {
  BlockManagerPool::Options options;
  options.num_blocks(16).kv_block_size(128).enable_prefix_cache(true);
  const std::vector<uint32_t> store_worker_by_dp{0};
  const CacheBlockCounts host{{BlockType::KV, 64}};
  auto pool =
      make_cache_manager(options, nullptr, store_worker_by_dp, {host, host});
  ASSERT_TRUE(pool->supports_host_cache_restore());
  EXPECT_DEATH(
      make_cache_manager(
          options, nullptr, store_worker_by_dp, {host, {{BlockType::KV, 65}}}),
      "Inconsistent Host cache capacity");
}

TEST(EngineUtilsTest, RoutesInterleavedLocalDpsToOneStoreOwnerPerMachine) {
  const std::vector<int32_t> machine_by_rank{0, 0, 1, 1, 0, 0};
  EXPECT_EQ(host_cache_store_workers(/*dp_size=*/3, machine_by_rank),
            (std::vector<uint32_t>{0, 2, 0}));
}

TEST(EngineUtilsTest, KeepsWindowAndLinearSchedulingFromCountTypes) {
  ModelArgs args;
  args.model_type("deepseek_v4").window_size(512);
  runtime::Options runtime_options;
  runtime_options.max_tokens_per_batch(512)
      .speculative_algorithm("suffix")
      .num_speculative_tokens(3);
  BlockManagerPool::Options block_options;
  block_options.enable_prefix_cache(true);
  configure_device_block_manager(
      block_options,
      runtime_options,
      args,
      {{BlockType::KV, 8}, {BlockType::SWA, 4}, {BlockType::LINEAR, 2}});
  EXPECT_EQ(block_options.num_blocks(), 8U);
  ASSERT_TRUE(block_options.has_block_pool(BlockType::KV));
  EXPECT_EQ(block_options.block_pools().at(BlockType::KV), 8U);
  ASSERT_TRUE(block_options.has_block_pool(BlockType::SWA));
  EXPECT_EQ(block_options.block_pools().at(BlockType::SWA), 4U);
  EXPECT_EQ(block_options.swa_blocks_per_seq(), 4U);
  EXPECT_EQ(block_options.kv_block_size(),
            dsv4_kv_block_size(Platform::is_npu()));
  ASSERT_TRUE(block_options.has_block_pool(BlockType::LINEAR));
  EXPECT_EQ(block_options.block_pools().at(BlockType::LINEAR), 2U);
  EXPECT_EQ(block_options.num_speculative_tokens(), 3U);
  EXPECT_FALSE(block_options.has_block_pool(BlockType::EMBEDDING));
}

#if defined(USE_NPU)
class ScopedSwaReplayConfigs final {
 public:
  ScopedSwaReplayConfigs()
      : saved_model_(ModelConfig::get_instance()),
        saved_kernel_(KernelConfig::get_instance()),
        saved_kv_(KVCacheConfig::get_instance()),
        saved_scheduler_(SchedulerConfig::get_instance()) {}

  ~ScopedSwaReplayConfigs() {
    ModelConfig::get_instance() = saved_model_;
    KernelConfig::get_instance() = saved_kernel_;
    KVCacheConfig::get_instance() = saved_kv_;
    SchedulerConfig::get_instance() = saved_scheduler_;
  }

  ModelConfig& model() { return ModelConfig::get_instance(); }
  KernelConfig& kernel() { return KernelConfig::get_instance(); }
  KVCacheConfig& kv() { return KVCacheConfig::get_instance(); }
  SchedulerConfig& scheduler() { return SchedulerConfig::get_instance(); }

 private:
  ModelConfig saved_model_;
  KernelConfig saved_kernel_;
  KVCacheConfig saved_kv_;
  SchedulerConfig saved_scheduler_;
};
#endif

TEST(EngineUtilsTest, SwaPrefixReplayEligibilityAndHostCacheGuard) {
#if !defined(USE_NPU)
  GTEST_SKIP() << "SWA prefix replay requires NPU configuration";
#else
  ScopedSwaReplayConfigs cfg;
  auto check = [&](std::string_view name,
                   auto mutate,
                   bool expected_replay,
                   bool expected_prefix_cache) {
    SCOPED_TRACE(name);
    cfg.model().model_impl("python").enable_swa_bounded_replay(true);
    cfg.kernel().enable_dsa_cp(false);
    cfg.kv().enable_in_batch_prefix_cache(false);
    cfg.scheduler().use_zero_evict(false);
    ModelArgs args;
    args.model_type("deepseek_v41")
        .n_layers(40)
        .window_size(128)
        .max_seq_len(4096)
        .compress_ratios({0, 2, 1});
    runtime::Options runtime_options;
    runtime_options.backend("vlm").task_type("generate").tp_size(1).cp_size(1);
    BlockManagerPool::Options block_options;
    block_options.enable_prefix_cache(true);
    CacheBlockCounts hbm{{BlockType::KV, 8}, {BlockType::SWA, 16}};
    mutate(block_options, runtime_options, args);
    configure_device_block_manager(block_options, runtime_options, args, hbm);
    EXPECT_EQ(block_options.enable_swa_prefix_replay(), expected_replay);
    EXPECT_EQ(block_options.enable_prefix_cache(), expected_prefix_cache);
    return block_options;
  };

  check(
      "eligible_baseline",
      [](auto&, auto&, auto&) {},
      /*expected_replay=*/true,
      /*expected_prefix_cache=*/true);
  check(
      "eligible_non_hardcoded_geometry",
      [](auto&, auto&, auto& a) { a.n_layers(20).window_size(256); },
      /*expected_replay=*/true,
      /*expected_prefix_cache=*/true);
  check(
      "replay_flag_disabled",
      [&](auto&, auto&, auto&) {
        cfg.model().enable_swa_bounded_replay(false);
      },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/true);
  check(
      "native_model_impl",
      [&](auto&, auto&, auto&) { cfg.model().model_impl("native"); },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/true);
  check(
      "non_v41_model_type",
      [](auto&, auto&, auto& a) { a.model_type("deepseek_v4"); },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/true);
  check(
      "dsa_cp_enabled",
      [&](auto&, auto&, auto&) { cfg.kernel().enable_dsa_cp(true); },
      /*expected_replay=*/true,
      /*expected_prefix_cache=*/true);
  check(
      "prefill_cp_enabled",
      [](auto& b, auto& r, auto&) {
        r.cp_size(4);
        b.kv_split_size(1);
      },
      /*expected_replay=*/true,
      /*expected_prefix_cache=*/true);
  // Ineligible topologies with active Python V4.1 consumer compaction disable
  // prefix caching instead of falling back to unsafe SWA sharing.
  check(
      "kv_split_cp_enabled",
      [](auto& b, auto& r, auto&) {
        r.cp_size(4);
        b.kv_split_size(2);
      },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/false);
  check(
      "embed_task",
      [](auto&, auto& r, auto&) { r.task_type("embed"); },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/false);
  BlockManagerPool::Options host_enabled_options = check(
      "host_cache_enabled",
      [](auto& b, auto& r, auto&) {
        r.max_host_memory_utilization(0.1).max_tokens_per_batch(256);
        b.dp_size(1);
      },
      /*expected_replay=*/true,
      /*expected_prefix_cache=*/true);
  check(
      "cache_store_enabled",
      [](auto& b, auto& r, auto&) {
        r.max_host_memory_utilization(0.1)
            .max_tokens_per_batch(256)
            .enable_kvcache_store(true);
        b.dp_size(1);
      },
      /*expected_replay=*/true,
      /*expected_prefix_cache=*/true);
  BlockManagerPool::Options disagg_disabled_options = check(
      "disagg_pd_enabled",
      [](auto& b, auto& r, auto&) {
        r.enable_disagg_pd(true);
        b.dp_size(1);
      },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/false);
  check(
      "decode_role",
      [](auto&, auto& r, auto&) { r.instance_role(InstanceRole::DECODE); },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/false);
  check(
      "embedding_receive_enabled",
      [](auto&, auto& r, auto&) { r.embedding_receive_pool_size(64); },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/false);
  check(
      "speculative_decoding",
      [](auto&, auto& r, auto&) { r.num_speculative_tokens(1); },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/false);
  check(
      "unaligned_compress_ratio",
      [](auto&, auto&, auto& a) { a.compress_ratios({0, 3, 1}); },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/false);
  check(
      "unaligned_swa_window",
      [](auto&, auto&, auto& a) { a.window_size(64); },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/false);

  const std::vector<CacheBlockCounts> non_empty_host{
      CacheBlockCounts{{BlockType::KV, 8}, {BlockType::SWA, 8}}};
  auto host_replay_pool = make_cache_manager(
      host_enabled_options, nullptr, std::vector<uint32_t>{0}, non_empty_host);
  EXPECT_TRUE(host_replay_pool->supports_host_cache_restore());
  auto* hierarchy_pool =
      dynamic_cast<HierarchyBlockManagerPool*>(host_replay_pool.get());
  ASSERT_NE(hierarchy_pool, nullptr);
  EXPECT_TRUE(hierarchy_pool->options().enable_prefix_cache());
  EXPECT_TRUE(hierarchy_pool->options().enable_swa_prefix_replay());

  auto disabled_pool = make_cache_manager(disagg_disabled_options,
                                          nullptr,
                                          std::vector<uint32_t>{0},
                                          non_empty_host);
  EXPECT_FALSE(disabled_pool->supports_host_cache_restore());
  auto* block_pool = dynamic_cast<BlockManagerPool*>(disabled_pool.get());
  ASSERT_NE(block_pool, nullptr);
  EXPECT_FALSE(block_pool->options().enable_prefix_cache());
#endif
}

class RejectPrematurePrefetchWorker final : public WorkerClient {
 public:
  void prefetch_from_storage(
      const std::shared_ptr<const StoragePrefetchRequest>& /*request*/,
      std::shared_ptr<PrefetchResult> /*result*/,
      size_t /*worker_index*/) override {
    LOG(FATAL) << "Prefetch dispatched before bounds validation";
  }
};

TEST(EngineUtilsTest, RejectsPrefetchIndicesBeforeAnyWorkerDispatch) {
  std::vector<std::shared_ptr<WorkerClient>> clients;
  clients.emplace_back(std::make_shared<RejectPrematurePrefetchWorker>());
  auto request = std::make_shared<StoragePrefetchRequest>();
  BlockTransferInfo info(/*src_block_id=*/0, /*dst_block_id=*/1);
  info.transfer_type = TransferType::G2H;
  request->blocks.emplace_back(info);
  // Index 0 is valid: the sentinel must not be contacted before index 1 fails.
  EXPECT_DEATH(dispatch_storage_prefetch(
                   clients,
                   std::vector<uint32_t>{0, 1},
                   request,
                   /*batch_size=*/1,
                   /*configured_timeout_ms=*/0,
                   [] { return false; },
                   [](PrefetchSummary /*unused*/) {}),
               "Prefetch worker index exceeds client count");
}

TEST(VLMEngineTest, DpGroupWorkerIndicesPartitionWorkersExactlyOnce) {
  constexpr uint32_t kCpSize = 2;
  constexpr uint32_t kTpSize = 2;
  constexpr uint32_t kLocalSize = kCpSize * kTpSize;
  const auto dp0 = dp_group_worker_indices(0, 2, kLocalSize, 8);
  const auto dp1 = dp_group_worker_indices(1, 2, kLocalSize, 8);
  EXPECT_EQ(dp0, (std::vector<uint32_t>{0, 1, 2, 3}));
  EXPECT_EQ(dp1, (std::vector<uint32_t>{4, 5, 6, 7}));
  auto combined = dp0;
  combined.insert(combined.end(), dp1.begin(), dp1.end());
  std::sort(combined.begin(), combined.end());
  EXPECT_EQ(combined, (std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7}));
  EXPECT_DEATH(dp_group_worker_indices(
                   /*dp_rank=*/2,
                   /*dp_size=*/2,
                   /*local_worker_count=*/4,
                   /*worker_count=*/8),
               "dp_rank < dp_size");
  EXPECT_DEATH(dp_group_worker_indices(
                   /*dp_rank=*/0,
                   /*dp_size=*/2,
                   /*local_worker_count=*/4,
                   /*worker_count=*/7),
               "DP-local worker width does not partition the worker group");
}

TEST(EngineUtilsTest, RejectsHostCacheDpAcrossMachines) {
  const std::vector<int32_t> machine_by_rank{0, 0, 0, 1, 1, 1};
  EXPECT_DEATH(host_cache_store_workers(/*dp_size=*/3, machine_by_rank),
               "Shared Host cache requires each DP on one machine");
}

}  // namespace
}  // namespace xllm
