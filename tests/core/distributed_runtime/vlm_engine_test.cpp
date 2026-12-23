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
#include <stdexcept>
#include <utility>

#include "core/distributed_runtime/collective_service.h"
#include "core/distributed_runtime/engine_utils.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/platform/platform.h"
#include "core/runtime/forward_params.h"
#include "core/runtime/options.h"
#include "core/runtime/params_utils.h"
#include "framework/block/block_utils.h"
#include "framework/block/hierarchy_block_manager_pool.h"
#include "framework/kv_cache/deepseek_v4_cache_geometry.h"
#include "framework/kv_cache/kv_cache_capacity.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "framework/request/stopping_checker.h"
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
  const HostCacheTopology topology = build_host_cache_topology(
      /*dp_size=*/1,
      std::vector<int32_t>{0, 0},
      /*token_stripe_by_local_rank=*/{},
      /*kv_split_size=*/1,
      /*probe_worker_rank=*/0);
  const CacheBlockCounts host{{BlockType::KV, 64}};
  auto pool = make_cache_manager(options, topology, {host, host});
  ASSERT_TRUE(pool->supports_host_cache_restore());
  EXPECT_DEATH(
      make_cache_manager(options, topology, {host, {{BlockType::KV, 65}}}),
      "Inconsistent Host cache capacity");
}

TEST(EngineUtilsTest, RoutesInterleavedLocalDpsToOneStoreOwnerPerMachine) {
  const std::vector<int32_t> machine_by_rank{0, 0, 1, 1, 0, 0};
  const HostCacheTopology topology = build_host_cache_topology(
      /*dp_size=*/3,
      machine_by_rank,
      /*token_stripe_by_local_rank=*/{},
      /*kv_split_size=*/1,
      /*probe_worker_rank=*/0);
  ASSERT_EQ(topology.dp_topologies.size(), 3U);
  EXPECT_EQ(topology.dp_topologies[0].store_workers,
            (std::vector<uint32_t>{0}));
  EXPECT_EQ(topology.dp_topologies[1].store_workers,
            (std::vector<uint32_t>{2}));
  EXPECT_EQ(topology.dp_topologies[2].store_workers,
            (std::vector<uint32_t>{0}));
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

#if defined(USE_NPU) || defined(USE_MLU)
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
#if !defined(USE_NPU) && !defined(USE_MLU)
  GTEST_SKIP() << "SWA prefix replay requires NPU or MLU configuration";
#else
  ScopedSwaReplayConfigs cfg;
  auto check = [&](std::string_view name,
                   auto mutate,
                   bool expected_replay,
                   bool expected_prefix_cache) {
    SCOPED_TRACE(name);
    cfg.model()
        .model_impl(Platform::is_mlu() ? "native" : "python")
        .enable_swa_bounded_replay(true);
#if defined(USE_NPU)
    cfg.kernel().enable_dsa_cp(false);
#endif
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
      "unsupported_model_impl",
      [&](auto&, auto&, auto&) {
        cfg.model().model_impl(Platform::is_mlu() ? "python" : "native");
      },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/true);
  check(
      "non_v41_model_type",
      [](auto&, auto&, auto& a) { a.model_type("deepseek_v4"); },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/true);
#if defined(USE_NPU)
  check(
      "dsa_cp_enabled",
      [&](auto&, auto&, auto&) { cfg.kernel().enable_dsa_cp(true); },
      /*expected_replay=*/true,
      /*expected_prefix_cache=*/true);
#endif
  check(
      "prefill_cp_enabled",
      [](auto& b, auto& r, auto&) {
        r.cp_size(4);
        b.kv_split_size(1);
      },
      /*expected_replay=*/true,
      /*expected_prefix_cache=*/true);
  // Ineligible topologies with active V4.1 consumer compaction disable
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
      "pd_prefill_host_cache_enabled",
      [](auto& b, auto& r, auto&) {
        r.enable_disagg_pd(true)
            .instance_role(InstanceRole::PREFILL)
            .max_host_memory_utilization(0.1)
            .max_tokens_per_batch(256);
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
      "disagg_pd_without_prefill_role",
      [](auto& b, auto& r, auto&) {
        r.enable_disagg_pd(true);
        b.dp_size(1);
      },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/false);
  BlockManagerPool::Options decode_options = check(
      "pd_decode_role",
      [](auto& b, auto& r, auto&) {
        r.enable_disagg_pd(true)
            .instance_role(InstanceRole::DECODE)
            .max_host_memory_utilization(0.1)
            .max_tokens_per_batch(256);
        b.dp_size(1);
      },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/true);
  EXPECT_TRUE(decode_options.instance_is_decode());
  check(
      "decode_role_without_disagg_pd",
      [](auto&, auto& r, auto&) { r.instance_role(InstanceRole::DECODE); },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/false);
  check(
      "pd_prefill_pull_transfer_mode",
      [](auto&, auto& r, auto&) {
        r.enable_disagg_pd(true)
            .instance_role(InstanceRole::PREFILL)
            .kv_cache_transfer_mode("PULL");
      },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/false);
  check(
      "pd_decode_pull_transfer_mode",
      [](auto&, auto& r, auto&) {
        r.enable_disagg_pd(true)
            .instance_role(InstanceRole::DECODE)
            .kv_cache_transfer_mode("PULL");
      },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/false);
  check(
      "embedding_receive_enabled",
      [](auto&, auto& r, auto&) { r.embedding_receive_pool_size(64); },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/false);
  check(
      "dspark_speculative_decoding",
      [](auto&, auto& r, auto&) {
        r.num_speculative_tokens(5)
            .speculative_algorithm("DSpark")
            .draft_model_path("/tmp/dspark-draft");
      },
      /*expected_replay=*/true,
      /*expected_prefix_cache=*/true);
  check(
      "dspark_without_draft_model",
      [](auto&, auto& r, auto&) {
        r.num_speculative_tokens(5).speculative_algorithm("DSpark");
      },
      /*expected_replay=*/false,
      /*expected_prefix_cache=*/false);
  check(
      "non_dspark_speculative_decoding",
      [](auto&, auto& r, auto&) {
        r.num_speculative_tokens(1).speculative_algorithm("MTP");
      },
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
  const HostCacheTopology single_topo = build_host_cache_topology(
      /*dp_size=*/1,
      std::vector<int32_t>{0},
      /*token_stripe_by_local_rank=*/{},
      /*kv_split_size=*/1,
      /*probe_worker_rank=*/0);
  auto host_replay_pool =
      make_cache_manager(host_enabled_options, single_topo, non_empty_host);
  EXPECT_TRUE(host_replay_pool->supports_host_cache_restore());
  auto* hierarchy_pool =
      dynamic_cast<HierarchyBlockManagerPool*>(host_replay_pool.get());
  ASSERT_NE(hierarchy_pool, nullptr);
  EXPECT_TRUE(hierarchy_pool->options().enable_prefix_cache());
  EXPECT_TRUE(hierarchy_pool->options().enable_swa_prefix_replay());

  const std::vector<CacheBlockCounts> kv_only_host{
      CacheBlockCounts{{BlockType::KV, 8}}};
  auto decode_host_pool =
      make_cache_manager(decode_options, single_topo, kv_only_host);
  EXPECT_TRUE(decode_host_pool->supports_host_cache_restore());
  auto* decode_hierarchy_pool =
      dynamic_cast<HierarchyBlockManagerPool*>(decode_host_pool.get());
  ASSERT_NE(decode_hierarchy_pool, nullptr);
  EXPECT_TRUE(decode_hierarchy_pool->options().enable_prefix_cache());
  EXPECT_FALSE(decode_hierarchy_pool->options().enable_swa_prefix_replay());

  auto disabled_pool =
      make_cache_manager(disagg_disabled_options, single_topo, non_empty_host);
  EXPECT_FALSE(disabled_pool->supports_host_cache_restore());
  auto* block_pool = dynamic_cast<BlockManagerPool*>(disabled_pool.get());
  ASSERT_NE(block_pool, nullptr);
  EXPECT_FALSE(block_pool->options().enable_prefix_cache());
#endif
}

TEST(EngineUtilsTest, KeepsIndependentWindowAndTargetKvGeometry) {
  ModelArgs args;
  args.model_type("glm5_next");
  runtime::Options runtime_options;
  runtime_options.dp_size(1).num_speculative_tokens(7);
  BlockManagerPool::Options block_options;
  block_options.kv_block_size(128)
      .sliding_window_size(2048)
      .enable_prefix_cache(false);
  configure_device_block_manager(block_options,
                                 runtime_options,
                                 args,
                                 {{BlockType::KV, 1024},
                                  {BlockType::SWA, 42},
                                  {BlockType::LINEAR, 8},
                                  {BlockType::EMBEDDING, 1024}});
  EXPECT_EQ(block_options.kv_block_size(), 128U);
  EXPECT_EQ(block_options.num_blocks(), 1024U);
  EXPECT_EQ(block_options.block_pools().at(BlockType::EMBEDDING), 1024U);
  EXPECT_EQ(block_options.swa_block_size(), 128U);
  EXPECT_EQ(block_options.sliding_window_size(), 2048U);
  EXPECT_EQ(block_options.swa_blocks_per_seq(), 16U);
  EXPECT_EQ(block_options.block_pools().at(BlockType::SWA), 42U);
  EXPECT_EQ(block_options.block_pools().at(BlockType::LINEAR), 8U);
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

TEST(VLMEngineTest, HbmTokenProgressUsesSubmittedEnd) {
  BlockManagerPool::Options options;
  options.num_blocks(16)
      .kv_block_size(4)
      .num_speculative_tokens(1)
      .enable_prefix_cache(false)
      .block_pools({{BlockType::KV, 16}, {BlockType::EMBEDDING, 8}});
  BlockManagerPool pool(options);
  RequestSamplingParam sampling;
  StoppingChecker stopping;
  SequenceParams params{};
  params.seq_capacity = 16;
  params.sampling_param = &sampling;
  params.stopping_checker = &stopping;
  params.enable_schedule_overlap = true;
  Sequence sequence(0,
                    {1, 2, 3, 4, 5, 6},
                    {},
                    {},
                    IncrementalDecoder("", 1, false, false),
                    params);

  ASSERT_TRUE(pool.allocate(&sequence, 4));
  Batch first;
  first.add(&sequence, 4);
  sequence.kv_state().incr_kv_cache_tokens_num(4);
  ForwardInput first_input;
  first_input.input_params.meta.batch_forward_type = BatchForwardType::PREFILL;
  auto& first_rows = first_input.input_params.execution_batch;
  first_rows.num_reqs = 1;
  first_rows.set_scheduled_tokens({4});
  first_rows.num_computed_tokens = {0};
  first_rows.is_prefilling = {1};
  first.record_scheduled_token_ranges(first_input);
  Batch carried_first = std::move(first);

  ASSERT_TRUE(pool.allocate(&sequence, 6));
  Batch next;
  next.add(&sequence, 2);
  sequence.kv_state().incr_kv_cache_tokens_num(2);
  ForwardInput next_input;
  next_input.input_params.meta.batch_forward_type = BatchForwardType::PREFILL;
  auto& next_rows = next_input.input_params.execution_batch;
  next_rows.num_reqs = 1;
  next_rows.set_scheduled_tokens({2});
  next_rows.num_computed_tokens = {4};
  next_rows.is_prefilling = {1};
  next.record_scheduled_token_ranges(next_input);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 6u);
  EXPECT_EQ(sequence.kv_state().kv_written_tokens_num(), 0u);
  carried_first.update_hbm_token_progress();
  EXPECT_EQ(sequence.kv_state().kv_written_tokens_num(), 4u);
  next.update_hbm_token_progress();
  EXPECT_EQ(sequence.kv_state().kv_written_tokens_num(), 6u);
  carried_first.update_hbm_token_progress();
  EXPECT_EQ(sequence.kv_state().kv_written_tokens_num(), 6u);

  pool.deallocate(&sequence);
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

TEST(EngineUtilsTest, RejectsHostCacheDpAcrossMachinesSharingPhysicalNode) {
  const std::vector<int32_t> machine_by_rank{0, 0, 0, 1, 1, 1};
  EXPECT_DEATH(build_host_cache_topology(
                   /*dp_size=*/3,
                   machine_by_rank,
                   /*token_stripe_by_local_rank=*/{},
                   /*kv_split_size=*/1,
                   /*probe_worker_rank=*/0),
               "forbids sharing a physical node across multiple DPs");
}

TEST(EngineUtilsTest, BuildsCrossNodeHostCacheTopologyAndClampsCapacity) {
  // Dual-node 32-card dp=1, cp=32, kv_split=8:
  // Node 0: ranks 0..15 (stripes 0..3), Node 1: ranks 16..31 (stripes 4..7).
  std::vector<int32_t> machine_by_rank(32, 0);
  for (size_t r = 16; r < 32; ++r) {
    machine_by_rank[r] = 1;
  }
  const std::vector<int32_t> stripes =
      build_token_stripe_by_local_rank(/*dp_local_size=*/32,
                                       /*kv_split_size=*/8,
                                       /*adjacent_dcp=*/false);
  const CacheBlockCounts hbm{{BlockType::KV, 128}};
  const HostCacheTopology topo = build_host_cache_topology(
      /*dp_size=*/1,
      machine_by_rank,
      stripes,
      /*kv_split_size=*/8,
      /*probe_worker_rank=*/0,
      &hbm,
      /*prefill_layerwise_reuse_window=*/0);
  ASSERT_EQ(topo.dp_topologies.size(), 1U);
  EXPECT_EQ(topo.probe_worker_rank, 0U);
  const HostCacheDpTopology& dp0 = topo.dp_topologies[0];
  EXPECT_TRUE(dp0.is_cross_node);
  EXPECT_EQ(dp0.host_owner_dp, 0);
  EXPECT_EQ(dp0.store_workers, (std::vector<uint32_t>{0, 16}));
  ASSERT_EQ(dp0.arenas.size(), 2U);
  EXPECT_EQ(probe_storage_worker_indices(32, topo), (std::vector<uint32_t>{0}));

  // Cross-arena capacity differs (Node 0: 512, Node 1: 480) -> clamp to 480.
  std::vector<CacheBlockCounts> host_by_rank(32);
  for (size_t r = 0; r < 16; ++r) {
    host_by_rank[r] = {{BlockType::KV, 512}};
  }
  for (size_t r = 16; r < 32; ++r) {
    host_by_rank[r] = {{BlockType::KV, 480}};
  }
  BlockManagerPool::Options block_options;
  block_options.dp_size(1)
      .kv_block_size(512)
      .kv_split_size(8)
      .num_blocks(128)
      .block_pools({{BlockType::KV, 128}})
      .enable_prefix_cache(true);
  auto pool = make_cache_manager(block_options, topo, host_by_rank);
  ASSERT_NE(pool, nullptr);

  // Within-arena mismatch must fail.
  host_by_rank[1] = {{BlockType::KV, 500}};
  EXPECT_DEATH(make_cache_manager(block_options, topo, host_by_rank),
               "Inconsistent Host cache capacity at rank 1");
}

TEST(EngineUtilsTest, MergeNonDriverFailureMetadataUnionsWithoutDuplicates) {
  RawForwardOutput driver;
  driver.failed_request_ids = {"req-a"};
  driver.unsafe_request_ids = {"req-a"};
  driver.json_object_errors = {{"seq-1", "driver error"}};

  RawForwardOutput empty_peer;
  merge_non_driver_failure_metadata(driver, empty_peer);
  EXPECT_EQ(driver.failed_request_ids, (std::vector<std::string>{"req-a"}));
  EXPECT_EQ(driver.unsafe_request_ids, (std::vector<std::string>{"req-a"}));
  ASSERT_EQ(driver.json_object_errors.size(), 1u);

  RawForwardOutput peer;
  peer.failed_request_ids = {"req-a", "req-b", "req-c"};
  peer.unsafe_request_ids = {"req-b"};
  peer.json_object_errors = {{"seq-1", "duplicate"}, {"seq-2", "peer error"}};
  merge_non_driver_failure_metadata(driver, peer);

  EXPECT_EQ(driver.failed_request_ids,
            (std::vector<std::string>{"req-a", "req-b", "req-c"}));
  EXPECT_EQ(driver.unsafe_request_ids,
            (std::vector<std::string>{"req-a", "req-b"}));
  ASSERT_EQ(driver.json_object_errors.size(), 2u);
  EXPECT_EQ(driver.json_object_errors[0].sample_sequence_id, "seq-1");
  EXPECT_EQ(driver.json_object_errors[0].message, "driver error");
  EXPECT_EQ(driver.json_object_errors[1].sample_sequence_id, "seq-2");
  EXPECT_EQ(driver.json_object_errors[1].message, "peer error");
}

TEST(EngineUtilsTest, RejectsInvalidCrossNodeHostCacheTopologies) {
  const std::vector<int32_t> machine_by_rank{0, 0, 0, 0, 1, 1, 1, 1};
  const CacheBlockCounts pure_kv{{BlockType::KV, 64}};

  // Stripe 0 spans machine 0 (rank 0) and machine 1 (rank 4).
  const std::vector<int32_t> split_stripe{0, 1, 2, 3, 0, 1, 2, 3};
  EXPECT_DEATH(build_host_cache_topology(
                   1, machine_by_rank, split_stripe, 4, 0, &pure_kv),
               "stay within one physical machine");

  // KV + EMBEDDING (speculative draft enabled) is allowed on cross-node DP.
  const std::vector<int32_t> valid_stripes{0, 0, 1, 1, 2, 2, 3, 3};
  const CacheBlockCounts with_embedding{{BlockType::KV, 64},
                                        {BlockType::EMBEDDING, 16}};
  const HostCacheTopology draft_topo = build_host_cache_topology(
      1, machine_by_rank, valid_stripes, 4, 0, &with_embedding);
  EXPECT_TRUE(draft_topo.dp_topologies.front().is_cross_node);

  // Hybrid LINEAR rejected.
  const CacheBlockCounts hybrid{{BlockType::KV, 64}, {BlockType::LINEAR, 8}};
  EXPECT_DEATH(build_host_cache_topology(
                   1, machine_by_rank, valid_stripes, 4, 0, &hybrid),
               "does not support SWA or LINEAR caches");

  // Hybrid SWA rejected.
  const CacheBlockCounts with_swa{{BlockType::KV, 64}, {BlockType::SWA, 8}};
  EXPECT_DEATH(build_host_cache_topology(
                   1, machine_by_rank, valid_stripes, 4, 0, &with_swa),
               "does not support SWA or LINEAR caches");

  // Prefill layerwise rejected.
  EXPECT_DEATH(build_host_cache_topology(1,
                                         machine_by_rank,
                                         valid_stripes,
                                         4,
                                         0,
                                         &pure_kv,
                                         /*prefill_layerwise_reuse_window=*/2),
               "does not support prefill layerwise offload");
}

TEST(CollectiveServicePlacementTest, ResolvesCrossNodePlacementAndMasterProbe) {
  std::unordered_map<int32_t, std::string> domains;
  for (int32_t r = 0; r < 4; ++r) {
    domains[r] = "boot0:1:2";
  }
  for (int32_t r = 4; r < 8; ++r) {
    domains[r] = "boot1:1:2";
  }
  std::vector<int32_t> machines;
  int32_t probe_rank = -1;
  // Master runs on node 1 -> probe_worker_rank resolves to rank 4.
  EXPECT_EQ(CollectiveService::resolve_host_cache_placement(
                /*total_num=*/8,
                /*host_cache_dp_size=*/1,
                domains,
                "boot1:1:2",
                &machines,
                &probe_rank),
            "");
  EXPECT_EQ(machines, (std::vector<int32_t>{0, 0, 0, 0, 1, 1, 1, 1}));
  EXPECT_EQ(probe_rank, 4);

  // Master on standalone node -> fallback to rank 0.
  EXPECT_EQ(CollectiveService::resolve_host_cache_placement(
                /*total_num=*/8,
                /*host_cache_dp_size=*/1,
                domains,
                "boot_master:9:9",
                &machines,
                &probe_rank),
            "");
  EXPECT_EQ(probe_rank, 0);

  // Uneven node width (5 on node 0, 3 on node 1) must fail.
  domains[4] = "boot0:1:2";
  EXPECT_FALSE(CollectiveService::resolve_host_cache_placement(
                   /*total_num=*/8,
                   /*host_cache_dp_size=*/1,
                   domains,
                   "boot0:1:2",
                   &machines,
                   &probe_rank)
                   .empty());

  // Mixed DP sharing one physical machine while another DP is cross-node must
  // fail.
  std::unordered_map<int32_t, std::string> mixed;
  mixed[0] = "boot0:1:2";
  mixed[1] = "boot0:1:2";
  mixed[2] = "boot1:1:2";
  mixed[3] = "boot1:1:2";
  mixed[4] = "boot1:1:2";
  mixed[5] = "boot1:1:2";
  EXPECT_FALSE(CollectiveService::resolve_host_cache_placement(
                   /*total_num=*/6,
                   /*host_cache_dp_size=*/2,
                   mixed,
                   "boot0:1:2",
                   &machines,
                   &probe_rank)
                   .empty());
}

TEST(BlockTransferInfoProtoTest,
     RoundTripsTokenStripeAcrossTransferAndPrefetch) {
  std::vector<BlockTransferInfo> infos;
  uint8_t hash[XXH3_128BITS_HASH_VALUE_LEN] = {};
  hash[0] = 0x5a;
  BlockTransferInfo unset(/*src_id=*/1, /*dst_id=*/2, hash, TransferType::D2H);
  EXPECT_EQ(unset.token_stripe, -1);
  BlockTransferInfo stripe0(
      /*src_id=*/3, /*dst_id=*/4, hash, TransferType::D2H);
  stripe0.token_stripe = 0;
  BlockTransferInfo stripe7(
      /*src_id=*/5, /*dst_id=*/6, hash, TransferType::D2H);
  stripe7.token_stripe = 7;
  infos = {unset, stripe0, stripe7};

  proto::BlockTransferInfos pb_infos;
  ASSERT_TRUE(block_transfer_info_to_proto(/*batch_id=*/42, infos, &pb_infos));
  std::vector<BlockTransferInfo> decoded;
  EXPECT_EQ(proto_to_block_transfer_info(pb_infos, decoded), 42U);
  ASSERT_EQ(decoded.size(), 3U);
  EXPECT_EQ(decoded[0].token_stripe, -1);
  EXPECT_EQ(decoded[1].token_stripe, 0);
  EXPECT_EQ(decoded[2].token_stripe, 7);

  StoragePrefetchRequest prefetch_req;
  prefetch_req.request_id = "req-1";
  for (auto info : infos) {
    info.transfer_type = TransferType::G2H;
    prefetch_req.blocks.emplace_back(std::move(info));
  }
  proto::PrefetchRequest pb_prefetch;
  ASSERT_TRUE(storage_prefetch_request_to_proto(prefetch_req, &pb_prefetch));
  StoragePrefetchRequest decoded_prefetch;
  ASSERT_TRUE(
      proto_to_storage_prefetch_request(pb_prefetch, &decoded_prefetch));
  ASSERT_EQ(decoded_prefetch.blocks.size(), 3U);
  EXPECT_EQ(decoded_prefetch.blocks[0].token_stripe, -1);
  EXPECT_EQ(decoded_prefetch.blocks[1].token_stripe, 0);
  EXPECT_EQ(decoded_prefetch.blocks[2].token_stripe, 7);
}

class OnlineProfileWorker final : public WorkerClient {
 public:
  OnlineProfileWorker(bool start_ok, bool stop_ok, bool throw_on_stop = false)
      : start_ok_(start_ok), stop_ok_(stop_ok), throw_on_stop_(throw_on_stop) {}

  folly::SemiFuture<bool> start_profile_async() override {
    ++start_calls;
    return folly::makeSemiFuture(start_ok_);
  }

  folly::SemiFuture<bool> stop_profile_async() override {
    ++stop_calls;
    if (throw_on_stop_) {
      return folly::makeSemiFuture<bool>(
          folly::make_exception_wrapper<std::runtime_error>("stop failed"));
    }
    return folly::makeSemiFuture(stop_ok_);
  }

  int32_t start_calls = 0;
  int32_t stop_calls = 0;

 private:
  bool start_ok_;
  bool stop_ok_;
  bool throw_on_stop_;
};

TEST(EngineUtilsTest, BroadcastsOnlineProfileAndReportsWorkerFailures) {
  const std::vector<std::shared_ptr<WorkerClient>> empty_workers;
  EXPECT_FALSE(start_worker_profile(empty_workers));
  EXPECT_FALSE(stop_worker_profile(empty_workers));

  auto ok_a = std::make_shared<OnlineProfileWorker>(
      /*start_ok=*/true, /*stop_ok=*/true);
  auto ok_b = std::make_shared<OnlineProfileWorker>(
      /*start_ok=*/true, /*stop_ok=*/true);
  EXPECT_TRUE(start_worker_profile({ok_a, ok_b}));
  EXPECT_TRUE(stop_worker_profile({ok_a, ok_b}));
  EXPECT_EQ(ok_a->start_calls, 1);
  EXPECT_EQ(ok_b->start_calls, 1);
  EXPECT_EQ(ok_a->stop_calls, 1);
  EXPECT_EQ(ok_b->stop_calls, 1);

  auto failing_start = std::make_shared<OnlineProfileWorker>(
      /*start_ok=*/false, /*stop_ok=*/true);
  auto throwing_stop = std::make_shared<OnlineProfileWorker>(
      /*start_ok=*/true, /*stop_ok=*/true, /*throw_on_stop=*/true);
  EXPECT_FALSE(start_worker_profile({failing_start, throwing_stop}));
  EXPECT_FALSE(stop_worker_profile({failing_start, throwing_stop}));
  EXPECT_EQ(failing_start->start_calls, 1);
  EXPECT_EQ(throwing_stop->start_calls, 1);
  EXPECT_EQ(failing_start->stop_calls, 1);
  EXPECT_EQ(throwing_stop->stop_calls, 1);
}

}  // namespace
}  // namespace xllm
