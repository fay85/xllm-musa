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

#include <folly/ScopeGuard.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/distributed_runtime/engine.h"
#include "core/distributed_runtime/engine_utils.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/kv_cache/kv_cache_estimation.h"
#include "core/platform/device.h"
#include "core/platform/platform.h"
#include "core/runtime/options.h"
#include "core/runtime/params_utils.h"
#include "core/runtime/worker_client.h"
#include "framework/config/execution_config.h"

namespace xllm {
namespace {

TEST(DraftEngineCacheTest, WorkerRanksBuildWithoutControllerClients) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  ASSERT_EXIT(
      {
        runtime::Options target;
        target.node_rank(1)
            .dp_size(1)
            .cp_size(8)
            .tp_size(1)
            .speculative_algorithm("DFlash2");
        const runtime::Options draft =
            build_draft_engine_options(target, /*world_size=*/0);
        std::_Exit(draft.node_rank() == 1 && draft.cp_size() == 8 &&
                           draft.is_draft_engine()
                       ? 0
                       : 1);
      },
      ::testing::ExitedWithCode(0),
      "");
}

TEST(DraftEngineCacheTest, CpPrefillBudgetMatchesDraftTensorParallelCache) {
  if (!Platform::uses_cp_independent_tp_for_block_diffusion_draft()) {
    GTEST_SKIP() << "Requires CP-independent draft tensor parallelism";
  }
  runtime::Options target;
  target.dp_size(1).cp_size(8).tp_size(1).speculative_algorithm("DFlash2");
  const runtime::Options draft =
      build_draft_engine_options(target, /*world_size=*/8);
  ModelArgs args;
  args.model_type("qwen3").n_layers(5).n_heads(32).n_kv_heads(8).head_dim(128);
  KVCacheEstimateOptions estimate;
  estimate.dtype = torch::kBFloat16;
  estimate.cache_size_in_bytes = 409600;
  estimate.block_size = 16;
  estimate.world_size = draft.world_size() / draft.dp_size() / draft.cp_size();
  estimate.n_local_kv_heads =
      std::max<int64_t>(1, args.n_kv_heads().value() / estimate.world_size);
  estimate.is_draft_engine = draft.is_draft_engine();
  const KVCacheCapacity capacity = estimate_kv_cache_capacity(args, estimate);

  // Five BF16 layers, K+V, 16 tokens and one local 128-wide KV head:
  // each TP8 rank pays 40,960 bytes per block, so this budget fits ten.
  EXPECT_EQ(capacity.slot_size(), 512);
  EXPECT_EQ(capacity.n_blocks(), 10);
  const KVCacheShape worker_shape(capacity, args, /*world_size=*/8);
  EXPECT_EQ(worker_shape.key_cache_shape(),
            (std::vector<int64_t>{10, 1, 16, 128}));
  EXPECT_EQ(worker_shape.value_cache_shape(),
            (std::vector<int64_t>{10, 1, 16, 128}));
  EXPECT_EQ(target.cp_size(), 8);
  EXPECT_EQ(target.tp_size(), 1);
}

TEST(DraftEngineCacheTest, CpDraftRetainsDataParallelOwnership) {
  if (!Platform::uses_cp_independent_tp_for_block_diffusion_draft()) {
    GTEST_SKIP() << "Requires CP-independent draft tensor parallelism";
  }
  runtime::Options target;
  target.world_size(16).dp_size(2).cp_size(4).tp_size(2).speculative_algorithm(
      "DFlash2");
  const runtime::Options draft =
      build_draft_engine_options(target, /*world_size=*/16);
  EXPECT_EQ(draft.world_size(), 16);
  EXPECT_EQ(draft.dp_size(), 2);
  EXPECT_EQ(draft.cp_size(), 1);
  EXPECT_EQ(draft.tp_size(), 8);
}

TEST(DraftEngineCacheTest, PreservesDecodeAndNonBlockDiffusionLayouts) {
  runtime::Options target;
  target.world_size(8).dp_size(1).cp_size(1).tp_size(8).speculative_algorithm(
      "DFlash2");
  const runtime::Options decode =
      build_draft_engine_options(target, /*world_size=*/8);
  EXPECT_EQ(decode.cp_size(), 1);
  EXPECT_EQ(decode.tp_size(), 8);

  target.cp_size(8).tp_size(1).speculative_algorithm("MTP");
  const runtime::Options mtp =
      build_draft_engine_options(target, /*world_size=*/8);
  EXPECT_EQ(mtp.cp_size(), 8);
  EXPECT_EQ(mtp.tp_size(), 1);
}

class RecordingWorker final : public WorkerClient {
 public:
  folly::SemiFuture<StorageProbeResult> probe_from_storage(
      const StorageProbeRequest& probe) override {
    ++probe_count_;
    StorageProbeResult result;
    for (const auto& [block_type, count] : probe.expected_hit_counts()) {
      result.hits.emplace(block_type, std::vector<uint8_t>(count, 1));
    }
    return folly::makeSemiFuture(std::move(result));
  }

  folly::SemiFuture<uint32_t> transfer_kv_blocks(
      const std::vector<BlockTransferInfo>& infos) override {
    ++offload_count_;
    offload_infos_ = infos;
    return folly::makeSemiFuture(static_cast<uint32_t>(infos.size()));
  }

  CacheAllocation allocate_kv_cache(const CacheBlockCounts& hbm) override {
    CacheAllocation alloc;
    alloc.ok = true;
    alloc.hbm = hbm;
    alloc.store_ready = store_ready_;
    return alloc;
  }

  bool store_ready_ = false;
  uint32_t offload_count_ = 0;
  uint32_t probe_count_ = 0;
  std::vector<BlockTransferInfo> offload_infos_;
};

TEST(TokenStripeRoutingTest, BuildTokenStripeByLocalRank) {
  EXPECT_TRUE(build_token_stripe_by_local_rank(0, 2, false).empty());
  EXPECT_EQ(build_token_stripe_by_local_rank(4, 1, false),
            (std::vector<int32_t>{0, 0, 0, 0}));
  EXPECT_EQ(build_token_stripe_by_local_rank(4, 1, true),
            (std::vector<int32_t>{0, 0, 0, 0}));
  EXPECT_EQ(build_token_stripe_by_local_rank(4, 2, /*adjacent_dcp=*/false),
            (std::vector<int32_t>{0, 0, 1, 1}));
  EXPECT_EQ(build_token_stripe_by_local_rank(4, 2, /*adjacent_dcp=*/true),
            (std::vector<int32_t>{0, 1, 0, 1}));
  EXPECT_EQ(build_token_stripe_by_local_rank(8, 4, /*adjacent_dcp=*/false),
            (std::vector<int32_t>{0, 0, 1, 1, 2, 2, 3, 3}));
  EXPECT_EQ(build_token_stripe_by_local_rank(8, 4, /*adjacent_dcp=*/true),
            (std::vector<int32_t>{0, 1, 2, 3, 0, 1, 2, 3}));

  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(build_token_stripe_by_local_rank(3, 2, false),
               "must be divisible by kv_split_size");
}

TEST(TokenStripeRoutingTest, UsesAdjacentDcpTokenStripes) {
  EXPECT_FALSE(uses_adjacent_dcp_token_stripes(
      /*cp_size=*/2, /*kv_split_size=*/2, "qwen3_5"));
  EXPECT_FALSE(uses_adjacent_dcp_token_stripes(
      /*cp_size=*/1, /*kv_split_size=*/1, "qwen3_5"));
#if defined(USE_NPU)
  const auto saved_model_impl = ModelConfig::get_instance().model_impl();
  const auto saved_kernel_backend =
      KernelConfig::get_instance().npu_kernel_backend();
  auto restore = folly::makeGuard([&] {
    ModelConfig::get_instance().model_impl(saved_model_impl);
    KernelConfig::get_instance().npu_kernel_backend(saved_kernel_backend);
  });

  ModelConfig::get_instance().model_impl("python");
  EXPECT_TRUE(uses_adjacent_dcp_token_stripes(
      /*cp_size=*/1, /*kv_split_size=*/2, "qwen3_5"));
  EXPECT_FALSE(uses_adjacent_dcp_token_stripes(
      /*cp_size=*/1, /*kv_split_size=*/2, "glm_moe_dsa"));

  ModelConfig::get_instance().model_impl("cpp");
  KernelConfig::get_instance().npu_kernel_backend("TORCH");
  EXPECT_TRUE(uses_adjacent_dcp_token_stripes(
      /*cp_size=*/1, /*kv_split_size=*/2, "glm_moe_dsa"));
  KernelConfig::get_instance().npu_kernel_backend("ATB");
  EXPECT_FALSE(uses_adjacent_dcp_token_stripes(
      /*cp_size=*/1, /*kv_split_size=*/2, "qwen3_5"));
#endif
}

TEST(EngineHostTransferRoutingTest, MultiStripeRoutesPerWorkerForD2HAndH2G) {
  // dp_width = 4, kv_split = 2, contiguous stripes {0, 0, 1, 1}.
  std::vector<std::shared_ptr<WorkerClient>> clients;
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  for (int i = 0; i < 4; ++i) {
    auto worker = std::make_shared<RecordingWorker>();
    clients.emplace_back(worker);
    workers.emplace_back(std::move(worker));
  }
  const HostCacheTopology topology = build_host_cache_topology(
      /*dp_size=*/1,
      std::vector<int32_t>{0, 0, 0, 0},
      build_token_stripe_by_local_rank(4, 2, /*adjacent_dcp=*/false),
      /*kv_split_size=*/2,
      /*probe_worker_rank=*/0);

  BlockTransferInfo kv_s0(/*src_block_id=*/10, /*dst_block_id=*/100);
  kv_s0.transfer_type = TransferType::D2H;
  kv_s0.block_type = BlockType::KV;
  kv_s0.token_stripe = 0;

  BlockTransferInfo kv_s1(/*src_block_id=*/10, /*dst_block_id=*/101);
  kv_s1.transfer_type = TransferType::D2H;
  kv_s1.block_type = BlockType::KV;
  kv_s1.token_stripe = 1;

  BlockTransferInfo linear_info(/*src_block_id=*/20, /*dst_block_id=*/200);
  linear_info.transfer_type = TransferType::D2H;
  linear_info.block_type = BlockType::LINEAR;
  linear_info.checkpoint_row = 3;

  std::vector<BlockTransferInfo> batch = {kv_s0, kv_s1, linear_info};

  auto dispatch = dispatch_host_transfer(clients,
                                         /*dp_rank=*/0,
                                         /*dp_size=*/1,
                                         /*dp_width=*/4,
                                         topology,
                                         batch);
  EXPECT_EQ(dispatch.target_count, 4U);
  EXPECT_EQ(dispatch.expected_counts, (std::vector<size_t>{3, 3, 3, 3}));
  for (auto& reply : dispatch.replies) {
    EXPECT_EQ(std::move(reply).get(), 3U);
  }
  for (size_t rank = 0; rank < 4; ++rank) {
    ASSERT_EQ(workers[rank]->offload_infos_.size(), 3U);
    EXPECT_EQ(workers[rank]->offload_infos_[0].dst_block_id, 100);
    EXPECT_EQ(workers[rank]->offload_infos_[1].dst_block_id, 101);
    EXPECT_EQ(workers[rank]->offload_infos_[2].block_type, BlockType::LINEAR);
    EXPECT_EQ(workers[rank]->offload_infos_[2].checkpoint_row, 3U);
  }

  // H2G dispatches all blocks only to the store worker.
  for (BlockTransferInfo& info : batch) {
    info.transfer_type = TransferType::H2G;
  }
  auto h2g = dispatch_host_transfer(clients,
                                    /*dp_rank=*/0,
                                    /*dp_size=*/1,
                                    /*dp_width=*/4,
                                    topology,
                                    batch);
  EXPECT_EQ(h2g.target_count, 1U);
  EXPECT_EQ(h2g.expected_counts, (std::vector<size_t>{3}));
  EXPECT_EQ(std::move(h2g.replies.front()).get(), 3U);
  EXPECT_EQ(workers[0]->offload_count_, 2U);
  ASSERT_EQ(workers[0]->offload_infos_.size(), 3U);
  EXPECT_EQ(workers[1]->offload_count_, 1U);
}

TEST(EngineHostTransferRoutingTest,
     MultiStripeWithEqualWorkersAndStripesRoutesEachStripeOnly) {
  // dp_width == kv_split == 2, adjacent stripes {0, 1}.
  std::vector<std::shared_ptr<WorkerClient>> clients;
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  for (int i = 0; i < 2; ++i) {
    auto worker = std::make_shared<RecordingWorker>();
    clients.emplace_back(worker);
    workers.emplace_back(std::move(worker));
  }
  const HostCacheTopology topology = build_host_cache_topology(
      /*dp_size=*/1,
      std::vector<int32_t>{0, 0},
      build_token_stripe_by_local_rank(2, 2, /*adjacent_dcp=*/true),
      /*kv_split_size=*/2,
      /*probe_worker_rank=*/0);

  BlockTransferInfo kv_s0(/*src_block_id=*/100, /*dst_block_id=*/10);
  kv_s0.transfer_type = TransferType::D2H;
  kv_s0.block_type = BlockType::KV;
  kv_s0.token_stripe = 0;

  BlockTransferInfo kv_s1(/*src_block_id=*/101, /*dst_block_id=*/10);
  kv_s1.transfer_type = TransferType::D2H;
  kv_s1.block_type = BlockType::KV;
  kv_s1.token_stripe = 1;

  const std::vector<BlockTransferInfo> batch = {kv_s0, kv_s1};

  auto dispatch = dispatch_host_transfer(clients,
                                         /*dp_rank=*/0,
                                         /*dp_size=*/1,
                                         /*dp_width=*/2,
                                         topology,
                                         batch);
  EXPECT_EQ(dispatch.target_count, 2U);
  EXPECT_EQ(dispatch.expected_counts, (std::vector<size_t>{2, 2}));
  for (auto& reply : dispatch.replies) {
    EXPECT_EQ(std::move(reply).get(), 2U);
  }
  for (size_t r = 0; r < 2; ++r) {
    ASSERT_EQ(workers[r]->offload_infos_.size(), 2U);
    EXPECT_EQ(workers[r]->offload_infos_[0].src_block_id, 100);
    EXPECT_EQ(workers[r]->offload_infos_[1].src_block_id, 101);
  }
}

TEST(EngineHostTransferRoutingTest, DispatchStorageProbeUsesOneStoreWorker) {
  std::vector<std::shared_ptr<WorkerClient>> clients;
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  for (int i = 0; i < 3; ++i) {
    auto worker = std::make_shared<RecordingWorker>();
    clients.emplace_back(worker);
    workers.emplace_back(std::move(worker));
  }
  StorageProbeRequest probe;
  probe.keys[BlockType::KV].hash_keys.resize(3);
  auto single = dispatch_storage_probe(clients, {2}, probe).get();
  ASSERT_TRUE(single.hits.contains(BlockType::KV));
  EXPECT_EQ(single.hits.at(BlockType::KV), std::vector<uint8_t>({1, 1, 1}));
  EXPECT_EQ(workers[0]->probe_count_, 0U);
  EXPECT_EQ(workers[1]->probe_count_, 0U);
  EXPECT_EQ(workers[2]->probe_count_, 1U);
  EXPECT_THROW(dispatch_storage_probe(clients, {0, 2}, probe).get(),
               std::runtime_error);
}

TEST(EngineHostTransferRoutingTest,
     PartialStripeSingleZeroDoesNotBroadcastToOtherStripes) {
  // dp_width = 4, kv_split = 4, stripes {0, 1, 2, 3}.
  // Simulate offload dedup where stripes 1..3 already hit Host and only stripe
  // 0 needs D2H, so kv_by_stripe.size() == 1.
  std::vector<std::shared_ptr<WorkerClient>> clients;
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  for (int i = 0; i < 4; ++i) {
    auto worker = std::make_shared<RecordingWorker>();
    clients.emplace_back(worker);
    workers.emplace_back(std::move(worker));
  }
  const HostCacheTopology topology = build_host_cache_topology(
      /*dp_size=*/1,
      std::vector<int32_t>{0, 0, 0, 0},
      build_token_stripe_by_local_rank(4, 4, /*adjacent_dcp=*/false),
      /*kv_split_size=*/4,
      /*probe_worker_rank=*/0);

  BlockTransferInfo kv_s0(/*src_block_id=*/40, /*dst_block_id=*/4);
  kv_s0.transfer_type = TransferType::D2H;
  kv_s0.block_type = BlockType::KV;
  kv_s0.token_stripe = 0;

  const std::vector<BlockTransferInfo> batch = {kv_s0};

  auto dispatch = dispatch_host_transfer(clients,
                                         /*dp_rank=*/0,
                                         /*dp_size=*/1,
                                         /*dp_width=*/4,
                                         topology,
                                         batch);
  EXPECT_EQ(dispatch.target_count, 4U);
  EXPECT_EQ(dispatch.expected_counts, (std::vector<size_t>{1, 1, 1, 1}));
  ASSERT_EQ(dispatch.replies.size(), 4U);
  for (auto& reply : dispatch.replies) {
    EXPECT_EQ(std::move(reply).get(), 1U);
  }
  for (size_t r = 0; r < 4; ++r) {
    EXPECT_EQ(workers[r]->offload_count_, 1U);
    ASSERT_EQ(workers[r]->offload_infos_.size(), 1U);
    EXPECT_EQ(workers[r]->offload_infos_[0].src_block_id, 40);
  }
}

TEST(EngineHostTransferRoutingTest,
     PartialStripeSparseSubsetDoesNotCrashAndDeliversShared) {
  // dp_width = 4, kv_split = 4, stripes {0, 1, 2, 3}.
  // Stripes 0 and 2 have KV (kv_by_stripe.size() == 3 < 4), while stripe 3 has
  // no KV (already in Host). Must not crash on stripe 3, and shared LINEAR
  // still goes to every rank.
  std::vector<std::shared_ptr<WorkerClient>> clients;
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  for (int i = 0; i < 4; ++i) {
    auto worker = std::make_shared<RecordingWorker>();
    clients.emplace_back(worker);
    workers.emplace_back(std::move(worker));
  }
  const HostCacheTopology topology = build_host_cache_topology(
      /*dp_size=*/1,
      std::vector<int32_t>{0, 0, 0, 0},
      build_token_stripe_by_local_rank(4, 4, /*adjacent_dcp=*/false),
      /*kv_split_size=*/4,
      /*probe_worker_rank=*/0);

  BlockTransferInfo kv_s0(/*src_block_id=*/10, /*dst_block_id=*/1);
  kv_s0.transfer_type = TransferType::D2H;
  kv_s0.block_type = BlockType::KV;
  kv_s0.token_stripe = 0;

  BlockTransferInfo kv_s2(/*src_block_id=*/12, /*dst_block_id=*/3);
  kv_s2.transfer_type = TransferType::D2H;
  kv_s2.block_type = BlockType::KV;
  kv_s2.token_stripe = 2;

  BlockTransferInfo linear(/*src_block_id=*/99, /*dst_block_id=*/9);
  linear.transfer_type = TransferType::D2H;
  linear.block_type = BlockType::LINEAR;

  const std::vector<BlockTransferInfo> batch = {kv_s0, kv_s2, linear};

  auto dispatch = dispatch_host_transfer(clients,
                                         /*dp_rank=*/0,
                                         /*dp_size=*/1,
                                         /*dp_width=*/4,
                                         topology,
                                         batch);
  EXPECT_EQ(dispatch.target_count, 4U);
  EXPECT_EQ(dispatch.expected_counts, (std::vector<size_t>{3, 3, 3, 3}));
  for (size_t i = 0; i < dispatch.replies.size(); ++i) {
    EXPECT_EQ(std::move(dispatch.replies[i]).get(),
              dispatch.expected_counts[i]);
  }
  for (size_t r = 0; r < 4; ++r) {
    ASSERT_EQ(workers[r]->offload_infos_.size(), 3U);
    EXPECT_EQ(workers[r]->offload_infos_[0].src_block_id, 10);
    EXPECT_EQ(workers[r]->offload_infos_[1].src_block_id, 12);
    EXPECT_EQ(workers[r]->offload_infos_[2].block_type, BlockType::LINEAR);
  }
}

TEST(EngineHostTransferTest, CrossNodeBroadcastsD2HAndH2GToOwners) {
  std::vector<std::shared_ptr<WorkerClient>> clients;
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  for (int i = 0; i < 8; ++i) {
    auto worker = std::make_shared<RecordingWorker>();
    clients.emplace_back(worker);
    workers.emplace_back(std::move(worker));
  }
  const std::vector<int32_t> machine_by_rank{0, 0, 0, 0, 1, 1, 1, 1};
  const std::vector<int32_t> stripes{0, 0, 1, 1, 2, 2, 3, 3};
  const CacheBlockCounts hbm{{BlockType::KV, 64}};
  const HostCacheTopology topo = build_host_cache_topology(
      /*dp_size=*/1,
      machine_by_rank,
      stripes,
      /*kv_split_size=*/4,
      /*probe_worker_rank=*/0,
      &hbm);

  std::vector<BlockTransferInfo> batch;
  batch.reserve(4);
  for (int32_t s = 0; s < 4; ++s) {
    BlockTransferInfo info(/*src_block_id=*/0, /*dst_block_id=*/s + 10);
    info.transfer_type = TransferType::D2H;
    info.block_type = BlockType::KV;
    info.token_stripe = s;
    batch.emplace_back(info);
  }

  // D2H broadcasts all 4 stripes to all 8 ranks; each worker filters locally.
  auto d2h = dispatch_host_transfer(
      clients, /*dp_rank=*/0, /*dp_size=*/1, /*dp_width=*/8, topo, batch);
  EXPECT_EQ(d2h.target_count, 8U);
  for (size_t r = 0; r < 8; ++r) {
    EXPECT_EQ(workers[r]->offload_count_, 1U);
    EXPECT_EQ(workers[r]->offload_infos_.size(), 4U);
  }

  // H2G broadcasts all 4 stripes to all store workers (ranks 0 & 4);
  // KVCacheStore filters per-node stripes via put_stripe_mask.
  for (auto& w : workers) {
    w->offload_count_ = 0;
    w->offload_infos_.clear();
  }
  for (BlockTransferInfo& info : batch) {
    info.transfer_type = TransferType::H2G;
  }
  auto h2g = dispatch_host_transfer(
      clients, /*dp_rank=*/0, /*dp_size=*/1, /*dp_width=*/8, topo, batch);
  EXPECT_EQ(h2g.target_count, 2U);
  EXPECT_EQ(h2g.expected_counts, (std::vector<size_t>{4U, 4U}));
  for (size_t r : {0U, 4U}) {
    EXPECT_EQ(workers[r]->offload_count_, 1U);
    EXPECT_EQ(workers[r]->offload_infos_.size(), 4U);
  }
  for (size_t r : {1U, 2U, 3U, 5U, 6U, 7U}) {
    EXPECT_EQ(workers[r]->offload_count_, 0U);
  }
}

TEST(StorageProbeProtoCodecTest, RoundTripsMixedBlockTypeHitsMap) {
  auto make_key = [](uint8_t tag) {
    XXH3Key key{};
    key.data[0] = tag;
    return key;
  };

  StorageProbeRequest request;
  request.boundaries = {2, 4};
  request.swa_width = 2;
  request.swa_stride = 1;
  request.keys[BlockType::KV] = {
      {make_key(1), make_key(2), make_key(3), make_key(4)}, {}};
  request.keys[BlockType::LINEAR] = {{make_key(10), make_key(11)}, {0, 1}};
  request.keys[BlockType::SWA] = {{make_key(20), make_key(21), make_key(22)},
                                  {1, 0, 0}};
  ASSERT_TRUE(request.valid());

  proto::ProbeStorageRequest proto_request;
  ASSERT_TRUE(storage_probe_request_to_proto(request, &proto_request));
  ASSERT_EQ(proto_request.keys_by_type_size(), 3);
  StorageProbeRequest decoded_request;
  ASSERT_TRUE(proto_to_storage_probe_request(proto_request, &decoded_request));
  EXPECT_EQ(decoded_request.boundaries, request.boundaries);
  EXPECT_EQ(decoded_request.swa_width, request.swa_width);
  EXPECT_EQ(decoded_request.swa_stride, request.swa_stride);
  ASSERT_EQ(decoded_request.keys.size(), request.keys.size());
  for (const auto& [block_type, expected_group] : request.keys) {
    ASSERT_TRUE(decoded_request.keys.contains(block_type));
    const StorageProbeKeys& actual_group = decoded_request.keys.at(block_type);
    EXPECT_EQ(actual_group.hash_keys, expected_group.hash_keys);
    EXPECT_EQ(actual_group.pinned, expected_group.pinned);
  }

  StorageProbeResult result;
  result.hits[BlockType::KV] = {1, 1, 1, 0};
  result.hits[BlockType::LINEAR] = {1, 0};
  result.hits[BlockType::SWA] = {1, 1, 0};

  proto::ProbeStorageResponse proto_response;
  storage_probe_result_to_proto(result, &proto_response);
  ASSERT_TRUE(proto_response.ok());
  ASSERT_EQ(proto_response.hits_by_type_size(), 3);

  StorageProbeResult decoded_result;
  std::string error_message;
  ASSERT_TRUE(proto_to_storage_probe_result(proto_response,
                                            request.expected_hit_counts(),
                                            &decoded_result,
                                            &error_message))
      << error_message;
  EXPECT_EQ(decoded_result.hits, result.hits);
}

TEST(StorageProbeProtoCodecTest, RejectsMalformedProbeResponses) {
  const std::map<BlockType, size_t> expected = {
      {BlockType::KV, 2}, {BlockType::LINEAR, 1}, {BlockType::SWA, 2}};
  StorageProbeResult decoded;
  std::string error;

  // ok=false rejected.
  proto::ProbeStorageResponse not_ok;
  not_ok.set_ok(false);
  EXPECT_FALSE(
      proto_to_storage_probe_result(not_ok, expected, &decoded, &error));

  // Missing BlockType rejected.
  proto::ProbeStorageResponse missing_type;
  missing_type.set_ok(true);
  auto* kv_only = missing_type.add_hits_by_type();
  kv_only->set_block_type(proto::BlockType::KV);
  kv_only->set_hits("\x01\x01", 2);
  EXPECT_FALSE(
      proto_to_storage_probe_result(missing_type, expected, &decoded, &error));

  // Duplicate BlockType rejected.
  proto::ProbeStorageResponse duplicate;
  duplicate.set_ok(true);
  for (int32_t i = 0; i < 2; ++i) {
    auto* entry = duplicate.add_hits_by_type();
    entry->set_block_type(proto::BlockType::KV);
    entry->set_hits("\x01\x01", 2);
  }
  EXPECT_FALSE(
      proto_to_storage_probe_result(duplicate, expected, &decoded, &error));

  // Mismatched length rejected.
  proto::ProbeStorageResponse bad_len;
  bad_len.set_ok(true);
  auto* kv = bad_len.add_hits_by_type();
  kv->set_block_type(proto::BlockType::KV);
  kv->set_hits("\x01\x01", 2);
  auto* lin = bad_len.add_hits_by_type();
  lin->set_block_type(proto::BlockType::LINEAR);
  lin->set_hits("\x01", 1);
  auto* swa = bad_len.add_hits_by_type();
  swa->set_block_type(proto::BlockType::SWA);
  swa->set_hits("\x01", 1);  // expected 2
  EXPECT_FALSE(
      proto_to_storage_probe_result(bad_len, expected, &decoded, &error));

  // Invalid enum value rejected.
  proto::ProbeStorageResponse bad_enum;
  bad_enum.set_ok(true);
  auto* bad = bad_enum.add_hits_by_type();
  bad->set_block_type(static_cast<proto::BlockType>(99));
  bad->set_hits("\x01", 1);
  EXPECT_FALSE(
      proto_to_storage_probe_result(bad_enum, expected, &decoded, &error));

  // Malformed ProbeStorageRequest rejected (bad hash_key length & duplicate
  // BlockType).
  StorageProbeRequest decoded_req;
  proto::ProbeStorageRequest bad_key_len;
  auto* kv_entry = bad_key_len.add_keys_by_type();
  kv_entry->set_block_type(proto::BlockType::KV);
  kv_entry->add_hash_keys("short", 5);
  EXPECT_FALSE(proto_to_storage_probe_request(bad_key_len, &decoded_req));

  proto::ProbeStorageRequest dup_req;
  for (int32_t i = 0; i < 2; ++i) {
    auto* entry = dup_req.add_keys_by_type();
    entry->set_block_type(proto::BlockType::KV);
    entry->add_hash_keys(std::string(XXH3_128BITS_HASH_VALUE_LEN, '\x01'));
  }
  EXPECT_FALSE(proto_to_storage_probe_request(dup_req, &decoded_req));
}

TEST(StoreIoRouterTest, CrossDpSharedNodeRoundRobinSeparatesGetAndPut) {
  // 2 nodes, 8 ranks/node, DP=4, TP=4 (16 ranks total):
  // Node 0: DP0 (0..3), DP1 (4..7)
  // Node 1: DP2 (8..11), DP3 (12..15)
  const std::vector<int32_t> machines = {
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
  const std::vector<int32_t> stripes = {0, 0, 0, 0};
  HostCacheTopology topo = build_host_cache_topology(
      /*dp_size=*/4,
      machines,
      stripes,
      /*kv_split_size=*/1,
      /*probe_worker_rank=*/0);
  const std::vector<uint8_t> all_ready(16, 1);
  configure_store_io_router(&topo, all_ready, /*rr_enabled=*/true);

  // Doc example: DP0, DP1, DP2, DP0 -> GET selects 0, 1, 8, 2.
  EXPECT_EQ(select_store_worker_indices(0, 16, topo, StoreIoOp::GET),
            (std::vector<uint32_t>{0}));
  EXPECT_EQ(select_store_worker_indices(1, 16, topo, StoreIoOp::GET),
            (std::vector<uint32_t>{1}));
  EXPECT_EQ(select_store_worker_indices(2, 16, topo, StoreIoOp::GET),
            (std::vector<uint32_t>{8}));
  EXPECT_EQ(select_store_worker_indices(0, 16, topo, StoreIoOp::GET),
            (std::vector<uint32_t>{2}));

  // First PUT from DP1 still selects rank 0 on Node 0 (independent cursor).
  EXPECT_EQ(select_store_worker_indices(1, 16, topo, StoreIoOp::PUT),
            (std::vector<uint32_t>{0}));

  // 8 consecutive GETs on DP0 cover all ranks 0..7 on Node 0 and never touch
  // Node 1 (ranks 8..15).
  std::map<uint32_t, int> counts;
  for (int i = 0; i < 8; ++i) {
    const auto picked =
        select_store_worker_indices(0, 16, topo, StoreIoOp::GET);
    ASSERT_EQ(picked.size(), 1U);
    EXPECT_LT(picked[0], 8U);
    ++counts[picked[0]];
  }
  EXPECT_EQ(counts.size(), 8U);
  for (uint32_t r = 0; r < 8; ++r) {
    EXPECT_EQ(counts[r], 1);
  }

  // H2G dispatch_host_transfer advances PUT cursor; D2H does not.
  std::vector<std::shared_ptr<WorkerClient>> clients;
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  for (int i = 0; i < 16; ++i) {
    auto w = std::make_shared<RecordingWorker>();
    workers.push_back(w);
    clients.push_back(w);
  }
  BlockTransferInfo d2h_block(0, 0);
  d2h_block.transfer_type = TransferType::D2H;
  auto d2h = dispatch_host_transfer(clients, 0, 4, 4, topo, {d2h_block});
  EXPECT_EQ(d2h.target_count, 4U);

  BlockTransferInfo h2g_block(0, 0);
  h2g_block.transfer_type = TransferType::H2G;
  // PUT cursor on Node 0 was at 1 (after DP1's first PUT above), so next is 1,
  // then 2.
  auto h2g1 = dispatch_host_transfer(clients, 0, 4, 4, topo, {h2g_block});
  auto h2g2 = dispatch_host_transfer(clients, 1, 4, 4, topo, {h2g_block});
  EXPECT_EQ(h2g1.target_count, 1U);
  EXPECT_EQ(h2g2.target_count, 1U);
  EXPECT_EQ(workers[1]->offload_count_, 2U);  // 1 D2H + 1 H2G
  EXPECT_EQ(workers[2]->offload_count_, 2U);  // 1 D2H + 1 H2G
  EXPECT_EQ(workers[0]->offload_count_, 1U);  // 1 D2H only
}

TEST(StoreIoRouterTest, CrossNodeDpSelectsOneRankPerParticipatingMachine) {
  const std::vector<int32_t> machines = {0, 0, 0, 0, 1, 1, 1, 1};
  const std::vector<int32_t> stripes = {0, 0, 0, 0, 1, 1, 1, 1};
  HostCacheTopology topo = build_host_cache_topology(
      /*dp_size=*/1,
      machines,
      stripes,
      /*kv_split_size=*/2,
      /*probe_worker_rank=*/0);
  const std::vector<uint8_t> all_ready(8, 1);
  configure_store_io_router(&topo, all_ready, /*rr_enabled=*/true);

  EXPECT_EQ(select_store_worker_indices(0, 8, topo, StoreIoOp::GET),
            (std::vector<uint32_t>{0, 4}));
  EXPECT_EQ(select_store_worker_indices(0, 8, topo, StoreIoOp::GET),
            (std::vector<uint32_t>{1, 5}));
  EXPECT_EQ(select_store_worker_indices(0, 8, topo, StoreIoOp::GET),
            (std::vector<uint32_t>{2, 6}));
  EXPECT_EQ(select_store_worker_indices(0, 8, topo, StoreIoOp::GET),
            (std::vector<uint32_t>{3, 7}));
  EXPECT_EQ(select_store_worker_indices(0, 8, topo, StoreIoOp::GET),
            (std::vector<uint32_t>{0, 4}));

  EXPECT_EQ(select_store_worker_indices(0, 8, topo, StoreIoOp::PUT),
            (std::vector<uint32_t>{0, 4}));
  EXPECT_EQ(select_store_worker_indices(0, 8, topo, StoreIoOp::PUT),
            (std::vector<uint32_t>{1, 5}));
}

TEST(StoreIoRouterTest,
     FiltersUnreadyRanksSupportsRollbackAndEmptyFailsCleanly) {
  const std::vector<int32_t> machines = {0, 0, 0, 0, 0, 0, 0, 0};
  const std::vector<int32_t> stripes = {0, 0, 0, 0};
  HostCacheTopology topo = build_host_cache_topology(
      /*dp_size=*/2,
      machines,
      stripes,
      /*kv_split_size=*/1,
      /*probe_worker_rank=*/0);

  // Only ranks 0, 2, 5 are ready.
  const std::vector<uint8_t> partial_ready = {1, 0, 1, 0, 0, 1, 0, 0};
  configure_store_io_router(&topo, partial_ready, /*rr_enabled=*/true);
  EXPECT_EQ(select_store_worker_indices(0, 8, topo, StoreIoOp::GET),
            (std::vector<uint32_t>{0}));
  EXPECT_EQ(select_store_worker_indices(1, 8, topo, StoreIoOp::GET),
            (std::vector<uint32_t>{2}));
  EXPECT_EQ(select_store_worker_indices(0, 8, topo, StoreIoOp::GET),
            (std::vector<uint32_t>{5}));
  EXPECT_EQ(select_store_worker_indices(1, 8, topo, StoreIoOp::GET),
            (std::vector<uint32_t>{0}));

  // Rollback mode (rr_enabled=false): pinned to fallback rank 0.
  configure_store_io_router(&topo, partial_ready, /*rr_enabled=*/false);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(select_store_worker_indices(i % 2, 8, topo, StoreIoOp::GET),
              (std::vector<uint32_t>{0}));
    EXPECT_EQ(select_store_worker_indices(i % 2, 8, topo, StoreIoOp::PUT),
              (std::vector<uint32_t>{0}));
  }

  // No ready candidates: select returns empty and H2G fails without
  // dispatching.
  const std::vector<uint8_t> none_ready(8, 0);
  configure_store_io_router(&topo, none_ready, /*rr_enabled=*/true);
  EXPECT_TRUE(select_store_worker_indices(0, 8, topo, StoreIoOp::GET).empty());

  std::vector<std::shared_ptr<WorkerClient>> clients;
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  for (int i = 0; i < 8; ++i) {
    auto w = std::make_shared<RecordingWorker>();
    workers.push_back(w);
    clients.push_back(w);
  }
  BlockTransferInfo h2g_block(0, 0);
  h2g_block.transfer_type = TransferType::H2G;
  auto h2g = dispatch_host_transfer(clients, 0, 2, 4, topo, {h2g_block});
  ASSERT_EQ(h2g.replies.size(), 1U);
  EXPECT_EQ(std::move(h2g.replies[0]).get(), 0U);
  for (const auto& w : workers) {
    EXPECT_EQ(w->offload_count_, 0U);
  }
}

TEST(StoreIoRouterTest, AllocateWorkerCacheReportsStoreReadyByRank) {
  std::vector<std::shared_ptr<WorkerClient>> clients;
  for (int i = 0; i < 4; ++i) {
    auto w = std::make_shared<RecordingWorker>();
    w->store_ready_ = (i != 2);
    clients.push_back(w);
  }
  CacheBlockCounts hbm = {{BlockType::KV, 64}};
  std::vector<CacheBlockCounts> host_by_rank;
  std::vector<uint8_t> store_ready_by_rank;
  ASSERT_TRUE(allocate_worker_cache(
      clients, hbm, &host_by_rank, {}, nullptr, &store_ready_by_rank));
  EXPECT_EQ(store_ready_by_rank, (std::vector<uint8_t>{1, 1, 0, 1}));
}

}  // namespace
}  // namespace xllm
