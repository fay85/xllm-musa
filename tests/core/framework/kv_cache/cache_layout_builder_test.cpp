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

#include "framework/kv_cache/cache_layout_builder.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <future>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/util/scope_guard.h"
#include "framework/kv_cache/decode_dsa_host_kv_cache.h"
#include "framework/kv_cache/deepseek_v4_cache_geometry.h"
#include "framework/kv_cache/host_cache_plan.h"
#include "framework/kv_cache/kv_cache_estimation.h"
#include "framework/kv_cache/kv_cache_shape.h"
#include "framework/kv_cache/kv_shard_layout.h"
#include "framework/kv_cache/prefill_layerwise_kv_cache.h"
#include "framework/kv_cache_transfer/host_transfer/transfer.h"
#include "framework/model/model_args.h"
#include "framework/model/model_input_params.h"
#include "framework/parallel_state/process_group.h"
#include "layers/common/kv_shard_batch_metadata.h"
#include "platform/platform.h"

namespace xllm {

namespace {

class PreparationProcessGroup final : public ProcessGroup {
 public:
  PreparationProcessGroup(int32_t rank, int32_t world_size, bool peer_prepared)
      : ProcessGroup(rank, world_size, torch::Device(torch::kCPU)),
        peer_prepared_(peer_prepared) {}

  torch::Tensor allgather_base_sync(const torch::Tensor& input) override {
    ++allgather_count_;
    torch::Tensor prepared = torch::ones({world_size()}, input.options());
    if (!peer_prepared_) {
      prepared[0] = 0;
    }
    prepared[rank()] = input[0];
    return prepared;
  }

  void peer_prepared(bool value) { peer_prepared_ = value; }
  int32_t allgather_count() const { return allgather_count_; }

 private:
  bool peer_prepared_;
  int32_t allgather_count_ = 0;
};

class HostPoolProcessGroup final : public ProcessGroup {
 public:
  class Exchange final {
   public:
    explicit Exchange(int32_t world_size = 2,
                      std::vector<int64_t> host_ids = {})
        : world_size(world_size),
          ready(world_size),
          inputs(world_size),
          host_ids(std::move(host_ids)) {
      EXPECT_TRUE(this->host_ids.empty() ||
                  this->host_ids.size() == static_cast<size_t>(world_size));
    }

    const int32_t world_size;
    std::barrier<> ready;
    std::vector<std::array<torch::Tensor, 3>> inputs;
    std::vector<int64_t> host_ids;
  };

  HostPoolProcessGroup(int32_t rank, Exchange& exchange)
      : ProcessGroup(rank, exchange.world_size, torch::Device(torch::kCPU)),
        exchange_(exchange) {}

  torch::Tensor allgather_base_sync(const torch::Tensor& input) override {
    const size_t phase = phase_++;
    collective_widths_.push_back(input.numel());
    exchange_.inputs.at(rank()).at(phase) = input;
    exchange_.ready.arrive_and_wait();
    std::vector<torch::Tensor> gathered;
    gathered.reserve(world_size());
    for (int32_t peer = 0; peer < world_size(); ++peer) {
      torch::Tensor peer_input = exchange_.inputs.at(peer).at(phase);
      if (phase == 0 && !exchange_.host_ids.empty() &&
          exchange_.host_ids.at(peer) != exchange_.host_ids.at(rank())) {
        peer_input = peer_input.to(torch::kCPU).contiguous().clone();
        peer_input.data_ptr<int64_t>()[0] ^=
            (exchange_.host_ids.at(peer) ^ exchange_.host_ids.at(rank()));
      }
      gathered.emplace_back(std::move(peer_input));
    }
    return torch::stack(gathered);
  }

  const std::vector<int64_t>& collective_widths() const {
    return collective_widths_;
  }

 private:
  Exchange& exchange_;
  size_t phase_ = 0;
  std::vector<int64_t> collective_widths_;
};

TEST(CacheLayoutBuilderTest,
     PrefillPreparationRejectsEveryRankAndPreservesHostHistory) {
  KVCacheShapeDimensions dimensions;
  for (int64_t dim : {4, 2, 1, 8}) {
    dimensions.key_cache_shape.emplace_back(dim);
  }
  const KVCacheShape shape = KVCacheShape(std::move(dimensions));
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .num_layers(2);
  // TP=2, CP=2: rank 0 rejects in the first TP cohort. Both ranks in the
  // other CP cohort must reject too, preserving each worker's Host history.
  constexpr int32_t kWorldSize = 4;
  std::array<std::vector<KVCache>, kWorldSize> caches;
  std::array<std::unique_ptr<PrefillLayerwiseKVCache>, kWorldSize> owners;
  std::array<std::unique_ptr<PreparationProcessGroup>, kWorldSize> groups;
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    owners[rank] =
        std::make_unique<PrefillLayerwiseKVCache>(shape,
                                                  options,
                                                  /*reuse_window=*/1,
                                                  /*host_memory_bytes=*/4096,
                                                  caches[rank]);
    for (int32_t layer = 0; layer < 2; ++layer) {
      owners[rank]->host_caches()[layer].get_k_cache().fill_(rank * 10 + layer);
    }
    // A stale device row verifies that preparation loads L0 from Host.
    caches[rank][0].get_k_cache().fill_(rank * 10 + 100);
    groups[rank] = std::make_unique<PreparationProcessGroup>(
        rank, kWorldSize, /*peer_prepared=*/rank == 0);
  }
  ModelInputParams params;
  params.meta.batch_forward_type = BatchForwardType::PREFILL;
  params.attention.host.block_tables = torch::tensor({{1}}, torch::kInt32);
  params.attention.host.kv_seq_lens = {2};
  params.attention.host.q_seq_lens = {1};
  ModelInputParams invalid = params;
  invalid.attention.host.block_tables = torch::tensor({{-1}}, torch::kInt32);
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    ASSERT_FALSE(owners[rank]->begin(rank == 0 ? invalid : params,
                                     /*block_size=*/2,
                                     /*compute_stream=*/nullptr,
                                     /*expect_push=*/true,
                                     groups[rank].get()));
    EXPECT_EQ(groups[rank]->allgather_count(), 1);
    for (int32_t layer = 0; layer < 2; ++layer) {
      const torch::Tensor& history =
          owners[rank]->host_caches()[layer].get_k_cache();
      EXPECT_TRUE(history.eq(rank * 10 + layer).all().item<bool>());
    }
    EXPECT_TRUE(caches[rank][0]
                    .get_k_cache()[1]
                    .eq(rank * 10 + (rank == 0 ? 100 : 0))
                    .all()
                    .item<bool>());
    groups[rank]->peer_prepared(true);
    ASSERT_TRUE(owners[rank]->begin(params,
                                    /*block_size=*/2,
                                    /*compute_stream=*/nullptr,
                                    /*expect_push=*/false,
                                    groups[rank].get()));
    EXPECT_EQ(groups[rank]->allgather_count(), 2);
    for (int32_t layer = 0; layer < 2; ++layer) {
      ASSERT_TRUE(owners[rank]->synchronize_layer(layer));
      EXPECT_TRUE(caches[rank][layer]
                      .get_k_cache()[1]
                      .eq(rank * 10 + layer)
                      .all()
                      .item<bool>());
    }
    ASSERT_TRUE(owners[rank]->finish());
    EXPECT_TRUE(owners[rank]
                    ->host_caches()[0]
                    .get_k_cache()[1]
                    .eq(rank * 10)
                    .all()
                    .item<bool>());
    EXPECT_TRUE(owners[rank]
                    ->host_caches()[0]
                    .get_k_cache()[0]
                    .eq(rank * 10)
                    .all()
                    .item<bool>());
  }
}

TEST(CacheLayoutBuilderTest, EmptyPrefillDpShardVotesWithoutOpeningKvBatch) {
  KVCacheShapeDimensions dimensions;
  dimensions.key_cache_shape = {4, 2, 1, 8};
  const KVCacheShape shape(std::move(dimensions));
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .num_layers(2);
  std::vector<KVCache> caches;
  PrefillLayerwiseKVCache cache(shape,
                                options,
                                /*reuse_window=*/1,
                                /*host_memory_bytes=*/0,
                                caches);
  ModelInputParams empty;
  empty.meta.batch_forward_type = BatchForwardType::PREFILL;
  PreparationProcessGroup group(/*rank=*/1,
                                /*world_size=*/2,
                                /*peer_prepared=*/false);
  EXPECT_FALSE(cache.begin(empty,
                           /*block_size=*/2,
                           /*compute_stream=*/nullptr,
                           /*expect_push=*/false,
                           &group,
                           /*empty_shard=*/true));
  group.peer_prepared(true);
  ASSERT_TRUE(cache.begin(empty,
                          /*block_size=*/2,
                          /*compute_stream=*/nullptr,
                          /*expect_push=*/false,
                          &group,
                          /*empty_shard=*/true));

  // The next real batch must be able to enter immediately on this replica.
  ModelInputParams active = empty;
  active.meta.num_sequences = 1;
  active.attention.host.block_tables = torch::tensor({{1}}, torch::kInt32);
  active.attention.host.kv_seq_lens = {2};
  active.attention.host.q_seq_lens = {2};
  ASSERT_TRUE(cache.begin(active,
                          /*block_size=*/2,
                          /*compute_stream=*/nullptr,
                          /*expect_push=*/false,
                          &group));
  EXPECT_EQ(group.allgather_count(), 3);
  for (int64_t layer = 0; layer < 2; ++layer) {
    ASSERT_TRUE(cache.synchronize_layer(layer));
    caches[layer].get_k_cache()[1].fill_(layer + 1);
  }
  ASSERT_TRUE(cache.finish());
  EXPECT_TRUE(cache.host_caches()[1].get_k_cache()[1].eq(2).all().item<bool>());
}

TEST(CacheLayoutBuilderTest,
     PrefillLayerwiseBuffersPreservePrefixAndChunkHistory) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  // Cover single-bank reuse, pipelined reuse, and one bank per layer.
  for (const int32_t reuse_window : {1, 2, 3, 5}) {
    SCOPED_TRACE(reuse_window);
    KVCacheShapeDimensions dimensions;
    for (int64_t dim : {6, 4, 1, 8}) {
      dimensions.key_cache_shape.emplace_back(dim);
      dimensions.value_cache_shape.emplace_back(dim);
    }
    for (int64_t dim : {6, 4, 1, 4}) {
      dimensions.index_cache_shape.emplace_back(dim);
    }
    for (int64_t dim : {6, 4, 1, 1}) {
      dimensions.index_cache_scale_shape.emplace_back(dim);
    }
    const KVCacheShape shape = KVCacheShape(std::move(dimensions));
    KVCacheCreateOptions options;
    options.device(torch::Device(torch::kCPU))
        .dtype(torch::kFloat32)
        .num_layers(5)
        .enable_lighting_indexer(true)
        .enable_indexer_cache_quant(true);
    std::vector<KVCache> caches;
    PrefillLayerwiseKVCache offload(shape,
                                    options,
                                    reuse_window,
                                    /*host_memory_bytes=*/0,
                                    caches);
    ASSERT_EQ(caches.size(), 5);
    EXPECT_EQ(offload.device_bytes() * 5, offload.host_bytes() * reuse_window);
    EXPECT_TRUE(offload.host_caches()[0].get_k_cache().defined());
    EXPECT_NE(offload.host_caches()[0].get_k_cache().data_ptr(),
              caches[0].get_k_cache().data_ptr());
    for (int64_t layer = 1; layer < reuse_window; ++layer) {
      EXPECT_NE(caches[0].get_k_cache().data_ptr(),
                caches[layer].get_k_cache().data_ptr());
      EXPECT_NE(caches[0].get_index_cache().data_ptr(),
                caches[layer].get_index_cache().data_ptr());
    }
    if (reuse_window < 5) {
      EXPECT_EQ(caches[0].get_k_cache().data_ptr(),
                caches[reuse_window].get_k_cache().data_ptr());
      EXPECT_EQ(caches[0].get_index_cache().data_ptr(),
                caches[reuse_window].get_index_cache().data_ptr());
      EXPECT_NE(offload.host_caches()[0].get_k_cache().data_ptr(),
                offload.host_caches()[reuse_window].get_k_cache().data_ptr());
    }
    const std::vector<int64_t> blocks{1, 3};
    ModelInputParams params;
    params.meta.batch_forward_type = BatchForwardType::PREFILL;
    params.attention.host.block_tables = torch::tensor({{1, 3}}, torch::kInt32);
    params.attention.host.kv_seq_lens = {6};
    params.attention.host.q_seq_lens = {6};
    for (int64_t layer = 0; layer < 5; ++layer) {
      offload.host_caches()[layer].get_k_cache()[1].fill_(7);
    }
    ASSERT_TRUE(
        offload.begin(params, /*block_size=*/4, /*compute_stream=*/nullptr));
    // A fresh sequence has no prefix rows, so its whole read set is skipped
    // even though every block is a write block.
    for (int64_t layer = 0; layer < 5; ++layer) {
      EXPECT_TRUE(offload.active_layer_cache(layer)
                      .get_k_cache()[1]
                      .eq(0)
                      .all()
                      .item<bool>());
    }
    for (int64_t layer = 0; layer < 5; ++layer) {
      ASSERT_TRUE(offload.synchronize_layer(layer));
      for (const KVCacheTensor& tensor :
           offload.active_layer_cache(layer).get_cache_tensors()) {
        tensor.tensor[1].fill_(layer + 1);
        tensor.tensor[3].fill_(layer + 11);
      }
    }
    ASSERT_TRUE(offload.finish());
    // The second chunk reloads each layer using the scheduler block ids. Its
    // writes only target block 3, preserving its old rows and all of block 1.
    params.attention.host.kv_seq_lens = {8};
    params.attention.host.q_seq_lens = {2};
    ASSERT_TRUE(
        offload.begin(params, /*block_size=*/4, /*compute_stream=*/nullptr));
    for (int64_t layer = 0; layer < 5; ++layer) {
      ASSERT_TRUE(offload.synchronize_layer(layer));
      for (const KVCacheTensor& tensor :
           offload.active_layer_cache(layer).get_cache_tensors()) {
        EXPECT_TRUE(tensor.tensor[1].eq(layer + 1).all().item<bool>());
        EXPECT_TRUE(tensor.tensor[3].eq(layer + 11).all().item<bool>());
        tensor.tensor[3].slice(/*dim=*/0, /*start=*/2).fill_(layer + 21);
      }
    }
    ASSERT_TRUE(offload.finish());
    for (int64_t layer = 0; layer < 5; ++layer) {
      const KVCache& history = offload.host_caches()[layer];
      for (const KVCacheTensor& tensor : history.get_cache_tensors()) {
        EXPECT_TRUE(tensor.tensor[1].eq(layer + 1).all().item<bool>());
        EXPECT_TRUE(
            tensor.tensor[3].slice(0, 0, 2).eq(layer + 11).all().item<bool>());
        EXPECT_TRUE(
            tensor.tensor[3].slice(0, 2).eq(layer + 21).all().item<bool>());
        EXPECT_TRUE(tensor.tensor[5].eq(0).all().item<bool>());
      }
    }
    // Invalid ids fail before any DMA or cache-state mutation. A following
    // valid batch can still run and read the previous chunks intact.
    EXPECT_FALSE(offload.begin({6}, {6}, /*compute_stream=*/nullptr));
    EXPECT_FALSE(offload.begin({1}, {-1}, /*compute_stream=*/nullptr));
    params.block_copy.swap_blocks.emplace_back(1, 3);
    EXPECT_FALSE(
        offload.begin(params, /*block_size=*/4, /*compute_stream=*/nullptr));
    params.block_copy.swap_blocks.clear();
    params.attention.host.kv_seq_lens = {9};
    EXPECT_FALSE(
        offload.begin(params, /*block_size=*/4, /*compute_stream=*/nullptr));
    params.attention.host.kv_seq_lens = {8};
    ASSERT_TRUE(offload.begin(blocks, {}, /*compute_stream=*/nullptr));
    for (int64_t layer = 0; layer < 5; ++layer) {
      ASSERT_TRUE(offload.synchronize_layer(layer));
      EXPECT_TRUE(offload.active_layer_cache(layer)
                      .get_k_cache()[3]
                      .slice(0, 2)
                      .eq(layer + 21)
                      .all()
                      .item<bool>());
    }
    ASSERT_TRUE(offload.finish());
    // A PUSH reader keeps old slots alive. Already-loaded layers must still
    // advance; only the layer that needs an occupied slot waits for its send.
    ASSERT_TRUE(offload.begin(blocks,
                              {},
                              /*compute_stream=*/nullptr,
                              /*expect_push=*/true));
    for (int64_t layer = 0; layer < reuse_window; ++layer) {
      if (reuse_window == 3 && layer == 2) {
        offload.notify_push_completion(1, true);
      }
      ASSERT_TRUE(offload.synchronize_layer(layer));
    }
    if (reuse_window == 3) {
      // L3 still waits for L0's PUSH. L4 can load as soon as L1's bank is free.
      EXPECT_TRUE(offload.active_layer_cache(0)
                      .get_k_cache()[1]
                      .eq(1)
                      .all()
                      .item<bool>());
      EXPECT_TRUE(offload.active_layer_cache(4)
                      .get_k_cache()[1]
                      .eq(5)
                      .all()
                      .item<bool>());
    }
    if (reuse_window < 5) {
      auto next_layer = std::async(std::launch::async, [&]() {
        return offload.synchronize_layer(reuse_window);
      });
      EXPECT_EQ(next_layer.wait_for(std::chrono::milliseconds(100)),
                std::future_status::timeout);
      EXPECT_TRUE(offload.active_layer_cache(0)
                      .get_k_cache()[1]
                      .eq(1)
                      .all()
                      .item<bool>());
      // Layer reuse_window shares L0's bank and must wait for L0's PUSH.
      offload.notify_push_completion(0, true);
      ASSERT_TRUE(next_layer.get());
      EXPECT_TRUE(offload.active_layer_cache(reuse_window)
                      .get_k_cache()[1]
                      .eq(reuse_window + 1)
                      .all()
                      .item<bool>());
      for (int64_t layer = reuse_window + 1; layer < 5; ++layer) {
        offload.notify_push_completion(layer - reuse_window, true);
        ASSERT_TRUE(offload.synchronize_layer(layer));
      }
    }
    auto pushed =
        std::async(std::launch::async, [&]() { return offload.finish(); });
    EXPECT_EQ(pushed.wait_for(std::chrono::milliseconds(100)),
              std::future_status::timeout);
    offload.notify_push_completion(std::nullopt, true);
    ASSERT_TRUE(pushed.get());

    // Sender failure must release the waiter without allowing any slot reuse
    // or another batch on this owner, even if local D2H has already completed.
    ASSERT_TRUE(offload.begin(blocks,
                              {},
                              /*compute_stream=*/nullptr,
                              /*expect_push=*/true));
    for (int64_t layer = 0; layer < reuse_window; ++layer) {
      ASSERT_TRUE(offload.synchronize_layer(layer));
    }
    auto failed_push = std::async(std::launch::async, [&]() {
      return reuse_window < 5 ? offload.synchronize_layer(reuse_window)
                              : offload.finish();
    });
    EXPECT_EQ(failed_push.wait_for(std::chrono::milliseconds(100)),
              std::future_status::timeout);
    offload.notify_push_completion(std::nullopt, false);
    EXPECT_FALSE(failed_push.get());
    EXPECT_DEATH(offload.begin(blocks, {}, /*compute_stream=*/nullptr),
                 "failed and cannot be reused");
  }
}

}  // namespace

TEST(CacheLayoutBuilderTest, Dsv4OwnedTensorAllocationsMatchPlannedBudget) {
  for (const bool is_v41 : {false, true}) {
    SCOPED_TRACE(is_v41);
    ModelArgs args;
    args.model_type(is_v41 ? "deepseek_v41" : "deepseek_v4")
        .n_layers(4)
        .head_dim(16)
        .index_head_dim(8)
        .window_size(256)
        .compress_ratios(is_v41 ? std::vector<int32_t>{2, 1, 2, 1}
                                : std::vector<int32_t>{1, 4, 128, 4});
    if (is_v41) {
      // Reuse layers keep their window but do not own shared kv/state.
      args.kv_source_layer_ids({0, 3});
    }
    KVCacheEstimateOptions estimate;
    estimate.block_size = 512;
    estimate.dtype = torch::kBFloat16;
    estimate.cache_size_in_bytes = 4 * 1024 * 1024;
    estimate.max_seqs_per_batch = 2;
    estimate.max_tokens_per_batch = 256;
    const KVCacheCapacity capacity = estimate_kv_cache_capacity(args, estimate);
    EXPECT_EQ(capacity.block_size(),
              dsv4_kv_block_size(!is_v41 && Platform::is_npu()));
    const KVCacheShape shape(capacity, args, /*world_size=*/1);
    EXPECT_TRUE(shape.has_grouped_cache_layout());
    EXPECT_EQ(
        shape.key_cache_shape(),
        (std::vector<int64_t>{capacity.swa_count(), capacity.n_blocks()}));
    KVCacheCreateOptions create;
    create.device(torch::Device(torch::kCPU))
        .dtype(estimate.dtype)
        .model_type(args.model_type())
        .num_layers(args.n_layers())
        .block_size(estimate.block_size)
        .head_dim(args.head_dim())
        .index_head_dim(args.index_head_dim())
        .window_size(args.window_size())
        .compress_ratios(args.compress_ratios())
        .kv_source_layer_ids(args.kv_source_layer_ids());
    std::vector<KVCache> caches;
    allocate_kv_caches(caches, shape, create);
    const HostCachePlan host_plan =
        build_host_cache_plan(caches, shape, create, InstanceRole::PREFILL);
    EXPECT_EQ(host_plan.block_size, capacity.block_size());
    EXPECT_EQ(host_plan.window_size, args.window_size());
    EXPECT_EQ(host_plan.window_block_size, dsv4_swa_block_size());
    EXPECT_EQ(host_plan.block_counts.at(BlockType::KV), capacity.n_blocks());
    EXPECT_EQ(host_plan.block_counts.at(BlockType::SWA), capacity.swa_count());
    {
      auto& cfg = ModelConfig::get_instance();
      const std::string prev_impl = cfg.model_impl();
      const bool prev_replay = cfg.enable_swa_bounded_replay();
      const ScopeGuard restore([&] {
        cfg.model_impl(prev_impl).enable_swa_bounded_replay(prev_replay);
      });
      const bool supported = Platform::is_npu() || Platform::is_mlu();
      cfg.model_impl(Platform::is_mlu() ? "native" : "python")
          .enable_swa_bounded_replay(true);
      const HostCachePlan replay_plan =
          build_host_cache_plan(caches, shape, create, InstanceRole::PREFILL);
      EXPECT_EQ(replay_plan.block_counts.contains(BlockType::SWA),
                !(is_v41 && supported));
      if (is_v41) {
        KVCacheCreateOptions draft_create = create;
        draft_create.model_type("deepseek_v41_dspark")
            .num_layers(1)
            .compress_ratios({0})
            .kv_source_layer_ids({});
        std::vector<KVCache> draft_caches;
        allocate_kv_caches(draft_caches, shape, draft_create);
        const HostCachePlan draft_plan =
            build_host_cache_plan(draft_caches,
                                  shape,
                                  draft_create,
                                  InstanceRole::PREFILL,
                                  &replay_plan);
        EXPECT_EQ(draft_plan.block_counts.contains(BlockType::SWA), !supported);
        EXPECT_EQ(draft_plan.block_counts.empty(), supported);
      }
    }
    int64_t allocated_bytes = 0;
    int64_t kv_block_bytes = 0;
    for (const KVCache& cache : caches) {
      const BlockTypeTensorMap window_roles =
          cache.get_block_type_tensors(BlockType::SWA);
      const BlockTypeTensorMap kv_roles =
          cache.get_block_type_tensors(BlockType::KV);
      ASSERT_EQ(window_roles.size(), 1u);
      EXPECT_EQ(window_roles.at(KVCacheTensorRole::SWA).data_ptr(),
                cache.get_swa_cache().data_ptr());
      size_t expected_kv_planes = cache.get_k_cache().defined() ? 1 : 0;
      expected_kv_planes += cache.get_index_cache().defined() ? 1 : 0;
      expected_kv_planes += cache.get_indexer_cache_scale().has_value() ? 1 : 0;
      ASSERT_EQ(kv_roles.size(), expected_kv_planes);
      for (const auto& [role, tensor] : kv_roles) {
        EXPECT_TRUE(tensor.defined());
        EXPECT_TRUE(role == KVCacheTensorRole::KEY ||
                    role == KVCacheTensorRole::INDEX ||
                    role == KVCacheTensorRole::INDEX_SCALE);
      }
      for (const KVCacheTensor& owner : cache.get_cache_tensors()) {
        const int64_t bytes = owner.tensor.numel() *
                              static_cast<int64_t>(owner.tensor.element_size());
        allocated_bytes += bytes;
        if (owner.group_id != cache_group_id(BlockType::SWA)) {
          ASSERT_EQ(owner.tensor.size(0), capacity.n_blocks());
          kv_block_bytes += bytes / owner.tensor.size(0);
        }
      }
    }
    ASSERT_GT(kv_block_bytes, 0);
    const int64_t unused_bytes = estimate.cache_size_in_bytes - allocated_bytes;
    EXPECT_GE(unused_bytes, 0);
    EXPECT_LT(unused_bytes, kv_block_bytes);
    if (is_v41) {
      EXPECT_FALSE(caches[1].get_k_cache().defined());
      EXPECT_FALSE(caches[2].get_k_cache().defined());
    }
  }
}

TEST(CacheLayoutBuilderTest, SharedKvCountMatchesActualDraftAllocation) {
  for (const bool draft_has_kv : {false, true}) {
    SCOPED_TRACE(draft_has_kv);
    ModelArgs target_args;
    target_args.model_type("deepseek_v4")
        .n_layers(2)
        .head_dim(16)
        .index_head_dim(8)
        .window_size(256)
        .compress_ratios({4, 128});
    ModelArgs draft_args;
    draft_args.model_type("deepseek_v4_mtp")
        .n_layers(1)
        .head_dim(8)
        .index_head_dim(4)
        .window_size(128)
        .compress_ratios({draft_has_kv ? 4 : 1});
    KVCacheEstimateOptions estimate;
    estimate.block_size = 128;
    estimate.dtype = torch::kBFloat16;
    estimate.cache_size_in_bytes = 4 * 1024 * 1024;
    estimate.max_seqs_per_batch = 2;
    estimate.max_tokens_per_batch = 256;
    KVCacheEstimateOptions draft_estimate = estimate;
    estimate.draft_model_args = &draft_args;
    estimate.draft_options = &draft_estimate;
    const KVCacheCapacity target =
        estimate_kv_cache_capacity(target_args, estimate);
    const KVCacheCapacity original_draft =
        estimate_kv_cache_capacity(draft_args, draft_estimate);
    ASSERT_LT(original_draft.swa_count(), target.swa_count());
    draft_estimate.min_swa_blocks = target.swa_count();
    KVCacheCapacity draft =
        estimate_kv_cache_capacity(draft_args, draft_estimate);
    draft.n_blocks(target.n_blocks());
    ASSERT_GT(target.n_blocks(), 1);
    EXPECT_EQ(draft.n_blocks(), target.n_blocks());
    EXPECT_EQ(draft.has_kv_cache(), draft_has_kv);
    EXPECT_EQ(draft.swa_count(), target.swa_count());
    int64_t allocated_bytes = 0;
    int64_t block_bytes = 0;
    auto allocate = [&](const KVCacheCapacity& capacity,
                        const ModelArgs& args) {
      const KVCacheShape shape(capacity, args, /*world_size=*/1);
      KVCacheCreateOptions create;
      create.device(torch::Device(torch::kCPU))
          .dtype(estimate.dtype)
          .model_type(args.model_type())
          .num_layers(args.n_layers())
          .block_size(estimate.block_size)
          .head_dim(args.head_dim())
          .index_head_dim(args.index_head_dim())
          .window_size(args.window_size())
          .compress_ratios(args.compress_ratios());
      std::vector<KVCache> caches;
      allocate_kv_caches(caches, shape, create);
      bool found_kv = false;
      for (const KVCache& cache : caches) {
        for (const KVCacheTensor& owner : cache.get_cache_tensors()) {
          const int64_t bytes =
              owner.tensor.numel() *
              static_cast<int64_t>(owner.tensor.element_size());
          allocated_bytes += bytes;
          if (owner.group_id != cache_group_id(BlockType::KV)) {
            EXPECT_EQ(owner.tensor.size(0), capacity.swa_count());
            continue;
          }
          found_kv = true;
          ASSERT_EQ(owner.tensor.size(0), target.n_blocks());
          block_bytes += bytes / owner.tensor.size(0);
        }
      }
      EXPECT_EQ(found_kv, capacity.has_kv_cache());
    };
    allocate(target, target_args);
    allocate(draft, draft_args);
    ASSERT_GT(block_bytes, 0);
    const int64_t unused_bytes = estimate.cache_size_in_bytes - allocated_bytes;
    EXPECT_GE(unused_bytes, 0);
    EXPECT_LT(unused_bytes, block_bytes);
  }
}

TEST(CacheLayoutBuilderTest, DraftReportsItsOwnBaseSwaCapacity) {
  auto make_dsv4_cache = [](int64_t kv_blocks, int64_t swa_blocks) {
    DeepSeekV4KVCacheTensors tensors;
    tensors.key_cache = torch::zeros({kv_blocks, 2, 1, 8});
    tensors.swa_cache = torch::zeros({swa_blocks, 2, 1, 8});
    return KVCache(tensors);
  };
  KVCacheCreateOptions options;
  options.block_size(128).window_size(256);
  std::vector<KVCache> target_caches;
  target_caches.emplace_back(
      make_dsv4_cache(/*kv_blocks=*/4, /*swa_blocks=*/6));
  const HostCachePlan target = build_host_cache_plan(
      target_caches, KVCacheShape{}, options, InstanceRole::PREFILL);
  ASSERT_EQ(target.block_counts.at(BlockType::SWA), 6);
  ASSERT_EQ(target.block_counts.at(BlockType::KV), 4);

  std::vector<KVCache> draft_caches;
  draft_caches.emplace_back(make_dsv4_cache(/*kv_blocks=*/8, /*swa_blocks=*/3));
  const HostCachePlan draft_with_target_swa = build_host_cache_plan(
      draft_caches, KVCacheShape{}, options, InstanceRole::PREFILL, &target);
  EXPECT_EQ(draft_with_target_swa.block_counts.at(BlockType::SWA), 3);
  EXPECT_EQ(draft_with_target_swa.block_counts.at(BlockType::KV), 8);

  std::vector<KVCache> kv_only_caches;
  kv_only_caches.emplace_back(
      KVCacheTensors{torch::zeros({5, 2, 4}), torch::zeros({5, 2, 4})});
  const HostCachePlan kv_only_target = build_host_cache_plan(
      kv_only_caches, KVCacheShape{}, options, InstanceRole::PREFILL);
  ASSERT_EQ(kv_only_target.block_counts.count(BlockType::SWA), 0u);
  ASSERT_EQ(kv_only_target.block_counts.at(BlockType::KV), 5);
  const HostCachePlan draft_without_target_swa =
      build_host_cache_plan(draft_caches,
                            KVCacheShape{},
                            options,
                            InstanceRole::PREFILL,
                            &kv_only_target);
  EXPECT_EQ(draft_without_target_swa.block_counts.at(BlockType::SWA), 3);
}

TEST(CacheLayoutBuilderTest, DraftKvRequiresCompatibleLogicalBlocks) {
  std::vector<KVCache> caches;
  caches.reserve(1);
  caches.emplace_back(KVCacheTensors{torch::zeros({3, 2, 4}), {}});
  KVCacheCreateOptions options;
  options.block_size(128);
  const HostCachePlan target = build_host_cache_plan(
      caches, KVCacheShape{}, options, InstanceRole::PREFILL);
  const HostCachePlan draft = build_host_cache_plan(
      caches, KVCacheShape{}, options, InstanceRole::PREFILL, &target);
  EXPECT_EQ(target.block_counts, draft.block_counts);
  options.block_size(64);
  EXPECT_DEATH(
      build_host_cache_plan(
          caches, KVCacheShape{}, options, InstanceRole::PREFILL, &target),
      "share the block size");
  options.block_size(128);
  caches[0] = KVCache(KVCacheTensors{torch::zeros({2, 2, 4}), {}});
  EXPECT_DEATH(
      build_host_cache_plan(
          caches, KVCacheShape{}, options, InstanceRole::PREFILL, &target),
      "every target logical block ID");
}

TEST(CacheLayoutBuilderTest, HostCheckpointKeepsScalesAndOmitsKPoolTail) {
  IndexedKVCacheTensors tensors;
  tensors.kv_cache_tensors.key_cache = torch::ones({2, 4, 1, 8});
  tensors.index_cache = torch::ones({2, 4, 1, 4}, torch::kInt8);
  tensors.index_cache_scale = torch::ones({2, 4, 1}, torch::kFloat16);
  tensors.kpool_tail = torch::ones({3, 2, 4, 8});
  tensors.key_cache_scale = torch::ones({2, 4, 1}, torch::kFloat32);
  tensors.value_cache_scale = torch::ones({2, 4, 1}, torch::kFloat32);
  KVCache cache(tensors);
  const BlockTypeTensorMap persistent =
      cache.get_block_type_tensors(BlockType::KV, /*checkpoint_row=*/0);
  ASSERT_EQ(persistent.size(), 5U);
  EXPECT_EQ(persistent.at(KVCacheTensorRole::INDEX_SCALE).data_ptr(),
            tensors.index_cache_scale->data_ptr());
  EXPECT_EQ(persistent.at(KVCacheTensorRole::KEY_SCALE).data_ptr(),
            tensors.key_cache_scale->data_ptr());
  EXPECT_EQ(persistent.at(KVCacheTensorRole::VALUE_SCALE).data_ptr(),
            tensors.value_cache_scale->data_ptr());
  EXPECT_TRUE(cache
                  .get_block_type_tensors(BlockType::LINEAR,
                                          /*checkpoint_row=*/0)
                  .empty());
  const auto pd_tensors = cache.get_cache_tensors();
  ASSERT_EQ(pd_tensors.size(), 6U);
  const auto tail = std::find_if(
      pd_tensors.begin(), pd_tensors.end(), [](const KVCacheTensor& tensor) {
        return tensor.role == KVCacheTensorRole::KPOOL_TAIL;
      });
  ASSERT_NE(tail, pd_tensors.end());
  EXPECT_TRUE(tail->sequence_scoped);
  EXPECT_EQ(tail->tensor.data_ptr(), tensors.kpool_tail.data_ptr());
}

TEST(CacheLayoutBuilderTest, PersistentCheckpointViewsRetainLogicalSlots) {
  LinearAttentionKVCacheTensors tensors;
  std::vector<int64_t> conv_shape = {2, 5, 4};
  if (KVCacheShape::kConvHistoryAxis == 2) {
    conv_shape = {2, 4, 5};
  }
  tensors.conv_cache = torch::arange(40, torch::kFloat32).reshape(conv_shape);
  tensors.ssm_cache = torch::arange(48, torch::kFloat32).reshape({6, 2, 2, 2});
  KVCache cache(tensors);
  const BlockTypeTensorMap persistent =
      cache.get_block_type_tensors(BlockType::LINEAR, /*checkpoint_row=*/1);
  ASSERT_EQ(persistent.size(), 2U);
  for (const auto& [role, tensor] : persistent) {
    EXPECT_EQ(tensor.size(0), 2);
    if (role == KVCacheTensorRole::CONV) {
      EXPECT_TRUE(torch::equal(
          tensor,
          tensors.conv_cache.narrow(KVCacheShape::kConvHistoryAxis, 1, 3)));
    } else {
      EXPECT_EQ(role, KVCacheTensorRole::SSM);
      EXPECT_EQ(tensor.size(1), 1);
      EXPECT_TRUE(torch::equal(tensor[1][0], tensors.ssm_cache[4]));
      EXPECT_FALSE(tensor.is_contiguous());
    }
  }
}

namespace {

TEST(CacheLayoutBuilderTest, Qwen4SplitsKvHeadsIndependentlyOfLinearHeads) {
  ParallelArgs parallel(7, 8, 2, 1, nullptr, 1);
  ModelArgs model;
  model.model_type("qwen4_moe")
      .n_heads(16)
      .n_kv_heads(8)
      .linear_num_key_heads(4)
      .linear_num_value_heads(4)
      .linear_key_head_dim(2);
  parallel.kv_split_size(2);
  LinearAttentionPolicy policy;
  policy.replicate_kv_heads_across_dcp = true;
  const auto split =
      make_cache_tensor_layout_context(parallel, model, 16, policy);
  EXPECT_EQ(split.tp_size, 4);
  EXPECT_EQ(split.tp_rank, 3);
  EXPECT_EQ(split.kv_head_tp_size, 2);
  EXPECT_EQ(kv_head_tp_rank(split), 1);
  EXPECT_EQ(split.linear_head_tp_size, 4);
  EXPECT_EQ(split.linear_head_tp_rank, 3);
  auto head_tensor = [&](int64_t heads) {
    return split.head_major_layout ? torch::zeros({2, heads, 16, 2})
                                   : torch::zeros({2, 16, heads, 2});
  };
  KVCacheTensor key{
      KVCacheTensorRole::KEY, head_tensor(4), cache_group_id(BlockType::KV)};
  KVCacheTensor ssm{KVCacheTensorRole::SSM,
                    torch::zeros({2, 1, 2, 2}),
                    cache_group_id(BlockType::LINEAR),
                    true};
  KVCacheTensor conv{KVCacheTensorRole::CONV,
                     torch::zeros({2, 3, 6}),
                     cache_group_id(BlockType::LINEAR),
                     true};
  std::string error;
  for (auto* tensor : {&key, &ssm, &conv}) {
    ASSERT_TRUE(describe_cache_tensor(split, tensor, &error)) << error;
    ASSERT_TRUE(tensor->shard_descriptor.has_value());
    const auto& descriptor = *tensor->shard_descriptor;
    EXPECT_FALSE(descriptor.partitioned_across_cp);
    ASSERT_FALSE(descriptor.spans.empty());
    for (const auto& span : descriptor.spans) {
      EXPECT_EQ(span.owner_tp_rank, 3);
    }
  }
  EXPECT_EQ(key.shard_descriptor->spans.front().logical_offset_bytes,
            4U * 2 * 4);
  EXPECT_EQ(ssm.shard_descriptor->spans.front().logical_offset_bytes,
            3U * 2 * 2 * 4);
  EXPECT_EQ(conv.shard_descriptor->spans.front().logical_offset_bytes,
            3U * 2 * 4);
  auto replicated = split;
  replicated.kv_head_count = 1;
  replicated.index_pages_per_resource = 1;
  KVCacheTensor index{
      KVCacheTensorRole::INDEX, head_tensor(1), cache_group_id(BlockType::KV)};
  ASSERT_TRUE(describe_cache_tensor(replicated, &index, &error)) << error;
  ASSERT_TRUE(index.shard_descriptor.has_value());
  ASSERT_EQ(index.shard_descriptor->spans.size(), 1U);
  EXPECT_EQ(index.shard_descriptor->spans.front().owner_tp_rank, 0);
  for (int32_t rank : {1, 3}) {
    replicated.tp_rank = rank;
    KVCacheTensor value{KVCacheTensorRole::VALUE,
                        head_tensor(1),
                        cache_group_id(BlockType::KV)};
    ASSERT_TRUE(describe_cache_tensor(replicated, &value, &error)) << error;
    ASSERT_TRUE(value.shard_descriptor.has_value());
    ASSERT_EQ(value.shard_descriptor->spans.size(), 1U);
    EXPECT_EQ(value.shard_descriptor->spans.front().owner_tp_rank, rank - 1);
  }

  const auto regular =
      make_cache_tensor_layout_context(parallel, model, 16, {});
  EXPECT_EQ(regular.tp_size, 4);
  EXPECT_EQ(regular.tp_rank, 3);
  EXPECT_EQ(regular.kv_head_tp_size, 4);
  parallel.cp_size(2);
  const auto cp = make_cache_tensor_layout_context(parallel, model, 16, policy);
  EXPECT_EQ(cp.tp_size, 2);
  EXPECT_EQ(cp.tp_rank, 1);
  EXPECT_EQ(cp.kv_head_tp_size, 2);
  parallel.cp_size(1).kv_split_size(1).pp_size(2);
  const auto stage =
      make_cache_tensor_layout_context(parallel, model, 16, policy);
  EXPECT_EQ(stage.tp_size, 2);
  EXPECT_EQ(stage.tp_rank, 1);
  EXPECT_EQ(stage.linear_head_tp_size, 2);
  EXPECT_EQ(stage.linear_head_tp_rank, 1);
}

TEST(CacheLayoutBuilderTest, DescribesTokenMajorGqaHeads) {
  CacheTensorLayoutContext context;
  context.tp_rank = 1;
  context.tp_size = 3;
  context.block_token_capacity = 3;
  context.kv_head_count = 6;
  KVCacheTensor tensor{KVCacheTensorRole::KEY,
                       torch::zeros({2, 3, 2, 4}),
                       cache_group_id(BlockType::KV)};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::SHARDED);
  EXPECT_EQ(descriptor.resource_scope, CacheResourceScope::BLOCK);
  ASSERT_EQ(descriptor.spans.size(), 2U);
  EXPECT_EQ(descriptor.spans[0].logical_offset_bytes, 2U * 4U * 4U);
  EXPECT_EQ(descriptor.spans[1].logical_offset_bytes, 3U * 4U * 4U);
  EXPECT_EQ(descriptor.spans[0].bytes_per_region, 4U * 4U);
  EXPECT_EQ(descriptor.spans[0].repeat_count, 3U);
  EXPECT_EQ(descriptor.spans[0].logical_stride_bytes, 6U * 4U * 4U);
  EXPECT_EQ(descriptor.spans[0].physical_stride_bytes, 2U * 4U * 4U);
  EXPECT_EQ(descriptor.spans[0].owner_tp_rank, 1);
}

TEST(CacheLayoutBuilderTest, PrefillHostPoolSharesHistoryAcrossBatches) {
  KVCacheShapeDimensions dimensions;
  for (int64_t dim : {2, 2, 1, 8}) {
    dimensions.key_cache_shape.emplace_back(dim);
    dimensions.value_cache_shape.emplace_back(dim);
  }
  for (int64_t dim : {2, 2, 1, 4}) {
    dimensions.index_cache_shape.emplace_back(dim);
  }
  for (int64_t dim : {2, 2, 1, 1}) {
    dimensions.index_cache_scale_shape.emplace_back(dim);
  }
  const KVCacheShape shape = KVCacheShape(std::move(dimensions));
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .num_layers(2)
      .enable_lighting_indexer(true)
      .enable_indexer_cache_quant(true);
  HostPoolProcessGroup::Exchange exchange;
  HostPoolProcessGroup first_group(0, exchange);
  HostPoolProcessGroup second_group(1, exchange);
  std::array<std::vector<KVCache>, 2> caches;
  auto first_setup = std::async(std::launch::async, [&] {
    return std::make_unique<PrefillLayerwiseKVCache>(
        shape, options, 1, 1024 * 1024, caches[0], &first_group);
  });
  PrefillLayerwiseKVCache second(
      shape, options, 1, 1024 * 1024, caches[1], &second_group);
  const auto first_owner = first_setup.get();
  PrefillLayerwiseKVCache& first = *first_owner;
  ASSERT_NE(first.host_caches()[0].get_k_cache().data_ptr(),
            second.host_caches()[0].get_k_cache().data_ptr());
  for (const KVCacheTensor& tensor :
       first.host_caches()[0].get_cache_tensors()) {
    tensor.tensor[0].fill_(9);
  }
  for (const KVCacheTensor& tensor :
       first.host_caches()[1].get_cache_tensors()) {
    tensor.tensor[0].fill_(3);
  }
  EXPECT_TRUE(
      second.host_caches()[0].get_k_cache()[0].eq(9).all().item<bool>());
  ModelInputParams params;
  params.meta.batch_id = 1;
  params.meta.batch_forward_type = BatchForwardType::PREFILL;
  params.attention.host.block_tables = torch::tensor({{0}}, torch::kInt32);
  params.attention.host.kv_seq_lens = {2};
  params.attention.host.q_seq_lens = {1};
  auto first_begin = std::async(std::launch::async, [&] {
    return first.begin(params, /*block_size=*/2, /*compute_stream=*/nullptr);
  });
  ASSERT_TRUE(
      second.begin(params, /*block_size=*/2, /*compute_stream=*/nullptr));
  ASSERT_TRUE(first_begin.get());
  ASSERT_TRUE(first.synchronize_layer(0));
  ASSERT_TRUE(second.synchronize_layer(0));
  for (size_t rank = 0; rank < caches.size(); ++rank) {
    for (const KVCacheTensor& tensor : caches[rank][0].get_cache_tensors()) {
      EXPECT_TRUE(tensor.tensor[0].eq(9).all().item<bool>());
      tensor.tensor[0].fill_(rank + 1);
    }
  }
  ASSERT_TRUE(second.synchronize_layer(1));
  ASSERT_TRUE(first.synchronize_layer(1));
  for (const KVCacheTensor& tensor :
       first.host_caches()[0].get_cache_tensors()) {
    EXPECT_TRUE(tensor.tensor[0].eq(1).all().item<bool>());
  }
  for (size_t rank = 0; rank < caches.size(); ++rank) {
    for (const KVCacheTensor& tensor : caches[rank][1].get_cache_tensors()) {
      EXPECT_TRUE(tensor.tensor[0].eq(3).all().item<bool>());
      tensor.tensor[0][1].fill_(rank + 4);
    }
  }

  auto writer_done =
      std::async(std::launch::async, [&] { return second.finish(); });
  EXPECT_EQ(writer_done.wait_for(std::chrono::milliseconds(100)),
            std::future_status::timeout);
  EXPECT_TRUE(first.finish());
  ASSERT_TRUE(writer_done.get());
  caches[0][1].get_k_cache()[0].fill_(8);
  params.meta.batch_id = 2;
  params.attention.host.q_seq_lens = {0};
  auto rejected_begin = std::async(std::launch::async, [&] {
    return first.begin(params, /*block_size=*/2, /*compute_stream=*/nullptr);
  });
  ModelInputParams mismatch = params;
  mismatch.attention.host.block_tables = torch::tensor({{1}}, torch::kInt32);
  EXPECT_FALSE(
      second.begin(mismatch, /*block_size=*/2, /*compute_stream=*/nullptr));
  EXPECT_FALSE(rejected_begin.get());
  EXPECT_TRUE(caches[0][1].get_k_cache()[0].eq(8).all().item<bool>());

  params.meta.batch_id = 3;
  auto next = std::async(std::launch::async, [&] {
    return first.begin(params, /*block_size=*/2, /*compute_stream=*/nullptr);
  });
  ASSERT_TRUE(
      second.begin(params, /*block_size=*/2, /*compute_stream=*/nullptr));
  ASSERT_TRUE(next.get());
  for (int64_t layer = 0; layer < 2; ++layer) {
    ASSERT_TRUE(first.synchronize_layer(layer));
    ASSERT_TRUE(second.synchronize_layer(layer));
  }
  for (size_t rank = 0; rank < caches.size(); ++rank) {
    for (const KVCacheTensor& tensor : caches[rank][1].get_cache_tensors()) {
      EXPECT_TRUE(tensor.tensor[0][0].eq(3).all().item<bool>());
      EXPECT_TRUE(tensor.tensor[0][1].eq(5).all().item<bool>());
    }
  }
  EXPECT_TRUE(first.finish());
  EXPECT_TRUE(second.finish());
}

TEST(CacheLayoutBuilderTest, ActivePrefillDpReplicasKeepIndependentHostBlocks) {
  constexpr int32_t kDpSize = 2;
  constexpr int32_t kRanksPerReplica = 2;
  constexpr int32_t kWorldSize = kDpSize * kRanksPerReplica;
  const KVCacheShape shape(KVCacheShapeDimensions{
      .key_cache_shape = {4, 2, 1, 8},
  });
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .num_layers(2);
  std::array<HostPoolProcessGroup::Exchange, kDpSize> exchanges;
  std::array<std::future<bool>, kWorldSize> steps;
  std::barrier<> written(kWorldSize);
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    steps[rank] = std::async(std::launch::async, [&, rank] {
      const int32_t dp_rank = rank / kRanksPerReplica;
      HostPoolProcessGroup host_group(rank % kRanksPerReplica,
                                      exchanges[dp_rank]);
      PreparationProcessGroup preparation_group(
          rank, kWorldSize, /*peer_prepared=*/true);
      std::vector<KVCache> caches;
      PrefillLayerwiseKVCache cache(shape,
                                    options,
                                    /*reuse_window=*/1,
                                    /*host_memory_bytes=*/0,
                                    caches,
                                    &host_group);
      ModelInputParams params;
      params.meta.batch_id = 1;
      params.meta.batch_forward_type = BatchForwardType::PREFILL;
      params.meta.num_sequences = 1;
      params.attention.host.block_tables = torch::tensor({{1}}, torch::kInt32);
      params.attention.host.kv_seq_lens = {2};
      params.attention.host.q_seq_lens = {2};
      bool ready = cache.begin(params,
                               /*block_size=*/2,
                               /*compute_stream=*/nullptr,
                               /*expect_push=*/false,
                               &preparation_group);
      for (int64_t layer = 0; ready && layer < 2; ++layer) {
        ready = cache.synchronize_layer(layer);
        if (ready) {
          caches[layer].get_k_cache()[1].fill_(10 * dp_rank + layer);
        }
      }
      const bool saved = ready && cache.finish();
      written.arrive_and_wait();
      return saved &&
             cache.owns_host_pool_restore() == (rank % kRanksPerReplica == 0) &&
             cache.host_caches()[1]
                 .get_k_cache()[1]
                 .eq(10 * dp_rank + 1)
                 .all()
                 .item<bool>();
    });
  }
  for (auto& step : steps) {
    EXPECT_TRUE(step.get());
  }
}

namespace {

class PrefillRestoreSynchronizer final : public LayerSynchronizer {
 public:
  bool synchronize_layer(int64_t /*layer_index*/) override {
    ADD_FAILURE() << "Layerwise prefill must not wait on the whole restore";
    return false;
  }
  bool record_stream(int64_t /*layer_index*/, Stream* /*stream*/) override {
    return false;
  }
  void abort() override {}
  uint32_t size() const override { return 1; }
};

class PrefillHostRestoreTest : public ::testing::TestWithParam<bool> {};

TEST_P(PrefillHostRestoreTest,
       PrefillRestoresLogicalDeviceFromIndependentHost) {
  constexpr int64_t kLayers = 4;
  constexpr int32_t kReuseWindow = 3;
  const torch::Device cpu(torch::kCPU);
  const KVCacheShape shape(KVCacheShapeDimensions{
      .key_cache_shape = {3, 2, 1, 8}, .value_cache_shape = {3, 2, 1, 8}});
  KVCacheCreateOptions options;
  options.device(cpu).dtype(torch::kFloat32).num_layers(kLayers).block_size(2);
  std::vector<KVCache> caches;
  PrefillLayerwiseKVCache owner(shape,
                                options,
                                kReuseWindow,
                                /*host_memory_bytes=*/1024 * 1024,
                                caches,
                                /*host_group=*/nullptr,
                                /*kv_split_size=*/1,
                                /*kv_split_rank=*/0,
                                /*enable_host_restore=*/true);
  ASSERT_TRUE(
      owner.begin(std::vector<int64_t>{}, {0}, /*compute_stream=*/nullptr));
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    ASSERT_TRUE(owner.synchronize_layer(layer));
    for (const KVCacheTensor& plane : caches[layer].get_cache_tensors()) {
      plane.tensor[0][0].fill_(7 + layer);
      plane.tensor[0][1].fill_(17 + layer);
    }
  }
  ASSERT_TRUE(owner.finish());

  HostKVGroupLayout group{0};
  const bool canonical = GetParam();
  for (const KVCacheTensorRole::Value role :
       {KVCacheTensorRole::KEY, KVCacheTensorRole::VALUE}) {
    group.host_roles.emplace(
        role, torch::full({4, kLayers, canonical ? 4 : 2, 1, 8}, -99.0F));
    constexpr size_t kRowBytes = 8 * sizeof(float);
    if (canonical) {
      group.role_block_regions[role] = {
          {kRowBytes, 0, kRowBytes, true, 2, 2 * kRowBytes}};
    } else {
      group.role_block_regions[role] = {{0, 0, 2 * kRowBytes, true, 1, 0}};
    }
  }
  group.layers.reserve(kLayers);
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    BlockTypeTensorMap planes =
        owner.host_caches()[layer].get_block_type_tensors(BlockType::KV);
    group.layers.emplace_back(
        HostKVLayerLayout{layer, layer, std::move(planes)});
  }
  const auto layout = std::make_shared<HostKVLayout>(
      kLayers, std::vector<HostKVGroupLayout>{std::move(group)}, cpu);
  ASSERT_TRUE(
      copy_host_backed_device_blocks(*layout, {{0, 3, 0}}, /*is_load=*/false));
  if (canonical) {
    const auto& key =
        layout->groups().front().host_roles.at(KVCacheTensorRole::KEY);
    EXPECT_TRUE(key[3][0][0].eq(-99).all().item<bool>());
    EXPECT_TRUE(key[3][0][1].eq(7).all().item<bool>());
    EXPECT_TRUE(key[3][0][2].eq(-99).all().item<bool>());
    EXPECT_TRUE(key[3][0][3].eq(17).all().item<bool>());
  }
  // Use a distinct value in a read-only Host row to verify L0 reloads it.
  const torch::Tensor read_only_key = owner.host_caches()[0].get_k_cache()[0];
  read_only_key.fill_(25);

  ModelInputParams params;
  params.meta.batch_forward_type = BatchForwardType::PREFILL;
  params.meta.batch_id = 9;
  params.parallel.layer_wise_load_batch_id = params.meta.batch_id;
  params.parallel.host_backed_restore = std::make_shared<HostBackedKVRestore>(
      HostBackedKVRestore{layout, {{0, 3, 1}}});
  params.parallel.layer_wise_load_synchronizer =
      std::make_shared<PrefillRestoreSynchronizer>();
  params.parallel.layers_per_event = 1;
  params.attention.host.block_tables =
      torch::tensor({{0, 2, 1}}, torch::kInt32);
  params.attention.host.kv_seq_lens = {6};
  params.attention.host.q_seq_lens = {1};
  constexpr uint64_t kPreviousBatchId = 8;
  BlockTransferInfo previous_transfer(/*src_block_id=*/3, /*dst_block_id=*/2);
  previous_transfer.transfer_type = TransferType::H2D;
  owner.register_host_restore(kPreviousBatchId, {previous_transfer});
  BlockTransferInfo transfer(/*src_block_id=*/3, /*dst_block_id=*/1);
  transfer.transfer_type = TransferType::H2D;
  owner.register_host_restore(params.meta.batch_id, {transfer});
  std::promise<void> allow_previous_restore;
  auto previous_gate = allow_previous_restore.get_future();
  std::promise<void> allow_tail_restore;
  auto tail_gate = allow_tail_restore.get_future();
  auto restore = std::async(std::launch::async, [&] {
    if (!copy_host_backed_device_blocks(
            *layout, {{0, 3, 2}}, /*is_load=*/true, [&](int64_t layer) {
              owner.publish_host_restore_layer(kPreviousBatchId, layer);
              if (layer == 0) {
                previous_gate.wait();
              }
            })) {
      return false;
    }
    return copy_host_backed_device_blocks(
        *layout, {{0, 3, 1}}, /*is_load=*/true, [&](int64_t layer) {
          owner.publish_host_restore_layer(params.meta.batch_id, layer);
          if (layer == kReuseWindow - 1) {
            tail_gate.wait();
          }
        });
  });
  const auto run_layer = [&](int64_t layer) {
    if (!owner.synchronize_layer(layer)) {
      return false;
    }
    for (const KVCacheTensor& plane :
         owner.active_layer_cache(layer).get_cache_tensors()) {
      for (int64_t block : {0, 1, 2}) {
        const bool read_only_row =
            block == 0 && layer == 0 && plane.role == KVCacheTensorRole::KEY;
        EXPECT_TRUE(plane.tensor[block][0]
                        .eq(read_only_row ? 25 : 7 + layer)
                        .all()
                        .item<bool>());
        EXPECT_TRUE(plane.tensor[block][1]
                        .eq(read_only_row ? 25 : 17 + layer)
                        .all()
                        .item<bool>());
      }
      plane.tensor[1][1].fill_(13 + layer);
    }
    return true;
  };
  auto first_layer = std::async(std::launch::async, [&] {
    if (!owner.begin(params, /*block_size=*/2, /*compute_stream=*/nullptr)) {
      return false;
    }
    return run_layer(0);
  });
  EXPECT_EQ(first_layer.wait_for(std::chrono::seconds(3)),
            std::future_status::ready);
  allow_previous_restore.set_value();
  const bool first_layer_loaded = first_layer.get();
  auto first_buffers = std::async(std::launch::async, [&] {
    if (!first_layer_loaded) {
      return false;
    }
    for (int64_t layer = 1; layer < kReuseWindow; ++layer) {
      if (!run_layer(layer)) {
        return false;
      }
    }
    return true;
  });
  EXPECT_EQ(first_buffers.wait_for(std::chrono::seconds(3)),
            std::future_status::ready);
  EXPECT_TRUE(owner.host_caches()[3].get_k_cache()[1].eq(0).all().item<bool>());
  allow_tail_restore.set_value();
  ASSERT_TRUE(first_buffers.get());
  ASSERT_TRUE(run_layer(3));
  ASSERT_TRUE(restore.get());
  ASSERT_TRUE(owner.finish());
  EXPECT_TRUE(read_only_key.eq(25).all().item<bool>());
  EXPECT_EQ(owner.host_caches()[0].get_k_cache()[1][1][0][0].item<float>(), 13);

  ModelInputParams invalid = params;
  invalid.parallel.host_backed_restore =
      std::make_shared<HostBackedKVRestore>(HostBackedKVRestore{
          layout, {{0, /*host_block_id=*/4, /*device_block_id=*/1}}});
  PreparationProcessGroup preparation_group(/*rank=*/0,
                                            /*world_size=*/2,
                                            /*peer_prepared=*/true);
  EXPECT_FALSE(owner.begin(invalid,
                           /*block_size=*/2,
                           /*compute_stream=*/nullptr,
                           /*expect_push=*/false,
                           &preparation_group));
  EXPECT_EQ(preparation_group.allgather_count(), 1);

  constexpr uint64_t kAbandonedBatchId = 10;
  owner.register_host_restore(kAbandonedBatchId, {transfer});
  for (const auto& [role, tensor] : layout->groups().front().host_roles) {
    tensor[3].fill_(37);
  }
  ASSERT_TRUE(copy_host_backed_device_blocks(
      *layout, {{0, 3, 1}}, /*is_load=*/true, [&](int64_t layer) {
        owner.publish_host_restore_layer(kAbandonedBatchId, layer);
      }));
  ASSERT_TRUE(
      owner.begin(std::vector<int64_t>{1}, {}, /*compute_stream=*/nullptr));
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    ASSERT_TRUE(owner.synchronize_layer(layer));
    EXPECT_TRUE(caches[layer].get_k_cache()[1].eq(37).all().item<bool>());
  }
  EXPECT_TRUE(owner.finish());
}

INSTANTIATE_TEST_SUITE_P(HostLayouts,
                         PrefillHostRestoreTest,
                         ::testing::Bool());

TEST(CacheLayoutBuilderTest, HostBackedCopyRespectsSharedHostBlockRegions) {
  constexpr auto kKey = KVCacheTensorRole::KEY;
  constexpr auto kValue = KVCacheTensorRole::VALUE;
  auto key = torch::tensor({{1, 2}, {0, 0}}, torch::kUInt8);
  auto value = torch::zeros_like(key);
  auto host_key = torch::zeros({1, 1, 4}, torch::kUInt8);
  auto host_value = torch::full_like(host_key, 9);
  HostKVGroupLayout group{0};
  group.host_roles = {{kKey, host_key}, {kValue, host_value}};
  group.layers.emplace_back(
      HostKVLayerLayout{0, 0, {{kKey, key}, {kValue, value}}});
  group.role_block_regions[kKey] = {{1, 0, 1, true, 2, 2}};
  group.role_block_regions[kValue] = group.role_block_regions[kKey];
  group.offload_read_only_roles.insert(kValue);
  const HostKVLayout layout(1, {std::move(group)}, torch::kCPU);

  ASSERT_TRUE(copy_host_backed_device_blocks(layout, {{0, 0, 0}}, false));
  EXPECT_TRUE(
      host_key.flatten().equal(torch::tensor({0, 1, 0, 2}, torch::kUInt8)));
  EXPECT_TRUE(host_value.eq(9).all().item<bool>());
  ASSERT_TRUE(copy_host_backed_device_blocks(layout, {{0, 0, 1}}, true));
  EXPECT_TRUE(key[1].equal(key[0]));
  EXPECT_TRUE(value[1].eq(9).all().item<bool>());
}

template <int32_t kKvSplitSize>
void check_prefill_split_sharing_and_index_copies() {
  SCOPED_TRACE(kKvSplitSize);
  auto& model = ModelConfig::get_instance();
  auto& parallel = ParallelConfig::get_instance();
  const std::string old_model_impl = model.model_impl();
  const int32_t old_kv_split_size = parallel.kv_split_size();
  const ScopeGuard restore([&] {
    model.model_impl(old_model_impl);
    parallel.kv_split_size(old_kv_split_size);
  });
  model.model_impl("python");
  parallel.kv_split_size(kKvSplitSize);

  constexpr int32_t kPhysicalBlockSize = 2;
  const KVCacheShape shape(KVCacheShapeDimensions{
      .key_cache_shape = {2, kPhysicalBlockSize, 1, 8},
      .value_cache_shape = {2, kPhysicalBlockSize, 1, 8},
      .index_cache_shape = {2 * kKvSplitSize, kPhysicalBlockSize, 1, 4},
      .index_cache_scale_shape = {2 * kKvSplitSize, kPhysicalBlockSize, 1},
  });
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .num_layers(2)
      .enable_indexer_cache_quant(true);
  constexpr int32_t kRanksPerShard = 2;
  constexpr int32_t kWorldSize = kKvSplitSize * kRanksPerShard;
  HostPoolProcessGroup::Exchange exchange(kWorldSize);
  std::array<std::vector<KVCache>, kWorldSize> caches;
  std::array<std::unique_ptr<HostPoolProcessGroup>, kWorldSize> groups;
  std::array<std::future<std::unique_ptr<PrefillLayerwiseKVCache>>, kWorldSize>
      allocations;
  std::array<std::unique_ptr<PrefillLayerwiseKVCache>, kWorldSize> owners;
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    groups[rank] = std::make_unique<HostPoolProcessGroup>(rank, exchange);
    allocations[rank] = std::async(std::launch::async, [&, rank] {
      return std::make_unique<PrefillLayerwiseKVCache>(
          shape,
          options,
          /*reuse_window=*/1,
          /*host_memory_bytes=*/1024 * 1024,
          caches[rank],
          groups[rank].get(),
          kKvSplitSize,
          /*kv_split_rank=*/rank / kRanksPerShard);
    });
  }
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    owners[rank] = allocations[rank].get();
    EXPECT_EQ(owners[rank]->owns_host_pool_restore(),
              rank % kRanksPerShard == 0);
  }
  constexpr int64_t kBlock = 1;
  constexpr int64_t kIndexPage = kKvSplitSize * kBlock;
  constexpr int64_t kLastIndexPage = kIndexPage + kKvSplitSize - 1;
  for (int32_t shard = 0; shard < kKvSplitSize; ++shard) {
    const KVCache& history = owners[kRanksPerShard * shard]->host_caches()[1];
    history.get_k_cache()[kBlock].fill_(10 + shard);
    for (int64_t page = 0; page < kKvSplitSize; ++page) {
      history.get_index_cache()[kIndexPage + page].fill_(21 + page);
      (*history.get_indexer_cache_scale())[kIndexPage + page].fill_(31 + page);
    }
  }
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    const KVCache& history = owners[rank]->host_caches()[1];
    EXPECT_TRUE(history.get_k_cache()[kBlock]
                    .eq(10 + rank / kRanksPerShard)
                    .all()
                    .item<bool>());
  }

  ModelInputParams params;
  params.meta.batch_id = 1;
  params.meta.batch_forward_type = BatchForwardType::PREFILL;
  params.attention.host.block_tables = torch::tensor({{kBlock}}, torch::kInt32);
  params.attention.host.kv_seq_lens = {kPhysicalBlockSize * kKvSplitSize};
  params.attention.host.q_seq_lens = {1};
  std::array<std::future<bool>, kWorldSize> steps;
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    steps[rank] = std::async(std::launch::async, [&, rank] {
      return owners[rank]->begin(params, kPhysicalBlockSize, nullptr);
    });
  }
  for (auto& step : steps) {
    ASSERT_TRUE(step.get());
  }
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    ASSERT_TRUE(owners[rank]->synchronize_layer(0));
    const KVCache& first_layer = caches[rank][0];
    EXPECT_TRUE(first_layer.get_k_cache()[kBlock].eq(0).all().item<bool>());
  }
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    steps[rank] = std::async(std::launch::async, [&, rank] {
      return owners[rank]->synchronize_layer(1);
    });
  }
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    ASSERT_TRUE(steps[rank].get());
    const KVCache& device = caches[rank][1];
    EXPECT_TRUE(device.get_k_cache()[kBlock]
                    .eq(10 + rank / kRanksPerShard)
                    .all()
                    .item<bool>());
    const torch::Tensor scales = *device.get_indexer_cache_scale();
    for (int64_t page = 0; page < kKvSplitSize; ++page) {
      EXPECT_TRUE(device.get_index_cache()[kIndexPage + page]
                      .eq(21 + page)
                      .all()
                      .item<bool>());
      EXPECT_TRUE(scales[kIndexPage + page].eq(31 + page).all().item<bool>());
    }
    device.get_k_cache()[kBlock].fill_(40 + rank);
    device.get_index_cache()[kLastIndexPage].fill_(50 + rank);
    scales[kLastIndexPage].fill_(60 + rank);
  }
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    steps[rank] = std::async(std::launch::async,
                             [&, rank] { return owners[rank]->finish(); });
  }
  for (auto& step : steps) {
    ASSERT_TRUE(step.get());
  }
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    const int32_t writer = (rank / kRanksPerShard) * kRanksPerShard + 1;
    const KVCache& history = owners[rank]->host_caches()[1];
    EXPECT_TRUE(
        history.get_k_cache()[kBlock].eq(40 + writer).all().item<bool>());
    EXPECT_TRUE(
        history.get_index_cache()[kIndexPage].eq(21).all().item<bool>());
    EXPECT_TRUE(history.get_index_cache()[kLastIndexPage]
                    .eq(50 + writer)
                    .all()
                    .item<bool>());
    EXPECT_TRUE((*history.get_indexer_cache_scale())[kLastIndexPage]
                    .eq(60 + writer)
                    .all()
                    .item<bool>());
  }
}

}  // namespace

TEST(CacheLayoutBuilderTest,
     PrefillKvSplitSharesOnlySameShardAndCopiesIndexPages) {
  if (!Platform::is_npu()) {
    GTEST_SKIP() << "Replicated DSA Index pages are an NPU layout";
  }
  ASSERT_NO_FATAL_FAILURE(check_prefill_split_sharing_and_index_copies<2>());
  check_prefill_split_sharing_and_index_copies<4>();
}

TEST(CacheLayoutBuilderTest, SelectsStableOwnerForMqaReplicas) {
  CacheTensorLayoutContext context;
  context.tp_rank = 3;
  context.tp_size = 4;
  context.block_token_capacity = 2;
  context.kv_head_count = 1;
  KVCacheTensor tensor{KVCacheTensorRole::VALUE,
                       torch::zeros({2, 2, 1, 8}),
                       cache_group_id(BlockType::KV)};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::REPLICATED);
  ASSERT_EQ(descriptor.spans.size(), 1U);
  EXPECT_EQ(descriptor.spans[0].owner_tp_rank, 0);
}

TEST(CacheLayoutBuilderTest, SelectsContiguousReplicaGroupForGqaHeads) {
  CacheTensorLayoutContext context;
  context.tp_rank = 2;
  context.tp_size = 4;
  context.block_token_capacity = 2;
  context.kv_head_count = 2;
  KVCacheTensor tensor{KVCacheTensorRole::VALUE,
                       torch::zeros({2, 2, 1, 8}),
                       cache_group_id(BlockType::KV)};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::REPLICATED);
  ASSERT_EQ(descriptor.spans.size(), 1U);
  EXPECT_EQ(descriptor.spans[0].logical_offset_bytes, 8U * 4U);
  EXPECT_EQ(descriptor.spans[0].owner_tp_rank, 2);
}

TEST(CacheLayoutBuilderTest, DescribesMlaAsWholeResourceReplica) {
  CacheTensorLayoutContext context;
  context.tp_rank = 2;
  context.tp_size = 4;
  context.enable_mla = true;
  KVCacheTensor tensor{KVCacheTensorRole::KEY,
                       torch::zeros({2, 3, 16}),
                       cache_group_id(BlockType::KV)};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::REPLICATED);
  ASSERT_EQ(descriptor.spans.size(), 1U);
  EXPECT_EQ(descriptor.spans[0].bytes_per_region,
            static_cast<uint64_t>(tensor.tensor.nbytes() / 2));
  EXPECT_EQ(descriptor.spans[0].owner_tp_rank, 0);
}

TEST(CacheLayoutBuilderTest, DescribesSharedIndexerKeyAsReplica) {
  CacheTensorLayoutContext context;
  context.tp_rank = 7;
  context.tp_size = 8;
  context.block_token_capacity = 3;
  context.index_head_count = 64;
  KVCacheTensor tensor{KVCacheTensorRole::INDEX,
                       torch::zeros({2, 3, 1, 4}),
                       cache_group_id(BlockType::KV)};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::REPLICATED);
  ASSERT_EQ(descriptor.spans.size(), 1U);
  EXPECT_EQ(descriptor.spans[0].bytes_per_region, 4U * 4U);
  EXPECT_EQ(descriptor.spans[0].repeat_count, 3U);
  EXPECT_EQ(descriptor.spans[0].owner_tp_rank, 0);
}

TEST(CacheLayoutBuilderTest, DescribesSharedIndexerScaleAsReplica) {
  CacheTensorLayoutContext context;
  context.tp_rank = 3;
  context.tp_size = 4;
  context.block_token_capacity = 3;
  context.index_head_count = 64;
  KVCacheTensor tensor{KVCacheTensorRole::INDEX_SCALE,
                       torch::zeros({2, 3, 1}),
                       cache_group_id(BlockType::KV)};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::REPLICATED);
  ASSERT_EQ(descriptor.spans.size(), 1U);
  EXPECT_EQ(descriptor.spans[0].bytes_per_region, 4U);
  EXPECT_EQ(descriptor.spans[0].repeat_count, 3U);
  EXPECT_EQ(descriptor.spans[0].owner_tp_rank, 0);
}

TEST(CacheLayoutBuilderTest, DescribesSequenceScopedSsmHeads) {
  CacheTensorLayoutContext context;
  context.tp_rank = 1;
  context.tp_size = 2;
#if defined(USE_NPU)
  context.enable_mla = true;
#endif
  context.linear_value_head_count = 4;
  KVCacheTensor tensor{KVCacheTensorRole::SSM,
                       torch::zeros({2, 2, 3, 4}),
                       cache_group_id(BlockType::LINEAR),
                       /*sequence_scoped=*/true};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::SHARDED);
  EXPECT_EQ(descriptor.resource_scope, CacheResourceScope::SEQUENCE);
  ASSERT_EQ(descriptor.spans.size(), 2U);
  EXPECT_EQ(descriptor.spans[0].logical_offset_bytes, 2U * 3U * 4U * 4U);
  EXPECT_EQ(descriptor.spans[0].bytes_per_region, 3U * 4U * 4U);
  EXPECT_EQ(descriptor.spans[0].repeat_count, 1U);
}

TEST(CacheLayoutBuilderTest, DescribesCheckpointedSsmRowsPerLogicalSlot) {
  CacheTensorLayoutContext context;
  context.tp_rank = 1;
  context.tp_size = 2;
  context.linear_value_head_count = 4;
  context.linear_ssm_checkpoint_stride = 3;
  KVCacheTensor tensor{KVCacheTensorRole::SSM,
                       torch::zeros({6, 2, 3, 4}),
                       cache_group_id(BlockType::LINEAR),
                       /*sequence_scoped=*/true};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  ASSERT_EQ(descriptor.spans.size(), 2U);
  EXPECT_EQ(descriptor.spans[0].repeat_count, 3U);
  EXPECT_EQ(descriptor.spans[0].logical_stride_bytes, 4U * 3U * 4U * 4U);
  EXPECT_EQ(descriptor.spans[0].physical_stride_bytes, 2U * 3U * 4U * 4U);
}

TEST(CacheLayoutBuilderTest, DescribesCompositeConvState) {
  CacheTensorLayoutContext context;
  context.tp_rank = 1;
  context.tp_size = 2;
#if defined(USE_NPU)
  context.enable_mla = true;
#endif
  context.linear_key_head_count = 4;
  context.linear_value_head_count = 2;
  context.linear_key_head_dim = 3;
  KVCacheTensor tensor{KVCacheTensorRole::CONV,
                       torch::zeros({2, 5, 15}),
                       cache_group_id(BlockType::LINEAR),
                       /*sequence_scoped=*/true};
  std::string error;

  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  const LogicalShardDescriptor& descriptor = *tensor.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::COMPOSITE);
  EXPECT_EQ(descriptor.resource_scope, CacheResourceScope::SEQUENCE);
  ASSERT_EQ(descriptor.spans.size(), 5U);
  EXPECT_EQ(descriptor.spans[0].logical_tensor, "conv_key_a");
  EXPECT_EQ(descriptor.spans[2].logical_tensor, "conv_key_b");
  EXPECT_EQ(descriptor.spans[4].logical_tensor, "conv_value");
  EXPECT_EQ(descriptor.spans[0].repeat_count, 5U);
}

TEST(CacheLayoutBuilderTest, HybridMlaKeepsKPoolTailSequenceScopedReplica) {
  CacheTensorLayoutContext context;
  context.enable_mla = true;
  context.tp_rank = 1;
  context.tp_size = 2;
  context.linear_value_head_count = 4;
  KVCacheTensor tail{KVCacheTensorRole::KPOOL_TAIL,
                     torch::zeros({3, 2, 8, 4}, torch::kBFloat16),
                     cache_group_id(BlockType::LINEAR),
                     /*sequence_scoped=*/true};
  std::string error;
  ASSERT_TRUE(describe_cache_tensor(context, &tail, &error)) << error;
  const auto& descriptor = *tail.shard_descriptor;
  EXPECT_EQ(descriptor.kind, LogicalShardKind::REPLICATED);
  EXPECT_EQ(descriptor.resource_scope, CacheResourceScope::SEQUENCE);
  ASSERT_EQ(descriptor.spans.size(), 1U);
  EXPECT_EQ(descriptor.spans[0].owner_tp_rank, 0);
  EXPECT_EQ(descriptor.spans[0].bytes_per_region, 2U * 8U * 4U * 2U);
}

TEST(KVShardLayoutTest, MapsTokensAndSlots) {
  const int64_t dcp4_lengths[] = {128, 128, 1, 0};
  for (int32_t rank = 0; rank < 4; ++rank) {
    EXPECT_EQ(KVShardLayout(128, 4, rank).local_token_count(257),
              dcp4_lengths[rank]);
  }
  EXPECT_EQ(KVShardLayout(128, 2, 0).local_token_count(300), 172);
  EXPECT_EQ(KVShardLayout(128, 2, 1).local_token_count(300), 128);

  const torch::Tensor slots =
      torch::tensor({-1, 0, 127, 128, 255, 256}, torch::kInt32);
  EXPECT_TRUE(torch::equal(
      layer::localize_kv_shard_slots(slots, KVShardLayout(128, 2, 0)),
      torch::tensor({-1, 0, 127, -1, -1, 128}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(
      layer::localize_kv_shard_slots(slots, KVShardLayout(128, 2, 1)),
      torch::tensor({-1, -1, -1, 0, 127, -1}, torch::kInt32)));
  EXPECT_EQ(layer::localize_kv_shard_slots(torch::empty({0}),
                                           KVShardLayout(128, 2, 0))
                .numel(),
            0);
  EXPECT_FALSE(
      layer::localize_kv_shard_slots(torch::Tensor(), KVShardLayout(128, 2, 0))
          .defined());
}

TEST(CacheLayoutBuilderTest, DescribesHeterogeneousKvShapes) {
  CacheTensorLayoutContext context;
  const KVCacheShape shape(KVCacheShapeDimensions{
      .key_cache_shape = {4, 4},
      .grouped_cache_layout = true,
  });
  apply_cache_shape_layout(shape, &context);
  context.block_token_capacity = 128;
  context.kv_head_count = 1;
  context.index_block_capacity = 4;
  for (const int64_t rows : {256, 8}) {
    KVCacheTensor tensor{KVCacheTensorRole::KEY,
                         torch::zeros({4, rows, 1, 8}),
                         cache_group_id(BlockType::KV)};
    std::string error;
    ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
    EXPECT_EQ(effective_block_token_capacity(context, tensor), rows);
    ASSERT_TRUE(tensor.shard_descriptor.has_value());
    ASSERT_EQ(tensor.shard_descriptor->spans.size(), 1U);
    EXPECT_EQ(tensor.shard_descriptor->spans[0].repeat_count,
              static_cast<uint64_t>(rows));
  }
  KVCacheTensor index{KVCacheTensorRole::INDEX,
                      torch::zeros({4, 32, 1, 8}),
                      cache_group_id(BlockType::KV)};
  std::string error;
  ASSERT_TRUE(describe_cache_tensor(context, &index, &error)) << error;
  EXPECT_EQ(effective_block_token_capacity(context, index), 32);
  EXPECT_EQ(index.shard_descriptor->spans[0].repeat_count, 32U);
  KVCacheTensor window{KVCacheTensorRole::SWA,
                       torch::zeros({4, 64, 1, 8}),
                       cache_group_id(BlockType::SWA)};
  EXPECT_EQ(effective_block_token_capacity(context, window), 64);
}

TEST(CacheLayoutBuilderTest, DescribesHeadMajorGroupedShapes) {
  CacheTensorLayoutContext context;
  context.has_grouped_cache_layout = true;
  context.head_major_layout = true;
  context.block_token_capacity = 128;
  context.kv_head_count = 1;
  KVCacheTensor tensor{KVCacheTensorRole::KEY,
                       torch::zeros({4, 1, 32, 8}),
                       cache_group_id(BlockType::KV)};
  std::string error;
  ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
  EXPECT_EQ(effective_block_token_capacity(context, tensor), 32);
  ASSERT_TRUE(tensor.shard_descriptor.has_value());
  EXPECT_EQ(tensor.shard_descriptor->spans[0].repeat_count, 32U);
  KVCacheTensor scale{KVCacheTensorRole::INDEX_SCALE,
                      torch::zeros({4, 32, 1}),
                      cache_group_id(BlockType::KV)};
  EXPECT_EQ(effective_block_token_capacity(context, scale), 32);
}

TEST(CacheLayoutBuilderTest, PreservesUniformProducerValidation) {
  CacheTensorLayoutContext context;
  context.block_token_capacity = 16;
  context.kv_head_count = 1;
  KVCacheTensor uniform{KVCacheTensorRole::KEY,
                        torch::zeros({4, 16, 1, 8}),
                        cache_group_id(BlockType::KV)};
  std::string error;
  ASSERT_TRUE(describe_cache_tensor(context, &uniform, &error)) << error;
  KVCacheTensor diverging{KVCacheTensorRole::KEY,
                          torch::zeros({4, 32, 1, 8}),
                          cache_group_id(BlockType::KV)};
  EXPECT_FALSE(describe_cache_tensor(context, &diverging, &error));
  EXPECT_NE(error.find("token capacity differs"), std::string::npos);
  KVCacheTensor malformed{
      KVCacheTensorRole::KEY, torch::zeros({4}), cache_group_id(BlockType::KV)};
  EXPECT_FALSE(describe_cache_tensor(context, &malformed, &error));
}

TEST(CacheLayoutBuilderTest, PreservesMlaPhysicalLayout) {
  CacheTensorLayoutContext context;
  context.block_token_capacity = 16;
  context.enable_mla = true;
  for (const int64_t width : {32, 4}) {
    KVCacheTensor tensor{KVCacheTensorRole::KEY,
                         torch::zeros({4, width, 16, 16}),
                         cache_group_id(BlockType::KV)};
    std::string error;
    ASSERT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
    ASSERT_TRUE(tensor.shard_descriptor.has_value());
    EXPECT_EQ(tensor.shard_descriptor->kind, LogicalShardKind::REPLICATED);
    EXPECT_EQ(tensor.shard_descriptor->spans[0].bytes_per_region,
              static_cast<uint64_t>(tensor.tensor[0].nbytes()));
  }
}

TEST(CacheLayoutBuilderTest, PrefillLayerwiseHeterogeneousKdaAndDsaLifecycle) {
  constexpr int32_t kWorldSize = 2;
  constexpr int32_t kBlockSize = 2;
  constexpr int64_t kBlocks = 3;
  constexpr int64_t kLinearSlots = 4;
  constexpr int64_t kLayers = 8;
  const KVCacheShape shape(KVCacheShapeDimensions{
      .key_cache_shape = {kBlocks, kBlockSize, 1, 8},
      .index_cache_shape = {kBlocks, kBlockSize, 1, 4},
      .conv_cache_shape = {kLinearSlots, 3, 4},
      .ssm_cache_shape = {kLinearSlots, 2, 2, 2},
      .kpool_tail_shape = {kLinearSlots, 2, 2, 4},
  });
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kBFloat16)
      .ssm_dtype(torch::kFloat32)
      .num_layers(kLayers)
      .full_attention_interval(4)
      .enable_linear_attention(true)
      .enable_lighting_indexer(true);

  HostPoolProcessGroup::Exchange exchange(kWorldSize);
  std::array<std::vector<KVCache>, kWorldSize> caches;
  std::array<std::unique_ptr<HostPoolProcessGroup>, kWorldSize> groups;
  std::array<std::future<std::unique_ptr<PrefillLayerwiseKVCache>>, kWorldSize>
      allocations;
  std::array<std::unique_ptr<PrefillLayerwiseKVCache>, kWorldSize> owners;
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    groups[rank] = std::make_unique<HostPoolProcessGroup>(rank, exchange);
    allocations[rank] = std::async(std::launch::async, [&, rank] {
      return std::make_unique<PrefillLayerwiseKVCache>(
          shape,
          options,
          /*reuse_window=*/1,
          /*host_memory_bytes=*/0,
          caches[rank],
          groups[rank].get(),
          /*kv_split_size=*/1,
          /*kv_split_rank=*/0,
          /*enable_host_restore=*/true);
    });
  }
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    owners[rank] = allocations[rank].get();
    EXPECT_EQ(owners[rank]->owns_host_pool_restore(), rank == 0);
    if (rank > 0) {
      // KDA Host mirrors are per-rank private; DSA Host pools share memfd.
      EXPECT_NE(owners[0]->host_caches()[0].get_conv_cache().data_ptr(),
                owners[rank]->host_caches()[0].get_conv_cache().data_ptr());
    }
  }
  owners[0]->host_caches()[0].get_conv_cache()[3].fill_(123.0f);
  EXPECT_TRUE(
      owners[1]->host_caches()[0].get_conv_cache()[3].eq(0).all().item<bool>());
  owners[0]->host_caches()[0].get_conv_cache()[3].zero_();
  owners[0]->host_caches()[3].get_k_cache()[2].fill_(321.0f);
  EXPECT_TRUE(owners[1]
                  ->host_caches()[3]
                  .get_k_cache()[2]
                  .eq(321.0f)
                  .all()
                  .item<bool>());
  owners[0]->host_caches()[3].get_k_cache()[2].zero_();
  owners[0]->host_caches()[7].get_kpool_tail()[3].fill_(654.0f);
  EXPECT_TRUE(owners[1]
                  ->host_caches()[7]
                  .get_kpool_tail()[3]
                  .eq(654.0f)
                  .all()
                  .item<bool>());
  owners[0]->host_caches()[7].get_kpool_tail()[3].zero_();

  const auto run_batch = [&](const ModelInputParams& params,
                             auto&& per_layer_fn) {
    std::array<std::future<void>, kWorldSize> workers;
    for (int32_t rank = 0; rank < kWorldSize; ++rank) {
      workers[rank] = std::async(std::launch::async, [&, rank] {
        ASSERT_TRUE(owners[rank]->begin(params, kBlockSize, nullptr));
        for (int64_t layer = 0; layer < kLayers; ++layer) {
          ASSERT_TRUE(owners[rank]->synchronize_layer(layer));
          per_layer_fn(rank, layer);
        }
        ASSERT_TRUE(owners[rank]->finish());
      });
    }
    for (auto& worker : workers) {
      worker.get();
    }
  };

  // Seed dirty KPool tail on Device buffers before cold batch and verify reset.
  caches[0][3].get_kpool_tail()[1].fill_(99.0f);
  caches[1][3].get_kpool_tail()[1].fill_(99.0f);

  // Batch 1: cold slot 1 on blocks [0, 1].
  ModelInputParams cold_params;
  cold_params.meta.batch_id = 1;
  cold_params.meta.batch_forward_type = BatchForwardType::PREFILL;
  cold_params.attention.host.block_tables =
      torch::tensor({{0, 1}}, torch::kInt32);
  cold_params.attention.host.kv_seq_lens = {4};
  cold_params.attention.host.q_seq_lens = {4};
  cold_params.embedding.linear_state_ids = {1};
  cold_params.embedding.linear_state_read_ids = {1};
  cold_params.linear_state_validity_mask = {0};
  run_batch(cold_params, [&](int32_t rank, int64_t layer) {
    const KVCache& cache = caches[rank][static_cast<size_t>(layer)];
    if (layer == 3 || layer == 7) {
      EXPECT_TRUE(
          cache.get_kpool_tail()[1].select(0, 0).eq(0).all().item<bool>());
#if defined(USE_NPU)
      EXPECT_TRUE(cache.get_kpool_tail()[1]
                      .select(0, 1)
                      .eq(-std::numeric_limits<float>::infinity())
                      .all()
                      .item<bool>());
#else
      EXPECT_TRUE(
          cache.get_kpool_tail()[1].select(0, 1).eq(0).all().item<bool>());
#endif
      cache.get_k_cache()[0].fill_(static_cast<float>(20 + layer));
      cache.get_k_cache()[1].fill_(static_cast<float>(30 + layer));
      cache.get_kpool_tail()[1].fill_(static_cast<float>(40 + layer));
    } else {
      const float val = static_cast<float>(100 * (rank + 1) + layer);
      cache.get_conv_cache()[1].fill_(val);
      cache.get_ssm_cache()[1].fill_(val + 0.5f);
    }
  });
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    for (int64_t layer : {0, 1, 2, 4, 5, 6}) {
      const float expected = static_cast<float>(100 * (rank + 1) + layer);
      EXPECT_TRUE(owners[rank]
                      ->host_caches()[static_cast<size_t>(layer)]
                      .get_conv_cache()[1]
                      .eq(expected)
                      .all()
                      .item<bool>());
      EXPECT_TRUE(owners[rank]
                      ->host_caches()[static_cast<size_t>(layer)]
                      .get_ssm_cache()[1]
                      .eq(expected + 0.5f)
                      .all()
                      .item<bool>());
    }
    EXPECT_TRUE(owners[rank]
                    ->host_caches()[7]
                    .get_k_cache()[1]
                    .eq(37)
                    .all()
                    .item<bool>());
    EXPECT_TRUE(owners[rank]
                    ->host_caches()[7]
                    .get_kpool_tail()[1]
                    .eq(47)
                    .all()
                    .item<bool>());
  }

  // Batch 2: warm continuation on slot 1 reading block 1, writing block 2.
  ModelInputParams warm_params;
  warm_params.meta.batch_id = 2;
  warm_params.meta.batch_forward_type = BatchForwardType::PREFILL;
  warm_params.attention.host.block_tables =
      torch::tensor({{0, 1, 2}}, torch::kInt32);
  warm_params.attention.host.kv_seq_lens = {6};
  warm_params.attention.host.q_seq_lens = {2};
  warm_params.embedding.linear_state_ids = {1};
  warm_params.embedding.linear_state_read_ids = {1};
  warm_params.linear_state_validity_mask = {1};
  run_batch(warm_params, [&](int32_t rank, int64_t layer) {
    const KVCache& cache = caches[rank][static_cast<size_t>(layer)];
    if (layer == 3 || layer == 7) {
      EXPECT_TRUE(cache.get_k_cache()[1].eq(30 + layer).all().item<bool>());
      EXPECT_TRUE(cache.get_kpool_tail()[1].eq(40 + layer).all().item<bool>());
    } else {
      const float expected = static_cast<float>(100 * (rank + 1) + layer);
      EXPECT_TRUE(cache.get_conv_cache()[1].eq(expected).all().item<bool>());
      EXPECT_TRUE(
          cache.get_ssm_cache()[1].eq(expected + 0.5f).all().item<bool>());
    }
  });

  // Batch 3: canonical H2H restore of KV block 1 + LINEAR slot 2 must reset
  // KPOOL_TAIL on slot 2 while letting all ranks load private KDA state.
  std::vector<BlockTransferInfo> transfers;
  transfers.reserve(2);
  BlockTransferInfo kv_info(/*src_block_id=*/0, /*dst_block_id=*/1);
  kv_info.block_type = BlockType::KV;
  kv_info.transfer_type = TransferType::H2D;
  transfers.emplace_back(std::move(kv_info));
  BlockTransferInfo linear_info(/*src_block_id=*/0, /*dst_block_id=*/2);
  linear_info.block_type = BlockType::LINEAR;
  linear_info.transfer_type = TransferType::H2D;
  transfers.emplace_back(std::move(linear_info));
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    owners[rank]->register_host_restore(/*batch_id=*/3, transfers);
    for (int64_t layer = 0; layer < kLayers; ++layer) {
      if (layer != 3 && layer != 7) {
        const float restored = static_cast<float>(500 * (rank + 1) + layer);
        owners[rank]
            ->host_caches()[static_cast<size_t>(layer)]
            .get_conv_cache()[2]
            .fill_(restored);
        owners[rank]
            ->host_caches()[static_cast<size_t>(layer)]
            .get_ssm_cache()[2]
            .fill_(restored + 0.25f);
      }
      owners[rank]->publish_host_restore_layer(/*batch_id=*/3, layer);
    }
    owners[rank]->host_caches()[7].get_k_cache()[1].fill_(88.0f);
    owners[rank]->host_caches()[7].get_kpool_tail()[2].fill_(77.0f);
  }
  caches[0][3].get_kpool_tail()[2].fill_(66.0f);
  caches[1][3].get_kpool_tail()[2].fill_(66.0f);

  ModelInputParams restore_params;
  restore_params.meta.batch_id = 3;
  restore_params.meta.batch_forward_type = BatchForwardType::PREFILL;
  restore_params.attention.host.block_tables =
      torch::tensor({{0, 1, 2}}, torch::kInt32);
  restore_params.attention.host.kv_seq_lens = {6};
  restore_params.attention.host.q_seq_lens = {2};
  restore_params.embedding.linear_state_ids = {2};
  restore_params.embedding.linear_state_read_ids = {2};
  restore_params.linear_state_validity_mask = {1};
  run_batch(restore_params, [&](int32_t rank, int64_t layer) {
    const KVCache& cache = caches[rank][static_cast<size_t>(layer)];
    if (layer == 3 || layer == 7) {
      EXPECT_TRUE(
          cache.get_kpool_tail()[2].select(0, 0).eq(0).all().item<bool>());
#if defined(USE_NPU)
      EXPECT_TRUE(cache.get_kpool_tail()[2]
                      .select(0, 1)
                      .eq(-std::numeric_limits<float>::infinity())
                      .all()
                      .item<bool>());
#else
      EXPECT_TRUE(
          cache.get_kpool_tail()[2].select(0, 1).eq(0).all().item<bool>());
#endif
      if (layer == 7) {
        EXPECT_TRUE(cache.get_k_cache()[1].eq(88.0f).all().item<bool>());
      }
    } else {
      const float expected = static_cast<float>(500 * (rank + 1) + layer);
      EXPECT_TRUE(cache.get_conv_cache()[2].eq(expected).all().item<bool>());
      EXPECT_TRUE(
          cache.get_ssm_cache()[2].eq(expected + 0.25f).all().item<bool>());
    }
    if (layer == kLayers - 1) {
      // Register the next restore after this batch loaded the same slot,
      // but before finish acknowledges this batch's reset.
      owners[rank]->register_host_restore(/*batch_id=*/4, {transfers.back()});
    }
  });
  for (auto& owner : owners) {
    owner->complete_host_restore(/*batch_id=*/4);
  }

  // A read-only hit needs a cold tail because LINEAR restore omits KPOOL_TAIL.
  for (int64_t layer : {3, 7}) {
    owners[0]->host_caches()[layer].get_kpool_tail()[2].fill_(91.0f);
  }
  restore_params.meta.batch_id = 5;
  restore_params.embedding.linear_state_ids = {3};
  run_batch(restore_params, [&](int32_t rank, int64_t layer) {
    if (layer == 3 || layer == 7) {
      EXPECT_TRUE(caches[rank][layer]
                      .get_kpool_tail()[2]
                      .select(0, 0)
                      .eq(0)
                      .all()
                      .item<bool>());
    }
  });

  // A read-only hit leaves the source's reset pending for its next reader.
  restore_params.meta.batch_id = 6;
  restore_params.embedding.linear_state_ids = {2};
  run_batch(restore_params, [&](int32_t rank, int64_t layer) {
    if (layer == 3 || layer == 7) {
      auto tail = caches[rank][layer].get_kpool_tail()[2];
      EXPECT_TRUE(tail.select(0, 0).eq(0).all().item<bool>());
      tail.fill_(52.0f);
    }
  });

  // A successful consumer clears the observed reset even if its batch ID
  // differs from the restore batch. A continuation loads the new tail.
  restore_params.meta.batch_id = 7;
  run_batch(restore_params, [&](int32_t rank, int64_t layer) {
    if (layer == 3 || layer == 7) {
      EXPECT_TRUE(
          caches[rank][layer].get_kpool_tail()[2].eq(52).all().item<bool>());
    }
  });
}

TEST(CacheLayoutBuilderTest, PublishHostRestoreLayerRejectsOutOfRangeLayer) {
  EXPECT_DEATH(
      {
        constexpr int64_t kLayers = 2;
        const KVCacheShape shape(KVCacheShapeDimensions{
            .key_cache_shape = {2, 2, 1, 8},
            .index_cache_shape = {2, 2, 1, 4},
            .conv_cache_shape = {2, 3, 4},
            .ssm_cache_shape = {2, 2, 2, 2},
            .kpool_tail_shape = {2, 2, 2, 4},
        });
        KVCacheCreateOptions options;
        options.device(torch::Device(torch::kCPU))
            .dtype(torch::kBFloat16)
            .ssm_dtype(torch::kFloat32)
            .num_layers(kLayers)
            .full_attention_interval(2)
            .enable_linear_attention(true)
            .enable_lighting_indexer(true);
        std::vector<KVCache> caches;
        PrefillLayerwiseKVCache owner(shape,
                                      options,
                                      /*reuse_window=*/1,
                                      /*host_memory_bytes=*/0,
                                      caches,
                                      /*host_group=*/nullptr,
                                      /*kv_split_size=*/1,
                                      /*kv_split_rank=*/0,
                                      /*enable_host_restore=*/true);
        owner.publish_host_restore_layer(/*batch_id=*/1, /*layer=*/kLayers);
      },
      "Check failed: layer < layers_");
}

}  // namespace

TEST(CacheLayoutBuilderTest,
     PrefillLayerwiseForwardContextRotatesLayerSlotsAndRoundTrips) {
  // L=4, W=3 has L % W = 1 != 0, so consecutive batches rotate across all 3
  // physical slots. Use an FSFS index mask to verify non-uniform index layers
  // rotate safely onto every full slot.
  constexpr int64_t kLayers = 4;
  constexpr int32_t kReuseWindow = 3;
  KVCacheShapeDimensions dimensions;
  for (int64_t dim : {4, 4, 1, 8}) {
    dimensions.key_cache_shape.emplace_back(dim);
    dimensions.value_cache_shape.emplace_back(dim);
  }
  for (int64_t dim : {4, 4, 1, 4}) {
    dimensions.index_cache_shape.emplace_back(dim);
  }
  for (int64_t dim : {4, 4, 1, 1}) {
    dimensions.index_cache_scale_shape.emplace_back(dim);
  }
  const KVCacheShape shape(std::move(dimensions));
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .num_layers(kLayers)
      .enable_lighting_indexer(true)
      .enable_indexer_cache_quant(true)
      .indexer_cache_enabled_layers({true, false, true, false});

  std::vector<KVCache> caches;
  PrefillLayerwiseKVCache offload(shape,
                                  options,
                                  kReuseWindow,
                                  /*host_memory_bytes=*/0,
                                  caches);
  ASSERT_EQ(offload.slot_caches().size(), 3U);
  // Every full slot allocates index+scale because gcd(4, 3) == 1 lets every
  // indexer layer visit all 3 slots across batches.
  for (size_t slot = 0; slot < offload.slot_caches().size(); ++slot) {
    EXPECT_TRUE(offload.slot_caches()[slot].get_index_cache().defined());
    EXPECT_TRUE(
        offload.slot_caches()[slot].get_indexer_cache_scale().has_value());
  }

  // Round 1 (cursor = 0): layer_slots = {0, 1, 2, 0}. Write blocks {1, 2}.
  auto ctx1 = offload.submit(
      /*read_blocks=*/{}, /*write_blocks=*/{1, 2}, /*compute_stream=*/nullptr);
  ASSERT_NE(ctx1, nullptr);
  EXPECT_EQ(ctx1->layer_slots(), (std::vector<int32_t>{0, 1, 2, 0}));
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    ASSERT_TRUE(ctx1->synchronize_layer(layer));
    KVCache lc = offload.layer_cache(*ctx1, layer);
    EXPECT_EQ(lc.get_index_cache().defined(), layer % 2 == 0);
    EXPECT_EQ(lc.get_k_cache().data_ptr(),
              offload.slot_caches()[ctx1->layer_slots()[layer]]
                  .get_k_cache()
                  .data_ptr());
    for (const KVCacheTensor& tensor : lc.get_cache_tensors()) {
      tensor.tensor[1].fill_(static_cast<float>(layer + 10));
      tensor.tensor[2].fill_(static_cast<float>(layer + 20));
    }
  }
  ASSERT_TRUE(ctx1->finish());

  // Rejected preparation must NOT advance the slot cursor.
  EXPECT_EQ(offload.submit({99}, {}, /*compute_stream=*/nullptr), nullptr);
  {
    ModelInputParams params;
    params.meta.batch_forward_type = BatchForwardType::PREFILL;
    params.attention.host.block_tables = torch::tensor({{1}}, torch::kInt32);
    params.attention.host.kv_seq_lens = {4};
    params.attention.host.q_seq_lens = {2};
    PreparationProcessGroup reject_group(/*rank=*/1,
                                         /*world_size=*/2,
                                         /*peer_prepared=*/false);
    EXPECT_FALSE(offload
                     .submit(params,
                             /*block_size=*/4,
                             /*compute_stream=*/nullptr,
                             /*expect_push=*/false,
                             &reject_group)
                     .has_value());
  }

  // Round 2 (cursor = 1): layer_slots = {1, 2, 0, 1}. Read {1, 2}, write {2}.
  auto ctx2 = offload.submit(
      /*read_blocks=*/{1, 2}, /*write_blocks=*/{2}, /*compute_stream=*/nullptr);
  ASSERT_NE(ctx2, nullptr);
  EXPECT_EQ(ctx2->layer_slots(), (std::vector<int32_t>{1, 2, 0, 1}));
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    ASSERT_TRUE(ctx2->synchronize_layer(layer));
    KVCache lc = offload.layer_cache(*ctx2, layer);
    EXPECT_EQ(lc.get_index_cache().defined(), layer % 2 == 0);
    EXPECT_EQ(lc.get_k_cache().data_ptr(),
              offload.slot_caches()[ctx2->layer_slots()[layer]]
                  .get_k_cache()
                  .data_ptr());
    for (const KVCacheTensor& tensor : lc.get_cache_tensors()) {
      EXPECT_TRUE(tensor.tensor[1].eq(layer + 10).all().item<bool>());
      EXPECT_TRUE(tensor.tensor[2].eq(layer + 20).all().item<bool>());
      tensor.tensor[2].slice(0, 2).fill_(static_cast<float>(layer + 30));
    }
  }
  ASSERT_TRUE(ctx2->finish());

  // Round 3 (cursor = 2): layer_slots = {2, 0, 1, 2}. Verify roundtrip.
  auto ctx3 = offload.submit(
      /*read_blocks=*/{1, 2}, /*write_blocks=*/{}, /*compute_stream=*/nullptr);
  ASSERT_NE(ctx3, nullptr);
  EXPECT_EQ(ctx3->layer_slots(), (std::vector<int32_t>{2, 0, 1, 2}));
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    ASSERT_TRUE(ctx3->synchronize_layer(layer));
    KVCache lc = offload.layer_cache(*ctx3, layer);
    for (const KVCacheTensor& tensor : lc.get_cache_tensors()) {
      EXPECT_TRUE(tensor.tensor[1].eq(layer + 10).all().item<bool>());
      EXPECT_TRUE(
          tensor.tensor[2].slice(0, 0, 2).eq(layer + 20).all().item<bool>());
      EXPECT_TRUE(
          tensor.tensor[2].slice(0, 2).eq(layer + 30).all().item<bool>());
    }
  }
  ASSERT_TRUE(ctx3->finish());

  // Round 4 (cursor wraps to 0): layer_slots = {0, 1, 2, 0}.
  auto ctx4 = offload.submit(
      /*read_blocks=*/{1, 2}, /*write_blocks=*/{}, /*compute_stream=*/nullptr);
  ASSERT_NE(ctx4, nullptr);
  EXPECT_EQ(ctx4->layer_slots(), (std::vector<int32_t>{0, 1, 2, 0}));
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    ASSERT_TRUE(ctx4->synchronize_layer(layer));
  }
  ASSERT_TRUE(ctx4->finish());
}

TEST(CacheLayoutBuilderTest,
     PrefillLayerwiseForwardContextIsolatesPushCompletion) {
  constexpr int64_t kLayers = 4;
  constexpr int32_t kReuseWindow = 3;
  KVCacheShapeDimensions dimensions;
  dimensions.key_cache_shape = {2, 2, 1, 4};
  const KVCacheShape shape(std::move(dimensions));
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .num_layers(kLayers);
  std::vector<KVCache> caches;
  PrefillLayerwiseKVCache offload(shape,
                                  options,
                                  kReuseWindow,
                                  /*host_memory_bytes=*/0,
                                  caches);

  // Batch 1 finishes cleanly with its own PUSH completion notifications.
  const std::vector<int64_t> read_blocks{0};
  const std::vector<int64_t> no_writes{};
  auto ctx1 = offload.submit(read_blocks,
                             no_writes,
                             /*compute_stream=*/nullptr,
                             /*expect_push=*/true);
  ASSERT_NE(ctx1, nullptr);
  EXPECT_EQ(ctx1->layer_slots(), (std::vector<int32_t>{0, 1, 2, 0}));
  for (int64_t layer = 0; layer < kReuseWindow; ++layer) {
    ASSERT_TRUE(ctx1->synchronize_layer(layer));
  }
  ctx1->notify_push_completion(0, true);
  ASSERT_TRUE(ctx1->synchronize_layer(3));
  ctx1->notify_push_completion(std::nullopt, true);
  ASSERT_TRUE(ctx1->finish());

  // Batch 2 awaits its own PUSH completion; stale notifications sent to ctx1
  // must NOT unblock ctx2.
  auto ctx2 = offload.submit(read_blocks,
                             no_writes,
                             /*compute_stream=*/nullptr,
                             /*expect_push=*/true);
  ASSERT_NE(ctx2, nullptr);
  EXPECT_EQ(ctx2->layer_slots(), (std::vector<int32_t>{1, 2, 0, 1}));
  for (int64_t layer = 0; layer < kReuseWindow; ++layer) {
    ASSERT_TRUE(ctx2->synchronize_layer(layer));
  }
  auto wait_layer3 = std::async(std::launch::async,
                                [&] { return ctx2->synchronize_layer(3); });
  EXPECT_EQ(wait_layer3.wait_for(std::chrono::milliseconds(80)),
            std::future_status::timeout);
  // Stale notifications targeting ctx1 must not release ctx2.
  ctx1->notify_push_completion(0, true);
  ctx1->notify_push_completion(std::nullopt, true);
  EXPECT_EQ(wait_layer3.wait_for(std::chrono::milliseconds(80)),
            std::future_status::timeout);
  // Notifying ctx2 releases layer 3 and then finish().
  ctx2->notify_push_completion(0, true);
  ASSERT_TRUE(wait_layer3.get());
  auto wait_finish =
      std::async(std::launch::async, [&] { return ctx2->finish(); });
  EXPECT_EQ(wait_finish.wait_for(std::chrono::milliseconds(80)),
            std::future_status::timeout);
  ctx2->notify_push_completion(std::nullopt, true);
  ASSERT_TRUE(wait_finish.get());
}

namespace {

class InstrumentedCpuBatchMemcpy final : public BatchMemcpy {
 public:
  using Hook = std::function<void(int32_t call_index,
                                  const std::vector<torch::Tensor>& src,
                                  const std::vector<torch::Tensor>& dst)>;

  struct State {
    std::mutex mutex;
    std::condition_variable cv;
    int32_t h2d_calls = 0;
    int32_t d2h_calls = 0;
    Hook on_h2d_before;
    Hook on_d2h_before;

    bool wait_h2d_count(int32_t target, int32_t timeout_ms = 5000) {
      std::unique_lock<std::mutex> lock(mutex);
      return cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] {
        return h2d_calls >= target;
      });
    }

    bool wait_d2h_count(int32_t target, int32_t timeout_ms = 5000) {
      std::unique_lock<std::mutex> lock(mutex);
      return cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] {
        return d2h_calls >= target;
      });
    }

    int32_t current_h2d() {
      std::lock_guard<std::mutex> lock(mutex);
      return h2d_calls;
    }
  };

  explicit InstrumentedCpuBatchMemcpy(std::shared_ptr<State> state)
      : state_(std::move(state)) {}

  void init(int32_t /*device_id*/) override {}

  bool submit_h2d(const std::vector<torch::Tensor>& src_tensors,
                  const std::vector<torch::Tensor>& dst_tensors,
                  Stream* /*stream*/) override {
    int32_t call_index = 0;
    Hook before;
    {
      std::lock_guard<std::mutex> lock(state_->mutex);
      call_index = state_->h2d_calls;
      before = state_->on_h2d_before;
    }
    if (before) {
      before(call_index, src_tensors, dst_tensors);
    }
    for (size_t i = 0; i < src_tensors.size(); ++i) {
      dst_tensors[i].copy_(src_tensors[i]);
    }
    {
      std::lock_guard<std::mutex> lock(state_->mutex);
      ++state_->h2d_calls;
    }
    state_->cv.notify_all();
    return true;
  }

  bool copy_d2h(const std::vector<torch::Tensor>& src_tensors,
                const std::vector<torch::Tensor>& dst_tensors,
                Stream* /*stream*/) override {
    int32_t call_index = 0;
    Hook before;
    {
      std::lock_guard<std::mutex> lock(state_->mutex);
      call_index = state_->d2h_calls;
      before = state_->on_d2h_before;
    }
    if (before) {
      before(call_index, src_tensors, dst_tensors);
    }
    for (size_t i = 0; i < src_tensors.size(); ++i) {
      dst_tensors[i].copy_(src_tensors[i]);
    }
    {
      std::lock_guard<std::mutex> lock(state_->mutex);
      ++state_->d2h_calls;
    }
    state_->cv.notify_all();
    return true;
  }

 private:
  std::shared_ptr<State> state_;
};

void run_cross_batch_early_h2d_overlap_case(int64_t layers,
                                            int32_t reuse_window) {
  KVCacheShapeDimensions dimensions;
  dimensions.key_cache_shape = {4, 2, 1, 4};
  dimensions.value_cache_shape = {4, 2, 1, 4};
  const KVCacheShape shape(std::move(dimensions));
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .num_layers(layers);
  auto memcpy_state = std::make_shared<InstrumentedCpuBatchMemcpy::State>();
  std::vector<KVCache> caches;
  PrefillLayerwiseKVCache offload(
      shape,
      options,
      reuse_window,
      /*host_memory_bytes=*/0,
      caches,
      /*host_group=*/nullptr,
      /*kv_split_size=*/1,
      /*kv_split_rank=*/0,
      /*enable_host_restore=*/false,
      std::make_unique<InstrumentedCpuBatchMemcpy>(memcpy_state));

  for (int64_t layer = 0; layer < layers; ++layer) {
    for (const KVCacheTensor& tensor :
         offload.host_caches()[layer].get_cache_tensors()) {
      tensor.tensor[0].fill_(static_cast<float>(layer * 100 + 1));
      tensor.tensor[1].fill_(static_cast<float>(layer * 100 + 2));
    }
  }

  // Batch N-1 reads block 0, writes block 2, with PUSH enabled.
  auto ctx1 = offload.submit(/*read_blocks=*/std::vector<int64_t>{0},
                             /*write_blocks=*/{2},
                             /*compute_stream=*/nullptr,
                             /*expect_push=*/true);
  ASSERT_NE(ctx1, nullptr);

  // Advance N-1 through layers 0, 1, 2.
  ASSERT_TRUE(ctx1->synchronize_layer(0));
  for (const KVCacheTensor& tensor :
       offload.layer_cache(*ctx1, 0).get_cache_tensors()) {
    EXPECT_TRUE(tensor.tensor[0].eq(1.0f).all().item<bool>());
    tensor.tensor[2].fill_(500.0f);
  }
  ASSERT_TRUE(ctx1->synchronize_layer(1));
  ctx1->notify_push_completion(0, true);
  for (const KVCacheTensor& tensor :
       offload.layer_cache(*ctx1, 1).get_cache_tensors()) {
    EXPECT_TRUE(tensor.tensor[0].eq(101.0f).all().item<bool>());
    tensor.tensor[2].fill_(501.0f);
  }
  ASSERT_TRUE(ctx1->synchronize_layer(2));
  for (const KVCacheTensor& tensor :
       offload.layer_cache(*ctx1, 2).get_cache_tensors()) {
    EXPECT_TRUE(tensor.tensor[0].eq(201.0f).all().item<bool>());
    tensor.tensor[2].fill_(502.0f);
  }

  // Submit batch N asynchronously WHILE N-1 is still in-flight!
  auto ctx2 = offload.submit_async(/*read_blocks=*/std::vector<int64_t>{1},
                                   /*write_blocks=*/{3},
                                   /*expect_push=*/false,
                                   /*batch_id=*/2);
  ASSERT_NE(ctx2, nullptr);
  if (layers == 4) {
    EXPECT_EQ(ctx1->layer_slots(), (std::vector<int32_t>{0, 1, 2, 0}));
    EXPECT_EQ(ctx2->layer_slots(), (std::vector<int32_t>{1, 2, 0, 1}));
  } else {
    EXPECT_EQ(ctx1->layer_slots(), (std::vector<int32_t>{0, 1, 2, 0, 1, 2}));
    EXPECT_EQ(ctx2->layer_slots(), (std::vector<int32_t>{0, 1, 2, 0, 1, 2}));
  }

  // Advance N-1 to layer 3 (triggers D2H of layer 2). N-1's layer 3 H2D must
  // complete with zero head-of-line deadlock from queued N.
  ASSERT_TRUE(ctx1->synchronize_layer(3));
  for (const KVCacheTensor& tensor :
       offload.layer_cache(*ctx1, 3).get_cache_tensors()) {
    EXPECT_TRUE(tensor.tensor[0].eq(301.0f).all().item<bool>());
    tensor.tensor[2].fill_(503.0f);
  }

  // Expected total H2D calls for N-1 alone: all `layers`.
  const int32_t ctx1_total_h2d = static_cast<int32_t>(layers);
  if (layers == 4) {
    // For L=4, W=3: ctx2 layer 0 uses slot 1, whose predecessor is (ctx1, 1).
    // Layer 1 D2H is done, but layer 1 PUSH has NOT been notified yet.
    ASSERT_TRUE(memcpy_state->wait_d2h_count(3));
    EXPECT_FALSE(memcpy_state->wait_h2d_count(ctx1_total_h2d + 1, 80));
    EXPECT_EQ(memcpy_state->current_h2d(), ctx1_total_h2d);

    // Notifying layer 1 PUSH unblocks ctx2's layer 0 H2D BEFORE ctx1->finish()!
    ctx1->notify_push_completion(1, true);
    ASSERT_TRUE(memcpy_state->wait_h2d_count(ctx1_total_h2d + 1, 2000));
  } else {
    // For L=6, W=3: notify layers 1 and 2 PUSH so ctx1 layers 4 and 5 H2Ds
    // complete, then advance ctx1 to layer 5 (triggers layer 4 D2H).
    ctx1->notify_push_completion(1, true);
    ctx1->notify_push_completion(2, true);
    ASSERT_TRUE(ctx1->synchronize_layer(4));
    for (const KVCacheTensor& tensor :
         offload.layer_cache(*ctx1, 4).get_cache_tensors()) {
      EXPECT_TRUE(tensor.tensor[0].eq(401.0f).all().item<bool>());
      tensor.tensor[2].fill_(504.0f);
    }
    ASSERT_TRUE(ctx1->synchronize_layer(5));
    for (const KVCacheTensor& tensor :
         offload.layer_cache(*ctx1, 5).get_cache_tensors()) {
      EXPECT_TRUE(tensor.tensor[0].eq(501.0f).all().item<bool>());
      tensor.tensor[2].fill_(505.0f);
    }
    // ctx2 layer 0 uses slot 0, whose predecessor is (ctx1, 3).
    // Layer 3 D2H is done, but layer 3 PUSH has NOT been notified yet.
    ASSERT_TRUE(memcpy_state->wait_d2h_count(5));
    EXPECT_FALSE(memcpy_state->wait_h2d_count(ctx1_total_h2d + 1, 80));
    EXPECT_EQ(memcpy_state->current_h2d(), ctx1_total_h2d);

    // Notifying layer 3 PUSH unblocks ctx2's layer 0 H2D BEFORE ctx1->finish()!
    ctx1->notify_push_completion(3, true);
    ASSERT_TRUE(memcpy_state->wait_h2d_count(ctx1_total_h2d + 1, 2000));
  }

  // Finish N-1 now.
  for (int64_t layer = 0; layer < layers; ++layer) {
    ctx1->notify_push_completion(layer, true);
  }
  ctx1->notify_push_completion(std::nullopt, true);
  ASSERT_TRUE(ctx1->finish());

  // Activate and run N; verify exact data integrity on all layers.
  ASSERT_TRUE(offload.activate(ctx2, /*compute_stream=*/nullptr));
  for (int64_t layer = 0; layer < layers; ++layer) {
    ASSERT_TRUE(ctx2->synchronize_layer(layer));
    for (const KVCacheTensor& tensor :
         offload.layer_cache(*ctx2, layer).get_cache_tensors()) {
      EXPECT_TRUE(tensor.tensor[1]
                      .eq(static_cast<float>(layer * 100 + 2))
                      .all()
                      .item<bool>());
      tensor.tensor[3].fill_(static_cast<float>(600 + layer));
    }
  }
  ASSERT_TRUE(ctx2->finish());

  // Verify HostPool contains exact writebacks from both N-1 and N.
  for (int64_t layer = 0; layer < layers; ++layer) {
    for (const KVCacheTensor& tensor :
         offload.host_caches()[layer].get_cache_tensors()) {
      EXPECT_TRUE(tensor.tensor[2]
                      .eq(static_cast<float>(500 + layer))
                      .all()
                      .item<bool>());
      EXPECT_TRUE(tensor.tensor[3]
                      .eq(static_cast<float>(600 + layer))
                      .all()
                      .item<bool>());
    }
  }
}

}  // namespace

TEST(CacheLayoutBuilderTest,
     PrefillCrossBatchEarlyH2DOverlapEvenAndOddRotation) {
  run_cross_batch_early_h2d_overlap_case(/*layers=*/6, /*reuse_window=*/3);
  run_cross_batch_early_h2d_overlap_case(/*layers=*/4, /*reuse_window=*/3);
}

TEST(CacheLayoutBuilderTest, PrefillChunkedPrefillRawOverlapSingleRank) {
  constexpr int64_t kLayers = 4;
  constexpr int32_t kReuseWindow = 3;
  KVCacheShapeDimensions dimensions;
  dimensions.key_cache_shape = {2, 2, 1, 4};
  const KVCacheShape shape(std::move(dimensions));
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .num_layers(kLayers);

  auto memcpy_state = std::make_shared<InstrumentedCpuBatchMemcpy::State>();
  std::promise<void> layer1_d2h_entered;
  std::promise<void> release_layer1_d2h;
  std::shared_future<void> release_future =
      release_layer1_d2h.get_future().share();
  memcpy_state->on_d2h_before = [&](int32_t call_index,
                                    const std::vector<torch::Tensor>& /*src*/,
                                    const std::vector<torch::Tensor>& /*dst*/) {
    if (call_index == 1) {
      layer1_d2h_entered.set_value();
      release_future.wait();
    }
  };

  std::vector<KVCache> caches;
  PrefillLayerwiseKVCache offload(
      shape,
      options,
      kReuseWindow,
      /*host_memory_bytes=*/0,
      caches,
      /*host_group=*/nullptr,
      /*kv_split_size=*/1,
      /*kv_split_rank=*/0,
      /*enable_host_restore=*/false,
      std::make_unique<InstrumentedCpuBatchMemcpy>(memcpy_state));

  // Seed HostPool block 0 with stale sentinel 999.
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    offload.host_caches()[layer].get_k_cache()[0].fill_(999.0f);
  }

  // Batch N-1 writes block 0 (chunk 1 of chunked prefill).
  auto ctx1 = offload.submit(/*read_blocks=*/std::vector<int64_t>{},
                             /*write_blocks=*/{0},
                             /*compute_stream=*/nullptr);
  ASSERT_NE(ctx1, nullptr);
  for (int64_t layer = 0; layer <= 1; ++layer) {
    ASSERT_TRUE(ctx1->synchronize_layer(layer));
    offload.layer_cache(*ctx1, layer)
        .get_k_cache()[0]
        .fill_(static_cast<float>(100 + layer));
  }

  // Submit chunk 2 (batch N) reading block 0 while N-1 is still in-flight!
  auto ctx2 = offload.submit_async(/*read_blocks=*/std::vector<int64_t>{0},
                                   /*write_blocks=*/{},
                                   /*expect_push=*/false,
                                   /*batch_id=*/2);
  ASSERT_NE(ctx2, nullptr);

  // Advance N-1 to layer 2 -> triggers layer 1 D2H which pauses at our hook.
  ASSERT_TRUE(ctx1->synchronize_layer(2));
  offload.layer_cache(*ctx1, 2).get_k_cache()[0].fill_(102.0f);
  ASSERT_EQ(layer1_d2h_entered.get_future().wait_for(std::chrono::seconds(5)),
            std::future_status::ready);

  // While N-1 layer 1 D2H is paused, N's layer 0 H2D (reusing slot 1) MUST
  // still be blocked (0 H2Ds executed so far).
  EXPECT_FALSE(memcpy_state->wait_h2d_count(1, 80));
  EXPECT_EQ(memcpy_state->current_h2d(), 0);

  // Release layer 1 D2H and finish N-1.
  release_layer1_d2h.set_value();
  ASSERT_TRUE(ctx1->synchronize_layer(3));
  offload.layer_cache(*ctx1, 3).get_k_cache()[0].fill_(103.0f);
  ASSERT_TRUE(ctx1->finish());

  // Activate and run N; every layer must observe N-1's fresh writes, never 999.
  ASSERT_TRUE(offload.activate(ctx2, /*compute_stream=*/nullptr));
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    ASSERT_TRUE(ctx2->synchronize_layer(layer));
    EXPECT_TRUE(offload.layer_cache(*ctx2, layer)
                    .get_k_cache()[0]
                    .eq(static_cast<float>(100 + layer))
                    .all()
                    .item<bool>());
  }
  ASSERT_TRUE(ctx2->finish());
}

TEST(CacheLayoutBuilderTest,
     PrefillChunkedPrefillRawOverlapTwoRankSharedHostPool) {
  constexpr int64_t kLayers = 4;
  constexpr int32_t kReuseWindow = 3;
  KVCacheShapeDimensions dimensions;
  dimensions.key_cache_shape = {2, 2, 1, 4};
  const KVCacheShape shape(std::move(dimensions));
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .num_layers(kLayers);

  HostPoolProcessGroup::Exchange exchange(/*world_size=*/2);
  HostPoolProcessGroup group0(0, exchange);
  HostPoolProcessGroup group1(1, exchange);

  auto state0 = std::make_shared<InstrumentedCpuBatchMemcpy::State>();
  auto state1 = std::make_shared<InstrumentedCpuBatchMemcpy::State>();
  std::promise<void> rank1_layer1_d2h_entered;
  std::promise<void> release_rank1_layer1_d2h;
  std::shared_future<void> release_future =
      release_rank1_layer1_d2h.get_future().share();
  // Rank 1 owns writes for odd layers (1, 3). Pause its very first D2H (layer
  // 1).
  state1->on_d2h_before = [&](int32_t call_index,
                              const std::vector<torch::Tensor>& /*src*/,
                              const std::vector<torch::Tensor>& /*dst*/) {
    if (call_index == 0) {
      rank1_layer1_d2h_entered.set_value();
      release_future.wait();
    }
  };

  std::array<std::vector<KVCache>, 2> caches;
  auto r0_setup = std::async(std::launch::async, [&] {
    return std::make_unique<PrefillLayerwiseKVCache>(
        shape,
        options,
        kReuseWindow,
        1024 * 1024,
        caches[0],
        &group0,
        /*kv_split_size=*/1,
        /*kv_split_rank=*/0,
        /*enable_host_restore=*/false,
        std::make_unique<InstrumentedCpuBatchMemcpy>(state0));
  });
  PrefillLayerwiseKVCache r1(
      shape,
      options,
      kReuseWindow,
      1024 * 1024,
      caches[1],
      &group1,
      /*kv_split_size=*/1,
      /*kv_split_rank=*/0,
      /*enable_host_restore=*/false,
      std::make_unique<InstrumentedCpuBatchMemcpy>(state1));
  auto r0_ptr = r0_setup.get();
  PrefillLayerwiseKVCache& r0 = *r0_ptr;

  // Seed shared HostPool block 0 with stale sentinel 777.
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    r0.host_caches()[layer].get_k_cache()[0].fill_(777.0f);
  }

  // Batch N-1 writes block 0 on both ranks.
  auto ctx1_r0_fut = std::async(std::launch::async, [&] {
    return r0.submit(std::vector<int64_t>{},
                     std::vector<int64_t>{0},
                     /*compute_stream=*/nullptr);
  });
  auto ctx1_r1 = r1.submit(std::vector<int64_t>{},
                           std::vector<int64_t>{0},
                           /*compute_stream=*/nullptr);
  auto ctx1_r0 = ctx1_r0_fut.get();
  ASSERT_NE(ctx1_r0, nullptr);
  ASSERT_NE(ctx1_r1, nullptr);

  // Run all layers of N-1 on rank 0 and finish N-1 on rank 0 (rank 0 writes
  // layers 0 and 2; layers 1 and 3 are owned by rank 1).
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    ASSERT_TRUE(ctx1_r0->synchronize_layer(layer));
    r0.layer_cache(*ctx1_r0, layer)
        .get_k_cache()[0]
        .fill_(static_cast<float>(200 + layer));
  }
  ASSERT_TRUE(ctx1_r0->finish());

  // On rank 1, run layers 0..2 so layer 1 D2H enters and pauses at our hook.
  for (int64_t layer = 0; layer <= 2; ++layer) {
    ASSERT_TRUE(ctx1_r1->synchronize_layer(layer));
    r1.layer_cache(*ctx1_r1, layer)
        .get_k_cache()[0]
        .fill_(static_cast<float>(200 + layer));
  }
  ASSERT_EQ(
      rank1_layer1_d2h_entered.get_future().wait_for(std::chrono::seconds(5)),
      std::future_status::ready);

  // Submit batch N (reads block 0) on both ranks WHILE rank 1 is STILL
  // in-flight! Because CohortSlot releases at end of enter(), both ranks enter
  // N cleanly.
  auto ctx2_r0 = r0.submit_async(std::vector<int64_t>{0},
                                 std::vector<int64_t>{},
                                 /*expect_push=*/false,
                                 /*batch_id=*/2);
  auto ctx2_r1 = r1.submit_async(std::vector<int64_t>{0},
                                 std::vector<int64_t>{},
                                 /*expect_push=*/false,
                                 /*batch_id=*/2);
  ASSERT_NE(ctx2_r0, nullptr);
  ASSERT_NE(ctx2_r1, nullptr);

  // Rank 0's local slot fences are already satisfied, so layer 0 (written by
  // rank 0) completes H2D, while HostPool's per-layer write watermark
  // (wait_write_ready(1, 1)) prevents rank 0 from reading stale 777 on layer 1
  // while rank 1's layer 1 D2H is paused!
  ASSERT_TRUE(state0->wait_h2d_count(1, 5000));
  EXPECT_FALSE(state0->wait_h2d_count(2, 100));
  EXPECT_EQ(state0->current_h2d(), 1);

  // Release rank 1's layer 1 D2H and finish N-1 on rank 1.
  release_rank1_layer1_d2h.set_value();
  ASSERT_TRUE(ctx1_r1->synchronize_layer(3));
  r1.layer_cache(*ctx1_r1, 3).get_k_cache()[0].fill_(203.0f);
  ASSERT_TRUE(ctx1_r1->finish());

  // Rank 0 must immediately unblock on layer 1 and both ranks must observe
  // exact fresh writes from N-1 on every layer (never 777).
  // Head prefetch loads the first W=3 layers (0, 1, 2); layer 3 waits for
  // ctx2's own layer 0 save.
  ASSERT_TRUE(state0->wait_h2d_count(3, 5000));
  ASSERT_TRUE(r0.activate(ctx2_r0, /*compute_stream=*/nullptr));
  ASSERT_TRUE(r1.activate(ctx2_r1, /*compute_stream=*/nullptr));
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    ASSERT_TRUE(ctx2_r0->synchronize_layer(layer));
    ASSERT_TRUE(ctx2_r1->synchronize_layer(layer));
    EXPECT_TRUE(r0.layer_cache(*ctx2_r0, layer)
                    .get_k_cache()[0]
                    .eq(static_cast<float>(200 + layer))
                    .all()
                    .item<bool>());
    EXPECT_TRUE(r1.layer_cache(*ctx2_r1, layer)
                    .get_k_cache()[0]
                    .eq(static_cast<float>(200 + layer))
                    .all()
                    .item<bool>());
  }
  ASSERT_TRUE(ctx2_r0->finish());
  ASSERT_TRUE(ctx2_r1->finish());
}

TEST(CacheLayoutBuilderTest,
     PrefillLayerwiseHybridDualPoolRotatesIndependentlyAcrossBatches) {
  // 5-layer hybrid layout: L, L, F, L, F with reuse_window=3.
  // Busiest window of 3 has at most 2 linear layers and 1 full layer? No:
  // window [0,1,2] -> 2L,1F; [1,2,3] -> 2L,1F; [2,3,4] -> 1L,2F.
  // So physical_full_buffers = 2 (slots 0, 1) and physical_linear_buffers = 2
  // (slots 2, 3). Total full layers = 2 (divisible), total linear layers = 3
  // (3 % 2 = 1 -> linear slots rotate across batches!).
  constexpr int64_t kLayers = 5;
  constexpr int32_t kReuseWindow = 3;
  KVCacheShapeDimensions dimensions;
  dimensions.key_cache_shape = {5, 2, 1, 4};
  dimensions.index_cache_shape = {5, 2, 1, 2};
  dimensions.conv_cache_shape = {4, 2, 2};
  dimensions.ssm_cache_shape = {4, 2, 2, 2};
  dimensions.kpool_tail_shape = {4, 2, 1, 2};
  const KVCacheShape shape(std::move(dimensions));
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kBFloat16)
      .ssm_dtype(torch::kFloat32)
      .num_layers(kLayers)
      .enable_linear_attention(true)
      .enable_lighting_indexer(true)
      .layer_types({"linear_attention",
                    "linear_attention",
                    "full_attention",
                    "linear_attention",
                    "full_attention"});
  auto memcpy_state = std::make_shared<InstrumentedCpuBatchMemcpy::State>();
  std::vector<KVCache> caches;
  PrefillLayerwiseKVCache offload(
      shape,
      options,
      kReuseWindow,
      /*host_memory_bytes=*/0,
      caches,
      /*host_group=*/nullptr,
      /*kv_split_size=*/1,
      /*kv_split_rank=*/0,
      /*enable_host_restore=*/true,
      std::make_unique<InstrumentedCpuBatchMemcpy>(memcpy_state));
  ASSERT_EQ(offload.slot_caches().size(), 4U);

  auto make_params = [](uint64_t batch_id,
                        int32_t kv_len,
                        int32_t q_len,
                        int32_t linear_slot,
                        int64_t valid_flag) {
    ModelInputParams params;
    params.meta.batch_id = batch_id;
    params.meta.batch_forward_type = BatchForwardType::PREFILL;
    params.attention.host.block_tables = torch::tensor({{0, 1}}, torch::kInt32);
    params.attention.host.kv_seq_lens = {kv_len};
    params.attention.host.q_seq_lens = {q_len};
    params.embedding.linear_state_ids = {linear_slot};
    params.embedding.linear_state_read_ids = {linear_slot};
    params.linear_state_validity_mask = {valid_flag};
    return params;
  };

  // Batch 1 (cold): full cursor 0 -> slots {0, 1}; linear cursor 0 -> slots
  // {2, 3, 2}. Expected layer_slots = {2, 3, 0, 2, 1}.
  auto ctx1 = offload.submit_async(make_params(1,
                                               /*kv_len=*/2,
                                               /*q_len=*/2,
                                               /*linear_slot=*/1,
                                               /*valid_flag=*/0),
                                   /*block_size=*/2,
                                   /*expect_push=*/false);
  ASSERT_NE(ctx1, nullptr);
  EXPECT_EQ(ctx1->layer_slots(), (std::vector<int32_t>{2, 3, 0, 2, 1}));

  // Overlapped Batch 2 (warm read of block 0 & linear slot 1): linear cursor
  // rotated to 1 -> linear slots {3, 2, 3}; full cursor wrapped to 0 -> {0, 1}.
  // Expected layer_slots = {3, 2, 0, 3, 1}.
  auto ctx2 = offload.submit_async(make_params(2,
                                               /*kv_len=*/4,
                                               /*q_len=*/2,
                                               /*linear_slot=*/1,
                                               /*valid_flag=*/1),
                                   /*block_size=*/2,
                                   /*expect_push=*/false);
  ASSERT_NE(ctx2, nullptr);
  EXPECT_EQ(ctx2->layer_slots(), (std::vector<int32_t>{3, 2, 0, 3, 1}));

  ASSERT_TRUE(offload.activate(ctx1, /*compute_stream=*/nullptr));
  for (int64_t l = 0; l < kLayers; ++l) {
    ASSERT_TRUE(ctx1->synchronize_layer(l));
    KVCache lc = offload.layer_cache(*ctx1, l);
    if (l == 2 || l == 4) {
      lc.get_k_cache()[0].fill_(static_cast<float>(20 + l));
      lc.get_index_cache()[0].fill_(static_cast<float>(30 + l));
      lc.get_kpool_tail()[1].fill_(static_cast<float>(40 + l));
    } else {
      lc.get_conv_cache()[1].fill_(static_cast<float>(50 + l));
      lc.get_ssm_cache()[1].fill_(static_cast<float>(60 + l));
    }
  }
  ASSERT_TRUE(ctx1->finish());

  // Batch 2 must see every Batch 1 write cleanly across rotated linear slots.
  ASSERT_TRUE(offload.activate(ctx2, /*compute_stream=*/nullptr));
  for (int64_t l = 0; l < kLayers; ++l) {
    ASSERT_TRUE(ctx2->synchronize_layer(l));
    KVCache lc = offload.layer_cache(*ctx2, l);
    if (l == 2 || l == 4) {
      EXPECT_TRUE(lc.get_k_cache()[0]
                      .eq(static_cast<float>(20 + l))
                      .all()
                      .item<bool>());
      EXPECT_TRUE(lc.get_index_cache()[0]
                      .eq(static_cast<float>(30 + l))
                      .all()
                      .item<bool>());
      EXPECT_TRUE(lc.get_kpool_tail()[1]
                      .eq(static_cast<float>(40 + l))
                      .all()
                      .item<bool>());
    } else {
      EXPECT_TRUE(lc.get_conv_cache()[1]
                      .eq(static_cast<float>(50 + l))
                      .all()
                      .item<bool>());
      EXPECT_TRUE(lc.get_ssm_cache()[1]
                      .eq(static_cast<float>(60 + l))
                      .all()
                      .item<bool>());
    }
  }
  ASSERT_TRUE(ctx2->finish());

  // Register a linear H2H restore (triggers kpool_tail cold reset) and cancel
  // the batch that claims it; the next batch must still apply the cold reset
  // AND inherit the rolled-back linear cursor (0 -> {2, 3, 0, 2, 1}).
  BlockTransferInfo linear_restore(0, 1);
  linear_restore.transfer_type = TransferType::H2D;
  linear_restore.block_type = BlockType::LINEAR;
  offload.register_host_restore(/*batch_id=*/3, {linear_restore});
  offload.complete_host_restore(/*batch_id=*/3);

  auto ctx_cancel = offload.submit_async(make_params(3,
                                                     /*kv_len=*/4,
                                                     /*q_len=*/2,
                                                     /*linear_slot=*/1,
                                                     /*valid_flag=*/1),
                                         /*block_size=*/2,
                                         /*expect_push=*/false);
  ASSERT_NE(ctx_cancel, nullptr);
  EXPECT_EQ(ctx_cancel->layer_slots(), (std::vector<int32_t>{2, 3, 0, 2, 1}));
  ctx_cancel->cancel_preparation();

  auto ctx3 = offload.submit(make_params(4,
                                         /*kv_len=*/4,
                                         /*q_len=*/2,
                                         /*linear_slot=*/1,
                                         /*valid_flag=*/1),
                             /*block_size=*/2,
                             /*compute_stream=*/nullptr);
  ASSERT_NE(ctx3, nullptr);
  EXPECT_EQ(ctx3->layer_slots(), (std::vector<int32_t>{2, 3, 0, 2, 1}));
  for (int64_t l = 0; l < kLayers; ++l) {
    ASSERT_TRUE(ctx3->synchronize_layer(l));
    if (l == 2 || l == 4) {
      // Cold kpool_tail reset preserved across cancellation: row 0 is zeroed
      // and gate row 1 is -inf on NPU.
      torch::Tensor tail = offload.layer_cache(*ctx3, l).get_kpool_tail()[1];
      EXPECT_TRUE(tail[0].eq(0).all().item<bool>());
#if defined(USE_NPU)
      EXPECT_TRUE(torch::isneginf(tail[1]).all().item<bool>());
#endif
    }
  }
  ASSERT_TRUE(ctx3->finish());

  // Verify contiguous block and linear-slot ranges are coalesced into single
  // dim-0 slices per run (blocks {0, 1} + {3, 4} -> 2 runs; linear {1, 2} ->
  // 1 run) without touching gap block 2.
  std::mutex capture_mutex;
  std::vector<size_t> d2h_tensor_counts;
  std::vector<size_t> h2d_tensor_counts;
  {
    std::lock_guard<std::mutex> lock(memcpy_state->mutex);
    memcpy_state->on_d2h_before = [&](int32_t /*call_index*/,
                                      const std::vector<torch::Tensor>& src,
                                      const std::vector<torch::Tensor>&) {
      std::lock_guard<std::mutex> cap_lock(capture_mutex);
      d2h_tensor_counts.emplace_back(src.size());
    };
    memcpy_state->on_h2d_before = [&](int32_t /*call_index*/,
                                      const std::vector<torch::Tensor>& src,
                                      const std::vector<torch::Tensor>&) {
      std::lock_guard<std::mutex> cap_lock(capture_mutex);
      h2d_tensor_counts.emplace_back(src.size());
    };
  }
  ModelInputParams coalesce_write;
  coalesce_write.meta.batch_id = 5;
  coalesce_write.meta.batch_forward_type = BatchForwardType::PREFILL;
  coalesce_write.attention.host.block_tables =
      torch::tensor({{0, 1}, {3, 4}}, torch::kInt32);
  coalesce_write.attention.host.kv_seq_lens = {4, 4};
  coalesce_write.attention.host.q_seq_lens = {4, 4};
  coalesce_write.embedding.linear_state_ids = {1, 2};
  coalesce_write.embedding.linear_state_read_ids = {1, 2};
  coalesce_write.linear_state_validity_mask = {0, 0};
  auto ctx4 = offload.submit(coalesce_write,
                             /*block_size=*/2,
                             /*compute_stream=*/nullptr);
  ASSERT_NE(ctx4, nullptr);
  for (int64_t l = 0; l < kLayers; ++l) {
    ASSERT_TRUE(ctx4->synchronize_layer(l));
    KVCache lc = offload.layer_cache(*ctx4, l);
    if (l == 2 || l == 4) {
      for (int64_t b : {0, 1, 3, 4}) {
        lc.get_k_cache()[b].fill_(static_cast<float>(70 + l * 10 + b));
        lc.get_index_cache()[b].fill_(static_cast<float>(80 + l * 10 + b));
      }
      for (int64_t s : {1, 2}) {
        lc.get_kpool_tail()[s].fill_(static_cast<float>(90 + l * 10 + s));
      }
    } else {
      for (int64_t s : {1, 2}) {
        lc.get_conv_cache()[s].fill_(static_cast<float>(100 + l * 10 + s));
        lc.get_ssm_cache()[s].fill_(static_cast<float>(110 + l * 10 + s));
      }
    }
  }
  ASSERT_TRUE(ctx4->finish());

  // Warm read of all 4 blocks ({0, 1} + {3, 4}) and 2 linear slots ({1, 2}).
  ModelInputParams coalesce_read = coalesce_write;
  coalesce_read.meta.batch_id = 6;
  coalesce_read.attention.host.kv_seq_lens = {4, 4};
  coalesce_read.attention.host.q_seq_lens = {0, 0};
  coalesce_read.linear_state_validity_mask = {1, 1};
  auto ctx5 = offload.submit(coalesce_read,
                             /*block_size=*/2,
                             /*compute_stream=*/nullptr);
  ASSERT_NE(ctx5, nullptr);
  for (int64_t l = 0; l < kLayers; ++l) {
    ASSERT_TRUE(ctx5->synchronize_layer(l));
    KVCache lc = offload.layer_cache(*ctx5, l);
    if (l == 2 || l == 4) {
      for (int64_t b : {0, 1, 3, 4}) {
        EXPECT_TRUE(lc.get_k_cache()[b]
                        .eq(static_cast<float>(70 + l * 10 + b))
                        .all()
                        .item<bool>());
        EXPECT_TRUE(lc.get_index_cache()[b]
                        .eq(static_cast<float>(80 + l * 10 + b))
                        .all()
                        .item<bool>());
      }
      for (int64_t s : {1, 2}) {
        EXPECT_TRUE(lc.get_kpool_tail()[s]
                        .eq(static_cast<float>(90 + l * 10 + s))
                        .all()
                        .item<bool>());
      }
      EXPECT_TRUE(
          offload.host_caches()[l].get_k_cache()[2].eq(0).all().item<bool>());
    } else {
      for (int64_t s : {1, 2}) {
        EXPECT_TRUE(lc.get_conv_cache()[s]
                        .eq(static_cast<float>(100 + l * 10 + s))
                        .all()
                        .item<bool>());
        EXPECT_TRUE(lc.get_ssm_cache()[s]
                        .eq(static_cast<float>(110 + l * 10 + s))
                        .all()
                        .item<bool>());
      }
    }
  }
  ASSERT_TRUE(ctx5->finish());

  // Expected per-layer coalesced tensor counts for L, L, F, L, F:
  // - Linear layer: 2 roles (conv, ssm) x 1 run ({1, 2}) = 2 tensors.
  // - Full layer: 2 KV roles (key, index) x 2 runs ({0, 1}, {3, 4}) +
  //   1 kpool_tail role x 1 run ({1, 2}) = 5 tensors.
  const std::vector<size_t> expected_counts = {2, 2, 5, 2, 5};
  EXPECT_EQ(d2h_tensor_counts,
            (std::vector<size_t>{2, 2, 5, 2, 5, 2, 2, 1, 2, 1}));
  EXPECT_EQ(h2d_tensor_counts, expected_counts);
}

TEST(CacheLayoutBuilderTest, PrefillOverlappingRejectionAndAbortSafety) {
  constexpr int64_t kLayers = 4;
  constexpr int32_t kReuseWindow = 3;
  KVCacheShapeDimensions dimensions;
  dimensions.key_cache_shape = {3, 2, 1, 4};
  const KVCacheShape shape(std::move(dimensions));
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .num_layers(kLayers);

  // Part A: Single-rank overlapping peer rejection rolls back cursor &
  // preserves HostPool history.
  {
    auto state = std::make_shared<InstrumentedCpuBatchMemcpy::State>();
    std::vector<KVCache> caches;
    PrefillLayerwiseKVCache offload(
        shape,
        options,
        kReuseWindow,
        /*host_memory_bytes=*/0,
        caches,
        /*host_group=*/nullptr,
        /*kv_split_size=*/1,
        /*kv_split_rank=*/0,
        /*enable_host_restore=*/false,
        std::make_unique<InstrumentedCpuBatchMemcpy>(state));

    auto ctx1 = offload.submit(std::vector<int64_t>{},
                               std::vector<int64_t>{0},
                               /*compute_stream=*/nullptr);
    ASSERT_NE(ctx1, nullptr);
    EXPECT_EQ(ctx1->layer_slots(), (std::vector<int32_t>{0, 1, 2, 0}));
    for (int64_t layer = 0; layer <= 2; ++layer) {
      ASSERT_TRUE(ctx1->synchronize_layer(layer));
      offload.layer_cache(*ctx1, layer)
          .get_k_cache()[0]
          .fill_(static_cast<float>(300 + layer));
    }

    // Submit N while N-1 is in-flight, then finish N-1 and reject N via peer
    // vote.
    auto ctx2 = offload.submit_async(std::vector<int64_t>{0},
                                     std::vector<int64_t>{1},
                                     /*expect_push=*/false,
                                     2);
    ASSERT_NE(ctx2, nullptr);
    EXPECT_EQ(ctx2->layer_slots(), (std::vector<int32_t>{1, 2, 0, 1}));

    ASSERT_TRUE(ctx1->synchronize_layer(3));
    offload.layer_cache(*ctx1, 3).get_k_cache()[0].fill_(303.0f);
    ASSERT_TRUE(ctx1->finish());

    PreparationProcessGroup rejecting_group(
        /*rank=*/1, /*world_size=*/2, false);
    EXPECT_FALSE(
        offload.activate(ctx2, /*compute_stream=*/nullptr, &rejecting_group));

    // Next batch N+1 must inherit the rolled-back cursor {1, 2, 0, 1} and read
    // N-1's exact writes.
    auto ctx3 = offload.submit(std::vector<int64_t>{0},
                               std::vector<int64_t>{},
                               /*compute_stream=*/nullptr);
    ASSERT_NE(ctx3, nullptr);
    EXPECT_EQ(ctx3->layer_slots(), (std::vector<int32_t>{1, 2, 0, 1}));
    for (int64_t layer = 0; layer < kLayers; ++layer) {
      ASSERT_TRUE(ctx3->synchronize_layer(layer));
      EXPECT_TRUE(offload.layer_cache(*ctx3, layer)
                      .get_k_cache()[0]
                      .eq(static_cast<float>(300 + layer))
                      .all()
                      .item<bool>());
    }
    ASSERT_TRUE(ctx3->finish());

    // Consecutive finished batches must release prior contexts instead of
    // retaining an unbounded shared_ptr chain through saved_slot_fences_.
    std::weak_ptr<PrefillLayerwiseForwardContext> early_ctx = ctx1;
    ctx1.reset();
    ctx2.reset();
    ctx3.reset();
    for (int32_t i = 0; i < 16; ++i) {
      auto next = offload.submit(std::vector<int64_t>{0},
                                 std::vector<int64_t>{1},
                                 /*compute_stream=*/nullptr);
      ASSERT_NE(next, nullptr);
      for (int64_t layer = 0; layer < kLayers; ++layer) {
        ASSERT_TRUE(next->synchronize_layer(layer));
      }
      ASSERT_TRUE(next->finish());
    }
    EXPECT_TRUE(early_ctx.expired());
  }

  // Part B: 2-rank shared HostPool overlapping rejection (skip_accepted_batch
  // while N-1 is still in-flight!) does not stall or corrupt N+1.
  {
    HostPoolProcessGroup::Exchange exchange(/*world_size=*/2);
    HostPoolProcessGroup group0(0, exchange);
    HostPoolProcessGroup group1(1, exchange);
    auto state0 = std::make_shared<InstrumentedCpuBatchMemcpy::State>();
    auto state1 = std::make_shared<InstrumentedCpuBatchMemcpy::State>();
    std::array<std::vector<KVCache>, 2> caches;
    auto r0_setup = std::async(std::launch::async, [&] {
      return std::make_unique<PrefillLayerwiseKVCache>(
          shape,
          options,
          kReuseWindow,
          1024 * 1024,
          caches[0],
          &group0,
          1,
          0,
          false,
          std::make_unique<InstrumentedCpuBatchMemcpy>(state0));
    });
    PrefillLayerwiseKVCache r1(
        shape,
        options,
        kReuseWindow,
        1024 * 1024,
        caches[1],
        &group1,
        1,
        0,
        false,
        std::make_unique<InstrumentedCpuBatchMemcpy>(state1));
    auto r0_ptr = r0_setup.get();
    PrefillLayerwiseKVCache& r0 = *r0_ptr;

    auto ctx1_r0_fut = std::async(std::launch::async, [&] {
      return r0.submit(
          std::vector<int64_t>{}, std::vector<int64_t>{0}, nullptr);
    });
    auto ctx1_r1 =
        r1.submit(std::vector<int64_t>{}, std::vector<int64_t>{0}, nullptr);
    auto ctx1_r0 = ctx1_r0_fut.get();
    ASSERT_NE(ctx1_r0, nullptr);
    ASSERT_NE(ctx1_r1, nullptr);

    for (int64_t layer = 0; layer <= 2; ++layer) {
      ASSERT_TRUE(ctx1_r0->synchronize_layer(layer));
      ASSERT_TRUE(ctx1_r1->synchronize_layer(layer));
      r0.layer_cache(*ctx1_r0, layer)
          .get_k_cache()[0]
          .fill_(static_cast<float>(400 + layer));
      r1.layer_cache(*ctx1_r1, layer)
          .get_k_cache()[0]
          .fill_(static_cast<float>(400 + layer));
    }

    // Advance to layer 3 (still NOT finished!) so loader pops ctx1 and moves to
    // ctx2, which enters HostPool (accepted_seq = 2) on both ranks.
    ASSERT_TRUE(ctx1_r0->synchronize_layer(3));
    ASSERT_TRUE(ctx1_r1->synchronize_layer(3));
    r0.layer_cache(*ctx1_r0, 3).get_k_cache()[0].fill_(403.0f);
    r1.layer_cache(*ctx1_r1, 3).get_k_cache()[0].fill_(403.0f);

    auto ctx2_r0 = r0.submit_async(std::vector<int64_t>{0},
                                   std::vector<int64_t>{1},
                                   /*expect_push=*/false,
                                   2);
    auto ctx2_r1 = r1.submit_async(std::vector<int64_t>{0},
                                   std::vector<int64_t>{1},
                                   /*expect_push=*/false,
                                   2);

    // Reject ctx2 on both ranks via preparation_group WHILE ctx1 is STILL
    // unfinished (skip_accepted_batch(2) runs before ctx1 finishes layer 3!).
    PreparationProcessGroup reject0(/*rank=*/1, /*world_size=*/2, false);
    PreparationProcessGroup reject1(/*rank=*/1, /*world_size=*/2, false);
    auto act2_r0 = std::async(std::launch::async, [&] {
      return r0.activate(ctx2_r0, nullptr, &reject0);
    });
    EXPECT_FALSE(r1.activate(ctx2_r1, nullptr, &reject1));
    EXPECT_FALSE(act2_r0.get());

    // Now finish ctx1 on both ranks.
    auto fin1_r0 =
        std::async(std::launch::async, [&] { return ctx1_r0->finish(); });
    ASSERT_TRUE(ctx1_r1->finish());
    ASSERT_TRUE(fin1_r0.get());

    // Batch N+1 (accepted_seq = 3) must advance cleanly past skipped seq 2 and
    // read exact ctx1 writes on every layer without stalling!
    auto ctx3_r0_fut = std::async(std::launch::async, [&] {
      return r0.submit(
          std::vector<int64_t>{0}, std::vector<int64_t>{}, nullptr);
    });
    auto ctx3_r1 =
        r1.submit(std::vector<int64_t>{0}, std::vector<int64_t>{}, nullptr);
    auto ctx3_r0 = ctx3_r0_fut.get();
    ASSERT_NE(ctx3_r0, nullptr);
    ASSERT_NE(ctx3_r1, nullptr);
    EXPECT_EQ(ctx3_r0->layer_slots(), (std::vector<int32_t>{1, 2, 0, 1}));
    EXPECT_EQ(ctx3_r1->layer_slots(), (std::vector<int32_t>{1, 2, 0, 1}));
    // Only synchronize layer 0 (slot 1) so loader stays blocked on ctx3 layer 3
    // (waiting for layer 0 save/release).
    ASSERT_TRUE(ctx3_r0->synchronize_layer(0));
    ASSERT_TRUE(ctx3_r1->synchronize_layer(0));
    EXPECT_TRUE(r0.layer_cache(*ctx3_r0, 0)
                    .get_k_cache()[0]
                    .eq(400.0f)
                    .all()
                    .item<bool>());
    EXPECT_TRUE(r1.layer_cache(*ctx3_r1, 0)
                    .get_k_cache()[0]
                    .eq(400.0f)
                    .all()
                    .item<bool>());

    // While both loader threads are blocked on ctx3 layer 3 (waiting for layer
    // 0 release), enqueue ctx4 and cancel it on rank 0 BEFORE loader_loop pops
    // it. Shared HostPool must keep ctx4 queued so loader_loop enters the
    // cohort barrier with valid=false rather than erasing and stranding rank 1.
    auto ctx4_r0 = r0.submit_async(std::vector<int64_t>{0},
                                   std::vector<int64_t>{1},
                                   /*expect_push=*/false,
                                   4);
    auto ctx4_r1 = r1.submit_async(std::vector<int64_t>{0},
                                   std::vector<int64_t>{1},
                                   /*expect_push=*/false,
                                   4);
    std::atomic<bool> cancel4_entered{false};
    auto cancel4_r0 = std::async(std::launch::async, [&] {
      cancel4_entered.store(true, std::memory_order_release);
      ctx4_r0->cancel_preparation();
    });
    while (!cancel4_entered.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    EXPECT_EQ(cancel4_r0.wait_for(std::chrono::milliseconds(20)),
              std::future_status::timeout);

    // Finish ctx3 so both loader threads advance to ctx4's cohort barrier.
    for (int64_t layer = 1; layer < kLayers; ++layer) {
      ASSERT_TRUE(ctx3_r0->synchronize_layer(layer));
      ASSERT_TRUE(ctx3_r1->synchronize_layer(layer));
      EXPECT_TRUE(r0.layer_cache(*ctx3_r0, layer)
                      .get_k_cache()[0]
                      .eq(static_cast<float>(400 + layer))
                      .all()
                      .item<bool>());
      EXPECT_TRUE(r1.layer_cache(*ctx3_r1, layer)
                      .get_k_cache()[0]
                      .eq(static_cast<float>(400 + layer))
                      .all()
                      .item<bool>());
    }
    auto fin3_r0 =
        std::async(std::launch::async, [&] { return ctx3_r0->finish(); });
    ASSERT_TRUE(ctx3_r1->finish());
    ASSERT_TRUE(fin3_r0.get());

    EXPECT_FALSE(r1.activate(ctx4_r1, nullptr));
    cancel4_r0.get();

    // Cohort sequence remains aligned for the subsequent batch.
    auto ctx5_r0_fut = std::async(std::launch::async, [&] {
      return r0.submit(
          std::vector<int64_t>{0}, std::vector<int64_t>{}, nullptr);
    });
    auto ctx5_r1 =
        r1.submit(std::vector<int64_t>{0}, std::vector<int64_t>{}, nullptr);
    auto ctx5_r0 = ctx5_r0_fut.get();
    ASSERT_NE(ctx5_r0, nullptr);
    ASSERT_NE(ctx5_r1, nullptr);
    for (int64_t layer = 0; layer < kLayers; ++layer) {
      ASSERT_TRUE(ctx5_r0->synchronize_layer(layer));
      ASSERT_TRUE(ctx5_r1->synchronize_layer(layer));
    }
    auto fin5_r0 =
        std::async(std::launch::async, [&] { return ctx5_r0->finish(); });
    ASSERT_TRUE(ctx5_r1->finish());
    ASSERT_TRUE(fin5_r0.get());
  }

  // Part C: N-1 aborting while N is queued wakes N cleanly instead of hanging.
  {
    auto state = std::make_shared<InstrumentedCpuBatchMemcpy::State>();
    std::vector<KVCache> caches;
    PrefillLayerwiseKVCache offload(
        shape,
        options,
        kReuseWindow,
        /*host_memory_bytes=*/0,
        caches,
        /*host_group=*/nullptr,
        /*kv_split_size=*/1,
        /*kv_split_rank=*/0,
        /*enable_host_restore=*/false,
        std::make_unique<InstrumentedCpuBatchMemcpy>(state));

    auto ctx1 = offload.submit(/*read_blocks=*/std::vector<int64_t>{0},
                               /*write_blocks=*/{1},
                               /*compute_stream=*/nullptr,
                               /*expect_push=*/true);
    ASSERT_NE(ctx1, nullptr);
    ASSERT_TRUE(ctx1->synchronize_layer(0));
    ASSERT_TRUE(ctx1->synchronize_layer(1));

    // Queue N while N-1 is blocked waiting for PUSH on layer 0 (so loader
    // thread is still busy on N-1 layer 3).
    auto ctx2 = offload.submit_async(std::vector<int64_t>{0},
                                     std::vector<int64_t>{},
                                     /*expect_push=*/false,
                                     2);
    ASSERT_NE(ctx2, nullptr);
    auto act2_future = std::async(std::launch::async, [&] {
      return offload.activate(ctx2, /*compute_stream=*/nullptr);
    });
    EXPECT_EQ(act2_future.wait_for(std::chrono::milliseconds(80)),
              std::future_status::timeout);

    // Aborting N-1 must wake loader thread and N's activate() cleanly!
    ctx1->abort();
    ASSERT_EQ(act2_future.wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
    EXPECT_FALSE(act2_future.get());
  }
}

TEST(CacheLayoutBuilderTest,
     PrefillHostRestoreSharedPoolDefersDependencyLookupUntilEnter) {
  constexpr int64_t kLayers = 4;
  constexpr int32_t kReuseWindow = 3;
  const torch::Device cpu(torch::kCPU);
  const KVCacheShape shape(KVCacheShapeDimensions{
      .key_cache_shape = {2, 2, 1, 4}, .value_cache_shape = {2, 2, 1, 4}});
  KVCacheCreateOptions options;
  options.device(cpu).dtype(torch::kFloat32).num_layers(kLayers).block_size(2);
  HostPoolProcessGroup::Exchange exchange(/*world_size=*/2);
  HostPoolProcessGroup group0(0, exchange), group1(1, exchange);
  auto state0 = std::make_shared<InstrumentedCpuBatchMemcpy::State>();
  auto state1 = std::make_shared<InstrumentedCpuBatchMemcpy::State>();
  std::array<std::vector<KVCache>, 2> caches;
  auto make_rank = [&](int32_t rank, HostPoolProcessGroup* g, auto& s) {
    return std::make_unique<PrefillLayerwiseKVCache>(
        shape,
        options,
        kReuseWindow,
        1024 * 1024,
        caches[rank],
        g,
        1,
        0,
        true,
        std::make_unique<InstrumentedCpuBatchMemcpy>(s));
  };
  auto r0_fut = std::async(std::launch::async,
                           [&] { return make_rank(0, &group0, state0); });
  auto r1 = make_rank(1, &group1, state1);
  auto r0 = r0_fut.get();

  HostKVGroupLayout group{0};
  constexpr size_t kBlockBytes = 2 * 1 * 4 * sizeof(float);
  for (auto role : {KVCacheTensorRole::KEY, KVCacheTensorRole::VALUE}) {
    torch::Tensor host = torch::zeros({2, kLayers, 2, 1, 4}, torch::kFloat32);
    for (int64_t l = 0; l < kLayers; ++l) {
      host[0][l].fill_(static_cast<float>(100 + l));
    }
    group.host_roles.emplace(role, std::move(host));
    group.role_block_regions[role] = {{0, 0, kBlockBytes, true, 1, 0}};
  }
  for (int64_t l = 0; l < kLayers; ++l) {
    r0->host_caches()[l].get_k_cache()[0].fill_(999.0f);
    r0->host_caches()[l].get_v_cache()[0].fill_(999.0f);
    group.layers.emplace_back(HostKVLayerLayout{
        l, l, r0->host_caches()[l].get_block_type_tensors(BlockType::KV)});
  }
  const auto layout = std::make_shared<HostKVLayout>(
      kLayers, std::vector<HostKVGroupLayout>{std::move(group)}, cpu);

  constexpr uint64_t kBatchId = 1;
  ModelInputParams params;
  params.meta.batch_forward_type = BatchForwardType::PREFILL;
  params.meta.batch_id = kBatchId;
  params.parallel.layer_wise_load_batch_id = kBatchId;
  params.parallel.host_backed_restore = std::make_shared<HostBackedKVRestore>(
      HostBackedKVRestore{layout, {{0, 0, 0}}});
  params.parallel.layer_wise_load_synchronizer =
      std::make_shared<PrefillRestoreSynchronizer>();
  params.parallel.layers_per_event = 1;
  params.attention.host.block_tables = torch::tensor({{0, 1}}, torch::kInt32);
  params.attention.host.kv_seq_lens = {4};
  params.attention.host.q_seq_lens = {2};
  BlockTransferInfo transfer(0, 0);
  transfer.transfer_type = TransferType::H2D;

  // Non-owner rank 1 submits BEFORE owner rank 0 registers the H2H restore.
  r1->register_host_restore(kBatchId, {transfer});
  auto ctx1 = r1->submit_async(params, 2, false);
  r0->register_host_restore(kBatchId, {transfer});
  auto ctx0 = r0->submit_async(params, 2, false);
  ASSERT_NE(ctx0, nullptr);
  ASSERT_NE(ctx1, nullptr);
  auto act0 = std::async(std::launch::async,
                         [&] { return r0->activate(ctx0, nullptr); });
  ASSERT_TRUE(r1->activate(ctx1, nullptr));
  ASSERT_TRUE(act0.get());

  auto expect_layer = [&](int64_t l, float v) {
    EXPECT_TRUE(
        r0->layer_cache(*ctx0, l).get_k_cache()[0].eq(v).all().item<bool>());
    EXPECT_TRUE(
        r1->layer_cache(*ctx1, l).get_k_cache()[0].eq(v).all().item<bool>());
  };
  for (int64_t l = 0; l < kReuseWindow; ++l) {
    ASSERT_TRUE(ctx0->synchronize_layer(l));
    ASSERT_TRUE(ctx1->synchronize_layer(l));
    expect_layer(l, static_cast<float>(100 + l));
  }

  // Layer 3 reads shared HostPool: rank 1 waits for rank 0 H2H publication.
  auto r1_l3 = std::async(std::launch::async,
                          [&] { return ctx1->synchronize_layer(3); });
  EXPECT_EQ(r1_l3.wait_for(std::chrono::milliseconds(50)),
            std::future_status::timeout);
  for (int64_t l = 0; l < kLayers; ++l) {
    r0->host_caches()[l].get_k_cache()[0].fill_(static_cast<float>(100 + l));
    r0->host_caches()[l].get_v_cache()[0].fill_(static_cast<float>(100 + l));
    r0->publish_host_restore_layer(kBatchId, l);
  }
  ASSERT_EQ(r1_l3.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  ASSERT_TRUE(r1_l3.get());
  ASSERT_TRUE(ctx0->synchronize_layer(3));
  expect_layer(3, 103.0f);

  auto fin0 = std::async(std::launch::async, [&] { return ctx0->finish(); });
  ASSERT_TRUE(ctx1->finish());
  ASSERT_TRUE(fin0.get());
}

TEST(CacheLayoutBuilderTest,
     PrefillLayerwiseSubmitFinalSaveOverlapsNextBatchBeforeCompleteAndRetire) {
  constexpr int64_t kLayers = 4;
  constexpr int32_t kReuseWindow = 3;
  KVCacheShapeDimensions dimensions;
  dimensions.key_cache_shape = {4, 2, 1, 4};
  const KVCacheShape shape(std::move(dimensions));
  KVCacheCreateOptions options;
  options.device(torch::Device(torch::kCPU))
      .dtype(torch::kFloat32)
      .num_layers(kLayers);
  auto state = std::make_shared<InstrumentedCpuBatchMemcpy::State>();
  std::vector<KVCache> caches;
  PrefillLayerwiseKVCache offload(
      shape,
      options,
      kReuseWindow,
      /*host_memory_bytes=*/0,
      caches,
      /*host_group=*/nullptr,
      /*kv_split_size=*/1,
      /*kv_split_rank=*/0,
      /*enable_host_restore=*/false,
      std::make_unique<InstrumentedCpuBatchMemcpy>(state));

  auto ctx1 = offload.submit_async(std::vector<int64_t>{},
                                   std::vector<int64_t>{0},
                                   /*expect_push=*/true,
                                   /*batch_id=*/1);
  auto ctx2 = offload.submit_async(std::vector<int64_t>{0},
                                   std::vector<int64_t>{1},
                                   /*expect_push=*/false,
                                   /*batch_id=*/2);
  ASSERT_NE(ctx1, nullptr);
  ASSERT_NE(ctx2, nullptr);
  EXPECT_EQ(ctx1->layer_slots(), (std::vector<int32_t>{0, 1, 2, 0}));
  EXPECT_EQ(ctx2->layer_slots(), (std::vector<int32_t>{1, 2, 0, 1}));
  ASSERT_TRUE(offload.activate(ctx1, /*compute_stream=*/nullptr));

  for (int64_t l = 0; l < kLayers; ++l) {
    ASSERT_TRUE(ctx1->synchronize_layer(l));
    offload.layer_cache(*ctx1, l).get_k_cache()[0].fill_(
        static_cast<float>(10 + l));
    if (l < kLayers - 1) {
      ctx1->notify_push_completion(l, /*safe_to_reuse=*/true);
    }
  }
  // Submit the last layer save on the worker thread without waiting for its
  // PUSH completion, then hand retirement to a background reclaim thread.
  ASSERT_TRUE(ctx1->submit_final_save());
  auto retire1 = std::async(std::launch::async,
                            [&] { return ctx1->complete_and_retire(); });

  // Batch 2 must be able to activate and compute layers 0 and 1 (slots 1 and 2)
  // while batch 1's last layer PUSH (slot 0) is still pending.
  ASSERT_TRUE(offload.activate(ctx2, /*compute_stream=*/nullptr));
  ASSERT_TRUE(ctx2->synchronize_layer(0));
  EXPECT_TRUE(offload.layer_cache(*ctx2, 0)
                  .get_k_cache()[0]
                  .eq(10.0f)
                  .all()
                  .item<bool>());
  ASSERT_TRUE(ctx2->synchronize_layer(1));
  EXPECT_TRUE(offload.layer_cache(*ctx2, 1)
                  .get_k_cache()[0]
                  .eq(11.0f)
                  .all()
                  .item<bool>());
  EXPECT_EQ(retire1.wait_for(std::chrono::milliseconds(20)),
            std::future_status::timeout);

  // Finish batch 1's last layer PUSH and confirm both batches retire cleanly.
  ctx1->notify_push_completion(kLayers - 1, /*safe_to_reuse=*/true);
  ctx1->notify_push_completion(std::nullopt, /*safe_to_reuse=*/true);
  ASSERT_TRUE(retire1.get());
  for (int64_t l = 2; l < kLayers; ++l) {
    ASSERT_TRUE(ctx2->synchronize_layer(l));
    EXPECT_TRUE(offload.layer_cache(*ctx2, l)
                    .get_k_cache()[0]
                    .eq(static_cast<float>(10 + l))
                    .all()
                    .item<bool>());
  }
  ASSERT_TRUE(ctx2->finish());
}

#if defined(USE_NPU)
TEST(CacheLayoutBuilderTest, DecodeDsaHostKvAllocatorSharesMemfdWithinTpGroup) {
  constexpr int32_t kWorldSize = 2;
  constexpr int64_t kFullLayers = 2;
  KVCacheShapeDimensions dimensions;
  dimensions.key_cache_shape = {2, 128, 1, 512};
  dimensions.value_cache_shape = {2, 128, 1, 64};
  const KVCacheShape shape(std::move(dimensions));

  HostPoolProcessGroup::Exchange exchange(kWorldSize);
  std::array<bool, kWorldSize> owns_pool{};
  std::array<std::vector<torch::Tensor>, kWorldSize> key_tensors;
  std::array<std::vector<torch::Tensor>, kWorldSize> value_tensors;
  std::vector<std::thread> workers;
  workers.reserve(kWorldSize);
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    workers.emplace_back([&, rank]() {
      HostPoolProcessGroup group(rank, exchange);
      std::shared_ptr<KVCacheTensorAllocator> allocator =
          dsa_decode_host_kv_allocator(
              &group, &shape, kFullLayers, torch::kBFloat16, &owns_pool[rank]);
      for (int64_t layer = 0; layer < kFullLayers; ++layer) {
        key_tensors[rank].push_back(
            allocator->allocate(KVCacheTensorRole::KEY,
                                shape.key_cache_shape(),
                                torch::kBFloat16,
                                torch::Device(torch::kCPU)));
        value_tensors[rank].push_back(
            allocator->allocate(KVCacheTensorRole::VALUE,
                                shape.value_cache_shape(),
                                torch::kBFloat16,
                                torch::Device(torch::kCPU)));
      }
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }

  EXPECT_TRUE(owns_pool[0]);
  EXPECT_FALSE(owns_pool[1]);
  ASSERT_EQ(key_tensors[0].size(), static_cast<size_t>(kFullLayers));
  ASSERT_EQ(value_tensors[1].size(), static_cast<size_t>(kFullLayers));
  key_tensors[0][0].fill_(3.5f);
  value_tensors[0][1].fill_(-2.25f);
  EXPECT_TRUE(key_tensors[1][0].eq(3.5f).all().item<bool>());
  EXPECT_TRUE(value_tensors[1][1].eq(-2.25f).all().item<bool>());
}

TEST(CacheLayoutBuilderTest,
     DecodeDsaHostKvAllocatorKeepsCollectiveOrderOnSplitNodeCohort) {
  constexpr int32_t kWorldSize = 4;
  constexpr int64_t kFullLayers = 2;
  KVCacheShapeDimensions dimensions;
  dimensions.key_cache_shape = {2, 128, 1, 512};
  dimensions.value_cache_shape = {2, 128, 1, 64};
  const KVCacheShape shape(std::move(dimensions));

  // Simulate a 3+1 split across two nodes (ranks 0,1,2 on node 0; rank 3
  // singleton on node 1) within one TP=4 host group.
  HostPoolProcessGroup::Exchange exchange(kWorldSize, {0, 0, 0, 1});
  std::array<bool, kWorldSize> owns_pool{};
  std::array<std::vector<int64_t>, kWorldSize> collective_widths;
  std::array<std::shared_ptr<KVCacheTensorAllocator>, kWorldSize> allocators;
  std::array<std::vector<torch::Tensor>, kWorldSize> key_tensors;
  std::array<std::vector<torch::Tensor>, kWorldSize> value_tensors;
  std::vector<std::thread> workers;
  workers.reserve(kWorldSize);
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    workers.emplace_back([&, rank]() {
      HostPoolProcessGroup group(rank, exchange);
      allocators[rank] = dsa_decode_host_kv_allocator(
          &group, &shape, kFullLayers, torch::kBFloat16, &owns_pool[rank]);
      collective_widths[rank] = group.collective_widths();
      if (rank < 3) {
        for (int64_t layer = 0; layer < kFullLayers; ++layer) {
          key_tensors[rank].push_back(
              allocators[rank]->allocate(KVCacheTensorRole::KEY,
                                         shape.key_cache_shape(),
                                         torch::kBFloat16,
                                         torch::Device(torch::kCPU)));
          value_tensors[rank].push_back(
              allocators[rank]->allocate(KVCacheTensorRole::VALUE,
                                         shape.value_cache_shape(),
                                         torch::kBFloat16,
                                         torch::Device(torch::kCPU)));
        }
      }
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }

  const std::vector<int64_t> kExpectedWidths = {5, 4, 1};
  for (int32_t rank = 0; rank < kWorldSize; ++rank) {
    ASSERT_NE(allocators[rank], nullptr);
    EXPECT_EQ(collective_widths[rank], kExpectedWidths) << "rank=" << rank;
  }
  EXPECT_TRUE(owns_pool[0]);
  EXPECT_FALSE(owns_pool[1]);
  EXPECT_FALSE(owns_pool[2]);
  EXPECT_TRUE(owns_pool[3]);
  key_tensors[0][0].fill_(4.25f);
  value_tensors[0][1].fill_(-1.5f);
  EXPECT_TRUE(key_tensors[1][0].eq(4.25f).all().item<bool>());
  EXPECT_TRUE(key_tensors[2][0].eq(4.25f).all().item<bool>());
  EXPECT_TRUE(value_tensors[1][1].eq(-1.5f).all().item<bool>());
  EXPECT_TRUE(value_tensors[2][1].eq(-1.5f).all().item<bool>());
}
#endif

}  // namespace xllm
