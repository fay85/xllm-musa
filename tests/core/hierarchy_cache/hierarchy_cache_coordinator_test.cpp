/* Copyright 2026 The xLLM Authors.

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

#include "core/hierarchy_cache/hierarchy_cache_coordinator.h"

#include <folly/futures/Future.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/distributed_runtime/engine.h"
#include "core/framework/batch/batch.h"
#include "core/framework/block/hierarchy_block_manager_pool.h"
#include "core/framework/request/request.h"
#include "core/framework/request/sequence.h"
#include "core/framework/request/stopping_checker.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/scheduler/scheduler.h"

namespace xllm {
namespace {

Sequence make_sequence(int32_t seq_id, const std::vector<int32_t>& tokens) {
  static RequestSamplingParam sampling_param;
  static StoppingChecker stopping_checker;
  SequenceParams params;
  params.seq_capacity = tokens.size() + 64;
  params.sampling_param = &sampling_param;
  params.stopping_checker = &stopping_checker;
  IncrementalDecoder decoder(/*prompt=*/"",
                             tokens.size(),
                             /*echo=*/false,
                             /*skip_special_tokens=*/true);
  return Sequence(seq_id,
                  tokens,
                  /*input_embedding=*/torch::Tensor(),
                  /*mm_data=*/MMData(),
                  decoder,
                  params);
}

std::shared_ptr<Request> make_request(const std::string& id,
                                      const std::vector<int32_t>& tokens) {
  RequestSamplingParam sampling_param;
  SchedulerParam scheduler_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  stopping_checker.set_max_context_len(tokens.size() + 64);
  stopping_checker.set_ignore_eos(true);
  RequestState state("test",
                     tokens,
                     sampling_param,
                     scheduler_param,
                     stopping_checker,
                     tokens.size() + 64,
                     /*n=*/1,
                     /*best_of=*/1,
                     /*logprobs=*/false,
                     /*stream=*/false,
                     /*echo=*/false,
                     /*skip_special_tokens=*/true,
                     /*enable_schedule_overlap=*/false,
                     /*output_func=*/nullptr,
                     /*outputs_func=*/nullptr);
  return std::make_shared<Request>(id, id, id, std::move(state), id);
}

class CoordinatorTestEngine final : public Engine {
 public:
  struct LoadCapture {
    uint32_t dp_rank = 0;
    uint64_t batch_id = 0;
    std::vector<BlockTransferInfo> blocks;
  };

  struct OffloadCapture {
    uint32_t dp_rank = 0;
    std::vector<BlockTransferInfo> blocks;
  };

  ForwardOutput step(std::vector<Batch>& /*batches*/) override { return {}; }
  void update_last_step_result(std::vector<Batch>& /*batches*/) override {}
  const ModelArgs& model_args() const override { return model_args_; }
  const TokenizerArgs& tokenizer_args() const override {
    return tokenizer_args_;
  }
  std::vector<int64_t> get_active_activation_memory() const override {
    return {0};
  }
  bool init() override { return true; }

  HostTransferDispatch transfer_kv_blocks(
      uint32_t dp_rank,
      const std::vector<BlockTransferInfo>& blocks) override {
    std::lock_guard<std::mutex> lock(mutex_);
    offloads_.push_back(OffloadCapture{dp_rank, blocks});
    HostTransferDispatch reply;
    reply.target_count = 1;
    const uint32_t total = static_cast<uint32_t>(blocks.size());
    reply.expected_counts = {total};
    if (defer_offloads_) {
      folly::Promise<uint32_t> promise;
      reply.replies.push_back(promise.getSemiFuture());
      pending_offloads_.emplace_back(std::move(promise), total);
    } else {
      reply.replies.push_back(folly::makeSemiFuture(total));
    }
    return reply;
  }

  folly::SemiFuture<StorageProbeResult> probe_from_storage(
      uint32_t,
      const StorageProbeRequest& probe) override {
    StorageProbeResult result;
    for (const auto& [block_type, count] : probe.expected_hit_counts()) {
      result.hits.emplace(block_type, std::vector<uint8_t>(count, 1));
    }
    return folly::makeSemiFuture(std::move(result));
  }

  void prefetch_from_storage(
      const uint32_t /*dp_rank*/,
      std::shared_ptr<const StoragePrefetchRequest>,
      PrefetchResult::DoneCallback on_complete) override {
    std::lock_guard<std::mutex> lock(mutex_);
    ++prefetch_calls_;
    PrefetchSummary summary;
    summary.stop_reason = PrefetchStopReason::MISS;
    if (!defer_prefetches_) {
      on_complete(std::move(summary));
      return;
    }
    pending_prefetches_.emplace_back(std::move(summary),
                                     std::move(on_complete));
  }

  void set_defer_offloads(bool defer) {
    std::lock_guard<std::mutex> lock(mutex_);
    defer_offloads_ = defer;
  }

  void complete_offloads() {
    std::vector<std::pair<folly::Promise<uint32_t>, uint32_t>> pending;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      pending = std::move(pending_offloads_);
      pending_offloads_.clear();
    }
    for (auto& [promise, count] : pending) {
      promise.setValue(count);
    }
  }

  void set_defer_prefetches(bool defer) {
    std::lock_guard<std::mutex> lock(mutex_);
    defer_prefetches_ = defer;
  }

  void complete_prefetches() {
    std::vector<
        std::pair<PrefetchSummary, std::function<void(PrefetchSummary)>>>
        pending;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      pending = std::move(pending_prefetches_);
      pending_prefetches_.clear();
    }
    for (auto& [summary, cb] : pending) {
      cb(std::move(summary));
    }
  }

  std::vector<LoadCapture> loads() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return loads_;
  }

  std::vector<OffloadCapture> offloads() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return offloads_;
  }

  size_t prefetch_calls() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return prefetch_calls_;
  }

 private:
  mutable std::mutex mutex_;
  ModelArgs model_args_;
  TokenizerArgs tokenizer_args_;
  bool defer_offloads_ = false;
  bool defer_prefetches_ = false;
  size_t prefetch_calls_ = 0;
  std::vector<LoadCapture> loads_;
  std::vector<OffloadCapture> offloads_;
  std::vector<std::pair<folly::Promise<uint32_t>, uint32_t>> pending_offloads_;
  std::vector<std::pair<PrefetchSummary, std::function<void(PrefetchSummary)>>>
      pending_prefetches_;
};

BlockManagerPool::Options make_flat_options(size_t num_blocks = 8,
                                            size_t host_num_blocks = 16,
                                            size_t block_size = 4,
                                            size_t dp_size = 1) {
  BlockManagerPool::Options options;
  options.num_blocks(num_blocks)
      .host_num_blocks(host_num_blocks)
      .kv_block_size(block_size)
      .dp_size(dp_size)
      .enable_prefix_cache(true)
      .enable_host_offload(true)
      .enable_kvcache_store(false);
  return options;
}

TEST(HierarchyCacheCoordinatorTest,
     OffloadAndLoadBlockPairCardinalityWithKvSplit) {
  // Folded HBM block_size=16, kv_split_size=4 => Host physical block_size=4.
  BlockManagerPool::Options options;
  options.num_blocks(16)
      .kv_block_size(16)
      .kv_split_size(4)
      .block_pools({{BlockType::KV, 16}})
      .host_num_blocks_by_type({{BlockType::KV, 32}})
      .enable_prefix_cache(true)
      .enable_host_offload(true)
      .enable_kvcache_store(false);
  CoordinatorTestEngine engine;
  HierarchyBlockManagerPool pool(options);
  HierarchyCacheCoordinator coordinator(&engine, &pool);

  std::vector<int32_t> tokens(17);
  for (size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<int32_t>(100 + i);
  }

  // Producer: 1 HBM block maps to 1 OffloadBlockPair with 4 Host dsts.
  Sequence producer = make_sequence(1, tokens);
  ASSERT_TRUE(pool.allocate(&producer, 17));
  producer.kv_state().set_kv_cache_tokens_num(16);
  producer.kv_state().set_kv_written_tokens_num(
      producer.kv_state().kv_cache_tokens_num());
  pool.deallocate(&producer);

  std::vector<OffloadBlockPair> offload_pairs =
      pool.take_pending_offload_pairs(/*dp_rank=*/0);
  ASSERT_EQ(offload_pairs.size(), 1u);
  EXPECT_EQ(offload_pairs[0].block_type, BlockType::KV);
  EXPECT_TRUE(offload_pairs[0].src.is_valid());
  ASSERT_EQ(offload_pairs[0].dsts.size(), 4u);
  for (const Block& dst : offload_pairs[0].dsts) {
    EXPECT_TRUE(dst.is_valid());
  }
  // Publish those Host blocks so a consumer can restore from Host.
  pool.host_manager_for_dp(0)->cache_blocks(BlockType::KV,
                                            offload_pairs[0].dsts);
  offload_pairs.clear();
  pool.BlockManagerPool::reset_prefix_cache();

  // Consumer: 4 Host blocks map to 1 LoadBlockPair targeting 1 HBM dst.
  Sequence consumer = make_sequence(2, tokens);
  pool.allocate_shared(&consumer);
  ASSERT_EQ(consumer.host_kv_state().kv_cache_tokens_num(), 16u);
  ASSERT_TRUE(pool.allocate(&consumer, 17));

  std::vector<LoadBlockPair> load_pairs =
      pool.take_pending_load_pairs(/*dp_rank=*/0);
  ASSERT_EQ(load_pairs.size(), 1u);
  EXPECT_EQ(load_pairs[0].block_type, BlockType::KV);
  ASSERT_EQ(load_pairs[0].srcs.size(), 4u);
  EXPECT_TRUE(load_pairs[0].dst.is_valid());

  const std::vector<BlockTransferInfo> transfers =
      HierarchyCacheCoordinator::build_load_transfer_batch(load_pairs);
  ASSERT_EQ(transfers.size(), 4u);
  for (size_t stripe = 0; stripe < 4; ++stripe) {
    const BlockTransferInfo& info = transfers[stripe];
    EXPECT_EQ(info.transfer_type, TransferType::H2D);
    EXPECT_EQ(info.token_stripe, static_cast<int32_t>(stripe));
    EXPECT_EQ(info.src_block_id, load_pairs[0].srcs[stripe].id());
    EXPECT_EQ(info.dst_block_id, load_pairs[0].dst.id());
  }
  pool.deallocate(&consumer);
  coordinator.flush_offload();
}

TEST(HierarchyCacheCoordinatorTest,
     LoadPinsHostBlocksOnBatchUntilBatchDestruction) {
  // host_num_blocks=3 => block 0 reserved, 2 usable Host blocks total.
  CoordinatorTestEngine engine;
  HierarchyBlockManagerPool pool(make_flat_options(
      /*num_blocks=*/8, /*host_num_blocks=*/3, /*block_size=*/4));
  HierarchyCacheCoordinator coordinator(&engine, &pool);

  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  Sequence source = make_sequence(1, tokens);
  ASSERT_TRUE(pool.allocate(&source, tokens.size()));
  source.kv_state().set_kv_cache_tokens_num(8);
  source.kv_state().set_kv_written_tokens_num(
      source.kv_state().kv_cache_tokens_num());
  pool.deallocate(&source);
  coordinator.flush_offload();
  pool.BlockManagerPool::reset_prefix_cache();

  Sequence restored = make_sequence(2, tokens);
  pool.allocate_shared(&restored);
  ASSERT_EQ(restored.host_kv_state().kv_cache_tokens_num(), 8u);
  ASSERT_TRUE(pool.allocate(&restored, tokens.size()));

  // Source Host handles moved out of sequence->host_kv_state() into LoadPairs,
  // while host_kv_state().kv_cache_tokens_num() stays 8 to prevent re-offload.
  for (const Block& b : restored.host_kv_state().blocks(BlockType::KV)) {
    EXPECT_FALSE(b.is_valid());
  }
  EXPECT_EQ(restored.host_kv_state().kv_cache_tokens_num(), 8u);

  {
    std::vector<Batch> batches(1);
    batches.front().add(&restored);
    const size_t hbm_inflight = batches.front().inflight_blocks().size();
    coordinator.dispatch_before_step(batches);

    EXPECT_TRUE(engine.loads().empty());
    EXPECT_EQ(batches.front().host_restore_blocks().size(), 2u);
    EXPECT_NE(batches.front().batch_id(), 0u);
    EXPECT_EQ(batches.front().inflight_blocks().size(), hbm_inflight + 2u);
    EXPECT_TRUE(batches.front().requires_host_restore());

    // While Batch is alive, both Host blocks are pinned and cannot be evicted.
    std::vector<Block> extra =
        pool.host_manager_for_dp(0)->allocate_blocks(BlockType::KV, 1);
    EXPECT_TRUE(extra.empty());
  }

  // Once Batch is destroyed, pinned Host blocks become evictable immediately.
  std::vector<Block> reused =
      pool.host_manager_for_dp(0)->allocate_blocks(BlockType::KV, 2);
  EXPECT_EQ(reused.size(), 2u);
  reused.clear();

  pool.deallocate(&restored);
  coordinator.flush_offload();
}

TEST(HierarchyCacheCoordinatorTest,
     FlushOffloadDrainsTailPairsAndDropsOrphanLoads) {
  CoordinatorTestEngine engine;
  HierarchyBlockManagerPool pool(make_flat_options());
  HierarchyCacheCoordinator coordinator(&engine, &pool);

  // Seed Host cache with prefix A.
  const std::vector<int32_t> tokens_a = {1, 2, 3, 4, 5};
  Sequence seq_a = make_sequence(1, tokens_a);
  ASSERT_TRUE(pool.allocate(&seq_a, tokens_a.size()));
  seq_a.kv_state().set_kv_cache_tokens_num(4);
  seq_a.kv_state().set_kv_written_tokens_num(
      seq_a.kv_state().kv_cache_tokens_num());
  pool.deallocate(&seq_a);
  coordinator.flush_offload();
  ASSERT_EQ(engine.offloads().size(), 1u);
  pool.BlockManagerPool::reset_prefix_cache();

  // Stage an orphan load for seq_a2 AND a new offload for seq_b.
  Sequence seq_a2 = make_sequence(2, tokens_a);
  pool.allocate_shared(&seq_a2);
  ASSERT_TRUE(pool.allocate(&seq_a2, tokens_a.size()));

  const std::vector<int32_t> tokens_b = {9, 8, 7, 6, 5};
  Sequence seq_b = make_sequence(3, tokens_b);
  ASSERT_TRUE(pool.allocate(&seq_b, tokens_b.size()));
  seq_b.kv_state().set_kv_cache_tokens_num(4);
  seq_b.kv_state().set_kv_written_tokens_num(
      seq_b.kv_state().kv_cache_tokens_num());
  pool.deallocate(&seq_b);

  // Empty-round flush_offload() must dispatch D2H offload and drop orphan H2D.
  coordinator.flush_offload();
  EXPECT_EQ(engine.offloads().size(), 2u);
  EXPECT_TRUE(engine.loads().empty());
  EXPECT_TRUE(pool.take_pending_load_pairs(0).empty());

  pool.deallocate(&seq_a2);
  coordinator.flush_offload();
}

TEST(HierarchyCacheCoordinatorTest, DispatchBeforeStepForDpIsolatesRanks) {
  CoordinatorTestEngine engine;
  HierarchyBlockManagerPool pool(make_flat_options(
      /*num_blocks=*/8,
      /*host_num_blocks=*/16,
      /*block_size=*/4,
      /*dp_size=*/2));
  HierarchyCacheCoordinator coordinator(&engine, &pool);

  const std::vector<int32_t> tokens0 = {1, 2, 3, 4, 5};
  const std::vector<int32_t> tokens1 = {11, 12, 13, 14, 15};

  Sequence seed0 = make_sequence(1, tokens0);
  seed0.set_dp_rank(0);
  ASSERT_TRUE(pool.allocate(&seed0, tokens0.size()));
  seed0.kv_state().set_kv_cache_tokens_num(4);
  seed0.kv_state().set_kv_written_tokens_num(
      seed0.kv_state().kv_cache_tokens_num());
  pool.deallocate(&seed0);

  Sequence seed1 = make_sequence(2, tokens1);
  seed1.set_dp_rank(1);
  ASSERT_TRUE(pool.allocate(&seed1, tokens1.size()));
  seed1.kv_state().set_kv_cache_tokens_num(4);
  seed1.kv_state().set_kv_written_tokens_num(
      seed1.kv_state().kv_cache_tokens_num());
  pool.deallocate(&seed1);
  coordinator.flush_offload();
  pool.BlockManagerPool::reset_prefix_cache();

  Sequence restore0 = make_sequence(3, tokens0);
  restore0.set_dp_rank(0);
  pool.allocate_shared(&restore0);
  ASSERT_TRUE(pool.allocate(&restore0, tokens0.size()));

  Sequence restore1 = make_sequence(4, tokens1);
  restore1.set_dp_rank(1);
  pool.allocate_shared(&restore1);
  ASSERT_TRUE(pool.allocate(&restore1, tokens1.size()));

  Batch batch0;
  batch0.add(&restore0);
  const size_t hbm_inflight0 = batch0.inflight_blocks().size();
  coordinator.dispatch_before_step_for_dp(0, batch0);
  EXPECT_TRUE(engine.loads().empty());
  ASSERT_EQ(batch0.host_restore_blocks().size(), 1u);
  EXPECT_NE(batch0.batch_id(), 0u);
  EXPECT_EQ(batch0.inflight_blocks().size(), hbm_inflight0 + 1u);

  Batch batch1;
  batch1.add(&restore1);
  const size_t hbm_inflight1 = batch1.inflight_blocks().size();
  coordinator.dispatch_before_step_for_dp(1, batch1);
  EXPECT_TRUE(engine.loads().empty());
  ASSERT_EQ(batch1.host_restore_blocks().size(), 1u);
  EXPECT_NE(batch1.batch_id(), 0u);
  EXPECT_NE(batch1.batch_id(), batch0.batch_id());
  EXPECT_EQ(batch1.inflight_blocks().size(), hbm_inflight1 + 1u);

  pool.deallocate(&restore0);
  pool.deallocate(&restore1);
  coordinator.flush_offload();
}

class StubScheduler final : public Scheduler {
 public:
  explicit StubScheduler(size_t capacity) : capacity_(capacity) {}

  void step(const absl::Duration& /*timeout*/) override {}
  void generate() override {}
  bool add_request(std::shared_ptr<Request>& request) override {
    enqueued_.push_back(request);
    return true;
  }
  uint32_t get_waiting_requests_num() const override {
    return static_cast<uint32_t>(enqueued_.size());
  }
  void get_latency_metrics(std::vector<int64_t>& /*ttft*/,
                           std::vector<int64_t>& /*tbt*/) override {}
  const InstanceInfo& get_instance_info() override { return instance_info_; }
  size_t request_queue_capacity() const override { return capacity_; }
  size_t admission_pending_requests() const override {
    return enqueued_.size();
  }

  std::vector<std::shared_ptr<Request>>& enqueued() { return enqueued_; }

 private:
  size_t capacity_ = 0;
  InstanceInfo instance_info_;
  std::vector<std::shared_ptr<Request>> enqueued_;
};

TEST(HierarchyCacheCoordinatorTest, SubmitBackpressureAndStopIngress) {
  BlockManagerPool::Options options = make_flat_options();
  options.enable_kvcache_store(true);
  CoordinatorTestEngine engine;
  engine.set_defer_prefetches(true);
  HierarchyBlockManagerPool pool(options);
  StubScheduler scheduler(/*capacity=*/1);
  HierarchyCacheCoordinator coordinator(&engine, &pool, &scheduler);
  std::vector<std::shared_ptr<Request>>& enqueued = scheduler.enqueued();

  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5};
  auto req0 = make_request("req0", tokens);
  auto req1 = make_request("req1", tokens);
  ASSERT_TRUE(coordinator.submit(req0));
  EXPECT_EQ(coordinator.inflight_prefetch_count(), 1u);
  EXPECT_EQ(engine.prefetch_calls(), 1u);
  EXPECT_TRUE(enqueued.empty());

  // Admission capacity is 1: req1 must be rejected without launching prefetch.
  EXPECT_FALSE(coordinator.submit(req1));
  EXPECT_EQ(engine.prefetch_calls(), 1u);

  engine.complete_prefetches();
  EXPECT_EQ(coordinator.inflight_prefetch_count(), 0u);
  ASSERT_EQ(enqueued.size(), 1u);
  EXPECT_EQ(enqueued.front(), req0);

  // Release queue slot, submit req2, then stop_ingress() while req2 is in
  // flight.
  enqueued.clear();
  auto req2 = make_request("req2", tokens);
  ASSERT_TRUE(coordinator.submit(req2));
  EXPECT_EQ(coordinator.inflight_prefetch_count(), 1u);

  std::future<void> stopped = std::async(
      std::launch::async, [&coordinator]() { coordinator.stop_ingress(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  EXPECT_EQ(stopped.wait_for(std::chrono::milliseconds(0)),
            std::future_status::timeout);

  engine.complete_prefetches();
  ASSERT_EQ(stopped.wait_for(std::chrono::seconds(2)),
            std::future_status::ready);
  stopped.get();
  EXPECT_TRUE(enqueued.empty());
  EXPECT_EQ(coordinator.inflight_prefetch_count(), 0u);
  EXPECT_FALSE(coordinator.submit(make_request("req3", tokens)));
}

TEST(HierarchyCacheCoordinatorTest,
     HasPendingAsyncBlockReleaseTracksQueuedAndInflightOffloads) {
  CoordinatorTestEngine engine;
  engine.set_defer_offloads(true);
  HierarchyBlockManagerPool pool(make_flat_options());
  HierarchyCacheCoordinator coordinator(&engine, &pool);

  EXPECT_FALSE(coordinator.has_pending_async_block_release());

  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5};
  Sequence seq = make_sequence(1, tokens);
  ASSERT_TRUE(pool.allocate(&seq, tokens.size()));
  seq.kv_state().set_kv_cache_tokens_num(4);
  seq.kv_state().set_kv_written_tokens_num(
      seq.kv_state().kv_cache_tokens_num());
  pool.deallocate(&seq);

  // Queued OffloadBlockPair in pool.
  EXPECT_TRUE(coordinator.has_pending_async_block_release());

  // Dispatched into OffloadTask, waiting on D2H RPC reply.
  coordinator.flush_offload();
  EXPECT_FALSE(pool.has_pending_offload_pairs());
  EXPECT_TRUE(coordinator.has_pending_async_block_release());

  // Complete D2H RPC -> blocks released.
  engine.complete_offloads();
  EXPECT_FALSE(coordinator.has_pending_async_block_release());
}

}  // namespace
}  // namespace xllm
