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

#include "framework/embedding_transfer/embedding_receive_pool.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "util/scope_guard.h"

namespace xllm {
namespace {

XXH3Key hash_key(uint8_t seed) {
  XXH3Key key;
  key.data[0] = seed;
  return key;
}

// Every fixture item is a single float32 column, so bytes determine rows.
constexpr int64_t kColumns = 1;
constexpr auto kDtype = torch::kFloat32;
constexpr uint32_t kQuarantineTtlMs = 15'000;
constexpr uint32_t kShortQuarantineTtlMs = 60;

EmbeddingReceiveItem embedding(int64_t bytes = 16, uint8_t seed = 0) {
  return {.mm_item_index = 0, .mm_hash = hash_key(seed), .rows = bytes / 4};
}

class EmbeddingReceivePoolTest : public ::testing::Test {
 protected:
  void prepare_readable(EmbeddingReceivePool& receiver,
                        const std::string& attach_id,
                        const std::vector<EmbeddingReceiveItem>& items,
                        EmbeddingReceivePreparation& prepared,
                        uint32_t quarantine_ttl_ms = kQuarantineTtlMs) {
    prepared = receiver.prepare(attach_id, quarantine_ttl_ms, items);
    ASSERT_TRUE(prepared.status.ok());
    ASSERT_EQ(prepared.targets.size(), items.size());
    for (size_t index = 0; index < items.size(); ++index) {
      const auto source = torch::zeros({items[index].rows, kColumns}, kDtype);
      const auto& target = prepared.targets[index];
      // Each rank owns one row block of the source instead of a full copy.
      ASSERT_LE(target.source_offset + target.length,
                static_cast<uint64_t>(source.nbytes()));
      std::memcpy(
          reinterpret_cast<char*>(target.address),
          static_cast<const char*>(source.data_ptr()) + target.source_offset,
          target.length);
    }
  }

  void expect_pool_full(EmbeddingReceivePool& receiver) {
    const auto rejected =
        receiver.prepare("probe", kQuarantineTtlMs, {embedding(4)});
    EXPECT_EQ(rejected.status.code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_TRUE(rejected.targets.empty());
    if (rejected.status.ok()) {
      receiver.free("probe", /*immediate=*/true);
    }
  }

  EmbeddingReceivePreparation wait_until_prepare_succeeds(
      EmbeddingReceivePool& receiver,
      const std::string& attach_id,
      const std::vector<EmbeddingReceiveItem>& items) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    EmbeddingReceivePreparation prepared;
    while (std::chrono::steady_clock::now() < deadline) {
      prepared = receiver.prepare(attach_id, kQuarantineTtlMs, items);
      if (prepared.status.ok()) {
        return prepared;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return prepared;
  }
};

EmbeddingReceivePool::Options pool_options(int64_t bytes) {
  EmbeddingReceivePool::Options options;
  options.slab.capacity_bytes = bytes;
  options.open_memory = [](RegisteredSlabPool::Options& slab,
                           std::string& /*endpoint*/) {
    slab.register_memory = [](const torch::Tensor& storage) {
      return RegisteredSlabPool::RegistrationResult{
          .owner = std::make_shared<torch::Tensor>(storage)};
    };
    return true;
  };
  options.record_release_event = [] {
    return [] { return StreamEventQueryStatus::COMPLETE; };
  };
  return options;
}

TEST_F(EmbeddingReceivePoolTest, AcquiresBatchInRequestAndItemOrder) {
  EmbeddingReceivePool receiver(pool_options(256));
  ASSERT_TRUE(receiver.init(kColumns, kDtype, /*shard_count=*/1));
  auto later_item = embedding(16, 2);
  later_item.mm_item_index = 7;
  const std::string first_uid = "prefill-request-17";
  const std::string second_uid = "prefill-request-18";
  EmbeddingReceivePreparation first, second;
  ASSERT_NO_FATAL_FAILURE(prepare_readable(
      receiver, first_uid, {embedding(16, 1), later_item}, first));
  ASSERT_NO_FATAL_FAILURE(
      prepare_readable(receiver, second_uid, {embedding(16, 3)}, second));
  EXPECT_NE(first.targets[0].address, second.targets[0].address);
  {
    const std::array acquisitions{
        EmbeddingReceivePool::Acquisition{second_uid, 0},
        EmbeddingReceivePool::Acquisition{first_uid, 7},
        EmbeddingReceivePool::Acquisition{first_uid, 0}};
    auto shards = receiver.acquire_received_shards(acquisitions);
    ASSERT_EQ(shards.size(), 3u);
    ASSERT_TRUE(shards[0].has_value() && shards[1].has_value() &&
                shards[2].has_value());
    EXPECT_EQ(shards[0]->attach_id, second_uid);
    EXPECT_EQ(shards[0]->mm_item_index, 0u);
    EXPECT_EQ(reinterpret_cast<uint64_t>(shards[0]->slot.data_ptr()),
              second.targets[0].address);
    EXPECT_EQ(reinterpret_cast<uint64_t>(shards[1]->slot.data_ptr()),
              first.targets[1].address);
    EXPECT_EQ(reinterpret_cast<uint64_t>(shards[2]->slot.data_ptr()),
              first.targets[0].address);
    EXPECT_EQ(shards[2]->shard_count, 1u);
    EXPECT_EQ(shards[2]->slot_rows, 4);
    receiver.release_received_shards(shards);
  }
  receiver.free(first_uid, /*immediate=*/true);
  receiver.free(first_uid, /*immediate=*/true);
  receiver.free(second_uid, /*immediate=*/true);
  // Freed receives release their ranges, so a new request fits again.
  EmbeddingReceivePreparation reused;
  ASSERT_NO_FATAL_FAILURE(
      prepare_readable(receiver, "reused-request", {embedding()}, reused));
  EXPECT_EQ(reused.targets.front().address, first.targets.front().address);
  receiver.free("reused-request", /*immediate=*/true);
}

TEST_F(EmbeddingReceivePoolTest,
       ReleasedShardsReuseRangeOnlyAfterConsumerEvent) {
  auto event_status = std::make_shared<std::atomic<StreamEventQueryStatus>>(
      StreamEventQueryStatus::PENDING);
  int32_t record_calls = 0;
  auto options = pool_options(128);
  options.record_release_event = [event_status, &record_calls] {
    ++record_calls;
    return [event_status] { return event_status->load(); };
  };
  EmbeddingReceivePool receiver(std::move(options));
  ASSERT_TRUE(receiver.init(kColumns, kDtype, /*shard_count=*/1));
  ScopeGuard complete(
      [&] { event_status->store(StreamEventQueryStatus::COMPLETE); });

  std::array<std::optional<EmbeddingReceivePool::Shard>, 2> empty_shards{};
  receiver.release_received_shards(empty_shards);
  EXPECT_EQ(record_calls, 0);

  constexpr char kRequest[] = "prefill-request";
  EmbeddingReceiveItem item0 = embedding(16, 1);
  EmbeddingReceiveItem item1 = embedding(16, 2);
  item1.mm_item_index = 1;
  EmbeddingReceivePreparation prepared;
  ASSERT_NO_FATAL_FAILURE(
      prepare_readable(receiver, kRequest, {item0, item1}, prepared));
  const std::array acquisitions{EmbeddingReceivePool::Acquisition{kRequest, 0},
                                EmbeddingReceivePool::Acquisition{kRequest, 1},
                                EmbeddingReceivePool::Acquisition{kRequest, 9}};
  auto shards = receiver.acquire_received_shards(acquisitions);
  ASSERT_EQ(shards.size(), 3u);
  ASSERT_TRUE(shards[0].has_value() && shards[1].has_value());
  EXPECT_FALSE(shards[2].has_value());
  EXPECT_EQ(reinterpret_cast<uint64_t>(shards[0]->slot.data_ptr()),
            prepared.targets[0].address);
  receiver.free(kRequest, /*immediate=*/true);
  // Batched release records one shared event; all ranges return once complete.
  receiver.release_received_shards(shards);
  EXPECT_EQ(record_calls, 1);
  shards.clear();
  expect_pool_full(receiver);
  event_status->store(StreamEventQueryStatus::COMPLETE);
  constexpr char kReused[] = "reused-prefill-request";
  EmbeddingReceivePreparation reused;
  ASSERT_NO_FATAL_FAILURE(
      prepare_readable(receiver, kReused, {item0, item1}, reused));
  EXPECT_EQ(reused.targets[0].address, prepared.targets[0].address);
  expect_pool_full(receiver);
  receiver.free(kReused, /*immediate=*/true);
  receiver.shutdown(std::chrono::seconds(3));
}

TEST_F(EmbeddingReceivePoolTest, ShardLayoutCoversEveryRowOnce) {
  // The last two cases leave ranks without rows: rows=3 over four ranks, and
  // rows=10 over eight, where the trailing padding spans more than one slot.
  const std::vector<std::pair<int64_t, uint32_t>> cases = {
      /*rows=*/{8, 4}, {10, 4}, {3, 4}, {10, 8}};
  constexpr int64_t kRowBytes = 16;
  for (const auto& [rows, tp] : cases) {
    const int64_t nbytes = rows * kRowBytes;
    const int64_t slot_rows = (rows + tp - 1) / tp;
    int64_t covered_rows = 0;
    int64_t covered_bytes = 0;
    for (uint32_t shard = 0; shard < tp; ++shard) {
      const auto layout = embedding_shard_layout(rows, kRowBytes, shard, tp);
      const int64_t begin = static_cast<int64_t>(shard) * slot_rows;
      EXPECT_EQ(layout.rows, rows);
      EXPECT_EQ(layout.slot_rows, slot_rows);
      EXPECT_EQ(layout.count, std::clamp<int64_t>(rows - begin, 0, slot_rows));
      EXPECT_EQ(layout.length, layout.count * kRowBytes);
      // A rank without rows addresses the end of the source, never past it.
      EXPECT_EQ(layout.source_offset, std::min(begin, rows) * kRowBytes);
      EXPECT_LE(layout.source_offset + layout.length, nbytes);
      if (layout.count > 0) {
        EXPECT_EQ(layout.source_offset, covered_bytes);
        covered_bytes += layout.length;
      }
      covered_rows += layout.count;
    }
    EXPECT_EQ(covered_rows, rows);
    EXPECT_EQ(covered_bytes, nbytes);
  }
}

TEST_F(EmbeddingReceivePoolTest, ShardedPrepareWritesOnlyOwnRows) {
  // Each TP rank owns its receive pool, so each shard prepares separately.
  const auto item = embedding(/*bytes=*/64);
  constexpr int64_t kRowBytes = sizeof(float);
  constexpr uint32_t kShards = 4;
  for (uint32_t shard = 0; shard < kShards; ++shard) {
    EmbeddingReceivePool::Options options = pool_options(16);
    options.rank = shard;
    EmbeddingReceivePool receiver(std::move(options));
    ASSERT_TRUE(receiver.init(kColumns, kDtype, kShards));
    const auto layout =
        embedding_shard_layout(item.rows, kRowBytes, shard, kShards);
    EmbeddingReceivePreparation single;
    ASSERT_NO_FATAL_FAILURE(
        prepare_readable(receiver, "shared-request", {item}, single));
    EXPECT_EQ(single.targets.front().source_offset,
              static_cast<uint64_t>(layout.source_offset));
    EXPECT_EQ(single.targets.front().length,
              static_cast<uint64_t>(layout.length));
    const std::array acquisition{
        EmbeddingReceivePool::Acquisition{"shared-request", 0}};
    auto shards = receiver.acquire_received_shards(acquisition);
    ASSERT_EQ(shards.size(), 1u);
    ASSERT_TRUE(shards.front().has_value());
    EXPECT_EQ(shards.front()->rows, item.rows);
    // Every rank reserves the same block; the real rows stay at the front.
    EXPECT_EQ(shards.front()->slot_rows, 4);
    receiver.release_received_shards(shards);
    receiver.free("shared-request", /*immediate=*/true);
    receiver.shutdown(std::chrono::seconds(1));
  }
}

TEST_F(EmbeddingReceivePoolTest, AcquisitionWithoutReceiveYieldsNoShard) {
  EmbeddingReceivePool receiver(pool_options(64));
  ASSERT_TRUE(receiver.init(kColumns, kDtype, /*shard_count=*/1));
  // Locally processed media never prepares a receive on this rank.
  const std::array acquisitions{
      EmbeddingReceivePool::Acquisition{"local-media", 0}};
  auto shards = receiver.acquire_received_shards(acquisitions);
  ASSERT_EQ(shards.size(), 1u);
  EXPECT_FALSE(shards.front().has_value());
  // Releasing an empty entry touches no range, so the whole slab stays free.
  receiver.release_received_shards(shards);
  EmbeddingReceivePreparation prepared;
  ASSERT_NO_FATAL_FAILURE(
      prepare_readable(receiver, "local-media-next", {embedding()}, prepared));
  receiver.free("local-media-next", /*immediate=*/true);
}

TEST_F(EmbeddingReceivePoolTest, FreeQuarantinesUntilTtlExpires) {
  EmbeddingReceivePool receiver(pool_options(16));
  ASSERT_TRUE(receiver.init(kColumns, kDtype, /*shard_count=*/1));
  const std::vector<EmbeddingReceiveItem> tensors = {
      {.mm_item_index = 0, .rows = 4}};
  const std::string first = "prefill-request-1";
  const std::string next = "prefill-request-2";

  const auto prepared = receiver.prepare(first, kShortQuarantineTtlMs, tensors);
  ASSERT_TRUE(prepared.status.ok());
  receiver.free(first, /*immediate=*/false);
  const auto rejected = receiver.prepare(next, kQuarantineTtlMs, tensors);
  EXPECT_EQ(rejected.status.code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_FALSE(rejected.may_hold_allocation);

  const auto reused = wait_until_prepare_succeeds(receiver, next, tensors);
  ASSERT_TRUE(reused.status.ok());
  EXPECT_EQ(reused.targets.front().address, prepared.targets.front().address);

  // Immediate free returns the range with no quarantine delay.
  receiver.free(next, /*immediate=*/true);
  const auto immediate =
      receiver.prepare("prefill-request-3", kQuarantineTtlMs, tensors);
  ASSERT_TRUE(immediate.status.ok());
  EXPECT_EQ(immediate.targets.front().address,
            prepared.targets.front().address);
  receiver.free("prefill-request-3", /*immediate=*/true);
}

TEST_F(EmbeddingReceivePoolTest, AbandonedShardQuarantinesUntilTtlExpires) {
  // Ranges align to 64 bytes, so the slab needs room for two aligned blocks
  // and nothing more; the probe below then reports a full pool.
  EmbeddingReceivePool receiver(pool_options(96));
  ASSERT_TRUE(receiver.init(kColumns, kDtype, /*shard_count=*/1));
  const std::string attach_id = "prefix-covered";
  EmbeddingReceiveItem first = embedding(16, 1);
  first.mm_item_index = 0;
  EmbeddingReceiveItem second = embedding(16, 2);
  second.mm_item_index = 1;
  const std::vector<EmbeddingReceiveItem> items = {first, second};
  const auto prepared =
      receiver.prepare(attach_id, kShortQuarantineTtlMs, items);
  ASSERT_TRUE(prepared.status.ok());
  // Only the item below the scheduled one is quarantined; the other stays open.
  receiver.release_unconsumed_shards(attach_id, /*before_mm_item_index=*/1);
  expect_pool_full(receiver);

  // The remaining open item can still be acquired and released immediately.
  const std::array acquisition{EmbeddingReceivePool::Acquisition{attach_id, 1}};
  auto shards = receiver.acquire_received_shards(acquisition);
  ASSERT_EQ(shards.size(), 1u);
  ASSERT_TRUE(shards.front().has_value());
  receiver.release_received_shards(shards);

  EmbeddingReceivePreparation reused_second;
  ASSERT_NO_FATAL_FAILURE(prepare_readable(
      receiver, "reused-second", {embedding(16)}, reused_second));
  EXPECT_EQ(reused_second.targets.front().address, prepared.targets[1].address);
  // Item 0 stays quarantined until its TTL expires.
  expect_pool_full(receiver);

  const auto reused_first =
      wait_until_prepare_succeeds(receiver, "reused-first", {embedding(16)});
  ASSERT_TRUE(reused_first.status.ok());
  EXPECT_EQ(reused_first.targets.front().address, prepared.targets[0].address);
  receiver.release_all_unconsumed_shards(attach_id);
  receiver.free(attach_id, /*immediate=*/true);
  receiver.free("reused-second", /*immediate=*/true);
  receiver.free("reused-first", /*immediate=*/true);

  // Immediate Free also reclaims already-quarantined unconsumed shards.
  const std::string settled = "settled-unconsumed";
  ASSERT_TRUE(
      receiver.prepare(settled, kQuarantineTtlMs, {first, second}).status.ok());
  receiver.release_unconsumed_shards(settled, /*before_mm_item_index=*/1);
  expect_pool_full(receiver);
  receiver.free(settled, /*immediate=*/true);
  ASSERT_TRUE(
      receiver.prepare("after-settled", kQuarantineTtlMs, items).status.ok());
  receiver.free("after-settled", /*immediate=*/true);
}

TEST_F(EmbeddingReceivePoolTest, InvalidManifestHoldsNoAllocation) {
  EmbeddingReceivePool receiver(pool_options(64));
  ASSERT_TRUE(receiver.init(kColumns, kDtype, /*shard_count=*/1));
  const auto empty = receiver.prepare("empty-manifest", kQuarantineTtlMs, {});
  EXPECT_EQ(empty.status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_FALSE(empty.may_hold_allocation);
  const auto zero_ttl =
      receiver.prepare("zero-ttl", /*quarantine_ttl_ms=*/0, {embedding()});
  EXPECT_EQ(zero_ttl.status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_FALSE(zero_ttl.may_hold_allocation);
  const auto duplicate = receiver.prepare(
      "duplicate-index", kQuarantineTtlMs, {embedding(), embedding()});
  EXPECT_EQ(duplicate.status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_FALSE(duplicate.may_hold_allocation);
  // An empty shard group has no valid position and is refused when built.
  EmbeddingReceivePool bad_shard(pool_options(64));
  EXPECT_FALSE(bad_shard.init(kColumns, kDtype, /*shard_count=*/0));
}

TEST_F(EmbeddingReceivePoolTest, ShardPositionFoldsTheGlobalRankIntoItsGroup) {
  // Rank 5 is the second slot of a four-rank group, so its shard position is
  // 1 even though it is not the process-wide rank.
  EmbeddingReceivePool::Options options = pool_options(16);
  options.rank = 5;
  EmbeddingReceivePool receiver(std::move(options));
  ASSERT_TRUE(receiver.init(kColumns, kDtype, /*shard_count=*/4));
  const auto item = embedding(/*bytes=*/64);
  EmbeddingReceivePreparation prepared;
  ASSERT_NO_FATAL_FAILURE(
      prepare_readable(receiver, "folded-request", {item}, prepared));
  // Rank 5 folds into slot 1 of a four-rank group, so its writable block starts
  // one slot past the source's first row.
  const auto layout =
      embedding_shard_layout(item.rows,
                             /*row_bytes=*/static_cast<int64_t>(sizeof(float)),
                             /*shard_index=*/1,
                             /*shard_count=*/4);
  EXPECT_GT(layout.source_offset, 0);
  EXPECT_EQ(prepared.targets.front().source_offset,
            static_cast<uint64_t>(layout.source_offset));
  const std::array acquisition{
      EmbeddingReceivePool::Acquisition{"folded-request", 0}};
  auto shards = receiver.acquire_received_shards(acquisition);
  ASSERT_EQ(shards.size(), 1u);
  ASSERT_TRUE(shards.front().has_value());
  EXPECT_EQ(shards.front()->shard_count, 4u);
  receiver.release_received_shards(shards);
  receiver.free("folded-request", /*immediate=*/true);
  receiver.shutdown(std::chrono::seconds(1));
}

TEST_F(EmbeddingReceivePoolTest,
       RebuildShardsUnpacksContiguousExactRowsWithoutPinningGatherBuffer) {
  constexpr uint32_t kShards = 4;
  constexpr int64_t kCols = 3;
  const auto options = torch::TensorOptions().dtype(torch::kFloat32);

  auto make_source = [&](int64_t rows, float base) {
    return torch::arange(rows * kCols, options).reshape({rows, kCols}) + base;
  };
  auto run_tp4_rebuild = [&](const std::vector<torch::Tensor>& sources,
                             torch::Tensor* captured_gathered) {
    std::vector<std::vector<torch::Tensor>> rank_slots(kShards);
    std::vector<EmbeddingReceivePool::Shard> rank0_shards;
    rank0_shards.reserve(sources.size());
    for (size_t item = 0; item < sources.size(); ++item) {
      const int64_t rows = sources[item].size(0);
      const int64_t row_bytes = kCols * static_cast<int64_t>(sizeof(float));
      for (uint32_t rank = 0; rank < kShards; ++rank) {
        const auto layout =
            embedding_shard_layout(rows, row_bytes, rank, kShards);
        torch::Tensor slot =
            torch::full({layout.slot_rows, kCols}, -999.0f, options);
        if (layout.count > 0) {
          const int64_t start_row = layout.source_offset / row_bytes;
          slot.narrow(/*dim=*/0, /*start=*/0, /*length=*/layout.count)
              .copy_(sources[item].narrow(
                  /*dim=*/0, /*start=*/start_row, /*length=*/layout.count));
        }
        rank_slots[rank].emplace_back(slot);
        if (rank == 0) {
          rank0_shards.emplace_back(EmbeddingReceivePool::Shard{
              .attach_id = "attach",
              .mm_item_index = static_cast<uint32_t>(item),
              .slot = slot,
              .rows = rows,
              .slot_rows = layout.slot_rows,
              .shard_count = kShards});
        }
      }
    }
    int32_t collective_calls = 0;
    auto rebuilt = rebuild_received_embedding_shards(
        rank0_shards, [&](const torch::Tensor& contribution) {
          ++collective_calls;
          std::vector<torch::Tensor> stacked;
          stacked.reserve(kShards);
          for (uint32_t rank = 0; rank < kShards; ++rank) {
            stacked.emplace_back(rank_slots[rank].size() == 1
                                     ? rank_slots[rank].front()
                                     : torch::cat(rank_slots[rank], /*dim=*/0));
          }
          EXPECT_TRUE(torch::equal(contribution, stacked.front()));
          torch::Tensor gathered = torch::stack(stacked, /*dim=*/0);
          if (captured_gathered != nullptr) {
            *captured_gathered = gathered;
          }
          return gathered;
        });
    EXPECT_EQ(collective_calls, 1);
    return rebuilt;
  };

  // [1, 4] slot_rows: item0 has slot_rows == 1 (3 valid rows), item1 has 15.
  // Previously narrow(1, 0, 1).reshape({-1, C}) returned a non-contiguous view
  // pinning the entire 20-row gathered buffer.
  {
    const std::vector<torch::Tensor> sources = {
        make_source(/*rows=*/3, /*base=*/0.0f),
        make_source(/*rows=*/15, /*base=*/100.0f)};
    torch::Tensor gathered;
    const auto rebuilt = run_tp4_rebuild(sources, &gathered);
    ASSERT_EQ(rebuilt.size(), 2u);
    for (size_t index = 0; index < sources.size(); ++index) {
      EXPECT_TRUE(rebuilt[index].is_contiguous());
      EXPECT_TRUE(torch::equal(rebuilt[index], sources[index]));
      EXPECT_EQ(rebuilt[index].storage().nbytes(),
                static_cast<size_t>(sources[index].nbytes()));
      EXPECT_NE(rebuilt[index].storage().data(), gathered.storage().data());
    }
    EXPECT_NE(rebuilt[0].storage().data(), rebuilt[1].storage().data());
  }

  // [3] single-item fast path stays zero-copy and contiguous.
  {
    const std::vector<torch::Tensor> sources = {
        make_source(/*rows=*/10, /*base=*/50.0f)};
    torch::Tensor gathered;
    const auto rebuilt = run_tp4_rebuild(sources, &gathered);
    ASSERT_EQ(rebuilt.size(), 1u);
    EXPECT_TRUE(rebuilt.front().is_contiguous());
    EXPECT_TRUE(torch::equal(rebuilt.front(), sources.front()));
    EXPECT_EQ(rebuilt.front().storage().data(), gathered.storage().data());
  }
}

TEST_F(EmbeddingReceivePoolTest,
       CacheDeduplicatesSameBatchKeysInOrderAndFreeFencesLatePrepare) {
  EmbeddingReceivePool receiver(pool_options(256));
  ASSERT_TRUE(receiver.init(kColumns, kDtype, /*shard_count=*/1));
  const std::string attach_id = "req-n2";
  EmbeddingReceiveItem first = embedding(16, 1);
  first.mm_item_index = 0;
  EmbeddingReceiveItem second = embedding(16, 2);
  second.mm_item_index = 1;
  const auto prepared =
      receiver.prepare(attach_id, kQuarantineTtlMs, {first, second});
  ASSERT_TRUE(prepared.status.ok());

  // Two expanded sequences (n=2) share the same attach_id and mm_item_index in
  // one batch. Deduplication preserves first-seen order so all TP ranks pack
  // identically and never acquire the same shard twice.
  ReceivedEmbeddingCache cache;
  const std::array requested{EmbeddingReceivePool::Acquisition{attach_id, 1},
                             EmbeddingReceivePool::Acquisition{attach_id, 0},
                             EmbeddingReceivePool::Acquisition{attach_id, 1},
                             EmbeddingReceivePool::Acquisition{attach_id, 0}};
  const auto missing = cache.collect_missing(requested);
  ASSERT_EQ(missing.size(), 2u);
  EXPECT_EQ(missing[0].mm_item_index, 1u);
  EXPECT_EQ(missing[1].mm_item_index, 0u);

  auto raw_shards = receiver.acquire_received_shards(missing);
  ASSERT_EQ(raw_shards.size(), 2u);
  ASSERT_TRUE(raw_shards[0].has_value() && raw_shards[1].has_value());
  const std::vector<EmbeddingReceivePool::Shard> acquired = {*raw_shards[0],
                                                             *raw_shards[1]};
  auto rebuilt =
      rebuild_received_embedding_shards(acquired, /*allgather=*/nullptr);
  cache.insert_batch(acquired, std::move(rebuilt));
  receiver.release_received_shards(raw_shards);
  EXPECT_TRUE(cache.collect_missing(requested).empty());

  receiver.free(attach_id, /*immediate=*/true);
  cache.erase_request(attach_id);
  EXPECT_FALSE(cache.find(attach_id, 0).has_value());
  EXPECT_FALSE(cache.find(attach_id, 1).has_value());

  // Unseen Free fences a delayed Prepare; FIFO eviction bounds tombstones.
  receiver.free("timed-out-attach", /*immediate=*/true);
  const auto late =
      receiver.prepare("timed-out-attach", kQuarantineTtlMs, {first});
  EXPECT_EQ(late.status.code(), StatusCode::UNAVAILABLE);
  EXPECT_FALSE(late.may_hold_allocation);
  for (size_t i = 0; i < 4100; ++i) {
    receiver.free("uncertain-" + std::to_string(i), /*immediate=*/true);
  }
  ASSERT_TRUE(
      receiver.prepare("fresh-attach", kQuarantineTtlMs, {first}).status.ok());
  receiver.free("fresh-attach", /*immediate=*/true);
}

TEST_F(EmbeddingReceivePoolTest, BatchReleaseUnconsumedAndFindBatch) {
  // Single-item slab: release_unconsumed_shards_batch quarantines until TTL,
  // after which a follow-up prepare reuses the range.
  EmbeddingReceivePool receiver(pool_options(16));
  ASSERT_TRUE(receiver.init(kColumns, kDtype, /*shard_count=*/1));
  ASSERT_TRUE(
      receiver.prepare("active-1", kShortQuarantineTtlMs, {embedding(16, 1)})
          .status.ok());
  expect_pool_full(receiver);

  const std::array<std::string, 1> release_all{"active-1"};
  receiver.release_unconsumed_shards_batch({}, release_all);
  expect_pool_full(receiver);
  std::this_thread::sleep_for(
      std::chrono::milliseconds(kShortQuarantineTtlMs + 10));

  ASSERT_TRUE(
      receiver.prepare("reused-2", kShortQuarantineTtlMs, {embedding(16, 2)})
          .status.ok());

  ReceivedEmbeddingCache cache;
  const std::array queries{EmbeddingReceivePool::Acquisition{"reused-2", 0},
                           EmbeddingReceivePool::Acquisition{"missing", 0}};
  auto raw_shards = receiver.acquire_received_shards(
      std::span<const EmbeddingReceivePool::Acquisition>(queries.data(), 1));
  ASSERT_EQ(raw_shards.size(), 1u);
  ASSERT_TRUE(raw_shards[0].has_value());
  const std::vector<EmbeddingReceivePool::Shard> acquired = {*raw_shards[0]};
  cache.insert_batch(
      acquired,
      rebuild_received_embedding_shards(acquired, /*allgather=*/nullptr));
  receiver.release_received_shards(raw_shards);

  const auto found = cache.find_batch(queries);
  ASSERT_EQ(found.size(), 2u);
  EXPECT_TRUE(found[0].has_value());
  EXPECT_FALSE(found[1].has_value());
  receiver.free("reused-2", /*immediate=*/true);
}

}  // namespace
}  // namespace xllm
