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

#include "core/framework/kv_cache/host_cache_shared_arena.h"

#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "core/forked_rank_session.h"
#include "core/framework/kv_cache/host_cache_plan.h"
#include "core/framework/kv_cache/host_cache_plane_layout.h"
#include "core/framework/kv_cache/kv_cache_utils.h"

namespace xllm {
namespace {

std::string unique_instance_key() {
  static int32_t sequence = 0;
  ++sequence;
  return "host-cache-arena-test-" +
         std::to_string(static_cast<int64_t>(::getpid())) + "-" +
         std::to_string(sequence);
}

TEST(HostCachePlaneLayoutTest, ElectsLocalWritersAndDetectsMissingRanges) {
  LogicalShardDescriptor head0;
  head0.spans.emplace_back(
      LogicalSpan{.logical_tensor = "key", .bytes_per_region = 8});
  LogicalShardDescriptor head1 = head0;
  head1.spans.front().logical_offset_bytes = 8;

  const auto shards = plan_host_cache_plane(
      {{0, 0, head0}, {1, 0, head0}, {2, 0, head1}, {3, 0, head1}},
      /*bytes_per_block=*/8,
      /*token_stripe_count=*/1,
      /*replicated_indexer=*/false);
  EXPECT_EQ(select_host_cache_plane_writers(shards, 0, 2),
            (std::vector<size_t>{0, 4}));
  EXPECT_EQ(select_host_cache_plane_writers(shards, 2, 4),
            (std::vector<size_t>{4, 2}));

  const auto tokens = plan_host_cache_plane(
      {{0, 0, head0}, {1, 0, head0}, {2, 1, head0}, {3, 1, head0}},
      /*bytes_per_block=*/8,
      /*token_stripe_count=*/2,
      /*replicated_indexer=*/false);
  EXPECT_EQ(select_host_cache_plane_writers(tokens, 0, 2),
            (std::vector<size_t>{0, 4}));
  EXPECT_EQ(select_host_cache_plane_writers(tokens, 2, 4),
            (std::vector<size_t>{4, 2}));

  const auto replicas = plan_host_cache_plane(
      {{0, 0, head0}, {1, 0, head0}, {2, 0, head0}, {3, 0, head0}},
      /*bytes_per_block=*/8,
      /*token_stripe_count=*/1,
      /*replicated_indexer=*/true);
  EXPECT_EQ(select_host_cache_plane_writers(replicas, 0, 2),
            (std::vector<size_t>{0}));
  EXPECT_EQ(select_host_cache_plane_writers(replicas, 2, 4),
            (std::vector<size_t>{2}));
}

TEST(HostCachePlaneLayoutTest, PacksAllConvComponentsInEachStateRow) {
  LogicalShardDescriptor head0;
  head0.kind = LogicalShardKind::COMPOSITE;
  const std::vector<std::string> components{
      "conv_key_a", "conv_key_b", "conv_value"};
  for (size_t index = 0; index < components.size(); ++index) {
    head0.spans.emplace_back(LogicalSpan{.logical_tensor = components[index],
                                         .physical_offset_bytes = index,
                                         .bytes_per_region = 1,
                                         .repeat_count = 2,
                                         .logical_stride_bytes = 2,
                                         .physical_stride_bytes = 3});
  }
  LogicalShardDescriptor head1 = head0;
  for (LogicalSpan& span : head1.spans) {
    span.logical_offset_bytes = 1;
  }

  const auto layout = plan_host_cache_plane({{0, 0, head0}, {1, 0, head1}},
                                            /*bytes_per_block=*/6,
                                            /*token_stripe_count=*/1,
                                            /*replicated_indexer=*/false,
                                            /*packed_rows=*/2);
  for (size_t head = 0; head < 2; ++head) {
    const auto& copies = layout.copies_by_stripe.at(head);
    ASSERT_EQ(copies.size(), 1U);
    const HostCacheCopyRegion& copy = copies.front();
    EXPECT_EQ(copy.rows, 6U);
    EXPECT_EQ(copy.host_stride, 2U);
    EXPECT_EQ(copy.bytes, 1U);
    EXPECT_TRUE(copy.write_host);
    for (size_t index = 0; index < copy.rows; ++index) {
      EXPECT_EQ(copy.host_offset + index * copy.host_stride, index * 2 + head);
      EXPECT_EQ(copy.device_offset + index * copy.bytes, index);
    }
  }
}

class HostMemoryBudgetTest : public ::testing::Test {
 protected:
  void SetUp() override {
    char path[] = "/tmp/xllm-host-budget-XXXXXX";
    ASSERT_NE(mkdtemp(path), nullptr);
    root_ = path;
    proc_ = root_ / "proc";
    mount_ = root_ / "cgroup";
    std::filesystem::create_directories(proc_ / "self");
    std::filesystem::create_directories(mount_ / "parent/worker");
    std::ofstream(proc_ / "self/cgroup") << "0::/parent/worker\n";
    std::ofstream(proc_ / "self/mountinfo")
        << "1 0 0:1 / " << mount_.string() << " rw - cgroup2 cgroup rw\n";
    std::ofstream(mount_ / "cgroup.controllers") << "memory\n";
    std::ofstream(mount_ / "parent/memory.max") << "max\n";
    std::ofstream(mount_ / "parent/worker/memory.max") << "max\n";
    std::ofstream(proc_ / "meminfo")
        << "MemTotal: 1000 kB\nMemFree: 5 kB\nMemAvailable: 400 kB\n";
  }

  void TearDown() override {
    if (!root_.empty()) {
      std::filesystem::remove_all(root_);
    }
  }

  std::filesystem::path root_;
  std::filesystem::path proc_;
  std::filesystem::path mount_;
};

TEST_F(HostMemoryBudgetTest, UsesHostHeadroomOnlyWithoutFiniteLimits) {
  EXPECT_EQ(detail::available_host_cache_bytes(0.75, proc_, mount_),
            150 * 1024U);
  EXPECT_EQ(detail::available_host_cache_bytes(0.5, proc_, mount_), 0U);

  std::ofstream(mount_ / "memory.max") << "100000\n";
  std::ofstream(mount_ / "memory.current") << "60000\n";
  std::ofstream(mount_ / "parent/memory.max") << "80000\n";
  std::ofstream(mount_ / "parent/memory.current") << "55000\n";
  EXPECT_EQ(detail::available_host_cache_bytes(0.75, proc_, mount_), 5000U);
}

TEST_F(HostMemoryBudgetTest, RejectsUnknownOrHiddenV2Limits) {
  const auto limit = mount_ / "parent/memory.max";
  std::filesystem::remove(limit);
  EXPECT_DEATH(detail::available_host_cache_bytes(0.75, proc_, mount_),
               "Cannot open memory counter.*parent/memory.max");
  std::ofstream(limit) << "123oops\n";
  EXPECT_DEATH(detail::available_host_cache_bytes(0.75, proc_, mount_),
               "Invalid memory counter.*parent/memory.max.*123oops");

  std::ofstream(proc_ / "self/cgroup") << "0::/\n";
  std::ofstream(mount_ / "cgroup.type") << "domain\n";
  std::ofstream(mount_ / "memory.max") << "max\n";
  EXPECT_DEATH(detail::available_host_cache_bytes(0.75, proc_, mount_),
               "no finite memory.max and its ancestors are hidden");
}

TEST_F(HostMemoryBudgetTest, ChecksV1HierarchyBeforeUsingHostMemory) {
  std::ofstream(proc_ / "self/cgroup") << "0::/parent/worker\n1:memory:/\n";
  const auto v1 = mount_ / "memory";
  std::filesystem::create_directory(v1);
  std::ofstream(proc_ / "self/mountinfo", std::ios::app)
      << "2 0 0:2 / " << v1.string() << " rw - cgroup cgroup rw,memory\n";
  const size_t page_size = static_cast<size_t>(host_page_size());
  const size_t unlimited =
      std::numeric_limits<long>::max() / page_size * page_size;
  std::ofstream(v1 / "memory.limit_in_bytes") << unlimited << "\n";
  std::ofstream(v1 / "memory.stat")
      << "cache 0\nhierarchical_memory_limit " << unlimited << "\n";
  std::ofstream(mount_ / "parent/memory.max") << "123\n";
  EXPECT_EQ(detail::available_host_cache_bytes(0.75, proc_, mount_),
            150 * 1024U);

  // The namespace root can appear as "/" even with a limited ancestor.
  std::ofstream(v1 / "memory.stat") << "hierarchical_memory_limit 65536\n";
  EXPECT_DEATH(detail::available_host_cache_bytes(0.75, proc_, mount_),
               "finite cgroup v1 ancestor limit");
  std::ofstream(v1 / "memory.stat") << "cache 0\n";
  EXPECT_DEATH(detail::available_host_cache_bytes(0.75, proc_, mount_),
               "Missing hierarchical_memory_limit");
}

TEST(HostCachePlanTest, FitsWholeGroupsBeyondLocalDpCapacity) {
  HostCachePlan plan;
  plan.block_counts = {{BlockType::KV, 10}, {BlockType::LINEAR, 2}};
  const auto ratios =
      host_cache_block_ratios(plan, /*kv_width=*/256, /*prefill_chunk=*/1024);
  EXPECT_EQ(ratios,
            (CacheBlockCounts{{BlockType::KV, 4}, {BlockType::LINEAR, 1}}));
  const int64_t base = host_cache_base_groups(plan.block_counts, ratios);
  EXPECT_EQ(base, 3);
  const auto aligned_bytes = [](int64_t groups) -> size_t {
    const size_t kv_pages = (groups * 4 + 2) / 3;
    const size_t linear_pages = (groups + 1) / 2;
    return (kv_pages + linear_pages) * 4096;
  };
  EXPECT_EQ(host_cache_groups_for_budget(10 * 4096, base, aligned_bytes), 5);
  EXPECT_DEATH(
      host_cache_groups_for_budget(aligned_bytes(base), base, aligned_bytes),
      "must fit more than the base groups");
}

TEST(HostCachePlanTest, BudgetsOneSlidingWindowPerPrefillChunk) {
  HostCachePlan plan;
  plan.block_counts = {{BlockType::KV, 35680}, {BlockType::SWA, 584}};
  plan.window_block_size = 128;
  plan.window_size = 128;
  const auto ratios =
      host_cache_block_ratios(plan, /*kv_width=*/128, /*prefill_chunk=*/8192);
  EXPECT_EQ(ratios,
            (CacheBlockCounts{{BlockType::KV, 64}, {BlockType::SWA, 1}}));
  EXPECT_EQ(host_cache_base_groups(plan.block_counts, ratios), 584);

  plan.window_size = 129;
  EXPECT_EQ(host_cache_block_ratios(plan, 128, 8192).at(BlockType::SWA), 2);
}

TEST(HostCacheSharedArenaTest, CanonicalRanksShareSlotContents) {
  const std::string key = unique_instance_key();
  const size_t bytes =
      HostCacheSharedArena::allocation_bytes({32}, torch::kUInt8);
  HostCacheSharedArena rank0(key, 0, 2, bytes, "canonical-layout-v1");
  HostCacheSharedArena rank1(
      key, 1, 2, /*payload_bytes=*/0, "canonical-layout-v1");
  EXPECT_EQ(rank1.payload_bytes(), rank0.payload_bytes());
  torch::Tensor rank0_tensor = rank0.allocate({32}, torch::kUInt8);
  torch::Tensor rank1_tensor = rank1.allocate({32}, torch::kUInt8);

  rank0_tensor.fill_(0x6b);
  EXPECT_EQ(rank1_tensor[0].item<uint8_t>(), 0x6b);
  rank1_tensor[1].fill_(0x2c);
  EXPECT_EQ(rank0_tensor[1].item<uint8_t>(), 0x2c);
}

TEST(HostCacheSharedArenaTest, LastProcessReleasesNameAfterCreatorExits) {
  const std::string key = unique_instance_key();
  const size_t bytes =
      HostCacheSharedArena::allocation_bytes({32}, torch::kUInt8);
  std::unique_ptr<HostCacheSharedArena> owner;
  test::ForkedRankSession creator(
      /*ranks=*/1,
      /*port=*/0,
      {{"create",
        [&](int32_t /*rank*/, int32_t /*port*/) {
          owner = std::make_unique<HostCacheSharedArena>(
              key, 0, 2, bytes, "layout");
          owner->allocate({32}, torch::kUInt8).fill_(42);
          return 0;
        }}},
      [&owner] { owner.reset(); });
  const auto started = creator.run("create");
  ASSERT_EQ(started.status, test::ForkedRankSession::Status::PASSED)
      << started.message;
  {
    HostCacheSharedArena peer(key, 1, 2, 0, "layout");
    torch::Tensor slot = peer.allocate({32}, torch::kUInt8);
    const auto exited = creator.close();
    ASSERT_EQ(exited.status, test::ForkedRankSession::Status::PASSED)
        << exited.message;
    EXPECT_EQ(slot[0].item<uint8_t>(), 42);
    slot[0].fill_(43);
    HostCacheSharedArena reader(key, 1, 2, 0, "layout");
    EXPECT_EQ(reader.allocate({32}, torch::kUInt8)[0].item<uint8_t>(), 43);
  }
  // O_EXCL creation can succeed again only after the last peer unlinks.
  HostCacheSharedArena replacement(key, 0, 2, bytes, "layout");
}

}  // namespace
}  // namespace xllm
