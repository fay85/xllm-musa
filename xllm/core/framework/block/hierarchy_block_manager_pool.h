/* Copyright 2025-2026 The xLLM Authors.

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

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "block_manager_pool.h"
#include "composite_block_manager.h"
#include "core/framework/block/block.h"
#include "core/util/blockingconcurrentqueue.h"

namespace xllm {

// OffloadBlockPair maps one HBM source block to one or more Host destination
// blocks according to the HBM/Host block-size ratio (1:1 for non-split KV /
// SWA / LINEAR, or 1:N where N = hbm_block_size / host_block_size for split
// KV). Positional slot dsts[i] corresponds to token stripe i when dsts.size()
// > 1; an invalid Block{} marks a stripe already cached on Host.
struct OffloadBlockPair {
  Block src;
  std::vector<Block> dsts;
  BlockType block_type = BlockType::KV;
  size_t checkpoint_row = 0;
};

// LoadBlockPair maps one or more Host source blocks to one HBM destination
// block according to the HBM/Host block-size ratio (1:1 for non-split KV /
// SWA / LINEAR, or N:1 where N = hbm_block_size / host_block_size for split
// KV). Positional slot srcs[i] corresponds to token stripe i when srcs.size()
// > 1.
struct LoadBlockPair {
  std::vector<Block> srcs;
  Block dst;
  BlockType block_type = BlockType::KV;
};

class HierarchyBlockManagerPool : public BlockManagerPool {
 public:
  using OffloadBlockPairQueue =
      moodycamel::BlockingConcurrentQueue<OffloadBlockPair>;

  explicit HierarchyBlockManagerPool(BlockManagerPool::Options options);
  ~HierarchyBlockManagerPool() override;

  bool allocate(Sequence* sequence, size_t num_tokens) override;
  bool try_allocate(Sequence* sequence) override;

  void allocate_shared(Sequence* sequence) override;
  std::vector<PrefixCacheHit> prefix_hit_tokens_per_dp(
      const Sequence& sequence,
      const std::vector<size_t>& ranks) const override;
  bool needs_shared_reprobe(Sequence* sequence) const override {
    return should_probe_prefix_cache(sequence);
  }
  bool supports_host_cache_restore() const override { return true; }
  StoreProbeManifest store_probe_manifest(
      const StoreProbeKeyGroups& keys) const override;
  bool has_pending_async_block_release() const override;

  void deallocate(Sequence* sequence) override;
  void reset_prefix_cache() override;

  // Pure block/pair data-access APIs consumed by HierarchyCacheCoordinator.
  size_t dp_size() const { return host_block_managers_.size(); }
  CompositeBlockManager* host_manager_for_dp(size_t dp_rank) const;
  int32_t resolve_dp_rank(Sequence* sequence);
  void apply_host_swa_prefix_replay_cursor(size_t dp_rank,
                                           Sequence* sequence) const;
  std::vector<LoadBlockPair> take_pending_load_pairs(size_t dp_rank);
  std::vector<OffloadBlockPair> take_pending_offload_pairs(size_t dp_rank);
  bool has_pending_offload_pairs() const;

 private:
  friend class HierarchyPoolTestPeer;

  void collect_load_pairs(Sequence* sequence);
  void collect_offload_pairs(Sequence* sequence);
  bool should_probe_prefix_cache(Sequence* sequence) const;

 private:
  std::vector<std::shared_ptr<CompositeBlockManager>> host_block_managers_;

  // Per-DP Host -> HBM load pairs (drained atomically per step) and HBM ->
  // Host offload pairs (queued from allocate/deallocate, drained
  // incrementally).
  std::vector<std::vector<LoadBlockPair>> pending_load_pairs_;
  std::vector<OffloadBlockPairQueue> pending_offload_pairs_;
};

}  // namespace xllm
