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

#include "hierarchy_block_manager_pool.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <utility>

#include "block_manager_impl.h"
#include "composite_block_manager.h"
#include "concurrent_block_manager_impl.h"
#include "core/framework/block/block_utils.h"
#include "core/framework/config/scheduler_config.h"
#include "core/util/utils.h"
#include "linear_state_block_manager.h"
#include "sliding_window_block_manager.h"

namespace xllm {

namespace {

// Logical KV token length held or tracked on Host (before SWA replay rewind).
// Under SWA prefix replay, host_state.shared_tokens_num() retains the full
// matched Host KV hit while host_state.kv_cache_tokens_num() holds the
// replay-adjusted execution cursor (aligned_hit - window).
size_t host_kv_tokens_num(const KVCacheState& host_state) {
  return std::max(host_state.kv_cache_tokens_num(),
                  host_state.shared_tokens_num());
}

size_t device_kv_block_size(const CompositeBlockManager& device_manager) {
  const auto kv_it = device_manager.leaf_entries().find(BlockType::KV);
  CHECK(kv_it != device_manager.leaf_entries().end() &&
        kv_it->second.leaf != nullptr)
      << "Host offload requires a KV leaf";
  return kv_it->second.leaf->block_size();
}

size_t pending_host_load_kv_tokens(const CompositeBlockManager& device_manager,
                                   const Sequence& sequence) {
  const size_t replay_tokens = device_manager.swa_prefix_replay_tokens();
  if (replay_tokens == 0 || sequence.host_kv_state().kv_cache_tokens_num() <=
                                sequence.kv_state().kv_cache_tokens_num()) {
    return 0;
  }
  const size_t unit_size = device_kv_block_size(device_manager);
  return (host_kv_tokens_num(sequence.host_kv_state()) / unit_size) * unit_size;
}

void apply_host_swa_prefix_replay_cursor_impl(
    const CompositeBlockManager& device_manager,
    Sequence& sequence) {
  const size_t replay_tokens = device_manager.swa_prefix_replay_tokens();
  if (replay_tokens == 0 ||
      sequence.cache_allocation_mode() == CacheAllocationMode::DECODE_RECEIVE) {
    return;
  }
  KVCacheState& host_state = sequence.host_kv_state();
  const size_t shared_tokens = host_state.shared_tokens_num();
  if (shared_tokens == 0) {
    return;
  }
  const size_t unit_size = device_kv_block_size(device_manager);
  const size_t aligned_host_tokens = (shared_tokens / unit_size) * unit_size;
  if (aligned_host_tokens <= replay_tokens) {
    // A Host KV hit within one SWA window saves zero compute after replay;
    // drop the Host blocks while keeping prefix_cache_matched() set.
    host_state.reset();
    host_state.set_prefix_cache_matched();
    return;
  }
  host_state.set_kv_cache_tokens_num(aligned_host_tokens - replay_tokens);
}

void clear_host_blocks(KVCacheState& host_state) {
  for (const auto& [type, blocks] : host_state.blocks()) {
    if (blocks.empty()) {
      continue;
    }
    for (Block& block : *host_state.mutable_blocks(type)) {
      if (block.is_valid()) {
        block = Block{};
      }
    }
    host_state.set_shared_blocks_num(type, 0);
  }
}

size_t leaf_block_ratio(const BlockManager& device_leaf,
                        const BlockManager& host_leaf) {
  const size_t hbm_block_size = device_leaf.block_size();
  const size_t host_block_size = host_leaf.block_size();
  CHECK_GT(host_block_size, 0u);
  CHECK_GE(hbm_block_size, host_block_size);
  CHECK_EQ(hbm_block_size % host_block_size, 0u);
  return hbm_block_size / host_block_size;
}

bool all_blocks_valid(Slice<Block> blocks, size_t begin, size_t end) {
  if (end > blocks.size()) {
    return false;
  }
  for (size_t i = begin; i < end; ++i) {
    if (!blocks[i].is_valid()) {
      return false;
    }
  }
  return true;
}

// Wrap a leaf in the concurrency adapter when the D2H offload callback frees
// blocks off-thread. Host-offload leaves always need this wrap.
std::unique_ptr<BlockManager> wrap_for_offload(
    std::unique_ptr<BlockManagerImpl> l,
    bool need_concurrent) {
  if (need_concurrent) {
    return std::make_unique<ConcurrentBlockManagerImpl>(std::move(l));
  }
  return l;
}

std::optional<std::vector<Block>> allocate_offload_dsts(Sequence& sequence,
                                                        BlockManager& host_leaf,
                                                        size_t begin_block,
                                                        size_t end_block,
                                                        bool skip_cached) {
  if (end_block <= begin_block) {
    return std::vector<Block>{};
  }
  const LeafBlockHashes hashes = compute_leaf_block_hashes(sequence, host_leaf);
  if (end_block > hashes.size()) {
    return std::nullopt;
  }
  const Slice<XXH3Key> range = hashes.slice().slice(begin_block, end_block);
  const std::vector<uint8_t> existing_hits =
      skip_cached && host_leaf.options().enable_prefix_cache()
          ? host_leaf.probe_prefix_hits(range)
          : std::vector<uint8_t>{};
  const size_t count = end_block - begin_block;
  size_t needed = 0;
  for (size_t i = 0; i < count; ++i) {
    if (i < existing_hits.size() && existing_hits[i] != 0) {
      continue;
    }
    ++needed;
  }
  std::vector<Block> result(count);
  if (needed == 0) {
    return result;
  }
  std::vector<Block> allocated = host_leaf.allocate(needed);
  if (allocated.size() != needed) {
    return std::nullopt;
  }
  size_t cursor = 0;
  for (size_t i = 0; i < count; ++i) {
    if (i < existing_hits.size() && existing_hits[i] != 0) {
      continue;
    }
    Block& dst = allocated[cursor++];
    dst.set_hash_value(range[i].data);
    result[i] = std::move(dst);
  }
  CHECK_EQ(cursor, allocated.size());
  return result;
}

// Allocates Host offload destinations for HBM blocks [begin_hbm, end_hbm) at
// HBM/Host block-size ratio (each stamped with its content hash by the leaf),
// and enqueues non-empty 1:N OffloadBlockPairs. Returns false on Host block
// shortage or invalid source blocks.
bool enqueue_range_offload_pairs(
    Sequence& sequence,
    BlockManager& host_leaf,
    size_t begin_hbm,
    size_t end_hbm,
    HierarchyBlockManagerPool::OffloadBlockPairQueue& queue) {
  const BlockType type = host_leaf.block_type();
  const Slice<Block> hbm_blocks = sequence.kv_state().blocks(type);
  if (end_hbm <= begin_hbm ||
      !all_blocks_valid(hbm_blocks, begin_hbm, end_hbm)) {
    return false;
  }
  const size_t host_block_size = host_leaf.block_size();
  const size_t hbm_block_size = hbm_blocks[begin_hbm].size();
  CHECK_GT(host_block_size, 0u);
  CHECK_GE(hbm_block_size, host_block_size);
  CHECK_EQ(hbm_block_size % host_block_size, 0u);
  const size_t ratio = hbm_block_size / host_block_size;

  std::optional<std::vector<Block>> host_dsts = allocate_offload_dsts(
      sequence, host_leaf, begin_hbm * ratio, end_hbm * ratio, ratio > 1);
  if (!host_dsts.has_value()) {
    return false;
  }
  std::vector<OffloadBlockPair> pairs;
  pairs.reserve(end_hbm - begin_hbm);
  for (size_t hbm_idx = begin_hbm; hbm_idx < end_hbm; ++hbm_idx) {
    const auto stripe_begin =
        host_dsts->begin() +
        static_cast<std::ptrdiff_t>((hbm_idx - begin_hbm) * ratio);
    const auto stripe_end = stripe_begin + static_cast<std::ptrdiff_t>(ratio);
    if (std::any_of(stripe_begin, stripe_end, [](const Block& block) {
          return block.is_valid();
        })) {
      pairs.emplace_back(OffloadBlockPair{
          hbm_blocks[hbm_idx],
          std::vector<Block>(std::make_move_iterator(stripe_begin),
                             std::make_move_iterator(stripe_end)),
          type,
          0});
    }
  }
  if (pairs.empty()) {
    return true;
  }
  return queue.enqueue_bulk(std::make_move_iterator(pairs.begin()),
                            pairs.size());
}

struct OffloadCheckpoint {
  size_t tokens = 0;
  size_t size = 0;
  bool is_decode = false;
};

OffloadCheckpoint resolve_offload_checkpoint(const Sequence& sequence,
                                             size_t host_cached_tokens,
                                             size_t offloaded_tokens,
                                             size_t confirmed_tokens,
                                             size_t prompt_tokens,
                                             bool received_decode_prefix,
                                             size_t kv_block_size) {
  // SWA and LINEAR checkpoints follow the prompt tail first, then the decode
  // chunk grid once confirmed HBM progress passes the prompt.
  const int32_t chunk_size =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  const size_t tail_align =
      SchedulerConfig::get_instance().resolve_linear_checkpoint_align_size(
          kv_block_size);
  const size_t prompt_tail_checkpoint =
      sequence.num_prompt_tokens() / tail_align * tail_align;
  const bool emit_prompt_tail = !received_decode_prefix &&
                                prompt_tail_checkpoint > host_cached_tokens &&
                                prompt_tail_checkpoint <= offloaded_tokens;
  const bool is_decode_checkpoint =
      !emit_prompt_tail &&
      (received_decode_prefix || confirmed_tokens > prompt_tokens);
  const size_t checkpoint_size = is_decode_checkpoint && chunk_size > 0
                                     ? static_cast<size_t>(chunk_size)
                                     : kv_block_size;
  const size_t checkpoint_tokens =
      is_decode_checkpoint
          ? offloaded_tokens / checkpoint_size * checkpoint_size
          : prompt_tail_checkpoint;
  return OffloadCheckpoint{
      checkpoint_tokens, checkpoint_size, is_decode_checkpoint};
}

void enqueue_linear_offload_pair(
    Sequence& sequence,
    BlockManager& linear_leaf,
    const OffloadCheckpoint& checkpoint,
    size_t confirmed_tokens,
    size_t scheduled_tokens,
    bool enable_schedule_overlap,
    HierarchyBlockManagerPool::OffloadBlockPairQueue& queue) {
  const KVCacheState& hbm_state = sequence.kv_state();
  const Slice<Block> linear_blocks = hbm_state.blocks(BlockType::LINEAR);
  if (linear_blocks.empty() || confirmed_tokens != checkpoint.tokens) {
    return;
  }
  const bool use_front = checkpoint.is_decode
                             ? enable_schedule_overlap
                             : scheduled_tokens > checkpoint.tokens;
  if (use_front && linear_blocks.size() != 2) {
    return;
  }
  const Block& src = use_front ? linear_blocks.front() : linear_blocks.back();
  const std::optional<size_t> row =
      checkpoint.is_decode
          ? last_decode_step_checkpoint_row(sequence, checkpoint.size)
          : std::optional<size_t>{0};
  if (!src.is_valid() || !row.has_value()) {
    return;
  }
  const size_t stride = linear_leaf.block_size();
  CHECK_GT(stride, 0u);
  CHECK_EQ(checkpoint.tokens % stride, 0u);
  const size_t ckpt_idx = checkpoint.tokens / stride - 1;
  std::optional<std::vector<Block>> dsts = allocate_offload_dsts(
      sequence, linear_leaf, ckpt_idx, ckpt_idx + 1, /*skip_cached=*/true);
  if (dsts.has_value() && !dsts->empty() && dsts->front().is_valid()) {
    queue.enqueue(
        OffloadBlockPair{src, std::move(*dsts), BlockType::LINEAR, *row});
  }
}

bool collect_linear_load_pair(Sequence& sequence,
                              std::vector<LoadBlockPair>& load_pairs) {
  const KVCacheState& host_state = sequence.host_kv_state();
  const Slice<Block> host_blocks = host_state.blocks(BlockType::LINEAR);
  std::vector<Block>& hbm_blocks =
      *sequence.kv_state().mutable_blocks(BlockType::LINEAR);
  if (host_blocks.empty() || !host_blocks.front().is_valid() ||
      hbm_blocks.size() < 2 || !hbm_blocks.front().is_valid()) {
    return false;
  }
  const size_t stride = host_blocks.front().size();
  const size_t host_cached_tokens = host_state.kv_cache_tokens_num();
  if (stride == 0 || host_cached_tokens < stride ||
      host_cached_tokens % stride != 0) {
    return false;
  }
  hbm_blocks.front().set_hash_value(
      host_blocks.front().get_immutable_hash_value());
  load_pairs.emplace_back(LoadBlockPair{
      {host_blocks.front()}, hbm_blocks.front(), BlockType::LINEAR});
  return true;
}

bool collect_range_load_pairs(Sequence& sequence,
                              const BlockManager& device_leaf,
                              const BlockManager& host_leaf,
                              size_t begin_tokens,
                              size_t end_tokens,
                              std::vector<LoadBlockPair>& load_pairs) {
  const BlockType type = device_leaf.block_type();
  const size_t ratio = leaf_block_ratio(device_leaf, host_leaf);
  const size_t host_block_size = host_leaf.block_size();
  const size_t begin_host = begin_tokens / host_block_size;
  const size_t end_host = end_tokens / host_block_size;
  if (end_host <= begin_host) {
    return true;
  }
  const size_t begin_hbm = begin_host / ratio;
  const size_t end_hbm = (end_host + ratio - 1) / ratio;
  const size_t required_begin =
      type == BlockType::SWA
          ? end_hbm - swa_tail_blocks(
                          end_hbm, device_leaf.options().swa_blocks_per_seq())
          : begin_hbm;

  const Slice<Block> host_blocks = sequence.host_kv_state().blocks(type);
  std::vector<Block>& hbm_blocks = *sequence.kv_state().mutable_blocks(type);
  for (size_t hbm_index = begin_hbm; hbm_index < end_hbm; ++hbm_index) {
    const size_t stripe_begin = std::max(begin_host, hbm_index * ratio);
    const size_t stripe_end = std::min(end_host, (hbm_index + 1) * ratio);
    const bool valid = hbm_index < hbm_blocks.size() &&
                       hbm_blocks[hbm_index].is_valid() &&
                       all_blocks_valid(host_blocks, stripe_begin, stripe_end);
    if (!valid) {
      if (hbm_index >= required_begin) {
        return false;
      }
      continue;
    }
    std::vector<Block> srcs(ratio);
    for (size_t host_index = stripe_begin; host_index < stripe_end;
         ++host_index) {
      srcs[host_index - hbm_index * ratio] = host_blocks[host_index];
    }
    if (ratio == 1) {
      hbm_blocks[hbm_index].set_hash_value(
          srcs.front().get_immutable_hash_value());
    }
    load_pairs.emplace_back(
        LoadBlockPair{std::move(srcs), hbm_blocks[hbm_index], type});
  }
  return true;
}

}  // namespace

HierarchyBlockManagerPool::HierarchyBlockManagerPool(
    BlockManagerPool::Options options)
    : BlockManagerPool(std::move(options)) {
  const int32_t dp_size = options_.dp_size();
  auto& host_owner_by_dp = options_.host_owner_by_dp();
  const auto& host_counts_by_owner = options_.host_counts_by_owner();
  if (host_owner_by_dp.empty()) {
    host_owner_by_dp.resize(dp_size);
    std::iota(host_owner_by_dp.begin(), host_owner_by_dp.end(), 0);
  }
  CHECK_EQ(host_owner_by_dp.size(), static_cast<size_t>(dp_size));
  CHECK(host_counts_by_owner.empty() ||
        host_counts_by_owner.size() == host_owner_by_dp.size());
  std::vector<int32_t> dp_count_by_owner(dp_size, 0);
  for (int32_t dp_rank = 0; dp_rank < dp_size; ++dp_rank) {
    const int32_t owner = host_owner_by_dp[dp_rank];
    CHECK_GE(owner, 0);
    CHECK_LE(owner, dp_rank);
    CHECK_EQ(host_owner_by_dp[owner], owner);
    ++dp_count_by_owner[owner];
  }
  host_block_managers_.reserve(dp_size);

  for (int32_t i = 0; i < dp_size; ++i) {
    const int32_t owner = host_owner_by_dp[i];
    if (i != owner) {
      host_block_managers_.emplace_back(host_block_managers_.at(owner));
      continue;
    }
    CompositeBlockManager::LeafMap per_type;
    const auto* composite = block_managers_[i].get();
    if (options_.enable_prefix_cache() && !composite->prefix_cache_enabled()) {
      std::ostringstream leaf_summary;
      for (const auto& [type, entry] : composite->leaf_entries()) {
        leaf_summary << static_cast<int32_t>(type)
                     << ":prefix=" << entry.supports_prefix_cache << ",";
      }
      LOG(FATAL) << "Unsupported prefix-cache leaf layout: instance_is_decode="
                 << options_.instance_is_decode() << ", leaves=["
                 << leaf_summary.str() << "]";
    }
    const CompositeBlockManager::LeafMap& device_leaves =
        composite->leaf_entries();
    auto host_capacities = host_counts_by_owner.empty()
                               ? options_.host_num_blocks_by_type()
                               : host_counts_by_owner[owner];
    if (host_capacities.empty() && options_.host_num_blocks() > 0) {
      host_capacities.emplace(BlockType::KV, options_.host_num_blocks());
    }
    const bool has_state_checkpoint =
        !device_leaves.contains(BlockType::LINEAR) ||
        host_capacities.contains(BlockType::LINEAR);
    const int32_t local_dp_count =
        host_counts_by_owner.empty() ? dp_count_by_owner[owner] : 1;
    for (const auto& [type, blocks_per_dp] : host_capacities) {
      if (type == BlockType::SWA && composite->swa_prefix_replay_tokens() > 0) {
        // Under SWA prefix replay, Host/Store only caches main KV; device SWA
        // blocks are rebuilt privately by replaying the prefix tail.
        continue;
      }
      const uint64_t capacity =
          static_cast<uint64_t>(blocks_per_dp) * local_dp_count;
      CHECK_LE(capacity, std::numeric_limits<int32_t>::max());
      const uint32_t num_blocks = static_cast<uint32_t>(capacity);
      const auto device_leaf_it = device_leaves.find(type);
      if (device_leaf_it == device_leaves.end() || num_blocks == 0) {
        continue;
      }
      const BlockManagerOptions host_options =
          make_host_leaf_options(device_leaf_it->second.leaf->options(),
                                 composite->options(),
                                 type,
                                 num_blocks,
                                 has_state_checkpoint);
      const bool need_concurrent = options_.needs_concurrent_leaves();
      std::unique_ptr<BlockManagerImpl> leaf_impl;
      if (type == BlockType::SWA) {
        leaf_impl = std::make_unique<SlidingWindowBlockManager>(host_options);
      } else if (type == BlockType::LINEAR) {
        leaf_impl = std::make_unique<LinearStateBlockManager>(host_options);
      } else {
        leaf_impl = std::make_unique<BlockManagerImpl>(host_options);
      }
      std::unique_ptr<BlockManager> leaf =
          wrap_for_offload(std::move(leaf_impl), need_concurrent);
      per_type.emplace(
          type,
          CompositeBlockManager::LeafEntry{
              std::move(leaf),
              /*participates_in_admission=*/false,
              /*supports_prefix_cache=*/host_options.enable_prefix_cache()});
    }
    if (per_type.empty()) {
      host_block_managers_.emplace_back(nullptr);
    } else {
      auto manager = std::make_shared<CompositeBlockManager>(
          std::move(per_type), composite->options());
      log_block_counts(*manager, owner, dp_count_by_owner[owner], "host");
      add_pool_metrics(*manager, i, "host");
      host_block_managers_.emplace_back(std::move(manager));
    }
  }
  pending_load_pairs_.resize(host_block_managers_.size());
  pending_offload_pairs_.resize(dp_size);
}

void HierarchyBlockManagerPool::reset_prefix_cache() {
  BlockManagerPool::reset_prefix_cache();
  if (!options_.enable_prefix_cache()) {
    return;
  }
  for (size_t dp_rank = 0; dp_rank < host_block_managers_.size(); ++dp_rank) {
    if (static_cast<size_t>(options_.host_owner_by_dp()[dp_rank]) != dp_rank) {
      continue;
    }
    const auto& host_manager = host_block_managers_[dp_rank];
    if (host_manager != nullptr) {
      host_manager->reset_prefix_cache();
    }
  }
}

void HierarchyBlockManagerPool::deallocate(Sequence* sequence) {
  DCHECK(sequence != nullptr);
  int32_t dp_rank = BlockManagerPool::get_dp_rank(sequence);
  auto* composite = block_managers_[dp_rank].get();
  composite->cache_full_blocks_for_sequence(sequence);

  collect_offload_pairs(sequence);

  // Release device blocks via the composite (includes prefix cache flush).
  composite->deallocate_for_sequence(sequence);
  sequence->reset();
}

void HierarchyBlockManagerPool::collect_offload_pairs(Sequence* sequence) {
  const KVCacheState& hbm_state = sequence->kv_state();
  const size_t scheduled_tokens = hbm_state.kv_cache_tokens_num();
  const size_t confirmed_tokens = sequence->num_hbm_cached_tokens();
  const bool received_decode_prefix =
      sequence->cache_allocation_mode() == CacheAllocationMode::DECODE_RECEIVE;
  const size_t prompt_tokens = std::max(sequence->num_prompt_tokens(),
                                        sequence->volatile_num_prompt_tokens());
  if (!received_decode_prefix && confirmed_tokens <= prompt_tokens &&
      (sequence->cancelled() || sequence->error_status().has_value())) {
    return;
  }

  const int32_t dp_rank = sequence->dp_rank();
  auto* host_manager = host_manager_for_dp(static_cast<size_t>(dp_rank));
  CHECK(host_manager);

  KVCacheState& host_state = sequence->host_kv_state();
  const BlockManager& device_kv_leaf =
      *block_managers_[dp_rank]->leaf_entries().at(BlockType::KV).leaf;
  const auto& leaves = host_manager->leaf_entries();
  const auto kv = leaves.find(BlockType::KV);
  CHECK(kv != leaves.end()) << "Host offload requires a KV leaf";
  BlockManager& host_kv_leaf = *kv->second.leaf;
  const size_t kv_block_size = device_kv_leaf.block_size();
  const size_t kv_ratio = leaf_block_ratio(device_kv_leaf, host_kv_leaf);
  // Release of Host block handles leaves the prefix-cache cursor intact.
  // Use the Host block size here because KV split can fold HBM blocks.
  const size_t host_cached_tokens =
      block_managers_[dp_rank]->swa_prefix_replay_tokens() > 0
          ? std::max(host_state.kv_cache_tokens_num(),
                     host_state.num_cached_blocks(BlockType::KV) *
                         host_kv_leaf.block_size())
          : host_state.kv_cache_tokens_num();
  const size_t kv_begin = host_cached_tokens / kv_block_size;
  const size_t kv_limit = confirmed_tokens / kv_block_size;
  if (confirmed_tokens <= hbm_state.shared_tokens_num() ||
      kv_limit <= kv_begin) {
    return;
  }

  const size_t max_hbm_blocks =
      compute_leaf_block_hashes(*sequence, host_kv_leaf).size() / kv_ratio;
  const size_t kv_end = std::min(kv_limit, max_hbm_blocks);
  if (kv_end <= kv_begin) {
    return;
  }
  if (host_cached_tokens > host_state.kv_cache_tokens_num()) {
    host_state.set_kv_cache_tokens_num(host_cached_tokens);
  }
  OffloadBlockPairQueue& queue = pending_offload_pairs_[dp_rank];
  if (!enqueue_range_offload_pairs(
          *sequence, host_kv_leaf, kv_begin, kv_end, queue)) {
    return;
  }
  const size_t offloaded_tokens = kv_end * kv_block_size;
  host_state.set_kv_cache_tokens_num(offloaded_tokens);

  const OffloadCheckpoint checkpoint =
      resolve_offload_checkpoint(*sequence,
                                 host_cached_tokens,
                                 offloaded_tokens,
                                 confirmed_tokens,
                                 prompt_tokens,
                                 received_decode_prefix,
                                 kv_block_size);
  if (checkpoint.tokens <= host_cached_tokens ||
      checkpoint.tokens > offloaded_tokens ||
      checkpoint.tokens % kv_block_size != 0) {
    return;
  }
  if (const auto swa = leaves.find(BlockType::SWA);
      swa != leaves.end() && !hbm_state.blocks(BlockType::SWA).empty()) {
    BlockManager& swa_leaf = *swa->second.leaf;
    const size_t stride = swa_leaf.block_size();
    CHECK_GT(stride, 0u);
    CHECK_EQ(checkpoint.tokens % stride, 0u);
    const size_t end = checkpoint.tokens / stride;
    const size_t begin =
        end - swa_tail_blocks(end, swa_leaf.options().swa_blocks_per_seq());
    enqueue_range_offload_pairs(*sequence, swa_leaf, begin, end, queue);
  }
  if (const auto linear = leaves.find(BlockType::LINEAR);
      linear != leaves.end()) {
    enqueue_linear_offload_pair(*sequence,
                                *linear->second.leaf,
                                checkpoint,
                                confirmed_tokens,
                                scheduled_tokens,
                                options_.enable_schedule_overlap(),
                                queue);
  }
}

HierarchyBlockManagerPool::~HierarchyBlockManagerPool() = default;

bool HierarchyBlockManagerPool::try_allocate(Sequence* sequence) {
  CHECK(sequence != nullptr);
  if (!BlockManagerPool::try_allocate(sequence)) {
    return false;
  }

  const KVCacheState& hbm_state = sequence->kv_state();
  KVCacheState& host_state = sequence->host_kv_state();
  host_state.reset();
  for (const auto& [type, blocks] : hbm_state.blocks()) {
    host_state.mutable_blocks(type)->resize(blocks.size());
  }
  host_state.set_kv_cache_tokens_num(hbm_state.kv_cache_tokens_num());
  return true;
}

bool HierarchyBlockManagerPool::allocate(Sequence* sequence,
                                         size_t num_tokens) {
  CHECK(sequence != nullptr);
  const int32_t dp_rank = BlockManagerPool::get_dp_rank(sequence);
  const bool started_empty = !sequence->has_any_blocks();
  if (should_probe_prefix_cache(sequence)) {
    allocate_shared(sequence);
  }

  const size_t restore_tokens = sequence->kv_cache_tokens_num();
  KVCacheState& hbm_state = sequence->kv_state();
  CHECK_LE(hbm_state.kv_cache_tokens_num(), restore_tokens);
  CHECK_LE(restore_tokens, num_tokens);

  auto* composite = block_managers_[dp_rank].get();
  KVCacheState& host_state = sequence->host_kv_state();
  auto* host_manager = host_manager_for_dp(static_cast<size_t>(dp_rank));
  CHECK(host_manager);

  collect_offload_pairs(sequence);
  const size_t alloc_tokens =
      std::max(num_tokens, pending_host_load_kv_tokens(*composite, *sequence));
  if (!composite->allocate_sequence(sequence, alloc_tokens)) {
    if (started_empty) {
      composite->deallocate_for_sequence(sequence);
      sequence->reset();
    }
    return false;
  }
  collect_load_pairs(sequence);

  for (const auto& [type, entry] : host_manager->leaf_entries()) {
    if (type != BlockType::EMBEDDING) {
      std::vector<Block>& slots = *host_state.mutable_blocks(type);
      slots.resize(std::max(slots.size(), hbm_state.num_blocks(type)));
    }
  }

  CHECK_GE(hbm_state.current_max_tokens_capacity(), restore_tokens);
  return true;
}

void HierarchyBlockManagerPool::collect_load_pairs(Sequence* sequence) {
  const int32_t dp_rank = sequence->dp_rank();
  const auto* host_manager = host_manager_for_dp(static_cast<size_t>(dp_rank));
  CHECK(host_manager);

  CompositeBlockManager& device_manager = *block_managers_[dp_rank];
  KVCacheState& host_state = sequence->host_kv_state();
  KVCacheState& hbm_state = sequence->kv_state();
  const size_t hbm_cursor = hbm_state.kv_cache_tokens_num();
  const size_t host_cursor = host_state.kv_cache_tokens_num();
  const size_t replay_tokens =
      block_managers_[dp_rank]->swa_prefix_replay_tokens();
  if (replay_tokens > 0 && host_cursor <= hbm_cursor) {
    clear_host_blocks(host_state);
    return;
  }
  const size_t hbm_kv_block_size =
      device_manager.leaf_entries().at(BlockType::KV).leaf->block_size();
  const size_t host_cached_tokens =
      replay_tokens > 0 ? (host_kv_tokens_num(host_state) / hbm_kv_block_size) *
                              hbm_kv_block_size
                        : host_cursor;
  const size_t hbm_cached_tokens =
      replay_tokens > 0 ? std::max(hbm_cursor, hbm_state.shared_tokens_num())
                        : hbm_cursor;
  if (host_cached_tokens <= hbm_cached_tokens) {
    // HBM already covers the Host hit; release any matched Host block handles
    // immediately instead of retaining them until offload.
    clear_host_blocks(host_state);
    return;
  }

  std::vector<LoadBlockPair>& load_pairs = pending_load_pairs_[dp_rank];
  const size_t saved_size = load_pairs.size();
  for (const auto& [type, entry] : host_manager->leaf_entries()) {
    const bool ok = type == BlockType::LINEAR
                        ? collect_linear_load_pair(*sequence, load_pairs)
                        : collect_range_load_pairs(
                              *sequence,
                              *device_manager.leaf_entries().at(type).leaf,
                              *entry.leaf,
                              hbm_cached_tokens,
                              host_cached_tokens,
                              load_pairs);
    if (!ok) {
      load_pairs.resize(saved_size);
      return;
    }
  }
  if (load_pairs.size() == saved_size) {
    clear_host_blocks(host_state);
    return;
  }
  if (host_manager->leaf_entries().contains(BlockType::LINEAR)) {
    device_manager.leaf_entries()
        .at(BlockType::LINEAR)
        .leaf->cache({hbm_state.blocks(BlockType::LINEAR).front()});
  }
  clear_host_blocks(host_state);
  const size_t restored_hbm_cursor = host_cached_tokens > replay_tokens
                                         ? host_cached_tokens - replay_tokens
                                         : 0;
  hbm_state.set_kv_cache_tokens_num(restored_hbm_cursor);
}

CompositeBlockManager* HierarchyBlockManagerPool::host_manager_for_dp(
    size_t rank) const {
  // Each DP entry resolves to the Host owner selected by the engine.
  if (rank >= host_block_managers_.size()) {
    return nullptr;
  }
  return host_block_managers_[rank].get();
}

std::vector<PrefixCacheHit> HierarchyBlockManagerPool::prefix_hit_tokens_per_dp(
    const Sequence& sequence,
    const std::vector<size_t>& ranks) const {
  CompositeBlockManager::PrefixHashCache hashes;
  auto hits =
      BlockManagerPool::prefix_hit_tokens_per_dp(sequence, ranks, hashes);
  if (!options_.enable_disagg_pd() || options_.instance_is_decode() ||
      !options_.enable_prefix_cache()) {
    return hits;
  }

  for (size_t i = 0; i < ranks.size(); ++i) {
    const size_t rank = ranks[i];
    const CompositeBlockManager* host_manager = host_manager_for_dp(rank);
    if (host_manager != nullptr) {
      hits[i].host_tokens = host_manager->prefix_hit_tokens(sequence, hashes);
    }
  }
  return hits;
}

void HierarchyBlockManagerPool::allocate_shared(Sequence* sequence) {
  CHECK(sequence != nullptr);
  if (!should_probe_prefix_cache(sequence)) {
    return;
  }

  const int32_t dp_rank = BlockManagerPool::get_dp_rank(sequence);
  auto* composite = block_managers_[dp_rank].get();
  KVCacheState& hbm_state = sequence->kv_state();
  if (!hbm_state.prefix_cache_matched()) {
    composite->allocate_shared_for_sequence(sequence);
    VLOG(1) << "[HBMCache][PrefixHit] request_id=" << sequence->request_id()
            << " dp_rank=" << dp_rank
            << " hbm_hit_tokens=" << hbm_state.shared_tokens_num();
  }

  KVCacheState& host_state = sequence->host_kv_state();
  if (!host_state.prefix_cache_matched()) {
    auto* host_manager = host_manager_for_dp(static_cast<size_t>(dp_rank));
    CHECK(host_manager);
    host_manager->allocate_shared_for_sequence(sequence, host_state);
    apply_host_swa_prefix_replay_cursor_impl(*composite, *sequence);
    host_state.set_prefix_cache_matched();
  }
}

bool HierarchyBlockManagerPool::should_probe_prefix_cache(
    Sequence* sequence) const {
  if (!options_.enable_prefix_cache() || sequence == nullptr) {
    return false;
  }
  // Decode only has a device cache.  Prefill may enter with Host already
  // matched by Mooncake, so the tier completion flags, rather than block
  // presence, define whether another probe is needed.
  KVCacheState& hbm_state = sequence->kv_state();
  if (sequence->stage() == SequenceStage::DECODE) {
    return !hbm_state.prefix_cache_matched();
  }
  if (!hbm_state.prefix_cache_matched()) {
    return true;
  }
  // A Host match released after an HBM allocation failure may be re-probed
  // while HBM still contains only its immutable prefix aliases. Once forward
  // has advanced beyond that prefix, re-probing would detach computed DSV4
  // SWA/KV blocks and replace the cursor with a shorter cache match.
  const int32_t dp_rank = sequence->dp_rank();
  const size_t rank =
      dp_rank >= 0 && static_cast<size_t>(dp_rank) < block_managers_.size()
          ? static_cast<size_t>(dp_rank)
          : 0;
  const bool has_swa_prefix_replay =
      !block_managers_.empty() &&
      block_managers_[rank]->swa_prefix_replay_tokens() > 0;
  if (hbm_state.kv_cache_tokens_num() > hbm_state.shared_tokens_num() ||
      (has_swa_prefix_replay && hbm_state.num_blocks(BlockType::SWA) > 0)) {
    return false;
  }
  return !sequence->host_kv_state().prefix_cache_matched();
}

int32_t HierarchyBlockManagerPool::resolve_dp_rank(Sequence* sequence) {
  return BlockManagerPool::get_dp_rank(sequence);
}

StoreProbeManifest HierarchyBlockManagerPool::store_probe_manifest(
    const StoreProbeKeyGroups& keys) const {
  const auto* host = host_manager_for_dp(/*rank=*/0);
  if (!options_.enable_prefix_cache() || !options_.enable_kvcache_store() ||
      !host || !host->has_prefix_leaf(BlockType::KV) || keys.kv.empty()) {
    return {};
  }
  // Prefetch dispatches by target Host leaf, not by every resource in a
  // draft's index. Keep every object of a required type, but do not require
  // a draft-only window for which the Engine itself would never issue a GET.
  StoreProbeManifest report;
  report.physical_block_size = static_cast<uint32_t>(
      host->leaf_entries().at(BlockType::KV).leaf->block_size());
  if (host->has_prefix_leaf(BlockType::LINEAR)) {
    if (keys.linear.empty()) {
      return {};
    }
    // Checkpoints use the last physical KV hash at the scheduler boundary.
    report.linear_checkpoint_alignment = static_cast<uint32_t>(
        SchedulerConfig::get_instance().resolve_linear_checkpoint_align_size(
            options_.kv_block_size()));
    report.grouped_keys.linear = keys.linear;
  } else if (host->has_leaf(BlockType::SWA)) {
    if (keys.swa.empty()) {
      return {};
    }
    report.swa_block_size = static_cast<uint32_t>(options_.swa_block_size());
    report.swa_window_blocks =
        static_cast<uint32_t>(options_.swa_blocks_per_seq());
    report.grouped_keys.swa = keys.swa;
  } else {
    report.required_key_prefixes = keys.kv;
    return report;
  }
  report.grouped_keys.kv = keys.kv;
  return report;
}

void HierarchyBlockManagerPool::apply_host_swa_prefix_replay_cursor(
    size_t dp_rank,
    Sequence* sequence) const {
  CHECK(sequence != nullptr);
  CHECK_LT(dp_rank, block_managers_.size());
  apply_host_swa_prefix_replay_cursor_impl(*block_managers_[dp_rank],
                                           *sequence);
}

std::vector<LoadBlockPair> HierarchyBlockManagerPool::take_pending_load_pairs(
    size_t dp_rank) {
  CHECK_LT(dp_rank, pending_load_pairs_.size());
  return std::exchange(pending_load_pairs_[dp_rank], {});
}

std::vector<OffloadBlockPair>
HierarchyBlockManagerPool::take_pending_offload_pairs(size_t dp_rank) {
  CHECK_LT(dp_rank, pending_offload_pairs_.size());
  auto& queue = pending_offload_pairs_[dp_rank];
  std::vector<OffloadBlockPair> pairs;
  OffloadBlockPair pair;
  while (queue.try_dequeue(pair)) {
    pairs.emplace_back(std::move(pair));
  }
  return pairs;
}

bool HierarchyBlockManagerPool::has_pending_offload_pairs() const {
  for (const OffloadBlockPairQueue& queue : pending_offload_pairs_) {
    if (queue.size_approx() > 0) {
      return true;
    }
  }
  return false;
}

bool HierarchyBlockManagerPool::has_pending_async_block_release() const {
  return has_pending_offload_pairs();
}

}  // namespace xllm
