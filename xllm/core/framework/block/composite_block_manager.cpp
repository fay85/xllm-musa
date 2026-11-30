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

#include "composite_block_manager.h"

#include <algorithm>
#include <iterator>
#include <utility>

#include "block_manager_impl.h"
#include "framework/block/block_utils.h"
#include "framework/kv_cache/kv_cache_event.h"
#include "sliding_window_block_manager.h"

namespace xllm {

namespace {

constexpr uint32_t kManagerTypeBlockManagerImpl = 0;
constexpr uint32_t kManagerTypeSlidingWindowBlockManager = 1;

uint32_t ceil_div(uint32_t numerator, uint32_t denominator) {
  CHECK_GT(denominator, 0u);
  return (numerator + denominator - 1) / denominator;
}

}  // namespace

CompositeBlockManager::CompositeBlockManager(
    const BlockManager::Options& options)
    : BlockManager(options) {
  const size_t n = options_.manager_types().size();
  CHECK_EQ(n, options_.compress_ratios().size())
      << "manager_types and compress_ratios must have the same size";
  CHECK_GT(n, 0u) << "CompositeBlockManager requires at least one sub-manager";

  sub_managers_.reserve(n);

  for (size_t i = 0; i < n; ++i) {
    const uint32_t type = options_.manager_types()[i];
    const uint32_t compress_ratio = options_.compress_ratios()[i];
    BlockManager::Options opts = options_;

    if (type == kManagerTypeBlockManagerImpl) {
      opts.block_size(static_cast<uint32_t>(options_.block_size()) *
                      compress_ratio);
      opts.num_blocks(static_cast<uint32_t>(options_.num_blocks()) /
                      compress_ratio);
      sub_managers_.push_back(std::make_unique<BlockManagerImpl>(opts));
    } else if (type == kManagerTypeSlidingWindowBlockManager) {
      const uint32_t swa_blocks_per_seq = options_.swa_blocks_per_seq();
      CHECK_GT(swa_blocks_per_seq, 0u) << "swa_blocks_per_seq must be positive";
      CHECK_GT(options_.block_size(), 0) << "block_size must be positive";
      const uint32_t sliding_window_size =
          std::max(options_.sliding_window_size(), 1u);
      const uint32_t max_seqs = std::max(options_.max_seqs_per_batch(), 1u);
      const uint32_t burst_blocks =
          ceil_div(std::max(options_.max_tokens_per_batch(), 1u),
                   static_cast<uint32_t>(options_.block_size()));
      const uint32_t swa_total_blocks =
          swa_blocks_per_seq * max_seqs + burst_blocks + max_seqs + 2;
      opts.num_blocks(swa_total_blocks)
          .swa_blocks_per_seq(swa_blocks_per_seq)
          .sliding_window_size(sliding_window_size);
      LOG(INFO)
          << "CompositeBlockManager uses dynamic sliding-window allocation: "
             "swa_blocks_per_seq="
          << swa_blocks_per_seq
          << ", sliding_window_size=" << sliding_window_size
          << ", block_size=" << options_.block_size()
          << ", burst_blocks=" << burst_blocks
          << ", total_blocks=" << swa_total_blocks << ", max_seqs=" << max_seqs
          << ". SWA blocks outside the sliding window are returned to the "
             "physical SW cache pool.";
      sub_managers_.push_back(
          std::make_unique<SlidingWindowBlockManager>(opts));
    } else {
      LOG(FATAL) << "Unknown manager_type " << type;
    }
  }
}

bool CompositeBlockManager::snapshot_prefix_blocks(
    Sequence* seq,
    size_t prefix_tokens,
    std::vector<std::vector<Block>>* snapshot) const {
  if (seq == nullptr || snapshot == nullptr || prefix_tokens == 0 ||
      prefix_tokens % static_cast<size_t>(options_.block_size()) != 0) {
    return false;
  }
  const std::vector<std::vector<Block>>& composite =
      seq->kv_state().composite_blocks();
  if (composite.size() != sub_managers_.size()) {
    return false;
  }

  std::vector<std::vector<Block>> candidate(sub_managers_.size());
  for (size_t manager_id = 0; manager_id < sub_managers_.size();
       ++manager_id) {
    const size_t manager_block_size = sub_managers_[manager_id]->block_size();
    const size_t blocks_needed =
        (prefix_tokens + manager_block_size - 1) / manager_block_size;
    if (composite[manager_id].size() < blocks_needed || blocks_needed == 0) {
      return false;
    }
    candidate[manager_id].assign(composite[manager_id].begin(),
                                 composite[manager_id].begin() + blocks_needed);

    size_t first_required_block = 0;
    if (manager_id == 0) {
      const size_t window_tokens = std::max<size_t>(
          sub_managers_[0]->options().sliding_window_size(), 1);
      if (prefix_tokens > window_tokens) {
        first_required_block =
            (prefix_tokens - window_tokens) / manager_block_size;
      }
    }
    for (size_t block_id = first_required_block; block_id < blocks_needed;
         ++block_id) {
      if (!candidate[manager_id][block_id].is_valid()) {
        return false;
      }
    }
  }
  *snapshot = std::move(candidate);
  return true;
}

bool CompositeBlockManager::restore_prefix_blocks(
    Sequence* seq,
    size_t prefix_tokens,
    const std::vector<std::vector<Block>>& snapshot,
    std::vector<BlockTransferInfo>* copy_infos) {
  if (seq == nullptr || copy_infos == nullptr || prefix_tokens == 0 ||
      prefix_tokens % static_cast<size_t>(options_.block_size()) != 0 ||
      snapshot.size() != sub_managers_.size() ||
      !seq->kv_state().composite_blocks().empty()) {
    return false;
  }

  std::vector<std::vector<Block>> restored(sub_managers_.size());
  std::vector<BlockTransferInfo> pending_copies;
  for (size_t manager_id = 0; manager_id < sub_managers_.size();
       ++manager_id) {
    const size_t manager_block_size = sub_managers_[manager_id]->block_size();
    const size_t blocks_needed =
        (prefix_tokens + manager_block_size - 1) / manager_block_size;
    if (snapshot[manager_id].size() < blocks_needed || blocks_needed == 0) {
      return false;
    }
    restored[manager_id].assign(snapshot[manager_id].begin(),
                                snapshot[manager_id].begin() + blocks_needed);

    // SWA prefixes are aligned to the base block size. Compressed token groups
    // can end inside a much larger physical page; copy that tail page before
    // a new suffix writes it so concurrent suffixes never alias mutable rows.
    if (manager_id > 0 && prefix_tokens % manager_block_size != 0) {
      std::vector<Block> private_tail = sub_managers_[manager_id]->allocate(1);
      if (private_tail.size() != 1) {
        return false;
      }
      const Block& shared_tail = restored[manager_id].back();
      if (!shared_tail.is_valid()) {
        return false;
      }
      const int32_t cache_group_id =
          static_cast<int32_t>(options_.compress_ratios()[manager_id]);
      pending_copies.emplace_back(
          shared_tail.id(), private_tail[0].id(), cache_group_id);
      restored[manager_id].back() = std::move(private_tail[0]);
    }
  }

  for (size_t manager_id = 0; manager_id < restored.size(); ++manager_id) {
    sub_managers_[manager_id]->mark_shared_blocks_used(restored[manager_id]);
  }
  *seq->kv_state().mutable_composite_blocks() = std::move(restored);
  seq->kv_state().set_composite_shared_kv_tokens_num(prefix_tokens);
  seq->kv_state().set_kv_cache_tokens_num(prefix_tokens);
  copy_infos->insert(copy_infos->end(),
                     pending_copies.begin(),
                     pending_copies.end());
  return true;
}

bool CompositeBlockManager::allocate_for_sequence(Sequence* seq,
                                                  size_t num_tokens) {
  if (seq == nullptr) {
    return false;
  }
  std::vector<std::vector<Block>>* composite =
      seq->kv_state().mutable_composite_blocks();
  const size_t original_manager_count = composite->size();
  composite->resize(sub_managers_.size());
  std::vector<size_t> original_sizes(composite->size(), 0);
  for (size_t i = 0; i < composite->size(); ++i) {
    original_sizes[i] = composite->at(i).size();
  }

  auto rollback_new_blocks = [&]() {
    for (size_t i = 0; i < composite->size(); ++i) {
      auto& manager_blocks = composite->at(i);
      if (manager_blocks.size() <= original_sizes[i]) {
        continue;
      }
      sub_managers_[i]->deallocate(
          Slice<Block>(manager_blocks.data() + original_sizes[i],
                       manager_blocks.size() - original_sizes[i]));
      manager_blocks.resize(original_sizes[i]);
    }
    composite->resize(original_manager_count);
  };

  auto& swa_blocks = composite->at(0);
  const size_t block_size = sub_managers_[0]->block_size();
  const size_t cached_tokens = seq->kv_state().kv_cache_tokens_num();
  const size_t sliding_window_tokens =
      std::max<size_t>(sub_managers_[0]->options().sliding_window_size(), 1);
  size_t release_blocks = 0;
  if (cached_tokens >= sliding_window_tokens) {
    const size_t skipped_tokens = cached_tokens - sliding_window_tokens + 1;
    const size_t skipped_blocks = skipped_tokens / block_size;
    release_blocks = std::min(skipped_blocks, swa_blocks.size());
  }

  size_t valid_release_blocks = 0;
  for (size_t j = 0; j < release_blocks; ++j) {
    if (swa_blocks[j].is_valid()) {
      ++valid_release_blocks;
    }
  }

  const size_t swa_blocks_needed = (num_tokens + block_size - 1) / block_size;
  const size_t old_swa_size = swa_blocks.size();
  const size_t additional_swa_blocks =
      swa_blocks_needed > old_swa_size ? swa_blocks_needed - old_swa_size : 0;
  if (additional_swa_blocks >
      sub_managers_[0]->num_free_blocks() + valid_release_blocks) {
    composite->resize(original_manager_count);
    return false;
  }

  std::vector<std::vector<Block>> pending_blocks(sub_managers_.size());
  for (size_t i = 1; i < sub_managers_.size(); ++i) {
    const size_t num_blocks = composite->at(i).size();
    const size_t block_size = sub_managers_[i]->block_size();
    const size_t num_blocks_needed = (num_tokens + block_size - 1) / block_size;
    if (num_blocks_needed <= num_blocks) {
      continue;
    }

    const uint32_t num_additional_blocks = num_blocks_needed - num_blocks;
    pending_blocks[i] = sub_managers_[i]->allocate(num_additional_blocks);
    if (pending_blocks[i].size() != num_additional_blocks) {
      composite->resize(original_manager_count);
      return false;
    }
  }

  if (release_blocks > 0) {
    std::vector<Block> blocks_to_release;
    blocks_to_release.reserve(release_blocks);
    for (size_t j = 0; j < release_blocks; ++j) {
      if (swa_blocks[j].is_valid()) {
        blocks_to_release.emplace_back(std::move(swa_blocks[j]));
      }
    }
    if (!blocks_to_release.empty()) {
      sub_managers_[0]->deallocate(blocks_to_release);
      // Drop the last Block references so released ids re-enter the pool
      // before this allocation grows the next chunk.
      blocks_to_release.clear();
    }
  }

  if (swa_blocks.size() < swa_blocks_needed) {
    const size_t old_size = swa_blocks.size();
    swa_blocks.resize(swa_blocks_needed);
    std::vector<Block> blocks =
        sub_managers_[0]->allocate(swa_blocks_needed - old_size);
    if (blocks.size() != swa_blocks_needed - old_size) {
      swa_blocks.resize(old_size);
      composite->resize(original_manager_count);
      return false;
    }
    std::move(blocks.begin(), blocks.end(), swa_blocks.begin() + old_size);
  }

  for (size_t i = 1; i < sub_managers_.size(); ++i) {
    if (pending_blocks[i].empty()) {
      continue;
    }
    composite->at(i).insert(composite->at(i).end(),
                            std::make_move_iterator(pending_blocks[i].begin()),
                            std::make_move_iterator(pending_blocks[i].end()));
  }
  return true;
}

void CompositeBlockManager::deallocate_sequence(Sequence* seq) {
  if (seq == nullptr) {
    return;
  }
  const std::vector<std::vector<Block>>& composite =
      seq->kv_state().composite_blocks();
  const size_t n = std::min(composite.size(), sub_managers_.size());
  for (size_t i = 0; i < n; ++i) {
    if (!composite[i].empty()) {
      sub_managers_[i]->deallocate(composite[i]);
    }
  }
}

void CompositeBlockManager::deallocate(const Slice<Block>& blocks) {
  if (blocks.empty()) {
    return;
  }

  size_t run_start = 0;
  BlockManager* run_manager = nullptr;
  for (size_t i = 0; i < blocks.size(); ++i) {
    const auto& block = blocks[i];
    if (!block.is_valid()) {
      if (run_manager != nullptr) {
        run_manager->deallocate(blocks.slice(run_start, i));
        run_manager = nullptr;
      }
      run_start = i + 1;
      continue;
    }
    BlockManager* manager = block.manager();
    CHECK(manager != nullptr)
        << "CompositeBlockManager got a valid block without owner manager";
    const auto it =
        std::find_if(sub_managers_.begin(),
                     sub_managers_.end(),
                     [manager](const std::unique_ptr<BlockManager>& sub_mgr) {
                       return sub_mgr.get() == manager;
                     });
    CHECK(it != sub_managers_.end())
        << "CompositeBlockManager cannot deallocate block " << block.id()
        << " from a manager outside this composite manager";

    if (run_manager == nullptr) {
      run_manager = manager;
      run_start = i;
    } else if (run_manager != manager) {
      run_manager->deallocate(blocks.slice(run_start, i));
      run_manager = manager;
      run_start = i;
    }
  }
  if (run_manager != nullptr) {
    run_manager->deallocate(blocks.slice(run_start, blocks.size()));
  }
}

std::vector<Block> CompositeBlockManager::allocate(size_t /*num_blocks*/) {
  NOT_IMPLEMENTED();
  return {};
}

std::vector<Block> CompositeBlockManager::allocate_shared(
    const Slice<int32_t>& /*tokens_ids*/,
    const Slice<Block>& /*existed_shared_blocks*/,
    const MMData& /*mm_data*/,
    const Slice<XXH3Key>& /*block_hashes*/) {
  NOT_IMPLEMENTED();
  return {};
}

void CompositeBlockManager::cache(const Slice<int32_t>& /*token_ids*/,
                                  std::vector<Block>& /*blocks*/,
                                  size_t /*existed_shared_blocks_num*/,
                                  const MMData& /*mm_data*/,
                                  const Slice<XXH3Key>& /*block_hashes*/) {
  // Prefix cache is not supported for CompositeBlockManager yet.
  // Keep cache() as a no-op so scheduler-side prefill cache hooks
  // do not crash when composite manager is enabled (e.g. DeepSeek V4).
}

void CompositeBlockManager::cache(const std::vector<Block>& /*blocks*/) {
  // Prefix cache is not supported for CompositeBlockManager yet.
}

void CompositeBlockManager::get_merged_kvcache_event(
    KvCacheEvent* event) const {
  for (const auto& mgr : sub_managers_) {
    mgr->get_merged_kvcache_event(event);
  }
}

size_t CompositeBlockManager::num_blocks_in_prefix_cache() const {
  LOG(FATAL) << "CompositeBlockManager not support prefix cache yet";
  return 0;
}

size_t CompositeBlockManager::num_free_blocks() const {
  return sub_managers_[1]->num_free_blocks();
}

size_t CompositeBlockManager::num_used_blocks() const {
  return sub_managers_[1]->num_used_blocks();
}

double CompositeBlockManager::kv_cache_utilization() const {
  return sub_managers_[1]->kv_cache_utilization();
}

void CompositeBlockManager::free(int32_t block_id) {
  LOG(FATAL) << "CompositeBlockManager::free should not be called";
}

Block CompositeBlockManager::allocate() {
  LOG(FATAL) << "CompositeBlockManager::allocate should not be called";
  return Block();
}

size_t CompositeBlockManager::num_total_blocks() const {
  return sub_managers_[1]->num_total_blocks();
}

}  // namespace xllm
