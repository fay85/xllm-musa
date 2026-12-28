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

#include "core/framework/block/linear_state_block_manager.h"

#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

#include "core/common/metrics.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/request/sequence.h"

namespace xllm {

LinearStateBlockManager::LinearStateBlockManager(const Options& options)
    : BlockManagerImpl(options) {
  CHECK(options_.block_type() == BlockType::LINEAR)
      << "LinearStateBlockManager requires BlockType::LINEAR";
  block_size_ =
      static_cast<size_t>(std::max(options_.linear_checkpoint_stride(), 0));
  init_prefix_cache();
  CHECK_GT(options_.num_blocks(), 1u)
      << "linear-state leaf needs at least one usable slot (plus padding)";
}

std::optional<std::vector<Block>>
LinearStateBlockManager::allocate_for_sequence(Sequence* seq,
                                               size_t /*num_tokens*/) {
  if (seq == nullptr) {
    return std::nullopt;
  }
  if (seq->is_prefill_stage() && !options_.instance_is_decode() &&
      seq->cache_allocation_mode() != CacheAllocationMode::DECODE_RECEIVE) {
    return allocate_prefill(seq, seq->kv_state());
  }
  return allocate_decode(seq, seq->kv_state());
}

bool LinearStateBlockManager::allocate_for_prefetch(Sequence* seq,
                                                    size_t num_tokens) {
  if (seq == nullptr || block_size() == 0) {
    return false;
  }

  KVCacheState& host_state = seq->host_kv_state();
  const size_t target_blocks = num_tokens / block_size();
  const size_t matched_blocks =
      host_state.prefix_cached_tokens() / block_size();
  if (target_blocks <= matched_blocks) {
    return false;
  }

  const LeafBlockHashes owned_hashes = compute_leaf_block_hashes(*seq, *this);
  const Slice<XXH3Key> hashes = owned_hashes.slice();
  CHECK_GE(hashes.size(), target_blocks);

  std::vector<Block> allocated = allocate(/*num_blocks=*/1);
  if (allocated.size() != 1 || !allocated.front().is_valid()) {
    return false;
  }
  Block tail = std::move(allocated.front());
  tail.set_hash_value(hashes[target_blocks - 1].data);

  std::vector<Block> blocks = host_state.take_blocks(BlockType::LINEAR);
  if (matched_blocks == 0) {
    CHECK(blocks.empty());
  } else {
    // Preserve the matched Host restore source at its logical position so
    // trim_prefetch_blocks(seq, base_tokens) can cleanly revert on Phase 2
    // miss.
    CHECK_EQ(blocks.size(), 1u);
    CHECK(blocks.front().is_valid());
    blocks.insert(blocks.begin(), matched_blocks - 1, Block());
  }
  blocks.resize(target_blocks);
  blocks[target_blocks - 1] = std::move(tail);

  host_state.replace_composite_blocks(
      BlockType::LINEAR, std::move(blocks), /*cache_publish_cursor=*/0);
  return true;
}

void LinearStateBlockManager::trim_prefetch_blocks(Sequence* seq,
                                                   size_t max_hit_tokens) {
  if (seq == nullptr || block_size() == 0) {
    return;
  }

  KVCacheState& host_state = seq->host_kv_state();
  std::vector<Block> blocks = host_state.take_blocks(BlockType::LINEAR);
  const size_t keep = std::min(max_hit_tokens / block_size(), blocks.size());

  if (VLOG_IS_ON(10)) {
    size_t valid_count = 0;
    for (const auto& block : blocks) {
      if (block.is_valid()) {
        ++valid_count;
      }
    }
    VLOG(10) << "[trim_prefetch_blocks] max_hit_tokens=" << max_hit_tokens
             << " block_size=" << block_size() << " keep=" << keep
             << " blocks.size=" << blocks.size()
             << " valid_count=" << valid_count;
  }

  // A Linear checkpoint vector is a logical index space. Keep only the
  // deepest valid checkpoint in the accepted range; all other physical
  // aliases, including valid blocks after the range, are temporary Store
  // state and must be released by this leaf.
  size_t source_index = keep;
  for (size_t index = keep; index > 0; --index) {
    if (blocks[index - 1].is_valid()) {
      source_index = index - 1;
      break;
    }
  }

  VLOG(10) << "[trim_prefetch_blocks] source_index=" << source_index
           << " (source_index < keep)=" << (source_index < keep);

  Block source;
  if (source_index < keep) {
    source = blocks[source_index];
    VLOG(10) << "[trim_prefetch_blocks] source extracted, is_valid="
             << source.is_valid();
  }

  if (!source.is_valid()) {
    host_state.erase_blocks(BlockType::LINEAR);
    return;
  }

  VLOG(10) << "[trim_prefetch_blocks] retaining source, publishing to cache";

  // Publish only the last hit checkpoint. Earlier valid blocks in the
  // accepted range are released with the temporary vector below.
  // LinearStatePrefixCache needs the absolute checkpoint index to derive the
  // chained key, so the published vector stays sparse up to that index.
  const LeafBlockHashes owned_hashes = compute_leaf_block_hashes(*seq, *this);
  const Slice<XXH3Key> hashes = owned_hashes.slice();
  CHECK_GT(hashes.size(), source_index);
  std::vector<Block> publish(source_index + 1);
  publish[source_index] = std::move(source);
  source = publish[source_index];
  BlockManagerImpl::cache(seq->hash_tokens(),
                          publish,
                          /*existed_shared_blocks_num=*/0,
                          seq->mm_data(),
                          hashes);

  std::vector<Block> retained(1);
  retained[0] = std::move(source);
  host_state.replace_composite_blocks(
      BlockType::LINEAR, std::move(retained), /*cache_publish_cursor=*/0);
}

std::optional<std::vector<Block>> LinearStateBlockManager::allocate_prefill(
    Sequence* seq,
    KVCacheState& kv_state) {
  CHECK_LE(kv_state.blocks(BlockType::LINEAR).size(), 2u);

  if (seq->kv_cache_tokens_num() > seq->kv_state().kv_cache_tokens_num()) {
    kv_state.erase_blocks(BlockType::LINEAR);
    std::vector<Block> allocated = block_allocator()->allocate(2);
    if (allocated.size() != 2) {
      return std::nullopt;
    }
    return allocated;
  }

  std::vector<Block>* blocks = kv_state.mutable_blocks(BlockType::LINEAR);
  if (blocks->size() == 2) {
    blocks->erase(blocks->begin());
  }

  std::vector<Block> allocated = block_allocator()->allocate(1);
  if (allocated.empty()) {
    if (blocks->empty() || !blocks->back().is_valid() ||
        blocks->back().ref_count() != 1) {
      LOG_EVERY_N(WARNING, 100)
          << "LINEAR prefill has no private write slot: request_id="
          << seq->request_id() << " free_slots=" << num_free_blocks();
      return std::nullopt;
    }
    return std::vector<Block>{};
  }

  // Publish the completed HBM read source at a prompt checkpoint boundary.
  // Decode-generated tokens (e.g., recomputed after preemption) are never
  // prefix-cached for LINEAR models.
  if (!seq->is_graph_warmup() && prefix_cache_ != nullptr && !blocks->empty()) {
    const size_t stride = block_size();
    const size_t cached_tokens = seq->kv_cache_tokens_num();
    const size_t prompt_limit =
        std::max(seq->num_prompt_tokens(), seq->volatile_num_prompt_tokens());
    if (cached_tokens != 0 && cached_tokens <= prompt_limit &&
        cached_tokens % stride == 0) {
      const size_t checkpoint_index = cached_tokens / stride;
      const LeafBlockHashes owned_hashes =
          compute_leaf_block_hashes(*seq, *this);
      const Slice<XXH3Key> hashes = owned_hashes.slice();
      if (checkpoint_index > hashes.size()) {
        return allocated;
      }
      CHECK(blocks->front().is_valid());
      blocks->front().set_hash_value(hashes[checkpoint_index - 1].data);
      AUTO_PREFIX_CACHE_COUNTER(insert);
      prefix_cache_->insert({blocks->data(), /*size=*/1});
    }
  }
  return allocated;
}

std::optional<std::vector<Block>> LinearStateBlockManager::allocate_decode(
    Sequence* /*seq*/,
    KVCacheState& kv_state) {
  std::vector<Block>* blocks = kv_state.mutable_blocks(BlockType::LINEAR);
  CHECK_LE(blocks->size(), 2u);

  if (blocks->empty()) {
    std::vector<Block> allocated = block_allocator()->allocate(1);
    return allocated.empty()
               ? std::nullopt
               : std::optional<std::vector<Block>>(std::move(allocated));
  }

  CHECK(blocks->back().is_valid());
  // Decode never checkpoints or prefix-caches LINEAR state; retain only the
  // single live slot and update it in place.
  if (blocks->size() == 2) {
    blocks->erase(blocks->begin());
  }
  return std::vector<Block>{};
}

void LinearStateBlockManager::cache(const Slice<int32_t>& token_ids,
                                    std::vector<Block>& blocks,
                                    size_t existed_shared_blocks_num,
                                    const MMData& mm_data,
                                    const Slice<XXH3Key>& block_hashes) {
  if (blocks.empty() || prefix_cache_ == nullptr) {
    return;
  }
  const size_t publish_end =
      std::min(token_ids.size() / block_size(), blocks.size() - 1);
  VLOG(1) << "[LinearCache] manager=" << this
          << " decode=" << options_.instance_is_decode()
          << " blocks=" << blocks.size() << " publish_end=" << publish_end;
  if (publish_end <= existed_shared_blocks_num) {
    return;
  }
  CHECK_GE(block_hashes.size(), publish_end);
  BlockManagerImpl::cache(token_ids.slice(0, publish_end * block_size()),
                          blocks,
                          existed_shared_blocks_num,
                          mm_data,
                          block_hashes);
}

}  // namespace xllm
