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
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "core/common/metrics.h"
#if defined(USE_MUSA)
#include "core/framework/block/musa/gdn_prefix_transfer.h"
#endif
#include "core/framework/config/scheduler_config.h"
#include "core/framework/model/model_input_params.h"
#include "core/framework/prefix_cache/linear_state_prefix_cache.h"
#include "core/framework/request/sequence.h"

namespace xllm {

#if defined(USE_MUSA)
namespace {

constexpr size_t kSinglepassWarmMinAdvance = 512;
constexpr size_t kSinglepassColdStride = 2048;

}  // namespace

bool LinearStateBlockManager::has_pending_singlepass_key(
    const PrefixCache* cache,
    const XXH3Key& key) const {
  std::lock_guard<std::mutex> lock(pending_singlepass_mutex_);
  FixedStringKeyEqual eq;
  for (const auto& entry : pending_singlepass_entries_) {
    if (entry.prefix_cache == cache && eq(entry.key, key)) {
      return true;
    }
  }
  return false;
}

void LinearStateBlockManager::enqueue_pending_singlepass_entry(
    PrefixCache* cache,
    const XXH3Key& key,
    Block&& ckpt_block) {
  std::lock_guard<std::mutex> lock(pending_singlepass_mutex_);
  pending_singlepass_entries_.push_back(
      PendingSinglepassGdnEntry{cache, key, std::move(ckpt_block)});
}
#endif  // defined(USE_MUSA)

bool last_decode_step_crosses_checkpoint(const Sequence& sequence,
                                         size_t checkpoint_stride) {
  return last_decode_step_checkpoint_row(sequence, checkpoint_stride)
      .has_value();
}

std::optional<size_t> last_decode_step_checkpoint_row(
    const Sequence& sequence,
    size_t checkpoint_stride) {
  CHECK_GT(checkpoint_stride, 0u);
  // HBM cache only. Use confirmed written tokens so overlap scheduling does
  // not shift the completed decode step ahead by an unconfirmed token.
  const size_t confirmed_tokens = sequence.kv_state().kv_written_tokens_num();
  const size_t accepted_length = sequence.accepted_length();
  if (confirmed_tokens <= accepted_length + 1) {
    return std::nullopt;
  }
  const size_t begin = confirmed_tokens - accepted_length - 1;
  if (begin / checkpoint_stride == confirmed_tokens / checkpoint_stride) {
    return std::nullopt;
  }
  const size_t boundary =
      confirmed_tokens / checkpoint_stride * checkpoint_stride;
  return boundary - begin - 1;
}

LinearStateBlockManager::LinearStateBlockManager(const Options& options)
    : BlockManagerImpl(options),
      num_active_slots_(options_.num_blocks()),
#if defined(USE_MUSA)
      num_ckpt_slots_(options_.enable_prefix_cache()
                          ? options_.num_linear_ckpt_slots()
                          : 0u),
      num_host_ckpt_slots_(
          (options_.enable_prefix_cache() && !options_.instance_is_decode() &&
           num_ckpt_slots_ > 0)
              ? musa::resolve_gdn_host_ckpt_slots(num_ckpt_slots_)
              : 0u) {
#else
      num_ckpt_slots_(0u),
      num_host_ckpt_slots_(0u) {
#endif
  CHECK(options_.block_type() == BlockType::LINEAR)
      << "LinearStateBlockManager requires BlockType::LINEAR";
  block_size_ =
      static_cast<size_t>(std::max(options_.linear_checkpoint_stride(), 0));
  init_prefix_cache();
  CHECK_GT(options_.num_blocks(), 1u)
      << "linear-state leaf needs at least one usable slot (plus padding)";
  if (num_ckpt_slots_ > 0) {
    ckpt_free_ids_.reserve(num_ckpt_slots_);
    for (uint32_t i = num_ckpt_slots_; i > 0; --i) {
      ckpt_free_ids_.push_back(static_cast<int32_t>(num_active_slots_ + i - 1));
    }
    hbm_ckpt_keys_.resize(num_ckpt_slots_);
    hbm_ckpt_has_key_.assign(num_ckpt_slots_, 0);
  }
  if (num_host_ckpt_slots_ > 0) {
    host_ckpt_free_ids_.reserve(num_host_ckpt_slots_);
    const uint32_t host_base = num_active_slots_ + num_ckpt_slots_;
    for (uint32_t i = num_host_ckpt_slots_; i > 0; --i) {
      host_ckpt_free_ids_.push_back(static_cast<int32_t>(host_base + i - 1));
    }
    PrefixCache::Options host_ckpt_cache_options;
    host_ckpt_cache_options.block_size(block_size_)
        .num_lookahead_tokens(options_.num_lookahead_tokens())
        .block_type(options_.block_type());
    host_ckpt_prefix_cache_ =
        std::make_unique<LinearStatePrefixCache>(host_ckpt_cache_options);
  }
}

LinearStateBlockManager::~LinearStateBlockManager() {
  flush_pending_linear_checkpoints();
  host_ckpt_prefix_cache_.reset();
}

std::optional<std::vector<Block>>
LinearStateBlockManager::allocate_for_sequence(Sequence* seq,
                                               size_t /*num_tokens*/) {
  if (seq == nullptr) {
    return std::nullopt;
  }
  if (seq->is_prefill_stage()) {
#if defined(USE_MUSA)
    if (!options_.instance_is_decode()) {
      return allocate_prefill(seq, seq->kv_state());
    }
    std::vector<Block>* blocks =
        seq->kv_state().mutable_blocks(BlockType::LINEAR);
    if (blocks->size() > 1) {
      blocks->erase(blocks->begin(), blocks->end() - 1);
    }
    return allocate_decode(seq, seq->kv_state());
#else
    return allocate_prefill(seq, seq->kv_state());
#endif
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

  Block source;
  if (source_index < keep) {
    source = blocks[source_index];
  }

  if (!source.is_valid()) {
    host_state.erase_blocks(BlockType::LINEAR);
    return;
  }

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

int32_t LinearStateBlockManager::alloc_ckpt_slot_locked() {
  std::lock_guard<std::mutex> lock(ckpt_mutex_);
  if (ckpt_free_ids_.empty()) {
    return -1;
  }
  const int32_t id = ckpt_free_ids_.back();
  ckpt_free_ids_.pop_back();
  return id;
}

int32_t LinearStateBlockManager::alloc_host_ckpt_slot_locked() {
  std::lock_guard<std::mutex> lock(ckpt_mutex_);
  if (host_ckpt_free_ids_.empty()) {
    return -1;
  }
  const int32_t id = host_ckpt_free_ids_.back();
  host_ckpt_free_ids_.pop_back();
  return id;
}

void LinearStateBlockManager::record_hbm_ckpt_key(int32_t hbm_ckpt_id,
                                                  const XXH3Key& key) {
  const int32_t idx = hbm_ckpt_id - static_cast<int32_t>(num_active_slots_);
  if (idx >= 0 && static_cast<size_t>(idx) < hbm_ckpt_keys_.size()) {
    hbm_ckpt_keys_[static_cast<size_t>(idx)] = key;
    hbm_ckpt_has_key_[static_cast<size_t>(idx)] = 1;
  }
}

Block LinearStateBlockManager::find_any_checkpoint(const XXH3Key& key) {
  if (prefix_cache_ != nullptr) {
    Block b = prefix_cache_->find(key);
    if (b.is_valid()) {
      return b;
    }
  }
  if (host_ckpt_prefix_cache_ != nullptr) {
    Block b = host_ckpt_prefix_cache_->find(key);
    if (b.is_valid()) {
      return b;
    }
  }
  return Block();
}

bool LinearStateBlockManager::has_any_checkpoint_or_pending(
    const XXH3Key& key) {
  if (find_any_checkpoint(key).is_valid()) {
    return true;
  }
#if defined(USE_MUSA)
  if (prefix_cache_ != nullptr &&
      has_pending_singlepass_key(prefix_cache_.get(), key)) {
    return true;
  }
  if (host_ckpt_prefix_cache_ != nullptr &&
      has_pending_singlepass_key(host_ckpt_prefix_cache_.get(), key)) {
    return true;
  }
#endif
  return false;
}

int32_t LinearStateBlockManager::acquire_hbm_ckpt_slot_with_demote(
    std::vector<BlockTransferInfo>* swap_transfers) {
  int32_t ckpt_id = alloc_ckpt_slot_locked();
  if (ckpt_id >= 0) {
    return ckpt_id;
  }
  if (prefix_cache_ == nullptr || prefix_cache_->evict(1) == 0) {
    return -1;
  }
  ckpt_id = alloc_ckpt_slot_locked();
  if (ckpt_id < 0) {
    return -1;
  }
  const int32_t hbm_idx = ckpt_id - static_cast<int32_t>(num_active_slots_);
#if defined(USE_MUSA)
  if (swap_transfers != nullptr && num_host_ckpt_slots_ > 0 &&
      host_ckpt_prefix_cache_ != nullptr && hbm_idx >= 0 &&
      static_cast<size_t>(hbm_idx) < hbm_ckpt_has_key_.size() &&
      hbm_ckpt_has_key_[static_cast<size_t>(hbm_idx)] != 0) {
    const XXH3Key victim_key = hbm_ckpt_keys_[static_cast<size_t>(hbm_idx)];
    if (!host_ckpt_prefix_cache_->contains(victim_key) &&
        !has_pending_singlepass_key(host_ckpt_prefix_cache_.get(),
                                    victim_key)) {
      int32_t host_id = alloc_host_ckpt_slot_locked();
      if (host_id < 0) {
        host_ckpt_prefix_cache_->evict(1);
        host_id = alloc_host_ckpt_slot_locked();
      }
      if (host_id >= 0) {
        BlockTransferInfo demote_tx(-1, -1);
        if (musa::encode_gdn_host_demote(ckpt_id, host_id, &demote_tx)) {
          swap_transfers->emplace_back(std::move(demote_tx));
          Block host_block(host_id, block_allocator());
          host_block.set_hash_value(victim_key.data);
          enqueue_pending_singlepass_entry(
              host_ckpt_prefix_cache_.get(), victim_key, std::move(host_block));
        } else {
          std::lock_guard<std::mutex> lock(ckpt_mutex_);
          host_ckpt_free_ids_.push_back(host_id);
        }
      }
    }
  }
#else
  (void)swap_transfers;
  (void)hbm_idx;
#endif
  return ckpt_id;
}

void LinearStateBlockManager::free(Block* block) {
  CHECK(block != nullptr && block->id() != 0);
  if (ckpt_backing_wrapper_ != nullptr &&
      block->id() >= static_cast<int32_t>(num_active_slots_)) {
    ckpt_backing_wrapper_->free(block);
    return;
  }
  if (num_ckpt_slots_ > 0 &&
      block->id() >= static_cast<int32_t>(num_active_slots_)) {
    const int32_t block_id = block->id();
    const bool is_hbm_ckpt =
        block_id < static_cast<int32_t>(num_active_slots_ + num_ckpt_slots_);
    block->dec_ref_count();
    if (is_hbm_ckpt) {
      if (prefix_cache_ != nullptr) {
        prefix_cache_->update_evictable(block);
      }
    } else if (host_ckpt_prefix_cache_ != nullptr) {
      host_ckpt_prefix_cache_->update_evictable(block);
    }
    if (block->ref_count() == 0) {
      std::lock_guard<std::mutex> lock(ckpt_mutex_);
      if (is_hbm_ckpt) {
        ckpt_free_ids_.push_back(block_id);
      } else {
        host_ckpt_free_ids_.push_back(block_id);
      }
    }
    return;
  }
  BlockManagerImpl::free(block);
}

std::optional<std::vector<Block>> LinearStateBlockManager::allocate_prefill(
    Sequence* seq,
    KVCacheState& kv_state) {
  CHECK_LE(kv_state.blocks(BlockType::LINEAR).size(), 2u);

  if (seq->kv_cache_tokens_num() > seq->kv_state().kv_cache_tokens_num()) {
    if (num_ckpt_slots_ > 0 && ckpt_backing_manager_ == nullptr) {
      const size_t target_tokens = seq->kv_cache_tokens_num();
      if (target_tokens > 0 && block_size() > 0 &&
          (target_tokens % block_size()) == 0) {
        const size_t checkpoint_index = target_tokens / block_size() - 1;
        const LeafBlockHashes owned_hashes =
            compute_leaf_block_hashes(*seq, *this);
        const Slice<XXH3Key> hashes = owned_hashes.slice();
        if (checkpoint_index < hashes.size()) {
          Block ckpt_src = find_any_checkpoint(hashes[checkpoint_index]);
          if (ckpt_src.is_valid()) {
            kv_state.erase_blocks(BlockType::LINEAR);
            std::vector<Block> live = block_allocator()->allocate(1);
            if (live.empty()) {
              return std::nullopt;
            }
            std::vector<Block> shared_src;
            shared_src.emplace_back(std::move(ckpt_src));
            kv_state.replace_composite_blocks(BlockType::LINEAR,
                                              std::move(shared_src),
                                              /*cache_publish_cursor=*/0);
            return live;
          }
        }
      }
    }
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
          << seq->request_id() << " seq_id=" << seq->seq_id()
          << " free_slots=" << num_free_blocks();
      return std::nullopt;
    }
    return std::vector<Block>{};
  }

  if (num_ckpt_slots_ == 0 && ckpt_backing_manager_ == nullptr &&
      !seq->is_graph_warmup() && prefix_cache_ != nullptr && !blocks->empty()) {
    const size_t stride = block_size();
    const size_t cached_tokens = seq->kv_cache_tokens_num();
    if (cached_tokens != 0 && cached_tokens % stride == 0) {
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
    Sequence* seq,
    KVCacheState& kv_state) {
  std::vector<Block>* blocks = kv_state.mutable_blocks(BlockType::LINEAR);
  CHECK_LE(blocks->size(), 2u);
  if (seq->is_prefill_stage()) {
    if (!blocks->empty()) {
      return std::vector<Block>{};
    }
    std::vector<Block> allocated = block_allocator()->allocate(1);
    return allocated.empty()
               ? std::nullopt
               : std::optional<std::vector<Block>>(std::move(allocated));
  }

  if (blocks->empty()) {
    std::vector<Block> allocated = block_allocator()->allocate(1);
    return allocated.empty()
               ? std::nullopt
               : std::optional<std::vector<Block>>(std::move(allocated));
  }

#if defined(USE_MUSA)
  if (options_.instance_is_decode()) {
    if (blocks->size() > 1) {
      blocks->erase(blocks->begin(), blocks->end() - 1);
    }
    return std::vector<Block>{};
  }
#endif

  CHECK(blocks->back().is_valid());
#if defined(USE_MUSA)
  if (blocks->size() == 2 &&
      kv_state.kv_cache_tokens_num() <= seq->num_prompt_tokens()) {
    blocks->erase(blocks->begin());
  }
#endif

  const bool can_write_in_place = blocks->back().ref_count() == 1;
  const size_t checkpoint_stride = block_size();
  const size_t cached_tokens = seq->kv_state().kv_cache_tokens_num();
  const size_t written_tokens = seq->kv_state().kv_written_tokens_num();
  // An unconfirmed step landing on a checkpoint boundary (for example, an
  // aligned prompt tail under schedule overlap) has not yet been confirmed or
  // offloaded; preserve its slot as the read source rather than overwriting it
  // in place on the next decode step.
  const bool unconfirmed_boundary_write =
      cached_tokens > 0 && cached_tokens % checkpoint_stride == 0 &&
      written_tokens < cached_tokens;

  if (blocks->size() == 2) {
    const Block& previous_read = blocks->front();
    if (previous_read.is_valid() && previous_read.ref_count() == 1 &&
        (!can_write_in_place ||
         !last_decode_step_crosses_checkpoint(*seq, checkpoint_stride))) {
      std::iter_swap(blocks->begin(), blocks->begin() + 1);
      return std::vector<Block>{};
    }
    if (can_write_in_place) {
      blocks->erase(blocks->begin());
    }
  }

  const size_t decode_width =
      static_cast<size_t>(options_.num_speculative_tokens()) + 1;
  if (can_write_in_place && !unconfirmed_boundary_write &&
      decode_width < checkpoint_stride - cached_tokens % checkpoint_stride) {
    return std::vector<Block>{};
  }
  std::vector<Block> allocated = block_allocator()->allocate(1);
  if (!can_write_in_place) {
    if (allocated.empty()) {
      return std::nullopt;
    }
    if (blocks->size() == 2) {
      blocks->erase(blocks->begin());
    }
  }
  return allocated;
}

void LinearStateBlockManager::publish_linear_checkpoint(
    Sequence* seq,
    KVCacheState& kv_state,
    std::vector<BlockTransferInfo>* swap_transfers) {
#if !defined(USE_MUSA)
  (void)seq;
  (void)kv_state;
  (void)swap_transfers;
  return;
#else
  if (num_ckpt_slots_ == 0 || seq == nullptr || seq->is_graph_warmup() ||
      prefix_cache_ == nullptr || swap_transfers == nullptr ||
      options_.instance_is_decode()) {
    return;
  }
  std::vector<Block>* blocks = kv_state.mutable_blocks(BlockType::LINEAR);
  if (blocks == nullptr || blocks->empty()) {
    return;
  }
  {
    Block& live_block = blocks->back();
    if (!live_block.is_valid() || live_block.id() <= 0 ||
        live_block.id() >= static_cast<int32_t>(num_active_slots_)) {
      return;
    }
    const size_t chunk_stride = block_size();
    const size_t start_pos = seq->kv_cache_tokens_num();
    const size_t total_tokens = seq->num_tokens();
    if (chunk_stride == 0 || total_tokens <= chunk_stride ||
        start_pos >= total_tokens - 1) {
      return;
    }
    const size_t step_end_tokens =
        std::min<size_t>(total_tokens, kv_state.current_max_tokens_capacity());
    const size_t max_ckpt_pos =
        std::min<size_t>(step_end_tokens, total_tokens - 1);
    if (max_ckpt_pos <= start_pos || max_ckpt_pos < chunk_stride) {
      return;
    }

    const size_t initial_hit = seq->num_prefix_cache_tokens();
    const bool started_cold = (initial_hit == 0);
    const size_t warm_min_advance =
        std::max<size_t>(chunk_stride, kSinglepassWarmMinAdvance);
    const size_t cold_stride =
        ((kSinglepassColdStride + chunk_stride - 1) / chunk_stride) *
        chunk_stride;

    const musa::GdnChatCheckpointBounds bounds =
        musa::find_gdn_chat_checkpoint_bounds(
            seq->tokens(), total_tokens, chunk_stride);

    std::vector<size_t> candidate_positions;
    candidate_positions.reserve(8);

    auto near_chat_boundary = [&](size_t pos) -> bool {
      if (!bounds.has_chat_boundaries) {
        return false;
      }
      if (bounds.hist_ckpt > 0) {
        const size_t diff = pos > bounds.hist_ckpt ? pos - bounds.hist_ckpt
                                                   : bounds.hist_ckpt - pos;
        if (diff < 256) {
          return true;
        }
      }
      if (bounds.end_ckpt > 0) {
        const size_t diff = pos > bounds.end_ckpt ? pos - bounds.end_ckpt
                                                  : bounds.end_ckpt - pos;
        if (diff < 256) {
          return true;
        }
      }
      return false;
    };

    if (cold_stride > 0 &&
        (started_cold || (step_end_tokens - start_pos) >= 4096)) {
      const size_t first_mult = ((start_pos / cold_stride) + 1) * cold_stride;
      for (size_t p = first_mult; p <= max_ckpt_pos; p += cold_stride) {
        if (p == step_end_tokens || !near_chat_boundary(p)) {
          candidate_positions.push_back(p);
        }
      }
    }

    if (step_end_tokens <= max_ckpt_pos &&
        (step_end_tokens % chunk_stride) == 0 &&
        step_end_tokens >= start_pos + 256) {
      candidate_positions.push_back(step_end_tokens);
    }

    if (bounds.has_chat_boundaries) {
      if (bounds.hist_ckpt > start_pos && bounds.hist_ckpt <= max_ckpt_pos) {
        const size_t req_adv =
            (started_cold || bounds.hist_ckpt == step_end_tokens)
                ? std::max<size_t>(chunk_stride * 4, 256)
                : warm_min_advance;
        if (bounds.hist_ckpt >= start_pos + req_adv) {
          candidate_positions.push_back(bounds.hist_ckpt);
        }
      }
      if (bounds.end_ckpt > start_pos && bounds.end_ckpt <= max_ckpt_pos) {
        if (started_cold || bounds.hist_ckpt > initial_hit + 192) {
          const size_t base_pos = std::max<size_t>(start_pos, bounds.hist_ckpt);
          const size_t min_end_advance = started_cold ? 256 : 512;
          if (bounds.end_ckpt >= base_pos + min_end_advance) {
            candidate_positions.push_back(bounds.end_ckpt);
          }
        } else {
          const size_t req_adv = (bounds.end_ckpt == step_end_tokens)
                                     ? std::max<size_t>(chunk_stride * 4, 256)
                                     : warm_min_advance;
          if (bounds.end_ckpt >= start_pos + req_adv) {
            candidate_positions.push_back(bounds.end_ckpt);
          }
        }
      }
    } else {
      const size_t fallback_stride = std::max<size_t>(chunk_stride, 2048);
      const size_t fallback_ckpt =
          ((total_tokens - 1) / fallback_stride) * fallback_stride;
      const size_t req_adv = (started_cold || fallback_ckpt == step_end_tokens)
                                 ? std::max<size_t>(chunk_stride * 4, 256)
                                 : warm_min_advance;
      if (fallback_ckpt > start_pos && fallback_ckpt <= max_ckpt_pos &&
          fallback_ckpt >= start_pos + req_adv) {
        candidate_positions.push_back(fallback_ckpt);
      }
    }

    if (candidate_positions.empty()) {
      return;
    }
    std::sort(candidate_positions.begin(), candidate_positions.end());
    candidate_positions.erase(
        std::unique(candidate_positions.begin(), candidate_positions.end()),
        candidate_positions.end());

    const LeafBlockHashes owned_hashes = compute_leaf_block_hashes(*seq, *this);
    const Slice<XXH3Key> hashes = owned_hashes.slice();

    for (size_t target_pos : candidate_positions) {
      if (target_pos <= start_pos || target_pos > max_ckpt_pos ||
          (target_pos % chunk_stride) != 0) {
        continue;
      }
      const size_t checkpoint_index = target_pos / chunk_stride;
      if (checkpoint_index == 0 || checkpoint_index > hashes.size()) {
        continue;
      }
      const XXH3Key& hash_key = hashes[checkpoint_index - 1];
      if (has_any_checkpoint_or_pending(hash_key)) {
        continue;
      }
      int32_t ckpt_id = acquire_hbm_ckpt_slot_with_demote(swap_transfers);
      if (ckpt_id < 0) {
        break;
      }
      const int32_t offset_tokens =
          static_cast<int32_t>(target_pos - start_pos);
      const bool is_end_of_step = (target_pos == step_end_tokens);
      BlockTransferInfo transfer(-1, -1);
      if (!musa::encode_gdn_singlepass_checkpoint(live_block.id(),
                                                  ckpt_id,
                                                  offset_tokens,
                                                  is_end_of_step,
                                                  &transfer)) {
        std::lock_guard<std::mutex> lock(ckpt_mutex_);
        ckpt_free_ids_.push_back(ckpt_id);
        continue;
      }
      record_hbm_ckpt_key(ckpt_id, hash_key);
      Block ckpt_block(ckpt_id, block_allocator());
      ckpt_block.set_hash_value(hash_key.data);
      enqueue_pending_singlepass_entry(
          prefix_cache_.get(), hash_key, std::move(ckpt_block));
      swap_transfers->emplace_back(std::move(transfer));
    }
  }
#endif
}

std::vector<Block> LinearStateBlockManager::allocate_shared(
    const Slice<int32_t>& token_ids,
    const Slice<Block>& existed_shared_blocks,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes) {
  if (ckpt_backing_wrapper_ != nullptr) {
    return ckpt_backing_wrapper_->allocate_shared(
        token_ids, existed_shared_blocks, mm_data, block_hashes);
  }
  if (token_ids.size() == 0 || prefix_cache_ == nullptr) {
    return {};
  }
  std::vector<Block> blocks = prefix_cache_->match(
      token_ids, existed_shared_blocks, mm_data, block_hashes);
  if (host_ckpt_prefix_cache_ != nullptr) {
    std::vector<Block> l2_blocks = host_ckpt_prefix_cache_->match(
        token_ids, existed_shared_blocks, mm_data, block_hashes);
    if (l2_blocks.size() > blocks.size()) {
      blocks.resize(l2_blocks.size());
    }
    for (size_t i = 0; i < l2_blocks.size(); ++i) {
      if (!l2_blocks[i].is_valid()) {
        continue;
      }
      if (!blocks[i].is_valid()) {
        blocks[i] = std::move(l2_blocks[i]);
      }
    }
  }
  return blocks;
}

void LinearStateBlockManager::cache(const Slice<int32_t>& token_ids,
                                    std::vector<Block>& blocks,
                                    size_t existed_shared_blocks_num,
                                    const MMData& mm_data,
                                    const Slice<XXH3Key>& block_hashes) {
  if (num_ckpt_slots_ > 0 || ckpt_backing_manager_ != nullptr) {
    return;
  }
  if (blocks.empty() || prefix_cache_ == nullptr) {
    return;
  }
  const size_t publish_end =
      std::min(token_ids.size() / block_size(), blocks.size() - 1);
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

void LinearStateBlockManager::flush_pending_linear_checkpoints() {
#if defined(USE_MUSA)
  std::vector<PendingSinglepassGdnEntry> to_flush;
  {
    std::lock_guard<std::mutex> lock(pending_singlepass_mutex_);
    if (pending_singlepass_entries_.empty()) {
      return;
    }
    to_flush.swap(pending_singlepass_entries_);
  }
  for (auto& entry : to_flush) {
    if (entry.prefix_cache == nullptr || !entry.ckpt_block.is_valid()) {
      continue;
    }
    if (entry.prefix_cache->find(entry.key).is_valid()) {
      continue;
    }
    std::vector<Block> single;
    single.emplace_back(std::move(entry.ckpt_block));
    entry.prefix_cache->insert(single);
  }
#endif
}

void LinearStateBlockManager::reset_prefix_cache() {
  flush_pending_linear_checkpoints();
  BlockManagerImpl::reset_prefix_cache();
  if (host_ckpt_prefix_cache_ != nullptr) {
    host_ckpt_prefix_cache_->evict(host_ckpt_prefix_cache_->num_blocks());
  }
}

}  // namespace xllm
