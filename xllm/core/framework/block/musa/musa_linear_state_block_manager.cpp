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

#include "core/framework/block/musa/musa_linear_state_block_manager.h"

#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "core/common/metrics.h"
#include "core/framework/block/musa/gdn_prefix_transfer.h"
#include "core/framework/model/model_input_params.h"
#include "core/framework/prefix_cache/linear_state_prefix_cache.h"
#include "core/framework/request/sequence.h"

namespace xllm::musa {

namespace {

constexpr size_t kSinglepassWarmMinAdvance = 512;
constexpr size_t kSinglepassColdStride = 2048;

}  // namespace

bool MusaLinearStateBlockManager::has_pending_singlepass_key(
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

void MusaLinearStateBlockManager::enqueue_pending_singlepass_entry(
    PrefixCache* cache,
    const XXH3Key& key,
    Block&& ckpt_block) {
  std::lock_guard<std::mutex> lock(pending_singlepass_mutex_);
  pending_singlepass_entries_.push_back(
      PendingSinglepassGdnEntry{cache, key, std::move(ckpt_block)});
}

MusaLinearStateBlockManager::MusaLinearStateBlockManager(const Options& options)
    : LinearStateBlockManager(options),
      num_active_slots_(options_.num_blocks()),
      num_ckpt_slots_(options_.enable_prefix_cache()
                          ? options_.num_linear_ckpt_slots()
                          : 0u),
      num_host_ckpt_slots_((options_.enable_prefix_cache() &&
                            !options_.instance_is_decode() &&
                            num_ckpt_slots_ > 0)
                               ? resolve_gdn_host_ckpt_slots(num_ckpt_slots_)
                               : 0u) {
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

MusaLinearStateBlockManager::~MusaLinearStateBlockManager() {
  flush_pending_linear_checkpoints();
  host_ckpt_prefix_cache_.reset();
  // Destroy prefix_cache_ before ~BlockManagerImpl() so checkpoint blocks
  // (id >= num_active_slots_) dispatch to MusaLinearStateBlockManager::free().
  prefix_cache_.reset();
}

std::optional<std::vector<Block>>
MusaLinearStateBlockManager::allocate_for_sequence(Sequence* seq,
                                                   size_t /*num_tokens*/) {
  if (seq == nullptr) {
    return std::nullopt;
  }
  if (seq->is_prefill_stage()) {
    if (options_.instance_is_decode()) {
      std::vector<Block>* blocks =
          seq->kv_state().mutable_blocks(BlockType::LINEAR);
      if (blocks->size() > 1) {
        blocks->erase(blocks->begin(), blocks->end() - 1);
      }
      return allocate_decode(seq, seq->kv_state());
    }
    return allocate_prefill(seq, seq->kv_state());
  }
  return allocate_decode(seq, seq->kv_state());
}

int32_t MusaLinearStateBlockManager::alloc_ckpt_slot_locked() {
  std::lock_guard<std::mutex> lock(ckpt_mutex_);
  if (ckpt_free_ids_.empty()) {
    return -1;
  }
  const int32_t id = ckpt_free_ids_.back();
  ckpt_free_ids_.pop_back();
  return id;
}

int32_t MusaLinearStateBlockManager::alloc_host_ckpt_slot_locked() {
  std::lock_guard<std::mutex> lock(ckpt_mutex_);
  if (host_ckpt_free_ids_.empty()) {
    return -1;
  }
  const int32_t id = host_ckpt_free_ids_.back();
  host_ckpt_free_ids_.pop_back();
  return id;
}

void MusaLinearStateBlockManager::record_hbm_ckpt_key(int32_t hbm_ckpt_id,
                                                      const XXH3Key& key) {
  const int32_t idx = hbm_ckpt_id - static_cast<int32_t>(num_active_slots_);
  if (idx >= 0 && static_cast<size_t>(idx) < hbm_ckpt_keys_.size()) {
    hbm_ckpt_keys_[static_cast<size_t>(idx)] = key;
    hbm_ckpt_has_key_[static_cast<size_t>(idx)] = 1;
  }
}

Block MusaLinearStateBlockManager::find_any_checkpoint(const XXH3Key& key) {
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

bool MusaLinearStateBlockManager::has_any_checkpoint_or_pending(
    const XXH3Key& key) {
  if (find_any_checkpoint(key).is_valid()) {
    return true;
  }
  if (prefix_cache_ != nullptr &&
      has_pending_singlepass_key(prefix_cache_.get(), key)) {
    return true;
  }
  if (host_ckpt_prefix_cache_ != nullptr &&
      has_pending_singlepass_key(host_ckpt_prefix_cache_.get(), key)) {
    return true;
  }
  return false;
}

int32_t MusaLinearStateBlockManager::acquire_hbm_ckpt_slot_with_demote(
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
        if (encode_gdn_host_demote(ckpt_id, host_id, &demote_tx)) {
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
  return ckpt_id;
}

void MusaLinearStateBlockManager::free(Block* block) {
  CHECK(block != nullptr && block->id() != 0);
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
  LinearStateBlockManager::free(block);
}

std::optional<std::vector<Block>> MusaLinearStateBlockManager::allocate_prefill(
    Sequence* seq,
    KVCacheState& kv_state) {
  CHECK_LE(kv_state.blocks(BlockType::LINEAR).size(), 2u);

  if (seq->kv_cache_tokens_num() > seq->kv_state().kv_cache_tokens_num()) {
    if (num_ckpt_slots_ > 0) {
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

  // Publish the completed HBM read source at a checkpoint boundary.
  if (num_ckpt_slots_ == 0 && !seq->is_graph_warmup() &&
      prefix_cache_ != nullptr && !blocks->empty()) {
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

std::optional<std::vector<Block>> MusaLinearStateBlockManager::allocate_decode(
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

  if (options_.instance_is_decode()) {
    if (blocks->size() > 1) {
      blocks->erase(blocks->begin(), blocks->end() - 1);
    }
    return std::vector<Block>{};
  }

  CHECK(blocks->back().is_valid());
  if (blocks->size() == 2 &&
      kv_state.kv_cache_tokens_num() <= seq->num_prompt_tokens()) {
    blocks->erase(blocks->begin());
  }

  const bool can_write_in_place = blocks->back().ref_count() == 1;
  const size_t checkpoint_stride = block_size();
  const size_t cached_tokens = seq->kv_state().kv_cache_tokens_num();
  const size_t written_tokens = seq->kv_state().kv_written_tokens_num();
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

void MusaLinearStateBlockManager::publish_linear_checkpoint(
    Sequence* seq,
    KVCacheState& kv_state,
    std::vector<BlockTransferInfo>* swap_transfers) {
  if (num_ckpt_slots_ == 0 || seq == nullptr || seq->is_graph_warmup() ||
      prefix_cache_ == nullptr || swap_transfers == nullptr ||
      options_.instance_is_decode()) {
    return;
  }
  std::vector<Block>* blocks = kv_state.mutable_blocks(BlockType::LINEAR);
  if (blocks == nullptr || blocks->empty()) {
    return;
  }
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

  const GdnChatCheckpointBounds bounds = find_gdn_chat_checkpoint_bounds(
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
      const size_t diff =
          pos > bounds.end_ckpt ? pos - bounds.end_ckpt : bounds.end_ckpt - pos;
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
    const int32_t offset_tokens = static_cast<int32_t>(target_pos - start_pos);
    const bool is_end_of_step = (target_pos == step_end_tokens);
    BlockTransferInfo transfer(-1, -1);
    if (!encode_gdn_singlepass_checkpoint(live_block.id(),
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

std::vector<Block> MusaLinearStateBlockManager::allocate_shared(
    const Slice<int32_t>& token_ids,
    const Slice<Block>& existed_shared_blocks,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes) {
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

void MusaLinearStateBlockManager::cache(const Slice<int32_t>& token_ids,
                                        std::vector<Block>& blocks,
                                        size_t existed_shared_blocks_num,
                                        const MMData& mm_data,
                                        const Slice<XXH3Key>& block_hashes) {
  if (num_ckpt_slots_ > 0) {
    return;
  }
  LinearStateBlockManager::cache(
      token_ids, blocks, existed_shared_blocks_num, mm_data, block_hashes);
}

void MusaLinearStateBlockManager::flush_pending_linear_checkpoints() {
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
}

void MusaLinearStateBlockManager::reset_prefix_cache() {
  flush_pending_linear_checkpoints();
  LinearStateBlockManager::reset_prefix_cache();
  if (host_ckpt_prefix_cache_ != nullptr) {
    host_ckpt_prefix_cache_->evict(host_ckpt_prefix_cache_->num_blocks());
  }
}

}  // namespace xllm::musa
