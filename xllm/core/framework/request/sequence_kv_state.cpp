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

#include "sequence_kv_state.h"

#include <algorithm>
#include <iterator>
#include <limits>

namespace xllm {

namespace {
// Empty block list returned by read views when a BlockType is absent from the
// map. Static so the returned Slice / reference stays valid.
const std::vector<Block>& empty_blocks() {
  static const std::vector<Block> kEmpty;
  return kEmpty;
}

}  // namespace

size_t KVCacheState::kv_cache_tokens_num() const {
  return kv_cache_tokens_num_;
}

void KVCacheState::set_kv_cache_tokens_num(size_t num) {
  kv_cache_tokens_num_ = num;
}

void KVCacheState::incr_kv_cache_tokens_num(size_t num) {
  CHECK(kv_cache_tokens_num_ + num <= current_max_tokens_capacity());
  kv_cache_tokens_num_ += num;
  slice_window_pos_ += num;
}

size_t KVCacheState::kv_written_tokens_num() const {
  return kv_written_tokens_num_;
}

void KVCacheState::set_kv_written_tokens_num(size_t num) {
  CHECK_GE(num, kv_written_tokens_num_)
      << "kv_written_tokens_num_ must not decrease: " << num << " < "
      << kv_written_tokens_num_;
  if (num > kv_written_tokens_num_) {
    prev_written_tokens_num_ = kv_written_tokens_num_;
    kv_written_tokens_num_ = num;
  }
}

Slice<Block> KVCacheState::blocks(BlockType type) const {
  const auto it = composite_blocks_.find(type);
  return it == composite_blocks_.end() ? Slice<Block>(empty_blocks())
                                       : Slice<Block>(it->second);
}

std::vector<Block>* KVCacheState::mutable_blocks(BlockType type) {
  return &composite_blocks_[type];
}

size_t KVCacheState::num_blocks(BlockType type) const {
  const auto it = composite_blocks_.find(type);
  return it == composite_blocks_.end() ? 0 : it->second.size();
}

bool KVCacheState::has_any_blocks() const {
  // Cache-bearing types only; EMBEDDING is a per-sequence resource block, not
  // token cache, and must not count toward "the sequence already holds cache".
  for (const BlockType type : {BlockType::KV, BlockType::SWA}) {
    const auto it = composite_blocks_.find(type);
    if (it != composite_blocks_.end() && !it->second.empty()) {
      return true;
    }
  }
  return false;
}

std::vector<int32_t> KVCacheState::cache_slots(BlockType type,
                                               int32_t pos_start,
                                               int32_t pos_end) {
  const auto it = composite_blocks_.find(type);
  CHECK(it != composite_blocks_.end() && !it->second.empty())
      << "no cache blocks available";
  const std::vector<Block>& bs = it->second;

  std::vector<int32_t> slots;
  slots.reserve(pos_end - pos_start);

  const size_t block_size = bs[0].size();
  for (int32_t i = pos_start; i < pos_end; ++i) {
    const int32_t block_id = bs[i / block_size].id();
    const int32_t block_offset = i % block_size;
    slots.push_back(block_id * block_size + block_offset);
  }
  return slots;
}

void KVCacheState::add_blocks(BlockType type, std::vector<Block>&& new_blocks) {
  remember_block_size(type, new_blocks);
  std::vector<Block>& bs = composite_blocks_[type];
  bs.insert(bs.end(),
            std::make_move_iterator(new_blocks.begin()),
            std::make_move_iterator(new_blocks.end()));
  new_blocks.clear();
}

void KVCacheState::remember_block_size(BlockType type,
                                       const std::vector<Block>& blocks) {
  for (const Block& block : blocks) {
    if (!block.is_valid()) {
      continue;
    }
    const auto [it, inserted] = block_sizes_.emplace(type, block.size());
    CHECK(inserted || it->second == block.size())
        << "block size changed for cache type " << static_cast<int32_t>(type);
    return;
  }
}

void KVCacheState::erase_blocks(BlockType type) {
  composite_blocks_.erase(type);
  block_sizes_.erase(type);
  num_cached_blocks_.erase(type);
}

std::vector<Block> KVCacheState::take_blocks(BlockType type) {
  auto it = composite_blocks_.find(type);
  if (it == composite_blocks_.end()) {
    num_cached_blocks_.erase(type);
    block_sizes_.erase(type);
    return {};
  }
  std::vector<Block> blocks = std::move(it->second);
  composite_blocks_.erase(it);
  block_sizes_.erase(type);
  num_cached_blocks_.erase(type);
  return blocks;
}

size_t KVCacheState::prefix_cached_blocks(BlockType type) const {
  if (type != BlockType::KV || prefix_cached_tokens_ == 0) {
    return 0;
  }
  if (const auto size_it = block_sizes_.find(type);
      size_it != block_sizes_.end() && size_it->second > 0) {
    return prefix_cached_tokens_ / size_it->second;
  }
  const Slice<Block> bs = blocks(type);
  for (const auto& b : bs) {
    if (b.is_valid()) {
      return prefix_cached_tokens_ / b.size();
    }
  }
  return 0;
}

void KVCacheState::replace_composite_blocks(BlockType type,
                                            std::vector<Block>&& blocks,
                                            size_t cache_publish_cursor) {
  CHECK_LE(cache_publish_cursor, blocks.size());
  remember_block_size(type, blocks);
  composite_blocks_[type] = std::move(blocks);
  // LINEAR does not use the prefix-cache insertion cursors. Its vector length
  // stays fixed as tokens grow, so no publish position applies.
  if (type == BlockType::LINEAR) {
    num_cached_blocks_.erase(type);
    return;
  }
  num_cached_blocks_[type] = cache_publish_cursor;
}

size_t KVCacheState::num_cached_blocks(BlockType type) const {
  const auto it = num_cached_blocks_.find(type);
  return it == num_cached_blocks_.end() ? 0 : it->second;
}

const std::map<BlockType, size_t>& KVCacheState::num_cached_blocks() const {
  return num_cached_blocks_;
}

void KVCacheState::set_num_cached_blocks(BlockType type, size_t n) {
  num_cached_blocks_[type] = n;
}

void KVCacheState::set_slice_window_size(uint32_t size) {
  CHECK(size > 0);
  CHECK(!blocks(BlockType::SWA).empty());
  slice_window_size_ = size;
  slice_window_pos_ = 0;
  slice_window_buffer_ = size;
}

void KVCacheState::update_slice_window_pos() {
  if (slice_window_size_ > 0) {
    if (slice_window_pos_ >= slice_window_buffer_) {
      // Preserve the legacy cursor contract for non-composite block managers.
      // CompositeBlockManager exposes DSA SWA tables as absolute logical
      // columns instead.
      slice_window_pos_ = slice_window_pos_ % slice_window_size_;
    }
  }
}

size_t KVCacheState::current_max_tokens_capacity() const {
  for (const BlockType type : {BlockType::KV, BlockType::SWA}) {
    const Slice<Block> held = blocks(type);
    if (held.empty()) {
      continue;
    }
    const auto size_it = block_sizes_.find(type);
    CHECK(size_it != block_sizes_.end());
    // SWA tables retain absolute logical columns, including placeholders for
    // slid-out blocks. Their length bounds committed tokens, not ring memory.
    return held.size() * size_it->second;
  }
  return 0;
}

int32_t KVCacheState::last_block_id(BlockType type) const {
  const Slice<Block> type_blocks = blocks(type);
  return type_blocks.empty() || !type_blocks.back().is_valid()
             ? -1
             : type_blocks.back().id();
}

void KVCacheState::set_transfer_kv_info(TransferKVInfo&& info) {
  transfer_kv_info_ = std::move(info);
}

std::optional<TransferKVInfo>& KVCacheState::transfer_kv_info() {
  return transfer_kv_info_;
}

size_t KVCacheState::next_transfer_block_idx() const {
  return next_transfer_block_idx_;
}

void KVCacheState::set_next_transfer_block_idx(size_t idx) {
  next_transfer_block_idx_ = idx;
}

void KVCacheState::advance_transfer_block_idx(size_t idx) {
  next_transfer_block_idx_ = std::max(next_transfer_block_idx_, idx);
}

size_t KVCacheState::next_group_transfer_block_idx(BlockType type) const {
  const auto it = next_group_transfer_block_idxes_.find(type);
  return it == next_group_transfer_block_idxes_.end() ? 0 : it->second;
}

void KVCacheState::advance_group_transfer_block_idx(BlockType type,
                                                    size_t idx) {
  size_t& cursor = next_group_transfer_block_idxes_[type];
  cursor = std::max(cursor, idx);
}

void KVCacheState::reset() {
  kv_cache_tokens_num_ = 0;
  kv_written_tokens_num_ = 0;
  prev_written_tokens_num_ = 0;
  prefix_cached_tokens_ = 0;
  prefix_cache_matched_ = false;
  num_cached_blocks_.clear();
  pushed_local_block_count_ = 0;
  composite_blocks_.clear();
  block_sizes_.clear();
  src_blocks_.clear();
  need_swap_ = false;
  transfer_kv_info_.reset();
  next_transfer_block_idx_ = 0;
  next_group_transfer_block_idxes_.clear();
}

void KVCacheState::process_beam_search(std::optional<Block> new_block) {
  // Beam search only operates on the flat attention KV group.
  std::vector<Block>& kv = composite_blocks_[BlockType::KV];
  kv.clear();
  kv = std::move(src_blocks_);

  if (new_block.has_value()) {
    kv.pop_back();
    kv.emplace_back(new_block.value());
  }
}

}  // namespace xllm
