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

#include "sliding_window_block_manager.h"

#include <algorithm>
#include <iterator>
#include <unordered_set>

#include "core/framework/block/block_utils.h"
#include "framework/prefix_cache/prefix_cache.h"

namespace xllm {

SlidingWindowBlockManager::SlidingWindowBlockManager(const Options& options)
    : BlockManagerImpl(options) {
  CHECK(options_.block_type() == BlockType::SWA)
      << "SlidingWindowBlockManager requires BlockType::SWA";
  block_size_ = static_cast<size_t>(std::max(options_.swa_block_size(), 0));
  init_prefix_cache();
  if (options_.kv_block_size() <= 0) {
    options_.kv_block_size(options_.swa_block_size());
  }
  CHECK_GT(options_.swa_blocks_per_seq(), 0u)
      << "swa_blocks_per_seq must be positive";
  CHECK_GT(options_.kv_block_size(), 0) << "kv_block_size must be positive";
}

std::optional<std::vector<Block>>
SlidingWindowBlockManager::allocate_for_sequence(Sequence* seq,
                                                 size_t num_tokens) {
  if (seq == nullptr) {
    return std::nullopt;
  }

  KVCacheState& kv_state = seq->kv_state();
  release_out_of_window(seq, kv_state);

  const size_t block_size = this->block_size();
  CHECK_GT(block_size, 0u);
  const size_t needed = (num_tokens + block_size - 1) / block_size;

  const size_t held = kv_state.num_blocks(block_type());
  if (needed <= held) {
    return std::vector<Block>{};
  }

  // Both cases pad invalid blocks through the window start, then the growth
  // below allocates only the missing tail. A cursor behind the sequence uses
  // the cached length; a PD receive uses the already-computed remote length.
  const size_t seq_cached_tokens = seq->kv_cache_tokens_num();
  const size_t state_cached_tokens = seq->kv_state().kv_cache_tokens_num();
  size_t window_basis = 0;
  if (seq_cached_tokens > state_cached_tokens) {
    window_basis = seq_cached_tokens;
  } else if (seq->cache_allocation_mode() ==
                 CacheAllocationMode::DECODE_RECEIVE &&
             held == 0 && options_.instance_is_decode()) {
    window_basis = num_tokens;
  }

  // Defer placeholder padding until allocation succeeds so
  // CompositeBlockManager rolls back atomically on failure without leaving
  // invalid SWA slots behind.
  size_t align_len = held;
  const bool swa_replay_pending =
      kv_state.prefix_cached_tokens() > state_cached_tokens ||
      (options_.enable_swa_prefix_replay() &&
       seq->host_kv_state().prefix_cached_tokens() > seq_cached_tokens);
  if (swa_replay_pending && held == 0) {
    // Shared main KV (from HBM and/or Host restore) extends past the execution
    // cursor; allocate private SWA blocks from the sequence cursor onward while
    // keeping absolute column numbers for the slot and compressor-state tables.
    align_len = std::min(seq_cached_tokens / block_size, needed);
  } else if (window_basis > 0) {
    const size_t sliding_window_tokens =
        std::max<size_t>(options_.sliding_window_size(), 1);
    const size_t window_start = window_basis > sliding_window_tokens
                                    ? window_basis - sliding_window_tokens
                                    : 0;
    // Checkpoint offload keeps swa_blocks_per_seq blocks at the tail. That
    // span can start before the token window when the two options disagree.
    const size_t token_inactive = window_start / block_size;
    const size_t retained_blocks = std::max<size_t>(
        needed - token_inactive, options_.swa_blocks_per_seq());
    const size_t window_align_len =
        needed > retained_blocks ? needed - retained_blocks : 0;
    align_len = std::max(held, window_align_len);
  }

  const size_t pad_blocks = align_len > held ? align_len - held : 0;
  const size_t missing = needed - align_len;
  uint32_t max_recycled_ref_count = 0;
  std::vector<size_t> recyclable_indices;
  if (pad_blocks == 0 && missing > 0 && can_recycle_scheduled_blocks()) {
    recyclable_indices =
        collect_recyclable_scheduled_blocks(seq, &max_recycled_ref_count);
  }
  const size_t reuse_count = std::min(missing, recyclable_indices.size());
  const size_t alloc_count = missing - reuse_count;

  // Allocate any remaining fresh blocks BEFORE mutating kv_state so an
  // allocation shortage leaves the sequence's SWA blocks completely intact.
  std::vector<Block> fresh;
  if (alloc_count > 0) {
    fresh = block_allocator()->allocate(alloc_count);
    if (fresh.size() != alloc_count) {
      return std::nullopt;
    }
  }

  std::vector<Block> allocated;
  if (reuse_count > 0) {
    CHECK(!options_.enable_prefix_cache() && prefix_cache_ == nullptr)
        << "[SwaRecycle] Refusing to overwrite SWA blocks when prefix cache "
           "is enabled";
    // Copy (do NOT move or clear) the scheduled-but-unwritten block handles
    // into `allocated`. Keeping the original slots intact guarantees that:
    //  1) If CompositeBlockManager::allocate_sequence rolls back on another
    //     leaf (e.g., KV/LINEAR shortage), no in-flight SWA block is ever
    //     released back to the free pool while NPU compute is still using it
    //     (preventing concurrent H2D dirty writes).
    //  2) Old slots are cleared strictly by release_out_of_window() once
    //     kv_written_tokens_num() confirms the previous step finished.
    const Slice<Block> swa_blocks = kv_state.blocks(block_type());
    allocated.reserve(missing);
    for (size_t i = 0; i < reuse_count; ++i) {
      allocated.emplace_back(swa_blocks[recyclable_indices[i]]);
    }
    allocated.insert(allocated.end(),
                     std::make_move_iterator(fresh.begin()),
                     std::make_move_iterator(fresh.end()));
    VLOG(1) << "[SwaRecycle] request_id=" << seq->request_id()
            << " dp_rank=" << seq->dp_rank() << " target_tokens=" << num_tokens
            << " scheduled_tokens=" << kv_state.kv_cache_tokens_num()
            << " written_tokens=" << kv_state.kv_written_tokens_num()
            << " recycled=" << reuse_count << " fresh_alloc=" << alloc_count
            << " swa_prefix_cache=" << options_.enable_prefix_cache()
            << " swa_prefix_replay=" << options_.enable_swa_prefix_replay()
            << " prefix_cache_null=" << (prefix_cache_ == nullptr)
            << " swa_cached_blocks=" << kv_state.num_cached_blocks(block_type())
            << " swa_prefix_cached_blocks="
            << kv_state.prefix_cached_blocks(block_type())
            << " host_swa_blocks="
            << seq->host_kv_state().blocks(block_type()).size()
            << " kv_prefix_cached_tokens=" << kv_state.prefix_cached_tokens()
            << " max_ref_count=" << max_recycled_ref_count
            << " free_blocks_after=" << num_free_blocks();
  } else {
    allocated = std::move(fresh);
  }

  if (pad_blocks == 0) {
    return allocated;
  }
  std::vector<Block> result;
  result.reserve(pad_blocks + allocated.size());
  result.resize(pad_blocks);
  result.insert(result.end(),
                std::make_move_iterator(allocated.begin()),
                std::make_move_iterator(allocated.end()));
  return result;
}

bool SlidingWindowBlockManager::allocate_for_prefetch(Sequence* seq,
                                                      size_t num_tokens) {
  if (seq == nullptr || block_size() == 0) {
    return false;
  }
  const size_t block_size = this->block_size();
  const size_t target_blocks = num_tokens / block_size;
  KVCacheState& host_state = seq->host_kv_state();
  const size_t cached_blocks = host_state.prefix_cached_tokens() / block_size;
  if (target_blocks <= cached_blocks) {
    return false;
  }

  const size_t window_begin =
      target_blocks -
      swa_tail_blocks(target_blocks, options_.swa_blocks_per_seq());
  const Slice<XXH3Key> hashes = seq->block_hashes(
      static_cast<uint32_t>(block_size), options_.num_lookahead_tokens());
  CHECK_GE(hashes.size(), target_blocks);

  const Slice<Block> existing = host_state.blocks(BlockType::SWA);
  std::vector<size_t> missing_indices;
  missing_indices.reserve(target_blocks - window_begin);
  for (size_t index = window_begin; index < target_blocks; ++index) {
    if (index >= existing.size() || !existing[index].is_valid()) {
      missing_indices.push_back(index);
    }
  }

  std::vector<Block> allocated;
  if (!missing_indices.empty()) {
    allocated = allocate(missing_indices.size());
    if (allocated.size() != missing_indices.size()) {
      return false;
    }
  }

  std::vector<Block> blocks = host_state.take_blocks(BlockType::SWA);
  if (blocks.size() < target_blocks) {
    blocks.resize(target_blocks);
  }
  for (size_t i = 0; i < missing_indices.size(); ++i) {
    const size_t index = missing_indices[i];
    allocated[i].set_hash_value(hashes[index].data);
    blocks[index] = std::move(allocated[i]);
  }
  host_state.replace_composite_blocks(
      BlockType::SWA, std::move(blocks), cached_blocks);
  return true;
}

void SlidingWindowBlockManager::trim_prefetch_blocks(Sequence* seq,
                                                     size_t max_hit_tokens) {
  if (seq == nullptr || block_size() == 0) {
    return;
  }
  KVCacheState& host_state = seq->host_kv_state();
  std::vector<Block> blocks = host_state.take_blocks(BlockType::SWA);
  const size_t keep = std::min(max_hit_tokens / block_size(), blocks.size());
  const size_t window_begin = keep > options_.swa_blocks_per_seq()
                                  ? keep - options_.swa_blocks_per_seq()
                                  : 0;

  for (size_t index = 0; index < keep; ++index) {
    if (!blocks[index].is_valid() || index >= window_begin) {
      continue;
    }
    blocks[index] = Block();
  }
  blocks.resize(keep);
  std::vector<Block> retained(keep);
  std::vector<Block> published;
  const Slice<XXH3Key> hashes = seq->block_hashes(
      static_cast<uint32_t>(block_size()), options_.num_lookahead_tokens());
  for (size_t index = window_begin; index < keep; ++index) {
    if (!blocks[index].is_valid()) {
      continue;
    }
    CHECK_GT(hashes.size(), index);
    blocks[index].set_hash_value(hashes[index].data);
    published.push_back(blocks[index]);
    retained[index] = std::move(blocks[index]);
  }
  if (published.empty()) {
    host_state.erase_blocks(BlockType::SWA);
    return;
  }
  // The regular token-chain insert assumes a dense vector. SWA's logical
  // vector is sparse by design, so publish only the surviving absolute
  // checkpoint block through the block-identity overload.
  BlockManagerImpl::cache(published);
  host_state.replace_composite_blocks(
      BlockType::SWA, std::move(retained), keep);
}

bool SlidingWindowBlockManager::has_host_swa_offload() const {
  if (options_.host_num_blocks_by_type().contains(BlockType::SWA)) {
    return true;
  }
  for (const auto& counts : options_.host_counts_by_owner()) {
    if (counts.contains(BlockType::SWA)) {
      return true;
    }
  }
  return false;
}

bool SlidingWindowBlockManager::can_recycle_scheduled_blocks() const {
  if (options_.enable_prefix_cache() || prefix_cache_ != nullptr) {
    return false;
  }
  // Under SWA prefix replay, neither HBM nor Host/Store caches SWA blocks;
  // they are purely private scratch buffers on the compute stream.
  if (options_.enable_swa_prefix_replay()) {
    return true;
  }
  return !has_host_swa_offload();
}

std::vector<size_t>
SlidingWindowBlockManager::collect_recyclable_scheduled_blocks(
    Sequence* seq,
    uint32_t* max_ref_count) const {
  std::vector<size_t> indices;
  if (seq == nullptr || !seq->is_prefill_stage() || seq->check_beam_search()) {
    return indices;
  }
  const KVCacheState& kv_state = seq->kv_state();
  const size_t scheduled_tokens = kv_state.kv_cache_tokens_num();
  const size_t written_tokens = kv_state.kv_written_tokens_num();
  if (scheduled_tokens <= written_tokens) {
    return indices;
  }
  // Never overwrite any SWA blocks associated with prefix cache or Host state.
  if (kv_state.num_cached_blocks(block_type()) > 0 ||
      kv_state.prefix_cached_blocks(block_type()) > 0 ||
      !seq->host_kv_state().blocks(block_type()).empty()) {
    LOG_FIRST_N(WARNING, 32)
        << "[SwaRecycle] skip_cached_swa request_id=" << seq->request_id()
        << " swa_cached_blocks=" << kv_state.num_cached_blocks(block_type())
        << " swa_prefix_cached_blocks="
        << kv_state.prefix_cached_blocks(block_type()) << " host_swa_blocks="
        << seq->host_kv_state().blocks(block_type()).size();
    return indices;
  }
  // Same-sequence chunks execute serially on the same compute stream, so any
  // block that will slide out after the already-scheduled step completes is
  // safe to overwrite in-place for this sequence's next chunk.
  const size_t release_end =
      num_out_of_window_blocks(kv_state, scheduled_tokens);
  if (release_end == 0) {
    return indices;
  }
  const Slice<Block> swa_blocks = kv_state.blocks(block_type());
  std::unordered_set<int32_t> live_ids;
  for (size_t j = release_end; j < swa_blocks.size(); ++j) {
    if (swa_blocks[j].is_valid()) {
      live_ids.insert(swa_blocks[j].id());
    }
  }
  std::unordered_set<int32_t> seen_ids;
  indices.reserve(release_end);
  uint32_t observed_max_ref = 0;
  for (size_t j = 0; j < release_end; ++j) {
    const Block& block = swa_blocks[j];
    if (!block.is_valid() || block.manager() == nullptr) {
      continue;
    }
    if (live_ids.contains(block.id()) || !seen_ids.insert(block.id()).second) {
      continue;
    }
    const uint32_t refs = block.ref_count();
    // At most 2 refs are expected after release_out_of_window(): this sequence
    // plus the in-flight Batch keepalive. Skip any block with extra references
    // so we never overwrite a shared block.
    if (refs > 2) {
      LOG_FIRST_N(WARNING, 32)
          << "[SwaRecycle] skip_shared_block request_id=" << seq->request_id()
          << " index=" << j << " block_id=" << block.id()
          << " ref_count=" << refs;
      continue;
    }
    observed_max_ref = std::max(observed_max_ref, refs);
    indices.push_back(j);
  }
  if (max_ref_count != nullptr) {
    *max_ref_count = observed_max_ref;
  }
  return indices;
}

void SlidingWindowBlockManager::release_out_of_window(Sequence* seq,
                                                      KVCacheState& kv_state) {
  if (seq == nullptr) {
    return;
  }
  // Under schedule overlap, keep the previous step's tail blocks intact until
  // its HBM writes are confirmed and hash-ready for prefix cache / offload.
  size_t window_cursor = seq->kv_state().kv_written_tokens_num();
  const size_t lookahead = options_.num_lookahead_tokens();
  if (lookahead > 0 && !options_.enable_swa_prefix_replay() &&
      (options_.enable_prefix_cache() || has_host_swa_offload())) {
    const size_t hashable = seq->hash_tokens().size();
    const size_t ready_tokens = hashable > lookahead ? hashable - lookahead : 0;
    window_cursor = std::min(window_cursor, ready_tokens);
  }
  const size_t release_blocks =
      num_out_of_window_blocks(kv_state, window_cursor);
  if (release_blocks == 0) {
    return;
  }
  std::vector<Block>& swa_blocks = *kv_state.mutable_blocks(block_type());
  // Replace slid-out blocks with invalid placeholders so positional indexing
  // stays stable. The assignment releases the sequence reference; a cache
  // alias stays evictable when it is the only owner.
  for (size_t j = 0; j < release_blocks; ++j) {
    if (swa_blocks[j].is_valid()) {
      swa_blocks[j] = Block();
    }
  }
}

size_t SlidingWindowBlockManager::num_out_of_window_blocks(
    const KVCacheState& kv_state,
    size_t cached_tokens) const {
  const size_t block_size = this->block_size();
  const size_t held = kv_state.num_blocks(block_type());
  if (block_size == 0 || held == 0) {
    return 0;
  }
  // cached_tokens is the number of committed KV tokens. The retained window
  // consists of the last `sliding_window_tokens` tokens, whose first token is
  // at `cached_tokens - sliding_window_tokens`. Release every block before
  // the block containing that token.
  const size_t sliding_window_tokens =
      std::max<size_t>(options_.sliding_window_size(), 1);
  if (cached_tokens <= sliding_window_tokens) {
    return 0;
  }
  const size_t window_start_token = cached_tokens - sliding_window_tokens;
  const size_t first_live_block = window_start_token / block_size;
  return std::min(first_live_block, held);
}

}  // namespace xllm
