/* Copyright 2025 The xLLM Authors. All Rights Reserved.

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

#include "block_manager_pool.h"

#include <algorithm>
#include <iterator>
#include <limits>

#include "block_manager_impl.h"
#include "common/global_flags.h"
#include "composite_block_manager.h"
#include "concurrent_block_manager_impl.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/service_config.h"
#include "framework/xtensor/page_allocator.h"
#include "framework/xtensor/phy_page_pool.h"
#include "framework/xtensor/xtensor_block_manager_impl.h"

namespace xllm {

namespace {

constexpr size_t kMaxCompositePrefixCacheEntries = 64;

}  // namespace

BlockManagerPool::BlockManagerPool(const Options& options, int32_t dp_size)
    : options_(options) {
  CHECK(dp_size > 0) << "dp_size must be greater than 0";
  block_managers_.reserve(dp_size);
  single_block_managers_.reserve(dp_size);
  composite_prefix_caches_.resize(dp_size);

  BlockManager::Options block_options;
  block_options.num_blocks(options_.num_blocks())
      .block_size(options_.block_size())
      .enable_prefix_cache(options_.enable_prefix_cache())
      .enable_disagg_pd(options_.enable_disagg_pd())
      .enable_cache_upload(options_.host_num_blocks() > 0
                               ? false
                               : options_.enable_cache_upload())
      .sliding_window_size(options_.sliding_window_size())
      .swa_blocks_per_seq(options_.swa_blocks_per_seq())
      .max_tokens_per_batch(options_.max_tokens_per_batch())
      .manager_types(options_.manager_types())
      .compress_ratios(options_.compress_ratios())
      .max_seqs_per_batch(options_.max_seqs_per_batch())
      .hasher_type(options_.hasher_type());

  const uint32_t max_single_block_sequences =
      options_.max_concurrent_requests() > 0
          ? options_.max_concurrent_requests()
          : static_cast<uint32_t>(std::max(
                ::xllm::ServiceConfig::get_instance().max_concurrent_requests(),
                0));
  const uint32_t num_single_blocks = std::max<uint32_t>(
      options_.num_single_blocks(), max_single_block_sequences + 2);
  CHECK_GT(num_single_blocks, 0u) << "num_single_blocks must be positive";

  for (int32_t i = 0; i < dp_size; ++i) {
    if (options_.enable_xtensor()) {
      // Use XTensorBlockManagerImpl for xtensor mode.
      CHECK_GT(options_.num_layers(), 0)
          << "num_layers must be set when enable_xtensor is true";
      CHECK_GT(options_.slot_size(), 0)
          << "slot_size must be set when enable_xtensor is true";
      size_t page_size =
          ::xllm::KVCacheConfig::get_instance().phy_page_granularity_size();
      // In the current implementation, K and V must be the same size, so we
      // divide by 2.
      size_t block_mem_size =
          static_cast<size_t>(options_.block_size()) * options_.slot_size() / 2;
      block_managers_.emplace_back(
          std::make_unique<XTensorBlockManagerImpl>(block_options,
                                                    options_.num_layers(),
                                                    block_mem_size,
                                                    page_size,
                                                    /*dp_rank=*/i,
                                                    options_.model_id()));
    } else if (!options_.manager_types().empty()) {
      block_managers_.emplace_back(
          std::make_unique<CompositeBlockManager>(block_options));
    } else if (options_.enable_disagg_pd() || options_.enable_kvcache_store()) {
      block_managers_.emplace_back(
          std::make_unique<ConcurrentBlockManagerImpl>(block_options));
    } else {
      block_managers_.emplace_back(
          std::make_unique<BlockManagerImpl>(block_options));
    }
    // Scheduler-side per-sequence resources share one logical single-block
    // pool. Worker-side embedding and linear-state caches remain physically
    // separate and are addressed via transport fields.
    single_block_managers_.emplace_back(std::make_unique<SingleBlockManager>(
        /*num_blocks=*/num_single_blocks,
        /*resource_name=*/"single block",
        /*exhaustion_message=*/"No more single-block ids available"));
  }
  swap_block_transfer_infos_.clear();
  swap_block_transfer_infos_.resize(block_managers_.size());
}

BlockManagerPool::~BlockManagerPool() {
  // Composite prefix entries own shared Block handles backed by the
  // sub-managers in block_managers_.  The declaration order otherwise tears
  // down block_managers_ before composite_prefix_caches_, leaving both the
  // logical usage accounting and Block::manager() lifetime invalid.  Release
  // cache-owned KV and compressor-state blocks while both allocator families
  // are still alive.
  composite_prefix_caches_.clear();
}

int32_t BlockManagerPool::get_manager_with_max_free_blocks() const {
  if (block_managers_.empty()) {
    return 0;
  }

  size_t max_index = 0;
  size_t max_free = block_managers_[0]->num_free_blocks();

  for (size_t i = 1; i < block_managers_.size(); ++i) {
    const size_t current_free = block_managers_[i]->num_free_blocks();
    if (current_free > max_free) {
      max_free = current_free;
      max_index = i;
    }
  }
  return max_index;
}

int32_t BlockManagerPool::get_dp_rank(Sequence* sequence) const {
  int32_t dp_rank;
  if (sequence->dp_rank() >= 0) {
    dp_rank = sequence->dp_rank();
  } else {
    dp_rank = get_manager_with_max_free_blocks();
    sequence->set_dp_rank(dp_rank);
  }
  return dp_rank;
}

bool BlockManagerPool::allocate_single_block(Sequence* sequence,
                                             int32_t dp_rank) {
  CHECK(sequence != nullptr);
  CHECK_GE(dp_rank, 0);
  CHECK_LT(static_cast<size_t>(dp_rank), single_block_managers_.size());
  if (sequence->has_single_block_id()) {
    return true;
  }

  auto single_blocks = single_block_managers_[dp_rank]->allocate(1);
  if (single_blocks.empty()) {
    const auto* manager = single_block_managers_[dp_rank].get();
    LOG(ERROR) << "Failed to allocate single block! dp_rank=" << dp_rank
               << ", free=" << manager->num_free_blocks()
               << ", used=" << manager->num_used_blocks()
               << ", total=" << manager->num_total_blocks()
               << ", max_seqs_per_batch=" << options_.max_seqs_per_batch()
               << ", configured_single_blocks=" << options_.num_single_blocks();
    return false;
  }
  sequence->set_single_block(std::move(single_blocks[0]));
  return true;
}

void BlockManagerPool::deallocate_single_block(Sequence* sequence,
                                               int32_t dp_rank) {
  DCHECK(sequence != nullptr);
  CHECK_GE(dp_rank, 0);
  CHECK_LT(static_cast<size_t>(dp_rank), single_block_managers_.size());
  auto single_block = sequence->reset_single_block();
  if (!single_block.is_valid()) {
    return;
  }
  single_block_managers_[dp_rank]->deallocate({&single_block, 1});
}

void BlockManagerPool::deallocate(Request* request) {
  DCHECK(request != nullptr);
  for (auto& sequence : request->sequences()) {
    deallocate(sequence.get());
  }
}

void BlockManagerPool::deallocate(std::vector<Sequence*>& sequences) {
  for (auto* sequence : sequences) {
    deallocate(sequence);
  }
}

void BlockManagerPool::deallocate(Sequence* sequence) {
  DCHECK(sequence != nullptr);
  int32_t dp_rank = get_dp_rank(sequence);

  if (block_managers_[dp_rank]->is_composite()) {
    discard_pending_composite_prefix(sequence, dp_rank);
    block_managers_[dp_rank]->deallocate_sequence(sequence);
    deallocate_single_block(sequence, dp_rank);
    sequence->reset();
    return;
  }

  // add blocks to the prefix cache
  cache(sequence);
  block_managers_[dp_rank]->deallocate(sequence->kv_state().kv_blocks());
  deallocate_single_block(sequence, dp_rank);
  // release the blocks after prefix cache insertion
  sequence->reset();
}

bool BlockManagerPool::evict_oldest_composite_prefix(int32_t dp_rank) {
  CHECK_GE(dp_rank, 0);
  CHECK_LT(static_cast<size_t>(dp_rank), composite_prefix_caches_.size());
  CompositePrefixCache& cache = composite_prefix_caches_[dp_rank];
  if (cache.empty()) {
    return false;
  }
  auto oldest = cache.end();
  for (auto iter = cache.begin(); iter != cache.end(); ++iter) {
    if (!iter->second.ready) {
      continue;
    }
    if (oldest == cache.end() ||
        iter->second.last_access < oldest->second.last_access) {
      oldest = iter;
    }
  }
  if (oldest == cache.end()) {
    return false;
  }
  cache.erase(oldest);
  return true;
}

bool BlockManagerPool::try_restore_composite_prefix(Sequence* sequence,
                                                    int32_t dp_rank) {
  CHECK(sequence != nullptr);
  if (!options_.enable_prefix_cache()) {
    return false;
  }
  auto* manager =
      dynamic_cast<CompositeBlockManager*>(block_managers_[dp_rank].get());
  CHECK(manager != nullptr);

  const size_t block_size = static_cast<size_t>(options_.block_size());
  sequence->update_block_hashes(static_cast<uint32_t>(block_size),
                                options_.hasher_type());
  const size_t full_blocks =
      std::min(sequence->tokens().size() / block_size,
               sequence->block_hashes().size());
  CompositePrefixCache& cache = composite_prefix_caches_[dp_rank];
  for (size_t block_count = full_blocks; block_count > 0; --block_count) {
    const size_t prefix_tokens = block_count * block_size;
    if (prefix_tokens >= sequence->tokens().size()) {
      continue;
    }
    const XXH3Key& key = sequence->block_hashes()[block_count - 1];
    auto iter = cache.find(key);
    if (iter == cache.end() || !iter->second.ready ||
        iter->second.prefix_tokens != prefix_tokens ||
        !iter->second.compressor_state_block.is_valid()) {
      continue;
    }

    std::vector<BlockTransferInfo>& copy_infos =
        swap_block_transfer_infos_[dp_rank];
    const size_t original_copy_count = copy_infos.size();
    if (!manager->restore_prefix_blocks(
            sequence, prefix_tokens, iter->second.blocks, &copy_infos)) {
      copy_infos.erase(copy_infos.begin() + original_copy_count,
                       copy_infos.end());
      continue;
    }
    CHECK(sequence->has_single_block_id());
    copy_infos.emplace_back(iter->second.compressor_state_block.id(),
                            sequence->get_single_block_id(),
                            kDsv4CompressorStateGroup);
    iter->second.last_access = ++composite_prefix_access_counter_;
    COUNTER_ADD(prefix_cache_match_length_total, prefix_tokens);
    LOG(INFO) << "DeepSeek V4 composite prefix cache hit: dp_rank=" << dp_rank
              << ", prefix_tokens=" << prefix_tokens
              << ", state_src_block="
              << iter->second.compressor_state_block.id()
              << ", state_dst_block=" << sequence->get_single_block_id();
    return true;
  }
  return false;
}

void BlockManagerPool::prepare_composite_prefix(Sequence* sequence,
                                                int32_t dp_rank,
                                                size_t max_computed_tokens) {
  CHECK(sequence != nullptr);
  if (!options_.enable_prefix_cache() ||
      sequence->kv_state().kv_cache_tokens_num() != 0 ||
      sequence->kv_state().prefix_state_snapshot_block_id() >= 0) {
    return;
  }
  const double prefix_rate =
      KVCacheConfig::get_instance().dsv4_prefix_cache_rate();
  if (!(prefix_rate > 0.0 && prefix_rate < 1.0)) {
    return;
  }

  const size_t block_size = static_cast<size_t>(options_.block_size());
  const size_t prompt_tokens = sequence->num_prompt_tokens();
  // The state snapshot is derived inside the one-shot prefill compressor.
  // Do not publish a target for chunked prefill: later chunks start with a
  // non-zero KV offset and need a different state-snapshot protocol.
  if (max_computed_tokens < prompt_tokens) {
    return;
  }
  const size_t prefix_tokens =
      static_cast<size_t>(static_cast<double>(prompt_tokens) * prefix_rate) /
      block_size * block_size;
  if (prefix_tokens == 0 || prefix_tokens >= prompt_tokens) {
    return;
  }
  sequence->update_block_hashes(static_cast<uint32_t>(block_size),
                                options_.hasher_type());
  const size_t block_count = prefix_tokens / block_size;
  if (sequence->block_hashes().size() < block_count) {
    return;
  }
  const XXH3Key key = sequence->block_hashes()[block_count - 1];
  CompositePrefixCache& cache = composite_prefix_caches_[dp_rank];
  if (cache.find(key) != cache.end()) {
    return;
  }

  auto* manager =
      dynamic_cast<CompositeBlockManager*>(block_managers_[dp_rank].get());
  CHECK(manager != nullptr);
  std::vector<std::vector<Block>> snapshot;
  if (!manager->snapshot_prefix_blocks(sequence, prefix_tokens, &snapshot)) {
    return;
  }
  while ((cache.size() >= kMaxCompositePrefixCacheEntries ||
          single_block_managers_[dp_rank]->num_free_blocks() == 0) &&
         evict_oldest_composite_prefix(dp_rank)) {
  }
  std::vector<Block> state_blocks =
      single_block_managers_[dp_rank]->allocate(/*num_blocks=*/1);
  if (state_blocks.size() != 1) {
    LOG(WARNING) << "Skip DeepSeek V4 prefix snapshot: no compressor-state "
                    "block is available.";
    return;
  }

  CompositePrefixCacheEntry entry;
  entry.prefix_tokens = prefix_tokens;
  entry.blocks = std::move(snapshot);
  entry.compressor_state_block = std::move(state_blocks[0]);
  entry.last_access = ++composite_prefix_access_counter_;
  const int32_t state_block_id = entry.compressor_state_block.id();
  cache.emplace(key, std::move(entry));
  sequence->kv_state().set_prefix_state_snapshot(state_block_id,
                                                 prefix_tokens);
  LOG(INFO) << "Prepared DeepSeek V4 composite prefix snapshot: dp_rank="
            << dp_rank << ", configured_rate=" << prefix_rate
            << ", prompt_tokens=" << prompt_tokens
            << ", aligned_prefix_tokens=" << prefix_tokens
            << ", state_block=" << state_block_id;
}

void BlockManagerPool::cache_composite_prefix(Sequence* sequence,
                                              int32_t dp_rank) {
  CHECK(sequence != nullptr);
  const int32_t state_block_id =
      sequence->kv_state().prefix_state_snapshot_block_id();
  const size_t prefix_tokens =
      sequence->kv_state().prefix_state_snapshot_tokens();
  if (!options_.enable_prefix_cache() || state_block_id < 0 ||
      prefix_tokens == 0) {
    return;
  }
  const size_t block_size = static_cast<size_t>(options_.block_size());
  if (prefix_tokens % block_size != 0 ||
      sequence->kv_state().kv_cache_tokens_num() < prefix_tokens) {
    return;
  }
  sequence->update_block_hashes(static_cast<uint32_t>(block_size),
                                options_.hasher_type());
  const size_t block_count = prefix_tokens / block_size;
  if (sequence->block_hashes().size() < block_count) {
    return;
  }
  CompositePrefixCache& cache = composite_prefix_caches_[dp_rank];
  const XXH3Key key = sequence->block_hashes()[block_count - 1];
  auto iter = cache.find(key);
  if (iter != cache.end() &&
      iter->second.compressor_state_block.id() == state_block_id) {
    iter->second.ready = true;
    iter->second.last_access = ++composite_prefix_access_counter_;
    LOG(INFO) << "Activated DeepSeek V4 composite prefix snapshot: dp_rank="
              << dp_rank << ", prefix_tokens=" << prefix_tokens
              << ", state_block=" << state_block_id;
    sequence->kv_state().clear_prefix_state_snapshot();
    return;
  }
  LOG(WARNING) << "Discarding unmatched DeepSeek V4 prefix snapshot: dp_rank="
               << dp_rank << ", prefix_tokens=" << prefix_tokens
               << ", state_block=" << state_block_id;
  discard_pending_composite_prefix(sequence, dp_rank);
}

void BlockManagerPool::discard_pending_composite_prefix(Sequence* sequence,
                                                        int32_t dp_rank) {
  CHECK(sequence != nullptr);
  const int32_t state_block_id =
      sequence->kv_state().prefix_state_snapshot_block_id();
  if (state_block_id < 0) {
    return;
  }
  CompositePrefixCache& cache = composite_prefix_caches_[dp_rank];
  for (auto iter = cache.begin(); iter != cache.end(); ++iter) {
    if (!iter->second.ready &&
        iter->second.compressor_state_block.id() == state_block_id) {
      cache.erase(iter);
      break;
    }
  }
  sequence->kv_state().clear_prefix_state_snapshot();
}

size_t BlockManagerPool::composite_prefix_cache_blocks(int32_t dp_rank) const {
  CHECK_GE(dp_rank, 0);
  CHECK_LT(static_cast<size_t>(dp_rank), composite_prefix_caches_.size());
  size_t blocks = 0;
  const size_t block_size = static_cast<size_t>(options_.block_size());
  for (const auto& item : composite_prefix_caches_[dp_rank]) {
    if (!item.second.ready) {
      continue;
    }
    blocks += item.second.prefix_tokens / block_size;
  }
  return blocks;
}

std::vector<std::vector<BlockTransferInfo>>*
BlockManagerPool::get_swap_block_transfer_infos() {
  return &swap_block_transfer_infos_;
}

bool BlockManagerPool::allocate(Sequence* sequence) {
  DCHECK(sequence != nullptr);
  return allocate(sequence, sequence->num_tokens());
}

bool BlockManagerPool::allocate(std::vector<Sequence*>& sequences) {
  for (auto* sequence : sequences) {
    DCHECK(sequence != nullptr);
    if (!allocate(sequence, sequence->num_tokens())) {
      // should we gurantee the atomicity of the allocation? all or nothing?
      return false;
    }
  }
  return true;
}

bool BlockManagerPool::allocate(Sequence* sequence, size_t num_tokens) {
  AUTO_COUNTER(allocate_blocks_latency_seconds);
  DCHECK(sequence != nullptr);
  int32_t dp_rank = get_dp_rank(sequence);
  const bool is_composite = block_managers_[dp_rank]->is_composite();
  const bool started_empty =
      is_composite ? sequence->kv_state().composite_blocks().empty()
                   : sequence->kv_state().num_kv_blocks() == 0;
  const bool needs_single_block = !sequence->has_single_block_id();
  if (needs_single_block && !allocate_single_block(sequence, dp_rank)) {
    return false;
  }

  if (is_composite) {
    const size_t original_copy_count =
        swap_block_transfer_infos_[dp_rank].size();
    if (started_empty) {
      try_restore_composite_prefix(sequence, dp_rank);
    }
    if (!block_managers_[dp_rank]->allocate_for_sequence(sequence,
                                                         num_tokens)) {
      block_managers_[dp_rank]->deallocate_sequence(sequence);
      sequence->kv_state().reset();
      auto& copy_infos = swap_block_transfer_infos_[dp_rank];
      copy_infos.erase(copy_infos.begin() + original_copy_count,
                       copy_infos.end());
      if (needs_single_block) {
        deallocate_single_block(sequence, dp_rank);
      }
      return false;
    }
    return true;
  }

  // first try to allocate shared blocks
  if (started_empty) {
    BlockManagerPool::allocate_shared(sequence);
  }

  const size_t num_blocks = sequence->kv_state().num_kv_blocks();
  // round up to the nearest block number
  const size_t block_size = options_.block_size();
  const size_t num_blocks_needed = (num_tokens + block_size - 1) / block_size;
  if (num_blocks_needed <= num_blocks) {
    return process_beam_search(sequence, /*need_swap*/ true);
  }
  process_beam_search(sequence);

  const uint32_t num_additional_blocks = num_blocks_needed - num_blocks;

  const auto blocks = block_managers_[dp_rank]->allocate(num_additional_blocks);
  if (blocks.size() != num_additional_blocks) {
    if (started_empty) {
      block_managers_[dp_rank]->deallocate(sequence->kv_state().kv_blocks());
      if (needs_single_block) {
        deallocate_single_block(sequence, dp_rank);
      }
      sequence->reset();
    }
    // LOG(ERROR) << " Fail to allocate " << num_additional_blocks << "
    // blocks.";

    return false;
  }

  sequence->add_kv_blocks(blocks);

  return true;
}

bool BlockManagerPool::allocate(Sequence* sequence,
                                size_t num_tokens,
                                size_t needed_copy_in_blocks_num) {
  LOG(FATAL)
      << "allocate(Sequence* sequence, size_t num_tokens, size_t "
         "needed_copy_in_blocks_num) is not implemented in BlockManagerPool.";
  return false;
}

std::vector<Block> BlockManagerPool::allocate(size_t num_tokens,
                                              int32_t& dp_rank) {
  dp_rank = get_manager_with_max_free_blocks();
  const size_t block_size = options_.block_size();
  const size_t num_blocks_needed = (num_tokens + block_size - 1) / block_size;
  return block_managers_[dp_rank]->allocate(num_blocks_needed);
}

bool BlockManagerPool::try_allocate(Sequence* sequence) {
  int32_t dp_rank = get_dp_rank(sequence);
  const bool needs_single_block = !sequence->has_single_block_id();
  if (needs_single_block && !allocate_single_block(sequence, dp_rank)) {
    return false;
  }
  if (block_managers_[dp_rank]->is_composite()) {
    if (!block_managers_[dp_rank]->allocate_for_sequence(
            sequence, sequence->num_tokens())) {
      if (needs_single_block) {
        deallocate_single_block(sequence, dp_rank);
      }
      return false;
    }
    return true;
  }

  std::vector<Block> shared_blocks;
  size_t shared_num = 0;
  if (options_.enable_prefix_cache()) {
    sequence->update_block_hashes(static_cast<uint32_t>(options_.block_size()),
                                  options_.hasher_type());
    const auto& existed_shared_blocks = sequence->kv_state().kv_blocks().slice(
        0, sequence->kv_state().shared_kv_blocks_num());
    // If the sequence holds shared_blocks, the hash values of these blocks do
    // not need to be recalculated and can be reused directly.
    shared_blocks =
        block_managers_[dp_rank]->allocate_shared(sequence->tokens(),
                                                  existed_shared_blocks,
                                                  sequence->mm_data(),
                                                  sequence->block_hashes());

    if (!shared_blocks.empty()) {
      sequence->add_kv_blocks(shared_blocks);
      sequence->kv_state().incr_shared_kv_blocks_num(shared_blocks.size());
      shared_num = shared_blocks.size();
    }
  }

  const size_t block_size = options_.block_size();
  size_t num_tokens = sequence->tokens().size() - shared_num * block_size;

  const size_t num_blocks_needed = (num_tokens + block_size - 1) / block_size;
  if (num_blocks_needed > 0) {
    const auto blocks = block_managers_[dp_rank]->allocate(num_blocks_needed);
    if (blocks.size() != num_blocks_needed) {
      if (needs_single_block) {
        deallocate_single_block(sequence, dp_rank);
      }
      if (shared_num != 0) {
        block_managers_[dp_rank]->deallocate(shared_blocks);
        sequence->reset();
      }
      return false;
    }

    sequence->add_kv_blocks(std::move(blocks));
  }

  sequence->kv_state().incr_kv_cache_tokens_num(sequence->tokens().size());
  return true;
}

bool BlockManagerPool::process_beam_search(Sequence* sequence, bool need_swap) {
  if (!sequence->check_beam_search()) {
    return true;
  }

  auto src_blocks = sequence->kv_state().src_blocks();
  if (src_blocks.size() == 0) {
    return true;
  }

  // when sequence need to swap the last block and no new block appended,
  // allocate a new block for this sequence
  if (need_swap && sequence->kv_state().need_swap()) {
    int32_t dp_rank = get_dp_rank(sequence);
    auto new_blocks = block_managers_[dp_rank]->allocate(1);
    if (new_blocks.size() == 0) {
      return false;
    }
    swap_block_transfer_infos_[dp_rank].emplace_back(src_blocks.back().id(),
                                                     new_blocks[0].id());
    sequence->kv_state().process_beam_search(new_blocks[0]);
  } else {
    sequence->kv_state().process_beam_search(std::nullopt);
  }
  return true;
}

void BlockManagerPool::allocate_shared(Sequence* sequence) {
  // only allocate shared blocks for prefill sequences
  if (options_.enable_prefix_cache()) {
    int32_t dp_rank = get_dp_rank(sequence);
    sequence->update_block_hashes(static_cast<uint32_t>(options_.block_size()),
                                  options_.hasher_type());
    const auto& existed_shared_blocks = sequence->kv_state().kv_blocks().slice(
        0, sequence->kv_state().shared_kv_blocks_num());
    // If the sequence holds shared_blocks, the hash values of these blocks do
    // not need to be recalculated and can be reused directly.
    std::vector<Block> shared_blocks =
        block_managers_[dp_rank]->allocate_shared(sequence->tokens(),
                                                  existed_shared_blocks,
                                                  sequence->mm_data(),
                                                  sequence->block_hashes());
    sequence->add_shared_kv_blocks(std::move(shared_blocks));
  }
}

void BlockManagerPool::cache(Sequence* sequence) {
  int32_t dp_rank = get_dp_rank(sequence);
  if (block_managers_[dp_rank]->is_composite()) {
    cache_composite_prefix(sequence, dp_rank);
    return;
  }
  sequence->update_block_hashes(static_cast<uint32_t>(options_.block_size()),
                                options_.hasher_type());
  const auto token_ids = sequence->cached_tokens();
  auto* blocks = sequence->kv_state().mutable_kv_blocks();
  auto existed_shared_blocks_num = sequence->kv_state().shared_kv_blocks_num();
  block_managers_[dp_rank]->cache(token_ids,
                                  *blocks,
                                  existed_shared_blocks_num,
                                  sequence->mm_data(),
                                  sequence->block_hashes());
}

void BlockManagerPool::cache(Sequence* sequence, size_t num_tokens) {
  CHECK(sequence != nullptr);
  if (!options_.enable_prefix_cache()) {
    return;
  }
  int32_t dp_rank = get_dp_rank(sequence);
  if (block_managers_[dp_rank]->is_composite()) {
    prepare_composite_prefix(sequence, dp_rank, num_tokens);
    return;
  }

  // Only publish the full blocks that are guaranteed to be computed: clamp the
  // requested token budget to the blocks actually allocated and to the
  // sequence's own tokens. The last partial block is dropped by the prefix
  // cache insert (it aligns to block boundary).
  const size_t block_size = static_cast<size_t>(options_.block_size());
  const size_t available_tokens_num =
      std::min({num_tokens,
                sequence->kv_state().num_kv_blocks() * block_size,
                sequence->tokens().size()});
  const size_t existed_shared_blocks_num =
      sequence->kv_state().shared_kv_blocks_num();
  if (available_tokens_num <= existed_shared_blocks_num * block_size) {
    return;
  }

  // Block hashes are already computed during allocate(); this is an idempotent
  // no-op kept for safety so we do not depend on allocate() running first.
  sequence->update_block_hashes(static_cast<uint32_t>(options_.block_size()),
                                options_.hasher_type());
  const auto token_ids = sequence->tokens().slice(0, available_tokens_num);
  auto* blocks = sequence->kv_state().mutable_kv_blocks();
  CHECK_GE(blocks->size(), existed_shared_blocks_num);
  block_managers_[dp_rank]->cache(token_ids,
                                  *blocks,
                                  existed_shared_blocks_num,
                                  sequence->mm_data(),
                                  sequence->block_hashes());
}

void BlockManagerPool::get_merged_kvcache_event(KvCacheEvent* event) const {
  for (int32_t i = 0; i < block_managers_.size(); ++i) {
    block_managers_[i]->get_merged_kvcache_event(event);
  }
}

float BlockManagerPool::get_gpu_cache_usage_perc() const {
  float perc = 0.0;
  for (int32_t i = 0; i < block_managers_.size(); ++i) {
    perc += block_managers_[i]->kv_cache_utilization();
  }
  return perc / block_managers_.size();
}

uint32_t BlockManagerPool::num_blocks() const { return options_.num_blocks(); }

int32_t BlockManagerPool::block_size() const { return options_.block_size(); }

std::vector<size_t> BlockManagerPool::num_blocks_in_prefix_cache() const {
  std::vector<size_t> num_blocks_in_prefix_cache(block_managers_.size());
  if (!options_.enable_prefix_cache()) {
    return num_blocks_in_prefix_cache;
  }
  for (size_t dp_rank = 0; dp_rank < block_managers_.size(); ++dp_rank) {
    if (block_managers_[dp_rank]->is_composite()) {
      num_blocks_in_prefix_cache[dp_rank] =
          composite_prefix_cache_blocks(static_cast<int32_t>(dp_rank));
      continue;
    }
    num_blocks_in_prefix_cache[dp_rank] =
        block_managers_[dp_rank]->num_blocks_in_prefix_cache();
  }
  return num_blocks_in_prefix_cache;
}

std::vector<size_t> BlockManagerPool::num_free_blocks() const {
  std::vector<size_t> num_free_blocks(block_managers_.size());
  for (size_t dp_rank = 0; dp_rank < block_managers_.size(); ++dp_rank) {
    num_free_blocks[dp_rank] = block_managers_[dp_rank]->num_free_blocks();
  }
  return num_free_blocks;
}

std::vector<size_t> BlockManagerPool::num_used_blocks() const {
  std::vector<size_t> num_used_blocks(block_managers_.size());
  for (size_t dp_rank = 0; dp_rank < block_managers_.size(); ++dp_rank) {
    num_used_blocks[dp_rank] = block_managers_[dp_rank]->num_used_blocks();
  }
  return num_used_blocks;
}

double BlockManagerPool::kv_cache_utilization() const {
  int32_t dp_rank = get_manager_with_max_free_blocks();
  return block_managers_[dp_rank]->kv_cache_utilization();
}

// currently use only for profile, which not need prefix cache.
// If more often used in the future, can be integrated into deallocate function.
void BlockManagerPool::deallocate_without_cache(Sequence* sequence) {
  DCHECK(sequence != nullptr);
  int32_t dp_rank = get_dp_rank(sequence);
  DCHECK(!block_managers_[dp_rank].get()->is_composite())
      << "Composite manager does not support deallocate_without_cache yet.";

  block_managers_[dp_rank]->deallocate(sequence->kv_state().kv_blocks());
  deallocate_single_block(sequence, dp_rank);
  sequence->reset();
}

void BlockManagerPool::reserve_xtensor_padding_blocks() {
  if (!options_.enable_xtensor()) {
    return;
  }

  // Reserve padding block on each XTensorBlockManagerImpl.
  for (auto& manager : block_managers_) {
    auto* xtensor_manager =
        dynamic_cast<XTensorBlockManagerImpl*>(manager.get());
    if (xtensor_manager) {
      xtensor_manager->reserve_xtensor_padding_blocks();
    }
  }

  // Start prealloc thread once (PageAllocator is shared by all managers)
  PageAllocator::get_instance().start_prealloc_thread();
}

}  // namespace xllm
