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

#include "block_manager_pool.h"

#include <algorithm>
#include <limits>

#include "block_manager_impl.h"
#include "common/global_flags.h"
#include "composite_block_manager.h"
#include "concurrent_block_manager_impl.h"
#include "core/framework/config/kv_cache_config.h"
#include "framework/model/model_input_params.h"
#include "framework/xtensor/page_allocator.h"
#include "framework/xtensor/phy_page_pool.h"
#include "framework/xtensor/xtensor_block_manager_impl.h"
#include "linear_state_block_manager.h"
#include "util/env_var.h"
#if defined(USE_MUSA)
#include "framework/block/musa/deepseek_v4_prefix_cache_policy.h"
#include "framework/block/musa/deepseek_v4_prefix_transfer.h"
#endif

namespace xllm {

BlockManagerPool::BlockManagerPool(const Options& options, int32_t dp_size)
    : options_(options) {
  CHECK(dp_size > 0) << "dp_size must be greater than 0";
  block_managers_.reserve(dp_size);

  BlockManager::Options block_options;
  const auto& host_capacities = options_.host_num_blocks_by_type();
  const auto host_linear_capacity = host_capacities.find(BlockType::LINEAR);
  const bool has_host_linear_destination =
      host_linear_capacity != host_capacities.end() &&
      host_linear_capacity->second > 0;
  block_options.num_blocks(options_.num_blocks())
      .block_size(options_.block_size())
      .enable_prefix_cache(options_.enable_prefix_cache())
      .enable_disagg_pd(options_.enable_disagg_pd())
      .enable_kvcache_store(options_.enable_kvcache_store())
      .enable_host_offload(options_.enable_host_offload())
      .sliding_window_size(options_.sliding_window_size())
      .swa_blocks_per_seq(options_.swa_blocks_per_seq())
      .swa_num_blocks(options_.swa_num_blocks())
      .c4_num_blocks(options_.c4_num_blocks())
      .c128_num_blocks(options_.c128_num_blocks())
      .max_tokens_per_batch(options_.max_tokens_per_batch())
      .manager_types(options_.manager_types())
      .compress_ratios(options_.compress_ratios())
      .max_seqs_per_batch(options_.max_seqs_per_batch())
      .hasher_type(options_.hasher_type())
      .enable_xtensor(options_.enable_xtensor())
      .num_layers(options_.num_layers())
      .slot_size(options_.slot_size())
      .model_id(options_.model_id())
      .model_type(options_.model_type())
      .enable_linear_state(options_.enable_linear_state())
      .linear_state_num_slots(options_.linear_state_num_slots())
      .linear_state_ckpt_slots(options_.linear_state_ckpt_slots())
      .preserve_decode_checkpoint(options_.enable_host_offload() &&
                                  has_host_linear_destination)
      .num_speculative_tokens(options_.num_speculative_tokens())
      .instance_is_decode(options_.instance_is_decode());

  for (int32_t i = 0; i < dp_size; ++i) {
    // The pool always holds a CompositeBlockManager. Its KV leaf is a flat
    // BlockManagerImpl, or an XTensorBlockManagerImpl when enable_xtensor (the
    // builder picks); the grouped leaves come from manager_types -- V4's
    // SWA / C4 / C128 or V4.1's SWA / C2 / C1; the LINEAR leaf is added by the
    // builder when enable_linear_state. The per-sequence
    // EMBEDDING resource leaf is appended here under the EMBEDDING key when
    // spec decode needs it. Every leaf is routed by its BlockType.
    auto leaves = build_composite_leaves(block_options, /*dp_rank=*/i);
    if (options_.num_speculative_tokens() > 0) {
      // EMBEDDING leaf needs the same concurrency wrapper as the other leaves
      // when sequence-level entry points run off the scheduler thread (disagg
      // PD / kvcache store prefill threadpools call try_allocate concurrently,
      // and the host-offload D2H callback frees blocks off-thread).
      std::unique_ptr<BlockManager> embedding_leaf =
          std::make_unique<EmbeddingBlockManager>(
              /*num_blocks=*/options_.num_embedding_blocks(),
              /*resource_name=*/"embedding block",
              /*exhaustion_message=*/"No more embedding-block ids available");
      if (options_.enable_disagg_pd() || options_.enable_kvcache_store() ||
          options_.enable_host_offload()) {
        embedding_leaf = std::make_unique<ConcurrentBlockManagerImpl>(
            std::move(embedding_leaf));
      }
      leaves.emplace(
          BlockType::EMBEDDING,
          CompositeBlockManager::LeafEntry{std::move(embedding_leaf),
                                           /*participates_in_admission=*/false,
                                           /*supports_prefix_cache=*/false});
    }
    block_managers_.emplace_back(std::make_unique<CompositeBlockManager>(
        std::move(leaves), block_options));
  }
  swap_block_transfer_infos_.clear();
  swap_block_transfer_infos_.resize(block_managers_.size());
#if defined(USE_MUSA)
  musa::initialize_deepseek_v4_prefix_cache(this, dp_size);
#endif
}

BlockManagerPool::~BlockManagerPool() {
#if defined(USE_MUSA)
  musa::destroy_deepseek_v4_prefix_cache(this);
#endif
}

int32_t BlockManagerPool::get_manager_with_max_available_blocks() const {
  if (block_managers_.empty()) {
    return 0;
  }

  // Prefix-cache entries consume physical free blocks but remain evictable.
  // Rank by effective headroom instead of the raw free-list size so a DP group
  // with an idle, full prefix cache is not mistaken for a busy group.
  size_t max_available = 0;
  std::vector<size_t> candidate_indices;
  candidate_indices.reserve(block_managers_.size());
  for (size_t i = 0; i < block_managers_.size(); ++i) {
    const size_t total_blocks = block_managers_[i]->num_total_blocks();
    const size_t used_blocks = block_managers_[i]->num_used_blocks();
    CHECK_LE(used_blocks, total_blocks);
    const size_t available_blocks = total_blocks - used_blocks;
    if (candidate_indices.empty() || available_blocks > max_available) {
      max_available = available_blocks;
      candidate_indices.clear();
      candidate_indices.emplace_back(i);
    } else if (available_blocks == max_available) {
      candidate_indices.emplace_back(i);
    }
  }

  CHECK(!candidate_indices.empty());
  if (candidate_indices.size() == 1) {
    return static_cast<int32_t>(candidate_indices.front());
  }
  // A fixed first-match tie break concentrates requests on DP 0 when every
  // group's physical pool is full. Rotate equal candidates to spread admission.
  const size_t candidate_offset =
      dp_selection_cursor_.fetch_add(1, std::memory_order_relaxed) %
      candidate_indices.size();
  return static_cast<int32_t>(candidate_indices[candidate_offset]);
}

int32_t BlockManagerPool::select_dp_rank() const {
  return get_manager_with_max_available_blocks();
}

int32_t BlockManagerPool::get_dp_rank(Sequence* sequence) const {
  if (sequence == nullptr) {
    return get_manager_with_max_available_blocks();
  }
  if (sequence->dp_rank() >= 0) {
    return sequence->dp_rank();
  }

  int32_t selected_rank = -1;
  if (options_.enable_prefix_cache() && block_managers_.size() > 1 &&
      sequence->num_tokens() > 0) {
    // Enable load-aware prefix affinity balancing by default on Decode DP
    // pools (can be disabled via XLLM_DECODE_DP_PREFIX_BALANCE=0).
    const bool balance_affinity =
        options_.instance_is_decode() &&
        util::get_bool_env("XLLM_DECODE_DP_PREFIX_BALANCE", true);
    static const size_t min_affinity_tokens =
        static_cast<size_t>(std::max<int64_t>(
            1, util::get_int_env("XLLM_DP_PREFIX_AFFINITY_MIN_TOKENS", 4096)));
    static const size_t max_affinity_load_skew =
        static_cast<size_t>(std::max<int64_t>(
            0, util::get_int_env("XLLM_DP_PREFIX_AFFINITY_MAX_SKEW", 1)));

    const size_t block_size =
        std::max<size_t>(1, static_cast<size_t>(options_.block_size()));
    const size_t needed_blocks = (sequence->num_tokens() - 1) / block_size + 1;

    struct RankCandidate {
      size_t rank = 0;
      size_t available_blocks = 0;
      size_t active_seqs = 0;
      bool has_seq_load = false;
      size_t hit_tokens = 0;
    };
    std::vector<RankCandidate> candidates;
    candidates.reserve(block_managers_.size());
    size_t min_active_seqs = std::numeric_limits<size_t>::max();
    bool any_seq_load = false;

    for (size_t i = 0; i < block_managers_.size(); ++i) {
      auto* composite =
          static_cast<CompositeBlockManager*>(block_managers_[i].get());
      bool has_resource_slots = true;
      size_t active_seqs = 0;
      bool has_seq_load = false;
      for (const auto& [type, entry] : composite->leaf_entries()) {
        if ((type == BlockType::LINEAR || type == BlockType::EMBEDDING) &&
            entry.leaf != nullptr) {
          if (entry.leaf->num_free_blocks() == 0) {
            has_resource_slots = false;
            break;
          }
          if (balance_affinity &&
              (type == BlockType::EMBEDDING || !has_seq_load)) {
            active_seqs = entry.leaf->num_used_blocks();
            has_seq_load = true;
          }
        }
      }
      const size_t total_blocks = composite->num_total_blocks();
      const size_t used_blocks = composite->num_used_blocks();
      const size_t available_blocks =
          total_blocks >= used_blocks ? total_blocks - used_blocks : 0;
      // Effective headroom already includes evictable prefix-cache blocks.
      // Host hits also need device backing when restored.
      if (!has_resource_slots || available_blocks < needed_blocks) {
        continue;
      }
      const size_t hit_tokens =
          probe_prefix_hit_tokens(sequence, static_cast<int32_t>(i));
      if (has_seq_load) {
        min_active_seqs = std::min(min_active_seqs, active_seqs);
        any_seq_load = true;
      }
      candidates.push_back(RankCandidate{
          i, available_blocks, active_seqs, has_seq_load, hit_tokens});
    }

    size_t best_hit_tokens = 0;
    size_t best_hit_active = std::numeric_limits<size_t>::max();
    size_t best_hit_available = 0;
    std::vector<size_t> best_hit_ranks;
    std::vector<size_t> feasible_cold_ranks;
    best_hit_ranks.reserve(candidates.size());
    feasible_cold_ranks.reserve(candidates.size());

    for (const auto& c : candidates) {
      if (c.hit_tokens < (balance_affinity ? min_affinity_tokens : 1)) {
        continue;
      }
      if (any_seq_load && c.has_seq_load &&
          c.active_seqs - min_active_seqs > max_affinity_load_skew) {
        continue;
      }
      const size_t eff_active = c.has_seq_load ? c.active_seqs : 0;
      if (best_hit_ranks.empty() || c.hit_tokens > best_hit_tokens ||
          (c.hit_tokens == best_hit_tokens && eff_active < best_hit_active) ||
          (c.hit_tokens == best_hit_tokens && eff_active == best_hit_active &&
           c.available_blocks > best_hit_available)) {
        best_hit_tokens = c.hit_tokens;
        best_hit_active = eff_active;
        best_hit_available = c.available_blocks;
        best_hit_ranks.clear();
        best_hit_ranks.emplace_back(c.rank);
      } else if (c.hit_tokens == best_hit_tokens &&
                 eff_active == best_hit_active &&
                 c.available_blocks == best_hit_available) {
        best_hit_ranks.emplace_back(c.rank);
      }
    }

    if (best_hit_ranks.empty() && !candidates.empty()) {
      if (any_seq_load) {
        size_t max_minload_avail = 0;
        for (const auto& c : candidates) {
          if (c.has_seq_load && c.active_seqs == min_active_seqs) {
            max_minload_avail = std::max(max_minload_avail, c.available_blocks);
          }
        }
        const size_t ample_blocks = needed_blocks * 2;
        for (const auto& c : candidates) {
          if (!c.has_seq_load || c.active_seqs != min_active_seqs) {
            continue;
          }
          if (max_minload_avail >= ample_blocks
                  ? c.available_blocks >= ample_blocks
                  : c.available_blocks == max_minload_avail) {
            feasible_cold_ranks.emplace_back(c.rank);
          }
        }
      } else {
        size_t best_cold_available = 0;
        for (const auto& c : candidates) {
          if (feasible_cold_ranks.empty() ||
              c.available_blocks > best_cold_available) {
            best_cold_available = c.available_blocks;
            feasible_cold_ranks.clear();
            feasible_cold_ranks.emplace_back(c.rank);
          } else if (c.available_blocks == best_cold_available) {
            feasible_cold_ranks.emplace_back(c.rank);
          }
        }
      }
    }

    const std::vector<size_t>& chosen =
        !best_hit_ranks.empty() ? best_hit_ranks : feasible_cold_ranks;
    if (!chosen.empty()) {
      if (chosen.size() == 1) {
        selected_rank = static_cast<int32_t>(chosen.front());
      } else {
        const size_t offset =
            dp_selection_cursor_.fetch_add(1, std::memory_order_relaxed) %
            chosen.size();
        selected_rank = static_cast<int32_t>(chosen[offset]);
      }
    }
  }

  if (selected_rank < 0) {
    selected_rank = get_manager_with_max_available_blocks();
  }
  sequence->set_dp_rank(selected_rank);
  return selected_rank;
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
#if defined(USE_MUSA)
  musa::activate_deepseek_v4_prefix_snapshot(this, sequence, dp_rank);
  musa::discard_deepseek_v4_prefix_sequence(this, sequence, dp_rank);
#endif
  // The composite fans deallocate (with final cache) out across all leaves,
  // including the EMBEDDING resource leaf, the LINEAR leaf, and the (flat or
  // xtensor) KV leaf.
  auto* composite =
      static_cast<CompositeBlockManager*>(block_managers_[dp_rank].get());
  composite->deallocate_for_sequence(sequence);
  sequence->reset();
}

std::vector<std::vector<BlockTransferInfo>>*
BlockManagerPool::get_swap_block_transfer_infos() {
#if defined(USE_MUSA)
  musa::flush_pending_gdn_singlepass_checkpoints();
#endif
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
      // should we guarantee the atomicity of the allocation? all or nothing?
      return false;
    }
  }
  return true;
}

bool BlockManagerPool::allocate(Sequence* sequence, size_t num_tokens) {
  AUTO_COUNTER(allocate_blocks_latency_seconds);
  DCHECK(sequence != nullptr);
  int32_t dp_rank = get_dp_rank(sequence);
  // "Started empty" = the sequence holds no cache-bearing blocks of ANY type
  // (KV / SWA / C4 / C128), not just KV. DSV4 sequences never hold KV, so a
  // KV-only check would treat every DSV4 grow as a fresh allocation and, on
  // failure, wrongly deallocate + reset the already-held SWA/C4/C128 blocks.
  const bool started_empty = !sequence->has_any_blocks();

  // The leaves (KV / SWA / C4 / C128 / EMBEDDING / LINEAR) each apply their own
  // strategy; the pool only orchestrates prefix-share-then-beam-then-grow,
  // which beam (KV copy-on-write) must sit between.
  auto* composite =
      static_cast<CompositeBlockManager*>(block_managers_[dp_rank].get());
#if defined(USE_MUSA)
  const size_t original_transfer_count =
      swap_block_transfer_infos_[dp_rank].size();
#endif
  if (started_empty) {
#if defined(USE_MUSA)
    if (!musa::try_restore_deepseek_v4_prefix(
            this,
            sequence,
            dp_rank,
            composite,
            static_cast<uint32_t>(options_.block_size()),
            options_.hasher_type(),
            &swap_block_transfer_infos_[dp_rank])) {
      composite->allocate_shared_for_sequence(sequence);
    }
#else
    composite->allocate_shared_for_sequence(sequence);
#endif
  }
  // Beam swap decision uses the KV block count after the shared attach.
  const size_t kv_blocks = sequence->kv_state().num_blocks(BlockType::KV);
  const size_t block_size = options_.block_size();
  const size_t kv_blocks_needed = (num_tokens + block_size - 1) / block_size;
  const bool kv_already_satisfied = kv_blocks_needed <= kv_blocks;
  if (!process_beam_search(sequence, /*need_swap*/ kv_already_satisfied)) {
    return false;
  }
  // Always run the composite growth pass: even when KV is already satisfied, a
  // sequence (e.g. a fork/clone of a beam parent) may still be missing its
  // per-sequence EMBEDDING / LINEAR block. The composite skips no-op leaves
  // internally.
  bool allocated = composite->allocate_sequence(sequence, num_tokens);
#if defined(USE_MUSA)
  while (!allocated &&
         musa::evict_one_deepseek_v4_prefix_snapshot(
             this, dp_rank, swap_block_transfer_infos_[dp_rank])) {
    allocated = composite->allocate_sequence(sequence, num_tokens);
  }
#endif
  if (!allocated) {
    if (started_empty) {
      composite->deallocate_for_sequence(sequence);
      sequence->reset();
#if defined(USE_MUSA)
      auto& transfers = swap_block_transfer_infos_[dp_rank];
      transfers.erase(transfers.begin() + original_transfer_count,
                      transfers.end());
      musa::discard_deepseek_v4_prefix_sequence(this, sequence, dp_rank);
#endif
    }
    return false;
  }
#if defined(USE_MUSA)
  composite->publish_linear_checkpoint(sequence,
                                       &swap_block_transfer_infos_[dp_rank]);
  musa::append_deepseek_v4_prefix_state_restore(
      this, sequence, &swap_block_transfer_infos_[dp_rank]);
  musa::prepare_deepseek_v4_prefix_snapshot(
      this,
      sequence,
      dp_rank,
      composite,
      static_cast<uint32_t>(options_.block_size()),
      options_.hasher_type(),
      num_tokens,
      &swap_block_transfer_infos_[dp_rank]);
#endif
  return true;
}

std::vector<Block> BlockManagerPool::allocate(size_t num_tokens,
                                              int32_t& dp_rank) {
  dp_rank = get_manager_with_max_available_blocks();
  const size_t block_size = options_.block_size();
  const size_t num_blocks_needed = (num_tokens + block_size - 1) / block_size;
  // block_managers_[dp_rank] is always a CompositeBlockManager, whose
  // type-ambiguous allocate(size_t) is NOT_IMPLEMENTED. Route to the KV leaf
  // explicitly (this raw-block path is the flat-KV-only helper used to seed /
  // evict the prefix cache; DSV4 has no KV leaf and must not call it).
  auto* composite =
      static_cast<CompositeBlockManager*>(block_managers_[dp_rank].get());
  return composite->allocate_blocks(BlockType::KV, num_blocks_needed);
}

size_t BlockManagerPool::reclaim_completed_prefill_swa(Sequence* sequence) {
  if (sequence == nullptr || options_.sliding_window_size() == 0 ||
      options_.enable_disagg_pd() || options_.enable_host_offload() ||
      options_.enable_kvcache_store() || sequence->check_beam_search()) {
    return 0;
  }
  const int32_t rank = sequence->dp_rank();
  if (rank < 0 || static_cast<size_t>(rank) >= block_managers_.size()) {
    return 0;
  }
  auto* composite =
      static_cast<CompositeBlockManager*>(block_managers_[rank].get());
  const auto& leaves = composite->leaf_entries();
  const bool has_compressed =
      (leaves.contains(BlockType::C4) && leaves.contains(BlockType::C128)) ||
      (leaves.contains(BlockType::C1) && leaves.contains(BlockType::C2));
  if (!leaves.contains(BlockType::SWA) || !has_compressed) {
    return 0;
  }
  const auto count_valid = [&]() -> size_t {
    const auto blocks = sequence->kv_state().blocks(BlockType::SWA);
    return static_cast<size_t>(
        std::count_if(blocks.begin(), blocks.end(), [](const Block& block) {
          return block.is_valid();
        }));
  };
  const size_t before = count_valid();
  // Same ordering as allocate_sequence(): publish completed prefix pages
  // before releasing slid-out live references. Preserve logical indices,
  // the tail state page, and all compressed-history leaves.
  composite->cache_full_blocks_for_sequence(sequence);
  composite->release_out_of_window_for_sequence(sequence);
  return before - count_valid();
}

size_t BlockManagerPool::swa_free_blocks() const {
  if (block_managers_.empty()) {
    return 0;
  }
  const auto* composite =
      static_cast<const CompositeBlockManager*>(block_managers_.front().get());
  const auto it = composite->leaf_entries().find(BlockType::SWA);
  return it == composite->leaf_entries().end() || !it->second.leaf
             ? 0
             : it->second.leaf->num_free_blocks();
}

void BlockManagerPool::reset_swa_prefix_cache() {
  for (auto& manager : block_managers_) {
    auto* composite = static_cast<CompositeBlockManager*>(manager.get());
    composite->reset_swa_prefix_cache();
  }
}

bool BlockManagerPool::try_allocate(Sequence* sequence) {
  int32_t dp_rank = get_dp_rank(sequence);

  // Composite path: prefix-share + grow via the leaves, then advance the token
  // counter (try_allocate admits the full prompt up front).
  auto* composite =
      static_cast<CompositeBlockManager*>(block_managers_[dp_rank].get());
#if defined(USE_MUSA)
  const size_t original_transfer_count =
      swap_block_transfer_infos_[dp_rank].size();
  if (!musa::try_restore_deepseek_v4_prefix(
          this,
          sequence,
          dp_rank,
          composite,
          static_cast<uint32_t>(options_.block_size()),
          options_.hasher_type(),
          &swap_block_transfer_infos_[dp_rank])) {
    composite->allocate_shared_for_sequence(sequence);
  }
#else
  composite->allocate_shared_for_sequence(sequence);
#endif
  bool allocated =
      composite->allocate_sequence(sequence, sequence->num_tokens());
#if defined(USE_MUSA)
  while (!allocated &&
         musa::evict_one_deepseek_v4_prefix_snapshot(
             this, dp_rank, swap_block_transfer_infos_[dp_rank])) {
    allocated = composite->allocate_sequence(sequence, sequence->num_tokens());
  }
#endif
  if (!allocated) {
    composite->deallocate_for_sequence(sequence);
    sequence->reset();
#if defined(USE_MUSA)
    auto& transfers = swap_block_transfer_infos_[dp_rank];
    transfers.erase(transfers.begin() + original_transfer_count,
                    transfers.end());
    musa::discard_deepseek_v4_prefix_sequence(this, sequence, dp_rank);
#endif
    return false;
  }
#if defined(USE_MUSA)
  composite->publish_linear_checkpoint(sequence,
                                       &swap_block_transfer_infos_[dp_rank]);
  musa::append_deepseek_v4_prefix_state_restore(
      this, sequence, &swap_block_transfer_infos_[dp_rank]);
  musa::prepare_deepseek_v4_prefix_snapshot(
      this,
      sequence,
      dp_rank,
      composite,
      static_cast<uint32_t>(options_.block_size()),
      options_.hasher_type(),
      sequence->num_tokens(),
      &swap_block_transfer_infos_[dp_rank]);
#endif
  // add_shared_blocks (called inside allocate_shared_for_sequence) may have
  // already advanced kv_cache_tokens_num_ to num_shared_tokens on a prefix hit.
  // Only increment the remaining delta so the total reaches tokens().size().
  const size_t already_counted = sequence->kv_state().kv_cache_tokens_num();
  const size_t total_tokens = sequence->tokens().size();
  if (total_tokens > already_counted) {
    sequence->kv_state().incr_kv_cache_tokens_num(total_tokens -
                                                  already_counted);
  }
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
    // Beam copy-on-write needs exactly one KV block; route through the
    // composite's typed allocation so it reaches the (possibly concurrency-
    // wrapped) KV leaf.
    auto* composite =
        static_cast<CompositeBlockManager*>(block_managers_[dp_rank].get());
    std::vector<Block> new_blocks =
        composite->allocate_blocks(BlockType::KV, 1);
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

size_t BlockManagerPool::probe_prefix_hit_tokens(Sequence* sequence,
                                                 int32_t dp_rank) const {
  if (!options_.enable_prefix_cache() || sequence == nullptr || dp_rank < 0 ||
      static_cast<size_t>(dp_rank) >= block_managers_.size()) {
    return 0;
  }
  auto* composite =
      static_cast<CompositeBlockManager*>(block_managers_[dp_rank].get());
  return composite->probe_hit_tokens_for_sequence(sequence);
}

void BlockManagerPool::allocate_shared(Sequence* sequence) {
  if (!options_.enable_prefix_cache()) {
    return;
  }
  int32_t dp_rank = get_dp_rank(sequence);
  auto* composite =
      static_cast<CompositeBlockManager*>(block_managers_[dp_rank].get());
#if defined(USE_MUSA)
  // The scheduler reads the restored token count to compute the absolute
  // prefill endpoint. Restoring only in allocate() moves that endpoint after
  // its capacity was chosen (e.g. 10032 becomes 5760 + 10032 on a long hit).
  // A sequence that already owns blocks must not rewind to a saved prefix.
  if (!sequence->has_any_blocks() &&
      musa::try_restore_deepseek_v4_prefix(
          this,
          sequence,
          dp_rank,
          composite,
          static_cast<uint32_t>(options_.block_size()),
          options_.hasher_type(),
          &swap_block_transfer_infos_[dp_rank])) {
    return;
  }
#endif
  if ((composite->leaf_combination() ==
           CompositeBlockManager::LeafCombination::SWA_COMPRESSED ||
       composite->leaf_combination() ==
           CompositeBlockManager::LeafCombination::SWA_TOKEN ||
       composite->leaf_combination() ==
           CompositeBlockManager::LeafCombination::FLAT_KV_LINEAR) &&
      sequence->kv_state().prefix_cache_matched()) {
    return;
  }
  composite->allocate_shared_for_sequence(sequence);
}

void BlockManagerPool::cache(Sequence* sequence) {
#if defined(USE_MUSA)
  const int32_t dp_rank = get_dp_rank(sequence);
  musa::activate_deepseek_v4_prefix_snapshot(this, sequence, dp_rank);
#endif
  if (!options_.enable_prefix_cache()) {
    return;
  }
#if !defined(USE_MUSA)
  int32_t dp_rank = get_dp_rank(sequence);
#endif
  static_cast<CompositeBlockManager*>(block_managers_[dp_rank].get())
      ->cache_for_sequence(sequence);
}

void BlockManagerPool::cache(Sequence* sequence, size_t num_tokens) {
  CHECK(sequence != nullptr);
#if defined(USE_MUSA)
  const int32_t dp_rank = get_dp_rank(sequence);
  musa::prepare_deepseek_v4_prefix_snapshot(
      this,
      sequence,
      dp_rank,
      static_cast<CompositeBlockManager*>(block_managers_[dp_rank].get()),
      static_cast<uint32_t>(options_.block_size()),
      options_.hasher_type(),
      num_tokens,
      &swap_block_transfer_infos_[dp_rank]);
#endif
  if (!options_.enable_prefix_cache()) {
    return;
  }
#if !defined(USE_MUSA)
  int32_t dp_rank = get_dp_rank(sequence);
#endif
  // Fan out the in-batch publish to the prefix leaf (KV); the composite no-ops
  // for shapes without a prefix-capable KV leaf (DSV4 / xtensor).
  static_cast<CompositeBlockManager*>(block_managers_[dp_rank].get())
      ->cache_for_sequence(sequence, num_tokens);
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

void BlockManagerPool::reset_prefix_cache() {
#if defined(USE_MUSA)
  musa::reset_deepseek_v4_prefix_cache(this);
#endif
  if (!options_.enable_prefix_cache()) {
    return;
  }
  for (auto& block_manager : block_managers_) {
    block_manager->reset_prefix_cache();
  }
}

std::vector<size_t> BlockManagerPool::num_blocks_in_prefix_cache() const {
  std::vector<size_t> num_blocks_in_prefix_cache(block_managers_.size());
  if (!options_.enable_prefix_cache()) {
    return num_blocks_in_prefix_cache;
  }
  for (size_t dp_rank = 0; dp_rank < block_managers_.size(); ++dp_rank) {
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
  if (block_managers_.empty()) {
    return 0.0;
  }
  double min_utilization = block_managers_.front()->kv_cache_utilization();
  for (size_t i = 1; i < block_managers_.size(); ++i) {
    min_utilization =
        std::min(min_utilization, block_managers_[i]->kv_cache_utilization());
  }
  return min_utilization;
}

// currently use only for profile, which not need prefix cache.
// If more often used in the future, can be integrated into deallocate function.
void BlockManagerPool::deallocate_without_cache(Sequence* sequence) {
  DCHECK(sequence != nullptr);
  int32_t dp_rank = get_dp_rank(sequence);
  // Release every leaf's blocks directly (no prefix-cache final flush).
  for (const BlockType type : {BlockType::KV,
                               BlockType::SWA,
                               BlockType::C4,
                               BlockType::C128,
                               BlockType::EMBEDDING,
                               BlockType::LINEAR}) {
    std::vector<Block> blocks = sequence->kv_state().take_blocks(type);
    if (!blocks.empty()) {
      block_managers_[dp_rank]->deallocate(std::move(blocks));
    }
  }
  sequence->reset();
}

void BlockManagerPool::reserve_xtensor_padding_blocks() {
  if (!options_.enable_xtensor()) {
    return;
  }
  // The xtensor KV leaf is a CompositeBlockManager leaf now; fan the padding
  // reservation out through the composite (no dynamic_cast). Non-xtensor leaves
  // inherit the empty base default and are no-ops.
  for (auto& manager : block_managers_) {
    manager->reserve_xtensor_padding_blocks();
  }
  // Start prealloc thread once (PageAllocator is shared by all managers).
  PageAllocator::get_instance().start_prealloc_thread();
}

}  // namespace xllm
