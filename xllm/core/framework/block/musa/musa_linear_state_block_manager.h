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

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "core/framework/block/linear_state_block_manager.h"

namespace xllm::musa {

class MusaLinearStateBlockManager final : public LinearStateBlockManager {
 public:
  explicit MusaLinearStateBlockManager(const Options& options);
  ~MusaLinearStateBlockManager() override;

  size_t block_size() const override {
    return static_cast<size_t>(
        std::max(options_.linear_checkpoint_stride(), 0));
  }

  uint32_t num_active_slots() const { return num_active_slots_; }
  uint32_t num_ckpt_slots() const { return num_ckpt_slots_; }
  uint32_t num_host_ckpt_slots() const { return num_host_ckpt_slots_; }

  std::optional<std::vector<Block>> allocate_for_sequence(
      Sequence* seq,
      size_t num_tokens) override;

  void free(Block* block) override;
  void publish_linear_checkpoint(
      Sequence* seq,
      KVCacheState& kv_state,
      std::vector<BlockTransferInfo>* swap_transfers) override;

  std::vector<Block> allocate_shared(
      const Slice<int32_t>& token_ids,
      const Slice<Block>& existed_shared_blocks = {},
      const MMData& mm_data = MMData(),
      const Slice<XXH3Key>& block_hashes = {}) override;
  void cache(const Slice<int32_t>& token_ids,
             std::vector<Block>& blocks,
             size_t existed_shared_blocks_num = 0,
             const MMData& mm_data = MMData(),
             const Slice<XXH3Key>& block_hashes = {}) override;
  using LinearStateBlockManager::cache;
  void reset_prefix_cache() override;
  void flush_pending_linear_checkpoints() override;

 private:
  std::optional<std::vector<Block>> allocate_prefill(Sequence* seq,
                                                     KVCacheState& kv_state);
  std::optional<std::vector<Block>> allocate_decode(Sequence* seq,
                                                    KVCacheState& kv_state);

  int32_t alloc_ckpt_slot_locked();
  int32_t alloc_host_ckpt_slot_locked();
  int32_t acquire_hbm_ckpt_slot_with_demote(
      std::vector<BlockTransferInfo>* swap_transfers);
  void record_hbm_ckpt_key(int32_t hbm_ckpt_id, const XXH3Key& key);
  Block find_any_checkpoint(const XXH3Key& key);
  bool has_any_checkpoint_or_pending(const XXH3Key& key);

  struct PendingSinglepassGdnEntry {
    PrefixCache* prefix_cache = nullptr;
    XXH3Key key;
    Block ckpt_block;
  };

  bool has_pending_singlepass_key(const PrefixCache* cache,
                                  const XXH3Key& key) const;
  void enqueue_pending_singlepass_entry(PrefixCache* cache,
                                        const XXH3Key& key,
                                        Block&& ckpt_block);

  uint32_t num_active_slots_ = 0;
  uint32_t num_ckpt_slots_ = 0;
  uint32_t num_host_ckpt_slots_ = 0;
  std::mutex ckpt_mutex_;
  std::vector<int32_t> ckpt_free_ids_;
  std::vector<int32_t> host_ckpt_free_ids_;
  std::vector<XXH3Key> hbm_ckpt_keys_;
  std::vector<uint8_t> hbm_ckpt_has_key_;
  std::unique_ptr<PrefixCache> host_ckpt_prefix_cache_;
  mutable std::mutex pending_singlepass_mutex_;
  std::vector<PendingSinglepassGdnEntry> pending_singlepass_entries_;
};

}  // namespace xllm::musa
