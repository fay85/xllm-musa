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

#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

#include "core/framework/block/block_manager_impl.h"
#include "core/util/hash_util.h"

namespace xllm {

class Sequence;

// Returns true when the latest confirmed Decode result completed a checkpoint.
bool last_decode_step_crosses_checkpoint(const Sequence& sequence,
                                         size_t checkpoint_stride);

// Returns the row of the completed checkpoint within that Decode result.
std::optional<size_t> last_decode_step_checkpoint_row(const Sequence& sequence,
                                                      size_t checkpoint_stride);

class LinearStateBlockManager final : public BlockManagerImpl {
 public:
  explicit LinearStateBlockManager(const Options& options);
  ~LinearStateBlockManager() override;

  size_t block_size() const override {
    return static_cast<size_t>(
        std::max(options_.linear_checkpoint_stride(), 0));
  }

  uint32_t num_active_slots() const { return num_active_slots_; }
  uint32_t num_ckpt_slots() const { return num_ckpt_slots_; }
  uint32_t num_host_ckpt_slots() const { return num_host_ckpt_slots_; }
  void set_checkpoint_backing_manager(LinearStateBlockManager* backing,
                                      BlockManager* backing_wrapper = nullptr) {
    ckpt_backing_manager_ = backing;
    ckpt_backing_wrapper_ =
        backing_wrapper != nullptr ? backing_wrapper : backing;
  }

  std::optional<std::vector<Block>> allocate_for_sequence(
      Sequence* seq,
      size_t num_tokens) override;
  bool allocate_for_prefetch(Sequence* seq, size_t num_tokens) override;
  void trim_prefetch_blocks(Sequence* seq, size_t max_hit_tokens) override;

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
  using BlockManagerImpl::cache;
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

  uint32_t num_active_slots_ = 0;
  uint32_t num_ckpt_slots_ = 0;
  uint32_t num_host_ckpt_slots_ = 0;
  std::mutex ckpt_mutex_;
  std::vector<int32_t> ckpt_free_ids_;
  std::vector<int32_t> host_ckpt_free_ids_;
  std::vector<XXH3Key> hbm_ckpt_keys_;
  std::vector<uint8_t> hbm_ckpt_has_key_;
  std::unique_ptr<PrefixCache> host_ckpt_prefix_cache_;
#if defined(USE_MUSA)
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

  mutable std::mutex pending_singlepass_mutex_;
  std::vector<PendingSinglepassGdnEntry> pending_singlepass_entries_;
#endif

  LinearStateBlockManager* ckpt_backing_manager_ = nullptr;
  BlockManager* ckpt_backing_wrapper_ = nullptr;
};

}  // namespace xllm
