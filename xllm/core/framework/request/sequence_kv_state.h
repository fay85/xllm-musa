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
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "core/common/types.h"
#include "core/util/slice.h"
#include "framework/block/block.h"

namespace xllm {

class KVCacheState {
 public:
  // Scheduling/handled token cursor:
  //   - HBM (kv_state_): token position already scheduled on HBM.
  //   - Host (host_kv_state_): token position already handled on Host (initial
  //     Host prefix-cache hit in media, then offloaded token position).
  size_t kv_cache_tokens_num() const;
  void set_kv_cache_tokens_num(size_t num);
  void incr_kv_cache_tokens_num(size_t num);
  // HBM-only: number of tokens already written (or dispatched via H2D load)
  // into HBM storage media (prefix-cache hits, H2D load dispatch, PD decode
  // receive, and completed forward steps).
  // Used as the sole HBM-side criterion for offload and H2D load gating.
  size_t kv_written_tokens_num() const;
  // Monotonically advance kv_written_tokens_num_ (CHECKs num >= current value;
  // only reset() lowers it back to 0).
  void set_kv_written_tokens_num(size_t num);
  // Previous confirmed value of kv_written_tokens_num_ before the latest
  // advance. Used by LINEAR prompt-tail offload when an overlapped trailing
  // prefill remainder retires before offload collection runs.
  size_t prev_written_tokens_num() const { return prev_written_tokens_num_; }

  const std::map<BlockType, std::vector<Block>>& blocks() const {
    return composite_blocks_;
  }

  // Blocks held under `type`; empty slice when the type is absent.
  Slice<Block> blocks(BlockType type) const;
  // Mutable block list for `type`, created on demand.
  std::vector<Block>* mutable_blocks(BlockType type);
  // Number of blocks held under `type`.
  size_t num_blocks(BlockType type) const;
  // True if the sequence holds any cache-bearing blocks. Flat attention models
  // hold KV; grouped-cache models hold SWA / KV. Excludes EMBEDDING,
  // which is a per-sequence resource, not token cache. Used to decide whether
  // an allocation that started from an empty sequence should be fully rolled
  // back on failure (vs. a grow on an already-populated seq).
  bool has_any_blocks() const;

  // True after this cache tier has completed its prefix-cache probe.  This is
  // deliberately independent from has_any_blocks(): a completed probe may
  // have matched zero blocks, and a Mooncake prefetch may have populated Host
  // blocks before HBM has been probed.
  bool prefix_cache_matched() const { return prefix_cache_matched_; }
  void set_prefix_cache_matched(bool matched = true) {
    prefix_cache_matched_ = matched;
  }
  // token <-> physical slot mapping for `type` (paged attention). CHECKs the
  // type is present.
  std::vector<int32_t> cache_slots(BlockType type,
                                   int32_t pos_start,
                                   int32_t pos_end);

  // Append owned blocks and leave new_blocks empty for reuse by the caller.
  void add_blocks(BlockType type, std::vector<Block>&& new_blocks);
  // Install or replace the full block vector for `type` and record its
  // prefix-cache publication cursor (ignored for LINEAR).
  void replace_composite_blocks(BlockType type,
                                std::vector<Block>&& blocks,
                                size_t cache_publish_cursor);
  // Drop all blocks held under `type` (releases their Block refs and removes
  // the map entry).
  void erase_blocks(BlockType type);

  // Move the blocks for `type` out without dropping their references.  The
  // caller becomes responsible for the returned aliases and may mount them
  // again after combining probes from another cache tier.
  std::vector<Block> take_blocks(BlockType type);

  // Number of tokens matched from prefix cache on this tier (HBM or Host).
  size_t prefix_cached_tokens() const { return prefix_cached_tokens_; }
  void set_prefix_cached_tokens(size_t tokens) {
    prefix_cached_tokens_ = tokens;
  }
  // Prefix-cached KV block count derived from prefix_cached_tokens_.
  size_t prefix_cached_blocks(BlockType type) const;

  // Prefix-cache cursor in units of this BlockType's blocks. It starts at the
  // actual logical reach returned by this state/type's probe (not the common
  // sequence restore length), then advances as newly forwarded blocks are
  // inserted. For sparse SWA this is a logical position and may span invalid
  // placeholders. Grows monotonically:
  //   - Admission mount: set to that type's retained probe-vector length.
  //   - Pre-grow hook: after processing positions through `end`, advance the
  //     cursor to `end`. Sparse SWA may intentionally insert only the trailing
  //     window of each cache unit while skipping earlier positions.
  //   - reset(): cleared alongside the rest of the sequence's cache state.
  size_t num_cached_blocks(BlockType type) const;
  // Per-type cursor table. Callers that need a stable snapshot must copy it.
  const std::map<BlockType, size_t>& num_cached_blocks() const;
  void set_num_cached_blocks(BlockType type, size_t n);

  void set_slice_window_size(uint32_t size);
  void update_slice_window_pos();

  size_t current_max_tokens_capacity() const;

  Slice<Block> src_blocks() const { return src_blocks_; };

  void set_src_blocks(const std::vector<Block>& src_blocks,
                      bool need_swap = false) {
    src_blocks_ = std::move(src_blocks);
    need_swap_ = need_swap;
  };

  bool need_swap() const { return need_swap_; }

  // Latest valid block id for `type` (e.g. BlockType::LINEAR live slot or
  // BlockType::EMBEDDING row), or -1 when absent.
  int32_t last_block_id(BlockType type) const;
  bool has_block(BlockType type) const { return last_block_id(type) >= 0; }

  void set_transfer_kv_info(TransferKVInfo&& info);
  std::optional<TransferKVInfo>& transfer_kv_info();

  uint32_t pushed_local_block_count() const {
    return pushed_local_block_count_;
  }
  void set_pushed_local_block_count(uint32_t n) {
    pushed_local_block_count_ = n;
  }

  size_t next_transfer_block_idx() const;
  void set_next_transfer_block_idx(size_t idx);
  void advance_transfer_block_idx(size_t idx);

  size_t next_group_transfer_block_idx(BlockType type) const;
  void advance_group_transfer_block_idx(BlockType type, size_t idx);

  void reset();

  void process_beam_search(std::optional<Block> new_block = std::nullopt);

 private:
  void remember_block_size(BlockType type, const std::vector<Block>& blocks);

  // HBM: scheduled token position; Host: handled token position (initial hit
  // in media, then offloaded token position).
  size_t kv_cache_tokens_num_ = 0;

  // HBM: number of tokens already written (or H2D-dispatched) into HBM media.
  size_t kv_written_tokens_num_ = 0;
  size_t prev_written_tokens_num_ = 0;

  // Number of tokens matched from prefix cache on this tier (HBM or Host).
  size_t prefix_cached_tokens_ = 0;

  bool prefix_cache_matched_ = false;

  // KV cache blocks keyed by cache role. The flat attention KV lives under
  // BlockType::KV; grouped-cache models use SWA / KV; the
  // per-sequence embedding-row slot lives under BlockType::EMBEDDING and the
  // GDN recurrent slot under BlockType::LINEAR. std::map keeps deterministic
  // iteration for reset / dealloc / debugging, but worker export order is
  // governed by the initialization binding, not by map order.
  std::map<BlockType, std::vector<Block>> composite_blocks_;

  // Block size is layout metadata, not Block ownership state. Host
  // offload moves physical Block handles into an asynchronous queue and leaves
  // invalid placeholders behind, so capacity calculations cannot read size()
  // from the first current handle.
  std::map<BlockType, size_t> block_sizes_;

  // source kv cache blocks for swap
  std::vector<Block> src_blocks_;

  // if need to swap last block
  bool need_swap_ = false;

  // transfer kv info for disaggregated PD mode.
  std::optional<TransferKVInfo> transfer_kv_info_;

  // next logical prompt block index that needs PD PUSH transfer.
  size_t next_transfer_block_idx_ = 0;

  // Cache groups can have different block sizes, so each group advances its
  // transfer cursor independently.
  std::map<BlockType, size_t> next_group_transfer_block_idxes_;

  // Pre-grow cache insert cursor per block type. See num_cached_blocks() above.
  std::map<BlockType, size_t> num_cached_blocks_;

  // Sliding-window cursor for legacy callers. CompositeBlockManager keeps DSA
  // SWA block vectors in absolute logical block order and leaves expired
  // logical positions invalid.
  uint32_t slice_window_pos_ = 0;
  uint32_t slice_window_size_ = 0;
  uint32_t slice_window_buffer_ = 0;

  // Number of local KV blocks already pushed to the decode instance.
  // Used for incremental push in chunked prefill + PD disagg mode.
  uint32_t pushed_local_block_count_ = 0;
};

}  // namespace xllm
