/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "framework/kv_cache/kv_cache.h"
#include "framework/kv_cache/kv_cache_estimation.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "platform/batch_memcpy.h"
#include "platform/layer_synchronizer.h"

namespace xllm {

struct BlockTransferInfo;
struct HostBackedKVRestore;
class ModelInputParams;
class PrefillLayerwiseForwardContext;
class PrefillLayerwiseKVCache;
class ProcessGroup;
class SharedHostKVRegion;
class ThreadPool;

class PrefillLayerwiseHostPool final {
 public:
  explicit PrefillLayerwiseHostPool(ProcessGroup* process_group);
  ~PrefillLayerwiseHostPool();

 private:
  friend class PrefillLayerwiseForwardContext;
  friend class PrefillLayerwiseKVCache;
  struct CohortSlot;
  struct BatchState;
  struct EnterResult {
    bool accepted = false;
    uint64_t accepted_seq = 0;
  };
  struct RestoreDependencies {
    uint64_t read = 0;
    uint64_t write = 0;
    uint64_t buffer = 0;
  };

  void initialize(const std::vector<KVCache>& device_caches,
                  int64_t host_memory_bytes,
                  int32_t kv_split_rank,
                  bool enable_host_restore,
                  int64_t blocks,
                  int64_t linear_slots,
                  const torch::Device& device,
                  std::vector<char> layer_is_linear,
                  std::vector<int64_t> shared_layer_ordinal);
  void initialize_batch_state();
  bool shared() const { return rank_count_ > 1; }
  bool is_writer(int64_t layer) const;
  EnterResult enter(uint64_t batch_id,
                    const std::vector<int64_t>& read_blocks,
                    const std::vector<int64_t>& write_blocks,
                    const std::vector<int64_t>& read_linear_slots,
                    const std::vector<int64_t>& write_linear_slots,
                    bool valid);
  bool wait_write_ready(uint64_t prev_accepted_seq,
                        int64_t layer,
                        const std::atomic<bool>* cancelled = nullptr);
  bool mark_read_complete(uint64_t accepted_seq,
                          int64_t layer,
                          bool wait_all_readers);
  void mark_write_complete(uint64_t accepted_seq, int64_t layer);
  void skip_accepted_batch(uint64_t accepted_seq);
  void register_restore(uint64_t batch_id,
                        const std::vector<BlockTransferInfo>& transfers);
  void register_local_linear_restore(
      uint64_t batch_id,
      const std::vector<BlockTransferInfo>& transfers);
  void publish_restore_layer(uint64_t batch_id, int64_t layer);
  void publish_local_linear_restore_layer(uint64_t batch_id, int64_t layer);
  void complete_restore(uint64_t batch_id);
  void complete_local_linear_restore(uint64_t batch_id);
  RestoreDependencies restore_dependencies(
      const std::vector<int64_t>& read_blocks,
      const std::vector<int64_t>& write_blocks,
      const std::vector<int64_t>* buffer_blocks) const;
  RestoreDependencies local_linear_restore_dependencies(
      const std::vector<int64_t>& read_slots,
      const std::vector<int64_t>& write_slots) const;
  bool restore_ready(uint64_t batch_id,
                     int64_t layer,
                     bool wait,
                     const std::atomic<bool>* cancelled = nullptr) const;
  bool local_linear_restore_ready(
      uint64_t batch_id,
      int64_t layer,
      bool wait,
      const std::atomic<bool>* cancelled = nullptr) const;
  void wait_for_restore_completion(uint64_t batch_id) const;
  void wait_for_local_linear_restore_completion(uint64_t batch_id) const;
  void notify_all();
  void fail();

  int32_t rank_count_ = 1;
  int32_t local_rank_ = 0;
  uint64_t next_cohort_seq_ = 0;
  ProcessGroup* const process_group_;
  std::vector<KVCache> caches_;
  int64_t bytes_ = 0;
  int64_t shared_bytes_ = 0;
  int64_t private_bytes_ = 0;
  int64_t layers_ = 0;
  int64_t blocks_ = 0;
  int64_t linear_slots_ = 0;
  std::vector<char> layer_is_linear_;
  std::vector<int64_t> shared_layer_ordinal_;
  std::shared_ptr<SharedHostKVRegion> mapping_;
  BatchState* batch_ = nullptr;
  std::unique_ptr<BatchState> local_batch_;
  int64_t* cohort_blocks_ = nullptr;
  uint64_t* read_done_seq_ = nullptr;
  uint64_t* write_done_seq_ = nullptr;
  uint64_t* read_skipped_seqs_ = nullptr;
  uint64_t* write_skipped_seqs_ = nullptr;
  std::vector<uint64_t> local_restore_blocks_;
  uint64_t* restore_blocks_ = nullptr;
  mutable std::mutex local_linear_mutex_;
  mutable std::condition_variable local_linear_cv_;
  uint64_t local_linear_registered_ = 0;
  uint64_t local_linear_completed_ = 0;
  uint64_t local_linear_layer_batch_ = 0;
  int64_t local_linear_restored_layers_ = 0;
  bool local_linear_failed_ = false;
  std::vector<uint64_t> local_linear_restore_slots_;
};

// Per-batch execution state and synchronization for Prefill layerwise KV
// offload. Persistent physical device slots, host pool, streams, and copy
// workers live on PrefillLayerwiseKVCache.
class PrefillLayerwiseForwardContext final
    : public LayerSynchronizer,
      public std::enable_shared_from_this<PrefillLayerwiseForwardContext> {
 public:
  ~PrefillLayerwiseForwardContext() override;
  PrefillLayerwiseForwardContext(const PrefillLayerwiseForwardContext&) =
      delete;
  PrefillLayerwiseForwardContext& operator=(
      const PrefillLayerwiseForwardContext&) = delete;

  // Resolved physical slot id for each logical layer in this batch:
  // full-attention layers map to [0, physical_full_buffers), linear-attention
  // layers map to [physical_full_buffers, physical_full_buffers +
  // physical_linear_buffers).
  const std::vector<int32_t>& layer_slots() const { return layer_slots_; }
  const std::vector<KVCache>& slot_caches() const;

  void notify_push_completion(std::optional<int64_t> layer, bool safe_to_reuse);
  bool synchronize_layer(int64_t layer_index) override;
  bool record_stream(int64_t layer_index, Stream* stream) override;
  // Non-blocking half of finish(): submits the last layer's D2H writeback on
  // the compute stream and clears the borrowed compute_stream_ pointer.
  bool submit_final_save();
  // Blocking half of finish(): drains all H2D/D2H copies and PUSH callbacks,
  // drops predecessor fences, and marks this context retired. Safe to run on
  // the reclaim thread while the next batch launches its forward pass.
  bool complete_and_retire();
  bool finish();
  void abort() override;
  void cancel_preparation();
  void mark_consumed() { consumed_.store(true, std::memory_order_release); }
  bool is_consumed() const { return consumed_.load(std::memory_order_acquire); }
  uint32_t size() const override;

 private:
  friend class PrefillLayerwiseKVCache;
  struct InitialHostLoadPlan;
  struct SlotFence {
    std::shared_ptr<PrefillLayerwiseForwardContext> ctx;
    int64_t layer = -1;
  };

  PrefillLayerwiseForwardContext(PrefillLayerwiseKVCache* owner,
                                 int32_t start_full_cursor,
                                 int32_t start_linear_cursor,
                                 std::vector<int32_t> layer_slots,
                                 std::vector<int64_t> prev_in_batch,
                                 bool async_mode);

  bool layer_restore_ready(int64_t layer_index, bool wait) const;
  bool plan_direct_load(const HostBackedKVRestore& direct,
                        InitialHostLoadPlan& plan) const;
  bool load_initial_layer(int64_t layer_index, const InitialHostLoadPlan& plan);
  bool load_layer(int64_t layer_index);
  bool save_layer(int64_t layer_index);
  bool save_layer_to_host(int64_t layer_index, const StreamEventPtr& computed);
  bool copy_layer(int64_t layer_index,
                  bool load,
                  const std::vector<int64_t>& blocks,
                  const std::vector<int64_t>& linear_slots,
                  const std::vector<int64_t>& kpool_slots,
                  const InitialHostLoadPlan* direct = nullptr);
  void prepare_kpool_tail_cold_tensors();
  void reset_kpool_tail_cold_slots(int64_t layer_index) const;
  bool push_layer_complete(int64_t layer_index);
  bool is_push_layer_complete_locked(int64_t layer_index) const;
  bool wait_push_completion(std::optional<int64_t> layer);
  bool wait_layer_save(int64_t layer_index,
                       const PrefillLayerwiseForwardContext* waiter = nullptr);
  bool wait_layer_released(
      int64_t layer_index,
      const PrefillLayerwiseForwardContext* waiter = nullptr);
  bool is_cancelled_or_aborted() const {
    return cancel_or_abort_.load(std::memory_order_acquire);
  }
  uint64_t accepted_seq() const;
  void set_accepted_seq(uint64_t seq);
  void fulfill_enter(bool value);
  void fulfill_load(int64_t layer_index, bool value);
  void fulfill_remaining_loads(int64_t from_layer, bool value);
  void release_restore_wait();
  bool drain();

  PrefillLayerwiseKVCache* const owner_;
  const int32_t start_full_cursor_;
  const int32_t start_linear_cursor_;
  const bool async_mode_;
  std::vector<int32_t> layer_slots_;
  std::vector<int64_t> prev_in_batch_;
  std::vector<int64_t> next_in_batch_;
  const Stream* compute_stream_ = nullptr;
  uint64_t batch_id_ = 0;
  bool local_valid_ = false;
  bool committed_state_ = false;
  std::shared_ptr<InitialHostLoadPlan> initial_plan_;
  std::vector<SlotFence> saved_slot_fences_;
  std::weak_ptr<PrefillLayerwiseForwardContext> saved_last_context_;
  std::vector<std::shared_ptr<PrefillLayerwiseForwardContext>>
      raw_prev_full_contexts_;
  std::vector<std::shared_ptr<PrefillLayerwiseForwardContext>>
      raw_prev_linear_contexts_;
  bool loader_started_ = false;
  bool enter_fulfilled_ = false;
  std::promise<bool> enter_promise_;
  std::shared_future<bool> enter_ready_;
  std::vector<std::promise<bool>> load_promises_;
  std::vector<char> load_fulfilled_;
  std::vector<std::shared_future<bool>> load_ready_;
  std::vector<std::shared_future<bool>> save_ready_;
  std::vector<char> save_done_;
  std::vector<char> save_ok_;
  std::vector<int64_t> pending_sync_load_layers_;
  std::vector<int64_t> read_blocks_;
  std::vector<int64_t> write_blocks_;
  std::vector<int64_t> read_linear_slots_;
  std::vector<int64_t> write_linear_slots_;
  std::vector<int64_t> kpool_read_slots_;
  std::vector<int64_t> cold_kpool_slots_;
  std::vector<std::pair<int64_t, uint64_t>> kpool_tail_resets_;
  torch::Tensor cold_kpool_tail_indices_;
  torch::Tensor cold_kpool_tail_values_;
  int64_t current_layer_ = -1;
  uint64_t restore_batch_id_ = 0;
  uint64_t read_restore_dependency_ = 0;
  uint64_t write_restore_dependency_ = 0;
  uint64_t read_linear_restore_dependency_ = 0;
  uint64_t write_linear_restore_dependency_ = 0;
  uint64_t accepted_seq_ = 0;
  bool host_read_write_overlap_ = false;
  bool active_ = false;
  std::atomic<bool> retired_{false};
  bool cancelled_ = false;
  bool aborted_ = false;
  std::atomic<bool> cancel_or_abort_{false};
  std::atomic<bool> consumed_{false};
  std::vector<char> push_completed_layers_;
  bool expect_push_ = false;
  bool push_finished_ = true;
  bool push_failed_ = false;
};

class PrefillLayerwiseKVCache final : public LayerSynchronizer {
 public:
  PrefillLayerwiseKVCache(const KVCacheShape& shape,
                          const KVCacheCreateOptions& options,
                          int32_t reuse_window,
                          int64_t host_memory_bytes,
                          std::vector<KVCache>& device_caches,
                          ProcessGroup* host_group = nullptr,
                          int32_t kv_split_size = 1,
                          int32_t kv_split_rank = 0,
                          bool enable_host_restore = false,
                          std::unique_ptr<BatchMemcpy> batch_memcpy = nullptr);
  ~PrefillLayerwiseKVCache() override;

  // Non-blocking early submission (enqueue metadata + slot fences + start
  // background HostPool::enter and early H2D on the ordered loader thread).
  // Always returns a non-null context; call activate() before model execution.
  std::shared_ptr<PrefillLayerwiseForwardContext> submit_async(
      const ModelInputParams& params,
      int64_t block_size,
      bool expect_push = false);
  std::shared_ptr<PrefillLayerwiseForwardContext> submit_async(
      std::vector<int64_t> read_blocks,
      std::vector<int64_t> write_blocks,
      bool expect_push = false,
      uint64_t batch_id = 0);

  // Attach compute stream, wait for HostPool::enter + L0 H2D readiness, and
  // participate in preparation_group vote. Cancels preparation cleanly on
  // false.
  bool activate(const std::shared_ptr<PrefillLayerwiseForwardContext>& context,
                const Stream* compute_stream,
                ProcessGroup* preparation_group = nullptr);

  // Validate all block ids before changing cache state. Blocks use the same
  // logical ids as the scheduler's Device pool. Reads cover every block that
  // holds prefix tokens, including a partially written boundary block; blocks
  // written only by this batch are not loaded. `write_blocks` lists the blocks
  // whose current-batch rows are saved back to Host.
  std::shared_ptr<PrefillLayerwiseForwardContext> submit(
      std::vector<int64_t> read_blocks,
      std::vector<int64_t> write_blocks,
      const Stream* compute_stream,
      bool expect_push = false);
  std::shared_ptr<PrefillLayerwiseForwardContext> submit(
      const ModelInputParams& params,
      int64_t block_size,
      const Stream* compute_stream,
      bool expect_push = false);
  // Every forward rank votes before model/PUSH execution. An empty DP shard
  // participates in the vote without starting a local KV batch (returning an
  // engaged optional holding nullptr). A peer rejection cancels scratch
  // preparation, restores cursor state, and returns std::nullopt.
  std::optional<std::shared_ptr<PrefillLayerwiseForwardContext>> submit(
      const ModelInputParams& params,
      int64_t block_size,
      const Stream* compute_stream,
      bool expect_push,
      ProcessGroup* preparation_group,
      bool empty_shard = false);

  // Compatibility wrappers delegating to `active_context_`.
  bool begin(std::vector<int64_t> read_blocks,
             std::vector<int64_t> write_blocks,
             const Stream* compute_stream,
             bool expect_push = false);
  bool begin(const ModelInputParams& params,
             int64_t block_size,
             const Stream* compute_stream,
             bool expect_push = false);
  bool begin(const ModelInputParams& params,
             int64_t block_size,
             const Stream* compute_stream,
             bool expect_push,
             ProcessGroup* preparation_group,
             bool empty_shard = false);
  void register_host_restore(uint64_t batch_id,
                             const std::vector<BlockTransferInfo>& transfers);
  void publish_host_restore_layer(uint64_t batch_id, int64_t layer);
  // Retire a rejected restore in the same FIFO as accepted restores.
  void complete_host_restore(uint64_t batch_id);
  void fail_host_restore();
  void notify_push_completion(std::optional<int64_t> layer, bool safe_to_reuse);
  bool finish();
  bool synchronize_layer(int64_t layer_index) override;
  bool record_stream(int64_t layer_index, Stream* stream) override;
  void abort() override;
  uint32_t size() const override;

  const std::vector<KVCache>& host_caches() const { return host_pool_.caches_; }
  const std::vector<KVCache>& slot_caches() const { return slots_; }
  KVCache layer_cache(const PrefillLayerwiseForwardContext& context,
                      int64_t layer_index) const;
  KVCache active_layer_cache(int64_t layer_index) const;
  bool owns_host_pool_restore() const { return host_pool_.local_rank_ == 0; }
  int64_t linear_slot_count() const { return linear_slot_count_; }
  int64_t device_bytes() const { return device_bytes_; }
  int64_t host_bytes() const { return host_pool_.bytes_; }

 private:
  friend class PrefillLayerwiseForwardContext;
  struct LinearBatchSlots {
    std::vector<int64_t> read_slots;
    std::vector<int64_t> write_slots;
    std::vector<int64_t> cold_slots;
  };

  std::shared_ptr<PrefillLayerwiseForwardContext> extract_and_enqueue(
      const ModelInputParams& params,
      int64_t block_size,
      bool expect_push,
      bool allow_sync_restore,
      bool stream_valid = true);
  std::shared_ptr<PrefillLayerwiseForwardContext> enqueue_async(
      std::vector<int64_t> read_blocks,
      std::vector<int64_t> write_blocks,
      LinearBatchSlots linear_slots,
      bool expect_push,
      const ModelInputParams* params,
      bool metadata_valid,
      uint64_t explicit_batch_id = 0);
  bool vote_preparation(uint64_t batch_id,
                        bool local_prepared,
                        ProcessGroup* preparation_group) const;
  void loader_loop(torch::Device device);
  void process_context_loads(
      const std::shared_ptr<PrefillLayerwiseForwardContext>& context);
  void resolve_restore_dependencies(
      PrefillLayerwiseForwardContext& context,
      PrefillLayerwiseForwardContext::InitialHostLoadPlan* plan) const;
  void stop_loader_thread();
  KVCache layer_cache_for_slot(int64_t layer_index, int32_t slot) const;
  void require_usable() const;

  std::vector<KVCache> slots_;
  std::vector<char> layer_has_index_;
  PrefillLayerwiseLayout layout_;
  PrefillLayerwiseHostPool host_pool_;
  const int32_t kv_split_size_;
  int64_t block_count_;
  int64_t linear_slot_count_ = 0;
  int64_t ssm_checkpoint_stride_ = 1;
  torch::Device device_{torch::kCPU};
  torch::Tensor kpool_tail_cold_template_;
  int64_t device_bytes_ = 0;
  std::unique_ptr<BatchMemcpy> batch_memcpy_;
  std::unique_ptr<Stream> load_stream_;
  std::unique_ptr<Stream> save_stream_;
  std::unique_ptr<ThreadPool> copy_workers_;

  std::mutex kpool_tail_mutex_;
  std::vector<uint64_t> kpool_tail_reset_batch_ids_;

  std::mutex state_mutex_;
  int32_t next_full_slot_cursor_ = 0;
  int32_t next_linear_slot_cursor_ = 0;
  std::vector<PrefillLayerwiseForwardContext::SlotFence> slot_fences_;
  std::weak_ptr<PrefillLayerwiseForwardContext> last_submitted_context_;
  std::vector<std::weak_ptr<PrefillLayerwiseForwardContext>>
      in_flight_full_writers_;
  std::vector<std::weak_ptr<PrefillLayerwiseForwardContext>>
      in_flight_linear_writers_;
  std::vector<std::weak_ptr<PrefillLayerwiseForwardContext>>
      in_flight_contexts_;

  std::mutex sync_mutex_;
  std::condition_variable sync_cv_;

  std::mutex loader_mutex_;
  std::condition_variable loader_cv_;
  std::deque<std::shared_ptr<PrefillLayerwiseForwardContext>> loader_queue_;
  bool loader_stop_ = false;
  std::thread loader_thread_;

  std::atomic<bool> failed_{false};
  mutable std::mutex active_context_mutex_;
  std::shared_ptr<PrefillLayerwiseForwardContext> active_context_;
};

}  // namespace xllm
