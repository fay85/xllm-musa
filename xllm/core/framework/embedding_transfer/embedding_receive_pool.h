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

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/platform/stream_event.h"
#include "core/util/registered_slab_pool.h"

namespace xllm {

// Fixed-block row slice for one rank; rows past `count` are padding dropped
// after AllGather.
struct EmbeddingShardLayout {
  int64_t rows = 0;
  int64_t row_bytes = 0;
  int64_t slot_rows = 0;
  int64_t count = 0;
  int64_t source_offset = 0;
  int64_t length = 0;
};

EmbeddingShardLayout embedding_shard_layout(int64_t rows,
                                            int64_t row_bytes,
                                            uint32_t shard_index,
                                            uint32_t shard_count);

// Stateless worker receive pool keyed by `attach_id`, with stream-event release
// for consumed shards and local monotonic quarantine for unconfirmed writes.
class EmbeddingReceivePool final {
 public:
  using RecordReleaseEvent =
      std::function<std::function<StreamEventQueryStatus()>()>;
  struct Options {
    RegisteredSlabPool::Options slab;
    uint32_t rank = 0;
    std::function<bool(RegisteredSlabPool::Options&, std::string&)> open_memory;
    RecordReleaseEvent record_release_event;
  };
  struct Acquisition {
    std::string attach_id;
    uint32_t mm_item_index = 0;
  };
  struct Shard {
    std::string attach_id;
    uint32_t mm_item_index = 0;
    torch::Tensor slot;
    int64_t rows = 0;
    int64_t slot_rows = 0;
    uint32_t shard_count = 1;
  };

  explicit EmbeddingReceivePool(Options options);
  ~EmbeddingReceivePool();
  EmbeddingReceivePool(const EmbeddingReceivePool&) = delete;
  EmbeddingReceivePool& operator=(const EmbeddingReceivePool&) = delete;

  bool init(int64_t columns, torch::ScalarType dtype, uint32_t shard_count);
  EmbeddingReceivePreparation prepare(const std::string& attach_id,
                                      uint32_t quarantine_ttl_ms,
                                      std::vector<EmbeddingReceiveItem> items);
  // Releases remaining shards immediately when `immediate` is true, otherwise
  // quarantines them until `quarantine_ttl_ms`; fences unseen `attach_id`s.
  void free(const std::string& attach_id, bool immediate);
  std::vector<std::optional<Shard>> acquire_received_shards(
      std::span<const Acquisition> acquisitions);
  // Clears each present shard's `slot` and reclaims ranges after its stream
  // event completes.
  void release_received_shards(std::span<std::optional<Shard>> shards);
  void release_unconsumed_shards(const std::string& attach_id,
                                 uint32_t before_mm_item_index);
  void release_all_unconsumed_shards(const std::string& attach_id);
  // Batches per-step unconsumed shard releases under a single lock acquisition.
  void release_unconsumed_shards_batch(
      const std::unordered_map<std::string, uint32_t>& before_by_attach_id,
      std::span<const std::string> release_all_attach_ids);
  void shutdown(std::chrono::milliseconds timeout);

 private:
  using TimePoint = std::chrono::steady_clock::time_point;
  using AllocationPtr = std::shared_ptr<RegisteredSlabPool::Allocation>;

  struct ReceiveItem {
    AllocationPtr allocation;
    torch::Tensor slot;
    int64_t rows = 0;
    int64_t slot_rows = 0;
  };

  struct Request {
    TimePoint quarantine_until{};
    std::unordered_map<uint32_t, ReceiveItem> items;
  };

  struct PendingReleaseBatch {
    std::vector<AllocationPtr> allocations;
    std::function<StreamEventQueryStatus()> query;
  };

  struct QuarantinedBatch {
    std::string attach_id;
    TimePoint release_at{};
    std::vector<AllocationPtr> allocations;
  };

  void progress();
  void record_tombstone(const std::string& attach_id);
  void record_seen_attach(const std::string& attach_id);
  void enqueue_quarantine_or_drop(
      const std::string& attach_id,
      TimePoint quarantine_until,
      std::vector<AllocationPtr> allocations,
      std::vector<AllocationPtr>& immediate_allocations);
  void release_unconsumed_locked(
      const std::string& attach_id,
      std::optional<uint32_t> before_mm_item_index,
      std::vector<torch::Tensor>& dropped_tensors,
      std::vector<AllocationPtr>& immediate_allocations);
  void release_unconsumed_impl(const std::string& attach_id,
                               std::optional<uint32_t> before_mm_item_index);
  bool try_stop(std::vector<torch::Tensor>& dropped_tensors,
                bool allow_drop_quarantined);

  std::mutex mutex_;
  std::once_flag shutdown_once_;
  std::vector<PendingReleaseBatch> pending_releases_;
  std::vector<QuarantinedBatch> quarantined_;
  // Bounded FIFO of recent prepared `attach_id`s plus short-lived tombstones
  // for unseen `Free` arriving ahead of a delayed `Prepare`.
  std::unordered_set<std::string> seen_attaches_;
  std::deque<std::string> seen_attach_ring_;
  std::unordered_set<std::string> tombstones_;
  std::deque<std::pair<TimePoint, std::string>> tombstone_expiries_;
  size_t recording_releases_ = 0;
  std::shared_ptr<RegisteredSlabPool> pool_;
  std::unordered_map<std::string, Request> requests_;
  std::unordered_map<std::string, std::unordered_map<uint32_t, AllocationPtr>>
      in_flight_;
  // Mirrors `requests_.size()` for lock-free fast skip on decode steps.
  std::atomic<size_t> live_requests_{0};
  int64_t columns_ = 0;
  torch::ScalarType dtype_ = torch::ScalarType::Undefined;
  uint32_t shard_index_ = 0;
  uint32_t shard_count_ = 0;
  const Options options_;
  std::string endpoint_;
  bool stopping_ = false;
  bool accepting_ = true;
};

// Rebuilds contiguous [rows, columns] embeddings from one rank's shards via a
// single packed AllGather when `shard_count > 1`.
std::vector<torch::Tensor> rebuild_received_embedding_shards(
    std::span<const EmbeddingReceivePool::Shard> shards,
    const std::function<torch::Tensor(const torch::Tensor&)>& allgather);

// Caches rebuilt embeddings across chunked prefill steps after slabs return.
class ReceivedEmbeddingCache final {
 public:
  // Deduplicates uncached `(attach_id, mm_item_index)` keys in first-seen
  // order.
  std::vector<EmbeddingReceivePool::Acquisition> collect_missing(
      std::span<const EmbeddingReceivePool::Acquisition> requested) const;

  void insert_batch(std::span<const EmbeddingReceivePool::Shard> shards,
                    std::vector<torch::Tensor> embeddings);

  std::optional<torch::Tensor> find(const std::string& attach_id,
                                    uint32_t mm_item_index) const;
  // One entry per acquisition, in input order (duplicates kept).
  std::vector<std::optional<torch::Tensor>> find_batch(
      std::span<const EmbeddingReceivePool::Acquisition> acquisitions) const;

  // Drops completed items and any item below each attach id's earliest active
  // item index in one critical section.
  void retire(std::span<const std::pair<std::string, uint32_t>> completed,
              const std::unordered_map<std::string, uint32_t>& earliest_item);

  void erase_request(const std::string& attach_id);

 private:
  mutable std::mutex mutex_;
  std::unordered_map<std::string, std::unordered_map<uint32_t, torch::Tensor>>
      entries_;
};

}  // namespace xllm
