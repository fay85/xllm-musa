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

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/platform/stream_event.h"
#include "core/util/registered_slab_pool.h"

namespace xllm {

// Worker-side protocol in embedding_transfer.h. Each receive reserves one shard
// per item for this rank and hands the shard back once its consumer stops
// reading. Shutdown drains writes and pending shard releases.
class EmbeddingReceivePool final {
 public:
  using RecordReleaseEvent =
      std::function<std::function<StreamEventQueryStatus()>()>;
  struct Options {
    RegisteredSlabPool::Options slab;
    uint32_t rank = 0;
    // Required. Registration runs under the receive mutex and must not
    // reenter the pool.
    std::function<bool(RegisteredSlabPool::Options&, std::string&)> open_memory;
    // Required. release_received_shards calls this on the caller's current
    // stream, which must fence every stream that read the shard. The returned
    // query may be empty only when no device read can still access the buffer.
    RecordReleaseEvent record_release_event;
  };
  struct Acquisition {
    // Attach id of the scheduled sequence (its internal request id).
    std::string attach_id;
    uint32_t mm_item_index = 0;
  };
  // One rank's rows of a received embedding. `slot` has `slot_rows` rows; the
  // rows past this rank's own count are padding that the gather drops.
  struct Shard {
    std::string request_uid;
    // Internal request id of the scheduled sequence this receive feeds. The
    // consumer keys its rebuilt embeddings by it, and Finish only carries the
    // request UID.
    std::string attach_id;
    uint32_t mm_item_index = 0;
    torch::Tensor slot;
    // Rows of the whole embedding; this rank's block holds `slot_rows` of them.
    int64_t rows = 0;
    int64_t slot_rows = 0;
    uint32_t shard_count = 1;
  };
  explicit EmbeddingReceivePool(Options options);
  ~EmbeddingReceivePool();
  // Returns false if the memory backend cannot open or after shutdown.
  // Prepare, finish, report and acquisition require a successful init.
  // Columns and dtype describe one embedding row of the local model; together
  // with the shard position they are fixed for the lifetime of the pool.
  // shard_count is the width of the group this rank receives on; the rank's
  // slot inside that group is derived from options.rank.
  bool init(int64_t columns, torch::ScalarType dtype, uint32_t shard_count);
  // `attach_id` is the scheduled sequence's internal request id; acquisition
  // uses it (plus item index) to find this receive exactly. This rank reserves
  // one row block of the group it receives on, sized since init.
  EmbeddingReceivePreparation prepare(const std::string& request_uid,
                                      const std::string& attach_id,
                                      int64_t late_prepare_fence_unix_ms,
                                      std::vector<EmbeddingReceiveItem> items);
  // Returns true once acquisition is closed and all target writes have ended.
  // When `attach_id` is non-null and the receive is active, writes its attach
  // id so the worker can drop rebuilt embeddings without keeping a second map.
  bool finish(const std::string& request_uid,
              int64_t late_prepare_fence_unix_ms,
              std::span<const uint32_t> not_written_mm_item_indices,
              std::string* attach_id = nullptr);
  // Returns one entry per acquisition, in the same order. An empty entry means
  // no prepared receive matches that (attach_id, mm_item_index), which is the
  // normal case for locally processed media. The scheduler keeps the receive
  // open until this call returns.
  std::vector<std::optional<Shard>> acquire_received_shards(
      std::span<const Acquisition> acquisitions);
  // Releases acquired shards once the caller's current stream stops reading
  // them; empty entries are ignored. Every present shard must come from this
  // pool and be released exactly once. Entries stay in place but their `slot`
  // is cleared, so a caller keeps nothing that reads returned memory.
  void release_received_shards(std::span<std::optional<Shard>> shards);
  // Returns the shards of items below `before_mm_item_index` that were never
  // acquired, once their writes end. Prefix-cached items are written but never
  // gathered, so the receiver abandons them without waiting for Finish.
  void release_unconsumed_shards(const std::string& attach_id,
                                 uint32_t before_mm_item_index);
  // Returns every unacquired shard of the receive once its write ends. A
  // sequence that finished prefill never reads another multimodal item.
  void release_all_unconsumed_shards(const std::string& attach_id);
  void shutdown(std::chrono::milliseconds timeout);
  // Returns one ack per delivered report, in input order. A report routed to
  // another rank is dropped without an ack; a report with no matching receive
  // item is still acknowledged with no write state.
  std::vector<EmbeddingTargetAck> report_batch(
      std::span<const EmbeddingTargetReport> reports);

 private:
  class State;
  const std::shared_ptr<State> state_;
};

// Rebuilds full [rows, columns] embeddings from one rank's acquired shards.
// For shard_count > 1, packs all shards back to back, runs `allgather` once
// to get [shard_count, packed_rows, columns], and copies each item's exact
// valid rows when multiple items are packed so rebuilt tensors stay contiguous
// and never pin padding or neighbour storage.
std::vector<torch::Tensor> rebuild_received_embedding_shards(
    std::span<const EmbeddingReceivePool::Shard> shards,
    const std::function<torch::Tensor(const torch::Tensor&)>& allgather);

// Holds rebuilt [rows, hidden] embeddings keyed by attach id and multimodal
// item index so receive slabs can return right after AllGather while chunked
// prefill continues across steps.
class ReceivedEmbeddingCache final {
 public:
  // Returns uncached acquisitions in first-seen order, deduplicating repeated
  // (attach_id, mm_item_index) keys within the same batch so every TP rank
  // acquires and packs the same items once in the same order.
  std::vector<EmbeddingReceivePool::Acquisition> collect_missing(
      std::span<const EmbeddingReceivePool::Acquisition> requested) const;

  void insert_batch(std::span<const EmbeddingReceivePool::Shard> shards,
                    std::vector<torch::Tensor> embeddings);

  std::optional<torch::Tensor> find(const std::string& attach_id,
                                    uint32_t mm_item_index) const;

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
