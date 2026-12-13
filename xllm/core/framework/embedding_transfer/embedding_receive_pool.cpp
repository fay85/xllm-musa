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

#include "core/framework/embedding_transfer/embedding_receive_pool.h"

#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <iterator>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/util/registered_slab_pool.h"

namespace xllm {
namespace {

constexpr std::chrono::milliseconds kConsumerQueryInterval{10};
constexpr size_t kMaxReceiveRecords = 4096;
constexpr std::chrono::milliseconds kLatePrepareTombstoneTtl{
    2 * kEmbeddingRpcTimeoutMs};

// Every rejected Prepare returns before allocating, so it holds no memory.
EmbeddingReceivePreparation reject_preparation(StatusCode code,
                                               std::string detail) {
  return {{code, std::move(detail)}, {}, /*may_hold_allocation=*/false};
}

}  // namespace

EmbeddingShardLayout embedding_shard_layout(int64_t rows,
                                            int64_t row_bytes,
                                            uint32_t shard_index,
                                            uint32_t shard_count) {
  EmbeddingShardLayout layout;
  layout.rows = rows;
  layout.row_bytes = row_bytes;
  layout.slot_rows = (rows + shard_count - 1) / shard_count;
  const int64_t begin = static_cast<int64_t>(shard_index) * layout.slot_rows;
  layout.count = std::clamp<int64_t>(rows - begin, 0, layout.slot_rows);
  // A rank past the last row receives nothing; its slice is the empty range at
  // the end of the source, not one that starts beyond it.
  layout.source_offset = std::min(begin, rows) * row_bytes;
  layout.length = layout.count * row_bytes;
  return layout;
}

EmbeddingReceivePool::EmbeddingReceivePool(Options options)
    : options_(std::move(options)) {}

EmbeddingReceivePool::~EmbeddingReceivePool() {
  shutdown(std::chrono::milliseconds::zero());
}

void EmbeddingReceivePool::progress() {
  const TimePoint now = std::chrono::steady_clock::now();
  for (auto batch = pending_releases_.begin();
       batch != pending_releases_.end();) {
    const StreamEventQueryStatus status = batch->query();
    CHECK(status != StreamEventQueryStatus::ERROR)
        << "Receive consumer event completion is unknown";
    if (status != StreamEventQueryStatus::COMPLETE) {
      ++batch;
      continue;
    }
    batch = pending_releases_.erase(batch);
  }
  std::erase_if(quarantined_, [now](const QuarantinedBatch& batch) {
    return batch.release_at <= now;
  });
  while (!tombstone_expiries_.empty() &&
         tombstone_expiries_.front().first <= now) {
    tombstones_.erase(tombstone_expiries_.front().second);
    tombstone_expiries_.pop_front();
  }
}

void EmbeddingReceivePool::record_tombstone(const std::string& attach_id) {
  if (tombstones_.contains(attach_id)) {
    return;
  }
  if (tombstones_.size() >= kMaxReceiveRecords) {
    tombstones_.erase(tombstone_expiries_.front().second);
    tombstone_expiries_.pop_front();
  }
  tombstones_.insert(attach_id);
  tombstone_expiries_.emplace_back(
      std::chrono::steady_clock::now() + kLatePrepareTombstoneTtl, attach_id);
}

void EmbeddingReceivePool::record_seen_attach(const std::string& attach_id) {
  if (!seen_attaches_.insert(attach_id).second) {
    return;
  }
  if (seen_attach_ring_.size() >= kMaxReceiveRecords) {
    seen_attaches_.erase(seen_attach_ring_.front());
    seen_attach_ring_.pop_front();
  }
  seen_attach_ring_.emplace_back(attach_id);
}

void EmbeddingReceivePool::enqueue_quarantine_or_drop(
    const std::string& attach_id,
    TimePoint quarantine_until,
    std::vector<AllocationPtr> allocations,
    std::vector<AllocationPtr>& immediate_allocations) {
  if (allocations.empty()) {
    return;
  }
  if (quarantine_until <= std::chrono::steady_clock::now()) {
    immediate_allocations.insert(immediate_allocations.end(),
                                 std::make_move_iterator(allocations.begin()),
                                 std::make_move_iterator(allocations.end()));
    return;
  }
  quarantined_.emplace_back(
      QuarantinedBatch{attach_id, quarantine_until, std::move(allocations)});
}

bool EmbeddingReceivePool::try_stop(std::vector<torch::Tensor>& dropped_tensors,
                                    bool allow_drop_quarantined) {
  std::lock_guard<std::mutex> lock(mutex_);
  progress();
  if (!in_flight_.empty() || recording_releases_ != 0 ||
      !pending_releases_.empty()) {
    return false;
  }
  if (!allow_drop_quarantined &&
      (!requests_.empty() || !quarantined_.empty())) {
    return false;
  }
  if (!requests_.empty() || !quarantined_.empty()) {
    LOG(WARNING) << "Stopping embedding receive pool with " << requests_.size()
                 << " unconsumed receives and " << quarantined_.size()
                 << " quarantined batches";
    for (auto& [unused_id, request] : requests_) {
      for (auto& [unused_index, item] : request.items) {
        dropped_tensors.emplace_back(std::move(item.slot));
      }
    }
    requests_.clear();
    quarantined_.clear();
    live_requests_.store(0, std::memory_order_release);
  }
  seen_attaches_.clear();
  seen_attach_ring_.clear();
  tombstones_.clear();
  tombstone_expiries_.clear();
  stopping_ = true;
  return true;
}

bool EmbeddingReceivePool::init(int64_t columns,
                                torch::ScalarType dtype,
                                uint32_t shard_count) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!accepting_) {
    return false;
  }
  if (pool_) {
    return true;
  }
  if (columns <= 0 || dtype == torch::ScalarType::Undefined) {
    LOG(ERROR) << "Embedding receive pool requires a known row layout";
    return false;
  }
  if (shard_count == 0) {
    LOG(ERROR) << "Embedding receive pool requires a valid shard count";
    return false;
  }
  const uint32_t shard_index = options_.rank % shard_count;
  columns_ = columns;
  dtype_ = dtype;
  shard_index_ = shard_index;
  shard_count_ = shard_count;
  CHECK_GT(options_.slab.capacity_bytes, 0)
      << "Embedding receive pool requires positive capacity";
  if (!options_.open_memory) {
    LOG(ERROR) << "Embedding receive pool requires a memory backend";
    return false;
  }
  if (!options_.record_release_event) {
    LOG(ERROR) << "Embedding receive pool requires a release event recorder";
    return false;
  }
  auto pool_options = options_.slab;
  std::string endpoint;
  if (!options_.open_memory(pool_options, endpoint)) {
    LOG(ERROR) << "Embedding receive memory backend failed";
    return false;
  }
  auto pool = std::make_shared<RegisteredSlabPool>(std::move(pool_options));
  endpoint_ = std::move(endpoint);
  pool_ = std::move(pool);
  return true;
}

EmbeddingReceivePreparation EmbeddingReceivePool::prepare(
    const std::string& attach_id,
    uint32_t quarantine_ttl_ms,
    std::vector<EmbeddingReceiveItem> items) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!accepting_) {
    return reject_preparation(StatusCode::UNAVAILABLE,
                              "receive pool is stopping");
  }
  progress();
  CHECK(pool_) << "Embedding receive pool is not initialized";
  if (attach_id.empty()) {
    return reject_preparation(StatusCode::INVALID_ARGUMENT,
                              "missing receive attach id");
  }
  if (quarantine_ttl_ms == 0) {
    return reject_preparation(StatusCode::INVALID_ARGUMENT,
                              "receive quarantine TTL must be positive");
  }
  if (items.empty()) {
    return reject_preparation(StatusCode::INVALID_ARGUMENT,
                              "embedding receive requires at least one item");
  }
  if (tombstones_.contains(attach_id)) {
    return reject_preparation(StatusCode::UNAVAILABLE,
                              "receive attach id already freed");
  }
  if (requests_.contains(attach_id) || in_flight_.contains(attach_id) ||
      seen_attaches_.contains(attach_id)) {
    return reject_preparation(StatusCode::UNAVAILABLE,
                              "receive attach id already prepared");
  }
  if (requests_.size() >= kMaxReceiveRecords) {
    return reject_preparation(StatusCode::RESOURCE_EXHAUSTED,
                              "receive records capacity exhausted");
  }
  std::vector<int64_t> lengths;
  lengths.reserve(items.size());
  std::vector<EmbeddingShardLayout> layouts;
  layouts.reserve(items.size());
  std::unordered_set<uint32_t> seen_indices;
  seen_indices.reserve(items.size());
  for (const auto& item : items) {
    if (!seen_indices.insert(item.mm_item_index).second) {
      return reject_preparation(StatusCode::INVALID_ARGUMENT,
                                "preparation requires a unique index per item");
    }
    const auto nbytes = embedding_nbytes({item.rows, columns_}, dtype_);
    if (!nbytes || item.rows <= 0) {
      return reject_preparation(StatusCode::INVALID_ARGUMENT,
                                "invalid embedding row count");
    }
    const auto layout = embedding_shard_layout(
        item.rows, *nbytes / item.rows, shard_index_, shard_count_);
    lengths.emplace_back(layout.slot_rows * layout.row_bytes);
    layouts.emplace_back(layout);
  }
  const torch::DeviceGuard guard(options_.slab.device);
  const auto allocations = pool_->allocate(lengths);
  if (!allocations) {
    return reject_preparation(
        StatusCode::RESOURCE_EXHAUSTED,
        "fixed receive pool has no complete exclusive range plan");
  }
  Request request;
  request.quarantine_until = std::chrono::steady_clock::now() +
                             std::chrono::milliseconds(quarantine_ttl_ms);
  request.items.reserve(items.size());
  std::vector<EmbeddingWriteTarget> targets;
  targets.reserve(items.size());
  for (size_t index = 0; index < items.size(); ++index) {
    const auto& descriptor = items[index];
    const auto& layout = layouts[index];
    const auto& allocation = (*allocations)[index];
    targets.emplace_back(
        EmbeddingWriteTarget{options_.rank,
                             allocation->address(),
                             static_cast<uint64_t>(layout.length),
                             endpoint_,
                             static_cast<uint64_t>(layout.source_offset)});
    ReceiveItem receive_item;
    receive_item.allocation = allocation;
    receive_item.slot = allocation->tensor(
        {layout.slot_rows, columns_},
        torch::TensorOptions().dtype(dtype_).device(options_.slab.device));
    receive_item.rows = layout.rows;
    receive_item.slot_rows = layout.slot_rows;
    request.items.emplace(descriptor.mm_item_index, std::move(receive_item));
  }
  const bool inserted = requests_.emplace(attach_id, std::move(request)).second;
  CHECK(inserted);
  record_seen_attach(attach_id);
  live_requests_.store(requests_.size(), std::memory_order_release);
  return {{}, std::move(targets)};
}

void EmbeddingReceivePool::free(const std::string& attach_id, bool immediate) {
  if (attach_id.empty()) {
    return;
  }
  std::vector<torch::Tensor> dropped_tensors;
  std::vector<AllocationPtr> immediate_allocations;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_) {
      return;
    }
    progress();
    bool had_quarantined = false;
    if (immediate) {
      std::erase_if(quarantined_, [&](QuarantinedBatch& batch) {
        if (batch.attach_id != attach_id) {
          return false;
        }
        had_quarantined = true;
        immediate_allocations.insert(
            immediate_allocations.end(),
            std::make_move_iterator(batch.allocations.begin()),
            std::make_move_iterator(batch.allocations.end()));
        return true;
      });
    }
    const auto found = requests_.find(attach_id);
    if (found == requests_.end()) {
      if (!seen_attaches_.contains(attach_id) && !had_quarantined &&
          !in_flight_.contains(attach_id)) {
        record_tombstone(attach_id);
      }
      return;
    }
    const TimePoint quarantine_until = found->second.quarantine_until;
    std::vector<AllocationPtr> remaining;
    dropped_tensors.reserve(found->second.items.size());
    remaining.reserve(found->second.items.size());
    for (auto& [unused_index, item] : found->second.items) {
      dropped_tensors.emplace_back(std::move(item.slot));
      remaining.emplace_back(std::move(item.allocation));
    }
    requests_.erase(found);
    live_requests_.store(requests_.size(), std::memory_order_release);
    if (immediate) {
      immediate_allocations.insert(immediate_allocations.end(),
                                   std::make_move_iterator(remaining.begin()),
                                   std::make_move_iterator(remaining.end()));
    } else {
      enqueue_quarantine_or_drop(attach_id,
                                 quarantine_until,
                                 std::move(remaining),
                                 immediate_allocations);
    }
  }
}

std::vector<std::optional<EmbeddingReceivePool::Shard>>
EmbeddingReceivePool::acquire_received_shards(
    std::span<const Acquisition> acquisitions) {
  std::vector<std::optional<Shard>> shards;
  shards.reserve(acquisitions.size());
  std::lock_guard<std::mutex> lock(mutex_);
  CHECK(!stopping_) << "Receive pool is stopped";
  for (const auto& acquisition : acquisitions) {
    const auto request = requests_.find(acquisition.attach_id);
    if (request == requests_.end()) {
      shards.emplace_back(std::nullopt);
      continue;
    }
    const auto found = request->second.items.find(acquisition.mm_item_index);
    CHECK(found != request->second.items.end())
        << "Embedding item is not available in receive pool: attach_id="
        << acquisition.attach_id
        << ", mm_item_index=" << acquisition.mm_item_index;
    ReceiveItem& item = found->second;
    const bool tracked =
        in_flight_[acquisition.attach_id]
            .emplace(acquisition.mm_item_index, std::move(item.allocation))
            .second;
    CHECK(tracked) << "Embedding shard acquired twice: attach_id="
                   << acquisition.attach_id
                   << ", mm_item_index=" << acquisition.mm_item_index;
    shards.emplace_back(Shard{.attach_id = acquisition.attach_id,
                              .mm_item_index = acquisition.mm_item_index,
                              .slot = std::move(item.slot),
                              .rows = item.rows,
                              .slot_rows = item.slot_rows,
                              .shard_count = shard_count_});
    request->second.items.erase(found);
    if (request->second.items.empty()) {
      requests_.erase(request);
      live_requests_.store(requests_.size(), std::memory_order_release);
    }
  }
  return shards;
}

void EmbeddingReceivePool::release_received_shards(
    std::span<std::optional<Shard>> shards) {
  if (shards.empty()) {
    return;
  }
  std::vector<AllocationPtr> returned;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    CHECK(!stopping_) << "Receive pool is stopped";
    returned.reserve(shards.size());
    for (auto& shard : shards) {
      if (!shard) {
        continue;
      }
      const auto found_req = in_flight_.find(shard->attach_id);
      CHECK(found_req != in_flight_.end())
          << "Unknown or already-released receive: attach_id="
          << shard->attach_id;
      const auto found_item = found_req->second.find(shard->mm_item_index);
      CHECK(found_item != found_req->second.end())
          << "Embedding shard released twice or never acquired: attach_id="
          << shard->attach_id << ", mm_item_index=" << shard->mm_item_index;
      returned.emplace_back(std::move(found_item->second));
      found_req->second.erase(found_item);
      if (found_req->second.empty()) {
        in_flight_.erase(found_req);
      }
      shard->slot = torch::Tensor();
    }
    if (!returned.empty()) {
      ++recording_releases_;
    }
  }
  if (returned.empty()) {
    return;
  }
  // Record on the caller's current stream outside mutex_.
  std::function<StreamEventQueryStatus()> query;
  if (options_.record_release_event) {
    query = options_.record_release_event();
  }
  if (query) {
    const StreamEventQueryStatus status = query();
    CHECK(status != StreamEventQueryStatus::ERROR)
        << "Receive consumer event completion is unknown";
    if (status == StreamEventQueryStatus::COMPLETE) {
      query = nullptr;
    }
  }
  std::lock_guard<std::mutex> lock(mutex_);
  CHECK_GT(recording_releases_, 0u);
  --recording_releases_;
  if (stopping_) {
    LOG(FATAL) << "Embedding receive shard outlived its receiver";
  }
  if (query) {
    pending_releases_.emplace_back(
        PendingReleaseBatch{std::move(returned), std::move(query)});
  }
}

void EmbeddingReceivePool::release_unconsumed_locked(
    const std::string& attach_id,
    std::optional<uint32_t> before_mm_item_index,
    std::vector<torch::Tensor>& dropped_tensors,
    std::vector<AllocationPtr>& immediate_allocations) {
  const auto found = requests_.find(attach_id);
  if (found == requests_.end()) {
    return;
  }
  Request& request = found->second;
  const TimePoint quarantine_until = request.quarantine_until;
  std::vector<AllocationPtr> unconsumed;
  unconsumed.reserve(request.items.size());
  for (auto it = request.items.begin(); it != request.items.end();) {
    if (before_mm_item_index.has_value() &&
        it->first >= *before_mm_item_index) {
      ++it;
      continue;
    }
    dropped_tensors.emplace_back(std::move(it->second.slot));
    unconsumed.emplace_back(std::move(it->second.allocation));
    it = request.items.erase(it);
  }
  if (request.items.empty()) {
    requests_.erase(found);
    live_requests_.store(requests_.size(), std::memory_order_release);
  }
  enqueue_quarantine_or_drop(attach_id,
                             quarantine_until,
                             std::move(unconsumed),
                             immediate_allocations);
}

void EmbeddingReceivePool::release_unconsumed_impl(
    const std::string& attach_id,
    std::optional<uint32_t> before_mm_item_index) {
  // Fast-skip lock acquisition on decode steps when no receive is open.
  if (live_requests_.load(std::memory_order_acquire) == 0) {
    return;
  }
  std::vector<torch::Tensor> dropped_tensors;
  std::vector<AllocationPtr> immediate_allocations;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_) {
      return;
    }
    release_unconsumed_locked(attach_id,
                              before_mm_item_index,
                              dropped_tensors,
                              immediate_allocations);
  }
}

void EmbeddingReceivePool::release_unconsumed_shards(
    const std::string& attach_id,
    uint32_t before_mm_item_index) {
  release_unconsumed_impl(attach_id, before_mm_item_index);
}

void EmbeddingReceivePool::release_all_unconsumed_shards(
    const std::string& attach_id) {
  release_unconsumed_impl(attach_id, std::nullopt);
}

void EmbeddingReceivePool::release_unconsumed_shards_batch(
    const std::unordered_map<std::string, uint32_t>& before_by_attach_id,
    std::span<const std::string> release_all_attach_ids) {
  if ((before_by_attach_id.empty() && release_all_attach_ids.empty()) ||
      live_requests_.load(std::memory_order_acquire) == 0) {
    return;
  }
  std::vector<torch::Tensor> dropped_tensors;
  std::vector<AllocationPtr> immediate_allocations;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_) {
      return;
    }
    for (const auto& [attach_id, before] : before_by_attach_id) {
      release_unconsumed_locked(
          attach_id, before, dropped_tensors, immediate_allocations);
    }
    for (const std::string& attach_id : release_all_attach_ids) {
      release_unconsumed_locked(
          attach_id, std::nullopt, dropped_tensors, immediate_allocations);
    }
  }
}

void EmbeddingReceivePool::shutdown(std::chrono::milliseconds timeout) {
  std::call_once(shutdown_once_, [&] {
    const TimePoint deadline = std::chrono::steady_clock::now() + timeout;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      accepting_ = false;
    }
    std::vector<torch::Tensor> dropped_tensors;
    while (!try_stop(dropped_tensors, /*allow_drop_quarantined=*/false)) {
      dropped_tensors.clear();
      if (std::chrono::steady_clock::now() >= deadline) {
        // Backing storage stays pinned in MooncakeTransferEngineCore until
        // TransferEngine teardown.
        CHECK(try_stop(dropped_tensors, /*allow_drop_quarantined=*/true))
            << "Embedding receive shutdown timed out with active consumer read";
        break;
      }
      std::this_thread::sleep_for(kConsumerQueryInterval);
    }
    dropped_tensors.clear();
    pool_.reset();
  });
}

std::vector<torch::Tensor> rebuild_received_embedding_shards(
    std::span<const EmbeddingReceivePool::Shard> shards,
    const std::function<torch::Tensor(const torch::Tensor&)>& allgather) {
  std::vector<torch::Tensor> rebuilt;
  if (shards.empty()) {
    return rebuilt;
  }
  rebuilt.reserve(shards.size());
  const uint32_t shard_count = shards.front().shard_count;
  CHECK_GE(shard_count, 1u);
  if (shard_count == 1u) {
    for (const auto& shard : shards) {
      CHECK_GE(shard.rows, 1);
      CHECK_EQ(shard.shard_count, shard_count)
          << "one batch must gather with a single shard layout";
      rebuilt.emplace_back(
          shard.slot.narrow(/*dim=*/0, /*start=*/0, /*length=*/shard.rows)
              .clone());
    }
    return rebuilt;
  }

  // Pack all shards back to back so one collective rebuilds the whole batch.
  std::vector<torch::Tensor> slots;
  std::vector<int64_t> row_offsets;
  slots.reserve(shards.size());
  row_offsets.reserve(shards.size());
  int64_t packed_rows = 0;
  for (const auto& shard : shards) {
    CHECK_GE(shard.rows, 1);
    CHECK_EQ(shard.shard_count, shard_count)
        << "one batch must gather with a single shard layout";
    CHECK_EQ(shard.slot.size(0), shard.slot_rows);
    slots.emplace_back(shard.slot);
    row_offsets.emplace_back(packed_rows);
    packed_rows += shard.slot_rows;
  }

  torch::Tensor contribution =
      slots.size() == 1 ? slots.front() : torch::cat(slots, /*dim=*/0);
  const int64_t columns = contribution.size(1);
  CHECK(allgather) << "Embedding shard rebuild requires an allgather callback";
  const torch::Tensor gathered = allgather(contribution);
  // Free the packed input before allocating unpacked outputs.
  contribution.reset();
  slots.clear();
  CHECK_EQ(gathered.dim(), 3);
  CHECK_EQ(gathered.size(0), static_cast<int64_t>(shard_count));
  CHECK_EQ(gathered.size(1), packed_rows);
  CHECK_EQ(gathered.size(2), columns);

  if (shards.size() == 1) {
    rebuilt.emplace_back(
        gathered.contiguous()
            .reshape({-1, columns})
            .narrow(/*dim=*/0, /*start=*/0, /*length=*/shards.front().rows));
    return rebuilt;
  }

  // Copy each item's valid rows so `slot_rows == 1` views never pin the packed
  // gather buffer.
  for (size_t index = 0; index < shards.size(); ++index) {
    const auto& shard = shards[index];
    torch::Tensor out = torch::empty({shard.rows, columns}, gathered.options());
    const int64_t full_ranks = shard.rows / shard.slot_rows;
    const int64_t full_rows = full_ranks * shard.slot_rows;
    if (full_ranks > 0) {
      out.narrow(/*dim=*/0, /*start=*/0, /*length=*/full_rows)
          .view({full_ranks, shard.slot_rows, columns})
          .copy_(gathered.narrow(/*dim=*/0, /*start=*/0, /*length=*/full_ranks)
                     .narrow(/*dim=*/1,
                             /*start=*/row_offsets[index],
                             /*length=*/shard.slot_rows));
    }
    const int64_t tail_rows = shard.rows - full_rows;
    if (tail_rows > 0) {
      out.narrow(/*dim=*/0, /*start=*/full_rows, /*length=*/tail_rows)
          .copy_(gathered.select(/*dim=*/0, /*index=*/full_ranks)
                     .narrow(/*dim=*/0,
                             /*start=*/row_offsets[index],
                             /*length=*/tail_rows));
    }
    rebuilt.emplace_back(std::move(out));
  }
  return rebuilt;
}

std::vector<EmbeddingReceivePool::Acquisition>
ReceivedEmbeddingCache::collect_missing(
    std::span<const EmbeddingReceivePool::Acquisition> requested) const {
  std::vector<EmbeddingReceivePool::Acquisition> missing;
  if (requested.empty()) {
    return missing;
  }
  missing.reserve(requested.size());
  std::unordered_map<std::string_view, std::unordered_set<uint32_t>> seen;
  seen.reserve(requested.size());
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& acquisition : requested) {
    const auto cached = entries_.find(acquisition.attach_id);
    if (cached != entries_.end() &&
        cached->second.contains(acquisition.mm_item_index)) {
      continue;
    }
    if (!seen[acquisition.attach_id].insert(acquisition.mm_item_index).second) {
      continue;
    }
    missing.emplace_back(acquisition);
  }
  return missing;
}

void ReceivedEmbeddingCache::insert_batch(
    std::span<const EmbeddingReceivePool::Shard> shards,
    std::vector<torch::Tensor> embeddings) {
  CHECK_EQ(shards.size(), embeddings.size());
  std::lock_guard<std::mutex> lock(mutex_);
  for (size_t index = 0; index < shards.size(); ++index) {
    entries_[shards[index].attach_id].insert_or_assign(
        shards[index].mm_item_index, std::move(embeddings[index]));
  }
}

std::optional<torch::Tensor> ReceivedEmbeddingCache::find(
    const std::string& attach_id,
    uint32_t mm_item_index) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto cached = entries_.find(attach_id);
  if (cached == entries_.end()) {
    return std::nullopt;
  }
  const auto found = cached->second.find(mm_item_index);
  if (found == cached->second.end()) {
    return std::nullopt;
  }
  return found->second;
}

std::vector<std::optional<torch::Tensor>> ReceivedEmbeddingCache::find_batch(
    std::span<const EmbeddingReceivePool::Acquisition> acquisitions) const {
  std::vector<std::optional<torch::Tensor>> results;
  results.reserve(acquisitions.size());
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& acquisition : acquisitions) {
    const auto cached = entries_.find(acquisition.attach_id);
    if (cached == entries_.end()) {
      results.emplace_back(std::nullopt);
      continue;
    }
    const auto found = cached->second.find(acquisition.mm_item_index);
    if (found == cached->second.end()) {
      results.emplace_back(std::nullopt);
      continue;
    }
    results.emplace_back(found->second);
  }
  return results;
}

void ReceivedEmbeddingCache::retire(
    std::span<const std::pair<std::string, uint32_t>> completed,
    const std::unordered_map<std::string, uint32_t>& earliest_item) {
  if (completed.empty() && earliest_item.empty()) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& [attach_id, mm_item_index] : completed) {
    const auto cached = entries_.find(attach_id);
    if (cached == entries_.end()) {
      continue;
    }
    cached->second.erase(mm_item_index);
    if (cached->second.empty()) {
      entries_.erase(cached);
    }
  }
  for (const auto& [attach_id, before] : earliest_item) {
    const auto cached = entries_.find(attach_id);
    if (cached == entries_.end()) {
      continue;
    }
    std::erase_if(cached->second,
                  [before](const auto& entry) { return entry.first < before; });
    if (cached->second.empty()) {
      entries_.erase(cached);
    }
  }
}

void ReceivedEmbeddingCache::erase_request(const std::string& attach_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  entries_.erase(attach_id);
}

}  // namespace xllm
