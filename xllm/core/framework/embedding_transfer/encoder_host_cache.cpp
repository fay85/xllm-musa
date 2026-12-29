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

#include "core/framework/embedding_transfer/encoder_host_cache.h"

#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/metrics.h"
#include "core/framework/encoder_cache/encoder_cache.h"
#include "core/framework/kv_cache/host_cache_shared_arena.h"
#include "core/framework/kv_cache_transfer/mooncake_store_backend.h"
#include "core/framework/observability/encoder_trace.h"
#include "core/platform/device.h"
#include "core/platform/stream.h"
#include "core/platform/stream_event.h"
#include "core/util/net.h"
#include "core/util/pretty_print.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

constexpr uint64_t kCacheMagic = 0x584C4C4D45484334ULL;
constexpr size_t kPageBytes = 64 * 1024;
constexpr uint32_t kInvalid = std::numeric_limits<uint32_t>::max();
constexpr size_t kMaxStoreBatchSize = 32;
struct DataHeader {
  int64_t rows;
  int64_t cols;
  int64_t dtype;
};

struct Entry {
  XXH3Key hash;
  uint64_t bytes;
  uint64_t generation;
  uint32_t modality;
  uint32_t first_page;
  uint32_t last_page;
  uint32_t page_count;
  uint32_t lru_prev;
  uint32_t lru_next;
  uint32_t next_free;
  uint32_t readers;
};

struct PageMeta {
  uint32_t next;
};

struct CacheHeader {
  uint64_t magic;
  uint32_t num_pages;
  uint32_t hash_capacity;
  uint32_t free_page_head;
  uint32_t free_page_tail;
  uint32_t free_page_count;
  uint32_t free_entry_head;
  uint32_t lru_head;
  uint32_t lru_tail;
  uint32_t entry_count;
  uint64_t generation;
};

struct Layout {
  CacheHeader* header;
  Entry* entries;
  PageMeta* pages;
  uint32_t* buckets;
  char* payload;
  size_t payload_offset;
  uint32_t num_pages;
};

size_t align_up(size_t value, size_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

uint32_t hash_capacity_for(size_t pages) {
  size_t capacity = 4;
  while (capacity < pages * 2 && capacity <= kInvalid / 2) {
    capacity *= 2;
  }
  CHECK_LE(capacity, kInvalid);
  return static_cast<uint32_t>(capacity);
}

Layout make_layout(char* base, size_t bytes) {
  CacheHeader* header = reinterpret_cast<CacheHeader*>(base);
  size_t low = 1;
  size_t high = bytes / kPageBytes;
  size_t pages = 0;
  while (low <= high) {
    const size_t middle = low + (high - low) / 2;
    const uint32_t hash_capacity = hash_capacity_for(middle);
    const size_t entries_offset = align_up(sizeof(CacheHeader), 64);
    const size_t pages_offset =
        align_up(entries_offset + middle * sizeof(Entry), 64);
    const size_t buckets_offset =
        align_up(pages_offset + middle * sizeof(PageMeta), 64);
    const size_t payload_offset =
        align_up(buckets_offset + hash_capacity * sizeof(uint32_t), kPageBytes);
    if (payload_offset <= bytes &&
        middle <= (bytes - payload_offset) / kPageBytes) {
      pages = middle;
      low = middle + 1;
    } else {
      high = middle - 1;
    }
  }
  if (pages == 0) {
    return {};
  }
  const uint32_t hash_capacity = hash_capacity_for(pages);
  const size_t entries_offset = align_up(sizeof(CacheHeader), 64);
  const size_t pages_offset =
      align_up(entries_offset + pages * sizeof(Entry), 64);
  const size_t buckets_offset =
      align_up(pages_offset + pages * sizeof(PageMeta), 64);
  const size_t payload_offset =
      align_up(buckets_offset + hash_capacity * sizeof(uint32_t), kPageBytes);
  return {header,
          reinterpret_cast<Entry*>(base + entries_offset),
          reinterpret_cast<PageMeta*>(base + pages_offset),
          reinterpret_cast<uint32_t*>(base + buckets_offset),
          base + payload_offset,
          payload_offset,
          static_cast<uint32_t>(pages)};
}

uint32_t hash_index(const XXH3Key& hash, uint32_t modality, uint32_t capacity) {
  return (static_cast<uint32_t>(FixedStringKeyHash{}(hash)) ^ modality) %
         capacity;
}

bool same_key(const Entry& entry, const XXH3Key& hash, uint32_t modality) {
  return entry.hash == hash && entry.modality == modality;
}

void unlink_lru(CacheHeader& header, Entry* entries, Entry& entry) {
  if (entry.lru_prev != kInvalid) {
    entries[entry.lru_prev].lru_next = entry.lru_next;
  } else {
    header.lru_head = entry.lru_next;
  }
  if (entry.lru_next != kInvalid) {
    entries[entry.lru_next].lru_prev = entry.lru_prev;
  } else {
    header.lru_tail = entry.lru_prev;
  }
  entry.lru_prev = kInvalid;
  entry.lru_next = kInvalid;
}

void append_lru(CacheHeader& header, Entry* entries, uint32_t index) {
  Entry& entry = entries[index];
  entry.lru_prev = header.lru_tail;
  entry.lru_next = kInvalid;
  if (header.lru_tail != kInvalid) {
    entries[header.lru_tail].lru_next = index;
  } else {
    header.lru_head = index;
  }
  header.lru_tail = index;
}

void touch_lru(CacheHeader& header, Entry* entries, uint32_t index) {
  if (header.lru_tail == index) {
    return;
  }
  unlink_lru(header, entries, entries[index]);
  append_lru(header, entries, index);
}

uint32_t find_bucket(const Layout& layout,
                     const XXH3Key& hash,
                     uint32_t modality) {
  const uint32_t capacity = layout.header->hash_capacity;
  uint32_t index = hash_index(hash, modality, capacity);
  for (uint32_t probes = 0; probes < capacity; ++probes) {
    const uint32_t entry = layout.buckets[index];
    if (entry == kInvalid || same_key(layout.entries[entry], hash, modality)) {
      return index;
    }
    index = (index + 1) % capacity;
  }
  LOG(FATAL) << "Encoder cache hash table has no free bucket";
  return kInvalid;
}

void erase_entry(const Layout& layout, uint32_t entry_index) {
  const Entry& entry = layout.entries[entry_index];
  const uint32_t capacity = layout.header->hash_capacity;
  uint32_t hole = find_bucket(layout, entry.hash, entry.modality);
  CHECK_EQ(layout.buckets[hole], entry_index);
  uint32_t next = hole;
  for (uint32_t probes = 0; probes < capacity; ++probes) {
    next = (next + 1) % capacity;
    const uint32_t index = layout.buckets[next];
    if (index == kInvalid) {
      layout.buckets[hole] = kInvalid;
      return;
    }
    // Move only entries whose probe path crosses the hole.
    const Entry& candidate = layout.entries[index];
    const uint32_t home =
        hash_index(candidate.hash, candidate.modality, capacity);
    if ((hole - home) % capacity < (next - home) % capacity) {
      layout.buckets[hole] = index;
      hole = next;
    }
  }
  LOG(FATAL) << "Encoder cache hash table has no free bucket";
}

void release_entry(const Layout& layout, uint32_t index) {
  auto& header = *layout.header;
  auto& entry = layout.entries[index];
  // Return whole chains in eviction order. Reversing contiguous pages turns
  // one range into a Store range and an H2D descriptor per page.
  if (header.free_page_count == 0) {
    header.free_page_head = entry.first_page;
  } else {
    layout.pages[header.free_page_tail].next = entry.first_page;
  }
  header.free_page_tail = entry.last_page;
  header.free_page_count += entry.page_count;
  entry.generation = 0;
  entry.next_free = header.free_entry_head;
  header.free_entry_head = index;
}

uint32_t allocate_entry(const Layout& layout, size_t bytes) {
  const auto page_count =
      static_cast<uint32_t>((bytes + kPageBytes - 1) / kPageBytes);
  CacheHeader& header = *layout.header;
  if (header.free_page_count < page_count ||
      header.free_entry_head == kInvalid) {
    std::vector<uint32_t> victims;
    size_t reclaimable = header.free_page_count;
    for (uint32_t index = header.lru_head;
         index != kInvalid &&
         (reclaimable < page_count ||
          (header.free_entry_head == kInvalid && victims.empty()));
         index = layout.entries[index].lru_next) {
      if (std::atomic_ref(layout.entries[index].readers)
              .load(std::memory_order_acquire) != 0) {
        continue;
      }
      victims.push_back(index);
      reclaimable += layout.entries[index].page_count;
    }
    if (reclaimable < page_count ||
        (header.free_entry_head == kInvalid && victims.empty())) {
      return kInvalid;
    }
    size_t evicted_pages = 0;
    for (uint32_t index : victims) {
      Entry& victim = layout.entries[index];
      evicted_pages += victim.page_count;
      erase_entry(layout, index);
      unlink_lru(header, layout.entries, victim);
      release_entry(layout, index);
      --header.entry_count;
    }
    MULTI_COUNTER_ADD(encoder_cache_evictions_total, "host", victims.size());
    MULTI_COUNTER_ADD(
        encoder_cache_evicted_bytes_total, "host", evicted_pages * kPageBytes);
  }

  const uint32_t entry_index = header.free_entry_head;
  Entry& entry = layout.entries[entry_index];
  header.free_entry_head = entry.next_free;

  entry.first_page = header.free_page_head;
  entry.last_page = entry.first_page;
  for (uint32_t i = 1; i < page_count; ++i) {
    entry.last_page = layout.pages[entry.last_page].next;
    CHECK_NE(entry.last_page, kInvalid);
  }
  header.free_page_head = layout.pages[entry.last_page].next;
  header.free_page_count -= page_count;
  layout.pages[entry.last_page].next = kInvalid;
  entry.readers = 0;
  entry.page_count = page_count;
  entry.bytes = bytes;
  entry.lru_prev = kInvalid;
  entry.lru_next = kInvalid;
  return entry_index;
}

void publish_entry(const Layout& layout,
                   uint32_t index,
                   uint32_t bucket,
                   const XXH3Key& hash,
                   uint32_t modality) {
  Entry& entry = layout.entries[index];
  entry.hash = hash;
  entry.modality = modality;
  entry.generation = ++layout.header->generation;
  layout.buckets[bucket] = index;
  append_lru(*layout.header, layout.entries, index);
  ++layout.header->entry_count;
}

// A page chain may be fragmented after eviction. Visit each contiguous run
// once, including a partial final page.
template <typename Visit>
void for_each_page_range(const Layout& layout,
                         const Entry& entry,
                         Visit visit) {
  size_t offset = 0;
  uint32_t page = entry.first_page;
  while (page != kInvalid && offset < entry.bytes) {
    const uint32_t first = page;
    while (layout.pages[page].next == page + 1) {
      ++page;
    }
    const size_t bytes =
        std::min<size_t>(entry.bytes - offset, (page - first + 1) * kPageBytes);
    visit(layout.payload + static_cast<size_t>(first) * kPageBytes,
          offset,
          bytes);
    offset += bytes;
    page = layout.pages[page].next;
  }
  CHECK_EQ(offset, entry.bytes);
}

std::string store_key(std::string_view store_namespace,
                      const XXH3Key& hash,
                      uint32_t modality) {
  return "xllm:encoder:" + std::string(store_namespace) +
         ":v1:" + std::to_string(modality) + ':' + hash.to_hex();
}

bool supports_dtype(int64_t dtype) {
  return dtype == static_cast<int64_t>(torch::kFloat32) ||
         dtype == static_cast<int64_t>(torch::kFloat16) ||
         dtype == static_cast<int64_t>(torch::kBFloat16);
}

torch::Tensor packed_payload(const torch::Tensor& data,
                             const DataHeader& header) {
  return data.narrow(0, sizeof(header), data.nbytes() - sizeof(header))
      .view(static_cast<torch::ScalarType>(header.dtype))
      .view({header.rows, header.cols});
}

torch::Tensor pack_embedding(const torch::Tensor& embedding,
                             const DataHeader& header,
                             bool pinned,
                             EncoderClock::time_point* copied = nullptr,
                             proto::EncoderItemTrace* trace = nullptr) {
  const size_t bytes = embedding.nbytes();
  auto data = torch::empty({static_cast<int64_t>(bytes + sizeof(header))},
                           torch::dtype(torch::kUInt8).pinned_memory(pinned));
  std::memcpy(data.data_ptr(), &header, sizeof(header));
  const auto start = EncoderClock::now();
  packed_payload(data, header).copy_(embedding.detach());
  if (copied) {
    *copied = EncoderClock::now();
  }
  if (!embedding.is_cpu()) {
    const auto elapsed = record_encoder_operation("d2h", "ok", start, bytes);
    trace_encoder_op(trace, "d2h", "ok", elapsed, bytes);
  }
  return data;
}

std::optional<DataHeader> read_header(const Layout& layout,
                                      const Entry& entry) {
  if (entry.bytes <= sizeof(DataHeader)) {
    return {};
  }
  DataHeader header;
  std::memcpy(
      &header, layout.payload + entry.first_page * kPageBytes, sizeof(header));
  if (!supports_dtype(header.dtype) || header.rows <= 0 || header.cols <= 0) {
    return {};
  }
  const auto dtype = static_cast<torch::ScalarType>(header.dtype);
  const size_t bytes = entry.bytes - sizeof(header);
  const size_t elements = bytes / torch::elementSize(dtype);
  if (bytes % torch::elementSize(dtype) != 0 || elements % header.rows != 0 ||
      elements / header.rows != header.cols) {
    return {};
  }
  return header;
}

// The caller pins the entry under the arena lock before exposing its ranges.
EncoderHostCache::PageView view_entry(
    const Layout& layout,
    Entry& entry,
    const std::shared_ptr<HostCacheSharedArena>& arena) {
  auto pin = std::shared_ptr<Entry>(&entry, [arena](Entry* held) {
    std::atomic_ref(held->readers).fetch_sub(1, std::memory_order_release);
  });
  auto header = read_header(layout, entry);
  if (!header) {
    return {};
  }
  const auto dtype = static_cast<torch::ScalarType>(header->dtype);
  EncoderHostCache::PageView view{header->rows, header->cols, {}};
  for_each_page_range(
      layout, entry, [&](char* page, size_t offset, size_t bytes) {
        const size_t skip = offset == 0 ? sizeof(DataHeader) : 0;
        const auto count =
            static_cast<int64_t>((bytes - skip) / torch::elementSize(dtype));
        view.ranges.push_back(
            torch::from_blob(page + skip, {count}, [pin](void*) {}, dtype));
      });
  return view;
}

MultiBuffer page_buffer(const Layout& layout, const Entry& entry) {
  MultiBuffer buffer;
  for_each_page_range(layout, entry, [&](char* page, size_t, size_t bytes) {
    buffer.addresses.emplace_back(page);
    buffer.sizes.emplace_back(bytes);
  });
  return buffer;
}

}  // namespace

torch::Tensor EncoderHostCache::PageView::materialize() const {
  if (ranges.empty()) {
    return {};
  }
  // CPU callers own their result and may modify it after lookup.
  auto value = torch::empty({rows, cols}, ranges.front().options());
  auto* dst = static_cast<char*>(value.data_ptr());
  for (const auto& range : ranges) {
    std::memcpy(dst, range.data_ptr(), range.nbytes());
    dst += range.nbytes();
  }
  return value;
}

// Only the arena owner exports the live header. Other DP groups can change
// occupancy even when this worker has no requests.
class EncoderHostCache::Occupancy final {
 public:
  explicit Occupancy(EncoderHostCache* cache)
      : used_("encoder_cache_host_used_bytes", read_used, cache),
        entries_("encoder_cache_host_entries", read_entries, cache) {}

 private:
  static uint64_t read_used(void* arg) { return read(arg, /*bytes=*/true); }
  static uint64_t read_entries(void* arg) { return read(arg, /*bytes=*/false); }
  static uint64_t read(void* arg, bool bytes) {
    auto* cache = static_cast<EncoderHostCache*>(arg);
    std::lock_guard<std::mutex> lock(cache->mutex_);
    cache->lock_arena(true);
    const auto* header =
        static_cast<const CacheHeader*>(cache->storage_.data_ptr());
    const uint64_t value =
        bytes ? (header->num_pages - header->free_page_count) * kPageBytes
              : header->entry_count;
    cache->lock_arena(false);
    return value;
  }

  bvar::PassiveStatus<uint64_t> used_;
  bvar::PassiveStatus<uint64_t> entries_;
};

// Decouples fast D2H + Host Arena publish (Stage 1) from slower Mooncake Store
// writes (Stage 2) so Prefill never blocks on D2H/publish/Store I/O and slow
// Store RPCs never pin device HBM tensors.
class EncoderHostCache::WriteBackPipeline final {
 public:
  struct D2HTask {
    XXH3Key hash;
    uint32_t modality = 0;
    DataHeader header{};
    size_t payload_bytes = 0;
    const void* storage_key = nullptr;
    size_t accounted_bytes = 0;
    torch::Tensor embedding;
    torch::Tensor packed_cpu;
    torch::Device device = torch::kCPU;
    StreamEventPtr ready_event;
    std::optional<EncoderClock::time_point> single_cold_start;
  };

  WriteBackPipeline(EncoderHostCache* cache, WriteBackLimits limits)
      : cache_(cache), limits_(limits) {}

  ~WriteBackPipeline() {
    flush();
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    d2h_cv_.notify_all();
    store_cv_.notify_all();
    idle_cv_.notify_all();
    if (host_writer_.joinable()) {
      host_writer_.join();
    }
    if (store_writer_.joinable()) {
      store_writer_.join();
    }
  }

  WriteBackPipeline(const WriteBackPipeline&) = delete;
  WriteBackPipeline& operator=(const WriteBackPipeline&) = delete;

  void enqueue(D2HTask task) {
    if (task.accounted_bytes > limits_.d2h_queue_max_bytes) {
      MULTI_COUNTER_ADD_2_LABELS(
          encoder_cache_operations_total, "async_d2h", "oversized", 1);
      return;
    }
    {
      std::lock_guard lock(mutex_);
      if (stopping_) {
        return;
      }
      const size_t delta =
          task.storage_key && d2h_storage_refs_.contains(task.storage_key)
              ? 0
              : task.accounted_bytes;
      if (d2h_queue_.size() + d2h_active_ >= limits_.d2h_queue_max_items ||
          d2h_inflight_bytes_ + delta > limits_.d2h_queue_max_bytes) {
        MULTI_COUNTER_ADD_2_LABELS(encoder_cache_operations_total,
                                   "async_d2h",
                                   "dropped_backpressure",
                                   1);
        return;
      }
      if (task.storage_key) {
        ++d2h_storage_refs_
              .emplace(task.storage_key, StorageRef{task.accounted_bytes, 0})
              .first->second.count;
      }
      d2h_inflight_bytes_ += delta;
      d2h_queue_.push_back(std::move(task));
      if (!host_writer_.joinable()) {
        host_writer_ = std::thread(&WriteBackPipeline::run_host_writer, this);
      }
    }
    MULTI_COUNTER_ADD_2_LABELS(
        encoder_cache_operations_total, "async_d2h", "enqueued", 1);
    d2h_cv_.notify_one();
  }

  void flush() {
    std::unique_lock lock(mutex_);
    idle_cv_.wait(lock, [this] { return stopping_ || is_idle_locked(); });
  }

  static void record_single_cold_ready(const D2HTask& task,
                                       EncoderClock::time_point ready_at) {
    if (!task.single_cold_start) {
      return;
    }
    const int64_t us = std::chrono::duration_cast<std::chrono::microseconds>(
                           ready_at - *task.single_cold_start)
                           .count();
    MULTI_HISTOGRAM_OBSERVE(
        encoder_cache_latency_microseconds, "single_cold_ready", us);
    VLOG(1) << "[EncoderCache][AsyncReady] op=single_cold_ready elapsed_us="
            << us << " rows=" << task.header.rows
            << " embedding=" << readable_size(task.payload_bytes);
  }

 private:
  bool is_idle_locked() const {
    return d2h_queue_.empty() && !d2h_active_ && store_queue_.empty() &&
           store_active_ == 0;
  }

  struct StorageRef {
    size_t bytes = 0;
    size_t count = 0;
  };

  void enqueue_store_put(StorePutTask task) {
    if (task.total_bytes > limits_.store_queue_max_bytes) {
      MULTI_COUNTER_ADD_2_LABELS(
          encoder_cache_operations_total, "async_store_put", "oversized", 1);
      return;
    }
    {
      std::lock_guard lock(mutex_);
      if (stopping_ ||
          store_queue_.size() + store_active_ >=
              limits_.store_queue_max_items ||
          store_inflight_bytes_ + task.total_bytes >
              limits_.store_queue_max_bytes) {
        MULTI_COUNTER_ADD_2_LABELS(encoder_cache_operations_total,
                                   "async_store_put",
                                   "dropped_backpressure",
                                   1);
        return;
      }
      store_inflight_bytes_ += task.total_bytes;
      store_queue_.push_back(std::move(task));
      if (!store_writer_.joinable()) {
        store_writer_ = std::thread(&WriteBackPipeline::run_store_writer, this);
      }
    }
    MULTI_COUNTER_ADD_2_LABELS(
        encoder_cache_operations_total, "async_store_put", "enqueued", 1);
    store_cv_.notify_one();
  }

  void run_host_writer() {
    std::unique_ptr<Stream> d2h_stream;
    std::optional<torch::Device> stream_device;
    while (true) {
      D2HTask task;
      {
        std::unique_lock lock(mutex_);
        d2h_cv_.wait(lock, [this] { return stopping_ || !d2h_queue_.empty(); });
        if (stopping_) {
          return;
        }
        task = std::move(d2h_queue_.front());
        d2h_queue_.pop_front();
        d2h_active_ = true;
      }
      bool released = false;
      const auto release_budget = [&] {
        if (released) {
          return;
        }
        released = true;
        {
          // Erase storage_key before releasing the last StorageImpl reference
          // so another allocation cannot reuse the address while tracked.
          std::lock_guard lock(mutex_);
          if (task.storage_key) {
            auto it = d2h_storage_refs_.find(task.storage_key);
            CHECK(it != d2h_storage_refs_.end() && it->second.count > 0U);
            if (--it->second.count == 0) {
              CHECK_GE(d2h_inflight_bytes_, it->second.bytes);
              d2h_inflight_bytes_ -= it->second.bytes;
              d2h_storage_refs_.erase(it);
            }
          } else {
            CHECK_GE(d2h_inflight_bytes_, task.accounted_bytes);
            d2h_inflight_bytes_ -= task.accounted_bytes;
          }
        }
        task.embedding.reset();
        task.ready_event.reset();
      };
      ScopeGuard finish_d2h([&] {
        release_budget();
        std::lock_guard lock(mutex_);
        d2h_active_ = false;
        if (is_idle_locked()) {
          idle_cv_.notify_all();
        }
      });

      torch::Tensor data = std::move(task.packed_cpu);
      if (!data.defined()) {
        Device device(task.device);
        device.set_device();
        if (stream_device != task.device) {
          d2h_stream = device.get_stream_from_pool();
          stream_device = task.device;
        }
        CHECK(task.ready_event->synchronize())
            << "Encoder production completion is unknown";
        data = torch::empty(
            {static_cast<int64_t>(task.payload_bytes + sizeof(DataHeader))},
            torch::dtype(torch::kUInt8).pinned_memory(true));
        std::memcpy(data.data_ptr(), &task.header, sizeof(DataHeader));
        {
          const auto start = EncoderClock::now();
          c10::StreamGuard guard = d2h_stream->set_stream_guard();
          packed_payload(data, task.header)
              .copy_(task.embedding, /*non_blocking=*/true);
          // Both buffers must stay live until DMA finishes.
          CHECK_EQ(d2h_stream->synchronize(), 0)
              << "Encoder D2H completion is unknown";
          record_encoder_operation("d2h", "ok", start, task.payload_bytes);
        }
        record_single_cold_ready(task, EncoderClock::now());
      }
      release_budget();
      if (auto put = cache_->publish(task.hash, task.modality, data)) {
        put->device = task.device;
        enqueue_store_put(std::move(*put));
      }
    }
  }

  void run_store_writer() {
    std::optional<torch::Device> bound_device;
    while (true) {
      std::vector<StorePutTask> batch;
      size_t bytes = 0;
      torch::Device device = torch::kCPU;
      {
        std::unique_lock lock(mutex_);
        store_cv_.wait(lock,
                       [this] { return stopping_ || !store_queue_.empty(); });
        if (stopping_) {
          return;
        }
        device = store_queue_.front().device;
        batch.reserve(std::min(store_queue_.size(), kMaxStoreBatchSize));
        // Only coalesce ready work. Never wait to fill a batch.
        while (!store_queue_.empty() && batch.size() < kMaxStoreBatchSize &&
               store_queue_.front().device == device) {
          bytes += store_queue_.front().total_bytes;
          batch.emplace_back(std::move(store_queue_.front()));
          store_queue_.pop_front();
        }
        store_active_ += batch.size();
      }
      if (!device.is_cpu() && device != bound_device) {
        Device(device).set_device();
        bound_device = device;
      }
      cache_->write_store(batch);
      std::lock_guard lock(mutex_);
      store_inflight_bytes_ -= bytes;
      store_active_ -= batch.size();
      if (is_idle_locked()) {
        idle_cv_.notify_all();
      }
    }
  }

  EncoderHostCache* cache_;
  const WriteBackLimits limits_;
  std::mutex mutex_;
  std::condition_variable d2h_cv_, store_cv_, idle_cv_;
  bool stopping_ = false, d2h_active_ = false;
  size_t d2h_inflight_bytes_ = 0, store_active_ = 0, store_inflight_bytes_ = 0;
  std::unordered_map<const void*, StorageRef> d2h_storage_refs_;
  std::deque<D2HTask> d2h_queue_;
  std::deque<StorePutTask> store_queue_;
  std::thread host_writer_, store_writer_;
};

void EncoderHostCache::report_capacity(int32_t rank,
                                       bool owner,
                                       const std::string& protocol) {
  const std::string label = std::to_string(rank);
  if (owner) {
    occupancy_ = std::make_unique<Occupancy>(this);
    MULTI_GAUGE_SET_2_LABELS(
        encoder_cache_capacity_bytes, "host", label, max_entry_bytes_);
  }
  if (store_) {
    MULTI_GAUGE_SET(
        encoder_store_io_enabled, label, store_io_enabled() ? 1 : 0);
  }
  LOG(INFO) << "[EncoderCacheInit] rank=" << rank << " host_owner=" << owner
            << " host_capacity=" << readable_size(max_entry_bytes_) << " store="
            << (owned_store_ ? "dedicated"
                : store_     ? "shared"
                             : "off")
            << " protocol=" << (store_ ? protocol : "off")
            << " store_io=" << store_io_enabled();
}

EncoderHostCache::EncoderHostCache(std::string instance_key,
                                   std::string store_namespace,
                                   int32_t local_rank,
                                   int32_t local_world_size,
                                   size_t bytes,
                                   std::optional<WriteBackLimits> write_limits)
    : store_namespace_(std::move(store_namespace)),
      arena_(std::make_shared<HostCacheSharedArena>(std::move(instance_key),
                                                    local_rank,
                                                    local_world_size,
                                                    bytes,
                                                    "encoder-page-lru-v5")),
      storage_(arena_->allocate({static_cast<int64_t>(arena_->payload_bytes())},
                                torch::kUInt8)) {
  CHECK(!store_namespace_.empty());
  CHECK_GE(storage_.nbytes(), min_bytes());
  const Layout layout =
      make_layout(static_cast<char*>(storage_.data_ptr()), storage_.nbytes());
  CHECK(layout.header != nullptr);
  max_entry_bytes_ = layout.num_pages * kPageBytes;
  if (local_rank == 0) {
    CacheHeader& header = *layout.header;
    header.entry_count = 0;
    header.num_pages = layout.num_pages;
    header.hash_capacity = hash_capacity_for(header.num_pages);
    header.free_page_head = 0;
    header.free_page_tail = header.num_pages - 1;
    header.free_page_count = header.num_pages;
    header.free_entry_head = 0;
    header.lru_head = kInvalid;
    header.lru_tail = kInvalid;
    header.generation = 0;
    for (uint32_t page = 0; page < header.num_pages; ++page) {
      layout.pages[page].next =
          page + 1 < header.num_pages ? page + 1 : kInvalid;
    }
    for (uint32_t entry = 0; entry < header.num_pages; ++entry) {
      layout.entries[entry].next_free =
          entry + 1 < header.num_pages ? entry + 1 : kInvalid;
    }
    std::fill(layout.buckets, layout.buckets + header.hash_capacity, kInvalid);
    std::atomic_ref<uint64_t>(header.magic)
        .store(kCacheMagic, std::memory_order_release);
  } else {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (std::atomic_ref<uint64_t>(layout.header->magic)
               .load(std::memory_order_acquire) != kCacheMagic) {
      CHECK(std::chrono::steady_clock::now() < deadline)
          << "Timed out waiting for Encoder Host cache initialization.";
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK_EQ(layout.header->num_pages, layout.num_pages);
    CHECK_EQ(layout.header->hash_capacity,
             hash_capacity_for(layout.header->num_pages));
  }
  write_back_ = std::make_unique<WriteBackPipeline>(
      this, write_limits.value_or(WriteBackLimits{}));
}

EncoderHostCache::~EncoderHostCache() {
  write_back_.reset();
  occupancy_.reset();
  store_registration_.reset();
  store_ = nullptr;
  owned_store_.reset();
  storage_.reset();
  arena_.reset();
}

void EncoderHostCache::lock_arena(bool acquire) const { arena_->lock(acquire); }

size_t EncoderHostCache::min_bytes() { return 2 * kPageBytes; }

void EncoderHostCache::attach_store(MooncakeStoreBackend* store) {
  store_ = store;
  store_registration_.reset();
  if (store_) {
    const Layout layout =
        make_layout(static_cast<char*>(storage_.data_ptr()), storage_.nbytes());
    // storage_ is a non-owning view. Keep the mapping alive through SDK
    // teardown even if deregistration fails.
    auto payload = torch::from_blob(
        layout.payload,
        {static_cast<int64_t>(max_entry_bytes_)},
        [owner = arena_](void*) {},
        torch::kUInt8);
    store_registration_ = store_->register_blob_payload(payload);
  }
}

bool EncoderHostCache::init_store(const MooncakeStoreBackendConfig& config) {
  auto client_config = config;
  std::string& local = client_config.localhost_name;
  const std::string host = local.substr(0, local.find(':'));
  if (local.empty() || host == "localhost" || host == "0.0.0.0") {
    const std::string& configured_master = config.master_server_address;
    std::string probe = configured_master;
    if (probe.starts_with("etcd://")) {
      probe = probe.substr(7, probe.find(';', 7) - 7);
    }
    const std::string ip = net::is_valid_host_port(probe)
                               ? net::get_route_ip(probe)
                               : net::get_local_ip_addr();
    if (ip.empty() || (ip.starts_with("127.") && !probe.starts_with("127.") &&
                       !probe.starts_with("localhost:"))) {
      LOG(ERROR) << "Set store_local_hostname to a routable address";
      return false;
    }
    local.replace(0, host.size(), ip);
  }
  if (!net::is_valid_host_port(local)) {
    const int port = net::get_local_free_port();
    if (port <= 0) {
      LOG(ERROR) << "Failed to allocate a local Store endpoint port";
      return false;
    }
    local += ":" + std::to_string(port);
  }
  owned_store_ = std::make_unique<MooncakeStoreBackend>();
  if (!owned_store_->init(client_config, {})) {
    owned_store_.reset();
    return false;
  }
  attach_store(owned_store_.get());
  return true;
}

torch::Tensor EncoderHostCache::lookup(const XXH3Key& hash,
                                       uint32_t modality,
                                       LookupInfo* info,
                                       proto::EncoderItemTrace* trace) {
  Item item{hash, modality, trace, {}, info};
  return lookup_unique({&item, 1}, true).front().materialize();
}

EncoderHostCache::PageView EncoderHostCache::lookup_host(
    const XXH3Key& hash,
    uint32_t modality,
    LookupInfo& lookup,
    proto::EncoderItemTrace* trace) {
  const auto start = EncoderClock::now();
  PageView view;
  lookup.host = "miss";
  Entry* hit = nullptr;
  const Layout layout =
      make_layout(static_cast<char*>(storage_.data_ptr()), storage_.nbytes());
  {
    std::lock_guard<std::mutex> lock(mutex_);
    lock_arena(/*acquire=*/true);
    ScopeGuard unlock([this] { lock_arena(/*acquire=*/false); });
    const uint32_t index = layout.buckets[find_bucket(layout, hash, modality)];
    if (index != kInvalid) {
      touch_lru(*layout.header, layout.entries, index);
      hit = &layout.entries[index];
      std::atomic_ref(hit->readers).fetch_add(1, std::memory_order_relaxed);
    }
  }
  if (hit) {
    view = view_entry(layout, *hit, arena_);
    lookup.host = view.ranges.empty() ? "invalid" : "hit";
  }
  const auto elapsed =
      record_encoder_operation("host_lookup", lookup.host, start);
  trace_encoder_op(trace, "host_lookup", lookup.host, elapsed);
  LOG_IF_EVERY_N(WARNING, std::string_view(lookup.host) == "invalid", 100)
      << "[EncoderCache] op=host_lookup result=invalid";
  return view;
}

std::vector<EncoderHostCache::PageView> EncoderHostCache::lookup_unique(
    std::span<Item> items,
    bool read_store) {
  std::vector<PageView> views(items.size());
  std::vector<MooncakeStoreBackend::Blob> blobs;
  std::vector<size_t> misses;
  for (size_t i = 0; i < items.size(); ++i) {
    auto& item = items[i];
    LookupInfo lookup;
    views[i] = lookup_host(item.hash, item.modality, lookup, item.trace);
    if (item.info) {
      *item.info = lookup;
    }
    if (views[i].ranges.empty() && read_store && store_io_enabled()) {
      blobs.push_back(
          {store_key(store_namespace_, item.hash, item.modality), {}});
      misses.push_back(i);
    }
  }
  if (blobs.empty()) {
    return views;
  }
  const Layout layout =
      make_layout(static_cast<char*>(storage_.data_ptr()), storage_.nbytes());
  // Reserved entries are off both the hash table and LRU until all ranges
  // and the record header have been checked. Never hold either lock over I/O.
  std::vector<uint32_t> reserved(blobs.size(), kInvalid);
  ScopeGuard rollback([&] {
    for (auto index : reserved) {
      if (index != kInvalid) {
        std::lock_guard lock(mutex_);
        lock_arena(true);
        release_entry(layout, index);
        lock_arena(false);
      }
    }
  });
  const auto start = EncoderClock::now();
  store_->get_blobs(
      blobs, {layout.payload, max_entry_bytes_}, [&](size_t i, size_t bytes) {
        {
          std::lock_guard lock(mutex_);
          lock_arena(true);
          ScopeGuard unlock([this] { lock_arena(false); });
          reserved[i] = allocate_entry(layout, bytes);
        }
        return reserved[i] == kInvalid
                   ? MultiBuffer{}
                   : page_buffer(layout, layout.entries[reserved[i]]);
      });
  for (size_t i = 0; i < misses.size(); ++i) {
    auto& blob = blobs[i];
    auto* item = &items[misses[i]];
    const bool received = std::string_view(blob.result) == "hit";
    if (received && !read_header(layout, layout.entries[reserved[i]])) {
      blob.result = "invalid";
      LOG_EVERY_N(WARNING, 100)
          << "[EncoderCache] op=store_get result=invalid blob="
          << readable_size(blob.bytes);
    }
    const size_t bytes = received ? blob.bytes : 0;
    const auto elapsed =
        record_encoder_operation("store_get", blob.result, start, bytes);
    // Keep backend diagnostics in metrics and logs. Older Routers reject
    // the entire decision for an unknown operation result.
    const std::string_view result(blob.result);
    const bool read_failed = result == "no_space" || result == "checksum_error";
    trace_encoder_op(item->trace,
                     "store_get",
                     read_failed ? "read_failed" : blob.result,
                     elapsed,
                     bytes);
    if (item->info) {
      item->info->store = blob.result;
      item->info->store_start = start;
      item->info->store_us = elapsed;
    }
    VLOG(2) << "[EncoderCache] op=store_get result=" << blob.result
            << " blob=" << readable_size(bytes) << " elapsed_us=" << elapsed;
  }
  for (size_t i = 0; i < misses.size(); ++i) {
    if (std::string_view(blobs[i].result) != "hit") {
      continue;
    }
    auto& item = items[misses[i]];
    const auto publish_start = EncoderClock::now();
    const char* result = "exists";
    Entry* hit;
    {
      std::lock_guard lock(mutex_);
      lock_arena(true);
      ScopeGuard unlock([this] { lock_arena(false); });
      const uint32_t bucket = find_bucket(layout, item.hash, item.modality);
      // A concurrent writer can win while the Store read is in flight.
      if (layout.buckets[bucket] == kInvalid) {
        publish_entry(layout, reserved[i], bucket, item.hash, item.modality);
        reserved[i] = kInvalid;
        result = "inserted";
      }
      hit = &layout.entries[layout.buckets[bucket]];
      std::atomic_ref(hit->readers).fetch_add(1, std::memory_order_relaxed);
    }
    views[misses[i]] = view_entry(layout, *hit, arena_);
    const auto elapsed =
        record_encoder_operation("host_publish", result, publish_start);
    trace_encoder_op(item.trace, "host_publish", result, elapsed);
  }
  return views;
}

std::optional<EncoderHostCache::StorePutTask> EncoderHostCache::publish(
    const XXH3Key& hash,
    uint32_t modality,
    const torch::Tensor& data,
    proto::EncoderItemTrace* trace) {
  const auto start = EncoderClock::now();
  const char* result = "invalid";
  ScopeGuard report([&] {
    const auto elapsed =
        record_encoder_operation("host_publish", result, start);
    trace_encoder_op(trace, "host_publish", result, elapsed);
  });
  if (!data.defined() || !data.is_cpu() || !data.is_contiguous() ||
      data.scalar_type() != torch::kUInt8 || data.nbytes() == 0 ||
      data.nbytes() > max_entry_bytes_) {
    return std::nullopt;
  }
  const Layout layout =
      make_layout(static_cast<char*>(storage_.data_ptr()), storage_.nbytes());
  std::lock_guard<std::mutex> lock(mutex_);
  lock_arena(/*acquire=*/true);
  ScopeGuard unlock([this] { lock_arena(/*acquire=*/false); });
  if (layout.buckets[find_bucket(layout, hash, modality)] != kInvalid) {
    result = "exists";
    return std::nullopt;
  }
  const uint32_t index = allocate_entry(layout, data.nbytes());
  if (index == kInvalid) {
    result = "no_space";
    return std::nullopt;
  }
  result = "inserted";
  Entry& entry = layout.entries[index];
  const auto* source = static_cast<const char*>(data.data_ptr());
  for_each_page_range(
      layout, entry, [&](char* page, size_t offset, size_t bytes) {
        std::memcpy(page, source + offset, bytes);
      });
  publish_entry(
      layout, index, find_bucket(layout, hash, modality), hash, modality);
  if (!store_io_enabled()) {
    return std::nullopt;
  }
  return StorePutTask{
      index, entry.generation, data.nbytes(), torch::kCPU, trace};
}

void EncoderHostCache::insert(const XXH3Key& hash,
                              uint32_t modality,
                              const torch::Tensor& embedding,
                              EncoderClock::time_point* copied,
                              proto::EncoderItemTrace* trace) {
  Item item{hash, modality, trace, embedding, nullptr, copied};
  insert_batch({&item, 1}, nullptr);
}

std::optional<EncoderHostCache::StorePutTask> EncoderHostCache::stage(
    const Item& item,
    const torch::Device* device,
    std::optional<EncoderClock::time_point> cold_start) {
  const auto& embedding = item.embedding;
  auto* trace = item.trace;
  auto* copied = item.copied;
  if (!embedding.defined() || embedding.dim() != 2) {
    MULTI_COUNTER_ADD_2_LABELS(
        encoder_cache_operations_total, "host_publish", "invalid", 1);
    trace_encoder_op(trace, "host_publish", "invalid");
    return {};
  }
  const size_t bytes = embedding.nbytes();
  const int64_t dtype = static_cast<int64_t>(embedding.scalar_type());
  if (bytes == 0 || bytes > max_entry_bytes_ - sizeof(DataHeader) ||
      !supports_dtype(dtype)) {
    const char* reason =
        bytes > max_entry_bytes_ - sizeof(DataHeader) ? "oversized" : "invalid";
    MULTI_COUNTER_ADD_2_LABELS(
        encoder_cache_operations_total, "host_publish", reason, 1);
    trace_encoder_op(trace, "host_publish", reason);
    VLOG(2) << "[EncoderCache] op=host_publish result=" << reason
            << " size=" << readable_size(bytes);
    return {};
  }
  const DataHeader header{embedding.size(0), embedding.size(1), dtype};
  const size_t total_bytes = bytes + sizeof(header);
  // Never retain request-owned pointers. Traced items finish inline.
  if (!trace && !copied) {
    WriteBackPipeline::D2HTask task;
    task.hash = item.hash;
    task.modality = item.modality;
    task.header = header;
    task.payload_bytes = bytes;
    task.single_cold_start = cold_start;
    task.device = embedding.is_cpu() && device ? *device : embedding.device();
    if (task.device.is_cpu() && store_) {
      task.device = store_->blob_device().value_or(task.device);
    }
    if (!embedding.is_cpu()) {
      auto stream = Device(task.device).current_stream();
      task.ready_event = stream ? stream->record_event() : nullptr;
    }
    if (task.ready_event) {
      task.embedding = embedding.detach();
      task.storage_key = task.embedding.storage().unsafeGetStorageImpl();
      task.accounted_bytes =
          std::max<size_t>(total_bytes, task.embedding.storage().nbytes());
    } else {
      // CPU inputs may be borrowed or reused immediately after insert().
      // Devices without events must also finish the copy before returning.
      task.packed_cpu = pack_embedding(embedding, header, /*pinned=*/false);
      WriteBackPipeline::record_single_cold_ready(task, EncoderClock::now());
      task.accounted_bytes = total_bytes;
    }
    write_back_->enqueue(std::move(task));
    return {};
  }
  auto data = pack_embedding(embedding,
                             header,
                             !embedding.is_cpu() && store_io_enabled(),
                             copied,
                             trace);
  return publish(item.hash, item.modality, data, trace);
}

void EncoderHostCache::write_store(std::span<const StorePutTask> tasks) {
  const Layout layout =
      make_layout(static_cast<char*>(storage_.data_ptr()), storage_.nbytes());
  // Queued tasks hold no pages. Pin only live generations for this transfer
  // and release the arena lock before building ranges or calling Mooncake.
  std::vector<Entry*> pinned(tasks.size(), nullptr);
  {
    std::lock_guard lock(mutex_);
    lock_arena(/*acquire=*/true);
    ScopeGuard unlock([this] { lock_arena(/*acquire=*/false); });
    for (size_t i = 0; i < tasks.size(); ++i) {
      Entry& entry = layout.entries[tasks[i].index];
      if (entry.generation == tasks[i].generation) {
        std::atomic_ref(entry.readers).fetch_add(1, std::memory_order_relaxed);
        pinned[i] = &entry;
      }
    }
  }
  ScopeGuard release([&] {
    for (Entry* entry : pinned) {
      if (entry) {
        std::atomic_ref(entry->readers).fetch_sub(1, std::memory_order_release);
      }
    }
  });
  std::vector<MooncakeStoreBackend::BlobWrite> writes;
  writes.reserve(tasks.size());
  for (size_t i = 0; i < tasks.size(); ++i) {
    const auto& task = tasks[i];
    if (!pinned[i]) {
      MULTI_COUNTER_ADD_2_LABELS(
          encoder_cache_operations_total, "store_put", "evicted", 1);
      trace_encoder_op(task.trace, "store_put", "error");
      continue;
    }
    const Entry& entry = *pinned[i];
    auto& write = writes.emplace_back();
    write.key = store_key(store_namespace_, entry.hash, entry.modality);
    write.bytes = entry.bytes;
    write.trace = task.trace;
    write.buffer = page_buffer(layout, entry);
  }
  if (!writes.empty()) {
    store_->put_blobs(writes);
  }
}

void EncoderHostCache::insert_batch(
    std::span<const Item> items,
    const torch::Device* device,
    std::optional<EncoderClock::time_point> cold_start) {
  std::vector<StorePutTask> batch;
  size_t pending_bytes = 0;
  for (const auto& item : items) {
    // Drain inline writes before staging another item would evict the batch.
    if (!batch.empty() && (batch.size() == kMaxStoreBatchSize ||
                           (item.embedding.defined() &&
                            item.embedding.nbytes() + sizeof(DataHeader) >
                                max_entry_bytes_ - pending_bytes))) {
      write_store(batch);
      batch.clear();
      pending_bytes = 0;
    }
    auto put = stage(item, device, cold_start);
    if (put) {
      pending_bytes += align_up(put->total_bytes, kPageBytes);
      batch.emplace_back(std::move(*put));
    }
  }
  if (!batch.empty()) {
    write_store(batch);
  }
}

void EncoderHostCache::flush() { write_back_->flush(); }

}  // namespace xllm
