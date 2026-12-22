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
#include <cstring>
#include <limits>
#include <string_view>
#include <thread>
#include <utility>

#include "core/common/metrics.h"
#include "core/framework/kv_cache/host_cache_shared_arena.h"
#include "core/framework/kv_cache_transfer/mooncake_store_backend.h"
#include "core/framework/observability/encoder_trace.h"
#include "core/util/net.h"
#include "core/util/pretty_print.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

constexpr uint64_t kCacheMagic = 0x584C4C4D45484331ULL;
constexpr size_t kPageBytes = 64 * 1024;
constexpr uint32_t kInvalid = std::numeric_limits<uint32_t>::max();

struct DataHeader {
  int64_t rows;
  int64_t cols;
  int64_t dtype;
};

struct Entry {
  XXH3Key hash;
  uint64_t bytes;
  uint32_t modality;
  uint32_t first_page;
  uint32_t page_count;
  uint32_t lru_prev;
  uint32_t lru_next;
  uint32_t next_free;
};

struct PageMeta {
  uint32_t next;
};

struct CacheHeader {
  uint64_t magic;
  uint32_t num_pages;
  uint32_t hash_capacity;
  uint32_t free_page_head;
  uint32_t free_page_count;
  uint32_t free_entry_head;
  uint32_t lru_head;
  uint32_t lru_tail;
  uint32_t entry_count;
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

void free_pages(const Layout& layout, Entry& entry) {
  CacheHeader& header = *layout.header;
  uint32_t page = entry.first_page;
  for (uint32_t i = 0; i < entry.page_count; ++i) {
    const uint32_t next = layout.pages[page].next;
    layout.pages[page].next = header.free_page_head;
    header.free_page_head = page;
    ++header.free_page_count;
    page = next;
  }
}

void evict_lru(const Layout& layout) {
  CacheHeader& header = *layout.header;
  CHECK_NE(header.lru_head, kInvalid);
  const uint32_t index = header.lru_head;
  Entry& entry = layout.entries[index];
  erase_entry(layout, index);
  unlink_lru(header, layout.entries, entry);
  free_pages(layout, entry);
  entry.next_free = header.free_entry_head;
  header.free_entry_head = index;
  --header.entry_count;
}

uint32_t allocate_entry(const Layout& layout, uint32_t page_count) {
  CacheHeader& header = *layout.header;
  while (header.free_page_count < page_count ||
         header.free_entry_head == kInvalid) {
    if (header.lru_head == kInvalid) {
      return kInvalid;
    }
    evict_lru(layout);
  }

  const uint32_t entry_index = header.free_entry_head;
  Entry& entry = layout.entries[entry_index];
  header.free_entry_head = entry.next_free;

  uint32_t first_page = kInvalid;
  uint32_t previous = kInvalid;
  for (uint32_t i = 0; i < page_count; ++i) {
    const uint32_t page = header.free_page_head;
    CHECK_NE(page, kInvalid);
    header.free_page_head = layout.pages[page].next;
    --header.free_page_count;
    layout.pages[page].next = kInvalid;
    if (previous == kInvalid) {
      first_page = page;
    } else {
      layout.pages[previous].next = page;
    }
    previous = page;
  }
  entry.first_page = first_page;
  entry.page_count = page_count;
  entry.bytes = 0;
  entry.lru_prev = kInvalid;
  entry.lru_next = kInvalid;
  return entry_index;
}

void copy_to_pages(const Layout& layout,
                   const Entry& entry,
                   const torch::Tensor& data) {
  const char* source = static_cast<const char*>(data.data_ptr());
  size_t remaining = data.nbytes();
  uint32_t page = entry.first_page;
  while (page != kInvalid && remaining > 0) {
    const size_t copied = std::min(remaining, kPageBytes);
    std::memcpy(layout.payload + static_cast<size_t>(page) * kPageBytes,
                source,
                copied);
    source += copied;
    remaining -= copied;
    page = layout.pages[page].next;
  }
  CHECK_EQ(remaining, 0U);
}

torch::Tensor copy_from_pages(const Layout& layout, const Entry& entry) {
  auto data = torch::empty({static_cast<int64_t>(entry.bytes)}, torch::kUInt8);
  char* destination = static_cast<char*>(data.data_ptr());
  size_t remaining = entry.bytes;
  uint32_t page = entry.first_page;
  while (page != kInvalid && remaining > 0) {
    const size_t copied = std::min(remaining, kPageBytes);
    std::memcpy(destination,
                layout.payload + static_cast<size_t>(page) * kPageBytes,
                copied);
    destination += copied;
    remaining -= copied;
    page = layout.pages[page].next;
  }
  CHECK_EQ(remaining, 0U);
  return data;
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

torch::Tensor unpack(const torch::Tensor& data) {
  if (!data.defined() || data.nbytes() <= sizeof(DataHeader)) {
    return {};
  }
  DataHeader header;
  std::memcpy(&header, data.data_ptr(), sizeof(header));
  if (!supports_dtype(header.dtype) || header.rows <= 0 || header.cols <= 0) {
    return {};
  }
  const auto dtype = static_cast<torch::ScalarType>(header.dtype);
  const size_t bytes = data.nbytes() - sizeof(header);
  const size_t elements = bytes / torch::elementSize(dtype);
  if (bytes % torch::elementSize(dtype) != 0 || elements % header.rows != 0 ||
      elements / header.rows != header.cols) {
    return {};
  }
  return data.narrow(0, sizeof(header), bytes)
      .view(dtype)
      .view({header.rows, header.cols});
}

}  // namespace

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

void EncoderHostCache::report_capacity(int32_t rank,
                                       size_t contributed_bytes,
                                       bool owner,
                                       const std::string& protocol) {
  const std::string label = std::to_string(rank);
  if (owner) {
    occupancy_ = std::make_unique<Occupancy>(this);
    MULTI_GAUGE_SET_2_LABELS(
        encoder_cache_capacity_bytes, "host", label, max_entry_bytes_);
  }
  if (store_) {
    store_->enable_encoder_metrics(rank);
    MULTI_GAUGE_SET_2_LABELS(encoder_cache_capacity_bytes,
                             "store_segment",
                             label,
                             contributed_bytes);
  }
  LOG(INFO) << "[EncoderCacheInit] rank=" << rank << " host_owner=" << owner
            << " host_capacity=" << readable_size(max_entry_bytes_) << " store="
            << (owned_store_ ? "dedicated"
                : store_     ? "shared"
                             : "off")
            << " protocol=" << (store_ ? protocol : "off")
            << " store_segment=" << readable_size(contributed_bytes);
}

EncoderHostCache::EncoderHostCache(std::string instance_key,
                                   std::string store_namespace,
                                   int32_t local_rank,
                                   int32_t local_world_size,
                                   size_t bytes)
    : store_namespace_(std::move(store_namespace)),
      arena_(std::make_unique<HostCacheSharedArena>(std::move(instance_key),
                                                    local_rank,
                                                    local_world_size,
                                                    bytes,
                                                    "encoder-page-lru-v1")),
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
    header.free_page_count = header.num_pages;
    header.free_entry_head = 0;
    header.lru_head = kInvalid;
    header.lru_tail = kInvalid;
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
}

EncoderHostCache::~EncoderHostCache() = default;

void EncoderHostCache::lock_arena(bool acquire) const { arena_->lock(acquire); }

size_t EncoderHostCache::min_bytes() { return 2 * kPageBytes; }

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
  store_ = owned_store_.get();
  return true;
}

bool EncoderHostCache::store_io_enabled() const {
  return store_ && store_->blob_enabled();
}

torch::Tensor EncoderHostCache::lookup(const XXH3Key& hash,
                                       uint32_t modality,
                                       LookupInfo* info,
                                       proto::EncoderItemTrace* trace) {
  const auto start = EncoderClock::now();
  LookupInfo lookup;
  torch::Tensor embedding;
  lookup.host = "miss";
  const Layout layout =
      make_layout(static_cast<char*>(storage_.data_ptr()), storage_.nbytes());
  {
    std::lock_guard<std::mutex> lock(mutex_);
    lock_arena(/*acquire=*/true);
    ScopeGuard unlock([this] { lock_arena(/*acquire=*/false); });
    const uint32_t index = layout.buckets[find_bucket(layout, hash, modality)];
    if (index != kInvalid) {
      Entry& entry = layout.entries[index];
      touch_lru(*layout.header, layout.entries, index);
      embedding = unpack(copy_from_pages(layout, entry));
      lookup.host = embedding.defined() ? "hit" : "invalid";
    }
  }
  const auto elapsed =
      record_encoder_operation("host_lookup", lookup.host, start);
  trace_encoder_op(trace, "host_lookup", lookup.host, elapsed);
  LOG_IF_EVERY_N(WARNING, std::string_view(lookup.host) == "invalid", 100)
      << "[EncoderCache] op=host_lookup result=invalid";
  if (!embedding.defined() && store_) {
    lookup.store_start = EncoderClock::now();
    auto data = store_->get_blob(store_key(store_namespace_, hash, modality),
                                 max_entry_bytes_,
                                 lookup.store,
                                 trace);
    embedding = unpack(data);
    if (data.defined() && !embedding.defined()) {
      lookup.store = "invalid";
      LOG_EVERY_N(WARNING, 100)
          << "[EncoderCache] op=store_get result=invalid blob="
          << readable_size(data.nbytes());
    }
    lookup.store_us =
        record_encoder_operation("store_get",
                                 lookup.store,
                                 lookup.store_start,
                                 data.defined() ? data.nbytes() : 0);
    trace_encoder_op(trace,
                     "store_get",
                     lookup.store,
                     lookup.store_us,
                     data.defined() ? data.nbytes() : 0);
    VLOG(2) << "[EncoderCache] op=store_get result=" << lookup.store
            << " blob=" << readable_size(data.defined() ? data.nbytes() : 0)
            << " elapsed_us=" << lookup.store_us;
    if (embedding.defined()) {
      publish(hash, modality, data, trace);
    }
  }
  if (info) {
    *info = lookup;
  }
  return embedding;
}

bool EncoderHostCache::publish(const XXH3Key& hash,
                               uint32_t modality,
                               const torch::Tensor& data,
                               proto::EncoderItemTrace* trace) {
  const auto start = EncoderClock::now();
  const char* result = "invalid";
  uint32_t evicted = 0;
  size_t evicted_bytes = 0;
  ScopeGuard report([&] {
    const auto elapsed =
        record_encoder_operation("host_publish", result, start);
    trace_encoder_op(trace, "host_publish", result, elapsed);
    if (evicted > 0) {
      MULTI_COUNTER_ADD(encoder_cache_evictions_total, "host", evicted);
      MULTI_COUNTER_ADD(
          encoder_cache_evicted_bytes_total, "host", evicted_bytes);
    }
  });
  if (!data.defined() || !data.is_cpu() || !data.is_contiguous() ||
      data.nbytes() == 0 || data.nbytes() > max_entry_bytes_) {
    return false;
  }
  const Layout layout =
      make_layout(static_cast<char*>(storage_.data_ptr()), storage_.nbytes());
  const uint32_t page_count =
      static_cast<uint32_t>((data.nbytes() + kPageBytes - 1) / kPageBytes);
  std::lock_guard<std::mutex> lock(mutex_);
  lock_arena(/*acquire=*/true);
  ScopeGuard unlock([this] { lock_arena(/*acquire=*/false); });
  if (layout.buckets[find_bucket(layout, hash, modality)] != kInvalid) {
    result = "exists";
    return false;
  }
  const uint32_t before = layout.header->entry_count;
  const size_t free_before = layout.header->free_page_count;
  const uint32_t index = allocate_entry(layout, page_count);
  evicted = before - layout.header->entry_count;
  const size_t allocated = index == kInvalid ? 0 : page_count;
  evicted_bytes =
      (layout.header->free_page_count + allocated - free_before) * kPageBytes;
  if (index == kInvalid) {
    result = "no_space";
    return false;
  }
  result = "inserted";
  Entry& entry = layout.entries[index];
  entry.hash = hash;
  entry.modality = modality;
  entry.bytes = data.nbytes();
  copy_to_pages(layout, entry, data);
  layout.buckets[find_bucket(layout, hash, modality)] = index;
  append_lru(*layout.header, layout.entries, index);
  ++layout.header->entry_count;
  return true;
}

void EncoderHostCache::insert(const XXH3Key& hash,
                              uint32_t modality,
                              const torch::Tensor& embedding,
                              EncoderClock::time_point* copied,
                              proto::EncoderItemTrace* trace) {
  if (!embedding.defined() || embedding.dim() != 2) {
    MULTI_COUNTER_ADD_2_LABELS(
        encoder_cache_operations_total, "host_publish", "invalid", 1);
    trace_encoder_op(trace, "host_publish", "invalid");
    return;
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
    return;
  }
  const DataHeader header{embedding.size(0), embedding.size(1), dtype};
  auto data = torch::empty({static_cast<int64_t>(bytes + sizeof(header))},
                           torch::kUInt8);
  std::memcpy(data.data_ptr(), &header, sizeof(header));
  const auto start = EncoderClock::now();
  unpack(data).copy_(embedding);
  if (copied) {
    *copied = EncoderClock::now();
  }
  if (!embedding.is_cpu()) {
    const auto elapsed = record_encoder_operation("d2h", "ok", start, bytes);
    trace_encoder_op(trace, "d2h", "ok", elapsed, bytes);
  }
  if (publish(hash, modality, data, trace) && store_) {
    store_->put_blob(store_key(store_namespace_, hash, modality), data, trace);
  }
}

}  // namespace xllm
