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

#include <torch/torch.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/util/hash_util.h"

namespace xllm {
namespace proto {
class EncoderItemTrace;
}

class HostCacheSharedArena;
class MooncakeStoreBackend;
struct MooncakeStoreBackendConfig;

// A node-local page-based LRU of immutable, variable-size embedding records.
// The index, page metadata and payload share one page-aligned arena.
class EncoderHostCache final {
 public:
  struct WriteBackLimits {
    size_t d2h_queue_max_bytes = 512ULL * 1024 * 1024;
    size_t d2h_queue_max_items = 8;
    size_t store_queue_max_bytes = 256ULL * 1024 * 1024;
    size_t store_queue_max_items = 8;
  };

  EncoderHostCache(std::string instance_key,
                   std::string store_namespace,
                   int32_t local_rank,
                   int32_t local_world_size,
                   size_t bytes,
                   std::optional<WriteBackLimits> write_limits = std::nullopt);
  ~EncoderHostCache();

  static size_t min_bytes();
  bool init_store(const MooncakeStoreBackendConfig& config);
  void attach_store(MooncakeStoreBackend* store);
  void report_capacity(int32_t rank, bool owner, const std::string& protocol);
  bool store_enabled() const { return store_ != nullptr; }
  bool store_io_enabled() const { return store_registration_ != nullptr; }
  struct LookupInfo {
    const char* host = "skipped";
    const char* store = "skipped";
    int64_t store_us = 0;
    std::chrono::steady_clock::time_point store_start;
  };
  struct Item {
    XXH3Key hash;
    uint32_t modality;
    proto::EncoderItemTrace* trace = nullptr;
    torch::Tensor embedding;
    LookupInfo* info = nullptr;
    std::chrono::steady_clock::time_point* copied = nullptr;
  };
  // Read-only, flat slices in embedding order. References pin the Host
  // pages until the last consumer (including an in-flight H2D) releases them.
  struct PageView {
    int64_t rows = 0;
    int64_t cols = 0;
    std::vector<torch::Tensor> ranges;
    torch::Tensor materialize() const;
  };
  // Requires one entry per (hash, modality).
  std::vector<PageView> lookup_unique(std::span<Item> items, bool read_store);
  void insert_batch(std::span<const Item> items,
                    const torch::Device* device,
                    std::optional<std::chrono::steady_clock::time_point>
                        cold_start = std::nullopt);
  void flush();
  torch::Tensor lookup(const XXH3Key& hash,
                       uint32_t modality,
                       LookupInfo* info = nullptr,
                       proto::EncoderItemTrace* trace = nullptr);
  void insert(const XXH3Key& hash,
              uint32_t modality,
              const torch::Tensor& embedding,
              std::chrono::steady_clock::time_point* copied = nullptr,
              proto::EncoderItemTrace* trace = nullptr);

 private:
  PageView lookup_host(const XXH3Key& hash,
                       uint32_t modality,
                       LookupInfo& lookup,
                       proto::EncoderItemTrace* trace);
  struct StorePutTask {
    uint32_t index;
    uint64_t generation;
    size_t total_bytes;
    torch::Device device = torch::kCPU;
    proto::EncoderItemTrace* trace = nullptr;
  };
  void write_store(std::span<const StorePutTask> tasks);
  std::optional<StorePutTask> stage(
      const Item& item,
      const torch::Device* device,
      std::optional<std::chrono::steady_clock::time_point> cold_start);
  void lock_arena(bool acquire) const;
  std::optional<StorePutTask> publish(const XXH3Key& hash,
                                      uint32_t modality,
                                      const torch::Tensor& data,
                                      proto::EncoderItemTrace* trace = nullptr);

  std::string store_namespace_;
  std::shared_ptr<HostCacheSharedArena> arena_;
  torch::Tensor storage_;
  size_t max_entry_bytes_ = 0;
  std::shared_ptr<const void> store_registration_;
  std::unique_ptr<MooncakeStoreBackend> owned_store_;
  MooncakeStoreBackend* store_ = nullptr;
  std::mutex mutex_;
  class Occupancy;
  std::unique_ptr<Occupancy> occupancy_;
  class WriteBackPipeline;
  std::unique_ptr<WriteBackPipeline> write_back_;
};

}  // namespace xllm
