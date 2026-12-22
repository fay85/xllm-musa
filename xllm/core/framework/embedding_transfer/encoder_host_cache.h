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
#include <memory>
#include <mutex>
#include <string>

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
  EncoderHostCache(std::string instance_key,
                   std::string store_namespace,
                   int32_t local_rank,
                   int32_t local_world_size,
                   size_t bytes);
  ~EncoderHostCache();

  static size_t min_bytes();
  bool init_store(const MooncakeStoreBackendConfig& config);
  void attach_store(MooncakeStoreBackend* store) { store_ = store; }
  void report_capacity(int32_t rank,
                       size_t contributed_bytes,
                       bool owner,
                       const std::string& protocol);
  bool store_enabled() const { return store_ != nullptr; }
  bool store_io_enabled() const;
  struct LookupInfo {
    const char* host = "skipped";
    const char* store = "skipped";
    int64_t store_us = 0;
    std::chrono::steady_clock::time_point store_start;
  };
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
  void lock_arena(bool acquire) const;
  bool publish(const XXH3Key& hash,
               uint32_t modality,
               const torch::Tensor& data,
               proto::EncoderItemTrace* trace = nullptr);

  std::string store_namespace_;
  std::unique_ptr<HostCacheSharedArena> arena_;
  torch::Tensor storage_;
  size_t max_entry_bytes_;
  std::unique_ptr<MooncakeStoreBackend> owned_store_;
  MooncakeStoreBackend* store_ = nullptr;
  std::mutex mutex_;
  class Occupancy;
  std::unique_ptr<Occupancy> occupancy_;
};

}  // namespace xllm
