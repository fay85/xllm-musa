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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace xllm::layer::qwen4_exp {

// The data pointer is borrowed from owner, which must retain its backing
// storage. Rows contain the checkpoint's raw bytes, without dtype conversion.
struct PleCpuEmbeddingShard {
  const void* data = nullptr;
  int64_t rows = 0;
  int64_t row_bytes = 0;
  std::shared_ptr<const void> owner;
};

// One instance belongs to one DecodeState. The constructor caches storage and
// allocates scratch; lookup_batch is not reentrant. The other methods only read
// immutable metadata and use caller-owned buffers.
class PleCpuLookup final {
 public:
  PleCpuLookup(std::vector<PleCpuEmbeddingShard> shards,
               std::vector<int64_t> multipliers,
               std::vector<int64_t> vocab_sizes,
               std::vector<int64_t> offsets,
               int64_t heads_per_ngram,
               int64_t eos_token_id,
               int64_t max_tokens);

  PleCpuLookup(const PleCpuLookup&) = delete;
  PleCpuLookup& operator=(const PleCpuLookup&) = delete;
  PleCpuLookup(PleCpuLookup&&) = default;
  PleCpuLookup& operator=(PleCpuLookup&&) = default;

  // Histories are contiguous [request, ngram_size - 1], oldest token first.
  // Only sum(q_lens) tokens are processed. Graph-padding tails remain
  // untouched. Returns the number of processed tokens. All hot methods avoid
  // allocation.
  int64_t hash_batch(std::span<const int64_t> tokens,
                     std::span<const int64_t> histories,
                     std::span<const int32_t> q_lens,
                     std::span<int64_t> indices) const;

  // Copy rows selected by CPU or device-produced indices through the same path.
  // The output must hold indices.size() * row_bytes() bytes; its tail is
  // ignored.
  void lookup_rows(std::span<const int64_t> indices,
                   std::span<std::byte> output) const;

  int64_t lookup_batch(std::span<const int64_t> tokens,
                       std::span<const int64_t> histories,
                       std::span<const int32_t> q_lens,
                       std::span<std::byte> output);

  int64_t num_heads() const {
    return static_cast<int64_t>(vocab_sizes_.size());
  }
  int64_t history_length() const {
    return static_cast<int64_t>(multipliers_.size()) - 1;
  }
  int64_t row_bytes() const { return row_bytes_; }

 private:
  struct CachedShard {
    const std::byte* data = nullptr;
    int64_t begin = 0;
    int64_t end = 0;
    std::shared_ptr<const void> owner;
  };

  std::vector<CachedShard> shards_;
  std::vector<int64_t> multipliers_;
  std::vector<int64_t> vocab_sizes_;
  std::vector<int64_t> offsets_;
  std::vector<int64_t> indices_;
  int64_t heads_per_ngram_ = 0;
  int64_t eos_token_id_ = 0;
  int64_t row_bytes_ = 0;
  int64_t total_rows_ = 0;
  int64_t regular_shard_rows_ = 0;
};

}  // namespace xllm::layer::qwen4_exp
