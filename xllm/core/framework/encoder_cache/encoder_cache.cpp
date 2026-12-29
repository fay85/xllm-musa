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

#include "framework/encoder_cache/encoder_cache.h"

#include <glog/logging.h>

#include <utility>

#include "core/framework/observability/encoder_trace.h"

namespace xllm {

EncoderCache::EncoderCache(int64_t max_size, bool account_live)
    : account_live_(account_live), max_size_(max_size) {
  CHECK_GE(max_size, 0) << "EncoderCache max_size must be non-negative";
}

std::optional<torch::Tensor> EncoderCache::lookup(const XXH3Key& hash,
                                                  uint32_t modality) {
  EntryMap::iterator it = entries_.find({hash, modality});
  if (it == entries_.end()) {
    return std::nullopt;
  }

  touch(it);
  return it->second.tensor;
}

std::optional<torch::Tensor> EncoderCache::insert_read_only(
    const XXH3Key& hash,
    torch::Tensor embedding,
    uint32_t modality,
    proto::EncoderItemTrace* trace) {
  const Key key{hash, modality};
  if (!embedding.defined() || embedding.numel() == 0) {
    return std::nullopt;
  }
  EntryMap::iterator it = entries_.find(key);
  if (it != entries_.end()) {
    // A rejected cache hit must not replace the freshly encoded result.
    if (it->second.tensor.sizes() != embedding.sizes() ||
        it->second.tensor.scalar_type() != embedding.scalar_type()) {
      return std::nullopt;
    }
    touch(it);
    ++stats_.existing;
    trace_encoder_op(trace, "hbm_insert", "exists");
    return it->second.tensor;
  }

  const int64_t size = static_cast<int64_t>(embedding.nbytes());
  if (size > max_size_) {
    ++stats_.oversized;
    trace_encoder_op(trace, "hbm_insert", "oversized");
    return std::nullopt;
  }

  evict_until_fit(size);
  if (size > max_size_ - current_size_) {
    ++stats_.no_space;
    trace_encoder_op(trace, "hbm_insert", "no_space");
    return std::nullopt;
  }
  const bool share_storage = embedding.is_contiguous() &&
                             embedding.storage_offset() == 0 &&
                             embedding.storage().nbytes() == embedding.nbytes();
  torch::Tensor owned =
      share_storage ? std::move(embedding)
                    : embedding.detach().clone(torch::MemoryFormat::Contiguous);

  lru_keys_.push_back(key);
  entries_.emplace(key, Entry{owned, size, std::prev(lru_keys_.end())});
  ++stats_.inserted;
  trace_encoder_op(trace, "hbm_insert", "inserted");
  current_size_ += size;
  return owned;
}

void EncoderCache::touch(EntryMap::iterator it) {
  lru_keys_.splice(lru_keys_.end(), lru_keys_, it->second.lru_it);
}

void EncoderCache::evict_until_fit(int64_t size) {
  auto oldest = lru_keys_.begin();
  while (oldest != lru_keys_.end() && size > max_size_ - current_size_) {
    auto it = entries_.find(*oldest++);
    const auto& [tensor, bytes, lru_it] = it->second;
    if (account_live_ &&
        (tensor.use_count() > 1 || tensor.storage().use_count() > 1)) {
      continue;
    }
    ++stats_.evicted;
    stats_.evicted_bytes += bytes;
    current_size_ -= bytes;
    lru_keys_.erase(lru_it);
    entries_.erase(it);
  }
}

MMSideOutputCache::MMSideOutputCache(int64_t max_size) : max_size_(max_size) {
  CHECK_GE(max_size, 0) << "MMSideOutputCache max_size must be non-negative";
}

std::optional<MMSideOutputCache::SideOutput> MMSideOutputCache::lookup(
    const XXH3Key& key) {
  auto it = entries_.find(key);
  if (it == entries_.end()) {
    return std::nullopt;
  }
  lru_keys_.splice(lru_keys_.end(), lru_keys_, it->second.lru_it);
  return it->second.output;
}

void MMSideOutputCache::insert(const XXH3Key& key,
                               torch::Tensor ids,
                               torch::Tensor conf) {
  // Empty but defined IDs are valid for all-blank CTC output.
  if (!ids.defined() || !conf.defined() || max_size_ == 0) {
    return;
  }
  if (entries_.find(key) != entries_.end()) {
    return;
  }

  int64_t size = static_cast<int64_t>(ids.nbytes() + conf.nbytes());
  if (size > max_size_) {
    return;
  }
  // Own the tensors even when the incoming tensors are already on CPU.
  ids =
      ids.device().is_cpu() ? ids.contiguous().clone() : ids.cpu().contiguous();
  conf = conf.device().is_cpu() ? conf.contiguous().clone()
                                : conf.cpu().contiguous();
  while (!lru_keys_.empty() && current_size_ + size > max_size_) {
    auto it = entries_.find(lru_keys_.front());
    CHECK(it != entries_.end());
    current_size_ -= it->second.size;
    entries_.erase(it);
    lru_keys_.pop_front();
  }
  lru_keys_.push_back(key);
  entries_.emplace(key,
                   Entry{SideOutput{std::move(ids), std::move(conf)},
                         size,
                         std::prev(lru_keys_.end())});
  current_size_ += size;
}

void MMSideOutputCache::clear() {
  entries_.clear();
  lru_keys_.clear();
  current_size_ = 0;
}

}  // namespace xllm
