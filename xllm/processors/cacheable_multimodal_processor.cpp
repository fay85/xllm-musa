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

#include "processors/cacheable_multimodal_processor.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/metrics.h"
#include "core/framework/multimodal/mm_input.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/util/hash_util.h"
#include "core/util/scope_guard.h"
#include "core/util/timer.h"

namespace xllm {
CacheableMultimodalProcessor::CacheableMultimodalProcessor(
    std::unique_ptr<MultimodalProcessorBase> inner,
    int64_t max_cache_items)
    : MultimodalProcessorBase(/*tokenizer=*/nullptr),
      inner_(std::move(inner)),
      cache_(std::make_unique<ProcessorCache>(max_cache_items)) {
  CHECK(inner_ != nullptr);
}

bool CacheableMultimodalProcessor::process_prompt(
    std::string& prompt,
    MMData& mm_data,
    std::vector<int32_t>& token_ids,
    std::optional<double>* encode_ms) {
  return inner_->process_prompt(prompt, mm_data, token_ids, encode_ms);
}

bool CacheableMultimodalProcessor::bind_prompt_tokens(
    const std::vector<int32_t>& token_ids,
    MMData& mm_data) const {
  return inner_->bind_prompt_tokens(token_ids, mm_data);
}

void CacheableMultimodalProcessor::prewarm_prompt_segments(
    const std::string& prompt) const {
  inner_->prewarm_prompt_segments(prompt);
}

bool CacheableMultimodalProcessor::lookup_processed(const XXH3Key& key,
                                                    MMData& data) const {
  std::optional<MMDataItem> cached = cache_->lookup(key);
  MULTI_COUNTER_ADD_2_LABELS(
      mm_cache_lookups_total, "processor", cached ? "hit" : "miss", 1);
  if (!cached.has_value()) {
    return false;
  }
  const uint32_t type = cached->modalities();
  MMItemVec items;
  items.reserve(1);
  items.emplace_back(std::move(cached.value()));
  data.set(type, std::move(items));
  return true;
}

bool CacheableMultimodalProcessor::process_multimodal(const MMInput& inputs,
                                                      MMData& data) const {
  ProcessorCacheLookupVisitor cache_lookup_visitor(*cache_, inputs.size());
  CHECK(inputs.foreach (cache_lookup_visitor));

  MMItemVec miss_items;
  if (!process_misses(cache_lookup_visitor.miss_inputs_, miss_items)) {
    return false;
  }

  assemble(cache_lookup_visitor.cache_hits_, std::move(miss_items), data);
  return true;
}

bool CacheableMultimodalProcessor::process_misses(
    const std::vector<MMInputItem>& miss_inputs,
    MMItemVec& miss_items) const {
  if (miss_inputs.empty()) {
    return true;
  }

  MMInput inputs;
  inputs.insert(miss_inputs);
  MMData miss_data;
  if (!inner_->process_multimodal(inputs, miss_data)) {
    return false;
  }
  CHECK_EQ(miss_data.items<MMItemVec>().size(), miss_inputs.size())
      << "Multimodal processor returned mismatched item count.";
  ProcessorCacheInsertVisitor insert(*cache_);
  CHECK(miss_data.foreach (insert));
  miss_items = std::move(miss_data.items<MMItemVec>());
  return true;
}

void CacheableMultimodalProcessor::assemble(
    std::vector<std::optional<MMDataItem>>& cache_hits,
    MMItemVec miss_items,
    MMData& data) const {
  uint32_t full_type = MMType::NONE;
  MMItemVec full_items;
  full_items.reserve(cache_hits.size());

  size_t miss_index = 0;
  for (std::optional<MMDataItem>& cache_hit : cache_hits) {
    if (cache_hit.has_value()) {
      MMDataItem& item = cache_hit.value();
      full_type |= item.modalities();
      full_items.emplace_back(std::move(item));
      continue;
    }

    MMDataItem& produced = miss_items[miss_index++];
    full_type |= produced.modalities();
    full_items.emplace_back(std::move(produced));
  }
  CHECK_EQ(miss_index, miss_items.size());

  data.set(full_type, std::move(full_items));
}

Status CacheableMultimodalProcessor::process_mm_input(
    const std::vector<Message>& messages,
    BinaryPayload payload,
    MMData& out,
    const MMItemVec* prepared) const {
  using Action = MMInputTransfer::Action;
  std::vector<std::optional<MMDataItem>> slots;
  std::vector<Action> actions;
  std::vector<MMType> expected_types;
  std::vector<bool> cache_checked;
  std::unordered_map<std::string_view, MMType> seen_uuid_types;

  // Probe once before transfer for UUIDs and prepared media. An inline
  // source is bound to the request. A URL hit still needs a byte check.
  for (const Message& message : messages) {
    const auto* mmc = std::get_if<MMContentVec>(&message.content);
    if (mmc == nullptr) {
      continue;
    }
    for (const MMContent& content : *mmc) {
      if (content.type == "text") {
        continue;
      }
      const MMType expected_type = raw_content_type_to_mm_type(content.type);
      expected_types.push_back(expected_type);
      if (prepared) {
        const size_t i = slots.size();
        if (i >= prepared->size() || content.uuid ||
            expected_type == MMType::NONE ||
            (*prepared)[i].type() != expected_type) {
          return {StatusCode::INVALID_ARGUMENT,
                  "Prepared media/source mismatch"};
        }
        const auto& key = (*prepared)[i].state().schedule_data().key;
        auto hit = cache_->lookup(key);
        if (hit && (hit->type() != expected_type ||
                    hit->state().schedule_data().key != key)) {
          hit.reset();
        }
        MULTI_COUNTER_ADD_2_LABELS(
            mm_cache_lookups_total, "processor", hit ? "hit" : "miss", 1);
        cache_checked.emplace_back(true);
        if (hit) {
          actions.push_back(is_inline_media(content) ? Action::SKIP
                                                     : Action::LOAD_ONLY);
          slots.emplace_back(std::move(hit));
          continue;
        }
      } else if (expected_type != MMType::NONE && content.uuid.has_value()) {
        const auto [it, inserted] =
            seen_uuid_types.emplace(content.uuid.value(), expected_type);
        if (!inserted && it->second != expected_type) {
          LOG(ERROR) << "Multimodal input uuid reused with different "
                        "modalities in one request.";
          return {StatusCode::INVALID_ARGUMENT,
                  "Multimodal input uuid cannot be reused across different "
                  "modalities."};
        }
        std::optional<MMDataItem> hit =
            cache_->lookup(hash_string(content.uuid.value()));
        MULTI_COUNTER_ADD_2_LABELS(mm_cache_lookups_total,
                                   "processor",
                                   hit.has_value() ? "hit" : "miss",
                                   1);
        cache_checked.emplace_back(true);
        if (hit.has_value()) {
          if (hit->type() != expected_type) {
            LOG(ERROR) << "Multimodal input uuid matched cached item with "
                          "different modality.";
            return {StatusCode::INVALID_ARGUMENT,
                    "Multimodal input uuid was cached with a different "
                    "modality."};
          }
          slots.emplace_back(std::move(hit.value()));
          actions.push_back(Action::SKIP);
          continue;
        }
      } else {
        cache_checked.emplace_back(false);
      }
      slots.emplace_back(std::nullopt);
      actions.push_back(Action::DECODE);
    }
  }

  if (prepared && slots.size() != prepared->size()) {
    return {StatusCode::INVALID_ARGUMENT, "Prepared media count changed"};
  }
  MMInput inputs(std::move(payload));
  std::vector<uint8_t> early_checked(slots.size(), 0);
  MMInputTransfer::EarlyCacheHitFn early_cache_hit;
  const bool any_decode =
      std::any_of(actions.begin(), actions.end(), [](Action action) {
        return action == Action::DECODE;
      });
  if (any_decode) {
    early_cache_hit = [&](size_t idx, const XXH3Key& key) -> bool {
      if (cache_checked[idx] || actions[idx] != Action::DECODE ||
          expected_types[idx] == MMType::NONE) {
        return false;
      }
      early_checked[idx] = 1;
      std::optional<MMDataItem> hit = cache_->lookup(key);
      if (hit.has_value() && hit->type() != expected_types[idx]) {
        hit.reset();
      }
      MULTI_COUNTER_ADD_2_LABELS(mm_cache_lookups_total,
                                 "processor",
                                 hit.has_value() ? "hit" : "miss",
                                 1);
      if (hit.has_value()) {
        slots[idx] = std::move(hit.value());
        return true;
      }
      return false;
    };
  }
  Status transfer_status =
      transfer_mm_input(messages, inputs, &actions, early_cache_hit);
  if (!transfer_status.ok() || slots.empty()) {
    return transfer_status;
  }

  Timer processor_timer;
  bool success = false;
  ScopeGuard metrics_guard(
      [&] { record_processor_metrics(processor_timer, success); });

  const int32_t item_count = static_cast<int32_t>(slots.size());
  if (!inputs.empty()) {
    std::vector<MMInputItem>& items = inputs.mutable_items();
    CHECK_EQ(items.size(), slots.size());
    std::vector<int32_t> to_process;
    to_process.reserve(item_count);

    for (int32_t i = 0; i < item_count; ++i) {
      if (prepared && actions[i] != Action::SKIP &&
          items[i].hash_key != (*prepared)[i].state().schedule_data().key) {
        return {StatusCode::INVALID_ARGUMENT, "Prepared media content changed"};
      }
      if (slots[i].has_value()) {
        continue;
      }
      MMInputItem& item = items[i];
      if (!cache_checked[i] && !early_checked[i] && !item.is_embedding() &&
          item.hash_key.has_value()) {
        std::optional<MMDataItem> hit = cache_->lookup(item.hash_key.value());
        if (hit.has_value() && expected_types[i] != MMType::NONE &&
            hit->type() != expected_types[i]) {
          hit.reset();
        }
        MULTI_COUNTER_ADD_2_LABELS(mm_cache_lookups_total,
                                   "processor",
                                   hit.has_value() ? "hit" : "miss",
                                   1);
        if (hit.has_value()) {
          slots[i] = std::move(hit.value());
          continue;
        }
      }
      to_process.emplace_back(i);
    }

    if (!to_process.empty()) {
      MMInput pending;
      pending.reserve(to_process.size());
      for (int32_t i : to_process) {
        pending.insert(std::move(items[i]));
      }
      MMData produced;
      if (!inner_->process_multimodal(pending, produced)) {
        return {StatusCode::INVALID_ARGUMENT,
                "Failed to process multimodal input."};
      }
      MMItemVec& produced_items = produced.items<MMItemVec>();
      if (produced_items.size() != to_process.size()) {
        return {StatusCode::INVALID_ARGUMENT,
                "Multimodal processor item count changed"};
      }
      ProcessorCacheInsertVisitor insert(*cache_);
      CHECK(produced.foreach (insert));
      for (size_t k = 0; k < to_process.size(); ++k) {
        slots[to_process[k]] = std::move(produced_items[k]);
      }
    }
  }

  uint32_t full_type = MMType::NONE;
  MMItemVec out_items;
  out_items.reserve(item_count);
  for (std::optional<MMDataItem>& slot : slots) {
    if (prepared) {
      const size_t i = out_items.size();
      if (actions[i] == Action::DECODE) {
        VLOG(2) << "Prepared media cache source=compute item=" << i;
      } else {
        VLOG(2) << "Prepared media cache source=local item=" << i
                << " transfer="
                << (actions[i] == Action::SKIP ? "skip" : "verify");
      }
    }
    full_type |= slot->modalities();
    out_items.emplace_back(std::move(*slot));
  }
  out = MMData(full_type, std::move(out_items));
  success = true;
  return {};
}

}  // namespace xllm
