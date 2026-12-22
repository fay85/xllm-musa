/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string_view>

#include "observability.pb.h"

// Shared by Engine and the Service checkout. Keep this header independent
// of runtime libraries: only the generated protocol is available in Router.
namespace xllm::encoder_trace_contract {
inline constexpr int kMaxItems = 32;
inline constexpr int kMaxOps = 16;
inline constexpr size_t kMaxItemBytes = 2048;
inline constexpr size_t kMaxSummaryBytes = 32768;

inline bool one_of(std::string_view s,
                   std::initializer_list<std::string_view> allowed) {
  return std::find(allowed.begin(), allowed.end(), s) != allowed.end();
}

inline bool valid_operation(const proto::EncoderOperation& op) {
  if (!op.count() || op.timed_count() > op.count() ||
      op.has_elapsed_us() != (op.timed_count() > 0)) {
    return false;
  }
  const auto& name = op.op();
  const auto& result = op.result();
  if (name == "hbm_lookup" || name == "host_lookup") {
    return one_of(result, {"hit", "miss", "invalid"});
  }
  if (name == "store_get") {
    return one_of(result,
                  {"hit",
                   "miss",
                   "invalid",
                   "disabled",
                   "size_error",
                   "oversized",
                   "register_failed",
                   "read_failed",
                   "short_read"});
  }
  if (name == "store_put") {
    return one_of(
        result, {"inserted", "exists", "disabled", "register_failed", "error"});
  }
  if (name == "hbm_insert" || name == "host_publish") {
    return one_of(result,
                  {"inserted", "exists", "oversized", "invalid", "no_space"});
  }
  if (name == "shape" || name == "consensus") {
    return result == "rejected";
  }
  if (name == "store_registration" || name == "store_deregistration") {
    return result == "error";
  }
  if (name == "delivery_write" || name == "receive") {
    return one_of(result,
                  {"ok", "not_written", "timeout", "cancelled", "error"});
  }
  return one_of(name,
                {"h2d",
                 "d2h",
                 "single_store_ready",
                 "single_cold_ready",
                 "encode_host_batch"}) &&
         result == "ok";
}

inline bool valid_item(const proto::EncoderItemTrace& item) {
  if (!item.has_item_index() || item.ByteSizeLong() > kMaxItemBytes ||
      item.operations_size() > kMaxOps) {
    return false;
  }
  const auto& id = item.producer_id();
  if (!id.empty()) {
    const size_t prefix = id.starts_with("encoder:")  ? 8
                          : id.starts_with("worker:") ? 7
                                                      : 0;
    if (!prefix || prefix == id.size() || id.size() > 64 ||
        id.find_first_not_of("0123456789", prefix) != std::string::npos) {
      return false;
    }
  }
  return one_of(item.modality(),
                {"image", "video", "audio", "embedding", "unknown"}) &&
         one_of(item.embedding_dtype(),
                {"", "Float", "Half", "BFloat16", "Double"}) &&
         one_of(item.reason(),
                {"",
                 "disabled",
                 "audio_in_video",
                 "shape",
                 "consensus",
                 "store_error",
                 "invalid",
                 "provided",
                 "other"}) &&
         std::all_of(item.operations().begin(),
                     item.operations().end(),
                     [](const auto& op) {
                       return op.count() == 1 && valid_operation(op);
                     });
}

inline bool valid_cache(const proto::EncoderCacheTrace& cache) {
  return cache.ByteSizeLong() <= kMaxSummaryBytes &&
         cache.items_size() <= kMaxItems &&
         one_of(cache.partial_reason(),
                {"",
                 "inconsistent",
                 "identity",
                 "budget",
                 "unmapped",
                 "delivery",
                 "missing_report",
                 "unfinished"}) &&
         std::all_of(cache.operations().begin(),
                     cache.operations().end(),
                     valid_operation) &&
         std::all_of(
             cache.items().begin(),
             cache.items().end(),
             [&cache](const auto& item) {
               return valid_item(item) &&
                      (cache.placement() == proto::EncoderCacheTrace::REMOTE ||
                       item.item_index() < cache.input_items());
             });
}

// Enforce the local cap on an upstream snapshot. Discard only the affected
// extension when malformed so trace loss cannot fail inference.
inline void restrict_visit(proto::EngineTraceVisit* visit, uint32_t level) {
  if (visit->timing().has_encoder()) {
    const auto& t = visit->timing().encoder();
    const auto valid = [](double ms) { return std::isfinite(ms) && ms >= 0; };
    if (!level || !valid(t.executor_max_ms()) ||
        !valid(t.embedding_receive_ms()) || !valid(t.embedding_blocked_ms()) ||
        !valid(t.delivery_write_max_ms())) {
      visit->mutable_timing()->clear_encoder();
    }
  }
  if (!visit->has_encoder_cache()) {
    return;
  }
  if (level < 2 || !valid_cache(visit->encoder_cache())) {
    visit->clear_encoder_cache();
    return;
  }
  if (level < 3) {
    auto* cache = visit->mutable_encoder_cache();
    cache->clear_items();
    cache->clear_dropped_items();
  }
}
}  // namespace xllm::encoder_trace_contract
