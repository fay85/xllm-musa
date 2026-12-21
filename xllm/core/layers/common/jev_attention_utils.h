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

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "layers/common/attention_metadata.h"

namespace xllm::layer::detail {

// JEV bidirectional prompt attention requires every request to run as a
// complete full prefill: it must start at position zero, write the KV cache,
// and have q_len == kv_len per request. query_cu_seq_lens / kv_cu_seq_lens may
// or may not carry a leading zero; both layouts are normalized internally.
template <typename LengthT>
inline std::optional<std::string> validate_jev_full_prefill(
    const AttentionMetadata& metadata,
    int64_t num_tokens,
    const std::vector<LengthT>& query_cu_seq_lens,
    const std::vector<LengthT>& kv_cu_seq_lens) {
  if (!metadata.is_prefill || metadata.is_chunked_prefill ||
      metadata.is_mixed || metadata.is_dummy ||
      metadata.expanded_decode.block_table.defined() ||
      metadata.prefill_without_cache) {
    return "JEV native attention requires a pure full prefill with KV caching";
  }
  const bool query_has_leading_zero =
      !query_cu_seq_lens.empty() && query_cu_seq_lens.front() == 0;
  const bool kv_has_leading_zero =
      !kv_cu_seq_lens.empty() && kv_cu_seq_lens.front() == 0;
  const size_t query_offset = query_has_leading_zero ? 1 : 0;
  const size_t kv_offset = kv_has_leading_zero ? 1 : 0;
  const size_t num_sequences = kv_cu_seq_lens.size() - kv_offset;
  if (num_sequences == 0 ||
      query_cu_seq_lens.size() - query_offset != num_sequences) {
    return "JEV native attention requires host cumulative query and KV lengths";
  }
  int64_t previous = 0;
  for (size_t index = 0; index < num_sequences; ++index) {
    const int64_t query_end =
        static_cast<int64_t>(query_cu_seq_lens[index + query_offset]);
    const int64_t kv_end =
        static_cast<int64_t>(kv_cu_seq_lens[index + kv_offset]);
    if (query_end <= previous || query_end != kv_end) {
      return "JEV native attention requires q_len == kv_len from position zero";
    }
    previous = query_end;
  }
  if (previous != num_tokens) {
    return "JEV native attention requires the complete prompt tokens";
  }
  return std::nullopt;
}

}  // namespace xllm::layer::detail
