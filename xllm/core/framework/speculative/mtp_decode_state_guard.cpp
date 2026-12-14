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

#include "core/framework/speculative/mtp_decode_state_guard.h"

#include <glog/logging.h>

namespace xllm {

bool is_expected_missing_row(int32_t embedding_id,
                             const std::string& request_id,
                             const ClearedTargetContexts& cleared) {
  const auto it = cleared.find(embedding_id);
  if (it == cleared.end()) {
    return false;
  }
  return it->second.empty() || it->second == request_id;
}

std::vector<uint8_t> expected_missing_rows(
    const std::vector<EmbeddingCache::DecodeState>& states,
    const std::vector<std::string>& request_ids,
    const std::vector<int32_t>& embedding_ids,
    const ClearedTargetContexts& cleared) {
  std::vector<uint8_t> rows;
  if (cleared.empty()) {
    return rows;
  }
  CHECK_EQ(embedding_ids.size(), states.size())
      << "decode embedding/state count mismatch";
  CHECK(request_ids.empty() || request_ids.size() == states.size())
      << "decode request/state count mismatch";
  if (request_ids.size() != states.size()) {
    // Without request ids the excuse cannot be keyed precisely; excusing by id
    // alone could hide a different request's real inconsistency.
    return rows;
  }
  for (size_t i = 0; i < states.size(); ++i) {
    if (states[i].valid) {
      continue;
    }
    if (is_expected_missing_row(embedding_ids[i], request_ids[i], cleared)) {
      if (rows.empty()) {
        rows.assign(states.size(), static_cast<uint8_t>(0));
      }
      rows[i] = 1;
    }
  }
  return rows;
}

}  // namespace xllm
