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
#include <string>
#include <unordered_map>
#include <vector>

#include "core/framework/speculative/embedding_cache.h"

namespace xllm {

// Embedding id -> request id of a sequence whose target context this worker
// cleared because the sequence failed json_object validation.
//
// Under schedule overlap the batch for the next step is built before that
// failure reaches the scheduler, so the failed row can be dispatched once more
// with no cached target state. Faking the state is not an option (an empty
// replay span trips the replay builder's own assertions), so the worker records
// the excuse here and every decode-state consumer asks this module whether a
// missing state is expected instead of aborting the rank.
//
// The request id is part of the key so a recycled embedding id that already
// belongs to a different request cannot borrow the excuse. An empty stored
// request id means the producer did not carry one, in which case the id alone
// decides.
using ClearedTargetContexts = std::unordered_map<int32_t, std::string>;

// True when a missing (invalid) state for this row is expected rather than an
// inconsistency. The caller is responsible for checking `DecodeState::valid`.
bool is_expected_missing_row(int32_t embedding_id,
                             const std::string& request_id,
                             const ClearedTargetContexts& cleared);

// Per-row mask of the rows accepted by `is_expected_missing_row`, indexed like
// `states`. Empty when nothing is excused, so callers of the replay builders
// can pass a null pointer for the common case.
std::vector<uint8_t> expected_missing_rows(
    const std::vector<EmbeddingCache::DecodeState>& states,
    const std::vector<std::string>& request_ids,
    const std::vector<int32_t>& embedding_ids,
    const ClearedTargetContexts& cleared);

}  // namespace xllm
