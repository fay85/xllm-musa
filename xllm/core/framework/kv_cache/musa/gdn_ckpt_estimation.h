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

#include <cstdint>
#include <string>

#include "framework/kv_cache/kv_cache_capacity.h"
#include "framework/kv_cache/kv_cache_estimation.h"

namespace xllm {

class ModelArgs;

namespace musa {

bool is_gdn_int8_checkpoint_enabled(bool enable_prefix_cache,
                                    InstanceRole instance_role,
                                    bool is_draft_engine,
                                    bool has_linear_attention,
                                    bool has_kpool_tail);

int64_t resolve_gdn_int8_ckpt_slots(bool enable_prefix_cache,
                                    InstanceRole instance_role,
                                    bool is_draft_engine,
                                    bool has_linear_attention,
                                    bool has_kpool_tail,
                                    int64_t max_linear_state_cache_slots);

int64_t resolve_gdn_active_slots(int64_t max_seqs_per_batch);

bool try_init_gdn_int8_checkpoint_counts(const ModelArgs& model_args,
                                         const KVCacheEstimateOptions& options,
                                         int64_t total_state_bytes,
                                         int64_t full_cache_block_size_in_bytes,
                                         KVCacheCapacity* kv_cache_cap);

uint32_t resolve_gdn_int8_ckpt_slots_for_pool(
    bool enable_prefix_cache,
    InstanceRole instance_role,
    bool is_draft_engine,
    int64_t max_linear_slots,
    uint32_t linear_blocks,
    const std::string& kv_cache_dtype);

}  // namespace musa
}  // namespace xllm
