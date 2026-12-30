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

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <vector>

#include "common/types.h"
#include "framework/kv_cache/cache_layout_types.h"
#include "framework/kv_cache/cache_tensor_allocation_spec.h"
#include "framework/kv_cache/kv_cache_capacity.h"
#include "framework/kv_cache/layerwise_split_layout.h"

namespace xllm {

class ModelArgs;

inline constexpr int64_t kDecodeDsaSelectionTokens = 2176;

struct KVCacheEstimateOptions {
  KPoolCacheLayout kpool_layout = default_kpool_layout();
  torch::ScalarType dtype = torch::kBFloat16;
  std::string kv_cache_dtype = "auto";
  std::string indexer_cache_dtype = "auto";
  int64_t cache_size_in_bytes = 0;
  int64_t block_size = 0;
  int64_t world_size = 1;
  int64_t n_local_kv_heads = 0;
  int64_t n_local_linear_k_heads = 0;
  int64_t n_local_linear_v_heads = 0;
  int64_t max_seqs_per_batch = 0;
  int64_t max_concurrent_requests = 0;
  int64_t num_speculative_tokens = 0;
  int64_t max_tokens_per_batch = 0;
  int64_t max_tokens_per_chunk_for_prefill = 0;
  int64_t max_linear_state_cache_slots = 0;
  bool is_draft_engine = false;
  bool enable_prefix_cache = false;
  int32_t kv_split_size = 1;
  int32_t layerwise_split_size = 1;
  int32_t prefill_layerwise_reuse_window = 0;
  int64_t prefill_layerwise_host_memory_bytes = 0;
  int64_t prefill_layerwise_ranks_per_pool = 1;
  bool enable_chunked_prefill = true;
  bool enable_schedule_overlap = true;
  bool enable_disagg_pd = false;
  InstanceRole instance_role = InstanceRole::DEFAULT;
  // DP size used to bound the per-group prefill burst when
  // enable_dp_fair_token_budget caps each DP group at
  // max_tokens_per_batch / dp_size tokens per scheduling round.
  int64_t dp_size = 1;
  bool enable_dp_fair_token_budget = false;
  int64_t min_swa_blocks = 0;
  const ModelArgs* draft_model_args = nullptr;
  const KVCacheEstimateOptions* draft_options = nullptr;
};

struct Dsv4KVCacheEstimateCost {
  int64_t swa_count = 0;
  int64_t block_size = 0;
  int64_t swa_bytes_per_block = 0;
  int64_t constant_swa_bytes = 0;
  int64_t token_unit_bytes = 0;
};

struct SharedKPoolPlan {
  KVCacheCapacity target;
  KVCacheCapacity draft;
};

// Model-declared geometry shared by capacity estimation and worker allocation.
// PLE is replicated regardless of attention TP/CP widths.
std::vector<RequestStateSpec> model_request_state_specs(
    const ModelArgs& args,
    torch::ScalarType dtype,
    int64_t speculative_tokens);

int64_t count_swa_layers(const ModelArgs& args);

void init_glm5_next_counts(const ModelArgs& args,
                           const KVCacheEstimateOptions& options,
                           KVCacheCapacity& target,
                           KVCacheCapacity& draft);

std::vector<bool> resolve_indexer_cache_enabled_layers(
    const ModelArgs& model_args,
    int64_t num_cache_layers);

// Linear-attention layers stay owned on every rank. Full-attention layers
// follow LayerwiseSplitLayout.
std::vector<bool> build_layer_cache_owned(const ModelArgs& model_args,
                                          const LayerwiseSplitLayout& layout,
                                          int64_t num_layers);

// Common block count across a layerwise split group. Each rank pays for the
// layers it owns plus one shared scratch layer of the same per-block cost, so
// the group settles on the smallest count any rank can afford.
int64_t estimate_layerwise_split_block_count(
    const ModelArgs& model_args,
    int32_t layerwise_split_size,
    const KVCacheCapacity& kv_cache_cap,
    int64_t available_bytes,
    int64_t additional_block_bytes);

KVCacheCapacity estimate_kv_cache_capacity(
    const ModelArgs& model_args,
    const KVCacheEstimateOptions& options);

// Per-pool Host KV budget derived from a per-node Host budget cap.
struct NodeHostPoolBudget {
  int64_t local_pools = 1;
  int64_t ranks_per_pool = 1;
  int64_t per_pool_bytes = 0;
};

NodeHostPoolBudget resolve_node_host_pool_budget(int64_t node_budget_bytes,
                                                 int64_t local_world_size,
                                                 int64_t world_size,
                                                 int64_t dp_size,
                                                 int32_t kv_split_size,
                                                 bool share_within_group);

void apply_decode_dsa_host_budget(KVCacheCapacity& capacity,
                                  int64_t host_budget_bytes,
                                  int64_t selection_rows);

// Per-kind physical buffer assignment for uniform or hybrid (linear + full)
// prefill layerwise offloading.
struct PrefillLayerwiseLayout {
  std::vector<char> layer_is_linear;
  std::vector<int64_t> buffer_index;
  std::vector<int64_t> previous_owner_layer;
  std::vector<int64_t> shared_layer_ordinal;
  std::vector<char> full_slot_has_index;
  int64_t physical_full_buffers = 0;
  int64_t physical_linear_buffers = 0;
  int64_t physical_index_buffers = 0;
};

PrefillLayerwiseLayout build_prefill_layerwise_layout(
    int64_t layers,
    int32_t reuse_window,
    bool enable_linear_attention,
    int64_t full_attention_interval,
    const std::vector<std::string>& layer_types,
    bool has_index_cache,
    const std::vector<bool>& indexer_layer_mask);

// Device bytes per logical block across the paged KV buffers. Index tensors are
// allocated only for full-attention physical buffers whose mapped layers
// include an indexer layer.
int64_t prefill_layerwise_device_block_size_in_bytes(
    const ModelArgs& model_args,
    const KVCacheCapacity& kv_cache_cap,
    int32_t reuse_window);

// Device request-state bytes per slot reserved by prefill layerwise physical
// linear buffers and kPool tail buffers.
int64_t prefill_layerwise_device_state_size_in_bytes(
    const ModelArgs& model_args,
    const KVCacheCapacity& kv_cache_cap,
    int32_t reuse_window);

struct PrefillLayerwiseSpecPlan {
  int64_t n_blocks = 0;
  // Device bytes the joint target/draft allocation actually occupies: the
  // target linear-state reserve plus n_blocks of the combined block. Callers
  // write it back to both capacities so the returned budgets match n_blocks,
  // matching the ordinary speculative and plan_shared_kpool conventions.
  int64_t budget_bytes = 0;
};

// Target blocks affordable by the layerwise Device slots while a co-located
// speculative draft keeps its ordinary full cache. The target capacity has
// already applied its Host budget and its own Device-slot limit, so the result
// is additionally capped by those.
PrefillLayerwiseSpecPlan prefill_layerwise_blocks_with_draft(
    const ModelArgs& target_model_args,
    const KVCacheCapacity& target_capacity,
    const KVCacheCapacity& draft_capacity,
    int32_t reuse_window,
    int32_t draft_replicated_block_pages,
    bool draft_body_uses_tp1,
    bool draft_manages_own_kv_shape);

// Aligns a co-located KPool draft's request-state slot count and tail length
// with the target's KVCacheCapacity before joint block budgeting.
void sync_kpool_draft_state_capacity(const KVCacheCapacity& target_cap,
                                     KVCacheCapacity& draft_cap,
                                     const ModelArgs& draft_args);

// Co-located KPool drafts inherit the target's request slots and verify window.
// Each capacity retains its own model's layer counts and page costs.
SharedKPoolPlan plan_shared_kpool(KVCacheCapacity target_cap,
                                  KVCacheCapacity draft_cap,
                                  const ModelArgs& draft_args);

// Per-block full-attention KV cost of a speculative target+draft pair.
struct SpeculativeFullAttentionBlockCost {
  int64_t target_full_attention_block_size_in_bytes = 0;
  int64_t draft_full_attention_block_size_in_bytes = 0;
  int64_t draft_swa_block_size_in_bytes = 0;
};

// Shared draft-slot sizing for ordinary and layerwise speculative allocation.
// `draft_body_uses_tp1` marks an MTP draft body
// running TP1; `draft_manages_own_kv_shape` mirrors
// SpeculativeConfig::draft_manages_own_kv_shape. Both draft flavors are
// sized by the draft's own slot geometry; only workers that reuse the
// target KVCacheShape require the draft slot to fit within the target's.
// The caller owns the kv_split replicated-draft-page multiplier and the
// block-count division, so this helper deliberately returns costs only.
SpeculativeFullAttentionBlockCost
estimate_speculative_full_attention_block_cost(
    const KVCacheCapacity& target_kv_cache_cap,
    const KVCacheCapacity& draft_kv_cache_cap,
    bool draft_body_uses_tp1,
    bool draft_manages_own_kv_shape);

}  // namespace xllm
