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
#include <optional>
#include <string>
#include <vector>

#if defined(USE_NPU)
#include "core/framework/kv_cache/kv_shard_layout.h"
#endif

namespace xllm {
struct ModelArgs;
class ModelInputParams;
class GraphInput;
struct AttentionHostInput;

namespace layer {

struct AttentionMetadata;

#if defined(USE_MUSA)
// Select paging input or its graph-plan mirror; callers normalize residency
// and dtype for metadata construction or transport.
torch::Tensor resolve_paged_kv_source(const torch::Tensor& host,
                                      const torch::Tensor& device,
                                      const torch::Tensor& plan_mirror = {},
                                      bool is_graph_plan = false);
#endif

struct AttentionMetadataBuildOptions {
  bool materialize_linear_state_validity = true;
  bool materialize_fia_mask = true;
#if defined(USE_NPU)
  std::optional<KVShardLayout> dcp_layout;
#endif
};

// Builder class for AttentionMetadata to avoid circular dependency.
// This class handles building AttentionMetadata from ModelInputParams,
// allowing attention_metadata.h to not depend on model_input_params.h.
class AttentionMetadataBuilder {
 public:
  static void prepare_draft_pair(ModelInputParams& target,
                                 const ModelInputParams& source,
                                 int32_t block_size);

  static void populate_expanded_layout(GraphInput& graph, int32_t block_size);
  static std::vector<int32_t> build_tokenwise_kv_seq_lens(
      const AttentionHostInput& host);

  static void prepare_uniform_decode(ModelInputParams& params,
                                     int32_t block_size,
                                     bool defer_paging = false);

  // Build convolution scheduling and chunk indices for linear attention.
  static void build_linear_prefill(AttentionMetadata& attn_metadata,
                                   int64_t block_size,
                                   bool build_chunk_indices = true);

  // Build AttentionMetadata from ModelInputParams with default compute_dtype
  // ("float").
  static AttentionMetadata build(
      const ModelInputParams& params,
      bool enable_mla,
      const std::optional<torch::Tensor>& attn_mask = {},
      const std::optional<torch::Device>& device = std::nullopt,
      const AttentionMetadataBuildOptions& build_options = {});

  // Build AttentionMetadata from ModelInputParams with specified compute_dtype.
  static AttentionMetadata build(
      const ModelInputParams& params,
      bool enable_mla,
      const std::string& compute_dtype,
      const std::optional<torch::Tensor>& attn_mask = {},
      const std::optional<torch::Device>& device = std::nullopt,
      const AttentionMetadataBuildOptions& build_options = {});
};

}  // namespace layer
}  // namespace xllm
