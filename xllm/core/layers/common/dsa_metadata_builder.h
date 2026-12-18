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

#include <algorithm>
#include <vector>

#include "core/framework/model/model_input_params.h"

namespace xllm {
struct DSACacheInfo;
struct DSAGroupInfo;

inline void normalize_dsa_graph_batch(ModelInputParams& params,
                                      int64_t min_sequences) {
  const int64_t actual_num_sequences =
      std::max<int64_t>(params.meta.actual_num_sequences, /*b=*/0);
  const int64_t padded_num_sequences =
      params.enable_graph
          ? std::max({actual_num_sequences,
                      static_cast<int64_t>(params.meta.num_sequences),
                      std::max<int64_t>(min_sequences, /*b=*/1)})
          : std::max<int64_t>(actual_num_sequences, /*b=*/1);
  for (auto* lengths : {&params.attention.host.kv_seq_lens,
                        &params.attention.host.q_seq_lens}) {
    lengths->resize(static_cast<size_t>(padded_num_sequences), /*value=*/0);
    std::fill(
        lengths->begin() + actual_num_sequences, lengths->end(), /*value=*/0);
  }
  params.meta.num_sequences = static_cast<int32_t>(padded_num_sequences);
  params.meta.actual_num_sequences = static_cast<int32_t>(actual_num_sequences);
}

namespace layer {

struct AttentionMetadata;
struct DSAMetadata;

// Builder class for DSAMetadata.
// Builds a complete AttentionMetadata (with dsa_metadata populated) from
// ModelInputParams and model-specific data.  This replaces the need for a
// separate AttentionMetadataBuilder::build() call in DeepSeek V4.
class DSAMetadataBuilder {
 public:
  // Build a complete AttentionMetadata with DSAMetadata populated inside.
  // Internally constructs the base AttentionMetadata fields (q_cu_seq_lens,
  // block_table, slot_mapping, etc.) and the DSA-specific fields (RoPE,
  // block tables, slot mappings, sequence lengths, compressed positions).
  //
  //   params: batch-level model input params
  //   positions: token position IDs tensor
  //   dsa_cos_sin: precomputed RoPE cos/sin table (optional, can be undefined)
  //   caches_info: per-layer cache specs [layer_id][cache_idx]
  //   group_infos: per-group info [group_id]
  static AttentionMetadata build(
      const ModelInputParams& params,
      const torch::Tensor& positions,
      const torch::Tensor& dsa_cos_sin,
      const std::vector<std::vector<DSACacheInfo>>& caches_info,
      const std::vector<DSAGroupInfo>& group_infos);

 private:
  // Build DSA-specific fields into dsa_metadata.
  static void build_dsa_fields(
      const ModelInputParams& params,
      const torch::Tensor& positions,
      const torch::Tensor& dsa_cos_sin,
      const std::vector<std::vector<DSACacheInfo>>& caches_info,
      const std::vector<DSAGroupInfo>& group_infos,
      DSAMetadata& dsa_metadata);

  static void process_token_group(const torch::Tensor& raw_bt,
                                  int32_t ratio,
                                  int32_t physical_dim,
                                  const std::vector<int32_t>& ctx_lens,
                                  const std::vector<int32_t>& q_lens,
                                  int32_t batch_size,
                                  int64_t graph_slot_capacity,
                                  int32_t block_table_capacity_cols,
                                  torch::Tensor& out_bt,
                                  torch::Tensor& out_slots);

  static void process_swa_group(const torch::Tensor& raw_bt,
                                int32_t block_size,
                                const std::vector<int32_t>& ctx_lens,
                                const std::vector<int32_t>& q_lens,
                                const std::vector<int32_t>& new_cache_slots,
                                int32_t batch_size,
                                int64_t graph_slot_capacity,
                                int32_t block_table_capacity_cols,
                                torch::Tensor& out_bt,
                                torch::Tensor& out_slots);

  // Build actual_seq_lengths_kv and actual_seq_lengths_query.
  static void build_seq_lengths(const ModelInputParams& params,
                                const std::vector<int32_t>& q_lens_vec,
                                DSAMetadata& dsa_metadata);

  static void build_positions(const std::vector<int32_t>& kv_lens,
                              const std::vector<int32_t>& q_lens,
                              DSAMetadata& dsa_metadata);
};

}  // namespace layer
}  // namespace xllm
