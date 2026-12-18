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

#include "core/layers/npu_torch/dcp_attention.h"

#include <glog/logging.h>

#include <limits>
#include <optional>
#include <tuple>
#include <vector>

#include "core/framework/parallel_state/parallel_state.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/kernels/npu/npu_ops_api.h"
#include "core/layers/common/attention_metadata.h"
#include "core/layers/npu_torch/attention.h"
#include "core/platform/npu/acl_graph_task_update_context.h"

namespace xllm::layer {

torch::Tensor merge_dcp_attention_shards(const torch::Tensor& partial_outputs,
                                         const torch::Tensor& partial_lse) {
  CHECK_EQ(partial_outputs.dim(), 4)
      << "partial outputs must have shape [dcp, tokens, heads, value]";
  CHECK_EQ(partial_lse.dim(), 4)
      << "partial LSE must have shape [dcp, tokens, heads, 1]";
  CHECK_EQ(partial_lse.size(/*dim=*/-1), 1);
  for (int64_t dim = 0; dim < 3; ++dim) {
    CHECK_EQ(partial_outputs.size(dim), partial_lse.size(dim));
  }

  const auto lse =
      partial_lse.squeeze(/*dim=*/-1).to(/*dtype=*/torch::kFloat32);
  const auto finite_lse = torch::isfinite(lse);
  const auto sanitized_lse = torch::where(
      finite_lse,
      lse,
      torch::full_like(lse, -std::numeric_limits<float>::infinity()));
  const auto max_lse =
      std::get<0>(sanitized_lse.max(/*dim=*/0, /*keepdim=*/true));
  const auto safe_max_lse = torch::where(
      torch::isfinite(max_lse), max_lse, torch::zeros_like(max_lse));
  const auto weights = torch::exp(sanitized_lse - safe_max_lse);
  const auto denominator = weights.sum(/*dim=*/0).clamp_min(/*min=*/1);

  const auto safe_outputs = torch::where(finite_lse.unsqueeze(/*dim=*/-1),
                                         partial_outputs,
                                         torch::zeros_like(partial_outputs));
  const auto weighted_output = (safe_outputs.to(/*dtype=*/torch::kFloat32) *
                                weights.unsqueeze(/*dim=*/-1))
                                   .sum(/*dim=*/0);
  return (weighted_output / denominator.unsqueeze(/*dim=*/-1))
      .to(partial_outputs.scalar_type());
}

namespace {

struct LocalAttentionResult {
  torch::Tensor output;
  torch::Tensor lse;
};
using detail::resolve_fia_sparse_mode;

void mask_empty_shard_lse(torch::Tensor& partial_lse,
                          const std::vector<int64_t>& local_lengths,
                          const std::vector<int64_t>& query_end_offsets) {
  int64_t previous_query_end = 0;
  for (size_t request_index = 0; request_index < local_lengths.size();
       ++request_index) {
    const int64_t query_end = query_end_offsets[request_index];
    if (local_lengths[request_index] == 0) {
      const int64_t query_length = query_end - previous_query_end;
      partial_lse.narrow(/*dim=*/0, previous_query_end, query_length)
          .fill_(-std::numeric_limits<float>::infinity());
    }
    previous_query_end = query_end;
  }
}

void copy_rank_local_heads(const torch::Tensor& gathered_output,
                           torch::Tensor& output,
                           int32_t dcp_rank) {
  const int64_t local_num_heads = output.size(/*dim=*/1);
  const int64_t head_begin = static_cast<int64_t>(dcp_rank) * local_num_heads;
  output.copy_(gathered_output.slice(
      /*dim=*/1, head_begin, head_begin + local_num_heads));
}

const KVShardBatchMetadata& checked_dcp_metadata(
    const AttentionMetadata& attention,
    int64_t token_count) {
  CHECK(attention.kv_shard_batch_metadata != nullptr)
      << "DCP attention requires batch metadata";
  const auto& dcp = *attention.kv_shard_batch_metadata;
  CHECK(!dcp.query_end_offsets.empty() &&
        dcp.query_end_offsets.back() == token_count)
      << "DCP query offsets must cover every token";
  return dcp;
}

LocalAttentionResult run_local_dcp_cache_attention(
    const torch::Tensor& gathered_query,
    const torch::Tensor& key_cache,
    const torch::Tensor& value_cache,
    const AttentionMetadata& attention_metadata,
    double scale,
    ProcessGroup& dcp_group) {
  const int64_t block_size = key_cache.size(/*dim=*/1);
  const auto& dcp = *attention_metadata.kv_shard_batch_metadata;
  const auto& query_end_offsets = dcp.query_end_offsets;
  const auto& local_lengths = dcp.local_kv_lengths;
  const torch::Tensor key_view =
      key_cache.view({key_cache.size(/*dim=*/0), block_size, -1});
  const torch::Tensor value_view =
      value_cache.view({value_cache.size(/*dim=*/0), block_size, -1});

  const auto& expanded = attention_metadata.expanded_decode;
  const bool use_expanded = expanded.block_table.defined();
  const auto& block_table =
      use_expanded ? expanded.block_table : attention_metadata.block_table;
  torch::Tensor partial_output;
  torch::Tensor partial_lse;
  const auto& graph_context = attention_metadata.acl_graph_task_update_context;
  const bool capturing_graph =
      graph_context != nullptr && graph_context->capturing;
  if (capturing_graph) {
    partial_output = torch::empty_like(gathered_query);
    partial_lse = detail::run_fused_infer_attention_graph(
        graph_context,
        gathered_query,
        key_view,
        value_view,
        block_table,
        query_end_offsets,
        local_lengths,
        scale,
        &dcp_group,
        use_expanded ? npu::FusedInferAttentionGraphBranch::kSpecVerify
                     : npu::FusedInferAttentionGraphBranch::kDecode,
        partial_output);
  } else {
    std::tie(partial_output, partial_lse) =
        kernel::npu::npu_fused_infer_attention(gathered_query,
                                               key_view,
                                               value_view,
                                               /*atten_mask=*/std::nullopt,
                                               std::make_optional(block_table),
                                               query_end_offsets,
                                               local_lengths,
                                               scale,
                                               /*sparse_mode=*/0,
                                               /*softmax_lse_flag=*/true);
  }
  if (capturing_graph) {
    partial_lse.copy_(torch::where(
        dcp.empty_shard_mask,
        torch::full_like(partial_lse, -std::numeric_limits<float>::infinity()),
        partial_lse));
  } else {
    mask_empty_shard_lse(partial_lse, local_lengths, query_end_offsets);
  }
  return {partial_output, partial_lse};
}

}  // namespace

void dcp_decode(const torch::Tensor& query,
                torch::Tensor& output,
                const torch::Tensor& key_cache,
                const torch::Tensor& value_cache,
                const AttentionMetadata& attention_metadata,
                double scale,
                ProcessGroup& dcp_group) {
  checked_dcp_metadata(attention_metadata, query.size(/*dim=*/0));
  const torch::Tensor gathered_query =
      parallel_state::gather(query, &dcp_group, /*dim=*/1);
  const LocalAttentionResult local =
      run_local_dcp_cache_attention(gathered_query,
                                    key_cache,
                                    value_cache,
                                    attention_metadata,
                                    scale,
                                    dcp_group);
  const torch::Tensor merged = merge_dcp_attention_shards(
      dcp_group.allgather_base_sync(local.output.contiguous()),
      dcp_group.allgather_base_sync(local.lse.contiguous()));
  copy_rank_local_heads(merged, output, dcp_group.rank());
}

void dcp_chunked_prefill(const torch::Tensor& query,
                         const torch::Tensor& key,
                         const torch::Tensor& value,
                         torch::Tensor& output,
                         const torch::Tensor& key_cache,
                         const torch::Tensor& value_cache,
                         const AttentionMetadata& attention_metadata,
                         double scale,
                         ProcessGroup& dcp_group) {
  const int64_t token_count = query.size(/*dim=*/0);
  const auto& dcp = checked_dcp_metadata(attention_metadata, token_count);
  const auto& query_end_offsets = dcp.query_end_offsets;
  const torch::Tensor gathered_query =
      parallel_state::gather(query, &dcp_group, /*dim=*/1);
  const auto [current_output_raw, current_lse_raw] =
      kernel::npu::npu_fused_infer_attention(
          gathered_query,
          key,
          value,
          attention_metadata.fia_attn_mask.defined()
              ? std::make_optional(attention_metadata.fia_attn_mask)
              : std::nullopt,
          /*block_table=*/std::nullopt,
          query_end_offsets,
          query_end_offsets,
          scale,
          resolve_fia_sparse_mode(attention_metadata),
          /*softmax_lse_flag=*/true,
          attention_metadata.is_causal,
          attention_metadata.fia_pre_tokens,
          attention_metadata.fia_next_tokens);
  if (!dcp.has_context) {
    copy_rank_local_heads(current_output_raw, output, dcp_group.rank());
    return;
  }

  const LocalAttentionResult context =
      run_local_dcp_cache_attention(gathered_query,
                                    key_cache,
                                    value_cache,
                                    attention_metadata,
                                    scale,
                                    dcp_group);
  const torch::Tensor merged = merge_dcp_attention_shards(
      torch::cat({dcp_group.allgather_base_sync(context.output.contiguous()),
                  current_output_raw.unsqueeze(/*dim=*/0)},
                 /*dim=*/0),
      torch::cat({dcp_group.allgather_base_sync(context.lse.contiguous()),
                  current_lse_raw.unsqueeze(/*dim=*/0)},
                 /*dim=*/0));
  copy_rank_local_heads(merged, output, dcp_group.rank());
}

}  // namespace xllm::layer
