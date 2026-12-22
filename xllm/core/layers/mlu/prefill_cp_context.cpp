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

#include "layers/mlu/prefill_cp_context.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "framework/parallel_state/parallel_state.h"

namespace xllm::layer::prefill_cp {

Geometry build_geometry(const std::vector<int32_t>& query_lengths,
                        int32_t cp_size,
                        int32_t chunk_size) {
  CHECK_GT(cp_size, 0);
  CHECK_GT(chunk_size, 0);

  Geometry geometry;
  geometry.rows_by_rank.resize(static_cast<size_t>(cp_size));
  geometry.lengths_by_rank.resize(static_cast<size_t>(cp_size));
  geometry.tokens_per_rank.resize(static_cast<size_t>(cp_size), 0);
  int64_t total_tokens = 0;
  for (const int32_t length : query_lengths) {
    CHECK_GE(length, 0);
    total_tokens += length;
  }
  CHECK_LE(total_tokens, std::numeric_limits<int32_t>::max());
  const int64_t rank_capacity = std::min(
      total_tokens,
      total_tokens / cp_size + static_cast<int64_t>(chunk_size) *
                                   static_cast<int64_t>(query_lengths.size()));
  for (int32_t rank = 0; rank < cp_size; ++rank) {
    geometry.rows_by_rank[rank].reserve(rank_capacity);
    geometry.lengths_by_rank[rank].reserve(query_lengths.size());
  }

  int64_t request_offset = 0;
  for (const int32_t query_length : query_lengths) {
    CHECK_GE(query_length, 0);
    const int64_t chunk_count =
        (static_cast<int64_t>(query_length) + chunk_size - 1) / chunk_size;
    for (int32_t rank = 0; rank < cp_size; ++rank) {
      const int32_t begin = static_cast<int32_t>(std::min<int64_t>(
          query_length, chunk_size * (chunk_count * rank / cp_size)));
      const int32_t end = static_cast<int32_t>(std::min<int64_t>(
          query_length, chunk_size * (chunk_count * (rank + 1) / cp_size)));
      const size_t rank_index = static_cast<size_t>(rank);
      geometry.lengths_by_rank[rank_index].emplace_back(end - begin);
      std::vector<int64_t>& rows = geometry.rows_by_rank[rank_index];
      for (int32_t token = begin; token < end; ++token) {
        rows.emplace_back(request_offset + token);
      }
    }
    request_offset += query_length;
  }
  CHECK_LE(request_offset, std::numeric_limits<int32_t>::max());
  geometry.total_tokens = static_cast<int32_t>(request_offset);

  geometry.restore_indices.resize(static_cast<size_t>(geometry.total_tokens));
  int64_t gathered_index = 0;
  for (int32_t rank = 0; rank < cp_size; ++rank) {
    const size_t rank_index = static_cast<size_t>(rank);
    const std::vector<int64_t>& rows = geometry.rows_by_rank[rank_index];
    geometry.tokens_per_rank[rank_index] = static_cast<int32_t>(rows.size());
    for (const int64_t row : rows) {
      geometry.restore_indices[static_cast<size_t>(row)] = gathered_index++;
    }
  }
  return geometry;
}

Context build_context(const std::vector<int32_t>& query_lengths,
                      int32_t cp_rank,
                      ProcessGroup* cp_group,
                      int32_t chunk_size,
                      const torch::Device& device) {
  CHECK(cp_group != nullptr);
  const int32_t cp_size = cp_group->world_size();
  CHECK_GT(cp_size, 1);
  CHECK_GE(cp_rank, 0);
  CHECK_LT(cp_rank, cp_size);
  Context context;
  context.geometry = build_geometry(query_lengths, cp_size, chunk_size);
  context.cp_rank = cp_rank;
  context.cp_group = cp_group;

  const torch::TensorOptions int64_options =
      torch::TensorOptions().dtype(torch::kInt64).device(device);
  const size_t rank_index = static_cast<size_t>(cp_rank);
  context.local_query_lengths = context.geometry.lengths_by_rank[rank_index];
  context.local_row_indices =
      torch::tensor(context.geometry.rows_by_rank[rank_index], int64_options);
  context.restore_indices =
      torch::tensor(context.geometry.restore_indices, int64_options);

  return context;
}

torch::Tensor shard_rows(const torch::Tensor& global, const Context& context) {
  return global.index_select(/*dim=*/0, context.local_row_indices);
}

torch::Tensor gather_restore(const torch::Tensor& local,
                             const Context& context) {
  return finish_gather_restore(
      parallel_state::launch_gather(
          local, context.cp_group, context.geometry.tokens_per_rank),
      context);
}

torch::Tensor finish_gather_restore(parallel_state::GatherAsyncCtx pending,
                                    const Context& context) {
  torch::Tensor gathered = parallel_state::finish_gather(std::move(pending));
  if (context.local_query_lengths.size() == 1) {
    return gathered;
  }
  return gathered.index_select(/*dim=*/0, context.restore_indices);
}

torch::Tensor sequence_to_heads(const torch::Tensor& local,
                                const Context& context) {
  CHECK_EQ(local.dim(), 3);
  const int64_t peers = context.cp_group->world_size();
  CHECK_EQ(local.size(1) % peers, 0);
  const int64_t heads = local.size(1) / peers;
  const int64_t width = local.size(2);
  const int64_t rows = local.size(0);
  auto send = local.reshape({rows, peers, heads, width})
                  .permute({1, 0, 2, 3})
                  .contiguous()
                  .view({-1, heads, width});
  auto received = torch::empty({context.geometry.total_tokens, heads, width},
                               local.options());
  std::vector<int64_t> output_sizes(context.geometry.tokens_per_rank.begin(),
                                    context.geometry.tokens_per_rank.end());
  context.cp_group->all_to_all_single(
      received, send, output_sizes, std::vector<int64_t>(peers, rows));
  return received.index_select(0, context.restore_indices);
}

torch::Tensor heads_to_sequence(const torch::Tensor& global,
                                const Context& context) {
  CHECK_EQ(global.dim(), 3);
  const int64_t peers = context.cp_group->world_size();
  const int64_t rows = context.local_row_indices.numel();
  const int64_t heads = global.size(1);
  const int64_t width = global.size(2);
  // restore_indices maps global order to the rank-major wire layout.
  auto send = torch::empty_like(global);
  send.index_copy_(0, context.restore_indices, global);
  auto received = torch::empty({peers * rows, heads, width}, global.options());
  std::vector<int64_t> input_sizes(context.geometry.tokens_per_rank.begin(),
                                   context.geometry.tokens_per_rank.end());
  context.cp_group->all_to_all_single(
      received, send, std::vector<int64_t>(peers, rows), input_sizes);
  return received.view({peers, rows, heads, width})
      .permute({1, 0, 2, 3})
      .contiguous()
      .view({rows, peers * heads, width});
}

torch::Tensor gather_heads(const torch::Tensor& local, const Context& context) {
  auto gathered = context.cp_group->allgather_base_sync(local.contiguous());
  std::vector<torch::Tensor> shards;
  shards.reserve(context.cp_group->world_size());
  for (int32_t rank = 0; rank < context.cp_group->world_size(); ++rank) {
    shards.emplace_back(gathered.select(0, rank));
  }
  return torch::cat(shards, 1);
}

}  // namespace xllm::layer::prefill_cp
