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

#include <torch/torch.h>

#include <cstdint>
#include <vector>

#include "framework/parallel_state/parallel_state.h"

namespace xllm::layer::prefill_cp {

struct Geometry final {
  std::vector<std::vector<int64_t>> rows_by_rank;
  std::vector<std::vector<int32_t>> lengths_by_rank;
  std::vector<int32_t> tokens_per_rank;
  std::vector<int64_t> restore_indices;
  int32_t total_tokens = 0;
};

struct Context final {
  Geometry geometry;
  std::vector<int32_t> local_query_lengths;
  torch::Tensor local_row_indices;
  torch::Tensor restore_indices;
  int32_t cp_rank = 0;
  ProcessGroup* cp_group = nullptr;
};

Geometry build_geometry(const std::vector<int32_t>& query_lengths,
                        int32_t cp_size,
                        int32_t chunk_size);

Context build_context(const std::vector<int32_t>& query_lengths,
                      int32_t cp_rank,
                      ProcessGroup* cp_group,
                      int32_t chunk_size,
                      const torch::Device& device);

// Transpose [local tokens, heads, width] to [global tokens, heads / CP, width].
// Complete key/value head groups stay together; token counts may differ by
// rank.
torch::Tensor sequence_to_heads(const torch::Tensor& local,
                                const Context& context);
torch::Tensor heads_to_sequence(const torch::Tensor& global,
                                const Context& context);
// AllGather equal head shards along dimension 1 (e.g. [requests, heads, V, K]).
torch::Tensor gather_heads(const torch::Tensor& local, const Context& context);

torch::Tensor shard_rows(const torch::Tensor& global, const Context& context);

torch::Tensor finish_gather_restore(parallel_state::GatherAsyncCtx pending,
                                    const Context& context);

torch::Tensor gather_restore(const torch::Tensor& local,
                             const Context& context);

}  // namespace xllm::layer::prefill_cp
