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

namespace xllm::kernel::mlu::bangc {

// Host-only check for BF16 single-token decode with 4x128 index queries.
// The caller guarantees already committed prefix summaries, valid page IDs,
// and unique write slots for the new summaries.
bool can_use_qwen_qsa_decode_indexer(const torch::Tensor& index_q,
                                     const torch::Tensor& index_cache,
                                     const torch::Tensor& table,
                                     const torch::Tensor& kv_cu_lens,
                                     const torch::Tensor& valid,
                                     const torch::Tensor& norm_weight,
                                     int64_t groups);

// Derive visible[B] from the valid prefix of kv_cu_lens[B+1], update the
// native paged index cache and write ordered INT32 ids[B,512]. Output buffers
// must not alias the inputs or each other. Unsupported configurations return
// false before launch. groups is the number of complete pools in max history.
bool try_qwen_qsa_decode_indexer_out(const torch::Tensor& index_q,
                                     torch::Tensor index_cache,
                                     const torch::Tensor& table,
                                     const torch::Tensor& kv_cu_lens,
                                     const torch::Tensor& valid,
                                     const torch::Tensor& norm_weight,
                                     int64_t groups,
                                     torch::Tensor visible,
                                     torch::Tensor ids,
                                     double eps = 1e-6);

// Fuse complete-pool preparation, RMSNorm, RoPE, scoring and causal masking.
// offsets[B+1] describes request rows; visible[N] counts visible tokens.
// commit_bounds[B,2] gives [first unprepared group, complete group end).
// Cache keeps raw K and MRoPE at group-first tokens. Closing token slots
// receive BF16 summaries; all prefix groups before commit_begin must already
// hold valid summaries when historical_summaries is true. Output is FP32.
torch::Tensor qwen_qsa_pool_score(const torch::Tensor& query,
                                  torch::Tensor cache,
                                  const torch::Tensor& table,
                                  const torch::Tensor& offsets,
                                  const torch::Tensor& visible,
                                  const torch::Tensor& norm_weight,
                                  const torch::Tensor& commit_bounds,
                                  int64_t max_queries,
                                  int64_t groups,
                                  int64_t pool_size,
                                  int64_t rotary_dim,
                                  double eps,
                                  bool historical_summaries);

struct QsaRequestMetadata {
  torch::Tensor visible;
  torch::Tensor score_offsets;
  torch::Tensor commit_bounds;
};

// valid is a device-resident count of the valid prefix within the graph bucket.
QsaRequestMetadata qsa_uniform_metadata(const torch::Tensor& kv,
                                        const torch::Tensor& valid,
                                        int64_t span,
                                        int64_t score_span,
                                        int64_t pool,
                                        bool with_bounds);

// q_offsets indexes token rows. group_offsets indexes attention slots.
QsaRequestMetadata qsa_ragged_metadata(const torch::Tensor& kv,
                                       const torch::Tensor& valid,
                                       const torch::Tensor& q_offsets,
                                       const torch::Tensor& group_offsets,
                                       int64_t capacity,
                                       int64_t pool,
                                       bool with_bounds);

}  // namespace xllm::kernel::mlu::bangc
