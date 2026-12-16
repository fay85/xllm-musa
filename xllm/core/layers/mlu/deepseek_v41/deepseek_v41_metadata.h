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

#include <array>
#include <vector>

#include "framework/model/model_args.h"
#include "framework/model/model_input_params.h"
#include "kernels/mlu/bangc/include/deepseek_v41.h"
#include "layers/mlu/deepseek_v4/deepseek_v4_cp_context.h"

namespace xllm::layer {
struct CompressedKvBuffers {
  torch::Tensor prefix;
  kernel::mlu::bangc::CompressKvOutputs outputs;
};

// One forward's cross-layer selection. KV itself remains framework-owned.
struct Csa2Context {
  // Live sequences occupy a contiguous prefix; token rows are packed by the
  // query prefix, including zero-length sequences. Capacity is independent.
  int32_t num_sequences = 0;
  std::vector<int32_t> host_query_prefix;
  std::vector<int32_t> host_chunk_begins;
  torch::Tensor host_positions;
  torch::Tensor packed_topk;
  torch::Tensor packed_candidates;
  torch::Tensor select_workspace;
  torch::Tensor query_requests;
  std::array<torch::Tensor, 2> index_history;
  // Logical [SWA, KV] tables. Window-only drafts have only SWA.
  std::vector<torch::Tensor> block_tables;
  // The logical SWA ring view retains the input width even when block_tables
  // stores an expanded absolute-page mapping for captured compression.
  torch::Tensor swa_block_table;
  torch::Tensor swa_columns;
  torch::Tensor swa_replay_floors;
  // Prefix replay reads shared main/index KV. Only the new suffix is
  // compressed.
  torch::Tensor compress_begins;
  torch::Tensor compress_rows;
  // Stable device storage for the prefixes, chunk starts and input row count.
  // Each preparation uploads these views together from fresh pinned staging.
  torch::Tensor compression_metadata;
  torch::Tensor query_prefix;
  torch::Tensor chunk_begins;
  // Valid local projection rows; CP's query_prefix describes global KV rows.
  torch::Tensor num_valid_input_rows;
  std::array<CompressedKvBuffers, 2> compressed;
};

namespace deepseek_v41 {
// Query row indices in the original packed batch, before CP sharding.
struct SwaReplaySuffix {
  std::vector<int64_t> rows;
  std::vector<int32_t> lengths;
  std::vector<int32_t> dropped;
};

struct SwaReplayPlan {
  SwaReplaySuffix suffix;
  std::vector<int32_t> dp_counts;
};

std::optional<SwaReplayPlan> plan_swa_replay(const ModelInputParams& input,
                                             int32_t window,
                                             ProcessGroup* dp_group);

// Transfer only retained source rows, in the query order of the new CP plan.
class SwaReplayRows final {
 public:
  SwaReplayRows(const SwaReplaySuffix& suffix,
                const torch::Device& device,
                const mlu_v4_cp::DeepseekV4CpContext* source,
                const mlu_v4_cp::DeepseekV4CpContext* target);
  torch::Tensor select(const torch::Tensor& tensor) const;

 private:
  ProcessGroup* group_ = nullptr;
  std::vector<int32_t> counts_;
  torch::Tensor local_indices_;
  torch::Tensor restore_indices_;
};

void prepare_prefix_replay(Csa2Context& shared,
                           const ModelInputParams& input,
                           int32_t window,
                           const mlu_v4_cp::DeepseekV4CpContext* cp);

void compact_consumer_metadata(Csa2Context& shared,
                               const SwaReplaySuffix& suffix,
                               const SwaReplayRows& rows,
                               const torch::Tensor& global_rows,
                               const mlu_v4_cp::DeepseekV4CpContext* target);

bool uses_decode_attention(const ModelInputParams& input);

// False for the dummy rows of an idle DP shard: no request owns them, so they
// only take part in MoE communication and skip Engram and every cache slot.
inline bool has_request_rows(const ModelInputParams& input) {
  return input.meta.q_max_seq_len > 0 && input.meta.num_sequences > 0;
}

void prepare_selection(Csa2Context& shared,
                       int64_t rows,
                       int64_t batch,
                       bool has_candidates,
                       kernel::mlu::bangc::ScoreSelectPhase phase,
                       const torch::TensorOptions& options);

void prepare_workspace(Csa2Context& shared,
                       const ModelInputParams& input,
                       const ModelArgs& args,
                       int64_t query_capacity,
                       const torch::TensorOptions& options);

// Prepare once before layers or capture/replay, using global KV positions for
// CP. num_sequences is explicit (zero is valid); padded sequences have no rows.
// A positive KV capacity reserves stable absolute-page tables for graph owners.
// Prefer input.attention.host.positions when supplied; device-only callers
// explicitly use the synchronous positions readback path.
// CP callers update num_valid_input_rows to their local query count after this
// global setup.
void prepare_metadata(Csa2Context& shared,
                      const ModelInputParams& input,
                      const torch::Tensor& positions,
                      int32_t num_sequences,
                      int64_t kv_seq_len_capacity = 0);
}  // namespace deepseek_v41
}  // namespace xllm::layer
