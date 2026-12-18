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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "framework/kv_cache/kv_cache.h"
#include "framework/model/model_input_params.h"
#include "layers/common/attention_metadata.h"

namespace xllm::npu {
class AclGraphTaskUpdateContext;
enum class FusedInferAttentionGraphBranch;
}  // namespace xllm::npu

namespace xllm {

class ProcessGroup;

namespace layer {
namespace detail {

torch::Tensor run_fused_infer_attention_graph(
    const std::shared_ptr<npu::AclGraphTaskUpdateContext>& graph_context,
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor block_table,
    std::vector<int64_t> actual_seq_lengths,
    const std::vector<int64_t>& actual_seq_lengths_kv,
    double scale,
    const ProcessGroup* dcp_group,
    npu::FusedInferAttentionGraphBranch branch,
    torch::Tensor& output);

inline std::vector<int64_t> make_decode_actual_seq_lengths(int64_t num_tokens) {
  std::vector<int64_t> actual_seq_lengths(static_cast<size_t>(num_tokens));
  std::iota(actual_seq_lengths.begin(), actual_seq_lengths.end(), int64_t{1});
  return actual_seq_lengths;
}

// FIA protocol values for full attention and right-down causal masking.
constexpr int64_t kFiaSparseModeNone = 0;
constexpr int64_t kFiaSparseModeRightDown = 3;

// FIA requires sparse mode 3 when an explicit attention mask is used or the
// query is causal; DFlash2 supplies a band-mode override via fia_sparse_mode,
// so the mask and causality controls stay independent of it.
inline int64_t resolve_fia_sparse_mode(const AttentionMetadata& metadata) {
  if (metadata.fia_sparse_mode >= 0) {
    return metadata.fia_sparse_mode;
  }
  return (metadata.fia_attn_mask.defined() || metadata.is_causal)
             ? kFiaSparseModeRightDown
             : kFiaSparseModeNone;
}

inline std::optional<std::string> validate_jev_full_prefill(
    const AttentionMetadata& metadata,
    int64_t num_tokens) {
  if (!metadata.is_prefill || metadata.is_chunked_prefill ||
      metadata.is_mixed || metadata.is_dummy ||
      metadata.expanded_decode.block_table.defined() ||
      metadata.prefill_without_cache) {
    return "JEV native attention requires a pure full prefill with KV caching";
  }
  const std::vector<int64_t>& query_lengths = metadata.q_cu_seq_lens_host_vec;
  const std::vector<int64_t>& kv_lengths = metadata.kv_cu_seq_lens_host_vec;
  const size_t offset = query_lengths.size() == kv_lengths.size() + 1 ? 1 : 0;
  if (kv_lengths.empty() ||
      query_lengths.size() != kv_lengths.size() + offset ||
      (offset == 1 && query_lengths.front() != 0)) {
    return "JEV native attention requires host cumulative query and KV lengths";
  }
  int64_t previous = 0;
  for (size_t index = 0; index < kv_lengths.size(); ++index) {
    const int64_t query_end = query_lengths[index + offset];
    if (query_end <= previous || query_end != kv_lengths[index]) {
      return "JEV native attention requires q_len == kv_len from position zero";
    }
    previous = query_end;
  }
  if (previous != num_tokens) {
    return "JEV native attention requires the complete prompt tokens";
  }
  return std::nullopt;
}

}  // namespace detail

class AttentionImpl : public torch::nn::Module {
 public:
  AttentionImpl() = default;

  AttentionImpl(int64_t num_heads,
                int64_t head_size,
                float scale,
                int64_t num_kv_heads,
                bool enable_fia_decode = false,
                ProcessGroup* dcp_group = nullptr,
                bool bidirectional_prompt = false);

  std::tuple<torch::Tensor, std::optional<torch::Tensor>> forward(
      const AttentionMetadata& attn_metadata,
      torch::Tensor& query,
      torch::Tensor& key,
      torch::Tensor& value,
      KVCache& kv_cache);

  void prefill_forward(torch::Tensor& query,
                       torch::Tensor& key,
                       torch::Tensor& value,
                       torch::Tensor& output,
                       const torch::Tensor& k_cache,
                       const std::optional<torch::Tensor>& v_cache,
                       const AttentionMetadata& attn_metadata);

  void decoder_forward(torch::Tensor& query,
                       torch::Tensor& output,
                       const torch::Tensor& k_cache,
                       const std::optional<torch::Tensor>& v_cache,
                       const AttentionMetadata& attn_metadata);

 private:
  int64_t num_heads_;
  int64_t head_size_;
  float scale_;
  int64_t num_kv_heads_;
  bool enable_fia_decode_ = false;
  bool bidirectional_prompt_ = false;
  ProcessGroup* dcp_group_ = nullptr;
};
TORCH_MODULE(Attention);

}  // namespace layer
}  // namespace xllm
