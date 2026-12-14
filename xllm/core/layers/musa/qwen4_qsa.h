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

#include "framework/kv_cache/kv_cache.h"
#include "framework/model/model_args.h"
#include "framework/model/model_input_params.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "layers/common/attention.h"
#include "layers/common/linear.h"
#include "layers/common/partial_rotary_embedding.h"
#include "layers/common/qwen3_next_rms_norm.h"

namespace xllm {
namespace layer {

// Qwen Sparse Attention. Group selection follows vLLM's unfused indexer:
// mean-pool compress_ratio keys, ReLU-dot the indexer heads, keep the top
// groups, and always include the unfinished group. The main attention is the
// Qwen3.5 gated attention restricted to those tokens.
// vllm/models/qwen4_exp/nvidia/qsa.py
// vllm/models/qwen4_exp/nvidia/qsa_indexer.py
class Qwen4QSAImpl : public torch::nn::Module {
 public:
  Qwen4QSAImpl(const ModelArgs& args,
               const QuantArgs& quant_args,
               const ParallelArgs& parallel_args,
               const torch::TensorOptions& options,
               int32_t layer_id);

  torch::Tensor forward(const torch::Tensor& hidden,
                        const torch::Tensor& positions,
                        const std::vector<int32_t>& cu_seqlens,
                        KVCache& kv_cache,
                        const AttentionMetadata& attn_metadata);

  void load_state_dict(const StateDict& state_dict);
  void verify_loaded_weights(const std::string& prefix) const;

 private:
  torch::Tensor attend_paged_graph(const torch::Tensor& query,
                                   const torch::Tensor& index_query,
                                   const torch::Tensor& index_cache,
                                   const torch::Tensor& k_cache,
                                   const torch::Tensor& v_cache,
                                   const torch::Tensor& slots,
                                   const AttentionMetadata& metadata);
  torch::Tensor attend_piecewise_continuation(
      const torch::Tensor& query,
      const torch::Tensor& index_query,
      const torch::Tensor& raw,
      const torch::Tensor& index_cache,
      const torch::Tensor& k_cache,
      const torch::Tensor& v_cache,
      const torch::Tensor& slots,
      const AttentionMetadata& metadata);
  torch::Tensor attend_paged_eager(const torch::Tensor& query,
                                   const torch::Tensor& index_query,
                                   const torch::Tensor& raw_index_key,
                                   const torch::Tensor& key,
                                   const torch::Tensor& value,
                                   const torch::Tensor& index_cache,
                                   const torch::Tensor& k_cache,
                                   const torch::Tensor& v_cache,
                                   const torch::Tensor& slots,
                                   const AttentionMetadata& metadata);
  torch::Tensor attend_request(const torch::Tensor& query,
                               const torch::Tensor& key,
                               const torch::Tensor& value,
                               const torch::Tensor& index_query,
                               const torch::Tensor& raw_index_key,
                               const torch::Tensor& positions);
  // Causal attention of the current queries against history plus themselves.
  // Used once a sequence no longer fits in one forward.
  torch::Tensor attend_cached(const torch::Tensor& query,
                              const torch::Tensor& key,
                              const torch::Tensor& value,
                              int64_t history) const;

  int32_t layer_id_ = 0;
  int64_t num_heads_ = 0;
  int64_t num_kv_heads_ = 0;
  int64_t head_dim_ = 0;
  int64_t q_size_ = 0;
  int64_t kv_size_ = 0;
  int64_t rotary_dim_ = 0;
  bool use_mate_prefill_ = false;
  int64_t index_heads_ = 0;
  int64_t index_kv_heads_ = 0;
  int64_t index_head_dim_ = 0;
  int32_t compress_ratio_ = 1;
  int32_t token_budget_ = 0;
  double scale_ = 1.0;
  bool qkv_reordered_ = false;
  std::vector<int64_t> mrope_section_;
  bool mrope_interleaved_ = false;

  Attention graph_decode_attention_{nullptr};
  QKVParallelLinear qkv_proj_{nullptr};
  RowParallelLinear o_proj_{nullptr};
  Qwen3NextRMSNorm q_norm_{nullptr};
  Qwen3NextRMSNorm k_norm_{nullptr};
  Qwen3NextRMSNorm index_q_norm_{nullptr};
  Qwen3NextRMSNorm index_k_norm_{nullptr};
  ReplicatedLinear index_qk_proj_{nullptr};
  PartialRotaryEmbedding rotary_emb_{nullptr};
  PartialRotaryEmbedding index_rotary_emb_{nullptr};
  // Post-RoPE K/V for the one active sequence. Reset when position 0 arrives.
  bool is_mtp_draft_ = false;
  torch::Tensor cached_k_;
  torch::Tensor cached_v_;
};
TORCH_MODULE(Qwen4QSA);

}  // namespace layer
}  // namespace xllm
