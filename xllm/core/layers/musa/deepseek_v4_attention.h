/* Copyright 2025-2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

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
#include <tuple>
#include <vector>

#include "framework/kv_cache/kv_cache.h"
#include "framework/model/model_args.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "layers/common/attention_metadata.h"
#include "layers/common/linear.h"
#include "layers/common/rms_norm.h"
#include "layers/musa/deepseek_v4_sp_context.h"

namespace xllm {
namespace layer {

using KVState = std::tuple<torch::Tensor,
                           torch::Tensor,
                           torch::Tensor,
                           torch::Tensor,
                           torch::Tensor>;

class DSAttentionImpl : public torch::nn::Module {
 public:
  DSAttentionImpl() = default;
  explicit DSAttentionImpl(const ModelContext& context, int32_t layer_id = -1);
  DSAttentionImpl(const ModelArgs& args,
                  const QuantArgs& quant_args,
                  const ParallelArgs& parallel_args,
                  const torch::TensorOptions& options,
                  int32_t layer_id = -1);

  std::tuple<torch::Tensor, std::optional<torch::Tensor>> forward(
      const DSAMetadata& attn_metadata,
      torch::Tensor& hidden_states,
      KVCache& kv_cache,
      KVState& kv_state,
      bool is_prefill,
      bool is_chunked_prefill,
      const std::
          tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>&
              compress_metadata);

  void load_state_dict(const StateDict& state_dict);
  int64_t non_registered_weight_bytes() const { return 0; }

  void set_sequence_parallel_context(
      const dsv4_musa_sp::DeepseekV4SPContext* context) {
    sequence_parallel_context_ = context;
  }

 private:
  std::vector<std::pair<int64_t, int64_t>> build_query_ranges(
      const DSAMetadata& attn_metadata,
      int64_t total_tokens) const;
  std::vector<int64_t> build_kv_lens(
      const DSAMetadata& attn_metadata,
      size_t num_sequences,
      const std::vector<std::pair<int64_t, int64_t>>& query_ranges) const;
  torch::Tensor gather_cache(const torch::Tensor& cache,
                             const torch::Tensor& block_table,
                             int64_t sequence_index,
                             int64_t kv_len) const;
  torch::Tensor paged_dense_attention(
      const torch::Tensor& q,
      const torch::Tensor& cache,
      const torch::Tensor& block_table,
      int64_t sequence_index,
      int64_t kv_len,
      const torch::Tensor& kv_seq_lens,
      const torch::Tensor& compressed_kv,
      const torch::Tensor& compressed_cache,
      const torch::Tensor& compressed_block_table,
      int64_t compressed_kv_len) const;
  torch::Tensor mate_sparse_attention(
      const torch::Tensor& q,
      const torch::Tensor& packed_cache,
      const torch::Tensor& logical_indices,
      const torch::Tensor& compressed_block_table,
      const torch::Tensor& extra_packed_cache,
      const torch::Tensor& swa_block_table,
      int64_t sequence_index,
      int64_t kv_len,
      const std::optional<torch::Tensor>& output = std::nullopt,
      const torch::Tensor& precomputed_physical_indices = torch::Tensor(),
      const torch::Tensor& precomputed_extra_physical_indices =
          torch::Tensor()) const;
  torch::Tensor dense_attention(const torch::Tensor& q,
                                const torch::Tensor& kv,
                                const torch::Tensor& compressed_kv,
                                const torch::Tensor& compressed_indices,
                                bool causal,
                                int64_t q_abs_start,
                                bool use_full_kv) const;
  torch::Tensor compress_prefill_sequence(
      const torch::Tensor& hidden_states,
      const torch::Tensor& cos,
      const torch::Tensor& sin,
      size_t sequence_index,
      int64_t prefix_snapshot_tokens = 0,
      int64_t cached_prefix_tokens = 0,
      const torch::Tensor& projected_kv = {},
      const torch::Tensor& projected_score = {});
  torch::Tensor compress_decode_step(const torch::Tensor& hidden_step,
                                     int64_t start_pos,
                                     const torch::Tensor& cos,
                                     const torch::Tensor& sin,
                                     size_t sequence_index);
  torch::Tensor compress_indexer_prefill_sequence(
      const torch::Tensor& hidden_states,
      const torch::Tensor& cos,
      const torch::Tensor& sin,
      size_t sequence_index,
      int64_t prefix_snapshot_tokens = 0,
      int64_t cached_prefix_tokens = 0,
      const torch::Tensor& projected_kv = {},
      const torch::Tensor& projected_score = {});
  torch::Tensor compress_indexer_decode_step(const torch::Tensor& hidden_step,
                                             int64_t start_pos,
                                             const torch::Tensor& cos,
                                             const torch::Tensor& sin,
                                             size_t sequence_index);
  torch::Tensor build_indexer_topk(
      const torch::Tensor& qr,
      const torch::Tensor& hidden_states,
      const torch::Tensor& precomputed_head_weights,
      const torch::Tensor& precomputed_query,
      const torch::Tensor& cos,
      const torch::Tensor& sin,
      const torch::Tensor& index_kv,
      const torch::Tensor& index_cache,
      const torch::Tensor& index_scale_cache,
      const torch::Tensor& index_block_table,
      int64_t sequence_index,
      int64_t index_len,
      int64_t q_abs_start,
      const torch::Tensor& mate_compressed_block_table = torch::Tensor(),
      const torch::Tensor& mate_swa_block_table = torch::Tensor(),
      int64_t mate_kv_len = 0,
      int64_t mate_window_size = 0,
      int64_t mate_block_size = 0,
      torch::Tensor* mate_physical_indices = nullptr,
      torch::Tensor* mate_extra_physical_indices = nullptr,
      const torch::Tensor& fused_output = torch::Tensor());

  int64_t num_heads_ = 0;
  int64_t hidden_dim_ = 0;
  int64_t head_dim_ = 0;
  int64_t q_lora_rank_ = 0;
  int64_t o_lora_rank_ = 0;
  int64_t o_groups_ = 0;
  int64_t rope_head_dim_ = 0;
  int64_t nope_head_dim_ = 0;
  int64_t window_size_ = 0;
  int64_t compress_ratio_ = 1;
  int64_t compressor_coff_ = 1;
  int64_t n_local_heads_ = 0;
  int64_t n_local_groups_ = 0;
  int64_t tp_rank_ = 0;
  int64_t tp_size_ = 1;
  int64_t decode_workspace_tokens_ = 1;
  int64_t index_n_heads_ = 0;
  int64_t index_head_dim_ = 0;
  int64_t index_topk_ = 0;
  double softmax_scale_ = 1.0;
  double indexer_score_scale_ = 1.0;
  double eps_ = 1e-6;
  int32_t layer_id_ = 0;

  ReplicatedLinear q_a_proj_{nullptr};
  ColumnParallelLinear q_b_proj_{nullptr};
  RMSNorm q_layernorm_{nullptr};
  ReplicatedLinear kv_proj_{nullptr};
  // The DeepSeek-V4 FP8 checkpoint is materialized to BF16 on MUSA.  Once
  // both replicated projection weights have loaded, keep them in one packed
  // parameter.  C4 layers also append the tiny indexer head-weight projection
  // when compatible.  Decode can issue one GEMM, while prefill still slices
  // the packed rows and preserves the proven GEMM shapes.
  torch::Tensor qkv_a_weight_;
  bool qkv_a_weight_loaded_ = false;
  bool qkv_a_indexer_weight_loaded_ = false;
  // Stable single-token decode storage for whole-graph capture.  Functional
  // linear, contiguous slice materialization, and RMSNorm otherwise allocate
  // during every forward call.
  torch::Tensor decode_qkv_a_output_;
  torch::Tensor decode_q_down_;
  torch::Tensor decode_kv_down_;
  torch::Tensor decode_qr_;
  torch::Tensor decode_q_b_output_;
  torch::Tensor decode_paged_attention_output_;
  torch::Tensor decode_spec_attention_output_;
  // Per-validation-token replay-time KV lengths (position + 1).  Compact MTP
  // Graph metadata can retain a zero host KV carrier, while positions remain
  // correctly updated in persistent device storage.
  torch::Tensor decode_spec_kv_seq_lens_;
  torch::Tensor decode_inverse_rope_output_;
  torch::Tensor decode_flashmla_retained_mass_;
  torch::Tensor decode_wo_a_output_;
  torch::Tensor decode_o_b_output_;
  torch::Tensor decode_o_b_reduce_output_;
  // Stable prefill output for the TP custom all-reduce.  Without an explicit
  // output tensor the custom-AR wrapper allocates an empty_like tensor for
  // every layer and request; retaining one per layer avoids allocator/stream
  // fences while preserving the established reduction semantics.
  torch::Tensor prefill_o_b_reduce_output_;
  // C4 main/indexer Q-B projections consume the same normalized low-rank
  // query.  Keep compatible materialized weights packed so M=1 decode can
  // issue one GEMM; M>1 uses the original row slices.
  torch::Tensor q_indexer_b_weight_;
  bool q_indexer_b_weight_loaded_ = false;
  torch::Tensor decode_q_indexer_b_output_;
  torch::Tensor decode_q_main_output_;
  torch::Tensor decode_spec_indices_output_;
  // Compact MTP q2 needs one physical-index row per validation token.  Keep
  // both arrays owned by the attention layer so Mate can consume precomputed
  // indices during Graph replay without allocating its logical-to-physical
  // staging tensors in the capture stream.
  torch::Tensor decode_spec_mate_physical_indices_;
  torch::Tensor decode_spec_mate_extra_physical_indices_;
  // Packed MTP verification supplies BF16 indexer head weights.  Keep an
  // FP32 workspace so the score scaling does not allocate a temporary tensor
  // during CUDA/MUSA Graph capture.
  torch::Tensor decode_indexer_head_weights_;
  RMSNorm kv_layernorm_{nullptr};
  ColumnParallelLinear o_a_proj_{nullptr};
  RowParallelLinear o_b_proj_{nullptr};
  ReplicatedLinear compressor_wkv_{nullptr};
  ReplicatedLinear compressor_wgate_{nullptr};
  torch::Tensor compressor_wkv_gate_weight_;
  bool compressor_wkv_gate_weight_loaded_ = false;
  RMSNorm compressor_norm_{nullptr};
  ReplicatedLinear indexer_wq_b_{nullptr};
  ReplicatedLinear indexer_weights_proj_{nullptr};
  ReplicatedLinear indexer_compressor_wkv_{nullptr};
  ReplicatedLinear indexer_compressor_wgate_{nullptr};
  torch::Tensor indexer_compressor_wkv_gate_weight_;
  bool indexer_compressor_wkv_gate_weight_loaded_ = false;
  torch::Tensor sp_joint_compressor_projection_weight_;
  RMSNorm indexer_compressor_norm_{nullptr};

  torch::Tensor q_rms_gamma_;
  torch::Tensor attn_sink_;
  torch::Tensor compressor_ape_;
  torch::Tensor indexer_compressor_ape_;
  torch::Tensor indexer_hadamard_;
  std::vector<torch::Tensor> compressor_kv_history_;
  std::vector<torch::Tensor> compressor_kv_state_;
  std::vector<torch::Tensor> compressor_score_state_;
  std::vector<torch::Tensor> prefix_compressor_kv_state_;
  std::vector<torch::Tensor> prefix_compressor_score_state_;
  std::vector<torch::Tensor> indexer_kv_history_;
  std::vector<torch::Tensor> indexer_kv_state_;
  std::vector<torch::Tensor> indexer_score_state_;
  std::vector<torch::Tensor> prefix_indexer_kv_state_;
  std::vector<torch::Tensor> prefix_indexer_score_state_;
  bool attn_sink_loaded_ = false;
  bool compressor_ape_loaded_ = false;
  bool indexer_compressor_ape_loaded_ = false;
  const dsv4_musa_sp::DeepseekV4SPContext* sequence_parallel_context_ = nullptr;
};
TORCH_MODULE(DSAttention);

}  // namespace layer
}  // namespace xllm
