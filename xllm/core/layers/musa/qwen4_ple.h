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
#include <unordered_map>
#include <vector>

#include "framework/model/model_args.h"
#include "framework/state_dict/state_dict.h"

namespace xllm {
namespace layer {

// Per-layer n-gram embedding. The hash, gate and dilated short convolution
// follow vLLM's Qwen4ExpNGramEmbedding and ple_gate / ple_conv:
// vllm/models/qwen4_exp/nvidia/ngram_embedding.py
// vllm/models/qwen4_exp/common/ops/ple.py
// vllm/models/qwen4_exp/nvidia/ple_layer.py
class Qwen4PLEImpl : public torch::nn::Module {
 public:
  Qwen4PLEImpl(const ModelArgs& args,
               int32_t ple_dense_layer_id,
               const torch::TensorOptions& options);

  torch::Tensor forward(const torch::Tensor& streams,
                        const torch::Tensor& input_ids,
                        const std::vector<int32_t>& cu_seqlens,
                        const torch::Tensor& positions,
                        bool is_spec_verify = false,
                        const std::vector<int32_t>& slot_ids = {});
  torch::Tensor forward_with_cache(const torch::Tensor& streams,
                                   const torch::Tensor& input_ids,
                                   const std::vector<int32_t>& cu_seqlens,
                                   const torch::Tensor& positions,
                                   const std::vector<int32_t>& write_ids,
                                   const std::vector<int32_t>& read_ids,
                                   const std::vector<int32_t>& kv_cu_seqlens,
                                   const torch::Tensor& cache,
                                   bool is_spec_verify,
                                   bool is_graph_warmup = false);

  torch::Tensor warmup_prefill(const torch::Tensor& streams,
                               const torch::Tensor& tokens,
                               const std::vector<int32_t>& cu_seqlens,
                               const torch::Tensor& positions,
                               const std::vector<int32_t>& slot_ids);
  void copy_live_state(int32_t src_slot_id,
                       int32_t dst_slot_id,
                       bool preserve_pending);
  void save_prefix_checkpoint(int32_t src_slot_id, int32_t dst_ckpt_id);
  void copy_prefix_checkpoint(int32_t src_ckpt_id, int32_t dst_ckpt_id);
  void restore_prefix_checkpoint(int32_t src_ckpt_id, int32_t dst_slot_id);

  void prepare_decode_graph_step(const torch::Tensor& tokens,
                                 const std::vector<int32_t>& slot_ids,
                                 const std::vector<int64_t>& seq_positions,
                                 int32_t tokens_per_seq,
                                 int32_t padded_num_tokens,
                                 bool is_graph_warmup = false);
  torch::Tensor forward_decode_graph(const torch::Tensor& streams,
                                     const torch::Tensor& cache);
  void commit_decode_graph_step(const std::vector<int32_t>& slot_ids,
                                const std::vector<int64_t>& seq_positions,
                                int32_t tokens_per_seq,
                                bool is_spec_verify);
  void run_ple_lookup();

  void load_state_dict(const StateDict& state_dict);
  void verify_loaded_weights(const std::string& prefix) const;

 private:
  struct SlotState {
    torch::Tensor context_tokens;
    torch::Tensor conv_history;
    int64_t pending_position = 0;
    torch::Tensor pending_tokens;
    torch::Tensor pending_conv;
  };

  struct GraphSlotBuffers {
    torch::Tensor pd_cache;
    torch::Tensor embedding;         // [padded_tokens, embed_dim_] on GPU
    torch::Tensor embedding_pinned;  // [padded_tokens, embed_dim_] pinned CPU
    torch::Tensor tokens_pinned;     // [padded_tokens] int64 pinned CPU
    torch::Tensor history;           // [num_seqs, state_len_, hyper] on GPU
    torch::Tensor conv_input;        // [padded_tokens, hyper] on GPU
    int32_t tokens_per_seq = 1;
    int32_t num_seqs = 1;
  };

  struct AsyncLookupState {
    uint64_t key = 0;
    std::vector<int32_t> slot_ids;
    std::vector<int64_t> seq_positions;
    int32_t tokens_per_seq = 1;
    int32_t padded_num_tokens = 1;
    int32_t tok_numel = 0;
    bool tok_is_i32 = false;
  };

  torch::Tensor forward_impl(const torch::Tensor& streams,
                             const torch::Tensor& input_ids,
                             const std::vector<int32_t>& cu_seqlens,
                             const torch::Tensor& positions,
                             bool is_spec_verify,
                             const std::vector<int32_t>& slot_ids,
                             const std::vector<int32_t>& read_ids,
                             const std::vector<int32_t>& kv_cu_seqlens,
                             const torch::Tensor& cache,
                             bool is_graph_warmup);
  void restore_cache(SlotState& state,
                     const torch::Tensor& cache,
                     int32_t read_id,
                     int32_t slot,
                     int64_t position,
                     bool verify,
                     bool is_graph_warmup);
  void save_cache(const SlotState& state,
                  const torch::Tensor& cache,
                  int32_t slot,
                  int64_t position) const;
  void advance_history(SlotState& st, int64_t position);
  void remember_context(SlotState& st, const torch::Tensor& token_ids);
  void remember_conv(SlotState& st, const torch::Tensor& conv_input);
  void save_interior_checkpoints(const SlotState& st,
                                 int32_t slot_id,
                                 bool context_continues,
                                 bool conv_continues,
                                 const torch::Tensor& seq_ids,
                                 const torch::Tensor& seq_conv);

  torch::Tensor compute_ngram_ids_for_seq(const torch::Tensor& token_ids,
                                          const torch::Tensor& context) const;
  torch::Tensor embed(const torch::Tensor& ngram_ids) const;
  torch::Tensor gate(const torch::Tensor& key,
                     const torch::Tensor& value,
                     const torch::Tensor& streams,
                     torch::Tensor* conv_input) const;
  torch::Tensor short_conv_seq(const torch::Tensor& conv_input,
                               const torch::Tensor& gated,
                               const torch::Tensor& streams,
                               const torch::Tensor& history) const;
  torch::Tensor short_conv_batched(const torch::Tensor& conv_input,
                                   const torch::Tensor& gated,
                                   const torch::Tensor& streams,
                                   const torch::Tensor& history_3d,
                                   int32_t num_seqs,
                                   int32_t tokens_per_seq) const;

  int64_t hc_count_ = 0;
  int64_t hidden_size_ = 0;
  int64_t embed_dim_ = 0;
  int64_t head_dim_ = 0;
  int32_t ngram_size_ = 0;
  int32_t heads_per_ngram_ = 0;
  int32_t ngram_heads_ = 0;
  int32_t conv_kernel_ = 0;
  int32_t dilation_ = 0;
  int32_t state_len_ = 0;
  int64_t eos_token_id_ = 0;
  int32_t split_parts_ = 0;
  int64_t org_rows_ = 0;
  int64_t padded_rows_ = 0;
  int64_t shard_rows_ = 0;
  double eps_ = 1e-6;
  torch::Tensor multipliers_;
  torch::Tensor vocab_sizes_;
  torch::Tensor vocab_offsets_;
  torch::Tensor embedding_;
  torch::Tensor embedding_scale_;
  torch::Tensor kv_weight_;
  torch::Tensor norm_key_;
  torch::Tensor norm_query_;
  torch::Tensor norm_conv_;
  torch::Tensor conv_weight_;
  std::vector<bool> shard_loaded_;
  bool embedding_loaded_ = false;
  bool kv_loaded_ = false;
  bool key_proj_loaded_ = false;
  bool value_proj_loaded_ = false;
  bool norm_key_loaded_ = false;
  bool norm_query_loaded_ = false;
  bool norm_conv_loaded_ = false;
  bool conv_loaded_ = false;

  // Per-slot active state (keyed by linear_state_id; fallback slot 0).
  std::unordered_map<int32_t, SlotState> slot_states_;

  struct PrefixCheckpoint {
    torch::Tensor context_tokens;
    torch::Tensor conv_history;
  };
  // Keyed by linear state logical checkpoint block ID.
  std::unordered_map<int32_t, PrefixCheckpoint> prefix_checkpoints_;

  // Per-(padded_num_tokens, tokens_per_seq) decode graph buffers.
  std::unordered_map<uint64_t, GraphSlotBuffers> graph_buffers_;
  uint64_t active_graph_key_ = 0;
  AsyncLookupState async_lookup_state_;
};
TORCH_MODULE(Qwen4PLE);

void bind_qwen4_step_tokens(const torch::Tensor& tokens);
const torch::Tensor& qwen4_step_tokens();
void set_qwen4_graph_request_ids(const std::vector<std::string>& request_ids);
void set_qwen4_graph_padded_num_tokens(int32_t padded_num_tokens,
                                       bool capture_only,
                                       const std::vector<int32_t>& read_ids);
int32_t qwen4_graph_padded_num_tokens();
int64_t qwen4_ple_cache_row_bytes(const ModelArgs& args,
                                  torch::ScalarType dtype);
void qwen4_ple_copy_live_state(int32_t src_slot_id,
                               int32_t dst_slot_id,
                               bool preserve_pending);
void qwen4_ple_save_prefix_checkpoint(int32_t src_slot_id, int32_t dst_ckpt_id);
void qwen4_ple_copy_prefix_checkpoint(int32_t src_ckpt_id, int32_t dst_ckpt_id);
void qwen4_ple_restore_prefix_checkpoint(int32_t src_ckpt_id,
                                         int32_t dst_slot_id);

}  // namespace layer
}  // namespace xllm
