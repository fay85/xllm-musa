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
                        int32_t restore_ckpt_id = -1,
                        int32_t save_ckpt_id = -1);
  void save_prefix_checkpoint(int32_t ckpt_id);
  void restore_prefix_checkpoint(int32_t ckpt_id);

  void prepare_decode_graph_step(const torch::Tensor& cpu_tokens,
                                 int64_t position);
  torch::Tensor forward_decode_graph(const torch::Tensor& streams);
  void commit_decode_graph_step(const torch::Tensor& cpu_tokens,
                                int64_t position,
                                bool is_spec_verify);

  void load_state_dict(const StateDict& state_dict);
  void verify_loaded_weights(const std::string& prefix) const;

 private:
  void advance_history(int64_t position);

  torch::Tensor compute_ngram_ids(const torch::Tensor& input_ids,
                                  const std::vector<int32_t>& cu_seqlens,
                                  const torch::Tensor& context) const;
  torch::Tensor embed(const torch::Tensor& ngram_ids) const;
  torch::Tensor apply_embedding(const torch::Tensor& streams,
                                const torch::Tensor& embedded,
                                const std::vector<int32_t>& cu_seqlens,
                                const torch::Tensor& history,
                                torch::Tensor* conv_input) const;
  torch::Tensor gate(const torch::Tensor& key,
                     const torch::Tensor& value,
                     const torch::Tensor& streams,
                     torch::Tensor* conv_input) const;
  torch::Tensor short_conv(const torch::Tensor& conv_input,
                           const torch::Tensor& gated,
                           const torch::Tensor& streams,
                           const std::vector<int32_t>& cu_seqlens,
                           const torch::Tensor& history) const;
  void remember_context(const torch::Tensor& token_ids);
  void remember_conv(const torch::Tensor& conv_input);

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
  struct PrefixCheckpoint {
    torch::Tensor context_tokens;
    torch::Tensor conv_history;
  };
  // Keyed by linear state logical checkpoint ID (for prefix cache reuse).
  std::unordered_map<int32_t, PrefixCheckpoint> prefix_checkpoints_;
  // One active sequence. A forward whose first position is 0 starts over.
  torch::Tensor context_tokens_;
  torch::Tensor conv_history_;
  int64_t pending_position_ = 0;
  torch::Tensor pending_tokens_;
  torch::Tensor pending_conv_;
  // Addresses are fixed across capture and replay. The staging history is
  // read-only during capture warmup; the live history is committed on replay.
  torch::Tensor graph_embedding_;
  torch::Tensor graph_embedding_pinned_;
  torch::Tensor graph_history_;
  torch::Tensor graph_conv_input_;
};
TORCH_MODULE(Qwen4PLE);

// Global hooks invoked by WorkerImpl / GDN checkpointing so PLE's n-gram
// context and conv history stay synchronized with linear-state prefix caches.
void qwen4_ple_save_prefix_checkpoint(int32_t ckpt_id);
void qwen4_ple_restore_prefix_checkpoint(int32_t ckpt_id);

}  // namespace layer
}  // namespace xllm
