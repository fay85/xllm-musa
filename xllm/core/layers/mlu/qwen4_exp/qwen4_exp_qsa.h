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
#include <framework/core/MLUEvent.h>
#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

#include "core/framework/kv_cache/kv_cache.h"
#include "core/framework/model/graph_eager_context.h"
#include "core/framework/model/model_input_params.h"
#include "core/framework/model_context.h"
#include "core/layers/common/linear.h"
#include "core/layers/mlu/prefill_cp_context.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_indexer.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ops.h"

namespace xllm::layer::qwen4_exp {

struct QsaM34StepMetadata {
  torch::Tensor position;
  torch::Tensor rope_pos;
  torch::Tensor request;
  torch::Tensor table;
  torch::Tensor main_slot;
  int32_t rows = 0;
  int32_t valid = 0;
  int32_t max_visible = 0;
  bool single_h0 = false;
  int32_t num_runs = 0;
};

struct QsaM34StepState {
  std::vector<int32_t> q_seq_lens;
  std::vector<int32_t> kv_seq_lens;
  std::vector<int32_t> kpool_query_lens;
  std::vector<int32_t> host_new_cache_slots;
  std::vector<int32_t> linear_state_ids;
  int32_t actual_num_sequences = 0;
  torch::Tensor positions;
  torch::Tensor block_tables;
  torch::Tensor device_kv_seq_lens;
  torch::Tensor device_new_cache_slots;
  torch::Tensor frequencies;
  int32_t num_sequences = 0;
  int32_t rows = 0;
  bool built = false;
  uint32_t stage_slot = 0;
  std::array<torch::Tensor, 4> host_i64_ring;
  std::array<torch_mlu::MLUEvent, 4> host_i64_events;
  std::array<bool, 4> host_i64_event_recorded = {false, false, false, false};
  torch::Tensor dev_i64_stage;
  // Shared non-graph-pool scratch buffers for MLU Graph captured S1a/S1b/S6
  // projections, reused across all QSA layers and graph buckets.
  torch::Tensor graph_z_buf;
  torch::Tensor graph_proj_buf;
  torch::Tensor graph_attn_buf;
  QsaM34StepMetadata metadata;
};

void reset_qsa_m34_step_state(QsaM34StepState& state,
                              const torch::Tensor& pos,
                              const torch::Tensor& freqs,
                              const ModelInputParams& params,
                              int64_t total_rows);

bool is_qsa_m34_cache(const KVCache& cache, const ModelArgs& args);
void ensure_qsa_m34_metadata(QsaM34StepState& state,
                             const torch::Tensor& key_cache);

torch::Tensor qsa_attention(
    const torch::Tensor& query,
    const torch::Tensor& index_query,
    const KVCache& cache,
    const torch::Tensor& block_table,
    const torch::Tensor& visible,
    const torch::Tensor& norm_weight,
    const ModelArgs& args,
    int64_t eager_visible = -1,
    bool pooled_cache = false,
    GraphEagerContext* eager_context = nullptr,
    std::function<torch::Tensor()> prepare_index_query = {},
    const torch::Tensor& query_offsets = {},
    const torch::Tensor& commit_bounds = {},
    std::function<void()> maintain_dense_cache = {},
    const torch::Tensor& output_gate = {});
}  // namespace xllm::layer::qwen4_exp

namespace xllm::layer {
class Qwen4ExpQSAImpl final : public torch::nn::Module {
 public:
  explicit Qwen4ExpQSAImpl(const ModelContext& context);
  torch::Tensor forward(const torch::Tensor& x,
                        const torch::Tensor& cos,
                        const torch::Tensor& sin,
                        KVCache& cache,
                        const ModelInputParams& params,
                        const prefill_cp::Context* cp = nullptr,
                        qwen4_exp::QsaM34StepState* qsa_m34_state = nullptr);
  void load_state_dict(const StateDict& dict);
  void verify_loaded_weights(const std::string& prefix) const;

 private:
  torch::Tensor forward_m34(const torch::Tensor& x,
                            KVCache& cache,
                            const ModelInputParams& params,
                            qwen4_exp::QsaM34StepState* qsa_m34_state);
  qwen4_exp::GroupedNorm q_norm_, k_norm_;
  ModelArgs args_;
  torch::TensorOptions options_;
  ProcessGroup* tp_group_;
  QKVParallelLinear qkv_proj_{nullptr};
  RowParallelLinear o_proj_{nullptr};
  torch::Tensor q_norm_weight_, k_norm_weight_;
  Qwen4ExpIndexer indexer_{nullptr};
};
TORCH_MODULE(Qwen4ExpQSA);
}  // namespace xllm::layer
