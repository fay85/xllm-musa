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

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "core/framework/parallel_state/parallel_state.h"
#include "core/framework/speculative/embedding_cache.h"
#include "framework/kv_cache_transfer/kv_cache_transfer.h"
#include "runtime/draft_model_spec_worker_impl.h"

namespace xllm {

// MTP (Multi-Token Prediction) speculative worker.
// Uses a draft model to generate proposals, then validates with target model.
// Eagle3WorkerImpl inherits from this class.
class MTPWorkerImpl : public DraftModelSpecWorkerImpl {
 public:
  MTPWorkerImpl(const ParallelArgs& parallel_args,
                const torch::Device& device,
                const runtime::Options& options,
                WorkerType worker_type = WorkerType::LLM);

  ~MTPWorkerImpl() override;

 protected:
  static runtime::Options draft_options(const runtime::Options& options);
  MTPWorkerImpl(const ParallelArgs& parallel_args,
                const torch::Device& device,
                const runtime::Options& options,
                runtime::Options draft_options,
                WorkerType worker_type = WorkerType::LLM);

  void apply_target_model_overrides(ModelArgs& args) const override;
  void apply_draft_model_overrides(ModelArgs& args) const override;
  void on_target_model_loaded() override;
  void on_draft_model_loaded(const std::string& model_weights_path) override;

  // MTP composite: leaves own model-specific NPU input preparation.
  bool owns_npu_parallel_input_prepare() const override;

  void prepare_work_before_execute(const ForwardInput& input,
                                   ForwardInput& processed_input) override;

  std::optional<ForwardOutput> step_prefill(const ForwardInput& input) override;
  std::optional<ForwardOutput> step_decode(const ForwardInput& inputs) override;
  std::optional<ForwardOutput> step_empty(const ForwardInput& inputs) override;

  void fill_validate_input_from_draft_outputs(
      const ForwardInput& input,
      const std::vector<ForwardOutput>& draft_outputs,
      ForwardInput& validate_input);
  std::optional<ForwardOutput> run_validate(
      const ForwardInput& input,
      const std::vector<ForwardOutput>& draft_outputs,
      ForwardInput& validate_input);

  std::optional<ForwardOutput> run_forward(WorkerImpl& worker,
                                           const ForwardInput& input,
                                           Stream& prepare_stream,
                                           ForwardInput& processed_input);

  SampleOutput validate(SamplingParameters sampling_params,
                        const std::vector<ForwardOutput>& draft_outputs,
                        ForwardOutput& target_output,
                        const std::vector<uint8_t>& invalid_draft);

  virtual void check_draft_input_embedding(const torch::Tensor& /*embedding*/,
                                           const std::string& /*phase*/) const {
  }

  // PD separation: placeholder size for empty embedding slot. Default: 1x
  // hidden_size. Eagle3 overrides to 3 * target_hidden_size.
  int64_t get_embedding_placeholder_size() const override;
  KVCacheShape draft_kv_cache_shape(
      const KVCacheShape& target_kv_cache_shape) const override;

  // prepare inputs for draft model at Prefill phase.
  void prepare_prefill_inputs(const ForwardInput& input,
                              ForwardInput& prefill_inputs);
  void prepare_draft_sampling(SamplingParameters& sampling_params) const;
  bool supports_explicit_spec_verify_replay_update() const;
  bool should_use_explicit_spec_verify_replay_update(
      const ForwardInput& input) const;
  int64_t spec_verify_block_table_width(
      const torch::Tensor& block_tables) const;
  void ensure_spec_verify_control_block_table(ModelInputParams& params,
                                              bool fixed_width);
  bool use_device_draft(const ForwardInput& input) const;
  // Multiaxis RoPE positions can include a prompt-dependent offset and do not
  // identify the corresponding KV cache length.
  bool positions_are_decoupled_from_kv_length() const;
  void prepare_empty_validate_inputs(const ForwardInput& inputs,
                                     ForwardInput& validate_inputs);
  // Prepare target validate input from cached target context.
  void prepare_validate_inputs(const ForwardInput& inputs,
                               ForwardInput& validate_inputs,
                               bool static_graph_tasks_prepared = false,
                               bool record_ready_event = true);
  bool prepare_static_mtp_graph_tasks_before_final_draft(
      const ForwardInput& input);

  // prepare inputs for draft model at Decode phase.
  void prepare_draft_inputs(const ForwardInput& inputs,
                            ForwardInput& draft_inputs,
                            int32_t position_offset);

  void update_decode_step_input(
      ForwardInput& input,
      const std::vector<EmbeddingCache::DecodeState>& last_states) const;

  // Build draft-side input from cached target context at decode step start.
  void prepare_draft_extend_inputs(
      const ForwardInput& base_input,
      const std::vector<EmbeddingCache::DecodeState>& last_states,
      ForwardInput& extend_input);
  parallel_state::GatherAsyncCtx launch_draft_counts(int32_t num_tokens,
                                                     bool warmup) const;
  void prepare_draft_batch(ModelInputParams& params,
                           parallel_state::GatherAsyncCtx gathered,
                           const std::vector<int32_t>& valid_query_tokens);

  class TargetState final {
   public:
    torch::Tensor accepted_tokens_;
    torch::Tensor accepted_embeddings_;
    torch::Tensor base_positions_;
    torch::Tensor base_kv_seq_lens_;
    void prepare_target_verify(ForwardInput& validate_input,
                               int32_t block_size) const;
  };

  struct PendingTargetContext {
    std::vector<int32_t> embedding_ids;
    std::vector<std::string> request_ids;
    TargetState device_state;
    torch::Tensor accepted_tokens_host;
    std::vector<size_t> failed_rows;
    StreamEventPtr ready_event;
  };

  struct PendingDraftContext {
    std::vector<int32_t> dp_global_token_nums;
    std::vector<int32_t> raw_dp_global_token_nums;
    std::vector<uint64_t> dp_global_batch_generations;
    ForwardOutput output;
    ForwardInput prepared_input;
  };

  torch::Tensor acquire_accepted_tokens_host_buffer(
      const torch::Tensor& accepted_tokens);
  bool device_target_context_ready_for_batch(const ForwardInput& input) const;
  void flush_pending_target_context();
  // Synchronize and drop any pending draft prelaunch (no-op when none). Shared
  // by step_empty()'s early-exit and MUSA fast-path cleanup.
  void drain_pending_draft_contexts();
  bool can_prelaunch_next_first_draft(const ForwardInput& input) const;
  void advance_first_draft_template(ForwardInput& input) const;
  void submit_pending_first_draft(const ForwardInput& batch_identity_input,
                                  ForwardInput draft_input);
  bool reuse_prelaunched_first_draft(const ForwardInput& input);
  ForwardOutput consume_prelaunched_first_draft(ForwardInput& prepared_input);
  void prepare_draft_from_pending_target(
      ForwardInput& draft_input,
      const ForwardInput& block_table_source);

 private:
  struct PrefillPcpPlan {
    std::optional<ForwardInput> target_input;
    bool active = false;
    bool allow_skip_gather = false;
    bool is_final_prefill_chunk = false;
    std::vector<int64_t> selected_token_idxes_host;
  };

  void populate_prefill_pcp_selected_idxes(const ForwardInput& input,
                                           ForwardInput& processed_input) const;
  PrefillPcpPlan prepare_prefill_pcp_target(const ForwardInput& input) const;
  void apply_prefill_pcp_draft(const PrefillPcpPlan& plan,
                               const PcpHiddenLayout& target_hidden_layout,
                               ForwardInput& prefill_input) const;
  void assign_draft_extend_indices(SamplingParameters& sampling,
                                   bool graph,
                                   int32_t num_sequences,
                                   int32_t prefix_width,
                                   int32_t num_query_tokens,
                                   const std::vector<int32_t>& selected,
                                   const torch::TensorOptions& idx_options);

 protected:
  // Rejection sampling produces accepted state on the compute stream.  Keep
  // that state device-resident so the next overlap task can be fully enqueued
  // without waiting for target verification to finish.
  std::optional<PendingTargetContext> pending_target_context_;
  // Rows whose target context this worker cleared because their sequence
  // failed json_object validation. Under schedule overlap such a row can be
  // dispatched once more before the failure reaches the scheduler, so decode
  // state validation must not abort on it.
  std::unordered_map<int32_t, std::string> cleared_target_contexts_;
  std::vector<int32_t> device_context_ready_embedding_ids_;
  std::vector<std::string> device_context_ready_request_ids_;
  std::vector<torch::Tensor> accepted_tokens_host_pool_;
  torch::Tensor accepted_tokens_host_buffer_;
  // Model-managed KV layouts do not publish a primary block table. Expanded
  // verification still needs a zero-filled host control table, so retain one
  // pinned allocation and expose a row view for each batch.
  torch::Tensor spec_verify_control_block_table_buffer_;
  std::optional<PendingDraftContext> pending_draft_context_;

  bool device_draft_ = false;
  bool continuous_drafts_ = false;
  bool requires_primary_table_ = false;
  // Target hidden size captured when the target loads;
  // get_embedding_placeholder_size() falls back to it for the placeholder width
  // when impl_ is unavailable.
  int32_t embedding_size_ = 0;

  using DraftArangeKey =
      std::tuple<int32_t, int32_t, int32_t, int32_t, int32_t>;
  std::map<DraftArangeKey, std::pair<torch::Tensor, torch::Tensor>>
      draft_arange_cache_;

#if defined(USE_NPU)
  torch::Tensor graph_token_ids_;
  // Stable-address sources consumed by the target ACL graph's leading input
  // update. The existing H2D preparation overlaps with the final draft, so no
  // extra graph-external D2D launch is introduced.
  torch::Tensor spec_verify_attention_host_buffer_;
  torch::Tensor spec_verify_attention_device_buffer_;
  uint64_t spec_verify_attention_buffer_capacity_ = 0;
  std::shared_ptr<int> spec_verify_attention_buffer_owner_ =
      std::make_shared<int>(0);

  torch::Tensor mtp_validate_greedy_indices_;
#endif
};
}  // namespace xllm
