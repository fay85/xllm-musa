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

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/framework/config/speculative_config.h"
#include "core/framework/kv_cache_transfer/kv_cache_transfer.h"
#include "core/framework/kv_cache_transfer/kv_transfer_completion.h"
#include "core/framework/model/model_args.h"
#include "core/framework/speculative/embedding_cache.h"
#include "core/runtime/draft_model_spec_worker_impl.h"
#include "core/runtime/llm_worker_impl.h"
#include "core/util/utils.h"
#if defined(USE_MUSA)
#include "core/runtime/dsv41_sample_verify_graph.h"
#endif

namespace xllm {

namespace dflash_detail {

// Draft sampling params: clear the sequence-level constraint masks (drafts
// sample unconstrained; the per-position verify rows enforce the grammar)
// while keeping every other sampling setting (do_sample, penalties, greedy)
// intact. Do NOT reuse prepare_query_inputs' params - those also force greedy
// and repeat the parameter rows for the expanded draft positions.
inline SamplingParameters make_draft_sampling_params(
    const SamplingParameters& params) {
  SamplingParameters out = params;
  out.filter_bitmask = torch::Tensor();
  out.filter_mask = torch::Tensor();
  return out;
}

torch::Tensor cpu_int_vec_to_device(const std::vector<int32_t>& values,
                                    const Device& device);

}  // namespace dflash_detail

// DFlash/DFlash2 proposal XFIA platform and execution-mode eligibility.
// Final prelaunch admission also checks KV layout and model capabilities.
bool enable_dflash_proposal_xfia(const torch::Device& device,
                                 const runtime::Options& options);

class DFlashWorkerImpl : public DraftModelSpecWorkerImpl {
 public:
  // VLM deployments must pass their real worker type so the target builds
  // the multimodal pipeline; see the constructor definition for the silent
  // failure it prevents. The argument is mandatory: omitting it is a compile
  // error, so call sites cannot silently fall back to a text-only target.
  DFlashWorkerImpl(const ParallelArgs& parallel_args,
                   const torch::Device& device,
                   const runtime::Options& options,
                   WorkerType worker_type = WorkerType::LLM);

  ~DFlashWorkerImpl() override;

 protected:
  ProcessGroup* sampling_process_group_;

  void apply_target_model_overrides(ModelArgs& args) const override;
  void apply_draft_model_overrides(ModelArgs& args) const override;
  void on_target_model_loaded() override;
  void on_draft_model_loaded(const std::string& model_weights_path) override;

  bool can_prepare_without_compute_stream_wait(
      const ForwardInput& input) const override;
  bool can_prepare_device_draft_inputs(const ForwardInput& input) const;
  void prepare_target_metadata(ForwardInput& validate_input);
  struct PendingBatchMapping {
    std::vector<int64_t> rows;
    std::vector<int64_t> new_anchor_tokens;
    std::vector<int64_t> new_positions;
  };
  std::pair<ForwardInput, torch::Tensor> prepare_pending_draft_query(
      const ForwardInput& input,
      const PendingBatchMapping& mapping);
  std::optional<ForwardOutput> step_prefill(const ForwardInput& input) override;

  std::optional<ForwardOutput> step_decode(const ForwardInput& input) override;

  std::optional<ForwardOutput> step_empty(const ForwardInput& input) override;

  // The default idle path retires both forwards before returning. A subclass
  // that defers this wait must retain their inputs until the target is ready.
  virtual void finish_empty_decode(const ForwardInput& input,
                                   ForwardOutput& output,
                                   std::optional<ForwardOutput>& draft_output);

  virtual ForwardOutput run_decode_draft(const ForwardInput& input,
                                         ForwardInput& validate_input);
  virtual ForwardOutput run_decode_draft_from_pending(
      const ForwardInput& input,
      const PendingBatchMapping& mapping);

  virtual void prepare_validate_output_async(const ForwardInput& input);
  virtual void finalize_validate_output_async(const ForwardInput& input,
                                              SampleOutput output,
                                              ForwardOutput& target_output);
  PendingBatchMapping build_batch_to_pending_row_mapping(
      const ForwardInput& input) const;
  void commit_pending_context();
  void retire_async_output();

  // DFlash/DFlash2 drafts are standalone full-attention models, so they cannot
  // follow the target's kv_split sharding: every rank keeps a full replica of
  // the context and one logical block owns kv_split physical pages. Drafters
  // that share the target's architecture (MTP, DSpark) keep the default 1.
  int64_t draft_replicated_block_pages() const override {
    return SpeculativeConfig::draft_replicated_block_pages(
        options_.speculative_algorithm(),
        parallel_args_.kv_split_size_effective());
  }

  // Shared with subclasses (DSpark): build the N/N+1-wide draft query block and
  // the target validate input. A DSpark override of run_decode_draft calls both
  // before its draft forward.
  void prepare_decode_input(ForwardInput& input);
  void prepare_query_inputs(const ForwardInput& input,
                            ForwardInput& query_input);
  void prepare_validate_inputs(const ForwardInput& input,
                               ForwardInput& validate_input,
                               bool dsv41_tree_verify = false);
  std::optional<ForwardOutput> run_validate(const ForwardInput& input,
                                            ForwardInput& validate_input,
                                            ForwardOutput& draft_output,
                                            bool async_output);

  // A replicated draft pool stores kv_split physical pages per logical block,
  // so the draft's own block table has to be expanded to address them. The
  // decode input builder uses the logical slot arithmetic against the
  // expanded table with the physical dim it still resolves to the
  // draft's flat cache index (logical_block * kv_split + page_in_block).
  // No-op when the draft follows the target's kv_split sharding.
  void expand_draft_block_tables(ModelInputParams& input_params) const;

  // Mirrors sampled tokens to rank 0 when configured so every rank commits
  // the same prefix. No-op for a single rank.
  void maybe_broadcast_spec_tokens(torch::Tensor& tokens);

  struct PendingContext {
    std::vector<int32_t> embedding_ids;
    std::vector<std::string> request_ids;
    std::vector<std::string> sample_sequence_ids;
    torch::Tensor anchors;
    torch::Tensor accepted_host;
    torch::Tensor embeddings;
    torch::Tensor next_positions;
    StreamEventPtr d2h_ready;
    StreamEventPtr context_ready;
  };

  bool async_output_enabled_ = false;
  bool proposal_xfia_enabled_ = false;
  bool proposal_attention_enabled_ = false;
  bool draft_prelaunch_enabled_for_init_ = false;
  std::optional<PendingContext> pending_context_;
  // One idle step's inputs; retired only after the following step is queued.
  ForwardOutput idle_decode_output_;
  torch::Tensor prepared_base_positions_;
  torch::Tensor prepared_context_block_table_;
  StreamEventPtr prepared_context_ready_;
  std::vector<torch::Tensor> consumed_context_tensors_;

 private:
  torch::Tensor draft_block_table(const ModelInputParams& params,
                                  int64_t stride = 1) const;
  torch::Tensor draft_cache_slots(const torch::Tensor& blocks,
                                  const torch::Tensor& positions,
                                  bool circular) const;
  std::optional<ForwardOutput> run_forward(WorkerImpl& worker,
                                           const ForwardInput& input);

  ForwardOutput execute_greedy_draft_query(ForwardInput query, bool prepared);
  BatchForwardType draft_batch_forward_type() const {
    return draft_impl_->context_.get_model_args().draft_query_uses_decode()
               ? BatchForwardType::DECODE
               : BatchForwardType::CHUNKED_PREFILL;
  }

  void update_decode_step_input(
      ForwardInput& input,
      const std::vector<EmbeddingCache::DecodeState>& last_states) const;

  KvPushFailureIds write_context_kv(
      const ForwardInput& input,
      const torch::Tensor& context_hidden,
      const torch::Tensor& positions_device,
      const torch::Tensor& new_cache_slots_device,
      std::vector<PendingKVTransfer>* pending_kv_transfers = nullptr);

  KvPushFailureIds write_target_context_to_cache(
      const ForwardInput& input,
      const SampleOutput& validate_output);

  // Builds per-position JSON grammar validation states for the target verify
  // rows from the sequence-level states and the drafted block: advances each
  // state across the block (freezing at the first illegal draft token) and
  // attaches the resulting TARGET-phase bitmask to `validate_input`.
  // `draft_tokens_host` is a CPU copy of the [batch, N] drafted block;
  // draft_tokens_ready fences its D2H copy without draining later work.
  void prepare_json_validation_states(const ForwardInput& input,
                                      const torch::Tensor& draft_tokens_host,
                                      const StreamEventPtr& draft_tokens_ready,
                                      ForwardInput& validate_input);

 protected:
  int64_t expected_context_hidden_size_ = 0;

  bool uses_block_parallel_draft_decode() const;

  // Backend-isolated DeepSeek-V4.1 MUSA speculative helpers (implemented in
  // dflash/musa_dsv41_spec_ops.cpp; no-op stubs in
  // dflash/default_dsv41_spec_ops.cpp).
  bool use_single_stream_spec_prepare() const;
  bool should_use_cache_only_prefill(const ForwardInput& input) const;
  bool should_skip_unused_dsv41_embedding_cache() const;
  bool try_narrow_dsv41_prefill_context_tail(
      const ForwardInput& processed_target_input,
      const torch::Tensor& embeddings,
      const torch::Tensor& restore_index,
      const torch::Tensor& draft_context_rows,
      int64_t& full_prefill_tokens,
      bool& is_compact_prefill_tail,
      torch::Tensor& wkv_emb,
      torch::Tensor& wkv_pos,
      torch::Tensor& context_cache_slots);
  void maybe_remap_prefill_bootstrap_idxes(
      bool is_compact_prefill_tail,
      const ModelInputParams& params,
      int64_t embeddings_rows,
      torch::Tensor& selected_for_bootstrap) const;
  bool should_use_per_request_spec_verify(const ForwardInput& input,
                                          bool dsv41_tree_verify) const;
  void strip_redundant_penalty_history_for_validate(
      ForwardInput& prepared_input) const;
  bool should_expand_dsv41_verify_sampling(
      const ForwardInput& validate_input) const;
  bool try_fast_dspark_query_prepare(const ForwardInput& input,
                                     ForwardInput& query_input) const;
  void configure_deferred_sample_verify_gate(
      const ForwardInput& input,
      ForwardInput& validate_input,
      const ForwardOutput& draft_output,
      const torch::Tensor& draft_token_ids,
      int64_t num_sequences,
      int64_t num_verify_tokens,
      bool async_output,
      bool has_json_states) const;
  bool try_run_dsv41_deferred_sample_verify(
      const ForwardInput& input,
      const ForwardInput& validate_input,
      const ForwardOutput& draft_output,
      const torch::Tensor& verify_draft_token_ids,
      ForwardOutput& target_output,
      int64_t num_sequences,
      int64_t num_verify_tokens,
      bool async_output,
      bool has_json_states,
      SampleOutput& val_output,
      torch::Tensor& branch_wins);
  void maybe_update_gpu_penalty_table_accepted(const SampleOutput& val_output,
                                               int64_t num_sequences);
  bool maybe_finish_dsv41_validate_output(const ForwardInput& validate_input,
                                          SampleOutput& val_output,
                                          const torch::Tensor& branch_wins,
                                          int64_t num_sequences,
                                          int64_t num_verify_tokens,
                                          bool async_output);
  bool try_stage_accepted_context_fast(
      const torch::Tensor& flat_embeddings,
      const std::vector<int64_t>& accepted_idxes,
      const std::vector<int32_t>& positions,
      const std::vector<int32_t>& new_cache_slots,
      int64_t batch_size,
      torch::Tensor& context_hidden,
      torch::Tensor& positions_device,
      torch::Tensor& new_cache_slots_device);

#if defined(USE_MUSA)
  struct AcceptedCtxPinRing final {
    torch::Tensor idx_slots[8];
    torch::Tensor ps_slots[8];
    uint32_t seq = 0;
  };
  bool can_preslice_tp8_verify_hidden(const torch::Tensor& hidden,
                                      int64_t rows) const;
  torch::Tensor preslice_tp8_verify_embeddings(
      const torch::Tensor& target_hidden,
      int64_t num_sequences,
      int64_t num_verify_tokens,
      const torch::Tensor& flat_rows = torch::Tensor(),
      bool clone_fallback = true,
      bool allow_preslice = true) const;
  torch::Tensor prepare_gpu_penalty_table_for_step(const SamplingParameters& sp,
                                                   int64_t batch_size,
                                                   int64_t v_local,
                                                   int64_t vocab_offset,
                                                   const torch::Device& dev);
  DeepseekV41SampleVerifyGraph sample_verify_graph_;
  bool last_step_deferred_emb_copy_ = false;
  torch::Tensor penalty_table_;
  torch::Tensor last_step_penalty_slots_dev_;
  torch::Tensor next_tokens_pin_;
  torch::Tensor branch_wins_pin_;
  AcceptedCtxPinRing accepted_ctx_pin_ring_;
#endif

 private:
  int32_t draft_query_width_ = 0;
  int32_t mask_token_id_ = -1;
};

}  // namespace xllm
