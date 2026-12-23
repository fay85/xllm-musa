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

#include "core/runtime/dflash_worker_impl.h"
#include "core/runtime/dspark_worker_impl.h"

namespace xllm {

bool DFlashWorkerImpl::use_single_stream_spec_prepare() const { return false; }

bool DFlashWorkerImpl::should_use_cache_only_prefill(
    const ForwardInput& /*input*/) const {
  return false;
}

bool DFlashWorkerImpl::should_skip_unused_dsv41_embedding_cache() const {
  return false;
}

bool DFlashWorkerImpl::try_narrow_dsv41_prefill_context_tail(
    const ForwardInput& /*processed_target_input*/,
    const torch::Tensor& /*embeddings*/,
    const torch::Tensor& /*restore_index*/,
    const torch::Tensor& /*draft_context_rows*/,
    int64_t& /*full_prefill_tokens*/,
    bool& /*is_compact_prefill_tail*/,
    torch::Tensor& /*wkv_emb*/,
    torch::Tensor& /*wkv_pos*/,
    torch::Tensor& /*context_cache_slots*/) {
  return false;
}

void DFlashWorkerImpl::maybe_remap_prefill_bootstrap_idxes(
    bool /*is_compact_prefill_tail*/,
    const ModelInputParams& /*params*/,
    int64_t /*embeddings_rows*/,
    torch::Tensor& /*selected_for_bootstrap*/) const {}

bool DFlashWorkerImpl::should_use_per_request_spec_verify(
    const ForwardInput& /*input*/,
    bool dsv41_tree_verify) const {
  return target_is_hybrid_recurrent_ || dsv41_tree_verify;
}

void DFlashWorkerImpl::strip_redundant_penalty_history_for_validate(
    ForwardInput& /*prepared_input*/) const {}

bool DFlashWorkerImpl::should_expand_dsv41_verify_sampling(
    const ForwardInput& /*validate_input*/) const {
  return false;
}

bool DFlashWorkerImpl::try_fast_dspark_query_prepare(
    const ForwardInput& /*input*/,
    ForwardInput& /*query_input*/) const {
  return false;
}

void DFlashWorkerImpl::configure_deferred_sample_verify_gate(
    const ForwardInput& /*input*/,
    ForwardInput& /*validate_input*/,
    const ForwardOutput& /*draft_output*/,
    const torch::Tensor& /*draft_token_ids*/,
    int64_t /*num_sequences*/,
    int64_t /*num_verify_tokens*/,
    bool /*async_output*/,
    bool /*has_json_states*/) const {}

bool DFlashWorkerImpl::try_run_dsv41_deferred_sample_verify(
    const ForwardInput& /*input*/,
    const ForwardInput& /*validate_input*/,
    const ForwardOutput& /*draft_output*/,
    const torch::Tensor& /*verify_draft_token_ids*/,
    ForwardOutput& /*target_output*/,
    int64_t /*num_sequences*/,
    int64_t /*num_verify_tokens*/,
    bool /*async_output*/,
    bool /*has_json_states*/,
    SampleOutput& /*val_output*/,
    torch::Tensor& /*branch_wins*/) {
  return false;
}

void DFlashWorkerImpl::maybe_update_gpu_penalty_table_accepted(
    const SampleOutput& /*val_output*/,
    int64_t /*num_sequences*/) {}

bool DFlashWorkerImpl::maybe_finish_dsv41_validate_output(
    const ForwardInput& /*validate_input*/,
    SampleOutput& /*val_output*/,
    const torch::Tensor& /*branch_wins*/,
    int64_t /*num_sequences*/,
    int64_t /*num_verify_tokens*/,
    bool /*async_output*/) {
  return false;
}

bool DFlashWorkerImpl::try_stage_accepted_context_fast(
    const torch::Tensor& /*flat_embeddings*/,
    const std::vector<int64_t>& /*accepted_idxes*/,
    const std::vector<int32_t>& /*positions*/,
    const std::vector<int32_t>& /*new_cache_slots*/,
    int64_t /*batch_size*/,
    torch::Tensor& /*context_hidden*/,
    torch::Tensor& /*positions_device*/,
    torch::Tensor& /*new_cache_slots_device*/) {
  return false;
}

bool DSparkWorkerImpl::try_run_local_suffix_tree_verify(
    const ForwardInput& /*input*/,
    ForwardInput& /*validate_input*/,
    ForwardOutput& /*draft_output*/) {
  return false;
}

bool DSparkWorkerImpl::should_use_dsv41_single_stream_draft_prepare() const {
  return false;
}

bool DSparkWorkerImpl::configure_dsv41_draft_proposal_mode(
    const ForwardInput& /*input*/,
    bool /*prepared*/,
    bool /*has_validate_input*/,
    ForwardInput& /*processed_input*/) const {
  return false;
}

bool DSparkWorkerImpl::check_fused_tree_draft_output(
    bool /*request_tree_proposal*/,
    int32_t /*batch_size*/,
    const ForwardOutput& /*draft_output*/) const {
  return false;
}

void DSparkWorkerImpl::assemble_fused_tree_draft_output(
    const ForwardInput& /*input*/,
    const LocalSuffixProposal* /*suffix_proposal*/,
    int32_t /*batch_size*/,
    int32_t /*num_speculative_tokens*/,
    ForwardInput* /*validate_input*/,
    ForwardOutput& /*draft_output*/) {}

void DSparkWorkerImpl::maybe_validate_python_v2_draft_tokens(
    int32_t /*num_speculative_tokens*/,
    ForwardOutput& /*draft_output*/) const {}

void DSparkWorkerImpl::maybe_release_low_memory_cache_after_prefill() const {}

bool DSparkWorkerImpl::can_verify_tree(const ForwardInput& /*input*/) const {
  return false;
}

}  // namespace xllm
