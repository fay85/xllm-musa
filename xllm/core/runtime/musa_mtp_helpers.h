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

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "core/framework/model/model_args.h"
#include "core/framework/model_context.h"
#include "core/framework/parallel_state/parallel_args.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/runtime/forward_params.h"
#include "platform/device.h"
#include "platform/stream.h"

namespace xllm::musa_mtp {

bool try_upload_musa_positions(const torch::Tensor& positions_host,
                               const torch::TensorOptions& device_options,
                               torch::Tensor& positions_out);

void init_musa_speculative_compute_stream(
    const ModelArgs& model_args,
    Device& device,
    std::unique_ptr<Stream>& compute_stream);

void populate_musa_pcp_selected_token_idxes(const ForwardInput& input,
                                            const ParallelArgs& parallel_args,
                                            ForwardInput& processed_input);

void configure_musa_pcp_prefill_target(
    const ForwardInput& input,
    const ParallelArgs& parallel_args,
    ForwardInput& target_input,
    bool* skip_pcp_gather,
    std::vector<int64_t>* pcp_selected_idxes_host,
    bool* is_final_prefill_chunk);

void configure_musa_pcp_prefill_draft(
    bool skip_pcp_gather,
    bool is_final_prefill_chunk,
    const std::vector<int64_t>& pcp_selected_idxes_host,
    ForwardInput& prefill_input);

bool try_broadcast_musa_prefill_tokens_host(const ParallelArgs& parallel_args,
                                            Stream& compute_stream,
                                            torch::Tensor& sampled,
                                            torch::Tensor& sampled_tokens_host);

bool upload_musa_prefill_token_ids(const std::vector<int32_t>& new_token_ids,
                                   const torch::Tensor& positions,
                                   torch::Tensor& token_ids);

bool try_patch_musa_prefill_placeholders(
    const torch::Tensor& sampled,
    const std::vector<int64_t>& draft_placeholder_positions,
    ForwardInput& prefill_input);

void prepare_musa_next_draft_from_accepted_state(
    ForwardInput& draft_input,
    const ForwardInput& block_table_source,
    const torch::Tensor& accepted_tokens,
    const torch::Tensor& accepted_embeddings,
    const torch::Tensor& embedding_placeholder,
    const torch::Tensor& base_positions,
    const torch::Tensor& base_kv_seq_lens,
    bool rebuild_expanded_decode_metadata,
    int32_t block_size);

torch::Tensor extract_musa_target_base_kv_seq_lens(
    const torch::Tensor& validate_kv_seq_lens,
    int64_t batch_size,
    int32_t num_val_tokens,
    bool fallback_chunked_prefill);

bool supports_musa_combined_first_draft(const ParallelArgs& parallel_args,
                                        const ModelArgs& target_args,
                                        const ModelArgs* draft_args,
                                        bool draft_initialized,
                                        const Device& device);

void maybe_attach_musa_recursive_sampling(const ModelContext& draft_context,
                                          bool has_vocab_mapping,
                                          const ParallelArgs& parallel_args,
                                          const ForwardInput& input,
                                          int32_t num_speculative_tokens,
                                          ForwardInput& combined_input);

bool can_use_musa_tp2_sharded_greedy_verify(
    const ParallelArgs& parallel_args,
    const std::vector<double>& synthetic_acceptance_rates,
    const SamplingParameters& sampling_params,
    const SamplingParameters& verify_sampling_params);

class ScopedMusaSkipLmHeadGatherGuard final {
 public:
  explicit ScopedMusaSkipLmHeadGatherGuard(bool skip);
  ~ScopedMusaSkipLmHeadGatherGuard();

  ScopedMusaSkipLmHeadGatherGuard(const ScopedMusaSkipLmHeadGatherGuard&) =
      delete;
  ScopedMusaSkipLmHeadGatherGuard& operator=(
      const ScopedMusaSkipLmHeadGatherGuard&) = delete;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

bool try_musa_tp2_sharded_greedy_verify(
    const ParallelArgs& parallel_args,
    int64_t full_vocab,
    const std::vector<double>& synthetic_acceptance_rates,
    const SamplingParameters& sampling_params,
    const SamplingParameters& verify_sampling_params,
    const torch::Tensor& verify_draft_token_ids,
    ForwardOutput& target_output,
    SampleOutput* sample_output,
    bool* used_sharded_argmax);

}  // namespace xllm::musa_mtp
