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

#include <optional>
#include <vector>

#include "core/runtime/dflash_worker_impl.h"

namespace xllm {

// DSpark = DFlash block-diffusion draft + a low-rank Markov head that adds a
// prefix-dependent bias to each block position's draft logits. It reuses the
// entire DFlash pipeline (prefill, context-K/V injection, validate, cache
// writes).
class DSparkWorkerImpl final : public DFlashWorkerImpl {
 public:
  DSparkWorkerImpl(const ParallelArgs& parallel_args,
                   const torch::Device& device,
                   const runtime::Options& options,
                   WorkerType worker_type = WorkerType::LLM);

  ~DSparkWorkerImpl() override;

 protected:
  void on_draft_model_loaded(const std::string& model_weights_path) override;

  // Build the DSpark query and produce the complete proposal block.
  ForwardOutput run_decode_draft(const ForwardInput& input,
                                 ForwardInput& validate_input) override;

  std::optional<ForwardOutput> step_decode(const ForwardInput& input) override;
  std::optional<ForwardOutput> step_prefill(const ForwardInput& input) override;
  std::optional<ForwardOutput> step_empty(const ForwardInput& input) override;
  bool can_prepare_without_compute_stream_wait(
      const ForwardInput& input) const override;

 private:
  struct LocalSuffixProposal final {
    std::vector<int64_t> tokens;
    std::vector<int32_t> avail;
    int32_t k_stride = 0;
    int32_t rows_with_hit = 0;
    int32_t rows_full_hit = 0;
  };

  bool can_prelaunch_draft_for_init(bool supports_device_inputs) const;
  ForwardOutput execute_draft_query(
      const ForwardInput& input,
      ForwardInput query,
      bool prepared,
      ForwardInput* validate_input = nullptr,
      const LocalSuffixProposal* suffix_proposal = nullptr);

  std::pair<torch::Tensor, torch::Tensor> sample_block(
      const torch::Tensor& base_logits,
      const torch::Tensor& anchor_token_ids,
      const SamplingParameters& sampling_params) const;

  // Backend-isolated DeepSeek-V4.1 MUSA helpers (implemented in
  // dflash/musa_dsv41_spec_ops.cpp; no-op stubs in
  // dflash/default_dsv41_spec_ops.cpp).
  bool try_run_local_suffix_tree_verify(const ForwardInput& input,
                                        ForwardInput& validate_input,
                                        ForwardOutput& draft_output);
  bool should_use_dsv41_single_stream_draft_prepare() const;
  bool configure_dsv41_draft_proposal_mode(const ForwardInput& input,
                                           bool prepared,
                                           bool has_validate_input,
                                           ForwardInput& processed_input) const;
  bool check_fused_tree_draft_output(bool request_tree_proposal,
                                     int32_t batch_size,
                                     const ForwardOutput& draft_output) const;
  void assemble_fused_tree_draft_output(
      const ForwardInput& input,
      const LocalSuffixProposal* suffix_proposal,
      int32_t batch_size,
      int32_t num_speculative_tokens,
      ForwardInput* validate_input,
      ForwardOutput& draft_output);
  void maybe_validate_python_v2_draft_tokens(int32_t num_speculative_tokens,
                                             ForwardOutput& draft_output) const;
  void maybe_release_low_memory_cache_after_prefill() const;
  bool can_verify_tree(const ForwardInput& input) const;

#if defined(USE_MUSA)
  torch::Tensor skip_pin_suf_;
  StreamEventPtr skip_copy_done_;
  torch::Tensor suffix_merge_pin_tokens_;
  torch::Tensor suffix_merge_pin_mode_;
  StreamEventPtr suffix_merge_copy_done_;
  torch::Tensor suffix_merge_dev_tokens_;
  torch::Tensor suffix_merge_dev_mode_;
#endif

  void synchronize_sampled_token_ids(
      torch::Tensor& sampled_token_ids,
      const SamplingParameters& sampling_params) const;
};

}  // namespace xllm
