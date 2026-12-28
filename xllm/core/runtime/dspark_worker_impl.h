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

#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "runtime/adaptive_greedy_q.h"
#include "runtime/dflash/dflash_worker_impl.h"
#include "util/suffix_decoding_cache.h"

namespace xllm {

class ProcessGroup;

// DSpark = DFlash block-diffusion draft + a low-rank Markov head that adds a
// prefix-dependent bias to each block position's draft logits. It reuses the
// entire DFlash pipeline (prefill, context-K/V injection, validate, cache
// writes).
class DSparkWorkerImpl final : public DFlashWorkerImpl {
 public:
  DSparkWorkerImpl(const ParallelArgs& parallel_args,
                   const torch::Device& device,
                   const runtime::Options& options,
                   WorkerType worker_type);

  ~DSparkWorkerImpl() override;

  // Load the draft weights, then (for reduced-vocabulary drafts) precompute the
  // draft-to-target id map from the checkpoint's ``d2t`` table.
  bool init_model(const std::string& model_weights_path,
                  int32_t random_seed,
                  MasterStatus master_status) override;

  // Opt-in B>21 <=128-row verify/draft contract clamp (keeps Q=k+1 even to
  // avoid 2^B odd-Q parity decode-graph explosion).
  static int32_t safe_row128_spec_k(int32_t batch_size,
                                    int32_t cand_k,
                                    bool guard_enabled);

 protected:
  // N-wide query block: anchor (slot 0) carries the last real token and
  // predicts the first draft token; every position is a prediction. DFlash's
  // prepare_query_inputs reads this hook to pick the block layout.
  bool sample_from_anchor() const override { return true; }
  bool allow_fast_query_prep(const ForwardInput& input,
                             const ForwardInput& query_input) const override;

  // Build the DSpark query and produce the complete proposal block.
  DraftBlock run_decode_draft(const ForwardInput& input,
                              ForwardInput& validate_input) override;

  std::optional<ForwardOutput> step_decode(const ForwardInput& input) override;
  std::optional<ForwardOutput> step_prefill(const ForwardInput& input) override;
  std::optional<ForwardOutput> step_empty(const ForwardInput& input) override;
  bool can_prepare_without_compute_stream_wait(
      const ForwardInput& input) const override;

 private:
  bool can_prelaunch_draft_for_init(bool supports_device_inputs) const;
  bool can_prelaunch_draft_for_this_step(const ForwardInput& input) const;
  DraftBlock run_decode_draft_from_pending(const ForwardInput& input,
                                           const std::vector<int64_t>& rows);
  DraftBlock execute_draft_query(const ForwardInput& input,
                                 ForwardInput query,
                                 bool prepared,
                                 ForwardInput* validate_input = nullptr,
                                 int32_t val_num_spec_override = -1);  // W8R_EXEC_DRAFT_OV

  struct BlockSample {
    DraftProposal proposal;
    torch::Tensor confidence_probs;
  };

  BlockSample sample_block(const torch::Tensor& base_logits,
                           const torch::Tensor& last_hidden,
                           const torch::Tensor& anchor_token_ids,
                           const SamplingParameters& sampling_params) const;

  void synchronize_sampled_token_ids(
      torch::Tensor& sampled_token_ids,
      const SamplingParameters& sampling_params) const;

  ProcessGroup* sampling_process_group_ = nullptr;

  // draft-id -> target-id map (hot_token_id[i] = d2t[i] + i), precomputed from
  // the checkpoint's ``d2t`` table. Undefined for full-vocabulary drafts, in
  // which case no remapping is applied.
  torch::Tensor hot_token_id_;

  // W8M-1: 100% Per-Request Local Suffix-Tree (max_cached_requests=0 -> ZERO global/cross-request cache!)
  void on_decode_accepted_tokens(
      const ForwardInput& input,
      const torch::Tensor& accepted_tokens_cpu) override;
  void update_local_suffix_prefill(const ForwardInput& input);

  bool local_suffix_enabled_ = false;
  bool local_suffix_skip_draft_ = true;
  int32_t local_suffix_min_match_ = 3;
  float local_suffix_max_factor_ = 2.0f;
  std::unique_ptr<SuffixDecodingCache> local_suffix_cache_;
  std::unordered_map<std::string, std::vector<int32_t>> local_suffix_recent_;
  std::unordered_set<std::string> local_suffix_active_;
  std::vector<int32_t> last_step_suf_rows_;
  int64_t suf_stat_steps_ = 0;
  int64_t suf_stat_skip_draft_ = 0;
  int64_t suf_stat_dyn_k_steps_ = 0;
  int64_t suf_stat_row_hits_ = 0;
  int64_t suf_stat_row_total_ = 0;
  int64_t suf_stat_suf_acc_ = 0;
  int64_t suf_stat_suf_prop_ = 0;
  int64_t suf_stat_dsp_acc_ = 0;
  int64_t suf_stat_dsp_prop_ = 0;

  // Wave 7: Strictly per-request adaptive greedy Q=6 -> Q=8/10 tracker
  // (opt-in via XLLM_DSV41_W7_ADAPTIVE_GREEDY_Q=1, default off).
  AdaptiveGreedyQTracker adaptive_greedy_q_;
};

}  // namespace xllm
