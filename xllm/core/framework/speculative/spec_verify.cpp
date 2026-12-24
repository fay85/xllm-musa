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

#include "core/framework/speculative/spec_verify.h"

#include <memory>

#include "framework/sampling/rejection_sampler.h"
#include "runtime/forward_params.h"

namespace xllm::spec_verify {

SampleOutput run_rejection_sampling(const SamplerPolicy& policy,
                                    const DraftProposal& draft_proposal,
                                    const torch::Tensor& target_logits,
                                    const ForwardOutput& target_output,
                                    const torch::Tensor& bonus_token_ids,
                                    bool enable_fused_kernel) {
  auto rejection_sampler =
      std::make_unique<RejectionSampler>(policy.do_sample,
                                         policy.all_random_sample,
                                         policy.all_greedy_sample,
                                         target_output.logprobs,
                                         target_output.max_top_logprobs,
                                         enable_fused_kernel);

  torch::Tensor topk_values;
  torch::Tensor topk_indices;
  const auto& t_so = target_output.sample_output;
  if (!target_output.logprobs && t_so.topk_values.defined() &&
      t_so.topk_indices.defined()) {
    const int64_t b = target_logits.size(0);
    const int64_t v = target_logits.size(1);
    if (t_so.topk_values.dim() == 3 && t_so.topk_values.size(0) == b &&
        t_so.topk_values.size(1) == v) {
      topk_values = t_so.topk_values;
      topk_indices = t_so.topk_indices;
    } else if (t_so.topk_values.dim() == 2 &&
               t_so.topk_values.size(0) == b * v) {
      const int64_t k = t_so.topk_values.size(1);
      topk_values = t_so.topk_values.view({b, v, k});
      topk_indices = t_so.topk_indices.view({b, v, k});
    }
  }
  SampleOutput sample_output =
      rejection_sampler->forward(draft_proposal.coerce_to(bonus_token_ids),
                                 target_logits,
                                 bonus_token_ids,
                                 /*mask_out_rejected_tokens=*/true,
                                 topk_values,
                                 topk_indices);

  const torch::Tensor& embeddings = target_output.sample_output.embeddings;
  sample_output.embeddings = embeddings.view(
      {target_logits.size(0), target_logits.size(1), embeddings.size(-1)});
  return sample_output;
}

}  // namespace xllm::spec_verify
