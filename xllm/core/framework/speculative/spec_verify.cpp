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

#include <glog/logging.h>

#include <memory>

#include "framework/sampling/rejection_sampler.h"
#include "runtime/forward_params.h"

namespace xllm::spec_verify {

void check_target_masks(const ForwardOutput& target_output,
                        const torch::Tensor& filter_mask,
                        const torch::Tensor& filter_bitmask) {
  if (filter_bitmask.defined()) {
    CHECK(target_output.filter_bitmask_applied_to_logits)
        << "packed target logits must be filtered by the target sampler";
  } else if (filter_mask.defined()) {
    CHECK(target_output.filter_mask_applied_to_logits)
        << "dense target logits must be filtered by the target sampler";
  }
}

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

  torch::Tensor precomp_probs;
  if (target_output.sample_output.probs.defined() &&
      target_output.sample_output.probs.scalar_type() == torch::kFloat32 &&
      target_output.sample_output.probs.dim() == 2 &&
      target_output.sample_output.probs.size(0) ==
          target_logits.size(0) * target_logits.size(1) &&
      target_output.sample_output.probs.size(1) == target_logits.size(2)) {
    precomp_probs = target_output.sample_output.probs
                        .view(target_logits.sizes())
                        .slice(/*dim=*/1, /*start=*/0, /*end=*/target_logits.size(1) - 1);
  }
  SampleOutput sample_output =
      rejection_sampler->forward(draft_proposal.coerce_to(bonus_token_ids),
                                 target_logits,
                                 bonus_token_ids,
                                 /*mask_out_rejected_tokens=*/true,
                                 precomp_probs);

  const torch::Tensor& embeddings = target_output.sample_output.embeddings;
  sample_output.embeddings = embeddings.view(
      {target_logits.size(0), target_logits.size(1), embeddings.size(-1)});
  return sample_output;
}

}  // namespace xllm::spec_verify
