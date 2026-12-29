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

#include <torch/types.h>

#include <cstdint>
#include <utility>

namespace xllm {
enum class SamplingMode : int8_t;
struct SamplingPenalties;
}  // namespace xllm

namespace xllm::kernel::musa {

torch::Tensor random_sample(const torch::Tensor& logits,
                            const torch::Tensor& do_sample);

// Target rows include the bonus position. Missing draft logits mean
// deterministic proposals. Invalid IDs or empty draft distributions use
// target-only recovery; an entirely masked target keeps the first-token argmax
// tie break.
torch::Tensor rejection_sample(const torch::Tensor& target_logits,
                               const torch::Tensor& draft_token_ids,
                               const torch::Tensor& draft_logits,
                               SamplingMode mode,
                               const torch::Tensor& do_sample);

bool sampling_logits_supported(const torch::Tensor& logits);

bool apply_small_top_k(torch::Tensor& logits,
                       const torch::Tensor& top_k,
                       const torch::Tensor& top_p,
                       int64_t host_max_top_k);

void apply_top_k_top_p(torch::Tensor& logits,
                       const torch::Tensor& temperatures,
                       const torch::Tensor& top_k,
                       const torch::Tensor& top_p,
                       int64_t param_repeat);

void apply_sampling_penalties(torch::Tensor& logits,
                              const SamplingPenalties& params);

bool row_argmax_supported(const torch::Tensor& input);

torch::Tensor row_argmax(const torch::Tensor& input,
                         const torch::Tensor& column_ids = torch::Tensor());

std::pair<torch::Tensor, torch::Tensor> row_argmax_with_values(
    const torch::Tensor& input,
    const torch::Tensor& column_ids = torch::Tensor());

torch::Tensor greedy_spec_accept(const torch::Tensor& global_argmax,
                                 const torch::Tensor& draft_token_ids);

// Applies packed int32/int64 token bitmask [batch, (vocab + 31) / 32] to
// contiguous 2-D logits [batch, vocab] in-place, adding `disallowed_mask`
// only where a bit is zero. Returns false if inputs are unsupported.
bool apply_token_bitmask_inplace(torch::Tensor& logits,
                                 const torch::Tensor& bitmask,
                                 float disallowed_mask = -1.0e9F);

}  // namespace xllm::kernel::musa
