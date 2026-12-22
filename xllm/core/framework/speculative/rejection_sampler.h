/* Copyright 2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <vector>

#include "core/framework/sampling/sampling_params.h"

namespace xllm {

SampleOutput rejection_sample(
    const SamplingParameters& sampling_params,
    const torch::Tensor& draft_token_ids,
    const torch::Tensor& draft_logits,
    const torch::Tensor& target_logits,
    const torch::Tensor& target_hidden_states = {},
    const std::vector<double>& synthetic_acceptance_rates = {});

SampleOutput rejection_sample_greedy_tokens(
    const SamplingParameters& sampling_params,
    const torch::Tensor& draft_token_ids,
    const torch::Tensor& target_token_ids,
    const torch::Tensor& target_hidden_states = {},
    const std::vector<double>& synthetic_acceptance_rates = {});

}  // namespace xllm
