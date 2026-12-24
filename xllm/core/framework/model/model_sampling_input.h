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

#include "core/framework/sampling/sampling_params.h"

namespace xllm {

struct ModelSamplingInput {
  SamplingParameters parameters;
  int32_t num_draft_steps = 1;
  bool return_draft_logits = false;
  bool return_confidence = false;
  bool allow_tree_proposal = false;
  bool enable_probabilistic_draft = false;
  torch::Tensor verify_draft_token_ids;
  bool verify_tree = false;
  torch::Tensor gumbel_noise;
};

}  // namespace xllm
