/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "core/runtime/forward_params.h"

namespace xllm::musa_mtp {

void rebuild_musa_device_draft_paged_metadata(ForwardInput& draft_input,
                                              int64_t block_size);

bool apply_musa_next_draft_inputs(ForwardInput& draft_input,
                                  const ForwardInput& block_table_source,
                                  const torch::Tensor& accepted_tokens,
                                  const torch::Tensor& accepted_embeddings,
                                  const torch::Tensor& embedding_placeholder,
                                  const torch::Tensor& base_positions,
                                  const torch::Tensor& base_kv_seq_lens,
                                  int32_t block_size);

}  // namespace xllm::musa_mtp
