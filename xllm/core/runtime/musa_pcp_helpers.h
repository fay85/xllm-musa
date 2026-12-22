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

#include "core/framework/model/model_input_params.h"
#include "core/framework/parallel_state/parallel_args.h"
#include "core/runtime/forward_params.h"
#include "platform/stream.h"

namespace xllm::musa_pcp {

class ScopedMusaPcpStepConfigGuard final {
 public:
  explicit ScopedMusaPcpStepConfigGuard(const ModelInputParams& params);
  ~ScopedMusaPcpStepConfigGuard();

  ScopedMusaPcpStepConfigGuard(const ScopedMusaPcpStepConfigGuard&) = delete;
  ScopedMusaPcpStepConfigGuard& operator=(const ScopedMusaPcpStepConfigGuard&) =
      delete;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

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

}  // namespace xllm::musa_pcp
