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

#include "core/runtime/musa_pcp_helpers.h"

namespace xllm::musa_pcp {

struct ScopedMusaPcpStepConfigGuard::Impl {
  explicit Impl(const ModelInputParams&) {}
};

ScopedMusaPcpStepConfigGuard::ScopedMusaPcpStepConfigGuard(
    const ModelInputParams& params)
    : impl_(std::make_unique<Impl>(params)) {}

ScopedMusaPcpStepConfigGuard::~ScopedMusaPcpStepConfigGuard() = default;

void populate_musa_pcp_selected_token_idxes(const ForwardInput&,
                                            const ParallelArgs&,
                                            ForwardInput&) {}

void configure_musa_pcp_prefill_target(
    const ForwardInput&,
    const ParallelArgs&,
    ForwardInput&,
    bool* skip_pcp_gather,
    std::vector<int64_t>* pcp_selected_idxes_host,
    bool* is_final_prefill_chunk) {
  *skip_pcp_gather = false;
  *is_final_prefill_chunk = false;
  pcp_selected_idxes_host->clear();
}

void configure_musa_pcp_prefill_draft(bool,
                                      bool,
                                      const std::vector<int64_t>&,
                                      ForwardInput&) {}

bool try_broadcast_musa_prefill_tokens_host(const ParallelArgs&,
                                            Stream&,
                                            torch::Tensor&,
                                            torch::Tensor&) {
  return false;
}

}  // namespace xllm::musa_pcp
