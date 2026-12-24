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

#include "core/runtime/mtp_worker_impl.h"

namespace xllm {

void MTPWorkerImpl::populate_prefill_pcp_selected_idxes(const ForwardInput&,
                                                        ForwardInput&) const {}

MTPWorkerImpl::PrefillPcpPlan MTPWorkerImpl::prepare_prefill_pcp_target(
    const ForwardInput&) const {
  return PrefillPcpPlan{};
}

void MTPWorkerImpl::apply_prefill_pcp_draft(const PrefillPcpPlan&,
                                            const PcpHiddenLayout&,
                                            ForwardInput&) const {}

}  // namespace xllm
