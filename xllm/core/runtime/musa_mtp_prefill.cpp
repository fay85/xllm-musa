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

#include <algorithm>

#include "core/framework/config/scheduler_config.h"
#include "core/platform/platform.h"
#include "core/runtime/mtp_worker_impl.h"

namespace xllm {
namespace {

bool is_all_final_prefill_chunk(const ModelInputParams& params) {
  if (params.meta.is_graph_warmup || params.meta.num_sequences <= 0) {
    return false;
  }
  const auto& extra_token_ids = params.embedding.extra_token_ids;
  if (extra_token_ids.size() !=
      static_cast<size_t>(params.meta.num_sequences)) {
    return false;
  }
  return std::all_of(extra_token_ids.begin(),
                     extra_token_ids.end(),
                     [](int32_t token_id) { return token_id == -1; });
}

void copy_host_selected_token_idxes(const torch::Tensor& selected_idxes,
                                    std::vector<int64_t>* out) {
  if (!selected_idxes.defined() || !selected_idxes.is_cpu() ||
      selected_idxes.numel() <= 0 || selected_idxes.numel() > 16) {
    return;
  }
  torch::Tensor cpu_t = selected_idxes.to(torch::kLong).contiguous();
  const int64_t* ptr = cpu_t.data_ptr<int64_t>();
  out->assign(ptr, ptr + cpu_t.numel());
}

}  // namespace

void MTPWorkerImpl::populate_prefill_pcp_selected_idxes(
    const ForwardInput& input,
    ForwardInput& processed_input) const {
  if (!Platform::is_musa() || parallel_args_.cp_size() != 2 ||
      input.input_params.meta.is_graph_warmup ||
      input.input_params.meta.num_sequences != 1) {
    return;
  }
  std::vector<int64_t> selected_host;
  copy_host_selected_token_idxes(input.sampling_params.selected_token_idxes,
                                 &selected_host);
  if (selected_host.empty()) {
    return;
  }
  if (!processed_input.input_params.parallel.pcp_step_info.has_value()) {
    processed_input.input_params.parallel.pcp_step_info.emplace();
  }
  processed_input.input_params.parallel.pcp_step_info
      ->selected_token_idxes_host = std::move(selected_host);
}

MTPWorkerImpl::PrefillPcpPlan MTPWorkerImpl::prepare_prefill_pcp_target(
    const ForwardInput& input) const {
  PrefillPcpPlan plan;
  if (!Platform::is_musa() || parallel_args_.cp_size() != 2 ||
      input.input_params.meta.is_graph_warmup) {
    return plan;
  }
  plan.active = true;
  if (input.input_params.parallel.pcp_step_info.has_value()) {
    plan.selected_token_idxes_host =
        input.input_params.parallel.pcp_step_info->selected_token_idxes_host;
  }
  const bool has_selected_tokens =
      input.sampling_params.selected_token_idxes.defined();
  if (plan.selected_token_idxes_host.empty() && has_selected_tokens &&
      input.input_params.meta.num_sequences == 1) {
    copy_host_selected_token_idxes(input.sampling_params.selected_token_idxes,
                                   &plan.selected_token_idxes_host);
  }
  const int64_t max_chunk_tokens = ::xllm::SchedulerConfig::get_instance()
                                       .max_tokens_per_chunk_for_prefill();
  const bool can_skip_selected = has_selected_tokens &&
                                 input.input_params.meta.num_sequences == 1 &&
                                 !plan.selected_token_idxes_host.empty();
  plan.allow_skip_gather =
      (!has_selected_tokens && input.input_params.meta.num_sequences == 1 &&
       max_chunk_tokens > 0 && input.token_ids.defined() &&
       input.token_ids.numel() == max_chunk_tokens) ||
      can_skip_selected;
  plan.is_final_prefill_chunk = is_all_final_prefill_chunk(input.input_params);

  plan.target_input.emplace(input);
  PcpStepInfo step_info;
  step_info.allow_skip_gather = plan.allow_skip_gather;
  step_info.defer_state_sync = true;
  step_info.is_final_prefill_chunk = plan.is_final_prefill_chunk;
  step_info.selected_token_idxes_host = plan.selected_token_idxes_host;
  step_info.input_embedding_layout = PcpHiddenLayout{};
  plan.target_input->input_params.parallel.pcp_step_info = std::move(step_info);
  return plan;
}

void MTPWorkerImpl::apply_prefill_pcp_draft(
    const PrefillPcpPlan& plan,
    const PcpHiddenLayout& target_hidden_layout,
    ForwardInput& prefill_input) const {
  if (!plan.active) {
    return;
  }
  // Draft prefill does not need logit gathering under MUSA CP2.
  prefill_input.sampling_params.selected_token_idxes = torch::Tensor();
  PcpStepInfo step_info;
  step_info.allow_skip_gather = plan.allow_skip_gather;
  step_info.defer_state_sync = false;
  step_info.is_final_prefill_chunk = plan.is_final_prefill_chunk;
  step_info.input_embedding_layout = target_hidden_layout;
  prefill_input.input_params.parallel.pcp_step_info = std::move(step_info);
}

}  // namespace xllm
