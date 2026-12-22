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

#include <algorithm>
#include <optional>
#include <utility>

#include "core/framework/config/scheduler_config.h"
#include "core/platform/platform.h"

#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::musa_pcp {

struct ScopedMusaPcpStepConfigGuard::Impl {
  explicit Impl(const ModelInputParams& params) {
    if (!Platform::is_musa()) {
      return;
    }
    kernel::musa::MusaPcpStepConfig cfg;
    cfg.skip_pcp_gather = params.skip_pcp_gather;
    cfg.pcp_input_is_sharded = params.pcp_input_is_sharded;
    cfg.defer_pcp_state_sync = params.defer_pcp_state_sync;
    cfg.is_final_prefill_chunk = params.is_final_prefill_chunk;
    cfg.selected_token_idxes = params.pcp_selected_token_idxes_host;
    scope.emplace(std::move(cfg));
  }

  std::optional<kernel::musa::ScopedMusaPcpStepConfig> scope;
};

ScopedMusaPcpStepConfigGuard::ScopedMusaPcpStepConfigGuard(
    const ModelInputParams& params)
    : impl_(std::make_unique<Impl>(params)) {}

ScopedMusaPcpStepConfigGuard::~ScopedMusaPcpStepConfigGuard() = default;

void populate_musa_pcp_selected_token_idxes(const ForwardInput& input,
                                            const ParallelArgs& parallel_args,
                                            ForwardInput& processed_input) {
  if (Platform::is_musa() && parallel_args.cp_size() == 2 &&
      !input.input_params.meta.is_graph_warmup &&
      input.input_params.meta.num_sequences == 1 &&
      input.sampling_params.selected_token_idxes.defined() &&
      input.sampling_params.selected_token_idxes.is_cpu() &&
      input.sampling_params.selected_token_idxes.numel() > 0 &&
      input.sampling_params.selected_token_idxes.numel() <= 16) {
    torch::Tensor cpu_t =
        input.sampling_params.selected_token_idxes.to(torch::kLong)
            .contiguous();
    const int64_t* ptr = cpu_t.data_ptr<int64_t>();
    processed_input.input_params.pcp_selected_token_idxes_host.assign(
        ptr, ptr + cpu_t.numel());
  }
}

void configure_musa_pcp_prefill_target(
    const ForwardInput& input,
    const ParallelArgs& parallel_args,
    ForwardInput& target_input,
    bool* skip_pcp_gather,
    std::vector<int64_t>* pcp_selected_idxes_host,
    bool* is_final_prefill_chunk) {
  *skip_pcp_gather = false;
  *is_final_prefill_chunk = false;
  pcp_selected_idxes_host->clear();
  if (!Platform::is_musa()) {
    return;
  }
  const bool has_selected_tokens =
      input.sampling_params.selected_token_idxes.defined();
  const int64_t max_chunk_tokens = ::xllm::SchedulerConfig::get_instance()
                                       .max_tokens_per_chunk_for_prefill();
  *pcp_selected_idxes_host = input.input_params.pcp_selected_token_idxes_host;
  if (pcp_selected_idxes_host->empty() && has_selected_tokens &&
      input.sampling_params.selected_token_idxes.is_cpu() &&
      input.sampling_params.selected_token_idxes.numel() > 0 &&
      input.sampling_params.selected_token_idxes.numel() <= 16) {
    torch::Tensor cpu_t =
        input.sampling_params.selected_token_idxes.to(torch::kLong)
            .contiguous();
    const int64_t* ptr = cpu_t.data_ptr<int64_t>();
    pcp_selected_idxes_host->assign(ptr, ptr + cpu_t.numel());
  }
  if (pcp_selected_idxes_host->empty() && has_selected_tokens &&
      input.input_params.meta.num_sequences == 1 &&
      input.sampling_params.selected_token_idxes.numel() == 1 &&
      input.token_ids.defined() && input.token_ids.numel() > 0) {
    pcp_selected_idxes_host->push_back(input.token_ids.numel() - 1);
  }
  const bool can_skip_pcp_gather_selected =
      parallel_args.cp_size() == 2 && has_selected_tokens &&
      !input.input_params.meta.is_graph_warmup &&
      input.input_params.meta.num_sequences == 1 &&
      !pcp_selected_idxes_host->empty();
  *skip_pcp_gather = (parallel_args.cp_size() > 1 && !has_selected_tokens &&
                      input.input_params.meta.num_sequences == 1 &&
                      max_chunk_tokens > 0 && input.token_ids.defined() &&
                      input.token_ids.numel() == max_chunk_tokens) ||
                     can_skip_pcp_gather_selected;
  const bool defer_pcp_state_sync =
      parallel_args.cp_size() == 2 && !input.input_params.meta.is_graph_warmup;
  *is_final_prefill_chunk =
      has_selected_tokens && !input.input_params.meta.is_graph_warmup;
  if (*skip_pcp_gather) {
    target_input.input_params.skip_pcp_gather = true;
    target_input.input_params.pcp_selected_token_idxes_host =
        *pcp_selected_idxes_host;
  }
  if (defer_pcp_state_sync) {
    target_input.input_params.defer_pcp_state_sync = true;
  }
  if (*is_final_prefill_chunk) {
    target_input.input_params.is_final_prefill_chunk = true;
  }
}

void configure_musa_pcp_prefill_draft(
    bool skip_pcp_gather,
    bool is_final_prefill_chunk,
    const std::vector<int64_t>& pcp_selected_idxes_host,
    ForwardInput& prefill_input) {
  if (!Platform::is_musa()) {
    return;
  }
  if (skip_pcp_gather) {
    prefill_input.input_params.skip_pcp_gather = true;
    prefill_input.input_params.pcp_input_is_sharded = true;
    if (prefill_input.sampling_params.selected_token_idxes.defined()) {
      prefill_input.input_params.pcp_selected_token_idxes_host =
          pcp_selected_idxes_host;
    } else {
      prefill_input.input_params.pcp_selected_token_idxes_host.clear();
    }
  }
  if (is_final_prefill_chunk) {
    prefill_input.input_params.is_final_prefill_chunk = true;
  }
}

bool try_broadcast_musa_prefill_tokens_host(
    const ParallelArgs& parallel_args,
    Stream& compute_stream,
    torch::Tensor& sampled,
    torch::Tensor& sampled_tokens_host) {
  auto* tp_group = parallel_args.tp_group_;
  auto* cp_group = parallel_args.cp_group_;
  const bool has_tp_peer = parallel_args.tp_size() == 2 &&
                           tp_group != nullptr && tp_group->world_size() == 2;
  if (!Platform::is_musa() || (parallel_args.tp_size() != 1 && !has_tp_peer) ||
      parallel_args.cp_size() != 2 || cp_group == nullptr ||
      cp_group == tp_group || !sampled.defined() || sampled.numel() <= 0) {
    return false;
  }
  constexpr int32_t root_rank = 0;
  const bool is_tp_root = !has_tp_peer || tp_group->rank() == root_rank;
  const bool is_cp_root = cp_group->rank() == root_rank;
  const bool is_root = is_tp_root && is_cp_root;
  if (is_root && sampled.dim() == 1 && sampled.numel() <= 64 &&
      (sampled.scalar_type() == torch::kInt64 ||
       sampled.scalar_type() == torch::kInt32)) {
    thread_local torch::Tensor prefill_tok_bcast_i64;
    thread_local torch::Tensor prefill_tok_bcast_i32;
    torch::Tensor& pool = sampled.scalar_type() == torch::kInt64
                              ? prefill_tok_bcast_i64
                              : prefill_tok_bcast_i32;
    if (!pool.defined() || pool.numel() < sampled.numel()) {
      pool = torch::empty(
          {std::max<int64_t>(64, sampled.numel())},
          sampled.options().device(torch::kCPU).pinned_memory(true));
    }
    sampled_tokens_host = pool.narrow(0, 0, sampled.numel());
  } else {
    sampled_tokens_host =
        torch::empty(sampled.sizes(),
                     sampled.options().device(torch::kCPU).pinned_memory(true));
  }
  if (is_root) {
    sampled_tokens_host.copy_(sampled, /*non_blocking=*/true);
    // Sync only compute_stream on global root so TCPStore broadcast
    // never stalls behind async checkpoints or non-root rank tails.
    compute_stream.synchronize();
  }
  const bool tp_ok = !has_tp_peer || tp_group->try_broadcast_host_metadata(
                                         sampled_tokens_host, root_rank);
  const bool cp_ok = tp_ok && cp_group->try_broadcast_host_metadata(
                                  sampled_tokens_host, root_rank);
  if (!cp_ok) {
    sampled_tokens_host = torch::Tensor();
    return false;
  }
  if (!is_root) {
    sampled.copy_(sampled_tokens_host, /*non_blocking=*/true);
  }
  return true;
}

}  // namespace xllm::musa_pcp
