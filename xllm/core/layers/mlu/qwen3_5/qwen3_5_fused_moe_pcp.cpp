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

#include <algorithm>

#include "core/layers/mlu/prefill_cp_context.h"
#include "core/layers/mlu/qwen3_5/qwen3_5_fused_moe.h"

namespace xllm::layer {

torch::Tensor Qwen3_5FusedMoEImpl::forward_pcp(
    const torch::Tensor& input,
    const prefill_cp::Context& context) {
  experts_->ensure_weights_verified();
  if (parallel_args().ep_size() == 1) {
    return forward_experts(input, /*enable_all2all_communication=*/false);
  }
  CHECK_EQ(parallel_args().ep_size(), parallel_args().world_size());
  CHECK_EQ(parallel_args().moe_tp_group_->world_size(), 1);
  // Expert weights remain globally sharded. Gather only the HC-reduced MoE
  // input; shared experts operate on local rows. The hierarchical reduction
  // sums distinct expert partitions over TP, then scatters across CP.
  auto current_stream = xllm::Device(input.device()).current_stream();
  routed_stream()->wait_stream(*current_stream);
  shared_stream()->wait_stream(*current_stream);
  parallel_state::GatherAsyncCtx pending;
  {
    auto stream_guard = routed_stream()->set_stream_guard();
    input.record_stream(routed_stream()->get_stream()->unwrap());
    pending = parallel_state::launch_gather(
        input, context.cp_group, context.geometry.tokens_per_rank);
  }
  torch::Tensor shared;
  if (has_shared()) {
    auto stream_guard = shared_stream()->set_stream_guard();
    input.record_stream(shared_stream()->get_stream()->unwrap());
    shared = forward_shared(input);
  }
  current_stream->wait_stream(*routed_stream());
  if (pending.stacked.defined()) {
    pending.stacked.record_stream(current_stream->get_stream()->unwrap());
  }
  auto gathered = parallel_state::finish_gather(std::move(pending));
  gathered.record_stream(current_stream->get_stream()->unwrap());
  const auto route = prep_route(gathered);
  torch::Tensor routed;
  if (has_shared_input_smooth()) {
    auto [values, scales] = experts_->quantize_rows(gathered);
    routed = experts_->forward(values, route, gathered.scalar_type(), scales);
  } else {
    routed = experts_->forward(gathered, route, gathered.scalar_type());
  }
  routed = parallel_state::reduce(routed, parallel_args().tp_group_);
  const int64_t max_rows =
      *std::max_element(context.geometry.tokens_per_rank.begin(),
                        context.geometry.tokens_per_rank.end());
  const int64_t peers = context.cp_group->world_size();
  auto padded = torch::zeros({peers, max_rows, input.size(1)}, input.options());
  int64_t begin = 0;
  for (int32_t rank = 0; rank < peers; ++rank) {
    const int64_t rows = context.geometry.tokens_per_rank[rank];
    padded[rank].narrow(0, 0, rows).copy_(routed.narrow(0, begin, rows));
    begin += rows;
  }
  auto output = torch::empty({max_rows, input.size(1)}, input.options());
  context.cp_group->reduce_scatter(padded.flatten(0, 1), output);
  output = output.narrow(0, 0, input.size(0));
  if (shared.defined()) {
    current_stream->wait_stream(*shared_stream());
    shared.record_stream(current_stream->get_stream()->unwrap());
    output = output + shared;
  }
  return output;
}

}  // namespace xllm::layer
