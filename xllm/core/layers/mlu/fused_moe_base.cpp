/* Copyright 2025-2026 The xLLM Authors.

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

// FusedMoE Base path implementation (AllReduce communication mode)
// This file contains the Base path methods extracted from fused_moe.cpp

#include <glog/logging.h>

#include <algorithm>
#include <limits>

#include "core/layers/mlu/fused_moe.h"
#include "framework/core/MLUStream.h"
#include "framework/parallel_state/parallel_state.h"
#include "kernels/mlu/bangc/include/qwen_moe_decode.h"
#include "kernels/ops_api.h"
#include "layers/common/dp_utils.h"
#include "util/tensor_helper.h"

namespace xllm {
namespace layer {

torch::Tensor pad_expert_rows(const torch::Tensor& rows,
                              const std::vector<int32_t>& counts,
                              int64_t padded) {
  const int64_t total = static_cast<int64_t>(counts.size()) * padded;
  if (total == rows.size(0)) {
    return rows;
  }
  auto output = torch::zeros({total, rows.size(1)}, rows.options());
  int64_t offset = 0;
  for (size_t rank = 0; rank < counts.size(); ++rank) {
    const int64_t count = counts[rank];
    if (count == 0) {
      continue;
    }
    output.narrow(0, static_cast<int64_t>(rank) * padded, count)
        .copy_(rows.narrow(0, offset, count));
    offset += count;
  }
  return output;
}
torch::Tensor FusedMoEImpl::forward_gathered_experts(
    const torch::Tensor& hidden_states,
    const std::vector<int32_t>& tokens_per_rank,
    const std::optional<torch::Tensor>& input_ids) {
  experts_->ensure_weights_verified();
  CHECK(!enable_result_reduction_)
      << "CP AllGather owns the expert output reduction";
  CHECK_EQ(hidden_states.dim(), 2);
  CHECK_EQ(hidden_states.size(1), hidden_size_);
  CHECK(hidden_states.is_floating_point());
  ProcessGroup* ep_group =
      parallel_args_.ep_size() > 1 ? parallel_args_.moe_ep_group_ : tp_pg_;
  CHECK(ep_group != nullptr);
  CHECK_EQ(tokens_per_rank.size(), ep_group->world_size());
  const int64_t local_rows = hidden_states.size(0);
  CHECK_EQ(local_rows, tokens_per_rank[ep_group->rank()]);
  int64_t total_rows = 0;
  int32_t max_rows = 0;
  for (int32_t count : tokens_per_rank) {
    CHECK_GE(count, 0);
    total_rows += count;
    max_rows = std::max(max_rows, count);
  }
  CHECK_LE(total_rows, std::numeric_limits<int32_t>::max());
  if (use_a8_quant_) {
    CHECK(experts_->input_smooth_checked())
        << "INT8 CP AllGather input smooth must be validated during weight "
           "loading";
  }
  if (total_rows == 0) {
    return hidden_states.clone();
  }

  // Preserve other supported input dtypes on the unquantized transport path.
  const bool use_int8_gather = has_shared_input_smooth();

  // Pack routing metadata into one collective. Reinterpret IDs to preserve
  // every INT32 bit; the collective performs no floating-point arithmetic.
  const int64_t metadata_width = 2 * topk_ + (use_int8_gather ? 1 : 0);
  torch::Tensor metadata =
      torch::empty({local_rows, metadata_width},
                   hidden_states.options().dtype(torch::kFloat32));
  torch::Tensor local_hidden = hidden_states;
  torch::Tensor gathered_input = hidden_states;
  if (local_rows > 0) {
    RouteInfo route = prep_route(local_hidden, input_ids);
    metadata.slice(1, 0, topk_).copy_(route.reduce_weight);
    view_as_dtype(metadata, torch::kInt32)
        .slice(1, topk_, 2 * topk_)
        .copy_(route.expert_id);
    if (use_int8_gather) {
      gathered_input = std::get<0>(experts_->quantize_rows(
          local_hidden, std::nullopt, metadata.select(1, 2 * topk_)));
    }
  } else if (use_int8_gather) {
    gathered_input = torch::empty({0, hidden_size_},
                                  hidden_states.options().dtype(torch::kChar));
  }

  auto pending_hidden =
      parallel_state::launch_gather(gathered_input, ep_group, tokens_per_rank);
  auto pending_metadata =
      parallel_state::launch_gather(metadata, ep_group, tokens_per_rank);
  torch::Tensor shared_out;
  if (local_rows > 0) {
    shared_out = forward_shared(hidden_states);
  }
  torch::Tensor global_hidden =
      parallel_state::finish_gather(std::move(pending_hidden));
  torch::Tensor global_metadata =
      parallel_state::finish_gather(std::move(pending_metadata));
  RouteInfo global_route;
  global_route.reduce_weight = global_metadata.slice(1, 0, topk_).contiguous();
  global_route.expert_id = view_as_dtype(global_metadata, torch::kInt32)
                               .slice(1, topk_, 2 * topk_)
                               .contiguous();
  std::optional<torch::Tensor> input_scale = std::nullopt;
  if (use_int8_gather) {
    input_scale = global_metadata.select(1, 2 * topk_);
  }
  torch::Tensor routed_out = experts_->forward(
      global_hidden, global_route, hidden_states.scalar_type(), input_scale);

  // Equal shards are already rank-major and ready for ReduceScatter. Ragged
  // shards need only one padded allocation, with no concatenation temporaries.
  auto rs_input = pad_expert_rows(routed_out, tokens_per_rank, max_rows);
  torch::Tensor output = parallel_state::reduce_scatter(rs_input, ep_group)
                             .narrow(0, 0, local_rows);
  if (shared_out.defined()) {
    output.add_(shared_out);
  }
  return output;
}

void FusedMoEImpl::final_comm_allreduce(torch::Tensor& final_hidden_states,
                                        const torch::Tensor& hidden_states,
                                        const std::vector<int32_t>& dp_rows) {
  torch::Tensor shared_expert_output;
  torch::Tensor shared_logits;
  const int64_t rows = hidden_states.dim() == 2 ? hidden_states.size(0) : 0;
  const auto compatible = [&hidden_states](const torch::Tensor& x) {
    return x.defined() && x.device() == hidden_states.device() &&
           x.scalar_type() == torch::kBFloat16 && x.dim() == 2 &&
           x.sizes() == hidden_states.sizes() && x.is_contiguous();
  };
  // Communication Step 3: AllReduce for non-all2all communication
  // shared experts can be parallelized with the final communication step
  // during moe computation.
  auto current_stream = device_.current_stream();
  routed_stream_->wait_stream(*current_stream);
  {
    torch::StreamGuard stream_guard = routed_stream_->set_stream_guard();
    if (tp_pg_->world_size() > 1) {
      final_hidden_states = parallel_state::reduce(final_hidden_states, tp_pg_);
    }
    if (parallel_args_.ep_size() > 1) {
      final_hidden_states = parallel_state::reduce(
          final_hidden_states, parallel_args_.moe_ep_group_);
    }
  }

  if (n_shared_experts_ > 0 && hidden_states.numel() > 0) {
    shared_stream_->wait_stream(*current_stream);
    torch::StreamGuard stream_guard = shared_stream_->set_stream_guard();
    // Compute both projections on the shared stream while the reduction runs.
    if (is_qwen4_model_ && hidden_states.size(1) == hidden_size_ &&
        parallel_args_.cp_size() == 1 && parallel_args_.dp_size() == 1 &&
        !use_a8_quant_ && dp_rows.empty() && compatible(hidden_states) &&
        compatible(final_hidden_states) &&
        hidden_states.device().type() == torch::kPrivateUse1 &&
        kernel::mlu::bangc::supports_qwen_moe_shared_add(
            rows,
            hidden_size_,
            topk_,
            num_total_experts_,
            parallel_args_.ep_size(),
            parallel_args_.world_size(),
            hidden_states.get_device()) &&
        shared_.gate && !mega_) {
      shared_expert_output = shared_.mlp(hidden_states);
      shared_logits = shared_.gate->forward(hidden_states);
    } else {
      shared_expert_output = forward_shared(hidden_states);
    }
    shared_expert_output =
        shared_expert_output.reshape({-1, shared_expert_output.size(-1)});
  }

  // join for parallelization
  current_stream->wait_stream(*routed_stream_);
  if (!dp_rows.empty()) {
    final_hidden_states = slice_selected_moe_output(
        std::move(final_hidden_states), dp_rows, parallel_args_);
  }
  if (shared_expert_output.defined()) {
    current_stream->wait_stream(*shared_stream_);
    shared_expert_output.record_stream(current_stream->get_stream()->unwrap());
    if (shared_logits.defined()) {
      shared_logits.record_stream(current_stream->get_stream()->unwrap());
      if (compatible(shared_expert_output) && shared_logits.dim() == 2 &&
          shared_logits.size(0) == rows && shared_logits.size(1) == 1 &&
          shared_logits.is_contiguous() &&
          shared_logits.scalar_type() == torch::kBFloat16 &&
          shared_logits.device() == hidden_states.device()) {
        kernel::mlu::bangc::qwen_moe_shared_add(
            torch_mlu::getCurrentMLUStream(hidden_states.get_device()).stream(),
            shared_logits.data_ptr(),
            shared_expert_output.data_ptr(),
            final_hidden_states.data_ptr(),
            static_cast<int32_t>(rows),
            static_cast<int32_t>(hidden_size_));
        return;
      }
      shared_expert_output =
          torch::sigmoid(shared_logits) * shared_expert_output;
    }
    final_hidden_states += shared_expert_output;
  }
}

torch::Tensor FusedMoEImpl::forward_experts_base(
    const torch::Tensor& hidden_states,
    const std::optional<RouteInfo>& route_info,
    const std::optional<torch::Tensor>& input_ids) {
  torch::IntArrayRef hidden_states_shape = hidden_states.sizes();
  torch::ScalarType hidden_states_dtype = hidden_states.dtype().toScalarType();
  torch::Tensor hidden_states_2d =
      hidden_states.reshape({-1, hidden_states.size(-1)});

  RouteInfo route = get_route(hidden_states_2d,
                              /*enable_all2all_communication=*/false,
                              route_info,
                              input_ids);

  torch::Tensor final_hidden_states;
  if (has_shared_input_smooth()) {
    auto [values, scales] = experts_->quantize_rows(hidden_states_2d);
    final_hidden_states =
        experts_->forward(values, route, hidden_states_dtype, scales);
  } else {
    final_hidden_states =
        experts_->forward(hidden_states_2d, route, hidden_states_dtype);
  }

  // reshape the final hidden states to the original shape
  final_hidden_states = final_hidden_states.reshape(hidden_states_shape);

  if (!enable_result_reduction_) {
    return final_hidden_states;
  }

  final_comm_allreduce(final_hidden_states, hidden_states);

  return final_hidden_states;
}

}  // namespace layer
}  // namespace xllm
