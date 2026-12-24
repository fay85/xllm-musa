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

#include "core/layers/mlu/mega_moe_executor.h"

#include <glog/logging.h>

#include <utility>

#include "framework/parallel_state/parallel_state.h"

namespace xllm::layer {
namespace bangc = kernel::mlu::bangc;
namespace {

constexpr int64_t kMaxSharedRows = 512;
constexpr int64_t kMaxSharedIntermediate = 768;
constexpr int64_t kSharedAlignment = 64;

bangc::MegaMoeDtype mega_dtype(int64_t bits) {
  if (bits == 16) {
    return bangc::MegaMoeDtype::BF16;
  }
  return bits == 4 ? bangc::MegaMoeDtype::W4A8 : bangc::MegaMoeDtype::W8A8;
}

std::optional<torch::Tensor> gate_weight(const SharedExpert& shared) {
  if (shared.gate) {
    return shared.gate->weight;
  }
  return std::nullopt;
}

void attach_shared(bangc::MegaMoeForwardParams& params,
                   const MluDenseMLPImpl::SharedWeights& weights,
                   const SharedExpert& shared) {
  params.sh_w13 = weights.gate_up;
  params.sh_w2 = weights.down;
  params.sh_w13_scale = weights.gate_up_scale;
  params.sh_w2_scale = weights.down_scale;
  params.sh_input_smooth = weights.input_smooth;
  params.sh_act_smooth = weights.act_smooth;
  params.sh_gate_w = gate_weight(shared);
}

}  // namespace

torch::Tensor weight_shared_output(SharedExpert& shared,
                                   const torch::Tensor& rows,
                                   const torch::Tensor& output) {
  return shared.gate ? torch::sigmoid(shared.gate->forward(rows)) * output
                     : output;
}

bool MegaMoeExecutor::supported(const MegaMoeConfig& config,
                                torch::Device device,
                                int64_t group_size) {
  return bangc::supports_mega_moe(device,
                                  config.hidden_size,
                                  config.intermediate_size,
                                  config.total_experts,
                                  config.total_experts / config.ep_size,
                                  config.topk,
                                  config.ep_size,
                                  mega_dtype(config.weight_bits),
                                  group_size);
}

MegaMoeExecutor::MegaMoeExecutor(const MegaMoeConfig& config,
                                 const ParallelArgs& parallel,
                                 RoutedExperts& experts,
                                 MoEGate gate,
                                 Stream& routed_stream,
                                 Stream& shared_stream)
    : config_(config),
      ep_group_(parallel.moe_ep_group_),
      rank_(ep_group_ ? ep_group_->rank() : 0),
      dp_compatible_(
          ep_group_ && parallel.dp_local_process_group_ &&
          parallel.dp_size() == config.ep_size && parallel.cp_size() == 1 &&
          (!parallel.tp_group_ || parallel.tp_group_->world_size() == 1) &&
          parallel.dp_local_process_group_->world_size() == config.ep_size &&
          parallel.dp_local_process_group_->rank() == rank_),
      experts_(experts),
      gate_(std::move(gate)),
      routed_stream_(routed_stream),
      shared_stream_(shared_stream) {}

std::optional<MegaMoeExecutor::Inputs> MegaMoeExecutor::inputs() const {
  auto routing = gate_->packed_routing();
  auto weights = experts_.mega_moe_weights();
  if (!routing || !weights) {
    return std::nullopt;
  }
  return Inputs{std::move(*routing), std::move(*weights)};
}

std::optional<MluDenseMLPImpl::SharedWeights> MegaMoeExecutor::shared_weights(
    const SharedExpert& shared) const {
  const int64_t width = config_.intermediate_size;
  if (!shared.mlp || config_.shared_experts != 1 || width <= 0 ||
      width > kMaxSharedIntermediate || width % kSharedAlignment != 0 ||
      2 * width > config_.hidden_size) {
    return std::nullopt;
  }
  return shared.mlp->shared_expert_weights(config_.weight_bits != 16);
}

torch::Tensor MegaMoeExecutor::pack(const torch::Tensor& rows,
                                    int64_t padded,
                                    const Inputs& inputs) const {
  const auto& gate = inputs.routing;
  return bangc::mega_gate_forward(rows,
                                  gate.weight,
                                  gate.bias,
                                  inputs.weights.input_smooth,
                                  padded,
                                  config_.topk,
                                  gate.sigmoid
                                      ? bangc::MegaGateScoring::SIGMOID
                                      : bangc::MegaGateScoring::SOFTMAX,
                                  gate.normalize,
                                  gate.scale,
                                  config_.weight_bits != 16);
}

MegaMoeExecutor::Params MegaMoeExecutor::make_params(
    const torch::Tensor& rows,
    int64_t padded,
    const Inputs& inputs) const {
  const auto& weights = inputs.weights;
  Params params;
  params.x_local = rows;
  params.input_smooth = weights.input_smooth;
  params.w13 = weights.w13;
  params.w2 = weights.w2;
  params.w13_scale = weights.w13_scale;
  params.w2_scale = weights.w2_scale;
  params.act_smooth = weights.act_smooth;
  params.dtype = mega_dtype(config_.weight_bits);
  params.ep_size = config_.ep_size;
  params.ep_rank = rank_;
  params.t_pad = padded;
  params.num_total_experts = config_.total_experts;
  params.topk = config_.topk;
  params.w4_group_size = experts_.group_size();
  return params;
}

std::optional<MegaMoeExecutor::DirectOutput> MegaMoeExecutor::try_direct(
    const torch::Tensor& rows,
    const std::optional<RoutedExperts::RouteInfo>& route,
    SharedExpert* shared) const {
  if (rows.scalar_type() != torch::kBFloat16 ||
      !prefer_mega_moe(config_, rows.size(0))) {
    return std::nullopt;
  }
  auto data = inputs();
  if (!data) {
    return std::nullopt;
  }
  auto params = make_params(rows.contiguous(), rows.size(0), *data);
  if (shared && config_.ep_size == 1 && rows.size(0) <= kMaxSharedRows) {
    if (auto weights = shared_weights(*shared)) {
      attach_shared(params, *weights, *shared);
    }
  }
  if (rows.size(0) == 0) {
    return DirectOutput{torch::empty_like(rows), params.sh_w13.has_value()};
  }
  if (VLOG_IS_ON(1)) {
    LOG_FIRST_N(INFO, 1) << "MegaMoE direct rows=" << rows.size(0);
  }
  params.direct_unpacked = true;
  params.direct_x = params.x_local;
  if (route) {
    params.direct_rw = route->reduce_weight.contiguous();
    params.direct_eid = route->expert_id.to(torch::kInt32).contiguous();
  } else {
    const auto& gate = data->routing;
    auto routes =
        bangc::mega_gate_direct(params.x_local,
                                gate.weight,
                                gate.bias,
                                config_.topk,
                                gate.sigmoid ? bangc::MegaGateScoring::SIGMOID
                                             : bangc::MegaGateScoring::SOFTMAX,
                                gate.normalize,
                                gate.scale,
                                config_.weight_bits != 16);
    params.direct_rw = std::move(routes.reduce_weight);
    params.direct_eid = std::move(routes.expert_id);
  }
  return DirectOutput{bangc::mega_moe_forward(params),
                      params.sh_w13.has_value()};
}

torch::Tensor MegaMoeExecutor::forward_shared(const torch::Tensor& rows,
                                              SharedExpert& shared,
                                              bool concurrent_allreduce) const {
  if (rows.numel() > 0 && rows.scalar_type() == torch::kBFloat16 &&
      rows.numel() / config_.hidden_size <= kMaxSharedRows) {
    if (auto w = shared_weights(shared)) {
      return bangc::shared_expert_forward(
                 rows.reshape({-1, config_.hidden_size}).contiguous(),
                 w->gate_up,
                 w->gate_up_scale,
                 w->down,
                 w->down_scale,
                 w->input_smooth,
                 w->act_smooth,
                 gate_weight(shared),
                 config_.weight_bits != 16,
                 concurrent_allreduce)
          .reshape(rows.sizes());
    }
  }
  return weight_shared_output(shared, rows, shared.mlp(rows));
}

torch::Tensor MegaMoeExecutor::run_chunk(const MegaMoeChunk& chunk,
                                         Params params) const {
  if (!chunk.use_tmo) {
    params.row_tokens = chunk.rows;
    return bangc::mega_moe_forward(params);
  }
  const auto unpacked = bangc::mega_wire_unpack(*params.gathered_packed,
                                                params.packed_local,
                                                chunk.rows,
                                                config_.ep_size,
                                                rank_,
                                                chunk.padded_rows,
                                                config_.hidden_size,
                                                config_.topk,
                                                config_.weight_bits != 16);
  const auto compact =
      experts_.forward(unpacked.x,
                       {unpacked.reduce_weight, unpacked.expert_id},
                       torch::kBFloat16,
                       unpacked.scale);
  return pad_expert_rows(compact, chunk.rows, chunk.padded_rows);
}

torch::Tensor MegaMoeExecutor::launch_shared(const torch::Tensor& rows,
                                             SharedExpert& shared,
                                             Stream& current) const {
  if (!shared.mlp || rows.size(0) == 0) {
    return {};
  }
  shared_stream_.wait_stream(current);
  auto guard = shared_stream_.set_stream_guard();
  return forward_shared(rows, shared);
}

void MegaMoeExecutor::finish_shared(torch::Tensor& output,
                                    torch::Tensor& shared,
                                    Stream& current) const {
  if (shared.defined()) {
    current.wait_stream(shared_stream_);
    shared.record_stream(current.get_stream()->unwrap());
    output.add_(shared);
  }
}

torch::Tensor MegaMoeExecutor::execute_single(Params params,
                                              const MegaMoeChunk& chunk,
                                              const Inputs& inputs,
                                              SharedExpert& shared) const {
  auto local = params.x_local;
  auto packed = pack(local, chunk.padded_rows, inputs);
  params.packed_local = packed;
  params.gathered_packed = ep_group_->allgather_base_sync(packed).flatten(0, 1);
  const bool fused = params.sh_w13.has_value();
  auto routed = run_chunk(chunk, std::move(params));
  if (fused || !shared.mlp) {
    return parallel_state::reduce_scatter(routed, ep_group_)
        .narrow(0, 0, local.size(0));
  }
  auto current = Device(local.device()).current_stream();
  routed_stream_.wait_stream(*current);
  torch::Tensor output;
  {
    auto guard = routed_stream_.set_stream_guard();
    output = parallel_state::reduce_scatter(routed, ep_group_);
  }
  auto shared_out = launch_shared(local, shared, *current);
  current->wait_stream(routed_stream_);
  output.record_stream(current->get_stream()->unwrap());
  output = output.narrow(0, 0, local.size(0));
  finish_shared(output, shared_out, *current);
  return output;
}

// Keep storage alive until both communication streams have joined.
struct MegaMoeExecutor::ChunkState {
  torch::Tensor local;
  torch::Tensor packed;
  torch::Tensor gathered;
  c10::intrusive_ptr<c10d::Work> gather;
  torch::Tensor routed;
  torch::Tensor scatter_buffer;
};

torch::Tensor MegaMoeExecutor::execute_pipeline(const torch::Tensor& rows,
                                                const MegaMoePlan& plan,
                                                const Inputs& inputs,
                                                SharedExpert& shared) const {
  auto current = Device(rows.device()).current_stream();
  auto output = torch::empty_like(rows);
  std::vector<ChunkState> states(plan.chunks.size());
  auto launch_gather = [&](size_t index) {
    auto& state = states[index];
    const auto& chunk = plan.chunks[index];
    state.local = rows.narrow(0, chunk.local_offset, chunk.rows[rank_]);
    state.packed = pack(state.local, chunk.padded_rows, inputs);
    state.gathered =
        torch::empty({config_.ep_size, chunk.padded_rows, state.packed.size(1)},
                     state.packed.options());
    state.gather =
        ep_group_->allgather_base_async(state.packed, state.gathered);
  };
  // Every rank submits AG0, AG1, RS0, [AG2], RS1, [RS2] in this order.
  launch_gather(0);
  launch_gather(1);
  for (size_t i = 0; i < states.size(); ++i) {
    const auto& chunk = plan.chunks[i];
    auto& state = states[i];
    state.gather->wait();
    auto params = make_params(state.local, chunk.padded_rows, inputs);
    params.packed_local = state.packed;
    params.gathered_packed = state.gathered.flatten(0, 1);
    state.routed = run_chunk(chunk, std::move(params));
    routed_stream_.wait_stream(*current);
    {
      auto guard = routed_stream_.set_stream_guard();
      if (chunk.rows[rank_] == chunk.padded_rows) {
        auto view = output.narrow(0, chunk.local_offset, chunk.padded_rows);
        ep_group_->reduce_scatter(state.routed, view);
      } else {
        state.scatter_buffer = torch::empty(
            {chunk.padded_rows, config_.hidden_size}, output.options());
        ep_group_->reduce_scatter(state.routed, state.scatter_buffer);
      }
    }
    if (i + 2 < states.size()) {
      launch_gather(i + 2);
    }
  }
  auto shared_out = launch_shared(rows, shared, *current);
  current->wait_stream(routed_stream_);
  for (size_t i = 0; i < states.size(); ++i) {
    const auto& chunk = plan.chunks[i];
    auto& buffer = states[i].scatter_buffer;
    if (buffer.defined() && chunk.rows[rank_] > 0) {
      buffer.record_stream(current->get_stream()->unwrap());
      output.narrow(0, chunk.local_offset, chunk.rows[rank_])
          .copy_(buffer.narrow(0, 0, chunk.rows[rank_]));
    }
  }
  finish_shared(output, shared_out, *current);
  return output;
}

std::optional<torch::Tensor> MegaMoeExecutor::try_dp(
    const torch::Tensor& rows,
    const std::vector<int32_t>& counts,
    SharedExpert& shared) const {
  if (!dp_compatible_ || rows.scalar_type() != torch::kBFloat16 ||
      static_cast<int64_t>(counts.size()) != config_.ep_size) {
    return std::nullopt;
  }
  auto data = inputs();
  if (!data) {
    return std::nullopt;
  }
  CHECK_EQ(rows.size(0), counts[rank_]);
  auto weights = shared_weights(shared);
  auto plan = make_mega_moe_plan(config_, counts, rank_, weights.has_value());
  if (plan.chunks.empty()) {
    return rows;
  }
  if (plan.chunks.size() > 1) {
    if (VLOG_IS_ON(1)) {
      LOG_FIRST_N(INFO, 1) << "MegaMoE DP pipeline chunks="
                           << plan.chunks.size();
    }
    return execute_pipeline(rows.contiguous(), plan, *data, shared);
  }
  const auto& chunk = plan.chunks.front();
  if (VLOG_IS_ON(1)) {
    LOG_FIRST_N(INFO, 1) << "MegaMoE DP single padded_rows="
                         << chunk.padded_rows;
  }
  auto params = make_params(rows.contiguous(), chunk.padded_rows, *data);
  if (plan.fuse_shared) {
    attach_shared(params, *weights, shared);
  }
  return execute_single(std::move(params), chunk, *data, shared);
}
}  // namespace xllm::layer
