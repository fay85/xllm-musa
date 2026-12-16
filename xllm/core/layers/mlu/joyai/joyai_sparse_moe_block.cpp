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

#include "core/layers/mlu/joyai/joyai_sparse_moe_block.h"

#include <glog/logging.h>

#include <algorithm>
#include <utility>

#include "framework/parallel_state/parallel_state.h"
#include "kernels/mlu/bangc/include/joyai_mla.h"
#include "platform/device.h"

namespace xllm {
namespace layer {

JoyaiSparseMoEBlockImpl::JoyaiSparseMoEBlockImpl(
    const ModelArgs& model_args,
    const QuantArgs& quant_args,
    const ParallelArgs& parallel_args,
    const torch::TensorOptions& options,
    const std::shared_ptr<Stream>& routed_comm_stream,
    const std::shared_ptr<Stream>& shared_compute_stream,
    const std::string& module_prefix)
    : DeepseekV32SparseMoEBlockImpl(
          parallel_args,
          FusedMoE(model_args,
                   FusedMoEArgs{.is_gated = true,
                                .enable_result_reduction = false,
                                .module_prefix = module_prefix,
                                .enable_mega_moe = true},
                   quant_args,
                   parallel_args,
                   options,
                   routed_comm_stream,
                   shared_compute_stream)),
      hidden_size_(model_args.hidden_size()),
      route_scale_(static_cast<double>(model_args.routed_scaling_factor())) {
  joyai_fused_router_eligible_ =
      hidden_size_ == kernel::mlu::bangc::kJoyaiMlaHiddenSize &&
      model_args.n_routed_experts() ==
          kernel::mlu::bangc::kJoyaiMoeNumExperts &&
      model_args.num_experts_per_tok() == kernel::mlu::bangc::kJoyaiMoeTopk &&
      model_args.n_group() == 1 && model_args.topk_group() == 1 &&
      model_args.norm_topk_prob() && model_args.scoring_func() == "sigmoid" &&
      model_args.topk_method() == "noaux_tc" &&
      quant_args.quant_method().empty() &&
      options.dtype().toScalarType() == torch::kBFloat16 &&
      kernel::mlu::bangc::supports_joyai_mla_router(options.device());
}

void JoyaiSparseMoEBlockImpl::load_state_dict(const StateDict& state_dict) {
  DeepseekV32SparseMoEBlockImpl::load_state_dict(state_dict);
  if (!joyai_fused_router_eligible_) {
    return;
  }
  StateDict gate_dict = state_dict.get_dict_with_prefix("gate.");
  if (gate_dict.size() == 0) {
    return;
  }
  auto params = moe_->named_parameters(/*recurse=*/true);
  if (gate_dict.has("weight")) {
    torch::Tensor* weight = params.find("gate.gate_proj.weight");
    if (weight != nullptr) {
      joyai_gate_weight_ = *weight;
    } else {
      LOG(WARNING) << "JoyaiSparseMoEBlock failed to locate "
                      "gate.gate_proj.weight; falling back to default router";
    }
  }
  if (gate_dict.has("e_score_correction_bias")) {
    torch::Tensor* bias = params.find("gate.e_score_correction_bias");
    if (bias != nullptr) {
      joyai_bias_f32_ = bias->to(torch::kFloat32).contiguous();
    } else {
      LOG(WARNING) << "JoyaiSparseMoEBlock failed to locate "
                      "gate.e_score_correction_bias; falling back to default "
                      "router";
    }
  }
}

std::optional<FusedMoEImpl::RouteInfo>
JoyaiSparseMoEBlockImpl::maybe_joyai_route(
    const torch::Tensor& hidden_states) const {
  if (!joyai_fused_router_eligible_ || !joyai_gate_weight_.defined() ||
      !joyai_bias_f32_.defined() || !hidden_states.defined() ||
      hidden_states.scalar_type() != torch::kBFloat16 ||
      joyai_gate_weight_.scalar_type() != torch::kBFloat16 ||
      !joyai_gate_weight_.is_contiguous()) {
    return std::nullopt;
  }
  torch::Tensor hidden_2d =
      hidden_states.reshape({-1, hidden_size_}).contiguous();
  auto [reduce_weight, expert_id] =
      kernel::mlu::bangc::joyai_mla_bf16_moe_router(
          hidden_2d, joyai_gate_weight_, joyai_bias_f32_, route_scale_);
  return FusedMoEImpl::RouteInfo{
      .reduce_weight = std::move(reduce_weight),
      .expert_id = std::move(expert_id),
  };
}

torch::Tensor JoyaiSparseMoEBlockImpl::forward_joyai(torch::Tensor x,
                                                     bool enable_moe_all2all,
                                                     const CommFns& comm_fns) {
  std::optional<FusedMoEImpl::RouteInfo> route = maybe_joyai_route(x);
  if (enable_moe_all2all) {
    return moe_->forward_experts(
        x, /*enable_all2all_communication=*/true, route);
  }

  ProcessGroup* routed_group = routed_pg();
  const bool can_overlap_reduce = moe_->has_shared() &&
                                  static_cast<bool>(comm_fns.launch_reduce) &&
                                  static_cast<bool>(comm_fns.finish_reduce);
  if (can_overlap_reduce) {
    Stream* comm_stream = moe_->routed_stream();
    CHECK(comm_stream != nullptr) << "forward overlap requires routed stream";

    Device device(x.device());
    auto current_stream = device.current_stream();
    torch::Tensor routed_out =
        moe_->forward_experts(x, /*enable_all2all_communication=*/false, route);

    parallel_state::ReduceAsyncCtx reduce_handle;
    comm_stream->wait_stream(*current_stream);
    {
      torch::StreamGuard stream_guard = comm_stream->set_stream_guard();
      reduce_handle =
          comm_fns.launch_reduce(std::move(routed_out), routed_group);
    }

    torch::Tensor shared_out = moe_->forward_shared(x);
    current_stream->wait_stream(*comm_stream);
    x = comm_fns.finish_reduce(std::move(reduce_handle));
    if (shared_out.defined()) {
      x = x + shared_out;
    }
    return x;
  }

  torch::Tensor shared_out = moe_->forward_shared(x);
  x = moe_->forward_experts(
      std::move(x), /*enable_all2all_communication=*/false, route);
  x = comm_fns.reduce(std::move(x), routed_group);
  if (shared_out.defined()) {
    x = x + shared_out;
  }
  return x;
}

bool JoyaiSparseMoEBlockImpl::can_use_dp_local_shared(
    const PrepOut& prep) const {
  if (!prep.need_dp_gather || !moe_->has_shared()) {
    return false;
  }
  if (parallel_args_.tp_group_ != nullptr &&
      parallel_args_.tp_group_->world_size() > 1) {
    return false;
  }
  if (parallel_args_.dp_local_process_group_ == nullptr ||
      parallel_args_.process_group_ == nullptr || routed_pg() == nullptr) {
    return false;
  }
  return routed_pg()->world_size() == parallel_args_.dp_size() &&
         routed_pg()->rank() == parallel_args_.dp_local_process_group_->rank();
}

torch::Tensor JoyaiSparseMoEBlockImpl::forward_dp_local_shared(
    const PrepOut& prep,
    const ModelInputParams& input_params,
    const CommFns& comm_fns) {
  const auto& dp_tokens = input_params.parallel.dp_global_token_nums;
  const int64_t dp_rank = parallel_args_.dp_local_process_group_->rank();
  CHECK_GE(dp_rank, 0);
  CHECK_LT(dp_rank, static_cast<int64_t>(dp_tokens.size()));
  const int64_t local_token_num = dp_tokens[dp_rank];
  ProcessGroup* routed_group = routed_pg();

  torch::Tensor x_local = prep.ffn_in.slice(0, 0, local_token_num);
  if (prep.skip_local.defined() && prep.skip_local.size(0) == local_token_num) {
    if (auto mega_out = moe_->try_forward_dp_local(x_local, dp_tokens)) {
      return *mega_out + prep.skip_local;
    }
  }
  torch::Tensor x_global = gather_in(prep, input_params);
  std::optional<FusedMoEImpl::RouteInfo> route = maybe_joyai_route(x_global);
  torch::Tensor routed_out = moe_->forward_experts(
      std::move(x_global), /*enable_all2all_communication=*/false, route);

  const bool equal_dp =
      !dp_tokens.empty() && local_token_num > 0 &&
      std::all_of(dp_tokens.begin(), dp_tokens.end(), [&](int32_t v) {
        return v == dp_tokens.front();
      });

  // Overlap routed MoE communication on comm_stream with local shared_experts
  // on current_stream.
  Stream* comm_stream = moe_->routed_stream();
  CHECK(comm_stream != nullptr)
      << "dp local shared overlap requires routed stream";
  Device device(prep.ffn_in.device());
  auto current_stream = device.current_stream();

  torch::Tensor routed_local;
  parallel_state::ReduceAsyncCtx reduce_handle;
  const bool use_reduce_scatter =
      equal_dp && routed_out.size(0) ==
                      static_cast<int64_t>(dp_tokens.size()) * local_token_num;

  comm_stream->wait_stream(*current_stream);
  {
    torch::StreamGuard stream_guard = comm_stream->set_stream_guard();
    if (use_reduce_scatter) {
      torch::Tensor routed_contig =
          routed_out.is_contiguous() ? routed_out : routed_out.contiguous();
      routed_local =
          parallel_state::reduce_scatter(routed_contig, routed_group);
    } else {
      reduce_handle =
          comm_fns.launch_reduce(std::move(routed_out), routed_group);
    }
  }

  torch::Tensor shared_out_local;
  if (local_token_num > 0) {
    shared_out_local = moe_->forward_shared(x_local);
  }
  current_stream->wait_stream(*comm_stream);

  if (use_reduce_scatter) {
    routed_local.record_stream(*current_stream->get_stream());
  } else {
    torch::Tensor routed_global =
        comm_fns.finish_reduce(std::move(reduce_handle));
    routed_local =
        get_dp_local_slice(routed_global, input_params, parallel_args_);
  }

  if (local_token_num == 0) {
    return routed_local + prep.skip_local;
  }
  if (shared_out_local.defined() && routed_local.device().is_privateuseone() &&
      routed_local.scalar_type() == torch::kBFloat16 &&
      shared_out_local.scalar_type() == torch::kBFloat16 &&
      prep.skip_local.scalar_type() == torch::kBFloat16 &&
      routed_local.dim() == 2 &&
      routed_local.size(1) == kernel::mlu::bangc::kJoyaiMlaHiddenSize &&
      shared_out_local.sizes() == routed_local.sizes() &&
      prep.skip_local.sizes() == routed_local.sizes() &&
      routed_local.is_contiguous() && shared_out_local.is_contiguous() &&
      prep.skip_local.is_contiguous()) {
    torch::Tensor out = torch::empty_like(routed_local);
    xllm::kernel::mlu::bangc::joyai_mla_add3_2048(
        routed_local, shared_out_local, prep.skip_local, out);
    return out;
  }
  if (shared_out_local.defined()) {
    return routed_local + shared_out_local + prep.skip_local;
  }
  return routed_local + prep.skip_local;
}

}  // namespace layer
}  // namespace xllm
