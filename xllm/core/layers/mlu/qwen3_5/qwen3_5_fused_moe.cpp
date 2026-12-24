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

#include "core/layers/mlu/qwen3_5/qwen3_5_fused_moe.h"

#include <glog/logging.h>

#include "framework/state_dict/utils.h"

namespace xllm {
namespace layer {
namespace {
bool has_sq_weights(const StateDict& state_dict, const std::string& prefix) {
  return state_dict.has(prefix + ".qweight") ||
         state_dict.has(prefix + ".per_channel_scale") ||
         state_dict.has(prefix + ".smooth");
}

torch::Tensor get_tensor_with_weight_suffix(const StateDict& state_dict,
                                            const std::string& tensor_name) {
  torch::Tensor tensor = state_dict.get_tensor(tensor_name);
  if (!tensor.defined()) {
    tensor = state_dict.get_tensor(tensor_name + ".weight");
  }
  return tensor;
}

}  // namespace
Qwen3_5FusedMoEImpl::Qwen3_5FusedMoEImpl(
    const ModelArgs& model_args,
    const FusedMoEArgs& moe_args,
    const QuantArgs& quant_args,
    const ParallelArgs& parallel_args,
    const torch::TensorOptions& options,
    const std::shared_ptr<Stream>& routed_comm_stream,
    const std::shared_ptr<Stream>& shared_compute_stream)
    : FusedMoEImpl(model_args,
                   moe_args,
                   quant_args,
                   parallel_args,
                   options,
                   routed_comm_stream,
                   shared_compute_stream) {
  if (has_shared()) {
    shared_.gate = register_module(
        "shared_expert_gate",
        torch::nn::Linear(torch::nn::LinearOptions(model_args.hidden_size(),
                                                   /*out_features=*/1)
                              .bias(false)));
    shared_.gate->weight.set_data(shared_.gate->weight.to(options));
  }
}

void Qwen3_5FusedMoEImpl::load_state_dict(const StateDict& state_dict) {
  if (state_dict.size() == 0) {
    return;
  }

  if (has_shared()) {
    shared_.mlp->load_state_dict(
        state_dict.get_dict_with_prefix("shared_expert."));
    CHECK(!state_dict.has("shared_expert_gate.weight_scale") &&
          !state_dict.has("shared_expert_gate.qweight"))
        << "Qwen3_5FusedMoE does not support quantized shared_expert_gate";
    auto weight = state_dict.get_tensor("shared_expert_gate.weight");
    if (weight.defined()) {
      CHECK(weight.is_floating_point())
          << "Qwen3_5FusedMoE does not support quantized "
             "shared_expert_gate.weight with dtype "
          << weight.scalar_type();
      weight = weight.reshape({weight.size(0), -1});
      DCHECK_EQ(shared_.gate->weight.sizes(), weight.sizes())
          << "proj weight size mismatch for " << name();
      shared_.gate->weight.data().copy_(weight);
    }
  }

  gate_->load_state_dict(state_dict.get_dict_with_prefix("gate."));
  const auto dict = state_dict.get_dict_with_prefix("experts.");
  experts_->load_state_dict(
      dict,
      RoutedExperts::FusedProjections{
          .gate_up = get_tensor_with_weight_suffix(dict, "gate_up_proj"),
          .down = get_tensor_with_weight_suffix(dict, "down_proj"),
          .gate_up_quantized = has_sq_weights(dict, "gate_up_proj"),
          .down_quantized = has_sq_weights(dict, "down_proj")});
}
}  // namespace layer
}  // namespace xllm
