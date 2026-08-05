/* Copyright 2025 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "dense_mlp.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstdlib>
#include <string>

#include "kernels/ops_api.h"
#include "platform/device.h"

namespace xllm {
namespace layer {

namespace {

bool dsv4_musa_shared_expert_m1_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_SHARED_EXPERT_M1");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_shared_expert_m1_gate_up_only() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_SHARED_EXPERT_M1_GATE_UP_ONLY");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

}  // namespace

DenseMLPImpl::DenseMLPImpl(int64_t hidden_size,
                           int64_t intermediate_size,
                           bool is_gated,
                           bool has_bias,
                           const std::string& hidden_act,
                           bool enable_result_reduction,
                           const QuantArgs& quant_args,
                           ProcessGroup* process_group,
                           const torch::TensorOptions& options,
                           const std::string& module_prefix,
                           double swiglu_limit,
                           int64_t max_decode_tokens)
    : is_gated_(is_gated),
      intermediate_size_(intermediate_size),
      process_group_(process_group),
      enable_result_reduction_(enable_result_reduction),
      hidden_act_(hidden_act),
      swiglu_limit_(swiglu_limit) {
  // Check if using w8a8 smoothquant quantization
  is_smoothquant_ = quant_args.quant_method() == kQuantMethodSmoothquant;

  if (is_smoothquant_) {
    // Safety check: only w8a8 smoothquant is supported
    if (quant_args.bits() != 8 || !quant_args.activation_dynamic()) {
      LOG(FATAL)
          << "DenseMLP w8a8 mode only supports w8a8 smoothquant quantization. "
          << "Got bits=" << quant_args.bits()
          << ", activation_dynamic=" << quant_args.activation_dynamic();
    }
  }

  // Determine extra args based on quantization mode
  LinearExtraArgs gate_up_proj_extra_args("none", false);
  LinearExtraArgs down_proj_extra_args("none", false);
  if (is_smoothquant_) {
    // For per-token smoothquant, use specific args
    down_proj_extra_args = LinearExtraArgs(hidden_act_, is_gated_);
  }

  // 1. gate + up
  int64_t out_feature = is_gated_ ? intermediate_size_ * 2 : intermediate_size_;
  gate_up_proj_ =
      register_module("gate_up_proj",
                      ColumnParallelLinear(hidden_size,
                                           out_feature,
                                           /*bias=*/has_bias,
                                           /*gather_output=*/false,
                                           quant_args,
                                           process_group_,
                                           options,
                                           gate_up_proj_extra_args));

  act_ =
      register_module("act", Activation(hidden_act_, is_gated_, swiglu_limit_));

  // 2. down
  const auto down_proj_quant_args =
      module_prefix.empty()
          ? quant_args
          : quant_args.for_module(module_prefix + ".down_proj");
  down_proj_ = register_module("down_proj",
                               RowParallelLinear(intermediate_size_,
                                                 hidden_size,
                                                 /*bias=*/has_bias,
                                                 /*input_is_parallelized=*/true,
                                                 enable_result_reduction,
                                                 down_proj_quant_args,
                                                 process_group_,
                                                 options,
                                                 down_proj_extra_args));

  // Whole-model graph capture invokes the first decode forward while the
  // stream is already capturing. TorchMUSA's regular mm path allocates its
  // result, so reserve the single-token pipeline before capture begins.
  if (Device::type_str() != "npu") {
    const int64_t world_size = process_group_->world_size();
    max_decode_tokens = std::max<int64_t>(1, max_decode_tokens);
    gate_up_output_cache_ =
        torch::empty({max_decode_tokens, out_feature / world_size}, options);
    act_output_cache_ =
        torch::empty({max_decode_tokens, intermediate_size_ / world_size},
                     options);
    down_output_cache_ =
        torch::empty({max_decode_tokens, hidden_size}, options);
  }
}

torch::Tensor DenseMLPImpl::forward(const torch::Tensor& hidden_states) {
  // input shape: [num_tokens, hidden_size]
  const bool single_token = hidden_states.numel() == hidden_states.size(-1);
  const int64_t num_tokens = hidden_states.numel() / hidden_states.size(-1);
  const bool cached_low_tokens =
      gate_up_output_cache_.defined() &&
      gate_up_output_cache_.size(0) >= num_tokens;
  if (single_token && dsv4_musa_shared_expert_m1_enabled() &&
      hidden_act_ == "silu" && gate_up_output_cache_.defined() &&
      act_output_cache_.defined() && down_output_cache_.defined()) {
    kernel::DeepseekV4SharedExpertM1Params params;
    params.input = hidden_states.reshape({1, hidden_states.size(-1)});
    params.gate_up_weight = gate_up_proj_->weight();
    params.down_weight = down_proj_->weight();
    params.swiglu_limit = swiglu_limit_;
    params.intermediate = act_output_cache_.narrow(
        /*dim=*/0, /*start=*/0, /*length=*/1);
    const bool gate_up_only =
        dsv4_musa_shared_expert_m1_gate_up_only();
    if (!gate_up_only) {
      params.output = down_output_cache_.narrow(
          /*dim=*/0, /*start=*/0, /*length=*/1);
    }
    auto optimized = kernel::deepseek_v4_shared_expert_m1(params);
    if (optimized.defined()) {
      if (gate_up_only) {
        LOG_FIRST_N(INFO, 1)
            << "[DSV4_MUSA_SHARED_EXPERT_M1] fused gate/up SwiGLU GEMV "
               "+ original down GEMM active";
        return down_proj_->forward_local(
                   optimized,
                   down_output_cache_.narrow(
                       /*dim=*/0, /*start=*/0, /*length=*/1))
            .reshape_as(hidden_states);
      }
      LOG_FIRST_N(INFO, 1)
          << "[DSV4_MUSA_SHARED_EXPERT_M1] fused gate/up SwiGLU GEMV + "
             "down GEMV active";
      return optimized.reshape_as(hidden_states);
    }
  }
  auto gate_up = gate_up_proj_->forward(
      hidden_states,
      cached_low_tokens
          ? std::optional<torch::Tensor>(gate_up_output_cache_.narrow(
                /*dim=*/0, /*start=*/0, /*length=*/num_tokens))
          : std::nullopt);

  if (is_smoothquant_) {
    // For w8a8 quantization, the active operation is fused with the down_proj
    return down_proj_->forward(gate_up);
  } else {
    torch::Tensor output;
    if (Device::type_str() != "npu") {
      const int64_t batch_size = gate_up.size(0);
      const int64_t out_features =
          intermediate_size_ / process_group_->world_size();
      // Reuse a persistent activation-output scratch instead of allocating a
      // fresh `torch::empty` per call. With the CUDA caching allocator this
      // already returns the same block most of the time, but we still save
      // ~1us of tensor-construction / refcount / stream-binding overhead per
      // layer per token (64 layers * ~16 tok/s ~ 1 ms/s reclaimed at TPOT
      // scale on Qwen3.5-27B) and -- more importantly -- the device pointer
      // is now stable across CUDA-graph captures and replays.
      if (!act_output_cache_.defined() ||
          act_output_cache_.size(0) < batch_size ||
          act_output_cache_.size(-1) != out_features ||
          act_output_cache_.scalar_type() != gate_up.scalar_type() ||
          act_output_cache_.device() != gate_up.device()) {
        act_output_cache_ =
            torch::empty({batch_size, out_features}, gate_up.options());
      }
      // narrow() returns a contiguous metadata-only view of the leading
      // `batch_size` rows; down_proj_'s GEMM accepts it as-is.
      output = act_output_cache_.narrow(/*dim=*/0, /*start=*/0, batch_size);
    }

    act_->forward(gate_up, output);
    if (cached_low_tokens && down_output_cache_.defined() &&
        !enable_result_reduction_) {
      return down_proj_->forward_local(
          output,
          down_output_cache_.narrow(
              /*dim=*/0, /*start=*/0, /*length=*/num_tokens));
    }
    return down_proj_->forward(output);
  }
}

void DenseMLPImpl::load_state_dict(const StateDict& state_dict) {
  gate_up_proj_->load_state_dict(state_dict, {"gate_proj.", "up_proj."});
  down_proj_->load_state_dict(state_dict.get_dict_with_prefix("down_proj."));
}

void DenseMLPImpl::load_state_dict(const StateDict& state_dict,
                                   const std::vector<std::string>& gate_up_name,
                                   const std::string& down_name) {
  if (is_gated_) {
    CHECK_EQ(gate_up_name.size(), 2);
    gate_up_proj_->load_state_dict(state_dict, gate_up_name);
  } else {
    CHECK_EQ(gate_up_name.size(), 1);
    gate_up_proj_->load_state_dict(
        state_dict.get_dict_with_prefix(gate_up_name[0]));
  }
  down_proj_->load_state_dict(state_dict.get_dict_with_prefix(down_name));
}

std::optional<torch::Tensor> DenseMLPImpl::get_fp8_input_scale() const {
  if (gate_up_proj_) {
    return gate_up_proj_->get_input_scale();
  }
  return std::nullopt;
}

}  // namespace layer
}  // namespace xllm
