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

#include "core/layers/mlu/dense_mlp.h"

#include <glog/logging.h>

#include <algorithm>

#include "common/flash_comm1_context.h"
#include "core/kernels/mlu/mlu_ops_api.h"
#include "core/kernels/ops_api.h"
#include "framework/lora/lora_context.h"
#include "kernels/mlu/bangc/include/shared_swiglu.h"
#include "util/tensor_helper.h"

namespace xllm {
namespace layer {

MluDenseMLPImpl::MluDenseMLPImpl(int64_t hidden_size,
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
                                 bool apply_fc1_sequence_parallel,
                                 bool shared_expert)
    : is_gated_(is_gated),
      intermediate_size_(intermediate_size),
      process_group_(process_group),
      device_(options.device()),
      apply_fc1_sequence_parallel_(apply_fc1_sequence_parallel) {
  // Check if using w8a8 smoothquant quantization
  is_smoothquant_ = quant_args.quant_method() == kQuantMethodSmoothquant;

  if (is_gated && (hidden_act == "silu" || hidden_act == "swiglu") &&
      xllm::has_effective_swiglu_limit(swiglu_limit)) {
    clamp_limit_ = static_cast<float>(swiglu_limit);
  }
  capture_ct_scales_ = !is_smoothquant_ && !clamp_limit_ &&
                       quant_args.is_compressed_tensors_w8a8_dynamic() &&
                       (!process_group_ || process_group_->world_size() == 1);
  if (is_smoothquant_ &&
      (quant_args.bits() != 8 || !quant_args.activation_dynamic())) {
    LOG(FATAL) << "MluDenseMLP w8a8 mode only supports w8a8 smoothquant "
                  "quantization. Got bits="
               << quant_args.bits()
               << ", activation_dynamic=" << quant_args.activation_dynamic();
  }

  // Determine extra args based on quantization mode
  LinearExtraArgs gate_up_proj_extra_args("none", false);
  LinearExtraArgs down_proj_extra_args("none", false);
  if (is_smoothquant_) {
    // For per-token smoothquant, use specific args
    down_proj_extra_args = LinearExtraArgs(hidden_act, is_gated_);
  }

  // 1. gate + up
  int64_t out_feature = is_gated_ ? intermediate_size_ * 2 : intermediate_size_;
  gate_up_proj_ =
      register_module("gate_up_proj",
                      LoRAColumnParallelLinear(hidden_size,
                                               out_feature,
                                               /*bias=*/has_bias,
                                               /*gather_output=*/false,
                                               quant_args,
                                               process_group_,
                                               options,
                                               /*proj_name=*/"gate_up_proj",
                                               gate_up_proj_extra_args));

  act_ =
      register_module("act", Activation(hidden_act, is_gated_, swiglu_limit));

  // 2. down
  const auto down_proj_quant_args =
      module_prefix.empty()
          ? quant_args
          : quant_args.for_module(module_prefix + ".down_proj");
  if (shared_expert && clamp_limit_) {
    CHECK_EQ(process_group_->world_size(), 1)
        << "The clamped shared expert requires replicated weights";
    shared_down_proj_ =
        register_module("down_proj",
                        RowParallelLinear(intermediate_size_,
                                          hidden_size,
                                          has_bias,
                                          /*input_is_parallelized=*/true,
                                          enable_result_reduction,
                                          down_proj_quant_args,
                                          process_group_,
                                          options));
    return;
  }
  down_proj_ =
      register_module("down_proj",
                      LoRARowParallelLinear(intermediate_size_,
                                            hidden_size,
                                            /*bias=*/has_bias,
                                            /*input_is_parallelized=*/true,
                                            enable_result_reduction,
                                            down_proj_quant_args,
                                            process_group_,
                                            options,
                                            /*proj_name=*/"down_proj",
                                            down_proj_extra_args));
}

std::optional<MluDenseMLPImpl::SharedWeights>
MluDenseMLPImpl::shared_expert_weights(bool quantized) const {
  if (!gate_up_proj_ || !down_proj_ || !gate_up_proj_->is_weight_loaded() ||
      !down_proj_->is_weight_loaded() || clamp_limit_ ||
      (process_group_ && process_group_->world_size() != 1)) {
    return std::nullopt;
  }
  const auto* ctx = current_lora_context();
  if (ctx && ctx->adapter_ids &&
      std::any_of(ctx->adapter_ids->begin(),
                  ctx->adapter_ids->end(),
                  [](uint64_t id) { return id != 0; })) {
    return std::nullopt;
  }
  const bool is_ct_w8a8 =
      !is_smoothquant_ && ct_gate_up_scale_.defined() &&
      ct_down_scale_.defined() && gate_up_proj_->uses_w8a8_dynamic_quant() &&
      gate_up_proj_->weight().scalar_type() == torch::kInt8 &&
      down_proj_->weight().scalar_type() == torch::kInt8;
  const bool is_quantized = is_smoothquant_ || is_ct_w8a8;
  if (is_quantized != quantized) {
    return std::nullopt;
  }
  SharedWeights weights{.gate_up = gate_up_proj_->weight(),
                        .down = down_proj_->weight()};
  const torch::ScalarType dtype = quantized ? torch::kInt8 : torch::kBFloat16;
  for (const auto* weight : {&weights.gate_up, &weights.down}) {
    if (!weight->defined() || weight->scalar_type() != dtype ||
        !weight->is_contiguous()) {
      return std::nullopt;
    }
  }
  if (quantized) {
    weights.gate_up_scale =
        is_ct_w8a8 ? ct_gate_up_scale_ : gate_up_proj_->per_channel_scale();
    weights.down_scale =
        is_ct_w8a8 ? ct_down_scale_ : down_proj_->per_channel_scale();
    weights.input_smooth = gate_up_proj_->smooth();
    weights.act_smooth = down_proj_->smooth();
    if (!weights.gate_up_scale.has_value() ||
        !weights.gate_up_scale->defined() ||
        weights.gate_up_scale->scalar_type() != torch::kFloat32 ||
        !weights.gate_up_scale->is_contiguous() ||
        weights.gate_up_scale->dim() != 1 ||
        weights.gate_up_scale->size(0) != weights.gate_up.size(0) ||
        !weights.down_scale.has_value() || !weights.down_scale->defined() ||
        weights.down_scale->scalar_type() != torch::kFloat32 ||
        !weights.down_scale->is_contiguous() ||
        weights.down_scale->dim() != 1 ||
        weights.down_scale->size(0) != weights.down.size(0) ||
        !weights.input_smooth.has_value() || !weights.input_smooth->defined() ||
        !weights.act_smooth.has_value() || !weights.act_smooth->defined()) {
      return std::nullopt;
    }
  }
  return weights;
}

torch::Tensor MluDenseMLPImpl::forward(const torch::Tensor& hidden_states) {
  const FlashComm1Context* fc1_ctx = get_current_flash_comm1_context();
  const bool use_fc1_sequence_parallel =
      apply_fc1_sequence_parallel_ && fc1_ctx && is_sequence_sharded(*fc1_ctx);
  torch::Tensor input = use_fc1_sequence_parallel
                            ? gather_sequence(hidden_states, *fc1_ctx)
                            : hidden_states;
  return forward_down(
      forward_gate_up(input),
      use_fc1_sequence_parallel
          ? std::make_optional(row_parallel_reduce_mode_for_fc1(*fc1_ctx))
          : std::nullopt);
}

torch::Tensor MluDenseMLPImpl::forward_gate_up(const torch::Tensor& input) {
  return gate_up_proj_->forward(input);
}

torch::Tensor MluDenseMLPImpl::forward_down(
    torch::Tensor gate_up,
    std::optional<RowParallelReduceMode> reduce_mode) {
  if (shared_down_proj_) {
    return forward_clamped_shared(gate_up);
  }
  if (is_smoothquant_) {
    if (clamp_limit_.has_value()) {
      gate_up = gate_up.contiguous();
      kernel::mlu::fused_moe_clamp(gate_up,
                                   *clamp_limit_,
                                   /*token_count=*/std::nullopt);
    }
  } else {
    torch::Tensor output = torch::empty(
        {gate_up.size(0), intermediate_size_ / process_group_->world_size()},
        gate_up.options());
    act_->forward(gate_up, output);
    gate_up = std::move(output);
  }
  if (reduce_mode) {
    return down_proj_->forward(gate_up, *reduce_mode);
  }
  return down_proj_->forward(gate_up);
}

torch::Tensor MluDenseMLPImpl::forward_clamped_shared(torch::Tensor gate_up) {
  const auto scale = shared_down_proj_->dynamic_int8_weight_scale();
  if (scale) {
    const auto rows = gate_up.reshape({-1, gate_up.size(-1)}).contiguous();
    auto [quantized, token_scale] = kernel::mlu::bangc::shared_swiglu_quant(
        rows, *clamp_limit_, shared_down_proj_->smooth());
    kernel::ScaledMatmulParams matmul;
    matmul.a = quantized;
    matmul.b = shared_down_proj_->weight();
    matmul.a_scale = token_scale;
    matmul.b_scale = *scale;
    matmul.bias = shared_down_proj_->bias();
    matmul.output_dtype = gate_up.scalar_type();
    matmul.a_quant_bit_size = 8;
    matmul.beta = 0.0;
    auto shape = gate_up.sizes().vec();
    shape.back() = matmul.b.size(0);
    return kernel::scaled_matmul(matmul).reshape(shape);
  }

  torch::Tensor activated;
  if (gate_up.scalar_type() == torch::kBFloat16 && gate_up.dim() == 2 &&
      gate_up.size(1) == 4608 && gate_up.is_contiguous()) {
    activated = kernel::mlu::bangc::shared_swiglu(gate_up, *clamp_limit_);
  } else {
    act_->forward(gate_up, activated);
  }
  return shared_down_proj_->forward(activated);
}

void MluDenseMLPImpl::capture_ct_gate_up_scales(
    const StateDict& state_dict,
    const std::vector<std::string>& gate_up_name) {
  if (!capture_ct_scales_) {
    return;
  }
  auto load_scale = [&](const std::string& key) {
    return state_dict.get_tensor(key)
        .to(device_, torch::kFloat32)
        .reshape({-1})
        .contiguous();
  };
  if (is_gated_) {
    if (state_dict.has(gate_up_name[0] + "weight_scale")) {
      ct_gate_scale_ = load_scale(gate_up_name[0] + "weight_scale");
    }
    if (state_dict.has(gate_up_name[1] + "weight_scale")) {
      ct_up_scale_ = load_scale(gate_up_name[1] + "weight_scale");
    }
    if (ct_gate_scale_.defined() && ct_up_scale_.defined()) {
      ct_gate_up_scale_ =
          torch::cat({ct_gate_scale_, ct_up_scale_}, /*dim=*/0).contiguous();
      ct_gate_scale_ = torch::Tensor();
      ct_up_scale_ = torch::Tensor();
    }
  } else if (state_dict.has(gate_up_name[0] + "weight_scale")) {
    ct_gate_up_scale_ = load_scale(gate_up_name[0] + "weight_scale");
  }
}

void MluDenseMLPImpl::load_down_proj(const StateDict& state_dict) {
  if (capture_ct_scales_ && state_dict.has("weight_scale")) {
    ct_down_scale_ = state_dict.get_tensor("weight_scale")
                         .to(device_, torch::kFloat32)
                         .reshape({-1})
                         .contiguous();
  }
  if (shared_down_proj_) {
    shared_down_proj_->load_state_dict(state_dict);
  } else {
    down_proj_->load_state_dict(state_dict);
  }
}

void MluDenseMLPImpl::load_state_dict(const StateDict& state_dict) {
  gate_proj_weight_seen_ =
      gate_proj_weight_seen_ || state_dict.has("gate_proj.weight");
  up_proj_weight_seen_ =
      up_proj_weight_seen_ || state_dict.has("up_proj.weight");
  capture_ct_gate_up_scales(state_dict, {"gate_proj.", "up_proj."});
  gate_up_proj_->load_state_dict(state_dict, {"gate_proj.", "up_proj."});
  load_down_proj(state_dict.get_dict_with_prefix("down_proj."));
}

void MluDenseMLPImpl::load_state_dict(
    const StateDict& state_dict,
    const std::vector<std::string>& gate_up_name,
    const std::string& down_name) {
  if (is_gated_) {
    CHECK_EQ(gate_up_name.size(), 2);
    gate_proj_weight_seen_ =
        gate_proj_weight_seen_ || state_dict.has(gate_up_name[0] + "weight");
    up_proj_weight_seen_ =
        up_proj_weight_seen_ || state_dict.has(gate_up_name[1] + "weight");
    capture_ct_gate_up_scales(state_dict, gate_up_name);
    gate_up_proj_->load_state_dict(state_dict, gate_up_name);
  } else {
    CHECK_EQ(gate_up_name.size(), 1);
    up_proj_weight_seen_ =
        up_proj_weight_seen_ || state_dict.has(gate_up_name[0] + "weight");
    capture_ct_gate_up_scales(state_dict, gate_up_name);
    gate_up_proj_->load_state_dict(
        state_dict.get_dict_with_prefix(gate_up_name[0]));
  }
  load_down_proj(state_dict.get_dict_with_prefix(down_name));
}

void MluDenseMLPImpl::verify_loaded_weights(const std::string& prefix) const {
  if (!gate_up_proj_->is_weight_loaded()) {
    if (is_gated_) {
      CHECK(gate_proj_weight_seen_)
          << "weight is not loaded for " << prefix + "gate_proj.weight";
    }
    CHECK(up_proj_weight_seen_)
        << "weight is not loaded for " << prefix + "up_proj.weight";
  }
  CHECK(gate_up_proj_->is_weight_loaded())
      << "weight is not loaded for " << prefix
      << (is_gated_ ? "{gate_proj,up_proj}.weight" : "up_proj.weight");
  const bool down_loaded =
      shared_down_proj_
          ? (shared_down_proj_->dynamic_int8_weight_scale().has_value() ||
             shared_down_proj_->is_weight_loaded())
          : down_proj_->is_weight_loaded();
  CHECK(down_loaded) << "weight is not loaded for "
                     << prefix + "down_proj.weight";
}

std::optional<torch::Tensor> MluDenseMLPImpl::get_fp8_input_scale() const {
  if (gate_up_proj_) {
    return gate_up_proj_->get_input_scale();
  }
  return std::nullopt;
}

}  // namespace layer
}  // namespace xllm
