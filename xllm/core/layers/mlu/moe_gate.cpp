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

#include "core/layers/mlu/moe_gate.h"

#include <utility>

#include "core/kernels/mlu/bangc/include/bangc_mega_moe.h"
#include "core/layers/mlu/mega_moe_plan.h"
#include "core/util/utils.h"
#include "framework/core/MLUStream.h"
#include "kernels/mlu/bangc/include/qwen_moe_decode.h"
#include "kernels/ops_api.h"

namespace xllm {
namespace layer {

MoEGateImpl::MoEGateImpl(const ModelArgs& model_args,
                         const QuantArgs& quant_args,
                         const torch::TensorOptions& options,
                         bool use_hash,
                         bool enable_mega_moe,
                         int64_t qwen_decode_ep_size)
    : num_experts_(model_args.n_routed_experts()),
      topk_(model_args.num_experts_per_tok()),
      num_expert_group_(model_args.n_group()),
      topk_group_(model_args.topk_group()),
      route_scale_(static_cast<double>(model_args.routed_scaling_factor())),
      hidden_size_(model_args.hidden_size()),
      renormalize_(model_args.norm_topk_prob() ? 1 : 0),
      enable_mega_moe_(enable_mega_moe),
      scoring_func_(model_args.scoring_func()),
      qwen_decode_ep_size_(qwen_decode_ep_size) {
  const std::string& topk_method = model_args.topk_method();
  if (topk_method == "noaux_tc") {
    e_score_correction_bias_ = register_parameter(
        "e_score_correction_bias",
        torch::empty({model_args.n_routed_experts()}, options),
        false);
  }

  if (scoring_func_ == "sqrtsoftplus") {
    const bool use_visual_bias =
        util::is_deepseek_v41_family_model_type(model_args.model_type()) &&
        model_args.mm_num_hidden_layers() > 0;
    moe_softplus_topk_ =
        register_module("moe_softplus_topk",
                        MOESoftPlusTopK(model_args.n_routed_experts(),
                                        model_args.num_experts_per_tok(),
                                        model_args.routed_scaling_factor(),
                                        model_args.vocab_size(),
                                        use_hash,
                                        options,
                                        use_visual_bias,
                                        model_args.image_token_id()));
  }

  gate_ = register_module("gate_proj",
                          ReplicatedLinear(model_args.hidden_size(),
                                           model_args.n_routed_experts(),
                                           false,
                                           quant_args,
                                           options));
}

std::tuple<torch::Tensor, torch::Tensor> MoEGateImpl::forward(
    torch::Tensor& hidden_states,
    const std::optional<torch::Tensor>& input_ids) {
  if (moe_softplus_topk_) {
    auto fused =
        moe_softplus_topk_->forward_fused_router(hidden_states, input_ids);
    if (fused.has_value()) {
      return std::move(fused.value());
    }
  }
  if (enable_mega_moe_ && hidden_states.scalar_type() == torch::kBFloat16 &&
      hidden_states.is_contiguous()) {
    const auto rows_2d = hidden_states.reshape({-1, hidden_states.size(-1)});
    const int64_t num_rows = rows_2d.size(0);
    const int64_t max_mega_gate_rows = (num_experts_ >= 128) ? 256 : 32;
    if (num_rows > 0 && num_rows <= max_mega_gate_rows &&
        prefer_mega_gate_geom(hidden_size_, num_experts_) &&
        kernel::mlu::bangc::supports_mega_gate(
            rows_2d.device(), hidden_size_, num_experts_, topk_)) {
      if (auto routing = packed_routing()) {
        auto routes = kernel::mlu::bangc::mega_gate_direct(
            rows_2d,
            routing->weight,
            routing->bias,
            topk_,
            routing->sigmoid ? kernel::mlu::bangc::MegaGateScoring::SIGMOID
                             : kernel::mlu::bangc::MegaGateScoring::SOFTMAX,
            routing->normalize,
            routing->scale,
            /*quantized=*/false);
        return {std::move(routes.reduce_weight), std::move(routes.expert_id)};
      }
    }
  }
  torch::Tensor router_logits = gate_->forward(hidden_states);
  torch::Tensor router_logits_2d =
      router_logits.reshape({-1, router_logits.size(-1)});

  if (moe_softplus_topk_) {
    return moe_softplus_topk_->forward(router_logits_2d, input_ids);
  }

  std::optional<torch::Tensor> e_score_correction_bias = std::nullopt;
  if (e_score_correction_bias_.defined()) {
    CHECK(e_score_correction_bias_is_loaded_)
        << "Missing e_score_correction_bias";
    e_score_correction_bias = e_score_correction_bias_;
  }

  const int64_t rows = router_logits_2d.size(0);
  if (qwen_decode_ep_size_ > 0 && router_logits_2d.size(1) == num_experts_ &&
      num_expert_group_ == -1 && topk_group_ == 0 && renormalize_ == 1 &&
      scoring_func_ == "softmax" && route_scale_ == 1.0 &&
      !e_score_correction_bias.has_value() &&
      router_logits_2d.device().type() == torch::kPrivateUse1 &&
      router_logits_2d.scalar_type() == torch::kBFloat16 &&
      router_logits_2d.is_contiguous() &&
      kernel::mlu::bangc::supports_qwen_moe_topk(
          rows,
          num_experts_,
          hidden_size_,
          topk_,
          qwen_decode_ep_size_,
          router_logits_2d.get_device())) {
    const auto options = router_logits_2d.options();
    torch::Tensor weights =
        torch::empty({rows, topk_}, options.dtype(torch::kFloat32));
    torch::Tensor ids =
        torch::empty({rows, topk_}, options.dtype(torch::kInt32));
    if (kernel::mlu::bangc::try_qwen_moe_topk(
            torch_mlu::getCurrentMLUStream(router_logits_2d.get_device())
                .stream(),
            router_logits_2d.data_ptr(),
            weights.data_ptr<float>(),
            ids.data_ptr<int32_t>(),
            static_cast<int32_t>(rows),
            static_cast<int32_t>(num_experts_))) {
      return {weights, ids};
    }
  }

  xllm::kernel::MoeFusedTopkParams moe_active_topk_params;
  moe_active_topk_params.input = router_logits_2d;
  moe_active_topk_params.topk = topk_;
  moe_active_topk_params.num_expert_group = num_expert_group_;
  moe_active_topk_params.topk_group = topk_group_;
  moe_active_topk_params.normalize = static_cast<bool>(renormalize_);
  moe_active_topk_params.normed_by = "topk_logit";
  moe_active_topk_params.scoring_func = scoring_func_;
  moe_active_topk_params.route_scale = route_scale_;
  moe_active_topk_params.e_score_correction_bias = e_score_correction_bias;

  return xllm::kernel::moe_active_topk(moe_active_topk_params);
}

void MoEGateImpl::load_state_dict(const StateDict& state_dict) {
  gate_->load_state_dict(state_dict);
  if (e_score_correction_bias_.defined() &&
      !e_score_correction_bias_is_loaded_) {
    LOAD_WEIGHT(e_score_correction_bias);
    if (e_score_correction_bias_is_loaded_) {
      score_bias_f32_ =
          e_score_correction_bias_.to(torch::kFloat32).contiguous();
    }
  }
  if (moe_softplus_topk_) {
    moe_softplus_topk_->load_state_dict(state_dict);
    if (state_dict.has("weight")) {
      moe_softplus_topk_->prepare_fused_router(gate_->weight());
    }
  }
}

std::optional<MoEGateImpl::PackedRouting> MoEGateImpl::packed_routing() const {
  if (moe_softplus_topk_ || num_expert_group_ > 1 || !gate_ ||
      !gate_->is_weight_loaded() ||
      (scoring_func_ != "sigmoid" &&
       (scoring_func_ != "softmax" || e_score_correction_bias_is_loaded_))) {
    return std::nullopt;
  }
  auto weight = gate_->weight();
  if (!weight.defined() || weight.scalar_type() != torch::kBFloat16 ||
      !weight.is_contiguous()) {
    return std::nullopt;
  }
  std::optional<torch::Tensor> bias;
  if (e_score_correction_bias_.defined()) {
    if (!e_score_correction_bias_is_loaded_) {
      return std::nullopt;
    }
    bias = score_bias_f32_;
  }
  return PackedRouting{std::move(weight),
                       std::move(bias),
                       scoring_func_ == "sigmoid",
                       renormalize_ != 0,
                       static_cast<float>(route_scale_)};
}

void MoEGateImpl::verify_loaded_weights() const {
  if (moe_softplus_topk_) {
    moe_softplus_topk_->verify_loaded_weights();
    return;
  }
  if (e_score_correction_bias_.defined()) {
    CHECK(e_score_correction_bias_is_loaded_)
        << "Missing e_score_correction_bias";
  }
}

}  // namespace layer
}  // namespace xllm
