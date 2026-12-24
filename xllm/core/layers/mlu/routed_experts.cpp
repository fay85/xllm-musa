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

#include "core/layers/mlu/routed_experts.h"

#include <algorithm>

#include "core/layers/common/moe_weight_loader_helper.h"
#include "core/layers/common/quant_utils.h"
#include "core/layers/mlu/mega_moe_plan.h"
#include "framework/core/MLUStream.h"
#include "kernels/mlu/bangc/include/bangc_mega_moe.h"
#include "kernels/mlu/bangc/include/qwen_moe_decode.h"
#include "kernels/mlu/mlu_ops_api.h"
#include "kernels/ops_api.h"
#include "util/tensor_helper.h"
namespace xllm::layer {
namespace {
bool valid_qwen_swiglu_tensors(int64_t expanded_rows,
                               int64_t local_experts,
                               int64_t total_experts,
                               int64_t hidden,
                               int64_t intermediate,
                               const torch::Tensor& raw,
                               const torch::Tensor& weight,
                               const torch::Tensor& count,
                               const torch::Tensor& prefix) {
  return raw.device().is_privateuseone() &&
         raw.scalar_type() == torch::kBFloat16 && raw.is_contiguous() &&
         raw.dim() == 2 && raw.size(0) == expanded_rows &&
         raw.size(1) == intermediate * 2 && weight.device() == raw.device() &&
         weight.scalar_type() == torch::kBFloat16 && weight.is_contiguous() &&
         weight.dim() == 3 && weight.size(0) == local_experts &&
         weight.size(1) == hidden && weight.size(2) == intermediate &&
         count.device() == raw.device() &&
         count.scalar_type() == torch::kInt32 && count.is_contiguous() &&
         count.dim() == 1 && count.numel() == local_experts &&
         prefix.defined() && prefix.device() == raw.device() &&
         prefix.scalar_type() == torch::kInt32 && prefix.is_contiguous() &&
         prefix.dim() == 1 && prefix.numel() == total_experts + 1 &&
         kernel::mlu::bangc::supports_qwen_moe_decode(raw.get_device());
}

QuantArgs resolve_expert_args(const QuantArgs& args,
                              const std::string& prefix,
                              int64_t num_experts) {
  if (args.compressed_groups().empty()) {
    return args;
  }
  CHECK(!prefix.empty() ||
        std::all_of(args.compressed_groups().begin(),
                    args.compressed_groups().end(),
                    [](const CompressedQuantGroup& group) {
                      return group.targets ==
                             std::vector<std::string>{"Linear"};
                    }))
      << "Compressed-tensors MoE requires a module prefix";
  const auto resolved = args.for_module(prefix + ".experts.0.gate_proj");
  for (int64_t expert = 0; expert < num_experts; ++expert) {
    for (const std::string& projection :
         {"gate_proj", "up_proj", "down_proj"}) {
      const std::string module =
          prefix + ".experts." + std::to_string(expert) + "." + projection;
      const auto local = args.for_module(module);
      CHECK(local.quant_method() == resolved.quant_method() &&
            local.bits() == resolved.bits() &&
            local.group_size() == resolved.group_size() &&
            local.preserve_smooth() == resolved.preserve_smooth())
          << "Incompatible compressed-tensors schemes within fused MoE: "
          << module;
    }
  }
  return resolved;
}

}  // namespace

RoutedExperts::RoutedExperts(torch::nn::Module& parent,
                             const ModelArgs& model,
                             const FusedMoEArgs& args,
                             const QuantArgs& quant,
                             const ParallelArgs& parallel,
                             torch::TensorOptions options,
                             std::optional<float> swiglu_limit)
    : num_total_experts_(model.n_routed_experts()),
      topk_(model.num_experts_per_tok()),
      hidden_size_(model.hidden_size()),
      intermediate_size_(model.moe_intermediate_size()),
      enable_mega_moe_(args.enable_mega_moe),
      is_gated_(args.is_gated),
      hidden_act_(model.hidden_act()),
      num_experts_per_rank_(num_total_experts_ / parallel.ep_size()),
      start_expert_id_(parallel.ep_size() > 1 ? parallel.moe_ep_group_->rank() *
                                                    num_experts_per_rank_
                                              : 0),
      swiglu_limit_(swiglu_limit),
      quant_args_(
          resolve_expert_args(quant, args.module_prefix, num_total_experts_)),
      options_(std::move(options)),
      tp_pg_(parallel.ep_size() > 1 ? parallel.moe_tp_group_
                                    : parallel.tp_group_) {
  // Qwen decode kernels consume replicated rows and whole local experts.
  if ((model.model_type() == "qwen4_exp" ||
       model.model_type() == "qwen4_exp_mtp") &&
      model.n_shared_experts() > 0 && parallel.dp_size() == 1 &&
      parallel.cp_size() == 1 && parallel.world_size() == parallel.ep_size() &&
      parallel.tp_group_ != nullptr &&
      parallel.tp_group_->world_size() == parallel.ep_size() &&
      tp_pg_ != nullptr && tp_pg_->world_size() == 1) {
    qwen_decode_ep_size_ = parallel.ep_size();
  }

  moe_weight_bits_ = quant_args_.moe_weight_bits();
  weight_pack_factor_ = (moe_weight_bits_ == 4 ? 2 : 1);

  // A8 quantization supports SmoothQuant and compressed-tensors with
  // dynamic A8 activations and expert W8/W4 weights.
  if (!quant_args_.quant_method().empty()) {
    const bool compressed_quant =
        quant_args_.is_compressed_tensors_w8a8_dynamic();
    CHECK((quant_args_.quant_method() == kQuantMethodSmoothquant ||
           compressed_quant) &&
          (compressed_quant || quant_args_.bits() == 8) &&
          quant_args_.activation_dynamic() &&
          (moe_weight_bits_ == 8 || moe_weight_bits_ == 4))
        << "FusedMoE requires dynamic A8 with W8 or W4 weights";
    use_a8_quant_ = true;
  } else {
    use_a8_quant_ = false;
  }
  // create weight buffer
  const int64_t world_size = tp_pg_->world_size();
  int64_t local_intermediate_size = intermediate_size_ / world_size;
  const bool is_groupwise_scale = quant_args_.group_size() > 0;
  int64_t w13_scale_group_cols = 0;
  int64_t w2_scale_group_cols = 0;
  if (use_a8_quant_ && weight_pack_factor_ > 1) {
    CHECK_EQ(hidden_size_ % weight_pack_factor_, 0)
        << "hidden_size must be divisible by weight_pack_factor for W4 MoE. "
        << "hidden_size=" << hidden_size_
        << ", weight_pack_factor=" << weight_pack_factor_;
    CHECK_EQ(local_intermediate_size % weight_pack_factor_, 0)
        << "local_intermediate_size must be divisible by weight_pack_factor "
           "for W4 MoE. local_intermediate_size="
        << local_intermediate_size
        << ", weight_pack_factor=" << weight_pack_factor_;
  }
  if (use_a8_quant_ && is_groupwise_scale) {
    CHECK_GT(quant_args_.group_size(), 0)
        << "group_size must be positive for group-wise smoothquant.";
    CHECK_EQ(hidden_size_ % quant_args_.group_size(), 0)
        << "hidden_size must be divisible by group_size for group-wise "
           "smoothquant. hidden_size="
        << hidden_size_ << ", group_size=" << quant_args_.group_size();
    CHECK_EQ(local_intermediate_size % quant_args_.group_size(), 0)
        << "local_intermediate_size must be divisible by group_size for "
           "group-wise smoothquant. local_intermediate_size="
        << local_intermediate_size
        << ", group_size=" << quant_args_.group_size();
    w13_scale_group_cols = hidden_size_ / quant_args_.group_size();
    w2_scale_group_cols = local_intermediate_size / quant_args_.group_size();
  }
  if (use_a8_quant_) {
    // W4 expert qweight is stored as packed int4 in an int8 tensor container.
    auto quant_option = options_.dtype(torch::kInt8);
    auto fp_option = options_.dtype(torch::kFloat32);
    w13_ = parent.register_parameter(
        "w13",
        torch::empty({num_experts_per_rank_,
                      local_intermediate_size * 2,
                      hidden_size_ / weight_pack_factor_},
                     quant_option),
        false);
    w13_scale_ = parent.register_parameter(
        "w13_scale",
        is_groupwise_scale
            ? torch::empty({num_experts_per_rank_,
                            local_intermediate_size * 2,
                            w13_scale_group_cols},
                           fp_option)
            : torch::empty({num_experts_per_rank_, local_intermediate_size * 2},
                           fp_option),
        false);
    // Note: We do not check enable_deep_ep_ here, since smooth quantization
    // information may be needed even when deep EP mode is disabled. This allows
    // retrieving quantization parameters for any subset of experts as required.
    if (!quant_args_.is_compressed_tensors_w8a8_dynamic() ||
        quant_args_.preserve_smooth()) {
      input_smooth_ = parent.register_parameter(
          "input_smooth",
          torch::empty({num_total_experts_, hidden_size_}, fp_option),
          false);
    }
    w2_ = parent.register_parameter(
        "w2",
        torch::empty({num_experts_per_rank_,
                      hidden_size_,
                      local_intermediate_size / weight_pack_factor_},
                     quant_option),
        false);
    w2_scale_ = parent.register_parameter(
        "w2_scale",
        is_groupwise_scale
            ? torch::empty(
                  {num_experts_per_rank_, hidden_size_, w2_scale_group_cols},
                  fp_option)
            : torch::empty({num_experts_per_rank_, hidden_size_}, fp_option),
        false);
    if (!quant_args_.is_compressed_tensors_w8a8_dynamic() ||
        quant_args_.preserve_smooth()) {
      act_smooth_ = parent.register_parameter(
          "act_smooth",
          torch::empty({num_experts_per_rank_, local_intermediate_size},
                       fp_option),
          false);
    }

  } else {
    w13_ = parent.register_parameter(
        "w13",
        torch::empty(
            {num_experts_per_rank_, local_intermediate_size * 2, hidden_size_},
            options_),
        false);
    w2_ = parent.register_parameter(
        "w2",
        torch::empty(
            {num_experts_per_rank_, hidden_size_, local_intermediate_size},
            options_),
        false);
  }
}

void RoutedExperts::prepare_scale_layout() {
  if (scale_layout_prepared_) {
    return;
  }
  scale_layout_prepared_ = true;

  // Only the groupwise W4 path carries a 3D scale; the per-channel path keeps
  // a 2D scale with no per-group quant_flag, so it needs no permute.
  const bool needs_layout = use_a8_quant_ && moe_weight_bits_ == 4 &&
                            w13_scale_.defined() && w13_scale_.dim() == 3;
  if (!needs_layout) {
    return;
  }

  auto permute_in_place = [](torch::Tensor& scale) {
    scale.set_data(scale.permute({2, 0, 1}).contiguous());
  };
  permute_in_place(w13_scale_);
  permute_in_place(w2_scale_);
}

torch::Tensor RoutedExperts::create_group_gemm_output(
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& group_list,
    torch::ScalarType dtype,
    torch::Tensor& workspace) {
  // unify shape logic: define the target shape once.
  bool is_3d_weight = (b.dim() != 2);
  int64_t num_tokens = a.size(0);
  int64_t out_dim = is_3d_weight ? b.size(1) : b.size(0);

  std::vector<int64_t> output_shape;
  int64_t required_elements = num_tokens * out_dim;

  if (is_3d_weight) {
    output_shape = {num_tokens, out_dim};
  } else {
    output_shape = {group_list.size(0), num_tokens, out_dim};
    required_elements *= group_list.size(0);
  }

  auto options = a.options().dtype(dtype);

  // Without A8 quantization: direct allocation
  if (!use_a8_quant_) {
    return torch::empty(output_shape, options);
  }

  // A8 quantization: managed workspace logic
  if (!workspace.defined()) {
    // Lazy initialization: allocate max buffer for the lifecycle
    // Note: accessing class members w13_ and w2_ directly for context
    int64_t max_width = std::max(w13_.size(1), w2_.size(1));
    workspace = torch::empty({num_tokens * max_width}, options);
  }

  // view construction
  CHECK(workspace.numel() >= required_elements)
      << "FusedMoE Workspace too small! Alloc: " << workspace.numel()
      << ", Req: " << required_elements;

  // utilize the pre-calculated output_shape
  return workspace.slice(0, 0, required_elements).view(output_shape);
}

torch::Tensor RoutedExperts::forward_expanded(
    torch::Tensor expand_hidden_states,
    torch::ScalarType hidden_states_dtype,
    int64_t group_gemm_max_dim,
    SelectedExpertInfo& selected_expert_info,
    int64_t global_rows_bound) {
  if (fused_moe_ffn_) {
    CHECK_EQ(hidden_states_dtype, torch::kBFloat16);
    const auto input = view_as_dtype(expand_hidden_states, torch::kInt8);
    const auto scale = view_as_dtype(
        selected_expert_info.input_scale.value().flatten(), torch::kFloat32);
    auto output = fused_moe_ffn_->forward(
        input, scale, selected_expert_info.token_count_slice);
    selected_expert_info.input_scale.reset();
    return output;
  }
  if (enable_mega_moe_ && hidden_states_dtype == torch::kBFloat16 &&
      !swiglu_limit_.has_value() && is_gated_ && hidden_act_ == "silu" &&
      w13_is_loaded_ && w2_is_loaded_ &&
      (!use_a8_quant_ || (w13_scale_is_loaded_ && w2_scale_is_loaded_ &&
                          selected_expert_info.input_scale.has_value()))) {
    const auto mega_dtype =
        !use_a8_quant_
            ? kernel::mlu::bangc::MegaMoeDtype::BF16
            : (moe_weight_bits_ == 4 ? kernel::mlu::bangc::MegaMoeDtype::W4A8
                                     : kernel::mlu::bangc::MegaMoeDtype::W8A8);
    const int64_t group_size =
        (mega_dtype == kernel::mlu::bangc::MegaMoeDtype::W4A8)
            ? quant_args_.group_size()
            : 0;
    const bool scale_dim_ok =
        !use_a8_quant_ ||
        (w13_scale_.dim() ==
             (mega_dtype == kernel::mlu::bangc::MegaMoeDtype::W4A8 ? 3 : 2) &&
         w2_scale_.dim() ==
             (mega_dtype == kernel::mlu::bangc::MegaMoeDtype::W4A8 ? 3 : 2));
    const int64_t inter_dim = w13_.size(1) / 2;
    const int64_t ep_size = num_experts_per_rank_ > 0
                                ? (num_total_experts_ / num_experts_per_rank_)
                                : 1;
    const int64_t topk = selected_expert_info.reduce_weight.defined() &&
                                 selected_expert_info.reduce_weight.dim() == 2
                             ? selected_expert_info.reduce_weight.size(1)
                             : 1;
    const int64_t local_rows =
        selected_expert_info.reduce_weight.defined() &&
                selected_expert_info.reduce_weight.dim() == 2
            ? selected_expert_info.reduce_weight.size(0)
            : group_gemm_max_dim;
    const int64_t global_rows_cap =
        (global_rows_bound > 0 && group_gemm_max_dim > 0)
            ? std::min(global_rows_bound, group_gemm_max_dim)
            : (global_rows_bound > 0 ? global_rows_bound : group_gemm_max_dim);
    // Performance routing uses the known cross-rank bound when provided (e.g.
    // uneven prefill rounds where a rank may hold only 1 padded row), and falls
    // back to local_rows * ep_size capped by channel capacity for decode.
    // Device correctness capacity is enforced independently via compact_cap.
    int64_t est_global_rows =
        (global_rows_bound > 0)
            ? global_rows_cap
            : std::max<int64_t>(local_rows, 1) * std::max<int64_t>(ep_size, 1);
    if (global_rows_cap > 0) {
      est_global_rows = std::min(est_global_rows, global_rows_cap);
    }
    const MegaMoeConfig plan_cfg{
        .hidden_size = hidden_size_,
        .intermediate_size = inter_dim,
        .total_experts = num_total_experts_,
        .topk = topk,
        .ep_size = ep_size,
        .weight_bits = weight_bits(),
        .shared_experts = 0,
    };
    if (scale_dim_ok && prefer_mega_moe_expanded(plan_cfg, est_global_rows) &&
        kernel::mlu::bangc::supports_mega_moe_expanded(
            expand_hidden_states.device(),
            hidden_size_,
            inter_dim,
            num_experts_per_rank_,
            mega_dtype,
            group_size)) {
      const torch::ScalarType a_dtype =
          use_a8_quant_ ? torch::kInt8 : hidden_states_dtype;
      kernel::mlu::bangc::MegaMoeExpandedParams params;
      params.x =
          view_as_dtype(expand_hidden_states, a_dtype).view({-1, hidden_size_});
      if (use_a8_quant_) {
        params.x_scale =
            view_as_dtype(selected_expert_info.input_scale.value().flatten(),
                          torch::kFloat32);
      }
      params.token_count = selected_expert_info.token_count_slice;
      params.w13 = w13_;
      if (use_a8_quant_) {
        params.w13_scale = w13_scale_;
        params.w2_scale = w2_scale_;
        if (act_smooth_is_loaded_) {
          params.act_smooth = act_smooth_;
        }
      }
      params.w2 = w2_;
      params.dtype = mega_dtype;
      params.w4_group_size = group_size;
      params.max_tokens_hint = est_global_rows;
      auto output = kernel::mlu::bangc::mega_moe_expanded_forward(params);
      selected_expert_info.input_scale.reset();
      return output;
    }
  }
  torch::Tensor gemm_workspace;

  torch::Tensor gemm1_out =
      create_group_gemm_output(expand_hidden_states,
                               w13_,
                               selected_expert_info.token_count_slice,
                               hidden_states_dtype,
                               gemm_workspace);
  const int64_t expert_size = w13_.size(0);
  const auto& prefix = selected_expert_info.cusum_token_count;
  const bool qwen_common =
      !use_a8_quant_ && quant_args_.quant_method().empty() &&
      !swiglu_limit_.has_value() && is_gated_ && hidden_act_ == "silu" &&
      hidden_states_dtype == torch::kBFloat16 &&
      num_experts_per_rank_ == expert_size && start_expert_id_ >= 0 &&
      start_expert_id_ <= num_total_experts_ - expert_size &&
      start_expert_id_ % expert_size == 0 && prefix.has_value() &&
      valid_qwen_swiglu_tensors(group_gemm_max_dim * topk_,
                                expert_size,
                                num_total_experts_,
                                hidden_size_,
                                intermediate_size_,
                                gemm1_out,
                                w2_,
                                selected_expert_info.token_count_slice,
                                *prefix);
  const bool use_qwen_silu =
      qwen_decode_ep_size_ > 0 && qwen_common &&
      kernel::mlu::bangc::supports_qwen_moe_silu(group_gemm_max_dim,
                                                 expert_size,
                                                 intermediate_size_,
                                                 gemm1_out.get_device());
  {
    xllm::kernel::GroupGemmParams group_gemm_params;
    torch::ScalarType a_dtype =
        use_a8_quant_ ? torch::kInt8 : hidden_states_dtype;
    group_gemm_params.a =
        view_as_dtype(expand_hidden_states, a_dtype).view({-1, hidden_size_});
    group_gemm_params.b = w13_;
    group_gemm_params.token_count = selected_expert_info.token_count_slice;
    if (use_a8_quant_) {
      torch::Tensor a_scale =
          selected_expert_info.input_scale.value().flatten();
      selected_expert_info.input_scale =
          view_as_dtype(a_scale, torch::kFloat32);
      group_gemm_params.a_scale = selected_expert_info.input_scale;
      group_gemm_params.b_scale = w13_scale_;
    }
    group_gemm_params.max_dim = group_gemm_max_dim;
    group_gemm_params.trans_a = false;
    group_gemm_params.trans_b = true;
    group_gemm_params.a_quant_bit = use_a8_quant_ ? 8 : -1;
    group_gemm_params.output = gemm1_out;
    gemm1_out = xllm::kernel::group_gemm(group_gemm_params);
  }

  if (swiglu_limit_.has_value()) {
    // Rows past the counted prefix hold no GEMM output; the deep-EP receive
    // buffer in particular is much larger than the routed tokens.
    kernel::mlu::fused_moe_clamp(gemm1_out,
                                 swiglu_limit_.value(),
                                 selected_expert_info.token_count_slice);
  }

  torch::Tensor act_out;
  torch::Tensor act_out_scale;
  if (use_a8_quant_) {
    int64_t slice_dim = gemm1_out.size(1);
    if (is_gated_) {
      slice_dim /= 2;
    }
    act_out = expand_hidden_states.slice(1, 0, slice_dim);
    act_out_scale =
        selected_expert_info.input_scale.value().slice(0, 0, gemm1_out.size(0));
    xllm::kernel::ScaledQuantizeParams scaled_quantize_params;
    scaled_quantize_params.x = gemm1_out;
    scaled_quantize_params.smooth = act_smooth_;
    scaled_quantize_params.token_count = selected_expert_info.token_count_slice;
    scaled_quantize_params.output = act_out;
    scaled_quantize_params.output_scale = act_out_scale;
    scaled_quantize_params.act_mode = hidden_act_;
    scaled_quantize_params.active_coef = 1.0;
    scaled_quantize_params.is_gated = is_gated_;
    scaled_quantize_params.quant_type = torch::kChar;
    std::tie(act_out, act_out_scale) =
        xllm::kernel::scaled_quantize(scaled_quantize_params);
  } else {
    act_out =
        is_gated_ ? gemm1_out.slice(1, 0, gemm1_out.size(1) / 2) : gemm1_out;
    if (use_qwen_silu) {
      CHECK(kernel::mlu::bangc::launch_qwen_moe_silu(
          torch_mlu::getCurrentMLUStream(gemm1_out.get_device()).stream(),
          gemm1_out.data_ptr(),
          prefix->data_ptr<int32_t>() + start_expert_id_,
          static_cast<int32_t>(expert_size),
          static_cast<int32_t>(intermediate_size_)));
    } else {
      xllm::kernel::ActivationParams activation_params;
      activation_params.input = gemm1_out;
      activation_params.output = act_out;
      activation_params.cusum_token_count =
          selected_expert_info.cusum_token_count;
      activation_params.act_mode = hidden_act_;
      activation_params.is_gated = is_gated_;
      activation_params.start_expert_id = start_expert_id_;
      activation_params.expert_size = expert_size;
      xllm::kernel::active(activation_params);
    }
  }

  torch::Tensor gemm2_out =
      create_group_gemm_output(act_out,
                               w2_,
                               selected_expert_info.token_count_slice,
                               hidden_states_dtype,
                               gemm_workspace);
  {
    xllm::kernel::GroupGemmParams group_gemm_params;
    group_gemm_params.a = act_out;
    group_gemm_params.b = w2_;
    group_gemm_params.token_count = selected_expert_info.token_count_slice;
    if (use_a8_quant_) {
      group_gemm_params.a_scale = act_out_scale;
      group_gemm_params.b_scale = w2_scale_;
    }
    group_gemm_params.max_dim = group_gemm_max_dim;
    group_gemm_params.trans_a = false;
    group_gemm_params.trans_b = true;
    group_gemm_params.a_quant_bit = use_a8_quant_ ? 8 : -1;
    group_gemm_params.output = gemm2_out;
    gemm2_out = xllm::kernel::group_gemm(group_gemm_params);
  }

  expand_hidden_states = torch::Tensor();
  selected_expert_info.input_scale = std::nullopt;
  act_out = torch::Tensor();
  return gemm2_out;
}

std::tuple<torch::Tensor, torch::Tensor> RoutedExperts::quantize_rows(
    const torch::Tensor& rows,
    const std::optional<torch::Tensor>& output,
    const std::optional<torch::Tensor>& scale) const {
  CHECK(shared_input_smooth_);
  kernel::ScaledQuantizeParams params;
  params.x = rows;
  if (input_smooth_.defined()) {
    params.smooth = input_smooth_.select(0, 0);
  }
  params.output = output;
  params.output_scale = scale;
  return kernel::scaled_quantize(params);
}

bool RoutedExperts::can_fuse_quant_expand(
    const torch::Tensor& rows,
    const torch::Tensor& expert_id) const {
  if (!use_a8_quant_ || !shared_input_smooth_ || !w13_.defined()) {
    return false;
  }
  const int64_t expert_size = w13_.size(0);
  if (rows.dim() != 2 || rows.size(1) != hidden_size_ ||
      rows.scalar_type() != torch::kBFloat16 ||
      rows.device().type() != torch::kPrivateUse1 || !rows.is_contiguous() ||
      expert_id.dim() != 2 || expert_id.size(0) != rows.size(0) ||
      expert_id.size(1) != topk_ || expert_id.scalar_type() != torch::kInt32 ||
      !expert_id.is_contiguous() || expert_id.device() != rows.device()) {
    return false;
  }
  if (input_smooth_.defined() &&
      (input_smooth_.device() != rows.device() ||
       input_smooth_.scalar_type() != torch::kFloat32 ||
       !input_smooth_.is_contiguous() || input_smooth_.dim() < 2 ||
       input_smooth_.size(1) != hidden_size_)) {
    return false;
  }
  return kernel::mlu::bangc::supports_qwen_moe_quant_expand(
      rows.size(0),
      num_total_experts_,
      expert_size,
      topk_,
      hidden_size_,
      qwen_decode_ep_size_,
      rows.get_device());
}

torch::Tensor RoutedExperts::select_experts_base(
    const torch::Tensor& hidden_states_2d,
    const torch::Tensor& reduce_weight,
    const torch::Tensor& expert_id,
    SelectedExpertInfo& selected_expert_info,
    const std::optional<torch::Tensor>& input_scale) {
  int64_t expert_size = w13_.size(0);

  // Preserve global combine indices and expose counts for local experts.
  const int64_t rows =
      hidden_states_2d.dim() == 2 ? hidden_states_2d.size(0) : 0;
  if (!use_a8_quant_ && !input_scale.has_value() &&
      hidden_states_2d.dim() == 2 && hidden_states_2d.size(1) == hidden_size_ &&
      hidden_states_2d.scalar_type() == torch::kBFloat16 &&
      hidden_states_2d.device().type() == torch::kPrivateUse1 &&
      hidden_states_2d.is_contiguous() && expert_id.dim() == 2 &&
      expert_id.size(0) == hidden_states_2d.size(0) &&
      expert_id.size(1) == topk_ && expert_id.scalar_type() == torch::kInt32 &&
      expert_id.is_contiguous() &&
      expert_id.device() == hidden_states_2d.device() &&
      reduce_weight.sizes() == expert_id.sizes() &&
      reduce_weight.scalar_type() == torch::kFloat32 &&
      reduce_weight.device() == hidden_states_2d.device() &&
      kernel::mlu::bangc::supports_qwen_moe_expand(
          rows,
          num_total_experts_,
          expert_size,
          topk_,
          hidden_size_,
          qwen_decode_ep_size_,
          hidden_states_2d.get_device())) {
    const int32_t batch = static_cast<int32_t>(hidden_states_2d.size(0));
    const int64_t routes = batch * topk_;
    torch::Tensor combine = torch::empty({routes}, expert_id.options());
    torch::Tensor count =
        torch::empty({num_total_experts_}, expert_id.options());
    torch::Tensor prefix =
        torch::empty({num_total_experts_ + 1}, expert_id.options());
    torch::Tensor expanded =
        torch::empty({routes, hidden_size_}, hidden_states_2d.options());
    if (kernel::mlu::bangc::try_qwen_moe_expand(
            torch_mlu::getCurrentMLUStream(hidden_states_2d.get_device())
                .stream(),
            expert_id.data_ptr<int32_t>(),
            hidden_states_2d.data_ptr(),
            combine.data_ptr<int32_t>(),
            count.data_ptr<int32_t>(),
            prefix.data_ptr<int32_t>(),
            expanded.data_ptr(),
            batch,
            static_cast<int32_t>(num_total_experts_),
            static_cast<int32_t>(expert_size),
            static_cast<int32_t>(start_expert_id_))) {
      selected_expert_info.reduce_weight = reduce_weight;
      selected_expert_info.combine_idx = combine;
      selected_expert_info.token_count_slice =
          count.narrow(/*dim=*/0, start_expert_id_, expert_size);
      selected_expert_info.cusum_token_count = prefix;
      return expanded;
    }
  }

  if (use_a8_quant_ && !input_scale.has_value() &&
      reduce_weight.sizes() == expert_id.sizes() &&
      reduce_weight.scalar_type() == torch::kFloat32 &&
      reduce_weight.device() == hidden_states_2d.device() &&
      can_fuse_quant_expand(hidden_states_2d, expert_id)) {
    const int32_t batch = static_cast<int32_t>(hidden_states_2d.size(0));
    const int64_t routes = batch * topk_;
    torch::Tensor combine = torch::empty({routes}, expert_id.options());
    torch::Tensor count =
        torch::empty({num_total_experts_}, expert_id.options());
    torch::Tensor prefix =
        torch::empty({num_total_experts_ + 1}, expert_id.options());
    torch::Tensor expanded = torch::empty(
        {routes, hidden_size_}, hidden_states_2d.options().dtype(torch::kChar));
    const int64_t scale_buf_elems = ((routes + 63) / 64) * 64 + 128;
    torch::Tensor expanded_scale_buf = torch::empty(
        {scale_buf_elems}, hidden_states_2d.options().dtype(torch::kFloat32));
    const float* smooth_ptr = input_smooth_.defined()
                                  ? input_smooth_.select(0, 0).data_ptr<float>()
                                  : nullptr;
    if (kernel::mlu::bangc::try_qwen_moe_quant_expand(
            torch_mlu::getCurrentMLUStream(hidden_states_2d.get_device())
                .stream(),
            expert_id.data_ptr<int32_t>(),
            hidden_states_2d.data_ptr(),
            smooth_ptr,
            combine.data_ptr<int32_t>(),
            count.data_ptr<int32_t>(),
            prefix.data_ptr<int32_t>(),
            expanded.data_ptr(),
            expanded_scale_buf.data_ptr<float>(),
            batch,
            static_cast<int32_t>(num_total_experts_),
            static_cast<int32_t>(expert_size),
            static_cast<int32_t>(start_expert_id_))) {
      selected_expert_info.reduce_weight = reduce_weight;
      selected_expert_info.combine_idx = combine;
      selected_expert_info.token_count_slice =
          count.narrow(/*dim=*/0, start_expert_id_, expert_size);
      selected_expert_info.cusum_token_count = prefix;
      selected_expert_info.input_scale =
          expanded_scale_buf.narrow(/*dim=*/0, /*start=*/0, routes);
      return expanded;
    }
  }

  // Step 1: generate expert ids (gate / routing already done by MoEGate)
  torch::Tensor gather_idx;
  torch::Tensor combine_idx;
  torch::Tensor token_count;
  std::optional<torch::Tensor> cusum_token_count;
  {
    xllm::kernel::MoeGenIdxParams moe_gen_idx_params;
    moe_gen_idx_params.expert_id = expert_id;
    moe_gen_idx_params.expert_num = num_total_experts_;
    std::vector<torch::Tensor> output_vec =
        xllm::kernel::moe_gen_idx(moe_gen_idx_params);
    gather_idx = output_vec[0];
    combine_idx = output_vec[1];
    token_count = output_vec[2];
    // Base path uses cusum_token_count
    cusum_token_count = output_vec[3];
  }

  // Step 2: expand and quantize input if needed
  torch::Tensor expand_hidden_states;
  torch::Tensor hidden_states_scale;
  torch::Tensor token_count_slice;

  // Base path: slice the token count for local experts
  token_count_slice =
      token_count.slice(0, start_expert_id_, start_expert_id_ + expert_size);

  if (use_a8_quant_ && !input_scale.has_value()) {
    xllm::kernel::ScaledQuantizeParams scaled_quantize_params;
    scaled_quantize_params.x = hidden_states_2d;
    if (input_smooth_.defined()) {
      scaled_quantize_params.smooth = input_smooth_.slice(
          0, start_expert_id_, start_expert_id_ + expert_size);
    }
    scaled_quantize_params.gather_index_start_position =
        cusum_token_count.value().index({start_expert_id_}).unsqueeze(0);
    scaled_quantize_params.token_count = token_count_slice;
    scaled_quantize_params.gather_index = gather_idx;
    scaled_quantize_params.act_mode = "none";
    scaled_quantize_params.active_coef = 1.0;
    scaled_quantize_params.is_gated = false;
    scaled_quantize_params.quant_type = torch::kChar;
    std::tie(expand_hidden_states, hidden_states_scale) =
        xllm::kernel::scaled_quantize(scaled_quantize_params);
  } else {
    xllm::kernel::MoeExpandInputParams moe_expand_input_params;
    moe_expand_input_params.input = hidden_states_2d;
    moe_expand_input_params.gather_index = gather_idx;
    moe_expand_input_params.cusum_token_count = cusum_token_count;
    moe_expand_input_params.start_expert_id = start_expert_id_;
    moe_expand_input_params.expert_size = expert_size;
    expand_hidden_states =
        xllm::kernel::moe_expand_input(moe_expand_input_params);
    if (input_scale.has_value()) {
      CHECK(use_a8_quant_);
      CHECK_EQ(hidden_states_2d.scalar_type(), torch::kChar);
      // The width-one expand kernel stages a contiguous source in SRAM.
      // Metadata scales have a row stride, so compact them before expansion.
      moe_expand_input_params.input =
          input_scale.value().contiguous().unsqueeze(1);
      hidden_states_scale =
          xllm::kernel::moe_expand_input(moe_expand_input_params).flatten();
    }
  }

  // collect the selected tensor
  selected_expert_info.reduce_weight = reduce_weight;
  selected_expert_info.combine_idx = combine_idx;
  selected_expert_info.token_count_slice = token_count_slice;
  selected_expert_info.cusum_token_count = cusum_token_count;
  if (use_a8_quant_) {
    selected_expert_info.input_scale = hidden_states_scale;
  }

  return expand_hidden_states;
}

torch::Tensor RoutedExperts::forward(
    const torch::Tensor& hidden_states_2d,
    const RouteInfo& route,
    torch::ScalarType hidden_states_dtype,
    const std::optional<torch::Tensor>& input_scale) {
  int64_t group_gemm_max_dim = hidden_states_2d.size(0);
  SelectedExpertInfo selected_expert_info;
  torch::Tensor expand_hidden_states = select_experts_base(hidden_states_2d,
                                                           route.reduce_weight,
                                                           route.expert_id,
                                                           selected_expert_info,
                                                           input_scale);

  torch::Tensor gemm2_out = forward_expanded(std::move(expand_hidden_states),
                                             hidden_states_dtype,
                                             group_gemm_max_dim,
                                             selected_expert_info);

  return combine(gemm2_out, selected_expert_info);
}

torch::Tensor RoutedExperts::combine(const torch::Tensor& output,
                                     const SelectedExpertInfo& selected,
                                     const torch::Tensor& shared) const {
  kernel::MoeCombineResultParams params;
  params.input = output;
  params.reduce_weight = selected.reduce_weight;
  params.gather_ids = selected.combine_idx;
  params.cusum_token_count = selected.cusum_token_count;
  params.start_expert_id = start_expert_id_;
  params.expert_size = num_experts_per_rank_;
  params.bias = std::nullopt;
  if (shared.defined()) {
    params.residual = shared.reshape({-1, shared.size(-1)});
  }
  return kernel::moe_combine_result(params);
}

namespace {

void check_ct_expert(const StateDict& projection_dict,
                     int64_t in_features,
                     int64_t out_features,
                     int64_t group_size) {
  const std::string module(projection_dict.prefix());
  torch::Tensor weight = projection_dict.get_tensor("weight");
  CHECK(!weight.defined() || weight.dim() == 2)
      << "W4A8 expert packed weight must be 2D: " << module;
  torch::Tensor scale = projection_dict.get_tensor("weight_scale");
  if (scale.defined()) {
    CHECK(scale.sizes() ==
          torch::IntArrayRef({out_features, in_features / group_size}))
        << "W4A8 expert group scale shape mismatch: " << module;
    CHECK(scale.is_floating_point())
        << "W4A8 scale must be floating point: " << module;
  }
}

// Keep both projections on CPU until all shards arrive and fusion is validated.
void load_ct_smooth(const StateDict& state_dict,
                    torch::Tensor& smooth,
                    std::vector<torch::Tensor>& tensors,
                    bool& is_loaded) {
  if (is_loaded) {
    return;
  }
  const int64_t num_experts = smooth.size(0);
  std::vector<std::string> prefixes;
  prefixes.reserve(num_experts * 2);
  for (int64_t expert = 0; expert < num_experts; ++expert) {
    prefixes.emplace_back(std::to_string(expert) + ".gate_proj.");
    prefixes.emplace_back(std::to_string(expert) + ".up_proj.");
  }
  if (!weight::load_tensor_list(state_dict,
                                prefixes,
                                "smooth",
                                /*dim=*/-1,
                                /*rank=*/0,
                                /*world_size=*/1,
                                tensors)) {
    return;
  }
  const auto paired =
      torch::stack(tensors).view({num_experts, 2, smooth.size(1)});
  const auto gate_smooth = paired.select(/*dim=*/1, /*index=*/0);
  CHECK(torch::allclose(
      gate_smooth.to(torch::kFloat32),
      paired.select(/*dim=*/1, /*index=*/1).to(torch::kFloat32)))
      << "gate_proj and up_proj smooth must match: " << state_dict.prefix();
  smooth.copy_(gate_smooth);
  is_loaded = true;
  tensors.clear();
}

}  // namespace

void RoutedExperts::load_ct_experts(const StateDict& state_dict) {
  if (state_dict.size() == 0) {
    return;
  }

  const int64_t rank = tp_pg_->rank();
  const int64_t world_size = tp_pg_->world_size();
  const int64_t start_expert_id = start_expert_id_;
  const int64_t num_experts_per_rank = num_experts_per_rank_;
  const bool w4 = moe_weight_bits_ == 4;
  std::vector<std::string> prefixes = {"gate_proj.", "up_proj."};
  for (int64_t expert = 0; expert < num_total_experts_; ++expert) {
    const std::string prefix = std::to_string(expert) + ".";
    auto expert_dict = state_dict.get_dict_with_prefix(prefix);
    if (expert_dict.size() == 0) {
      continue;
    }

    for (const std::string& projection :
         {"gate_proj.", "up_proj.", "down_proj."}) {
      std::string module =
          std::string(state_dict.prefix()) + prefix + projection;
      module.pop_back();
      torch::Tensor weight = expert_dict.get_tensor(projection + "weight");
      CHECK(!weight.defined() || weight.scalar_type() == torch::kInt8)
          << "Compressed-tensors expert weight must be INT8: " << module;
      const bool down = projection == "down_proj.";
      if (w4) {
        check_ct_expert(expert_dict.get_dict_with_prefix(projection),
                        down ? intermediate_size_ : hidden_size_,
                        down ? hidden_size_ : intermediate_size_,
                        quant_args_.group_size());
      } else {
        check_ct_scale(expert_dict.get_tensor(projection + "weight_scale"),
                       module);
      }
      if (quant_args_.preserve_smooth()) {
        const auto smooth = expert_dict.get_tensor(projection + "smooth");
        CHECK(!smooth.defined() ||
              (smooth.is_floating_point() && smooth.dim() == 1 &&
               smooth.numel() == (down ? intermediate_size_ : hidden_size_)))
            << "Compressed-tensors expert smooth shape or dtype mismatch: "
            << module;
      }
    }
  }

  LOAD_MOE_FUSED_WEIGHT("weight", w1, w3, w13);
  LOAD_MOE_FUSED_WEIGHT("weight_scale", w1_scale, w3_scale, w13_scale);
  LOAD_MOE_WEIGHT("down_proj.", "weight", w2, 1);
  LOAD_MOE_WEIGHT("down_proj.", "weight_scale", w2_scale, w4 ? 1 : -1);
  if (quant_args_.preserve_smooth()) {
    load_ct_smooth(
        state_dict, input_smooth_, input_smooth_list_, input_smooth_is_loaded_);
    LOAD_MOE_WEIGHT("down_proj.", "smooth", act_smooth, 0);
  }
}

void RoutedExperts::load_experts(const StateDict& state_dict) {
  if (quant_args_.is_compressed_tensors_w8a8_dynamic()) {
    load_ct_experts(state_dict);
    return;
  }
  const int64_t rank = tp_pg_->rank();
  const int64_t world_size = tp_pg_->world_size();
  const int64_t start_expert_id = start_expert_id_;
  const int64_t num_experts_per_rank = num_experts_per_rank_;
  const int64_t num_total_experts = num_total_experts_;
  std::vector<std::string> prefixes = {"gate_proj.", "up_proj."};
  if (use_a8_quant_) {
    LOAD_MOE_FUSED_WEIGHT("qweight", w1, w3, w13);
    LOAD_MOE_FUSED_WEIGHT("per_channel_scale", w1_scale, w3_scale, w13_scale);
    // When supporting DeepEP All2All mode,
    // we need to load the complete set of expert weights corresponding to
    // "up_proj.smooth". Note that even if deep EP mode is not enabled, it
    // remains possible to retrieve the smooth quantization information for a
    // subset of experts. Therefore, we intentionally do not check whether
    // deep_ep_ is enabled in this case.
    LOAD_MOE_ALL_EXPERT_WEIGHT("up_proj.", "smooth", input_smooth, -1);
    LOAD_MOE_WEIGHT("down_proj.", "qweight", w2, 1);
    // Group-wise down-projection scales follow the TP-sharded intermediate
    // dimension, unlike per-channel scales which remain [experts, hidden].
    LOAD_MOE_WEIGHT("down_proj.",
                    "per_channel_scale",
                    w2_scale,
                    quant_args_.group_size() > 0 ? 1 : -1);
    LOAD_MOE_WEIGHT("down_proj.", "smooth", act_smooth, 0);
  } else {
    LOAD_MOE_FUSED_WEIGHT("weight", w1, w3, w13);
    LOAD_MOE_WEIGHT("down_proj.", "weight", w2, 1);
  }
}

void RoutedExperts::ensure_weights_verified() {
  if (quant_args_.is_compressed_tensors_w8a8_dynamic() && !ct_verified_) {
    verify_loaded_weights();
    ct_verified_ = true;
  }
}

void RoutedExperts::verify_loaded_weights() const {
  if (!use_a8_quant_) {
    return;
  }
  if (quant_args_.is_compressed_tensors_w8a8_dynamic()) {
    CHECK(w13_scale_is_loaded_ && w2_scale_is_loaded_)
        << "Missing compressed-tensors expert weight scales";
    if (quant_args_.preserve_smooth()) {
      CHECK(input_smooth_is_loaded_ && act_smooth_is_loaded_)
          << "Missing compressed-tensors expert smooth tensors";
    }
    CHECK(w13_is_loaded_)
        << "Compressed-tensors expert gate_proj/up_proj weight was not "
           "fully loaded.";
    CHECK(w2_is_loaded_)
        << "Compressed-tensors expert down_proj weight was not fully loaded.";
    return;
  }
  CHECK(w13_is_loaded_)
      << "SmoothQuant is enabled but expert gate_proj/up_proj qweight was not "
         "fully loaded. This usually means the checkpoint is missing required "
         "expert qweight tensors.";
  CHECK(w2_is_loaded_)
      << "SmoothQuant is enabled but expert down_proj qweight was not fully "
         "loaded. This usually means the checkpoint is missing required "
         "expert qweight tensors.";
}

void RoutedExperts::prepare_expert_weights() {
  // Determine whether one quantized row is valid for every routed expert.
  // Every EP rank holds all experts' input smooth, so the decision is uniform.
  // Expert-specific smooth remains supported by quantizing after BF16 gather.
  if (use_a8_quant_ && !input_smooth_checked_ &&
      (!input_smooth_.defined() || input_smooth_is_loaded_)) {
    shared_input_smooth_ =
        !input_smooth_.defined() ||
        torch::equal(
            input_smooth_,
            input_smooth_.select(0, 0).unsqueeze(0).expand_as(input_smooth_));
    input_smooth_checked_ = true;
  }
  if (use_a8_quant_ && w13_scale_is_loaded_ && w2_scale_is_loaded_) {
    // This conversion reallocates registered scale tensors, so do it before
    // MLU graph capture begins and owns its temporary allocation pool.
    prepare_scale_layout();
    if (!fused_moe_ffn_ && w13_is_loaded_ && w2_is_loaded_ &&
        act_smooth_is_loaded_) {
      fused_moe_ffn_ = kernel::mlu::bangc::PackedMoeFfn::try_pack(
          {w13_, w2_, w13_scale_, w2_scale_, act_smooth_},
          {.weight_bits = moe_weight_bits_,
           .group_size = quant_args_.group_size(),
           .output_dtype = options_.dtype().toScalarType(),
           .is_gated = is_gated_,
           .activation = hidden_act_,
           .swiglu_limit = swiglu_limit_});
    }
  }
}

void RoutedExperts::load_state_dict(
    const StateDict& dict,
    const std::optional<FusedProjections>& fused,
    bool pack) {
  load_experts(dict);
  if (fused) {
    load_fused(dict, *fused);
  }
  if (pack) {
    prepare_expert_weights();
  } else {
    prepare_scale_layout();
  }
}

void RoutedExperts::load_fused(const StateDict& state_dict,
                               const FusedProjections& projections) {
  if (use_a8_quant_) {
    const bool gate_up_loaded =
        w13_is_loaded_ && w13_scale_is_loaded_ && input_smooth_is_loaded_;
    if (!gate_up_loaded && projections.gate_up_quantized) {
      CHECK(moe_weight::try_load_gate_up_sq(state_dict,
                                            tp_pg_->rank(),
                                            tp_pg_->world_size(),
                                            start_expert_id_,
                                            num_experts_per_rank_,
                                            w13_,
                                            w13_scale_,
                                            input_smooth_,
                                            w13_is_loaded_,
                                            w13_scale_is_loaded_,
                                            input_smooth_is_loaded_))
          << "failed to load gate_up smoothquant weights for "
          << state_dict.prefix();
    }

    const bool down_loaded =
        w2_is_loaded_ && w2_scale_is_loaded_ && act_smooth_is_loaded_;
    if (!down_loaded && projections.down_quantized) {
      CHECK(moe_weight::try_load_down_sq(state_dict,
                                         tp_pg_->rank(),
                                         tp_pg_->world_size(),
                                         start_expert_id_,
                                         num_experts_per_rank_,
                                         w2_,
                                         w2_scale_,
                                         act_smooth_,
                                         w2_is_loaded_,
                                         w2_scale_is_loaded_,
                                         act_smooth_is_loaded_))
          << "failed to load down smoothquant weights for "
          << state_dict.prefix();
    }

    return;
  }
  if (!w13_is_loaded_ && projections.gate_up.defined()) {
    const auto shard = moe_weight::slice_experts(
        moe_weight::shard_gate_up(
            projections.gate_up, tp_pg_->rank(), tp_pg_->world_size()),
        start_expert_id_,
        num_experts_per_rank_);
    CHECK_EQ(w13_.sizes(), shard.sizes())
        << state_dict.prefix() << "gate_up_proj";
    w13_.copy_(shard);
    w13_is_loaded_ = true;
  }
  if (!w2_is_loaded_ && projections.down.defined()) {
    const auto shard = moe_weight::slice_experts(
        moe_weight::shard_last_dim(projections.down,
                                   tp_pg_->rank(),
                                   tp_pg_->world_size(),
                                   w2_.size(-1)),
        start_expert_id_,
        num_experts_per_rank_);
    CHECK_EQ(w2_.sizes(), shard.sizes()) << state_dict.prefix() << "down_proj";
    w2_.copy_(shard);
    w2_is_loaded_ = true;
  }
}

std::optional<RoutedExperts::Weights> RoutedExperts::mega_moe_weights() const {
  if (!w13_is_loaded_ || !w2_is_loaded_ ||
      (use_a8_quant_ && (!w13_scale_is_loaded_ || !w2_scale_is_loaded_ ||
                         !shared_input_smooth_))) {
    return std::nullopt;
  }
  Weights weights{.w13 = w13_, .w2 = w2_};
  if (use_a8_quant_) {
    weights.w13_scale = w13_scale_;
    weights.w2_scale = w2_scale_;
    if (input_smooth_.defined()) {
      weights.input_smooth = input_smooth_.select(0, 0).contiguous();
    }
    if (act_smooth_is_loaded_) {
      weights.act_smooth = act_smooth_;
    }
  }
  return weights;
}
}  // namespace xllm::layer
