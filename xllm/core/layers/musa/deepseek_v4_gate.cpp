/* Copyright 2025-2026 The xLLM Authors.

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

#include "deepseek_v4_gate.h"

#include <glog/logging.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#include "kernels/ops_api.h"

namespace xllm {
namespace layer {
namespace {

torch::Tensor renormalize_topk_weights(const torch::Tensor& topk_weights) {
  auto denom = topk_weights.sum(-1, true);
  denom = torch::clamp_min(denom, 1e-20);
  // TorchMUSA 2.9 div.Tensor can silently miscompute broadcast division.
  return topk_weights * denom.reciprocal();
}

torch::Tensor contiguous_if_needed(const torch::Tensor& tensor) {
  return tensor.is_contiguous() ? tensor : tensor.contiguous();
}

bool dsv4_musa_fused_topk_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FUSED_TOPK");
    return env == nullptr ||
           (std::string(env) != "0" && std::string(env) != "false" &&
            std::string(env) != "FALSE");
  }();
  return enabled;
}

bool dsv4_musa_gate_gemv_enabled() {
  const char* env = std::getenv("XLLM_DSV4_MUSA_FUSED_GATE_GEMV");
  return env == nullptr ||
         (std::string(env) != "0" && std::string(env) != "false" &&
          std::string(env) != "FALSE");
}

int64_t dsv4_musa_gate_gemv_max_tokens() {
  const char* env =
      std::getenv("XLLM_DSV4_MUSA_FUSED_GATE_GEMV_MAX_TOKENS");
  if (env == nullptr || env[0] == '\0') {
    return 4;
  }
  char* end = nullptr;
  const int64_t value = std::strtoll(env, &end, 10);
  return end == env || value < 1 ? 4 : value;
}

void log_gate_gemv_once(int64_t num_tokens,
                        int64_t hidden_size,
                        int64_t num_experts) {
  static std::once_flag once;
  std::call_once(once, [=]() {
    LOG(INFO) << "[DSV4_MUSA_GATE_GEMV] enabled for decode: tokens="
              << num_tokens << " hidden=" << hidden_size
              << " experts=" << num_experts;
  });
}

}  // namespace

DeepseekV4GateImpl::DeepseekV4GateImpl(const ModelContext& context,
                                       int32_t layer_id)
    : DeepseekV4GateImpl(context.get_model_args(),
                         layer_id,
                         context.get_tensor_options()) {}

DeepseekV4GateImpl::DeepseekV4GateImpl(const ModelArgs& args,
                                       int32_t layer_id,
                                       const torch::TensorOptions& options) {
  hidden_size_ = args.hidden_size();
  n_routed_experts_ = args.n_routed_experts();
  topk_ = args.n_activated_experts() > 0 ? args.n_activated_experts()
                                         : args.num_experts_per_tok();
  n_hash_layers_ = args.n_hash_layers();
  route_scale_ = args.routed_scaling_factor();
  score_func_ = args.scoring_func().empty() ? std::string("softmax")
                                            : args.scoring_func();
  hash_layer_ = layer_id >= 0 && layer_id < n_hash_layers_;
  // The separately constructed MTP target model carries
  // num_speculative_tokens=0 even though its whole-graph verify bucket has two
  // rows (accepted token + one draft token).  Keep the target's decode routing
  // workspaces large enough for that q2 capture as well as the normal model.
  decode_workspace_tokens_ =
      std::max<int64_t>(2, args.num_speculative_tokens() + 1);

  CHECK_GT(hidden_size_, 0)
      << "DeepseekV4Gate requires hidden_size > 0, got " << hidden_size_;
  CHECK_GT(n_routed_experts_, 0)
      << "DeepseekV4Gate requires n_routed_experts > 0, got "
      << n_routed_experts_;
  CHECK_GT(topk_, 0) << "DeepseekV4Gate requires topk > 0, got " << topk_;
  CHECK_LE(topk_, n_routed_experts_)
      << "DeepseekV4Gate topk must be <= n_routed_experts, got topk=" << topk_
      << ", n_routed_experts=" << n_routed_experts_;

  auto gate_options = options.dtype(torch::kFloat32);
  weight_ = register_parameter(
      "weight",
      torch::empty({n_routed_experts_, hidden_size_}, gate_options),
      /*requires_grad=*/false);

  if (hash_layer_) {
    const int64_t vocab_size = args.vocab_size();
    CHECK_GT(vocab_size, 0)
        << "DeepseekV4Gate hash layer requires vocab_size > 0, got "
        << vocab_size;
    tid2eid_ = register_parameter(
        "tid2eid",
        torch::empty({vocab_size, topk_},
                     options.dtype(torch::kInt32).device(options.device())),
        /*requires_grad=*/false);
  } else {
    bias_ = register_parameter(
        "bias",
        torch::empty({n_routed_experts_},
                     options.dtype(torch::kFloat32).device(options.device())),
        /*requires_grad=*/false);
  }
}

std::tuple<torch::Tensor, torch::Tensor> DeepseekV4GateImpl::forward(
    const torch::Tensor& hidden_states,
    const std::optional<torch::Tensor>& input_ids) {
  CHECK(hidden_states.defined())
      << "DeepseekV4Gate::forward hidden_states is undefined";
  CHECK_EQ(hidden_states.size(-1), hidden_size_)
      << "DeepseekV4Gate::forward hidden_states last dim mismatch, expected "
      << hidden_size_ << " got " << hidden_states.size(-1);

  const int64_t num_tokens = hidden_states.numel() / hidden_size_;
  torch::Tensor logits;
  if (dsv4_musa_gate_gemv_enabled() && weight_bf16_.defined() &&
      num_tokens <= dsv4_musa_gate_gemv_max_tokens() &&
      (hidden_states.scalar_type() == torch::kBFloat16 ||
       hidden_states.scalar_type() == torch::kFloat16 ||
       hidden_states.scalar_type() == torch::kFloat32)) {
    auto input_2d = hidden_states.reshape({num_tokens, hidden_size_});
    kernel::DeepseekV4GateGemvParams params;
    params.input = input_2d;
    params.weight = weight_bf16_;
    if (num_tokens > 0 && decode_logits_output_.defined() &&
        decode_logits_output_.size(0) >= num_tokens) {
      params.output = decode_logits_output_.narrow(
          /*dim=*/0, /*start=*/0, /*length=*/num_tokens);
    }
    auto logits_2d = kernel::deepseek_v4_gate_gemv(params);
    if (logits_2d.defined()) {
      auto output_shape = hidden_states.sizes().vec();
      output_shape.back() = n_routed_experts_;
      logits = logits_2d.reshape(output_shape);
      log_gate_gemv_once(num_tokens, hidden_size_, n_routed_experts_);
    }
  }
  if (!logits.defined() && dsv4_musa_gate_gemv_enabled() &&
      weight_bf16_.defined() &&
      num_tokens > dsv4_musa_gate_gemv_max_tokens() &&
      hidden_states.scalar_type() == torch::kBFloat16) {
    auto input_2d = hidden_states.reshape({num_tokens, hidden_size_});
    kernel::DeepseekV4GateBf16Fp32Params params;
    params.input = input_2d;
    params.weight = weight_bf16_;
    auto logits_2d = kernel::deepseek_v4_gate_bf16_fp32(params);
    if (logits_2d.defined()) {
      auto output_shape = hidden_states.sizes().vec();
      output_shape.back() = n_routed_experts_;
      logits = logits_2d.reshape(output_shape);
    }
  }
  if (!logits.defined()) {
    auto gate_input = hidden_states;
    if (gate_input.scalar_type() != torch::kFloat32) {
      gate_input = gate_input.to(torch::kFloat32);
    }
    logits = torch::matmul(gate_input, weight_.transpose(0, 1));
  }
  if (dsv4_musa_fused_topk_enabled()) {
    auto [topk_weights, topk_idx] = select_experts_fused_hash(logits, input_ids);
    if (topk_weights.defined() && topk_idx.defined()) {
      return std::make_tuple(topk_weights, topk_idx);
    }
    std::tie(topk_weights, topk_idx) = select_experts_fused_topk(logits);
    if (topk_weights.defined() && topk_idx.defined()) {
      return std::make_tuple(topk_weights, topk_idx);
    }
  }
  return select_experts_native(logits, input_ids);
}

std::tuple<torch::Tensor, torch::Tensor>
DeepseekV4GateImpl::select_experts_fused_hash(
    const torch::Tensor& router_logits,
    const std::optional<torch::Tensor>& input_ids) const {
  if (!hash_layer_ || !input_ids.has_value() || !input_ids.value().defined() ||
      !tid2eid_.defined()) {
    return std::make_tuple(torch::Tensor(), torch::Tensor());
  }
  if (score_func_to_norm_type(score_func_) != 2) {
    return std::make_tuple(torch::Tensor(), torch::Tensor());
  }

  auto logits_2d = router_logits.reshape({-1, router_logits.size(-1)});
  if (input_ids.value().numel() != logits_2d.size(0)) {
    return std::make_tuple(torch::Tensor(), torch::Tensor());
  }

  kernel::MoeGatingTopKHashParams params;
  params.x = contiguous_if_needed(logits_2d);
  params.k = topk_;
  params.bias = c10::nullopt;
  params.input_ids =
      contiguous_if_needed(input_ids.value().reshape({-1}));
  params.tid2eid = tid2eid_;
  params.k_group = 1;
  params.group_count = 1;
  params.group_select_mode = 1;
  params.norm_type = 2;
  params.renorm = 1;
  params.out_flag = false;
  params.routed_scaling_factor = route_scale_;
  params.eps = 1e-20;
  if (logits_2d.size(0) > 0 && decode_topk_weights_output_.defined() &&
      decode_topk_ids_output_.defined() &&
      decode_topk_weights_output_.size(0) >= logits_2d.size(0) &&
      decode_topk_ids_output_.size(0) >= logits_2d.size(0)) {
    params.topk_weights_output = decode_topk_weights_output_.narrow(
        /*dim=*/0, /*start=*/0, /*length=*/logits_2d.size(0));
    params.topk_ids_output = decode_topk_ids_output_.narrow(
        /*dim=*/0, /*start=*/0, /*length=*/logits_2d.size(0));
  }

  auto [topk_weights, topk_idx, score_out] =
      kernel::moe_gating_top_k_hash(params);
  (void)score_out;

  std::vector<int64_t> output_shape;
  output_shape.reserve(static_cast<size_t>(router_logits.dim()));
  for (int64_t i = 0; i + 1 < router_logits.dim(); ++i) {
    output_shape.push_back(router_logits.size(i));
  }
  output_shape.push_back(topk_);
  return std::make_tuple(topk_weights.reshape(output_shape),
                         topk_idx.reshape(output_shape).to(torch::kInt32));
}

std::tuple<torch::Tensor, torch::Tensor>
DeepseekV4GateImpl::select_experts_fused_topk(
    const torch::Tensor& router_logits) const {
  if (hash_layer_) {
    return std::make_tuple(torch::Tensor(), torch::Tensor());
  }

  // The xLLM CUDA/MUSA top-k kernels match SGLang's noaux_tc router semantics:
  // select on score(logits) + correction_bias, output the unbiased selected
  // weights, renormalize, then apply routed_scaling_factor.
  const int64_t norm_type = score_func_to_norm_type(score_func_);
  if (norm_type != 1 && norm_type != 2) {
    return std::make_tuple(torch::Tensor(), torch::Tensor());
  }

  CHECK(bias_.defined())
      << "DeepseekV4Gate fused topk requires correction bias for non-hash layer";
  kernel::MoeFusedTopkParams params;
  params.input = contiguous_if_needed(router_logits);
  params.topk = topk_;
  params.num_expert_group = 1;
  params.topk_group = 1;
  params.normalize = true;
  params.normed_by = "topk_logit";
  params.scoring_func = norm_type == 1 ? "sigmoid" : "sqrtsoftplus";
  params.route_scale = route_scale_;
  params.e_score_correction_bias =
      bias_.scalar_type() == torch::kFloat32
          ? contiguous_if_needed(bias_)
          : contiguous_if_needed(bias_.to(torch::kFloat32));
  const int64_t router_tokens = router_logits.numel() / n_routed_experts_;
  if (router_tokens > 0 && decode_topk_weights_output_.defined() &&
      decode_topk_ids_output_.defined() &&
      decode_topk_weights_output_.size(0) >= router_tokens &&
      decode_topk_ids_output_.size(0) >= router_tokens) {
    params.topk_weights_output = decode_topk_weights_output_.narrow(
        /*dim=*/0, /*start=*/0, /*length=*/router_tokens);
    params.topk_ids_output = decode_topk_ids_output_.narrow(
        /*dim=*/0, /*start=*/0, /*length=*/router_tokens);
  }

  return kernel::moe_active_topk(params);
}

std::tuple<torch::Tensor, torch::Tensor>
DeepseekV4GateImpl::select_experts_native(
    const torch::Tensor& router_logits,
    const std::optional<torch::Tensor>& input_ids) const {
  torch::Tensor scores;
  const int64_t norm_type = score_func_to_norm_type(score_func_);
  if (norm_type == 0) {
    scores = torch::softmax(router_logits, -1);
  } else if (norm_type == 1) {
    scores = torch::sigmoid(router_logits);
  } else {
    scores = torch::softplus(router_logits).sqrt();
  }

  auto original_scores = scores;
  if (!hash_layer_ && bias_.defined()) {
    scores = scores + bias_.to(scores.dtype());
  }

  torch::Tensor topk_idx;
  if (hash_layer_ && input_ids.has_value() && input_ids.value().defined() &&
      tid2eid_.defined()) {
    auto lookup_ids = input_ids.value().to(torch::kLong);
    topk_idx = tid2eid_.index({lookup_ids});
  } else {
    topk_idx = std::get<1>(torch::topk(scores,
                                       topk_,
                                       /*dim=*/-1,
                                       /*largest=*/true,
                                       /*sorted=*/false));
  }

  auto gather_idx = topk_idx.to(torch::kLong);
  auto topk_weights = original_scores.gather(-1, gather_idx);
  topk_weights = renormalize_topk_weights(topk_weights) * route_scale_;
  return std::make_tuple(topk_weights, gather_idx.to(torch::kInt32));
}

void DeepseekV4GateImpl::load_state_dict(const StateDict& state_dict) {
  if (state_dict.size() == 0) {
    return;
  }

  auto gate_weight = state_dict.get_tensor("weight");
  CHECK(gate_weight.defined())
      << "DeepseekV4Gate missing weight in state_dict with prefix "
      << state_dict.prefix();
  {
    torch::NoGradGuard no_grad;
    auto device_weight = gate_weight.to(weight_.device()).contiguous();
    weight_.copy_(device_weight.to(weight_.dtype()));
    if (gate_weight.scalar_type() == torch::kBFloat16) {
      weight_bf16_ = device_weight.to(torch::kBFloat16).contiguous();
    } else {
      weight_bf16_ = torch::Tensor();
    }
  }
  const auto decode_options = weight_.options().dtype(torch::kFloat32);
  decode_logits_output_ = torch::empty(
      {decode_workspace_tokens_, n_routed_experts_}, decode_options);
  decode_topk_weights_output_ =
      torch::empty({decode_workspace_tokens_, topk_}, decode_options);
  decode_topk_ids_output_ =
      torch::empty({decode_workspace_tokens_, topk_},
                   decode_options.dtype(torch::kInt32));

  if (hash_layer_) {
    auto tid2eid = state_dict.get_tensor("tid2eid");
    if (!tid2eid.defined()) {
      tid2eid = state_dict.get_tensor("tid2eid.weight");
    }
    CHECK(tid2eid.defined()) << "DeepseekV4Gate hash layer missing tid2eid in "
                                "state_dict with prefix "
                             << state_dict.prefix();
    torch::NoGradGuard no_grad;
    tid2eid_.copy_(tid2eid.to(tid2eid_.device()).to(tid2eid_.dtype()));
    return;
  }

  auto bias = state_dict.get_tensor("bias");
  if (!bias.defined()) {
    bias = state_dict.get_tensor("e_score_correction_bias");
  }
  CHECK(bias.defined()) << "DeepseekV4Gate non-hash layer missing bias (or "
                        << "e_score_correction_bias) in state_dict with prefix "
                        << state_dict.prefix();
  {
    torch::NoGradGuard no_grad;
    bias_.copy_(bias.to(bias_.device()).to(bias_.dtype()));
  }
}

int64_t DeepseekV4GateImpl::score_func_to_norm_type(
    const std::string& score_func) const {
  std::string lowered = score_func;
  std::transform(
      lowered.begin(), lowered.end(), lowered.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
      });

  if (lowered == "softmax") {
    return 0;
  }
  if (lowered == "sigmoid") {
    return 1;
  }
  if (lowered == "sqrtsoftplus") {
    return 2;
  }

  CHECK(false) << "DeepseekV4Gate unsupported score_func: " << score_func;
  return 0;
}

}  // namespace layer
}  // namespace xllm
