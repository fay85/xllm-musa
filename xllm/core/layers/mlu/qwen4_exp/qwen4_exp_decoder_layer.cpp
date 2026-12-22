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
#include "core/layers/mlu/qwen4_exp/qwen4_exp_decoder_layer.h"

#include "core/framework/config/eplb_config.h"
#include "core/kernels/mlu/bangc/include/qwen_gr.h"
#include "core/layers/common/dp_utils.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ops.h"
namespace xllm::layer {
Qwen4ExpDecoderLayerImpl::Qwen4ExpDecoderLayerImpl(const ModelContext& context,
                                                   int32_t layer_id)
    : args_(context.get_model_args()),
      parallel_args_(context.get_parallel_args()),
      options_(context.get_tensor_options()) {
  if (args_.layer_types().at(layer_id) == "linear_attention") {
    gdn_ = register_module("linear_attn",
                           Qwen3_5GatedDeltaNet(args_,
                                                context.get_quant_args(),
                                                context.get_parallel_args(),
                                                options_));
  }
  if (!gdn_) {
    qsa_ = register_module("self_attn", Qwen4ExpQSA(context));
  }
  CHECK_NE(EPLBConfig::get_instance().expert_parallel_degree(), 2)
      << "Qwen4Exp initial implementation uses TP MoE; deep EP is not enabled.";
  const auto& streams = context.stream_registry();
  moe_ = register_module(
      "mlp",
      Qwen3_5FusedMoE(args_,
                      FusedMoEArgs{.is_gated = true},
                      context.get_quant_args(),
                      context.get_parallel_args(),
                      options_,
                      streams->get(ExecutionStreamRole::COMMUNICATION),
                      streams->get(ExecutionStreamRole::AUXILIARY_COMPUTE)));
  if (std::count(args_.ple_layer_ids().begin(),
                 args_.ple_layer_ids().end(),
                 layer_id + 1) > 0) {
    ple_ = register_module("ple", Qwen4ExpPLE(context));
  }
}
void Qwen4ExpDecoderLayerImpl::initialize_request_state(KVCache& cache) {
  if (ple_) {
    ple_->initialize_request_state(cache);
  }
}

void Qwen4ExpDecoderLayerImpl::load_state_dict(const StateDict& dict) {
  if (gdn_) {
    gdn_->load_state_dict(dict.get_dict_with_prefix("linear_attn."));
  }
  if (qsa_) {
    qsa_->load_state_dict(dict.get_dict_with_prefix("self_attn."));
  }
  moe_->load_state_dict(dict.get_dict_with_prefix("mlp."));
  if (ple_) {
    ple_->load_state_dict(dict.get_dict_with_prefix("ple."));
  }
  for (const auto& [name, unused] : dict) {
    if (name.starts_with("mlp.")) {
      loaded_weights_.insert(name);
      continue;
    }
    if (name.starts_with("linear_attn.") || name.starts_with("self_attn.") ||
        name.starts_with("ple.")) {
      continue;
    }
    auto value = dict.get_tensor(name);
    weights_[name] = value.to(options_).clone();
    if (name.ends_with("hc_norm.weight")) {
      norms_[name].load_weight(
          weights_.at(name), args_.hidden_size(), args_.rms_norm_eps());
    }
  }
  // Check both keys after each relevant shard; Down and Inject may arrive
  // separately.
  prepare_hc_bw(dict, "attn_hyper_connection.", attn_hc_bw_);
  prepare_hc_bw(dict, "mlp_hyper_connection.", mlp_hc_bw_);
  if (kernel::mlu::bangc::is_valid(attn_hc_bw_)) {
    attn_down_inject_ = torch::Tensor();
  } else {
    prepare_down_inject(dict, "attn_hyper_connection.", attn_down_inject_);
  }
  if (kernel::mlu::bangc::is_valid(mlp_hc_bw_)) {
    mlp_down_inject_ = torch::Tensor();
  } else {
    prepare_down_inject(dict, "mlp_hyper_connection.", mlp_down_inject_);
  }
}

void Qwen4ExpDecoderLayerImpl::prepare_hc_bw(
    const StateDict& dict,
    const std::string& prefix,
    kernel::mlu::bangc::HcBwPackedWeights& packed) {
  if (kernel::mlu::bangc::is_valid(packed)) {
    return;
  }
  const std::string norm_key = prefix + "hc_norm.weight";
  const std::string down_key = prefix + "input_mix_weight_down.weight";
  const std::string up_key = prefix + "input_mix_weight_up.weight";
  const std::string inject_key = prefix + "block_inject_weight.weight";
  if (!dict.has(norm_key) && !dict.has(down_key) && !dict.has(up_key) &&
      !dict.has(inject_key)) {
    return;
  }
  if (!weights_.contains(norm_key) || !weights_.contains(down_key) ||
      !weights_.contains(up_key) || !weights_.contains(inject_key)) {
    return;
  }
  const auto& down = weights_.at(down_key);
  const int32_t device_ordinal =
      down.device().is_privateuseone() ? down.get_device() : -1;
  if (!kernel::mlu::bangc::supports_qwen4_hc_bw(args_.hc_mult(),
                                                args_.hidden_size(),
                                                down.size(0),
                                                args_.rms_norm_eps(),
                                                down.scalar_type(),
                                                device_ordinal)) {
    return;
  }
  packed = kernel::mlu::bangc::pack_qwen4_hc_bw_weights(weights_.at(norm_key),
                                                        down,
                                                        weights_.at(up_key),
                                                        weights_.at(inject_key),
                                                        /*is_final=*/false);
  if (kernel::mlu::bangc::is_valid(packed)) {
    weights_.erase(norm_key);
    weights_.erase(down_key);
    weights_.erase(up_key);
    weights_.erase(inject_key);
    norms_.erase(norm_key);
  }
}

void Qwen4ExpDecoderLayerImpl::prepare_down_inject(const StateDict& dict,
                                                   const std::string& prefix,
                                                   torch::Tensor& packed) {
  if (args_.hc_mult() != 4 || args_.hidden_size() != 2560) {
    return;
  }
  const std::string down_key = prefix + "input_mix_weight_down.weight";
  const std::string inject_key = prefix + "block_inject_weight.weight";
  if ((!dict.has(down_key) && !dict.has(inject_key)) ||
      !weights_.contains(down_key) || !weights_.contains(inject_key)) {
    return;
  }
  auto& down = weights_.at(down_key);
  auto& inject = weights_.at(inject_key);
  packed = kernel::mlu::bangc::pack_gr_down_inject(down, inject);
  if (packed.defined()) {
    // Keep the individual row views without duplicating the stored weights.
    down = packed.narrow(0, 0, down.size(0));
    inject = packed.narrow(0, down.size(0), inject.size(0));
  }
}
void Qwen4ExpDecoderLayerImpl::verify_loaded_weights(
    const std::string& prefix) const {
  moe_->verify_loaded_weights();
  for (const std::string& name : {"experts.gate_up_proj",
                                  "experts.down_proj",
                                  "gate.weight",
                                  "shared_expert.gate_proj.weight",
                                  "shared_expert.up_proj.weight",
                                  "shared_expert.down_proj.weight",
                                  "shared_expert_gate.weight"}) {
    CHECK(loaded_weights_.contains("mlp." + name)) << prefix << "mlp." << name;
  }
  for (const auto& [hc, packed] :
       {std::pair{"attn_hyper_connection.", &attn_hc_bw_},
        std::pair{"mlp_hyper_connection.", &mlp_hc_bw_}}) {
    if (kernel::mlu::bangc::is_valid(*packed)) {
      continue;
    }
    for (const std::string& name : {"hc_norm.weight",
                                    "input_mix_weight_down.weight",
                                    "input_mix_weight_up.weight",
                                    "block_inject_weight.weight"}) {
      CHECK(weights_.contains(std::string(hc) + name)) << prefix << hc << name;
    }
  }
  if (gdn_) {
    gdn_->verify_loaded_weights(prefix + "linear_attn.");
  } else {
    qsa_->verify_loaded_weights(prefix + "self_attn.");
  }

  if (ple_) {
    ple_->verify_loaded_weights(prefix + "ple.");
  }
}
std::tuple<torch::Tensor, torch::Tensor> Qwen4ExpDecoderLayerImpl::read(
    const torch::Tensor& x,
    const std::string& prefix,
    const torch::Tensor& packed) const {
  return qwen4_exp::read_residual(
      x,
      norms_.at(prefix + "hc_norm.weight"),
      weights_.at(prefix + "input_mix_weight_down.weight"),
      weights_.at(prefix + "input_mix_weight_up.weight"),
      weights_.at(prefix + "block_inject_weight.weight"),
      args_.hc_mult(),
      packed);
}
torch::Tensor Qwen4ExpDecoderLayerImpl::forward(
    torch::Tensor x,
    const torch::Tensor& tokens,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    const AttentionMetadata& metadata,
    KVCache& cache,
    const ModelInputParams& params,
    Qwen4ExpPLEImpl::DecodeState* ple_state,
    const prefill_cp::Context* cp,
    qwen4_exp::QsaM34StepState* qsa_m34_state,
    kernel::mlu::bangc::GdnDecodePlan* gdn_plan) {
  // Idle DP shards must join MoE collectives without reading or writing
  // request caches. Their dummy rows are discarded by the worker.
  if (params.meta.num_sequences > 0) {
    if (ple_) {
      x = cp != nullptr ? x + ple_->forward_pcp(x, tokens, params, *cp)
                        : ple_->forward_with_residual(
                              x, tokens, cache, params, ple_state);
    }
    auto [attn_input, attn_inject] =
        kernel::mlu::bangc::is_valid(attn_hc_bw_)
            ? kernel::mlu::bangc::qwen4_hc_bw_ready(x, attn_hc_bw_)
            : read(x, "attn_hyper_connection.", attn_down_inject_);
    auto attended =
        gdn_
            ? (cp != nullptr
                   ? gdn_->forward_pcp(attn_input, metadata, cache, params, *cp)
                   : gdn_->forward(
                         attn_input, metadata, cache, params, gdn_plan))
            : qsa_->forward(
                  attn_input, cos, sin, cache, params, cp, qsa_m34_state);
    x = qwen4_exp::write_residual(x, attended, attn_inject, args_.hc_mult());
  }
  auto [input, inject] =
      kernel::mlu::bangc::is_valid(mlp_hc_bw_)
          ? kernel::mlu::bangc::qwen4_hc_bw_ready(x, mlp_hc_bw_)
          : read(x, "mlp_hyper_connection.", mlp_down_inject_);
  const bool gather_dp =
      need_dp_moe_gather(parallel_args_, /*enable_moe_all2all=*/false);
  if (gather_dp) {
    if (params.meta.num_sequences == 0) {
      const int64_t rows = params.parallel.dp_global_token_nums.at(
          parallel_args_.dp_local_process_group_->rank());
      input = input.narrow(0, 0, rows);
    }
    input = gather_dp_tokens(input, params, parallel_args_);
  }
  auto transformed = cp != nullptr
                         ? moe_->forward_pcp(input, *cp)
                         : moe_->forward_experts(
                               input, /*enable_all2all_communication=*/false);
  if (params.meta.num_sequences == 0) {
    return x;
  }
  if (gather_dp) {
    transformed = get_dp_local_slice(transformed, params, parallel_args_);
  }
  return qwen4_exp::write_residual(x, transformed, inject, args_.hc_mult());
}

Qwen4ExpDecoderLayerImpl::HcDeferredOutput
Qwen4ExpDecoderLayerImpl::forward_hc_bw(
    torch::Tensor x,
    torch::Tensor precomputed_attn_input,
    torch::Tensor precomputed_attn_inject,
    const torch::Tensor& tokens,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    const AttentionMetadata& metadata,
    KVCache& cache,
    const ModelInputParams& params,
    Qwen4ExpPLEImpl::DecodeState* ple_state,
    qwen4_exp::QsaM34StepState* qsa_m34_state,
    kernel::mlu::bangc::GdnDecodePlan* gdn_plan) {
  CHECK_GT(params.meta.num_sequences, 0);
  if (!precomputed_attn_input.defined()) {
    if (ple_) {
      x = ple_->forward_with_residual(x, tokens, cache, params, ple_state);
    }
    std::tie(precomputed_attn_input, precomputed_attn_inject) =
        kernel::mlu::bangc::qwen4_hc_bw_ready(x, attn_hc_bw_);
  }
  torch::Tensor attended =
      gdn_ ? gdn_->forward(
                 precomputed_attn_input, metadata, cache, params, gdn_plan)
           : qsa_->forward(precomputed_attn_input,
                           cos,
                           sin,
                           cache,
                           params,
                           /*cp=*/nullptr,
                           qsa_m34_state);
  auto [x_mid, input, inject] = kernel::mlu::bangc::qwen4_hc_bw_regular(
      x, attended, precomputed_attn_inject, mlp_hc_bw_);
  const bool gather_dp =
      need_dp_moe_gather(parallel_args_, /*enable_moe_all2all=*/false);
  if (gather_dp) {
    input = gather_dp_tokens(input, params, parallel_args_);
  }
  torch::Tensor transformed =
      moe_->forward_experts(input, /*enable_all2all_communication=*/false);
  if (gather_dp) {
    transformed = get_dp_local_slice(transformed, params, parallel_args_);
  }
  return {std::move(x_mid), std::move(transformed), std::move(inject)};
}

std::shared_ptr<Qwen4ExpPLEImpl::DecodeState>
Qwen4ExpDecoderLayerImpl::create_ple_decode_state(
    const ModelInputParams& params,
    int64_t num_tokens) {
  return ple_ ? ple_->create_ple_decode_state(params, num_tokens) : nullptr;
}
void Qwen4ExpDecoderLayerImpl::prepare_ple_decode(
    Qwen4ExpPLEImpl::DecodeState& state,
    const ModelInputParams& params) {
  ple_->prepare_ple_decode(state, params);
}
void Qwen4ExpDecoderLayerImpl::prefetch_ple_decode(
    Qwen4ExpPLEImpl::DecodeState& state,
    const torch::Tensor& tokens) {
  ple_->prefetch_ple_decode(state, tokens);
}

void Qwen4ExpDecoderLayerImpl::finish_ple_decode(
    Qwen4ExpPLEImpl::DecodeState& state) {
  ple_->finish_ple_decode(state);
}
}  // namespace xllm::layer
