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

#include "layers/musa/qwen4_gated_residual.h"

#include <glog/logging.h>

namespace xllm {
namespace layer {
namespace {

torch::Tensor grouped_gemma_rms_norm(const torch::Tensor& streams,
                                     const torch::Tensor& weight,
                                     double eps,
                                     int64_t hc_count) {
  const auto dtype = streams.scalar_type();
  auto flat = streams.reshape({-1, streams.size(-1)});
  const int64_t rows = flat.size(0);
  const int64_t hidden = flat.size(-1) / hc_count;
  auto values = flat.to(torch::kFloat32).view({rows, hc_count, hidden});
  auto variance = values.pow(2).mean(/*dim=*/-1, /*keepdim=*/true);
  auto normed = values * torch::rsqrt(variance + eps);
  auto scale = weight.to(torch::kFloat32).view({hc_count, hidden});
  auto y = normed * (1.0 + scale);
  return y.view({rows, hc_count * hidden}).to(dtype);
}

torch::Tensor hc_silu(const torch::Tensor& hidden, int64_t hc_count) {
  auto values = hidden.to(torch::kFloat32) / static_cast<double>(hc_count);
  return (values * torch::sigmoid(values)).to(hidden.scalar_type());
}

torch::Tensor hc_gate_mix(const torch::Tensor& streams,
                          const torch::Tensor& gate,
                          int64_t hc_count) {
  const auto dtype = streams.scalar_type();
  auto flat = streams.reshape({-1, streams.size(-1)});
  const int64_t rows = flat.size(0);
  const int64_t hidden = flat.size(-1) / hc_count;
  auto values = flat.to(torch::kFloat32).view({rows, hc_count, hidden});
  auto weights =
      torch::sigmoid(gate.reshape({rows, hc_count, hidden}).to(torch::kFloat32));
  return (values * weights).mean(/*dim=*/1).to(dtype);
}

torch::Tensor apply_weight(const torch::Tensor& input,
                            const torch::Tensor& weight) {
  return torch::nn::functional::linear(input, weight);
}

}  // namespace

Qwen4GatedResidualImpl::Qwen4GatedResidualImpl(
    int64_t hc_count,
    int64_t hidden_size,
    int64_t hc_lowrank,
    double eps,
    bool use_combine,
    const torch::TensorOptions& options)
    : hc_count_(hc_count),
      hidden_size_(hidden_size),
      lowrank_(hc_lowrank),
      eps_(eps),
      use_combine_(use_combine) {
  CHECK_GT(hc_count_, 0);
  CHECK_GT(hidden_size_, 0);
  CHECK_GT(lowrank_, 0);
  const int64_t hyper = hc_count_ * hidden_size_;
  norm_weight_ = register_parameter(
      "hc_norm.weight", torch::empty({hyper}, options), false);
  down_weight_ = register_parameter(
      "input_mix_weight_down.weight",
      torch::empty({lowrank_, hyper}, options),
      false);
  up_weight_ = register_parameter(
      "input_mix_weight_up.weight",
      torch::empty({hyper, lowrank_}, options),
      false);
  if (use_combine_) {
    inject_weight_ = register_parameter(
        "block_inject_weight.weight",
        torch::empty({hc_count_, hyper}, options),
        false);
  }
}

torch::Tensor Qwen4GatedResidualImpl::normalize(
    const torch::Tensor& streams) const {
  return grouped_gemma_rms_norm(streams, norm_weight_, eps_, hc_count_);
}

Qwen4GatedResidualOut Qwen4GatedResidualImpl::mix(
    const torch::Tensor& streams) const {
  auto normed = normalize(streams);
  auto lowrank = hc_silu(apply_weight(normed, down_weight_), hc_count_);
  auto gate = apply_weight(lowrank, up_weight_);
  Qwen4GatedResidualOut out;
  out.streams = streams;
  out.block_input = hc_gate_mix(normed, gate, hc_count_);
  if (use_combine_) {
    out.injection = apply_weight(normed, inject_weight_);
  }
  return out;
}

torch::Tensor Qwen4GatedResidualImpl::combine(
    const torch::Tensor& streams,
    const torch::Tensor& block_output,
    const torch::Tensor& injection) const {
  const auto dtype = streams.scalar_type();
  auto residual =
      streams.reshape({-1, hc_count_, hidden_size_}).to(torch::kFloat32);
  auto block = block_output.reshape({-1, hidden_size_}).to(torch::kFloat32);
  torch::Tensor weight;
  if (injection.defined()) {
    weight = (2.0 * torch::sigmoid(injection.reshape({-1, hc_count_}).to(
                                     torch::kFloat32) /
                                 static_cast<double>(hc_count_)))
                 .unsqueeze(-1);
  } else {
    weight = torch::ones({residual.size(0), hc_count_, 1},
                         residual.options());
  }
  auto mixed = residual + block.unsqueeze(1) * weight;
  return mixed.to(dtype).reshape({-1, hc_count_ * hidden_size_});
}

Qwen4GatedResidualOut Qwen4GatedResidualImpl::combine_and_mix(
    const torch::Tensor& streams,
    const torch::Tensor& block_output,
    const torch::Tensor& injection) const {
  return mix(combine(streams, block_output, injection));
}

void Qwen4GatedResidualImpl::load_state_dict(const StateDict& state_dict) {
  auto load = [&](const std::string& name, torch::Tensor& weight, bool& loaded) {
    auto tensor = state_dict.get_tensor(name);
    if (!tensor.defined()) {
      return;
    }
    CHECK(!loaded) << "Qwen4 gated residual weight already loaded: "
                   << state_dict.prefix() << name;
    CHECK_EQ(weight.sizes(), tensor.sizes())
        << "Qwen4 gated residual shape mismatch for " << state_dict.prefix()
        << name;
    weight.copy_(tensor.to(weight.options()));
    loaded = true;
  };
  load("hc_norm.weight", norm_weight_, norm_loaded_);
  load("input_mix_weight_down.weight", down_weight_, down_loaded_);
  load("input_mix_weight_up.weight", up_weight_, up_loaded_);
  if (use_combine_) {
    load("block_inject_weight.weight", inject_weight_, inject_loaded_);
  }

  // vLLM merges the down and inject projections into one GEMM. Split that
  // packed row layout when the checkpoint was saved that way.
  if (!down_loaded_ || (use_combine_ && !inject_loaded_)) {
    auto fused = state_dict.get_tensor(
        "input_mix_weight_down_block_inject.weight");
    if (fused.defined()) {
      const int64_t pad =
          (16 - ((lowrank_ + hc_count_) % 16)) % 16;
      CHECK_EQ(fused.size(0), lowrank_ + hc_count_ + pad);
      CHECK_EQ(fused.size(1), hc_count_ * hidden_size_);
      if (!down_loaded_) {
        down_weight_.copy_(
            fused.slice(0, 0, lowrank_).to(down_weight_.options()));
        down_loaded_ = true;
      }
      if (use_combine_ && !inject_loaded_) {
        inject_weight_.copy_(fused.slice(0, lowrank_, lowrank_ + hc_count_)
                                 .to(inject_weight_.options()));
        inject_loaded_ = true;
      }
    }
  }
}

void Qwen4GatedResidualImpl::verify_loaded_weights(
    const std::string& prefix) const {
  CHECK(norm_loaded_) << "Missing " << prefix << "hc_norm.weight";
  CHECK(down_loaded_) << "Missing " << prefix << "input_mix_weight_down.weight";
  CHECK(up_loaded_) << "Missing " << prefix << "input_mix_weight_up.weight";
  if (use_combine_) {
    CHECK(inject_loaded_) << "Missing " << prefix << "block_inject_weight.weight";
  }
}

}  // namespace layer
}  // namespace xllm
