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

#include "kernels/musa/musa_ops_api.h"
#include "util/env_var.h"
namespace xllm::kernel::musa {
void trace_qwen4_stage(const void*, const torch::Tensor&, int);
}
namespace xllm {
namespace layer {
namespace {

bool can_use_fused_hc(const torch::Tensor& t, int64_t hidden_size) {
  return !t.is_cpu() && t.scalar_type() == torch::kBFloat16 &&
         (hidden_size % 8 == 0);
}

torch::Tensor grouped_gemma_rms_norm_ref(const torch::Tensor& streams,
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

torch::Tensor hc_silu_ref(const torch::Tensor& hidden, int64_t hc_count) {
  auto values = hidden.to(torch::kFloat32) / static_cast<double>(hc_count);
  return (values * torch::sigmoid(values)).to(hidden.scalar_type());
}

torch::Tensor hc_gate_mix_ref(const torch::Tensor& streams,
                              const torch::Tensor& gate,
                              int64_t hc_count) {
  const auto dtype = streams.scalar_type();
  auto flat = streams.reshape({-1, streams.size(-1)});
  auto gate_flat = gate.reshape({-1, gate.size(-1)});
  const int64_t rows = flat.size(0);
  const int64_t hidden = flat.size(-1) / hc_count;
  auto values = flat.to(torch::kFloat32).view({rows, hc_count, hidden});
  auto weights = torch::sigmoid(
      gate_flat.to(torch::kFloat32).view({rows, hc_count, hidden}));
  return (values * weights).mean(/*dim=*/1).to(dtype);
}

torch::Tensor apply_weight(const torch::Tensor& input,
                           const torch::Tensor& weight) {
  return xllm::kernel::musa::matmul(input, weight, std::nullopt);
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
      "hc_norm_weight", torch::empty({hyper}, options), false);
  down_weight_ = register_parameter(
      "input_mix_weight_down",
      torch::empty({lowrank_, hyper}, options),
      false);
  up_weight_ = register_parameter(
      "input_mix_weight_up",
      torch::empty({hyper, lowrank_}, options),
      false);
  if (use_combine_) {
    inject_weight_ = register_parameter(
        "block_inject_weight",
        torch::empty({hc_count_, hyper}, options),
        false);
  }
}

torch::Tensor Qwen4GatedResidualImpl::normalize(
    const torch::Tensor& streams) const {
  if (can_use_fused_hc(streams, hidden_size_)) {
    return xllm::kernel::musa::qwen4_hc_grouped_gemma_rms_norm(
        streams, norm_weight_, eps_, hc_count_);
  }
  return grouped_gemma_rms_norm_ref(streams, norm_weight_, eps_, hc_count_);
}

Qwen4GatedResidualOut Qwen4GatedResidualImpl::mix(
    const torch::Tensor& streams) const {
  torch::Tensor normed;
  if (prenormed_.defined()) {
    normed = std::move(prenormed_);
  } else {
    normed = normalize(streams);
  }
  const bool fused = can_use_fused_hc(normed, hidden_size_);
  static const bool diag = util::get_bool_env("XLLM_QWEN4_STAGE_DIAG", false);
  auto trace_hc = [&](const torch::Tensor& t, int stage) {
    if (diag && t.defined()) kernel::musa::trace_qwen4_stage(this, t, stage);
  };
  trace_hc(normed, 8);
  Qwen4GatedResidualOut out;
  out.streams = streams;
  torch::Tensor lowrank;
  const torch::Tensor inj_w = use_combine_ ? inject_weight_ : torch::Tensor();
  if (fused && xllm::kernel::musa::qwen4_hc_down_silu_inject_supported(
                   normed, down_weight_, inj_w)) {
    std::tie(lowrank, out.injection) =
        xllm::kernel::musa::qwen4_hc_down_silu_inject(
            normed, down_weight_, inj_w, hc_count_);
  } else if (use_combine_ && down_inject_weight_.defined()) {
    auto di = apply_weight(normed, down_inject_weight_);
    if (fused && (lowrank_ % 8 == 0) && (di.size(-1) % 8 == 0)) {
      std::tie(lowrank, out.injection) =
          xllm::kernel::musa::qwen4_hc_split_silu_scale(
              di, lowrank_, hc_count_);
    } else {
      auto down = di.narrow(-1, 0, lowrank_).contiguous();
      lowrank = (fused && (down.numel() % 8 == 0))
                    ? xllm::kernel::musa::qwen4_hc_silu_scale(down, hc_count_)
                    : hc_silu_ref(down, hc_count_);
      out.injection = di.narrow(-1, lowrank_, hc_count_).contiguous();
    }
  } else {
    auto down = apply_weight(normed, down_weight_);
    lowrank = (fused && (down.numel() % 8 == 0))
                  ? xllm::kernel::musa::qwen4_hc_silu_scale(down, hc_count_)
                  : hc_silu_ref(down, hc_count_);
    if (use_combine_) {
      out.injection = apply_weight(normed, inject_weight_);
    }
  }
  trace_hc(lowrank, 9);
  trace_hc(out.injection, 10);
  if (fused && xllm::kernel::musa::qwen4_hc_up_gate_mix_supported(
                   lowrank, up_weight_, normed, hc_count_)) {
    out.block_input = xllm::kernel::musa::qwen4_hc_up_gate_mix(
        lowrank, up_weight_, normed, hc_count_);
  } else {
    auto gate = apply_weight(lowrank, up_weight_);
    trace_hc(gate, 12);
    out.block_input = fused ? xllm::kernel::musa::qwen4_hc_gate_mix(
                                  normed, gate, hc_count_)
                            : hc_gate_mix_ref(normed, gate, hc_count_);
  }
  trace_hc(normed, 11);
  return out;
}

torch::Tensor Qwen4GatedResidualImpl::combine(
    const torch::Tensor& streams,
    const torch::Tensor& block_output,
    const torch::Tensor& injection) const {
  if (can_use_fused_hc(streams, hidden_size_) &&
      block_output.scalar_type() == torch::kBFloat16 &&
      (!injection.defined() || injection.scalar_type() == torch::kBFloat16)) {
    return xllm::kernel::musa::qwen4_hc_combine(
        streams, block_output, injection, hc_count_);
  }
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

torch::Tensor Qwen4GatedResidualImpl::combine_and_prenorm_next(
    const torch::Tensor& streams,
    const torch::Tensor& block_output,
    const torch::Tensor& injection,
    Qwen4GatedResidualImpl* next_hc) const {
  if (next_hc != nullptr && can_use_fused_hc(streams, hidden_size_) &&
      block_output.scalar_type() == torch::kBFloat16 &&
      (!injection.defined() || injection.scalar_type() == torch::kBFloat16)) {
    auto [mixed, normed] = xllm::kernel::musa::qwen4_hc_combine_and_norm(
        streams,
        block_output,
        injection,
        next_hc->norm_weight(),
        next_hc->eps(),
        hc_count_);
    next_hc->set_prenormed(std::move(normed));
    return mixed;
  }
  return combine(streams, block_output, injection);
}

Qwen4GatedResidualOut Qwen4GatedResidualImpl::combine_and_mix(
    const torch::Tensor& streams,
    const torch::Tensor& block_output,
    const torch::Tensor& injection) const {
  if (can_use_fused_hc(streams, hidden_size_) &&
      block_output.scalar_type() == torch::kBFloat16 &&
      (!injection.defined() || injection.scalar_type() == torch::kBFloat16)) {
    auto [mixed, normed] = xllm::kernel::musa::qwen4_hc_combine_and_norm(
        streams, block_output, injection, norm_weight_, eps_, hc_count_);
    Qwen4GatedResidualOut out;
    out.streams = mixed;
    torch::Tensor lowrank;
    const torch::Tensor inj_w = use_combine_ ? inject_weight_ : torch::Tensor();
    if (xllm::kernel::musa::qwen4_hc_down_silu_inject_supported(
            normed, down_weight_, inj_w)) {
      std::tie(lowrank, out.injection) =
          xllm::kernel::musa::qwen4_hc_down_silu_inject(
              normed, down_weight_, inj_w, hc_count_);
    } else if (use_combine_ && down_inject_weight_.defined()) {
      auto di = apply_weight(normed, down_inject_weight_);
      if ((lowrank_ % 8 == 0) && (di.size(-1) % 8 == 0)) {
        std::tie(lowrank, out.injection) =
            xllm::kernel::musa::qwen4_hc_split_silu_scale(
                di, lowrank_, hc_count_);
      } else {
        auto down = di.narrow(-1, 0, lowrank_).contiguous();
        lowrank = (down.numel() % 8 == 0)
                      ? xllm::kernel::musa::qwen4_hc_silu_scale(down, hc_count_)
                      : hc_silu_ref(down, hc_count_);
        out.injection = di.narrow(-1, lowrank_, hc_count_).contiguous();
      }
    } else {
      auto down = apply_weight(normed, down_weight_);
      lowrank = (down.numel() % 8 == 0)
                    ? xllm::kernel::musa::qwen4_hc_silu_scale(down, hc_count_)
                    : hc_silu_ref(down, hc_count_);
      if (use_combine_) {
        out.injection = apply_weight(normed, inject_weight_);
      }
    }
    if (xllm::kernel::musa::qwen4_hc_up_gate_mix_supported(
            lowrank, up_weight_, normed, hc_count_)) {
      out.block_input = xllm::kernel::musa::qwen4_hc_up_gate_mix(
          lowrank, up_weight_, normed, hc_count_);
    } else {
      auto gate = apply_weight(lowrank, up_weight_);
      out.block_input =
          xllm::kernel::musa::qwen4_hc_gate_mix(normed, gate, hc_count_);
    }
    return out;
  }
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
  if (use_combine_ && down_loaded_ && inject_loaded_) {
    const int64_t pad = (16 - ((lowrank_ + hc_count_) % 16)) % 16;
    if (pad > 0) {
      auto z = torch::zeros({pad, down_weight_.size(1)}, down_weight_.options());
      down_inject_weight_ =
          torch::cat({down_weight_, inject_weight_, z}, /*dim=*/0).contiguous();
    } else {
      down_inject_weight_ =
          torch::cat({down_weight_, inject_weight_}, /*dim=*/0).contiguous();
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
