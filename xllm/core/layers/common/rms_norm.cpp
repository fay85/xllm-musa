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

#include "rms_norm.h"

#include <glog/logging.h>

#if defined(USE_MUSA)
#include "core/kernels/musa/dit_adaln_fused.h"
#endif
#include "kernels/ops_api.h"
#include "platform/device.h"
#include "platform/platform.h"

namespace xllm {
namespace layer {

namespace {
thread_local bool g_fp32_residual_active = false;
}  // namespace

ScopedFp32ResidualGuard::ScopedFp32ResidualGuard(bool enabled)
    : prev_(g_fp32_residual_active) {
  g_fp32_residual_active = enabled;
}

ScopedFp32ResidualGuard::~ScopedFp32ResidualGuard() {
  g_fp32_residual_active = prev_;
}

bool ScopedFp32ResidualGuard::active() { return g_fp32_residual_active; }

const static std::string kLayerNormMode = "layernorm";
const static std::string kRmsNormMode = "rmsnorm";

RMSNormImpl::RMSNormImpl(int64_t dim,
                         double eps,
                         const torch::TensorOptions& options)
    : norm_dim_(dim), eps_(eps), mode_(kRmsNormMode) {
  weight_ = register_parameter("weight",
                               torch::empty({dim}, options),
                               /*requires_grad=*/false);
}

RMSNormImpl::RMSNormImpl(const ModelContext& context)
    : RMSNormImpl(context.get_model_args().hidden_size(),
                  context.get_model_args().rms_norm_eps(),
                  context.get_tensor_options()) {}

std::tuple<torch::Tensor, std::optional<torch::Tensor>>
RMSNormImpl::forward_fp32_init(torch::Tensor& input) {
  auto org_shape = input.sizes().vec();
  auto inp_2d = input.reshape({-1, norm_dim_});
#if defined(USE_MUSA)
  if (mode_ == kRmsNormMode && !bias_.defined() &&
      inp_2d.device().type() == torch::kPrivateUse1 &&
      inp_2d.scalar_type() == torch::kBFloat16 &&
      weight_.scalar_type() == torch::kBFloat16 && (norm_dim_ % 8) == 0) {
    auto [out, res_f32] = xllm::kernel::musa::dit_rms_norm_fp32_residual_bf16(
        inp_2d.contiguous(), std::nullopt, weight_, static_cast<float>(eps_));
    return std::make_tuple(out.view(org_shape),
                           std::optional<torch::Tensor>(res_f32.view(org_shape)));
  }
#endif
  auto res_f32 = inp_2d.to(torch::kFloat32);
  auto inv_rms = torch::rsqrt(res_f32.pow(2).mean(-1, /*keepdim=*/true) + eps_);
  auto out = (res_f32 * inv_rms * weight_.to(torch::kFloat32)).to(input.scalar_type());
  return std::make_tuple(out.view(org_shape),
                         std::optional<torch::Tensor>(res_f32.view(org_shape)));
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>> RMSNormImpl::forward(
    torch::Tensor& input,
    std::optional<torch::Tensor> residual,
    std::optional<torch::Tensor> inplace_output) {
  auto org_shape = input.sizes().vec();

  // FP32 residual stream fast-path: triggered strictly when caller passes an
  // FP32 residual tensor alongside BF16 input (never touches QK RMSNorm or
  // standard BF16 LLM serving paths).
  if (residual.has_value() &&
      residual->scalar_type() == torch::kFloat32 &&
      input.scalar_type() == torch::kBFloat16 &&
      mode_ == kRmsNormMode && !bias_.defined() && !inplace_output.has_value()) {
    auto inp_2d = input.reshape({-1, norm_dim_});
    auto res_2d = residual->reshape({-1, norm_dim_});
#if defined(USE_MUSA)
    if (inp_2d.device().type() == torch::kPrivateUse1 &&
        weight_.scalar_type() == torch::kBFloat16 && (norm_dim_ % 8) == 0) {
      auto [out, res_f32] = xllm::kernel::musa::dit_rms_norm_fp32_residual_bf16(
          inp_2d.contiguous(),
          res_2d.contiguous(),
          weight_,
          static_cast<float>(eps_));
      return std::make_tuple(
          out.view(org_shape),
          std::optional<torch::Tensor>(res_f32.view(org_shape)));
    }
#endif
    res_2d.add_(inp_2d.to(torch::kFloat32));
    auto inv_rms =
        torch::rsqrt(res_2d.pow(2).mean(-1, /*keepdim=*/true) + eps_);
    auto out = (res_2d * inv_rms * weight_.to(torch::kFloat32))
                   .to(input.scalar_type());
    return std::make_tuple(
        out.view(org_shape),
        std::optional<torch::Tensor>(res_2d.view(org_shape)));
  }

  // Full-FP32 RMSNorm fast-path (e.g., XLLM_DIT_TE_FP32=1 Qwen3-VL Text
  // Encoder): exact FP32 residual accumulation + RMSNorm without relying on
  // BF16/FP16-only fused MUSA kernels.
  if (input.scalar_type() == torch::kFloat32 &&
      weight_.scalar_type() == torch::kFloat32 && mode_ == kRmsNormMode &&
      !bias_.defined() && !inplace_output.has_value()) {
    auto inp_2d = input.reshape({-1, norm_dim_});
    if (residual.has_value()) {
      auto updated_res =
          residual->reshape({-1, norm_dim_}).to(torch::kFloat32) + inp_2d;
      auto inv_rms =
          torch::rsqrt(updated_res.pow(2).mean(-1, /*keepdim=*/true) + eps_);
      auto out = (updated_res * inv_rms) * weight_;
      return std::make_tuple(
          out.view(org_shape),
          std::optional<torch::Tensor>(updated_res.view(org_shape)));
    }
    auto inv_rms =
        torch::rsqrt(inp_2d.pow(2).mean(-1, /*keepdim=*/true) + eps_);
    auto out = (inp_2d * inv_rms) * weight_;
    return std::make_tuple(out.view(org_shape), std::nullopt);
  }

  input = input.reshape({-1, norm_dim_});

  torch::Tensor output;
  if (!Platform::is_npu()) {
    if (inplace_output.has_value()) {
      output = inplace_output.value();
      output = output.reshape({-1, norm_dim_});
    } else {
      output = torch::empty_like(input);
    }
  }

  std::optional<torch::Tensor> residual_out;
  if (residual.has_value()) {
    residual.value() = residual.value().reshape({-1, norm_dim_});
    if (Platform::is_mlu() || Platform::is_ilu()) {
      residual_out = residual.value();
    }
  }

  xllm::kernel::FusedLayerNormParams fused_layernorm_params;
  fused_layernorm_params.input = input;
  fused_layernorm_params.residual = residual;
  fused_layernorm_params.output = output;
  fused_layernorm_params.residual_out = residual_out;
  fused_layernorm_params.weight = weight_;
  fused_layernorm_params.eps = eps_;
  fused_layernorm_params.mode = mode_;
  fused_layernorm_params.store_output_before_norm = residual_out.has_value();
  if (bias_.defined()) {
    fused_layernorm_params.beta = bias_;
  }

  xllm::kernel::fused_layernorm(fused_layernorm_params);

  output = fused_layernorm_params.output;
  residual_out = fused_layernorm_params.residual_out;

  output = output.view(org_shape);
  if (residual_out.has_value()) {
    residual_out.value() = residual_out.value().view(org_shape);
  }
  return std::make_tuple(output, residual_out);
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>>
RMSNormImpl::forward_fp8(torch::Tensor& input,
                         const torch::Tensor& fp8_scale,
                         std::optional<torch::Tensor> residual) {
  // Only supported on CUDA for now
  CHECK(Platform::is_cuda()) << "forward_fp8 is only supported on CUDA";
  CHECK(mode_ == kRmsNormMode)
      << "forward_fp8 only supports RMSNorm mode, not LayerNorm";

  if (residual.has_value()) {
    // Fused Add + RMSNorm + FP8 Quantization
    xllm::kernel::FusedAddRmsNormStaticFp8QuantParams params;
    params.input = input;
    params.residual = residual.value();
    params.weight = weight_;
    params.scale = fp8_scale;
    params.epsilon = eps_;

    auto [output, updated_residual] =
        xllm::kernel::fused_add_rms_norm_static_fp8_quant(params);

    return std::make_tuple(output, updated_residual);
  } else {
    // RMSNorm + FP8 Quantization (no residual)
    xllm::kernel::RmsNormStaticFp8QuantParams params;
    params.input = input;
    params.weight = weight_;
    params.scale = fp8_scale;
    params.epsilon = eps_;

    auto output = xllm::kernel::rms_norm_static_fp8_quant(params);

    return std::make_tuple(output, std::nullopt);
  }
}

void RMSNormImpl::load_state_dict(const StateDict& state_dict) {
  LOAD_WEIGHT(weight);

#if defined(USE_NPU)
  // Bias loading policy for anti-outlier:
  // rmsnorm mode: bias is optional and only enabled when checkpoint
  //    contains "bias" (anti-outlier path).
  if (state_dict.has("bias")) {
    if (!bias_.defined()) {
      bias_ = register_parameter(
          "bias", torch::empty({norm_dim_}, weight_.options()), false);
    }
    LOAD_WEIGHT(bias);
  }
#else
  if (bias_.defined()) {
    LOAD_WEIGHT(bias);
  }
#endif
}

void RMSNormImpl::verify_loaded_weights(const std::string& prefix) const {
  CHECK(weight_is_loaded_) << "weight is not loaded for " << prefix + "weight";
  if (bias_.defined()) {
    CHECK(bias_is_loaded_) << "bias is not loaded for " << prefix + "bias";
  }
}

void RMSNormImpl::set_layernorm_mode() {
  mode_ = kLayerNormMode;
  bias_ = register_parameter(
      "bias", torch::empty({norm_dim_}, weight_.options()), false);
}

}  // namespace layer
}  // namespace xllm
