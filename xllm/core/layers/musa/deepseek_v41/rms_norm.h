/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <glog/logging.h>
#include <torch/torch.h>
#include <torch/utils.h>

#include <cmath>
#include <optional>
#include <utility>

#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::layer {

// Reuse xLLM's existing native MUSA weighted RMSNorm. Accumulation and weight
// multiplication remain FP32, with one final BF16 round. This is the ordinary
// norm, not Gemma's (weight+1) norm or a shifted mHC collapse.
inline torch::Tensor deepseek_v41_rms_norm(const torch::Tensor& input,
                                           const torch::Tensor& weight,
                                           double epsilon) {
  CHECK(input.defined() && weight.defined());
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK_EQ(input.device(), weight.device());
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK_EQ(weight.scalar_type(), torch::kBFloat16);
  CHECK_GE(input.dim(), 2);
  CHECK_EQ(weight.dim(), 1);
  CHECK_EQ(input.size(-1), weight.numel());
  CHECK(input.is_contiguous() && weight.is_contiguous());
  CHECK(std::isfinite(epsilon) && epsilon > 0.0);
  torch::DeviceGuard guard(input.device());
  const torch::Tensor flat = input.reshape({-1, input.size(-1)});
  torch::Tensor output = torch::empty_like(flat);
  if (flat.size(0) == 0) {
    return output.reshape(input.sizes());
  }
  kernel::musa::rms_norm(output, flat, weight, epsilon);
  return output.reshape(input.sizes());
}

// Round 31 (port of sglang #45632/#46163 producer fusion): the
// partitioned-prefill MoE input norm emits the FP8 EP all-gather payload
// from the same kernel pass, replacing the standalone pack kernel (which
// re-reads the full BF16 normed rows). The BF16 half is bit-identical to
// deepseek_v41_rms_norm(); the FP8 half equals
// kernel::musa::deepseek_v41_pack_gather_fp8() applied to those rows. The
// FP8 half is undefined when the fused kernel does not cover this shape -
// the caller then falls back to the standalone pack.
inline std::pair<torch::Tensor, std::optional<torch::Tensor>>
deepseek_v41_rms_norm_fp8_static(const torch::Tensor& input,
                                 const torch::Tensor& weight,
                                 double epsilon,
                                 double fp8_scale) {
  CHECK(input.defined() && weight.defined());
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK_EQ(input.device(), weight.device());
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK_EQ(weight.scalar_type(), torch::kBFloat16);
  CHECK_GE(input.dim(), 2);
  CHECK_EQ(weight.dim(), 1);
  CHECK_EQ(input.size(-1), weight.numel());
  CHECK(input.is_contiguous() && weight.is_contiguous());
  CHECK(std::isfinite(epsilon) && epsilon > 0.0);
  CHECK(fp8_scale > 0.0 && std::isfinite(fp8_scale));
  torch::DeviceGuard guard(input.device());
  const torch::Tensor flat = input.reshape({-1, input.size(-1)});
  torch::Tensor output = torch::empty_like(flat);
  if (flat.size(0) == 0) {
    return {output.reshape(input.sizes()), std::nullopt};
  }
  const int64_t hidden = flat.size(1);
  const bool fused = flat.dim() == 2 && flat.size(0) > 0 && (hidden % 8) == 0 &&
                     hidden <= 32768 &&
                     !(flat.size(0) <= 16 &&
                       (hidden == 1024 || hidden == 2048));
  if (!fused) {
    kernel::musa::rms_norm(output, flat, weight, epsilon);
    return {output.reshape(input.sizes()), std::nullopt};
  }
  torch::Tensor fp8 =
      torch::empty(flat.sizes(), flat.options().dtype(torch::kUInt8));
  kernel::musa::rms_norm_quant_fp8_static(
      output, fp8, flat, weight, epsilon, fp8_scale);
  return {output.reshape(input.sizes()), fp8};
}

}  // namespace xllm::layer
