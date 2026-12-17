/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <tuple>

namespace xllm::kernel::musa {

// Returns true when XLLM_DSV41_MEGAMHC_SO points to a valid libmegamhc.so.
bool deepseek_v41_megamhc_enabled();

// SGLang v0.5.22 MegaMHC fused post-combine + next-sublayer HC metadata +
// RMSNorm (native DeepSeek-V4.1 shifted-carry mHC, HC=4, H=5120, Sinkhorn 20
// iters eps=1e-6). Uses megamhc_prepare_weights + megamhc_forward_prepacked
// (3 steady-state kernels for M > 32; 4-kernel FP32 GEMV for 1 <= M <= 32, or
// 1-kernel megamhc_forward_decode when XLLM_DSV41_MEGAMHC_DECODE=1).
// Returns {new_residual [M,4,5120], y [M,5120], new_pre [M,4], new_post [M,4],
//          new_comb [M,4,4]}.
std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
deepseek_v41_megamhc_forward(const torch::Tensor& value,
                             const torch::Tensor& residual,
                             const torch::Tensor& attn_post,
                             const torch::Tensor& attn_comb,
                             const torch::Tensor& attn_pre,
                             const torch::Tensor& norm_weight,
                             double rms_norm_eps,
                             const torch::Tensor& next_fn_fp32,
                             const torch::Tensor& next_scale,
                             const torch::Tensor& next_base,
                             double hc_norm_eps,
                             int64_t sinkhorn_iters,
                             double sinkhorn_eps);

}  // namespace xllm::kernel::musa

