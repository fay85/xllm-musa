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
#pragma once

#include <torch/torch.h>

#include <utility>

namespace xllm::kernel::musa {

torch::Tensor dit_adaln_bf16(const torch::Tensor& hidden,
                             const torch::Tensor& scale,
                             float eps);

std::pair<torch::Tensor, torch::Tensor> dit_adaln_fp8(
    const torch::Tensor& hidden,
    const torch::Tensor& scale,
    float eps);

torch::Tensor dit_gated_add_adaln_bf16(torch::Tensor& hidden_inout,
                                       const torch::Tensor& proj,
                                       const torch::Tensor& gate,
                                       const torch::Tensor& scale,
                                       float eps);

std::pair<torch::Tensor, torch::Tensor> dit_gated_add_adaln_fp8(
    torch::Tensor& hidden_inout,
    const torch::Tensor& proj,
    const torch::Tensor& gate,
    const torch::Tensor& scale,
    float eps);

std::pair<torch::Tensor, torch::Tensor> dit_bhsd_to_fp8_per_row(
    const torch::Tensor& input);

torch::Tensor dit_bhsd_to_bshd_bf16(const torch::Tensor& input);

// Wave 2: paired BHSD->FP8/BSHD for B=2 Batch-CFG without torch::cat.
std::pair<torch::Tensor, torch::Tensor> dit_bhsd_pair_to_fp8_per_row(
    const torch::Tensor& a0,
    const torch::Tensor& a1);

torch::Tensor dit_bhsd_pair_to_bshd_bf16(const torch::Tensor& a0,
                                        const torch::Tensor& a1);

// Wave 2: MP31 vectorized BF16 SwiGLU (silu(gate) * up) replacing at::swish_glu.
torch::Tensor dit_swiglu_bf16(const torch::Tensor& input);

// Wave 2: Fused CFG combine (neg + cfg_scale * (pos - neg)) + Euler update.
torch::Tensor dit_cfg_euler_update_bf16(const torch::Tensor& sample,
                                        const torch::Tensor& noise_pair,
                                        const torch::Tensor& delta_sigma,
                                        float cfg_scale);

// Wave 3A: Fused single-branch Euler update: sample + delta_sigma * noise (BF16).
torch::Tensor dit_euler_update_bf16(const torch::Tensor& sample,
                                    const torch::Tensor& noise,
                                    const torch::Tensor& delta_sigma);


// Wave 3B: In-place FP32 Newton divided-difference TaylorSeer state update
// (keeps fixed GPU addresses d0/d1/d2 for HitGraph capture, 0 allocations).
void dit_taylor_record_update_f32(const torch::Tensor& joint_bf16,
                                  torch::Tensor& d0,
                                  torch::Tensor& d1,
                                  torch::Tensor& d2,
                                  bool has_d0,
                                  bool has_d1,
                                  float inv_du1,
                                  float inv_du2);

// Wave 3B: Fused FP32 Taylor polynomial evaluation (d0 + c1*d1 + c2*d2) +
// adaptive LayerNorm + (1 + scale) -> BF16 [B, S, 4096] in a single kernel.
torch::Tensor dit_taylor_predict_adaln_bf16(const torch::Tensor& d0,
                                            const torch::Tensor& d1,
                                            const torch::Tensor& d2,
                                            const torch::Tensor& coeffs_f32,
                                            const torch::Tensor& scale,
                                            float eps);


// Wave 4B Track C1: In-place FP32 Newton update from BF16 residual difference (hi - lo).
void dit_taylor_record_diff_update_f32(const torch::Tensor& hi_bf16,
                                       const torch::Tensor& lo_bf16,
                                       torch::Tensor& d0,
                                       torch::Tensor& d1,
                                       torch::Tensor& d2,
                                       bool has_d0,
                                       bool has_d1,
                                       float inv_du1,
                                       float inv_du2);

// Wave 4B Track C1: Fused hidden_inout += (d0 + c1*d1 + c2*d2) + AdaLN -> BF16.
torch::Tensor dit_taylor_add_adaln_bf16(torch::Tensor& hidden_inout,
                                        const torch::Tensor& d0,
                                        const torch::Tensor& d1,
                                        const torch::Tensor& d2,
                                        const torch::Tensor& coeffs_f32,
                                        const torch::Tensor& scale,
                                        float eps);

}  // namespace xllm::kernel::musa

