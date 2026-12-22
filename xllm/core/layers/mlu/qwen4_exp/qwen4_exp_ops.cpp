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
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ops.h"

#include "core/kernels/mlu/bangc/include/qwen_gr.h"
#include "core/kernels/ops_api.h"
#include "kernels/mlu/bangc/include/qwen_flash_next.h"

namespace xllm::layer::qwen4_exp {
namespace {

bool supports_gr_activation(const torch::Tensor& x) {
  return x.dim() == 2 && x.scalar_type() == torch::kBFloat16 &&
         x.device().is_privateuseone();
}

}  // namespace

std::vector<int32_t> request_lengths(const ModelInputParams& params,
                                     bool query) {
  auto lengths = query ? params.attention.host.q_seq_lens
                       : params.attention.host.kv_seq_lens;
  if (lengths.size() == static_cast<size_t>(params.meta.num_sequences + 1)) {
    CHECK_EQ(lengths.front(), 0);
    std::vector<int32_t> counts;
    counts.reserve(params.meta.num_sequences);
    for (size_t i = 1; i < lengths.size(); ++i) {
      counts.push_back(lengths[i] - lengths[i - 1]);
    }
    return counts;
  }
  CHECK_EQ(lengths.size(), static_cast<size_t>(params.meta.num_sequences));
  return lengths;
}
torch::Tensor grouped_norm(const torch::Tensor& x,
                           const torch::Tensor& weight,
                           int64_t group_size,
                           double eps) {
  GroupedNorm norm;
  norm.load_weight(weight, group_size, eps);
  return norm.forward(x);
}
void GroupedNorm::load_weight(const torch::Tensor& weight,
                              int64_t group_size,
                              double eps) {
  CHECK_GT(group_size, 0);
  group_size_ = group_size;
  eps_ = eps;
  scale_ = 1.0 + weight.reshape({-1}).to(torch::kFloat32);
  gamma_ = scale_.numel() == group_size
               ? scale_
               : torch::ones({group_size}, scale_.options());
}
torch::Tensor GroupedNorm::forward(const torch::Tensor& x) const {
  CHECK_EQ(x.size(-1) % group_size_, 0);
  CHECK(scale_.numel() == group_size_ || scale_.numel() == x.size(-1));
  if (x.numel() == 0) {
    return x.clone();
  }
  auto output = normalize(x);
  // A single shared gamma is fused; distinct stream weights are applied in
  // FP32 after normalization because the kernel accepts only one gamma row.
  if (scale_.numel() != group_size_) {
    output = output.reshape({-1, scale_.numel()}) * scale_;
  }
  return output.reshape_as(x).to(x.scalar_type());
}

torch::Tensor GroupedNorm::normalize(const torch::Tensor& x) const {
  CHECK_GT(group_size_, 0);
  CHECK_EQ(x.size(-1) % group_size_, 0);
  kernel::FusedLayerNormParams params;
  params.input = x.to(torch::kFloat32).reshape({-1, group_size_}).contiguous();
  params.output = torch::empty_like(params.input);
  params.weight = gamma_;
  params.mode = "rmsnorm";
  params.eps = eps_;
  kernel::fused_layernorm(params);
  return params.output.reshape_as(x);
}
torch::Tensor GroupedNorm::forward_gr_2d(const torch::Tensor& x,
                                         int64_t streams) const {
  if (!supports_gr_activation(x) || streams <= 0 || x.size(1) % streams != 0 ||
      x.size(1) / streams != group_size_) {
    return forward(x);
  }
  return kernel::mlu::bangc::gr_group_norm(x, scale_, streams, eps_);
}
std::tuple<torch::Tensor, torch::Tensor> read_residual(
    const torch::Tensor& x,
    const GroupedNorm& norm,
    const torch::Tensor& down,
    const torch::Tensor& up,
    const torch::Tensor& inject,
    int64_t streams,
    const torch::Tensor& packed_down_inject) {
  const int64_t width = x.size(-1) / streams;
  auto normed = norm.forward_gr_2d(x, streams);
  torch::Tensor low, weights;
  if (packed_down_inject.defined()) {
    std::tie(low, weights) =
        kernel::mlu::bangc::gr_down_inject(normed, packed_down_inject);
  } else {
    low = torch::silu(torch::linear(normed, down) / streams);
  }
  auto mixed = kernel::mlu::bangc::try_gr_up_mix(low, up, normed, streams);
  if (!mixed.defined()) {
    auto up_logits = torch::linear(low, up);
    if (supports_gr_activation(normed)) {
      mixed = kernel::mlu::bangc::gr_mix(normed, up_logits, streams);
    } else {
      auto gate = torch::sigmoid(up_logits);
      mixed = (gate.reshape({-1, streams, width}) *
               normed.reshape({-1, streams, width}))
                  .mean(1);
    }
  }
  if (inject.defined() && !packed_down_inject.defined()) {
    weights = 2 * torch::sigmoid(torch::linear(normed, inject) / streams);
  }
  return {mixed, weights};
}
torch::Tensor write_residual(const torch::Tensor& residual,
                             const torch::Tensor& sublayer,
                             const torch::Tensor& inject,
                             int64_t streams) {
  if (supports_gr_activation(residual)) {
    return kernel::mlu::bangc::gr_residual_write(
        residual, sublayer, inject, streams);
  }
  return residual + (sublayer.unsqueeze(1) * inject.unsqueeze(-1)).flatten(1);
}
torch::Tensor apply_rope(const torch::Tensor& x,
                         const torch::Tensor& cos,
                         const torch::Tensor& sin) {
  if (x.numel() == 0) {
    return x.clone();
  }
  // Flatten token dimensions together with the already selected MRoPE cache.
  // The kernel rotates the prefix and preserves the rest of each head.
  kernel::RotaryParams params;
  params.q = x.reshape({-1, x.size(-2), x.size(-1)}).clone();
  params.cos = cos.reshape({-1, cos.size(-1)}).contiguous();
  params.sin = sin.reshape_as(params.cos).contiguous();
  params.position_ids =
      torch::arange(params.q.size(0), x.options().dtype(torch::kInt32));
  params.interleaved = false;
  params.discrete = true;
  params.max_query_len = params.q.size(0);
  kernel::apply_rotary(params);
  return params.q.reshape_as(x);
}
}  // namespace xllm::layer::qwen4_exp
