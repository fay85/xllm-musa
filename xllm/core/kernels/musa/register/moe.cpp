/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <torch/library.h>

#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/register/builtin.h"

namespace xllm {

namespace {

torch::Tensor silu_and_mul(const torch::Tensor& input) {
  auto sizes = input.sizes().vec();
  CHECK(!sizes.empty() && sizes.back() % 2 == 0)
      << "silu_and_mul: last dim must be even, got " << input.sizes();
  sizes.back() /= 2;
  auto output = torch::empty(sizes, input.options());
  kernel::musa::active(output, input, "silu", /*is_gated=*/true);
  return output;
}

std::tuple<torch::Tensor, torch::Tensor> moe_fused_topk(
    const torch::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    const std::string& scoring_func) {
  CHECK_EQ(gating_output.dim(), 2) << "MoE gating output must be a matrix";
  CHECK_GT(topk, 0) << "MoE topk must be positive";
  CHECK_LE(topk, gating_output.size(1)) << "MoE topk exceeds the expert count";
  auto logits = gating_output;
  return kernel::musa::moe_fused_topk(
      logits, topk, renormalize, std::nullopt, scoring_func);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> moe_compute_index_op(
    const torch::Tensor& expert_id,
    int64_t num_experts) {
  const c10::DeviceGuard device_guard(expert_id.device());
  if (expert_id.numel() == 0) {
    auto opt = expert_id.options().dtype(torch::kInt32);
    return std::make_tuple(torch::empty({0}, opt),
                           torch::empty({0}, opt),
                           torch::zeros({num_experts}, opt));
  }
  return kernel::musa::moe_compute_index(expert_id, num_experts);
}

torch::Tensor moe_combine_result_indexed_op(
    const torch::Tensor& gemm2_sorted,
    const torch::Tensor& sorted_positions,
    const torch::Tensor& reduce_weight,
    int64_t num_tokens,
    int64_t top_k,
    const std::optional<torch::Tensor>& shared_out,
    const std::optional<torch::Tensor>& shared_gate_logits,
    const std::optional<torch::Tensor>& out) {
  return kernel::musa::moe_combine_result_indexed(gemm2_sorted,
                                                  sorted_positions,
                                                  reduce_weight,
                                                  num_tokens,
                                                  static_cast<int32_t>(top_k),
                                                  shared_out,
                                                  shared_gate_logits,
                                                  out);
}

}  // namespace

void register_moe_schemas(torch::Library& m) {
  m.def(
      "fused_moe_preprocess_bf16_compact(Tensor input, Tensor topk_ids, int "
      "num_experts) -> (Tensor, Tensor, Tensor)");
  m.def(
      "fused_moe_preprocess_fp8(Tensor input, Tensor topk_ids, int "
      "num_experts, int group_size=128) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def(
      "fused_moe_preprocess_fp8_sqmma(Tensor input, Tensor topk_ids, int "
      "num_experts, int group_size=128) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def(
      "moe_compute_index(Tensor expert_id, int num_experts) -> "
      "(Tensor, Tensor, Tensor)");
  m.def(
      "moe_combine_result_indexed(Tensor gemm2_sorted, Tensor "
      "sorted_positions, Tensor reduce_weight, int num_tokens, int top_k, "
      "Tensor? shared_out=None, Tensor? shared_gate_logits=None, "
      "Tensor(a!)? out=None) -> Tensor(a!)");
  m.def("silu_and_mul(Tensor input) -> Tensor");
  m.def(
      "moe_fused_topk(Tensor gating_output, int topk, bool renormalize, str "
      "scoring_func) -> (Tensor, Tensor)");
  m.def(
      "fused_swiglu_quant_fp8(Tensor input, int group_size=128) -> "
      "(Tensor, Tensor)");
}

void register_moe_musa(torch::Library& m) {
  m.impl("fused_moe_preprocess_bf16_compact",
         TORCH_FN(xllm::kernel::musa::fused_moe_preprocess_bf16_compact));
  m.impl("fused_moe_preprocess_fp8",
         TORCH_FN(xllm::kernel::musa::fused_moe_preprocess_fp8));
  m.impl("fused_moe_preprocess_fp8_sqmma",
         TORCH_FN(xllm::kernel::musa::fused_moe_preprocess_fp8_sqmma));
  m.impl("moe_compute_index", TORCH_FN(xllm::moe_compute_index_op));
  m.impl("moe_combine_result_indexed",
         TORCH_FN(xllm::moe_combine_result_indexed_op));
  m.impl("silu_and_mul", TORCH_FN(xllm::silu_and_mul));
  m.impl("moe_fused_topk", TORCH_FN(xllm::moe_fused_topk));
  m.impl("fused_swiglu_quant_fp8",
         TORCH_FN(xllm::kernel::musa::fused_swiglu_quant_fp8));
}

}  // namespace xllm
