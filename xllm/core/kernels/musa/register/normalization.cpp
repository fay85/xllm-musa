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
#include "core/kernels/param.h"

namespace xllm {

namespace {

torch::Tensor rms_norm(const torch::Tensor& input,
                       const torch::Tensor& weight,
                       double eps) {
  auto output = torch::empty_like(input);
  auto rms_weight = weight;
  kernel::musa::rms_norm(output, input, rms_weight, eps);
  return output;
}

std::tuple<torch::Tensor, torch::Tensor> fused_add_rms_norm(
    torch::Tensor& input,
    torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps) {
  auto rms_weight = weight;
  kernel::musa::fused_add_rms_norm(input, residual, rms_weight, eps);
  return std::make_tuple(input, residual);
}

torch::Tensor rms_norm_gated_op(torch::Tensor x,
                                torch::Tensor weight,
                                torch::Tensor z,
                                double eps) {
  xllm::kernel::GatedLayerNormParams params;
  params.x = std::move(x);
  params.weight = std::move(weight);
  params.bias = torch::Tensor();
  params.eps = eps;
  params.z = std::move(z);
  params.group_size = -1;
  params.norm_before_gate = true;
  params.is_rms_norm = true;
  return xllm::kernel::musa::gated_layer_norm(params, std::nullopt);
}

torch::Tensor gemma_rms_norm_op(const torch::Tensor& input,
                                const torch::Tensor& weight,
                                double eps) {
  torch::Tensor output = torch::empty_like(input);
  kernel::musa::gemma_rms_norm(output, input, weight, eps);
  return output;
}

std::tuple<torch::Tensor, torch::Tensor> fused_add_gemma_rms_norm_op(
    torch::Tensor& input,
    torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps) {
  torch::Tensor rms_weight = weight;
  kernel::musa::fused_add_gemma_rms_norm(input, residual, rms_weight, eps);
  return {input, residual};
}

}  // namespace

void register_normalization_schemas(torch::Library& m) {
  m.def(
      "rms_norm_gated(Tensor x, Tensor weight, Tensor z, float eps) -> "
      "Tensor");
  m.def("gemma_rms_norm(Tensor input, Tensor weight, float eps) -> Tensor");
  m.def(
      "gemma_rms_norm_fp8(Tensor input, Tensor weight, float eps, "
      "Tensor(a!)? residual=None, bool keep_hidden=False) -> "
      "(Tensor, Tensor, Tensor?)");
  m.def(
      "fused_add_gemma_rms_norm(Tensor(a!) input, Tensor(b!) residual, Tensor "
      "weight, float eps) -> (Tensor, Tensor)");
  m.def("rms_norm(Tensor input, Tensor weight, float eps) -> Tensor");
  m.def(
      "rms_norm_quant_fp8_static(Tensor(a!) output, Tensor(b!) fp8_output, "
      "Tensor input, Tensor weight, float eps, float scale) -> ()");
  m.def(
      "fused_add_rms_norm(Tensor(a!) input, Tensor(b!) residual, Tensor "
      "weight, float eps) -> (Tensor, Tensor)");
  m.def(
      "fused_gated_rms_norm_quant_fp8(Tensor input, Tensor gate, "
      "Tensor weight, float eps) -> (Tensor, Tensor)");
}

void register_normalization_musa(torch::Library& m) {
  m.impl("rms_norm_gated", TORCH_FN(xllm::rms_norm_gated_op));
  m.impl("gemma_rms_norm", TORCH_FN(xllm::gemma_rms_norm_op));
  m.impl("gemma_rms_norm_fp8",
         TORCH_FN(xllm::kernel::musa::gemma_rms_norm_fp8));
  m.impl("fused_add_gemma_rms_norm",
         TORCH_FN(xllm::fused_add_gemma_rms_norm_op));
  m.impl("rms_norm", TORCH_FN(xllm::rms_norm));
  m.impl("rms_norm_quant_fp8_static",
         TORCH_FN(xllm::kernel::musa::rms_norm_quant_fp8_static));
  m.impl("fused_add_rms_norm", TORCH_FN(xllm::fused_add_rms_norm));
  m.impl("fused_gated_rms_norm_quant_fp8",
         TORCH_FN(xllm::kernel::musa::fused_gated_rms_norm_quant_fp8));
}

}  // namespace xllm
