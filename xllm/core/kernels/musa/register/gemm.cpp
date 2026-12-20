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

void register_gemm_schemas(torch::Library& m) {
  m.def(
      "skinny_bf16_gemm(Tensor input, Tensor weight, Tensor(a!) output) -> ()");
  m.def(
      "fp8_skinny_gemm(Tensor a, Tensor b, Tensor a_scale, Tensor b_scale, "
      "Tensor(a!) out) -> ()");
  m.def(
      "rescore_top_logits(Tensor input, Tensor weight, Tensor(a!) logits, "
      "int top_k) -> ()");
}

void register_gemm_musa(torch::Library& m) {
  m.impl("skinny_bf16_gemm", TORCH_FN(xllm::kernel::musa::skinny_bf16_gemm));
  m.impl("fp8_skinny_gemm", TORCH_FN(xllm::kernel::musa::fp8_skinny_gemm));
  m.impl("rescore_top_logits",
         TORCH_FN(xllm::kernel::musa::rescore_top_logits));
}

}  // namespace xllm
