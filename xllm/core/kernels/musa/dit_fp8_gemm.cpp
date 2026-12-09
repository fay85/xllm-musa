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
#include <tvm/ffi/container/tuple.h>
#include <tvm/ffi/extra/stl.h>

#include "core/kernels/musa/dit_fp8.h"
#include "core/kernels/musa/dit_fp8_mutlass_gemm.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"

namespace xllm::kernel::musa {

torch::Tensor dit_fp8_rowwise_gemm(const torch::Tensor& activation,
                                   const torch::Tensor& activation_scale,
                                   const torch::Tensor& weight,
                                   const torch::Tensor& weight_scale) {
  if (auto fast = try_dit_fp8_mutlass_rowwise_gemm(
          activation, activation_scale, weight, weight_scale);
      fast.has_value()) {
    return std::move(*fast);
  }
  auto out = torch::empty({activation.size(0), weight.size(0)},
                          activation.options().dtype(torch::kBFloat16));
  TvmffiStreamGuard stream_guard(activation.device());
  // Cache symbol lookup once per process instead of locking the module registry.
  static const ffi::Function bmm_fn = get_function("gemm_ops", "bmm");
  // Both scales are FP32 [rows,1], with no requantization of the checkpoint.
  static const auto rowwise = ffi::Tuple<int64_t, int64_t>(1, -1);
  bmm_fn(to_ffi_tensor(activation.unsqueeze(0)),
         to_ffi_tensor(weight.unsqueeze(0)),
         to_ffi_tensor(out.unsqueeze(0)),
         ffi::Optional<ffi::Tensor>{},
         to_ffi_tensor(activation_scale.unsqueeze(0)),
         to_ffi_tensor(weight_scale.unsqueeze(0)),
         rowwise,
         rowwise,
         /*trans_a=*/false,
         /*trans_b=*/true,
         /*fixed_scale_layout=*/false);
  return out;
}

}  // namespace xllm::kernel::musa
