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

#include <ATen/record_function.h>
#include <tvm/ffi/container/tuple.h>
#include <tvm/ffi/extra/stl.h>
#include <tvm/ffi/string.h>

#include <optional>
#include <string>

#include "core/kernels/musa/musa_tvmffi_stream.h"

namespace xllm::kernel::musa {

// Mate groupwise FP8 GEMM layout:
//   a       [M, K]              float8_e4m3fn, contiguous
//   b       [N, K] (NT)         float8_e4m3fn, contiguous
//   a_scale [M, ceil(K/128)]    float32,       contiguous (K-major)
//   b_scale [ceil(N/128),
//            ceil(K/128)]        float32,       contiguous (K-major)
//   out     [M, N]              bf16/fp16
torch::Tensor gemm_fp8_nt_groupwise(
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& a_scale,
    const torch::Tensor& b_scale,
    torch::ScalarType output_dtype,
    const std::optional<torch::Tensor>& output) {
  RECORD_USER_SCOPE("kernel: gemm_fp8_nt_groupwise");
  const int64_t m = a.size(0);
  const int64_t n = b.size(0);

  torch::Tensor out;
  if (output.has_value() && output.value().defined()) {
    out = output.value();
  } else {
    out = torch::empty({m, n}, a.options().dtype(output_dtype));
  }

  TvmffiStreamGuard stream_guard(a.device());

  static const std::string kGemmOpsUri = "gemm_ops";
  // Recent Mate releases expose the muDNN groupwise GEMM through batched NT.
  static thread_local const auto bmm =
      get_module(kGemmOpsUri)->GetFunction("bmm");
  if (bmm.defined()) {
    bmm.value()(to_ffi_tensor(a.unsqueeze(0)),
                to_ffi_tensor(b.unsqueeze(0)),
                to_ffi_tensor(out.unsqueeze(0)),
                ffi::Optional<ffi::Tensor>(),
                to_ffi_tensor(a_scale.unsqueeze(0)),
                to_ffi_tensor(b_scale.unsqueeze(0)),
                ffi::Tuple<int64_t, int64_t>(int64_t{1}, int64_t{128}),
                ffi::Tuple<int64_t, int64_t>(int64_t{128}, int64_t{128}),
                /*trans_a=*/false,
                /*trans_b=*/true,
                /*fixed_scale_layout=*/false);
    return out;
  }
  get_function(kGemmOpsUri, "gemm_fp8_nt_groupwise")(
      to_ffi_tensor(a),
      to_ffi_tensor(b),
      to_ffi_tensor(a_scale),
      to_ffi_tensor(b_scale),
      /*scale_major_mode=*/std::string("K"),
      /*mma_sm=*/static_cast<int64_t>(1),
      /*scale_granularity_mnk=*/
      ffi::Tuple<int64_t, int64_t, int64_t>(
          int64_t{1}, int64_t{128}, int64_t{128}),
      to_ffi_tensor(out),
      /*backend=*/std::string("mudnn"));

  return out;
}

}  // namespace xllm::kernel::musa
