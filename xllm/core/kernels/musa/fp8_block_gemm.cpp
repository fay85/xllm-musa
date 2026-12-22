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

#include <dlpack/dlpack.h>
#include <tvm/ffi/extra/stl.h>

#include <optional>
#include <tuple>

#include "core/kernels/musa/musa_aot_config.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"

namespace xllm::kernel::musa {
namespace {

inline DLDevice torch_device_to_dl_device(const torch::Device& device) {
  DLDevice dl_dev{};
  dl_dev.device_type = device.is_privateuseone() ? kDLExtDev : kDLCPU;
  dl_dev.device_id =
      device.has_index() ? static_cast<int32_t>(device.index()) : 0;
  return dl_dev;
}

inline DLDataType scalar_type_to_dl_dtype(torch::ScalarType dtype) {
  DLDataType dl_dtype{};
  switch (dtype) {
    case torch::kBFloat16:
      dl_dtype = {kDLBfloat, 16, 1};
      break;
    case torch::kFloat16:
      dl_dtype = {kDLFloat, 16, 1};
      break;
    case torch::kFloat32:
      dl_dtype = {kDLFloat, 32, 1};
      break;
    case torch::kFloat8_e4m3fn:
      dl_dtype = {kDLFloat8_e4m3fn, 8, 1};
      break;
    default:
      dl_dtype = to_dl_data_type(dtype);
      break;
  }
  return dl_dtype;
}

struct UnsqueezedViewStorage {
  DLTensor tensor{};
  int64_t shape[3]{};
  int64_t strides[3]{};
};

inline ffi::TensorView make_unsqueezed0_ffi_view(const torch::Tensor& t,
                                                 UnsqueezedViewStorage& s) {
  const int64_t r = t.size(0);
  const int64_t c = t.size(1);
  const int64_t s0 = t.stride(0);
  const int64_t s1 = t.stride(1);
  s.shape[0] = 1;
  s.shape[1] = r;
  s.shape[2] = c;
  s.strides[0] = r * s0;
  s.strides[1] = s0;
  s.strides[2] = s1;
  s.tensor.data = t.data_ptr();
  s.tensor.device = torch_device_to_dl_device(t.device());
  s.tensor.ndim = 3;
  s.tensor.dtype = scalar_type_to_dl_dtype(t.scalar_type());
  s.tensor.shape = s.shape;
  s.tensor.strides = s.strides;
  s.tensor.byte_offset = 0;
  return ffi::TensorView(&s.tensor);
}

}  // namespace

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
  const int64_t m = a.size(0);
  const int64_t n = b.size(0);

  torch::Tensor out;
  if (output.has_value() && output.value().defined()) {
    out = output.value();
  } else {
    out = torch::empty({m, n}, a.options().dtype(output_dtype));
  }

  TvmffiStreamGuard stream_guard(a.device());

  static thread_local ffi::Function bmm_fn =
      get_function(aot::kBmmUri, /*func_name=*/"bmm");
  UnsqueezedViewStorage a_v, b_v, out_v, as_v, bs_v;
  bmm_fn(make_unsqueezed0_ffi_view(a, a_v),
         make_unsqueezed0_ffi_view(b, b_v),
         make_unsqueezed0_ffi_view(out, out_v),
         /*c=*/ffi::Optional<ffi::Tensor>(),
         make_unsqueezed0_ffi_view(a_scale, as_v),
         make_unsqueezed0_ffi_view(b_scale, bs_v),
         /*recipe_a=*/
         std::make_tuple(static_cast<int64_t>(1), static_cast<int64_t>(128)),
         /*recipe_b=*/
         std::make_tuple(static_cast<int64_t>(128), static_cast<int64_t>(128)),
         /*trans_a=*/false,
         /*trans_b=*/true,
         /*fixed_scale_layout=*/false);

  return out;
}

}  // namespace xllm::kernel::musa
