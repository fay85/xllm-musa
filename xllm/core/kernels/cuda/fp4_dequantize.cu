/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "device_guard.h"
#include <torch/cuda.h>

#include <cstdint>

#include "cuda_ops_api.h"
#include "utils.h"

namespace xllm::kernel::cuda {
namespace {

constexpr int32_t kFp4DequantBlockSize = 256;

__device__ __forceinline__ float nvfp4_value(uint8_t code) {
  const uint8_t mag = code & 0x7;
  float value = 0.0f;
  if (mag <= 4) {
    value = 0.5f * static_cast<float>(mag);
  } else if (mag == 5) {
    value = 3.0f;
  } else if (mag == 6) {
    value = 4.0f;
  } else {
    value = 6.0f;
  }
  return (code & 0x8) ? -value : value;
}

__device__ __forceinline__ float packed_4bit_value(uint8_t code,
                                                    bool signed_int4) {
  if (signed_int4) {
    const int32_t value = code < 8 ? static_cast<int32_t>(code)
                                   : static_cast<int32_t>(code) - 16;
    return static_cast<float>(value);
  }
  return nvfp4_value(code);
}

template <typename scalar_t>
__global__ void fp4_dequantize_kernel(const int8_t* __restrict__ packed,
                                      const float* __restrict__ scale,
                                      scalar_t* __restrict__ output,
                                      int64_t rows,
                                      int64_t packed_cols,
                                      bool signed_int4) {
  const int64_t packed_numel = rows * packed_cols;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < packed_numel;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t row = idx / packed_cols;
    const int64_t packed_col = idx - row * packed_cols;
    const uint8_t byte =
        static_cast<uint8_t>(packed[row * packed_cols + packed_col]);
    const int64_t logical_col = packed_col * 2;
    const float s = scale[row * (packed_cols / 16) + packed_col / 16];
    const float low = packed_4bit_value(byte & 0x0f, signed_int4) * s;
    const float high = packed_4bit_value(byte >> 4, signed_int4) * s;
    scalar_t* out = output + row * packed_cols * 2 + logical_col;
    out[0] = static_cast<scalar_t>(low);
    out[1] = static_cast<scalar_t>(high);
  }
}

}  // namespace

torch::Tensor fp4_dequantize(const torch::Tensor& packed,
                             const torch::Tensor& scale,
                             bool signed_int4,
                             torch::ScalarType output_dtype,
                             const std::optional<torch::Tensor>& output) {
  CHECK(packed.defined()) << "fp4_dequantize expects packed tensor.";
  CHECK(scale.defined()) << "fp4_dequantize expects scale tensor.";
  CHECK_EQ(packed.scalar_type(), torch::kInt8)
      << "fp4_dequantize expects packed int8 tensor.";
  CHECK_EQ(scale.scalar_type(), torch::kFloat32)
      << "fp4_dequantize expects fp32 scale tensor.";
  CHECK_EQ(packed.dim(), 2) << "fp4_dequantize expects packed [out, in/2].";
  CHECK_EQ(scale.dim(), 2) << "fp4_dequantize expects scale [out, in/32].";
  CHECK_EQ(scale.size(0), packed.size(0))
      << "fp4_dequantize scale rows must match packed rows.";
  CHECK_EQ(packed.size(1) % 16, 0)
      << "fp4_dequantize packed columns must be divisible by 16.";
  CHECK_EQ(scale.size(1), packed.size(1) / 16)
      << "fp4_dequantize scale columns must equal in/32.";

  torch::Tensor out;
  if (output.has_value() && output.value().defined()) {
    out = output.value();
    CHECK_EQ(out.dim(), 2) << "fp4_dequantize output must be 2D.";
    CHECK_EQ(out.size(0), packed.size(0))
        << "fp4_dequantize output rows must match packed rows.";
    CHECK_EQ(out.size(1), packed.size(1) * 2)
        << "fp4_dequantize output cols must match logical cols.";
    CHECK_EQ(out.scalar_type(), output_dtype)
        << "fp4_dequantize output dtype mismatch.";
  } else {
    out = torch::empty({packed.size(0), packed.size(1) * 2},
                       packed.options().dtype(output_dtype));
  }

  auto packed_contig = packed.contiguous();
  auto scale_contig = scale.contiguous();
  const int64_t packed_numel = packed_contig.numel();
  if (packed_numel == 0) {
    return out;
  }

  const XLLMOptionalDeviceGuard device_guard(device_of(packed_contig));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t grid = (packed_numel + kFp4DequantBlockSize - 1) /
                       kFp4DequantBlockSize;

  DISPATCH_FLOATING_TYPES(output_dtype, "fp4_dequantize_kernel", [&] {
    fp4_dequantize_kernel<scalar_t>
        <<<grid, kFp4DequantBlockSize, 0, stream>>>(
            packed_contig.data_ptr<int8_t>(),
            scale_contig.data_ptr<float>(),
            out.data_ptr<scalar_t>(),
            packed_contig.size(0),
            packed_contig.size(1),
            signed_int4);
  });

  return out;
}

}  // namespace xllm::kernel::cuda
