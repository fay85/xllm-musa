/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/

#include <glog/logging.h>
#include <musa_runtime_api.h>
#include <torch/utils.h>

#include "core/kernels/musa/deepseek_v41_w4a8.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"

namespace xllm::kernel::musa {

torch::Tensor deepseek_v41_w4a8_masked_gemm(const torch::Tensor& input,
                                            const torch::Tensor& input_scale,
                                            const torch::Tensor& weight,
                                            const torch::Tensor& weight_scale,
                                            const torch::Tensor& counts,
                                            const std::string& library_path,
                                            bool per_token_scale) {
  CHECK(input.defined() && input.device().type() == torch::kPrivateUse1);
  CHECK_EQ(input.dim(), 3);
  CHECK_EQ(input.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(input_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(weight.scalar_type(), torch::kInt8);
  CHECK_EQ(weight_scale.scalar_type(), torch::kBFloat16);
  CHECK_EQ(counts.scalar_type(), torch::kInt32);
  CHECK_EQ(input_scale.dim(), 3);
  CHECK_EQ(weight.dim(), 3);
  CHECK_EQ(weight_scale.dim(), 3);
  CHECK_EQ(counts.dim(), 1);
  CHECK_GT(input.size(2), 0);
  CHECK_EQ(input.size(2) % 128, 0);
  CHECK_EQ(input.size(1) % 128, 0);
  CHECK_EQ(input_scale.size(0), input.size(0));
  CHECK_EQ(input_scale.size(1), input.size(1));
  CHECK_EQ(input_scale.size(2), per_token_scale ? 1 : input.size(2) / 128);
  CHECK_EQ(weight.size(0), input.size(0));
  CHECK_EQ(weight.size(2) * 2, input.size(2));
  CHECK_EQ(weight_scale.size(0), weight.size(0));
  CHECK_EQ(weight_scale.size(1), weight.size(1));
  CHECK_EQ(weight_scale.size(2), input.size(2) / 128);
  CHECK_EQ(counts.size(0), input.size(0));
  for (const torch::Tensor& tensor :
       {input, input_scale, weight, weight_scale, counts}) {
    CHECK_EQ(tensor.device(), input.device());
    CHECK(tensor.is_contiguous());
  }
  torch::DeviceGuard guard(input.device());
  // Both full-model shapes have an even number of K128 scale blocks. Reject
  // an unsupported shape before launch instead of silently changing strides.
  CHECK_EQ(weight_scale.size(2) % 2, 0);
  torch::Tensor output =
      torch::zeros({input.size(0), input.size(1), weight.size(1)},
                   input.options().dtype(torch::kBFloat16));
  if (library_path.empty()) {
    // Pure-MUSA fallback when no external MATE W4A8 .so is provided:
    // decode signed INT4 nibbles (low=even, high=odd, two's complement) + K128
    // BF16 weight scales and FP8-E4M3 activations + FP32 group128/per-token scales.
    const torch::Tensor host_counts = counts.to(torch::kCPU).contiguous();
    const int32_t* cnt_ptr = host_counts.data_ptr<int32_t>();
    const int64_t num_experts = input.size(0);
    const int64_t k_dim = input.size(2);
    for (int64_t e = 0; e < num_experts; ++e) {
      const int64_t m = cnt_ptr[e];
      if (m <= 0) {
        continue;
      }
      CHECK_LE(m, input.size(1));
      const torch::Tensor x_q =
          input.select(0, e).narrow(0, 0, m).to(torch::kFloat32);
      const torch::Tensor x_s =
          input_scale.select(0, e)
              .narrow(0, 0, m)
              .repeat_interleave(per_token_scale ? k_dim : 128, /*dim=*/1);
      const torch::Tensor x_bf16 = (x_q * x_s).to(torch::kBFloat16);
      const torch::Tensor raw = weight.select(0, e).view(torch::kUInt8);
      const torch::Tensor low = torch::bitwise_and(raw, 15).to(torch::kInt32);
      const torch::Tensor high =
          torch::bitwise_right_shift(raw, 4).to(torch::kInt32);
      const torch::Tensor codes =
          torch::stack({low, high}, /*dim=*/-1).flatten(-2);
      const torch::Tensor signed_w =
          torch::where(codes.ge(8), codes - 16, codes).to(torch::kBFloat16);
      const torch::Tensor w_s =
          weight_scale.select(0, e).repeat_interleave(128, /*dim=*/1);
      const torch::Tensor w_bf16 = signed_w * w_s;
      output.select(0, e).narrow(0, 0, m).copy_(torch::mm(x_bf16, w_bf16.t()));
    }
    return output;
  }
  musaDeviceProp properties;
  CHECK(musaGetDeviceProperties(&properties, input.get_device()) ==
        musaSuccess);
  const ffi::Function run = get_function_from_file(
      library_path,
      per_token_scale
          ? "mp31_masked_moe_gemm_mixed_dtype_bf16_32x256x256_s3_Apertoken"
          : "mp31_masked_moe_gemm_mixed_dtype_bf16_32x256x256_s3_Apergroup");
  TvmffiStreamGuard stream_guard(input.device());
  run(to_ffi_tensor(input),
      to_ffi_tensor(input_scale),
      to_ffi_tensor(weight),
      to_ffi_tensor(weight_scale),
      to_ffi_tensor(output),
      to_ffi_tensor(counts),
      input.size(1),
      static_cast<int64_t>(properties.multiProcessorCount));
  return output;
}

}  // namespace xllm::kernel::musa
