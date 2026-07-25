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

#include "cuda_ops_api.h"

#include <tvm/ffi/extra/stl.h>

#include <exception>
#include <tuple>

#include "utils.h"

namespace xllm::kernel::cuda {
namespace {

void check_same_device(const torch::Tensor& ref,
                       const torch::Tensor& tensor,
                       const char* name) {
  CHECK_EQ(tensor.device(), ref.device())
      << "moe_fp8_blockwise_grouped_gemm expects " << name
      << " on the same device as input.";
}

bool is_fp8(torch::ScalarType dtype) {
  return dtype == torch::kFloat8_e4m3fn || dtype == torch::kFloat8_e5m2;
}

}  // namespace

torch::Tensor moe_fp8_blockwise_grouped_gemm(
    const torch::Tensor& input,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    const torch::Tensor& ragged_tokens_info,
    torch::ScalarType output_dtype,
    const std::optional<torch::Tensor>& output,
    const std::string& uri,
    const std::tuple<int64_t, int64_t, int64_t>& scale_granularity_mnk,
    int64_t alignment_m) {
  CHECK(input.defined())
      << "moe_fp8_blockwise_grouped_gemm expects input tensor.";
  CHECK(input_scale.defined())
      << "moe_fp8_blockwise_grouped_gemm expects input_scale tensor.";
  CHECK(weight.defined())
      << "moe_fp8_blockwise_grouped_gemm expects weight tensor.";
  CHECK(weight_scale.defined())
      << "moe_fp8_blockwise_grouped_gemm expects weight_scale tensor.";
  CHECK(ragged_tokens_info.defined())
      << "moe_fp8_blockwise_grouped_gemm expects ragged_tokens_info tensor.";

  CHECK_EQ(input.dim(), 2)
      << "moe_fp8_blockwise_grouped_gemm input must be [M, K].";
  CHECK_EQ(input_scale.dim(), 2)
      << "moe_fp8_blockwise_grouped_gemm input_scale must be "
         "[M, ceil(K/128)].";
  CHECK_EQ(weight.dim(), 3)
      << "moe_fp8_blockwise_grouped_gemm weight must be [E, N, K].";
  CHECK_EQ(weight_scale.dim(), 3)
      << "moe_fp8_blockwise_grouped_gemm weight_scale must be "
         "[E, ceil(N/128), ceil(K/128)].";
  CHECK_EQ(ragged_tokens_info.dim(), 1)
      << "moe_fp8_blockwise_grouped_gemm ragged_tokens_info must be [M].";

  CHECK(is_fp8(input.scalar_type()))
      << "moe_fp8_blockwise_grouped_gemm input must be FP8.";
  CHECK(is_fp8(weight.scalar_type()))
      << "moe_fp8_blockwise_grouped_gemm weight must be FP8.";
  CHECK_EQ(input_scale.scalar_type(), torch::kFloat32)
      << "moe_fp8_blockwise_grouped_gemm input_scale must be fp32.";
  CHECK_EQ(weight_scale.scalar_type(), torch::kFloat32)
      << "moe_fp8_blockwise_grouped_gemm weight_scale must be fp32.";
  CHECK_EQ(ragged_tokens_info.scalar_type(), torch::kInt32)
      << "moe_fp8_blockwise_grouped_gemm ragged_tokens_info must be int32.";
  CHECK(output_dtype == torch::kBFloat16 || output_dtype == torch::kFloat16)
      << "moe_fp8_blockwise_grouped_gemm output dtype must be bf16 or fp16.";

  CHECK_EQ(std::get<0>(scale_granularity_mnk), 1)
      << "moe_fp8_blockwise_grouped_gemm only supports scale granularity "
         "(1, 128, 128).";
  CHECK_EQ(std::get<1>(scale_granularity_mnk), 128)
      << "moe_fp8_blockwise_grouped_gemm only supports scale granularity "
         "(1, 128, 128).";
  CHECK_EQ(std::get<2>(scale_granularity_mnk), 128)
      << "moe_fp8_blockwise_grouped_gemm only supports scale granularity "
         "(1, 128, 128).";
  CHECK(alignment_m == 128 || alignment_m == 256)
      << "moe_fp8_blockwise_grouped_gemm alignment_m must be 128 or 256.";

  check_same_device(input, input_scale, "input_scale");
  check_same_device(input, weight, "weight");
  check_same_device(input, weight_scale, "weight_scale");
  check_same_device(input, ragged_tokens_info, "ragged_tokens_info");

  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t num_experts = weight.size(0);
  const int64_t n = weight.size(1);
  CHECK_EQ(weight.size(2), k)
      << "moe_fp8_blockwise_grouped_gemm weight K mismatch.";
  CHECK_EQ(input_scale.size(0), m)
      << "moe_fp8_blockwise_grouped_gemm input_scale M mismatch.";
  CHECK_EQ(input_scale.size(1), ceil_div(k, static_cast<int64_t>(128)))
      << "moe_fp8_blockwise_grouped_gemm input_scale K-block mismatch.";
  CHECK_EQ(weight_scale.size(0), num_experts)
      << "moe_fp8_blockwise_grouped_gemm weight_scale expert mismatch.";
  CHECK_EQ(weight_scale.size(1), ceil_div(n, static_cast<int64_t>(128)))
      << "moe_fp8_blockwise_grouped_gemm weight_scale N-block mismatch.";
  CHECK_EQ(weight_scale.size(2), ceil_div(k, static_cast<int64_t>(128)))
      << "moe_fp8_blockwise_grouped_gemm weight_scale K-block mismatch.";
  CHECK_EQ(ragged_tokens_info.size(0), m)
      << "moe_fp8_blockwise_grouped_gemm ragged_tokens_info M mismatch.";

  torch::Tensor out;
  if (output.has_value() && output.value().defined()) {
    out = output.value();
    CHECK_EQ(out.dim(), 2)
        << "moe_fp8_blockwise_grouped_gemm output must be 2D.";
    CHECK_EQ(out.size(0), m)
        << "moe_fp8_blockwise_grouped_gemm output M mismatch.";
    CHECK_EQ(out.size(1), n)
        << "moe_fp8_blockwise_grouped_gemm output N mismatch.";
    CHECK_EQ(out.scalar_type(), output_dtype)
        << "moe_fp8_blockwise_grouped_gemm output dtype mismatch.";
    check_same_device(input, out, "output");
  } else {
    out = torch::empty({m, n}, input.options().dtype(output_dtype));
  }

  if (m == 0 || n == 0 || k == 0) {
    return out;
  }

  auto input_contig = input.contiguous();
  auto input_scale_contig = input_scale.contiguous();
  auto weight_contig = weight.contiguous();
  auto weight_scale_contig = weight_scale.contiguous();
  auto ragged_tokens_info_contig = ragged_tokens_info.contiguous();
  auto out_contig = out.contiguous();

  try {
    const auto invoke = [&]() {
      auto run = get_function(uri, "ragged_moe_gemm_8bit");
      run(std::make_tuple(to_ffi_tensor(input_contig),
                          to_ffi_tensor(input_scale_contig)),
          std::make_tuple(to_ffi_tensor(weight_contig),
                          to_ffi_tensor(weight_scale_contig)),
          to_ffi_tensor(ragged_tokens_info_contig),
          scale_granularity_mnk,
          to_ffi_tensor(out_contig),
          alignment_m);
    };
#if defined(XLLM_TORCH_MUSA)
    // Torch kernels and Mate TVM-FFI kernels use different MUSA streams on
    // S5000. Order metadata/quantization before Mate and Mate output before
    // SwiGLU/restore without a device-wide synchronize.
    bind_musa_tvmffi_stream(input_contig.device());
    wait_musa_ffi_stream_for_current(input_contig.device());
    try {
      invoke();
    } catch (...) {
      sync_musa_ffi_stream(input_contig.device());
      throw;
    }
    wait_current_musa_stream_for_ffi(input_contig.device());
#else
    bind_tvmffi_stream_to_current_torch_stream(input_contig.device());
    invoke();
#endif
    LOG_FIRST_N(INFO, 1)
        << "[DSV4_MUSA_FP8_MOE] Mate ragged_moe_gemm_8bit active: uri="
        << uri << " M=" << m << " N=" << n << " K=" << k
        << " alignment_m=" << alignment_m;
  } catch (const c10::Error& error) {
    LOG(WARNING) << "[DSV4_MUSA_FP8_MOE] Mate ragged GEMM unavailable; "
                    "using per-expert fallback: "
                 << error.what_without_backtrace();
    return torch::Tensor();
  } catch (const std::exception& error) {
    LOG(WARNING) << "[DSV4_MUSA_FP8_MOE] Mate ragged GEMM unavailable; "
                    "using per-expert fallback: "
                 << error.what();
    return torch::Tensor();
  }

  if (!out.is_contiguous()) {
    out.copy_(out_contig);
  }
  return out;
}

}  // namespace xllm::kernel::cuda
