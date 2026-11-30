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

#include <ATen/cuda/Exceptions.h>
#include "device_guard.h"
#include <tvm/ffi/extra/stl.h>

#include <cstdlib>
#include <fstream>
#include <mutex>
#include <unordered_map>

#include "fp8_quant_utils.cuh"
#include "utils.h"

namespace xllm::kernel::cuda {
namespace {

constexpr int64_t kQuantBlock = 128;
constexpr int32_t kThreads = 128;
constexpr int32_t kWarpSize = 32;
constexpr float kFp8Max = 448.0f;

struct Fp8QuantWorkspaceKey {
  int32_t device = -1;
  int32_t input_dtype = 0;
  int64_t cols = 0;

  bool operator==(const Fp8QuantWorkspaceKey& other) const {
    return device == other.device && input_dtype == other.input_dtype &&
           cols == other.cols;
  }
};

struct Fp8QuantWorkspaceKeyHash {
  size_t operator()(const Fp8QuantWorkspaceKey& key) const {
    size_t seed = static_cast<size_t>(key.device);
    seed ^= static_cast<size_t>(key.input_dtype) +
            0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    seed ^= static_cast<size_t>(key.cols) +
            0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    return seed;
  }
};

struct Fp8QuantWorkspace {
  int64_t capacity_rows = 0;
  torch::Tensor input_fp8;
  torch::Tensor input_scale;
};

// Dynamic FP8 Linear is called once per projection and once per decoder layer.
// Keep the quantized activation buffers thread-local so the next projection can
// reuse them without synchronizing unrelated inference requests or streams.
Fp8QuantWorkspace& get_fp8_quant_workspace(const torch::Tensor& input,
                                            int64_t rows,
                                            int64_t cols,
                                            int64_t scale_cols) {
  static thread_local std::unordered_map<Fp8QuantWorkspaceKey,
                                          Fp8QuantWorkspace,
                                          Fp8QuantWorkspaceKeyHash>
      workspaces;
  const Fp8QuantWorkspaceKey key{input.device().index(),
                                 static_cast<int32_t>(input.scalar_type()),
                                 cols};
  auto& workspace = workspaces[key];
  if (workspace.capacity_rows < rows || !workspace.input_fp8.defined() ||
      !workspace.input_scale.defined()) {
    const int64_t new_capacity = std::max<int64_t>(
        rows, workspace.capacity_rows > 0 ? workspace.capacity_rows * 2 : 1);
    workspace.capacity_rows = new_capacity;
    workspace.input_fp8 = torch::empty(
        {new_capacity, cols},
        input.options().dtype(torch::kFloat8_e4m3fn));
    workspace.input_scale = torch::empty(
        {new_capacity, scale_cols}, input.options().dtype(torch::kFloat32));
  }
  return workspace;
}

template <typename scalar_t>
__global__ void blockwise_fp8_quant_kernel(
    const scalar_t* __restrict__ input,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int64_t rows,
    int64_t cols,
    int64_t blocks_per_row) {
  const int64_t row = blockIdx.x;
  const int64_t block = blockIdx.y;
  if (row >= rows || block >= blocks_per_row) {
    return;
  }

  const int32_t tid = threadIdx.x;
  const int64_t col = block * kQuantBlock + tid;
  const int64_t offset = row * cols + col;
  const float value = col < cols ? static_cast<float>(input[offset]) : 0.0f;
  float max_abs = fabsf(value);

#pragma unroll
  for (int32_t delta = kWarpSize / 2; delta > 0; delta >>= 1) {
    max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffffu, max_abs, delta));
  }

  __shared__ float warp_max[kThreads / kWarpSize];
  __shared__ float block_scale;
  const int32_t lane = tid % kWarpSize;
  const int32_t warp = tid / kWarpSize;
  if (lane == 0) {
    warp_max[warp] = max_abs;
  }
  __syncthreads();

  if (warp == 0) {
    max_abs = lane < kThreads / kWarpSize ? warp_max[lane] : 0.0f;
#pragma unroll
    for (int32_t delta = kWarpSize / 2; delta > 0; delta >>= 1) {
      max_abs =
          fmaxf(max_abs, __shfl_down_sync(0xffffffffu, max_abs, delta));
    }
    if (lane == 0) {
      // Mate's MP31 groupwise GEMM consumes E8M0-compatible power-of-two
      // dequant scales. Match mate.testing.group_quantize_fp8 exactly.
      const float raw_scale = fmaxf(max_abs / kFp8Max, 1.0e-4f);
      block_scale = exp2f(ceilf(log2f(raw_scale)));
      scales[row * blocks_per_row + block] = block_scale;
    }
  }
  __syncthreads();

  if (col < cols) {
    output[offset] = scaled_fp8_conversion<true, c10::Float8_e4m3fn>(
        value, 1.0f / block_scale);
  }
}

bool is_fp8(torch::ScalarType dtype) {
  return dtype == torch::kFloat8_e4m3fn || dtype == torch::kFloat8_e5m2;
}

ffi::Optional<ffi::Function> try_get_mate_fp8_linear(std::string* reason) {
  const char* root = std::getenv("FLASHINFER_OPS_PATH");
  if (root == nullptr || root[0] == '\0') {
    *reason = "FLASHINFER_OPS_PATH is not set";
    return ffi::Optional<ffi::Function>();
  }

  const std::string uri = "gemm_ops";
  const std::string so_path = path_to_uri_so_lib(uri);
  std::ifstream so_file(so_path);
  if (!so_file.good()) {
    *reason = "Mate FP8 GEMM module is missing: " + so_path;
    return ffi::Optional<ffi::Function>();
  }

  try {
    auto func = get_module(uri)->GetFunction("gemm_fp8_nt_groupwise");
    if (!func.defined()) {
      *reason = "gemm_fp8_nt_groupwise is not exported by " + so_path;
      return ffi::Optional<ffi::Function>();
    }
    return func;
  } catch (const std::exception& error) {
    *reason = "failed to load Mate FP8 GEMM: " + std::string(error.what());
    return ffi::Optional<ffi::Function>();
  }
}

void log_mate_fp8_fallback_once(const std::string& reason) {
  static std::once_flag once;
  std::call_once(once, [&]() {
    LOG(WARNING) << "[DSV4_MUSA_FP8_LINEAR] falling back to BF16 matmul: "
                 << reason;
  });
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> fp8_blockwise_quantize(
    const torch::Tensor& input) {
  CHECK(input.defined()) << "fp8_blockwise_quantize input is undefined.";
  CHECK_EQ(input.dim(), 2)
      << "fp8_blockwise_quantize input must be [M, K].";
  CHECK(input.scalar_type() == torch::kBFloat16 ||
        input.scalar_type() == torch::kFloat16 ||
        input.scalar_type() == torch::kFloat32)
      << "fp8_blockwise_quantize input must be bf16, fp16, or fp32.";

  const int64_t rows = input.size(0);
  const int64_t cols = input.size(1);
  const int64_t scale_cols = ceil_div(cols, kQuantBlock);
  auto& workspace = get_fp8_quant_workspace(input, rows, cols, scale_cols);
  auto output = workspace.input_fp8.narrow(0, 0, rows);
  auto scale = workspace.input_scale.narrow(0, 0, rows);
  if (rows == 0 || cols == 0) {
    return {output, scale};
  }

  auto input_contig = input.contiguous();
  const XLLMOptionalDeviceGuard device_guard(at::device_of(input_contig));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(rows, scale_cols);
  const dim3 block(kThreads);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      torch::kHalf,
      torch::kBFloat16,
      input_contig.scalar_type(),
      "blockwise_fp8_quant_kernel",
      [&] {
        blockwise_fp8_quant_kernel<scalar_t><<<grid, block, 0, stream>>>(
            input_contig.data_ptr<scalar_t>(),
            output.data_ptr<c10::Float8_e4m3fn>(),
            scale.data_ptr<float>(),
            rows,
            cols,
            scale_cols);
      });
  AT_CUDA_CHECK(cudaGetLastError());
  return {output, scale};
}

torch::Tensor fp8_blockwise_linear(const torch::Tensor& input,
                                   const torch::Tensor& weight,
                                   const torch::Tensor& weight_scale,
                                   torch::ScalarType output_dtype) {
  CHECK(input.defined() && weight.defined() && weight_scale.defined());
  CHECK_EQ(input.dim(), 2) << "fp8_blockwise_linear input must be [M, K].";
  CHECK_EQ(weight.dim(), 2) << "fp8_blockwise_linear weight must be [N, K].";
  CHECK_EQ(weight_scale.dim(), 2)
      << "fp8_blockwise_linear weight_scale must be [ceil(N/128), "
         "ceil(K/128)].";
  CHECK(input.scalar_type() == torch::kBFloat16 ||
        input.scalar_type() == torch::kFloat16 ||
        input.scalar_type() == torch::kFloat32)
      << "fp8_blockwise_linear input must be bf16, fp16, or fp32.";
  CHECK(is_fp8(weight.scalar_type()))
      << "fp8_blockwise_linear weight must be FP8.";
  CHECK_EQ(weight_scale.scalar_type(), torch::kFloat32)
      << "fp8_blockwise_linear weight_scale must be fp32.";
  CHECK(output_dtype == torch::kBFloat16 || output_dtype == torch::kFloat16)
      << "fp8_blockwise_linear output must be bf16 or fp16.";
  CHECK_EQ(input.device(), weight.device());
  CHECK_EQ(input.device(), weight_scale.device());

  const int64_t m = input.size(0);
  const int64_t n = weight.size(0);
  const int64_t k = input.size(1);
  const int64_t k_blocks = ceil_div(k, kQuantBlock);
  CHECK_EQ(weight.size(1), k);
  CHECK_EQ(weight_scale.size(0), ceil_div(n, kQuantBlock));
  CHECK_EQ(weight_scale.size(1), k_blocks);

  auto output = torch::empty({m, n}, input.options().dtype(output_dtype));
  if (m == 0 || n == 0 || k == 0) {
    return output;
  }

  std::string reason;
  auto function = try_get_mate_fp8_linear(&reason);
  if (!function.defined()) {
    log_mate_fp8_fallback_once(reason);
    return torch::Tensor();
  }

  auto input_contig = input.contiguous();
  auto weight_contig = weight.is_contiguous() ? weight : weight.contiguous();
  auto weight_scale_contig = weight_scale.is_contiguous()
                                 ? weight_scale
                                 : weight_scale.contiguous();
  auto& workspace = get_fp8_quant_workspace(
      input_contig, m, k, k_blocks);
  auto input_fp8 = workspace.input_fp8.narrow(0, 0, m);
  auto input_scale = workspace.input_scale.narrow(0, 0, m);

  const XLLMOptionalDeviceGuard device_guard(at::device_of(input_contig));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(m, k_blocks);
  const dim3 block(kThreads);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      torch::kHalf,
      torch::kBFloat16,
      input_contig.scalar_type(),
      "blockwise_fp8_quant_kernel",
      [&] {
        blockwise_fp8_quant_kernel<scalar_t><<<grid, block, 0, stream>>>(
            input_contig.data_ptr<scalar_t>(),
            input_fp8.data_ptr<c10::Float8_e4m3fn>(),
            input_scale.data_ptr<float>(),
            m,
            k,
            k_blocks);
      });
  AT_CUDA_CHECK(cudaGetLastError());

  try {
#if defined(XLLM_TORCH_MUSA)
    // Mate's grouped FP8 GEMM is launched on the current Torch/MUSA stream.
    // Using the pooled FFI stream here required two device events per linear
    // projection (and a host-side handoff), which is especially expensive for
    // the many prefill projections.  The current-stream binding keeps the
    // quantization kernel and AOT GEMM in one ordered stream; the existing
    // exception path still returns an undefined tensor so callers retain their
    // correctness-first BF16 fallback.
    bind_musa_tvmffi_current_stream(input.device());
#else
    bind_tvmffi_stream_to_current_torch_stream(input.device());
#endif
    function.value()(to_ffi_tensor(input_fp8),
                     to_ffi_tensor(weight_contig),
                     to_ffi_tensor(input_scale),
                     to_ffi_tensor(weight_scale_contig),
                     std::string("K"),
                     static_cast<int64_t>(1),
                     std::make_tuple<int64_t, int64_t, int64_t>(1, 128, 128),
                     to_ffi_tensor(output),
                     std::string("mudnn"));
    return output;
  } catch (const c10::Error& error) {
#if defined(XLLM_TORCH_MUSA)
    sync_musa_ffi_stream(input.device());
#endif
    log_mate_fp8_fallback_once(error.what_without_backtrace());
  } catch (const std::exception& error) {
#if defined(XLLM_TORCH_MUSA)
    sync_musa_ffi_stream(input.device());
#endif
    log_mate_fp8_fallback_once(error.what());
  }
  return torch::Tensor();
}

}  // namespace xllm::kernel::cuda
