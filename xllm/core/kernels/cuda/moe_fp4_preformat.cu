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

#include <c10/cuda/CUDAGuard.h>
#include <torch/cuda.h>

#include <algorithm>
#include <cstdint>
#include <tuple>

#include "cuda_ops_api.h"
#include "device_utils.cuh"
#include "utils.h"

namespace xllm::kernel::cuda {
namespace {

constexpr int32_t kBlockSize = 256;

__device__ __forceinline__ int64_t flashinfer_shuffle_src_row(
    int64_t dst_row) {
  const int64_t block = dst_row / 32;
  const int64_t row = dst_row - block * 32;
  return block * 32 + (row % 8) * 4 + row / 8;
}

__device__ __forceinline__ int64_t gated_interleave_src_row(int64_t row,
                                                            int64_t rows) {
  const int64_t half = rows / 2;
  return (row & 1) == 0 ? row / 2 : half + row / 2;
}

__device__ __forceinline__ int64_t scale_128x4_offset(int64_t row,
                                                      int64_t col,
                                                      int64_t rows,
                                                      int64_t cols) {
  const int64_t inner_k = col % 4;
  const int64_t inner_m = (row % 128) / 32;
  const int64_t outer_m = row % 32;
  const int64_t k_tile = col / 4;
  const int64_t num_k_tiles = (cols + 3) / 4;
  const int64_t m_tile = row / 128;

  const int64_t inner_k_stride = 1;
  const int64_t inner_m_stride = 4 * inner_k_stride;
  const int64_t outer_m_stride = 4 * inner_m_stride;
  const int64_t k_tile_stride = 32 * outer_m_stride;
  const int64_t m_tile_stride = num_k_tiles * k_tile_stride;
  (void)rows;
  return m_tile * m_tile_stride + k_tile * k_tile_stride +
         outer_m * outer_m_stride + inner_m * inner_m_stride + inner_k;
}

template <bool Gated>
__global__ void XLLM_KERNEL_ATTR(kBlockSize)
    preformat_weight_kernel(const int8_t* __restrict__ input,
                            int8_t* __restrict__ output,
                            int64_t experts,
                            int64_t rows,
                            int64_t cols) {
  const int64_t total = experts * rows * cols;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t col = idx % cols;
    const int64_t row = (idx / cols) % rows;
    const int64_t expert = idx / (rows * cols);

    int64_t src_row = flashinfer_shuffle_src_row(row);
    if constexpr (Gated) {
      src_row = gated_interleave_src_row(src_row, rows);
    }
    output[idx] = input[(expert * rows + src_row) * cols + col];
  }
}

template <bool Gated>
__global__ void XLLM_KERNEL_ATTR(kBlockSize)
    preformat_scale_kernel(const uint8_t* __restrict__ input,
                           uint8_t* __restrict__ output,
                           int64_t experts,
                           int64_t rows,
                           int64_t cols) {
  const int64_t total = experts * rows * cols;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t col = idx % cols;
    const int64_t row = (idx / cols) % rows;
    const int64_t expert = idx / (rows * cols);

    int64_t src_row = flashinfer_shuffle_src_row(row);
    if constexpr (Gated) {
      src_row = gated_interleave_src_row(src_row, rows);
    }
    const int64_t dst = expert * rows * cols +
                        scale_128x4_offset(row, col, rows, cols);
    output[dst] = input[(expert * rows + src_row) * cols + col];
  }
}

void check_weight(const torch::Tensor& tensor,
                  const char* name,
                  int64_t rows_divisor) {
  CHECK(tensor.defined()) << "moe_fp4_preformat expects " << name << ".";
  CHECK_EQ(tensor.dim(), 3) << "moe_fp4_preformat expects " << name
                            << " to be 3D.";
  CHECK_EQ(tensor.scalar_type(), torch::kInt8)
      << "moe_fp4_preformat expects " << name << " to be int8.";
  CHECK_EQ(tensor.size(1) % rows_divisor, 0)
      << "moe_fp4_preformat expects " << name << " rows divisible by "
      << rows_divisor << ".";
}

void check_scale(const torch::Tensor& tensor,
                 const torch::Tensor& weight,
                 const char* name) {
  CHECK(tensor.defined()) << "moe_fp4_preformat expects " << name << ".";
  CHECK_EQ(tensor.dim(), 3) << "moe_fp4_preformat expects " << name
                            << " to be 3D.";
  CHECK_EQ(tensor.element_size(), 1)
      << "moe_fp4_preformat expects " << name << " to use one byte scales.";
  CHECK_EQ(tensor.size(0), weight.size(0))
      << "moe_fp4_preformat expert mismatch for " << name << ".";
  CHECK_EQ(tensor.size(1), weight.size(1))
      << "moe_fp4_preformat row mismatch for " << name << ".";
  CHECK_EQ(tensor.size(2) % 4, 0)
      << "moe_fp4_preformat expects " << name
      << " scale columns divisible by 4 for 128x4 layout.";
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
moe_fp4_preformat(const torch::Tensor& w13_packed,
                  const torch::Tensor& w13_scale_fp8,
                  const torch::Tensor& w2_packed,
                  const torch::Tensor& w2_scale_fp8,
                  int64_t epilogue_tile_m) {
  CHECK_EQ(epilogue_tile_m, 128)
      << "moe_fp4_preformat currently supports FlashInfer epilogue tile M=128.";
  check_weight(w13_packed, "w13_packed", 128);
  check_weight(w2_packed, "w2_packed", 128);
  check_scale(w13_scale_fp8, w13_packed, "w13_scale_fp8");
  check_scale(w2_scale_fp8, w2_packed, "w2_scale_fp8");
  CHECK_EQ(w13_packed.size(1) % 2, 0)
      << "moe_fp4_preformat expects w13 rows to be even.";
  CHECK_EQ(w13_packed.device(), w13_scale_fp8.device())
      << "moe_fp4_preformat expects w13 weight/scale on the same device.";
  CHECK_EQ(w13_packed.device(), w2_packed.device())
      << "moe_fp4_preformat expects w13/w2 on the same device.";
  CHECK_EQ(w2_packed.device(), w2_scale_fp8.device())
      << "moe_fp4_preformat expects w2 weight/scale on the same device.";

  auto w13 = w13_packed.contiguous();
  auto w13_scale = w13_scale_fp8.contiguous().view(torch::kUInt8).contiguous();
  auto w2 = w2_packed.contiguous();
  auto w2_scale = w2_scale_fp8.contiguous().view(torch::kUInt8).contiguous();

  auto w13_out = torch::empty_like(w13);
  auto w2_out = torch::empty_like(w2);
  auto w13_scale_out = torch::empty_like(w13_scale);
  auto w2_scale_out = torch::empty_like(w2_scale);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(w13));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const auto launch_weight = [&](auto kernel, const torch::Tensor& in,
                                 torch::Tensor& out) {
    const int64_t total = in.numel();
    const int64_t blocks = (total + kBlockSize - 1) / kBlockSize;
    kernel<<<static_cast<unsigned int>(blocks), kBlockSize, 0, stream>>>(
        in.data_ptr<int8_t>(),
        out.data_ptr<int8_t>(),
        in.size(0),
        in.size(1),
        in.size(2));
  };
  const auto launch_scale = [&](auto kernel, const torch::Tensor& in,
                                torch::Tensor& out) {
    const int64_t total = in.numel();
    const int64_t blocks = (total + kBlockSize - 1) / kBlockSize;
    kernel<<<static_cast<unsigned int>(blocks), kBlockSize, 0, stream>>>(
        in.data_ptr<uint8_t>(),
        out.data_ptr<uint8_t>(),
        in.size(0),
        in.size(1),
        in.size(2));
  };

  launch_weight(preformat_weight_kernel<true>, w13, w13_out);
  launch_weight(preformat_weight_kernel<false>, w2, w2_out);
  launch_scale(preformat_scale_kernel<true>, w13_scale, w13_scale_out);
  launch_scale(preformat_scale_kernel<false>, w2_scale, w2_scale_out);

  return {w13_out, w13_scale_out, w2_out, w2_scale_out};
}

}  // namespace xllm::kernel::cuda
