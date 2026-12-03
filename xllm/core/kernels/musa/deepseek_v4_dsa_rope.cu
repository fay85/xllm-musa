#include <glog/logging.h>
/* Copyright 2026 The xLLM Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://github.com/jd-opensource/xllm/blob/main/LICENSE
 */

#include <ATen/Dispatch.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstdlib>
#include <limits>

#include "core/kernels/musa/deepseek_v4_dsa_rope.h"
#include "core/kernels/musa/musa_fp8_quant_utils.cuh"
#include "core/kernels/musa/musa_kernel_utils.h"
#include "core/kernels/musa/musa_ops_api.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace xllm::kernel::musa {
namespace {

constexpr int kRopeBlockSize = 256;

template <typename scalar_t>
__global__ void __launch_bounds__(kRopeBlockSize)
    deepseek_v4_partial_rope_kernel(const scalar_t* __restrict__ input,
                                    const scalar_t* __restrict__ cos,
                                    const scalar_t* __restrict__ sin,
                                    scalar_t* __restrict__ output,
                                    int64_t rows,
                                    int64_t heads,
                                    int64_t hidden_dim,
                                    int64_t rope_start_dim,
                                    int64_t rope_head_dim,
                                    int64_t cos_stride,
                                    bool inverse) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }

  const int64_t token = row / heads;
  const scalar_t* input_row = input + row * hidden_dim;
  scalar_t* output_row = output + row * hidden_dim;
  const scalar_t* cos_row = cos + token * cos_stride;
  const scalar_t* sin_row = sin + token * cos_stride;

  // One thread owns each non-rotary element and each rotary pair. This
  // avoids races while writing the even/odd pair and keeps the whole output
  // in one contiguous allocation.
  for (int64_t col = threadIdx.x; col < hidden_dim; col += blockDim.x) {
    if (col < rope_start_dim || col >= rope_start_dim + rope_head_dim) {
      output_row[col] = input_row[col];
      continue;
    }
    const int64_t local = col - rope_start_dim;
    if ((local & 1) != 0) {
      continue;
    }
    const int64_t odd_col = col + 1;
    const int64_t pair_offset = local;
    const float x = static_cast<float>(input_row[col]);
    const float y = static_cast<float>(input_row[odd_col]);
    const float c = static_cast<float>(cos_row[pair_offset]);
    const float s = inverse ? -static_cast<float>(sin_row[pair_offset])
                            : static_cast<float>(sin_row[pair_offset]);
    output_row[col] = static_cast<scalar_t>(x * c - y * s);
    output_row[odd_col] = static_cast<scalar_t>(y * c + x * s);
  }
}

constexpr int kInplaceWarpSize = 32;
constexpr int kInplaceWarpsPerBlock = 8;

template <typename scalar_t>
__global__ void __launch_bounds__(kInplaceWarpsPerBlock * kInplaceWarpSize)
    deepseek_v4_partial_rope_inplace_64_kernel(
        scalar_t* __restrict__ data,
        const scalar_t* __restrict__ cos,
        const scalar_t* __restrict__ sin,
        int64_t rows,
        int64_t heads,
        int64_t hidden_dim,
        int64_t rope_start_dim,
        int64_t cos_stride,
        bool inverse) {
  const int32_t warp = threadIdx.x / kInplaceWarpSize;
  const int32_t lane = threadIdx.x % kInplaceWarpSize;
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * kInplaceWarpsPerBlock + warp;
  if (row >= rows) {
    return;
  }
  const int64_t token = row / heads;
  const int64_t pair_offset = static_cast<int64_t>(lane) * 2;
  const int64_t col = rope_start_dim + pair_offset;
  scalar_t* row_ptr = data + row * hidden_dim;
  const scalar_t* cos_row = cos + token * cos_stride;
  const scalar_t* sin_row = sin + token * cos_stride;

  const float x = static_cast<float>(row_ptr[col]);
  const float y = static_cast<float>(row_ptr[col + 1]);
  const float c = static_cast<float>(cos_row[pair_offset]);
  const float s = inverse ? -static_cast<float>(sin_row[pair_offset])
                          : static_cast<float>(sin_row[pair_offset]);
  row_ptr[col] = static_cast<scalar_t>(x * c - y * s);
  row_ptr[col + 1] = static_cast<scalar_t>(y * c + x * s);
}

template <typename scalar_t>
__global__ void __launch_bounds__(kRopeBlockSize)
    deepseek_v4_partial_rope_inplace_generic_kernel(
        scalar_t* __restrict__ data,
        const scalar_t* __restrict__ cos,
        const scalar_t* __restrict__ sin,
        int64_t rows,
        int64_t heads,
        int64_t hidden_dim,
        int64_t rope_start_dim,
        int64_t pairs,
        int64_t cos_stride,
        bool inverse) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int64_t token = row / heads;
  scalar_t* row_ptr = data + row * hidden_dim;
  const scalar_t* cos_row = cos + token * cos_stride;
  const scalar_t* sin_row = sin + token * cos_stride;

  for (int64_t p = threadIdx.x; p < pairs; p += blockDim.x) {
    const int64_t pair_offset = p * 2;
    const int64_t col = rope_start_dim + pair_offset;
    const float x = static_cast<float>(row_ptr[col]);
    const float y = static_cast<float>(row_ptr[col + 1]);
    const float c = static_cast<float>(cos_row[pair_offset]);
    const float s = inverse ? -static_cast<float>(sin_row[pair_offset])
                            : static_cast<float>(sin_row[pair_offset]);
    row_ptr[col] = static_cast<scalar_t>(x * c - y * s);
    row_ptr[col + 1] = static_cast<scalar_t>(y * c + x * s);
  }
}

template <typename scalar_t>
void launch_deepseek_v4_partial_rope_inplace(torch::Tensor& input,
                                             const torch::Tensor& cos,
                                             const torch::Tensor& sin,
                                             int64_t rows,
                                             int64_t heads,
                                             int64_t hidden_dim,
                                             int64_t rope_start_dim,
                                             int64_t rope_head_dim,
                                             int64_t cos_stride,
                                             bool inverse) {
  const musaStream_t stream = current_musa_stream(input.device());
  if (rope_head_dim == 64) {
    const int64_t grid =
        (rows + kInplaceWarpsPerBlock - 1) / kInplaceWarpsPerBlock;
    deepseek_v4_partial_rope_inplace_64_kernel<scalar_t>
        <<<static_cast<unsigned int>(grid),
           kInplaceWarpsPerBlock * kInplaceWarpSize,
           0,
           stream>>>(input.data_ptr<scalar_t>(),
                     cos.data_ptr<scalar_t>(),
                     sin.data_ptr<scalar_t>(),
                     rows,
                     heads,
                     hidden_dim,
                     rope_start_dim,
                     cos_stride,
                     inverse);
    return;
  }
  const int64_t pairs = rope_head_dim / 2;
  const int block =
      static_cast<int>(pairs < kRopeBlockSize ? pairs : kRopeBlockSize);
  deepseek_v4_partial_rope_inplace_generic_kernel<scalar_t>
      <<<static_cast<unsigned int>(rows), block, 0, stream>>>(
          input.data_ptr<scalar_t>(),
          cos.data_ptr<scalar_t>(),
          sin.data_ptr<scalar_t>(),
          rows,
          heads,
          hidden_dim,
          rope_start_dim,
          pairs,
          cos_stride,
          inverse);
}

template <typename scalar_t>
void launch_deepseek_v4_partial_rope(const torch::Tensor& input,
                                     const torch::Tensor& cos,
                                     const torch::Tensor& sin,
                                     int64_t rows,
                                     int64_t heads,
                                     int64_t hidden_dim,
                                     int64_t rope_start_dim,
                                     int64_t rope_head_dim,
                                     int64_t cos_stride,
                                     bool inverse,
                                     torch::Tensor& output) {
  deepseek_v4_partial_rope_kernel<scalar_t>
      <<<static_cast<unsigned int>(rows),
         kRopeBlockSize,
         0,
         current_musa_stream(input.device())>>>(input.data_ptr<scalar_t>(),
                                                cos.data_ptr<scalar_t>(),
                                                sin.data_ptr<scalar_t>(),
                                                output.data_ptr<scalar_t>(),
                                                rows,
                                                heads,
                                                hidden_dim,
                                                rope_start_dim,
                                                rope_head_dim,
                                                cos_stride,
                                                inverse);
}

}  // namespace

bool deepseek_v4_partial_rope(const torch::Tensor& input,
                              const torch::Tensor& cos,
                              const torch::Tensor& sin,
                              int64_t rope_start_dim,
                              int64_t rope_head_dim,
                              bool inverse,
                              torch::Tensor& output) {
  if (!input.defined() || !cos.defined() || !sin.defined() ||
      input.device().is_cpu() || input.dim() < 2 || input.dim() > 3 ||
      !input.is_contiguous() || !cos.is_contiguous() || !sin.is_contiguous() ||
      input.scalar_type() != cos.scalar_type() ||
      input.scalar_type() != sin.scalar_type() || cos.dim() != 2 ||
      sin.dim() != 2 || cos.sizes() != sin.sizes() || rope_start_dim < 0 ||
      rope_head_dim <= 0 || (rope_head_dim & 1) != 0 ||
      input.size(-1) < rope_start_dim + rope_head_dim ||
      cos.size(0) != input.size(0) || sin.size(0) != input.size(0) ||
      cos.size(1) < rope_head_dim || sin.size(1) < rope_head_dim ||
      input.device() != cos.device() || input.device() != sin.device()) {
    return false;
  }

  const int64_t tokens = input.size(0);
  const int64_t hidden_dim = input.size(-1);
  const int64_t heads = input.dim() == 3 ? input.size(1) : 1;
  const int64_t rows = tokens * heads;
  if (rows <= 0 || rows > std::numeric_limits<unsigned int>::max()) {
    return false;
  }

  const XLLMOptionalDeviceGuard device_guard(at::device_of(input));
  // Whole-graph decode cannot allocate while the stream is capturing.  Let
  // callers provide stable storage, while preserving the original allocating
  // behavior for all existing call sites.
  if (!output.defined() || output.sizes() != input.sizes() ||
      output.scalar_type() != input.scalar_type() ||
      output.device() != input.device() || !output.is_contiguous()) {
    output = torch::empty(input.sizes(), input.options());
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half,
                                  at::ScalarType::BFloat16,
                                  input.scalar_type(),
                                  "deepseek_v4_partial_rope",
                                  [&] {
                                    launch_deepseek_v4_partial_rope<scalar_t>(
                                        input,
                                        cos,
                                        sin,
                                        rows,
                                        heads,
                                        hidden_dim,
                                        rope_start_dim,
                                        rope_head_dim,
                                        cos.size(1),
                                        inverse,
                                        output);
                                  });
  check_musa_kernel_launch("deepseek_v4_partial_rope");
  return true;
}

bool deepseek_v4_partial_rope_inplace(torch::Tensor& input,
                                      const torch::Tensor& cos,
                                      const torch::Tensor& sin,
                                      int64_t rope_start_dim,
                                      int64_t rope_head_dim,
                                      bool inverse) {
  if (!input.defined() || !cos.defined() || !sin.defined() ||
      input.device().is_cpu() || input.dim() < 2 || input.dim() > 3 ||
      !input.is_contiguous() || !cos.is_contiguous() || !sin.is_contiguous() ||
      input.scalar_type() != cos.scalar_type() ||
      input.scalar_type() != sin.scalar_type() || cos.dim() != 2 ||
      sin.dim() != 2 || cos.sizes() != sin.sizes() || rope_start_dim < 0 ||
      rope_head_dim <= 0 || (rope_head_dim & 1) != 0 ||
      input.size(-1) < rope_start_dim + rope_head_dim ||
      cos.size(0) != input.size(0) || sin.size(0) != input.size(0) ||
      cos.size(1) < rope_head_dim || sin.size(1) < rope_head_dim ||
      input.device() != cos.device() || input.device() != sin.device()) {
    return false;
  }

  const int64_t tokens = input.size(0);
  const int64_t hidden_dim = input.size(-1);
  const int64_t heads = input.dim() == 3 ? input.size(1) : 1;
  const int64_t rows = tokens * heads;
  if (rows == 0) {
    return true;
  }
  if (rows < 0 || rows > std::numeric_limits<unsigned int>::max()) {
    return false;
  }

  const XLLMOptionalDeviceGuard device_guard(at::device_of(input));
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      input.scalar_type(),
      "deepseek_v4_partial_rope_inplace",
      [&] {
        launch_deepseek_v4_partial_rope_inplace<scalar_t>(input,
                                                          cos,
                                                          sin,
                                                          rows,
                                                          heads,
                                                          hidden_dim,
                                                          rope_start_dim,
                                                          rope_head_dim,
                                                          cos.size(1),
                                                          inverse);
      });
  check_musa_kernel_launch("deepseek_v4_partial_rope_inplace");
  return true;
}

}  // namespace xllm::kernel::musa

namespace xllm::kernel::musa {
namespace {

template <typename Position, int32_t BlockSize>
__global__ void __launch_bounds__(BlockSize)
    deepseek_v41_rope_table_kernel(const torch::BFloat16* __restrict__ input,
                                   const Position* __restrict__ positions,
                                   const float* __restrict__ table,
                                   torch::BFloat16* __restrict__ output,
                                   int64_t heads,
                                   int64_t hidden,
                                   int64_t rotary,
                                   int64_t table_rows,
                                   bool inverse) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t token = row / heads;
  const int64_t position = static_cast<int64_t>(positions[token]);
  CUDA_KERNEL_ASSERT(position >= 0 && position < table_rows);
  const int64_t start = hidden - rotary;
  const float* values = table + position * rotary;
  const torch::BFloat16* input_row = input + row * hidden;
  torch::BFloat16* output_row = output + row * hidden;
  for (int64_t column = threadIdx.x; column < hidden; column += BlockSize) {
    if (column < start) {
      output_row[column] = input_row[column];
      continue;
    }
    const int64_t local = column - start;
    if ((local & 1) != 0) {
      continue;
    }
    const int64_t pair = local / 2;
    const float x = static_cast<float>(input_row[column]);
    const float y = static_cast<float>(input_row[column + 1]);
    const float c = values[pair];
    const float s =
        inverse ? -values[rotary / 2 + pair] : values[rotary / 2 + pair];
    // Preserve the existing FP32 pair arithmetic and final BF16 conversion.
    output_row[column] = static_cast<torch::BFloat16>(x * c - y * s);
    output_row[column + 1] = static_cast<torch::BFloat16>(y * c + x * s);
  }
}

template <typename Position, int32_t BlockSize>
void launch_deepseek_v41_rope_table(const torch::Tensor& input,
                                    const torch::Tensor& positions,
                                    const torch::Tensor& table,
                                    bool inverse,
                                    torch::Tensor& output) {
  const int64_t heads = input.dim() == 3 ? input.size(1) : 1;
  deepseek_v41_rope_table_kernel<Position, BlockSize>
      <<<static_cast<unsigned int>(input.size(0) * heads),
         BlockSize,
         0,
         current_musa_stream(input.device())>>>(
          input.data_ptr<torch::BFloat16>(),
          positions.data_ptr<Position>(),
          table.data_ptr<float>(),
          output.data_ptr<torch::BFloat16>(),
          heads,
          input.size(-1),
          table.size(1),
          table.size(0),
          inverse);
}

}  // namespace

torch::Tensor deepseek_v41_rope_table(const torch::Tensor& input,
                                      const torch::Tensor& positions,
                                      const torch::Tensor& table,
                                      bool inverse) {
  CHECK(input.defined() && positions.defined() && table.defined());
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK(input.dim() == 2 || input.dim() == 3);
  CHECK(input.is_contiguous() && positions.is_contiguous() &&
        table.is_contiguous());
  CHECK_EQ(positions.device(), input.device());
  CHECK_EQ(table.device(), input.device());
  CHECK_EQ(positions.dim(), 1);
  CHECK_EQ(positions.numel(), input.size(0));
  CHECK(positions.scalar_type() == torch::kInt32 ||
        positions.scalar_type() == torch::kInt64);
  CHECK_EQ(table.scalar_type(), torch::kFloat32);
  CHECK_EQ(table.dim(), 2);
  CHECK_GT(table.size(0), 0);
  CHECK_GT(table.size(1), 0);
  CHECK_EQ(table.size(1) % 2, 0);
  CHECK_LE(table.size(1), input.size(-1));
  torch::DeviceGuard guard(input.device());
  torch::Tensor output = torch::empty_like(input);
  if (input.numel() == 0) {
    return output;
  }
  const int64_t heads = input.dim() == 3 ? input.size(1) : 1;
  CHECK_GT(heads, 0);
  CHECK_LE(input.size(0) * heads, std::numeric_limits<unsigned int>::max());
  if (positions.scalar_type() == torch::kInt64) {
    launch_deepseek_v41_rope_table<int64_t, 256>(
        input, positions, table, inverse, output);
  } else {
    launch_deepseek_v41_rope_table<int32_t, 256>(
        input, positions, table, inverse, output);
  }
  check_musa_kernel_launch("deepseek_v41_rope_table");
  return output;
}

}  // namespace xllm::kernel::musa

namespace xllm::kernel::musa {
namespace {

template <typename Position>
__global__ void __launch_bounds__(256) deepseek_v41_rope_table_qdq_kernel(
    const torch::BFloat16* __restrict__ input,
    const Position* __restrict__ positions,
    const float* __restrict__ table,
    torch::BFloat16* __restrict__ output,
    int64_t heads,
    int64_t rotary,
    int64_t table_rows,
    bool inverse) {
  constexpr int32_t kHidden = 512;
  __shared__ torch::BFloat16 intermediate[kHidden];
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t position = static_cast<int64_t>(positions[row / heads]);
  CUDA_KERNEL_ASSERT(position >= 0 && position < table_rows);
  const int64_t start = kHidden - rotary;
  const float* values = table + position * rotary;
  const torch::BFloat16* input_row = input + row * kHidden;
  for (int64_t column = threadIdx.x; column < kHidden; column += 256) {
    if (column < start) {
      intermediate[column] = input_row[column];
      continue;
    }
    const int64_t local = column - start;
    if ((local & 1) != 0) {
      continue;
    }
    const int64_t pair = local / 2;
    const float x = static_cast<float>(input_row[column]);
    const float y = static_cast<float>(input_row[column + 1]);
    const float c = values[pair];
    const float s =
        inverse ? -values[rotary / 2 + pair] : values[rotary / 2 + pair];
    intermediate[column] = static_cast<torch::BFloat16>(x * c - y * s);
    intermediate[column + 1] = static_cast<torch::BFloat16>(y * c + x * s);
  }
  __syncthreads();
  for (int32_t column = threadIdx.x; column < kHidden; column += 256) {
    const float value = static_cast<float>(intermediate[column]);
    float maximum = fabsf(value);
#pragma unroll
    for (int32_t delta = 16; delta > 0; delta /= 2) {
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta));
    }
    const float raw_scale = fmaxf(maximum, 1.0e-4f) * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(raw_scale);
    const int32_t exponent = static_cast<int32_t>((bits >> 23) & 255u) - 127 +
                             ((bits & 0x7fffffu) != 0);
    const float scale = ldexpf(1.0f, exponent);
    const float clamped = fminf(448.0f, fmaxf(-448.0f, value / scale));
    const torch::Float8_e4m3fn quantized = static_cast<torch::Float8_e4m3fn>(clamped);
    output[row * kHidden + column] =
        static_cast<torch::BFloat16>(static_cast<float>(quantized) * scale);
  }
}

// Each warp keeps its 32-element quantization group in registers.
// Tile ownership and the block32 scale computation match the original kernel.
template <typename Position>
__global__ void __launch_bounds__(256) deepseek_v41_output_rope_warp_kernel(
    const torch::BFloat16* __restrict__ input,
    const Position* __restrict__ positions,
    const float* __restrict__ table,
    torch::BFloat16* __restrict__ output,
    int64_t table_rows) {
  constexpr int32_t kHidden = 512;
  constexpr int32_t kHeads = 64;
  constexpr int32_t kRotary = 64;
  constexpr int32_t kThreads = 256;
  constexpr uint32_t kFullWarp = 0xffffffffu;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t position = static_cast<int64_t>(positions[row / kHeads]);
  CUDA_KERNEL_ASSERT(position >= 0 && position < table_rows);
  const float* values = table + position * kRotary;
  const torch::BFloat16* input_row = input + row * kHidden;
  torch::BFloat16* output_row = output + row * kHidden;
  const int32_t lane = threadIdx.x % 32;
#pragma unroll
  for (int32_t column = threadIdx.x; column < kHidden; column += kThreads) {
    float value = static_cast<float>(input_row[column]);
    if (column >= kHidden - kRotary) {
      const float neighbor = __shfl_xor_sync(kFullWarp, value, 1);
      const bool odd = (lane & 1) != 0;
      float rotated_even = 0.0f;
      float rotated_odd = 0.0f;
      if (!odd) {
        const int32_t pair = (column - (kHidden - kRotary)) / 2;
        const float x = value;
        const float y = neighbor;
        const float c = values[pair];
        const float s = -values[kRotary / 2 + pair];
        const auto even_value = static_cast<torch::BFloat16>(x * c - y * s);
        const auto odd_value = static_cast<torch::BFloat16>(y * c + x * s);
        rotated_even = static_cast<float>(even_value);
        rotated_odd = static_cast<float>(odd_value);
      }
      const float odd_from_even = __shfl_xor_sync(kFullWarp, rotated_odd, 1);
      value = odd ? odd_from_even : rotated_even;
    }
    float maximum = fabsf(value);
#pragma unroll
    for (int32_t delta = 16; delta > 0; delta /= 2) {
      maximum = fmaxf(maximum, __shfl_xor_sync(kFullWarp, maximum, delta));
    }
    const float raw_scale = fmaxf(maximum, 1.0e-4f) * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(raw_scale);
    const int32_t exponent = static_cast<int32_t>((bits >> 23) & 255u) - 127 +
                             ((bits & 0x7fffffu) != 0);
    const float scale = ldexpf(1.0f, exponent);
    const torch::Float8_e4m3fn quantized =
        scaled_fp8_conversion<false, torch::Float8_e4m3fn>(value, scale);
    output_row[column] =
        static_cast<torch::BFloat16>(static_cast<float>(quantized) * scale);
  }
}

// Vectorized variant of the warp-local output rope: identical per-element
// arithmetic, identical 32-column quantization groups and identical bf16
// round-trips (bit-exact by construction), but each lane moves 16 columns
// through two 16-byte vector loads/stores instead of one 2-byte scalar
// access per column, and the group maximum is a per-lane register maximum
// plus one partner shuffle instead of five shuffles per element. Eight
// rows (one warp each) share a 256-thread block.
template <typename Position>
__global__ void __launch_bounds__(256) deepseek_v41_output_rope_vec8_kernel(
    const torch::BFloat16* __restrict__ input,
    const Position* __restrict__ positions,
    const float* __restrict__ table,
    torch::BFloat16* __restrict__ output,
    int64_t table_rows) {
  constexpr int32_t kHidden = 512;
  constexpr int32_t kHeads = 64;
  constexpr int32_t kRotary = 64;
  constexpr uint32_t kFullWarp = 0xffffffffu;
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int32_t lane = threadIdx.x & 31;
  const int64_t position = static_cast<int64_t>(positions[row / kHeads]);
  CUDA_KERNEL_ASSERT(position >= 0 && position < table_rows);
  const float* values = table + position * kRotary;
  const torch::BFloat16* input_row = input + row * kHidden;
  torch::BFloat16* output_row = output + row * kHidden;
  const bool rotary_lane = lane >= (kHidden - kRotary) / 16;
  const int32_t rotary_pair_base =
      rotary_lane ? (lane * 16 - (kHidden - kRotary)) / 2 : 0;
  float vals[16];
  {
    torch::BFloat16 elems[16];
    const uint4* src = reinterpret_cast<const uint4*>(input_row + lane * 16);
    uint4 raw0 = src[0];
    uint4 raw1 = src[1];
    memcpy(elems, &raw0, sizeof(uint4));
    memcpy(elems + 8, &raw1, sizeof(uint4));
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      vals[i] = static_cast<float>(elems[i]);
    }
  }
  if (rotary_lane) {
#pragma unroll
    for (int32_t i = 0; i < 16; i += 2) {
      const int32_t pair = rotary_pair_base + (i >> 1);
      const float x = vals[i];
      const float y = vals[i + 1];
      const float c = values[pair];
      const float s = -values[kRotary / 2 + pair];
      const auto even_value = static_cast<torch::BFloat16>(x * c - y * s);
      const auto odd_value = static_cast<torch::BFloat16>(y * c + x * s);
      vals[i] = static_cast<float>(even_value);
      vals[i + 1] = static_cast<float>(odd_value);
    }
  }
  float maximum = fabsf(vals[0]);
#pragma unroll
  for (int32_t i = 1; i < 16; ++i) {
    maximum = fmaxf(maximum, fabsf(vals[i]));
  }
  maximum = fmaxf(maximum, __shfl_xor_sync(kFullWarp, maximum, 1));
  const float raw_scale = fmaxf(maximum, 1.0e-4f) * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(raw_scale);
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 255u) - 127 +
                           ((bits & 0x7fffffu) != 0);
  const float scale = ldexpf(1.0f, exponent);
  torch::BFloat16 out_elems[16];
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) {
    const torch::Float8_e4m3fn quantized =
        scaled_fp8_conversion<false, torch::Float8_e4m3fn>(vals[i], scale);
    out_elems[i] =
        static_cast<torch::BFloat16>(static_cast<float>(quantized) * scale);
  }
  uint4 out0;
  uint4 out1;
  memcpy(&out0, out_elems, sizeof(uint4));
  memcpy(&out1, out_elems + 8, sizeof(uint4));
  uint4* dst = reinterpret_cast<uint4*>(output_row + lane * 16);
  dst[0] = out0;
  dst[1] = out1;
}

// Round-to-nearest-even BF16 conversion through the MUSA hardware
// intrinsic.  c10's software converter implements the identical RNE rule
// (and the same canonical NaN encoding), so the resulting bits match for
// every finite, infinite and NaN input.
__device__ __forceinline__ torch::BFloat16 rope_bf16_rn(float value) {
  return torch::BFloat16(__bfloat16_as_ushort(__float2bfloat16_rn(value)),
                         torch::BFloat16::from_bits());
}

// Round 40 (hardware-conversion variant of the vec8 rope): the memory
// geometry, the 32-column quantization groups, the shuffle-reduced group
// maximum and the per-element arithmetic chain (same FP32 divide, same
// clamp, same E4M3 round-trip, same BF16 roundings) are identical to
// deepseek_v41_output_rope_vec8_kernel and, for the forward direction, to
// deepseek_v41_rope_table_qdq_kernel.  Only the conversion instructions
// differ: fp8 -> half -> float goes through the MUSA hardware converters
// (both steps are exact, so the value is bit-identical to c10's software
// fp8 -> float path), and float -> BF16 uses __float2bfloat16_rn.  The
// <1, false> instantiation also covers the per-token context-key rope
// (heads == 1), which previously always ran the one-row-per-block smem
// kernel.
//
// The quantization step replicates each baseline's exact chain
// (kSoftwareQuant): the output rope's warp/vec8 baseline quantizes through
// scaled_fp8_conversion (hardware __musa_cvt_float_to_fp8, clamp nested as
// fmaxf(-max, fminf(v, max))), while the key rope's smem baseline uses the
// literal fminf(448, fmaxf(-448, v / scale)) clamp and the c10 software
// f32 -> E4M3 constructor.  The two forms even differ on NaN inputs
// (software chain clamps to -448, hardware chain to +448), so each
// instantiation must keep its own baseline's form exactly.
template <typename Position, int32_t kHeadsT, bool kInverseT,
          bool kSoftwareQuant>
__global__ void __launch_bounds__(256) deepseek_v41_output_rope_vec8v2_kernel(
    const torch::BFloat16* __restrict__ input,
    const Position* __restrict__ positions,
    const float* __restrict__ table,
    torch::BFloat16* __restrict__ output,
    int64_t table_rows,
    int64_t total_rows) {
  constexpr int32_t kHidden = 512;
  constexpr int32_t kRotary = 64;
  constexpr uint32_t kFullWarp = 0xffffffffu;
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (row >= total_rows) {
    return;
  }
  const int32_t lane = threadIdx.x & 31;
  const int64_t position = static_cast<int64_t>(positions[row / kHeadsT]);
  CUDA_KERNEL_ASSERT(position >= 0 && position < table_rows);
  const float* values = table + position * kRotary;
  const torch::BFloat16* input_row = input + row * kHidden;
  torch::BFloat16* output_row = output + row * kHidden;
  const bool rotary_lane = lane >= (kHidden - kRotary) / 16;
  const int32_t rotary_pair_base =
      rotary_lane ? (lane * 16 - (kHidden - kRotary)) / 2 : 0;
  float vals[16];
  {
    torch::BFloat16 elems[16];
    const uint4* src = reinterpret_cast<const uint4*>(input_row + lane * 16);
    uint4 raw0 = src[0];
    uint4 raw1 = src[1];
    memcpy(elems, &raw0, sizeof(uint4));
    memcpy(elems + 8, &raw1, sizeof(uint4));
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      vals[i] = static_cast<float>(elems[i]);
    }
  }
  if (rotary_lane) {
#pragma unroll
    for (int32_t i = 0; i < 16; i += 2) {
      const int32_t pair = rotary_pair_base + (i >> 1);
      const float x = vals[i];
      const float y = vals[i + 1];
      const float c = values[pair];
      const float s = kInverseT ? -values[kRotary / 2 + pair]
                                : values[kRotary / 2 + pair];
      const torch::BFloat16 even_value = rope_bf16_rn(x * c - y * s);
      const torch::BFloat16 odd_value = rope_bf16_rn(y * c + x * s);
      vals[i] = static_cast<float>(even_value);
      vals[i + 1] = static_cast<float>(odd_value);
    }
  }
  float maximum = fabsf(vals[0]);
#pragma unroll
  for (int32_t i = 1; i < 16; ++i) {
    maximum = fmaxf(maximum, fabsf(vals[i]));
  }
  maximum = fmaxf(maximum, __shfl_xor_sync(kFullWarp, maximum, 1));
  const float raw_scale = fmaxf(maximum, 1.0e-4f) * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(raw_scale);
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 255u) - 127 +
                           ((bits & 0x7fffffu) != 0);
  const float scale = ldexpf(1.0f, exponent);
  torch::BFloat16 out_elems[16];
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) {
    torch::Float8_e4m3fn quantized;
    if constexpr (kSoftwareQuant) {
      // Verbatim smem-kernel chain: literal clamp + c10 software f32->E4M3.
      const float clamped =
          fminf(448.0f, fmaxf(-448.0f, vals[i] / scale));
      quantized = static_cast<torch::Float8_e4m3fn>(clamped);
    } else {
      // Warp/vec8 baseline chain: hardware converter via
      // scaled_fp8_conversion.
      quantized =
          scaled_fp8_conversion<false, torch::Float8_e4m3fn>(vals[i], scale);
    }
    // fp8 -> half -> float through hardware is exact for every E4M3FN bit
    // pattern (all values are representable in FP16/FP32), so it is
    // bit-identical to both baselines' software fp8 -> float path.
    const __half_raw dequant_raw =
        __musa_cvt_fp8_to_halfraw(quantized.x, __MT_E4M3);
    const float dequantized =
        __half2float(*reinterpret_cast<const __half*>(&dequant_raw));
    out_elems[i] = rope_bf16_rn(dequantized * scale);
  }
  uint4 out0;
  uint4 out1;
  memcpy(&out0, out_elems, sizeof(uint4));
  memcpy(&out1, out_elems + 8, sizeof(uint4));
  uint4* dst = reinterpret_cast<uint4*>(output_row + lane * 16);
  dst[0] = out0;
  dst[1] = out1;
}

template <typename Position>
void launch_deepseek_v41_rope_table_qdq(const torch::Tensor& input,
                                        const torch::Tensor& positions,
                                        const torch::Tensor& table,
                                        bool inverse,
                                        torch::Tensor& output) {
  const int64_t heads = input.dim() == 3 ? input.size(1) : 1;
  static const bool warp_local = []() {
    const char* env = std::getenv("XLLM_DSV41_PREFILL_OUTPUT_ROPE_WARP_LOCAL");
    if (env == nullptr) return true;
    return !(env[0] == '0' && env[1] == '\0');
  }();
  static const bool vec8 = []() {
    const char* env = std::getenv("XLLM_DSV41_PREFILL_OUTPUT_ROPE_VEC8");
    if (env == nullptr) return true;
    return !(env[0] == '0' && env[1] == '\0');
  }();
  static const bool vec8_v2 = []() {
    const char* env = std::getenv("XLLM_DSV41_PREFILL_OUTPUT_ROPE_V2");
    if (env == nullptr) return true;
    return !(env[0] == '0' && env[1] == '\0');
  }();
  static const bool key_vec8 = []() {
    const char* env = std::getenv("XLLM_DSV41_KEY_ROPE_VEC8");
    if (env == nullptr) return true;
    return !(env[0] == '0' && env[1] == '\0');
  }();
  const bool vec8_aligned =
      (reinterpret_cast<uintptr_t>(input.data_ptr()) & 0xF) == 0 &&
      (reinterpret_cast<uintptr_t>(output.data_ptr()) & 0xF) == 0;
  if (inverse && heads == 64 && table.size(1) == 64 && input.size(0) >= 6 &&
      input.size(0) <= 16384) {
    if (vec8 && vec8_aligned && vec8_v2) {
      deepseek_v41_output_rope_vec8v2_kernel<Position, 64, true, false>
          <<<static_cast<uint32_t>((input.size(0) * heads + 7) / 8),
             256,
             0,
             current_musa_stream(input.device())>>>(
              input.data_ptr<torch::BFloat16>(),
              positions.data_ptr<Position>(),
              table.data_ptr<float>(),
              output.data_ptr<torch::BFloat16>(),
              table.size(0),
              input.size(0) * heads);
      LOG_FIRST_N(INFO, 4) << "V41_PREFILL_OUTPUT_ROPE_VEC8_V2 rows="
                           << input.size(0) << " heads=" << heads;
      return;
    }
    if (vec8 && vec8_aligned) {
      deepseek_v41_output_rope_vec8_kernel<Position>
          <<<static_cast<uint32_t>(input.size(0) * heads / 8),
             256,
             0,
             current_musa_stream(input.device())>>>(
              input.data_ptr<torch::BFloat16>(),
              positions.data_ptr<Position>(),
              table.data_ptr<float>(),
              output.data_ptr<torch::BFloat16>(),
              table.size(0));
      LOG_FIRST_N(INFO, 4) << "V41_PREFILL_OUTPUT_ROPE_VEC8 rows="
                           << input.size(0) << " heads=" << heads;
      return;
    }
    if (warp_local) {
      deepseek_v41_output_rope_warp_kernel<Position>
          <<<static_cast<uint32_t>(input.size(0) * heads),
             256,
             0,
             current_musa_stream(input.device())>>>(
              input.data_ptr<torch::BFloat16>(),
              positions.data_ptr<Position>(),
              table.data_ptr<float>(),
              output.data_ptr<torch::BFloat16>(),
              table.size(0));
      LOG_FIRST_N(INFO, 4) << "V41_PREFILL_OUTPUT_ROPE_WARP_LOCAL rows="
                           << input.size(0) << " heads=" << heads;
      return;
    }
  }
  if (!inverse && heads == 1 && table.size(1) == 64 && input.size(0) >= 6 &&
      input.size(0) <= 16384 && key_vec8 && vec8_aligned) {
    deepseek_v41_output_rope_vec8v2_kernel<Position, 1, false, true>
        <<<static_cast<uint32_t>((input.size(0) * heads + 7) / 8),
           256,
           0,
           current_musa_stream(input.device())>>>(
            input.data_ptr<torch::BFloat16>(),
            positions.data_ptr<Position>(),
            table.data_ptr<float>(),
            output.data_ptr<torch::BFloat16>(),
            table.size(0),
            input.size(0) * heads);
    LOG_FIRST_N(INFO, 4) << "V41_KEY_ROPE_VEC8_V2 rows=" << input.size(0);
    return;
  }
  deepseek_v41_rope_table_qdq_kernel<Position>
      <<<static_cast<uint32_t>(input.size(0) * heads),
         256,
         0,
         current_musa_stream(input.device())>>>(
          input.data_ptr<torch::BFloat16>(),
          positions.data_ptr<Position>(),
          table.data_ptr<float>(),
          output.data_ptr<torch::BFloat16>(),
          heads,
          table.size(1),
          table.size(0),
          inverse);
}

}  // namespace

torch::Tensor deepseek_v41_rope_table_qdq(const torch::Tensor& input,
                                          const torch::Tensor& positions,
                                          const torch::Tensor& table,
                                          bool inverse) {
  CHECK(input.defined() && positions.defined() && table.defined());
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK(input.dim() == 2 || input.dim() == 3);
  CHECK_EQ(input.size(-1), 512);
  CHECK(input.is_contiguous() && positions.is_contiguous() &&
        table.is_contiguous());
  CHECK_EQ(input.device(), positions.device());
  CHECK_EQ(input.device(), table.device());
  CHECK_EQ(positions.dim(), 1);
  CHECK_EQ(positions.numel(), input.size(0));
  CHECK(positions.scalar_type() == torch::kInt32 ||
        positions.scalar_type() == torch::kInt64);
  CHECK_EQ(table.scalar_type(), torch::kFloat32);
  CHECK_EQ(table.dim(), 2);
  CHECK_GT(table.size(0), 0);
  CHECK_GT(table.size(1), 0);
  CHECK_EQ(table.size(1) % 32, 0);
  CHECK_LE(table.size(1), input.size(-1));
  CHECK_LE(input.numel() / 512, std::numeric_limits<uint32_t>::max());
  torch::DeviceGuard guard(input.device());
  torch::Tensor output = torch::empty_like(input);
  if (input.numel() == 0) {
    return output;
  }
  if (positions.scalar_type() == torch::kInt32) {
    launch_deepseek_v41_rope_table_qdq<int32_t>(
        input, positions, table, inverse, output);
  } else {
    launch_deepseek_v41_rope_table_qdq<int64_t>(
        input, positions, table, inverse, output);
  }
  check_musa_kernel_launch(
      "V4.1 direct RoPE and original block32 QDQ candidate");
  return output;
}

}  // namespace xllm::kernel::musa

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kQueryHeads = 64;
constexpr int32_t kQueryHeadDim = 512;
constexpr int32_t kQueryRotaryDim = 64;
constexpr int32_t kQueryPairs = kQueryRotaryDim / 2;

template <typename Position>
__global__ void __launch_bounds__(256) deepseek_v41_query_tail_inplace_kernel(
    torch::BFloat16* query,
    const Position* __restrict__ positions,
    const float* __restrict__ table,
    int64_t num_pairs,
    int64_t table_rows) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= num_pairs) {
    return;
  }
  const int64_t head = index / kQueryPairs;
  const int32_t pair = index % kQueryPairs;
  const int64_t position = static_cast<int64_t>(positions[head / kQueryHeads]);
  CUDA_KERNEL_ASSERT(position >= 0 && position < table_rows);
  const float* values = table + position * kQueryRotaryDim;
  const int64_t column =
      head * kQueryHeadDim + (kQueryHeadDim - kQueryRotaryDim) + 2 * pair;
  const float x = static_cast<float>(query[column]);
  const float y = static_cast<float>(query[column + 1]);
  const float c = values[pair];
  const float s = values[kQueryPairs + pair];
  query[column] = static_cast<torch::BFloat16>(x * c - y * s);
  // Preserve the original odd FP32 multiply and add roundings.
  const float odd = __fadd_rn(__fmul_rn(y, c), __fmul_rn(x, s));
  query[column + 1] = static_cast<torch::BFloat16>(odd);
}

template <typename Position>
void launch_query_tail_inplace(const torch::Tensor& query,
                               const torch::Tensor& positions,
                               const torch::Tensor& table) {
  const int64_t pairs = query.size(0) * kQueryHeads * kQueryPairs;
  deepseek_v41_query_tail_inplace_kernel<Position>
      <<<static_cast<uint32_t>((pairs + 255) / 256),
         256,
         0,
         current_musa_stream(query.device())>>>(
          query.data_ptr<torch::BFloat16>(),
          positions.data_ptr<Position>(),
          table.data_ptr<float>(),
          pairs,
          table.size(0));
}

}  // namespace

void deepseek_v41_query_tail_inplace(const torch::Tensor& query,
                                     const torch::Tensor& positions,
                                     const torch::Tensor& table) {
  CHECK(query.is_contiguous() && !query.requires_grad());
  CHECK_EQ(query.device().type(), torch::kPrivateUse1);
  CHECK_EQ(query.scalar_type(), torch::kBFloat16);
  CHECK(query.dim() == 3 && query.size(0) > 48 && query.size(0) <= 16384);
  CHECK_EQ(query.size(1), kQueryHeads);
  CHECK_EQ(query.size(2), kQueryHeadDim);
  CHECK_EQ(query.device(), positions.device());
  CHECK_EQ(query.device(), table.device());
  CHECK(positions.is_contiguous() && positions.dim() == 1);
  CHECK_EQ(positions.numel(), query.size(0));
  CHECK(positions.scalar_type() == torch::kInt32 ||
        positions.scalar_type() == torch::kInt64);
  CHECK(table.is_contiguous() && table.dim() == 2 && table.size(0) > 0);
  CHECK_EQ(table.scalar_type(), torch::kFloat32);
  CHECK_EQ(table.size(1), kQueryRotaryDim);
  torch::DeviceGuard guard(query.device());
  if (positions.scalar_type() == torch::kInt32) {
    launch_query_tail_inplace<int32_t>(query, positions, table);
  } else {
    launch_query_tail_inplace<int64_t>(query, positions, table);
  }
  check_musa_kernel_launch("V4.1 query RoPE tail inplace");
}

}  // namespace xllm::kernel::musa
