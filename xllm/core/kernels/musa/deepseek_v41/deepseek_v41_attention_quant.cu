/* Copyright 2026 The xLLM Authors.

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

#include <glog/logging.h>
#include <torch/utils.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_attention_quant.h"
#include "core/kernels/musa/musa_kernel_utils.h"

namespace xllm::kernel::musa {
namespace {

__device__ __forceinline__ uint8_t fp4_round_even(float value, float scale) {
  const float magnitude = fabsf(value);
  // Compare in input units. A reciprocal-based division can perturb exact
  // midpoints for E4M3 scales (for example -75/60 became slightly <-1.25).
  // Each threshold*scale is exact in FP32 for a finite E4M3/UE8M0 scale.
  // E2M1 codes are monotone in magnitude. At a midpoint, choose the even
  // code (the significand's retained low bit), including signed zero.
  uint8_t code = 0;
  code += magnitude > 0.25f * scale;
  code += magnitude >= 0.75f * scale;
  code += magnitude > 1.25f * scale;
  code += magnitude >= 1.75f * scale;
  code += magnitude > 2.5f * scale;
  code += magnitude >= 3.5f * scale;
  code += magnitude > 5.0f * scale;
  return code | (signbit(value) ? 8u : 0u);
}

__device__ __forceinline__ float fp4_decode(uint8_t code) {
  const int32_t magnitude = code & 7;
  const float value = magnitude < 2
                          ? static_cast<float>(magnitude) * 0.5f
                          : ldexpf(static_cast<float>(2 + (magnitude & 1)),
                                   (magnitude >> 1) - 2);
  return (code & 8) ? -value : value;
}

template <bool E4m3Scale, bool WithRope = false>
__global__ void attention_fp4_quant_kernel(const c10::BFloat16* input,
                                           c10::BFloat16* output,
                                           uint8_t* packed,
                                           uint8_t* scale_codes,
                                           int64_t group_count,
                                           int32_t group_size,
                                           const int64_t* positions = nullptr,
                                           const float* table = nullptr,
                                           int64_t heads = 0,
                                           int64_t head_dim = 0,
                                           int64_t rope_dim = 0) {
  const int32_t lane = threadIdx.x;
  const int64_t group = static_cast<int64_t>(blockIdx.x) * 4 + threadIdx.y;
  if (group >= group_count) {
    return;
  }
  float value = lane < group_size
                    ? static_cast<float>(input[group * group_size + lane])
                    : 0.0f;
  if constexpr (WithRope) {
    const int64_t element = group * group_size + lane;
    const int64_t column = element % head_dim;
    if (lane < group_size && column >= head_dim - rope_dim) {
      const int64_t token = element / (heads * head_dim);
      const int64_t pair = (column - head_dim + rope_dim) / 2;
      const int64_t even = element - (column & 1);
      const float real = static_cast<float>(input[even]);
      const float imaginary = static_cast<float>(input[even + 1]);
      const int64_t frequency = positions[token] * rope_dim + pair;
      const float cosine = table[frequency];
      const float sine = table[frequency + rope_dim / 2];
      // Preserve the existing V4 partial-RoPE arithmetic and its BF16
      // boundary before the V4.1 delivery's group16/group32 quantization.
      const float rotated = (column & 1) ? imaginary * cosine + real * sine
                                         : real * cosine - imaginary * sine;
      value = static_cast<float>(static_cast<c10::BFloat16>(rotated));
    }
  }
  float maximum = fabsf(value);
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta /= 2) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta));
  }
  float scale;
  uint8_t stored_scale;
  if constexpr (E4m3Scale) {
    const float raw =
        fminf(fmaxf(maximum, 6.0f * 0x1p-9f) * (1.0f / 6.0f), 448.0f);
    // Match the reference E4M3 cast, including its subnormal scale range.
    const c10::Float8_e4m3fn rounded(raw);
    scale = static_cast<float>(rounded);
    stored_scale = rounded.x;
  } else {
    const float raw = fmaxf(maximum, 6.0f * 0x1p-126f) * (1.0f / 6.0f);
    const uint32_t bits = __float_as_uint(raw);
    const int32_t exponent = static_cast<int32_t>((bits >> 23) & 255u) - 127 +
                             ((bits & 0x7fffffu) != 0);
    scale = ldexpf(1.0f, exponent);
    stored_scale = static_cast<uint8_t>(exponent + 127);
  }
  const uint8_t code = fp4_round_even(value, scale);
  const uint8_t next_code = static_cast<uint8_t>(
      __shfl_down_sync(0xffffffffu, static_cast<int32_t>(code), 1));
  if (lane < group_size) {
    output[group * group_size + lane] =
        static_cast<c10::BFloat16>(fp4_decode(code) * scale);
    if (packed != nullptr && (lane & 1) == 0) {
      packed[(group * group_size + lane) / 2] = code | (next_code << 4);
    }
  }
  if (scale_codes != nullptr && lane == 0) {
    scale_codes[group] = stored_scale;
  }
}

// XLLM_DSV41_ATTN_QUANT_V2: absent/1 = the Round 45 multi-group geometry
// (default); "0" = the original warp-per-group kernel, bit for bit.
bool attention_quant_v2_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV41_ATTN_QUANT_V2");
    if (env == nullptr) return true;
    return !(env[0] == '0' && env[1] == '\0');
  }();
  return enabled;
}

// Round 45 (geometry/ILP refactor of the fused rope + FP4 QDQ): one warp
// covers a span of 32 * ElemsPerLane consecutive elements -- several
// quantization groups at once -- always inside a single head_dim row, so
// the rope token is warp-uniform (one positions load per warp instead of
// one gather per rotary pair), each rotary pair lives inside one lane's
// registers, and every lane keeps ElemsPerLane / 2 independent table
// gathers in flight (memory-level parallelism the warp-per-group geometry
// cannot expose).  The group max is a register fmaxf chain plus a sub-warp
// butterfly over the group's lanes; fmaxf is order-independent for the
// non-negative magnitudes (and drops NaNs identically in both reduction
// trees), so the reduction matches the full-warp butterfly bit for bit.
// Every value-producing chain -- the rope expressions, the BF16 boundary
// round-trip, the E4M3 / power-of-two scale extraction, fp4_round_even and
// fp4_decode -- is copied verbatim from attention_fp4_quant_kernel, so the
// outputs are bit-identical by construction.  Only reachable from the rope
// entry (packed == nullptr and scale_codes == nullptr there).
template <bool E4m3Scale, int32_t ElemsPerLane, int32_t GroupSize, typename PosT = int64_t>
__global__ void attention_fp4_rope_quant_v2_kernel(
    const c10::BFloat16* __restrict__ input,
    c10::BFloat16* __restrict__ output,
    const PosT* __restrict__ positions,
    const float* __restrict__ table,
    int64_t rows,
    int32_t chunks_per_row,
    int64_t heads,
    int64_t head_dim,
    int64_t rope_dim) {
  static_assert(ElemsPerLane == 4 || ElemsPerLane == 2, "span is 128 or 64");
  static_assert(GroupSize % ElemsPerLane == 0, "groups never straddle lanes");
  constexpr int32_t kSpan = 32 * ElemsPerLane;
  constexpr int32_t kLanesPerGroup = GroupSize / ElemsPerLane;
  const int32_t lane = threadIdx.x;
  const int64_t chunk = static_cast<int64_t>(blockIdx.x) * 4 + threadIdx.y;
  if (chunk >= static_cast<int64_t>(chunks_per_row) * rows) {
    return;
  }
  const int64_t row = chunk / chunks_per_row;
  const int32_t chunk_in_row = static_cast<int32_t>(chunk % chunks_per_row);
  const int64_t token = row / heads;
  const int64_t span_base = row * head_dim + chunk_in_row * kSpan;
  const int64_t column_base = chunk_in_row * kSpan + lane * ElemsPerLane;
  // One warp-uniform positions load replaces one gather per rotary pair.
  const int64_t frequency_base = static_cast<int64_t>(positions[token]) * rope_dim;
  c10::BFloat16 elems[ElemsPerLane];
  if constexpr (ElemsPerLane == 4) {
    const uint2 vector = *reinterpret_cast<const uint2*>(
        input + span_base + lane * ElemsPerLane);
    memcpy(elems, &vector, sizeof(vector));
  } else {
    const uint32_t vector = *reinterpret_cast<const uint32_t*>(
        input + span_base + lane * ElemsPerLane);
    memcpy(elems, &vector, sizeof(vector));
  }
  float loaded[ElemsPerLane];
  float values[ElemsPerLane];
#pragma unroll
  for (int32_t i = 0; i < ElemsPerLane; ++i) {
    loaded[i] = static_cast<float>(elems[i]);
    values[i] = loaded[i];
  }
  // Rotary pairs are aligned to even columns (head_dim and rope_dim are
  // even) and column_base is even, so both members of every pair sit in
  // this lane's registers.  One cos/sin gather pair serves both members
  // (half the baseline's gather count); the arithmetic is the exact fmaf
  // contraction the baseline kernel compiles to (probe-verified: fmaf with
  // the second product rounded first), keeping the rope chain bit-identical
  // to attention_fp4_quant_kernel.
  const int64_t rope_start = head_dim - rope_dim;
#pragma unroll
  for (int32_t p = 0; p < ElemsPerLane / 2; ++p) {
    const int32_t i = 2 * p;
    const int64_t column0 = column_base + i;
    if (column0 >= rope_start) {
      const int64_t pair = (column0 - head_dim + rope_dim) / 2;
      const int64_t frequency = frequency_base + pair;
      const float cosine = table[frequency];
      const float sine = table[frequency + rope_dim / 2];
      const float real = loaded[i];
      const float imaginary = loaded[i + 1];
      values[i] = static_cast<float>(static_cast<c10::BFloat16>(
          fmaf(real, cosine, -(imaginary * sine))));
      values[i + 1] = static_cast<float>(static_cast<c10::BFloat16>(
          fmaf(imaginary, cosine, real * sine)));
    }
  }
  float maximum = fabsf(values[0]);
#pragma unroll
  for (int32_t i = 1; i < ElemsPerLane; ++i) {
    maximum = fmaxf(maximum, fabsf(values[i]));
  }
#pragma unroll
  for (int32_t delta = kLanesPerGroup / 2; delta > 0; delta /= 2) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta));
  }
  float scale;
  if constexpr (E4m3Scale) {
    const float raw_scale =
        fminf(fmaxf(maximum, 6.0f * 0x1p-9f) * (1.0f / 6.0f), 448.0f);
    const c10::Float8_e4m3fn rounded(raw_scale);
    scale = static_cast<float>(rounded);
  } else {
    const float raw_scale = fmaxf(maximum, 6.0f * 0x1p-126f) * (1.0f / 6.0f);
    const uint32_t bits = __float_as_uint(raw_scale);
    const int32_t exponent = static_cast<int32_t>((bits >> 23) & 255u) - 127 +
                             ((bits & 0x7fffffu) != 0);
    scale = ldexpf(1.0f, exponent);
  }
  c10::BFloat16 out_elems[ElemsPerLane];
#pragma unroll
  for (int32_t i = 0; i < ElemsPerLane; ++i) {
    const uint8_t code = fp4_round_even(values[i], scale);
    out_elems[i] = static_cast<c10::BFloat16>(fp4_decode(code) * scale);
  }
  if constexpr (ElemsPerLane == 4) {
    uint2 vector;
    memcpy(&vector, out_elems, sizeof(vector));
    *reinterpret_cast<uint2*>(output + span_base + lane * ElemsPerLane) =
        vector;
  } else {
    uint32_t vector;
    memcpy(&vector, out_elems, sizeof(vector));
    *reinterpret_cast<uint32_t*>(output + span_base + lane * ElemsPerLane) =
        vector;
  }
}

// Round 45 host dispatch for the multi-group rope QDQ geometry.
template <bool E4m3Scale, typename PosT>
void launch_attention_fp4_rope_quant_v2_t(const torch::Tensor& input,
                                          const torch::Tensor& output,
                                          const PosT* pos,
                                          const torch::Tensor& table,
                                          int64_t heads,
                                          int64_t head_dim,
                                          int32_t group_size,
                                          int64_t rows,
                                          int32_t chunks_per_row) {
  const int64_t total_chunks = rows * chunks_per_row;
  const dim3 grid(static_cast<uint32_t>((total_chunks + 3) / 4));
  const dim3 block(32, 4);
  const auto stream = current_musa_stream(input.device());
  const c10::BFloat16* in = input.data_ptr<c10::BFloat16>();
  c10::BFloat16* out = output.data_ptr<c10::BFloat16>();
  const float* tab = table.data_ptr<float>();
  const int64_t rope_dim = table.size(1);
  if (head_dim % 128 == 0) {
    if (group_size == 32) {
      attention_fp4_rope_quant_v2_kernel<E4m3Scale, 4, 32, PosT>
          <<<grid, block, 0, stream>>>(in, out, pos, tab, rows,
                                       chunks_per_row, heads, head_dim,
                                       rope_dim);
    } else {
      attention_fp4_rope_quant_v2_kernel<E4m3Scale, 4, 16, PosT>
          <<<grid, block, 0, stream>>>(in, out, pos, tab, rows,
                                       chunks_per_row, heads, head_dim,
                                       rope_dim);
    }
  } else {
    if (group_size == 32) {
      attention_fp4_rope_quant_v2_kernel<E4m3Scale, 2, 32, PosT>
          <<<grid, block, 0, stream>>>(in, out, pos, tab, rows,
                                       chunks_per_row, heads, head_dim,
                                       rope_dim);
    } else {
      attention_fp4_rope_quant_v2_kernel<E4m3Scale, 2, 16, PosT>
          <<<grid, block, 0, stream>>>(in, out, pos, tab, rows,
                                       chunks_per_row, heads, head_dim,
                                       rope_dim);
    }
  }
}

template <bool E4m3Scale>
void launch_attention_fp4_rope_quant_v2(const torch::Tensor& input,
                                        const torch::Tensor& output,
                                        const torch::Tensor& token_positions,
                                        const torch::Tensor& table,
                                        int64_t heads, int64_t head_dim,
                                        int32_t group_size, int64_t rows,
                                        int32_t chunks_per_row) {
  if (token_positions.scalar_type() == torch::kInt32) {
    launch_attention_fp4_rope_quant_v2_t<E4m3Scale, int32_t>(
        input, output, token_positions.data_ptr<int32_t>(), table, heads, head_dim,
        group_size, rows, chunks_per_row);
  } else {
    launch_attention_fp4_rope_quant_v2_t<E4m3Scale, int64_t>(
        input, output, token_positions.data_ptr<int64_t>(), table, heads, head_dim,
        group_size, rows, chunks_per_row);
  }
}

}  // namespace

// Produce QDQ BF16 values plus exact original packed bytes and scale bytes.
// This primitive does not choose or mutate any attention cache format.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_attention_fp4_quant(const torch::Tensor& input,
                                 int64_t group_size,
                                 bool e4m3_scale) {
  CHECK(input.defined());
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK_EQ(input.dim(), 2);
  CHECK(input.is_contiguous());
  CHECK(group_size == 16 || group_size == 32);
  CHECK_GT(input.size(1), 0);
  CHECK_EQ(input.size(1) % group_size, 0);
  torch::DeviceGuard guard(input.device());
  torch::Tensor output = torch::empty_like(input);
  torch::Tensor packed = torch::empty({input.size(0), input.size(1) / 2},
                                      input.options().dtype(torch::kUInt8));
  torch::Tensor scale_codes =
      torch::empty({input.size(0), input.size(1) / group_size},
                   input.options().dtype(torch::kUInt8));
  const int64_t group_count = input.numel() / group_size;
  if (group_count == 0) {
    return {output, packed, scale_codes};
  }
  const dim3 grid(static_cast<uint32_t>((group_count + 3) / 4));
  const dim3 block(32, 4);
  if (e4m3_scale) {
    attention_fp4_quant_kernel<true>
        <<<grid, block, 0, current_musa_stream(input.device())>>>(
            input.data_ptr<c10::BFloat16>(),
            output.data_ptr<c10::BFloat16>(),
            packed.data_ptr<uint8_t>(),
            scale_codes.data_ptr<uint8_t>(),
            group_count,
            static_cast<int32_t>(group_size));
  } else {
    attention_fp4_quant_kernel<false>
        <<<grid, block, 0, current_musa_stream(input.device())>>>(
            input.data_ptr<c10::BFloat16>(),
            output.data_ptr<c10::BFloat16>(),
            packed.data_ptr<uint8_t>(),
            scale_codes.data_ptr<uint8_t>(),
            group_count,
            static_cast<int32_t>(group_size));
  }
  check_musa_kernel_launch("V4.1 attention original FP4 quantization");
  return {output, packed, scale_codes};
}

torch::Tensor deepseek_v41_rope_fp4_quant(const torch::Tensor& input,
                                          const torch::Tensor& positions,
                                          const torch::Tensor& table,
                                          int64_t group_size,
                                          bool e4m3_scale) {
  CHECK(input.defined() && positions.defined() && table.defined());
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK_EQ(input.device(), positions.device());
  CHECK_EQ(input.device(), table.device());
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK(input.dim() == 2 || input.dim() == 3);
  CHECK(input.is_contiguous() && table.is_contiguous());
  CHECK_EQ(positions.dim(), 1);
  CHECK_EQ(positions.size(0), input.size(0));
  CHECK(positions.scalar_type() == torch::kInt32 ||
        positions.scalar_type() == torch::kInt64);
  CHECK_EQ(table.dim(), 2);
  CHECK_EQ(table.scalar_type(), torch::kFloat32);
  CHECK_GT(table.size(0), 0);
  CHECK_GT(table.size(1), 0);
  CHECK_EQ(table.size(1) % 2, 0);
  CHECK_LE(table.size(1), input.size(-1));
  CHECK(group_size == 16 || group_size == 32);
  CHECK_EQ(input.size(-1) % group_size, 0);
  torch::DeviceGuard guard(input.device());
  torch::Tensor output = torch::empty_like(input);
  const int64_t group_count = input.numel() / group_size;
  if (group_count == 0) {
    return output;
  }
  const int64_t heads = input.dim() == 3 ? input.size(1) : 1;
  const dim3 grid(static_cast<uint32_t>((group_count + 3) / 4));
  const dim3 block(32, 4);
  // Round 45 + Wave 9S-3: multi-group geometry + zero-alloc int32/int64 positions!
  const int64_t last_dim = input.size(-1);
  const int64_t span =
      last_dim % 128 == 0 ? 128 : (last_dim % 64 == 0 ? 64 : 0);
  if (attention_quant_v2_enabled() && span != 0 &&
      (reinterpret_cast<uintptr_t>(input.data_ptr()) & 7) == 0 &&
      (reinterpret_cast<uintptr_t>(output.data_ptr()) & 7) == 0) {
    const torch::Tensor pos_c = positions.contiguous();
    if (e4m3_scale) {
      launch_attention_fp4_rope_quant_v2<true>(
          input, output, pos_c, table, heads, last_dim,
          static_cast<int32_t>(group_size), input.numel() / last_dim,
          static_cast<int32_t>(last_dim / span));
    } else {
      launch_attention_fp4_rope_quant_v2<false>(
          input, output, pos_c, table, heads, last_dim,
          static_cast<int32_t>(group_size), input.numel() / last_dim,
          static_cast<int32_t>(last_dim / span));
    }
    check_musa_kernel_launch("V4.1 attention FP4 RoPE quant");
    return output;
  }
  const torch::Tensor token_positions =
      positions.to(torch::kInt64).contiguous();
  if (e4m3_scale) {
    attention_fp4_quant_kernel<true, true>
        <<<grid, block, 0, current_musa_stream(input.device())>>>(             input.data_ptr<c10::BFloat16>(),
            output.data_ptr<c10::BFloat16>(),
            nullptr,
            nullptr,
            group_count,
            static_cast<int32_t>(group_size),
            token_positions.data_ptr<int64_t>(),
            table.data_ptr<float>(),
            heads,
            input.size(-1),
            table.size(1));
  } else {
    attention_fp4_quant_kernel<false, true>
        <<<grid, block, 0, current_musa_stream(input.device())>>>(
            input.data_ptr<c10::BFloat16>(),
            output.data_ptr<c10::BFloat16>(),
            nullptr,
            nullptr,
            group_count,
            static_cast<int32_t>(group_size),
            token_positions.data_ptr<int64_t>(),
            table.data_ptr<float>(),
            heads,
            input.size(-1),
            table.size(1));
  }
  check_musa_kernel_launch("V4.1 fused RoPE and original FP4 QDQ");
  return output;
}

}  // namespace xllm::kernel::musa

namespace xllm::kernel::musa {
namespace {

__device__ __forceinline__ float indexer_warp_max(float v) {
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, delta));
  }
  return v;
}

__global__ void v41_indexer_quant_q_kernel(const c10::BFloat16* __restrict__ q,
                                           const c10::BFloat16* __restrict__ w,
                                           c10::Float8_e4m3fn* __restrict__ q_out,
                                           float* __restrict__ w_out,
                                           int64_t num_q) {
  const int64_t q_row = static_cast<int64_t>(blockIdx.y);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t head = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (q_row >= num_q || head >= 32) return;
  const int64_t base = (q_row * 32 + head) * 128;
  float vals[4];
  float mx = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    vals[i] = static_cast<float>(q[base + lane + i * 32]);
    mx = fmaxf(mx, fabsf(vals[i]));
  }
  const float scale = fmaxf(indexer_warp_max(mx), 1.0e-4f) * (1.0f / 448.0f);
  const float inv = 1.0f / scale;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float v = fminf(448.0f, fmaxf(-448.0f, vals[i] * inv));
    q_out[base + lane + i * 32] = c10::Float8_e4m3fn(v);
  }
  if (lane == 0) {
    w_out[q_row * 32 + head] = static_cast<float>(w[q_row * 32 + head]) * scale;
  }
}

__global__ void v41_indexer_quant_k_kernel(const c10::BFloat16* __restrict__ k,
                                           c10::Float8_e4m3fn* __restrict__ k_out,
                                           float* __restrict__ s_out,
                                           int64_t committed) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  if (row >= committed) return;
  const int64_t base = row * 128;
  float vals[4];
  float mx = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    vals[i] = static_cast<float>(k[base + lane + i * 32]);
    mx = fmaxf(mx, fabsf(vals[i]));
  }
  const float scale = fmaxf(indexer_warp_max(mx), 1.0e-4f) * (1.0f / 448.0f);
  const float inv = 1.0f / scale;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float v = fminf(448.0f, fmaxf(-448.0f, vals[i] * inv));
    k_out[base + lane + i * 32] = c10::Float8_e4m3fn(v);
  }
  if (lane == 0) {
    s_out[row] = scale;
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_indexer_quant_fp8(const torch::Tensor& query,
                               const torch::Tensor& head_weights,
                               const torch::Tensor& keys_committed) {
  CHECK(query.defined() && head_weights.defined() && keys_committed.defined());
  CHECK(query.device().is_privateuseone());
  CHECK_EQ(query.scalar_type(), torch::kBFloat16);
  CHECK_EQ(head_weights.scalar_type(), torch::kBFloat16);
  CHECK_EQ(keys_committed.scalar_type(), torch::kBFloat16);
  CHECK(query.is_contiguous() && head_weights.is_contiguous() &&
        keys_committed.is_contiguous());
  CHECK_EQ(query.dim(), 3);
  CHECK_EQ(query.size(1), 32);
  CHECK_EQ(query.size(2), 128);
  CHECK_EQ(keys_committed.dim(), 2);
  CHECK_EQ(keys_committed.size(1), 128);
  CHECK_EQ(head_weights.sizes(), torch::IntArrayRef({query.size(0), 32}));
  torch::DeviceGuard guard(query.device());
  const auto stream = current_musa_stream(query.device());
  const auto fp8 = query.options().dtype(torch::kFloat8_e4m3fn);
  const auto f32 = query.options().dtype(torch::kFloat32);
  const int64_t num_q = query.size(0);
  const int64_t committed = keys_committed.size(0);
  torch::Tensor q_fp8 = torch::empty({num_q, 32, 128}, fp8);
  torch::Tensor w_eff = torch::empty({num_q, 32}, f32);
  torch::Tensor k_fp8 = torch::empty({committed, 128}, fp8);
  torch::Tensor k_scale = torch::empty({committed}, f32);
  if (num_q > 0) {
    const dim3 q_grid(4u, static_cast<uint32_t>(num_q));
    v41_indexer_quant_q_kernel<<<q_grid, 256, 0, stream>>>(
        query.data_ptr<c10::BFloat16>(),
        head_weights.data_ptr<c10::BFloat16>(),
        q_fp8.data_ptr<c10::Float8_e4m3fn>(),
        w_eff.data_ptr<float>(),
        num_q);
    check_musa_kernel_launch("V4.1 indexer Q FP8 quant");
  }
  if (committed > 0) {
    const uint32_t k_blocks = static_cast<uint32_t>((committed + 7) / 8);
    v41_indexer_quant_k_kernel<<<k_blocks, 256, 0, stream>>>(
        keys_committed.data_ptr<c10::BFloat16>(),
        k_fp8.data_ptr<c10::Float8_e4m3fn>(),
        k_scale.data_ptr<float>(),
        committed);
    check_musa_kernel_launch("V4.1 indexer K FP8 quant");
  }
  return {q_fp8, w_eff, k_fp8, k_scale};
}

}  // namespace xllm::kernel::musa
