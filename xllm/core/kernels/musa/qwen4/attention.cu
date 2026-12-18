/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <torch_musa/csrc/core/MUSAGuard.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>

#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/qwen4/kernel_utils.cuh"

namespace xllm::kernel::musa {
using namespace qwen4_detail;
namespace {

__global__ void __launch_bounds__(kThreads)
    qwen4_mul_sigmoid_gate_vec8_kernel(const Bf16* __restrict__ output,
                                       const Bf16* __restrict__ gate,
                                       Bf16* __restrict__ out,
                                       int32_t rows,
                                       int32_t num_heads,
                                       int32_t head_dim,
                                       int64_t gate_row_stride,
                                       int64_t gate_head_stride) {
  const int32_t vecs_per_head = head_dim / kBf16PerVec;
  const int32_t vecs_per_row = num_heads * vecs_per_head;
  const int64_t total_vecs = static_cast<int64_t>(rows) * vecs_per_row;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }
  const int32_t row = static_cast<int32_t>(idx / vecs_per_row);
  const int32_t rem = static_cast<int32_t>(idx % vecs_per_row);
  const int32_t head = rem / vecs_per_head;
  const int32_t vec = rem % vecs_per_head;

  const Bf16* g_ptr = gate + static_cast<int64_t>(row) * gate_row_stride +
                      static_cast<int64_t>(head) * gate_head_stride +
                      vec * kBf16PerVec;

  float of[8];
  float gf[8];
  unpack_bf16x8(reinterpret_cast<const uint4*>(output)[idx], of);
  unpack_bf16x8(*reinterpret_cast<const uint4*>(g_ptr), gf);
  float yf[8];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    yf[i] = of[i] * bf16_round(sigmoid_f32(gf[i]));
  }
  reinterpret_cast<uint4*>(out)[idx] = pack_bf16x8(yf);
}

}  // namespace

torch::Tensor qwen4_mul_sigmoid_gate(const torch::Tensor& output,
                                     const torch::Tensor& gate) {
  auto o_c = output.contiguous();
  CHECK_EQ(o_c.dim(), 3);
  CHECK_EQ(gate.dim(), 3);
  CHECK_EQ(o_c.sizes(), gate.sizes());
  CHECK_EQ(o_c.scalar_type(), torch::kBFloat16);
  CHECK_EQ(gate.scalar_type(), torch::kBFloat16);
  const int64_t rows = o_c.size(0);
  const int64_t num_heads = o_c.size(1);
  const int64_t head_dim = o_c.size(2);
  CHECK_EQ(head_dim % kBf16PerVec, 0);

  auto g_ref = (gate.stride(2) == 1 && gate.stride(1) % kBf16PerVec == 0 &&
                gate.stride(0) % kBf16PerVec == 0 && is_16b_aligned(gate))
                   ? gate
                   : gate.contiguous();
  CHECK(is_16b_aligned(o_c) && is_16b_aligned(g_ref));

  auto out = torch::empty({rows, num_heads * head_dim}, o_c.options());
  if (rows == 0) {
    return out;
  }
  const c10::musa::OptionalMUSAGuard device_guard(device_of(o_c));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const int64_t total_vecs = rows * num_heads * (head_dim / kBf16PerVec);
  const int32_t blocks =
      static_cast<int32_t>((total_vecs + kThreads - 1) / kThreads);
  qwen4_mul_sigmoid_gate_vec8_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const Bf16*>(o_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(g_ref.data_ptr<c10::BFloat16>()),
      reinterpret_cast<Bf16*>(out.data_ptr<c10::BFloat16>()),
      static_cast<int32_t>(rows),
      static_cast<int32_t>(num_heads),
      static_cast<int32_t>(head_dim),
      g_ref.stride(0),
      g_ref.stride(1));
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return out;
}

}  // namespace xllm::kernel::musa
