/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <ATen/Dispatch.h>
#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <torch/torch.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "core/framework/sampling/sampling_params.h"
#include "core/kernels/musa/sampling.cuh"
#include "core/kernels/musa/sampling.h"

namespace xllm::kernel::musa {
namespace {

__device__ __forceinline__ float round_penalty(float value,
                                               torch::ScalarType dtype) {
  if (dtype == torch::kBFloat16) {
    return __bfloat162float(__float2bfloat16_rn(value));
  }
  if (dtype == torch::kFloat16) {
    return __half2float(__float2half_rn(value));
  }
  return value;
}

template <typename T, typename IdT, typename CntT, typename LenT>
__global__ void apply_sampling_penalties_kernel(
    T* __restrict__ logits,
    int64_t row_stride,
    int64_t vocab,
    const IdT* __restrict__ unique_ids,
    int64_t id_stride,
    int64_t max_unique,
    const CntT* __restrict__ unique_counts,
    int64_t cnt_stride,
    const LenT* __restrict__ unique_lens,
    const float* __restrict__ freq_penalties,
    const float* __restrict__ pres_penalties,
    const float* __restrict__ rep_penalties,
    torch::ScalarType frequency_dtype,
    torch::ScalarType penalty_dtype,
    torch::ScalarType repetition_dtype) {
  const int64_t row = blockIdx.x;
  const int64_t col =
      static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  if (col >= max_unique) {
    return;
  }
  const int64_t row_len =
      unique_lens ? static_cast<int64_t>(unique_lens[row]) : max_unique;
  if (col >= row_len) {
    return;
  }
  const int64_t tid = static_cast<int64_t>(unique_ids[row * id_stride + col]);
  if (tid < 0 || tid >= vocab) {
    return;
  }
  T* cell = logits + row * row_stride + tid;
  // Match the tensor intermediates and both scatter_add_ updates in the
  // framework. Rounding only the final score can change greedy token order.
  T score = *cell;
  if (freq_penalties != nullptr) {
    const float count =
        static_cast<float>(unique_counts[row * cnt_stride + col]);
    const float frequency = round_penalty(
        __fmul_rn(round_penalty(count, frequency_dtype), freq_penalties[row]),
        frequency_dtype);
    const float presence = count > 0.0f ? pres_penalties[row] : 0.0f;
    const T penalty =
        static_cast<T>(round_penalty(frequency + presence, penalty_dtype));
    score =
        static_cast<T>(static_cast<float>(score) - static_cast<float>(penalty));
  }
  const float value = static_cast<float>(score);
  if (rep_penalties != nullptr && isfinite(value)) {
    const float factor = rep_penalties[row];
    const float adjusted =
        value < 0.0f ? __fmul_rn(value, factor) : value / factor;
    const T delta =
        static_cast<T>(round_penalty(adjusted, repetition_dtype) - value);
    score = static_cast<T>(value + static_cast<float>(delta));
  }
  *cell = score;
}

template <typename Scalar>
__device__ __forceinline__ float bitmask_to_float(Scalar v) {
  if constexpr (std::is_same_v<Scalar, __mt_bfloat16>) {
    return __bfloat162float(v);
  } else if constexpr (std::is_same_v<Scalar, __half>) {
    return __half2float(v);
  } else {
    return static_cast<float>(v);
  }
}

template <typename Scalar>
__device__ __forceinline__ Scalar bitmask_from_float(float v) {
  if constexpr (std::is_same_v<Scalar, __mt_bfloat16>) {
    return __float2bfloat16(v);
  } else if constexpr (std::is_same_v<Scalar, __half>) {
    return __float2half(v);
  } else {
    return static_cast<Scalar>(v);
  }
}

// Each warp scans 4 words per step so grid.x stays compact (<= 243 for 248K).
template <typename Scalar, typename WordT>
__global__ void __launch_bounds__(256)
    apply_token_bitmask_inplace_grid_kernel(Scalar* __restrict__ logits,
                                            const WordT* __restrict__ bitmask,
                                            int32_t vocab,
                                            int32_t words,
                                            float mask_f) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warps_per_block = static_cast<int32_t>(blockDim.x) >> 5;
  const int32_t step = warps_per_block * 4;
  const int32_t base = static_cast<int32_t>(blockIdx.x) * step + warp;
  const int64_t bm_row = static_cast<int64_t>(row) * words;
  const int64_t log_row = static_cast<int64_t>(row) * vocab;
  const float mask_val_f = bitmask_to_float(bitmask_from_float<Scalar>(mask_f));
#pragma unroll
  for (int32_t it = 0; it < 4; ++it) {
    const int32_t w_idx = base + it * warps_per_block;
    if (w_idx >= words) {
      return;
    }
    const uint32_t word =
        static_cast<uint32_t>(__ldg(&bitmask[bm_row + w_idx]));
    if (word == 0xffffffffu) {
      continue;
    }
    const int32_t col = (w_idx << 5) + lane;
    if (col < vocab && ((word >> lane) & 1u) == 0u) {
      const int64_t off = log_row + col;
      logits[off] = bitmask_from_float<Scalar>(bitmask_to_float(logits[off]) +
                                               mask_val_f);
    }
  }
}

}  // namespace

void apply_sampling_penalties(torch::Tensor& logits,
                              const SamplingPenalties& params) {
  const auto& unique_token_ids = params.unique_token_ids;
  const auto& unique_token_counts = params.unique_token_counts;
  const auto& unique_token_ids_lens = params.unique_token_ids_lens;
  const auto& frequency_penalties = params.frequency_penalties;
  const auto& presence_penalties = params.presence_penalties;
  const auto& repetition_penalties = params.repetition_penalties;
  CHECK(sampling_logits_supported(logits))
      << "MUSA penalties require disjoint rows with unit vocabulary stride";
  CHECK_EQ(frequency_penalties.defined(), presence_penalties.defined())
      << "frequency and presence penalties must be provided together";
  if (!frequency_penalties.defined() && !repetition_penalties.defined()) {
    return;
  }
  const int64_t rows = logits.size(0);
  const int64_t vocab = logits.size(1);
  CHECK(unique_token_ids.defined() && unique_token_ids.dim() == 2);
  CHECK_EQ(unique_token_ids.device(), logits.device());
  CHECK_EQ(unique_token_ids.size(0), rows);
  if (frequency_penalties.defined()) {
    CHECK(unique_token_counts.defined());
    CHECK_EQ(unique_token_counts.device(), logits.device());
    CHECK_EQ(unique_token_counts.sizes(), unique_token_ids.sizes());
  }
  auto check_per_row = [&](const torch::Tensor& tensor, const char* name) {
    if (tensor.defined()) {
      CHECK_EQ(tensor.device(), logits.device()) << name;
      CHECK_EQ(tensor.sizes(), torch::IntArrayRef({rows})) << name;
    }
  };
  check_per_row(unique_token_ids_lens, "unique_token_ids_lens");
  check_per_row(frequency_penalties, "frequency_penalties");
  check_per_row(presence_penalties, "presence_penalties");
  check_per_row(repetition_penalties, "repetition_penalties");
  const int64_t max_unique = unique_token_ids.size(1);
  if (rows == 0 || max_unique == 0) {
    return;
  }
  const torch::DeviceGuard guard(logits.device());
  const musaStream_t stream =
      c10::musa::getCurrentMUSAStream(logits.device().index()).stream();

  const auto ids_c = unique_token_ids.scalar_type() == torch::kInt64
                         ? unique_token_ids.contiguous()
                         : unique_token_ids.to(torch::kInt64).contiguous();
  const auto cnt_c =
      frequency_penalties.defined()
          ? (unique_token_counts.scalar_type() == torch::kInt32
                 ? unique_token_counts.contiguous()
                 : unique_token_counts.to(torch::kInt32).contiguous())
          : torch::Tensor();
  const auto len_c =
      unique_token_ids_lens.defined()
          ? (unique_token_ids_lens.scalar_type() == torch::kInt32
                 ? unique_token_ids_lens.contiguous()
                 : unique_token_ids_lens.to(torch::kInt32).contiguous())
          : torch::Tensor();
  const auto freq_c = frequency_penalties.defined()
                          ? frequency_penalties.to(torch::kFloat32).contiguous()
                          : torch::Tensor();
  const auto pres_c = frequency_penalties.defined()
                          ? presence_penalties.to(torch::kFloat32).contiguous()
                          : torch::Tensor();
  const auto rep_c = repetition_penalties.defined()
                         ? repetition_penalties.to(torch::kFloat32).contiguous()
                         : torch::Tensor();

  const auto frequency_dtype = frequency_penalties.defined()
                                   ? frequency_penalties.scalar_type()
                                   : torch::kFloat32;
  const auto penalty_dtype =
      frequency_penalties.defined()
          ? torch::result_type(frequency_penalties, presence_penalties)
          : torch::kFloat32;
  const auto repetition_dtype =
      repetition_penalties.defined()
          ? torch::result_type(logits, repetition_penalties)
          : torch::kFloat32;
  constexpr int32_t kPenThreads = 256;
  const dim3 grid(
      static_cast<uint32_t>(rows),
      static_cast<uint32_t>((max_unique + kPenThreads - 1) / kPenThreads));
  AT_DISPATCH_FLOATING_TYPES_AND2(
      torch::kHalf,
      torch::kBFloat16,
      logits.scalar_type(),
      "musa_apply_sampling_penalties",
      [&] {
        apply_sampling_penalties_kernel<scalar_t, int64_t, int32_t, int32_t>
            <<<grid, kPenThreads, 0, stream>>>(
                logits.mutable_data_ptr<scalar_t>(),
                logits.stride(0),
                vocab,
                ids_c.const_data_ptr<int64_t>(),
                ids_c.stride(0),
                max_unique,
                cnt_c.defined() ? cnt_c.const_data_ptr<int32_t>() : nullptr,
                cnt_c.defined() ? cnt_c.stride(0) : 0,
                len_c.defined() ? len_c.const_data_ptr<int32_t>() : nullptr,
                freq_c.defined() ? freq_c.const_data_ptr<float>() : nullptr,
                pres_c.defined() ? pres_c.const_data_ptr<float>() : nullptr,
                rep_c.defined() ? rep_c.const_data_ptr<float>() : nullptr,
                frequency_dtype,
                penalty_dtype,
                repetition_dtype);
      });
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

bool apply_token_bitmask_inplace(torch::Tensor& logits,
                                 const torch::Tensor& bitmask,
                                 float disallowed_mask) {
  if (!logits.defined() || !bitmask.defined() || logits.dim() != 2 ||
      bitmask.dim() != 2 || !logits.is_contiguous() ||
      !bitmask.is_contiguous() || logits.device() != bitmask.device() ||
      !logits.device().is_privateuseone() ||
      logits.size(0) != bitmask.size(0)) {
    return false;
  }
  const int64_t batch = logits.size(0);
  const int64_t vocab = logits.size(1);
  const int64_t words = (vocab + 31) / 32;
  if (batch == 0 || vocab == 0 || bitmask.size(1) != words) {
    return false;
  }
  if (bitmask.scalar_type() != torch::kInt32 &&
      bitmask.scalar_type() != torch::kInt64) {
    return false;
  }
  if (logits.scalar_type() != torch::kBFloat16 &&
      logits.scalar_type() != torch::kFloat16 &&
      logits.scalar_type() != torch::kFloat32) {
    return false;
  }
  const torch::DeviceGuard device_guard(logits.device());
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  constexpr int32_t kWordsPerBlock = 32;  // 8 warps * 4 words/warp
  const dim3 grid(
      static_cast<uint32_t>((words + kWordsPerBlock - 1) / kWordsPerBlock),
      static_cast<uint32_t>(batch));
  auto launch_typed = [&](auto* lptr) {
    using Scalar = std::remove_pointer_t<decltype(lptr)>;
    if (bitmask.scalar_type() == torch::kInt32) {
      apply_token_bitmask_inplace_grid_kernel<Scalar, int32_t>
          <<<grid, 256, 0, stream>>>(lptr,
                                     bitmask.data_ptr<int32_t>(),
                                     static_cast<int32_t>(vocab),
                                     static_cast<int32_t>(words),
                                     disallowed_mask);
    } else {
      apply_token_bitmask_inplace_grid_kernel<Scalar, int64_t>
          <<<grid, 256, 0, stream>>>(lptr,
                                     bitmask.data_ptr<int64_t>(),
                                     static_cast<int32_t>(vocab),
                                     static_cast<int32_t>(words),
                                     disallowed_mask);
    }
  };
  if (logits.scalar_type() == torch::kBFloat16) {
    launch_typed(
        reinterpret_cast<__mt_bfloat16*>(logits.data_ptr<at::BFloat16>()));
  } else if (logits.scalar_type() == torch::kFloat16) {
    launch_typed(reinterpret_cast<__half*>(logits.data_ptr<at::Half>()));
  } else {
    launch_typed(logits.data_ptr<float>());
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return true;
}

}  // namespace xllm::kernel::musa
