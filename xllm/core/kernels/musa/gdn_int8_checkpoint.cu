/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <glog/logging.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

#include "core/kernels/musa/gdn_int8_checkpoint.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kQuantThreads = 128;
constexpr int32_t kConvCopyThreads = 256;
// Symmetric int8 quantization uses [-127, 127], leaving -128 as a sentinel for
// non-finite (NaN / ±Inf) SSM entries.
constexpr int8_t kNonFiniteQuantSentinel = -128;
constexpr int32_t kQuietNaNBits = 0x7fc00000;
// Exact representable finite maxima for FP16 (65504) and BF16 (0x7F7F0000).
constexpr float kMaxFiniteFp16 = 0x1.ffcp+15f;
constexpr float kMaxFiniteBf16 = 0x1.fep+127f;

bool validate_device_tensor(const torch::Tensor& tensor,
                            const torch::Device& device,
                            torch::ScalarType expected_dtype,
                            torch::IntArrayRef expected_sizes,
                            const char* name) {
  if (!tensor.defined() || !tensor.is_contiguous() ||
      tensor.device() != device || tensor.scalar_type() != expected_dtype ||
      tensor.sizes() != expected_sizes) {
    LOG(ERROR) << "Invalid MUSA GDN int8 checkpoint buffer '" << name << "'";
    return false;
  }
  return true;
}

template <typename T>
__device__ __forceinline__ float ssm_to_float(T value);

template <>
__device__ __forceinline__ float ssm_to_float<float>(float value) {
  return value;
}

template <>
__device__ __forceinline__ float ssm_to_float<__nv_bfloat16>(
    __nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <>
__device__ __forceinline__ float ssm_to_float<__half>(__half value) {
  return __half2float(value);
}

template <typename T>
__device__ __forceinline__ T float_to_ssm(float value);

template <>
__device__ __forceinline__ float float_to_ssm<float>(float value) {
  return value;
}

template <>
__device__ __forceinline__ __nv_bfloat16
float_to_ssm<__nv_bfloat16>(float value) {
  if (isfinite(value)) {
    value = fminf(fmaxf(value, -kMaxFiniteBf16), kMaxFiniteBf16);
  }
  return __float2bfloat16_rn(value);
}

template <>
__device__ __forceinline__ __half float_to_ssm<__half>(float value) {
  if (isfinite(value)) {
    value = fminf(fmaxf(value, -kMaxFiniteFp16), kMaxFiniteFp16);
  }
  return __float2half_rn(value);
}

template <typename SsmT>
__global__ void quantize_ssm_to_int8_kernel(
    const uint64_t* __restrict__ ssm_ptrs,
    int8_t* __restrict__ qdata,
    __nv_bfloat16* __restrict__ scales,
    int64_t num_ckpt_slots,
    int64_t num_heads,
    int64_t head_v_dim,
    int64_t head_k_dim,
    int64_t active_row,
    int64_t ckpt_slot) {
  const int64_t layer = static_cast<int64_t>(blockIdx.y);
  const int64_t head = static_cast<int64_t>(blockIdx.x);
  const int64_t head_elems = head_v_dim * head_k_dim;
  const int64_t slot_elems = num_heads * head_elems;
  const SsmT* __restrict__ src =
      reinterpret_cast<const SsmT*>(ssm_ptrs[layer]) + active_row * slot_elems +
      head * head_elems;
  int8_t* __restrict__ dst_q =
      qdata +
      ((layer * num_ckpt_slots + ckpt_slot) * num_heads + head) * head_elems;
  __nv_bfloat16* __restrict__ dst_scale =
      scales +
      ((layer * num_ckpt_slots + ckpt_slot) * num_heads + head) * head_k_dim;

  for (int64_t k = static_cast<int64_t>(threadIdx.x); k < head_k_dim;
       k += static_cast<int64_t>(blockDim.x)) {
    float amax = 0.0f;
    for (int64_t v = 0; v < head_v_dim; ++v) {
      const float val = ssm_to_float(src[v * head_k_dim + k]);
      if (isfinite(val)) {
        amax = fmaxf(amax, fabsf(val));
      }
    }
    const float raw_scale = fmaxf(amax, 1e-8f) / 127.0f;
    const __nv_bfloat16 scale_bf16 = __float2bfloat16_rn(raw_scale);
    float q_scale = __bfloat162float(scale_bf16);
    if (q_scale < 1e-12f) {
      q_scale = 1e-12f;
    }
    const float inv_scale = 1.0f / q_scale;
    dst_scale[k] = scale_bf16;
    for (int64_t v = 0; v < head_v_dim; ++v) {
      const float val = ssm_to_float(src[v * head_k_dim + k]);
      if (!isfinite(val)) {
        dst_q[v * head_k_dim + k] = kNonFiniteQuantSentinel;
        continue;
      }
      float qf = nearbyintf(val * inv_scale);
      qf = fminf(fmaxf(qf, -127.0f), 127.0f);
      dst_q[v * head_k_dim + k] = static_cast<int8_t>(qf);
    }
  }
}

template <typename SsmT>
__global__ void dequantize_ssm_from_int8_kernel(
    const uint64_t* __restrict__ ssm_ptrs,
    const int8_t* __restrict__ qdata,
    const __nv_bfloat16* __restrict__ scales,
    int64_t num_ckpt_slots,
    int64_t num_heads,
    int64_t head_v_dim,
    int64_t head_k_dim,
    int64_t active_row,
    int64_t ckpt_slot) {
  const int64_t layer = static_cast<int64_t>(blockIdx.y);
  const int64_t head = static_cast<int64_t>(blockIdx.x);
  const int64_t head_elems = head_v_dim * head_k_dim;
  const int64_t slot_elems = num_heads * head_elems;
  SsmT* __restrict__ dst = reinterpret_cast<SsmT*>(ssm_ptrs[layer]) +
                           active_row * slot_elems + head * head_elems;
  const int8_t* __restrict__ src_q =
      qdata +
      ((layer * num_ckpt_slots + ckpt_slot) * num_heads + head) * head_elems;
  const __nv_bfloat16* __restrict__ src_scale =
      scales +
      ((layer * num_ckpt_slots + ckpt_slot) * num_heads + head) * head_k_dim;

  for (int64_t k = static_cast<int64_t>(threadIdx.x); k < head_k_dim;
       k += static_cast<int64_t>(blockDim.x)) {
    const float q_scale = __bfloat162float(src_scale[k]);
    for (int64_t v = 0; v < head_v_dim; ++v) {
      const int8_t q = src_q[v * head_k_dim + k];
      if (q == kNonFiniteQuantSentinel) {
        dst[v * head_k_dim + k] =
            float_to_ssm<SsmT>(__int_as_float(kQuietNaNBits));
        continue;
      }
      const float q_val = static_cast<float>(q);
      float val = q_val * q_scale;
      if (isfinite(q_scale) && !isfinite(val)) {
        const float sign = (q_val >= 0.0f) == (q_scale >= 0.0f) ? 1.0f : -1.0f;
        val = copysignf(FLT_MAX, sign);
      }
      dst[v * head_k_dim + k] = float_to_ssm<SsmT>(val);
    }
  }
}

__global__ void copy_conv_slot_kernel(const uint64_t* __restrict__ conv_ptrs,
                                      uint16_t* __restrict__ conv_ckpt,
                                      int64_t num_ckpt_slots,
                                      int64_t conv_elems_per_slot,
                                      int64_t active_slot,
                                      int64_t ckpt_slot,
                                      bool to_ckpt) {
  const int64_t layer = static_cast<int64_t>(blockIdx.y);
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
      static_cast<int64_t>(threadIdx.x);
  if (idx >= conv_elems_per_slot) {
    return;
  }
  uint16_t* __restrict__ active_ptr =
      reinterpret_cast<uint16_t*>(conv_ptrs[layer]) +
      active_slot * conv_elems_per_slot;
  uint16_t* __restrict__ ckpt_ptr =
      conv_ckpt + (layer * num_ckpt_slots + ckpt_slot) * conv_elems_per_slot;
  if (to_ckpt) {
    ckpt_ptr[idx] = active_ptr[idx];
  } else {
    active_ptr[idx] = ckpt_ptr[idx];
  }
}

template <typename SsmT>
void launch_quantize(const GdnInt8CheckpointBuffers& buffers,
                     int64_t ssm_row,
                     int64_t ckpt_slot,
                     cudaStream_t stream) {
  const dim3 grid(static_cast<uint32_t>(buffers.num_heads()),
                  static_cast<uint32_t>(buffers.num_layers()));
  quantize_ssm_to_int8_kernel<SsmT><<<grid, kQuantThreads, 0, stream>>>(
      reinterpret_cast<const uint64_t*>(
          buffers.d_ssm_ptrs().data_ptr<int64_t>()),
      buffers.qdata().data_ptr<int8_t>(),
      reinterpret_cast<__nv_bfloat16*>(buffers.scale().data_ptr()),
      buffers.num_ckpt_slots(),
      buffers.num_heads(),
      buffers.head_v_dim(),
      buffers.head_k_dim(),
      ssm_row,
      ckpt_slot);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename SsmT>
void launch_dequantize(const GdnInt8CheckpointBuffers& buffers,
                       int64_t ssm_row,
                       int64_t ckpt_slot,
                       cudaStream_t stream) {
  const dim3 grid(static_cast<uint32_t>(buffers.num_heads()),
                  static_cast<uint32_t>(buffers.num_layers()));
  dequantize_ssm_from_int8_kernel<SsmT><<<grid, kQuantThreads, 0, stream>>>(
      reinterpret_cast<const uint64_t*>(
          buffers.d_ssm_ptrs().data_ptr<int64_t>()),
      buffers.qdata().data_ptr<int8_t>(),
      reinterpret_cast<const __nv_bfloat16*>(buffers.scale().data_ptr()),
      buffers.num_ckpt_slots(),
      buffers.num_heads(),
      buffers.head_v_dim(),
      buffers.head_k_dim(),
      ssm_row,
      ckpt_slot);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_conv_copy(const GdnInt8CheckpointBuffers& buffers,
                      int64_t active_slot,
                      int64_t ckpt_slot,
                      bool to_ckpt,
                      cudaStream_t stream) {
  const int64_t blocks_x =
      (buffers.conv_elems_per_slot() + kConvCopyThreads - 1) / kConvCopyThreads;
  const dim3 grid(static_cast<uint32_t>(blocks_x),
                  static_cast<uint32_t>(buffers.num_layers()));
  copy_conv_slot_kernel<<<grid, kConvCopyThreads, 0, stream>>>(
      reinterpret_cast<const uint64_t*>(
          buffers.d_conv_ptrs().data_ptr<int64_t>()),
      reinterpret_cast<uint16_t*>(buffers.conv_ckpt().data_ptr()),
      buffers.num_ckpt_slots(),
      buffers.conv_elems_per_slot(),
      active_slot,
      ckpt_slot,
      to_ckpt);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void validate_slot_bounds(const GdnInt8CheckpointBuffers& buffers,
                          int32_t active_slot,
                          int32_t ckpt_slot) {
  CHECK_GT(active_slot, 0);
  CHECK_LT(active_slot, buffers.num_active_slots());
  CHECK_GE(ckpt_slot, 0);
  CHECK_LT(ckpt_slot, buffers.num_ckpt_slots());
}

}  // namespace

std::optional<GdnInt8CheckpointBuffers> GdnInt8CheckpointBuffers::create(
    GdnInt8CheckpointLayout layout) {
  if (layout.ssm_checkpoint_stride != 1) {
    LOG(ERROR) << "MUSA GDN int8 checkpoint kernel only supports single-row "
                  "SSM slots (ssm_checkpoint_stride == 1), got "
               << layout.ssm_checkpoint_stride;
    return std::nullopt;
  }
  if (layout.device.type() != torch::kPrivateUse1 ||
      !layout.device.has_index() || layout.num_layers <= 0 ||
      layout.num_active_slots <= 1 || layout.num_ckpt_slots <= 0 ||
      layout.num_heads <= 0 || layout.head_v_dim <= 0 ||
      layout.head_k_dim <= 0 || layout.conv_elems_per_slot <= 0) {
    LOG(ERROR) << "Invalid MUSA GDN int8 checkpoint geometry";
    return std::nullopt;
  }
  if (layout.ssm_dtype != torch::kFloat32 &&
      layout.ssm_dtype != torch::kBFloat16 &&
      layout.ssm_dtype != torch::kFloat16) {
    LOG(ERROR) << "Unsupported GDN SSM dtype for int8 checkpoint: "
               << layout.ssm_dtype;
    return std::nullopt;
  }
  if (!validate_device_tensor(layout.qdata,
                              layout.device,
                              torch::kInt8,
                              {layout.num_layers,
                               layout.num_ckpt_slots,
                               layout.num_heads,
                               layout.head_v_dim,
                               layout.head_k_dim},
                              "qdata") ||
      !validate_device_tensor(layout.scale,
                              layout.device,
                              torch::kBFloat16,
                              {layout.num_layers,
                               layout.num_ckpt_slots,
                               layout.num_heads,
                               layout.head_k_dim},
                              "scale") ||
      !validate_device_tensor(layout.conv_ckpt,
                              layout.device,
                              torch::kBFloat16,
                              {layout.num_layers,
                               layout.num_ckpt_slots,
                               layout.conv_elems_per_slot},
                              "conv_ckpt") ||
      !validate_device_tensor(layout.d_ssm_ptrs,
                              layout.device,
                              torch::kLong,
                              {layout.num_layers},
                              "d_ssm_ptrs") ||
      !validate_device_tensor(layout.d_conv_ptrs,
                              layout.device,
                              torch::kLong,
                              {layout.num_layers},
                              "d_conv_ptrs")) {
    return std::nullopt;
  }
  return GdnInt8CheckpointBuffers(std::move(layout));
}

void launch_gdn_int8_checkpoint_store(const GdnInt8CheckpointBuffers& buffers,
                                      int32_t active_slot,
                                      int32_t ckpt_slot) {
  validate_slot_bounds(buffers, active_slot, ckpt_slot);
  const at::cuda::OptionalCUDAGuard device_guard(buffers.device());
  cudaStream_t stream =
      c10::cuda::getCurrentCUDAStream(buffers.device().index());
  const int64_t ssm_row = static_cast<int64_t>(active_slot);
  if (buffers.ssm_dtype() == torch::kFloat32) {
    launch_quantize<float>(buffers, ssm_row, ckpt_slot, stream);
  } else if (buffers.ssm_dtype() == torch::kBFloat16) {
    launch_quantize<__nv_bfloat16>(buffers, ssm_row, ckpt_slot, stream);
  } else {
    launch_quantize<__half>(buffers, ssm_row, ckpt_slot, stream);
  }
  launch_conv_copy(buffers, active_slot, ckpt_slot, /*to_ckpt=*/true, stream);
}

void launch_gdn_int8_checkpoint_restore(const GdnInt8CheckpointBuffers& buffers,
                                        int32_t active_slot,
                                        int32_t ckpt_slot) {
  validate_slot_bounds(buffers, active_slot, ckpt_slot);
  const at::cuda::OptionalCUDAGuard device_guard(buffers.device());
  cudaStream_t stream =
      c10::cuda::getCurrentCUDAStream(buffers.device().index());
  const int64_t ssm_row = static_cast<int64_t>(active_slot);
  if (buffers.ssm_dtype() == torch::kFloat32) {
    launch_dequantize<float>(buffers, ssm_row, ckpt_slot, stream);
  } else if (buffers.ssm_dtype() == torch::kBFloat16) {
    launch_dequantize<__nv_bfloat16>(buffers, ssm_row, ckpt_slot, stream);
  } else {
    launch_dequantize<__half>(buffers, ssm_row, ckpt_slot, stream);
  }
  launch_conv_copy(buffers, active_slot, ckpt_slot, /*to_ckpt=*/false, stream);
}

}  // namespace xllm::kernel::musa
