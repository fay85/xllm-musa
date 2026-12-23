/* Copyright 2026 The xLLM Authors.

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

#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/BFloat16.h>
#include <glog/logging.h>
#include <musa_runtime.h>

#include <type_traits>

#include "core/kernels/musa/musa_device_utils.h"

namespace xllm::kernel::musa {

using XLLMDeviceGuard = c10::DeviceGuard;
using XLLMOptionalDeviceGuard = c10::OptionalDeviceGuard;

inline musaStream_t current_musa_stream(const c10::Device& device) {
  // This target is compiled through MusaMapping. ATen producers select their
  // current execution stream through the CUDA compatibility API; use the same
  // API here so kernels share the exact stream with upstream/downstream ops.
  return at::cuda::getCurrentCUDAStream(device.index()).stream();
}

inline void check_musa_kernel_launch(const char* operation) {
  const musaError_t status = musaGetLastError();
  CHECK(status == musaSuccess)
      << operation << " failed: " << musaGetErrorString(status);
}

template <typename Scalar>
__device__ float musa_convert_to_float(Scalar value) {
  return static_cast<float>(value);
}

}  // namespace xllm::kernel::musa
