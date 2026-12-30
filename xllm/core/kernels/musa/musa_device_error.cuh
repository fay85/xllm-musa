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

#include <cstdint>

namespace xllm::kernel::musa {

__device__ __forceinline__ void musa_report_device_error() {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  // On MP31 (mcc 5.1.0), both __trap() and __musa_trap() inflate
  // localSizeBytes to 16 KiB/thread (~1 MiB * blockDim per graph executable in
  // musaGraphInstantiate), and __brkpt() fails to compile. Trigger
  // musaErrorIllegalAddress (700) with 0B stack; callers must also skip invalid
  // address calculations and memory ops via continue/return while keeping
  // collective barriers convergent.
  *reinterpret_cast<volatile int32_t*>(static_cast<uintptr_t>(0)) = 0;
#else
  __trap();
#endif
}

}  // namespace xllm::kernel::musa
