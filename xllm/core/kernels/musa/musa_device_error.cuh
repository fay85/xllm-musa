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
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ == 310 &&             \
    defined(__MUSACC_VER_MAJOR__) && __MUSACC_VER_MAJOR__ == 5 && \
    defined(__MUSACC_VER_MINOR__) && __MUSACC_VER_MINOR__ == 1 && \
    defined(__MUSACC_VER_PATCHLEVEL__) && __MUSACC_VER_PATCHLEVEL__ == 0
  // Verified workaround scoped strictly to MP31 + mcc 5.1.0: __trap() lowers
  // to __musa_trap() with 16 KiB/thread localSizeBytes (~1 MiB * blockDim per
  // graph executable in musaGraphInstantiate), __brkpt() fails in the backend,
  // and __assertfail() is commented out in clang's MUSA wrapper. Trigger
  // musaErrorIllegalAddress (700) with 0B stack; callers must also skip invalid
  // address calculations and memory ops via continue/return while keeping
  // collective barriers convergent.
  *reinterpret_cast<volatile int32_t*>(static_cast<uintptr_t>(0)) = 0;
#else
  __trap();
#endif
}

}  // namespace xllm::kernel::musa
