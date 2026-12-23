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

#include <c10/core/Device.h>
#include <glog/logging.h>
#include <musa_runtime_api.h>

#include <array>
#include <atomic>
#include <cstdint>

namespace xllm::kernel::musa {

inline constexpr int32_t kDefaultMusaMpCount = 56;
inline constexpr int32_t kS5000FullMpCount = 60;
inline constexpr int32_t kMaxCachedMusaDevices = 16;

inline int32_t query_musa_mp_count_or_default(int32_t device_index) {
  int32_t mp_count = 0;
  const musaError_t err = musaDeviceGetAttribute(
      &mp_count, musaDevAttrMultiProcessorCount, device_index);
  if (err == musaSuccess && mp_count > 0) {
    return mp_count;
  }
  if (err != musaSuccess) {
    (void)musaGetLastError();
  }
  LOG_FIRST_N(WARNING, 1)
      << "musaDeviceGetAttribute(MultiProcessorCount) failed on device "
      << device_index << ": err=" << static_cast<int32_t>(err)
      << ", mp_count=" << mp_count << ", falling back to "
      << kDefaultMusaMpCount;
  return 0;
}

inline int32_t get_musa_mp_count(int32_t device_index) {
  if (device_index < 0) {
    int current_device = 0;
    const musaError_t err = musaGetDevice(&current_device);
    if (err != musaSuccess || current_device < 0) {
      if (err != musaSuccess) {
        (void)musaGetLastError();
      }
      LOG_FIRST_N(WARNING, 1)
          << "musaGetDevice failed: err=" << static_cast<int32_t>(err)
          << ", falling back to " << kDefaultMusaMpCount;
      return kDefaultMusaMpCount;
    }
    device_index = current_device;
  }
  if (device_index >= kMaxCachedMusaDevices) {
    const int32_t queried = query_musa_mp_count_or_default(device_index);
    return queried > 0 ? queried : kDefaultMusaMpCount;
  }
  // Intentionally immortal: MUSA driver teardown may precede atexit().
  static auto* const cache =
      new std::array<std::atomic<int32_t>, kMaxCachedMusaDevices>{};
  const int32_t cached = (*cache)[device_index].load(std::memory_order_relaxed);
  if (cached > 0) {
    return cached;
  }
  const int32_t queried = query_musa_mp_count_or_default(device_index);
  if (queried > 0) {
    (*cache)[device_index].store(queried, std::memory_order_relaxed);
    return queried;
  }
  return kDefaultMusaMpCount;
}

inline int32_t get_musa_mp_count(const c10::Device& device) {
  return get_musa_mp_count(static_cast<int32_t>(device.index()));
}

}  // namespace xllm::kernel::musa
