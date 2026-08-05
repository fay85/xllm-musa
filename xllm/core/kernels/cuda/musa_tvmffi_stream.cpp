/* Copyright 2025 The xLLM Authors. All Rights Reserved.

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

#include "musa_tvmffi_stream.h"

#include <glog/logging.h>
#include <tvm/ffi/extra/c_env_api.h>

#if defined(XLLM_TORCH_MUSA)
#include <torch_musa/csrc/core/MUSAEvent.h>
#include <torch_musa/csrc/core/MUSAGuard.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <array>
#include <cstdlib>
#include <optional>
#include <string>

namespace xllm::kernel::cuda {
namespace {

c10::musa::MUSAStream& get_or_create_tvmffi_musa_stream(
    c10::DeviceIndex device_index) {
  static thread_local std::array<std::optional<c10::musa::MUSAStream>, 8> slots;
  TORCH_CHECK(device_index >= 0 &&
                  device_index < static_cast<c10::DeviceIndex>(slots.size()),
              "invalid MUSA device index: ", device_index);
  std::optional<c10::musa::MUSAStream>& slot =
      slots[static_cast<size_t>(device_index)];
  if (!slot.has_value()) {
    static const bool high_priority = []() {
      const char* env = std::getenv("XLLM_MUSA_TVMFFI_HIGH_PRIORITY");
      return env != nullptr && std::string(env) != "0" &&
             std::string(env) != "false" && std::string(env) != "FALSE";
    }();
    slot = c10::musa::getStreamFromPool(high_priority, device_index);
    LOG_FIRST_N(INFO, 8) << "[tvmffi.stream] pooled MUSA stream created dev="
                         << device_index
                         << " high_priority=" << high_priority;
  }
  return slot.value();
}

at::musa::MUSAEvent& get_or_create_stream_event(
    c10::DeviceIndex device_index,
    std::array<std::optional<at::musa::MUSAEvent>, 8>& slots) {
  TORCH_CHECK(device_index >= 0 &&
                  device_index < static_cast<c10::DeviceIndex>(slots.size()),
              "invalid MUSA device index: ", device_index);
  auto& slot = slots[static_cast<size_t>(device_index)];
  if (!slot.has_value()) {
    slot.emplace(musaEventDisableTiming);
  }
  return slot.value();
}

at::musa::MUSAEvent& get_or_create_ffi_completion_event(
    c10::DeviceIndex device_index) {
  static thread_local std::array<std::optional<at::musa::MUSAEvent>, 8> slots;
  return get_or_create_stream_event(device_index, slots);
}

void set_tvmffi_stream_handle(c10::DeviceIndex device_index, void* stream) {
  constexpr int32_t kDlCuda = 2;
  constexpr int32_t kDlExtDev = 12;
  for (const int32_t device_type : {kDlCuda, kDlExtDev}) {
    void* original_stream = nullptr;
    const int rc = TVMFFIEnvSetStream(device_type, device_index, stream,
                                      &original_stream);
    if (rc != 0) {
      LOG(WARNING) << "[tvmffi.stream] failed to set stream, rc=" << rc
                   << " dev_type=" << device_type << " dev=" << device_index;
    }
  }
}

}  // namespace

void bind_musa_tvmffi_stream(const torch::Device& device) {
  if (!is_torch_musa_device(device)) {
    return;
  }
  c10::musa::MUSAGuard device_guard(device.index());
  c10::musa::MUSAStream& musa_stream =
      get_or_create_tvmffi_musa_stream(device.index());
  // Do not call setCurrentMUSAStream here: torch compute stays on the default
  // stream via the CUDA-to-MUSA dispatch bridge. Only Mate/TVM-FFI uses the
  // pooled non-default stream (required on S5000).
  void* const stream = reinterpret_cast<void*>(musa_stream.stream());
  if (stream == nullptr) {
    LOG(ERROR) << "[tvmffi.stream] pooled MUSA stream handle is null on "
               << device;
    return;
  }
  set_tvmffi_stream_handle(device.index(), stream);
}

void bind_musa_tvmffi_current_stream(const torch::Device& device) {
  if (!is_torch_musa_device(device)) {
    return;
  }
  c10::musa::MUSAGuard device_guard(device.index());
  const c10::musa::MUSAStream musa_stream =
      c10::musa::getCurrentMUSAStream(device.index());
  // A nullptr handle denotes the valid MUSA default stream. Always update the
  // FFI TLS entry so a previous pooled-stream binding cannot remain active.
  void* const stream = reinterpret_cast<void*>(musa_stream.stream());
  set_tvmffi_stream_handle(device.index(), stream);
}

void* get_musa_tvmffi_stream_handle(const torch::Device& device) {
  if (!is_torch_musa_device(device)) {
    return nullptr;
  }
  c10::musa::MUSAGuard device_guard(device.index());
  return reinterpret_cast<void*>(
      get_or_create_tvmffi_musa_stream(device.index()).stream());
}

void wait_musa_ffi_stream_for_current(const torch::Device& device) {
  if (!is_torch_musa_device(device)) {
    return;
  }
  static thread_local std::array<std::optional<at::musa::MUSAEvent>, 8>
      events;
  c10::musa::MUSAGuard device_guard(device.index());
  auto& event = get_or_create_stream_event(device.index(), events);
  event.record(c10::musa::getCurrentMUSAStream(device.index()));
  event.block(get_or_create_tvmffi_musa_stream(device.index()));
}

void record_musa_ffi_completion_event(const torch::Device& device) {
  if (!is_torch_musa_device(device)) {
    return;
  }
  c10::musa::MUSAGuard device_guard(device.index());
  auto& event = get_or_create_ffi_completion_event(device.index());
  event.record(get_or_create_tvmffi_musa_stream(device.index()));
}

void wait_current_musa_stream_for_recorded_ffi_event(
    const torch::Device& device) {
  if (!is_torch_musa_device(device)) {
    return;
  }
  c10::musa::MUSAGuard device_guard(device.index());
  auto& event = get_or_create_ffi_completion_event(device.index());
  event.block(c10::musa::getCurrentMUSAStream(device.index()));
}

void wait_current_musa_stream_for_ffi(const torch::Device& device) {
  record_musa_ffi_completion_event(device);
  wait_current_musa_stream_for_recorded_ffi_event(device);
}

void sync_current_musa_stream(const torch::Device& device) {
  if (!is_torch_musa_device(device)) {
    return;
  }
  c10::musa::MUSAGuard device_guard(device.index());
  c10::musa::getCurrentMUSAStream(device.index()).synchronize();
}

void sync_musa_ffi_stream(const torch::Device& device) {
  if (!is_torch_musa_device(device)) {
    return;
  }
  c10::musa::MUSAGuard device_guard(device.index());
  get_or_create_tvmffi_musa_stream(device.index()).synchronize();
}

MusaTvmffiStreamGuard::MusaTvmffiStreamGuard(const torch::Device& device)
    : device_(device), active_(is_torch_musa_device(device)) {
  if (!active_) {
    return;
  }
  sync_current_musa_stream(device_);
  bind_musa_tvmffi_stream(device_);
}

MusaTvmffiStreamGuard::~MusaTvmffiStreamGuard() {
  if (!active_) {
    return;
  }
  sync_musa_ffi_stream(device_);
}

}  // namespace xllm::kernel::cuda

#else  // defined(XLLM_TORCH_MUSA)

namespace xllm::kernel::cuda {

void bind_musa_tvmffi_stream(const torch::Device& /*device*/) {}

void bind_musa_tvmffi_current_stream(const torch::Device& /*device*/) {}

void* get_musa_tvmffi_stream_handle(const torch::Device& /*device*/) {
  return nullptr;
}

void wait_musa_ffi_stream_for_current(const torch::Device& /*device*/) {}

void record_musa_ffi_completion_event(const torch::Device& /*device*/) {}

void wait_current_musa_stream_for_recorded_ffi_event(
    const torch::Device& /*device*/) {}

void wait_current_musa_stream_for_ffi(const torch::Device& /*device*/) {}

void sync_current_musa_stream(const torch::Device& /*device*/) {}

void sync_musa_ffi_stream(const torch::Device& /*device*/) {}

MusaTvmffiStreamGuard::MusaTvmffiStreamGuard(const torch::Device& /*device*/) {}

MusaTvmffiStreamGuard::~MusaTvmffiStreamGuard() {}

}  // namespace xllm::kernel::cuda

#endif  // defined(XLLM_TORCH_MUSA)
