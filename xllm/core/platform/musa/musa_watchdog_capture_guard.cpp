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

#include "core/platform/musa/musa_watchdog_capture_guard.h"

#include <dlfcn.h>
#include <musa_runtime_api.h>
#include <pthread.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace xllm::musa_capture_guard {
namespace {

std::atomic<int> g_active_captures{0};
thread_local int tls_capture_depth = 0;

using EventQueryFn = musaError_t (*)(musaEvent_t);
using ExchangeCaptureModeFn = musaError_t (*)(musaStreamCaptureMode*);

bool guard_enabled() noexcept {
  static const bool enabled = []() noexcept {
    const char* env = std::getenv("XLLM_MUSA_WATCHDOG_CAPTURE_GUARD");
    if (env == nullptr || env[0] == '\0') {
      return true;
    }
    return !(env[0] == '0' && env[1] == '\0');
  }();
  return enabled;
}

template <typename Fn>
Fn resolve_musart_symbol(const char* name, Fn self_fn) noexcept {
  Fn fn = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, name));
  if (fn != nullptr && fn != self_fn) {
    return fn;
  }
  static constexpr const char* kMusartCandidates[] = {
      "libmusart.so.5", "libmusart.so.4", "libmusart.so"};
  for (const char* lib : kMusartCandidates) {
    void* handle = dlopen(lib, RTLD_LAZY | RTLD_NOLOAD);
    if (handle != nullptr) {
      fn = reinterpret_cast<Fn>(dlsym(handle, name));
      if (fn != nullptr && fn != self_fn) {
        return fn;
      }
    }
  }
  return nullptr;
}

EventQueryFn get_real_musa_event_query() noexcept {
  static const EventQueryFn fn =
      resolve_musart_symbol<EventQueryFn>("musaEventQuery", &musaEventQuery);
  return fn;
}

ExchangeCaptureModeFn get_real_exchange_capture_mode() noexcept {
  static const ExchangeCaptureModeFn fn =
      resolve_musart_symbol<ExchangeCaptureModeFn>(
          "musaThreadExchangeStreamCaptureMode", nullptr);
  return fn;
}

bool is_mccl_watchdog_thread() noexcept {
  char name[32] = {0};
  if (pthread_getname_np(pthread_self(), name, sizeof(name)) != 0) {
    return false;
  }
  // Covers ProcessGroupMCCL's watchdog thread ("pt_mccl_watchdg") across
  // torch_musa 2.7 (4.3.x) and 2.9 (5.x).
  return std::strncmp(name, "pt_mccl_", 8) == 0;
}

}  // namespace

void ensure_linked() noexcept {
  // Touch symbol resolver address without forcing dlopen at call time; the
  // non-inline call itself guarantees this TU is linked from libplatform.a.
  asm volatile("" ::: "memory");
}

void enter_graph_capture() noexcept {
  ++tls_capture_depth;
  g_active_captures.fetch_add(1, std::memory_order_acq_rel);
}

void exit_graph_capture() noexcept {
  if (tls_capture_depth > 0) {
    --tls_capture_depth;
  }
  const int prev = g_active_captures.fetch_sub(1, std::memory_order_acq_rel);
  if (prev <= 0) {
    g_active_captures.store(0, std::memory_order_release);
  }
}

}  // namespace xllm::musa_capture_guard

extern "C" __attribute__((visibility("default"))) musaError_t musaEventQuery(
    musaEvent_t event) {
  using namespace xllm::musa_capture_guard;
  const auto real_query = get_real_musa_event_query();
  if (__builtin_expect(real_query == nullptr, 0)) {
    return musaErrorInvalidValue;
  }
  if (__builtin_expect(!guard_enabled(), 0)) {
    return real_query(event);
  }

  // Layer 1: Permanently promote ProcessGroupMCCL's watchdog thread
  // ("pt_mccl_watchdg") to musaStreamCaptureModeThreadLocal on its first
  // musaEventQuery(). The watchdog thread never captures streams itself, so
  // its thread-local capture count stays 0 while protecting musaEventQuery()
  // and any subsequent MUSA calls on that thread even if a graph capture runs
  // outside MusaGraphHandle.
  // State: 0 = unknown, 1 = non-watchdog thread, 2 = promoted watchdog thread.
  static thread_local int8_t tls_watchdog_state = 0;
  if (__builtin_expect(tls_watchdog_state == 0, 0)) {
    if (is_mccl_watchdog_thread()) {
      const auto real_exch = get_real_exchange_capture_mode();
      musaStreamCaptureMode mode = musaStreamCaptureModeThreadLocal;
      if (real_exch != nullptr && real_exch(&mode) == musaSuccess) {
        tls_watchdog_state = 2;
      }
    } else {
      tls_watchdog_state = 1;
    }
  }
  if (__builtin_expect(tls_watchdog_state == 2, 0)) {
    return real_query(event);
  }

  // Fast path: no active xLLM MUSA Graph capture, or called on the capturing
  // thread itself (preserve strict capture violation reporting on the
  // capturing thread).
  if (__builtin_expect(
          g_active_captures.load(std::memory_order_acquire) == 0 ||
              tls_capture_depth > 0,
          1)) {
    return real_query(event);
  }

  // Layer 2: Fallback for any other non-capturing background thread querying
  // an event during an active xLLM MUSA Graph capture window (e.g., if a
  // future torch_musa renames the watchdog thread or uses another cleanup
  // thread). Temporarily scope musaStreamCaptureModeThreadLocal.
  const auto real_exch = get_real_exchange_capture_mode();
  musaStreamCaptureMode saved = musaStreamCaptureModeThreadLocal;
  const bool swapped =
      (real_exch != nullptr && real_exch(&saved) == musaSuccess);
  const musaError_t err = real_query(event);
  if (swapped && saved != musaStreamCaptureModeThreadLocal) {
    (void)real_exch(&saved);
  }
  return err;
}
