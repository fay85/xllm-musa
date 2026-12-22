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

#pragma once

namespace xllm::musa_capture_guard {

// Anchors musa_watchdog_capture_guard.cpp into the final executable/DSO so
// that the exported musaEventQuery interposer is always linked in.
void ensure_linked() noexcept;

// Marks entry/exit of a MUSA Graph stream-capture window on the calling thread.
// Non-capturing background threads (such as ProcessGroupMCCL's watchdog thread)
// calling musaEventQuery during this window are switched to
// musaStreamCaptureModeThreadLocal so the MUSA driver neither returns
// musaErrorStreamCaptureUnsupported nor invalidates the active capture.
void enter_graph_capture() noexcept;
void exit_graph_capture() noexcept;

class ScopedGraphCaptureGuard final {
 public:
  ScopedGraphCaptureGuard() noexcept : active_(true) { enter_graph_capture(); }
  ~ScopedGraphCaptureGuard() { release(); }

  ScopedGraphCaptureGuard(const ScopedGraphCaptureGuard&) = delete;
  ScopedGraphCaptureGuard& operator=(const ScopedGraphCaptureGuard&) = delete;

  void release() noexcept {
    if (active_) {
      active_ = false;
      exit_graph_capture();
    }
  }

 private:
  bool active_ = false;
};

}  // namespace xllm::musa_capture_guard
