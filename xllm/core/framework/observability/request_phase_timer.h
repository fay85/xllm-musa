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

#include <chrono>
#include <cstdint>

namespace xllm {

// A copy can continue timing on another thread in this process.
// Disabled timers skip clock reads.
class RequestPhaseTimer final {
 public:
  explicit RequestPhaseTimer(bool enabled)
      : enabled_(enabled),
        start_(enabled ? Clock::now() : Clock::time_point{}) {}

  bool enabled() const { return enabled_; }

  // Return the interval since construction or the preceding mark.
  int64_t mark_us() {
    if (!enabled_) {
      return 0;
    }
    const auto now = Clock::now();
    const auto elapsed = now - start_;
    start_ = now;
    return std::chrono::duration_cast<std::chrono::microseconds>(elapsed)
        .count();
  }

 private:
  using Clock = std::chrono::steady_clock;
  bool enabled_;
  Clock::time_point start_;
};

}  // namespace xllm
