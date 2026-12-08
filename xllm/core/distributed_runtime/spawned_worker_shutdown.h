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

#include <sys/types.h>

#include <chrono>
#include <cstdint>
#include <vector>

namespace xllm {

class SpawnedWorkerShutdown final {
 public:
  explicit SpawnedWorkerShutdown(
      std::vector<pid_t> owned_children,
      std::chrono::milliseconds timeout = std::chrono::seconds(15));

  SpawnedWorkerShutdown(const SpawnedWorkerShutdown&) = delete;
  SpawnedWorkerShutdown& operator=(const SpawnedWorkerShutdown&) = delete;

  bool wait();

 private:
  void signal_remaining(int32_t signal);
  void reap_until(std::chrono::steady_clock::time_point deadline);
  void reap_exited();

  std::vector<pid_t> children_;
  std::chrono::steady_clock::time_point deadline_;
  bool clean_ = true;
};

}  // namespace xllm
