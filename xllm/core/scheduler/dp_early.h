/* Copyright 2025-2026 The xLLM Authors.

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

#include <condition_variable>
#include <mutex>
#include <unordered_map>

namespace xllm {
class Batch;

namespace dp_early {

// Each slot owns a stable Batch for exactly one in-flight step. Keep the
// publication handshake private to the two translation units so object layout
// and all engine virtual interfaces stay unchanged.
class Publication {
 public:
  struct Work {
    bool publish;
    bool finish;
  };

  bool start(const Batch* batch, std::condition_variable* cv) {
    std::lock_guard<std::mutex> lock(mutex_);
    return slots_.emplace(batch, Slot{cv, Phase::Computing}).second;
  }

  bool registered(const Batch* batch) {
    std::lock_guard<std::mutex> lock(mutex_);
    return slots_.count(batch) != 0;
  }

  // After this point the worker may use only its own trigger and tensors,
  // never the shared request, sequence or batch objects.
  bool target_ready(const Batch* batch) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto i = slots_.find(batch);
    if (i == slots_.end() || i->second.phase != Phase::Computing) {
      return false;
    }
    i->second.phase = Phase::Ready;
    i->second.cv->notify_one();
    return true;
  }

  Work harvest(const Batch* batch, bool done) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto i = slots_.find(batch);
    if (i == slots_.end()) {
      return {done, done};
    }
    // If draft finished before the scheduler observed the target, do both
    // stages now. A chunk without a sample also takes this ordinary path.
    auto& phase = i->second.phase;
    if (done) {
      const bool publish = phase != Phase::Published;
      slots_.erase(i);
      return {publish, true};
    }
    if (phase != Phase::Ready) {
      return {false, false};
    }
    phase = Phase::Published;
    return {true, false};
  }

 private:
  enum class Phase { Computing, Ready, Published };
  struct Slot {
    std::condition_variable* cv;
    Phase phase;
  };
  std::mutex mutex_;
  std::unordered_map<const Batch*, Slot> slots_;
};

inline Publication& publication() {
  static Publication registry;
  return registry;
}

}  // namespace dp_early
}  // namespace xllm
