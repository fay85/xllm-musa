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

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#include "core/runtime/provider_contract.h"

namespace xllm {

class BlockManagerPool;
class DPRequestLoad;
class SchedulerBase;

// The timer or heartbeat owns periodic sampling. A planned shutdown may
// also request the first sample before the periodic producer has published.
class EngineStateSampler final {
 public:
  struct Source {
    std::shared_ptr<EngineStatePublisher> publisher;
    SchedulerBase* scheduler = nullptr;
    BlockManagerPool* blocks = nullptr;
    RateLimiter* limiter = nullptr;
    bool task_only = false;
    bool encoder = false;
  };

  EngineStateSampler(std::function<Source()> source,
                     std::function<void()> notify)
      : source_(std::move(source)), notify_(std::move(notify)) {}
  ~EngineStateSampler() { stop(); }

  // Lifecycle owner serializes start/stop and keeps borrowed resources alive
  // until the heartbeat has joined and stop() has returned.
  void start(int32_t interval_ms, const DPRequestLoad* load);
  void stop();
  void sample();

 private:
  void run(int32_t interval_ms);
  bool collect(const Source& source, EngineStateSnapshot* snapshot) const;

  const std::function<Source()> source_;
  const std::function<void()> notify_;
  uint64_t sampled_load_sequence_ = 0;
  const DPRequestLoad* load_ = nullptr;
  std::atomic<bool> stopped_{true};
  std::mutex mutex_;
  std::condition_variable wake_;
  std::thread thread_;
};

}  // namespace xllm
