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

#include <glog/logging.h>

#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xllm {

// Process-wide registry of live C++ MUSA graph objects so TorchProfiler can
// reinstantiate pre-captured graph_exec_ handles right after MUPTI initializes.
class MusaGraphProfileRegistry {
 public:
  static MusaGraphProfileRegistry& get_instance() {
    static MusaGraphProfileRegistry instance;
    return instance;
  }

  void register_graph(const void* key, std::function<void()> reinstantiate_fn) {
    if (key == nullptr || !reinstantiate_fn) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    entries_[key] = std::move(reinstantiate_fn);
  }

  void unregister_graph(const void* key) {
    if (key == nullptr) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.erase(key);
  }

  size_t reinstantiate_all() {
    std::vector<std::function<void()>> callbacks;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      callbacks.reserve(entries_.size());
      for (const auto& [_, fn] : entries_) {
        callbacks.push_back(fn);
      }
    }
    size_t count = 0;
    for (const auto& fn : callbacks) {
      try {
        fn();
        ++count;
      } catch (const std::exception& e) {
        LOG(WARNING) << "Failed to reinstantiate C++ MUSA graph for profiling: "
                     << e.what();
      }
    }
    return count;
  }

 private:
  MusaGraphProfileRegistry() = default;
  ~MusaGraphProfileRegistry() = default;
  MusaGraphProfileRegistry(const MusaGraphProfileRegistry&) = delete;
  MusaGraphProfileRegistry& operator=(const MusaGraphProfileRegistry&) = delete;

  std::mutex mutex_;
  std::unordered_map<const void*, std::function<void()>> entries_;
};

}  // namespace xllm
