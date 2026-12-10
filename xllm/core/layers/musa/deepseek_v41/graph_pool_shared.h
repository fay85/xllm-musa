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
#include <torch_musa/csrc/core/MUSAStream.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "core/platform/musa/musa_graph_handle.h"
#include "core/util/env_var.h"

namespace xllm::layer {

// Share one private MUSA graph mempool and capture stream per device across
// DeepSeek-V4.1's sequential internal graph caches (decode, draft, wctx,
// markov, ViT). All 5 caches serialize capture under DeviceCaptureLock, replay
// sequentially on the main compute stream, and store persistent outputs outside
// the private pool so intermediate workspaces can be safely reused across graphs.
inline bool dsv41_share_graph_mempool_enabled() {
  static const bool enabled =
      util::get_bool_env("XLLM_DSV41_SHARE_GRAPH_MEMPOOL", true);
  return enabled;
}

inline c10::musa::MempoolId_t shared_dsv41_graph_pool_handle(
    int32_t device_index) {
  if (!dsv41_share_graph_mempool_enabled()) {
    return at::musa::graph_pool_handle();
  }
  static std::mutex mu;
  static std::unordered_map<int32_t, c10::musa::MempoolId_t> pools;
  std::lock_guard<std::mutex> lock(mu);
  auto it = pools.find(device_index);
  if (it == pools.end()) {
    it = pools.emplace(device_index, at::musa::graph_pool_handle()).first;
    LOG_FIRST_N(INFO, 1) << "V41_SHARE_GRAPH_MEMPOOL_ACTIVE dev=" << device_index;
  }
  return it->second;
}

inline c10::musa::MUSAStream shared_dsv41_graph_capture_stream(
    int32_t device_index) {
  if (!dsv41_share_graph_mempool_enabled()) {
    return c10::musa::getStreamFromPool(/*isHighPriority=*/false, device_index);
  }
  static std::mutex mu;
  static std::unordered_map<int32_t, c10::musa::MUSAStream> streams;
  std::lock_guard<std::mutex> lock(mu);
  auto it = streams.find(device_index);
  if (it == streams.end()) {
    it = streams
             .emplace(device_index,
                      c10::musa::getStreamFromPool(/*isHighPriority=*/false,
                                                   device_index))
             .first;
  }
  return it->second;
}

}  // namespace xllm::layer
