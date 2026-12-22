/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

#include "observability.pb.h"

namespace xllm {

inline void trace_encoder_op(proto::EncoderItemTrace* item,
                             const char* op,
                             const char* result,
                             std::optional<uint64_t> us = std::nullopt,
                             std::optional<uint64_t> bytes = std::nullopt) {
  if (!item) {
    return;
  }
  auto* sample = item->add_operations();
  sample->set_op(op);
  sample->set_result(result);
  sample->set_count(1);
  sample->set_timed_count(us.has_value());
  if (us) {
    sample->set_elapsed_us(*us);
  }
  if (bytes) {
    sample->set_io_bytes(*bytes);
  }
}

// A request owns this ledger. A sequence can share it with its siblings and
// the remote receiver can publish decisions concurrently with admission.
class EncoderTrace final {
 public:
  using Clock = std::chrono::steady_clock;
  EncoderTrace(const proto::RequestObservationContext& context,
               size_t inputs,
               bool remote);
  uint32_t level() const { return level_; }
  void local(const proto::EncoderWorkerTrace& result, uint32_t sequence);
  void missing();
  void receive_started();
  void blocked(std::optional<uint32_t> index);
  void delivery(uint32_t index,
                int64_t rows,
                bool ok,
                const proto::EncoderDeliveryTrace* report);
  void snapshot(proto::EngineTraceVisit& visit) const;

 private:
  struct Position {
    uint64_t rows = 0;
    uint64_t visits = 0;
    uint64_t computed = 0;
    bool provided = false;
  };
  void add(proto::EncoderItemTrace item);
  void incomplete(const char* reason);
  void retain(proto::EncoderItemTrace item);
  const uint32_t level_;
  const std::optional<uint64_t> attempt_;
  mutable std::mutex mutex_;
  std::unordered_map<uint32_t, Position> positions_;
  proto::EncoderTraceTiming timing_;
  proto::EncoderCacheTrace summary_;
  Clock::time_point start_;
  std::optional<Clock::time_point> blocked_since_;
  std::optional<uint32_t> waiting_;
  uint64_t blocked_us_ = 0;
};
}  // namespace xllm
