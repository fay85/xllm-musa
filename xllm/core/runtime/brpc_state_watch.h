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

#include <bthread/condition_variable.h>
#include <bthread/mutex.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>

#include "core/runtime/provider_contract.h"

namespace xllm {

// One outstanding Watch per Router incarnation. The session only associates
// a KV stream with its Watch. Router Delta owns subscription scope and TTL.
// The watch mutex may precede a short registration read, never an RPC. Stop
// and notify must be called after releasing registration and publication locks.
class BrpcStateWatch final {
 public:
  // The runtime owns these callbacks until stop() has drained all watches.
  struct Context {
    std::function<std::optional<PublishedEngineState>(uint64_t)> read;
    std::function<bool(const proto::EngineStateSubscription&)> valid;
    std::function<bool()> enabled;
  };

  explicit BrpcStateWatch(Context context) : context_(std::move(context)) {}

  // Reopen only after stop has drained all earlier watches.
  void open();
  void stop();
  void notify_sample();
  // A renewal cursor reports receipt, not completion of dispatched work.
  size_t readers_behind(uint64_t sequence);
  // Existing KV streams may follow the same member across topology updates.
  bool has_live_watch(const proto::EngineStateSubscription& scope,
                      bool renewal = false);
  void watch(const proto::EngineStateWatchRequest& request,
             proto::EngineStateWatchResponse* response,
             const std::function<bool()>& cancelled);

 private:
  friend class XServiceClientTestPeer;

  struct StateWatchSession {
    proto::EngineStateSubscription scope;
    uint64_t idle_deadline_ms = 0;
    uint64_t after_sequence = 0;
    bool active = false;
  };
  std::shared_ptr<StateWatchSession> acquire_state_watch(
      const proto::EngineStateWatchRequest& request,
      proto::EngineStateWatchStatus* failure);
  void release_state_watch(const std::shared_ptr<StateWatchSession>& session);
  proto::EngineStateWatchStatus wait_engine_state(
      const proto::EngineStateWatchRequest& request,
      uint64_t deadline_ms,
      uint64_t* state_read_started_ms,
      proto::EngineStateWatchResponse* response,
      const std::function<bool()>& cancelled);

  const Context context_;
  // Avoid retaining snapshots or response pointers in the session table.
  bthread::Mutex state_watch_mutex_;
  bthread::ConditionVariable state_watch_cv_;
  std::unordered_map<std::string, std::shared_ptr<StateWatchSession>>
      state_watch_sessions_;
  size_t state_watch_max_subscribers_ = 256;
  size_t active_state_watches_ = 0;
  // A publication during an unlocked snapshot read must prevent sleeping.
  uint64_t sample_generation_ = 0;
  bool state_watches_closed_ = false;
};

}  // namespace xllm
