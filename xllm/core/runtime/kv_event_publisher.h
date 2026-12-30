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
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "xllm_service.pb.h"

namespace brpc {
class Controller;
}

namespace xllm {

// Each Router has a cursor into shared, bounded history.
// Transport callbacks must neither block nor reenter the publisher.
class KVEventPublisher final {
 public:
  enum class Transport { BRPC, ZMQ };
  enum class Result { SENT, BUSY, CLOSED };
  using WatchCheck = std::function<bool(const proto::EngineStateSubscription&)>;
  using Send = std::function<Result(const std::string&)>;
  using Close = std::function<void()>;

  using Clock = std::chrono::steady_clock;
  using Batch = proto::KVEventBatch;
  using BatchPtr = std::shared_ptr<const Batch>;
  explicit KVEventPublisher(WatchCheck matches_watch,
                            WatchCheck watch_alive = {});
  ~KVEventPublisher();
  bool accept(brpc::Controller& controller,
              const proto::KVEventSubscription& request);
  bool subscribe(const proto::KVEventSubscription& request,
                 Transport transport,
                 Send send,
                 Close close = {});
  void publish(Batch batch);
  // Only the journal reader can confirm progress, including idle polls.
  void journal_polled(bool caught_up,
                      Clock::time_point observed_at = Clock::now());

  // The Coordinator retries independently and needs a snapshot on a gap.
  BatchPtr next_report(uint64_t cursor, std::chrono::milliseconds keepalive);
  void stop_reporting();

  // Send and Watch session checks run outside the publisher lock.
  // BUSY preserves the cursor.
  bool pump(Transport transport, bool* retry = nullptr);
  // Unregister the wakeup under mutex_ before closing the eventfd.
  void set_zmq_wakeup(std::function<void()> wake);
  void clear(Transport transport);
  void reset();

 private:
  struct Subscriber {
    proto::EngineStateSubscription scope;
    Transport transport;
    uint64_t cursor;
    uint64_t epoch;
    Send send;
    Close close;
    // Data frames must not postpone a watermark.
    Clock::time_point last_confirmation{};
    bool confirm = true;
    std::atomic<bool> retired{false};

    // Close only after the last in-flight pump releases this subscriber.
    ~Subscriber() {
      if (close) {
        close();
      }
    }
  };

  struct Frame {
    explicit Frame(Batch value);
    const std::string& wire();
    const Batch batch;
    const size_t wire_size;
    std::once_flag encoded;
    std::string data;
  };
  using FramePtr = std::shared_ptr<Frame>;
  using Peer = std::shared_ptr<Subscriber>;
  struct Window {
    FramePtr mark;
    Clock::time_point confirm_until{};
    std::vector<FramePtr> frames;
  };
  bool flush(Subscriber& peer,
             const Window& window,
             Clock::time_point now,
             bool& retry);
  void append_locked(const FramePtr& frame);
  void retire(const Peer& peer);

  const WatchCheck matches_watch_;
  const WatchCheck watch_alive_;
  std::mutex mutex_;
  std::condition_variable report_ready_;
  bool reporting_stopped_ = false;
  std::unordered_map<std::string, Peer> peers_;
  std::deque<FramePtr> history_;
  size_t bytes_ = 0;
  FramePtr watermark_;
  Clock::time_point confirm_until_{};
  std::function<void()> zmq_wakeup_;
};

}  // namespace xllm
