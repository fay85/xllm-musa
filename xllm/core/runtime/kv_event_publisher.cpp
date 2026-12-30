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

#include "kv_event_publisher.h"

#include <brpc/controller.h>
#include <brpc/stream.h>
#include <glog/logging.h>

#include <cerrno>
#include <utility>

namespace xllm {
namespace {
constexpr size_t kMaxSubscribers = 256;
constexpr size_t kMaxBatches = 256;
constexpr size_t kMaxBytes = 8 * 1024 * 1024;
constexpr size_t kMaxFrameBytes = 256 * 1024;
constexpr int kBurst = 16;
constexpr auto kColdHeartbeat = std::chrono::milliseconds(500);
// Allow a delayed tick within the 100 ms Router freshness window.
constexpr auto kConfirmationInterval = std::chrono::milliseconds(40);
}  // namespace

KVEventPublisher::Frame::Frame(Batch value)
    : batch(std::move(value)), wire_size(batch.ByteSizeLong()) {}

const std::string& KVEventPublisher::Frame::wire() {
  // Both direct transports share one lazy serialization per frame.
  std::call_once(encoded, [this] { batch.SerializeToString(&data); });
  return data;
}

KVEventPublisher::KVEventPublisher(WatchCheck matches_watch,
                                   WatchCheck watch_alive)
    : matches_watch_(std::move(matches_watch)),
      watch_alive_(watch_alive ? std::move(watch_alive) : matches_watch_) {}

KVEventPublisher::~KVEventPublisher() { reset(); }

bool KVEventPublisher::accept(brpc::Controller& controller,
                              const proto::KVEventSubscription& request) {
  brpc::StreamId id;
  brpc::StreamOptions options;
  if (brpc::StreamAccept(&id, controller, &options) != 0) {
    return false;
  }
  auto send = [id](const std::string& data) {
    butil::IOBuf message;
    message.append(data);
    brpc::StreamWriteOptions write;
    write.write_in_background = true;
    const int rc = brpc::StreamWrite(id, message, &write);
    if (rc == EAGAIN) {
      return Result::BUSY;
    }
    return rc == 0 ? Result::SENT : Result::CLOSED;
  };
  if (subscribe(request, Transport::BRPC, std::move(send), [id] {
        brpc::StreamClose(id);
      })) {
    return true;
  }
  brpc::StreamClose(id);
  return false;
}

bool KVEventPublisher::subscribe(const proto::KVEventSubscription& request,
                                 Transport transport,
                                 Send send,
                                 Close close) {
  const auto& scope = request.scope();
  if (!send || scope.router_incarnation().empty() ||
      request.ByteSizeLong() > 4095 ||
      (request.after_commit_version() != 0 && request.cache_epoch() == 0)) {
    return false;
  }
  if (!matches_watch_(scope)) {
    return false;
  }
  auto peer = std::make_shared<Subscriber>();
  peer->scope = scope;
  peer->transport = transport;
  peer->cursor = request.after_commit_version();
  peer->epoch = request.cache_epoch();
  peer->send = std::move(send);
  Peer replaced;
  {
    std::unique_lock lock(mutex_);
    if (reporting_stopped_) {
      return false;
    }
    const auto& key = scope.router_incarnation();
    auto old = peers_.find(key);
    if (old == peers_.end() && peers_.size() >= kMaxSubscribers) {
      const auto subscribers = peers_.size();
      lock.unlock();
      LOG_EVERY_N(WARNING, 100)
          << "event=direct_kv_subscription_rejected reason=subscriber_limit"
          << " transport=" << (transport == Transport::BRPC ? "BRPC" : "ZMQ")
          << " subscribers=" << subscribers << " limit=" << kMaxSubscribers;
      return false;
    }
    if (old != peers_.end()) {
      replaced = std::move(old->second);
      replaced->retired.store(true);
    }
    peer->close = std::move(close);
    peers_.insert_or_assign(key, std::move(peer));
  }
  return true;
}

void KVEventPublisher::append_locked(const FramePtr& frame) {
  const auto& batch = frame->batch;
  const auto version = batch.commit_version();
  // A restarted publisher may begin at a nonzero journal cursor.
  const auto previous = batch.previous_commit_version();
  if (batch.events_size() == 0 || frame->wire_size > kMaxBytes ||
      previous != version - 1 ||
      (watermark_ && previous != watermark_->batch.commit_version())) {
    history_.clear();
    bytes_ = 0;
  } else {
    history_.push_back(frame);
    bytes_ += frame->wire_size;
    while (history_.size() > kMaxBatches || bytes_ > kMaxBytes) {
      bytes_ -= history_.front()->wire_size;
      history_.pop_front();
    }
  }
  Batch mark;
  mark.set_contract_version(proto::KV_CACHE_CONTRACT_BASE);
  *mark.mutable_identity() = batch.identity();
  mark.set_previous_commit_version(version);
  mark.set_commit_version(version);
  watermark_ = std::make_shared<Frame>(std::move(mark));
}

void KVEventPublisher::publish(Batch batch) {
  if (!batch.commit_version()) {
    return;
  }
  // Coordinator failures must never reach direct subscribers.
  batch.clear_failed_commit_version();
  batch.clear_failed_commit_error();
  auto frame = std::make_shared<Frame>(std::move(batch));
  {
    std::lock_guard lock(mutex_);
    if (watermark_ && watermark_->batch.identity().SerializeAsString() !=
                          frame->batch.identity().SerializeAsString()) {
      history_.clear();
      bytes_ = 0;
      watermark_.reset();
    }
    if (watermark_ &&
        frame->batch.commit_version() <= watermark_->batch.commit_version()) {
      return;
    }
    append_locked(frame);
    confirm_until_ = {};
    if (zmq_wakeup_ && !peers_.empty()) {
      zmq_wakeup_();
    }
  }
  report_ready_.notify_one();
}

void KVEventPublisher::journal_polled(bool caught_up,
                                      Clock::time_point observed_at) {
  std::lock_guard lock(mutex_);
  // The independent ZMQ thread must stop renewing a stalled producer.
  confirm_until_ =
      caught_up ? observed_at + kConfirmationInterval : Clock::time_point{};
}

KVEventPublisher::BatchPtr KVEventPublisher::next_report(
    uint64_t cursor,
    std::chrono::milliseconds keepalive) {
  std::unique_lock lock(mutex_);
  report_ready_.wait_for(lock, keepalive, [&] {
    return reporting_stopped_ ||
           (watermark_ && watermark_->batch.commit_version() > cursor);
  });
  if (reporting_stopped_ || !watermark_) {
    return {};
  }
  const auto latest = watermark_->batch.commit_version();
  if (cursor == latest) {
    return BatchPtr(watermark_, &watermark_->batch);
  }
  if (cursor < latest && latest - cursor <= history_.size()) {
    const auto& frame = history_[history_.size() - (latest - cursor)];
    return BatchPtr(frame, &frame->batch);
  }
  auto gap = std::make_shared<Batch>(watermark_->batch);
  gap->set_failed_commit_version(latest);
  gap->set_failed_commit_error("Coordinator KV replay window exhausted");
  return gap;
}

void KVEventPublisher::stop_reporting() {
  {
    std::lock_guard lock(mutex_);
    reporting_stopped_ = true;
  }
  report_ready_.notify_all();
}

void KVEventPublisher::set_zmq_wakeup(std::function<void()> wake) {
  std::lock_guard lock(mutex_);
  zmq_wakeup_ = std::move(wake);
}

bool KVEventPublisher::flush(Subscriber& peer,
                             const Window& window,
                             Clock::time_point now,
                             bool& retry) {
  if (peer.retired.load()) {
    return false;
  }
  if (!window.mark) {
    if (now - peer.last_confirmation < kColdHeartbeat) {
      return true;
    }
    // BRPC rejects empty writes. Tag zero marks a cold journal.
    static const std::string ping(1, '\0');
    peer.last_confirmation = now;
    return watch_alive_(peer.scope) && peer.send(ping) != Result::CLOSED;
  }
  const auto latest = window.mark->batch.commit_version();
  const auto& id = window.mark->batch.identity();
  const auto& engine = peer.scope.engine();
  if (id.incarnation_id() != engine.incarnation_id() ||
      id.engine().engine_uid() != engine.engine_uid() ||
      id.engine().provider_id() != engine.provider_id() ||
      id.engine().profile_digest() != engine.profile_digest() ||
      id.model_revision() != peer.scope.model_pool()) {
    return false;
  }
  if (peer.epoch != id.cache_epoch()) {
    peer.cursor = 0;
    peer.epoch = id.cache_epoch();
    peer.confirm = true;
  }
  // The snapshot RPC can return a commit before this publisher sees it.
  if (peer.cursor > latest) {
    return watch_alive_(peer.scope);
  }
  // Only a watermark confirms the published head during continuous writes.
  const bool confirm =
      peer.confirm || now - peer.last_confirmation >= kConfirmationInterval;
  if (!confirm && peer.cursor == latest) {
    return true;
  }
  if (!watch_alive_(peer.scope)) {
    return false;
  }
  for (int i = 0; i < kBurst; ++i) {
    const auto behind = latest - peer.cursor;
    // A missing or oversized frame signals a gap via the watermark.
    auto next = behind && behind <= window.frames.size()
                    ? window.frames[window.frames.size() - behind]
                    : nullptr;
    if (next && next->wire_size > kMaxFrameBytes) {
      next.reset();
    }
    if (peer.retired.load()) {
      return false;
    }
    // A gap still needs a recovery signal. Only an equal cursor earns credit.
    if (!behind && Clock::now() >= window.confirm_until) {
      return true;
    }
    const auto sent = peer.send((next ? next : window.mark)->wire());
    if (sent != Result::SENT) {
      retry |= sent == Result::BUSY;
      return sent == Result::BUSY;
    }
    peer.cursor = next ? next->batch.commit_version() : latest;
    if (!next) {
      peer.last_confirmation = now;
      peer.confirm = false;
      break;
    }
    if (!confirm && peer.cursor == latest) {
      break;
    }
  }
  retry |= peer.confirm || peer.cursor < latest;
  return true;
}

void KVEventPublisher::retire(const Peer& peer) {
  std::lock_guard lock(mutex_);
  auto it = peers_.find(peer->scope.router_incarnation());
  if (it != peers_.end() && it->second == peer) {
    peer->retired.store(true);
    peers_.erase(it);
  }
}

bool KVEventPublisher::pump(Transport transport, bool* retry) {
  std::vector<Peer> peers;
  Window window;
  const auto now = Clock::now();
  {
    std::lock_guard lock(mutex_);
    // Each transport owns its cursors. Pin only the required replay suffix.
    window.mark = watermark_;
    window.confirm_until = confirm_until_;
    size_t depth = 0;
    for (const auto& [key, peer] : peers_) {
      if (peer->transport != transport) {
        continue;
      }
      peers.emplace_back(peer);
      if (!window.mark) {
        continue;
      }
      const auto& mark = window.mark->batch;
      const auto cursor =
          peer->epoch == mark.identity().cache_epoch() ? peer->cursor : 0;
      if (cursor < mark.commit_version()) {
        const auto behind = mark.commit_version() - cursor;
        if (behind <= history_.size() && behind > depth) {
          depth = static_cast<size_t>(behind);
        }
      }
    }
    if (depth) {
      window.frames.assign(history_.end() - depth, history_.end());
    }
  }
  bool active = false;
  bool pending = false;
  for (const auto& peer : peers) {
    if (flush(*peer, window, now, pending)) {
      active = true;
    } else {
      retire(peer);
    }
  }
  if (retry) {
    *retry = pending;
  }
  return active;
}

void KVEventPublisher::clear(Transport transport) {
  std::vector<Peer> retired;
  std::lock_guard lock(mutex_);
  for (auto it = peers_.begin(); it != peers_.end();) {
    if (it->second->transport != transport) {
      ++it;
      continue;
    }
    it->second->retired.store(true);
    retired.emplace_back(std::move(it->second));
    it = peers_.erase(it);
  }
}

void KVEventPublisher::reset() {
  clear(Transport::BRPC);
  clear(Transport::ZMQ);
  std::lock_guard lock(mutex_);
  history_.clear();
  bytes_ = 0;
  watermark_.reset();
  confirm_until_ = {};
  reporting_stopped_ = false;
}

}  // namespace xllm
