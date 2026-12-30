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

#include "zmq_kv_publisher.h"

#include <glog/logging.h>
#include <sys/eventfd.h>
#include <unistd.h>
#include <zmq.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <future>
#include <thread>
#include <utility>

#include "kv_event_publisher.h"

namespace xllm {
namespace {

constexpr int64_t kMaxRequestBytes = 4096;

std::string bind_router(void* socket, const std::string& endpoint) {
  const int zero = 0;
  const int limit = 2;
  char bound[256] = {};
  size_t size = sizeof(bound);
  const int mandatory = 1;
  if (!socket ||
      zmq_setsockopt(
          socket, ZMQ_ROUTER_MANDATORY, &mandatory, sizeof(mandatory)) ||
      zmq_setsockopt(socket, ZMQ_LINGER, &zero, sizeof(zero)) ||
      zmq_setsockopt(socket, ZMQ_SNDHWM, &limit, sizeof(limit)) ||
      zmq_setsockopt(socket, ZMQ_RCVHWM, &limit, sizeof(limit)) ||
      zmq_setsockopt(socket,
                     ZMQ_MAXMSGSIZE,
                     &kMaxRequestBytes,
                     sizeof(kMaxRequestBytes)) ||
      zmq_bind(socket, endpoint.c_str()) ||
      zmq_getsockopt(socket, ZMQ_LAST_ENDPOINT, bound, &size)) {
    LOG(ERROR) << "Cannot bind KV event ROUTER at " << endpoint << ": "
               << zmq_strerror(zmq_errno());
    return {};
  }
  return bound;
}

bool more_frames(void* socket) {
  int more = 0;
  size_t size = sizeof(more);
  return !zmq_getsockopt(socket, ZMQ_RCVMORE, &more, &size) && more;
}

}  // namespace

class ZmqKVPublisher::Impl final {
 public:
  explicit Impl(KVEventPublisher& kv) : kv_(kv) {}
  ~Impl() { stop(); }

  std::string start(const std::string& endpoint) {
    if (thread_.joinable() || endpoint.empty()) {
      return {};
    }
    wake_ = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if (wake_ < 0) {
      return {};
    }
    stopping_.store(false);
    std::promise<std::string> ready;
    auto bound = ready.get_future();
    thread_ = std::thread([this, endpoint, ready = std::move(ready)]() mutable {
      void* context = zmq_ctx_new();
      void* socket = context ? zmq_socket(context, ZMQ_ROUTER) : nullptr;
      const auto address = bind_router(socket, endpoint);
      ready.set_value(address);
      if (!address.empty()) {
        serve(socket);
      }
      if (socket) {
        zmq_close(socket);
      }
      if (context) {
        zmq_ctx_term(context);
      }
    });
    auto address = bound.get();
    if (address.empty()) {
      stop();
    }
    return address;
  }

  void stop() {
    if (thread_.joinable()) {
      stopping_.store(true);
      wake();
      thread_.join();
      close(wake_);
      wake_ = -1;
    }
  }

 private:
  void wake() const {
    while (eventfd_write(wake_, 1) != 0 && errno == EINTR) {
    }
  }

  void receive(void* socket) {
    // A DEALER sends exactly one request frame after its routing identity.
    // Consume a malformed multipart message before accepting another peer.
    std::array<char, 255> address;
    const int n =
        zmq_recv(socket, address.data(), address.size(), ZMQ_DONTWAIT);
    if (n <= 0 || !more_frames(socket)) {
      return;
    }
    std::array<char, kMaxRequestBytes> bytes;
    const int size = zmq_recv(socket, bytes.data(), bytes.size(), ZMQ_DONTWAIT);
    if (more_frames(socket)) {
      while (!stopping_.load() && more_frames(socket) &&
             zmq_recv(socket, nullptr, 0, ZMQ_DONTWAIT) >= 0) {
      }
      return;
    }
    // Only the KV subscription tag is valid on this listener.
    if (size <= 1 || size > kMaxRequestBytes ||
        n > static_cast<int>(address.size()) || bytes[0] != 0) {
      return;
    }
    subscribe(
        socket, std::string(address.data(), n), bytes.data() + 1, size - 1);
  }

  void subscribe(void* socket, std::string peer, const char* data, int size) {
    proto::KVEventSubscription request;
    if (!request.ParseFromArray(data, size)) {
      return;
    }
    kv_.subscribe(
        request,
        KVEventPublisher::Transport::ZMQ,
        [socket, peer = std::move(peer)](const auto& frame) {
          using Result = KVEventPublisher::Result;
          if (zmq_send(socket,
                       peer.data(),
                       peer.size(),
                       ZMQ_DONTWAIT | ZMQ_SNDMORE) < 0) {
            return zmq_errno() == EAGAIN ? Result::BUSY : Result::CLOSED;
          }
          return zmq_send(socket, frame.data(), frame.size(), ZMQ_DONTWAIT) < 0
                     ? Result::CLOSED
                     : Result::SENT;
        });
  }

  void serve(void* socket) {
    zmq_pollitem_t events[] = {{socket, 0, ZMQ_POLLIN, 0},
                               {nullptr, wake_, ZMQ_POLLIN, 0}};
    kv_.set_zmq_wakeup([this] { wake(); });
    while (!stopping_.load()) {
      bool retry = false;
      const bool active = kv_.pump(KVEventPublisher::Transport::ZMQ, &retry);
      // Timeouts drive retries and idle confirmations. New commits wake poll().
      const int timeout_ms = retry ? 1 : (active ? 20 : 100);
      if (zmq_poll(events, 2, timeout_ms) < 0) {
        if (zmq_errno() == EINTR) {
          continue;
        }
        LOG(ERROR) << "KV event ROUTER poll failed: "
                   << zmq_strerror(zmq_errno());
        break;
      }
      if (events[1].revents & ZMQ_POLLIN) {
        eventfd_t count;
        eventfd_read(wake_, &count);
      }
      if (events[0].revents & ZMQ_POLLIN) {
        receive(socket);
      }
    }
    stopping_.store(true);
    kv_.set_zmq_wakeup({});
    kv_.clear(KVEventPublisher::Transport::ZMQ);
  }

  KVEventPublisher& kv_;
  std::thread thread_;
  std::atomic<bool> stopping_{true};
  int wake_ = -1;
};

ZmqKVPublisher::ZmqKVPublisher(KVEventPublisher& kv)
    : impl_(std::make_unique<Impl>(kv)) {}

ZmqKVPublisher::~ZmqKVPublisher() = default;

std::string ZmqKVPublisher::start(const std::string& endpoint) {
  return impl_->start(endpoint);
}

void ZmqKVPublisher::stop() { impl_->stop(); }

}  // namespace xllm
