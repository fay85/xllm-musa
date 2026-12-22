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
#include <grpcpp/grpcpp.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

#include "proto/rpc.grpc.pb.h"

namespace xllm {

// Every membership renewal uses one deadline for opening, writing, reading
// and closing the stream. The owner decides whether a failed lease can be
// resumed. This worker never grants a replacement lease on its own.
class EtcdMemberLease final {
 public:
  static std::shared_ptr<EtcdMemberLease> start(
      const std::shared_ptr<grpc::Channel>& channel,
      const std::string& token,
      int32_t ttl,
      int64_t lease_id,
      std::function<void()> failed,
      int64_t* renewed_ttl = nullptr) {
    auto state = std::make_shared<State>(channel, token, ttl, lease_id);
    // A surviving lease may have less than one refresh interval left.
    if (!(lease_id == 0 ? state->grant() : state->renew(renewed_ttl))) {
      return nullptr;
    }
    return std::shared_ptr<EtcdMemberLease>(
        new EtcdMemberLease(std::move(state), std::move(failed)));
  }

  ~EtcdMemberLease() {
    if (worker_.joinable()) {
      state_->stop();
      worker_.join();
    }
  }

  int64_t lease_id() const { return state_->id; }

  // Only the owner that removed this generation may retire it. The worker
  // retains just its RPC state and a lifetime-safe wakeup. It cannot touch
  // the replacement. Normal destruction joins the current generation.
  void retire() {
    state_->stop();
    worker_.detach();
  }

 private:
  struct State {
    State(const std::shared_ptr<grpc::Channel>& channel,
          const std::string& auth,
          int32_t ttl_seconds,
          int64_t lease_id)
        : stub(etcdserverpb::Lease::NewStub(channel)),
          token(auth),
          ttl(ttl_seconds),
          id(lease_id) {}

    void prepare(grpc::ClientContext& context) const {
      context.set_deadline(std::chrono::system_clock::now() +
                           std::chrono::milliseconds(750));
      if (!token.empty()) {
        context.AddMetadata("token", token);
      }
    }

    bool grant() {
      grpc::ClientContext context;
      prepare(context);
      etcdserverpb::LeaseGrantRequest request;
      request.set_ttl(ttl);
      etcdserverpb::LeaseGrantResponse response;
      const auto status = stub->LeaseGrant(&context, request, &response);
      if (!status.ok() || response.id() <= 0 || response.ttl() <= 0) {
        LOG_EVERY_N(WARNING, 10)
            << "member_lease outcome=GRANT_FAILED grpc_code="
            << status.error_code();
        return false;
      }
      id = response.id();
      return true;
    }

    bool renew(int64_t* renewed_ttl = nullptr) {
      grpc::ClientContext context;
      prepare(context);
      {
        std::lock_guard<std::mutex> lock(mutex);
        if (stopped) {
          return false;
        }
        active = &context;
      }
      auto stream = stub->LeaseKeepAlive(&context);
      etcdserverpb::LeaseKeepAliveRequest request;
      request.set_id(id);
      etcdserverpb::LeaseKeepAliveResponse response;
      const bool read = stream->Write(request) && stream->Read(&response);
      stream->WritesDone();
      const auto status = stream->Finish();
      std::lock_guard<std::mutex> lock(mutex);
      active = nullptr;
      if (stopped) {
        return false;
      }
      if (!read || !status.ok() || response.id() != id || response.ttl() <= 0) {
        LOG_EVERY_N(WARNING, 10)
            << "member_lease outcome=RENEW_FAILED lease_id=" << id
            << " grpc_code=" << status.error_code();
        return false;
      }
      if (renewed_ttl != nullptr) {
        *renewed_ttl = response.ttl();
      }
      return true;
    }

    void run(const std::function<void()>& failed) {
      const auto interval =
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::seconds(ttl)) /
          3;
      std::unique_lock<std::mutex> lock(mutex);
      while (!cv.wait_for(lock, interval, [this] { return stopped; })) {
        lock.unlock();
        const bool ok = renew();
        lock.lock();
        if (!ok) {
          // The owner may retire this worker from the callback. Never call
          // it under mutex, which stop() also needs. A concurrent retirement
          // can only signal this generation's private failure flag.
          const bool notify = !stopped;
          lock.unlock();
          if (notify) {
            failed();
          }
          return;
        }
      }
    }

    void stop() {
      std::lock_guard<std::mutex> lock(mutex);
      stopped = true;
      if (active != nullptr) {
        active->TryCancel();
      }
      cv.notify_one();
    }

    std::unique_ptr<etcdserverpb::Lease::Stub> stub;
    const std::string token;
    const int32_t ttl;
    int64_t id;
    std::mutex mutex;
    std::condition_variable cv;
    bool stopped = false;
    // Protected by mutex, valid only until the in-flight renewal returns.
    grpc::ClientContext* active = nullptr;
  };

  EtcdMemberLease(std::shared_ptr<State> state, std::function<void()> failed)
      : state_(std::move(state)),
        worker_([state = state_, failed = std::move(failed)] {
          state->run(failed);
        }) {}

  std::shared_ptr<State> state_;
  std::thread worker_;
};

}  // namespace xllm
