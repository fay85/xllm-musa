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

#include <grpcpp/grpcpp.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#include "proto/rpc.grpc.pb.h"

namespace xllm {

// One exact key or prefix per stream. The owner serializes replacement after a
// fresh snapshot. Callbacks may only signal the owner, never join their own
// thread.
class EtcdWatchStream final {
 public:
  using Notify = std::function<void(const etcdserverpb::WatchResponse&)>;
  using Failure = std::function<void(const char*, int64_t)>;

  EtcdWatchStream(std::shared_ptr<grpc::Channel> channel,
                  const std::string& token,
                  std::string key,
                  int64_t from_revision,
                  Notify changed,
                  Failure failed,
                  bool prefix = false)
      : stub_(etcdserverpb::Watch::NewStub(channel)),
        changed_(std::move(changed)),
        failed_(std::move(failed)) {
    if (!token.empty()) {
      context_.AddMetadata("token", token);
    }
    auto* create = request_.mutable_create_request();
    if (prefix) {
      // etcd ranges are half-open. Increment the last non-0xff byte and
      // truncate the suffix. A single NUL means the end of the keyspace.
      std::string end = key;
      while (!end.empty() && static_cast<uint8_t>(end.back()) == 0xff) {
        end.pop_back();
      }
      if (end.empty()) {
        end.push_back('\0');
      } else {
        end.back() = static_cast<char>(static_cast<uint8_t>(end.back()) + 1);
      }
      create->set_range_end(end);
      create->set_prev_kv(true);
    }
    create->set_key(std::move(key));
    create->set_start_revision(from_revision);
    thread_ = std::thread(&EtcdWatchStream::run, this);
  }

  ~EtcdWatchStream() {
    stopping_.store(true);
    context_.TryCancel();
    thread_.join();
  }

 private:
  using Clock = std::chrono::system_clock;
  static constexpr std::chrono::seconds kRpcTimeout{3};
  static constexpr std::chrono::seconds kIdleInterval{10};

  bool completed(Clock::time_point deadline) {
    void* tag = nullptr;
    bool ok = false;
    return queue_.AsyncNext(&tag, &ok, deadline) ==
               grpc::CompletionQueue::GOT_EVENT &&
           ok;
  }

  // A quiet key is normal. Keep the pending Read alive and request progress
  // on this stream. A concurrent event also proves liveness. Both operations
  // must complete before either protobuf buffer can be reused.
  const char* read_next() {
    stream_->Read(&response_, &response_);
    void* tag = nullptr;
    bool ok = false;
    const auto result =
        queue_.AsyncNext(&tag, &ok, Clock::now() + kIdleInterval);
    if (result != grpc::CompletionQueue::TIMEOUT) {
      if (result == grpc::CompletionQueue::GOT_EVENT && ok) {
        return nullptr;
      }
      return "STREAM_CLOSED";
    }
    request_.mutable_progress_request();
    stream_->Write(request_, &request_);
    const auto deadline = Clock::now() + kRpcTimeout;
    if (!completed(deadline) || !completed(deadline)) {
      return "PROGRESS_FAILED";
    }
    return nullptr;
  }

  const char* monitor() {
    const auto deadline = Clock::now() + kRpcTimeout;
    stream_ = stub_->AsyncWatch(&context_, &queue_, this);
    if (!completed(deadline)) {
      return "CONNECT_FAILED";
    }
    stream_->Write(request_, &request_);
    if (!completed(deadline)) {
      return "CREATE_WRITE_FAILED";
    }
    stream_->Read(&response_, &response_);
    if (!completed(deadline) ||
        (!response_.created() && !response_.canceled())) {
      return "CREATE_ACK_FAILED";
    }
    while (!stopping_.load()) {
      if (response_.canceled() || response_.compact_revision() > 0) {
        return "CANCELLED_OR_COMPACTED";
      }
      if (response_.events_size() > 0) {
        changed_(response_);
      }
      if (const char* failure = read_next()) {
        return failure;
      }
    }
    return "STOPPED";
  }

  void run() {
    const char* reason = monitor();
    // Cancellation can race the read or progress write. Drain all tags
    // before destroying the stream, its context or the protobuf buffers.
    context_.TryCancel();
    queue_.Shutdown();
    void* tag = nullptr;
    bool ok = false;
    while (queue_.Next(&tag, &ok)) {
      // No further operation is started once cancellation begins.
    }
    if (!stopping_.load()) {
      failed_(reason, response_.compact_revision());
    }
  }

  grpc::ClientContext context_;
  grpc::CompletionQueue queue_;
  std::unique_ptr<etcdserverpb::Watch::Stub> stub_;
  std::unique_ptr<grpc::ClientAsyncReaderWriter<etcdserverpb::WatchRequest,
                                                etcdserverpb::WatchResponse>>
      stream_;
  etcdserverpb::WatchRequest request_;
  etcdserverpb::WatchResponse response_;
  Notify changed_;
  Failure failed_;
  std::atomic_bool stopping_{false};
  std::thread thread_;
};

}  // namespace xllm
