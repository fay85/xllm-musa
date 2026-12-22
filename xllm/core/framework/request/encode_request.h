/* Copyright 2026 The xLLM Authors.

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
#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "core/common/message.h"
#include "core/framework/encoder_result.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/request/request_base.h"
#include "core/util/hash_util.h"

namespace xllm {

class Call;
class RateLimiter;

// Validated Encode input; the service has already decoded the media.
struct EncodeInput {
  std::vector<Message> messages;
  std::string request_uid;
  uint32_t mm_item_index = 0;
  std::optional<XXH3Key> media_key;
  EncoderTraceInput trace;
};

// Per-request state; item must hold exactly one item and rate_limiter is the
// already-acquired slot the request takes over.
struct EncodeRequestState {
  MMData item;
  std::string request_uid;
  int64_t cost = 0;
  Call* call = nullptr;
  RateLimiter* rate_limiter = nullptr;
};

// One item encoded on a disaggregated encoder.
class EncodeRequest final : public RequestBase {
 public:
  using Callback = std::function<bool(const EncoderResult&)>;

  EncodeRequest(EncodeRequestState state, Callback callback);
  ~EncodeRequest() override = default;

  EncodeRequest(const EncodeRequest&) = delete;
  EncodeRequest& operator=(const EncodeRequest&) = delete;

  void update_connection_status();
  bool cancelled() const { return cancelled_.load(std::memory_order_relaxed); }
  void set_cancel() { cancelled_.store(true, std::memory_order_relaxed); }

  int64_t cost() const { return cost_; }
  // Estimated serialized payload size of the item in bytes.
  uint64_t input_bytes() const { return input_bytes_; }
  // Retained so a rejected input can be rebuilt from sub-batches.
  const MMData& item() const { return item_; }
  const std::string& request_uid() const { return request_id(); }
  void set_result(EncoderResult result);

  // The callback runs at most once.
  void finish();
  void fail(Status status);

 private:
  void respond(const EncoderResult& result);

  const MMData item_;
  const int64_t cost_;
  uint64_t input_bytes_ = 0;
  Call* const call_;
  Callback callback_;
  EncoderResult result_;
  std::atomic<bool> cancelled_{false};
  std::atomic<bool> responded_{false};
};

}  // namespace xllm
