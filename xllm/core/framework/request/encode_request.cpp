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

#include "core/framework/request/encode_request.h"

#include <glog/logging.h>

#include <type_traits>
#include <utility>
#include <variant>

#include "api_service/call.h"

namespace xllm {
namespace {

// Conservative per-item descriptor overhead in ForwardSharedMemoryManager.
constexpr uint64_t kPerItemSerializationOverheadBytes = 256;

uint64_t compute_input_bytes(const MMData& item,
                             const std::string& request_uid) {
  uint64_t bytes = request_uid.size() + kPerItemSerializationOverheadBytes;
  for (const MMDataItem& entry : item.items<MMItemVec>()) {
    for (const auto& [key, value] : entry.data()) {
      bytes += key.size();
      std::visit(
          [&bytes](const auto& tensor_or_vec) {
            using ValueType = std::decay_t<decltype(tensor_or_vec)>;
            if constexpr (std::is_same_v<ValueType, torch::Tensor>) {
              if (tensor_or_vec.defined()) {
                bytes += static_cast<uint64_t>(tensor_or_vec.nbytes());
              }
            } else {
              for (const torch::Tensor& tensor : tensor_or_vec) {
                if (tensor.defined()) {
                  bytes += static_cast<uint64_t>(tensor.nbytes());
                }
              }
            }
          },
          value);
    }
  }
  return bytes;
}

}  // namespace

EncodeRequest::EncodeRequest(EncodeRequestState state, Callback callback)
    : RequestBase(state.request_uid,
                  state.call != nullptr ? state.call->get_x_request_id() : "",
                  state.call != nullptr ? state.call->get_x_request_time() : "",
                  /*service_request_id=*/"",
                  /*source_xservice_addr=*/"",
                  state.rate_limiter,
                  state.call != nullptr ? state.call->observation_collector()
                                        : nullptr),
      item_(std::move(state.item)),
      cost_(state.cost),
      call_(state.call),
      callback_(std::move(callback)) {
  CHECK(callback_);
  CHECK(!request_id().empty());
  CHECK_GE(cost_, 0);
  CHECK(item_.hold<MMItemVec>());
  CHECK_EQ(item_.items<MMItemVec>().size(), 1u);
  CHECK(item_.items<MMItemVec>().front().state().mm_item_index())
      << "EncodeRequest requires one item with an mm_item_index";
  input_bytes_ = compute_input_bytes(item_, request_id());
}

void EncodeRequest::update_connection_status() {
  if (call_ != nullptr && call_->is_disconnected()) {
    set_cancel();
  }
}

void EncodeRequest::set_result(EncoderResult result) {
  result_ = std::move(result);
}

void EncodeRequest::finish() { respond(result_); }

void EncodeRequest::fail(Status status) {
  respond(EncoderResult{.status = std::move(status)});
}

void EncodeRequest::respond(const EncoderResult& result) {
  if (responded_.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  callback_(result);
}

}  // namespace xllm
