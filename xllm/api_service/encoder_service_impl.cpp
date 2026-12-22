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

#include "api_service/encoder_service_impl.h"

#include <glog/logging.h>

#include <algorithm>
#include <utility>

#include "api_service/request_admission.h"
#include "core/distributed_runtime/vlm_master.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/encoder_result.h"
#include "core/framework/multimodal/mm_codec.h"
#include "core/framework/request/encode_request.h"
#include "core/runtime/provider_contract.h"
#include "core/runtime/xservice_client.h"
#include "core/util/hash_util.h"

namespace xllm {
namespace {

bool finish_encoder_error(EncoderCall& call, const Status& status) {
  auto& response = call.response();
  response.set_code(encoder_status_to_proto(status));
  response.set_message(status.message());
  return call.finish_proto(status);
}

bool expected_engine_matches(const proto::EncoderRequest& request) {
  if (!request.has_expected_engine()) {
    return true;
  }
  const auto registered =
      XServiceClient::get_instance()->registered_provider_snapshot();
  if (!registered) {
    return false;
  }
  const auto& [descriptor, incarnation_id] = *registered;
  if (descriptor.serving().role() != proto::ENGINE_ROLE_ENCODER) {
    return false;
  }
  return provider_engine_key_matches(
      descriptor, incarnation_id, request.expected_engine());
}

// Accepts legacy image_url while older Services do not send media.
Status build_encoder_request_messages(const proto::EncoderRequest& request,
                                      std::vector<Message>& messages) {
  MMContent content(/*type=*/"image_url", std::string());
  if (request.has_media()) {
    Status status = decode_media_input(request.media(), content);
    if (!status.ok()) {
      return status;
    }
  } else {
    content = MMContent(/*type=*/"image_url", ImageURL{request.image_url()});
  }
  MMContentVec contents;
  contents.reserve(2);
  contents.emplace_back(std::move(content));
  contents.emplace_back(/*type=*/"text", std::string());

  messages.clear();
  messages.reserve(1);
  messages.emplace_back(/*role=*/"user", std::move(contents));
  return {};
}

}  // namespace

EncoderServiceImpl::EncoderServiceImpl(VLMMaster* master) : master_(master) {
  CHECK(master_ != nullptr);
  model_revision_ = ModelConfig::get_instance().model_revision();
}

void EncoderServiceImpl::process_async(std::shared_ptr<EncoderCall> call) {
  if (!call->request_payload_status().ok()) {
    finish_encoder_error(*call, call->request_payload_status());
    return;
  }
  const auto& request = call->request();
  if (call->is_disconnected()) {
    finish_encoder_error(
        *call, {StatusCode::CANCELLED, "Encoder request disconnected"});
    return;
  }
  if (model_revision_.empty()) {
    finish_encoder_error(
        *call, {StatusCode::UNAVAILABLE, "Encoder is not configured"});
    return;
  }
  if (request.request_uid().empty() ||
      (!request.has_media() && request.image_url().empty()) ||
      request.model_revision() != model_revision_) {
    finish_encoder_error(*call,
                         {StatusCode::INVALID_ARGUMENT,
                          "Invalid encoder request media identity or model"});
    return;
  }
  if (!expected_engine_matches(request)) {
    finish_encoder_error(
        *call, {StatusCode::UNAVAILABLE, "Encoder target identity changed"});
    return;
  }
  EncodeInput input{.request_uid = request.request_uid(),
                    .mm_item_index = request.mm_item_index()};
  if (request.has_encoder_trace() && request.encoder_trace().level() <= 3) {
    input.trace.level =
        std::min(request.encoder_trace().level(),
                 ServiceConfig::get_instance().max_trace_level());
    input.trace.index = request.mm_item_index();
    if (request.encoder_trace().has_attempt_seq()) {
      input.trace.attempt = request.encoder_trace().attempt_seq();
    }
  }
  if (const Status media_status =
          build_encoder_request_messages(request, input.messages);
      !media_status.ok()) {
    finish_encoder_error(*call, media_status);
    return;
  }
  if (!request.mm_hash().empty()) {
    if (request.mm_hash().size() != XXH3_128BITS_HASH_VALUE_LEN) {
      finish_encoder_error(
          *call,
          {StatusCode::INVALID_ARGUMENT, "Invalid encoder media hash length"});
      return;
    }
    input.media_key.emplace(
        reinterpret_cast<const uint8_t*>(request.mm_hash().data()));
  }
  if (master_->get_rate_limiter()->is_limited()) {
    finish_encoder_error(*call,
                         api_service_internal::rate_limiter_rejection_status(
                             *master_->get_rate_limiter()));
    return;
  }
  master_->handle_encode_request(
      std::move(input), call.get(), [call](const EncoderResult& result) {
        if (call->is_disconnected()) {
          return finish_encoder_error(
              *call, {StatusCode::CANCELLED, "Encoder request was cancelled"});
        }
        encoder_result_to_proto(result, &call->response());
        return call->finish_proto(result.status);
      });
}

}  // namespace xllm
