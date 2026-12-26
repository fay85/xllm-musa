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

#include <cstdint>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "api_service/api_service_impl.h"
#include "api_service/stream_call.h"
#include "chat.pb.h"
#include "core/common/types.h"
#include "core/framework/request/request_output.h"
#include "multimodal.pb.h"

namespace xllm {
namespace api_service {

// Build a non-streaming response. Query arrays must be complete and in request
// order; otherwise, return an error and leave response unchanged.
// Query results neither depend on regular token/top-k logprobs nor enable
// additional sampling outputs.
Status build_chat_response(proto::ChatResponse& response,
                           const std::string& request_id,
                           int64_t created_time,
                           const std::string& model,
                           const RequestOutput& req_output,
                           const std::vector<int32_t>& query_ids = {},
                           const std::string& tool_call_parser_format = "",
                           const std::string& reasoning_parser_format = "",
                           bool is_force_reasoning = false,
                           const std::vector<JsonTool>& tools = {});

}  // namespace api_service

class VLMMaster;

using ChatCall = StreamCall<proto::ChatRequest, proto::ChatResponse>;

// a class to handle completion requests
class ChatServiceImpl final : public APIServiceImpl<ChatCall> {
 public:
  // Constructor for LLM backend
  ChatServiceImpl(LLMMaster* master, const std::vector<std::string>& models);

  // brpc call_data needs to use shared_ptr
  void process_async_impl(std::shared_ptr<ChatCall> call);

  void process_async_rpc_impl(const proto::ChatRequest* request);

  void add_model_master(const std::string& model, LLMMaster* master);

 private:
  LLMMaster* get_model_master(const std::string& model) const;

  DISALLOW_COPY_AND_ASSIGN(ChatServiceImpl);

  LLMMaster* master_ = nullptr;
  mutable std::shared_mutex llm_model_to_master_mutex_;
  std::unordered_map<std::string, LLMMaster*> llm_model_to_master_;
  const std::string tool_call_parser_format_;
  const std::string reasoning_parser_format_;
};

using MMChatCall = StreamCall<proto::MMChatRequest, proto::ChatResponse>;

// a class to handle mm chat completion requests
class MMChatServiceImpl : public APIServiceImpl<MMChatCall> {
 public:
  MMChatServiceImpl(VLMMaster* master, const std::vector<std::string>& models);

  using APIServiceImpl<MMChatCall>::process_async;
  void process_async(std::shared_ptr<ChatCall> call);
  void process_async_rpc_impl(const proto::ChatRequest* request);

  // brpc call_data needs to use shared_ptr
  void process_async_impl(std::shared_ptr<MMChatCall> call);

  const std::string& reasoning_parser_format() const {
    return reasoning_parser_format_;
  }

 private:
  template <typename ChatCallType>
  void process_chat_request(std::shared_ptr<ChatCallType> call);

  DISALLOW_COPY_AND_ASSIGN(MMChatServiceImpl);

  VLMMaster* master_ = nullptr;
  const std::string tool_call_parser_format_;
  const std::string reasoning_parser_format_;
};

}  // namespace xllm
