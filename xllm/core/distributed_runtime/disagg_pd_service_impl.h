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

#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

#include "common/types.h"
#include "core/framework/constraint/json_object_grammar.h"
#include "disagg_pd.pb.h"
#include "framework/constraint/xgrammar_support.h"
#include "runtime/xservice_client.h"

namespace xllm {

class Engine;
class RateLimiter;
class Request;
class DisaggPDScheduler;

// a class to handle disagg_pd requests
class DisaggPDServiceImpl {
 public:
  // All admission paths use the Master-owned limiter. It must outlive the
  // service and every request retained by the scheduler or output callbacks.
  explicit DisaggPDServiceImpl(DisaggPDScheduler* scheduler,
                               Engine* engine,
                               RateLimiter* rate_limiter);
  ~DisaggPDServiceImpl() = default;

  virtual void decode_recv_new_requests(const proto::DisaggRequests* request,
                                        proto::DisaggResponses* response);

  virtual void decode_recv_first_generation(
      const proto::DisaggGenerationsRequests* request,
      proto::Status* response);

  void link_instance_async(const proto::InstanceClusterInfo& request,
                           std::function<void(bool)> complete);

  virtual void link_instance(const proto::InstanceClusterInfo* request,
                             proto::Status* response);

  bool retire_link(const proto::InstanceClusterInfo& request,
                   std::string* reason = nullptr);

  virtual void unlink_instance(const proto::InstanceClusterInfo* request,
                               proto::Status* response);

  void release_reservation(const proto::ReleaseReservationRequest* request,
                           proto::ReleaseReservationResponse* response);

  void cancel_request(const proto::CancelRequestRequest* request,
                      proto::CancelRequestResponse* response);

 protected:
  // Success returns a non-null request with OK status; failure returns only
  // the error status. Construction does not reserve KV resources; the RPC
  // entry point maps the status to a response code.
  struct RequestBuildResult {
    std::shared_ptr<Request> request;
    Status status;
  };

  [[nodiscard]] RequestBuildResult generate_request(
      const proto::DisaggRequest& req);

  std::shared_ptr<const JsonObjectGrammar> get_json_object_grammar(
      bool reasoning_enabled,
      std::optional<int32_t> budget = std::nullopt,
      std::string* error = nullptr);

  DisaggPDScheduler* scheduler_;  // not owned
  Engine* engine_;                // not owned
  RateLimiter* rate_limiter_;     // not owned
  XServiceClient* xservice_client_ = nullptr;
  std::mutex json_object_grammar_mutex_;
  std::shared_ptr<const JsonObjectGrammar> json_object_grammar_;
  // The reasoning budget is part of the grammar's identity: keep one entry per
  // effective budget so a migrated request cannot silently reuse a grammar
  // built for a different prefill policy.
  std::unordered_map<int32_t, std::shared_ptr<const JsonObjectGrammar>>
      json_reasoning_grammars_;
#if defined(USE_XGRAMMAR)
  // Decode-side pool of xgrammar machines for migrated requests: rebuilds
  // the exact per-request grammar from the shipped spec (G9).
  std::unique_ptr<XGrammarMachineCache> xgrammar_machines_;
#endif
};

}  // namespace xllm
