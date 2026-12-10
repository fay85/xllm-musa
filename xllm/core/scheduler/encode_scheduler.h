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

#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>

#include "core/common/metrics.h"
#include "core/common/types.h"
#include "core/framework/batch/encode_batch.h"
#include "core/framework/request/encode_request.h"
#include "core/scheduler/dynamic_batch_scheduler.h"

namespace xllm {

// Encoder wiring of the generic dynamic batch scheduler.
template <>
class DynamicBatchTraits<EncodeRequest> final
    : public DynamicBatchTraitsBase<EncodeRequest> {
 public:
  using Batch = EncodeBatch;

  static int64_t cost(const std::shared_ptr<EncodeRequest>& request) {
    return request->cost();
  }

  static uint64_t bytes(const std::shared_ptr<EncodeRequest>& request) {
    return request->input_bytes();
  }

  static void respond(const std::shared_ptr<EncodeRequest>& request,
                      bool /*disable_log_stats*/) {
    request->finish();
  }

  static void fail(const std::shared_ptr<EncodeRequest>& request,
                   Status status) {
    request->fail(std::move(status));
  }

  static void on_cancelled(const std::shared_ptr<EncodeRequest>& request) {
    request->fail(
        Status(StatusCode::CANCELLED, "Encoder request was cancelled"));
  }

  static constexpr std::string_view kDeferredQueueMetric =
      scheduler_queue_metric::kEncodeDeferred;
};

using EncodeScheduler = DynamicBatchScheduler<EncodeRequest>;

}  // namespace xllm
