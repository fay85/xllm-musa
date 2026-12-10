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

#include <memory>
#include <string_view>

#include "core/common/metrics.h"
#include "core/common/types.h"
#include "core/framework/batch/dit_batch.h"
#include "core/framework/request/dit_request.h"
#include "core/scheduler/dynamic_batch_scheduler.h"

namespace xllm {

// DiT wiring of the generic dynamic batch scheduler: one engine execution runs
// the whole batch, so requests may share a step only when their generation
// parameters, CFG conditioning and media signatures agree.
template <>
class DynamicBatchTraits<DiTRequest> final
    : public DynamicBatchTraitsBase<DiTRequest> {
 public:
  using Batch = DiTBatch;

  static bool compatible(const std::shared_ptr<DiTRequest>& batch_head,
                         const std::shared_ptr<DiTRequest>& candidate);

  static void respond(const std::shared_ptr<DiTRequest>& request,
                      bool disable_log_stats);

  static void fail(const std::shared_ptr<DiTRequest>& request, Status status);

  static constexpr std::string_view kDeferredQueueMetric =
      scheduler_queue_metric::kDiTDeferred;
};

using DiTScheduler = DynamicBatchScheduler<DiTRequest>;

}  // namespace xllm
