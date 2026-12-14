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

#include <folly/futures/Future.h>
#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "core/runtime/embedding_delivery_manager.h"
#include "core/runtime/encoder_executor.h"
#include "core/runtime/forward_params.h"
#include "core/runtime/options.h"
#include "core/runtime/worker_impl.h"

namespace xllm {

// Disaggregated encoder worker: publishes each item's embedding; no KV cache.
class EncoderWorkerImpl final : public WorkerImpl {
 public:
  EncoderWorkerImpl(const ParallelArgs& parallel_args,
                    const torch::Device& device,
                    const runtime::Options& options);
  ~EncoderWorkerImpl() override;

  bool init_model(ModelContext& context) override;
  bool init_model(const std::string& model_weights_path,
                  int32_t random_seed,
                  MasterStatus master_status) override;

  bool init_embedding_resources() override;
  bool shutdown_embedding_resources() override;
  folly::SemiFuture<EmbeddingDeliveryAcceptance>
  accept_embedding_delivery_async(EmbeddingDeliveryPlan plan) override;
  folly::SemiFuture<std::vector<EmbeddingDeliveryAcceptance>>
  accept_embedding_deliveries_async(
      std::vector<EmbeddingDeliveryPlan> plans) override;
  bool cancel_embedding_request(const std::string& uid) override;

  void prepare_work_before_execute(const ForwardInput& input,
                                   ForwardInput& processed_input) override;
  std::optional<ForwardOutput> step(const ForwardInput& input) override;

 private:
  EmbeddingDeliveryManager* embedding_delivery();

  EncoderExecutor encoder_executor_{/*max_cache_bytes=*/0};
  int64_t encoder_cache_bytes_ = 0;
  int64_t encoder_device_budget_bytes_ = 0;
  int64_t embedding_send_pool_capacity_bytes_ = 0;
  std::unique_ptr<EncoderHostCache> encoder_host_cache_;
  std::mutex embedding_delivery_mutex_;
  // Lives until worker destruction once published.
  std::unique_ptr<EmbeddingDeliveryManager> embedding_delivery_;
  bool embedding_delivery_stopping_ = false;
};

}  // namespace xllm
