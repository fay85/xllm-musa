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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/distributed_runtime/dist_manager.h"
#include "core/distributed_runtime/engine.h"
#include "core/framework/batch/encode_batch.h"
#include "core/runtime/worker_client.h"

namespace xllm {

// Stateless disaggregated encoder engine: one forward per batch, no KV cache.
class EncoderEngine final : public Engine {
 public:
  explicit EncoderEngine(const runtime::Options& options);

  void step(EncodeBatch& batch);
  // Minimum serialized forward input capacity across all encoder workers.
  uint64_t forward_input_limit() const;

  bool init(MasterStatus master_status) override;
  BlockManagerPool* block_manager_pool() const override { return nullptr; }
  void accept_embedding_delivery_async(
      EmbeddingDeliveryPlan plan,
      std::function<void(EmbeddingDeliveryAcceptance)> done) override;
  void accept_embedding_deliveries_async(
      std::vector<EmbeddingDeliveryPlan> plans,
      std::function<void(std::vector<EmbeddingDeliveryAcceptance>)> done)
      override;
  bool cancel_embedding_receive(std::string uid) override;
  void shutdown_embedding_resources() override;
  std::vector<int64_t> get_active_activation_memory() const override;
  size_t device_count() const override;

  // Unreachable on encoders.
  ForwardOutput step(std::vector<Batch>& batch) override;
  void update_last_step_result(std::vector<Batch>& batch) override;

 private:
  bool init_model();
  bool init_embedding_resources();
  // Splits per item when the serialized input exceeds transport capacity.
  void execute_within_limit(EncodeBatch& batch, uint64_t input_limit);
  void fail_over_capacity(EncodeBatch& batch,
                          uint64_t input_size,
                          uint64_t input_limit);
  void execute(EncodeBatch& batch, const ForwardInput& input);
  [[noreturn]] void abort_execution(const std::string& reason);

  runtime::Options options_;
  std::unique_ptr<DistManager> dist_manager_;
  std::vector<std::shared_ptr<WorkerClient>> worker_clients_;
};

}  // namespace xllm
