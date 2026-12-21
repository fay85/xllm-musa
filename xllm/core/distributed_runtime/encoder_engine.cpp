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

#include "core/distributed_runtime/encoder_engine.h"

#include <folly/executors/InlineExecutor.h>
#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <utility>

#include "core/common/global_flags.h"
#include "core/common/metrics.h"
#include "core/distributed_runtime/engine_utils.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/model_loader.h"
#include "core/runtime/forward_shared_memory_manager.h"
#include "core/util/timer.h"

namespace xllm {

EncoderEngine::EncoderEngine(const runtime::Options& options)
    : options_(options) {
  CHECK(!options_.master_node_addr().value_or("").empty())
      << "Encoder needs --master_node_addr";
  const auto& devices = options_.devices();
  CHECK_GT(devices.size(), 0) << "At least one device is required";
  CHECK(!devices[0].is_cpu()) << "CPU device is not supported";
  for (const auto& device : devices) {
    CHECK_EQ(device.type(), devices[0].type())
        << "All devices should be the same type";
  }
  CHECK_GT(options_.max_seqs_per_batch(), 0);
  CHECK_GT(options_.max_tokens_per_batch(), 0);
#if defined(USE_NPU)
  FLAGS_enable_atb_comm_multiprocess =
      options_.enable_offline_inference() || (options_.nnodes() > 1);
#endif
  dist_manager_ = std::make_unique<DistManager>(options_);
  worker_clients_ = dist_manager_->get_worker_clients();
  // Non-driver engines have no worker clients and never dispatch batches.
  CHECK(!worker_clients_.empty() || options_.node_rank() > 0);
}

bool EncoderEngine::init(MasterStatus /*master_status*/) {
  if (!init_model()) {
    LOG(ERROR) << "Failed to init model from: " << options_.model_path();
    return false;
  }
  if (!init_embedding_resources()) {
    LOG(ERROR) << "Failed to initialize embedding resources";
    return false;
  }
  return true;
}

bool EncoderEngine::init_model() {
  const std::string& model_path = options_.model_path();
  auto model_loader = ModelLoader::create(model_path);
  LOG(INFO) << "Initializing encoder model from: " << model_path;

  // VLMMaster builds its processor and registration from these.
  tokenizer_ = model_loader->tokenizer();
  CHECK(tokenizer_ != nullptr);
  args_ = model_loader->model_args();
  tokenizer_args_ = model_loader->tokenizer_args();
  if (args_.vocab_size() <= 0) {
    args_.vocab_size(static_cast<int64_t>(tokenizer_->vocab_size()));
  }
  if (!worker_clients_.empty() && options_.dp_size() > 0 &&
      options_.cp_size() > 0) {
    const int32_t world_size = static_cast<int32_t>(worker_clients_.size());
    const int32_t dp_local_size = world_size / options_.dp_size();
    const int32_t tp_size = dp_local_size / options_.cp_size();
    MultimodalConfig::get_instance().validate_vision_parallel(
        args_,
        ModelConfig::get_instance().model_impl(),
        tp_size,
        options_.cp_size());
  }

  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_.size());
  for (auto& worker : worker_clients_) {
    futures.emplace_back(
        worker->init_model_async(model_path,
                                 ExecutionConfig::get_instance().random_seed(),
                                 MasterStatus::WAKEUP));
  }
  const auto results = folly::collectAll(futures).get();
  return std::all_of(results.begin(), results.end(), [](const auto& result) {
    return result.hasValue() && result.value();
  });
}

bool EncoderEngine::init_embedding_resources() {
  // Only the driver owns the embedding send pool.
  if (worker_clients_.empty()) {
    return true;
  }
  const auto result =
      worker_clients_.front()->init_embedding_resources_async().getTry();
  if (!result.hasValue() || !result.value()) {
    LOG(ERROR) << "Failed to initialize embedding resources on the driver";
    return false;
  }
  return true;
}

uint64_t EncoderEngine::forward_input_limit() const {
  uint64_t input_limit = std::numeric_limits<uint64_t>::max();
  for (const auto& worker : worker_clients_) {
    input_limit = std::min(input_limit, worker->forward_input_limit());
  }
  return input_limit;
}

void EncoderEngine::step(EncodeBatch& batch) {
  if (worker_clients_.empty() || batch.empty()) {
    return;
  }
  Timer timer;
  execute_within_limit(batch, forward_input_limit());
  COUNTER_ADD(engine_latency_seconds, timer.elapsed_seconds());
}

void EncoderEngine::execute_within_limit(EncodeBatch& batch,
                                         uint64_t input_limit) {
  const ForwardInput input = batch.prepare_forward_input();
  const uint64_t input_size = ForwardSharedMemoryManager::input_size(input);
  if (input_size <= input_limit) {
    execute(batch, input);
    return;
  }
  if (batch.size() == 1) {
    fail_over_capacity(batch, input_size, input_limit);
    return;
  }
  LOG_EVERY_N(INFO, 100)
      << "Splitting encoder batch in half before dispatch: transport capacity "
         "exceeded";
  auto [first_half, second_half] = batch.split_halves();
  execute_within_limit(first_half, input_limit);
  execute_within_limit(second_half, input_limit);
}

void EncoderEngine::fail_over_capacity(EncodeBatch& batch,
                                       uint64_t input_size,
                                       uint64_t input_limit) {
  const std::string message =
      "Serialized inference input exceeds transport capacity: " +
      std::to_string(input_size) + " bytes required, " +
      std::to_string(input_limit) +
      " bytes available. Reduce image resolution/count or video frames.";
  LOG(WARNING) << message;
  batch.fail(Status(StatusCode::INVALID_ARGUMENT, message));
}

void EncoderEngine::execute(EncodeBatch& batch, const ForwardInput& input) {
  std::vector<folly::SemiFuture<std::optional<RawForwardOutput>>> futures;
  futures.reserve(worker_clients_.size());
  for (auto& worker : worker_clients_) {
    futures.emplace_back(worker->step_remote_async(input));
  }
  auto completion =
      folly::collectAll(futures)
          .within(std::chrono::milliseconds(
              ExecutionConfig::get_instance().forward_execution_timeout_ms()))
          .getTry();
  if (completion.hasException()) {
    abort_execution("Failed or timed out waiting for the encoder workers");
  }
  auto results = std::move(completion).value();
  for (const auto& result : results) {
    if (result.hasException() || !result.value().has_value()) {
      abort_execution("Encoder worker execution failed");
    }
  }
  // Only the driver publishes embeddings and returns encoder results.
  batch.process_forward_output(std::move(*results.front().value()));
}

[[noreturn]] void EncoderEngine::abort_execution(const std::string& reason) {
  abort_worker_group(worker_clients_, reason);
}

void EncoderEngine::accept_embedding_delivery_async(
    EmbeddingDeliveryPlan plan,
    std::function<void(EmbeddingDeliveryAcceptance)> done) {
  // A non-driver node has no worker and rejects the plan.
  if (worker_clients_.empty()) {
    done(EmbeddingDeliveryAcceptance{
        EmbeddingAcceptCode::REJECTED,
        "Embedding delivery is served by the encoder driver only"});
    return;
  }
  worker_clients_.front()
      ->accept_embedding_delivery_async(plan)
      .via(&folly::InlineExecutor::instance())
      .thenValue(std::move(done));
}

void EncoderEngine::accept_embedding_deliveries_async(
    std::vector<EmbeddingDeliveryPlan> plans,
    std::function<void(std::vector<EmbeddingDeliveryAcceptance>)> done) {
  if (plans.empty()) {
    done({});
    return;
  }
  if (worker_clients_.empty()) {
    done(std::vector<EmbeddingDeliveryAcceptance>(
        plans.size(),
        EmbeddingDeliveryAcceptance{
            EmbeddingAcceptCode::REJECTED,
            "Embedding delivery is served by the encoder driver only"}));
    return;
  }
  worker_clients_.front()
      ->accept_embedding_deliveries_async(plans)
      .via(&folly::InlineExecutor::instance())
      .thenValue(std::move(done));
}

bool EncoderEngine::cancel_embedding_receive(std::string uid) {
  if (worker_clients_.empty()) {
    return false;
  }
  worker_clients_.front()
      ->cancel_embedding_request_async(uid)
      .via(&folly::InlineExecutor::instance())
      .thenTry([uid](folly::Try<bool> result) {
        if (!result.hasValue() || !result.value()) {
          LOG(WARNING) << "Encoder cancellation unavailable: request_uid="
                       << uid;
        }
      });
  return true;
}

void EncoderEngine::shutdown_embedding_resources() {
  if (worker_clients_.empty()) {
    return;
  }
  if (!worker_clients_.front()->shutdown_embedding_resources()) {
    LOG(ERROR) << "Could not confirm embedding send shutdown for worker rank "
                  "0; continuing shutdown";
  }
}

size_t EncoderEngine::device_count() const { return worker_clients_.size(); }

std::vector<int64_t> EncoderEngine::get_active_activation_memory() const {
  return collect_active_activation_memory(worker_clients_);
}

ForwardOutput EncoderEngine::step(std::vector<Batch>& /*batch*/) {
  NOT_IMPLEMENTED();
  return {};
}

void EncoderEngine::update_last_step_result(std::vector<Batch>& /*batch*/) {
  NOT_IMPLEMENTED();
}

}  // namespace xllm
