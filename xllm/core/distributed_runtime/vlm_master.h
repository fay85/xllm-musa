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

#include <folly/Function.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "common/options.h"
#include "common/types.h"
#include "core/framework/multimodal/mm_input.h"
#include "core/hierarchy_cache/hierarchy_cache_coordinator.h"
#include "core/util/binary_payload.h"
#include "engine.h"
#include "framework/chat_template/chat_template.h"
#include "framework/request/encode_request.h"
#include "framework/request/request_output.h"
#include "framework/request/request_params.h"
#include "framework/request/vlm_request_factory.h"
#include "framework/tokenizer/tokenizer.h"
#include "master.h"
#include "scheduler/continuous_scheduler.h"
#include "scheduler/encode_scheduler.h"
#include "xllm/processors/multimodal_processor.h"

namespace xllm {

class VLMMaster : public Master {
 public:
  explicit VLMMaster(const Options& options);
  ~VLMMaster();

  // Terminally drain requests and release engine resources. Request APIs must
  // not be used afterwards; repeated shutdown and destruction are harmless.
  void shutdown();

  void prepare_embedding_shutdown();
  bool cancel_embedding_receive(const std::string& uid) {
    return engine_->cancel_embedding_receive(uid);
  }

  // completion
  void handle_request(std::string prompt,
                      MMData mm_data,
                      RequestParams sp,
                      std::optional<Call*> call,
                      OutputCallback callback);

  // chat
  void handle_request(std::vector<Message> messages,
                      RequestParams sp,
                      BinaryPayload payload,
                      std::optional<Call*> call,
                      OutputCallback callback,
                      bool use_prompt_as_is = false);

  // A multimodal prompt with input.embedding_receive.sources receives remote
  // encoder outputs instead of processing local media in input.
  void handle_request(PreparedMultimodalInput input,
                      RequestParams sp,
                      std::optional<Call*> call,
                      OutputCallback callback,
                      bool is_chat);

  // Encoder stage: encodes one multimodal item and publishes its embedding.
  // Only an ENCODER instance serves this entry.
  void handle_encode_request(EncodeInput input,
                             Call* call,
                             EncodeRequest::Callback callback);

  // batch completion
  void handle_batch_request(std::vector<std::string> prompts,
                            std::vector<MMData> mm_datas,
                            std::vector<RequestParams> sps,
                            BatchOutputCallback callback);

  // batch completion with image urls/paths (no python image processor)
  void handle_batch_request_with_image_urls(
      std::vector<std::string> prompts,
      std::vector<std::vector<std::string>> image_urls,
      std::vector<RequestParams> sps,
      BatchOutputCallback callback);

  // batch chat
  void handle_batch_request(std::vector<std::vector<Message>> conversations,
                            std::vector<RequestParams> sps,
                            BatchOutputCallback callback);

  // start the handling loop
  void run() override;

  // generate will run all requests, this is an blocking call
  void generate();

  using PreprocessCallback =
      std::function<void(Status, MMData, std::vector<int32_t>)>;
  // With empty media, metadata from an earlier call is expanded into the
  // prompt without loading or preprocessing media.
  void preprocess(PreparedMultimodalInput input, PreprocessCallback callback);

  // Model revision of the registered provider, or nullopt before registration.
  std::optional<std::string> registered_model_revision() const;

  // Fixed at engine initialization: whether embedding sources can be received.
  bool can_receive_embeddings() const {
    return engine_->can_receive_embeddings();
  }

  int get_image_limit() const { return options_.limit_image_per_prompt(); }

  const std::string& model_type() const { return model_args_.model_type(); }

 private:
  using Task = folly::Function<void()>;

  enum class RequestLatency : int8_t { NONE, CHAT, COMPLETION };
  using RequestFactory =
      folly::Function<std::shared_ptr<Request>(const RequestParams&,
                                               const OutputCallback&,
                                               std::optional<Call*>)>;

  // Shared work for every request entry point: pending accounting, rate-limit
  // guard, parameter validation, factory call and queue-full rejection.
  void enqueue_request(RequestParams sp,
                       std::optional<Call*> call,
                       OutputCallback callback,
                       RequestLatency latency,
                       RequestFactory create_request);

  // ENCODER assembly: the dynamic batch scheduler and its registration.
  void create_encoder_scheduler();
  // Non-ENCODER assembly: the continuous scheduler and its registration.
  void create_generation_scheduler();
  // Processor, request factory and request thread pools.
  void initialize_request_handling();
  // Separate listener for encoder Accept and Prefill Report RPCs.
  std::string start_embedding_control_server();
  void stop_embedding_control_server();
  std::string embedding_control_server_name_;

  // Declared before scheduler_ so teardown destroys scheduler_ before the
  // coordinator and engine_.
  std::unique_ptr<HierarchyCacheCoordinator> hierarchy_cache_coordinator_;

  // The scheduler serving this instance; the alternative encodes the role.
  using SchedulerHolder = std::variant<std::monostate,
                                       std::unique_ptr<Scheduler>,
                                       std::unique_ptr<EncodeScheduler>>;
  SchedulerHolder scheduler_;

  SchedulerBase* active_scheduler() {
    if (auto* holder = std::get_if<std::unique_ptr<Scheduler>>(&scheduler_)) {
      return holder->get();
    }
    if (auto* holder =
            std::get_if<std::unique_ptr<EncodeScheduler>>(&scheduler_)) {
      return holder->get();
    }
    return nullptr;
  }
  Scheduler* generation_scheduler() {
    auto* holder = std::get_if<std::unique_ptr<Scheduler>>(&scheduler_);
    return holder != nullptr ? holder->get() : nullptr;
  }
  EncodeScheduler* encoder_scheduler() {
    auto* holder = std::get_if<std::unique_ptr<EncodeScheduler>>(&scheduler_);
    return holder != nullptr ? holder->get() : nullptr;
  }

  // model args
  ModelArgs model_args_;

  // thread pool for handling requests. Its worker lambdas dereference
  // request_factory_ and the schedulers, so the pool is explicitly reset
  // (drained/joined) in ~VLMMaster before those members are destroyed.
  std::unique_ptr<ThreadPool> threadpool_;
  std::unique_ptr<ThreadPool> preprocess_threadpool_;

  std::unique_ptr<ChatTemplate> chat_template_;
  std::unique_ptr<MultimodalProcessorBase> processor_;
  std::shared_ptr<Tokenizer> tokenizer_;

  // builds Request aggregates from prompts/messages + multimodal data
  std::unique_ptr<VLMRequestFactory> request_factory_;

  // thread for moving forward the scheduler
  std::thread loop_thread_;

  // Only one caller drains the instance. Keep stepping until it finishes.
  std::atomic_bool shutdown_started_{false};
  std::atomic_bool stop_loop_{false};

  // flag to indicate if the handler is running
  std::atomic_bool running_{false};
};

}  // namespace xllm
