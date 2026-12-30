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

#include "core/distributed_runtime/vlm_master.h"

#include <glog/logging.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "api_service/call.h"
#include "core/common/instance_name.h"
#include "core/common/message.h"
#include "core/common/metrics.h"
#include "core/distributed_runtime/embedding_control_service.h"
#include "core/distributed_runtime/encoder_engine.h"
#include "core/distributed_runtime/speculative_engine.h"
#include "core/distributed_runtime/vlm_engine.h"
#include "core/framework/chat_template/chat_template.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/request/request.h"
#include "core/platform/device_name_utils.h"
#include "core/runtime/xservice_client.h"
#include "core/scheduler/disagg_pd_scheduler.h"
#include "core/scheduler/scheduler_factory.h"
#include "core/util/scope_guard.h"
#include "core/util/timer.h"
#include "core/util/utils.h"
#include "processors/deepseek_v41_prompt_processor.h"
#include "server/xllm_server_registry.h"

namespace xllm {

namespace {

bool should_use_vlm_speculative_engine(const Options& options) {
  if (SpeculativeConfig::is_suffix_algorithm(options.speculative_algorithm())) {
    return options.num_speculative_tokens() > 0;
  }
  return !options.draft_model_path().value_or("").empty();
}

EngineType select_engine_type(const Options& options) {
  if (options.instance_role() == InstanceRole::ENCODER) {
    return EngineType::ENCODER;
  }
  return should_use_vlm_speculative_engine(options) ? EngineType::VLMSSM
                                                    : EngineType::VLM;
}

// The embedding control server serves Accept RPCs at rpc_address.
InstanceInfo build_encoder_instance_info(const Options& options,
                                         std::string control_address) {
  InstanceInfo instance_info;
  instance_info.name = options.instance_name().value_or("");
  instance_info.rpc_address = std::move(control_address);
  instance_info.type = options.instance_role().to_string();
  instance_info.dp_size = options.dp_size();
  instance_info.kv_split_size =
      ParallelConfig::get_instance().kv_split_size_effective();
  return instance_info;
}

std::vector<Message> build_user_messages_from_image_urls(
    std::string prompt,
    const std::vector<std::string>& image_urls) {
  MMContentVec contents;
  contents.reserve(image_urls.size() + 1);
  for (const auto& url : image_urls) {
    contents.emplace_back("image_url", ImageURL{url});
  }
  contents.emplace_back("text", std::move(prompt));

  std::vector<Message> messages;
  messages.emplace_back("user", std::move(contents));
  return messages;
}

// Extracts the final prompt from a single message, concatenating its text
// contents in order and skipping non-text (image/video/audio) contents.
//
// The offline "prompt as-is" contract expects the caller to hand in exactly
// one message whose text is the final prompt already assembled with the
// chat template (images may ride along as non-text contents). Multi-turn
// conversations must go through the chat template path instead; joining
// their texts would silently mash the roles together, so any other message
// shape returns std::nullopt and fails the request.
std::optional<std::string> join_message_texts(
    const std::vector<Message>& messages) {
  if (messages.size() != 1) {
    return std::nullopt;
  }
  const auto& message = messages.front();
  if (auto text = std::get_if<std::string>(&message.content)) {
    return *text;
  }
  if (auto contents = std::get_if<MMContentVec>(&message.content)) {
    std::string prompt;
    for (const auto& content : *contents) {
      if (content.type == "text") {
        prompt += content.text;
      }
    }
    return prompt;
  }
  return std::nullopt;
}

// Throws std::invalid_argument describing the violation when messages do not
// satisfy the offline "prompt as-is" contract (see join_message_texts).
// Offline-only: raised on the caller thread so pybind surfaces it to the
// Python caller at the call site, instead of returning an empty prompt that
// is hard to trace.
[[noreturn]] void throw_prompt_as_is_error(
    const std::vector<Message>& messages) {
  std::string roles;
  for (const auto& message : messages) {
    if (!roles.empty()) {
      roles += ", ";
    }
    roles += message.role;
  }
  throw std::invalid_argument(
      "use_prompt_as_is expects exactly 1 message holding the final prompt "
      "(images allowed as non-text contents), got " +
      std::to_string(messages.size()) + " messages [" + roles +
      "]; apply the chat template for multi-turn conversations");
}

}  // namespace

VLMMaster::VLMMaster(const Options& options)
    : Master(options, select_engine_type(options)) {
  if (!is_leader()) {
    return;
  }

  CHECK(engine_->init(master_status_));

  model_args_ = engine_->model_args();

  if (options_.enable_service_routing()) {
    XServiceClient* xservice_client = XServiceClient::get_instance();
    xservice_client->set_rate_limiter(get_rate_limiter());
    if (!xservice_client->init(options_.etcd_addr().value_or(""),
                               options_.instance_name().value_or(""),
                               engine_->block_manager_pool(),
                               options_.etcd_namespace().value_or(""))) {
      LOG(FATAL) << "XServiceClient init fail!";
      return;
    }
  }

  if (options_.instance_role() == InstanceRole::ENCODER) {
    create_encoder_scheduler();
  } else {
    create_generation_scheduler();
  }
  initialize_request_handling();
}

void VLMMaster::create_encoder_scheduler() {
  // The control server serves Accept RPCs and is the registered address.
  const std::string control_address = start_embedding_control_server();
  auto* encoder_engine = dynamic_cast<EncoderEngine*>(engine_.get());
  CHECK(encoder_engine != nullptr);
  const uint64_t input_limit = encoder_engine->forward_input_limit();
  // Leave headroom for ForwardSharedMemoryManager batch headers and
  // alignment so scheduled batches fit without single-item fallback.
  constexpr uint64_t kBatchHeaderHeadroomBytes = 64 * 1024;
  uint64_t max_bytes_per_batch = 0;
  if (input_limit < std::numeric_limits<uint64_t>::max()) {
    max_bytes_per_batch = input_limit > kBatchHeaderHeadroomBytes
                              ? input_limit - kBatchHeaderHeadroomBytes
                              : input_limit;
  }
  EncodeScheduler::Options scheduler_options;
  scheduler_options.max_request_per_batch(options_.max_seqs_per_batch())
      .max_cost_per_batch(options_.max_tokens_per_batch())
      .max_bytes_per_batch(max_bytes_per_batch)
      .max_queue_delay_us(options_.max_queue_delay_us())
      .request_queue_size(std::max<size_t>(
          1024, static_cast<size_t>(options_.max_seqs_per_batch()) * 4))
      .disable_log_stats(options_.disable_log_stats())
      .server_idx(options_.server_idx());
  auto encode_scheduler = std::make_unique<EncodeScheduler>(
      [encoder_engine](EncodeBatch& batch) { encoder_engine->step(batch); },
      scheduler_options);
  if (options_.enable_service_routing()) {
    XServiceClient* xservice_client = XServiceClient::get_instance();
    xservice_client->set_scheduler(encode_scheduler.get());
    xservice_client->set_engine(engine_.get());
    xservice_client->register_instance(
        build_encoder_instance_info(options_, control_address));
  }
  scheduler_ = std::move(encode_scheduler);
}

void VLMMaster::create_generation_scheduler() {
  ContinuousScheduler::Options scheduler_options;
  scheduler_options.rate_limiter(get_rate_limiter());
  scheduler_options.max_tokens_per_batch(options_.max_tokens_per_batch())
      .max_seqs_per_batch(options_.max_seqs_per_batch())
      .max_tokens_per_chunk_for_prefill(
          options_.max_tokens_per_chunk_for_prefill())
      .num_speculative_tokens(options_.num_speculative_tokens())
      .nnodes(options_.nnodes())
      .speculative_algorithm(options_.speculative_algorithm())
      .dp_size(options_.dp_size())
      .cp_size(options_.cp_size())
      .enable_disagg_pd(options_.enable_disagg_pd())
      .enable_chunked_prefill(options_.enable_chunked_prefill())
      .instance_name(options_.instance_name())
      .instance_role(options_.instance_role())
      .kv_cache_transfer_mode(options_.kv_cache_transfer_mode())
      .enable_service_routing(options_.enable_service_routing())
      .disable_log_stats(options_.disable_log_stats())
      .priority_strategy(options_.priority_strategy())
      .enable_online_preempt_offline(options_.enable_online_preempt_offline())
      .enable_profile_step_time(options_.enable_profile_step_time())
      .enable_profile_token_budget(options_.enable_profile_token_budget())
      .enable_latency_aware_schedule(options_.enable_latency_aware_schedule())
      .profile_max_prompt_length(options_.profile_max_prompt_length())
      .enable_profile_kv_blocks(options_.enable_profile_kv_blocks())
      .disable_ttft_profiling(options_.disable_ttft_profiling())
      .enable_forward_interruption(options_.enable_forward_interruption())
      .max_global_ttft_ms(options_.max_global_ttft_ms())
      .max_global_tpot_ms(options_.max_global_tpot_ms())
      .enable_schedule_overlap(options_.enable_schedule_overlap())
      .server_idx(options_.server_idx());
  scheduler_ = std::unique_ptr<Scheduler>(
      create_continuous_scheduler(engine_.get(), scheduler_options));
  if (auto* hierarchy_pool = engine_->hierarchy_block_manager_pool();
      hierarchy_pool != nullptr) {
    Scheduler* scheduler = generation_scheduler();
    auto* continuous_scheduler = dynamic_cast<ContinuousScheduler*>(scheduler);
    CHECK(continuous_scheduler != nullptr);
    hierarchy_cache_coordinator_ = std::make_unique<HierarchyCacheCoordinator>(
        engine_.get(), hierarchy_pool, scheduler);
    continuous_scheduler->set_hierarchy_cache_coordinator(
        hierarchy_cache_coordinator_.get());
  }
  if (engine_->can_receive_embeddings()) {
    engine_->set_embedding_report_endpoint(start_embedding_control_server());
  }

  if (options_.enable_service_routing()) {
    // P/D descriptors must use the loaded VLM runtime independently of the
    XServiceClient::get_instance()->set_engine(engine_.get());
    XServiceClient::get_instance()->register_instance(
        generation_scheduler()->get_instance_info());
  }
}

void VLMMaster::initialize_request_handling() {
  // Match LLMMaster: honour the native C++ template for supported models
  // (deepseek_v32/v4/v41) and fall back to Jinja otherwise. DeepSeek-V4.1
  // ships no Jinja chat_template, so the hardcoded Jinja path could not even
  // render a text-only prompt.
  tokenizer_ = engine_->tokenizer()->clone();
  if (util::is_deepseek_v41_family_model_type(model_args_.model_type())) {
    CHECK(validate_deepseek_v41_tokenizer_binding(*tokenizer_,
                                                  model_args_.image_token_id()))
        << "DeepSeek-V4.1 tokenizer does not bind "
        << kDeepseekV41ImagePlaceholder
        << " to image_token_id=" << model_args_.image_token_id()
        << " with compress-pad " << kDeepseekV41ImagePlaceholder << " / "
        << kDeepseekV41ImagePadPlaceholder << " or 1017 reading-order "
        << kDeepseekV41ReadingOrderImagePlaceholder;
  }
  bool deepseek_v41_compress_pad_layout = true;
  if (util::is_deepseek_v41_family_model_type(model_args_.model_type()) &&
      model_args_.image_token_id() >= 0) {
    deepseek_v41_compress_pad_layout = uses_deepseek_v41_compress_pad_layout(
        *tokenizer_, model_args_.image_token_id());
  }
  chat_template_ = ChatTemplate::create(engine_->tokenizer_args(),
                                        model_args_.model_type(),
                                        deepseek_v41_compress_pad_layout);
  processor_ = create_multimodal_processor(model_args_,
                                           tokenizer_,
                                           options_.max_processor_cache_items(),
                                           engine_->tokenizer_args());

  request_factory_ = std::make_unique<VLMRequestFactory>(
      processor_.get(),
      chat_template_.get(),
      tokenizer_.get(),
      &model_args_,
      &options_,
      get_rate_limiter(),
      [](const std::vector<RequestOutput>& outputs) {
        return XServiceClient::get_instance()->generations(outputs);
      });

  threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/options_.num_request_handling_threads(),
      /*cpu_binding=*/false,
      /*pool_name=*/"VLMMaster.request");
  // Service selects preprocessing candidates independently of generation roles.
  if (options_.enable_service_routing()) {
    preprocess_threadpool_ = std::make_unique<ThreadPool>(
        /*num_threads=*/16,
        /*cpu_binding=*/false,
        /*pool_name=*/"VLMMaster.preprocess");
  }
}

VLMMaster::~VLMMaster() { shutdown(); }

void VLMMaster::shutdown() {
  if (shutdown_started_.exchange(true, std::memory_order_relaxed)) {
    return;
  }

  // Decode needs step() to finish requests and expire PUSH leases.
  if (options_.enable_service_routing() && is_leader()) {
    if (auto* pd = dynamic_cast<DisaggPDScheduler*>(generation_scheduler())) {
      pd->withdraw_and_drain_links();
    }
  }

  // Drain and join the request thread pool before any of the members its
  // worker lambdas touch are destroyed. Those lambdas dereference
  // request_factory_ (as well as scheduler_ and the rate limiter), but
  // request_factory_ is declared after threadpool_ in the header, so member
  // destruction would otherwise free the factory while pool workers are still
  // in flight. ~ThreadPool only signals/joins its workers when the pool is
  // destroyed, so reset it here explicitly while all dependencies are alive.
  // Done before joining loop_thread_ so the scheduler keeps advancing while the
  // pool drains.
  preprocess_threadpool_.reset();
  threadpool_.reset();
  if (hierarchy_cache_coordinator_ != nullptr) {
    hierarchy_cache_coordinator_->stop_ingress();
  }

  stop_loop_.store(true, std::memory_order_relaxed);
  if (loop_thread_.joinable()) {
    loop_thread_.join();
  }
  if (options_.enable_service_routing() && is_leader()) {
    // Quiesce borrowed-pointer readers before destroying the scheduler; output
    // RPC channels must remain alive until scheduler callbacks have drained.
    XServiceClient* client = XServiceClient::get_instance();
    client->stop_background_workers();
    scheduler_ = std::monostate{};
    client->shutdown();
  }
  // A Python reference can keep the object alive past interpreter shutdown.
  // Stop its resource users and release all derived borrowers before engine_.
  request_factory_.reset();
  tokenizer_.reset();
  processor_.reset();
  chat_template_.reset();
  if (hierarchy_cache_coordinator_ != nullptr) {
    hierarchy_cache_coordinator_->stop_ingress();
  }
  scheduler_ = std::monostate{};
  hierarchy_cache_coordinator_.reset();
  stop_embedding_control_server();
  engine_.reset();
}

void VLMMaster::preprocess(PreparedMultimodalInput input,
                           PreprocessCallback callback) {
  preprocess_threadpool_->schedule([this,
                                    input = std::move(input),
                                    callback = std::move(callback)]() mutable {
    Status status = request_factory_->preprocess(input);
    if (!status.ok()) {
      callback(std::move(status), {}, {});
      return;
    }
    callback({}, std::move(input.metadata), std::move(input.token_ids));
  });
}

std::optional<std::string> VLMMaster::registered_model_revision() const {
  auto registered =
      XServiceClient::get_instance()->registered_provider_snapshot();
  if (!registered) {
    return std::nullopt;
  }
  return registered->first.model().model_revision();
}

void VLMMaster::enqueue_request(RequestParams sp,
                                std::optional<Call*> call,
                                OutputCallback callback,
                                RequestLatency latency,
                                RequestFactory create_request) {
  Scheduler* const scheduler = generation_scheduler();
  CHECK(scheduler != nullptr) << "Generation requires a scheduler";
  scheduler->incr_pending_requests(1);
  auto cb = [callback = std::move(callback)](const RequestOutput& output) {
    output.log_request_status();
    return callback(output);
  };

  threadpool_->schedule([this,
                         scheduler,
                         sp = std::move(sp),
                         call,
                         callback = std::move(cb),
                         latency,
                         create_request = std::move(create_request)]() mutable {
    std::optional<AutoCounter> latency_counter;
    if (latency == RequestLatency::CHAT) {
      latency_counter.emplace(COUNTER_request_handling_latency_seconds_chat);
    } else if (latency == RequestLatency::COMPLETION) {
      latency_counter.emplace(
          COUNTER_request_handling_latency_seconds_completion);
    }

    ScopeGuard timing_guard([timing = sp.timing] {
      timing->update_from_finished_request(/*generation_complete=*/false);
    });

    // remove the pending request after scheduling
    SCOPE_GUARD([scheduler] { scheduler->decr_pending_requests(); });

    // Guard the rate-limit slot acquired at the service entry.
    xllm::ScopeGuard rate_limit_guard(
        [this] { get_rate_limiter()->decrease_one_request(); });

    // verify the prompt
    if (!sp.verify_params(callback)) {
      return;
    }

    rate_limit_guard.dismiss();
    // Retain a callback for rejection if the scheduler queue is full.
    auto request = create_request(sp, callback, call);
    if (!request) {
      return;
    }

    const bool admitted = hierarchy_cache_coordinator_ != nullptr
                              ? hierarchy_cache_coordinator_->submit(request)
                              : scheduler->add_request(request);
    if (!admitted) {
      // Set the terminal outcome before the callback. The scope guard repeats
      // this idempotent update on exit intentionally.
      Status status(StatusCode::RESOURCE_EXHAUSTED,
                    "No available resources to schedule request",
                    FailureReason::TEMPORARY_OVERLOAD);
      request->record_timing_failure(status);
      callback(
          {std::move(status), sp.service_request_id, sp.source_xservice_addr});
    } else {
      timing_guard.dismiss();
    }
  });
}

void VLMMaster::handle_request(std::string prompt,
                               MMData mm_data,
                               RequestParams sp,
                               std::optional<Call*> call,
                               OutputCallback callback) {
  sp.timing = RequestTiming::start_ingress(std::move(sp.timing));
  enqueue_request(
      std::move(sp),
      call,
      std::move(callback),
      RequestLatency::COMPLETION,
      [this, prompt = std::move(prompt), mm_data = std::move(mm_data)](
          const RequestParams& sp,
          const OutputCallback& callback,
          std::optional<Call*> call) mutable {
        return request_factory_->create_request(
            std::move(prompt), std::move(mm_data), sp, call, callback);
      });
}

void VLMMaster::handle_request(std::vector<Message> messages,
                               RequestParams sp,
                               BinaryPayload payload,
                               std::optional<Call*> call,
                               OutputCallback callback,
                               bool use_prompt_as_is) {
  // Offline-only guard: fail loudly on the caller thread (pybind surfaces
  // the exception to the Python caller) before any scheduling side effect.
  if (use_prompt_as_is && !join_message_texts(messages).has_value()) {
    throw_prompt_as_is_error(messages);
  }

  sp.timing = RequestTiming::start_ingress(std::move(sp.timing));
  enqueue_request(std::move(sp),
                  call,
                  std::move(callback),
                  RequestLatency::CHAT,
                  [this,
                   messages = std::move(messages),
                   payload = std::move(payload),
                   use_prompt_as_is](const RequestParams& sp,
                                     const OutputCallback& callback,
                                     std::optional<Call*> call) mutable {
                    return request_factory_->create_request(std::move(messages),
                                                            sp,
                                                            std::move(payload),
                                                            call,
                                                            callback,
                                                            use_prompt_as_is);
                  });
}

void VLMMaster::handle_request(PreparedMultimodalInput input,
                               RequestParams sp,
                               std::optional<Call*> call,
                               OutputCallback callback,
                               bool is_chat) {
  // Ingress rejects embedding sources this instance cannot receive.
  CHECK(!has_remote_embeddings(input.embedding_receive) ||
        engine_->can_receive_embeddings());
  sp.timing = RequestTiming::start_ingress(std::move(sp.timing));
  enqueue_request(
      std::move(sp),
      call,
      std::move(callback),
      is_chat ? RequestLatency::CHAT : RequestLatency::COMPLETION,
      [this, input = std::move(input)](const RequestParams& sp,
                                       const OutputCallback& callback,
                                       std::optional<Call*> call) mutable {
        return request_factory_->create_request(
            std::move(input), sp, call, callback);
      });
}

void VLMMaster::handle_encode_request(EncodeInput input,
                                      Call* call,
                                      EncodeRequest::Callback callback) {
  EncodeScheduler* const scheduler = encoder_scheduler();
  CHECK(scheduler != nullptr) << "Encode requires an ENCODER instance";
  scheduler->incr_pending_requests(1);
  threadpool_->schedule([this,
                         scheduler,
                         input = std::move(input),
                         call,
                         callback = std::move(callback)]() mutable {
    SCOPE_GUARD([scheduler] { scheduler->decr_pending_requests(); });
    if (call != nullptr && call->is_disconnected()) {
      rate_limiter_.decrease_one_request();
      callback(EncoderResult{
          .status = {StatusCode::CANCELLED, "Encoder request disconnected"}});
      return;
    }
    // The factory releases the rate-limit slot on failure; the request owns it
    // afterwards.
    std::shared_ptr<EncodeRequest> request =
        request_factory_->create_encode_request(
            std::move(input), call, std::move(callback));
    if (request == nullptr) {
      return;
    }
    if (!scheduler->add_request(request)) {
      request->fail(Status(StatusCode::RESOURCE_EXHAUSTED,
                           "No available resources to schedule request",
                           FailureReason::TEMPORARY_OVERLOAD));
    }
  });
}

void VLMMaster::handle_batch_request(std::vector<std::string> prompts,
                                     std::vector<MMData> mm_datas,
                                     std::vector<RequestParams> sps,
                                     BatchOutputCallback callback) {
  CHECK(prompts.size() == sps.size() || sps.size() == 1)
      << "Number of prompts and sampling parameters should be the same";

  const size_t num_requests = prompts.size();
  for (size_t i = 0; i < num_requests; ++i) {
    handle_request(std::move(prompts[i]),
                   std::move(mm_datas[i]),
                   // the sampling parameter may be shared
                   sps.size() == 1 ? sps[0] : std::move(sps[i]),
                   /*call=*/std::nullopt,
                   [i, callback](const RequestOutput& output) {
                     return callback(i, output);
                   });
  }
}

// Offline batch entry aligned with the vllm-ascend offline behavior: each
// prompt is handed in as the final prompt and is used as-is, without applying
// the chat template again (double assembly duplicates the vision placeholders
// and crashes prompt processing). This only affects offline inference; the
// online serving path still applies the chat template.
void VLMMaster::handle_batch_request_with_image_urls(
    std::vector<std::string> prompts,
    std::vector<std::vector<std::string>> image_urls,
    std::vector<RequestParams> sps,
    BatchOutputCallback callback) {
  CHECK(prompts.size() == image_urls.size())
      << "Number of prompts and image urls should be the same";
  CHECK(prompts.size() == sps.size() || sps.size() == 1)
      << "Number of prompts and sampling parameters should be the same";

  const size_t num_requests = prompts.size();
  std::vector<std::vector<Message>> conversations;
  conversations.reserve(num_requests);
  for (size_t i = 0; i < num_requests; ++i) {
    conversations.push_back(build_user_messages_from_image_urls(
        std::move(prompts[i]), image_urls[i]));
  }

  for (size_t i = 0; i < num_requests; ++i) {
    // Offline vLLM-style requests hand in a final prompt. The text-only
    // offline path never applies the chat template either, so use the
    // prompt as-is instead of re-assembling it (double assembly duplicates
    // the vision placeholders and crashes prompt processing).
    handle_request(
        std::move(conversations[i]),
        // the sampling parameter may be shared
        sps.size() == 1 ? sps[0] : std::move(sps[i]),
        BinaryPayload(),
        /*call=*/std::nullopt,
        [i, callback](const RequestOutput& output) {
          return callback(i, output);
        },
        /*use_prompt_as_is=*/true);
  }
}

void VLMMaster::handle_batch_request(
    std::vector<std::vector<Message>> conversations,
    std::vector<RequestParams> sps,
    BatchOutputCallback callback) {
  CHECK(conversations.size() == sps.size() || sps.size() == 1)
      << "Number of conversations and sampling parameters should be the same";

  const size_t num_requests = conversations.size();
  for (size_t i = 0; i < num_requests; ++i) {
    handle_request(std::move(conversations[i]),
                   // the sampling parameter may be shared
                   sps.size() == 1 ? sps[0] : std::move(sps[i]),
                   BinaryPayload(),
                   /*call=*/std::nullopt,
                   [i, callback](const RequestOutput& output) {
                     return callback(i, output);
                   });
  }
}

void VLMMaster::run() {
  if (!is_leader()) {
    Master::run();
    return;
  }

  const bool already_running = running_.load(std::memory_order_relaxed);
  if (already_running) {
    LOG(WARNING) << "VLMMaster is already running.";
    return;
  }

  running_.store(true, std::memory_order_relaxed);
  loop_thread_ = std::thread([this]() {
    running_.store(true, std::memory_order_relaxed);
    const auto timeout = absl::Milliseconds(500);
    SchedulerBase* const scheduler = active_scheduler();
    CHECK(scheduler != nullptr);
    while (!stop_loop_.load(std::memory_order_relaxed)) {
      scheduler->step(timeout);
    }
    running_.store(false, std::memory_order_relaxed);
  });
}

void VLMMaster::generate() {
  DCHECK(options_.enable_schedule_overlap())
      << "Mode generate does not support schedule overlap yet.";
  const bool already_running = running_.load(std::memory_order_relaxed);
  if (already_running) {
    LOG(WARNING) << "Generate is already running.";
    return;
  }

  running_.store(true, std::memory_order_relaxed);
  SchedulerBase* const scheduler = active_scheduler();
  CHECK(scheduler != nullptr);
  scheduler->generate();
  running_.store(false, std::memory_order_relaxed);
}

void VLMMaster::prepare_embedding_shutdown() {
  if (embedding_control_server_name_.empty()) {
    return;
  }
  engine_->shutdown_embedding_resources();
  // Withdrawing registration can cause the worker processes to stop.
  if (options_.enable_service_routing()) {
    XServiceClient::get_instance()->withdraw_instance_registration();
  }
}

std::string VLMMaster::start_embedding_control_server() {
  embedding_control_server_name_ =
      "EmbeddingControlServer" + std::to_string(options_.server_idx());
  auto* server = ServerRegistry::get_instance().register_server(
      embedding_control_server_name_);
  CHECK(server->start(std::make_unique<EmbeddingControlService>(*engine_)))
      << "Failed to start the embedding control server on port "
      << MultimodalConfig::get_instance().embedding_control_port();
  return server->listen_address();
}

void VLMMaster::stop_embedding_control_server() {
  if (embedding_control_server_name_.empty()) {
    return;
  }
  // The service borrows engine_; drain its RPCs before the engine is released.
  ServerRegistry::get_instance().unregister_server(
      embedding_control_server_name_);
  embedding_control_server_name_.clear();
}
}  // namespace xllm
