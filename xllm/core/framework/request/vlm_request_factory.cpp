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

#include "vlm_request_factory.h"

#include <glog/logging.h>

#include <algorithm>
#include <future>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "api_service/call.h"
#include "common/macros.h"
#include "common/metrics.h"
#include "core/common/message.h"
#include "core/framework/chat_template/tool_call_arguments.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/multimodal/mm_input.h"
#include "core/util/threadpool.h"
#include "core/util/env_var.h"
#include "core/util/hash_util.h"
#include "core/util/threadpool.h"
#include "framework/multimodal/mm_batch_data.h"
#include "framework/tokenizer/tokenizer.h"
#include "util/scope_guard.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

namespace {

bool has_valid_pretokenized_text(const std::vector<int32_t>& token_ids,
                                 const Tokenizer& tokenizer) {
  // Reject a negative first token before FastTokenizer materializes its vocab.
  if (token_ids.empty() || token_ids.front() < 0) {
    return false;
  }
  const int64_t vocab_size = static_cast<int64_t>(tokenizer.vocab_size());
  return vocab_size > 0 &&
         !util::find_out_of_vocab_token(token_ids, vocab_size).has_value();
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

VLMRequestFactory::VLMRequestFactory(MultimodalProcessorBase* processor,
                                     ChatTemplate* chat_template,
                                     const Tokenizer* tokenizer,
                                     const ModelArgs* model_args,
                                     const Options* options,
                                     RateLimiter* rate_limiter,
                                     OutputsFunc rpc_response_handler)
    : rpc_response_handler_(std::move(rpc_response_handler)),
      processor_(processor),
      chat_template_(chat_template),
      tokenizer_(tokenizer),
      model_args_(model_args),
      options_(options),
      rate_limiter_(rate_limiter) {
  CHECK(processor_ != nullptr);
  CHECK(chat_template_ != nullptr);
  CHECK(tokenizer_ != nullptr);
  CHECK(model_args_ != nullptr);
  CHECK(options_ != nullptr);
  CHECK(rate_limiter_ != nullptr);
  // Wave 5B-0: enable content-hashed base64 image decode cache (default 1024 items).
  int64_t proc_cache_items = options_->max_processor_cache_items();
  if (proc_cache_items <= 0) {
    const char* env_pc = std::getenv("XLLM_VLM_DEFAULT_PROCESSOR_CACHE_ITEMS");
    proc_cache_items = (env_pc != nullptr && env_pc[0] != '\0') ? std::strtoll(env_pc, nullptr, 10) : 1024;
  }
  if (proc_cache_items > 0) {
    dataurl_cache_ = std::make_unique<ProcessorCache>(proc_cache_items);
    LOG(INFO) << "V41_W5B_PROCESSOR_CACHE_ACTIVE items=" << proc_cache_items;
  }
}

Status VLMRequestFactory::preprocess(PreparedMultimodalInput& input) const {
  std::vector<Message> messages;
  messages.reserve(1);
  messages.emplace_back("user", std::move(input.media));
  Status status =
      process_media(messages, std::move(input.payload), input.metadata);
  if (!status.ok()) {
    return status;
  }
  if (input.prompt && !processor_->process_prompt(
                          *input.prompt, input.metadata, input.token_ids)) {
    return {StatusCode::INVALID_ARGUMENT, "Failed to process prompt."};
  }
  return {};
}

Status VLMRequestFactory::process_media(const std::vector<Message>& messages,
                                        BinaryPayload payload,
                                        MMData& mm_data) const {
  static MMInputTransfer mm_input_transfer;
  auto is_cacheable_base64_image = [](const MMContent& content) {
    if ((content.type != "image" && content.type != "image_url") ||
        content.binary.has_value()) {
      return false;
    }
    const std::string& url = content.image_url.url;
    return url.compare(0, 10, "data:image") == 0 &&
           url.find(";base64,") != std::string::npos;
  };

  if (dataurl_cache_ != nullptr) {
    struct MissSlot {
      size_t flat_idx = 0;
      std::optional<XXH3Key> url_key;
    };
    std::vector<std::optional<MMDataItem>> hits;
    std::vector<MissSlot> miss_slots;
    MMContentVec miss_mmc;
    size_t total_mm_items = 0;

    Timer transfer_timer;
    std::vector<const MMContent*> flat_items;
    std::vector<size_t> hashable_indices;
    for (const auto& message : messages) {
      const auto* mmc = std::get_if<MMContentVec>(&message.content);
      if (mmc == nullptr) {
        continue;
      }
      for (const auto& item : *mmc) {
        if (item.type == "text") {
          continue;
        }
        const size_t flat_idx = flat_items.size();
        flat_items.push_back(&item);
        if (is_cacheable_base64_image(item)) {
          hashable_indices.push_back(flat_idx);
        }
      }
    }
    total_mm_items = flat_items.size();
    std::vector<std::optional<XXH3Key>> computed_keys(total_mm_items);
    if (hashable_indices.size() >= 2) {
      static ThreadPool kUrlHashPool(16, /*cpu_binding=*/false, "VlmUrlHash");
      TaskGroup hash_group(hashable_indices.size() - 1);
      for (size_t k = 1; k < hashable_indices.size(); ++k) {
        const size_t idx = hashable_indices[k];
        kUrlHashPool.schedule(hash_group.wrap([&, idx]() {
          computed_keys[idx] = hash_string(flat_items[idx]->image_url.url);
        }));
      }
      computed_keys[hashable_indices[0]] =
          hash_string(flat_items[hashable_indices[0]]->image_url.url);
      hash_group.wait();
    } else {
      for (size_t idx : hashable_indices) {
        computed_keys[idx] = hash_string(flat_items[idx]->image_url.url);
      }
    }
    hits.reserve(total_mm_items);
    for (size_t flat_idx = 0; flat_idx < total_mm_items; ++flat_idx) {
      const MMContent& item = *flat_items[flat_idx];
      if (computed_keys[flat_idx].has_value()) {
        const XXH3Key url_key = *computed_keys[flat_idx];
        std::optional<MMDataItem> cached = dataurl_cache_->lookup(url_key);
        if (cached.has_value()) {
          hits.emplace_back(std::move(cached));
          continue;
        }
        hits.emplace_back(std::nullopt);
        miss_slots.emplace_back(MissSlot{flat_idx, url_key});
        miss_mmc.emplace_back(item);
      } else {
        hits.emplace_back(std::nullopt);
        miss_slots.emplace_back(MissSlot{flat_idx, std::nullopt});
        miss_mmc.emplace_back(item);
      }
    }

    if (total_mm_items == 0) {
      return {};
    }

    if (!miss_mmc.empty()) {
      std::vector<Message> miss_messages;
      miss_messages.emplace_back("user", std::move(miss_mmc));
      MMInput mm_inputs(std::move(payload));
      const MMErrCode code = mm_input_transfer.trans(miss_messages, mm_inputs);
      HISTOGRAM_OBSERVE(
          mm_transfer_latency_milliseconds,
          static_cast<int64_t>(transfer_timer.elapsed_milliseconds()));
      MULTI_COUNTER_ADD(mm_input_stage_failures_total,
                        "transfer",
                        code == MMErrCode::SUCCESS ? 0 : 1);
      if (code != MMErrCode::SUCCESS) {
        const std::string error_message = MMErrToString(code);
        LOG(ERROR) << error_message;
        return {StatusCode::INVALID_ARGUMENT, error_message};
      }
      const double prof_trans_ms = transfer_timer.elapsed_milliseconds();
      if (!mm_inputs.empty()) {
        Timer processor_timer;
        MMData miss_data;
        const bool ok = processor_->process_multimodal(mm_inputs, miss_data);
        const double prof_imgproc_ms = processor_timer.elapsed_milliseconds();
        static const int vlm_prof_m = []() {
          const char* e = std::getenv("XLLM_VLM_STAGE_PROFILE");
          return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
        }();
        if (vlm_prof_m > 0) {
          LOG_FIRST_N(INFO, 40) << "VLM_PROF_MEDIA_SPLIT misses=" << miss_slots.size()
                                << " trans_ms=" << prof_trans_ms
                                << " imgproc_ms=" << prof_imgproc_ms;
        }
        HISTOGRAM_OBSERVE(
            mm_processor_latency_milliseconds,
            static_cast<int64_t>(prof_imgproc_ms));
        MULTI_COUNTER_ADD(
            mm_input_stage_failures_total, "processor", ok ? 0 : 1);
        if (!ok) {
          return {StatusCode::INVALID_ARGUMENT,
                  "Failed to process multimodal input."};
        }
        if (miss_data.hold<MMItemVec>() &&
            miss_data.items<MMItemVec>().size() == miss_slots.size()) {
          auto& produced_items = miss_data.items<MMItemVec>();
          for (size_t i = 0; i < miss_slots.size(); ++i) {
            if (miss_slots[i].url_key.has_value() &&
                !produced_items[i].is_embedded()) {
              dataurl_cache_->insert(*miss_slots[i].url_key, produced_items[i]);
            }
            hits[miss_slots[i].flat_idx] = std::move(produced_items[i]);
          }
        } else if (miss_slots.size() == total_mm_items) {
          mm_data = std::move(miss_data);
          return {};
        } else {
          return {StatusCode::INVALID_ARGUMENT,
                  "Multimodal processor returned mismatched item count."};
        }
      }
    } else {
      HISTOGRAM_OBSERVE(
          mm_transfer_latency_milliseconds,
          static_cast<int64_t>(transfer_timer.elapsed_milliseconds()));
      MULTI_COUNTER_ADD(mm_input_stage_failures_total, "transfer", 0);
      HISTOGRAM_OBSERVE(mm_processor_latency_milliseconds, 0);
      MULTI_COUNTER_ADD(mm_input_stage_failures_total, "processor", 0);
    }

    uint32_t full_type = MMType::NONE;
    MMItemVec full_items;
    full_items.reserve(total_mm_items);
    for (auto& hit : hits) {
      CHECK(hit.has_value());
      full_type |= hit->type();
      full_items.emplace_back(std::move(*hit));
    }
    mm_data.set(full_type, std::move(full_items));
    return {};
  }

  const bool has_mm_content =
      std::any_of(messages.begin(), messages.end(), [](const Message& message) {
        return message.has_mm_content();
      });
  MMInput mm_inputs(std::move(payload));
  Timer transfer_timer;
  const MMErrCode code = mm_input_transfer.trans(messages, mm_inputs);
  if (has_mm_content) {
    HISTOGRAM_OBSERVE(
        mm_transfer_latency_milliseconds,
        static_cast<int64_t>(transfer_timer.elapsed_milliseconds()));
    MULTI_COUNTER_ADD(mm_input_stage_failures_total,
                      "transfer",
                      code == MMErrCode::SUCCESS ? 0 : 1);
  }
  if (code != MMErrCode::SUCCESS) {
    const std::string error_message = MMErrToString(code);
    LOG(ERROR) << error_message;
    return {StatusCode::INVALID_ARGUMENT, error_message};
  }
  if (!mm_inputs.empty()) {
    Timer processor_timer;
    const bool ok = processor_->process_multimodal(mm_inputs, mm_data);
    HISTOGRAM_OBSERVE(
        mm_processor_latency_milliseconds,
        static_cast<int64_t>(processor_timer.elapsed_milliseconds()));
    MULTI_COUNTER_ADD(mm_input_stage_failures_total, "processor", ok ? 0 : 1);
    if (!ok) {
      return {StatusCode::INVALID_ARGUMENT,
              "Failed to process multimodal input."};
    }
  }
  return {};
}

Status VLMRequestFactory::validate_multimodal_request(
    const RequestParams& sp) const {
  if (!sp.typed_input_status.ok()) {
    return sp.typed_input_status;
  }

  if (!sp.multimodal_prompt) {
    return sp.validate_multimodal_input();
  }
  const auto invalid = [] {
    return Status(StatusCode::INVALID_ARGUMENT,
                  "Typed media requires VLM Prefill with disaggregated PD");
  };
  if (!options_->enable_disagg_pd() || options_->enable_pd_ooc() ||
      InstanceRole(options_->instance_role()) != InstanceRole::PREFILL ||
      !options_->enable_service_routing() || sp.decode_address.empty()) {
    return invalid();
  }
  return {};
}

std::shared_ptr<Request> VLMRequestFactory::create_request(
    std::string prompt,
    MMData mm_data,
    const RequestParams& sp,
    std::optional<Call*> call,
    OutputCallback callback) {
  // Guard the rate-limit slot acquired at the service entry. build_request
  // installs its own guard, so we dismiss ours before forwarding.
  xllm::ScopeGuard rate_limit_guard(
      [this] { rate_limiter_->decrease_one_request(); });

  Status validation_status = validate_multimodal_request(sp);
  if (!validation_status.ok()) {
    callback({std::move(validation_status),
              sp.service_request_id,
              sp.source_xservice_addr});
    return nullptr;
  }

  std::vector<int32_t> prompt_tokens;
  if (sp.multimodal_prompt) {
    if (!mm_data.empty()) {
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Typed image input cannot include legacy media",
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return nullptr;
    }
    const auto& typed_prompt = *sp.multimodal_prompt;
    const auto interrupted = [&]() -> Status {
      if (call.has_value() && *call != nullptr && (*call)->is_disconnected()) {
        return {StatusCode::CANCELLED, "Image request cancelled"};
      }
      return {};
    };
    Status status = interrupted();
    if (status.ok()) {
      status = [&]() -> Status {
        std::vector<Message> messages;
        messages.reserve(1);
        messages.emplace_back("user", typed_prompt.media);
        Status media_status =
            process_media(messages, typed_prompt.payload, mm_data);
        if (!media_status.ok()) {
          return media_status;
        }
        if (typed_prompt.prompt) {
          prompt = *typed_prompt.prompt;
          std::vector<int32_t> tokens;
          if (!processor_->process_prompt(prompt, mm_data, tokens) ||
              tokens != typed_prompt.token_ids) {
            return {StatusCode::INVALID_ARGUMENT,
                    "Prepared media tokens changed"};
          }
        }
        if (!mm_data.hold<MMItemVec>() ||
            !typed_prompt.metadata.hold<MMItemVec>() ||
            mm_data.size() != typed_prompt.metadata.size()) {
          return {StatusCode::INVALID_ARGUMENT, "Prepared media count changed"};
        }
        const auto& expected_items = typed_prompt.metadata.items<MMItemVec>();
        for (size_t index = 0; index < mm_data.size(); ++index) {
          const auto& item = mm_data.items<MMItemVec>()[index];
          const auto& expected = expected_items[index];
          if (item.type() != expected.type() ||
              item.state().schedule_data().key !=
                  expected.state().schedule_data().key) {
            return {StatusCode::INVALID_ARGUMENT,
                    "Local media key differs from prepared metadata"};
          }
          if (!typed_prompt.prompt) {
            const auto grid = item.get<torch::Tensor>("image_grid_thw");
            const auto expected_grid =
                expected.get<torch::Tensor>("image_grid_thw");
            if (!grid || !expected_grid ||
                !torch::equal(*grid, *expected_grid)) {
              return {
                  StatusCode::INVALID_ARGUMENT,
                  "Local processed image grid differs from prepared metadata"};
            }
          }
        }
        if (!typed_prompt.prompt &&
            !processor_->bind_prompt_tokens(typed_prompt.token_ids, mm_data)) {
          return {StatusCode::INVALID_ARGUMENT,
                  "Failed to bind authoritative image tokens"};
        }
        for (size_t index = 0; index < mm_data.size(); ++index) {
          const auto& state = mm_data.items<MMItemVec>()[index].state();
          const auto& expected = expected_items[index].state();
          if (state.token_pos().offset != expected.token_pos().offset ||
              state.token_pos().length != expected.token_pos().length ||
              state.mm_token_num() != expected.mm_token_num()) {
            return {StatusCode::INVALID_ARGUMENT,
                    "Prepared media spans changed"};
          }
        }
        return {};
      }();
      const Status interrupted_status = interrupted();
      if (!interrupted_status.ok()) {
        status = interrupted_status;
      }
    }
    if (!status.ok()) {
      callback(
          {std::move(status), sp.service_request_id, sp.source_xservice_addr});
      return nullptr;
    }
    prompt_tokens = typed_prompt.token_ids;
  } else if (sp.prompt_tokens) {
    // Tokens are authoritative only for text. Media must carry typed spans or
    // pass through the processor so its mRoPE and embedding metadata agree.
    if (mm_data.valid() ||
        !has_valid_pretokenized_text(*sp.prompt_tokens, *tokenizer_)) {
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Invalid pretokenized VLM text input",
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return nullptr;
    }
    if (!processor_->bind_prompt_tokens(*sp.prompt_tokens, mm_data)) {
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Unbound media marker in pretokenized VLM text input",
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return nullptr;
    }
    prompt_tokens = *sp.prompt_tokens;
  } else {
    if (prompt.empty() && mm_data.empty()) {
      LOG(ERROR) << "Prompt and multimodal data cannot be both empty.";
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Prompt and multimodal data are both empty.",
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return nullptr;
    }
    static const int vlm_prof_tok = []() {
      const char* e = std::getenv("XLLM_VLM_STAGE_PROFILE");
      return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    }();
    Timer prof_tok_t;
    if (!processor_->process_prompt(prompt, mm_data, prompt_tokens)) {
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Failed to process prompt.",
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return nullptr;
    }
    if (vlm_prof_tok >= 2) {
      LOG(INFO) << "VLM_PROF_TOK tok_ms=" << prof_tok_t.elapsed_milliseconds()
                << " prompt_toks=" << prompt_tokens.size()
                << " mm_items=" << mm_data.size();
    } else if (vlm_prof_tok == 1) {
      LOG_FIRST_N(INFO, 60) << "VLM_PROF_TOK tok_ms=" << prof_tok_t.elapsed_milliseconds()
                            << " prompt_toks=" << prompt_tokens.size()
                            << " mm_items=" << mm_data.size();
    }
  }
  rate_limit_guard.dismiss();
  return build_request(std::move(prompt),
                       std::move(prompt_tokens),
                       std::move(mm_data),
                       sp,
                       call,
                       std::move(callback));
}

std::shared_ptr<Request> VLMRequestFactory::build_request(
    std::string prompt,
    std::vector<int32_t> prompt_tokens,
    MMData mm_data,
    const RequestParams& sp,
    std::optional<Call*> call,
    OutputCallback callback) {
  // Guard the rate-limit slot acquired at the service entry. Any early
  // return below releases it; success path dismisses right before Request
  // takes ownership.
  xllm::ScopeGuard rate_limit_guard(
      [this] { rate_limiter_->decrease_one_request(); });

  int32_t max_context_len = model_args_->max_position_embeddings();
  if (util::is_deepseek_v41_model_type(model_args_->model_type())) {
    const int64_t rope_cap =
        util::get_int_env("XLLM_DSV41_ROPE_MAX_POS", 163840);
    if (rope_cap > 0) {
      max_context_len = static_cast<int32_t>(
          std::min<int64_t>(max_context_len, rope_cap));
    }
  }
  const int32_t stopping_max_context_len =
      std::max<int32_t>(1, max_context_len - options_->num_speculative_tokens());
  int32_t prompt_token_limit = stopping_max_context_len;
  if (!options_->enable_chunked_prefill()) {
    prompt_token_limit =
        std::min(prompt_token_limit, options_->max_tokens_per_batch());
  }
  if (prompt_tokens.size() >= static_cast<size_t>(prompt_token_limit)) {
    LOG(ERROR) << "Prompt is too long: " << prompt_tokens.size();
    callback({Status{StatusCode::INVALID_ARGUMENT,
                     "Prompt is too long",
                     FailureReason::PROMPT_TOO_LONG},
              sp.service_request_id,
              sp.source_xservice_addr});
    return nullptr;
  }

  uint32_t max_tokens = sp.max_tokens;
  if (max_tokens == 0) {
    const uint32_t kDefaultMaxTokens = 5120;
    max_tokens = kDefaultMaxTokens;
  }

  // allocate enough capacity for prompt tokens, max tokens, and speculative
  // tokens, TODO: add image token size as well.
  size_t capacity = prompt_tokens.size() + max_tokens +
                    options_->num_speculative_tokens() + /*bonus_token*/ 1;
  if (options_->enable_schedule_overlap()) {
    capacity += options_->num_speculative_tokens() + 1;
  }
  const size_t best_of = sp.best_of.value_or(sp.n);

  RequestSamplingParam sampling_param = sp.to_sampling_param(best_of);
  // Model-aware complement to verify_params' 2000 cap: an oversized top-k
  // would throw inside the sampler and take the whole batch down with it.
  if (const auto error =
          sampling_param.top_logprobs_vocab_error(model_args_->vocab_size())) {
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                        *error,
                        sp.service_request_id,
                        sp.source_xservice_addr);
    return nullptr;
  }

  std::optional<StoppingChecker> stopping_checker =
      build_stopping_checker(
          sp, max_tokens, stopping_max_context_len, callback);
  if (!stopping_checker.has_value()) {
    return nullptr;
  }

  // results cannot be streamed when best_of != n
  bool stream = sp.streaming;
  if (best_of != sp.n) {
    stream = false;
  }

  OutputsFunc batch_callback;
  if (options_->enable_service_routing()) {
    // Requests can outlive the factory while the scheduler drains responses.
    batch_callback = [handler = rpc_response_handler_](
                         const std::vector<RequestOutput>& outputs) {
      for (const auto& output : outputs) {
        output.log_request_status();
      }
      return handler(outputs);
    };
  }

  RequestState req_state(std::move(prompt),
                         std::move(prompt_tokens),
                         std::move(mm_data),
                         std::move(sampling_param),
                         std::move(stopping_checker.value()),
                         capacity,
                         sp.n,
                         best_of,
                         sp.logprobs,
                         stream,
                         sp.echo,
                         sp.skip_special_tokens,
                         options_->enable_schedule_overlap(),
                         callback,
                         batch_callback,
                         /*decode_address=*/sp.decode_address,
                         call);
  req_state.include_stop_str_in_output = sp.include_stop_str_in_output;
  req_state.scheduler_param = sp.to_scheduler_param();
  req_state.timing = sp.timing;

  rate_limit_guard.dismiss();
  // add one sequence, rest will be added by scheduler
  return std::make_shared<Request>(sp.request_id,
                                   sp.x_request_id,
                                   sp.x_request_time,
                                   std::move(req_state),
                                   sp.service_request_id,
                                   sp.source_xservice_addr,
                                   rate_limiter_);
}

std::optional<StoppingChecker> VLMRequestFactory::build_stopping_checker(
    const RequestParams& sp,
    uint32_t max_tokens,
    int32_t max_context_len,
    const OutputCallback& callback) {
  std::unordered_set<int32_t> stop_tokens;
  if (sp.stop_token_ids.has_value()) {
    const auto& stop_token_ids = sp.stop_token_ids.value();
    stop_tokens.insert(stop_token_ids.begin(), stop_token_ids.end());
  } else if (!sp.ignore_eos) {
    stop_tokens = model_args_->stop_token_ids();
  }
  std::vector<std::vector<int32_t>> stop_sequences;
  if (sp.stop.has_value()) {
    for (const auto& s : sp.stop.value()) {
      std::vector<int32_t> tmp_tokens;
      if (!tokenizer_->encode(s, &tmp_tokens)) {
        CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                            "Failed to encode stop sequence",
                            sp.service_request_id,
                            sp.source_xservice_addr);
        LOG(ERROR) << "Failed to encode stop sequence: " << s;
        return std::nullopt;
      }
      stop_sequences.push_back(std::move(tmp_tokens));
    }
  }

  return StoppingChecker(max_tokens,
                         max_context_len,
                         model_args_->eos_token_id(),
                         sp.ignore_eos,
                         std::move(stop_tokens),
                         std::move(stop_sequences));
}

std::shared_ptr<Request> VLMRequestFactory::create_request(
    std::vector<Message> messages,
    const RequestParams& sp,
    BinaryPayload payload,
    std::optional<Call*> call,
    OutputCallback callback,
    bool use_prompt_as_is) {
  // Guard the rate-limit slot acquired at the service entry. The next hop
  // (create_request(prompt, ...)) installs its own guard, so we dismiss ours
  // before forwarding.
  xllm::ScopeGuard rate_limit_guard(
      [this] { rate_limiter_->decrease_one_request(); });

  if (sp.multimodal_prompt) {
    if (!payload.empty() ||
        std::any_of(
            messages.begin(), messages.end(), [](const Message& message) {
              return message.has_mm_content();
            })) {
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Typed image input cannot include legacy media",
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return nullptr;
    }
    rate_limit_guard.dismiss();
    return create_request("", MMData{}, sp, call, std::move(callback));
  }

  Status arguments_status = validate_tool_call_arguments(messages);
  if (!arguments_status.ok()) {
    callback({std::move(arguments_status),
              sp.service_request_id,
              sp.source_xservice_addr});
    return nullptr;
  }

  const bool has_mm_content =
      std::any_of(messages.begin(), messages.end(), [](const Message& message) {
        return message.has_mm_content();
      });
  if (sp.prompt_tokens) {
    if (has_mm_content || !payload.empty()) {
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Pretokenized VLM text cannot include legacy media",
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return nullptr;
    }
    rate_limit_guard.dismiss();
    return create_request("", MMData{}, sp, call, std::move(callback));
  }
  static const int vlm_prof = []() {
    const char* e = std::getenv("XLLM_VLM_STAGE_PROFILE");
    return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
  }();
  Timer prof_t0;
  MMData mm_data;
  static const bool mk_overlap_front = []() {
    const char* e = std::getenv("XLLM_DSV41_MK_OVERLAP_FRONT");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  std::optional<std::string> prompt;
  double prof_media_ms = 0.0;
  double prof_tmpl_ms = 0.0;
  if (mk_overlap_front && has_mm_content && !use_prompt_as_is) {
    // Wave 10.3: Run chat_template + exact segment-cache prewarm IN PARALLEL with
    // process_media on a persistent ThreadPool (zero OS pthread_create overhead!).
    static ThreadPool front_media_pool(/*num_threads=*/8,
                                       /*cpu_binding=*/false,
                                       /*name=*/"VLMFrontMedia");
    auto media_prom = std::make_shared<std::promise<Status>>();
    std::future<Status> media_fut = media_prom->get_future();
    auto payload_ptr = std::make_shared<BinaryPayload>(std::move(payload));
    front_media_pool.schedule(
        [this, &messages, payload_ptr, &mm_data, media_prom]() {
          media_prom->set_value(
              process_media(messages, std::move(*payload_ptr), mm_data));
        });
    struct MediaFutGuard {
      std::future<Status>& fut;
      ~MediaFutGuard() {
        if (fut.valid()) fut.wait();
      }
    } media_fut_guard{media_fut};
    {
      AUTO_COUNTER(chat_template_latency_seconds);
      nlohmann::json chat_template_kwargs = sp.chat_template_kwargs;
      if (model_args_->audio_token_id() != 0) {
        chat_template_kwargs["use_ctc"] =
            MultimodalConfig::get_instance().use_ctc();
      }
      prompt = chat_template_->apply(messages, sp.tools, chat_template_kwargs);
    }
    if (prompt.has_value() && processor_ != nullptr) {
      processor_->prewarm_prompt_segments(*prompt);
    }
    prof_tmpl_ms = (vlm_prof > 0) ? prof_t0.elapsed_milliseconds() : 0.0;
    Status media_status = media_fut.get();
    prof_media_ms = (vlm_prof > 0) ? prof_t0.elapsed_milliseconds() : 0.0;
    if (!media_status.ok()) {
      callback({std::move(media_status),
                sp.service_request_id,
                sp.source_xservice_addr});
      return nullptr;
    }
  } else {
    Status media_status = process_media(messages, std::move(payload), mm_data);
    prof_media_ms = (vlm_prof > 0) ? prof_t0.elapsed_milliseconds() : 0.0;
    if (vlm_prof > 0) prof_t0.reset();
    if (!media_status.ok()) {
      callback({std::move(media_status),
                sp.service_request_id,
                sp.source_xservice_addr});
      return nullptr;
    }
    if (use_prompt_as_is) {
      VLOG(1) << "Offline request: use the prompt as-is, skip chat template "
                 "application.";
      prompt = join_message_texts(messages);
      if (!prompt.has_value()) {
        throw_prompt_as_is_error(messages);
      }
    } else {
      AUTO_COUNTER(chat_template_latency_seconds);
      nlohmann::json chat_template_kwargs = sp.chat_template_kwargs;
      if (model_args_->audio_token_id() != 0) {
        chat_template_kwargs["use_ctc"] =
            MultimodalConfig::get_instance().use_ctc();
      }
      prompt = chat_template_->apply(messages, sp.tools, chat_template_kwargs);
    }
    prof_tmpl_ms = (vlm_prof > 0) ? prof_t0.elapsed_milliseconds() : 0.0;
  }
  if (!prompt.has_value()) {
    std::string error_message = "Failed to construct prompt from messages";
    LOG(ERROR) << error_message;
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                        error_message,
                        sp.service_request_id,
                        sp.source_xservice_addr);
    return nullptr;
  }

  if (vlm_prof >= 2) {
    LOG(INFO) << "VLM_PROF_CHAT_FRONT media_ms=" << prof_media_ms
              << " tmpl_ms=" << prof_tmpl_ms
              << " msgs=" << messages.size()
              << " prompt_bytes=" << prompt->size();
  } else if (vlm_prof == 1) {
    LOG_FIRST_N(INFO, 60) << "VLM_PROF_CHAT_FRONT media_ms=" << prof_media_ms
                          << " tmpl_ms=" << prof_tmpl_ms
                          << " msgs=" << messages.size()
                          << " prompt_bytes=" << prompt->size();
  }
  rate_limit_guard.dismiss();
  return create_request(std::move(prompt.value()),
                        std::move(mm_data),
                        sp,
                        call,
                        std::move(callback));
}

}  // namespace xllm
