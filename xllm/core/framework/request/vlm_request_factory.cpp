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

#include <iterator>
#include <list>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/macros.h"
#include "common/metrics.h"
#include "core/common/message.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/multimodal/mm_data.h"
#include "framework/chat_template/qwen4_segments.h"
#include "core/framework/multimodal/mm_input.h"
#if defined(USE_MUSA)
#include "core/framework/sampling/qwen4_tool_declarations.h"
#endif
#include "core/util/hash_util.h"
#include "framework/tokenizer/tokenizer.h"
#include "util/scope_guard.h"
#include "util/timer.h"

namespace xllm {

namespace {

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

class CompactPromptTokenCache final {
 public:
  static CompactPromptTokenCache& instance() {
    static CompactPromptTokenCache cache(/*max_entries=*/1024);
    return cache;
  }

  std::optional<std::vector<int32_t>> lookup(const XXH3Key& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(key);
    if (it == entries_.end()) {
      return std::nullopt;
    }
    lru_.splice(lru_.end(), lru_, it->second.lru_it);
    return it->second.tokens;
  }

  void insert(const XXH3Key& key, std::vector<int32_t> tokens) {
    if (tokens.empty()) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(key);
    if (it != entries_.end()) {
      lru_.splice(lru_.end(), lru_, it->second.lru_it);
      return;
    }
    while (entries_.size() >= max_entries_ && !lru_.empty()) {
      entries_.erase(lru_.front());
      lru_.pop_front();
    }
    lru_.push_back(key);
    entries_.emplace(key, Entry{std::move(tokens), std::prev(lru_.end())});
  }

 private:
  explicit CompactPromptTokenCache(size_t max_entries)
      : max_entries_(max_entries) {}

  struct Entry {
    std::vector<int32_t> tokens;
    std::list<XXH3Key>::iterator lru_it;
  };

  size_t max_entries_;
  std::mutex mutex_;
  std::list<XXH3Key> lru_;
  std::unordered_map<XXH3Key, Entry, FixedStringKeyHash, FixedStringKeyEqual>
      entries_;
};

}  // namespace

VLMRequestFactory::VLMRequestFactory(MultimodalProcessorBase* processor,
                                     JinjaChatTemplate* chat_template,
                                     const Tokenizer* tokenizer,
                                     const ModelArgs* model_args,
                                     const Options* options,
                                     RateLimiter* rate_limiter,
                                     OutputsFunc rpc_response_handler)
    : processor_(processor),
      chat_template_(chat_template),
      tokenizer_(tokenizer),
      model_args_(model_args),
      options_(options),
      rate_limiter_(rate_limiter),
      rpc_response_handler_(std::move(rpc_response_handler)) {
  CHECK(processor_ != nullptr);
  CHECK(chat_template_ != nullptr);
  CHECK(tokenizer_ != nullptr);
  CHECK(model_args_ != nullptr);
  CHECK(options_ != nullptr);
  CHECK(rate_limiter_ != nullptr);
}

std::shared_ptr<Request> VLMRequestFactory::create(std::string prompt,
                                                   MMData mm_data,
                                                   const RequestParams& sp,
                                                   OutputCallback callback) {
  // Guard the rate-limit slot acquired at the service entry. build_request
  // installs its own guard, so we dismiss ours before forwarding.
  xllm::ScopeGuard rate_limit_guard(
      [this] { rate_limiter_->decrease_one_request(); });

  if (prompt.empty() && mm_data.empty()) {
    LOG(ERROR) << "Prompt and multimodal data cannot be both empty.";
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                        "Prompt and multimodal data are both empty.");
    return nullptr;
  }

  std::vector<int32_t> prompt_tokens;
  if (!processor_->process_prompt(prompt, mm_data, prompt_tokens)) {
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                        "Failed to process prompt.");
    return nullptr;
  }

  rate_limit_guard.dismiss();
  return build_request(std::move(prompt),
                       std::move(prompt_tokens),
                       std::move(mm_data),
                       sp,
                       std::move(callback));
}

std::shared_ptr<Request> VLMRequestFactory::build_request(
    std::string prompt,
    std::vector<int32_t> prompt_tokens,
    MMData mm_data,
    const RequestParams& sp,
    OutputCallback callback) {
  // Guard the rate-limit slot acquired at the service entry. Any early
  // return below releases it; success path dismisses right before Request
  // takes ownership.
  xllm::ScopeGuard rate_limit_guard(
      [this] { rate_limiter_->decrease_one_request(); });

  const int32_t max_context_len = model_args_->max_position_embeddings();
  int32_t prompt_token_limit = max_context_len;
  if (!options_->enable_chunked_prefill()) {
    prompt_token_limit =
        std::min(prompt_token_limit, options_->max_tokens_per_batch());
  }
  if (prompt_tokens.size() >= static_cast<size_t>(prompt_token_limit)) {
    LOG(ERROR) << "Prompt is too long: " << prompt_tokens.size();
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT, "Prompt is too long");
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
#if defined(USE_MUSA)
  // This descriptor is consumed only by the Qwen4 DP MTP K=2 decode path.
  // No tool declarations means normal sampling, including tool_choice=none.
  if (!sp.tools.empty() && sp.tool_choice != "none" &&
      model_args_->model_type() == "qwen4_moe" &&
      options_->enable_disagg_pd() && options_->dp_size() > 1 &&
      options_->instance_role() == InstanceRole::PREFILL &&
      options_->kv_cache_transfer_mode() == "PULL" &&
      options_->num_speculative_tokens() == 2) {
    auto names = qwen4_tools::encode_declarations(sp.tools);
    if (!names.has_value()) {
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Qwen4 requires unique function names and valid "
                          "parameter declarations.");
      return nullptr;
    }
    sampling_param.qwen4_tool_names = std::move(*names);
  }
#endif
  // Model-aware complement to verify_params' 2000 cap: an oversized top-k
  // would throw inside the sampler and take the whole batch down with it.
  if (const auto error =
          sampling_param.top_logprobs_vocab_error(model_args_->vocab_size())) {
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT, *error);
    return nullptr;
  }

  std::optional<StoppingChecker> stopping_checker =
      build_stopping_checker(sp, max_tokens, max_context_len, callback);
  if (!stopping_checker.has_value()) {
    return nullptr;
  }

  // results cannot be streamed when best_of != n
  bool stream = sp.streaming;
  if (best_of != sp.n) {
    stream = false;
  }

  // Disaggregated PD responds through the batched callback.
  OutputsFunc outputs_callback =
      [callback](const std::vector<RequestOutput>& outputs) {
        std::vector<bool> statuses;
        statuses.reserve(outputs.size());
        for (const RequestOutput& output : outputs) {
          statuses.push_back(callback(output));
        }
        return statuses;
      };
  // The gateway submits remote media over HTTP but expects all generated
  // tokens on the service RPC. A local HTTP delta is invisible to the gateway
  // and Decode skips the first complete token already published by Prefill.
  // The batch processor may use any one request's callback for a mixed batch.
  if (options_->enable_service_routing() && !sp.service_request_id.empty() &&
      !sp.source_xservice_addr.empty() && rpc_response_handler_) {
    outputs_callback = rpc_response_handler_;
    // Failed scheduled requests bypass batching. Keep the HTTP call alive
    // until handoff and send the failure over the same RPC as normal deltas.
    callback = [handler = rpc_response_handler_,
                keep_alive = callback](const RequestOutput& output) {
      const auto status = handler({output});
      return status.size() == 1 && status.front();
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
                         outputs_callback,
                         sp.decode_address);
  req_state.include_stop_str_in_output = sp.include_stop_str_in_output;

  rate_limit_guard.dismiss();
  // add one sequence, rest will be added by scheduler
  auto request = std::make_shared<Request>(sp.request_id,
                                           sp.x_request_id,
                                           sp.x_request_time,
                                           std::move(req_state),
                                           sp.service_request_id,
                                           sp.source_xservice_addr,
                                           rate_limiter_);
  if (sp.v2_attempt_seq.has_value()) {
    request->set_v2_attempt_seq(*sp.v2_attempt_seq);
  }
  return request;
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
                            "Failed to encode stop sequence");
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

std::shared_ptr<Request> VLMRequestFactory::create(
    std::vector<Message> messages,
    const RequestParams& sp,
    std::string payload,
    OutputCallback callback,
    bool use_prompt_as_is,
    std::optional<std::vector<int32_t>> pretokenized_ids) {
  // Guard the rate-limit slot acquired at the service entry. The next hop
  // (create(prompt, ...)) installs its own guard, so we dismiss ours before
  // forwarding.
  xllm::ScopeGuard rate_limit_guard(
      [this] { rate_limiter_->decrease_one_request(); });

  static MMInputTransfer mm_input_transfer;

  MMInput mm_inputs(std::move(payload));
  Timer load_timer;
  MMErrCode code = mm_input_transfer.trans(messages, mm_inputs);
  HISTOGRAM_OBSERVE(mm_input_loading_latency_milliseconds,
                    static_cast<int64_t>(load_timer.elapsed_milliseconds()));
  if (code != MMErrCode::SUCCESS) {
    std::string error_message = MMErrToString(code);
    LOG(ERROR) << error_message;
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT, error_message);
    return nullptr;
  }

  MMData mm_data;
  if (!mm_inputs.empty()) {
    Timer preprocess_timer;
    bool ok = processor_->process_multimodal(mm_inputs, mm_data);
    HISTOGRAM_OBSERVE(
        mm_preprocess_latency_milliseconds,
        static_cast<int64_t>(preprocess_timer.elapsed_milliseconds()));
    if (!ok) {
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Failed to process multimodal input.");
      return nullptr;
    }
  }

  // Gateway (xllm_master_serving) renders messages + tools + chat_template_kwargs
  // via NativeModelRuntimeContext::render_and_tokenize before populating
  // rpc_request.token_ids(). Reusing pretokenized_ids avoids redundant 25k+ token
  // Jinja2/BPE tokenization on Prefill and keeps Prefill KV block hashes aligned
  // with Gateway KV_ROUTE shadow hashes.
  if (!use_prompt_as_is && pretokenized_ids.has_value() &&
      !pretokenized_ids->empty() && model_args_->audio_token_id() == 0) {
    std::vector<int32_t> prompt_tokens;
    if (processor_->process_pretokenized_prompt(
            *pretokenized_ids, mm_data, prompt_tokens)) {
      rate_limit_guard.dismiss();
      return build_request(/*prompt=*/"",
                           std::move(prompt_tokens),
                           std::move(mm_data),
                           sp,
                           std::move(callback));
    }
  }

  Timer timer;
  std::optional<std::string> prompt;
  std::optional<std::vector<ChatSegment>> segments;
  if (use_prompt_as_is) {
    // The request hands in a final prompt that is already assembled with
    // the chat template; reuse it as-is to avoid double assembly.
    VLOG(1) << "Offline request: use the prompt as-is, skip chat template "
               "application.";
    prompt = join_message_texts(messages);
    if (!prompt.has_value()) {
      // Loud failure for direct callers; the request entry validates the
      // shape earlier, so this only fires on a missed contract violation.
      throw_prompt_as_is_error(messages);
    }
  } else {
    // Server-side template context for audio models (audio_token_id set):
    // the CTC region follows --use_ctc, so the rendered prompt and the
    // embedding injection cannot disagree. A request kwarg of the same name
    // is overridden on purpose.
    nlohmann::ordered_json chat_template_kwargs = sp.chat_template_kwargs;
    if (model_args_->audio_token_id() != 0) {
      chat_template_kwargs["use_ctc"] =
          MultimodalConfig::get_instance().use_ctc();
    }
    segments =
        chat_template_->apply_segments(messages, sp.tools, chat_template_kwargs);
    if (segments.has_value()) {
      prompt = qwen4_detail::join_segments_text(*segments);
    } else {
      prompt = chat_template_->apply(messages, sp.tools, chat_template_kwargs);
    }
  }
  if (!prompt.has_value()) {
    std::string error_message = "Failed to construct prompt from messages";
    LOG(ERROR) << error_message;
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT, error_message);
    return nullptr;
  }
  COUNTER_ADD(chat_template_latency_seconds, timer.elapsed_seconds());

  // Fastpath for image/text VLM requests: tokenize the compact prompt (single
  // <|image_pad|> per image) with LRU caching and expand visual token spans in
  // vector memory instead of duplicating thousands of "<|image_pad|>" strings.
  if (model_args_->audio_token_id() == 0 && !prompt->empty()) {
    std::string key_material;
    if (segments.has_value()) {
      key_material.reserve(prompt->size() + segments->size() * 8 + 1);
      key_material.push_back('S');
      qwen4_detail::append_segments_cache_key(*segments, &key_material);
    }
    const XXH3Key prompt_key =
        hash_string(segments.has_value() ? key_material : *prompt);
    std::optional<std::vector<int32_t>> base_tokens =
        CompactPromptTokenCache::instance().lookup(prompt_key);
    if (!base_tokens.has_value()) {
      std::vector<int32_t> encoded;
      bool ok = false;
      if (segments.has_value()) {
        ok = true;
        std::vector<int32_t> seg_ids;
        for (const auto& seg : *segments) {
          if (seg.text.empty()) {
            continue;
          }
          seg_ids.clear();
          const bool seg_ok = seg.allow_special
                                  ? tokenizer_->encode(seg.text,
                                                       &seg_ids,
                                                       /*add_special_tokens=*/false)
                                  : tokenizer_->encode_plain(seg.text, &seg_ids);
          if (!seg_ok) {
            ok = false;
            break;
          }
          encoded.insert(encoded.end(), seg_ids.begin(), seg_ids.end());
        }
      } else {
        ok = tokenizer_->encode(*prompt, &encoded);
      }
      if (ok && !encoded.empty()) {
        CompactPromptTokenCache::instance().insert(prompt_key, encoded);
        base_tokens = std::move(encoded);
      }
    }
    if (base_tokens.has_value()) {
      std::vector<int32_t> prompt_tokens;
      if (processor_->process_pretokenized_prompt(
              *base_tokens, mm_data, prompt_tokens)) {
        rate_limit_guard.dismiss();
        return build_request(std::move(prompt.value()),
                             std::move(prompt_tokens),
                             std::move(mm_data),
                             sp,
                             std::move(callback));
      }
    }
  }

  rate_limit_guard.dismiss();
  return create(
      std::move(prompt.value()), std::move(mm_data), sp, std::move(callback));
}

}  // namespace xllm
