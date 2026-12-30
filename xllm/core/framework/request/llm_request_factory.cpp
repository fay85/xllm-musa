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

#include "core/framework/request/llm_request_factory.h"

#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "api_service/call.h"
#include "common/macros.h"
#include "common/metrics.h"
#include "core/framework/chat_template/tool_call_arguments.h"
#include "core/framework/config/model_config.h"
#include "core/framework/kv_cache/host_cache_plan.h"
#include "core/framework/observability/request_observation_collector.h"
#include "core/framework/observability/request_phase_timer.h"
#include "core/framework/request/sample_slot.h"
#include "core/util/log_field.h"
#include "framework/request/request_state.h"
#include "framework/request/stopping_checker.h"
#include "framework/tokenizer/tokenizer.h"
#include "parser/detector_registry.h"
#include "util/scope_guard.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {
namespace {
// Classify the input before transferring ownership to the encoder.
const char* prompt_phase_name(const std::optional<std::vector<int>>& ids) {
  return ids && !ids->empty() ? "routed_prompt" : "prompt_encode";
}

// Time adjacent, synchronous factory phases on the same request thread.
class PrefillFactoryTimer final {
 public:
  PrefillFactoryTimer(const Options& options, const RequestParams& request)
      : request_(request),
        enabled_(options.instance_role() == InstanceRole::PREFILL &&
                 request.observation &&
                 request.observation->context().trace_level() >= 3),
        started_(enabled_ ? Clock::now() : Clock::time_point{}) {}

  void finish(const char* phase) {
    if (!enabled_) {
      return;
    }
    const auto now = Clock::now();
    LOG(INFO) << "event=prefill_factory_phase request_id="
              << encode_log_field(request_.request_id) << " phase=" << phase
              << " elapsed_us="
              << std::chrono::duration_cast<std::chrono::microseconds>(now -
                                                                       started_)
                     .count();
    started_ = Clock::now();
  }

 private:
  using Clock = std::chrono::steady_clock;
  const RequestParams& request_;
  const bool enabled_;
  Clock::time_point started_;
};

constexpr char kJevPromptSuffix[] = "<think>\n\n</think>\n\n";
}  // namespace

LLMRequestFactory::LLMRequestFactory(const Tokenizer* tokenizer,
                                     const ChatTemplate* chat_template,
                                     const ModelArgs* model_args,
                                     const Options* options,
                                     RateLimiter* rate_limiter,
                                     std::string task_type,
                                     RpcResponseHandler rpc_response_handler)
    : tokenizer_(tokenizer),
      chat_template_(chat_template),
      model_args_(model_args),
      options_(options),
      rate_limiter_(rate_limiter),
      task_type_(std::move(task_type)),
      rpc_response_handler_(std::move(rpc_response_handler)) {
  CHECK(tokenizer_ != nullptr);
  CHECK(chat_template_ != nullptr);
  CHECK(model_args_ != nullptr);
  CHECK(options_ != nullptr);
  CHECK(rate_limiter_ != nullptr);
  structured_output_ = std::make_unique<StructuredOutputCompiler>(
      *tokenizer_, *model_args_, *options_);
}

std::optional<std::vector<int>> LLMRequestFactory::encode_and_validate_prompt(
    const std::string& prompt,
    std::optional<std::vector<int>> prompt_tokens,
    int32_t max_context_len,
    const RequestParams& sp,
    const OutputCallback& callback,
    std::optional<double>& encode_ms) {
  // A request is valid as long as it carries either text or pre-tokenized
  // prompt tokens; pure-token input (no text) is a first-class input.
  // A present-but-empty token vector counts as absent: routed requests carry
  // an empty token_ids whenever the dispatcher did not tokenize (no matching
  // tokenizer on the service side), and the prompt text must then be
  // tokenized locally -- forwarding an empty vector reached the stopping
  // checker and aborted the whole process on CHECK(!token_ids.empty()).
  const bool has_prompt_tokens =
      prompt_tokens.has_value() && !prompt_tokens->empty();
  if (prompt.empty() && !has_prompt_tokens) {
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                        "Prompt is empty",
                        sp.service_request_id,
                        sp.source_xservice_addr);
    return std::nullopt;
  }

  // encode the prompt
  Timer timer;
  std::vector<int> local_prompt_tokens;
  if (has_prompt_tokens) {
    local_prompt_tokens = std::move(prompt_tokens.value());
  } else {
    RequestPhaseTimer encode(sp.trace_frontend());
    if (!tokenizer_->encode(
            prompt, &local_prompt_tokens, sp.add_special_tokens)) {
      LOG(ERROR) << "Failed to encode prompt: " << prompt;
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Failed to encode prompt",
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return std::nullopt;
    }
    if (encode.enabled()) {
      encode_ms = encode.mark_us() / 1000.0;
    }
  }
  COUNTER_ADD(tokenization_latency_seconds, timer.elapsed_seconds());

  // Validate directly-supplied prompt tokens against the vocabulary range to
  // avoid out-of-bounds embedding lookups. Encoded tokens are trusted, so only
  // scan when tokens were provided and the vocab range is known.
  const int64_t vocab_size = model_args_->vocab_size();
  if (has_prompt_tokens && vocab_size > 0) {
    const auto invalid_token =
        util::find_out_of_vocab_token(local_prompt_tokens, vocab_size);
    if (invalid_token.has_value()) {
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Prompt token id out of vocabulary range: " +
                              std::to_string(invalid_token.value()),
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return std::nullopt;
    }
  }

  int32_t prompt_token_limit = max_context_len;
  if (!options_->enable_chunked_prefill()) {
    prompt_token_limit =
        std::min(prompt_token_limit, options_->max_tokens_per_batch());
  }
  if (local_prompt_tokens.size() >= prompt_token_limit) {
    LOG(ERROR) << "Prompt is too long: " << local_prompt_tokens.size();
    callback({Status{StatusCode::INVALID_ARGUMENT,
                     "Prompt is too long",
                     FailureReason::PROMPT_TOO_LONG},
              sp.service_request_id,
              sp.source_xservice_addr});
    return std::nullopt;
  }

  return local_prompt_tokens;
}

RequestSamplingParam LLMRequestFactory::build_sampling_param(
    const RequestParams& sp,
    size_t best_of) const {
  // Shared field mapping (and the best_of > n logprobs rule) lives on
  // RequestParams; layer the LLM-specific rules on top.
  RequestSamplingParam sampling_param = sp.to_sampling_param(best_of);
  sampling_param.json_object = structured_output_->uses_builtin_json_object(sp);
  // Enforces the beam-search logprob requirements; see
  // RequestSamplingParam::enable_beam_search.
  sampling_param.enable_beam_search(sp.logprob_token_ids.empty() ? sp.beam_width
                                                                 : 0);
  // sampling_param.do_sample = sp.do_sample;
  return sampling_param;
}

std::optional<StoppingChecker> LLMRequestFactory::build_stopping_checker(
    const RequestParams& sp,
    uint32_t effective_max_tokens,
    int32_t max_context_len,
    const OutputCallback& callback) {
  std::unordered_set<int32_t> stop_tokens;
  if (sp.stop_token_ids.has_value()) {
    const auto& stop_token_ids = sp.stop_token_ids.value();
    stop_tokens.insert(stop_token_ids.begin(), stop_token_ids.end());
  } else {
    stop_tokens = model_args_->stop_token_ids();
  }
  std::vector<std::vector<int32_t>> stop_sequences;
  if (sp.stop.has_value()) {
    for (const auto& s : sp.stop.value()) {
      std::vector<int> tmp_tokens;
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

  return StoppingChecker(effective_max_tokens,
                         max_context_len - options_->num_speculative_tokens(),
                         model_args_->eos_token_id(),
                         sp.ignore_eos,
                         std::move(stop_tokens),
                         std::move(stop_sequences));
}

bool LLMRequestFactory::validate_prompt_not_finished(
    const StoppingChecker& stopping_checker,
    const std::vector<int>& prompt_tokens,
    const RequestParams& sp,
    const OutputCallback& callback) const {
  if (task_type_ == "embed" || task_type_ == "mm_embed") {
    return true;
  }
  auto finish_reason =
      stopping_checker.check(prompt_tokens, prompt_tokens.size());
  if (finish_reason == FinishReason::NONE) {
    return true;
  }
  LOG(INFO) << " finish_reason " << finish_reason.to_string().value();
  CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                      "Invalid Prompt",
                      sp.service_request_id,
                      sp.source_xservice_addr);
  LOG(ERROR) << "Invalid Prompt EndWith Token_ID:"
             << prompt_tokens[prompt_tokens.size() - 1];
  return false;
}

std::optional<bool> LLMRequestFactory::resolve_reasoning_enabled(
    const RequestParams& sp,
    std::optional<ChatTemplateGenerationMode> generation_mode,
    bool require_known_mode,
    std::string& error) const {
  const std::string& reasoning_parser =
      ModelConfig::get_instance().reasoning_parser();
  const bool has_mode = generation_mode.has_value();
  bool reasoning_enabled = false;
  const char* mode_name = "unset";
  const auto explicit_true = [&sp](const char* key) {
    const auto it = sp.chat_template_kwargs.find(key);
    return it != sp.chat_template_kwargs.end() && it->is_boolean() &&
           it->get<bool>();
  };
  if (has_mode && generation_mode != ChatTemplateGenerationMode::UNKNOWN) {
    reasoning_enabled =
        generation_mode == ChatTemplateGenerationMode::REASONING;
    mode_name = reasoning_enabled ? "REASONING" : "CHAT";
  } else {
    if (has_mode && require_known_mode) {
      error =
          "JSON object constraint requires a recognizable chat generation "
          "mode";
      return std::nullopt;
    }
    // No rendered phase: the PD/service path forwards messages and some
    // templates (Qwen3 with thinking enabled) do not append a thinking-end
    // marker to the prompt, so the mode is UNKNOWN. Only an explicit request
    // thinking switch may arm the thinking wrapper here: an unset switch keeps
    // the baseline body-only grammar instead of inheriting the parser default
    // (Qwen3 defaults to thinking), which would silently install the thinking
    // grammar on a response-format-only request.
    reasoning_enabled =
        explicit_true("thinking") || explicit_true("enable_thinking");
    mode_name = has_mode ? "UNKNOWN" : "unset";
  }
  const auto kwargs_value = [&sp](const char* key) -> std::string {
    const auto it = sp.chat_template_kwargs.find(key);
    if (it == sp.chat_template_kwargs.end()) {
      return "unset";
    }
    return it->dump();
  };
  LOG(INFO) << "resolve_reasoning_enabled: generation_mode=" << mode_name
            << ", thinking=" << kwargs_value("thinking")
            << ", enable_thinking=" << kwargs_value("enable_thinking")
            << ", reasoning_parser=" << reasoning_parser
            << ", reasoning_enabled=" << reasoning_enabled;
  return reasoning_enabled;
}

bool LLMRequestFactory::apply_json_object_grammar(
    RequestState& req_state,
    const RequestParams& sp,
    bool reasoning_enabled,
    const OutputCallback& callback) {
  return structured_output_->apply_json_object_grammar(
      req_state, sp, reasoning_enabled, callback);
}

std::shared_ptr<Request> LLMRequestFactory::create(
    std::string prompt,
    std::optional<std::vector<int>> prompt_tokens,
    const RequestParams& sp,
    std::optional<Call*> call,
    OutputCallback callback,
    std::optional<ChatTemplateGenerationMode> generation_mode) {
  // The caller (service_impl) has already incremented the rate limiter's
  // slot via is_limited() returning false. This guard releases it on any
  // early return below; we dismiss it right before Request takes ownership.
  xllm::ScopeGuard rate_limit_guard(
      [this] { rate_limiter_->decrease_one_request(); });

  if (!sp.logprob_token_ids.empty() &&
      ModelConfig::get_instance().enable_qwen3_reranker()) {
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                        "logprob_token_ids is not supported when "
                        "enable_qwen3_reranker is enabled",
                        sp.service_request_id,
                        sp.source_xservice_addr);
    return nullptr;
  }

  // Direct RequestParams callers must pass the same query admission checks.
  if (!sp.logprob_token_ids.empty() && !sp.verify_params(callback)) {
    return nullptr;
  }
  if (const auto error =
          query_vocab_error(sp.logprob_token_ids, model_args_->vocab_size())) {
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                        *error,
                        sp.service_request_id,
                        sp.source_xservice_addr);
    return nullptr;
  }
  // Reject queries unsupported by this instance's speculative configuration.
  if (const auto error = query_capability_error(
          sp.logprob_token_ids, options_->num_speculative_tokens())) {
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                        *error,
                        sp.service_request_id,
                        sp.source_xservice_addr);
    return nullptr;
  }

  // Resolve the thinking phase before compiling: the XGrammar thought-free
  // wrapper is part of the grammar itself, so it must be chosen here rather
  // than after the grammar has already been built.
  const StructuredOutputRoute route = resolve_structured_output_route(
      ServiceConfig::get_instance().structured_output_mode(),
      sp.response_format);
  // Only the builtin json_object machine consumes the generation mode, and it
  // is applied exactly when the flag is on and the route is BUILTIN. Every
  // other structured-output route must keep compiling when the chat template
  // is unrecognizable.
  const bool builtin_json_object =
      route == StructuredOutputRoute::BUILTIN &&
      ServiceConfig::get_instance().enable_json_object_output();
  bool reasoning_enabled = false;
  std::string reasoning_error;
  if (route != StructuredOutputRoute::NONE) {
    const std::optional<bool> resolved_reasoning = resolve_reasoning_enabled(
        sp, generation_mode, builtin_json_object, reasoning_error);
    if (!resolved_reasoning.has_value()) {
      callback({Status::invalid_parameter(std::move(reasoning_error),
                                          "response_format"),
                sp.service_request_id,
                sp.source_xservice_addr});
      return nullptr;
    }
    reasoning_enabled = resolved_reasoning.value();
  }

  PrefillFactoryTimer timing(*options_, sp);
  std::shared_ptr<const CompiledXGrammar> xgrammar_constraint;
  GrammarSpec response_format_spec;
  const bool format_valid =
      structured_output_->build_response_format_constraint(
          sp,
          reasoning_enabled,
          callback,
          xgrammar_constraint,
          response_format_spec);
  timing.finish("constraint");
  if (!format_valid) {
    return nullptr;
  }

  const int32_t max_context_len = model_args_->max_position_embeddings();

  std::optional<double> encode_ms;
  const auto* prompt_phase = prompt_phase_name(prompt_tokens);
  std::optional<std::vector<int>> encoded =
      encode_and_validate_prompt(prompt,
                                 std::move(prompt_tokens),
                                 max_context_len,
                                 sp,
                                 callback,
                                 encode_ms);
  timing.finish(prompt_phase);
  if (!encoded.has_value()) {
    return nullptr;
  }
  std::vector<int> local_prompt_tokens = std::move(encoded.value());

  if (!sp.sample_slots.empty() &&
      uses_dsv41_swa_compaction(model_args_->model_type())) {
    const size_t window = static_cast<size_t>(model_args_->window_size());
    const size_t prompt_len = local_prompt_tokens.size();
    const size_t retained_begin = prompt_len > window ? prompt_len - window : 0;
    if (std::any_of(sp.sample_slots.begin(),
                    sp.sample_slots.end(),
                    [retained_begin](const SampleSlot& slot) {
                      return get_sample_source_position(slot) < retained_begin;
                    })) {
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "SWA bounded replay requires all sampling source "
                          "positions to be within the final prompt window",
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return nullptr;
    }
  }

  if (model_args_->jev_prompt_attention() == "bidirectional") {
    if (sp.streaming || sp.stream_requested || sp.max_tokens != 1 ||
        sp.n != 1 || sp.best_of.value_or(1) != 1 || sp.is_sample_request ||
        sp.add_special_tokens || sp.logprob_token_ids.empty()) {
      CALLBACK_WITH_ERROR(
          StatusCode::INVALID_ARGUMENT,
          "Bidirectional Jev requires a non-streaming single-step completion "
          "with logprob_token_ids, max_tokens=1 and add_special_tokens=false",
          sp.service_request_id,
          sp.source_xservice_addr);
      return nullptr;
    }
    std::vector<int> suffix_tokens;
    if (!tokenizer_->encode(kJevPromptSuffix,
                            &suffix_tokens,
                            /*add_special_tokens=*/false) ||
        suffix_tokens.empty() ||
        local_prompt_tokens.size() < suffix_tokens.size() ||
        !std::equal(suffix_tokens.rbegin(),
                    suffix_tokens.rend(),
                    local_prompt_tokens.rbegin())) {
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Bidirectional Jev prompt does not match the "
                          "required token suffix",
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return nullptr;
    }
  }

  uint32_t max_tokens = sp.max_tokens;
  if (max_tokens == 0) {
    const uint32_t kDefaultMaxTokens = 5120;
    max_tokens = kDefaultMaxTokens;
  }
  uint32_t effective_max_tokens = max_tokens;
  if (sp.is_sample_request) {
    const uint32_t sample_slot_tokens =
        static_cast<uint32_t>(sp.sample_slots.size());
    if (sample_slot_tokens > effective_max_tokens) {
      effective_max_tokens = sample_slot_tokens;
    }
  }

  // allocate enough capacity for prompt tokens, max tokens, and speculative
  // tokens
  size_t capacity = local_prompt_tokens.size() + effective_max_tokens +
                    options_->num_speculative_tokens() + /*bouns_token*/ 1;
  if (options_->enable_schedule_overlap()) {
    capacity += options_->num_speculative_tokens() + 1;
  }

  const size_t best_of = sp.best_of.value_or(sp.n);
  RequestSamplingParam sampling_param = build_sampling_param(sp, best_of);
  // Model-aware complement to verify_params' 2000 cap: an oversized top-k
  // would throw inside the sampler and take the whole batch down with it.
  if (const auto error =
          sampling_param.top_logprobs_vocab_error(model_args_->vocab_size())) {
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT, *error);
    return nullptr;
  }
  const bool json_object = sampling_param.json_object;
  SchedulerParam scheduler_param = sp.to_scheduler_param();

  timing.finish("sampling");
  std::optional<StoppingChecker> stopping_checker = build_stopping_checker(
      sp, effective_max_tokens, max_context_len, callback);
  timing.finish("stop");
  if (!stopping_checker.has_value()) {
    return nullptr;
  }
  if (!validate_prompt_not_finished(
          *stopping_checker, local_prompt_tokens, sp, callback)) {
    return nullptr;
  }

  bool stream = sp.streaming;
  // results cannot be streamed when best_of != n
  if (best_of != sp.n) {
    stream = false;
  }

  OutputsFunc batch_callback = nullptr;
  if (options_->enable_service_routing()) {
    // Capture a copy of the handler rather than `this`: the callback is stored
    // in RequestState and drained by the scheduler during shutdown, which
    // happens after this factory is destroyed. Copying keeps the callback
    // self-contained and avoids a use-after-free on the factory.
    batch_callback = [handler = rpc_response_handler_](
                         const std::vector<RequestOutput>& req_outputs) {
      for (const auto& req_output : req_outputs) {
        req_output.log_request_status();
      }
      return handler(req_outputs);
    };
  }

  RequestState req_state(std::move(prompt),
                         std::move(local_prompt_tokens),
                         std::move(sampling_param),
                         std::move(scheduler_param),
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
                         sp.decode_address,
                         call);
  req_state.include_stop_str_in_output = sp.include_stop_str_in_output;
  req_state.publish_usage = sp.publish_usage;
  req_state.direct_admission = sp.direct_admission;
  req_state.pd_decode_incarnation = sp.expected_decode_incarnation;
  req_state.pd_probe_timeout_ms = sp.pd_probe_timeout_ms;
  if (json_object &&
      !apply_json_object_grammar(req_state, sp, reasoning_enabled, callback)) {
    return nullptr;
  }
  structured_output_->attach_xgrammar_constraint(
      req_state,
      std::move(xgrammar_constraint),
      std::move(response_format_spec));
  req_state.sample_slots = sp.sample_slots;
  req_state.timing = sp.timing;
  req_state.tokenizer_encode_ms = encode_ms;
  req_state.prefill_attempt_seq = sp.prefill_attempt_seq;
  req_state.speculative_metrics = sp.speculative_metrics;
  if (sp.adapter_id.has_value()) {
    req_state.adapter_id = sp.adapter_id.value();
  }
  // Split reasoning/body contract: the engine alone decides. It holds exactly
  // when the request runs under a compiled XGrammar constraint (json_schema,
  // regex or EBNF) and a reasoning phase is active, either because the template
  // rendered the phase or because an explicit switch enabled it. The builtin
  // json_object grammar never splits; every other request keeps the legacy
  // single-text contract.
  const bool xgrammar_constrained = req_state.xgrammar_constraint != nullptr;
  if (xgrammar_constrained && reasoning_enabled) {
    req_state.split_reasoning_body = true;
    // Decode-side split reconstruction reads the request-level thinking phase
    // from the json_reasoning_enabled wire field.
    req_state.json_reasoning_enabled = reasoning_enabled;
    // This route is xgrammar-constrained, not builtin: any budget a previous
    // builtin compile left on a reused state must not ride the migration.
    req_state.json_object_reasoning_budget = 0;
    // Same marker source the composed thinking grammar was built with.
    const std::string* marker =
        DetectorRegistry::get_instance().think_end_token(
            ModelConfig::get_instance().reasoning_parser());
    if (marker != nullptr) {
      req_state.split_reasoning_end_marker = *marker;
    }
    // A null marker is unreachable for an admitted thinking request: the
    // constraint installer fails admission without one. An empty marker
    // keeps the sequence-level splitter body-only (fail-closed).
  } else if (!xgrammar_constrained && sp.skip_special_tokens &&
             generation_mode == ChatTemplateGenerationMode::REASONING &&
             tokenizer_->reasoning_end_token_id()) {
    // A rendered thinking chat needs the first boundary for its legacy
    // parser. A completion (including token-ID echo) has no generation mode.
    req_state.json_reasoning_enabled = true;
    req_state.split_reasoning_end_marker = "</think>";
  }
  if (route != StructuredOutputRoute::NONE) {
    LOG(INFO) << "split_reasoning_body: backend="
              << ServiceConfig::get_instance().structured_output_backend()
              << ", xgrammar_constraint=" << xgrammar_constrained
              << ", reasoning_enabled=" << reasoning_enabled
              << ", split=" << req_state.split_reasoning_body;
  }

  rate_limit_guard.dismiss();
  // add one sequence, rest will be added by scheduler
  auto request = std::make_shared<Request>(sp.request_id,
                                           sp.x_request_id,
                                           sp.x_request_time,
                                           std::move(req_state),
                                           sp.service_request_id,
                                           sp.source_xservice_addr,
                                           rate_limiter_,
                                           sp.observation);
  timing.finish("request_state");
  return request;
}

std::shared_ptr<Request> LLMRequestFactory::create(
    const std::vector<Message>& messages,
    std::optional<std::vector<int>> prompt_tokens,
    const RequestParams& sp,
    std::optional<Call*> call,
    OutputCallback callback) {
  // Guard the rate-limit slot the caller acquired via is_limited(). The
  // string-prompt overload installs its own guard once we forward there;
  // we dismiss ours right before that call so the slot is not released
  // twice.
  xllm::ScopeGuard rate_limit_guard(
      [this] { rate_limiter_->decrease_one_request(); });

  if (model_args_->jev_prompt_attention() == "bidirectional") {
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                        "Bidirectional Jev only supports completions requests",
                        sp.service_request_id,
                        sp.source_xservice_addr);
    return nullptr;
  }

  Timer timer;

  Status arguments_status = validate_tool_call_arguments(messages);
  if (!arguments_status.ok()) {
    callback({std::move(arguments_status),
              sp.service_request_id,
              sp.source_xservice_addr});
    return nullptr;
  }

  PrefillFactoryTimer timing(*options_, sp);
  RequestPhaseTimer render(sp.trace_frontend());
  const std::optional<ChatTemplateRenderResult> render_result =
      chat_template_->apply_with_generation_mode(
          messages, sp.tools, sp.chat_template_kwargs);
  const auto render_us = render.mark_us();
  timing.finish("chat_template");
  if (!render_result.has_value()) {
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                        "Failed to construct prompt from messages",
                        sp.service_request_id,
                        sp.source_xservice_addr);
    LOG(ERROR) << "Failed to construct prompt from messages";
    return nullptr;
  }

  COUNTER_ADD(chat_template_latency_seconds, timer.elapsed_seconds());

  rate_limit_guard.dismiss();
  auto request = create(std::move(render_result->prompt),
                        std::move(prompt_tokens),
                        sp,
                        call,
                        callback,
                        render_result->generation_mode);
  if (request && render.enabled()) {
    request->state().record_template_render(render_us / 1000.0);
  }
  return request;
}

}  // namespace xllm
