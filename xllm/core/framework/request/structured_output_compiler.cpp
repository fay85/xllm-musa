/* Copyright 2025-2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/framework/request/structured_output_compiler.h"

#include <glog/logging.h>

#include <algorithm>
#include <unordered_set>
#include <utility>

#include "common/macros.h"
#include "common/options.h"
#include "core/common/types.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/constraint/builtin_json_machine.h"
#include "core/framework/constraint/xgrammar_machine.h"
#include "core/framework/model/model_args.h"
#include "core/framework/request/request_params.h"
#include "core/framework/tokenizer/tokenizer.h"
#include "parser/detector_registry.h"

namespace xllm {
namespace {

const char* response_format_name(ResponseFormatType format) {
  switch (format) {
    case ResponseFormatType::JSON_OBJECT:
      return "json_object";
    case ResponseFormatType::JSON_SCHEMA:
      return "json_schema";
    case ResponseFormatType::REGEX:
      return "regex";
    case ResponseFormatType::EBNF:
      return "ebnf";
    case ResponseFormatType::NONE:
      break;
  }
  return "none";
}

}  // namespace

StructuredOutputCompiler::StructuredOutputCompiler(const Tokenizer& tokenizer,
                                                   const ModelArgs& model_args,
                                                   const Options& options)
    : tokenizer_(tokenizer),
      model_args_(model_args),
      options_(options),
      mode_(ServiceConfig::get_instance().structured_output_mode()),
      enable_xgrammar_output_(
          ServiceConfig::get_instance().use_xgrammar() ||
          ServiceConfig::get_instance().use_auto_structured_output()) {
  if (!enable_xgrammar_output_) {
    return;
  }
  const ServiceConfig& service_config = ServiceConfig::get_instance();
  // The startup capability check already knows why XGrammar cannot be used
  // here. Skip construction in that case so an unavailable deployment pays no
  // tokenizer vocabulary pass and no compiler allocation, and keep the reason
  // for the request-level error.
  if (!service_config.xgrammar_unavailable_reason().empty()) {
    xgrammar_error_ = service_config.xgrammar_unavailable_reason();
  } else {
    xgrammar_compiler_ = XGrammarCompiler::create(
        tokenizer_,
        model_args_,
        service_config.xgrammar_cache_max_memory_bytes(),
        xgrammar_error_);
  }
  if (xgrammar_compiler_ == nullptr) {
    LOG(ERROR) << "XGrammar initialization failed (" << xgrammar_error_
               << "); structured output requests that need XGrammar will be "
                  "rejected";
  }
}

std::shared_ptr<const JsonObjectGrammar>
StructuredOutputCompiler::get_json_object_grammar(bool reasoning_enabled,
                                                  std::string& error) {
  std::lock_guard<std::mutex> lock(json_object_grammar_mutex_);
  std::shared_ptr<const JsonObjectGrammar>& grammar =
      reasoning_enabled ? json_reasoning_grammar_ : json_object_grammar_;
  if (grammar == nullptr) {
    grammar =
        JsonObjectGrammar::create_from_tokenizer(tokenizer_,
                                                 model_args_.eos_token_id(),
                                                 model_args_.stop_token_ids(),
                                                 model_args_.vocab_size(),
                                                 reasoning_enabled,
                                                 &error);
  }
  return grammar;
}

bool StructuredOutputCompiler::validate_speculative_support(
    const RequestParams& sp,
    std::string& error) const {
  if (sp.response_format == ResponseFormatType::NONE ||
      options_.num_speculative_tokens() == 0 ||
      SpeculativeConfig::drives_constraint_channel(
          options_.speculative_algorithm())) {
    return true;
  }
  error = "structured output (response_format=" +
          std::string(response_format_name(sp.response_format)) +
          ") is not supported with speculative algorithm " +
          options_.speculative_algorithm() +
          ": the constraint mask is applied per speculative position and this "
          "drafter cannot drive it; use MTP, DFlash, DFlash2, DSpark or "
          "Suffix, or disable "
          "speculative decoding";
  return false;
}

StructuredOutputRoute StructuredOutputCompiler::route_for(
    const RequestParams& sp) const {
  return resolve_structured_output_route(mode_, sp.response_format);
}

bool StructuredOutputCompiler::uses_builtin_json_object(
    const RequestParams& sp) const {
  // auto keeps json_object on the builtin machine even when XGrammar is
  // available; explicit xgrammar compiles json_object through XGrammar.
  return ServiceConfig::get_instance().enable_json_object_output() &&
         route_for(sp) == StructuredOutputRoute::BUILTIN;
}

bool StructuredOutputCompiler::apply_json_object_grammar(
    RequestState& req_state,
    const RequestParams& sp,
    bool reasoning_enabled,
    const OutputCallback& callback) {
  const std::string reasoning_parser =
      ModelConfig::get_instance().reasoning_parser();
  const auto& registry = DetectorRegistry::get_instance();
  if (reasoning_enabled &&
      !registry.uses_standard_reasoning_boundary(reasoning_parser)) {
    CALLBACK_WITH_ERROR(
        StatusCode::INVALID_ARGUMENT,
        "json_object reasoning is not implemented for reasoning_parser=" +
            reasoning_parser,
        sp.service_request_id,
        sp.source_xservice_addr);
    return false;
  }
  if (!reasoning_enabled &&
      registry.default_forces_reasoning(reasoning_parser)) {
    CALLBACK_WITH_ERROR(
        StatusCode::INVALID_ARGUMENT,
        "json_object cannot disable reasoning for reasoning_parser=" +
            reasoning_parser,
        sp.service_request_id,
        sp.source_xservice_addr);
    return false;
  }
  std::string grammar_error;
  req_state.json_object_grammar =
      get_json_object_grammar(reasoning_enabled, grammar_error);
  if (req_state.json_object_grammar == nullptr) {
    CALLBACK_WITH_ERROR(
        StatusCode::INVALID_ARGUMENT,
        "Failed to initialize json_object constraint: " + grammar_error,
        sp.service_request_id,
        sp.source_xservice_addr);
    return false;
  }
  req_state.constraint_machine =
      wrap_builtin_machine(req_state.json_object_grammar);
  req_state.json_reasoning_enabled = reasoning_enabled;
  req_state.json_object_reasoning_budget =
      reasoning_enabled
          ? ServiceConfig::get_instance().json_object_reasoning_budget()
          : 0;
  return true;
}

bool StructuredOutputCompiler::build_response_format_constraint(
    const RequestParams& sp,
    bool reasoning_enabled,
    const OutputCallback& callback,
    std::shared_ptr<const CompiledXGrammar>& constraint,
    GrammarSpec& spec) {
  std::string error;
  if (!validate_speculative_support(sp, error)) {
    callback({Status::invalid_parameter(std::move(error), "response_format"),
              sp.service_request_id,
              sp.source_xservice_addr});
    return false;
  }
  // Only the xgrammar route compiles here. The builtin json_object machine is
  // attached by the factory through apply_json_object_grammar, and an
  // unconstrained request carries neither.
  constraint = compile_response_format(
      sp, route_for(sp), reasoning_enabled, spec, error);
  if (!error.empty()) {
    callback({Status::invalid_parameter(std::move(error), "response_format"),
              sp.service_request_id,
              sp.source_xservice_addr});
    return false;
  }
  return true;
}

void StructuredOutputCompiler::attach_xgrammar_constraint(
    RequestState& req_state,
    std::shared_ptr<const CompiledXGrammar> constraint,
    GrammarSpec spec) {
  CHECK(constraint == nullptr || req_state.constraint_machine == nullptr)
      << "an xgrammar constraint cannot replace an existing machine";
  req_state.xgrammar_constraint = std::move(constraint);
  // builtin json_object has already installed its machine in
  // apply_json_object_grammar; NONE carries neither constraint nor machine.
  if (req_state.constraint_machine != nullptr) {
    return;
  }
  // The spec rides the machine so its snapshots identify the grammar
  // cross-process: a decode worker rebuilds the exact source and replays the
  // committed history (G9). It is the one compile_response_format built the
  // grammar from, so the rebuilt grammar is equivalent by construction. The
  // member keeps a copy for the PD scheduler's proto fill; passing that lvalue
  // to the by-value sink is exactly one more copy into the machine's retained
  // identity.
  req_state.xgrammar_spec = std::move(spec);
  req_state.constraint_machine = wrap_xgrammar_machine(
      req_state.xgrammar_constraint, req_state.xgrammar_spec);
  // A compiled xgrammar constraint without its machine means the build lacks
  // USE_XGRAMMAR support; Sequence would dereference the null machine on its
  // first grammar_id() read. Unreachable through compile_response_format today
  // (it rejects non-JSON formats when the backend is off), but the invariant is
  // cheaper to enforce here than to debug at the dereference site.
  CHECK(req_state.xgrammar_constraint == nullptr ||
        req_state.constraint_machine != nullptr)
      << "an xgrammar constraint requires a build with USE_XGRAMMAR";
}

StructuredOutputCompiler::StopEntryClassification
StructuredOutputCompiler::classify_stop_entries(
    const std::vector<std::string>& stop) const {
  // Terminators the machine can only emit at a legal completion: the model's
  // configured stop token ids plus EOS. The builtin JSON machine masks this
  // exact set while the constrained body is incomplete (create_from_tokenizer
  // builds terminal_token_ids the same way), so an entry that encodes purely
  // to terminators cannot truncate the body.
  std::unordered_set<int32_t> terminators = model_args_.stop_token_ids();
  const int32_t eos_token_id = model_args_.eos_token_id();
  if (eos_token_id >= 0) {
    terminators.insert(eos_token_id);
  }
  // An id outside the vocabulary can never be sampled (the builtin grammar
  // sizes its bitmasks by tokenizer.vocab_size(), falling back to the model
  // vocab only when the tokenizer does not report one), so it cannot
  // terminate a generated stream; keeping it in the set would only loosen the
  // id-axis acceptance rule. Drop it instead. The tokenizer size is the last
  // fallback so an unknown model vocab never turns the guard into a no-op.
  int64_t vocab_size = model_args_.vocab_size();
  if (vocab_size <= 0) {
    vocab_size = static_cast<int64_t>(tokenizer_.vocab_size());
  }
  if (vocab_size > 0) {
    for (auto it = terminators.begin(); it != terminators.end();) {
      if (*it < 0 || static_cast<int64_t>(*it) >= vocab_size) {
        LOG(WARNING) << "structured output stop classification: dropping "
                        "out-of-vocabulary terminator id "
                     << *it;
        it = terminators.erase(it);
      } else {
        ++it;
      }
    }
  } else {
    // No usable bound at all: prune ids that can never appear in any
    // vocabulary — negatives — and keep the rest (legacy behaviour).
    for (auto it = terminators.begin(); it != terminators.end();) {
      if (*it < 0) {
        LOG(WARNING) << "structured output stop classification: dropping "
                        "negative terminator id "
                     << *it;
        it = terminators.erase(it);
      } else {
        ++it;
      }
    }
  }
  for (const auto& entry : stop) {
    if (entry.empty()) {
      // "" encodes to no tokens and is dropped by the stopping checker.
      continue;
    }
    // Same encode call build_stopping_checker makes (same tokenizer, default
    // add_special_tokens), so classification sees the token ids the checker
    // would match.
    std::vector<int32_t> ids;
    if (!tokenizer_.encode(entry, &ids)) {
      // The stopping checker rejects any entry it cannot encode (same encode
      // call, llm/vlm_request_factory "Failed to encode stop sequence"), so
      // the request fails either way; reporting it here keeps the entry name
      // and the fix advice in the error message instead of the checker's
      // generic text.
      return {StopEntryVerdict::UNENCODABLE, entry};
    }
    if (ids.empty()) {
      // A tokenizer that accepts the text but yields no tokens cannot produce
      // a suffix that matches anything; the stopping checker drops the
      // resulting empty sequence.
      continue;
    }
    // Id axis: an entry is only benign when every token it encodes to is a
    // terminator, because the builtin machine masks exactly the terminator
    // set while the body is incomplete. Text equality alone is NOT enough:
    // a tokenizer may split the terminator's text into ordinary tokens,
    // which the stopping checker suffix-matches anywhere - including inside
    // a JSON string value - and would truncate a legal body.
    const bool pure_terminator =
        std::all_of(ids.begin(), ids.end(), [&terminators](int32_t id) {
          return terminators.count(id) > 0;
        });
    if (!pure_terminator) {
      return {StopEntryVerdict::BODY_CONFLICT, entry};
    }
  }
  return {StopEntryVerdict::ACCEPT, std::string()};
}

std::shared_ptr<const CompiledXGrammar>
StructuredOutputCompiler::compile_response_format(const RequestParams& sp,
                                                  StructuredOutputRoute route,
                                                  bool reasoning_enabled,
                                                  GrammarSpec& spec,
                                                  std::string& error) {
  if (route == StructuredOutputRoute::NONE) {
    // A request that carries a format the configured backend cannot serve is a
    // configuration error, not silently unconstrained generation. Parsing
    // already rejects this for proto requests; this covers params assembled
    // directly.
    if (sp.response_format != ResponseFormatType::NONE) {
      error = "response_format=" +
              std::string(response_format_name(sp.response_format)) +
              " requires structured_output_backend=xgrammar";
    }
    return nullptr;
  }
  // Structured output is unsupported with this drafter regardless of backend.
  // The stop-related checks below are backend-independent as well: a visible
  // stop token could be emitted inside the constrained body of the builtin
  // json_object machine too, so they must run for the builtin route as well.
  if (route == StructuredOutputRoute::XGRAMMAR &&
      xgrammar_compiler_ == nullptr) {
    error = xgrammar_error_.empty()
                ? "XGrammar requires a valid ByteLevel tokenizer and model "
                  "vocabulary; check initialization logs"
                : xgrammar_error_;
    return nullptr;
  }
  if (sp.stop.has_value() && !sp.stop->empty()) {
    // Empty entries encode to no tokens and are dropped by the stopping
    // checker on every route. They must not turn the strict non-builtin
    // rejection into a 400 for a request whose only stop entries are empty.
    std::vector<std::string> non_empty_stop;
    non_empty_stop.reserve(sp.stop->size());
    for (const std::string& entry : *sp.stop) {
      if (!entry.empty()) {
        non_empty_stop.push_back(entry);
      }
    }
    if (!non_empty_stop.empty()) {
      // Two independent reasons to reject, with different advice, so they stay
      // separate exits: a non-builtin route refuses every stop entry regardless
      // of its content, while the builtin route only refuses entries that could
      // end the stream inside the constrained body.
      if (route != StructuredOutputRoute::BUILTIN) {
        // The masking argument that makes a terminator-only entry safe is
        // specific to the builtin json_object machine, which refuses every
        // terminator while the body is incomplete. Other routes keep the
        // original strict rejection until their grammars are shown to hold the
        // same invariant, so no entry is admitted here whatever it contains.
        error =
            "Structured output constraints do not support custom stop strings; "
            "remove stop or disable structured output";
        return nullptr;
      }
      // On the builtin route, entries that cannot end the stream inside the
      // body are benign: clients routinely pass the model's own EOS in `stop`,
      // and rejecting that turned a valid request into a 400 with no safety
      // benefit.
      const StopEntryClassification classification =
          classify_stop_entries(non_empty_stop);
      if (classification.verdict == StopEntryVerdict::UNENCODABLE) {
        error = "Failed to encode stop sequence \"" + classification.entry +
                "\"; remove that entry or disable structured output";
        return nullptr;
      }
      if (classification.verdict == StopEntryVerdict::BODY_CONFLICT) {
        error =
            "Structured output constraints do not support stop strings that "
            "can appear inside the constrained body; offending entry: \"" +
            classification.entry +
            "\". Empty entries and the model's own terminator tokens are "
            "ignored";
        return nullptr;
      }
    }
  }
  if (sp.stop_token_ids.has_value()) {
    std::unordered_set<int32_t> model_stops = model_args_.stop_token_ids();
    std::unordered_set<int32_t> request_stops(sp.stop_token_ids->begin(),
                                              sp.stop_token_ids->end());
    const int32_t eos_token_id = model_args_.eos_token_id();
    if (eos_token_id >= 0) {
      model_stops.insert(eos_token_id);
      request_stops.insert(eos_token_id);
    }
    if (request_stops != model_stops) {
      error =
          "Structured output constraints require the model's default stop "
          "token IDs; overriding them is not supported";
      return nullptr;
    }
  }
  if (sp.ignore_eos) {
    error =
        "Structured output constraints do not support ignore_eos; the "
        "constraint relies on the model terminal tokens";
    return nullptr;
  }
  if (route == StructuredOutputRoute::BUILTIN) {
    // The builtin json_object machine owns the constraint from here; nothing is
    // compiled for this route.
    return nullptr;
  }
  if (sp.include_stop_str_in_output) {
    error =
        "Structured output constraints do not support "
        "include_stop_str_in_output; a visible stop token could be emitted "
        "inside the constrained body";
    return nullptr;
  }
  if (sp.beam_width > 1 || sp.is_sample_request) {
    error =
        "XGrammar constraints require ordinary generation without beam search "
        "or sample requests";
    return nullptr;
  }
  if (sp.response_format == ResponseFormatType::REGEX) {
    spec.type = GrammarSpec::Type::REGEX;
    spec.source = sp.response_format_regex;
  } else if (sp.response_format == ResponseFormatType::EBNF) {
    spec.type = GrammarSpec::Type::EBNF;
    spec.source = sp.response_format_ebnf;
  } else {
    const bool json_object =
        sp.response_format == ResponseFormatType::JSON_OBJECT;
    spec.type = GrammarSpec::Type::JSON_SCHEMA;
    spec.strict = !json_object && sp.response_format_strict;
    spec.source =
        json_object ? R"({"type":"object"})" : sp.response_format_schema;
  }
  if (reasoning_enabled) {
    const std::string& parser_name =
        ModelConfig::get_instance().reasoning_parser();
    // Read the registered marker without constructing a ReasoningDetector:
    // grammar composition only needs the think-end boundary, and this path
    // runs per request.
    const std::string* marker =
        DetectorRegistry::get_instance().think_end_token(parser_name);
    if (marker == nullptr) {
      error =
          "thinking structured output requires a registered reasoning "
          "detector with an end marker";
      return nullptr;
    }
    // The response grammar keeps constraining the answer while the thinking
    // region stays free; `spec` becomes the effective (composed) grammar so
    // the cache key and PD replay see the same source that was compiled.
    const GrammarSpec response_spec = spec;
    return xgrammar_compiler_->compile_thinking_response(
        response_spec, *marker, spec, error);
  }
  if (spec.type == GrammarSpec::Type::REGEX) {
    return xgrammar_compiler_->compile_regex(spec.source, error);
  }
  if (spec.type == GrammarSpec::Type::EBNF) {
    // compile_ebnf also probes the compiled grammar (empty-language
    // rejection), so an unhealthy grammar fails as a request error here.
    return xgrammar_compiler_->compile_ebnf(spec.source, error);
  }
  return xgrammar_compiler_->compile_json_schema(
      spec.source, spec.strict, error);
}

}  // namespace xllm
