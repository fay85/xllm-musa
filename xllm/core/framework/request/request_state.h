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
#include <absl/time/clock.h>
#include <absl/time/time.h>

#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/framework/constraint/json_object_grammar.h"
#include "core/framework/constraint/snapshot.h"
#include "core/framework/constraint/state_machine.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/request/request_speculative_metrics.h"
#include "core/framework/request/request_timing.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/sampling/xgrammar_constraint.h"
#include "request_output.h"
#include "sample_slot.h"
#include "stopping_checker.h"

namespace xllm {

using OutputFunc = std::function<bool(const RequestOutput& output)>;
// One submission result per input, in input order. Response processors CHECK
// this contract because a size mismatch cannot be mapped safely to requests.
// Custom callbacks must also return outputs.size() entries, using false for
// individual failures rather than shortening the result vector.
using OutputsFunc =
    std::function<std::vector<bool>(const std::vector<RequestOutput>& outputs)>;

class Call;

enum class RequestPriority { DEFAULT = 0, HIGH = 1, NORMAL = 2, LOW = 3 };

struct SchedulerParam {
  bool offline = false;
  int32_t ttlt_slo_ms = std::numeric_limits<int32_t>::max();
  int32_t ttft_slo_ms = std::numeric_limits<int32_t>::max();
  int32_t tpot_slo_ms = std::numeric_limits<int32_t>::max();
  int32_t tpot_priority_weight = 1;
  int32_t ttft_priority_weight = 1;
  int32_t ttlt_priority_weight = 1;
  int32_t priority_weight = 1;
  RequestPriority priority = RequestPriority::NORMAL;
};

class RequestState final {
 public:
  RequestState() {}

  RequestState(std::string prompt,
               std::vector<int32_t> prompt_tokens,
               RequestSamplingParam sampling_param,
               SchedulerParam scheduler_param,
               StoppingChecker stopping_checker,
               size_t seq_capacity,
               size_t n,
               size_t best_of,
               bool logprobs,
               bool stream,
               bool echo,
               bool skip_special_tokens,
               bool enable_schedule_overlap,
               const OutputFunc& output_func,
               const OutputsFunc& outputs_func,
               const std::string& decode_address = "",
               std::optional<Call*> call = std::nullopt);

  RequestState(std::string prompt,
               std::vector<int32_t> prompt_tokens,
               torch::Tensor input_embedding,
               RequestSamplingParam sampling_param,
               StoppingChecker stopping_checker,
               size_t seq_capacity,
               size_t n,
               size_t best_of,
               bool logprobs,
               bool stream,
               bool echo,
               bool skip_special_tokens,
               bool enable_schedule_overlap,
               const OutputFunc& output_func,
               const OutputsFunc& outputs_func,
               const std::string& decode_address = "");

  RequestState(std::string prompt,
               std::vector<int32_t> prompt_tokens,
               MMData mm_data,
               RequestSamplingParam sampling_param,
               StoppingChecker stopping_checker,
               size_t seq_capacity,
               size_t n,
               size_t best_of,
               bool logprobs,
               bool stream,
               bool echo,
               bool skip_special_tokens,
               bool enable_schedule_overlap,
               const OutputFunc& output_func,
               const OutputsFunc& outputs_func,
               const std::string& decode_address = "",
               std::optional<Call*> call = std::nullopt);

  // for profiling run, only provide prompt tokens
  RequestState(const std::vector<int32_t>& prompt_tokens);

  // RequestState owns the heavy request payload (prompt, prompt_tokens,
  // mm_data, sample_slots, callbacks). An implicit copy is almost always an
  // accidental deep copy, so the type is move-only. Use clone() for the rare
  // intentional copy (e.g. a benchmark/test that reuses a template state). This
  // also makes the std::move(const&) foot-gun a compile error rather than a
  // silent copy.
  RequestState(RequestState&&) = default;
  RequestState& operator=(RequestState&&) = default;

  // Explicit deep copy. Prefer moving; only clone when a genuine second owner
  // is required.
  RequestState clone() const { return RequestState(*this); }

 private:
  // Non-public so external code cannot copy implicitly; clone() uses it.
  RequestState(const RequestState&) = default;
  RequestState& operator=(const RequestState&) = delete;

 public:
  // sampling parameters
  RequestSamplingParam sampling_param;

  // scheduling parameters
  SchedulerParam scheduler_param;

  // stopping criteria
  StoppingChecker stopping_checker;

  std::string prompt;

  std::vector<int32_t> prompt_tokens;

  bool stream = false;

  // Engine-owned terminal streaming usage decision. Nullopt means unknown,
  // including requests received from an older Prefill that cannot carry the
  // field; preserve it so Service can apply its client-option fallback.
  std::optional<bool> publish_usage;

  // max tokens for a seq
  size_t seq_capacity;

  size_t n;

  size_t best_of;

  bool echo = false;

  bool skip_special_tokens = true;

  bool include_stop_str_in_output = false;

  OutputFunc output_func;

  // function to call when batch outputs is generated in disagg pd mode,
  // decode will send the batch outputs to prefill.
  OutputsFunc outputs_func;

  // decode address.
  std::string decode_address;
  bool direct_admission = false;
  // Zero for ordinary requests. Each PD peer enforces its own relative budget.
  uint32_t pd_probe_timeout_ms = 0;
  bool is_pd_probe() const { return pd_probe_timeout_ms != 0; }
  // Survives Sequence::reset() on local allocation failure. The RPC address is
  // populated only after Decode explicitly accepts the reservation.
  std::string pd_reservation_id;
  std::string pd_decode_incarnation;
  std::string pd_prefill_uid;
  std::string pd_prefill_incarnation;
  // Prefill-local deadline, set before publishing to the dispatch queue.
  RequestTiming::TimePoint pd_decode_admission_deadline;
  // Decode writes this once before publishing to the scheduler. Both stamps
  // use Decode's steady clock and never travel as absolute times.
  struct DecodeHandoffObservation {
    RequestTiming::TimePoint received;
    RequestTiming::TimePoint enqueue_started;
    std::string rpc_attempt_id;
    std::string transfer_mode;
    std::optional<RequestTiming::TimePoint> kv_ready_observed = std::nullopt;
    std::optional<RequestTiming::TimePoint> pull_started = std::nullopt;
  };
  std::optional<DecodeHandoffObservation> decode_handoff;
  // Local queue entry for the next P-side allocation attempt, reset on retry.
  RequestTiming::TimePoint pd_dispatch_queued_at;
  std::string decode_rpc_address;
  // P-side link generation observed before requesting a Decode reservation.
  uint64_t decode_link_epoch = 0;

  torch::Tensor input_embedding;

  // multimodal
  MMData mm_data;
  bool multimodal_metadata_only = false;

  // whether to return log probabilities for output token.
  bool logprobs;

  bool enable_schedule_overlap = false;

  bool is_graph_warmup = false;

  int32_t bos_token_id = 0;

  // The thread id of the thread pool in the response handler to ensure that
  // stream responses for the same request are executed sequentially during
  // multi-threaded stream processing.
  int32_t response_thread_id = -1;

  bool preempted = false;

  // This will be used in enable_scheduler_overlap
  bool handle_last_token_done = false;

  // Non-owning; the online output callback retains the Call's shared owner.
  std::optional<Call*> call_;
  std::shared_ptr<RequestTiming> timing;
  // Written by the ingress factory or imported before Decode admission.
  std::optional<double> chat_template_wait_ms;
  std::optional<double> chat_template_render_ms;
  std::optional<double> tokenizer_encode_ms;

  void record_template_render(double elapsed_ms) {
    chat_template_wait_ms = 0.0;  // Engine calls the template without a lock.
    chat_template_render_ms = elapsed_ms;
  }

  // Router attempt identity used by Prefill cancellation.
  std::optional<uint64_t> prefill_attempt_seq;
  // Remote encoder outputs this request receives, with the Service-owned
  // deadline that bounds the whole receive.
  EmbeddingReceiveRequest embedding_receive;
  std::shared_ptr<RequestSpeculativeMetrics> speculative_metrics;

  std::vector<SampleSlot> sample_slots;
  // LoRA adapter int_id for this request. 0 = no adapter (base model).
  // Set by the request factory from RequestParams::adapter_id.
  uint64_t adapter_id = 0;

  std::shared_ptr<const JsonObjectGrammar> json_object_grammar;
  std::shared_ptr<ConstraintStateMachine> constraint_machine;
  std::shared_ptr<const CompiledXGrammar> xgrammar_constraint;
  // Grammar identity of the xgrammar constraint (empty for builtin and
  // unconstrained rows): the PD scheduler ships it with the migrated
  // request so the decode instance rebuilds the exact grammar (G9).
  GrammarSpec xgrammar_spec;
  bool json_reasoning_enabled = false;

  // SPLIT_REASONING_BODY output contract, decided by the engine alone: a
  // compiled XGrammar constraint (json_schema, regex or EBNF) plus an active
  // reasoning phase, either rendered by the template or explicitly enabled.
  // Every other request keeps the legacy single-text contract.
  bool split_reasoning_body = false;
  // Also used to retain the first control ID for legacy thinking chat.
  // Only split_reasoning_body enables the two-channel output contract.
  std::string split_reasoning_end_marker;

  // True when the response parsers must not touch the body. XGrammar owns the
  // body whenever it is installed, and the split contract owns it by
  // construction. The builtin json_object grammar owns it too, except when the
  // request asked for a reasoning phase: the parser is then still needed to
  // separate the thinking text from the constrained answer.
  bool should_disable_response_parsers() const {
    return xgrammar_constraint != nullptr || split_reasoning_body ||
           (json_object_grammar != nullptr && !json_reasoning_enabled);
  }

  // Reasoning-token budget the builtin json grammar was built with; shipped
  // with the migrated request so decode rebuilds the identical constraint.
  int32_t json_object_reasoning_budget = 0;
};

// A response may publish the SPLIT_REASONING_BODY contract only when the
// instance that emits it can honor the promise: the constrained grammar must be
// installed, the reasoning phase must be explicitly enabled, and the local
// model configuration must provide the think-end marker the splitter needs.
// Prefill admission compiles the thinking grammar only when a marker exists, so
// the marker is guaranteed there; decode rebuilds the decision from its own
// ModelConfig, which can drift from the prefill instance's configuration and
// leave the marker null. Keeping the legacy single-text contract in that case
// is the fail-closed choice: an empty marker makes the splitter body-only, so
// the published contract would promise a reasoning channel that stays empty
// while the end marker leaks into the body.
inline bool split_reasoning_body_available(bool xgrammar_constrained,
                                           bool json_reasoning_enabled,
                                           const std::string* end_marker) {
  return xgrammar_constrained && json_reasoning_enabled &&
         end_marker != nullptr && !end_marker->empty();
}

}  // namespace xllm
