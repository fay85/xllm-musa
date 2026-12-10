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

#include "core/scheduler/dit_scheduler.h"

#include <cstdint>
#include <memory>

#include "core/common/metrics.h"

namespace xllm {

namespace {

bool prompt_audio_allows_batching(const DiTInputParams& lhs,
                                  const DiTInputParams& rhs) {
  return !lhs.media_sources.contains("prompt_audio") &&
         !rhs.media_sources.contains("prompt_audio") &&
         lhs.audio_prompt_text.empty() && rhs.audio_prompt_text.empty();
}

int32_t true_cfg_condition_type(const std::shared_ptr<DiTRequest>& request) {
  const auto& generation_params = request->state().generation_params();
  if (generation_params.true_cfg_scale <= 1.0) {
    return 0;
  }

  const auto& input_params = request->state().input_params();
  if (!input_params.negative_prompt.empty()) {
    return 1;
  }
  if (input_params.tensor_sources.contains("negative_prompt_embed")) {
    return 2;
  }
  return 3;
}

bool is_compatible_dit_batch_request(
    const std::shared_ptr<DiTRequest>& batch_request,
    const std::shared_ptr<DiTRequest>& candidate_request) {
  const auto& batch_state = batch_request->state();
  const auto& candidate_state = candidate_request->state();
  if (candidate_state.generation_params() != batch_state.generation_params()) {
    return false;
  }
  if (true_cfg_condition_type(candidate_request) !=
      true_cfg_condition_type(batch_request)) {
    return false;
  }
  const auto& batch_input = batch_state.input_params();
  const auto& candidate_input = candidate_state.input_params();
  return batch_input.media_sources.batch_signature_matches(
             candidate_input.media_sources) &&
         batch_input.tensor_sources.batch_signature_matches(
             candidate_input.tensor_sources) &&
         prompt_audio_allows_batching(batch_input, candidate_input);
}

}  // namespace

bool DynamicBatchTraits<DiTRequest>::compatible(
    const std::shared_ptr<DiTRequest>& batch_head,
    const std::shared_ptr<DiTRequest>& candidate) {
  return is_compatible_dit_batch_request(batch_head, candidate);
}

void DynamicBatchTraits<DiTRequest>::respond(
    const std::shared_ptr<DiTRequest>& request,
    bool disable_log_stats) {
  AUTO_COUNTER(responsing_latency_seconds_non_stream);
  double end_2_end_latency_seconds = request->elapsed_seconds();
  HISTOGRAM_OBSERVE(end_2_end_latency_milliseconds,
                    static_cast<int64_t>(end_2_end_latency_seconds * 1000.0));

  if (!disable_log_stats) {
    request->log_statistic(end_2_end_latency_seconds);
  }

  request->state().output_func()(request->generate_output());
}

void DynamicBatchTraits<DiTRequest>::fail(
    const std::shared_ptr<DiTRequest>& request,
    Status status) {
  DiTRequestOutput output;
  output.request_id = request->request_id();
  output.service_request_id = request->service_request_id();
  output.status = std::move(status);
  output.finished = request->finished();
  output.cancelled = request->cancelled();
  request->state().output_func()(output);
}

}  // namespace xllm
