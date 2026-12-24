/* Copyright 2026 The xLLM Authors.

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

#pragma once

#include "core/framework/config/model_config.h"
#include "core/framework/model/mtp_utils.h"
#include "core/framework/model_context.h"
#include "core/framework/parallel_state/musa/independent_dp.h"
#include "core/framework/parallel_state/parallel_args.h"
#include "core/runtime/forward_params.h"

namespace xllm::musa {

inline bool supports_recursive_mtp(const ModelContext& draft,
                                   const ParallelArgs& parallel,
                                   const ForwardInput& input,
                                   const SamplingParameters& sampling,
                                   bool has_vocab_mapping) {
  const bool qwen4 =
      is_qwen4_mtp_model_type(draft.get_model_args().model_type());
  return !has_vocab_mapping &&
         ModelConfig::is_python_v2_model_impl(draft.get_model_impl()) &&
         (qwen4 ||
          is_qwen3_5_mtp_model_type(draft.get_model_args().model_type())) &&
         (parallel.dp_size() == 1 ||
          (qwen4 && supports_independent_dp(draft, parallel))) &&
         parallel.cp_size() == 1 && !input.input_params.meta.is_graph_warmup &&
         input.input_params.meta.batch_forward_type.is_decode() &&
         input.input_params.meta.num_sequences > 0 &&
         input.json_object_states.empty() &&
         input.sampling_params.sampling_mode == SamplingMode::GREEDY &&
         !sampling.logprobs && !sampling.use_beam_search &&
         !sampling.unique_token_ids.defined() &&
         !sampling.frequency_penalties.defined() &&
         !sampling.presence_penalties.defined() &&
         !sampling.repetition_penalties.defined() &&
         !sampling.filter_mask.defined() && !sampling.filter_bitmask.defined();
}

}  // namespace xllm::musa
