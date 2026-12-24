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

#pragma once

#include "core/framework/config/eplb_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/mtp_utils.h"
#include "core/framework/model_context.h"

namespace xllm::musa {

inline bool supports_independent_dp(const ModelContext& context,
                                    const ParallelArgs& parallel) {
  const auto& args = context.get_model_args();
  const bool local_experts =
      ModelConfig::is_python_v2_model_impl(context.get_model_impl()) &&
      (is_qwen4_mtp_target(args.model_type()) ||
       is_qwen4_mtp_model_type(args.model_type()));
  return (args.n_routed_experts() == 0 || local_experts) &&
         parallel.ep_size() <= 1 && parallel.mapping_data().empty() &&
         !EPLBConfig::get_instance().enable_eplb();
}

}  // namespace xllm::musa
