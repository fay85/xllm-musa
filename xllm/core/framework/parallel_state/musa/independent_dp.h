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

inline bool has_local_experts(const ModelArgs& args,
                              std::string_view model_impl) {
  return ModelConfig::is_python_v2_model_impl(model_impl) &&
         (is_qwen4_mtp_target(args.model_type()) ||
          is_qwen4_mtp_model_type(args.model_type()));
}

inline bool supports_async_dp_step(const ModelArgs& args,
                                   std::string_view model_impl,
                                   bool overlap) {
  return has_local_experts(args, model_impl) ||
         (args.n_routed_experts() == 0 && !overlap);
}

inline bool supports_independent_dp(const ModelContext& context,
                                    const ParallelArgs& parallel) {
  const auto& args = context.get_model_args();
  return (args.n_routed_experts() == 0 ||
          has_local_experts(args, context.get_model_impl())) &&
         parallel.ep_size() <= 1 && parallel.mapping_data().empty() &&
         !EPLBConfig::get_instance().enable_eplb();
}

}  // namespace xllm::musa
