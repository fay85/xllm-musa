/* Copyright 2025 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "base_executor_impl.h"

#include <cstdlib>
#include <glog/logging.h>
#include <sstream>
#include <string>

#include "common/metrics.h"

namespace xllm {
namespace {

bool dsv4_musa_model_trace_enabled() {
  const char* model_env = std::getenv("XLLM_DSV4_MUSA_MODEL_TRACE");
  if (model_env != nullptr && std::string(model_env) != "0" &&
      std::string(model_env) != "false" &&
      std::string(model_env) != "FALSE") {
    return true;
  }
  const char* env = std::getenv("XLLM_DSV4_MUSA_TRACE");
  return env != nullptr && std::string(env) != "0" &&
         std::string(env) != "false" && std::string(env) != "FALSE";
}

std::string tensor_shape_string(const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return "undefined";
  }
  std::ostringstream oss;
  oss << tensor.sizes();
  return oss.str();
}

}  // namespace

BaseExecutorImpl::BaseExecutorImpl(CausalLM* model,
                                   const ModelArgs& args,
                                   const torch::Device& device,
                                   const runtime::Options& options)
    : model_(model), args_(args), device_(device), options_(options) {}

ForwardInput BaseExecutorImpl::prepare_inputs(Batch& batch) {
  return batch.prepare_forward_input(
      options_.num_decoding_tokens(), 0, args_, options_.cp_size());
}

ModelOutput BaseExecutorImpl::run(const torch::Tensor& tokens,
                                  const torch::Tensor& positions,
                                  std::vector<KVCache>& kv_caches,
                                  const ModelInputParams& params) {
  COUNTER_INC(num_model_execution_total_eager);
  if (dsv4_musa_model_trace_enabled() && args_.model_type() == "deepseek_v4") {
    LOG(INFO) << "[DSV4_MUSA_EXECUTOR] stage=run_enter device="
              << device_.str() << " tokens=" << tensor_shape_string(tokens)
              << " positions=" << tensor_shape_string(positions)
              << " kv_caches=" << kv_caches.size()
              << " num_sequences=" << params.meta.num_sequences
              << " actual_num_sequences=" << params.meta.actual_num_sequences;
  }
  return model_->forward(tokens, positions, kv_caches, params);
}

}  // namespace xllm
