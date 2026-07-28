/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include <torch/torch.h>

#include <memory>

#include "framework/parallel_state/process_group.h"

namespace xllm::layer {

class DeepseekV4DeepEpBuffer final {
 public:
  ~DeepseekV4DeepEpBuffer();

  DeepseekV4DeepEpBuffer(const DeepseekV4DeepEpBuffer&) = delete;
  DeepseekV4DeepEpBuffer& operator=(const DeepseekV4DeepEpBuffer&) = delete;

  torch::Tensor forward(const torch::Tensor& input,
                        const torch::Tensor& topk_ids,
                        const torch::Tensor& topk_weights,
                        const torch::Tensor& w13,
                        const torch::Tensor& w13_scale,
                        const torch::Tensor& w2,
                        const torch::Tensor& w2_scale,
                        double swiglu_limit);

 private:
  class Impl;

  explicit DeepseekV4DeepEpBuffer(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;

  friend std::shared_ptr<DeepseekV4DeepEpBuffer> get_deepseek_v4_deep_ep_buffer(
      ProcessGroup* process_group,
      const torch::Device& device);
};

// Initialize one process-global low-latency data plane for the EP group.
// Returning nullptr is a safe pre-dispatch fallback; after dispatch begins,
// failures are fatal because rank-local fallback would desynchronize the
// distributed communication epoch.
std::shared_ptr<DeepseekV4DeepEpBuffer> get_deepseek_v4_deep_ep_buffer(
    ProcessGroup* process_group,
    const torch::Device& device);

}  // namespace xllm::layer
