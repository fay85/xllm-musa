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

  // The normal/bulk data plane is deliberately split around expert compute:
  // DeepEP owns layout/dispatch/combine while xLLM keeps using its validated
  // grouped-FP8 expert kernels.  Once dispatch() succeeds every rank must call
  // combine(); rank-local fallback would desynchronize the collective epoch.
  std::shared_ptr<void> capture_current_event();
  bool dispatch(const torch::Tensor& input,
                const torch::Tensor& input_scale,
                const torch::Tensor& topk_ids,
                const torch::Tensor& topk_weights,
                const std::shared_ptr<void>& input_ready_event,
                torch::Tensor* recv_input,
                torch::Tensor* recv_input_scale,
                torch::Tensor* recv_topk_ids,
                torch::Tensor* recv_topk_weights,
                int64_t* padded_assignment_rows);
  // Append the async dispatch completion dependency to the current compute
  // stream.  Keeping this separate lets the caller enqueue independent shared
  // expert work after DeepEP has completed its host/layout control plane but
  // before routed expert compute consumes the dispatched tensors.
  void wait_dispatch();
  torch::Tensor combine(const torch::Tensor& expert_output);

 private:
  class Impl;

  explicit DeepseekV4DeepEpBuffer(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;

  friend std::shared_ptr<DeepseekV4DeepEpBuffer> get_deepseek_v4_deep_ep_buffer(
      ProcessGroup* process_group,
      const torch::Device& device);
};

// Initialize one process-global normal/bulk data plane for the EP group.
// Returning nullptr is a safe pre-dispatch fallback; after dispatch begins,
// failures are fatal because rank-local fallback would desynchronize the
// distributed communication epoch.
std::shared_ptr<DeepseekV4DeepEpBuffer> get_deepseek_v4_deep_ep_buffer(
    ProcessGroup* process_group,
    const torch::Device& device);

}  // namespace xllm::layer
