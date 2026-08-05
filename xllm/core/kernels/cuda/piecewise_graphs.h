/* Copyright 2026 The xLLM Authors. All Rights Reserved.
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
#pragma once
#include <ATen/cuda/CUDAGraph.h>
#include <glog/logging.h>

#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "attention_runner.h"

namespace xllm::runtime::cuda {

// Encapsulate multiple piecewise CUDA graphs, provide unified replay interface
class PiecewiseGraphs {
 public:
  // Instruction type for replay sequence
  enum class InstructionType { kGraph, kAttentionRunner, kEagerRunner };

  PiecewiseGraphs() = default;
  ~PiecewiseGraphs() = default;
  PiecewiseGraphs(PiecewiseGraphs&&) noexcept = default;
  PiecewiseGraphs& operator=(PiecewiseGraphs&&) noexcept = default;

  // Add a graph and record instruction
  void add_graph(std::unique_ptr<at::cuda::CUDAGraph>&& graph);
  // Add attention runner and record instruction
  void add_attention_runner(::xllm::kernel::cuda::AttentionRunner&& runner);
  // Add an eager operation between graph segments. The closure owns stable
  // tensor references captured during the model warmup/capture pass.
  void add_eager_runner(std::function<void()>&& runner);
  // Replay all graphs and runners according to recorded instruction sequence
  void replay(const std::optional<
                  ::xllm::kernel::cuda::AttentionReplayParams>& runner_params,
              bool enable_profile = false);
#if defined(XLLM_TORCH_MUSA)
  // Refresh captured graph executables after an online profiler starts so
  // MUPTI can expose kernels inside every piecewise segment. This is only
  // called from an active profiling window and never affects normal replay.
  void reinstantiate_graphs();
#endif
  // Get number of graphs
  size_t size() const { return graphs_.size(); }
  // Check if empty
  bool empty() const { return graphs_.empty(); }
  // Get runner count
  size_t num_runners() const;
  size_t num_eager_runners() const { return eager_runners_.size(); }

 private:
  std::vector<std::unique_ptr<at::cuda::CUDAGraph>> graphs_;
  std::vector<std::unique_ptr<::xllm::kernel::cuda::AttentionRunner>>
      attention_runners_;
  std::vector<std::function<void()>> eager_runners_;
  // Recorded instruction sequence for replay
  std::vector<InstructionType> instructions_;
#if defined(XLLM_TORCH_MUSA)
  size_t replay_profile_samples_ = 0;
#endif
};

}  // namespace xllm::runtime::cuda
