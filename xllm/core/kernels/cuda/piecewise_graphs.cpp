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
#include "piecewise_graphs.h"

#if defined(XLLM_TORCH_MUSA)
#include <c10/musa/MUSAGuard.h>
#include <musa_runtime_api.h>

#include <cstdlib>
#include <sstream>
#include <string>
#endif

#include "attention_runner.h"

namespace xllm::runtime::cuda {

void PiecewiseGraphs::add_graph(std::unique_ptr<at::cuda::CUDAGraph>&& graph) {
  graphs_.push_back(std::move(graph));
  instructions_.push_back(InstructionType::kGraph);
}

void PiecewiseGraphs::add_attention_runner(
    ::xllm::kernel::cuda::AttentionRunner&& runner) {
  attention_runners_.push_back(
      std::make_unique<::xllm::kernel::cuda::AttentionRunner>(
          std::move(runner)));
  instructions_.push_back(InstructionType::kAttentionRunner);
}

void PiecewiseGraphs::add_eager_runner(std::function<void()>&& runner) {
  eager_runners_.push_back(std::move(runner));
  instructions_.push_back(InstructionType::kEagerRunner);
}

size_t PiecewiseGraphs::num_runners() const {
  return attention_runners_.size();
}

#if defined(XLLM_TORCH_MUSA)
void PiecewiseGraphs::reinstantiate_graphs() {
  for (auto& graph : graphs_) {
    graph->reinstantiate_graph();
  }
}
#endif

void PiecewiseGraphs::replay(
    const std::optional<
        ::xllm::kernel::cuda::AttentionReplayParams>& runner_params,
    bool enable_profile) {
  CHECK_GT(graphs_.size(), 0) << "Piecewise graph must have at least one graph";

#if defined(XLLM_TORCH_MUSA)
  static const size_t max_profile_samples = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_PROFILE_PIECEWISE_REPLAY_STEPS");
    if (env == nullptr || env[0] == '\0') {
      return size_t{3};
    }
    char* end = nullptr;
    const long parsed = std::strtol(env, &end, 10);
    return end != env && *end == '\0' && parsed > 0
               ? static_cast<size_t>(parsed)
               : size_t{3};
  }();
  if (!enable_profile) {
    replay_profile_samples_ = 0;
  }
  const bool profile_this_replay =
      enable_profile && replay_profile_samples_ < max_profile_samples;
  std::vector<musaEvent_t> profile_events;
  musaStream_t profile_stream = nullptr;
  if (profile_this_replay) {
    profile_events.resize(instructions_.size() + 1);
    for (auto& event : profile_events) {
      CHECK_EQ(musaEventCreate(&event), musaSuccess)
          << "Failed to create piecewise replay profile event";
    }
    profile_stream = c10::musa::getCurrentMUSAStream();
    CHECK_EQ(musaEventRecord(profile_events[0], profile_stream), musaSuccess)
        << "Failed to record piecewise replay profile start";
  }
#else
  (void)enable_profile;
#endif

  size_t graph_idx = 0;
  size_t runner_idx = 0;
  size_t eager_runner_idx = 0;
  size_t instruction_idx = 0;

  for (const auto& instruction : instructions_) {
    if (instruction == InstructionType::kGraph) {
      CHECK_LT(graph_idx, graphs_.size()) << "Graph index out of range";
      graphs_[graph_idx]->replay();
      ++graph_idx;
    } else if (instruction == InstructionType::kAttentionRunner) {
      CHECK(runner_params.has_value())
          << "Attention replay metadata is required by this piecewise graph";
      CHECK_LT(runner_idx, attention_runners_.size())
          << "Runner index out of range";
      attention_runners_[runner_idx]->run_replay(*runner_params);
      ++runner_idx;
    } else {
      CHECK_LT(eager_runner_idx, eager_runners_.size())
          << "Eager runner index out of range";
      eager_runners_[eager_runner_idx]();
      ++eager_runner_idx;
    }
#if defined(XLLM_TORCH_MUSA)
    if (profile_this_replay) {
      CHECK_EQ(musaEventRecord(profile_events[instruction_idx + 1],
                               profile_stream),
               musaSuccess)
          << "Failed to record piecewise replay profile boundary";
    }
#endif
    ++instruction_idx;
  }

  CHECK_EQ(graph_idx, graphs_.size()) << "Not all graphs were replayed";
  CHECK_EQ(runner_idx, attention_runners_.size())
      << "Not all runners were replayed";
  CHECK_EQ(eager_runner_idx, eager_runners_.size())
      << "Not all eager runners were replayed";

#if defined(XLLM_TORCH_MUSA)
  if (profile_this_replay) {
    CHECK_EQ(musaEventSynchronize(profile_events.back()), musaSuccess)
        << "Failed to synchronize piecewise replay profile";
    float total_ms = 0.0f;
    float graph_ms = 0.0f;
    float attention_ms = 0.0f;
    float eager_ms = 0.0f;
    std::ostringstream segments;
    size_t local_graph_idx = 0;
    size_t local_attention_idx = 0;
    size_t local_eager_idx = 0;
    for (size_t i = 0; i < instructions_.size(); ++i) {
      float elapsed_ms = 0.0f;
      CHECK_EQ(musaEventElapsedTime(
                   &elapsed_ms, profile_events[i], profile_events[i + 1]),
               musaSuccess)
          << "Failed to read piecewise replay profile interval";
      total_ms += elapsed_ms;
      if (i != 0) {
        segments << ',';
      }
      if (instructions_[i] == InstructionType::kGraph) {
        graph_ms += elapsed_ms;
        segments << 'G' << local_graph_idx++ << ':' << elapsed_ms;
      } else if (instructions_[i] == InstructionType::kAttentionRunner) {
        attention_ms += elapsed_ms;
        segments << 'A' << local_attention_idx++ << ':' << elapsed_ms;
      } else {
        eager_ms += elapsed_ms;
        segments << 'E' << local_eager_idx++ << ':' << elapsed_ms;
      }
    }
    LOG(INFO) << "[DSV4_PIECEWISE_REPLAY_PROFILE] device="
              << static_cast<int>(c10::musa::current_device())
              << " sample=" << replay_profile_samples_
              << " total_ms=" << total_ms << " graph_ms=" << graph_ms
              << " attention_ms=" << attention_ms
              << " eager_ms=" << eager_ms
              << " segments=" << segments.str();
    ++replay_profile_samples_;
    for (auto event : profile_events) {
      CHECK_EQ(musaEventDestroy(event), musaSuccess)
          << "Failed to destroy piecewise replay profile event";
    }
  }
#endif
}

}  // namespace xllm::runtime::cuda
