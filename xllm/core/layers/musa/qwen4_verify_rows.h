/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include <torch/torch.h>

namespace xllm::layer {

// The graph captures raw Mate pointers. Keep them alive for the lifetime of
// that graph, independently of shared capture pools and per-forward scratch.
struct Qwen4VerifyRows {
  torch::Tensor storage;
  torch::Tensor logical;
  torch::Tensor accepted;
  torch::Tensor read;
  torch::Tensor checkpoints;
  int64_t slots = 0;

  void update(const std::vector<int32_t>& ids,
              const std::vector<int64_t>& counts);
};

// Only used to bind layer inputs while constructing the graph. Replays update
// the owning graph directly and never consult thread-local state.
inline thread_local const Qwen4VerifyRows* qwen4_active_verify_rows = nullptr;

struct Qwen4VerifyRowsScope {
  const Qwen4VerifyRows* previous = qwen4_active_verify_rows;
  explicit Qwen4VerifyRowsScope(const Qwen4VerifyRows* rows) {
    qwen4_active_verify_rows = rows;
  }
  ~Qwen4VerifyRowsScope() { qwen4_active_verify_rows = previous; }
};

}  // namespace xllm::layer
