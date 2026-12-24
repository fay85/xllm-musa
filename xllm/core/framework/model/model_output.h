/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <cstdint>
#include <optional>
#include <vector>

#include "core/framework/model/mtp_topk_state.h"

namespace xllm {

enum class PcpHiddenLayoutKind : int8_t {
  FULL = 0,
  SHARDED = 1,
};

struct PcpHiddenLayout {
  PcpHiddenLayoutKind kind = PcpHiddenLayoutKind::FULL;
  int64_t global_rows = 0;
  std::vector<int64_t> row_offsets;

  bool is_sharded() const { return kind == PcpHiddenLayoutKind::SHARDED; }
};

struct ModelOutput {
  // A complete draft proposal lets callers skip LM-head projection and
  // sampling; hidden_states may be undefined. Otherwise, use the existing
  // hidden-state path.
  torch::Tensor draft_token_ids;
  torch::Tensor draft_logits;
  // Local-only speculative tree-verify metadata (not serialized via proto/SHM).
  // When defined, draft_verify_positions must be a 1-D contiguous int32/int64
  // tensor of length B * (num_speculative_tokens + 1); full-suffix skip may
  // leave it undefined while draft_tree_verify is true.
  torch::Tensor draft_verify_positions;
  bool draft_tree_verify = false;
  // Optional probabilities emitted by a draft model's confidence head.
  torch::Tensor draft_confidence_probs;
  // [num_tokens, hidden_size]
  torch::Tensor hidden_states;
  // [num_tokens, hidden_size]
  torch::Tensor residual;
  // [num_tokens, ...]
  torch::Tensor aux_hidden_states;
  // Maps packed token rows to padded CP gather rows in aux_hidden_states.
  torch::Tensor aux_hidden_restore_index;
  // Optional rows of the returned embeddings with live draft context KV.
  torch::Tensor draft_context_rows;
  // Optional greedy token IDs produced via local sharded LM head inside
  // forward.
  torch::Tensor precomputed_greedy_tokens;
  // Optional verified speculative sample output produced inside Python forward.
  torch::Tensor verified_next_tokens;
  torch::Tensor verified_embeddings;
  torch::Tensor verified_logprobs;
  torch::Tensor verified_top_logprobs;
  torch::Tensor verified_top_tokens;
  // Backend-neutral state emitted for the next MTP draft step.
  MtpTopkStatePtr mtp_topk_state;
  // Actual layout of hidden_states returned by the model forward.
  PcpHiddenLayout hidden_layout;

  ModelOutput() = default;

  // Constructor with only hidden_states (for backward compatibility)
  explicit ModelOutput(const torch::Tensor& hidden_states)
      : hidden_states(hidden_states) {}

  explicit ModelOutput(const torch::Tensor& hidden_states,
                       const torch::Tensor& residual)
      : hidden_states(hidden_states), residual(residual) {}

  // Constructor with optional residual for multi-device compatibility
  explicit ModelOutput(const torch::Tensor& hidden_states,
                       const std::optional<torch::Tensor>& residual)
      : hidden_states(hidden_states) {
    if (residual.has_value()) {
      this->residual = residual.value();
    }
  }

  explicit ModelOutput(
      std::pair<torch::Tensor, torch::Tensor> hidden_states_and_residual)
      : hidden_states(hidden_states_and_residual.first),
        residual(hidden_states_and_residual.second) {}

  ModelOutput(torch::Tensor hidden_states,
              torch::Tensor residual,
              torch::Tensor aux_hidden_states)
      : hidden_states(hidden_states),
        residual(residual),
        aux_hidden_states(aux_hidden_states) {}
};

inline const torch::Tensor& get_hidden_states_for_drafter(
    const ModelOutput& output) {
  return output.aux_hidden_states.defined() ? output.aux_hidden_states
                                            : output.hidden_states;
}
}  // namespace xllm
