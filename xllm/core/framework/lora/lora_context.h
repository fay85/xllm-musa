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

// Thread-local context propagating per-forward LoRA routing info from the
// model forward loop down into individual Linear wrappers. The Linear
// wrappers themselves have a fixed forward(input) signature that can't be
// extended without breaking base-class ABI, so we thread the info through
// TLS instead.
//
// Contract:
//   * LlmModelImplBase::forward pushes a Frame at the top of each forward,
//     with adapter_ids (per-seq) and q_seq_lens_vec (per-seq).
//   * Inside the layer for-loop, it updates Frame::layer_index each
//     iteration.
//   * LoRA*ParallelLinearImpl::forward reads the current Frame and, if
//     any adapter_id is non-zero, pulls the corresponding per-layer
//     per-proj (A,B,scaling) from LoRARuntime and applies the delta.
//
// Frames stack (a batch can call into a submodule that itself launches
// more forwards, though in practice we're always one deep). LoRAScope
// RAII pushes/pops.

#pragma once

#include <glog/logging.h>
#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/framework/lora/lora_runtime.h"

namespace xllm {

// Per-forward token grouping used by the LoRA wrappers to run one
// shrink/expand per adapter instead of one pair of matmuls per sequence.
// Built once by the model forward (a single host->device copy) and shared by
// every LoRA wrapper in that forward.
struct LoRAGroupPlan {
  struct Group {
    uint64_t adapter_id = 0;
    torch::Tensor token_ids;  // int64 [len] on the batch device
  };

  // Flat backing storage; each Group::token_ids is a view into it.
  torch::Tensor token_ids;
  std::vector<Group> groups;
  int64_t total_tokens = 0;
};

// Build the plan for this forward. Returns nullptr when grouping cannot help:
// no adapter participates, every sequence uses the same single adapter (the
// wrappers' single-adapter fast path already avoids a gather), or the
// sequence lengths do not describe the batch.
std::shared_ptr<const LoRAGroupPlan> build_lora_group_plan(
    const std::vector<uint64_t>& adapter_ids,
    const std::vector<int32_t>& q_seq_lens,
    int64_t total_tokens,
    const torch::Tensor& like);

struct LoRAContextFrame {
  // Per-sequence adapter routing. Empty when the batch is pure-base or
  // when LoRA is disabled globally.
  const std::vector<uint64_t>* adapter_ids = nullptr;

  // Per-sequence lengths, index-aligned with adapter_ids. Used to slice
  // the [num_tokens, hidden] hidden state into per-seq chunks.
  const std::vector<int32_t>* q_seq_lens_vec = nullptr;

  // Per-token adapter id, device-side int64 [total_tokens].
  // Prepared by ModelInputParams::to(device) at batch-build time by
  // expanding adapter_ids according to q_seq_lens_vec. Pointer is valid
  // for the duration of the forward pass. nullptr or undefined() when the
  // batch is pure-base (all adapter_ids == 0) or LoRA is disabled -
  // consumers treat that as the fast path and skip delta entirely.
  //
  // Consumers (fused_moe.cpp, LoRA wrappers) may safely combine this with
  // per_layer combine_idx / cu_seq_lens to derive per-expanded-row adapter
  // labels via index_select - all device-side, no CPU->NPU copy in the
  // forward loop (CANN 8.5 + torch_npu 2.7.1 forbid that).
  const torch::Tensor* adapter_ids_per_token = nullptr;

  // Immutable weight snapshot loaded once per forward. Holding it here keeps
  // every adapter's refcounted tensors alive for the whole forward, so the
  // wrappers can use pointer lookups without copying ProjDelta on every call.
  std::shared_ptr<const LoRARuntime::StoreSnapshot> snapshot;

  // Per-forward adapter->token grouping. Null when the single-adapter fast
  // path applies (or no adapter participates); the wrappers then keep their
  // existing per-seq loop.
  std::shared_ptr<const LoRAGroupPlan> group_plan;

  // Which decoder layer the forward is currently in (0-indexed). Updated
  // by the model's layer loop each iteration. LoRA wrapper uses this to
  // pull the right per-layer weight from LoRARuntime.
  int32_t layer_index = -1;

  // Which architectural family this model is. For Qwen3 (and Qwen2/
  // oxygen) the PEFT canonical form is "layers.{L}.self_attn.q_proj",
  // "layers.{L}.mlp.gate_proj", etc. Other archs may vary; the wrapper
  // uses this + a proj-name hint to compose the LoRARuntime lookup key.
  std::string arch = "qwen3";
};

// Pointer lookup against the frame's snapshot. The returned pointer is valid
// for the lifetime of the frame (the frame owns the snapshot shared_ptr).
inline const LoRARuntime::ProjDelta*
find_lora_delta(const LoRAContextFrame* ctx, uint64_t int_id, ProjId proj) {
  if (ctx == nullptr || ctx->snapshot == nullptr) {
    return nullptr;
  }
  return LoRARuntime::find_per_proj_delta(
      *ctx->snapshot, int_id, ctx->layer_index, proj);
}

// Push a new frame. Returns a token used to pop it.
void push_lora_context(LoRAContextFrame frame);

// Pop the top frame. Must match the last push (LIFO).
void pop_lora_context();

// Read the top frame. Returns nullptr if the stack is empty.
const LoRAContextFrame* current_lora_context();

// RAII helper for push/pop.
class LoRAScope {
 public:
  explicit LoRAScope(LoRAContextFrame frame) {
    // A frame that routes to adapters must carry the per-sequence lengths:
    // every wrapper slices the flattened [num_tokens, hidden] activation by
    // q_seq_lens before looking up a delta. A missing or misaligned vector
    // makes every wrapper silently return the base output, so fail loudly at
    // the only place that can validate the invariant.
    if (frame.adapter_ids != nullptr && !frame.adapter_ids->empty()) {
      CHECK(frame.q_seq_lens_vec != nullptr)
          << "LoRAContextFrame has adapter_ids but no q_seq_lens_vec; "
             "every LoRA wrapper would silently skip the delta.";
      CHECK_EQ(frame.adapter_ids->size(), frame.q_seq_lens_vec->size())
          << "LoRAContextFrame adapter_ids/q_seq_lens size mismatch";
    }
    if (frame.q_seq_lens_vec != nullptr && frame.adapter_ids == nullptr) {
      CHECK(frame.q_seq_lens_vec->empty())
          << "LoRAContextFrame has q_seq_lens_vec but no adapter_ids; "
             "this frame cannot route any adapter.";
    }
    push_lora_context(std::move(frame));
  }
  ~LoRAScope() { pop_lora_context(); }
  LoRAScope(const LoRAScope&) = delete;
  LoRAScope& operator=(const LoRAScope&) = delete;
};

// Update the layer_index on the top frame in-place. Cheaper than a full
// push/pop and matches how the layer loop iterates. No-op if the stack
// is empty.
void set_lora_context_layer(int32_t layer_index);

}  // namespace xllm
