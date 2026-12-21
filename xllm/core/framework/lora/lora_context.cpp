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

#include "framework/lora/lora_context.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace xllm {
namespace {

thread_local std::vector<LoRAContextFrame> tls_stack;

}  // namespace

std::shared_ptr<const LoRAGroupPlan> build_lora_group_plan(
    const std::vector<uint64_t>& adapter_ids,
    const std::vector<int32_t>& q_seq_lens,
    int64_t total_tokens,
    const torch::Tensor& like) {
  if (adapter_ids.empty() || adapter_ids.size() != q_seq_lens.size()) {
    return nullptr;
  }
  // Mirror the wrappers' single-adapter fast path: when every sequence uses
  // the same non-zero adapter there is nothing to gather, and building the
  // plan would only add a host->device copy.
  uint64_t sole_aid = 0;
  bool single_adapter = true;
  for (auto id : adapter_ids) {
    if (id == 0) {
      single_adapter = false;
      break;
    }
    if (sole_aid == 0) {
      sole_aid = id;
    } else if (id != sole_aid) {
      single_adapter = false;
      break;
    }
  }
  if (single_adapter) {
    return nullptr;  // includes the all-base batch (sole_aid == 0)
  }

  std::vector<uint64_t> order;
  std::vector<std::vector<int64_t>> per_group;
  int64_t tok_off = 0;
  for (size_t i = 0; i < adapter_ids.size(); ++i) {
    const int32_t len = q_seq_lens[i];
    if (len < 0) return nullptr;
    const uint64_t aid = adapter_ids[i];
    if (aid != 0 && len > 0) {
      size_t slot = 0;
      while (slot < order.size() && order[slot] != aid) ++slot;
      if (slot == order.size()) {
        order.push_back(aid);
        per_group.emplace_back();
      }
      auto& tokens = per_group[slot];
      tokens.reserve(tokens.size() + static_cast<size_t>(len));
      for (int32_t t = 0; t < len; ++t) {
        tokens.push_back(tok_off + t);
      }
    }
    tok_off += len;
  }
  if (order.empty() || tok_off != total_tokens) {
    return nullptr;
  }

  std::vector<int64_t> flat;
  size_t total = 0;
  for (const auto& tokens : per_group) total += tokens.size();
  flat.reserve(total);
  for (const auto& tokens : per_group) {
    flat.insert(flat.end(), tokens.begin(), tokens.end());
  }

  auto plan = std::make_shared<LoRAGroupPlan>();
  plan->total_tokens = total_tokens;
  plan->token_ids =
      torch::tensor(flat, torch::TensorOptions().dtype(torch::kLong))
          .to(like.device());
  int64_t off = 0;
  for (size_t i = 0; i < order.size(); ++i) {
    LoRAGroupPlan::Group group;
    group.adapter_id = order[i];
    const int64_t len = static_cast<int64_t>(per_group[i].size());
    group.token_ids = plan->token_ids.slice(0, off, off + len);
    plan->groups.push_back(std::move(group));
    off += len;
  }
  return plan;
}

void push_lora_context(LoRAContextFrame frame) {
  tls_stack.push_back(std::move(frame));
}

void pop_lora_context() {
  if (!tls_stack.empty()) {
    tls_stack.pop_back();
  }
}

const LoRAContextFrame* current_lora_context() {
  if (tls_stack.empty()) return nullptr;
  return &tls_stack.back();
}

void set_lora_context_layer(int32_t layer_index) {
  if (!tls_stack.empty()) {
    tls_stack.back().layer_index = layer_index;
  }
}

}  // namespace xllm
