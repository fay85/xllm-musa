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

#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/framework/model/model_input_params.h"
#include "core/framework/sampling/qwen4_tool_grammar.h"
#include "core/framework/tokenizer/tokenizer.h"

namespace xllm {

// Rank-local K=2 state. Only the last *accepted* prefix outlives a step.
// Draft branches may be rejected, so never publish them as the new cursor.
class Qwen4ToolBatch {
  using Grammar = Qwen4ToolGrammar;
  struct Cursor {
    Grammar grammar;
    int32_t length = 0;
    int32_t slot = -1;
    std::string request_id;
    std::string names;
  };
  std::shared_ptr<const Grammar::Vocabulary> vocab_bytes_;
  std::unordered_map<std::string, Grammar> cache_;
  // Sibling sequences share a request ID but have distinct live slots.
  std::unordered_map<int32_t, Cursor> committed_;
  std::vector<Cursor> start_;
  std::vector<Grammar> rows_;
  int64_t vocab_ = 0;
  size_t calls_ = 0;
  size_t constrained_ = 0;
  size_t overlap_ = 0;

  Grammar grammar(const std::string& names, Tokenizer& tokenizer) {
    auto it = cache_.find(names);
    if (it != cache_.end()) return it->second;
    const auto obj = nlohmann::json::parse(names);
    Grammar::Tools tools;
    for (auto item = obj.begin(); item != obj.end(); ++item) {
      tools.emplace_back(item.key(), item->get<std::vector<std::string>>());
    }
    if (!vocab_bytes_) {
      std::vector<std::string> pieces(tokenizer.vocab_size());
      for (size_t i = 0; i < pieces.size(); ++i)
        pieces[i] = tokenizer.decode_token(i);
      vocab_bytes_ = std::make_shared<Grammar::Vocabulary>(std::move(pieces));
    }
    Grammar g(
        tools,
        [&](const std::string& tag) {
          std::vector<int32_t> ids;
          tokenizer.encode(tag, &ids, /*add_special_tokens=*/false);
          return ids;
        },
        vocab_bytes_);
    if (cache_.size() >= 64) cache_.clear();
    cache_.emplace(names, g);
    return g;
  }

 public:
  void begin(const ModelEmbeddingInput& e,
             Tokenizer& tokenizer,
             int64_t vocab) {
    vocab_ = vocab;
    const auto n = e.request_ids.size();
    CHECK_EQ(e.qwen4_tool_names.size(), n);
    CHECK_EQ(e.qwen4_tool_suffix_ids.size(), n);
    CHECK_EQ(e.qwen4_committed_lengths.size(), n);
    CHECK_EQ(e.embedding_ids.size(), n);
    start_.clear();
    start_.resize(n);
    rows_.clear();
    rows_.resize(n * 3);
    for (size_t i = 0; i < n; ++i) {
      const auto& names = e.qwen4_tool_names[i];
      if (names.empty()) continue;
      auto& c = start_[i];
      const auto it = committed_.find(e.embedding_ids[i]);
      const auto length = e.qwen4_committed_lengths[i];
      // During schedule overlap the host is one target result behind. Use
      // that result only if its request, slot, declaration and length agree.
      if (it != committed_.end() && it->second.request_id == e.request_ids[i] &&
          it->second.names == names && it->second.length >= length &&
          it->second.length <= length + 3) {
        c = it->second;
        overlap_ += (c.length > length);
      } else {
        c.length = length;
        c.slot = e.embedding_ids[i];
        c.request_id = e.request_ids[i];
        c.names = names;
        c.grammar = grammar(names, tokenizer);
        for (auto token : e.qwen4_tool_suffix_ids[i]) {
          if (!c.grammar.accept_token(token)) {
            LOG_FIRST_N(ERROR, 4) << "[QWEN4_TOOL] invalid committed suffix";
            break;
          }
        }
      }
      rows_[i * 3] = c.grammar;
    }
    committed_.clear();
    ++calls_;
    if (calls_ == 1 || calls_ % 512 == 0) {
      LOG(INFO) << "[QWEN4_TOOL] batches=" << calls_
                << " constrained=" << constrained_ << " overlap=" << overlap_
                << " vocab=" << vocab_;
    }
  }

  // The pinned D2H buffer is synchronized by flush_pending_target_context.
  void commit(const std::vector<std::string>& ids, const torch::Tensor& host) {
    if (start_.empty()) return;
    CHECK_EQ(ids.size(), start_.size());
    const auto tokens = host.to(torch::kLong).contiguous();
    const int64_t* data = tokens.const_data_ptr<int64_t>();
    CHECK_EQ(tokens.numel(), static_cast<int64_t>(ids.size() * 3));
    for (size_t i = 0; i < ids.size(); ++i) {
      auto& c = start_[i];
      if (c.names.empty()) continue;
      for (size_t j = 0; j < 3; ++j) {
        const auto token = data[i * 3 + j];
        if (token < 0) break;
        if (!c.grammar.accept_token(static_cast<int32_t>(token))) {
          LOG_FIRST_N(ERROR, 4)
              << "[QWEN4_TOOL] invalid accepted token step=" << j;
          break;
        }
        ++c.length;
      }
      if (c.request_id == ids[i]) committed_.emplace(c.slot, std::move(c));
    }
    start_.clear();
  }

  // Return the same packed int32 format the JSON sampler consumes. Ordinary
  // rows retain all bits. Target row 3*i+j sees exactly j speculative tokens.
  torch::Tensor mask(int step, const torch::Device& device) {
    const bool target = step == 2;
    const int64_t n = target ? rows_.size() : rows_.size() / 3;
    const int64_t words = (vocab_ + 31) / 32;
    torch::Tensor host;
    for (int64_t i = 0; i < n; ++i) {
      const auto& g = rows_[target ? i : 3 * i + step];
      if (!g.active()) continue;
      if (!host.defined()) {
        host = torch::full({n, words},
                           -1,
                           torch::TensorOptions()
                               .device(torch::kCPU)
                               .dtype(torch::kInt)
                               .pinned_memory(true));
      }
      auto* w =
          reinterpret_cast<uint32_t*>(host.data_ptr<int32_t>() + i * words);
      const auto allowed = g.allowed_tokens();
      if (!allowed.empty()) {
        std::fill_n(w, words, 0u);
        for (int32_t id : allowed)
          if (id >= 0 && id < vocab_) w[id / 32] |= 1u << (id % 32);
      } else {
        for (int32_t id : g.blocked_tokens())
          if (id >= 0 && id < vocab_) w[id / 32] &= ~(1u << (id % 32));
      }
      ++constrained_;
    }
    if (!host.defined()) return {};
    LOG_FIRST_N(INFO, 9) << "[QWEN4_TOOL_MASK] step=" << step << " rows=" << n
                         << " words=" << words;
    return host.to(device, /*non_blocking=*/true);
  }

  // JSON-only rows and tool rows can share a batch. Keep both masks
  // without changing the positions of unconstrained rows.
  static torch::Tensor combine(const torch::Tensor& base,
                               const torch::Tensor& tools) {
    if (!tools.defined()) return base;
    if (!base.defined()) return tools;
    return torch::bitwise_and(base, tools);
  }

  void advance(int step, torch::Tensor& proposals) {
    auto cpu = proposals.flatten().to(torch::kCPU, torch::kLong).contiguous();
    CHECK_EQ(cpu.numel() * 3, static_cast<int64_t>(rows_.size()));
    const int64_t* p = cpu.const_data_ptr<int64_t>();
    for (int64_t i = 0; i < cpu.numel(); ++i) {
      const auto& before = rows_[i * 3 + step];
      auto& after = rows_[i * 3 + step + 1];
      after = before;
      if (!after.accept_token(static_cast<int32_t>(p[i]))) {
        // A compact draft head can omit an allowed rare name token. A
        // deterministic draft is a point mass. Choose a legal continuation
        // in that case and let the full target distribution verify it.
        const auto valid = before.allowed_tokens();
        if (valid.empty()) {
          LOG_FIRST_N(ERROR, 4) << "[QWEN4_TOOL] invalid draft value";
          continue;
        }
        proposals.view({-1}).select(0, i).fill_(valid.front());
        after.accept_token(valid.front());
        LOG_FIRST_N(INFO, 4) << "[QWEN4_TOOL] compact draft missing token";
      }
    }
  }
};
}  // namespace xllm
