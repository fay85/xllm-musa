/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <c10/core/StreamGuard.h>
#include <glog/logging.h>
#include <torch/torch.h>
#include <torch_musa/csrc/core/MUSACachingAllocator.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <tuple>
#include <vector>

#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/layers/musa/deepseek_v41/graph_ring_table.h"
#include "core/layers/musa/deepseek_v41/profile_range.h"
#include "core/platform/cuda/device_capture_lock.h"
#include "core/layers/musa/deepseek_v41/graph_pool_shared.h"
#include "core/platform/musa/musa_graph_handle.h"

namespace xllm::layer {

struct DeepseekV41DraftInputs {
  torch::Tensor tokens;
  torch::Tensor positions;
  torch::Tensor table;
  torch::Tensor previous_context;
  std::vector<torch::Tensor> caches;
};

// Query-only draft forward reads accepted KV but does not commit proposed KV.
// Context projection/writes, logits and Markov bias remain outside the graph.
class DeepseekV41DraftGraph final {
 public:
  using Forward = std::function<torch::Tensor(const DeepseekV41DraftInputs&)>;

  explicit DeepseekV41DraftGraph(
      std::function<void()> communication_capture_boundary = {})
      : communication_capture_boundary_(
            std::move(communication_capture_boundary)) {}

  static int64_t bucket_table_cols(int64_t raw_cols) {
    if (raw_cols <= 4) return 4;
    if (raw_cols <= 32) return 32;
    if (raw_cols <= 168) return 168;
    if (raw_cols <= 264) return 264;
    if (raw_cols <= 322) return 322;
    // Wave 6D-2: Clamp >41K table_cols to match DecodeGraph long buckets
    // (65536->512, 114688->896, 163840->1280) instead of 64-col steps.
    if (raw_cols <= 512) return 512;
    if (raw_cols <= 896) return 896;
    if (raw_cols <= 1280) return 1280;
    return ((raw_cols + 127) / 128) * 128;
  }

  bool has_captured(const torch::Tensor& tokens,
                    const torch::Tensor& table) const {
    const Key key{table.size(0), tokens.numel(), bucket_table_cols(table.size(1)), 0};
    const auto it = entries_.find(key);
    return it != entries_.end() && it->second->graph != nullptr;
  }

  torch::Tensor run_dp_lockstep(const torch::Tensor& tokens,
                                const torch::Tensor& positions,
                                const std::vector<torch::Tensor>& caches,
                                const torch::Tensor& table,
                                const std::vector<int64_t>& previous_contexts,
                                bool any_needs_capture,
                                const Forward& forward) {
    Entry& entry =
        prepare_entry(tokens, positions, caches, table, previous_contexts);
    if (any_needs_capture) {
      capture(entry, forward, /*keep_existing=*/entry.graph != nullptr);
    }
    CHECK(entry.graph != nullptr);
    const DeepseekV41ProfileRange range("V41/DSpark/full_draft_graph_replay");
    entry.graph->replay();
    return entry.output;
  }

  torch::Tensor run_dp_lockstep(const torch::Tensor& tokens,
                                const torch::Tensor& positions,
                                const std::vector<torch::Tensor>& caches,
                                const torch::Tensor& table,
                                int64_t previous_context,
                                bool any_needs_capture,
                                const Forward& forward) {
    return run_dp_lockstep(tokens,
                           positions,
                           caches,
                           table,
                           std::vector<int64_t>{previous_context},
                           any_needs_capture,
                           forward);
  }

  torch::Tensor run(const torch::Tensor& tokens,
                    const torch::Tensor& positions,
                    const std::vector<torch::Tensor>& caches,
                    const torch::Tensor& table,
                    const std::vector<int64_t>& previous_contexts,
                    bool replay_graph,
                    const Forward& forward,
                    int64_t variant = 0) {
    Entry& entry =
        prepare_entry(tokens, positions, caches, table, previous_contexts, variant);
    if (!replay_graph) {
      return forward(entry.input);
    }
    if (!entry.graph) {
      capture(entry, forward);
    }
    const DeepseekV41ProfileRange range("V41/DSpark/full_draft_graph_replay");
    entry.graph->replay();
    return entry.output;
  }

  torch::Tensor run(const torch::Tensor& tokens,
                    const torch::Tensor& positions,
                    const std::vector<torch::Tensor>& caches,
                    const torch::Tensor& table,
                    int64_t previous_context,
                    bool replay_graph,
                    const Forward& forward) {
    return run(tokens,
               positions,
               caches,
               table,
               std::vector<int64_t>{previous_context},
               replay_graph,
               forward);
  }

 private:
  struct Entry {
    DeepseekV41DraftInputs input;
    torch::Tensor output;
    std::unique_ptr<MusaGraphHandle> graph;
    uint64_t last_used = 0;
  };
  // {num_reqs, total_tokens, bucketed_table_cols}
  using Key = std::tuple<int64_t, int64_t, int64_t, int64_t>;

  Entry& prepare_entry(const torch::Tensor& tokens,
                       const torch::Tensor& positions,
                       const std::vector<torch::Tensor>& caches,
                       const torch::Tensor& table,
                       const std::vector<int64_t>& previous_contexts,
                       int64_t variant = 0) {
    const int64_t num_reqs = static_cast<int64_t>(previous_contexts.size());
    CHECK_GT(num_reqs, 0);
    CHECK_GT(tokens.numel(), 0);
    CHECK_LE(tokens.numel(), 384);
    CHECK_EQ(tokens.numel() % num_reqs, 0);
    CHECK_LE(tokens.numel() / num_reqs, 16);  // W8X_DRAFT_GRAPH_Q16
    CHECK_EQ(positions.numel(), tokens.numel());
    CHECK_EQ(caches.size(), 3);
    CHECK_EQ(table.dim(), 2);
    CHECK_EQ(table.size(0), num_reqs);
    for (int64_t c : previous_contexts) {
      CHECK_GE(c, 0);
    }
    const int64_t bucket_cols = bucket_table_cols(table.size(1));
    const Key key{num_reqs, tokens.numel(), bucket_cols, variant};
    auto it = entries_.find(key);
    if (it == entries_.end()) {
      auto entry = std::make_unique<Entry>();
      entry->input.tokens =
          torch::empty({tokens.numel()}, tokens.options().dtype(torch::kInt64));
      entry->input.positions = torch::empty(
          {positions.numel()}, positions.options().dtype(torch::kInt64));
      entry->input.table = torch::empty({num_reqs, bucket_cols}, table.options());
      entry->input.previous_context =
          torch::empty({num_reqs}, tokens.options().dtype(torch::kInt64));
      entry->input.caches = caches;
      it = entries_.emplace(key, std::move(entry)).first;
    }
    Entry& entry = *it->second;
    entry.last_used = ++use_counter_;
    CHECK_EQ(entry.input.tokens.device(), tokens.device());
    CHECK(tokens.scalar_type() == torch::kInt32 ||
          tokens.scalar_type() == torch::kInt64);
    CHECK(positions.scalar_type() == torch::kInt32 ||
          positions.scalar_type() == torch::kInt64);
    CHECK_EQ(entry.input.table.scalar_type(), table.scalar_type());
    for (size_t index = 0; index < caches.size(); ++index) {
      CHECK_EQ(entry.input.caches[index].data_ptr(), caches[index].data_ptr());
      CHECK_EQ(entry.input.caches[index].sizes(), caches[index].sizes());
      CHECK_EQ(entry.input.caches[index].strides(), caches[index].strides());
    }
    if (!kernel::musa::v13_w4_draft_graph_update_inputs(
            entry.input.tokens, tokens,
            entry.input.positions, positions,
            entry.input.table, table,
            entry.input.previous_context, previous_contexts)) {
      entry.input.tokens.copy_(tokens);
      entry.input.positions.copy_(positions);
      deepseek_v41_copy_graph_ring_table(entry.input.table, table);
      if (num_reqs == 1) {
        entry.input.previous_context.fill_(previous_contexts[0]);
      } else if (num_reqs <= 64) {
        // W6A: 8-slot pinned ring buffer for async H2D (eliminates per-step blocking sync at B=2/4!)
        struct PrevCtxPinRing {
          torch::Tensor slots[8];
          uint32_t seq = 0;
        };
        thread_local PrevCtxPinRing ring;
        auto& pin = ring.slots[(ring.seq++) & 7u];
        if (!pin.defined()) {
          pin = torch::empty({64},
                             torch::TensorOptions()
                                 .dtype(torch::kInt64)
                                 .device(torch::kCPU)
                                 .pinned_memory(true));
        }
        std::memcpy(pin.data_ptr<int64_t>(), previous_contexts.data(),
                    static_cast<size_t>(num_reqs) * sizeof(int64_t));
        entry.input.previous_context.copy_(pin.narrow(0, 0, num_reqs), /*non_blocking=*/true);
      } else {
        entry.input.previous_context.copy_(
            torch::tensor(previous_contexts, torch::kInt64), /*non_blocking=*/false);
      }
    }
    return entry;
  }

  void capture(Entry& entry,
               const Forward& forward,
               bool keep_existing = false) {
    const DeepseekV41ProfileRange range("V41/DSpark/full_draft_graph_capture");
    const int32_t device_index = entry.input.tokens.get_device();
    std::unique_lock<std::shared_mutex> lock(
        cuda::DeviceCaptureLock::get_instance().get_write_lock(device_index));
    const auto original = c10::musa::getCurrentMUSAStream(device_index);
    if (!capture_stream_.has_value()) {
      capture_stream_ = shared_dsv41_graph_capture_stream(device_index);
    }
    const auto& capture_stream = capture_stream_.value();
    original.synchronize();
    capture_stream.synchronize();
    if (!keep_existing) {
      evict_lru_before_capture(&entry);
    }
    c10::musa::MUSACachingAllocator::emptyCache();
    {
      c10::StreamGuard guard(capture_stream.unwrap());
      torch::Tensor warmup_output;
      for (int32_t iteration = 0; iteration < 2; ++iteration) {
        warmup_output = forward(entry.input);
        capture_stream.synchronize();
      }
      torch::Tensor static_output = torch::empty_like(warmup_output);
      warmup_output = torch::Tensor();
      // W6T0_DRAFT_CAPTURE_BARRIER: align all ranks before/after MUSA graph capture.
      if (communication_capture_boundary_) {
        communication_capture_boundary_();
      }
      if (!pool_.has_value()) {
        pool_ = shared_dsv41_graph_pool_handle(device_index);
      }
      auto captured_graph = std::make_unique<MusaGraphHandle>();
      captured_graph->capture_begin(pool_.value(),
                                    musaStreamCaptureModeThreadLocal);
      {
        torch::Tensor captured_output = forward(entry.input);
        static_output.copy_(captured_output);
      }
      captured_graph->capture_end();
      capture_stream.synchronize();
      if (communication_capture_boundary_) {
        communication_capture_boundary_();
      }
      finalize_musa_custom_allreduce_graphs();
      if (!keep_existing) {
        entry.graph = std::move(captured_graph);
        entry.output = std::move(static_output);
      } else {
        static_output = torch::Tensor();
        captured_graph->reset();
        captured_graph.reset();
      }
      capture_stream.synchronize();
    }
    if (!keep_existing) {
      LOG(INFO) << "Native V4.1 read-only draft Graph captured, rows="
                << entry.input.tokens.numel()
                << "; context writes and vocabulary/Markov heads outside";
    }
  }

  std::function<void()> communication_capture_boundary_;
  std::optional<c10::musa::MUSAStream> capture_stream_;
  void evict_lru_before_capture(const Entry* keep_entry) {
    static const int64_t max_entries = []() {
      const char* e = std::getenv("XLLM_DSV41_DRAFT_GRAPH_MAX_ENTRIES");
      return (e && e[0]) ? std::strtoll(e, nullptr, 10) : int64_t{128};
    }();
    if (max_entries <= 0) {
      return;
    }
    auto count_captured = [&]() -> int64_t {
      int64_t n = 0;
      for (const auto& kv : entries_) {
        if (kv.second && kv.second->graph != nullptr) {
          ++n;
        }
      }
      return n;
    };
    while (count_captured() >= max_entries) {
      auto victim = entries_.end();
      for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (!it->second || it->second.get() == keep_entry ||
            it->second->graph == nullptr) {
          continue;
        }
        if (victim == entries_.end() ||
            it->second->last_used < victim->second->last_used) {
          victim = it;
        }
      }
      if (victim == entries_.end()) {
        break;
      }
      const Key vkey = victim->first;
      victim->second->graph->reset();
      entries_.erase(victim);
      LOG(INFO) << "V41_DRAFT_GRAPH_LRU_EVICT reqs=" << std::get<0>(vkey)
                << " rows=" << std::get<1>(vkey)
                << " cols=" << std::get<2>(vkey)
                << " remaining=" << count_captured();
    }
  }

  std::optional<c10::musa::MempoolId_t> pool_;
  uint64_t use_counter_ = 0;
  std::map<Key, std::unique_ptr<Entry>> entries_;
};

}  // namespace xllm::layer
