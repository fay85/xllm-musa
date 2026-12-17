/* Copyright 2026 The xLLM Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
http://www.apache.org/licenses/LICENSE-2.0 Unless required by applicable law or
agreed to in writing, software is distributed under the License on an "AS IS"
BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
==============================================================================*/
#pragma once

#include <c10/core/StreamGuard.h>
#include <glog/logging.h>
#include <torch/torch.h>
#include <torch_musa/csrc/core/MUSACachingAllocator.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <tuple>
#include <utility>
#include <vector>

#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/layers/musa/deepseek_v41/attention.h"
#include "core/layers/musa/deepseek_v41/decode_capacity.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/layers/musa/deepseek_v41/graph_ring_table.h"
#include "core/layers/musa/deepseek_v41/state_checkpoint.h"
#include "core/platform/cuda/device_capture_lock.h"
#include "core/layers/musa/deepseek_v41/graph_pool_shared.h"
#include "core/platform/musa/musa_graph_handle.h"

namespace xllm::layer {

struct DeepseekV41DecodeInputs {
  torch::Tensor tokens;
  torch::Tensor positions;
  std::vector<DeepseekV41AttentionCache> caches;
  torch::Tensor swa_table;
  torch::Tensor ratio1_table;
  torch::Tensor ratio2_table;
  int64_t context_length = 0;
  std::vector<std::optional<torch::Tensor>> engram_rows;
  std::optional<torch::Tensor> engram_mask;
  std::optional<torch::Tensor> prepared_embedding;
  std::vector<int64_t> context_lengths;
  // Optional DP8-unified capacity bucket override (preserves actual local
  // context_length / context_lengths so idle-padded ranks never read past block 0).
  int64_t capacity_override = 0;
};

// C1 target decoder only. Engram hashing/lookup and the vocabulary head stay
// outside this graph. No request-private GPU cache copy is used for inference.
// Warmup/capture writes are explicitly rolled back before the one real replay.
class DeepseekV41DecodeGraph final {
 public:
  using Forward =
      std::function<torch::Tensor(const DeepseekV41DecodeInputs&, int64_t)>;
  using ForwardGreedy = std::function<
      std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>(
          const DeepseekV41DecodeInputs&, int64_t)>;

  explicit DeepseekV41DecodeGraph(
      std::vector<int64_t> ratios,
      std::function<void()> communication_capture_boundary = {},
      bool enable_3072_bucket = false,
      bool enable_21504_bucket = false,
      bool enable_41216_bucket = false,
      bool enable_long_buckets = false)
      : communication_capture_boundary_(
            std::move(communication_capture_boundary)),
        ratios_(std::move(ratios)),
        enable_3072_bucket_(enable_3072_bucket),
        enable_21504_bucket_(enable_21504_bucket),
        enable_41216_bucket_(enable_41216_bucket),
        enable_long_buckets_(enable_long_buckets),
        skip_33k_micro_([]() {
          const char* e = std::getenv("XLLM_DSV41_SKIP_33K_MICRO_BUCKETS");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }()) {}

  int64_t capacity_for(int64_t length) const {
    return deepseek_v41_decode_capacity(length,
                                        enable_3072_bucket_,
                                        enable_21504_bucket_,
                                        enable_41216_bucket_,
                                        enable_long_buckets_,
                                        skip_33k_micro_);
  }

  bool supports_length(int64_t length) const {
    return capacity_for(length) > 0;
  }

  int64_t resolve_capacity(const DeepseekV41DecodeInputs& input) const {
    if (input.capacity_override > 0) {
      CHECK_GE(input.capacity_override, input.context_length);
      return input.capacity_override;
    }
    return deepseek_v41_decode_capacity(input.context_length,
                                        enable_3072_bucket_,
                                        enable_21504_bucket_,
                                        enable_41216_bucket_,
                                        enable_long_buckets_,
                                        skip_33k_micro_);
  }

  bool has_captured(const DeepseekV41DecodeInputs& input) const {
    if (!supports_length(input.context_length) || input.caches.empty()) {
      return false;
    }
    const int64_t capacity = resolve_capacity(input);
    if (capacity <= 0) {
      return false;
    }
    const Key key = make_key(input, capacity);
    const auto it = entries_.find(key);
    return it != entries_.end() && it->second->graph != nullptr;
  }

  // Under DP8-Attn + EP8-MoE, MCCL requires all DP ranks to enter graph capture
  // simultaneously. When any rank misses its bucket cache, every rank runs the
  // same 2 warmup passes + 1 capture pass (already-captured ranks capture into
  // a temporary handle that is discarded) before all ranks replay in lockstep.
  torch::Tensor run_dp_lockstep(const DeepseekV41DecodeInputs& input,
                                bool any_needs_capture,
                                const Forward& forward) {
    const int64_t num_reqs = effective_num_reqs(input);
    CHECK_GE(input.tokens.numel(), 1);
    CHECK_LE(input.tokens.numel(), 384);
    CHECK_EQ(input.tokens.numel() % num_reqs, 0);
    CHECK_LE(input.tokens.numel() / num_reqs, 16);  // W8X_DECODE_GRAPH_Q16
    CHECK_EQ(input.positions.numel(), input.tokens.numel());
    CHECK_GT(input.context_length, 0);
    CHECK(supports_length(input.context_length));
    CHECK_EQ(input.caches.size(), ratios_.size());
    const int64_t capacity = resolve_capacity(input);
    CHECK(!input.caches.empty());
    const Key key = make_key(input, capacity);
    auto it = entries_.find(key);
    if (it == entries_.end()) {
      auto entry = std::make_unique<Entry>();
      entry->input = allocate(input, capacity);
      it = entries_.emplace(key, std::move(entry)).first;
    }
    Entry& entry = *it->second;
    entry.last_used = ++use_counter_;
    update(entry.input, input);
    if (any_needs_capture) {
      capture(entry, capacity, forward, /*keep_existing=*/entry.graph != nullptr);
    }
    CHECK(entry.graph != nullptr);
    const DeepseekV41ProfileRange range("V41/full_decode_graph_replay");
    entry.graph->replay();
    return entry.output;
  }

  torch::Tensor run(const DeepseekV41DecodeInputs& input,
                    bool replay_graph,
                    const Forward& forward) {
    const int64_t num_reqs = effective_num_reqs(input);
    CHECK_GE(input.tokens.numel(), 1);
    CHECK_LE(input.tokens.numel(), 384);
    CHECK_EQ(input.tokens.numel() % num_reqs, 0);
    CHECK_LE(input.tokens.numel() / num_reqs, 16);  // W8X_DECODE_GRAPH_Q16
    CHECK_EQ(input.positions.numel(), input.tokens.numel());
    CHECK_GT(input.context_length, 0);
    CHECK(supports_length(input.context_length));
    CHECK_EQ(input.caches.size(), ratios_.size());
    const int64_t capacity = resolve_capacity(input);
    CHECK(!input.caches.empty());
    const Key key = make_key(input, capacity);
    auto it = entries_.find(key);
    if (it == entries_.end()) {
      auto entry = std::make_unique<Entry>();
      entry->input = allocate(input, capacity);
      it = entries_.emplace(key, std::move(entry)).first;
    }
    Entry& entry = *it->second;
    entry.last_used = ++use_counter_;
    update(entry.input, input);
    if (!replay_graph) {
      return forward(entry.input, capacity);
    }
    if (!entry.graph) {
      capture(entry, capacity, forward);
    }
    const DeepseekV41ProfileRange range("V41/full_decode_graph_replay");
    entry.graph->replay();
    return entry.output;
  }

  const torch::Tensor& skip_greedy_flag() const { return skip_greedy_flag_; }

  void ensure_skip_greedy_flag(const torch::Device& dev) {
    if (!skip_greedy_flag_.defined()) {
      skip_greedy_flag_ = torch::zeros(
          {1}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
      last_skip_greedy_ = 0;
    }
  }

  void set_skip_greedy_flag(bool skip, bool sync = false) {
    const int32_t val = skip ? 1 : 0;
    if (!sync && last_skip_greedy_ == val) {
      return;
    }
    auto& pin = skip_pin_ring_[(skip_pin_seq_++) & 7u];
    if (!pin.defined()) {
      pin = torch::empty(
          {1},
          torch::TensorOptions()
              .dtype(torch::kInt32)
              .device(torch::kCPU)
              .pinned_memory(true));
    }
    pin.data_ptr<int32_t>()[0] = val;
    skip_greedy_flag_.copy_(pin, /*non_blocking=*/!sync);
    last_skip_greedy_ = val;
  }

  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> run_with_greedy(
      const DeepseekV41DecodeInputs& input,
      bool replay_graph,
      const ForwardGreedy& forward,
      bool skip_greedy = false) {
    const int64_t num_reqs = effective_num_reqs(input);
    CHECK_GE(input.tokens.numel(), 1);
    CHECK_LE(input.tokens.numel(), 384);
    CHECK_EQ(input.tokens.numel() % num_reqs, 0);
    CHECK_LE(input.tokens.numel() / num_reqs, 16);  // W8X_DECODE_GRAPH_Q16
    CHECK_EQ(input.positions.numel(), input.tokens.numel());
    CHECK_GT(input.context_length, 0);
    CHECK(supports_length(input.context_length));
    CHECK_EQ(input.caches.size(), ratios_.size());
    const int64_t capacity = resolve_capacity(input);
    CHECK(!input.caches.empty());
    const Key key = make_key(input, capacity, /*with_greedy=*/true);
    auto it = entries_.find(key);
    if (it == entries_.end()) {
      auto entry = std::make_unique<Entry>();
      entry->input = allocate(input, capacity);
      it = entries_.emplace(key, std::move(entry)).first;
    }
    Entry& entry = *it->second;
    entry.last_used = ++use_counter_;
    ensure_skip_greedy_flag(input.tokens.device());
    update(entry.input, input);
    if (!replay_graph) {
      set_skip_greedy_flag(skip_greedy, /*sync=*/false);
      return forward(entry.input, capacity);
    }
    if (!entry.graph) {
      set_skip_greedy_flag(false, /*sync=*/true);
      capture_greedy(entry, capacity, forward);
    }
    set_skip_greedy_flag(skip_greedy, /*sync=*/false);
    const DeepseekV41ProfileRange range("V41/full_decode_graph_replay");
    entry.graph->replay();
    return {entry.output, entry.greedy_output, entry.local_logits_output};
  }

 private:
  struct Entry {
    DeepseekV41DecodeInputs input;
    torch::Tensor output;
    torch::Tensor greedy_output;
    // Lightweight view into shared_local_logits_ (zero per-entry VRAM bloat).
    torch::Tensor local_logits_output;
    // Destroy graph before its referenced inputs/output.
    std::unique_ptr<MusaGraphHandle> graph;
    uint64_t last_used = 0;
  };
  // {num_reqs, total_tokens, capacity, parity_key, swa_columns, with_greedy}
  using Key = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;

  static int64_t effective_num_reqs(const DeepseekV41DecodeInputs& input) {
    return input.context_lengths.empty()
               ? 1
               : static_cast<int64_t>(input.context_lengths.size());
  }

  static Key make_key(const DeepseekV41DecodeInputs& input, int64_t capacity,
                      bool with_greedy = false) {
    const int64_t num_reqs = effective_num_reqs(input);
    const int64_t total_tokens = input.tokens.numel();
    const int64_t per_req_q = total_tokens / num_reqs;
    const int64_t swa_block_size = input.caches.front().swa.size(1);
    CHECK_GT(swa_block_size, 0);
    const int64_t swa_cap = std::max<int64_t>(capacity, 512);
    const int64_t swa_columns = (swa_cap + swa_block_size - 1) / swa_block_size;
    // For even per_req_q (e.g. q=6 DSPARK verify), pair_pool groups = q/2
    // regardless of begin parity, avoiding 2^B parity bucket explosion.
    int64_t parity_key = 0;
    if (per_req_q % 2 != 0) {
      if (input.context_lengths.empty()) {
        parity_key = (input.context_length - per_req_q) & 1;
      } else {
        for (int64_t r = 0; r < num_reqs; ++r) {
          parity_key |= ((input.context_lengths[r] - per_req_q) & 1) << r;
        }
      }
    }
    return Key{num_reqs, total_tokens, capacity, parity_key, swa_columns, with_greedy ? 1 : 0};
  }

  static torch::Tensor allocate_table(const torch::Tensor& source,
                                      int64_t capacity,
                                      int64_t block_size) {
    if (!source.defined()) {
      return {};
    }
    CHECK_GT(block_size, 0);
    const int64_t columns = (capacity + block_size - 1) / block_size;
    return torch::full({source.size(0), columns}, -1, source.options());
  }

  DeepseekV41DecodeInputs allocate(const DeepseekV41DecodeInputs& input,
                                   int64_t capacity) const {
    DeepseekV41DecodeInputs buffers;
    buffers.tokens = torch::empty(
        {input.tokens.numel()}, input.tokens.options().dtype(torch::kInt64));
    buffers.positions =
        torch::empty({input.positions.numel()},
                     input.positions.options().dtype(torch::kInt64));
    buffers.caches = input.caches;
    buffers.swa_table = allocate_table(input.swa_table,
                                       std::max<int64_t>(capacity, 512),
                                       input.caches.front().swa.size(1));
    // Use each group's actual compressed block size, not the SWA block size.
    for (size_t index = 0; index < input.caches.size(); ++index) {
      const auto& cache = input.caches[index];
      if (!cache.key.defined() || cache.key.numel() == 0) {
        continue;
      }
      if (ratios_[index] == 1 && !buffers.ratio1_table.defined()) {
        buffers.ratio1_table =
            allocate_table(input.ratio1_table, capacity, cache.key.size(1));
      }
      if (ratios_[index] == 2 && !buffers.ratio2_table.defined()) {
        buffers.ratio2_table =
            allocate_table(input.ratio2_table, capacity / 2, cache.key.size(1));
      }
    }
    buffers.engram_rows.resize(input.engram_rows.size());
    for (size_t index = 0; index < input.engram_rows.size(); ++index) {
      if (input.engram_rows[index].has_value()) {
        buffers.engram_rows[index] =
            torch::empty_like(input.engram_rows[index].value());
      }
    }
    if (input.engram_mask.has_value()) {
      buffers.engram_mask = torch::empty_like(input.engram_mask.value());
    }
    if (input.prepared_embedding.has_value()) {
      buffers.prepared_embedding =
          torch::empty_like(input.prepared_embedding.value());
    }
    return buffers;
  }

  static void copy_optional(std::optional<torch::Tensor>& target,
                            const std::optional<torch::Tensor>& source) {
    CHECK_EQ(target.has_value(), source.has_value());
    if (source.has_value()) {
      CHECK_EQ(target->sizes(), source->sizes());
      target->copy_(source.value());
    }
  }

  static void copy_table(torch::Tensor& target, const torch::Tensor& source) {
    CHECK_EQ(target.defined(), source.defined());
    if (!source.defined()) {
      return;
    }
    CHECK_EQ(source.size(0), target.size(0));
    CHECK_EQ(source.scalar_type(), target.scalar_type());
    const int64_t count = std::min(target.size(1), source.size(1));
    target.fill_(-1);
    target.narrow(1, 0, count).copy_(source.narrow(1, 0, count));
  }

  static void check_same_cache(const torch::Tensor& cached,
                               const torch::Tensor& supplied) {
    CHECK_EQ(cached.defined(), supplied.defined());
    if (cached.defined()) {
      CHECK_EQ(cached.data_ptr(), supplied.data_ptr());
      CHECK_EQ(cached.sizes(), supplied.sizes());
    }
  }

  static void update(DeepseekV41DecodeInputs& target,
                     const DeepseekV41DecodeInputs& source) {
    CHECK_EQ(target.caches.size(), source.caches.size());
    for (size_t index = 0; index < target.caches.size(); ++index) {
      const auto& old = target.caches[index];
      const auto& current = source.caches[index];
      check_same_cache(old.swa, current.swa);
      check_same_cache(old.key, current.key);
      check_same_cache(old.index, current.index);
      CHECK_EQ(old.compressor_kv_state.has_value(),
               current.compressor_kv_state.has_value());
      CHECK_EQ(old.compressor_score_state.has_value(),
               current.compressor_score_state.has_value());
      if (old.compressor_kv_state.has_value()) {
        check_same_cache(old.compressor_kv_state.value(),
                         current.compressor_kv_state.value());
        check_same_cache(old.compressor_score_state.value(),
                         current.compressor_score_state.value());
      }
    }
    if (!kernel::musa::v13_w4_decode_graph_update_inputs(
            target.tokens, source.tokens,
            target.positions, source.positions,
            target.swa_table, source.swa_table,
            target.ratio1_table, source.ratio1_table,
            target.ratio2_table, source.ratio2_table)) {
      target.tokens.copy_(source.tokens);
      target.positions.copy_(source.positions);
      deepseek_v41_copy_graph_ring_table(target.swa_table, source.swa_table);
      copy_table(target.ratio1_table, source.ratio1_table);
      copy_table(target.ratio2_table, source.ratio2_table);
    }
    target.context_length = source.context_length;
    target.context_lengths = source.context_lengths;
    CHECK_EQ(target.engram_rows.size(), source.engram_rows.size());
    for (size_t index = 0; index < source.engram_rows.size(); ++index) {
      copy_optional(target.engram_rows[index], source.engram_rows[index]);
    }
    copy_optional(target.engram_mask, source.engram_mask);
    copy_optional(target.prepared_embedding, source.prepared_embedding);
  }

  std::unique_ptr<DeepseekV41StateCheckpoint> snapshot(
      const DeepseekV41DecodeInputs& input) const {
    const int64_t num_reqs = effective_num_reqs(input);
    const int64_t per_req_q = input.tokens.numel() / num_reqs;
    auto state = std::make_unique<DeepseekV41StateCheckpoint>(
        64 * 1024 * 1024 * num_reqs);
    for (size_t index = 0; index < input.caches.size(); ++index) {
      const auto& cache = input.caches[index];
      const int64_t ratio = ratios_[index];
      const torch::Tensor& table =
          ratio == 1 ? input.ratio1_table : input.ratio2_table;
      for (int64_t r = 0; r < num_reqs; ++r) {
        const int64_t ctx = input.context_lengths.empty()
                                ? input.context_length
                                : input.context_lengths[r];
        const int64_t position = ctx - per_req_q;
        state->add_paged(cache.swa,
                         input.swa_table.narrow(0, r, 1),
                         position,
                         per_req_q,
                         /*ring=*/true);
        if (ratio > 0 && cache.key.defined() && cache.key.numel() > 0) {
          state->add_paged(cache.key,
                           table.narrow(0, r, 1),
                           position / ratio,
                           ctx / ratio - position / ratio,
                           /*ring=*/false);
        }
        if (ratio > 0 && cache.index.defined() && cache.index.numel() > 0) {
          state->add_paged(cache.index,
                           table.narrow(0, r, 1),
                           position / ratio,
                           ctx / ratio - position / ratio,
                           /*ring=*/false);
        }
      }
      if (cache.compressor_kv_state.has_value()) {
        const torch::Tensor blocks = input.swa_table.flatten().contiguous();
        state->add_blocks(cache.compressor_kv_state.value(), blocks);
        state->add_blocks(cache.compressor_score_state.value(), blocks);
      }
    }
    return state;
  }

  void capture(Entry& entry,
               int64_t capacity,
               const Forward& forward,
               bool keep_existing = false) {
    const DeepseekV41ProfileRange range("V41/full_decode_graph_capture");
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
        auto checkpoint = snapshot(entry.input);
        warmup_output = forward(entry.input, capacity);
        checkpoint->restore();
        capture_stream.synchronize();
      }
      torch::Tensor static_output = torch::empty_like(warmup_output);
      warmup_output = torch::Tensor();
      auto checkpoint = snapshot(entry.input);
      capture_stream.synchronize();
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
        torch::Tensor captured_output = forward(entry.input, capacity);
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
      checkpoint->restore();
      capture_stream.synchronize();
    }
    if (!keep_existing) {
      const Key logged_key = make_key(entry.input, capacity);
      LOG(INFO)
          << "Native V4.1 full decoder Graph captured; capacity=" << capacity
          << ", rows=" << entry.input.tokens.numel() << ", parity="
          << std::get<3>(logged_key)
          << "; warmup/capture cache writes restored; Engram lookup/head outside";
    }
  }

  void capture_greedy(Entry& entry,
                      int64_t capacity,
                      const ForwardGreedy& forward) {
    const DeepseekV41ProfileRange range("V41/full_decode_graph_capture_greedy");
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
    evict_lru_before_capture(&entry);
    c10::musa::MUSACachingAllocator::emptyCache();
    {
      c10::StreamGuard guard(capture_stream.unwrap());
      torch::Tensor warmup_output;
      torch::Tensor warmup_greedy;
      torch::Tensor warmup_local_logits;
      for (int32_t iteration = 0; iteration < 2; ++iteration) {
        auto checkpoint = snapshot(entry.input);
        std::tie(warmup_output, warmup_greedy, warmup_local_logits) =
            forward(entry.input, capacity);
        checkpoint->restore();
        capture_stream.synchronize();
      }
      torch::Tensor static_output = torch::empty_like(warmup_output);
      torch::Tensor static_greedy = warmup_greedy.defined()
                                        ? torch::empty_like(warmup_greedy)
                                        : torch::Tensor();
      torch::Tensor static_local_logits;
      if (warmup_local_logits.defined() && warmup_local_logits.dim() == 2 &&
          warmup_local_logits.size(0) > 0) {
        const int64_t rows = warmup_local_logits.size(0);
        const int64_t cols = warmup_local_logits.size(1);
        if (!shared_local_logits_.defined()) {
          // Single shared [max(128, rows), local_vocab] BF16 buffer (~4.1 MB)
          // reused across all captured decode graph entries (0 per-entry bloat).
          const int64_t cap_rows = std::max<int64_t>(128, rows);
          shared_local_logits_ = torch::empty(
              {cap_rows, cols}, warmup_local_logits.options());
        }
        if (shared_local_logits_.size(0) >= rows &&
            shared_local_logits_.size(1) == cols &&
            shared_local_logits_.scalar_type() ==
                warmup_local_logits.scalar_type()) {
          static_local_logits = shared_local_logits_.narrow(0, 0, rows);
        }
      }
      warmup_output = torch::Tensor();
      warmup_greedy = torch::Tensor();
      warmup_local_logits = torch::Tensor();
      auto checkpoint = snapshot(entry.input);
      capture_stream.synchronize();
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
        auto [captured_output, captured_greedy, captured_local_logits] =
            forward(entry.input, capacity);
        static_output.copy_(captured_output);
        if (static_greedy.defined() && captured_greedy.defined()) {
          static_greedy.copy_(captured_greedy);
        }
        if (static_local_logits.defined() && captured_local_logits.defined()) {
          static_local_logits.copy_(captured_local_logits);
        }
      }
      captured_graph->capture_end();
      capture_stream.synchronize();
      if (communication_capture_boundary_) {
        communication_capture_boundary_();
      }
      finalize_musa_custom_allreduce_graphs();
      entry.graph = std::move(captured_graph);
      entry.output = std::move(static_output);
      entry.greedy_output = std::move(static_greedy);
      entry.local_logits_output = std::move(static_local_logits);
      checkpoint->restore();
      capture_stream.synchronize();
    }
    LOG(INFO) << "V41_W5Q_DECODE_GRAPH_GREEDY_HEAD_CAPTURED capacity=" << capacity
              << " rows=" << entry.input.tokens.numel();
    if (capacity > 41216) {
      LOG_FIRST_N(INFO, 4) << "V41_DECODE_LONG_BUCKET_CAPTURED capacity="
                           << capacity << " rows=" << entry.input.tokens.numel();
    }
  }

  std::function<void()> communication_capture_boundary_;
  std::vector<int64_t> ratios_;
  const bool enable_3072_bucket_;
  const bool enable_21504_bucket_;
  const bool enable_41216_bucket_;
  const bool enable_long_buckets_;
  const bool skip_33k_micro_;
  torch::Tensor shared_local_logits_;
  torch::Tensor skip_greedy_flag_;
  torch::Tensor skip_pin_ring_[8];
  uint32_t skip_pin_seq_ = 0;
  int32_t last_skip_greedy_ = -1;
  std::optional<c10::musa::MUSAStream> capture_stream_;
  // Deterministic, zero-sync LRU eviction before capturing a new graph.
  // Because TP/EP ranks execute identical Key lookup sequences, entry count and
  // LRU order remain identical across all ranks without any collective sync,
  // bounding MUSA driver graph-exec VRAM on mixed/non-greedy workloads.
  void evict_lru_before_capture(const Entry* keep_entry) {
    static const int64_t max_entries = []() {
      const char* e = std::getenv("XLLM_DSV41_DECODE_GRAPH_MAX_ENTRIES");
      return (e && e[0]) ? std::strtoll(e, nullptr, 10) : int64_t{56};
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
      LOG(INFO) << "V41_DECODE_GRAPH_LRU_EVICT reqs=" << std::get<0>(vkey)
                << " rows=" << std::get<1>(vkey)
                << " cap=" << std::get<2>(vkey)
                << " remaining=" << count_captured();
    }
  }

  std::optional<c10::musa::MempoolId_t> pool_;
  uint64_t use_counter_ = 0;
  std::map<Key, std::unique_ptr<Entry>> entries_;
};

}  // namespace xllm::layer
