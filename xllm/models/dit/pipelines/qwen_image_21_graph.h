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
#include <torch_musa/csrc/core/MUSAEvent.h>
#include <torch_musa/csrc/core/MUSAGuard.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <list>
#include <optional>
#include <utility>

#include "core/platform/musa_graph_handle.h"
#include "core/util/timer.h"
#include "models/dit/transformers/transformer_qwen_image_21.h"

namespace xllm::qwen_image_21 {

struct DecodeGraphKey {
  int64_t target_tokens;
  int64_t positive_prefix;
  int64_t negative_prefix;
  bool positive_padding;
  bool negative_padding;
  float cfg_scale;
  int32_t cfg_size;
  bool use_taylorseer;
  bool operator==(const DecodeGraphKey&) const = default;
};

// Captured addresses are owned by this entry. Each prefill writes its own
// K/V and RoPE layout into those addresses before launching the cached graph.
class DecodeGraph final {
 public:
  DecodeGraph(DecodeGraphKey key, int64_t layers, int64_t prefix_bytes)
      : key_(key), prefix_bytes_(prefix_bytes), positive_(layers) {
    if (key.negative_prefix > 0) {
      negative_.emplace(layers);
    }
  }

  const DecodeGraphKey& key() const { return key_; }
  int64_t prefix_bytes() const { return prefix_bytes_; }
  PrefixKVCache& positive() { return positive_; }
  PrefixKVCache* negative() { return negative_ ? &*negative_ : nullptr; }

  void reset_request() {
    positive_.reset_request();
    if (negative_) {
      negative_->reset_request();
    }
    branch_replays_ = 0;
    branch_capture_ms_ = 0.0;
    branch_captured_this_req_ = false;
  }

  // Full-step decode graph (1-GPU exact: captures pos + neg + CFG + Euler).
  template <typename EagerStep, typename DecodeStep>
  torch::Tensor run(const torch::Tensor& prefilled,
                    const torch::Tensor& timesteps,
                    const torch::Tensor& sigmas,
                    const EagerStep& eager_step,
                    const DecodeStep& decode_step) {
    const c10::DeviceIndex index = prefilled.device().index();
    const auto caller_stream = c10::musa::getCurrentMUSAStream(index);
    const auto replay_stream = ensure_stream(index);
    at::musa::MUSAEvent prefill_ready;
    prefill_ready.record(caller_stream);
    prefill_ready.block(replay_stream);
    const c10::musa::MUSAStreamGuard stream_guard(replay_stream);

    if (capture_failed_) {
      return run_eager(
          prefilled, timesteps, eager_step, replay_stream, caller_stream);
    }

    const int64_t steps = timesteps.size(0);
    const auto deltas = sigmas.slice(0, 1) - sigmas.slice(0, 0, steps);
    const bool cache_hit = latents_.defined();

    double capture_ms = 0.0;
    if (!cache_hit) {
      latents_ = torch::empty_like(prefilled);
      timestep_ = torch::empty({}, timesteps.options());
      delta_ = torch::empty({}, sigmas.options());
      // Initialize valid scalars & warm up lazy FFI/allocator state before capture.
      latents_.copy_(prefilled);
      timestep_.copy_(timesteps[1]);
      delta_.copy_(deltas[1]);
      (void)decode_step(latents_, timestep_, delta_);
      latents_.copy_(prefilled);
      replay_stream.synchronize();
      Timer capture_timer;
      try {
        graph_.capture_begin(/*pool=*/{0, 0}, musaStreamCaptureModeRelaxed);
        latents_.copy_(decode_step(latents_, timestep_, delta_));
        graph_.capture_end();
      } catch (const std::exception& error) {
        graph_.abort_capture();
        capture_failed_ = true;
        LOG(WARNING) << "QwenImage21 decode graph capture failed: "
                     << error.what();
        return run_eager(
            prefilled, timesteps, eager_step, replay_stream, caller_stream);
      }
      capture_ms = capture_timer.elapsed_seconds() * 1000.0;
    }

    // Restore prefilled latents AFTER capture_end() (MUSA executes during capture).
    latents_.copy_(prefilled);
    for (int64_t i = 1; i < steps; ++i) {
      timestep_.copy_(timesteps[i]);
      delta_.copy_(deltas[i]);
      graph_.replay();
    }
    auto result = latents_.clone();
    at::musa::MUSAEvent done;
    done.record(replay_stream);
    done.block(caller_stream);
    LOG(INFO) << "QwenImage21 full decode graph"
              << " target_tokens=" << key_.target_tokens
              << " positive_prefix=" << key_.positive_prefix
              << " negative_prefix=" << key_.negative_prefix
              << " graph_hit=" << cache_hit << " replay_steps=" << steps - 1
              << " capture_ms=" << capture_ms;
    return result;
  }

  // Per-branch decode graph (used by cfg_size=2 and/or TaylorSeer so MCCL
  // allgather and TaylorSeer::record stay cleanly outside the captured graph).
  template <typename BranchFn>
  std::pair<torch::Tensor, torch::Tensor> run_branch(
      bool is_positive,
      const torch::Tensor& sample,
      const torch::Tensor& raw_timestep,
      const BranchFn& branch_fn,
      bool need_joint) {
    auto& runner = is_positive ? pos_branch_ : neg_branch_;
    if (runner.failed) {
      return branch_fn(sample, raw_timestep);
    }
    const c10::DeviceIndex index = sample.device().index();
    const auto caller_stream = c10::musa::getCurrentMUSAStream(index);
    const auto replay_stream = ensure_stream(index);
    at::musa::MUSAEvent ready;
    ready.record(caller_stream);
    ready.block(replay_stream);
    const c10::musa::MUSAStreamGuard stream_guard(replay_stream);

    if (!runner.captured) {
      runner.input_latents = torch::empty_like(sample);
      runner.input_timestep = torch::empty({}, raw_timestep.options());
      runner.input_latents.copy_(sample);
      runner.input_timestep.copy_(raw_timestep);
      // Eager warmup to materialize allocator blocks & TVM-FFI symbols.
      auto [warm_joint, warm_noise] =
          branch_fn(runner.input_latents, runner.input_timestep);
      if (need_joint) {
        runner.out_joint = torch::empty_like(warm_joint);
      }
      runner.out_noise = torch::empty_like(warm_noise);
      replay_stream.synchronize();
      Timer capture_timer;
      try {
        runner.graph.capture_begin(/*pool=*/{0, 0},
                                   musaStreamCaptureModeRelaxed);
        auto [cap_joint, cap_noise] =
            branch_fn(runner.input_latents, runner.input_timestep);
        if (need_joint) {
          runner.out_joint.copy_(cap_joint);
        }
        runner.out_noise.copy_(cap_noise);
        runner.graph.capture_end();
      } catch (const std::exception& error) {
        runner.graph.abort_capture();
        runner.failed = true;
        LOG(WARNING) << "QwenImage21 branch decode graph capture failed: "
                     << error.what();
        auto fallback = branch_fn(sample, raw_timestep);
        at::musa::MUSAEvent done;
        done.record(replay_stream);
        done.block(caller_stream);
        return fallback;
      }
      runner.captured = true;
      branch_captured_this_req_ = true;
      branch_capture_ms_ += capture_timer.elapsed_seconds() * 1000.0;
    }

    runner.input_latents.copy_(sample);
    runner.input_timestep.copy_(raw_timestep);
    runner.graph.replay();
    ++branch_replays_;
    torch::Tensor joint_out =
        need_joint ? runner.out_joint.clone() : torch::Tensor{};
    torch::Tensor noise_out = runner.out_noise.clone();
    at::musa::MUSAEvent done;
    done.record(replay_stream);
    done.block(caller_stream);
    return {std::move(joint_out), std::move(noise_out)};
  }

  void log_branch_summary() const {
    LOG(INFO) << "QwenImage21 branch decode graph"
              << " target_tokens=" << key_.target_tokens
              << " positive_prefix=" << key_.positive_prefix
              << " negative_prefix=" << key_.negative_prefix
              << " cfg_size=" << key_.cfg_size
              << " taylorseer=" << key_.use_taylorseer
              << " graph_hit=" << !branch_captured_this_req_
              << " branch_replays=" << branch_replays_
              << " capture_ms=" << branch_capture_ms_;
  }

 private:
  struct BranchRunner {
    torch::Tensor input_latents;
    torch::Tensor input_timestep;
    torch::Tensor out_joint;
    torch::Tensor out_noise;
    MusaGraphHandle graph;
    bool captured = false;
    bool failed = false;
  };

  c10::musa::MUSAStream ensure_stream(c10::DeviceIndex index) {
    if (!stream_.has_value()) {
      stream_.emplace(c10::musa::getStreamFromPool(false, index));
    }
    return *stream_;
  }

  template <typename EagerStep>
  static torch::Tensor run_eager(torch::Tensor latents,
                                 const torch::Tensor& timesteps,
                                 const EagerStep& eager_step,
                                 const c10::musa::MUSAStream& stream,
                                 const c10::musa::MUSAStream& caller_stream) {
    for (int64_t i = 1; i < timesteps.size(0); ++i) {
      latents = eager_step(latents, i);
    }
    at::musa::MUSAEvent done;
    done.record(stream);
    done.block(caller_stream);
    return latents;
  }

  DecodeGraphKey key_;
  int64_t prefix_bytes_;
  PrefixKVCache positive_;
  std::optional<PrefixKVCache> negative_;
  std::optional<c10::musa::MUSAStream> stream_;
  torch::Tensor latents_;
  torch::Tensor timestep_;
  torch::Tensor delta_;
  MusaGraphHandle graph_;
  bool capture_failed_ = false;
  BranchRunner pos_branch_;
  BranchRunner neg_branch_;
  int64_t branch_replays_ = 0;
  double branch_capture_ms_ = 0.0;
  bool branch_captured_this_req_ = false;
};

// Bounded per-model LRU. Its caller holds the model's graph lock until all
// replays finish, so no in-use entry can be evicted or rebound concurrently.
class DecodeGraphCache final {
 public:
  DecodeGraph* get(const DecodeGraphKey& key,
                   int64_t layers,
                   int64_t prefix_bytes) {
    auto found = std::find_if(
        entries_.begin(), entries_.end(), [&key](const DecodeGraph& entry) {
          return entry.key() == key;
        });
    if (found != entries_.end()) {
      entries_.splice(entries_.begin(), entries_, found);
      return &entries_.front();
    }
    if (prefix_bytes > kMaxPrefixBytes) {
      return nullptr;
    }
    while (entries_.size() >= kMaxEntries ||
           prefix_bytes_ + prefix_bytes > kMaxPrefixBytes) {
      prefix_bytes_ -= entries_.back().prefix_bytes();
      entries_.pop_back();
    }
    entries_.emplace_front(key, layers, prefix_bytes);
    prefix_bytes_ += prefix_bytes;
    return &entries_.front();
  }

 private:
  static constexpr size_t kMaxEntries = 6;
  static constexpr int64_t kMaxPrefixBytes = int64_t{16} << 30;
  std::list<DecodeGraph> entries_;
  int64_t prefix_bytes_ = 0;
};

}  // namespace xllm::qwen_image_21
