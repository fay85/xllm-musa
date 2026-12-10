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

#include "core/framework/parallel_state/process_group.h"
#if defined(USE_MUSA)
#include "core/kernels/musa/dit_fp8_mutlass_gemm.h"
#include "core/kernels/musa/dit_smallm_bf16_gemm.h"
#endif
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
  int32_t sp_size;
  int32_t tp_size;
  bool use_taylorseer;
  bool fp32_latents = false;
  bool operator==(const DecodeGraphKey&) const = default;
};

// Captured addresses are owned by this entry. Each prefill writes its own
// K/V and RoPE layout into those addresses before launching the cached graph.
class DecodeGraph final {
 public:
  DecodeGraph(DecodeGraphKey key,
              int64_t layers,
              int64_t prefix_bytes,
              c10::musa::MempoolId_t shared_pool)
      : key_(key),
        prefix_bytes_(prefix_bytes),
        shared_pool_(shared_pool),
        positive_(layers) {
    if (key.negative_prefix > 0) {
      negative_.emplace(layers);
    }
  }

  ~DecodeGraph() { sync_last_done(); }

  const DecodeGraphKey& key() const { return key_; }
  int64_t prefix_bytes() const { return prefix_bytes_; }
  PrefixKVCache& positive() { return positive_; }
  PrefixKVCache* negative() { return negative_ ? &*negative_ : nullptr; }

  void sync_last_done() noexcept {
    if (has_last_done_) {
      try {
        last_done_.synchronize();
      } catch (...) {
      }
      has_last_done_ = false;
    }
  }

  void reset_request() {
    if (has_last_done_ && stream_.has_value()) {
      const auto current =
          c10::musa::getCurrentMUSAStream(stream_->device_index());
      last_done_.block(current);
    }
    positive_.reset_request();
    if (negative_) {
      negative_->reset_request();
    }
    branch_replays_ = 0;
    refresh_replays_ = 0;
    hit_replays_ = 0;
    branch_capture_ms_ = 0.0;
    branch_captured_this_req_ = false;
  }

  // Full-step decode graph (supports sp_size >= 1 with lockstep rank agreement).
  template <typename EagerStep, typename DecodeStep>
  torch::Tensor run(const torch::Tensor& prefilled,
                    const torch::Tensor& timesteps,
                    const torch::Tensor& sigmas,
                    const EagerStep& eager_step,
                    const DecodeStep& decode_step,
                    ProcessGroup* sync_group = nullptr,
                    int64_t start_step = 1,
                    const torch::Tensor& prefilled_f32 = torch::Tensor{}) {
    const c10::DeviceIndex index = prefilled.device().index();
    const auto caller_stream = c10::musa::getCurrentMUSAStream(index);
    const auto replay_stream = ensure_stream(index);
    if (sync_group != nullptr && sync_group->world_size() > 1) {
      caller_stream.synchronize();
    } else {
      at::musa::MUSAEvent prefill_ready;
      prefill_ready.record(caller_stream);
      prefill_ready.block(replay_stream);
    }
    const c10::musa::MUSAStreamGuard stream_guard(replay_stream);

    if (capture_failed_) {
      return run_eager(
          prefilled, timesteps, eager_step, replay_stream, caller_stream, start_step);
    }

    const int64_t steps = timesteps.size(0);
    const auto deltas = sigmas.slice(0, 1) - sigmas.slice(0, 0, steps);
    const bool use_f32 = prefilled_f32.defined();
    const bool cache_hit = latents_.defined();

    double capture_ms = 0.0;
    if (!cache_hit) {
      latents_ = torch::empty_like(prefilled);
      if (use_f32) {
        latents_f32_ = torch::empty_like(prefilled_f32);
      } else {
        latents_f32_.reset();
      }
      timestep_ = torch::empty({}, timesteps.options());
      delta_ = torch::empty({}, sigmas.options());
      // Initialize valid scalars & warm up lazy FFI/MCCL/allocator state.
      latents_.copy_(prefilled);
      if (use_f32) {
        latents_f32_.copy_(prefilled_f32);
      }
      timestep_.copy_(timesteps[start_step]);
      delta_.copy_(deltas[start_step]);
      (void)decode_step(latents_, latents_f32_, timestep_, delta_);
      latents_.copy_(prefilled);
      if (use_f32) {
        latents_f32_.copy_(prefilled_f32);
      }
      replay_stream.synchronize();
      Timer capture_timer;
      bool local_ok = false;
      try {
        graph_.capture_begin(shared_pool_, musaStreamCaptureModeRelaxed);
        latents_.copy_(decode_step(latents_, latents_f32_, timestep_, delta_));
        graph_.capture_end();
        local_ok = true;
      } catch (const std::exception& error) {
        graph_.abort_capture();
        LOG(WARNING) << "QwenImage21 full decode graph capture failed, falling "
                        "back to eager decode: "
                     << error.what();
      }
      replay_stream.synchronize();
      const bool all_ok =
          agree_capture_ok(local_ok, sync_group, prefilled.device());
      if (!all_ok) {
        if (local_ok) {
          graph_.reset();
          LOG(WARNING) << "QwenImage21 full decode graph peer failed capture; "
                          "falling back to eager decode in lockstep";
        }
        capture_failed_ = true;
        latents_.reset();
        latents_f32_.reset();
        timestep_.reset();
        delta_.reset();
        return run_eager(
            prefilled, timesteps, eager_step, replay_stream, caller_stream, start_step);
      }
      capture_ms = capture_timer.elapsed_seconds() * 1000.0;
      // Restore prefilled latents in case capture mutated the buffer in place.
      latents_.copy_(prefilled);
      if (use_f32) {
        latents_f32_.copy_(prefilled_f32);
      }
    } else {
      latents_.copy_(prefilled);
      if (use_f32) {
        latents_f32_.copy_(prefilled_f32);
      }
    }

    for (int64_t i = start_step; i < steps; ++i) {
      timestep_.copy_(timesteps[i]);
      delta_.copy_(deltas[i]);
      graph_.replay();
    }
    LOG(INFO) << "QwenImage21 full decode graph"
              << " target_tokens=" << key_.target_tokens
              << " positive_prefix=" << key_.positive_prefix
              << " negative_prefix=" << key_.negative_prefix
              << " sp_size=" << key_.sp_size
              << " tp_size=" << key_.tp_size
              << " fp32_latents=" << use_f32
              << " graph_hit=" << cache_hit << " replay_steps=" << (steps - start_step)
              << " capture_ms=" << capture_ms;
    auto result = latents_.clone();
    if (sync_group != nullptr && sync_group->world_size() > 1) {
      replay_stream.synchronize();
    }
    record_done(replay_stream, caller_stream);
    return result;
  }

  // Per-branch decode graph for cfg_size > 1, sp_size > 1, or TaylorSeer.
  template <typename BranchFn>
  std::pair<torch::Tensor, torch::Tensor> run_branch(
      bool is_positive,
      const torch::Tensor& sample,
      const torch::Tensor& raw_timestep,
      const BranchFn& branch_fn,
      bool need_joint,
      ProcessGroup* sync_group = nullptr,
      bool need_mccl_sync = true,
      bool clone_joint = true) {
    return run_branch_impl(
        is_positive ? pos_branch_ : neg_branch_,
        sample,
        raw_timestep,
        branch_fn,
        need_joint,
        sync_group,
        need_mccl_sync,
        clone_joint);
  }

  // Separate dense-warmup/refresh decode graph slot so steps < start_step
  // (and optional mid-cache refresh steps) also run inside a MUSA Graph.
  template <typename BranchFn>
  std::pair<torch::Tensor, torch::Tensor> run_dense_branch(
      const torch::Tensor& sample,
      const torch::Tensor& raw_timestep,
      const BranchFn& branch_fn,
      bool need_joint,
      ProcessGroup* sync_group = nullptr,
      bool need_mccl_sync = true,
      bool clone_joint = true) {
    return run_branch_impl(
        pos_dense_branch_,
        sample,
        raw_timestep,
        branch_fn,
        need_joint,
        sync_group,
        need_mccl_sync,
        clone_joint);
  }

  // Wave 4B Track C1: Fixed-address FP32 mid-block residual buffers + scratch
  std::tuple<torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&>
  ensure_mid_buffers(torch::IntArrayRef sizes,
                     const torch::TensorOptions& opts,
                     int64_t mid_max_order) {
    auto& rr = pos_refresh_;
    const auto f32_opts = opts.dtype(torch::kFloat32);
    if (!rr.mid_d0.defined() || rr.mid_d0.sizes() != sizes) {
      rr.mid_d0 = torch::zeros(sizes, f32_opts);
      rr.mid_d1 = (mid_max_order >= 1) ? torch::zeros(sizes, f32_opts) : torch::Tensor{};
      rr.mid_d2 = (mid_max_order >= 2) ? torch::zeros(sizes, f32_opts) : torch::Tensor{};
      rr.mid_in_buf = torch::empty(sizes, opts);
      rr.mid_out_buf = torch::empty(sizes, opts);
      if (rr.captured) {
        rr.graph.reset();
        rr.captured = false;
      }
    }
    return {rr.mid_d0, rr.mid_d1, rr.mid_d2, rr.mid_in_buf, rr.mid_out_buf};
  }

  template <typename RefreshFn>
  std::pair<torch::Tensor, torch::Tensor> run_refresh_branch(
      const torch::Tensor& sample,
      const torch::Tensor& raw_timestep,
      const torch::Tensor& mid_coeffs_f32,
      const RefreshFn& refresh_fn,
      ProcessGroup* sync_group = nullptr,
      bool need_mccl_sync = true,
      bool clone_joint = false) {
    auto& rr = pos_refresh_;
    const c10::DeviceIndex index = sample.device().index();
    const auto caller_stream = c10::musa::getCurrentMUSAStream(index);
    const auto replay_stream = ensure_stream(index);
    const bool do_host_sync =
        (sync_group != nullptr && sync_group->world_size() > 1) &&
        (!rr.captured || need_mccl_sync);
    if (do_host_sync) {
      caller_stream.synchronize();
    } else {
      at::musa::MUSAEvent ready;
      ready.record(caller_stream);
      ready.block(replay_stream);
    }
    const c10::musa::MUSAStreamGuard stream_guard(replay_stream);

    if (rr.failed) {
      auto res = refresh_fn(sample, raw_timestep, mid_coeffs_f32);
      record_done(replay_stream, caller_stream);
      return res;
    }

    if (!rr.captured) {
      rr.in_latents = torch::empty_like(sample);
      rr.in_timestep = torch::empty({}, raw_timestep.options());
      rr.in_coeffs = torch::empty({2}, mid_coeffs_f32.options());
      rr.in_latents.copy_(sample);
      rr.in_timestep.copy_(raw_timestep);
      rr.in_coeffs.copy_(mid_coeffs_f32);
      auto [warm_joint, warm_noise] =
          refresh_fn(rr.in_latents, rr.in_timestep, rr.in_coeffs);
      rr.out_joint = torch::empty_like(warm_joint);
      rr.out_noise = torch::empty_like(warm_noise);
      replay_stream.synchronize();
      Timer capture_timer;
      bool local_ok = false;
      try {
        rr.graph.capture_begin(shared_pool_, musaStreamCaptureModeRelaxed);
        auto [j, n] = refresh_fn(rr.in_latents, rr.in_timestep, rr.in_coeffs);
        rr.out_joint.copy_(j);
        rr.out_noise.copy_(n);
        rr.graph.capture_end();
        local_ok = true;
      } catch (const std::exception& err) {
        rr.graph.abort_capture();
        LOG(WARNING) << "QwenImage21 RefreshGraph capture failed: " << err.what();
      }
      replay_stream.synchronize();
      const bool all_ok = agree_capture_ok(local_ok, sync_group, sample.device());
      if (!all_ok) {
        if (local_ok) {
          rr.graph.reset();
        }
        rr.failed = true;
        rr.in_latents.reset();
        rr.in_timestep.reset();
        rr.in_coeffs.reset();
        rr.out_joint.reset();
        rr.out_noise.reset();
        record_done(replay_stream, caller_stream);
        return {std::move(warm_joint), std::move(warm_noise)};
      }
      rr.captured = true;
      branch_captured_this_req_ = true;
      branch_capture_ms_ += capture_timer.elapsed_seconds() * 1000.0;
      ++refresh_replays_;
      record_done(replay_stream, caller_stream);
      return {std::move(warm_joint), std::move(warm_noise)};
    }

    rr.in_latents.copy_(sample);
    rr.in_timestep.copy_(raw_timestep);
    rr.in_coeffs.copy_(mid_coeffs_f32);
    rr.graph.replay();
    ++refresh_replays_;
    torch::Tensor joint_out = clone_joint ? rr.out_joint.clone() : rr.out_joint;
    torch::Tensor noise_out = rr.out_noise.clone();
    if (do_host_sync) {
      replay_stream.synchronize();
    }
    record_done(replay_stream, caller_stream);
    return {std::move(joint_out), std::move(noise_out)};
  }

  // Allocate/return fixed-address FP32 TaylorSeer derivative buffers for HitGraph.
  std::tuple<torch::Tensor&, torch::Tensor&, torch::Tensor&>
  ensure_hit_buffers(bool is_positive,
                     torch::IntArrayRef sizes,
                     const torch::TensorOptions& opts,
                     int64_t max_order) {
    auto& hr = is_positive ? pos_hit_ : neg_hit_;
    const auto f32_opts = opts.dtype(torch::kFloat32);
    if (!hr.d0.defined() || hr.d0.sizes() != sizes) {
      hr.d0 = torch::zeros(sizes, f32_opts);
      if (max_order >= 1) {
        hr.d1 = torch::zeros(sizes, f32_opts);
      } else {
        hr.d1 = torch::Tensor{};
      }
      if (max_order >= 2) {
        hr.d2 = torch::zeros(sizes, f32_opts);
      } else {
        hr.d2 = torch::Tensor{};
      }
      if (hr.captured) {
        hr.graph.reset();
        hr.captured = false;
      }
    }
    return {hr.d0, hr.d1, hr.d2};
  }

  // Rank-local zero-MCCL HitGraph (~0.15 ms/hit): shares replay_stream + pool.
  template <typename HitFn>
  torch::Tensor run_hit(bool is_positive,
                        const torch::Tensor& sample,
                        const torch::Tensor& raw_timestep,
                        const torch::Tensor& delta_sigma,
                        const torch::Tensor& coeffs_f32,
                        const HitFn& hit_fn) {
    auto& hr = is_positive ? pos_hit_ : neg_hit_;
    const c10::DeviceIndex index = sample.device().index();
    const auto caller_stream = c10::musa::getCurrentMUSAStream(index);
    const auto replay_stream = ensure_stream(index);
    at::musa::MUSAEvent ready;
    ready.record(caller_stream);
    ready.block(replay_stream);
    const c10::musa::MUSAStreamGuard stream_guard(replay_stream);

    if (hr.failed) {
      auto out = hit_fn(sample, raw_timestep, delta_sigma, coeffs_f32);
      record_done(replay_stream, caller_stream);
      return out;
    }

    if (!hr.captured) {
      hr.in_latents = torch::empty_like(sample);
      hr.in_timestep = torch::empty({}, raw_timestep.options());
      hr.in_delta = torch::empty({}, delta_sigma.options());
      hr.in_coeffs = torch::empty({2}, coeffs_f32.options());
      hr.in_latents.copy_(sample);
      hr.in_timestep.copy_(raw_timestep);
      hr.in_delta.copy_(delta_sigma);
      hr.in_coeffs.copy_(coeffs_f32);
      auto warm = hit_fn(hr.in_latents, hr.in_timestep, hr.in_delta, hr.in_coeffs);
      hr.out_latents = torch::empty_like(warm);
      replay_stream.synchronize();
      try {
        hr.graph.capture_begin(shared_pool_, musaStreamCaptureModeRelaxed);
        hr.out_latents.copy_(
            hit_fn(hr.in_latents, hr.in_timestep, hr.in_delta, hr.in_coeffs));
        hr.graph.capture_end();
        hr.captured = true;
      } catch (const std::exception& err) {
        hr.graph.abort_capture();
        hr.failed = true;
        hr.in_latents.reset();
        hr.in_timestep.reset();
        hr.in_delta.reset();
        hr.in_coeffs.reset();
        hr.out_latents.reset();
        LOG(WARNING) << "QwenImage21 HitGraph capture failed: " << err.what();
        record_done(replay_stream, caller_stream);
        return warm;
      }
      replay_stream.synchronize();
      ++hit_replays_;
      record_done(replay_stream, caller_stream);
      return warm;
    }

    hr.in_latents.copy_(sample);
    hr.in_timestep.copy_(raw_timestep);
    hr.in_delta.copy_(delta_sigma);
    hr.in_coeffs.copy_(coeffs_f32);
    hr.graph.replay();
    ++hit_replays_;
    auto out = hr.out_latents.clone();
    record_done(replay_stream, caller_stream);
    return out;
  }

  // Paired B=2 Batch-CFG decode graph for 1-GPU TaylorSeer full steps.
  template <typename PairBranchFn>
  std::pair<torch::Tensor, torch::Tensor> run_pair_branch(
      const torch::Tensor& sample,
      const torch::Tensor& raw_timestep,
      const PairBranchFn& pair_fn,
      bool need_joint,
      ProcessGroup* sync_group = nullptr) {
    return run_branch_impl(
        pair_branch_, sample, raw_timestep, pair_fn, need_joint, sync_group);
  }

  void log_branch_summary() const {
    LOG(INFO) << "QwenImage21 branch decode graph"
              << " target_tokens=" << key_.target_tokens
              << " positive_prefix=" << key_.positive_prefix
              << " negative_prefix=" << key_.negative_prefix
              << " cfg_size=" << key_.cfg_size
              << " sp_size=" << key_.sp_size
              << " tp_size=" << key_.tp_size
              << " taylorseer=" << key_.use_taylorseer
              << " graph_hit=" << !branch_captured_this_req_
              << " branch_replays=" << branch_replays_
              << " refresh_replays=" << refresh_replays_
              << " hit_replays=" << hit_replays_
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

  struct RefreshRunner {
    torch::Tensor mid_d0;
    torch::Tensor mid_d1;
    torch::Tensor mid_d2;
    torch::Tensor mid_in_buf;
    torch::Tensor mid_out_buf;
    torch::Tensor in_latents;
    torch::Tensor in_timestep;
    torch::Tensor in_coeffs;
    torch::Tensor out_joint;
    torch::Tensor out_noise;
    MusaGraphHandle graph;
    bool captured = false;
    bool failed = false;
  };

  struct HitRunner {
    torch::Tensor d0;
    torch::Tensor d1;
    torch::Tensor d2;
    torch::Tensor in_latents;
    torch::Tensor in_timestep;
    torch::Tensor in_delta;
    torch::Tensor in_coeffs;
    torch::Tensor out_latents;
    MusaGraphHandle graph;
    bool captured = false;
    bool failed = false;
  };

  void record_done(const c10::musa::MUSAStream& replay_stream,
                   const c10::musa::MUSAStream& caller_stream) {
    last_done_.record(replay_stream);
    has_last_done_ = true;
    last_done_.block(caller_stream);
  }

  static bool agree_capture_ok(bool local_ok,
                               ProcessGroup* sync_group,
                               const torch::Device& device) {
    if (sync_group == nullptr || sync_group->world_size() <= 1) {
      return local_ok;
    }
    auto flag = torch::tensor(
        {local_ok ? int32_t{1} : int32_t{0}},
        torch::TensorOptions().dtype(torch::kInt32).device(device));
    sync_group->allreduce(flag);
    return flag.item<int32_t>() == sync_group->world_size();
  }

  template <typename BranchFn>
  std::pair<torch::Tensor, torch::Tensor> run_branch_impl(
      BranchRunner& runner,
      const torch::Tensor& sample,
      const torch::Tensor& raw_timestep,
      const BranchFn& branch_fn,
      bool need_joint,
      ProcessGroup* sync_group = nullptr,
      bool need_mccl_sync = true,
      bool clone_joint = true) {
    const c10::DeviceIndex index = sample.device().index();
    const auto caller_stream = c10::musa::getCurrentMUSAStream(index);
    const auto replay_stream = ensure_stream(index);
    const bool do_host_sync =
        (sync_group != nullptr && sync_group->world_size() > 1) &&
        (!runner.captured || need_mccl_sync);
    if (do_host_sync) {
      caller_stream.synchronize();
    } else {
      at::musa::MUSAEvent ready;
      ready.record(caller_stream);
      ready.block(replay_stream);
    }
    const c10::musa::MUSAStreamGuard stream_guard(replay_stream);

    if (runner.failed) {
      auto res = branch_fn(sample, raw_timestep);
      record_done(replay_stream, caller_stream);
      return res;
    }

    if (!runner.captured) {
      runner.input_latents = torch::empty_like(sample);
      runner.input_timestep = torch::empty({}, raw_timestep.options());
      runner.input_latents.copy_(sample);
      runner.input_timestep.copy_(raw_timestep);
      // Warm up lazy FFI/MCCL/allocator state and capture output shapes.
      auto [warm_joint, warm_noise] =
          branch_fn(runner.input_latents, runner.input_timestep);
      runner.out_joint = torch::empty_like(warm_joint);
      runner.out_noise = torch::empty_like(warm_noise);
      replay_stream.synchronize();
      Timer capture_timer;
      bool local_ok = false;
      try {
        runner.graph.capture_begin(shared_pool_, musaStreamCaptureModeRelaxed);
        auto [j, n] = branch_fn(runner.input_latents, runner.input_timestep);
        if (need_joint) {
          runner.out_joint.copy_(j);
        }
        runner.out_noise.copy_(n);
        runner.graph.capture_end();
        local_ok = true;
      } catch (const std::exception& error) {
        runner.graph.abort_capture();
        LOG(WARNING) << "QwenImage21 branch decode graph capture failed: "
                     << error.what();
      }
      replay_stream.synchronize();
      const bool all_ok =
          agree_capture_ok(local_ok, sync_group, sample.device());
      if (!all_ok) {
        if (local_ok) {
          runner.graph.reset();
          LOG(WARNING) << "QwenImage21 branch decode graph peer failed capture; "
                          "falling back to eager in lockstep";
        }
        runner.failed = true;
        runner.input_latents.reset();
        runner.input_timestep.reset();
        runner.out_joint.reset();
        runner.out_noise.reset();
        auto fallback = branch_fn(sample, raw_timestep);
        record_done(replay_stream, caller_stream);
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
        need_joint ? (clone_joint ? runner.out_joint.clone() : runner.out_joint)
                   : torch::Tensor{};
    torch::Tensor noise_out = runner.out_noise.clone();
    if (do_host_sync) {
      replay_stream.synchronize();
    }
    record_done(replay_stream, caller_stream);
    return {std::move(joint_out), std::move(noise_out)};
  }

  c10::musa::MUSAStream ensure_stream(c10::DeviceIndex index) {
    if (!stream_.has_value()) {
#if defined(USE_MUSA)
      xllm::kernel::musa::dit_smallm_bf16_gemm_preinit(index);
      xllm::kernel::musa::dit_fp8_mutlass_gemm_preinit(index);
#endif
      stream_.emplace(c10::musa::getStreamFromPool(false, index));
    }
    return *stream_;
  }

  template <typename EagerStep>
  torch::Tensor run_eager(torch::Tensor latents,
                          const torch::Tensor& timesteps,
                          const EagerStep& eager_step,
                          const c10::musa::MUSAStream& stream,
                          const c10::musa::MUSAStream& caller_stream,
                          int64_t start_step = 1) {
    for (int64_t i = start_step; i < timesteps.size(0); ++i) {
      latents = eager_step(latents, i);
    }
    record_done(stream, caller_stream);
    return latents;
  }

  DecodeGraphKey key_;
  int64_t prefix_bytes_;
  c10::musa::MempoolId_t shared_pool_{0, 0};
  PrefixKVCache positive_;
  std::optional<PrefixKVCache> negative_;
  std::optional<c10::musa::MUSAStream> stream_;
  at::musa::MUSAEvent last_done_;
  bool has_last_done_ = false;
  torch::Tensor latents_;
  torch::Tensor latents_f32_;
  torch::Tensor timestep_;
  torch::Tensor delta_;
  MusaGraphHandle graph_;
  bool capture_failed_ = false;
  BranchRunner pos_branch_;
  BranchRunner pos_dense_branch_;
  BranchRunner neg_branch_;
  BranchRunner pair_branch_;
  RefreshRunner pos_refresh_;
  HitRunner pos_hit_;
  HitRunner neg_hit_;
  int64_t branch_replays_ = 0;
  int64_t refresh_replays_ = 0;
  int64_t hit_replays_ = 0;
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
    if (!has_shared_pool_) {
      shared_pool_ = at::musa::graph_pool_handle();
      has_shared_pool_ = true;
    }
    while (entries_.size() >= kMaxEntries ||
           prefix_bytes_ + prefix_bytes > kMaxPrefixBytes) {
      entries_.back().sync_last_done();
      prefix_bytes_ -= entries_.back().prefix_bytes();
      entries_.pop_back();
    }
    entries_.emplace_front(key, layers, prefix_bytes, shared_pool_);
    prefix_bytes_ += prefix_bytes;
    return &entries_.front();
  }

 private:
  static constexpr size_t kMaxEntries = 6;
  static constexpr int64_t kMaxPrefixBytes = int64_t{16} << 30;
  c10::musa::MempoolId_t shared_pool_{0, 0};
  bool has_shared_pool_ = false;
  std::list<DecodeGraph> entries_;
  int64_t prefix_bytes_ = 0;
};

}  // namespace xllm::qwen_image_21
