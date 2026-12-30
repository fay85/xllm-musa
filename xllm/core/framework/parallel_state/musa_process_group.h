/* Copyright 2025-2026 The xLLM Authors.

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

#include <torch_musa/csrc/distributed/ProcessGroupMCCL.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <torch/csrc/distributed/c10d/PrefixStore.hpp>
#include <utility>
#include <vector>

#include "core/framework/parallel_state/musa/dsv41_custom_all_reduce.h"
#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/framework/parallel_state/musa/musa_shm_collective.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/platform/musa/musa_watchdog_capture_guard.h"

namespace xllm {

// MCCL, SHM and custom collectives must share the same group generation.
c10::intrusive_ptr<c10d::PrefixStore> make_musa_group_store(
    const c10::intrusive_ptr<c10d::Store>& store,
    const std::string& group_name,
    int32_t rank,
    int32_t world_size);

// Host operations have completed both SHM barriers before returning.
class MusaHostWork final : public c10d::Work {
 public:
  MusaHostWork() { finish(); }
};

class ProcessGroupImpl : public ProcessGroup {
 public:
  ProcessGroupImpl(int32_t global_rank,
                   int32_t world_size,
                   int32_t rank_size,
                   int32_t port,
                   bool trans,
                   const std::string& host,
                   const std::string& group_name,
                   const torch::Device& device)
      : ProcessGroup(global_rank, world_size, device) {
    int32_t rank = global_rank;
    if (world_size != rank_size) {
      auto [local_rank, group_ranks] =
          get_group_rank(world_size, global_rank, rank_size, trans);
      rank = local_rank;
    }

    store_ = init_mccl(rank, rank_size, port, host, group_name);
    group_name_ = group_name;
    local_rank_ = rank;
    rank_size_ = rank_size;
    // Only the tp_group all-reduce path consumes a custom AR from this generic
    // constructor; other groups (world_group, moe_tp_group, ...) would only
    // waste the IPC shared memory and store keys that init() allocates.
    if (group_name == "tp_group") {
      if (verify_and_select_dsv41_tp_custom_ar(store_, rank, rank_size)) {
        dsv41_custom_all_reduce_ = std::make_unique<Dsv41MusaCustomAllReduce>(
            rank, rank_size, group_name, device, store_);
      } else {
        custom_all_reduce_ = std::make_unique<MusaCustomAllReduce>(
            rank, rank_size, group_name, device, store_);
      }
    }
  }

  // The caller already resolved this rank's position inside group_ranks.
  ProcessGroupImpl(int32_t global_rank,
                   int32_t local_rank,
                   const std::vector<int32_t>& /*group_ranks*/,
                   int32_t world_size,
                   int32_t rank_size,
                   int32_t port,
                   const std::string& host,
                   const std::string& group_name,
                   const torch::Device& device)
      : ProcessGroup(global_rank, world_size, device) {
    store_ = init_mccl(local_rank, rank_size, port, host, group_name);
    group_name_ = group_name;
    local_rank_ = local_rank;
    rank_size_ = rank_size;
    // Explicit CP ranks take this constructor. Prefill PCP broadcasts and
    // allgathers on cp_group, and those collectives use this all-reduce.
    if (group_name == "cp_group") {
      custom_all_reduce_ = std::make_unique<MusaCustomAllReduce>(
          local_rank, rank_size, group_name, device, store_);
    }
  }

  void allreduce(torch::Tensor& input,
                 c10d::ReduceOp op = c10d::ReduceOp::SUM) override {
    if (op == c10d::ReduceOp::SUM && input.is_contiguous() &&
        input.device() == device()) {
      std::optional<torch::Tensor> output = allreduce_tp_custom(input);
      if (output.has_value()) {
        input.copy_(*output);
        return;
      }
    }
    ProcessGroup::allreduce(input, op);
  }

  c10::intrusive_ptr<c10d::Work> allreduce_async(
      torch::Tensor& input,
      c10d::ReduceOp op = c10d::ReduceOp::SUM) override {
    if (!input.device().is_cpu() || !supports_host_collectives()) {
      return ProcessGroup::allreduce_async(input, op);
    }
    if (shm_collective_) {
      shm_collective_->allreduce(input, op);
    }
    return c10::make_intrusive<MusaHostWork>();
  }

  c10::intrusive_ptr<c10d::Work> allgather_async(
      const torch::Tensor& input,
      std::vector<torch::Tensor>& outputs) override {
    if (!input.device().is_cpu() || !supports_host_collectives()) {
      return ProcessGroup::allgather_async(input, outputs);
    }
    if (shm_collective_) {
      shm_collective_->allgather(input, outputs);
    } else {
      CHECK_EQ(outputs.size(), 1);
      outputs.front().copy_(input);
    }
    return c10::make_intrusive<MusaHostWork>();
  }

  c10::intrusive_ptr<c10d::Work> allgather_base_async(
      const torch::Tensor& input,
      torch::Tensor& output) override {
    if (!input.device().is_cpu() || !supports_host_collectives()) {
      return ProcessGroup::allgather_base_async(input, output);
    }
    CHECK_EQ(output.dim(), input.dim() + 1);
    CHECK_EQ(output.size(0), world_size());
    auto outputs = output.unbind(0);
    return allgather_async(input, outputs);
  }

  torch::Tensor allgather_base_sync(const torch::Tensor& input) override {
    if (!input.device().is_cpu() || !supports_host_collectives()) {
      return ProcessGroup::allgather_base_sync(input);
    }
    auto shape = input.sizes().vec();
    shape.insert(shape.begin(), world_size());
    auto output = torch::empty(shape, input.options());
    allgather_base_async(input, output)->wait();
    return output;
  }

  void reduce_scatter(const torch::Tensor& input,
                      torch::Tensor& output) override {
    if (!input.device().is_cpu() || !supports_host_collectives()) {
      ProcessGroup::reduce_scatter(input, output);
    } else if (shm_collective_) {
      shm_collective_->reduce_scatter(input, output);
    } else {
      output.copy_(input.view(output.sizes()));
    }
  }

  c10::intrusive_ptr<c10d::Work> broadcast_async(
      torch::Tensor& input,
      int32_t root_rank = 0) override {
    if (!input.device().is_cpu() || !shm_collective_) {
      return ProcessGroup::broadcast_async(input, root_rank);
    }
    shm_collective_->broadcast(input, root_rank);
    return c10::make_intrusive<MusaHostWork>();
  }

  std::optional<torch::Tensor> allreduce_custom(
      const torch::Tensor& input,
      const std::optional<torch::Tensor>& output = std::nullopt) {
    if (custom_all_reduce_) {
      return custom_all_reduce_->allreduce(input, output);
    }
    return std::nullopt;
  }

  std::optional<torch::Tensor> allreduce_tp_custom(const torch::Tensor& input) {
    if (dsv41_custom_all_reduce_) {
      torch::Tensor borrowed = input;
      return dsv41_custom_all_reduce_->allreduce_tp(borrowed);
    }
    if (custom_all_reduce_) {
      return custom_all_reduce_->allreduce_tp(input);
    }
    return std::nullopt;
  }

  bool custom_allreduce_enabled() const {
    return custom_all_reduce_ != nullptr && custom_all_reduce_->enabled();
  }

  std::optional<torch::Tensor> dsv41_allreduce_tp_custom(torch::Tensor& input) {
    if (dsv41_custom_all_reduce_) {
      return dsv41_custom_all_reduce_->allreduce_tp(input);
    }
    return std::nullopt;
  }

  std::optional<torch::Tensor> dsv41_allgather_custom(
      torch::Tensor& input,
      const std::optional<torch::Tensor>& output = std::nullopt) {
    if (dsv41_custom_all_reduce_) {
      return dsv41_custom_all_reduce_->allgather(input, output);
    }
    return std::nullopt;
  }

  std::optional<std::pair<torch::Tensor, torch::Tensor>>
  dsv41_allreduce_mhc_post_norm_custom(
      torch::Tensor& input,
      const std::optional<torch::Tensor>& opt_addend,
      const torch::Tensor& residual,
      const torch::Tensor& h_post,
      const torch::Tensor& h_comb,
      const std::optional<torch::Tensor>& h_pre,
      const std::optional<torch::Tensor>& norm_w,
      double eps) {
    if (dsv41_custom_all_reduce_) {
      return dsv41_custom_all_reduce_->allreduce_mhc_post_norm(
          input, opt_addend, residual, h_post, h_comb, h_pre, norm_w, eps);
    }
    return std::nullopt;
  }

  std::optional<std::pair<torch::Tensor, torch::Tensor>>
  dsv41_w4a8_combine_ar_mhc_custom(
      const torch::Tensor& expert_output,
      const torch::Tensor& expert_ids,
      const torch::Tensor& route_rows,
      const torch::Tensor& route_weights,
      int64_t first_expert,
      const std::optional<torch::Tensor>& opt_addend,
      const torch::Tensor& residual,
      const torch::Tensor& h_post,
      const torch::Tensor& h_comb,
      const std::optional<torch::Tensor>& h_pre,
      const std::optional<torch::Tensor>& norm_w,
      double eps) {
    if (dsv41_custom_all_reduce_) {
      return dsv41_custom_all_reduce_->w4a8_combine_ar_mhc(expert_output,
                                                           expert_ids,
                                                           route_rows,
                                                           route_weights,
                                                           first_expert,
                                                           opt_addend,
                                                           residual,
                                                           h_post,
                                                           h_comb,
                                                           h_pre,
                                                           norm_w,
                                                           eps);
    }
    return std::nullopt;
  }

  int64_t dsv41_fused_mhc_max_rows_custom(int64_t hidden_size) const {
    if (dsv41_custom_all_reduce_) {
      return dsv41_custom_all_reduce_->fused_mhc_max_rows(hidden_size);
    }
    return 0;
  }

  bool dsv41_allgather_argmax_custom(torch::Tensor& packed_in,
                                     torch::Tensor& prev_out,
                                     torch::Tensor& tokens_out,
                                     int64_t step_col) {
    if (dsv41_custom_all_reduce_) {
      return dsv41_custom_all_reduce_->allgather_argmax(
          packed_in, prev_out, tokens_out, step_col);
    }
    return false;
  }

  bool try_broadcast_host_metadata(torch::Tensor& tensor,
                                   int32_t root_rank) override {
    if (supports_host_collectives()) {
      CHECK(tensor.device().is_cpu());
      broadcast(tensor, root_rank);
      return true;
    }
    broadcast_host_metadata(tensor, root_rank);
    return true;
  }

  void broadcast_host_metadata(torch::Tensor& tensor, int32_t root_rank) {
    CHECK(store_ != nullptr) << "Host metadata broadcast requires a store";
    CHECK(tensor.device().is_cpu() && tensor.is_contiguous());
    CHECK_GE(root_rank, 0);
    CHECK_LT(root_rank, rank_size_);
    static constexpr auto kHostMetadataStoreTimeout = std::chrono::seconds(120);
    const uint64_t sequence = ++host_metadata_sequence_;
    const std::string prefix = "xllm_host_metadata/" + group_name_ + "/" +
                               std::to_string(sequence) + "/";
    const std::string payload_key = prefix + "data";
    if (local_rank_ != root_rank) {
      store_->wait({payload_key}, kHostMetadataStoreTimeout);
      const auto payload = store_->get(payload_key);
      CHECK_EQ(payload.size(), tensor.nbytes())
          << "Host metadata byte size mismatch";
      std::memcpy(tensor.data_ptr(), payload.data(), payload.size());
      store_->set(prefix + std::to_string(local_rank_),
                  std::vector<uint8_t>{1});
      return;
    }

    const auto* bytes = static_cast<const uint8_t*>(tensor.const_data_ptr());
    store_->set(payload_key,
                std::vector<uint8_t>(bytes, bytes + tensor.nbytes()));
    std::vector<std::string> ack_keys;
    ack_keys.reserve(std::max<int32_t>(0, rank_size_ - 1));
    for (int32_t rank = 0; rank < rank_size_; ++rank) {
      if (rank != root_rank) {
        ack_keys.emplace_back(prefix + std::to_string(rank));
      }
    }
    if (!ack_keys.empty()) {
      store_->wait(ack_keys, kHostMetadataStoreTimeout);
      for (const auto& key : ack_keys) {
        store_->deleteKey(key);
      }
    }
    store_->deleteKey(payload_key);
  }

 private:
  bool supports_host_collectives() const {
    return world_size() == 1 || shm_collective_ != nullptr;
  }

  // Shared MCCL ProcessGroup + store setup used by both constructors. The only
  // per-constructor differences are how local_rank is resolved (the caller
  // does that) and which group builds a custom all-reduce (handled after this
  // returns).
  c10::intrusive_ptr<c10d::Store> init_mccl(int32_t local_rank,
                                            int32_t rank_size,
                                            int32_t port,
                                            const std::string& host,
                                            const std::string& group_name) {
    c10::intrusive_ptr<c10d::ProcessGroupMCCL::Options> pg_options =
        c10d::ProcessGroupMCCL::Options::create();
#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 7)
    pg_options->group_name = group_name;
#endif
    musa_capture_guard::ensure_linked();
    auto store = make_musa_group_store(create_tcp_store(host, port, local_rank),
                                       group_name,
                                       local_rank,
                                       rank_size);
    pg_ = std::make_unique<c10d::ProcessGroupMCCL>(
        store, local_rank, rank_size, pg_options);
    if (group_name == "tp_group" && rank_size > 1) {
      // Custom eager reductions must not leave MCCL initialization to capture.
      torch::Tensor warmup = torch::zeros(
          {1}, torch::TensorOptions().device(device()).dtype(torch::kBFloat16));
      std::vector<torch::Tensor> tensors = {warmup};
      pg_->allreduce(tensors)->wait();
    }
    // Keep MCCL for device collectives, point-to-point and all-to-all.
    shm_collective_ = MusaShmCollective::create(
        local_rank, rank_size, port, group_name, *store);
    return store;
  }

  c10::intrusive_ptr<c10d::Store> store_;
  std::string group_name_;
  int32_t local_rank_ = 0;
  int32_t rank_size_ = 1;
  std::atomic<uint64_t> host_metadata_sequence_{0};
  std::unique_ptr<MusaShmCollective> shm_collective_;
  std::unique_ptr<MusaCustomAllReduce> custom_all_reduce_;
  std::unique_ptr<Dsv41MusaCustomAllReduce> dsv41_custom_all_reduce_;
};

}  // namespace xllm
