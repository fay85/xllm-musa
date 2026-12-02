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

#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/util/env_var.h"

namespace xllm {

#if defined(XLLM_TORCH_MUSA_290_POST1)
class CaptureAwareMcclGroup final : public c10d::ProcessGroupMCCL {
 public:
  CaptureAwareMcclGroup(c10::intrusive_ptr<c10d::Store> store,
                        int rank,
                        int size,
                        c10::intrusive_ptr<Options> options,
                        const torch::Device& device);
  ~CaptureAwareMcclGroup() override;

  static void wait_for_watchdogs(int device_index);
};
#endif

inline std::unique_ptr<c10d::ProcessGroupMCCL> create_mccl_group(
    const c10::intrusive_ptr<c10d::Store>& store,
    int rank,
    int size,
    const c10::intrusive_ptr<c10d::ProcessGroupMCCL::Options>& options,
    const torch::Device& device) {
#if defined(XLLM_TORCH_MUSA_290_POST1)
  return std::make_unique<CaptureAwareMcclGroup>(
      store, rank, size, options, device);
#else
  return std::make_unique<c10d::ProcessGroupMCCL>(store, rank, size, options);
#endif
}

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
    c10::intrusive_ptr<c10d::ProcessGroupMCCL::Options> pg_options =
        c10d::ProcessGroupMCCL::Options::create();
#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 7)
    pg_options->group_name = group_name;
#endif
    int32_t rank = global_rank;
    if (world_size != rank_size) {
      auto [local_rank, group_ranks] =
          get_group_rank(world_size, global_rank, rank_size, trans);
      rank = local_rank;
    }

    auto store = create_tcp_store(host, port, rank);
    pg_ = create_mccl_group(store, rank, rank_size, pg_options, device);
#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 7)
    // Reuse the CP collective stream instead of MCCL's separate unbatched P2P
    // communicator stream.
    if (group_name == "cp_group" &&
        util::get_bool_env("XLLM_MUSA_MCCL_EAGER_P2P", false)) {
      pg_->eagerConnectSingleDevice(device);
    }
#endif
    custom_all_reduce_ = std::make_unique<MusaCustomAllReduce>(
        rank, rank_size, group_name, device, store);
  }

#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 7)
  // torch_musa enqueues asyncOp=false collectives on the current Torch
  // stream. This mode can return null after enqueuing its watchdog work.
  void allgather_into_on_current_stream(torch::Tensor input,
                                        torch::Tensor output) {
    c10d::AllgatherOptions options;
    options.asyncOp = false;
    auto work = pg_->_allgather_base(output, input, options);
    if (work) {
      work->wait();
    }
  }

  torch::Tensor gather_rows_on_current_stream(torch::Tensor input) {
    auto output = torch::empty({world_size() * input.size(0), input.size(1)},
                               input.options());
    allgather_into_on_current_stream(input, output);
    return output;
  }

  torch::Tensor reduce_scatter_rows_on_current_stream(torch::Tensor input) {
    auto output = torch::empty({input.size(0) / world_size(), input.size(1)},
                               input.options());
    c10d::ReduceScatterOptions options;
    options.asyncOp = false;
    options.reduceOp = c10d::ReduceOp::SUM;
    auto work = pg_->_reduce_scatter_base(output, input, options);
    if (work) {
      work->wait();
    }
    return output;
  }
#endif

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
    c10::intrusive_ptr<c10d::ProcessGroupMCCL::Options> pg_options =
        c10d::ProcessGroupMCCL::Options::create();
#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 7)
    pg_options->group_name = group_name;
#endif
    auto store = create_tcp_store(host, port, local_rank);
    pg_ = create_mccl_group(store, local_rank, rank_size, pg_options, device);
#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 7)
    // Reuse the CP collective stream instead of MCCL's separate unbatched P2P
    // communicator stream.
    if (group_name == "cp_group" &&
        util::get_bool_env("XLLM_MUSA_MCCL_EAGER_P2P", false)) {
      pg_->eagerConnectSingleDevice(device);
    }
#endif
    // Explicit CP ranks take this constructor. Prefill PCP broadcasts and
    // allgathers on cp_group, and those collectives use this all-reduce.
    if (group_name == "cp_group") {
      custom_all_reduce_ = std::make_unique<MusaCustomAllReduce>(
          local_rank, rank_size, group_name, device, store);
    }
  }

  std::optional<torch::Tensor> allreduce_custom(
      torch::Tensor& input,
      const std::optional<torch::Tensor>& output = std::nullopt) {
    if (custom_all_reduce_) {
      return custom_all_reduce_->allreduce(input, output);
    }
    return std::nullopt;
  }

  std::optional<torch::Tensor> allreduce_tp_custom(torch::Tensor& input) {
    if (custom_all_reduce_) {
      return custom_all_reduce_->allreduce_tp(input);
    }
    return std::nullopt;
  }

  bool custom_allreduce_enabled() const {
    return custom_all_reduce_ != nullptr && custom_all_reduce_->enabled();
  }

  void long_prefill_host_barrier() {
    CHECK(custom_all_reduce_ != nullptr);
    custom_all_reduce_->long_prefill_host_barrier();
  }

 private:
  std::unique_ptr<MusaCustomAllReduce> custom_all_reduce_;
};

}  // namespace xllm
