/* Copyright 2025 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#if defined(XLLM_TORCH_MUSA)
#include <torch_musa/csrc/distributed/ProcessGroupMCCL.h>
#include "musa_custom_all_reduce.h"
#else
#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>
#endif

#include "process_group.h"

namespace xllm {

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
#if defined(XLLM_TORCH_MUSA)
    c10::intrusive_ptr<c10d::ProcessGroupMCCL::Options> pg_options =
        c10d::ProcessGroupMCCL::Options::create();
#else
    c10::intrusive_ptr<c10d::ProcessGroupNCCL::Options> pg_options =
        c10d::ProcessGroupNCCL::Options::create();
#if TORCH_VERSION_MAJOR > 2 ||     (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 7)
    pg_options->group_name = group_name;
#endif
#endif
    int32_t rank = global_rank;
    if (world_size != rank_size) {
      auto [local_rank, group_ranks] =
          get_group_rank(world_size, global_rank, rank_size, trans);
#if !defined(XLLM_TORCH_MUSA)
      pg_options->global_ranks_in_group = group_ranks;
#endif
      rank = local_rank;
    }

    auto store = create_tcp_store(host, port, rank);
#if defined(XLLM_TORCH_MUSA)
    pg_ = std::make_unique<c10d::ProcessGroupMCCL>(
        store, rank, rank_size, pg_options);
    custom_all_reduce_ = std::make_unique<MusaCustomAllReduce>(
        rank, rank_size, group_name, device, store);
#else
    pg_ = std::make_unique<c10d::ProcessGroupNCCL>(
        store, rank, rank_size, pg_options);
#endif
  }

#if defined(XLLM_TORCH_MUSA)
  std::optional<torch::Tensor> allreduce_custom(
      torch::Tensor& input,
      const std::optional<torch::Tensor>& output = std::nullopt) override {
    if (custom_all_reduce_) {
      return custom_all_reduce_->allreduce(input, output);
    }
    return std::nullopt;
  }

 private:
  std::unique_ptr<MusaCustomAllReduce> custom_all_reduce_;
#endif
};

}  // namespace xllm
