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

#include <torch/types.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <torch/csrc/distributed/c10d/PrefixStore.hpp>
#include <torch/csrc/distributed/c10d/Types.hpp>
#include <vector>

namespace xllm {

// One group per shared mapping. Every rank submits host collectives in the
// same order. Device broadcasts use the MCCL process group.
class MusaShmCollective final {
 public:
  static std::unique_ptr<MusaShmCollective> create(
      int32_t rank,
      int32_t world_size,
      int32_t port,
      const std::string& group_name,
      c10d::PrefixStore& store);
  ~MusaShmCollective();

  void broadcast(torch::Tensor& input, int32_t root_rank);
  void allreduce(torch::Tensor& input, c10d::ReduceOp op);
  void allgather(const torch::Tensor& input,
                 std::vector<torch::Tensor>& outputs);
  void reduce_scatter(const torch::Tensor& input, torch::Tensor& output);

 private:
  enum class Operation { Broadcast, AllGather, AllReduce, ReduceScatter };
  struct Descriptor;
  struct ShmHeader;
  MusaShmCollective(int32_t rank,
                    int32_t world_size,
                    int32_t port,
                    std::string group_name);
  bool map_shm(const std::string& name);
  bool init_shm(c10d::Store& store);
  uint8_t* slot_ptr(int32_t rank) const;
  void wait_for_seq(const std::atomic<uint64_t>& flag,
                    uint64_t target,
                    int32_t peer) const;
  void enter_barrier(const Descriptor& descriptor);
  void exit_barrier();
  void reduce(const torch::Tensor& input,
              torch::Tensor& output,
              int32_t target,
              c10d::ReduceOp op);

  const int32_t rank_;
  const int32_t world_size_;
  const int32_t port_;
  const std::string group_name_;
  int shm_fd_ = -1;
  void* shm_base_ = nullptr;
  size_t shm_total_bytes_ = 0;
  ShmHeader* header_ = nullptr;
  uint8_t* slots_base_ = nullptr;
  uint64_t seq_ = 0;
  std::chrono::milliseconds barrier_timeout_{std::chrono::seconds(60)};
  std::mutex mu_;
};

}  // namespace xllm
