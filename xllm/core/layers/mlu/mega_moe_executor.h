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

#include "core/layers/mlu/dense_mlp.h"
#include "core/layers/mlu/mega_moe_plan.h"
#include "core/layers/mlu/moe_gate.h"
#include "core/layers/mlu/routed_experts.h"
#include "kernels/mlu/bangc/include/bangc_mega_moe.h"
#include "platform/device.h"

namespace xllm::layer {

struct SharedExpert {
  MluDenseMLP mlp{nullptr};
  torch::nn::Linear gate{nullptr};
};

torch::Tensor weight_shared_output(SharedExpert& shared,
                                   const torch::Tensor& rows,
                                   const torch::Tensor& output);

class MegaMoeExecutor final {
 public:
  MegaMoeExecutor(const MegaMoeConfig& config,
                  const ParallelArgs& parallel,
                  RoutedExperts& experts,
                  MoEGate gate,
                  Stream& routed_stream,
                  Stream& shared_stream);
  static bool supported(const MegaMoeConfig& config,
                        torch::Device device,
                        int64_t group_size);

  struct DirectOutput {
    torch::Tensor rows;
    bool includes_shared;
  };

  std::optional<DirectOutput> try_direct(
      const torch::Tensor& rows,
      const std::optional<RoutedExperts::RouteInfo>& route,
      SharedExpert* shared) const;
  std::optional<torch::Tensor> try_dp(const torch::Tensor& rows,
                                      const std::vector<int32_t>& counts,
                                      SharedExpert& shared) const;
  torch::Tensor forward_shared(const torch::Tensor& rows,
                               SharedExpert& shared,
                               bool concurrent_allreduce = false) const;

 private:
  using Params = kernel::mlu::bangc::MegaMoeForwardParams;
  struct Inputs {
    MoEGateImpl::PackedRouting routing;
    RoutedExperts::Weights weights;
  };
  struct ChunkState;
  std::optional<Inputs> inputs() const;
  std::optional<MluDenseMLPImpl::SharedWeights> shared_weights(
      const SharedExpert& shared) const;
  torch::Tensor pack(const torch::Tensor& rows,
                     int64_t padded,
                     const Inputs& inputs) const;
  Params make_params(const torch::Tensor& rows,
                     int64_t padded,
                     const Inputs& inputs) const;
  torch::Tensor run_chunk(const MegaMoeChunk& chunk, Params params) const;
  torch::Tensor execute_single(Params params,
                               const MegaMoeChunk& chunk,
                               const Inputs& inputs,
                               SharedExpert& shared) const;
  torch::Tensor execute_pipeline(const torch::Tensor& rows,
                                 const MegaMoePlan& plan,
                                 const Inputs& inputs,
                                 SharedExpert& shared) const;
  torch::Tensor launch_shared(const torch::Tensor& rows,
                              SharedExpert& shared,
                              Stream& current) const;
  void finish_shared(torch::Tensor& output,
                     torch::Tensor& shared,
                     Stream& current) const;

  MegaMoeConfig config_;
  ProcessGroup* ep_group_;
  int64_t rank_;
  bool dp_compatible_;
  RoutedExperts& experts_;
  MoEGate gate_;
  Stream& routed_stream_;
  Stream& shared_stream_;
};
}  // namespace xllm::layer
