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

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "core/layers/mlu/deepseek_v32/deepseek_v32_sparse_moe_block.h"

namespace xllm {
namespace layer {

class JoyaiSparseMoEBlockImpl final : public DeepseekV32SparseMoEBlockImpl {
 public:
  JoyaiSparseMoEBlockImpl() = default;
  JoyaiSparseMoEBlockImpl(const ModelArgs& model_args,
                          const QuantArgs& quant_args,
                          const ParallelArgs& parallel_args,
                          const torch::TensorOptions& options,
                          const std::shared_ptr<Stream>& routed_comm_stream,
                          const std::shared_ptr<Stream>& shared_compute_stream,
                          const std::string& module_prefix = "");

  void load_state_dict(const StateDict& state_dict) override;

  torch::Tensor forward_joyai(torch::Tensor x,
                              bool enable_moe_all2all,
                              const CommFns& comm_fns);
  bool can_use_dp_local_shared(const PrepOut& prep) const;
  torch::Tensor forward_dp_local_shared(const PrepOut& prep,
                                        const ModelInputParams& input_params,
                                        const CommFns& comm_fns);

 private:
  std::optional<FusedMoEImpl::RouteInfo> maybe_joyai_route(
      const torch::Tensor& hidden_states) const;

  bool joyai_fused_router_eligible_ = false;
  int64_t hidden_size_ = 0;
  double route_scale_ = 1.0;
  torch::Tensor joyai_gate_weight_;
  torch::Tensor joyai_bias_f32_;
};

TORCH_MODULE(JoyaiSparseMoEBlock);

}  // namespace layer
}  // namespace xllm
