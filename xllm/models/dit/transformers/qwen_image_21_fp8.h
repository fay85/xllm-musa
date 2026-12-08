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

#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

#include "core/framework/state_dict/state_dict.h"
#include "core/kernels/musa/dit_fp8.h"

namespace xllm::qwen_image_21 {

class RowwiseFp8ProjectionImpl final : public torch::nn::Module {
 public:
  RowwiseFp8ProjectionImpl(const StateDict& state_dict,
                           std::initializer_list<std::string_view> prefixes,
                           const torch::Device& device) {
    std::vector<torch::Tensor> quantized;
    std::vector<torch::Tensor> scales;
    quantized.reserve(prefixes.size());
    scales.reserve(prefixes.size());
    for (const auto prefix : prefixes) {
      const std::string name(prefix);
      const auto weight = state_dict.get_tensor(name + "_weight_qdata");
      const auto scale = state_dict.get_tensor(name + "_weight_scale");
      CHECK(weight.defined() && scale.defined())
          << "Missing QwenImage21 FP8 weight or scale " << state_dict.prefix()
          << name;
      CHECK(weight.scalar_type() == torch::kFloat8_e4m3fn);
      CHECK(scale.scalar_type() == torch::kFloat32);
      CHECK_EQ(weight.dim(), 2);
      CHECK(scale.sizes() == torch::IntArrayRef({weight.size(0), 1}));
      quantized.emplace_back(weight.view(torch::kUInt8));
      scales.emplace_back(scale);
    }
    auto weight =
        (quantized.size() == 1 ? quantized.front() : torch::cat(quantized, 0))
            .view(torch::kFloat8_e4m3fn);
    auto scale = scales.size() == 1 ? scales.front() : torch::cat(scales, 0);
    weight_ = register_buffer("weight",
                              weight.to(weight.options().device(device),
                                        /*non_blocking=*/false,
                                        /*copy=*/true));
    scale_ = register_buffer("weight_scale",
                             scale.to(scale.options().device(device),
                                      /*non_blocking=*/false,
                                      /*copy=*/true));
  }

  torch::Tensor forward(const torch::Tensor& input, bool swiglu = false) {
    CHECK_EQ(input.size(-1), weight_.size(1) * (swiglu ? 2 : 1));
    if (input.device().type() != torch::kPrivateUse1 ||
        input.scalar_type() != torch::kBFloat16) {
      auto activation = input;
      if (swiglu) {
        const auto parts = input.chunk(/*chunks=*/2, /*dim=*/-1);
        activation = torch::silu(parts[0]) * parts[1];
      }
      const auto weight =
          (weight_.to(torch::kFloat32) * scale_).to(activation.scalar_type());
      return torch::matmul(activation, weight.t());
    }
    CHECK_EQ(input.dim(), 3);
    LOG_FIRST_N(INFO, 1)
        << "QwenImage21 DiT using native MUSA rowwise FP8 GEMM";
    auto flattened = input.flatten(0, 1).contiguous();
    auto [quantized, scales] =
        kernel::musa::dit_quantize_fp8_per_row(flattened, swiglu);
    return kernel::musa::dit_fp8_rowwise_gemm(
               quantized, scales, weight_, scale_)
        .view({input.size(0), input.size(1), weight_.size(0)});
  }

  torch::Tensor forward_quantized(const torch::Tensor& quantized,
                                  const torch::Tensor& scales,
                                  int64_t batch,
                                  int64_t seq_len) {
    CHECK_EQ(quantized.size(1), weight_.size(1));
    LOG_FIRST_N(INFO, 1)
        << "QwenImage21 DiT using native MUSA rowwise FP8 GEMM";
    return kernel::musa::dit_fp8_rowwise_gemm(
               quantized, scales, weight_, scale_)
        .view({batch, seq_len, weight_.size(0)});
  }

 private:
  torch::Tensor weight_;
  torch::Tensor scale_;
};
TORCH_MODULE(RowwiseFp8Projection);

}  // namespace xllm::qwen_image_21
