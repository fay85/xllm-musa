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

namespace xllm::layer::qwen4_exp {

// Independent Torch reference for the CPU lookup and request-state tests.
inline torch::Tensor reference_ngram_indices(const torch::Tensor& tokens,
                                             const torch::Tensor& history,
                                             const torch::Tensor& multipliers,
                                             const torch::Tensor& sizes,
                                             const torch::Tensor& offsets,
                                             int64_t heads_per_ngram,
                                             int64_t eos) {
  const int64_t ngram_size = multipliers.numel();
  auto input = tokens.to(torch::kCPU, torch::kLong);
  auto context =
      torch::cat({history.to(torch::kCPU, torch::kLong), input}, /*dim=*/0);
  auto factors = multipliers.to(torch::kCPU, torch::kLong);
  auto moduli = sizes.to(torch::kCPU, torch::kLong);
  auto bases = offsets.to(torch::kCPU, torch::kLong);
  auto result = torch::empty(
      {input.numel(), (ngram_size - 1) * heads_per_ngram}, input.options());
  auto mixed = input * factors[0];
  auto crossed_eos =
      torch::zeros_like(input, input.options().dtype(torch::kBool));
  for (int64_t shift = 1; shift < ngram_size; ++shift) {
    auto prior = context.slice(
        /*dim=*/0, ngram_size - 1 - shift, context.numel() - shift);
    crossed_eos.logical_or_(prior == eos);
    mixed = torch::bitwise_xor(
        mixed, torch::where(crossed_eos, eos, prior) * factors[shift]);
    const int64_t begin = (shift - 1) * heads_per_ngram;
    const int64_t end = begin + heads_per_ngram;
    result.slice(/*dim=*/1, begin, end)
        .copy_(mixed.unsqueeze(/*dim=*/1).remainder(
                   moduli.slice(/*dim=*/0, begin, end)) +
               bases.slice(/*dim=*/0, begin, end));
  }
  return result;
}

}  // namespace xllm::layer::qwen4_exp
