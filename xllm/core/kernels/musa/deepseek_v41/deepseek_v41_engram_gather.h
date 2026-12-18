/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <torch/torch.h>

#include <cstdint>

namespace xllm::kernel::musa {

void deepseek_v41_engram_cpu_lut_gather_2layers(const torch::Tensor& hashes,
                                                const torch::Tensor& weight0,
                                                const torch::Tensor& scales0,
                                                int64_t row_start0,
                                                const torch::Tensor& weight1,
                                                const torch::Tensor& scales1,
                                                int64_t row_start1,
                                                torch::Tensor out0,
                                                torch::Tensor out1);

}  // namespace xllm::kernel::musa
