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

namespace xllm::kernel::mlu::bangc {

// Scale has already been prepared as FP32 (1 + checkpoint weight).
torch::Tensor gr_group_norm(const torch::Tensor& x,
                            const torch::Tensor& prepared_scale,
                            int64_t streams,
                            double eps);

// Returns an undefined tensor outside the supported BF16 MLU weight shapes.
torch::Tensor pack_gr_down_inject(const torch::Tensor& down,
                                  const torch::Tensor& inject);
std::tuple<torch::Tensor, torch::Tensor> gr_down_inject(
    const torch::Tensor& normed,
    const torch::Tensor& packed);

// The up projection is retained by the caller. Sigmoid and product both
// preserve the original BF16 rounding boundaries before the stream mean.
torch::Tensor gr_mix(const torch::Tensor& normed,
                     const torch::Tensor& up_logits,
                     int64_t streams);

// Called only after the sublayer and its collective have completed. The
// product is rounded to BF16 before adding the residual.
torch::Tensor gr_residual_write(const torch::Tensor& residual,
                                const torch::Tensor& sublayer,
                                const torch::Tensor& inject,
                                int64_t streams);

}  // namespace xllm::kernel::mlu::bangc
