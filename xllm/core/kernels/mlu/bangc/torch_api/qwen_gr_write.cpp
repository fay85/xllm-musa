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
#include <framework/core/MLUStream.h>

#include "kernels/mlu/bangc/include/qwen_gr.h"
#include "kernels/mlu/bangc/torch_api/common/gr_tensor.h"

namespace xllm::kernel::mlu::bangc {

torch::Tensor gr_residual_write(const torch::Tensor& residual,
                                const torch::Tensor& sublayer,
                                const torch::Tensor& inject,
                                int64_t streams) {
  const int64_t hidden = gr_hidden_size(residual, streams);
  check_gr_activation(sublayer, residual.device());
  check_gr_activation(inject, residual.device());
  CHECK_EQ(sublayer.size(0), residual.size(0));
  CHECK_EQ(sublayer.size(1), hidden);
  CHECK_EQ(inject.size(0), residual.size(0));
  CHECK_EQ(inject.size(1), streams);
  const torch::DeviceGuard guard(residual.device());
  auto output = torch::empty(residual.sizes(), residual.options());
  if (output.numel() == 0) {
    return output;
  }
  launch_gr_write(torch_mlu::getCurMLUStream(),
                  residual.size(0),
                  streams,
                  hidden,
                  gr_tensor_view(residual),
                  gr_tensor_view(sublayer),
                  gr_tensor_view(inject),
                  output.data_ptr(),
                  gr_core_count());
  return output;
}

}  // namespace xllm::kernel::mlu::bangc
