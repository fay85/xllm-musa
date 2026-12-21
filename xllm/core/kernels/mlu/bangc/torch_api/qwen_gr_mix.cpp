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

torch::Tensor gr_mix(const torch::Tensor& normed,
                     const torch::Tensor& up_logits,
                     int64_t streams) {
  const int64_t hidden = gr_hidden_size(normed, streams);
  check_gr_activation(up_logits, normed.device());
  CHECK(up_logits.sizes() == normed.sizes());
  const torch::DeviceGuard guard(normed.device());
  auto output = torch::empty({normed.size(0), hidden}, normed.options());
  if (output.numel() == 0) {
    return output;
  }
  launch_gr_mix(torch_mlu::getCurMLUStream(),
                normed.size(0),
                streams,
                hidden,
                gr_tensor_view(normed),
                gr_tensor_view(up_logits),
                output.data_ptr(),
                gr_core_count());
  return output;
}

}  // namespace xllm::kernel::mlu::bangc
