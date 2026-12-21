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

#include <cmath>

#include "kernels/mlu/bangc/include/qwen_gr.h"
#include "kernels/mlu/bangc/torch_api/common/gr_tensor.h"

namespace xllm::kernel::mlu::bangc {

torch::Tensor gr_group_norm(const torch::Tensor& x,
                            const torch::Tensor& prepared_scale,
                            int64_t streams,
                            double eps) {
  const int64_t hidden = gr_hidden_size(x, streams);
  CHECK(std::isfinite(eps) && eps > 0);
  CHECK(prepared_scale.defined());
  CHECK_EQ(prepared_scale.dim(), 1);
  CHECK_EQ(prepared_scale.scalar_type(), torch::kFloat32);
  CHECK(prepared_scale.device() == x.device());
  CHECK(prepared_scale.numel() == hidden ||
        prepared_scale.numel() == x.size(1));
  const torch::DeviceGuard guard(x.device());
  auto output = torch::empty(x.sizes(), x.options());
  if (output.numel() == 0) {
    return output;
  }
  launch_gr_norm(torch_mlu::getCurMLUStream(),
                 x.size(0),
                 streams,
                 hidden,
                 static_cast<float>(eps),
                 gr_tensor_view(x),
                 gr_tensor_view(prepared_scale),
                 prepared_scale.numel() == hidden,
                 output.data_ptr(),
                 gr_core_count());
  return output;
}

}  // namespace xllm::kernel::mlu::bangc
