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

#include "kernels/mlu/bangc/include/clamp_swiglu.h"

#include <cnrt.h>
#include <framework/core/MLUStream.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <cstdint>
#include <limits>

#include "kernels/mlu/bangc/src/clamp_swiglu/launch.h"
#include "util/tensor_helper.h"

namespace xllm::kernel::mlu::bangc {
bool clamp_swiglu_supported(const torch::Tensor& x, double limit) {
  return x.defined() && x.device().is_privateuseone() && x.dim() == 2 &&
         x.is_contiguous() && x.size(1) > 0 && x.size(1) % 2 == 0 &&
         x.size(1) / 2 <= std::numeric_limits<int32_t>::max() &&
         x.size(0) <= std::numeric_limits<int32_t>::max() &&
         (x.scalar_type() == torch::kFloat16 ||
          x.scalar_type() == torch::kBFloat16 ||
          x.scalar_type() == torch::kFloat32) &&
         has_effective_swiglu_limit(limit);
}

torch::Tensor clamp_swiglu(const torch::Tensor& x, double limit) {
  CHECK(clamp_swiglu_supported(x, limit));
  const int64_t width = x.size(1) / 2;
  const torch::DeviceGuard guard(x.device());
  torch::Tensor output = torch::empty({x.size(0), width}, x.options());
  if (x.size(0) == 0) {
    return output;
  }
  ClampDType dtype = ClampDType::FLOAT32;
  if (x.scalar_type() == torch::kFloat16) {
    dtype = ClampDType::FLOAT16;
  } else if (x.scalar_type() == torch::kBFloat16) {
    dtype = ClampDType::BFLOAT16;
  }
  const cnrtRet_t status = launch_clamp_swiglu(dtype,
                                               x.const_data_ptr(),
                                               output.mutable_data_ptr(),
                                               static_cast<int32_t>(x.size(0)),
                                               static_cast<int32_t>(width),
                                               output.stride(0),
                                               static_cast<float>(limit),
                                               torch_mlu::getCurMLUStream());
  CHECK_EQ(status, cnrtSuccess);
  return output;
}
}  // namespace xllm::kernel::mlu::bangc
