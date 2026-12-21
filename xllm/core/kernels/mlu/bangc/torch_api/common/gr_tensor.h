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

#include <cn_api.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <cstdint>
#include <limits>

#include "kernels/mlu/bangc/src/qwen_gr/launchers.h"
#include "kernels/mlu/bangc/torch_api/common/tensor_view.h"

namespace xllm::kernel::mlu::bangc {

inline GrView gr_tensor_view(const torch::Tensor& value) {
  tensor_span_bytes(value);
  return {
      value.data_ptr(), value.stride(0), value.dim() > 1 ? value.stride(1) : 0};
}

inline void check_gr_activation(const torch::Tensor& value,
                                const torch::Device& device) {
  CHECK(value.defined());
  CHECK_EQ(value.dim(), 2);
  CHECK_EQ(value.scalar_type(), torch::kBFloat16);
  CHECK(value.device() == device);
  tensor_span_bytes(value);
}

inline int64_t gr_hidden_size(const torch::Tensor& value, int64_t streams) {
  CHECK(value.defined());
  CHECK(value.device().is_privateuseone());
  check_gr_activation(value, value.device());
  CHECK_GT(streams, 0);
  CHECK_GT(value.size(1), 0);
  CHECK_EQ(value.size(1) % streams, 0);
  return value.size(1) / streams;
}

inline int32_t gr_core_count() {
  int32_t device = 0;
  int32_t ipus = 0;
  CHECK_EQ(cnrtGetDevice(&device), cnrtSuccess);
  CHECK_EQ(cnrtDeviceGetAttribute(&ipus, cnrtAttrMcorePerCluster, device),
           cnrtSuccess);
  CNcontext context;
  CNctxConfigParam configuration;
  CHECK_EQ(cnCtxGetCurrent(&context), CN_SUCCESS);
  CHECK_EQ(cnGetCtxConfigParam(
               context, CN_CTX_CONFIG_VISIBLE_CLUSTER_NUM, &configuration),
           CN_SUCCESS);
  const int64_t cores =
      static_cast<int64_t>(configuration.visibleClusterNumber) * ipus;
  CHECK_GT(cores, 0);
  CHECK_LE(cores, std::numeric_limits<int32_t>::max());
  return static_cast<int32_t>(cores);
}

}  // namespace xllm::kernel::mlu::bangc
