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
#include "kernels/mlu/bangc/include/qwen_qsa_topk.h"

#include <cn_api.h>
#include <cnrt.h>
#include <framework/core/MLUStream.h>
#include <glog/logging.h>

#include "kernels/mlu/bangc/src/qwen_qsa_topk/launchers.h"

namespace xllm::kernel::mlu::bangc {
namespace {
constexpr int64_t kSelectedPools = 512;
constexpr int64_t kPoolSize = 4;
constexpr int64_t kMaximumRows = 512;
constexpr int64_t kMaximumPools = 16384;
}  // namespace

bool supports_qwen_qsa_topk(const torch::Tensor& scores,
                            const torch::Tensor& visible,
                            int64_t count,
                            int64_t pool_size) {
  return scores.defined() && visible.defined() &&
         scores.device().is_privateuseone() && scores.dim() == 2 &&
         (scores.scalar_type() == torch::kFloat32 ||
          scores.scalar_type() == torch::kBFloat16) &&
         scores.size(0) > 0 && scores.size(0) <= kMaximumRows &&
         scores.size(1) > kSelectedPools && scores.size(1) < kMaximumPools &&
         visible.device() == scores.device() && visible.dim() == 1 &&
         visible.numel() == scores.size(0) &&
         visible.scalar_type() == torch::kInt32 && count == kSelectedPools &&
         pool_size == kPoolSize;
}

torch::Tensor qwen_qsa_topk(const torch::Tensor& scores,
                            const torch::Tensor& visible) {
  CHECK(supports_qwen_qsa_topk(scores, visible, kSelectedPools, kPoolSize));
  const torch::DeviceGuard guard(scores.device());
  int32_t ordinal = 0;
  int32_t cores = 0;
  CNcontext context;
  CNctxConfigParam config;
  CHECK_EQ(cnrtGetDevice(&ordinal), cnrtSuccess);
  CHECK_EQ(cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, ordinal),
           cnrtSuccess);
  CHECK_EQ(cnCtxGetCurrent(&context), CN_SUCCESS);
  CHECK_EQ(
      cnGetCtxConfigParam(context, CN_CTX_CONFIG_VISIBLE_CLUSTER_NUM, &config),
      CN_SUCCESS);
  CHECK_GT(cores, 0);
  CHECK_GT(config.visibleClusterNumber, 0);
  const torch::Tensor values = scores.to(torch::kFloat32).contiguous();
  // The frozen selector expects initial length plus query offset + 1.
  // Each production row is one independent query, so initial = visible - 1.
  const torch::Tensor initial = visible.to(torch::kInt64).contiguous() - 1;
  torch::Tensor output = torch::empty({scores.size(0), kSelectedPools},
                                      scores.options().dtype(torch::kInt32));
  launch_qwen_qsa_topk(torch_mlu::getCurMLUStream(),
                       values.data_ptr<float>(),
                       initial.data_ptr<int64_t>(),
                       output.data_ptr<int32_t>(),
                       static_cast<int32_t>(scores.size(0)),
                       static_cast<int32_t>(scores.size(1)),
                       /*span=*/1,
                       cores,
                       config.visibleClusterNumber);
  return output;
}
}  // namespace xllm::kernel::mlu::bangc
