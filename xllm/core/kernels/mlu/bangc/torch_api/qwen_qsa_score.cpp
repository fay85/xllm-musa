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
#include "kernels/mlu/bangc/include/qwen_qsa_score.h"

#include <framework/core/MLUStream.h>
#include <glog/logging.h>

#include <cmath>

#include "kernels/mlu/bangc/src/qwen_qsa_score/launchers.h"
#include "kernels/mlu/bangc/torch_api/common/tensor_view.h"
namespace xllm::kernel::mlu::bangc {
torch::Tensor score_qwen_qsa(const torch::Tensor& query,
                             const torch::Tensor& cache,
                             const torch::Tensor& table,
                             const torch::Tensor& visible,
                             int64_t groups,
                             int64_t pool_ratio,
                             torch::ScalarType output_dtype) {
  CHECK(output_dtype == torch::kFloat32 || output_dtype == torch::kBFloat16);
  CHECK(visible.dim() == 1 || (visible.dim() == 2 && visible.size(1) == 1));
  const auto visibility = visible.reshape({-1, 1});
  CHECK_EQ(query.dim(), 3);
  CHECK_GT(query.size(1), 0);
  CHECK_GT(query.size(2), 0);
  CHECK_EQ(query.scalar_type(), torch::kBFloat16);
  const int64_t head_dim = query.size(2);
  CHECK_LE(query.size(1), 64);
  CHECK_LE(head_dim, 512);
  CHECK_EQ(cache.dim(), 4);
  CHECK_GT(cache.size(0), 0);
  CHECK_EQ(cache.size(1), 1);
  CHECK_GT(cache.size(2), 0);
  CHECK_GE(cache.size(3), 2 * head_dim);
  CHECK_EQ(cache.scalar_type(), query.scalar_type());
  CHECK_GT(pool_ratio, 0);
  const int64_t page_size = cache.size(2);
  // The summary writer requires complete pools to fit within a page.
  CHECK_EQ(page_size % pool_ratio, 0);
  CHECK_EQ(table.dim(), 2);
  CHECK_GT(table.size(0), 0);
  CHECK_EQ(visibility.dim(), 2);
  CHECK_EQ(visibility.size(0), query.size(0));
  CHECK_EQ(visibility.size(1), 1);
  CHECK_EQ(query.size(0) % table.size(0), 0);
  CHECK_GE(groups, 0);
  CHECK_LE(groups, table.size(1) * (page_size / pool_ratio));
  CHECK(query.device().is_privateuseone());
  for (const auto& tensor : {cache, table, visibility}) {
    CHECK(tensor.device() == query.device());
  }
  for (const auto& tensor : {table, visibility}) {
    CHECK(tensor.scalar_type() == torch::kInt32 ||
          tensor.scalar_type() == torch::kInt64);
  }
  for (const auto& tensor : {query, cache, table, visibility}) {
    for (int64_t dim = 0; dim < tensor.dim(); ++dim) {
      CHECK_GT(tensor.stride(dim), 0);
    }
  }
  const torch::DeviceGuard guard(query.device());
  auto scores = torch::empty({query.size(0), groups},
                             query.options().dtype(output_dtype));
  if (scores.numel() == 0) {
    return scores;
  }
  const float divisor =
      static_cast<float>(std::sqrt(static_cast<double>(head_dim)));
  score(torch_mlu::getCurMLUStream(),
        qsa_tensor_view(query),
        qsa_tensor_view(cache),
        qsa_tensor_view(table),
        qsa_tensor_view(visibility),
        scores.data_ptr(),
        table.size(0),
        query.size(0) / table.size(0),
        query.size(1),
        head_dim,
        page_size,
        pool_ratio,
        groups,
        1.0f / divisor,
        pool_ratio,
        output_dtype == torch::kBFloat16);
  return scores;
}
}  // namespace xllm::kernel::mlu::bangc
