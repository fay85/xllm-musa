/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <torch/torch.h>

#include <cstdlib>
#include <cstdint>
#include <string>

namespace xllm {

inline constexpr int64_t kDsv4MateModel1BytesPerToken = 584;
inline constexpr int64_t kDsv4MateModel1PageAlignment = 576;

inline int64_t dsv4_mate_model1_page_stride(int64_t block_size) {
  const int64_t page_bytes = block_size * kDsv4MateModel1BytesPerToken;
  return ((page_bytes + kDsv4MateModel1PageAlignment - 1) /
          kDsv4MateModel1PageAlignment) *
         kDsv4MateModel1PageAlignment;
}

struct DeepSeekV4CachePolicy {
  torch::ScalarType index_dtype = torch::kInt8;
  int64_t index_dtype_size = 1;
  bool has_indexer_cache_scale = true;
  torch::ScalarType scale_dtype = torch::kFloat16;
  int64_t scale_dtype_size = 2;
};

inline bool use_dsv4_musa_flashmla_cache_layout() {
#if defined(XLLM_TORCH_MUSA)
  const char* value =
      std::getenv("XLLM_DSV4_MUSA_FLASHMLA_CACHE_LAYOUT");
  return value != nullptr && std::string(value) != "0" &&
         std::string(value) != "false" && std::string(value) != "FALSE";
#else
  return false;
#endif
}

inline bool use_dsv4_musa_mate_fused_dsa_cache() {
#if defined(XLLM_TORCH_MUSA)
  const char* value = std::getenv("XLLM_DSV4_MUSA_MATE_FUSED_DSA");
  return value != nullptr && std::string(value) != "0" &&
         std::string(value) != "false" && std::string(value) != "FALSE";
#else
  return false;
#endif
}

inline int64_t dsv4_cache_head_dim(int64_t model_head_dim) {
  constexpr int64_t kFlashMlaRopeHeadDim = 64;
  return use_dsv4_musa_flashmla_cache_layout()
             ? model_head_dim + kFlashMlaRopeHeadDim
             : model_head_dim;
}

inline DeepSeekV4CachePolicy get_dsv4_cache_policy(
    torch::ScalarType model_dtype) {
  DeepSeekV4CachePolicy policy;
#if defined(USE_MLU)
  policy.index_dtype = model_dtype;
  policy.index_dtype_size =
      static_cast<int64_t>(torch::elementSize(model_dtype));
  policy.has_indexer_cache_scale = false;
  policy.scale_dtype_size = 0;
#else
  policy.index_dtype_size =
      static_cast<int64_t>(torch::elementSize(policy.index_dtype));
  policy.scale_dtype_size =
      static_cast<int64_t>(torch::elementSize(policy.scale_dtype));
#endif
  return policy;
}

}  // namespace xllm
