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

#include "kernels/mlu/bangc/include/qwen_moe_decode.h"

namespace xllm::kernel::mlu::bangc {

bool supports_qwen_moe_decode(int32_t ordinal) {
  int32_t current = -1;
  if (cnrtGetDevice(&current) != cnrtSuccess || current != ordinal) {
    return false;
  }
  static thread_local int32_t cached_device = -1;
  static thread_local bool supported = false;
  if (ordinal == cached_device) {
    return supported;
  }
  int32_t clusters = 0;
  int32_t cores = 0;
  int32_t nram = 0;
  int32_t wram = 0;
  supported =
      cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, ordinal) ==
          cnrtSuccess &&
      cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, ordinal) ==
          cnrtSuccess &&
      cnrtDeviceGetAttribute(&nram, cnrtAttrNramSizePerMcore, ordinal) ==
          cnrtSuccess &&
      cnrtDeviceGetAttribute(&wram, cnrtAttrWramSizePerMcore, ordinal) ==
          cnrtSuccess &&
      clusters == 8 && cores == 4 && nram >= 512 * 1024 && wram >= 512 * 1024;
  cached_device = ordinal;
  return supported;
}

bool supports_qwen_moe_expand(int64_t rows,
                              int64_t num_experts,
                              int64_t local_experts,
                              int64_t topk,
                              int64_t hidden_size,
                              int64_t ep_size,
                              int32_t ordinal) {
  const bool qwen38 = ep_size == 8 && local_experts == 64 &&
                      num_experts == 512 && topk == 10 && hidden_size == 2560 &&
                      (rows == 32 || rows == 48 || rows == 64 || rows == 96);
  const bool qwen4 = ep_size == 2 && local_experts == 128 &&
                     num_experts == 256 && topk == 8 && hidden_size == 2048 &&
                     (rows == 48 || rows == 96);
  return (qwen38 || qwen4) && supports_qwen_moe_decode(ordinal);
}

bool supports_qwen_moe_quant_expand(int64_t rows,
                                    int64_t num_experts,
                                    int64_t local_experts,
                                    int64_t topk,
                                    int64_t hidden_size,
                                    int64_t ep_size,
                                    int32_t ordinal) {
  const bool valid_batch =
      (rows == 32 || rows == 48 || rows == 64 || rows == 96);
  const bool qwen38 = ep_size == 8 && local_experts == 64 &&
                      num_experts == 512 && topk == 10 && hidden_size == 2560 &&
                      valid_batch;
  const bool qwen4 = ep_size == 2 && local_experts == 128 &&
                     num_experts == 256 && topk == 8 && hidden_size == 2048 &&
                     valid_batch;
  return (qwen38 || qwen4) && supports_qwen_moe_decode(ordinal);
}

bool supports_qwen_moe_silu(int64_t rows,
                            int64_t local_experts,
                            int64_t intermediate_size,
                            int32_t ordinal) {
  // Small-batch decode fast path; large prefill batches are faster in TMO.
  return rows > 0 && rows <= 96 && local_experts > 0 && local_experts <= 512 &&
         intermediate_size > 0 && intermediate_size <= 2048 &&
         intermediate_size % 64 == 0 && supports_qwen_moe_decode(ordinal);
}

}  // namespace xllm::kernel::mlu::bangc
