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

#include <glog/logging.h>

#include "kernels/mlu/bangc/src/qwen_moe_decode/shared.h"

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

bool supports_qwen_moe_topk(int64_t rows,
                            int64_t num_experts,
                            int64_t hidden_size,
                            int64_t topk,
                            int64_t ep_size,
                            int32_t ordinal) {
  const bool small = rows == 1 || rows == 2 || rows == 4 || rows == 96;
  const bool qwen38 = num_experts == 512 && hidden_size == 2560 && topk == 10 &&
                      ep_size == 8 &&
                      (small || rows == 8 || rows == 16 || rows == 32 ||
                       rows == 48 || rows == 64);
  const bool qwen4 = num_experts == 256 && hidden_size == 2048 && topk == 8 &&
                     ep_size == 2 && small;
  return (qwen38 || qwen4) && supports_qwen_moe_decode(ordinal);
}

bool supports_qwen_moe_expand(int64_t rows,
                              int64_t num_experts,
                              int64_t local_experts,
                              int64_t topk,
                              int64_t hidden_size,
                              int64_t ep_size,
                              int32_t ordinal) {
  const bool qwen38 = ep_size == 8 && local_experts == 64 &&
                      num_experts == 512 && topk == 10 && hidden_size == 2560;
  const bool qwen4 = ep_size == 2 && local_experts == 128 &&
                     num_experts == 256 && topk == 8 && hidden_size == 2048;
  const bool common = rows == 1 || rows == 2 || rows == 4 || rows == 8 ||
                      rows == 48 || rows == 96;
  const bool supported = (common && (qwen38 || qwen4)) ||
                         (qwen38 && (rows == 16 || rows == 32 || rows == 64));
  return supported && supports_qwen_moe_decode(ordinal);
}

bool supports_qwen_moe_shared_add(int64_t rows,
                                  int64_t hidden_size,
                                  int64_t topk,
                                  int64_t num_experts,
                                  int64_t ep_size,
                                  int64_t world_size,
                                  int32_t ordinal) {
  const bool tp2 = hidden_size == 2048 && topk == 8 && num_experts == 256 &&
                   ep_size == 2 && world_size == 2 && (rows == 1 || rows == 96);
  const bool tp8 = hidden_size == 2560 && topk == 10 && num_experts == 512 &&
                   ep_size == 8 && world_size == 8 && (rows == 8 || rows == 96);
  return (tp2 || tp8) && supports_qwen_moe_decode(ordinal);
}

bool supports_qwen_moe_swiglu_down(int64_t rows,
                                   int64_t num_experts,
                                   int64_t local_experts,
                                   int64_t topk,
                                   int64_t hidden_size,
                                   int64_t intermediate_size,
                                   int64_t ep_size,
                                   int32_t ordinal) {
  const bool small = rows == 1 || rows == 2 || rows == 4;
  const bool qwen38 = (small || rows == 8) && local_experts == 64 &&
                      topk == 10 && num_experts == 512 && hidden_size == 2560 &&
                      intermediate_size == 640 && ep_size == 8;
  const bool qwen4 = small && local_experts == 128 && topk == 8 &&
                     num_experts == 256 && hidden_size == 2048 &&
                     intermediate_size == 512 && ep_size == 2;
  return (qwen38 || qwen4) && supports_qwen_moe_decode(ordinal);
}

bool supports_qwen_moe_single_token(int64_t rows,
                                    int64_t num_experts,
                                    int64_t local_experts,
                                    int64_t topk,
                                    int64_t hidden_size,
                                    int64_t intermediate_size,
                                    int64_t ep_size,
                                    int32_t ordinal) {
  return rows == 1 && local_experts == 128 && topk == 8 && num_experts == 256 &&
         hidden_size == 2048 && intermediate_size == 512 && ep_size == 2 &&
         supports_qwen_moe_decode(ordinal);
}

bool supports_qwen_moe_silu96(int64_t rows,
                              int64_t num_experts,
                              int64_t local_experts,
                              int64_t topk,
                              int64_t hidden_size,
                              int64_t intermediate_size,
                              int64_t ep_size,
                              int32_t ordinal) {
  return rows == 96 && local_experts == 64 && topk == 10 &&
         num_experts == 512 && hidden_size == 2560 &&
         intermediate_size == 640 && ep_size == 8 &&
         supports_qwen_moe_decode(ordinal);
}

void qwen_moe_shared_add(cnrtQueue_t queue,
                         const void* gate,
                         const void* shared,
                         void* result,
                         int32_t rows,
                         int32_t hidden) {
  CHECK(gate != nullptr);
  CHECK(shared != nullptr);
  CHECK(result != nullptr);
  const bool valid_shape = (rows == 1 && hidden == 2048) ||
                           (rows == 8 && hidden == 2560) ||
                           (rows == 96 && (hidden == 2048 || hidden == 2560));
  CHECK(valid_shape) << "Unsupported qwen_moe_shared_add shape: rows=" << rows
                     << ", hidden=" << hidden;
  launch_qwen_moe_shared_add(queue, gate, shared, result, rows, hidden);
}

}  // namespace xllm::kernel::mlu::bangc
