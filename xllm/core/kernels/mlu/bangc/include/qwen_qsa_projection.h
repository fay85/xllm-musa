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

#include <torch/torch.h>

#include <cstdint>

namespace xllm::kernel::mlu::bangc {

// CP gathers dense rows before writing the globally replicated cache.
enum class QsaProjectionCacheMode : int8_t { PAGED = 0, DENSE = 1 };

struct QsaProjectionInput {
  torch::Tensor input;
  torch::Tensor qkv_weight;
  // Optional W8A8 dynamic quantization parameters for INT8 qkv_weight.
  torch::Tensor qkv_weight_scale;
  torch::Tensor qkv_input_smooth;
  torch::Tensor index_weight;
  torch::Tensor q_gamma;
  torch::Tensor k_gamma;
  torch::Tensor index_gamma;
  torch::Tensor cosine;
  torch::Tensor sine;
  torch::Tensor slots;
  // As in KVCache, logical records and the three cache storages are disjoint.
  torch::Tensor key_cache;
  torch::Tensor value_cache;
  torch::Tensor index_cache;
  int64_t query_heads = 0;
  int64_t index_heads = 0;
  double eps = 1e-6;
  // False preserves raw BF16 IQ for dense attention or deferred preparation.
  bool prepare_index_query = true;
  QsaProjectionCacheMode cache_mode = QsaProjectionCacheMode::PAGED;
};

struct QsaProjectionOutput {
  torch::Tensor query;
  torch::Tensor gate;
  torch::Tensor index_query;
  // Defined only in DENSE mode. PAGED mode writes the supplied caches.
  torch::Tensor key;
  torch::Tensor value;
  torch::Tensor packed_index;
};

bool supports_qwen_qsa_projection(const QsaProjectionInput& input);
QsaProjectionOutput qwen_qsa_projection(const QsaProjectionInput& input);

// PAGED single-token decode. The last output includes the standalone IndexQ
// normalization and rotation, even when the general path would defer them.
bool supports_qwen_qsa_decode_projection(const QsaProjectionInput& input);
QsaProjectionOutput qwen_qsa_decode_projection(const QsaProjectionInput& input);

// CP2 with 2048 new tokens per request, evenly partitioned. The caller starts
// AllGather on the [local_rows, 768] buffer and runs local projection before
// waiting. Restore uses global slots and the original rank-to-request order.
bool supports_qwen_qsa_cp_projection(const QsaProjectionInput& input);
torch::Tensor qwen_qsa_cp_cache_projection(const QsaProjectionInput& input);
QsaProjectionOutput qwen_qsa_cp_local_projection(
    const QsaProjectionInput& input);
void qwen_qsa_cp_restore_cache(const torch::Tensor& gathered,
                               const torch::Tensor& restore,
                               const QsaProjectionInput& input);

// Returns an undefined tensor for an unsupported index query layout.
torch::Tensor try_qsa_index_query(const torch::Tensor& query,
                                  const torch::Tensor& scale,
                                  const torch::Tensor& cos,
                                  const torch::Tensor& sin,
                                  double eps);

}  // namespace xllm::kernel::mlu::bangc
