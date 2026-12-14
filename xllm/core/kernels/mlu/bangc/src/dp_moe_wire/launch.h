/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <cnrt.h>

#include <cstdint>

namespace xllm::kernel::mlu::bangc {

constexpr int32_t kDpWireMaxRanks = 64;

enum class DpWireDType : int32_t {
  BFLOAT16 = 0,
  FLOAT16 = 1,
};

struct DpRankPlan {
  int32_t num_ranks;
  int32_t padded_dp_rows;
  int32_t row_tokens[kDpWireMaxRanks];
  int32_t prefix_compact[kDpWireMaxRanks + 1];
};

struct PackDpWireParams {
  const void* shard_hidden;    // [valid_rows, hidden_size], T (or nullptr if 0)
  const float* input_smooth;   // [hidden_size], FP32 (optional)
  const float* reduce_weight;  // [valid_rows, topk], FP32 (or nullptr if 0)
  const void* expert_id;       // [valid_rows, topk], int32 or int64
  void* packed_out;            // [shard_rows, row_words], FP32
  int32_t shard_rows;
  int32_t valid_rows;
  int32_t hidden_size;
  int32_t topk;
  int32_t hidden_words;
  int32_t row_bytes;
  int32_t quantized;
  int32_t expert_id_is_int64;
};

struct UnpackDpWireParams {
  const void* gathered;     // [gathered_rows, row_words], FP32
  void* hidden_out;         // [total_rows, hidden_bytes]
  float* scales_out;        // [total_rows] (nullptr if !quantized)
  float* weights_out;       // [total_rows, topk]
  int32_t* expert_ids_out;  // [total_rows, topk]
  DpRankPlan plan;
  int32_t total_rows;
  int32_t hidden_bytes;
  int32_t hidden_words;
  int32_t topk;
  int32_t row_bytes;
  int32_t quantized;
};

struct ScatterPadAddParams {
  const void* routed_out;  // [total_rows, hidden_size], T
  const void* shared_out;  // [valid_rows, hidden_size], T (or nullptr)
  void* padded_out;        // [gathered_rows, hidden_size], T
  DpRankPlan plan;
  int64_t gathered_rows;
  int64_t shared_row_offset;
  int64_t valid_rows;
  int32_t hidden_size;
};

cnrtRet_t launch_pack_dp_moe_wire(DpWireDType dtype,
                                  const PackDpWireParams& params,
                                  cnrtQueue_t queue);

cnrtRet_t launch_unpack_dp_moe_wire(const UnpackDpWireParams& params,
                                    cnrtQueue_t queue);

cnrtRet_t launch_scatter_pad_and_add_shared(DpWireDType dtype,
                                            const ScatterPadAddParams& params,
                                            cnrtQueue_t queue);

}  // namespace xllm::kernel::mlu::bangc
