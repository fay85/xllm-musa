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

constexpr int32_t kBatchChunkSize = 128;
// Six verification tokens fit the 6144-channel tile in MLU590 NRAM.
constexpr int32_t kMaxTokens = 6;

struct DecodeStateLayout {
  int64_t slots;
  int64_t slot_stride;
  int64_t capacity;
};

enum class DecodeDtype : int32_t {
  FP32,
  FP16,
  BF16,
  I8,
  U8,
  I16,
  I32,
  I64,
  U16,
  U32,
  U64,
  Bool
};

struct FullDecodeParams {
  const void* x;
  const void* weight;
  const float* bias;
  void* state;
  void* output;
  const int32_t* indices;
  const int32_t* query;
  const int32_t* accepted;
  const int32_t* initial;
  const int32_t* last;
  int64_t accepted_count;
  int64_t batch;
  int64_t dim;
  int64_t width;
  int64_t seqlen;
  int64_t state_len;
  int64_t state_capacity;
  int64_t slots;
  int64_t indices_columns;
  int64_t total_tokens;
  int64_t pad_slot;
  int64_t x_seq_stride;
  int64_t x_dim_stride;
  int64_t x_tok_stride;
  int64_t w_dim_stride;
  int64_t w_width_stride;
  int64_t state_seq_stride;
  int64_t state_dim_stride;
  int64_t state_tok_stride;
  int64_t indices_stride;
  int64_t out_seq_stride;
  int64_t out_dim_stride;
  int64_t out_tok_stride;
  bool activation;
};

cnrtRet_t launch_causal_conv1d_update_decode(cnrtQueue_t queue,
                                             const void* x,
                                             const void* weight,
                                             void* state,
                                             void* output,
                                             const int32_t* indices,
                                             const int32_t* query,
                                             const int32_t* accepted,
                                             int32_t batch,
                                             int32_t dim,
                                             int32_t seqlen,
                                             DecodeStateLayout layout,
                                             int32_t total_tokens,
                                             int32_t pad_slot,
                                             int32_t x_seq_stride,
                                             int32_t x_dim_stride,
                                             int32_t x_tok_stride);

cnrtRet_t launch_full_causal_conv1d_update_decode(cnrtQueue_t queue,
                                                  const FullDecodeParams& p,
                                                  DecodeDtype state_dtype,
                                                  DecodeDtype weight_dtype);

}  // namespace xllm::kernel::mlu::bangc
