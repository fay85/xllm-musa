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

#include <cnrt.h>

#include <cstdint>

namespace xllm::kernel::mlu::gdn_conv_decode {

enum class DataType : int32_t {
  kFloat32 = 0,
  kFloat16 = 1,
  kBFloat16 = 2,
};

constexpr uint32_t kFlagActivation = 1u << 0;
constexpr uint32_t kFlagVarlen = 1u << 1;
constexpr uint32_t kFlagSpec = 1u << 2;
constexpr uint32_t kFlagApc = 1u << 3;
constexpr uint32_t kFlagHasBias = 1u << 4;
constexpr uint32_t kFlagHasPad = 1u << 5;

struct ConvDecodeParams {
  const void* x;
  void* conv_state;
  const void* weight;
  const void* bias;
  const int32_t* conv_state_indices;
  const int32_t* read_indices;
  const int32_t* query_start_loc;
  const int32_t* num_accepted_tokens;
  const int32_t* dst_state_idx;
  const int32_t* src_state_idx;
  void* out;

  int32_t batch;
  int32_t dim;
  int32_t seqlen;
  int32_t width;
  int32_t state_len;
  int32_t total_tokens;
  int32_t num_cache_lines;
  int32_t pad_slot_id;
  int32_t ch_splits;
  int32_t ch_shift;
  int32_t split_base;

  int64_t stride_x_seq;
  int64_t stride_x_dim;
  int64_t stride_x_token;
  int64_t stride_w_dim;
  int64_t stride_w_width;
  int64_t stride_istate_seq;
  int64_t stride_istate_dim;
  int64_t stride_istate_tok;
  int64_t stride_state_indices;
  int64_t stride_state_indices_col;
  int64_t stride_o_seq;
  int64_t stride_o_dim;
  int64_t stride_o_token;

  uint32_t flags;
};

// Ultra-compact params for the hot 1-step W=4 decode kernel.
struct Decode1StepParams {
  const void* x;
  void* conv_state;
  const void* weight;
  const int32_t* conv_state_indices;
  const int32_t* read_indices;
  void* out;

  int32_t batch;
  int32_t dim;
  int32_t num_cache_lines;
  int32_t pad_slot_id;
  int32_t ch_shift;
  int32_t ch_mask;
  int32_t split_base;
  uint32_t has_pad;

  int64_t stride_x_seq;
  int64_t stride_istate_seq;
  int64_t stride_istate_tok;
  int64_t stride_state_indices;
  int64_t stride_o_seq;
};

// Ultra-compact params for hot varlen + MTP spec verify W=4 kernel.
struct VerifySpec4Params {
  const void* x;
  void* conv_state;
  const void* weight;
  const int32_t* conv_state_indices;
  const int32_t* read_indices;
  const int32_t* query_start_loc;
  const int32_t* num_accepted_tokens;
  void* out;

  int32_t batch;
  int32_t dim;
  int32_t max_seq;
  int32_t total_tokens;
  int32_t num_cache_lines;
  int32_t pad_slot_id;
  int32_t ch_shift;
  int32_t ch_mask;
  int32_t split_base;
  uint32_t has_pad;

  int64_t stride_x_token;
  int64_t stride_istate_seq;
  int64_t stride_istate_tok;
  int64_t stride_state_indices;
  int64_t stride_o_token;
};

void launch_causal_conv1d_update_decode(const ConvDecodeParams& params,
                                        DataType state_dtype,
                                        DataType x_dtype,
                                        int32_t cluster_count,
                                        int32_t core_per_cluster,
                                        cnrtQueue_t queue);

}  // namespace xllm::kernel::mlu::gdn_conv_decode
