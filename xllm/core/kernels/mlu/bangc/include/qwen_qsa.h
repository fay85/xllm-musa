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

struct QsaM34Inputs {
  torch::Tensor x;            // [rows, hidden_size] BF16
  torch::Tensor wqkv;         // [nq*512 + nkv*512, hidden_size] BF16
  torch::Tensor wo;           // [hidden_size, nq*256] BF16
  torch::Tensor wi;           // [640, hidden_size] BF16
  torch::Tensor wq;           // [256] BF16 (raw zero-centered)
  torch::Tensor wk;           // [256] BF16 (raw zero-centered)
  torch::Tensor wiq;          // [128] BF16 (raw zero-centered)
  torch::Tensor wik;          // [128] BF16 (raw zero-centered)
  torch::Tensor position;     // [valid] int32
  torch::Tensor rope_pos;     // [valid, 3] int32
  torch::Tensor frequencies;  // [32] FP32
  torch::Tensor request;      // [valid] int64
  torch::Tensor table;        // [B, max_pages] int64
  torch::Tensor ctable;       // [B, max_pages] int64
  torch::Tensor main_slot;    // [valid] int64
  torch::Tensor cache;        // K [blocks, nkv, page_size, 256] BF16
  torch::Tensor value_cache;  // V, same shape as K
  torch::Tensor comp;         // Index [blocks, 1, page_size, 256] BF16
  torch::Tensor ids;          // Optional [rows, 512] int32
  torch::Tensor tail;         // Optional [rows, 3] int32
  torch::Tensor output;       // Optional preallocated [rows, hidden_size] BF16
  torch::Tensor precomputed_z;     // Optional [rows, z_cols] BF16 (skips S1a)
  torch::Tensor precomputed_proj;  // Optional [rows, 640] BF16 (skips S1b)
  torch::Tensor attn_output;       // Optional [rows, nq*256] BF16 (skips S6)
  int32_t hidden_size = 0;         // Required if x is omitted (precomputed S1)
  int32_t valid = 0;
  int32_t num_q_heads = 0;
  int32_t max_visible = 0;
  bool is_reuse = false;
  bool single_h0 = false;
  int32_t num_runs = 0;
  float eps = 1e-6f;
};

bool supports_qwen_qsa_m34(int32_t ordinal);

torch::Tensor qwen_qsa_m34_forward(const QsaM34Inputs& inputs);

bool try_qwen_qsa_m34_dual_proj_out(const torch::Tensor& x,
                                    const torch::Tensor& wqkv,
                                    const torch::Tensor& wi,
                                    torch::Tensor& z_out,
                                    torch::Tensor& proj_out);

}  // namespace xllm::kernel::mlu::bangc
