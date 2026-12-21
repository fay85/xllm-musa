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
#include <tuple>

namespace xllm::kernel::mlu::bangc {

struct HcBwPackedWeights {
  int32_t hidden_size = 0;
  int32_t rank = 0;
  bool is_final = false;
  torch::Tensor norm_w_f32;
  torch::Tensor norm_w_flat_f32;
  torch::Tensor w_down_packed;
  torch::Tensor w_inj_core;
  torch::Tensor w_up_packed;
  torch::Tensor w_up_unperm_packed;
  torch::Tensor w_down_mm;
};

struct HcBwDraftPackedWeights {
  HcBwPackedWeights post;
  torch::Tensor nh_scale_f32;
  torch::Tensor ne_scale_f32;
  torch::Tensor wh_c;
  torch::Tensor we_c;
  torch::Tensor wh_t;
  torch::Tensor we_t;
  torch::Tensor wh_packed;
  torch::Tensor we_packed;
};

inline bool is_valid(const HcBwPackedWeights& weights) {
  return weights.hidden_size > 0 && weights.w_down_packed.defined();
}

inline bool is_valid(const HcBwDraftPackedWeights& weights) {
  return is_valid(weights.post) && weights.wh_packed.defined();
}

bool supports_qwen4_hc_bw(int64_t hc_mult,
                          int64_t hidden_size,
                          int64_t rank,
                          double eps,
                          torch::ScalarType dtype,
                          int32_t device_ordinal = -1);

HcBwPackedWeights pack_qwen4_hc_bw_weights(const torch::Tensor& norm,
                                           const torch::Tensor& down,
                                           const torch::Tensor& up,
                                           const torch::Tensor& inject,
                                           bool is_final);

HcBwDraftPackedWeights pack_qwen4_hc_bw_draft_weights(
    const HcBwPackedWeights& post,
    const torch::Tensor& pre_fc_norm_hidden,
    const torch::Tensor& pre_fc_norm_embedding,
    const torch::Tensor& fc_hidden,
    const torch::Tensor& fc_embedding);

// Layer 0 entry (non-MTP): expands E [M, H] -> Y [M, 4H] and reads (U, J).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qwen4_hc_bw_first(
    const torch::Tensor& embedding,
    const HcBwPackedWeights& weights);

// MTP Layer 0 entry: fuses pre_fc norms, fc_hidden/fc_embedding, combine, and
// Layer 0 attn_hyper_connection read -> (Y [M, 4H], U [M, H], J [M, 4]).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qwen4_hc_bw_draft_full(
    const torch::Tensor& hidden_states,
    const torch::Tensor& embedding,
    const HcBwDraftPackedWeights& weights);

// Fused residual write (X + B * J_prev -> Y) + next HC read -> (Y, U, J_new).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qwen4_hc_bw_regular(
    const torch::Tensor& residual,
    const torch::Tensor& sublayer,
    const torch::Tensor& prev_inject,
    const HcBwPackedWeights& weights);

// Read-only HC (e.g., after PLE or on idle DP shards): X -> (U, J_new).
std::tuple<torch::Tensor, torch::Tensor> qwen4_hc_bw_ready(
    const torch::Tensor& residual,
    const HcBwPackedWeights& weights);

// Materialize residual write only (before PLE): (X, B, J_prev) -> Y [M, 4H].
torch::Tensor qwen4_hc_bw_combine_only(const torch::Tensor& residual,
                                       const torch::Tensor& sublayer,
                                       const torch::Tensor& prev_inject);

// Final transition: fuses last MLP write + hyper_connection_mixer -> (Y, U).
std::tuple<torch::Tensor, torch::Tensor> qwen4_hc_bw_final(
    const torch::Tensor& residual,
    const torch::Tensor& sublayer,
    const torch::Tensor& prev_inject,
    const HcBwPackedWeights& weights);

}  // namespace xllm::kernel::mlu::bangc
