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

#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace xllm::kernel::mlu::bangc {

inline constexpr int64_t kJoyaiMlaHiddenSize = 2048;
inline constexpr int64_t kJoyaiMoeNumExperts = 256;
inline constexpr int64_t kJoyaiMoeTopk = 8;

[[nodiscard]] bool supports_joyai_mla(torch::Device device);
[[nodiscard]] bool supports_joyai_mla_router(torch::Device device);

std::tuple<torch::Tensor, torch::Tensor> joyai_mla_bf16_moe_router(
    const torch::Tensor& hidden_states,
    const torch::Tensor& weight,
    const torch::Tensor& bias_f32,
    double route_scale);

void joyai_mla_prepack_wram_tiles(const torch::Tensor& src,
                                  torch::Tensor& dst,
                                  int32_t num_tiles,
                                  int32_t n_dim,
                                  int32_t k_dim);

void joyai_mla_prepack_wram_kchunk(const torch::Tensor& src,
                                   torch::Tensor& dst,
                                   int32_t total_n,
                                   int32_t k_dim);

void joyai_mla_rmsnorm_2048(const torch::Tensor& x,
                            const torch::Tensor& weight,
                            torch::Tensor& out,
                            float eps);

void joyai_mla_qkv_norm_rope_cache(const torch::Tensor& qkv_a,
                                   const torch::Tensor& q_a_w,
                                   const torch::Tensor& kv_a_w,
                                   const torch::Tensor& cos_cache,
                                   const torch::Tensor& sin_cache,
                                   const torch::Tensor& positions,
                                   const torch::Tensor& slot_mapping,
                                   torch::Tensor& q_norm_out,
                                   torch::Tensor& k_cache,
                                   const std::optional<torch::Tensor>& c_kv_out,
                                   const std::optional<torch::Tensor>& k_pe_out,
                                   bool write_k_cache,
                                   float eps);

void joyai_mla_q_rope_inplace_prefill(torch::Tensor& q,
                                      const torch::Tensor& cos_cache,
                                      const torch::Tensor& sin_cache,
                                      const torch::Tensor& positions);

void joyai_mla_q_rope_pack_decode(const torch::Tensor& q,
                                  const torch::Tensor& cos_cache,
                                  const torch::Tensor& sin_cache,
                                  const torch::Tensor& positions,
                                  torch::Tensor& q_input);

void joyai_mla_gather_latent_split(const torch::Tensor& k_cache,
                                   const torch::Tensor& block_table,
                                   const torch::Tensor& kv_seq_lens,
                                   const torch::Tensor& kv_cu_seq_lens,
                                   torch::Tensor& c_kv_out,
                                   torch::Tensor& k_pe_out,
                                   int32_t block_size);

void joyai_mla_pack_k_nope_rope(const torch::Tensor& key_nope,
                                const torch::Tensor& k_pe,
                                torch::Tensor& key_out);

void joyai_mla_decode_pre_attn_u8(const torch::Tensor& x,
                                  const torch::Tensor& in_norm_w,
                                  const torch::Tensor& w_qkv_p,
                                  const torch::Tensor& q_a_w,
                                  const torch::Tensor& kv_a_w,
                                  const torch::Tensor& w_qb_p,
                                  const torch::Tensor& w_kc_p,
                                  const torch::Tensor& cos_cache,
                                  const torch::Tensor& sin_cache,
                                  const torch::Tensor& positions,
                                  const torch::Tensor& slot_mapping,
                                  torch::Tensor& qkv_a_scratch,
                                  torch::Tensor& kpe_part_scratch,
                                  torch::Tensor& q_norm_scratch,
                                  torch::Tensor& k_cache,
                                  torch::Tensor& q_input_out,
                                  bool write_k_cache,
                                  float eps);

void joyai_mla_decode_post_attn_u8(const torch::Tensor& attn_latent,
                                   const torch::Tensor& w_vc_p,
                                   const torch::Tensor& w_o_p,
                                   const torch::Tensor& x_residual,
                                   const torch::Tensor& post_norm_w,
                                   torch::Tensor& attn_bmm_scratch,
                                   torch::Tensor& part_ss_scratch,
                                   torch::Tensor& residual_out,
                                   torch::Tensor& ffn_in_out,
                                   float eps);

void joyai_mla_add3_2048(const torch::Tensor& a,
                         const torch::Tensor& b,
                         const torch::Tensor& c,
                         torch::Tensor& out);

void joyai_mla_add_rmsnorm_2048(const torch::Tensor& a,
                                const torch::Tensor& b,
                                const torch::Tensor& weight,
                                torch::Tensor& res_out,
                                torch::Tensor& norm_out,
                                float eps);

void joyai_mla_decode_pre_attn_u8_tp(const torch::Tensor& x,
                                     const torch::Tensor& in_norm_w,
                                     const torch::Tensor& w_qkv_p,
                                     const torch::Tensor& q_a_w,
                                     const torch::Tensor& kv_a_w,
                                     const torch::Tensor& w_qb_p,
                                     const torch::Tensor& w_kc_p,
                                     const torch::Tensor& cos_cache,
                                     const torch::Tensor& sin_cache,
                                     const torch::Tensor& positions,
                                     const torch::Tensor& slot_mapping,
                                     torch::Tensor& qkv_a_scratch,
                                     torch::Tensor& kpe_part_scratch,
                                     torch::Tensor& q_norm_scratch,
                                     torch::Tensor& k_cache,
                                     torch::Tensor& q_input_out,
                                     int64_t num_heads,
                                     bool write_k_cache,
                                     float eps);

void joyai_mla_decode_post_attn_u8_tp(const torch::Tensor& attn_latent,
                                      const torch::Tensor& w_vc_p,
                                      const torch::Tensor& w_o_p,
                                      torch::Tensor& attn_bmm_scratch,
                                      torch::Tensor& o_partial_out,
                                      int64_t num_heads);

}  // namespace xllm::kernel::mlu::bangc
