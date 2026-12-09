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

#ifdef __cplusplus
extern "C" {
#endif

void joyai_mla_launch_prepack_wram_tiles(cnrtQueue_t queue,
                                         const void* src,
                                         void* dst,
                                         int32_t num_tiles,
                                         int32_t n_dim,
                                         int32_t k_dim);

void joyai_mla_launch_prepack_wram_kchunk(cnrtQueue_t queue,
                                          const void* src,
                                          void* dst,
                                          int32_t total_n,
                                          int32_t k_dim);

void joyai_mla_launch_rmsnorm_2048(cnrtQueue_t queue,
                                   const void* x,
                                   const void* w,
                                   void* out,
                                   int32_t tokens,
                                   float eps);

void joyai_mla_launch_qkv_norm_rope_cache(cnrtQueue_t queue,
                                          const void* qkv_a,
                                          const void* q_a_w,
                                          const void* kv_a_w,
                                          const void* cos_cache,
                                          const void* sin_cache,
                                          const int32_t* positions,
                                          const int32_t* slot_mapping,
                                          void* q_norm_out,
                                          void* k_cache,
                                          void* c_kv_out,
                                          void* k_pe_out,
                                          int32_t tokens,
                                          int32_t write_k_cache,
                                          float eps);

void joyai_mla_launch_q_rope_inplace_prefill(cnrtQueue_t queue,
                                             void* q,
                                             const void* cos_cache,
                                             const void* sin_cache,
                                             const int32_t* positions,
                                             int32_t tokens);

void joyai_mla_launch_q_rope_pack_decode(cnrtQueue_t queue,
                                         const void* q,
                                         const void* cos_cache,
                                         const void* sin_cache,
                                         const int32_t* positions,
                                         void* q_input,
                                         int32_t tokens);

void joyai_mla_launch_gather_latent_split(cnrtQueue_t queue,
                                          const void* k_cache,
                                          const int32_t* block_table,
                                          const int32_t* kv_seq_lens,
                                          const int32_t* kv_cu_seq_lens,
                                          void* c_kv_out,
                                          void* k_pe_out,
                                          int32_t batch_size,
                                          int32_t max_blocks,
                                          int32_t block_size,
                                          int32_t total_kv_len);

void joyai_mla_launch_pack_k_nope_rope(cnrtQueue_t queue,
                                       const void* key_nope,
                                       const void* k_pe,
                                       void* key_out,
                                       int32_t total_kv_len);

void joyai_mla_launch_decode_pre_attn_u8(cnrtQueue_t queue,
                                         const void* x,
                                         const void* in_norm_w,
                                         const void* w_qkv_p,
                                         const void* q_a_w,
                                         const void* kv_a_w,
                                         const void* w_qb_p,
                                         const void* w_kc_p,
                                         const void* cos_cache,
                                         const void* sin_cache,
                                         const int32_t* positions,
                                         const int32_t* slot_mapping,
                                         void* qkv_a_scratch,
                                         void* kpe_part_scratch,
                                         void* q_norm_scratch,
                                         void* k_cache,
                                         void* q_input_out,
                                         int32_t tokens,
                                         int32_t write_k_cache,
                                         float eps);

void joyai_mla_launch_decode_post_attn_u8(cnrtQueue_t queue,
                                          const void* attn_latent,
                                          const void* w_vc_p,
                                          const void* w_o_p,
                                          const void* x_residual,
                                          const void* post_norm_w,
                                          void* attn_bmm_scratch,
                                          void* part_ss_scratch,
                                          void* residual_out,
                                          void* ffn_in_out,
                                          int32_t tokens,
                                          float eps);

void joyai_mla_launch_add3_2048(cnrtQueue_t queue,
                                const void* a,
                                const void* b,
                                const void* c,
                                void* out,
                                int32_t tokens);

void joyai_mla_launch_add_rmsnorm_2048(cnrtQueue_t queue,
                                       const void* a,
                                       const void* b,
                                       const void* w,
                                       void* res_out,
                                       void* norm_out,
                                       int32_t tokens,
                                       float eps);

void joyai_mla_launch_q_rope_inplace_prefill_h8(cnrtQueue_t queue,
                                                void* q,
                                                const void* cos_cache,
                                                const void* sin_cache,
                                                const int32_t* positions,
                                                int32_t tokens);

void joyai_mla_launch_q_rope_pack_decode_h8(cnrtQueue_t queue,
                                            const void* q,
                                            const void* cos_cache,
                                            const void* sin_cache,
                                            const int32_t* positions,
                                            void* q_input,
                                            int32_t tokens);

void joyai_mla_launch_pack_k_nope_rope_h8(cnrtQueue_t queue,
                                          const void* key_nope,
                                          const void* k_pe,
                                          void* key_out,
                                          int32_t total_kv_len);

void joyai_mla_launch_decode_pre_attn_u8_h8(cnrtQueue_t queue,
                                            const void* x,
                                            const void* in_norm_w,
                                            const void* w_qkv_p,
                                            const void* q_a_w,
                                            const void* kv_a_w,
                                            const void* w_qb_p,
                                            const void* w_kc_p,
                                            const void* cos_cache,
                                            const void* sin_cache,
                                            const int32_t* positions,
                                            const int32_t* slot_mapping,
                                            void* qkv_a_scratch,
                                            void* kpe_part_scratch,
                                            void* q_norm_scratch,
                                            void* k_cache,
                                            void* q_input_out,
                                            int32_t tokens,
                                            int32_t write_k_cache,
                                            float eps);

void joyai_mla_launch_decode_post_attn_u8_h8(cnrtQueue_t queue,
                                             const void* attn_latent,
                                             const void* w_vc_p,
                                             const void* w_o_p,
                                             void* attn_bmm_scratch,
                                             void* o_partial_out,
                                             int32_t tokens);

void joyai_mla_launch_q_rope_inplace_prefill_h16(cnrtQueue_t queue,
                                                 void* q,
                                                 const void* cos_cache,
                                                 const void* sin_cache,
                                                 const int32_t* positions,
                                                 int32_t tokens);
void joyai_mla_launch_q_rope_pack_decode_h16(cnrtQueue_t queue,
                                             const void* q,
                                             const void* cos_cache,
                                             const void* sin_cache,
                                             const int32_t* positions,
                                             void* q_input,
                                             int32_t tokens);
void joyai_mla_launch_pack_k_nope_rope_h16(cnrtQueue_t queue,
                                           const void* key_nope,
                                           const void* k_pe,
                                           void* key_out,
                                           int32_t total_kv_len);
void joyai_mla_launch_decode_pre_attn_u8_h16(cnrtQueue_t queue,
                                             const void* x,
                                             const void* in_norm_w,
                                             const void* w_qkv_p,
                                             const void* q_a_w,
                                             const void* kv_a_w,
                                             const void* w_qb_p,
                                             const void* w_kc_p,
                                             const void* cos_cache,
                                             const void* sin_cache,
                                             const int32_t* positions,
                                             const int32_t* slot_mapping,
                                             void* qkv_a_scratch,
                                             void* kpe_part_scratch,
                                             void* q_norm_scratch,
                                             void* k_cache,
                                             void* q_input_out,
                                             int32_t tokens,
                                             int32_t write_k_cache,
                                             float eps);
void joyai_mla_launch_decode_post_attn_u8_h16(cnrtQueue_t queue,
                                              const void* attn_latent,
                                              const void* w_vc_p,
                                              const void* w_o_p,
                                              void* attn_bmm_scratch,
                                              void* o_partial_out,
                                              int32_t tokens);

void joyai_mla_launch_q_rope_inplace_prefill_h4(cnrtQueue_t queue,
                                                void* q,
                                                const void* cos_cache,
                                                const void* sin_cache,
                                                const int32_t* positions,
                                                int32_t tokens);
void joyai_mla_launch_q_rope_pack_decode_h4(cnrtQueue_t queue,
                                            const void* q,
                                            const void* cos_cache,
                                            const void* sin_cache,
                                            const int32_t* positions,
                                            void* q_input,
                                            int32_t tokens);
void joyai_mla_launch_pack_k_nope_rope_h4(cnrtQueue_t queue,
                                          const void* key_nope,
                                          const void* k_pe,
                                          void* key_out,
                                          int32_t total_kv_len);
void joyai_mla_launch_decode_pre_attn_u8_h4(cnrtQueue_t queue,
                                            const void* x,
                                            const void* in_norm_w,
                                            const void* w_qkv_p,
                                            const void* q_a_w,
                                            const void* kv_a_w,
                                            const void* w_qb_p,
                                            const void* w_kc_p,
                                            const void* cos_cache,
                                            const void* sin_cache,
                                            const int32_t* positions,
                                            const int32_t* slot_mapping,
                                            void* qkv_a_scratch,
                                            void* kpe_part_scratch,
                                            void* q_norm_scratch,
                                            void* k_cache,
                                            void* q_input_out,
                                            int32_t tokens,
                                            int32_t write_k_cache,
                                            float eps);
void joyai_mla_launch_decode_post_attn_u8_h4(cnrtQueue_t queue,
                                             const void* attn_latent,
                                             const void* w_vc_p,
                                             const void* w_o_p,
                                             void* attn_bmm_scratch,
                                             void* o_partial_out,
                                             int32_t tokens);

cnrtRet_t joyai_mla_launch_bf16_moe_router(cnrtQueue_t queue,
                                           const void* hidden,
                                           const void* weight,
                                           const float* bias_f32,
                                           float* out_weights,
                                           int32_t* out_ids,
                                           int32_t rows,
                                           float route_scale);

#ifdef __cplusplus
}  // extern "C"

inline uint32_t joyai_mla_hw_cluster_count() {
  static thread_local int32_t cached_dev = -1;
  static thread_local uint32_t cached_clusters = 0;
  int32_t dev = 0;
  if (cnrtGetDevice(&dev) != cnrtSuccess) {
    return 8u;
  }
  if (dev != cached_dev || cached_clusters == 0u) {
    int32_t clusters = 0;
    if (cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, dev) !=
            cnrtSuccess ||
        clusters <= 0) {
      return 8u;
    }
    cached_dev = dev;
    cached_clusters = static_cast<uint32_t>(clusters);
  }
  return cached_clusters;
}
#endif
