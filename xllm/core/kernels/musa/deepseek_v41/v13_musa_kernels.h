/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

namespace xllm::kernel::musa {

// mHC prenorm / post / residual fusion kernels (v13_mhc_kernels.cu)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v13_mhc_prenorm_meta(
    const torch::Tensor& residual_flat,
    const torch::Tensor& fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const std::string& library_directory,
    double norm_eps,
    int64_t sinkhorn_iters,
    double sinkhorn_eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v13_mhc_bf16_rms_meta(
    const torch::Tensor& residual_flat,
    const torch::Tensor& raw_mixes_bf16,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    double norm_eps,
    int64_t sinkhorn_iters,
    double sinkhorn_eps);

torch::Tensor v13_mhc_pre_combine_rmsnorm(const torch::Tensor& residual,
                                          const torch::Tensor& carried_pre,
                                          const torch::Tensor& norm_weight,
                                          double eps);

torch::Tensor v13_mhc_post_fast(const torch::Tensor& value,
                                const torch::Tensor& residual,
                                const torch::Tensor& post,
                                const torch::Tensor& comb);

std::tuple<torch::Tensor, torch::Tensor> v13_mhc_post_and_pre_norm(
    const torch::Tensor& value,
    const torch::Tensor& residual,
    const torch::Tensor& attn_post,
    const torch::Tensor& attn_comb,
    const torch::Tensor& attn_pre,
    const torch::Tensor& norm_weight,
    double eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
v13_mhc_dot_sinkhorn_decode(const torch::Tensor& residual_flat,
                            const torch::Tensor& fn_bf16,
                            const torch::Tensor& scale,
                            const torch::Tensor& base,
                            double norm_eps,
                            int64_t sinkhorn_iters,
                            double sinkhorn_eps);

std::pair<torch::Tensor, torch::Tensor> v13_draft_init_mhc_hidden_pre(
    const torch::Tensor& hidden_2d);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
v13_w5v_wmma_mhc_prenorm_meta(const torch::Tensor& residual_flat,
                              const torch::Tensor& fn_bf16_pad32,
                              const torch::Tensor& hc_scale,
                              const torch::Tensor& hc_base,
                              double norm_eps,
                              int64_t sinkhorn_iters,
                              double sinkhorn_eps,
                              int64_t splits = 64);

// Skinny BF16 / FP8 WMMA GEMM and MoE gate kernels (v13_wmma_gemm_kernels.cu)
torch::Tensor v13_w5p_bf16_gemv_f32(const torch::Tensor& input_bf16,
                                    const torch::Tensor& weight_bf16);

torch::Tensor v13_w5u_wmma_bf16_gemm(const torch::Tensor& input_bf16,
                                     const torch::Tensor& weight_bf16,
                                     int64_t split_k = 0);

// Negative settings select the parallel gate reduction by device capacity.
int32_t v13_gate_split_k(int32_t requested, int32_t mp_count);

std::tuple<torch::Tensor, torch::Tensor> v13_w6k_wmma_gate_topk6_vbias_bf16(
    const torch::Tensor& input_bf16,
    const torch::Tensor& weight_bf16,
    const torch::Tensor& bias,
    const torch::Tensor& vision_bias,
    const torch::Tensor& input_ids,
    int64_t image_token_id,
    bool normalize,
    double scale);

std::tuple<torch::Tensor, torch::Tensor> v13_w6l_wmma_gate_topk3_vbias_bf16(
    const torch::Tensor& input_bf16,
    const torch::Tensor& weight_bf16,
    const torch::Tensor& bias,
    const torch::Tensor& vision_bias,
    const torch::Tensor& input_ids,
    int64_t image_token_id,
    bool normalize,
    double scale);

torch::Tensor v13_w5u_wmma_shared_w13_swiglu_bf16(
    const torch::Tensor& input_bf16,
    const torch::Tensor& w13_bf16,
    double swiglu_limit);

torch::Tensor v13_w5u_wmma_shared_w2_bf16(const torch::Tensor& mid_bf16,
                                          const torch::Tensor& w2_bf16);

std::tuple<torch::Tensor, torch::Tensor> v13_w6n_bf16_to_fp8_b32(
    const torch::Tensor& x);

torch::Tensor v13_w6m_hw_fp8_gemm_bf16(const torch::Tensor& a_fp8,
                                       const torch::Tensor& a_sc,
                                       const torch::Tensor& w_fp8,
                                       const torch::Tensor& w_sc,
                                       int64_t M);

// DSpark Markov head and tree verification kernels (v13_dspark_kernels.cu)
void v13_dspark_markov_local_pack_argmax(const torch::Tensor& local_base_logits,
                                         const torch::Tensor& prev_ids,
                                         const torch::Tensor& markov_embed,
                                         const torch::Tensor& markov_head_shard,
                                         int64_t vocab_offset,
                                         bool fp32_logits,
                                         torch::Tensor& packed_out);

torch::Tensor v13_local_argmax_pack_bf16(const torch::Tensor& local_logits,
                                         int64_t vocab_offset);

void v13_dspark_reduce_tp_argmax_packed(const torch::Tensor& gathered_packed,
                                        torch::Tensor& prev_out,
                                        torch::Tensor& tokens_out,
                                        int64_t step_col);

void v13_w8o_dspark_markov_local_pack_top2(
    const torch::Tensor& local_base_logits,
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits,
    torch::Tensor& packed_out);

void v13_w8o_dspark_reduce_tp_top2_packed(
    const torch::Tensor& gathered_packed,
    torch::Tensor& prev_main_out,
    torch::Tensor& prev_alt_out,
    torch::Tensor& tokens_out,
    float low_conf_margin = 0.0f,
    const std::optional<torch::Tensor>& margin0_out = std::nullopt);

void v13_w8t_dspark_reduce_tp_top2_depth1(const torch::Tensor& gathered_packed,
                                          const torch::Tensor& margin0_in,
                                          torch::Tensor& prev_main_out,
                                          torch::Tensor& prev_alt_inout,
                                          torch::Tensor& best_depth_out,
                                          torch::Tensor& tokens_out,
                                          float low_conf_margin,
                                          float d1_margin_bias);

void v13_w8t_dspark_markov_local_pack_argmax_sel(
    const torch::Tensor& local_logits_3d,
    const torch::Tensor& best_depth_in,
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits,
    torch::Tensor& packed_out);

void v13_w8r_assemble_tree_step(const torch::Tensor& dspark_in,
                                const torch::Tensor& suf_in,
                                const torch::Tensor& suf_mode_in,
                                torch::Tensor& out_draft,
                                torch::Tensor& positions_inout,
                                int64_t K,
                                bool always_tree_dspark);

void v13_w8o_tree_2b_fix_idx_scores(const torch::Tensor& local_q,
                                    const torch::Tensor& index_cache,
                                    const torch::Tensor& req_index_tables,
                                    const torch::Tensor& local_w,
                                    const torch::Tensor& positions_all,
                                    torch::Tensor& local_scores,
                                    int64_t tok0,
                                    int64_t local_toks,
                                    int64_t per_req_q,
                                    int64_t ratio,
                                    int64_t committed,
                                    int64_t table_req_base);

// Batched cache commit, Engram hash, and draft context staging
// (v13_commit_engram_kernels.cu)
std::pair<torch::Tensor, torch::Tensor> v13_paged_engram_hash(
    const torch::Tensor& ids,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    torch::Tensor& history,
    const torch::Tensor& token_map,
    const torch::Tensor& multipliers,
    const torch::Tensor& primes,
    const torch::Tensor& offsets,
    int64_t pad_id,
    int64_t block_size,
    int64_t start,
    const std::optional<torch::Tensor>& lookback);

void v13_w6j_batched_paged_scatter_2caches(torch::Tensor& cache_a,
                                           const torch::Tensor& table_a,
                                           const torch::Tensor& vals_a,
                                           torch::Tensor& cache_b,
                                           const torch::Tensor& table_b,
                                           const torch::Tensor& vals_b,
                                           const torch::Tensor& rows,
                                           int64_t rows_ratio,
                                           int64_t num_reqs,
                                           int64_t rows_per_req);

void v13_w6j_batched_swa_commit_multi_layer(const torch::Tensor& layer_meta,
                                            const torch::Tensor& slot_indices,
                                            const torch::Tensor& val_indices,
                                            int64_t head_dim);

void v13_w6j_batched_engram_commit(torch::Tensor& history,
                                   const torch::Tensor& slots,
                                   const torch::Tensor& mapped,
                                   const torch::Tensor& val_indices);

void v13_w6j_batched_compressed_commit_multi_layer(
    const torch::Tensor& layer_meta,
    const torch::Tensor& table,
    const torch::Tensor& gather_indices,
    int64_t rows_ratio,
    int64_t num_reqs,
    int64_t max_rows);

void v13_w6j_batched_park_commit_multi_layer(const torch::Tensor& layer_meta,
                                             const torch::Tensor& park_indices);

// Wave 6J-7: Single-dispatch unified Q6 graph commit across SWA, Engram,
// compressed (C1/C2), and parked C2 caches without host positions D2H sync.
void v13_w6j_unified_graph_commit(
    const torch::Tensor& accepted,
    const torch::Tensor& winners,
    torch::IntArrayRef starts,
    const std::optional<torch::Tensor>& swa_layer_meta,
    int64_t swa_head_dim,
    const std::optional<torch::Tensor>& engram_history,
    const std::optional<torch::Tensor>& engram_slots,
    const std::optional<torch::Tensor>& engram_mapped,
    const std::optional<torch::Tensor>& c1_layer_meta,
    const std::optional<torch::Tensor>& c1_table,
    int64_t c1_stride,
    const std::optional<torch::Tensor>& c2_layer_meta,
    const std::optional<torch::Tensor>& c2_table,
    int64_t c2_stride,
    const std::optional<torch::Tensor>& park_layer_meta,
    int64_t park_stride,
    bool swa_branch_a_fused = false,
    bool compressed_branch_a_fused = false,
    bool engram_branch_a_fused = false);

// Wave 6R-2: Single-launch zero-alloc Q6 Engram tree hash writing directly
// into preallocated graph replay buffers with inline lookback validation.
void v13_w6r_engram_tree_q6_hash(
    const torch::Tensor& ids,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    const torch::Tensor& history,
    const torch::Tensor& token_map,
    const torch::Tensor& multipliers,
    const torch::Tensor& primes,
    const torch::Tensor& offsets,
    const std::optional<torch::Tensor>& lookback,
    const std::optional<torch::Tensor>& lookback_positions,
    int64_t pad_id,
    int64_t head_start,
    int64_t page_size,
    torch::Tensor hashes,
    torch::Tensor active,
    torch::Tensor mapped,
    torch::Tensor slots,
    bool fuse_branch_a_history = false);

// Wave 6R-3: Single-kernel refresh of static Q6 graph replay buffers
// (tokens, positions, SWA/C1/C2 page tables with tail -1 clear).
void v13_w6r_q6_refresh_inputs(const torch::Tensor& src_tokens,
                               torch::Tensor dst_tokens,
                               const torch::Tensor& src_positions,
                               torch::Tensor dst_positions,
                               const torch::Tensor& src_swa_table,
                               torch::Tensor dst_swa_table,
                               int64_t prev_swa_cols,
                               const std::optional<torch::Tensor>& src_c1_table,
                               const std::optional<torch::Tensor>& dst_c1_table,
                               int64_t prev_c1_cols,
                               const std::optional<torch::Tensor>& src_c2_table,
                               const std::optional<torch::Tensor>& dst_c2_table,
                               int64_t prev_c2_cols);

void v13_w6s_draft_kv_norm_rope_qdq_scatter_3L(
    const torch::Tensor& kv_all,
    const torch::Tensor& norm_weights_3l,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    const torch::Tensor& slots,
    const torch::Tensor& cache0,
    const torch::Tensor& cache1,
    const torch::Tensor& cache2,
    double epsilon,
    bool do_qdq);

void v13_w6t_wctx_stage_inputs(const torch::Tensor& src_cap,
                               const torch::Tensor& src_pos,
                               const torch::Tensor& src_slots,
                               torch::Tensor& dst_cap,
                               torch::Tensor& dst_pos,
                               torch::Tensor& dst_slots,
                               int64_t col_offset);

// ViT, RoPE, and paged indexer score kernels (v13_vit_rope_indexer_kernels.cu)
torch::Tensor v13_vit_rmsnorm(const torch::Tensor& x,
                              const torch::Tensor& weight_fp32,
                              double eps = 1e-6);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v13_vit_qkv_rope_split(
    const torch::Tensor& qkv,
    const torch::Tensor& cos_fp32,
    const torch::Tensor& sin_fp32,
    int64_t batch,
    int64_t seq_len,
    int64_t heads,
    int64_t head_dim);

torch::Tensor v13_vit_swiglu(const torch::Tensor& projected);

std::tuple<torch::Tensor, torch::Tensor> v13_rmsnorm_split2_rope_key(
    const torch::Tensor& qkv_a,
    const torch::Tensor& w_q,
    const torch::Tensor& w_kv,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    int64_t q_dim,
    double eps);

std::tuple<torch::Tensor, torch::Tensor> v13_rmsnorm_dual_rope_key(
    const torch::Tensor& raw_q,
    const torch::Tensor& raw_kv,
    const torch::Tensor& w_q,
    const torch::Tensor& w_kv,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    double eps);

void v13_rope_tail64_inplace(torch::Tensor& data,
                             const torch::Tensor& positions,
                             const torch::Tensor& rope_table,
                             bool inverse);

torch::Tensor v13_indexer_score_paged_q1_bf16(const torch::Tensor& query,
                                              const torch::Tensor& index_cache,
                                              const torch::Tensor& index_table,
                                              const torch::Tensor& head_weights,
                                              const torch::Tensor& position,
                                              int64_t committed,
                                              int64_t ratio);

torch::Tensor v13_w6m_indexer_score_paged_cand_bf16(
    const torch::Tensor& query,
    const torch::Tensor& index_cache,
    const torch::Tensor& index_table,
    const torch::Tensor& head_weights,
    const torch::Tensor& position,
    int64_t committed,
    int64_t ratio,
    const torch::Tensor& cand_mask,
    const torch::Tensor& out_opt = torch::Tensor{});

torch::Tensor v13_vit_bhsd_to_shd(const torch::Tensor& x_bhsd);

}  // namespace xllm::kernel::musa
