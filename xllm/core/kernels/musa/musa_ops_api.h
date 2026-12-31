/* Copyright 2025-2026 The xLLM Authors. All Rights Reserved.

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

#include <glog/logging.h>
#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include "core/kernels/musa/musa_tvmffi_stream.h"

namespace xllm::kernel {
struct FusedLayerNormParams;
}

namespace xllm::kernel::musa {

void fused_layernorm(FusedLayerNormParams& params);

// Replaces negative dst entries with indexed values from src.
void replace_token(torch::Tensor& dst,
                   torch::Tensor& src,
                   bool synchronize_stream = true);

torch::Tensor moe_combine_result_indexed(
    const torch::Tensor& gemm2_sorted,
    const torch::Tensor& sorted_positions,
    const torch::Tensor& reduce_weight,
    int64_t num_tokens,
    int32_t top_k,
    const std::optional<torch::Tensor>& shared_out = std::nullopt,
    const std::optional<torch::Tensor>& shared_gate_logits = std::nullopt,
    const std::optional<torch::Tensor>& out = std::nullopt);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> moe_align_block_size(
    const torch::Tensor& topk_ids,
    int64_t num_experts,
    int64_t block_size);

torch::Tensor moe_sum_reduce(const torch::Tensor& assignments);

torch::Tensor qwen4_moe_gemv(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    const torch::Tensor& gate_up,
    const std::optional<torch::Tensor>& gate_up_scale,
    const torch::Tensor& down,
    const std::optional<torch::Tensor>& down_scale,
    const std::optional<torch::Tensor>& shared_out = std::nullopt,
    const std::optional<torch::Tensor>& shared_gate_logits = std::nullopt,
    const std::optional<torch::Tensor>& out = std::nullopt);

torch::Tensor qwen4_moe_decode_fused(
    const torch::Tensor& input,
    const torch::Tensor& router_logits,
    const torch::Tensor& gate_up,
    const std::optional<torch::Tensor>& gate_up_scale,
    const torch::Tensor& down,
    const std::optional<torch::Tensor>& down_scale,
    const std::optional<torch::Tensor>& shared_activated,
    const std::optional<torch::Tensor>& shared_down_weight,
    const std::optional<torch::Tensor>& shared_gate_logits);

void qwen4_store_qsa_keys(
    torch::Tensor& cache,
    const torch::Tensor& raw,
    const torch::Tensor& slots,
    const torch::Tensor& lengths,
    const torch::Tensor& boundaries,
    const torch::Tensor& gamma,
    const torch::Tensor& rotary,
    double eps,
    bool finalize_only,
    const std::optional<torch::Tensor>& positions = std::nullopt,
    const std::optional<torch::Tensor>& mrope_axes = std::nullopt,
    const std::optional<torch::Tensor>& group_positions = std::nullopt);

std::tuple<torch::Tensor, torch::Tensor> qwen4_qsa_candidates(
    const torch::Tensor& query,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    const torch::Tensor& complete);

torch::Tensor qwen4_qsa_index_q_norm_rope(const torch::Tensor& projected,
                                          const torch::Tensor& weight,
                                          const torch::Tensor& cos_sin_cache,
                                          const torch::Tensor& positions,
                                          double eps,
                                          int64_t mrope_sec0 = 0,
                                          int64_t mrope_sec1 = 0,
                                          int64_t mrope_sec2 = 0,
                                          bool mrope_interleaved = false);

torch::Tensor qwen4_qsa_select_slots(const torch::Tensor& query,
                                     const torch::Tensor& cache,
                                     const torch::Tensor& block_table,
                                     const torch::Tensor& lengths,
                                     const torch::Tensor& complete);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qwen4_qsa_select_decode(
    const torch::Tensor& query,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    const torch::Tensor& lengths,
    const torch::Tensor& complete,
    int64_t group_size);

torch::Tensor qwen4_qsa_sparse_attention(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& indices,
    double scale,
    const std::optional<torch::Tensor>& gate = std::nullopt);

torch::Tensor qwen4_hc_grouped_gemma_rms_norm(const torch::Tensor& streams,
                                              const torch::Tensor& weight,
                                              double eps);

torch::Tensor qwen4_hc_combine(const torch::Tensor& streams,
                               const torch::Tensor& block_output,
                               const std::optional<torch::Tensor>& injection);

std::tuple<torch::Tensor, torch::Tensor> tp_all_reduce_qwen4_hc_norm(
    const torch::Tensor& rank_data,
    const torch::Tensor& partial_pointers,
    const torch::Tensor& signal_pointers,
    const torch::Tensor& input,
    const torch::Tensor& streams,
    const torch::Tensor& injection,
    const torch::Tensor& weight,
    int64_t rank,
    int64_t world_size,
    double eps);

std::tuple<torch::Tensor, torch::Tensor> qwen4_moe_combine_and_hc_norm(
    const torch::Tensor& gemm2_sorted,
    const torch::Tensor& sorted_positions,
    const torch::Tensor& reduce_weight,
    const torch::Tensor& shared_out,
    const torch::Tensor& shared_gate_logits,
    const torch::Tensor& streams,
    const std::optional<torch::Tensor>& injection,
    const torch::Tensor& norm_weight,
    double eps);

std::tuple<torch::Tensor, torch::Tensor> qwen4_hc_combine_and_norm(
    const torch::Tensor& streams,
    const torch::Tensor& block_output,
    const std::optional<torch::Tensor>& injection,
    const torch::Tensor& norm_weight,
    double eps);

std::tuple<torch::Tensor, std::optional<torch::Tensor>>
qwen4_hc_split_silu_scale(const torch::Tensor& down_inject,
                          int64_t lowrank,
                          int64_t inject_channels,
                          int64_t hc_count);

torch::Tensor qwen4_hc_gate_mix(const torch::Tensor& normed,
                                const torch::Tensor& gate,
                                int64_t hc_count);

std::tuple<torch::Tensor, std::optional<torch::Tensor>>
qwen4_hc_down_silu_inject(const torch::Tensor& normed,
                          const torch::Tensor& weight,
                          int64_t lowrank,
                          int64_t inject_channels,
                          int64_t hc_count);

torch::Tensor qwen4_hc_up_gate_mix(const torch::Tensor& lowrank,
                                   const torch::Tensor& up_weight,
                                   const torch::Tensor& normed,
                                   int64_t hc_count);

std::tuple<torch::Tensor, torch::Tensor> qwen4_ple_gate_and_conv_norm(
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& streams,
    const torch::Tensor& norm_key,
    const torch::Tensor& norm_query,
    const torch::Tensor& norm_conv,
    double eps);

torch::Tensor qwen4_ple_short_conv_silu_add(const torch::Tensor& conv_input,
                                            const torch::Tensor& gated,
                                            const torch::Tensor& streams,
                                            const torch::Tensor& history,
                                            const torch::Tensor& conv_weight,
                                            int64_t dilation);

torch::Tensor qwen4_moe_permute(const torch::Tensor& hidden,
                                const torch::Tensor& dst_src,
                                int64_t top_k);

torch::Tensor qwen4_shared_gate_add(const torch::Tensor& shared_out,
                                    const torch::Tensor& gate_logits,
                                    const torch::Tensor& routed);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
qwen4_moe_router_and_shared_w13(const torch::Tensor& hidden,
                                const torch::Tensor& router_weight,
                                const torch::Tensor& shared_gate_weight,
                                const torch::Tensor& shared_w1_weight,
                                const torch::Tensor& shared_w3_weight);

torch::Tensor qwen4_moe_shared_w2_gate_add(
    const torch::Tensor& activated,
    const torch::Tensor& w2_weight,
    const torch::Tensor& shared_gate_logits,
    const torch::Tensor& routed);

// Returns [rows, num_heads * head_dim] from 3D inputs.
torch::Tensor qwen4_mul_sigmoid_gate(const torch::Tensor& output,
                                     const torch::Tensor& gate);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
mtp_prepare_draft_step_metadata(const torch::Tensor& positions,
                                const torch::Tensor& block_table,
                                const torch::Tensor& selected_rows,
                                const torch::Tensor& lengths,
                                int64_t page_size);

torch::Tensor vision_qkv_rotary(const torch::Tensor& qkv,
                                const torch::Tensor& cos_table,
                                const torch::Tensor& sin_table);

void gdn_copy_state_rows(torch::Tensor& state,
                         const torch::Tensor& read,
                         const torch::Tensor& write,
                         const torch::Tensor& valid);

// BF16 merged columns: [gate | up | 256 router scores | shared gate].
// With a separate FP32 router [rows, 256], omit the router scores in merged.
// Both layouts allow trailing padding to a multiple of eight columns.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
qwen4_moe_split_and_topk(
    const torch::Tensor& merged,
    int64_t shared_inter,
    const std::optional<torch::Tensor>& router = std::nullopt);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qwen4_moe_split_prefill(
    const torch::Tensor& merged,
    int64_t num_experts,
    int64_t shared_inter);

torch::Tensor qwen4_sigmoid_gated_rms_norm(const torch::Tensor& values,
                                           const torch::Tensor& gate,
                                           const torch::Tensor& weight,
                                           double eps);

torch::Tensor qwen4_gdn_publish_verify_and_sigmoid_norm(
    const torch::Tensor& intermediate,
    torch::Tensor& state,
    const torch::Tensor& write_indices,
    torch::Tensor& output,
    const torch::Tensor& z,
    const torch::Tensor& weight,
    double eps);

torch::Tensor gdn_prepare_prefill_state(const torch::Tensor& state,
                                        const torch::Tensor& indices,
                                        const torch::Tensor& has_initial);

torch::Tensor gdn_finalize_prefill_state(torch::Tensor& output,
                                         const torch::Tensor& final_state,
                                         torch::Tensor& state,
                                         const torch::Tensor& indices,
                                         const torch::Tensor& cu_seqlens);

std::tuple<torch::Tensor, torch::Tensor> gdn_prepare_prefill_gates(
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& dt_bias,
    const torch::Tensor& a_log);

void qwen4_qsa_prepare_graph_rows(const torch::Tensor& kv_seq_lens,
                                  const torch::Tensor& block_table,
                                  torch::Tensor& out_lengths,
                                  torch::Tensor& out_block_table,
                                  torch::Tensor& out_complete,
                                  int64_t width,
                                  int64_t ratio,
                                  int64_t page_size);

void qwen4_ple_update_verify_checkpoints(
    torch::Tensor& checkpoint_tokens,
    torch::Tensor& checkpoint_conv,
    const torch::Tensor& ckpt_read_indices,
    const torch::Tensor& write_state_indices,
    const torch::Tensor& tokens,
    const torch::Tensor& joined);

void qwen4_ple_gather_cpu_embedding(const torch::Tensor& sequences,
                                    const torch::Tensor& multipliers,
                                    const torch::Tensor& sizes,
                                    const torch::Tensor& offsets,
                                    const torch::Tensor& table,
                                    const std::optional<torch::Tensor>& fp8_lut,
                                    torch::Tensor& out,
                                    int64_t eos_token_id,
                                    int64_t ngram_size,
                                    int64_t heads_per_ngram);

torch::Tensor qwen4_ple_gather_verify_gpu_embedding(
    const torch::Tensor& checkpoint_tokens,
    const torch::Tensor& ckpt_read_indices,
    const torch::Tensor& tokens,
    const torch::Tensor& multipliers,
    const torch::Tensor& local_sizes,
    const torch::Tensor& local_offsets,
    const torch::Tensor& local_table,
    const std::optional<torch::Tensor>& fp8_lut,
    int64_t eos_token_id,
    int64_t ngram_size,
    int64_t heads_per_ngram,
    int64_t head_begin);

torch::Tensor qwen4_ple_gather_windows_gpu_embedding(
    const torch::Tensor& windows,
    const torch::Tensor& multipliers,
    const torch::Tensor& local_sizes,
    const torch::Tensor& local_offsets,
    const torch::Tensor& local_table,
    const std::optional<torch::Tensor>& fp8_lut,
    int64_t eos_token_id,
    int64_t ngram_size,
    int64_t heads_per_ngram,
    int64_t head_begin);

void qwen4_ple_gather_verify_sequences(const torch::Tensor& checkpoint_tokens,
                                       const torch::Tensor& ckpt_read_indices,
                                       const torch::Tensor& tokens,
                                       torch::Tensor& out_sequences);

void qwen4_update_paged_decode_metadata(const torch::Tensor& src_block_table,
                                        const torch::Tensor& src_slot_mapping,
                                        const torch::Tensor& src_kv_seq_lens,
                                        torch::Tensor& dst_block_table,
                                        torch::Tensor& dst_slot_mapping,
                                        torch::Tensor& dst_kv_seq_lens,
                                        int64_t query_width);
void qwen4_update_mtp_draft_step_lengths(const torch::Tensor& kv_seq_lens,
                                         const torch::Tensor& selected_rows,
                                         torch::Tensor& dst_step_lengths);
void musa_update_decode_graph_metadata(
    const torch::Tensor& src_input_ids,
    const torch::Tensor& src_positions,
    const torch::Tensor& src_block_table,
    const torch::Tensor& src_slot_mapping,
    const torch::Tensor& src_kv_seq_lens,
    torch::Tensor& dst_input_ids,
    torch::Tensor& dst_positions,
    torch::Tensor& dst_block_table,
    torch::Tensor& dst_slot_mapping,
    torch::Tensor& dst_kv_seq_lens,
    int64_t query_width,
    bool clear_block_table_tail,
    const std::optional<torch::Tensor>& src_selected_rows,
    const std::optional<torch::Tensor>& dst_selected_rows,
    const std::optional<torch::Tensor>& src_gdn_read,
    const std::optional<torch::Tensor>& src_gdn_write,
    const std::optional<torch::Tensor>& src_gdn_accepted,
    int64_t gdn_width,
    const std::optional<torch::Tensor>& dst_gdn_read,
    const std::optional<torch::Tensor>& dst_gdn_write,
    const std::optional<torch::Tensor>& dst_gdn_has_init,
    const std::optional<torch::Tensor>& dst_gdn_ckpt_read,
    const std::optional<torch::Tensor>& dst_gdn_conv_i64,
    const std::optional<torch::Tensor>& dst_gdn_conv_acc_i64,
    const std::optional<torch::Tensor>& dst_gdn_conv_i32,
    const std::optional<torch::Tensor>& dst_gdn_ckpt_write);
void musa_gather_rows_by_ptr(const torch::Tensor& row_ptrs,
                             torch::Tensor& out,
                             int64_t row_bytes);
torch::Tensor try_concat_row_slices(const std::vector<torch::Tensor>& slices);
bool try_clone_target_embeddings(const torch::Tensor& accepted_embeddings,
                                 const std::vector<int32_t>& accepted_lens,
                                 bool retain_replay_span,
                                 std::vector<torch::Tensor>& per_slot_out);
torch::Tensor qwen4_qsa_map_slots(
    const torch::Tensor& chosen,
    const torch::Tensor& block_table,
    const torch::Tensor& lengths,
    const torch::Tensor& complete,
    const std::optional<torch::Tensor>& request_ids,
    int64_t page_size,
    int64_t ratio);

torch::Tensor qwen4_qsa_topk_map_slots(
    const torch::Tensor& scores,
    const torch::Tensor& starts,
    const torch::Tensor& block_table,
    const torch::Tensor& lengths,
    const torch::Tensor& complete,
    const std::optional<torch::Tensor>& request_ids,
    int64_t page_size,
    int64_t ratio);

void qwen4_qsa_mqa_topk_map_slots(
    const torch::Tensor& raw_dots,
    torch::Tensor& scratch,
    const torch::Tensor& starts,
    const torch::Tensor& block_table,
    const torch::Tensor& lengths,
    const torch::Tensor& complete,
    const std::optional<torch::Tensor>& request_ids,
    torch::Tensor& out_slots,
    int64_t page_size,
    int64_t ratio);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
qwen4_qsa_build_group_union(const torch::Tensor& selected_slots,
                            int64_t group_size);

torch::Tensor qwen4_gdn_spec_verify(
    const torch::Tensor& mixed_qkv,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& a_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& state,
    const torch::Tensor& ckpt_read_indices,
    const std::optional<torch::Tensor>& write_indices,
    const std::optional<torch::Tensor>& intermediate,
    int64_t num_k_heads,
    double scale);

void gdn_publish_verify_checkpoints(const torch::Tensor& intermediate,
                                    torch::Tensor& state,
                                    const torch::Tensor& write_indices);

void gdn_update_verify_metadata(
    const torch::Tensor& read,
    const torch::Tensor& write,
    const torch::Tensor& accepted,
    int64_t width,
    torch::Tensor& out_read,
    torch::Tensor& out_write,
    torch::Tensor& out_has_init,
    torch::Tensor& out_ckpt_read,
    torch::Tensor& out_conv_i64,
    torch::Tensor& out_conv_acc_i64,
    const std::optional<torch::Tensor>& out_conv_i32,
    const std::optional<torch::Tensor>& out_ckpt_write = std::nullopt);

bool fused_moe_aot_available(int64_t num_tokens);
bool fused_moe_bf16_aot_available(int64_t num_tokens);
void prepare_fused_moe_aot(const torch::Device& device);
void prepare_fused_moe_bf16_aot(const torch::Device& device);

torch::Tensor fused_moe_aot_fp8(const torch::Tensor& hidden_states,
                                const torch::Tensor& w13,
                                const torch::Tensor& w13_scale,
                                const torch::Tensor& w2,
                                const torch::Tensor& w2_scale,
                                const torch::Tensor& topk_weights,
                                const torch::Tensor& topk_ids);

torch::Tensor fused_moe_aot_bf16(const torch::Tensor& hidden_states,
                                 const torch::Tensor& w13,
                                 const torch::Tensor& w2,
                                 const torch::Tensor& topk_weights,
                                 const torch::Tensor& topk_ids);

void rotary_embedding(torch::Tensor& positions,
                      torch::Tensor& query,
                      std::optional<torch::Tensor> key,
                      torch::Tensor& cos_sin_cache,
                      bool is_neox);

void active(torch::Tensor& output,
            const torch::Tensor& input,
            const std::string& act_mode,
            bool is_gated);

void mul_sigmoid_gate_inplace(torch::Tensor& out, const torch::Tensor& gate);

void fused_shared_expert_gate_inplace(torch::Tensor& shared_output,
                                      const torch::Tensor& hidden_states,
                                      const torch::Tensor& gate_weight);

void fa3_decode(const torch::Tensor& query,
                const torch::Tensor& k_cache,
                const torch::Tensor& v_cache,
                const torch::Tensor& cu_seqlens_q,
                const torch::Tensor& seqused_k,
                const torch::Tensor& page_table,
                const torch::Tensor& scheduler_metadata,
                int64_t max_seqlen_q,
                int64_t window_left,
                int64_t window_right,
                double sm_scale,
                torch::Tensor& output,
                torch::Tensor& output_lse);

void fa3_prefill(const torch::Tensor& query,
                 const torch::Tensor& key,
                 const torch::Tensor& value,
                 const torch::Tensor& cu_seqlens_q,
                 const torch::Tensor& cu_seqlens_k,
                 int64_t max_seqlen_q,
                 int64_t max_seqlen_k,
                 int64_t window_left,
                 int64_t window_right,
                 double sm_scale,
                 torch::Tensor& output,
                 torch::Tensor& output_lse);

// Builds metadata for paged-KV FA3 prefill.
torch::Tensor fa3_prefill_scheduler_metadata(const torch::Device& device,
                                             int32_t batch_size,
                                             int32_t num_heads_q,
                                             int32_t num_heads_kv,
                                             int32_t head_dim_qk,
                                             int32_t head_dim_vo,
                                             int32_t max_seqlen_q,
                                             int32_t max_seqlen_k,
                                             int32_t window_size_left,
                                             int32_t window_size_right,
                                             const torch::Tensor& cu_seqlens_q,
                                             const torch::Tensor& seqused_k);

void fa3_prefill_paged(const torch::Tensor& query,
                       const torch::Tensor& k_cache,
                       const torch::Tensor& v_cache,
                       const torch::Tensor& cu_seqlens_q,
                       const torch::Tensor& seqused_k,
                       const torch::Tensor& page_table,
                       const torch::Tensor& scheduler_metadata,
                       int64_t max_seqlen_q,
                       int64_t window_left,
                       int64_t window_right,
                       double sm_scale,
                       torch::Tensor& output,
                       torch::Tensor& output_lse);

torch::Tensor fa3_decode_scheduler_metadata(const torch::Device& device,
                                            int32_t batch_size,
                                            int32_t num_heads_q,
                                            int32_t num_heads_kv,
                                            int32_t head_dim_qk,
                                            int32_t head_dim_vo,
                                            int32_t max_seqlen_q,
                                            int32_t max_seqlen_k,
                                            int32_t window_size_left,
                                            int32_t window_size_right,
                                            const torch::Tensor& cu_seqlens_q,
                                            const torch::Tensor& seqused_k);

void gemma_rms_norm(torch::Tensor output,
                    torch::Tensor input,
                    torch::Tensor weight,
                    double eps);

std::tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>>
gemma_rms_norm_fp8(const torch::Tensor& input,
                   const torch::Tensor& weight,
                   double eps,
                   const std::optional<torch::Tensor>& residual,
                   bool keep_hidden);

void fused_add_gemma_rms_norm(torch::Tensor& input,
                              torch::Tensor& residual,
                              torch::Tensor& weight,
                              double epsilon);

void fused_qk_norm_rope(torch::Tensor& qkv,
                        int64_t num_heads_q,
                        int64_t num_heads_k,
                        int64_t num_heads_v,
                        int64_t head_dim,
                        double eps,
                        const torch::Tensor& q_weight,
                        const torch::Tensor& k_weight,
                        const torch::Tensor& cos_sin_cache,
                        bool interleaved,
                        const torch::Tensor& position_ids,
                        int64_t k_head_offset = 0);

void fused_qk_norm_rope_with_cache(torch::Tensor& qkv,
                                   int64_t num_heads_q,
                                   int64_t num_heads_kv,
                                   int64_t head_dim,
                                   double eps,
                                   const torch::Tensor& q_weight,
                                   const torch::Tensor& k_weight,
                                   const torch::Tensor& cos_sin_cache,
                                   bool interleaved,
                                   const torch::Tensor& position_ids,
                                   int64_t k_head_offset,
                                   torch::Tensor& k_cache,
                                   torch::Tensor& v_cache,
                                   const torch::Tensor& slot_mapping);

std::tuple<torch::Tensor, torch::Tensor> fused_qk_norm_partial_mrope(
    const torch::Tensor& qkv,
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t head_dim,
    int64_t rotary_dim,
    double eps,
    const torch::Tensor& q_weight,
    const torch::Tensor& k_weight,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& positions,
    int64_t k_head_offset,
    const std::vector<int64_t>& mrope_section,
    bool mrope_interleaved);

std::tuple<torch::Tensor, torch::Tensor> fused_qk_norm_partial_mrope_fp8(
    const torch::Tensor& qkv,
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t head_dim,
    int64_t rotary_dim,
    double eps,
    const torch::Tensor& q_weight,
    const torch::Tensor& k_weight,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& positions,
    int64_t k_head_offset,
    const std::vector<int64_t>& mrope_section,
    bool mrope_interleaved,
    std::optional<torch::Tensor> k_cache = std::nullopt,
    std::optional<torch::Tensor> v_cache = std::nullopt,
    std::optional<torch::Tensor> slot_mapping = std::nullopt);

torch::Tensor query_cast_fp8_e4m3(const torch::Tensor& query);

bool multi_tensor_pack_bytes(const std::vector<torch::Tensor>& srcs,
                             torch::Tensor& packed_dst);
bool multi_tensor_unpack_bytes(const torch::Tensor& packed_src,
                               const std::vector<torch::Tensor>& dsts);

std::pair<torch::Tensor, torch::Tensor> gather_fp8_paged_kv_contiguous(
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& page_table,
    const torch::Tensor& seqused_k);

std::tuple<torch::Tensor, torch::Tensor> fa3_fp8_contig_gqa6_gate_quant(
    const torch::Tensor& q,
    const torch::Tensor& k_contig,
    const torch::Tensor& v_contig,
    const torch::Tensor& cu_seqlens_q,
    const torch::Tensor& seqused_k,
    int64_t max_seqlen_q,
    double scale,
    const torch::Tensor& gate);

torch::Tensor matmul(torch::Tensor a,
                     torch::Tensor b,
                     std::optional<torch::Tensor> bias,
                     std::optional<torch::Tensor> output_buf = std::nullopt);

void gdn_fused_qkvzba_split_contiguous(const torch::Tensor& mixed_qkvz,
                                       const torch::Tensor& mixed_ba,
                                       torch::Tensor& mixed_qkv,
                                       torch::Tensor& z,
                                       torch::Tensor& b,
                                       torch::Tensor& a,
                                       int64_t num_heads_qk,
                                       int64_t num_heads_v,
                                       int64_t head_qk,
                                       int64_t head_v);

void partial_rotary_embedding_inplace(torch::Tensor& positions,
                                      torch::Tensor& query,
                                      torch::Tensor& key,
                                      torch::Tensor& cos_sin_cache,
                                      int64_t head_size,
                                      int64_t rotary_dim,
                                      bool is_neox);

torch::Tensor gemm_fp8_nt_groupwise(
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& a_scale,
    const torch::Tensor& b_scale,
    torch::ScalarType output_dtype,
    const std::optional<torch::Tensor>& output = std::nullopt);

// Returns {quantized_input, per_group_scale}.
std::tuple<torch::Tensor, torch::Tensor> per_token_group_quant_fp8(
    const torch::Tensor& input,
    int64_t group_size);

std::tuple<torch::Tensor, torch::Tensor> fused_swiglu_quant_fp8(
    const torch::Tensor& input,
    int64_t group_size);

std::tuple<torch::Tensor, torch::Tensor> fused_gated_rms_norm_quant_fp8(
    const torch::Tensor& input,
    const torch::Tensor& gate,
    const torch::Tensor& weight,
    double eps);

bool mul_sigmoid_gate_quant_supported(const torch::Tensor& input,
                                      const torch::Tensor& gate);

std::tuple<torch::Tensor, torch::Tensor> fused_mul_sigmoid_gate_quant_fp8(
    const torch::Tensor& input,
    const torch::Tensor& gate);

bool skinny_bf16_gemm_supported(const torch::Tensor& input,
                                const torch::Tensor& weight,
                                const torch::Tensor& output);

void skinny_bf16_gemm(const torch::Tensor& input,
                      const torch::Tensor& weight,
                      torch::Tensor& output);

bool fp8_skinny_gemm_supported(const torch::Tensor& a,
                               const torch::Tensor& b,
                               const torch::Tensor& a_scale,
                               const torch::Tensor& b_scale,
                               const torch::Tensor& out);

void fp8_skinny_gemm(const torch::Tensor& a,
                     const torch::Tensor& b,
                     const torch::Tensor& a_scale,
                     const torch::Tensor& b_scale,
                     torch::Tensor& out);

// Returns {fp8_rows, scales, src_to_dst, expert_counts}.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fused_moe_preprocess_fp8(const torch::Tensor& input,
                         const torch::Tensor& topk_ids,
                         int64_t num_experts,
                         int64_t group_size);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fused_moe_preprocess_fp8_sqmma(const torch::Tensor& input,
                               const torch::Tensor& topk_ids,
                               int64_t num_experts,
                               int64_t group_size);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
fused_moe_preprocess_bf16_compact(const torch::Tensor& input,
                                  const torch::Tensor& topk_ids,
                                  int64_t num_experts);

// Returns {padded_hidden, row_expert_ids, original_to_padded, group_m_counts}.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fused_moe_preprocess_bf16(const torch::Tensor& input,
                          const torch::Tensor& topk_ids,
                          int64_t num_experts,
                          int64_t alignment);

// Decode-only ragged MoE helpers use aligned 128-row blocks.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
fused_moe_ragged_preprocess_fp8(const torch::Tensor& input,
                                const torch::Tensor& topk_ids,
                                int64_t group_size,
                                int64_t alignment);

std::tuple<torch::Tensor, torch::Tensor> fused_moe_ragged_preprocess_bf16(
    const torch::Tensor& input,
    const torch::Tensor& topk_ids,
    int64_t alignment);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
fused_moe_decode_preprocess_bf16(const torch::Tensor& input,
                                 const torch::Tensor& topk_ids,
                                 int64_t num_experts,
                                 int64_t alignment);

torch::Tensor fused_moe_ragged_swiglu_bf16(const torch::Tensor& input,
                                           int64_t alignment);

torch::Tensor fused_moe_indexed_swiglu_bf16(const torch::Tensor& input,
                                            const torch::Tensor& valid_rows);

std::tuple<torch::Tensor, torch::Tensor> fused_moe_ragged_swiglu_quant_fp8(
    const torch::Tensor& input,
    int64_t group_size,
    int64_t alignment);

torch::Tensor fused_moe_ragged_combine(const torch::Tensor& down,
                                       const torch::Tensor& topk_weights,
                                       int64_t num_tokens,
                                       int64_t alignment);

torch::Tensor masked_moe_gemm_bf16(const torch::Tensor& input,
                                   const torch::Tensor& weights,
                                   const torch::Tensor& token_counts,
                                   torch::ScalarType output_dtype,
                                   int64_t expected_tokens);

torch::Tensor masked_moe_gemm_fp8(const torch::Tensor& input,
                                  const torch::Tensor& input_scale,
                                  const torch::Tensor& weights,
                                  const torch::Tensor& weight_scale,
                                  const torch::Tensor& token_counts,
                                  torch::ScalarType output_dtype,
                                  int64_t expected_tokens);

// Compact BF16 grouped GEMM. Input rows must be sorted by expert and
// token_counts must contain the number of consecutive rows for each expert.
torch::Tensor contiguous_moe_gemm_bf16(const torch::Tensor& input,
                                       const torch::Tensor& weights,
                                       const torch::Tensor& token_counts,
                                       torch::ScalarType output_dtype);

// Fixed-block BF16 Ragged GEMM. row_expert_ids has one entry per input row;
// valid expert ids occur in aligned blocks and padding rows contain -1.
torch::Tensor ragged_moe_gemm_bf16(const torch::Tensor& input,
                                   const torch::Tensor& weights,
                                   const torch::Tensor& row_expert_ids,
                                   torch::ScalarType output_dtype,
                                   int64_t alignment);

// Input rows must be sorted by expert and grouped by token_counts.
torch::Tensor contiguous_moe_gemm_fp8(const torch::Tensor& input,
                                      const torch::Tensor& input_scale,
                                      const torch::Tensor& weights,
                                      const torch::Tensor& weight_scale,
                                      const torch::Tensor& token_counts,
                                      torch::ScalarType output_dtype);

// Fixed-block FP8 Ragged GEMM. row_expert_ids has one entry per input row;
// valid expert ids occur at aligned block starts and padding rows contain -1.
torch::Tensor ragged_moe_gemm_fp8(const torch::Tensor& input,
                                  const torch::Tensor& input_scale,
                                  const torch::Tensor& weights,
                                  const torch::Tensor& weight_scale,
                                  const torch::Tensor& row_expert_ids,
                                  torch::ScalarType output_dtype,
                                  int64_t alignment);

std::tuple<torch::Tensor, torch::Tensor> moe_topk_softmax(
    const torch::Tensor& router_logits,
    int64_t topk);

// Shared CUDA-source helpers compiled into the MUSA kernel library via
// mcc_wrapper. musamapping exports these symbols in kernel::musa; host-side
// declarations must use that namespace as well.

void reshape_paged_cache(torch::Tensor slot_ids,
                         torch::Tensor keys,
                         torch::Tensor values,
                         torch::Tensor key_cache,
                         torch::Tensor value_cache);

void block_copy(torch::Tensor key_cache_ptrs,
                torch::Tensor value_cache_ptrs,
                torch::Tensor src_block_indices,
                torch::Tensor dst_block_indices,
                torch::Tensor cum_sum,
                int64_t numel_per_block,
                torch::ScalarType cache_dtype);

void rms_norm(torch::Tensor output,
              torch::Tensor input,
              torch::Tensor weight,
              double eps);

void rms_norm_quant_fp8_static(torch::Tensor output,
                               torch::Tensor fp8_output,
                               torch::Tensor input,
                               torch::Tensor weight,
                               double eps,
                               double scale);

void fused_add_rms_norm(torch::Tensor& input,
                        torch::Tensor& residual,
                        torch::Tensor& weight,
                        double epsilon);

std::tuple<torch::Tensor, torch::Tensor> moe_fused_topk(
    torch::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    const std::optional<torch::Tensor>& correction_bias,
    const std::string& scoring_func);

// Returns {src_dst, dst_src, expert_sizes}.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> moe_compute_index(
    const torch::Tensor& expert_id,
    int64_t num_experts);

torch::Tensor moe_combine_result(const torch::Tensor& gemm2,
                                 const torch::Tensor& reduce_weight,
                                 int64_t N,
                                 int32_t topk);

}  // namespace xllm::kernel::musa

#include "core/kernels/musa/gdn_ops.h"
