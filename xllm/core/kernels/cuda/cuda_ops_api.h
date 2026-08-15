/* Copyright 2025 The xLLM Authors. All Rights Reserved.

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

#include <ATen/DynamicLibrary.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <glog/logging.h>

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include "utils.h"

namespace xllm::kernel::cuda {

// TODO: add head_size parameter
void rotary_embedding(torch::Tensor& positions,
                      torch::Tensor& query,
                      std::optional<torch::Tensor> key,
                      torch::Tensor& cos_sin_cache,
                      // int64_t head_size,
                      bool is_neox);

// act_mode only support silu, gelu, gelu_tanh
void act_and_mul(torch::Tensor out,
                 torch::Tensor input,
                 const std::string& act_mode,
                 double swiglu_limit = 0.0);

torch::Tensor fp4_dequantize(
    const torch::Tensor& packed,
    const torch::Tensor& scale,
    bool signed_int4,
    torch::ScalarType output_dtype,
    const std::optional<torch::Tensor>& output = std::nullopt);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
moe_fp4_preformat(const torch::Tensor& w13_packed,
                  const torch::Tensor& w13_scale_fp8,
                  const torch::Tensor& w2_packed,
                  const torch::Tensor& w2_scale_fp8,
                  int64_t epilogue_tile_m);

torch::Tensor moe_fp4_grouped_gemm(
    const torch::Tensor& input,
    const torch::Tensor& topk_weights,
    const torch::Tensor& global_expert_ids,
    const torch::Tensor& local_expert_ids,
    const torch::Tensor& w13_packed,
    const torch::Tensor& w13_scale,
    const torch::Tensor& w13_scale_fp8,
    const torch::Tensor& w2_packed,
    const torch::Tensor& w2_scale,
    const torch::Tensor& w2_scale_fp8,
    double swiglu_limit,
    int64_t num_total_experts,
    int64_t local_expert_offset,
    int64_t local_num_experts,
    int64_t flashinfer_tile_tokens_dim,
    int64_t flashinfer_routing_method_type,
    int64_t flashinfer_tune_max_num_tokens,
    bool flashinfer_weights_preformatted,
    const std::optional<torch::Tensor>& activation_workspace = std::nullopt,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_dense_attention_decode(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& compressed_kv,
    const torch::Tensor& attn_sink,
    double softmax_scale,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_paged_attention_decode(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    int64_t window_size,
    const torch::Tensor& compressed_kv,
    const torch::Tensor& attn_sink,
    double softmax_scale,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_paged_attention_decode_with_paged_compressed_kv(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    const torch::Tensor& kv_seq_lens,
    int64_t window_size,
    const torch::Tensor& compressed_kv,
    const torch::Tensor& compressed_cache,
    const torch::Tensor& compressed_block_table,
    int64_t compressed_sequence_index,
    int64_t compressed_kv_len,
    const torch::Tensor& attn_sink,
    double softmax_scale,
    const std::optional<torch::Tensor>& retained_mass_output = std::nullopt,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_mate_sparse_attention_decode(
    const torch::Tensor& q,
    const torch::Tensor& packed_cache,
    const torch::Tensor& physical_indices,
    int64_t topk_length,
    const torch::Tensor& extra_packed_cache,
    const torch::Tensor& extra_physical_indices,
    int64_t extra_topk_length,
    const torch::Tensor& attn_sink,
    double softmax_scale,
    const std::optional<torch::Tensor>& output = std::nullopt);

// Batched MODEL1 entry point.  The scalar entry above remains the stable
// single-query ABI; this overload supplies one device length per query row.
torch::Tensor deepseek_v4_mate_sparse_attention_decode_batched(
    const torch::Tensor& q,
    const torch::Tensor& packed_cache,
    const torch::Tensor& physical_indices,
    const torch::Tensor& topk_lengths,
    const torch::Tensor& extra_packed_cache,
    const torch::Tensor& extra_physical_indices,
    const torch::Tensor& extra_topk_lengths,
    const torch::Tensor& attn_sink,
    double softmax_scale,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_mate_sparse_attention_prefill(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& compressed_kv,
    const torch::Tensor& attn_sink,
    double softmax_scale,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_mate_c4_sparse_attention_prefill(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& compressed_kv,
    const torch::Tensor& compressed_indices,
    const torch::Tensor& attn_sink,
    double softmax_scale,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_mate_local_sparse_attention_prefill(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& compressed_kv,
    const torch::Tensor& compressed_indices,
    const torch::Tensor& attn_sink,
    int64_t q_abs_start,
    int64_t compress_ratio,
    double softmax_scale,
    const std::optional<torch::Tensor>& output = std::nullopt);

void deepseek_v4_c128_prefill_metadata(torch::Tensor indices,
                                       torch::Tensor topk_length,
                                       int64_t token_pack,
                                       int64_t compressed_len,
                                       int64_t compiled_compressed_kv_len);

torch::Tensor deepseek_v4_gather_cache(
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_gate_gemv(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_shared_expert_gate(
    const torch::Tensor& hidden_states,
    const torch::Tensor& gate_weight,
    const torch::Tensor& shared_output,
    torch::Tensor routed_output);

torch::Tensor deepseek_v4_hc_pre_combine(
    const torch::Tensor& x_hc,
    const torch::Tensor& pre,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_hc_post(
    const torch::Tensor& x,
    const torch::Tensor& residual,
    const torch::Tensor& post,
    const torch::Tensor& comb,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_hc_rsqrt(const torch::Tensor& x, double eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v4_hc_pre_metadata(const torch::Tensor& mixes,
                            const torch::Tensor& hc_scale,
                            const torch::Tensor& hc_base,
                            int64_t hc_mult,
                            int64_t sinkhorn_iters,
                            double eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v4_hc_pre_decode(const torch::Tensor& x,
                          const torch::Tensor& hc_fn,
                          const torch::Tensor& hc_scale,
                          const torch::Tensor& hc_base,
                          int64_t hc_mult,
                          int64_t hc_sinkhorn_iters,
                          double norm_eps,
                          double hc_eps,
                          const std::optional<torch::Tensor>& norm_weight =
                              std::nullopt,
                          const std::optional<torch::Tensor>& prefill_hc_fn =
                              std::nullopt,
                          const std::optional<torch::Tensor>& output =
                              std::nullopt,
                          const std::optional<torch::Tensor>& post =
                              std::nullopt,
                          const std::optional<torch::Tensor>& comb =
                              std::nullopt);

torch::Tensor moe_fp8_blockwise_grouped_gemm(
    const torch::Tensor& input,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    const torch::Tensor& ragged_tokens_info,
    torch::ScalarType output_dtype,
    const std::optional<torch::Tensor>& output,
    const std::string& uri,
    const std::tuple<int64_t, int64_t, int64_t>& scale_granularity_mnk,
    int64_t alignment_m);

torch::Tensor fp8_blockwise_linear(const torch::Tensor& input,
                                   const torch::Tensor& weight,
                                   const torch::Tensor& weight_scale,
                                   torch::ScalarType output_dtype);

std::tuple<torch::Tensor, torch::Tensor> fp8_blockwise_quantize(
    const torch::Tensor& input);

void reshape_paged_cache(
    torch::Tensor slot_ids,   // [n_tokens]
    torch::Tensor keys,       // [n_tokens, n_kv_heads, head_dim]
    torch::Tensor values,     // [n_tokens, n_kv_heads, head_dim]
    torch::Tensor key_cache,  // [n_blocks, block_size, n_heads, head_dim]
    torch::Tensor value_cache);

void scatter_by_slot(torch::Tensor cache,
                     torch::Tensor slot_ids,
                     torch::Tensor values);

void deepseek_v4_scatter_cache(torch::Tensor cache,
                               torch::Tensor slot_ids,
                               torch::Tensor values);

void deepseek_v4_pack_fp8_cache(torch::Tensor cache,
                                torch::Tensor slot_ids,
                                torch::Tensor values);

void deepseek_v4_indexer_cache_quant_scatter(torch::Tensor cache,
                                             torch::Tensor scale_cache,
                                             torch::Tensor slot_ids,
                                             torch::Tensor values);

torch::Tensor deepseek_v4_indexer_cache_gather(
    const torch::Tensor& cache,
    const torch::Tensor& scale_cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    torch::ScalarType output_dtype,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_indexer_topk(
    const torch::Tensor& query,
    const torch::Tensor& weights,
    const torch::Tensor& cache,
    const torch::Tensor& scale_cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    int64_t topk,
    int64_t query_absolute_start,
    int64_t compress_ratio,
    const std::optional<torch::Tensor>& output = std::nullopt,
    const torch::Tensor& mate_compressed_block_table = torch::Tensor(),
    const torch::Tensor& mate_swa_block_table = torch::Tensor(),
    int64_t mate_kv_len = 0,
    int64_t mate_window_size = 0,
    int64_t mate_block_size = 0,
    const std::optional<torch::Tensor>& mate_physical_indices =
        std::nullopt,
    const std::optional<torch::Tensor>& mate_extra_physical_indices =
        std::nullopt);

// Profile-only bridge used by MUSA host translation units.  The event handle
// is opaque here so host code does not have to include CUDA stream headers;
// the CUDA-compatible backend records it on the same mapped current stream as
// the custom kernels being measured.
void deepseek_v4_record_profile_event(uintptr_t event_handle);
bool deepseek_v4_profile_stream_is_capturing();

torch::Tensor deepseek_v4_logical_to_physical_topk(
    const torch::Tensor& logical_indices,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t block_size,
    const std::optional<torch::Tensor>& output = std::nullopt);

std::tuple<torch::Tensor, torch::Tensor> deepseek_v4_prepare_mate_dsa_indices(
    const torch::Tensor& logical_indices,
    const torch::Tensor& compressed_block_table,
    const torch::Tensor& swa_block_table,
    int64_t sequence_index,
    int64_t kv_len,
    int64_t window_size,
    int64_t block_size,
    const std::optional<torch::Tensor>& physical_indices = std::nullopt,
    const std::optional<torch::Tensor>& extra_physical_indices = std::nullopt);

torch::Tensor deepseek_v4_compress_pool(
    const torch::Tensor& kv,
    const torch::Tensor& score,
    const torch::Tensor& ape,
    int64_t compress_ratio,
    int64_t head_dim,
    int64_t compressor_coeff,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_compress_decode(
    torch::Tensor kv_state,
    torch::Tensor score_state,
    const torch::Tensor& kv_step,
    const torch::Tensor& score_step,
    const torch::Tensor& ape,
    int64_t compress_ratio,
    int64_t head_dim,
    int64_t compressor_coeff,
    int64_t absolute_position,
    bool compute_boundary_output = true,
    const std::optional<torch::Tensor>& output = std::nullopt);

void block_copy(torch::Tensor key_cache_ptrs,
                torch::Tensor value_cache_ptrs,
                torch::Tensor src_block_indices,
                torch::Tensor dst_block_indices,
                torch::Tensor cum_sum,
                int64_t numel_per_block,
                torch::ScalarType cache_dtype);
#if !defined(USE_DCU)
void batch_prefill(const std::string& uri,
                   ffi::Array<int64_t> plan_info,
                   torch::Tensor float_workspace_buffer,
                   torch::Tensor int_workspace_buffer,
                   torch::Tensor page_locked_int_workspace_buffer,
                   torch::Tensor query,
                   torch::Tensor key,
                   torch::Tensor value,
                   torch::Tensor q_cu_seq_lens,
                   torch::Tensor kv_cu_seq_lens,
                   int64_t window_left,
                   double sm_scale,
                   torch::Tensor output,
                   std::optional<torch::Tensor>& output_lse,
                   const std::optional<torch::Tensor>& mask = std::nullopt);

// Wrapper function for batch_prefill that conditionally uses AttentionRunner
// for piecewise CUDA Graph capture
void batch_prefill_with_optional_piecewise_capture(
    const std::string& uri,
    ffi::Array<int64_t> plan_info,
    torch::Tensor float_workspace_buffer,
    torch::Tensor int_workspace_buffer,
    torch::Tensor page_locked_int_workspace_buffer,
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor q_cu_seq_lens,
    torch::Tensor kv_cu_seq_lens,
    int64_t window_left,
    double sm_scale,
    torch::Tensor output,
    std::optional<torch::Tensor>& output_lse);

void batch_prefill_non_causal(
    const std::string& uri,
    ffi::Array<int64_t> plan_info,
    torch::Tensor float_workspace_buffer,
    torch::Tensor int_workspace_buffer,
    torch::Tensor page_locked_int_workspace_buffer,
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor q_cu_seq_lens,
    torch::Tensor kv_cu_seq_lens,
    int64_t window_left,
    double sm_scale,
    torch::Tensor output,
    std::optional<torch::Tensor>& output_lse,
    const std::optional<torch::Tensor>& mask = std::nullopt);

void batch_chunked_prefill(
    const std::string& uri,
    ffi::Array<int64_t> plan_info,
    torch::Tensor float_workspace_buffer,
    torch::Tensor int_workspace_buffer,
    torch::Tensor page_locked_int_workspace_buffer,
    torch::Tensor query,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor paged_kv_indptr,
    torch::Tensor paged_kv_indices,
    torch::Tensor paged_kv_last_page_len,
    int64_t window_left,
    double sm_scale,
    torch::Tensor output,
    std::optional<torch::Tensor>& output_lse,
    std::optional<torch::Tensor> qo_indptr = std::nullopt,
    bool causal = true);

void batch_decode(const std::string& uri,
                  ffi::Array<int64_t> plan_info,
                  torch::Tensor float_workspace_buffer,
                  torch::Tensor int_workspace_buffer,
                  torch::Tensor page_locked_int_workspace_buffer,
                  torch::Tensor query,
                  torch::Tensor k_cache,
                  torch::Tensor v_cache,
                  torch::Tensor paged_kv_indptr,
                  torch::Tensor paged_kv_indices,
                  torch::Tensor paged_kv_last_page_len,
                  int64_t window_left,
                  double sm_scale,
                  torch::Tensor output,
                  std::optional<torch::Tensor>& output_lse,
                  bool use_tensor_core,
                  std::optional<torch::Tensor> qo_indptr = std::nullopt);
#endif  // !defined(USE_DCU)
void rms_norm(torch::Tensor output,
              torch::Tensor input,
              torch::Tensor weight,
              double eps);

void fused_add_rms_norm(torch::Tensor& input,     // [..., hidden_size]
                        torch::Tensor& residual,  // [..., hidden_size]
                        torch::Tensor& weight,    // [hidden_size]
                        double epsilon);

torch::Tensor matmul(torch::Tensor a,
                     torch::Tensor b,
                     std::optional<torch::Tensor> bias);

void cutlass_scaled_mm(torch::Tensor& c,
                       torch::Tensor const& a,
                       torch::Tensor const& b,
                       torch::Tensor const& a_scales,
                       torch::Tensor const& b_scales,
                       std::optional<torch::Tensor> const& bias);

// Static scaled FP8 quantization
// Quantizes input tensor to FP8 using a pre-computed scale factor
void static_scaled_fp8_quant(torch::Tensor& out,           // [..., d]
                             torch::Tensor const& input,   // [..., d]
                             torch::Tensor const& scale);  // [1]

// Fused dynamic FP8 quantize/dequantize roundtrip used by DeepSeek-V4 KV
// activation preparation. The result is written back in the input dtype.
bool deepseek_v4_fp8_quantize_dequantize(torch::Tensor& tensor,
                                         int64_t quant_dim,
                                         int64_t block_size);

// Fused dynamic INT8 quantize/dequantize roundtrip used by the DeepSeek-V4
// indexer query path. Output retains the input shape and dtype.
bool deepseek_v4_int8_quantize_dequantize(const torch::Tensor& input,
                                          torch::Tensor& output);

// FP8 scaled quantize: quantizes input tensor to FP8 e4m3 format
// Returns: (quantized_output, scale)
std::tuple<torch::Tensor, torch::Tensor> fp8_scaled_quantize(
    const torch::Tensor& input,
    const std::optional<torch::Tensor>& output = std::nullopt,
    const std::optional<torch::Tensor>& scale = std::nullopt);

// ============================================================================
// Fused RMSNorm + Static FP8 Quantization
// ============================================================================
// These functions combine RMSNorm and FP8 quantization to reduce memory
// bandwidth by avoiding the intermediate write-back to global memory.

// Fused RMSNorm + Static FP8 Quantization (without residual)
// Combines RMSNorm normalization and FP8 quantization in a single kernel.
// This is optimal for the first layer where no residual connection exists.
void rms_norm_static_fp8_quant(
    torch::Tensor& out,     // [..., hidden_size], FP8 output
    torch::Tensor& input,   // [..., hidden_size], input tensor
    torch::Tensor& weight,  // [hidden_size], RMSNorm weight
    torch::Tensor& scale,   // [1], FP8 quantization scale
    double epsilon);        // RMSNorm epsilon

// Fused Add + RMSNorm + Static FP8 Quantization (with residual)
// Combines residual addition, RMSNorm, and FP8 quantization in a single kernel.
// The residual tensor is updated in-place with the sum of input and residual.
void fused_add_rms_norm_static_fp8_quant(
    torch::Tensor& out,       // [..., hidden_size], FP8 output
    torch::Tensor& input,     // [..., hidden_size], input tensor
    torch::Tensor& residual,  // [..., hidden_size], residual (updated in-place)
    torch::Tensor& weight,    // [hidden_size], RMSNorm weight
    torch::Tensor& scale,     // [1], FP8 quantization scale
    double epsilon);          // RMSNorm epsilon

// FP8 scaled matmul for W8A8 quantization using CUTLASS kernels
// Performs: c = (a @ b.T) with scales applied
torch::Tensor fp8_scaled_matmul(
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& a_scale,
    const torch::Tensor& b_scale,
    torch::ScalarType output_dtype,
    const std::optional<torch::Tensor>& bias = std::nullopt,
    const std::optional<torch::Tensor>& output = std::nullopt);

std::pair<torch::Tensor, torch::Tensor> compute_topk_for_beam_search(
    torch::Tensor combined_probs,
    uint32_t batch_size,
    uint32_t beam_size,
    uint32_t top_k,
    torch::Device device);

std::pair<torch::Tensor, torch::Tensor> compute_topk_general(
    torch::Tensor input,
    uint32_t batch_size,
    uint32_t input_length,
    uint32_t k,
    torch::Device device);

torch::Tensor air_log_softmax_last_dim(const torch::Tensor& input,
                                       const torch::Tensor& temperatures);

void fused_qk_norm_rope(
    torch::Tensor& qkv,   // Combined QKV tensor [num_tokens,
                          // (num_heads_q+num_heads_k+num_heads_v)*head_dim]
    int64_t num_heads_q,  // Number of query heads
    int64_t num_heads_k,  // Number of key heads
    int64_t num_heads_v,  // Number of value heads
    int64_t head_dim,     // Dimension per head
    double eps,           // Epsilon for RMS normalization
    const torch::Tensor& q_weight,  // RMSNorm weights for query [head_dim]
    const torch::Tensor& k_weight,  // RMSNorm weights for key [head_dim]
    const torch::Tensor&
        cos_sin_cache,  // Cos/sin cache [max_position, rotary_dim]
    bool interleaved,   // Whether RoPE is applied in interleaved style
    const torch::Tensor& position_ids  // Position IDs for RoPE [num_tokens]
);

std::tuple<torch::Tensor, torch::Tensor> moe_fused_topk(
    torch::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    const std::optional<torch::Tensor>& correction_bias,
    const std::string& scoring_func,
    const std::optional<torch::Tensor>& topk_weights_output = std::nullopt,
    const std::optional<torch::Tensor>& topk_ids_output = std::nullopt);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> moe_gating_top_k_hash(
    const torch::Tensor& x,
    int64_t k,
    const c10::optional<torch::Tensor>& bias,
    const c10::optional<torch::Tensor>& input_ids,
    const c10::optional<torch::Tensor>& tid2eid,
    int64_t k_group,
    int64_t group_count,
    double routed_scaling_factor,
    double eps,
    int64_t group_select_mode,
    int64_t renorm,
    int64_t norm_type,
    bool out_flag,
    const std::optional<torch::Tensor>& topk_weights_output = std::nullopt,
    const std::optional<torch::Tensor>& topk_ids_output = std::nullopt);

torch::Tensor random_sample(const torch::Tensor& probs);

torch::Tensor cutlass_fused_moe(
    const torch::Tensor& input,                   // [num_tokens, hidden]
    const torch::Tensor& token_selected_experts,  // [num_tokens, top_k]
    const torch::Tensor& token_final_scales,      // [num_tokens, top_k]
    const torch::Tensor&
        fc1_expert_weights,  // [num_experts, inter_dim, hidden]
    const torch::Tensor&
        fc2_expert_weights,  // [num_experts, hidden, inter_dim]
    torch::ScalarType output_dtype,
    const std::vector<torch::Tensor>& quant_scales,
    int32_t tp_size,
    int32_t tp_rank,
    int32_t ep_size,
    int32_t ep_rank,
    int32_t cluster_size,
    int32_t cluster_rank,
    const std::optional<torch::Tensor>& fc1_expert_biases = std::nullopt,
    const std::optional<torch::Tensor>& fc2_expert_biases = std::nullopt,
    const std::optional<torch::Tensor>& input_sf = std::nullopt,
    const std::optional<torch::Tensor>& swiglu_alpha = std::nullopt,
    const std::optional<torch::Tensor>& swiglu_beta = std::nullopt,
    const std::optional<torch::Tensor>& swiglu_limit = std::nullopt,
    const std::optional<torch::Tensor>& output = std::nullopt,
    bool enable_alltoall = false,
    bool use_deepseek_fp8_block_scale = false,
    bool use_w4_group_scaling = false,
    bool use_mxfp8_act_scaling = false,
    bool min_latency_mode = false,
    bool use_packed_weights = false,
    int32_t tune_max_num_tokens = 8192,
    ActivationType activation_type = ActivationType::SWIGLU);

// ---- moe_compute_index (moe_compute_index.cu) ----
// Fused routing index: bincount + argsort replacement.
// Returns {src_dst, dst_src, expert_sizes}.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> moe_compute_index(
    const torch::Tensor& expert_id,
    int64_t num_experts);

// ---- moe_combine_result (moe_combine.cu) ----
// Fused combine: reorder + weighted sum in one pass.
torch::Tensor moe_combine_result(const torch::Tensor& gemm2,
                                 const torch::Tensor& reduce_weight,
                                 int64_t N,
                                 int32_t topk);

}  // namespace xllm::kernel::cuda
