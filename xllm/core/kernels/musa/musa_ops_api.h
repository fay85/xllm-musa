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

#include <ATen/DynamicLibrary.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/torch.h>

#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "ATen/Tensor.h"

namespace xllm::kernel::musa {

// Replace negative schedule-overlap token placeholders on the current MUSA
// stream. An explicit stream may be supplied by the runtime when CUDA-compat
// and native-MUSA current-stream state must not be assumed to match. Returns
// false when the tensor contract is unsupported so the caller can retain its
// compatibility fallback.
bool replace_token(torch::Tensor& dst,
                   const torch::Tensor& src,
                   void* explicit_stream = nullptr);

// Pad a contiguous local prefill-SP shard on the current MUSA stream without
// routing through the MUDNN Fill composite. The prefix is copied byte-exactly
// and all appended rows are zero.
torch::Tensor deepseek_v4_sp_pad_local(const torch::Tensor& input,
                                       int64_t padded_rows);

// Address-stable variant used by piecewise Graph eager runners. The caller
// owns a contiguous output whose leading dimension is padded_rows.
void deepseek_v4_sp_pad_local_out(const torch::Tensor& input,
                                  torch::Tensor& output);

// Port of SGLang's DeepSeek-V4 h512/r64 fused query RMSNorm + RoPE path.
// The operation updates a contiguous BF16 [tokens, heads, 512] query in place
// on the current stream. Unsupported contracts return false so the model can
// retain the generic RMSNorm and partial-RoPE fallback.
bool deepseek_v4_q_rmsnorm_rope_inplace(torch::Tensor& query,
                                        const torch::Tensor& cos,
                                        const torch::Tensor& sin,
                                        double eps);

// Weighted h512/r64 RMSNorm + RoPE variant used by the shared KV head and main
// compressor outputs. The 1024-thread CUB reduction preserves xLLM's generic
// RMSNorm numerical order before applying RoPE.
bool deepseek_v4_weighted_rmsnorm_rope_inplace(torch::Tensor& input,
                                               const torch::Tensor& weight,
                                               const torch::Tensor& cos,
                                               const torch::Tensor& sin,
                                               double eps);

// Fuse the DeepSeek-V4 C4 indexer query's interleaved RoPE tail and normalized
// H128 transform in place. Returns false for unsupported shapes/dtypes so the
// caller can retain the portable Torch path.
bool deepseek_v4_rope_hadamard_inplace(torch::Tensor& query,
                                       const torch::Tensor& cos,
                                       const torch::Tensor& sin);

// Update the persistent C4 compressor state on the current MUSA stream. At a
// compression boundary, pooled_kv/pooled_score receive the exact contiguous
// candidates consumed by the existing Torch softmax/multiply/sum path.
bool deepseek_v4_compress_c4_update_and_prepare(torch::Tensor& kv_state,
                                                torch::Tensor& score_state,
                                                const torch::Tensor& kv_step,
                                                const torch::Tensor& score_step,
                                                const torch::Tensor& ape,
                                                int64_t absolute_position,
                                                torch::Tensor& pooled_kv,
                                                torch::Tensor& pooled_score);

// Compute the C4 boundary weighted reduction for exactly eight FP32 rows on
// the current MUSA stream. The softmax remains in Torch so this helper only
// replaces the temporary multiply tensor and the generic dim-0 reduction.
// Unsupported contracts return false and leave output untouched.
bool deepseek_v4_compress_c4_weighted_sum(const torch::Tensor& pooled_kv,
                                          const torch::Tensor& weights,
                                          torch::Tensor& output);

void fused_layernorm(const torch::Tensor& input,
                     torch::Tensor& output,
                     const std::optional<torch::Tensor>& residual,
                     const torch::Tensor& weight,
                     const std::optional<torch::Tensor>& beta,
                     const std::optional<torch::Tensor>& bias,
                     const std::optional<torch::Tensor>& quant_scale,
                     const std::optional<torch::Tensor>& residual_out,
                     const std::optional<torch::Tensor>& smooth_quant_scale,
                     const std::optional<torch::Tensor>& normed_out,
                     const std::string& mode,
                     double eps,
                     bool store_output_before_norm,
                     bool store_output_after_norm,
                     bool dynamic_quant);

void batch_prefill(torch::Tensor& float_workspace_buffer,
                   torch::Tensor& int_workspace_buffer,
                   torch::Tensor& page_locked_int_workspace_buffer,
                   torch::Tensor& query,
                   torch::Tensor& key,
                   torch::Tensor value,
                   const torch::Tensor& q_cu_seq_lens,
                   const torch::Tensor& kv_cu_seq_lens,
                   int64_t max_seqlen_q,
                   int64_t max_seqlen_kv,
                   double sm_scale,
                   torch::Tensor& output,
                   std::optional<torch::Tensor>& output_lse,
                   bool enable_cuda_graph);

void batch_decode(torch::Tensor& float_workspace_buffer,
                  torch::Tensor& int_workspace_buffer,
                  torch::Tensor& page_locked_int_workspace_buffer,
                  torch::Tensor& query,
                  torch::Tensor& k_cache,
                  const std::optional<torch::Tensor>& v_cache,
                  const torch::Tensor& block_table,
                  const torch::Tensor& kv_seq_lens,
                  double sm_scale,
                  torch::Tensor& output,
                  std::optional<torch::Tensor>& output_lse,
                  bool enable_cuda_graph);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v4_fp8_moe_prepare(const torch::Tensor& input,
                            const torch::Tensor& sorted_assignment,
                            const torch::Tensor& expert_counts,
                            int64_t topk,
                            int64_t alignment_m,
                            int64_t max_padded_assignments);

std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
deepseek_v4_fp8_moe_quant_prepare(const torch::Tensor& input,
                                  const torch::Tensor& sorted_assignment,
                                  const torch::Tensor& expert_counts,
                                  int64_t topk,
                                  int64_t alignment_m,
                                  int64_t max_padded_assignments);

std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
deepseek_v4_fp8_moe_scatter_prepare(const torch::Tensor& input_fp8,
                                    const torch::Tensor& input_scale,
                                    const torch::Tensor& sorted_assignment,
                                    const torch::Tensor& expert_counts,
                                    int64_t topk,
                                    int64_t alignment_m,
                                    int64_t max_padded_assignments);

// Single-token TP MoE preparation for Mate's masked grouped GEMM. The input is
// quantized once and scattered only to the selected expert slots. The returned
// tensors have shapes [experts, 1, hidden], [experts, 1, hidden / 128], and
// [experts], respectively.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v4_fp8_moe_masked_decode_prepare(const torch::Tensor& input,
                                          const torch::Tensor& local_ids,
                                          int64_t num_experts);

torch::Tensor deepseek_v4_fp8_moe_gemv_decode(
    const torch::Tensor& input,
    const torch::Tensor& local_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& w13,
    const torch::Tensor& w13_scale,
    const torch::Tensor& w2,
    const torch::Tensor& w2_scale,
    const torch::Tensor& activated_workspace,
    const torch::Tensor& routed_output_workspace,
    const torch::Tensor& output_workspace,
    double swiglu_limit);

std::tuple<torch::Tensor, torch::Tensor> deepseek_v4_fp8_moe_swiglu_quantize(
    const torch::Tensor& gate_up,
    const torch::Tensor& ragged_tokens_info,
    double swiglu_limit);

torch::Tensor deepseek_v4_fp8_moe_restore(
    const torch::Tensor& sorted_output,
    const torch::Tensor& padded_assignment,
    int64_t num_assignments);

torch::Tensor deepseek_v4_fp8_moe_restore_combine(
    const torch::Tensor& sorted_output,
    const torch::Tensor& route_to_padded,
    const torch::Tensor& topk_weights,
    const torch::Tensor& output);

// Quantize low-token DeepSeek-V4 activations directly into the MegaMoE
// symmetric buffer and copy routing metadata in the same launch. Returns false
// when the input does not match the specialized MUSA kernel contract.
bool deepseek_v4_mega_moe_pre_dispatch(
    const torch::Tensor& input,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& output,
    const torch::Tensor& output_scale,
    const torch::Tensor& output_topk_ids,
    const torch::Tensor& output_topk_weights);

torch::Tensor deepseek_v4_hc_head(
    const torch::Tensor& residual,
    const torch::Tensor& weight,
    const torch::Tensor& scale,
    const torch::Tensor& base,
    double norm_eps,
    double hc_eps,
    const std::optional<torch::Tensor>& output = std::nullopt,
    const std::optional<torch::Tensor>& workspace = std::nullopt);

// TP8 DeepSeek-V4 decode wo_a: [1, 1, 4096] x [1, 1024, 4096]^T.
// Returns an undefined tensor when the exact MUSA/BF16 contract is not met so
// the model can retain its torch::mm fallback.
torch::Tensor deepseek_v4_wo_a_m1(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const torch::Tensor& head_scales,
    const std::optional<torch::Tensor>& output = std::nullopt);

// TP8 DeepSeek-V4 shared-expert M=1 path. Fuses gate/up GEMV with SwiGLU,
// then uses a short-reduction GEMV for the local down projection.
torch::Tensor deepseek_v4_shared_expert_m1(
    const torch::Tensor& input,
    const torch::Tensor& gate_up_weight,
    const torch::Tensor& down_weight,
    double swiglu_limit,
    const std::optional<torch::Tensor>& intermediate = std::nullopt,
    const std::optional<torch::Tensor>& output = std::nullopt);

// BF16xBF16 -> FP32 router projection backed by Mate gemm_ops::bmm_fp16.
// Returns an undefined tensor when the AOT or input contract is unavailable.
torch::Tensor deepseek_v4_gate_bf16_fp32(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const std::optional<torch::Tensor>& output = std::nullopt,
    const std::string& uri = "gemm_ops");

// Packed expert GEMM used by the DeepEP low-latency data plane. Inputs use
// [local_experts, max_tokens, K] and masked_tokens contains the valid token
// count for each local expert. Returns an undefined tensor when the Mate AOT
// or the strict FP8 contract is unavailable.
torch::Tensor deepseek_v4_masked_fp8_moe_gemm(
    const torch::Tensor& input,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    const torch::Tensor& masked_tokens,
    int64_t expected_tokens,
    const std::optional<torch::Tensor>& output = std::nullopt,
    const std::string& uri = "gemm_ops");

// Resolve the masked FP8 GEMM AOT before entering a distributed DeepEP epoch.
// A failure here is safe to fall back because no dispatch has been launched.
bool deepseek_v4_masked_fp8_moe_available(const std::string& uri = "gemm_ops");

// Apply the DeepSeek-V4 limited SwiGLU to packed expert rows and quantize the
// valid rows to block-128 E4M3. Invalid rows are left unspecified because the
// following masked GEMM never reads them.
std::tuple<torch::Tensor, torch::Tensor> deepseek_v4_masked_swiglu_quantize(
    const torch::Tensor& gate_up,
    const torch::Tensor& masked_tokens,
    double swiglu_limit);

}  // namespace xllm::kernel::musa
