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
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace xllm {
namespace kernel {

struct CausalConv1dUpdateParams;
struct ChunkGatedDeltaRuleParams;
struct FusedGdnGatingParams;
struct FusedQkvzbaSplitReshapeParams;
struct FusedRecurrentGatedDeltaRuleParams;
struct GatedLayerNormParams;
struct PartialRotaryEmbeddingParams;
struct FusedSigmoidGatingDeltaRuleUpdateParams;

namespace musa {

// MUSA-owned GDN params. Kept out of core/kernels/param.h so common backend
// headers stay unchanged; MUSA layers call these via kernel::musa::.
struct MateGatedDeltaRulePrefillParams {
  torch::Tensor q;
  torch::Tensor k;
  torch::Tensor v;
  torch::Tensor g;
  torch::Tensor beta;
  std::optional<float> scale = std::nullopt;
  std::optional<torch::Tensor> initial_state = std::nullopt;
  std::optional<torch::Tensor> has_initial_state = std::nullopt;
  std::optional<torch::Tensor> cu_seqlens = std::nullopt;
  std::optional<std::vector<int32_t>> cu_seqlens_host = std::nullopt;
  std::optional<torch::Tensor> output = std::nullopt;
  std::optional<torch::Tensor> final_state = std::nullopt;
  std::optional<torch::Tensor> kkt_output = std::nullopt;
  bool use_qk_l2norm_in_kernel = true;
  bool allow_inplace_qk_l2norm = false;
  // Packed token storage is a capacity; live device cu_seqlens may be shorter
  // and change between graph replays. Keep padding outside recurrent state.
  bool use_fixed_token_capacity = false;
  // Optional single-pass interior checkpoint capture: 0-based 64-token chunk
  // index after which the recurrent state is written to interior_ckpt_state
  // ([1, Hv, Dv, Dk] contiguous FP32). Ignored when < 0.
  int32_t interior_ckpt_chunk_idx = -1;
  std::optional<torch::Tensor> interior_ckpt_state = std::nullopt;
};

struct MateGatedDeltaRuleDecodeParams {
  torch::Tensor mixed_qkv;
  torch::Tensor state;
  torch::Tensor A_log;
  torch::Tensor a;
  torch::Tensor dt_bias;
  torch::Tensor b;
  torch::Tensor state_indices;
  int64_t num_k_heads = 0;
  int64_t num_v_heads = 0;
  int64_t head_k_dim = 0;
  int64_t head_v_dim = 0;
  double scale = 0.0;
  bool use_qk_l2norm = true;
  std::optional<torch::Tensor> decode_output = std::nullopt;
};

// Fixed-width MTP verify input. The checkpoint variant writes each token's
// recurrent state directly into the expanded SSM cache rows.
struct MateGatedDeltaRuleMtpParams {
  torch::Tensor q;
  torch::Tensor k;
  torch::Tensor v;
  torch::Tensor A_log;
  torch::Tensor a;
  torch::Tensor dt_bias;
  torch::Tensor b;
  torch::Tensor state;
  torch::Tensor state_indices;
  torch::Tensor checkpoint_state_indices;
  torch::Tensor intermediate;
  torch::Tensor output;
  int64_t num_k_heads = 0;
  int64_t num_v_heads = 0;
  int64_t head_k_dim = 0;
  int64_t head_v_dim = 0;
  double scale = 0.0;
};

// MUSA-only extensions for graph-capture-safe persistent output buffers and
// contiguous QKVZ/BA layout. Kept out of core/kernels/param.h so common
// backend params stay unchanged.
struct FusedQkvzbaSplitReshapeExtras {
  // When true, mixed_qkvz is [all_q | all_k | all_v | all_z] and mixed_ba is
  // [all_b | all_a]. Otherwise the per-head-group interleaved layout from a
  // single merged projection is assumed.
  bool contiguous_input_layout = false;

  torch::Tensor mixed_qkv_out_buf;
  torch::Tensor z_out_buf;
  torch::Tensor b_out_buf;
  torch::Tensor a_out_buf;
};

torch::Tensor l2_norm(torch::Tensor& x, double eps);

std::pair<torch::Tensor, torch::Tensor> l2_norm_pair_fused(
    const torch::Tensor& query,
    const torch::Tensor& key,
    double eps);

// Normalizes Q/K in place. The fused H=128 kernel loads each row before any
// stores, so input/output aliasing is safe.
void l2_norm_pair_fused_inplace(torch::Tensor& query,
                                torch::Tensor& key,
                                double eps);

std::pair<torch::Tensor, torch::Tensor> fused_gdn_gating(
    FusedGdnGatingParams& params);

std::pair<torch::Tensor, torch::Tensor> fused_recurrent_gated_delta_rule(
    FusedRecurrentGatedDeltaRuleParams& params);

torch::Tensor causal_conv1d_update(
    CausalConv1dUpdateParams& params,
    const std::optional<torch::Tensor>& output_buf = std::nullopt);

torch::Tensor gated_layer_norm(
    GatedLayerNormParams& params,
    const std::optional<torch::Tensor>& output_buf = std::nullopt);

std::pair<torch::Tensor, torch::Tensor> partial_rotary_embedding(
    PartialRotaryEmbeddingParams& params);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fused_qkvzba_split_reshape_cat(
    FusedQkvzbaSplitReshapeParams& params,
    const FusedQkvzbaSplitReshapeExtras& extras = {});

std::pair<torch::Tensor, torch::Tensor> chunk_gated_delta_rule(
    ChunkGatedDeltaRuleParams& params);

torch::Tensor recurrent_gated_delta_rule(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    torch::Tensor& state,
    const std::optional<torch::Tensor>& beta,
    const std::optional<double> scale,
    const std::optional<torch::Tensor>& actual_seq_lengths,
    const std::optional<torch::Tensor>& ssm_state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const std::optional<torch::Tensor>& g,
    const std::optional<torch::Tensor>& gk);

bool mate_gdn_prefill_inline_ckpt_available(int64_t num_q_heads,
                                            int64_t num_v_heads,
                                            torch::ScalarType dtype,
                                            bool need_initial_state_mask);

std::pair<torch::Tensor, torch::Tensor> mate_gated_delta_rule_prefill(
    MateGatedDeltaRulePrefillParams& params);

torch::Tensor mate_gated_delta_rule_decode(
    MateGatedDeltaRuleDecodeParams& params);

torch::Tensor mate_gated_delta_rule_mtp(MateGatedDeltaRuleMtpParams& params);

std::string get_mate_gdn_mtp_uri(int64_t num_q_heads,
                                 int64_t num_v_heads,
                                 torch::ScalarType dtype,
                                 int64_t seq_len = 2);
bool mate_gdn_mtp_module_available(int64_t num_q_heads,
                                   int64_t num_v_heads,
                                   torch::ScalarType dtype,
                                   int64_t seq_len);
bool mate_gdn_mtp_checkpoint_module_available(int64_t num_q_heads,
                                              int64_t num_v_heads,
                                              torch::ScalarType dtype,
                                              int64_t seq_len);

torch::Tensor fused_gated_delta_rule_decode(
    MateGatedDeltaRuleDecodeParams& params);

void causal_conv1d_fwd(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor& out,
    const std::optional<torch::Tensor>& bias,
    const std::optional<torch::Tensor>& conv_states,
    const std::optional<torch::Tensor>& query_start_loc,
    const std::optional<torch::Tensor>& cache_indices,
    const std::optional<torch::Tensor>& has_initial_state,
    bool silu_activation,
    int64_t pad_slot_id,
    const std::optional<torch::Tensor>& read_cache_indices = std::nullopt);

struct GdnPrefillQkv {
  torch::Tensor q;
  torch::Tensor k;
  torch::Tensor v;
};

// Returns true when the convolution also normalized Q/K. If split_qkv is
// filled, the packed Q, K and V outputs replace the mixed output tensor.
bool causal_conv1d_fwd_token_major(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor& out,
    const std::optional<torch::Tensor>& bias,
    const torch::Tensor& conv_states,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& cache_indices,
    const torch::Tensor& has_initial_state,
    bool silu_activation,
    int64_t pad_slot_id,
    const std::optional<torch::Tensor>& prefix_x = std::nullopt,
    const std::optional<torch::Tensor>& read_cache_indices = std::nullopt,
    int32_t qk_channels = 0,
    GdnPrefillQkv* split_qkv = nullptr);

torch::Tensor causal_conv1d(const torch::Tensor& x,
                            const torch::Tensor& weight,
                            const torch::Tensor& conv_state,
                            const std::optional<torch::Tensor>& bias_opt,
                            const torch::IntArrayRef query_start_loc_opt,
                            const torch::IntArrayRef cache_indices_opt,
                            const torch::IntArrayRef initial_state_mode_opt,
                            const torch::IntArrayRef num_accepted_tokens_opt,
                            int64_t activation_mode,
                            int64_t pad_slot_id,
                            int64_t run_mode);

torch::Tensor causal_conv1d_prefill(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& conv_state,
    const std::optional<torch::Tensor>& bias,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& cache_indices,
    const torch::Tensor& has_initial_state,
    bool silu_activation,
    const std::optional<torch::Tensor>& prefix_x = std::nullopt,
    const std::optional<torch::Tensor>& read_cache_indices = std::nullopt,
    int32_t qk_channels = 0,
    bool* qk_normalized = nullptr,
    GdnPrefillQkv* split_qkv = nullptr);

torch::Tensor fused_sigmoid_gating_delta_rule_update(
    FusedSigmoidGatingDeltaRuleUpdateParams& params);

// Graph-safe Qwen3.5 MTP spec-verify causal conv: reads accepted counts on
// device. x/output [B, dim, seq]; cache_indices int64 [B];
// intermediate [B, seq, dim, state_len] (per-step conv state snapshot) or
// undefined when write_superstate commits directly into conv_state.
void causal_conv1d_mtp_verify(const torch::Tensor& x,
                              const torch::Tensor& weight,
                              torch::Tensor conv_state,
                              const torch::Tensor& cache_indices,
                              const torch::Tensor& num_accepted_tokens,
                              torch::Tensor output,
                              torch::Tensor intermediate,
                              bool silu_activation,
                              bool write_superstate);

// causal_conv1d_mtp_verify() with SiLU and write_superstate for a single
// sequence that also computes proj_output[seq, cols] = proj_input[seq, K] *
// proj_weight[cols, K]^T (all BF16) in the same launch, with the same
// arithmetic as skinny_bf16_gemm(). The support check takes the conv input
// shape so callers can decide before projecting.
bool causal_conv1d_mtp_verify_with_projection_supported(
    int64_t batch,
    int64_t seq_len,
    int64_t conv_width,
    torch::ScalarType dtype,
    const torch::Tensor& proj_input,
    const torch::Tensor& proj_weight);

void causal_conv1d_mtp_verify_with_projection(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor conv_state,
    const torch::Tensor& cache_indices,
    const torch::Tensor& num_accepted_tokens,
    torch::Tensor output,
    const torch::Tensor& proj_input,
    const torch::Tensor& proj_weight,
    torch::Tensor proj_output);

// Copies the accepted step of deferred spec-verify states into the linear
// caches. Undefined intermediates are skipped; rows whose logical state id is
// negative are padding and stay untouched.
void scatter_gdn_mtp_verify_states(torch::Tensor& ssm_cache,
                                   const torch::Tensor& ssm_intermediate,
                                   torch::Tensor& conv_cache,
                                   const torch::Tensor& conv_intermediate,
                                   const torch::Tensor& logical_state_indices,
                                   const torch::Tensor& accepted_tokens,
                                   int64_t checkpoint_stride);

// Copies `copy_bytes` bytes for each (src_ptrs[i], dst_ptrs[i]) span on the
// device and current stream of `anchor` in one batched launch.
void batch_copy_linear_state_slots(const torch::Tensor& anchor,
                                   const std::vector<const void*>& src_ptrs,
                                   const std::vector<void*>& dst_ptrs,
                                   size_t copy_bytes);

}  // namespace musa
}  // namespace kernel
}  // namespace xllm
