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

#include "core/kernels/musa/register/deepseek_v41.h"

#include <glog/logging.h>
#include <torch/library.h>
#include <torch/torch.h>

#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/kernels/musa/deepseek_v4x_ops_api.h"
#include "core/kernels/musa/musa_dsv4_ops_api.h"
#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
namespace {

torch::Tensor ds_v41_engram_projection(const torch::Tensor& embedding,
                                       const torch::Tensor& weight,
                                       const torch::Tensor& scale) {
  CHECK(embedding.dim() == 2 && weight.dim() == 2 && embedding.size(0) > 0 &&
        embedding.size(0) <= 128 && embedding.size(1) == 768 &&
        weight.size(1) == 768 && weight.size(0) == 25600 &&
        scale.sizes() == torch::IntArrayRef({800, 24}))
      << "DSV4.1 TP8 Engram expects one 768-column block32 shard";
  CHECK(embedding.device().type() == torch::kPrivateUse1 &&
        embedding.device() == weight.device() &&
        embedding.device() == scale.device() &&
        embedding.scalar_type() == torch::kBFloat16 &&
        weight.scalar_type() == torch::kUInt8 &&
        scale.scalar_type() == torch::kFloat32 && weight.is_contiguous() &&
        scale.is_contiguous())
      << "DSV4.1 Engram expects BF16 input, packed FP8 bytes and FP32 scales "
         "on one MUSA device";
  auto [quantized, factors] = v13_w6n_bf16_to_fp8_b32(embedding);
  return v13_w6m_hw_fp8_gemm_bf16(
      quantized, factors, weight, scale, embedding.size(0));
}

torch::Tensor ds_v41_index_projection(const torch::Tensor& hidden,
                                      const torch::Tensor& weight,
                                      bool use_gemv) {
  CHECK(hidden.dim() == 2 && weight.dim() == 2 &&
        hidden.size(1) == weight.size(1) && hidden.size(1) > 0 &&
        hidden.size(0) > 0 && hidden.size(0) <= 128 && weight.size(0) > 0)
      << "DSV4.1 index projection expects compatible small matrices";
  CHECK(hidden.device().type() == torch::kPrivateUse1 &&
        hidden.device() == weight.device() &&
        hidden.scalar_type() == torch::kBFloat16 &&
        weight.scalar_type() == torch::kBFloat16)
      << "DSV4.1 index inputs must be BF16 on the same MUSA device";
  if (use_gemv) {
    CHECK(hidden.size(0) <= 8 && hidden.size(1) % 8 == 0)
        << "Invalid DSV4.1 index GEMV shape";
    return v13_w5p_bf16_gemv_f32(hidden, weight);
  }
  CHECK(hidden.size(1) % 32 == 0 && weight.size(0) % 16 == 0)
      << "Invalid DSV4.1 index WMMA shape";
  return v13_w5u_wmma_bf16_gemm(hidden, weight, /*split_k=*/4);
}

std::tuple<torch::Tensor, torch::Tensor> ds_v41_qkv_norm_rope(
    const torch::Tensor& qkv,
    const torch::Tensor& q_weight,
    const torch::Tensor& kv_weight,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    double eps) {
  CHECK(qkv.dim() == 2 && qkv.size(0) > 0 && qkv.size(0) <= 512 &&
        q_weight.dim() == 1 && kv_weight.dim() == 1 && q_weight.numel() > 0 &&
        q_weight.numel() + kv_weight.numel() == qkv.size(1))
      << "DSV4.1 Q and KV weights must partition the packed projection";
  CHECK(positions.sizes() == torch::IntArrayRef({qkv.size(0)}) &&
        table.dim() == 2 && table.size(0) > 0 && table.size(1) > 0 &&
        table.size(1) <= 64 && table.size(1) % 2 == 0 &&
        table.size(1) <= kv_weight.numel())
      << "DSV4.1 needs one position per row and a valid rotary tail";
  CHECK(qkv.device().type() == torch::kPrivateUse1 &&
        qkv.device() == q_weight.device() &&
        qkv.device() == kv_weight.device() &&
        qkv.device() == positions.device() && qkv.device() == table.device())
      << "DSV4.1 Q and KV normalization inputs must share a MUSA device";
  CHECK(qkv.scalar_type() == torch::kBFloat16 &&
        q_weight.scalar_type() == torch::kBFloat16 &&
        kv_weight.scalar_type() == torch::kBFloat16 &&
        (positions.scalar_type() == torch::kInt32 ||
         positions.scalar_type() == torch::kInt64) &&
        table.scalar_type() == torch::kFloat32)
      << "Expected BF16 projections and weights, integer positions and FP32 "
         "rotation table";
  return v13_rmsnorm_split2_rope_key(
      qkv, q_weight, kv_weight, positions, table, q_weight.numel(), eps);
}

std::tuple<torch::Tensor, torch::Tensor> ds_v41_qkv_norm_rope_split(
    const torch::Tensor& raw_q,
    const torch::Tensor& raw_kv,
    const torch::Tensor& q_weight,
    const torch::Tensor& kv_weight,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    double eps) {
  CHECK(raw_q.dim() == 2 && raw_kv.dim() == 2 && raw_q.size(0) > 0 &&
        raw_q.size(0) <= 512 && raw_kv.size(0) == raw_q.size(0) &&
        q_weight.dim() == 1 && kv_weight.dim() == 1 &&
        q_weight.numel() == raw_q.size(1) &&
        kv_weight.numel() == raw_kv.size(1))
      << "DSV4.1 split Q and KV projections must match their norm weights";
  CHECK(positions.sizes() == torch::IntArrayRef({raw_q.size(0)}) &&
        table.dim() == 2 && table.size(0) > 0 && table.size(1) > 0 &&
        table.size(1) <= 64 && table.size(1) % 2 == 0 &&
        table.size(1) <= kv_weight.numel())
      << "DSV4.1 needs one position per row and a valid rotary tail";
  CHECK(raw_q.device().type() == torch::kPrivateUse1 &&
        raw_kv.device() == raw_q.device() &&
        raw_q.device() == q_weight.device() &&
        raw_q.device() == kv_weight.device() &&
        raw_q.device() == positions.device() &&
        raw_q.device() == table.device())
      << "DSV4.1 split Q and KV normalization inputs must share a MUSA device";
  CHECK(raw_q.scalar_type() == torch::kBFloat16 &&
        raw_kv.scalar_type() == torch::kBFloat16 &&
        q_weight.scalar_type() == torch::kBFloat16 &&
        kv_weight.scalar_type() == torch::kBFloat16 &&
        (positions.scalar_type() == torch::kInt32 ||
         positions.scalar_type() == torch::kInt64) &&
        table.scalar_type() == torch::kFloat32)
      << "Expected BF16 projections and weights, integer positions and FP32 "
         "rotation table";
  return v13_rmsnorm_dual_rope_key(
      raw_q, raw_kv, q_weight, kv_weight, positions, table, eps);
}

torch::Tensor ds_v41_rope_tail64_inplace(torch::Tensor data,
                                         const torch::Tensor& positions,
                                         const torch::Tensor& table,
                                         bool inverse) {
  CHECK(data.defined() && positions.defined() && table.defined());
  CHECK(data.dim() == 2 || data.dim() == 3)
      << "DSV4.1 tail-64 RoPE expects 2D or 3D BF16 tensor";
  CHECK(data.is_contiguous() && data.scalar_type() == torch::kBFloat16);
  CHECK(data.device().type() == torch::kPrivateUse1 &&
        data.device() == positions.device() && data.device() == table.device())
      << "DSV4.1 tail-64 RoPE inputs must share a MUSA device";
  CHECK(positions.dim() == 1 && positions.size(0) == data.size(0) &&
        (positions.scalar_type() == torch::kInt32 ||
         positions.scalar_type() == torch::kInt64));
  CHECK(table.dim() == 2 && table.scalar_type() == torch::kFloat32 &&
        table.size(0) > 0 && table.size(1) > 0 && table.size(1) <= 64 &&
        table.size(1) % 2 == 0 && table.size(1) <= data.size(-1));
  v13_rope_tail64_inplace(data, positions, table, inverse);
  return data;
}

void check_dsv41_norm_inputs(const torch::Tensor& residual,
                             const torch::Tensor& pre,
                             const torch::Tensor& weight) {
  CHECK(residual.dim() == 3 && residual.size(0) > 0 &&
        residual.size(0) <= 1024 && residual.size(1) == 4 &&
        residual.size(2) == 5120)
      << "DSV4.1 mHC norm expects 1 to 1024 rows of four 5120-column streams";
  CHECK(pre.sizes() == torch::IntArrayRef({residual.size(0), 4}) &&
        weight.sizes() == torch::IntArrayRef({residual.size(2)}))
      << "DSV4.1 mHC coefficients and norm vector must match the residual";
  CHECK(residual.device().type() == torch::kPrivateUse1 &&
        residual.device() == pre.device() &&
        residual.device() == weight.device())
      << "DSV4.1 mHC norm inputs must share a MUSA device";
  CHECK(residual.scalar_type() == torch::kBFloat16 &&
        weight.scalar_type() == torch::kBFloat16 &&
        pre.scalar_type() == torch::kFloat32)
      << "DSV4.1 mHC norm expects BF16 residual and weight with FP32 "
         "coefficients";
  CHECK(residual.storage_offset() % 8 == 0 && weight.storage_offset() % 8 == 0)
      << "DSV4.1 mHC norm loads eight BF16 elements per vector";
}

torch::Tensor ds_v41_mhc_pre_norm(const torch::Tensor& residual,
                                  const torch::Tensor& pre,
                                  const torch::Tensor& weight,
                                  double eps) {
  check_dsv41_norm_inputs(residual, pre, weight);
  return v13_mhc_pre_combine_rmsnorm(residual, pre, weight, eps);
}

std::tuple<torch::Tensor, torch::Tensor> ds_v41_mhc_post_norm(
    const torch::Tensor& value,
    const torch::Tensor& residual,
    const torch::Tensor& post,
    const torch::Tensor& comb,
    const torch::Tensor& pre,
    const torch::Tensor& weight,
    double eps) {
  check_dsv41_norm_inputs(residual, pre, weight);
  const int64_t rows = residual.size(0);
  CHECK(value.sizes() == torch::IntArrayRef({rows, residual.size(2)}) &&
        post.sizes() == pre.sizes() &&
        comb.sizes() == torch::IntArrayRef({rows, 4, 4}))
      << "DSV4.1 mHC post norm inputs must match the residual shape";
  CHECK(value.device() == residual.device() &&
        post.device() == residual.device() &&
        comb.device() == residual.device())
      << "DSV4.1 mHC post norm inputs must share the residual device";
  CHECK(value.scalar_type() == torch::kBFloat16 &&
        value.storage_offset() % 8 == 0 &&
        post.scalar_type() == torch::kFloat32 &&
        comb.scalar_type() == torch::kFloat32)
      << "DSV4.1 mHC post norm expects aligned BF16 values and FP32 mixing "
         "coefficients";
  return v13_mhc_post_and_pre_norm(
      value, residual, post, comb, pre, weight, eps);
}

torch::Tensor ds_v41_mhc_post_fast(const torch::Tensor& value,
                                   const torch::Tensor& residual,
                                   const torch::Tensor& post,
                                   const torch::Tensor& comb) {
  CHECK(residual.dim() == 3 && residual.size(1) == 4)
      << "DSV4.1 mHC expects four residual streams";
  const int64_t rows = residual.size(0);
  const int64_t width = residual.size(2);
  CHECK(rows > 0 && rows <= 1024 && width > 0 && width % 8 == 0)
      << "Invalid DSV4.1 fast post shape";
  CHECK(value.sizes() == torch::IntArrayRef({rows, width}) &&
        post.sizes() == torch::IntArrayRef({rows, 4}) &&
        comb.sizes() == torch::IntArrayRef({rows, 4, 4}))
      << "DSV4.1 post inputs must match the residual shape";
  CHECK(residual.device().type() == torch::kPrivateUse1 &&
        value.device() == residual.device() &&
        post.device() == residual.device() &&
        comb.device() == residual.device())
      << "DSV4.1 post inputs must share a MUSA device";
  return v13_mhc_post_fast(value, residual, post, comb);
}

std::tuple<torch::Tensor, torch::Tensor> ds_v41_draft_init_mhc_hidden_pre(
    const torch::Tensor& hidden_2d) {
  return v13_draft_init_mhc_hidden_pre(hidden_2d);
}

torch::Tensor ds_v41_prefill_ragged_experts(const torch::Tensor& input,
                                            const torch::Tensor& ids,
                                            const torch::Tensor& weights,
                                            const torch::Tensor& gate_up,
                                            const torch::Tensor& gate_scale,
                                            const torch::Tensor& down,
                                            const torch::Tensor& down_scale,
                                            int64_t first_expert,
                                            double input_scale,
                                            double activation_scale,
                                            double limit,
                                            const std::string& directory,
                                            bool output_bf16,
                                            int64_t output_row_align) {
  return deepseek_v41_prefill_ragged_experts(input,
                                             ids,
                                             weights,
                                             gate_up,
                                             gate_scale,
                                             down,
                                             down_scale,
                                             first_expert,
                                             input_scale,
                                             activation_scale,
                                             limit,
                                             directory,
                                             output_bf16,
                                             /*metadata=*/nullptr,
                                             output_row_align);
}

std::tuple<torch::Tensor, torch::Tensor> ds_v41_swiglu_quant(
    const torch::Tensor& gate_up,
    const torch::Tensor& counts,
    double limit,
    double static_scale,
    bool valid_prefix) {
  return deepseek_v41_w4a8_swiglu_quant(
      gate_up, counts, limit, static_scale, valid_prefix);
}

void ds_v41_w4a8_prewarm_const_scale(const torch::Tensor& device_anchor,
                                     double scale_val) {
  deepseek_v41_w4a8_prewarm_const_scale(device_anchor.device(), scale_val);
}

std::tuple<torch::Tensor, torch::Tensor> ds_v41_w4a8_masked_gemm_swiglu_fp8(
    const torch::Tensor& input,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    const torch::Tensor& counts,
    double limit,
    double down_input_scale,
    int64_t small_tile_mode) {
  auto result = deepseek_v41_w4a8_masked_gemm_swiglu_fp8(input,
                                                         input_scale,
                                                         weight,
                                                         weight_scale,
                                                         counts,
                                                         limit,
                                                         down_input_scale,
                                                         small_tile_mode);
  if (!result.has_value()) {
    torch::Tensor empty = input.narrow(/*dim=*/0, /*start=*/0, /*length=*/0);
    return std::make_tuple(empty, empty);
  }
  return std::make_tuple(std::move(result->first), std::move(result->second));
}

torch::Tensor ds_v41_vit_add_bias_rmsnorm_inplace(
    torch::Tensor x,
    const torch::Tensor& bias_bf16,
    const torch::Tensor& weight_fp32,
    double eps) {
  return v13_vit_add_bias_rmsnorm_inplace(x, bias_bf16, weight_fp32, eps);
}

torch::Tensor ds_v41_mk_vit_add_rmsnorm_inplace(
    torch::Tensor x,
    const torch::Tensor& add_bf16,
    const torch::Tensor& weight_fp32,
    double eps) {
  return v13_mk_vit_add_rmsnorm_inplace(x, add_bf16, weight_fp32, eps);
}

void ds_v41_w4a8_prewarm_zero_ids(const torch::Tensor& device_anchor) {
  deepseek_v41_w4a8_prewarm_zero_ids(device_anchor.device());
}

torch::Tensor ds_v41_w4a8_masked_gemm(const torch::Tensor& input,
                                      const torch::Tensor& input_scale,
                                      const torch::Tensor& weight,
                                      const torch::Tensor& weight_scale,
                                      const torch::Tensor& counts,
                                      const std::string& library_path,
                                      bool per_token_scale) {
  return deepseek_v41_w4a8_masked_gemm(input,
                                       input_scale,
                                       weight,
                                       weight_scale,
                                       counts,
                                       library_path,
                                       per_token_scale,
                                       /*allow_small_tile=*/true,
                                       /*small_tile_mode=*/0);
}

torch::Tensor ds_v41_local_penalty_topk_bf16(
    const torch::Tensor& local_logits,
    int64_t vocab_offset,
    int64_t k_out,
    const std::optional<torch::Tensor>& unique_token_ids,
    const std::optional<torch::Tensor>& unique_token_counts,
    const std::optional<torch::Tensor>& unique_token_ids_lens,
    const std::optional<torch::Tensor>& frequency_penalties,
    const std::optional<torch::Tensor>& presence_penalties,
    const std::optional<torch::Tensor>& repetition_penalties,
    const std::optional<torch::Tensor>& temperatures) {
  const torch::Tensor empty;
  return v13_local_penalty_topk_bf16(local_logits,
                                     vocab_offset,
                                     k_out,
                                     unique_token_ids.value_or(empty),
                                     unique_token_counts.value_or(empty),
                                     unique_token_ids_lens.value_or(empty),
                                     frequency_penalties.value_or(empty),
                                     presence_penalties.value_or(empty),
                                     repetition_penalties.value_or(empty),
                                     temperatures.value_or(empty));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
ds_v41_merge_topk_topp_sample(const torch::Tensor& gathered,
                              const std::optional<torch::Tensor>& top_k,
                              const std::optional<torch::Tensor>& top_p,
                              const std::optional<torch::Tensor>& do_sample,
                              const std::optional<torch::Tensor>& uniform_rand,
                              int64_t rng_seed) {
  const torch::Tensor empty;
  return v13_merge_topk_topp_sample(gathered,
                                    top_k.value_or(empty),
                                    top_p.value_or(empty),
                                    do_sample.value_or(empty),
                                    uniform_rand.value_or(empty),
                                    static_cast<uint64_t>(rng_seed));
}

torch::Tensor ds_v41_sqmma_indexer_score_paged(
    const torch::Tensor& query,
    const torch::Tensor& index_cache,
    const torch::Tensor& block_table,
    const torch::Tensor& head_weights,
    const torch::Tensor& positions,
    int64_t committed,
    int64_t ratio,
    const std::optional<torch::Tensor>& cand_mask,
    int64_t num_reqs) {
  const torch::Tensor mask =
      cand_mask.has_value() ? *cand_mask : torch::Tensor{};
  return deepseek_v41_sqmma_indexer_score_paged(query,
                                                index_cache,
                                                block_table,
                                                head_weights,
                                                positions,
                                                committed,
                                                ratio,
                                                mask,
                                                num_reqs,
                                                torch::Tensor{});
}

torch::Tensor ds_v41_w6m_indexer_score_paged_cand_bf16(
    const torch::Tensor& query,
    const torch::Tensor& index_cache,
    const torch::Tensor& index_table,
    const torch::Tensor& head_weights,
    const torch::Tensor& position,
    int64_t committed,
    int64_t ratio,
    const std::optional<torch::Tensor>& cand_mask) {
  const torch::Tensor mask =
      cand_mask.has_value() ? *cand_mask : torch::Tensor{};
  return v13_w6m_indexer_score_paged_cand_bf16(query,
                                               index_cache,
                                               index_table,
                                               head_weights,
                                               position,
                                               committed,
                                               ratio,
                                               mask,
                                               torch::Tensor{});
}

void ds_v41_w8o_tree_2b_fix_idx_scores(const torch::Tensor& local_q,
                                       const torch::Tensor& index_cache,
                                       const torch::Tensor& req_index_tables,
                                       const torch::Tensor& local_w,
                                       const torch::Tensor& positions_all,
                                       const torch::Tensor& local_scores,
                                       int64_t tok0,
                                       int64_t local_toks,
                                       int64_t per_req_q,
                                       int64_t ratio,
                                       int64_t committed,
                                       int64_t table_req_base) {
  v13_w8o_tree_2b_fix_idx_scores(local_q,
                                 index_cache,
                                 req_index_tables,
                                 local_w,
                                 positions_all,
                                 const_cast<torch::Tensor&>(local_scores),
                                 tok0,
                                 local_toks,
                                 per_req_q,
                                 ratio,
                                 committed,
                                 table_req_base);
}

void ds_v41_dspark_markov_local_pack_argmax(
    const torch::Tensor& local_base_logits,
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits,
    const torch::Tensor& packed_out) {
  v13_dspark_markov_local_pack_argmax(local_base_logits,
                                      prev_ids,
                                      markov_embed,
                                      markov_head_shard,
                                      vocab_offset,
                                      fp32_logits,
                                      const_cast<torch::Tensor&>(packed_out));
}

void ds_v41_dspark_reduce_tp_argmax_packed(const torch::Tensor& gathered_packed,
                                           const torch::Tensor& prev_out,
                                           const torch::Tensor& tokens_out,
                                           int64_t step_col) {
  v13_dspark_reduce_tp_argmax_packed(gathered_packed,
                                     const_cast<torch::Tensor&>(prev_out),
                                     const_cast<torch::Tensor&>(tokens_out),
                                     step_col);
}

void ds_v41_w8o_dspark_markov_local_pack_top2(
    const torch::Tensor& local_base_logits,
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits,
    const torch::Tensor& packed_out) {
  v13_w8o_dspark_markov_local_pack_top2(local_base_logits,
                                        prev_ids,
                                        markov_embed,
                                        markov_head_shard,
                                        vocab_offset,
                                        fp32_logits,
                                        const_cast<torch::Tensor&>(packed_out));
}

void ds_v41_w8o_dspark_reduce_tp_top2_packed(
    const torch::Tensor& gathered_packed,
    const torch::Tensor& prev_main_out,
    const torch::Tensor& prev_alt_out,
    const torch::Tensor& tokens_out,
    double low_conf_margin,
    const std::optional<torch::Tensor>& margin0_out) {
  v13_w8o_dspark_reduce_tp_top2_packed(
      gathered_packed,
      const_cast<torch::Tensor&>(prev_main_out),
      const_cast<torch::Tensor&>(prev_alt_out),
      const_cast<torch::Tensor&>(tokens_out),
      static_cast<float>(low_conf_margin),
      margin0_out);
}

void ds_v41_w8t_dspark_reduce_tp_top2_depth1(
    const torch::Tensor& gathered_packed,
    const torch::Tensor& margin0_in,
    const torch::Tensor& prev_main_out,
    const torch::Tensor& prev_alt_inout,
    const torch::Tensor& best_depth_out,
    const torch::Tensor& tokens_out,
    double low_conf_margin,
    double d1_margin_bias) {
  v13_w8t_dspark_reduce_tp_top2_depth1(
      gathered_packed,
      margin0_in,
      const_cast<torch::Tensor&>(prev_main_out),
      const_cast<torch::Tensor&>(prev_alt_inout),
      const_cast<torch::Tensor&>(best_depth_out),
      const_cast<torch::Tensor&>(tokens_out),
      static_cast<float>(low_conf_margin),
      static_cast<float>(d1_margin_bias));
}

void ds_v41_w8t_dspark_markov_local_pack_argmax_sel(
    const torch::Tensor& local_logits_3d,
    const torch::Tensor& best_depth_in,
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits,
    const torch::Tensor& packed_out) {
  v13_w8t_dspark_markov_local_pack_argmax_sel(
      local_logits_3d,
      best_depth_in,
      prev_ids,
      markov_embed,
      markov_head_shard,
      vocab_offset,
      fp32_logits,
      const_cast<torch::Tensor&>(packed_out));
}

void ds_v41_w6j_batched_paged_scatter_2caches(const torch::Tensor& cache_a,
                                              const torch::Tensor& table_a,
                                              const torch::Tensor& vals_a,
                                              const torch::Tensor& cache_b,
                                              const torch::Tensor& table_b,
                                              const torch::Tensor& vals_b,
                                              const torch::Tensor& rows,
                                              int64_t rows_ratio,
                                              int64_t num_reqs,
                                              int64_t rows_per_req) {
  v13_w6j_batched_paged_scatter_2caches(const_cast<torch::Tensor&>(cache_a),
                                        table_a,
                                        vals_a,
                                        const_cast<torch::Tensor&>(cache_b),
                                        table_b,
                                        vals_b,
                                        rows,
                                        rows_ratio,
                                        num_reqs,
                                        rows_per_req);
}

std::tuple<torch::Tensor, torch::Tensor> ds_v41_paged_engram_hash_native(
    const torch::Tensor& ids,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    const torch::Tensor& history,
    const torch::Tensor& token_map,
    const torch::Tensor& multipliers,
    const torch::Tensor& primes,
    const torch::Tensor& offsets,
    int64_t pad_id,
    int64_t block_size,
    int64_t start,
    const torch::Tensor& lookback) {
  return v13_paged_engram_hash(ids,
                               positions,
                               table,
                               const_cast<torch::Tensor&>(history),
                               token_map,
                               multipliers,
                               primes,
                               offsets,
                               pad_id,
                               block_size,
                               start,
                               lookback.defined() && lookback.numel() > 0
                                   ? std::optional<torch::Tensor>(lookback)
                                   : std::nullopt);
}

}  // namespace

void register_deepseek_v41_def(torch::Library& registry) {
  registry.def(
      "deepseek_v41_swa_verify_refresh_tree(Tensor cache, Tensor current_kv, "
      "Tensor table, Tensor positions, int window, Tensor(a!) packed_rows, "
      "bool fuse_branch_a_scatter=False) -> Tensor");
  registry.def(
      "deepseek_v41_swa_packed_late_read(Tensor cache, Tensor current_kv, "
      "Tensor swa_table, int[] t_starts, int[] t_lens, int[] kv_lens, "
      "int[] w_floors, int window) -> (Tensor, Tensor)");
  registry.def(
      "deepseek_v41_swa_packed_late_commit(Tensor(a!) cache, "
      "Tensor current_kv, Tensor swa_table, int[] t_starts, int[] t_lens, "
      "int[] kv_lens) -> ()");
  registry.def(
      "deepseek_v41_indexer_candidates_native(Tensor scores, Tensor visible, "
      "int topk_blocks, int block_size, int pos_ratio=0) -> Tensor");
  registry.def(
      "deepseek_v41_indexer_select_native(Tensor scores, Tensor visible, "
      "int topk, Tensor? candidates=None, int pos_ratio=0) -> Tensor");
  registry.def(
      "deepseek_v41_indexer_select_bf16_native(Tensor scores, Tensor visible, "
      "int topk, Tensor? candidates=None, int pos_ratio=0) -> Tensor");

  registry.def("deepseek_v41_w4a8_dispatch", &deepseek_v41_w4a8_dispatch);
  registry.def(
      "deepseek_v41_prefill_ragged_experts(Tensor input, Tensor ids, Tensor "
      "weights, Tensor gate_up, Tensor gate_scale, Tensor down, Tensor "
      "down_scale, int first_expert, float input_scale, float "
      "activation_scale, float limit, str directory, bool output_bf16=False, "
      "int output_row_align=1) -> Tensor");
  registry.def("deepseek_v41_prefill_ragged_metadata_begin",
               &deepseek_v41_prefill_ragged_metadata_begin_handle);
  registry.def("deepseek_v41_prefill_ragged_metadata_finish",
               &deepseek_v41_prefill_ragged_metadata_finish_handle);
  registry.def(
      "deepseek_v41_prefill_ragged_experts_prepared(Tensor input, Tensor ids, "
      "Tensor weights, Tensor gate_up, Tensor gate_scale, Tensor down, Tensor "
      "down_scale, int first, float input_scale, float activation_scale, "
      "float limit, str directory, bool output_bf16, Tensor counts, Tensor "
      "offsets, Tensor links, int precomputed_total, int output_row_align=1) "
      "-> Tensor");
  registry.def("deepseek_v41_w4a8_swiglu_quant", &ds_v41_swiglu_quant);
  registry.def("deepseek_v41_w4a8_prewarm_const_scale",
               &ds_v41_w4a8_prewarm_const_scale);
  registry.def("deepseek_v41_w4a8_masked_gemm_swiglu_fp8",
               &ds_v41_w4a8_masked_gemm_swiglu_fp8);
  registry.def("deepseek_v41_bf16_add_fp32_inplace",
               &deepseek_v41_bf16_add_fp32_inplace);
  registry.def("deepseek_v41_block32_qdq", &deepseek_v41_block32_qdq);
  registry.def("deepseek_v41_transpose_block32_qdq",
               &deepseek_v41_transpose_block32_qdq);
  registry.def("deepseek_v41_engram_projection", &ds_v41_engram_projection);
  registry.def("deepseek_v41_engram_gate", &deepseek_v41_engram_gate);
  registry.def("deepseek_v41_engram_cpu_lut_gather_2layers",
               &deepseek_v41_engram_cpu_lut_gather_2layers);
  registry.def("deepseek_v41_engram_cpu_lut_gather_2layers_start",
               &deepseek_v41_engram_cpu_lut_gather_2layers_start);
  registry.def("deepseek_v41_engram_cpu_lut_gather_layer_finish",
               &deepseek_v41_engram_cpu_lut_gather_layer_finish);
  registry.def("deepseek_v41_engram_cpu_lut_gather_cancel",
               &deepseek_v41_engram_cpu_lut_gather_cancel);
  registry.def("deepseek_v41_w6r_engram_tree_q6_refresh",
               &deepseek_v41_w6r_engram_tree_q6_refresh);
  registry.def("deepseek_v41_w6r_q6_replay_prepare",
               &deepseek_v41_w6r_q6_replay_prepare);
  registry.def("deepseek_v41_engram_decode_prepare_async_start",
               &deepseek_v41_engram_decode_prepare_async_start);
  registry.def(
      "deepseek_v41_engram_decode_prepare_async_finish(Tensor weight0, "
      "Tensor scales0, int row_start0, Tensor weight1, Tensor scales1, "
      "int row_start1, Tensor out0, Tensor out1, Tensor ready_flags, "
      "bool enable_decode_parallel=False) -> ()");
  registry.def(
      "deepseek_v41_engram_decode_prepare_async_abort(Tensor expected_seq) -> "
      "()");
  registry.def("deepseek_v41_engram_wait_ready",
               &deepseek_v41_engram_wait_ready);
  registry.def("deepseek_v41_gate_topk", &deepseek_v41_gate_topk);
  registry.def("deepseek_v41_gate_topk3_wmma",
               &v13_w6l_wmma_gate_topk3_vbias_bf16);
  registry.def("deepseek_v41_gate_topk6_wmma",
               &v13_w6k_wmma_gate_topk6_vbias_bf16);
  registry.def("deepseek_v41_indexer_score", &deepseek_v41_indexer_score);
  registry.def("deepseek_v41_sqmma_indexer_score_paged",
               &ds_v41_sqmma_indexer_score_paged);
  registry.def("deepseek_v41_w6m_indexer_score_paged_cand_bf16",
               &ds_v41_w6m_indexer_score_paged_cand_bf16);
  registry.def("deepseek_v41_w8o_tree_2b_fix_idx_scores",
               &ds_v41_w8o_tree_2b_fix_idx_scores);
  registry.def("deepseek_v41_local_argmax_pack_bf16",
               &v13_local_argmax_pack_bf16);
  registry.def("deepseek_v41_dspark_markov_local_pack_argmax",
               &ds_v41_dspark_markov_local_pack_argmax);
  registry.def("deepseek_v41_dspark_reduce_tp_argmax_packed",
               &ds_v41_dspark_reduce_tp_argmax_packed);
  registry.def("deepseek_v41_w8o_dspark_markov_local_pack_top2",
               &ds_v41_w8o_dspark_markov_local_pack_top2);
  registry.def("deepseek_v41_w8o_dspark_reduce_tp_top2_packed",
               &ds_v41_w8o_dspark_reduce_tp_top2_packed);
  registry.def("deepseek_v41_w8t_dspark_reduce_tp_top2_depth1",
               &ds_v41_w8t_dspark_reduce_tp_top2_depth1);
  registry.def("deepseek_v41_w8t_dspark_markov_local_pack_argmax_sel",
               &ds_v41_w8t_dspark_markov_local_pack_argmax_sel);
  registry.def("deepseek_v41_w6j_batched_paged_scatter_2caches",
               &ds_v41_w6j_batched_paged_scatter_2caches);
  registry.def("deepseek_v41_w6j_batched_swa_commit_multi_layer",
               &v13_w6j_batched_swa_commit_multi_layer);
  registry.def("deepseek_v41_w6j_batched_engram_commit",
               [](torch::Tensor history,
                  const torch::Tensor& slots,
                  const torch::Tensor& mapped,
                  const torch::Tensor& val_indices) {
                 xllm::kernel::musa::v13_w6j_batched_engram_commit(
                     history, slots, mapped, val_indices);
               });
  registry.def("deepseek_v41_w6j_batched_compressed_commit_multi_layer",
               &v13_w6j_batched_compressed_commit_multi_layer);
  registry.def("deepseek_v41_w6j_batched_park_commit_multi_layer",
               &v13_w6j_batched_park_commit_multi_layer);
  registry.def("deepseek_v41_w6j_unified_graph_commit",
               &v13_w6j_unified_graph_commit);
  registry.def("deepseek_v41_w6s_draft_kv_norm_rope_qdq_scatter_3L",
               &v13_w6s_draft_kv_norm_rope_qdq_scatter_3L);
  registry.def("deepseek_v41_w6t_wctx_stage_inputs",
               [](const torch::Tensor& src_cap,
                  const torch::Tensor& src_pos,
                  const torch::Tensor& src_slots,
                  torch::Tensor dst_cap,
                  torch::Tensor dst_pos,
                  torch::Tensor dst_slots,
                  int64_t col_offset) {
                 xllm::kernel::musa::v13_w6t_wctx_stage_inputs(src_cap,
                                                               src_pos,
                                                               src_slots,
                                                               dst_cap,
                                                               dst_pos,
                                                               dst_slots,
                                                               col_offset);
               });
  registry.def("deepseek_v41_w5u_wmma_bf16_gemm", &v13_w5u_wmma_bf16_gemm);
  registry.def("deepseek_v41_index_projection", &ds_v41_index_projection);
  registry.def("deepseek_v41_draft_init_mhc_hidden_pre",
               &ds_v41_draft_init_mhc_hidden_pre);
  registry.def("deepseek_v41_mate_sparse_attention",
               &deepseek_v41_mate_sparse_attention);
  registry.def("deepseek_v41_mate_sparse_attention_prepared",
               &deepseek_v41_mate_sparse_attention_prepared);
  registry.def("deepseek_v41_paged_engram_hash_native",
               &ds_v41_paged_engram_hash_native);
  registry.def("deepseek_v41_mhc_dot_sinkhorn_native",
               &v13_mhc_dot_sinkhorn_decode);
  registry.def("deepseek_v41_mhc_prenorm_native",
               &v13_w5v_wmma_mhc_prenorm_meta);
  registry.def("deepseek_v41_qkv_norm_rope", &ds_v41_qkv_norm_rope);
  registry.def("deepseek_v41_qkv_norm_rope_split", &ds_v41_qkv_norm_rope_split);
  registry.def("deepseek_v41_mhc_pre_norm", &ds_v41_mhc_pre_norm);
  registry.def("deepseek_v41_mhc_post_norm", &ds_v41_mhc_post_norm);
  registry.def("deepseek_v41_mhc_post_fast", &ds_v41_mhc_post_fast);
  registry.def("deepseek_v41_mhc_prenorm_meta", &v13_mhc_prenorm_meta);
  registry.def("deepseek_v41_mhc_bf16_rms_meta", &v13_mhc_bf16_rms_meta);
  registry.def("deepseek_v41_pack_gather_fp8", &deepseek_v41_pack_gather_fp8);
  registry.def("deepseek_v41_paged_gather", &deepseek_v41_paged_gather);
  registry.def("deepseek_v41_paged_ring_read", &deepseek_v41_paged_ring_read);
  registry.def("deepseek_v41_paged_scatter_commit",
               &deepseek_v41_paged_scatter_commit);
  registry.def("deepseek_v41_pair_pool", &deepseek_v41_pair_pool);
  registry.def("deepseek_v41_pair_pool_unified_q6_norm",
               &deepseek_v41_pair_pool_unified_q6_norm);
  registry.def("deepseek_v41_query_tail_inplace",
               &deepseek_v41_query_tail_inplace);
  registry.def("deepseek_v41_rope_fp4_quant", &deepseek_v41_rope_fp4_quant);
  registry.def("deepseek_v41_rope_table", &deepseek_v41_rope_table);
  registry.def("deepseek_v41_rope_table_qdq", &deepseek_v41_rope_table_qdq);
  registry.def("deepseek_v41_rope_table_qdq_inplace",
               &deepseek_v41_rope_table_qdq_inplace);
  registry.def("deepseek_v41_output_rope_qdq_transpose_bf16",
               &deepseek_v41_output_rope_qdq_transpose_bf16);
  registry.def("deepseek_v41_rope_tail64_inplace", &ds_v41_rope_tail64_inplace);
  registry.def("deepseek_v41_scatter_prefill_cache_native",
               &deepseek_v41_scatter_prefill_cache_native);
  registry.def("deepseek_v41_scatter_small_cache_native",
               &deepseek_v41_scatter_small_cache_native);
  registry.def("deepseek_v41_scatter_wide_prefill_cache_native",
               &deepseek_v41_scatter_wide_prefill_cache_native);
  registry.def("deepseek_v41_shared_w13_wmma",
               &v13_w5u_wmma_shared_w13_swiglu_bf16);
  registry.def("deepseek_v41_shared_w2_wmma", &v13_w5u_wmma_shared_w2_bf16);
  registry.def("deepseek_v41_swa_decode_read", &deepseek_v41_swa_decode_read);
  registry.def("deepseek_v41_swa_draft_read", &deepseek_v41_swa_draft_read);
  registry.def("deepseek_v41_swa_draft_read_batched",
               &deepseek_v41_swa_draft_read_batched);
  registry.def("deepseek_v41_swa_prefill_sparse_picks",
               &deepseek_v41_swa_prefill_sparse_picks);
  registry.def("deepseek_v41_swa_verify_read", &deepseek_v41_swa_verify_read);
  registry.def("deepseek_v41_swa_verify_read_batched",
               &deepseek_v41_swa_verify_read_batched);
  registry.def("deepseek_v41_swa_verify_read_tree",
               &deepseek_v41_swa_verify_read_tree);
  registry.def("deepseek_v41_swa_verify_read_tree_paged",
               &deepseek_v41_swa_verify_read_tree_paged);
  registry.def("deepseek_v41_vit_bhsd_to_shd", &v13_vit_bhsd_to_shd);
  registry.def("deepseek_v41_vit_qkv_rope_split", &v13_vit_qkv_rope_split);
  registry.def("deepseek_v41_vit_rmsnorm", &v13_vit_rmsnorm);
  registry.def("deepseek_v41_vit_add_bias_rmsnorm_inplace",
               &ds_v41_vit_add_bias_rmsnorm_inplace);
  registry.def("deepseek_v41_mk_vit_add_rmsnorm_inplace",
               &ds_v41_mk_vit_add_rmsnorm_inplace);
  registry.def("deepseek_v41_vit_swiglu", &v13_vit_swiglu);
  registry.def("deepseek_v41_w4a8_combine", &deepseek_v41_w4a8_combine);
  registry.def("deepseek_v41_w4a8_masked_gemm", &ds_v41_w4a8_masked_gemm);
  registry.def("deepseek_v41_w4a8_prewarm_zero_ids",
               &ds_v41_w4a8_prewarm_zero_ids);
  registry.def("deepseek_v41_w4a8_forward_raw_ragged_decode",
               &deepseek_v41_w4a8_forward_raw_ragged_decode);
  registry.def("deepseek_v41_mk_bf16_to_rowwise_fp8_pad16",
               &v13_mk_bf16_to_rowwise_fp8_pad16);
  registry.def("deepseek_v41_mk_swiglu_rowwise_fp8_pad16",
               &v13_mk_swiglu_rowwise_fp8_pad16);
  registry.def("deepseek_v41_mk_out_rope_transpose_bf16_pad16",
               &v13_mk_out_rope_transpose_bf16_pad16);
  registry.def("deepseek_v41_mk_grouped_transpose_rowwise_fp8_pad16",
               &v13_mk_grouped_transpose_rowwise_fp8_pad16);
  registry.def("deepseek_v41_mk_u8_to_bf16_norm_lut",
               &v13_mk_u8_to_bf16_norm_lut);
  registry.def("deepseek_v41_w9q_sqmma_qb_rope_m16",
               &v13_w9q_sqmma_qb_rope_m16);
  registry.def("deepseek_v41_w9s_sqmma_idx_qb_bf16",
               &v13_w9s_sqmma_idx_qb_bf16);
  registry.def("deepseek_v41_w9t_sqmma_qkva_norm_rope_bf16",
               &v13_w9t_sqmma_qkva_norm_rope_bf16);
  registry.def("deepseek_v41_w9t_sqmma_woa_bf16", &v13_w9t_sqmma_woa_bf16);
  registry.def("deepseek_v41_w9t_sqmma_ob_bf16", &v13_w9t_sqmma_ob_bf16);
  registry.def("deepseek_v41_prefill_pack_fp8_gate_u8",
               &deepseek_v41_prefill_pack_fp8_gate_u8);
  registry.def("deepseek_v41_prefill_unpack_fp8_gate_u8",
               &deepseek_v41_prefill_unpack_fp8_gate_u8);
  registry.def("deepseek_v41_local_penalty_topk_bf16",
               &ds_v41_local_penalty_topk_bf16);
  registry.def("deepseek_v41_merge_topk_topp_sample",
               &ds_v41_merge_topk_topp_sample);
  registry.def("deepseek_v4_gate_bf16_fp32", &deepseek_v4_gate_bf16_fp32);
  registry.def("deepseek_v4_hc_post", &deepseek_v4_hc_post);
  registry.def("deepseek_v4_hc_pre_combine", &deepseek_v4_hc_pre_combine);
  registry.def("deepseek_v4_hc_pre_metadata", &deepseek_v4_hc_pre_metadata);
  registry.def("deepseek_v4_scatter_cache", &deepseek_v4_scatter_cache);
  registry.def("deepseek_v4_shared_swiglu", &deepseek_v4_shared_swiglu);
  registry.def("deepseek_v4_shared_swiglu_pair",
               &deepseek_v4_shared_swiglu_pair);
}

void register_deepseek_v41_impl(torch::Library& registry) {
  registry.impl("deepseek_v41_swa_verify_refresh_tree",
                TORCH_FN(deepseek_v41_swa_verify_refresh_tree));
  registry.impl("deepseek_v41_swa_packed_late_read",
                TORCH_FN(deepseek_v41_swa_packed_late_read));
  registry.impl("deepseek_v41_swa_packed_late_commit",
                TORCH_FN(deepseek_v41_swa_packed_late_commit));
  registry.impl("deepseek_v41_indexer_candidates_native",
                TORCH_FN(deepseek_v41_indexer_candidates_native));
  registry.impl("deepseek_v41_indexer_select_native",
                TORCH_FN(deepseek_v41_indexer_select_native));
  registry.impl("deepseek_v41_prefill_ragged_experts",
                TORCH_FN(ds_v41_prefill_ragged_experts));
  registry.impl("deepseek_v41_prefill_ragged_experts_prepared",
                TORCH_FN(deepseek_v41_prefill_ragged_experts_prepared));
  registry.impl("deepseek_v41_indexer_select_bf16_native",
                TORCH_FN(deepseek_v41_indexer_select_bf16_native));
  registry.impl("deepseek_v41_engram_decode_prepare_async_finish",
                TORCH_FN(deepseek_v41_engram_decode_prepare_async_finish));
  registry.impl("deepseek_v41_engram_decode_prepare_async_abort",
                TORCH_FN(deepseek_v41_engram_decode_prepare_async_abort));
}

}  // namespace xllm::kernel::musa
