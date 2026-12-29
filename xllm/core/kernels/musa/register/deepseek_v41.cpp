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

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include "core/kernels/musa/deepseek_v41/kernels.h"
#include "core/kernels/musa/deepseek_v41/ops_api.h"
#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
namespace {

torch::Tensor ds_v41_engram_projection(const torch::Tensor& embedding,
                                       const torch::Tensor& weight,
                                       const torch::Tensor& scale) {
  CHECK(embedding.dim() == 2 && weight.dim() == 2 && embedding.size(0) > 0 &&
        embedding.size(0) <= 384 && embedding.size(1) == 768 &&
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
        hidden.size(0) > 0 && hidden.size(0) <= 512 && weight.size(0) > 0)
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
  return deepseek_v41_rmsnorm_dual_rope_key(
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
  return deepseek_v41_vit_add_bias_rmsnorm_inplace(
      x, bias_bf16, weight_fp32, eps);
}

torch::Tensor ds_v41_mk_vit_add_rmsnorm_inplace(
    torch::Tensor x,
    const torch::Tensor& add_bf16,
    const torch::Tensor& weight_fp32,
    double eps) {
  return deepseek_v41_vit_add_rmsnorm_inplace(x, add_bf16, weight_fp32, eps);
}

void ds_v41_w4a8_prewarm_zero_ids(const torch::Tensor& device_anchor) {
  deepseek_v41_w4a8_prewarm_zero_ids(device_anchor.device());
}

std::tuple<torch::Tensor, torch::Tensor> ds_v41_fp4_per_token_quant_fp8(
    const torch::Tensor& input) {
  auto [q, s] = deepseek_v41_fp4_per_token_quant_fp8(input);
  return std::make_tuple(std::move(q), std::move(s));
}

std::tuple<torch::Tensor, torch::Tensor> ds_v41_fp4_unpack_gate_from_packed_u8(
    const torch::Tensor& packed_all,
    int64_t hidden,
    int64_t topk) {
  auto [w, ids] =
      deepseek_v41_fp4_unpack_gate_from_packed_u8(packed_all, hidden, topk);
  return std::make_tuple(std::move(w), std::move(ids));
}

std::tuple<torch::Tensor, torch::Tensor> ds_v41_fp4_swiglu_quant_masked(
    const torch::Tensor& gate_up,
    const torch::Tensor& counts,
    double limit,
    bool blk8_interleaved) {
  auto [act, scale] = deepseek_v41_fp4_swiglu_quant_masked(
      gate_up, counts, limit, blk8_interleaved);
  return std::make_tuple(std::move(act), std::move(scale));
}

void ds_v41_fp4_v2_warmup(const torch::Tensor& device_anchor,
                          double down_input_scale,
                          const std::string& gu_so_path,
                          const std::string& dn_so_path) {
  deepseek_v41_fp4_v2_warmup(
      device_anchor.device(), down_input_scale, gu_so_path, dn_so_path);
}

torch::Tensor ds_v41_fp4_masked_gemm(
    const torch::Tensor& input,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_res,
    const std::optional<torch::Tensor>& weight_res_p16,
    const torch::Tensor& weight_epi,
    const torch::Tensor& counts,
    const std::string& mate_dir,
    const std::string& m32_so_path,
    int64_t expected_tokens_per_expert) {
  return deepseek_v41_fp4_masked_gemm(
      input,
      input_scale,
      weight,
      weight_res,
      weight_res_p16.value_or(torch::Tensor()),
      weight_epi,
      counts,
      mate_dir,
      m32_so_path,
      expected_tokens_per_expert);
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
  return deepseek_v41_local_penalty_topk_bf16(
      local_logits,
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
  return deepseek_v41_merge_topk_topp_sample(gathered,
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
  return deepseek_v41_indexer_score_paged_cand_bf16(query,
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
  deepseek_v41_tree_2b_fix_indexer_scores(
      local_q,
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
  deepseek_v41_dspark_markov_local_pack_argmax(
      local_base_logits,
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
  deepseek_v41_dspark_reduce_tp_argmax_packed(
      gathered_packed,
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
  deepseek_v41_dspark_markov_local_pack_top2(
      local_base_logits,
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
  deepseek_v41_dspark_reduce_tp_top2_packed(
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
  deepseek_v41_dspark_reduce_tp_top2_depth1(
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
  deepseek_v41_dspark_markov_local_pack_argmax_selected(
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

void check_musa_tensor(const torch::Tensor& tensor,
                       const torch::Device& device,
                       torch::ScalarType dtype,
                       bool require_contiguous,
                       const char* name) {
  CHECK(tensor.defined()) << name << " must be defined.";
  CHECK_EQ(tensor.device().type(), torch::kPrivateUse1)
      << name << " must reside on a MUSA device.";
  CHECK_EQ(tensor.device(), device)
      << name << " must reside on the same MUSA device.";
  CHECK_EQ(tensor.scalar_type(), dtype) << name << " has unexpected dtype.";
  if (require_contiguous) {
    CHECK(tensor.is_contiguous()) << name << " must be contiguous.";
  }
}

void check_optional_float_or_bf16(const std::optional<torch::Tensor>& opt,
                                  const torch::Device& device,
                                  bool require_contiguous,
                                  const char* name) {
  if (!opt.has_value() || !opt->defined() || opt->numel() == 0) {
    return;
  }
  CHECK_EQ(opt->device().type(), torch::kPrivateUse1)
      << name << " must reside on a MUSA device.";
  CHECK_EQ(opt->device(), device)
      << name << " must reside on the same MUSA device.";
  CHECK(opt->scalar_type() == torch::kFloat32 ||
        opt->scalar_type() == torch::kBFloat16)
      << name << " must be float32 or bfloat16.";
  if (require_contiguous) {
    CHECK(opt->is_contiguous()) << name << " must be contiguous.";
  }
}

void check_sparse_verify_shapes(const torch::Tensor& draft_tokens,
                                const torch::Tensor& sparse_ids,
                                const torch::Tensor& sparse_probs,
                                int64_t expected_query_width) {
  CHECK_EQ(sparse_ids.size(0), draft_tokens.size(0))
      << "sparse_ids batch size must match draft_tokens.";
  CHECK_EQ(sparse_ids.size(1), expected_query_width)
      << "sparse_ids query width mismatch.";
  CHECK_LE(sparse_ids.size(2), 256)
      << "sparse_ids sparse width must be <= 256.";
  CHECK_EQ(sparse_probs.sizes(), sparse_ids.sizes())
      << "sparse_probs shape must match sparse_ids.";
}

void check_optional_typed(const std::optional<torch::Tensor>& opt,
                          const torch::Device& device,
                          torch::ScalarType dtype,
                          bool require_contiguous,
                          const char* name) {
  if (!opt.has_value() || !opt->defined() || opt->numel() == 0) {
    return;
  }
  check_musa_tensor(*opt, device, dtype, require_contiguous, name);
}

void check_verify_positions_tensor(const torch::Tensor& positions,
                                   const torch::Device& device,
                                   int64_t expected_cols,
                                   const char* name) {
  CHECK(positions.defined()) << name << " must be defined.";
  CHECK_EQ(positions.device().type(), torch::kPrivateUse1)
      << name << " must reside on a MUSA device.";
  CHECK_EQ(positions.device(), device)
      << name << " must reside on the same MUSA device.";
  CHECK(positions.scalar_type() == torch::kInt32 ||
        positions.scalar_type() == torch::kInt64)
      << name << " must be int32 or int64.";
  CHECK(positions.dim() == 1 || positions.dim() == 2)
      << name << " must be 1-D [B*Q] or 2-D [axes, B*Q].";
  CHECK_EQ(positions.size(-1), expected_cols)
      << name << " trailing dimension must equal B * Q.";
  CHECK(positions.is_contiguous()) << name << " must be contiguous.";
}

uint32_t checked_u32(int64_t value, const char* name) {
  CHECK_GE(value, 0) << name << " must be non-negative.";
  CHECK_LE(value, static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
      << name << " exceeds uint32_t range.";
  return static_cast<uint32_t>(value);
}

int32_t checked_i32(int64_t value, const char* name) {
  CHECK_GE(value, static_cast<int64_t>(std::numeric_limits<int32_t>::min()))
      << name << " is below int32_t range.";
  CHECK_LE(value, static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
      << name << " exceeds int32_t range.";
  return static_cast<int32_t>(value);
}

void ds_v41_dspark_assemble_tree_step(
    const torch::Tensor& dspark_tree,
    const std::optional<torch::Tensor>& suffix_tokens,
    const std::optional<torch::Tensor>& suffix_mode,
    torch::Tensor out_draft_tokens,
    torch::Tensor positions_inout,
    int64_t num_spec_tokens,
    bool always_tree) {
  CHECK(dspark_tree.defined() && dspark_tree.dim() == 2)
      << "dspark_tree must be a defined 2-D tensor.";
  const torch::Device dev = dspark_tree.device();
  check_musa_tensor(dspark_tree,
                    dev,
                    torch::kInt64,
                    /*require_contiguous=*/false,
                    "dspark_tree");
  const int64_t batch_size = dspark_tree.size(0);
  CHECK_GE(batch_size, 1) << "dspark_assemble_tree_step requires batch >= 1.";
  CHECK(num_spec_tokens == 5 || num_spec_tokens == 7 || num_spec_tokens == 9)
      << "dspark_assemble_tree_step only supports num_spec_tokens in {5, 7, "
         "9}.";
  const int64_t min_dspark_cols = (num_spec_tokens == 9) ? 10 : 7;
  CHECK_GE(dspark_tree.size(1), min_dspark_cols)
      << "dspark_tree must have at least " << min_dspark_cols << " columns.";
  const int64_t query_width = num_spec_tokens + 1;
  check_musa_tensor(out_draft_tokens,
                    dev,
                    torch::kInt64,
                    /*require_contiguous=*/true,
                    "out_draft_tokens");
  CHECK(out_draft_tokens.dim() == 2 && out_draft_tokens.size(0) == batch_size &&
        out_draft_tokens.size(1) == num_spec_tokens)
      << "out_draft_tokens must have shape [B, num_spec_tokens].";
  check_verify_positions_tensor(
      positions_inout, dev, batch_size * query_width, "positions_inout");
  check_optional_typed(suffix_tokens,
                       dev,
                       torch::kInt64,
                       /*require_contiguous=*/true,
                       "suffix_tokens");
  if (suffix_tokens.has_value() && suffix_tokens->defined() &&
      suffix_tokens->numel() > 0) {
    CHECK(suffix_tokens->dim() == 2 && suffix_tokens->size(0) == batch_size &&
          suffix_tokens->size(1) >= 1)
        << "suffix_tokens must have shape [B, >= 1].";
  }
  check_optional_typed(suffix_mode,
                       dev,
                       torch::kInt32,
                       /*require_contiguous=*/true,
                       "suffix_mode");
  if (suffix_mode.has_value() && suffix_mode->defined() &&
      suffix_mode->numel() > 0) {
    CHECK(suffix_mode->dim() == 1 && suffix_mode->size(0) == batch_size)
        << "suffix_mode must have shape [B].";
  }
  const torch::Tensor empty;
  deepseek_v41_dspark_assemble_tree_step(dspark_tree,
                                         suffix_tokens.value_or(empty),
                                         suffix_mode.value_or(empty),
                                         out_draft_tokens,
                                         positions_inout,
                                         num_spec_tokens,
                                         always_tree);
}

void ds_v41_tree_2b_greedy_verify(
    const torch::Tensor& draft_tokens,
    const torch::Tensor& target_tokens,
    const torch::Tensor& positions,
    const torch::Tensor& out_tokens,
    const torch::Tensor& out_branch_wins,
    const std::optional<torch::Tensor>& embeddings_inout,
    const std::optional<torch::Tensor>& out_target_rows) {
  CHECK(draft_tokens.defined() && draft_tokens.dim() == 2)
      << "draft_tokens must be a defined 2-D tensor.";
  CHECK(target_tokens.defined() && target_tokens.dim() == 2)
      << "target_tokens must be a defined 2-D tensor.";
  const torch::Device dev = draft_tokens.device();
  const int64_t batch_size = draft_tokens.size(0);
  const int64_t num_spec = draft_tokens.size(1);
  const int64_t query_width = target_tokens.size(1);
  CHECK_GE(num_spec, 2) << "tree_2b_greedy_verify requires K >= 2.";
  CHECK_EQ(target_tokens.size(0), batch_size);
  CHECK_EQ(query_width, num_spec + 1);
  check_musa_tensor(draft_tokens,
                    dev,
                    torch::kInt64,
                    /*require_contiguous=*/true,
                    "draft_tokens");
  check_musa_tensor(target_tokens,
                    dev,
                    torch::kInt64,
                    /*require_contiguous=*/true,
                    "target_tokens");
  check_verify_positions_tensor(
      positions, dev, batch_size * query_width, "positions");
  check_musa_tensor(out_tokens,
                    dev,
                    torch::kInt64,
                    /*require_contiguous=*/true,
                    "out_tokens");
  CHECK_GE(out_tokens.numel(), batch_size * query_width);
  check_musa_tensor(out_branch_wins,
                    dev,
                    torch::kInt64,
                    /*require_contiguous=*/true,
                    "out_branch_wins");
  CHECK_GE(out_branch_wins.numel(), batch_size);
  if (embeddings_inout.has_value() && embeddings_inout->defined() &&
      embeddings_inout->numel() > 0) {
    CHECK_EQ(embeddings_inout->device().type(), torch::kPrivateUse1);
    CHECK_EQ(embeddings_inout->device(), dev);
    CHECK(embeddings_inout->is_contiguous());
  }
  check_optional_typed(out_target_rows,
                       dev,
                       torch::kInt64,
                       /*require_contiguous=*/true,
                       "out_target_rows");
  const torch::Tensor empty;
  deepseek_v4_tree_2b_greedy_verify_tokens(draft_tokens,
                                           target_tokens,
                                           positions,
                                           out_tokens,
                                           out_branch_wins,
                                           embeddings_inout.value_or(empty),
                                           out_target_rows.value_or(empty));
}

torch::Tensor ds_v41_sparse_rejection_verify(
    const torch::Tensor& draft_tokens,
    const torch::Tensor& sparse_ids,
    const torch::Tensor& sparse_probs,
    const torch::Tensor& bonus_tokens,
    const torch::Tensor& do_sample,
    const torch::Tensor& u_acc,
    const torch::Tensor& u_rec,
    const std::optional<torch::Tensor>& draft_sparse_ids,
    const std::optional<torch::Tensor>& draft_sparse_probs) {
  CHECK(draft_tokens.defined() && draft_tokens.dim() == 2);
  CHECK(sparse_ids.defined() && sparse_ids.dim() == 3);
  CHECK(sparse_probs.defined() && sparse_probs.dim() == 3);
  const torch::Device dev = sparse_ids.device();
  const int64_t num_spec = draft_tokens.size(1);
  CHECK_GE(num_spec, 1);
  check_sparse_verify_shapes(
      draft_tokens, sparse_ids, sparse_probs, num_spec + 1);
  check_musa_tensor(draft_tokens,
                    dev,
                    torch::kInt64,
                    /*require_contiguous=*/false,
                    "draft_tokens");
  check_musa_tensor(sparse_ids,
                    dev,
                    torch::kInt32,
                    /*require_contiguous=*/false,
                    "sparse_ids");
  check_musa_tensor(sparse_probs,
                    dev,
                    torch::kFloat32,
                    /*require_contiguous=*/false,
                    "sparse_probs");
  check_musa_tensor(bonus_tokens,
                    dev,
                    torch::kInt64,
                    /*require_contiguous=*/false,
                    "bonus_tokens");
  check_musa_tensor(
      do_sample, dev, torch::kBool, /*require_contiguous=*/false, "do_sample");
  check_musa_tensor(
      u_acc, dev, torch::kFloat32, /*require_contiguous=*/false, "u_acc");
  check_musa_tensor(
      u_rec, dev, torch::kFloat32, /*require_contiguous=*/false, "u_rec");
  check_optional_typed(draft_sparse_ids,
                       dev,
                       torch::kInt32,
                       /*require_contiguous=*/false,
                       "draft_sparse_ids");
  check_optional_typed(draft_sparse_probs,
                       dev,
                       torch::kFloat32,
                       /*require_contiguous=*/false,
                       "draft_sparse_probs");
  const torch::Tensor empty;
  return deepseek_v41_sparse_rejection_verify(
      draft_tokens,
      sparse_ids,
      sparse_probs,
      bonus_tokens,
      do_sample,
      u_acc,
      u_rec,
      draft_sparse_ids.value_or(empty),
      draft_sparse_probs.value_or(empty));
}

torch::Tensor ds_v41_sparse_tree_2b_rejection_verify(
    const torch::Tensor& draft_tokens,
    const torch::Tensor& sparse_ids,
    const torch::Tensor& sparse_probs,
    const torch::Tensor& positions,
    const std::optional<torch::Tensor>& do_sample,
    const std::optional<torch::Tensor>& u_acc,
    const std::optional<torch::Tensor>& u_rec,
    torch::Tensor out_branch_wins,
    torch::Tensor embeddings_inout,
    int64_t tree_2l_override,
    int64_t rng_seed) {
  CHECK(draft_tokens.defined() && draft_tokens.dim() == 2);
  CHECK(sparse_ids.defined() && sparse_ids.dim() == 3);
  CHECK(sparse_probs.defined() && sparse_probs.dim() == 3);
  const torch::Device dev = sparse_ids.device();
  const int64_t batch_size = draft_tokens.size(0);
  const int64_t num_spec = draft_tokens.size(1);
  const int64_t query_width = sparse_ids.size(1);
  CHECK_GE(num_spec, 2);
  check_sparse_verify_shapes(
      draft_tokens, sparse_ids, sparse_probs, num_spec + 1);
  check_musa_tensor(draft_tokens,
                    dev,
                    torch::kInt64,
                    /*require_contiguous=*/false,
                    "draft_tokens");
  check_musa_tensor(sparse_ids,
                    dev,
                    torch::kInt32,
                    /*require_contiguous=*/false,
                    "sparse_ids");
  check_musa_tensor(sparse_probs,
                    dev,
                    torch::kFloat32,
                    /*require_contiguous=*/false,
                    "sparse_probs");
  check_verify_positions_tensor(
      positions, dev, batch_size * query_width, "positions");
  check_optional_typed(
      do_sample, dev, torch::kBool, /*require_contiguous=*/false, "do_sample");
  check_optional_typed(
      u_acc, dev, torch::kFloat32, /*require_contiguous=*/false, "u_acc");
  check_optional_typed(
      u_rec, dev, torch::kFloat32, /*require_contiguous=*/false, "u_rec");
  check_musa_tensor(out_branch_wins,
                    dev,
                    torch::kInt64,
                    /*require_contiguous=*/true,
                    "out_branch_wins");
  CHECK_EQ(out_branch_wins.numel(), batch_size);
  if (embeddings_inout.defined() && embeddings_inout.numel() > 0) {
    CHECK_EQ(embeddings_inout.device().type(), torch::kPrivateUse1);
    CHECK_EQ(embeddings_inout.device(), dev);
    CHECK(embeddings_inout.is_contiguous());
  }
  const torch::Tensor empty;
  return deepseek_v41_sparse_tree_2b_rejection_verify(
      draft_tokens,
      sparse_ids,
      sparse_probs,
      positions,
      do_sample.value_or(empty),
      u_acc.value_or(empty),
      u_rec.value_or(empty),
      out_branch_wins,
      embeddings_inout,
      checked_i32(tree_2l_override, "tree_2l_override"),
      static_cast<uint64_t>(rng_seed));
}

void ds_v41_local_topk_temp_bf16_out(
    torch::Tensor local_logits,
    int64_t vocab_offset,
    int64_t k_out,
    const std::optional<torch::Tensor>& temperatures,
    torch::Tensor packed_out) {
  CHECK(local_logits.defined() && local_logits.dim() == 2);
  const torch::Device dev = local_logits.device();
  check_musa_tensor(local_logits,
                    dev,
                    torch::kBFloat16,
                    /*require_contiguous=*/true,
                    "local_logits");
  check_musa_tensor(packed_out,
                    dev,
                    torch::kInt32,
                    /*require_contiguous=*/true,
                    "packed_out");
  check_optional_float_or_bf16(
      temperatures, dev, /*require_contiguous=*/true, "temperatures");
  CHECK_GE(k_out, 1);
  CHECK_LE(k_out, 256);
  CHECK_GE(packed_out.numel(), local_logits.size(0) * k_out * 2);
  const torch::Tensor empty;
  deepseek_v41_local_topk_temp_bf16_out(local_logits,
                                        vocab_offset,
                                        k_out,
                                        temperatures.value_or(empty),
                                        packed_out);
}

void ds_v41_penalty_table_init_slots(
    torch::Tensor penalty_table,
    const torch::Tensor& slot_ids,
    const torch::Tensor& init_mask,
    const std::optional<torch::Tensor>& unique_token_ids,
    const std::optional<torch::Tensor>& unique_token_counts,
    const std::optional<torch::Tensor>& unique_token_ids_lens,
    int64_t batch_size,
    int64_t vocab_offset) {
  CHECK(penalty_table.defined() && penalty_table.dim() == 2);
  const torch::Device dev = penalty_table.device();
  check_musa_tensor(penalty_table,
                    dev,
                    torch::kInt16,
                    /*require_contiguous=*/true,
                    "penalty_table");
  check_musa_tensor(
      slot_ids, dev, torch::kInt32, /*require_contiguous=*/true, "slot_ids");
  check_musa_tensor(
      init_mask, dev, torch::kUInt8, /*require_contiguous=*/true, "init_mask");
  check_optional_typed(unique_token_ids,
                       dev,
                       torch::kInt64,
                       /*require_contiguous=*/true,
                       "unique_token_ids");
  check_optional_typed(unique_token_counts,
                       dev,
                       torch::kInt32,
                       /*require_contiguous=*/true,
                       "unique_token_counts");
  check_optional_typed(unique_token_ids_lens,
                       dev,
                       torch::kInt32,
                       /*require_contiguous=*/true,
                       "unique_token_ids_lens");
  const torch::Tensor empty;
  deepseek_v41_penalty_table_init_slots(penalty_table,
                                        slot_ids,
                                        init_mask,
                                        unique_token_ids.value_or(empty),
                                        unique_token_counts.value_or(empty),
                                        unique_token_ids_lens.value_or(empty),
                                        batch_size,
                                        vocab_offset);
}

void ds_v41_local_penalty_topk_table_bf16_out(
    torch::Tensor local_logits,
    int64_t vocab_offset,
    int64_t k_out,
    const torch::Tensor& penalty_table,
    const torch::Tensor& slot_ids,
    const std::optional<torch::Tensor>& freq_penalties,
    const std::optional<torch::Tensor>& pres_penalties,
    const std::optional<torch::Tensor>& rep_penalties,
    const std::optional<torch::Tensor>& temperatures,
    int64_t batch_size,
    int64_t query_width,
    torch::Tensor packed_out) {
  CHECK(local_logits.defined() && local_logits.dim() == 2);
  const torch::Device dev = local_logits.device();
  check_musa_tensor(local_logits,
                    dev,
                    torch::kBFloat16,
                    /*require_contiguous=*/true,
                    "local_logits");
  check_musa_tensor(penalty_table,
                    dev,
                    torch::kInt16,
                    /*require_contiguous=*/true,
                    "penalty_table");
  check_musa_tensor(
      slot_ids, dev, torch::kInt32, /*require_contiguous=*/true, "slot_ids");
  check_musa_tensor(packed_out,
                    dev,
                    torch::kInt32,
                    /*require_contiguous=*/true,
                    "packed_out");
  check_optional_typed(freq_penalties,
                       dev,
                       torch::kFloat32,
                       /*require_contiguous=*/true,
                       "freq_penalties");
  check_optional_typed(pres_penalties,
                       dev,
                       torch::kFloat32,
                       /*require_contiguous=*/true,
                       "pres_penalties");
  check_optional_typed(rep_penalties,
                       dev,
                       torch::kFloat32,
                       /*require_contiguous=*/true,
                       "rep_penalties");
  check_optional_float_or_bf16(
      temperatures, dev, /*require_contiguous=*/true, "temperatures");
  const torch::Tensor empty;
  deepseek_v41_local_penalty_topk_table_bf16_out(local_logits,
                                                 vocab_offset,
                                                 k_out,
                                                 penalty_table,
                                                 slot_ids,
                                                 freq_penalties.value_or(empty),
                                                 pres_penalties.value_or(empty),
                                                 rep_penalties.value_or(empty),
                                                 temperatures.value_or(empty),
                                                 batch_size,
                                                 query_width,
                                                 packed_out);
}

void ds_v41_penalty_table_update_accepted(torch::Tensor penalty_table,
                                          const torch::Tensor& slot_ids,
                                          const torch::Tensor& next_tokens_2d,
                                          int64_t batch_size,
                                          int64_t query_width,
                                          int64_t vocab_offset) {
  CHECK(penalty_table.defined() && penalty_table.dim() == 2);
  const torch::Device dev = penalty_table.device();
  check_musa_tensor(penalty_table,
                    dev,
                    torch::kInt16,
                    /*require_contiguous=*/true,
                    "penalty_table");
  check_musa_tensor(
      slot_ids, dev, torch::kInt32, /*require_contiguous=*/true, "slot_ids");
  check_musa_tensor(next_tokens_2d,
                    dev,
                    torch::kInt64,
                    /*require_contiguous=*/true,
                    "next_tokens_2d");
  deepseek_v41_penalty_table_update_accepted(penalty_table,
                                             slot_ids,
                                             next_tokens_2d,
                                             batch_size,
                                             query_width,
                                             vocab_offset);
}

void ds_v41_sample_verify_pack_params(
    const std::optional<torch::Tensor>& top_k_b,
    const std::optional<torch::Tensor>& top_p_b,
    const std::optional<torch::Tensor>& temps_b,
    const std::optional<torch::Tensor>& do_sample_b,
    const std::optional<torch::Tensor>& freq_b,
    const std::optional<torch::Tensor>& pres_b,
    const std::optional<torch::Tensor>& rep_b,
    const std::optional<torch::Tensor>& slot_b,
    int64_t batch_size,
    int64_t query_width,
    int64_t k_pad,
    int64_t pen_max_slots,
    int64_t seed_lo,
    int64_t seed_hi,
    int64_t step_lo,
    int64_t step_hi,
    int64_t is_tree_2l,
    torch::Tensor out_top_k,
    torch::Tensor out_top_p,
    torch::Tensor out_temps,
    torch::Tensor out_rng_meta,
    torch::Tensor out_ds_m,
    torch::Tensor out_ds_b,
    torch::Tensor out_freq_b,
    torch::Tensor out_pres_b,
    torch::Tensor out_rep_b,
    torch::Tensor out_slot_b) {
  CHECK_GE(batch_size, 1);
  CHECK_GE(query_width, 1);
  const int64_t total_rows = batch_size * query_width;
  CHECK(out_top_k.defined());
  const torch::Device dev = out_top_k.device();
  check_musa_tensor(
      out_top_k, dev, torch::kInt64, /*require_contiguous=*/true, "out_top_k");
  check_musa_tensor(out_top_p,
                    dev,
                    torch::kFloat32,
                    /*require_contiguous=*/true,
                    "out_top_p");
  check_musa_tensor(out_temps,
                    dev,
                    torch::kFloat32,
                    /*require_contiguous=*/true,
                    "out_temps");
  check_musa_tensor(out_rng_meta,
                    dev,
                    torch::kInt32,
                    /*require_contiguous=*/true,
                    "out_rng_meta");
  check_musa_tensor(
      out_ds_m, dev, torch::kBool, /*require_contiguous=*/true, "out_ds_m");
  check_musa_tensor(
      out_ds_b, dev, torch::kBool, /*require_contiguous=*/true, "out_ds_b");
  check_musa_tensor(out_freq_b,
                    dev,
                    torch::kFloat32,
                    /*require_contiguous=*/true,
                    "out_freq_b");
  check_musa_tensor(out_pres_b,
                    dev,
                    torch::kFloat32,
                    /*require_contiguous=*/true,
                    "out_pres_b");
  check_musa_tensor(out_rep_b,
                    dev,
                    torch::kFloat32,
                    /*require_contiguous=*/true,
                    "out_rep_b");
  check_musa_tensor(out_slot_b,
                    dev,
                    torch::kInt32,
                    /*require_contiguous=*/true,
                    "out_slot_b");
  CHECK_GE(out_top_k.numel(), total_rows);
  CHECK_GE(out_top_p.numel(), total_rows);
  CHECK_GE(out_temps.numel(), total_rows);
  CHECK_GE(out_ds_m.numel(), total_rows);
  CHECK_GE(out_rng_meta.numel(), 8);
  CHECK_GE(out_ds_b.numel(), batch_size);
  CHECK_GE(out_freq_b.numel(), batch_size);
  CHECK_GE(out_pres_b.numel(), batch_size);
  CHECK_GE(out_rep_b.numel(), batch_size);
  CHECK_GE(out_slot_b.numel(), batch_size);
  if (top_k_b.has_value() && top_k_b->defined() && top_k_b->numel() > 0) {
    CHECK_EQ(top_k_b->device().type(), torch::kPrivateUse1)
        << "top_k_b must reside on a MUSA device.";
    CHECK_EQ(top_k_b->device(), dev)
        << "top_k_b must reside on the same MUSA device.";
    CHECK(top_k_b->scalar_type() == torch::kInt32 ||
          top_k_b->scalar_type() == torch::kInt64)
        << "top_k_b must be int32 or int64.";
  }
  check_optional_float_or_bf16(
      top_p_b, dev, /*require_contiguous=*/false, "top_p_b");
  check_optional_float_or_bf16(
      temps_b, dev, /*require_contiguous=*/false, "temps_b");
  check_optional_float_or_bf16(
      freq_b, dev, /*require_contiguous=*/false, "freq_b");
  check_optional_float_or_bf16(
      pres_b, dev, /*require_contiguous=*/false, "pres_b");
  check_optional_float_or_bf16(
      rep_b, dev, /*require_contiguous=*/false, "rep_b");
  check_optional_typed(do_sample_b,
                       dev,
                       torch::kBool,
                       /*require_contiguous=*/false,
                       "do_sample_b");
  check_optional_typed(
      slot_b, dev, torch::kInt32, /*require_contiguous=*/false, "slot_b");
  const uint32_t seed_lo_u32 = checked_u32(seed_lo, "seed_lo");
  const uint32_t seed_hi_u32 = checked_u32(seed_hi, "seed_hi");
  const uint32_t step_lo_u32 = checked_u32(step_lo, "step_lo");
  const uint32_t step_hi_u32 = checked_u32(step_hi, "step_hi");
  const int32_t is_tree_2l_i32 = checked_i32(is_tree_2l, "is_tree_2l");
  const torch::Tensor empty;
  deepseek_v41_sample_verify_pack_params(top_k_b.value_or(empty),
                                         top_p_b.value_or(empty),
                                         temps_b.value_or(empty),
                                         do_sample_b.value_or(empty),
                                         freq_b.value_or(empty),
                                         pres_b.value_or(empty),
                                         rep_b.value_or(empty),
                                         slot_b.value_or(empty),
                                         batch_size,
                                         query_width,
                                         k_pad,
                                         pen_max_slots,
                                         seed_lo_u32,
                                         seed_hi_u32,
                                         step_lo_u32,
                                         step_hi_u32,
                                         is_tree_2l_i32,
                                         out_top_k,
                                         out_top_p,
                                         out_temps,
                                         out_rng_meta,
                                         out_ds_m,
                                         out_ds_b,
                                         out_freq_b,
                                         out_pres_b,
                                         out_rep_b,
                                         out_slot_b);
}

void ds_v41_merge_topk_topp_sample_philox_out(const torch::Tensor& gathered,
                                              const torch::Tensor& top_k,
                                              const torch::Tensor& top_p,
                                              const torch::Tensor& do_sample,
                                              const torch::Tensor& rng_meta,
                                              torch::Tensor out_next_tokens,
                                              torch::Tensor out_sparse_ids,
                                              torch::Tensor out_sparse_probs) {
  CHECK(gathered.defined() && gathered.dim() == 4);
  const torch::Device dev = gathered.device();
  const int64_t rows = gathered.size(1);
  const int64_t k_in = gathered.size(2);
  check_musa_tensor(
      gathered, dev, torch::kInt32, /*require_contiguous=*/true, "gathered");
  check_musa_tensor(
      rng_meta, dev, torch::kInt32, /*require_contiguous=*/true, "rng_meta");
  CHECK_GE(rng_meta.numel(), 5);
  check_musa_tensor(out_next_tokens,
                    dev,
                    torch::kInt64,
                    /*require_contiguous=*/true,
                    "out_next_tokens");
  check_musa_tensor(out_sparse_ids,
                    dev,
                    torch::kInt32,
                    /*require_contiguous=*/true,
                    "out_sparse_ids");
  check_musa_tensor(out_sparse_probs,
                    dev,
                    torch::kFloat32,
                    /*require_contiguous=*/true,
                    "out_sparse_probs");
  if (top_k.defined() && top_k.numel() > 0) {
    check_musa_tensor(
        top_k, dev, torch::kInt64, /*require_contiguous=*/true, "top_k");
  }
  if (do_sample.defined() && do_sample.numel() > 0) {
    check_musa_tensor(
        do_sample, dev, torch::kBool, /*require_contiguous=*/true, "do_sample");
  }
  if (top_p.defined() && top_p.numel() > 0) {
    CHECK_EQ(top_p.device().type(), torch::kPrivateUse1);
    CHECK_EQ(top_p.device(), dev);
    CHECK(top_p.scalar_type() == torch::kFloat32 ||
          top_p.scalar_type() == torch::kBFloat16);
    CHECK(top_p.is_contiguous()) << "top_p must be contiguous.";
  }
  CHECK_GE(out_next_tokens.numel(), rows);
  CHECK_GE(out_sparse_ids.numel(), rows * k_in);
  CHECK_GE(out_sparse_probs.numel(), rows * k_in);
  deepseek_v41_merge_topk_topp_sample_philox_out(gathered,
                                                 top_k,
                                                 top_p,
                                                 do_sample,
                                                 rng_meta,
                                                 out_next_tokens,
                                                 out_sparse_ids,
                                                 out_sparse_probs);
}

void ds_v41_sparse_tree_2b_rejection_verify_philox_out(
    const torch::Tensor& draft_tokens,
    const torch::Tensor& sparse_ids,
    const torch::Tensor& sparse_probs,
    const torch::Tensor& positions,
    const torch::Tensor& do_sample,
    const torch::Tensor& rng_meta,
    torch::Tensor out_next_tokens,
    torch::Tensor out_branch_wins) {
  CHECK(draft_tokens.defined() && draft_tokens.dim() == 2);
  CHECK(sparse_ids.defined() && sparse_ids.dim() == 3);
  CHECK(sparse_probs.defined() && sparse_probs.dim() == 3);
  const torch::Device dev = sparse_ids.device();
  const int64_t batch_size = draft_tokens.size(0);
  const int64_t num_spec = draft_tokens.size(1);
  const int64_t query_width = sparse_ids.size(1);
  CHECK_GE(num_spec, 2);
  check_sparse_verify_shapes(
      draft_tokens, sparse_ids, sparse_probs, num_spec + 1);
  check_musa_tensor(draft_tokens,
                    dev,
                    torch::kInt64,
                    /*require_contiguous=*/true,
                    "draft_tokens");
  check_musa_tensor(sparse_ids,
                    dev,
                    torch::kInt32,
                    /*require_contiguous=*/true,
                    "sparse_ids");
  check_musa_tensor(sparse_probs,
                    dev,
                    torch::kFloat32,
                    /*require_contiguous=*/true,
                    "sparse_probs");
  check_verify_positions_tensor(
      positions, dev, batch_size * query_width, "positions");
  if (do_sample.defined() && do_sample.numel() > 0) {
    check_musa_tensor(
        do_sample, dev, torch::kBool, /*require_contiguous=*/true, "do_sample");
  }
  check_musa_tensor(
      rng_meta, dev, torch::kInt32, /*require_contiguous=*/true, "rng_meta");
  CHECK_GE(rng_meta.numel(), 5);
  check_musa_tensor(out_next_tokens,
                    dev,
                    torch::kInt64,
                    /*require_contiguous=*/true,
                    "out_next_tokens");
  check_musa_tensor(out_branch_wins,
                    dev,
                    torch::kInt64,
                    /*require_contiguous=*/true,
                    "out_branch_wins");
  CHECK_GE(out_next_tokens.numel(), batch_size * query_width);
  CHECK_GE(out_branch_wins.numel(), batch_size);
  deepseek_v41_sparse_tree_2b_rejection_verify_philox_out(draft_tokens,
                                                          sparse_ids,
                                                          sparse_probs,
                                                          positions,
                                                          do_sample,
                                                          rng_meta,
                                                          out_next_tokens,
                                                          out_branch_wins);
}

void ds_v41_apply_tree_2b_emb_copy(torch::Tensor embeddings_inout,
                                   const torch::Tensor& branch_wins,
                                   int64_t query_width) {
  if (!embeddings_inout.defined() || !branch_wins.defined()) {
    return;
  }
  CHECK_EQ(embeddings_inout.device().type(), torch::kPrivateUse1);
  CHECK_EQ(branch_wins.device(), embeddings_inout.device());
  CHECK_EQ(embeddings_inout.dim(), 3);
  CHECK(embeddings_inout.is_contiguous());
  CHECK_EQ(branch_wins.scalar_type(), torch::kInt64);
  CHECK_GE(branch_wins.numel(), embeddings_inout.size(0));
  deepseek_v41_apply_tree_2b_emb_copy(
      embeddings_inout, branch_wins, checked_i32(query_width, "query_width"));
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
               &deepseek_v41_local_argmax_pack_bf16);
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
  registry.def("deepseek_v41_vit_bhsd_to_shd", &deepseek_v41_vit_bhsd_to_shd);
  registry.def("deepseek_v41_vit_qkv_rope_split",
               &deepseek_v41_vit_qkv_rope_split);
  registry.def("deepseek_v41_vit_rmsnorm", &deepseek_v41_vit_rmsnorm);
  registry.def("deepseek_v41_vit_add_bias_rmsnorm_inplace",
               &ds_v41_vit_add_bias_rmsnorm_inplace);
  registry.def("deepseek_v41_mk_vit_add_rmsnorm_inplace",
               &ds_v41_mk_vit_add_rmsnorm_inplace);
  registry.def("deepseek_v41_vit_swiglu", &deepseek_v41_vit_swiglu);
  registry.def("deepseek_v41_w4a8_combine", &deepseek_v41_w4a8_combine);
  registry.def("deepseek_v41_w4a8_masked_gemm", &ds_v41_w4a8_masked_gemm);
  registry.def("deepseek_v41_w4a8_prewarm_zero_ids",
               &ds_v41_w4a8_prewarm_zero_ids);
  registry.def("deepseek_v41_w4a8_forward_raw_ragged_decode",
               &deepseek_v41_w4a8_forward_raw_ragged_decode);
  registry.def("deepseek_v41_fp4_per_token_quant_fp8",
               &ds_v41_fp4_per_token_quant_fp8);
  registry.def("deepseek_v41_fp4_pack_gather_fp8",
               &deepseek_v41_fp4_pack_gather_fp8);
  registry.def("deepseek_v41_fp4_pack_gather_fp8_gate_u8",
               &deepseek_v41_fp4_pack_gather_fp8_gate_u8);
  registry.def("deepseek_v41_fp4_unpack_gate_from_packed_u8",
               &ds_v41_fp4_unpack_gate_from_packed_u8);
  registry.def("deepseek_v41_fp4_dispatch", &deepseek_v41_fp4_dispatch);
  registry.def("deepseek_v41_fp4_swiglu_quant_masked",
               &ds_v41_fp4_swiglu_quant_masked);
  registry.def("deepseek_v41_fp4_v2_masked_gu_swiglu",
               &deepseek_v41_fp4_v2_masked_gu_swiglu);
  registry.def("deepseek_v41_fp4_v2_masked_dn",
               &deepseek_v41_fp4_v2_masked_dn);
  registry.def("deepseek_v41_fp4_v2_warmup", &ds_v41_fp4_v2_warmup);
  registry.def("deepseek_v41_fp4_v2_available",
               &deepseek_v41_fp4_v2_available);
  registry.def("deepseek_v41_fp4_masked_gemm", &ds_v41_fp4_masked_gemm);
  registry.def("deepseek_v41_fp4_ragged_gemm", &deepseek_v41_fp4_ragged_gemm);
  registry.def("deepseek_v41_fp4_forward_raw_decode",
               &deepseek_v41_fp4_forward_raw_decode);
  registry.def("deepseek_v41_fp4_forward_prefill_auto",
               &deepseek_v41_fp4_forward_prefill_auto);
  registry.def("deepseek_v41_mk_bf16_to_rowwise_fp8_pad16",
               &v13_mk_bf16_to_rowwise_fp8_pad16);
  registry.def("deepseek_v41_mk_swiglu_rowwise_fp8_pad16",
               &v13_mk_swiglu_rowwise_fp8_pad16);
  registry.def("deepseek_v41_mk_out_rope_transpose_bf16_pad16",
               &v13_mk_out_rope_transpose_bf16_pad16);
  registry.def("deepseek_v41_mk_grouped_transpose_rowwise_fp8_pad16",
               &v13_mk_grouped_transpose_rowwise_fp8_pad16);
  registry.def("deepseek_v41_mk_u8_to_bf16_norm_lut",
               &deepseek_v41_u8_to_bf16_norm_lut);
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
  registry.def(
      "deepseek_v41_dspark_assemble_tree_step("
      "Tensor dspark_tree, Tensor? suffix_tokens, Tensor? suffix_mode, "
      "Tensor(a!) out_draft_tokens, Tensor(b!) positions_inout, "
      "int num_spec_tokens, bool always_tree) -> ()");
  registry.def(
      "deepseek_v41_tree_2b_greedy_verify("
      "Tensor draft_tokens, Tensor target_tokens, Tensor positions, "
      "Tensor(a!) out_tokens, Tensor(b!) out_branch_wins, "
      "Tensor(c!)? embeddings_inout=None, Tensor(d!)? out_target_rows=None) -> "
      "()");
  registry.def(
      "deepseek_v41_sparse_rejection_verify("
      "Tensor draft_tokens, Tensor sparse_ids, Tensor sparse_probs, "
      "Tensor bonus_tokens, Tensor do_sample, Tensor u_acc, Tensor u_rec, "
      "Tensor? draft_sparse_ids=None, Tensor? draft_sparse_probs=None) -> "
      "Tensor");
  registry.def(
      "deepseek_v41_sparse_tree_2b_rejection_verify("
      "Tensor draft_tokens, Tensor sparse_ids, Tensor sparse_probs, "
      "Tensor positions, Tensor? do_sample, Tensor? u_acc, Tensor? u_rec, "
      "Tensor(a!) out_branch_wins, Tensor(b!) embeddings_inout, "
      "int tree_2l_override=-1, int rng_seed=0) -> Tensor");
  registry.def(
      "deepseek_v41_local_topk_temp_bf16_out("
      "Tensor(a!) local_logits, int vocab_offset, int k_out, "
      "Tensor? temperatures, Tensor(b!) packed_out) -> ()");
  registry.def(
      "deepseek_v41_penalty_table_init_slots("
      "Tensor(a!) penalty_table, Tensor slot_ids, Tensor init_mask, "
      "Tensor? unique_token_ids, Tensor? unique_token_counts, "
      "Tensor? unique_token_ids_lens, int batch_size, int vocab_offset) -> ()");
  registry.def(
      "deepseek_v41_local_penalty_topk_table_bf16_out("
      "Tensor(a!) local_logits, int vocab_offset, int k_out, "
      "Tensor penalty_table, Tensor slot_ids, Tensor? freq_penalties, "
      "Tensor? pres_penalties, Tensor? rep_penalties, Tensor? temperatures, "
      "int batch_size, int query_width, Tensor(b!) packed_out) -> ()");
  registry.def(
      "deepseek_v41_penalty_table_update_accepted("
      "Tensor(a!) penalty_table, Tensor slot_ids, Tensor next_tokens_2d, "
      "int batch_size, int query_width, int vocab_offset) -> ()");
  registry.def(
      "deepseek_v41_sample_verify_pack_params("
      "Tensor? top_k_b, Tensor? top_p_b, Tensor? temps_b, Tensor? do_sample_b, "
      "Tensor? freq_b, Tensor? pres_b, Tensor? rep_b, Tensor? slot_b, "
      "int batch_size, int query_width, int k_pad, int pen_max_slots, "
      "int seed_lo, int seed_hi, int step_lo, int step_hi, int is_tree_2l, "
      "Tensor(a!) out_top_k, Tensor(b!) out_top_p, Tensor(c!) out_temps, "
      "Tensor(d!) out_rng_meta, Tensor(e!) out_ds_m, Tensor(f!) out_ds_b, "
      "Tensor(g!) out_freq_b, Tensor(h!) out_pres_b, Tensor(i!) out_rep_b, "
      "Tensor(j!) out_slot_b) -> ()");
  registry.def(
      "deepseek_v41_merge_topk_topp_sample_philox_out("
      "Tensor gathered, Tensor top_k, Tensor top_p, Tensor do_sample, "
      "Tensor rng_meta, Tensor(a!) out_next_tokens, "
      "Tensor(b!) out_sparse_ids, Tensor(c!) out_sparse_probs) -> ()");
  registry.def(
      "deepseek_v41_sparse_tree_2b_rejection_verify_philox_out("
      "Tensor draft_tokens, Tensor sparse_ids, Tensor sparse_probs, "
      "Tensor positions, Tensor do_sample, Tensor rng_meta, "
      "Tensor(a!) out_next_tokens, Tensor(b!) out_branch_wins) -> ()");
  registry.def(
      "deepseek_v41_apply_tree_2b_emb_copy("
      "Tensor(a!) embeddings_inout, Tensor branch_wins, int query_width) -> "
      "()");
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
  registry.impl("deepseek_v41_dspark_assemble_tree_step",
                TORCH_FN(ds_v41_dspark_assemble_tree_step));
  registry.impl("deepseek_v41_tree_2b_greedy_verify",
                TORCH_FN(ds_v41_tree_2b_greedy_verify));
  registry.impl("deepseek_v41_sparse_rejection_verify",
                TORCH_FN(ds_v41_sparse_rejection_verify));
  registry.impl("deepseek_v41_sparse_tree_2b_rejection_verify",
                TORCH_FN(ds_v41_sparse_tree_2b_rejection_verify));
  registry.impl("deepseek_v41_local_topk_temp_bf16_out",
                TORCH_FN(ds_v41_local_topk_temp_bf16_out));
  registry.impl("deepseek_v41_penalty_table_init_slots",
                TORCH_FN(ds_v41_penalty_table_init_slots));
  registry.impl("deepseek_v41_local_penalty_topk_table_bf16_out",
                TORCH_FN(ds_v41_local_penalty_topk_table_bf16_out));
  registry.impl("deepseek_v41_penalty_table_update_accepted",
                TORCH_FN(ds_v41_penalty_table_update_accepted));
  registry.impl("deepseek_v41_sample_verify_pack_params",
                TORCH_FN(ds_v41_sample_verify_pack_params));
  registry.impl("deepseek_v41_merge_topk_topp_sample_philox_out",
                TORCH_FN(ds_v41_merge_topk_topp_sample_philox_out));
  registry.impl("deepseek_v41_sparse_tree_2b_rejection_verify_philox_out",
                TORCH_FN(ds_v41_sparse_tree_2b_rejection_verify_philox_out));
  registry.impl("deepseek_v41_apply_tree_2b_emb_copy",
                TORCH_FN(ds_v41_apply_tree_2b_emb_copy));
}

}  // namespace xllm::kernel::musa
