/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <torch/library.h>

#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/register/builtin.h"
#include "core/kernels/param.h"

namespace xllm {

namespace {

torch::Tensor fused_qk_norm_rope(torch::Tensor& qkv,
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
                                 int64_t k_head_offset) {
  kernel::musa::fused_qk_norm_rope(qkv,
                                   num_heads_q,
                                   num_heads_k,
                                   num_heads_v,
                                   head_dim,
                                   eps,
                                   q_weight,
                                   k_weight,
                                   cos_sin_cache,
                                   interleaved,
                                   position_ids,
                                   k_head_offset);
  return qkv;
}

torch::Tensor fused_qk_norm_rope_with_cache_op(
    torch::Tensor& qkv,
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
    const torch::Tensor& slot_mapping) {
  kernel::musa::fused_qk_norm_rope_with_cache(qkv,
                                              num_heads_q,
                                              num_heads_kv,
                                              head_dim,
                                              eps,
                                              q_weight,
                                              k_weight,
                                              cos_sin_cache,
                                              interleaved,
                                              position_ids,
                                              k_head_offset,
                                              k_cache,
                                              v_cache,
                                              slot_mapping);
  return qkv;
}

std::tuple<torch::Tensor, torch::Tensor> fused_qk_norm_partial_mrope_op(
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
    bool mrope_interleaved) {
  return kernel::musa::fused_qk_norm_partial_mrope(qkv,
                                                   num_heads_q,
                                                   num_heads_k,
                                                   head_dim,
                                                   rotary_dim,
                                                   eps,
                                                   q_weight,
                                                   k_weight,
                                                   cos_sin_cache,
                                                   positions,
                                                   k_head_offset,
                                                   mrope_section,
                                                   mrope_interleaved);
}

std::tuple<torch::Tensor, torch::Tensor> fused_qk_norm_partial_mrope_fp8_op(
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
    std::optional<torch::Tensor> k_cache,
    std::optional<torch::Tensor> v_cache,
    std::optional<torch::Tensor> slot_mapping) {
  return kernel::musa::fused_qk_norm_partial_mrope_fp8(qkv,
                                                       num_heads_q,
                                                       num_heads_k,
                                                       head_dim,
                                                       rotary_dim,
                                                       eps,
                                                       q_weight,
                                                       k_weight,
                                                       cos_sin_cache,
                                                       positions,
                                                       k_head_offset,
                                                       mrope_section,
                                                       mrope_interleaved,
                                                       std::move(k_cache),
                                                       std::move(v_cache),
                                                       std::move(slot_mapping));
}

std::tuple<torch::Tensor, torch::Tensor> gather_fp8_paged_kv_contiguous_op(
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& page_table,
    const torch::Tensor& seqused_k) {
  auto [k_contig, v_contig] = kernel::musa::gather_fp8_paged_kv_contiguous(
      k_cache, v_cache, page_table, seqused_k);
  return std::make_tuple(std::move(k_contig), std::move(v_contig));
}

torch::Tensor reshape_paged_cache_op(const torch::Tensor& slot_mapping,
                                     const torch::Tensor& keys,
                                     const torch::Tensor& values,
                                     torch::Tensor& key_cache,
                                     torch::Tensor& value_cache) {
  kernel::musa::reshape_paged_cache(
      slot_mapping, keys, values, key_cache, value_cache);
  return key_cache;
}

}  // namespace

void register_attention_schemas(torch::Library& m) {
  m.def(
      "fused_qk_norm_rope(Tensor(a!) qkv, int num_heads_q, int num_heads_k, "
      "int num_heads_v, int head_dim, float eps, Tensor q_weight, Tensor "
      "k_weight, Tensor cos_sin_cache, bool interleaved, Tensor position_ids, "
      "int k_head_offset=0) -> Tensor");
  m.def(
      "fused_qk_norm_rope_with_cache(Tensor(a!) qkv, int num_heads_q, "
      "int num_heads_kv, int head_dim, float eps, Tensor q_weight, Tensor "
      "k_weight, Tensor cos_sin_cache, bool interleaved, Tensor position_ids, "
      "int k_head_offset, Tensor(b!) k_cache, Tensor(c!) v_cache, "
      "Tensor slot_mapping) -> Tensor(a)");
  m.def(
      "fused_qk_norm_partial_mrope(Tensor qkv, int num_heads_q, "
      "int num_heads_k, int head_dim, int rotary_dim, float eps, "
      "Tensor q_weight, Tensor k_weight, Tensor cos_sin_cache, "
      "Tensor positions, int k_head_offset, int[] mrope_section, "
      "bool mrope_interleaved) -> (Tensor, Tensor)");
  m.def(
      "fused_qk_norm_partial_mrope_fp8(Tensor qkv, int num_heads_q, "
      "int num_heads_k, int head_dim, int rotary_dim, float eps, "
      "Tensor q_weight, Tensor k_weight, Tensor cos_sin_cache, "
      "Tensor positions, int k_head_offset, int[] mrope_section, "
      "bool mrope_interleaved, Tensor(a!)? k_cache=None, "
      "Tensor(b!)? v_cache=None, Tensor? slot_mapping=None) -> "
      "(Tensor, Tensor)");
  m.def("query_cast_fp8_e4m3(Tensor query) -> Tensor");
  m.def(
      "gather_fp8_paged_kv_contiguous(Tensor k_cache, Tensor v_cache, "
      "Tensor page_table, Tensor seqused_k) -> (Tensor, Tensor)");
  m.def(
      "fa3_fp8_contig_gqa6_gate_quant(Tensor q, Tensor k_contig, "
      "Tensor v_contig, Tensor cu_seqlens_q, Tensor seqused_k, "
      "int max_seqlen_q, float scale, Tensor gate) -> (Tensor, Tensor)");
  m.def(
      "fused_mul_sigmoid_gate_quant_fp8(Tensor input, Tensor gate) -> "
      "(Tensor, Tensor)");
  m.def(
      "reshape_paged_cache(Tensor slot_mapping, Tensor keys, Tensor values, "
      "Tensor(a!) key_cache, Tensor(b!) value_cache) -> Tensor");
}

void register_attention_musa(torch::Library& m) {
  m.impl("fused_qk_norm_rope", TORCH_FN(xllm::fused_qk_norm_rope));
  m.impl("fused_qk_norm_rope_with_cache",
         TORCH_FN(xllm::fused_qk_norm_rope_with_cache_op));
  m.impl("fused_qk_norm_partial_mrope",
         TORCH_FN(xllm::fused_qk_norm_partial_mrope_op));
  m.impl("fused_qk_norm_partial_mrope_fp8",
         TORCH_FN(xllm::fused_qk_norm_partial_mrope_fp8_op));
  m.impl("query_cast_fp8_e4m3",
         TORCH_FN(xllm::kernel::musa::query_cast_fp8_e4m3));
  m.impl("gather_fp8_paged_kv_contiguous",
         TORCH_FN(xllm::gather_fp8_paged_kv_contiguous_op));
  m.impl("fa3_fp8_contig_gqa6_gate_quant",
         TORCH_FN(xllm::kernel::musa::fa3_fp8_contig_gqa6_gate_quant));
  m.impl("fused_mul_sigmoid_gate_quant_fp8",
         TORCH_FN(xllm::kernel::musa::fused_mul_sigmoid_gate_quant_fp8));
  m.impl("reshape_paged_cache", TORCH_FN(xllm::reshape_paged_cache_op));
}

}  // namespace xllm
