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

#include "core/kernels/musa/register/qwen4.h"

#include <torch/library.h>

#include "core/kernels/musa/musa_aot_config.h"
#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
namespace {

void qwen4_qsa_prefill(const torch::Tensor& query,
                       const torch::Tensor& key,
                       const torch::Tensor& value,
                       const torch::Tensor& indices,
                       torch::Tensor& output) {
  CHECK_EQ(query.dim(), 3);
  CHECK_EQ(key.dim(), 3);
  CHECK_EQ(indices.dim(), 2);
  CHECK_EQ(query.size(1), 16);
  CHECK_EQ(key.size(1), 2);
  CHECK_EQ(query.size(2), 256);
  CHECK_EQ(key.size(2), query.size(2));
  CHECK_EQ(indices.size(0), query.size(0));
  CHECK_EQ(value.sizes(), key.sizes());
  CHECK_EQ(output.sizes(), query.sizes());
  CHECK(query.scalar_type() == torch::kBFloat16 &&
        key.scalar_type() == torch::kBFloat16 &&
        value.scalar_type() == torch::kBFloat16 &&
        output.scalar_type() == torch::kBFloat16 &&
        indices.scalar_type() == torch::kInt32);
  CHECK(query.is_contiguous() && key.is_contiguous() && value.is_contiguous() &&
        indices.is_contiguous() && output.is_contiguous());
  CHECK(query.device() == key.device() && query.device() == value.device() &&
        query.device() == indices.device() &&
        query.device() == output.device());
  const TvmffiStreamGuard guard(query.device());
  auto run = get_function(aot::kQwen4QsaPrefillUri, "main");
  run(to_ffi_tensor_view(query),
      to_ffi_tensor_view(key),
      to_ffi_tensor_view(value),
      to_ffi_tensor_view(indices),
      to_ffi_tensor_view(output));
}

}  // namespace

void register_qwen4_def(torch::Library& registry) {
  registry.def(
      "qwen4_moe_gemv(Tensor input, Tensor ids, Tensor weights, Tensor "
      "gate_up, Tensor? gate_up_scale, Tensor down, Tensor? down_scale) -> "
      "Tensor");
  registry.def(
      "qwen4_moe_decode_fused(Tensor input, Tensor router_logits, Tensor "
      "gate_up, Tensor? gate_up_scale, Tensor down, Tensor? down_scale, "
      "Tensor? shared_activated=None, Tensor? shared_down_weight=None, "
      "Tensor? shared_gate_logits=None) -> Tensor");
  registry.def(
      "qwen4_store_qsa_keys(Tensor(a!) cache, Tensor raw, Tensor slots, Tensor "
      "lengths, "
      "Tensor boundaries, Tensor gamma, Tensor rotary, float eps, bool "
      "finalize_only) -> ()");
  registry.def(
      "qwen4_qsa_candidates(Tensor query, Tensor cache, Tensor block_table, "
      "Tensor complete) -> (Tensor, Tensor)");
  registry.def(
      "qwen4_qsa_select_slots(Tensor query, Tensor cache, Tensor block_table, "
      "Tensor lengths, Tensor complete) -> Tensor");
  registry.def(
      "qwen4_qsa_sparse_attention(Tensor query, Tensor key, Tensor value, "
      "Tensor indices, float scale, Tensor? gate=None) -> Tensor");
  registry.def(
      "qwen4_qsa_prefill(Tensor query, Tensor key, Tensor value, Tensor "
      "indices, Tensor(a!) output) -> ()");
  registry.def(
      "qwen4_hc_grouped_gemma_rms_norm(Tensor streams, Tensor weight, float "
      "eps) -> Tensor");
  registry.def(
      "qwen4_hc_combine(Tensor streams, Tensor block_output, Tensor? "
      "injection) -> Tensor");
  registry.def(
      "qwen4_hc_combine_and_norm(Tensor streams, Tensor block_output, Tensor? "
      "injection, Tensor norm_weight, float eps) -> (Tensor, Tensor)");
  registry.def(
      "qwen4_hc_split_silu_scale(Tensor down_inject, int lowrank, int "
      "inject_channels, int hc_count) -> (Tensor, Tensor?)");
  registry.def(
      "qwen4_hc_gate_mix(Tensor normed, Tensor gate, int hc_count) -> Tensor");
  registry.def(
      "qwen4_hc_down_silu_inject(Tensor normed, Tensor weight, int lowrank, "
      "int inject_channels, int hc_count) -> (Tensor, Tensor?)");
  registry.def(
      "qwen4_hc_up_gate_mix(Tensor lowrank, Tensor up_weight, Tensor normed, "
      "int hc_count) -> Tensor");
  registry.def(
      "qwen4_ple_gate_and_conv_norm(Tensor key, Tensor value, Tensor streams, "
      "Tensor norm_key, Tensor norm_query, Tensor norm_conv, float eps) -> "
      "(Tensor, Tensor)");
  registry.def(
      "qwen4_ple_short_conv_silu_add(Tensor conv_input, Tensor gated, Tensor "
      "streams, Tensor history, Tensor conv_weight, int dilation) -> Tensor");
  registry.def(
      "qwen4_moe_permute(Tensor hidden, Tensor dst_src, int top_k) -> Tensor");
  registry.def(
      "qwen4_shared_gate_add(Tensor shared_out, Tensor gate_logits, Tensor "
      "routed) -> Tensor");
  registry.def(
      "qwen4_moe_router_and_shared_w13(Tensor hidden, Tensor router_weight, "
      "Tensor shared_gate_weight, Tensor shared_w1_weight, Tensor "
      "shared_w3_weight) -> (Tensor, Tensor, Tensor)");
  registry.def(
      "qwen4_moe_shared_w2_gate_add(Tensor activated, Tensor w2_weight, "
      "Tensor shared_gate_logits, Tensor routed) -> Tensor");
  registry.def("qwen4_mul_sigmoid_gate(Tensor output, Tensor gate) -> Tensor");
  registry.def(
      "gdn_copy_state_rows(Tensor(a!) state, Tensor read, Tensor write, "
      "Tensor valid) -> ()");
  registry.def(
      "qwen4_moe_split_prefill(Tensor merged, int num_experts, int "
      "shared_inter) -> (Tensor, Tensor, Tensor)");
  registry.def(
      "qwen4_sigmoid_gated_rms_norm(Tensor values, Tensor gate, Tensor weight, "
      "float eps) -> Tensor");
  registry.def(
      "gdn_update_verify_metadata(Tensor read, Tensor write, Tensor accepted, "
      "int width, Tensor(a!) out_read, Tensor(b!) out_write, Tensor(c!) "
      "out_has_init, Tensor(d!) out_ckpt_read, Tensor(e!) out_conv_i64, "
      "Tensor(f!) out_conv_acc_i64, Tensor(g!)? out_conv_i32=None) -> ()");
}

void register_qwen4_impl(torch::Library& registry) {
  registry.impl("qwen4_moe_gemv", TORCH_FN(qwen4_moe_gemv));
  registry.impl("qwen4_moe_decode_fused", TORCH_FN(qwen4_moe_decode_fused));
  registry.impl("qwen4_store_qsa_keys", TORCH_FN(qwen4_store_qsa_keys));
  registry.impl("qwen4_qsa_candidates", TORCH_FN(qwen4_qsa_candidates));
  registry.impl("qwen4_qsa_select_slots", TORCH_FN(qwen4_qsa_select_slots));
  registry.impl("qwen4_qsa_sparse_attention",
                TORCH_FN(qwen4_qsa_sparse_attention));
  registry.impl("qwen4_qsa_prefill", TORCH_FN(qwen4_qsa_prefill));
  registry.impl("qwen4_hc_grouped_gemma_rms_norm",
                TORCH_FN(qwen4_hc_grouped_gemma_rms_norm));
  registry.impl("qwen4_hc_combine", TORCH_FN(qwen4_hc_combine));
  registry.impl("qwen4_hc_combine_and_norm",
                TORCH_FN(qwen4_hc_combine_and_norm));
  registry.impl("qwen4_hc_split_silu_scale",
                TORCH_FN(qwen4_hc_split_silu_scale));
  registry.impl("qwen4_hc_gate_mix", TORCH_FN(qwen4_hc_gate_mix));
  registry.impl("qwen4_hc_down_silu_inject",
                TORCH_FN(qwen4_hc_down_silu_inject));
  registry.impl("qwen4_hc_up_gate_mix", TORCH_FN(qwen4_hc_up_gate_mix));
  registry.impl("qwen4_ple_gate_and_conv_norm",
                TORCH_FN(qwen4_ple_gate_and_conv_norm));
  registry.impl("qwen4_ple_short_conv_silu_add",
                TORCH_FN(qwen4_ple_short_conv_silu_add));
  registry.impl("qwen4_moe_permute", TORCH_FN(qwen4_moe_permute));
  registry.impl("qwen4_shared_gate_add", TORCH_FN(qwen4_shared_gate_add));
  registry.impl("qwen4_moe_router_and_shared_w13",
                TORCH_FN(qwen4_moe_router_and_shared_w13));
  registry.impl("qwen4_moe_shared_w2_gate_add",
                TORCH_FN(qwen4_moe_shared_w2_gate_add));
  registry.impl("qwen4_mul_sigmoid_gate", TORCH_FN(qwen4_mul_sigmoid_gate));
  registry.impl("gdn_copy_state_rows", TORCH_FN(gdn_copy_state_rows));
  registry.impl("qwen4_moe_split_prefill", TORCH_FN(qwen4_moe_split_prefill));
  registry.impl("qwen4_sigmoid_gated_rms_norm",
                TORCH_FN(qwen4_sigmoid_gated_rms_norm));
  registry.impl("gdn_update_verify_metadata",
                TORCH_FN(gdn_update_verify_metadata));
}

}  // namespace xllm::kernel::musa
