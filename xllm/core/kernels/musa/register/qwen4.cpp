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
      "gate_up, Tensor? gate_up_scale, Tensor down, Tensor? down_scale, "
      "Tensor? shared_out=None, Tensor? shared_gate_logits=None, "
      "Tensor(a!)? out=None) -> Tensor(a!)");
  registry.def(
      "qwen4_gdn_spec_verify(Tensor mixed_qkv, Tensor a, Tensor b, "
      "Tensor a_log, Tensor dt_bias, Tensor(a!) state, "
      "Tensor ckpt_read_indices, Tensor? write_indices, "
      "Tensor(b!)? intermediate, int num_k_heads, float scale) -> Tensor");
  registry.def(
      "qwen4_moe_decode_fused(Tensor input, Tensor router_logits, Tensor "
      "gate_up, Tensor? gate_up_scale, Tensor down, Tensor? down_scale, "
      "Tensor? shared_activated=None, Tensor? shared_down_weight=None, "
      "Tensor? shared_gate_logits=None) -> Tensor");
  registry.def(
      "qwen4_store_qsa_keys(Tensor(a!) cache, Tensor raw, Tensor slots, Tensor "
      "lengths, "
      "Tensor boundaries, Tensor gamma, Tensor rotary, float eps, bool "
      "finalize_only, Tensor? positions=None, Tensor? mrope_axes=None, "
      "Tensor(b!)? group_positions=None) -> ()");
  registry.def(
      "qwen4_qsa_candidates(Tensor query, Tensor cache, Tensor block_table, "
      "Tensor complete) -> (Tensor, Tensor)");
  registry.def(
      "qwen4_qsa_index_q_norm_rope(Tensor projected, Tensor weight, Tensor "
      "cos_sin_cache, Tensor positions, float eps, int mrope_sec0=0, "
      "int mrope_sec1=0, int mrope_sec2=0, bool mrope_interleaved=False) -> "
      "Tensor");
  registry.def(
      "qwen4_qsa_select_slots(Tensor query, Tensor cache, Tensor block_table, "
      "Tensor lengths, Tensor complete) -> Tensor");
  registry.def(
      "qwen4_qsa_select_slots.strided(Tensor query, Tensor cache, Tensor "
      "block_table, Tensor lengths, Tensor complete) -> Tensor");
  registry.def(
      "qwen4_qsa_select_decode(Tensor query, Tensor cache, Tensor block_table, "
      "Tensor lengths, Tensor complete, int group_size) -> (Tensor, Tensor, "
      "Tensor)");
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
      "tp_all_reduce_qwen4_hc_norm(Tensor rank_data, Tensor partial_pointers, "
      "Tensor signal_pointers, Tensor input, Tensor streams, Tensor injection, "
      "Tensor weight, int rank, int world_size, float eps) -> (Tensor, "
      "Tensor)");
  registry.def(
      "qwen4_moe_combine_and_hc_norm(Tensor gemm2_sorted, Tensor "
      "sorted_positions, Tensor reduce_weight, Tensor shared_out, Tensor "
      "shared_gate_logits, Tensor streams, Tensor? injection, Tensor "
      "norm_weight, float eps) -> (Tensor, Tensor)");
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
      "qwen4_qsa_map_slots(Tensor chosen, Tensor block_table, Tensor lengths, "
      "Tensor complete, Tensor? request_ids, int page_size, int ratio) -> "
      "Tensor");
  registry.def(
      "qwen4_qsa_topk_map_slots(Tensor scores, Tensor starts, Tensor "
      "block_table, Tensor lengths, Tensor complete, Tensor? request_ids, "
      "int page_size, int ratio) -> Tensor");
  registry.def(
      "qwen4_qsa_mqa_topk_map_slots(Tensor raw_dots, Tensor(a!) scratch, "
      "Tensor starts, Tensor block_table, Tensor lengths, Tensor complete, "
      "Tensor? request_ids, Tensor(b!) out_slots, int page_size, int ratio) "
      "-> ()");
  registry.def(
      "qwen4_qsa_build_group_union(Tensor selected_slots, int group_size) -> "
      "(Tensor, Tensor, Tensor)");

  registry.def(
      "vision_qkv_rotary(Tensor qkv, Tensor cos, Tensor sin) -> Tensor");
  registry.def(
      "gdn_copy_state_rows(Tensor(a!) state, Tensor read, Tensor write, "
      "Tensor valid) -> ()");
  registry.def(
      "qwen4_moe_split_and_topk(Tensor merged, int shared_inter, Tensor? "
      "router=None) -> "
      "(Tensor, Tensor, Tensor, Tensor)");
  registry.def(
      "qwen4_moe_split_prefill(Tensor merged, int num_experts, int "
      "shared_inter) -> (Tensor, Tensor, Tensor)");
  registry.def(
      "qwen4_sigmoid_gated_rms_norm(Tensor values, Tensor gate, Tensor weight, "
      "float eps) -> Tensor");
  registry.def(
      "qwen4_gdn_publish_verify_and_sigmoid_norm(Tensor intermediate, "
      "Tensor(a!) state, Tensor write_indices, Tensor(b!) output, Tensor z, "
      "Tensor weight, float eps) -> Tensor(b!)");
  registry.def(
      "gdn_prepare_prefill_state(Tensor state, Tensor indices, "
      "Tensor has_initial) -> Tensor");
  registry.def(
      "gdn_finalize_prefill_state(Tensor(a!) output, Tensor final_state, "
      "Tensor(b!) state, Tensor indices, Tensor cu_seqlens) -> Tensor(a!)");
  registry.def(
      "gdn_prepare_prefill_gates(Tensor a, Tensor b, Tensor dt_bias, "
      "Tensor a_log) -> (Tensor, Tensor)");
  registry.def(
      "qwen4_qsa_prepare_graph_rows(Tensor kv_seq_lens, Tensor block_table, "
      "Tensor(a!) out_lengths, Tensor(b!) out_block_table, "
      "Tensor(c!) out_complete, int width, int ratio, int page_size) -> ()");
  registry.def(
      "qwen4_ple_update_verify_checkpoints(Tensor(a!) checkpoint_tokens, "
      "Tensor(b!) checkpoint_conv, Tensor ckpt_read_indices, "
      "Tensor write_state_indices, Tensor tokens, Tensor joined) -> ()");
  registry.def(
      "qwen4_ple_gather_cpu_embedding(Tensor sequences, Tensor multipliers, "
      "Tensor sizes, Tensor offsets, Tensor table, Tensor? fp8_lut, "
      "Tensor(a!) out, int eos_token_id, int ngram_size, "
      "int heads_per_ngram) -> ()");
  registry.def(
      "qwen4_ple_gather_verify_gpu_embedding(Tensor checkpoint_tokens, "
      "Tensor ckpt_read_indices, Tensor tokens, Tensor multipliers, "
      "Tensor local_sizes, Tensor local_offsets, Tensor local_table, "
      "Tensor? fp8_lut, int eos_token_id, int ngram_size, "
      "int heads_per_ngram, int head_begin) -> Tensor");
  registry.def(
      "qwen4_ple_gather_windows_gpu_embedding(Tensor windows, "
      "Tensor multipliers, Tensor local_sizes, Tensor local_offsets, "
      "Tensor local_table, Tensor? fp8_lut, int eos_token_id, "
      "int ngram_size, int heads_per_ngram, int head_begin) -> Tensor");
  registry.def(
      "qwen4_ple_gather_verify_sequences(Tensor checkpoint_tokens, "
      "Tensor ckpt_read_indices, Tensor tokens, Tensor(a!) out_sequences) -> "
      "()");
  registry.def(
      "qwen4_update_paged_decode_metadata(Tensor src_block_table, "
      "Tensor src_slot_mapping, Tensor src_kv_seq_lens, "
      "Tensor(a!) dst_block_table, Tensor(b!) dst_slot_mapping, "
      "Tensor(c!) dst_kv_seq_lens, int query_width) -> ()");
  registry.def(
      "qwen4_update_mtp_draft_step_lengths(Tensor kv_seq_lens, "
      "Tensor selected_rows, Tensor(a!) dst_step_lengths) -> ()");
  registry.def(
      "musa_update_decode_graph_metadata("
      "Tensor src_input_ids, Tensor src_positions, Tensor src_block_table, "
      "Tensor src_slot_mapping, Tensor src_kv_seq_lens, "
      "Tensor(a!) dst_input_ids, Tensor(b!) dst_positions, "
      "Tensor(c!) dst_block_table, Tensor(d!) dst_slot_mapping, "
      "Tensor(e!) dst_kv_seq_lens, int query_width, "
      "bool clear_block_table_tail, "
      "Tensor? src_selected_rows=None, Tensor(f!)? dst_selected_rows=None, "
      "Tensor? src_gdn_read=None, Tensor? src_gdn_write=None, "
      "Tensor? src_gdn_accepted=None, int gdn_width=0, "
      "Tensor(g!)? dst_gdn_read=None, Tensor(h!)? dst_gdn_write=None, "
      "Tensor(i!)? dst_gdn_has_init=None, Tensor(j!)? dst_gdn_ckpt_read=None, "
      "Tensor(k!)? dst_gdn_conv_i64=None, "
      "Tensor(l!)? dst_gdn_conv_acc_i64=None, "
      "Tensor(m!)? dst_gdn_conv_i32=None, "
      "Tensor(n!)? dst_gdn_ckpt_write=None) -> ()");
  registry.def(
      "musa_gather_rows_by_ptr(Tensor row_ptrs, Tensor(a!) out, "
      "int row_bytes) -> ()");
  registry.def(
      "gdn_publish_verify_checkpoints(Tensor intermediate, "
      "Tensor(a!) state, Tensor write_indices) -> ()");
  registry.def(
      "gdn_update_verify_metadata(Tensor read, Tensor write, Tensor accepted, "
      "int width, Tensor(a!) out_read, Tensor(b!) out_write, Tensor(c!) "
      "out_has_init, Tensor(d!) out_ckpt_read, Tensor(e!) out_conv_i64, "
      "Tensor(f!) out_conv_acc_i64, Tensor(g!)? out_conv_i32=None, "
      "Tensor(h!)? out_ckpt_write=None) -> ()");
}

void register_qwen4_impl(torch::Library& registry) {
  registry.impl("qwen4_moe_gemv", TORCH_FN(qwen4_moe_gemv));
  registry.impl("qwen4_moe_decode_fused", TORCH_FN(qwen4_moe_decode_fused));
  registry.impl("qwen4_store_qsa_keys", TORCH_FN(qwen4_store_qsa_keys));
  registry.impl("qwen4_qsa_candidates", TORCH_FN(qwen4_qsa_candidates));
  registry.impl("qwen4_qsa_index_q_norm_rope",
                TORCH_FN(qwen4_qsa_index_q_norm_rope));
  registry.impl("qwen4_qsa_select_decode", TORCH_FN(qwen4_qsa_select_decode));
  registry.impl("qwen4_qsa_select_slots", TORCH_FN(qwen4_qsa_select_slots));
  registry.impl("qwen4_qsa_select_slots.strided",
                TORCH_FN(qwen4_qsa_select_slots));
  registry.impl("qwen4_qsa_sparse_attention",
                TORCH_FN(qwen4_qsa_sparse_attention));
  registry.impl("qwen4_qsa_prefill", TORCH_FN(qwen4_qsa_prefill));
  registry.impl("qwen4_hc_grouped_gemma_rms_norm",
                TORCH_FN(qwen4_hc_grouped_gemma_rms_norm));
  registry.impl("qwen4_hc_combine", TORCH_FN(qwen4_hc_combine));
  registry.impl("tp_all_reduce_qwen4_hc_norm",
                TORCH_FN(tp_all_reduce_qwen4_hc_norm));
  registry.impl("qwen4_moe_combine_and_hc_norm",
                TORCH_FN(qwen4_moe_combine_and_hc_norm));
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
  registry.impl("qwen4_gdn_spec_verify", TORCH_FN(qwen4_gdn_spec_verify));
  registry.impl("qwen4_qsa_map_slots", TORCH_FN(qwen4_qsa_map_slots));
  registry.impl("qwen4_qsa_topk_map_slots", TORCH_FN(qwen4_qsa_topk_map_slots));
  registry.impl("qwen4_qsa_mqa_topk_map_slots",
                TORCH_FN(qwen4_qsa_mqa_topk_map_slots));
  registry.impl("qwen4_qsa_build_group_union",
                TORCH_FN(qwen4_qsa_build_group_union));

  registry.impl("vision_qkv_rotary", TORCH_FN(vision_qkv_rotary));
  registry.impl("gdn_copy_state_rows", TORCH_FN(gdn_copy_state_rows));
  registry.impl("qwen4_moe_split_and_topk", TORCH_FN(qwen4_moe_split_and_topk));
  registry.impl("qwen4_moe_split_prefill", TORCH_FN(qwen4_moe_split_prefill));
  registry.impl("qwen4_sigmoid_gated_rms_norm",
                TORCH_FN(qwen4_sigmoid_gated_rms_norm));
  registry.impl("qwen4_gdn_publish_verify_and_sigmoid_norm",
                TORCH_FN(qwen4_gdn_publish_verify_and_sigmoid_norm));
  registry.impl("gdn_prepare_prefill_state",
                TORCH_FN(gdn_prepare_prefill_state));
  registry.impl("gdn_finalize_prefill_state",
                TORCH_FN(gdn_finalize_prefill_state));
  registry.impl("gdn_prepare_prefill_gates",
                TORCH_FN(gdn_prepare_prefill_gates));
  registry.impl("qwen4_qsa_prepare_graph_rows",
                TORCH_FN(qwen4_qsa_prepare_graph_rows));
  registry.impl("qwen4_ple_gather_verify_sequences",
                TORCH_FN(qwen4_ple_gather_verify_sequences));
  registry.impl("qwen4_ple_update_verify_checkpoints",
                TORCH_FN(qwen4_ple_update_verify_checkpoints));
  registry.impl("qwen4_update_paged_decode_metadata",
                TORCH_FN(qwen4_update_paged_decode_metadata));
  registry.impl("qwen4_update_mtp_draft_step_lengths",
                TORCH_FN(qwen4_update_mtp_draft_step_lengths));
  registry.impl("musa_update_decode_graph_metadata",
                TORCH_FN(musa_update_decode_graph_metadata));
  registry.impl("musa_gather_rows_by_ptr", TORCH_FN(musa_gather_rows_by_ptr));
  registry.impl("gdn_publish_verify_checkpoints",
                TORCH_FN(gdn_publish_verify_checkpoints));
  registry.impl("gdn_update_verify_metadata",
                TORCH_FN(gdn_update_verify_metadata));
  registry.impl("qwen4_ple_gather_verify_gpu_embedding",
                TORCH_FN(qwen4_ple_gather_verify_gpu_embedding));
  registry.impl("qwen4_ple_gather_windows_gpu_embedding",
                TORCH_FN(qwen4_ple_gather_windows_gpu_embedding));
}

void register_qwen4_cpu_impl(torch::Library& registry) {
  registry.impl("qwen4_ple_gather_cpu_embedding",
                TORCH_FN(qwen4_ple_gather_cpu_embedding));
}

}  // namespace xllm::kernel::musa
