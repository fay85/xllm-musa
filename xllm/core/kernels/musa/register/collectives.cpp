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

#include <vector>

#include "core/kernels/musa/all_reduce_norm.h"
#include "core/kernels/musa/dit_ipc.h"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/register/builtin.h"

namespace xllm {
namespace {

bool multi_tensor_pack_bytes_op(const std::vector<torch::Tensor>& srcs,
                                torch::Tensor packed_dst) {
  return kernel::musa::multi_tensor_pack_bytes(srcs, packed_dst);
}

bool multi_tensor_unpack_bytes_op(const torch::Tensor& packed_src,
                                  const std::vector<torch::Tensor>& dsts) {
  return kernel::musa::multi_tensor_unpack_bytes(packed_src, dsts);
}

}  // namespace

void register_collectives_schemas(torch::Library& m) {
  m.def("tp_norm_signal_size() -> int");
  m.def(
      "multi_tensor_pack_bytes(Tensor[] srcs, Tensor(a!) packed_dst) -> bool");
  m.def(
      "multi_tensor_unpack_bytes(Tensor packed_src, Tensor(a!)[] dsts) -> "
      "bool");
  m.def(
      "tp_all_reduce(Tensor rank_data, Tensor partial_pointers, Tensor "
      "signal_pointers, Tensor(a!) input, "
      "int rank, int world_size) -> Tensor(a)");
  m.def(
      "tp_norm_staging_view(Tensor rank_data, int rank, int rows, "
      "int hidden, Device device) -> Tensor");
  m.def(
      "tp_all_reduce_gemma_rms_norm(Tensor rank_data, Tensor partial_pointers, "
      "Tensor signal_pointers, Tensor input, Tensor residual, Tensor weight, "
      "int staging_pointer, int rank, int world_size, float eps, "
      "bool quantized=False, bool skip_end_barrier=False) -> "
      "(Tensor, Tensor, Tensor?)");
  m.def(
      "tp_all_reduce_gemma_rms_norm_quant_out(Tensor rank_data, "
      "Tensor partial_pointers, Tensor signal_pointers, Tensor input, "
      "Tensor(a) residual, Tensor(a!) residual_out, Tensor(c!) output_q, "
      "Tensor(d!) output_s, Tensor(e!)? normed_bf16_out, Tensor weight, "
      "int staging_pointer, int rank, int world_size, float eps, "
      "bool skip_end_barrier=False) -> ()");
  m.def(
      "tp_ipc_argmax_reduce(Tensor buf_pointers, Tensor signal_pointers, "
      "Tensor local_values, Tensor local_indices, Tensor(a!) global_indices, "
      "int id_offset, int rank, int world_size) -> ()");
  m.def(
      "tp_ipc_all_gather_last_dim(Tensor buffer_ptrs_cpu, "
      "Tensor signal_ptrs_cpu, Tensor input, Tensor(a!) output, int rank, "
      "int world_size, int max_chunk_bytes) -> ()");
  m.def("dit_ipc_signal_size() -> int");
  m.def(
      "dit_ipc_buffer_view(Tensor peer_pointers, int rank, int byte_offset, "
      "int total_staging_bytes, int[] shape, Device device) -> Tensor");
  m.def(
      "dit_sp_direct_push_qkv(Tensor projected, Tensor q_norm_weight, "
      "Tensor k_norm_weight, Tensor cosine, Tensor sine, Tensor k_prefix, "
      "Tensor v_prefix, Tensor peer_staging, Tensor peer_signals, int rank, "
      "int sp_size, int phase, int qkv_base_bytes, int k_rel_bytes, "
      "int v_rel_bytes, int slot_bytes, int total_staging_bytes, int kv_len, "
      "float eps, "
      "int sync_mode=0) -> ()");
  m.def(
      "dit_sp_direct_push_attn_out(Tensor attn_out, Tensor peer_staging, "
      "Tensor peer_signals, int rank, int sp_size, int phase, "
      "int out_base_bytes, int slot_bytes, int total_staging_bytes, int "
      "sync_mode=0) -> ()");
  m.def(
      "dit_cfg_ipc_combine_euler(Tensor sample, Tensor local_noise, "
      "Tensor delta_sigma, float cfg_scale, Tensor peer_staging, "
      "Tensor peer_signals, int rank, int slot_bytes, int total_staging_bytes) "
      "-> Tensor");
  m.def(
      "tp_ipc_embed_all_gather(Tensor buffer_ptrs_cpu, "
      "Tensor signal_ptrs_cpu, Tensor input_ids, Tensor weight, "
      "Tensor(a!) output, int rank, int world_size, int max_chunk_bytes) -> "
      "()");
  m.def(
      "tp_ipc_embed_all_gather_gemma_rmsnorm(Tensor buffer_ptrs_cpu, "
      "Tensor signal_ptrs_cpu, Tensor input_ids, Tensor weight, "
      "Tensor norm_weight, float eps, Tensor(a!) normed_out, "
      "Tensor(b!) residual_out, int rank, int world_size, "
      "int max_chunk_bytes) -> ()");
  m.def(
      "tp_ipc_embed_all_gather_dual_gemma_rmsnorm_concat(Tensor "
      "buffer_ptrs_cpu, "
      "Tensor signal_ptrs_cpu, Tensor input_ids, Tensor weight, "
      "Tensor carried_hidden, Tensor emb_norm_weight, Tensor hid_norm_weight, "
      "float eps, Tensor(a!) output, int rank, int world_size, "
      "int max_chunk_bytes) -> ()");
}

void register_collectives_musa(torch::Library& m) {
  m.impl("tp_all_reduce", TORCH_FN(xllm::kernel::musa::tp_all_reduce));
  m.impl("multi_tensor_pack_bytes", TORCH_FN(xllm::multi_tensor_pack_bytes_op));
  m.impl("multi_tensor_unpack_bytes",
         TORCH_FN(xllm::multi_tensor_unpack_bytes_op));
  m.impl("tp_all_reduce_gemma_rms_norm",
         TORCH_FN(xllm::kernel::musa::tp_all_reduce_gemma_rms_norm));
  m.impl("tp_all_reduce_gemma_rms_norm_quant_out",
         TORCH_FN(xllm::kernel::musa::tp_all_reduce_gemma_rms_norm_quant_out));
  m.impl("tp_ipc_argmax_reduce",
         TORCH_FN(xllm::kernel::musa::tp_ipc_argmax_reduce));
  m.impl("tp_ipc_all_gather_last_dim",
         TORCH_FN(xllm::kernel::musa::tp_ipc_all_gather_last_dim));
  m.impl("dit_sp_direct_push_qkv",
         TORCH_FN(xllm::kernel::musa::dit_sp_direct_push_qkv));
  m.impl("dit_sp_direct_push_attn_out",
         TORCH_FN(xllm::kernel::musa::dit_sp_direct_push_attn_out));
  m.impl("dit_cfg_ipc_combine_euler",
         TORCH_FN(xllm::kernel::musa::dit_cfg_ipc_combine_euler));
  m.impl("tp_ipc_embed_all_gather",
         TORCH_FN(xllm::kernel::musa::tp_ipc_embed_all_gather));
  m.impl("tp_ipc_embed_all_gather_gemma_rmsnorm",
         TORCH_FN(xllm::kernel::musa::tp_ipc_embed_all_gather_gemma_rmsnorm));
  m.impl("tp_ipc_embed_all_gather_dual_gemma_rmsnorm_concat",
         TORCH_FN(xllm::kernel::musa::
                      tp_ipc_embed_all_gather_dual_gemma_rmsnorm_concat));
}

void register_collectives_composite(torch::Library& m) {
  m.impl("tp_norm_staging_view",
         TORCH_FN(xllm::kernel::musa::tp_norm_staging_view));
  m.impl("tp_norm_signal_size",
         TORCH_FN(xllm::kernel::musa::tp_norm_signal_size));
  m.impl("dit_ipc_signal_size",
         TORCH_FN(xllm::kernel::musa::dit_ipc_signal_size));
  m.impl("dit_ipc_buffer_view",
         TORCH_FN(xllm::kernel::musa::dit_ipc_buffer_view));
}

}  // namespace xllm
