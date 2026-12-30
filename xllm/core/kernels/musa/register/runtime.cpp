/* Copyright 2026 The xLLM Authors.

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

#include <torch/library.h>

#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/register/builtin.h"

namespace xllm {

void register_runtime_schemas(torch::Library& m) {
  m.def(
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
  m.def(
      "musa_gather_rows_by_ptr(Tensor row_ptrs, Tensor(a!) out, "
      "int row_bytes) -> ()");
}

void register_runtime_musa(torch::Library& m) {
  m.impl("musa_update_decode_graph_metadata",
         TORCH_FN(xllm::kernel::musa::musa_update_decode_graph_metadata));
  m.impl("musa_gather_rows_by_ptr",
         TORCH_FN(xllm::kernel::musa::musa_gather_rows_by_ptr));
}

}  // namespace xllm
