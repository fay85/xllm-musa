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
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/module.h>
#include <ATen/DLConvertor.h>

#include <iostream>

#include "cuda_ops_api.h"
#include "function_factory.h"

namespace ffi = tvm::ffi;
using tvm::ffi::Optional;

namespace xllm::kernel::cuda {

void batch_prefill(torch::Tensor float_workspace_buffer,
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
                   bool enable_cuda_graph) {
  std::string uri = get_batch_prefill_uri(/*backend=*/"fa2",
                                          query.scalar_type(),
                                          key.scalar_type(),
                                          output.scalar_type(),
                                          q_cu_seq_lens.scalar_type(),
                                          query.size(-1),
                                          value.size(-1),
                                          /*pos_encoding_mode=*/0,
                                          /*use_sliding_window=*/false,
                                          /*use_logits_soft_cap=*/false,
                                          /*use_fp16_qk_reduction=*/false);

  torch::Tensor qo_indptr_host = q_cu_seq_lens.to(torch::kCPU);
  torch::Tensor kv_cu_seq_lens_host = kv_cu_seq_lens.to(torch::kCPU);
  torch::Tensor kv_len_arr_host =
      kv_cu_seq_lens_host.slice(0, 1) - kv_cu_seq_lens_host.slice(0, 0, -1);
  const int64_t total_num_rows = qo_indptr_host.size(0);
  const int64_t batch_size = qo_indptr_host.size(0) - 1;

  //   auto plan_info =
  //   FunctionFactory::get_instance().prefill_plan_func(uri).call(
  //       float_workspace_buffer,
  //       int_workspace_buffer,
  //       page_locked_int_workspace_buffer,
  //       qo_indptr_host,
  //       kv_cu_seq_lens_host,
  //       kv_len_arr_host,
  //       total_num_rows,
  //       batch_size,
  //       query.size(1),  // num_qo_heads
  //       key.size(1),    // num_kv_heads
  //       /*page_size=*/1,
  //       enable_cuda_graph,
  //       query.size(-1),  // head_dim_qk
  //       value.size(-1),  // head_dim_vo
  //       /*causal=*/true);

  //   FunctionFactory::get_instance().prefill_ragged_run_func(uri).call(
  //       float_workspace_buffer,
  //       int_workspace_buffer,
  //       plan_info,
  //       query,
  //       key,
  //       value,
  //       q_cu_seq_lens,
  //       kv_cu_seq_lens,
  //       output,
  //       output_lse,
  //       /*mask_mode_code=*/1,  // CAUSAL
  //       /*kv_layout_code=*/0,  // NHD layout
  //       window_left,
  //       support_pdl(),
  //       /*maybe_custom_mask=*/std::optional<torch::Tensor>(),
  //       /*maybe_mask_indptr=*/std::optional<torch::Tensor>(),
  //       /*maybe_alibi_slopes=*/std::optional<torch::Tensor>(),
  //       /*maybe_prefix_len_ptr=*/std::optional<torch::Tensor>(),
  //       /*maybe_token_pos_in_items_ptr=*/std::optional<torch::Tensor>(),
  //       /*maybe_max_item_len_ptr=*/std::optional<torch::Tensor>(),
  //       /*logits_soft_cap=*/0.0,
  //       sm_scale,
  //       /*rope_rcp_scale=*/1.0,
  //       /*rope_rcp_theta=*/1.0 / 10000.0,
  //       /*token_pos_in_items_len=*/0);
  ffi::Module mod = ffi::Module::LoadFromFile(path_to_uri_so_lib(uri).c_str());
  ffi::Function plan_func = mod->GetFunction("plan").value();
  ffi::Function run_func = mod->GetFunction("ragged_run").value();

  // printf("calling prefill %s\n", path_to_uri_so_lib(uri).c_str());
  std::cout << "query:" << query.sizes() << std::endl;
  std::cout << "key:" << key.sizes() << std::endl;
  std::cout << "value:" << value.sizes() << std::endl;
  if (key.dim() > query.dim()) {
    key = key.index({torch::indexing::Slice(),
                     0,
                     torch::indexing::Slice(),
                     torch::indexing::Slice()});
    value = value.index({torch::indexing::Slice(),
                         0,
                         torch::indexing::Slice(),
                         torch::indexing::Slice()});
    std::cout << "sliced key:" << key.sizes() << std::endl;
    std::cout << "sliced value:" << value.sizes() << std::endl;
  }

  CVTorch2TVM(float_workspace_buffer);
  CVTorch2TVM(int_workspace_buffer);
  CVTorch2TVM(page_locked_int_workspace_buffer);
  CVTorch2TVM(qo_indptr_host);
  CVTorch2TVM(kv_cu_seq_lens_host);
  CVTorch2TVM(kv_len_arr_host);

  auto plan_info = plan_func(ffi_float_workspace_buffer,
                             ffi_int_workspace_buffer,
                             ffi_page_locked_int_workspace_buffer,
                             ffi_qo_indptr_host,
                             ffi_kv_cu_seq_lens_host,
                             ffi_kv_len_arr_host,
                             total_num_rows,
                             batch_size,
                             query.size(-2),  // num_qo_heads
                             key.size(-2),    // num_kv_heads
                             /*page_size=*/1,
                             enable_cuda_graph,
                             query.size(-1),  // head_dim_qk
                             value.size(-1),  // head_dim_vo
                             /*causal=*/true,
                             /*compatibility!! new arg window_left*/ -1,
                             /*compatibility!! new arg fixed_split_size*/ -1,
                             /*compatibility!! new arg disable_split_kv*/ true);

  CVTorch2TVM(query);
  CVTorch2TVM(key);
  CVTorch2TVM(value);
  CVTorch2TVM(q_cu_seq_lens);
  CVTorch2TVM(kv_cu_seq_lens);
  CVTorch2TVM(output);

  Optional<ffi::Tensor> ffi_output_lse;
  if (output_lse.has_value()) {
    torch::Tensor& src = output_lse.value();
    ffi_output_lse = ffi::Tensor::FromDLPack(torch::toDLPack(src));
  } else {
    ffi_output_lse = std::nullopt;
  }

  run_func(ffi_float_workspace_buffer,
           ffi_int_workspace_buffer,
           plan_info,  //
           ffi_query,
           ffi_key,
           ffi_value,
           ffi_q_cu_seq_lens,
           ffi_kv_cu_seq_lens,
           ffi_output,
           ffi_output_lse,
           /*mask_mode_code=*/1,  // CAUSAL
           /*kv_layout_code=*/0,  // NHD layout
           window_left,
           support_pdl(),
           /*maybe_custom_mask=*/Optional<ffi::Tensor>(),
           /*maybe_mask_indptr=*/Optional<ffi::Tensor>(),
           /*maybe_alibi_slopes=*/Optional<ffi::Tensor>(),
           /*maybe_prefix_len_ptr=*/Optional<ffi::Tensor>(),
           /*maybe_token_pos_in_items_ptr=*/Optional<ffi::Tensor>(),
           /*maybe_max_item_len_ptr=*/Optional<ffi::Tensor>(),
           /*logits_soft_cap=*/0.0,
           sm_scale,
           /*rope_rcp_scale=*/1.0,
           /*rope_rcp_theta=*/1.0 / 10000.0,
           /*token_pos_in_items_len=*/0);
  // printf("called prefill\n");
}

}  // namespace xllm::kernel::cuda
