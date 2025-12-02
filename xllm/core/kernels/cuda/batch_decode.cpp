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
// #include <ATen/DLConvertor.h>
// #include <torch/torch.h>
// #include <c10/core/Device.h>
// #include <torch/torch.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/module.h>
#include <ATen/DLConvertor.h>

#include "cuda_ops_api.h"
#include "function_factory.h"

namespace ffi = tvm::ffi;
using tvm::ffi::Optional;

namespace xllm::kernel::cuda {

void batch_decode(torch::Tensor float_workspace_buffer,
                  torch::Tensor int_workspace_buffer,
                  torch::Tensor page_locked_int_workspace_buffer,
                  torch::Tensor query,
                  torch::Tensor k_cache,
                  torch::Tensor v_cache,
                  torch::Tensor paged_kv_indptr,
                  torch::Tensor paged_kv_indices,
                  torch::Tensor paged_kv_last_page_len,
                  int64_t window_left,
                  double sm_scale,
                  torch::Tensor output,
                  std::optional<torch::Tensor>& output_lse,
                  bool enable_cuda_graph) {
  std::string uri = get_batch_decode_uri(query.scalar_type(),
                                         k_cache.scalar_type(),
                                         output.scalar_type(),
                                         paged_kv_indptr.scalar_type(),
                                         query.size(-1),
                                         v_cache.size(-1),
                                         /*pos_encoding_mode=*/0,
                                         /*use_sliding_window=*/false,
                                         /*use_logits_soft_cap=*/false);

  torch::Tensor paged_kv_indptr_host = paged_kv_indptr.to(torch::kCPU);
  const int64_t batch_size = paged_kv_last_page_len.size(0);

  torch::Tensor empty_q_data =
      torch::empty({0}, torch::TensorOptions().dtype(query.scalar_type()));
  torch::Tensor empty_kv_data =
      torch::empty({0}, torch::TensorOptions().dtype(k_cache.scalar_type()));

  //   auto plan_info =
  //   FunctionFactory::get_instance().decode_plan_func(uri).call(
  //       float_workspace_buffer,
  //       int_workspace_buffer,
  //       page_locked_int_workspace_buffer,
  //       paged_kv_indptr_host,
  //       batch_size,
  //       query.size(1),    // num_qo_heads
  //       k_cache.size(2),  // num_kv_heads
  //       k_cache.size(1),  // block_size
  //       enable_cuda_graph,
  //       window_left,
  //       /*logits_soft_cap=*/0.0,
  //       query.size(-1),    // head_dim_qk
  //       v_cache.size(-1),  // head_dim_vo
  //       empty_q_data,
  //       empty_kv_data);

  //   FunctionFactory::get_instance().decode_run_func(uri).call(
  //       float_workspace_buffer,
  //       int_workspace_buffer,
  //       plan_info,
  //       query,
  //       k_cache,
  //       v_cache,
  //       paged_kv_indptr,
  //       paged_kv_indices,
  //       paged_kv_last_page_len,
  //       output,
  //       output_lse,
  //       /*kv_layout_code=*/0,  // NHD layout
  //       window_left,
  //       support_pdl(),
  //       /*maybe_alibi_slopes=*/std::optional<torch::Tensor>(),
  //       /*logits_soft_cap=*/0.0,
  //       sm_scale,
  //       /*rope_rcp_scale=*/1.0,
  //       /*rope_rcp_theta=*/1.0 / 10000.0);

  ffi::Module mod = ffi::Module::LoadFromFile(path_to_uri_so_lib(uri).c_str());
  ffi::Function plan_func = mod->GetFunction("plan").value();
  ffi::Function run_func = mod->GetFunction("run").value();

  //   printf("calling decode %s\n", path_to_uri_so_lib(uri).c_str());

  auto dlpack_float_workspace_buffer = torch::toDLPack(float_workspace_buffer);
  auto ffi_float_workspace_buffer =
      ffi::Tensor::FromDLPack(dlpack_float_workspace_buffer);
  auto dlpack_int_workspace_buffer = torch::toDLPack(int_workspace_buffer);
  auto ffi_int_workspace_buffer =
      ffi::Tensor::FromDLPack(dlpack_int_workspace_buffer);
  auto dlpack_page_locked_int_workspace_buffer =
      torch::toDLPack(page_locked_int_workspace_buffer);
  auto ffi_page_locked_int_workspace_buffer =
      ffi::Tensor::FromDLPack(dlpack_page_locked_int_workspace_buffer);
  auto dlpack_paged_kv_indptr_host = torch::toDLPack(paged_kv_indptr_host);
  auto ffi_paged_kv_indptr_host =
      ffi::Tensor::FromDLPack(dlpack_paged_kv_indptr_host);
  auto dlpack_empty_q_data = torch::toDLPack(empty_q_data);
  auto ffi_empty_q_data = ffi::Tensor::FromDLPack(dlpack_empty_q_data);
  auto dlpack_empty_kv_data = torch::toDLPack(empty_kv_data);
  auto ffi_empty_kv_data = ffi::Tensor::FromDLPack(dlpack_empty_kv_data);

  auto plan_info = plan_func(ffi_float_workspace_buffer,
                             ffi_int_workspace_buffer,
                             ffi_page_locked_int_workspace_buffer,
                             ffi_paged_kv_indptr_host,
                             batch_size,
                             query.size(1),    // num_qo_heads
                             k_cache.size(2),  // num_kv_heads
                             k_cache.size(1),  // block_size
                             enable_cuda_graph,
                             window_left,
                             /*logits_soft_cap=*/0.0,
                             query.size(-1),    // head_dim_qk
                             v_cache.size(-1),  // head_dim_vo
                             ffi_empty_q_data,
                             ffi_empty_kv_data);

  auto dlpack_query = torch::toDLPack(query);
  auto ffi_query = ffi::Tensor::FromDLPack(dlpack_query);
  auto dlpack_k_cache = torch::toDLPack(k_cache);
  auto ffi_k_cache = ffi::Tensor::FromDLPack(dlpack_k_cache);
  CVTorch2TVM(v_cache);
  CVTorch2TVM(paged_kv_indptr);
  CVTorch2TVM(paged_kv_indices);
  CVTorch2TVM(paged_kv_last_page_len);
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
           plan_info,
           ffi_query,
           ffi_k_cache,
           ffi_v_cache,
           ffi_paged_kv_indptr,
           ffi_paged_kv_indices,
           ffi_paged_kv_last_page_len,
           ffi_output,
           ffi_output_lse,
           /*kv_layout_code=*/0,  // NHD layout
           window_left,
           support_pdl(),
           /*maybe_alibi_slopes=*/Optional<ffi::TensorView>(),
           /*logits_soft_cap=*/0.0,
           sm_scale,
           /*rope_rcp_scale=*/1.0,
           /*rope_rcp_theta=*/1.0 / 10000.0);

  //   printf("called decode\n");
}

}  // namespace xllm::kernel::cuda
