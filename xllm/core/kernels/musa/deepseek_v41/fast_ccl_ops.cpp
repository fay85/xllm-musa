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

#include <torch/library.h>

#include "core/kernels/musa/deepseek_v41/fast_ccl.h"

namespace xllm {

void register_dsv41_fast_ccl_kernel() {}

}  // namespace xllm

TORCH_LIBRARY(_C_dsv41_fast_ccl, m) {
  m.def("signal_size() -> int");
  m.def("allocate_shared_buffer_and_handle(int size) -> (int, Tensor)");
  m.def("open_mem_handle(Tensor mem_handle) -> int");
  m.def("close_mem_handle(int ptr) -> ()");
  m.def("free_shared_buffer(int ptr) -> ()");
  m.def(
      "all_gather_u8(int[] buf_ptrs, int[] sig_ptrs, Tensor inp, Tensor! out, "
      "int rank, int reg_bytes, int mp_count) -> ()");
  m.def(
      "reduce_scatter_bf16(int[] buf_ptrs, int[] sig_ptrs, Tensor inp, "
      "Tensor! out, int rank, int reg_bytes, int mp_count) -> ()");
  m.def(
      "reduce_scatter_zc_bf16(int[] in_ptrs, int[] sig_ptrs, Tensor! out, "
      "int rank, int mp_count) -> ()");
  m.def(
      "all_reduce_push_bf16(int[] buf_ptrs, int[] sig_ptrs, Tensor inp, "
      "Tensor! out, int rank, int reg_bytes, int mp_count) -> ()");
}

TORCH_LIBRARY_IMPL(_C_dsv41_fast_ccl, PrivateUse1, m) {
  m.impl("all_gather_u8", xllm::kernel::musa::dsv41::fast_ccl_all_gather_u8);
  m.impl("reduce_scatter_bf16",
         xllm::kernel::musa::dsv41::fast_ccl_reduce_scatter_bf16);
  m.impl("reduce_scatter_zc_bf16",
         xllm::kernel::musa::dsv41::fast_ccl_reduce_scatter_zc_bf16);
  m.impl("all_reduce_push_bf16",
         xllm::kernel::musa::dsv41::fast_ccl_all_reduce_push_bf16);
}

TORCH_LIBRARY_IMPL(_C_dsv41_fast_ccl, CPU, m) {
  m.impl("open_mem_handle",
         xllm::kernel::musa::dsv41::fast_ccl_open_mem_handle);
}

TORCH_LIBRARY_IMPL(_C_dsv41_fast_ccl, CompositeExplicitAutograd, m) {
  m.impl("signal_size", xllm::kernel::musa::dsv41::fast_ccl_signal_size);
  m.impl("allocate_shared_buffer_and_handle",
         xllm::kernel::musa::dsv41::fast_ccl_allocate_shared_buffer_and_handle);
  m.impl("close_mem_handle",
         xllm::kernel::musa::dsv41::fast_ccl_close_mem_handle);
  m.impl("free_shared_buffer",
         xllm::kernel::musa::dsv41::fast_ccl_free_shared_buffer);
}
