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

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <tuple>
#include <vector>

namespace xllm {

// Anchor symbol called from dsv41_custom_all_reduce.cpp so the linker always
// retains fast_ccl_ops.cpp's TORCH_LIBRARY(_C_dsv41_fast_ccl, ...) registration.
void register_dsv41_fast_ccl_kernel();

namespace kernel::musa::dsv41 {

int64_t fast_ccl_signal_size();

std::tuple<int64_t, torch::Tensor> fast_ccl_allocate_shared_buffer_and_handle(
    int64_t size);

int64_t fast_ccl_open_mem_handle(torch::Tensor& mem_handle);

void fast_ccl_close_mem_handle(int64_t ptr);

void fast_ccl_free_shared_buffer(int64_t ptr);

void fast_ccl_all_gather_u8(const std::vector<int64_t>& buf_ptrs,
                            const std::vector<int64_t>& sig_ptrs,
                            const torch::Tensor& input,
                            torch::Tensor& output,
                            int64_t rank,
                            int64_t reg_bytes,
                            int64_t mp_count);

void fast_ccl_reduce_scatter_bf16(const std::vector<int64_t>& buf_ptrs,
                                  const std::vector<int64_t>& sig_ptrs,
                                  const torch::Tensor& input,
                                  torch::Tensor& output,
                                  int64_t rank,
                                  int64_t reg_bytes,
                                  int64_t mp_count);

void fast_ccl_reduce_scatter_zc_bf16(const std::vector<int64_t>& in_ptrs,
                                     const std::vector<int64_t>& sig_ptrs,
                                     torch::Tensor& output,
                                     int64_t rank,
                                     int64_t mp_count);

void fast_ccl_all_reduce_push_bf16(const std::vector<int64_t>& buf_ptrs,
                                   const std::vector<int64_t>& sig_ptrs,
                                   const torch::Tensor& input,
                                   torch::Tensor& output,
                                   int64_t rank,
                                   int64_t reg_bytes,
                                   int64_t mp_count);

}  // namespace kernel::musa::dsv41
}  // namespace xllm
