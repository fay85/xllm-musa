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

#pragma once

#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace xllm::kernel::musa {
int64_t tp_norm_signal_size();
torch::Tensor tp_all_reduce(const torch::Tensor& rank_data,
                            const torch::Tensor& partial_pointers,
                            const torch::Tensor& signal_pointers,
                            const torch::Tensor& input,
                            int64_t rank,
                            int64_t world_size);
torch::Tensor tp_norm_staging_view(const torch::Tensor& rank_data,
                                   int64_t rank,
                                   int64_t rows,
                                   int64_t hidden,
                                   torch::Device device);
std::tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>>
tp_all_reduce_gemma_rms_norm(const torch::Tensor& rank_data,
                             const torch::Tensor& partial_pointers,
                             const torch::Tensor& signal_pointers,
                             const torch::Tensor& input,
                             const torch::Tensor& residual,
                             const torch::Tensor& weight,
                             int64_t staging_pointer,
                             int64_t rank,
                             int64_t world_size,
                             double eps,
                             bool quantized,
                             bool skip_end_barrier = false);

void tp_all_reduce_gemma_rms_norm_quant_out(
    const torch::Tensor& rank_data,
    const torch::Tensor& partial_pointers,
    const torch::Tensor& signal_pointers,
    const torch::Tensor& input,
    torch::Tensor& residual,
    torch::Tensor& residual_out,
    torch::Tensor& output_q,
    torch::Tensor& output_s,
    const std::optional<torch::Tensor>& normed_bf16_out,
    const torch::Tensor& weight,
    int64_t staging_pointer,
    int64_t rank,
    int64_t world_size,
    double eps,
    bool skip_end_barrier = false);

void tp_ipc_broadcast(const torch::Tensor& buf_pointers,
                      const torch::Tensor& signal_pointers,
                      torch::Tensor& tensor,
                      int64_t rank,
                      int64_t world_size,
                      int64_t root_rank);

void tp_ipc_all_gather_last_dim(const torch::Tensor& buffer_ptrs_cpu,
                                const torch::Tensor& signal_ptrs_cpu,
                                const torch::Tensor& input,
                                torch::Tensor& output,
                                int64_t rank,
                                int64_t world_size,
                                int64_t max_chunk_bytes);

void tp_ipc_argmax_reduce(const torch::Tensor& buf_pointers,
                          const torch::Tensor& signal_pointers,
                          const torch::Tensor& local_values,
                          const torch::Tensor& local_indices,
                          torch::Tensor& global_indices,
                          int64_t id_offset,
                          int64_t rank,
                          int64_t world_size);

}  // namespace xllm::kernel::musa
