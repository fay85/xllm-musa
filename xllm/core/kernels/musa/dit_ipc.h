/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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
#include <vector>

namespace xllm::kernel::musa {

int64_t dit_ipc_signal_size();

torch::Tensor dit_ipc_buffer_view(const torch::Tensor& peer_pointers,
                                  int64_t rank,
                                  int64_t byte_offset,
                                  int64_t total_staging_bytes,
                                  const std::vector<int64_t>& shape,
                                  torch::Device device);

void dit_sp_direct_push_qkv(const torch::Tensor& projected,
                            const torch::Tensor& q_norm_weight,
                            const torch::Tensor& k_norm_weight,
                            const torch::Tensor& cosine,
                            const torch::Tensor& sine,
                            const torch::Tensor& k_prefix,
                            const torch::Tensor& v_prefix,
                            const torch::Tensor& peer_staging,
                            const torch::Tensor& peer_signals,
                            int64_t rank,
                            int64_t sp_size,
                            int64_t phase,
                            int64_t qkv_base_bytes,
                            int64_t k_rel_bytes,
                            int64_t v_rel_bytes,
                            int64_t slot_bytes,
                            int64_t total_staging_bytes,
                            int64_t kv_len,
                            double eps,
                            int64_t sync_mode = 0);

void dit_sp_direct_push_attn_out(const torch::Tensor& attn_out,
                                 const torch::Tensor& peer_staging,
                                 const torch::Tensor& peer_signals,
                                 int64_t rank,
                                 int64_t sp_size,
                                 int64_t phase,
                                 int64_t out_base_bytes,
                                 int64_t slot_bytes,
                                 int64_t total_staging_bytes,
                                 int64_t sync_mode = 0);

torch::Tensor dit_cfg_ipc_combine_euler(const torch::Tensor& sample,
                                        const torch::Tensor& local_noise,
                                        const torch::Tensor& delta_sigma,
                                        double cfg_scale,
                                        const torch::Tensor& peer_staging,
                                        const torch::Tensor& peer_signals,
                                        int64_t rank,
                                        int64_t slot_bytes,
                                        int64_t total_staging_bytes);

}  // namespace xllm::kernel::musa
