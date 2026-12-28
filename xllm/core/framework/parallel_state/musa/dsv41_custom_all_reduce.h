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
#include <optional>
#include <string>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <tuple>
#include <utility>
#include <vector>

namespace xllm {

class ProcessGroup;

class Dsv41MusaCustomAllReduce final {
 public:
  Dsv41MusaCustomAllReduce(int32_t rank,
                           int32_t world_size,
                           std::string group_name,
                           const torch::Device& device,
                           c10::intrusive_ptr<c10d::Store> store);
  ~Dsv41MusaCustomAllReduce();

  Dsv41MusaCustomAllReduce(const Dsv41MusaCustomAllReduce&) = delete;
  Dsv41MusaCustomAllReduce& operator=(const Dsv41MusaCustomAllReduce&) = delete;

  bool enabled() const { return enabled_; }

  // Returns the maximum row count supported by fused AR+mHC kernels for
  // hidden_size under the active frozen custom AR policy and topology, or 0
  // when fused AR+mHC is unavailable.
  int64_t fused_mhc_max_rows(int64_t hidden_size) const;

  std::optional<torch::Tensor> allreduce(
      torch::Tensor& input,
      const std::optional<torch::Tensor>& output = std::nullopt);

  std::optional<torch::Tensor> allreduce_tp(torch::Tensor& input);

  std::optional<torch::Tensor> allgather(
      torch::Tensor& input,
      const std::optional<torch::Tensor>& output = std::nullopt);

  std::optional<std::pair<torch::Tensor, torch::Tensor>>
  allreduce_mhc_post_norm(torch::Tensor& input,
                          const std::optional<torch::Tensor>& opt_addend,
                          const torch::Tensor& residual,
                          const torch::Tensor& h_post,
                          const torch::Tensor& h_comb,
                          const std::optional<torch::Tensor>& h_pre,
                          const std::optional<torch::Tensor>& norm_w,
                          double eps);

  std::optional<std::pair<torch::Tensor, torch::Tensor>> w4a8_combine_ar_mhc(
      const torch::Tensor& expert_output,
      const torch::Tensor& expert_ids,
      const torch::Tensor& route_rows,
      const torch::Tensor& route_weights,
      int64_t first_expert,
      const std::optional<torch::Tensor>& opt_addend,
      const torch::Tensor& residual,
      const torch::Tensor& h_post,
      const torch::Tensor& h_comb,
      const std::optional<torch::Tensor>& h_pre,
      const std::optional<torch::Tensor>& norm_w,
      double eps);

  bool allgather_argmax(torch::Tensor& packed_in,
                        torch::Tensor& prev_out,
                        torch::Tensor& tokens_out,
                        int64_t step_col);

  void finalize_graph_buffers();
  friend void finalize_dsv41_custom_allreduce_graphs();

 private:
  bool can_use_fused_mhc() const;
  bool should_use(const torch::Tensor& input) const;
  std::optional<torch::Tensor> allreduce_in_slices(torch::Tensor& input);
  void init();
  std::vector<int64_t> create_shared_buffer(int64_t size_in_bytes,
                                            const std::string& name);
  std::vector<uint8_t> tensor_to_bytes(const torch::Tensor& tensor) const;
  torch::Tensor bytes_to_tensor(const std::vector<uint8_t>& bytes) const;
  std::vector<uint8_t> serialize_graph_metadata(
      const std::vector<int64_t>& handles,
      const std::vector<int64_t>& offsets) const;
  std::tuple<std::vector<int64_t>, std::vector<int64_t>>
  deserialize_graph_metadata(const std::vector<uint8_t>& bytes) const;

  int32_t rank_ = 0;
  int32_t world_size_ = 0;
  std::string group_name_;
  torch::Device device_;
  c10::intrusive_ptr<c10d::Store> store_;

  bool disable_custom_ar_ = false;
  bool enabled_ = false;
  bool enable_tp_allreduce_ = false;
  bool enable_graph_two_shot_ = false;
  bool fully_connected_ = true;
  int64_t max_size_bytes_ = 32 * 1024 * 1024;
  int32_t agreed_mp_count_ = 56;
  int64_t custom_ar_handle_ = 0;
  std::vector<int64_t> meta_ptrs_;
  std::vector<int64_t> buffer_ptrs_;
  torch::Tensor rank_data_;
  int64_t graph_capture_generation_ = 0;
};

// Detects DeepSeek-V4 / V4.1 checkpoints from config.json model_type (even on
// 1P1D Prefill nodes that omit speculative decoding config), falling back to
// SpeculativeConfig when the model directory is unavailable.
bool should_use_dsv41_custom_all_reduce();

// Selects Dsv41MusaCustomAllReduce vs MusaCustomAllReduce and verifies
// cross-rank consensus via store_ before either backend allocates IPC buffers.
bool verify_and_select_dsv41_tp_custom_ar(
    const c10::intrusive_ptr<c10d::Store>& store,
    int32_t rank,
    int32_t rank_size);

std::optional<torch::Tensor> dsv41_allreduce_tp_custom(
    ProcessGroup* process_group,
    torch::Tensor& input);

std::optional<torch::Tensor> dsv41_allgather_custom(
    ProcessGroup* process_group,
    torch::Tensor& input,
    const std::optional<torch::Tensor>& output = std::nullopt);

std::optional<std::pair<torch::Tensor, torch::Tensor>>
dsv41_allreduce_mhc_post_norm_custom(
    ProcessGroup* process_group,
    torch::Tensor& input,
    const std::optional<torch::Tensor>& opt_addend,
    const torch::Tensor& residual,
    const torch::Tensor& h_post,
    const torch::Tensor& h_comb,
    const std::optional<torch::Tensor>& h_pre,
    const std::optional<torch::Tensor>& norm_w,
    double eps);

std::optional<std::pair<torch::Tensor, torch::Tensor>>
dsv41_w4a8_combine_ar_mhc_custom(ProcessGroup* process_group,
                                 const torch::Tensor& expert_output,
                                 const torch::Tensor& expert_ids,
                                 const torch::Tensor& route_rows,
                                 const torch::Tensor& route_weights,
                                 int64_t first_expert,
                                 const std::optional<torch::Tensor>& opt_addend,
                                 const torch::Tensor& residual,
                                 const torch::Tensor& h_post,
                                 const torch::Tensor& h_comb,
                                 const std::optional<torch::Tensor>& h_pre,
                                 const std::optional<torch::Tensor>& norm_w,
                                 double eps);

int64_t dsv41_fused_mhc_max_rows_custom(ProcessGroup* process_group,
                                        int64_t hidden_size);

bool dsv41_allgather_argmax_custom(ProcessGroup* process_group,
                                   torch::Tensor& packed_in,
                                   torch::Tensor& prev_out,
                                   torch::Tensor& tokens_out,
                                   int64_t step_col);

void finalize_dsv41_custom_allreduce_graphs();

}  // namespace xllm
