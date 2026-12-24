/* Copyright 2025-2026 The xLLM Authors.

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

#include <torch/torch.h>

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "core/layers/mlu/mega_moe_executor.h"
#include "framework/model/model_args.h"
#include "framework/model/model_input_params.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "framework/state_dict/utils.h"
#include "layers/common/deep_ep.h"
#include "layers/common/fused_moe_base.h"
#include "layers/mlu/dense_mlp.h"
#include "layers/mlu/moe_gate.h"
#include "platform/device.h"
#include "util/tensor_helper.h"

namespace xllm {
class ModelContext;

namespace layer {

bool is_decode_all2all_batch(const ModelInputParams& input, int32_t dp_size);

class FusedMoEImpl : public torch::nn::Module {
 public:
  enum class InputLayout { REPLICATED, PARTITIONABLE };

  using RouteInfo = RoutedExperts::RouteInfo;

  FusedMoEImpl() = default;
  FusedMoEImpl(const ModelContext& context, const FusedMoEArgs& moe_args);
  FusedMoEImpl(const ModelArgs& model_args,
               const FusedMoEArgs& moe_args,
               const QuantArgs& quant_args,
               const ParallelArgs& parallel_args,
               const torch::TensorOptions& options,
               const std::shared_ptr<Stream>& routed_comm_stream,
               const std::shared_ptr<Stream>& shared_compute_stream,
               InputLayout layout = InputLayout::REPLICATED);

  void check_route(const torch::Tensor& hidden_states_2d,
                   const RouteInfo& route_info) const;
  RouteInfo prep_route(
      torch::Tensor& hidden_states,
      const std::optional<torch::Tensor>& input_ids = std::nullopt);
  // Full rows are replicated across TP and any inactive prefill CP ranks.
  RouteInfo route_replicated(
      const torch::Tensor& rows,
      const std::optional<torch::Tensor>& input_ids = std::nullopt);
  // Only this group holds copies of these rows (e.g. TP inside active CP).
  RouteInfo route_within_group(
      const torch::Tensor& rows,
      ProcessGroup* replicas,
      const std::optional<torch::Tensor>& input_ids = std::nullopt);
  bool has_shared_input_smooth() const {
    return experts_->has_shared_input_smooth();
  }
  std::optional<torch::Tensor> shared_input_smooth() const {
    if (!experts_->has_shared_input_smooth() ||
        !experts_->input_smooth().defined()) {
      return std::nullopt;
    }
    return experts_->input_smooth().select(0, 0);
  }
  bool are_experts_loaded() const { return experts_->are_weights_loaded(); }
  void verify_shared_weights(const std::string& prefix) const {
    if (shared_.mlp) {
      shared_.mlp->verify_loaded_weights(prefix);
    }
  }
  // Each row carries H signed bytes followed by the four bytes of its FP32
  // scale.
  torch::Tensor pack_quantized_input(const torch::Tensor& rows,
                                     ProcessGroup* replicas = nullptr) const;
  torch::Tensor forward_packed_input(const torch::Tensor& packed,
                                     const RouteInfo& route,
                                     torch::ScalarType output_dtype);
  torch::Tensor forward_quantized_experts(const torch::Tensor& hidden_int8,
                                          const torch::Tensor& scales,
                                          const RouteInfo& route,
                                          torch::ScalarType output_dtype);
  // Run the local routed experts on globally ordered rows. Shared experts
  // consume the original floating-point input on the owning DP rank.
  torch::Tensor forward_quantized_rows(const torch::Tensor& rows,
                                       const RouteInfo& route);
  // A successful local DP execution includes shared experts and reduction.
  // On unsupported layouts no collective has been submitted.
  std::optional<torch::Tensor> try_forward_dp_local(
      const torch::Tensor& rows,
      const std::vector<int32_t>& counts);
  // Gather unique DP x TP rows and reduce expert contributions before slicing
  // the owning DP rank's output.
  torch::Tensor forward_dp(
      const torch::Tensor& hidden_states,
      const ModelInputParams& input,
      const std::optional<RouteInfo>& selected = std::nullopt,
      const std::optional<torch::Tensor>& input_ids = std::nullopt);
  static torch::Tensor pack_route(const RouteInfo& route);
  static RouteInfo unpack_route(const torch::Tensor& packed);
  torch::Tensor forward_experts(
      const torch::Tensor& hidden_states,
      bool enable_all2all_communication,
      const std::optional<RouteInfo>& route_info = std::nullopt,
      const std::optional<torch::Tensor>& input_ids = std::nullopt);
  // Dispatch unique rows of a replicated decode input, then restore its order.
  torch::Tensor forward_decode_shard(
      const torch::Tensor& rows,
      const std::optional<RouteInfo>& selected,
      const std::optional<torch::Tensor>& input_ids);
  torch::Tensor dispatch_and_gather(
      const torch::Tensor& rows,
      ProcessGroup* replicas,
      const std::optional<RouteInfo>& selected = std::nullopt,
      const std::optional<torch::Tensor>& input_ids = std::nullopt);
  torch::Tensor forward_shared(const torch::Tensor& hidden_states);
  bool use_decode_all2all(const ModelInputParams& input) const;
  // Each EP rank supplies its unique rows and the same per-rank row counts.
  torch::Tensor forward_partitioned_experts(
      const torch::Tensor& hidden_states,
      const std::vector<int32_t>& rows_per_rank,
      const std::optional<torch::Tensor>& input_ids = std::nullopt);
  torch::Tensor forward(const torch::Tensor& hidden_states,
                        const ModelInputParams& input_params);
  virtual void load_state_dict(const StateDict& state_dict);
  void verify_loaded_weights() const;
  bool has_shared() const { return static_cast<bool>(shared_.mlp); }
  ProcessGroup* shared_pg() const { return shared_pg_; }
  Stream* shared_stream() const { return shared_stream_.get(); }
  Stream* routed_stream() const { return routed_stream_.get(); }

 private:
  std::optional<torch::Tensor> try_forward_direct(
      const torch::Tensor& hidden_states,
      const std::optional<RouteInfo>& route);
  ProcessGroup* replicated_group() const;
  RouteInfo route_shard(const torch::Tensor& rows,
                        int64_t offset,
                        int64_t count,
                        const std::optional<torch::Tensor>& input_ids);
  void init_decode_all2all();
  torch::Tensor forward_prefill_all2all(
      const torch::Tensor& hidden_states,
      int64_t max_rows,
      const std::optional<torch::Tensor>& input_ids);
  torch::Tensor forward_gathered_experts(
      const torch::Tensor& hidden_states,
      const std::vector<int32_t>& rows_per_rank,
      const std::optional<torch::Tensor>& input_ids);

 private:
  using SelectedExpertInfo = RoutedExperts::SelectedExpertInfo;
  torch::Tensor forward_experts_base(
      const torch::Tensor& hidden_states,
      const std::optional<RouteInfo>& route_info,
      const std::optional<torch::Tensor>& input_ids);

  void final_comm_allreduce(torch::Tensor& final_hidden_states,
                            const torch::Tensor& hidden_states,
                            const std::vector<int32_t>& dp_rows = {});

  // ===== All2All path methods (DeepEP communication mode) =====
  // A DeepEP handle with its buffers and the receive views carved from them.
  struct All2AllChannel {
    DeepEP deep_ep{nullptr};
    DeepEPBuffer buffer;
    DeepEPParams params;
    torch::Tensor recv_head;
    torch::Tensor recv_tail;
  };

  All2AllChannel make_all2all_channel(int64_t token_capacity) const;

  void select_experts_all2all(const torch::Tensor& hidden_states_2d,
                              const torch::Tensor& reduce_weight,
                              const torch::Tensor& expert_id,
                              SelectedExpertInfo& selected_expert_info,
                              All2AllChannel& channel);

  torch::Tensor forward_experts_all2all(
      const torch::Tensor& hidden_states,
      const std::optional<RouteInfo>& route_info,
      const std::optional<torch::Tensor>& input_ids,
      All2AllChannel& channel,
      int64_t global_rows_bound = 0);

  // Result structure for combine_step
  struct CombineResult {
    torch::Tensor output;
    torch::Tensor shared_expert_output;
  };

  CombineResult combine_step(const torch::Tensor& gemm2_out,
                             const torch::Tensor& gather_by_rank_index,
                             const torch::Tensor& token_sum,
                             const torch::Tensor& shared_gate_up,
                             const torch::Tensor& hidden_states,
                             int64_t num_token_expand,
                             All2AllChannel& channel);

  RouteInfo get_route(torch::Tensor& hidden_states_2d,
                      bool enable_all2all_communication,
                      const std::optional<RouteInfo>& route_info,
                      const std::optional<torch::Tensor>& input_ids);
  int64_t num_total_experts_;
  int64_t topk_;
  int64_t hidden_size_;
  int64_t n_shared_experts_;
  bool enable_result_reduction_;
  bool use_a8_quant_;
  bool enable_mega_moe_ = false;
  bool is_qwen4_model_ = false;

  // Deep EP related parameters
  All2AllChannel decode_channel_;
  All2AllChannel prefill_channel_;

  // Model-scoped streams for the final communication/shared-expert overlap.
  std::shared_ptr<Stream> shared_stream_;
  std::shared_ptr<Stream> routed_stream_;
  xllm::Device device_;

 protected:
  const ParallelArgs& parallel_args() const { return parallel_args_; }
  MoEGate gate_{nullptr};

  SharedExpert shared_;
  std::unique_ptr<RoutedExperts> experts_;

 private:
  std::optional<MegaMoeExecutor> mega_;
  ParallelArgs parallel_args_;
  torch::TensorOptions options_;
  ProcessGroup* tp_pg_;
  ProcessGroup* shared_pg_ = nullptr;
};
// Dummy routes have zero weight and distinct IDs to bound each expert's load.
void fill_padding_route(FusedMoEImpl::RouteInfo& route, int64_t valid_rows);

TORCH_MODULE(FusedMoE);

}  // namespace layer
}  // namespace xllm
