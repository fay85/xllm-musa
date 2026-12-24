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
#include <optional>
#include <vector>

namespace xllm::kernel::mlu::bangc {

enum class MegaMoeDtype : int32_t {
  BF16 = 0,
  W8A8 = 1,
  W4A8 = 2,
};

enum class MegaGateScoring : int32_t {
  SIGMOID = 0,
  SOFTMAX = 1,
};

// Checks device capability and router gate geometry.
bool supports_mega_gate(torch::Device device,
                        int64_t hidden_size,
                        int64_t num_total_experts,
                        int64_t topk);

// Checks device capability and the routed expert geometry.
bool supports_mega_moe(torch::Device device,
                       int64_t hidden_size,
                       int64_t intermediate_size,
                       int64_t num_total_experts,
                       int64_t num_experts_per_rank,
                       int64_t topk,
                       int64_t ep_size,
                       MegaMoeDtype dtype,
                       int64_t w4_group_size = 0);

// Stage 1 (pre-AllGather): Router GEMM + Sigmoid/Softmax TopK + optional INT8
// smooth-quant + single-AllGather wire packing + pad-tail zeroing.
// Returns `packed_local` of shape [T_pad, wire_cols] (FP32).
torch::Tensor mega_gate_forward(
    const torch::Tensor& x_local,
    const torch::Tensor& gate_w,
    const std::optional<torch::Tensor>& score_bias,
    const std::optional<torch::Tensor>& input_smooth,
    int64_t t_pad,
    int64_t topk,
    MegaGateScoring scoring,
    bool norm_topk_prob,
    float route_scale,
    bool quantized);

// Direct routing keeps the original input and needs no AllGather payload.
struct MegaGateRoutes {
  torch::Tensor reduce_weight;  // [T, K] FP32
  torch::Tensor expert_id;      // [T, K] INT32
};

MegaGateRoutes mega_gate_direct(const torch::Tensor& x_local,
                                const torch::Tensor& gate_w,
                                const std::optional<torch::Tensor>& score_bias,
                                int64_t topk,
                                MegaGateScoring scoring,
                                bool norm_topk_prob,
                                float route_scale,
                                bool quantized);

struct MegaGateDispatchOutput {
  torch::Tensor reduce_weight;  // [T_local, K] FP32
  torch::Tensor combine_idx;    // [T_local * K] INT32
  torch::Tensor token_count;    // [E] INT32
};

// Fused All2All Pre-Dispatch kernel:
//   gate_proj + TopK + moe_gen_idx + smooth_quant/expand -> DeepEP send buffer.
// Writes directly into dispatch_out ([T_local * K, dispatch_bytes]) and returns
// (reduce_weight, combine_idx, token_count) with zero D2H sync (MLU Graph
// safe).
// dispatch_out must not alias any input tensor; score_bias requires SIGMOID
// with finite values.
MegaGateDispatchOutput mega_gate_dispatch(
    const torch::Tensor& x_local,
    const torch::Tensor& gate_w,
    const std::optional<torch::Tensor>& score_bias,
    const std::optional<torch::Tensor>& input_smooth,
    torch::Tensor& dispatch_out,
    int64_t topk,
    MegaGateScoring scoring,
    bool norm_topk_prob,
    float route_scale,
    bool quantized);

// Standalone fused Shared Expert MLP (BF16 or W8A8, optional sigmoid gate).
torch::Tensor shared_expert_forward(
    const torch::Tensor& x_local,
    const torch::Tensor& sh_w13,
    const std::optional<torch::Tensor>& sh_w13_scale,
    const torch::Tensor& sh_w2,
    const std::optional<torch::Tensor>& sh_w2_scale,
    const std::optional<torch::Tensor>& sh_input_smooth,
    const std::optional<torch::Tensor>& sh_act_smooth,
    const std::optional<torch::Tensor>& sh_gate_w,
    bool quantized,
    bool concurrent_allreduce = false);

struct MegaMoeForwardParams {
  // Local input tokens [T_local, D] BF16 (may have T_local == 0).
  torch::Tensor x_local;
  // Shared input smooth [D] FP32 (required only for direct_unpacked quantized).
  std::optional<torch::Tensor> input_smooth;

  // Packed wire mode (direct_unpacked == false):
  //   gathered_packed: [gathered_rows, wire_cols] FP32 (single AllGather
  //   output) packed_local:    optional [T_pad, wire_cols] FP32 (defaults to
  //   ep_rank slice
  //                    of gathered_packed when omitted).
  std::optional<torch::Tensor> gathered_packed;
  std::optional<torch::Tensor> packed_local;

  // Direct unpacked mode (direct_unpacked == true):
  std::optional<torch::Tensor> direct_x;    // [T_global, D] BF16
  std::optional<torch::Tensor> direct_rw;   // [T_global, K] FP32
  std::optional<torch::Tensor> direct_eid;  // [T_global, K] INT32

  // Routed expert weights (local EP shard [E_loc, ...]):
  torch::Tensor w13;
  std::optional<torch::Tensor> w13_scale;
  std::optional<torch::Tensor> act_smooth;
  torch::Tensor w2;
  std::optional<torch::Tensor> w2_scale;

  // Optional Shared Expert weights (if `sh_w13` is defined and
  // `external_sh_out` is unset, SharedMLP is fused into Stage 2; if neither is
  // set, Stage 2 runs routed experts only).
  std::optional<torch::Tensor> sh_w13;
  std::optional<torch::Tensor> sh_w13_scale;
  std::optional<torch::Tensor> sh_w2;
  std::optional<torch::Tensor> sh_w2_scale;
  std::optional<torch::Tensor> sh_input_smooth;
  std::optional<torch::Tensor> sh_act_smooth;
  std::optional<torch::Tensor> sh_gate_w;
  std::optional<torch::Tensor> external_sh_out;

  // Valid token counts per EP rank (length == ep_size <= 8 for packed mode).
  std::vector<int32_t> row_tokens;

  MegaMoeDtype dtype = MegaMoeDtype::BF16;
  int64_t ep_size = 1;
  int64_t ep_rank = 0;
  int64_t t_pad = 0;
  int64_t num_total_experts = 0;
  int64_t topk = 0;
  int64_t w4_group_size = 0;
  bool direct_unpacked = false;
};

// Unpacks the single-AllGather packed wire buffer into contiguous
// [T_global, ...] tensors (x, optional scale, reduce_weight, expert_id)
// without padding rows.
struct MegaWireUnpacked {
  torch::Tensor x;
  std::optional<torch::Tensor> scale;
  torch::Tensor reduce_weight;
  torch::Tensor expert_id;
};

MegaWireUnpacked mega_wire_unpack(
    const torch::Tensor& gathered_packed,
    const std::optional<torch::Tensor>& packed_local,
    const std::vector<int32_t>& row_tokens,
    int64_t ep_size,
    int64_t ep_rank,
    int64_t t_pad,
    int64_t hidden_size,
    int64_t topk,
    bool quantized);

// Stage 2 (post-AllGather / pre-ReduceScatter):
// Unpack + CSR + Routed Experts (BF16/W8A8/W4A8) + optional Shared Expert +
// Combine + Re-pad. Single Union8 macro-kernel on Decode (T_global <= 256,
// T_local <= 64, gathered_rows <= 256), fused multi-kernel pipeline on Prefill.
torch::Tensor mega_moe_forward(const MegaMoeForwardParams& params);

// Pre-expanded expert-sorted routed FFN (e.g. DeepEP All2All post-dispatch).
// Takes contiguous expert-grouped activations [M_cap, D] (BF16 or INT8 with
// [M_cap] FP32 scale) and per-local-expert counts [E_loc] INT32 on MLU,
// computes SwiGLU + W2 on-device with zero D2H sync (MLU-Graph safe), and
// returns [M_cap, D] BF16 (first sum(token_count) rows populated).
struct MegaMoeExpandedParams {
  torch::Tensor x;                       // [M_cap, D] BF16 or INT8
  std::optional<torch::Tensor> x_scale;  // [M_cap] FP32 (W8A8/W4A8)
  torch::Tensor token_count;             // [E_loc] INT32 on MLU
  torch::Tensor w13;                     // [E_loc, 2*I, D] or [E_loc, 2*I, D/2]
  std::optional<torch::Tensor>
      w13_scale;  // W8A8: [E_loc, 2*I], W4A8: [G_D, E_loc, 2*I]
  std::optional<torch::Tensor> act_smooth;  // optional [E_loc, I] FP32
  torch::Tensor w2;                         // [E_loc, D, I] or [E_loc, D, I/2]
  std::optional<torch::Tensor>
      w2_scale;  // W8A8: [E_loc, D], W4A8: [G_I, E_loc, D]
  MegaMoeDtype dtype = MegaMoeDtype::BF16;
  int64_t w4_group_size = 0;
  // Optional upper-bound token hint (total tokens across EP ranks before topk
  // expansion) used to pick W4A8 decode vs prefill without D2H sync; 0 uses
  // M_cap.
  int64_t max_tokens_hint = 0;
};

bool supports_mega_moe_expanded(torch::Device device,
                                int64_t hidden_size,
                                int64_t intermediate_size,
                                int64_t num_experts_per_rank,
                                MegaMoeDtype dtype,
                                int64_t w4_group_size = 0);

torch::Tensor mega_moe_expanded_forward(const MegaMoeExpandedParams& params);

}  // namespace xllm::kernel::mlu::bangc
