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
#include <tuple>

namespace xllm::kernel::mlu::bangc {

enum class GdnGateType : int32_t {
  SIGMOID = 0,
  SILU = 1,
};

enum class GdnPhase : int32_t {
  DECODE = 0,
  VERIFY = 1,
  PREFILL = 2,
  MIXED = 3,
};

// Owns packed MLU weights and precomputed dispatch descriptors for a single
// Gated Delta Net layer shard on mtp_592. Plain data aggregate only.
struct GdnCommWeights {
  torch::Tensor in_proj_all_w;     // [C + V + 2*Hv, D] BF16
  torch::Tensor in_proj_all_w_t;   // [D, C + V + 2*Hv] BF16
  torch::Tensor in_proj_qkvz_w;    // [C + V, D] BF16
  torch::Tensor in_proj_qkvz_w_t;  // [D, C + V] BF16
  torch::Tensor o_proj_w;          // [D, V] BF16
  torch::Tensor o_proj_w_t;        // [V, D] BF16
  torch::Tensor w_ba_packed;       // optional WRAM-packed [N_ba, D] BF16
  torch::Tensor w_ba_rm;           // optional row-major [64, D] BF16 for Mega
  torch::Tensor w_qkvz_packed;     // optional Small-T packed QKVZ BF16
  torch::Tensor w_b_packed;        // optional Small-T packed B (or BA) BF16
  torch::Tensor w_a_packed;        // optional Small-T packed A BF16
  torch::Tensor w_o_packed;        // optional Small-T packed o_proj BF16
  torch::Tensor w_qkvz_t128;       // optional T128/T256 packed QKVZ BF16
  torch::Tensor conv_w;            // [C, 4] BF16
  torch::Tensor conv_w_t;          // [4, C] BF16
  torch::Tensor a_log;             // [Hv] BF16 or FP32
  torch::Tensor dt_bias;           // [Hv] BF16 or FP32
  torch::Tensor norm_w;            // [128] BF16 or FP32

  int32_t hidden_size = 0;
  int32_t conv_channels = 0;
  int32_t value_size = 0;
  int32_t key_heads = 0;
  int32_t value_heads = 0;
  int32_t proj_stride = 0;
  int32_t qkvz_stride = 0;
  int32_t gate_id = 0;
  int32_t wflags = 0;
  int32_t can_small_t = 0;
  int32_t lnip_k_blk = 0;
  int32_t ba_combined = 0;
  int32_t t128_k_blk = 0;
  int32_t can_try_p1 = 0;
};

// Returns true if the given MLU device supports the mtp_592 Union8 BangC GDN
// kernels.
bool gdn_is_supported(const torch::Device& device);

// Host-only checks for GDN head configuration, caches, and phase metadata.
bool gdn_supports_heads(int64_t key_heads,
                        int64_t value_heads,
                        int64_t key_dim,
                        int64_t value_dim);

void check_gdn_cache(const torch::Tensor& ssm_cache,
                     const torch::Device& device,
                     int64_t value_heads);

void check_gdn_prefill_metadata(const torch::Tensor& tokens_tensor,
                                int64_t requests,
                                const torch::Tensor& has_initial,
                                const torch::Tensor& cu_seqlens,
                                const torch::Tensor& chunk_indices);

void check_gdn_spec_metadata(const torch::Tensor& tokens_tensor,
                             int64_t requests,
                             int64_t width,
                             const torch::Tensor& cu_seqlens,
                             const torch::Tensor& num_accepted);

// Packs only the Conv1D / GDN recurrence / gated-norm weights needed when
// in_proj and out_proj are executed externally (e.g. W8A8 quantized linear).
GdnCommWeights pack_gdn_recurrence_weights(const torch::Tensor& conv1d_w,
                                           const torch::Tensor& a_log,
                                           const torch::Tensor& dt_bias,
                                           const torch::Tensor& norm_w,
                                           int64_t hidden_size,
                                           int64_t key_heads,
                                           int64_t value_heads,
                                           GdnGateType gate_type);

// Offline packs sharded GDN layer weights into mtp_592-optimal layouts.
// input_norm_w is intentionally passed dynamically to gdn_comm_forward so the
// GDN module does not need to duplicate the decoder layer's input_layernorm.
GdnCommWeights pack_gdn_comm_weights(const torch::Tensor& in_proj_qkv_w,
                                     const torch::Tensor& in_proj_z_w,
                                     const torch::Tensor& in_proj_b_w,
                                     const torch::Tensor& in_proj_a_w,
                                     const torch::Tensor& o_proj_w,
                                     const torch::Tensor& conv1d_w,
                                     const torch::Tensor& a_log,
                                     const torch::Tensor& dt_bias,
                                     const torch::Tensor& norm_w,
                                     int64_t key_heads,
                                     int64_t value_heads,
                                     GdnGateType gate_type);

// Shared by the GDN layers of one model forward. All data-dependent choices
// remain on the device and are re-evaluated on every graph replay.
class GdnDecodePlan final {
 public:
  bool try_normalize(const torch::Tensor& raw_reads,
                     const torch::Tensor& raw_writes,
                     int64_t capacity,
                     torch::Tensor& reads,
                     torch::Tensor& writes);

  torch::Tensor prepare(const torch::Tensor& reads,
                        const torch::Tensor& writes,
                        torch::Tensor& conv,
                        torch::Tensor& state);

  // Ensures device conflict detection is prepared without launching the
  // standalone staging kernel. Used by decode kernels that stage conflicts
  // inline in their prologue.
  std::tuple<torch::Tensor, torch::Tensor> prepare_inline(
      const torch::Tensor& reads,
      const torch::Tensor& writes);

 private:
  torch::Tensor reads_;
  torch::Tensor writes_;
  torch::Tensor conflict_;
  torch::Tensor effective_reads_;
};

// Unified communication-to-communication BangC GDN forward on mtp_592:
//   - With input_norm_w: fuses stages 0 -> 6 (GemmaRMSNorm + residual +
//     projections + Conv1D + SiLU + GDN + Gated RMSNorm + o_proj_local) and
//     returns {out, residual_out}. When residual is std::nullopt (layer 0),
//     residual_out equals x.
//   - Without input_norm_w: fuses stages 1 -> 6 (skipping stage 0) and returns
//     {out, std::nullopt}.
// Padding slots (slot <= 0) leave conv_cache and ssm_cache untouched and emit
// zeros in out.
std::tuple<torch::Tensor, std::optional<torch::Tensor>> gdn_comm_forward(
    const torch::Tensor& x,
    const std::optional<torch::Tensor>& residual,
    const std::optional<torch::Tensor>& input_norm_w,
    double rms_norm_eps,
    const GdnCommWeights& weights,
    torch::Tensor conv_cache,
    torch::Tensor ssm_cache,
    const torch::Tensor& conv_indices,
    const torch::Tensor& slots,
    const std::optional<torch::Tensor>& starts,
    const std::optional<torch::Tensor>& accepted,
    const std::optional<torch::Tensor>& initial,
    GdnPhase phase,
    int32_t fixed_query = 0,
    const std::optional<torch::Tensor>& starts_cpu = std::nullopt,
    const torch::Tensor& decode_read_indices = {});

// Executes BangC GDN stages 3 -> 5 (Conv1D + SiLU + GDN recurrence + gated
// RMSNorm) on pre-projected BF16 [T, *] tensors and returns BF16 y [T, V].
torch::Tensor gdn_recurrence_forward(
    const torch::Tensor& qkv,
    const torch::Tensor& z,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const GdnCommWeights& weights,
    torch::Tensor conv_cache,
    torch::Tensor ssm_cache,
    const torch::Tensor& conv_indices,
    const torch::Tensor& slots,
    const std::optional<torch::Tensor>& starts,
    const std::optional<torch::Tensor>& accepted,
    const std::optional<torch::Tensor>& initial,
    GdnPhase phase,
    int32_t fixed_query = 0,
    const std::optional<torch::Tensor>& starts_cpu = std::nullopt,
    const torch::Tensor& decode_read_indices = {});

// Returns true if gdn_recurrence_quant_forward can execute the fused decode
// recurrence + per-token symmetric INT8 quantization kernel.
bool supports_gdn_recurrence_quant(const GdnCommWeights& weights,
                                   int64_t batch_size,
                                   GdnPhase phase,
                                   int32_t fixed_query,
                                   const torch::Tensor& smooth);

// Executes BangC GDN decode stages 3 -> 5 fused with per-token symmetric INT8
// quantization (optional FP32 smooth) and returns {y_q [B, V] int8, y_scale
// [B] fp32}. When conflict_flag is defined, stages any read/write slot
// conflicts inline without a separate staging kernel launch.
std::tuple<torch::Tensor, torch::Tensor> gdn_recurrence_quant_forward(
    const torch::Tensor& qkv,
    const torch::Tensor& z,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const GdnCommWeights& weights,
    torch::Tensor conv_cache,
    torch::Tensor ssm_cache,
    const torch::Tensor& conv_indices,
    const torch::Tensor& slots,
    const std::optional<torch::Tensor>& accepted,
    const std::optional<torch::Tensor>& initial,
    const torch::Tensor& smooth,
    const torch::Tensor& decode_read_indices = {},
    const torch::Tensor& conflict_flag = {});

// Fused W8A8 in_proj_qkvz (INT8) + in_proj_ba (BF16) for decode batches.
bool supports_gdn_w8a8_inproj(const torch::Tensor& x,
                              const torch::Tensor& w_qkvz,
                              const torch::Tensor& w_qkvz_scale,
                              const torch::Tensor& smooth,
                              const torch::Tensor& w_ba);

std::tuple<torch::Tensor, torch::Tensor> gdn_w8a8_inproj_forward(
    const torch::Tensor& x,
    const torch::Tensor& w_qkvz,
    const torch::Tensor& w_qkvz_scale,
    const torch::Tensor& smooth,
    const torch::Tensor& w_ba);

// CP transposes projected heads before the fused convolution and recurrence.
torch::Tensor gdn_prefill_heads(const torch::Tensor& qkv,
                                const torch::Tensor& z,
                                const torch::Tensor& a,
                                const torch::Tensor& b,
                                const GdnCommWeights& weights,
                                torch::Tensor conv,
                                torch::Tensor state,
                                const torch::Tensor& slots,
                                const torch::Tensor& starts,
                                const torch::Tensor& initial);

}  // namespace xllm::kernel::mlu::bangc
