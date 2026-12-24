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

#include "core/kernels/musa/register/qwen38.h"

#include <glog/logging.h>
#include <torch/library.h>
#include <torch/torch.h>

#include <cmath>
#include <optional>
#include <tuple>
#include <vector>

#include "core/kernels/musa/gdn_ops.h"
#include "core/kernels/musa/musa_ops_api.h"

namespace xllm {
namespace {

std::tuple<torch::Tensor, torch::Tensor> musa_gdn_prefill_op(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& g,
    const torch::Tensor& beta,
    const std::optional<torch::Tensor>& initial_state,
    const std::optional<torch::Tensor>& has_initial_state,
    const torch::Tensor& cu_seqlens,
    const std::vector<int64_t>& cu_seqlens_host,
    bool qk_normalized,
    const std::optional<torch::Tensor>& final_state_out) {
  CHECK_GE(cu_seqlens_host.size(), 2);
  const int64_t num_seqs = static_cast<int64_t>(cu_seqlens_host.size()) - 1;
  std::vector<int32_t> cu_i32;
  cu_i32.reserve(cu_seqlens_host.size());
  for (int64_t x : cu_seqlens_host) {
    cu_i32.push_back(static_cast<int32_t>(x));
  }

  torch::Tensor q4 = q.unsqueeze(0);
  torch::Tensor k4 = k.unsqueeze(0);
  torch::Tensor v4 = v.unsqueeze(0);
  torch::Tensor g4 = g.unsqueeze(0);
  torch::Tensor beta4 = beta.to(torch::kFloat32).unsqueeze(0);
  const torch::Device device = q.device();
  torch::Tensor core_attn_out = torch::empty_like(v4);
  const bool has_final_state_out =
      final_state_out.has_value() && final_state_out->defined();
  torch::Tensor final_state;
  if (has_final_state_out) {
    final_state = *final_state_out;
    CHECK(
        final_state.device() == device &&
        final_state.scalar_type() == torch::kFloat32 &&
        final_state.is_contiguous() && final_state.dim() == 4 &&
        final_state.size(0) == num_seqs && final_state.size(1) == v4.size(2) &&
        final_state.size(2) == v4.size(3) && final_state.size(3) == k4.size(3))
        << "musa_gdn_prefill final_state_out shape/dtype mismatch";
  } else {
    final_state = torch::empty(
        {num_seqs, v4.size(2), v4.size(3), k4.size(3)},
        torch::TensorOptions().dtype(torch::kFloat32).device(device));
  }

  kernel::musa::MateGatedDeltaRulePrefillParams batch_params;
  batch_params.q = q4;
  batch_params.k = k4;
  batch_params.v = v4;
  batch_params.g = g4;
  batch_params.beta = beta4;
  batch_params.scale =
      static_cast<float>(1.0 / std::sqrt(static_cast<double>(q4.size(3))));
  batch_params.use_qk_l2norm_in_kernel = !qk_normalized;
  batch_params.cu_seqlens = cu_seqlens;
  batch_params.cu_seqlens_host = cu_i32;
  if (initial_state.has_value() && initial_state->defined()) {
    batch_params.initial_state = initial_state;
  }
  if (has_initial_state.has_value() && has_initial_state->defined()) {
    batch_params.has_initial_state = has_initial_state;
  }
  if (core_attn_out.is_contiguous()) {
    batch_params.output = core_attn_out;
  }
  batch_params.final_state = final_state;

  torch::Tensor batch_out;
  torch::Tensor batch_final;
  std::tie(batch_out, batch_final) =
      kernel::musa::mate_gated_delta_rule_prefill(batch_params);
  if (!core_attn_out.is_contiguous() ||
      batch_out.data_ptr() != core_attn_out.data_ptr()) {
    core_attn_out.copy_(batch_out);
  }
  torch::Tensor final_state_result = batch_final;
  if (has_final_state_out) {
    if (batch_final.data_ptr() != final_state.data_ptr()) {
      final_state.copy_(batch_final);
    }
    final_state_result = final_state;
  } else if (initial_state.has_value() && initial_state->defined() &&
             batch_final.storage().is_alias_of(initial_state->storage())) {
    final_state_result = batch_final.clone();
  }
  return std::make_tuple(core_attn_out.squeeze(0), final_state_result);
}

bool musa_gdn_prefill_supported_op(int64_t num_q_heads, int64_t num_v_heads) {
  return kernel::musa::mate_gdn_prefill_available(
      num_q_heads, num_v_heads, torch::kBFloat16);
}

bool musa_gdn_mtp_ckpt_available_op(int64_t num_k_heads,
                                    int64_t num_v_heads,
                                    int64_t seq_len) {
  return kernel::musa::mate_gdn_mtp_checkpoint_module_available(
      num_k_heads, num_v_heads, torch::kBFloat16, seq_len);
}

torch::Tensor musa_gdn_mtp_verify_ckpt_op(
    const torch::Tensor& mixed_qkv,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& a_log,
    const torch::Tensor& dt_bias,
    const torch::Tensor& ssm_state,
    const torch::Tensor& checkpoint_read_indices,
    const torch::Tensor& checkpoint_write_indices,
    double scale) {
  CHECK_EQ(a.dim(), 3);
  CHECK_EQ(ssm_state.dim(), 4);
  CHECK_GE(mixed_qkv.dim(), 2);
  const int64_t requests = a.size(0);
  const int64_t width = a.size(1);
  const int64_t num_v_heads = a.size(2);
  const int64_t head_v_dim = ssm_state.size(2);
  const int64_t head_k_dim = ssm_state.size(3);
  CHECK_GT(head_v_dim, 0);
  CHECK_GT(head_k_dim, 0);
  const int64_t v_cols = num_v_heads * head_v_dim;
  const int64_t qkv_cols = mixed_qkv.size(-1);
  CHECK_GT(qkv_cols, v_cols);
  CHECK_EQ((qkv_cols - v_cols) % (2 * head_k_dim), 0);
  const int64_t qk_cols = (qkv_cols - v_cols) / 2;
  const int64_t num_k_heads = qk_cols / head_k_dim;
  const torch::Tensor flat = mixed_qkv.reshape({requests, width, -1});
  kernel::musa::MateGatedDeltaRuleMtpParams params;
  params.q = flat.narrow(/*dim=*/2, /*start=*/0, qk_cols)
                 .view({requests, width, num_k_heads, head_k_dim});
  params.k = flat.narrow(/*dim=*/2, /*start=*/qk_cols, qk_cols)
                 .view({requests, width, num_k_heads, head_k_dim});
  params.v =
      flat.narrow(/*dim=*/2, /*start=*/2 * qk_cols, num_v_heads * head_v_dim)
          .view({requests, width, num_v_heads, head_v_dim});
  params.A_log = a_log;
  params.a = a;
  params.dt_bias = dt_bias;
  params.b = b;
  params.state = ssm_state;
  params.state_indices = checkpoint_read_indices;
  params.checkpoint_state_indices = checkpoint_write_indices;
  params.output = torch::empty({requests, width, num_v_heads, head_v_dim},
                               mixed_qkv.options());
  params.num_k_heads = num_k_heads;
  params.num_v_heads = num_v_heads;
  params.head_k_dim = head_k_dim;
  params.head_v_dim = head_v_dim;
  params.scale = scale;
  return kernel::musa::mate_gated_delta_rule_mtp(params);
}

torch::Tensor fp8_block_gemm_nt_op(const torch::Tensor& a,
                                   const torch::Tensor& a_scale,
                                   const torch::Tensor& b,
                                   const torch::Tensor& b_scale,
                                   torch::Tensor out) {
  return kernel::musa::gemm_fp8_nt_groupwise(
      a, b, a_scale, b_scale, out.scalar_type(), out);
}

void rescore_top_logits_op(const torch::Tensor& input,
                           const torch::Tensor& weight,
                           torch::Tensor logits,
                           int64_t top_k) {
  kernel::musa::rescore_top_logits(input, weight, logits, top_k);
}

torch::Tensor row_argmax_op(const torch::Tensor& input,
                            const std::optional<torch::Tensor>& column_ids) {
  return kernel::musa::row_argmax(
      input, column_ids.has_value() ? *column_ids : torch::Tensor());
}

std::tuple<torch::Tensor, torch::Tensor> row_argmax_with_values_op(
    const torch::Tensor& input,
    const std::optional<torch::Tensor>& column_ids) {
  auto [values, indices] = kernel::musa::row_argmax_with_values(
      input, column_ids.has_value() ? *column_ids : torch::Tensor());
  return {values, indices};
}

}  // namespace

namespace kernel::musa {

void register_qwen38_def(torch::Library& m) {
  m.def("musa_gdn_prefill_supported(int num_q_heads, int num_v_heads) -> bool",
        TORCH_FN(xllm::musa_gdn_prefill_supported_op));
  m.def(
      "musa_gdn_mtp_ckpt_available(int num_k_heads, int num_v_heads, "
      "int seq_len) -> bool",
      TORCH_FN(xllm::musa_gdn_mtp_ckpt_available_op));
  m.def(
      "musa_gdn_mtp_verify_ckpt(Tensor mixed_qkv, Tensor a, Tensor b, "
      "Tensor a_log, Tensor dt_bias, Tensor(a!) ssm_state, "
      "Tensor checkpoint_read_indices, Tensor checkpoint_write_indices, "
      "float scale) -> Tensor");
  m.def(
      "musa_gdn_prefill(Tensor q, Tensor k, Tensor v, Tensor g, "
      "Tensor beta, Tensor? initial_state, Tensor? has_initial_state, "
      "Tensor cu_seqlens, int[] cu_seqlens_host, bool qk_normalized, "
      "Tensor(a!)? final_state_out=None) -> (Tensor, Tensor(a!))");
  m.def(
      "per_token_group_quant_fp8(Tensor input, int group_size) -> "
      "(Tensor, Tensor)");
  m.def(
      "fp8_block_gemm_nt(Tensor a, Tensor a_scale, Tensor b, Tensor b_scale, "
      "Tensor(a!) out) -> Tensor(a!)");
  m.def(
      "rescore_top_logits(Tensor input, Tensor weight, Tensor(a!) logits, "
      "int top_k=8) -> ()");
  m.def("row_argmax(Tensor input, Tensor? column_ids=None) -> Tensor");
  m.def(
      "row_argmax_with_values(Tensor input, Tensor? column_ids=None) -> "
      "(Tensor, Tensor)");
  m.def(
      "greedy_spec_accept(Tensor global_argmax, Tensor draft_token_ids) -> "
      "Tensor");
}

void register_qwen38_impl(torch::Library& m) {
  m.impl("musa_gdn_prefill", TORCH_FN(xllm::musa_gdn_prefill_op));
  m.impl("musa_gdn_mtp_verify_ckpt",
         TORCH_FN(xllm::musa_gdn_mtp_verify_ckpt_op));
  m.impl("fp8_block_gemm_nt", TORCH_FN(xllm::fp8_block_gemm_nt_op));
  m.impl("per_token_group_quant_fp8",
         TORCH_FN(xllm::kernel::musa::per_token_group_quant_fp8));
  m.impl("rescore_top_logits", TORCH_FN(xllm::rescore_top_logits_op));
  m.impl("row_argmax", TORCH_FN(xllm::row_argmax_op));
  m.impl("row_argmax_with_values", TORCH_FN(xllm::row_argmax_with_values_op));
  m.impl("greedy_spec_accept",
         TORCH_FN(xllm::kernel::musa::greedy_spec_accept));
}

}  // namespace kernel::musa
}  // namespace xllm
