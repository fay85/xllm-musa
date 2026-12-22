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
#include <utility>
#include <vector>

#include "core/kernels/musa/gdn_ops.h"
#include "core/kernels/musa/musa_ops_api.h"

namespace xllm {
namespace {

bool multi_tensor_pack_bytes_op(const std::vector<torch::Tensor>& srcs,
                                torch::Tensor packed_dst) {
  return kernel::musa::multi_tensor_pack_bytes(srcs, packed_dst);
}

bool multi_tensor_unpack_bytes_op(const torch::Tensor& packed_src,
                                  const std::vector<torch::Tensor>& dsts) {
  return kernel::musa::multi_tensor_unpack_bytes(packed_src, dsts);
}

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

torch::Tensor fp8_block_gemm_nt_op(const torch::Tensor& a,
                                   const torch::Tensor& a_scale,
                                   const torch::Tensor& b,
                                   const torch::Tensor& b_scale,
                                   torch::Tensor out) {
  return kernel::musa::gemm_fp8_nt_groupwise(
      a, b, a_scale, b_scale, out.scalar_type(), out);
}

std::tuple<bool, bool, bool, bool, std::vector<int64_t>>
musa_pcp_step_config_op() {
  const auto& cfg = kernel::musa::get_musa_pcp_step_config();
  return std::make_tuple(cfg.skip_pcp_gather,
                         cfg.pcp_input_is_sharded,
                         cfg.defer_pcp_state_sync,
                         cfg.is_final_prefill_chunk,
                         cfg.selected_token_idxes);
}

}  // namespace

namespace kernel::musa {

namespace {
thread_local MusaPcpStepConfig g_musa_pcp_step_config;
}  // namespace

const MusaPcpStepConfig& get_musa_pcp_step_config() {
  return g_musa_pcp_step_config;
}

ScopedMusaPcpStepConfig::ScopedMusaPcpStepConfig(MusaPcpStepConfig config)
    : previous_(std::move(g_musa_pcp_step_config)) {
  g_musa_pcp_step_config = std::move(config);
}

ScopedMusaPcpStepConfig::~ScopedMusaPcpStepConfig() {
  g_musa_pcp_step_config = std::move(previous_);
}

void register_qwen38_def(torch::Library& m) {
  m.def("musa_gdn_prefill_supported(int num_q_heads, int num_v_heads) -> bool",
        TORCH_FN(xllm::musa_gdn_prefill_supported_op));
  m.def(
      "musa_gdn_prefill(Tensor q, Tensor k, Tensor v, Tensor g, "
      "Tensor beta, Tensor? initial_state, Tensor? has_initial_state, "
      "Tensor cu_seqlens, int[] cu_seqlens_host, bool qk_normalized, "
      "Tensor(a!)? final_state_out=None) -> (Tensor, Tensor(a!))");
  m.def(
      "per_token_group_quant_fp8(Tensor input, int group_size) -> "
      "(Tensor, Tensor)");
  m.def(
      "multi_tensor_pack_bytes(Tensor[] srcs, Tensor(a!) packed_dst) -> bool");
  m.def(
      "multi_tensor_unpack_bytes(Tensor packed_src, Tensor(a!)[] dsts) -> "
      "bool");
  m.def(
      "fp8_block_gemm_nt(Tensor a, Tensor a_scale, Tensor b, Tensor b_scale, "
      "Tensor(a!) out) -> Tensor(a!)");
  m.def("musa_pcp_step_config() -> (bool, bool, bool, bool, int[])");
}

void register_qwen38_impl(torch::Library& m) {
  m.impl("multi_tensor_pack_bytes", TORCH_FN(xllm::multi_tensor_pack_bytes_op));
  m.impl("multi_tensor_unpack_bytes",
         TORCH_FN(xllm::multi_tensor_unpack_bytes_op));
  m.impl("musa_gdn_prefill", TORCH_FN(xllm::musa_gdn_prefill_op));
  m.impl("fp8_block_gemm_nt", TORCH_FN(xllm::fp8_block_gemm_nt_op));
  m.impl("per_token_group_quant_fp8",
         TORCH_FN(xllm::kernel::musa::per_token_group_quant_fp8));
}

void register_qwen38_composite(torch::Library& m) {
  m.impl("musa_pcp_step_config", TORCH_FN(xllm::musa_pcp_step_config_op));
}

}  // namespace kernel::musa
}  // namespace xllm
