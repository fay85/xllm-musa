/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <torch/library.h>

#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/register/builtin.h"
#include "core/kernels/param.h"

namespace xllm {

namespace {

torch::Tensor causal_conv1d_decode_op(torch::Tensor x,
                                      torch::Tensor conv_state,
                                      torch::Tensor weight,
                                      torch::Tensor state_indices,
                                      torch::Tensor query_start_loc) {
  xllm::kernel::CausalConv1dUpdateParams params;
  params.x = std::move(x);
  params.conv_state = std::move(conv_state);
  params.weight = std::move(weight);
  params.conv_state_indices = std::move(state_indices);
  params.query_start_loc = std::move(query_start_loc);
  params.max_query_len = 1;
  CHECK_EQ(params.x.dim(), 2);
  CHECK_EQ(params.x.size(0), params.conv_state_indices->size(0));
  CHECK_EQ(params.query_start_loc->dim(), 1);
  CHECK_EQ(params.query_start_loc->numel(), params.x.size(0) + 1);
  // Providing output storage selects the native fused decode kernel instead
  // of the composed tensor reference path.
  torch::Tensor output = torch::empty(params.x.sizes(), params.x.options());
  return xllm::kernel::musa::causal_conv1d_update(params, output);
}

torch::Tensor causal_conv1d_prefill_op(const torch::Tensor& x,
                                       const torch::Tensor& weight,
                                       const torch::Tensor& conv_state,
                                       const torch::Tensor& state_indices,
                                       const torch::Tensor& has_initial_state,
                                       const torch::Tensor& cu_seqlens) {
  return kernel::musa::causal_conv1d_prefill(x,
                                             weight,
                                             conv_state,
                                             std::nullopt,
                                             cu_seqlens,
                                             state_indices,
                                             has_initial_state,
                                             /*silu_activation=*/true);
}

}  // namespace

void register_gdn_schemas(torch::Library& m) {
  m.def("gdn_gate_projection(Tensor input, Tensor weight) -> Tensor");
  m.def(
      "causal_conv1d_spec_verify(Tensor input, Tensor weight, Tensor(a!) "
      "state, Tensor state_indices, Tensor num_accepted_tokens, "
      "Tensor? read_indices=None, Tensor? has_initial_state=None) -> Tensor");
  m.def(
      "causal_conv1d_decode(Tensor x, Tensor(a!) conv_state, Tensor weight, "
      "Tensor state_indices, Tensor query_start_loc) -> "
      "Tensor");
  m.def(
      "causal_conv1d_prefill(Tensor x, Tensor weight, Tensor(a!) conv_state, "
      "Tensor state_indices, Tensor has_initial_state, Tensor cu_seqlens) -> "
      "Tensor");
  m.def(
      "gdn_prefill_conv_norm(Tensor input, Tensor weight, Tensor(a!) "
      "state, Tensor state_indices, Tensor has_initial_state, Tensor "
      "cu_seqlens, "
      "int key_heads) -> (Tensor, Tensor, Tensor)");
  m.def(
      "causal_conv1d_mtp_verify_direct(Tensor x, Tensor weight, "
      "Tensor(a!) conv_state, Tensor cache_indices, Tensor "
      "num_accepted_tokens, Tensor(b!) output, "
      "Tensor? read_cache_indices=None, Tensor? has_initial_state=None) "
      "-> ()");
  m.def(
      "causal_conv1d_mtp_verify_with_projection(Tensor x, Tensor weight, "
      "Tensor(a!) conv_state, Tensor cache_indices, Tensor "
      "num_accepted_tokens, "
      "Tensor(b!) output, Tensor proj_input, Tensor proj_weight, "
      "Tensor(c!) proj_output, Tensor? read_indices=None, "
      "Tensor? has_initial_state=None) -> ()");
}

void register_gdn_musa(torch::Library& m) {
  m.impl("gdn_gate_projection",
         TORCH_FN(xllm::kernel::musa::gdn_gate_projection));
  m.impl("causal_conv1d_spec_verify",
         TORCH_FN(xllm::kernel::musa::causal_conv1d_spec_verify));
  m.impl("causal_conv1d_decode", TORCH_FN(xllm::causal_conv1d_decode_op));
  m.impl("causal_conv1d_prefill", TORCH_FN(xllm::causal_conv1d_prefill_op));
  m.impl("gdn_prefill_conv_norm",
         TORCH_FN(xllm::kernel::musa::gdn_prefill_conv_norm));
  m.impl("causal_conv1d_mtp_verify_direct",
         TORCH_FN(xllm::kernel::musa::causal_conv1d_mtp_verify_direct));
  m.impl(
      "causal_conv1d_mtp_verify_with_projection",
      TORCH_FN(xllm::kernel::musa::causal_conv1d_mtp_verify_with_projection));
}

}  // namespace xllm
