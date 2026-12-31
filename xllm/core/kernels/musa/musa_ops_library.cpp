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

// Registers torch.ops.xllm_ops for the MUSA dispatcher key. The device
// kernels live in this directory or in shared CUDA sources compiled into the
// MUSA library; this file only binds those kernel::musa entry points.

#include "core/kernels/musa/musa_ops_library.h"

#include <torch/library.h>

#include "core/kernels/musa/mtp_prepare_next_draft.h"
#include "core/kernels/musa/register/builtin.h"
#include "core/kernels/musa/register/deepseek_v41.h"
#include "core/kernels/musa/register/qwen38.h"
#include "core/kernels/musa/register/qwen4.h"

namespace xllm {

void ensure_xllm_ops_registered() {}

}  // namespace xllm

TORCH_LIBRARY(xllm_ops, m) {
  m.def(
      "mtp_prepare_next_draft_out(Tensor accepted_tokens, "
      "Tensor accepted_embeddings, Tensor embedding_placeholder, "
      "Tensor base_positions, Tensor base_kv_seq_lens, Tensor block_tables, "
      "Tensor(a!) tokens, Tensor(b!) positions, Tensor(c!) kv_seq_lens, "
      "Tensor(d!) cache_slots, Tensor(e!) embeddings, int block_size) -> ()");
  xllm::kernel::musa::register_deepseek_v41_def(m);
  xllm::kernel::musa::register_qwen38_def(m);
  xllm::kernel::musa::register_qwen4_def(m);
  xllm::register_attention_schemas(m);
  xllm::register_gdn_schemas(m);
  xllm::register_moe_schemas(m);
  xllm::register_normalization_schemas(m);
  xllm::register_collectives_schemas(m);
  xllm::register_gemm_schemas(m);
  xllm::register_graph_metadata_schemas(m);
}

TORCH_LIBRARY_IMPL(xllm_ops, PrivateUse1, m) {
  m.impl("mtp_prepare_next_draft_out",
         TORCH_FN(xllm::kernel::musa::prepare_mtp_next_draft_out));
  xllm::kernel::musa::register_deepseek_v41_impl(m);
  xllm::kernel::musa::register_qwen38_impl(m);
  xllm::kernel::musa::register_qwen4_impl(m);
  xllm::register_attention_musa(m);
  xllm::register_gdn_musa(m);
  xllm::register_moe_musa(m);
  xllm::register_normalization_musa(m);
  xllm::register_collectives_musa(m);
  xllm::register_gemm_musa(m);
  xllm::register_graph_metadata_musa(m);
}

TORCH_LIBRARY_IMPL(xllm_ops, CPU, m) {
  xllm::kernel::musa::register_qwen4_cpu_impl(m);
}

TORCH_LIBRARY_IMPL(xllm_ops, CompositeExplicitAutograd, m) {
  xllm::register_collectives_composite(m);
}
