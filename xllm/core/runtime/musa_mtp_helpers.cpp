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

#include "core/runtime/musa_mtp_helpers.h"

#include <utility>

#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::musa_mtp {

void rebuild_musa_device_draft_paged_metadata(ForwardInput& draft_input,
                                              int64_t block_size) {
  auto& dev = draft_input.input_params.attention.device;
  const int64_t rows = draft_input.positions.numel();
  if (rows <= 0 || block_size <= 0 || !dev.kv_seq_lens.defined() ||
      dev.kv_seq_lens.numel() != rows) {
    return;
  }
  if (dev.block_tables.defined() && dev.block_tables.dim() == 2 &&
      dev.block_tables.size(0) >= rows && dev.paged_kv_indices.defined() &&
      dev.paged_kv_indices.numel() > 0 &&
      kernel::musa::draft_paged_kv_metadata_supported(
          dev.kv_seq_lens, dev.block_tables, rows)) {
    kernel::musa::DraftPagedKvMetadata metadata =
        kernel::musa::draft_paged_kv_metadata(dev.kv_seq_lens,
                                              dev.block_tables,
                                              rows,
                                              dev.paged_kv_indices.numel(),
                                              block_size);
    dev.kv_seq_lens = std::move(metadata.kv_cu_seq_lens);
    dev.paged_kv_indptr = std::move(metadata.paged_kv_indptr);
    dev.paged_kv_last_page_len = std::move(metadata.paged_kv_last_page_len);
    dev.paged_kv_indices = std::move(metadata.paged_kv_indices);
    return;
  }
  torch::Tensor cu = torch::empty({rows + 1}, dev.kv_seq_lens.options());
  cu.narrow(0, 0, 1).zero_();
  torch::Tensor cu_tail = cu.narrow(0, 1, rows);
  torch::cumsum_out(cu_tail, dev.kv_seq_lens, 0);
  dev.kv_seq_lens = std::move(cu);
}

bool apply_musa_next_draft_inputs(ForwardInput& draft_input,
                                  const ForwardInput& block_table_source,
                                  const torch::Tensor& accepted_tokens,
                                  const torch::Tensor& accepted_embeddings,
                                  const torch::Tensor& embedding_placeholder,
                                  const torch::Tensor& base_positions,
                                  const torch::Tensor& base_kv_seq_lens,
                                  int32_t block_size) {
  AttentionDeviceInput& dev = draft_input.input_params.attention.device;
  const torch::Tensor& block_tables =
      block_table_source.input_params.attention.device.block_tables;
  if (block_table_source.input_params.has_swa_block_table() ||
      !block_tables.defined() || !draft_input.token_ids.defined() ||
      !draft_input.positions.defined() || !dev.kv_seq_lens.defined()) {
    return false;
  }
  kernel::musa::MtpNextDraftDtypes dtypes;
  dtypes.token_ids = draft_input.token_ids.scalar_type();
  dtypes.positions = draft_input.positions.scalar_type();
  dtypes.kv_seq_lens = dev.kv_seq_lens.scalar_type();
  if (!kernel::musa::mtp_next_draft_inputs_supported(accepted_tokens,
                                                     accepted_embeddings,
                                                     embedding_placeholder,
                                                     base_positions,
                                                     base_kv_seq_lens,
                                                     block_tables,
                                                     dtypes)) {
    return false;
  }
  kernel::musa::MtpNextDraftInputs inputs =
      kernel::musa::mtp_next_draft_inputs(accepted_tokens,
                                          accepted_embeddings,
                                          embedding_placeholder,
                                          base_positions,
                                          base_kv_seq_lens,
                                          block_tables,
                                          block_size,
                                          dtypes);
  draft_input.token_ids = std::move(inputs.token_ids);
  draft_input.input_params.embedding.input_embedding =
      std::move(inputs.embeddings);
  draft_input.positions = std::move(inputs.positions);
  dev.kv_seq_lens = std::move(inputs.kv_seq_lens);
  dev.new_cache_slots = std::move(inputs.cache_slots);
  return true;
}

}  // namespace xllm::musa_mtp
