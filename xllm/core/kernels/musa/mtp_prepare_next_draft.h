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

#pragma once

#include <torch/torch.h>

#include <cstdint>

namespace xllm::kernel::musa {

// Graph inputs use the count of nonnegative tokens as a prefix length; holes
// are not compacted. A zero count duplicates column 0 and uses the placeholder
// for the first embedding. The caller must mask such rows and supply valid
// base lengths and physical pages for every lookup. SWA ring remapping must
// already be reflected in block_tables. Each output needs independent storage.
void prepare_mtp_next_draft_out(const torch::Tensor& accepted_tokens,
                                const torch::Tensor& accepted_embeddings,
                                const torch::Tensor& embedding_placeholder,
                                const torch::Tensor& base_positions,
                                const torch::Tensor& base_kv_seq_lens,
                                const torch::Tensor& block_tables,
                                const torch::Tensor& tokens,
                                const torch::Tensor& positions,
                                const torch::Tensor& kv_seq_lens,
                                const torch::Tensor& cache_slots,
                                const torch::Tensor& embeddings,
                                int64_t block_size);

}  // namespace xllm::kernel::musa
