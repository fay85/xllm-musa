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

#include <cuda_runtime.h>
#include <glog/logging.h>
#include <torch_musa/csrc/aten/musa/Exceptions.h>
#include <torch_musa/csrc/core/MUSAGuard.h>

#include <cstdint>

#include "core/kernels/musa/mtp_prepare_next_draft.h"

namespace xllm::kernel::musa {
namespace {

class IntegerTensor final {
 public:
  void* data_;
  int64_t stride0_;
  int64_t stride1_;
  bool is_long_;

  __device__ int64_t load(int64_t row, int64_t column = 0) const {
    const int64_t index = row * stride0_ + column * stride1_;
    return is_long_ ? static_cast<const int64_t*>(data_)[index]
                    : static_cast<const int32_t*>(data_)[index];
  }

  __device__ void store(int64_t row, int64_t value) const {
    if (is_long_) {
      static_cast<int64_t*>(data_)[row * stride0_] = value;
    } else {
      static_cast<int32_t*>(data_)[row * stride0_] =
          static_cast<int32_t>(value);
    }
  }
};

struct PrepareParams {
  IntegerTensor accepted;
  IntegerTensor base_positions;
  IntegerTensor base_lengths;
  IntegerTensor tables;
  IntegerTensor tokens;
  IntegerTensor positions;
  IntegerTensor lengths;
  IntegerTensor slots;
  const uint16_t* embeddings;
  const uint16_t* placeholder;
  uint16_t* output_embeddings;
  int64_t embedding_stride0;
  int64_t embedding_stride1;
  int64_t embedding_stride2;
  int64_t placeholder_stride;
  int64_t width;
  int64_t hidden;
  int64_t table_width;
  int64_t block_size;
  int32_t block_shift;
};

__device__ int64_t accepted_length(const PrepareParams& params, int64_t row) {
  int64_t count = 0;
  // Preserve MTP's ge(0).sum(1), including token zero and non-prefix holes.
  for (int64_t column = 0; column < params.width; ++column) {
    count += params.accepted.load(row, column) >= 0;
  }
  return count;
}

__device__ int64_t cache_slot(const PrepareParams& params,
                              int64_t row,
                              int64_t position) {
  const int64_t page = params.block_shift >= 0 ? position >> params.block_shift
                                               : position / params.block_size;
  if (position < 0 || page >= params.table_width) {
    // MUSA disables CUDA_KERNEL_ASSERT; fail before an out-of-range table read.
    __trap();
    return 0;
  }
  const int64_t offset = params.block_shift >= 0
                             ? position & (params.block_size - 1)
                             : position % params.block_size;
  return params.tables.load(row, page) * params.block_size + offset;
}

__global__ void prepare_mtp_next_draft_kernel(PrepareParams params) {
  const int64_t row = blockIdx.x;
  const int64_t count = accepted_length(params, row);
  const int64_t last_index = count > 0 ? count - 1 : 0;
  const int64_t previous_index = count > 1 ? count - 2 : 0;
  if (threadIdx.x == 0) {
    const int64_t last = params.accepted.load(row, last_index);
    const int64_t previous =
        count > 1 ? params.accepted.load(row, previous_index) : last;
    const int64_t base_position = params.base_positions.load(row) + count;
    const int64_t base_length = params.base_lengths.load(row) + count;
    params.tokens.store(row * 2, previous);
    params.tokens.store(row * 2 + 1, last);
    params.positions.store(row * 2, base_position - 1);
    params.positions.store(row * 2 + 1, base_position);
    // A rejected repair row must not overwrite previously accepted draft KV.
    params.slots.store(
        row * 2,
        count == params.width ? cache_slot(params, row, base_length - 2) : -1);
    params.slots.store(row * 2 + 1, cache_slot(params, row, base_length - 1));
    params.lengths.store(row * 2, base_length - 1);
    params.lengths.store(row * 2 + 1, base_length);
  }
  // No arithmetic or intermediate BF16 rounding: copy the original bits.
  for (int64_t column = threadIdx.x; column < params.hidden;
       column += blockDim.x) {
    const int64_t base =
        row * params.embedding_stride0 + column * params.embedding_stride2;
    params.output_embeddings[row * 2 * params.hidden + column] =
        count > 1
            ? params
                  .embeddings[base + previous_index * params.embedding_stride1]
            : params.placeholder[column * params.placeholder_stride];
    params.output_embeddings[(row * 2 + 1) * params.hidden + column] =
        params.embeddings[base + last_index * params.embedding_stride1];
  }
}

IntegerTensor integer_tensor(const torch::Tensor& tensor,
                             const torch::Device& device) {
  CHECK_EQ(tensor.device(), device);
  CHECK(tensor.scalar_type() == torch::kInt32 ||
        tensor.scalar_type() == torch::kInt64);
  CHECK(tensor.dim() == 1 || tensor.dim() == 2);
  return {tensor.data_ptr(),
          tensor.stride(0),
          tensor.dim() == 2 ? tensor.stride(1) : 0,
          tensor.scalar_type() == torch::kInt64};
}

}  // namespace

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
                                int64_t block_size) {
  CHECK_EQ(accepted_tokens.dim(), 2);
  CHECK_EQ(accepted_embeddings.dim(), 3);
  CHECK_EQ(embedding_placeholder.dim(), 1);
  CHECK_EQ(base_positions.dim(), 1);
  CHECK_EQ(base_kv_seq_lens.dim(), 1);
  CHECK_EQ(block_tables.dim(), 2);
  const int64_t batch = accepted_tokens.size(0);
  const int64_t width = accepted_tokens.size(1);
  const int64_t hidden = accepted_embeddings.size(2);
  CHECK_GT(batch, 0);
  CHECK_GT(width, 0);
  CHECK_GT(hidden, 0);
  CHECK_EQ(accepted_embeddings.size(0), batch);
  CHECK_GE(accepted_embeddings.size(1), width);
  CHECK_EQ(embedding_placeholder.numel(), hidden);
  CHECK_EQ(base_positions.numel(), batch);
  CHECK_EQ(base_kv_seq_lens.numel(), batch);
  CHECK_EQ(block_tables.size(0), batch);
  for (const auto* output : {&tokens, &positions, &kv_seq_lens, &cache_slots}) {
    CHECK_EQ(output->dim(), 1);
    CHECK_EQ(output->numel(), batch * 2);
    CHECK_GT(output->stride(0), 0) << "MTP draft output rows must not overlap";
  }
  CHECK_EQ(embeddings.dim(), 2);
  CHECK_EQ(embeddings.size(0), batch * 2);
  CHECK_EQ(embeddings.size(1), hidden);
  CHECK(embeddings.is_contiguous());
  CHECK_GT(block_size, 0);
  CHECK_GT(block_tables.size(1), 0);
  const torch::Device device = accepted_tokens.device();
  CHECK_EQ(device.type(), torch::kPrivateUse1);
  for (const torch::Tensor& tensor :
       {accepted_embeddings, embedding_placeholder, embeddings}) {
    CHECK_EQ(tensor.device(), device);
    CHECK_EQ(tensor.scalar_type(), torch::kBFloat16);
  }
  PrepareParams params{
      integer_tensor(accepted_tokens, device),
      integer_tensor(base_positions, device),
      integer_tensor(base_kv_seq_lens, device),
      integer_tensor(block_tables, device),
      integer_tensor(tokens, device),
      integer_tensor(positions, device),
      integer_tensor(kv_seq_lens, device),
      integer_tensor(cache_slots, device),
      static_cast<const uint16_t*>(accepted_embeddings.data_ptr()),
      static_cast<const uint16_t*>(embedding_placeholder.data_ptr()),
      static_cast<uint16_t*>(embeddings.data_ptr()),
      accepted_embeddings.stride(0),
      accepted_embeddings.stride(1),
      accepted_embeddings.stride(2),
      embedding_placeholder.stride(0),
      width,
      hidden,
      block_tables.size(1),
      block_size,
      -1};
  if ((block_size & (block_size - 1)) == 0) {
    params.block_shift = 0;
    for (int64_t size = block_size; size > 1; size >>= 1) {
      ++params.block_shift;
    }
  }
  const c10::musa::OptionalMUSAGuard device_guard(device);
  prepare_mtp_next_draft_kernel<<<batch,
                                  256,
                                  0,
                                  c10::musa::getCurrentMUSAStream().stream()>>>(
      params);
  C10_MUSA_KERNEL_LAUNCH_CHECK();
}

}  // namespace xllm::kernel::musa
