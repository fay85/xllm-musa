/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>

#include "core/framework/config/parallel_config.h"
#include "framework/batch/batch_forward_type.h"
#include "framework/parallel_state/parallel_state.h"
#include "framework/parallel_state/process_group.h"
#include "kernels/musa/musa_ops_api.h"

namespace xllm::layer::dsv4_musa_sp {

// DeepSeek-V4 keeps TP and EP on the same eight ranks.  During prefill only,
// token-wise HC, gate and MoE work uses a contiguous token shard per rank;
// attention gathers the normalized shard back to the global token order so
// every TP head sees and populates the complete KV sequence.  Decode never
// enters this context and therefore retains the validated TP8/H8 path.
struct DeepseekV4SPContext {
  ProcessGroup* process_group = nullptr;
  int32_t rank = 0;
  int32_t world_size = 1;
  int64_t total_tokens = 0;
  int64_t local_tokens = 0;
  int64_t local_valid_tokens = 0;
  int64_t local_offset = 0;
};

inline std::optional<DeepseekV4SPContext> build_context(
    const torch::Tensor& tokens,
    const BatchForwardType& batch_forward_type,
    ProcessGroup* process_group) {
  if (!ParallelConfig::get_instance().enable_prefill_sp() ||
      !batch_forward_type.no_decode() || process_group == nullptr ||
      process_group->world_size() <= 1 || !tokens.defined() ||
      tokens.dim() != 1) {
    return std::nullopt;
  }

  const int32_t world_size = process_group->world_size();
  const int64_t total_tokens = tokens.numel();
  if (total_tokens < world_size) {
    return std::nullopt;
  }

  // MegaMoE launches one common M per EP rank.  Round the local row count up
  // and pad only the tail rank, then trim the gathered tensor before DSA so
  // padding never receives an attention position or KV-cache slot.
  const int64_t local_tokens =
      (total_tokens + world_size - 1) / world_size;
  const int32_t rank = process_group->rank();
  const int64_t local_offset = std::min<int64_t>(
      static_cast<int64_t>(rank) * local_tokens, total_tokens);
  const int64_t local_valid_tokens = std::max<int64_t>(
      0, std::min<int64_t>(local_tokens, total_tokens - local_offset));
  DeepseekV4SPContext context;
  context.process_group = process_group;
  context.rank = rank;
  context.world_size = world_size;
  context.total_tokens = total_tokens;
  context.local_tokens = local_tokens;
  context.local_valid_tokens = local_valid_tokens;
  context.local_offset = local_offset;
  return context;
}

inline torch::Tensor local_shard(const torch::Tensor& tensor,
                                 const DeepseekV4SPContext& context) {
  if (!tensor.defined()) {
    return tensor;
  }
  CHECK_GT(tensor.dim(), 0)
      << "DeepSeek-V4 sequence parallel expects a token dimension";
  CHECK_EQ(tensor.size(0), context.total_tokens)
      << "DeepSeek-V4 sequence parallel input does not match global tokens";
  torch::Tensor shard =
      tensor
          .narrow(/*dim=*/0,
                  context.local_offset,
                  context.local_valid_tokens)
          .contiguous();
  if (context.local_valid_tokens == context.local_tokens) {
    return shard;
  }
  return kernel::musa::deepseek_v4_sp_pad_local(shard,
                                                context.local_tokens);
}

inline torch::Tensor pad_local(const torch::Tensor& tensor,
                               const DeepseekV4SPContext& context) {
  if (!tensor.defined()) {
    return tensor;
  }
  CHECK_GT(tensor.dim(), 0)
      << "DeepSeek-V4 sequence parallel expects a token dimension";
  CHECK_EQ(tensor.size(0), context.local_valid_tokens)
      << "DeepSeek-V4 sequence parallel valid tensor has unexpected rows";
  if (context.local_valid_tokens == context.local_tokens) {
    return tensor.contiguous();
  }
  return kernel::musa::deepseek_v4_sp_pad_local(
      tensor.contiguous(), context.local_tokens);
}

inline torch::Tensor gather_global(const torch::Tensor& local_tensor,
                                   const DeepseekV4SPContext& context) {
  if (!local_tensor.defined()) {
    return local_tensor;
  }
  CHECK_EQ(local_tensor.size(0), context.local_tokens)
      << "DeepSeek-V4 sequence parallel local tensor has unexpected rows";
  torch::Tensor gathered = parallel_state::gather(
      local_tensor.contiguous(), context.process_group, /*dim=*/0);
  CHECK_GE(gathered.size(0), context.total_tokens);
  return gathered.narrow(/*dim=*/0, /*start=*/0, context.total_tokens);
}

}  // namespace xllm::layer::dsv4_musa_sp
