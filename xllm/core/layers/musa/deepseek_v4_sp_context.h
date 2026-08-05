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
#include "kernels/musa/piecewise_capture_hooks.h"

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
  // The model still owns the unsharded token ids when the SP context is
  // created. Hash-MoE routing consumes the same ids in every layer, so retain
  // that tensor instead of issuing one tiny TP all-gather per layer.
  torch::Tensor global_input_ids;
  // TP-MoE reduce-scatter is sequential across decoder layers. One shared
  // padded output is therefore sufficient for the whole forward and avoids a
  // full [tokens, hidden] padding copy before every collective.
  mutable torch::Tensor tp_moe_rs_output_workspace;
};

struct GatherGlobalAsync {
  torch::Tensor local_contiguous;
  torch::Tensor gathered;
  c10::intrusive_ptr<c10d::Work> work;
};

inline torch::Tensor pad_local_piecewise_safe(const torch::Tensor& tensor,
                                              int64_t padded_rows) {
  if (!::xllm::runtime::musa::is_piecewise_capture_active()) {
    return kernel::musa::deepseek_v4_sp_pad_local(tensor.contiguous(),
                                                  padded_rows);
  }

  // TorchMUSA cannot allocate the tail-rank padding output during capture.
  // Materialize one stable input/output pair between segments, then reuse
  // their addresses in the ordered eager runner on every replay. Usually the
  // input is already contiguous and stable, so the staging copy is elided.
  ::xllm::runtime::musa::end_piecewise_capture_segment();
  auto stable_input = tensor.contiguous();
  auto output_shape = stable_input.sizes().vec();
  output_shape[0] = padded_rows;
  auto stable_output = torch::empty(output_shape, stable_input.options());
  kernel::musa::deepseek_v4_sp_pad_local_out(stable_input, stable_output);

  auto replay_input = tensor;
  const bool needs_staging_copy =
      replay_input.data_ptr() != stable_input.data_ptr();
  ::xllm::runtime::musa::register_piecewise_eager_runner(
      [replay_input,
       stable_input,
       stable_output,
       needs_staging_copy]() mutable {
        if (needs_staging_copy) {
          stable_input.copy_(replay_input);
        }
        kernel::musa::deepseek_v4_sp_pad_local_out(stable_input, stable_output);
      });
  ::xllm::runtime::musa::synchronize_piecewise_capture_eager_work();
  ::xllm::runtime::musa::begin_piecewise_capture_segment();
  return stable_output;
}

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
  const int64_t local_tokens = (total_tokens + world_size - 1) / world_size;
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
  context.global_input_ids = tokens.contiguous();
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
      tensor.narrow(/*dim=*/0, context.local_offset, context.local_valid_tokens)
          .contiguous();
  if (context.local_valid_tokens == context.local_tokens) {
    return shard;
  }
  return pad_local_piecewise_safe(shard, context.local_tokens);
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
  return pad_local_piecewise_safe(tensor, context.local_tokens);
}

inline torch::Tensor gather_global(const torch::Tensor& local_tensor,
                                   const DeepseekV4SPContext& context) {
  if (!local_tensor.defined()) {
    return local_tensor;
  }
  CHECK_EQ(local_tensor.size(0), context.local_tokens)
      << "DeepSeek-V4 sequence parallel local tensor has unexpected rows";
  // _allgather_base already lays rank-major shards out contiguously as
  // [world, local_tokens, ...].  The generic gather helper unbinds that
  // buffer and torch::cat's it again, allocating and copying the complete
  // global tensor on every layer.  Contiguous token shards need no reorder:
  // flattening the first two dimensions is the global token order and is a
  // zero-copy view of the collective output.
  auto local_contiguous = local_tensor.contiguous();
  torch::Tensor gathered;
  if (::xllm::runtime::musa::is_piecewise_capture_active()) {
    // MCCL collectives and their output allocation cannot be recorded in a
    // TorchMUSA graph. End/replay the producer segment, allocate one stable
    // rank-major output, and register the collective as an ordered eager
    // runner between graph segments. The closure reuses both fixed input and
    // output addresses on every replay.
    ::xllm::runtime::musa::end_piecewise_capture_segment();
    auto gathered_shape = local_contiguous.sizes().vec();
    gathered_shape.insert(gathered_shape.begin(), context.world_size);
    gathered = torch::empty(gathered_shape, local_contiguous.options());
    auto work =
        context.process_group->allgather_base_async(local_contiguous, gathered);
    work->wait();
    auto* stable_process_group = context.process_group;
    auto stable_input = local_contiguous;
    auto stable_output = gathered;
    ::xllm::runtime::musa::register_piecewise_eager_runner(
        [stable_process_group, stable_input, stable_output]() mutable {
          auto replay_work = stable_process_group->allgather_base_async(
              stable_input, stable_output);
          replay_work->wait();
        });
    ::xllm::runtime::musa::synchronize_piecewise_capture_eager_work();
    ::xllm::runtime::musa::begin_piecewise_capture_segment();
  } else {
    gathered = context.process_group->allgather_base_sync(local_contiguous);
  }
  CHECK_EQ(gathered.dim(), local_tensor.dim() + 1);
  gathered = gathered.flatten(/*start_dim=*/0, /*end_dim=*/1);
  CHECK_GE(gathered.size(0), context.total_tokens);
  return gathered.narrow(/*dim=*/0, /*start=*/0, context.total_tokens);
}

inline GatherGlobalAsync launch_gather_global(
    const torch::Tensor& local_tensor,
    const DeepseekV4SPContext& context) {
  CHECK(local_tensor.defined());
  CHECK_EQ(local_tensor.size(0), context.local_tokens)
      << "DeepSeek-V4 sequence parallel local tensor has unexpected rows";
  CHECK(!::xllm::runtime::musa::is_piecewise_capture_active())
      << "async SP gather is only supported by eager prefill";
  GatherGlobalAsync async;
  async.local_contiguous = local_tensor.contiguous();
  auto gathered_shape = async.local_contiguous.sizes().vec();
  gathered_shape.insert(gathered_shape.begin(), context.world_size);
  async.gathered =
      torch::empty(gathered_shape, async.local_contiguous.options());
  async.work = context.process_group->allgather_base_async(
      async.local_contiguous, async.gathered);
  return async;
}

inline torch::Tensor finish_gather_global(GatherGlobalAsync async,
                                          const DeepseekV4SPContext& context) {
  CHECK(async.gathered.defined());
  if (async.work.defined()) {
    async.work->wait();
  }
  auto gathered = async.gathered.flatten(/*start_dim=*/0, /*end_dim=*/1);
  CHECK_GE(gathered.size(0), context.total_tokens);
  return gathered.narrow(/*dim=*/0, /*start=*/0, context.total_tokens);
}

}  // namespace xllm::layer::dsv4_musa_sp
