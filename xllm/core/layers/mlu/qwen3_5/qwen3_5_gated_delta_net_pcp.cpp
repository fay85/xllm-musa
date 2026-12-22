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

#include "core/kernels/mlu/bangc/include/bangc_gdn.h"
#include "core/layers/mlu/prefill_cp_context.h"
#include "core/layers/mlu/qwen3_5/qwen3_5_gated_delta_net.h"

namespace xllm::layer {

torch::Tensor Qwen3_5GatedDeltaNetImpl::forward_pcp(
    const torch::Tensor& hidden_states,
    const AttentionMetadata& metadata,
    KVCache& cache,
    const ModelInputParams& params,
    const prefill_cp::Context& context) {
  CHECK(!params.has_verification_queries());
  const int64_t peers = context.cp_group->world_size();
  const int64_t key_heads = num_k_heads_ / tp_size_;
  const int64_t value_heads = num_v_heads_ / tp_size_;
  kernel::mlu::bangc::check_gdn_cache(
      cache.get_ssm_cache(), hidden_states.device(), value_heads);
  CHECK_EQ(key_heads % peers, 0);
  CHECK_EQ(value_heads % key_heads, 0);
  const int64_t ratio = value_heads / key_heads;
  const int64_t local_keys = key_heads / peers;
  const int64_t local_values = value_heads / peers;
  const int64_t group_width = 2 * head_k_dim_ + ratio * head_v_dim_;
  const int64_t local_tokens = hidden_states.size(0);
  const int64_t global_tokens = context.geometry.total_tokens;
  const int64_t head_begin = context.cp_rank * local_keys;
  const int64_t value_begin = context.cp_rank * local_values;
  const int64_t history = conv_kernel_size_ - 1;
  auto projected = in_proj_qkv_->forward(hidden_states);
  auto parts = projected.split_with_sizes({key_heads * head_k_dim_,
                                           key_heads * head_k_dim_,
                                           value_heads * head_v_dim_},
                                          -1);
  auto packed = torch::cat(
      {parts[0].reshape({local_tokens, key_heads, head_k_dim_}),
       parts[1].reshape({local_tokens, key_heads, head_k_dim_}),
       parts[2].reshape({local_tokens, key_heads, ratio * head_v_dim_}),
       in_proj_a_->forward(hidden_states)
           .reshape({local_tokens, key_heads, ratio}),
       in_proj_z_->forward(hidden_states)
           .reshape({local_tokens, key_heads, ratio * head_v_dim_}),
       in_proj_b_->forward(hidden_states)
           .reshape({local_tokens, key_heads, ratio})},
      -1);
  // Move complete Q/K + grouped V heads before convolution. Every owner sees
  // the full causal stream, so neither convolution halos nor affine summaries
  // are needed, and the ordinary GDN gate/kernel semantics stay unchanged.
  auto transposed = prefill_cp::sequence_to_heads(packed, context);
  auto data = transposed.split_with_sizes({head_k_dim_,
                                           head_k_dim_,
                                           ratio * head_v_dim_,
                                           ratio,
                                           ratio * head_v_dim_,
                                           ratio},
                                          -1);
  auto qkv = torch::cat({data[0].reshape({global_tokens, -1}),
                         data[1].reshape({global_tokens, -1}),
                         data[2].reshape({global_tokens, -1})},
                        -1);
  auto a = data[3].reshape({global_tokens, local_values}).contiguous();
  auto z =
      data[4].reshape({global_tokens, local_values * head_v_dim_}).contiguous();
  auto b = data[5].reshape({global_tokens, local_values}).contiguous();
  auto io = normalized_slots(
      params, metadata, hidden_states.device(), cache.get_conv_cache().size(0));
  const auto& slots = io.logical_indices;
  const auto& reads = io.read_indices.defined() ? io.read_indices : slots;
  const int64_t requests = slots.numel();
  auto& active_rows = metadata.gdn_logical_slots
                          ? metadata.gdn_logical_slots->pcp_active_rows
                          : io.pcp_active_rows;
  if (!active_rows.defined()) {
    active_rows = slots.nonzero().flatten();
  }
  auto write_active_rows = [&](torch::Tensor destination,
                               const torch::Tensor& indices,
                               const torch::Tensor& values) {
    if (active_rows.numel() == requests) {
      destination.index_put_({indices}, values);
    } else if (active_rows.numel() > 0) {
      destination.index_put_({indices.index_select(0, active_rows)},
                             values.index_select(0, active_rows));
    }
  };
  auto base =
      build_linear_state_base_indices(slots, get_checkpoint_stride(cache));
  auto conv =
      cache.get_conv_cache().index_select(0, reads).narrow(1, 0, history);
  auto conv_parts = conv.split_with_sizes({key_heads * head_k_dim_,
                                           key_heads * head_k_dim_,
                                           value_heads * head_v_dim_},
                                          -1);
  auto select_channels = [&](const torch::Tensor& tensor, int64_t width) {
    return tensor.reshape({requests, history, key_heads, width})
        .narrow(2, head_begin, local_keys)
        .reshape({requests, history, -1});
  };
  auto initial_conv =
      torch::cat({select_channels(conv_parts[0], head_k_dim_),
                  select_channels(conv_parts[1], head_k_dim_),
                  select_channels(conv_parts[2], ratio * head_v_dim_)},
                 -1)
          .contiguous();
  auto temporary_conv =
      torch::cat({torch::zeros({1, history, local_keys * group_width},
                               initial_conv.options()),
                  initial_conv},
                 0);
  auto weights = conv1d_->weight().split_with_sizes({key_heads * head_k_dim_,
                                                     key_heads * head_k_dim_,
                                                     value_heads * head_v_dim_},
                                                    0);
  auto conv_weight =
      torch::cat(
          {weights[0].narrow(
               0, head_begin * head_k_dim_, local_keys * head_k_dim_),
           weights[1].narrow(
               0, head_begin * head_k_dim_, local_keys * head_k_dim_),
           weights[2].narrow(
               0, value_begin * head_v_dim_, local_values * head_v_dim_)},
          0)
          .contiguous();
  auto compact_slots =
      torch::arange(1, requests + 1, slots.options().dtype(torch::kInt32));
  compact_slots.masked_fill_(slots == 0, 0);
  // Slot zero is reserved. Keep a compact FP32 state table for the heads
  // owned by this rank, then publish their updated states across the CP group.
  auto initial = cache.get_ssm_cache()
                     .index_select(0,
                                   build_linear_state_base_indices(
                                       reads, get_checkpoint_stride(cache)))
                     .narrow(1, value_begin, local_values)
                     .to(torch::kFloat32);
  auto state =
      torch::cat({torch::zeros({1, local_values, head_v_dim_, head_k_dim_},
                               initial.options()),
                  initial},
                 0);
  ensure_packed_weights();
  auto shard = packed_weights_;
  shard.key_heads = local_keys;
  shard.value_heads = local_values;
  shard.conv_channels = local_keys * group_width;
  shard.conv_w = conv_weight.to(torch::kBFloat16)
                     .reshape({shard.conv_channels, 4})
                     .contiguous();
  shard.a_log = packed_weights_.a_log.narrow(0, value_begin, local_values);
  shard.dt_bias = packed_weights_.dt_bias.narrow(0, value_begin, local_values);
  auto output =
      kernel::mlu::bangc::gdn_prefill_heads(qkv,
                                            z,
                                            a,
                                            b,
                                            shard,
                                            temporary_conv,
                                            state,
                                            compact_slots,
                                            metadata.q_cu_seq_lens,
                                            metadata.has_initial_states);
  auto final_state = state.narrow(0, 1, requests);
  auto restored = prefill_cp::heads_to_sequence(
      output.reshape({global_tokens, local_values, head_v_dim_}), context);
  write_active_rows(cache.get_ssm_cache(),
                    base,
                    prefill_cp::gather_heads(final_state, context)
                        .to(cache.get_ssm_cache().scalar_type()));
  // Reassemble Q/K/V channel groups before publishing the ordinary conv cache.
  auto final_conv = temporary_conv.narrow(0, 1, requests);
  auto tails = final_conv.split_with_sizes({local_keys * head_k_dim_,
                                            local_keys * head_k_dim_,
                                            local_values * head_v_dim_},
                                           -1);
  auto grouped =
      torch::cat(
          {tails[0].reshape({requests, history, local_keys, head_k_dim_}),
           tails[1].reshape({requests, history, local_keys, head_k_dim_}),
           tails[2].reshape(
               {requests, history, local_keys, ratio * head_v_dim_})},
          -1)
          .transpose(1, 2)
          .contiguous();
  auto complete = prefill_cp::gather_heads(grouped, context).transpose(1, 2);
  auto channels = complete.split_with_sizes(
      {head_k_dim_, head_k_dim_, ratio * head_v_dim_}, -1);
  auto committed = torch::cat({channels[0].reshape({requests, history, -1}),
                               channels[1].reshape({requests, history, -1}),
                               channels[2].reshape({requests, history, -1})},
                              -1);
  write_active_rows(
      cache.get_conv_cache().narrow(1, 0, history), slots, committed);
  return o_proj_->forward(
      restored.reshape({local_tokens, value_heads * head_v_dim_}));
}

}  // namespace xllm::layer
