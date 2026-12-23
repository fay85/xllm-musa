/* Copyright 2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors.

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

#include "core/runtime/forward_params.h"

#include <cstring>
#include <type_traits>

#include "core/platform/platform.h"
#include "core/platform/stream.h"
#include "core/util/utils.h"

namespace xllm {
namespace {

constexpr uint64_t kForwardInputBufferAlignment = 16;

struct ForwardInputBufferEntry {
  torch::Tensor host_tensor;
  torch::Tensor* target = nullptr;
  uint64_t offset = 0;
  uint64_t aligned_bytes = 0;
};

class ForwardInputBufferPlan {
 public:
  std::vector<ForwardInputBufferEntry> tensor_transfers_;

  bool add(const torch::Tensor& tensor, torch::Tensor* target) {
    if (!tensor.defined()) {
      return true;
    }
    if (!tensor.device().is_cpu()) {
      return false;
    }
    tensor_transfers_.push_back({tensor.contiguous(), target, 0, 0});
    return true;
  }

  uint64_t prepare_layout() {
    uint64_t total = 0;
    for (auto& entry : tensor_transfers_) {
      entry.offset = total;
      const uint64_t bytes = static_cast<uint64_t>(
          entry.host_tensor.numel() * entry.host_tensor.element_size());
      entry.aligned_bytes = util::align_up(bytes, kForwardInputBufferAlignment);
      total += entry.aligned_bytes;
    }
    return total;
  }

  torch::Tensor build_host_buffer(uint64_t total_bytes) const {
    auto buffer = torch::empty({static_cast<int64_t>(total_bytes)},
                               torch::TensorOptions()
                                   .dtype(/*dtype=*/torch::kUInt8)
                                   .device(/*device=*/torch::kCPU)
                                   .pinned_memory(/*pinned_memory=*/true));
    auto* base = static_cast<char*>(buffer.data_ptr());
    for (const auto& entry : tensor_transfers_) {
      const uint64_t bytes = static_cast<uint64_t>(
          entry.host_tensor.numel() * entry.host_tensor.element_size());
      if (bytes == 0) {
        continue;
      }
      std::memcpy(base + entry.offset, entry.host_tensor.data_ptr(), bytes);
      if (entry.aligned_bytes > bytes) {
        std::memset(base + entry.offset + bytes,
                    0,
                    static_cast<size_t>(entry.aligned_bytes - bytes));
      }
    }
    return buffer;
  }

  void bind_device_views(const torch::Tensor& device_buffer,
                         const torch::Device& device) const {
    const char* base = static_cast<const char*>(device_buffer.data_ptr());
    for (const auto& entry : tensor_transfers_) {
      if (entry.target == nullptr || !entry.host_tensor.defined()) {
        continue;
      }
#if defined(USE_CUDA) || defined(USE_DCU)
      if (device.type() != torch::kCUDA) {
        continue;
      }
#elif defined(USE_MLU) || defined(USE_MUSA)
      if (device.type() != torch::kPrivateUse1) {
        continue;
      }
#else
      (void)device;
#endif
#if defined(USE_NPU) || defined(USE_CUDA) || defined(USE_DCU) || \
    defined(USE_MLU) || defined(USE_MUSA)
      *entry.target = get_tensor_from_blob(entry.host_tensor.sizes().vec(),
                                           entry.host_tensor.scalar_type(),
                                           base + entry.offset,
                                           device_buffer);
#else
      (void)base;
#endif
    }
  }
};

bool add_sampling_to_plan(const SamplingParameters& source,
                          SamplingParameters& target,
                          ForwardInputBufferPlan& plan) {
  return plan.add(source.selected_token_idxes, &target.selected_token_idxes) &&
         plan.add(source.frequency_penalties, &target.frequency_penalties) &&
         plan.add(source.presence_penalties, &target.presence_penalties) &&
         plan.add(source.repetition_penalties, &target.repetition_penalties) &&
         plan.add(source.temperatures, &target.temperatures) &&
         plan.add(source.top_p, &target.top_p) &&
         plan.add(source.top_k, &target.top_k) &&
         plan.add(source.logprob_token_ids, &target.logprob_token_ids) &&
         plan.add(source.unique_token_ids, &target.unique_token_ids) &&
         plan.add(source.unique_token_counts, &target.unique_token_counts) &&
         plan.add(source.unique_token_ids_lens,
                  &target.unique_token_ids_lens) &&
         plan.add(source.penalty_slot_ids, &target.penalty_slot_ids) &&
         plan.add(source.penalty_init_mask, &target.penalty_init_mask) &&
         plan.add(source.sample_idxes, &target.sample_idxes) &&
         plan.add(source.do_sample, &target.do_sample) &&
         plan.add(source.filter_mask, &target.filter_mask) &&
         plan.add(source.filter_bitmask, &target.filter_bitmask) &&
         plan.add(source.acc_logprob, &target.acc_logprob);
}

bool has_contiguous_input_buffer_exclusions(const ModelInputParams& params) {
  return params.multimodal.mm_data.valid() ||
         params.dit_forward_input.has_value() ||
         !params.embedding.deep_stacks_.empty();
}

bool add_attention_to_plan(const AttentionInput& source,
                           AttentionInput& target,
                           ForwardInputBufferPlan& plan) {
  return plan.add(source.device.q_seq_lens, &target.device.q_seq_lens) &&
         plan.add(source.device.kv_seq_lens, &target.device.kv_seq_lens) &&
         plan.add(source.device.q_cu_seq_lens, &target.device.q_cu_seq_lens) &&
         plan.add(source.device.new_cache_slots,
                  &target.device.new_cache_slots) &&
         plan.add(source.device.block_tables, &target.device.block_tables) &&
         plan.add(source.device.paged_kv_indptr,
                  &target.device.paged_kv_indptr) &&
         plan.add(source.device.paged_kv_indices,
                  &target.device.paged_kv_indices) &&
         plan.add(source.device.paged_kv_last_page_len,
                  &target.device.paged_kv_last_page_len) &&
         plan.add(source.device.new_cache_slot_offsets,
                  &target.device.new_cache_slot_offsets) &&
         plan.add(source.device.kv_cache_start_offsets,
                  &target.device.kv_cache_start_offsets) &&
         plan.add(source.device.kv_cache_tokens_nums,
                  &target.device.kv_cache_tokens_nums) &&
         plan.add(source.device.history_compressed_kv,
                  &target.device.history_compressed_kv) &&
         plan.add(source.device.history_k_rope,
                  &target.device.history_k_rope) &&
         plan.add(source.device.ring_cur_seqlen,
                  &target.device.ring_cur_seqlen) &&
         plan.add(source.device.ring_cache_seqlen,
                  &target.device.ring_cache_seqlen);
}

bool add_model_tensors_to_plan(const ModelInputParams& source,
                               ModelInputParams& target,
                               ForwardInputBufferPlan& plan,
                               bool skip_shared_kv) {
  const TypedBlockTables& src_tables = source.device_block_tables.empty()
                                           ? source.host_block_tables
                                           : source.device_block_tables;
  target.device_block_tables.clear();
  target.device_block_tables.reserve(src_tables.size());
  for (const auto& entry : src_tables) {
    target.device_block_tables.set(entry.block_type, torch::Tensor());
  }
  for (const auto& entry : src_tables) {
    if (skip_shared_kv && entry.block_type == BlockType::KV) {
      continue;
    }
    torch::Tensor* dst =
        target.device_block_tables.find_mutable(entry.block_type);
    if (!plan.add(entry.table, dst)) {
      return false;
    }
  }
  return plan.add(source.embedding.input_embedding,
                  &target.embedding.input_embedding) &&
         plan.add(source.embedding.linear_state_indices,
                  &target.embedding.linear_state_indices) &&
         plan.add(source.embedding.mtp_bootstrap_embeddings,
                  &target.embedding.mtp_bootstrap_embeddings) &&
         plan.add(source.block_copy.src_block_indices,
                  &target.block_copy.src_block_indices) &&
         plan.add(source.block_copy.dst_block_indices,
                  &target.block_copy.dst_block_indices) &&
         plan.add(source.block_copy.cum_sum, &target.block_copy.cum_sum) &&
         plan.add(source.graph.attn_mask, &target.graph.attn_mask) &&
         plan.add(source.graph.tiling_data, &target.graph.tiling_data);
}

}  // namespace

namespace detail {

torch::Tensor normalize_positions_for_device(const torch::Tensor& positions) {
  if ((Platform::is_cuda() || Platform::is_ilu() || Platform::is_musa()) &&
      positions.defined() && positions.scalar_type() != torch::kInt64) {
    return positions.to(/*dtype=*/torch::kInt64);
  }
  return positions;
}

}  // namespace detail

const torch::Tensor& ForwardInput::host_token_ids() const {
  return token_ids_host.defined() ? token_ids_host : token_ids;
}

const torch::Tensor& ForwardInput::host_positions() const {
  return positions_host.defined() ? positions_host : positions;
}

namespace {

void copy_input_metadata(const ForwardInput& source, ForwardInput& inputs) {
  inputs.transfer_kv_infos = source.transfer_kv_infos;
  inputs.skip_sampling_for_logits_only = source.skip_sampling_for_logits_only;
  inputs.defer_fast_topk_to_spec_verify = source.defer_fast_topk_to_spec_verify;
  inputs.return_selected_hidden = source.return_selected_hidden;
  inputs.runtime_ = source.runtime_;
  inputs.sample_sequence_ids = source.sample_sequence_ids;
  inputs.sample_prior_output_rows = source.sample_prior_output_rows;
  inputs.json_object_states = source.json_object_states;
  inputs.json_object_state_snapshots = source.json_object_state_snapshots;
  inputs.json_object_errors = source.json_object_errors;
  inputs.json_object_invalid_draft = source.json_object_invalid_draft;
}

torch::Tensor cpu_view(const torch::Tensor& tensor) {
  return tensor.defined() && tensor.device().is_cpu() ? tensor
                                                      : torch::Tensor();
}

void set_host_views(const ForwardInput& source, ForwardInput& inputs) {
  inputs.token_ids_host = source.token_ids_host.defined()
                              ? source.token_ids_host
                              : cpu_view(source.token_ids);
  inputs.positions_host = source.positions_host.defined()
                              ? source.positions_host
                              : cpu_view(source.positions);
}

}  // namespace

bool ForwardInput::to_contiguous_input_buffer(const torch::Device& device,
                                              ForwardInput& inputs) const {
  copy_input_metadata(*this, inputs);
  set_host_views(*this, inputs);

  if ((token_ids.defined() && !inputs.token_ids_host.defined()) ||
      (positions.defined() && !inputs.positions_host.defined()) ||
      has_contiguous_input_buffer_exclusions(input_params)) {
    return false;
  }

  inputs.input_params = input_params;

  inputs.sampling_params = sampling_params;

  torch::Tensor positions_for_device =
      detail::normalize_positions_for_device(inputs.positions_host);

  ForwardInputBufferPlan plan;
  if (!plan.add(inputs.token_ids_host, &inputs.token_ids) ||
      !plan.add(positions_for_device, &inputs.positions)) {
    return false;
  }

  const bool share_kv_device_table =
      input_params.shares_kv_device_block_table();
  if (!add_attention_to_plan(
          input_params.attention, inputs.input_params.attention, plan) ||
      !add_model_tensors_to_plan(
          input_params, inputs.input_params, plan, share_kv_device_table)) {
    return false;
  }

  if (!add_sampling_to_plan(sampling_params, inputs.sampling_params, plan)) {
    return false;
  }

  inputs.runtime_.input_host_buffer.reset();
  inputs.runtime_.device_input_buffer.reset();
  const uint64_t total_bytes = plan.prepare_layout();
  if (total_bytes > 0) {
    inputs.runtime_.input_host_buffer = plan.build_host_buffer(total_bytes);
    inputs.runtime_.device_input_buffer = safe_to(
        inputs.runtime_.input_host_buffer,
        torch::TensorOptions().dtype(/*dtype=*/torch::kUInt8).device(device),
        /*non_blocking=*/true);
    plan.bind_device_views(inputs.runtime_.device_input_buffer, device);
  } else {
    // Empty DP shards have no arena to bind, but their defined tensors
    // must still be on the destination before device_tensors_ready is set.
    for (const auto& transfer : plan.tensor_transfers_) {
      *transfer.target = torch::empty(
          transfer.host_tensor.sizes(),
          transfer.host_tensor.options().device(device).pinned_memory(
              /*pinned_memory=*/false));
    }
  }

  if (share_kv_device_table) {
    inputs.input_params.device_block_tables.set(
        /*type=*/BlockType::KV,
        inputs.input_params.attention.device.block_tables);
  }

  inputs.runtime_.device_tensors_ready = true;
  inputs.runtime_.input_host_buffer_has_layout = false;
  return true;
}

void ForwardInput::wait_for_metadata(const Stream& stream) const {
  CHECK(stream.wait_event(runtime_.metadata_ready_event))
      << "failed to wait for input metadata";
}

bool ForwardInput::supports_contiguous_buffer(const torch::Device& device) {
  if constexpr (Platform::is_cuda()) {
    return device.type() == torch::kCUDA;
  }
  if constexpr (Platform::is_mlu() || Platform::is_musa()) {
    return device.type() == torch::kPrivateUse1;
  }
  return Platform::is_npu();
}

ForwardInput ForwardInput::to(const torch::Device& device,
                              torch::ScalarType dtype) const {
  if (runtime_.device_tensors_ready) {
    return *this;
  }

  const bool materialize_device_buffer =
      ExecutionConfig::get_instance().use_contiguous_input_buffer() &&
      supports_contiguous_buffer(device);
  if (runtime_.input_host_buffer_has_layout) {
    ForwardInput buffer_inputs;
    if (detail::unpack_from_input_host_buffer(
            *this, device, dtype, buffer_inputs, materialize_device_buffer)) {
      if (buffer_inputs.runtime_.device_tensors_ready) {
        return buffer_inputs;
      }
      return buffer_inputs.to(device, dtype);
    }
  }

  if (materialize_device_buffer) {
    ForwardInput contiguous_inputs;
    if (to_contiguous_input_buffer(device, contiguous_inputs)) {
      return contiguous_inputs;
    }
  }

  ForwardInput inputs;
  set_host_views(*this, inputs);
  inputs.token_ids = safe_to(host_token_ids(), device, /*non_blocking=*/true);
  inputs.positions = detail::normalize_positions_for_device(
      safe_to(host_positions(), device, /*non_blocking=*/true));
  inputs.input_params = input_params.to(device);
  inputs.sampling_params = sampling_params.to(device, dtype);
  copy_input_metadata(*this, inputs);
  inputs.runtime_.device_tensors_ready = true;
  return inputs;
}

ForwardInput make_llm_draft_input(const ForwardInput& target) {
  ForwardInput draft = target;
  draft.input_params.multimodal = {};
  draft.input_params.embedding.deep_stacks_.clear();
  return draft;
}

}  // namespace xllm
