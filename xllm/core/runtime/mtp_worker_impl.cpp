/* Copyright 2025-2026 The xLLM Authors.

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

#include "mtp_worker_impl.h"

#include <glog/logging.h>

#if defined(USE_NPU)
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_set>

#include "common/metrics.h"
#if defined(USE_NPU) || defined(USE_MLU)
#include "framework/kv_cache_transfer/mooncake_kv_cache_transfer.h"
#endif
#include "core/framework/block/block_utils.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/constraint/draft_validation.h"
#include "core/framework/eplb/eplb_utils.h"
#include "core/framework/kv_cache/kv_cache_estimation.h"
#include "core/framework/model/mtp_utils.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/speculative/draft_config.h"
#include "core/util/seq_lens.h"
#include "core/util/tensor_helper.h"
#include "models/model_registry.h"
#if defined(USE_NPU)
#include "core/kernels/npu/tilelang/tilelang_ops_api.h"
#include "core/kernels/ops_api.h"
#endif
#include "core/framework/batch/decode_input_builder.h"
#include "core/framework/speculative/rejection_sampler.h"
#include "core/layers/common/attention_metadata_builder.h"
#include "core/layers/common/dsa_topk_share_plan.h"
#include "core/platform/platform.h"
#include "core/runtime/json_object_decode_adapter.h"
#include "runtime/llm_worker_impl.h"
#include "runtime/speculative_worker_impl.h"
#if defined(USE_MUSA)
#include "core/framework/model/model_sampling_input.h"
#include "core/runtime/musa_mtp_draft.h"
#endif
#include "util/pretty_print.h"
#include "util/slice.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {
constexpr uint64_t MBUF_SIZE = 128 * 1024 * 1024;

namespace {

void clear_draft_state(ModelInputParams& params) {
  params.clear_linear_attention_state();
  params.num_accepted_tokens = torch::Tensor();
  params.num_accepted_tokens_host.clear();
}

bool has_active_dp_tokens(const ForwardInput& input) {
  const ParallelInput& parallel = input.input_params.parallel;
  const std::vector<int32_t>& token_nums =
      parallel.raw_dp_global_token_nums.empty()
          ? parallel.dp_global_token_nums
          : parallel.raw_dp_global_token_nums;
  return std::any_of(token_nums.begin(), token_nums.end(), [](int32_t count) {
    return count > 0;
  });
}

void append_request_failures(ForwardOutput& destination,
                             const ForwardOutput& source) {
  destination.failed_request_ids.insert(destination.failed_request_ids.end(),
                                        source.failed_request_ids.begin(),
                                        source.failed_request_ids.end());
  destination.unsafe_request_ids.insert(destination.unsafe_request_ids.end(),
                                        source.unsafe_request_ids.begin(),
                                        source.unsafe_request_ids.end());
}

constexpr int64_t kMaxSpecVerifyGraphUpdateBlockTableWidth = (1 << 15) - 1;

void record_current_metadata_ready_event(ForwardInput& input, Stream& stream) {
  input.wait_for_metadata(stream);
  input.runtime_.metadata_ready_event = stream.record_event_or_sync();
}

void finalize_output_on_stream(ForwardOutput& output,
                               Stream& stream,
                               bool allow_async) {
  if (allow_async) {
    output.ready_event = stream.record_event();
    if (!output.ready_event) {
      CHECK_EQ(stream.synchronize(), 0);
    }
    return;
  }
  const int32_t ret = stream.synchronize();
  CHECK_EQ(ret, 0) << "failed to synchronize MTP compute stream, ret=" << ret;
  output.retained_inputs.clear();
}

#if defined(USE_NPU)
void clear_expanded_spec_verify_graph_input(ModelInputParams& input_params) {
  input_params.graph.expanded_kv_seq_lens = torch::Tensor();
  input_params.graph.expanded_block_tables = torch::Tensor();
  input_params.graph.expanded_paged_kv_indptr = torch::Tensor();
  input_params.graph.expanded_paged_kv_indices = torch::Tensor();
  input_params.graph.expanded_paged_kv_last_page_len = torch::Tensor();
  input_params.graph.expanded_tiling_data = torch::Tensor();
  input_params.graph.expanded_kv_seq_lens_vec.clear();
}

#endif

torch::Tensor clone_host_tensor(const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return tensor;
  }
  CHECK(tensor.device().is_cpu()) << "expected a CPU host tensor";
  return tensor.contiguous().clone();
}

torch::Tensor clone_host_block_table(const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return tensor;
  }
  CHECK(tensor.device().is_cpu()) << "expected a CPU host tensor";
  if (tensor.layout() == torch::kStrided && tensor.dim() == 2 &&
      tensor.scalar_type() == torch::kInt32 && tensor.is_contiguous() &&
      !tensor.is_neg() && !tensor.is_conj()) {
    // Keep an independent snapshot without launching an ATen parallel copy
    // team on every TP rank. Match clone's non-pinned CPU allocation.
    torch::Tensor snapshot =
        torch::empty(tensor.sizes(), tensor.options().pinned_memory(false));
    if (tensor.numel() != 0) {
      std::memcpy(snapshot.data_ptr(), tensor.data_ptr(), tensor.nbytes());
    }
    return snapshot;
  }
  return clone_host_tensor(tensor);
}

void stabilize_decode_host_tensors(ForwardInput& input) {
  input.token_ids_host = clone_host_tensor(input.token_ids_host);
  input.positions_host = clone_host_tensor(input.positions_host);
  input.input_params.attention.host.block_tables =
      clone_host_block_table(input.input_params.attention.host.block_tables);
  for (auto& entry : input.input_params.host_block_tables) {
    entry.table = clone_host_block_table(entry.table);
  }
}

void set_token_ids_device_tensor(ForwardInput& input,
                                 const torch::Tensor& token_ids,
                                 const torch::TensorOptions& token_options,
                                 Stream& compute_stream) {
  CHECK(token_ids.defined()) << "draft token_ids must be defined";
  torch::Tensor flat_token_ids = token_ids.flatten();
  CHECK_EQ(flat_token_ids.numel(), input.input_params.meta.num_sequences)
      << "draft token count must match num_sequences";

  c10::StreamGuard stream_guard = compute_stream.set_stream_guard();
  input.runtime_.device_tensors_ready = false;
  input.token_ids_host = torch::Tensor();
  input.token_ids =
      safe_to(flat_token_ids, token_options, /*non_blocking=*/true);
  input.runtime_.device_tensors_ready = true;
}

torch::Tensor to_cpu_int_tensor_for_read(const torch::Tensor& values) {
  return safe_to(values.flatten(),
                 torch::TensorOptions().dtype(torch::kInt).device(torch::kCPU),
                 false)
      .contiguous();
}

void check_mtp_decode_states(
    const std::vector<EmbeddingCache::DecodeState>& states,
    const ForwardInput& input,
    bool allow_overlap_fake_token,
    std::unordered_map<int32_t, std::string>& cleared_target_contexts) {
  const auto& request_ids = input.input_params.embedding.request_ids;
  const auto& embedding_ids = input.input_params.embedding.embedding_ids;
  const auto& token_ids_host = input.token_ids_host;
  CHECK_EQ(states.size(), request_ids.size())
      << "MTP decode request/state count mismatch";
  CHECK_EQ(embedding_ids.size(), states.size())
      << "MTP decode embedding/state count mismatch";
  CHECK_GE(token_ids_host.numel(), static_cast<int64_t>(states.size()))
      << "MTP decode token/state count mismatch";

  Slice<int32_t> token_ids = {token_ids_host.data_ptr<int32_t>(),
                              static_cast<size_t>(token_ids_host.numel())};
  for (int32_t i = 0; i < static_cast<int32_t>(states.size()); ++i) {
    const EmbeddingCache::DecodeState& state = states[i];
    const int32_t token_id = token_ids[i];
    const int32_t embedding_id = embedding_ids[i];
    if (!state.valid) {
      // Schedule overlap may dispatch a failed JSON request once after
      // eviction.
      auto it = cleared_target_contexts.find(embedding_id);
      if (it != cleared_target_contexts.end() &&
          (it->second.empty() || it->second == request_ids[i])) {
        LOG(WARNING) << "MTP decode skips row with cleared target context, "
                     << "request_id=" << request_ids[i]
                     << ", embedding_id=" << embedding_id;
        continue;
      }
      LOG(FATAL) << "MTP decode missing target state, request_id="
                 << request_ids[i] << ", embedding_id=" << embedding_id;
    }
    cleared_target_contexts.erase(embedding_id);
    CHECK_EQ(state.request_id, request_ids[i])
        << "MTP decode target state request mismatch";
    CHECK(state.embedding.defined())
        << "MTP decode target state embedding is undefined, request_id="
        << request_ids[i];
    if (token_id < 0) {
      CHECK(allow_overlap_fake_token)
          << "MTP decode fake token is only allowed with schedule overlap, "
          << "request_id=" << request_ids[i];
      CHECK_GE(state.token_id, 0)
          << "MTP decode fake token requires a valid cached target token, "
          << "request_id=" << request_ids[i];
      continue;
    }
    CHECK_EQ(state.token_id, token_id)
        << "MTP decode target state token mismatch, request_id="
        << request_ids[i];
  }
}

void replace_host_token_placeholders(ForwardInput& input,
                                     int32_t placeholder,
                                     const torch::Tensor& replacements,
                                     const torch::TensorOptions& token_options,
                                     bool refresh_device = true) {
  CHECK(replacements.defined())
      << "speculative replacement tokens must be defined";
  CHECK(input.token_ids_host.defined())
      << "token_ids_host must be defined before speculative token update";
  CHECK(input.token_ids_host.device().is_cpu())
      << "token_ids_host must stay on CPU";
  CHECK_EQ(input.token_ids_host.scalar_type(), torch::kInt)
      << "token_ids_host must be int32";

  input.runtime_.device_tensors_ready = false;
  torch::Tensor replacement_cpu = to_cpu_int_tensor_for_read(replacements);
  int32_t* token_ids = input.token_ids_host.data_ptr<int32_t>();
  const size_t num_token_ids =
      static_cast<size_t>(input.token_ids_host.numel());
  Slice<int32_t> replacement_ids = {
      replacement_cpu.data_ptr<int32_t>(),
      static_cast<size_t>(replacement_cpu.numel())};

  size_t replacement_idx = 0;
  for (size_t i = 0; i < num_token_ids; ++i) {
    if (token_ids[i] != placeholder) {
      continue;
    }
    CHECK_LT(replacement_idx, replacement_ids.size())
        << "not enough speculative replacement tokens";
    token_ids[i] = replacement_ids[replacement_idx++];
  }
  CHECK_EQ(replacement_idx, replacement_ids.size())
      << "unused speculative replacement tokens";

  if (refresh_device) {
    input.token_ids =
        safe_to(input.token_ids_host, token_options, /*non_blocking=*/true);
    input.runtime_.device_tensors_ready = true;
  }
}

void set_positions_tensor(ForwardInput& input,
                          const torch::Tensor& positions_host,
                          const torch::TensorOptions& device_options) {
  input.runtime_.device_tensors_ready = false;
  input.positions_host = positions_host;
  input.positions =
      safe_to(input.positions_host, device_options, /*non_blocking=*/true);
  input.runtime_.device_tensors_ready = true;
}

ParallelArgs mtp_draft_parallel_args(const ParallelArgs& parallel_args,
                                     const runtime::Options& options) {
  if (!options.enable_mtp_draft_body_tp1()) {
    return parallel_args;
  }
  CHECK(parallel_args.single_rank_group_ != nullptr)
      << "MTP draft body TP1 requires a single-rank process group";
  ParallelArgs draft_args = parallel_args;
  draft_args.rank(0)
      .world_size(1)
      .dp_size(1)
      .ep_size(1)
      .cp_size(1)
      .tp_size(1)
      .sp_size(1);
  draft_args.mapping_data(nlohmann::json{});
  draft_args.process_group_ = parallel_args.single_rank_group_;
  draft_args.dp_local_process_group_ = parallel_args.single_rank_group_;
  draft_args.lm_head_group_ = parallel_args.tp_group_;
  draft_args.tp_group_ = parallel_args.single_rank_group_;
  draft_args.cp_group_ = parallel_args.single_rank_group_;
  draft_args.moe_ep_group_ = parallel_args.single_rank_group_;
  draft_args.moe_tp_group_ = parallel_args.single_rank_group_;
  return draft_args;
}

struct AcceptedTokenMetadata {
  torch::Tensor accepted_lengths;
  torch::Tensor last_tokens;
  torch::Tensor base_positions;
  torch::Tensor base_kv_seq_lens;
};

AcceptedTokenMetadata accepted_lengths_and_offsets(
    const torch::Tensor& accepted_tokens,
    const torch::Tensor& base_positions,
    const torch::Tensor& base_kv_seq_lens) {
  CHECK_EQ(accepted_tokens.dim(), 2);
  const int64_t batch_size = accepted_tokens.size(/*dim=*/0);
  CHECK_GT(accepted_tokens.size(/*dim=*/1), 0);
  CHECK_GE(base_positions.numel(), batch_size);
  CHECK_GE(base_kv_seq_lens.numel(), batch_size);

  AcceptedTokenMetadata metadata;
  metadata.accepted_lengths =
      accepted_tokens.ge(/*other=*/0).sum(/*dim=*/1).to(/*dtype=*/torch::kLong);
  metadata.base_positions =
      base_positions.flatten()
          .slice(/*dim=*/0, /*start=*/0, /*end=*/batch_size)
          .to(/*dtype=*/torch::kLong) +
      metadata.accepted_lengths;
  metadata.base_kv_seq_lens =
      base_kv_seq_lens.flatten()
          .slice(/*dim=*/0, /*start=*/0, /*end=*/batch_size)
          .to(/*dtype=*/torch::kLong) +
      metadata.accepted_lengths;
  return metadata;
}

AcceptedTokenMetadata build_accepted_token_metadata(
    const torch::Tensor& accepted_tokens,
    const torch::Tensor& base_positions,
    const torch::Tensor& base_kv_seq_lens) {
  auto metadata = accepted_lengths_and_offsets(
      accepted_tokens, base_positions, base_kv_seq_lens);
  const torch::Tensor last_indices =
      (metadata.accepted_lengths - 1).clamp_min(/*min=*/0).unsqueeze(/*dim=*/1);
  metadata.last_tokens =
      accepted_tokens.gather(/*dim=*/1, last_indices).squeeze(/*dim=*/1);
  return metadata;
}

torch::Tensor build_device_cache_slots(const ModelInputParams& params,
                                       const torch::Tensor& positions,
                                       int32_t block_size) {
  CHECK_EQ(positions.dim(), 2);
  if (params.has_swa_block_table()) {
    return torch::zeros_like(positions,
                             positions.options().dtype(/*dtype=*/torch::kInt))
        .flatten();
  }
  return map_positions_to_cache_slots(
      params.attention.device.block_tables, positions, block_size);
}

void write_accepted_token_column(ForwardInput& validate_input,
                                 const torch::Tensor& last_tokens) {
  if (last_tokens.numel() > 0) {
    validate_input.token_ids.view({last_tokens.numel(), -1})
        .select(/*dim=*/1, /*index=*/0)
        .copy_(last_tokens.to(validate_input.token_ids.options()),
               /*non_blocking=*/true);
  }
  validate_input.runtime_.device_tensors_ready = true;
}

void prepare_later_draft_from_device_base(
    ForwardInput& draft_input,
    const ModelInputParams& block_table_source,
    const torch::Tensor& base_positions,
    const torch::Tensor& base_kv_seq_lens,
    int32_t position_offset,
    int32_t block_size) {
  CHECK(base_positions.defined());
  CHECK(base_kv_seq_lens.defined());
  CHECK_EQ(base_positions.dim(), 1);
  CHECK_EQ(base_kv_seq_lens.dim(), 1);
  CHECK_EQ(base_positions.numel(), base_kv_seq_lens.numel());
  CHECK_GT(position_offset, 0);

  torch::Tensor row_positions =
      (base_positions + position_offset).unsqueeze(/*dim=*/1);
  draft_input.positions =
      row_positions.flatten().to(draft_input.positions.options());
  draft_input.input_params.attention.device.new_cache_slots =
      build_device_cache_slots(block_table_source, row_positions, block_size);
  draft_input.input_params.attention.device.kv_seq_lens =
      (base_kv_seq_lens + position_offset)
          .to(draft_input.input_params.attention.device.kv_seq_lens.options());
}

void refresh_expanded_target_verify_metadata(
    ForwardInput& validate_input,
    const std::vector<int32_t>& accepted_base_kv_seq_lens,
    int32_t block_size) {
  auto& params = validate_input.input_params;
  const std::vector<int32_t>& q_seq_lens = params.attention.host.q_seq_lens;
  CHECK_EQ(q_seq_lens.size(), accepted_base_kv_seq_lens.size());
  CHECK_EQ(q_seq_lens.size(), static_cast<size_t>(params.meta.num_sequences));
  CHECK(!q_seq_lens.empty());

  auto& kv_seq_lens = params.attention.host.kv_seq_lens;
  kv_seq_lens.resize(q_seq_lens.size());
  params.meta.kv_max_seq_len = 0;
  for (size_t seq_idx = 0; seq_idx < q_seq_lens.size(); ++seq_idx) {
    const int32_t length =
        accepted_base_kv_seq_lens[seq_idx] + q_seq_lens[seq_idx] - 1;
    kv_seq_lens[seq_idx] = length;
    params.meta.kv_max_seq_len = std::max(params.meta.kv_max_seq_len, length);
  }
  params.graph.expanded_kv_seq_lens_vec =
      layer::AttentionMetadataBuilder::build_tokenwise_kv_seq_lens(
          params.attention.host);
  layer::AttentionMetadataBuilder::populate_expanded_layout(params.graph,
                                                            block_size);
}

MtpTopkStatePtr select_mtp_topk_state_for_next_step(
    const MtpTopkStatePtr& state,
    const SamplingParameters& sampling_params) {
  if (state == nullptr || !sampling_params.selected_token_idxes.defined()) {
    return state;
  }
  const torch::Tensor& selected_idxes = sampling_params.selected_token_idxes;
  if (selected_idxes.numel() == 0 ||
      state->num_rows() == selected_idxes.numel()) {
    return state;
  }
  if (selected_idxes.device().is_cpu()) {
    CHECK_GT(state->num_rows(), selected_idxes.max().item<int64_t>())
        << "MTP selected top-k index exceeds top-k rows.";
  }
  torch::Tensor index =
      selected_idxes
          .to(torch::dtype(/*dtype=*/torch::kLong).device(state->device()))
          .contiguous();
  return state->index_select_rows(index);
}

bool has_speculative_verify_block_table_layout(const ModelInputParams& params) {
  const auto& block_tables = params.attention.host.block_tables;
  const auto& typed_block_tables = params.host_block_tables;
  const int64_t num_sequences = params.meta.num_sequences;
  if (num_sequences <= 0) {
    return false;
  }
  const auto is_compatible = [num_sequences](const torch::Tensor& table) {
    return table.defined() && table.dim() == 2 &&
           table.size(/*dim=*/0) == num_sequences &&
           table.size(/*dim=*/1) > 0 && table.scalar_type() == torch::kInt32;
  };
  if (block_tables.defined()) {
    return is_compatible(block_tables);
  }
  if (!typed_block_tables.contains(/*type=*/BlockType::SWA)) {
    return false;
  }
  for (const BlockType type : {BlockType::SWA, BlockType::KV}) {
    const torch::Tensor* table = typed_block_tables.find(type);
    if (table != nullptr && !is_compatible(*table)) {
      return false;
    }
  }
  return true;
}

}  // namespace

void MTPWorkerImpl::TargetState::prepare_next_draft(
    ForwardInput& draft_input,
    const ModelInputParams& block_table_source,
    const torch::Tensor& embedding_placeholder,
    int32_t block_size) const {
#if defined(USE_NPU)
  if (!block_table_source.has_swa_block_table()) {
    const auto output = kernel::try_mtp_prepare_next_draft(
        accepted_tokens_,
        accepted_embeddings_,
        embedding_placeholder,
        base_positions_,
        base_kv_seq_lens_,
        block_table_source.attention.device.block_tables,
        block_size);
    if (output.has_value()) {
      draft_input.token_ids = output->token_ids;
      draft_input.positions = output->positions;
      draft_input.input_params.embedding.input_embedding = output->embeddings;
      auto& attention = draft_input.input_params.attention.device;
      const auto& kv_lengths = output->kv_seq_lens;
      attention.kv_seq_lens =
          torch::stack({kv_lengths - 1, kv_lengths}, /*dim=*/1).flatten();
      attention.new_cache_slots = output->cache_slots;
      layer::AttentionMetadataBuilder::prepare_draft_pair(
          draft_input.input_params, block_table_source, block_size);
      return;
    }
  }
#endif

  CHECK_EQ(accepted_embeddings_.dim(), 3);
  const auto accepted = accepted_lengths_and_offsets(
      accepted_tokens_, base_positions_, base_kv_seq_lens_);
  CHECK_EQ(accepted_embeddings_.size(/*dim=*/0),
           accepted_tokens_.size(/*dim=*/0));
  const auto& lengths = accepted.accepted_lengths;
  const auto last = (lengths - 1).clamp_min(/*min=*/0);
  const auto indices =
      torch::stack({(last - 1).clamp_min(/*min=*/0), last}, /*dim=*/1);
  auto embeddings = accepted_embeddings_.gather(
      /*dim=*/1,
      indices.unsqueeze(/*dim=*/2).expand(
          {-1, -1, accepted_embeddings_.size(/*dim=*/2)}));
  auto previous_embeddings = embeddings.select(/*dim=*/1, /*index=*/0);
  previous_embeddings.copy_(
      torch::where(lengths.gt(/*other=*/1).unsqueeze(/*dim=*/1),
                   previous_embeddings,
                   embedding_placeholder.expand_as(previous_embeddings)));

  const auto& base = accepted.base_positions;
  const torch::Tensor previous = base - 1;
  draft_input.positions = torch::stack({previous, base}, /*dim=*/1)
                              .flatten()
                              .to(draft_input.positions.options());
  auto& attention = draft_input.input_params.attention.device;
  const auto& kv_lengths = accepted.base_kv_seq_lens;
  attention.kv_seq_lens = torch::stack({kv_lengths - 1, kv_lengths}, /*dim=*/1)
                              .flatten()
                              .to(attention.kv_seq_lens.options());
  torch::Tensor previous_cache_positions = torch::where(
      lengths.eq(accepted_tokens_.size(/*dim=*/1)), previous, base + 1);
  torch::Tensor cache_positions = torch::stack({previous_cache_positions, base},
                                               /*dim=*/1);
  draft_input.input_params.attention.device.new_cache_slots =
      build_device_cache_slots(block_table_source, cache_positions, block_size);
  draft_input.token_ids = accepted_tokens_.gather(/*dim=*/1, indices)
                              .flatten()
                              .to(draft_input.token_ids.options());
  draft_input.input_params.embedding.input_embedding =
      embeddings.flatten(/*start_dim=*/0, /*end_dim=*/1);
#if defined(USE_NPU)
  if (block_table_source.attention.device.block_tables.defined()) {
    layer::AttentionMetadataBuilder::prepare_draft_pair(
        draft_input.input_params, block_table_source, block_size);
  }
#endif
}

void MTPWorkerImpl::TargetState::prepare_target_verify(
    ForwardInput& validate_input,
    int32_t block_size) const {
  CHECK(validate_input.token_ids.defined());
  CHECK(validate_input.positions.defined());
  CHECK_EQ(accepted_tokens_.dim(), 2);
  const int64_t batch_size = accepted_tokens_.size(/*dim=*/0);
  const int64_t validate_width = accepted_tokens_.size(/*dim=*/1);
  const int64_t token_count = batch_size * validate_width;
  CHECK_EQ(validate_input.token_ids.numel(), token_count);
  CHECK_EQ(validate_input.positions.numel(), token_count);

  auto& attention = validate_input.input_params.attention.device;
  auto& graph = validate_input.input_params.graph;
  CHECK_EQ(attention.kv_seq_lens.numel(), batch_size);
  AcceptedTokenMetadata metadata = build_accepted_token_metadata(
      accepted_tokens_, base_positions_, base_kv_seq_lens_);
  torch::Tensor offsets =
      torch::arange(validate_width, metadata.base_positions.options());
  torch::Tensor offsets_row = offsets.unsqueeze(/*dim=*/0);
  torch::Tensor position_rows =
      metadata.base_positions.unsqueeze(/*dim=*/1) + offsets_row;
  validate_input.positions =
      position_rows.flatten().to(validate_input.positions.options());
  attention.new_cache_slots = build_device_cache_slots(
      validate_input.input_params, position_rows, block_size);
  attention.kv_seq_lens = (metadata.base_kv_seq_lens + validate_width - 1)
                              .to(attention.kv_seq_lens.options());
  if (graph.has_expanded_decode()) {
    graph.expanded_kv_seq_lens =
        (metadata.base_kv_seq_lens.unsqueeze(/*dim=*/1) + offsets_row)
            .flatten()
            .to(graph.expanded_kv_seq_lens.options());
  }

  write_accepted_token_column(validate_input, metadata.last_tokens);
}

runtime::Options MTPWorkerImpl::draft_options(const runtime::Options& options) {
  CHECK_GT(options.num_speculative_tokens(), 0);
  CHECK_LT(options.num_speculative_tokens(),
           std::numeric_limits<int32_t>::max());
  runtime::Options draft_options = options;
  draft_options.enable_schedule_overlap(/*value=*/false)
      .backend(/*value=*/"llm")
      .is_draft_engine(/*value=*/true)
      .num_speculative_tokens(/*value=*/0)
      .num_draft_steps(options.num_speculative_tokens())
      .enable_graph_aux_hidden_states(/*value=*/true);
  return draft_options;
}

MTPWorkerImpl::MTPWorkerImpl(const ParallelArgs& parallel_args,
                             const torch::Device& device,
                             const runtime::Options& options,
                             WorkerType worker_type)
    : MTPWorkerImpl(parallel_args,
                    device,
                    options,
                    draft_options(options),
                    worker_type) {}

MTPWorkerImpl::MTPWorkerImpl(const ParallelArgs& parallel_args,
                             const torch::Device& device,
                             const runtime::Options& options,
                             runtime::Options draft_options,
                             WorkerType worker_type)
    : DraftModelSpecWorkerImpl(parallel_args,
                               device,
                               options,
                               {mtp_draft_parallel_args(parallel_args, options),
                                std::move(draft_options)},
                               worker_type) {}

MTPWorkerImpl::~MTPWorkerImpl() = default;

void MTPWorkerImpl::apply_target_model_overrides(ModelArgs& args) const {
  SpeculativeWorkerImpl::apply_target_model_overrides(args);
#if defined(USE_NPU)
  if (SpeculativeConfig::is_mtp_algorithm(options_.speculative_algorithm()) &&
      (util::is_deepseek_v4_model_type(args.model_type()) ||
       is_glm5_next_target_model(args))) {
    args.num_speculative_tokens(options_.num_speculative_tokens());
  }
#endif
}

void MTPWorkerImpl::apply_draft_model_overrides(ModelArgs& args) const {
  configure_mtp_family_draft(
      args, draft_impl_->get_options().num_speculative_tokens());
}

void MTPWorkerImpl::on_target_model_loaded() {
  embedding_size_ = impl_->hidden_size();
}

int64_t MTPWorkerImpl::get_embedding_placeholder_size() const {
  // DeepSeek-V4 MTP stashes the pre-hc_head 3D hidden flattened to
  // [num_tokens, hc_mult*hidden], so the cache placeholder must cover
  // hc_mult*hidden per row.
  if (impl_ != nullptr) {
    const ModelArgs& args = impl_->context_.get_model_args();
    return mtp_hidden_state_width(args);
  }
  return static_cast<int64_t>(embedding_size_);
}

KVCacheShape MTPWorkerImpl::draft_kv_cache_shape(
    const KVCacheShape& target_kv_cache_shape) const {
  if (options_.enable_mtp_draft_body_tp1()) {
    return build_draft_kv_cache_shape(target_kv_cache_shape,
                                      /*draft_world_size=*/1);
  }
  return target_kv_cache_shape;
}

bool MTPWorkerImpl::positions_are_decoupled_from_kv_length() const {
  if (impl_ == nullptr) {
    return false;
  }
  const ModelArgs& target_args = impl_->context_.get_model_args();
  return !target_args.rope_scaling_mrope_section().empty();
}

bool MTPWorkerImpl::supports_explicit_spec_verify_replay_update() const {
#if defined(USE_NPU)
  return KernelConfig::get_instance().npu_kernel_backend() == "TORCH" &&
         !ModelConfig::is_python_model_impl(context_.get_model_impl());
#else
  return false;
#endif
}

bool MTPWorkerImpl::should_use_explicit_spec_verify_replay_update(
    const ForwardInput& input) const {
#if defined(USE_NPU)
  const torch::Tensor& block_tables =
      input.input_params.attention.host.block_tables;
  if (!::xllm::ExecutionConfig::get_instance().enable_graph() ||
      !::xllm::ExecutionConfig::get_instance()
           .enable_graph_mode_decode_no_padding() ||
      !supports_explicit_spec_verify_replay_update() || impl_ == nullptr ||
      options_.block_size() <= 0 ||
      !has_speculative_verify_block_table_layout(input.input_params)) {
    return false;
  }
  if (spec_verify_block_table_width(block_tables) >
      kMaxSpecVerifyGraphUpdateBlockTableWidth) {
    return false;
  }
  const int64_t spec_width =
      static_cast<int64_t>(options_.num_speculative_tokens()) + 1;
  return kernel::npu::tilelang::supports_uniform_decode_replay(
      spec_width, options_.block_size());
#else
  (void)input;
  return false;
#endif
}

int64_t MTPWorkerImpl::spec_verify_block_table_width(
    const torch::Tensor& block_tables) const {
  const int64_t capacity = util::verify_block_table_capacity(
      impl_->context_.get_model_args().max_position_embeddings(),
      options_.block_size());
  if (block_tables.defined()) {
    CHECK_LE(block_tables.size(/*dim=*/1), capacity)
        << "block table width exceeds the model position capacity";
  }
  return capacity;
}

void MTPWorkerImpl::ensure_spec_verify_control_block_table(
    ModelInputParams& params,
    bool fixed_width) {
  auto& block_tables = params.attention.host.block_tables;
  if (block_tables.defined()) {
    return;
  }
  CHECK(params.has_swa_block_table())
      << "missing model-managed block tables for spec verify";
  const int64_t num_sequences = params.meta.num_sequences;
  CHECK_GT(num_sequences, 0);
  const auto block_table_capacity = spec_verify_block_table_width(block_tables);
  const auto active_width =
      fixed_width ? block_table_capacity
                  : util::kv_page_count(params.meta.kv_max_seq_len,
                                        options_.block_size());
  CHECK_LE(active_width, block_table_capacity);
  const int64_t row_capacity = std::max(
      num_sequences, static_cast<int64_t>(options_.max_seqs_per_batch()));
  const bool needs_allocation =
      !spec_verify_control_block_table_buffer_.defined() ||
      spec_verify_control_block_table_buffer_.size(0) < row_capacity ||
      spec_verify_control_block_table_buffer_.size(1) < block_table_capacity;
  if (needs_allocation) {
    spec_verify_control_block_table_buffer_ =
        torch::zeros({row_capacity, block_table_capacity},
                     torch::TensorOptions()
                         .dtype(/*dtype=*/torch::kInt32)
                         .device(/*device=*/torch::kCPU)
                         .pinned_memory(/*pinned_memory=*/true));
  }

  block_tables = spec_verify_control_block_table_buffer_
                     .narrow(/*dim=*/0, /*start=*/0, num_sequences)
                     .narrow(/*dim=*/1, /*start=*/0, active_width);
}

bool MTPWorkerImpl::requires_full_target_replay() const {
  return draft_extend_mode_ == DraftExtendMode::VERIFIER_PREFIX;
}

void MTPWorkerImpl::on_draft_model_loaded(const std::string&) {
#if defined(USE_MUSA)
  if (!ModelConfig::is_python_model_impl(context_.get_model_impl()) &&
      impl_ != nullptr && draft_impl_ != nullptr) {
    const auto& speculative_config = SpeculativeConfig::get_instance();
    const std::string& draft_vocab_path =
        speculative_config.mtp_draft_vocab_path();
    constexpr int64_t kTargetLmHeadExactTopK = 8;
    constexpr int64_t kBlockFp8Rows = 128;
    if (speculative_config.enable_mtp_draft_fp8_lm_head() ||
        !draft_vocab_path.empty()) {
      auto target_head = impl_->get_lm_head();
      layer::LmHead draft_head(draft_impl_->context_);
      if (draft_vocab_path.empty()) {
        draft_head->load_block_fp8_from(target_head->weight());
      } else {
        const ParallelArgs& parallel =
            draft_impl_->context_.get_parallel_args();
        const int64_t local_rows = target_head->weight().size(0);
        ProcessGroup* pg = parallel.lm_head_group_ != nullptr
                               ? parallel.lm_head_group_
                               : parallel.tp_group_;
        CHECK(pg != nullptr) << "MTP draft vocab requires a process group";
        const int64_t world_size = static_cast<int64_t>(pg->world_size());
        const int64_t rank = static_cast<int64_t>(pg->rank());
        const int64_t global_vocab_size = local_rows * world_size;
        const int64_t rank_start = rank * local_rows;
        const int64_t rank_end = rank_start + local_rows;
        std::ifstream file(draft_vocab_path);
        CHECK(file.is_open())
            << "failed to open MTP draft vocab file " << draft_vocab_path;
        std::vector<int64_t> ids;
        int64_t id = 0;
        while (file >> id) {
          CHECK(id >= 0 && id < global_vocab_size);
          if (id >= rank_start && id < rank_end) {
            ids.emplace_back(id - rank_start);
          }
        }
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        const int64_t kept =
            (static_cast<int64_t>(ids.size()) / kBlockFp8Rows) * kBlockFp8Rows;
        CHECK_GT(kept, 0);
        ids.resize(static_cast<size_t>(kept));
        draft_head->load_block_fp8_rows_from(target_head->weight(),
                                             torch::tensor(ids, torch::kLong));
      }
      draft_impl_->set_lm_head(draft_head);
      LOG(INFO) << "MTP draft proposes with a block-FP8 LM head"
                << (draft_vocab_path.empty()
                        ? std::string()
                        : " over the token ids in " + draft_vocab_path)
                << ".";
    }
    if (speculative_config.enable_mtp_target_fp8_lm_head()) {
      layer::LmHead target_head(impl_->context_);
      target_head->load_block_fp8_with_exact_top_k_from(
          impl_->get_lm_head()->weight(), kTargetLmHeadExactTopK);
      impl_->set_lm_head(target_head);
      LOG(INFO) << "MTP target verifies with a block-FP8 LM head whose "
                << kTargetLmHeadExactTopK
                << " best logits per token are recomputed exactly.";
    }
  }
#endif
  std::string resolved_draft_model_name;
  std::string error_message;
  CHECK(resolve_model_registration_name(
      draft_impl_->context_.get_model_args().model_type(),
      &resolved_draft_model_name,
      &error_message))
      << error_message;
  const MtpModelCapabilities capabilities =
      ModelRegistry::get_mtp_capabilities(resolved_draft_model_name);
  const bool is_python_target =
      ModelConfig::is_python_model_impl(context_.get_model_impl());
  const bool is_python_draft =
      ModelConfig::is_python_model_impl(draft_impl_->context_.get_model_impl());
  const bool python = is_python_target || is_python_draft;
  draft_extend_mode_ = DraftExtendMode::HOST;
  continuous_drafts_ = false;
  requires_primary_table_ = false;
  if (capabilities.supports_accepted_span_replay &&
      !(python && capabilities.allow_tail_fallback)) {
    std::string target_name;
    CHECK(resolve_model_registration_name(
        context_.get_model_args().model_type(), &target_name, &error_message))
        << error_message;
    const auto target = ModelRegistry::get_mtp_capabilities(target_name);
    CHECK(!python && target.supports_replay_target &&
          target.replay_family == capabilities.replay_family &&
          target.replay_family != MtpReplayFamily::NONE)
        << "Incompatible draft context update: target=" << target_name
        << ", draft=" << resolved_draft_model_name;
    draft_extend_mode_ = DraftExtendMode::VERIFIER_PREFIX;
    return;
  }
#if defined(USE_NPU)
  if (!enable_schedule_overlap() || !device_.unwrap().is_privateuseone()) {
    return;
  }
  const auto& backend = KernelConfig::get_instance().npu_kernel_backend();
  const auto& draft = draft_impl_->context_.get_model_args();
  const auto& type = draft.model_type();
  if (backend == "ATB" && type == "glm_moe_dsa_mtp") {
    draft_extend_mode_ = DraftExtendMode::DEVICE;
    continuous_drafts_ = true;
    return;
  }
  if (backend != "TORCH" || parallel_args_.dp_size() != 1) {
    return;
  }
  if (is_qwen3_5_mtp_model_type(type)) {
    draft_extend_mode_ = DraftExtendMode::DEVICE;
    return;
  }
  if (!is_python_target || !is_python_draft) {
    return;
  }
  const auto& model = context_.get_model_args();
  const bool dsa =
      (model.model_type() == "deepseek_v32" && type == "deepseek_v32_mtp") ||
      (model.model_type() == "glm_moe_dsa" && type == "glm_moe_dsa_mtp");
  continuous_drafts_ = dsa && model.index_topk() > 0 && draft.index_topk() > 0;
  if (continuous_drafts_ ||
      (model.model_type() == "glm_loop" && type == "glm_loop_mtp" &&
       ExecutionConfig::get_instance().enable_graph())) {
    draft_extend_mode_ = DraftExtendMode::DEVICE;
    requires_primary_table_ = true;
  }
#endif
}

bool MTPWorkerImpl::owns_npu_parallel_input_prepare() const { return false; }

void MTPWorkerImpl::drain_pending_draft_contexts() {
  if (!pending_draft_context_) {
    return;
  }
  const int32_t ret = compute_stream_->synchronize();
  CHECK_EQ(ret, 0) << "failed to drain final MTP draft prelaunch, ret=" << ret;
  pending_draft_context_.reset();
}

std::optional<ForwardOutput> MTPWorkerImpl::run_forward(
    WorkerImpl& worker,
    const ForwardInput& input,
    Stream& prepare_stream,
    ForwardInput& processed_input) {
  worker.prepare_work_before_execute_on_stream(
      input,
      processed_input,
      prepare_stream,
      &prepare_stream != compute_stream_.get());
  return worker.execute_no_sync_on_stream(
      processed_input, *compute_stream_, /*record_ready_event=*/false);
}

std::optional<ForwardOutput> MTPWorkerImpl::step_empty(
    const ForwardInput& input) {
  const bool use_prelaunched_first_draft = reuse_prelaunched_first_draft(input);
  flush_pending_target_context();
  if (skip_dense_idle_forward(parallel_args_,
                              context_.get_model_args(),
                              input.input_params.meta.is_graph_warmup) &&
      input.transfer_kv_infos.empty()) {
    drain_pending_draft_contexts();
    ForwardOutput output;
    finalize_output_on_stream(
        output, *compute_stream_, enable_schedule_overlap());
    return output;
  }

  if (!input.input_params.meta.batch_forward_type.is_decode()) {
    ForwardInput target_prepared;
    ForwardInput draft_prepared;
    auto output = run_forward(*impl_, input, *prepare_stream_, target_prepared);
    // An instance-wide Prefill KV rejection returns no target embeddings,
    // even on idle replicas that have no request IDs to report as failed.
    if (!output.has_value() || !output->sample_output.embeddings.defined()) {
      return output;
    }
    auto draft_output = run_forward(*draft_impl_,
                                    make_llm_draft_input(input),
                                    *prepare_stream_,
                                    draft_prepared);
    if (draft_output.has_value()) {
      transfer_retained_inputs(*output, draft_output.value());
      append_request_failures(*output, draft_output.value());
    }
    output->sample_output.embeddings = torch::Tensor();
    output->sample_output.selected_embeddings = torch::Tensor();
    finalize_output_on_stream(
        *output, *compute_stream_, enable_schedule_overlap());
    return output;
  } else {
    ForwardInput draft_extend_prepared;
    std::vector<ForwardInput> draft_step_prepared(
        options_.num_speculative_tokens());
    ForwardInput target_prepared;
    std::vector<ForwardOutput> draft_outputs;
    draft_outputs.reserve(options_.num_speculative_tokens());

    // Empty ranks still replay the same draft graph as ranks with target
    // context.
    ForwardInput draft_input = make_llm_draft_input(input);
    draft_input.input_params.embedding.input_embedding =
        embedding_cache_->embedding_placeholder().unsqueeze(0);
    ForwardInput new_input = draft_input;
    new_input.input_params.meta.mtp_draft_step = 0;
    const int32_t extend_width = requires_full_target_replay()
                                     ? options_.num_speculative_tokens() + 1
                                     : 2;
    scale_speculative_parallel_token_counts(new_input.input_params,
                                            extend_width);
    if (use_prelaunched_first_draft) {
      draft_outputs.emplace_back(
          consume_prelaunched_first_draft(draft_extend_prepared));
    } else {
      draft_outputs.emplace_back(
          run_forward(
              *draft_impl_, new_input, *prepare_stream_, draft_extend_prepared)
              .value());
    }

    for (int32_t i = 1; i < options_.num_speculative_tokens(); ++i) {
      // Idle DP shards must replay the same compute/reuse graph as busy peers.
      draft_input.input_params.meta.mtp_draft_step = i;
      draft_outputs.emplace_back(run_forward(*draft_impl_,
                                             draft_input,
                                             *prepare_stream_,
                                             draft_step_prepared[i])
                                     .value());
    }

    prepare_empty_validate_inputs(input, new_input);
    ForwardOutput output =
        run_forward(*impl_, new_input, *prepare_stream_, target_prepared)
            .value();
    for (ForwardOutput& draft_output : draft_outputs) {
      transfer_retained_inputs(output, draft_output);
      append_request_failures(output, draft_output);
    }
    output.sample_output.embeddings = torch::Tensor();
    output.sample_output.selected_embeddings = torch::Tensor();
    finalize_output_on_stream(
        output, *compute_stream_, enable_schedule_overlap());
    if (can_prelaunch_next_first_draft(input)) {
      ForwardInput next_first_draft_input = draft_input;
      scale_parallel_token_counts(next_first_draft_input.input_params.parallel,
                                  /*multiplier=*/2);
      submit_pending_first_draft(input, std::move(next_first_draft_input));
    }
    return output;
  }
}

std::optional<ForwardOutput> MTPWorkerImpl::step_prefill(
    const ForwardInput& input) {
  flush_pending_target_context();

  Timer target_timer;
  ForwardInput target_prepared;
  ForwardInput draft_prepared;

  // run the target model to get first token and hidden states
  ForwardOutput output =
      run_forward(*impl_, input, *prepare_stream_, target_prepared).value();
  COUNTER_ADD(speculative_execution_latency_seconds_target,
              target_timer.elapsed_seconds());
  if (!output.sample_output.embeddings.defined() &&
      !output.failed_request_ids.empty()) {
    return output;
  }

  // MTP path that depends on hidden states.
  ForwardInput prefill_input;
  prepare_prefill_inputs(input, prefill_input);

  // prepare input for draft model
  auto& embeddings = output.sample_output.embeddings;
  check_draft_input_embedding(embeddings, "prefill");

  {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    // Target prefill seeds the MTP decode cache. Under orthogonal CP x TP each
    // CP shard samples independently unless this token is synchronized across
    // both axes; caching divergent tokens makes the first decode input disagree
    // with the non-driver CP shard's DecodeState.
    synchronize_speculative_tokens(
        output.sample_output.next_tokens,
        get_optimization_config().enable_spec_token_broadcast &&
            input.sampling_params.sampling_mode != SamplingMode::GREEDY);
    if (embeddings.defined()) {
      prefill_input.input_params.embedding.input_embedding = embeddings.clone();
    }
    if (output.sample_output.next_tokens.defined()) {
      replace_host_token_placeholders(prefill_input,
                                      -1,
                                      output.sample_output.next_tokens,
                                      prefill_input.token_ids.options());
    }
    if (embeddings.defined() || output.sample_output.next_tokens.defined()) {
      record_current_metadata_ready_event(prefill_input, *compute_stream_);
    }
  }
  // generate kv cache for draft model
  Timer draft_timer;
  ForwardOutput draft_output =
      run_forward(*draft_impl_, prefill_input, *prepare_stream_, draft_prepared)
          .value();
  {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    draft_vocab_.remap(draft_output.sample_output);
  }
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              draft_timer.elapsed_seconds());

  if (input.sampling_params.selected_token_idxes.defined()) {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    const torch::Tensor& target_hidden =
        output.sample_output.selected_embeddings.defined()
            ? output.sample_output.selected_embeddings
            : embeddings;
    output.sample_output.embeddings =
        embedding_cache_
            ->write_prefill_target_context(
                input.input_params.embedding.embedding_ids,
                input.input_params.embedding.request_ids,
                output.sample_output.next_tokens,
                target_hidden,
                input.sampling_params.selected_token_idxes,
                input.positions)
            .detach();
  } else {
    output.sample_output.embeddings = torch::Tensor();
  }
  output.sample_output.selected_embeddings = torch::Tensor();

  transfer_retained_inputs(output, draft_output);
  append_request_failures(output, draft_output);
  finalize_output_on_stream(
      output, *compute_stream_, enable_schedule_overlap());

  if (!enable_schedule_overlap() && !driver_ && !dp_driver_ &&
      !::xllm::EPLBConfig::get_instance().enable_eplb()) {
    if (!output.failed_request_ids.empty()) {
      return make_failed_output(std::move(output.failed_request_ids),
                                std::move(output.unsafe_request_ids));
    }
    return std::nullopt;
  }
  return output;
}

void MTPWorkerImpl::prepare_prefill_inputs(const ForwardInput& input,
                                           ForwardInput& prefill_input) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  prefill_input = make_llm_draft_input(input).to(device_, dtype_);
  prepare_draft_sampling(prefill_input.sampling_params);
  prefill_input.runtime_.metadata_ready_event.reset();
  auto& input_params = prefill_input.input_params;
  // The Qwen draft is a pure full-attention model; without this cleanup the
  // target's recurrent slot metadata makes MTP prefill enter a stateful path
  // it has neither a validity mask nor a recurrent cache for.
  // Full-attention KPool drafts still own per-request compression tails.
  if (!draft_impl_->has_request_state_cache()) {
    input_params.clear_linear_attention_state();
  }
  auto& extra_token_ids = input_params.embedding.extra_token_ids;

  const torch::Tensor& token_ids = input.token_ids_host;
  Slice<int32_t> tokens_ids_slice = {token_ids.data_ptr<int32_t>(),
                                     static_cast<size_t>(token_ids.numel())};

  int32_t start_idx = 0;
  std::vector<int32_t> new_token_ids;
  new_token_ids.reserve(token_ids.numel());
  for (int32_t i = 0; i < input_params.meta.num_sequences; ++i) {
    int32_t q_len = input_params.get_q_seq_len(i);
    Slice<int32_t> tokens_ids_slice_i =
        tokens_ids_slice.slice(start_idx + 1, start_idx + q_len);
    start_idx += q_len;
    new_token_ids.insert(new_token_ids.end(),
                         tokens_ids_slice_i.begin(),
                         tokens_ids_slice_i.end());
    new_token_ids.emplace_back(extra_token_ids[i]);
  }
  prefill_input.runtime_.device_tensors_ready = false;
  prefill_input.token_ids_host = make_pinned_cpu_tensor(new_token_ids);
  prefill_input.token_ids = safe_to(prefill_input.token_ids_host,
                                    prefill_input.positions.options(),
                                    /*non_blocking=*/true);
  prefill_input.runtime_.device_tensors_ready = true;
  prefill_input.runtime_.metadata_ready_event =
      prepare_stream_->record_event_or_sync();
}

void MTPWorkerImpl::prepare_draft_sampling(
    SamplingParameters& sampling_params) const {
  sampling_params.filter_mask = torch::Tensor();
  sampling_params.filter_bitmask = torch::Tensor();
  if (!options_.enable_probabilistic_draft()) {
    force_greedy_draft_sampling(sampling_params);
  } else {
    sampling_params.logprobs = false;
    sampling_params.max_top_logprobs = 0;
  }
}

std::optional<ForwardOutput> MTPWorkerImpl::step_decode(
    const ForwardInput& raw_input) {
  CHECK(embedding_cache_ != nullptr) << "MTP embedding cache is not allocated";
  if (!raw_input.json_object_states.empty()) {
    CHECK_EQ(raw_input.sample_sequence_ids.size(),
             raw_input.json_object_states.size())
        << "MTP JSON sequence ids must match grammar state rows";
    CHECK_EQ(raw_input.input_params.embedding.embedding_ids.size(),
             raw_input.json_object_states.size())
        << "MTP JSON embedding ids must match grammar state rows";
  }
  ForwardInput input = raw_input;
  stabilize_decode_host_tensors(input);
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  const bool combined_first_draft_available =
      draft_extend_mode(input) == DraftExtendMode::DEVICE;
  const bool use_prelaunched_first_draft = reuse_prelaunched_first_draft(input);
  const bool matching_device_target_context =
      combined_first_draft_available && pending_target_context_.has_value() &&
      pending_target_context_->failed_rows.empty() &&
      pending_target_context_->embedding_ids ==
          input.input_params.embedding.embedding_ids &&
      pending_target_context_->request_ids ==
          input.input_params.embedding.request_ids;
  const bool use_device_target_context =
      matching_device_target_context &&
      device_target_context_ready_for_batch(input);
  const auto& pending_target = pending_target_context_;
  const TargetState target_device_state =
      pending_target ? pending_target->device_state : TargetState{};
  const StreamEventPtr target_context_ready_event =
      pending_target ? pending_target->ready_event : nullptr;
  if (!use_device_target_context) {
    // Batch transitions are uncommon in steady decode.  Materialize the most
    // recent target state only for that fallback; the normal path below never
    // synchronizes the worker thread with the NPU.
    flush_pending_target_context();
    if (matching_device_target_context) {
      // The first target-context publication for a new batch establishes the
      // scheduler's corrected position/KV base. Subsequent publications can
      // derive that base fully on device without waiting for the scheduler.
      device_context_ready_embedding_ids_ =
          input.input_params.embedding.embedding_ids;
      device_context_ready_request_ids_ =
          input.input_params.embedding.request_ids;
    } else if (combined_first_draft_available &&
               !device_target_context_ready_for_batch(input)) {
      device_context_ready_embedding_ids_.clear();
      device_context_ready_request_ids_.clear();
    }
  }
  std::vector<ForwardOutput> draft_outputs;
  ForwardInput validate_input;
  ForwardInput current_draft_input, next_step_input;
  std::vector<ForwardInput> draft_prepared(num_speculative_tokens);
  Timer draft_timer;

  const auto& embedding = input.input_params.embedding;
  if (embedding.mtp_bootstrap_embeddings.defined()) {
    CHECK(input.token_ids_host.defined())
        << "MTP bootstrap requires host token ids";
    CHECK(input.token_ids_host.device().is_cpu())
        << "MTP bootstrap host token ids must be on CPU";
    CHECK_EQ(input.token_ids_host.scalar_type(), torch::kInt)
        << "MTP bootstrap host token ids must be int32";

    const auto& bootstrap_token_indices = embedding.mtp_bootstrap_row_idxes;
    const size_t num_bootstrap_embeddings = bootstrap_token_indices.size();
    CHECK(num_bootstrap_embeddings == 0 ||
          embedding.mtp_bootstrap_embeddings.dim() == 2)
        << "MTP bootstrap embeddings must have one feature vector per row";
    CHECK_EQ(embedding.mtp_bootstrap_embeddings.size(/*dim=*/0),
             static_cast<int64_t>(num_bootstrap_embeddings))
        << "MTP bootstrap row count mismatch";
    const Slice<int32_t> token_ids = tensor_slice(input.token_ids_host);
    const bool has_multimodal_positions = input.positions.dim() == 2;
    for (const int32_t token_index : bootstrap_token_indices) {
      CHECK_GE(token_index, 0) << "MTP bootstrap row index should be valid";
      const size_t forward_token_index = static_cast<size_t>(token_index);
      CHECK_LT(forward_token_index, embedding.embedding_ids.size())
          << "MTP bootstrap row index exceeds embedding ids";
      CHECK_LT(forward_token_index, embedding.request_ids.size())
          << "MTP bootstrap row index exceeds request ids";
      CHECK_LT(forward_token_index, token_ids.size())
          << "MTP bootstrap row index exceeds token ids";
      CHECK(!has_multimodal_positions ||
            token_index < input.positions.size(/*dim=*/1))
          << "MTP bootstrap row index exceeds multimodal positions";
      const int32_t embedding_id = embedding.embedding_ids[forward_token_index];
      CHECK_GE(embedding_id, 0) << "MTP bootstrap embedding id should be valid";
      CHECK_LT(static_cast<size_t>(embedding_id), embedding_cache_->capacity())
          << "MTP bootstrap embedding id exceeds cache capacity";
      CHECK_GE(token_ids[forward_token_index], 0)
          << "MTP bootstrap token should be valid";
    }

    const torch::Tensor bootstrap_embeddings =
        safe_to(embedding.mtp_bootstrap_embeddings,
                torch::dtype(dtype_).device(device_));
    for (size_t i = 0; i < num_bootstrap_embeddings; ++i) {
      const int32_t token_index = bootstrap_token_indices[i];
      embedding_cache_->write_mtp_bootstrap_context(
          embedding.embedding_ids[token_index],
          embedding.request_ids[token_index],
          token_ids[token_index],
          bootstrap_embeddings[i],
          has_multimodal_positions
              ? input.positions.select(/*dim=*/1, token_index)
              : torch::Tensor());
    }
  }

  std::optional<ForwardInput> draft_template;
  bool use_recursive_draft = false;
  std::optional<SamplingParameters> draft_sampling;
#if defined(USE_MUSA)
  draft_sampling.emplace(input.sampling_params);
  {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    prepare_draft_sampling(*draft_sampling);
  }
  use_recursive_draft = musa::supports_recursive_mtp(
      draft_impl_->context_,
      parallel_args_,
      input,
      *draft_sampling,
      draft_impl_->get_causal_lm()->d2t().defined());
#endif
  if (!use_prelaunched_first_draft && use_device_target_context) {
    // Build fixed-shape host metadata immediately while target verification is
    // still running. Use the maximum accepted draft offset for conservative
    // graph planning; actual values replace every device tensor below.
    auto states = advance_first_draft_template(draft_template.emplace(input));
    prepare_draft_extend_inputs(*draft_template,
                                states,
                                current_draft_input,
                                /*force_two_rows=*/true,
                                /*wait_for_compute_stream=*/true,
                                std::move(draft_sampling));
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    prepare_draft_from_pending_target(current_draft_input, input);
  } else if (!use_prelaunched_first_draft) {
    // First decode after prefill and batch transitions use the host cache.
    std::vector<EmbeddingCache::DecodeState> last_states =
        embedding_cache_->read_decode_states(
            input.input_params.embedding.embedding_ids,
            input.input_params.embedding.request_ids);
    if (!input.input_params.meta.is_graph_warmup) {
      check_mtp_decode_states(last_states,
                              input,
                              enable_schedule_overlap(),
                              cleared_target_contexts_);
    }
    update_decode_step_input(input, last_states);
    prepare_draft_extend_inputs(input,
                                last_states,
                                current_draft_input,
                                /*force_two_rows=*/use_recursive_draft,
                                /*wait_for_compute_stream=*/true,
                                std::move(draft_sampling));
  }
  if (use_recursive_draft) {
    ModelSamplingInput sampling;
    sampling.parameters = current_draft_input.sampling_params;
    sampling.num_draft_steps = num_speculative_tokens;
    current_draft_input.input_params.sampling = std::move(sampling);
  }
  const auto& metadata_template = draft_template ? *draft_template : input;
  const bool use_continuous_drafts =
      continuous_drafts_ &&
      (use_device_target_context || use_prelaunched_first_draft);
  const bool use_expanded_verify_metadata =
      use_continuous_drafts && !input.input_params.has_swa_block_table();
  std::vector<ForwardInput> later_draft_inputs;
  torch::Tensor accepted_base_positions;
  torch::Tensor accepted_base_kv_seq_lens;
  if (use_continuous_drafts) {
    later_draft_inputs.resize(num_speculative_tokens);
    const ForwardInput& combined_draft_input =
        use_prelaunched_first_draft ? pending_draft_context_->prepared_input
                                    : current_draft_input;
    const int64_t batch_size = input.input_params.meta.num_sequences;
    CHECK_EQ(combined_draft_input.positions.numel(), batch_size * 2)
        << "combined draft positions must contain [repair,current] rows";
    CHECK_EQ(
        combined_draft_input.input_params.attention.device.kv_seq_lens.numel(),
        batch_size * 2)
        << "combined draft KV lengths must contain [repair,current] rows";
    accepted_base_positions =
        combined_draft_input.positions.view({batch_size, 2}).select(1, 1);
    accepted_base_kv_seq_lens =
        combined_draft_input.input_params.attention.device.kv_seq_lens
            .view({batch_size, 2})
            .select(1, 1);

    for (int32_t draft_idx = 1; draft_idx < num_speculative_tokens;
         ++draft_idx) {
      // Only the fixed B layout is needed on prepare_stream. Reusing offset 0
      // avoids extending an already conservative Host template past the
      // scheduler-allocated block range; device metadata is replaced below.
      prepare_draft_inputs(metadata_template,
                           later_draft_inputs[draft_idx],
                           /*position_offset=*/0);
    }
  }

  const auto materialize_pending_target_host_state = [&]() {
    flush_pending_target_context();
    std::vector<EmbeddingCache::DecodeState> resolved_states =
        embedding_cache_->read_decode_states(
            input.input_params.embedding.embedding_ids,
            input.input_params.embedding.request_ids);
    // The scheduler input contains the conservative overlap placeholder.
    // Force cache correction before comparing it with the accepted target.
    input.token_ids_host = torch::full_like(input.token_ids_host, -1);
    update_decode_step_input(input, resolved_states);
    check_mtp_decode_states(resolved_states,
                            input,
                            /*allow_overlap_fake_token=*/false,
                            cleared_target_contexts_);
  };

  draft_outputs.reserve(num_speculative_tokens);
  const bool reuse_mtp_topk_state = layer::is_mtp_dsa_topk_reuse_enabled(
      draft_impl_->context_.get_model_args());
  MtpTopkStatePtr mtp_topk_state;
  for (int32_t draft_idx = 0; draft_idx < num_speculative_tokens; ++draft_idx) {
    const bool is_final_draft = draft_idx == num_speculative_tokens - 1;
    const bool static_graph_tasks_prepared =
        is_final_draft && !use_continuous_drafts &&
        prepare_static_mtp_graph_tasks_before_final_draft(input);
    if (reuse_mtp_topk_state) {
      current_draft_input.input_params.mtp_topk_state = mtp_topk_state;
    }
    current_draft_input.input_params.meta.mtp_draft_step = draft_idx;
    std::optional<ForwardOutput> draft_output_opt;
    if (use_prelaunched_first_draft && draft_idx == 0) {
      draft_output_opt =
          consume_prelaunched_first_draft(draft_prepared[draft_idx]);
    } else {
      draft_output_opt = run_forward(*draft_impl_,
                                     current_draft_input,
                                     *compute_stream_,
                                     draft_prepared[draft_idx]);
    }

    CHECK(draft_output_opt.has_value())
        << "draft output is empty in speculative step";
    if (use_recursive_draft) {
      CHECK(draft_output_opt->draft_token_ids.defined())
          << "recursive MTP must return a complete draft proposal";
      const torch::Tensor& tokens = draft_output_opt->draft_token_ids;
      CHECK_EQ(tokens.dim(), 2);
      CHECK_EQ(tokens.size(0), input.input_params.meta.num_sequences);
      CHECK_EQ(tokens.size(1), num_speculative_tokens);
      CHECK(!draft_output_opt->draft_logits.defined());
      prepare_validate_inputs(metadata_template, validate_input);
      for (int32_t step = 0; step < num_speculative_tokens; ++step) {
        ForwardOutput output;
        output.sample_output.next_tokens = tokens.select(1, step);
        draft_outputs.emplace_back(std::move(output));
      }
      append_request_failures(draft_outputs.front(), *draft_output_opt);
      transfer_retained_inputs(draft_outputs.front(), *draft_output_opt);
      break;
    }

    if ((use_device_target_context || use_prelaunched_first_draft) &&
        !use_continuous_drafts && draft_idx == 0) {
      // The next draft forward is already queued behind target validation.
      // It can start immediately when rejection sampling finishes while the
      // worker materializes the accepted state for later draft/target metadata
      // on CPU.  This synchronization is therefore outside the NPU critical
      // path rather than sitting between target and draft launches.
      materialize_pending_target_host_state();
    }

    if (use_continuous_drafts && is_final_draft) {
      // Queue target metadata before the Host target-context wait. The fixed
      // template can be copied immediately; its real device values are
      // corrected after a prepare-stream wait on the previous target event.
      prepare_validate_inputs(metadata_template,
                              validate_input,
                              /*static_graph_tasks_prepared=*/false,
                              /*record_ready_event=*/false);
      {
        c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
        CHECK(prepare_stream_->wait_event(target_context_ready_event))
            << "failed to wait pending target state on prepare stream";
        target_device_state.prepare_target_verify(validate_input, block_size());
        validate_input.runtime_.retained_device_tensors = {
            target_device_state.accepted_tokens_,
            target_device_state.base_positions_,
            target_device_state.base_kv_seq_lens_};
        if (!use_expanded_verify_metadata) {
          validate_input.runtime_.metadata_ready_event =
              prepare_stream_->record_event_or_sync();
        }
      }

      // Host cache materialization is still required before staging the next
      // target context, but it no longer blocks target metadata submission.
      materialize_pending_target_host_state();
      if (use_expanded_verify_metadata) {
        // Build exact host and paged metadata on the prepare stream, then
        // publish one event covering both device and paging correction.
        c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
        refresh_expanded_target_verify_metadata(
            validate_input,
            input.input_params.attention.host.kv_seq_lens,
            block_size());
        validate_input.runtime_.metadata_ready_event =
            prepare_stream_->record_event_or_sync();
      }
    } else if (is_final_draft) {
      prepare_validate_inputs(
          input, validate_input, static_graph_tasks_prepared);
    } else if (use_continuous_drafts) {
      next_step_input = std::move(later_draft_inputs[draft_idx + 1]);
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      next_step_input.wait_for_metadata(*compute_stream_);
      next_step_input.runtime_.metadata_ready_event.reset();
      prepare_later_draft_from_device_base(next_step_input,
                                           input.input_params,
                                           accepted_base_positions,
                                           accepted_base_kv_seq_lens,
                                           draft_idx + 1,
                                           block_size());
    } else {
      prepare_draft_inputs(input, next_step_input, draft_idx + 1);
    }

    draft_outputs.emplace_back(std::move(draft_output_opt.value()));
    const SamplingParameters& draft_sampling_params =
        draft_prepared[draft_idx].sampling_params;
    {
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      if (reuse_mtp_topk_state && !is_final_draft) {
        mtp_topk_state = select_mtp_topk_state_for_next_step(
            draft_outputs.back().mtp_topk_state, draft_sampling_params);
      }
      synchronize_speculative_tokens(
          draft_outputs.back().sample_output.next_tokens,
          get_optimization_config().enable_spec_token_broadcast &&
              draft_sampling_params.sampling_mode != SamplingMode::GREEDY);
      auto& draft_output = draft_outputs.back();
      if (options_.enable_probabilistic_draft() &&
          draft_sampling_params.sampling_mode != SamplingMode::GREEDY) {
        draft_output.sample_output.draft_logits =
            std::move(draft_output.logits);
      }
      draft_vocab_.remap(draft_output.sample_output);
    }
    if (is_final_draft) {
      continue;
    }

    const SampleOutput& last_output = draft_outputs.back().sample_output;
    check_draft_input_embedding(last_output.embeddings, "decode");
    current_draft_input = std::move(next_step_input);
    set_token_ids_device_tensor(current_draft_input,
                                last_output.next_tokens,
                                current_draft_input.token_ids.options(),
                                *compute_stream_);
    if (last_output.embeddings.defined()) {
      current_draft_input.input_params.embedding.input_embedding =
          last_output.embeddings;
      // input_embedding is produced and consumed on compute_stream_; FIFO
      // ordering replaces the same-stream EventRecord/EventWait pair.
    }
    record_current_metadata_ready_event(current_draft_input, *compute_stream_);
  }
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              draft_timer.elapsed_seconds());
  return run_validate(input, draft_outputs, validate_input);
}

void MTPWorkerImpl::fill_validate_input_from_draft_outputs(
    const ForwardInput& input,
    const std::vector<ForwardOutput>& draft_outputs,
    ForwardInput& validate_input,
    Stream& compute_stream) {
  const int32_t num_sequences = input.input_params.meta.num_sequences;
  const int32_t num_draft_tokens = static_cast<int32_t>(draft_outputs.size());
  const int32_t num_val_tokens = num_draft_tokens + 1;
  CHECK(validate_input.token_ids.defined())
      << "validate token_ids must be prepared before draft token fill";
  CHECK_EQ(validate_input.token_ids.dim(), 1)
      << "validate token_ids must be flat";

  CHECK_EQ(validate_input.token_ids.numel(),
           static_cast<int64_t>(num_sequences) * num_val_tokens)
      << "MTP verify token count must match the fixed-width batch";

  c10::StreamGuard stream_guard = compute_stream.set_stream_guard();
  validate_input.wait_for_metadata(compute_stream);

  validate_input.runtime_.device_tensors_ready = false;
  std::vector<torch::Tensor> draft_tokens;
  draft_tokens.reserve(draft_outputs.size());
  for (const auto& output : draft_outputs) {
    const auto& tokens = output.sample_output.next_tokens;
    CHECK_EQ(tokens.numel(), num_sequences);
    draft_tokens.emplace_back(tokens.flatten());
  }
#if defined(USE_NPU)
  auto& override_tokens =
      validate_input.input_params.graph.input_tokens_override;
  const bool pack_tokens = override_tokens.defined();
  if (pack_tokens) {
    if (!graph_token_ids_.defined()) {
      const auto capacity = std::max<int64_t>(
          /*a=*/8,
          static_cast<int64_t>(options_.max_seqs_per_batch()) * num_val_tokens);
      graph_token_ids_ =
          torch::empty({capacity}, validate_input.token_ids.options());
    }
    kernel::npu::tilelang::pack_uniform_decode_tokens(
        validate_input.token_ids, draft_tokens, graph_token_ids_);
    validate_input.token_ids = graph_token_ids_.narrow(
        /*dim=*/0, /*start=*/0, validate_input.token_ids.numel());
    override_tokens = validate_input.token_ids;
  }
#else
  constexpr bool pack_tokens = false;
#endif
  if (!pack_tokens || !input.json_object_states.empty()) {
    const auto draft_ids = torch::stack(draft_tokens, /*dim=*/1);
    if (!input.json_object_states.empty()) {
      JsonObjectDecodeAdapter::prepare_block_verify_mask(
          input,
          safe_to(draft_ids, /*options=*/torch::kCPU),
          validate_input,
          device_);
    }
    if (!pack_tokens) {
      validate_input.token_ids.view({num_sequences, num_val_tokens})
          .slice(/*dim=*/1, /*start=*/1)
          .copy_(draft_ids, /*non_blocking=*/true);
    }
  }
  validate_input.runtime_.device_tensors_ready = true;
}

std::optional<ForwardOutput> MTPWorkerImpl::run_validate(
    const ForwardInput& input,
    const std::vector<ForwardOutput>& draft_outputs,
    ForwardInput& validate_input) {
  CHECK(!pending_target_context_)
      << "previous MTP target context must be flushed before validation";
  const int64_t batch_size = input.input_params.meta.num_sequences;
  const int64_t num_val_tokens = options_.num_speculative_tokens() + 1;
  const torch::Tensor& validate_positions = validate_input.positions;
  CHECK_EQ(validate_positions.numel(), batch_size * num_val_tokens)
      << "validate positions must contain one row per speculative token";
  const torch::Tensor& validate_kv_seq_lens =
      validate_input.input_params.attention.device.kv_seq_lens;
  CHECK_GE(validate_kv_seq_lens.numel(), batch_size)
      << "validate KV lengths must be sequence-scoped";
  Timer timer;
  ForwardInput target_prepared;
  fill_validate_input_from_draft_outputs(
      input, draft_outputs, validate_input, *compute_stream_);
  ForwardOutput target_output =
      run_forward(*impl_, validate_input, *compute_stream_, target_prepared)
          .value();
  for (const ForwardOutput& draft_output : draft_outputs) {
    append_request_failures(target_output, draft_output);
  }
  const double target_latency_ms = timer.elapsed_milliseconds();
  COUNTER_ADD(speculative_execution_latency_seconds_target,
              target_latency_ms / 1000.0);

  const bool prelaunch_next_first_draft = can_prelaunch_next_first_draft(input);
  ForwardInput next_first_draft_input;
  if (prelaunch_next_first_draft) {
    // This input is independent of the accepted token.  Prepare it on the
    // auxiliary stream while target verification is still executing; the
    // compute stream consumes it through a device-side event after rejection
    // sampling, with no host synchronization.
    ForwardInput metadata_template = input;
    auto states = advance_first_draft_template(metadata_template);
    prepare_draft_extend_inputs(metadata_template,
                                states,
                                next_first_draft_input,
                                /*force_two_rows=*/true,
                                /*wait_for_compute_stream=*/false);
    next_first_draft_input.skip_sampling_for_logits_only = false;
  }

  // verify the proposals with target and update the batch
  Timer validation_timer;
  SampleOutput val_output;
  {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    val_output = validate(validate_input.sampling_params,
                          draft_outputs,
                          target_output,
                          validate_input.json_object_invalid_draft);
  }
  COUNTER_ADD(speculative_execution_latency_seconds_validation,
              validation_timer.elapsed_seconds());

  if (!input.json_object_states.empty()) {
    CHECK_EQ(val_output.next_tokens.dim(), 2)
        << "MTP JSON accepted output must be [sequence, token]";
  }
  torch::Tensor accepted_tokens_host =
      acquire_accepted_tokens_host_buffer(val_output.next_tokens);
  torch::Tensor accepted_tokens_cpu_result = accepted_tokens_host;
  torch::Tensor base_positions;
  torch::Tensor base_kv_seq_lens;
  StreamEventPtr target_context_ready_event;
  {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();

    // Catch-all for cross-rank RNG divergence: unify accepted tokens before
    // deriving any device-resident state used by the next draft iteration.
    synchronize_speculative_tokens(
        val_output.next_tokens,
        get_optimization_config().enable_spec_token_broadcast &&
            input.sampling_params.sampling_mode != SamplingMode::GREEDY);

    base_positions = validate_positions.view({batch_size, num_val_tokens})
                         .select(/*dim=*/1, /*index=*/0)
                         .contiguous();
    base_kv_seq_lens = validate_kv_seq_lens.flatten().narrow(
                           /*dim=*/0, /*start=*/0, batch_size) -
                       (num_val_tokens - 1);

    accepted_tokens_host.copy_(val_output.next_tokens,
                               /*non_blocking=*/true);
    // The event covers consensus, base-state derivation, and the D2H copy.
    target_context_ready_event = compute_stream_->record_event();
  }
  if (target_context_ready_event == nullptr) {
    const int32_t ret = compute_stream_->synchronize();
    CHECK_EQ(ret, 0) << "failed to synchronize MTP target context, ret=" << ret;
  }
  std::vector<size_t> failed_sequence_rows;
  if (!input.json_object_states.empty()) {
    CHECK(target_context_ready_event == nullptr ||
          target_context_ready_event->synchronize())
        << "failed to wait for accepted MTP tokens before JSON replay";

    const torch::Tensor accepted_tokens =
        accepted_tokens_host.to(torch::kInt64).contiguous();
    const std::vector<detail::JsonAcceptedTokenMismatch> mismatches =
        detail::verify_json_accepted_rows(
            input.json_object_states,
            accepted_tokens.const_data_ptr<int64_t>(),
            static_cast<size_t>(accepted_tokens.size(0)),
            static_cast<size_t>(accepted_tokens.size(1)));
    std::unordered_set<std::string> failed_sequence_ids;
    failed_sequence_ids.reserve(input.json_object_errors.size() +
                                target_output.json_object_errors.size() +
                                mismatches.size());
    for (const JsonObjectOutputError& error : input.json_object_errors) {
      CHECK(!error.sample_sequence_id.empty())
          << "MTP JSON input error requires a sampled sequence id";
      failed_sequence_ids.emplace(error.sample_sequence_id);
    }
    for (const JsonObjectOutputError& error :
         target_output.json_object_errors) {
      CHECK(!error.sample_sequence_id.empty())
          << "MTP JSON output error requires a sampled sequence id";
      failed_sequence_ids.emplace(error.sample_sequence_id);
    }
    for (const detail::JsonAcceptedTokenMismatch& mismatch : mismatches) {
      const std::string& sample_sequence_id =
          input.sample_sequence_ids[mismatch.sequence_index];
      CHECK(!sample_sequence_id.empty())
          << "MTP JSON mismatch requires a sampled sequence id";
      LOG(ERROR) << "MTP JSON accepted output replay mismatch: sequence_id="
                 << sample_sequence_id
                 << ", token_offset=" << mismatch.token_offset
                 << ", token_id=" << mismatch.token_id
                 << ", committed_tokens=" << mismatch.committed_tokens
                 << ", state_fingerprint=" << mismatch.state_fingerprint;
      if (failed_sequence_ids.emplace(sample_sequence_id).second) {
        target_output.json_object_errors.push_back(
            {sample_sequence_id,
             "accepted MTP output violates json_object grammar, token_id=" +
                 std::to_string(mismatch.token_id)});
      }
    }
    failed_sequence_rows.reserve(failed_sequence_ids.size());
    for (size_t sequence_index = 0;
         sequence_index < input.sample_sequence_ids.size();
         ++sequence_index) {
      if (failed_sequence_ids.contains(
              input.sample_sequence_ids[sequence_index])) {
        failed_sequence_rows.emplace_back(sequence_index);
      }
    }
    CHECK_EQ(failed_sequence_rows.size(), failed_sequence_ids.size())
        << "MTP JSON errors must reference sampled rows in the current batch";
  }
  {
    auto& pending = pending_target_context_.emplace();
    pending.embedding_ids = input.input_params.embedding.embedding_ids;
    pending.request_ids = input.input_params.embedding.request_ids;
    pending.device_state = {
        .accepted_tokens_ = val_output.next_tokens,
        .accepted_embeddings_ = val_output.embeddings,
        .base_positions_ = std::move(base_positions),
        .base_kv_seq_lens_ = std::move(base_kv_seq_lens),
    };
    pending.accepted_tokens_host = std::move(accepted_tokens_host);
    pending.failed_rows = std::move(failed_sequence_rows);
    pending.ready_event = std::move(target_context_ready_event);
  }
  if (prelaunch_next_first_draft &&
      pending_target_context_->failed_rows.empty()) {
    // Submit the next iteration's first draft before returning to the
    // scheduler.  This is the actual asynchronous boundary: scheduler/host
    // accepted-state work can no longer sit between target validation and the
    // next draft launch.
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    prepare_draft_from_pending_target(next_first_draft_input, input);
    submit_pending_first_draft(input, std::move(next_first_draft_input));
  }
  target_output.ready_event = pending_target_context_->ready_event;

  // Target validation consumes all draft outputs on the same compute stream;
  // keep their prepared inputs alive on target_output until the target-context
  // event completes. Copy (not move): draft_outputs live beyond this loop.
  for (const ForwardOutput& draft_output : draft_outputs) {
    copy_retained_inputs(target_output, draft_output);
  }

  if (enable_schedule_overlap()) {
    target_output.next_tokens_host = std::move(accepted_tokens_cpu_result);
  } else {
    flush_pending_target_context();
    target_output.retained_inputs.clear();
    target_output.ready_event.reset();
    val_output.next_tokens = std::move(accepted_tokens_cpu_result);
  }

  if (!enable_schedule_overlap() && !driver_ && !dp_driver_ &&
      !::xllm::EPLBConfig::get_instance().enable_eplb()) {
    if (!target_output.failed_request_ids.empty()) {
      return make_failed_output(std::move(target_output.failed_request_ids),
                                std::move(target_output.unsafe_request_ids));
    }
    return std::nullopt;
  }
  target_output.sample_output.embeddings = torch::Tensor();
  target_output.sample_output.selected_embeddings = torch::Tensor();
  finalize_verify_output(target_output, std::move(val_output), input);
  return target_output;
}

torch::Tensor MTPWorkerImpl::acquire_accepted_tokens_host_buffer(
    const torch::Tensor& accepted_tokens) {
  CHECK(accepted_tokens.defined()) << "accepted tokens must be defined";
  CHECK_GT(accepted_tokens.numel(), 0) << "accepted tokens must not be empty";
  const int64_t required_capacity = accepted_tokens.numel();
  const torch::ScalarType dtype = accepted_tokens.scalar_type();
  if (enable_schedule_overlap()) {
    // Overlap hands the pinned view to downstream consumers through
    // target_output; a slot is reusable only once its storage is exclusively
    // owned again.
    constexpr size_t kHostPoolCapacity = 4;
    auto available = accepted_tokens_host_pool_.end();
    for (auto buffer = accepted_tokens_host_pool_.begin();
         buffer != accepted_tokens_host_pool_.end();
         ++buffer) {
      if (buffer->storage().use_count() != 1) {
        continue;
      }
      if (buffer->scalar_type() == dtype &&
          buffer->numel() >= required_capacity) {
        return buffer->narrow(/*dim=*/0, /*start=*/0, required_capacity)
            .view(accepted_tokens.sizes());
      }
      if (available == accepted_tokens_host_pool_.end()) {
        available = buffer;
      }
    }
    torch::Tensor buffer =
        torch::empty({required_capacity},
                     accepted_tokens.options()
                         .device(/*device=*/torch::kCPU)
                         .pinned_memory(/*pinned_memory=*/true));
    if (available != accepted_tokens_host_pool_.end()) {
      *available = buffer;
    } else if (accepted_tokens_host_pool_.size() < kHostPoolCapacity) {
      accepted_tokens_host_pool_.emplace_back(buffer);
    }
    return buffer.view(accepted_tokens.sizes());
  }

  const int64_t configured_capacity =
      static_cast<int64_t>(options_.max_seqs_per_batch()) *
      (static_cast<int64_t>(options_.num_speculative_tokens()) + 1);
  const bool needs_allocation =
      !accepted_tokens_host_buffer_.defined() ||
      accepted_tokens_host_buffer_.scalar_type() != dtype ||
      accepted_tokens_host_buffer_.numel() < required_capacity;
  if (needs_allocation) {
    const int64_t capacity = std::max(required_capacity, configured_capacity);
    accepted_tokens_host_buffer_ =
        torch::empty({capacity},
                     accepted_tokens.options()
                         .device(/*device=*/torch::kCPU)
                         .pinned_memory(/*pinned_memory=*/true));
  }

  return accepted_tokens_host_buffer_
      .narrow(/*dim=*/0, /*start=*/0, required_capacity)
      .view(accepted_tokens.sizes());
}

bool MTPWorkerImpl::device_target_context_ready_for_batch(
    const ForwardInput& input) const {
  return device_context_ready_embedding_ids_ ==
             input.input_params.embedding.embedding_ids &&
         device_context_ready_request_ids_ ==
             input.input_params.embedding.request_ids;
}

void MTPWorkerImpl::flush_pending_target_context() {
  if (!pending_target_context_.has_value()) {
    return;
  }
  PendingTargetContext pending = std::move(*pending_target_context_);
  pending_target_context_.reset();
  CHECK(pending.ready_event == nullptr || pending.ready_event->synchronize())
      << "failed to wait for pending MTP target context";
  CHECK(embedding_cache_ != nullptr)
      << "embedding_cache_ must be initialized before target cache write";
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  if (pending.failed_rows.empty()) {
    embedding_cache_->write_target_context(
        pending.embedding_ids,
        pending.request_ids,
        pending.accepted_tokens_host,
        pending.device_state.accepted_embeddings_,
        num_speculative_tokens);
    return;
  }
  CHECK(pending.request_ids.empty() ||
        pending.request_ids.size() == pending.embedding_ids.size())
      << "target context request ids must match embedding ids";
  std::unordered_set<size_t> failed_row_set(pending.failed_rows.begin(),
                                            pending.failed_rows.end());
  CHECK_EQ(failed_row_set.size(), pending.failed_rows.size())
      << "target context failed rows must be unique";

  std::vector<int32_t> failed_embedding_ids;
  failed_embedding_ids.reserve(pending.failed_rows.size());
  for (const size_t failed_row : pending.failed_rows) {
    CHECK_LT(failed_row, pending.embedding_ids.size())
        << "target context failed row exceeds embedding ids";
    failed_embedding_ids.emplace_back(pending.embedding_ids[failed_row]);
  }
  embedding_cache_->clear(failed_embedding_ids);
  const bool has_request_ids =
      pending.request_ids.size() == pending.embedding_ids.size();
  for (const size_t failed_row : pending.failed_rows) {
    std::string request_id =
        has_request_ids ? pending.request_ids[failed_row] : std::string();
    cleared_target_contexts_.insert_or_assign(pending.embedding_ids[failed_row],
                                              std::move(request_id));
  }

  for (size_t sequence_index = 0; sequence_index < pending.embedding_ids.size();
       ++sequence_index) {
    if (failed_row_set.contains(sequence_index)) {
      continue;
    }
    const std::vector<int32_t> row_embedding_ids = {
        pending.embedding_ids[sequence_index]};
    const std::vector<std::string> row_request_ids =
        pending.request_ids.empty()
            ? std::vector<std::string>()
            : std::vector<std::string>{pending.request_ids[sequence_index]};
    embedding_cache_->write_target_context(
        row_embedding_ids,
        row_request_ids,
        pending.accepted_tokens_host.narrow(
            /*dim=*/0, /*start=*/sequence_index, /*length=*/1),
        pending.device_state.accepted_embeddings_.narrow(
            /*dim=*/0, /*start=*/sequence_index, /*length=*/1),
        num_speculative_tokens);
  }
}

MTPWorkerImpl::DraftExtendMode MTPWorkerImpl::draft_extend_mode(
    const ForwardInput& input) const {
  if (requires_primary_table_ && input.input_params.has_swa_block_table()) {
    return DraftExtendMode::HOST;
  }
  return draft_extend_mode_;
}

bool MTPWorkerImpl::can_prelaunch_next_first_draft(
    const ForwardInput& input) const {
  if (draft_extend_mode(input) != DraftExtendMode::DEVICE) {
    return false;
  }
  const bool requires_dp_symmetric_prelaunch =
      parallel_args_.dp_size() > 1 &&
      draft_impl_->context_.get_model_args().model_type() == "glm_moe_dsa_mtp";
  if (requires_dp_symmetric_prelaunch) {
    return has_active_dp_tokens(input);
  }
  return device_target_context_ready_for_batch(input);
}

std::vector<EmbeddingCache::DecodeState>
MTPWorkerImpl::advance_first_draft_template(
    ForwardInput& metadata_template) const {
  const int32_t advance = options_.num_speculative_tokens() + 1;
  const int32_t num_sequences =
      metadata_template.input_params.meta.num_sequences;
  CHECK_GE(num_sequences, 0);
  for (const torch::Tensor* tensor :
       {&metadata_template.token_ids_host, &metadata_template.positions_host}) {
    CHECK(tensor->defined()) << "first-draft host tensor must be defined";
    CHECK(tensor->device().is_cpu());
    CHECK_EQ(tensor->scalar_type(), torch::kInt32);
    CHECK_GE(tensor->numel(), num_sequences);
  }
  CHECK_EQ(metadata_template.input_params.embedding.request_ids.size(),
           static_cast<size_t>(num_sequences));
  metadata_template.token_ids_host =
      metadata_template.token_ids_host.clone(torch::MemoryFormat::Contiguous);
  metadata_template.positions_host =
      metadata_template.positions_host.clone(torch::MemoryFormat::Contiguous);
  int32_t* positions = metadata_template.positions_host.data_ptr<int32_t>();
  int32_t* tokens = metadata_template.token_ids_host.data_ptr<int32_t>();
  const std::vector<int32_t>& source_kv_lens =
      metadata_template.input_params.attention.host.kv_seq_lens;
  std::vector<int32_t> kv_lens;
  kv_lens.reserve(source_kv_lens.size());
  EmbeddingCache::DecodeState template_state;
  template_state.valid = true;
  template_state.embedding = embedding_cache_->embedding_placeholder();
  std::vector<EmbeddingCache::DecodeState> states(num_sequences,
                                                  template_state);
  for (int32_t seq = 0; seq < num_sequences; ++seq) {
    positions[seq] += advance;
    append_seq_len_by_layout(kv_lens,
                             calc_kv_len(source_kv_lens, seq, advance));
    tokens[seq] = std::max(tokens[seq], /*__b=*/0);
    states[seq].request_id =
        metadata_template.input_params.embedding.request_ids[seq];
    states[seq].token_id = tokens[seq];
  }
  metadata_template.input_params.attention.host.kv_seq_lens =
      std::move(kv_lens);
  return states;
}

void MTPWorkerImpl::prepare_draft_from_pending_target(
    ForwardInput& draft_input,
    const ForwardInput& block_table_source) {
  CHECK(pending_target_context_.has_value())
      << "MTP draft-0 device context requires a pending target context";
  draft_input.wait_for_metadata(*compute_stream_);
  draft_input.runtime_.metadata_ready_event.reset();

  const PendingTargetContext& target = *pending_target_context_;
  // Interleave [repair, current] rows in one decode batch. Every transformer
  // layer projects both rows, writes both KV rows, and only then launches
  // PagedAttention. Same-stream ordering therefore makes repair KV visible to
  // the current row without a host wait or a separate repair forward.
  target.device_state.prepare_next_draft(
      draft_input,
      block_table_source.input_params,
      embedding_cache_->embedding_placeholder(),
      block_size());
}

void MTPWorkerImpl::submit_pending_first_draft(
    const ForwardInput& batch_identity_input,
    ForwardInput draft_input) {
  CHECK(!pending_draft_context_)
      << "MTP first-draft prelaunch was not consumed";
  auto& pending = pending_draft_context_.emplace();
  // The draft input rescales the target step's parallel counts to its own row
  // layout, so the target-step values are the stable batch identity.
  const auto& parallel = batch_identity_input.input_params.parallel;
  pending.dp_global_token_nums = parallel.dp_global_token_nums;
  pending.raw_dp_global_token_nums = parallel.raw_dp_global_token_nums;
  pending.dp_global_batch_generations = parallel.dp_global_batch_generations;
  draft_input.input_params.meta.mtp_draft_step = 0;
  auto output = run_forward(
      *draft_impl_, draft_input, *compute_stream_, pending.prepared_input);
  CHECK(output.has_value()) << "failed to prelaunch next MTP first draft";
  pending.output = std::move(*output);
  LOG_FIRST_N(INFO, 1) << "MTP first-draft prelaunch submitted, target="
                       << context_.get_model_args().model_type() << ", draft="
                       << draft_impl_->context_.get_model_args().model_type();
}

bool MTPWorkerImpl::reuse_prelaunched_first_draft(const ForwardInput& input) {
  if (!pending_draft_context_) {
    return false;
  }
  const auto& pending = *pending_draft_context_;
  const auto& prepared = pending.prepared_input.input_params;
  const auto& params = input.input_params;
  const auto& parallel = params.parallel;
  if (params.meta.batch_forward_type.is_decode() &&
      draft_extend_mode(input) == DraftExtendMode::DEVICE &&
      prepared.embedding.embedding_ids == params.embedding.embedding_ids &&
      prepared.embedding.request_ids == params.embedding.request_ids &&
      pending.dp_global_token_nums == parallel.dp_global_token_nums &&
      pending.raw_dp_global_token_nums == parallel.raw_dp_global_token_nums &&
      pending.dp_global_batch_generations ==
          parallel.dp_global_batch_generations) {
    return true;
  }

  // The queued forward can still reference the stale input and graph buffers.
  const int32_t ret = compute_stream_->synchronize();
  CHECK_EQ(ret, 0) << "failed to drain stale MTP draft prelaunch, ret=" << ret;
  pending_draft_context_.reset();
  return false;
}

ForwardOutput MTPWorkerImpl::consume_prelaunched_first_draft(
    ForwardInput& prepared_input) {
  prepared_input = std::move(pending_draft_context_->prepared_input);
  ForwardOutput output = std::move(pending_draft_context_->output);
  pending_draft_context_.reset();
  return output;
}

void MTPWorkerImpl::update_decode_step_input(
    ForwardInput& input,
    const std::vector<EmbeddingCache::DecodeState>& last_states) const {
  const int32_t num_sequences = input.input_params.meta.num_sequences;
  CHECK_EQ(last_states.size(), static_cast<size_t>(num_sequences))
      << "decode context state count mismatch";
  const bool enable_cache_correction = enable_schedule_overlap();
  const bool positions_decoupled = positions_are_decoupled_from_kv_length();

  std::vector<int32_t> token_ids_vec;
  std::vector<int32_t> kv_seq_lens_vec;
  token_ids_vec.reserve(num_sequences);
#if defined(USE_NPU)
  kv_seq_lens_vec.reserve(num_sequences);
#else
  kv_seq_lens_vec.reserve(num_sequences + 1);
#endif

  const torch::Tensor& token_ids_cpu = input.token_ids_host;
  const torch::Tensor& positions_cpu = input.positions_host;
  Slice<int32_t> input_token_ids = {token_ids_cpu.data_ptr<int32_t>(),
                                    static_cast<size_t>(token_ids_cpu.numel())};
  Slice<int32_t> input_positions = {positions_cpu.data_ptr<int32_t>(),
                                    static_cast<size_t>(positions_cpu.numel())};
  std::vector<int32_t> positions_vec;
  positions_vec.reserve(num_sequences);

  for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    CHECK_LT(static_cast<size_t>(seq_id), input_token_ids.size())
        << "decode context token seq_id out of range, seq_id=" << seq_id;
    CHECK_LT(static_cast<size_t>(seq_id), input_positions.size())
        << "decode context position seq_id out of range, seq_id=" << seq_id;
    const EmbeddingCache::DecodeState& state = last_states[seq_id];
    const int32_t input_token_id = input_token_ids[seq_id];
    const bool input_is_fake_token = input_token_id < 0;
    const bool use_cache_correction =
        enable_cache_correction && input_is_fake_token && state.valid;
    const bool use_fake_context =
        enable_cache_correction && input_is_fake_token && !state.valid;
    const int32_t position_offset =
        use_cache_correction ? state.position_offset : 0;
    int32_t current_position = input_positions[seq_id] + position_offset;
    int32_t current_kv_len = calc_kv_len(
        input.input_params.attention.host.kv_seq_lens, seq_id, position_offset);
    int32_t expected_kv_len =
        positions_decoupled ? current_kv_len : current_position + 1;
    if (!positions_decoupled) {
      const torch::Tensor& block_tables =
          input.input_params.attention.host.block_tables;
      if (block_tables.defined() && block_tables.dim() == 2 &&
          seq_id < block_tables.size(0)) {
        const int32_t allocated_kv_len =
            static_cast<int32_t>(block_tables.size(1) * block_size());
        const int32_t validate_width = options_.num_speculative_tokens() + 1;
        const int32_t max_valid_position = allocated_kv_len - validate_width;
        if (current_position > max_valid_position) {
          CHECK_GT(allocated_kv_len, 0)
              << "decode context has empty block table, seq_id=" << seq_id;
          CHECK_GE(max_valid_position, 0)
              << "decode context block table is too small for validation, "
              << "seq_id=" << seq_id
              << ", allocated_kv_len=" << allocated_kv_len
              << ", validate_width=" << validate_width;
          CHECK_LE(current_position - max_valid_position,
                   options_.num_speculative_tokens() + 1)
              << "decode context position exceeds allocated blocks, seq_id="
              << seq_id << ", current_position=" << current_position
              << ", current_kv_len=" << current_kv_len
              << ", allocated_kv_len=" << allocated_kv_len;
          current_position = max_valid_position;
          expected_kv_len = current_position + 1;
          current_kv_len = std::min(current_kv_len, expected_kv_len);
        }
      }
    }
    if (current_kv_len < expected_kv_len) {
      // Qwen3.5/MiMo MTP can receive a scheduler KV length that has not yet
      // caught up with the speculative placeholder resolved into
      // current_position. Normalize only the lag explainable by the current
      // speculative step.
      CHECK_LE(expected_kv_len - current_kv_len,
               options_.num_speculative_tokens() + 1)
          << "decode context kv_len lag is too large, seq_id=" << seq_id
          << ", current_position=" << current_position
          << ", current_kv_len=" << current_kv_len;
      current_kv_len = expected_kv_len;
    }
    if (current_kv_len > expected_kv_len) {
      // The first decode step can carry the prompt KV length while the decode
      // position is still initialized to zero. Align the position to the KV
      // context before building the MTP draft input.
      current_position = current_kv_len - 1;
    }

    token_ids_vec.emplace_back((use_cache_correction || use_fake_context)
                                   ? state.token_id
                                   : input_token_id);
    positions_vec.emplace_back(current_position);
    append_seq_len_by_layout(kv_seq_lens_vec, current_kv_len);
  }

  input.token_ids_host = make_pinned_cpu_tensor(token_ids_vec);
  input.positions_host = make_pinned_cpu_tensor(positions_vec);
  input.input_params.attention.host.kv_seq_lens = std::move(kv_seq_lens_vec);
  // The corrected host fields supersede the serialized scheduler snapshot.
  input.runtime_.input_host_buffer_has_layout = false;
  input.runtime_.device_tensors_ready = false;
}

void MTPWorkerImpl::prepare_empty_validate_inputs(
    const ForwardInput& input,
    ForwardInput& validate_input) {
  CHECK_EQ(input.input_params.meta.num_sequences, 0)
      << "empty target validation requires an empty rank";
  validate_input = input;

  ModelInputParams& input_params = validate_input.input_params;
  const int32_t num_val_tokens = options_.num_speculative_tokens() + 1;
  scale_speculative_parallel_token_counts(input_params, num_val_tokens);

  input_params.meta.num_speculative_tokens = options_.num_speculative_tokens();
  input_params.meta.batch_forward_type = BatchForwardType::DECODE;
  input_params.meta.q_max_seq_len = num_val_tokens;

#if defined(USE_NPU)
  if (parallel_args_.dp_size() <= 1 ||
      !is_qwen3_5_target_model_type(context_.get_model_args().model_type()) ||
      !supports_explicit_spec_verify_replay_update()) {
    return;
  }

  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  validate_input.runtime_.metadata_ready_event.reset();
  validate_input.runtime_.input_host_buffer_has_layout = false;
  validate_input.runtime_.device_tensors_ready = false;

  CHECK(input_params.attention.host.q_seq_lens.empty())
      << "empty Qwen3.5 target validation must not contain real query lengths";
  CHECK(input_params.attention.host.kv_seq_lens.empty())
      << "empty Qwen3.5 target validation must not contain real KV lengths";
  input_params.attention.host.q_cu_seq_lens.clear();
  input_params.attention.host.new_cache_slots.clear();
  input_params.attention.host.kv_cache_tokens_nums.clear();
  input_params.attention.host.graph_q_seq_lens_data = nullptr;
  input_params.attention.host.graph_kv_seq_lens_data = nullptr;
  input_params.attention.device = AttentionDeviceInput{};
  input_params.embedding.input_embedding = torch::Tensor();
  input_params.clear_linear_attention_state();
  input_params.meta.actual_num_sequences = 0;
  input_params.meta.kv_max_seq_len = 1;
  input_params.parallel.query_start_loc.clear();
  input_params.num_accepted_tokens_host.assign(1, 0);
  input_params.num_accepted_tokens = torch::zeros(
      {1}, torch::TensorOptions().dtype(torch::kInt).device(device_));
  input_params.graph.attn_mask = torch::Tensor();
  input_params.graph.tiling_data = torch::Tensor();
  input_params.graph.input_tokens_override = torch::Tensor();
  input_params.graph.spec_verify_source_addresses_stable = false;
  input_params.graph.spec_verify_static_graph_tasks_prepared = false;

  CHECK_GT(options_.block_size(), 0)
      << "empty expanded metadata requires a positive cache block size";
  int64_t block_table_width = 0;
  if (impl_ != nullptr) {
    const int64_t max_position_embeddings =
        impl_->context_.get_model_args().max_position_embeddings();
    if (max_position_embeddings > 0) {
      block_table_width = util::verify_block_table_capacity(
          max_position_embeddings, options_.block_size());
    }
  }
  const torch::Tensor& host_block_tables =
      input.input_params.attention.host.block_tables;
  if (block_table_width <= 0 && host_block_tables.defined() &&
      host_block_tables.dim() == 2 && host_block_tables.size(1) > 0) {
    block_table_width = host_block_tables.size(1);
  }
  const torch::Tensor& device_block_tables =
      input.input_params.attention.device.block_tables;
  if (block_table_width <= 0 && device_block_tables.defined() &&
      device_block_tables.dim() == 2 && device_block_tables.size(1) > 0) {
    block_table_width = device_block_tables.size(1);
  }
  CHECK_GT(block_table_width, 0)
      << "empty expanded metadata requires block-table width from the model "
         "position capacity or input block tables";
  clear_expanded_spec_verify_graph_input(input_params);
  const torch::TensorOptions int_options =
      torch::TensorOptions().dtype(torch::kInt).device(device_);
  auto& graph = input_params.graph;
  graph.expanded_kv_seq_lens = torch::ones(/*size=*/{1}, int_options);
  graph.expanded_block_tables =
      torch::zeros({1, block_table_width}, int_options);
  graph.expanded_kv_seq_lens_vec = {1};
  layer::AttentionMetadataBuilder::populate_expanded_layout(
      graph, options_.block_size());
#endif
}

void MTPWorkerImpl::prepare_validate_inputs(const ForwardInput& input,
                                            ForwardInput& validate_input,
                                            bool static_graph_tasks_prepared,
                                            bool record_ready_event) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  validate_input = input;
  validate_input.skip_sampling_for_logits_only = true;
  validate_input.runtime_.metadata_ready_event.reset();
  validate_input.runtime_.device_tensors_ready = false;
  auto& input_params = validate_input.input_params;
  input_params.embedding.input_embedding = torch::Tensor();
  const auto token_options = validate_input.token_ids.options();
  const int32_t num_sequences = input_params.meta.num_sequences;
  const int32_t num_val_tokens = options_.num_speculative_tokens() + 1;
#if defined(USE_NPU)
  const bool use_explicit_spec_verify_replay_update =
      should_use_explicit_spec_verify_replay_update(input);
#else
  const bool use_explicit_spec_verify_replay_update = false;
#endif
  const auto decode_context = make_decode_batch_context(input);
  if (!positions_are_decoupled_from_kv_length()) {
    for (int32_t req_id = 0; req_id < num_sequences; ++req_id) {
      const int32_t kv_len =
          calc_kv_len(decode_context.kv_seq_lens, req_id, /*offset=*/0);
      CHECK_EQ(decode_context.positions[req_id] + 1, kv_len)
          << "validate position/kv_len mismatch, req_id=" << req_id;
    }
  }
  input_params.meta.num_speculative_tokens = options_.num_speculative_tokens();
  auto decode_buffers = expand_decode_inputs(decode_context,
                                             num_val_tokens,
                                             block_size(),
                                             /*retain_query_blocks=*/true);
  if (impl_->has_request_state_cache()) {
    input_params.attention.host.kpool_query_lens.assign(num_sequences,
                                                        num_val_tokens);
  }
  build_decode_input(
      validate_input,
      decode_buffers,
      /*materialize_tokens=*/!use_explicit_spec_verify_replay_update);
  auto& sampling = validate_input.sampling_params;
  if (use_explicit_spec_verify_replay_update && num_sequences == 1 &&
      sampling.sampling_mode == SamplingMode::GREEDY &&
      !sampling.filter_mask.defined() && !sampling.filter_bitmask.defined()) {
#if defined(USE_NPU)
    if (!mtp_validate_greedy_indices_.defined()) {
      mtp_validate_greedy_indices_ = torch::arange(
          num_val_tokens, torch::dtype(/*dtype=*/torch::kInt).device(device_));
    }
    sampling.selected_token_idxes = mtp_validate_greedy_indices_;
    sampling.sample_idxes = mtp_validate_greedy_indices_;
#endif
  } else {
    prepare_verify_sampling(validate_input);
  }
  validate_input.allow_greedy_token_only =
      input.json_object_states.empty() &&
      sampling.sampling_mode == SamplingMode::GREEDY && !sampling.logprobs &&
      !sampling.use_beam_search && !sampling.is_embeddings &&
      sampling.max_top_logprobs == 0 && !sampling.logprob_token_ids.defined() &&
      !sampling.frequency_penalties.defined() &&
      !sampling.presence_penalties.defined() &&
      !sampling.repetition_penalties.defined() &&
      !sampling.filter_mask.defined() && !sampling.filter_bitmask.defined();
  scale_speculative_parallel_token_counts(input_params, num_val_tokens);

  std::vector<int32_t> accepted;
  if (impl_->has_request_state_cache() ||
      use_explicit_spec_verify_replay_update) {
    accepted = accepted_prefix_lengths(input.input_params);
    input_params.num_accepted_tokens_host.assign(accepted.begin(),
                                                 accepted.end());
    if (!use_explicit_spec_verify_replay_update) {
      input_params.num_accepted_tokens = torch::tensor(accepted, token_options);
    }
  }

#if defined(USE_NPU)
  if (use_explicit_spec_verify_replay_update) {
    input_params.graph.expanded_kv_seq_lens_vec =
        layer::AttentionMetadataBuilder::build_tokenwise_kv_seq_lens(
            input_params.attention.host);

    auto& attention = input_params.attention;
    ensure_spec_verify_control_block_table(input_params, /*fixed_width=*/true);
    const int64_t active_block_table_width =
        attention.host.block_tables.size(1);
    const int64_t verify_block_table_width =
        spec_verify_block_table_width(attention.host.block_tables);
    if (active_block_table_width != verify_block_table_width) {
      torch::Tensor padded_block_tables = torch::zeros(
          {num_sequences, verify_block_table_width},
          attention.host.block_tables.options().device(torch::kCPU));
      padded_block_tables.narrow(1, 0, active_block_table_width)
          .copy_(attention.host.block_tables);
      attention.host.block_tables = std::move(padded_block_tables);
    }

    const bool initialize_stable_buffer =
        !spec_verify_attention_host_buffer_.defined();
    attention.attention_host_buffer = spec_verify_attention_host_buffer_;
    attention.attention_device_buffer = spec_verify_attention_device_buffer_;
    attention.attention_buffer_bytes = 0;
    attention.attention_buffer_capacity =
        spec_verify_attention_buffer_capacity_;
    attention.attention_buffer_owner = spec_verify_attention_buffer_owner_;

    const int64_t expanded_block_rows = static_cast<int64_t>(
        input_params.graph.expanded_kv_seq_lens_vec.size());
    CHECK_EQ(expanded_block_rows, input_params.execution_batch.num_tokens);
    const torch::Tensor dense_block_source =
        attention.host.block_tables.contiguous();
    std::vector<int32_t> expanded_block_tables_dense(
        static_cast<size_t>(expanded_block_rows * verify_block_table_width));
    const int32_t* block_row = dense_block_source.data_ptr<int32_t>();
    for (int64_t row = 0; row < expanded_block_rows; ++row) {
      const int64_t sequence_index = row / num_val_tokens;
      std::memcpy(
          expanded_block_tables_dense.data() + row * verify_block_table_width,
          block_row + sequence_index * verify_block_table_width,
          static_cast<size_t>(verify_block_table_width) * sizeof(int32_t));
    }
    torch::Tensor expanded_block_tables_flat;
    std::vector<AttentionInput::PackedIntInput> extra_int_inputs;
    extra_int_inputs.reserve(/*new_cap=*/7);
    extra_int_inputs.push_back({&decode_buffers.out_token_ids,
                                &validate_input.token_ids_host,
                                &validate_input.token_ids});
    extra_int_inputs.push_back({&decode_buffers.out_positions,
                                &validate_input.positions_host,
                                &validate_input.positions});
    if (!input_params.embedding.linear_state_ids.empty()) {
      extra_int_inputs.push_back(
          {&input_params.embedding.linear_state_ids,
           nullptr,
           &input_params.embedding.linear_state_indices});
      if (input_params.embedding.linear_state_read_ids.empty()) {
        input_params.embedding.linear_state_read_ids =
            input_params.embedding.linear_state_ids;
      }
      extra_int_inputs.push_back(
          {&input_params.embedding.linear_state_read_ids,
           nullptr,
           &input_params.embedding.linear_state_read_indices});
    }
    if (!input_params.num_accepted_tokens_host.empty()) {
      extra_int_inputs.push_back(
          {&accepted, nullptr, &input_params.num_accepted_tokens});
    }
    if (!input_params.graph.expanded_kv_seq_lens_vec.empty()) {
      extra_int_inputs.push_back({&input_params.graph.expanded_kv_seq_lens_vec,
                                  nullptr,
                                  &input_params.graph.expanded_kv_seq_lens});
    }
    extra_int_inputs.push_back(
        {&expanded_block_tables_dense, nullptr, &expanded_block_tables_flat});
    attention.rebuild_device_buffer(
        device_,
        extra_int_inputs,
        initialize_stable_buffer
            ? AttentionInput::BufferReusePolicy::GROWABLE
            : AttentionInput::BufferReusePolicy::FIXED_CAPACITY);
    if (initialize_stable_buffer && num_sequences > 0) {
      // Source views are part of the explicit replay contract. Reserve enough
      // packed storage for any configured decode batch before the first graph
      // captures their addresses, so a later larger batch cannot relocate the
      // buffer and invalidate an already captured variant.
      const uint64_t max_sequences =
          static_cast<uint64_t>(options_.max_seqs_per_batch());
      const uint64_t batch_scale =
          (max_sequences + static_cast<uint64_t>(num_sequences) - 1) /
          static_cast<uint64_t>(num_sequences);
      const uint64_t reserve_capacity =
          attention.attention_buffer_bytes * batch_scale;
      if (reserve_capacity > attention.attention_buffer_capacity) {
        attention.reserve_device_buffer_capacity(reserve_capacity, device_);
        attention.rebuild_device_buffer(
            device_,
            extra_int_inputs,
            AttentionInput::BufferReusePolicy::FIXED_CAPACITY);
      }
    }
    spec_verify_attention_host_buffer_ = attention.attention_host_buffer;
    spec_verify_attention_device_buffer_ = attention.attention_device_buffer;
    spec_verify_attention_buffer_capacity_ =
        attention.attention_buffer_capacity;
    input_params.graph.expanded_block_tables = expanded_block_tables_flat.view(
        {expanded_block_rows, verify_block_table_width});
    layer::AttentionMetadataBuilder::populate_expanded_layout(
        input_params.graph, block_size());
    input_params.graph.input_tokens_override = validate_input.token_ids;
    input_params.graph.spec_verify_source_addresses_stable = true;
  } else {
    ensure_spec_verify_control_block_table(input_params, /*fixed_width=*/false);
    input_params.attention.rebuild_device_buffer(device_);
    layer::AttentionMetadataBuilder::prepare_uniform_decode(
        input_params,
        block_size(),
        !record_ready_event && !input.input_params.has_swa_block_table());
  }
#else
  input_params.attention.rebuild_device_buffer(device_);
#endif
  validate_input.runtime_.device_tensors_ready = true;
  // This metadata is independent of the in-flight final draft. Keep it on the
  // auxiliary stream and hand it to the compute stream with a device event.
#if defined(USE_NPU)
  input_params.graph.spec_verify_static_graph_tasks_prepared =
      use_explicit_spec_verify_replay_update && static_graph_tasks_prepared;
#endif
  if (record_ready_event) {
    validate_input.runtime_.metadata_ready_event =
        prepare_stream_->record_event_or_sync();
  }
}

bool MTPWorkerImpl::prepare_static_mtp_graph_tasks_before_final_draft(
    const ForwardInput& input) {
#if defined(USE_NPU)
  const auto& params = input.input_params;
  const auto& host = params.attention.host;
  if (params.meta.num_sequences != 1 ||
      params.embedding.linear_state_ids.size() != 1 ||
      params.embedding.embedding_ids.size() != 1 ||
      host.kv_seq_lens.size() != 1 || !host.block_tables.defined() ||
      !embedding_cache_ ||
      !should_use_explicit_spec_verify_replay_update(input)) {
    return false;
  }
  auto* llm_target = dynamic_cast<LLMWorkerImpl*>(impl_.get());
  if (llm_target == nullptr) {
    return false;
  }
  const int64_t verify_block_table_width =
      spec_verify_block_table_width(host.block_tables);
  const int64_t spec_width = options_.num_speculative_tokens() + 1;
  const int64_t base_kv_seq_len = host.kv_seq_lens.front();
  const int64_t spec_verify_max_kv_seq_len = base_kv_seq_len + spec_width - 1;
  const SpecVerifyGraphTaskSignal signal{
      .linear_state_id = params.embedding.linear_state_ids.front(),
      .num_accepted_tokens = accepted_prefix_lengths(params).front(),
      .spec_width = spec_width,
      .block_table_width = verify_block_table_width,
      .base_kv_seq_len = base_kv_seq_len,
      .max_kv_seq_len = spec_verify_max_kv_seq_len,
  };
  return llm_target->prepare_static_mtp_graph_tasks(signal, *compute_stream_);
#else
  (void)input;
  return false;
#endif
}

void MTPWorkerImpl::prepare_draft_replay_inputs(
    const std::vector<EmbeddingCache::DecodeState>& last_states,
    ForwardInput& extend_input) {
  const bool dp_enabled = parallel_args_.dp_size() > 1;
  const int32_t uniform_width = options_.num_speculative_tokens() + 1;
  auto& input_params = extend_input.input_params;
  const auto ctx = make_decode_batch_context(extend_input);
  const int32_t num_sequences = ctx.num_requests;
  const int32_t num_rows = num_sequences * uniform_width;
  const bool mask_padding =
      !dp_enabled && input_params.expert.eplb_decode_token_mask.defined();
  std::vector<int32_t> valid_rows(mask_padding ? num_rows : 0);
  std::vector<int32_t> rotary(ctx.num_rope_axes == 3 ? 3 * num_rows : 0);
  DecodeBuildBuffers rows;
  prepare_decode_buffers(rows, ctx, num_rows, /*emit_block_tables=*/true);
  std::vector<torch::Tensor> embeddings;
  embeddings.reserve(2 * num_sequences);
  const auto& placeholder = embedding_cache_->embedding_placeholder();
  for (int32_t seq = 0; seq < num_sequences; ++seq) {
    const auto& state = last_states[seq];
    const int32_t span = state.replay_token_ids.size();
    CHECK_LE(span, uniform_width);
    if (state.valid) {
      CHECK_GT(span, 0);
      CHECK_EQ(state.replay_token_ids.back(), ctx.token_ids[seq]);
      CHECK_GE(ctx.positions[seq], span);
      CHECK_EQ(state.replay_embeddings.size(/*dim=*/0), span);
    }
    const int32_t padding = uniform_width - span;
    if (padding) {
      embeddings.emplace_back(placeholder.expand({padding, -1}));
    }
    if (span) {
      embeddings.emplace_back(state.replay_embeddings.to(device_));
    }
    for (int32_t j = 0; j < uniform_width; ++j) {
      const int32_t index = j - padding;
      DecodeTokenInput row;
      row.req_id = seq;
      row.append_q_len_one = true;
      row.append_block_table = true;
      if (index < 0) {
        row.position_offset = -ctx.positions[seq];
        row.cache_slot_override = Platform::is_mlu() ? -1 : 0;
        row.kv_len_offset = 1 - calc_kv_len(ctx.kv_seq_lens, seq, /*offset=*/0);
      } else {
        row.token_id = state.replay_token_ids[index];
        row.position_offset = j - uniform_width;
        const int32_t offset = seq * uniform_width + j;
        if (mask_padding) {
          valid_rows[offset] = 1;
        }
        if (ctx.num_rope_axes == 3) {
          for (int axis = 0; axis < 3; ++axis) {
            rotary[axis * num_rows + offset] =
                state.replay_mrope_positions.defined()
                    ? state.replay_mrope_positions
                          .accessor<int32_t, 2>()[axis][index]
                    : ctx.positions[axis * num_sequences + seq] +
                          row.position_offset;
          }
        }
      }
      append_decode_token(ctx, row, block_size(), rows);
    }
  }
  set_token_position_tensors(extend_input,
                             rows.out_token_ids,
                             rotary.empty() ? rows.out_positions : rotary);
  if (!rotary.empty()) {
    extend_input.positions_host =
        extend_input.positions_host.view({3, num_rows});
    extend_input.positions = extend_input.positions.view({3, num_rows});
  }
  input_params.meta.batch_forward_type = BatchForwardType::DECODE;
  input_params.meta.num_speculative_tokens = 0;
  input_params.attention.host.kpool_query_lens.assign(num_sequences,
                                                      uniform_width);
  input_params.attn_metadata.reset();
  update_decode_attention_metadata(input_params, rows);
  input_params.execution_batch.reset_for_draft_decode(num_rows);
  input_params.attention.rebuild_device_buffer(device_);
  input_params.embedding.input_embedding = torch::cat(embeddings);

  for (auto* counts : {&input_params.parallel.dp_global_token_nums,
                       &input_params.parallel.raw_dp_global_token_nums}) {
    if (dp_enabled) {
      for (int32_t& count : *counts) {
        count *= uniform_width;
      }
    } else if (counts->size() == 1) {
      counts->front() = num_rows;
    }
  }
  auto& mask = input_params.expert.eplb_decode_token_mask;
  mask = eplb::expand_decode_token_mask(mask, uniform_width);
  if (mask_padding) {
    mask = mask * torch::tensor(valid_rows, torch::dtype(/*dtype=*/torch::kInt))
                      .to(mask.options());
  }
  auto& sampling = extend_input.sampling_params;
  const auto idx_options = sampling.selected_token_idxes.defined()
                               ? sampling.selected_token_idxes.options()
                               : torch::dtype(torch::kInt).device(device_);
  sampling.selected_token_idxes =
      torch::arange(uniform_width - 1, num_rows, uniform_width, idx_options);
  if (!sampling.sample_idxes.defined()) {
    sampling.sample_idxes = torch::arange(num_sequences, idx_options);
  }
  extend_input.runtime_.device_tensors_ready = true;
  check_draft_input_embedding(
      extend_input.input_params.embedding.input_embedding, "target replay");
  extend_input.runtime_.metadata_ready_event =
      prepare_stream_->record_event_or_sync();
}

void MTPWorkerImpl::prepare_draft_extend_inputs(
    const ForwardInput& base_input,
    const std::vector<EmbeddingCache::DecodeState>& last_states,
    ForwardInput& extend_input,
    bool force_two_rows,
    bool wait_for_compute_stream,
    std::optional<SamplingParameters> prepared_sampling) {
  CHECK_EQ(last_states.size(),
           static_cast<size_t>(base_input.input_params.meta.num_sequences));
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  // Regular draft preparation may consume tensors produced by the previous
  // compute. The placeholder-only first-draft prelaunch has no such dependency.
  if (wait_for_compute_stream) {
    prepare_stream_->wait_stream(*compute_stream_);
  }
  extend_input = make_llm_draft_input(base_input);
  if (prepared_sampling.has_value()) {
    extend_input.sampling_params = std::move(*prepared_sampling);
  } else {
    prepare_draft_sampling(extend_input.sampling_params);
  }
  extend_input.runtime_.metadata_ready_event.reset();
  extend_input.runtime_.device_tensors_ready = false;
  auto& input_params = extend_input.input_params;
  if (!draft_impl_->has_request_state_cache()) {
    clear_draft_state(input_params);
  }
  if (requires_full_target_replay()) {
    prepare_draft_replay_inputs(last_states, extend_input);
    return;
  }
  const int32_t num_sequences = input_params.meta.num_sequences;

  const bool dp_enabled = parallel_args_.dp_size() > 1;
  const bool requires_uniform_rows =
      Platform::is_npu() && is_glm5_next_target_model_type(
                                impl_->context_.get_model_args().model_type());
  const bool use_uniform_two_rows =
      force_two_rows || dp_enabled ||
      (requires_uniform_rows &&
       std::any_of(last_states.begin(),
                   last_states.end(),
                   [](const auto& state) { return state.all_draft_accepted; }));
  DecodeBatchContext row_ctx = make_decode_batch_context(base_input);
  Slice<int32_t> token_ids = {
      base_input.token_ids_host.data_ptr<int32_t>(),
      static_cast<size_t>(base_input.token_ids_host.numel())};

  DecodeBuildBuffers buf;
  prepare_decode_buffers(buf,
                         row_ctx,
                         static_cast<size_t>(num_sequences) * 2,
                         /*emit_block_tables=*/true);
  std::vector<torch::Tensor> expanded_embeddings;
  std::vector<int32_t> selected_row_idx;
  expanded_embeddings.reserve(num_sequences * 2);
  selected_row_idx.reserve(num_sequences);

  auto to_worker_device = [this](const torch::Tensor& tensor) {
    if (!tensor.defined() || tensor.device() == device_) {
      return tensor;
    }
    return tensor.to(device_);
  };

  torch::Tensor placeholder = embedding_cache_->embedding_placeholder();
  CHECK(placeholder.defined())
      << "embedding placeholder must be initialized for fake draft context";
  placeholder = to_worker_device(placeholder);

  for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    auto add_row = [&](int32_t token_id,
                       int32_t position_offset,
                       const torch::Tensor& embedding) {
      DecodeTokenInput row;
      row.req_id = seq_id;
      row.token_id = token_id >= 0 ? token_id : 0;
      row.position_offset = position_offset;
      row.append_kv_len = true;
      row.append_q_len_one = true;
      row.append_block_table = true;
      append_decode_token(row_ctx, row, block_size(), buf);
      if (embedding.defined()) {
        expanded_embeddings.emplace_back(to_worker_device(embedding));
      } else {
        expanded_embeddings.emplace_back(placeholder);
      }
    };

    EmbeddingCache::DecodeState state = last_states[seq_id];
    const int32_t current_token_id = token_ids[seq_id];
    if (!state.valid || state.token_id != current_token_id) {
      state = EmbeddingCache::DecodeState();
      state.token_id = current_token_id >= 0 ? current_token_id : 0;
    }
    const bool sequence_uses_two_rows =
        use_uniform_two_rows || state.all_draft_accepted;
    if (sequence_uses_two_rows) {
      int32_t prev_token_id = state.prev_token_id;
      int32_t prev_position_offset = -1;
      torch::Tensor prev_embedding = state.prev_embedding;
      const bool prev_is_placeholder = prev_token_id < 0;
      if (prev_is_placeholder) {
        // The first DP draft extension has no preceding target token.
        // Reuse the current verifier state for the padding row.
        prev_token_id = state.token_id;
        prev_embedding = state.embedding;
      }
      CHECK_GE(prev_token_id, 0)
          << "Eagle/MTP draft extend previous row requires a real token";
      add_row(prev_token_id, prev_position_offset, prev_embedding);
      if (prev_is_placeholder) {
        // Redirect to padding block 0 to avoid overwriting correct KV cache.
        buf.out_new_cache_slots.back() = 0;
      }
#if defined(USE_MUSA)
      if (force_two_rows) {
        buf.out_new_cache_slots.back() = musa::mtp_repair_cache_slot(
            buf.out_new_cache_slots.back(), state.all_draft_accepted);
      }
#endif
    }

    selected_row_idx.emplace_back(
        static_cast<int32_t>(expanded_embeddings.size()));
    add_row(state.token_id, /*position_offset=*/0, state.embedding);
  }

  if (draft_impl_->has_request_state_cache()) {
    auto& spans = input_params.attention.host.kpool_query_lens;
    spans.clear();
    spans.reserve(num_sequences);
    int32_t begin = 0;
    for (const int32_t selected : selected_row_idx) {
      spans.emplace_back(selected + 1 - begin);
      begin = selected + 1;
    }
  }

  CHECK_EQ(buf.out_new_cache_slots.size(), buf.out_positions.size())
      << "draft extend slots/positions mismatch";
  CHECK_EQ(expanded_embeddings.size(), buf.out_positions.size())
      << "draft extend embeddings/positions mismatch";

  set_token_position_tensors(
      extend_input, buf.out_token_ids, buf.out_positions);
  // The draft executes one DECODE row per token, with metadata sized to its
  // actual input instead of the target prefill or verification batch.
  input_params.execution_batch.reset_for_draft_decode(
      extend_input.token_ids_host.numel());
  input_params.meta.batch_forward_type = BatchForwardType::DECODE;
  update_decode_attention_metadata(input_params, buf);
  input_params.attention.rebuild_device_buffer(device_);

  input_params.embedding.input_embedding = torch::stack(expanded_embeddings);
  check_draft_input_embedding(input_params.embedding.input_embedding,
                              "decode extend");

  if (!input_params.parallel.dp_global_token_nums.empty()) {
    if (dp_enabled) {
      constexpr int32_t num_extend_tokens = 2;
      scale_parallel_token_counts(input_params.parallel, num_extend_tokens);
    } else if (input_params.parallel.dp_global_token_nums.size() == 1) {
      input_params.parallel.dp_global_token_nums[0] =
          static_cast<int32_t>(buf.out_positions.size());
    }
  }
  input_params.expert.eplb_decode_token_mask = eplb::expand_decode_token_mask(
      input_params.expert.eplb_decode_token_mask,
      static_cast<int32_t>(buf.out_positions.size()) / num_sequences);

#if defined(USE_NPU)
  // The extend layout is the 2B cache variant during steady overlap decode.
  draft_impl_->prepare_dp_ep_padding_on_stream(input_params, *prepare_stream_);
#endif

  auto& params = extend_input.sampling_params;
  torch::TensorOptions idx_options =
      params.selected_token_idxes.defined()
          ? params.selected_token_idxes.options()
          : torch::dtype(torch::kInt).device(device_);
  if (use_uniform_two_rows) {
    // Uniform extension appends two rows per sequence and select the second
    // row.  Build the tiny control tensor directly on device; copying a
    // temporary pinned CPU tensor forces its allocator to synchronize before
    // the asynchronous H2D has completed.
    params.selected_token_idxes = torch::arange(
        /*start=*/1,
        /*end=*/2 * num_sequences,
        /*step=*/2,
        idx_options);
  } else {
    params.selected_token_idxes = make_pinned_cpu_tensor(selected_row_idx)
                                      .to(idx_options, /*non_blocking=*/true);
  }
  if (!params.sample_idxes.defined()) {
    // This control tensor is always the identity mapping. Generate it directly
    // on device instead of allocating a short-lived pinned H2D source.
    params.sample_idxes = torch::arange(
        /*start=*/0, /*end=*/num_sequences, idx_options);
  }
  extend_input.runtime_.device_tensors_ready = true;
  extend_input.runtime_.metadata_ready_event =
      prepare_stream_->record_event_or_sync();
}

void MTPWorkerImpl::prepare_draft_inputs(const ForwardInput& input,
                                         ForwardInput& draft_input,
                                         int32_t position_offset) {
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  draft_input = make_llm_draft_input(input);
  if (requires_full_target_replay()) {
    // The first proposal used the target hidden at current_position - 1.
    // Recursive proposals advance from that draft position; target validation
    // continues to use the unshifted input template.
    --position_offset;
    draft_input.input_params.attn_metadata.reset();
  }
  prepare_draft_sampling(draft_input.sampling_params);
  draft_input.runtime_.metadata_ready_event.reset();
  draft_input.runtime_.device_tensors_ready = false;

  auto& input_params = draft_input.input_params;
  input_params.embedding.input_embedding = torch::Tensor();
  const int32_t num_sequences = input_params.meta.num_sequences;
  if (draft_impl_->has_request_state_cache()) {
    input_params.attention.host.kpool_query_lens.assign(num_sequences, 1);
    input_params.meta.num_speculative_tokens = 0;
    // The first draft already restored its request slot. Subsequent drafts
    // append to that live state instead of replaying a prefix restore.
    input_params.embedding.linear_state_read_ids =
        input_params.embedding.linear_state_ids;
    input_params.embedding.linear_state_read_indices =
        input_params.embedding.linear_state_indices;
  } else {
    clear_draft_state(input_params);
  }
  DecodeBatchContext row_ctx = make_decode_batch_context(input);
  DecodeBuildBuffers buf;
  prepare_decode_buffers(buf,
                         row_ctx,
                         static_cast<size_t>(num_sequences),
                         /*emit_block_tables=*/false);

  for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    DecodeTokenInput row;
    row.req_id = seq_id;
    row.position_offset = position_offset;
    row.append_token = false;
    append_decode_token(row_ctx, row, block_size(), buf);
  }

  CHECK_EQ(buf.out_new_cache_slots.size(), buf.out_positions.size())
      << "draft kv slots/positions mismatch";

  set_positions_tensor(draft_input,
                       make_pinned_cpu_tensor(buf.out_positions),
                       input.positions.options());
  update_decode_kv_metadata(input_params, buf);
  auto& offsets = input_params.attention.host.q_cu_seq_lens;
  offsets.resize(num_sequences + 1);
  offsets[0] = 0;
  for (int32_t i = 0; i < num_sequences; ++i) {
    offsets[i + 1] = offsets[i] + input_params.get_q_seq_len(i);
  }
  input_params.attention.rebuild_device_buffer(device_);
#if defined(USE_NPU)
  // Later draft steps share the B cache variant.
  draft_impl_->prepare_dp_ep_padding_on_stream(input_params, *prepare_stream_);
#endif
  // token_ids is intentionally filled later from the previous draft output.
  draft_input.runtime_.device_tensors_ready = false;

  // Positions/KV metadata do not depend on the in-flight draft result. Prepare
  // them concurrently; token ids and embeddings are filled on compute_stream.
  draft_input.runtime_.metadata_ready_event =
      prepare_stream_->record_event_or_sync();
}

SampleOutput MTPWorkerImpl::validate(
    SamplingParameters sampling_params,
    const std::vector<ForwardOutput>& draft_outputs,
    ForwardOutput& target_output,
    const std::vector<uint8_t>& invalid_draft) {
  const bool probabilistic =
      options_.enable_probabilistic_draft() &&
      sampling_params.sampling_mode != SamplingMode::GREEDY;
  std::vector<torch::Tensor> draft_tokens;
  std::vector<torch::Tensor> draft_logits_steps;
  draft_tokens.reserve(draft_outputs.size());
  if (probabilistic) {
    draft_logits_steps.reserve(draft_outputs.size());
  }
  for (const auto& draft_output : draft_outputs) {
    draft_tokens.emplace_back(draft_output.sample_output.next_tokens);
    if (probabilistic) {
      draft_logits_steps.emplace_back(draft_output.sample_output.draft_logits);
    }
  }
  const auto draft_token_ids = torch::stack(draft_tokens, /*dim=*/1);
  const auto draft_logits = probabilistic
                                ? torch::stack(draft_logits_steps, /*dim=*/1)
                                : torch::Tensor();
  const auto verify_draft_token_ids =
      JsonObjectDecodeAdapter::mask_invalid_draft_tokens(draft_token_ids,
                                                         invalid_draft);
  if (context_.get_model_args().model_type() == "glm_loop") {
    sampling_params.use_top_p_gather = true;
  }
  if (!target_output.logits.defined() &&
      target_output.sample_output.next_tokens.defined()) {
    return rejection_sample_greedy_tokens(
        sampling_params,
        verify_draft_token_ids,
        target_output.sample_output.next_tokens,
        target_output.sample_output.embeddings,
        options_.synthetic_acceptance_rates());
  }
  return rejection_sample(sampling_params,
                          verify_draft_token_ids,
                          draft_logits,
                          target_output.logits,
                          target_output.sample_output.embeddings,
                          options_.synthetic_acceptance_rates());
}

}  // namespace xllm
