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

#include "layers/common/attention_metadata_builder.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include "core/common/global_flags.h"
#include "core/framework/config/execution_config.h"
#include "core/platform/platform.h"
#include "core/util/seq_lens.h"
#include "framework/model/model_args.h"
#include "framework/model/model_input_params.h"
#include "layers/common/attention_metadata.h"

#if defined(USE_NPU)
#include "core/platform/npu/acl_graph_task_update_context.h"
#endif

namespace xllm::layer {

#if defined(USE_MUSA)
torch::Tensor resolve_paged_kv_source(const torch::Tensor& host,
                                      const torch::Tensor& device,
                                      const torch::Tensor& plan_mirror,
                                      bool is_graph_plan) {
  if (plan_mirror.defined() && (is_graph_plan || !host.defined())) {
    return plan_mirror;
  }
  return host.defined() ? host : device;
}
#endif

namespace {

#if defined(USE_NPU)
std::shared_ptr<const KVShardBatchMetadata> build_dcp_attention_metadata(
    const AttentionMetadata& attention,
    const KVShardLayout& layout) {
  auto metadata = std::make_shared<KVShardBatchMetadata>();
  auto& dcp = *metadata;
  dcp.kv_split_size = layout.dcp_size();
  dcp.kv_split_rank = layout.dcp_rank();
  dcp.local_slot_mapping = attention.slot_mapping;
  const auto& global_lengths = attention.kv_seq_lens_host_vec;
  const auto& expanded = attention.expanded_decode;
  const bool use_expanded = expanded.block_table.defined();
  if (attention.is_chunked_prefill && !use_expanded) {
    const auto& query_ends = attention.q_cu_seq_lens_host_vec;
    const bool has_leading_zero =
        !query_ends.empty() && query_ends.front() == 0;
    const auto first_query_end = query_ends.begin() + has_leading_zero;
    dcp.query_end_offsets.assign(first_query_end, query_ends.end());
    CHECK_EQ(dcp.query_end_offsets.size(), global_lengths.size())
        << "DCP query and KV lengths must describe the same batch";
    dcp.local_kv_lengths.reserve(global_lengths.size());
    int64_t previous_query_end = 0;
    for (size_t i = 0; i < global_lengths.size(); ++i) {
      const int64_t query_end = dcp.query_end_offsets[i];
      const int64_t context_length =
          global_lengths[i] - (query_end - previous_query_end);
      CHECK_GE(query_end, previous_query_end);
      CHECK_GE(context_length, 0);
      dcp.has_context |= context_length > 0;
      dcp.local_kv_lengths.emplace_back(
          layout.local_token_count(context_length));
      previous_query_end = query_end;
    }
  } else {
    auto append_local_lengths = [&](const auto& kv_lengths) {
      dcp.local_kv_lengths.reserve(kv_lengths.size());
      for (int64_t length : kv_lengths) {
        dcp.local_kv_lengths.emplace_back(layout.local_token_count(length));
      }
    };
    if (use_expanded) {
      append_local_lengths(expanded.kv_seq_lens_host_vec);
    } else {
      append_local_lengths(global_lengths);
    }
    dcp.query_end_offsets.resize(dcp.local_kv_lengths.size());
    std::iota(dcp.query_end_offsets.begin(),
              dcp.query_end_offsets.end(),
              /*value=*/1);
  }
  const auto& context = attention.acl_graph_task_update_context;
  if (context != nullptr && context->capturing) {
    const int64_t first_shard_token =
        static_cast<int64_t>(layout.dcp_rank()) * layout.physical_dim();
    const auto& kv_seq_lens =
        use_expanded ? expanded.kv_seq_lens : attention.kv_seq_lens;
    dcp.empty_shard_mask =
        (kv_seq_lens <= first_shard_token).view(/*size=*/{-1, 1, 1});
  }
  return metadata;
}
#endif

torch::TensorOptions int32_options_like(const torch::Tensor& preferred,
                                        const torch::Tensor& fallback) {
  if (preferred.defined()) {
    return preferred.options().dtype(torch::kInt32);
  }
  if (fallback.defined()) {
    return fallback.options().dtype(torch::kInt32);
  }
  return torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
}

#if defined(USE_MUSA)
torch::Tensor to_host_int32_contiguous(const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return {};
  }
  torch::Tensor result =
      tensor.device().is_cpu() ? tensor : tensor.to(torch::kCPU);
  if (result.scalar_type() != torch::kInt32) {
    result = result.to(torch::kInt32);
  }
  return result.contiguous();
}

torch::Tensor to_int32_contiguous(const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return {};
  }
  torch::Tensor result = tensor;
  if (result.scalar_type() != torch::kInt32) {
    result = result.to(torch::kInt32);
  }
  return result.contiguous();
}

torch::Tensor prepend_zero(const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return {};
  }
  torch::Tensor zero = torch::zeros({1}, tensor.options());
  return torch::cat({zero, tensor}, 0).contiguous();
}

void convert_cumulative_lengths(std::vector<int32_t>& lengths,
                                int64_t sequence_count) {
  if (lengths.empty() ||
      lengths.size() == static_cast<size_t>(sequence_count)) {
    return;
  }
  CHECK_EQ(lengths.front(), 0);

  std::vector<int32_t> per_sequence_lengths;
  per_sequence_lengths.reserve(lengths.size() - 1);
  for (size_t i = 1; i < lengths.size(); ++i) {
    per_sequence_lengths.emplace_back(lengths[i] - lengths[i - 1]);
  }
  lengths = std::move(per_sequence_lengths);
}

void populate_fa3_attention_metadata(
    AttentionMetadata& attn_metadata,
    const ModelInputParams& params,
    const std::optional<torch::Tensor>& attn_mask) {
  const bool q_lengths_are_cumulative =
      params.attention.host.q_seq_lens.size() > 1 &&
      params.attention.host.q_seq_lens.front() == 0;
  const bool kv_lengths_are_cumulative =
      params.attention.host.kv_seq_lens.size() > 1 &&
      params.attention.host.kv_seq_lens.front() == 0;
  const int64_t q_sequence_count =
      params.attention.host.q_seq_lens.empty()
          ? params.meta.num_sequences
          : static_cast<int64_t>(q_lengths_are_cumulative
                                     ? params.attention.host.q_seq_lens.size() -
                                           1
                                     : params.attention.host.q_seq_lens.size());
  const int64_t kv_sequence_count =
      params.attention.host.kv_seq_lens.empty()
          ? params.meta.num_sequences
          : static_cast<int64_t>(
                kv_lengths_are_cumulative
                    ? params.attention.host.kv_seq_lens.size() - 1
                    : params.attention.host.kv_seq_lens.size());
  attn_metadata.q_seq_lens_vec = params.attention.host.q_seq_lens;
  convert_cumulative_lengths(attn_metadata.q_seq_lens_vec, q_sequence_count);
  convert_cumulative_lengths(attn_metadata.kv_seq_lens_vec, kv_sequence_count);

  const bool q_device_lengths_are_cumulative =
      q_lengths_are_cumulative ||
      (params.attention.device.q_seq_lens.defined() &&
       params.attention.device.q_seq_lens.numel() == q_sequence_count + 1);
  const bool kv_device_lengths_are_cumulative =
      kv_lengths_are_cumulative ||
      (params.attention.device.kv_seq_lens.defined() &&
       params.attention.device.kv_seq_lens.numel() == kv_sequence_count + 1);

  torch::Tensor q_cu_seq_lens = attn_metadata.q_cu_seq_lens;
  if (q_cu_seq_lens.defined() && q_cu_seq_lens.numel() == q_sequence_count) {
    q_cu_seq_lens = prepend_zero(q_lengths_are_cumulative
                                     ? q_cu_seq_lens
                                     : torch::cumsum(q_cu_seq_lens, 0));
  }
  if (!q_cu_seq_lens.defined()) {
    q_cu_seq_lens = params.attention.device.q_cu_seq_lens;
    if (q_cu_seq_lens.defined() && q_cu_seq_lens.numel() == q_sequence_count) {
      q_cu_seq_lens = prepend_zero(q_cu_seq_lens);
    }
  }
  if (!q_cu_seq_lens.defined() &&
      params.attention.device.q_seq_lens.defined()) {
    q_cu_seq_lens = params.attention.device.q_seq_lens;
    if (!q_device_lengths_are_cumulative) {
      q_cu_seq_lens = prepend_zero(torch::cumsum(q_cu_seq_lens, 0));
    }
  }
  attn_metadata.q_cu_seq_lens = to_int32_contiguous(q_cu_seq_lens);

  torch::Tensor kv_cu_seq_lens = attn_metadata.kv_cu_seq_lens;
  bool kv_cu_is_cumulative = kv_cu_seq_lens.defined() &&
                             (kv_device_lengths_are_cumulative ||
                              kv_cu_seq_lens.numel() == kv_sequence_count + 1);
  if (!kv_cu_seq_lens.defined() &&
      params.attention.device.kv_seq_lens.defined()) {
    kv_cu_seq_lens = params.attention.device.kv_seq_lens;
    if (!kv_device_lengths_are_cumulative) {
      kv_cu_seq_lens = prepend_zero(torch::cumsum(kv_cu_seq_lens, 0));
    }
    kv_cu_is_cumulative = true;
  }
  if (kv_cu_seq_lens.defined() && !kv_cu_is_cumulative) {
    kv_cu_seq_lens = prepend_zero(torch::cumsum(kv_cu_seq_lens, 0));
  }
  attn_metadata.kv_cu_seq_lens = to_int32_contiguous(kv_cu_seq_lens);

  const bool is_eager_prefill =
      (attn_metadata.is_prefill || attn_metadata.is_chunked_prefill) &&
      !attn_metadata.enable_cuda_graph;
  if (!is_eager_prefill) {
    if (!attn_metadata.fa3_metadata.paged_kv_indptr_host.defined()) {
      attn_metadata.fa3_metadata.paged_kv_indptr_host =
          to_host_int32_contiguous(
              resolve_paged_kv_source(params.attention.host.paged_kv_indptr,
                                      params.attention.device.paged_kv_indptr));
    }
    if (!attn_metadata.fa3_metadata.paged_kv_indices_host.defined()) {
      attn_metadata.fa3_metadata.paged_kv_indices_host =
          to_host_int32_contiguous(resolve_paged_kv_source(
              params.attention.host.paged_kv_indices,
              params.attention.device.paged_kv_indices));
    }
    if (!attn_metadata.fa3_metadata.paged_kv_last_page_len_host.defined()) {
      attn_metadata.fa3_metadata.paged_kv_last_page_len_host =
          to_host_int32_contiguous(resolve_paged_kv_source(
              params.attention.host.paged_kv_last_page_len,
              params.attention.device.paged_kv_last_page_len));
    }
  }

  if (attn_mask.has_value() && attn_mask->dim() == 1) {
    attn_metadata.attn_mask = attn_mask.value();
  }

  if (params.attention.device.block_tables.defined()) {
    attn_metadata.block_table =
        to_int32_contiguous(params.attention.device.block_tables);
  }
  if ((attn_metadata.is_prefill || attn_metadata.is_chunked_prefill) &&
      params.attention.device.q_seq_lens.defined()) {
    if (q_device_lengths_are_cumulative &&
        params.attention.device.q_seq_lens.numel() == 2) {
      attn_metadata.q_seq_lens = to_int32_contiguous(
          params.attention.device.q_seq_lens.narrow(0, 1, 1));
    } else {
      attn_metadata.q_seq_lens =
          q_device_lengths_are_cumulative
              ? to_int32_contiguous(
                    torch::diff(params.attention.device.q_seq_lens))
              : to_int32_contiguous(params.attention.device.q_seq_lens);
    }
  }
  if (params.attention.device.kv_seq_lens.defined()) {
    if (kv_device_lengths_are_cumulative &&
        params.attention.device.kv_seq_lens.numel() == 2) {
      attn_metadata.kv_seq_lens = to_int32_contiguous(
          params.attention.device.kv_seq_lens.narrow(0, 1, 1));
    } else {
      attn_metadata.kv_seq_lens =
          kv_device_lengths_are_cumulative
              ? to_int32_contiguous(
                    torch::diff(params.attention.device.kv_seq_lens))
              : to_int32_contiguous(params.attention.device.kv_seq_lens);
    }
  }
}
#endif

void materialize_linear_state_validity(
    const ModelInputParams& params,
    const std::optional<torch::Device>& device,
    const AttentionMetadataBuildOptions& build_options,
    AttentionMetadata& attn_metadata) {
  const bool needs_initial_states =
      attn_metadata.is_prefill || attn_metadata.is_chunked_prefill;
  if (!needs_initial_states) {
    return;
  }

  const int64_t mask_rows =
      static_cast<int64_t>(params.linear_state_validity_mask.size());
  // Dense (non-linear) models still emit one linear_state_ids row per batch
  // entry to keep row alignment for downstream consumers, but every slot is
  // the invalid sentinel (-1); see BatchInputBuilder::append_linear_state_row.
  // A canonical validity mask is only required when at least one row carries a
  // real (non-negative) linear-state slot, so mirror
  // has_block(BlockType::LINEAR) rather than treating a placeholder-only
  // container as linear state.
  const bool has_linear_state_rows =
      std::any_of(params.embedding.linear_state_ids.begin(),
                  params.embedding.linear_state_ids.end(),
                  [](int32_t linear_state_id) { return linear_state_id >= 0; });
  if (!attn_metadata.is_dummy && mask_rows == 0) {
    CHECK(!has_linear_state_rows)
        << "linear-state metadata requires a canonical validity mask";
    return;
  }

  if (!(attn_metadata.is_dummy && mask_rows == 0)) {
    int64_t metadata_rows = mask_rows;
    if (!params.embedding.linear_state_ids.empty()) {
      metadata_rows =
          static_cast<int64_t>(params.embedding.linear_state_ids.size());
    } else if (params.embedding.linear_state_indices.defined()) {
      metadata_rows = params.embedding.linear_state_indices.numel();
    }
    CHECK_EQ(mask_rows, metadata_rows)
        << "linear state mask row count mismatch: mask_rows=" << mask_rows
        << ", metadata_rows=" << metadata_rows;
  }

  if (!build_options.materialize_linear_state_validity) {
    return;
  }

  if (params.linear_state_validity_mask_tensor.defined()) {
    CHECK_EQ(params.linear_state_validity_mask_tensor.scalar_type(),
             torch::kBool)
        << "linear state validity tensor must use bool dtype";
    CHECK_EQ(params.linear_state_validity_mask_tensor.numel(), mask_rows)
        << "linear state validity tensor row count mismatch";
    attn_metadata.has_initial_states = params.linear_state_validity_mask_tensor;
    return;
  }

  torch::TensorOptions options;
  if (params.embedding.linear_state_indices.defined()) {
    options = params.embedding.linear_state_indices.options();
  } else if (params.attention.device.q_seq_lens.defined()) {
    options = params.attention.device.q_seq_lens.options();
  } else {
    CHECK(device.has_value())
        << "linear state metadata requires a target device";
    options = torch::TensorOptions().device(device.value());
  }
  options = options.dtype(torch::kBool);
  if (attn_metadata.is_dummy && mask_rows == 0) {
    attn_metadata.has_initial_states = torch::zeros({1}, options);
    return;
  }

  torch::Tensor host_mask = torch::empty(
      {mask_rows},
      options.device(torch::kCPU).pinned_memory(!options.device().is_cpu()));
  std::transform(params.linear_state_validity_mask.begin(),
                 params.linear_state_validity_mask.end(),
                 host_mask.data_ptr<bool>(),
                 [](int64_t value) { return value != 0; });
  attn_metadata.has_initial_states = host_mask.to(options, true);
}

AttentionMetadata build_attention_metadata(
    const ModelInputParams& params,
    bool enable_mla,
    const std::string& compute_dtype,
    const std::optional<torch::Device>& device,
    const std::optional<torch::Tensor>& attn_mask,
    const AttentionMetadataBuildOptions& build_options) {
  // MLA mode still affects which shared tensors must be materialized for
  // attention execution, but the flag itself is no longer carried in metadata.
  AttentionMetadata attn_metadata;
  const auto& forward_type = params.meta.batch_forward_type;
  const bool grouped_speculative_queries =
      uses_grouped_speculative_queries(params);
  const bool chunked_attention =
      forward_type.is_mixed() || uses_chunked_prefill_attention(params);
#if defined(USE_MUSA)
  if (params.attn_metadata != nullptr &&
      params.attn_metadata->enable_cuda_graph) {
    // The executor refreshes metadata before capture/replay. Only reuse it
    // for the same batch phase and query geometry, preserving persistent views.
    CHECK_EQ(params.attn_metadata->is_prefill,
             params.meta.batch_forward_type.is_prefill());
    CHECK_EQ(params.attn_metadata->is_chunked_prefill, chunked_attention);
    CHECK_EQ(params.attn_metadata->num_speculative_tokens,
             params.meta.num_speculative_tokens);
    CHECK_EQ(params.attn_metadata->max_query_len,
             params.meta.q_max_seq_len == 0 ? 1 : params.meta.q_max_seq_len);
    CHECK_GE(params.attn_metadata->max_seq_len,
             std::max<int64_t>(params.meta.kv_max_seq_len,
                               params.graph.kv_seq_len_capacity));
    return *params.attn_metadata;
  }
#endif
  attn_metadata.q_cu_seq_lens = params.attention.device.q_seq_lens;
  attn_metadata.kv_cu_seq_lens = params.attention.device.kv_seq_lens;
#if defined(USE_NPU)
  // BatchInputBuilder supplies per-sequence KV lengths on NPU.  Expose the
  // cumulative form separately so Python graph execution can consume the
  // scheduler-owned tensor without rebuilding it in the model path.
  if (attn_metadata.kv_cu_seq_lens.defined() &&
      attn_metadata.kv_cu_seq_lens.numel() == params.meta.num_sequences) {
    torch::Tensor kv_seq_lens = attn_metadata.kv_cu_seq_lens.to(torch::kInt32);
    torch::Tensor kv_cumsum =
        torch::cumsum(kv_seq_lens, /*dim=*/0, torch::kInt32);
    attn_metadata.kv_cu_seq_lens = torch::cat(
        {torch::zeros({1}, kv_seq_lens.options()), kv_cumsum}, /*dim=*/0);
  }
#endif
  attn_metadata.max_query_len = params.meta.q_max_seq_len;
  attn_metadata.max_seq_len = std::max<int64_t>(
      params.meta.kv_max_seq_len, params.graph.kv_seq_len_capacity);
  if (!params.attention.host.kv_seq_lens.empty()) {
    const bool is_cu_seq_lens =
        params.attention.host.kv_seq_lens.size() ==
            static_cast<size_t>(params.meta.num_sequences + 1) &&
        params.attention.host.kv_seq_lens.front() == 0;
    attn_metadata.total_kv_len =
        is_cu_seq_lens
            ? params.attention.host.kv_seq_lens.back()
            : std::accumulate(params.attention.host.kv_seq_lens.begin(),
                              params.attention.host.kv_seq_lens.end(),
                              int64_t{0});
  }
  attn_metadata.kv_seq_lens_vec = params.attention.host.kv_seq_lens;
#if !defined(USE_MUSA)
  attn_metadata.q_seq_lens_vec = params.attention.host.q_seq_lens;
#endif
  attn_metadata.slot_mapping = params.attention.device.new_cache_slots;
  attn_metadata.linear_state_indices = params.embedding.linear_state_indices;
  attn_metadata.kpool_query_lens = params.attention.host.kpool_query_lens;
  attn_metadata.compute_dtype = compute_dtype;
#if defined(USE_DCU)
  attn_metadata.use_dense_flash_attention =
      params.graph.use_dense_flash_attention;
#endif
  if (params.graph.has_expanded_decode()) {
    auto& metadata = attn_metadata.expanded_decode;
    metadata.kv_seq_lens = params.graph.expanded_kv_seq_lens;
    metadata.block_table = params.graph.expanded_block_tables;
    metadata.paged_kv_indptr = params.graph.expanded_paged_kv_indptr;
    metadata.paged_kv_indices = params.graph.expanded_paged_kv_indices;
    metadata.paged_kv_last_page_len =
        params.graph.expanded_paged_kv_last_page_len;
    metadata.paged_attention_tiling_data = params.graph.expanded_tiling_data;
    metadata.kv_seq_lens_host_vec = params.graph.expanded_kv_seq_lens_vec;
    metadata.kv_seq_lens_host =
        torch::tensor(metadata.kv_seq_lens_host_vec, /*options=*/torch::kInt32);
  }
  attn_metadata.num_speculative_tokens = params.meta.num_speculative_tokens;
  attn_metadata.use_dflash_proposal_attention =
      params.use_dflash_proposal_attention;

  // for flashinfer
  attn_metadata.paged_kv_indptr = params.attention.device.paged_kv_indptr;
  attn_metadata.paged_kv_indices = params.attention.device.paged_kv_indices;
  attn_metadata.paged_kv_last_page_len =
      params.attention.device.paged_kv_last_page_len;
#if defined(USE_CUDA)
  attn_metadata.plan_info = std::make_shared<PlanInfo>();
#endif

  if constexpr (Platform::is_cuda() || Platform::is_dcu() ||
                Platform::is_npu() || Platform::is_mlu()) {
    // Use the explicit mask or the prepared graph mask, when available.
    std::optional<torch::Tensor> mask_to_use = attn_mask;
    if (!mask_to_use.has_value() && params.graph.attn_mask.defined()) {
      mask_to_use = params.graph.attn_mask;
    }
    if (mask_to_use.has_value()) {
      attn_metadata.attn_mask = mask_to_use.value();
    }
  }

#if defined(USE_NPU)
  attn_metadata.acl_graph_task_update_context =
      params.graph.acl_graph_task_update_context;
  const bool is_decode = !forward_type.is_prefill() && !chunked_attention;
  const bool use_acl_graph =
      ::xllm::ExecutionConfig::get_instance().enable_graph() &&
      params.enable_graph && (is_decode || grouped_speculative_queries) &&
      params.graph.tiling_data.defined();
  if (use_acl_graph) {
    // ACL graph mode: use CustomPagedAttention with tiling_data on device
    attn_metadata.paged_attention_tiling_data = params.graph.tiling_data;
  }
  if (!params.attention.host.q_seq_lens.empty()) {
    attn_metadata.q_seq_lens_host =
        torch::tensor(params.attention.host.q_seq_lens, torch::kInt);
  }
  if (!params.attention.host.kv_seq_lens.empty()) {
    attn_metadata.kv_seq_lens_host =
        torch::tensor(params.attention.host.kv_seq_lens, torch::kInt);
  }
  if (!params.attention.host.q_cu_seq_lens.empty()) {
    attn_metadata.q_cu_seq_lens_host_vec.reserve(
        params.attention.host.q_cu_seq_lens.size());
    for (int32_t len : params.attention.host.q_cu_seq_lens) {
      attn_metadata.q_cu_seq_lens_host_vec.emplace_back(len);
    }
  }
  if (!params.attention.host.kv_seq_lens.empty()) {
    attn_metadata.kv_seq_lens_host_vec.reserve(
        params.attention.host.kv_seq_lens.size());
    std::vector<int64_t> kv_cu;
    kv_cu.reserve(params.attention.host.kv_seq_lens.size());
    int64_t total = 0;
    for (int32_t len : params.attention.host.kv_seq_lens) {
      total += len;
      kv_cu.emplace_back(total);
      attn_metadata.kv_seq_lens_host_vec.emplace_back(len);
    }
    attn_metadata.kv_cu_seq_lens_host_vec = std::move(kv_cu);
  }
  if (!is_decode && build_options.materialize_fia_mask) {
    constexpr int64_t kFiaSplitFuseMaskSize = 2048;
    torch::Device mask_device = torch::kCPU;
    if (params.attention.device.q_seq_lens.defined()) {
      mask_device = params.attention.device.q_seq_lens.device();
    } else if (params.embedding.input_embedding.defined()) {
      mask_device = params.embedding.input_embedding.device();
    }
    torch::TensorOptions mask_options =
        torch::TensorOptions().dtype(torch::kFloat32).device(mask_device);
    attn_metadata.fia_attn_mask =
        torch::triu(torch::ones({kFiaSplitFuseMaskSize, kFiaSplitFuseMaskSize},
                                mask_options),
                    1)
            .to(torch::kInt8)
            .contiguous();
  }
#endif
  attn_metadata.is_chunked_prefill = chunked_attention;
  attn_metadata.is_prefill = forward_type.is_prefill();
  attn_metadata.is_mixed = forward_type.is_mixed();
  attn_metadata.prefill_without_cache = params.prefill_without_cache;

  // MLA-family MLU paths require per-sequence q/kv lengths during prefill.
  if (!attn_metadata.is_prefill || enable_mla) {
    attn_metadata.block_table = params.attention.device.block_tables;
    if constexpr (!Platform::is_npu() && !Platform::is_cuda() &&
                  !Platform::is_musa()) {
      attn_metadata.kv_seq_lens =
          torch::diff(params.attention.device.kv_seq_lens);  // kv seqlens
      attn_metadata.q_seq_lens =
          torch::diff(params.attention.device.q_seq_lens);  // q seqlens
    }
  }
#if defined(USE_NPU)
  // NPU path uses per-sequence lengths (not cumulative), so no diff.
  // Ensure per-sequence lengths are available for NPU kernels in all phases.
  if (params.attention.device.kv_seq_lens.defined()) {
    attn_metadata.kv_seq_lens = params.attention.device.kv_seq_lens;
  }
  if (params.attention.device.q_seq_lens.defined()) {
    attn_metadata.q_seq_lens = params.attention.device.q_seq_lens;
    torch::Tensor q_cu_seq_lens = params.attention.device.q_cu_seq_lens;
    if (!q_cu_seq_lens.defined()) {
      q_cu_seq_lens = torch::cumsum(attn_metadata.q_seq_lens, 0);
    }
    q_cu_seq_lens = q_cu_seq_lens.to(torch::kInt32);
    const bool q_cu_has_leading_zero =
        !params.attention.host.q_cu_seq_lens.empty() &&
        params.attention.host.q_cu_seq_lens.front() == 0;
    if (params.graph.tiling_data.defined() || q_cu_has_leading_zero) {
      attn_metadata.q_cu_seq_lens = q_cu_seq_lens;
    } else {
      torch::Tensor zero = torch::zeros({1}, q_cu_seq_lens.options());
      attn_metadata.q_cu_seq_lens = torch::cat({zero, q_cu_seq_lens}, 0);
    }
  }
#endif

  // Empty shards may retain materialized multi-token query geometry.
  const bool use_fixed_dummy = params.meta.q_max_seq_len == 0;
  attn_metadata.is_dummy =
      use_fixed_dummy ||
      (params.meta.num_sequences == 0 && params.execution_batch.num_tokens > 0);
  if (use_fixed_dummy) {
    torch::TensorOptions options =
        int32_options_like(params.attention.device.new_cache_slots,
                           params.attention.device.q_seq_lens);
    if (!params.attention.device.new_cache_slots.defined() &&
        !params.attention.device.q_seq_lens.defined()) {
      CHECK(device.has_value())
          << "dummy attention requires device when new_cache_slots is "
             "undefined";
      options = options.device(device.value());
    }
    // Construct fixed dummy metadata on its destination device to avoid H2D
    // copies from host initializer lists.
    attn_metadata.slot_mapping = torch::zeros({1}, options);
    attn_metadata.q_cu_seq_lens = torch::arange(2, options);
    attn_metadata.kv_cu_seq_lens = torch::arange(2, options);
    attn_metadata.q_seq_lens = torch::ones({1}, options);
    attn_metadata.kv_seq_lens = torch::ones({1}, options);
    attn_metadata.paged_kv_indptr = torch::arange(2, options);
    attn_metadata.paged_kv_indices = torch::zeros({1}, options);
    attn_metadata.paged_kv_last_page_len = torch::ones({1}, options);
    // These backends keep host vectors as one length per sequence. Keep the
    // dummy row consistent with normal batches; the *_cu_seq_lens tensors
    // above carry the cumulative representation.
    if constexpr (Platform::is_npu() || Platform::is_musa()) {
      attn_metadata.q_seq_lens_vec = {1};
      attn_metadata.kv_seq_lens_vec = {1};
    } else {
      attn_metadata.q_seq_lens_vec = {0, 1};
      attn_metadata.kv_seq_lens_vec = {0, 1};
    }
#if defined(USE_NPU)
    attn_metadata.q_cu_seq_lens_host_vec = {0, 1};
#endif
    attn_metadata.block_table = torch::zeros({1, 1}, options);
    attn_metadata.max_query_len = 1;
    attn_metadata.max_seq_len = std::max<int64_t>(attn_metadata.max_seq_len, 1);
    attn_metadata.total_kv_len = 1;
  }
  materialize_linear_state_validity(
      params, device, build_options, attn_metadata);

  // Set is_causal: true for prefill (causal attention), false for decode
  // (non-causal) Default to true (causal) if not explicitly set
  attn_metadata.is_causal =
      attn_metadata.is_prefill || attn_metadata.is_chunked_prefill;

  // Copy graph mode flag from params. AttentionMetadata keeps the historical
  // CUDA-oriented name for CUDA/MUSA attention plan handling.
  attn_metadata.enable_cuda_graph = params.enable_graph;

#if defined(USE_MUSA)
  // Fixed dummy tensors are already canonical; preserve their geometry.
  if (!use_fixed_dummy) {
    populate_fa3_attention_metadata(attn_metadata, params, attn_mask);
  }
#endif

#if defined(USE_CUDA)
  if (attn_metadata.is_causal && !attn_metadata.enable_cuda_graph) {
    attn_metadata.qo_indptr = attn_metadata.q_cu_seq_lens.to(torch::kCUDA);
  }
#endif
  if constexpr (Platform::is_musa()) {
    if (attn_metadata.is_causal && !attn_metadata.enable_cuda_graph &&
        attn_metadata.q_cu_seq_lens.defined()) {
      attn_metadata.qo_indptr = attn_metadata.q_cu_seq_lens;
    }
  }

#if defined(USE_ILU)
  attn_metadata.block_table = params.attention.device.block_tables;
#endif

#if defined(USE_NPU)
  if (build_options.dcp_layout && !attn_metadata.is_dummy &&
      (!attn_metadata.is_prefill ||
       attn_metadata.expanded_decode.block_table.defined())) {
    attn_metadata.kv_shard_batch_metadata =
        build_dcp_attention_metadata(attn_metadata, *build_options.dcp_layout);
  }
#endif

  // TODO: set use_tensor_core from options.
  return attn_metadata;
}

}  // namespace

AttentionMetadata AttentionMetadataBuilder::build(
    const ModelInputParams& params,
    bool enable_mla,
    const std::optional<torch::Tensor>& attn_mask,
    const std::optional<torch::Device>& device,
    const AttentionMetadataBuildOptions& build_options) {
  return AttentionMetadataBuilder::build(
      params, enable_mla, "float", attn_mask, device, build_options);
}

AttentionMetadata AttentionMetadataBuilder::build(
    const ModelInputParams& params,
    bool enable_mla,
    const std::string& compute_dtype,
    const std::optional<torch::Tensor>& attn_mask,
    const std::optional<torch::Device>& device,
    const AttentionMetadataBuildOptions& build_options) {
  return build_attention_metadata(
      params, enable_mla, compute_dtype, device, attn_mask, build_options);
}

void AttentionMetadataBuilder::build_linear_prefill(
    AttentionMetadata& attn_metadata,
    int64_t block_size,
    bool build_chunk_indices) {
  if (has_verification_queries(attn_metadata) ||
      (!attn_metadata.is_prefill && !attn_metadata.is_chunked_prefill)) {
    return;
  }

  CHECK_GT(block_size, 0);
  constexpr int64_t kPadSlotId = -1;
  constexpr int64_t kDefaultMaxNumPrograms = 1024;
  torch::Tensor sequence_lengths = attn_metadata.q_cu_seq_lens.diff();
  torch::Tensor num_blocks =
      ((sequence_lengths + block_size - 1) / block_size).to(torch::kInt64);
  const int32_t total_blocks = num_blocks.sum().item<int32_t>();
  torch::Tensor sequence_ids =
      torch::arange(num_blocks.size(0), num_blocks.options());
  torch::Tensor batch = torch::repeat_interleave(sequence_ids, num_blocks);
  const int64_t schedule_size = batch.size(0);
  const int64_t max_num_programs =
      std::max(kDefaultMaxNumPrograms, schedule_size) * 2;
  torch::Tensor batch_ptr = torch::full({max_num_programs},
                                        kPadSlotId,
                                        torch::TensorOptions()
                                            .dtype(torch::kInt32)
                                            .device(sequence_lengths.device()));
  torch::Tensor token_block_offset_ptr =
      torch::full({max_num_programs},
                  kPadSlotId,
                  torch::TensorOptions()
                      .dtype(torch::kInt32)
                      .device(sequence_lengths.device()));

  std::vector<torch::Tensor> block_offsets;
  block_offsets.reserve(static_cast<size_t>(num_blocks.size(0)));
  for (int64_t sequence_id = 0; sequence_id < num_blocks.size(0);
       ++sequence_id) {
    block_offsets.emplace_back(torch::arange(
        num_blocks[sequence_id].item<int64_t>(), num_blocks.options()));
  }
  torch::Tensor token_block_offsets =
      torch::cat(block_offsets, /*dim=*/-1).to(torch::kInt32);
  batch_ptr.narrow(/*dim=*/0, /*start=*/0, /*length=*/schedule_size)
      .copy_(batch);
  token_block_offset_ptr
      .narrow(/*dim=*/0, /*start=*/0, /*length=*/schedule_size)
      .copy_(token_block_offsets);

  attn_metadata.chunk_indices =
      build_chunk_indices
          ? torch::stack({batch.to(torch::kInt32), token_block_offsets},
                         /*dim=*/1)
          : torch::Tensor();
  attn_metadata.batch = std::move(batch_ptr);
  attn_metadata.token_block_offset = std::move(token_block_offset_ptr);
  attn_metadata.tot = total_blocks;
}

void AttentionMetadataBuilder::prepare_draft_pair(
    ModelInputParams& target,
    const ModelInputParams& source,
    int32_t block_size) {
  const torch::Tensor& source_block_tables =
      source.attention.device.block_tables;
  const auto& host_lengths = source.attention.host.kv_seq_lens;
  CHECK(source_block_tables.defined());
  CHECK_EQ(source_block_tables.dim(), 2);
  CHECK_EQ(source_block_tables.size(/*dim=*/0), host_lengths.size());
  std::vector<int32_t> expanded_host_lengths;
  expanded_host_lengths.reserve(host_lengths.size() * 2);
  for (int32_t length : host_lengths) {
    CHECK_GT(length, 0) << "KV sequence length must be positive";
    expanded_host_lengths.emplace_back(length - 1);
    expanded_host_lengths.emplace_back(length);
  }

  auto& graph = target.graph;
  graph.expanded_kv_seq_lens = target.attention.device.kv_seq_lens;
  graph.expanded_block_tables =
      source_block_tables.repeat_interleave(/*repeats=*/2, /*dim=*/0);
  graph.expanded_kv_seq_lens_vec = std::move(expanded_host_lengths);
  populate_expanded_layout(graph, block_size);
  target.attention.device.block_tables =
      graph.expanded_block_tables.contiguous();
  target.attention.device.paged_kv_indptr =
      target.graph.expanded_paged_kv_indptr;
  target.attention.device.paged_kv_indices =
      target.graph.expanded_paged_kv_indices;
  target.attention.device.paged_kv_last_page_len =
      target.graph.expanded_paged_kv_last_page_len;
  if (source.attention.host.block_tables.defined() &&
      source.attention.host.block_tables.device().is_cpu()) {
    target.attention.host.block_tables =
        source.attention.host.block_tables.repeat_interleave(/*repeats=*/2,
                                                             /*dim=*/0);
  }
}

void AttentionMetadataBuilder::populate_expanded_layout(GraphInput& graph,
                                                        int32_t block_size) {
  const auto& expanded_kv_seq_lens = graph.expanded_kv_seq_lens;
  const auto& expanded_block_tables = graph.expanded_block_tables;
  const auto& expanded_host_kv_seq_lens = graph.expanded_kv_seq_lens_vec;
  CHECK_GT(block_size, 0);
  CHECK_EQ(expanded_kv_seq_lens.dim(), 1);
  CHECK_EQ(expanded_block_tables.dim(), 2);
  CHECK_EQ(expanded_block_tables.size(/*dim=*/0), expanded_kv_seq_lens.numel());
  CHECK_EQ(expanded_host_kv_seq_lens.size(),
           static_cast<size_t>(expanded_kv_seq_lens.numel()));
  CHECK_GT(expanded_block_tables.size(/*dim=*/1), 0);

  const int64_t block_table_width = expanded_block_tables.size(/*dim=*/1);
  std::vector<int32_t> page_counts;
  std::vector<int32_t> indptr{0};
  std::vector<int32_t> last_page_lens;
  page_counts.reserve(expanded_host_kv_seq_lens.size());
  indptr.reserve(expanded_host_kv_seq_lens.size() + 1);
  last_page_lens.reserve(expanded_host_kv_seq_lens.size());
  for (const int32_t length : expanded_host_kv_seq_lens) {
    CHECK_GE(length, 0);
    const int32_t page_count = util::kv_page_count(length, block_size);
    CHECK_LE(page_count, block_table_width)
        << "Expanded KV length exceeds block-table capacity";
    page_counts.emplace_back(page_count);
    indptr.emplace_back(indptr.back() + page_count);
    last_page_lens.emplace_back(util::kv_last_page_len(length, block_size));
  }

  torch::Tensor page_counts_tensor = torch::tensor(
      page_counts,
      expanded_block_tables.options().dtype(/*dtype=*/torch::kInt32));
  torch::Tensor page_offsets = torch::arange(
      expanded_block_tables.size(/*end=*/1), expanded_block_tables.options());
  torch::Tensor valid_pages = page_offsets.unsqueeze(/*dim=*/0) <
                              page_counts_tensor.unsqueeze(/*dim=*/1);

  graph.expanded_paged_kv_indices =
      expanded_block_tables.masked_select(valid_pages).contiguous();
  graph.expanded_paged_kv_indptr = torch::tensor(
      indptr, expanded_block_tables.options().dtype(/*dtype=*/torch::kInt32));
  graph.expanded_paged_kv_last_page_len = torch::tensor(
      last_page_lens,
      expanded_block_tables.options().dtype(/*dtype=*/torch::kInt32));

  graph.expanded_tiling_data = torch::Tensor();
}

std::vector<int32_t> AttentionMetadataBuilder::build_tokenwise_kv_seq_lens(
    const AttentionHostInput& host) {
  const auto& q_seq_lens = host.q_seq_lens;
  const auto& kv_seq_lens = host.kv_seq_lens;
  CHECK_EQ(q_seq_lens.size(), kv_seq_lens.size())
      << "q/kv sequence lengths must both be sequence-scoped";
  std::vector<int32_t> expanded_kv_seq_lens;
  for (size_t seq_idx = 0; seq_idx < q_seq_lens.size(); ++seq_idx) {
    const int32_t q_len = q_seq_lens[seq_idx];
    const int32_t kv_len = kv_seq_lens[seq_idx];
    CHECK_GE(q_len, 1) << "query sequence length must be positive";
    CHECK_GE(kv_len, q_len) << "KV length must include query tokens";
    for (int32_t token_idx = 0; token_idx < q_len; ++token_idx) {
      expanded_kv_seq_lens.emplace_back(kv_len - q_len + token_idx + 1);
    }
  }
  return expanded_kv_seq_lens;
}

void AttentionMetadataBuilder::prepare_uniform_decode(ModelInputParams& params,
                                                      int32_t block_size,
                                                      bool defer_paging) {
  const auto& host = params.attention.host;
  const auto& blocks = params.attention.device.block_tables;
  const int64_t batch_size = params.meta.num_sequences;
  const int64_t width = params.meta.q_max_seq_len;
  CHECK_EQ(host.q_seq_lens.size(), batch_size);
  auto& graph = params.graph;
  graph.expanded_kv_seq_lens_vec = build_tokenwise_kv_seq_lens(host);
  CHECK_EQ(graph.expanded_kv_seq_lens_vec.size(), batch_size * width);
  graph.expanded_kv_seq_lens =
      torch::tensor(graph.expanded_kv_seq_lens_vec,
                    torch::TensorOptions()
                        .dtype(/*dtype=*/torch::kInt32)
                        .pinned_memory(/*pinned_memory=*/true))
          .to(blocks.device(), /*non_blocking=*/true);
  graph.expanded_block_tables =
      blocks.narrow(/*dim=*/0, /*start=*/0, batch_size)
          .repeat_interleave(width, /*dim=*/0);
  if (!defer_paging) {
    populate_expanded_layout(graph, block_size);
  }
}

}  // namespace xllm::layer
