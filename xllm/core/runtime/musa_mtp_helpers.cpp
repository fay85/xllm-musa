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

#include "core/runtime/musa_mtp_helpers.h"

#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <utility>

#include "core/framework/config/scheduler_config.h"
#include "core/framework/model/model_sampling_input.h"
#include "core/framework/parallel_state/parallel_state.h"
#include "core/framework/speculative/mtp_async_input_builder.h"
#include "core/framework/speculative/mtp_async_state.h"
#include "core/platform/platform.h"
#include "core/runtime/musa_mtp_draft.h"
#include "util/env_var.h"

#if defined(USE_MUSA)
#include "core/kernels/musa/musa_ops_api.h"
#endif

namespace xllm::musa_mtp {
namespace {

void rebuild_musa_device_draft_paged_metadata(ForwardInput& draft_input,
                                              int64_t block_size) {
  auto& dev = draft_input.input_params.attention.device;
  const int64_t rows = draft_input.positions.numel();
  if (rows <= 0 || block_size <= 0 || !dev.kv_seq_lens.defined() ||
      dev.kv_seq_lens.numel() != rows) {
    return;
  }
#if defined(USE_MUSA)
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
#endif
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
#if defined(USE_MUSA)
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
#else
  (void)draft_input;
  (void)block_table_source;
  (void)accepted_tokens;
  (void)accepted_embeddings;
  (void)embedding_placeholder;
  (void)base_positions;
  (void)base_kv_seq_lens;
  (void)block_size;
  return false;
#endif
}

}  // namespace

bool try_upload_musa_positions(const torch::Tensor& positions_host,
                               const torch::TensorOptions& device_options,
                               torch::Tensor& positions_out) {
  if (!Platform::supports_packed_input_preupload() ||
      !positions_host.defined() || !positions_host.device().is_cpu() ||
      !device_options.has_dtype() ||
      positions_host.scalar_type() == device_options.dtype().toScalarType() ||
      (device_options.dtype().toScalarType() != torch::kInt32 &&
       device_options.dtype().toScalarType() != torch::kInt64)) {
    return false;
  }
  const int64_t numel = positions_host.numel();
  thread_local std::array<torch::Tensor, 4> staged_pool;
  thread_local size_t slot_idx = 0;
  torch::Tensor& pool = staged_pool[slot_idx];
  slot_idx = (slot_idx + 1) % staged_pool.size();
  const auto target_dtype = device_options.dtype().toScalarType();
  if (!pool.defined() || pool.scalar_type() != target_dtype ||
      pool.numel() < numel) {
    pool = torch::empty({std::max<int64_t>(4096, numel)},
                        torch::TensorOptions()
                            .dtype(target_dtype)
                            .device(torch::kCPU)
                            .pinned_memory(true));
  }
  torch::Tensor staged = pool.narrow(0, 0, numel).view(positions_host.sizes());
  staged.copy_(positions_host);
  positions_out = staged.to(device_options, /*non_blocking=*/true);
  return true;
}

void init_musa_speculative_compute_stream(
    const ModelArgs& model_args,
    Device& device,
    std::unique_ptr<Stream>& compute_stream) {
  if (!Platform::is_musa()) {
    return;
  }
  static const bool use_pool_compute_stream = util::get_bool_env(
      "XLLM_MUSA_POOL_COMPUTE_STREAM", /*default_value=*/true);
  const bool is_qwen3 = model_args.model_type() == "qwen3";
  if (use_pool_compute_stream && !is_qwen3) {
    compute_stream = device.get_stream_from_pool();
  } else if (use_pool_compute_stream) {
    LOG(WARNING) << "MUSA pool compute streams are not validated for Qwen3 "
                    "attention; using the default compute stream.";
  }
  LOG(INFO) << "MUSA speculative compute stream initialized: "
            << *compute_stream << ", use_pool_compute_stream="
            << (use_pool_compute_stream && !is_qwen3);
}

void populate_musa_pcp_selected_token_idxes(const ForwardInput& input,
                                            const ParallelArgs& parallel_args,
                                            ForwardInput& processed_input) {
  if (Platform::is_musa() && parallel_args.cp_size() == 2 &&
      !input.input_params.meta.is_graph_warmup &&
      input.input_params.meta.num_sequences == 1 &&
      input.sampling_params.selected_token_idxes.defined() &&
      input.sampling_params.selected_token_idxes.is_cpu() &&
      input.sampling_params.selected_token_idxes.numel() > 0 &&
      input.sampling_params.selected_token_idxes.numel() <= 16) {
    torch::Tensor cpu_t =
        input.sampling_params.selected_token_idxes.to(torch::kLong)
            .contiguous();
    const int64_t* ptr = cpu_t.data_ptr<int64_t>();
    processed_input.input_params.pcp_selected_token_idxes_host.assign(
        ptr, ptr + cpu_t.numel());
  }
}

void configure_musa_pcp_prefill_target(
    const ForwardInput& input,
    const ParallelArgs& parallel_args,
    ForwardInput& target_input,
    bool* skip_pcp_gather,
    std::vector<int64_t>* pcp_selected_idxes_host,
    bool* is_final_prefill_chunk) {
  *skip_pcp_gather = false;
  *is_final_prefill_chunk = false;
  pcp_selected_idxes_host->clear();
  if (!Platform::is_musa()) {
    return;
  }
  const bool has_selected_tokens =
      input.sampling_params.selected_token_idxes.defined();
  const int64_t max_chunk_tokens = ::xllm::SchedulerConfig::get_instance()
                                       .max_tokens_per_chunk_for_prefill();
  *pcp_selected_idxes_host = input.input_params.pcp_selected_token_idxes_host;
  if (pcp_selected_idxes_host->empty() && has_selected_tokens &&
      input.sampling_params.selected_token_idxes.is_cpu() &&
      input.sampling_params.selected_token_idxes.numel() > 0 &&
      input.sampling_params.selected_token_idxes.numel() <= 16) {
    torch::Tensor cpu_t =
        input.sampling_params.selected_token_idxes.to(torch::kLong)
            .contiguous();
    const int64_t* ptr = cpu_t.data_ptr<int64_t>();
    pcp_selected_idxes_host->assign(ptr, ptr + cpu_t.numel());
  }
  if (pcp_selected_idxes_host->empty() && has_selected_tokens &&
      input.input_params.meta.num_sequences == 1 &&
      input.sampling_params.selected_token_idxes.numel() == 1 &&
      input.token_ids.defined() && input.token_ids.numel() > 0) {
    pcp_selected_idxes_host->push_back(input.token_ids.numel() - 1);
  }
  const bool can_skip_pcp_gather_selected =
      parallel_args.cp_size() == 2 && has_selected_tokens &&
      !input.input_params.meta.is_graph_warmup &&
      input.input_params.meta.num_sequences == 1 &&
      !pcp_selected_idxes_host->empty();
  *skip_pcp_gather = (parallel_args.cp_size() > 1 && !has_selected_tokens &&
                      input.input_params.meta.num_sequences == 1 &&
                      max_chunk_tokens > 0 && input.token_ids.defined() &&
                      input.token_ids.numel() == max_chunk_tokens) ||
                     can_skip_pcp_gather_selected;
  const bool defer_pcp_state_sync =
      parallel_args.cp_size() == 2 && !input.input_params.meta.is_graph_warmup;
  *is_final_prefill_chunk =
      has_selected_tokens && !input.input_params.meta.is_graph_warmup;
  if (*skip_pcp_gather) {
    target_input.input_params.skip_pcp_gather = true;
    target_input.input_params.pcp_selected_token_idxes_host =
        *pcp_selected_idxes_host;
  }
  if (defer_pcp_state_sync) {
    target_input.input_params.defer_pcp_state_sync = true;
  }
  if (*is_final_prefill_chunk) {
    target_input.input_params.is_final_prefill_chunk = true;
  }
}

void configure_musa_pcp_prefill_draft(
    bool skip_pcp_gather,
    bool is_final_prefill_chunk,
    const std::vector<int64_t>& pcp_selected_idxes_host,
    ForwardInput& prefill_input) {
  if (!Platform::is_musa()) {
    return;
  }
  if (skip_pcp_gather) {
    prefill_input.input_params.skip_pcp_gather = true;
    prefill_input.input_params.pcp_input_is_sharded = true;
    if (prefill_input.sampling_params.selected_token_idxes.defined()) {
      prefill_input.input_params.pcp_selected_token_idxes_host =
          pcp_selected_idxes_host;
    } else {
      prefill_input.input_params.pcp_selected_token_idxes_host.clear();
    }
  }
  if (is_final_prefill_chunk) {
    prefill_input.input_params.is_final_prefill_chunk = true;
  }
}

bool try_broadcast_musa_prefill_tokens_host(
    const ParallelArgs& parallel_args,
    Stream& compute_stream,
    torch::Tensor& sampled,
    torch::Tensor& sampled_tokens_host) {
  auto* tp_group = parallel_args.tp_group_;
  auto* cp_group = parallel_args.cp_group_;
  const bool has_tp_peer = parallel_args.tp_size() == 2 &&
                           tp_group != nullptr && tp_group->world_size() == 2;
  if (!Platform::is_musa() || (parallel_args.tp_size() != 1 && !has_tp_peer) ||
      parallel_args.cp_size() != 2 || cp_group == nullptr ||
      cp_group == tp_group || !sampled.defined() || sampled.numel() <= 0) {
    return false;
  }
  constexpr int32_t root_rank = 0;
  const bool is_tp_root = !has_tp_peer || tp_group->rank() == root_rank;
  const bool is_cp_root = cp_group->rank() == root_rank;
  const bool is_root = is_tp_root && is_cp_root;
  if (is_root && sampled.dim() == 1 && sampled.numel() <= 64 &&
      (sampled.scalar_type() == torch::kInt64 ||
       sampled.scalar_type() == torch::kInt32)) {
    thread_local torch::Tensor prefill_tok_bcast_i64;
    thread_local torch::Tensor prefill_tok_bcast_i32;
    torch::Tensor& pool = sampled.scalar_type() == torch::kInt64
                              ? prefill_tok_bcast_i64
                              : prefill_tok_bcast_i32;
    if (!pool.defined() || pool.numel() < sampled.numel()) {
      pool = torch::empty(
          {std::max<int64_t>(64, sampled.numel())},
          sampled.options().device(torch::kCPU).pinned_memory(true));
    }
    sampled_tokens_host = pool.narrow(0, 0, sampled.numel());
  } else {
    sampled_tokens_host =
        torch::empty(sampled.sizes(),
                     sampled.options().device(torch::kCPU).pinned_memory(true));
  }
  if (is_root) {
    sampled_tokens_host.copy_(sampled, /*non_blocking=*/true);
    // Sync only compute_stream on global root so TCPStore broadcast
    // never stalls behind async checkpoints or non-root rank tails.
    compute_stream.synchronize();
  }
  const bool tp_ok = !has_tp_peer || tp_group->try_broadcast_host_metadata(
                                         sampled_tokens_host, root_rank);
  const bool cp_ok = tp_ok && cp_group->try_broadcast_host_metadata(
                                  sampled_tokens_host, root_rank);
  if (!cp_ok) {
    sampled_tokens_host = torch::Tensor();
    return false;
  }
  if (!is_root) {
    sampled.copy_(sampled_tokens_host, /*non_blocking=*/true);
  }
  return true;
}

bool upload_musa_prefill_token_ids(const std::vector<int32_t>& new_token_ids,
                                   const torch::Tensor& positions,
                                   torch::Tensor& token_ids) {
  if (!Platform::supports_packed_input_preupload() || !positions.defined() ||
      new_token_ids.empty()) {
    return false;
  }
  const auto target_dtype = positions.scalar_type();
  if (target_dtype != torch::kInt64 && target_dtype != torch::kInt32) {
    return false;
  }
  const int64_t n = static_cast<int64_t>(new_token_ids.size());
  thread_local torch::Tensor prefill_tok_pinned_i64;
  thread_local torch::Tensor prefill_tok_pinned_i32;
  torch::Tensor& pool = target_dtype == torch::kInt64 ? prefill_tok_pinned_i64
                                                      : prefill_tok_pinned_i32;
  if (!pool.defined() || pool.numel() < n) {
    pool = torch::empty({std::max<int64_t>(8192, n)},
                        torch::TensorOptions()
                            .dtype(target_dtype)
                            .device(torch::kCPU)
                            .pinned_memory(true));
  }
  torch::Tensor pinned_src = pool.narrow(0, 0, n);
  if (target_dtype == torch::kInt64) {
    int64_t* dst = pinned_src.data_ptr<int64_t>();
    for (int64_t idx = 0; idx < n; ++idx) {
      dst[idx] = static_cast<int64_t>(new_token_ids[idx]);
    }
  } else {
    std::memcpy(pinned_src.data_ptr<int32_t>(),
                new_token_ids.data(),
                static_cast<size_t>(n) * sizeof(int32_t));
  }
  token_ids = pinned_src.to(positions.options(), /*non_blocking=*/true);
  return true;
}

bool try_patch_musa_prefill_placeholders(
    const torch::Tensor& sampled,
    const std::vector<int64_t>& draft_placeholder_positions,
    ForwardInput& prefill_input) {
  if (!Platform::is_musa() || !prefill_input.token_ids.defined() ||
      prefill_input.token_ids.device() != prefill_input.positions.device() ||
      prefill_input.token_ids.scalar_type() !=
          prefill_input.positions.scalar_type() ||
      prefill_input.token_ids.numel() != prefill_input.token_ids_host.numel() ||
      draft_placeholder_positions.empty() ||
      static_cast<int64_t>(draft_placeholder_positions.size()) !=
          sampled.numel() ||
      draft_placeholder_positions.size() > 16) {
    return false;
  }
  torch::Tensor sampled_flat = sampled.flatten();
  for (size_t idx = 0; idx < draft_placeholder_positions.size(); ++idx) {
    prefill_input.token_ids.narrow(0, draft_placeholder_positions[idx], 1)
        .copy_(sampled_flat.narrow(0, static_cast<int64_t>(idx), 1),
               /*non_blocking=*/true);
  }
  return true;
}

void prepare_musa_next_draft_from_accepted_state(
    ForwardInput& draft_input,
    const ForwardInput& block_table_source,
    const torch::Tensor& accepted_tokens,
    const torch::Tensor& accepted_embeddings,
    const torch::Tensor& embedding_placeholder,
    const torch::Tensor& base_positions,
    const torch::Tensor& base_kv_seq_lens,
    bool rebuild_expanded_decode_metadata,
    int32_t block_size) {
  if (!apply_musa_next_draft_inputs(draft_input,
                                    block_table_source,
                                    accepted_tokens,
                                    accepted_embeddings,
                                    embedding_placeholder,
                                    base_positions,
                                    base_kv_seq_lens,
                                    block_size)) {
    mtp_async::prepare_next_draft_from_accepted_state(
        draft_input,
        block_table_source,
        accepted_tokens,
        accepted_embeddings,
        embedding_placeholder,
        base_positions,
        base_kv_seq_lens,
        /*use_chunked_prefill=*/false,
        rebuild_expanded_decode_metadata,
        block_size);
  }
  rebuild_musa_device_draft_paged_metadata(draft_input, block_size);
}

torch::Tensor extract_musa_target_base_kv_seq_lens(
    const torch::Tensor& validate_kv_seq_lens,
    int64_t batch_size,
    int32_t num_val_tokens,
    bool fallback_chunked_prefill) {
  const torch::Tensor cu = validate_kv_seq_lens.flatten();
  const int64_t expanded_rows = batch_size * num_val_tokens;
  if (cu.numel() == expanded_rows + 1) {
    return mtp_async::extract_target_base_kv_seq_lens(
        cu.slice(0, 1) - cu.slice(0, 0, -1),
        batch_size,
        num_val_tokens,
        /*use_chunked_prefill=*/false);
  }
  if (cu.numel() == batch_size + 1) {
    return mtp_async::extract_target_base_kv_seq_lens(
        cu.slice(0, 1) - cu.slice(0, 0, -1),
        batch_size,
        num_val_tokens,
        /*use_chunked_prefill=*/true);
  }
  return mtp_async::extract_target_base_kv_seq_lens(validate_kv_seq_lens,
                                                    batch_size,
                                                    num_val_tokens,
                                                    fallback_chunked_prefill);
}

bool supports_musa_combined_first_draft(const ParallelArgs& parallel_args,
                                        const ModelArgs& target_args,
                                        const ModelArgs* draft_args,
                                        bool draft_initialized,
                                        const Device& device) {
  if (!draft_initialized || draft_args == nullptr) {
    return false;
  }
  const bool has_cross_dp_collectives =
      parallel_args.dp_size() > 1 &&
      (parallel_args.ep_size() > 1 || target_args.n_routed_experts() > 0 ||
       !parallel_args.mapping_data().empty());
  if (has_cross_dp_collectives || parallel_args.cp_size() > 1) {
    return false;
  }
  const bool supported_model =
      mtp_async::classify_combined_draft_execution_path(
          draft_args->model_type()) ==
      mtp_async::CombinedDraftExecutionPath::QWEN3_5_PAGED_ATTENTION;
  return supported_model && device.unwrap().is_privateuseone();
}

void maybe_attach_musa_recursive_sampling(const ModelContext& draft_context,
                                          bool has_vocab_mapping,
                                          const ParallelArgs& parallel_args,
                                          const ForwardInput& input,
                                          int32_t num_speculative_tokens,
                                          ForwardInput& combined_input) {
  if (Platform::is_musa() &&
      musa::supports_recursive_mtp(draft_context,
                                   parallel_args,
                                   input,
                                   combined_input.sampling_params,
                                   has_vocab_mapping)) {
    ModelSamplingInput sampling;
    sampling.parameters = combined_input.sampling_params;
    sampling.num_draft_steps = num_speculative_tokens;
    combined_input.input_params.sampling = std::move(sampling);
  }
}

bool can_use_musa_tp2_sharded_greedy_verify(
    const ParallelArgs& parallel_args,
    const std::vector<double>& synthetic_acceptance_rates,
    const SamplingParameters& sampling_params,
    const SamplingParameters& verify_sampling_params) {
  return Platform::is_musa() && parallel_args.tp_group_ != nullptr &&
         parallel_args.tp_group_->world_size() == 2 &&
         sampling_params.sampling_mode == SamplingMode::GREEDY &&
         !verify_sampling_params.logprobs &&
         !verify_sampling_params.use_beam_search &&
         !verify_sampling_params.filter_mask.defined() &&
         !verify_sampling_params.filter_bitmask.defined() &&
         !verify_sampling_params.frequency_penalties.defined() &&
         !verify_sampling_params.presence_penalties.defined() &&
         !verify_sampling_params.repetition_penalties.defined() &&
         !verify_sampling_params.logprob_token_ids.defined() &&
         synthetic_acceptance_rates.empty() &&
         verify_sampling_params.selected_token_idxes.defined() &&
         verify_sampling_params.selected_token_idxes.numel() > 0 &&
         verify_sampling_params.selected_token_idxes.numel() <= 256;
}

struct ScopedMusaSkipLmHeadGatherGuard::Impl {
#if defined(USE_MUSA)
  explicit Impl(bool skip) : scope(skip) {}
  kernel::musa::ScopedMusaSkipLmHeadGather scope;
#else
  explicit Impl(bool) {}
#endif
};

ScopedMusaSkipLmHeadGatherGuard::ScopedMusaSkipLmHeadGatherGuard(bool skip)
    : impl_(std::make_unique<Impl>(skip)) {}

ScopedMusaSkipLmHeadGatherGuard::~ScopedMusaSkipLmHeadGatherGuard() = default;

bool try_musa_tp2_sharded_greedy_verify(
    const ParallelArgs& parallel_args,
    int64_t full_vocab,
    const std::vector<double>& synthetic_acceptance_rates,
    const SamplingParameters& sampling_params,
    const SamplingParameters& verify_sampling_params,
    const torch::Tensor& verify_draft_token_ids,
    ForwardOutput& target_output,
    SampleOutput* sample_output,
    bool* used_sharded_argmax) {
  if (used_sharded_argmax != nullptr) {
    *used_sharded_argmax = false;
  }
  if (!Platform::is_musa()) {
    return false;
  }
  const int64_t expected_rows =
      verify_draft_token_ids.size(0) * (verify_draft_token_ids.size(1) + 1);
  const bool is_sharded_target_logits =
      parallel_args.tp_group_ != nullptr &&
      parallel_args.tp_group_->world_size() == 2 &&
      target_output.logits.defined() && target_output.logits.dim() == 2 &&
      target_output.logits.size(1) * 2 == full_vocab;
#if defined(USE_MUSA)
  if (is_sharded_target_logits &&
      can_use_musa_tp2_sharded_greedy_verify(parallel_args,
                                             synthetic_acceptance_rates,
                                             sampling_params,
                                             verify_sampling_params) &&
      target_output.logits.size(0) == expected_rows &&
      kernel::musa::row_argmax_supported(target_output.logits)) {
    auto [local_vals, local_ids] =
        kernel::musa::row_argmax_with_values(target_output.logits);
    torch::Tensor global_argmax;
    if (parallel_args.tp_group_->try_tp2_ipc_argmax_reduce(
            local_vals,
            local_ids,
            global_argmax,
            /*id_offset=*/target_output.logits.size(1))) {
      sample_output->next_tokens = kernel::musa::greedy_spec_accept(
          global_argmax, verify_draft_token_ids);
      if (target_output.sample_output.embeddings.defined()) {
        sample_output->embeddings = target_output.sample_output.embeddings.view(
            {sample_output->next_tokens.size(0),
             sample_output->next_tokens.size(1),
             target_output.sample_output.embeddings.size(-1)});
      }
      if (used_sharded_argmax != nullptr) {
        *used_sharded_argmax = true;
      }
      return true;
    }
  }
#else
  (void)expected_rows;
  (void)synthetic_acceptance_rates;
  (void)sampling_params;
  (void)verify_sampling_params;
  (void)sample_output;
#endif
  if (is_sharded_target_logits) {
    target_output.logits =
        parallel_state::gather(target_output.logits, parallel_args.tp_group_);
  }
  return false;
}

}  // namespace xllm::musa_mtp
