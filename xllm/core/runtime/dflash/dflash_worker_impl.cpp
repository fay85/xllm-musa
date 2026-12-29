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

#include "runtime/dflash/dflash_worker_impl.h"

#include <c10/util/SmallVector.h>
#include <glog/logging.h>

#include <algorithm>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/common/instance_role_util.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/parallel_state/parallel_state.h"
#include "core/framework/speculative/adaptive_pruning_helpers.h"
#include "core/framework/speculative/adaptive_speculative_controller.h"
#include "core/framework/speculative/speculative_profile_registry.h"
#include "core/layers/common/kv_shard_batch_metadata.h"
#include "framework/model/model_args.h"
#include "framework/model/model_sampling_input.h"
#include "framework/sampling/sampling_params.h"
#include "layers/common/attention_metadata.h"
#include "layers/common/attention_metadata_builder.h"
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_MUSA)
#include "framework/kv_cache_transfer/kv_transfer_completion.h"
#include "framework/kv_cache_transfer/mooncake_kv_cache_transfer.h"
#endif
#if defined(USE_NPU)
#include "core/kernels/npu/utils.h"
#include "core/layers/common/expanded_decode_metadata_builder.h"
#include "core/layers/npu_torch/deepseek_sparse_attention.h"
#endif
#if defined(USE_MUSA)
#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/kernels/musa/musa_dsv4_ops_api.h"
#include "core/layers/musa/deepseek_v41/prefill_tail.h"
#include "core/platform/musa/musa_layer_synchronizer.h"
#include "core/util/env_var.h"
#endif
#include "core/framework/constraint/draft_validation.h"
#include "core/framework/speculative/spec_input_builder.h"
#include "core/framework/speculative/spec_verify.h"
#include "core/platform/platform.h"
#include "runtime/dflash/dflash_context_positions.h"
#include "runtime/draft_model_config.h"
#include "runtime/llm_worker_impl.h"
#include "runtime/speculative_worker_utils.h"
#include "util/json_reader.h"
#include "util/model_config_utils.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {
namespace {

using speculative_worker::clear_all_output_embeddings;
using speculative_worker::clear_selected_embeddings;
using speculative_worker::record_metadata_ready_event;
using speculative_worker::wait_metadata_ready_event;

bool dsv4_fast_greedy_verify_enabled() {
#if defined(USE_MUSA)
  return util::get_bool_env("XLLM_DSV4_FAST_GREEDY_VERIFY", false);
#else
  return false;
#endif
}

bool w6s_single_stream_spec() {
#if defined(USE_MUSA)
  static const bool enabled =
      util::get_bool_env("XLLM_DSV41_W6S_SINGLE_STREAM_SPEC", false);
  return enabled;
#else
  return false;
#endif
}

runtime::Options target_options(const runtime::Options& options) {
  runtime::Options opts = options;
  opts.enable_schedule_overlap(false)
      .is_draft_engine(false)
      .enable_graph_aux_hidden_states(true);
  return opts;
}

runtime::Options draft_options(const runtime::Options& options,
                               bool enable_dflash_xfia) {
  const bool sample_from_anchor =
      SpeculativeConfig::is_dspark_algorithm(options.speculative_algorithm());
  // DFlash-style drafts execute one forward. Their proposal geometry is
  // carried separately from the speculative-token count used by DSpark.
  const int32_t draft_num_speculative_tokens =
      sample_from_anchor ? options.num_speculative_tokens() : 0;
  const int32_t draft_query_width =
      std::max(1,
               dflash_detail::decode_draft_width(
                   options.num_speculative_tokens(), sample_from_anchor));
  runtime::Options opts = options;
  opts.enable_schedule_overlap(false)
      .backend("llm")
      .is_draft_engine(true)
      .num_decoding_tokens(1)
      .num_speculative_tokens(draft_num_speculative_tokens)
      .draft_graph_query_width(draft_query_width)
      .enable_dflash_xfia(enable_dflash_xfia)
      .enable_graph_aux_hidden_states(false);
  return opts;
}

// Resolve the draft topology once, before constructing its worker. Shared
// output weights retain the target communication layout.
struct DraftWorkerConfig {
  ParallelArgs parallel_args;
  runtime::Options options;
};

DraftWorkerConfig resolve_draft_worker_config(
    const ParallelArgs& target_parallel_args,
    const runtime::Options& options,
    bool enable_dflash_xfia) {
  DraftWorkerConfig config{target_parallel_args,
                           draft_options(options, enable_dflash_xfia)};
  if (Platform::uses_cp_independent_tp_for_block_diffusion_draft()) {
    if (target_parallel_args.cp_size() > 1) {
      config.parallel_args =
          parallel_state::get_cp_independent_tp_parallel_args(
              target_parallel_args);
      if (!SpeculativeConfig::is_dspark_algorithm(
              options.speculative_algorithm()) &&
          config.parallel_args.lm_head_group_ == nullptr) {
        config.parallel_args.lm_head_group_ = target_parallel_args.tp_group_;
      }
    }
    config.options.cp_size(config.parallel_args.cp_size())
        .tp_size(config.parallel_args.tp_size());
  }
  LOG(INFO) << "Draft parallel layout: algorithm="
            << options.speculative_algorithm()
            << ", rank=" << config.parallel_args.rank()
            << ", target_cp=" << target_parallel_args.cp_size()
            << ", target_tp=" << target_parallel_args.tp_size()
            << ", draft_cp=" << config.parallel_args.cp_size()
            << ", draft_tp=" << config.parallel_args.tp_size()
            << ", draft_tp_group_size="
            << (config.parallel_args.tp_group_ != nullptr
                    ? config.parallel_args.tp_group_->world_size()
                    : 1);
  return config;
}

void expand_block_parallel_sequence_rows(ModelInputParams& input_params,
                                         int32_t query_width) {
  input_params.meta.num_sequences *= query_width;
  if (input_params.meta.actual_num_sequences > 0) {
    input_params.meta.actual_num_sequences *= query_width;
  }
}

// Stage a host int32 vector to `device` on the caller's active stream.
// Wave 5F-1: Synchronous staging of tiny temporary CPU vectors eliminates async DMA UAF!
torch::Tensor cpu_int_vec_to_device(const std::vector<int32_t>& values,
                                    const Device& device) {
  return safe_to(
      specBuilder::make_cpu_int_tensor(values),
      torch::TensorOptions().dtype(torch::kInt).device(device.unwrap()),
      /*non_blocking=*/false);
}

void repeat_sampling_tensor(torch::Tensor& tensor, int32_t repeats) {
  if (tensor.defined()) {
    tensor = tensor.repeat_interleave(/*repeats=*/repeats, /*dim=*/0);
  }
}

void repeat_sampling_params(SamplingParameters& sampling_params,
                            int32_t repeats) {
  repeat_sampling_tensor(sampling_params.frequency_penalties, repeats);
  repeat_sampling_tensor(sampling_params.presence_penalties, repeats);
  repeat_sampling_tensor(sampling_params.repetition_penalties, repeats);
  repeat_sampling_tensor(sampling_params.temperatures, repeats);
  repeat_sampling_tensor(sampling_params.top_p, repeats);
  repeat_sampling_tensor(sampling_params.top_k, repeats);
  repeat_sampling_tensor(sampling_params.unique_token_ids, repeats);
  repeat_sampling_tensor(sampling_params.unique_token_counts, repeats);
  repeat_sampling_tensor(sampling_params.unique_token_ids_lens, repeats);
  repeat_sampling_tensor(sampling_params.do_sample, repeats);
}

// Stages the drafted block to pinned host memory with an async copy on the
// current compute stream. The JSON grammar replay needs the draft tokens on
// the host to advance per-sequence grammar states; issuing the copy right
// after the draft forward lets the validate-input host prep overlap with it.
// The caller must record a copy-completion event and wait before reading.
torch::Tensor stage_draft_tokens_to_pinned_host(
    const torch::Tensor& draft_token_ids) {
  CHECK_EQ(draft_token_ids.dim(), 2)
      << "DFlash JSON grammar replay requires [batch, block] draft ids";
  torch::Tensor pinned = torch::empty(draft_token_ids.sizes(),
                                      torch::TensorOptions()
                                          .dtype(draft_token_ids.dtype())
                                          .device(torch::kCPU)
                                          .pinned_memory(true));
  pinned.copy_(draft_token_ids, /*non_blocking=*/true);
  return pinned;
}

#if defined(USE_NPU)
void build_dflash_expanded_spec_verify_graph_input(
    ModelInputParams& input_params,
    const torch::Device& device,
    int32_t block_size) {
  if (!input_params.is_spec_verify ||
      !input_params.meta.batch_forward_type.is_chunked_prefill()) {
    return;
  }
  const auto& q_seq_lens = input_params.attention.host.q_seq_lens;
  const auto& kv_seq_lens = input_params.attention.host.kv_seq_lens;
  CHECK(!q_seq_lens.empty());
  CHECK_EQ(q_seq_lens.size(), kv_seq_lens.size());
  std::vector<int32_t> expanded_kv_seq_lens =
      layer::ExpandedDecodeMetadataBuilder::build_tokenwise_kv_seq_lens(
          q_seq_lens, kv_seq_lens);
  torch::Tensor expanded_kv_seq_lens_device =
      torch::tensor(expanded_kv_seq_lens,
                    torch::TensorOptions()
                        .dtype(torch::kInt)
                        .device(torch::kCPU)
                        .pinned_memory(true))
          .to(device, /*non_blocking=*/true);

  torch::Tensor expanded_block_tables =
      layer::ExpandedDecodeMetadataBuilder::build_tokenwise_block_tables(
          input_params.attention.device.block_tables, q_seq_lens);
  layer::ExpandedDecodeMetadataBuilder::populate_expanded_layout(
      input_params,
      expanded_kv_seq_lens_device,
      expanded_block_tables,
      std::move(expanded_kv_seq_lens),
      block_size);
}
#endif

// Rebuilds the [B] plain-RoPE decode base positions (kv_len - 1) shared by the
// synchronous and asynchronous decode paths. MRoPE axis rows carry a request
// delta, so the KV lengths are the only authoritative source.
std::vector<int32_t> rebuild_decode_base_positions(
    const ModelInputParams& input_params) {
  const int32_t num_sequences = input_params.meta.num_sequences;
  std::vector<int32_t> positions;
  positions.reserve(static_cast<size_t>(num_sequences));
  for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    const int32_t kv_len = specBuilder::calc_kv_len(
        input_params.attention.host.kv_seq_lens, seq_id, /*offset=*/0);
    CHECK_GT(kv_len, 0) << "DFlash decode KV length must be positive, seq="
                        << seq_id;
    positions.emplace_back(kv_len - 1);
  }
  return positions;
}

void normalize_draft_decode_positions(ForwardInput& input) {
  const int32_t num_sequences = input.input_params.meta.num_sequences;
  if (!dflash_detail::is_mrope_context_positions(input.positions_host,
                                                 num_sequences)) {
    return;
  }

  // Only this draft-local copy is rewritten. The shared target input retains
  // its original MRoPE coordinates for verification.
  input.positions_host = specBuilder::make_cpu_int_tensor(
      rebuild_decode_base_positions(input.input_params));
}

void build_query_rows(const ForwardInput& input,
                      int32_t mask_token_id,
                      int32_t num_speculative_tokens,
                      int32_t block_size,
                      bool sample_from_anchor,
                      bool use_block_parallel_rows,
                      specBuilder::DecodeBuildBuffers& buf,
                      std::vector<int32_t>& selected_idxes) {
  const int32_t num_sequences = input.input_params.meta.num_sequences;
  // DFlash: (1 + N) block — slot 0 is the un-selected anchor (real token), the
  // N mask positions are sampled. DSpark: N-wide block — every position is a
  // prediction; slot 0 still carries the real token but is itself sampled
  // (predicts the first draft token), positions 1..N-1 are masks.
  const int32_t query_width = dflash_detail::decode_draft_width(
      num_speculative_tokens, sample_from_anchor);
  specBuilder::DecodeRowContext row_ctx =
      specBuilder::make_decode_row_context(input);
  if (use_block_parallel_rows) {
    CHECK(sample_from_anchor)
        << "block-parallel rows require DSpark anchor sampling";
    CHECK(row_ctx.model_managed_multiblock)
        << "DSV4 block-parallel rows require grouped KV tables";
  }
  Slice<int32_t> token_ids = {
      input.token_ids_host.data_ptr<int32_t>(),
      static_cast<size_t>(input.token_ids_host.numel())};
  CHECK_GE(static_cast<int32_t>(token_ids.size()), num_sequences)
      << "DFlash input token_ids size is smaller than num_sequences.";

  buf.out_token_ids.reserve(num_sequences * query_width);
  buf.out_positions.reserve(num_sequences * query_width);
  buf.out_new_cache_slots.reserve(num_sequences * query_width);
  const int32_t metadata_rows =
      use_block_parallel_rows ? num_sequences * query_width : num_sequences;
  buf.out_kv_seq_lens.reserve(metadata_rows);
  buf.out_q_seq_lens.reserve(metadata_rows);
  buf.out_q_cu_seq_lens.reserve(metadata_rows + 1);

  selected_idxes.reserve(num_sequences * query_width);

  specBuilder::RowSpec row_template;
  row_template.append_kv_len = use_block_parallel_rows;
  row_template.kv_len_offset =
      use_block_parallel_rows ? std::make_optional<int32_t>(query_width - 1)
                              : std::nullopt;
  row_template.append_q_len_one = use_block_parallel_rows;
  row_template.append_block_table = use_block_parallel_rows;

  for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    for (int32_t query_idx = 0; query_idx < query_width; ++query_idx) {
      specBuilder::RowSpec row = row_template;
      row.seq_id = seq_id;
      row.token_id = query_idx == 0 ? token_ids[seq_id] : mask_token_id;
      row.position_offset = query_idx;
      specBuilder::append_decode_row(row_ctx, row, block_size, buf);
      // DFlash skips slot 0 (anchor, not sampled); DSpark samples every slot.
      if (sample_from_anchor || query_idx > 0) {
        selected_idxes.emplace_back(seq_id * query_width + query_idx);
      }
    }

    if (use_block_parallel_rows) {
      continue;
    }
    specBuilder::append_q_seq_len(
        buf.out_q_seq_lens, buf.out_q_cu_seq_lens, query_width);
    // kv_len must cover exactly this block's max absolute position (anchor +
    // query_width - 1), not a fixed anchor + num_speculative_tokens: DFlash's
    // (1+N)-wide block and DSpark's N-wide block (sample_from_anchor) advance
    // the max position by different amounts, and using num_speculative_tokens
    // unconditionally overshoots by one slot for DSpark, exposing an
    // uninitialized cache slot to this block's non-causal attention.
    const int32_t kv_len =
        specBuilder::calc_kv_len(input.input_params.attention.host.kv_seq_lens,
                                 seq_id,
                                 /*offset=*/0) +
        (query_width - 1);
    specBuilder::update_kv_seq_lens_and_max(
        buf.out_kv_seq_lens, kv_len, buf.meta.kv_max_seq_len);
  }
}

std::vector<int64_t> build_accepted_context_rows(
    const ForwardInput& input,
    const torch::Tensor& accepted_tokens_cpu,
    int32_t block_size,
    specBuilder::DecodeBuildBuffers& buf) {
  const int32_t batch_size = static_cast<int32_t>(accepted_tokens_cpu.size(0));
  const int32_t token_width = static_cast<int32_t>(accepted_tokens_cpu.size(1));
  CHECK_EQ(input.input_params.meta.num_sequences, batch_size)
      << "DFlash accepted token batch mismatch.";

  specBuilder::DecodeRowContext row_ctx =
      specBuilder::make_decode_row_context(input);
  std::vector<int64_t> accepted_idxes;
  accepted_idxes.reserve(static_cast<size_t>(accepted_tokens_cpu.numel()));
  buf.out_positions.reserve(buf.out_positions.size() +
                            static_cast<size_t>(accepted_tokens_cpu.numel()));
  buf.out_new_cache_slots.reserve(
      buf.out_new_cache_slots.size() +
      static_cast<size_t>(accepted_tokens_cpu.numel()));

  const int64_t* accepted_tokens_data =
      accepted_tokens_cpu.const_data_ptr<int64_t>();
  for (int32_t seq_id = 0; seq_id < batch_size; ++seq_id) {
    const int64_t row_offset = static_cast<int64_t>(seq_id) * token_width;
    for (int32_t token_idx = 0; token_idx < token_width; ++token_idx) {
      if (accepted_tokens_data[row_offset + token_idx] < 0) {
        break;
      }

      specBuilder::RowSpec row;
      row.seq_id = seq_id;
      row.position_offset = token_idx;
      row.append_token = false;
      row.append_kv_len = false;
      specBuilder::append_decode_row(row_ctx, row, block_size, buf);
      accepted_idxes.emplace_back(row_offset + token_idx);
    }
  }

  CHECK(!accepted_idxes.empty())
      << "DFlash accepted context must not be empty.";
  CHECK_EQ(buf.out_new_cache_slots.size(), buf.out_positions.size())
      << "DFlash accepted context slots/positions mismatch.";
  return accepted_idxes;
}

}  // namespace

bool enable_dflash_proposal_xfia(const torch::Device& device,
                                 const runtime::Options& options) {
  if (options.speculative_algorithm() != "DFlash" &&
      !SpeculativeConfig::is_dflash2_algorithm(
          options.speculative_algorithm())) {
    return false;
  }
#if defined(USE_NPU)
  const bool is_ascend_a3 = kernel::npu::is_ascend_a3();
#else
  const bool is_ascend_a3 = false;
#endif
  return is_ascend_a3 &&
         ModelConfig::is_python_model_impl(
             ModelConfig::get_instance().model_impl()) &&
         device.is_privateuseone() && options.enable_schedule_overlap() &&
         (!options.enable_disagg_pd() ||
          options.instance_role() == InstanceRole::DECODE) &&
         !options.enable_adaptive_speculative_decode();
}

// The target worker type must flow through to the speculative composite: a
// VLM target built as the LLM worker keeps the text-only model bridge, so its
// executor never creates the multimodal pipeline and image requests silently
// lose their embeddings. Text-only deployments pass WorkerType::LLM explicitly.
DFlashWorkerImpl::DFlashWorkerImpl(const ParallelArgs& parallel_args,
                                   const torch::Device& device,
                                   const runtime::Options& options,
                                   WorkerType worker_type)
    : DraftModelSpecWorkerImpl(
          parallel_args,
          device,
          options,
          target_options(options),
          worker_type,
          [&parallel_args, &device, &options] {
            // The draft consumes global token-aligned aux hidden states.
            // MLU restores these rows for GLM-5-Next with DFlash2. NPU admits
            // the proven aux-hidden CP restore pairings (design.md §3.1
            // Gate B4): DeepSeek-V4 on NPU, or GLM-5-Next / glm_moe_dsa on
            // NPU with the DFlash2 algorithm specifically. GLM-5-Next's
            // aux-hidden-buffer CP restore is proven correct
            // (test_glm5_next_cp.py's
            // test_layer_capture_restores_global_rows_with_context_parallelism)
            // but was only verified for DFlash2's dispatch path; other
            // block-diffusion algorithms (DFlash(1), DSpark) stay rejected.
            // glm_moe_dsa (GLM-5.2/5.3) joins the same exemption: glm5_2.py
            // merges the target output and the aux-hidden buffer with one
            // cp_merge_rows permutation (test_glm5_2_cp_ragged.py's
            // test_cp_aux_hidden_is_merged_with_target_in_capture_order),
            // so the DFlash2 draft consumes token-aligned global rows. Its
            // exemption is python-impl only -- the native/ATB glm_moe_dsa
            // has no aux capture and keeps the startup-time rejection.
            bool allow_cp = false;
            // Native MLU V4.1 restores captured target features to global rows
            // before handing them to DSpark; the existing draft path is reused.
            if (parallel_args.cp_size() > 1 && Platform::is_mlu() &&
                !ModelConfig::is_python_model_impl(
                    ModelConfig::get_instance().model_impl())) {
              allow_cp = util::is_deepseek_v41_model_type(util::get_model_type(
                             options.model_path(), options.backend())) &&
                         SpeculativeConfig::is_dspark_algorithm(
                             options.speculative_algorithm());
            }
            if (parallel_args.cp_size() > 1 &&
                (Platform::is_npu() || Platform::is_mlu())) {
              const std::string model_type =
                  util::get_model_type(options.model_path(), options.backend());
              allow_cp = allow_cp ||
                         SpeculativeConfig::is_glm5_next_dflash2(
                             model_type, options.speculative_algorithm()) ||
                         (Platform::is_npu() &&
                          (util::is_deepseek_v4_model_type(model_type) ||
                           SpeculativeConfig::is_glm_moe_dsa_dflash2(
                               model_type,
                               options.speculative_algorithm(),
                               ModelConfig::get_instance().model_impl())));
            }
            if (!allow_cp) {
              CHECK_LE(parallel_args.cp_size(), 1)
                  << "Block-diffusion speculative decoding does not support "
                     "context parallelism (cp_size > 1).";
            }
            const DraftWorkerConfig config = resolve_draft_worker_config(
                parallel_args,
                options,
                enable_dflash_proposal_xfia(device, options));
            return std::make_unique<LLMWorkerImpl>(
                config.parallel_args, device, config.options);
          }) {
  const bool python_dflash = options.speculative_algorithm() == "DFlash" &&
                             Platform::is_npu() &&
                             ModelConfig::is_python_model_impl(
                                 ModelConfig::get_instance().model_impl());
  async_output_enabled_ = python_dflash && enable_schedule_overlap() &&
                          !options.enable_adaptive_speculative_decode();
  proposal_xfia_enabled_ = enable_dflash_proposal_xfia(device, options);
  // Python block-query graphs need proposal metadata on non-XFIA NPUs too.
  proposal_attention_enabled_ =
      proposal_xfia_enabled_ ||
      (Platform::is_npu() && ModelConfig::is_python_model_impl(
                                 ModelConfig::get_instance().model_impl()));
  draft_prelaunch_enabled_for_init_ =
      async_output_enabled_ && proposal_xfia_enabled_ &&
      parallel_args.kv_split_size_effective() == 1;
  speculative_position_labels_.reserve(
      static_cast<size_t>(options.num_speculative_tokens()));
  for (int32_t position = 0; position < options.num_speculative_tokens();
       ++position) {
    speculative_position_labels_.emplace_back(std::to_string(position));
  }

  // Adaptive per-seq validate pruning. DP is supported: the worker gathers
  // each rank's true validate token count over the DP group before the target
  // forward (see sync_dp_global_token_nums_after_prune).
  const bool enable_adaptive = options.enable_adaptive_speculative_decode() &&
                               options.num_speculative_tokens() > 1;
  if (enable_adaptive) {
    adaptive_spec_controller_ =
        std::make_unique<AdaptiveSpeculativeController>(options);
  }
}

DFlashWorkerImpl::~DFlashWorkerImpl() { retire_async_output(); }

bool DFlashWorkerImpl::init_model(const std::string& model_weights_path,
                                  int32_t random_seed,
                                  MasterStatus master_status) {
  // DFlash draft attends each block non-causally, which the shared QWen3 model
  // only wires up on the chunked-prefill mask path. Without it the draft falls
  // back to a causal mask and proposal quality silently degrades, so require
  // the flag rather than accept a misconfigured run.
  CHECK(::xllm::SchedulerConfig::get_instance().enable_chunked_prefill())
      << "Block-diffusion speculative decoding requires "
         "--enable_chunked_prefill=true.";
  CHECK(SpeculativeConfig::is_probabilistic_draft_sampling_supported(
            options_.speculative_algorithm()) ||
        draft_sampling_mode_ == DraftSamplingMode::GREEDY)
      << "This drafter only supports draft_sampling_mode=greedy.";
  bool result = true;
  const bool loading_target =
      impl_->get_status() == WorkerImpl::Status::UNINITIALIZED;
  if (loading_target) {
    result = SpeculativeWorkerImpl::init_model(
        model_weights_path, random_seed, master_status);
  } else {
    CHECK_EQ(draft_impl_->get_status(), WorkerImpl::Status::UNINITIALIZED);
    // Native draft attention ignores use_sliding_window / sliding_window:
    // its NPU FIA uses pre_tokens=INT_MAX, next_tokens=0. Python draft
    // attention consumes the window in npu_paged_attention.py. Neither path
    // compares block_size with the window here: attended KV length also
    // includes target context, rather than only the proposal block.
    result = draft_impl_->WorkerImpl::init_model(
        model_weights_path, random_seed, master_status);
  }

  if (impl_->get_status() == WorkerImpl::Status::LOADED) {
    context_ = impl_->context_;
    target_is_hybrid_recurrent_ =
        has_linear_attention_layers(impl_->context_.get_model_args());
#if defined(USE_MUSA)
    target_is_hybrid_recurrent_ |=
        util::is_deepseek_v41_model_type(
            impl_->context_.get_model_args().model_type()) &&
        util::get_bool_env("XLLM_DSV41_DSPARK_NATIVE", false);
#endif
  }

  if (draft_impl_->get_status() == WorkerImpl::Status::LOADED) {
    if (proposal_attention_enabled_ &&
        (options_.speculative_algorithm() == "DFlash" ||
         SpeculativeConfig::is_dflash2_algorithm(
             options_.speculative_algorithm()))) {
      draft_prelaunch_enabled_for_init_ =
          draft_prelaunch_enabled_for_init_ &&
          draft_impl_->supports_device_only_decode_inputs();
      proposal_xfia_enabled_ = draft_prelaunch_enabled_for_init_;
      draft_impl_->set_device_only_decode_inputs(proposal_xfia_enabled_);
      LOG(INFO) << "DFlash device-only/prelaunch enabled="
                << draft_prelaunch_enabled_for_init_;
    }
    const ModelArgs& draft_args = draft_impl_->context_.get_model_args();
    // DeepSeek-V4 DSpark checkpoints carry trained mtp.0.embed /
    // mtp.<last>.head tensors (with the draft-side QuaRot transform); replacing
    // them after load destroys proposal quality.
    const bool uses_own_head_and_embedding =
        util::is_deepseek_v4_dspark_model_type(draft_args.model_type());
    if (uses_own_head_and_embedding) {
      LOG(INFO) << "Configured DeepSeek-V4 DSpark draft block size: "
                << draft_args.dspark_block_size();
      LOG(INFO) << "Configured DeepSeek-V4 DSpark SAS mode: "
                << (draft_args.dspark_use_native_sas()
                        ? "native explicit indices"
                        : "CANN 9.0-compatible q_len=1 fallback");
#if defined(USE_NPU)
      if (draft_args.dspark_use_native_sas()) {
        LOG(WARNING)
            << "Native DeepSeek-V4 DSpark SAS requires an operator that "
               "accepts non-empty ori_sparse_indices and ori_win_left="
            << layer::deepseek_v4_ori_window_left(
                   draft_args.window_size(),
                   draft_args.dspark_block_size(),
                   /*use_native_dspark_sas=*/true)
            << ".";
      }
#endif
      // Keep the trained mtp.0.embed and mtp.<last>.head modules loaded by
      // DeepseekV4DSparkForCausalLMImpl. Sharing the target modules here makes
      // the draft backbone/Markov head project through the wrong vocabulary
      // basis and reduces acceptance to near-random levels.
    } else {
      const bool python_weights_shared =
          draft_impl_->WorkerImpl::share_weights_from(*impl_);
      if (!python_weights_shared) {
#if defined(USE_NPU)
        const bool dflash2 = SpeculativeConfig::is_dflash2_algorithm(
            options_.speculative_algorithm());
        const bool use_torch_lm_head =
            dflash2 && options_.backend() == "vlm" &&
            impl_->context_.get_model_args().model_type() == "qwen3_5";
        // Native qwen3_5 VLM exposes only the plain torch projection. Other
        // DFlash2 targets retain the fused NPU projection under either backend;
        // DFlash v1 keeps its target embedding sharing on ATB models.
        const bool use_npu_surface =
            !use_torch_lm_head &&
            (::xllm::KernelConfig::get_instance().npu_kernel_backend() !=
                 "TORCH" ||
             dflash2);
        if (use_npu_surface) {
          auto head = impl_->get_npu_lm_head();
          draft_impl_->set_npu_lm_head(head);
          if (dflash2) {
            // The DFlash2 draft backbone deliberately does not register a
            // local embed_tokens module; bind the target's torch embedding
            // after both workers load, independently of the fused NPU head.
            auto word_embedding = impl_->get_word_embedding();
            draft_impl_->set_word_embedding(word_embedding);
          } else {
            auto word_embedding = impl_->get_npu_word_embedding();
            draft_impl_->set_npu_word_embedding(word_embedding);
          }
        } else {
          auto head = impl_->get_lm_head();
          draft_impl_->set_lm_head(head);
          auto word_embedding = impl_->get_word_embedding();
          draft_impl_->set_word_embedding(word_embedding);
        }
#else
        {
          auto head = impl_->get_lm_head();
          draft_impl_->set_lm_head(head);
          auto word_embedding = impl_->get_word_embedding();
          draft_impl_->set_word_embedding(word_embedding);
        }
#endif
      }
    }

    JsonReader reader;
    const std::string config_path = model_weights_path + "/config.json";
    CHECK(reader.parse(config_path))
        << "Failed to parse block-diffusion draft config: " << config_path;
    // The root-level aliases win over the ``text_config`` fallback and any
    // drift surfaces as a WARNING (see read_mask_token_id).
    mask_token_id_ = read_mask_token_id(reader);
    CHECK_GE(mask_token_id_, 0)
        << "Block-diffusion draft config requires mask_token_id, "
           "dflash_config.mask_token_id, dspark_noise_token_id, "
           "text_config.dspark_noise_token_id, or text_config.mask_token_id.";

    const int64_t draft_vocab_size = draft_args.vocab_size();
    CHECK_GT(draft_vocab_size, 0)
        << "Block-diffusion draft vocab_size must be set.";
    CHECK_GE(mask_token_id_, 0)
        << "Block-diffusion mask_token_id (" << mask_token_id_
        << ") must be a valid embedding index (>= 0).";
    CHECK_LT(mask_token_id_, draft_vocab_size)
        << "Block-diffusion mask_token_id (" << mask_token_id_
        << ") must be < draft vocab_size (" << draft_vocab_size << ").";
    if (SpeculativeConfig::is_dflash2_algorithm(
            options_.speculative_algorithm())) {
      const int32_t requested_block_size =
          options_.num_speculative_tokens() + 1;
      CHECK_EQ(requested_block_size, draft_args.dflash2_block_size())
          << "DFlash2 runtime block size must match the draft model's "
             "configured dflash_config.block_size.";
#if defined(USE_NPU)
      // The graph requirement guards the decode-side spec-verify replay, so it
      // is exempt only for an instance that never receives a decode batch:
      // is_pd_prefill_only() rather than a bare role comparison. The role flag
      // alone is not enough -- without enable_disagg_pd the continuous
      // scheduler still schedules decode on an instance whose role says
      // PREFILL, and under enable_pd_ooc the PD prefill instance decodes its
      // offline requests -- either case would silently run the eager
      // validation this CHECK rejects instead of aborting at startup. Note the
      // exemption cannot lean on graph warmup: no warmup runs at all when
      // enable_graph=false, which is the only configuration this CHECK fails.
      CHECK(!target_is_hybrid_recurrent_ || is_pd_prefill_only(options_) ||
            ::xllm::ExecutionConfig::get_instance().enable_graph())
          << "DFlash2 with a hybrid recurrent target requires ACL Graph: the "
             "expanded spec-verify replay path preserves the accepted GDN "
             "checkpoint, while eager validation is not lossless.";
#endif
    }
    // Context hidden comes from the target.
    const ModelArgs& target_args = impl_->context_.get_model_args();

    // Probabilistic rejection requires aligned vocabularies.
    if (draft_sampling_mode_ == DraftSamplingMode::PROBABILISTIC) {
      const int64_t target_vocab_size = target_args.vocab_size();
      CHECK_EQ(draft_vocab_size, target_vocab_size)
          << "draft_sampling_mode=probabilistic requires the draft vocab ("
          << draft_vocab_size << ") to equal the target vocab ("
          << target_vocab_size << ").";
    }
    const int64_t num_target_layers =
        static_cast<int64_t>(target_args.layers_to_capture().size());
    CHECK_GT(num_target_layers, 0)
        << "Block-diffusion draft config requires dspark_target_layer_ids, "
           "target_layer_ids, dflash_config.target_layer_ids, or "
           "aux_hidden_state_layer_ids.";
    expected_context_hidden_size_ =
        static_cast<int64_t>(target_args.hidden_size()) * num_target_layers;
    draft_sas_mode_ = dflash_detail::classify_dspark_sas_mode(
        draft_args, sample_from_anchor());
  }
  return result;
}

std::tuple<int64_t, int64_t> DFlashWorkerImpl::estimate_kv_cache_capacity() {
  CHECK(impl_ != nullptr);
  return estimate_kv_cache_capacity_with_draft(target_options(options_),
                                               draft_impl_->get_options());
}

std::optional<ForwardOutput> DFlashWorkerImpl::step_empty(
    const ForwardInput& input) {
  commit_pending_context();
  if (!input.input_params.meta.batch_forward_type.is_decode()) {
    std::optional<ForwardOutput> output =
        speculative_worker::run_worker_no_sync(
            *impl_, input, *prepare_stream_, *compute_stream_);
    // Active prefill ranks write the draft context KV without a draft forward.
    // Keep idle ranks symmetric: a draft MoE forward here would enter EP
    // collectives that active ranks never join and deadlock the whole group.
    // Sync the target forward before its staged input can be reused.
    compute_stream_->synchronize();
    if (output.has_value()) {
      clear_all_output_embeddings(output.value());
    }
    return output;
  }

  // Idle ranks still use the active ranks' draft width for DP token counts.
  // Their local query geometry follows the draft's dummy input contract.
  const int32_t draft_width = dflash_detail::decode_draft_width(
      options_.num_speculative_tokens(), sample_from_anchor());
  const bool use_block_parallel_rows = draft_use_block_parallel_rows();
  ForwardInput query_input = input;
  dflash_detail::reset_draft_model_metadata(query_input.input_params);
  query_input.input_params.use_dflash_proposal_attention =
      input.input_params.use_dflash_proposal_attention ||
      (proposal_attention_enabled_ && !input.input_params.meta.is_graph_warmup);
  query_input.input_params.meta.batch_forward_type = draft_batch_forward_type();
  const bool is_dsv4_dspark_draft = util::is_deepseek_v4_dspark_model_type(
      draft_impl_->context_.get_model_args().model_type());
  if (options_.dp_size() > 1 && is_dsv4_dspark_draft && draft_width > 1) {
    // Under DP8-Attention + EP8-MoE, preserve the active draft query width so
    // idle DP ranks join the same DSpark draft bucket in lockstep.
    query_input.input_params.meta.q_max_seq_len = draft_width;
    query_input.input_params.meta.actual_num_sequences = 0;
  } else if (draft_impl_->context_.get_model_args().dummy_token_count() == 1) {
    // The metadata builder uses zero query length to materialize a dummy row.
    query_input.input_params.meta.q_max_seq_len = 0;
  } else {
    query_input.input_params.meta.q_max_seq_len =
        use_block_parallel_rows ? 1 : draft_width;
  }
  if (use_block_parallel_rows) {
    expand_block_parallel_sequence_rows(query_input.input_params, draft_width);
  }
  scale_speculative_parallel_token_counts(query_input.input_params,
                                          draft_width);
  expand_draft_block_tables(query_input.input_params);
  // Warmup only: prime the draft; its output is unused. Keep it alive until the
  // sync below so the no-sync draft input is not freed while the target forward
  // launched next can reuse the buffer.
  std::optional<ForwardOutput> draft_output =
      speculative_worker::run_worker_no_sync(
          *draft_impl_, query_input, *prepare_stream_, *compute_stream_);

  ForwardInput validate_input = input;
  validate_input.input_params.use_dflash_proposal_attention = false;
  validate_input.input_params.sampling.reset();
  // Idle decode joins the busy ranks' target validate. Mark the same spec
  // verify flag so every rank captures one expanded graph instead of a
  // separate width-1 graph on the dummy row.
  const bool is_dsv4_dp_target_verify =
      options_.dp_size() > 1 &&
      util::is_deepseek_v4_model_type(
          impl_->context_.get_model_args().model_type()) &&
      options_.num_speculative_tokens() > 0;
  validate_input.input_params.is_spec_verify =
      target_is_hybrid_recurrent_ || is_dsv4_dp_target_verify;
  if (is_dsv4_dp_target_verify) {
    validate_input.input_params.meta.q_max_seq_len =
        options_.num_speculative_tokens() + 1;
    validate_input.input_params.meta.actual_num_sequences = 0;
  }
  // DSpark's N-wide draft geometry must be rescaled to (N+1) for the target's
  // anchor + drafts forward.
  scale_speculative_parallel_token_counts(
      validate_input.input_params, options_.num_speculative_tokens() + 1);
  // Mirror prepare_validate_inputs on the idle shard: a NON-expanded verify
  // pack must export its rows-per-sequence so this fake-single-row batch folds
  // to the same sequence bucket as the busy ranks. Both runners derive the
  // graph key from the SAME group-wide token counts, so a missing width would
  // size this rank locally (width 1 -> 1 sequence-in-1-row vs the busy rank's
  // one-sequence-in-(N+1)-rows) and desynchronize the runner choice: busy
  // ranks replay the target verify graph while this rank falls to eager, and
  // the HCCL collectives in the target forward deadlock. The chunked/expanded
  // layout keeps width 1 (its width is carried by the query-chunk metadata).
  const bool use_chunked_spec_verify =
      SpeculativeConfig::get_instance().enable_atb_spec_kernel() ||
      validate_input.input_params.is_spec_verify;
  if (use_chunked_spec_verify) {
    // Match the active shard's validate mode without turning the idle shard
    // into a real query. Keep q_max_seq_len == 0 so metadata preparation uses
    // its one-row dummy layout and does not update live recurrent state.
    validate_input.input_params.meta.batch_forward_type =
        BatchForwardType::CHUNKED_PREFILL;
  } else {
    validate_input.input_params.meta.spec_verify_width =
        options_.num_speculative_tokens() + 1;
  }
  // Deadlock-safety under DP: when all ranks decode but this rank's shard is
  // empty (fake input), busy peers reach run_validate and allgather their
  // pruned validate counts before the target forward. This idle rank runs the
  // same target forward and must join that allgather in lockstep, contributing
  // its own uniform (unpruned) count. No-op unless adaptive + dp_size>1.
  sync_dp_global_token_nums_for_idle_rank(validate_input.input_params);
  ForwardOutput output =
      speculative_worker::run_worker_no_sync(
          *impl_, validate_input, *prepare_stream_, *compute_stream_)
          .value();
  finish_empty_decode(input, output, draft_output);
  clear_all_output_embeddings(output);
  return output;
}

void DFlashWorkerImpl::finish_empty_decode(
    const ForwardInput& input,
    ForwardOutput& output,
    std::optional<ForwardOutput>& draft_output) {
  if (!draft_prelaunch_enabled_for_init_ ||
      input.input_params.meta.is_graph_warmup) {
    compute_stream_->synchronize();
    return;
  }
  StreamEventPtr ready = compute_stream_->record_event();
  CHECK(ready != nullptr);
  // The next draft must reach DP graph admission while the current target is
  // running, including on idle ranks. Retire the previous idle inputs only
  // after this step's draft and target have both been submitted.
  if (idle_decode_output_.ready_event != nullptr) {
    CHECK(idle_decode_output_.ready_event->synchronize());
  }
  idle_decode_output_.ready_event = std::move(ready);
  idle_decode_output_.retained_inputs = take_retained_inputs(output);
  output.ready_event.reset();
  if (draft_output.has_value()) {
    transfer_retained_inputs(idle_decode_output_, draft_output.value());
  }
  // This worker owns retirement. The empty output carries no token that the
  // generic scheduler must wait to read, and no input it must keep alive.
}

std::optional<ForwardOutput> DFlashWorkerImpl::step_prefill(
    const ForwardInput& input) {
  commit_pending_context();
#if defined(USE_MUSA)
  // Target/context work uses compute_stream_, but bootstrap index_select and
  // EmbeddingCache tail clones previously escaped onto the caller's default
  // stream. Keep all prefill output consumers in one ordered stream.
  c10::StreamGuard prefill_stream_guard = compute_stream_->set_stream_guard();
#endif
  static const bool vlm_prof = (std::getenv("XLLM_VLM_STAGE_PROFILE") != nullptr && std::getenv("XLLM_VLM_STAGE_PROFILE")[0] == '1');
  Timer prof_total_t;
  Timer timer;
  ForwardInput processed_target_input;
  bool cache_only = false;
  ForwardOutput output;
  {
#if defined(USE_MUSA)
    const bool skip_ced =
        util::get_bool_env("XLLM_DSV41_SKIP_INTERMEDIATE_CED", false);
    const auto& ip = input.input_params;
    const auto& next = ip.embedding.extra_token_ids;
    const bool has_next = next.size() == 1 && next.front() >= 0;
    const bool samples = input.sampling_params.selected_token_idxes.defined();
    const bool eligible =
        skip_ced &&
        (options_.kv_cache_transfer_mode() != "PUSH" ||
         input.transfer_kv_infos.empty()) &&
        util::is_deepseek_v41_model_type(
            impl_->context_.get_model_args().model_type()) &&
        ip.meta.num_sequences == 1 && has_next && !samples &&
        input.token_ids.numel() > 512;
    const layer::DeepseekV41CacheOnlyPrefillGuard guard(eligible);
#endif
    output = speculative_worker::run_worker_no_sync(*impl_,
                                                    input,
                                                    *prepare_stream_,
                                                    *compute_stream_,
                                                    &processed_target_input)
                 .value();
#if defined(USE_MUSA)
    cache_only = layer::DeepseekV41CacheOnlyPrefillGuard::active();
    if (cache_only) {
      LOG_FIRST_N(INFO, 4)
          << "V41_CACHE_ONLY_PREFILL_GUARD active tokens="
          << input.token_ids.numel();
    }
#endif
  }
  if (vlm_prof) compute_stream_->synchronize();
  const double prof_tgt_ms = vlm_prof ? timer.elapsed_milliseconds() : 0.0;
  COUNTER_ADD(speculative_execution_latency_seconds_target,
              timer.elapsed_seconds());

  double prof_wkv_ms = 0.0;
  const torch::Tensor& embeddings = output.sample_output.embeddings;
  bool is_compact_multi_seq_tail = false;
  int64_t compact_rw = 0;
  static const bool mk_pf_async_wkv = []() {
    const char* e = std::getenv("XLLM_DSV41_MK_PREFILL_ASYNC_WKV");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  bool do_async_pf_wkv =
      mk_pf_async_wkv && !vlm_prof && !enable_schedule_overlap() &&
      !options_.enable_disagg_pd() && !cache_only &&
      input.transfer_kv_infos.empty() &&
      !input.sampling_params.is_embeddings &&
      embeddings.defined() &&
      input.sampling_params.selected_token_idxes.defined() &&
      output.sample_output.mm_embeddings.empty();
  torch::Tensor deferred_wkv_emb;
  torch::Tensor deferred_wkv_pos;
  torch::Tensor deferred_wkv_slots;
  if (!cache_only && embeddings.defined()) {
    const int64_t emb_rows = embeddings.size(0);
    const int64_t total_pos =
        processed_target_input.positions_host.dim() == 2
            ? processed_target_input.positions_host.size(1)
            : processed_target_input.positions_host.numel();
    const bool is_mrope_positions = dflash_detail::is_mrope_context_positions(
        processed_target_input.positions_host, total_pos);
    if (is_mrope_positions) {
      ModelInputParams& input_params = processed_target_input.input_params;
      const int32_t num_sequences = input_params.meta.num_sequences;
      CHECK_GE(num_sequences, 0);
      std::vector<int32_t> kv_seq_lens;
      std::vector<int32_t> q_seq_lens;
      kv_seq_lens.reserve(static_cast<size_t>(num_sequences));
      q_seq_lens.reserve(static_cast<size_t>(num_sequences));
      for (int32_t seq = 0; seq < num_sequences; ++seq) {
        kv_seq_lens.emplace_back(specBuilder::calc_kv_len(
            input_params.attention.host.kv_seq_lens, seq, /*offset=*/0));
        q_seq_lens.emplace_back(input_params.get_q_seq_len(seq));
      }
      const std::vector<int32_t> token_aligned_positions =
          dflash_detail::build_token_aligned_context_positions(
              kv_seq_lens, q_seq_lens, total_pos);
      torch::Tensor normalized_positions_host =
          specBuilder::make_cpu_int_tensor(token_aligned_positions);
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      torch::Tensor normalized_positions_device =
          safe_to(normalized_positions_host,
                  torch::TensorOptions().dtype(torch::kInt).device(device_),
                  /*non_blocking=*/false);
      processed_target_input.positions_host =
          std::move(normalized_positions_host);
      processed_target_input.positions = std::move(normalized_positions_device);
    }

    const int64_t pos_count = processed_target_input.positions_host.numel();
#if defined(USE_MUSA)
    {
      const auto& ip_wkv = processed_target_input.input_params;
      const int32_t n_seq_wkv = ip_wkv.meta.num_sequences;
      const auto& q_cu_wkv = ip_wkv.attention.host.q_seq_lens;
      const int64_t rw_wkv = impl_->context_.get_model_args().window_size();
      if (n_seq_wkv > 1 && rw_wkv > 0 &&
          util::is_deepseek_v41_model_type(
              impl_->context_.get_model_args().model_type()) &&
          q_cu_wkv.size() == static_cast<size_t>(n_seq_wkv + 1) &&
          static_cast<int64_t>(q_cu_wkv.back()) == pos_count) {
        int64_t expected_compact = 0;
        for (int32_t s = 0; s < n_seq_wkv; ++s) {
          const int64_t ql =
              static_cast<int64_t>(q_cu_wkv[s + 1]) - q_cu_wkv[s];
          expected_compact += std::min(ql, rw_wkv);
        }
        if (expected_compact < pos_count && emb_rows == expected_compact) {
          is_compact_multi_seq_tail = true;
          compact_rw = rw_wkv;
        }
      }
    }
#endif

    torch::Tensor wkv_emb;
    torch::Tensor wkv_pos;
    torch::Tensor wkv_slots;
    if (is_compact_multi_seq_tail) {
      // DeepSeek-V4.1 SWA compact multi-seq aux_hidden_states: embeddings
      // already holds the exact packed [tail(s0), ..., tail(s_{n-1})] rows
      // without allocating a zero-padded total_toks x 25600 buffer.
      const auto& ip_wkv = processed_target_input.input_params;
      const int32_t n_seq_wkv = ip_wkv.meta.num_sequences;
      const auto& q_cu_wkv = ip_wkv.attention.host.q_seq_lens;
      wkv_emb = embeddings;
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      std::vector<torch::Tensor> p_parts;
      p_parts.reserve(static_cast<size_t>(n_seq_wkv));
      for (int32_t s = 0; s < n_seq_wkv; ++s) {
        const int64_t qs = q_cu_wkv[s];
        const int64_t ql = static_cast<int64_t>(q_cu_wkv[s + 1]) - qs;
        const int64_t tl = std::min(ql, compact_rw);
        p_parts.push_back(
            processed_target_input.positions.narrow(0, qs + ql - tl, tl));
      }
      wkv_pos = torch::cat(p_parts, 0).contiguous();
      if (!processed_target_input.input_params.multi_block_tables.empty()) {
        const std::vector<int32_t> grouped_swa_slots =
            specBuilder::build_grouped_prefill_swa_slots(processed_target_input,
                                                         options_.block_size());
        CHECK_EQ(static_cast<int64_t>(grouped_swa_slots.size()), pos_count);
        std::vector<int32_t> compact_slots;
        compact_slots.reserve(static_cast<size_t>(emb_rows));
        for (int32_t s = 0; s < n_seq_wkv; ++s) {
          const int64_t qs = q_cu_wkv[s];
          const int64_t ql = static_cast<int64_t>(q_cu_wkv[s + 1]) - qs;
          const int64_t tl = std::min(ql, compact_rw);
          const int64_t off = qs + ql - tl;
          compact_slots.insert(compact_slots.end(),
                               grouped_swa_slots.begin() + off,
                               grouped_swa_slots.begin() + off + tl);
        }
        wkv_slots = cpu_int_vec_to_device(compact_slots, device_);
      } else {
        const torch::Tensor all_slots =
            processed_target_input.input_params.attention.device.new_cache_slots;
        CHECK(all_slots.defined()) << "DFlash prefill requires context cache slots.";
        std::vector<torch::Tensor> s_parts;
        s_parts.reserve(static_cast<size_t>(n_seq_wkv));
        for (int32_t s = 0; s < n_seq_wkv; ++s) {
          const int64_t qs = q_cu_wkv[s];
          const int64_t ql = static_cast<int64_t>(q_cu_wkv[s + 1]) - qs;
          const int64_t tl = std::min(ql, compact_rw);
          s_parts.push_back(all_slots.narrow(0, qs + ql - tl, tl));
        }
        wkv_slots = torch::cat(s_parts, 0).contiguous();
      }
      CHECK_EQ(wkv_pos.numel(), emb_rows)
          << "DFlash compact prefill hidden/position count mismatch.";
      CHECK_EQ(wkv_slots.numel(), emb_rows)
          << "DFlash compact prefill hidden/cache slot count mismatch.";
      LOG_FIRST_N(INFO, 4) << "V41_COMPACT_PREFILL_AUX_CONSUMED seqs="
                           << n_seq_wkv << " pos_count=" << pos_count
                           << " compact_rows=" << emb_rows;
    } else {
      const int64_t tail_off =
          (emb_rows > 0 && emb_rows < pos_count) ? (pos_count - emb_rows) : 0;
      CHECK_EQ(pos_count - tail_off, emb_rows)
          << "DFlash prefill hidden/position count mismatch.";
      // Wave 5F-1: Keep tail narrow/contiguous & slot upload strictly on compute_stream_!
      torch::Tensor context_positions;
      torch::Tensor context_cache_slots =
          processed_target_input.input_params.attention.device.new_cache_slots;
      {
        c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
        context_positions =
            tail_off > 0
                ? processed_target_input.positions.narrow(0, tail_off, emb_rows)
                      .contiguous()
                : processed_target_input.positions;
        if (!processed_target_input.input_params.multi_block_tables.empty()) {
          const std::vector<int32_t> grouped_swa_slots =
              specBuilder::build_grouped_prefill_swa_slots(processed_target_input,
                                                           options_.block_size());
          if (tail_off > 0) {
            CHECK_EQ(static_cast<int64_t>(grouped_swa_slots.size()), pos_count);
            std::vector<int32_t> tail_slots(
                grouped_swa_slots.begin() + tail_off, grouped_swa_slots.end());
            context_cache_slots = cpu_int_vec_to_device(tail_slots, device_);
          } else {
            context_cache_slots = cpu_int_vec_to_device(grouped_swa_slots, device_);
          }
        } else if (tail_off > 0) {
          context_cache_slots =
              context_cache_slots.narrow(0, tail_off, emb_rows).contiguous();
        }
      }
      CHECK(context_cache_slots.defined())
          << "DFlash prefill requires context cache slots.";
      CHECK_EQ(context_cache_slots.numel(), emb_rows)
          << "DFlash prefill hidden/cache slot count mismatch.";

      // W7C_1_MULTI_SEQ_WKV_TAIL: For multi-request packed prefill, only write the last
      // <= window_size rows per sequence into draft context KV (earlier rows are outside SWA
      // window and zero-padded). Cuts bs=7 wkv_ms from ~111ms to ~1ms!
      wkv_emb = embeddings;
      wkv_pos = context_positions;
      wkv_slots = context_cache_slots;
#if defined(USE_MUSA)
      {
        const auto& ip_wkv = processed_target_input.input_params;
        const int32_t n_seq_wkv = ip_wkv.meta.num_sequences;
        const auto& q_cu_wkv = ip_wkv.attention.host.q_seq_lens;
        const int64_t rw_wkv = impl_->context_.get_model_args().window_size();
        if (tail_off == 0 && n_seq_wkv > 1 && rw_wkv > 0 &&
            util::is_deepseek_v41_model_type(
                impl_->context_.get_model_args().model_type()) &&
            q_cu_wkv.size() == static_cast<size_t>(n_seq_wkv + 1) &&
            static_cast<int64_t>(q_cu_wkv.back()) == emb_rows) {
          bool any_longer = false;
          for (int32_t s = 0; s < n_seq_wkv; ++s) {
            if (static_cast<int64_t>(q_cu_wkv[s + 1] - q_cu_wkv[s]) > rw_wkv) {
              any_longer = true;
              break;
            }
          }
          if (any_longer) {
            c10::StreamGuard sg = compute_stream_->set_stream_guard();
            std::vector<torch::Tensor> e_parts, p_parts, s_parts;
            e_parts.reserve(static_cast<size_t>(n_seq_wkv));
            p_parts.reserve(static_cast<size_t>(n_seq_wkv));
            s_parts.reserve(static_cast<size_t>(n_seq_wkv));
            for (int32_t s = 0; s < n_seq_wkv; ++s) {
              const int64_t qs = q_cu_wkv[s];
              const int64_t ql = static_cast<int64_t>(q_cu_wkv[s + 1]) - qs;
              const int64_t tl = std::min(ql, rw_wkv);
              const int64_t off = qs + ql - tl;
              e_parts.push_back(embeddings.narrow(0, off, tl));
              p_parts.push_back(context_positions.narrow(0, off, tl));
              s_parts.push_back(context_cache_slots.narrow(0, off, tl));
            }
            wkv_emb = torch::cat(e_parts, 0).contiguous();
            wkv_pos = torch::cat(p_parts, 0).contiguous();
            wkv_slots = torch::cat(s_parts, 0).contiguous();
          }
        }
      }
#endif
    }
    if (do_async_pf_wkv) {
      deferred_wkv_emb = std::move(wkv_emb);
      deferred_wkv_pos = std::move(wkv_pos);
      deferred_wkv_slots = std::move(wkv_slots);
    } else {
      timer.reset();
      KvPushFailureIds failures =
          write_context_kv(processed_target_input,
                           wkv_emb,
                           wkv_pos,
                           wkv_slots);
      output.failed_request_ids.insert(
          output.failed_request_ids.end(),
          std::make_move_iterator(failures.failed_request_ids.begin()),
          std::make_move_iterator(failures.failed_request_ids.end()));
      output.unsafe_request_ids.insert(
          output.unsafe_request_ids.end(),
          std::make_move_iterator(failures.unsafe_request_ids.begin()),
          std::make_move_iterator(failures.unsafe_request_ids.end()));
      if (vlm_prof) compute_stream_->synchronize();
      prof_wkv_ms = vlm_prof ? timer.elapsed_milliseconds() : 0.0;
      COUNTER_ADD(speculative_execution_latency_seconds_draft,
                  timer.elapsed_seconds());
    }
  }
  if (vlm_prof) {
    LOG_FIRST_N(INFO, 60) << "VLM_PROF_PREFILL toks=" << input.token_ids.numel()
                          << " cache_only=" << cache_only
                          << " tgt_ms=" << prof_tgt_ms
                          << " wkv_ms=" << prof_wkv_ms
                          << " total_ms=" << prof_total_t.elapsed_milliseconds();
  }

  // Embedding ids are recycled across requests when the scheduler does not
  // attach request ids. Clear the old tail at every new prefill, including
  // paths without selected_token_idxes (for example prefix-cache/chunked
  // bootstrap requests), so verify cannot inherit a previous request's
  // accepted embedding or position offset.
  embedding_cache_->clear(input.input_params.embedding.embedding_ids);
  if (input.sampling_params.selected_token_idxes.defined()) {
    torch::Tensor emb_selected = input.sampling_params.selected_token_idxes;
    if (embeddings.defined() && processed_target_input.positions_host.defined()) {
      const int64_t total_pos =
          processed_target_input.positions_host.dim() == 2 &&
                  processed_target_input.positions_host.size(0) == 3
              ? processed_target_input.positions_host.size(1)
              : processed_target_input.positions_host.numel();
      if (is_compact_multi_seq_tail) {
        // Map global prefill token indices into the packed multi-seq SWA tail
        // layout [tail(s0), ..., tail(s_{n-1})] where each seq keeps its last
        // min(q_len[s], compact_rw) rows.
        const auto& ip_wkv = processed_target_input.input_params;
        const int32_t n_seq_wkv = ip_wkv.meta.num_sequences;
        const auto& q_cu_wkv = ip_wkv.attention.host.q_seq_lens;
        torch::Tensor sel_cpu =
            emb_selected.to(torch::kCPU, torch::kLong).contiguous();
        const int64_t n_sel = sel_cpu.numel();
        const int64_t* sel_ptr = sel_cpu.const_data_ptr<int64_t>();
        std::vector<int64_t> mapped(static_cast<size_t>(n_sel));
        for (int64_t i = 0; i < n_sel; ++i) {
          const int64_t orig_idx = sel_ptr[i];
          int64_t compact_off = 0;
          int64_t found = -1;
          for (int32_t s = 0; s < n_seq_wkv; ++s) {
            const int64_t qs = q_cu_wkv[s];
            const int64_t qe = q_cu_wkv[s + 1];
            const int64_t tl = std::min(qe - qs, compact_rw);
            if (orig_idx >= qs && orig_idx < qe) {
              const int64_t tail_start = qe - tl;
              CHECK_GE(orig_idx, tail_start)
                  << "Selected prefill token idx " << orig_idx
                  << " lies outside compact SWA tail [" << tail_start << ", "
                  << qe << ") for seq " << s;
              found = compact_off + (orig_idx - tail_start);
              break;
            }
            compact_off += tl;
          }
          CHECK_GE(found, 0)
              << "Selected prefill token idx " << orig_idx
              << " out of range [0, " << total_pos << ")";
          CHECK_LT(found, embeddings.size(0))
              << "Mapped compact prefill idx " << found
              << " out of range [0, " << embeddings.size(0) << ")";
          mapped[static_cast<size_t>(i)] = found;
        }
        emb_selected =
            torch::tensor(mapped,
                          torch::TensorOptions()
                              .dtype(torch::kLong)
                              .device(torch::kCPU))
                .to(embeddings.device());
      } else if (embeddings.size(0) > 0 && embeddings.size(0) < total_pos) {
        const int64_t tail_off = total_pos - embeddings.size(0);
        emb_selected = emb_selected - tail_off;
      }
    }
    embedding_cache_->write_prefill_target_context(
        input.input_params.embedding.embedding_ids,
        input.input_params.embedding.request_ids,
        output.sample_output.next_tokens,
        embeddings,
        emb_selected);
    if (!options_.enable_disagg_pd() && !input.sampling_params.is_embeddings) {
      // Non-PD serving does not consume mtp_bootstrap_embeddings; skip dead
      // index_select + GPU->CPU float32 copy + 100-400KB SHM serialization!
      clear_all_output_embeddings(output);
    } else {
      // PD handoff: the decode instance requires get_mtp_bootstrap_embedding()
      // defined before it accepts the request (disagg_pd_scheduler). Compress the
      // full prefill hidden to one row per sequence, as
      // write_prefill_target_context stores it.
      torch::Tensor bootstrap_embeddings = embeddings;
      if (bootstrap_embeddings.size(0) !=
          static_cast<int64_t>(
              input.input_params.embedding.embedding_ids.size())) {
        torch::Tensor bootstrap_idxes =
            emb_selected.to(
                torch::dtype(torch::kLong).device(bootstrap_embeddings.device()));
        bootstrap_embeddings =
            bootstrap_embeddings.index_select(/*dim=*/0, bootstrap_idxes);
      }
      output.sample_output.embeddings = bootstrap_embeddings.detach();
      clear_selected_embeddings(output);
    }
  } else {
    clear_all_output_embeddings(output);
  }

  if (do_async_pf_wkv && deferred_wkv_emb.defined()) {
    // Target Prefill + write_prefill_target_context already synced compute_stream_.
    // Move tiny sample_output tensors to CPU now so Master/SHM never touches GPU,
    // release prior step's retained tensors, then enqueue write_context_kv
    // asynchronously on compute_stream_ (FIFO-ordered before next step!).
    auto move_to_cpu = [](torch::Tensor& t) {
      if (t.defined() && !t.device().is_cpu()) {
        t = t.to(torch::kCPU);
      }
    };
    move_to_cpu(output.sample_output.next_tokens);
    move_to_cpu(output.sample_output.probs);
    move_to_cpu(output.sample_output.logprobs);
    move_to_cpu(output.sample_output.top_logprobs);
    move_to_cpu(output.sample_output.top_tokens);
    output.logits = torch::Tensor();
    consumed_context_tensors_.clear();
    output.retained_inputs.clear();
    KvPushFailureIds failures =
        write_context_kv(processed_target_input,
                         deferred_wkv_emb,
                         deferred_wkv_pos,
                         deferred_wkv_slots);
    output.failed_request_ids.insert(
        output.failed_request_ids.end(),
        std::make_move_iterator(failures.failed_request_ids.begin()),
        std::make_move_iterator(failures.failed_request_ids.end()));
    output.unsafe_request_ids.insert(
        output.unsafe_request_ids.end(),
        std::make_move_iterator(failures.unsafe_request_ids.begin()),
        std::make_move_iterator(failures.unsafe_request_ids.end()));
    consumed_context_tensors_.reserve(4);
    consumed_context_tensors_.emplace_back(std::move(deferred_wkv_emb));
    consumed_context_tensors_.emplace_back(std::move(deferred_wkv_pos));
    consumed_context_tensors_.emplace_back(std::move(deferred_wkv_slots));
    LOG_FIRST_N(INFO, 4) << "V41_MK_PREFILL_ASYNC_WKV_ACTIVE rows="
                         << consumed_context_tensors_[0].size(0);
  } else {
#if defined(USE_MUSA)
    // write_context_kv synchronizes before the bootstrap/tail operations above.
    // Those later operations are also part of the prefill completion contract:
    // the next prepare stream and the RPC host-copy must not see partial tails.
    if (enable_schedule_overlap()) {
      output.ready_event = compute_stream_->record_event_or_sync();
    } else {
      CHECK_EQ(compute_stream_->synchronize(), 0)
          << "failed to finalize DSpark prefill outputs";
      output.retained_inputs.clear();
    }
#endif
    consumed_context_tensors_.clear();
  }
  if (!enable_schedule_overlap() && !driver_ && !dp_driver_) {
    if (output.failed_request_ids.empty()) {
      return std::nullopt;
    }
    return make_failed_output(std::move(output.failed_request_ids),
                              std::move(output.unsafe_request_ids));
  }
  return output;
}

void DFlashWorkerImpl::retire_async_output() {
  if (idle_decode_output_.ready_event != nullptr) {
    CHECK(idle_decode_output_.ready_event->synchronize());
  }
  if (pending_context_.has_value()) {
    CHECK(pending_context_->context_ready->synchronize());
  }
  if (!consumed_context_tensors_.empty()) {
    compute_stream_->synchronize();
  }
}

std::vector<int64_t> DFlashWorkerImpl::build_batch_to_pending_row_mapping(
    const ForwardInput& input) const {
  if (!pending_context_.has_value()) {
    return {};
  }
  const ForwardInput& previous = pending_context_->identity;
  const auto& previous_requests = previous.input_params.embedding.request_ids;
  const auto& current_requests = input.input_params.embedding.request_ids;
  const auto& previous_embeddings =
      previous.input_params.embedding.embedding_ids;
  const auto& current_embeddings = input.input_params.embedding.embedding_ids;
  const bool use_sequence_ids = !previous.sample_sequence_ids.empty() ||
                                !input.sample_sequence_ids.empty();
  if (use_sequence_ids &&
      (previous.sample_sequence_ids.size() != previous_requests.size() ||
       input.sample_sequence_ids.size() != current_requests.size())) {
    return {};
  }
  std::unordered_map<std::string, int64_t> previous_rows;
  previous_rows.reserve(previous_requests.size());
  for (size_t row = 0; row < previous_requests.size(); ++row) {
    const std::string& identity = use_sequence_ids
                                      ? previous.sample_sequence_ids[row]
                                      : previous_requests[row];
    if (!previous_rows.emplace(identity, static_cast<int64_t>(row)).second) {
      return {};
    }
  }
  std::vector<int64_t> rows;
  rows.reserve(current_requests.size());
  for (size_t row = 0; row < current_requests.size(); ++row) {
    const std::string& identity = use_sequence_ids
                                      ? input.sample_sequence_ids[row]
                                      : current_requests[row];
    const auto found = previous_rows.find(identity);
    if (found == previous_rows.end()) {
      return {};
    }
    const size_t previous_row = static_cast<size_t>(found->second);
    if (previous_requests[previous_row] != current_requests[row] ||
        previous_embeddings[previous_row] != current_embeddings[row]) {
      return {};
    }
    rows.emplace_back(found->second);
  }
  return rows;
}

void DFlashWorkerImpl::commit_pending_context() {
  if (!pending_context_.has_value()) {
    return;
  }
  CHECK(pending_context_->d2h_ready->synchronize())
      << "Failed to synchronize DFlash accepted tokens";
  c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
  const int32_t pending_num_spec =
      pending_context_->accepted_host.dim() >= 2 &&
              pending_context_->accepted_host.size(1) > 1
          ? static_cast<int32_t>(pending_context_->accepted_host.size(1)) - 1
          : options_.num_speculative_tokens();
  embedding_cache_->write_target_context(
      pending_context_->identity.input_params.embedding.embedding_ids,
      pending_context_->identity.input_params.embedding.request_ids,
      pending_context_->accepted_host,
      pending_context_->embeddings,
      pending_num_spec);
  consumed_context_tensors_.reserve(consumed_context_tensors_.size() + 3);
  consumed_context_tensors_.emplace_back(pending_context_->accepted_device);
  consumed_context_tensors_.emplace_back(pending_context_->embeddings);
  consumed_context_tensors_.emplace_back(pending_context_->base_positions);
  pending_context_.reset();
}

void DFlashWorkerImpl::prepare_validate_output_async(
    const ForwardInput& input) {
  c10::StreamGuard prepare_guard = prepare_stream_->set_stream_guard();
  // The async accepted-context path consumes base_positions as one
  // plain-RoPE position per sequence (kv_len - 1) to locate draft cache
  // slots. MRoPE targets carry [3, B] axis coordinates instead, whose
  // axis-0 row includes a request-specific delta and must not be used as
  // the logical position. Rebuild from kv_seq_lens, mirroring the
  // synchronous path's normalize_draft_decode_positions; the shared target
  // input keeps its MRoPE coordinates for verification. The rebuilt values
  // are written element-wise straight into the final kLong pinned buffer
  // (data_ptr<int64_t>), keeping this step at one pinned allocation + one
  // H2D copy as before the fix.
  const int32_t num_sequences = input.input_params.meta.num_sequences;
  const bool is_mrope_positions = dflash_detail::is_mrope_context_positions(
      input.positions_host, num_sequences);
  torch::Tensor host_base_positions =
      torch::empty({static_cast<int64_t>(num_sequences)},
                   torch::TensorOptions()
                       .dtype(torch::kLong)
                       .device(torch::kCPU)
                       .pinned_memory(true));
  if (is_mrope_positions) {
    const std::vector<int32_t> base_positions =
        rebuild_decode_base_positions(input.input_params);
    CHECK_EQ(static_cast<int64_t>(base_positions.size()),
             host_base_positions.numel());
    int64_t* base_positions_data = host_base_positions.data_ptr<int64_t>();
    for (size_t seq = 0; seq < base_positions.size(); ++seq) {
      base_positions_data[seq] = static_cast<int64_t>(base_positions[seq]);
    }
  } else {
    host_base_positions.copy_(input.positions_host);
  }
  prepared_base_positions_ = host_base_positions.to(device_, true);
  std::optional<ModelInputParams> expanded_draft_params;
  if (draft_replicated_block_pages() > 1) {
    expanded_draft_params.emplace(input.input_params);
    expand_draft_block_tables(*expanded_draft_params);
  }
  const ModelInputParams& params = expanded_draft_params.has_value()
                                       ? *expanded_draft_params
                                       : input.input_params;
  prepared_context_block_table_ = dflash_async::prepare_draft_cache_block_table(
      params.attention.device.block_tables,
      params.multi_block_tables,
      params.meta.num_sequences,
      device_);
  prepared_context_ready_ = prepare_stream_->record_event();
  CHECK(prepared_context_ready_ != nullptr);
}

void DFlashWorkerImpl::finalize_validate_output_async(
    const ForwardInput& input,
    const SampleOutput& output,
    ForwardOutput& target_output) {
  CHECK(!pending_context_.has_value());
  CHECK(prepared_context_ready_ != nullptr);
  c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
  CHECK(compute_stream_->wait_event(prepared_context_ready_));
  std::vector<torch::Tensor> tree_commit_retained;
  if (output.tree_branch_b_wins.defined() &&
      output.tree_branch_b_wins.numel() ==
          input.input_params.meta.num_sequences &&
      output.tree_branch_b_wins.scalar_type() == torch::kInt64) {
    impl_->commit_tree_branch_b_async(
        input.input_params.embedding.request_ids,
        output.tree_branch_b_wins,
        &tree_commit_retained);
    tree_commit_retained.emplace_back(output.tree_branch_b_wins);
  }
  PendingContext pending;
  pending.identity = input;
  pending.accepted_device = output.next_tokens;
  pending.embeddings = output.embeddings;
  pending.base_positions = std::move(prepared_base_positions_);
  pending.accepted_host = torch::empty(
      output.next_tokens.sizes(),
      output.next_tokens.options().device(torch::kCPU).pinned_memory(true));
  pending.accepted_host.copy_(pending.accepted_device, true);
  pending.d2h_ready = compute_stream_->record_event();
  CHECK(pending.d2h_ready != nullptr);
  dflash_async::ContextKvInputs context =
      dflash_async::prepare_context_kv(pending.accepted_device,
                                       pending.base_positions,
                                       prepared_context_block_table_,
                                       options_.block_size());
#if defined(USE_MLU) || defined(USE_MUSA)
  ModelInputParams draft_input_params = input.input_params;
  draft_input_params.parallel.layer_synchronizer.reset();
  const ModelInputParams& context_input_params = draft_input_params;
#else
  const ModelInputParams& context_input_params = input.input_params;
#endif
  ModelOutput written = draft_impl_->write_context_kv(
      output.embeddings.reshape({output.next_tokens.numel(), -1}),
      context.positions,
      context.slots,
      context_input_params);
  CHECK(written.hidden_states.defined());
  pending.context_ready = compute_stream_->record_event();
  CHECK(pending.context_ready != nullptr);

  if (!input.json_object_states.empty()) {
    // Replay only after the asynchronous accepted-token copy is visible on
    // host. The context KV write can finish independently through
    // context_ready.
    CHECK(pending.d2h_ready->synchronize());
    verify_json_accepted_tokens(
        input,
        pending.accepted_host.to(torch::kInt64).contiguous(),
        target_output);
  }

  auto retained = std::make_shared<ForwardInput>(input);
  retained->retained_device_tensors.reserve(
      retained->retained_device_tensors.size() + 6 +
      consumed_context_tensors_.size() + tree_commit_retained.size());
  for (auto& t : tree_commit_retained) {
    retained->retained_device_tensors.emplace_back(std::move(t));
  }
  retained->retained_device_tensors.emplace_back(
      std::move(prepared_context_block_table_.blocks));
  retained->retained_device_tensors.emplace_back(pending.accepted_device);
  retained->retained_device_tensors.emplace_back(pending.embeddings);
  retained->retained_device_tensors.emplace_back(pending.base_positions);
  retained->retained_device_tensors.emplace_back(std::move(context.positions));
  retained->retained_device_tensors.emplace_back(std::move(context.slots));
  retained->retained_device_tensors.insert(
      retained->retained_device_tensors.end(),
      std::make_move_iterator(consumed_context_tensors_.begin()),
      std::make_move_iterator(consumed_context_tensors_.end()));
  consumed_context_tensors_.clear();
  target_output.retained_inputs.emplace_back(std::move(retained));
  target_output.sample_output = output;
  target_output.sample_output.next_tokens = pending.accepted_host;
  target_output.sample_output.embeddings = torch::Tensor();
  target_output.ready_event = pending.context_ready;
  target_output.requires_host_retirement = true;
  target_output.defer_block_speculative_metrics = true;
  pending_context_ = std::move(pending);
  prepared_context_ready_.reset();
  VLOG(10) << "DFlash step-local output submitted: batch_id="
           << input.input_params.meta.batch_id
           << ", sequences=" << input.input_params.meta.num_sequences;
}

std::optional<ForwardOutput> DFlashWorkerImpl::step_decode(
    const ForwardInput& raw_input) {
  ForwardInput input = raw_input;
  ForwardInput validate_input;
  const bool can_prelaunch = can_prelaunch_draft_for_this_step(input);
  std::vector<int64_t> pending_rows;
  if (can_prelaunch) {
    pending_rows = build_batch_to_pending_row_mapping(input);
  }
  DraftBlock draft_block;
  if (!pending_rows.empty()) {
    draft_block = run_decode_draft_from_pending(input, pending_rows);
    VLOG(1) << "DFlash draft prelaunch submitted: batch_id="
            << input.input_params.meta.batch_id
            << ", sequences=" << pending_rows.size();
    commit_pending_context();
    prepare_decode_input(input);
    prepare_validate_inputs(input, validate_input);
  } else {
    commit_pending_context();
    prepare_decode_input(input);
    draft_block = run_decode_draft(input, validate_input);
  }
  if (can_prelaunch) {
    prepare_target_metadata(validate_input);
  }
  const bool async_output = async_output_enabled_ &&
                            !input.input_params.meta.is_graph_warmup &&
                            input.transfer_kv_infos.empty();
  auto output = run_validate(input, draft_block, validate_input, async_output);
  if (!async_output) {
    consumed_context_tensors_.clear();
  }
  return output;
}

void DFlashWorkerImpl::prepare_target_metadata(ForwardInput& validate_input) {
  ForwardInput prepared;
  impl_->prepare_work_before_execute_on_stream(
      validate_input, prepared, *prepare_stream_, false, false, false);
  c10::StreamGuard prepare_guard = prepare_stream_->set_stream_guard();
  prepared.input_params.attn_metadata =
      std::make_shared<layer::AttentionMetadata>(
          layer::AttentionMetadataBuilder::build(
              prepared.input_params,
              impl_->context_.get_model_args().enable_mla(),
              std::nullopt,
              device_.unwrap()));
  speculative_worker::record_metadata_ready_event(*prepare_stream_, prepared);
  validate_input = std::move(prepared);
}

bool DFlashWorkerImpl::can_prepare_without_compute_stream_wait(
    const ForwardInput& input) const {
  return can_prelaunch_draft_for_this_step(input);
}

bool DFlashWorkerImpl::can_prelaunch_draft_for_this_step(
    const ForwardInput& input) const {
  if (!draft_prelaunch_enabled_for_init_ ||
      !can_prepare_device_draft_inputs(input)) {
    return false;
  }
  const auto rows = specBuilder::make_decode_row_context(input);
  const int32_t max_query_tokens_with_pending_acceptance =
      2 * (options_.num_speculative_tokens() + 1);
  return specBuilder::has_decode_lookahead_capacity(
      rows,
      max_query_tokens_with_pending_acceptance,
      options_.block_size(),
      draft_impl_->context_.get_model_args().max_position_embeddings());
}

bool DFlashWorkerImpl::can_prepare_device_draft_inputs(
    const ForwardInput& input) const {
  const auto& sampling = input.sampling_params;
  if (options_.speculative_algorithm() == "DFlash" &&
      (sampling.unique_token_ids.defined() ||
       sampling.frequency_penalties.defined() ||
       sampling.presence_penalties.defined() ||
       sampling.repetition_penalties.defined())) {
    return false;
  }
  if (!proposal_xfia_enabled_ || input.input_params.meta.is_graph_warmup ||
      !input.input_params.meta.batch_forward_type.is_decode() ||
      input.input_params.meta.num_sequences <= 0 ||
      !input.input_params.multi_block_tables.empty() ||
      input.input_params.meta.requires_host_restore ||
      !input.input_params.block_copy.swap_blocks.empty() ||
      (input.input_params.block_copy.src_block_indices.defined() &&
       input.input_params.block_copy.src_block_indices.numel() > 0) ||
      !input.transfer_kv_infos.empty() ||
      input.input_params.embedding.mtp_bootstrap_embeddings.defined() ||
      input.input_params.embedding.embedding_ids.empty() ||
      input.input_params.embedding.request_ids.size() !=
          input.input_params.embedding.embedding_ids.size()) {
    return false;
  }
  const auto rows = specBuilder::make_decode_row_context(input);
  return !rows.model_managed_multiblock &&
         specBuilder::has_decode_lookahead_capacity(
             rows,
             options_.num_speculative_tokens() + 1,
             options_.block_size(),
             draft_impl_->context_.get_model_args().max_position_embeddings());
}

std::pair<ForwardInput, torch::Tensor>
DFlashWorkerImpl::prepare_pending_draft_query(
    const ForwardInput& input,
    const std::vector<int64_t>& rows) {
  ForwardInput query;
  prepare_query_inputs(input, query);
  query.input_params.use_dflash_proposal_attention = true;
  ForwardInput prepared;
  draft_impl_->prepare_work_before_execute_on_stream(
      query, prepared, *prepare_stream_, true, false);
  torch::Tensor row_indices;
  torch::Tensor host_row_indices;
  {
    c10::StreamGuard prepare_guard = prepare_stream_->set_stream_guard();
    host_row_indices = torch::empty(
        {static_cast<int64_t>(rows.size())},
        torch::TensorOptions().dtype(torch::kLong).pinned_memory(true));
    std::copy(rows.begin(), rows.end(), host_row_indices.data_ptr<int64_t>());
    row_indices = host_row_indices.to(device_, torch::kLong, true);
    prepared.metadata_ready_event = prepare_stream_->record_event();
  }
  CHECK(prepared.metadata_ready_event != nullptr);
  c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
  CHECK(compute_stream_->wait_event(prepared.metadata_ready_event));
  torch::Tensor accepted =
      pending_context_->accepted_device.index_select(0, row_indices);
  torch::Tensor base_positions =
      pending_context_->base_positions.index_select(0, row_indices);
  dflash_async::NextDraftInputs next = dflash_async::prepare_next_draft(
      accepted,
      base_positions,
      prepared.input_params.attention.device.block_tables,
      mask_token_id_,
      options_.block_size());
  prepared.token_ids.copy_(next.query_tokens);
  prepared.positions.copy_(next.query_positions);
  prepared.input_params.attention.device.new_cache_slots.copy_(
      next.query_slots);
  prepared.input_params.attention.device.kv_seq_lens.copy_(next.kv_lengths);
  prepared.input_params.attn_metadata.reset();
  prepared.metadata_ready_event.reset();
  prepared.device_tensors_ready = true;
  prepared.retained_device_tensors.reserve(
      prepared.retained_device_tensors.size() + 6);
  prepared.retained_device_tensors.insert(
      prepared.retained_device_tensors.end(),
      {row_indices,
       host_row_indices,
       accepted,
       base_positions,
       pending_context_->accepted_device,
       pending_context_->base_positions});
  return {std::move(prepared), std::move(next.anchor_tokens)};
}

void DFlashWorkerImpl::prepare_decode_input(ForwardInput& input) {
  CHECK(embedding_cache_ != nullptr)
      << "DFlash embedding cache is not allocated";

  const auto& embedding = input.input_params.embedding;
  if (embedding.mtp_bootstrap_embeddings.defined()) {
    CHECK(input.token_ids_host.defined())
        << "DFlash bootstrap requires host token ids";
    CHECK(input.token_ids_host.device().is_cpu())
        << "DFlash bootstrap host token ids must be on CPU";
    CHECK_EQ(input.token_ids_host.scalar_type(), torch::kInt)
        << "DFlash bootstrap host token ids must be int32";

    torch::Tensor bootstrap_embeddings =
        safe_to(embedding.mtp_bootstrap_embeddings,
                torch::dtype(dtype_).device(device_));
    CHECK_EQ(bootstrap_embeddings.size(0),
             static_cast<int64_t>(embedding.mtp_bootstrap_row_idxes.size()))
        << "DFlash bootstrap row count mismatch";

    Slice<int32_t> token_ids = {
        input.token_ids_host.data_ptr<int32_t>(),
        static_cast<size_t>(input.token_ids_host.numel())};
    for (int32_t i = 0;
         i < static_cast<int32_t>(embedding.mtp_bootstrap_row_idxes.size());
         ++i) {
      const int32_t row_idx = embedding.mtp_bootstrap_row_idxes[i];
      CHECK_GE(row_idx, 0) << "DFlash bootstrap row index should be valid";
      CHECK_LT(row_idx, static_cast<int32_t>(embedding.embedding_ids.size()))
          << "DFlash bootstrap row index exceeds embedding ids";
      CHECK_LT(row_idx, static_cast<int32_t>(embedding.request_ids.size()))
          << "DFlash bootstrap row index exceeds request ids";
      CHECK_LT(static_cast<int64_t>(row_idx), input.token_ids_host.numel())
          << "DFlash bootstrap row index exceeds token ids";
      embedding_cache_->write_mtp_bootstrap_context(
          embedding.embedding_ids[row_idx],
          embedding.request_ids[row_idx],
          token_ids[row_idx],
          bootstrap_embeddings[i]);
    }
  }

  std::vector<EmbeddingCache::DecodeState> last_states =
      embedding_cache_->read_decode_states(
          input.input_params.embedding.embedding_ids,
          input.input_params.embedding.request_ids);
  CHECK_EQ(last_states.size(),
           input.input_params.embedding.embedding_ids.size())
      << "DFlash decode target state count mismatch";

  update_decode_step_input(input, last_states);
}

DFlashWorkerImpl::DraftBlock DFlashWorkerImpl::run_decode_draft(
    const ForwardInput& input,
    ForwardInput& validate_input) {
  Timer timer;
  ForwardInput query_input;
  prepare_query_inputs(input, query_input);
  query_input.input_params.use_dflash_proposal_attention =
      proposal_attention_enabled_ && !input.input_params.meta.is_graph_warmup;
  DraftBlock draft_block =
      execute_greedy_draft_query(std::move(query_input), false);
  // Overlap validate input preparation with the async draft forward: the draft
  // launch above returns immediately, so building validate_input here (it only
  // reads the original input; draft tokens are injected later in
  // fill_validate_input_from_draft_outputs) runs on the host while the draft
  // computes on device, instead of delaying the draft launch.
  prepare_validate_inputs(input, validate_input);
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              timer.elapsed_seconds());
  return draft_block;
}

DFlashWorkerImpl::DraftBlock DFlashWorkerImpl::run_decode_draft_from_pending(
    const ForwardInput& input,
    const std::vector<int64_t>& rows) {
  Timer timer;
  auto [prepared, anchor_tokens] = prepare_pending_draft_query(input, rows);
  DraftBlock draft_block =
      execute_greedy_draft_query(std::move(prepared), true);
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              timer.elapsed_seconds());
  return draft_block;
}

DFlashWorkerImpl::DraftBlock DFlashWorkerImpl::execute_greedy_draft_query(
    ForwardInput query,
    bool prepared) {
  ForwardInput processed_input;
  if (prepared) {
    processed_input = std::move(query);
  } else {
    draft_impl_->prepare_work_before_execute_on_stream(
        query, processed_input, *prepare_stream_);
  }
  ModelSamplingInput sampling;
  sampling.parameters = processed_input.sampling_params;
  processed_input.input_params.sampling = std::move(sampling);
  ForwardOutput draft_output =
      draft_impl_
          ->execute_no_sync_on_stream(processed_input, *compute_stream_, false)
          .value();
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  torch::Tensor tokens;
  if (draft_output.draft_proposal.has_value()) {
    tokens = draft_output.draft_proposal->token_ids();
    CHECK_EQ(
        tokens.sizes(),
        torch::IntArrayRef({processed_input.input_params.meta.num_sequences,
                            num_speculative_tokens}));
    CHECK(!draft_output.draft_proposal->draft_probs().has_value());
  } else {
    process_draft_sample_output(draft_output.sample_output);
    tokens = draft_output.sample_output.next_tokens;
  }
  // Keep draft tokens consistent across tensor-parallel ranks.
  maybe_broadcast_spec_tokens(tokens);
  // Draft emits the whole block in one forward; reshape the flat outputs into
  // [batch, num_speculative_tokens] instead of splitting into per-step outputs.
  const int32_t num_draft_tokens = static_cast<int32_t>(tokens.numel());
  CHECK_EQ(num_draft_tokens % num_speculative_tokens, 0)
      << "DFlash draft token count mismatch.";
  const int32_t batch_size = num_draft_tokens / num_speculative_tokens;
  DraftBlock draft_block;
  draft_block.proposal =
      DraftProposal(tokens.view({batch_size, num_speculative_tokens}));
  draft_block.retained_inputs = take_retained_inputs(draft_output);
  return draft_block;
}

void DFlashWorkerImpl::fill_validate_input_from_draft_outputs(
    const DraftBlock& draft_block,
    ForwardInput& validate_input,
    Stream& compute_stream,
    int32_t effective_val_tokens) {
  const torch::Tensor& draft_token_ids = draft_block.proposal.token_ids();
  CHECK(draft_token_ids.defined())
      << "DFlash draft token_ids must be defined for validate token fill";
  CHECK_EQ(draft_token_ids.dim(), 2)
      << "DFlash draft token_ids must be [batch, num_speculative_tokens]";
  const int32_t num_speculative_tokens =
      static_cast<int32_t>(draft_token_ids.size(1));
  const int32_t num_val_tokens = effective_val_tokens;
  const int32_t effective_speculative_tokens = effective_val_tokens - 1;
  CHECK_GE(effective_speculative_tokens, 0);
  CHECK_LE(effective_speculative_tokens, num_speculative_tokens);
  CHECK(validate_input.token_ids.defined())
      << "DFlash validate token_ids must be prepared before draft token fill";
  CHECK_EQ(validate_input.token_ids.dim(), 1)
      << "DFlash validate token_ids must be flat";
  CHECK_EQ(validate_input.token_ids.numel() % num_val_tokens, 0)
      << "DFlash validate token_ids size must be divisible by validation width";

  const int64_t total_num_val_tokens = validate_input.token_ids.numel();
  const int64_t num_sequences = total_num_val_tokens / num_val_tokens;
  const torch::TensorOptions token_options = validate_input.token_ids.options();
  c10::StreamGuard stream_guard = compute_stream.set_stream_guard();
  // W6S_SINGLE_STREAM_FILL_DENSE
  if (validate_input.metadata_ready_event != nullptr) {
    wait_metadata_ready_event(validate_input, compute_stream);
  }
  torch::Tensor validate_token_rows =
      validate_input.token_ids.view({num_sequences, num_val_tokens});

  validate_input.device_tensors_ready = false;
  if (effective_speculative_tokens == 0) {
    // Controller pruned every seq's speculation down to zero; nothing to fill
    // beyond the anchor column that already holds the real token.
    validate_input.device_tensors_ready = true;
    // still need to publish the compute-stream write below.
  } else {
    using ISlice = torch::indexing::Slice;
    torch::Tensor draft_slice =
        draft_token_ids
            .index({ISlice(),
                    ISlice(/*start=*/0, /*end=*/effective_speculative_tokens)})
            .contiguous();
    torch::Tensor draft_tokens =
        safe_to(draft_slice, token_options, /*non_blocking=*/true);
    validate_token_rows.index({ISlice(), ISlice(1, num_val_tokens)})
        .copy_(draft_tokens, /*non_blocking=*/true);
    validate_input.device_tensors_ready = true;
  }
  // Publish this compute-stream write so the target's prepare stage (which
  // consumes validate_input.token_ids under ACL-graph double buffering) waits
  // for the copy to complete before staging into the graph's persistent
  // buffer. Without this, prepare could read stale/placeholder token ids.
  if (!w6s_single_stream_spec()) {
    record_metadata_ready_event(compute_stream, validate_input);
  }
}

void DFlashWorkerImpl::fill_validate_input_from_draft_outputs_varlen(
    const DraftBlock& draft_block,
    ForwardInput& validate_input,
    Stream& compute_stream,
    const std::vector<int32_t>& per_seq_val_tokens) {
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  const int64_t num_sequences = static_cast<int64_t>(per_seq_val_tokens.size());
  const torch::Tensor& draft_token_ids = draft_block.proposal.token_ids();
  CHECK(draft_token_ids.defined())
      << "DFlash draft token_ids must be defined for varlen validate fill";
  CHECK_EQ(draft_token_ids.dim(), 2);
  CHECK_EQ(draft_token_ids.size(0), num_sequences);
  CHECK_EQ(draft_token_ids.size(1), num_speculative_tokens);
  CHECK(validate_input.token_ids.defined());
  CHECK_EQ(validate_input.token_ids.dim(), 1);

  const torch::TensorOptions token_options = validate_input.token_ids.options();
  c10::StreamGuard stream_guard = compute_stream.set_stream_guard();
  wait_metadata_ready_event(validate_input, compute_stream);

  validate_input.device_tensors_ready = false;

  // Compute destination offsets: seq i's draft tokens go at
  // [cu_offset[i] + 1, cu_offset[i] + per_seq_val_tokens[i]).
  std::vector<int64_t> dst_idx_vec;
  std::vector<int64_t> src_idx_vec;
  // Upper bound: each seq contributes at most num_speculative_tokens draft
  // rows (seq_val_tokens - 1 <= num_speculative_tokens).
  const size_t max_draft_rows =
      static_cast<size_t>(num_sequences) * num_speculative_tokens;
  dst_idx_vec.reserve(max_draft_rows);
  src_idx_vec.reserve(max_draft_rows);
  int64_t cu_offset = 0;
  for (int64_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    const int32_t seq_val_tokens =
        per_seq_val_tokens[static_cast<size_t>(seq_id)];
    for (int32_t j = 0; j < seq_val_tokens - 1; ++j) {
      dst_idx_vec.push_back(cu_offset + 1 + j);
      src_idx_vec.push_back(seq_id * num_speculative_tokens + j);
    }
    cu_offset += seq_val_tokens;
  }

  if (!dst_idx_vec.empty()) {
    const torch::TensorOptions long_dev_opts =
        torch::TensorOptions()
            .dtype(torch::kLong)
            .device(validate_input.token_ids.device());
    torch::Tensor dst_idx = safe_to(
        torch::tensor(dst_idx_vec, torch::TensorOptions().dtype(torch::kLong)),
        long_dev_opts,
        /*non_blocking=*/true);
    torch::Tensor src_idx = safe_to(
        torch::tensor(src_idx_vec, torch::TensorOptions().dtype(torch::kLong)),
        long_dev_opts,
        /*non_blocking=*/true);
    // Flatten [B, N] -> [B*N] and gather via src_idx.
    torch::Tensor draft_flat = draft_token_ids.view({-1});
    torch::Tensor draft_selected = draft_flat.index_select(/*dim=*/0, src_idx);
    torch::Tensor draft_tokens =
        safe_to(draft_selected, token_options, /*non_blocking=*/true);
    validate_input.token_ids.index_copy_(/*dim=*/0, dst_idx, draft_tokens);
  }
  validate_input.device_tensors_ready = true;
  record_metadata_ready_event(compute_stream, validate_input);
}

std::optional<ForwardOutput> DFlashWorkerImpl::run_validate(
    const ForwardInput& input,
    const DraftBlock& draft_block_in,
    ForwardInput& validate_input,
    bool async_output) {
  c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
  Timer timer;
  // Adaptive-speculative per-seq varlen validate:
  // 1. controller decides per-seq prefix_lengths from confidence/proposal
  //    probs.
  // 2. we rebuild validate_input as a *true varlen* [Σ (prefix_i+1), ...]
  //    batch — target forward runs only Σ (prefix_i+1) tokens, so batches with
  //    even a single high-confidence seq do not force the whole batch to full
  //    N+1 width (the batch-max regression from v1). MTP already scatters
  //    varlen target output back into padded dense before rejection sampling
  //    — we do the same here.
  // 3. rejection sampler is dense-only; scatter varlen target output into
  //    [B, N+1, ...] with -inf at padded positions.
  // 4. apply_pruned_prefix_lengths clips the sampler output at each seq's
  //    prefix_len so the accepted_token_ids beyond prefix_i become -1.
  const int32_t base_spec_tokens = options_.num_speculative_tokens();
  const int32_t num_speculative_tokens =
      (draft_block_in.proposal.token_ids().defined() &&
       draft_block_in.proposal.token_ids().dim() == 2)
          ? static_cast<int32_t>(draft_block_in.proposal.token_ids().size(1))
          : base_spec_tokens;
  const int32_t default_val_tokens = num_speculative_tokens + 1;
  const int32_t batch_size = input.input_params.meta.num_sequences;

  DraftBlock draft_block = draft_block_in;
  // JSON grammar rows need per-sequence, per-position validation states on a
  // uniform (N+1)-wide layout, which the adaptive per-seq varlen pruning does
  // not model (same stance as MTP). Disable pruning for grammar-constrained
  // batches and validate the full block.
  const bool has_json_states = !input.json_object_states.empty();
  torch::Tensor json_draft_tokens_host;
  StreamEventPtr json_draft_tokens_ready;
  if (has_json_states) {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    json_draft_tokens_host =
        stage_draft_tokens_to_pinned_host(draft_block.proposal.token_ids());
    json_draft_tokens_ready = compute_stream_->record_event();
    CHECK(json_draft_tokens_ready != nullptr);
  }
  const bool has_w5_penalty_slots =
      input.sampling_params.penalty_slot_ids.defined();
  std::vector<int32_t> prefix_lengths =
      (has_json_states || has_w5_penalty_slots ||
       num_speculative_tokens != base_spec_tokens)
          ? std::vector<int32_t>()
          : compute_adaptive_prefix_lengths(draft_block, input);
  std::vector<int32_t> per_seq_val_tokens;
  bool did_prune = false;
  int32_t max_val_tokens = default_val_tokens;
  if (!prefix_lengths.empty()) {
    // Pruned outputs are overwritten later, so draft_probs stay untouched.
    per_seq_val_tokens.resize(batch_size);
    max_val_tokens = 0;
    for (int32_t i = 0; i < batch_size; ++i) {
      int32_t p = std::clamp(prefix_lengths[static_cast<size_t>(i)],
                             /*min=*/0,
                             /*max=*/num_speculative_tokens);
      // Per-seq validate width = accepted-draft-count + 1 bonus. When the
      // controller decides prefix=0 (don't speculate this step), the seq
      // still must verify its bonus token, so the minimum is 1 slot — not
      // 2. A previous floor to 2 forced a phantom "draft slot" at position
      // 0 that leaked whatever the sampler emitted there past the intended
      // prefix, showing up as duplicate/garbage tokens in adaptive output.
      const int32_t width = p + 1;
      per_seq_val_tokens[static_cast<size_t>(i)] = width;
      max_val_tokens = std::max(max_val_tokens, width);
      if (width < default_val_tokens) {
        did_prune = true;
      }
    }
  }

  if (did_prune) {
    apply_per_seq_varlen_prune(input, validate_input, per_seq_val_tokens);
    fill_validate_input_from_draft_outputs_varlen(
        draft_block, validate_input, *compute_stream_, per_seq_val_tokens);
  } else {
    fill_validate_input_from_draft_outputs(
        draft_block, validate_input, *compute_stream_, max_val_tokens);
  }
  // Under DP, publish this rank's true validate token count to all DP peers so
  // DpEpPadding computes matching MoE all-to-all pads. Runs on both branches
  // (pruned and dense) and on every DP rank so the collective stays in
  // lockstep. No-op when the DP group spans a single rank.
  int32_t local_total_val_tokens = 0;
  if (did_prune) {
    for (int32_t v : per_seq_val_tokens) {
      local_total_val_tokens += v;
    }
  } else {
    local_total_val_tokens = batch_size * max_val_tokens;
  }
  sync_dp_global_token_nums_after_prune(validate_input.input_params,
                                        local_total_val_tokens);
  if (has_json_states) {
    prepare_json_validation_states(
        input, json_draft_tokens_host, json_draft_tokens_ready, validate_input);
  }
  // Stage host-originating template data before target launch: a nominally
  // asynchronous pageable H2D can otherwise drain target's execution stream.
  CHECK(!async_output || !did_prune)
      << "Asynchronous decode output does not support adaptive pruning";
  if (async_output) {
    prepare_validate_output_async(input);
  }
#if defined(USE_MUSA)
  {
    const auto& sp = input.sampling_params;
    const auto& vsp = validate_input.sampling_params;
    const auto& dtoks = draft_block.proposal.token_ids();
    const auto w_dev = device_.unwrap();
    auto ok_sp_dev = [&](const torch::Tensor& t) -> bool {
      return !t.defined() || t.is_cpu() || t.device() == w_dev;
    };
    const bool w5_pen_table =
        sp.penalty_slot_ids.defined() && ok_sp_dev(sp.penalty_slot_ids) &&
        sp.penalty_slot_ids.numel() >= batch_size &&
        sp.penalty_slot_ids.scalar_type() == torch::kInt32 &&
        ok_sp_dev(sp.frequency_penalties) &&
        ok_sp_dev(sp.presence_penalties) &&
        ok_sp_dev(sp.repetition_penalties) &&
        ok_sp_dev(sp.penalty_init_mask);
    const bool no_penalties =
        !sp.unique_token_ids.defined() && !vsp.unique_token_ids.defined() &&
        !sp.frequency_penalties.defined() && !sp.presence_penalties.defined() &&
        !sp.repetition_penalties.defined();
    const bool can_w4_svg =
        layer::DeepseekV41SampleVerifyGraph::enabled() &&
        !async_output && !did_prune && !has_json_states &&
        !input.input_params.meta.is_graph_warmup &&
        !sp.all_greedy_sample && !vsp.all_greedy_sample &&
        (no_penalties || w5_pen_table) &&
        !sp.logprobs && !sp.return_probs &&
        !sp.logprob_token_ids.defined() &&
        !sp.filter_bitmask.defined() && !sp.filter_mask.defined() &&
        sp.top_k.defined() && sp.all_valid_small_topk &&
        sp.max_top_k >= 1 && sp.max_top_k <= 256 &&
        sp.do_sample.defined() &&
        ok_sp_dev(sp.top_k) && ok_sp_dev(sp.do_sample) &&
        ok_sp_dev(sp.top_p) && ok_sp_dev(sp.temperatures) &&
        !draft_block.proposal.draft_probs().has_value() &&
        !draft_block.sparse_draft_ids.defined() &&
        batch_size >= 1 && batch_size <= 16 &&
        (w5_pen_table ||
         (max_val_tokens == 6 || max_val_tokens == 8 || max_val_tokens == 10)) &&
        dtoks.defined() && dtoks.dim() == 2 &&
        dtoks.size(0) == batch_size && dtoks.size(1) == max_val_tokens - 1 &&
        vsp.selected_token_idxes.defined() && vsp.sample_idxes.defined() &&
        vsp.selected_token_idxes.numel() == batch_size * max_val_tokens &&
        vsp.sample_idxes.numel() == batch_size * max_val_tokens;
    if (sp.penalty_slot_ids.defined() && !can_w4_svg) {
      LOG(FATAL) << "V41_W5D_PENALTY_TABLE_GATE_MISMATCH: Master emitted "
                 << "penalty_slot_ids but Worker declined "
                 << "defer_fast_topk_to_spec_verify (async="
                 << async_output << " prune=" << did_prune
                 << " json=" << has_json_states
                 << " warmup=" << input.input_params.meta.is_graph_warmup
                 << " greedy=" << sp.all_greedy_sample
                 << " return_probs=" << sp.return_probs
                 << " draft_probs="
                 << draft_block.proposal.draft_probs().has_value()
                 << " sparse_draft="
                 << draft_block.sparse_draft_ids.defined()
                 << " bsz=" << batch_size << " q=" << max_val_tokens
                 << " pen_ok=" << w5_pen_table
                 << " all_small=" << sp.all_valid_small_topk
                 << " max_k=" << sp.max_top_k
                 << " svg_en=" << layer::DeepseekV41SampleVerifyGraph::enabled()
                 << ")";
    }
    validate_input.defer_fast_topk_to_spec_verify = can_w4_svg;
    if (!vsp.all_greedy_sample && vsp.selected_token_idxes.defined() &&
        !validate_input.skip_sampling_for_logits_only) {
      validate_input.input_params.meta.skip_greedy_head = true;
    }
  }
#endif
  static const bool vlm_prof_val = (std::getenv("XLLM_VLM_STAGE_PROFILE") != nullptr && std::getenv("XLLM_VLM_STAGE_PROFILE")[0] == '1');
  Timer prof_val_t;
  if (vlm_prof_val) { compute_stream_->synchronize(); prof_val_t.reset(); }
  // W6S_SINGLE_STREAM_RUN_VAL
  ForwardOutput target_output =
      w6s_single_stream_spec()
          ? speculative_worker::run_worker_no_sync(
                *impl_,
                validate_input,
                *compute_stream_,
                *compute_stream_,
                nullptr,
                speculative_worker::WorkerStreamOptions{
                    /*record_input_ready_event=*/false,
                    /*record_output_ready_event=*/false})
                .value()
          : speculative_worker::run_worker_no_sync(
                *impl_, validate_input, *prepare_stream_, *compute_stream_)
                .value();
  if (vlm_prof_val) compute_stream_->synchronize();
  const double prof_val_tgt_ms = vlm_prof_val ? prof_val_t.elapsed_milliseconds() : 0.0;
  if (vlm_prof_val) prof_val_t.reset();
  COUNTER_ADD(speculative_execution_latency_seconds_target,
              timer.elapsed_seconds());
  if (has_json_states) {
    CHECK(target_output.filter_bitmask_applied_to_logits)
        << "DFlash target logits must be filtered by the target sampler for "
           "JSON grammar rows";
  }

  // Scatter varlen target output back to dense [B, max_val_tokens] layout so
  // the rejection sampler (dense API) can consume it. Pad next_tokens with -1
  // (reject marker), not 0: Qwen id 0 is "!", and a padded slot must not
  // surface a real token if any downstream consumer reads it before
  // apply_pruned_prefix_lengths masks trailing positions to -1.
  if (did_prune) {
    adaptive_pruning::scatter_varlen_target_output_to_dense(
        target_output,
        per_seq_val_tokens,
        batch_size,
        max_val_tokens,
        /*next_token_pad_value=*/-1);
  }

  // W8R_SAVE_VAL_POS_FOR_VERIFY
  last_step_val_positions_ = validate_input.positions;
  timer.reset();
  SampleOutput val_output =
      validate(input.sampling_params,
               draft_block,
               target_output,
               max_val_tokens,
               did_prune ? per_seq_val_tokens : std::vector<int32_t>{});
  // Post-process: mask sampler output beyond each seq's prefix_len so seq
  // accepted counts respect the per-seq decision even under batch-max
  // dense rejection sampling.
  if (did_prune) {
    // effective_prefix[i] mirrors the controller's decision (0-based, clamped
    // to [0, num_speculative_tokens]). Since per_seq_val_tokens[i] is exactly
    // prefix_lengths[i] + 1 now (bonus slot only when prefix=0), we could
    // equivalently write per_seq_val_tokens[i] - 1; keeping the raw
    // prefix_lengths read here documents the semantic and stays robust if the
    // width calculation grows another guard later.
    std::vector<int32_t> effective_prefix(batch_size);
    for (int32_t i = 0; i < batch_size; ++i) {
      int32_t p = prefix_lengths[static_cast<size_t>(i)];
      effective_prefix[static_cast<size_t>(i)] =
          std::clamp(p, 0, options_.num_speculative_tokens());
    }
    adaptive_pruning::PrunedPrefixMasks masks =
        adaptive_pruning::build_pruned_prefix_masks(
            effective_prefix,
            max_val_tokens - 1,
            val_output.next_tokens.device());
    // Sync logprob/top-logprob at each seq's cut position with the target's
    // resampled token (paper Section 3.2: cut-position token switches from
    // the rejected draft to a target resample; its logprob has to switch
    // too). Skipping this leaves logprobs pointing at the draft token when
    // logprobs=true in the sampling request.
    adaptive_pruning::sync_pruned_boundary_outputs(
        val_output, target_output, batch_size, max_val_tokens, masks);
    adaptive_pruning::apply_pruned_prefix_lengths(
        val_output,
        target_output.sample_output.next_tokens,
        max_val_tokens - 1,
        masks);
  }
  COUNTER_ADD(speculative_execution_latency_seconds_validation,
              timer.elapsed_seconds());

  // target forward and validate()'s reads share compute_stream_, so they
  // serialize without a cross-stream wait; the sync below only makes the
  // accepted tokens host-visible for the D2H copy and context-cache write.
  maybe_broadcast_spec_tokens(val_output.next_tokens);
#if defined(USE_MUSA)
  if (last_step_penalty_slots_dev_.defined() && penalty_table_.defined() &&
      val_output.next_tokens.defined() && !val_output.next_tokens.is_cpu() &&
      val_output.next_tokens.dim() == 2 &&
      val_output.next_tokens.size(0) == batch_size &&
      val_output.next_tokens.scalar_type() == torch::kInt64) {
    c10::StreamGuard sg = compute_stream_->set_stream_guard();
    const int64_t world_pen =
        (parallel_args_.tp_group_ != nullptr &&
         parallel_args_.tp_group_->world_size() > 1)
            ? parallel_args_.tp_group_->world_size()
            : int64_t{1};
    const int64_t v_off_pen =
        (world_pen > 1)
            ? static_cast<int64_t>(parallel_args_.tp_group_->rank()) *
                  penalty_table_.size(1)
            : int64_t{0};
    torch::Tensor nt_c = val_output.next_tokens.is_contiguous()
                             ? val_output.next_tokens
                             : val_output.next_tokens.contiguous();
    kernel::musa::v13_w5_penalty_table_update_accepted(
        penalty_table_,
        last_step_penalty_slots_dev_,
        nt_c,
        batch_size,
        nt_c.size(1),
        v_off_pen);
  }
  last_step_penalty_slots_dev_ = torch::Tensor();
#endif
  if (async_output) {
    finalize_validate_output_async(input, val_output, target_output);
    target_output.retained_inputs.insert(target_output.retained_inputs.end(),
                                         draft_block.retained_inputs.begin(),
                                         draft_block.retained_inputs.end());
    if (!draft_block.retained_tensors.empty()) {
      auto retained_draft = std::make_shared<ForwardInput>();
      retained_draft->retained_device_tensors = draft_block.retained_tensors;
      target_output.retained_inputs.emplace_back(std::move(retained_draft));
    }
    return target_output;
  }
  // W5Z2-3 + W8O_D2H_BWIN_SINGLE_SYNC: copy next_tokens + tree_branch_b_wins in ONE sync!
  const bool has_tree_bwin =
      val_output.tree_branch_b_wins.defined() &&
      val_output.tree_branch_b_wins.numel() == batch_size &&
      val_output.tree_branch_b_wins.scalar_type() == torch::kInt64;
  std::vector<int64_t> host_bwin;
  if (val_output.next_tokens.defined() &&
      !val_output.next_tokens.is_cpu() &&
      val_output.next_tokens.scalar_type() == torch::kInt64 &&
      val_output.next_tokens.numel() > 0 &&
      val_output.next_tokens.numel() <= 512) {
    static thread_local torch::Tensor w5z2_tok_pin;
    static thread_local torch::Tensor w8o_bwin_pin;
    if (!w5z2_tok_pin.defined()) {
      w5z2_tok_pin = torch::empty(
          {512},
          torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt64).pinned_memory(true));
    }
    if (has_tree_bwin && (!w8o_bwin_pin.defined() || w8o_bwin_pin.numel() < batch_size)) {
      w8o_bwin_pin = torch::empty(
          {std::max<int64_t>(64, batch_size)},
          torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt64).pinned_memory(true));
    }
    const auto orig_sizes = val_output.next_tokens.sizes().vec();
    const int64_t numel = val_output.next_tokens.numel();
    torch::Tensor pin_view = w5z2_tok_pin.narrow(0, 0, numel).view(orig_sizes);
    {
      c10::StreamGuard sg = compute_stream_->set_stream_guard();
      pin_view.copy_(val_output.next_tokens, /*non_blocking=*/true);
      if (has_tree_bwin) {
        w8o_bwin_pin.narrow(0, 0, batch_size).copy_(
            val_output.tree_branch_b_wins, /*non_blocking=*/true);
      }
    }
    compute_stream_->synchronize();
    val_output.next_tokens = pin_view.clone();
    if (has_tree_bwin) {
      const int64_t* bp = w8o_bwin_pin.const_data_ptr<int64_t>();
      host_bwin.assign(bp, bp + batch_size);
    }
  } else {
    compute_stream_->synchronize();
    val_output.next_tokens = val_output.next_tokens.to(torch::kCPU);
    if (has_tree_bwin) {
      torch::Tensor bcpu = val_output.tree_branch_b_wins.to(torch::kCPU).contiguous();
      const int64_t* bp = bcpu.const_data_ptr<int64_t>();
      host_bwin.assign(bp, bp + batch_size);
    }
  }
  if (!host_bwin.empty()) {
    bool any_bwin = false;
    // W8U1_BWIN_STAT_EXACT_TOKS: Depth-0 rescues (v-1) in {1,2}; Depth-1 rescues (v-12) in {1,2}!
    for (int64_t v : host_bwin) {
      if (v >= 2) {
        any_bwin = true;
        ++tree_b_stat_wins_;
        // W10E_TREE2L_STAT
        const int64_t vl = (v >= 256) ? (v & 0xFF) : v;
        tree_b_stat_toks_ += (vl >= 20) ? (vl - 22) : ((vl >= 10) ? (vl - 12) : (vl - 1));
      }
    }
    if (any_bwin) {
      c10::StreamGuard sg = compute_stream_->set_stream_guard();
#if defined(USE_MUSA)
      if (last_step_deferred_emb_copy_) {
        kernel::musa::v13_apply_tree_2b_emb_copy(
            val_output.embeddings, val_output.tree_branch_b_wins, max_val_tokens);
      }
#endif
      impl_->commit_tree_branch_b(
          input.input_params.embedding.request_ids, host_bwin);
    }
  }
  const double prof_val_rej_ms = vlm_prof_val ? prof_val_t.elapsed_milliseconds() : 0.0;
  if (vlm_prof_val) prof_val_t.reset();
  // Precise adaptive-aware metrics on the already-CPU tensor: static path
  // passes an empty per_seq_val_tokens and every row counts full width;
  // adaptive passes the per-seq widths so padded tail slots aren't counted
  // as rejections. Zero extra device sync — we're already on CPU.
  record_validate_metrics(
      val_output, did_prune ? per_seq_val_tokens : std::vector<int32_t>{});
  if (val_output.next_tokens.defined() && val_output.next_tokens.is_cpu()) {
    on_decode_accepted_tokens(input, val_output.next_tokens);
  }
  KvPushFailureIds failures = write_target_context_to_cache(input, val_output);
  if (vlm_prof_val) {
    compute_stream_->synchronize();
    static const int64_t prof_min_reqs_v = []() {
      const char* e = std::getenv("XLLM_VLM_STAGE_PROFILE_MIN_REQS");
      return (e && e[0]) ? std::stoll(e) : int64_t{1};
    }();
    static int prof_val_cnt = 0;
    if (batch_size >= prof_min_reqs_v && prof_val_cnt++ < 120)
      LOG(INFO) << "VLM_PROF_VALIDATE reqs=" << batch_size
                           << " tgt_ms=" << prof_val_tgt_ms
                           << " rej_ms=" << prof_val_rej_ms
                           << " wctx_ms=" << prof_val_t.elapsed_milliseconds();
  }
  target_output.failed_request_ids.insert(
      target_output.failed_request_ids.end(),
      std::make_move_iterator(failures.failed_request_ids.begin()),
      std::make_move_iterator(failures.failed_request_ids.end()));
  target_output.unsafe_request_ids.insert(
      target_output.unsafe_request_ids.end(),
      std::make_move_iterator(failures.unsafe_request_ids.begin()),
      std::make_move_iterator(failures.unsafe_request_ids.end()));
  if (has_json_states) {
    verify_json_accepted_tokens(
        input,
        val_output.next_tokens.to(torch::kInt64).contiguous(),
        target_output);
  }

  if (!enable_schedule_overlap() && !driver_ && !dp_driver_) {
    if (target_output.failed_request_ids.empty()) {
      return std::nullopt;
    }
    return make_failed_output(std::move(target_output.failed_request_ids),
                              std::move(target_output.unsafe_request_ids));
  }
  val_output.embeddings = torch::Tensor();
  target_output.sample_output = val_output;
  return target_output;
}

SampleOutput DFlashWorkerImpl::validate(
    const SamplingParameters& sampling_params,
    const DraftBlock& draft_block,
    const ForwardOutput& target_output,
    int32_t effective_val_tokens,
    const std::vector<int32_t>& per_seq_val_tokens) {
  const int32_t effective_speculative_tokens = effective_val_tokens - 1;
  DraftProposal pruned =
      draft_block.proposal.slice_speculative(0, effective_speculative_tokens);
  torch::Tensor sparse_dids = draft_block.sparse_draft_ids;
  torch::Tensor sparse_dprobs = draft_block.sparse_draft_probs;
  if (sparse_dids.defined() && sparse_dprobs.defined() &&
      sparse_dids.dim() == 3 &&
      sparse_dids.size(1) > effective_speculative_tokens) {
    sparse_dids = sparse_dids.narrow(1, 0, effective_speculative_tokens);
    sparse_dprobs = sparse_dprobs.narrow(1, 0, effective_speculative_tokens);
  }
  return validate(sampling_params,
                  pruned,
                  target_output,
                  effective_val_tokens,
                  per_seq_val_tokens,
                  sparse_dids,
                  sparse_dprobs);
}

#if defined(USE_MUSA)
torch::Tensor DFlashWorkerImpl::prepare_w5_penalty_table_for_step(
    const SamplingParameters& sp,
    int64_t batch_size,
    int64_t v_local,
    int64_t vocab_offset,
    const torch::Device& dev) {
  constexpr int64_t kMaxSlots = 256;
  if (!penalty_table_.defined() || penalty_table_.size(1) != v_local ||
      penalty_table_.device() != dev) {
    penalty_table_ = torch::zeros(
        {kMaxSlots, v_local},
        torch::TensorOptions().dtype(torch::kInt16).device(dev));
    LOG(INFO) << "V41_W5D_PENALTY_TABLE_ALLOCATED slots=" << kMaxSlots
              << " v_local=" << v_local
              << " bytes=" << (kMaxSlots * v_local * 2);
  }
  torch::Tensor slot_ids_dev_fast;
  if (sp.penalty_slot_ids.defined() && !sp.penalty_slot_ids.is_cpu() &&
      sp.penalty_slot_ids.device() == dev &&
      sp.penalty_slot_ids.numel() >= batch_size) {
    slot_ids_dev_fast =
        sp.penalty_slot_ids.narrow(0, 0, batch_size).contiguous();
  }
  if (!sp.penalty_init_mask.defined() ||
      sp.penalty_init_mask.numel() < batch_size ||
      sp.penalty_init_mask.scalar_type() != torch::kUInt8) {
    return slot_ids_dev_fast;
  }
  torch::Tensor slot_ids_dev;
  torch::Tensor init_mask_dev;
  if (sp.penalty_init_mask.is_cpu()) {
    const torch::Tensor mask_c = sp.penalty_init_mask.contiguous();
    const uint8_t* mptr = mask_c.const_data_ptr<uint8_t>();
    bool any_init = false;
    for (int64_t b = 0; b < batch_size; ++b) {
      if (mptr[b] != 0u) {
        any_init = true;
        break;
      }
    }
    if (!any_init) {
      return slot_ids_dev_fast;
    }
    if (slot_ids_dev_fast.defined()) {
      slot_ids_dev = slot_ids_dev_fast;
      const int64_t mask_bytes = (batch_size + 15) & ~int64_t{15};
      auto& pin = w5_slot_pin_ring_[(w5_slot_pin_seq_++) & 7u];
      if (!pin.defined() || pin.numel() < mask_bytes) {
        pin = torch::empty(
            {std::max<int64_t>(256, mask_bytes)},
            torch::TensorOptions()
                .dtype(torch::kUInt8)
                .device(torch::kCPU)
                .pinned_memory(true));
      }
      std::memcpy(pin.data_ptr<uint8_t>(), mptr, static_cast<size_t>(batch_size));
      torch::Tensor dev_blob = torch::empty(
          {mask_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
      dev_blob.copy_(pin.narrow(0, 0, mask_bytes), /*non_blocking=*/true);
      init_mask_dev = dev_blob.narrow(0, 0, batch_size).view({batch_size});
    } else {
      const torch::Tensor slots_c = sp.penalty_slot_ids.contiguous();
      const int64_t slots_bytes = ((batch_size * 4) + 15) & ~int64_t{15};
      const int64_t mask_bytes = (batch_size + 15) & ~int64_t{15};
      const int64_t total_bytes = slots_bytes + mask_bytes;
      auto& pin = w5_slot_pin_ring_[(w5_slot_pin_seq_++) & 7u];
      if (!pin.defined() || pin.numel() < total_bytes) {
        pin = torch::empty(
            {std::max<int64_t>(256, total_bytes)},
            torch::TensorOptions()
                .dtype(torch::kUInt8)
                .device(torch::kCPU)
                .pinned_memory(true));
      }
      uint8_t* pbase = pin.data_ptr<uint8_t>();
      std::memcpy(pbase, slots_c.const_data_ptr<int32_t>(),
                  static_cast<size_t>(batch_size) * sizeof(int32_t));
      std::memcpy(pbase + slots_bytes, mptr, static_cast<size_t>(batch_size));
      torch::Tensor dev_blob = torch::empty(
          {total_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
      dev_blob.copy_(pin.narrow(0, 0, total_bytes), /*non_blocking=*/true);
      slot_ids_dev =
          dev_blob.narrow(0, 0, batch_size * 4).view(torch::kInt32).view({batch_size});
      init_mask_dev =
          dev_blob.narrow(0, slots_bytes, batch_size).view({batch_size});
    }
  } else {
    slot_ids_dev = slot_ids_dev_fast.defined()
                       ? slot_ids_dev_fast
                       : safe_to(sp.penalty_slot_ids.narrow(0, 0, batch_size).contiguous(),
                                 dev, /*non_blocking=*/true);
    init_mask_dev = safe_to(sp.penalty_init_mask.narrow(0, 0, batch_size).contiguous(),
                            dev, /*non_blocking=*/true);
  }
  torch::Tensor u_ids_dev;
  torch::Tensor u_cnts_dev;
  torch::Tensor u_lens_dev;
  if (sp.unique_token_ids.defined() && sp.unique_token_ids.numel() > 0) {
    u_ids_dev = safe_to(sp.unique_token_ids.contiguous(), dev, /*non_blocking=*/true);
    if (sp.unique_token_counts.defined()) {
      u_cnts_dev = safe_to(sp.unique_token_counts.contiguous(), dev, /*non_blocking=*/true);
    }
    if (sp.unique_token_ids_lens.defined()) {
      u_lens_dev = safe_to(sp.unique_token_ids_lens.contiguous(), dev, /*non_blocking=*/true);
    }
  }
  kernel::musa::v13_w5_penalty_table_init_slots(
      penalty_table_,
      slot_ids_dev,
      init_mask_dev,
      u_ids_dev,
      u_cnts_dev,
      u_lens_dev,
      batch_size,
      vocab_offset);
  return slot_ids_dev;
}
#endif

SampleOutput DFlashWorkerImpl::validate(
    const SamplingParameters& sampling_params,
    const DraftProposal& draft_proposal,
    const ForwardOutput& target_output,
    int32_t effective_val_tokens,
    const std::vector<int32_t>& per_seq_val_tokens,
    const torch::Tensor& sparse_draft_ids,
    const torch::Tensor& sparse_draft_probs) {
  const int32_t num_val_tokens = effective_val_tokens;
  // Derive batch_size from the target logits rows rather than next_tokens so
  // the reshape stays valid regardless of how the target was sampled.
  const int32_t num_logits_rows =
      static_cast<int32_t>(target_output.logits.size(/*dim=*/0));
  CHECK_EQ(num_logits_rows % num_val_tokens, 0)
      << "DFlash validate target logits rows must be divisible by validation "
         "width";
  const int32_t batch_size = num_logits_rows / num_val_tokens;
#if defined(USE_MUSA)
  last_step_deferred_emb_copy_ = false;
  last_step_penalty_slots_dev_ = torch::Tensor();
  if (sampling_params.penalty_slot_ids.defined()) {
    CHECK(target_output.precomputed_local_logits.defined() &&
          per_seq_val_tokens.empty())
        << "V41_W5D_PENALTY_TABLE_VALIDATE_MISS: penalty_slot_ids set "
           "without deferred local logits or with pruned varlen batch";
  }
  if (target_output.precomputed_local_logits.defined() &&
      per_seq_val_tokens.empty()) {
    torch::Tensor local_logits = target_output.precomputed_local_logits;
    const bool use_w5_pen_table =
        sampling_params.penalty_slot_ids.defined() &&
        (sampling_params.penalty_slot_ids.is_cpu() ||
         sampling_params.penalty_slot_ids.device() == local_logits.device()) &&
        sampling_params.penalty_slot_ids.numel() >= batch_size &&
        sampling_params.penalty_slot_ids.scalar_type() == torch::kInt32;
    const int64_t world_pen =
        (parallel_args_.tp_group_ != nullptr &&
         parallel_args_.tp_group_->world_size() > 1)
            ? parallel_args_.tp_group_->world_size()
            : int64_t{1};
    const int64_t v_off_pen =
        (world_pen > 1)
            ? static_cast<int64_t>(parallel_args_.tp_group_->rank()) *
                  local_logits.size(1)
            : int64_t{0};
    torch::Tensor w5_slots_dev;
    if (use_w5_pen_table) {
      w5_slots_dev = prepare_w5_penalty_table_for_step(
          sampling_params,
          batch_size,
          local_logits.size(1),
          v_off_pen,
          local_logits.device());
    }
    if (target_output.precomputed_local_logits_is_static) {
      if (auto svg_out = sample_verify_graph_.run(
              local_logits,
              draft_proposal.token_ids(),
              last_step_val_positions_,
              sampling_params,
              batch_size,
              num_val_tokens,
              sampling_params.max_top_k,
              parallel_args_.tp_group_,
              use_w5_pen_table ? penalty_table_ : torch::Tensor())) {
      if (use_w5_pen_table) {
        last_step_penalty_slots_dev_ = svg_out->slot_ids_dev;
      }
      SampleOutput fast_output;
      fast_output.next_tokens = std::move(svg_out->next_tokens);
      fast_output.tree_branch_b_wins = std::move(svg_out->branch_b_wins);
      const torch::Tensor& embeddings = target_output.sample_output.embeddings;
      fast_output.embeddings =
          embeddings.view({batch_size, num_val_tokens, embeddings.size(-1)});
      if (!fast_output.embeddings.is_contiguous()) {
        fast_output.embeddings = fast_output.embeddings.contiguous();
      }
      last_step_deferred_emb_copy_ = true;
        LOG_FIRST_N(INFO, 4) << "V41_W4_SAMPLE_VERIFY_GRAPH_ACTIVE bsz=" << batch_size
                             << " q=" << num_val_tokens
                             << " max_k=" << sampling_params.max_top_k
                             << " pen_tbl=" << (use_w5_pen_table ? 1 : 0);
        return fast_output;
      }
    }
    // Safe eager fallback if logits are transient or SampleVerifyGraph declined (e.g. >64 shapes, non-6/8/10 Q, or AG fallback).
    const int64_t M = static_cast<int64_t>(batch_size) * num_val_tokens;
    const int64_t world = world_pen;
    const int64_t k_pad =
        std::min<int64_t>(256, (sampling_params.max_top_k + 1) & ~int64_t{1});
    const auto dev = local_logits.device();
    const int64_t vocab_offset = v_off_pen;
    auto repeat_to_m = [&](const torch::Tensor& t) -> torch::Tensor {
      if (!t.defined()) return torch::Tensor();
      return t.to(dev).repeat_interleave(num_val_tokens, 0).contiguous();
    };
    torch::Tensor local_c = local_logits.is_contiguous() ? local_logits : local_logits.contiguous();
    torch::Tensor packed;
    if (use_w5_pen_table) {
      if (!w5_slots_dev.defined()) {
        w5_slots_dev = safe_to(
            sampling_params.penalty_slot_ids.narrow(0, 0, batch_size).contiguous(),
            torch::TensorOptions().dtype(torch::kInt32).device(dev),
            /*non_blocking=*/true);
      }
      last_step_penalty_slots_dev_ = w5_slots_dev;
      auto to_dev_f32_b = [&](const torch::Tensor& t) -> torch::Tensor {
        if (!t.defined() || t.numel() < batch_size) return torch::Tensor();
        return t.narrow(0, 0, batch_size)
            .to(torch::TensorOptions().dtype(torch::kFloat32).device(dev),
                /*non_blocking=*/true)
            .contiguous();
      };
      packed = torch::empty(
          {M, k_pad * 2},
          torch::TensorOptions().dtype(torch::kInt32).device(dev));
      kernel::musa::v13_local_penalty_topk_table_bf16_out(
          local_c,
          vocab_offset,
          k_pad,
          penalty_table_,
          w5_slots_dev,
          to_dev_f32_b(sampling_params.frequency_penalties),
          to_dev_f32_b(sampling_params.presence_penalties),
          to_dev_f32_b(sampling_params.repetition_penalties),
          repeat_to_m(sampling_params.temperatures),
          batch_size,
          num_val_tokens,
          packed);
    } else {
      packed = kernel::musa::v13_local_penalty_topk_bf16(
          local_c, vocab_offset, k_pad,
          torch::Tensor(), torch::Tensor(), torch::Tensor(),
          torch::Tensor(), torch::Tensor(), torch::Tensor(),
          repeat_to_m(sampling_params.temperatures));
    }
    torch::Tensor gathered;
    if (world == 1) {
      gathered = packed.view({1, M, k_pad, 2});
    } else {
      torch::Tensor packed_2d = packed.view({M, k_pad * 2});
      if (auto cag = xllm::musa_allgather_custom(parallel_args_.tp_group_, packed_2d)) {
        gathered = cag->view({world, M, k_pad, 2});
      } else {
        gathered = parallel_args_.tp_group_->allgather_base_sync(packed_2d)
                       .view({world, M, k_pad, 2});
      }
    }
    torch::Tensor dummy_next, sparse_ids, sparse_probs;
    const torch::Tensor u_sample = torch::rand(
        {M}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    std::tie(dummy_next, sparse_ids, sparse_probs) =
        kernel::musa::v13_merge_topk_topp_sample(
            gathered,
            repeat_to_m(sampling_params.top_k),
            repeat_to_m(sampling_params.top_p),
            repeat_to_m(sampling_params.do_sample),
            u_sample);
    const int64_t u_cols = (2 * num_val_tokens + 3) & ~int64_t{3};
    torch::Tensor u_all = torch::rand(
        {batch_size, u_cols}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    torch::Tensor u_sync = u_all;
    if (world > 1) {
      if (auto cag = xllm::musa_allgather_custom(parallel_args_.tp_group_, u_all)) {
        u_sync = cag->view({world, batch_size, u_cols}).select(0, 0).contiguous();
      } else {
        u_sync = parallel_args_.tp_group_->allgather_base_sync(u_all)
                     .view({world, batch_size, u_cols}).select(0, 0).contiguous();
      }
    }
    SampleOutput fast_output;
    const torch::Tensor& embeddings = target_output.sample_output.embeddings;
    fast_output.embeddings =
        embeddings.view({batch_size, num_val_tokens, embeddings.size(-1)});
    if (!fast_output.embeddings.is_contiguous()) {
      fast_output.embeddings = fast_output.embeddings.contiguous();
    }
    torch::Tensor bwin = torch::zeros(
        {batch_size}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    fast_output.next_tokens = kernel::musa::v13_sparse_tree_2b_rejection_verify(
        draft_proposal.token_ids(),
        sparse_ids.view({batch_size, num_val_tokens, k_pad}),
        sparse_probs.view({batch_size, num_val_tokens, k_pad}),
        last_step_val_positions_,
        sampling_params.do_sample,
        u_sync.narrow(1, 0, num_val_tokens).contiguous(),
        u_sync.narrow(1, num_val_tokens, num_val_tokens).contiguous(),
        bwin,
        fast_output.embeddings);
    fast_output.tree_branch_b_wins = std::move(bwin);
    return fast_output;
  }
#endif

  using torch::indexing::None;
  using ISlice = torch::indexing::Slice;
  torch::Tensor target_next_tokens_2d =
      target_output.sample_output.next_tokens.view(
          {batch_size, num_val_tokens});
  torch::Tensor bonus_token_ids;
  if (per_seq_val_tokens.empty()) {
    // Uniform batch-max width: bonus is at the fixed last column.
    bonus_token_ids = target_next_tokens_2d
                          .index({ISlice(), ISlice(num_val_tokens - 1, None)})
                          .view({-1, 1});
  } else {
    // Per-seq varlen: seq i's bonus lives at dense col
    // (per_seq_val_tokens[i] - 1) because the varlen->dense scatter placed
    // the seq's rows order-preserved at cols [0, per_seq_val_tokens[i]).
    CHECK_EQ(static_cast<int32_t>(per_seq_val_tokens.size()), batch_size)
        << "per_seq_val_tokens size must match validate batch";
    std::vector<int64_t> bonus_cols(static_cast<size_t>(batch_size));
    for (int32_t i = 0; i < batch_size; ++i) {
      const int32_t w = per_seq_val_tokens[static_cast<size_t>(i)];
      bonus_cols[static_cast<size_t>(i)] = std::max(w - 1, 0);
    }
    torch::Tensor bonus_idx =
        torch::tensor(bonus_cols,
                      torch::TensorOptions()
                          .dtype(torch::kLong)
                          .device(target_next_tokens_2d.device()))
            .view({batch_size, 1});
    bonus_token_ids =
        target_next_tokens_2d.gather(/*dim=*/1, bonus_idx).view({-1, 1});
  }

#if defined(USE_MUSA)
  const bool reuse_greedy_ids =
      dsv4_fast_greedy_verify_enabled() &&
      sampling_params.all_greedy_sample && !target_output.logprobs &&
      per_seq_val_tokens.empty() &&
      !sampling_params.frequency_penalties.defined() &&
      !sampling_params.presence_penalties.defined() &&
      !sampling_params.repetition_penalties.defined() && num_val_tokens <= 32;
  if (reuse_greedy_ids) {
    // W8R_DFLASH_TREE2B_VERIFY_AUTO_POS
    SampleOutput fast_output;
    torch::Tensor accepted = torch::empty_like(target_next_tokens_2d);
    const torch::Tensor& embeddings = target_output.sample_output.embeddings;
    fast_output.embeddings =
        embeddings.view({batch_size, num_val_tokens, embeddings.size(-1)});
    // W9R_DFLASH_TREE3B_Q10_VERIFY
    if (last_step_tree_2b_active_ &&
        (num_val_tokens == 6 || num_val_tokens == 8 || num_val_tokens == 10 || num_val_tokens == 12 || num_val_tokens == 16) &&
        draft_proposal.token_ids().size(1) == (num_val_tokens - 1) &&
        last_step_val_positions_.defined()) {
      torch::Tensor bwin = torch::empty({batch_size}, target_next_tokens_2d.options());
      fast_output.next_tokens = kernel::musa::deepseek_v4_tree_2b_greedy_verify_tokens(
          draft_proposal.token_ids().to(target_next_tokens_2d).contiguous(),
          target_next_tokens_2d.contiguous(),
          last_step_val_positions_,
          accepted,
          bwin,
          fast_output.embeddings);
      fast_output.tree_branch_b_wins = std::move(bwin);
      LOG_FIRST_N(INFO, 2) << "V41_W8R_TREE_2B_VERIFY_ACTIVE bsz=" << batch_size
                           << " q=" << num_val_tokens;
    } else {
      fast_output.next_tokens = kernel::musa::deepseek_v4_greedy_verify_tokens(
          draft_proposal.token_ids().to(target_next_tokens_2d).contiguous(),
          target_next_tokens_2d.contiguous(),
          accepted);
      LOG_FIRST_N(INFO, 1)
          << "[DSV4_FAST_GREEDY_VERIFY] reuse sampled ids and fuse prefix mask";
    }
    return fast_output;
  }
  if (target_output.sparse_target_ids.defined() &&
      target_output.sparse_target_probs.defined() &&
      !draft_proposal.draft_probs().has_value() && !target_output.logprobs &&
      per_seq_val_tokens.empty()) {
    const int64_t sparse_k = target_output.sparse_target_ids.size(-1);
    const int64_t n_spec = num_val_tokens - 1;
    const torch::Tensor sparse_ids_3d =
        target_output.sparse_target_ids.view({batch_size, num_val_tokens, sparse_k});
    const torch::Tensor sparse_probs_3d =
        target_output.sparse_target_probs.view({batch_size, num_val_tokens, sparse_k});
    const auto fp32_opts = torch::TensorOptions()
                               .dtype(torch::kFloat32)
                               .device(sparse_probs_3d.device());
    const bool has_sparse_draft =
        sparse_draft_ids.defined() && sparse_draft_probs.defined() &&
        sparse_draft_ids.dim() == 3 &&
        sparse_draft_ids.size(0) == batch_size &&
        sparse_draft_ids.size(1) == n_spec &&
        sparse_draft_probs.sizes() == sparse_draft_ids.sizes();
    if (last_step_tree_2b_active_ && !has_sparse_draft &&
        (num_val_tokens == 6 || num_val_tokens == 8 || num_val_tokens == 10 || num_val_tokens == 12 || num_val_tokens == 16) &&
        draft_proposal.token_ids().size(1) == n_spec &&
        last_step_val_positions_.defined()) {
      static const bool mk_fast_verify_rng = []() {
        const char* e = std::getenv("XLLM_DSV41_MK_FAST_VERIFY_RNG");
        return e == nullptr || !(e[0] == '0' && e[1] == '\0');
      }();
      SampleOutput fast_output;
      const torch::Tensor& embeddings = target_output.sample_output.embeddings;
      fast_output.embeddings =
          embeddings.view({batch_size, num_val_tokens, embeddings.size(-1)});
      if (!fast_output.embeddings.is_contiguous()) {
        fast_output.embeddings = fast_output.embeddings.contiguous();
      }
      torch::Tensor bwin = torch::zeros(
          {batch_size},
          torch::TensorOptions()
              .dtype(torch::kInt64)
              .device(sparse_ids_3d.device()));
      if (mk_fast_verify_rng) {
        // Wave 6: Lockstep TP8 splitmix64 seed (zero torch::rand, zero IPC AG, bit-identical across all 8 ranks!)
        static uint64_t mk_ver_rng_seq = 0x9e3779b97f4a7c15ULL;
        const uint64_t step_seed = ++mk_ver_rng_seq;
        fast_output.next_tokens =
            kernel::musa::v13_sparse_tree_2b_rejection_verify(
                draft_proposal.token_ids(),
                sparse_ids_3d,
                sparse_probs_3d,
                last_step_val_positions_,
                sampling_params.do_sample,
                torch::Tensor(),
                torch::Tensor(),
                bwin,
                fast_output.embeddings,
                -1,
                step_seed);
        LOG_FIRST_N(INFO, 2)
            << "V41_MK_FAST_VERIFY_RNG_ACTIVE bsz=" << batch_size
            << " q=" << num_val_tokens;
      } else {
        const int64_t u_cols = (2 * num_val_tokens + 3) & ~int64_t{3};
        torch::Tensor u_all = torch::rand({batch_size, u_cols}, fp32_opts);
        torch::Tensor u_sync = u_all;
        if (parallel_args_.tp_group_ != nullptr &&
            parallel_args_.tp_group_->world_size() > 1) {
          const int64_t world = parallel_args_.tp_group_->world_size();
          if (auto cag =
                  xllm::musa_allgather_custom(parallel_args_.tp_group_, u_all)) {
            u_sync = cag->view({world, batch_size, u_cols})
                         .select(0, 0)
                         .contiguous();
          } else {
            u_sync = parallel_args_.tp_group_->allgather_base_sync(u_all)
                         .view({world, batch_size, u_cols})
                         .select(0, 0)
                         .contiguous();
          }
        }
        const torch::Tensor u_tree_acc =
            u_sync.narrow(1, 0, num_val_tokens).contiguous();
        const torch::Tensor u_tree_rec =
            u_sync.narrow(1, num_val_tokens, num_val_tokens).contiguous();
        fast_output.next_tokens =
            kernel::musa::v13_sparse_tree_2b_rejection_verify(
                draft_proposal.token_ids(),
                sparse_ids_3d,
                sparse_probs_3d,
                last_step_val_positions_,
                sampling_params.do_sample,
                u_tree_acc,
                u_tree_rec,
                bwin,
                fast_output.embeddings);
      }
      fast_output.tree_branch_b_wins = std::move(bwin);
      LOG_FIRST_N(INFO, 4)
          << "V41_NONGREEDY_TREE_VERIFY_ACTIVE bsz=" << batch_size
          << " q=" << num_val_tokens << " k=" << sparse_k;
      return fast_output;
    }
    const torch::Tensor u_acc = torch::rand({batch_size, n_spec}, fp32_opts);
    const torch::Tensor u_rec = torch::rand({batch_size, n_spec}, fp32_opts);
    SampleOutput fast_output;
    fast_output.next_tokens = kernel::musa::v13_sparse_rejection_verify(
        draft_proposal.token_ids(),
        sparse_ids_3d,
        sparse_probs_3d,
        bonus_token_ids,
        sampling_params.do_sample,
        u_acc,
        u_rec,
        has_sparse_draft ? sparse_draft_ids : torch::Tensor(),
        has_sparse_draft ? sparse_draft_probs : torch::Tensor());
    const torch::Tensor& embeddings = target_output.sample_output.embeddings;
    fast_output.embeddings =
        embeddings.view({batch_size, num_val_tokens, embeddings.size(-1)});
    if (has_sparse_draft) {
      LOG_FIRST_N(INFO, 4)
          << "V41_STOCHASTIC_SPARSE_VERIFY_ACTIVE bsz=" << batch_size
          << " q=" << num_val_tokens << " k_t=" << sparse_k
          << " k_d=" << sparse_draft_ids.size(2);
    } else {
      LOG_FIRST_N(INFO, 4)
          << "V41_SPARSE_REJECT_VERIFY_ACTIVE bsz=" << batch_size
          << " q=" << num_val_tokens << " k=" << sparse_k;
    }
    return fast_output;
  }
#endif
  torch::Tensor target_logits = target_output.logits.view(
      {batch_size, num_val_tokens, target_output.logits.size(/*dim=*/-1)});
  // Lossless fallback guard: if draft produced sparse stochastic probs but
  // target fell back to dense logits, scatter draft_probs into dense [B, n_spec, V]
  // so dense RejectionSampler preserves exact min(1, p_t / q_d) semantics.
  std::optional<DraftProposal> dense_draft_proposal_storage;
  const DraftProposal* eff_proposal = &draft_proposal;
  if (!draft_proposal.draft_probs().has_value() &&
      sparse_draft_ids.defined() && sparse_draft_probs.defined() &&
      sparse_draft_ids.dim() == 3 &&
      sparse_draft_ids.size(0) == batch_size &&
      sparse_draft_ids.size(1) == num_val_tokens - 1) {
    const int64_t vocab_size = target_logits.size(-1);
    const int64_t n_spec = num_val_tokens - 1;
    const auto dev = target_logits.device();
    torch::Tensor dsids =
        sparse_draft_ids.to(dev, torch::kInt64).contiguous();
    torch::Tensor dsprobs =
        sparse_draft_probs.to(dev, torch::kFloat32).contiguous();
    torch::Tensor valid = (dsids >= 0) & (dsids < vocab_size);
    torch::Tensor safe_ids = torch::where(valid, dsids, torch::zeros_like(dsids));
    torch::Tensor safe_probs =
        torch::where(valid, dsprobs, torch::zeros_like(dsprobs));
    torch::Tensor dense_q = torch::zeros(
        {batch_size, n_spec, vocab_size},
        torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    dense_q.scatter_add_(/*dim=*/2, safe_ids, safe_probs);
    dense_draft_proposal_storage.emplace(draft_proposal.token_ids(),
                                         std::move(dense_q));
    eff_proposal = &(*dense_draft_proposal_storage);
  }
  return spec_verify::run_rejection_sampling(
      {.do_sample = sampling_params.do_sample,
       .all_random_sample = sampling_params.all_random_sample,
       .all_greedy_sample = sampling_params.all_greedy_sample},
      *eff_proposal,
      target_logits,
      target_output,
      bonus_token_ids,
      enable_fused_kernel_);
}

void DFlashWorkerImpl::prepare_json_validation_states(
    const ForwardInput& input,
    const torch::Tensor& draft_tokens_host,
    const StreamEventPtr& draft_tokens_ready,
    ForwardInput& validate_input) {
  const int32_t max_speculative_tokens = options_.num_speculative_tokens();
  CHECK_EQ(draft_tokens_host.dim(), 2)
      << "DFlash JSON grammar replay requires [batch, block] draft ids";
  const int64_t batch_size = draft_tokens_host.size(0);
  const int32_t draft_width = static_cast<int32_t>(draft_tokens_host.size(1));
  CHECK_GT(draft_width, 0) << "DFlash JSON draft block width must be positive";
  CHECK_LE(draft_width, max_speculative_tokens)
      << "DFlash JSON draft block width exceeds configured speculative tokens";
  CHECK_EQ(input.input_params.meta.num_sequences, batch_size)
      << "DFlash JSON draft rows must match input sequences";
  CHECK_EQ(input.json_object_states.size(), static_cast<size_t>(batch_size))
      << "DFlash JSON grammar states must match input sequences";

  CHECK(draft_tokens_host.device().is_cpu());
  CHECK(draft_tokens_ready != nullptr);
  // Later compute-stream work may still use draft inputs. Only the D2H copy
  // must finish before reading this pinned buffer on the host.
  CHECK(draft_tokens_ready->synchronize())
      << "failed to wait for DFlash draft tokens for JSON grammar replay";

  // Advance each sequence's grammar state position by position across the
  // drafted block. advance_json_draft_step freezes a state at the first token
  // the grammar rejects; the frozen-state masks keep the target's resampled
  // tokens legal at and beyond that position, and the illegal draft token
  // itself can never be accepted (its target probability is zero under the
  // mask). The halt flag is intentionally ignored: the whole block was
  // already drafted in one forward, so there is nothing left to stop.
  std::vector<ConstraintState> current_states = input.json_object_states;
  std::vector<uint8_t> invalid_suffix(static_cast<size_t>(batch_size), 0);
  detail::JsonDraftValidationScratch scratch;
  scratch.states_after.reserve(static_cast<size_t>(draft_width));
  const torch::Tensor draft_tokens_cpu =
      draft_tokens_host.to(torch::kInt64).contiguous();
  const int64_t* const draft_token_ids =
      draft_tokens_cpu.const_data_ptr<int64_t>();
  std::vector<int32_t> position_tokens;
  position_tokens.reserve(static_cast<size_t>(batch_size));
  for (int32_t draft_idx = 0; draft_idx < draft_width; ++draft_idx) {
    position_tokens.clear();
    for (int64_t seq_idx = 0; seq_idx < batch_size; ++seq_idx) {
      position_tokens.emplace_back(static_cast<int32_t>(
          draft_token_ids[seq_idx * draft_width + draft_idx]));
    }
    detail::advance_json_draft_step(
        current_states, invalid_suffix, position_tokens, scratch);
  }

  // One validation state per target verify row (anchor + N draft positions),
  // sequence-major. The TARGET-phase bitmask replaces the sequence-level mask
  // the generic builder tiles across all rows, which would otherwise
  // constrain every position with the step-initial state.
  validate_input.json_object_states = detail::build_json_validation_states(
      input.json_object_states,
      scratch,
      validate_input.json_object_invalid_draft);
  validate_input.json_object_state_snapshots.clear();
  CHECK_EQ(validate_input.json_object_states.size(),
           static_cast<size_t>(batch_size) * (draft_width + 1))
      << "DFlash JSON validation states must cover every verify row";
  install_filter_bitmask(validate_input.sampling_params,
                         validate_input.json_object_states,
                         device_,
                         JsonObjectMaskBuildPhase::TARGET);
}

void DFlashWorkerImpl::verify_json_accepted_tokens(
    const ForwardInput& input,
    const torch::Tensor& accepted_tokens_cpu,
    ForwardOutput& output) {
  CHECK_EQ(accepted_tokens_cpu.dim(), 2)
      << "DFlash JSON accepted tokens must be [batch, num_val_tokens]";
  const int64_t batch_size = accepted_tokens_cpu.size(0);
  const int64_t row_width = accepted_tokens_cpu.size(1);
  CHECK_EQ(input.json_object_states.size(), static_cast<size_t>(batch_size))
      << "DFlash JSON accepted rows must match grammar state rows";
  CHECK_EQ(input.sample_sequence_ids.size(), static_cast<size_t>(batch_size))
      << "DFlash JSON accepted rows must match sampled sequence ids";

  const std::vector<detail::JsonAcceptedTokenMismatch> mismatches =
      detail::verify_json_accepted_rows(
          input.json_object_states,
          accepted_tokens_cpu.const_data_ptr<int64_t>(),
          static_cast<size_t>(batch_size),
          static_cast<size_t>(row_width));
  for (const detail::JsonAcceptedTokenMismatch& mismatch : mismatches) {
    const std::string& sequence_id =
        input.sample_sequence_ids[mismatch.sequence_index];
    LOG(ERROR) << "DFlash JSON accepted output replay mismatch: sequence_id="
               << sequence_id << ", token_offset=" << mismatch.token_offset
               << ", token_id=" << mismatch.token_id
               << ", committed_tokens=" << mismatch.committed_tokens
               << ", state_fingerprint=" << mismatch.state_fingerprint;
    output.json_object_errors.push_back(
        {sequence_id,
         "accepted DFlash output violates json_object grammar, token_id=" +
             std::to_string(mismatch.token_id)});
  }
}

void DFlashWorkerImpl::process_draft_sample_output(
    SampleOutput& sample_output) {
  sample_output.probs = torch::Tensor();
}

void DFlashWorkerImpl::maybe_broadcast_spec_tokens(torch::Tensor& tokens) {
  if (get_optimization_config().enable_spec_token_broadcast) {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    speculative_worker::broadcast_tokens_in_group(
        tokens,
        speculative_worker::sampling_process_group(
            draft_impl_->get_parallel_args()));
  }
}

void DFlashWorkerImpl::update_decode_step_input(
    ForwardInput& input,
    const std::vector<EmbeddingCache::DecodeState>& last_states) const {
  const int32_t num_sequences = input.input_params.meta.num_sequences;
  CHECK_EQ(last_states.size(), static_cast<size_t>(num_sequences))
      << "DFlash decode context state count mismatch";
  const bool enable_cache_correction = enable_schedule_overlap();
  // W6T2_SKIP_NOOP_UPDATE_DECODE: when schedule overlap is OFF, position_offset is
  // always 0 and fake tokens are never rewritten 鈥?skip per-step musaHostAlloc + host rebuild!
  static const bool w6t_skip_noop_update =
      util::get_bool_env("XLLM_DSV41_W6T_SKIP_UNUSED_EMB_CACHE", false);
  if (w6t_skip_noop_update && !enable_cache_correction) {
    LOG_FIRST_N(INFO, 2) << "V41_W6T_SKIP_NOOP_MROPE_HOSTALLOC_ACTIVE";
    return;
  }

  std::vector<int32_t> token_ids_vec;
  std::vector<int32_t> positions_vec;
  std::vector<int32_t> kv_seq_lens_vec;
  token_ids_vec.reserve(num_sequences);
  positions_vec.reserve(num_sequences);
#if defined(USE_NPU)
  kv_seq_lens_vec.reserve(num_sequences);
#else
  kv_seq_lens_vec.reserve(num_sequences + 1);
#endif

  const torch::Tensor& token_ids_cpu = input.token_ids_host;
  const torch::Tensor& positions_cpu = input.positions_host;
  const bool is_mrope_positions =
      dflash_detail::is_mrope_context_positions(positions_cpu, num_sequences);
  torch::Tensor corrected_mrope_positions;
  if (is_mrope_positions) {
    // Keep the host positions pinned so the subsequent non-blocking H2D copy
    // remains asynchronous on the target validate path.
    corrected_mrope_positions = torch::empty(positions_cpu.sizes(),
                                             torch::TensorOptions()
                                                 .dtype(torch::kInt)
                                                 .device(torch::kCPU)
                                                 .pinned_memory(true));
    corrected_mrope_positions.copy_(positions_cpu);
  }
  Slice<int32_t> input_token_ids = {token_ids_cpu.data_ptr<int32_t>(),
                                    static_cast<size_t>(token_ids_cpu.numel())};
  Slice<int32_t> input_positions = {positions_cpu.data_ptr<int32_t>(),
                                    static_cast<size_t>(positions_cpu.numel())};

  for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    CHECK_LT(static_cast<size_t>(seq_id), input_token_ids.size())
        << "DFlash decode context token seq_id out of range, seq_id=" << seq_id;
    CHECK_LT(static_cast<size_t>(seq_id), input_positions.size())
        << "DFlash decode context position seq_id out of range, seq_id="
        << seq_id;
    const EmbeddingCache::DecodeState& state = last_states[seq_id];
    const int32_t input_token_id = input_token_ids[seq_id];
    const bool input_is_fake_token = input_token_id < 0;
    // Rewrite fake input tokens to the last committed real token so KV cache
    // scatter has a valid id; only apply the recorded position offset when the
    // cached state is still valid.
    const bool rewrite_fake_token =
        enable_cache_correction && input_is_fake_token;
    const bool use_cache_correction = rewrite_fake_token && state.valid;
    const int32_t position_offset =
        use_cache_correction ? state.position_offset : 0;
    const int32_t current_kv_len = specBuilder::calc_kv_len(
        input.input_params.attention.host.kv_seq_lens, seq_id, position_offset);
    // Only text positions can be checked independently against the KV length.
    // MRoPE's raw axis-0 value includes a request-specific delta, so leave the
    // optional empty instead of asserting a tautological equality.
    std::optional<int32_t> current_position;
    if (!is_mrope_positions) {
      current_position = input_positions[seq_id] + position_offset;
    }

    token_ids_vec.emplace_back(rewrite_fake_token ? state.token_id
                                                  : input_token_id);
    if (current_position.has_value()) {
      CHECK_EQ(*current_position + 1, current_kv_len)
          << "DFlash decode context position/kv_len mismatch, seq_id=" << seq_id
          << ", current_position=" << *current_position
          << ", current_kv_len=" << current_kv_len;
      positions_vec.emplace_back(*current_position);
    } else {
      // MRoPE's raw axis-0 value includes a request-specific delta and cannot
      // be compared directly with kv_len. Check the derived draft position
      // instead of asserting a tautological position + 1 == kv_len.
      CHECK_GT(current_kv_len, 0)
          << "DFlash decode requires a positive kv_len for MRoPE, seq_id="
          << seq_id << ", current_kv_len=" << current_kv_len;
      // Preserve all three target axes, including the request's MRoPE delta.
      // Draft-only consumers normalize their local copies from current_kv_len.
      // Decode emits identical positions on all three MRoPE axes. Apply the
      // cache correction to every axis to preserve that equality.
      corrected_mrope_positions.select(/*dim=*/1, seq_id).add_(position_offset);
    }
    specBuilder::append_seq_len_by_layout(kv_seq_lens_vec, current_kv_len);
  }

  input.token_ids_host = specBuilder::make_cpu_int_tensor(token_ids_vec);
  if (is_mrope_positions) {
    input.positions_host = std::move(corrected_mrope_positions);
  } else {
    input.positions_host = specBuilder::make_cpu_int_tensor(positions_vec);
  }
  input.input_params.attention.host.kv_seq_lens = std::move(kv_seq_lens_vec);
  // The host fields above supersede the serialized scheduler snapshot.
  // Re-unpacking it would restore the stale tokens, positions and KV lengths
  // the cache correction just replaced.
  input.input_host_buffer_has_layout = false;
  input.device_tensors_ready = false;
}

void DFlashWorkerImpl::prepare_validate_inputs(const ForwardInput& input,
                                               ForwardInput& validate_input,
                                               int32_t num_spec_override) {
  // W6S_SINGLE_STREAM_PREP_VAL_BEGIN
  Stream& prep_s = w6s_single_stream_spec() ? *compute_stream_ : *prepare_stream_;
  c10::StreamGuard stream_guard = prep_s.set_stream_guard();
  ForwardInput prepared_input = input;
  prepared_input.metadata_ready_event.reset();
#if defined(USE_MUSA)
  if (prepared_input.sampling_params.penalty_slot_ids.defined()) {
    // Wave 5D: Step-0 unique token history is consumed once by
    // prepare_w5_penalty_table_for_step from `input`; avoid 10x GPU
    // repeat_interleave inside SpeculativeWorkerImpl::prepare_validate_inputs.
    prepared_input.sampling_params.unique_token_ids = torch::Tensor();
    prepared_input.sampling_params.unique_token_counts = torch::Tensor();
    prepared_input.sampling_params.unique_token_ids_lens = torch::Tensor();
  }
#endif
  const bool use_linear_spec_verify = target_is_hybrid_recurrent_;
  prepared_input.input_params.is_spec_verify = use_linear_spec_verify;
  SpeculativeWorkerImpl::prepare_validate_inputs(prepared_input,
                                                 validate_input,
                                                 true,
                                                 num_spec_override);
  validate_input.input_params.embedding.input_embedding = torch::Tensor();
  if (use_linear_spec_verify) {
    ModelInputParams& input_params = validate_input.input_params;
    // W8N_FIX_EMB_CACHE_MAX_ACC
    const int32_t eff_val_toks =
        (num_spec_override > 0 ? num_spec_override : options_.num_speculative_tokens()) + 1;
    if (Platform::uses_compressed_kpool_cache() &&
        impl_->has_request_state_cache()) {
      specBuilder::set_kpool_verify_metadata(
          input_params,
          std::vector<int32_t>(input.input_params.meta.num_sequences,
                               eff_val_toks));
    }
    std::vector<int32_t> accepted_prefix_lengths(
        input.input_params.meta.num_sequences, 1);
    if (embedding_cache_ != nullptr &&
        !input.input_params.embedding.embedding_ids.empty()) {
      accepted_prefix_lengths = embedding_cache_->read_accepted_prefix_lengths(
          input.input_params.embedding.embedding_ids,
          input.input_params.embedding.request_ids,
          std::max(options_.num_speculative_tokens(), 15) + 1);
    }
    input_params.num_accepted_tokens_host.assign(
        accepted_prefix_lengths.begin(), accepted_prefix_lengths.end());
    if (accepted_prefix_lengths.size() <= 64) {
      struct AccLenPinRing {
        torch::Tensor pin[8];
        torch::Tensor dev[8];
        uint32_t seq = 0;
      };
      thread_local AccLenPinRing ring;
      const uint32_t sl = (ring.seq++) & 7u;
      if (!ring.pin[sl].defined()) {
        ring.pin[sl] = torch::empty({64}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true));
        ring.dev[sl] = torch::empty({64}, validate_input.token_ids.options().dtype(torch::kInt32));
      }
      const int64_t n = static_cast<int64_t>(accepted_prefix_lengths.size());
      std::memcpy(ring.pin[sl].data_ptr<int32_t>(), accepted_prefix_lengths.data(), static_cast<size_t>(n) * sizeof(int32_t));
      auto dst = ring.dev[sl].narrow(0, 0, n);
      dst.copy_(ring.pin[sl].narrow(0, 0, n), /*non_blocking=*/true);
      input_params.num_accepted_tokens = dst;
    } else {
      input_params.num_accepted_tokens =
          torch::tensor(accepted_prefix_lengths,
                        validate_input.token_ids.options().dtype(torch::kInt32));
    }
    if (!input_params.attention.host.q_seq_lens.empty()) {
      const auto& q_seq_lens = input_params.attention.host.q_seq_lens;
      const bool already_cumulative =
          q_seq_lens.size() ==
              static_cast<size_t>(input.input_params.meta.num_sequences + 1) &&
          q_seq_lens.front() == 0;
      if (already_cumulative) {
        input_params.attention.host.q_cu_seq_lens = q_seq_lens;
      } else {
        std::vector<int32_t> q_cu_seq_lens;
        q_cu_seq_lens.reserve(q_seq_lens.size() + 1);
        q_cu_seq_lens.emplace_back(0);
        for (int32_t q_len : q_seq_lens) {
          q_cu_seq_lens.emplace_back(q_cu_seq_lens.back() + q_len);
        }
        input_params.attention.host.q_cu_seq_lens = std::move(q_cu_seq_lens);
      }
    }
    // The generic builder materializes the device buffer before the hybrid
    // cumulative lengths above are canonicalized.  Rebind it so GDN sees
    // [0, q_len_0, ...] rather than the stale pre-verify host layout.
    input_params.attention.rebuild_device_buffer(device_);
#if defined(USE_NPU)
    if (options_.enable_graph()) {
      build_dflash_expanded_spec_verify_graph_input(
          input_params, device_.unwrap(), block_size());
    }
#endif
  }
  // W6S_SINGLE_STREAM_PREP_VAL_END
  if (!w6s_single_stream_spec()) {
    record_metadata_ready_event(*prepare_stream_, validate_input);
  }
}

void DFlashWorkerImpl::expand_draft_block_tables(
    ModelInputParams& input_params) const {
  const int64_t replicated_block_pages = draft_replicated_block_pages();
  if (replicated_block_pages <= 1) {
    return;
  }
  input_params.attention.host.block_tables =
      layer::expand_replicated_block_table(
          input_params.attention.host.block_tables, replicated_block_pages);
  input_params.attention.device.block_tables =
      layer::expand_replicated_block_table(
          input_params.attention.device.block_tables, replicated_block_pages);
}

void DFlashWorkerImpl::prepare_query_inputs(const ForwardInput& input,
                                            ForwardInput& query_input,
                                            int32_t num_spec_override) {  // W9E_QUERY_K_OVERRIDE_DEF
  // W8V_SINGLE_STREAM_PREP_QUERY
  Stream& prep_s = w6s_single_stream_spec() ? *compute_stream_ : *prepare_stream_;
  c10::StreamGuard stream_guard = prep_s.set_stream_guard();
  query_input = input;
  query_input.device_tensors_ready = false;
  normalize_draft_decode_positions(query_input);
  ModelInputParams& input_params = query_input.input_params;
  // DFlash-family drafts are pure full-attention models. The copied target
  // input may belong to a hybrid model, so discard its recurrent-cache state
  // before rebuilding the draft query geometry.
  dflash_detail::reset_draft_model_metadata(input_params);
  input_params.embedding.input_embedding = torch::Tensor();
  if (!input.json_object_states.empty() ||
      input.sampling_params.filter_bitmask.defined() ||
      input.sampling_params.filter_mask.defined()) {
    // The sequence-level constraint masks (builtin JSON states or the
    // installed XGrammar bitmask) do not model expanded draft positions.
    // Enforce grammar on target verify rows instead, while preserving other
    // sampling masks for unconstrained inputs. Include filter_mask-only rows.
    query_input.sampling_params.filter_bitmask = torch::Tensor();
    query_input.sampling_params.filter_mask = torch::Tensor();
  }
  // The draft addresses its own pool, so both the row builder below and the
  // draft's attention must see this rank's expanded block table. Expand before
  // building the rows: calc_slot_id indexes it with the physical dim.
  expand_draft_block_tables(input_params);

  specBuilder::DecodeBuildBuffers buf;
  std::vector<int32_t> selected_idxes;
  const bool use_block_parallel_rows = draft_use_block_parallel_rows();
  // W9E_QUERY_K_OVERRIDE_USE
  const int32_t eff_num_spec =
      (num_spec_override > 0) ? num_spec_override : options_.num_speculative_tokens();
  build_query_rows(query_input,
                   mask_token_id_,
                   eff_num_spec,
                   options_.block_size(),
                   sample_from_anchor(),
                   use_block_parallel_rows,
                   buf,
                   selected_idxes);
  // DFlash: (1 + N) rows per seq; DSpark (sample_from_anchor): N rows.
  const int32_t query_width = dflash_detail::decode_draft_width(
      eff_num_spec, sample_from_anchor());
  // DFlash emits query_width rows per seq unconditionally, so DP shape
  // symmetry holds by construction. Catch scheduler regressions that break
  // the invariant (see MTP dp_enabled idle-rank branch).
  const int32_t num_sequences_query = input.input_params.meta.num_sequences;
  CHECK_EQ(static_cast<int32_t>(buf.out_positions.size()),
           num_sequences_query * query_width)
      << "DFlash per-seq row count must be uniform (query_width=" << query_width
      << ", num_sequences=" << num_sequences_query << ")";

  specBuilder::set_token_position_tensors(query_input,
                                          buf.out_token_ids,
                                          buf.out_positions,
                                          input.token_ids.options(),
                                          input.positions.options());
  input_params.meta.batch_forward_type = draft_batch_forward_type();
  if (use_block_parallel_rows) {
    expand_block_parallel_sequence_rows(input_params, query_width);
  }
  specBuilder::update_input_params(input_params,
                                   buf,
                                   use_block_parallel_rows ? 1 : query_width,
                                   std::move(buf.out_q_seq_lens),
                                   std::move(buf.out_q_cu_seq_lens),
                                   buf.meta.kv_max_seq_len,
                                   std::move(buf.out_kv_seq_lens),
                                   /*update_block_tables=*/
                                   use_block_parallel_rows);
  specBuilder::update_execution_batch_metadata(
      input_params,
      std::vector<int32_t>(static_cast<size_t>(num_sequences_query),
                           query_width));
  scale_speculative_parallel_token_counts(input_params, query_width);
  // W8X_FAST_QUERY_PREP: Native V4.1 greedy DSpark reads only tokens, positions,
  // host q/kv_seq_lens, and multi_block_tables[0] 鈥?skip dead GPU allocs/H2D!
  static const bool w8x_fast_qprep =
      (std::getenv("XLLM_DSV41_W8X_FAST_QUERY_PREP") != nullptr &&
       std::getenv("XLLM_DSV41_W8X_FAST_QUERY_PREP")[0] == '1');
  if (w8x_fast_qprep && sample_from_anchor() &&
      !input.sampling_params.return_probs &&
      !input.sampling_params.filter_bitmask.defined() &&
      !input.sampling_params.filter_mask.defined() &&
      query_input.token_ids.numel() <= 384 &&
      allow_fast_query_prep(input, query_input)) {
    force_greedy_draft_sampling(query_input.sampling_params);
    query_input.device_tensors_ready = true;
  } else {
    input_params.attention.rebuild_device_buffer(device_);

    torch::TensorOptions idx_options =
        torch::TensorOptions().dtype(torch::kInt).device(device_);
    // Pinned-host + async H2D on prepare_stream_ (the file's idiom), so the copy
    // overlaps instead of a blocking non-pinned transfer every decode step.
    query_input.sampling_params.selected_token_idxes =
        safe_to(specBuilder::make_cpu_int_tensor(selected_idxes),
                idx_options,
                /*non_blocking=*/true);
    query_input.sampling_params.sample_idxes =
        torch::arange(static_cast<int64_t>(selected_idxes.size()), idx_options);
    force_greedy_draft_sampling(query_input.sampling_params);
    repeat_sampling_params(query_input.sampling_params, eff_num_spec);
    query_input.device_tensors_ready = true;
  }
}

KvPushFailureIds DFlashWorkerImpl::write_context_kv(
    const ForwardInput& input,
    const torch::Tensor& context_hidden,
    const torch::Tensor& positions_device,
    const torch::Tensor& new_cache_slots_device) {
  if constexpr (Platform::requires_dflash_kv_push_rejection()) {
    CHECK(options_.kv_cache_transfer_mode() != "PUSH" ||
          input.transfer_kv_infos.empty())
        << "DFlash draft KV PUSH is not implemented for "
        << Platform::type_str();
  }
  CHECK(context_hidden.defined()) << "DFlash context hidden is undefined.";
  CHECK_EQ(context_hidden.dim(), 2) << "DFlash context hidden must be 2D.";
  const bool w6t_pre_sliced_tp8 =
      parallel_args_.tp_group_ != nullptr &&
      parallel_args_.tp_group_->world_size() > 1 &&
      (expected_context_hidden_size_ % parallel_args_.tp_group_->world_size()) == 0 &&
      context_hidden.size(1) ==
          (expected_context_hidden_size_ / parallel_args_.tp_group_->world_size());
  CHECK(context_hidden.size(1) == expected_context_hidden_size_ ||
        w6t_pre_sliced_tp8)
      << "DFlash context hidden size must be hidden_size * "
      << "target_layer_ids.size() (got " << context_hidden.size(1)
      << " vs " << expected_context_hidden_size_ << ").";

  CHECK(context_hidden.device() == device_.unwrap())
      << "DFlash context hidden must already be on the compute device.";

  // Both the target forward that produced context_hidden and this pass run
  // on compute_stream_, so no explicit event dance is needed — the stream
  // orders them. Model methods below use torch ops on the same stream.
  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  CHECK(input.input_params.synchronize_draft_layer())
      << "Failed to wait for Draft Host KV load completion.";

#if defined(USE_MLU) || defined(USE_MUSA)
  // The target's completed layer events must not be recorded by the draft.
  ModelInputParams draft_input_params = input.input_params;
  draft_input_params.parallel.layer_synchronizer.reset();
  const ModelInputParams& context_input_params = draft_input_params;
#else
  const ModelInputParams& context_input_params = input.input_params;
#endif

#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_MUSA)
  // Draft context KV uses one completion event per draft layer, independently
  // of the target's KV push.
  KVTransferCompletion kv_transfers;
  const bool do_draft_push =
      options_.kv_cache_transfer_mode() == "PUSH" &&
      !input.transfer_kv_infos.empty();
  if (do_draft_push) {
#if defined(USE_NPU)
    std::shared_ptr<NPULayerSynchronizerImpl> layer_synchronizer =
        std::make_shared<NPULayerSynchronizerImpl>(
            draft_impl_->context_.get_model_args().n_layers());
    const_cast<ModelInputParams*>(&(input.input_params))
        ->parallel.layer_synchronizer = layer_synchronizer;
#elif defined(USE_MLU)
    std::shared_ptr<MLULayerSynchronizerImpl> layer_synchronizer =
        std::make_shared<MLULayerSynchronizerImpl>(
            draft_impl_->context_.get_model_args().n_layers());
    draft_input_params.parallel.layer_synchronizer = layer_synchronizer;
#elif defined(USE_MUSA)
    std::shared_ptr<MUSALayerSynchronizer> layer_synchronizer =
        std::make_shared<MUSALayerSynchronizer>(
            draft_impl_->context_.get_model_args().n_layers());
    draft_input_params.parallel.layer_synchronizer = layer_synchronizer;
    LOG_FIRST_N(INFO, 4) << "V41_PD_LAYERWISE_PUSH_DRAFT_ACTIVE n_layers="
                         << draft_impl_->context_.get_model_args().n_layers()
                         << " transfers=" << input.transfer_kv_infos.size();
#endif
    // Cancel hook: aborting the layer synchronizer unblocks a push thread
    // spinning in synchronize_layer, so it stops reading source KV blocks,
    // reports its keys as failed, and completes.
    kv_transfers.add(kv_cache_transfer_->push_kv_blocks_async(
                         input.transfer_kv_infos,
                         draft_impl_->context_.get_parallel_args(),
                         layer_synchronizer,
                         /*is_spec_draft=*/true),
                     unique_transfer_request_ids(input.transfer_kv_infos),
                     [layer_synchronizer] { layer_synchronizer->abort(); });
  }
#endif

  ModelOutput scatter_output =
      draft_impl_->write_context_kv(context_hidden,
                                    positions_device,
                                    new_cache_slots_device,
                                    context_input_params);
  // Model returns an empty ModelOutput (hidden_states undefined) when the
  // per-layer completion event fails to record mid-scatter under
  // PD-PUSH transfer. Fail fast instead of silently continuing: subsequent
  // layers won't have been scattered and the PD transfer side would block
  // forever waiting on the missing per-layer event.
  CHECK(scatter_output.hidden_states.defined())
      << "DFlash context-KV scatter failed (layer_synchronizer record_event "
         "returned false); PD-PUSH transfer would deadlock.";

  // Wave 5M-3: When schedule_overlap is OFF, the next step's draft runs on the
  // SAME compute_stream_ (FIFO GPU ordering), so a host synchronize here only
  // stalls the CPU ~0.95ms before returning accepted tokens to the scheduler!
  static const bool wctx_no_sync = []() {
    const char* e = std::getenv("XLLM_DSV41_WCTX_NO_SYNC");
    return (e != nullptr && e[0] == '1' && e[1] == '\0');
  }();
  static const bool wctx_no_sync_batch = []() {
    const char* e = std::getenv("XLLM_DSV41_WCTX_NO_SYNC_BATCH");
    return (e != nullptr && e[0] == '1' && e[1] == '\0');
  }();
  const bool allow_no_sync =
      wctx_no_sync && (wctx_no_sync_batch || input.input_params.meta.num_sequences <= 1);
  if (enable_schedule_overlap() || !allow_no_sync) {
    compute_stream_->synchronize();
  }

#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_MUSA)
  // Wait for the draft KV push (if any) so the source draft cache is not
  // overwritten by the next step while the transfer is still reading it
  // (mirrors step_internal's wait_kv_push()). No-op when no push was issued.
  static const bool pd_xfer_prof = []() {
    const char* e = std::getenv("XLLM_PD_TRANSFER_PROFILE");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  Timer draft_push_wait_t;
  KvPushFailureIds failures = finalize_kv_push_failures(
      kv_transfers,
      input.transfer_kv_infos,
      options_.kv_cache_transfer_mode(),
      options_.instance_role(),
      draft_impl_->context_.get_parallel_args(),
      device_);
  if (pd_xfer_prof && do_draft_push) {
    LOG(INFO) << "[PD_XFER_PROF] mode=PUSH_WAIT ns=SPEC rank="
              << parallel_args_.rank()
              << " tail_wait_ms=" << draft_push_wait_t.elapsed_milliseconds()
              << " transfers=" << input.transfer_kv_infos.size();
  }
  return failures;
#else
  return {};
#endif
}

KvPushFailureIds DFlashWorkerImpl::write_target_context_to_cache(
    const ForwardInput& input,
    const SampleOutput& validate_output) {
  const torch::Tensor& accepted_embeddings = validate_output.embeddings;
  CHECK(accepted_embeddings.defined())
      << "DFlash validate target embeddings are undefined.";
  CHECK_EQ(accepted_embeddings.dim(), 3)
      << "DFlash validate target embeddings must be [batch,width,hidden].";

  torch::Tensor accepted_tokens = validate_output.next_tokens;
  CHECK(accepted_tokens.defined()) << "DFlash accepted tokens are undefined.";
  if (accepted_tokens.scalar_type() != torch::kInt64) {
    accepted_tokens = accepted_tokens.to(torch::kInt64);
  }
  DCHECK(accepted_tokens.is_contiguous())
      << "DFlash accepted tokens must be contiguous (guaranteed by upstream "
         ".to(kCPU) and .to(kInt64) branches); check for stride changes if "
         "this fires.";

  CHECK_EQ(accepted_tokens.dim(), 2)
      << "DFlash accepted tokens must be [batch,width].";
  const int64_t batch_size = accepted_tokens.size(0);
  const int64_t token_width = accepted_tokens.size(1);
  CHECK_EQ(accepted_embeddings.size(0), batch_size)
      << "DFlash accepted token/embedding batch mismatch.";
  CHECK_EQ(accepted_embeddings.size(1), token_width)
      << "DFlash accepted token/embedding width mismatch.";

  specBuilder::DecodeBuildBuffers buf;
  // Accepted-context rows use draft-local token positions and the draft's own
  // pool. Keep the shared input unchanged for target verification, and copy it
  // only when MRoPE normalization or replicated block-table expansion is
  // needed.
  const bool needs_position_normalization =
      input.positions_host.defined() &&
      dflash_detail::is_mrope_context_positions(
          input.positions_host, input.input_params.meta.num_sequences);
  const int64_t replicated_block_pages = draft_replicated_block_pages();
  std::optional<ForwardInput> processed_draft_input;
  if (needs_position_normalization || replicated_block_pages > 1) {
    processed_draft_input.emplace(input);
    normalize_draft_decode_positions(*processed_draft_input);
    if (replicated_block_pages > 1) {
      expand_draft_block_tables(processed_draft_input->input_params);
    }
  }
  const ForwardInput& draft_input =
      processed_draft_input.has_value() ? *processed_draft_input : input;
  std::vector<int64_t> accepted_idxes = build_accepted_context_rows(
      draft_input, accepted_tokens, options_.block_size(), buf);
  static const bool wctx_c1_fast = []() {
    const char* e = std::getenv("XLLM_DSV41_WCTX_C1_FAST");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  bool is_contig_prefix = wctx_c1_fast && batch_size == 1 &&
                          !accepted_idxes.empty() &&
                          accepted_idxes.size() <= 16;
  if (is_contig_prefix) {
    for (size_t i = 0; i < accepted_idxes.size(); ++i) {
      if (accepted_idxes[i] != static_cast<int64_t>(i)) {
        is_contig_prefix = false;
        break;
      }
    }
  }
  torch::Tensor flat_embeddings = accepted_embeddings.reshape(
      {batch_size * token_width, accepted_embeddings.size(/*dim=*/2)});
  torch::Tensor context_hidden;
  torch::Tensor positions_device;
  torch::Tensor new_cache_slots_device;
  if (is_contig_prefix) {
    // Wave 5O-2: Zero musaHostAlloc, zero index_select, zero prepare_stream_ event!
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    const int64_t n_acc = static_cast<int64_t>(accepted_idxes.size());
    context_hidden = flat_embeddings.narrow(0, 0, n_acc);
    struct WctxPinRing {
      torch::Tensor slots[4];
      uint32_t seq = 0;
    };
    static std::mutex wctx_pin_mu;
    static std::unordered_map<int32_t, WctxPinRing> wctx_pin_map;
    torch::Tensor packed_dev;
    {
      std::lock_guard<std::mutex> lk(wctx_pin_mu);
      auto& ring = wctx_pin_map[device_.index()];
      auto& pin = ring.slots[(ring.seq++) & 3u];
      if (!pin.defined()) {
        pin = torch::empty({2, 16},
                           torch::TensorOptions()
                               .dtype(torch::kInt32)
                               .device(torch::kCPU)
                               .pinned_memory(true));
      }
      int32_t* p = pin.data_ptr<int32_t>();
      std::memcpy(p, buf.out_positions.data(), static_cast<size_t>(n_acc) * sizeof(int32_t));
      std::memcpy(p + 16, buf.out_new_cache_slots.data(), static_cast<size_t>(n_acc) * sizeof(int32_t));
      packed_dev = pin.to(device_.unwrap(), /*non_blocking=*/true);
    }
    positions_device = packed_dev.select(0, 0).narrow(0, 0, n_acc);
    new_cache_slots_device = packed_dev.select(0, 1).narrow(0, 0, n_acc);
    LOG_FIRST_N(INFO, 2) << "V41_W5O_WCTX_C1_FAST_ACTIVE n_acc=" << n_acc;
  } else if (util::get_bool_env("XLLM_DSV41_WCTX_BATCH_RING", true) &&
             wctx_c1_fast && !accepted_idxes.empty() &&
             accepted_idxes.size() <= 256) {
    // W6A: 8-slot pinned ring buffer for B>1 wctx (eliminates 3 blocking H2D syncs/step!)
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    const int64_t n_acc = static_cast<int64_t>(accepted_idxes.size());
    struct WctxBatchPinRing {
      torch::Tensor idx_slots[8];
      torch::Tensor ps_slots[8];
      uint32_t seq = 0;
    };
    static std::mutex wctx_bpin_mu;
    static std::unordered_map<int32_t, WctxBatchPinRing> wctx_bpin_map;
    torch::Tensor idx_dev, ps_dev;
    {
      std::lock_guard<std::mutex> lk(wctx_bpin_mu);
      auto& ring = wctx_bpin_map[device_.index()];
      const uint32_t slot = (ring.seq++) & 7u;
      auto& ipin = ring.idx_slots[slot];
      auto& pspin = ring.ps_slots[slot];
      if (!ipin.defined()) {
        ipin = torch::empty({256},
                            torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true));
        pspin = torch::empty({2, 256},
                             torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true));
      }
      std::memcpy(ipin.data_ptr<int64_t>(), accepted_idxes.data(), static_cast<size_t>(n_acc) * sizeof(int64_t));
      int32_t* p = pspin.data_ptr<int32_t>();
      std::memcpy(p, buf.out_positions.data(), static_cast<size_t>(n_acc) * sizeof(int32_t));
      std::memcpy(p + 256, buf.out_new_cache_slots.data(), static_cast<size_t>(n_acc) * sizeof(int32_t));
      idx_dev = ipin.narrow(0, 0, n_acc).to(device_.unwrap(), /*non_blocking=*/true);
      ps_dev = pspin.to(device_.unwrap(), /*non_blocking=*/true);
    }
    // W6T3_SLICE_BEFORE_INDEX_SELECT: on TP8, slice local 1920 cols BEFORE index_select (8x less gather BW!)
    static const bool w6t_fast_wctx_stage =
        util::get_bool_env("XLLM_DSV41_W6T_FAST_WCTX_STAGE", false);
    const bool slice_tp8_local =
        w6t_fast_wctx_stage &&
        util::get_bool_env("XLLM_DSV41_W5T_TP8_WCTX_PROJ", false) &&
        util::get_bool_env("XLLM_DSV41_W6S_FAST_WCTX", false) &&
        parallel_args_.tp_group_ != nullptr &&
        parallel_args_.tp_group_->world_size() == 8 &&
        flat_embeddings.size(1) == 15360 && n_acc <= (util::get_bool_env("XLLM_DSV41_W7A_UNLOCK_M96", false) ? 96 : 24);
    if (slice_tp8_local) {
      const int64_t k_loc = 1920;
      const int64_t off = parallel_args_.tp_group_->rank() * k_loc;
      context_hidden = flat_embeddings.narrow(1, off, k_loc).index_select(/*dim=*/0, idx_dev);
      LOG_FIRST_N(INFO, 2) << "V41_W6T_WCTX_SLICE8X_GATHER_ACTIVE n_acc=" << n_acc;
    } else {
      context_hidden = flat_embeddings.index_select(/*dim=*/0, idx_dev);
    }
    positions_device = ps_dev.select(0, 0).narrow(0, 0, n_acc);
    new_cache_slots_device = ps_dev.select(0, 1).narrow(0, 0, n_acc);
    LOG_FIRST_N(INFO, 2) << "V41_W5R_WCTX_BATCH_RING_ACTIVE n_acc=" << n_acc;
  } else {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    torch::Tensor host_idx = torch::tensor(
        accepted_idxes,
        torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU));
    torch::Tensor accepted_index = safe_to(
        host_idx,
        torch::TensorOptions().dtype(torch::kLong).device(accepted_embeddings.device()),
        /*non_blocking=*/false);
    context_hidden = flat_embeddings.index_select(/*dim=*/0, accepted_index);
    positions_device = cpu_int_vec_to_device(buf.out_positions, device_);
    new_cache_slots_device =
        cpu_int_vec_to_device(buf.out_new_cache_slots, device_);
  }
  KvPushFailureIds failures = write_context_kv(
      draft_input, context_hidden, positions_device, new_cache_slots_device);
  CHECK(!input.input_params.embedding.embedding_ids.empty())
      << "DFlash target context cache write requires embedding ids";
  {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    embedding_cache_->write_target_context(
        input.input_params.embedding.embedding_ids,
        input.input_params.embedding.request_ids,
        validate_output.next_tokens,
        validate_output.embeddings,
        static_cast<int32_t>(std::max<int64_t>(0, token_width - 1)));
  }
  return failures;
}

// -----------------------------------------------------------------------------
// Adaptive-speculative helpers (DFlash + DSpark).
// -----------------------------------------------------------------------------

std::vector<int32_t> DFlashWorkerImpl::compute_adaptive_prefix_lengths(
    const DraftBlock& draft_block,
    const ForwardInput& input) {
  // The current Qwen3.8 GDN spec-verify kernel requires a uniform validation
  // width.  Keep DFlash adaptive pruning off for hybrid targets until the
  // generic varlen builder carries the same recurrent checkpoint contract as
  // MTP's specialized path.
  if (target_is_hybrid_recurrent_) {
    return {};
  }
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  if (adaptive_spec_controller_ == nullptr ||
      !adaptive_spec_controller_->enabled()) {
    return {};
  }
  // Prefer the trained ConfidenceHead output when present (DSpark); otherwise
  // fall back to sampler-gathered proposal probs (DFlash / DSpark without a
  // confidence head).
  //
  // Both signals are per-step conditional accept probabilities: c_k =
  // P(step k accepted | prefix accepted). ConfidenceHead simply replaces
  // proposal probs as a better-trained estimator of the same quantity. The
  // controller chain-rule multiplies them to obtain path probs
  // a_{r,j} = ∏ c_i (paper Section 3.2.2 Algorithm 1). Same code path for
  // both signal sources.
  //
  // Note (DSpark v1): the ConfidenceHead is loaded from the released
  // checkpoint but is *not* STS-calibrated yet (paper Section 3.2.1 "Post-hoc
  // Calibration"). Raw sigmoid confidence is overconfident, so the cumulative
  // product decays incorrectly at longer block sizes and can over-prune.
  // DSPARK_CONFIDENCE_TEMPERATURE (see qwen3_dspark.h) offers a single
  // temperature knob to approximate STS until we ship a proper offline
  // per-position calibration table.
  torch::Tensor probs_for_controller =
      draft_block.confidence_probs.defined()
          ? draft_block.confidence_probs
          : draft_block.proposal.draft_probs().value_or(torch::Tensor());
  if (!probs_for_controller.defined()) {
    return {};
  }
  if (probs_for_controller.dim() != 2 ||
      probs_for_controller.size(1) != num_speculative_tokens) {
    LOG(WARNING) << "Adaptive: unexpected probs shape "
                 << probs_for_controller.sizes()
                 << " — falling back to full width.";
    return {};
  }

  const int32_t batch_size = input.input_params.meta.num_sequences;
  std::vector<double> per_seq_kv_lens(static_cast<size_t>(batch_size), 0.0);
  const Slice<int32_t> kv_seq_lens =
      input.input_params.attention.host.kv_seq_lens;
  for (int32_t i = 0; i < batch_size; ++i) {
    per_seq_kv_lens[static_cast<size_t>(i)] = static_cast<double>(
        specBuilder::calc_kv_len(kv_seq_lens, i, /*offset=*/0));
  }

  std::vector<int32_t> prefix_lengths =
      adaptive_spec_controller_->select_pruned_prefix_lengths(
          probs_for_controller,
          /*full_draft_time_ms=*/0.0,
          per_seq_kv_lens);
  return prefix_lengths;
}

void DFlashWorkerImpl::apply_per_seq_varlen_prune(
    const ForwardInput& input,
    ForwardInput& validate_input,
    const std::vector<int32_t>& per_seq_val_tokens) {
  const int32_t num_sequences = input.input_params.meta.num_sequences;
  CHECK_EQ(static_cast<int32_t>(per_seq_val_tokens.size()), num_sequences);
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  ForwardInput prepared_input = input;
  prepared_input.metadata_ready_event.reset();
  ForwardInput new_validate;
  SpeculativeWorkerImpl::prepare_validate_inputs(
      prepared_input, new_validate, per_seq_val_tokens);
  new_validate.input_params.embedding.input_embedding = torch::Tensor();
  record_metadata_ready_event(*prepare_stream_, new_validate);
  validate_input = std::move(new_validate);
}

void DFlashWorkerImpl::record_validate_metrics(
    SampleOutput& val_output,
    const std::vector<int32_t>& per_seq_val_tokens) const {
  if (!val_output.next_tokens.defined() || val_output.next_tokens.dim() != 2 ||
      val_output.next_tokens.numel() == 0) {
    return;
  }
  const int32_t batch_size =
      static_cast<int32_t>(val_output.next_tokens.size(0));
  const int32_t width = static_cast<int32_t>(val_output.next_tokens.size(1));
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  if (num_speculative_tokens <= 0 || width < 2) {
    return;
  }
  CHECK(val_output.next_tokens.device().is_cpu())
      << "record_validate_metrics expects next_tokens already on CPU to avoid "
         "a blocking device sync on the hot path";
  const bool have_per_seq = !per_seq_val_tokens.empty();
  if (have_per_seq) {
    CHECK_EQ(per_seq_val_tokens.size(), static_cast<size_t>(batch_size))
        << "per_seq_val_tokens size mismatch with next_tokens batch";
  }

  std::vector<int32_t> proposed_tokens(static_cast<size_t>(batch_size));
  torch::Tensor next_tokens_cpu =
      val_output.next_tokens.to(torch::kInt64).contiguous();
  const int64_t* token_data = next_tokens_cpu.const_data_ptr<int64_t>();
  c10::SmallVector<int64_t, 8> accepted_per_position(
      static_cast<size_t>(num_speculative_tokens), 0);
  for (int32_t seq_id = 0; seq_id < batch_size; ++seq_id) {
    // seq_width = target-side validate width for this seq (anchor + drafts).
    // Under adaptive per-seq varlen prune it is per_seq_val_tokens[i], else
    // the full dense width.
    int32_t seq_width = width;
    if (have_per_seq) {
      // lo=1: a controller prefix=0 decision yields per_seq_val_tokens[i]==1
      // (bonus only, zero drafts). Clamping to 1 gives prefix_len=0 so a
      // fully-pruned seq contributes no draft/accept counts; clamping to 2
      // would fabricate one phantom draft + one phantom accept.
      seq_width = std::clamp(per_seq_val_tokens[static_cast<size_t>(seq_id)],
                             /*lo=*/1,
                             /*hi=*/width);
    }
    // Drafts attempted for this seq = seq_width - 1 (bonus column excluded).
    const int32_t prefix_len = seq_width - 1;
    proposed_tokens[static_cast<size_t>(seq_id)] = prefix_len;

    // next_tokens column 0 is the token committed by the target; accepted
    // draft position i is represented by column i + 1. Walk the complete
    // per-seq output (draft prefix plus target bonus/replacement), then remove
    // that guaranteed first token. Padding past seq_width is ignored.
    const int64_t row_offset =
        static_cast<int64_t>(seq_id) * static_cast<int64_t>(width);
    int32_t emitted_len = 0;
    for (int32_t token_idx = 0; token_idx < seq_width; ++token_idx) {
      if (token_data[row_offset + token_idx] < 0) {
        break;
      }
      ++emitted_len;
    }
    // W8N_FIX_METRICS_POS_CLAMP
    const int32_t accepted = std::min(prefix_len, std::max(emitted_len - 1, 0));
    const int32_t lim_pos = std::min(accepted, num_speculative_tokens);
    for (int32_t position = 0; position < lim_pos; ++position) {
      ++accepted_per_position[static_cast<size_t>(position)];
    }
  }
  val_output.speculative_token_stats = calculate_block_speculative_token_stats(
      val_output.next_tokens, proposed_tokens);
  int64_t num_draft_tokens = 0;
  int64_t accepted_count = 0;
  for (const SpeculativeTokenStats& stats :
       val_output.speculative_token_stats) {
    num_draft_tokens += stats.proposed_tokens;
    accepted_count += stats.accepted_tokens;
  }
  for (int32_t position = 0; position < num_speculative_tokens; ++position) {
    MULTI_COUNTER_ADD(
        speculative_num_accepted_tokens_per_pos,
        speculative_position_labels_[static_cast<size_t>(position)],
        accepted_per_position[static_cast<size_t>(position)]);
  }
  // W8W_POS_AR_EXT12
  static const bool w8_pos_ar = (std::getenv("XLLM_V41_W8_XRAY") != nullptr && std::getenv("XLLM_V41_W8_XRAY")[0] == '1');
  if (w8_pos_ar && width > 1 && width <= 13) {
    static int64_t tot_seqs = 0;
    static int64_t pos_cnt[12] = {};
    const int32_t k_obs = std::min<int32_t>(width - 1, 12);
    tot_seqs += batch_size;
    for (int32_t seq_id = 0; seq_id < batch_size; ++seq_id) {
      const int64_t row_off = static_cast<int64_t>(seq_id) * static_cast<int64_t>(width);
      int32_t emitted = 0;
      for (int32_t ti = 0; ti < width; ++ti) {
        if (token_data[row_off + ti] < 0) break;
        ++emitted;
      }
      const int32_t acc = std::min(k_obs, std::max(emitted - 1, 0));
      for (int32_t p = 0; p < acc; ++p) pos_cnt[p] += 1;
    }
    if ((tot_seqs % 250) < batch_size && tot_seqs > 0) {
      // W8X_POS_AR_ALL9
      double sum_acc = 0.0;
      double r[12] = {};
      for (int32_t p = 0; p < 9; ++p) {
        r[p] = static_cast<double>(pos_cnt[p]) / static_cast<double>(tot_seqs);
        sum_acc += r[p];
      }
      LOG(INFO) << "V41_W8_POS_AR seqs=" << tot_seqs
                << " K=" << k_obs
                << " p0=" << (r[0] * 100.0) << "%"
                << " p1=" << (r[1] * 100.0) << "%"
                << " p2=" << (r[2] * 100.0) << "%"
                << " p3=" << (r[3] * 100.0) << "%"
                << " p4=" << (r[4] * 100.0) << "%"
                << " p5=" << (r[5] * 100.0) << "%"
                << " p6=" << (r[6] * 100.0) << "%"
                << " p7=" << (r[7] * 100.0) << "%"
                << " p8=" << (r[8] * 100.0) << "%"
                << " mean_tok=" << (1.0 + sum_acc);
    }
  }
  COUNTER_ADD(speculative_num_draft_tokens_total, num_draft_tokens);
  COUNTER_ADD(speculative_num_accepted_tokens_total, accepted_count);
}

}  // namespace xllm
