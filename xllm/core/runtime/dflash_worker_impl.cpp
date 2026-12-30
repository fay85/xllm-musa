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

#include "core/runtime/dflash_worker_impl.h"

#include <c10/util/SmallVector.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/instance_role_util.h"
#include "core/common/metrics.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_sampling_input.h"
#include "core/framework/parallel_state/parallel_state.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/layers/common/attention_metadata.h"
#include "core/layers/common/attention_metadata_builder.h"
#include "core/layers/common/kv_shard_batch_metadata.h"
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_MUSA)
#include "core/framework/kv_cache_transfer/kv_transfer_completion.h"
#include "core/framework/kv_cache_transfer/mooncake_kv_cache_transfer.h"
#endif
#if defined(USE_NPU)
#include "core/kernels/npu/utils.h"
#include "core/layers/npu_torch/deepseek_sparse_attention.h"
#endif
#include "core/framework/batch/decode_input_builder.h"
#include "core/framework/speculative/draft_config.h"
#include "core/framework/speculative/rejection_sampler.h"
#include "core/platform/platform.h"
#include "core/runtime/dflash/dflash_context_positions.h"
#include "core/runtime/json_object_decode_adapter.h"
#include "core/runtime/llm_worker_impl.h"
#include "core/runtime/params_utils.h"
#include "core/util/json_reader.h"
#include "core/util/model_config_utils.h"
#include "core/util/tensor_helper.h"
#include "core/util/timer.h"
#include "core/util/utils.h"

namespace xllm {
namespace {

void reset_draft_model_metadata(ModelInputParams& input_params) {
  input_params.meta.num_speculative_tokens = 0;
  input_params.clear_linear_attention_state();
  input_params.num_accepted_tokens = torch::Tensor();
  input_params.num_accepted_tokens_host.clear();
  // Attention metadata is model-owned: DeepSeek-V4 bakes DSA group layout and
  // sparse tiling values such as ori_win_left into opaque tensors. A draft
  // input copied from the target must rebuild those tensors for draft geometry.
  input_params.attn_metadata.reset();
}

runtime::Options draft_options(const runtime::Options& options,
                               bool enable_dflash_xfia) {
  runtime::Options opts = options;
  opts.enable_schedule_overlap(false)
      .backend("llm")
      .is_draft_engine(true)
      .enable_dflash_xfia(enable_dflash_xfia)
      .enable_graph_aux_hidden_states(false);
  return opts;
}

std::pair<ParallelArgs, runtime::Options> resolve_draft_worker_config(
    const ParallelArgs& target_parallel_args,
    const torch::Device& device,
    const runtime::Options& options) {
  bool npu_v41_dspark_cp_independent = false;
  if (target_parallel_args.cp_size() > 1) {
    bool supports_cp = false;
    if (Platform::is_npu() || Platform::is_mlu()) {
      const auto& algorithm = options.speculative_algorithm();
      const auto& model_impl = ModelConfig::get_instance().model_impl();
      const std::string model_type =
          util::get_model_type(options.model_path(), options.backend());
      supports_cp =
          SpeculativeConfig::is_glm5_next_dflash2(model_type, algorithm);
      if (Platform::is_npu()) {
        npu_v41_dspark_cp_independent =
            SpeculativeConfig::is_dspark_algorithm(algorithm) &&
            util::is_deepseek_v41_family_model_type(model_type);
        supports_cp |= npu_v41_dspark_cp_independent ||
                       util::is_deepseek_v4_model_type(model_type) ||
                       SpeculativeConfig::is_glm_moe_dsa_dflash2(
                           model_type, algorithm, model_impl);
      } else {
        supports_cp |= !ModelConfig::is_python_model_impl(model_impl) &&
                       util::is_deepseek_v41_model_type(model_type) &&
                       SpeculativeConfig::is_dspark_algorithm(algorithm);
      }
    }
    CHECK(supports_cp)
        << "Block-diffusion speculative decoding does not support "
           "context parallelism (cp_size > 1).";
  }

  auto draft_parallel_args = target_parallel_args;
  auto resolved_options =
      draft_options(options, enable_dflash_proposal_xfia(device, options));
  if (Platform::uses_cp_independent_tp_for_block_diffusion_draft() ||
      npu_v41_dspark_cp_independent) {
    if (target_parallel_args.cp_size() > 1) {
      draft_parallel_args = parallel_state::get_cp_independent_tp_parallel_args(
          target_parallel_args);
      if (!SpeculativeConfig::is_dspark_algorithm(
              options.speculative_algorithm()) &&
          draft_parallel_args.lm_head_group_ == nullptr) {
        draft_parallel_args.lm_head_group_ = target_parallel_args.tp_group_;
      }
    }
    resolved_options.cp_size(draft_parallel_args.cp_size())
        .tp_size(draft_parallel_args.tp_size());
  }
  LOG(INFO) << "Draft parallel layout: algorithm="
            << options.speculative_algorithm()
            << ", rank=" << draft_parallel_args.rank()
            << ", target_cp=" << target_parallel_args.cp_size()
            << ", target_tp=" << target_parallel_args.tp_size()
            << ", draft_cp=" << draft_parallel_args.cp_size()
            << ", draft_tp=" << draft_parallel_args.tp_size()
            << ", draft_tp_group_size="
            << (draft_parallel_args.tp_group_ != nullptr
                    ? draft_parallel_args.tp_group_->world_size()
                    : 1);
  return {std::move(draft_parallel_args), std::move(resolved_options)};
}

}  // namespace

namespace dflash_detail {

// Stage a host int32 vector to `device` on the caller's active stream.
torch::Tensor cpu_int_vec_to_device(const std::vector<int32_t>& values,
                                    const Device& device) {
  return safe_to(
      make_pinned_cpu_tensor(values),
      torch::TensorOptions().dtype(torch::kInt).device(device.unwrap()),
      /*non_blocking=*/true);
}

}  // namespace dflash_detail

namespace {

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

// Rebuilds the [B] plain-RoPE decode base positions (kv_len - 1) shared by the
// synchronous and asynchronous decode paths. MRoPE axis rows carry a request
// delta, so the KV lengths are the only authoritative source.
std::vector<int32_t> rebuild_decode_base_positions(
    const ModelInputParams& input_params) {
  const int32_t num_sequences = input_params.meta.num_sequences;
  std::vector<int32_t> positions;
  positions.reserve(static_cast<size_t>(num_sequences));
  for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    const int32_t kv_len = calc_kv_len(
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
  // CPU-only scratch tensor consumed by make_decode_batch_context; never
  // H2D-transferred.
  input.positions_host =
      make_cpu_tensor(rebuild_decode_base_positions(input.input_params));
}

std::vector<int64_t> build_accepted_context_rows(
    const ForwardInput& input,
    const torch::Tensor& accepted_tokens_cpu,
    int32_t block_size,
    DecodeBuildBuffers& buf,
    bool use_swa_slots,
    const std::vector<int32_t>* base_positions_override = nullptr) {
  const int32_t batch_size = static_cast<int32_t>(accepted_tokens_cpu.size(0));
  const int32_t token_width = static_cast<int32_t>(accepted_tokens_cpu.size(1));
  CHECK_EQ(input.input_params.meta.num_sequences, batch_size)
      << "DFlash accepted token batch mismatch.";

  DecodeBatchContext row_ctx = make_decode_batch_context(input, use_swa_slots);
  if (base_positions_override != nullptr) {
    row_ctx.num_rope_axes = 1;
    row_ctx.positions = {base_positions_override->data(),
                         base_positions_override->size()};
  }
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

      DecodeTokenInput row;
      row.req_id = seq_id;
      row.position_offset = token_idx;
      row.append_token = false;
      row.append_kv_len = false;
      append_decode_token(row_ctx, row, block_size, buf);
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
  if (!SpeculativeConfig::is_dflash_family(options.speculative_algorithm())) {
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
          options.instance_role() == InstanceRole::DECODE);
}

// The target worker type must flow through to the speculative composite: a
// VLM target built as the LLM worker keeps the text-only model bridge, so its
// executor never creates the multimodal pipeline and image requests silently
// lose their embeddings. Text-only deployments pass WorkerType::LLM explicitly.
std::optional<ForwardOutput> DFlashWorkerImpl::run_forward(
    WorkerImpl& worker,
    const ForwardInput& input) {
  ForwardInput prepared;
  Stream& prep_stream =
      use_single_stream_spec_prepare() ? *compute_stream_ : *prepare_stream_;
  worker.prepare_work_before_execute_on_stream(input, prepared, prep_stream);
  return worker.execute_no_sync_on_stream(prepared, *compute_stream_);
}

DFlashWorkerImpl::DFlashWorkerImpl(const ParallelArgs& parallel_args,
                                   const torch::Device& device,
                                   const runtime::Options& options,
                                   WorkerType worker_type)
    : DraftModelSpecWorkerImpl(
          parallel_args,
          device,
          options,
          resolve_draft_worker_config(parallel_args, device, options),
          worker_type) {
  const auto& groups = draft_impl_->get_parallel_args();
  sampling_process_group_ =
      groups.tp_group_ ? groups.tp_group_ : groups.process_group_;
  const auto& draft = draft_impl_->get_options();
  const int64_t query_width = SpeculativeConfig::num_decode_tokens_per_req(
      draft.num_speculative_tokens(),
      draft.speculative_algorithm(),
      draft.is_draft_engine());
  CHECK_GT(query_width, 0);
  CHECK_LE(query_width, std::numeric_limits<int32_t>::max());
  draft_query_width_ = static_cast<int32_t>(query_width);
  const bool python_dflash =
      SpeculativeConfig::is_dflash_algorithm(options.speculative_algorithm()) &&
      Platform::is_npu() &&
      ModelConfig::is_python_model_impl(
          ModelConfig::get_instance().model_impl());
  async_output_enabled_ = python_dflash && enable_schedule_overlap();
  proposal_xfia_enabled_ = enable_dflash_proposal_xfia(device, options);
  // Python block-query graphs need proposal metadata on non-XFIA NPUs too.
  proposal_attention_enabled_ =
      proposal_xfia_enabled_ ||
      (Platform::is_npu() && ModelConfig::is_python_model_impl(
                                 ModelConfig::get_instance().model_impl()));
  draft_prelaunch_enabled_for_init_ =
      async_output_enabled_ && proposal_xfia_enabled_ &&
      parallel_args.kv_split_size_effective() == 1;
}

DFlashWorkerImpl::~DFlashWorkerImpl() { retire_async_output(); }

void DFlashWorkerImpl::apply_target_model_overrides(ModelArgs& args) const {
  // Python MoE capacity is sized from ModelArgs and must accommodate the
  // complete verification width even for block-diffusion drafts.
  args.num_speculative_tokens(options_.num_speculative_tokens());
}

void DFlashWorkerImpl::apply_draft_model_overrides(ModelArgs& args) const {
  const auto& draft_options = draft_impl_->get_options();
  configure_block_diffusion_draft(args,
                                  draft_options.speculative_algorithm(),
                                  draft_options.num_speculative_tokens());
}

void DFlashWorkerImpl::on_target_model_loaded() {
  target_is_hybrid_recurrent_ =
      has_linear_attention_layers(context_.get_model_args());
#if defined(USE_NPU)
  if (target_is_hybrid_recurrent_ &&
      SpeculativeConfig::is_dflash2_algorithm(
          draft_impl_->get_options().speculative_algorithm())) {
    CHECK(is_pd_prefill_role(options_) ||
          ::xllm::ExecutionConfig::get_instance().enable_graph())
        << "DFlash2 with a hybrid recurrent target requires ACL Graph: the "
           "expanded spec-verify replay path preserves the accepted GDN "
           "checkpoint, while eager validation is not lossless.";
  }
#endif
  const auto& target_args = context_.get_model_args();
  if (Platform::is_musa() && options_.backend() == "vlm" &&
      SpeculativeConfig::is_dspark_algorithm(
          options_.speculative_algorithm()) &&
      ModelConfig::is_python_v2_model_impl(
          ModelConfig::get_instance().model_impl()) &&
      util::is_deepseek_v41_model_type(target_args.model_type())) {
    // The DSV4.1 DSpark draft requires block-query proposal metadata in both
    // native and Python-v2 stage dispatch.
    proposal_attention_enabled_ = true;
  }
  const int64_t num_target_layers =
      static_cast<int64_t>(target_args.layers_to_capture().size());
  CHECK_GT(num_target_layers, 0)
      << "Block-diffusion draft config requires dspark_target_layer_ids, "
         "target_layer_ids, dflash_config.target_layer_ids, or "
         "aux_hidden_state_layer_ids.";
  expected_context_hidden_size_ =
      static_cast<int64_t>(target_args.hidden_size()) * num_target_layers;
}

void DFlashWorkerImpl::on_draft_model_loaded(
    const std::string& model_weights_path) {
  const auto& draft_options = draft_impl_->get_options();
  const auto& algorithm = draft_options.speculative_algorithm();
  JsonReader reader;
  const std::string config_path = model_weights_path + "/config.json";
  CHECK(reader.parse(config_path))
      << "Failed to parse block-diffusion draft config: " << config_path;
  const int32_t mask_token_id = read_mask_token_id(reader);
  CHECK_GE(mask_token_id, 0)
      << "Block-diffusion draft config requires mask_token_id, "
         "dflash_config.mask_token_id, dspark_noise_token_id, "
         "text_config.dspark_noise_token_id, or text_config.mask_token_id.";

  const ModelArgs& draft_args = draft_impl_->context_.get_model_args();
  const int64_t draft_vocab_size = draft_args.vocab_size();
  CHECK_LT(mask_token_id, draft_vocab_size)
      << "Block-diffusion mask_token_id (" << mask_token_id
      << ") must be < draft vocab_size (" << draft_vocab_size << ").";
  if (options_.enable_probabilistic_draft()) {
    const int64_t target_vocab_size = context_.get_model_args().vocab_size();
    CHECK_EQ(draft_vocab_size, target_vocab_size)
        << "enable_probabilistic_draft requires the draft vocab ("
        << draft_vocab_size << ") to equal the target vocab ("
        << target_vocab_size << ").";
  }

  mask_token_id_ = mask_token_id;

  if (proposal_attention_enabled_ &&
      SpeculativeConfig::is_dflash_family(algorithm)) {
    draft_prelaunch_enabled_for_init_ =
        draft_prelaunch_enabled_for_init_ &&
        draft_impl_->supports_device_only_decode_inputs();
    proposal_xfia_enabled_ = draft_prelaunch_enabled_for_init_;
    draft_impl_->set_device_only_decode_inputs(proposal_xfia_enabled_);
    LOG(INFO) << "DFlash device-only/prelaunch enabled="
              << draft_prelaunch_enabled_for_init_;
  }
}

std::optional<ForwardOutput> DFlashWorkerImpl::step_empty(
    const ForwardInput& input) {
  commit_pending_context();
  if (!input.input_params.meta.batch_forward_type.is_decode()) {
    std::optional<ForwardOutput> output = run_forward(*impl_, input);
    // Active prefill ranks write the draft context KV without a draft forward.
    // Keep idle ranks symmetric: a draft MoE forward here would enter EP
    // collectives that active ranks never join and deadlock the whole group.
    // Sync the target forward before its staged input can be reused.
    compute_stream_->synchronize();
    if (output.has_value()) {
      output->sample_output.embeddings = torch::Tensor();
      output->sample_output.selected_embeddings = torch::Tensor();
    }
    return output;
  }

  // Idle ranks still use the active ranks' draft width for DP token counts.
  // Their local query geometry follows the draft's dummy input contract.
  const int32_t draft_width = draft_query_width_;
  const bool use_block_parallel_rows = uses_block_parallel_draft_decode();
  ForwardInput query_input = make_llm_draft_input(input);
  reset_draft_model_metadata(query_input.input_params);
  query_input.input_params.uses_windowed_kv_cache = draft_swa_cache_enabled_;
  query_input.input_params.use_dflash_proposal_attention =
      input.input_params.use_dflash_proposal_attention ||
      (proposal_attention_enabled_ && !input.input_params.meta.is_graph_warmup);
  query_input.input_params.meta.batch_forward_type = draft_batch_forward_type();
  if (draft_impl_->context_.get_model_args().dummy_token_count() == 1) {
    // The metadata builder uses zero query length to materialize a dummy row.
    query_input.input_params.meta.q_max_seq_len = 0;
  } else {
    query_input.input_params.meta.q_max_seq_len =
        use_block_parallel_rows ? 1 : draft_width;
  }
  if (use_block_parallel_rows) {
    auto& meta = query_input.input_params.meta;
    meta.num_sequences *= draft_width;
    if (meta.actual_num_sequences > 0) {
      meta.actual_num_sequences *= draft_width;
    }
  }
  scale_speculative_parallel_token_counts(query_input.input_params,
                                          draft_width);
  if (!draft_swa_cache_enabled_) {
    expand_draft_block_tables(query_input.input_params);
  } else if (query_input.input_params.host_block_tables.contains(
                 BlockType::SWA)) {
    auto& params = query_input.input_params;
    expand_draft_block_tables(params);
    params.attention.host.block_tables =
        params.host_block_tables.at(BlockType::SWA);
    params.attention.device.block_tables =
        params.attention.host.block_tables.to(device_.unwrap(),
                                              /*non_blocking=*/true);
  }
  // Warmup only: prime the draft; its output is unused. Keep it alive until the
  // sync below so the no-sync draft input is not freed while the target forward
  // launched next can reuse the buffer.
  std::optional<ForwardOutput> draft_output =
      run_forward(*draft_impl_, query_input);

  ForwardInput validate_input = input;
  validate_input.input_params.use_dflash_proposal_attention = false;
  validate_input.input_params.sampling.reset();
  scale_speculative_parallel_token_counts(
      validate_input.input_params, options_.num_speculative_tokens() + 1);
  auto& meta = validate_input.input_params.meta;
  meta.num_speculative_tokens = options_.num_speculative_tokens();
  if (target_is_hybrid_recurrent_) {
    meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
  }
  ForwardOutput output = run_forward(*impl_, validate_input).value();
  finish_empty_decode(input, output, draft_output);
  output.sample_output.embeddings = torch::Tensor();
  output.sample_output.selected_embeddings = torch::Tensor();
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
  idle_decode_output_.retained_inputs =
      std::exchange(output.retained_inputs, {});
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
  const bool cache_only_prefill = should_use_cache_only_prefill(input);
  Timer target_timer;
  ForwardInput processed_target_input;
  impl_->prepare_work_before_execute_on_stream(
      input, processed_target_input, *prepare_stream_);
  auto& params = processed_target_input.input_params;
  params.dsv41_cache_only_prefill = cache_only_prefill;
  params.keep_cp_aux_in_gather_order =
      options_.cp_size() > 1 && params.meta.batch_forward_type.no_decode() &&
      SpeculativeConfig::is_glm_moe_dsa_dflash2(
          impl_->context_.get_model_args().model_type(),
          options_.speculative_algorithm(),
          ModelConfig::get_instance().model_impl());
  ForwardOutput output =
      impl_->execute_no_sync_on_stream(processed_target_input, *compute_stream_)
          .value();
  COUNTER_ADD(speculative_execution_latency_seconds_target,
              target_timer.elapsed_seconds());

  const torch::Tensor& embeddings = output.sample_output.embeddings;
  torch::Tensor restore_index = std::move(output.aux_hidden_restore_index);
  bool is_compact_prefill_tail = false;
  int64_t full_prefill_tokens = embeddings.defined() ? embeddings.size(0) : 0;
  bool write_context_kv_synced_pd_prefill = false;
  if (!cache_only_prefill && embeddings.defined() && embeddings.size(0) > 0) {
    torch::Tensor wkv_emb = embeddings;
    torch::Tensor wkv_pos = processed_target_input.positions;
    torch::Tensor context_cache_slots =
        processed_target_input.input_params.attention.device.new_cache_slots;
    bool narrowed_wkv_tail = false;
    if (!restore_index.defined()) {
      narrowed_wkv_tail =
          try_align_compact_swa_prefill_tail(processed_target_input,
                                             embeddings,
                                             restore_index,
                                             output.draft_context_rows,
                                             full_prefill_tokens,
                                             is_compact_prefill_tail,
                                             wkv_emb,
                                             wkv_pos,
                                             context_cache_slots);
    }
    const int64_t num_context_tokens =
        restore_index.defined() ? restore_index.numel() : full_prefill_tokens;
    const bool is_mrope_positions = dflash_detail::is_mrope_context_positions(
        processed_target_input.positions_host, num_context_tokens);
    if (is_mrope_positions) {
      ModelInputParams& input_params = processed_target_input.input_params;
      const int32_t num_sequences = input_params.meta.num_sequences;
      CHECK_GE(num_sequences, 0);
      std::vector<int32_t> kv_seq_lens;
      std::vector<int32_t> q_seq_lens;
      kv_seq_lens.reserve(static_cast<size_t>(num_sequences));
      q_seq_lens.reserve(static_cast<size_t>(num_sequences));
      for (int32_t seq = 0; seq < num_sequences; ++seq) {
        kv_seq_lens.emplace_back(calc_kv_len(
            input_params.attention.host.kv_seq_lens, seq, /*offset=*/0));
        q_seq_lens.emplace_back(input_params.get_q_seq_len(seq));
      }
      const std::vector<int32_t> token_aligned_positions =
          dflash_detail::build_token_aligned_context_positions(
              kv_seq_lens, q_seq_lens, num_context_tokens);
      torch::Tensor normalized_positions_host =
          make_pinned_cpu_tensor(token_aligned_positions);
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      torch::Tensor normalized_positions_device =
          safe_to(normalized_positions_host,
                  torch::TensorOptions().dtype(torch::kInt).device(device_),
                  /*non_blocking=*/true);
      // Normalize the processed input itself so every downstream consumer,
      // including grouped SWA slot building, observes the same 1-D contract.
      processed_target_input.positions_host =
          std::move(normalized_positions_host);
      processed_target_input.positions = std::move(normalized_positions_device);
      wkv_emb = embeddings;
      wkv_pos = processed_target_input.positions;
      context_cache_slots =
          processed_target_input.input_params.attention.device.new_cache_slots;
      narrowed_wkv_tail =
          try_align_compact_swa_prefill_tail(processed_target_input,
                                             embeddings,
                                             restore_index,
                                             output.draft_context_rows,
                                             full_prefill_tokens,
                                             is_compact_prefill_tail,
                                             wkv_emb,
                                             wkv_pos,
                                             context_cache_slots);
    }

    Slice<int32_t> positions = {
        processed_target_input.positions_host.data_ptr<int32_t>(),
        static_cast<size_t>(processed_target_input.positions_host.numel())};
    CHECK_EQ(positions.size(), static_cast<size_t>(num_context_tokens))
        << "DFlash prefill hidden/position count mismatch.";
    if (!narrowed_wkv_tail &&
        (draft_swa_cache_enabled_ ||
         (processed_target_input.input_params.has_swa_block_table() &&
          !processed_target_input.input_params.attention.host.block_tables
               .defined()))) {
      const std::vector<int32_t> grouped_swa_slots =
          build_grouped_prefill_swa_slots(
              processed_target_input,
              draft_swa_cache_enabled_ ? block_size() : options_.block_size(),
              draft_swa_cache_enabled_);
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      context_cache_slots =
          dflash_detail::cpu_int_vec_to_device(grouped_swa_slots, device_);
    }
    CHECK(context_cache_slots.defined())
        << "DFlash prefill requires context cache slots.";
    CHECK_EQ(context_cache_slots.numel(), wkv_emb.size(0))
        << "DFlash prefill hidden/cache slot count mismatch.";

    torch::Tensor context_positions = wkv_pos;
    if (restore_index.defined()) {
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      std::tie(context_positions, context_cache_slots) =
          dflash_detail::scatter_cp_context_metadata(context_positions,
                                                     context_cache_slots,
                                                     restore_index,
                                                     embeddings.size(0));
    }
    torch::Tensor context_hidden = wkv_emb;
    const auto& rows = output.draft_context_rows;
    if (rows.defined()) {
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      context_hidden = embeddings.index_select(0, rows);
      context_positions = context_positions.index_select(0, rows);
      context_cache_slots = context_cache_slots.index_select(0, rows);
    }
    Timer draft_timer;
    KvPushFailureIds failures = write_context_kv(
        processed_target_input,
        context_hidden,
        context_positions,
        context_cache_slots,
        enable_schedule_overlap() ? &output.pending_kv_transfers : nullptr);
    output.failed_request_ids.insert(
        output.failed_request_ids.end(),
        std::make_move_iterator(failures.failed_request_ids.begin()),
        std::make_move_iterator(failures.failed_request_ids.end()));
    output.unsafe_request_ids.insert(
        output.unsafe_request_ids.end(),
        std::make_move_iterator(failures.unsafe_request_ids.begin()),
        std::make_move_iterator(failures.unsafe_request_ids.end()));
    COUNTER_ADD(speculative_execution_latency_seconds_draft,
                draft_timer.elapsed_seconds());
    write_context_kv_synced_pd_prefill = is_pd_prefill_role(options_);
  }

  const bool target_prefill_failed =
      !embeddings.defined() && !output.failed_request_ids.empty();
  if (!target_prefill_failed && !is_pd_prefill_role(options_) &&
      !should_skip_unused_target_embedding_cache() &&
      input.sampling_params.selected_token_idxes.defined()) {
    const auto& embedding_ids = input.input_params.embedding.embedding_ids;
    torch::Tensor bootstrap_embeddings = embeddings;
    if (restore_index.defined() ||
        embeddings.size(0) != static_cast<int64_t>(embedding_ids.size()) ||
        is_compact_prefill_tail) {
      torch::Tensor selected_for_bootstrap =
          input.sampling_params.selected_token_idxes;
      maybe_remap_prefill_bootstrap_idxes(is_compact_prefill_tail,
                                          processed_target_input.input_params,
                                          embeddings.size(0),
                                          selected_for_bootstrap);
      bootstrap_embeddings = dflash_detail::select_prefill_context_rows(
          embeddings, selected_for_bootstrap, restore_index);
    }
    // Local decode seeds its continuation cache from the prefill target.
    embedding_cache_->write_prefill_target_context(
        embedding_ids,
        input.input_params.embedding.request_ids,
        output.sample_output.next_tokens,
        bootstrap_embeddings);
  }
  output.sample_output.embeddings = torch::Tensor();
  output.sample_output.selected_embeddings = torch::Tensor();

  const bool needs_prefill_sync =
      !consumed_context_tensors_.empty() ||
      (is_pd_prefill_role(options_) && !write_context_kv_synced_pd_prefill) ||
      (!is_pd_prefill_role(options_) && !enable_schedule_overlap() &&
       output.sample_output.next_tokens.defined());
  if (needs_prefill_sync) {
    CHECK_EQ(compute_stream_->synchronize(), 0)
        << "failed to finalize DFlash prefill compute stream";
  }
  consumed_context_tensors_.clear();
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

DFlashWorkerImpl::PendingBatchMapping
DFlashWorkerImpl::build_batch_to_pending_row_mapping(
    const ForwardInput& input) const {
  if (!pending_context_.has_value()) {
    return {};
  }
  const auto& previous = *pending_context_;
  const auto& previous_requests = previous.request_ids;
  const auto& current_requests = input.input_params.embedding.request_ids;
  const auto& previous_embeddings = previous.embedding_ids;
  const auto& current_embeddings = input.input_params.embedding.embedding_ids;
  const int32_t num_sequences = input.input_params.meta.num_sequences;
  if (num_sequences <= 0 ||
      static_cast<size_t>(num_sequences) != current_requests.size() ||
      current_embeddings.size() != current_requests.size() ||
      previous_embeddings.size() != previous_requests.size()) {
    return {};
  }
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

  const bool dspark =
      SpeculativeConfig::is_dspark_algorithm(options_.speculative_algorithm());
  PendingBatchMapping mapping;
  mapping.rows.reserve(current_requests.size());
  const torch::Tensor& token_ids_cpu = input.token_ids_host;
  const int32_t* token_ids_data =
      (token_ids_cpu.defined() &&
       token_ids_cpu.scalar_type() == torch::kInt32 &&
       token_ids_cpu.numel() >= num_sequences)
          ? token_ids_cpu.const_data_ptr<int32_t>()
          : nullptr;

  for (size_t row = 0; row < current_requests.size(); ++row) {
    const std::string& identity = use_sequence_ids
                                      ? input.sample_sequence_ids[row]
                                      : current_requests[row];
    const auto found = previous_rows.find(identity);
    if (found != previous_rows.end()) {
      const size_t previous_row = static_cast<size_t>(found->second);
      if (previous_requests[previous_row] != current_requests[row] ||
          previous_embeddings[previous_row] != current_embeddings[row]) {
        return {};
      }
      mapping.rows.emplace_back(found->second);
      continue;
    }

    if (!dspark || !token_ids_data) {
      return {};
    }
    int32_t anchor_token = token_ids_data[row];
    int32_t position_offset = 0;
    if (anchor_token < 0) {
      if (embedding_cache_ == nullptr) {
        return {};
      }
      const std::vector<EmbeddingCache::DecodeState> states =
          embedding_cache_->read_decode_states({current_embeddings[row]},
                                               {current_requests[row]});
      if (states.size() != 1 || !states[0].valid || states[0].token_id < 0) {
        return {};
      }
      anchor_token = states[0].token_id;
      position_offset = states[0].position_offset;
    }
    const int32_t kv_len =
        calc_kv_len(input.input_params.attention.host.kv_seq_lens,
                    static_cast<int32_t>(row),
                    position_offset);
    if (kv_len <= 0) {
      return {};
    }
    mapping.rows.emplace_back(previous_requests.size() +
                              mapping.new_anchor_tokens.size());
    mapping.new_anchor_tokens.emplace_back(anchor_token);
    mapping.new_positions.emplace_back(kv_len - 1);
  }
  return mapping;
}

void DFlashWorkerImpl::commit_pending_context() {
  if (!pending_context_.has_value()) {
    return;
  }
  CHECK(pending_context_->d2h_ready->synchronize())
      << "Failed to synchronize DFlash accepted tokens";
  c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
  embedding_cache_->write_target_context(pending_context_->embedding_ids,
                                         pending_context_->request_ids,
                                         pending_context_->accepted_host,
                                         pending_context_->embeddings);
  consumed_context_tensors_.reserve(consumed_context_tensors_.size() + 3);
  consumed_context_tensors_.emplace_back(pending_context_->anchors);
  consumed_context_tensors_.emplace_back(pending_context_->embeddings);
  consumed_context_tensors_.emplace_back(pending_context_->next_positions);
  pending_context_.reset();
}

torch::Tensor DFlashWorkerImpl::draft_block_table(
    const ModelInputParams& params,
    int64_t stride) const {
  const auto* swa = params.host_block_tables.find(/*type=*/BlockType::SWA);
  if (!swa || !swa->defined()) {
    CHECK(!draft_swa_cache_enabled_ && stride == 1) << "SWA table is missing";
    return params.attention.device.block_tables;
  }
  CHECK_GT(swa->size(/*dim=*/1), 0);
  CHECK_GE(swa->size(/*dim=*/0), params.meta.num_sequences);
  auto blocks =
      swa->slice(/*dim=*/0, /*start=*/0, params.meta.num_sequences, stride);
  if (blocks.device() == device_) {
    return blocks;
  }
  return blocks.pin_memory().to(device_, /*non_blocking=*/true);
}

torch::Tensor DFlashWorkerImpl::draft_cache_slots(
    const torch::Tensor& blocks,
    const torch::Tensor& positions,
    bool circular) const {
  const int64_t size = options_.block_size();
  const int64_t capacity = blocks.size(/*dim=*/1) * size;
  if (draft_swa_cache_enabled_) {
    auto invalid = positions.lt(/*other=*/0).logical_or(positions.ge(capacity));
    auto slots = map_positions_to_cache_slots(
        blocks, positions.masked_fill(invalid, /*value=*/0), size);
    return slots.masked_fill_(
        invalid.flatten().logical_or(slots.lt(/*other=*/0)), /*value=*/-1);
  }
  return map_positions_to_cache_slots(
      blocks, circular ? positions.remainder(capacity) : positions, size);
}

void DFlashWorkerImpl::prepare_validate_output_async(
    const ForwardInput& input) {
  c10::StreamGuard prepare_guard = prepare_stream_->set_stream_guard();
  // MRoPE coordinates include a request-specific delta. KV slots use logical
  // positions.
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
  prepared_context_block_table_ = draft_block_table(params);
  prepared_context_ready_ = prepare_stream_->record_event();
  CHECK(prepared_context_ready_ != nullptr);
}

void DFlashWorkerImpl::finalize_validate_output_async(
    const ForwardInput& input,
    SampleOutput output,
    ForwardOutput& target_output) {
  CHECK(!pending_context_.has_value());
  CHECK(prepared_context_ready_ != nullptr);
  c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
  CHECK(compute_stream_->wait_event(prepared_context_ready_));
  PendingContext pending;
  pending.embedding_ids = input.input_params.embedding.embedding_ids;
  pending.request_ids = input.input_params.embedding.request_ids;
  pending.sample_sequence_ids = input.sample_sequence_ids;

  pending.embeddings = output.embeddings;

  pending.accepted_host = torch::empty(
      output.next_tokens.sizes(),
      output.next_tokens.options().device(torch::kCPU).pinned_memory(true));
  pending.accepted_host.copy_(output.next_tokens, /*non_blocking=*/true);
  pending.d2h_ready = compute_stream_->record_event();
  CHECK(pending.d2h_ready != nullptr);
  const auto& tokens = output.next_tokens;
  auto prefix =
      tokens.ge(/*other=*/0).to(/*dtype=*/torch::kLong).cumprod(/*dim=*/1);
  if (draft_prelaunch_enabled_for_init_) {
    auto counts = prefix.sum(/*dim=*/1);
    pending.anchors =
        tokens
            .gather(/*dim=*/1,
                    (counts - 1).clamp_min_(/*min=*/0).unsqueeze(/*dim=*/1))
            .flatten();
    pending.next_positions = prepared_base_positions_ + counts;
  }
  auto positions =
      prepared_base_positions_.unsqueeze(/*dim=*/1) +
      torch::arange(tokens.size(/*dim=*/1), prepared_base_positions_.options());
  auto rejected = prefix.eq(/*other=*/0);
  auto slots = draft_cache_slots(
      prepared_context_block_table_,
      positions.masked_fill(rejected, /*value=*/0),
      input.input_params.host_block_tables.contains(/*type=*/BlockType::SWA));
  slots.masked_fill_(rejected.flatten(), /*value=*/-1);
#if defined(USE_MLU)
  ModelInputParams draft_input_params = input.input_params;
  draft_input_params.parallel.layer_synchronizer.reset();
  const ModelInputParams& context_input_params = draft_input_params;
#else
  const ModelInputParams& context_input_params = input.input_params;
#endif
  const bool written = draft_impl_->write_context_kv(
      output.embeddings.reshape({output.next_tokens.numel(), -1}),
      positions.flatten(),
      slots,
      context_input_params);
  CHECK(written);
  pending.context_ready = compute_stream_->record_event();
  CHECK(pending.context_ready != nullptr);

  if (!input.json_object_states.empty()) {
    // Replay only after the asynchronous accepted-token copy is visible on
    // host. The context KV write can finish independently through
    // context_ready.
    CHECK(pending.d2h_ready->synchronize());
    JsonObjectDecodeAdapter::check_verified_tokens(
        input, pending.accepted_host, target_output);
  }

  auto retained = std::make_shared<ForwardInput>(input);
  retained->runtime_.retained_device_tensors.reserve(
      retained->runtime_.retained_device_tensors.size() + 6 +
      consumed_context_tensors_.size());
  retained->runtime_.retained_device_tensors.emplace_back(
      std::move(prepared_context_block_table_));
  retained->runtime_.retained_device_tensors.emplace_back(output.next_tokens);
  retained->runtime_.retained_device_tensors.emplace_back(pending.embeddings);
  retained->runtime_.retained_device_tensors.emplace_back(
      std::move(prepared_base_positions_));
  retained->runtime_.retained_device_tensors.emplace_back(std::move(positions));
  retained->runtime_.retained_device_tensors.emplace_back(std::move(slots));
  retained->runtime_.retained_device_tensors.insert(
      retained->runtime_.retained_device_tensors.end(),
      std::make_move_iterator(consumed_context_tensors_.begin()),
      std::make_move_iterator(consumed_context_tensors_.end()));
  consumed_context_tensors_.clear();
  target_output.retained_inputs.emplace_back(std::move(retained));
  output.next_tokens = pending.accepted_host;
  finalize_verify_output(target_output, std::move(output), input);
  target_output.ready_event = pending.context_ready;
  target_output.requires_host_retirement = true;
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
  const bool can_prelaunch = can_prepare_without_compute_stream_wait(input);
  PendingBatchMapping mapping;
  if (can_prelaunch) {
    mapping = build_batch_to_pending_row_mapping(input);
  }
  auto draft_output = [&] {
    if (!mapping.rows.empty()) {
      auto draft = run_decode_draft_from_pending(input, mapping);
      VLOG(1) << "DFlash draft prelaunch submitted: batch_id="
              << input.input_params.meta.batch_id
              << ", sequences=" << mapping.rows.size();
      commit_pending_context();
      prepare_decode_input(input);
      prepare_validate_inputs(input, validate_input);
      return draft;
    }
    commit_pending_context();
    prepare_decode_input(input);
    return run_decode_draft(input, validate_input);
  }();
  if (can_prelaunch) {
    prepare_target_metadata(validate_input);
  }
  const bool async_output = async_output_enabled_ &&
                            !input.input_params.meta.is_graph_warmup &&
                            input.transfer_kv_infos.empty();
  auto output = run_validate(input, validate_input, draft_output, async_output);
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
  prepared.runtime_.metadata_ready_event =
      prepare_stream_->record_event_or_sync();
  validate_input = std::move(prepared);
}

bool DFlashWorkerImpl::can_prepare_without_compute_stream_wait(
    const ForwardInput& input) const {
  if (!draft_prelaunch_enabled_for_init_ ||
      !can_prepare_device_draft_inputs(input)) {
    return false;
  }
  const auto rows = make_decode_batch_context(input);
  const int32_t max_query_tokens_with_pending_acceptance =
      2 * (options_.num_speculative_tokens() + 1);
  return has_decode_lookahead_capacity(
      rows,
      max_query_tokens_with_pending_acceptance,
      block_size(),
      draft_impl_->context_.get_model_args().max_position_embeddings());
}

bool DFlashWorkerImpl::can_prepare_device_draft_inputs(
    const ForwardInput& input) const {
  const auto& sampling = input.sampling_params;
  if (SpeculativeConfig::is_dflash_algorithm(
          options_.speculative_algorithm()) &&
      (sampling.unique_token_ids.defined() ||
       sampling.frequency_penalties.defined() ||
       sampling.presence_penalties.defined() ||
       sampling.repetition_penalties.defined())) {
    return false;
  }
  if (!proposal_xfia_enabled_ || input.input_params.meta.is_graph_warmup ||
      !input.input_params.meta.batch_forward_type.is_decode() ||
      input.input_params.meta.num_sequences <= 0 ||
      (!draft_swa_cache_enabled_ && input.input_params.has_swa_block_table()) ||
      input.input_params.has_host_restore() ||
      input.input_params.parallel.layer_wise_load_synchronizer != nullptr ||
      !input.input_params.block_copy.swap_blocks.empty() ||
      (input.input_params.block_copy.src_block_indices.defined() &&
       input.input_params.block_copy.src_block_indices.numel() > 0) ||
      !input.transfer_kv_infos.empty() ||
      input.input_params.embedding.embedding_ids.empty() ||
      input.input_params.embedding.request_ids.size() !=
          input.input_params.embedding.embedding_ids.size()) {
    return false;
  }
  const auto rows = make_decode_batch_context(input);
  return !rows.model_managed_multiblock &&
         has_decode_lookahead_capacity(
             rows,
             options_.num_speculative_tokens() + 1,
             block_size(),
             draft_impl_->context_.get_model_args().max_position_embeddings());
}

std::pair<ForwardInput, torch::Tensor>
DFlashWorkerImpl::prepare_pending_draft_query(
    const ForwardInput& input,
    const PendingBatchMapping& mapping) {
  ForwardInput query;
  prepare_query_inputs(input, query);
  query.input_params.use_dflash_proposal_attention = true;
  const bool dspark =
      SpeculativeConfig::is_dspark_algorithm(options_.speculative_algorithm());
  if (dspark) {
    query.skip_sampling_for_logits_only = true;
    query.return_selected_hidden = false;
  }
  ForwardInput prepared;
  draft_impl_->prepare_work_before_execute_on_stream(
      query, prepared, *prepare_stream_, true, false);
  torch::Tensor row_indices, blocks, new_anchors, new_positions;
  auto& params = prepared.input_params;
  auto& runtime = prepared.runtime_;
  const bool parallel = uses_block_parallel_draft_decode();
  {
    c10::StreamGuard prepare_guard = prepare_stream_->set_stream_guard();
    blocks = dspark
                 ? draft_block_table(params, parallel ? draft_query_width_ : 1)
                 : params.attention.device.block_tables;
    if (parallel) {
      params.host_block_tables.erase(/*type=*/BlockType::SWA);
      params.device_block_tables.set(
          /*type=*/BlockType::SWA,
          blocks.repeat_interleave(draft_query_width_, /*dim=*/0));
    }
    row_indices = async_h2d_tensor(mapping.rows, device_);
    if (!mapping.new_anchor_tokens.empty()) {
      new_anchors =
          make_pinned_cpu_tensor(mapping.new_anchor_tokens)
              .to(pending_context_->anchors.options(), /*non_blocking=*/true);
      new_positions = async_h2d_tensor(mapping.new_positions, device_);
    }
    runtime.metadata_ready_event = prepare_stream_->record_event();
  }
  CHECK(runtime.metadata_ready_event);
  c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
  prepared.wait_for_metadata(*compute_stream_);
  auto anchors = pending_context_->anchors;
  auto starts = pending_context_->next_positions;
  auto& retained = runtime.retained_device_tensors;
  retained.insert(retained.end(), {row_indices, blocks, anchors, starts});
  if (new_anchors.defined()) {
    retained.insert(retained.end(), {new_anchors, new_positions});
    anchors = torch::cat({anchors, new_anchors});
    starts = torch::cat({starts, new_positions});
  }
  anchors = anchors.index_select(/*dim=*/0, row_indices);
  starts = starts.index_select(/*dim=*/0, row_indices);
  prepared.token_ids.view({-1, draft_query_width_})
      .select(/*dim=*/1, /*index=*/0)
      .copy_(anchors);
  auto positions = starts.unsqueeze(/*dim=*/1) +
                   torch::arange(draft_query_width_, starts.options());
  prepared.positions.copy_(positions.flatten());
  auto& attention = params.attention.device;
  attention.new_cache_slots.copy_(draft_cache_slots(
      blocks, positions, dspark && params.has_swa_block_table()));
  attention.kv_seq_lens.view({starts.size(/*dim=*/0), -1})
      .copy_((starts + draft_query_width_).unsqueeze(/*dim=*/1));
  params.attn_metadata.reset();
  runtime.metadata_ready_event.reset();
  runtime.device_tensors_ready = true;
  return {std::move(prepared), std::move(anchors)};
}

void DFlashWorkerImpl::prepare_decode_input(ForwardInput& input) {
  if (should_skip_unused_target_embedding_cache()) {
    return;
  }
  CHECK(embedding_cache_ != nullptr)
      << "DFlash embedding cache is not allocated";

  std::vector<EmbeddingCache::DecodeState> last_states =
      embedding_cache_->read_decode_states(
          input.input_params.embedding.embedding_ids,
          input.input_params.embedding.request_ids);
  CHECK_EQ(last_states.size(),
           input.input_params.embedding.embedding_ids.size())
      << "DFlash decode target state count mismatch";

  update_decode_step_input(input, last_states);
}

ForwardOutput DFlashWorkerImpl::run_decode_draft(const ForwardInput& input,
                                                 ForwardInput& validate_input) {
  Timer draft_timer;
  ForwardInput query_input;
  prepare_query_inputs(input, query_input);
  query_input.input_params.use_dflash_proposal_attention =
      proposal_attention_enabled_ && !input.input_params.meta.is_graph_warmup;
  auto draft =
      execute_greedy_draft_query(std::move(query_input), /*prepared=*/false);
  prepare_validate_inputs(input, validate_input);
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              draft_timer.elapsed_seconds());
  return draft;
}

ForwardOutput DFlashWorkerImpl::run_decode_draft_from_pending(
    const ForwardInput& input,
    const PendingBatchMapping& mapping) {
  Timer draft_timer;
  auto prepared = prepare_pending_draft_query(input, mapping).first;
  auto draft =
      execute_greedy_draft_query(std::move(prepared), /*prepared=*/true);
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              draft_timer.elapsed_seconds());
  return draft;
}

ForwardOutput DFlashWorkerImpl::execute_greedy_draft_query(ForwardInput query,
                                                           bool prepared) {
  ForwardInput processed_input;
  if (prepared) {
    processed_input = std::move(query);
  } else {
    Stream& prep_stream =
        use_single_stream_spec_prepare() ? *compute_stream_ : *prepare_stream_;
    draft_impl_->prepare_work_before_execute_on_stream(
        query, processed_input, prep_stream);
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
  if (draft_output.draft_token_ids.defined()) {
    tokens = draft_output.draft_token_ids;
    CHECK_EQ(
        tokens.sizes(),
        torch::IntArrayRef({processed_input.input_params.meta.num_sequences,
                            num_speculative_tokens}));
  } else {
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
  draft_output.draft_token_ids =
      tokens.view({batch_size, num_speculative_tokens});
  draft_output.logits.reset();
  return draft_output;
}

std::optional<ForwardOutput> DFlashWorkerImpl::run_validate(
    const ForwardInput& input,
    ForwardInput& validate_input,
    ForwardOutput& draft_output,
    bool async_output) {
  c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
  Timer target_timer;
  const auto& draft_token_ids = draft_output.draft_token_ids;
  const bool has_json_states = !input.json_object_states.empty();
  torch::Tensor json_draft_tokens_host;
  StreamEventPtr json_draft_tokens_ready;
  if (has_json_states) {
    json_draft_tokens_host = stage_draft_tokens_to_pinned_host(draft_token_ids);
    json_draft_tokens_ready = compute_stream_->record_event();
    CHECK(json_draft_tokens_ready != nullptr);
  }
  validate_input.wait_for_metadata(*compute_stream_);
  const int64_t num_sequences = draft_token_ids.size(/*dim=*/0);
  const int64_t num_verify_tokens = options_.num_speculative_tokens() + 1;
  torch::Tensor verify_token_ids =
      validate_input.token_ids.view({num_sequences, num_verify_tokens});
  validate_input.runtime_.device_tensors_ready = false;
  const torch::Tensor draft_tokens_2d =
      draft_token_ids.view({num_sequences, num_verify_tokens - 1});
  if (draft_tokens_2d.device() == validate_input.token_ids.device()) {
    verify_token_ids.slice(/*dim=*/1, /*start=*/1)
        .copy_(draft_tokens_2d, /*non_blocking=*/true);
  } else {
    verify_token_ids.slice(/*dim=*/1, /*start=*/1)
        .copy_(safe_to(draft_tokens_2d,
                       validate_input.token_ids.options(),
                       /*non_blocking=*/true),
               /*non_blocking=*/true);
  }
  validate_input.runtime_.device_tensors_ready = true;
  if (!use_single_stream_spec_prepare()) {
    // The target prepares ACL graph buffers on a separate stream.
    validate_input.runtime_.metadata_ready_event =
        compute_stream_->record_event_or_sync();
  }
  if (has_json_states) {
    prepare_json_validation_states(
        input, json_draft_tokens_host, json_draft_tokens_ready, validate_input);
  }
  // Stage host-originating template data before target launch: a nominally
  // asynchronous pageable H2D can otherwise drain target's execution stream.
  if (async_output) {
    prepare_validate_output_async(input);
  }
  const bool python_verify_allowed =
      is_musa_dsv41_dspark_python_v2_target() && !enable_schedule_overlap() &&
      (!options_.enable_disagg_pd() ||
       options_.instance_role() == InstanceRole::DECODE) &&
      (!validate_input.input_params.meta.is_graph_warmup ||
       validate_input.input_params.dsv41_tree_verify) &&
      !async_output && !has_json_states &&
      !draft_output.draft_logits.defined() &&
      options_.synthetic_acceptance_rates().empty();
  if (input.sampling_params.penalty_slot_ids.defined() &&
      !python_verify_allowed) {
    LOG(FATAL) << "V41_PENALTY_TABLE_GATE_MISMATCH: Master emitted "
               << "penalty_slot_ids but Python verify was declined "
               << "(overlap=" << enable_schedule_overlap()
               << " warmup=" << validate_input.input_params.meta.is_graph_warmup
               << " async=" << async_output << " json=" << has_json_states
               << " draft_logits=" << draft_output.draft_logits.defined()
               << " synthetic_rates="
               << options_.synthetic_acceptance_rates().size() << ")";
  }
  CHECK(!validate_input.input_params.dsv41_tree_verify || python_verify_allowed)
      << "dsv41_tree_verify requires python_verify_allowed";
  if (python_verify_allowed) {
    ModelSamplingInput verify_sampling;
    verify_sampling.parameters = input.sampling_params;
    verify_sampling.verify_draft_token_ids = draft_tokens_2d;
    verify_sampling.verify_tree = validate_input.input_params.dsv41_tree_verify;
    validate_input.input_params.sampling = std::move(verify_sampling);
  }
  ForwardOutput target_output = run_forward(*impl_, validate_input).value();
  target_output.failed_request_ids.insert(
      target_output.failed_request_ids.end(),
      std::make_move_iterator(draft_output.failed_request_ids.begin()),
      std::make_move_iterator(draft_output.failed_request_ids.end()));
  target_output.unsafe_request_ids.insert(
      target_output.unsafe_request_ids.end(),
      std::make_move_iterator(draft_output.unsafe_request_ids.begin()),
      std::make_move_iterator(draft_output.unsafe_request_ids.end()));
  COUNTER_ADD(speculative_execution_latency_seconds_target,
              target_timer.elapsed_seconds());
  Timer validation_timer;
  const auto verify_draft_token_ids =
      JsonObjectDecodeAdapter::mask_invalid_draft_tokens(
          draft_token_ids, validate_input.json_object_invalid_draft);
  SampleOutput val_output;
  if (target_output.has_verified_sample_output) {
    val_output = std::move(target_output.sample_output);
    COUNTER_ADD(speculative_execution_latency_seconds_validation,
                validation_timer.elapsed_seconds());
  } else {
    CHECK(!validate_input.input_params.dsv41_tree_verify)
        << "dsv41_tree_verify requires Python verified sample output";
    CHECK(!input.sampling_params.penalty_slot_ids.defined())
        << "V41_PENALTY_TABLE_VALIDATE_MISS: penalty_slot_ids set without "
           "Python verified sample output";
    val_output = rejection_sample(validate_input.sampling_params,
                                  verify_draft_token_ids,
                                  draft_output.draft_logits,
                                  target_output.logits,
                                  target_output.sample_output.embeddings,
                                  options_.synthetic_acceptance_rates());
    COUNTER_ADD(speculative_execution_latency_seconds_validation,
                validation_timer.elapsed_seconds());
    // target forward and validate()'s reads share compute_stream_, so they
    // serialize without a cross-stream wait; the sync below only makes the
    // accepted tokens host-visible for the D2H copy and context-cache write.
    if (!validate_input.input_params.dsv41_tree_verify) {
      maybe_broadcast_spec_tokens(val_output.next_tokens);
    }
    if (async_output) {
      finalize_validate_output_async(
          input, std::move(val_output), target_output);
      transfer_retained_inputs(target_output, draft_output);
      return target_output;
    }
    compute_stream_->synchronize();
    val_output.next_tokens = val_output.next_tokens.to(torch::kCPU);
    if (is_musa_dsv41_dspark_python_v2_target() &&
        !validate_input.input_params.meta.is_graph_warmup &&
        !validate_input.input_params.dsv41_tree_verify) {
      CHECK(!enable_schedule_overlap());
      CHECK(!options_.enable_disagg_pd() ||
            options_.instance_role() == InstanceRole::DECODE);
      const auto& request_ids =
          validate_input.input_params.embedding.request_ids;
      CHECK_EQ(request_ids.size(), static_cast<size_t>(num_sequences));
      const torch::Tensor accepted =
          val_output.next_tokens.to(torch::kInt64).contiguous();
      const c10::StreamGuard guard = compute_stream_->set_stream_guard();
      impl_->finish_target_verify(request_ids, accepted);
    }
  }
  KvPushFailureIds failures = write_target_context_to_cache(input, val_output);
  target_output.failed_request_ids.insert(
      target_output.failed_request_ids.end(),
      std::make_move_iterator(failures.failed_request_ids.begin()),
      std::make_move_iterator(failures.failed_request_ids.end()));
  target_output.unsafe_request_ids.insert(
      target_output.unsafe_request_ids.end(),
      std::make_move_iterator(failures.unsafe_request_ids.begin()),
      std::make_move_iterator(failures.unsafe_request_ids.end()));
  if (has_json_states) {
    JsonObjectDecodeAdapter::check_verified_tokens(
        input, val_output.next_tokens, target_output);
  }

  if (!enable_schedule_overlap() && !driver_ && !dp_driver_) {
    if (target_output.failed_request_ids.empty()) {
      return std::nullopt;
    }
    return make_failed_output(std::move(target_output.failed_request_ids),
                              std::move(target_output.unsafe_request_ids));
  }
  finalize_verify_output(target_output, std::move(val_output), input);
  return target_output;
}

void DFlashWorkerImpl::prepare_json_validation_states(
    const ForwardInput& input,
    const torch::Tensor& draft_tokens_host,
    const StreamEventPtr& draft_tokens_ready,
    ForwardInput& validate_input) {
  CHECK_EQ(draft_tokens_host.dim(), 2);
  CHECK_EQ(draft_tokens_host.size(/*dim=*/1),
           options_.num_speculative_tokens());
  CHECK(draft_tokens_ready != nullptr && draft_tokens_ready->synchronize())
      << "failed to wait for DFlash draft tokens for grammar replay";
  JsonObjectDecodeAdapter::prepare_block_verify_mask(
      input, draft_tokens_host, validate_input, device_);
}

void DFlashWorkerImpl::maybe_broadcast_spec_tokens(torch::Tensor& tokens) {
  if (this->get_optimization_config().enable_spec_token_broadcast) {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    broadcast_sampled_tokens(tokens, sampling_process_group_);
  }
}

bool DFlashWorkerImpl::is_musa_dsv41_dspark_python_v2_target() const {
  return Platform::is_musa() && options_.backend() == "vlm" &&
         options_.dp_size() == 1 &&
         SpeculativeConfig::is_dspark_algorithm(
             options_.speculative_algorithm()) &&
         util::is_deepseek_v41_model_type(
             impl_->context_.get_model_args().model_type()) &&
         ModelConfig::is_python_v2_model_impl(
             ModelConfig::get_instance().model_impl());
}

bool DFlashWorkerImpl::use_single_stream_spec_prepare() const {
  return Platform::is_musa() &&
         util::is_deepseek_v41_model_type(
             impl_->context_.get_model_args().model_type());
}

bool DFlashWorkerImpl::should_use_cache_only_prefill(
    const ForwardInput& input) const {
  if (!Platform::is_musa()) {
    return false;
  }
  const ModelInputParams& params = input.input_params;
  const std::vector<int32_t>& next_ids = params.embedding.extra_token_ids;
  const bool has_next = next_ids.size() == 1 && next_ids.front() >= 0;
  const bool has_samples = input.sampling_params.selected_token_idxes.defined();
  const bool cache_only_prefill =
      ModelConfig::get_instance().enable_swa_bounded_replay() &&
      (options_.kv_cache_transfer_mode() != "PUSH" ||
       input.transfer_kv_infos.empty()) &&
      util::is_deepseek_v41_model_type(
          impl_->context_.get_model_args().model_type()) &&
      params.meta.num_sequences == 1 && has_next && !has_samples &&
      input.token_ids.numel() > 512;
  if (cache_only_prefill) {
    LOG_FIRST_N(INFO, 4) << "V41_PY_CACHE_ONLY_PREFILL_ACTIVE tokens="
                         << input.token_ids.numel();
  }
  return cache_only_prefill;
}

bool DFlashWorkerImpl::should_use_per_request_spec_verify(
    const ForwardInput& input,
    bool dsv41_tree_verify) const {
  return target_is_hybrid_recurrent_ || dsv41_tree_verify ||
         (is_musa_dsv41_dspark_python_v2_target() &&
          !input.input_params.meta.is_graph_warmup);
}

void DFlashWorkerImpl::strip_redundant_penalty_history_for_validate(
    ForwardInput& prepared_input) const {
  if (Platform::is_musa() &&
      prepared_input.sampling_params.penalty_slot_ids.defined()) {
    prepared_input.sampling_params.unique_token_ids = torch::Tensor();
    prepared_input.sampling_params.unique_token_counts = torch::Tensor();
    prepared_input.sampling_params.unique_token_ids_lens = torch::Tensor();
  }
}

bool DFlashWorkerImpl::should_expand_dsv41_verify_sampling(
    const ForwardInput& validate_input) const {
  return Platform::is_musa() &&
         !validate_input.sampling_params.penalty_slot_ids.defined();
}

bool DFlashWorkerImpl::try_fast_dspark_query_prepare(
    const ForwardInput& input,
    ForwardInput& query_input) const {
  if (!Platform::is_musa()) {
    return false;
  }
  const bool fast_dspark_qprep =
      util::is_deepseek_v41_model_type(
          impl_->context_.get_model_args().model_type()) &&
      !enable_schedule_overlap() && options_.num_speculative_tokens() == 5 &&
      SpeculativeConfig::is_dspark_algorithm(
          options_.speculative_algorithm()) &&
      !input.input_params.meta.is_graph_warmup &&
      input.json_object_states.empty() &&
      (input.sampling_params.sampling_mode == SamplingMode::GREEDY ||
       !options_.enable_probabilistic_draft()) &&
      !input.sampling_params.use_beam_search && !input.sampling_params.logprobs;
  if (!fast_dspark_qprep) {
    return false;
  }
  force_greedy_draft_sampling(query_input.sampling_params);
  query_input.runtime_.device_tensors_ready = true;
  return true;
}

void DFlashWorkerImpl::update_decode_step_input(
    ForwardInput& input,
    const std::vector<EmbeddingCache::DecodeState>& last_states) const {
  const int32_t num_sequences = input.input_params.meta.num_sequences;
  CHECK_EQ(last_states.size(), static_cast<size_t>(num_sequences))
      << "DFlash decode context state count mismatch";
  const bool enable_cache_correction = enable_schedule_overlap();
  if (Platform::is_musa() && !enable_cache_correction) {
    // When schedule overlap is disabled, position_offset is always 0 and fake
    // tokens are never rewritten, so avoid per-step pinned allocations and
    // host vector rebuilds.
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
    const int32_t current_kv_len = calc_kv_len(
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
    append_seq_len_by_layout(kv_seq_lens_vec, current_kv_len);
  }

  input.token_ids_host = make_pinned_cpu_tensor(token_ids_vec);
  if (is_mrope_positions) {
    input.positions_host = std::move(corrected_mrope_positions);
  } else {
    input.positions_host = make_pinned_cpu_tensor(positions_vec);
  }
  input.input_params.attention.host.kv_seq_lens = std::move(kv_seq_lens_vec);
  // The host fields above supersede the serialized scheduler snapshot.
  // Re-unpacking it would restore the stale tokens, positions and KV lengths
  // the cache correction just replaced.
  input.runtime_.input_host_buffer_has_layout = false;
  input.runtime_.device_tensors_ready = false;
}

void DFlashWorkerImpl::prepare_validate_inputs(const ForwardInput& input,
                                               ForwardInput& validate_input,
                                               bool dsv41_tree_verify) {
  Stream& prep_stream =
      use_single_stream_spec_prepare() ? *compute_stream_ : *prepare_stream_;
  c10::StreamGuard stream_guard = prep_stream.set_stream_guard();
  ForwardInput prepared_input = input;
  prepared_input.wait_for_metadata(prep_stream);
  prepared_input.runtime_.metadata_ready_event.reset();
  strip_redundant_penalty_history_for_validate(prepared_input);
  prepared_input.input_params.dsv41_tree_verify = dsv41_tree_verify;
  const bool use_per_request_spec_verify =
      should_use_per_request_spec_verify(input, dsv41_tree_verify);
  if (use_per_request_spec_verify && !target_is_hybrid_recurrent_) {
    const bool skip_sampling_h2d =
        dsv41_tree_verify && is_musa_dsv41_dspark_python_v2_target();
    const int32_t width = options_.num_speculative_tokens() + 1;
    std::optional<DecodeBuildBuffers> prebuilt_rows;
    SamplingParameters saved_sampling_params;
    bool stripped_width1_h2d = false;
    if (skip_sampling_h2d) {
      // Python tree verify consumes CPU input.sampling_params directly via a
      // single pinned parameter blob; skip redundant per-tensor H2D uploads.
      saved_sampling_params = std::move(prepared_input.sampling_params);
      prepared_input.sampling_params = SamplingParameters();
      if (!prepared_input.runtime_.input_host_buffer_has_layout) {
        prebuilt_rows.emplace(
            expand_decode_inputs(make_decode_batch_context(prepared_input),
                                 width,
                                 block_size(),
                                 /*retain_query_blocks=*/true));
        // Token, position, and scalar attention tensors are rebuilt at verify
        // width below; clear width-1 copies so ForwardInput::to skips dead H2D
        // and build_decode_input hits the packed int32 pinned ring.
        prepared_input.token_ids = torch::Tensor();
        prepared_input.token_ids_host = torch::Tensor();
        prepared_input.positions = torch::Tensor();
        prepared_input.positions_host = torch::Tensor();
        auto& attn = prepared_input.input_params.attention;
        attn.device.q_seq_lens = torch::Tensor();
        attn.device.kv_seq_lens = torch::Tensor();
        attn.device.q_cu_seq_lens = torch::Tensor();
        attn.device.new_cache_slots = torch::Tensor();
        attn.host.q_seq_lens.clear();
        attn.host.q_cu_seq_lens.clear();
        attn.host.kv_seq_lens.clear();
        attn.host.new_cache_slots.clear();
        stripped_width1_h2d = true;
      }
    }
    validate_input = prepared_input.to(device_, dtype_);
    if (skip_sampling_h2d) {
      validate_input.sampling_params = std::move(saved_sampling_params);
    }
    validate_input.skip_sampling_for_logits_only = true;
    validate_input.runtime_.device_tensors_ready = false;
    if (stripped_width1_h2d) {
      const auto int32_dev =
          torch::TensorOptions().dtype(torch::kInt32).device(device_);
      validate_input.token_ids = torch::empty({0}, int32_dev);
      validate_input.positions = torch::empty({0}, int32_dev);
    }
    if (!prebuilt_rows.has_value()) {
      prebuilt_rows.emplace(
          expand_decode_inputs(make_decode_batch_context(prepared_input),
                               width,
                               block_size(),
                               /*retain_query_blocks=*/true));
    }
    build_decode_input(validate_input, *prebuilt_rows);
    auto& params = validate_input.input_params;
    params.meta.num_speculative_tokens = options_.num_speculative_tokens();
    validate_input.runtime_.metadata_ready_event.reset();
    params.attention.rebuild_device_buffer(device_);
    const bool skip_verify_sampling_arange =
        skip_sampling_h2d && !enable_schedule_overlap() &&
        !async_output_enabled_ &&
        (!options_.enable_disagg_pd() ||
         options_.instance_role() == InstanceRole::DECODE) &&
        input.json_object_states.empty() &&
        options_.synthetic_acceptance_rates().empty() &&
        !validate_input.sampling_params.filter_mask.defined() &&
        !validate_input.sampling_params.filter_bitmask.defined();
    if (!skip_verify_sampling_arange) {
      prepare_verify_sampling(validate_input);
    }
    if (!skip_sampling_h2d &&
        should_expand_dsv41_verify_sampling(validate_input)) {
      repeat_sampling_params(validate_input.sampling_params, width);
    }
    scale_speculative_parallel_token_counts(params, width);
    validate_input.runtime_.device_tensors_ready = true;
  } else {
    SpeculativeWorkerImpl::prepare_validate_inputs(prepared_input,
                                                   validate_input);
  }
  validate_input.input_params.embedding.input_embedding = torch::Tensor();
  if (target_is_hybrid_recurrent_) {
    ModelInputParams& input_params = validate_input.input_params;
    if (Platform::uses_compressed_kpool_cache() &&
        impl_->has_request_state_cache()) {
      input_params.attention.host.kpool_query_lens.assign(
          input_params.meta.num_sequences, input_params.meta.q_max_seq_len);
    }
    const auto accepted = accepted_prefix_lengths(input.input_params);
    input_params.num_accepted_tokens_host.assign(accepted.begin(),
                                                 accepted.end());
    input_params.num_accepted_tokens = torch::tensor(
        accepted,
        validate_input.token_ids.options().dtype(/*dtype=*/torch::kInt32));
#if defined(USE_NPU)
    if (options_.enable_graph()) {
      layer::AttentionMetadataBuilder::prepare_uniform_decode(input_params,
                                                              block_size());
    }
#endif
  }
  if (!use_single_stream_spec_prepare()) {
    validate_input.runtime_.metadata_ready_event =
        prep_stream.record_event_or_sync();
  }
}

void DFlashWorkerImpl::expand_draft_block_tables(
    ModelInputParams& input_params) const {
  const int64_t replicated_block_pages = draft_replicated_block_pages();
  if (replicated_block_pages <= 1) {
    return;
  }
  if (draft_swa_cache_enabled_) {
    auto& tables = input_params.host_block_tables;
    tables.set(BlockType::SWA,
               layer::expand_replicated_block_table(tables.at(BlockType::SWA),
                                                    replicated_block_pages));
    return;
  }
  input_params.attention.host.block_tables =
      layer::expand_replicated_block_table(
          input_params.attention.host.block_tables, replicated_block_pages);
  input_params.attention.device.block_tables =
      layer::expand_replicated_block_table(
          input_params.attention.device.block_tables, replicated_block_pages);
}

bool DFlashWorkerImpl::uses_block_parallel_draft_decode() const {
  return SpeculativeConfig::is_dspark_algorithm(
             draft_impl_->get_options().speculative_algorithm()) &&
         !Platform::is_mlu() &&
         !(Platform::is_musa() &&
           util::is_deepseek_v41_dspark_model_type(
               draft_impl_->context_.get_model_args().model_type())) &&
         util::is_deepseek_v4_dspark_model_type(
             draft_impl_->context_.get_model_args().model_type());
}

void DFlashWorkerImpl::prepare_query_inputs(const ForwardInput& input,
                                            ForwardInput& query_input) {
  Stream& prep_stream =
      use_single_stream_spec_prepare() ? *compute_stream_ : *prepare_stream_;
  c10::StreamGuard stream_guard = prep_stream.set_stream_guard();
  input.wait_for_metadata(prep_stream);
  query_input = make_llm_draft_input(input);
  query_input.runtime_.device_tensors_ready = false;
  normalize_draft_decode_positions(query_input);
  ModelInputParams& input_params = query_input.input_params;
  // The copied target input may contain recurrent-cache state. Discard it
  // before rebuilding the draft's query geometry and paging.
  reset_draft_model_metadata(input_params);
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

  const int32_t query_width = draft_query_width_;
  const bool use_block_parallel_rows = uses_block_parallel_draft_decode();
  if (draft_swa_cache_enabled_) {
    input_params.uses_windowed_kv_cache = true;
  }
  const auto decode_context =
      make_decode_batch_context(query_input, draft_swa_cache_enabled_);
  if (use_block_parallel_rows) {
    CHECK(decode_context.model_managed_multiblock);
  }
  const bool retain_query_blocks = !use_block_parallel_rows;
  auto buf = expand_decode_inputs(decode_context,
                                  query_width,
                                  options_.block_size(),
                                  retain_query_blocks,
                                  mask_token_id_);

  std::vector<int32_t> selected_idxes;
  selected_idxes.reserve(buf.out_token_ids.size());
  const int32_t first_sample = query_width - options_.num_speculative_tokens();
  for (int32_t begin = 0;
       begin < static_cast<int32_t>(buf.out_token_ids.size());
       begin += query_width) {
    for (int32_t pos = first_sample; pos < query_width; ++pos) {
      selected_idxes.emplace_back(begin + pos);
    }
  }
  build_decode_input(query_input, buf);
  input_params.meta.batch_forward_type = draft_batch_forward_type();
  if (use_block_parallel_rows && input_params.meta.actual_num_sequences > 0) {
    input_params.meta.actual_num_sequences *= query_width;
  }
  scale_speculative_parallel_token_counts(input_params, query_width);
  if (draft_swa_cache_enabled_) {
    input_params.attention.host.block_tables =
        input_params.host_block_tables.at(BlockType::SWA);
  }
  if (try_fast_dspark_query_prepare(input, query_input)) {
    return;
  }
  input_params.attention.rebuild_device_buffer(device_);

  auto& sampling = query_input.sampling_params;
  sampling.selected_token_idxes = async_h2d_tensor(selected_idxes, device_);
  sampling.sample_idxes =
      torch::arange(static_cast<int64_t>(selected_idxes.size()),
                    sampling.selected_token_idxes.options());
  force_greedy_draft_sampling(query_input.sampling_params);
  repeat_sampling_params(query_input.sampling_params,
                         options_.num_speculative_tokens());
  query_input.runtime_.device_tensors_ready = true;
}

KvPushFailureIds DFlashWorkerImpl::write_context_kv(
    const ForwardInput& input,
    const torch::Tensor& context_hidden,
    const torch::Tensor& positions_device,
    const torch::Tensor& new_cache_slots_device,
    std::vector<PendingKVTransfer>* pending_kv_transfers) {
  CHECK(context_hidden.defined()) << "DFlash context hidden is undefined.";
  CHECK_EQ(context_hidden.dim(), 2) << "DFlash context hidden must be 2D.";
  const bool is_tp8_sliced_hidden =
      parallel_args_.tp_group_ != nullptr &&
      parallel_args_.tp_group_->world_size() == 8 &&
      expected_context_hidden_size_ % 8 == 0 &&
      context_hidden.size(1) == expected_context_hidden_size_ / 8;
  CHECK(context_hidden.size(1) == expected_context_hidden_size_ ||
        is_tp8_sliced_hidden)
      << "DFlash context hidden size must be hidden_size * "
      << "target_layer_ids.size() (or its TP8 shard).";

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
  auto kv_transfers = std::make_shared<KVTransferCompletion>();
  const std::vector<std::string> canonical_request_ids =
      canonical_transfer_request_ids(input.transfer_kv_infos);
  if (options_.kv_cache_transfer_mode() == "PUSH" &&
      !input.transfer_kv_infos.empty()) {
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
#endif
    // Cancel hook: aborting the layer synchronizer unblocks a push thread
    // spinning in synchronize_layer, so it stops reading source KV blocks,
    // reports its keys as failed, and completes.
    kv_transfers->add(kv_cache_transfer_->push_kv_blocks_async(
                          input.transfer_kv_infos,
                          draft_impl_->context_.get_parallel_args(),
                          layer_synchronizer,
                          /*is_spec_draft=*/true),
                      canonical_request_ids,
                      [layer_synchronizer] { layer_synchronizer->abort(); });
  }
#endif

  const bool written = draft_impl_->write_context_kv(context_hidden,
                                                     positions_device,
                                                     new_cache_slots_device,
                                                     context_input_params);
  // A failed scatter leaves PD-PUSH waiting on a missing layer event.
  CHECK(written)
      << "DFlash context-KV scatter failed (layer_synchronizer record_event "
         "returned false); PD-PUSH transfer would deadlock.";

  // The context-KV scatter is the last device op of the step and is launched
  // no-sync. Under schedule-overlap the scheduler dispatches the next step's
  // host prep as soon as this step's host call returns, while this scatter may
  // still be in flight. Sync so the next step's draft query reads a fully
  // written context-KV cache instead of a partially scattered one.
  if (enable_schedule_overlap() || is_pd_prefill_role(options_)) {
    compute_stream_->synchronize();
  }

#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_MUSA)
  if (pending_kv_transfers != nullptr &&
      (kv_transfers->has_pending() ||
       (options_.kv_cache_transfer_mode() == "PUSH" &&
        !canonical_request_ids.empty()))) {
    pending_kv_transfers->push_back(PendingKVTransfer{
        std::move(kv_transfers),
        canonical_request_ids,
        options_.kv_cache_transfer_mode(),
        options_.instance_role(),
    });
    return {};
  }
  return finalize_local_kv_push_failures(*kv_transfers,
                                         canonical_request_ids,
                                         options_.kv_cache_transfer_mode(),
                                         options_.instance_role());
#else
  (void)pending_kv_transfers;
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

  DecodeBuildBuffers buf;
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
  std::optional<std::vector<int32_t>> normalized_base_positions;
  if (replicated_block_pages > 1) {
    processed_draft_input.emplace(input);
    normalize_draft_decode_positions(*processed_draft_input);
    expand_draft_block_tables(processed_draft_input->input_params);
  } else if (needs_position_normalization) {
    normalized_base_positions.emplace(
        rebuild_decode_base_positions(input.input_params));
  }
  const ForwardInput& draft_input =
      processed_draft_input.has_value() ? *processed_draft_input : input;
  std::vector<int64_t> accepted_idxes = build_accepted_context_rows(
      draft_input,
      accepted_tokens,
      options_.block_size(),
      buf,
      draft_swa_cache_enabled_,
      normalized_base_positions.has_value() ? &(*normalized_base_positions)
                                            : nullptr);
  torch::Tensor flat_embeddings = accepted_embeddings.reshape(
      {batch_size * token_width, accepted_embeddings.size(/*dim=*/2)});
  torch::Tensor context_hidden;
  torch::Tensor positions_device;
  torch::Tensor new_cache_slots_device;
  if (!try_stage_accepted_context_fast(flat_embeddings,
                                       accepted_idxes,
                                       buf.out_positions,
                                       buf.out_new_cache_slots,
                                       batch_size,
                                       context_hidden,
                                       positions_device,
                                       new_cache_slots_device)) {
    torch::TensorOptions host_index_options = torch::TensorOptions()
                                                  .dtype(torch::kLong)
                                                  .device(torch::kCPU)
                                                  .pinned_memory(true);
    torch::TensorOptions device_index_options =
        torch::TensorOptions()
            .dtype(torch::kLong)
            .device(accepted_embeddings.device());
    c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
    torch::Tensor accepted_index =
        safe_to(torch::tensor(accepted_idxes, host_index_options),
                device_index_options,
                /*non_blocking=*/true);
    context_hidden = flat_embeddings.index_select(/*dim=*/0, accepted_index);
    positions_device =
        dflash_detail::cpu_int_vec_to_device(buf.out_positions, device_);
    new_cache_slots_device =
        dflash_detail::cpu_int_vec_to_device(buf.out_new_cache_slots, device_);
    // Publish the prepare_stream_ work (index_select producing context_hidden +
    // pinned H2D copies for positions/slots) so compute_stream_ waits for it
    // before the model reads these tensors. Without this, torch does not
    // enforce cross-stream ordering: the write_context_kv scatter could launch
    // before index_select finishes, producing corrupt KV cache. The prefill
    // caller runs its producer on compute_stream_, so no event is needed there.
    StreamEventPtr context_hidden_ready_event =
        prepare_stream_->record_event_or_sync();
    if (context_hidden_ready_event != nullptr) {
      CHECK(compute_stream_->wait_event(context_hidden_ready_event))
          << "failed to wait DFlash context hidden ready event";
    }
  }
  KvPushFailureIds failures = write_context_kv(
      draft_input, context_hidden, positions_device, new_cache_slots_device);
  if (should_skip_unused_target_embedding_cache()) {
    return failures;
  }
  CHECK(!input.input_params.embedding.embedding_ids.empty())
      << "DFlash target context cache write requires embedding ids";
  embedding_cache_->write_target_context(
      input.input_params.embedding.embedding_ids,
      input.input_params.embedding.request_ids,
      validate_output.next_tokens,
      validate_output.embeddings);
  return failures;
}

bool DFlashWorkerImpl::should_skip_unused_target_embedding_cache() const {
  return Platform::is_musa() && !enable_schedule_overlap() &&
         SpeculativeConfig::is_dspark_algorithm(
             options_.speculative_algorithm()) &&
         ModelConfig::is_python_v2_model_impl(
             ModelConfig::get_instance().model_impl());
}

bool DFlashWorkerImpl::try_align_compact_swa_prefill_tail(
    const ForwardInput& processed_target_input,
    const torch::Tensor& embeddings,
    const torch::Tensor& restore_index,
    const torch::Tensor& draft_context_rows,
    int64_t& full_prefill_tokens,
    bool& is_compact_prefill_tail,
    torch::Tensor& wkv_emb,
    torch::Tensor& wkv_pos,
    torch::Tensor& context_cache_slots) {
  if (!Platform::is_musa() ||
      !SpeculativeConfig::is_dspark_algorithm(
          options_.speculative_algorithm()) ||
      restore_index.defined() || !embeddings.defined() ||
      embeddings.size(0) <= 0) {
    return false;
  }
  const ModelInputParams& wkv_params = processed_target_input.input_params;
  const bool has_swa_slots =
      draft_swa_cache_enabled_ ||
      (wkv_params.has_swa_block_table() &&
       !wkv_params.attention.host.block_tables.defined());
  if (!has_swa_slots) {
    return false;
  }
  const int64_t window_size = impl_->context_.get_model_args().window_size();
  if (window_size <= 0) {
    return false;
  }
  is_compact_prefill_tail = is_dsv41_compact_prefill_tail(
      wkv_params, window_size, embeddings.size(0), &full_prefill_tokens);
  if (draft_context_rows.defined() ||
      !processed_target_input.positions.defined() ||
      processed_target_input.positions.dim() != 1 ||
      processed_target_input.positions.size(0) != full_prefill_tokens) {
    return false;
  }
  const int32_t num_wkv_sequences = wkv_params.meta.num_sequences;
  const std::vector<int32_t>& wkv_q_seq_lens =
      wkv_params.attention.host.q_seq_lens;
  if (num_wkv_sequences < 1 ||
      wkv_q_seq_lens.size() != static_cast<size_t>(num_wkv_sequences + 1) ||
      (static_cast<int64_t>(wkv_q_seq_lens.back()) != embeddings.size(0) &&
       !is_compact_prefill_tail)) {
    return false;
  }
  bool any_longer = false;
  for (int32_t seq_idx = 0; seq_idx < num_wkv_sequences; ++seq_idx) {
    if (static_cast<int64_t>(wkv_q_seq_lens[seq_idx + 1] -
                             wkv_q_seq_lens[seq_idx]) > window_size) {
      any_longer = true;
      break;
    }
  }
  if (!any_longer) {
    return false;
  }
  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  const bool use_swa_slots = wkv_params.has_swa_block_table();
  std::vector<int32_t> grouped_swa_slots;
  if (use_swa_slots) {
    grouped_swa_slots = build_grouped_prefill_swa_slots(
        processed_target_input,
        draft_swa_cache_enabled_ ? block_size() : options_.block_size(),
        draft_swa_cache_enabled_);
    CHECK_EQ(static_cast<int64_t>(grouped_swa_slots.size()),
             full_prefill_tokens);
  }
  if (num_wkv_sequences == 1) {
    const int64_t seq_len = full_prefill_tokens;
    const int64_t tail_len = std::min(seq_len, window_size);
    const int64_t tail_offset = seq_len - tail_len;
    wkv_emb =
        is_compact_prefill_tail
            ? embeddings
            : embeddings.narrow(/*dim=*/0, tail_offset, tail_len).contiguous();
    wkv_pos = processed_target_input.positions
                  .narrow(/*dim=*/0, tail_offset, tail_len)
                  .contiguous();
    if (use_swa_slots) {
      std::vector<int32_t> tail_slots(grouped_swa_slots.begin() + tail_offset,
                                      grouped_swa_slots.end());
      context_cache_slots =
          dflash_detail::cpu_int_vec_to_device(tail_slots, device_);
    } else {
      CHECK(context_cache_slots.defined());
      context_cache_slots =
          context_cache_slots.narrow(/*dim=*/0, tail_offset, tail_len)
              .contiguous();
    }
  } else {
    std::vector<torch::Tensor> emb_parts;
    std::vector<torch::Tensor> pos_parts;
    std::vector<torch::Tensor> slot_parts;
    std::vector<int32_t> tail_slots;
    emb_parts.reserve(static_cast<size_t>(num_wkv_sequences));
    pos_parts.reserve(static_cast<size_t>(num_wkv_sequences));
    if (use_swa_slots) {
      tail_slots.reserve(static_cast<size_t>(num_wkv_sequences) *
                         static_cast<size_t>(window_size));
    } else {
      CHECK(context_cache_slots.defined());
      slot_parts.reserve(static_cast<size_t>(num_wkv_sequences));
    }
    for (int32_t seq_idx = 0; seq_idx < num_wkv_sequences; ++seq_idx) {
      const int64_t seq_start = static_cast<int64_t>(wkv_q_seq_lens[seq_idx]);
      const int64_t seq_len =
          static_cast<int64_t>(wkv_q_seq_lens[seq_idx + 1]) - seq_start;
      const int64_t tail_len = std::min(seq_len, window_size);
      const int64_t tail_offset = seq_start + seq_len - tail_len;
      if (!is_compact_prefill_tail) {
        emb_parts.emplace_back(
            embeddings.narrow(/*dim=*/0, tail_offset, tail_len));
      }
      pos_parts.emplace_back(processed_target_input.positions.narrow(
          /*dim=*/0, tail_offset, tail_len));
      if (use_swa_slots) {
        tail_slots.insert(tail_slots.end(),
                          grouped_swa_slots.begin() + tail_offset,
                          grouped_swa_slots.begin() + tail_offset + tail_len);
      } else {
        slot_parts.emplace_back(
            context_cache_slots.narrow(/*dim=*/0, tail_offset, tail_len));
      }
    }
    wkv_emb = is_compact_prefill_tail
                  ? embeddings
                  : torch::cat(emb_parts, /*dim=*/0).contiguous();
    wkv_pos = torch::cat(pos_parts, /*dim=*/0).contiguous();
    if (use_swa_slots) {
      context_cache_slots =
          dflash_detail::cpu_int_vec_to_device(tail_slots, device_);
    } else {
      context_cache_slots = torch::cat(slot_parts, /*dim=*/0).contiguous();
    }
  }
  return true;
}

void DFlashWorkerImpl::maybe_remap_prefill_bootstrap_idxes(
    bool is_compact_prefill_tail,
    const ModelInputParams& params,
    int64_t embeddings_rows,
    torch::Tensor& selected_for_bootstrap) const {
  if (!is_compact_prefill_tail) {
    return;
  }
  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  selected_for_bootstrap = remap_dsv41_prefill_tail_selected_idxes(
      selected_for_bootstrap,
      params,
      impl_->context_.get_model_args().window_size(),
      embeddings_rows);
}

bool DFlashWorkerImpl::can_preslice_tp8_verify_hidden(
    const torch::Tensor& hidden,
    int64_t rows) const {
  constexpr int64_t kMaxSliceRows = 384;
  return Platform::is_musa() &&
         SpeculativeConfig::is_dspark_algorithm(
             options_.speculative_algorithm()) &&
         ModelConfig::is_python_v2_model_impl(
             ModelConfig::get_instance().model_impl()) &&
         !enable_schedule_overlap() &&
         (!options_.enable_disagg_pd() ||
          options_.instance_role() == InstanceRole::DECODE) &&
         parallel_args_.tp_group_ != nullptr &&
         parallel_args_.tp_group_->world_size() == 8 && hidden.defined() &&
         hidden.dim() == 2 && hidden.scalar_type() == torch::kBFloat16 &&
         expected_context_hidden_size_ > 0 &&
         expected_context_hidden_size_ % 8 == 0 &&
         hidden.size(1) == expected_context_hidden_size_ &&
         rows <= kMaxSliceRows;
}

bool DFlashWorkerImpl::try_stage_accepted_context_fast(
    const torch::Tensor& flat_embeddings,
    const std::vector<int64_t>& accepted_idxes,
    const std::vector<int32_t>& positions,
    const std::vector<int32_t>& new_cache_slots,
    int64_t batch_size,
    torch::Tensor& context_hidden,
    torch::Tensor& positions_device,
    torch::Tensor& new_cache_slots_device) {
  constexpr size_t kMaxFastAcceptedRows = 512;
  constexpr uint32_t kSlotRingMask = 7u;
  if (!Platform::is_musa() || device_.unwrap().is_cpu() ||
      accepted_idxes.empty() || accepted_idxes.size() > kMaxFastAcceptedRows) {
    return false;
  }
  bool is_contig_prefix = batch_size == 1 && accepted_idxes.size() <= 16;
  if (is_contig_prefix) {
    for (size_t idx = 0; idx < accepted_idxes.size(); ++idx) {
      if (accepted_idxes[idx] != static_cast<int64_t>(idx)) {
        is_contig_prefix = false;
        break;
      }
    }
  }
  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  const int64_t num_accepted = static_cast<int64_t>(accepted_idxes.size());
  const uint32_t slot = (accepted_ctx_pin_ring_.seq++) & kSlotRingMask;
  torch::Tensor& pos_slot_pin = accepted_ctx_pin_ring_.ps_slots[slot];
  if (!pos_slot_pin.defined()) {
    pos_slot_pin = torch::empty({1024},
                                torch::TensorOptions()
                                    .dtype(torch::kInt32)
                                    .device(torch::kCPU)
                                    .pinned_memory(true));
  }
  int32_t* packed_ptr = pos_slot_pin.data_ptr<int32_t>();
  std::memcpy(packed_ptr,
              positions.data(),
              static_cast<size_t>(num_accepted) * sizeof(int32_t));
  std::memcpy(packed_ptr + num_accepted,
              new_cache_slots.data(),
              static_cast<size_t>(num_accepted) * sizeof(int32_t));
  if (is_contig_prefix) {
    context_hidden =
        flat_embeddings.narrow(/*dim=*/0, /*start=*/0, num_accepted);
    torch::Tensor packed_dev =
        pos_slot_pin.narrow(/*dim=*/0, /*start=*/0, /*length=*/2 * num_accepted)
            .to(device_.unwrap(), /*non_blocking=*/true);
    positions_device =
        packed_dev.narrow(/*dim=*/0, /*start=*/0, /*length=*/num_accepted);
    new_cache_slots_device =
        packed_dev.narrow(/*dim=*/0, /*start=*/num_accepted, num_accepted);
    return true;
  }
  torch::Tensor& idx_pin = accepted_ctx_pin_ring_.idx_slots[slot];
  if (!idx_pin.defined()) {
    idx_pin = torch::empty({512},
                           torch::TensorOptions()
                               .dtype(torch::kInt64)
                               .device(torch::kCPU)
                               .pinned_memory(true));
  }
  std::memcpy(idx_pin.data_ptr<int64_t>(),
              accepted_idxes.data(),
              static_cast<size_t>(num_accepted) * sizeof(int64_t));
  torch::Tensor idx_dev = idx_pin.narrow(/*dim=*/0, /*start=*/0, num_accepted)
                              .to(device_.unwrap(), /*non_blocking=*/true);
  torch::Tensor pos_slot_dev =
      pos_slot_pin.narrow(/*dim=*/0, /*start=*/0, /*length=*/2 * num_accepted)
          .to(device_.unwrap(), /*non_blocking=*/true);
  if (can_preslice_tp8_verify_hidden(flat_embeddings, num_accepted)) {
    const int64_t local_hidden_size = expected_context_hidden_size_ / 8;
    const int64_t slice_offset =
        static_cast<int64_t>(parallel_args_.tp_group_->rank()) *
        local_hidden_size;
    context_hidden =
        flat_embeddings.narrow(/*dim=*/1, slice_offset, local_hidden_size)
            .index_select(/*dim=*/0, idx_dev);
  } else {
    context_hidden = flat_embeddings.index_select(/*dim=*/0, idx_dev);
  }
  positions_device =
      pos_slot_dev.narrow(/*dim=*/0, /*start=*/0, /*length=*/num_accepted);
  new_cache_slots_device =
      pos_slot_dev.narrow(/*dim=*/0, /*start=*/num_accepted, num_accepted);
  return true;
}

}  // namespace xllm
