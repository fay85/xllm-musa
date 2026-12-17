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

#include "vlm_worker_impl.h"

#include <c10/core/DeviceGuard.h>
#include <folly/Unit.h>
#include <folly/futures/Future.h>
#include <glog/logging.h>
#include <pybind11/stl.h>
#include <torch/torch.h>

#include <cstdlib>
#include <memory>
#include <optional>
#include <utility>

#include "common/device_monitor.h"
#include "common/macros.h"
#include "common/metrics.h"
#include "core/framework/config/load_config.h"
#include "core/framework/kv_cache_transfer/kv_transfer_completion.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "framework/kv_cache/kv_cache.h"
#include "framework/model/model_input_params.h"
#include "framework/state_dict/state_dict.h"
#include "models/llm/py_causal_lm.h"
#include "models/model_registry.h"
#include "runtime/params_utils.h"
#include "util/scope_guard.h"
#include "util/threadpool.h"
#include "util/timer.h"

namespace xllm {

namespace {

void wait_input_ready_events(const ForwardInput& input, const Stream& stream) {
  CHECK(stream.wait_event(input.metadata_ready_event))
      << "failed to wait ForwardInput metadata ready event";
}

StreamEventPtr record_current_stream_event(const Device& device) {
  std::unique_ptr<Stream> stream = device.current_stream();
  StreamEventPtr event = stream->record_event();
  if (event == nullptr) {
    stream->synchronize();
  }
  return event;
}

torch::Tensor select_hidden_rows(const torch::Tensor& hidden_states,
                                 const torch::Tensor& selected_idxes) {
  if (!hidden_states.defined() || !selected_idxes.defined() ||
      selected_idxes.numel() == 0) {
    return torch::Tensor();
  }
  torch::Tensor idxes = selected_idxes.to(
      torch::dtype(torch::kLong).device(hidden_states.device()),
      /*non_blocking=*/false);
  return hidden_states.index_select(/*dim=*/0, idxes).contiguous();
}

}  // namespace

VLMWorkerImpl::VLMWorkerImpl(const ParallelArgs& parallel_args,
                             const torch::Device& device,
                             const runtime::Options& options)
    : WorkerImpl(parallel_args, device, options) {
  device_.set_device();
}

bool VLMWorkerImpl::init_model(ModelContext& context) {
  CHECK(model_ == nullptr) << "Model is already initialized.";

  // initialize model
  context.set_encoder_embedding_mode(false);
  model_ = create_vlm_model(context);
  CHECK(model_ != nullptr) << "Failed to create model.";
  model_executor_ = std::make_unique<Executor>(
      model_.get(), context.get_model_args(), device_, options_);
  model_executor_->set_dp_process_group(
      context.get_parallel_args().dp_local_process_group_);
  return true;
}

std::optional<ForwardOutput> VLMWorkerImpl::step(const ForwardInput& input) {
  if (::xllm::LoadConfig::get_instance().enable_manual_loader()) {
#if defined(USE_NPU)
    if (!enable_schedule_overlap()) {
      aclrtStream current_stream =
          c10_npu::getCurrentNPUStream(device_.index()).stream();
      atb::Context* atb_context =
          const_cast<atb::Context*>(context_.get_atb_context());
      atb_context->SetExecuteStream(current_stream);
      std::unique_ptr<Stream> stream = device_.current_stream();
      wait_input_ready_events(input, *stream);
      return step_internal(input, ForwardSyncPolicy::LEGACY);
    } else {
      SET_ATB_EXECUTE_STREAM(compute_stream_, device_, context_);
      wait_input_ready_events(input, *compute_stream_);
      return step_internal(input, ForwardSyncPolicy::LEGACY);
    }
#else
    std::unique_ptr<Stream> stream = device_.current_stream();
    wait_input_ready_events(input, *stream);
    return step_internal(input, ForwardSyncPolicy::LEGACY);
#endif
  }
  std::unique_ptr<Stream> stream = device_.current_stream();
  wait_input_ready_events(input, *stream);
  return step_internal(input, ForwardSyncPolicy::LEGACY);
}

std::optional<ForwardOutput> VLMWorkerImpl::execute_no_sync_on_stream(
    const ForwardInput& input,
    Stream& compute_stream) {
  return execute_no_sync_on_stream(
      input, compute_stream, /*record_ready_event=*/true);
}

std::optional<ForwardOutput> VLMWorkerImpl::execute_no_sync_on_stream(
    const ForwardInput& input,
    Stream& compute_stream,
    bool record_ready_event) {
  const ForwardSyncPolicy sync_policy = ForwardSyncPolicy::NO_SYNC;
  c10::StreamGuard stream_guard = compute_stream.set_stream_guard();
  if (::xllm::LoadConfig::get_instance().enable_manual_loader()) {
#if defined(USE_NPU)
    if (!enable_schedule_overlap()) {
      aclrtStream current_acl_stream =
          c10_npu::getCurrentNPUStream(device_.index()).stream();
      atb::Context* atb_context =
          const_cast<atb::Context*>(context_.get_atb_context());
      atb_context->SetExecuteStream(current_acl_stream);
      wait_input_ready_events(input, compute_stream);
      return step_internal(input, sync_policy, record_ready_event);
    } else {
      SET_ATB_EXECUTE_STREAM((&compute_stream), device_, context_);
      wait_input_ready_events(input, compute_stream);
      return step_internal(input, sync_policy, record_ready_event);
    }
#else
    wait_input_ready_events(input, compute_stream);
    return step_internal(input, sync_policy, record_ready_event);
#endif
  }
  wait_input_ready_events(input, compute_stream);
  return step_internal(input, sync_policy, record_ready_event);
}

std::vector<std::vector<int32_t>> VLMWorkerImpl::get_prompt_lookup_hints() {
  auto* python_model = dynamic_cast<PyCausalLM*>(model_.get());
  if (python_model == nullptr) {
    return {};
  }
  pybind11::gil_scoped_acquire gil;
  pybind11::object top_model = python_model->python_model();
  if (!pybind11::hasattr(top_model, "get_prompt_lookup_hints")) {
    return {};
  }
  return top_model.attr("get_prompt_lookup_hints")()
      .cast<std::vector<std::vector<int32_t>>>();
}

std::optional<ForwardOutput> VLMWorkerImpl::step_internal(
    const ForwardInput& input,
    ForwardSyncPolicy sync_policy,
    bool record_ready_event) {
  Timer timer;
  KVTransferCompletion kv_transfers;
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU) || \
    defined(USE_MUSA)
  std::shared_ptr<KVPushSynchronizerImpl> layer_synchronizer;
#endif
  std::unique_ptr<Stream> push_stream = device_.current_stream();
  bool push_finished = false;
  bool push_aborted = false;
  const std::vector<std::string> canonical_request_ids =
      canonical_transfer_request_ids(input.transfer_kv_infos);

  // Install cleanup before starting PUSH: startup and model execution can both
  // throw after a transfer has begun waiting for layer events. The current
  // stream must stop using those events before abort wakes the transfer.
  auto abort_push = [&]() {
    if (push_aborted) {
      return;
    }
    push_aborted = true;
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU) || \
    defined(USE_MUSA)
    if (layer_synchronizer) {
      CHECK_EQ(push_stream->synchronize(), 0);
      layer_synchronizer->abort();
    }
#endif
  };
  auto fail_aborted_push = [&]() {
    abort_push();
    if (options_.kv_cache_transfer_mode() == "PUSH" &&
        !canonical_request_ids.empty()) {
      KVTransferTaskResult result;
      result.request_ids = canonical_request_ids;
      result.error_code = KVTransferErrorCode::FAILED;
      kv_transfers.add(folly::makeSemiFuture(std::vector<KVTransferTaskResult>{
                           std::move(result)}),
                       canonical_request_ids);
    }
  };
  ScopeGuard push_guard([&]() {
    if (!push_finished) {
      abort_push();
      // Drain real writes before input/block ownership can leave this frame.
      // Do not enter cross-rank collectives while propagating an exception.
      kv_transfers.wait();
    }
  });
  if (options_.kv_cache_transfer_mode() == "PUSH" &&
      !input.transfer_kv_infos.empty()) {
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU) || \
    defined(USE_MUSA)
#if defined(USE_NPU)
    layer_synchronizer = std::make_shared<NPULayerSynchronizerImpl>(
        context_.get_model_args().n_layers());
#elif defined(USE_MLU)
    layer_synchronizer = std::make_shared<MLULayerSynchronizerImpl>(
        context_.get_model_args().n_layers());
#elif defined(USE_DCU)
    layer_synchronizer = std::make_shared<DCULayerSynchronizerImpl>(
        context_.get_model_args().n_layers());
#elif defined(USE_MUSA)
    layer_synchronizer = std::make_shared<MUSALayerSynchronizer>(
        context_.get_model_args().n_layers());
#endif
    CHECK(kv_cache_transfer_ != nullptr);
    const_cast<ModelInputParams&>(input.input_params)
        .parallel.layer_synchronizer = layer_synchronizer;
    kv_transfers.add(
        kv_cache_transfer_->push_kv_blocks_async(input.transfer_kv_infos,
                                                 context_.get_parallel_args(),
                                                 layer_synchronizer,
                                                 is_spec_draft_),
        canonical_request_ids);
#else
    LOG(FATAL) << "VLM KV PUSH requires a supported transfer platform";
#endif
  }
  auto finish_push = [&]() {
    static const bool pd_xfer_prof = []() {
      const char* e = std::getenv("XLLM_PD_TRANSFER_PROFILE");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    Timer wait_t;
    KvPushFailureIds failures =
        finalize_kv_push_failures(kv_transfers,
                                  input.transfer_kv_infos,
                                  options_.kv_cache_transfer_mode(),
                                  options_.instance_role(),
                                  context_.get_parallel_args(),
                                  device_);
    if (pd_xfer_prof && options_.kv_cache_transfer_mode() == "PUSH" &&
        !input.transfer_kv_infos.empty()) {
      LOG(INFO) << "[PD_XFER_PROF] mode=PUSH_WAIT ns="
                << (is_spec_draft_ ? "SPEC" : "MAIN")
                << " rank=" << context_.get_parallel_args().rank()
                << " tail_wait_ms=" << wait_t.elapsed_milliseconds()
                << " transfers=" << input.transfer_kv_infos.size();
    }
    push_finished = true;
    return failures;
  };
  const bool empty_shard =
      input.input_params.meta.num_sequences == 0 &&
      (!input.token_ids.defined() || input.token_ids.numel() == 0);
  if (empty_shard) {
    fail_aborted_push();
    ForwardOutput output;
    KvPushFailureIds failures = finish_push();
    output.failed_request_ids = std::move(failures.failed_request_ids);
    output.unsafe_request_ids = std::move(failures.unsafe_request_ids);
    return output;
  }

  // TODO guojinrong, to adapt multi stream parallel later
  // Wave 4D: device-side skip of greedy argmax head on non-greedy decode
  // (0 extra DecodeGraph entries, 0 touch on greedy w5q_dual).
  const bool need_skip_greedy_override =
      !input.input_params.meta.skip_greedy_head && !is_spec_draft_ &&
      input.input_params.meta.batch_forward_type.is_decode() &&
      !input.sampling_params.all_greedy_sample &&
      input.sampling_params.selected_token_idxes.defined() &&
      !input.skip_sampling_for_logits_only;
  std::optional<ModelInputParams> patched_input_params;
  const ModelInputParams* eff_input_params = &input.input_params;
  if (need_skip_greedy_override) {
    patched_input_params.emplace(input.input_params);
    patched_input_params->meta.skip_greedy_head = true;
    eff_input_params = &(*patched_input_params);
  }
  // call model executor forward to get hidden states
  auto model_output = model_executor_->forward(
      input.token_ids, input.positions, kv_caches_, *eff_input_params);
  if (!model_output.hidden_states.defined()) {
    fail_aborted_push();
    KvPushFailureIds failures = finish_push();

    if (!failures.failed_request_ids.empty()) {
      return make_failed_output(std::move(failures.failed_request_ids),
                                std::move(failures.unsafe_request_ids));
    }
    return std::nullopt;
  }
  auto& sampling_params = input.sampling_params;
  const bool has_aux_hidden_states = model_output.aux_hidden_states.defined();
  torch::Tensor logits;
  torch::Tensor lm_head_selected_token_idxes;
  torch::Tensor selected_hidden_from_lm_head;
  torch::Tensor selected_aux_hidden;
  torch::Tensor selected_hidden_for_target_cache;
  torch::Tensor fast_greedy_next_tokens;
  torch::Tensor fast_topk_next_tokens;
  torch::Tensor fast_sparse_target_ids;
  torch::Tensor fast_sparse_target_probs;
  torch::Tensor deferred_local_logits;
  bool deferred_local_logits_is_static = true;
  if (sampling_params.selected_token_idxes.defined()) {
    lm_head_selected_token_idxes = choose_lm_head_selected_token_idxes(
        sampling_params.selected_token_idxes,
        input.input_params,
        context_.get_parallel_args(),
        model_output.hidden_states.size(0),
        model_output.hidden_states.device());
    static const bool target_greedy_local_head = []() {
      const char* e = std::getenv("XLLM_DSV41_TARGET_GREEDY_LOCAL_HEAD");
      return e == nullptr || std::strcmp(e, "0") != 0;
    }();
    static const bool fast_greedy_verify_on = []() {
      const char* e = std::getenv("XLLM_DSV4_FAST_GREEDY_VERIFY");
      return e != nullptr && std::strcmp(e, "0") != 0;
    }();
    const bool can_zero_ag_greedy =
        target_greedy_local_head && !is_spec_draft_ &&
        (!options_.enable_speculative_decode() ||
         !input.input_params.meta.batch_forward_type.is_decode() ||
         fast_greedy_verify_on) &&
        !input.skip_sampling_for_logits_only &&
        sampling_params.all_greedy_sample &&
        !sampling_params.logprobs && !sampling_params.return_probs &&
        !sampling_params.filter_bitmask.defined() &&
        !sampling_params.filter_mask.defined() &&
        !sampling_params.frequency_penalties.defined() &&
        !sampling_params.presence_penalties.defined() &&
        !sampling_params.repetition_penalties.defined();
    if (can_zero_ag_greedy) {
      if (model_output.precomputed_greedy_tokens.defined() &&
          input.input_params.meta.batch_forward_type.is_decode() &&
          has_aux_hidden_states &&
          lm_head_selected_token_idxes.numel() ==
              model_output.precomputed_greedy_tokens.size(0)) {
        fast_greedy_next_tokens = model_output.precomputed_greedy_tokens;
        LOG_FIRST_N(INFO, 2) << "V41_W5Q_VLM_WORKER_PRECOMP_GREEDY_HIT rows="
                             << fast_greedy_next_tokens.size(0);
      } else if (auto* vlm_model = dynamic_cast<CausalVLM*>(model_.get())) {
        fast_greedy_next_tokens = vlm_model->greedy_tokens(
            model_output.hidden_states, lm_head_selected_token_idxes,
            selected_hidden_from_lm_head);
      }
    } else {
      static const bool fast_topk_sampling_on = []() {
        const char* e = std::getenv("XLLM_DSV41_FAST_TOPK_SAMPLING");
        return e == nullptr || std::strcmp(e, "0") != 0;
      }();
      const bool can_fast_topk_sampling =
          fast_topk_sampling_on && !is_spec_draft_ &&
          !input.skip_sampling_for_logits_only &&
          !sampling_params.logprobs && !sampling_params.return_probs &&
          !sampling_params.logprob_token_ids.defined() &&
          !sampling_params.filter_bitmask.defined() &&
          !sampling_params.filter_mask.defined() &&
          sampling_params.sample_idxes.defined() &&
          sampling_params.selected_token_idxes.numel() ==
              sampling_params.sample_idxes.numel() &&
          sampling_params.top_k.defined() &&
          sampling_params.all_valid_small_topk &&
          sampling_params.max_top_k >= 1 &&
          sampling_params.max_top_k <= 256 &&
          sampling_params.do_sample.defined();
      if (can_fast_topk_sampling) {
        if (auto* vlm_model = dynamic_cast<CausalVLM*>(model_.get())) {
          const torch::Tensor precomp_local =
              (model_output.precomputed_local_logits.defined() &&
               input.input_params.meta.batch_forward_type.is_decode() &&
               has_aux_hidden_states &&
               lm_head_selected_token_idxes.numel() ==
                   model_output.precomputed_local_logits.size(0))
                  ? model_output.precomputed_local_logits
                  : torch::Tensor();
          const bool w5_penalty_table_active =
              sampling_params.penalty_slot_ids.defined();
          if (input.defer_fast_topk_to_spec_verify &&
              precomp_local.defined() && precomp_local.is_contiguous() &&
              precomp_local.dim() == 2 &&
              precomp_local.scalar_type() == torch::kBFloat16 &&
              (w5_penalty_table_active ||
               (!sampling_params.unique_token_ids.defined() &&
                !sampling_params.frequency_penalties.defined() &&
                !sampling_params.presence_penalties.defined() &&
                !sampling_params.repetition_penalties.defined()))) {
            deferred_local_logits = precomp_local;
            deferred_local_logits_is_static = true;
          } else if (input.defer_fast_topk_to_spec_verify &&
                     w5_penalty_table_active) {
            // Eager non-graph decode step where precomp_local was not
            // produced: materialize this rank's local BF16 logits shard
            // so DFlash validate applies the GPU-resident penalty table.
            torch::Tensor full_logits = model_->logits(
                model_output.hidden_states,
                lm_head_selected_token_idxes,
                selected_hidden_from_lm_head);
            const auto* tp_group = context_.get_parallel_args().tp_group_;
            const int64_t world =
                (tp_group != nullptr && tp_group->world_size() > 1)
                    ? tp_group->world_size()
                    : int64_t{1};
            const int64_t rank = (world > 1) ? tp_group->rank() : int64_t{0};
            if (full_logits.defined() && full_logits.dim() == 2 &&
                full_logits.size(1) % world == 0) {
              const int64_t v_local = full_logits.size(1) / world;
              torch::Tensor shard =
                  (world > 1) ? full_logits.narrow(1, rank * v_local, v_local)
                              : full_logits;
              if (shard.scalar_type() != torch::kBFloat16) {
                shard = shard.to(torch::kBFloat16);
              }
              deferred_local_logits = shard.contiguous();
              deferred_local_logits_is_static = false;
            }
          } else if (!vlm_model->fast_topk_sample(model_output.hidden_states,
                                                  (input.input_params.meta.batch_forward_type.is_decode() &&
                                                   model_output.precomputed_greedy_tokens.defined() &&
                                                   lm_head_selected_token_idxes.numel() ==
                                                       model_output.hidden_states.size(0))
                                                      ? torch::Tensor()
                                                      : lm_head_selected_token_idxes,
                                                  sampling_params,
                                                  sampling_params.max_top_k,
                                                  selected_hidden_from_lm_head,
                                                  fast_topk_next_tokens,
                                                  fast_sparse_target_ids,
                                                  fast_sparse_target_probs,
                                                  precomp_local)) {
            fast_topk_next_tokens = torch::Tensor();
            fast_sparse_target_ids = torch::Tensor();
            fast_sparse_target_probs = torch::Tensor();
          }
        }
      }
      if (input.defer_fast_topk_to_spec_verify &&
          sampling_params.penalty_slot_ids.defined()) {
        CHECK(deferred_local_logits.defined())
            << "V41_W5D_PENALTY_TABLE_DEFER_MISS: failed to materialize "
               "deferred local logits for GPU penalty table batch "
               "(can_fast_topk=" << can_fast_topk_sampling << ")";
      }
    }
    if (options_.enable_speculative_decode()) {
      if (fast_greedy_next_tokens.defined()) {
        logits = torch::empty({fast_greedy_next_tokens.size(0), 0},
                              model_output.hidden_states.options());
      } else if (fast_topk_next_tokens.defined()) {
        logits = torch::empty({fast_topk_next_tokens.size(0), 0},
                              model_output.hidden_states.options());
      } else if (deferred_local_logits.defined()) {
        logits = torch::empty({deferred_local_logits.size(0), 0},
                              model_output.hidden_states.options());
      } else {
        logits = model_->logits(model_output.hidden_states,
                                lm_head_selected_token_idxes,
                                selected_hidden_from_lm_head);
      }
      // Wave 5C-FIX1: On prefill (!is_decode && !is_spec_draft), selected_aux_hidden
      // is unused (line 387 returns full/tail embeddings directly), and under
      // ZEROCOPY_PREFILL_TAIL aux_hidden_states only holds the last 128 rows so
      // indexing with full-prompt lm_head_selected_token_idxes would OOB!
      const bool is_target_prefill =
          !input.input_params.meta.batch_forward_type.is_decode() &&
          !is_spec_draft_;
      static const bool w5r_zcopy_aux = []() {
        const char* e = std::getenv("XLLM_DSV41_W5R_ZERO_COPY_AUX_HIDDEN");
        return e == nullptr || !(e[0] == '0' && e[1] == '\0');
      }();
      if (has_aux_hidden_states && !is_target_prefill) {
        const bool fast_decode_hit =
            (fast_greedy_next_tokens.defined() &&
             model_output.precomputed_greedy_tokens.defined()) ||
            (fast_topk_next_tokens.defined() &&
             (model_output.precomputed_local_logits.defined() ||
              model_output.precomputed_greedy_tokens.defined())) ||
            deferred_local_logits.defined();
        if (w5r_zcopy_aux && fast_decode_hit &&
            input.input_params.meta.batch_forward_type.is_decode() &&
            lm_head_selected_token_idxes.numel() == model_output.aux_hidden_states.size(0)) {
          selected_aux_hidden = model_output.aux_hidden_states;
          LOG_FIRST_N(INFO, 2) << "V41_W5R_ZERO_COPY_AUX_HIDDEN_HIT rows="
                               << selected_aux_hidden.size(0);
        } else {
          selected_aux_hidden = select_hidden_rows(model_output.aux_hidden_states,
                                                   lm_head_selected_token_idxes);
        }
      } else if (selected_hidden_from_lm_head.defined()) {
        selected_hidden_for_target_cache = selected_hidden_from_lm_head;
      } else if (!input.input_params.meta.batch_forward_type.is_decode() &&
                 !is_spec_draft_ && !has_aux_hidden_states) {
        selected_hidden_for_target_cache = select_hidden_rows(
            model_output.hidden_states, lm_head_selected_token_idxes);
      }
    } else if (fast_greedy_next_tokens.defined()) {
      logits = torch::empty({fast_greedy_next_tokens.size(0), 0},
                            model_output.hidden_states.options());
    } else if (fast_topk_next_tokens.defined()) {
      logits = torch::empty({fast_topk_next_tokens.size(0), 0},
                            model_output.hidden_states.options());
    } else {
      logits = model_->logits(model_output.hidden_states,
                              lm_head_selected_token_idxes);
    }
  }

  if (!enable_schedule_overlap() && !driver_ && !dp_driver_ &&
      !options_.enable_speculative_decode()) {
    if (sync_policy == ForwardSyncPolicy::LEGACY) {
      auto ret = device_.synchronize_default_stream();
      (void)ret;
    }
    auto failures = finish_push();
    if (!failures.failed_request_ids.empty()) {
      return make_failed_output(std::move(failures.failed_request_ids),
                                std::move(failures.unsafe_request_ids));
    }
    return std::nullopt;
  }

  ForwardOutput output;
  if (sampling_params.selected_token_idxes.defined()) {
    if (!input.skip_sampling_for_logits_only) {
      if (fast_greedy_next_tokens.defined()) {
        output.sample_output.next_tokens = std::move(fast_greedy_next_tokens);
      } else if (fast_topk_next_tokens.defined()) {
        output.sample_output.next_tokens = std::move(fast_topk_next_tokens);
        output.sparse_target_ids = std::move(fast_sparse_target_ids);
        output.sparse_target_probs = std::move(fast_sparse_target_probs);
      } else if (deferred_local_logits.defined()) {
        output.precomputed_local_logits = std::move(deferred_local_logits);
        output.precomputed_local_logits_is_static =
            deferred_local_logits_is_static;
      } else {
        output.sample_output = sampler_->forward(logits, sampling_params);
      }
      synchronize_sampled_tokens_for_schedule_overlap(
          output.sample_output.next_tokens, sampling_params);
      output.filter_bitmask_applied_to_logits =
          sampling_params.filter_bitmask.defined();
      output.filter_mask_applied_to_logits =
          !sampling_params.filter_bitmask.defined() &&
          sampling_params.filter_mask.defined();
    }
    output.logits = logits;
    COUNTER_ADD(execution_latency_seconds_sampling, timer.elapsed_seconds());

    // carry over the sampling params
    output.do_sample = sampling_params.do_sample;
    output.logprobs = sampling_params.logprobs;
    output.max_top_logprobs = sampling_params.max_top_logprobs;
  }
  // Keep CTC side outputs independently of the encoder embedding cache.
  // Restore outputs by key for audio items carried in this step.
  auto& mm_data = input.input_params.multimodal.mm_data;
  if (mm_data.valid()) {
    MMSideOutputCacheVisitor cache_visitor(mm_side_output_cache_);
    mm_data.foreach (static_cast<MMData::IVisitor&>(cache_visitor));
    MMSideOutputCollectVisitor ctc_output(
        input.input_params.meta.num_sequences);
    mm_data.foreach (static_cast<MMData::IVisitor&>(ctc_output));
    output.sample_output.mm_dict_vec = ctc_output.finish();
  }

  if (options_.enable_speculative_decode()) {
    torch::Tensor embeddings;
    if (has_aux_hidden_states) {
      embeddings = model_output.aux_hidden_states;
    } else {
      embeddings = model_output.hidden_states;
    }
    if (!input.input_params.meta.batch_forward_type.is_decode() &&
        !is_spec_draft_) {
      output.sample_output.embeddings = embeddings;
      if (selected_hidden_for_target_cache.defined()) {
        output.sample_output.selected_embeddings =
            selected_hidden_for_target_cache;
      }
    } else if (sampling_params.selected_token_idxes.defined()) {
      if (selected_aux_hidden.defined()) {
        output.sample_output.embeddings = selected_aux_hidden;
      } else if (selected_hidden_from_lm_head.defined()) {
        output.sample_output.embeddings = selected_hidden_from_lm_head;
      } else {
        output.sample_output.embeddings =
            select_hidden_rows(embeddings, lm_head_selected_token_idxes);
      }
    }
  }

  KvPushFailureIds push_failures = finish_push();
  output.failed_request_ids = std::move(push_failures.failed_request_ids);
  output.unsafe_request_ids = std::move(push_failures.unsafe_request_ids);
  if (sync_policy == ForwardSyncPolicy::NO_SYNC) {
    output.retained_inputs.emplace_back(std::make_shared<ForwardInput>(input));
    if (record_ready_event && enable_schedule_overlap()) {
      output.ready_event = record_current_stream_event(device_);
    }
    return output;
  }

  int32_t ret = device_.synchronize_default_stream();
  CHECK_EQ(ret, 0) << "synchronize_default_stream failed";
  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());
  DeviceMonitor::get_instance().update_active_activation_memory(
      device_.index());
  return output;
}

std::optional<ForwardOutput> VLMWorkerImpl::step_for_schedule_overlap(
    ForwardInput& input) {
  if (has_linear_attention_layers(context_.get_model_args())) {
    c10::StreamGuard state_guard = compute_stream_->set_stream_guard();
    prepare_linear_state_cache(input.input_params);
  }
  return execute_no_sync_on_stream(input, *compute_stream_);
}

ForwardInput
VLMWorkerImpl::update_input_by_last_step_output_for_schedule_overlap(
    ForwardInput& input) {
  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  CHECK(compute_stream_->wait_event(last_step_output_.ready_event))
      << "failed to wait last step output ready event";
  // Order replace_token's in-place token_ids rewrite after the async H2D that
  // fills token_ids on prepare_stream_.
  wait_input_ready_events(input, *compute_stream_);
  return update_input_by_last_step_output(input);
}

}  // namespace xllm
