/* Copyright 2025 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "llm_worker_impl.h"

#include <c10/core/DeviceGuard.h>
#include <folly/Unit.h>
#include <folly/futures/Future.h>
#include <glog/logging.h>
#include <torch/torch.h>

#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
#include <c10/musa/MUSAGuard.h>
#include <musa_runtime.h>
#endif

#include <memory>
#include <optional>
#include <utility>

#include "common/device_monitor.h"
#include "common/metrics.h"
#include "common/types.h"
#include "core/common/global_flags.h"
#include "core/framework/config/beam_search_config.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "framework/kv_cache/kv_cache.h"
#include "framework/model/model_input_params.h"
#include "framework/state_dict/state_dict.h"
#if defined(USE_CUDA) || defined(USE_ILU) || defined(USE_MUSA)
#include "layers/cuda/flashinfer_workspace.h"
#endif
#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
#include "kernels/musa/musa_ops_api.h"
#endif
#include "models/model_registry.h"
#include "util/env_var.h"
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

#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
void synchronize_musa_device(const Device& device, const char* operation) {
  c10::musa::MUSAGuard device_guard(device.index());
  const musaError_t status = musaDeviceSynchronize();
  CHECK_EQ(status, musaSuccess)
      << operation << ": " << musaGetErrorString(status);
}
#endif

}  // namespace

LLMWorkerImpl::LLMWorkerImpl(const ParallelArgs& parallel_args,
                             const torch::Device& device,
                             const runtime::Options& options)
    : WorkerImpl(parallel_args, device, options) {
  device_.set_device();
#if defined(USE_CUDA) || defined(USE_MUSA)
  threadpool_.schedule([this]() mutable {
    // initialize flashinfer workspace
    ::xllm::layer::flashinfer::FlashinferWorkspace::get_instance().initialize(
        device_);
  });
#endif
}

bool LLMWorkerImpl::init_model(ModelContext& context) {
  CHECK(model_ == nullptr) << "Model is already initialized.";

  // Try to create a causal LM model
  model_ = create_llm_model(context);

  // Dont find model in causal models
  CHECK(model_ != nullptr) << "Failed to create model.";
  model_executor_ = std::make_unique<Executor>(
      model_.get(), context.get_model_args(), device_, options_);

  if (::xllm::EPLBConfig::get_instance().enable_eplb()) {
    eplb_executor_ = std::make_unique<EplbExecutor>(model_.get(), device_);
  }

  if (::xllm::BeamSearchConfig::get_instance().enable_beam_search_kernel()) {
    beam_searcher_ = std::make_unique<BeamSearcher>();
  }
  return true;
}

std::optional<ForwardOutput> LLMWorkerImpl::step_no_sync(
    const ForwardInput& input) {
  ForwardInput input_on_device;
  prepare_work_before_execute(input, input_on_device);
  std::unique_ptr<Stream> current_stream = device_.current_stream();
  return execute_no_sync_on_stream(input_on_device, *current_stream);
}

std::optional<ForwardOutput> LLMWorkerImpl::execute_no_sync_on_stream(
    const ForwardInput& input,
    Stream& compute_stream) {
  const ForwardSyncPolicy sync_policy = ForwardSyncPolicy::NO_SYNC;
  c10::StreamGuard stream_guard = compute_stream.set_stream_guard();
  if (::xllm::LoadConfig::get_instance().enable_manual_loader()) {
#if defined(USE_NPU)
    if (!enable_schedule_overlap() && options_.backend() == "llm") {
      aclrtStream current_acl_stream =
          c10_npu::getCurrentNPUStream(device_.index()).stream();
      atb::Context* atb_context =
          const_cast<atb::Context*>(context_.get_atb_context());
      atb_context->SetExecuteStream(current_acl_stream);
      wait_input_ready_events(input, compute_stream);
      return step_internal(input, sync_policy);
    } else {
      SET_ATB_EXECUTE_STREAM((&compute_stream), device_, context_);
      wait_input_ready_events(input, compute_stream);
      return step_internal(input, sync_policy);
    }
#else
    wait_input_ready_events(input, compute_stream);
    return step_internal(input, sync_policy);
#endif
  }
  wait_input_ready_events(input, compute_stream);
  return step_internal(input, sync_policy);
}

std::optional<ForwardOutput> LLMWorkerImpl::step(const ForwardInput& input) {
  if (::xllm::LoadConfig::get_instance().enable_manual_loader()) {
#if defined(USE_NPU)
    if (!enable_schedule_overlap() && options_.backend() == "llm") {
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

folly::SemiFuture<std::optional<ForwardOutput>>
LLMWorkerImpl::step_async_no_sync(const ForwardInput& input) {
  CHECK(!enable_schedule_overlap())
      << "step_async_no_sync is only supported for non-overlap workers";
  ForwardInput input_on_device;

  prepare_work_before_execute(input, input_on_device);

  folly::Promise<std::optional<ForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this,
                        input = std::move(input_on_device),
                        promise = std::move(promise)]() mutable {
    if (hierarchy_kv_cache_transfer_ != nullptr) {
      hierarchy_kv_cache_transfer_->set_layer_synchronizer(input.input_params);
    }

    const auto output = this->step_no_sync(input);
    promise.setValue(output);
  });
  return future;
}

std::optional<ForwardOutput> LLMWorkerImpl::step_for_schedule_overlap(
    const ForwardInput& input) {
#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
  const bool has_decode =
      input.input_params.meta.batch_forward_type.has_decode();
  if (!has_decode) {
    // A sequential request can enter prefill while the previous request's
    // final decode Graph is still completing on the device.  The periodic
    // last-output synchronization below is only reached by decode steps, so
    // it cannot drain this decode-to-prefill boundary.  Drain it by default on
    // MUSA; the environment switch remains available for controlled A/B.  It
    // runs at most once per request and therefore adds no per-token TPOT cost.
    static const bool synchronize_request_boundary = util::get_bool_env(
        "XLLM_MUSA_SCHEDULE_OVERLAP_REQUEST_BOUNDARY_SYNC", true);
    static const bool synchronize_request_boundary_event =
        util::get_bool_env(
            "XLLM_MUSA_SCHEDULE_OVERLAP_REQUEST_BOUNDARY_EVENT_HOST_SYNC",
            true);
    static const bool wait_request_boundary_event_on_stream =
        util::get_bool_env(
            "XLLM_MUSA_SCHEDULE_OVERLAP_REQUEST_BOUNDARY_EVENT_STREAM_WAIT",
            true);
    static const bool synchronize_request_boundary_device =
        util::get_bool_env(
            "XLLM_MUSA_SCHEDULE_OVERLAP_REQUEST_BOUNDARY_DEVICE_SYNC", true);
    if (schedule_overlap_seen_decode_ && synchronize_request_boundary) {
      c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
      LOG_FIRST_N(INFO, 1)
          << "[MUSA_SCHEDULE_OVERLAP] decode-to-prefill device sync begin";
      if (wait_request_boundary_event_on_stream &&
          last_step_output_.ready_event != nullptr) {
        CHECK(compute_stream_->wait_event(last_step_output_.ready_event))
            << "failed to wait previous request output before prefill";
      }
      if (synchronize_request_boundary_event &&
          last_step_output_.ready_event != nullptr) {
        last_step_output_.ready_event->c10_event().synchronize();
      }
      if (synchronize_request_boundary_device) {
        synchronize_musa_device(
            device_,
            "failed to drain all MUSA streams at schedule-overlap "
            "decode-to-prefill boundary");
      }
      LOG_FIRST_N(INFO, 1)
          << "[MUSA_SCHEDULE_OVERLAP] decode-to-prefill boundary sync end, "
          << "event_stream_wait=" << wait_request_boundary_event_on_stream
          << ", "
          << "event_host_sync=" << synchronize_request_boundary_event << ", "
          << "device_sync=" << synchronize_request_boundary_device;
      // Start every sequential request from the validated host-fence phase.
      // Leaving the phase request-history-dependent reproduces truncated
      // outputs on otherwise identical long requests.
      schedule_overlap_decode_step_ = 0;
    }
    schedule_overlap_seen_decode_ = false;
  } else {
    schedule_overlap_seen_decode_ = true;
  }
#endif
  return execute_no_sync_on_stream(input, *compute_stream_);
}

ForwardInput
LLMWorkerImpl::update_input_by_last_step_output_for_schedule_overlap(
    ForwardInput& input) {
  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
  // Optional diagnostic fence for the prepare-stream metadata edge.  The
  // normal device-side wait below is the production path; keep the host wait
  // available for controlled stream-ordering A/Bs.
  static const bool synchronize_metadata_event = util::get_bool_env(
      "XLLM_MUSA_SCHEDULE_OVERLAP_METADATA_EVENT_HOST_SYNC", false);
  if (synchronize_metadata_event && input.metadata_ready_event != nullptr) {
    input.metadata_ready_event->c10_event().synchronize();
    LOG_FIRST_N(INFO, 1)
        << "[MUSA_SCHEDULE_OVERLAP] metadata-ready event host sync active";
  }
#endif
  // The worker prepare stream fills input.token_ids asynchronously.  Wait for
  // that copy before replacing the schedule-overlap placeholder; otherwise a
  // late H2D copy can overwrite the real token with -1 again.  The normal
  // execute path also waits on this event, but doing so there is too late for
  // the replacement kernel.
  CHECK(compute_stream_->wait_event(input.metadata_ready_event))
      << "failed to wait input metadata ready event before token replacement";
#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
  static const bool synchronize_last_output_event = util::get_bool_env(
      "XLLM_MUSA_SCHEDULE_OVERLAP_LAST_OUTPUT_EVENT_HOST_SYNC", false);
  static const int64_t synchronize_last_output_interval = util::get_int_env(
      "XLLM_MUSA_SCHEDULE_OVERLAP_LAST_OUTPUT_HOST_SYNC_INTERVAL", 0);
  const int64_t current_decode_step = schedule_overlap_decode_step_++;
  const bool synchronize_last_output_periodically =
      synchronize_last_output_interval > 0 &&
      (current_decode_step % synchronize_last_output_interval == 0);
  static const bool synchronize_device_periodically = util::get_bool_env(
      "XLLM_MUSA_SCHEDULE_OVERLAP_PERIODIC_DEVICE_SYNC", true);
  if ((synchronize_last_output_event ||
       synchronize_last_output_periodically) &&
      last_step_output_.ready_event != nullptr) {
    last_step_output_.ready_event->c10_event().synchronize();
    if (synchronize_last_output_periodically &&
        synchronize_device_periodically) {
      synchronize_musa_device(
          device_,
          "failed to drain MUSA Graph streams at periodic schedule-overlap "
          "boundary");
    }
    LOG_FIRST_N(INFO, 1)
        << "[MUSA_SCHEDULE_OVERLAP] last-output event host sync active, "
           "interval="
        << (synchronize_last_output_event ? 1
                                          : synchronize_last_output_interval)
        << ", device_sync="
        << (synchronize_last_output_periodically &&
            synchronize_device_periodically);
  }
#endif
  CHECK(compute_stream_->wait_event(last_step_output_.ready_event))
      << "failed to wait last step output ready event";
#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
  static const bool synchronize_overlap_input = util::get_bool_env(
      "XLLM_MUSA_SCHEDULE_OVERLAP_INPUT_SYNC", false);
  if (synchronize_overlap_input) {
    CHECK_EQ(compute_stream_->synchronize(), 0)
        << "failed to synchronize schedule-overlap input dependencies";
    LOG_FIRST_N(INFO, 1)
        << "[MUSA_SCHEDULE_OVERLAP] input dependency host sync active";
  }
  static const bool use_explicit_replace_stream = util::get_bool_env(
      "XLLM_MUSA_SCHEDULE_OVERLAP_EXPLICIT_REPLACE_STREAM", false);
  bool replaced_on_explicit_stream = false;
  if (use_explicit_replace_stream) {
    void* raw_compute_stream =
        reinterpret_cast<void*>(compute_stream_->get_stream()->stream());
    replaced_on_explicit_stream = xllm::kernel::musa::replace_token(
        input.token_ids,
        last_step_output_.sample_output.next_tokens,
        raw_compute_stream);
    if (replaced_on_explicit_stream) {
      LOG_FIRST_N(INFO, 1)
          << "[MUSA_SCHEDULE_OVERLAP] explicit compute-stream token "
             "replacement active";
    }
  }
  if (!replaced_on_explicit_stream) {
    input = update_input_by_last_step_output(input);
  }
  return input;
#else
  return update_input_by_last_step_output(input);
#endif
}

std::optional<ForwardOutput> LLMWorkerImpl::step_internal(
    const ForwardInput& input,
    ForwardSyncPolicy sync_policy) {
  MULTI_MODEL_STEP_LOCK(::xllm::KVCacheConfig::get_instance().enable_xtensor());

  Timer timer;
  auto& sampling_params = input.sampling_params;

  std::vector<folly::SemiFuture<bool>> futures;

  if (options_.kv_cache_transfer_mode() == "PUSH" &&
      !input.transfer_kv_infos.empty()) {
#if defined(USE_NPU)
    std::shared_ptr<NPULayerSynchronizerImpl> layer_synchronizer =
        std::make_shared<NPULayerSynchronizerImpl>(
            context_.get_model_args().n_layers());
#elif defined(USE_MLU)
    std::shared_ptr<MLULayerSynchronizerImpl> layer_synchronizer =
        std::make_shared<MLULayerSynchronizerImpl>(
            context_.get_model_args().n_layers());
#elif defined(USE_DCU)
    std::shared_ptr<DCULayerSynchronizerImpl> layer_synchronizer =
        std::make_shared<DCULayerSynchronizerImpl>(
            context_.get_model_args().n_layers());
#endif
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
    const_cast<ModelInputParams*>(&(input.input_params))
        ->parallel.layer_synchronizer = layer_synchronizer;

    futures.emplace_back(
        kv_cache_transfer_->push_kv_blocks_async(input.transfer_kv_infos,
                                                 context_.get_parallel_args(),
                                                 layer_synchronizer,
                                                 is_spec_draft_));
#endif
  }
  if (::xllm::EPLBConfig::get_instance().enable_eplb()) {
    eplb_executor_->eplb_execute(input.input_params.expert.eplb_info);
  }

  // call model executor forward to get hidden states
  auto model_output = model_executor_->forward(
      input.token_ids, input.positions, kv_caches_, input.input_params);
  if (!model_output.hidden_states.defined()) {
    return std::nullopt;
  }

  torch::Tensor logits;
  torch::Tensor selected_hidden_from_lm_head;
  if (sampling_params.selected_token_idxes.defined()) {
    torch::Tensor selected_token_idxes = sampling_params.selected_token_idxes;
    if (model_output.hidden_states.defined() &&
        selected_token_idxes.device() != model_output.hidden_states.device()) {
      selected_token_idxes = selected_token_idxes
                                 .to(model_output.hidden_states.device(),
                                     /*non_blocking=*/false)
                                 .contiguous();
    }
    if (options_.cp_size() > 1) {
      logits = model_->logits(model_output.hidden_states,
                              selected_token_idxes,
                              selected_hidden_from_lm_head);
    } else {
      logits = model_->logits(model_output.hidden_states, selected_token_idxes);
    }
  }

  ForwardOutput output;
  output.dsa_topk_indices = model_output.dsa_topk_indices;
  if (::xllm::EPLBConfig::get_instance().enable_eplb()) {
    output.expert_load_data = expert_load_data_;
    output.prepared_layer_id = eplb_executor_->get_ready_layer_id();
    if (output.prepared_layer_id != -1) {
      eplb_executor_->reset_ready_layer_id();
    }
  }

  if (!enable_schedule_overlap() && !driver_ && !dp_driver_ &&
      !options_.enable_speculative_decode()) {
    MULTI_MODEL_STEP_UNLOCK();
    if (sync_policy == ForwardSyncPolicy::NO_SYNC) {
      return std::nullopt;
    }
    auto ret = device_.synchronize_default_stream();
    // in p-d disaggregation scene, all micro batches should be in same
    // prefill/decode stage, so, to judge transfer_kv_infos.empty,
    if (options_.kv_cache_transfer_mode() == "PUSH" &&
        !input.transfer_kv_infos.empty()) {
      auto results =
          folly::collectAll(futures).within(std::chrono::seconds(60)).get();
      for (const auto& result : results) {
        // TODO: Add error handling
        if (!result.value()) {
          LOG(ERROR) << "kv_cache_transfer_ failed";
          break;
        }
      }
    }
    if (::xllm::EPLBConfig::get_instance().enable_eplb()) {
      return output;
    }
    return std::nullopt;
  }

  // driver prepare model output
  if (sampling_params.selected_token_idxes.defined()) {
    output.logits = logits;
    output.do_sample = sampling_params.do_sample;
    output.logprobs = sampling_params.logprobs;
    output.max_top_logprobs = sampling_params.max_top_logprobs;
    if (!input.skip_sampling_for_logits_only) {
      auto sample_output = sampler_->forward(logits, sampling_params);

#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
      static const bool use_future_token_buffer = util::get_bool_env(
          "XLLM_MUSA_SCHEDULE_OVERLAP_FUTURE_TOKEN_BUFFER", false);
      if (enable_schedule_overlap() && use_future_token_buffer &&
          sample_output.next_tokens.defined()) {
        // Match SGLang's FutureMap contract: the next decode resolves its
        // negative placeholder from an address-stable device buffer, not from
        // an ephemeral sampler output that may be recycled while overlap is
        // still in flight.  More than ping-pong is intentional because output
        // processing and device execution form an additional pipeline stage.
        constexpr int64_t kFutureTokenSlots = 8;
        static thread_local torch::Tensor future_token_buffer;
        static thread_local int64_t future_token_slot = 0;
        const torch::Tensor next_tokens =
            sample_output.next_tokens.contiguous().view({-1});
        if (!future_token_buffer.defined() ||
            future_token_buffer.size(1) != next_tokens.numel() ||
            future_token_buffer.device() != next_tokens.device() ||
            future_token_buffer.scalar_type() != next_tokens.scalar_type()) {
          future_token_buffer = torch::empty(
              {kFutureTokenSlots, next_tokens.numel()}, next_tokens.options());
          future_token_slot = 0;
        }
        torch::Tensor stable_next_tokens =
            future_token_buffer[future_token_slot].view_as(
                sample_output.next_tokens);
        stable_next_tokens.copy_(sample_output.next_tokens,
                                 /*non_blocking=*/true);
        sample_output.next_tokens = stable_next_tokens;
        future_token_slot = (future_token_slot + 1) % kFutureTokenSlots;
        LOG_FIRST_N(INFO, 1)
            << "[MUSA_SCHEDULE_OVERLAP] SGLang-style stable future-token "
               "buffer active, slots="
            << kFutureTokenSlots;
      }
#endif

      // beam search kernel
      BeamSearchOutput beam_search_output;
      if (sampling_params.use_beam_search &&
          sampling_params.acc_logprob.defined() &&
          sampling_params.acc_logprob.numel() > 0) {
        beam_search_output =
            beam_searcher_->forward(sampling_params.acc_logprob,
                                    sample_output.top_tokens,
                                    sample_output.top_logprobs);
      }

      // set sample output to output
      output.sample_output = sample_output;
      // set beam search output to output
      output.beam_search_output = beam_search_output;
    }
  }

  if (options_.enable_speculative_decode()) {
    torch::Tensor embeddings;
    if (model_output.aux_hidden_states.defined()) {
      embeddings = model_output.aux_hidden_states;
    } else {
      embeddings = model_output.hidden_states;
    }
    if (!input.input_params.meta.batch_forward_type.is_decode() &&
        !is_spec_draft_) {
      // Target prefill keeps the full hidden in `embeddings` for the draft
      // input_embedding. Under CP this is the LOCAL token shard, whose rows
      // cannot be indexed by the CP all-gather-space selected_token_idxes.
      // Expose the LmHead-gathered per-sequence hidden (rows = num_seq)
      // separately so the embedding cache stores it without re-selecting on
      // the local shard.
      output.sample_output.embeddings = embeddings;
      if (options_.cp_size() > 1 && selected_hidden_from_lm_head.defined()) {
        output.sample_output.selected_embeddings = selected_hidden_from_lm_head;
      }
    } else if (sampling_params.selected_token_idxes.defined()) {
      if (options_.cp_size() > 1) {
        CHECK(selected_hidden_from_lm_head.defined())
            << "selected_hidden_from_lm_head must be defined when "
               "selected_token_idxes is defined.";
        output.sample_output.embeddings = selected_hidden_from_lm_head;
      } else {
        output.sample_output.embeddings = embeddings.index_select(
            /*dim=*/0, sampling_params.selected_token_idxes);
      }
    }
  }

  MULTI_MODEL_STEP_UNLOCK();
  if (sync_policy == ForwardSyncPolicy::NO_SYNC) {
    output.retained_input = std::make_shared<ForwardInput>(input);
    if (enable_schedule_overlap()) {
#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
      static const bool use_explicit_ready_event_stream = util::get_bool_env(
          "XLLM_MUSA_SCHEDULE_OVERLAP_EXPLICIT_READY_EVENT", false);
      if (use_explicit_ready_event_stream) {
        output.ready_event = compute_stream_->record_event();
        LOG_FIRST_N(INFO, 1)
            << "[MUSA_SCHEDULE_OVERLAP] output ready event recorded on "
               "explicit compute stream";
      } else {
        output.ready_event = record_current_stream_event(device_);
      }
#else
      output.ready_event = record_current_stream_event(device_);
#endif
    }
    return output;
  }
  auto ret = device_.synchronize_default_stream();

  if (options_.kv_cache_transfer_mode() == "PUSH" &&
      !input.transfer_kv_infos.empty()) {
    auto results =
        folly::collectAll(futures).within(std::chrono::seconds(60)).get();
    for (const auto& result : results) {
      // TODO: Add error handling
      if (!result.value()) {
        LOG(ERROR) << "kv_cache_transfer_ failed";
        break;
      }
    }
  }

  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());
  DeviceMonitor::get_instance().update_active_activation_memory(
      device_.index());

  return output;
}

}  // namespace xllm
