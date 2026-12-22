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

#include "continuous_scheduler.h"

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <folly/MPMCQueue.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "common/metrics.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/rec_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#if defined(USE_NPU)
#include "core/kernels/npu/utils.h"
#endif
#include "core/scheduler/dp_early.h"
#include "core/scheduler/single_request_overlap_policy.h"
#include "distributed_runtime/engine.h"
#include "framework/batch/batch_factory.h"
#include "framework/model/model_args.h"
#include "framework/request/priority_comparator.h"
#include "framework/request/request.h"
#include "framework/request/sequence.h"
#include "scheduler/request_priority_queue.h"
#include "scheduler/scheduler_policy.h"
#include "util/env_var.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

namespace {

constexpr absl::Duration kDecodeRestoreTimeout = absl::Seconds(60);
constexpr char kDecodeRestoreTimeoutMessage[] =
    "Decode request could not reacquire device KV cache within 60 seconds";

}  // namespace

void CancelRequestQueue::submit(std::shared_ptr<Request> request) {
  std::lock_guard<std::mutex> lock(mutex_);
  requests_.emplace_back(std::move(request));
}

std::vector<std::shared_ptr<Request>> CancelRequestQueue::take_all() {
  std::vector<std::shared_ptr<Request>> requests;
  std::lock_guard<std::mutex> lock(mutex_);
  requests.swap(requests_);
  return requests;
}

BatchMode resolve_batch_mode(const ContinuousScheduler::Options& options) {
  BatchMode mode;
  mode.priority_strategy = options.priority_strategy();
  mode.enable_chunked_prefill = options.enable_chunked_prefill();
  mode.enable_mix_batch =
      ::xllm::SchedulerConfig::get_instance().enable_mix_batch();

  // multi_slo_and_prio requires chunked prefill.
  if (mode.priority_strategy == "multi_slo_and_prio") {
    mode.enable_chunked_prefill = true;
  }

  // CP/KV-sharded decode/MTP: prefill cannot mix with decode in one batch.
  if (options.cp_size() > 1 ||
      ::xllm::ParallelConfig::get_instance().kv_split_size_effective() > 1 ||
      options.num_speculative_tokens() > 0) {
    mode.enable_mix_batch = false;
  }

  // No chunked prefill: prefill occupies the full batch exclusively.
  if (!mode.enable_chunked_prefill) {
    mode.enable_mix_batch = false;
  }

  // PD PREFILL instance: always use exclusive batch (PrefillFirstPolicy).
  // Prefill instances never have local decode requests, so mix batch is
  // meaningless and PrefillFirstPolicy gives cleaner chunk_queue priority.
  if (options.enable_disagg_pd() && options.instance_role().has_value() &&
      options.instance_role().value() == InstanceRole::PREFILL) {
    mode.enable_mix_batch = false;
  }

  return mode;
}

ContinuousScheduler::ContinuousScheduler(Engine* engine, const Options& options)
    : options_(options),
      batch_mode_(resolve_batch_mode(options)),
      engine_(engine),
      request_queue_(::xllm::RecConfig::get_instance().request_queue_size()) {
  CHECK(engine_ != nullptr);

  // UnifiedPolicy's mixed prefill/decode redistribution can trim or re-admit a
  // chunk independently of the LINEAR checkpoint boundary. LINEAR state can
  // only be restored at its rolling checkpoint, so keep these models on the
  // exclusive prefill-first policy as a defensive guard.
  if (has_linear_attention_layers(engine_->model_args()) &&
      batch_mode_.enable_mix_batch &&
      batch_mode_.priority_strategy == "multi_slo_and_prio") {
    LOG(WARNING) << "Disabling UnifiedPolicy for models with LINEAR state.";
    batch_mode_.enable_mix_batch = false;
  }
#if defined(USE_MUSA)
  // A MUSA forward that mixes prefill and decode rows cannot replay a graph
  // and runs GDN per sequence, which costs about a second per batch. Keep
  // prefill and decode in separate batches.
  if (has_linear_attention_layers(engine_->model_args())) {
    batch_mode_.enable_mix_batch = false;
  }
#endif

  kv_cache_manager_ = engine_->block_manager_pool();
  CHECK(kv_cache_manager_ != nullptr);

  enable_prefix_cache_ =
      ::xllm::KVCacheConfig::get_instance().enable_prefix_cache();
  enable_in_batch_prefix_cache_ =
      enable_prefix_cache_ &&
      ::xllm::KVCacheConfig::get_instance().enable_in_batch_prefix_cache();

  last_batch_.resize(options_.dp_size());
  if (use_async_prefill_dp()) {
    inflight_dp_slots_.resize(static_cast<size_t>(options_.dp_size()));
    dp_step_workers_.reserve(static_cast<size_t>(options_.dp_size()));
    for (int32_t dp_rank = 0; dp_rank < options_.dp_size(); ++dp_rank) {
      dp_step_workers_.emplace_back(std::make_unique<ThreadPool>(
          /*num_threads=*/1,
          /*cpu_binding=*/false,
          /*pool_name=*/"Scheduler.dp" + std::to_string(dp_rank)));
    }
    LOG(INFO) << "Enabled async per-DP-group prefill execution for dp_size="
              << options_.dp_size() << ", cp_size=" << options_.cp_size();
  }

  ProfileManager::Options profile_manager_options;
  profile_manager_options.dp_size(options.dp_size())
      .enable_schedule_overlap(options.enable_schedule_overlap())
      .enable_profile_step_time(options.enable_profile_step_time())
      .profile_max_prompt_length(options.profile_max_prompt_length())
      .enable_profile_kv_blocks(options.enable_profile_kv_blocks())
      .max_tokens_per_batch(options.max_tokens_per_batch())
      .max_seqs_per_batch(options.max_seqs_per_batch())
      .max_global_tpot_ms(options.max_global_tpot_ms())
      .max_global_ttft_ms(options.max_global_ttft_ms())
      .instance_role(options.instance_role().value_or(InstanceRole::DEFAULT))
      .enable_profile_token_budget(options.enable_profile_token_budget());
  profile_manager_ =
      std::make_unique<ProfileManager>(engine, profile_manager_options);

  // Construct the scheduling policy from the resolved BatchMode.
  policy_ = create_scheduler_policy(batch_mode_, options_);

  cancel_request_queue_ = std::make_shared<CancelRequestQueue>();
  response_processor_ = std::make_unique<AsyncResponseProcessor>(
      engine_->tokenizer(),
      options_.instance_role(),
      options_.enable_service_routing(),
      options_.disable_log_stats(),
      [cancel_request_queue =
           cancel_request_queue_](std::shared_ptr<Request> request) {
        cancel_request_queue->submit(std::move(request));
      });
  create_queues(options);
  if (options_.enable_service_routing()) {
    // connect to master service
    xservice_client_ = XServiceClient::get_instance();
    if (!xservice_client_->initialize_done()) {
      LOG(FATAL) << "XServiceClient not init.";
      return;
    }
    xservice_client_->set_scheduler(this);
    if (::xllm::KVCacheConfig::get_instance().enable_xtensor() &&
        !options_.enable_disagg_pd()) {
      xservice_client_->set_engine(engine_);
      engine_->get_cache_info(instance_info_.cluster_ids,
                              instance_info_.addrs,
                              instance_info_.ports);
    }
  }

  instance_info_.name = options_.instance_name().value_or("");
  instance_info_.type = options_.instance_role().value().to_string();
  instance_info_.dp_size = options.dp_size();
  instance_info_.kv_split_size =
      ::xllm::ParallelConfig::get_instance().kv_split_size_effective();

  if (options_.enable_schedule_overlap()) {
    // MTP overlap reserves N tokens for the unresolved Host update and N+1
    // for the next first draft, including the verifier bonus. Use this
    // conservative bound independently of model/backend execution admission.
    if (options_.num_speculative_tokens() > 0 &&
        SpeculativeConfig::is_mtp_algorithm(
            SpeculativeConfig::get_instance().speculative_algorithm())) {
      CHECK_LE(options_.num_speculative_tokens(),
               (std::numeric_limits<int32_t>::max() - 1) / 2);
      min_speculative_tokens_required_ =
          options_.num_speculative_tokens() * 2 + 1;
    } else {
      min_speculative_tokens_required_ = options_.num_speculative_tokens() * 2;
    }
    // In overlap mode the worker may first correct the scheduler's fake
    // position by N tokens. DFlash2 prelaunch can then accept N+1 and issue
    // another N+1-row proposal, requiring 3*N+1 extra slots beyond the host
    // anchor.
#if defined(USE_NPU)
    const bool is_ascend_a3 = kernel::npu::is_ascend_a3();
#else
    const bool is_ascend_a3 = false;
#endif
    // Match DFlash2WorkerImpl::prelaunch_enabled_ for the conditions visible
    // to the scheduler. The worker additionally checks its local NPU device.
    if (::xllm::SpeculativeConfig::is_dflash2_algorithm(
            ::xllm::SpeculativeConfig::get_instance()
                .speculative_algorithm()) &&
        is_ascend_a3 &&
        ModelConfig::is_python_model_impl(
            ModelConfig::get_instance().model_impl()) &&
        options_.cp_size() == 1 &&
        (!options_.enable_disagg_pd() ||
         options_.instance_role() == InstanceRole::DECODE) &&
        !SpeculativeConfig::get_instance()
             .enable_adaptive_speculative_decode()) {
      min_speculative_tokens_required_ += options_.num_speculative_tokens() + 1;
    }
  } else {
    min_speculative_tokens_required_ = options_.num_speculative_tokens();
  }
}

ContinuousScheduler::~ContinuousScheduler() {
  drain_all_inflight_dp_groups();
  dp_step_workers_.clear();
  CHECK_EQ(prefetching_requests_.load(std::memory_order_acquire), 0u)
      << "ContinuousScheduler destroyed with pending prefetch callbacks";
  running_requests_.clear();
}

bool ContinuousScheduler::add_request(std::shared_ptr<Request>& request) {
  CHECK(request != nullptr);
  CHECK(!request->sequences().empty());

  if ((request->check_beam_search() || request->best_of() > 1) &&
      has_linear_attention_layers(engine_->model_args())) {
    response_processor_->process_failed_request(
        request,
        {StatusCode::INVALID_ARGUMENT,
         "Beam search and best_of > 1 are not supported with LINEAR "
         "attention."});
    return true;
  }

  const size_t pending_before_reservation =
      prefetching_requests_.fetch_add(1, std::memory_order_relaxed);
  const size_t queued_requests =
      static_cast<size_t>(std::max<ssize_t>(request_queue_.size(), 0));
  if (queued_requests + pending_before_reservation >=
      request_queue_.capacity()) {
    prefetching_requests_.fetch_sub(1, std::memory_order_relaxed);
    return false;
  }

  kv_cache_manager_->prefetch_from_storage(
      request, [this](std::shared_ptr<Request> completed) {
        const bool cancelled = completed->finished() || completed->cancelled();
        if (!cancelled) {
          enqueue_ready_request(completed);
        }
        const size_t previous =
            prefetching_requests_.fetch_sub(1, std::memory_order_relaxed);
        CHECK_GT(previous, 0u);
        VLOG(1) << (cancelled ? "[Mooncake][AdmissionCancelled] request="
                              : "[Mooncake][AdmissionReady] request=")
                << completed->request_id();
      });
  VLOG(1) << "[Mooncake][AdmissionPending] request=" << request->request_id();
  return true;
}

void ContinuousScheduler::enqueue_ready_request(
    std::shared_ptr<Request> request) {
  request_queue_.blockingWrite(std::move(request));
}

void ContinuousScheduler::create_queues(const Options& options) {
  if (options.priority_strategy() == "multi_slo_and_prio" ||
      options.priority_strategy() == "fcfs") {
    prefill_queue_ = std::make_unique<DequeQueue>();
    chunk_queue_ = std::make_unique<DequeQueue>();
    decode_queue_ = std::make_unique<DequeQueue>();
  } else {
    auto prefill_cmp = create_comparator(options.priority_strategy(), false);
    auto decode_cmp = create_comparator(options.priority_strategy(), true);
    prefill_queue_ = std::make_unique<HeapQueue>(prefill_cmp);
    chunk_queue_ = std::make_unique<SetQueue>(decode_cmp);
    decode_queue_ = std::make_unique<SetQueue>(decode_cmp);
  }
}

void ContinuousScheduler::clear_mtp_bootstrap(Request* request) {
  if (!options_.enable_disagg_pd() || options_.num_speculative_tokens() <= 0 ||
      request == nullptr || request->sequences().empty()) {
    return;
  }
  Sequence* sequence = request->sequences()[0].get();
  if (sequence == nullptr) {
    return;
  }
  sequence->clear_mtp_bootstrap_embedding();
}

void ContinuousScheduler::drain_decode_restore_waiting(
    std::vector<std::shared_ptr<Request>>& finished) {
  const absl::Time now = absl::Now();
  for (auto it = decode_restore_waiting_.begin();
       it != decode_restore_waiting_.end();) {
    std::shared_ptr<Request>& request = it->request;
    CHECK(request != nullptr);
    request->update_connection_status();
    if (request->finished() || request->cancelled()) {
      clear_mtp_bootstrap(request.get());
      kv_cache_manager_->deallocate(request.get());
      finished.emplace_back(request);
      it = decode_restore_waiting_.erase(it);
      continue;
    }
    if (now - it->started_at < kDecodeRestoreTimeout) {
      ++it;
      continue;
    }

    clear_mtp_bootstrap(request.get());
    kv_cache_manager_->deallocate(request.get());
    response_processor_->process_failed_request(
        request,
        {StatusCode::RESOURCE_EXHAUSTED, kDecodeRestoreTimeoutMessage});
    it = decode_restore_waiting_.erase(it);
  }
}

std::vector<Batch> ContinuousScheduler::prepare_batch() {
  Timer timer;
  auto state = make_state();

  // Common phases (strategy-independent)
#if defined(USE_MUSA)
  // Local reuse is ordered by the compute stream. A new PD admission can
  // start an IPC or RDMA write from a different thread before graph replay.
  if (options_.enable_schedule_overlap() && options_.enable_disagg_pd() &&
      options_.instance_role() == InstanceRole::DECODE &&
      options_.kv_cache_transfer_mode() == "PULL" &&
      state.model_args.model_type() == "qwen4_moe" && !is_first_step_ &&
      std::any_of(last_batch_.begin(),
                  last_batch_.end(),
                  [](const Batch& batch) { return !batch.empty(); })) {
    state.inflight_decode = &last_running_requests_;
    state.retiring_decode = &retiring_decode_requests_;
  }
#endif
  policy_->drain_request_queue(state, request_queue_);
  auto finished = policy_->collect_finished(state);
  drain_decode_restore_waiting(finished);

  // Initialize budget
  ScheduleBudget budget;
  budget.estimate_latency = profile_manager_->get_constant_overhead();
  budget.remaining_token_budget = options_.enable_profile_token_budget()
                                      ? profile_manager_->get_token_budget()
                                      : options_.max_tokens_per_batch();
  budget.remaining_seq_budget = std::max(options_.max_seqs_per_batch(), 1);
  budget.latency_budget = options_.max_global_tpot_ms();
  budget.num_preempted_requests = 0;
  if (options_.dp_size() > 1 && options_.instance_role().has_value() &&
      options_.instance_role().value() == InstanceRole::PREFILL) {
    const int64_t dp_size = options_.dp_size();
    const int64_t per_group_cap =
        std::max<int64_t>(1, options_.max_tokens_per_batch());
    budget.remaining_token_budget =
        static_cast<size_t>(per_group_cap * dp_size);
    budget.dp_group_token_caps.assign(static_cast<size_t>(dp_size),
                                      static_cast<size_t>(per_group_cap));
    budget.dp_group_token_used.assign(static_cast<size_t>(dp_size), 0);
  }

  // Strategy-driven scheduling
  policy_->schedule(state, budget, finished);

  // Finalize
  if (!finished.empty()) {
    response_processor_->process_completed_requests(finished);
  }

  auto batches =
      BatchFactory::get_instance(options_.dp_size())
          ->create_batches(running_requests_,
                           running_sequences_,
                           running_sequences_budgets_,
                           kv_cache_manager_->get_swap_block_transfer_infos());

  bool is_batches_empty = std::all_of(
      batches.begin(), batches.end(), [](const Batch& b) { return b.empty(); });
  if (!is_batches_empty) {
    COUNTER_ADD(scheduling_latency_seconds, timer.elapsed_seconds());
    kv_cache_manager_->transfer_blocks(batches);
  } else {
    kv_cache_manager_->transfer_blocks();
  }

  policy_->report_metrics(
      state, timer.elapsed_seconds(), budget.num_preempted_requests);
  return batches;
}

SchedulerState ContinuousScheduler::make_state() {
  return SchedulerState{
      .prefill_queue = *prefill_queue_,
      .chunk_queue = *chunk_queue_,
      .decode_queue = *decode_queue_,
      .unified_queue = unified_queue_,
      .decode_restore_waiting = decode_restore_waiting_,
      .running_requests = running_requests_,
      .running_sequences = running_sequences_,
      .running_sequences_budgets = running_sequences_budgets_,
      .kv_cache_manager = kv_cache_manager_,
      .profile_manager = profile_manager_.get(),
      .response_processor = response_processor_.get(),
      .model_args = engine_->model_args(),
      .last_step_prefill = last_step_prefill_,
      .options = options_,
      .min_speculative_tokens_required = min_speculative_tokens_required_,
      .enable_prefix_cache = enable_prefix_cache_,
      .release_failed_request =
          [this](const std::shared_ptr<Request>& request) {
            release_failed_request(request);
          },
  };
}

std::vector<Batch> ContinuousScheduler::schedule_request(
    const absl::Duration& timeout) {
  const auto deadline = absl::Now() + timeout;
  std::vector<Batch> batch;
  while (true) {
    apply_cancel_requests();
    wait_for_inflight_requests_when_idle();
    batch = prepare_batch();
    bool all_empty =
        std::all_of(batch.begin(), batch.end(), [](const Batch& one_batch) {
          return one_batch.empty();
        });
    if (!all_empty) {
      return batch;
    }

    if (options_.enable_schedule_overlap() &&
        std::any_of(last_batch_.begin(),
                    last_batch_.end(),
                    [](const Batch& pending) { return !pending.empty(); })) {
      return batch;
    }

    if (if_queue_not_empty()) {
      continue;
    }

    const auto now = absl::Now();
    if (now > deadline) {
      break;
    }
    // wait for new requests to arrive
    constexpr uint64_t kStepSleepTimeMs = 1;
    const auto time_to_sleep =
        std::min(absl::Milliseconds(kStepSleepTimeMs), deadline - now);
    absl::SleepFor(time_to_sleep);
  }
  // return an empty batch
  return batch;
}

void ContinuousScheduler::wait_for_inflight_requests_when_idle() {
  const int32_t wait_ms =
      ::xllm::SchedulerConfig::get_instance().prefill_batch_wait_ms();
  if (wait_ms <= 0 || request_queue_.isEmpty() || if_queue_not_empty()) {
    return;
  }
  const bool has_pending_batch = std::any_of(
      last_batch_.begin(), last_batch_.end(), [](const Batch& pending) {
        return !pending.empty();
      });
  if (has_pending_batch) {
    return;
  }
  // pending_requests_ counts requests accepted by the master that have not
  // been pushed to request_queue_ yet.
  constexpr absl::Duration kPollInterval = absl::Microseconds(200);
  const absl::Time deadline = absl::Now() + absl::Milliseconds(wait_ms);
  while (num_pending_requests() > 0 && absl::Now() < deadline) {
    absl::SleepFor(kPollInterval);
  }
}

void ContinuousScheduler::apply_cancel_requests() {
  std::vector<std::shared_ptr<Request>> requests =
      cancel_request_queue_->take_all();
  for (const std::shared_ptr<Request>& request : requests) {
    request->set_cancel();
  }
}

// step the scheduler forward by one step
// may get blocked if there are no requests to process
void ContinuousScheduler::step(const absl::Duration& timeout) {
  if (try_complete_pause()) {
    return;
  }

  // Check if paused - block instead of busy-waiting.
  //
  // step() is called in a tight loop by LLMMaster::run() with no sleep, so a
  // bare `return` here would spin a CPU core at 100% while paused. Block on
  // pause_cv_ until resume() flips the state. resume() holds pause_mutex_ when
  // storing RUNNING and then notifies, so there is no lost-wakeup window.
  //
  // We use wait_for with a bounded timeout rather than an unbounded wait: the
  // owning LLMMaster signals shutdown via its own `stoped_` flag (not visible
  // here) and joins this loop thread WITHOUT calling resume() (see
  // ~LLMMaster). An unbounded wait would therefore deadlock shutdown if the
  // engine is destroyed while paused. The timeout lets the loop periodically
  // fall through so the `stoped_` check in LLMMaster::run() can break the loop.
  if (pause_state_.load(std::memory_order_acquire) == PauseState::PAUSED) {
    std::unique_lock<std::mutex> lock(pause_mutex_);
    pause_cv_.wait_for(lock, std::chrono::milliseconds(100), [this] {
      return pause_state_.load(std::memory_order_acquire) != PauseState::PAUSED;
    });
    return;  // Stay paused (or fall through to shutdown check on next loop)
  }

  if (use_async_prefill_dp()) {
    step_async_prefill_dp(timeout);
    return;
  }

  if (!options_.enable_schedule_overlap()) {
    // get a new batch of requests
    last_batch_lengths_.clear();
    std::vector<Batch> batch = schedule_request(timeout);
    bool all_empty =
        std::all_of(batch.begin(), batch.end(), [](const Batch& one_batch) {
          return one_batch.empty();
        });
    if (all_empty) {
      return;
    }

    if (!options_.enable_pd_ooc()) {
      engine_->step(batch);
    } else {
      step_with_pd_ooc(batch);
    }

    // MTP prefill can publish the target token before draft KV is filled.
    // Queue that token first so the client send overlaps draft prefill.
    const bool mtp_draft_pending = engine_->take_mtp_prefill_draft_pending();
    // process request output in batch
    process_batch_output(false);
    if (mtp_draft_pending) {
      engine_->finish_mtp_prefill_draft();
    }
  } else {
    step_with_schedule_overlap(timeout);
  }
}

void ContinuousScheduler::step_with_schedule_overlap(
    const absl::Duration& timeout) {
#if defined(USE_MUSA)
  const char* drain_env = std::getenv("XLLM_DSV4_DRAIN_SINGLE_OVERLAP");
  if (drain_env != nullptr && std::string(drain_env) == "1" &&
      options_.num_speculative_tokens() == 6 && !options_.enable_disagg_pd() &&
      last_running_requests_.size() == 1 &&
      last_running_sequences_.size() == 1) {
    const bool last_in_flight =
        !is_first_step_ &&
        std::any_of(last_batch_.begin(),
                    last_batch_.end(),
                    [](const Batch& one_batch) { return !one_batch.empty(); });
    const bool same_request =
        running_requests_.size() == 1 && running_sequences_.size() == 1 &&
        running_requests_.front() == last_running_requests_.front() &&
        running_sequences_.front() == last_running_sequences_.front();
    const SingleRequestOverlapState state{
        .enabled = true,
        .in_flight = last_in_flight,
        .dp_size = options_.dp_size(),
        .last_requests = static_cast<int64_t>(last_running_requests_.size()),
        .last_sequences = static_cast<int64_t>(last_running_sequences_.size()),
        .same_running_request = same_request,
        .queued_work = if_queue_not_empty(),
        .frontend_queue_empty = request_queue_.size() == 0,
        .pending_admissions = static_cast<int64_t>(num_pending_requests()),
        .pending_prefetch = static_cast<int64_t>(
            prefetching_requests_.load(std::memory_order_relaxed))};
    if (should_drain_single_request_overlap(state)) {
      // Keep the worker/engine overlap protocol enabled. Commit its existing
      // result and replace fake tokens before preparing the next batch;never
      // clear/free the in-flight sequence state before collecting that result.
      engine_->update_last_step_result(last_batch_);
      process_batch_output(true);
      last_batch_.clear();
      last_batch_.resize(options_.dp_size());
      last_running_requests_.clear();
      last_running_sequences_.clear();
      is_first_step_ = true;
      LOG_FIRST_N(INFO, 8)
          << "[DSV4_SINGLE_OVERLAP_DRAIN] result_before_schedule=1";
    }
  }
#endif
  // get a new batch of requests
  std::vector<Batch> batch = schedule_request(timeout);
  bool cur_batch_all_empty =
      std::all_of(batch.begin(), batch.end(), [](const Batch& one_batch) {
        return one_batch.empty();
      });
  bool last_batch_all_empty = std::all_of(
      last_batch_.begin(), last_batch_.end(), [](const Batch& one_batch) {
        return one_batch.empty();
      });
  if (cur_batch_all_empty && last_batch_all_empty) {
    return;
  }

  if (!cur_batch_all_empty) {
    engine_->step(batch);
  }

  // producer-consumer mode, make sure only one step is scheduled in advance
  if (!is_first_step_ && !last_batch_all_empty) {
    engine_->update_last_step_result(last_batch_);
    process_batch_output(true);
    if (!retiring_decode_requests_.empty()) {
      for (const auto& request : retiring_decode_requests_) {
        VLOG(1) << "[QWEN4_PD_RETIRE] collected request_id="
                << request->request_id();
        clear_mtp_bootstrap(request.get());
        kv_cache_manager_->deallocate(request.get());
      }
      response_processor_->process_completed_requests(
          retiring_decode_requests_);
      retiring_decode_requests_.clear();
    }
  }
  last_batch_ = std::move(batch);
  last_running_sequences_ = running_sequences_;
  last_running_requests_ = running_requests_;
  is_first_step_ = false;
}

void ContinuousScheduler::generate() {
  bool batch_empty = false;
  while (num_pending_requests() > 0 || !batch_empty ||
         request_queue_.size() > 0) {
    // build a batch of requests/sequences
    const auto timeout = absl::Milliseconds(50);
    std::vector<Batch> batch = schedule_request(timeout);
    batch_empty = true;
    for (auto& b : batch) {
      batch_empty &= b.empty();
    }
    if (batch_empty) {
      continue;
    }

    // run inference for the batch
    engine_->step(batch);

    // process request output in batch
    process_batch_output(false);
  }

  // wait for all responses done
  response_processor_->wait_completion();
}

int64_t ContinuousScheduler::microseconds_to_milliseconds(
    int64_t microseconds) {
  return (microseconds + 500) / 1000;
}

int64_t ContinuousScheduler::amortized_token_latency(int64_t latency,
                                                     size_t num_tokens) {
  const int64_t n = static_cast<int64_t>(num_tokens);
  return (latency + n / 2) / n;
}

void ContinuousScheduler::update_token_latency_metrics(
    std::vector<Sequence*>& sequences) {
  const auto now = absl::Now();
  const bool speculative_metrics_enabled =
      options_.num_speculative_tokens() > 0;
  for (Sequence* sequence : sequences) {
    if (sequence->cancelled() || sequence->is_chunked_prefill_stage() ||
        sequence->last_token_handled()) {
      // skip chunked prefill stage
      continue;
    }
    // Read the committed-token count before tbt(), which resets it.
    const size_t committed_tokens = sequence->generated_tokens_since_latency();
    const int64_t tbt_microseconds = sequence->tbt_microseconds(now);
    const int64_t tbt_milliseconds =
        microseconds_to_milliseconds(tbt_microseconds);
    if (sequence->is_first_token()) {
      HISTOGRAM_OBSERVE(time_to_first_token_latency_milliseconds,
                        tbt_milliseconds);
      sequence->set_time_to_first_token_latency_seconds(
          static_cast<double>(tbt_milliseconds) / 1000);
    } else {
      int64_t inter_token_latency_us = tbt_microseconds;
      if (speculative_metrics_enabled && committed_tokens > 0) {
        inter_token_latency_us =
            amortized_token_latency(tbt_microseconds, committed_tokens);
      }
      HISTOGRAM_OBSERVE(inter_token_latency_microseconds,
                        inter_token_latency_us);
      HISTOGRAM_OBSERVE(inter_token_latency_milliseconds,
                        microseconds_to_milliseconds(inter_token_latency_us));
    }
  }
}

void ContinuousScheduler::process_batch_output(bool enable_schedule_overlap) {
  std::vector<Sequence*>& to_be_processed_sequences =
      enable_schedule_overlap ? last_running_sequences_ : running_sequences_;
  std::vector<std::shared_ptr<Request>>& to_be_processed_requests =
      enable_schedule_overlap ? last_running_requests_ : running_requests_;
  // Beam search may replace Sequence objects inside SequencesGroup.
  // Always refresh the sequence pointers from requests before dereferencing.
  refresh_sequences_from_requests(to_be_processed_requests,
                                  to_be_processed_sequences);
  // update token latency metrics
  update_token_latency_metrics(to_be_processed_sequences);

  // update slot usage and activation metrics
  update_memory_metrics(to_be_processed_sequences);

  std::vector<std::shared_ptr<Request>> stream_requests;
  // process request output in batch
  for (auto request : to_be_processed_requests) {
    if (request->cancelled()) {
      continue;
    }
    if (request->error_status().has_value()) {
      release_failed_request(request);
      continue;
    }
    // ignore cancelled/finished requests when enable_schedule_overlap.
    if (options_.enable_schedule_overlap()) {
      if (request->state().stream) {
        if (!request->finished()) {
          stream_requests.emplace_back(request);
          continue;
        }
        // handle token when last token not be handled.
        if (request->finished() && !request->last_token_handled()) {
          request->handle_last_token();
          stream_requests.emplace_back(request);
        }
      } else if (request->finished() && !request->last_token_handled()) {
        request->handle_last_token();
      }
    } else if (request->state().stream) {
      stream_requests.emplace_back(request);
    }
  }
  if (!stream_requests.empty()) {
    response_processor_->process_stream_requests(stream_requests);
  }
}

void ContinuousScheduler::refresh_sequences_from_requests(
    const std::vector<std::shared_ptr<Request>>& requests,
    std::vector<Sequence*>& sequences) const {
  sequences.clear();
  for (const auto& request : requests) {
    if (request == nullptr) {
      continue;
    }
    auto& request_sequences = request->sequences();
    for (auto& sequence : request_sequences) {
      if (sequence != nullptr) {
        sequences.emplace_back(sequence.get());
      }
    }
  }
}

std::vector<int64_t> ContinuousScheduler::get_num_occupied_slots(
    std::vector<Sequence*>& sequences) const {
  std::vector<int64_t> num_occupied_slots(options_.dp_size());
  std::vector<int64_t> num_unfilled_blocks(options_.dp_size());
  std::vector<size_t> num_used_blocks = kv_cache_manager_->num_used_blocks();

  auto block_size = kv_cache_manager_->block_size();

  for (auto& sequence : sequences) {
    const int32_t dp_rank = sequence->dp_rank();
    // last_block_len is the length of the last unfilled block of each
    // sequence.
    int32_t last_block_len =
        sequence->kv_state().kv_cache_tokens_num() % block_size;
    num_occupied_slots[dp_rank] += last_block_len;
    num_unfilled_blocks[dp_rank] += last_block_len > 0 ? 1 : 0;
  }

  for (int32_t dp_rank = 0; dp_rank < options_.dp_size(); ++dp_rank) {
    num_occupied_slots[dp_rank] +=
        (num_used_blocks[dp_rank] - num_unfilled_blocks[dp_rank]) * block_size;
  }
  return num_occupied_slots;
}

std::vector<int64_t> ContinuousScheduler::get_active_activation_in_bytes() {
  std::vector<int64_t> all_active_activation_in_bytes =
      engine_->get_active_activation_memory();
  std::vector<int64_t> active_activation_in_bytes(options_.dp_size());

  const int32_t dp_local_tp_size =
      all_active_activation_in_bytes.size() / options_.dp_size();

  for (int32_t dp_rank = 0; dp_rank < options_.dp_size(); ++dp_rank) {
    active_activation_in_bytes[dp_rank] =
        all_active_activation_in_bytes[dp_rank * dp_local_tp_size];
  }
  return active_activation_in_bytes;
}

void ContinuousScheduler::update_memory_metrics(
    std::vector<Sequence*>& sequences) {
  if (sequences.empty()) {
    return;
  }
  std::vector<int64_t> num_occupied_slots = get_num_occupied_slots(sequences);
  std::vector<int64_t> active_activation_size_in_bytes =
      get_active_activation_in_bytes();
  int64_t num_total_slots =
      kv_cache_manager_->num_blocks() * kv_cache_manager_->block_size();

  for (int32_t dp_rank = 0; dp_rank < options_.dp_size(); ++dp_rank) {
    double occupied_slots_ratio =
        static_cast<double>(num_occupied_slots[dp_rank]) / num_total_slots;
    double active_kv_cache_size_in_kilobytes =
        occupied_slots_ratio * GAUGE_VALUE(total_kv_cache_size_in_kilobytes);
    int64_t active_activation_size_in_kilobytes =
        active_activation_size_in_bytes[dp_rank] / 1024;

    MULTI_HISTOGRAM_OBSERVE(
        active_kv_cache_size_in_kilobytes,
        std::to_string(dp_rank),
        static_cast<int64_t>(active_kv_cache_size_in_kilobytes));

    if (::xllm::SchedulerConfig::get_instance().enable_chunked_prefill()) {
      MULTI_HISTOGRAM_OBSERVE(decode_active_activation_size_in_kilobytes,
                              std::to_string(dp_rank),
                              active_activation_size_in_kilobytes);
    } else {
      if (sequences[0]->is_first_token()) {
        MULTI_HISTOGRAM_OBSERVE(prefill_active_activation_size_in_kilobytes,
                                std::to_string(dp_rank),
                                active_activation_size_in_kilobytes);
      } else {
        MULTI_HISTOGRAM_OBSERVE(decode_active_activation_size_in_kilobytes,
                                std::to_string(dp_rank),
                                active_activation_size_in_kilobytes);
      }
    }
  }
}

void ContinuousScheduler::step_with_pd_ooc(std::vector<Batch>& batch) {
  for (size_t i = 0; i < batch.size(); i++) {
    for (size_t j = 0; j < batch[i].size(); j++) {
      last_batch_lengths_.push_back(batch[i][j]->num_tokens());
    }
  }

  auto start = std::chrono::high_resolution_clock::now();
  engine_->step(batch);
  auto end = std::chrono::high_resolution_clock::now();
  double duration_ms =
      std::chrono::duration_cast<std::chrono::microseconds>(end - start)
          .count() /
      1000.0;

  std::stringstream ss;
  ss << "bs=" << last_batch_lengths_.size() << " - [";
  for (size_t i = 0; i < last_batch_lengths_.size(); ++i) {
    ss << last_batch_lengths_[i];
    if (i != last_batch_lengths_.size() - 1) ss << ", ";
  }
  ss << "]";
  VLOG(1) << "PERF - " << ss.str() << " - " << std::fixed
          << std::setprecision(3) << duration_ms << " ms";
}

bool ContinuousScheduler::try_complete_pause() {
  if (pause_state_.load(std::memory_order_acquire) != PauseState::PAUSING) {
    return false;
  }

  const PauseMode mode = pause_mode_.load(std::memory_order_acquire);

  // WAIT mode: do not preempt. Let already-running requests finish naturally,
  // and only transition to PAUSED once nothing is left running/in-flight. We
  // return false here so step() proceeds with normal scheduling to drain them.
  // (Matches vLLM "wait": ongoing requests complete before the engine pauses.)
  if (mode == PauseMode::WAIT) {
    const bool last_batch_in_flight =
        options_.enable_schedule_overlap() && !is_first_step_ &&
        !std::all_of(last_batch_.begin(),
                     last_batch_.end(),
                     [](const Batch& b) { return b.empty(); });
    if (!running_requests_.empty() || last_batch_in_flight ||
        has_inflight_dp_groups()) {
      return false;  // still draining; keep stepping normally
    }
    {
      std::lock_guard<std::mutex> lock(pause_mutex_);
      pause_state_.store(PauseState::PAUSED, std::memory_order_release);
    }
    pause_cv_.notify_all();
    LOG(INFO) << "Scheduler paused (WAIT mode: all in-flight requests drained, "
                 "KV cache preserved)";
    return true;
  }

  // KEEP / ABORT: drain any async DP groups and overlap pipeline first.
  drain_all_inflight_dp_groups();
  //
  // With enable_schedule_overlap, a forward batch may still be in flight on the
  // device (tracked by last_batch_). We must collect its results and let the
  // sequence/KV state settle BEFORE deallocating KV cache, otherwise we would
  // free blocks that the in-flight forward still reads/writes, corrupting the
  // recomputation after resume (garbled output).
  if (options_.enable_schedule_overlap() && !is_first_step_) {
    const bool last_batch_all_empty = std::all_of(
        last_batch_.begin(), last_batch_.end(), [](const Batch& one_batch) {
          return one_batch.empty();
        });
    if (!last_batch_all_empty) {
      // Drain the one in-flight step scheduled in advance.
      engine_->update_last_step_result(last_batch_);
      process_batch_output(true);
    }
    // Reset overlap pipeline bookkeeping so resume starts clean.
    last_batch_.clear();
    last_batch_.resize(options_.dp_size());
    last_running_requests_.clear();
    last_running_sequences_.clear();
    is_first_step_ = true;
  }

  // Now the pipeline is drained; handle running requests per mode.
  if (mode == PauseMode::ABORT) {
    abort_all_running_requests();
    {
      std::lock_guard<std::mutex> lock(pause_mutex_);
      pause_state_.store(PauseState::PAUSED, std::memory_order_release);
    }
    pause_cv_.notify_all();
    LOG(INFO)
        << "Scheduler paused (ABORT mode: all running requests cancelled)";
  } else {  // KEEP
    preempt_all_running_requests();
    {
      std::lock_guard<std::mutex> lock(pause_mutex_);
      pause_state_.store(PauseState::PAUSED, std::memory_order_release);
    }
    pause_cv_.notify_all();
    LOG(INFO) << "Scheduler paused (KEEP mode: requests preempted to waiting "
                 "queue, KV cache freed, will re-prefill on resume)";
  }
  return true;
}

// ============== Async RL training support: Pause/Resume ==============
void ContinuousScheduler::reset_prefix_cache() {
  if (kv_cache_manager_ != nullptr) {
    kv_cache_manager_->reset_prefix_cache();
  }
}

void ContinuousScheduler::pause(PauseMode mode) {
  const char* mode_str = mode == PauseMode::KEEP    ? "KEEP"
                         : mode == PauseMode::ABORT ? "ABORT"
                                                    : "WAIT";
  LOG(INFO) << "Pausing scheduler (mode=" << mode_str << ")";

  // Publish the mode before the state so the loop thread, upon observing
  // PAUSING, reads a consistent mode.
  pause_mode_.store(mode, std::memory_order_relaxed);

  PauseState expected = PauseState::RUNNING;
  if (!pause_state_.compare_exchange_strong(expected,
                                            PauseState::PAUSING,
                                            std::memory_order_release,
                                            std::memory_order_relaxed)) {
    LOG(WARNING) << "Scheduler already paused or pausing";
    return;
  }

  LOG(INFO) << "Scheduler pause requested (mode=" << mode_str
            << "). Running requests: " << running_requests_.size();
}

bool ContinuousScheduler::wait_until_paused(int64_t timeout_ms) {
  std::unique_lock<std::mutex> lock(pause_mutex_);
  // Wait until the transition settles: either fully PAUSED, or no longer
  // pausing at all (e.g. a concurrent resume() moved it back to RUNNING).
  // This avoids hanging forever if pause() was a no-op or resume() raced in.
  auto settled = [this] {
    return pause_state_.load(std::memory_order_acquire) != PauseState::PAUSING;
  };
  bool ok;
  if (timeout_ms < 0) {
    pause_cv_.wait(lock, settled);
    ok = true;
  } else {
    ok = pause_cv_.wait_for(
        lock, std::chrono::milliseconds(timeout_ms), settled);
  }
  // Only report "paused" if we actually ended up PAUSED.
  return ok &&
         pause_state_.load(std::memory_order_acquire) == PauseState::PAUSED;
}

void ContinuousScheduler::resume() {
  LOG(INFO) << "Resuming scheduler";

  // Resume from either PAUSING or PAUSED. Using exchange() unconditionally sets
  // RUNNING and returns the previous state, so a resume() issued before step()
  // has advanced PAUSING -> PAUSED still works. Hold the lock and notify so any
  // thread blocked in wait_until_paused() is released.
  PauseState prev;
  {
    std::lock_guard<std::mutex> lock(pause_mutex_);
    prev =
        pause_state_.exchange(PauseState::RUNNING, std::memory_order_acq_rel);
  }
  pause_cv_.notify_all();
  if (prev == PauseState::RUNNING) {
    LOG(WARNING) << "Scheduler was not paused; resume() is a no-op";
    return;
  }

  LOG(INFO) << "Scheduler resumed. Preempted requests in waiting queue: "
            << get_waiting_requests_num()
            << " (will need re-prefill with new weights)";
}

bool ContinuousScheduler::is_paused() const {
  auto state = pause_state_.load(std::memory_order_acquire);
  return state == PauseState::PAUSED || state == PauseState::PAUSING;
}

void ContinuousScheduler::preempt_all_running_requests() {
  const size_t total_to_preempt =
      running_requests_.size() + decode_queue_->size() + chunk_queue_->size();
  if (total_to_preempt == 0) {
    return;
  }

  LOG(INFO) << "Preempting " << total_to_preempt
            << " running requests for pause";

  size_t preempted_count = 0;

  // Preempt a single request: free its KV cache and move it back to the
  // prefill queue so it will be re-prefilled on resume.
  auto preempt_one = [&](const std::shared_ptr<Request>& request) {
    if (!request) {
      return;
    }

    // Skip already finished requests
    if (request->finished()) {
      return;
    }

    // Deallocate KV cache blocks (critical for RL weight updates)
    clear_mtp_bootstrap(request.get());
    kv_cache_manager_->deallocate(request.get());

    // Mark as preempted
    request->set_preempted();

    // Push back to prefill queue (will need re-prefill on resume)
    prefill_queue_->push(request);

    preempted_count++;
  };

  // 1. Requests selected into the current batch.
  for (auto& request : running_requests_) {
    preempt_one(request);
  }

  // 2. Chunked prefill continuations in the chunk queue.
  while (!chunk_queue_->empty()) {
    preempt_one(chunk_queue_->top());
    chunk_queue_->pop_top();
  }

  // 3. Active decoding requests still waiting in the decode queue. These were
  // pushed back to decode_queue_ at the start of the step but were not selected
  // into running_requests_ (e.g. budget exhausted, or this step scheduled
  // prefill so decode was skipped). They still hold KV cache and must be
  // preempted as well.
  while (!decode_queue_->empty()) {
    preempt_one(decode_queue_->top());
    decode_queue_->pop_top();
  }

  // Clear running state
  running_requests_.clear();
  running_sequences_.clear();
  running_sequences_budgets_.clear();

  LOG(INFO) << "Preempted " << preempted_count
            << " requests, KV cache freed, moved to prefill queue";
}

void ContinuousScheduler::abort_all_running_requests() {
  const size_t total_to_abort = running_requests_.size() +
                                decode_queue_->size() + chunk_queue_->size() +
                                decode_restore_waiting_.size();
  if (total_to_abort == 0) {
    return;
  }

  LOG(INFO) << "Aborting " << total_to_abort << " running requests";

  size_t aborted_count = 0;

  // Abort a single request: free its KV cache and notify the client. Unlike
  // KEEP, aborted requests are NOT pushed back to the prefill queue.
  auto abort_one = [&](const std::shared_ptr<Request>& request) {
    if (!request) {
      return;
    }
    if (request->finished()) {
      return;
    }

    clear_mtp_bootstrap(request.get());
    kv_cache_manager_->deallocate(request.get());
    request->set_cancel();
    response_processor_->process_failed_request(
        request,
        {StatusCode::CANCELLED, "Request aborted due to scheduler pause"});
    aborted_count++;
  };

  // 1. Requests selected into the current batch.
  for (auto& request : running_requests_) {
    abort_one(request);
  }

  // 2. Chunked prefill continuations in the chunk queue.
  while (!chunk_queue_->empty()) {
    abort_one(chunk_queue_->top());
    chunk_queue_->pop_top();
  }

  // 3. Active decoding requests still waiting in the decode queue.
  while (!decode_queue_->empty()) {
    abort_one(decode_queue_->top());
    decode_queue_->pop_top();
  }

  // 4. Decode victims that are waiting for D2H publication or HBM capacity.
  while (!decode_restore_waiting_.empty()) {
    abort_one(decode_restore_waiting_.front().request);
    decode_restore_waiting_.pop_front();
  }

  // Clear running state.
  running_requests_.clear();
  running_sequences_.clear();
  running_sequences_budgets_.clear();

  LOG(INFO) << "Aborted " << aborted_count
            << " requests, KV cache freed (not rescheduled)";
}

bool ContinuousScheduler::use_async_prefill_dp() const {
  if (const char* env = std::getenv("XLLM_DISABLE_ASYNC_PREFILL_DP");
      env != nullptr && std::string(env) == "1") {
    return false;
  }
  return options_.enable_disagg_pd() &&
         options_.instance_role().has_value() &&
         options_.instance_role().value() == InstanceRole::PREFILL &&
         options_.dp_size() > 1 &&
         !options_.enable_schedule_overlap() &&
         !options_.enable_pd_ooc() &&
         engine_ != nullptr &&
         engine_->supports_async_dp_step();
}

bool ContinuousScheduler::has_inflight_dp_groups() const {
  std::lock_guard<std::mutex> lock(dp_async_mutex_);
  return std::any_of(inflight_dp_slots_.begin(),
                     inflight_dp_slots_.end(),
                     [](const InflightDpSlot& slot) { return slot.active; });
}

namespace {
bool dp_target_streaming() {
#if defined(USE_MUSA)
  static const bool enabled =
      util::get_bool_env("XLLM_QWEN4_DP_EARLY_TOKEN", false) &&
      util::get_bool_env("XLLM_QWEN4_PURE_DP", false) &&
      util::get_bool_env("XLLM_QWEN4_ASYNC_PREFILL_DP", false);
  return enabled;
#else
  return false;
#endif
}
}  // namespace

void ContinuousScheduler::process_completed_dp_slot(
    std::vector<std::shared_ptr<Request>>& requests,
    std::vector<Sequence*>& /*sequences*/) {
  // Only release failed requests after any pending draft is complete.
  for (const auto& request : requests) {
    if (request && !request->cancelled() &&
        request->error_status().has_value()) {
      release_failed_request(request);
    }
  }
  on_prefill_requests_completed(requests);

  std::vector<std::shared_ptr<Request>> finished;
  auto state = make_state();
  for (auto& req : requests) {
    if (req == nullptr) {
      continue;
    }
    req->update_connection_status();
    if (req->finished() || req->cancelled()) {
      clear_mtp_bootstrap(req.get());
      kv_cache_manager_->deallocate(req.get());
      finished.emplace_back(req);
      continue;
    }
    policy_->handle_running_requests(req, state);
    if (batch_mode_.enable_chunked_prefill &&
        req->sequences()[0]->is_chunked_prefill_stage()) {
      chunk_queue_->push(req, /*if_back=*/true);
    } else {
      decode_queue_->push(req, /*if_back=*/true);
    }
  }
  if (!finished.empty()) {
    response_processor_->process_completed_requests(finished);
  }
}

bool ContinuousScheduler::harvest_completed_dp_groups() {
  bool harvested_any = false;
  for (size_t dp_rank = 0; dp_rank < inflight_dp_slots_.size(); ++dp_rank) {
    auto& slot = inflight_dp_slots_[dp_rank];
    dp_early::Publication::Work work{false, false};
    {
      std::lock_guard<std::mutex> lock(dp_async_mutex_);
      if (!slot.active) {
        continue;
      }
      work = dp_target_streaming()
                 ? dp_early::publication().harvest(&slot.batch, slot.done)
                 : dp_early::Publication::Work{slot.done, slot.done};
    }
    // The scheduler alone owns the slot after the target handoff. The rank
    // worker finishes only its draft and sets done under dp_async_mutex_.
    if (work.publish) {
      refresh_sequences_from_requests(slot.requests, slot.sequences);
      update_token_latency_metrics(slot.sequences);
      std::vector<std::shared_ptr<Request>> stream_requests;
      for (const auto& request : slot.requests) {
        if (request && !request->cancelled() &&
            !request->error_status().has_value() && request->state().stream) {
          stream_requests.emplace_back(request);
        }
      }
      if (!stream_requests.empty()) {
        response_processor_->process_stream_requests(stream_requests);
        if (!work.finish) {
          LOG_FIRST_N(INFO, 64)
              << "[QWEN4_DP_EARLY_TOKEN] queued before draft completion rank="
              << dp_rank;
        }
      }
      harvested_any = true;
    }
    if (!work.finish) {
      continue;
    }
    std::vector<std::shared_ptr<Request>> done_requests;
    std::vector<Sequence*> done_sequences;
    {
      std::lock_guard<std::mutex> lock(dp_async_mutex_);
      done_requests = std::move(slot.requests);
      done_sequences = std::move(slot.sequences);
      slot.batch = Batch();
      slot.active = false;
      slot.done = false;
    }
    process_completed_dp_slot(done_requests, done_sequences);
    harvested_any = true;
  }
  return harvested_any;
}

void ContinuousScheduler::drain_all_inflight_dp_groups() {
  while (true) {
    harvest_completed_dp_groups();
    std::unique_lock<std::mutex> lock(dp_async_mutex_);
    const bool any_active = std::any_of(
        inflight_dp_slots_.begin(),
        inflight_dp_slots_.end(),
        [](const InflightDpSlot& slot) { return slot.active; });
    if (!any_active) {
      break;
    }
    dp_async_cv_.wait_for(lock, std::chrono::milliseconds(5));
  }
}

void ContinuousScheduler::step_async_prefill_dp(const absl::Duration& timeout) {
  const auto deadline = absl::Now() + timeout;
  while (true) {
    apply_cancel_requests();
    const bool harvested = harvest_completed_dp_groups();

    std::vector<bool> busy_dp_ranks(inflight_dp_slots_.size(), false);
    size_t free_dp_count = 0;
    {
      std::lock_guard<std::mutex> lock(dp_async_mutex_);
      for (size_t i = 0; i < inflight_dp_slots_.size(); ++i) {
        busy_dp_ranks[i] = inflight_dp_slots_[i].active;
        if (!busy_dp_ranks[i]) {
          ++free_dp_count;
        }
      }
    }

    auto state = make_state();
    state.busy_dp_ranks = busy_dp_ranks;
    policy_->drain_request_queue(state, request_queue_);

    bool launched_any = false;
    if (free_dp_count > 0 && if_queue_not_empty()) {
      Timer timer;
      running_requests_.clear();
      running_sequences_.clear();
      running_sequences_budgets_.clear();

      std::vector<std::shared_ptr<Request>> finished;
      drain_decode_restore_waiting(finished);

      ScheduleBudget budget;
      budget.estimate_latency = profile_manager_->get_constant_overhead();
      const int64_t dp_size = options_.dp_size();
      const int64_t per_group_cap =
          std::max<int64_t>(1, options_.max_tokens_per_batch());
      budget.remaining_token_budget =
          static_cast<size_t>(per_group_cap * static_cast<int64_t>(free_dp_count));
      budget.remaining_seq_budget = std::max(options_.max_seqs_per_batch(), 1);
      budget.latency_budget = options_.max_global_tpot_ms();
      budget.num_preempted_requests = 0;
      budget.dp_group_token_caps.assign(static_cast<size_t>(dp_size),
                                        static_cast<size_t>(per_group_cap));
      budget.dp_group_token_used.assign(static_cast<size_t>(dp_size), 0);
      for (size_t i = 0; i < busy_dp_ranks.size(); ++i) {
        if (busy_dp_ranks[i]) {
          budget.dp_group_token_used[i] = static_cast<size_t>(per_group_cap);
        }
      }

      policy_->schedule(state, budget, finished);
      if (!finished.empty()) {
        response_processor_->process_completed_requests(finished);
      }

      auto batches =
          BatchFactory::get_instance(options_.dp_size())
              ->create_batches(running_requests_,
                               running_sequences_,
                               running_sequences_budgets_,
                               kv_cache_manager_->get_swap_block_transfer_infos());
      const bool is_batches_empty = std::all_of(
          batches.begin(), batches.end(), [](const Batch& b) { return b.empty(); });
      if (!is_batches_empty) {
        COUNTER_ADD(scheduling_latency_seconds, timer.elapsed_seconds());
        kv_cache_manager_->transfer_blocks(batches);

        std::vector<std::vector<std::shared_ptr<Request>>> reqs_by_dp(
            static_cast<size_t>(dp_size));
        std::vector<std::vector<Sequence*>> seqs_by_dp(
            static_cast<size_t>(dp_size));
        for (auto& req : running_requests_) {
          if (req == nullptr || req->sequences().empty()) {
            continue;
          }
          const int32_t r = req->sequences()[0]->dp_rank();
          CHECK(r >= 0 && r < dp_size);
          reqs_by_dp[r].emplace_back(req);
          for (auto& seq : req->sequences()) {
            if (seq != nullptr) {
              seqs_by_dp[r].emplace_back(seq.get());
            }
          }
        }
        running_requests_.clear();
        running_sequences_.clear();
        running_sequences_budgets_.clear();

        for (int32_t r = 0; r < dp_size; ++r) {
          if (batches[r].empty()) {
            continue;
          }
          {
            std::lock_guard<std::mutex> lock(dp_async_mutex_);
            auto& slot = inflight_dp_slots_[r];
            CHECK(!slot.active) << "Attempted to launch on busy dp_rank=" << r;
            slot.active = true;
            slot.done = false;
            slot.batch = std::move(batches[r]);
            slot.requests = std::move(reqs_by_dp[r]);
            slot.sequences = std::move(seqs_by_dp[r]);
            if (dp_target_streaming() &&
                engine_->model_args().model_type() == "qwen4_moe" &&
                std::any_of(slot.requests.begin(),
                            slot.requests.end(),
                            [](const std::shared_ptr<Request>& request) {
                              return request && request->state().stream;
                            })) {
              CHECK(dp_early::publication().start(&slot.batch, &dp_async_cv_));
            }
          }
          dp_step_workers_[r]->schedule([this, r]() {
            engine_->step_dp_group(static_cast<uint32_t>(r),
                                   inflight_dp_slots_[r].batch);
            {
              std::lock_guard<std::mutex> lock(dp_async_mutex_);
              inflight_dp_slots_[r].done = true;
            }
            dp_async_cv_.notify_one();
          });
          launched_any = true;
        }
      } else {
        kv_cache_manager_->transfer_blocks();
      }
      policy_->report_metrics(
          state, timer.elapsed_seconds(), budget.num_preempted_requests);
    }

    if (launched_any || harvested) {
      return;
    }

    const auto now = absl::Now();
    if (now >= deadline) {
      return;
    }
    const auto wait_slice =
        std::min(absl::Milliseconds(1), deadline - now);
    std::unique_lock<std::mutex> lock(dp_async_mutex_);
    const bool ready_done = std::any_of(
        inflight_dp_slots_.begin(),
        inflight_dp_slots_.end(),
        [](const InflightDpSlot& s) { return s.active && s.done; });
    if (!ready_done) {
      dp_async_cv_.wait_for(
          lock,
          std::chrono::microseconds(absl::ToInt64Microseconds(wait_slice)));
    }
  }
}

}  // namespace xllm
