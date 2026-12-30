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

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

#include "core/common/instance_role_util.h"
#include "core/framework/config/scheduler_config.h"
#include "core/platform/platform.h"
#include "core/util/utils.h"
#include "framework/request/priority_comparator.h"
#include "scheduler/scheduler_policy.h"

namespace xllm {

// =============================================================================
// PrefillFirstPolicy
// =============================================================================

PrefillFirstPolicy::PrefillFirstPolicy(
    const BatchMode& mode,
    const ContinuousScheduler::Options& options)
    : SchedulerPolicy(mode, options) {
  const char* bp_env = std::getenv("XLLM_DSV41_PREFILL_DECODE_BACKPRESSURE");
  if (bp_env != nullptr && bp_env[0] != '\0') {
    prefill_decode_backpressure_set_ = true;
    prefill_decode_backpressure_ = (bp_env[0] != '0');
  }
  const char* bp_max_env =
      std::getenv("XLLM_DSV41_PREFILL_DECODE_BACKPRESSURE_MAX_SEQS");
  const int64_t parsed_cap =
      (bp_max_env != nullptr && bp_max_env[0] != '\0')
          ? std::atoll(bp_max_env)
          : int64_t{0};
  if (parsed_cap > 0) {
    prefill_decode_backpressure_max_seqs_ = static_cast<size_t>(parsed_cap);
  } else if (options_.max_seqs_per_batch() > 0) {
    prefill_decode_backpressure_max_seqs_ =
        static_cast<size_t>(options_.max_seqs_per_batch());
  }
}

void PrefillFirstPolicy::schedule(
    SchedulerState& state,
    ScheduleBudget& budget,
    std::vector<std::shared_ptr<Request>>& finished) {
  // === Requeue phase ===
  const bool pd_prefill_overlap = state.options.enable_schedule_overlap() &&
                                  is_pd_prefill_role(state.options);
  const auto should_requeue = [&](const std::shared_ptr<Request>& request) {
    // Prefill continuations depend on the prompt cursor, not a sampled token
    // from the previous batch. The final chunk remains in result collection.
    return request != nullptr &&
           (!pd_prefill_overlap || (batch_mode_.enable_chunked_prefill &&
                                    request->is_chunked_prefill_stage()));
  };
  if (batch_mode_.priority_strategy == "fcfs") {
    // ContinuousScheduler / PrefillOnlyScheduler with FCFS:
    // Respect last_step_prefill for insertion order.
    if (state.last_step_prefill || pd_prefill_overlap) {
      // Forward iterate: push_back for decode maintains FCFS order.
      // Continuations go to chunk_queue front (reverse order preserved by
      // collecting then pushing).
      for (auto it = state.running_requests.cbegin();
           it != state.running_requests.cend();
           ++it) {
        if (!should_requeue(*it)) {
          continue;
        }
        auto req = *it;
        handle_running_requests(req, state);
        if (batch_mode_.enable_chunked_prefill &&
            req->sequences()[0]->is_chunked_prefill_stage()) {
          state.chunk_queue.push(req, /*if_back=*/true);
        } else {
          state.decode_queue.push(req, /*if_back=*/true);
        }
      }
    } else {
      // last step was decode -- all requests here are decode stage
      for (auto it = state.running_requests.crbegin();
           it != state.running_requests.crend();
           ++it) {
        if (*it == nullptr) {
          continue;
        }
        auto req = *it;
        handle_running_requests(req, state);
        state.decode_queue.push(req, /*if_back=*/false);
      }
    }
  } else {
    // Priority / deadline / multi_slo_and_prio in exclusive mode.
    for (auto it = state.running_requests.cbegin();
         it != state.running_requests.cend();
         ++it) {
      if (!should_requeue(*it)) {
        continue;
      }
      auto req = *it;
      handle_running_requests(req, state);
      if (batch_mode_.enable_chunked_prefill &&
          req->sequences()[0]->is_chunked_prefill_stage()) {
        state.chunk_queue.push(req);
      } else {
        state.decode_queue.push(req);
      }
    }
  }
  const bool prev_step_prefill = state.last_step_prefill;
  reset_batch_state(state);

  // Requeue / MPMC drain can shuffle FCFS order. Sort waiting prefill
  // queues by created_time so earlier requests stay at the front.
  if (batch_mode_.priority_strategy == "fcfs") {
    auto fcfs_cmp = create_comparator("fcfs", /*is_reversed=*/true);
    if (!state.prefill_queue.empty() && state.prefill_queue.supports_sort()) {
      state.prefill_queue.sort(fcfs_cmp);
    }
    if (!state.chunk_queue.empty() && state.chunk_queue.supports_sort()) {
      state.chunk_queue.sort(fcfs_cmp);
    }
  }

  // === Schedule phase ===
  budget.latency_budget = options_.max_global_ttft_ms();

  // Compute urgency + reorder for both prefill queues together.
  adjust_latency_budget_and_reorder(&state.chunk_queue,
                                    &state.prefill_queue,
                                    budget.latency_budget,
                                    /*for_prefill=*/true,
                                    state);

  // Interleave decode steps between consecutive chunked-prefill steps so long
  // or cold prompts do not starve active decoding.
  const ModelScheduleHints hints = resolve_model_schedule_hints(state);
  const int64_t interleave_steps = hints.chunk_interleave_decode_steps;
  const bool enable_chunk_decode_interleave = interleave_steps > 0;
  if (enable_chunk_decode_interleave && prev_step_prefill) {
    consec_decode_steps_ = 0;
  }
  const bool defer_prefill_for_decode =
      enable_chunk_decode_interleave && !state.chunk_queue.empty() &&
      !state.decode_queue.empty() && consec_decode_steps_ < interleave_steps;
  if (defer_prefill_for_decode) {
    ++sched_prof_defer_interleave_;
  }

  // Schedule chunked prefill continuations first (unless interleaving decode).
  std::vector<size_t> reserved_full_footprint(
      static_cast<size_t>(state.options.dp_size()), 0);
  if (!defer_prefill_for_decode) {
    schedule_prefill_from_queue(
        &state.chunk_queue, state, budget, finished, reserved_full_footprint);
  }
  // Then host restores, after in-flight restores in chunk_queue progressed.
  schedule_decode_restore(state, budget);

  // Optional bounded decode-priority / prefill coalescing (default OFF;
  // enabled via env vars for A/B tuning without recompiling).
  static const bool w8v_decode_prio_enable = []() {
    const char* e = std::getenv("XLLM_VLM_DECODE_PRIO_ENABLE");
    return (e != nullptr && e[0] == '1');
  }();
  bool w8v_handled_defer = false;
  bool defer_new_prefill = defer_prefill_for_decode;
  if (!defer_new_prefill && w8v_decode_prio_enable) {
    w8v_handled_defer = true;
    if (state.running_sequences.empty() && state.chunk_queue.empty() &&
        !state.prefill_queue.empty() && !state.decode_queue.empty()) {
      static const int64_t dp_t0_target = []() {
        const char* e = std::getenv("XLLM_VLM_DECODE_PRIO_T0_TARGET");
        return (e != nullptr && e[0] != '\0') ? std::atoll(e) : int64_t{2};
      }();
      static const double dp_t0_wait = []() {
        const char* e = std::getenv("XLLM_VLM_DECODE_PRIO_T0_WAIT_MS");
        return (e != nullptr && e[0] != '\0') ? std::atof(e) : 0.0;
      }();
      static const int64_t dp_t1_target = []() {
        const char* e = std::getenv("XLLM_VLM_DECODE_PRIO_T1_TARGET");
        return (e != nullptr && e[0] != '\0') ? std::atoll(e) : int64_t{4};
      }();
      static const double dp_t1_wait = []() {
        const char* e = std::getenv("XLLM_VLM_DECODE_PRIO_T1_WAIT_MS");
        return (e != nullptr && e[0] != '\0') ? std::atof(e) : 0.0;
      }();
      static const int64_t dp_t2_target = []() {
        const char* e = std::getenv("XLLM_VLM_DECODE_PRIO_T2_TARGET");
        return (e != nullptr && e[0] != '\0') ? std::atoll(e) : int64_t{8};
      }();
      static const double dp_t2_wait = []() {
        const char* e = std::getenv("XLLM_VLM_DECODE_PRIO_T2_WAIT_MS");
        return (e != nullptr && e[0] != '\0') ? std::atof(e) : 0.0;
      }();
      static const int64_t dp_t3_target = []() {
        const char* e = std::getenv("XLLM_VLM_DECODE_PRIO_T3_TARGET");
        return (e != nullptr && e[0] != '\0') ? std::atoll(e) : int64_t{16};
      }();
      static const double dp_t3_wait = []() {
        const char* e = std::getenv("XLLM_VLM_DECODE_PRIO_T3_WAIT_MS");
        return (e != nullptr && e[0] != '\0') ? std::atof(e) : 0.0;
      }();
      static const double dp_kv_defer_util = []() {
        const char* e = std::getenv("XLLM_VLM_DECODE_PRIO_KV_DEFER_UTIL");
        return (e != nullptr && e[0] != '\0') ? std::atof(e) : 0.55;
      }();
      static const int64_t dp_drain_small = []() {
        const char* e = std::getenv("XLLM_VLM_DECODE_PRIO_DRAIN_SMALL_DECODE");
        return (e != nullptr && e[0] != '\0') ? std::atoll(e) : int64_t{0};
      }();

      const int64_t dp_decode_q =
          static_cast<int64_t>(state.decode_queue.size());
      const int64_t dp_prefill_q =
          static_cast<int64_t>(state.prefill_queue.size());
      const int64_t dp_total_active = dp_decode_q + dp_prefill_q;
      int64_t eff_target = dp_t0_target;
      double eff_wait = dp_t0_wait;
      if (dp_total_active >= 11) {
        eff_target = dp_t3_target;
        eff_wait = dp_t3_wait;
      } else if (dp_total_active >= 7) {
        eff_target = dp_t2_target;
        eff_wait = dp_t2_wait;
      } else if (dp_total_active >= 4) {
        eff_target = dp_t1_target;
        eff_wait = dp_t1_wait;
      }
      if (eff_wait > 0.0) {
        const absl::Time now = absl::Now();
        double oldest_wait_ms = 0.0;
        for (auto it = state.prefill_queue.begin();
             it != state.prefill_queue.end();
             ++it) {
          if (*it != nullptr) {
            const double w_ms =
                absl::ToDoubleMilliseconds(now - (*it)->created_time());
            if (w_ms > oldest_wait_ms) {
              oldest_wait_ms = w_ms;
            }
          }
        }
        const double kv_util =
            (state.kv_cache_manager != nullptr)
                ? static_cast<double>(
                      state.kv_cache_manager->kv_cache_utilization())
                : 0.0;
        const bool need_more_reqs = (dp_prefill_q < eff_target);
        const bool kv_pressure_defer =
            (dp_kv_defer_util > 0.0 && kv_util >= dp_kv_defer_util);
        const bool small_decode_drain =
            (dp_drain_small > 0 && dp_decode_q <= dp_drain_small);
        if (oldest_wait_ms < eff_wait &&
            (need_more_reqs || kv_pressure_defer || small_decode_drain)) {
          defer_new_prefill = true;
          ++sched_prof_defer_coalesce_;
        }
      }
    }
  }

  static const int64_t coal_min_decode = []() {
    const char* e = std::getenv("XLLM_VLM_PREFILL_COALESCE_MIN_DECODE");
    return (e != nullptr && e[0] != '\0') ? std::atoll(e) : int64_t{0};
  }();
  if (!defer_new_prefill && !w8v_handled_defer && coal_min_decode > 0 &&
      state.running_sequences.empty() && state.chunk_queue.empty() &&
      !state.prefill_queue.empty()) {
    static const int64_t coal_target_reqs = []() {
      const char* e = std::getenv("XLLM_VLM_PREFILL_COALESCE_TARGET_REQS");
      return (e != nullptr && e[0] != '\0') ? std::atoll(e) : int64_t{4};
    }();
    static const double coal_max_wait_ms = []() {
      const char* e = std::getenv("XLLM_VLM_PREFILL_COALESCE_MAX_WAIT_MS");
      return (e != nullptr && e[0] != '\0') ? std::atof(e) : 0.0;
    }();
    static const int64_t coal_mid_decode = []() {
      const char* e = std::getenv("XLLM_VLM_PREFILL_COALESCE_MID_DECODE");
      return (e != nullptr && e[0] != '\0') ? std::atoll(e) : int64_t{0};
    }();
    static const int64_t coal_mid_target = []() {
      const char* e = std::getenv("XLLM_VLM_PREFILL_COALESCE_MID_TARGET_REQS");
      return (e != nullptr && e[0] != '\0') ? std::atoll(e) : int64_t{4};
    }();
    static const double coal_mid_wait_ms = []() {
      const char* e = std::getenv("XLLM_VLM_PREFILL_COALESCE_MID_MAX_WAIT_MS");
      return (e != nullptr && e[0] != '\0') ? std::atof(e) : 0.0;
    }();
    static const int64_t coal_high_decode = []() {
      const char* e = std::getenv("XLLM_VLM_PREFILL_COALESCE_HIGH_DECODE");
      return (e != nullptr && e[0] != '\0') ? std::atoll(e) : int64_t{0};
    }();
    static const int64_t coal_high_target = []() {
      const char* e = std::getenv("XLLM_VLM_PREFILL_COALESCE_HIGH_TARGET_REQS");
      return (e != nullptr && e[0] != '\0') ? std::atoll(e) : int64_t{6};
    }();
    static const double coal_high_wait_ms = []() {
      const char* e = std::getenv("XLLM_VLM_PREFILL_COALESCE_HIGH_MAX_WAIT_MS");
      return (e != nullptr && e[0] != '\0') ? std::atof(e) : 0.0;
    }();
    const int64_t cur_decode_q =
        static_cast<int64_t>(state.decode_queue.size());
    const int64_t cur_total_active =
        cur_decode_q + static_cast<int64_t>(state.prefill_queue.size());
    const bool use_high_tier =
        (coal_high_decode > 0 && cur_total_active >= coal_high_decode);
    const bool use_mid_tier =
        (!use_high_tier && coal_mid_decode > 0 &&
         cur_total_active >= coal_mid_decode);
    const int64_t eff_target_reqs =
        use_high_tier ? coal_high_target
                      : (use_mid_tier ? coal_mid_target : coal_target_reqs);
    const double eff_max_wait_ms =
        use_high_tier ? coal_high_wait_ms
                      : (use_mid_tier ? coal_mid_wait_ms : coal_max_wait_ms);
    if (eff_max_wait_ms > 0.0 && cur_decode_q >= coal_min_decode &&
        static_cast<int64_t>(state.prefill_queue.size()) < eff_target_reqs) {
      const absl::Time now = absl::Now();
      double oldest_wait_ms = 0.0;
      for (auto it = state.prefill_queue.begin();
           it != state.prefill_queue.end();
           ++it) {
        if (*it != nullptr) {
          const double w_ms =
              absl::ToDoubleMilliseconds(now - (*it)->created_time());
          if (w_ms > oldest_wait_ms) {
            oldest_wait_ms = w_ms;
          }
        }
      }
      if (oldest_wait_ms < eff_max_wait_ms) {
        defer_new_prefill = true;
        ++sched_prof_defer_coalesce_;
      }
    }
  }

  // Decode-queue backpressure on fresh prefill admission only (default ON for
  // single-node MUSA DSV4.1 when max_seqs_per_batch > 1; never blocks chunk
  // continuations, host restores, or preempted replays).
  const bool backpressure_active =
      prefill_decode_backpressure_set_
          ? prefill_decode_backpressure_
          : (Platform::is_musa() &&
             util::is_deepseek_v41_model_type(state.model_args.model_type()) &&
             !state.options.enable_disagg_pd() &&
             prefill_decode_backpressure_max_seqs_ > 1);
  std::vector<std::shared_ptr<Request>> bp_deferred_prefills;
  if (!defer_new_prefill && backpressure_active &&
      prefill_decode_backpressure_max_seqs_ > 0 &&
      !state.prefill_queue.empty()) {
    const size_t bp_cap = prefill_decode_backpressure_max_seqs_;
    auto projected_active_seqs =
        [](const std::shared_ptr<Request>& req) -> size_t {
      if (req == nullptr || req->finished() || req->cancelled()) {
        return 0;
      }
      size_t unfinished = 0;
      for (const auto& s : req->sequences()) {
        if (s != nullptr && !s->finished()) {
          ++unfinished;
        }
      }
      if (unfinished == 0) {
        return 0;
      }
      size_t footprint = unfinished;
      if (req->check_beam_search()) {
        footprint = std::max(
            footprint,
            static_cast<size_t>(req->state().sampling_param.beam_width));
      }
      if (req->sequences().size() == 1 &&
          req->sequences()[0]->is_prefill_stage()) {
        footprint = std::max(footprint, req->best_of());
      }
      return footprint;
    };

    size_t active_seqs = 0;
    for (const auto& req : state.running_requests) {
      active_seqs += projected_active_seqs(req);
    }
    for (auto it = state.decode_queue.begin(); it != state.decode_queue.end();
         ++it) {
      active_seqs += projected_active_seqs(*it);
    }
    for (auto it = state.chunk_queue.begin(); it != state.chunk_queue.end();
         ++it) {
      active_seqs += projected_active_seqs(*it);
    }
    for (const auto& entry : state.decode_restore_waiting) {
      active_seqs += projected_active_seqs(entry.request);
    }

    std::vector<std::shared_ptr<Request>> admissible;
    admissible.reserve(state.prefill_queue.size());
    while (!state.prefill_queue.empty()) {
      auto req = state.prefill_queue.top();
      state.prefill_queue.pop_top();
      const size_t fp = projected_active_seqs(req);
      if ((req != nullptr && req->preempted()) ||
          (active_seqs == 0 && admissible.empty()) ||
          (fp <= bp_cap && active_seqs <= bp_cap - fp)) {
        admissible.emplace_back(std::move(req));
        active_seqs += fp;
      } else {
        bp_deferred_prefills.emplace_back(std::move(req));
      }
    }
    const bool preserve_queue_order = state.prefill_queue.supports_sort();
    for (auto& req : admissible) {
      if (preserve_queue_order) {
        state.prefill_queue.push(std::move(req), /*if_back=*/true);
      } else {
        state.prefill_queue.push(std::move(req));
      }
    }
    if (state.prefill_queue.empty()) {
      defer_new_prefill = true;
      ++sched_prof_defer_bp_;
    }
  }

  // Then new prefill requests.
  if (!defer_new_prefill) {
    schedule_prefill_from_queue(
        &state.prefill_queue, state, budget, finished, reserved_full_footprint);
  }

  const bool preserve_deferred_order = state.prefill_queue.supports_sort();
  for (auto& req : bp_deferred_prefills) {
    if (preserve_deferred_order) {
      state.prefill_queue.push(std::move(req), /*if_back=*/true);
    } else {
      state.prefill_queue.push(std::move(req));
    }
  }

  if (!state.running_sequences.empty()) {
    state.last_step_prefill = true;
  }

  // If no prefill sequences were scheduled, try decode.
  if (state.running_sequences.empty()) {
    budget.latency_budget = options_.max_global_tpot_ms();
    adjust_latency_budget_and_reorder(&state.decode_queue,
                                      /*second_queue=*/nullptr,
                                      budget.latency_budget,
                                      /*for_prefill=*/false,
                                      state);
    schedule_decode_from_queue(&state.decode_queue, state, budget, finished);
  }

  if (enable_chunk_decode_interleave) {
    if (state.last_step_prefill) {
      consec_decode_steps_ = 0;
    } else if (!state.running_sequences.empty()) {
      if (consec_decode_steps_ < interleave_steps) {
        ++consec_decode_steps_;
      }
    } else if (defer_prefill_for_decode) {
      // Decode could not admit any sequence when prefill was deferred; release
      // the interleave guard so chunked prefill can make progress next step.
      consec_decode_steps_ = interleave_steps;
    }
  }

  static const int sched_prof = []() {
    const char* e = std::getenv("XLLM_VLM_SCHED_PROF");
    return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
  }();
  if (sched_prof > 0 && !state.running_sequences.empty()) {
    ++sched_prof_steps_;
    if (state.last_step_prefill) {
      ++sched_prof_prefill_steps_;
      sched_prof_prefill_seqs_ +=
          static_cast<int64_t>(state.running_sequences.size());
    } else {
      ++sched_prof_decode_steps_;
      sched_prof_decode_seqs_ +=
          static_cast<int64_t>(state.running_sequences.size());
    }
    if (sched_prof_steps_ % 200 == 0) {
      LOG(INFO) << "VLM_SCHED_PROF steps=" << sched_prof_steps_
                << " pf_steps=" << sched_prof_prefill_steps_
                << " pf_seqs=" << sched_prof_prefill_seqs_
                << " dec_steps=" << sched_prof_decode_steps_
                << " dec_seqs=" << sched_prof_decode_seqs_
                << " defer_il=" << sched_prof_defer_interleave_
                << " defer_bp=" << sched_prof_defer_bp_
                << " defer_coal=" << sched_prof_defer_coalesce_;
    }
  }
}

// =============================================================================
// PrefillFirstPolicy::adjust_latency_budget_and_reorder
// =============================================================================

void PrefillFirstPolicy::adjust_latency_budget_and_reorder(
    RequestPriorityQueue* first_queue,
    RequestPriorityQueue* second_queue,
    double& latency_budget,
    bool for_prefill,
    const SchedulerState& state) {
  if (batch_mode_.priority_strategy != "multi_slo_and_prio") {
    return;
  }
  bool both_empty = (first_queue == nullptr || first_queue->empty()) &&
                    (second_queue == nullptr || second_queue->empty());
  if (both_empty) {
    return;
  }
  CHECK(state.profile_manager != nullptr);

  const double constant_overhead =
      state.profile_manager->get_constant_overhead();
  double total_exec_time = 0.0;
  int32_t min_remaining_time = std::numeric_limits<int32_t>::max();
  int32_t min_tpot = std::numeric_limits<int32_t>::max();

  // Lambda to process one queue's requests for metrics.
  auto process_queue = [&](RequestPriorityQueue* queue) {
    if (queue == nullptr || queue->empty()) {
      return;
    }
    for (auto it = queue->begin(); it != queue->end(); ++it) {
      auto request = *it;
      auto& sequence = request->sequences()[0];
      sequence->set_estimated_latency(
          state.profile_manager->predict_step_time(sequence.get(), false));
      request->set_elapsed_time_ms();
      request->set_deadline_ms();
      request->set_starved(false);

      const int32_t remaining_time = request->get_remaining_time();
      total_exec_time += sequence->estimated_latency();
      if (request->tpot_slo_ms() < min_tpot) {
        min_tpot = request->tpot_slo_ms();
      }
      if (remaining_time < sequence->estimated_latency() + constant_overhead) {
        continue;
      }
      if (remaining_time < min_remaining_time) {
        min_remaining_time = remaining_time;
      }
    }
  };

  process_queue(first_queue);
  process_queue(second_queue);

  if (!for_prefill) {
    int32_t latency_budget_threshold = static_cast<int32_t>(0.65 * min_tpot);
    latency_budget = std::max(min_remaining_time, latency_budget_threshold);
  }

  const double lambda = SchedulerConfig::get_instance().aggressive_coeff();
  double load_judge_func = 0.0;
  if (for_prefill) {
    load_judge_func = total_exec_time + constant_overhead;
  } else {
    const double denominator =
        std::max(latency_budget - constant_overhead, 1e-6);
    load_judge_func = total_exec_time * latency_budget / denominator;
  }

  // Lambda to set urgency on one queue's requests.
  auto set_urgency = [&](RequestPriorityQueue* queue) {
    if (queue == nullptr || queue->empty()) {
      return;
    }
    for (auto it = queue->begin(); it != queue->end(); ++it) {
      auto request = *it;
      auto& sequence = request->sequences()[0];

      if (SchedulerConfig::get_instance().enable_starve_prevent()) {
        const int32_t starve_unit_time = sequence->is_prefill_stage()
                                             ? -request->ttft_slo_ms()
                                             : -request->tpot_slo_ms();
        const int32_t starve_time_threshold = static_cast<int32_t>(
            SchedulerConfig::get_instance().starve_threshold() *
            starve_unit_time);
        if (request->get_remaining_time() < starve_time_threshold) {
          request->set_starved(true);
        }
      }

      if (request->get_remaining_time() < lambda * load_judge_func) {
        request->set_urgency(Urgency::URGENT);
      } else {
        request->set_urgency(Urgency::NORMAL);
      }
    }
  };

  set_urgency(first_queue);
  set_urgency(second_queue);

  // Sort each queue independently with the same comparator.
  auto comparator = create_comparator("multi_slo_and_prio", true);
  if (first_queue != nullptr && !first_queue->empty()) {
    CHECK(first_queue->supports_sort())
        << "multi_slo_and_prio requires sortable request queue.";
    first_queue->sort(comparator);
  }
  if (second_queue != nullptr && !second_queue->empty()) {
    CHECK(second_queue->supports_sort())
        << "multi_slo_and_prio requires sortable request queue.";
    second_queue->sort(comparator);
  }

  // Adjust latency budget for prefill based on top request across both queues.
  if (for_prefill) {
    constexpr int32_t kSmallPositiveTimeMs = 2;
    if (min_remaining_time > constant_overhead + kSmallPositiveTimeMs) {
      latency_budget = min_remaining_time;
    } else {
      // Find the top request across both queues.
      std::shared_ptr<Request> top_request;
      if (first_queue != nullptr && !first_queue->empty()) {
        top_request = first_queue->top();
      }
      if (second_queue != nullptr && !second_queue->empty()) {
        if (top_request == nullptr ||
            comparator(second_queue->top(), top_request)) {
          top_request = second_queue->top();
        }
      }
      if (top_request != nullptr) {
        const int32_t top_remaining_time = top_request->get_remaining_time();
        if (top_remaining_time > constant_overhead + kSmallPositiveTimeMs) {
          latency_budget = top_remaining_time;
        } else {
          const auto& top_sequence = top_request->sequences()[0];
          latency_budget = top_sequence->estimated_latency() +
                           constant_overhead + kSmallPositiveTimeMs;
        }
      }
    }
  }
}

}  // namespace xllm
