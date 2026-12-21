/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#pragma once

#include <cstdint>
#include <vector>

#include "core/framework/constraint/json_object_grammar.h"

namespace xllm {
namespace constraint_state_transport {

// Kill switch for trimming the Worker's constraint restore path. No runtime
// flag is wired in this change: ServiceConfig is not propagated to spawned
// workers (worker_server.cpp forwards only DiT / Load / Multimodal / Model
// configs to spawn_worker, and spawn_worker_server_process never initializes
// ServiceConfig), so a ServiceConfig flag would be silently ignored by
// spawned/offline workers and leave a half-working rollback. Rollback is by
// reverting the binary change. The policy keeps skip_enabled as a parameter so
// a future flag only has to thread through both callers once worker config
// propagation is complete and tested.
inline constexpr bool kSkipUnneededWorkerState = true;

// Inputs describing a Worker's constraint-state consumers. Every field is
// OR-ed together. The defaults are the "no consumer" case, so every caller must
// add the signals it observes explicitly; the Master side instead fills the
// conservative union of the SchedulerConfig / SpeculativeConfig /
// per-request signals it can see (see master_consumer_signals below).
struct ConstraintStateConsumerSignals final {
  bool enable_schedule_overlap = false;
  bool enable_speculative_decode = false;
  int32_t num_speculative_tokens = 0;
  bool is_draft_engine = false;
  bool block_diffusion_algorithm = false;
  bool expanded_speculative_validation = false;
};

// True when at least one Worker path consumes restored constraint states:
// schedule overlap advances channel states; MTP / DFlash / DSpark / DFlash2
// (and a draft engine or expanded block-diffusion validation rows) read the
// grammar rows per draft position. Any true flag means the Worker must keep
// the restore path unchanged.
inline bool worker_consumes_constraint_state(
    const ConstraintStateConsumerSignals& signals) {
  return signals.enable_schedule_overlap ||
         signals.enable_speculative_decode ||
         signals.num_speculative_tokens > 0 || signals.is_draft_engine ||
         signals.block_diffusion_algorithm ||
         signals.expanded_speculative_validation;
}

// Master-side signals. The Master only ever sees global configuration, while
// the Worker decides from its Options; the Master must therefore send
// snapshots whenever ANY of these signals is set ("may over-send, never
// under-send"):
//   * SchedulerConfig::enable_schedule_overlap();
//   * any sequence's RequestState-derived enable_schedule_overlap (the same
//     Master Options value that reaches the Worker; embedded/C-API callers can
//     set Options directly without SchedulerConfig, and tests set the
//     per-sequence flag alone);
//   * speculative configuration: num_speculative_tokens > 0, a configured
//     draft model, a non-MTP algorithm, or a block-diffusion algorithm.
// A Worker's draft role and expanded-validation arity are not observable from
// the Master, but both only exist under speculative decoding and are therefore
// covered by the speculative signal.
inline ConstraintStateConsumerSignals master_consumer_signals(
    bool scheduler_overlap,
    bool any_sequence_overlap,
    bool speculative_configured,
    int32_t num_speculative_tokens,
    bool block_diffusion_algorithm) {
  ConstraintStateConsumerSignals signals;
  signals.enable_schedule_overlap =
      scheduler_overlap || any_sequence_overlap;
  signals.enable_speculative_decode = speculative_configured;
  signals.num_speculative_tokens = num_speculative_tokens;
  signals.block_diffusion_algorithm = block_diffusion_algorithm;
  return signals;
}

// Engine Options snapshot the Master actually serves (from the same
// runtime::Options that constructs the engine and Worker), as opposed to the
// process-wide SchedulerConfig / SpeculativeConfig singletons. An embedded
// caller can construct LLMMaster(Options) with draft_model_path /
// num_speculative_tokens / speculative flags without initializing those
// singletons, so the concrete engine Options must be authoritative for the
// Master's consumer check. A caller that cannot provide this snapshot must
// conservatively retain snapshots instead of assuming "no consumer".
struct EngineConstraintConsumerOptions final {
  bool enable_schedule_overlap = false;
  bool enable_speculative_decode = false;
  int32_t num_speculative_tokens = 0;
  bool is_draft_engine = false;
  bool has_draft_model = false;
  bool block_diffusion_algorithm = false;
  bool non_mtp_algorithm = false;
};

inline ConstraintStateConsumerSignals
master_consumer_signals_from_engine_options(
    const EngineConstraintConsumerOptions& options) {
  ConstraintStateConsumerSignals signals;
  signals.enable_schedule_overlap = options.enable_schedule_overlap;
  // A configured draft model or non-MTP algorithm implies a drafter/target
  // that may consume per-position state even when a boolean flag was left at
  // its default; keep the decision conservative.
  signals.enable_speculative_decode =
      options.enable_speculative_decode || options.has_draft_model ||
      options.non_mtp_algorithm;
  signals.num_speculative_tokens = options.num_speculative_tokens;
  signals.is_draft_engine = options.is_draft_engine;
  signals.block_diffusion_algorithm = options.block_diffusion_algorithm;
  return signals;
}

inline ConstraintStateConsumerSignals merge_consumer_signals(
    const ConstraintStateConsumerSignals& lhs,
    const ConstraintStateConsumerSignals& rhs) {
  ConstraintStateConsumerSignals merged;
  merged.enable_schedule_overlap =
      lhs.enable_schedule_overlap || rhs.enable_schedule_overlap;
  merged.enable_speculative_decode =
      lhs.enable_speculative_decode || rhs.enable_speculative_decode;
  merged.num_speculative_tokens =
      lhs.num_speculative_tokens > rhs.num_speculative_tokens
          ? lhs.num_speculative_tokens
          : rhs.num_speculative_tokens;
  merged.is_draft_engine = lhs.is_draft_engine || rhs.is_draft_engine;
  merged.block_diffusion_algorithm =
      lhs.block_diffusion_algorithm || rhs.block_diffusion_algorithm;
  merged.expanded_speculative_validation =
      lhs.expanded_speculative_validation ||
      rhs.expanded_speculative_validation;
  return merged;
}

// What the Master writes for one row of json_object_state_snapshots. The
// vector is always sized exactly like json_object_states / sample_sequence_ids,
// so a trimmed row is a disabled placeholder rather than a deleted entry.
enum class ConstraintSnapshotRowAction : uint8_t {
  kDisabledPlaceholder = 0,
  kSerializeSnapshot = 1,
  kConstrainedWithoutSnapshot = 2,
};

// Row-level Master policy:
//   * uninitialized state -> disabled placeholder (unchanged);
//   * backend supports spec snapshots and has no per-request grammar
//     (builtin) -> serialize as before, even with no Worker consumer, because
//     only per-request-grammar rows have a safe rebuild-on-demand identity;
//   * per-request grammar (xgrammar) with no Worker consumer -> disabled
//     placeholder (the Worker does not restore it; the Master still sends the
//     filter_bitmask);
//   * per-request grammar with a consumer, or any legacy backend without spec
//     snapshot support -> serialize / fail-closed exactly as before.
inline ConstraintSnapshotRowAction master_snapshot_row_action(
    bool has_worker_consumer,
    bool state_initialized,
    bool supports_spec_snapshot,
    bool has_per_request_grammar) {
  if (!state_initialized) {
    return ConstraintSnapshotRowAction::kDisabledPlaceholder;
  }
  if (supports_spec_snapshot) {
    if (!has_worker_consumer && has_per_request_grammar) {
      return ConstraintSnapshotRowAction::kDisabledPlaceholder;
    }
    return ConstraintSnapshotRowAction::kSerializeSnapshot;
  }
  return ConstraintSnapshotRowAction::kConstrainedWithoutSnapshot;
}

// An enabled snapshot carries a per-request grammar exactly when it holds a
// non-empty GrammarSpec; restore_json_object_states routes on the same
// condition, so the skip predicate cannot drift from the restore path.
inline bool snapshot_is_enabled_xgrammar(
    const JsonObjectGrammarSnapshot& snapshot) {
  return snapshot.enabled && snapshot.grammar_spec != nullptr &&
         !snapshot.grammar_spec->empty();
}

// What restore_json_object_states does with a disabled snapshot row. A live
// state may still be present on an intra-process arrival (the new Master
// trims XGrammar snapshots to disabled placeholders, while a same-process
// ForwardInput keeps carrying the live ConstraintState; mixed batches can
// also hand the Worker a disabled XGrammar row beside a live builtin row).
// Keep any initialized live state for every backend; only a row with neither
// a live state nor a serializable snapshot falls back to the fail-closed
// constrained_without_snapshot error, and otherwise becomes unconstrained.
enum class DisabledSnapshotRowAction : uint8_t {
  kPreserveLiveState = 0,
  kEmptyUnconstrained = 1,
  kFailClosed = 2,
};

inline DisabledSnapshotRowAction disabled_snapshot_row_action(
    bool has_live_state,
    bool constrained_without_snapshot) {
  if (has_live_state) {
    return DisabledSnapshotRowAction::kPreserveLiveState;
  }
  if (constrained_without_snapshot) {
    return DisabledSnapshotRowAction::kFailClosed;
  }
  return DisabledSnapshotRowAction::kEmptyUnconstrained;
}

// Worker-side batch policy: skip restore only when the kill switch is on, no
// consumer signal is set, and every enabled snapshot is an XGrammar snapshot.
// Disabled placeholders (new Master / mixed batches' XGrammar rows) are fine;
// any enabled builtin row, any enabled non-XGrammar row, and any
// constrained_without_snapshot marker keeps the old restore path so the
// fail-closed error channel and row alignment stay untouched. The Worker calls
// this on the entry snapshots (same-process/SHM arrivals) AND on the snapshots
// materialized by ForwardInput::to()/packed unpack (brpc/RPC packed arrivals,
// which carry an empty entry snapshot vector; see batch_packed_input_test).
inline bool can_skip_worker_constraint_restore(
    const std::vector<JsonObjectGrammarSnapshot>& snapshots,
    const ConstraintStateConsumerSignals& signals,
    bool skip_enabled = kSkipUnneededWorkerState) {
  if (!skip_enabled || snapshots.empty()) {
    return false;
  }
  if (worker_consumes_constraint_state(signals)) {
    return false;
  }
  for (const auto& snapshot : snapshots) {
    if (snapshot.constrained_without_snapshot) {
      return false;
    }
    if (snapshot.enabled && !snapshot_is_enabled_xgrammar(snapshot)) {
      return false;
    }
  }
  return true;
}

}  // namespace constraint_state_transport
}  // namespace xllm
