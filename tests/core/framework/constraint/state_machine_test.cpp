/* Copyright 2025-2026 The xLLM Authors. All Rights Reserved.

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

#include <gtest/gtest.h>

#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/framework/constraint/builtin_json_machine.h"
#include "core/framework/constraint/constraint_state_transport.h"
#include "core/framework/constraint/deny_machine.h"
#include "core/framework/constraint/json_object_grammar.h"

namespace xllm {
namespace {

// 0:"{" 1:"}" 2:"\"" 3:"a" 4:"b" 5:":" 6:"," 7:"[" 8:"]" 9:"true" 12:"1"
std::shared_ptr<const JsonObjectGrammar> make_grammar() {
  return std::make_shared<JsonObjectGrammar>(std::vector<std::string>{
      "{", "}", "\"", "a", "b", ":", ",", "[",  "]", "true", "false", "null",
      "1", "-", "0",  ".", "2", "e", " ", "\\", "n", "u",    "0041",  "x"});
}

std::shared_ptr<BuiltinJsonConstraintMachine> make_machine() {
  return wrap_builtin_machine(make_grammar());
}

using constraint_state_transport::can_skip_worker_constraint_restore;
using constraint_state_transport::ConstraintSnapshotRowAction;
using constraint_state_transport::ConstraintStateConsumerSignals;
using constraint_state_transport::disabled_snapshot_row_action;
using constraint_state_transport::DisabledSnapshotRowAction;
using constraint_state_transport::EngineConstraintConsumerOptions;
using constraint_state_transport::master_consumer_signals;
using constraint_state_transport::master_consumer_signals_from_engine_options;
using constraint_state_transport::master_snapshot_row_action;
using constraint_state_transport::merge_consumer_signals;
using constraint_state_transport::worker_consumes_constraint_state;

JsonObjectGrammarSnapshot disabled_snapshot() {
  return JsonObjectGrammarSnapshot{};
}

JsonObjectGrammarSnapshot xgrammar_snapshot() {
  JsonObjectGrammarSnapshot snapshot;
  snapshot.enabled = true;
  snapshot.token_ids = {0, 1};
  GrammarSpec spec;
  spec.type = GrammarSpec::Type::JSON_SCHEMA;
  spec.source = R"({"type":"object"})";
  snapshot.grammar_spec = std::make_shared<const GrammarSpec>(std::move(spec));
  return snapshot;
}

JsonObjectGrammarSnapshot builtin_snapshot() {
  JsonObjectGrammarSnapshot snapshot;
  snapshot.enabled = true;
  snapshot.token_ids = {0, 1};
  return snapshot;
}

const std::vector<int32_t> kDocTokens = {0, 2, 3, 2, 5, 12, 1};  // {"a":1}

TEST(ConstraintStateMachineTest, InitialStateAcceptsDocumentPrefix) {
  std::shared_ptr<BuiltinJsonConstraintMachine> machine = make_machine();
  ConstraintState state = machine->initial_state(/*reasoning_phase=*/false);
  ASSERT_TRUE(static_cast<bool>(state));
  EXPECT_TRUE(machine->is_valid(state));
  EXPECT_FALSE(machine->is_complete(state));
  EXPECT_TRUE(machine->can_accept(state, 0));   // "{"
  EXPECT_FALSE(machine->can_accept(state, 1));  // "}"
}

TEST(ConstraintStateMachineTest, AdvanceCommitsTokensAndDetectsCompletion) {
  std::shared_ptr<BuiltinJsonConstraintMachine> machine = make_machine();
  ConstraintState state = machine->initial_state(false);
  EXPECT_FALSE(machine->is_terminated(state));
  for (const int32_t token : kDocTokens) {
    EXPECT_TRUE(machine->advance(state, token, HaltPolicy::RESPECT));
  }
  EXPECT_TRUE(machine->is_complete(state));
  // The builtin grammar has no separate stop-token state: completing the
  // root leaves no legal advance (a token past it is a positional
  // rejection), so completion is termination. Contrast with XGrammar, whose
  // root can complete before the stop token is consumed.
  EXPECT_TRUE(machine->is_terminated(state));
  EXPECT_TRUE(state.is_terminated());

  ConstraintState bad = machine->initial_state(false);
  EXPECT_FALSE(machine->advance(bad, 1, HaltPolicy::IGNORE));  // "}" first
  EXPECT_FALSE(machine->is_valid(bad));
  EXPECT_FALSE(machine->is_terminated(bad));
}

TEST(ConstraintStateMachineTest, RespectHaltFreezesPositionalRejections) {
  // A stop token offered before the root is complete is a positional
  // rejection (no piece-level violation): under RESPECT the state must
  // freeze exactly like the xgrammar adapter, while IGNORE keeps it usable
  // for the next accepted token.
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<JsonObjectGrammar>(
          std::vector<std::string>{"{", "}", "stop"},
          std::unordered_set<int32_t>{2});
  const std::shared_ptr<BuiltinJsonConstraintMachine> machine =
      wrap_builtin_machine(grammar);

  ConstraintState respect = machine->initial_state(false);
  EXPECT_FALSE(machine->advance(respect, /*stop=*/2, HaltPolicy::RESPECT));
  EXPECT_FALSE(machine->is_valid(respect));
  // The freeze is sticky: even an acceptable token is rejected afterwards.
  EXPECT_FALSE(machine->advance(respect, /*open=*/0, HaltPolicy::RESPECT));

  ConstraintState ignore = machine->initial_state(false);
  EXPECT_FALSE(machine->advance(ignore, /*stop=*/2, HaltPolicy::IGNORE));
  EXPECT_TRUE(machine->is_valid(ignore));
  EXPECT_TRUE(machine->advance(ignore, /*open=*/0, HaltPolicy::IGNORE));
}

TEST(ConstraintStateMachineTest, ReplayClampsTheReasoningPhaseToCapability) {
  std::shared_ptr<const JsonObjectGrammar> plain =
      std::make_shared<JsonObjectGrammar>(
          std::vector<std::string>{"{", "}", "stop"},
          std::unordered_set<int32_t>{2});
  const std::shared_ptr<BuiltinJsonConstraintMachine> machine =
      wrap_builtin_machine(plain);
  // A reasoning-phase request on a grammar without end markers must not
  // enter the phase: it could never terminate, and every token would be
  // accepted, silently disabling the constraint. The replayed state stays
  // JSON-constrained instead.
  const ConstraintState clamped =
      machine->replay(/*committed_tokens=*/{}, /*reasoning_phase=*/true);
  EXPECT_FALSE(machine->can_accept(clamped, /*"}" first*/ 1));

  // A reasoning-capable grammar with the end marker in the committed
  // history exits the phase during replay and enforces JSON afterwards.
  std::shared_ptr<const JsonObjectGrammar> reasoning =
      std::make_shared<JsonObjectGrammar>(
          std::vector<std::string>{"{", "}", "</think", "stop"},
          std::unordered_set<int32_t>{3},
          std::vector<int32_t>{2});
  const std::shared_ptr<BuiltinJsonConstraintMachine> reasoning_machine =
      wrap_builtin_machine(reasoning);
  const ConstraintState exited = reasoning_machine->replay(
      /*committed_tokens=*/{2, 0}, /*reasoning_phase=*/true);
  EXPECT_TRUE(reasoning_machine->can_accept(exited, /*close empty*/ 1));
  EXPECT_FALSE(reasoning_machine->can_accept(exited, /*marker-as-key*/ 2));
}

TEST(ConstraintStateMachineTest, DenyMachineRejectsEverything) {
  // The machine for rows whose constraint could not be restored: every
  // operation denies, the mask is all zeros at the model's width, and the
  // snapshot is disabled so a deny row never re-enters the restore path.
  std::shared_ptr<DenyConstraintMachine> machine =
      wrap_deny_machine(/*num_words=*/2);
  ConstraintState state = machine->initial_state(false);
  EXPECT_TRUE(state.initialized());
  EXPECT_FALSE(machine->is_valid(state));
  EXPECT_FALSE(machine->is_complete(state));
  EXPECT_FALSE(machine->is_terminated(state));
  EXPECT_FALSE(machine->can_accept(state, 0));
  EXPECT_EQ(machine->bitmask_num_words(), 2u);
  EXPECT_EQ(machine->allowed_bitmask(state), std::vector<uint32_t>({0, 0}));

  int32_t row[2] = {7, 7};
  EXPECT_TRUE(machine->fill_allowed_bitmask(state, row, 2));
  EXPECT_EQ(row[0], 0);
  EXPECT_EQ(row[1], 0);

  ConstraintState advanced = state;
  EXPECT_FALSE(machine->advance(advanced, 0, HaltPolicy::RESPECT));
  EXPECT_FALSE(machine->is_valid(advanced));
  EXPECT_EQ(machine->fingerprint(state), machine->fingerprint(advanced));

  EXPECT_FALSE(machine->snapshot(state).enabled);
  EXPECT_FALSE(machine->supports_spec_snapshot());
}

TEST(ConstraintStateMachineTest, SnapshotRestoresTheFrozenFlag) {
  // A RESPECT positional rejection freezes the state without touching the
  // committed history; the snapshot must round-trip the invalid flag so the
  // restored state stays frozen instead of replaying back to valid.
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<JsonObjectGrammar>(
          std::vector<std::string>{"{", "}", "stop"},
          std::unordered_set<int32_t>{2});
  const std::shared_ptr<BuiltinJsonConstraintMachine> machine =
      wrap_builtin_machine(grammar);

  ConstraintState frozen = machine->initial_state(false);
  ASSERT_TRUE(machine->advance(frozen, /*open=*/0, HaltPolicy::RESPECT));
  EXPECT_FALSE(machine->advance(frozen, /*stop-early=*/2, HaltPolicy::RESPECT));
  ASSERT_FALSE(machine->is_valid(frozen));

  const ConstraintState restored = machine->restore(machine->snapshot(frozen));
  EXPECT_FALSE(machine->is_valid(restored));
  EXPECT_FALSE(machine->can_accept(restored, /*open=*/0));
}

TEST(ConstraintStateMachineTest, HandleAdvanceForksSharedPayloads) {
  // Copy-on-write guard: advancing through a shared handle must not be
  // observed by the other copies, so a channel state that still aliases a
  // live payload cannot double-advance it under schedule overlap.
  std::shared_ptr<BuiltinJsonConstraintMachine> machine = make_machine();
  ConstraintState original = machine->initial_state(false);
  const uint64_t fingerprint_before = machine->fingerprint(original);
  const bool accepts_open_before = machine->can_accept(original, 0);

  ConstraintState aliased = original;  // handle copy: shares the payload
  ASSERT_TRUE(aliased.advance(0, HaltPolicy::IGNORE));

  // The guard forked the shared payload before advancing: the original
  // state is untouched and still sits at its pre-advance position.
  EXPECT_EQ(machine->fingerprint(original), fingerprint_before);
  EXPECT_EQ(machine->can_accept(original, 0), accepts_open_before);
  // The advancing handle moved on.
  EXPECT_NE(machine->fingerprint(aliased), fingerprint_before);
}

TEST(ConstraintStateMachineTest, ForkDivergesIndependentlyFromSource) {
  std::shared_ptr<BuiltinJsonConstraintMachine> machine = make_machine();
  ConstraintState base = machine->initial_state(false);
  ASSERT_TRUE(machine->advance(base, 0, HaltPolicy::RESPECT));

  ConstraintState branch = machine->fork(base);
  EXPECT_TRUE(machine->advance(branch, 2, HaltPolicy::RESPECT));  // "\""
  EXPECT_TRUE(machine->can_accept(branch, 3));                    // "a"

  // The source state is unaffected by the branch's mutation.
  EXPECT_FALSE(machine->can_accept(base, 3));
  EXPECT_TRUE(machine->can_accept(base, 2));
}

TEST(ConstraintStateMachineTest, SnapshotRestoreRoundTripsState) {
  std::shared_ptr<BuiltinJsonConstraintMachine> machine = make_machine();
  ConstraintState state = machine->initial_state(false);
  ASSERT_TRUE(machine->advance(state, 0, HaltPolicy::RESPECT));
  ASSERT_TRUE(machine->advance(state, 2, HaltPolicy::RESPECT));

  const ConstraintSnapshot snap = machine->snapshot(state);
  ASSERT_TRUE(snap.enabled);
  ASSERT_EQ(snap.token_ids.size(), 2U);

  ConstraintState restored = machine->restore(snap);
  EXPECT_TRUE(machine->is_valid(restored));
  EXPECT_TRUE(machine->can_accept(restored, 3));  // "a" after "{\""
  EXPECT_EQ(machine->fingerprint(restored), machine->fingerprint(state));
}

TEST(ConstraintStateMachineTest, ReplayRebuildsFromCommittedHistory) {
  std::shared_ptr<BuiltinJsonConstraintMachine> machine = make_machine();
  ConstraintState state = machine->replay(kDocTokens, false);
  EXPECT_TRUE(machine->is_valid(state));
  EXPECT_TRUE(machine->is_complete(state));
  EXPECT_EQ(machine->fingerprint(state),
            machine->fingerprint(machine->replay(kDocTokens, false)));

  const std::vector<int32_t> bad_history = {1, 0};  // "}" before "{"
  ConstraintState bad = machine->replay(bad_history, false);
  EXPECT_FALSE(machine->is_valid(bad));
}

namespace {

void expect_bitmask_matches_can_accept(const ConstraintStateMachine& machine,
                                       const ConstraintState& state) {
  const std::vector<uint32_t> bitmask = machine.allowed_bitmask(state);
  ASSERT_EQ(bitmask.size(), 1U);  // 24 tokens -> one word
  for (int32_t token = 0; token < 24; ++token) {
    const bool allowed = (bitmask[0] & (1U << token)) != 0U;
    EXPECT_EQ(allowed, machine.can_accept(state, token)) << "token " << token;
  }
}

}  // namespace

TEST(ConstraintStateMachineTest, AllowedBitmaskMatchesCanAccept) {
  std::shared_ptr<BuiltinJsonConstraintMachine> machine = make_machine();
  ConstraintState state = machine->initial_state(false);
  expect_bitmask_matches_can_accept(*machine, state);
  EXPECT_EQ(machine->fingerprint(state),
            machine->fingerprint(machine->initial_state(false)));

  // The equivalence must survive advancement: the mask cache is keyed by
  // fingerprint, so a second FSM position must produce a different
  // fingerprint and a matching different mask.
  ASSERT_TRUE(machine->advance(state, 0, HaltPolicy::RESPECT));  // "{"
  ASSERT_TRUE(machine->advance(state, 2, HaltPolicy::RESPECT));  // "\""
  expect_bitmask_matches_can_accept(*machine, state);
  const uint64_t advanced_fingerprint = machine->fingerprint(state);
  EXPECT_NE(advanced_fingerprint,
            machine->fingerprint(machine->initial_state(false)));
}

TEST(ConstraintStateMachineTest, ErrorDetailNamesTheRejectedState) {
  std::shared_ptr<BuiltinJsonConstraintMachine> machine = make_machine();
  ConstraintState state = machine->initial_state(false);
  const std::string detail = machine->error_detail(state);
  EXPECT_NE(detail.find("state_fingerprint"), std::string::npos);
  EXPECT_NE(detail.find("committed_tokens"), std::string::npos);
}

TEST(ConstraintStateMachineTest, EmptyStateIsFalsyAndUnsafe) {
  std::shared_ptr<BuiltinJsonConstraintMachine> machine = make_machine();
  ConstraintState empty;
  EXPECT_FALSE(static_cast<bool>(empty));
  ConstraintState state = machine->initial_state(false);
  EXPECT_TRUE(static_cast<bool>(state));
}

TEST(ConstraintStateMachineTest, BuiltinAdvertisesSpecSnapshotSupport) {
  // The worker tells 'genuinely unconstrained' (builtin row, empty snapshot)
  // apart from 'backend without spec snapshots' (xgrammar row, empty
  // snapshot) through this flag, so the builtin override must stay true.
  std::shared_ptr<BuiltinJsonConstraintMachine> machine = make_machine();
  EXPECT_TRUE(machine->supports_spec_snapshot());
}

TEST(ConstraintStateMachineTest, BuiltinAndDenyAreNotPerRequestGrammarBackends) {
  // Only XGrammar has a per-request grammar that can be rebuilt from a
  // transported spec; the batch builder must never trim the others' snapshots.
  std::shared_ptr<BuiltinJsonConstraintMachine> builtin = make_machine();
  EXPECT_FALSE(builtin->has_per_request_grammar());
  std::shared_ptr<DenyConstraintMachine> deny = wrap_deny_machine(2);
  EXPECT_FALSE(deny->has_per_request_grammar());
}

TEST(ConstraintStateTransportTest, WorkerConsumesStateForEveryExplicitConsumer) {
  EXPECT_FALSE(
      worker_consumes_constraint_state(ConstraintStateConsumerSignals{}));
  ConstraintStateConsumerSignals signals;
  signals.enable_schedule_overlap = true;
  EXPECT_TRUE(worker_consumes_constraint_state(signals));
  signals = {};
  signals.enable_speculative_decode = true;
  EXPECT_TRUE(worker_consumes_constraint_state(signals));
  signals = {};
  signals.num_speculative_tokens = 1;
  EXPECT_TRUE(worker_consumes_constraint_state(signals));
  signals = {};
  signals.is_draft_engine = true;
  EXPECT_TRUE(worker_consumes_constraint_state(signals));
  signals = {};
  signals.block_diffusion_algorithm = true;
  EXPECT_TRUE(worker_consumes_constraint_state(signals));
  signals = {};
  signals.expanded_speculative_validation = true;
  EXPECT_TRUE(worker_consumes_constraint_state(signals));
}

TEST(ConstraintStateTransportTest, MasterSignalsAreTheConservativeUnion) {
  // The Master must treat every signal it can observe as a Worker consumer and
  // keep sending snapshots (over-send is safe; under-send loses state).
  EXPECT_FALSE(worker_consumes_constraint_state(
      master_consumer_signals(/*scheduler_overlap=*/false,
                              /*any_sequence_overlap=*/false,
                              /*speculative_configured=*/false,
                              /*num_speculative_tokens=*/0,
                              /*block_diffusion_algorithm=*/false)));
  EXPECT_TRUE(worker_consumes_constraint_state(
      master_consumer_signals(true, false, false, 0, false)));
  EXPECT_TRUE(worker_consumes_constraint_state(
      master_consumer_signals(false, true, false, 0, false)));
  EXPECT_TRUE(worker_consumes_constraint_state(
      master_consumer_signals(false, false, true, 0, false)));
  EXPECT_TRUE(worker_consumes_constraint_state(
      master_consumer_signals(false, false, false, 3, false)));
  EXPECT_TRUE(worker_consumes_constraint_state(
      master_consumer_signals(false, false, false, 0, true)));
}

TEST(ConstraintStateTransportTest, EngineOptionsSignalsAreAuthoritativeUnion) {
  // The Master's engine Options snapshot (runtime::Options) must cover every
  // signal the Worker actually reads, even when the process-wide singletons
  // are still default. An embedded LLMMaster(Options) with MTP configured only
  // through Options must therefore be treated as having a consumer.
  EngineConstraintConsumerOptions options;
  EXPECT_FALSE(worker_consumes_constraint_state(
      master_consumer_signals_from_engine_options(options)));
  options.num_speculative_tokens = 1;
  EXPECT_TRUE(worker_consumes_constraint_state(
      master_consumer_signals_from_engine_options(options)));
  options = {};
  options.enable_speculative_decode = true;
  EXPECT_TRUE(worker_consumes_constraint_state(
      master_consumer_signals_from_engine_options(options)));
  options = {};
  options.has_draft_model = true;
  EXPECT_TRUE(worker_consumes_constraint_state(
      master_consumer_signals_from_engine_options(options)));
  options = {};
  options.non_mtp_algorithm = true;
  EXPECT_TRUE(worker_consumes_constraint_state(
      master_consumer_signals_from_engine_options(options)));
  options = {};
  options.block_diffusion_algorithm = true;
  EXPECT_TRUE(worker_consumes_constraint_state(
      master_consumer_signals_from_engine_options(options)));
  options = {};
  options.enable_schedule_overlap = true;
  EXPECT_TRUE(worker_consumes_constraint_state(
      master_consumer_signals_from_engine_options(options)));
  options = {};
  options.is_draft_engine = true;
  EXPECT_TRUE(worker_consumes_constraint_state(
      master_consumer_signals_from_engine_options(options)));

  // Merging with legacy singleton / per-request signals is a union: a
  // non-default legacy signal can only make the Master more conservative.
  const auto engine_off = master_consumer_signals_from_engine_options({});
  const auto legacy_on = master_consumer_signals(
      /*scheduler_overlap=*/true,
      /*any_sequence_overlap=*/false,
      /*speculative_configured=*/false,
      /*num_speculative_tokens=*/0,
      /*block_diffusion_algorithm=*/false);
  EXPECT_FALSE(worker_consumes_constraint_state(engine_off));
  EXPECT_TRUE(worker_consumes_constraint_state(
      merge_consumer_signals(engine_off, legacy_on)));
}

TEST(ConstraintStateTransportTest, MasterOmitsOnlyConsumerlessXgrammarRows) {
  using Action = ConstraintSnapshotRowAction;
  // XGrammar row with no consumer -> disabled placeholder, same row count.
  EXPECT_EQ(master_snapshot_row_action(/*has_worker_consumer=*/false,
                                       /*state_initialized=*/true,
                                       /*supports_spec_snapshot=*/true,
                                       /*has_per_request_grammar=*/true),
            Action::kDisabledPlaceholder);
  // XGrammar row with any consumer -> serialized as before.
  EXPECT_EQ(master_snapshot_row_action(true, true, true, true),
            Action::kSerializeSnapshot);
  // Builtin row keeps its matcher snapshot even with no consumer.
  EXPECT_EQ(master_snapshot_row_action(false, true, true, false),
            Action::kSerializeSnapshot);
  // Unconstrained rows stay disabled placeholders either way.
  EXPECT_EQ(master_snapshot_row_action(false, false, false, false),
            Action::kDisabledPlaceholder);
  EXPECT_EQ(master_snapshot_row_action(true, false, false, false),
            Action::kDisabledPlaceholder);
  // A backend without spec snapshot support keeps the fail-closed marker.
  EXPECT_EQ(master_snapshot_row_action(false, true, false, false),
            Action::kConstrainedWithoutSnapshot);
  EXPECT_EQ(master_snapshot_row_action(true, true, false, false),
            Action::kConstrainedWithoutSnapshot);
}

TEST(ConstraintStateTransportTest,
     MasterRowAlignsMixedBatchAndWorkerSkipsOnlyXgrammarOnlyBatches) {
  // Mixed batch: XGrammar row, builtin row, unconstrained row. Every row must
  // keep its position in the snapshot vector; only the XGrammar row is
  // trimmed, and the enabled builtin row keeps the Worker on the restore path.
  struct Row {
    bool initialized;
    bool supports_spec_snapshot;
    bool has_per_request_grammar;
  };
  const std::vector<Row> rows = {
      {true, true, true},    // xgrammar
      {true, true, false},   // builtin
      {false, false, false}, // unconstrained
  };
  const ConstraintStateConsumerSignals no_consumer;
  std::vector<JsonObjectGrammarSnapshot> snapshots;
  for (const Row& row : rows) {
    const auto action = master_snapshot_row_action(
        worker_consumes_constraint_state(no_consumer),
        row.initialized,
        row.supports_spec_snapshot,
        row.has_per_request_grammar);
    JsonObjectGrammarSnapshot entry;
    if (action == ConstraintSnapshotRowAction::kSerializeSnapshot) {
      entry = row.has_per_request_grammar ? xgrammar_snapshot()
                                          : builtin_snapshot();
    } else if (action ==
               ConstraintSnapshotRowAction::kConstrainedWithoutSnapshot) {
      entry.constrained_without_snapshot = true;
    }
    snapshots.push_back(std::move(entry));
  }
  ASSERT_EQ(snapshots.size(), rows.size());
  EXPECT_FALSE(snapshots[0].enabled);
  EXPECT_FALSE(snapshots[0].constrained_without_snapshot);
  EXPECT_TRUE(snapshots[1].enabled);
  EXPECT_EQ(snapshots[1].grammar_spec, nullptr);
  EXPECT_FALSE(snapshots[2].enabled);
  EXPECT_FALSE(can_skip_worker_constraint_restore(snapshots, no_consumer));

  // Pure XGrammar batch: new Master emits only disabled placeholders; an old
  // Master emits enabled XGrammar snapshots. Both take the skip path when
  // there is no consumer.
  const std::vector<JsonObjectGrammarSnapshot> new_master_batch = {
      disabled_snapshot(), disabled_snapshot()};
  EXPECT_TRUE(
      can_skip_worker_constraint_restore(new_master_batch, no_consumer));
  const std::vector<JsonObjectGrammarSnapshot> old_master_batch = {
      xgrammar_snapshot(), disabled_snapshot()};
  EXPECT_TRUE(
      can_skip_worker_constraint_restore(old_master_batch, no_consumer));
  // Kill switch off keeps the old restore path.
  EXPECT_FALSE(can_skip_worker_constraint_restore(
      old_master_batch, no_consumer, /*skip_enabled=*/false));
}

TEST(ConstraintStateTransportTest,
     WorkerSkipRejectsBuiltinFailClosedConsumerAndEmptyBatches) {
  const ConstraintStateConsumerSignals no_consumer;
  // Empty snapshot vectors are not a skip decision; other prepare paths own
  // them (and restore_json_object_states returns early on empty).
  EXPECT_FALSE(can_skip_worker_constraint_restore({}, no_consumer));
  // Builtin-only and mixed batches must restore through the old path.
  EXPECT_FALSE(can_skip_worker_constraint_restore({builtin_snapshot()},
                                                  no_consumer));
  EXPECT_FALSE(can_skip_worker_constraint_restore(
      {xgrammar_snapshot(), builtin_snapshot(), disabled_snapshot()},
      no_consumer));
  // The fail-closed marker always keeps restore, even beside XGrammar rows.
  JsonObjectGrammarSnapshot fail_closed = disabled_snapshot();
  fail_closed.constrained_without_snapshot = true;
  EXPECT_FALSE(can_skip_worker_constraint_restore(
      {xgrammar_snapshot(), fail_closed}, no_consumer));
  // Any consumer signal forces the restore path even for a pure XGrammar
  // batch (overlap, MTP, draft engine, expanded validation).
  const std::vector<JsonObjectGrammarSnapshot> xgrammar_batch = {
      xgrammar_snapshot()};
  ConstraintStateConsumerSignals signals;
  signals.enable_schedule_overlap = true;
  EXPECT_FALSE(
      can_skip_worker_constraint_restore(xgrammar_batch, signals));
  signals = {};
  signals.enable_speculative_decode = true;
  EXPECT_FALSE(
      can_skip_worker_constraint_restore(xgrammar_batch, signals));
  signals = {};
  signals.num_speculative_tokens = 2;
  EXPECT_FALSE(
      can_skip_worker_constraint_restore(xgrammar_batch, signals));
  signals = {};
  signals.is_draft_engine = true;
  EXPECT_FALSE(
      can_skip_worker_constraint_restore(xgrammar_batch, signals));
  signals = {};
  signals.expanded_speculative_validation = true;
  EXPECT_FALSE(
      can_skip_worker_constraint_restore(xgrammar_batch, signals));
}

TEST(ConstraintStateTransportTest, DisabledRowKeepsLiveStateAndFailClosed) {
  // M3: a disabled row must preserve any initialized live state (new Master
  // trims XGrammar snapshots to disabled placeholders while a same-process
  // ForwardInput may still carry the live state). The fail-closed marker only
  // fires when there is no live state and no serializable snapshot.
  using Action = DisabledSnapshotRowAction;
  EXPECT_EQ(disabled_snapshot_row_action(/*has_live_state=*/true,
                                         /*constrained_without_snapshot=*/false),
            Action::kPreserveLiveState);
  EXPECT_EQ(disabled_snapshot_row_action(/*has_live_state=*/true,
                                         /*constrained_without_snapshot=*/true),
            Action::kPreserveLiveState);
  EXPECT_EQ(disabled_snapshot_row_action(/*has_live_state=*/false,
                                         /*constrained_without_snapshot=*/true),
            Action::kFailClosed);
  EXPECT_EQ(disabled_snapshot_row_action(/*has_live_state=*/false,
                                         /*constrained_without_snapshot=*/false),
            Action::kEmptyUnconstrained);
}

TEST(ConstraintStateTransportTest,
     PackedArrivalMaterializationDrivesTheSecondSkipDecision) {
  // brpc packed arrivals (enable_shm=false; the target topology) only fill
  // input_host_buffer in packed_proto_to_forward_input, so the entry snapshot
  // vector is empty (asserted in tests/core/framework/batch/
  // batch_packed_input_test.cpp around ForwardInputPackedRoundTrip). The
  // Worker therefore evaluates the same policy again on the snapshots
  // materialized by ForwardInput::to()/unpack.
  const ConstraintStateConsumerSignals no_consumer;
  EXPECT_FALSE(can_skip_worker_constraint_restore({}, no_consumer));

  // Materialized old-Master (enabled XGrammar) and new-Master (disabled
  // placeholders) batches are skip-safe with no consumer.
  const std::vector<JsonObjectGrammarSnapshot> old_master = {
      xgrammar_snapshot(), disabled_snapshot()};
  EXPECT_TRUE(can_skip_worker_constraint_restore(old_master, no_consumer));
  const std::vector<JsonObjectGrammarSnapshot> new_master = {
      disabled_snapshot(), disabled_snapshot()};
  EXPECT_TRUE(can_skip_worker_constraint_restore(new_master, no_consumer));

  // Materialized batches that must keep the restore path: builtin rows, the
  // fail-closed marker, and any consumer signal (overlap/spec/draft/expanded).
  EXPECT_FALSE(can_skip_worker_constraint_restore(
      {xgrammar_snapshot(), builtin_snapshot()}, no_consumer));
  JsonObjectGrammarSnapshot fail_closed = disabled_snapshot();
  fail_closed.constrained_without_snapshot = true;
  EXPECT_FALSE(can_skip_worker_constraint_restore(
      {xgrammar_snapshot(), fail_closed}, no_consumer));
  ConstraintStateConsumerSignals overlap;
  overlap.enable_schedule_overlap = true;
  EXPECT_FALSE(can_skip_worker_constraint_restore(old_master, overlap));
  ConstraintStateConsumerSignals spec;
  spec.enable_speculative_decode = true;
  EXPECT_FALSE(can_skip_worker_constraint_restore(old_master, spec));
  ConstraintStateConsumerSignals expanded;
  expanded.expanded_speculative_validation = true;
  EXPECT_FALSE(can_skip_worker_constraint_restore(old_master, expanded));
}

}  // namespace
}  // namespace xllm
