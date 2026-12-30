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

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>

#include "core/scheduler/pd_probe_tracker.h"
#include "core/scheduler/pd_release_ledger.h"

namespace xllm {
namespace {

TEST(PdReleaseLedgerTest, DeadPeerCanOnlyRetireItsQuiescentReservation) {
  PdReleaseLedger ledger;
  PdReleaseLedger::Entry entry{"r", "a", "addr", "di", false, ""};
  entry.decode_uid = "d";
  ASSERT_EQ(ledger.reserve("r", "a"), PdReleaseLedger::Admission::RESERVED);
  ASSERT_TRUE(ledger.begin(entry, 0));
  EXPECT_FALSE(ledger.retire_peer("d", "di", "r", "a"));
  ledger.complete(entry, false, 1);
  EXPECT_FALSE(ledger.retire_peer("other", "di", "r", "a"));
  EXPECT_FALSE(ledger.retire_peer("d", "new", "r", "a"));
  EXPECT_FALSE(ledger.retire_peer("d", "di", "r", "b"));
  auto retry = ledger.claim(6000);
  ASSERT_TRUE(retry);
  EXPECT_FALSE(ledger.retire_peer("d", "di", "r", "a"));
  ledger.complete(*retry, false, 6001);
  EXPECT_TRUE(ledger.retire_peer("d", "di", "r", "a"));
  EXPECT_FALSE(ledger.retire_peer("d", "di", "r", "a"));
  EXPECT_EQ(ledger.pending(), 0);
  EXPECT_FALSE(ledger.claim(100000));
}

TEST(PdReleaseLedgerTest, DeadWriterNeverShortensLease) {
  PdLeaseProof proof;
  proof.record_lease("p", "pi");
  ASSERT_TRUE(proof.retain());
  EXPECT_FALSE(proof.retire_writer("p", "pi"));
  proof.returned();
  EXPECT_FALSE(proof.retire_writer("p", "new"));
  EXPECT_FALSE(proof.retire_writer("other", "pi"));
  EXPECT_TRUE(proof.retire_writer("p", "pi"));
  EXPECT_FALSE(proof.retire_writer("p", "pi"));
  EXPECT_TRUE(proof.prunable());
}

TEST(PdReleaseLedgerTest, LostReplyRequiresMatchingRetirement) {
  PdReleaseLedger ledger;
  PdReleaseLedger::Entry entry{"request", "reserve", "d", "di", true, "probe"};
  ASSERT_EQ(ledger.reserve(entry.request, entry.reservation),
            PdReleaseLedger::Admission::RESERVED);
  ASSERT_TRUE(ledger.begin(entry, 0));
  EXPECT_FALSE(ledger.begin(entry, 0));
  ledger.complete(entry, false, 1);
  EXPECT_TRUE(ledger.pending_for("probe"));
  EXPECT_FALSE(ledger.pending_for("unrelated"));
  EXPECT_FALSE(ledger.claim(5000));
  auto retry = ledger.claim(5001);
  ASSERT_TRUE(retry);
  using Reply = proto::ReleaseReservationResponse;
  Reply reply;
  EXPECT_FALSE(PdReleaseLedger::confirmed(reply, *retry));
  reply.set_result(Reply::NOT_WAITING);
  auto clean = *retry;
  clean.unsafe = false;
  EXPECT_FALSE(PdReleaseLedger::confirmed(reply, clean));
  reply.set_result(Reply::ALREADY_RETIRED);
  EXPECT_TRUE(PdReleaseLedger::confirmed(reply, clean));
  EXPECT_FALSE(PdReleaseLedger::confirmed(reply, *retry));
  reply.set_unsafe_leased(true);
  auto missing = *retry;
  missing.incarnation.clear();
  EXPECT_FALSE(PdReleaseLedger::confirmed(reply, missing));
  ASSERT_TRUE(PdReleaseLedger::confirmed(reply, *retry));
  ledger.complete(entry, true, 5002);
  EXPECT_EQ(ledger.pending(), 1);
  ledger.complete(*retry, true, 5003);
  ledger.complete(*retry, true, 5004);
  EXPECT_EQ(ledger.pending(), 0);
}

TEST(PdReleaseLedgerTest, AckCannotSubstituteForReleaseOrViceVersa) {
  using Reply = proto::ReleaseReservationResponse;
  PdReleaseLedger::Entry entry{"request", "reserve", "address", "d", true, {}};
  Reply reply;
  reply.set_result(Reply::LEASE_PROOF_ACKNOWLEDGED);
  EXPECT_FALSE(PdReleaseLedger::confirmed(reply, entry));
  entry.ack_only = true;
  EXPECT_TRUE(PdReleaseLedger::confirmed(reply, entry));
  reply.set_result(Reply::RELEASED);
  reply.set_unsafe_leased(true);
  EXPECT_FALSE(PdReleaseLedger::confirmed(reply, entry));
  entry.ack_only = false;
  EXPECT_TRUE(PdReleaseLedger::confirmed(reply, entry));
  reply.set_unsafe_leased(false);
  EXPECT_FALSE(PdReleaseLedger::confirmed(reply, entry));
}

TEST(PdReleaseLedgerTest, LeaseEvidenceSurvivesExpiryUntilMatchingAck) {
  PdLeaseProof proof;
  EXPECT_FALSE(proof.leased());
  EXPECT_FALSE(proof.retain());
  proof.record_lease();
  EXPECT_TRUE(proof.retain());
  EXPECT_FALSE(proof.retain());
  EXPECT_FALSE(proof.prunable());
  EXPECT_TRUE(proof.leased());
  proof.returned();
  // The ordinary cancellation TTL may have elapsed while P was unreachable.
  EXPECT_FALSE(proof.prunable());
  EXPECT_TRUE(proof.leased());
  EXPECT_TRUE(proof.acknowledge());
  EXPECT_FALSE(proof.acknowledge());
  EXPECT_FALSE(proof.retain());
  EXPECT_TRUE(proof.prunable());

  // The reverse order must also keep leased blocks protected. Receipt
  // delivery alone cannot let Decode forget an active physical lease.
  PdLeaseProof delivered;
  delivered.record_lease();
  ASSERT_TRUE(delivered.retain());
  ASSERT_TRUE(delivered.acknowledge());
  EXPECT_FALSE(delivered.prunable());
  delivered.returned();
  EXPECT_TRUE(delivered.prunable());

  // If the ACK response was lost, don't reissue a release after pruning.
  PdReleaseLedger ledger;
  PdReleaseLedger::Entry entry{"request", "reserve", "address", "d", true, {}};
  ASSERT_EQ(ledger.reserve("request", "reserve"),
            PdReleaseLedger::Admission::RESERVED);
  ASSERT_TRUE(ledger.begin(entry, 0));
  entry.ack_only = true;
  ledger.complete(entry, false, 1);
  EXPECT_FALSE(ledger.claim(1));
  auto retry = ledger.claim(2);
  ASSERT_TRUE(retry);
  EXPECT_TRUE(retry->ack_only);
  ledger.complete(*retry, true, 5002);
  EXPECT_EQ(ledger.pending(), 0u);

  entry.probe_id = "pd-canary-10-lost";
  ASSERT_EQ(ledger.reserve("request", "reserve"),
            PdReleaseLedger::Admission::RESERVED);
  ASSERT_TRUE(ledger.begin(entry, 6000));
  ledger.retire_terminated(entry.probe_id, "d");
  EXPECT_TRUE(ledger.pending_for(entry.probe_id));
  ledger.complete(entry, false, 6001);
  ledger.retire_terminated(entry.probe_id, "different-incarnation");
  EXPECT_TRUE(ledger.pending_for(entry.probe_id));
  ledger.retire_terminated(entry.probe_id, "d");
  EXPECT_FALSE(ledger.pending_for(entry.probe_id));
  EXPECT_FALSE(ledger.claim(12000));
  EXPECT_EQ(ledger.pending(), 0u);
}

TEST(PdReleaseLedgerTest, HundredLostResponsesRecoverWithoutStarvation) {
  PdReleaseLedger ledger(100);
  for (int i = 0; i < 100; ++i) {
    PdReleaseLedger::Entry entry{
        "request", std::to_string(i), "d", "di", false, {}};
    ASSERT_EQ(ledger.reserve(entry.request, entry.reservation),
              PdReleaseLedger::Admission::RESERVED);
    ASSERT_TRUE(ledger.begin(entry, i));
    ledger.complete(entry, false, 100);
  }
  EXPECT_EQ(ledger.stats(5100).oldest_ms, 5100u);
  for (int i = 0; i < 100; ++i) {
    auto next = ledger.claim(5100 + i);
    ASSERT_TRUE(next);
    EXPECT_EQ(next->reservation, std::to_string(i));
    EXPECT_FALSE(ledger.claim(5200));
    const auto drained = ledger.complete(*next, true, 5101 + i);
    if (i == 99) {
      ASSERT_TRUE(drained.has_value());
      EXPECT_EQ(*drained, 5200u);
    } else {
      EXPECT_FALSE(drained.has_value());
    }
  }
  EXPECT_EQ(ledger.pending(), 0u);
  EXPECT_EQ(ledger.stats(5200).oldest_ms, 0u);
}

TEST(PdReleaseLedgerTest, UnreachableDecodeFencesDrainAfterRetryBudget) {
  PdReleaseLedger ledger;
  PdReleaseLedger::Entry entry{"request", "reserve", "d", "di", false, {}};
  ASSERT_EQ(ledger.reserve(entry.request, entry.reservation),
            PdReleaseLedger::Admission::RESERVED);
  ASSERT_TRUE(ledger.begin(entry, 0));
  ledger.complete(entry, false, 0);
  for (uint64_t now : {5000, 10000}) {
    auto retry = ledger.claim(now);
    ASSERT_TRUE(retry);
    ledger.complete(*retry, false, now);
  }
  EXPECT_FALSE(ledger.claim(50000));
  EXPECT_EQ(ledger.pending(), 1);
  EXPECT_EQ(ledger.stats(55000).oldest_ms, 55000u);
  EXPECT_EQ(ledger.stats(55000).exhausted, 1u);
  EXPECT_FALSE(ledger.claim(69999));
  auto slow = ledger.claim(70000);
  ASSERT_TRUE(slow);
  EXPECT_FALSE(ledger.claim(140000));
  auto stale = *slow;
  stale.incarnation = "old";
  ledger.complete(stale, true, 70001);
  EXPECT_EQ(ledger.pending(), 1u);
  ledger.complete(*slow, false, 70002);
  EXPECT_EQ(ledger.stats(70002).exhausted, 1u);
  const auto recovered = ledger.claim(130002);
  ASSERT_TRUE(recovered);
  ledger.complete(*slow, true, 130003);
  EXPECT_EQ(ledger.pending(), 1u);
  EXPECT_EQ(ledger.complete(*recovered, true, 130004), 130004u);
  EXPECT_FALSE(ledger.complete(*recovered, true, 130005).has_value());
  EXPECT_EQ(ledger.pending(), 0u);
  EXPECT_EQ(ledger.stats(130006).oldest_ms, 0u);
}

TEST(PdReleaseLedgerTest, CapacityIsReservedBeforeDecodeAndReusedAfterProof) {
  using Admission = PdReleaseLedger::Admission;
  PdReleaseLedger ledger(2);
  PdReleaseLedger::Entry first{"r", "1", "d", "di", false, "probe"};
  PdReleaseLedger::Entry second{"r", "2", "d", "di", false, {}};
  ASSERT_EQ(ledger.reserve("r", "1"), Admission::RESERVED);
  ASSERT_EQ(ledger.reserve("r", "2"), Admission::RESERVED);
  EXPECT_EQ(ledger.reserve("r", "1"), Admission::DUPLICATE);
  EXPECT_EQ(ledger.reserve("r", "3"), Admission::FULL);
  EXPECT_EQ(ledger.stats(1).rejected, 1u);
  ASSERT_TRUE(ledger.begin(first, 1));
  ASSERT_TRUE(ledger.begin(second, 2));
  EXPECT_FALSE(ledger.pending_for("unrelated"));
  ledger.complete(first, false, 3);
  ledger.relinquish("r", "1");
  EXPECT_TRUE(ledger.pending_for("probe"));
  EXPECT_EQ(ledger.pending(), 2u);
  ledger.complete(second, true, 4);
  EXPECT_EQ(ledger.reserve("r", "3"), Admission::RESERVED);
  ledger.relinquish("r", "3");
  const auto retry = ledger.claim(5003);
  ASSERT_TRUE(retry);
  ledger.complete(*retry, true, 5004);
  EXPECT_FALSE(ledger.pending_for("probe"));
  EXPECT_EQ(ledger.pending(), 0u);
}

TEST(PdReleaseLedgerTest, OnlyOneReconciliationCanQueueAtATime) {
  PdReleaseLedger ledger(2);
  for (const auto* id : {"1", "2"}) {
    PdReleaseLedger::Entry entry{"r", id, "d", "di", false, {}};
    ASSERT_EQ(ledger.reserve("r", id), PdReleaseLedger::Admission::RESERVED);
    ASSERT_TRUE(ledger.begin(entry, 0));
    ledger.complete(entry, false, 0);
  }
  const auto retry = ledger.claim(5000);
  ASSERT_TRUE(retry);
  EXPECT_FALSE(ledger.claim(5001));
  ledger.complete(*retry, false, 5002);
  auto next = ledger.claim(5002);
  ASSERT_TRUE(next);
  EXPECT_NE(retry->reservation, next->reservation);
}

TEST(PdProbeTrackerTest, OnlyExplicitBudgetControlsExpiry) {
  PdProbeTracker<int> tracker;
  auto owner = std::make_shared<int>(1);
  const std::string id = "pd-canary-1-opaque";
  EXPECT_FALSE(tracker.track(id, owner, 100, 0));
  EXPECT_FALSE(tracker.track(id, owner, 100, 600001));
  EXPECT_FALSE(tracker.track("", owner, 100, 10));
  ASSERT_TRUE(tracker.track(id, owner, 100, 50));
  EXPECT_TRUE(tracker.due(149).empty());
  EXPECT_EQ(tracker.due(150).size(), 1u);
}

TEST(PdProbeTrackerTest, ExpiryAndLateAdmissionRespectOwnerLifetime) {
  PdProbeTracker<int> tracker;
  auto owner = std::make_shared<int>(1);
  const std::string id = "opaque";
  ASSERT_TRUE(tracker.track(id, owner, 100, 10));
  EXPECT_TRUE(tracker.due(109).empty());
  EXPECT_EQ(tracker.due(110).size(), 1u);
  EXPECT_TRUE(tracker.due(111).empty());
  EXPECT_FALSE(tracker.retire(id, 112));
  owner.reset();
  EXPECT_TRUE(tracker.retire(id, 113));
  EXPECT_FALSE(tracker.track(id, std::make_shared<int>(2), 114, 10));
  EXPECT_TRUE(tracker.retire("delayed", 115));
  EXPECT_FALSE(tracker.track("delayed", std::make_shared<int>(3), 116, 10));
  EXPECT_FALSE(tracker.retire("", 120));
  EXPECT_FALSE(tracker.retire(std::string(129, 'x'), 120));

  // A cleanup retry cannot move the first fence or consume a slot forever.
  EXPECT_TRUE(tracker.retire("delayed", 500000));
  EXPECT_TRUE(tracker.due(600114).empty());
  EXPECT_FALSE(tracker.track("delayed", std::make_shared<int>(3), 600114, 10));
  EXPECT_TRUE(tracker.due(600115).empty());
  EXPECT_TRUE(tracker.track("delayed", std::make_shared<int>(3), 600115, 10));
}

TEST(PdProbeTrackerTest, BoundedCancellationNeverClaimsRetirement) {
  PdProbeTracker<int> tracker;
  auto owner = std::make_shared<int>(1);
  const std::string id = "stuck";
  ASSERT_TRUE(tracker.track(id, owner, 0, 10));
  PdProbeTracker<int>::Counts counts;
  EXPECT_TRUE(tracker.due(9, &counts).empty());
  EXPECT_EQ(counts.inflight, 1u);
  EXPECT_EQ(counts.retiring, 0u);
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(tracker.due(10 + 500 * i, &counts).size(), 1u);
  }
  EXPECT_TRUE(tracker.due(2010, &counts).empty());
  EXPECT_EQ(counts.retiring, 1u);
  EXPECT_FALSE(tracker.retire(id, 2011));
  owner.reset();
  EXPECT_TRUE(tracker.retire(id, 2012));
  EXPECT_TRUE(tracker.due(2013, &counts).empty());
  EXPECT_EQ(counts.inflight, 0u);
}

}  // namespace
}  // namespace xllm
