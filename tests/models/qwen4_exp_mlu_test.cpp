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

#include <gtest/gtest.h>

#include "models/qwen4_exp_mlu_test_utils.h"

namespace xllm::mlu::model {
namespace {

TEST(Qwen4ExpMluTest, Dp2Tp2IndependentReplicas) {
  run_dp_forked(Scenario::FORWARD, /*tp=*/2, /*ep=*/false);
}

TEST(Qwen4ExpMluTest, Dp2Tp4Ep8UnevenBatchesAndIdleShard) {
  run_dp_forked(Scenario::FORWARD, /*tp=*/4, /*ep=*/true);
}

TEST(Qwen4ExpMluTest, Dp2Tp4Ep8SpeculativeCheckpoints) {
  run_dp_forked(Scenario::SPEC_VERIFY, /*tp=*/4, /*ep=*/true);
}

TEST(Qwen4ExpMluTest, Dp2Tp4Ep8MtpDraft) {
  run_dp_forked(Scenario::MTP_DRAFT, /*tp=*/4, /*ep=*/true);
}

TEST(Qwen4ExpMluTest, PdStateHandoffRestoresDifferentSlotAndReusesSlotEager) {
  run_pd_state_handoff_forked(false);
}

TEST(Qwen4ExpMluTest, PdStateHandoffRestoresDifferentSlotAndReusesSlotGraph) {
  run_pd_state_handoff_forked(true);
}

TEST(Qwen4ExpMluTest, PdSpeculativeHandoffRestoresAcceptedPrefixesEager) {
  run_pd_state_handoff_forked(/*graph=*/false,
                              /*corrupt_length=*/false,
                              /*speculative=*/true);
}

TEST(Qwen4ExpMluTest, PdSpeculativeHandoffRestoresAcceptedPrefixesGraph) {
  run_pd_state_handoff_forked(/*graph=*/true,
                              /*corrupt_length=*/false,
                              /*speculative=*/true);
}

TEST(Qwen4ExpMluTest, PdStateHandoffRejectsMissingCommittedState) {
  run_pd_state_handoff_forked(/*graph=*/true, /*corrupt_length=*/true);
}

TEST(Qwen4ExpMluTest, PdPrefillCp4Tp1PublishesCompleteStateAndDecodes) {
  run_cp_forked(/*tp=*/1,
                /*cp=*/4,
                /*ep=*/false,
                /*speculative=*/false,
                /*frozen_baseline=*/false,
                /*pd_state=*/true);
}

TEST(Qwen4ExpMluTest, PdPrefillCp4Tp1Ep4PreservesSpeculativeCheckpoints) {
  run_cp_forked(/*tp=*/1,
                /*cp=*/4,
                /*ep=*/true,
                /*speculative=*/true,
                /*frozen_baseline=*/false,
                /*pd_state=*/true);
}

TEST(Qwen4ExpMluTest, PrefillCp2Tp1MatchesFullStateAndDecode) {
  run_cp_forked(/*tp=*/1, /*cp=*/2, /*ep=*/false);
}
TEST(Qwen4ExpMluTest, PrefillCp4Tp2MatchesFullStateAndDecode) {
  run_cp_forked(/*tp=*/2, /*cp=*/4, /*ep=*/false);
}
TEST(Qwen4ExpMluTest, PrefillCp4Tp2Ep8MatchesFullStateAndDecode) {
  run_cp_forked(/*tp=*/2, /*cp=*/4, /*ep=*/true);
}

TEST(Qwen4ExpMluTest, PrefillCp2Tp4Ep8PreservesSpeculativeCheckpoints) {
  run_cp_forked(/*tp=*/4, /*cp=*/2, /*ep=*/true, /*speculative=*/true);
}

TEST(Qwen4ExpMluTest, PdSpecVerifyGraphHandlesChangingBatchAndPadding) {
  run_forked(Scenario::SPEC_VERIFY,
             /*tp=*/1,
             /*history_boundary=*/true,
             /*pd_state=*/true);
}

TEST(Qwen4ExpMluTest, ForwardReusesGraphAcrossHistoryBoundaryTp1) {
  run_forked(Scenario::FORWARD,
             /*tp=*/1,
             /*history_boundary=*/true);
}

TEST(Qwen4ExpMluTest, ForwardReusesGraphAcrossHistoryBoundaryTp8) {
  run_forked(Scenario::FORWARD,
             /*tp=*/8,
             /*history_boundary=*/true);
}

TEST(Qwen4ExpMluTest, SpecVerifyReusesGraphAcrossHistoryBoundaryTp1) {
  run_forked(Scenario::SPEC_VERIFY,
             /*tp=*/1,
             /*history_boundary=*/true);
}

TEST(Qwen4ExpMluTest, SpecVerifyReusesGraphAcrossHistoryBoundaryTp8) {
  run_forked(Scenario::SPEC_VERIFY,
             /*tp=*/8,
             /*history_boundary=*/true);
}

TEST(Qwen4ExpMluTest, ExpandedDraftReplayPreservesRequestSummariesTp1) {
  run_forked(Scenario::MTP_DRAFT,
             /*tp=*/1,
             /*history_boundary=*/true,
             /*pd_state=*/false,
             /*expanded_replay=*/true);
}

TEST(Qwen4ExpMluTest, ExpandedDraftReplayPreservesRequestSummariesTp8) {
  run_forked(Scenario::MTP_DRAFT,
             /*tp=*/8,
             /*history_boundary=*/true,
             /*pd_state=*/false,
             /*expanded_replay=*/true);
}

TEST(Qwen4ExpMluTest, DraftReusesGraphAcrossHistoryBoundaryTp1) {
  run_forked(Scenario::MTP_DRAFT,
             /*tp=*/1,
             /*history_boundary=*/true);
}

TEST(Qwen4ExpMluTest, DraftReusesGraphAcrossHistoryBoundaryTp8) {
  run_forked(Scenario::MTP_DRAFT,
             /*tp=*/8,
             /*history_boundary=*/true);
}

TEST(Qwen4ExpMluTest, ForwardMatchesBaselineTp1) {
  run_forked(Scenario::FORWARD, 1);
}
TEST(Qwen4ExpMluTest, ForwardMatchesBaselineTp2) {
  run_forked(Scenario::FORWARD, 2);
}
TEST(Qwen4ExpMluTest, ForwardMatchesBaselineTp8) {
  run_forked(Scenario::FORWARD, 8);
}

TEST(Qwen4ExpMluTest, SpecVerifyMatchesBaselineTp1) {
  run_forked(Scenario::SPEC_VERIFY, 1);
}
TEST(Qwen4ExpMluTest, SpecVerifyMatchesBaselineTp8) {
  run_forked(Scenario::SPEC_VERIFY, 8);
}

TEST(Qwen4ExpMluTest, MtpDraftMatchesBaselineTp1) {
  run_forked(Scenario::MTP_DRAFT, 1);
}
TEST(Qwen4ExpMluTest, MtpDraftMatchesBaselineTp8) {
  run_forked(Scenario::MTP_DRAFT, 8);
}

}  // namespace
}  // namespace xllm::mlu::model
