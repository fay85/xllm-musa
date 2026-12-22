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
#include <torch/torch.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <limits>

#include "models/qwen4_exp_mlu_test_utils.h"

// Set XLLM_QWEN4_CP_BASELINE_DIR to the approved tensor baseline.
// XLLM_QWEN4_CP_BASELINE_MODE defaults to verify. Explicit record mode
// requires XLLM_QWEN4_CP_BASELINE_PROVENANCE and a new layout directory.
// Recording also checks the non-CP reference before marking completion.
namespace xllm::mlu::model {
namespace {

TEST(Qwen4ExpMluCpRegressionTest, Cp2Tp1MatchesFrozenBaseline) {
  run_cp_forked(/*tp=*/1,
                /*cp=*/2,
                /*ep=*/false,
                /*speculative=*/false,
                /*frozen_baseline=*/true);
}
TEST(Qwen4ExpMluCpRegressionTest, Cp4Tp2MatchesFrozenBaseline) {
  run_cp_forked(/*tp=*/2,
                /*cp=*/4,
                /*ep=*/false,
                /*speculative=*/false,
                /*frozen_baseline=*/true);
}
TEST(Qwen4ExpMluCpRegressionTest, Cp2Tp2Ep4MatchesFrozenBaseline) {
  run_cp_forked(/*tp=*/2,
                /*cp=*/2,
                /*ep=*/true,
                /*speculative=*/false,
                /*frozen_baseline=*/true);
}
TEST(Qwen4ExpMluCpRegressionTest, Cp4Tp2Ep8MatchesFrozenBaseline) {
  run_cp_forked(/*tp=*/2,
                /*cp=*/4,
                /*ep=*/true,
                /*speculative=*/false,
                /*frozen_baseline=*/true);
}
TEST(Qwen4ExpMluCpRegressionTest, Cp2Tp4Ep8CheckpointsMatchFrozenBaseline) {
  run_cp_forked(/*tp=*/4,
                /*cp=*/2,
                /*ep=*/true,
                /*speculative=*/true,
                /*frozen_baseline=*/true);
}

// Registered after the forked model tests so CPU tensor operations cannot
// initialize worker threads before those tests fork.
class Qwen4CpBaselineStorageTest : public ::testing::Test {
 protected:
  void SetUp() override {
    char directory[] = "/tmp/qwen4_cp_baseline_XXXXXX";
    ASSERT_NE(::mkdtemp(directory), nullptr);
    directory_ = directory;
  }

  void TearDown() override {
    if (!directory_.empty()) {
      std::filesystem::remove_all(directory_);
    }
  }

  void record(const torch::Tensor& tensor) {
    CpTensorBaseline baseline(directory_, true, 0);
    ASSERT_TRUE(baseline.check(tensor, "hidden step=0"));
    ASSERT_TRUE(baseline.finish());
  }

  std::string directory_;
};

TEST_F(Qwen4CpBaselineStorageTest, RoundTripsOriginalDtypeAndCompleteCoverage) {
  const torch::Tensor tensor =
      torch::tensor({0.5f, -0.25f}).to(torch::kBFloat16);
  record(tensor);
  CpTensorBaseline baseline(directory_, false, 0);
  EXPECT_TRUE(baseline.check(tensor, "hidden step=0"));
  EXPECT_TRUE(baseline.finish());
}

TEST_F(Qwen4CpBaselineStorageTest, RejectsChangedValuesDtypeShapeAndName) {
  const torch::Tensor tensor = torch::tensor({0.5f, -0.25f});
  record(tensor);
  {
    CpTensorBaseline baseline(directory_, false, 0);
    EXPECT_FALSE(baseline.check(tensor + 1, "hidden step=0"));
  }
  {
    CpTensorBaseline baseline(directory_, false, 0);
    EXPECT_FALSE(baseline.check(tensor.to(torch::kBFloat16), "hidden step=0"));
  }
  {
    CpTensorBaseline baseline(directory_, false, 0);
    EXPECT_FALSE(baseline.check(tensor.unsqueeze(0), "hidden step=0"));
  }
  {
    CpTensorBaseline baseline(directory_, false, 0);
    EXPECT_FALSE(baseline.check(tensor, "hidden step=1"));
  }
}

TEST_F(Qwen4CpBaselineStorageTest, RejectsMissingAndAdditionalTensors) {
  const torch::Tensor tensor = torch::ones({2});
  record(tensor);
  {
    CpTensorBaseline baseline(directory_, false, 0);
    EXPECT_FALSE(baseline.finish());
  }
  {
    CpTensorBaseline baseline(directory_, false, 0);
    EXPECT_TRUE(baseline.check(tensor, "hidden step=0"));
    EXPECT_FALSE(baseline.check(tensor, "hidden step=1"));
  }
}

TEST_F(Qwen4CpBaselineStorageTest, RejectsNonfiniteTensorsAndIntegerDrift) {
  const torch::Tensor tensor = torch::tensor({1000000}, torch::kInt64);
  record(tensor);
  CpTensorBaseline baseline(directory_, false, 0);
  EXPECT_FALSE(baseline.check(tensor + 1, "hidden step=0"));
  const std::string other = directory_ + "/nonfinite";
  ASSERT_TRUE(std::filesystem::create_directory(other));
  CpTensorBaseline candidate(other, true, 0);
  EXPECT_FALSE(candidate.check(
      torch::tensor({std::numeric_limits<float>::quiet_NaN()}), "nan"));
  EXPECT_FALSE(candidate.check(
      torch::tensor({std::numeric_limits<float>::infinity()}), "inf"));
  EXPECT_FALSE(candidate.finish());
}

}  // namespace
}  // namespace xllm::mlu::model
