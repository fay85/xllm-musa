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
#include <torch/torch.h>

#include <limits>
#include <vector>

#include "core/layers/common/attention_metadata.h"
#include "core/layers/npu_torch/qwen3_5_gdn_indices.h"

namespace xllm::layer {
namespace {

using qwen3_5_gdn_internal::get_or_build_prefill_indices;

class Qwen3_5GatedDeltaNetIndicesDeathTest : public ::testing::Test {
 protected:
  void SetUp() override {
    GTEST_FLAG_SET(death_test_style, /*value=*/"threadsafe");
  }
};

constexpr int64_t kNumSlots = 16;
constexpr int64_t kCheckpointStride = 4;
const torch::Device kDevice(torch::kCPU);

void expect_int32_vector(const torch::Tensor& tensor,
                         const std::vector<int32_t>& expected) {
  EXPECT_EQ(tensor.scalar_type(), torch::kInt32);
  EXPECT_EQ(tensor.device(), kDevice);
  EXPECT_TRUE(tensor.is_contiguous());
  EXPECT_EQ(tensor.sizes(),
            torch::IntArrayRef({static_cast<int64_t>(expected.size())}));
  EXPECT_TRUE(
      torch::equal(tensor, torch::tensor(expected, /*dtype=*/torch::kInt32)));
}
TEST(Qwen3_5GatedDeltaNetIndicesTest,
     BuildsColdWarmOrderedPaddingAndStridedIndices) {
  AttentionMetadata metadata;
  const std::vector<int32_t> slots = {3, 0, 7, 0};
  const std::vector<int64_t> validity = {0, 0, 1, 0};
  const MegaGdnPrefillIndicesCache& indices =
      get_or_build_prefill_indices(metadata,
                                   slots,
                                   validity,
                                   /*read_slots=*/{},
                                   kCheckpointStride,
                                   kNumSlots,
                                   kDevice);

  expect_int32_vector(indices.conv_read, /*expected=*/{-1, -1, 7, -1});
  expect_int32_vector(indices.conv_write, /*expected=*/{3, 0, 7, 0});
  expect_int32_vector(indices.ssm_read, /*expected=*/{-1, -1, 28, -1});
  expect_int32_vector(indices.ssm_write, /*expected=*/{12, 0, 28, 0});
}
TEST(Qwen3_5GatedDeltaNetIndicesTest,
     MapsMixedColdContinuationAndIndependentReadSlots) {
  AttentionMetadata metadata;
  const std::vector<int32_t> slots = {2, 4, 6, 8};
  const std::vector<int64_t> validity = {0, 1, 1, 1};
  const std::vector<int32_t> read_ids = {
      2,
      4,
      6,
      12,
  };

  const MegaGdnPrefillIndicesCache& indices =
      get_or_build_prefill_indices(metadata,
                                   slots,
                                   validity,
                                   read_ids,
                                   kCheckpointStride,
                                   kNumSlots,
                                   kDevice);

  expect_int32_vector(indices.conv_read, /*expected=*/{-1, 4, 6, 12});
  expect_int32_vector(indices.conv_write, /*expected=*/{2, 4, 6, 8});
  expect_int32_vector(indices.ssm_read, /*expected=*/{-1, 16, 24, 48});
  expect_int32_vector(indices.ssm_write, /*expected=*/{8, 16, 24, 32});
}
TEST(Qwen3_5GatedDeltaNetIndicesTest,
     ReusesAllTensorStorageForMatchingForwardKey) {
  AttentionMetadata metadata;
  const std::vector<int32_t> slots = {2, 5};
  const std::vector<int64_t> validity = {0, 1};
  const MegaGdnPrefillIndicesCache& first =
      get_or_build_prefill_indices(metadata,
                                   slots,
                                   validity,
                                   /*read_slots=*/{},
                                   kCheckpointStride,
                                   kNumSlots,
                                   kDevice);
  const void* conv_read = first.conv_read.data_ptr();
  const void* conv_write = first.conv_write.data_ptr();
  const void* ssm_read = first.ssm_read.data_ptr();
  const void* ssm_write = first.ssm_write.data_ptr();

  const MegaGdnPrefillIndicesCache& reused =
      get_or_build_prefill_indices(metadata,
                                   slots,
                                   validity,
                                   /*read_slots=*/{},
                                   kCheckpointStride,
                                   kNumSlots,
                                   kDevice);
  EXPECT_EQ(reused.conv_read.data_ptr(), conv_read);
  EXPECT_EQ(reused.conv_write.data_ptr(), conv_write);
  EXPECT_EQ(reused.ssm_read.data_ptr(), ssm_read);
  EXPECT_EQ(reused.ssm_write.data_ptr(), ssm_write);
}

TEST_F(Qwen3_5GatedDeltaNetIndicesDeathTest, RejectsDuplicateNonzeroSlot) {
  AttentionMetadata metadata;
  EXPECT_DEATH(get_or_build_prefill_indices(metadata,
                                            /*live_slots=*/{3, 3},
                                            /*validity_mask=*/{1, 0},
                                            /*read_slots=*/{2, 3},
                                            /*checkpoint_stride=*/1,
                                            kNumSlots,
                                            kDevice),
               "duplicate=3");
}

TEST_F(Qwen3_5GatedDeltaNetIndicesDeathTest, RejectsColdDirectRead) {
  AttentionMetadata metadata;
  EXPECT_DEATH(get_or_build_prefill_indices(metadata,
                                            /*live_slots=*/{1},
                                            /*validity_mask=*/{0},
                                            /*read_slots=*/{2},
                                            /*checkpoint_stride=*/1,
                                            kNumSlots,
                                            kDevice),
               "direct-read row must be warm");
}

TEST_F(Qwen3_5GatedDeltaNetIndicesDeathTest, RejectsIndexOverflow) {
  AttentionMetadata metadata;
  EXPECT_DEATH(get_or_build_prefill_indices(metadata,
                                            /*live_slots=*/{1},
                                            /*validity_mask=*/{1},
                                            /*read_slots=*/{},
                                            std::numeric_limits<int32_t>::max(),
                                            /*num_slots=*/3,
                                            kDevice),
               "SSM state index does not fit");
}

TEST_F(Qwen3_5GatedDeltaNetIndicesDeathTest, RejectsChangedSlotOrder) {
  AttentionMetadata metadata;
  get_or_build_prefill_indices(metadata,
                               /*live_slots=*/{1, 2},
                               /*validity_mask=*/{1, 1},
                               /*read_slots=*/{},
                               kCheckpointStride,
                               kNumSlots,
                               kDevice);
  EXPECT_DEATH(get_or_build_prefill_indices(metadata,
                                            /*live_slots=*/{2, 1},
                                            /*validity_mask=*/{1, 1},
                                            /*read_slots=*/{},
                                            kCheckpointStride,
                                            kNumSlots,
                                            kDevice),
               "linear state ids changed");
}

}  // namespace
}  // namespace xllm::layer
