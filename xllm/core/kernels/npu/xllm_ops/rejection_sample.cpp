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

#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>

#include <limits>

#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"
#include "core/kernels/npu/xllm_ops/xllm_ops_api.h"

namespace xllm::kernel::npu {
namespace {
constexpr int64_t kMinVerifyWidth = 2;
constexpr int64_t kMaxVerifyWidth = 128;
constexpr int64_t kMaxVocabSize = 1 << 20;

void check_rejection_sample_available() {
  static const bool available = []() {
    return aclnn::detail::get_op_api_func_addr(
               "aclnnRejectionSampleGetWorkspaceSize") != nullptr &&
           aclnn::detail::get_op_api_func_addr("aclnnRejectionSample") !=
               nullptr;
  }();
  CHECK(available) << "aclnnRejectionSample is unavailable in the installed "
                      "custom_xllm_math vendor.";
}
}  // namespace

bool supports_rejection_sample(const torch::Tensor& target_logits,
                               const torch::Tensor& draft_ids,
                               const torch::Tensor& draft_logits,
                               const torch::Tensor& do_sample) {
  if (!target_logits.defined() || !draft_ids.defined() ||
      !target_logits.device().is_privateuseone() || target_logits.dim() != 3 ||
      !target_logits.is_contiguous()) {
    return false;
  }

  const int64_t batch = target_logits.size(/*dim=*/0);
  const int64_t width = target_logits.size(/*dim=*/1);
  const int64_t vocab = target_logits.size(/*dim=*/2);
  const at::ScalarType dtype = target_logits.scalar_type();
  const torch::Device device = target_logits.device();
  if (batch <= 0 || batch > std::numeric_limits<int32_t>::max() ||
      width < kMinVerifyWidth || width > kMaxVerifyWidth || vocab < 1 ||
      vocab > kMaxVocabSize) {
    return false;
  }
  if (dtype != torch::kFloat32 && dtype != torch::kBFloat16 &&
      dtype != torch::kFloat16) {
    return false;
  }
  if (draft_ids.device() != device ||
      draft_ids.sizes() != torch::IntArrayRef({batch, width - 1}) ||
      (draft_ids.scalar_type() != torch::kInt32 &&
       draft_ids.scalar_type() != torch::kInt64)) {
    return false;
  }
  if (draft_logits.defined() &&
      (draft_logits.device() != device || draft_logits.scalar_type() != dtype ||
       !draft_logits.is_contiguous() ||
       draft_logits.sizes() != torch::IntArrayRef({batch, width - 1, vocab}))) {
    return false;
  }
  if (do_sample.defined() &&
      (do_sample.device() != device ||
       do_sample.scalar_type() != torch::kBool ||
       do_sample.sizes() != torch::IntArrayRef({batch}))) {
    return false;
  }
  return true;
}

torch::Tensor rejection_sample(const torch::Tensor& target_logits,
                               const torch::Tensor& draft_ids,
                               const torch::Tensor& draft_logits,
                               bool random,
                               const torch::Tensor& do_sample) {
  CHECK(target_logits.defined()) << "target_logits must be defined.";
  CHECK(draft_ids.defined()) << "draft_ids must be defined.";
  CHECK(target_logits.device().is_privateuseone())
      << "target_logits must be on an NPU device.";
  CHECK_EQ(target_logits.dim(), 3) << "target_logits must be 3-D.";
  CHECK(target_logits.is_contiguous()) << "target_logits must be contiguous.";

  const int64_t batch = target_logits.size(/*dim=*/0);
  const int64_t width = target_logits.size(/*dim=*/1);
  const int64_t vocab = target_logits.size(/*dim=*/2);
  const at::ScalarType dtype = target_logits.scalar_type();
  const torch::Device device = target_logits.device();
  CHECK_GT(batch, 0) << "batch must be positive.";
  CHECK_LE(batch, std::numeric_limits<int32_t>::max())
      << "batch exceeds the operator limit.";
  CHECK_GE(width, kMinVerifyWidth)
      << "verify width must include at least one draft token.";
  CHECK_LE(width, kMaxVerifyWidth)
      << "verify width exceeds the operator limit.";
  CHECK_GE(vocab, 1) << "vocabulary size must be positive.";
  CHECK_LE(vocab, kMaxVocabSize)
      << "vocabulary size exceeds the operator limit.";
  CHECK(dtype == torch::kFloat32 || dtype == torch::kBFloat16 ||
        dtype == torch::kFloat16)
      << "target_logits dtype must be float32, float16, or bfloat16.";
  CHECK(draft_ids.device() == device) << "draft_ids must be on the NPU device.";
  CHECK(draft_ids.sizes() == torch::IntArrayRef({batch, width - 1}))
      << "draft_ids must have shape [batch, verify_width - 1].";
  CHECK(draft_ids.scalar_type() == torch::kInt32 ||
        draft_ids.scalar_type() == torch::kInt64)
      << "draft_ids dtype must be int32 or int64.";
  if (draft_logits.defined()) {
    CHECK(draft_logits.device() == device)
        << "draft_logits must be on the NPU device.";
    CHECK(draft_logits.scalar_type() == dtype)
        << "draft_logits dtype must match target_logits.";
    CHECK(draft_logits.is_contiguous()) << "draft_logits must be contiguous.";
    CHECK(draft_logits.sizes() == torch::IntArrayRef({batch, width - 1, vocab}))
        << "draft_logits must have shape [batch, verify_width - 1, vocab].";
  }
  if (do_sample.defined()) {
    CHECK(do_sample.device() == device)
        << "do_sample must be on the NPU device.";
    CHECK(do_sample.scalar_type() == torch::kBool)
        << "do_sample dtype must be bool.";
    CHECK(do_sample.sizes() == torch::IntArrayRef({batch}))
        << "do_sample must have shape [batch].";
  }

  const c10::DeviceGuard guard(device);
  check_rejection_sample_available();

  // Draw only one uniform per verification position. The last column is also
  // used for residual recovery when a probabilistic proposal is rejected.
  const torch::Tensor uniforms =
      random ? torch::rand({batch, width},
                           target_logits.options().dtype(torch::kFloat32))
             : torch::Tensor();
  const torch::Tensor ids = draft_ids.to(torch::kInt64).contiguous();
  const torch::Tensor mask =
      do_sample.defined() ? do_sample.contiguous() : torch::Tensor();
  torch::Tensor tokens = torch::empty({batch, width}, ids.options());
  EXEC_NPU_CMD(aclnnRejectionSample,
               target_logits,
               ids,
               draft_logits,
               uniforms,
               mask,
               tokens);
  return tokens;
}
}  // namespace xllm::kernel::npu
