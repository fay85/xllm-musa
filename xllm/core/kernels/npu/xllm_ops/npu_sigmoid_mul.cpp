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

#include <acl/acl.h>
#include <aclnn/opdev/op_errno.h>
#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"
#include "core/kernels/npu/utils.h"
#include "core/kernels/npu/xllm_ops/xllm_ops_api.h"

namespace xllm::kernel::npu {
namespace {

using GetWorkspaceSize = int (*)(const aclTensor*,
                                 const aclTensor*,
                                 const aclTensor*,
                                 uint64_t*,
                                 aclOpExecutor**);
using Launch = int (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

struct AclTensorDeleter {
  void operator()(aclTensor* descriptor) const {
    aclnn::detail::release(descriptor);
  }
};

using AclTensorPtr = std::unique_ptr<aclTensor, AclTensorDeleter>;

struct SigmoidMulDescriptors {
  AclTensorPtr input;
  AclTensorPtr gate;
  AclTensorPtr output;
};

AclTensorPtr describe(const torch::Tensor& tensor) {
  AclTensorPtr descriptor(aclnn::detail::convert_type(tensor));
  CHECK(descriptor != nullptr) << "Cannot create SigmoidMul tensor descriptor";
  return descriptor;
}

}  // namespace

std::optional<torch::Tensor> try_npu_sigmoid_mul(const torch::Tensor& input,
                                                 const torch::Tensor& gate) {
  if (input.device().type() != c10::DeviceType::PrivateUse1 ||
      input.device() != gate.device() || input.dim() != 2 ||
      input.sizes() != gate.sizes() ||
      input.scalar_type() != torch::kBFloat16 ||
      gate.scalar_type() != torch::kBFloat16 || !input.is_contiguous() ||
      !gate.is_contiguous()) {
    return std::nullopt;
  }

  const c10::DeviceGuard guard(input.device());
  if (!is_current_device_ascend_a2() && !is_ascend_a3()) {
    return std::nullopt;
  }

  // The symbols are process-wide; device and input admission is per call.
  using aclnn::detail::get_op_api_func;
  static const auto get_workspace_size =
      get_op_api_func<GetWorkspaceSize>("aclnnSigmoidMulGetWorkspaceSize");
  static const auto launch = get_op_api_func<Launch>("aclnnSigmoidMul");
  if (get_workspace_size == nullptr || launch == nullptr) {
    return std::nullopt;
  }

  auto output = torch::empty_like(input);
  // OpCommand stores a copyable callback. Share the bundle across callback
  // copies while each descriptor has a single owner inside the bundle.
  auto descriptors = std::make_shared<SigmoidMulDescriptors>(
      SigmoidMulDescriptors{describe(input), describe(gate), describe(output)});
  uint64_t workspace_size = 0;
  aclOpExecutor* executor = nullptr;
  const int status = get_workspace_size(descriptors->input.get(),
                                        descriptors->gate.get(),
                                        descriptors->output.get(),
                                        &workspace_size,
                                        &executor);
  // The vendor validates tensor format and shape before any work is enqueued.
  if (status == ACLNN_ERR_PARAM_INVALID || status == ACL_ERROR_OP_NOT_FOUND ||
      status == ACLNN_ERR_INNER_FIND_KERNEL_ERROR ||
      status == ACLNN_ERR_INNER_OPP_KERNEL_PKG_NOT_FOUND) {
    return std::nullopt;
  }
  CHECK(status == ACLNN_SUCCESS && executor != nullptr)
      << "aclnnSigmoidMulGetWorkspaceSize failed (" << status
      << "): " << aclGetRecentErrMsg();

  torch::Tensor workspace;
  if (workspace_size != 0) {
    workspace = torch::empty({static_cast<int64_t>(workspace_size)},
                             input.options().dtype(torch::kByte));
  }
  const auto stream = c10_npu::getCurrentNPUStream().stream(false);
  // Keep operands and descriptors alive until the NPU task is submitted.
  at_npu::native::OpCommand command;
  command.Name("aclnnSigmoidMul");
  command.SetCustomHandler([input,
                            gate,
                            output,
                            workspace,
                            descriptors = std::move(descriptors),
                            workspace_size,
                            executor,
                            stream]() {
    const int status =
        launch(workspace.defined() ? workspace.data_ptr() : nullptr,
               workspace_size,
               executor,
               stream);
    CHECK_EQ(status, ACLNN_SUCCESS)
        << "aclnnSigmoidMul failed: " << aclGetRecentErrMsg();
    return status;
  });
  command.Run();
  return output;
}

}  // namespace xllm::kernel::npu
