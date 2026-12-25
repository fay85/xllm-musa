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

#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"
#include "core/kernels/npu/xllm_ops/xllm_ops_api.h"

namespace xllm::kernel::npu {
namespace {
using Tensor = at::Tensor;
constexpr int kFractalZ3D = 33;
using Maybe = std::optional<Tensor>;

// A tensor descriptor over existing physical storage. No view operation on
// private-format tensors, which would unpack them into contiguous NCDHW.
struct PhysicalView {
  const Tensor* tensor = nullptr;
  c10::SmallVector<int64_t, 6> shape;
  int64_t offset = 0;
};

aclTensor* convert_type(const PhysicalView& view) {
  if (!view.tensor) return nullptr;
  using namespace aclnn::detail;
  static const auto create =
      get_op_api_func<AclCreateTensorFn>("aclCreateTensor");
  TORCH_CHECK(create, "aclCreateTensor unavailable");
  const auto& tensor = *view.tensor;
  const auto& shape = view.shape;
  auto strides = shape;
  int64_t stride = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    strides[i] = stride;
    stride *= shape[i];
  }
  auto* start = static_cast<uint8_t*>(tensor.data_ptr()) +
                view.offset * tensor.element_size();
  const auto dtype = kATenScalarTypeToAclDataTypeTable[static_cast<int64_t>(
      tensor.scalar_type())];
  return create(shape.data(),
                shape.size(),
                dtype,
                strides.data(),
                0,
                ACL_FORMAT_ND,
                shape.data(),
                shape.size(),
                start);
}

void check_tensor(const Tensor& x, at::ScalarType dt, int format = -1) {
  TORCH_CHECK(x.device().type() == at::kPrivateUse1 &&
                  x.device().index() == c10_npu::current_device() &&
                  x.scalar_type() == dt && x.is_contiguous(),
              "Expected contiguous XVAE tensor of type ",
              dt,
              " on current NPU");
  if (format >= 0) {
    TORCH_CHECK(at_npu::native::custom_ops::get_npu_format(x) == format &&
                    x.storage_offset() == 0,
                "Unexpected NPU format");
  }
}

PhysicalView dense(const Tensor& x, at::ScalarType dt = at::kBFloat16) {
  check_tensor(x, dt);
  return {&x, {x.sizes().begin(), x.sizes().end()}};
}

PhysicalView packed(const Tensor& x) {
  check_tensor(x, at::kBFloat16, ACL_FORMAT_NDC1HWC0);
  TORCH_CHECK(x.dim() == 5 && x.size(0) == 1 &&
                  (x.size(1) % 16 == 0 || x.size(1) == 12),
              "Invalid XVAE packed input");
  return {&x, {x.size(2), (x.size(1) + 15) / 16, x.size(3), x.size(4), 16}};
}

PhysicalView history(const Maybe& old, const Tensor& y) {
  if (!old) return {nullptr, {}};
  auto view = packed(*old);
  TORCH_CHECK(old->size(2) >= 2 && old->size(1) == y.size(1) &&
                  old->size(3) == y.size(3) && old->size(4) == y.size(4),
              "Invalid XVAE history");
  view.shape[0] = 2;
  view.offset =
      (old->size(2) - 2) * view.shape[1] * view.shape[2] * view.shape[3] * 16;
  return view;
}
}  // namespace

bool xvae_available() {
  for (const char* name : {"aclnnXvaeResidualHalo",
                           "aclnnXvaeFillHalo",
                           "aclnnXvaeMaskedNorm",
                           "aclnnXvaeRepeatRows",
                           "aclnnXvaePhaseAdd",
                           "aclnnXvaePackRgb",
                           "aclnnXvaeResidualAdd",
                           "aclnnXvaeConv"}) {
    const auto query = std::string(name) + "GetWorkspaceSize";
    if (!aclnn::detail::get_op_api_func_addr(name) ||
        !aclnn::detail::get_op_api_func_addr(query.c_str())) {
      return false;
    }
  }
  return true;
}

void xvae_residual_halo(const at::Tensor& x,
                        const at::Tensor& y,
                        const std::optional<at::Tensor>& skip,
                        const at::Tensor& saved,
                        const at::Tensor& gamma,
                        const at::Tensor& lr,
                        const at::Tensor& tb,
                        const std::optional<at::Tensor>& old,
                        int64_t radius) {
  const auto x_view = packed(x);
  const auto gamma_view = dense(gamma, at::kFloat);
  const auto skip_view = skip ? packed(*skip) : PhysicalView{};
  const auto y_view = packed(y);
  const auto context = history(old, y);
  const auto saved_view = packed(saved);
  const auto lr_view = dense(lr);
  const auto tb_view = dense(tb);
  EXEC_NPU_CMD(aclnnXvaeResidualHalo,
               x_view,
               gamma_view,
               skip_view,
               context,
               radius,
               y_view,
               saved_view,
               lr_view,
               tb_view);
}

void xvae_fill_halo(const at::Tensor& padded,
                    const at::Tensor& left,
                    const at::Tensor& right,
                    const at::Tensor& top,
                    const at::Tensor& bottom,
                    int64_t radius) {
  const auto padded_view = packed(padded);
  const auto left_view = dense(left);
  const auto right_view = dense(right);
  const auto top_view = dense(top);
  const auto bottom_view = dense(bottom);
  EXEC_NPU_CMD(aclnnXvaeFillHalo,
               padded_view,
               left_view,
               right_view,
               top_view,
               bottom_view,
               radius);
}

void xvae_masked_norm(const at::Tensor& x,
                      const at::Tensor& out,
                      const at::Tensor& scale,
                      const std::optional<at::Tensor>& mask,
                      const std::optional<at::Tensor>& old) {
  const auto x_view = packed(x);
  const auto scale_view = dense(scale, at::kFloat);
  const auto mask_view = mask ? dense(*mask, at::kFloat) : PhysicalView{};
  const auto out_view = packed(out);
  const auto context = history(old, out);
  EXEC_NPU_CMD(
      aclnnXvaeMaskedNorm, x_view, scale_view, mask_view, context, out_view);
}

void xvae_repeat_rows(const at::Tensor& x,
                      const at::Tensor& y,
                      const at::Tensor& index) {
  const auto x_view = dense(x);
  const auto index_view = dense(index, at::kInt);
  const auto y_view = packed(y);
  EXEC_NPU_CMD(aclnnXvaeRepeatRows, x_view, index_view, y_view);
}

void xvae_phase_add(const at::Tensor& x,
                    const at::Tensor& y,
                    const at::Tensor& out,
                    const at::Tensor& index,
                    int64_t rate) {
  const auto source =
      at_npu::native::custom_ops::get_npu_format(x) == ACL_FORMAT_NDC1HWC0
          ? packed(x)
          : dense(x);
  const auto y_view = packed(y);
  const auto index_view = dense(index, at::kInt);
  const auto out_view = packed(out);
  EXEC_NPU_CMD(aclnnXvaePhaseAdd, source, y_view, index_view, rate, out_view);
}

void xvae_pack_rgb(const at::Tensor& x,
                   const at::Tensor& y,
                   const at::Tensor& index) {
  TORCH_CHECK(x.dim() == 5 && x.size(1) == 12, "Expected 12-channel RGB patch");
  const auto x_view = packed(x);
  const auto index_view = dense(index, at::kInt);
  const auto y_view = dense(y, at::kByte);
  EXEC_NPU_CMD(aclnnXvaePackRgb, x_view, index_view, y_view);
}

void xvae_copy_planes(const at::Tensor& src,
                      int64_t start,
                      const at::Tensor& dst,
                      int64_t offset,
                      int64_t count) {
  TORCH_CHECK(src.storage_offset() == 0 && dst.storage_offset() == 0 &&
                  start >= 0 && offset >= 0 && count > 0 &&
                  count <= INT32_MAX && start <= src.numel() - count &&
                  offset <= dst.numel() - count,
              "Invalid plane range");
  check_tensor(src, at::kBFloat16);
  check_tensor(dst, at::kBFloat16);
  auto stream = c10_npu::getCurrentNPUStream().stream(false);
  // Keep both tensors alive until the task queue submits the copy.
  at_npu::native::OpCommand::RunOpApi("XvaePlaneCopy", [=]() -> int {
    auto* x = src.data_ptr<at::BFloat16>() + start;
    auto* y = dst.data_ptr<at::BFloat16>() + offset;
    const auto bytes = count * sizeof(at::BFloat16);
    return aclrtMemcpyAsync(
        y, bytes, x, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
  });
}

void xvae_residual_add(const at::Tensor& x,
                       const at::Tensor& y,
                       const at::Tensor& out,
                       int64_t offset) {
  auto input = packed(x);
  auto residual = packed(y);
  const auto n = x.numel();
  TORCH_CHECK(n > 0 && n <= INT32_MAX && n % 16 == 0 &&
                  x.sizes() == y.sizes() && x.size(1) % 16 == 0 &&
                  out.storage_offset() == 0 && offset >= 0 &&
                  offset <= out.numel() - n,
              "Invalid residual range");
  check_tensor(out, at::kBFloat16);
  const PhysicalView output{&out, input.shape, offset};
  EXEC_NPU_CMD(aclnnXvaeResidualAdd, input, residual, output);
}

void xvae_conv(const at::Tensor& x,
               const at::Tensor& w,
               const at::Tensor& b,
               const at::Tensor& y) {
  const auto x_view = packed(x);
  const auto frames = x.size(2) - 2;
  TORCH_CHECK(frames == 24 || frames == 8 || frames == 1,
              "Expected 24, 8 or 1 output frames and two history planes");
  const auto c = x.size(1);
  TORCH_CHECK(
      (c == 160 || c == 320) && w.sizes() == at::IntArrayRef({c, c, 3, 3, 3}) &&
          b.sizes() == at::IntArrayRef({c}) &&
          y.sizes() ==
              at::IntArrayRef({1, c, frames, x.size(3) - 2, x.size(4) - 2}),
      "Invalid packed convolution geometry");
  check_tensor(w, at::kBFloat16, kFractalZ3D);
  const PhysicalView weight{&w, {w.numel()}};
  const auto b_view = dense(b, at::kFloat);
  const auto y_view = packed(y);
  EXEC_NPU_CMD(aclnnXvaeConv, x_view, weight, b_view, y_view);
}

}  // namespace xllm::kernel::npu
