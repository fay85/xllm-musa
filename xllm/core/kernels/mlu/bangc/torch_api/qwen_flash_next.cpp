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
#include "kernels/mlu/bangc/include/qwen_flash_next.h"

#include <framework/core/MLUStream.h>
#include <glog/logging.h>

#include "kernels/mlu/bangc/src/qwen_flash_next/launchers.h"

namespace xllm::kernel::mlu::bangc {
namespace {
bool contiguous(const torch::Tensor& x,
                torch::Device device,
                torch::ScalarType type) {
  return x.defined() && x.device() == device && x.scalar_type() == type &&
         x.is_contiguous();
}
QsaRequestMetadata allocate_metadata(const torch::Tensor& kv,
                                     const torch::Tensor& valid,
                                     int64_t capacity,
                                     int64_t requests,
                                     int64_t pool,
                                     bool with_bounds) {
  CHECK(kv.device().is_privateuseone() &&
        contiguous(kv, kv.device(), torch::kInt32));
  CHECK_EQ(kv.dim(), 1);
  CHECK_GT(kv.numel(), 0);
  CHECK(contiguous(valid, kv.device(), torch::kInt32) && valid.numel() == 1);
  CHECK_GE(capacity, 0);
  CHECK_LE(capacity, INT32_MAX);
  CHECK_GE(requests, 0);
  CHECK_LE(requests, INT32_MAX);
  CHECK_GT(pool, 0);
  CHECK_LE(pool, INT32_MAX);
  QsaRequestMetadata result;
  result.visible = torch::empty({capacity}, kv.options());
  if (with_bounds) {
    result.score_offsets = torch::empty({requests + 1}, kv.options());
    result.commit_bounds = torch::empty({requests, 2}, kv.options());
  }
  return result;
}
}  // namespace

torch::Tensor try_gr_up_mix(const torch::Tensor& low,
                            const torch::Tensor& up,
                            const torch::Tensor& normed,
                            int64_t streams) {
  const auto device = low.device();
  if (!device.is_privateuseone() || streams != 4 || low.dim() != 2 ||
      low.size(1) != 320 || up.sizes() != torch::IntArrayRef({10240, 320}) ||
      normed.sizes() != torch::IntArrayRef({low.size(0), 10240}) ||
      !contiguous(low, device, torch::kBFloat16) ||
      !contiguous(up, device, torch::kBFloat16) ||
      !contiguous(normed, device, torch::kBFloat16)) {
    return {};
  }
  const torch::DeviceGuard guard(device);
  auto out = torch::empty({low.size(0), 2560}, low.options());
  launch_gr_up_mix(torch_mlu::getCurMLUStream(),
                   low.size(0),
                   low.data_ptr(),
                   up.data_ptr(),
                   normed.data_ptr(),
                   out.data_ptr());
  return out;
}

torch::Tensor try_qsa_index_query(const torch::Tensor& q,
                                  const torch::Tensor& scale,
                                  const torch::Tensor& cos,
                                  const torch::Tensor& sin,
                                  double eps) {
  const auto device = q.device();
  if (!device.is_privateuseone() || q.scalar_type() != torch::kBFloat16 ||
      q.dim() != 3 || q.size(1) != 4 || q.size(2) != 128 || q.stride(0) < 512 ||
      q.stride(1) != 128 || q.stride(2) != 1 ||
      !contiguous(scale, device, torch::kFloat32) ||
      scale.sizes() != torch::IntArrayRef({128}) ||
      cos.sizes() != torch::IntArrayRef({q.size(0), 64}) ||
      cos.sizes() != sin.sizes() ||
      !contiguous(cos, device, torch::kBFloat16) ||
      !contiguous(sin, device, torch::kBFloat16)) {
    return {};
  }
  const torch::DeviceGuard guard(device);
  auto out = torch::empty(q.sizes(), q.options());
  launch_qsa_index_query(torch_mlu::getCurMLUStream(),
                         q.size(0),
                         q.stride(0),
                         q.data_ptr(),
                         scale.data_ptr<float>(),
                         cos.data_ptr(),
                         sin.data_ptr(),
                         eps,
                         out.data_ptr());
  return out;
}

torch::Tensor try_gdn_output_gate(const torch::Tensor& o,
                                  const torch::Tensor& z,
                                  const torch::Tensor& weight,
                                  double eps) {
  const auto device = z.device();
  if (!device.is_privateuseone() || z.dim() != 3 || z.size(1) <= 0 ||
      z.size(2) != 128 || !contiguous(z, device, torch::kBFloat16) ||
      !contiguous(o, device, torch::kBFloat16) || o.size(-1) != 128 ||
      o.numel() != z.numel() || weight.sizes() != torch::IntArrayRef({128}) ||
      !contiguous(weight, device, torch::kBFloat16)) {
    return {};
  }
  const torch::DeviceGuard guard(device);
  auto out = torch::empty({z.size(0), z.size(1) * 128}, z.options());
  launch_gdn_output_gate(torch_mlu::getCurMLUStream(),
                         z.size(0),
                         z.size(1),
                         o.data_ptr(),
                         z.data_ptr(),
                         weight.data_ptr(),
                         eps,
                         out.data_ptr());
  return out;
}

QsaRequestMetadata qsa_uniform_metadata(const torch::Tensor& kv,
                                        const torch::Tensor& valid,
                                        int64_t span,
                                        int64_t score_span,
                                        int64_t pool,
                                        bool with_bounds) {
  CHECK_GT(span, 0);
  CHECK_GT(score_span, 0);
  CHECK_EQ(score_span % span, 0);
  const int64_t slots = kv.numel() - 1;
  CHECK_LE(slots, INT32_MAX / span);
  const int64_t capacity = slots * span;
  CHECK_EQ(capacity % score_span, 0);
  const int64_t requests = capacity / score_span;
  const torch::DeviceGuard guard(kv.device());
  auto out =
      allocate_metadata(kv, valid, capacity, requests, pool, with_bounds);
  launch_qsa_uniform_metadata(
      torch_mlu::getCurMLUStream(),
      kv.data_ptr<int32_t>(),
      valid.data_ptr<int32_t>(),
      slots,
      capacity,
      requests,
      span,
      score_span,
      pool,
      out.visible.data_ptr<int32_t>(),
      with_bounds ? out.score_offsets.data_ptr<int32_t>() : nullptr,
      with_bounds ? out.commit_bounds.data_ptr<int32_t>() : nullptr);
  return out;
}

QsaRequestMetadata qsa_ragged_metadata(const torch::Tensor& kv,
                                       const torch::Tensor& valid,
                                       const torch::Tensor& q_offsets,
                                       const torch::Tensor& group_offsets,
                                       int64_t capacity,
                                       int64_t pool,
                                       bool with_bounds) {
  CHECK(q_offsets.sizes() == kv.sizes() &&
        contiguous(q_offsets, kv.device(), torch::kInt32));
  CHECK(group_offsets.dim() == 1 &&
        contiguous(group_offsets, kv.device(), torch::kInt32));
  const int64_t slots = kv.numel() - 1;
  CHECK_LE(slots, INT32_MAX);
  const int64_t requests = group_offsets.numel() - 1;
  const torch::DeviceGuard guard(kv.device());
  auto out =
      allocate_metadata(kv, valid, capacity, requests, pool, with_bounds);
  launch_qsa_ragged_metadata(
      torch_mlu::getCurMLUStream(),
      kv.data_ptr<int32_t>(),
      valid.data_ptr<int32_t>(),
      slots,
      capacity,
      requests,
      q_offsets.data_ptr<int32_t>(),
      group_offsets.data_ptr<int32_t>(),
      pool,
      out.visible.data_ptr<int32_t>(),
      with_bounds ? out.score_offsets.data_ptr<int32_t>() : nullptr,
      with_bounds ? out.commit_bounds.data_ptr<int32_t>() : nullptr);
  return out;
}
}  // namespace xllm::kernel::mlu::bangc
