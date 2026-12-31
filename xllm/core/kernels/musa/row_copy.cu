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

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <musa_runtime.h>
#include <torch_musa/csrc/core/MUSAGuard.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "core/kernels/musa/musa_device_error.cuh"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/platform/musa/musa_pinned_staging.h"

namespace xllm::kernel::musa {
namespace {
int64_t get_musa_max_grid_x(c10::DeviceIndex dev_idx) {
  int max_grid_x = 0;
  TORCH_CHECK(
      musaDeviceGetAttribute(&max_grid_x, musaDevAttrMaxGridDimX, dev_idx) ==
              musaSuccess &&
          max_grid_x > 0,
      "failed to query musaDevAttrMaxGridDimX");
  return static_cast<int64_t>(max_grid_x);
}
}  // namespace

namespace {

template <int kThreads>
__device__ __forceinline__ void copy_row_bytes(const uint8_t* src,
                                               uint8_t* dst,
                                               int64_t row_bytes,
                                               int32_t tid) {
  const uintptr_t align = reinterpret_cast<uintptr_t>(src) |
                          reinterpret_cast<uintptr_t>(dst) |
                          static_cast<uintptr_t>(row_bytes);
  if ((align & 15u) == 0u) {
    const int64_t vecs = row_bytes >> 4;
    const int4* src4 = reinterpret_cast<const int4*>(src);
    int4* dst4 = reinterpret_cast<int4*>(dst);
    for (int64_t i = tid; i < vecs; i += kThreads) {
      dst4[i] = src4[i];
    }
    return;
  }
  if ((align & 3u) == 0u) {
    const int64_t words = row_bytes >> 2;
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);
    for (int64_t i = tid; i < words; i += kThreads) {
      dst32[i] = src32[i];
    }
    return;
  }
  for (int64_t i = tid; i < row_bytes; i += kThreads) {
    dst[i] = src[i];
  }
}

template <int kThreads>
__global__ void musa_gather_rows_by_ptr_kernel(
    const int64_t* __restrict__ row_ptrs,
    uint8_t* __restrict__ out_bytes,
    int64_t row_bytes) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uintptr_t src_addr = static_cast<uintptr_t>(row_ptrs[r]);
  if (src_addr == 0u) {
    musa_report_device_error();
    return;
  }
  copy_row_bytes<kThreads>(reinterpret_cast<const uint8_t*>(src_addr),
                           out_bytes + r * row_bytes,
                           row_bytes,
                           tid);
}

template <int kThreads>
__global__ void musa_copy_row_pairs_by_ptr_kernel(
    const int64_t* __restrict__ src_ptrs,
    const int64_t* __restrict__ dst_ptrs,
    int64_t row_bytes) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uintptr_t src_addr = static_cast<uintptr_t>(src_ptrs[r]);
  const uintptr_t dst_addr = static_cast<uintptr_t>(dst_ptrs[r]);
  if (src_addr == 0u || dst_addr == 0u) {
    musa_report_device_error();
    return;
  }
  copy_row_bytes<kThreads>(reinterpret_cast<const uint8_t*>(src_addr),
                           reinterpret_cast<uint8_t*>(dst_addr),
                           row_bytes,
                           tid);
}

}  // namespace

void gather_rows_by_ptr(const torch::Tensor& row_ptrs,
                        torch::Tensor& out,
                        int64_t row_bytes) {
  TORCH_CHECK(row_ptrs.is_privateuseone() && row_ptrs.is_contiguous() &&
                  row_ptrs.dim() == 1 &&
                  row_ptrs.scalar_type() == torch::kInt64,
              "musa_gather_rows_by_ptr: row_ptrs must be contiguous 1D MUSA "
              "int64");
  TORCH_CHECK(out.is_privateuseone() && out.is_contiguous() && out.dim() == 2,
              "musa_gather_rows_by_ptr: out must be contiguous 2D MUSA");
  TORCH_CHECK(row_ptrs.device() == out.device(),
              "musa_gather_rows_by_ptr: device mismatch");
  const int64_t num_rows = row_ptrs.size(0);
  TORCH_CHECK(out.size(0) == num_rows,
              "musa_gather_rows_by_ptr: row count mismatch");
  TORCH_CHECK(row_bytes > 0, "musa_gather_rows_by_ptr: row_bytes must be > 0");
  const int64_t elem_size = static_cast<int64_t>(out.element_size());
  TORCH_CHECK(elem_size > 0 && row_bytes % elem_size == 0 &&
                  out.size(1) == row_bytes / elem_size,
              "musa_gather_rows_by_ptr: row_bytes does not match out width");
  if (num_rows == 0) {
    return;
  }
  TORCH_CHECK(num_rows > 0 && num_rows <= std::numeric_limits<int32_t>::max(),
              "musa_gather_rows_by_ptr: num_rows out of range");
  const c10::musa::OptionalMUSAGuard device_guard(device_of(out));
  TORCH_CHECK(num_rows <= get_musa_max_grid_x(out.device().index()),
              "musa_gather_rows_by_ptr: num_rows exceeds maxGridDimX");
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  musa_gather_rows_by_ptr_kernel<256>
      <<<static_cast<uint32_t>(num_rows), 256, 0, stream>>>(
          row_ptrs.data_ptr<int64_t>(),
          static_cast<uint8_t*>(out.data_ptr()),
          row_bytes);
  TORCH_CHECK(musaGetLastError() == musaSuccess,
              "musa_gather_rows_by_ptr launch failed");
}

torch::Tensor try_concat_row_slices(const std::vector<torch::Tensor>& slices) {
  if (slices.empty()) {
    return {};
  }
  const auto& first = slices.front();
  if (!first.defined() || first.device().type() != torch::kPrivateUse1 ||
      first.dim() != 2 || first.size(1) <= 0) {
    return {};
  }
  const int64_t hidden = first.size(1);
  const int64_t elem_size = static_cast<int64_t>(first.element_size());
  if (elem_size <= 0 ||
      hidden > std::numeric_limits<int64_t>::max() / elem_size) {
    return {};
  }
  const int64_t row_bytes = hidden * elem_size;
  const auto device = first.device();
  const auto dtype = first.scalar_type();
  int64_t total_rows = 0;
  for (const auto& slice : slices) {
    if (!slice.defined() || slice.device() != device ||
        slice.scalar_type() != dtype || slice.dim() != 2 ||
        slice.size(1) != hidden || slice.stride(1) != 1 ||
        (slice.stride(0) != 0 && !slice.is_contiguous())) {
      return {};
    }
    const int64_t rows = slice.size(0);
    if (rows < 0 || total_rows > std::numeric_limits<int64_t>::max() - rows) {
      return {};
    }
    total_rows += rows;
  }
  if (total_rows <= 0 || total_rows > std::numeric_limits<int32_t>::max() ||
      !musa_pinned_staging::can_stage_int64_vector(
          static_cast<size_t>(total_rows))) {
    return {};
  }
  const c10::Device guarded_dev(
      c10::DeviceType::PrivateUse1,
      musa_pinned_staging::resolve_musa_device_index(device));
  c10::OptionalDeviceGuard device_guard(guarded_dev);
  if (total_rows > get_musa_max_grid_x(guarded_dev.index())) {
    return {};
  }
  std::vector<int64_t> row_ptrs;
  row_ptrs.reserve(static_cast<size_t>(total_rows));
  for (const auto& slice : slices) {
    const int64_t rows = slice.size(0);
    if (rows <= 0) {
      continue;
    }
    const auto* base = static_cast<const char*>(slice.data_ptr());
    const int64_t row_stride_bytes = slice.stride(0) * elem_size;
    if (row_stride_bytes == 0) {
      row_ptrs.insert(row_ptrs.end(), rows, reinterpret_cast<int64_t>(base));
    } else {
      for (int64_t r = 0; r < rows; ++r) {
        row_ptrs.push_back(
            reinterpret_cast<int64_t>(base + r * row_stride_bytes));
      }
    }
  }
  torch::Tensor row_ptrs_dev;
  const auto ptr_opts = torch::dtype(torch::kInt64).device(guarded_dev);
  if (!musa_pinned_staging::try_stage_int64_vector(
          row_ptrs, ptr_opts, row_ptrs_dev)) {
    return {};
  }
  torch::Tensor out =
      torch::empty({total_rows, hidden}, first.options().device(guarded_dev));
  gather_rows_by_ptr(row_ptrs_dev, out, row_bytes);
  const c10::Stream gather_stream =
      c10::impl::getDeviceGuardImpl(c10::DeviceType::PrivateUse1)
          ->getStream(guarded_dev);
  for (const auto& slice : slices) {
    if (slice.size(0) > 0) {
      slice.record_stream(gather_stream);
    }
  }
  return out;
}

bool try_clone_target_embeddings(const torch::Tensor& accepted_embeddings,
                                 const std::vector<int32_t>& accepted_lens,
                                 bool retain_replay_span,
                                 std::vector<torch::Tensor>& per_slot_out) {
  const int64_t num_ids = static_cast<int64_t>(accepted_lens.size());
  if (num_ids <= 1 || !accepted_embeddings.defined() ||
      accepted_embeddings.dim() != 3 ||
      !accepted_embeddings.is_privateuseone() ||
      accepted_embeddings.size(0) != num_ids ||
      accepted_embeddings.size(1) <= 0 || accepted_embeddings.size(2) <= 0 ||
      accepted_embeddings.stride(2) != 1) {
    return false;
  }
  const int64_t token_width = accepted_embeddings.size(1);
  const int64_t hidden = accepted_embeddings.size(2);
  const int64_t elem_size =
      static_cast<int64_t>(accepted_embeddings.element_size());
  if (elem_size <= 0 ||
      hidden > std::numeric_limits<int64_t>::max() / elem_size) {
    return false;
  }
  const int64_t row_bytes = hidden * elem_size;
  int64_t total_rows = 0;
  for (const int32_t accepted_len : accepted_lens) {
    if (accepted_len <= 0 || accepted_len > token_width) {
      return false;
    }
    const int64_t rows = retain_replay_span ? accepted_len : 1;
    if (total_rows > std::numeric_limits<int64_t>::max() - rows) {
      return false;
    }
    total_rows += rows;
  }
  if (total_rows <= 0 || total_rows > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  const c10::Device guarded_dev(c10::DeviceType::PrivateUse1,
                                musa_pinned_staging::resolve_musa_device_index(
                                    accepted_embeddings.device()));
  c10::OptionalDeviceGuard device_guard(guarded_dev);
  if (total_rows > get_musa_max_grid_x(guarded_dev.index())) {
    return false;
  }
  const auto out_opts = accepted_embeddings.options().device(guarded_dev);
  const auto* src_base =
      static_cast<const char*>(accepted_embeddings.data_ptr());
  const int64_t src_s0 = accepted_embeddings.stride(0) * elem_size;
  const int64_t src_s1 = accepted_embeddings.stride(1) * elem_size;

  std::vector<torch::Tensor> slots;
  slots.reserve(static_cast<size_t>(num_ids));
  std::vector<int64_t> ptrs(static_cast<size_t>(2 * total_rows), 0);
  int64_t cursor = 0;
  for (int64_t i = 0; i < num_ids; ++i) {
    const int32_t accepted_len = accepted_lens[static_cast<size_t>(i)];
    if (retain_replay_span) {
      torch::Tensor dst = torch::empty({accepted_len, hidden}, out_opts);
      const auto* dst_base = static_cast<const char*>(dst.data_ptr());
      for (int32_t j = 0; j < accepted_len; ++j) {
        ptrs[static_cast<size_t>(cursor)] =
            reinterpret_cast<int64_t>(src_base + i * src_s0 + j * src_s1);
        ptrs[static_cast<size_t>(total_rows + cursor)] =
            reinterpret_cast<int64_t>(dst_base + j * row_bytes);
        ++cursor;
      }
      slots.emplace_back(std::move(dst));
    } else {
      const int32_t last_idx = accepted_len - 1;
      torch::Tensor dst = torch::empty({hidden}, out_opts);
      ptrs[static_cast<size_t>(cursor)] =
          reinterpret_cast<int64_t>(src_base + i * src_s0 + last_idx * src_s1);
      ptrs[static_cast<size_t>(total_rows + cursor)] =
          reinterpret_cast<int64_t>(dst.data_ptr());
      ++cursor;
      slots.emplace_back(std::move(dst));
    }
  }
  const auto ptr_opts = torch::dtype(torch::kInt64).device(guarded_dev);
  torch::Tensor ptrs_dev;
  if (!musa_pinned_staging::try_stage_int64_vector(ptrs, ptr_opts, ptrs_dev)) {
    ptrs_dev = make_pinned_cpu_tensor(ptrs).to(ptr_opts, /*non_blocking=*/true);
  }
  const int64_t* ptrs_ptr = ptrs_dev.data_ptr<int64_t>();
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  musa_copy_row_pairs_by_ptr_kernel<256>
      <<<static_cast<uint32_t>(total_rows), 256, 0, stream>>>(
          ptrs_ptr, ptrs_ptr + total_rows, row_bytes);
  TORCH_CHECK(musaGetLastError() == musaSuccess,
              "musa_copy_row_pairs_by_ptr launch failed");
  const c10::Stream gather_stream =
      c10::impl::getDeviceGuardImpl(c10::DeviceType::PrivateUse1)
          ->getStream(guarded_dev);
  accepted_embeddings.record_stream(gather_stream);
  for (const auto& dst : slots) {
    dst.record_stream(gather_stream);
  }
  per_slot_out = std::move(slots);
  return true;
}

}  // namespace xllm::kernel::musa
