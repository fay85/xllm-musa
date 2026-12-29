/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <glog/logging.h>
#include <musa_runtime.h>
#include <torch_musa/csrc/core/MUSAGuard.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "core/kernels/musa/kv_strided_pack.h"

namespace xllm::kernel::musa {
namespace {

__device__ __forceinline__ void execute_strided_job(
    const KvStridedPackJob& job) {
  const uint32_t elem_bytes = job.elem_bytes;
  const uint32_t count = job.count;
  if (elem_bytes == 0 || count == 0) {
    return;
  }

  const uint64_t src_addr = job.src_addr;
  const uint64_t dst_addr = job.dst_addr;
  const uint64_t src_stride = job.src_stride;

  // Fast 128-bit coalesced vector path (covers Qwen4 BF16 head_dim=256:
  // elem_bytes=512, src_stride=1024, 16-byte aligned).
  if (((elem_bytes | src_addr | dst_addr | src_stride) & 15ULL) == 0ULL) {
    const uint32_t vecs_per_elem = elem_bytes >> 4;
    const uint64_t stride_vecs = src_stride >> 4;
    const uint64_t total_vecs =
        static_cast<uint64_t>(vecs_per_elem) * static_cast<uint64_t>(count);
    const uint4* src_v = reinterpret_cast<const uint4*>(src_addr);
    uint4* dst_v = reinterpret_cast<uint4*>(dst_addr);
    for (uint64_t idx = threadIdx.x; idx < total_vecs; idx += blockDim.x) {
      const uint64_t c = idx / vecs_per_elem;
      const uint64_t r = idx - c * vecs_per_elem;
      dst_v[idx] = src_v[c * stride_vecs + r];
    }
    return;
  }

  // Fallback 32-bit aligned path.
  if (((elem_bytes | src_addr | dst_addr | src_stride) & 3ULL) == 0ULL) {
    const uint32_t words_per_elem = elem_bytes >> 2;
    const uint64_t stride_words = src_stride >> 2;
    const uint64_t total_words =
        static_cast<uint64_t>(words_per_elem) * static_cast<uint64_t>(count);
    const uint32_t* src_w = reinterpret_cast<const uint32_t*>(src_addr);
    uint32_t* dst_w = reinterpret_cast<uint32_t*>(dst_addr);
    for (uint64_t idx = threadIdx.x; idx < total_words; idx += blockDim.x) {
      const uint64_t c = idx / words_per_elem;
      const uint64_t r = idx - c * words_per_elem;
      dst_w[idx] = src_w[c * stride_words + r];
    }
    return;
  }

  // Generic byte fallback.
  const uint64_t total_bytes =
      static_cast<uint64_t>(elem_bytes) * static_cast<uint64_t>(count);
  const uint8_t* src_b = reinterpret_cast<const uint8_t*>(src_addr);
  uint8_t* dst_b = reinterpret_cast<uint8_t*>(dst_addr);
  for (uint64_t idx = threadIdx.x; idx < total_bytes; idx += blockDim.x) {
    const uint64_t c = idx / elem_bytes;
    const uint64_t r = idx - c * elem_bytes;
    dst_b[idx] = src_b[c * src_stride + r];
  }
}

__global__ void kv_strided_pack_kernel(
    const KvStridedPackJob* __restrict__ jobs) {
  execute_strided_job(jobs[blockIdx.x]);
}

struct PackDeviceContext {
  std::mutex op_mu;
  musaStream_t stream = nullptr;
  void* pinned_host_buf = nullptr;
  size_t pinned_host_cap = 0;
  bool sync_failed = false;
};

PackDeviceContext* get_pack_context(int32_t device_id) {
  static std::mutex map_mu;
  static std::unordered_map<int32_t, std::unique_ptr<PackDeviceContext>> ctxs;
  std::lock_guard<std::mutex> lock(map_mu);
  const auto it = ctxs.find(device_id);
  if (it != ctxs.end()) {
    return it->second.get();
  }
  auto ctx = std::make_unique<PackDeviceContext>();
  const musaError_t err =
      musaStreamCreateWithFlags(&ctx->stream, musaStreamNonBlocking);
  if (err != musaSuccess) {
    LOG(ERROR) << "musaStreamCreateWithFlags failed for KV pack stream on "
                  "device "
               << device_id << ": " << musaGetErrorString(err);
    return nullptr;
  }
  PackDeviceContext* raw = ctx.get();
  ctxs.emplace(device_id, std::move(ctx));
  return raw;
}

// The caller holds op_mu until every use of the staging buffer completes.
bool ensure_staging_capacity(PackDeviceContext& ctx,
                             int32_t device_id,
                             size_t bytes) {
  if (ctx.sync_failed) {
    LOG(ERROR) << "KV pack stream on device " << device_id
               << " failed to synchronize";
    return false;
  }
  constexpr size_t kMinCapacity = 256 * 1024;
  const size_t capacity = std::max(bytes, kMinCapacity);
  if (ctx.pinned_host_cap >= capacity) {
    return true;
  }
  void* buffer = nullptr;
  const musaError_t err =
      musaHostAlloc(&buffer, capacity, musaHostAllocDefault);
  if (err != musaSuccess || buffer == nullptr) {
    LOG(ERROR) << "KV pack musaHostAlloc failed on device " << device_id
               << " for " << capacity << " bytes, error " << err << " "
               << musaGetErrorString(err);
    return false;
  }
  if (ctx.pinned_host_buf != nullptr) {
    musaFreeHost(ctx.pinned_host_buf);
  }
  ctx.pinned_host_buf = buffer;
  ctx.pinned_host_cap = capacity;
  return true;
}

}  // namespace

bool warmup_kv_strided_pack(int32_t device_id) {
  c10::musa::MUSAGuard guard(device_id);
  PackDeviceContext* ctx = get_pack_context(device_id);
  if (ctx == nullptr || ctx->stream == nullptr) {
    return false;
  }
  std::lock_guard<std::mutex> op_lock(ctx->op_mu);
  return ensure_staging_capacity(*ctx, device_id, /*bytes=*/0);
}

bool launch_kv_strided_pack(int32_t device_id,
                            const KvStridedPackJob* host_jobs,
                            size_t num_jobs,
                            void* device_jobs_buf,
                            size_t device_jobs_capacity_bytes) {
  if (num_jobs == 0) {
    return true;
  }
  if (host_jobs == nullptr || device_jobs_buf == nullptr) {
    LOG(ERROR) << "launch_kv_strided_pack received null buffer";
    return false;
  }
  if (num_jobs > UINT32_MAX ||
      num_jobs > device_jobs_capacity_bytes / sizeof(KvStridedPackJob)) {
    LOG(ERROR) << "launch_kv_strided_pack num_jobs=" << num_jobs
               << " exceeds device_jobs_capacity_bytes="
               << device_jobs_capacity_bytes;
    return false;
  }

  c10::musa::MUSAGuard guard(device_id);
  PackDeviceContext* ctx = get_pack_context(device_id);
  if (ctx == nullptr || ctx->stream == nullptr) {
    return false;
  }
  std::lock_guard<std::mutex> op_lock(ctx->op_mu);

  const size_t jobs_bytes = num_jobs * sizeof(KvStridedPackJob);
  if (!ensure_staging_capacity(*ctx, device_id, jobs_bytes)) {
    return false;
  }
  std::memcpy(ctx->pinned_host_buf, host_jobs, jobs_bytes);
  const musaError_t err = musaMemcpyAsync(device_jobs_buf,
                                          ctx->pinned_host_buf,
                                          jobs_bytes,
                                          musaMemcpyHostToDevice,
                                          ctx->stream);
  if (err != musaSuccess) {
    LOG(ERROR) << "launch_kv_strided_pack H2D copy failed: "
               << musaGetErrorString(err);
    return false;
  }

  constexpr uint32_t kThreads = 256;
  kv_strided_pack_kernel<<<static_cast<uint32_t>(num_jobs),
                           kThreads,
                           0,
                           ctx->stream>>>(
      reinterpret_cast<const KvStridedPackJob*>(device_jobs_buf));

  const musaError_t launch_err = musaGetLastError();
  // The descriptor copy is already in flight even if the kernel failed to
  // launch.
  const musaError_t sync_err = musaStreamSynchronize(ctx->stream);
  if (launch_err != musaSuccess) {
    LOG(ERROR) << "KV pack launch failed on device " << device_id << ": "
               << musaGetErrorString(launch_err);
  }
  if (sync_err != musaSuccess) {
    ctx->sync_failed = true;
    LOG(ERROR) << "KV pack sync failed on device " << device_id << ": "
               << musaGetErrorString(sync_err);
  }
  return launch_err == musaSuccess && sync_err == musaSuccess;
}

}  // namespace xllm::kernel::musa
